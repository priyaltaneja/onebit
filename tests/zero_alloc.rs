//! The hot-path rule of PLAN §2.5, as a test: **a query allocates nothing.**
//!
//! This is an integration test (its own binary) so that it can install its
//! own `#[global_allocator]` without touching the library or the other
//! tests. The allocator forwards to the system allocator and counts every
//! call **per thread**: the test harness runs tests on several threads and
//! allocates on its own, and none of that may be charged to a query.
//!
//! Each case builds a small index, creates one [`Scratch`], runs one warm-up
//! query, and then asserts that the following queries make zero allocator
//! calls (allocations, reallocations and frees) inside
//! [`Searcher::search`]. The warm-up is allowed to allocate: a scratch made
//! with [`Scratch::new`] sizes its query-dependent buffers on first use.
//! `first_query_allocates_nothing_with_capacity` checks the stricter claim
//! for a scratch that was sized up front.
//!
//! `a_loaded_index_allocates_nothing` runs the same check on an index that
//! was saved and loaded back (`onebit::index`): its per-vector arrays are
//! views of memory-mapped files, and reading them must not allocate either.
//!
//! `a_replicated_index_allocates_nothing` (T2) runs it on an index with
//! boundary replication, where every query also widens the collector, sorts
//! the candidates by id, drops the duplicates and cuts back to `k′`.
//!
//! The last section (T4) does the same for **rounds**:
//! [`Searcher::search_round`] on a [`RoundScratch`] sized by its bounds
//! (widest round, probe cap, `k′`, `k`) makes no allocator call and leaves
//! every buffer of the round scratch at its capacity, for every width, loop
//! nest and union cap, on built, replicated and memory-mapped indexes, and
//! through the `BatchedEngine` adapter.
//!
//! `the_grouped_dequeue_path_allocates_nothing` is the load generator's
//! grouped worker (T4, `--group`) with the threads taken away: pop a group
//! off a `SchedQueue`, refill the reused query-reference buffer, call
//! `Engine::search_round_counted`. No allocator call for either engine,
//! any group size or discipline, with groups of one round (`GroupScope::Round`)
//! or across rounds (`GroupScope::Queue`).

use onebit::batch::{RoundLoop, RoundScratch};
use onebit::budget::Budget;
use onebit::engine::{BatchedEngine, CodedEngine, Engine, WorkRecord};
use onebit::loadgen::{balanced_take, GroupScope, Sched, SchedQueue};
use onebit::index::{self, LoadOptions, Provenance, Verify};
use onebit::io::Matrix;
use onebit::ivf::{Ivf, IvfParams, QueryStats, Replication, SecondList, SplitMix64};
use onebit::quant::Encoder;
use onebit::search::{CodeParams, Codes, Rerank, Scratch, SearchParams, Searcher, Tier1Scan, Tier2Kind};
use onebit::tier2::Tier2Scorer;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    // `const` initialisers and `Cell<u64>` (no destructor): reading these
    // from inside the allocator can never itself allocate or recurse.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    static FREES: Cell<u64> = const { Cell::new(0) };
}

/// The system allocator plus two per-thread counters.
struct Counting;

fn count(counter: &'static std::thread::LocalKey<Cell<u64>>) {
    // `try_with`: during thread teardown the slot may be gone; then there is
    // nothing to count for.
    let _ = counter.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: every method forwards to `System` with the arguments it was given,
// so `System`'s guarantees are this allocator's. The counters touch no
// allocator state.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(&ALLOCATIONS);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(&ALLOCATIONS);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(&ALLOCATIONS);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(&FREES);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Run `f` and return (its result, allocator calls it made on this thread:
/// allocations + reallocations, frees).
fn counted<T>(f: impl FnOnce() -> T) -> (T, u64, u64) {
    let (a0, f0) = (ALLOCATIONS.with(Cell::get), FREES.with(Cell::get));
    let out = f();
    (out, ALLOCATIONS.with(Cell::get) - a0, FREES.with(Cell::get) - f0)
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

const DIM: usize = 64; // a power of two, so the rotated presets work
const N: usize = 4000;
const NLIST: usize = 16;
const NQ: usize = 24;
const K: usize = 50;
const KPRIME: usize = 300;

/// `n` unit vectors around 12 cluster centres, the same number in each.
fn clustered(n: usize, seed: u64) -> Matrix {
    clustered_by(n, seed, |i| i % 12)
}

/// `n` unit vectors around 12 cluster centres; `cluster(i)` says which
/// centre vector `i` belongs to.
fn clustered_by(n: usize, seed: u64, cluster: impl Fn(usize) -> usize) -> Matrix {
    let mut rng = SplitMix64::new(seed);
    let unit = |mut v: Vec<f32>| {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    };
    let mut random = |scale: f32| -> Vec<f32> { (0..DIM).map(|_| scale * rng.next_f32_signed()).collect() };
    let centres: Vec<Vec<f32>> = (0..12).map(|_| unit(random(1.0))).collect();
    let mut data = Vec::with_capacity(n * DIM);
    for i in 0..n {
        let noise = random(0.12);
        data.extend(unit(centres[cluster(i)].iter().zip(&noise).map(|(c, e)| c + e).collect()));
    }
    Matrix::new(DIM, data)
}

struct Fixture {
    base: Matrix,
    queries: Matrix,
    ivf: Ivf,
}

fn fixture() -> Fixture {
    let base = clustered(N, 1);
    let queries = clustered(NQ, 2);
    let ivf = Ivf::build(&base, &IvfParams { seed: 3, ..IvfParams::new(NLIST, 1.2) }).unwrap();
    Fixture { base, queries, ivf }
}

fn encode(f: &Fixture, encoder: &str, tier2: Tier2Kind, bits: u8) -> Codes {
    let params =
        CodeParams { tier2: Some(tier2), tier2_bits: bits, ..CodeParams::new(Encoder::from_name(encoder).unwrap()) };
    Codes::encode(&f.ivf, &f.base, &params)
}

/// The zero-allocation check on any index.
///
/// For each of three warm-up queries (first, middle, last): a fresh
/// `Scratch::new`, one warm-up query, then every query three times over in
/// different orders (forwards, backwards, in strides of 7). Each must
///
/// - make no allocator call inside `search` (allocations and frees), and
/// - leave every `Scratch` buffer at the capacity it had after the warm-up.
///
/// The orders matter: queries differ in how many candidates they find (a
/// short list, a long list), and a buffer sized by what one query found
/// would be outgrown by a later one. The capacity snapshot is the same
/// claim seen from the other side, and names the buffer if it fails.
///
/// Also checks the answers are real: `min(k, candidates)` hits, and the
/// hits the allocating convenience path returns.
fn assert_zero_alloc_on(ivf: &Ivf, queries: &Matrix, codes: &Codes, params: &SearchParams, what: &str) {
    let searcher = Searcher::new(ivf, codes);
    let nq = queries.len();
    let order: Vec<usize> =
        (0..nq).chain((0..nq).rev()).chain((0..nq).map(|i| (7 * i + 3) % nq)).collect();

    for warm_up in [0, nq / 2, nq - 1] {
        let mut scratch = Scratch::new(&searcher);
        searcher.search(queries.row(warm_up), params, &mut scratch);
        let capacities = scratch.capacities();

        for (step, &qi) in order.iter().enumerate() {
            let q = queries.row(qi);
            let (n, allocations, frees) = counted(|| searcher.search(q, params, &mut scratch).len());
            let at = format!("{what}: warm-up {warm_up}, step {step}, query {qi}");
            assert_eq!((allocations, frees), (0, 0), "{at} called the allocator");
            assert_eq!(scratch.capacities(), capacities, "{at} changed a buffer capacity");
            let found = scratch.stats.candidates as usize;
            assert!(scratch.stats.codes_scanned > 0 && found > 0, "{at}");
            assert_eq!(n, params.k.min(found), "{at} returned {n} hits from {found} candidates");

            // Not a vacuous pass: the scratch result is the real answer.
            // (Once per query is enough; the first pass over `order`.) On a
            // replicated index the wrapper dedups as the searcher does.
            let plain = !params.dedup || ivf.copies() > 0;
            if let (Budget::Fixed(nprobe), true, true) = (params.budget, plain, step < nq) {
                let mut st = QueryStats::default();
                let want = codes.search(ivf, q, params.k, nprobe, params.kprime, &params.rerank, &mut st);
                assert_eq!(scratch.hits(), want, "{at}");
            }
        }
    }
}

/// [`assert_zero_alloc_on`] for the common fixture.
fn assert_zero_alloc(f: &Fixture, codes: &Codes, params: &SearchParams, what: &str) {
    assert_zero_alloc_on(&f.ivf, &f.queries, codes, params, what);
}

// ---------------------------------------------------------------------------
// The counter itself
// ---------------------------------------------------------------------------

#[test]
fn the_counter_counts() {
    let (v, allocations, frees) = counted(|| Vec::<u64>::with_capacity(100));
    assert_eq!((allocations, frees), (1, 0));
    let ((), allocations, frees) = counted(|| drop(v));
    assert_eq!((allocations, frees), (0, 1));
    let ((), allocations, frees) = counted(|| {
        std::hint::black_box(1 + 1);
    });
    assert_eq!((allocations, frees), (0, 0));
}

/// The same query through the allocating convenience wrapper is caught, so
/// the zero in the other tests is a measurement and not a blind spot.
#[test]
fn the_convenience_wrapper_is_seen_allocating() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 4);
    let mut st = QueryStats::default();
    let (hits, allocations, frees) =
        counted(|| codes.search(&f.ivf, f.queries.row(0), K, 4, KPRIME, &Rerank::Tier2, &mut st));
    assert_eq!(hits.len(), K);
    assert!(allocations > 0 && frees > 0, "expected the wrapper to allocate its Scratch");
}

// ---------------------------------------------------------------------------
// Zero allocations inside search()
// ---------------------------------------------------------------------------

#[test]
fn default_encoder_with_the_kernel() {
    let f = fixture();
    // CodeParams::default(): the residual encoder, 4-bit residual tier 2.
    let codes = Codes::encode(&f.ivf, &f.base, &CodeParams::default());
    assert!(matches!(codes.tier1_scan, Tier1Scan::Kernel(_)), "the kernel should be the default scan");
    assert_zero_alloc(&f, &codes, &SearchParams::new(Budget::Fixed(6), KPRIME, K), "default");
}

#[test]
fn every_tier2_width_direct_and_residual() {
    let f = fixture();
    for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
        for bits in [4u8, 5, 6, 8] {
            let mut codes = encode(&f, "residual", kind, bits);
            assert_eq!(codes.tier2_scorer, Tier2Scorer::detect(), "the fastest scorer should be the default");
            // The SIMD scorer and the scalar reference alike.
            for scorer in Tier2Scorer::available() {
                codes.tier2_scorer = scorer;
                let what = format!("tier 2 {kind:?} {bits}-bit, {} scorer", scorer.name());
                assert_zero_alloc(&f, &codes, &SearchParams::new(Budget::Fixed(6), KPRIME, K), &what);
            }
        }
    }
}

#[test]
fn exact_rerank_and_no_rerank() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 4);
    let base = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    assert_zero_alloc(&f, &codes, &SearchParams { rerank: Rerank::Exact(&f.base), ..base }, "exact rerank");
    assert_zero_alloc(&f, &codes, &SearchParams { rerank: Rerank::None, ..base }, "no rerank");
}

#[test]
fn fixed_and_epsilon_budgets() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    for nprobe in [1, 6, NLIST] {
        assert_zero_alloc(&f, &codes, &SearchParams::new(Budget::Fixed(nprobe), KPRIME, K), &format!("fixed {nprobe}"));
    }
    // ε from "only the best list" to "everything under the cap": the number
    // of lists changes from query to query, the buffers do not.
    for eps in [0.0f32, 0.05, 0.2, 2.0] {
        for (p_min, p_cap) in [(1, NLIST), (2, 8)] {
            let budget = Budget::Epsilon { eps, p_min, p_cap };
            assert_zero_alloc(&f, &codes, &SearchParams::new(budget, KPRIME, K), &format!("{budget:?}"));
        }
    }
}

#[test]
fn dedup_and_prefetch_settings() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    let base = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    assert_zero_alloc(&f, &codes, &SearchParams { dedup: true, ..base }, "dedup");
    assert_zero_alloc(&f, &codes, &SearchParams { dedup: true, rerank: Rerank::None, ..base }, "dedup, no rerank");
    assert_zero_alloc(&f, &codes, &SearchParams { prefetch: 0, ..base }, "prefetch off");
    assert_zero_alloc(&f, &codes, &SearchParams { prefetch: 1000, ..base }, "prefetch beyond the candidates");
}

/// Every tier-1 preset: the kernel ones (rotated included), the scalar
/// estimator, and the two Hamming modes with their own scratch buffers.
#[test]
fn every_encoder_preset_and_the_scalar_scan() {
    let f = fixture();
    let params = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    for (name, _, _) in Encoder::PRESETS {
        let mut codes = encode(&f, name, Tier2Kind::Residual, 4);
        assert_zero_alloc(&f, &codes, &params, name);
        codes.tier1_scan = Tier1Scan::Estimator;
        assert_zero_alloc(&f, &codes, &params, &format!("{name}, scalar estimator"));
    }
}

/// k′ beyond what the probed lists hold, k′ below k, and k′ = every code.
#[test]
fn extreme_candidate_budgets() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 4);
    for (nprobe, kprime) in [(1, N), (NLIST, N), (NLIST, usize::MAX), (4, 1)] {
        let params = SearchParams::new(Budget::Fixed(nprobe), kprime, K);
        assert_zero_alloc(&f, &codes, &params, &format!("nprobe {nprobe}, k' {kprime}"));
    }
}

/// The case that needs buffers sized by bounds: **lists of very different
/// lengths** (clusters from 1/78 to 12/78 of the data, no capacity limit),
/// one list probed, and a k′ no list can fill. The number of candidates is
/// then the length of whichever list the query lands in, and changes from
/// query to query by a factor of ten.
#[test]
fn uneven_lists_and_a_candidate_budget_no_list_fills() {
    // Cluster c gets a share proportional to c + 1.
    let skewed = |i: usize| {
        let r = (i * 7919) % 78;
        (0..12).find(|&c| r < (c + 1) * (c + 2) / 2).expect("r < 78")
    };
    let base = clustered_by(N, 1, skewed);
    let queries = clustered(NQ, 2); // every cluster equally often
    let ivf = Ivf::build(&base, &IvfParams { seed: 3, ..IvfParams::new(NLIST, f64::INFINITY) }).unwrap();
    let largest = ivf.stats.max_list;
    assert!(largest >= 4 * ivf.stats.min_list.max(1), "the fixture should have uneven lists");
    let codes = Codes::encode(&ivf, &base, &CodeParams { tier2_bits: 6, ..CodeParams::default() });

    for kprime in [N, largest, largest + 1, usize::MAX] {
        for (name, rerank) in [("tier 2", Rerank::Tier2), ("exact", Rerank::Exact(&base)), ("none", Rerank::None)] {
            for dedup in [false, true] {
                // k = 50 (some lists are shorter) and k = every candidate.
                for k in [K, N] {
                    let params = SearchParams { rerank, dedup, ..SearchParams::new(Budget::Fixed(1), kprime, k) };
                    let what = format!("uneven lists, k' {kprime}, k {k}, rerank {name}, dedup {dedup}");
                    assert_zero_alloc_on(&ivf, &queries, &codes, &params, &what);
                }
            }
        }
    }
    // The ε-rule on the same index: the number of lists varies as well.
    let budget = Budget::Epsilon { eps: 0.05, p_min: 1, p_cap: 4 };
    assert_zero_alloc_on(&ivf, &queries, &codes, &SearchParams::new(budget, N, K), "uneven lists, epsilon");
}

/// **Lists smaller than k**: 600 vectors in 16 lists, k = 50, k′ = 300, one
/// or two lists probed. Queries return fewer than k hits, and how many
/// differs per query.
#[test]
fn lists_smaller_than_k() {
    let base = clustered(600, 1);
    let queries = clustered(NQ, 2);
    let ivf = Ivf::build(&base, &IvfParams { seed: 3, ..IvfParams::new(NLIST, f64::INFINITY) }).unwrap();
    assert!(ivf.stats.min_list < K, "the fixture should have a list shorter than k");
    let codes = Codes::encode(&ivf, &base, &CodeParams::default());
    for nprobe in [1, 2] {
        for (name, rerank) in [("tier 2", Rerank::Tier2), ("exact", Rerank::Exact(&base)), ("none", Rerank::None)] {
            for dedup in [false, true] {
                let params = SearchParams { rerank, dedup, ..SearchParams::new(Budget::Fixed(nprobe), 300, K) };
                let what = format!("small lists, nprobe {nprobe}, rerank {name}, dedup {dedup}");
                assert_zero_alloc_on(&ivf, &queries, &codes, &params, &what);
            }
        }
    }
}

/// Changing the parameters on a warm scratch allocates only when a buffer
/// has to grow: a smaller k′ or k never does.
#[test]
fn smaller_queries_on_a_warm_scratch_do_not_allocate() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 4);
    let searcher = Searcher::new(&f.ivf, &codes);
    let mut scratch = Scratch::new(&searcher);
    searcher.search(f.queries.row(0), &SearchParams::new(Budget::Fixed(8), 400, 50), &mut scratch);
    for (kprime, k) in [(400, 50), (100, 10), (399, 1), (50, 50)] {
        let params = SearchParams::new(Budget::Fixed(3), kprime, k);
        let (n, allocations, frees) = counted(|| searcher.search(f.queries.row(1), &params, &mut scratch).len());
        assert_eq!((n, allocations, frees), (k, 0, 0), "k' {kprime}, k {k}");
    }
    // A larger k′ grows the buffers once, at the start of that query.
    let bigger = SearchParams::new(Budget::Fixed(3), 900, 50);
    let (_, allocations, _) = counted(|| searcher.search(f.queries.row(1), &bigger, &mut scratch).len());
    assert!(allocations > 0, "expected the buffers to grow for a larger k'");
    let (_, allocations, frees) = counted(|| searcher.search(f.queries.row(2), &bigger, &mut scratch).len());
    assert_eq!((allocations, frees), (0, 0));
}

#[test]
fn first_query_allocates_nothing_with_capacity() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    let searcher = Searcher::new(&f.ivf, &codes);
    let params = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    let mut scratch = Scratch::with_capacity(&searcher, KPRIME, K);
    let (n, allocations, frees) = counted(|| searcher.search(f.queries.row(0), &params, &mut scratch).len());
    assert_eq!((n, allocations, frees), (K, 0, 0));
}

/// The load generator's path: `CodedEngine` through the `Engine` trait, with
/// the scratch the engine itself hands out. No warm-up query at all.
#[test]
fn the_engine_adapter_allocates_nothing() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    let engine = CodedEngine {
        searcher: Searcher::new(&f.ivf, &codes),
        params: SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 8 }, KPRIME, K),
    };
    let mut scratch = engine.new_scratch();
    let mut rec = WorkRecord::default();
    for qi in 0..f.queries.len() {
        let (n, allocations, frees) = counted(|| engine.search(f.queries.row(qi), K, &mut scratch, &mut rec));
        assert_eq!((n, allocations, frees), (K, 0, 0), "query {qi}");
        assert!((2..=8).contains(&rec.lists_probed) && rec.tier2_reads as usize == KPRIME);
    }
}

// ---------------------------------------------------------------------------
// A saved and loaded index (memory-mapped arrays)
// ---------------------------------------------------------------------------

/// A scratch directory removed on drop, so the test cleans up when it fails.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("onebit-zero-alloc-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Build with codes, save, load back at the given verification level.
fn saved_and_loaded(tag: &str, code: CodeParams, verify: Verify) -> (TempDir, Matrix, Ivf, Ivf) {
    let tmp = TempDir::new(tag);
    let base = clustered(N, 1);
    let params = IvfParams { seed: 3, store_rows: false, codes: Some(code), ..IvfParams::new(NLIST, 1.2) };
    let built = Ivf::build(&base, &params).unwrap();
    let provenance = Provenance { params: &params, source: None, git: "test".into(), extra: serde_json::Value::Null };
    index::save(&built, &tmp.0, &provenance).unwrap();
    let loaded = index::load(&tmp.0, &LoadOptions { verify }).unwrap().ivf;
    (tmp, base, built, loaded)
}

/// The hot-path rule on a loaded index: the per-vector arrays (ids, tier-1
/// blocks, scales, tier-2 records, `list_of`) are views of mapped files, and
/// a query over them still makes no allocator call. `Verify::Shape` is the
/// case where the query itself is the first thing to touch the pages.
#[test]
fn a_loaded_index_allocates_nothing() {
    let queries = clustered(NQ, 2);
    let variants = [
        ("6-bit residual, verified", CodeParams { tier2_bits: 6, ..CodeParams::default() }, Verify::Full),
        ("6-bit residual, cold mapping", CodeParams { tier2_bits: 6, ..CodeParams::default() }, Verify::Shape),
        ("8-bit direct", CodeParams { tier2: Some(Tier2Kind::Direct), tier2_bits: 8, ..CodeParams::default() }, Verify::Shape),
        ("rabitq", CodeParams::new(Encoder::from_name("rabitq").unwrap()), Verify::Full),
        ("global mean", CodeParams::new(Encoder::from_name("global").unwrap()), Verify::Full),
    ];
    for (i, (what, code, verify)) in variants.into_iter().enumerate() {
        let (_tmp, base, built, loaded) = saved_and_loaded(&format!("loaded-{i}"), code, verify);
        let codes = loaded.codes.as_ref().unwrap();
        // The claim is about mapped arrays: make sure that is what is tested.
        assert!(loaded.ids.is_mapped() && loaded.list_of.is_mapped(), "{what}");
        assert!(codes.tier1.is_mapped() && codes.scale.is_mapped() && codes.tier2.is_mapped(), "{what}");
        assert_eq!(loaded.fingerprint, built.fingerprint, "{what}");

        let exact = Rerank::Exact(&base);
        for params in [
            SearchParams::new(Budget::Fixed(6), KPRIME, K),
            SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 8 }, KPRIME, K),
            SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(NLIST), 2 * KPRIME, K) },
            SearchParams { rerank: exact, dedup: true, ..SearchParams::new(Budget::Fixed(3), KPRIME, 10) },
        ] {
            assert_zero_alloc_on(&loaded, &queries, codes, &params, &format!("loaded index, {what}"));
        }

        // And it answers exactly as the index it was saved from.
        let (want, got) = (Searcher::of(&built), Searcher::of(&loaded));
        let (mut s_want, mut s_got) = (Scratch::new(&want), Scratch::new(&got));
        let params = SearchParams::new(Budget::Fixed(6), KPRIME, K);
        for qi in 0..queries.len() {
            let w = want.search(queries.row(qi), &params, &mut s_want).to_vec();
            assert_eq!(got.search(queries.row(qi), &params, &mut s_got), &w[..], "{what}, query {qi}");
        }
    }
}

/// The load generator on a loaded index: `CodedEngine`, the scratch it hands
/// out, no warm-up query.
#[test]
fn the_engine_adapter_allocates_nothing_on_a_loaded_index() {
    let queries = clustered(NQ, 2);
    let code = CodeParams { tier2_bits: 6, ..CodeParams::default() };
    let (_tmp, _base, _built, loaded) = saved_and_loaded("loaded-engine", code, Verify::Shape);
    let engine = CodedEngine { searcher: Searcher::of(&loaded), params: SearchParams::new(Budget::Fixed(5), KPRIME, K) };
    let mut scratch = engine.new_scratch();
    let mut rec = WorkRecord::default();
    for qi in 0..queries.len() {
        let (n, allocations, frees) = counted(|| engine.search(queries.row(qi), K, &mut scratch, &mut rec));
        assert_eq!((n, allocations, frees), (K, 0, 0), "query {qi}");
        assert_eq!((rec.lists_probed, rec.tier2_reads as usize), (5, KPRIME));
    }
}

// ---------------------------------------------------------------------------
// T2: boundary replication
// ---------------------------------------------------------------------------

/// The fixture's data with 15% of the vectors copied into a second list.
fn replicated_fixture(second: SecondList) -> Fixture {
    let base = clustered(N, 1);
    let queries = clustered(NQ, 2);
    let p = IvfParams { seed: 3, replication: Some(Replication::new(0.15, second)), ..IvfParams::new(NLIST, 1.2) };
    let ivf = Ivf::build(&base, &p).unwrap();
    assert!(ivf.copies() > N / 20, "the fixture should have copies: {}", ivf.copies());
    Fixture { base, queries, ivf }
}

/// The replicated query path: a collector of `⌈k′·(1+β)⌉` (or `2k′`)
/// candidates, the sort-by-id dedup, the cut back to `k′`, then the rerank.
/// None of it may allocate, with the default widening or the exact one, for
/// every rerank mode, for few probes (few candidates) and all of them.
#[test]
fn a_replicated_index_allocates_nothing() {
    for second in [SecondList::Closest, SecondList::Soar { lambda: 1.0 }] {
        let f = replicated_fixture(second);
        let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
        let mut duplicates = 0;
        for nprobe in [1, 6, NLIST] {
            for (name, rerank) in [("tier 2", Rerank::Tier2), ("exact", Rerank::Exact(&f.base)), ("none", Rerank::None)] {
                for kprime in [K, KPRIME, N] {
                    let params = SearchParams { rerank, ..SearchParams::new(Budget::Fixed(nprobe), kprime, K) };
                    let what = format!("replicated ({}), nprobe {nprobe}, k' {kprime}, rerank {name}", second.name());
                    assert_zero_alloc(&f, &codes, &params, &what);
                }
            }
            // The check above goes through `Searcher::new`, i.e. the default
            // widening. The exact bound (2k′) and no widening at all:
            for widen in [1.0, 2.0] {
                let searcher = Searcher::new(&f.ivf, &codes).with_widen(widen);
                let params = SearchParams::new(Budget::Fixed(nprobe), KPRIME, K);
                let mut scratch = Scratch::with_capacity(&searcher, KPRIME, K);
                let capacities = scratch.capacities();
                for qi in 0..f.queries.len() {
                    let (n, allocations, frees) = counted(|| searcher.search(f.queries.row(qi), &params, &mut scratch).len());
                    assert_eq!((n, allocations, frees), (K, 0, 0), "widen {widen}, nprobe {nprobe}, query {qi}");
                    assert_eq!(scratch.capacities(), capacities, "widen {widen}: a buffer grew");
                    duplicates += scratch.stats.duplicate_candidates;
                    if widen == 2.0 && nprobe > 1 {
                        assert_eq!(scratch.stats.candidates as usize, KPRIME, "2k' codes hold k' distinct vectors");
                    }
                }
            }
        }
        assert!(duplicates > 0, "the queries never met a vector twice: the dedup was not exercised");
    }
}

/// And saved, loaded, mapped: the replicated index as the load generator
/// will use it.
#[test]
fn a_loaded_replicated_index_allocates_nothing() {
    let tmp = TempDir::new("replicated");
    let base = clustered(N, 1);
    let queries = clustered(NQ, 2);
    let code = CodeParams { tier2_bits: 6, ..CodeParams::default() };
    let params = IvfParams {
        seed: 3,
        store_rows: false,
        codes: Some(code),
        replication: Some(Replication::new(0.15, SecondList::Soar { lambda: 1.0 })),
        ..IvfParams::new(NLIST, 1.2)
    };
    let built = Ivf::build(&base, &params).unwrap();
    let provenance = Provenance { params: &params, source: None, git: "test".into(), extra: serde_json::Value::Null };
    index::save(&built, &tmp.0, &provenance).unwrap();
    for verify in [Verify::Full, Verify::Shape] {
        let loaded = index::load(&tmp.0, &LoadOptions { verify }).unwrap().ivf;
        assert_eq!((loaded.copies(), loaded.fingerprint), (built.copies(), built.fingerprint));
        let codes = loaded.codes.as_ref().unwrap();
        assert!(loaded.ids.is_mapped() && codes.tier1.is_mapped());
        for params in [
            SearchParams::new(Budget::Fixed(6), KPRIME, K),
            SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 8 }, KPRIME, K),
            SearchParams { rerank: Rerank::Exact(&base), ..SearchParams::new(Budget::Fixed(NLIST), N, K) },
        ] {
            assert_zero_alloc_on(&loaded, &queries, codes, &params, "loaded replicated index");
        }
        // The engine adapter of the load generator, no warm-up query.
        let engine = CodedEngine { searcher: Searcher::of(&loaded), params: SearchParams::new(Budget::Fixed(5), KPRIME, K) };
        let mut scratch = engine.new_scratch();
        let mut rec = WorkRecord::default();
        for qi in 0..queries.len() {
            let (n, allocations, frees) = counted(|| engine.search(queries.row(qi), K, &mut scratch, &mut rec));
            assert_eq!((n, allocations, frees), (K, 0, 0), "engine, query {qi}");
        }
    }
}

// ---------------------------------------------------------------------------
// T4: rounds (the burst-batched scan)
// ---------------------------------------------------------------------------

/// The widest round of these tests.
const MAX_W: usize = 16;

/// The rounds one check runs: every width from 1 to `MAX_W` that matters
/// (1 = the unbatched path, 2 and 3 = the interleaved kernel's short
/// passes, 5 = four and one, 7 and 11 = fours and a three, 8, 16), each as
/// neighbours (overlapping probe sets), strangers and repeats, as rows of
/// the query matrix. With every list probed ("fixed, all lists") a list has
/// as many members as the round is wide, so the widths 3, 7 and 11 put
/// every list through the three-query pass.
fn rounds(nq: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for (step, w) in [1usize, 2, 3, 5, 7, 8, 11, MAX_W, 3, 1, MAX_W].into_iter().enumerate() {
        // Queries i and i + 12 share a cluster centre (see `clustered`).
        out.push((0..w).map(|j| (step + 12 * j) % nq).collect());
        out.push((0..w).map(|j| (5 * step + j) % nq).collect());
        out.push((0..w).map(|j| (step + (j % 2) * 7) % nq).collect());
    }
    out
}

/// The zero-allocation check for rounds, on any index.
///
/// For every loop nest and a few union caps: a `RoundScratch` sized up
/// front for `MAX_W` queries of `params` (no warm-up round at all), then
/// every round of [`rounds`] twice. Each `search_round` must
///
/// - make no allocator call (allocations and frees), and
/// - leave every buffer of the round scratch, including each query's own
///   `Scratch` and collector, at the capacity it was created with.
///
/// And the answers are real: every query's hits are the hits of
/// `Searcher::search` alone.
fn assert_round_zero_alloc_on(ivf: &Ivf, queries: &Matrix, codes: &Codes, params: &SearchParams, what: &str) {
    let searcher = Searcher::new(ivf, codes);
    let p_cap = params.budget.cap(ivf.nlist);
    let mut alone = Scratch::with_capacity(&searcher, params.kprime, params.k);
    let rounds = rounds(queries.len());
    let mut shared = 0u64;
    for scan in [RoundLoop::ListOuter, RoundLoop::BlockOuter, RoundLoop::Interleaved] {
        for cap in [usize::MAX, p_cap, 2 * p_cap + 1] {
            let mut round = RoundScratch::new(&searcher, MAX_W, p_cap, params.kprime, params.k).with_max_union_lists(cap);
            round.scan = scan;
            let capacities = round.capacities();
            for (step, rows) in rounds.iter().chain(rounds.iter().rev()).enumerate() {
                // The round's query references are the caller's, made
                // outside the measured call (the load generator keeps one
                // reusable buffer of them per worker).
                let qs: Vec<&[f32]> = rows.iter().map(|&r| queries.row(r)).collect();
                let at = format!("{what}, {scan:?}, cap {cap}: step {step}, round {rows:?}");
                let ((), allocations, frees) = counted(|| searcher.search_round(&qs, params, &mut round));
                assert_eq!((allocations, frees), (0, 0), "{at} called the allocator");
                assert_eq!(round.capacities(), capacities, "{at} changed a buffer capacity");
                assert_eq!(round.len(), rows.len(), "{at}");
                for (i, q) in qs.iter().enumerate() {
                    assert_eq!(round.hits(i), searcher.search(q, params, &mut alone), "{at}, query {i}");
                    assert!(round.query_stats(i).codes_scanned > 0 && !round.hits(i).is_empty(), "{at}, query {i}");
                }
                let st = round.stats;
                assert!(cap != usize::MAX || rows.len() == 1 || st.groups == 1, "{at}: {} groups without a cap", st.groups);
                shared += (st.list_scans - st.list_loads) as u64;
            }
        }
    }
    assert!(shared > 0, "{what}: no round shared a list, so the shared scan was never exercised");
}

/// Rounds on the default index: the production shape, both budgets, every
/// rerank mode, forced dedup, tiny and huge candidate budgets.
#[test]
fn a_round_allocates_nothing() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    for (name, params) in [
        ("fixed 5", SearchParams::new(Budget::Fixed(5), KPRIME, K)),
        ("fixed, all lists", SearchParams::new(Budget::Fixed(NLIST), KPRIME, K)),
        ("epsilon", SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 8 }, KPRIME, K)),
        ("exact rerank", SearchParams { rerank: Rerank::Exact(&f.base), ..SearchParams::new(Budget::Fixed(5), KPRIME, K) }),
        ("no rerank", SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(5), KPRIME, K) }),
        ("forced dedup", SearchParams { dedup: true, ..SearchParams::new(Budget::Fixed(5), KPRIME, K) }),
        ("k' = k = 1", SearchParams::new(Budget::Fixed(3), 1, 1)),
        ("k' = N", SearchParams::new(Budget::Fixed(NLIST), N, K)),
        ("k' beyond N", SearchParams::new(Budget::Fixed(4), 10 * N, K)),
    ] {
        assert_round_zero_alloc_on(&f.ivf, &f.queries, &codes, &params, name);
    }
}

/// Rounds for every encoder preset. The presets without a kernel scan
/// (Hamming) and a forced scalar estimator take the round through the
/// unbatched path, which must not allocate either; the scalar u8 kernel
/// takes it through the shared scan.
#[test]
fn a_round_allocates_nothing_for_every_encoder() {
    let f = fixture();
    let params = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    for (name, _, _) in Encoder::PRESETS {
        let mut codes = encode(&f, name, Tier2Kind::Direct, 4);
        let kernel_path = matches!(codes.tier1_scan, Tier1Scan::Kernel(_)) && !name.starts_with("hamming");
        if kernel_path {
            assert_round_zero_alloc_on(&f.ivf, &f.queries, &codes, &params, name);
            codes.tier1_scan = Tier1Scan::Kernel(onebit::kernel::Kernel::SCALAR);
            assert_round_zero_alloc_on(&f.ivf, &f.queries, &codes, &params, &format!("{name}, scalar u8 kernel"));
        } else {
            // Nothing is shared here, so the helper's "something was
            // shared" assert does not apply: count directly.
            let searcher = Searcher::new(&f.ivf, &codes);
            let mut round = RoundScratch::new(&searcher, 8, 6, KPRIME, K);
            let capacities = round.capacities();
            let qs: Vec<&[f32]> = (0..8).map(|i| f.queries.row(i)).collect();
            for step in 0..3 {
                let ((), allocations, frees) = counted(|| searcher.search_round(&qs, &params, &mut round));
                assert_eq!((allocations, frees), (0, 0), "{name}, step {step}");
                assert_eq!(round.capacities(), capacities, "{name}, step {step}");
                assert_eq!((round.stats.list_loads, round.stats.batched_queries), (round.stats.list_scans, 0), "{name}");
            }
        }
    }
}

/// A round scratch that is too small grows once, where the test can see it,
/// and then stays: the claim "sized by the bounds, never by what a round
/// happened to need".
#[test]
fn an_undersized_round_scratch_grows_once() {
    let f = fixture();
    let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
    let searcher = Searcher::new(&f.ivf, &codes);
    let params = SearchParams::new(Budget::Fixed(6), KPRIME, K);
    let mut round = RoundScratch::new(&searcher, 2, 3, 10, 5);
    let narrow: Vec<&[f32]> = (0..2).map(|i| f.queries.row(i)).collect();
    let wide: Vec<&[f32]> = (0..8).map(|i| f.queries.row(12 * i % NQ)).collect();

    // Wider probes and a larger k′ than it was sized for: one growth.
    let ((), allocations, _) = counted(|| searcher.search_round(&narrow, &params, &mut round));
    assert!(allocations > 0, "a larger nprobe and k' must grow the buffers");
    let ((), allocations, frees) = counted(|| searcher.search_round(&narrow, &params, &mut round));
    assert_eq!((allocations, frees), (0, 0));
    // A wider round: one more growth, then none, for this and every
    // narrower round, in any order.
    let ((), allocations, _) = counted(|| searcher.search_round(&wide, &params, &mut round));
    assert!(allocations > 0, "a wider round must grow the buffers");
    assert_eq!(round.max_w(), 8);
    let capacities = round.capacities();
    for step in 0..6 {
        let qs = if step % 2 == 0 { &wide } else { &narrow };
        let rotated: Vec<&[f32]> = qs.iter().cycle().skip(step).take(qs.len()).copied().collect();
        let ((), allocations, frees) = counted(|| searcher.search_round(&rotated, &params, &mut round));
        assert_eq!((allocations, frees), (0, 0), "step {step}");
        assert_eq!(round.capacities(), capacities, "step {step}");
    }
}

/// Rounds on a replicated index (the widened collector, the dedup and the
/// cut, per query, after the shared scan), built and loaded back.
#[test]
fn a_round_on_a_replicated_index_allocates_nothing() {
    for second in [SecondList::Closest, SecondList::Soar { lambda: 1.0 }] {
        let f = replicated_fixture(second);
        let codes = encode(&f, "residual", Tier2Kind::Residual, 6);
        for (name, params) in [
            ("tier 2", SearchParams::new(Budget::Fixed(6), KPRIME, K)),
            ("all lists, k' = N", SearchParams::new(Budget::Fixed(NLIST), N, K)),
            ("no rerank", SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(6), K, K) }),
        ] {
            assert_round_zero_alloc_on(&f.ivf, &f.queries, &codes, &params, &format!("replicated ({}), {name}", second.name()));
        }
    }
}

/// Rounds on a saved and loaded index (memory-mapped arrays, the first
/// touch of a page inside the shared scan), and the load generator's path:
/// `BatchedEngine` through the `Engine` trait with the scratch the engine
/// hands out, no warm-up round.
#[test]
fn a_round_on_a_loaded_index_and_the_batched_engine_allocate_nothing() {
    let queries = clustered(NQ, 2);
    let (_tmp, _base, _built, loaded) = saved_and_loaded("round", CodeParams { tier2_bits: 6, ..CodeParams::default() }, Verify::Shape);
    let codes = loaded.codes.as_ref().unwrap();
    assert!(codes.tier1.is_mapped() && codes.tier2.is_mapped());
    for params in [
        SearchParams::new(Budget::Fixed(6), KPRIME, K),
        SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 8 }, KPRIME, K),
    ] {
        assert_round_zero_alloc_on(&loaded, &queries, codes, &params, "loaded index");
    }

    for max_union_lists in [usize::MAX, 9] {
        let engine = BatchedEngine {
            searcher: Searcher::of(&loaded),
            params: SearchParams::new(Budget::Fixed(5), KPRIME, K),
            max_w: MAX_W,
            max_union_lists,
        };
        let coded = CodedEngine { searcher: engine.searcher, params: engine.params };
        let (mut scratch, mut plain) = (engine.new_scratch(), coded.new_scratch());
        let capacities = scratch.capacities();
        let mut recs = [WorkRecord::default(); MAX_W];
        let mut rec = WorkRecord::default();
        for (step, rows) in rounds(NQ).iter().enumerate() {
            let qs: Vec<&[f32]> = rows.iter().map(|&r| queries.row(r)).collect();
            let w = qs.len();
            let (n, allocations, frees) = counted(|| engine.search_round(&qs, K, &mut scratch, &mut recs[..w]));
            assert_eq!((n, allocations, frees), (K * w, 0, 0), "batched engine, step {step}");
            assert_eq!(scratch.capacities(), capacities, "batched engine, step {step}");
            // The default implementation (a loop over `search`) on the
            // coded engine: the unbatched arm of the same harness.
            let (n, allocations, frees) = counted(|| coded.search_round(&qs, K, &mut plain, &mut recs[..w]));
            assert_eq!((n, allocations, frees), (K * w, 0, 0), "coded engine round, step {step}");
            assert_eq!(scratch.hits(w - 1), plain.hits(), "step {step}");
            // And single queries through the batched engine, in between.
            let (n, allocations, frees) = counted(|| engine.search(qs[0], K, &mut scratch, &mut rec));
            assert_eq!((n, allocations, frees), (K, 0, 0), "batched engine, single query, step {step}");
        }
    }
}

/// One dequeue-and-answer step of the grouped worker; returns the group size.
#[allow(clippy::too_many_arguments)]
fn grouped_step<'q, E: Engine>(
    engine: &E,
    queue: &mut SchedQueue,
    g: usize,
    scope: GroupScope,
    round_of: &[u32],
    queries: &'q Matrix,
    scratch: &mut E::Scratch,
    recs: &mut Vec<u32>,
    qrefs: &mut Vec<&'q [f32]>,
    works: &mut [WorkRecord],
    counts: &mut [u32],
) -> usize {
    let n = match scope {
        GroupScope::Round => queue.pop_group(g, |a, b| round_of[a as usize] == round_of[b as usize], recs),
        // Cross-round groups: the next g in discipline order, any rounds.
        GroupScope::Queue => queue.pop_group_any(g, recs),
    };
    if n > 0 {
        qrefs.clear();
        qrefs.extend(recs.iter().map(|&r| queries.row(r as usize % queries.len())));
        let work = engine.search_round_counted(qrefs, K, scratch, &mut works[..n], &mut counts[..n]);
        assert!(work.list_loads <= work.list_scans && counts[..n].iter().all(|&c| c == K as u32));
    }
    n
}

/// The timed path of the load generator's grouped worker (`loadgen.rs`,
/// `worker_loop_grouped`), single-threaded so the per-thread counter sees
/// all of it: dequeue a group, gather its query references into the reused
/// buffer, answer it. Everything is sized before the first dequeue.
#[test]
fn the_grouped_dequeue_path_allocates_nothing() {
    let queries = clustered(NQ, 2);
    let (_tmp, _base, _built, loaded) = saved_and_loaded("grouped", CodeParams { tier2_bits: 6, ..CodeParams::default() }, Verify::Shape);
    let params = SearchParams::new(Budget::Fixed(5), KPRIME, K);
    // Rounds of 1, 3, 8, 5, 8, 2 sub-queries: records 0..27.
    let widths = [1u32, 3, 8, 5, 8, 2];
    let round_of: Vec<u32> = widths.iter().enumerate().flat_map(|(r, &w)| std::iter::repeat_n(r as u32, w as usize)).collect();
    for g in [1usize, 2, 4, 8] {
        for sched in [Sched::Fifo, Sched::RoundSrpt, Sched::Edf] {
            let batched = BatchedEngine { searcher: Searcher::of(&loaded), params, max_w: g, max_union_lists: usize::MAX };
            let coded = CodedEngine { searcher: batched.searcher, params };
            let (mut s_batched, mut s_coded) = (batched.new_scratch(), coded.new_scratch());
            let mut recs: Vec<u32> = Vec::with_capacity(g);
            let mut qrefs: Vec<&[f32]> = Vec::with_capacity(g);
            let mut works = vec![WorkRecord::default(); g];
            let mut counts = vec![0u32; g];
            for (batched_arm, scope) in [(true, GroupScope::Round), (false, GroupScope::Round), (true, GroupScope::Queue), (false, GroupScope::Queue)] {
                let mut queue = SchedQueue::with_capacity(sched, round_of.len(), widths.len(), 1_000, 5_000);
                let capacity = queue.capacity();
                let mut first = 0;
                for (r, &w) in widths.iter().enumerate() {
                    queue.push_round(10 * r as u64, first, w);
                    first += w;
                }
                let (mut dequeues, mut spanning) = (0, 0);
                let (served, allocations, frees) = counted(|| {
                    let mut served = 0;
                    loop {
                        let n = if batched_arm {
                            grouped_step(&batched, &mut queue, g, scope, &round_of, &queries, &mut s_batched, &mut recs, &mut qrefs, &mut works, &mut counts)
                        } else {
                            grouped_step(&coded, &mut queue, g, scope, &round_of, &queries, &mut s_coded, &mut recs, &mut qrefs, &mut works, &mut counts)
                        };
                        if n == 0 {
                            break served;
                        }
                        served += n;
                        dequeues += 1;
                        spanning += (round_of[recs[0] as usize] != round_of[recs[n - 1] as usize]) as usize;
                    }
                });
                let what = format!("g = {g}, {sched:?}, {scope:?}, {}", if batched_arm { "batched" } else { "coded" });
                // Round scope never spans rounds; queue scope fills every
                // group but the last (27 records queued at once).
                match scope {
                    GroupScope::Round => assert_eq!(spanning, 0, "{what}"),
                    GroupScope::Queue => assert_eq!((dequeues, spanning > 0), (round_of.len().div_ceil(g), g > 1), "{what}"),
                }
                assert_eq!((served, allocations, frees), (round_of.len(), 0, 0), "{what}");
                assert_eq!((recs.capacity(), qrefs.capacity(), queue.capacity()), (g, g, capacity), "{what}");
            }
        }
    }
}

/// The same timed path with the balanced split (`--group balanced`): the
/// group size comes from [`balanced_take`] on the head record, under the
/// dequeue. Three workers and a cap of 4 cut the rounds of 8 into 3 + 3 + 2,
/// so the batched engine's shared scan sees groups of three (the
/// three-query pass of the interleaved kernel). No allocator call for
/// either engine under any discipline, and the groups are the parts.
#[test]
fn the_balanced_dequeue_path_allocates_nothing() {
    let queries = clustered(NQ, 2);
    let (_tmp, _base, _built, loaded) = saved_and_loaded("balanced", CodeParams { tier2_bits: 6, ..CodeParams::default() }, Verify::Shape);
    // Every list probed: a list has as many members as its group.
    let params = SearchParams::new(Budget::Fixed(NLIST), KPRIME, K);
    let (c, cap) = (3usize, 4usize);
    let widths = [1u32, 3, 8, 5, 8, 2, 4];
    let want: [&[usize]; 7] = [&[1], &[1, 1, 1], &[3, 3, 2], &[2, 2, 1], &[3, 3, 2], &[1, 1], &[2, 1, 1]];
    let first_of: Vec<u32> = widths.iter().scan(0, |at, &w| { *at += w; Some(*at - w) }).collect();
    let round_of: Vec<u32> = widths.iter().enumerate().flat_map(|(r, &w)| std::iter::repeat_n(r as u32, w as usize)).collect();
    let batched = BatchedEngine { searcher: Searcher::of(&loaded), params, max_w: cap, max_union_lists: usize::MAX };
    let coded = CodedEngine { searcher: batched.searcher, params };
    let (mut s_batched, mut s_coded) = (batched.new_scratch(), coded.new_scratch());
    let mut recs: Vec<u32> = Vec::with_capacity(cap);
    let mut qrefs: Vec<&[f32]> = Vec::with_capacity(cap);
    let mut works = vec![WorkRecord::default(); cap];
    let mut counts = vec![0u32; cap];
    // The groups each dequeue returned, by round: sized before the count starts.
    let mut sizes: Vec<Vec<usize>> = widths.iter().map(|&w| Vec::with_capacity(w as usize)).collect();
    for sched in [Sched::Fifo, Sched::RoundSrpt, Sched::Edf] {
        for batched_arm in [true, false] {
            let mut queue = SchedQueue::with_capacity(sched, round_of.len(), widths.len(), 1_000, 5_000);
            let capacity = queue.capacity();
            for (r, &w) in widths.iter().enumerate() {
                queue.push_round(10 * r as u64, first_of[r], w);
            }
            sizes.iter_mut().for_each(Vec::clear);
            let mut loads = (0u32, 0u32);
            let (served, allocations, frees) = counted(|| {
                let mut served = 0;
                loop {
                    let n = queue.pop_group_by(
                        |rec| {
                            let r = round_of[rec as usize] as usize;
                            balanced_take(widths[r] as usize, (rec - first_of[r]) as usize, c, cap)
                        },
                        |a, b| round_of[a as usize] == round_of[b as usize],
                        &mut recs,
                    );
                    if n == 0 {
                        break served;
                    }
                    qrefs.clear();
                    qrefs.extend(recs.iter().map(|&r| queries.row(r as usize % queries.len())));
                    let work = if batched_arm {
                        batched.search_round_counted(&qrefs, K, &mut s_batched, &mut works[..n], &mut counts[..n])
                    } else {
                        coded.search_round_counted(&qrefs, K, &mut s_coded, &mut works[..n], &mut counts[..n])
                    };
                    assert!(counts[..n].iter().all(|&x| x == K as u32));
                    loads = (loads.0 + work.list_scans, loads.1 + work.list_loads);
                    sizes[round_of[recs[0] as usize] as usize].push(n);
                    served += n;
                }
            });
            let what = format!("balanced, {sched:?}, {}", if batched_arm { "batched" } else { "coded" });
            assert_eq!((served, allocations, frees), (round_of.len(), 0, 0), "{what}");
            assert_eq!((recs.capacity(), qrefs.capacity(), queue.capacity()), (cap, cap, capacity), "{what}");
            for (r, parts) in sizes.iter().enumerate() {
                assert_eq!(&parts[..], want[r], "{what}: round {r}");
            }
            // 30 sub-queries × NLIST lists; the batched engine loads each
            // group's lists once (17 groups), the coded engine every time.
            let groups = want.iter().map(|p| p.len() as u32).sum::<u32>();
            assert_eq!(loads.0, round_of.len() as u32 * NLIST as u32, "{what}");
            assert_eq!(loads.1, if batched_arm { groups * NLIST as u32 } else { loads.0 }, "{what}");
        }
    }
}
