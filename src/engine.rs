//! The `Engine` trait: the one seam between the load generator and whatever
//! is being measured (PLAN §4.2).
//!
//! The load generator ([`crate::loadgen`]) knows nothing about indexes. It
//! hands a worker thread a query vector and asks the engine to answer it. That
//! lets the *same* arrival schedule, queue and timing code drive:
//!
//! - [`NullEngine`]: burns a fixed amount of CPU and returns. Its latency
//!   distribution under load is the harness's own tail (queueing, wake-ups,
//!   scheduler noise), i.e. the floor below which no engine result means
//!   anything.
//! - [`FlatEngine`]: exact search, a slow engine with near-constant work.
//! - [`IvfEngine`]: the B1 index at a fixed `nprobe` (exact rows inside the
//!   probed lists).
//! - [`CodedEngine`]: the real pipeline (B4): route, budget, tier-1 kernel
//!   scan, tier-2 rerank, through [`Searcher`] and its [`Scratch`].
//! - later: FAISS through a C shim (P2).
//!
//! **Contract.** `search` is called by one worker at a time *per scratch*:
//! the engine itself is shared (`Sync`), every worker owns one `Scratch`
//! created once before the run starts. An engine that needs per-query
//! temporary memory should keep it in the scratch so the timed path does not
//! allocate. [`CodedEngine`] does: its queries allocate nothing
//! (`tests/zero_alloc.rs`). The two reference adapters, [`FlatEngine`] and
//! [`IvfEngine`], still allocate their heap and result vector per query
//! inside `flat::search` / `Ivf::search`. The harness itself never allocates
//! in the timed path.

use crate::flat;
use crate::io::Matrix;
use crate::ivf::{Ivf, QueryStats};
use crate::search::{Rerank, Scratch, SearchParams, Searcher, Tier2Kind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Per-query work and stage times, filled in by the engine. Field-for-field
/// compatible with [`QueryStats`]; engines that have nothing to report leave
/// the zeros in place. The load generator copies it into the query's record.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorkRecord {
    /// Lists scanned.
    pub lists_probed: u32,
    /// Vectors / codes scored: the quantity that sets scan time.
    pub codes_scanned: u32,
    /// Size of the largest list this query probed.
    pub largest_list: u32,
    /// Candidates actually handed to the rerank stage: the requested `k′`,
    /// or fewer when the probed lists hold fewer (0 for engines without a
    /// rerank).
    pub candidates: u32,
    /// Tier-2 records read by the rerank.
    pub tier2_reads: u32,
    /// Time to score centroids and choose lists.
    pub centroid_ns: u64,
    /// Time to build the per-query lookup tables of the tier-1 kernel and
    /// nothing else (0 for engines that build none). Not included in
    /// `scan_ns`; the anchor dots are in `scan_ns`, not here.
    pub lut_ns: u64,
    /// Time to scan the chosen lists.
    pub scan_ns: u64,
    /// Time to rerank the candidates (0 for engines without a rerank).
    pub rerank_ns: u64,
}

impl From<QueryStats> for WorkRecord {
    fn from(s: QueryStats) -> Self {
        Self {
            lists_probed: s.lists_probed,
            codes_scanned: s.codes_scanned,
            largest_list: s.largest_list,
            candidates: s.candidates,
            tier2_reads: s.tier2_reads,
            centroid_ns: s.centroid_ns,
            lut_ns: s.lut_ns,
            scan_ns: s.scan_ns,
            rerank_ns: s.rerank_ns,
        }
    }
}

/// Something that can answer a top-k query on one thread.
pub trait Engine: Sync {
    /// Per-worker mutable state, allocated once, reused for every query.
    type Scratch: Send;

    /// Short description for the run summary, e.g. `ivf(nlist=100,nprobe=16)`.
    fn describe(&self) -> String;

    fn new_scratch(&self) -> Self::Scratch;

    /// Answer one query. Overwrites `rec` and returns the number of results.
    fn search(&self, q: &[f32], k: usize, scratch: &mut Self::Scratch, rec: &mut WorkRecord) -> usize;
}

// ---------------------------------------------------------------------------
// NullEngine
// ---------------------------------------------------------------------------

/// Busy-spins for a fixed service time and returns nothing.
///
/// It spins rather than sleeps on purpose: a sleeping thread gives its core
/// back to the OS and measures timer and wake-up latency; a spinning thread
/// occupies the core exactly like a real scan would.
///
/// `stall` is fault injection for tests and for demonstrating coordinated
/// omission: the `n`-th call (0-based, counted across all workers) takes
/// `stall_for` instead of `service`.
pub struct NullEngine {
    pub service: Duration,
    stall: Option<(u64, Duration)>,
    calls: AtomicU64,
}

impl NullEngine {
    pub fn new(service: Duration) -> Self {
        Self { service, stall: None, calls: AtomicU64::new(0) }
    }

    /// Make call number `nth` (0-based) take `stall_for`.
    pub fn with_stall(mut self, nth: u64, stall_for: Duration) -> Self {
        self.stall = Some((nth, stall_for));
        self
    }
}

impl Default for NullEngine {
    /// PLAN §4.2: a fixed 100 µs spin.
    fn default() -> Self {
        Self::new(Duration::from_micros(100))
    }
}

/// Occupy the core for `d` of wall-clock time.
#[inline]
fn spin_for(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

impl Engine for NullEngine {
    type Scratch = ();

    fn describe(&self) -> String {
        format!("null(service_us={})", self.service.as_micros())
    }

    fn new_scratch(&self) {}

    fn search(&self, _q: &[f32], _k: usize, _scratch: &mut (), rec: &mut WorkRecord) -> usize {
        *rec = WorkRecord::default();
        let d = match self.stall {
            // The counter is only touched when fault injection is on, so the
            // default null engine shares no written cache line between workers.
            Some((nth, stall_for)) if self.calls.fetch_add(1, Ordering::Relaxed) == nth => stall_for,
            _ => self.service,
        };
        spin_for(d);
        0
    }
}

// ---------------------------------------------------------------------------
// FlatEngine
// ---------------------------------------------------------------------------

/// Exact brute-force search over a borrowed matrix.
pub struct FlatEngine<'a> {
    pub base: &'a Matrix,
}

impl Engine for FlatEngine<'_> {
    type Scratch = ();

    fn describe(&self) -> String {
        format!("flat(n={},dim={})", self.base.len(), self.base.dim)
    }

    fn new_scratch(&self) {}

    fn search(&self, q: &[f32], k: usize, _scratch: &mut (), rec: &mut WorkRecord) -> usize {
        let t = Instant::now();
        let hits = std::hint::black_box(flat::search(self.base, q, k));
        *rec = WorkRecord {
            lists_probed: 1,
            codes_scanned: self.base.len() as u32,
            largest_list: self.base.len() as u32,
            scan_ns: t.elapsed().as_nanos() as u64,
            ..WorkRecord::default()
        };
        hits.len()
    }
}

// ---------------------------------------------------------------------------
// IvfEngine
// ---------------------------------------------------------------------------

/// The B1 inverted-file index at a fixed `nprobe`. An adapter only: all the
/// search logic stays in [`Ivf::search`].
pub struct IvfEngine<'a> {
    pub ivf: &'a Ivf,
    pub nprobe: usize,
}

impl Engine for IvfEngine<'_> {
    /// The stats record lives in the scratch so the adapter adds no per-query
    /// state of its own.
    type Scratch = QueryStats;

    fn describe(&self) -> String {
        format!("ivf(nlist={},dim={},nprobe={})", self.ivf.nlist, self.ivf.dim, self.nprobe)
    }

    fn new_scratch(&self) -> QueryStats {
        QueryStats::default()
    }

    fn search(&self, q: &[f32], k: usize, scratch: &mut QueryStats, rec: &mut WorkRecord) -> usize {
        let hits = std::hint::black_box(self.ivf.search(q, k, self.nprobe, scratch));
        *rec = WorkRecord::from(*scratch);
        hits.len()
    }
}

// ---------------------------------------------------------------------------
// CodedEngine
// ---------------------------------------------------------------------------

/// The coded pipeline of [`crate::search`]: what onebit actually serves.
/// An adapter only: every decision is in `params`, every buffer in the
/// worker's [`Scratch`], all the logic in [`Searcher::search`].
pub struct CodedEngine<'a> {
    pub searcher: Searcher<'a>,
    /// Budget, `k′`, rerank mode. Its `k` sizes the scratch; the `k` of each
    /// query is the one the load generator passes to [`Engine::search`].
    pub params: SearchParams<'a>,
}

impl Engine for CodedEngine<'_> {
    type Scratch = Scratch;

    fn describe(&self) -> String {
        let (ivf, codes) = (self.searcher.ivf(), self.searcher.codes());
        let rerank = match (&self.params.rerank, codes.params.tier2) {
            (Rerank::Tier2, Some(Tier2Kind::Direct)) => format!("{}bit-direct", codes.params.tier2_bits),
            (Rerank::Tier2, Some(Tier2Kind::Residual)) => format!("{}bit-residual", codes.params.tier2_bits),
            (Rerank::Tier2, None) => "tier2-missing".to_string(),
            (Rerank::Exact(_), _) => "exact".to_string(),
            (Rerank::None, _) => "none".to_string(),
        };
        format!(
            "coded(nlist={},dim={},budget={:?},kprime={},rerank={rerank})",
            ivf.nlist, ivf.dim, self.params.budget, self.params.kprime
        )
    }

    /// Sized for `params`, so a worker's first query allocates nothing
    /// either (as long as the harness asks for `k ≤ params.k`).
    fn new_scratch(&self) -> Scratch {
        Scratch::with_capacity(&self.searcher, self.params.kprime, self.params.k)
    }

    fn search(&self, q: &[f32], k: usize, scratch: &mut Scratch, rec: &mut WorkRecord) -> usize {
        let params = SearchParams { k, ..self.params };
        let n = std::hint::black_box(self.searcher.search(q, &params, scratch)).len();
        *rec = WorkRecord::from(scratch.stats);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::ivf::IvfParams;
    use crate::search::CodeParams;

    /// Deterministic unit vectors, good enough to build a tiny index.
    fn toy_matrix(n: usize, dim: usize, seed: u64) -> Matrix {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let mut row: Vec<f32> = (0..dim)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x /= norm);
            data.extend(row);
        }
        Matrix::new(dim, data)
    }

    #[test]
    fn null_engine_spins_for_its_service_time() {
        let e = NullEngine::new(Duration::from_micros(200));
        let mut rec = WorkRecord { codes_scanned: 7, ..Default::default() };
        let t = Instant::now();
        let n = e.search(&[], 10, &mut (), &mut rec);
        assert!(t.elapsed() >= Duration::from_micros(200));
        assert_eq!(n, 0);
        assert_eq!(rec, WorkRecord::default(), "the record must be overwritten");
    }

    #[test]
    fn null_engine_stalls_exactly_one_call() {
        let e = NullEngine::new(Duration::from_micros(10)).with_stall(2, Duration::from_millis(5));
        let mut rec = WorkRecord::default();
        let mut took = Vec::new();
        for _ in 0..4 {
            let t = Instant::now();
            e.search(&[], 1, &mut (), &mut rec);
            took.push(t.elapsed());
        }
        assert!(took[2] >= Duration::from_millis(5));
        // Lower bounds only for the stalled call; the others just have to be
        // clearly shorter than it, even on a busy machine.
        assert!(took[0] < took[2] && took[1] < took[2] && took[3] < took[2]);
    }

    #[test]
    fn flat_engine_matches_flat_search() {
        let base = toy_matrix(300, 16, 1);
        let q = toy_matrix(1, 16, 2);
        let e = FlatEngine { base: &base };
        let mut rec = WorkRecord::default();
        assert_eq!(e.search(q.row(0), 10, &mut (), &mut rec), 10);
        assert_eq!(rec.codes_scanned, 300);
        assert!(rec.scan_ns > 0);
    }

    #[test]
    fn ivf_engine_reports_the_index_stats() {
        let base = toy_matrix(600, 16, 3);
        let q = toy_matrix(1, 16, 4);
        let ivf = Ivf::build(&base, &IvfParams::new(8, 1.2)).expect("build");
        let e = IvfEngine { ivf: &ivf, nprobe: 3 };
        let mut scratch = e.new_scratch();
        let mut rec = WorkRecord::default();
        let n = e.search(q.row(0), 5, &mut scratch, &mut rec);

        let mut want = QueryStats::default();
        let hits = ivf.search(q.row(0), 5, 3, &mut want);
        assert_eq!(n, hits.len());
        assert_eq!(rec.lists_probed, 3);
        // Work counters are deterministic; stage times are not.
        assert_eq!(
            (rec.lists_probed, rec.codes_scanned, rec.largest_list),
            (want.lists_probed, want.codes_scanned, want.largest_list)
        );
    }

    #[test]
    fn coded_engine_is_the_searcher_and_fills_every_work_field() {
        let base = toy_matrix(600, 16, 3);
        let queries = toy_matrix(5, 16, 4);
        let ivf = Ivf::build(&base, &IvfParams { codes: Some(CodeParams::default()), ..IvfParams::new(8, 1.2) })
            .expect("build");
        let searcher = Searcher::of(&ivf);
        let params = SearchParams::new(Budget::Fixed(3), 40, 5);
        let e = CodedEngine { searcher, params };
        assert_eq!(e.describe(), "coded(nlist=8,dim=16,budget=Fixed(3),kprime=40,rerank=4bit-residual)");

        let mut scratch = e.new_scratch();
        let mut reference = Scratch::new(&searcher);
        let mut rec = WorkRecord::default();
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            // The harness's k (7) overrides the engine's own (5).
            assert_eq!(e.search(q, 7, &mut scratch, &mut rec), 7);
            let want = searcher.search(q, &SearchParams { k: 7, ..params }, &mut reference).to_vec();
            assert_eq!(scratch.hits(), want);
            // Work counters are deterministic; stage times are not.
            let st = reference.stats;
            assert_eq!(
                (rec.lists_probed, rec.codes_scanned, rec.largest_list, rec.candidates, rec.tier2_reads),
                (st.lists_probed, st.codes_scanned, st.largest_list, st.candidates, st.tier2_reads)
            );
            assert_eq!((rec.lists_probed, rec.candidates, rec.tier2_reads), (3, 40, 40));
            // Stage times are copied through. Their sum is positive; a single
            // stage of this 16-d toy can be shorter than one tick of the
            // clock (42 ns on Apple silicon) and read 0, which made a
            // per-stage `> 0` fail about one run in five.
            assert_eq!(
                (rec.centroid_ns, rec.lut_ns, rec.scan_ns, rec.rerank_ns),
                (scratch.stats.centroid_ns, scratch.stats.lut_ns, scratch.stats.scan_ns, scratch.stats.rerank_ns)
            );
            assert!(rec.centroid_ns + rec.lut_ns + rec.scan_ns + rec.rerank_ns > 0);
        }
        let none = CodedEngine { searcher, params: SearchParams { rerank: Rerank::None, ..params } };
        assert!(none.describe().ends_with("rerank=none)"));
    }
}
