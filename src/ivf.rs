//! Balanced inverted-file (IVF) index: milestone B1 of PLAN.md (§2.3, §2.5).
//!
//! **Idea.** Split the N vectors into `nlist` lists, each owned by a unit
//! "centroid". A query scores every centroid, picks the `nprobe` best lists
//! and scans only those. [`Ivf::search`] scores inside a list with exact f32
//! rows; the 32-byte-code path (B2) lives in [`crate::search`] and reuses this
//! partition.
//!
//! **Input.** The build reads vectors through the [`Rows`] trait, one row at
//! a time into a per-thread buffer. It works the same on an in-memory f32
//! [`Matrix`] and on a memory-mapped f16 file ([`crate::io::F16Matrix`]), and
//! never needs the whole collection as f32 in RAM. The only full-precision
//! copy the index can hold is the optional list-ordered one
//! ([`IvfParams::store_rows`]).
//!
//! **Why "balanced".** A query's cost is the number of vectors in the lists it
//! probes, so the *largest* list sets the latency tail. Plain k-means on text
//! embeddings gives a few lists several times the mean size. This build caps
//! every list at `L_max = ceil(slack · N / nlist)` vectors, and it enforces
//! the cap *inside* every k-means iteration, so the centroids are trained for
//! the partition that will actually be used.
//!
//! **Build pipeline** (one function per step, in this order in the file):
//! 1. [`SplitMix64`]            seeded PRNG: sampling, init, perturbations.
//! 2. [`top_centroids`]         top-8 centroids per vector (parallel).
//! 3. [`assign_with_capacity`]  regret-ordered greedy assignment (serial).
//! 4. [`group_by_list`]         counting sort of ids into CSR lists.
//! 5. [`list_means`]            per-list mean of the members (parallel).
//! 6. [`train_centroids`]       balanced spherical k-means = loop over 2–5.
//! 7. [`Ivf::build`]            train, assign all N, pack (ids, anchors, and
//!    optionally rows and codes) in list order.
//!
//! **Determinism.** For a fixed seed the index is byte-identical whatever the
//! thread count. Every parallel step is a pure per-item map (each output slot
//! is written by exactly one task and depends only on its own inputs); every
//! step where order matters (greedy assignment, floating-point sums) runs in a
//! fixed order. Ties are always broken by the lower index.
//!
//! **Invariant tested below.** With `nprobe = nlist` the result is
//! bit-identical to [`crate::flat::search`], because the same `dot` is applied
//! to the same f32 rows and [`TopK`] breaks ties by id, not by arrival order.

use crate::buf::Buf;
use crate::flat::dot;
use crate::io::{Matrix, Rows};
use crate::search::{CodeParams, Codes};
use crate::topk::{Hit, TopK};
use rayon::prelude::*;
use std::fmt;
use std::time::{Duration, Instant};

/// How many nearest centroids are kept per vector during assignment
/// (PLAN §2.3 item 3). A vector whose `TOP_M` best lists are all full falls
/// back to the best list that still has room.
pub const TOP_M: usize = 8;

/// Size of the perturbation used when an empty cluster is re-seeded by
/// splitting the largest one: the two halves' centroids are moved `±SPLIT_EPS`
/// along a random unit direction (about ±0.6° for unit centroids).
const SPLIT_EPS: f32 = 1e-2;

// ---------------------------------------------------------------------------
// 1. Seeded PRNG
// ---------------------------------------------------------------------------

/// SplitMix64 (Steele, Lea & Flood 2014): a 64-bit counter pushed through a
/// bit mixer. Ten lines, passes BigCrush, and avoids a `rand` dependency. Not
/// cryptographic; we only need reproducible sampling.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        // Step the counter by the 64-bit golden-ratio constant (odd, so the
        // counter visits all 2^64 states), then scramble it.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n`. Multiply-shift (Lemire) instead of `% n`:
    /// treat the 64 random bits as a fraction in [0, 1) and scale by `n`. The
    /// bias is at most n / 2^64, which is irrelevant for sampling.
    pub fn below(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Uniform f32 in [-1, 1). Uses the top 24 bits, which is all an f32
    /// mantissa can hold, so every output is exactly representable.
    pub fn next_f32_signed(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

/// Scale `v` to unit length in place and return its original norm. A zero
/// vector is left untouched (the caller decides what that means).
fn normalize(v: &mut [f32]) -> f32 {
    let norm = dot(v, v).sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
    norm
}

// ---------------------------------------------------------------------------
// Parameters and errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct IvfParams {
    /// Number of lists (clusters).
    pub nlist: usize,
    /// Capacity slack: no list may hold more than `ceil(slack · N / nlist)`
    /// vectors. `1.0` forces perfectly equal lists, `f64::INFINITY` disables
    /// the constraint (plain spherical k-means + argmax assignment).
    ///
    /// f64, not f32: the value goes straight into the capacity formula, and
    /// the f32 nearest to 1.2 is 1.2000000477, which turns
    /// 1.2 · 99000 / 100 = 1188 into 1188.00005 and rounds up to 1189.
    pub slack: f64,
    /// Training rows per list. The k-means sample is
    /// `min(train_sample_per_list · nlist, max_train, N)` rows.
    pub train_sample_per_list: usize,
    /// Upper bound on the training sample.
    pub max_train: usize,
    /// k-means iterations.
    pub iters: usize,
    /// Seed for sampling, initialisation and split perturbations.
    pub seed: u64,
    /// Keep a full-precision (f32) copy of every row, in list order.
    ///
    /// Needed by [`Ivf::search`] (exact scoring inside lists: the B1 baseline
    /// and the reference the tests compare against). The coded path does not
    /// use it. At 8.8M × 256 it is 9 GB, so large builds turn it off.
    ///
    /// The copy is f32, not f16: with f32 rows `nprobe = nlist` is
    /// bit-identical to exact search on the input, which is the strongest
    /// test the index has. An f16 copy would halve the memory but turn that
    /// equality into an approximation. A build that cannot afford 4 bytes per
    /// value should not store rows at all, and re-rank from the mmap'd f16
    /// file by id instead ([`crate::search::Rerank::Exact`]).
    pub store_rows: bool,
    /// Also compute tier-1 codes and tier-2 records at build time (B2).
    /// `None` builds the partition only.
    pub codes: Option<CodeParams>,
}

impl IvfParams {
    /// PLAN §2.3 defaults: 64 training rows per list (max 1M), 10 iterations.
    /// Rows are stored and no codes are computed, i.e. the B1 index.
    pub fn new(nlist: usize, slack: f64) -> Self {
        Self {
            nlist,
            slack,
            train_sample_per_list: 64,
            max_train: 1_000_000,
            iters: 10,
            seed: 0,
            store_rows: true,
            codes: None,
        }
    }
}

/// Reasons a build is refused. Returned rather than panicking so a caller
/// (the bench binary, a future server) can print a clear message.
#[derive(Debug, Clone, PartialEq)]
pub enum IvfError {
    /// `nlist` was 0.
    ZeroLists,
    /// Fewer vectors than lists: at least one list would be empty by
    /// construction and k-means cannot be initialised with distinct points.
    TooFewVectors { n: usize, nlist: usize },
    /// `slack` must be ≥ 1 (below 1 the lists cannot hold all N vectors).
    /// NaN is rejected here too.
    BadSlack(f64),
    /// Ids are stored as `u32`.
    TooManyVectors(usize),
    /// Row `row` of the base matrix contains a NaN or an infinity. Such a
    /// row has no meaningful score against any centroid, so it is refused up
    /// front instead of being silently filed in list 0.
    NonFiniteRow { row: usize },
}

impl fmt::Display for IvfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IvfError::ZeroLists => write!(f, "nlist must be at least 1"),
            IvfError::TooFewVectors { n, nlist } => {
                write!(f, "cannot build {nlist} lists from only {n} vectors (need n >= nlist)")
            }
            IvfError::BadSlack(s) => {
                write!(f, "slack must be >= 1.0 (or infinity for unconstrained), got {s}")
            }
            IvfError::TooManyVectors(n) => write!(f, "{n} vectors do not fit in u32 ids"),
            IvfError::NonFiniteRow { row } => {
                write!(f, "base row {row} contains a non-finite value (NaN or infinity)")
            }
        }
    }
}

impl std::error::Error for IvfError {}

/// `L_max = ceil(slack · n / nlist)`, clamped to `n`.
///
/// PLAN §2.3 has a factor `(1 + β)` for the replication budget; β = 0 until
/// boundary replication (T2) exists. Infinite slack gives `n`, i.e. "a list
/// may hold everything", which is the unconstrained case.
///
/// For any `slack ≥ 1`, `nlist · L_max ≥ n`, so a feasible assignment exists.
pub fn list_capacity(n: usize, nlist: usize, slack: f64) -> usize {
    let exact = slack * n as f64 / nlist as f64;
    // +inf (unconstrained) and anything at or above n mean "no cap". Checked
    // before the cast, because casting +inf to usize would saturate.
    if exact >= n as f64 {
        return n;
    }
    // Decimal slacks are not exact in binary, so a value that is an integer
    // on paper (1.2 · 99000 / 100 = 1188) can come out a few ulps above it,
    // and a bare `ceil` would then give 1189. Shaving a relative 1e-12 off
    // before rounding up absorbs that error; it only changes the answer for a
    // slack specified to more than 12 significant digits.
    let cap = (exact * (1.0 - 1e-12)).ceil() as usize;
    // Never below ceil(n / nlist), the smallest cap that can hold all n
    // points. Integer arithmetic, so feasibility does not rest on the float.
    cap.max(n.div_ceil(nlist))
}

/// Anonymous (heap) memory [`Ivf::build`] holds at each phase, in bytes,
/// from the sizes of the arrays alive in that phase. The source rows are not
/// in here: an [`crate::io::F16Matrix`] is a mapped file whose pages the OS
/// can drop, which is [`BuildMemory::source_mapped`].
///
/// The point of the estimate is to know **before** a build whether it fits:
/// `build-index --estimate` prints it, and the build prints the measured footprint
/// next to it afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildMemory {
    /// k-means: the row permutation (4 B × n), the f32 training sample
    /// (`S × dim × 4`) and its per-iteration assignment (80 B × S).
    pub train: u64,
    /// Final assignment: top-8 (index, score) per vector (64 B) plus the
    /// regret, the order and the list of each vector (12 B).
    pub assign: u64,
    /// Tier-1 encoding at its peak: ids and `list_of` (8 B), row-major codes
    /// and their transposed blocks (2 × dim/8), scales as f32 and f16 (6 B).
    /// With `store_rows`, the f32 copy of every row is in here too.
    pub encode_tier1: u64,
    /// Tier-2 encoding and the finished index: ids, `list_of`, scales
    /// (10 B), tier-1 blocks (dim/8, padded to whole blocks per list) and
    /// the tier-2 records.
    pub finished: u64,
    /// Size of an f16 source file of this shape (`n × dim × 2`): mapped,
    /// counted in RSS while resident, reclaimable by the OS at any time.
    pub source_mapped: u64,
}

impl BuildMemory {
    /// The largest phase: what the build needs as real memory.
    pub fn peak_anonymous(&self) -> u64 {
        self.train.max(self.assign).max(self.encode_tier1).max(self.finished)
    }
}

/// Estimate the memory of building `n` vectors of `dim` dimensions with `p`.
/// See [`BuildMemory`] for what each phase counts. Small arrays
/// (`nlist`-sized) are included; allocator overhead and thread stacks (a few
/// MB) are not.
pub fn estimate_build_memory(n: usize, dim: usize, p: &IvfParams) -> BuildMemory {
    let (n, dim, nlist) = (n as u64, dim as u64, p.nlist as u64);
    let m = TOP_M.min(p.nlist) as u64;
    let sample = (p.train_sample_per_list as u64).saturating_mul(nlist).min(p.max_train as u64).min(n).max(nlist.min(n));
    // Centroids, anchors, per-list means: a few `nlist × dim` f32 matrices.
    let routing = 3 * nlist * dim * 4;
    let rows = if p.store_rows { n * dim * 4 } else { 0 };
    let (code_bytes, tier2_bytes) = match &p.codes {
        Some(c) => {
            let tier2 = if c.tier2.is_some() { (dim * c.tier2_bits as u64).div_ceil(8) + 4 } else { 0 };
            (dim / 8, tier2)
        }
        None => (0, 0),
    };
    // Each list is padded to whole 32-code blocks: at most 31 codes per list.
    let blocks = (n + 31 * nlist) * code_bytes;
    BuildMemory {
        train: 4 * n + sample * (dim * 4 + m * 8 + 16) + routing,
        assign: n * (m * 8 + 12) + routing,
        encode_tier1: rows + 8 * n + routing + if code_bytes > 0 { n * code_bytes + blocks + 6 * n } else { 0 },
        finished: rows + 8 * n + routing + if code_bytes > 0 { blocks + 2 * n + n * tier2_bytes } else { 0 },
        source_mapped: n * dim * 2,
    }
}

// ---------------------------------------------------------------------------
// 2. Top-m centroids per vector
// ---------------------------------------------------------------------------

/// For each point, its `m` best centroids by inner product, best first.
/// Stored as two flat `n × m` arrays (structure-of-arrays, no per-point Vec).
struct TopCentroids {
    m: usize,
    /// `idx[i*m + r]` = index of point i's rank-r centroid.
    idx: Vec<u32>,
    /// `score[i*m + r]` = its inner product with point i.
    score: Vec<f32>,
}

/// Score every point against every centroid and keep the best
/// `m = min(TOP_M, nlist)` per point. Order: score descending, ties by lower
/// centroid index.
///
/// Cost: `n · nlist · dim` multiply-adds. This is the dominant cost of the
/// whole build, so it is the part that runs in parallel. Each point writes
/// only its own `m` output slots and reads only shared immutable data, so the
/// result does not depend on the thread count.
///
/// `for_each_init` gives every worker thread one row buffer, created once:
/// rows are read into it through [`Rows::row_into`], so nothing is allocated
/// per point.
fn top_centroids<R: Rows + ?Sized>(points: &R, centroids: &Matrix) -> TopCentroids {
    let (n, dim) = (points.len(), points.dim());
    let nlist = centroids.len();
    let m = TOP_M.min(nlist);
    let mut idx = vec![0u32; n * m];
    let mut score = vec![f32::NEG_INFINITY; n * m];

    let per_point = idx.par_chunks_mut(m).zip(score.par_chunks_mut(m)).enumerate();
    per_point.for_each_init(
        || vec![0f32; dim],
        |x, (i, (best_idx, best_score))| {
            points.row_into(i, x);
            for c in 0..nlist {
                let s = dot(centroids.row(c), x);
                // Insertion into a tiny sorted array. The comparison is strict and
                // centroids are visited in increasing index, so an equal score
                // never overtakes an earlier (lower-index) centroid.
                if s > best_score[m - 1] {
                    let mut r = m - 1;
                    while r > 0 && s > best_score[r - 1] {
                        best_score[r] = best_score[r - 1];
                        best_idx[r] = best_idx[r - 1];
                        r -= 1;
                    }
                    best_score[r] = s;
                    best_idx[r] = c as u32;
                }
            }
        },
    );
    TopCentroids { m, idx, score }
}

// ---------------------------------------------------------------------------
// 3. Capacity-constrained assignment
// ---------------------------------------------------------------------------

/// Output of [`assign_with_capacity`].
struct Assignment {
    /// `list[i]` = the list point i was assigned to.
    list: Vec<u32>,
    /// Points that did not get their best (top-1) centroid.
    not_top1: usize,
    /// Points that got none of their top-m centroids (the fallback path).
    /// Counted inside `not_top1` as well.
    beyond_top_m: usize,
    /// Sum over points of ⟨x, centroid of its list⟩: the k-means objective
    /// (as a sum; divide by n for the mean cosine).
    score_sum: f64,
    /// Time spent placing the `beyond_top_m` points (part of the caller's
    /// assignment time).
    fallback_time: Duration,
}

/// Greedy assignment of every point to a centroid such that no list exceeds
/// `cap` members (PLAN §2.3 item 3).
///
/// **Order: decreasing regret.** A point's regret is `s1 − s2`, the score it
/// loses if it is denied its best list and has to take its second best.
/// Points that would lose the most choose first; points that sit on a boundary
/// (regret ≈ 0) choose last, because pushing them to their second choice is
/// almost free. Ties are broken by point id so the order is a strict total
/// order and the result is deterministic.
///
/// **Choice.** Each point takes the best of its top-m lists that still has
/// room. If all m are full it takes the best list in `open`, the set of lists
/// that still have room. `open` only shrinks, so this costs `|open| · dim`
/// per fallback point rather than a rescan of all `nlist` centroids, and it
/// is only paid by the points that overflow (reported as `beyond_top_m`).
///
/// With `cap ≥ n` no list ever fills, every point takes its rank-0 centroid,
/// and the function is plain argmax assignment.
///
/// Serial on purpose: each decision depends on the list sizes left by all
/// earlier decisions. It is `O(n log n)` for the sort plus `O(n · m)` for the
/// loop, which is negligible next to [`top_centroids`].
fn assign_with_capacity<R: Rows + ?Sized>(
    points: &R,
    centroids: &Matrix,
    top: &TopCentroids,
    cap: usize,
) -> Assignment {
    let n = points.len();
    let nlist = centroids.len();
    let m = top.m;
    assert!(
        cap.checked_mul(nlist).is_none_or(|total| total >= n),
        "capacity {cap} x {nlist} lists cannot hold {n} points"
    );

    // Regret per point. With a single list there is no second choice; any
    // constant works because the order then falls back to the id.
    let regret: Vec<f32> =
        (0..n).map(|i| if m > 1 { top.score[i * m] - top.score[i * m + 1] } else { 0.0 }).collect();
    let mut order: Vec<u32> = (0..n as u32).collect();
    // The comparator is a strict total order (ids are unique), so an unstable
    // parallel sort still has exactly one possible result.
    order.par_sort_unstable_by(|&a, &b| {
        regret[b as usize].total_cmp(&regret[a as usize]).then_with(|| a.cmp(&b))
    });

    let mut size = vec![0usize; nlist];
    // `open` = lists with room. `open_pos[c]` = position of list c inside
    // `open`, so a list that fills up is removed in O(1) with `swap_remove`.
    // `swap_remove` scrambles the order of `open`, which is fine: the fallback
    // below breaks score ties by list index, not by position.
    let mut open: Vec<u32> = (0..nlist as u32).collect();
    let mut open_pos: Vec<u32> = (0..nlist as u32).collect();

    let mut list = vec![0u32; n];
    let (mut not_top1, mut beyond_top_m, mut score_sum) = (0usize, 0usize, 0f64);
    let mut fallback_time = Duration::ZERO;
    // Row buffer for the fallback path, the only place this loop needs the
    // vector itself rather than its precomputed top-m scores.
    let mut x = vec![0f32; points.dim()];

    for &i in &order {
        let i = i as usize;
        let (my_idx, my_score) = (&top.idx[i * m..(i + 1) * m], &top.score[i * m..(i + 1) * m]);

        // Best of this point's own top-m that still has room.
        let own_choice = (0..m).find(|&r| size[my_idx[r] as usize] < cap);
        let (c, s) = match own_choice {
            Some(r) => {
                not_top1 += (r > 0) as usize;
                (my_idx[r], my_score[r])
            }
            None => {
                // All m are full: best list that still has room. `open` is
                // non-empty because total capacity ≥ n and this point is not
                // placed yet.
                not_top1 += 1;
                beyond_top_m += 1;
                let t = Instant::now();
                points.row_into(i, &mut x);
                let mut best = (f32::NEG_INFINITY, u32::MAX);
                for &c in &open {
                    let s = dot(centroids.row(c as usize), &x);
                    if s > best.0 || (s == best.0 && c < best.1) {
                        best = (s, c);
                    }
                }
                assert!(best.1 != u32::MAX, "no list with room left");
                fallback_time += t.elapsed();
                (best.1, best.0)
            }
        };

        list[i] = c;
        score_sum += s as f64;
        let c = c as usize;
        size[c] += 1;
        if size[c] == cap {
            // List c is now full: remove it from `open`, and tell the list
            // that `swap_remove` moved into its slot where it now lives.
            let pos = open_pos[c] as usize;
            open.swap_remove(pos);
            if let Some(&moved) = open.get(pos) {
                open_pos[moved as usize] = pos as u32;
            }
        }
    }
    Assignment { list, not_top1, beyond_top_m, score_sum, fallback_time }
}

// ---------------------------------------------------------------------------
// 4–5. CSR grouping and per-list means
// ---------------------------------------------------------------------------

/// Counting sort of point ids by list. Returns CSR `(offsets, ids)`:
/// list c owns `ids[offsets[c]..offsets[c+1]]`, in increasing id order.
/// Two passes over `assign`, `O(n + nlist)`, serial (it is a memory-bound
/// scatter; not worth parallelising).
fn group_by_list(assign: &[u32], nlist: usize) -> (Vec<usize>, Vec<u32>) {
    // Pass 1: count members, then prefix-sum the counts into start offsets.
    let mut offsets = vec![0usize; nlist + 1];
    for &c in assign {
        offsets[c as usize + 1] += 1;
    }
    for c in 0..nlist {
        offsets[c + 1] += offsets[c];
    }
    // Pass 2: drop each id at its list's write cursor. Ids are visited in
    // increasing order, so each list ends up sorted by id.
    let mut cursor = offsets[..nlist].to_vec();
    let mut ids = vec![0u32; assign.len()];
    for (i, &c) in assign.iter().enumerate() {
        ids[cursor[c as usize]] = i as u32;
        cursor[c as usize] += 1;
    }
    (offsets, ids)
}

/// Arithmetic mean of each list's members (`nlist × dim`, **not** normalised).
/// An empty list gets an all-zero row; callers must handle that.
///
/// Parallel over lists. Each list's sum runs over its members in stored (id)
/// order with f64 accumulators, so the result is independent of the thread
/// count and accurate to well below f32 precision.
fn list_means<R: Rows + ?Sized>(points: &R, offsets: &[usize], ids: &[u32]) -> Matrix {
    let dim = points.dim();
    let nlist = offsets.len() - 1;
    let mut means = vec![0f32; nlist * dim];
    means.par_chunks_mut(dim).enumerate().for_each_init(
        // Per worker thread: one f64 accumulator and one row buffer.
        || (vec![0f64; dim], vec![0f32; dim]),
        |(acc, row), (c, mean)| {
            let members = &ids[offsets[c]..offsets[c + 1]];
            if members.is_empty() {
                return; // row stays zero
            }
            acc.fill(0.0);
            for &id in members {
                points.row_into(id as usize, row);
                for (a, &x) in acc.iter_mut().zip(row.iter()) {
                    *a += x as f64;
                }
            }
            let inv = 1.0 / members.len() as f64;
            for (out, a) in mean.iter_mut().zip(acc.iter()) {
                *out = (a * inv) as f32;
            }
        },
    );
    Matrix::new(dim, means)
}

// ---------------------------------------------------------------------------
// 6. Balanced spherical k-means
// ---------------------------------------------------------------------------

/// Train `nlist` unit centroids on a seeded sample of `base`.
///
/// *Spherical*: centroids are re-normalised after every update, because we
/// score by inner product on unit vectors (cosine). *Balanced*: the assignment
/// step is [`assign_with_capacity`], not argmax, so each centroid is the mean
/// of a list that respects the cap. If we trained with argmax and capped only
/// at the end, the centroids would sit where the unconstrained clusters are,
/// and the overflow of every dense cluster would be dumped into lists whose
/// centroids know nothing about it.
///
/// Returns the centroids and the objective (mean cosine between a sample
/// point and the centroid of its list) measured at each iteration.
fn train_centroids<R: Rows + ?Sized>(base: &R, p: &IvfParams) -> (Matrix, Vec<f32>) {
    let (n, dim, nlist) = (base.len(), base.dim(), p.nlist);
    let mut rng = SplitMix64::new(p.seed);

    // --- Sample S distinct rows: a partial Fisher–Yates shuffle. After step
    // i, `perm[..=i]` is a uniform random (i+1)-subset in random order. The
    // sample is at least `nlist` rows so there is one init point per list.
    let s = p.train_sample_per_list.saturating_mul(nlist).min(p.max_train).min(n).max(nlist);
    let mut perm: Vec<u32> = (0..n as u32).collect();
    for i in 0..s {
        let j = i + rng.below(n - i);
        perm.swap(i, j);
    }
    // Copy the sample into one contiguous f32 matrix: every iteration scans
    // it fully, so sequential memory beats chasing ids through `base` (and,
    // for an f16 source, the conversion is paid once instead of per
    // iteration). At most `max_train` rows: 1 GB at the default 1M × 256.
    let mut data = vec![0f32; s * dim];
    data.par_chunks_mut(dim).zip(perm[..s].par_iter()).for_each(|(dst, &id)| base.row_into(id as usize, dst));
    let sample = Matrix::new(dim, data);

    // --- Init: the first `nlist` sample rows. They are distinct *rows* (the
    // shuffle has no repeats) in random order. If two rows hold the same
    // vector, one of the twin clusters ends up empty and is re-seeded below.
    let mut centroids = Matrix::new(dim, sample.data[..nlist * dim].to_vec());
    for c in 0..nlist {
        normalize(&mut centroids.data[c * dim..(c + 1) * dim]);
    }

    // The cap scaled to the sample: same slack, S points instead of N.
    let cap = list_capacity(s, nlist, p.slack);
    let mut objective = Vec::with_capacity(p.iters);

    for it in 0..p.iters {
        // Assignment step (capacity enforced here, every iteration).
        let top = top_centroids(&sample, &centroids);
        let a = assign_with_capacity(&sample, &centroids, &top, cap);
        let obj = (a.score_sum / s as f64) as f32;
        objective.push(obj);
        eprintln!(
            "kmeans iter {:>2}/{}: mean cosine {obj:.5}, not-top1 {:.2}%, beyond-top{} {:.2}% (fallback {:.2?})",
            it + 1,
            p.iters,
            100.0 * a.not_top1 as f64 / s as f64,
            top.m,
            100.0 * a.beyond_top_m as f64 / s as f64,
            a.fallback_time,
        );

        // Update step: centroid = normalised mean of its members.
        let (offsets, ids) = group_by_list(&a.list, nlist);
        let means = list_means(&sample, &offsets, &ids);
        let mut sizes: Vec<usize> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        for c in 0..nlist {
            if sizes[c] == 0 {
                continue; // handled by the split below
            }
            let row = &mut centroids.data[c * dim..(c + 1) * dim];
            let old = row.to_vec();
            row.copy_from_slice(means.row(c));
            if normalize(row) == 0.0 {
                // Members cancel out exactly (possible only for degenerate
                // data): a zero mean has no direction, keep the old centroid.
                row.copy_from_slice(&old);
            }
        }

        // Empty clusters: split the largest. Both halves get the big
        // cluster's centroid nudged in opposite directions, so the next
        // iteration's assignment step divides its members between them and
        // its update step moves the two centroids apart. `sizes` is updated
        // as if the split were even, so that several empty clusters split
        // different large clusters rather than the same one.
        //
        // Not on the last iteration: there is no later iteration to train the
        // two halves, so a split there would ship two centroids 2·SPLIT_EPS
        // apart, and the final pass would cut one list in two almost at
        // random. An empty cluster then simply keeps its previous centroid.
        let last_iteration = it + 1 == p.iters;
        for e in 0..nlist {
            if sizes[e] != 0 {
                continue;
            }
            if last_iteration {
                eprintln!("kmeans iter {:>2}/{}: list {e} empty, kept its previous centroid", it + 1, p.iters);
                continue;
            }
            // Largest cluster; `max_by_key` returns the last maximum, so
            // iterate in reverse to break ties by the lowest index.
            let big = (0..nlist).rev().max_by_key(|&c| sizes[c]).expect("nlist >= 1");
            let mut dir: Vec<f32> = (0..dim).map(|_| rng.next_f32_signed()).collect();
            normalize(&mut dir);
            let big_centroid = centroids.row(big).to_vec();
            for (c, sign) in [(e, 1.0f32), (big, -1.0f32)] {
                let row = &mut centroids.data[c * dim..(c + 1) * dim];
                for ((out, &b), &d) in row.iter_mut().zip(&big_centroid).zip(&dir) {
                    *out = b + sign * SPLIT_EPS * d;
                }
                normalize(row);
            }
            sizes[e] = sizes[big] / 2;
            sizes[big] -= sizes[e];
            eprintln!("kmeans iter {:>2}/{}: list {e} empty, split list {big}", it + 1, p.iters);
        }
    }
    (centroids, objective)
}

// ---------------------------------------------------------------------------
// 7. The index
// ---------------------------------------------------------------------------

/// What the build measured (PLAN §2.3 exit metrics that do not need queries).
#[derive(Debug, Clone)]
pub struct BuildStats {
    pub n: usize,
    pub nlist: usize,
    /// `L_max` used for the final assignment (`n` when unconstrained).
    pub capacity: usize,
    pub min_list: usize,
    /// Upper median of the list sizes.
    pub median_list: usize,
    pub max_list: usize,
    pub mean_list: f64,
    /// `max_list / mean_list`: 1.0 is perfectly balanced.
    pub max_over_mean: f64,
    /// % of vectors whose list is not their best-scoring centroid.
    pub pct_not_top1: f64,
    /// % of vectors whose list is outside their top-`TOP_M` centroids.
    pub pct_beyond_top_m: f64,
    /// Mean cosine to the assigned centroid on the training sample, per
    /// k-means iteration.
    pub objective: Vec<f32>,
    /// Mean cosine to the assigned centroid over all N, final assignment.
    pub final_objective: f32,
    /// Build time per phase.
    pub train_time: Duration,
    /// Final pass: top-8 centroids for all N (parallel).
    pub score_time: Duration,
    /// Final pass: regret sort + greedy assignment (serial).
    pub assign_time: Duration,
    /// The part of `assign_time` spent on the points beyond their top-8
    /// (the fallback of [`assign_with_capacity`]).
    pub fallback_time: Duration,
    /// CSR grouping, anchors, and the row copy if rows are stored.
    pub pack_time: Duration,
    /// Tier-1 and tier-2 encoding (zero when no codes were requested).
    pub encode_time: Duration,
}

impl fmt::Display for BuildStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "ivf build: n={} nlist={} L_max={}", self.n, self.nlist, self.capacity)?;
        writeln!(
            f,
            "  list sizes: min={} median={} max={} mean={:.1} max/mean={:.3}",
            self.min_list, self.median_list, self.max_list, self.mean_list, self.max_over_mean
        )?;
        writeln!(
            f,
            "  not in top-1 centroid: {:.2}%   beyond top-{}: {:.2}%   mean cosine to centroid: {:.4}",
            self.pct_not_top1, TOP_M, self.pct_beyond_top_m, self.final_objective
        )?;
        write!(
            f,
            "  time: train={:.2?} score={:.2?} assign={:.2?} (fallback {:.2?}) pack={:.2?} encode={:.2?}",
            self.train_time, self.score_time, self.assign_time, self.fallback_time, self.pack_time, self.encode_time
        )
    }
}

/// Per-query stats record (PLAN §2.5 item 7). The caller owns it and passes
/// it in, so recording never allocates. Both search paths overwrite every
/// field; the exact path ([`Ivf::search`]) has no candidate stage, so it
/// leaves `candidates`, `tier2_reads` and `rerank_ns` at zero.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QueryStats {
    /// Lists scanned: `nprobe` after clamping, or what the budget rule
    /// chose ([`crate::budget::Budget`]).
    pub lists_probed: u32,
    /// Vectors scored in those lists: the quantity that sets scan time.
    pub codes_scanned: u32,
    /// Size of the largest list this query probed.
    pub largest_list: u32,
    /// Candidates the tier-1 scan handed to the rerank stage: `k′`, or fewer
    /// when the probed lists hold fewer than `k′` vectors.
    pub candidates: u32,
    /// Tier-2 records read by the rerank (0 for the other rerank modes).
    pub tier2_reads: u32,
    /// Time to score all centroids and select the lists to probe.
    pub centroid_ns: u64,
    /// Time to build the per-query lookup tables of the tier-1 kernel
    /// ([`crate::kernel::LutU8`]) and **nothing else**. 0 on paths that
    /// build none (exact rows, the scalar estimator, Hamming).
    ///
    /// PLAN §2.5 words this stage as "anchors and lookup table". That is not
    /// what is timed here: the anchor dots are computed inside the scan
    /// loop, one per probed list, and are part of `scan_ns`.
    pub lut_ns: u64,
    /// Time to scan the probed lists. On the coded path this is everything
    /// between routing and the rerank except `lut_ns`: the query rotation
    /// and sign code, the `⟨q, anchor⟩` dot of each probed list, the kernel,
    /// the candidate collector and its final selection.
    pub scan_ns: u64,
    /// Time to re-rank the candidates.
    pub rerank_ns: u64,
}

/// The index, in CSR layout: list c owns positions
/// `offsets[c]..offsets[c+1]` of `ids`, of the rows of `vecs` (if stored) and
/// of the tier-1 codes (if computed).
///
/// One probe is therefore one sequential scan over contiguous memory, with no
/// pointer chasing back into the original (id-ordered) data.
pub struct Ivf {
    pub dim: usize,
    pub nlist: usize,
    /// `nlist + 1` list boundaries, in vectors.
    pub offsets: Vec<usize>,
    /// Original ids in list order (increasing id inside each list).
    pub ids: Buf<u32>,
    /// The inverse map: `list_of[id]` = the list that holds vector `id`.
    /// Indexed by id, so it is "warm" data like tier 2: read only for the few
    /// hundred rerank candidates (the residual tier-2 variant needs each
    /// candidate's anchor), never during the scan.
    pub list_of: Buf<u32>,
    /// The f32 rows copied into list order: `vecs.row(j)` belongs to
    /// `ids[j]`. `None` when built with `store_rows = false`; see
    /// [`IvfParams::store_rows`] for why it is optional and why it is f32.
    pub vecs: Option<Matrix>,
    /// Unit centroids (`nlist × dim`) from k-means: used for routing, both at
    /// build time (assignment) and at query time (list selection).
    pub centroids: Matrix,
    /// Un-normalised mean of each list's *final* members (`nlist × dim`). B2
    /// encodes each vector as a residual `x − anchor`; the true mean is the
    /// point that minimises the summed squared residual, and normalising it
    /// would move it away from the members. An empty list (possible only when
    /// the final pass leaves a trained centroid without members) gets its
    /// centroid as anchor.
    pub anchors: Matrix,
    /// Tier-1 codes and tier-2 records, when built with
    /// [`IvfParams::codes`]. They can also be computed afterwards with
    /// [`Codes::encode`], which is how the bench puts several encoders on one
    /// partition.
    pub codes: Option<Codes>,
    /// A 64-bit hash of the partition (`nlist`, `offsets`, `ids`), computed
    /// once at build time. [`Codes`] remembers the fingerprint of the index
    /// it was encoded for and checks it on every query, so codes can never
    /// be silently used with a different partition (where every position `j`
    /// would mean another vector).
    pub fingerprint: u64,
    pub stats: BuildStats,
}

/// FNV-1a over the partition's layout, one 64-bit word at a time: xor the
/// word in, multiply by the FNV prime. Not cryptographic; it only has to make
/// an accidental match between two different partitions implausible.
pub(crate) fn partition_fingerprint(nlist: usize, offsets: &[usize], ids: &[u32]) -> u64 {
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let words = std::iter::once(nlist as u64)
        .chain(offsets.iter().map(|&o| o as u64))
        .chain(ids.iter().map(|&id| id as u64));
    words.fold(FNV_OFFSET, |hash, word| (hash ^ word).wrapping_mul(FNV_PRIME))
}

impl Ivf {
    /// Build the index. `base` rows are expected to be unit vectors (cosine =
    /// inner product). The search result is exact for any input, but the
    /// clustering quality assumes it.
    ///
    /// `base` is any [`Rows`] source. Peak memory beyond the source itself:
    /// the training sample (≤ `max_train` f32 rows), `n × 8` (index, score)
    /// pairs for the assignment (64 bytes per vector), and whatever
    /// `store_rows` / `codes` ask the index to keep.
    pub fn build<R: Rows + ?Sized>(base: &R, p: &IvfParams) -> Result<Self, IvfError> {
        let (n, dim, nlist) = (base.len(), base.dim(), p.nlist);
        if nlist == 0 {
            return Err(IvfError::ZeroLists);
        }
        if n < nlist {
            return Err(IvfError::TooFewVectors { n, nlist });
        }
        // Written so that NaN fails the test too.
        if !(p.slack >= 1.0) {
            return Err(IvfError::BadSlack(p.slack));
        }
        if n > u32::MAX as usize {
            return Err(IvfError::TooManyVectors(n));
        }
        // One pass over the data, before any expensive work. `position_first`
        // returns the lowest offending row whatever the thread count. (An f16
        // file can hold NaN and infinity just like f32.)
        let bad_row = (0..n)
            .into_par_iter()
            .map_init(
                || vec![0f32; dim],
                |row, i| {
                    base.row_into(i, row);
                    row.iter().any(|x| !x.is_finite())
                },
            )
            .position_first(|non_finite| non_finite);
        if let Some(row) = bad_row {
            return Err(IvfError::NonFiniteRow { row });
        }

        // Phase 1: train centroids on a sample, capacity inside the loop.
        let t = Instant::now();
        let (centroids, objective) = train_centroids(base, p);
        let train_time = t.elapsed();

        // Phase 2: assign all N vectors under the same slack.
        let t = Instant::now();
        let top = top_centroids(base, &centroids);
        let score_time = t.elapsed();

        let t = Instant::now();
        let capacity = list_capacity(n, nlist, p.slack);
        let a = assign_with_capacity(base, &centroids, &top, capacity);
        let assign_time = t.elapsed();
        // 64 bytes per vector that nothing below needs: release them before
        // the encoder allocates the codes.
        drop(top);

        // Phase 3: pack. Group ids by list, compute the anchors from the final
        // membership and, if asked to, copy the rows into list order.
        let t = Instant::now();
        let (offsets, ids) = group_by_list(&a.list, nlist);
        let vecs = p.store_rows.then(|| {
            let mut data = vec![0f32; n * dim];
            data.par_chunks_mut(dim).zip(ids.par_iter()).for_each(|(dst, &id)| base.row_into(id as usize, dst));
            Matrix::new(dim, data)
        });
        let mut anchors = list_means(base, &offsets, &ids);
        for c in 0..nlist {
            if offsets[c] == offsets[c + 1] {
                anchors.data[c * dim..(c + 1) * dim].copy_from_slice(centroids.row(c));
            }
        }
        let pack_time = t.elapsed();

        let mut sizes: Vec<usize> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        sizes.sort_unstable();
        let mean_list = n as f64 / nlist as f64;
        let stats = BuildStats {
            n,
            nlist,
            capacity,
            min_list: sizes[0],
            median_list: sizes[nlist / 2],
            max_list: sizes[nlist - 1],
            mean_list,
            max_over_mean: sizes[nlist - 1] as f64 / mean_list,
            pct_not_top1: 100.0 * a.not_top1 as f64 / n as f64,
            pct_beyond_top_m: 100.0 * a.beyond_top_m as f64 / n as f64,
            objective,
            final_objective: (a.score_sum / n as f64) as f32,
            train_time,
            score_time,
            assign_time,
            fallback_time: a.fallback_time,
            pack_time,
            encode_time: Duration::ZERO,
        };
        let fingerprint = partition_fingerprint(nlist, &offsets, &ids);
        let mut ivf =
            Self {
                dim,
                nlist,
                offsets,
                ids: ids.into(),
                list_of: a.list.into(),
                vecs,
                centroids,
                anchors,
                codes: None,
                fingerprint,
                stats,
            };

        // Phase 4 (optional): tier-1 codes and tier-2 records. Encoding needs
        // only the finished partition (ids, list_of, anchors), so it is a
        // separate step over a complete `Ivf`.
        if let Some(code_params) = &p.codes {
            let t = Instant::now();
            ivf.codes = Some(Codes::encode(&ivf, base, code_params));
            ivf.stats.encode_time = t.elapsed();
        }
        Ok(ivf)
    }

    /// Number of vectors in list `c`.
    pub fn list_len(&self, c: usize) -> usize {
        self.offsets[c + 1] - self.offsets[c]
    }

    /// Stage 1 of every search path: score all centroids and return the best
    /// `nprobe` lists as `(centroid score, list)`, best first. `nprobe` is
    /// clamped to `1..=nlist`.
    ///
    /// Allocates the score vector. This is the routing of the exact-rows
    /// path ([`Ivf::search`]) and the reference in tests; the coded query
    /// path routes inside [`crate::search::Searcher`], with the same order
    /// and no allocation (its buffers live in the worker's `Scratch`).
    pub fn route(&self, q: &[f32], nprobe: usize) -> Vec<(f32, u32)> {
        assert_eq!(q.len(), self.dim, "query dimension mismatch");
        let nprobe = nprobe.clamp(1, self.nlist);
        let mut scored: Vec<(f32, u32)> =
            (0..self.nlist).map(|c| (dot(self.centroids.row(c), q), c as u32)).collect();
        // Score descending, ties by lower list index: a strict total order, so
        // the selected set is unique and "top p" ⊂ "top p+1" for every p
        // (which is what makes recall monotone in nprobe).
        let best_first = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        if nprobe < self.nlist {
            // Partial selection: O(nlist) to move the best `nprobe` to the
            // front, instead of O(nlist log nlist) for a full sort.
            scored.select_nth_unstable_by(nprobe - 1, best_first);
            scored.truncate(nprobe);
        }
        // Scan the most promising list first. The result does not depend on
        // scan order (TopK breaks ties by id); best-first fills the heap with
        // strong candidates early, which threshold pruning (B3) relies on.
        scored.sort_unstable_by(best_first);
        scored
    }

    /// The stored f32 rows, or a clear panic if the index was built without.
    pub fn stored_rows(&self) -> &Matrix {
        self.vecs.as_ref().expect("this index was built with store_rows = false: exact in-list search needs the rows")
    }

    /// Top-k by inner product among the `nprobe` lists whose centroids score
    /// highest for `q`, scoring with the stored f32 rows (exact inside the
    /// probed lists). `nprobe` is clamped to `1..=nlist`. Panics if the index
    /// was built with `store_rows = false`.
    ///
    /// Hits come back best first, ties by lower id. With `nprobe = nlist` the
    /// result is bit-identical to `flat::search` on the original matrix.
    ///
    /// Timing costs three `Instant::now()` calls per query (tens of
    /// nanoseconds each), which is noise next to the scan, so it is always on.
    pub fn search(&self, q: &[f32], k: usize, nprobe: usize, stats: &mut QueryStats) -> Vec<Hit> {
        let vecs = self.stored_rows();

        // --- Stage 1: route. Score every centroid, keep the best `nprobe`.
        let t0 = Instant::now();
        let probes = self.route(q, nprobe);
        let t1 = Instant::now();

        // --- Stage 2: scan the probed lists with exact f32 scores.
        let mut top = TopK::new(k);
        let (mut scanned, mut largest) = (0usize, 0usize);
        for &(_, c) in &probes {
            let (start, end) = (self.offsets[c as usize], self.offsets[c as usize + 1]);
            for j in start..end {
                // Same argument order as flat::search, so the bits match.
                top.push(dot(vecs.row(j), q), self.ids[j]);
            }
            scanned += end - start;
            largest = largest.max(end - start);
        }
        let hits = top.into_sorted();
        let t2 = Instant::now();

        *stats = QueryStats {
            lists_probed: probes.len() as u32,
            codes_scanned: scanned as u32,
            largest_list: largest as u32,
            centroid_ns: (t1 - t0).as_nanos() as u64,
            scan_ns: (t2 - t1).as_nanos() as u64,
            ..QueryStats::default()
        };
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat;
    use std::collections::HashSet;

    const SLACKS: [f64; 3] = [1.05, 1.5, f64::INFINITY];

    /// `n` random unit vectors (uniform cube, projected to the sphere).
    fn random_unit(n: usize, dim: usize, seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(seed);
        let mut data: Vec<f32> = (0..n * dim).map(|_| rng.next_f32_signed()).collect();
        for row in data.chunks_mut(dim) {
            normalize(row);
        }
        Matrix::new(dim, data)
    }

    /// Unit vectors from a skewed mixture: cluster j is picked with weight
    /// 1/(j+1), so plain k-means produces very unequal lists and the capacity
    /// constraint has real work to do.
    fn skewed_clusters(n: usize, dim: usize, n_centers: usize, seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(seed);
        let centers = random_unit(n_centers, dim, seed ^ 0xC0FFEE);
        let weights: Vec<f64> = (0..n_centers).map(|j| 1.0 / (j + 1) as f64).collect();
        let total: f64 = weights.iter().sum();
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let mut u = (rng.below(1 << 30) as f64 / (1u64 << 30) as f64) * total;
            let mut j = 0;
            while j + 1 < n_centers && u >= weights[j] {
                u -= weights[j];
                j += 1;
            }
            let mut row: Vec<f32> =
                centers.row(j).iter().map(|&c| c + 0.08 * rng.next_f32_signed()).collect();
            normalize(&mut row);
            data.extend_from_slice(&row);
        }
        Matrix::new(dim, data)
    }

    /// Heavy ties: only `distinct` different vectors, each repeated many
    /// times, with coordinates in {-1, 0, 1}. All scores are small integers,
    /// exact in f32, so many candidates tie at the k-th place and the result
    /// depends entirely on tie-breaking. Deliberately not normalised: the
    /// `ivf == flat` invariant must hold for any input, not just unit vectors.
    fn tied_vectors(n: usize, dim: usize, distinct: usize, seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(seed);
        let protos: Vec<f32> = (0..distinct * dim).map(|_| rng.below(3) as f32 - 1.0).collect();
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let p = rng.below(distinct);
            data.extend_from_slice(&protos[p * dim..(p + 1) * dim]);
        }
        Matrix::new(dim, data)
    }

    fn params(nlist: usize, slack: f64, seed: u64) -> IvfParams {
        IvfParams { seed, ..IvfParams::new(nlist, slack) }
    }

    /// Ids and score *bits* of a hit list: `==` on f32 would also accept
    /// -0.0 vs 0.0, and we claim bit-identical.
    fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
    }

    fn assert_exhaustive_probe_equals_flat(base: &Matrix, queries: &Matrix, nlist: usize, k: usize) {
        for slack in SLACKS {
            let ivf = Ivf::build(base, &params(nlist, slack, 7)).unwrap();
            let mut st = QueryStats::default();
            for qi in 0..queries.len() {
                let q = queries.row(qi);
                let got = ivf.search(q, k, nlist, &mut st);
                let want = flat::search(base, q, k);
                assert_eq!(bits(&got), bits(&want), "slack {slack}, query {qi}");
                assert_eq!(st.codes_scanned as usize, base.len());
                assert_eq!(st.lists_probed as usize, nlist);
            }
        }
    }

    #[test]
    fn splitmix64_matches_reference_vectors() {
        // First outputs of the reference C implementation for seed 0.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
        for _ in 0..1000 {
            assert!(rng.below(7) < 7);
            let x = rng.next_f32_signed();
            assert!((-1.0..1.0).contains(&x));
        }
    }

    #[test]
    fn exhaustive_probe_is_bit_identical_to_flat() {
        let base = random_unit(3000, 32, 1);
        let queries = random_unit(50, 32, 2);
        assert_exhaustive_probe_equals_flat(&base, &queries, 16, 10);
    }

    #[test]
    fn exhaustive_probe_is_bit_identical_to_flat_with_duplicates_and_ties() {
        // 3000 rows but only 60 distinct vectors: ~50 exact duplicates each,
        // and integer scores. k = 70 cuts through a block of tied duplicates,
        // which the capacity constraint has spread over several lists.
        let base = tied_vectors(3000, 32, 60, 3);
        let queries = tied_vectors(50, 32, 60, 3); // same prototypes
        assert_exhaustive_probe_equals_flat(&base, &queries, 16, 70);
        assert_exhaustive_probe_equals_flat(&base, &queries, 16, 10);
    }

    #[test]
    fn lists_partition_the_ids() {
        for base in [random_unit(3000, 32, 4), skewed_clusters(3000, 32, 12, 5)] {
            for slack in SLACKS {
                let ivf = Ivf::build(&base, &params(16, slack, 1)).unwrap();
                // Offsets: start at 0, end at N, never decrease.
                assert_eq!(ivf.offsets.len(), 17);
                assert_eq!(ivf.offsets[0], 0);
                assert_eq!(*ivf.offsets.last().unwrap(), 3000);
                assert!(ivf.offsets.windows(2).all(|w| w[0] <= w[1]));
                // Every id exactly once.
                assert_eq!(ivf.ids.len(), 3000);
                let mut sorted = ivf.ids.to_vec();
                sorted.sort_unstable();
                assert!(sorted.iter().enumerate().all(|(i, &id)| id == i as u32));
                // Rows travelled with their ids.
                assert_eq!(ivf.stored_rows().len(), 3000);
                for (j, &id) in ivf.ids.iter().enumerate() {
                    assert_eq!(ivf.stored_rows().row(j), base.row(id as usize));
                }
                // The id -> list map is the inverse of the CSR layout.
                for c in 0..16 {
                    for j in ivf.offsets[c]..ivf.offsets[c + 1] {
                        assert_eq!(ivf.list_of[ivf.ids[j] as usize], c as u32);
                    }
                }
                // Stats agree with the layout.
                let sizes: Vec<usize> = (0..16).map(|c| ivf.list_len(c)).collect();
                assert_eq!(ivf.stats.max_list, *sizes.iter().max().unwrap());
                assert_eq!(ivf.stats.min_list, *sizes.iter().min().unwrap());
            }
        }
    }

    #[test]
    fn capacity_is_respected() {
        let base = skewed_clusters(4000, 32, 12, 6);
        // Unconstrained reference: the skew must be real, otherwise the
        // finite-slack assertions below would pass vacuously.
        let free = Ivf::build(&base, &params(20, f64::INFINITY, 1)).unwrap();
        assert!(free.stats.max_over_mean > 1.5, "test data not skewed: {}", free.stats.max_over_mean);
        assert_eq!(free.stats.pct_not_top1, 0.0);

        // L_max written out by hand (slack · 4000 / 20 = slack · 200), not
        // taken from `list_capacity`, so a bug in the formula cannot hide.
        for (slack, l_max) in [(1.0, 200usize), (1.05, 210), (1.2, 240), (1.5, 300)] {
            let ivf = Ivf::build(&base, &params(20, slack, 1)).unwrap();
            assert_eq!(ivf.stats.capacity, l_max, "slack {slack}");
            for c in 0..20 {
                assert!(ivf.list_len(c) <= l_max, "slack {slack}: list {c} has {} > {l_max}", ivf.list_len(c));
            }
            // The skewed data fills at least one list to the cap, so the
            // reported balance is exactly the slack.
            assert_eq!(ivf.stats.max_list, l_max, "slack {slack}");
            assert_eq!(ivf.stats.max_over_mean, slack, "slack {slack}");
        }
        // slack = 1 with nlist | N means every list is exactly N / nlist.
        let exact = Ivf::build(&base, &params(20, 1.0, 1)).unwrap();
        assert!((0..20).all(|c| exact.list_len(c) == 200));
    }

    #[test]
    fn build_memory_estimate_for_ms_marco() {
        // The B5 build: 8,841,823 x 256, 2,200 lists, 6-bit tier 2, no rows.
        let codes = CodeParams { tier2_bits: 6, ..CodeParams::default() };
        let p = IvfParams { store_rows: false, codes: Some(codes), ..IvfParams::new(2200, 1.2) };
        let m = estimate_build_memory(8_841_823, 256, &p);
        let gb = |b: u64| b as f64 / 1e9;
        // The finished index dominates: 196 B of tier 2 + 32 B of tier 1 +
        // 10 B of ids / list_of / scale per vector, about 2.1 GB.
        assert_eq!(m.peak_anonymous(), m.finished);
        assert!((gb(m.finished) - 2.11).abs() < 0.02, "{}", gb(m.finished));
        // 76 B per vector during assignment.
        assert!((gb(m.assign) - 0.68).abs() < 0.02, "{}", gb(m.assign));
        assert!(gb(m.train) < 0.25 && gb(m.encode_tier1) < 0.75);
        assert_eq!(m.source_mapped, 8_841_823 * 512);
        // 8-bit tier 2 adds 64 B per vector; stored rows add 1 KB per vector.
        let eight = IvfParams { codes: Some(CodeParams { tier2_bits: 8, ..codes }), ..p.clone() };
        assert_eq!(estimate_build_memory(8_841_823, 256, &eight).finished - m.finished, 8_841_823 * 64);
        let with_rows = IvfParams { store_rows: true, ..p.clone() };
        assert_eq!(estimate_build_memory(8_841_823, 256, &with_rows).finished - m.finished, 8_841_823 * 1024);
        // No codes: only the partition.
        let bare = IvfParams { store_rows: false, ..IvfParams::new(2200, 1.2) };
        assert!(gb(estimate_build_memory(8_841_823, 256, &bare).finished) < 0.1);
    }

    #[test]
    fn list_capacity_formula() {
        assert_eq!(list_capacity(1000, 10, 1.0), 100);
        assert_eq!(list_capacity(1001, 10, 1.0), 101); // ceil
        assert_eq!(list_capacity(1000, 10, 1.5), 150);
        assert_eq!(list_capacity(1000, 10, f64::INFINITY), 1000);
        assert_eq!(list_capacity(1000, 10, 50.0), 1000); // clamped to n
        // Decimal slacks whose product is an integer on paper must not round
        // up. (As an f32, 1.2 gave 1189 here.)
        assert_eq!(list_capacity(99_000, 100, 1.2), 1188);
        assert_eq!(list_capacity(99_000, 100, 1.05), 1040); // 1039.5 -> ceil
        assert_eq!(list_capacity(8_800_000, 8_800, 1.2), 1200);
        assert_eq!(list_capacity(6_400, 100, 1.05), 68); // 67.2 -> ceil
        // Whatever the slack, all n points must fit.
        for (n, nlist) in [(99_000, 316), (1001, 10), (7, 3)] {
            for slack in [1.0, 1.05, 1.2, 1.5] {
                assert!(list_capacity(n, nlist, slack) * nlist >= n);
            }
        }
    }

    #[test]
    fn unconstrained_assignment_is_argmax() {
        let base = skewed_clusters(3000, 32, 12, 8);
        let ivf = Ivf::build(&base, &params(16, f64::INFINITY, 3)).unwrap();
        assert_eq!(ivf.stats.pct_not_top1, 0.0);
        assert_eq!(ivf.stats.pct_beyond_top_m, 0.0);
        for c in 0..16 {
            for j in ivf.offsets[c]..ivf.offsets[c + 1] {
                // Independent argmax: best score, ties to the lower index.
                let x = ivf.stored_rows().row(j);
                let mut best = (f32::NEG_INFINITY, usize::MAX);
                for cc in 0..16 {
                    let s = dot(ivf.centroids.row(cc), x);
                    if s > best.0 {
                        best = (s, cc);
                    }
                }
                assert_eq!(best.1, c, "id {} is not in its argmax list", ivf.ids[j]);
            }
        }
    }

    /// Direct test of the fallback path. All points are the same vector, so
    /// they all have the same top-8; once those 8 lists are full the rest
    /// must go to the best *open* list, i.e. the 9th, then 10th, ... best.
    #[test]
    fn overflow_beyond_top_m_goes_to_best_open_list() {
        let (n, nlist, cap) = (120, 12, 10);
        let x = random_unit(1, 16, 9);
        let points = Matrix::new(16, x.data.repeat(n));
        let centroids = random_unit(nlist, 16, 10);
        let top = top_centroids(&points, &centroids);
        assert_eq!(top.m, TOP_M);
        let a = assign_with_capacity(&points, &centroids, &top, cap);

        // Lists ranked by score for the (single) point.
        let mut ranked: Vec<u32> = (0..nlist as u32).collect();
        ranked.sort_by(|&p, &q| {
            dot(centroids.row(q as usize), x.row(0)).total_cmp(&dot(centroids.row(p as usize), x.row(0)))
        });
        // Regret ties everywhere, so points are processed in id order and
        // fill the lists in rank order, `cap` at a time.
        for i in 0..n {
            assert_eq!(a.list[i], ranked[i / cap], "point {i}");
        }
        assert_eq!(a.beyond_top_m, n - TOP_M * cap);
        assert_eq!(a.not_top1, n - cap);
    }

    #[test]
    fn same_seed_same_index_regardless_of_threads() {
        let base = skewed_clusters(3000, 32, 12, 11);
        let build_with = |threads: usize, seed: u64| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| Ivf::build(&base, &params(16, 1.05, seed)).unwrap())
        };
        let a = build_with(1, 42);
        for threads in [2, 7] {
            let b = build_with(threads, 42);
            // Compare bits, not values: determinism means byte-identical.
            let as_bits = |m: &Matrix| m.data.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!(as_bits(&a.centroids), as_bits(&b.centroids));
            assert_eq!(as_bits(&a.anchors), as_bits(&b.anchors));
            assert_eq!(a.offsets, b.offsets);
            assert_eq!(a.ids, b.ids);
        }
        // And the seed matters: a different one gives a different index.
        let c = build_with(1, 43);
        assert_ne!(a.centroids.data, c.centroids.data);
    }

    #[test]
    fn anchors_are_member_means_and_centroids_are_unit() {
        let base = skewed_clusters(3000, 32, 12, 12);
        for slack in SLACKS {
            let ivf = Ivf::build(&base, &params(16, slack, 5)).unwrap();
            for c in 0..16 {
                let norm = dot(ivf.centroids.row(c), ivf.centroids.row(c)).sqrt();
                assert!((norm - 1.0).abs() < 1e-5, "centroid {c} norm {norm}");

                let members = ivf.offsets[c]..ivf.offsets[c + 1];
                assert!(!members.is_empty());
                // Independent mean, computed from the *original* matrix by id.
                let mut mean = vec![0f64; 32];
                for j in members.clone() {
                    for (m, &x) in mean.iter_mut().zip(base.row(ivf.ids[j] as usize)) {
                        *m += x as f64;
                    }
                }
                for (d, m) in mean.iter().enumerate() {
                    let want = (m / members.len() as f64) as f32;
                    assert!((ivf.anchors.row(c)[d] - want).abs() < 1e-5);
                }
                // Un-normalised: the mean of distinct unit vectors is shorter than 1.
                assert!(dot(ivf.anchors.row(c), ivf.anchors.row(c)) < 1.0);
            }
        }
    }

    #[test]
    fn recall_is_monotone_in_nprobe() {
        // The probed sets are nested (top-p lists ⊂ top-(p+1) lists), so each
        // query's recall can only grow with nprobe. Checked per query, which
        // is stronger than checking the mean.
        let k = 10;
        for seed in 0..4u64 {
            let base = skewed_clusters(2000, 24, 10, 100 + seed);
            let queries = random_unit(30, 24, 200 + seed);
            let slack = SLACKS[seed as usize % 3];
            let ivf = Ivf::build(&base, &params(20, slack, seed)).unwrap();
            let mut st = QueryStats::default();
            for qi in 0..queries.len() {
                let q = queries.row(qi);
                let truth: HashSet<u32> = flat::search(&base, q, k).iter().map(|h| h.id).collect();
                let (mut prev_recall, mut prev_scanned) = (0usize, 0u32);
                for nprobe in 1..=20 {
                    let hits = ivf.search(q, k, nprobe, &mut st);
                    let found = hits.iter().filter(|h| truth.contains(&h.id)).count();
                    assert!(found >= prev_recall, "seed {seed} query {qi} nprobe {nprobe}");
                    assert!(st.codes_scanned >= prev_scanned);
                    (prev_recall, prev_scanned) = (found, st.codes_scanned);
                }
                assert_eq!(prev_recall, k, "nprobe = nlist must find everything");
            }
        }
    }

    #[test]
    fn query_stats_describe_the_probed_lists() {
        let base = random_unit(2000, 16, 13);
        let ivf = Ivf::build(&base, &params(10, 1.2, 1)).unwrap();
        let q = base.row(17);
        let mut st = QueryStats::default();
        ivf.search(q, 5, 3, &mut st);
        // Recompute the three best lists independently.
        let mut order: Vec<usize> = (0..10).collect();
        order.sort_by(|&a, &b| dot(ivf.centroids.row(b), q).total_cmp(&dot(ivf.centroids.row(a), q)));
        let sizes: Vec<usize> = order[..3].iter().map(|&c| ivf.list_len(c)).collect();
        assert_eq!(st.lists_probed, 3);
        assert_eq!(st.codes_scanned as usize, sizes.iter().sum::<usize>());
        assert_eq!(st.largest_list as usize, *sizes.iter().max().unwrap());
    }

    #[test]
    fn nprobe_is_clamped() {
        let base = random_unit(1000, 16, 14);
        let ivf = Ivf::build(&base, &params(8, 1.2, 1)).unwrap();
        let q = base.row(3);
        let mut st_all = QueryStats::default();
        let mut st_over = QueryStats::default();
        let mut st_zero = QueryStats::default();
        let all = ivf.search(q, 10, 8, &mut st_all);
        let over = ivf.search(q, 10, 1_000_000, &mut st_over);
        assert_eq!(bits(&all), bits(&over));
        assert_eq!(st_over.lists_probed, 8);
        assert_eq!(st_over.codes_scanned, 1000);
        // nprobe = 0 is treated as 1 rather than returning nothing.
        let zero = ivf.search(q, 10, 0, &mut st_zero);
        assert_eq!(st_zero.lists_probed, 1);
        assert_eq!(zero.len(), 10);
        assert_eq!(st_all.lists_probed, 8);
    }

    #[test]
    fn single_list_equals_flat() {
        let base = random_unit(500, 16, 15);
        let queries = random_unit(20, 16, 16);
        for slack in SLACKS {
            let ivf = Ivf::build(&base, &params(1, slack, 1)).unwrap();
            assert_eq!(ivf.offsets, vec![0, 500]);
            let mut st = QueryStats::default();
            for qi in 0..queries.len() {
                let got = ivf.search(queries.row(qi), 10, 1, &mut st);
                assert_eq!(bits(&got), bits(&flat::search(&base, queries.row(qi), 10)));
            }
        }
    }

    #[test]
    fn as_many_lists_as_vectors_still_partitions() {
        // The smallest legal N: one vector per list on average.
        let base = random_unit(40, 8, 17);
        let ivf = Ivf::build(&base, &params(40, 1.0, 1)).unwrap();
        assert!((0..40).all(|c| ivf.list_len(c) == 1));
        let mut st = QueryStats::default();
        let got = ivf.search(base.row(5), 3, 40, &mut st);
        assert_eq!(bits(&got), bits(&flat::search(&base, base.row(5), 3)));
    }

    #[test]
    fn bad_inputs_are_clear_errors() {
        let base = random_unit(10, 8, 18);
        let err = |nlist, slack| Ivf::build(&base, &params(nlist, slack, 1)).err().unwrap();
        assert_eq!(err(11, 1.2), IvfError::TooFewVectors { n: 10, nlist: 11 });
        assert_eq!(err(0, 1.2), IvfError::ZeroLists);
        assert_eq!(err(4, 0.9), IvfError::BadSlack(0.9));
        assert!(matches!(err(4, f64::NAN), IvfError::BadSlack(_)));
        assert!(err(11, 1.2).to_string().contains("need n >= nlist"));
    }

    #[test]
    fn non_finite_rows_are_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut base = random_unit(200, 8, 19);
            // Poison one value in row 137 and one in row 150: the error must
            // name the first bad row.
            base.data[137 * 8 + 3] = bad;
            base.data[150 * 8] = bad;
            for slack in SLACKS {
                let err = Ivf::build(&base, &params(4, slack, 1)).err().unwrap();
                assert_eq!(err, IvfError::NonFiniteRow { row: 137 });
                assert!(err.to_string().contains("row 137"));
            }
        }
    }

    #[test]
    fn empty_cluster_in_last_iteration_is_not_split() {
        // 40 copies of one vector and 4 lists, unconstrained: every point
        // goes to list 0 (lowest index wins the tie), lists 1..3 are empty in
        // every iteration. With a single iteration, that iteration is the
        // last one, so no split may happen and all four centroids must still
        // be the (identical) initial points. A split would have moved two of
        // them by ±SPLIT_EPS.
        let x = random_unit(1, 8, 20);
        let base = Matrix::new(8, x.data.repeat(40));
        let p = IvfParams { iters: 1, ..params(4, f64::INFINITY, 1) };
        let ivf = Ivf::build(&base, &p).unwrap();
        // (List 0 is not compared bit for bit: it was updated to the mean of
        // its members, which can differ from the initial point in the last bit.)
        let far = |ivf: &Ivf, c: usize| {
            let diff = ivf.centroids.row(c).iter().zip(x.row(0)).map(|(a, b)| (a - b).abs());
            diff.fold(0f32, f32::max) > 1e-4
        };
        for c in 1..4 {
            assert_eq!(ivf.centroids.row(c), x.row(0), "centroid {c} was perturbed");
        }
        assert!(!far(&ivf, 0));
        // With more iterations the earlier ones do split: some centroid moves.
        let ivf = Ivf::build(&base, &params(4, f64::INFINITY, 1)).unwrap();
        assert!((0..4).any(|c| far(&ivf, c)));
    }

    /// A `Rows` source that is not a `Matrix`: it rounds every value through
    /// f16 on the way out, exactly as the mmap'd embedding files do.
    struct ViaF16<'a>(&'a Matrix);

    impl Rows for ViaF16<'_> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn dim(&self) -> usize {
            self.0.dim
        }
        fn row_into(&self, i: usize, out: &mut [f32]) {
            for (o, &x) in out.iter_mut().zip(self.0.row(i)) {
                *o = half::f16::from_f32(x).to_f32();
            }
        }
    }

    #[test]
    fn build_reads_any_rows_source() {
        // Building through the trait from an f16-valued source must give the
        // same index, bit for bit, as building from the f32 matrix that holds
        // those same f16-rounded values.
        let base = skewed_clusters(3000, 32, 12, 21);
        let rounded = Matrix::new(32, base.data.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect());
        let from_matrix = Ivf::build(&rounded, &params(16, 1.2, 4)).unwrap();
        let from_rows = Ivf::build(&ViaF16(&base), &params(16, 1.2, 4)).unwrap();
        assert_eq!(from_matrix.ids, from_rows.ids);
        assert_eq!(from_matrix.offsets, from_rows.offsets);
        assert_eq!(from_matrix.list_of, from_rows.list_of);
        assert_eq!(from_matrix.centroids.data, from_rows.centroids.data);
        assert_eq!(from_matrix.anchors.data, from_rows.anchors.data);
        assert_eq!(from_matrix.stored_rows().data, from_rows.stored_rows().data);
        assert_eq!(from_matrix.fingerprint, from_rows.fingerprint);
        // A different partition of the same data has a different fingerprint.
        assert_ne!(Ivf::build(&rounded, &params(16, 1.2, 5)).unwrap().fingerprint, from_matrix.fingerprint);
        // `dyn Rows` works too (the build is generic over unsized sources).
        let dynamic: &dyn Rows = &rounded;
        assert_eq!(Ivf::build(dynamic, &params(16, 1.2, 4)).unwrap().ids, from_matrix.ids);
    }

    #[test]
    fn rows_are_optional() {
        let base = skewed_clusters(2000, 32, 12, 22);
        let with = Ivf::build(&base, &params(16, 1.2, 4)).unwrap();
        let without = Ivf::build(&base, &IvfParams { store_rows: false, ..params(16, 1.2, 4) }).unwrap();
        // Same partition, same anchors: the copy is the only difference.
        assert!(without.vecs.is_none());
        assert_eq!(with.ids, without.ids);
        assert_eq!(with.anchors.data, without.anchors.data);
        assert!(with.codes.is_none() && without.codes.is_none());
        // Routing needs no rows.
        assert_eq!(with.route(base.row(0), 4), without.route(base.row(0), 4));
    }

    #[test]
    #[should_panic(expected = "store_rows = false")]
    fn exact_search_without_rows_panics_clearly() {
        let base = random_unit(500, 16, 23);
        let ivf = Ivf::build(&base, &IvfParams { store_rows: false, ..params(4, 1.2, 1) }).unwrap();
        ivf.search(base.row(0), 5, 2, &mut QueryStats::default());
    }
}
