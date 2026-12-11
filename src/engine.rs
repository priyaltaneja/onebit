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
//! - [`IvfEngine`]: the B1 index at a fixed `nprobe`.
//! - later: the full onebit pipeline and FAISS through a C shim (P2).
//!
//! **Contract.** `search` is called by one worker at a time *per scratch*:
//! the engine itself is shared (`Sync`), every worker owns one `Scratch`
//! created once before the run starts. An engine that needs per-query
//! temporary memory should keep it in the scratch so the timed path does not
//! allocate. (The B1 adapters below still allocate inside `flat::search` /
//! `Ivf::search`; that goes away with B4's `Scratch`. The harness itself never
//! allocates in the timed path.)

use crate::flat;
use crate::io::Matrix;
use crate::ivf::{Ivf, QueryStats};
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
    /// Time to score centroids and choose lists.
    pub centroid_ns: u64,
    /// Time to build the per-query lookup tables of the tier-1 kernel (0 for
    /// engines that build none). Not included in `scan_ns`.
    pub lut_ns: u64,
    /// Time to scan the chosen lists.
    pub scan_ns: u64,
}

impl From<QueryStats> for WorkRecord {
    fn from(s: QueryStats) -> Self {
        Self {
            lists_probed: s.lists_probed,
            codes_scanned: s.codes_scanned,
            largest_list: s.largest_list,
            centroid_ns: s.centroid_ns,
            lut_ns: s.lut_ns,
            scan_ns: s.scan_ns,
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
            centroid_ns: 0,
            lut_ns: 0,
            scan_ns: t.elapsed().as_nanos() as u64,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ivf::IvfParams;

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
}
