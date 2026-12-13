//! The `Engine` trait: the one seam between the load generator and whatever
//! is being measured.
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
//! - [`IvfEngine`]: the IVF partition at a fixed `nprobe`, exact rows inside
//!   the probed lists.
//! - [`CodedEngine`]: the real pipeline: route, budget, tier-1 kernel scan,
//!   tier-2 rerank, through [`Searcher`] and its [`Scratch`].
//! - [`BatchedEngine`]: the same pipeline with the burst-batched scan: a
//!   round handed to [`Engine::search_round`] is one shared tier-1 pass.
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
use crate::batch::RoundScratch;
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

/// What one group of sub-queries, answered together by
/// [`Engine::search_round_counted`], did as a whole: the realised sharing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroupWork {
    /// (query, list) pairs: the list scans an unbatched engine runs, `Σ nprobe`.
    pub list_scans: u32,
    /// Lists actually loaded. Equal to `list_scans` when nothing is shared;
    /// `1 − list_loads / list_scans` is the shared-scan fraction realised.
    pub list_loads: u32,
}

/// Something that can answer a top-k query on one thread.
pub trait Engine: Sync {
    /// Per-worker mutable state, allocated once, reused for every query.
    type Scratch: Send;

    /// Short description for the run summary, e.g. `ivf(nlist=100,nprobe=16)`.
    fn describe(&self) -> String;

    /// A fresh per-worker scratch, created before the run starts.
    fn new_scratch(&self) -> Self::Scratch;

    /// Answer one query. Overwrites `rec` and returns the number of results.
    fn search(&self, q: &[f32], k: usize, scratch: &mut Self::Scratch, rec: &mut WorkRecord) -> usize;

    /// Answer the queries of one **round**: sub-queries of one agent step
    /// that a worker holds at the same moment. Overwrites
    /// `recs[i]` with query `i`'s record (`recs.len() == queries.len()`) and
    /// returns the total number of results.
    ///
    /// The default answers them one after the other with
    /// [`Engine::search`], so every engine can be driven by rounds and an
    /// engine with nothing to share is its own unbatched control. An engine
    /// that can share work across the round overrides this
    /// ([`BatchedEngine`]). Either way the results are those of `search`,
    /// query by query; only the time may differ.
    ///
    /// The call returns when the whole round is answered: all its queries
    /// complete at the same instant, on this worker. It never waits for
    /// queries that are not in `queries`.
    fn search_round(&self, queries: &[&[f32]], k: usize, scratch: &mut Self::Scratch, recs: &mut [WorkRecord]) -> usize {
        assert_eq!(queries.len(), recs.len(), "one work record per query of the round");
        queries.iter().zip(recs).map(|(q, rec)| self.search(q, k, scratch, rec)).sum()
    }

    /// [`Engine::search_round`] as the load generator calls it (grouped
    /// dequeue, `--group`): the same round, the same answers, and in
    /// addition the number of results **per query** (`n_results[i]`, where
    /// `search_round` returns only their sum) and the group's sharing
    /// ([`GroupWork`]). Allocates nothing of its own.
    ///
    /// The default is the default `search_round` (a loop over `search`) with
    /// the counts kept, and reports no sharing. An engine that overrides
    /// `search_round` must override this as well ([`BatchedEngine`] does),
    /// or the load generator will not see its shared path.
    fn search_round_counted(
        &self,
        queries: &[&[f32]],
        k: usize,
        scratch: &mut Self::Scratch,
        recs: &mut [WorkRecord],
        n_results: &mut [u32],
    ) -> GroupWork {
        assert_eq!(queries.len(), recs.len(), "one work record per query of the round");
        assert_eq!(queries.len(), n_results.len(), "one result count per query of the round");
        let mut scans = 0;
        for ((q, rec), n) in queries.iter().zip(recs).zip(n_results) {
            *n = self.search(q, k, scratch, rec) as u32;
            scans += rec.lists_probed;
        }
        GroupWork { list_scans: scans, list_loads: scans }
    }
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
    /// Spin time per query.
    pub service: Duration,
    stall: Option<(u64, Duration)>,
    calls: AtomicU64,
}

impl NullEngine {
    /// A null engine that spins `service` per query.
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
    /// A fixed 100 µs spin.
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
    /// The rows searched.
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

/// The inverted-file index with exact rows, at a fixed `nprobe`. An adapter
/// only: all the search logic stays in [`Ivf::search`].
pub struct IvfEngine<'a> {
    /// The index searched.
    pub ivf: &'a Ivf,
    /// Lists probed per query.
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
    /// The index and its codes.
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

// ---------------------------------------------------------------------------
// BatchedEngine
// ---------------------------------------------------------------------------

/// [`CodedEngine`] with the burst-batched scan of [`crate::batch`]: the
/// same searcher and parameters, but a round handed to
/// [`Engine::search_round`] is answered with one shared tier-1 scan.
///
/// It is a separate adapter rather than an override on [`CodedEngine`]
/// because the per-worker state differs: a [`RoundScratch`] holds one
/// [`Scratch`] per query of the widest round. `CodedEngine` keeps the
/// trait's default `search_round` (a loop over `search`), which makes the
/// pair the two arms of the batched-scan comparison under one harness: same call,
/// same queries, same results bit for bit, different scan.
///
/// A single query ([`Engine::search`]) is [`Searcher::search`] on slot 0 of
/// the round scratch: the unbatched path, unchanged.
pub struct BatchedEngine<'a> {
    /// As in [`CodedEngine`].
    pub searcher: Searcher<'a>,
    /// As in [`CodedEngine`].
    pub params: SearchParams<'a>,
    /// The widest round the workers' scratches are sized for. A wider round
    /// is still answered; its first occurrence on a worker allocates.
    pub max_w: usize,
    /// Cap on the distinct lists of one shared scan
    /// ([`RoundScratch::max_union_lists`]); `usize::MAX` = none.
    pub max_union_lists: usize,
}

impl Engine for BatchedEngine<'_> {
    type Scratch = RoundScratch;

    fn describe(&self) -> String {
        let coded = CodedEngine { searcher: self.searcher, params: self.params }.describe();
        let cap = if self.max_union_lists == usize::MAX { "none".to_string() } else { self.max_union_lists.to_string() };
        format!("batched-{coded}[max_w={},max_union_lists={cap}]", self.max_w)
    }

    /// Sized for rounds of `max_w` queries of `params`, so a worker's first
    /// round allocates nothing (as long as the harness asks for
    /// `k ≤ params.k`).
    fn new_scratch(&self) -> RoundScratch {
        let p_cap = self.params.budget.cap(self.searcher.ivf().nlist);
        let mut round = RoundScratch::new(&self.searcher, self.max_w, p_cap, self.params.kprime, self.params.k);
        round.max_union_lists = self.max_union_lists.max(1);
        round
    }

    fn search(&self, q: &[f32], k: usize, scratch: &mut RoundScratch, rec: &mut WorkRecord) -> usize {
        let params = SearchParams { k, ..self.params };
        let single = scratch.single();
        let n = std::hint::black_box(self.searcher.search(q, &params, single)).len();
        *rec = WorkRecord::from(single.stats);
        n
    }

    fn search_round(&self, queries: &[&[f32]], k: usize, scratch: &mut RoundScratch, recs: &mut [WorkRecord]) -> usize {
        assert_eq!(queries.len(), recs.len(), "one work record per query of the round");
        let params = SearchParams { k, ..self.params };
        self.searcher.search_round(queries, &params, scratch);
        let mut n = 0;
        for (i, rec) in recs.iter_mut().enumerate() {
            *rec = WorkRecord::from(*scratch.query_stats(i));
            n += std::hint::black_box(scratch.hits(i)).len();
        }
        n
    }

    fn search_round_counted(
        &self,
        queries: &[&[f32]],
        k: usize,
        scratch: &mut RoundScratch,
        recs: &mut [WorkRecord],
        n_results: &mut [u32],
    ) -> GroupWork {
        assert_eq!(queries.len(), n_results.len(), "one result count per query of the round");
        self.search_round(queries, k, scratch, recs);
        for (i, n) in n_results.iter_mut().enumerate() {
            *n = scratch.hits(i).len() as u32;
        }
        GroupWork { list_scans: scratch.stats.list_scans, list_loads: scratch.stats.list_loads }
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

    /// The round hook: the default (a loop over `search`) and the batched
    /// engine return the same results and the same work records, and a
    /// single query through the batched engine is the coded engine's.
    #[test]
    fn a_round_through_either_engine_is_the_same_answers() {
        let base = toy_matrix(900, 16, 3);
        let queries = toy_matrix(12, 16, 4);
        let ivf = Ivf::build(&base, &IvfParams { codes: Some(CodeParams::default()), ..IvfParams::new(8, 1.2) })
            .expect("build");
        let searcher = Searcher::of(&ivf);
        let params = SearchParams::new(Budget::Fixed(3), 40, 5);
        let coded = CodedEngine { searcher, params };
        let batched = BatchedEngine { searcher, params, max_w: 4, max_union_lists: usize::MAX };
        assert_eq!(
            batched.describe(),
            "batched-coded(nlist=8,dim=16,budget=Fixed(3),kprime=40,rerank=4bit-residual)[max_w=4,max_union_lists=none]"
        );
        let (mut s_coded, mut s_batched) = (coded.new_scratch(), batched.new_scratch());
        let mut reference = Scratch::new(&searcher);
        let work = |r: &WorkRecord| (r.lists_probed, r.codes_scanned, r.largest_list, r.candidates, r.tier2_reads);

        // Rounds of 1, 4 (the scratch's size) and 12 (beyond it).
        for round in [&[0usize][..], &[1, 2, 3, 4], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] {
            let qs: Vec<&[f32]> = round.iter().map(|&i| queries.row(i)).collect();
            let (mut r_coded, mut r_batched) = (vec![WorkRecord::default(); qs.len()], vec![WorkRecord::default(); qs.len()]);
            let n_coded = coded.search_round(&qs, 7, &mut s_coded, &mut r_coded);
            let n_batched = batched.search_round(&qs, 7, &mut s_batched, &mut r_batched);
            assert_eq!((n_coded, n_batched), (7 * qs.len(), 7 * qs.len()));
            for (i, q) in qs.iter().enumerate() {
                let want = searcher.search(q, &SearchParams { k: 7, ..params }, &mut reference).to_vec();
                assert_eq!(s_batched.hits(i), &want[..], "round of {}, query {i}", qs.len());
                assert_eq!(work(&r_batched[i]), work(&r_coded[i]));
                assert_eq!(work(&r_batched[i]), (3, reference.stats.codes_scanned, reference.stats.largest_list, 40, 40));
            }
            // The default leaves the last query's hits in the scratch.
            assert_eq!(s_coded.hits(), s_batched.hits(qs.len() - 1));
        }

        // The counted form the load generator calls: per-query counts, the
        // same records, and the group's sharing. The default shares nothing;
        // the batched engine loads each distinct list of the group once
        // (3 probes each out of 8 lists: at most 8 loads whatever the width).
        for round in [&[0usize][..], &[1, 2, 3, 4], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] {
            let qs: Vec<&[f32]> = round.iter().map(|&i| queries.row(i)).collect();
            let w = qs.len();
            let (mut r_coded, mut r_batched) = (vec![WorkRecord::default(); w], vec![WorkRecord::default(); w]);
            let (mut c_coded, mut c_batched) = (vec![99u32; w], vec![99u32; w]);
            let g_coded = coded.search_round_counted(&qs, 7, &mut s_coded, &mut r_coded, &mut c_coded);
            let g_batched = batched.search_round_counted(&qs, 7, &mut s_batched, &mut r_batched, &mut c_batched);
            assert_eq!((c_coded, c_batched), (vec![7u32; w], vec![7u32; w]));
            assert_eq!(g_coded, GroupWork { list_scans: 3 * w as u32, list_loads: 3 * w as u32 });
            assert_eq!(g_batched.list_scans, 3 * w as u32);
            assert!(g_batched.list_loads <= 8 && g_batched.list_loads >= 3);
            assert_eq!(g_batched.list_loads == g_batched.list_scans, w == 1, "a round of {w}");
            for i in 0..w {
                assert_eq!(work(&r_batched[i]), work(&r_coded[i]));
            }
        }

        // One query at a time through the batched engine.
        let (mut rec, mut want) = (WorkRecord::default(), WorkRecord::default());
        for qi in 0..queries.len() {
            assert_eq!(batched.search(queries.row(qi), 7, &mut s_batched, &mut rec), 7);
            assert_eq!(coded.search(queries.row(qi), 7, &mut s_coded, &mut want), 7);
            assert_eq!(s_batched.single().hits(), s_coded.hits());
            assert_eq!(work(&rec), work(&want));
        }

        // Engines with nothing to share take rounds through the default.
        let null = NullEngine::new(Duration::from_micros(5));
        let mut recs = [WorkRecord { codes_scanned: 9, ..Default::default() }; 3];
        assert_eq!(null.search_round(&[&[], &[], &[]], 10, &mut (), &mut recs), 0);
        assert_eq!(recs, [WorkRecord::default(); 3]);
    }
}
