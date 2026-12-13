//! The burst-batched scan: answers the sub-queries of one round with one
//! shared tier-1 pass over the union of their probed lists, bit-identical per
//! query to [`Searcher::search`]. The load generator reaches it through
//! `engine::BatchedEngine`.
//!
//! An agent step fans out into `w` sub-queries that arrive **together** (a
//! round). Answered one at a time, each scans its own `nprobe` lists. But the
//! sub-queries of one step are about one topic, so they probe many of the
//! same lists: at the operating point (nlist 2200, nprobe 220) the eight
//! sub-queries of a decomposed round touch 1,760 lists of which only about
//! 650 are distinct (docs/workloads.md §6). [`Searcher::search_round`]
//! answers the whole round with **one pass over the union** of the probed
//! lists:
//!
//! ```text
//!   per query    route; build its u8 lookup tables          (as `search`)
//!   per round    invert the probe sets: list → [queries that probe it]
//!                for each list of the union, once:
//!                    for each 32-code block of the list:
//!                        score the block for every interested query
//!                        (its tables, its ⟨q, anchor⟩, its collector
//!                        and threshold)                      (crate::kernel)
//!   per query    dedup, tier-2 rerank, top k                (as `search`)
//! ```
//!
//! What is shared is the *memory traffic*: a list's codes, scales and ids
//! come from DRAM once per round instead of once per interested query, and
//! every later query reads them from L1 (or from a register,
//! [`RoundLoop::Interleaved`]). What is **not** shared is any arithmetic: a
//! block is still scored once per interested query. The scan computes as
//! much as before and waits for memory less.
//!
//! **Exactness.** Every query's hits are bit-identical (ids and score bits)
//! to [`Searcher::search`] run alone. In short: a query's collector receives
//! the same scores for the same codes, only with its lists in another order,
//! and the collector's result does not depend on the order of the pushes
//! ([`crate::collect`], "Exactness"); everything after the collector is the
//! unbatched code. The full argument is docs/engine/batch.md §4, the test is
//! `rounds_are_bit_identical_to_single_queries` below.
//!
//! **No waiting window.** A round is the set of queries the caller already
//! holds. Nothing here waits for more to arrive.
//!
//! **Bounded work.** [`RoundScratch::max_union_lists`] caps the lists one
//! shared scan may cover. A round whose union is larger is split into
//! consecutive groups that each fit; a query that does not fit with any
//! other is scanned alone, exactly as unbatched.
//!
//! **Zero allocation.** Every buffer is in a per-worker [`RoundScratch`],
//! sized by the bounds of the parameters (`max_w`, the budget's probe cap,
//! `k′`, `k`); `tests/zero_alloc.rs` counts.

use crate::collect::Collector;
use crate::ivf::QueryStats;
use crate::kernel::{Kernel, LutU8};
use crate::search::{Scratch, SearchParams, Searcher};
use crate::topk::Hit;
use std::time::Instant;

pub use crate::kernel::RoundLoop;

/// "This list is not in the current group's union."
const ABSENT: u32 = u32::MAX;

/// What one round did. Work counters are deterministic; the stage times are
/// wall-clock on the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoundStats {
    /// Queries in the round (`w`).
    pub queries: u32,
    /// Shared scans the round was cut into: 1 unless
    /// [`RoundScratch::max_union_lists`] split it. A group of one query
    /// counts (it is scanned alone).
    pub groups: u32,
    /// Queries that shared a scan with at least one other.
    pub batched_queries: u32,
    /// (query, list) pairs: the list scans the unbatched path runs,
    /// `Σ nprobe`.
    pub list_scans: u32,
    /// Lists loaded: `Σ` over groups of the distinct lists of the group.
    /// `1 − list_loads / list_scans` is the shared-scan fraction of
    /// scripts/overlap.py, realised.
    pub list_loads: u32,
    /// 32-code blocks scored, summed over queries: the block loads of the
    /// unbatched path.
    pub block_scores: u64,
    /// 32-code blocks loaded from the index: each block of each list of each
    /// group's union, once.
    pub block_loads: u64,
    /// Codes scored, summed over queries (`Σ QueryStats::codes_scanned`).
    pub codes_scored: u64,
    /// Codes loaded: each list of each group's union, once.
    pub codes_loaded: u64,
    /// Routing and lookup tables, all queries.
    pub prepare_ns: u64,
    /// Forming the groups and inverting the probe sets.
    pub invert_ns: u64,
    /// The shared scans.
    pub scan_ns: u64,
    /// Candidate selection, dedup and rerank, all queries.
    pub rerank_ns: u64,
}

/// Every buffer a round needs, owned by one worker thread and reused for
/// all its rounds.
///
/// | buffer | size | what |
/// |---|---|---|
/// | `per` | `max_w` × [`Scratch`] | each query's routing, anchor dots, candidates, hits and stats |
/// | `luts` | `max_w` × 1 KB (D = 256) | each query's u8 lookup tables |
/// | `collectors` | `max_w` × `2·⌈k′·widen⌉` u64 | each query's candidate buffer |
/// | `slot_of` | `nlist` u32 | list → its position in the union, or "absent" |
/// | `union` | `min(nlist, max_w·p_cap)` u32 | the group's distinct lists, in scan order |
/// | `starts`, `fill` | the same + 1 | CSR offsets of `members` per union list |
/// | `members` | `max_w·p_cap` u16 | the interested queries of each union list, back to back |
/// | `s_m` | `max_w` f32 | `⟨q, reference⟩` of the list being scanned, per member |
///
/// **When it allocates.** [`RoundScratch::new`] sizes everything for rounds
/// of up to `max_w` queries, `p_cap` probed lists each, `k′` candidates and
/// `k` results: no such round allocates, not even the first. A round beyond
/// one of those bounds grows the buffers once (like [`Scratch::reserve`])
/// and later rounds of that size allocate nothing.
pub struct RoundScratch {
    per: Vec<Scratch>,
    luts: Vec<LutU8>,
    collectors: Vec<Collector>,
    slot_of: Vec<u32>,
    union: Vec<u32>,
    starts: Vec<u32>,
    fill: Vec<u32>,
    members: Vec<u16>,
    s_m: Vec<f32>,
    /// Probed lists per query the inversion buffers are sized for.
    p_cap: usize,
    /// Queries per round the inversion buffers are sized for.
    sized_w: usize,
    /// Queries answered by the last round.
    w: usize,
    /// The last round went through [`Searcher::search`] query by query.
    unshared: bool,
    /// The most lists one shared scan may cover; a larger union splits the
    /// round into consecutive groups (module header). At least 1. Default:
    /// no cap.
    pub max_union_lists: usize,
    /// The loop nest of the shared scan. Changes no result.
    pub scan: RoundLoop,
    /// The record of the last round.
    pub stats: RoundStats,
}

impl RoundScratch {
    /// Buffers for rounds of up to `max_w` queries that each probe at most
    /// `p_cap` lists (the budget's cap: `nprobe`, or the ε-rule's `p_cap`)
    /// and keep `kprime` candidates for `k` results.
    pub fn new(searcher: &Searcher, max_w: usize, p_cap: usize, kprime: usize, k: usize) -> Self {
        let mut round = Self {
            per: Vec::new(),
            luts: Vec::new(),
            collectors: Vec::new(),
            slot_of: vec![ABSENT; searcher.ivf().nlist],
            union: Vec::new(),
            starts: Vec::new(),
            fill: Vec::new(),
            members: Vec::new(),
            s_m: Vec::new(),
            p_cap: 0,
            sized_w: 0,
            w: 0,
            unshared: false,
            max_union_lists: usize::MAX,
            scan: RoundLoop::default(),
            stats: RoundStats::default(),
        };
        round.reserve(searcher, max_w.max(1), p_cap, kprime, k);
        round
    }

    /// [`RoundScratch::new`] with a cap on the lists of one shared scan.
    pub fn with_max_union_lists(mut self, max_union_lists: usize) -> Self {
        assert!(max_union_lists > 0, "max_union_lists must be at least 1");
        self.max_union_lists = max_union_lists;
        self
    }

    /// Make room for rounds of `w` queries, `p_cap` probes, `kprime`
    /// candidates and `k` results. Does nothing (and allocates nothing) when
    /// the room is already there.
    pub fn reserve(&mut self, searcher: &Searcher, w: usize, p_cap: usize, kprime: usize, k: usize) {
        assert!(w <= u16::MAX as usize, "a round holds at most 65,535 queries");
        let nlist = searcher.ivf().nlist;
        assert_eq!(self.slot_of.len(), nlist, "this RoundScratch was made for another index");
        let dim = searcher.codes().dim;
        let has_luts = dim.is_multiple_of(8) && dim <= crate::kernel::MAX_DIM;
        while self.per.len() < w {
            self.per.push(Scratch::new(searcher));
            self.collectors.push(Collector::with_capacity(1));
            if has_luts {
                self.luts.push(LutU8::zeroed(dim));
            }
        }
        // Every slot, old and new, for this `k′` and `k`: the per-query
        // buffers, and a collector of the widened size (the largest the
        // round path asks for; `Collector::reset` only ever grows).
        for (scratch, collector) in self.per.iter_mut().zip(&mut self.collectors) {
            scratch.reserve(kprime, k);
            let width = scratch.width(scratch.clamp_kprime(kprime, k));
            if collector.capacity() < 2 * width {
                collector.reset(width);
            }
        }
        let p_cap = p_cap.clamp(1, nlist).max(self.p_cap);
        let w = self.per.len();
        if p_cap > self.p_cap || w > self.sized_w {
            (self.p_cap, self.sized_w) = (p_cap, w);
            let pairs = w * p_cap;
            let lists = pairs.min(nlist);
            grow(&mut self.union, lists);
            grow(&mut self.starts, lists + 1);
            grow(&mut self.fill, lists + 1);
            grow(&mut self.members, pairs);
            grow(&mut self.s_m, w);
        }
    }

    /// Queries answered by the last round.
    pub fn len(&self) -> usize {
        self.w
    }

    /// The last round answered no query.
    pub fn is_empty(&self) -> bool {
        self.w == 0
    }

    /// The most queries a round can hold without growing the buffers.
    pub fn max_w(&self) -> usize {
        self.per.len()
    }

    /// Query `i` of the last round: its results, best first (ties by lower
    /// id). Exactly what [`Searcher::search`] returns for it.
    pub fn hits(&self, i: usize) -> &[Hit] {
        assert!(i < self.w, "query {i} of a round of {}", self.w);
        self.per[i].hits()
    }

    /// Query `i` of the last round: its record. The work counters are those
    /// of [`Searcher::search`]. `scan_ns` is the query's *share* of the
    /// shared scan, in proportion to the codes scored for it (the scan of a
    /// shared block cannot be timed per query); the shares of a round add
    /// up to the time the round spent scanning.
    pub fn query_stats(&self, i: usize) -> &QueryStats {
        assert!(i < self.w, "query {i} of a round of {}", self.w);
        &self.per[i].stats
    }

    /// Compactions query `i`'s candidate collector ran during the last
    /// round's scan (a work counter: how often `2w` candidates had piled
    /// up). Compare [`Scratch::compactions`] for the unbatched scan: the two
    /// differ when the shared scan meets the query's lists in another order.
    pub fn compactions(&self, i: usize) -> u32 {
        assert!(i < self.w, "query {i} of a round of {}", self.w);
        // A round answered by `Searcher::search` (one query, or no kernel)
        // used the collector inside the per-query scratch.
        if self.unshared { self.per[i].compactions() } else { self.collectors[i].compactions() }
    }

    /// Query `i` of the last round: its whole per-query state (probes,
    /// candidates, hits, stats).
    pub fn query(&self, i: usize) -> &Scratch {
        assert!(i < self.w, "query {i} of a round of {}", self.w);
        &self.per[i]
    }

    /// The per-query scratch of slot 0, for answering a single query with
    /// [`Searcher::search`] on the same worker state.
    pub fn single(&mut self) -> &mut Scratch {
        &mut self.per[0]
    }

    /// The capacity of every buffer, in a fixed order: two snapshots are
    /// equal exactly when no buffer was reallocated in between
    /// (`tests/zero_alloc.rs`). This call itself allocates the snapshot.
    pub fn capacities(&self) -> Vec<usize> {
        let mut out = vec![
            self.per.capacity(),
            self.luts.capacity(),
            self.collectors.capacity(),
            self.slot_of.capacity(),
            self.union.capacity(),
            self.starts.capacity(),
            self.fill.capacity(),
            self.members.capacity(),
            self.s_m.capacity(),
        ];
        for (scratch, collector) in self.per.iter().zip(&self.collectors) {
            out.extend(scratch.capacities());
            out.push(collector.capacity());
        }
        out
    }
}

/// Capacity of at least `n`, without touching the contents.
fn grow<T>(v: &mut Vec<T>, n: usize) {
    v.reserve(n.saturating_sub(v.len()));
}

impl Searcher<'_> {
    /// **The round path.** Answer `queries`, which arrived together,
    /// with one shared tier-1 scan (module header). Afterwards
    /// `round.hits(i)` is query `i`'s result, bit-identical to
    /// [`Searcher::search`] with the same `params`; `round.query_stats(i)`
    /// is its record and `round.stats` the round's.
    ///
    /// One query is [`Searcher::search`] itself, on the scratch of slot 0.
    /// An index whose tier-1 scan is not the lookup-table kernel (the scalar
    /// and Hamming reference encoders) has nothing to share and is answered
    /// one query at a time.
    ///
    /// Allocates nothing for rounds within the bounds `round` was sized for
    /// ([`RoundScratch`]).
    pub fn search_round(&self, queries: &[&[f32]], params: &SearchParams, round: &mut RoundScratch) {
        let w = queries.len();
        assert!(params.k > 0, "k must be at least 1");
        round.reserve(self, w, params.budget.cap(self.ivf().nlist), params.kprime, params.k);
        round.w = w;
        round.stats = RoundStats { queries: w as u32, ..RoundStats::default() };

        round.unshared = false;
        let kernel = match self.round_kernel() {
            Some(kernel) if w > 1 => kernel,
            _ => {
                round.unshared = true;
                // Nothing to share: the unbatched path, query by query.
                for (q, scratch) in queries.iter().zip(&mut round.per) {
                    self.search(q, params, scratch);
                    round.stats.absorb_single(self, scratch);
                }
                return;
            }
        };

        // ---- Per query: route, lookup tables, an empty collector.
        let t0 = Instant::now();
        let mut kprime = 0;
        let mut width = 0;
        for (i, q) in queries.iter().enumerate() {
            let scratch = &mut round.per[i];
            self.check(q, scratch);
            // By the bounds of the parameters, as in `search`.
            scratch.reserve(params.kprime, params.k);
            kprime = scratch.clamp_kprime(params.kprime, params.k);
            let dedup = params.dedup || self.ivf().copies() > 0;
            width = if dedup { scratch.width(kprime) } else { kprime };
            round.collectors[i].reset(width);
            self.round_prepare(q, params.budget, scratch, &mut round.luts[i]);
        }
        round.stats.prepare_ns = t0.elapsed().as_nanos() as u64;

        // ---- Consecutive groups whose union fits the cap; one shared scan each.
        let mut a = 0;
        while a < w {
            let t1 = Instant::now();
            let b = round.form_group(a, w);
            round.invert(a, b);
            let t2 = Instant::now();
            let scored = self.scan_group(kernel, queries, round);
            let scan_ns = (t2.elapsed()).as_nanos() as u64;
            let t3 = Instant::now();
            round.release_group();

            // ---- Per query again: candidates out, dedup, rerank.
            for i in a..b {
                let scratch = &mut round.per[i];
                // The query's share of the shared scan, by codes scored.
                let share = (scan_ns as u128 * scratch.stats.codes_scanned as u128 / scored.max(1) as u128) as u64;
                self.round_finish(queries[i], params, kprime, width, &mut round.collectors[i], share, scratch);
            }
            let stats = &mut round.stats;
            stats.groups += 1;
            stats.batched_queries += if b - a > 1 { (b - a) as u32 } else { 0 };
            stats.invert_ns += (t2 - t1).as_nanos() as u64;
            stats.scan_ns += scan_ns;
            stats.rerank_ns += t3.elapsed().as_nanos() as u64;
            a = b;
        }
    }

    /// The shared scan of the group `round.invert` prepared: each list of
    /// the union once, for all its members. Returns the codes scored (summed
    /// over members).
    fn scan_group(&self, kernel: Kernel, queries: &[&[f32]], round: &mut RoundScratch) -> u64 {
        let (ivf, codes) = (self.ivf(), self.codes());
        let RoundScratch { per, luts, collectors, union, starts, members, s_m, stats, scan, .. } = round;
        let mut scored = 0u64;
        for (slot, &list) in union.iter().enumerate() {
            let members = &members[starts[slot] as usize..starts[slot + 1] as usize];
            let (start, end) = (ivf.offsets[list as usize], ivf.offsets[list as usize + 1]);
            let len = end - start;
            let blocks = crate::kernel::blocks_for(len) as u64;
            s_m.clear();
            for &member in members {
                let scratch = &mut per[member as usize];
                // The exact term, one dot product per (query, list), and the
                // per-query work counters, as in the unbatched scan.
                s_m.push(self.round_reference(queries[member as usize], list, scratch));
                scratch.stats.codes_scanned += len as u32;
                scratch.stats.largest_list = scratch.stats.largest_list.max(len as u32);
            }
            kernel.scan_list_round(
                *scan,
                luts,
                collectors,
                members,
                s_m,
                codes.list_blocks(list as usize),
                &codes.scale[start..end],
                &ivf.ids[start..end],
            );
            let m = members.len() as u64;
            scored += m * len as u64;
            stats.list_scans += m as u32;
            stats.list_loads += 1;
            stats.block_scores += m * blocks;
            stats.block_loads += blocks;
            stats.codes_scored += m * len as u64;
            stats.codes_loaded += len as u64;
        }
        scored
    }
}

impl RoundStats {
    /// Account for one query answered by [`Searcher::search`].
    fn absorb_single(&mut self, searcher: &Searcher, scratch: &Scratch) {
        let ivf = searcher.ivf();
        let blocks: u64 = scratch.probes().iter().map(|&l| crate::kernel::blocks_for(ivf.list_len(l as usize)) as u64).sum();
        let st = &scratch.stats;
        self.groups += 1;
        self.list_scans += st.lists_probed;
        self.list_loads += st.lists_probed;
        self.block_scores += blocks;
        self.block_loads += blocks;
        self.codes_scored += st.codes_scanned as u64;
        self.codes_loaded += st.codes_scanned as u64;
        self.prepare_ns += st.centroid_ns + st.lut_ns;
        self.scan_ns += st.scan_ns;
        self.rerank_ns += st.rerank_ns;
    }
}

impl RoundScratch {
    /// The end `b` of the group that starts at query `a`: the longest run
    /// `a..b` (at least one query) whose probe sets have at most
    /// `max_union_lists` distinct lists between them. Leaves `slot_of` clean.
    fn form_group(&mut self, a: usize, w: usize) -> usize {
        if self.max_union_lists == usize::MAX {
            return w;
        }
        let Self { per, slot_of, union, max_union_lists, .. } = self;
        union.clear();
        let mut b = a;
        while b < w {
            let probes = per[b].probes();
            let new = probes.iter().filter(|&&list| slot_of[list as usize] == ABSENT).count();
            if b > a && union.len() + new > *max_union_lists {
                break;
            }
            for &list in probes {
                if slot_of[list as usize] == ABSENT {
                    slot_of[list as usize] = 0;
                    union.push(list);
                }
            }
            b += 1;
        }
        for &list in union.iter() {
            slot_of[list as usize] = ABSENT;
        }
        union.clear();
        b
    }

    /// Invert the probe sets of queries `a..b`: fill `union` (the distinct
    /// lists, in scan order) and `members[starts[s]..starts[s + 1]]` (the
    /// queries that probe union list `s`, ascending).
    ///
    /// **Scan order.** Lists are taken rank by rank: every query's best
    /// list, then every query's second, and so on, skipping lists already
    /// taken. So a list is scanned at the position of the *best rank any
    /// member gives it*, and each query still meets its strong lists early,
    /// which is what raises its collector's threshold and keeps the pushes
    /// few. For one query this is exactly its own best-first order.
    ///
    /// Two counting passes over the `Σ nprobe` (query, list) pairs, no sort.
    fn invert(&mut self, a: usize, b: usize) {
        let Self { per, slot_of, union, starts, fill, members, .. } = self;
        union.clear();
        starts.clear();
        let deepest = per[a..b].iter().map(|s| s.probes().len()).max().unwrap_or(0);
        // Pass 1: the union in scan order, and each list's member count.
        for rank in 0..deepest {
            for scratch in &per[a..b] {
                let Some(&list) = scratch.probes().get(rank) else { continue };
                let mut slot = slot_of[list as usize];
                if slot == ABSENT {
                    slot = union.len() as u32;
                    slot_of[list as usize] = slot;
                    union.push(list);
                    starts.push(0);
                }
                starts[slot as usize] += 1;
            }
        }
        // Counts → offsets (exclusive prefix sum), with the total at the end.
        let mut total = 0u32;
        for count in starts.iter_mut() {
            (*count, total) = (total, total + *count);
        }
        starts.push(total);
        // Pass 2: drop each query into its lists' ranges.
        fill.clear();
        fill.extend_from_slice(&starts[..union.len()]);
        members.clear();
        members.resize(total as usize, 0);
        for (i, scratch) in per.iter().enumerate().take(b).skip(a) {
            for &list in scratch.probes() {
                let cursor = &mut fill[slot_of[list as usize] as usize];
                members[*cursor as usize] = i as u16;
                *cursor += 1;
            }
        }
    }

    /// Forget the group: `slot_of` back to all-absent, by the union's lists
    /// only (not all `nlist`).
    fn release_group(&mut self) {
        for &list in &self.union {
            self.slot_of[list as usize] = ABSENT;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::io::Matrix;
    use crate::ivf::{Ivf, IvfParams, Replication, SecondList, SplitMix64};
    use crate::quant::Encoder;
    use crate::search::{CodeParams, Codes, Rerank, Tier1Scan, Tier2Kind};
    use proptest::prelude::*;
    use std::sync::OnceLock;

    const DIM: usize = 64; // a power of two, so the rotated preset works
    const N: usize = 3000;
    const NLIST: usize = 24;
    const CENTRES: usize = 10;
    const NQ: usize = 60;

    fn unit(mut v: Vec<f32>) -> Vec<f32> {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// `n` unit vectors around `CENTRES` centres; vector `i` belongs to
    /// centre `i % CENTRES`. Base and queries share the centres (same
    /// `centre_seed`), so queries `i` and `i + CENTRES` are neighbours (their
    /// probe sets overlap) and `i`, `i + 1` are not.
    fn clustered(n: usize, noise_seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(7);
        let centres: Vec<Vec<f32>> =
            (0..CENTRES).map(|_| unit((0..DIM).map(|_| rng.next_f32_signed()).collect())).collect();
        let mut rng = SplitMix64::new(noise_seed);
        let mut data = Vec::with_capacity(n * DIM);
        for i in 0..n {
            data.extend(unit(centres[i % CENTRES].iter().map(|c| c + 0.12 * rng.next_f32_signed()).collect()));
        }
        Matrix::new(DIM, data)
    }

    /// One index (plain or replicated) with codes for every encoder preset.
    struct Fixture {
        base: Matrix,
        queries: Matrix,
        ivf: Ivf,
        codes: Vec<(&'static str, Codes)>,
    }

    fn build(replication: Option<Replication>) -> Fixture {
        let base = clustered(N, 1);
        let queries = clustered(NQ, 2);
        let ivf = Ivf::build(&base, &IvfParams { seed: 3, replication, ..IvfParams::new(NLIST, 1.2) }).unwrap();
        let codes = Encoder::PRESETS
            .iter()
            .enumerate()
            .map(|(i, &(name, _, encoder))| {
                // Both tier-2 kinds and two widths, spread over the presets.
                let tier2 = if i % 2 == 0 { Tier2Kind::Residual } else { Tier2Kind::Direct };
                let params = CodeParams { tier2: Some(tier2), tier2_bits: if i % 3 == 0 { 6 } else { 4 }, ..CodeParams::new(encoder) };
                (name, Codes::encode(&ivf, &base, &params))
            })
            .collect();
        Fixture { base, queries, ivf, codes }
    }

    /// `[plain, replicated (closest), replicated (SOAR)]`, built once.
    fn fixtures() -> &'static [Fixture; 3] {
        static FIXTURES: OnceLock<[Fixture; 3]> = OnceLock::new();
        FIXTURES.get_or_init(|| {
            let replicated = build(Some(Replication::new(0.15, SecondList::Closest)));
            assert!(replicated.ivf.copies() > N / 20, "the replicated fixture has too few copies");
            [build(None), replicated, build(Some(Replication::new(0.15, SecondList::Soar { lambda: 1.0 })))]
        })
    }

    fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
    }

    fn sorted_bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        let mut b = bits(hits);
        b.sort_unstable();
        b
    }

    /// The invariant: after `search_round`, every query of the round has the
    /// hits (ids and score bits), the candidate set and the work counters
    /// `search` gives it alone.
    fn assert_round_is_exact(searcher: &Searcher, queries: &[&[f32]], params: &SearchParams, round: &mut RoundScratch, what: &str) {
        searcher.search_round(queries, params, round);
        assert_eq!(round.len(), queries.len());
        let mut alone = Scratch::new(searcher);
        let mut sums = (0u32, 0u64);
        for (i, q) in queries.iter().enumerate() {
            let want = bits(searcher.search(q, params, &mut alone));
            assert_eq!(bits(round.hits(i)), want, "{what}: hits of query {i} of {}", queries.len());
            assert_eq!(
                sorted_bits(round.query(i).candidates()),
                sorted_bits(alone.candidates()),
                "{what}: candidates of query {i}"
            );
            assert_eq!(round.query(i).probes(), alone.probes(), "{what}: probes of query {i}");
            let (got, want) = (round.query_stats(i), &alone.stats);
            assert_eq!(
                (got.lists_probed, got.codes_scanned, got.largest_list, got.candidates, got.tier2_reads, got.duplicate_candidates),
                (want.lists_probed, want.codes_scanned, want.largest_list, want.candidates, want.tier2_reads, want.duplicate_candidates),
                "{what}: work counters of query {i}"
            );
            sums.0 += want.lists_probed;
            sums.1 += want.codes_scanned as u64;
        }
        let st = &round.stats;
        assert_eq!((st.queries as usize, st.list_scans, st.codes_scored), (queries.len(), sums.0, sums.1), "{what}: round counters");
        assert!(st.list_loads <= st.list_scans && st.block_loads <= st.block_scores && st.codes_loaded <= st.codes_scored);
        assert!(st.groups >= 1 && st.groups as usize <= queries.len(), "{what}: {} groups", st.groups);
    }

    /// Round widths. With every list probed, a list has `w` members, so
    /// these take the interleaved kernel through every pass it has: 1 alone,
    /// 2 and 3 in one short pass, 4 in one full pass, 7 and 11 as fours and a
    /// three, 8 and more as fours.
    const WIDTHS: [usize; 9] = [1, 2, 3, 4, 7, 8, 11, 16, 32];
    const LOOPS: [RoundLoop; 3] = [RoundLoop::ListOuter, RoundLoop::BlockOuter, RoundLoop::Interleaved];

    /// How the queries of a round are chosen from the fixture's 60.
    #[derive(Debug, Clone, Copy)]
    enum Pick {
        /// Same centre: strongly overlapping probe sets.
        Neighbours,
        /// Consecutive rows: a different centre each, so disjoint probe sets
        /// at small nprobe.
        Strangers,
        /// Any rows, repeats allowed (a repeated query shares everything).
        Random,
    }

    fn pick_rows(pick: Pick, w: usize, seed: u64) -> Vec<usize> {
        let mut rng = SplitMix64::new(seed);
        let first = (rng.next_u64() % NQ as u64) as usize;
        (0..w)
            .map(|j| match pick {
                Pick::Neighbours => (first + CENTRES * j) % NQ,
                Pick::Strangers => (first + j) % NQ,
                Pick::Random => (rng.next_u64() % NQ as u64) as usize,
            })
            .collect()
    }

    /// How many lists of the last shared scan had each number of members
    /// (index = members). Empty if the last round was not shared.
    fn member_histogram(round: &RoundScratch) -> Vec<usize> {
        let mut hist = vec![0; round.w + 1];
        if !round.unshared {
            for pair in round.starts.windows(2) {
                hist[(pair[1] - pair[0]) as usize] += 1;
            }
        }
        hist
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(400))]

        /// The exactness invariant of PLAN §5 (T4): bit-identical to the
        /// unbatched search for every query of every round, over the widths,
        /// budgets, candidate counts, encoders (kernel and reference paths),
        /// rerank modes, replication, loop nests and union caps, with
        /// overlapping, disjoint and repeated probe sets.
        #[test]
        fn rounds_are_bit_identical_to_single_queries(
            fixture in 0usize..3,
            encoder in 0usize..Encoder::PRESETS.len(),
            w in proptest::sample::select(&WIDTHS[..]),
            pick in proptest::sample::select(&[Pick::Neighbours, Pick::Strangers, Pick::Random][..]),
            seed in any::<u64>(),
            nprobe in 1usize..=NLIST,
            epsilon in any::<bool>(),
            kprime in proptest::sample::select(&[1usize, 7, 40, 150, 600, N, 2 * N][..]),
            k in proptest::sample::select(&[1usize, 10, 50][..]),
            rerank in 0usize..3,
            dedup in any::<bool>(),
            scan in proptest::sample::select(&LOOPS[..]),
            scalar_kernel in any::<bool>(),
            cap in proptest::sample::select(&[usize::MAX, 1, 5, 12, NLIST][..]),
        ) {
            let f = &fixtures()[fixture];
            let (name, codes) = &f.codes[encoder];
            // The portable kernel must agree too (it is what a CPU without
            // NEON / AVX2 runs). `Codes` is not `Clone`: re-encode is cheap
            // enough at this size only for a share of the cases, so the
            // scalar kernel is swapped in on a re-encoded copy.
            let scalar_codes;
            let codes = if scalar_kernel && matches!(codes.tier1_scan, Tier1Scan::Kernel(_)) && seed % 4 == 0 {
                let mut c = Codes::encode(&f.ivf, &f.base, &codes.params);
                c.tier1_scan = Tier1Scan::Kernel(Kernel::SCALAR);
                scalar_codes = c;
                &scalar_codes
            } else {
                codes
            };
            let searcher = Searcher::new(&f.ivf, codes);
            let budget = if epsilon {
                Budget::Epsilon { eps: 0.05 + (seed % 7) as f32 * 0.05, p_min: 1.min(nprobe), p_cap: nprobe }
            } else {
                Budget::Fixed(nprobe)
            };
            let rerank = [Rerank::Tier2, Rerank::None, Rerank::Exact(&f.base)][rerank];
            let params = SearchParams { rerank, dedup, ..SearchParams::new(budget, kprime, k) };
            let rows = pick_rows(pick, w, seed);
            let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();

            // Undersized on purpose half the time: growing must not change a result.
            let mut round = if seed % 2 == 0 {
                RoundScratch::new(&searcher, 1, 1, 1, 1)
            } else {
                RoundScratch::new(&searcher, w, nprobe, kprime, k)
            };
            round.max_union_lists = cap;
            round.scan = scan;
            let what = format!("{name}, fixture {fixture}, w {w}, {pick:?}, {budget:?}, k' {kprime}, k {k}, {scan:?}, cap {cap}");
            assert_round_is_exact(&searcher, &queries, &params, &mut round, &what);
            // And again on the now-warm scratch, in reverse order.
            let reversed: Vec<&[f32]> = queries.iter().rev().copied().collect();
            assert_round_is_exact(&searcher, &reversed, &params, &mut round, &what);
        }
    }

    /// The three-query pass on the axes of the property above, every
    /// combination rather than a sample: lists with exactly three members
    /// (w = 3, every list probed), with 4 + 3 and 4 + 4 + 3 (w = 7, 11), and
    /// the mixed member counts of a small budget; for every fixture (plain
    /// and both replications), every encoder preset, the three rerank
    /// modes, fixed and ε budgets, with and without a union cap, on the
    /// interleaved nest. Bit-identical to the single-query search, and the
    /// lists really had three members.
    #[test]
    fn lists_with_three_members_are_bit_identical_on_every_axis() {
        let mut three_member_lists = 0usize;
        for (fi, f) in fixtures().iter().enumerate() {
            for (name, codes) in &f.codes {
                let searcher = Searcher::new(&f.ivf, codes);
                let shares = searcher.round_kernel().is_some();
                let mut round = RoundScratch::new(&searcher, 11, NLIST, 150, 10);
                for (ri, rerank) in [Rerank::Tier2, Rerank::None, Rerank::Exact(&f.base)].into_iter().enumerate() {
                    for budget in [Budget::Fixed(NLIST), Budget::Fixed(5), Budget::Epsilon { eps: 0.2, p_min: 2, p_cap: NLIST }] {
                        for cap in [usize::MAX, NLIST, 7] {
                            for (w, pick) in [(3usize, Pick::Neighbours), (3, Pick::Random), (7, Pick::Neighbours), (11, Pick::Strangers), (5, Pick::Neighbours)] {
                                round.max_union_lists = cap;
                                round.scan = RoundLoop::Interleaved;
                                let rows = pick_rows(pick, w, (fi * 131 + ri * 17 + w) as u64);
                                let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();
                                let params = SearchParams { rerank, ..SearchParams::new(budget, 150, 10) };
                                let what = format!("fixture {fi}, {name}, rerank {ri}, {budget:?}, cap {cap}, w {w}, {pick:?}");
                                assert_round_is_exact(&searcher, &queries, &params, &mut round, &what);
                                let hist = member_histogram(&round);
                                let all_lists = budget == Budget::Fixed(NLIST) && cap >= NLIST;
                                if shares && all_lists {
                                    // Every list probed by every query: w members each.
                                    assert_eq!(hist[w], NLIST, "{what}: {hist:?}");
                                }
                                if shares {
                                    three_member_lists += hist.iter().enumerate().filter(|(m, _)| m % 4 == 3).map(|(_, n)| n).sum::<usize>();
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(three_member_lists > 10_000, "only {three_member_lists} lists went through the three-query pass");
    }

    /// The deterministic corner of the property above: every width (so
    /// every pass of the interleaved kernel: one, two, three, four, four and
    /// three), every loop nest, plain and replicated, on one reused scratch.
    #[test]
    fn every_width_and_loop_nest_on_a_reused_scratch() {
        for (fi, f) in fixtures().iter().enumerate() {
            for name in ["residual", "rabitq", "raw", "global", "hamming"] {
                let codes = &f.codes.iter().find(|(n, _)| *n == name).unwrap().1;
                let searcher = Searcher::new(&f.ivf, codes);
                let mut round = RoundScratch::new(&searcher, 32, NLIST, 150, 10);
                for scan in LOOPS {
                    round.scan = scan;
                    for &w in &WIDTHS {
                        for (nprobe, pick) in [(1, Pick::Strangers), (6, Pick::Neighbours), (NLIST, Pick::Random)] {
                            let rows = pick_rows(pick, w, (w * 31 + nprobe) as u64);
                            let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();
                            let params = SearchParams::new(Budget::Fixed(nprobe), 150, 10);
                            let what = format!("fixture {fi}, {name}, {scan:?}, w {w}, nprobe {nprobe}");
                            assert_round_is_exact(&searcher, &queries, &params, &mut round, &what);
                        }
                    }
                }
            }
        }
    }

    /// The sharing the round reports is the sharing that exists: identical
    /// queries share every list, strangers at nprobe 1 share none, and the
    /// counters are the overlap statistic of scripts/overlap.py.
    #[test]
    fn the_round_counters_are_the_overlap_statistic() {
        let f = &fixtures()[0];
        let codes = &f.codes.iter().find(|(n, _)| *n == "residual").unwrap().1;
        let searcher = Searcher::new(&f.ivf, codes);
        let mut round = RoundScratch::new(&searcher, 8, NLIST, 100, 10);

        // Eight copies of one query: one list load per probe, eight scans.
        let same = [f.queries.row(4); 8];
        let params = SearchParams::new(Budget::Fixed(5), 100, 10);
        assert_round_is_exact(&searcher, &same, &params, &mut round, "identical queries");
        let st = round.stats;
        assert_eq!((st.groups, st.batched_queries, st.list_scans, st.list_loads), (1, 8, 40, 5));
        assert_eq!((st.block_scores, st.codes_scored), (8 * st.block_loads, 8 * st.codes_loaded));

        // Any round: list_loads is the size of the union of the probe sets.
        for (w, nprobe, pick) in [(8, 1, Pick::Strangers), (8, 6, Pick::Neighbours), (16, 9, Pick::Random), (3, NLIST, Pick::Random)] {
            let rows = pick_rows(pick, w, 99);
            let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();
            let params = SearchParams::new(Budget::Fixed(nprobe), 100, 10);
            assert_round_is_exact(&searcher, &queries, &params, &mut round, "union");
            let mut union: Vec<u32> = (0..w).flat_map(|i| round.query(i).probes().to_vec()).collect();
            let scans = union.len();
            union.sort_unstable();
            union.dedup();
            let codes_loaded: usize = union.iter().map(|&l| f.ivf.list_len(l as usize)).sum();
            let st = round.stats;
            assert_eq!((st.list_scans as usize, st.list_loads as usize, st.codes_loaded as usize), (scans, union.len(), codes_loaded));
            assert_eq!(st.groups, 1);
        }

        // Disjoint probe sets exist in this fixture and share nothing.
        let disjoint: Vec<usize> = {
            let mut seen = std::collections::HashSet::new();
            let mut alone = Scratch::new(&searcher);
            (0..NQ)
                .filter(|&r| {
                    searcher.search(f.queries.row(r), &SearchParams::new(Budget::Fixed(1), 100, 10), &mut alone);
                    seen.insert(alone.probes()[0])
                })
                .take(4)
                .collect()
        };
        assert!(disjoint.len() >= 3, "the fixture has too few distinct best lists");
        let queries: Vec<&[f32]> = disjoint.iter().map(|&r| f.queries.row(r)).collect();
        assert_round_is_exact(&searcher, &queries, &SearchParams::new(Budget::Fixed(1), 100, 10), &mut round, "disjoint");
        assert_eq!(round.stats.list_loads, round.stats.list_scans, "disjoint probe sets share no list");
        assert_eq!(round.stats.block_loads, round.stats.block_scores);
    }

    /// Bounded per-round work: no shared scan covers more than
    /// `max_union_lists` lists (unless it is a single query that probes more
    /// than that by itself), the groups are consecutive runs that are as
    /// long as the cap allows, and the answers do not change.
    #[test]
    fn the_union_cap_splits_the_round() {
        let f = &fixtures()[0];
        let codes = &f.codes.iter().find(|(n, _)| *n == "residual").unwrap().1;
        let searcher = Searcher::new(&f.ivf, codes);
        let nprobe = 6;
        let params = SearchParams::new(Budget::Fixed(nprobe), 100, 10);
        let rows = pick_rows(Pick::Random, 16, 5);
        let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();

        // The probe sets, from the unbatched path.
        let mut alone = Scratch::new(&searcher);
        let probes: Vec<Vec<u32>> = queries
            .iter()
            .map(|q| {
                searcher.search(q, &params, &mut alone);
                alone.probes().to_vec()
            })
            .collect();
        let union_of = |range: std::ops::Range<usize>| {
            let mut u: Vec<u32> = probes[range].iter().flatten().copied().collect();
            u.sort_unstable();
            u.dedup();
            u.len()
        };
        let uncapped = union_of(0..16);
        assert!(uncapped > nprobe + 2, "the round should span more lists than one query: {uncapped}");

        for cap in [1, nprobe - 1, nprobe, nprobe + 2, uncapped - 1, uncapped, usize::MAX] {
            let mut round = RoundScratch::new(&searcher, 16, nprobe, 100, 10).with_max_union_lists(cap);
            assert_round_is_exact(&searcher, &queries, &params, &mut round, &format!("cap {cap}"));
            // Replay the greedy split from the probe sets alone.
            let (mut groups, mut loads, mut batched, mut a) = (0, 0, 0, 0);
            while a < 16 {
                let mut b = a + 1;
                while b < 16 && union_of(a..b + 1) <= cap {
                    b += 1;
                }
                let lists = union_of(a..b);
                assert!(lists <= cap || b - a == 1, "cap {cap}: a group of {} queries covers {lists} lists", b - a);
                groups += 1;
                loads += lists;
                batched += if b - a > 1 { b - a } else { 0 };
                a = b;
            }
            let st = round.stats;
            assert_eq!((st.groups as usize, st.list_loads as usize, st.batched_queries as usize), (groups, loads, batched), "cap {cap}");
            if cap < nprobe {
                assert_eq!((st.groups, st.list_loads, st.batched_queries), (16, st.list_scans, 0), "cap {cap}: every query alone");
            }
            if cap >= uncapped {
                assert_eq!((st.groups, st.list_loads as usize), (1, uncapped), "cap {cap}: one group");
            }
        }
    }

    /// `w = 1` is `Searcher::search` on slot 0, and a single-query group
    /// inside a larger round leaves the same state behind too.
    #[test]
    fn one_query_is_the_unbatched_search() {
        let f = &fixtures()[1];
        let codes = &f.codes.iter().find(|(n, _)| *n == "residual").unwrap().1;
        let searcher = Searcher::new(&f.ivf, codes);
        let params = SearchParams::new(Budget::Fixed(7), 120, 10);
        let mut round = RoundScratch::new(&searcher, 4, 7, 120, 10);
        let mut alone = Scratch::new(&searcher);
        for r in 0..NQ {
            let q = f.queries.row(r);
            searcher.search_round(&[q], &params, &mut round);
            let want = bits(searcher.search(q, &params, &mut alone));
            assert_eq!(bits(round.hits(0)), want);
            // The same candidates in the same order: the same code ran.
            assert_eq!(bits(round.query(0).candidates()), bits(alone.candidates()));
            let st = round.stats;
            assert_eq!((st.queries, st.groups, st.batched_queries, st.list_scans, st.list_loads), (1, 1, 0, 7, 7));
            assert_eq!(st.codes_loaded, alone.stats.codes_scanned as u64);
        }
    }

    /// An empty round is a no-op.
    #[test]
    fn an_empty_round_answers_nothing() {
        let f = &fixtures()[0];
        let searcher = Searcher::new(&f.ivf, &f.codes[3].1);
        let mut round = RoundScratch::new(&searcher, 4, 4, 50, 10);
        searcher.search_round(&[], &SearchParams::new(Budget::Fixed(4), 50, 10), &mut round);
        assert!(round.is_empty());
        assert_eq!(round.stats, RoundStats::default());
    }

    #[test]
    #[should_panic(expected = "query 2 of a round of 2")]
    fn reading_past_the_round_is_refused() {
        let f = &fixtures()[0];
        let searcher = Searcher::new(&f.ivf, &f.codes[3].1);
        let mut round = RoundScratch::new(&searcher, 4, 4, 50, 10);
        searcher.search_round(&[f.queries.row(0), f.queries.row(1)], &SearchParams::new(Budget::Fixed(4), 50, 10), &mut round);
        round.hits(2);
    }

    #[test]
    #[should_panic(expected = "the query is not finite")]
    fn a_nan_query_in_a_round_names_the_problem() {
        let f = &fixtures()[0];
        let searcher = Searcher::new(&f.ivf, &f.codes[3].1);
        let mut round = RoundScratch::new(&searcher, 4, 4, 50, 10);
        let mut bad = f.queries.row(1).to_vec();
        bad[5] = f32::NAN;
        searcher.search_round(&[f.queries.row(0), &bad], &SearchParams::new(Budget::Fixed(4), 50, 10), &mut round);
    }

    /// The scan order of a group: rank by rank, so a single query keeps its
    /// own best-first order and every list sits at the best rank any member
    /// gives it.
    #[test]
    fn the_union_is_scanned_best_rank_first() {
        let f = &fixtures()[0];
        let searcher = Searcher::new(&f.ivf, &f.codes[3].1);
        let params = SearchParams::new(Budget::Fixed(6), 50, 10);
        let mut round = RoundScratch::new(&searcher, 8, 6, 50, 10);
        let rows = pick_rows(Pick::Random, 8, 11);
        let queries: Vec<&[f32]> = rows.iter().map(|&r| f.queries.row(r)).collect();
        searcher.search_round(&queries, &params, &mut round);
        let best_rank = |list: u32| (0..8).filter_map(|i| round.query(i).probes().iter().position(|&l| l == list)).min().unwrap();
        let ranks: Vec<usize> = round.union.iter().map(|&l| best_rank(l)).collect();
        assert!(ranks.windows(2).all(|p| p[0] <= p[1]), "union not in best-rank order: {ranks:?}");
        assert_eq!(round.union.len(), round.stats.list_loads as usize);
        // Members of every list: ascending, and exactly the queries that probe it.
        for (slot, &list) in round.union.iter().enumerate() {
            let members = &round.members[round.starts[slot] as usize..round.starts[slot + 1] as usize];
            let want: Vec<u16> = (0..8u16).filter(|&i| round.query(i as usize).probes().contains(&list)).collect();
            assert_eq!(members, &want[..], "list {list}");
        }
        assert!(round.slot_of.iter().all(|&s| s == ABSENT), "slot_of was not released");
    }
}
