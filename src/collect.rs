//! Candidate collection for the tier-1 scan: the kernel pushes every estimate
//! that passes its threshold here, and the rerank reads back the best `k′`.
//!
//! Why not a binary heap ([`crate::topk::TopK`]): with one, the kernel alone
//! scores 0.50 G codes/s and the scan with its heap 0.20, because every
//! accepted candidate pays a sift of about `log2(500) ≈ 9` levels, each an
//! unpredictable compare.
//!
//! [`Collector`] replaces the heap with an **append buffer**:
//!
//! ```text
//!   buffer of 2k′ slots          threshold = −∞
//!   push:     worse than the threshold?  drop.   else append.
//!   full:     select the best k′ (O(2k′), quickselect), discard the rest,
//!             threshold ← the k′-th best
//!   finish:   select the best k′ once more, (optionally) sort them
//! ```
//!
//! An accepted candidate costs one store. Every `k′` accepted candidates one
//! selection over `2k′` entries runs, so the amortised cost per accepted
//! candidate is a small constant instead of `log k′`.
//!
//! **Exactness.** The result is exactly the top `k′` by (score descending, id
//! ascending), the same set and order [`TopK`] gives. The
//! argument, in three steps:
//!
//! 1. The order is a *strict total order* (two different candidates are never
//!    equal: ties in score are broken by id), so "the best `k′` of a set" is
//!    one well-defined set.
//! 2. A candidate is only ever discarded when `k′` candidates that beat it
//!    are known: at a compaction it ranked below the `k′`-th of the buffer;
//!    at a push it ranked below the threshold, which is the `k′`-th best of
//!    an earlier buffer. Those `k′` better ones are either still in the
//!    buffer or were themselves displaced by even better ones, so at the end
//!    at least `k′` candidates beat the discarded one: it is not in the top
//!    `k′` of everything pushed.
//! 3. So every member of the true top `k′` is still in the buffer at
//!    [`Collector::finish`], and the last selection picks exactly them.
//!
//! Nothing depends on the order of the pushes, which is what keeps
//! `nprobe = nlist` bit-identical to exact search.
//!
//! **One integer per candidate.** A candidate is stored as a `u64` *key*
//! ([`key`]): the score's bits, remapped so that unsigned order equals
//! [`f32::total_cmp`] order, in the high half; the complemented id in the low
//! half. A larger key is a better candidate, so the whole (score desc, id
//! asc) order is one integer compare, and selection and sorting run on plain
//! `u64`s.

use crate::topk::{Hit, TopK};

/// Where a scan puts the candidates it finds: the bounded heap ([`TopK`]) or
/// the append buffer ([`Collector`]). The kernel is generic over this so the
/// two can be measured against each other through the same scan loop.
pub trait Sink {
    /// A score every candidate that can still be kept is at least equal to
    /// (compared as plain floats, `score >= threshold`). It may be stale
    /// (lower than the truth): then a few extra candidates reach `push`,
    /// which makes the real decision. `−∞` while fewer than `k` are held.
    fn threshold(&self) -> f32;

    /// Offer one candidate.
    fn push(&mut self, score: f32, id: u32);
}

impl Sink for TopK {
    #[inline]
    fn threshold(&self) -> f32 {
        TopK::threshold(self)
    }

    #[inline]
    fn push(&mut self, score: f32, id: u32) {
        TopK::push(self, score, id);
    }
}

/// The candidate `(score, id)` as one integer; a larger key is a better
/// candidate.
///
/// - High 32 bits: the score. An IEEE-754 float's bit pattern already sorts
///   like the number when the sign bit is clear; negative numbers sort
///   backwards. So: positive → set the top bit (all positives above all
///   negatives), negative → flip every bit (reverses them, top bit becomes
///   0). The result, read as an unsigned integer, is ordered exactly like
///   [`f32::total_cmp`] (−0 below +0, NaNs at the two ends). Which end a
///   computed NaN lands on depends on its sign bit, which differs by
///   platform; the finite-input asserts of the query path keep NaN out.
/// - Low 32 bits: `!id`, so that among equal scores the *lower* id has the
///   larger key.
#[inline]
pub fn key(score: f32, id: u32) -> u64 {
    let bits = score.to_bits();
    let ordered = if bits >> 31 == 0 { bits | 0x8000_0000 } else { !bits };
    ((ordered as u64) << 32) | (!id) as u64
}

/// The inverse of [`key`], exact for every bit pattern.
#[inline]
pub fn unkey(key: u64) -> Hit {
    let ordered = (key >> 32) as u32;
    let bits = if ordered >> 31 == 1 { ordered & 0x7FFF_FFFF } else { !ordered };
    Hit { score: f32::from_bits(bits), id: !(key as u32) }
}

/// Move the best `k` keys of `keys` to the front (in no particular order
/// among themselves) and return the `k`-th best. `1 ≤ k ≤ keys.len()`.
///
/// `select_nth_unstable_by` is a quickselect: O(n) on average, in place, no
/// allocation. With the comparator reversed, position `k − 1` receives the
/// `k`-th largest key and everything before it is larger.
#[inline]
pub fn select_best(keys: &mut [u64], k: usize) -> u64 {
    let (_, kth, _) = keys.select_nth_unstable_by(k - 1, |a, b| b.cmp(a));
    *kth
}

/// Bounded top-`k` by (score desc, id asc) as an append buffer with a cached
/// threshold. See the module header for the design and the exactness
/// argument.
///
/// Allocation: the buffer is allocated by [`Collector::with_capacity`] or
/// grown by [`Collector::reset`] when a larger `k` is asked for than ever
/// before. `push` and `finish` never allocate.
pub struct Collector {
    /// How many candidates to keep.
    k: usize,
    /// Compaction trigger: `2k` (the buffer may have more capacity than this
    /// if an earlier query used a larger `k`).
    limit: usize,
    /// Candidate keys. Invariant between pushes: `keys.len() < limit`.
    keys: Vec<u64>,
    /// Key of the `k`-th best candidate at the last compaction; 0 before the
    /// first (no key is below 0, so nothing is dropped).
    threshold_key: u64,
    /// The score in `threshold_key`, for [`Sink::threshold`]; `−∞` before the
    /// first compaction.
    threshold: f32,
    /// Compactions since the last reset (a work counter for experiments).
    compactions: u32,
}

impl Collector {
    /// A collector whose buffer already fits `k` (no allocation until a
    /// larger `k` is requested).
    pub fn with_capacity(k: usize) -> Self {
        let mut c = Self { k: 1, limit: 2, keys: Vec::new(), threshold_key: 0, threshold: f32::NEG_INFINITY, compactions: 0 };
        c.reset(k);
        c
    }

    /// Start a new query that keeps the best `k`. Allocates only if `k` is
    /// larger than any `k` this collector has seen.
    pub fn reset(&mut self, k: usize) {
        assert!(k > 0, "k must be at least 1");
        self.k = k;
        self.limit = 2 * k;
        self.keys.clear();
        // No-op when the capacity is already there (`reserve_exact` compares
        // against the capacity first).
        self.keys.reserve_exact(self.limit);
        self.threshold_key = 0;
        self.threshold = f32::NEG_INFINITY;
        self.compactions = 0;
    }

    /// Candidates currently held (at most `2k − 1` between pushes).
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// No candidates held.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Slots allocated (at least `2k` for the largest `k` seen so far).
    pub fn capacity(&self) -> usize {
        self.keys.capacity()
    }

    /// Compactions since the last [`Collector::reset`].
    pub fn compactions(&self) -> u32 {
        self.compactions
    }

    /// The buffer is full: keep the best `k`, raise the threshold to the
    /// `k`-th best. Not inlined: it runs once per `k` accepted pushes and
    /// would bloat the scan loop.
    #[inline(never)]
    fn compact(&mut self) {
        self.threshold_key = select_best(&mut self.keys, self.k);
        self.threshold = unkey(self.threshold_key).score;
        self.keys.truncate(self.k);
        self.compactions += 1;
    }

    /// End of the query: reduce the buffer to the best `k` (or everything, if
    /// fewer were pushed) and return their keys. With `sorted`, best first;
    /// otherwise in no particular order, which is enough for a consumer that
    /// re-scores every candidate anyway and saves the sort.
    pub fn finish(&mut self, sorted: bool) -> &[u64] {
        if self.keys.len() > self.k {
            select_best(&mut self.keys, self.k);
            self.keys.truncate(self.k);
        }
        if sorted {
            self.keys.sort_unstable_by(|a, b| b.cmp(a));
        }
        &self.keys
    }
}

impl Sink for Collector {
    #[inline]
    fn threshold(&self) -> f32 {
        self.threshold
    }

    #[inline]
    fn push(&mut self, score: f32, id: u32) {
        let key = key(score, id);
        // Strictly worse than the k-th best already known: cannot be in the
        // top k (module header, step 2). The kernel has usually filtered on
        // the float threshold already; this is the exact version of that
        // test (it also settles ties by id) and the only filter the scalar
        // scan paths have.
        if key < self.threshold_key {
            return;
        }
        // `len < limit ≤ capacity` here, so this never reallocates.
        self.keys.push(key);
        if self.keys.len() == self.limit {
            self.compact();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn hits(keys: &[u64]) -> Vec<(u32, u32)> {
        keys.iter().map(|&k| unkey(k)).map(|h| (h.score.to_bits(), h.id)).collect()
    }

    /// What `TopK` returns for the same pushes, as (score bits, id).
    fn topk(pushes: &[(f32, u32)], k: usize) -> Vec<(u32, u32)> {
        let mut top = TopK::new(k);
        for &(s, id) in pushes {
            top.push(s, id);
        }
        top.into_sorted().iter().map(|h| (h.score.to_bits(), h.id)).collect()
    }

    fn collect(pushes: &[(f32, u32)], k: usize) -> Vec<(u32, u32)> {
        let mut c = Collector::with_capacity(k);
        for &(s, id) in pushes {
            // The way the kernel uses it: a float pre-filter, then push.
            if s >= Sink::threshold(&c) {
                c.push(s, id);
            }
            assert!(c.len() < 2 * k, "the buffer must never be left full");
        }
        hits(c.finish(true))
    }

    #[test]
    fn key_order_is_total_cmp_then_lower_id() {
        let scores = [
            f32::NEG_INFINITY, -1e30, -1.0, -f32::MIN_POSITIVE, -0.0, 0.0, f32::MIN_POSITIVE, 0.5, 1.0, 1e30, f32::INFINITY,
            f32::NAN,
        ];
        for (i, &a) in scores.iter().enumerate() {
            for (j, &b) in scores.iter().enumerate() {
                assert_eq!(key(a, 7).cmp(&key(b, 7)), a.total_cmp(&b), "{a} vs {b}");
                assert_eq!(i.cmp(&j), a.total_cmp(&b), "the list above is in total order");
            }
            // Equal scores: the lower id is the better (larger) key.
            assert!(key(a, 3) > key(a, 4));
            assert!(key(a, 0) > key(a, u32::MAX));
        }
        // The score dominates the id.
        assert!(key(1.0, u32::MAX) > key(0.99, 0));
    }

    proptest! {
        #[test]
        fn key_round_trips_every_bit_pattern(bits in any::<u32>(), id in any::<u32>()) {
            let h = unkey(key(f32::from_bits(bits), id));
            prop_assert_eq!((h.score.to_bits(), h.id), (bits, id));
        }

        #[test]
        fn key_order_matches_topk_order(a in any::<u32>(), b in any::<u32>(), ia in any::<u32>(), ib in any::<u32>()) {
            let (sa, sb) = (f32::from_bits(a), f32::from_bits(b));
            // TopK: better = higher score by total_cmp, then lower id.
            let better = sa.total_cmp(&sb).then_with(|| ib.cmp(&ia));
            prop_assert_eq!(key(sa, ia).cmp(&key(sb, ib)), better);
        }

        /// The exactness claim: same hits, same order as the heap, for any
        /// push order and any k, with distinct scores.
        #[test]
        fn equals_topk(scores in proptest::collection::vec(-1e3f32..1e3, 1..600), k in 1usize..60) {
            let pushes: Vec<(f32, u32)> = scores.iter().enumerate().map(|(i, &s)| (s, i as u32)).collect();
            prop_assert_eq!(collect(&pushes, k), topk(&pushes, k));
        }

        /// Heavy ties (five distinct scores, like Hamming estimates), pushed
        /// in a random order: the tie at the k-th place must go to the lower
        /// ids, exactly as in `TopK`.
        #[test]
        fn equals_topk_with_ties_in_any_order(
            (scores, order) in proptest::collection::vec(0u8..5, 1..600).prop_flat_map(|s| {
                let idx: Vec<usize> = (0..s.len()).collect();
                (Just(s), Just(idx).prop_shuffle())
            }),
            k in 1usize..60,
        ) {
            let pushes: Vec<(f32, u32)> = order.iter().map(|&i| (scores[i] as f32, i as u32)).collect();
            prop_assert_eq!(collect(&pushes, k), topk(&pushes, k));
        }

        /// The same id pushed several times (what boundary replication will
        /// do) is kept several times, as in `TopK`: removing duplicates is
        /// the rerank's job.
        #[test]
        fn equals_topk_with_repeated_ids(
            pushes in proptest::collection::vec((0u8..8, 0u32..20), 1..300),
            k in 1usize..40,
        ) {
            let pushes: Vec<(f32, u32)> = pushes.into_iter().map(|(s, id)| (s as f32, id)).collect();
            prop_assert_eq!(collect(&pushes, k), topk(&pushes, k));
        }
    }

    #[test]
    fn signed_zeros_infinities_and_nan_follow_topk() {
        let pushes: Vec<(f32, u32)> =
            [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1.0, f32::NAN, -1.0, 0.0, -0.0]
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s, i as u32))
                .collect();
        for k in 1..=pushes.len() + 1 {
            // No float pre-filter here: with a NaN threshold `>=` is false
            // for everything, and the kernel never sees NaN (it is refused
            // at the inputs). `push` alone must still agree with the heap.
            let mut c = Collector::with_capacity(k);
            pushes.iter().for_each(|&(s, id)| c.push(s, id));
            assert_eq!(hits(c.finish(true)), topk(&pushes, k), "k = {k}");
        }
    }

    #[test]
    fn threshold_is_the_kth_best_of_an_earlier_prefix() {
        let mut c = Collector::with_capacity(3);
        assert_eq!(Sink::threshold(&c), f32::NEG_INFINITY);
        for (id, s) in [5.0, 1.0, 4.0, 2.0, 3.0].into_iter().enumerate() {
            c.push(s, id as u32);
            assert_eq!(Sink::threshold(&c), f32::NEG_INFINITY, "no compaction before 2k pushes");
        }
        c.push(6.0, 5); // the sixth: full, compact to {6, 5, 4}
        assert_eq!((Sink::threshold(&c), c.len(), c.compactions()), (4.0, 3, 1));
        c.push(3.9, 6); // below the threshold: dropped
        assert_eq!(c.len(), 3);
        c.push(4.0, 7); // ties the threshold but has a higher id than the holder (id 2): dropped
        assert_eq!(c.len(), 3);
        c.push(4.0, 0); // ties the threshold with a lower id: kept
        assert_eq!(c.len(), 4);
        assert_eq!(hits(c.finish(true)), vec![(6f32.to_bits(), 5), (5f32.to_bits(), 0), (4f32.to_bits(), 0)]);
    }

    #[test]
    fn unsorted_finish_holds_the_same_set() {
        let pushes: Vec<(f32, u32)> = (0..1000u32).map(|i| (((i * 7919) % 1009) as f32, i)).collect();
        let mut c = Collector::with_capacity(50);
        pushes.iter().for_each(|&(s, id)| c.push(s, id));
        let mut got = hits(c.finish(false));
        got.sort_unstable();
        let mut want = topk(&pushes, 50);
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn fewer_pushes_than_k_returns_them_all() {
        let mut c = Collector::with_capacity(10);
        c.push(1.0, 1);
        c.push(2.0, 0);
        assert_eq!(hits(c.finish(true)), vec![(2f32.to_bits(), 0), (1f32.to_bits(), 1)]);
        assert!(Collector::with_capacity(4).finish(true).is_empty());
    }

    #[test]
    fn reset_reuses_the_buffer_and_forgets_the_threshold() {
        let mut c = Collector::with_capacity(8);
        let capacity = c.keys.capacity();
        (0..100u32).for_each(|i| c.push(i as f32, i));
        assert!(Sink::threshold(&c) > 0.0);
        c.reset(4);
        assert_eq!((c.len(), Sink::threshold(&c), c.compactions()), (0, f32::NEG_INFINITY, 0));
        c.push(-5.0, 9); // would be far below the old threshold
        assert_eq!(hits(c.finish(true)), vec![((-5f32).to_bits(), 9)]);
        assert_eq!(c.keys.capacity(), capacity, "a smaller k must not reallocate");
        c.reset(64);
        assert!(c.keys.capacity() >= 128, "a larger k grows the buffer once, at reset");
    }
}
