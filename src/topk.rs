//! Bounded top-k by score (higher is better), ties broken by lower id.
//!
//! Used by exact search ([`crate::flat`]), the exact-rows IVF path and the final
//! top-k of the rerank; the tier-1 scan uses [`crate::collect`] instead and is
//! tested against this heap.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// One search result: a vector id and its score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub score: f32,
    pub id: u32,
}

/// Heap entry ordered so `BinaryHeap` (a max-heap) keeps the *worst* hit on
/// top, which is what we evict when a better candidate arrives.
#[derive(Clone, Copy, PartialEq)]
struct Worst(Hit);

impl Eq for Worst {}
impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.id.cmp(&other.0.id))
    }
}
impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The best `k` hits seen so far, in a max-heap of the worst.
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Worst>,
}

impl TopK {
    /// An empty top-`k`; `k` must be positive.
    pub fn new(k: usize) -> Self {
        assert!(k > 0);
        Self { k, heap: BinaryHeap::with_capacity(k + 1) }
    }

    /// Lowest score currently kept, or -inf while not full. Callers can skip
    /// candidates with `score < threshold()`. A candidate with
    /// `score == threshold()` can still enter (it wins the tie if its id is lower).
    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.heap.len() < self.k { f32::NEG_INFINITY } else { self.heap.peek().unwrap().0.score }
    }

    /// Insert a candidate. The kept set is the top-k by (score desc, id asc)
    /// regardless of insertion order. IVF visits ids in list order, not id
    /// order, so ties at the k-th place must be broken by id, not by arrival.
    #[inline]
    pub fn push(&mut self, score: f32, id: u32) {
        let cand = Worst(Hit { score, id });
        if self.heap.len() < self.k {
            self.heap.push(cand);
        } else if let Some(mut worst) = self.heap.peek_mut() {
            // `Worst` orders the worst hit greatest, so "less than the top" = better.
            if cand < *worst {
                // Overwrite the worst hit in place. `PeekMut` restores the
                // heap order when it is dropped, with one sift-down; `pop`
                // followed by `push` would sift twice.
                *worst = cand;
            }
        }
    }

    /// Hits sorted best-first (ties broken by lower id).
    pub fn into_sorted(self) -> Vec<Hit> {
        let mut v: Vec<Hit> = self.heap.into_iter().map(|w| w.0).collect();
        v.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn matches_full_sort(scores in proptest::collection::vec(-1e3f32..1e3, 1..300), k in 1usize..50) {
            let mut t = TopK::new(k);
            for (i, s) in scores.iter().enumerate() { t.push(*s, i as u32); }
            let got: Vec<f32> = t.into_sorted().iter().map(|h| h.score).collect();

            let mut all = scores.clone();
            all.sort_by(|a, b| b.total_cmp(a));
            all.truncate(k);
            prop_assert_eq!(got, all);
        }

        /// Heavy ties (scores from a 5-value set, like small-integer LUT scores)
        /// inserted in a random order must give exactly the (score desc, id asc)
        /// top-k. This is what makes `ivf(nprobe = nlist) == flat` bit-identical.
        #[test]
        fn ties_independent_of_insertion_order(
            (scores, order) in proptest::collection::vec(0u8..5, 1..300).prop_flat_map(|s| {
                let idx: Vec<usize> = (0..s.len()).collect();
                (Just(s), Just(idx).prop_shuffle())
            }),
            k in 1usize..50,
        ) {
            let mut t = TopK::new(k);
            for &i in &order { t.push(scores[i] as f32, i as u32); }
            let got: Vec<(f32, u32)> = t.into_sorted().iter().map(|h| (h.score, h.id)).collect();

            let mut all: Vec<(f32, u32)> =
                scores.iter().enumerate().map(|(i, s)| (*s as f32, i as u32)).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            all.truncate(k);
            prop_assert_eq!(got, all);
        }
    }
}
