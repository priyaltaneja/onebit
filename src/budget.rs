//! The probe budget: how many lists one query scans, between routing and the
//! tier-1 scan.
//!
//! Routing scores every centroid and sorts the best few. The budget then
//! answers one question: of those, how many are scanned? Scan time is
//! proportional to the codes scanned, so this number *is* the query's cost,
//! and its spread across queries is the spread of the service time.
//!
//! Two rules are implemented, and a third is a seam:
//!
//! - [`Budget::Fixed`]: always `nprobe`. With fixed-size lists every query
//!   then scans almost the same number of codes: the flattest service time,
//!   but easy queries pay for lists they do not need and hard ones get no
//!   more than the rest.
//! - [`Budget::Epsilon`] (an additive inner-product variant of SPANN's rule;
//!   SPANN's own is multiplicative on distance, `dist ≤ (1 + ε)·dist_best`):
//!   scan list `j` while its
//!   centroid score is within `ε` of the best, `s_j ≥ s_1 − ε`. A query that
//!   sits in the middle of one cluster has one high score and a gap, and
//!   stops early; a query between clusters has many near-equal scores and
//!   keeps going. The count is clamped to `[p_min, p_cap]`.
//! - **Learned** (studied offline only, docs/engine/budget_learned.md): `p = clamp(f(features), p_min, p_cap)` with
//!   a small tree model. The seam is [`Budget::probes`]: it receives the
//!   sorted centroid scores of the `p_cap` best lists, which are the model's
//!   main features, and returns a count. A new variant needs nothing else
//!   from the pipeline.
//!
//! **The cap is hard.** Every rule states the most lists it can ever probe
//! ([`Budget::cap`]). Routing sorts exactly that many, no rule can return
//! more, and with a list capacity of `L_max` vectors a query scans at most
//! `cap · L_max` codes whatever its vector looks like. An adaptive rule
//! without a cap moves the tail from "unlucky routing" to "unlucky budget".

/// How many of the best-scoring lists a query scans.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Budget {
    /// Scan the `nprobe` best lists (clamped to `1..=nlist`).
    Fixed(usize),
    /// Scan list `j` (1-based, best first) while `s_j ≥ s_1 − eps`, but at
    /// least `p_min` and at most `p_cap` lists.
    ///
    /// `eps` is in centroid-score units (inner product with a unit
    /// centroid). `eps = 0` scans only the lists that tie the best one;
    /// a negative or NaN `eps` selects nothing and so yields `p_min`.
    /// `p_min` is raised to 1 and `p_cap` lowered to `nlist` if they are
    /// outside; `p_min` above `p_cap` is lowered to `p_cap` (the cap wins).
    Epsilon { eps: f32, p_min: usize, p_cap: usize },
}

impl Budget {
    /// The most lists this budget can probe on an index of `nlist` lists:
    /// the number of centroids routing has to select and sort. Always in
    /// `1..=nlist`.
    pub fn cap(&self, nlist: usize) -> usize {
        match *self {
            Budget::Fixed(nprobe) => nprobe.clamp(1, nlist),
            Budget::Epsilon { p_cap, .. } => p_cap.clamp(1, nlist),
        }
    }

    /// How many lists to probe, given `best`: the centroid scores of the
    /// [`Budget::cap`] best lists, best first. The answer is in
    /// `1..=best.len()` and the lists to scan are that prefix.
    pub fn probes(&self, best: &[f32]) -> usize {
        assert!(!best.is_empty(), "routing must offer at least one list");
        match *self {
            // Routing cuts `best` to the cap, which for Fixed is nprobe
            // itself; the clamp makes the answer right for any slice.
            Budget::Fixed(nprobe) => nprobe.clamp(1, best.len()),
            Budget::Epsilon { eps, p_min, .. } => {
                let floor = best[0] - eps;
                // The scores are sorted, so the lists that pass are a prefix
                // and counting them is finding where the prefix ends.
                let within = best.iter().take_while(|&&s| s >= floor).count();
                // `max` then `min`: if p_min exceeds the cap, the cap wins.
                within.max(p_min).max(1).min(best.len())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Scores sorted best first, as routing hands them over.
    fn sorted(mut v: Vec<f32>) -> Vec<f32> {
        v.sort_by(|a, b| b.total_cmp(a));
        v
    }

    /// What the pipeline does: cut to the cap, then ask.
    fn probes(b: Budget, scores: &[f32]) -> usize {
        b.probes(&scores[..b.cap(scores.len())])
    }

    #[test]
    fn fixed_is_nprobe_clamped_to_the_index() {
        let scores = sorted((0..10).map(|i| i as f32 * 0.1).collect());
        assert_eq!(Budget::Fixed(4).cap(10), 4);
        assert_eq!(probes(Budget::Fixed(4), &scores), 4);
        // The old `Ivf::route` clamp: 0 → 1, beyond nlist → nlist.
        assert_eq!(probes(Budget::Fixed(0), &scores), 1);
        assert_eq!(probes(Budget::Fixed(99), &scores), 10);
        // Asked directly with more scores than nprobe, it still answers nprobe.
        assert_eq!(Budget::Fixed(4).probes(&scores), 4);
        assert_eq!(Budget::Fixed(0).probes(&scores), 1);
    }

    #[test]
    fn epsilon_counts_the_lists_within_eps_of_the_best() {
        let scores = [0.90, 0.88, 0.85, 0.70, 0.69, 0.10];
        let rule = |eps: f32| Budget::Epsilon { eps, p_min: 1, p_cap: 6 };
        assert_eq!(probes(rule(0.0), &scores), 1);
        assert_eq!(probes(rule(0.03), &scores), 2);
        assert_eq!(probes(rule(0.06), &scores), 3);
        assert_eq!(probes(rule(0.205), &scores), 4);
        assert_eq!(probes(rule(0.25), &scores), 5);
        assert_eq!(probes(rule(10.0), &scores), 6);
        // The boundary is inclusive: s_j ≥ s_1 − ε, in f32 arithmetic.
        let (s1, eps) = (0.5f32, 0.25f32);
        assert_eq!(probes(Budget::Epsilon { eps, p_min: 1, p_cap: 2 }, &[s1, s1 - eps]), 2);
    }

    #[test]
    fn epsilon_ties_with_the_best_are_all_probed_at_eps_zero() {
        let scores = [0.5, 0.5, 0.5, 0.4];
        assert_eq!(probes(Budget::Epsilon { eps: 0.0, p_min: 1, p_cap: 4 }, &scores), 3);
    }

    #[test]
    fn epsilon_is_clamped_to_p_min_and_p_cap() {
        let scores = [0.9, 0.5, 0.4, 0.3, 0.2, 0.1];
        // One list is within ε, p_min asks for three.
        assert_eq!(probes(Budget::Epsilon { eps: 0.1, p_min: 3, p_cap: 5 }, &scores), 3);
        // All six are within ε, the cap allows four.
        assert_eq!(probes(Budget::Epsilon { eps: 5.0, p_min: 1, p_cap: 4 }, &scores), 4);
        // The cap wins over p_min, and both are clamped to the index.
        assert_eq!(probes(Budget::Epsilon { eps: 0.0, p_min: 5, p_cap: 2 }, &scores), 2);
        assert_eq!(probes(Budget::Epsilon { eps: 5.0, p_min: 0, p_cap: 100 }, &scores), 6);
        assert_eq!(probes(Budget::Epsilon { eps: 0.0, p_min: 0, p_cap: 0 }, &scores), 1);
        // A meaningless ε selects nothing: p_min.
        assert_eq!(probes(Budget::Epsilon { eps: f32::NAN, p_min: 2, p_cap: 6 }, &scores), 2);
        assert_eq!(probes(Budget::Epsilon { eps: -1.0, p_min: 2, p_cap: 6 }, &scores), 2);
    }

    proptest! {
        /// A larger ε never probes fewer lists, and the answer always
        /// respects the clamps.
        #[test]
        fn epsilon_is_monotone_and_capped(
            scores in proptest::collection::vec(-1f32..1.0, 1..80),
            eps_a in 0f32..2.5,
            eps_b in 0f32..2.5,
            p_min in 0usize..90,
            p_cap in 0usize..90,
        ) {
            let scores = sorted(scores);
            let nlist = scores.len();
            let (lo, hi) = if eps_a <= eps_b { (eps_a, eps_b) } else { (eps_b, eps_a) };
            let at = |eps: f32| probes(Budget::Epsilon { eps, p_min, p_cap }, &scores);
            let (few, many) = (at(lo), at(hi));
            prop_assert!(few <= many, "eps {lo} probes {few}, eps {hi} probes {many}");

            let cap = p_cap.clamp(1, nlist);
            for p in [few, many] {
                prop_assert!(p >= 1 && p <= cap, "p = {p}, cap = {cap}");
                prop_assert!(p >= p_min.min(cap), "p = {p} below p_min = {p_min}");
            }
            // Against the definition: the largest prefix within ε, clamped.
            let within = scores.iter().filter(|&&s| s >= scores[0] - hi).count();
            prop_assert_eq!(many, within.max(p_min).max(1).min(cap));
        }

        /// With ε large enough to cover every score the rule degenerates to
        /// Fixed(p_cap); with p_min = p_cap it is Fixed whatever ε is.
        #[test]
        fn epsilon_degenerates_to_fixed(scores in proptest::collection::vec(-1f32..1.0, 1..80), p in 1usize..90, eps in 0f32..0.5) {
            let scores = sorted(scores);
            let fixed = probes(Budget::Fixed(p), &scores);
            prop_assert_eq!(probes(Budget::Epsilon { eps: 4.0, p_min: 1, p_cap: p }, &scores), fixed);
            prop_assert_eq!(probes(Budget::Epsilon { eps, p_min: p, p_cap: p }, &scores), fixed);
        }
    }
}
