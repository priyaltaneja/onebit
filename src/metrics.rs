//! Quality and latency metrics for the benchmark binaries: recall@k against
//! exact search and nearest-rank latency percentiles.

use std::collections::HashSet;
use std::time::Duration;

/// |retrieved[..k] ∩ truth[..k]| / k  — "ANN recall": agreement with exact
/// search, NOT search quality. Search quality (nDCG/MRR vs human qrels) is a
/// separate measurement; the gap between the two is one of the project's
/// headline findings.
///
/// Duplicate ids in `retrieved` count once: an index that stores a vector in
/// more than one list (SOAR spilling) must not score recall above 1.
pub fn recall_at_k(retrieved: &[u32], truth: &[u32], k: usize) -> f64 {
    assert!(truth.len() >= k, "ground truth has fewer than k neighbours");
    let t: HashSet<u32> = truth[..k].iter().copied().collect();
    let got: HashSet<u32> = retrieved.iter().take(k).copied().collect();
    got.intersection(&t).count() as f64 / k as f64
}

/// Nearest-rank percentile (p in 0..=100) of a set of latencies.
pub fn percentile(sorted: &[Duration], p: f64) -> Duration {
    assert!(!sorted.is_empty());
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Percentiles and mean of one run's per-query latencies.
pub struct LatencySummary {
    pub p50: Duration,
    pub p95: Duration,
    pub p99: Duration,
    pub max: Duration,
    pub mean: Duration,
}

/// Sorts `lat` and summarises it (panics if empty).
pub fn summarize(mut lat: Vec<Duration>) -> LatencySummary {
    lat.sort();
    let mean = lat.iter().sum::<Duration>() / lat.len() as u32;
    LatencySummary {
        p50: percentile(&lat, 50.0),
        p95: percentile(&lat, 95.0),
        p99: percentile(&lat, 99.0),
        max: *lat.last().unwrap(),
        mean,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_counts_overlap_only_in_top_k() {
        assert_eq!(recall_at_k(&[1, 2, 3, 9], &[3, 2, 1, 4], 3), 1.0);
        assert_eq!(recall_at_k(&[1, 9, 8], &[1, 2, 3], 3), 1.0 / 3.0);
    }

    #[test]
    fn recall_ignores_duplicate_ids() {
        assert_eq!(recall_at_k(&[1, 1, 1], &[1, 2, 3], 3), 1.0 / 3.0);
    }

    #[test]
    fn percentile_nearest_rank() {
        let v: Vec<Duration> = (1..=100).map(Duration::from_millis).collect();
        assert_eq!(percentile(&v, 50.0), Duration::from_millis(50));
        assert_eq!(percentile(&v, 99.0), Duration::from_millis(99));
        assert_eq!(percentile(&v, 100.0), Duration::from_millis(100));
    }
}
