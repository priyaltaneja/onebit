//! Exact (brute-force) inner-product search. This is the oracle every other
//! index is measured against, so it favours being obviously correct.

use crate::io::Matrix;
use crate::topk::{Hit, TopK};
use rayon::prelude::*;

/// Dot product with 8 independent accumulators. A naive `iter().sum()` forces
/// a single serial dependency chain (float addition isn't associative, so the
/// compiler won't reorder it); splitting the sum lets LLVM emit NEON FMAs.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] = x[i].mul_add(y[i], acc[i]);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Reference dot product: one accumulator, no tricks. Used only in tests.
pub fn dot_naive(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Top-k by inner product for one query, single-threaded (what you time).
pub fn search(base: &Matrix, q: &[f32], k: usize) -> Vec<Hit> {
    assert_eq!(q.len(), base.dim);
    let mut top = TopK::new(k);
    for i in 0..base.len() {
        top.push(dot(base.row(i), q), i as u32);
    }
    top.into_sorted()
}

/// Ground truth for a batch of queries, parallel across queries.
pub fn search_batch(base: &Matrix, queries: &Matrix, k: usize) -> Vec<Vec<Hit>> {
    (0..queries.len()).into_par_iter().map(|i| search(base, queries.row(i), k)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn dot_matches_naive(v in proptest::collection::vec((-1f32..1.0, -1f32..1.0), 0..200)) {
            let (a, b): (Vec<f32>, Vec<f32>) = v.into_iter().unzip();
            prop_assert!((dot(&a, &b) - dot_naive(&a, &b)).abs() < 1e-3);
        }
    }

    #[test]
    fn finds_itself_first() {
        let base = Matrix::new(2, vec![1.0, 0.0, 0.0, 1.0, 0.7071, 0.7071]);
        let hits = search(&base, &[0.0, 1.0], 2);
        assert_eq!(hits[0].id, 1);
        assert_eq!(hits[1].id, 2);
    }
}
