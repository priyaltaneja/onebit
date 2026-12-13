//! Exact (brute-force) inner-product search: ground truth (`gt`, `bench flat`)
//! and the oracle every index is tested against, so it favours being obviously
//! correct.

use crate::io::{Matrix, Rows};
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

/// Ground truth over any [`Rows`] source (an mmap'd f16 file, in practice)
/// without materialising it as f32: the rows are streamed once per block of
/// queries, each row decoded into a per-thread buffer and scored against the
/// whole block.
///
/// Returns, per query, the top `k` best first (ties by lower id): exactly
/// what [`search`] returns on the same rows as a [`Matrix`], bit for bit,
/// because the same `dot(row, query)` is applied to the same f32 values and
/// [`TopK`] keeps the same set whatever order the rows arrive in.
///
/// Memory: `QUERY_BLOCK × k` hits per worker. Cost: `n × nq × dim`
/// multiply-adds, parallel over rows.
pub fn search_rows_batch<R: Rows + ?Sized>(rows: &R, queries: &Matrix, k: usize) -> Vec<Vec<Hit>> {
    /// Queries scored per pass over the rows: enough to amortise decoding a
    /// row, few enough that their vectors (1 KB each at 256-d) stay in L2.
    const QUERY_BLOCK: usize = 256;
    /// Rows per parallel task.
    const ROW_CHUNK: usize = 8192;
    assert_eq!(queries.dim, rows.dim(), "query dimension mismatch");
    let (n, dim) = (rows.len(), rows.dim());
    let mut out = Vec::with_capacity(queries.len());
    for block in queries.data.chunks(QUERY_BLOCK * dim) {
        let nq = block.len() / dim;
        let fresh = || -> Vec<TopK> { (0..nq).map(|_| TopK::new(k)).collect() };
        let tops = (0..n.div_ceil(ROW_CHUNK))
            .into_par_iter()
            .fold(
                || (vec![0f32; dim], fresh()),
                |(mut row, mut tops), chunk| {
                    for i in chunk * ROW_CHUNK..((chunk + 1) * ROW_CHUNK).min(n) {
                        rows.row_into(i, &mut row);
                        for (q, top) in block.chunks_exact(dim).zip(tops.iter_mut()) {
                            let s = dot(&row, q);
                            if s >= top.threshold() {
                                top.push(s, i as u32);
                            }
                        }
                    }
                    (row, tops)
                },
            )
            .map(|(_, tops)| tops)
            .reduce(fresh, |mut a, b| {
                for (top, other) in a.iter_mut().zip(b) {
                    for h in other.into_sorted() {
                        top.push(h.score, h.id);
                    }
                }
                a
            });
        out.extend(tops.into_iter().map(TopK::into_sorted));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn streaming_ground_truth_equals_search_bit_for_bit() {
        // Enough rows for several parallel chunks, more queries than one
        // block, and coarse values so that scores tie.
        let mut state = 12345u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) % 7) as f32 - 3.0
        };
        let dim = 8;
        let base = Matrix::new(dim, (0..20_000 * dim).map(|_| next()).collect());
        let queries = Matrix::new(dim, (0..300 * dim).map(|_| next()).collect());
        let got = search_rows_batch(&base, &queries, 20);
        assert_eq!(got.len(), 300);
        for qi in [0, 1, 17, 255, 256, 299] {
            let want = search(&base, queries.row(qi), 20);
            let bits = |hits: &[Hit]| hits.iter().map(|h| (h.id, h.score.to_bits())).collect::<Vec<_>>();
            assert_eq!(bits(&got[qi]), bits(&want), "query {qi}");
        }
    }

    proptest! {
        #[test]
        fn dot_matches_naive(v in proptest::collection::vec((-1f32..1.0, -1f32..1.0), 0..200)) {
            let (a, b): (Vec<f32>, Vec<f32>) = v.into_iter().unzip();
            prop_assert!((dot(&a, &b) - dot_naive(&a, &b)).abs() < 1e-3);
        }
    }

    #[test]
    fn finds_itself_first() {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let base = Matrix::new(2, vec![1.0, 0.0, 0.0, 1.0, h, h]);
        let hits = search(&base, &[0.0, 1.0], 2);
        assert_eq!(hits[0].id, 1);
        assert_eq!(hits[1].id, 2);
    }
}
