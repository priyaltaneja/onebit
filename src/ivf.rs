//! Inverted-file (IVF) index — **Day 2, yours to write.**
//!
//! Build:
//!   1. Train k-means on a sample (e.g. 50k of the 100k dev vectors; 500k of MS MARCO).
//!      Use spherical k-means (normalise centroids) since we score by inner product.
//!      `nlist` ≈ 4·sqrt(N) is a sane starting point (≈1.3k for 100k, ≈12k for 8.8M).
//!   2. Assign every vector to its best centroid; store each list contiguously
//!      (ids + vectors/codes back-to-back) so a probe is one sequential scan.
//!
//! Search:
//!   score all centroids → take the top `nprobe` lists → scan them → top-k.
//!
//! Things to measure (these become README findings, not just knobs):
//!   - recall@10 vs nprobe, and p99 vs nprobe (one curve: the Pareto front).
//!   - list-size distribution: k-means makes a few huge lists, and a query that
//!     probes one of them sets your p99. Try capping list size / balanced k-means.
//!   - time split: centroid scoring vs list scan. With nlist=12k and 256-d that
//!     first step is not free.
//!
//! Test against `flat::search`: at nprobe = nlist the result must be identical.

use crate::io::Matrix;
use crate::topk::Hit;

pub struct IvfParams {
    pub nlist: usize,
    pub train_sample: usize,
    pub kmeans_iters: usize,
    pub seed: u64,
}

pub struct Ivf {
    pub dim: usize,
    pub centroids: Matrix,
    /// `lists[c]` = ids of vectors assigned to centroid `c`.
    pub lists: Vec<Vec<u32>>,
}

impl Ivf {
    pub fn build(_base: &Matrix, _p: &IvfParams) -> Self {
        todo!("Day 2: spherical k-means + assignment")
    }

    pub fn search(&self, _base: &Matrix, _q: &[f32], _k: usize, _nprobe: usize) -> Vec<Hit> {
        todo!("Day 2: probe top-nprobe lists, exact scoring inside lists")
    }
}
