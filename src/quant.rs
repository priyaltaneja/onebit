//! Matryoshka truncation + 1-bit codes — **Day 3, yours to write.**
//!
//! Pipeline (mirrors exa.ai/blog/building-web-scale-vector-db):
//!   f32[3072] --truncate+renorm--> f32[256] --sign bit--> [u8; 32]
//!   i.e. 12,288 bytes/vector -> 32 bytes/vector (384x smaller).
//!   `Matrix::truncate_dims` already does step one.
//!
//! Two ways to score a float query against binary docs:
//!   - Symmetric  : binarise the query too, score = -hamming(q_bits, d_bits).
//!                  Cheapest (XOR + popcount), loses the most information.
//!   - Asymmetric : keep the query in float, score = Σ_i q_i · (2·bit_i − 1).
//!                  Same doc storage, much better ranking. The fast version
//!                  precomputes per-nibble lookup tables (see `kernel.rs`).
//!
//! Quantify the gap: recall@10 for each, and how big the rescoring budget k'
//! has to be to recover e.g. 0.95 recall. Exa's post calls Hamming "lossy"
//! without a number — producing that number is the point.

pub const fn code_bytes(dim: usize) -> usize {
    dim.div_ceil(8)
}

/// Pack sign bits of `v` (bit = 1 if v_i > 0), LSB-first within each byte.
pub fn binarize(_v: &[f32], _out: &mut [u8]) {
    todo!("Day 3")
}

/// Symmetric score: higher is better.
pub fn hamming_score(_a: &[u8], _b: &[u8]) -> i32 {
    todo!("Day 3: -(popcount(a ^ b))")
}

/// Asymmetric score, scalar reference implementation. Every faster kernel
/// must agree with this one (property-test it).
pub fn asym_score_scalar(_q: &[f32], _code: &[u8]) -> f32 {
    todo!("Day 3: Σ q_i · (bit_i ? +1 : -1)")
}
