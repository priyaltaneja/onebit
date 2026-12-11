//! Fast asymmetric scoring — **Day 4–5, yours to write.** This is the part an
//! interviewer will ask you to whiteboard, so keep it small and explainable.
//!
//! Idea (the "PSHUFB trick" from Exa's post; on ARM it's `vqtbl1q_u8`):
//!   For each 4-bit nibble position j of the code, precompute a 16-entry table
//!     T_j[n] = Σ_{b=0..3} q_{4j+b} · (bit_b(n) ? +1 : -1)
//!   then score(code) = Σ_j T_j[nibble_j(code)].
//!   Quantise the tables to u8/i8 (with a per-query scale + offset) so 16 table
//!   lookups happen in one NEON instruction, and accumulate in u16 lanes.
//!   Score 16 or 32 codes at a time with codes laid out "transposed" so one
//!   register holds the same nibble position from 16 different docs.
//!
//! Rules for yourself:
//!   - Every `unsafe` block gets a `// SAFETY:` comment you could defend out loud.
//!   - Property-test against `quant::asym_score_scalar` (ordering must match
//!     up to the table-quantisation error you can bound analytically).
//!   - Microbenchmark docs/sec/core and compare to memory bandwidth: if you're
//!     near the bandwidth ceiling, further compute tricks won't help.

/// Per-query lookup tables: `dim / 4` tables × 16 entries.
pub struct NibbleLut {
    pub tables: Vec<[f32; 16]>,
}

impl NibbleLut {
    pub fn new(_q: &[f32]) -> Self {
        todo!("Day 4: build the dim/4 × 16 tables")
    }

    /// Scalar LUT scoring — the stepping stone between `asym_score_scalar` and NEON.
    pub fn score(&self, _code: &[u8]) -> f32 {
        todo!("Day 4")
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    //! `std::arch::aarch64` intrinsics: vqtbl1q_u8, vandq_u8, vshrq_n_u8, vaddw_u8 ...
    //! TODO Day 5.
}
