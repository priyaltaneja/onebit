//! Tier-1 scan kernel: milestone B3 of PLAN.md (§2.4).
//!
//! The scan has to compute, for every code of every probed list,
//!
//! ```text
//!   score = s_m + α′ · Σ_i q_i · s_i        s_i = ±1 from the code's bit i
//! ```
//!
//! [`crate::quant::asym_score_scalar`] does the sum one dimension at a time.
//! This file does it 32 codes at a time with table lookups. The full
//! derivations, the instruction walkthrough and the measured numbers are in
//! docs/engine/kernel.md; this header is the short version.
//!
//! **1. Lookup tables.** Cut the 256 dimensions into 64 groups of 4. A code's
//! 4 bits in group `j` are a *nibble* `n ∈ 0..16`, and the group's share of
//! the sum can only take 16 values, so precompute them once per query:
//!
//! ```text
//!   T_j[n] = Σ_{b<4} q_{4j+b} · (2·bit_b(n) − 1)         Σ_i q_i·s_i = Σ_j T_j[nibble_j]
//! ```
//!
//! **2. u8 tables.** A 16-entry table of bytes fits one SIMD register, and
//! one instruction (`TBL` on ARM, `PSHUFB` on x86) then does 16 lookups. So
//! the f32 tables are rounded to bytes with one step `Δ` for all tables and
//! one offset per table ([`LutU8`]); the sum of 64 bytes fits a u16.
//!
//! **3. Transposed blocks.** For one instruction to look up *16 different
//! codes*, the 16 nibbles it reads must be the same nibble position of 16
//! codes. So codes are stored 32 to a block, position by position
//! ([`write_code`]).
//!
//! **4. Float stage.** Per block, the 32 u16 sums become scores with two
//! fused multiply-adds, are compared with the current threshold of whatever
//! collects the candidates (a [`Sink`]: B4's append buffer, or the B3 heap),
//! and only the survivors are pushed.
//!
//! **The correctness ladder.** Each rung is tested against the one before:
//!
//! | rung | what | agrees with the previous rung |
//! |---|---|---|
//! | 1 | [`crate::quant::asym_score_scalar`] (f32, per dimension) | — |
//! | 2 | [`LutF32`] (f32 tables, per nibble) | to float rounding |
//! | 3 | scalar u8 tables, u16 sums | within `α′·Δ·(D/8)` (hard), `≈ α′·Δ·√(D/48)` (RMS) |
//! | 4 | NEON (aarch64) | **bit for bit** |
//! | 5 | AVX2 (x86_64) | **bit for bit** |
//!
//! Rungs 3 to 5 are the same integer sums followed by the same two IEEE
//! fused multiply-adds, which is why they can be compared with `==`.
//!
//! **NaN never enters.** The survivor test is `score >= threshold`, which is
//! false for a NaN score, while both sinks order with `total_cmp` and
//! would keep one. So that the two can never disagree, NaN is ruled out at
//! the inputs instead: [`LutU8::quantise`] refuses a query whose tables are
//! not finite, [`Kernel::scan_list`] refuses a non-finite `s_m`, and the
//! scales must be finite (`search::Codes::encode` refuses to store one that
//! is not). With finite `α′`, finite `Δ·acc + C` and finite `s_m`, the two
//! multiply-adds can overflow to ±∞ at worst, and ±∞ compares like any
//! other number.
//!
//! **Unsafe.** Everything unsafe in this file is one of two things: a load or
//! store through a pointer taken from a slice whose length is fixed by the
//! line that produced it, or a call into a `#[target_feature]` function after
//! the feature was detected. Each has its own `// SAFETY:` comment.

use crate::quant;
use crate::collect::Sink;
use half::f16;

// ---------------------------------------------------------------------------
// 1. Block layout
// ---------------------------------------------------------------------------

/// Codes per block. 32 because one 16-byte register holds one nibble of 32
/// codes: 16 in its low nibbles and 16 in its high nibbles.
pub const BLOCK: usize = 32;

/// Largest dimension the u8 kernel accepts. A u16 sum of `D/4` table entries
/// of at most 255 must not wrap: `(D/4)·255 ≤ 65,535` gives `D ≤ 1,028`. At
/// D = 256 the largest possible sum is 16,320, a quarter of the range.
pub const MAX_DIM: usize = 1024;

/// Nibble positions in a code of `dim` bits.
pub const fn positions(dim: usize) -> usize {
    dim / 4
}

/// Bytes in one block: 16 per nibble position, 1,024 at D = 256. (The same
/// as 32 row-major codes: transposing moves bits around, it adds none.)
pub const fn block_bytes(dim: usize) -> usize {
    16 * positions(dim)
}

/// Blocks needed for a list of `n` codes; the last one may be partly empty.
pub const fn blocks_for(n: usize) -> usize {
    n.div_ceil(BLOCK)
}

/// Store the row-major `code` in slot `slot` (0..32) of `block`. The slot
/// must still be zero (bits are OR-ed in).
///
/// **The layout.** A row-major code packs dimension `i` at bit `i % 8` of
/// byte `i / 8` ([`quant::binarize`]). Its nibble `j` is therefore the low
/// (j even) or high (j odd) half of byte `j / 2`, and bit `b` of that nibble
/// is dimension `4j + b`.
///
/// A block has 16 bytes for each nibble position `j`, at
/// `block[16j .. 16j + 16]`. Byte `c` of those 16 holds nibble `j` of *two*
/// codes: slot `c` in its low half and slot `c + 16` in its high half.
///
/// ```text
///   dimension i of the code in slot t   →   byte 16·(i/4) + (t % 16),  bit (i % 4) + 4·(t / 16)
/// ```
pub fn write_code(block: &mut [u8], slot: usize, code: &[u8]) {
    assert_eq!(block.len(), BLOCK * code.len(), "block and code disagree on the dimension");
    assert!(slot < BLOCK, "a block has {BLOCK} slots");
    let (column, shift) = (slot % 16, 4 * (slot / 16));
    for (byte_index, &byte) in code.iter().enumerate() {
        let j = 2 * byte_index; // the byte holds nibbles j (low) and j + 1 (high)
        block[16 * j + column] |= (byte & 0x0F) << shift;
        block[16 * (j + 1) + column] |= (byte >> 4) << shift;
    }
}

/// The inverse of [`write_code`]: rebuild the row-major code of `slot`.
/// Used by the scalar reference paths (the f32 estimator, Hamming) and by
/// tests; the kernels never un-transpose.
pub fn read_code(block: &[u8], slot: usize, code: &mut [u8]) {
    assert_eq!(block.len(), BLOCK * code.len(), "block and code disagree on the dimension");
    assert!(slot < BLOCK, "a block has {BLOCK} slots");
    let (column, shift) = (slot % 16, 4 * (slot / 16));
    for (byte_index, byte) in code.iter_mut().enumerate() {
        let j = 2 * byte_index;
        let low = (block[16 * j + column] >> shift) & 0x0F;
        let high = (block[16 * (j + 1) + column] >> shift) & 0x0F;
        *byte = low | (high << 4);
    }
}

/// Transpose `n` row-major codes (`code_bytes` each, back to back) into
/// `blocks`, which must be exactly `blocks_for(n)` blocks long. Slots past
/// `n` in the last block are left zero.
pub fn pack_blocks_into(codes: &[u8], code_bytes: usize, blocks: &mut [u8]) {
    assert!(code_bytes > 0 && codes.len() % code_bytes == 0, "codes are not a whole number of rows");
    let (n, block_bytes) = (codes.len() / code_bytes, BLOCK * code_bytes);
    assert_eq!(blocks.len(), blocks_for(n) * block_bytes, "the output is not blocks_for(n) blocks");
    blocks.fill(0); // `write_code` ORs bits in
    for (t, code) in codes.chunks_exact(code_bytes).enumerate() {
        let block = &mut blocks[(t / BLOCK) * block_bytes..][..block_bytes];
        write_code(block, t % BLOCK, code);
    }
}

/// [`pack_blocks_into`] a new vector.
pub fn pack_blocks(codes: &[u8], code_bytes: usize) -> Vec<u8> {
    assert!(code_bytes > 0 && codes.len() % code_bytes == 0, "codes are not a whole number of rows");
    let mut blocks = vec![0u8; blocks_for(codes.len() / code_bytes) * BLOCK * code_bytes];
    pack_blocks_into(codes, code_bytes, &mut blocks);
    blocks
}

// ---------------------------------------------------------------------------
// 2. Lookup tables
// ---------------------------------------------------------------------------

/// Rung 2: one 16-entry f32 table per nibble position,
/// `T_j[n] = Σ_{b<4} q_{4j+b} · (2·bit_b(n) − 1)`.
///
/// Entry `n` is the contribution of dimensions `4j..4j+4` to `Σ q_i·s_i` when
/// the code's bits there spell `n` (bit `b` of `n` set means `s_{4j+b} = +1`).
pub struct LutF32 {
    /// Private so that the count stays what `new` made it: positive and even.
    tables: Vec<[f32; 16]>,
}

impl LutF32 {
    /// Build the `dim / 4` tables for query `q` (rotated first if the codes
    /// are): 16 sums of four terms each per table.
    pub fn new(q: &[f32]) -> Self {
        let mut lut = Self::zeroed(q.len());
        lut.fill(q);
        lut
    }

    /// All-zero tables for `dim` dimensions (the tables of the zero query).
    /// The allocation of a per-worker scratch; [`LutF32::fill`] then
    /// overwrites it for each query.
    pub fn zeroed(dim: usize) -> Self {
        assert!(dim > 0 && dim % 8 == 0, "dim must be a positive multiple of 8");
        Self { tables: vec![[0f32; 16]; dim / 4] }
    }

    /// Overwrite the tables with those of query `q`. No allocation; `q` must
    /// have the dimension the tables were made for.
    pub fn fill(&mut self, q: &[f32]) {
        assert_eq!(q.len(), 4 * self.tables.len(), "query has the wrong dimension for these tables");
        for (table, q4) in self.tables.iter_mut().zip(q.chunks_exact(4)) {
            for (n, entry) in table.iter_mut().enumerate() {
                let term = |b: usize| if (n >> b) & 1 == 1 { q4[b] } else { -q4[b] };
                *entry = (term(0) + term(1)) + (term(2) + term(3));
            }
        }
    }

    /// The tables, one per nibble position.
    pub fn tables(&self) -> &[[f32; 16]] {
        &self.tables
    }

    /// `Σ_j T_j[nibble_j]` for one row-major code: the same number as
    /// [`quant::asym_score_scalar`] up to the order of the additions.
    pub fn score(&self, code: &[u8]) -> f32 {
        assert_eq!(2 * code.len(), self.tables.len(), "code and tables disagree on the dimension");
        let (mut even, mut odd) = (0f32, 0f32);
        for (pair, &byte) in self.tables.chunks_exact(2).zip(code) {
            even += pair[0][(byte & 0x0F) as usize];
            odd += pair[1][(byte >> 4) as usize];
        }
        even + odd
    }

    /// The same sum for all 32 slots of a transposed block.
    pub fn score_block(&self, block: &[u8], out: &mut [f32; BLOCK]) {
        assert_eq!(block.len(), 16 * self.tables.len(), "block and tables disagree on the dimension");
        out.fill(0.0);
        for (codes, table) in block.chunks_exact(16).zip(&self.tables) {
            for t in 0..16 {
                out[t] += table[(codes[t] & 0x0F) as usize];
                out[t + 16] += table[(codes[t] >> 4) as usize];
            }
        }
    }
}

/// Rung 3's tables: [`LutF32`] rounded to bytes.
///
/// ```text
///   lo_j = min_n T_j[n]                  the offset of table j
///   Δ    = max_j (max T_j − min T_j) / 255      one step for all tables
///   u8_j[n] = round((T_j[n] − lo_j) / Δ)        in 0..=255
///   C    = Σ_j lo_j
///
///   Σ_j T_j[nibble_j]  ≈  Δ · Σ_j u8_j[nibble_j] + C  =  Δ·acc + C
/// ```
///
/// **Why one Δ.** With a shared step the bytes of different tables are in the
/// same unit, so they can be added as plain integers and scaled once at the
/// end. A step per table would use each table's 8 bits better but would need
/// a multiply per lookup. The offsets can differ per table because they only
/// ever appear summed: `C` is one number per query.
///
/// **Error.** Rounding moves each entry by at most `Δ/2`, so the sum of
/// `D/4` lookups is off by at most `(D/8)·Δ` (32Δ at D = 256). If the
/// rounding errors are independent and uniform in `±Δ/2` (variance `Δ²/12`
/// each) the RMS error is `Δ·√(D/48)` (2.3Δ at D = 256). Multiply by `α′` for
/// the error of the final score.
///
/// **Invariants** (the fields are private so that only [`LutU8::quantise`]
/// can establish them, and the kernels rely on them):
///
/// - the number of tables is positive, **even** (the AVX2 kernel reads two
///   per register) and at most `MAX_DIM / 4` (the u16 sums cannot wrap);
/// - `Δ`, `C` and `C + Δ·255·(D/4)` are finite, so every `Δ·acc + C` is.
pub struct LutU8 {
    /// 16 bytes per nibble position, back to back: table `j` is
    /// `tables[16j .. 16j + 16]`.
    tables: Vec<u8>,
    /// The step `Δ`, in units of `Σ q_i·s_i`.
    delta: f32,
    /// The offset `C = Σ_j min T_j`.
    c: f32,
}

impl LutU8 {
    /// Build and quantise the tables for query `q`.
    pub fn new(q: &[f32]) -> Self {
        Self::quantise(&LutF32::new(q))
    }

    /// Round f32 tables to bytes (the formulas are on the type).
    ///
    /// Panics if the query was not finite (NaN, ±∞, or so large that the
    /// tables overflow): a NaN here would become a NaN score for every code.
    pub fn quantise(lut: &LutF32) -> Self {
        let mut tables = Self::zeroed(4 * lut.tables.len());
        tables.requantise(lut);
        tables
    }

    /// All-zero tables for `dim` dimensions: `Δ = C = 0`, the tables of the
    /// zero query, so the invariants hold. The allocation of a per-worker
    /// scratch; [`LutU8::requantise`] then overwrites it for each query.
    pub fn zeroed(dim: usize) -> Self {
        // dim a positive multiple of 8 = a positive, even number of tables.
        assert!(
            dim > 0 && dim % 8 == 0,
            "the kernels need a positive, even number of nibble positions (dim a multiple of 8), got dim {dim}"
        );
        let positions = self::positions(dim);
        assert!(positions <= self::positions(MAX_DIM), "the u16 accumulators overflow beyond {MAX_DIM} dimensions");
        Self { tables: vec![0u8; 16 * positions], delta: 0.0, c: 0.0 }
    }

    /// [`LutU8::quantise`] into the existing tables: no allocation. `lut`
    /// must have the dimension these tables were made for.
    ///
    /// Panics like `quantise` on a non-finite query, and then leaves `self`
    /// in an unspecified (but still invariant-respecting) state.
    pub fn requantise(&mut self, lut: &LutF32) {
        let positions = lut.tables.len();
        assert_eq!(16 * positions, self.tables.len(), "f32 and u8 tables disagree on the dimension");
        let low = |t: &[f32; 16]| t.iter().copied().fold(f32::INFINITY, f32::min);
        let high = |t: &[f32; 16]| t.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        // `f32::max` ignores a NaN operand, so check the entries themselves.
        assert!(
            lut.tables.iter().flatten().all(|x| x.is_finite()),
            "the query is not finite (NaN or infinity): cannot build lookup tables"
        );
        let widest = lut.tables.iter().map(|t| high(t) - low(t)).fold(0f32, f32::max);
        let delta = widest / 255.0;

        let mut c = 0f64;
        for (bytes, table) in self.tables.chunks_exact_mut(16).zip(&lut.tables) {
            let lo = low(table);
            c += lo as f64;
            // An all-zero query has Δ = 0: every byte is 0 and Δ·acc + C = 0.
            // Otherwise divide by Δ (rather than multiply by 1/Δ, which
            // rounds twice and can land a half-way value on the other side).
            // `as u8` saturates, so 255.0001 still becomes 255.
            for (byte, &x) in bytes.iter_mut().zip(table) {
                *byte = if delta > 0.0 { ((x - lo) / delta).round() as u8 } else { 0 };
            }
        }
        let c = c as f32;
        // The largest value Δ·acc + C can take. Finite here means finite for
        // every code (the smallest is C itself).
        let top = delta.mul_add(255.0 * positions as f32, c);
        assert!(
            delta.is_finite() && c.is_finite() && top.is_finite(),
            "the query is too large for f32 lookup tables (Δ = {delta}, C = {c})"
        );
        (self.delta, self.c) = (delta, c);
    }

    /// The bytes of all tables: 16 per nibble position, back to back.
    pub fn tables(&self) -> &[u8] {
        &self.tables
    }

    /// The step `Δ`, in units of `Σ q_i·s_i`.
    pub fn delta(&self) -> f32 {
        self.delta
    }

    /// The offset `C = Σ_j min T_j`.
    pub fn c(&self) -> f32 {
        self.c
    }

    /// Nibble positions (= number of tables).
    pub fn positions(&self) -> usize {
        self.tables.len() / 16
    }

    /// Size of the blocks these tables score.
    pub fn block_bytes(&self) -> usize {
        self.tables.len()
    }
}

// ---------------------------------------------------------------------------
// 3. Rung 3: the scalar u8 kernel
// ---------------------------------------------------------------------------

/// Integer stage: `acc[t] = Σ_j u8_j[nibble j of slot t]` for the 32 slots.
/// At most `255 · D/4 ≤ 65,280` ([`MAX_DIM`]), so the u16 cannot wrap.
fn accumulate_scalar(lut: &LutU8, block: &[u8]) -> [u16; BLOCK] {
    let mut acc = [0u16; BLOCK];
    for (codes, table) in block.chunks_exact(16).zip(lut.tables.chunks_exact(16)) {
        for t in 0..16 {
            acc[t] += table[(codes[t] & 0x0F) as usize] as u16;
            acc[t + 16] += table[(codes[t] >> 4) as usize] as u16;
        }
    }
    acc
}

/// Score one block, scalar. Writes the 32 scores and returns the survivor
/// mask: bit `t` is set iff `scores[t] >= threshold`.
///
/// The float stage is exactly two fused multiply-adds per slot,
///
/// ```text
///   sign_dot = fma(Δ, acc, C)          score = fma(α′, sign_dot, s_m)
/// ```
///
/// and the SIMD kernels do the same two operations in the same order. An FMA
/// is correctly rounded by IEEE 754, so there is exactly one right answer for
/// given inputs, and scalar and SIMD produce the same bits.
fn score_block_scalar(
    lut: &LutU8,
    block: &[u8],
    alpha: &[f16; BLOCK],
    s_m: f32,
    threshold: f32,
    scores: &mut [f32; BLOCK],
) -> u32 {
    let acc = accumulate_scalar(lut, block);
    let mut keep = 0u32;
    for t in 0..BLOCK {
        let sign_dot = lut.delta.mul_add(acc[t] as f32, lut.c);
        scores[t] = quant::estimate(s_m, alpha[t].to_f32(), sign_dot);
        keep |= ((scores[t] >= threshold) as u32) << t;
    }
    keep
}

/// The 32 scales of the block that starts at list position `start`. A full
/// block borrows them from `scales`; the last, partial block is copied into
/// `pad` (which must be zero beyond the copy), so that a kernel can always
/// load 32 values without reading past the end of the list.
#[inline]
fn block_alpha<'a>(scales: &'a [f16], start: usize, pad: &'a mut [f16; BLOCK]) -> &'a [f16; BLOCK] {
    let rest = &scales[start..];
    match rest.first_chunk::<BLOCK>() {
        Some(full) => full,
        None => {
            pad[..rest.len()].copy_from_slice(rest);
            pad
        }
    }
}

/// Panic unless the three per-list arrays describe the same list and the
/// list's exact term is finite (see "NaN never enters" at the top).
fn check_list(lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32) {
    assert_eq!(scales.len(), ids.len(), "one scale per id");
    assert_eq!(blocks.len(), blocks_for(ids.len()) * lut.block_bytes(), "blocks do not match the list length");
    assert!(s_m.is_finite(), "the list's exact term ⟨q, reference⟩ is not finite: {s_m}");
    // The encoder guarantees finite scales; re-checking every one on every
    // scan would cost a pass over the list, so only debug builds do.
    debug_assert!(scales.iter().all(|a| a.is_finite()), "a tier-1 scale is not finite");
}

/// Scan one list, scalar: score every block and push the survivors.
///
/// **Threshold.** A candidate can only be kept if its score is at least the
/// sink's threshold ([`Sink::threshold`]; equal scores can win on id). The
/// threshold is read once per block. Pushes inside the block can only raise
/// it, so the stale value lets through a superset of what the fresh one
/// would, and `push` itself makes the final decision: nothing that belongs
/// in the top `k` is ever dropped here. This holds for the heap
/// ([`crate::topk::TopK`], whose threshold moves with every push) and for
/// the append buffer ([`crate::collect::Collector`], whose threshold moves
/// only when the buffer is compacted).
///
/// **Padding.** Slots at or beyond the list length are cleared from the mask
/// (`valid`) before anything is pushed, so a padded slot's score and its
/// (non-existent) id are never read.
fn scan_list_scalar<S: Sink>(lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, top: &mut S) {
    let mut pad = [f16::ZERO; BLOCK];
    let mut scores = [0f32; BLOCK];
    for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
        let start = b * BLOCK;
        let valid = (ids.len() - start).min(BLOCK);
        let alpha = block_alpha(scales, start, &mut pad);
        let mut keep = score_block_scalar(lut, block, alpha, s_m, top.threshold(), &mut scores) & low_bits(valid);
        while keep != 0 {
            let t = keep.trailing_zeros() as usize;
            keep &= keep - 1; // clear the lowest set bit
            top.push(scores[t], ids[start + t]);
        }
    }
}

/// Scan one list for several queries of a round, scalar: every block is
/// scored for each member in turn. [`Kernel::scan_list_round`] has the
/// contract.
fn scan_list_round_scalar<S: Sink>(
    luts: &[LutU8],
    tops: &mut [S],
    members: &[u16],
    s_m: &[f32],
    blocks: &[u8],
    scales: &[f16],
    ids: &[u32],
) {
    let mut pad = [f16::ZERO; BLOCK];
    let mut scores = [0f32; BLOCK];
    let block_bytes = luts[members[0] as usize].block_bytes();
    for (b, block) in blocks.chunks_exact(block_bytes).enumerate() {
        let start = b * BLOCK;
        let valid = (ids.len() - start).min(BLOCK);
        let alpha = block_alpha(scales, start, &mut pad);
        for (&member, &s_m) in members.iter().zip(s_m) {
            let (lut, top) = (&luts[member as usize], &mut tops[member as usize]);
            let mut keep = score_block_scalar(lut, block, alpha, s_m, top.threshold(), &mut scores) & low_bits(valid);
            while keep != 0 {
                let t = keep.trailing_zeros() as usize;
                keep &= keep - 1;
                top.push(scores[t], ids[start + t]);
            }
        }
    }
}

/// A mask with the lowest `n` of 32 bits set.
#[inline]
fn low_bits(n: usize) -> u32 {
    if n >= 32 { u32::MAX } else { (1u32 << n) - 1 }
}

// ---------------------------------------------------------------------------
// 4. Rung 4: NEON
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{BLOCK, LutU8, block_alpha};
    use crate::collect::Sink;
    use half::f16;
    use std::arch::aarch64::*;

    /// Keeps bit 0 of every nibble of a nibble mask: one bit per slot.
    const ONE_PER_NIBBLE: u64 = 0x1111_1111_1111_1111;

    /// Score one block. Writes the 32 scores and returns the survivors as two
    /// *nibble masks*: nibble `t` of `[0]` is `0xF` iff slot `t` survives,
    /// nibble `t` of `[1]` is slot `16 + t`.
    ///
    /// Needs `fp16` only for the f16 → f32 conversion of `α′`
    /// (`vcvt_f32_f16`); everything else is baseline NEON.
    #[target_feature(enable = "neon,fp16")]
    pub(super) fn score_block(
        lut: &LutU8,
        block: &[u8],
        alpha: &[f16; BLOCK],
        s_m: f32,
        threshold: f32,
        scores: &mut [f32; BLOCK],
    ) -> [u64; 2] {
        // ---- Integer stage: 32 u16 sums, in four registers of eight.
        //   acc[0] = slots 0..8, acc[1] = 8..16, acc[2] = 16..24, acc[3] = 24..32
        let low_nibble = vdupq_n_u8(0x0F);
        let mut acc = [vdupq_n_u16(0); 4];
        for (codes, table) in block.chunks_exact(16).zip(lut.tables.chunks_exact(16)) {
            // SAFETY: `chunks_exact(16)` only yields slices of exactly 16
            // bytes, and `vld1q_u8` reads exactly 16 bytes from its pointer
            // (any alignment).
            let (codes, table) = unsafe { (vld1q_u8(codes.as_ptr()), vld1q_u8(table.as_ptr())) };
            // Byte c of `codes` = nibble j of slot c (low half) and of slot
            // c + 16 (high half). Split them into two index vectors.
            let low = vandq_u8(codes, low_nibble);
            let high = vshrq_n_u8::<4>(codes);
            // TBL: out[c] = table[index[c]]. 16 lookups per instruction.
            let from_low = vqtbl1q_u8(table, low); // slots 0..16
            let from_high = vqtbl1q_u8(table, high); // slots 16..32
            // Widening adds: u16 += u8, eight lanes at a time.
            acc[0] = vaddw_u8(acc[0], vget_low_u8(from_low));
            acc[1] = vaddw_high_u8(acc[1], from_low);
            acc[2] = vaddw_u8(acc[2], vget_low_u8(from_high));
            acc[3] = vaddw_high_u8(acc[3], from_high);
        }

        // ---- Float stage: four slots at a time, eight groups.
        let (delta, c) = (vdupq_n_f32(lut.delta), vdupq_n_f32(lut.c));
        let (s_m, threshold) = (vdupq_n_f32(s_m), vdupq_n_f32(threshold));
        let mut keep = [vdupq_n_u32(0); 8];
        for (g, (alpha4, scores4)) in alpha.chunks_exact(4).zip(scores.chunks_exact_mut(4)).enumerate() {
            // u16 → u32 → f32. Exact: the sums are below 2^16 and f32 holds
            // every integer up to 2^24.
            let sums = acc[g / 2];
            let sums = if g % 2 == 0 { vmovl_u16(vget_low_u16(sums)) } else { vmovl_high_u16(sums) };
            let sums = vcvtq_f32_u32(sums);
            // SAFETY: `chunks_exact(4)` yields exactly 4 `f16`s; `half::f16`
            // is `repr(transparent)` over `u16`, so the pointer cast is a
            // read of 4 u16s (8 bytes), which is what `vld1_u16` reads.
            let alpha4 = unsafe { vld1_u16(alpha4.as_ptr().cast::<u16>()) };
            let alpha4 = vcvt_f32_f16(vreinterpret_f16_u16(alpha4)); // exact widening
            // vfmaq_f32(a, b, c) = a + b·c, fused.
            let sign_dot = vfmaq_f32(c, delta, sums);
            let score = vfmaq_f32(s_m, alpha4, sign_dot);
            // SAFETY: `chunks_exact_mut(4)` yields exactly 4 f32s (16 bytes),
            // which is what `vst1q_f32` writes.
            unsafe { vst1q_f32(scores4.as_mut_ptr(), score) };
            // All-ones in a lane where score >= threshold, else zero.
            keep[g] = vcgeq_f32(score, threshold);
        }

        // ---- Mask stage. NEON has no `movemask`. Each lane of `keep` is 32
        // identical bits, so most of them can be thrown away:
        //   UZP1 on u16 lanes keeps the low half of every u32 (32 → 16 bits),
        //   UZP1 on u8 lanes keeps the low byte of every u16  (16 → 8 bits),
        //   SHRN #4 on u16 lanes keeps the middle 8 bits of every byte pair,
        //   i.e. one nibble from each byte                    (8 → 4 bits).
        // 16 slots × 4 bits = one u64 per half block.
        let halves = |a: uint32x4_t, b: uint32x4_t| vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
        let bytes = |a: uint16x8_t, b: uint16x8_t| vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        let nibbles = |m: uint8x16_t| vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(m))));
        let first = bytes(halves(keep[0], keep[1]), halves(keep[2], keep[3])); // slots 0..16
        let second = bytes(halves(keep[4], keep[5]), halves(keep[6], keep[7])); // slots 16..32
        [nibbles(first), nibbles(second)]
    }

    /// Scan one list: see [`super::scan_list_scalar`], which this mirrors
    /// line for line. The only difference is the shape of the survivor mask.
    #[target_feature(enable = "neon,fp16")]
    pub(super) fn scan_list<S: Sink>(lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, top: &mut S) {
        let mut pad = [f16::ZERO; BLOCK];
        let mut scores = [0f32; BLOCK];
        for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
            let start = b * BLOCK;
            let valid = (ids.len() - start).min(BLOCK);
            let alpha = block_alpha(scales, start, &mut pad);
            let keep = score_block(lut, block, alpha, s_m, top.threshold(), &mut scores);
            for (half, nibbles) in keep.into_iter().enumerate() {
                // Slots of this half that exist: 16, or fewer in the last block.
                let valid = valid.saturating_sub(16 * half).min(16);
                let mut keep = nibbles & ONE_PER_NIBBLE & low_nibbles(valid);
                while keep != 0 {
                    let t = 16 * half + (keep.trailing_zeros() / 4) as usize;
                    keep &= keep - 1; // clear the lowest set bit
                    top.push(scores[t], ids[start + t]);
                }
            }
        }
    }

    // ---- T4: several queries of one round over the same block.

    /// The integer stage of [`score_block`] for `N` queries at once: the
    /// block's 16-byte nibble vector of each position is loaded and split
    /// into its low and high halves **once**, and then looked up in each
    /// query's table for that position. `acc[n]` is exactly the four
    /// accumulators `score_block` would hold for `luts[n]`: the same u8
    /// table entries added in the same u16 lanes (integer adds, so the order
    /// could not matter anyway).
    ///
    /// Every table must be for this block size (the caller checks).
    #[target_feature(enable = "neon,fp16")]
    #[inline]
    fn accumulate<const N: usize>(luts: [&LutU8; N], block: &[u8]) -> [[uint16x8_t; 4]; N] {
        let low_nibble = vdupq_n_u8(0x0F);
        let mut acc = [[vdupq_n_u16(0); 4]; N];
        for (j, codes) in block.chunks_exact(16).enumerate() {
            // SAFETY: `chunks_exact(16)` yields exactly 16 bytes.
            let codes = unsafe { vld1q_u8(codes.as_ptr()) };
            let low = vandq_u8(codes, low_nibble);
            let high = vshrq_n_u8::<4>(codes);
            for n in 0..N {
                let table: &[u8] = &luts[n].tables[16 * j..16 * j + 16];
                // SAFETY: the slice above is exactly 16 bytes (bounds-checked).
                let table = unsafe { vld1q_u8(table.as_ptr()) };
                let from_low = vqtbl1q_u8(table, low);
                let from_high = vqtbl1q_u8(table, high);
                acc[n][0] = vaddw_u8(acc[n][0], vget_low_u8(from_low));
                acc[n][1] = vaddw_high_u8(acc[n][1], from_low);
                acc[n][2] = vaddw_u8(acc[n][2], vget_low_u8(from_high));
                acc[n][3] = vaddw_high_u8(acc[n][3], from_high);
            }
        }
        acc
    }

    /// The float and mask stages of [`score_block`], from accumulators that
    /// [`accumulate`] filled: the same two fused multiply-adds per slot, the
    /// same compare, the same nibble masks. A copy of that code rather than a
    /// shared helper so that the single-query kernel stays exactly the
    /// function B3 measured; `round_kernels_are_bit_identical_to_single`
    /// holds the two together.
    #[target_feature(enable = "neon,fp16")]
    #[inline]
    fn finish_block(
        acc: [uint16x8_t; 4],
        lut: &LutU8,
        alpha: &[f16; BLOCK],
        s_m: f32,
        threshold: f32,
        scores: &mut [f32; BLOCK],
    ) -> [u64; 2] {
        let (delta, c) = (vdupq_n_f32(lut.delta), vdupq_n_f32(lut.c));
        let (s_m, threshold) = (vdupq_n_f32(s_m), vdupq_n_f32(threshold));
        let mut keep = [vdupq_n_u32(0); 8];
        for (g, (alpha4, scores4)) in alpha.chunks_exact(4).zip(scores.chunks_exact_mut(4)).enumerate() {
            let sums = acc[g / 2];
            let sums = if g % 2 == 0 { vmovl_u16(vget_low_u16(sums)) } else { vmovl_high_u16(sums) };
            let sums = vcvtq_f32_u32(sums);
            // SAFETY: as in `score_block`: exactly 4 `f16`s = 4 u16s.
            let alpha4 = unsafe { vld1_u16(alpha4.as_ptr().cast::<u16>()) };
            let alpha4 = vcvt_f32_f16(vreinterpret_f16_u16(alpha4));
            let sign_dot = vfmaq_f32(c, delta, sums);
            let score = vfmaq_f32(s_m, alpha4, sign_dot);
            // SAFETY: as in `score_block`: exactly 4 f32s.
            unsafe { vst1q_f32(scores4.as_mut_ptr(), score) };
            keep[g] = vcgeq_f32(score, threshold);
        }
        let halves = |a: uint32x4_t, b: uint32x4_t| vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
        let bytes = |a: uint16x8_t, b: uint16x8_t| vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        let nibbles = |m: uint8x16_t| vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(m))));
        let first = bytes(halves(keep[0], keep[1]), halves(keep[2], keep[3]));
        let second = bytes(halves(keep[4], keep[5]), halves(keep[6], keep[7]));
        [nibbles(first), nibbles(second)]
    }

    /// [`score_block`] for `N` queries: one pass over the block's nibble
    /// vectors, then each query's float stage. `scores[n]` and the returned
    /// masks are what `score_block` gives for query `n` alone.
    #[target_feature(enable = "neon,fp16")]
    #[inline]
    pub(super) fn score_block_multi<const N: usize>(
        luts: [&LutU8; N],
        block: &[u8],
        alpha: &[f16; BLOCK],
        s_m: [f32; N],
        threshold: [f32; N],
        scores: &mut [[f32; BLOCK]; N],
    ) -> [[u64; 2]; N] {
        let acc = accumulate(luts, block);
        let mut keep = [[0u64; 2]; N];
        for n in 0..N {
            keep[n] = finish_block(acc[n], luts[n], alpha, s_m[n], threshold[n], &mut scores[n]);
        }
        keep
    }

    /// Push the surviving slots of one block (the tail of [`scan_list`]'s
    /// loop body).
    #[inline(always)]
    fn push_survivors<S: Sink>(keep: [u64; 2], valid: usize, scores: &[f32; BLOCK], ids: &[u32], start: usize, top: &mut S) {
        for (half, nibbles) in keep.into_iter().enumerate() {
            let valid = valid.saturating_sub(16 * half).min(16);
            let mut keep = nibbles & ONE_PER_NIBBLE & low_nibbles(valid);
            while keep != 0 {
                let t = 16 * half + (keep.trailing_zeros() / 4) as usize;
                keep &= keep - 1;
                top.push(scores[t], ids[start + t]);
            }
        }
    }

    /// `N` members of a round, starting at `members[j]`, over one block.
    #[target_feature(enable = "neon,fp16")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn round_group<const N: usize, S: Sink>(
        luts: &[LutU8],
        tops: &mut [S],
        members: &[u16],
        s_m: &[f32],
        block: &[u8],
        alpha: &[f16; BLOCK],
        valid: usize,
        ids: &[u32],
        start: usize,
        scores: &mut [[f32; BLOCK]; 4],
    ) {
        let q: [usize; N] = std::array::from_fn(|n| members[n] as usize);
        let scores: &mut [[f32; BLOCK]; N] = (&mut scores[..N]).try_into().expect("N <= 4");
        let keep = score_block_multi(
            std::array::from_fn(|n| &luts[q[n]]),
            block,
            alpha,
            std::array::from_fn(|n| s_m[n]),
            std::array::from_fn(|n| tops[q[n]].threshold()),
            scores,
        );
        for n in 0..N {
            push_survivors(keep[n], valid, &scores[n], ids, start, &mut tops[q[n]]);
        }
    }

    /// Scan one list for several queries of a round
    /// ([`super::Kernel::scan_list_round`] has the contract). Block-outer:
    /// each block is scored for every member before the next block is
    /// touched. With `interleave`, members go four at a time, and the three
    /// or two left over together, through [`score_block_multi`], which also shares the load and the
    /// nibble split of every position; without it, each member runs the
    /// unchanged [`score_block`] on the block while it is in L1.
    #[target_feature(enable = "neon,fp16")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_list_round<S: Sink>(
        luts: &[LutU8],
        tops: &mut [S],
        members: &[u16],
        s_m: &[f32],
        blocks: &[u8],
        scales: &[f16],
        ids: &[u32],
        interleave: bool,
    ) {
        let mut pad = [f16::ZERO; BLOCK];
        let mut scores = [[0f32; BLOCK]; 4];
        let block_bytes = luts[members[0] as usize].block_bytes();
        let m = members.len();
        for (b, block) in blocks.chunks_exact(block_bytes).enumerate() {
            let start = b * BLOCK;
            let valid = (ids.len() - start).min(BLOCK);
            let alpha = block_alpha(scales, start, &mut pad);
            let mut j = 0;
            if interleave {
                while j + 4 <= m {
                    round_group::<4, S>(luts, tops, &members[j..], &s_m[j..], block, alpha, valid, ids, start, &mut scores);
                    j += 4;
                }
                // What is left after the fours, in one pass: three, two, or
                // (below) one. Three accumulate into 12 registers of 32.
                match m - j {
                    3 => {
                        round_group::<3, S>(luts, tops, &members[j..], &s_m[j..], block, alpha, valid, ids, start, &mut scores);
                        j += 3;
                    }
                    2 => {
                        round_group::<2, S>(luts, tops, &members[j..], &s_m[j..], block, alpha, valid, ids, start, &mut scores);
                        j += 2;
                    }
                    _ => {}
                }
            }
            while j < m {
                let q = members[j] as usize;
                let keep = score_block(&luts[q], block, alpha, s_m[j], tops[q].threshold(), &mut scores[0]);
                push_survivors(keep, valid, &scores[0], ids, start, &mut tops[q]);
                j += 1;
            }
        }
    }

    /// A mask with the lowest `n` of 16 nibbles set.
    #[inline]
    fn low_nibbles(n: usize) -> u64 {
        if n >= 16 { u64::MAX } else { (1u64 << (4 * n)) - 1 }
    }

    /// The nibble masks of [`score_block`] as one bit per slot, the form the
    /// other kernels return. For tests and diagnostics; the scan iterates
    /// the nibble masks directly.
    pub(super) fn to_bits(keep: [u64; 2]) -> u32 {
        let mut bits = 0u32;
        for t in 0..BLOCK {
            bits |= (((keep[t / 16] >> (4 * (t % 16))) & 1) as u32) << t;
        }
        bits
    }
}

// ---------------------------------------------------------------------------
// 5. Rung 5: AVX2
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{BLOCK, LutU8, block_alpha, low_bits};
    use crate::collect::Sink;
    use half::f16;
    use std::arch::x86_64::*;

    /// Score one block. Writes the 32 scores and returns the survivor mask,
    /// one bit per slot. The same arithmetic as the NEON kernel; what differs
    /// is how the registers are filled.
    ///
    /// `PSHUFB` on a 256-bit register is two independent 128-bit lookups (it
    /// never crosses the middle). So one register is loaded with **two**
    /// nibble positions: `j` in its lower half and `j + 1` in its upper half,
    /// codes and tables alike (both are 16 bytes per position, back to back,
    /// so one 32-byte load fetches the pair).
    ///
    /// Needs `fma` for the fused multiply-adds (bit-identity with the scalar
    /// `mul_add`) and `f16c` for the f16 → f32 conversion of `α′`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn score_block(
        lut: &LutU8,
        block: &[u8],
        alpha: &[f16; BLOCK],
        s_m: f32,
        threshold: f32,
        scores: &mut [f32; BLOCK],
    ) -> u32 {
        // ---- Integer stage. Each accumulator is 16 u16 lanes; its two
        // halves are two *partial sums for the same eight slots* (even
        // positions in the lower half, odd positions in the upper):
        //   acc[0] = slots 0..8, acc[1] = 8..16, acc[2] = 16..24, acc[3] = 24..32
        let low_nibble = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();
        let mut acc = [zero; 4];
        // The number of positions is even (dim is a multiple of 8), so
        // chunks of 32 bytes cover every position.
        for (codes, tables) in block.chunks_exact(32).zip(lut.tables.chunks_exact(32)) {
            // SAFETY: `chunks_exact(32)` only yields slices of exactly 32
            // bytes, and `_mm256_loadu_si256` reads exactly 32 bytes from
            // its pointer (any alignment).
            let (codes, tables) =
                unsafe { (_mm256_loadu_si256(codes.as_ptr().cast()), _mm256_loadu_si256(tables.as_ptr().cast())) };
            // AVX2 has no per-byte shift: shift 16-bit lanes and mask off
            // the bits that crossed over from the neighbouring byte.
            let low = _mm256_and_si256(codes, low_nibble);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(codes), low_nibble);
            let from_low = _mm256_shuffle_epi8(tables, low); // slots 0..16, positions j | j+1
            let from_high = _mm256_shuffle_epi8(tables, high); // slots 16..32
            // u8 → u16 by interleaving with zero bytes (little-endian: value
            // byte first, zero byte second). Per 128-bit half, `unpacklo`
            // takes bytes 0..8 and `unpackhi` bytes 8..16.
            acc[0] = _mm256_add_epi16(acc[0], _mm256_unpacklo_epi8(from_low, zero));
            acc[1] = _mm256_add_epi16(acc[1], _mm256_unpackhi_epi8(from_low, zero));
            acc[2] = _mm256_add_epi16(acc[2], _mm256_unpacklo_epi8(from_high, zero));
            acc[3] = _mm256_add_epi16(acc[3], _mm256_unpackhi_epi8(from_high, zero));
        }

        // ---- Float stage: eight slots at a time, four groups.
        let (delta, c) = (_mm256_set1_ps(lut.delta), _mm256_set1_ps(lut.c));
        let (s_m, threshold) = (_mm256_set1_ps(s_m), _mm256_set1_ps(threshold));
        let mut keep = 0u32;
        for (g, (alpha8, scores8)) in alpha.chunks_exact(8).zip(scores.chunks_exact_mut(8)).enumerate() {
            // Fold the two partial sums: even positions + odd positions.
            let sums = _mm_add_epi16(_mm256_castsi256_si128(acc[g]), _mm256_extracti128_si256::<1>(acc[g]));
            // u16 → i32 → f32. Exact: the sums are below 2^16.
            let sums = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(sums));
            // SAFETY: `chunks_exact(8)` yields exactly 8 `f16`s; `half::f16`
            // is `repr(transparent)` over `u16`, so this is a read of 16
            // bytes, which is what `_mm_loadu_si128` reads (any alignment).
            let alpha8 = unsafe { _mm_loadu_si128(alpha8.as_ptr().cast()) };
            let alpha8 = _mm256_cvtph_ps(alpha8); // exact widening
            // _mm256_fmadd_ps(a, b, c) = a·b + c, fused.
            let sign_dot = _mm256_fmadd_ps(delta, sums, c);
            let score = _mm256_fmadd_ps(alpha8, sign_dot, s_m);
            // SAFETY: `chunks_exact_mut(8)` yields exactly 8 f32s (32
            // bytes), which is what `_mm256_storeu_ps` writes.
            unsafe { _mm256_storeu_ps(scores8.as_mut_ptr(), score) };
            // Ordered, non-signalling >=: false if either side is NaN, like
            // the scalar `>=`. `movemask` takes the top bit of each lane.
            let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(score, threshold);
            keep |= (_mm256_movemask_ps(ge) as u32) << (8 * g);
        }
        keep
    }

    /// Scan one list: [`super::scan_list_scalar`] with the AVX2 block scorer.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn scan_list<S: Sink>(lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, top: &mut S) {
        let mut pad = [f16::ZERO; BLOCK];
        let mut scores = [0f32; BLOCK];
        for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
            let start = b * BLOCK;
            let valid = (ids.len() - start).min(BLOCK);
            let alpha = block_alpha(scales, start, &mut pad);
            let mut keep = score_block(lut, block, alpha, s_m, top.threshold(), &mut scores) & low_bits(valid);
            while keep != 0 {
                let t = keep.trailing_zeros() as usize;
                keep &= keep - 1; // clear the lowest set bit
                top.push(scores[t], ids[start + t]);
            }
        }
    }

    /// Scan one list for several queries of a round
    /// ([`super::Kernel::scan_list_round`] has the contract): every block is
    /// scored for each member in turn, with the unchanged [`score_block`],
    /// while it is in L1. (No interleaved variant yet: P2's business.)
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn scan_list_round<S: Sink>(
        luts: &[LutU8],
        tops: &mut [S],
        members: &[u16],
        s_m: &[f32],
        blocks: &[u8],
        scales: &[f16],
        ids: &[u32],
    ) {
        let mut pad = [f16::ZERO; BLOCK];
        let mut scores = [0f32; BLOCK];
        let block_bytes = luts[members[0] as usize].block_bytes();
        for (b, block) in blocks.chunks_exact(block_bytes).enumerate() {
            let start = b * BLOCK;
            let valid = (ids.len() - start).min(BLOCK);
            let alpha = block_alpha(scales, start, &mut pad);
            for (&member, &s_m) in members.iter().zip(s_m) {
                let (lut, top) = (&luts[member as usize], &mut tops[member as usize]);
                let mut keep = score_block(lut, block, alpha, s_m, top.threshold(), &mut scores) & low_bits(valid);
                while keep != 0 {
                    let t = keep.trailing_zeros() as usize;
                    keep &= keep - 1;
                    top.push(scores[t], ids[start + t]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Dispatch
// ---------------------------------------------------------------------------

/// Which implementation scores the blocks. Chosen once ([`Kernel::detect`])
/// and stored; a scan then costs one `match` per list, not per block.
///
/// The field is private on purpose: the only ways to get a SIMD `Kernel` are
/// [`Kernel::detect`] and [`Kernel::available`], and both check the CPU
/// first. So holding a `Kernel` value is proof that its instructions exist,
/// which is what makes the `unsafe` calls below sound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernel(Imp);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Imp {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Kernel {
    /// The portable scalar u8 kernel (rung 3).
    pub const SCALAR: Kernel = Kernel(Imp::Scalar);

    /// Every kernel this CPU can run, scalar first, fastest last.
    pub fn available() -> Vec<Kernel> {
        let mut kernels = vec![Kernel::SCALAR];
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") && std::arch::is_aarch64_feature_detected!("fp16") {
            kernels.push(Kernel(Imp::Neon));
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            kernels.push(Kernel(Imp::Avx2));
        }
        kernels
    }

    /// The fastest kernel this CPU can run.
    pub fn detect() -> Kernel {
        *Kernel::available().last().expect("the scalar kernel is always available")
    }

    pub fn name(self) -> &'static str {
        match self.0 {
            Imp::Scalar => "scalar-u8",
            #[cfg(target_arch = "aarch64")]
            Imp::Neon => "neon",
            #[cfg(target_arch = "x86_64")]
            Imp::Avx2 => "avx2",
        }
    }

    /// Score one block (`lut.block_bytes()` bytes, 32 slots): write the 32
    /// scores `fma(α′, fma(Δ, acc, C), s_m)` and return the survivor mask,
    /// bit `t` set iff `scores[t] >= threshold`. Padding is the caller's
    /// business here: a slot with zero bits and zero scale scores `s_m`.
    ///
    /// The building block of [`Kernel::scan_list`], public for tests and the
    /// microbenchmark.
    pub fn score_block(
        self,
        lut: &LutU8,
        block: &[u8],
        alpha: &[f16; BLOCK],
        s_m: f32,
        threshold: f32,
        scores: &mut [f32; BLOCK],
    ) -> u32 {
        assert_eq!(block.len(), lut.block_bytes(), "block has the wrong size for these tables");
        match self.0 {
            Imp::Scalar => score_block_scalar(lut, block, alpha, s_m, threshold, scores),
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Imp::Neon` is only constructed in `available`, after
            // `neon` and `fp16` were detected on this CPU.
            Imp::Neon => neon::to_bits(unsafe { neon::score_block(lut, block, alpha, s_m, threshold, scores) }),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Imp::Avx2` is only constructed in `available`, after
            // `avx2`, `fma` and `f16c` were detected on this CPU.
            Imp::Avx2 => unsafe { avx2::score_block(lut, block, alpha, s_m, threshold, scores) },
        }
    }

    /// Scan one list: estimate every code and push the ones that can still
    /// enter `top`.
    ///
    /// - `blocks`: the list's `blocks_for(n)` transposed blocks;
    /// - `scales`, `ids`: its `n` scales and ids, in the same order as the
    ///   slots (slot `t` of block `b` is list position `32b + t`);
    /// - `s_m`: the exact term `⟨q, reference⟩`, the same for the whole list.
    ///
    /// The result in `top` is the same as pushing every one of the `n`
    /// scores, and it is the same for every kernel, bit for bit.
    ///
    /// Panics if `s_m` is not finite. The scales must be finite too (the
    /// encoder's guarantee; checked here in debug builds only).
    pub fn scan_list<S: Sink>(self, lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, top: &mut S) {
        check_list(lut, blocks, scales, ids, s_m);
        match self.0 {
            Imp::Scalar => scan_list_scalar(lut, blocks, scales, ids, s_m, top),
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Imp::Neon` is only constructed in `available`, after
            // `neon` and `fp16` were detected on this CPU.
            Imp::Neon => unsafe { neon::scan_list(lut, blocks, scales, ids, s_m, top) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Imp::Avx2` is only constructed in `available`, after
            // `avx2`, `fma` and `f16c` were detected on this CPU.
            Imp::Avx2 => unsafe { avx2::scan_list(lut, blocks, scales, ids, s_m, top) },
        }
    }

    /// T4: scan one list **once for several queries** of a round.
    ///
    /// `members[j]` is the index of a query that probes this list: its
    /// tables are `luts[members[j]]`, its sink `tops[members[j]]`, and its
    /// exact term for this list `s_m[j]` (parallel to `members`). Members
    /// must be distinct. `blocks`, `scales` and `ids` are the list, as for
    /// [`Kernel::scan_list`].
    ///
    /// **What every member's sink receives is exactly what
    /// [`Kernel::scan_list`] would give it for this list**: the same scores
    /// (bit for bit: the same integer sums and the same two FMAs), offered
    /// in the same slot order, filtered by that sink's own threshold read
    /// once per block. The members share only the *loads* of the list; no
    /// member's result depends on another's.
    ///
    /// `order` is the loop nest ([`RoundLoop`]). One member is always the
    /// plain [`Kernel::scan_list`].
    #[allow(clippy::too_many_arguments)]
    pub fn scan_list_round<S: Sink>(
        self,
        order: RoundLoop,
        luts: &[LutU8],
        tops: &mut [S],
        members: &[u16],
        s_m: &[f32],
        blocks: &[u8],
        scales: &[f16],
        ids: &[u32],
    ) {
        assert_eq!(members.len(), s_m.len(), "one exact term per member");
        if members.len() == 1 || order == RoundLoop::ListOuter {
            for (&member, &s_m) in members.iter().zip(s_m) {
                self.scan_list(&luts[member as usize], blocks, scales, ids, s_m, &mut tops[member as usize]);
            }
            return;
        }
        for (&member, &s_m) in members.iter().zip(s_m) {
            assert!((member as usize) < tops.len(), "member {member} has no sink");
            check_list(&luts[member as usize], blocks, scales, ids, s_m);
        }
        match self.0 {
            Imp::Scalar => scan_list_round_scalar(luts, tops, members, s_m, blocks, scales, ids),
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Imp::Neon` is only constructed in `available`, after
            // `neon` and `fp16` were detected on this CPU.
            Imp::Neon => unsafe {
                neon::scan_list_round(luts, tops, members, s_m, blocks, scales, ids, order == RoundLoop::Interleaved)
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Imp::Avx2` is only constructed in `available`, after
            // `avx2`, `fma` and `f16c` were detected on this CPU.
            Imp::Avx2 => unsafe { avx2::scan_list_round(luts, tops, members, s_m, blocks, scales, ids) },
        }
    }
}

/// The loop nest of [`Kernel::scan_list_round`] (T4). All three give every
/// query the same candidates; they differ in where the list's bytes are when
/// the second and later members read them. Measured in docs/engine/batch.md
/// §3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoundLoop {
    /// Each member scans the whole list, one after the other: the list
    /// (about 130 KB at 4,000 codes) is read from L2 by the second and later
    /// members. The single-query kernel, unchanged.
    ListOuter,
    /// Each 32-code block (1 KB) is scored for every member before the next
    /// block is touched: the block is read from L1 by the second and later
    /// members. The single-query block kernel, unchanged.
    BlockOuter,
    /// Block-outer, with members taken four at a time (and the last three
    /// or two together: a list with 3, 7, 11 … members has no member left to
    /// run alone) through one
    /// pass over the block's nibble vectors: each 16-byte vector is loaded
    /// and split into nibbles once and looked up in four tables while it is
    /// in a register. NEON only so far; the other kernels run
    /// [`RoundLoop::BlockOuter`].
    #[default]
    Interleaved,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ivf::SplitMix64;
    use crate::topk::{Hit, TopK};
    use proptest::prelude::*;

    const DIM: usize = 256;
    const CODE: usize = DIM / 8;

    fn random_query(dim: usize, rng: &mut SplitMix64) -> Vec<f32> {
        (0..dim).map(|_| rng.next_f32_signed()).collect()
    }

    fn random_codes(n: usize, code_bytes: usize, rng: &mut SplitMix64) -> Vec<u8> {
        (0..n * code_bytes).map(|_| rng.next_u64() as u8).collect()
    }

    /// Scales like real ones (around 0.05), as f16.
    fn random_scales(n: usize, rng: &mut SplitMix64) -> Vec<f16> {
        (0..n).map(|_| f16::from_f32(0.05 + 0.03 * rng.next_f32_signed())).collect()
    }

    /// Scales that stress the float stage: zero, negative zero, the smallest
    /// subnormal, the largest finite f16, negatives, and ordinary values.
    fn extreme_scales(n: usize, rng: &mut SplitMix64) -> Vec<f16> {
        let specials = [
            f16::ZERO,
            f16::NEG_ZERO,
            f16::MIN_POSITIVE_SUBNORMAL,
            f16::MIN_POSITIVE,
            f16::MAX,
            f16::MIN,
            f16::EPSILON,
            f16::from_f32(-0.05),
            f16::from_f32(1.0),
        ];
        (0..n)
            .map(|i| if i % 3 == 0 { specials[(rng.next_u64() % 9) as usize] } else { f16::from_bits(rng.next_u64() as u16 & 0x7BFF) })
            .collect()
    }

    fn ids_for(n: usize) -> Vec<u32> {
        // Not 0..n: a wrong index would otherwise still look like a valid id.
        (0..n as u32).map(|i| 1000 + 7 * i).collect()
    }

    fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
    }

    /// The reference for a whole list: score every *real* slot with the
    /// scalar kernel and no threshold, and push every one of them.
    fn push_everything(lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, k: usize) -> Vec<Hit> {
        let mut top = TopK::new(k);
        let mut scores = [0f32; BLOCK];
        for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
            let mut alpha = [f16::ZERO; BLOCK];
            let valid = (ids.len() - b * BLOCK).min(BLOCK);
            alpha[..valid].copy_from_slice(&scales[b * BLOCK..b * BLOCK + valid]);
            score_block_scalar(lut, block, &alpha, s_m, f32::NEG_INFINITY, &mut scores);
            for t in 0..valid {
                top.push(scores[t], ids[b * BLOCK + t]);
            }
        }
        top.into_sorted()
    }

    fn scan(kernel: Kernel, lut: &LutU8, blocks: &[u8], scales: &[f16], ids: &[u32], s_m: f32, k: usize) -> Vec<Hit> {
        let mut top = TopK::new(k);
        kernel.scan_list(lut, blocks, scales, ids, s_m, &mut top);
        top.into_sorted()
    }

    // --- layout --------------------------------------------------------------

    #[test]
    fn block_sizes() {
        assert_eq!((positions(256), block_bytes(256)), (64, 1024));
        assert_eq!(block_bytes(256), BLOCK * quant::code_bytes(256));
        assert_eq!([blocks_for(0), blocks_for(1), blocks_for(32), blocks_for(33)], [0, 1, 1, 2]);
    }

    #[test]
    fn dimension_i_of_slot_t_lives_where_the_docs_say() {
        // One positive dimension at a time, binarised with the real packer,
        // must set exactly one bit of the block: byte 16·(i/4) + t%16, bit
        // i%4 + 4·(t/16).
        for i in [0usize, 1, 3, 4, 7, 8, 13, 127, 252, 255] {
            for t in [0usize, 1, 15, 16, 17, 31] {
                let mut v = [-1.0f32; DIM];
                v[i] = 1.0;
                let mut code = [0u8; CODE];
                quant::binarize(&v, &mut code);
                let mut block = vec![0u8; block_bytes(DIM)];
                write_code(&mut block, t, &code);
                let mut want = vec![0u8; block_bytes(DIM)];
                want[16 * (i / 4) + t % 16] = 1 << (i % 4 + 4 * (t / 16));
                assert_eq!(block, want, "dimension {i}, slot {t}");
            }
        }
    }

    #[test]
    fn two_codes_share_a_byte() {
        // 8 dimensions = 2 nibble positions = a 32-byte block. Slot 3 gets
        // code 0xA5 (nibble 0 = 5, nibble 1 = A), slot 19 gets 0x3C.
        let mut block = [0u8; 32];
        write_code(&mut block, 3, &[0xA5]);
        write_code(&mut block, 19, &[0x3C]);
        // Position 0, byte 3: slot 3's nibble 5 (low), slot 19's nibble C (high).
        assert_eq!(block[3], 0xC5);
        // Position 1, byte 16 + 3: slot 3's nibble A (low), slot 19's nibble 3 (high).
        assert_eq!(block[16 + 3], 0x3A);
        assert_eq!(block.iter().filter(|&&b| b != 0).count(), 2);
    }

    proptest! {
        /// write → read gives the code back, for every slot, and packing a
        /// whole list is the same as writing its codes one by one.
        #[test]
        fn transpose_round_trips(codes in proptest::collection::vec(any::<u8>(), 0..70 * 8)) {
            let code_bytes = 8;
            let codes = &codes[..codes.len() / code_bytes * code_bytes];
            let n = codes.len() / code_bytes;
            let blocks = pack_blocks(codes, code_bytes);
            prop_assert_eq!(blocks.len(), blocks_for(n) * BLOCK * code_bytes);
            let mut back = vec![0u8; code_bytes];
            for t in 0..blocks_for(n) * BLOCK {
                read_code(&blocks[(t / BLOCK) * BLOCK * code_bytes..][..BLOCK * code_bytes], t % BLOCK, &mut back);
                if t < n {
                    prop_assert_eq!(&back[..], &codes[t * code_bytes..(t + 1) * code_bytes]);
                } else {
                    // Padding slots are all-zero codes.
                    prop_assert!(back.iter().all(|&b| b == 0));
                }
            }
        }
    }

    // --- rung 1 ⇔ rung 2: f32 tables -----------------------------------------

    #[test]
    fn f32_table_entries_are_the_definition() {
        let q = [0.5f32, -0.25, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let lut = LutF32::new(&q);
        // n = 0b0000: every sign is −1.  n = 0b1111: every sign is +1.
        assert_eq!(lut.tables[0][0b0000], -0.5 + 0.25 - 2.0 - 1.0);
        assert_eq!(lut.tables[0][0b1111], 0.5 - 0.25 + 2.0 + 1.0);
        // n = 0b0101: dimensions 0 and 2 positive.
        assert_eq!(lut.tables[0][0b0101], 0.5 + 0.25 + 2.0 - 1.0);
        assert_eq!(lut.tables[1], [0.0; 16]);
    }

    proptest! {
        /// Rung 2 equals rung 1 up to float rounding, per code and per block.
        #[test]
        fn f32_tables_equal_the_estimator(
            q in proptest::collection::vec(-1f32..=1.0, DIM),
            codes in proptest::collection::vec(any::<u8>(), 33 * CODE),
        ) {
            let lut = LutF32::new(&q);
            let blocks = pack_blocks(&codes, CODE);
            let mut out = [0f32; BLOCK];
            for (t, code) in codes.chunks_exact(CODE).enumerate() {
                let want = quant::asym_score_scalar(&q, code);
                // 256 terms of magnitude <= 1: rounding error is ~1e-5.
                prop_assert!((lut.score(code) - want).abs() < 1e-4, "code {t}: {} vs {want}", lut.score(code));
                if t % BLOCK == 0 {
                    lut.score_block(&blocks[(t / BLOCK) * block_bytes(DIM)..][..block_bytes(DIM)], &mut out);
                }
                prop_assert!((out[t % BLOCK] - want).abs() < 1e-4, "slot {t}: {} vs {want}", out[t % BLOCK]);
            }
        }
    }

    // --- rung 2 ⇔ rung 3: u8 tables ------------------------------------------

    #[test]
    fn u8_tables_follow_the_formulas() {
        let mut rng = SplitMix64::new(1);
        let q = random_query(DIM, &mut rng);
        let (f, u) = (LutF32::new(&q), LutU8::new(&q));
        assert_eq!((u.positions(), u.block_bytes(), u.tables.len()), (64, 1024, 1024));

        // Δ = widest table range / 255, and min T_j = −Σ|q| over its 4 dims.
        let range = |j: usize| 2.0 * q[4 * j..4 * j + 4].iter().map(|x| x.abs()).sum::<f32>();
        let widest = (0..64).map(range).fold(0f32, f32::max);
        assert!((u.delta() - widest / 255.0).abs() < 1e-6 * widest);
        assert_eq!((u.tables().len(), f.tables().len()), (1024, 64));
        let c: f32 = -q.iter().map(|x| x.abs()).sum::<f32>();
        assert!((u.c - c).abs() < 1e-3, "C = {} vs −‖q‖₁ = {c}", u.c);

        // Every table starts at 0; the widest one reaches 255; every entry
        // decodes to within Δ/2 of the f32 entry.
        let mut reaches_255 = false;
        for (j, (table, bytes)) in f.tables.iter().zip(u.tables.chunks_exact(16)).enumerate() {
            let lo = table.iter().copied().fold(f32::INFINITY, f32::min);
            assert_eq!(*bytes.iter().min().unwrap(), 0, "table {j}");
            reaches_255 |= bytes.contains(&255);
            for (&x, &b) in table.iter().zip(bytes) {
                assert!((u.delta * b as f32 + lo - x).abs() <= u.delta * 0.5 * (1.0 + 1e-3), "table {j}");
            }
        }
        assert!(reaches_255);
    }

    #[test]
    fn zero_query_scores_the_reference_term() {
        let lut = LutU8::new(&[0.0; DIM]);
        assert_eq!((lut.delta, lut.c), (0.0, 0.0));
        assert!(lut.tables.iter().all(|&b| b == 0));
        let block = vec![0xFFu8; block_bytes(DIM)];
        for kernel in Kernel::available() {
            let mut scores = [f32::NAN; BLOCK];
            kernel.score_block(&lut, &block, &[f16::from_f32(0.1); BLOCK], 0.25, 0.0, &mut scores);
            assert_eq!(scores, [0.25; BLOCK], "{}", kernel.name());
        }
    }

    /// The error of the u8 score against the f32-table score, in final-score
    /// units, as a multiple of `α′·Δ`. Returns one value per code.
    fn u8_errors_in_steps(q: &[f32], codes: &[u8], scales: &[f16]) -> Vec<f64> {
        let (f, u) = (LutF32::new(q), LutU8::new(q));
        let n = scales.len();
        let blocks = pack_blocks(codes, CODE);
        // k = n and no threshold: every score comes back.
        let hits = scan(Kernel::SCALAR, &u, &blocks, scales, &(0..n as u32).collect::<Vec<_>>(), 0.3, n.max(1));
        hits.iter()
            .map(|h| {
                let alpha = scales[h.id as usize].to_f32();
                let want = quant::estimate(0.3, alpha, f.score(&codes[h.id as usize * CODE..][..CODE]));
                (h.score - want) as f64 / (alpha * u.delta) as f64
            })
            .collect()
    }

    proptest! {
        /// The hard bound: no code is off by more than α′·32Δ (D = 256).
        #[test]
        fn u8_error_is_within_the_hard_bound(
            q in proptest::collection::vec(-1f32..=1.0, DIM),
            codes in proptest::collection::vec(any::<u8>(), 40 * CODE),
            seed in any::<u64>(),
        ) {
            prop_assume!(q.iter().any(|&x| x.abs() > 1e-3));
            let scales = random_scales(40, &mut SplitMix64::new(seed));
            for (t, e) in u8_errors_in_steps(&q, &codes, &scales).into_iter().enumerate() {
                // 0.5 on top of 32 for the f32 rounding of both paths.
                prop_assert!(e.abs() <= 32.5, "code {t}: error {e} steps");
            }
        }
    }

    #[test]
    fn u8_error_rms_matches_the_uniform_rounding_model() {
        // 64 independent rounding errors, each uniform in ±Δ/2: RMS =
        // Δ·√(64/12) ≈ 2.31Δ. PLAN §2.4 asks for RMS ≤ 3Δα′.
        let mut rng = SplitMix64::new(2);
        let (mut sum_sq, mut count, mut worst) = (0f64, 0usize, 0f64);
        for _ in 0..20 {
            let q = random_query(DIM, &mut rng);
            let codes = random_codes(2000, CODE, &mut rng);
            let scales = random_scales(2000, &mut rng);
            for e in u8_errors_in_steps(&q, &codes, &scales) {
                sum_sq += e * e;
                count += 1;
                worst = worst.max(e.abs());
            }
        }
        let rms = (sum_sq / count as f64).sqrt();
        assert!(rms <= 3.0, "RMS error {rms} steps");
        // And it is the model's value, not just below the limit.
        assert!((rms - (64f64 / 12.0).sqrt()).abs() < 0.3, "RMS error {rms} steps, model says 2.31");
        assert!(worst <= 32.5, "worst error {worst} steps");
    }

    // --- rung 3 ⇔ rungs 4, 5: SIMD is bit-identical --------------------------

    #[test]
    fn the_scalar_kernel_is_always_available_and_detect_picks_the_last() {
        let kernels = Kernel::available();
        assert_eq!(kernels[0], Kernel::SCALAR);
        assert_eq!(Kernel::detect(), *kernels.last().unwrap());
        let names: Vec<&str> = kernels.iter().map(|k| k.name()).collect();
        println!("kernels available on this CPU: {names:?}");
        #[cfg(target_arch = "aarch64")]
        assert!(names.contains(&"neon") || !std::arch::is_aarch64_feature_detected!("fp16"));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            names.contains(&"avx2"),
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
        );
    }

    /// Every available kernel against the scalar one on one list: per-block
    /// scores and survivor masks at several thresholds, then whole scans at
    /// several k. Everything is compared as bits.
    fn assert_kernels_agree(lut: &LutU8, codes: &[u8], scales: &[f16], s_m: f32, what: &str) {
        let n = scales.len();
        let code_bytes = lut.block_bytes() / BLOCK;
        let blocks = pack_blocks(codes, code_bytes);
        let ids = ids_for(n);

        for kernel in Kernel::available() {
            let who = kernel.name();
            for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
                let mut pad = [f16::ZERO; BLOCK];
                let alpha = block_alpha(scales, b * BLOCK, &mut pad);
                let mut want = [0f32; BLOCK];
                score_block_scalar(lut, block, alpha, s_m, f32::NEG_INFINITY, &mut want);
                // Thresholds: none, impossible, and each of a few actual
                // scores (so that `>=` is tested at equality).
                let mut thresholds = vec![f32::NEG_INFINITY, f32::INFINITY, f32::NAN, s_m];
                thresholds.extend([want[0], want[13], want[31]]);
                for thr in thresholds {
                    let want_keep = score_block_scalar(lut, block, alpha, s_m, thr, &mut want);
                    let mut got = [0f32; BLOCK];
                    let got_keep = kernel.score_block(lut, block, alpha, s_m, thr, &mut got);
                    assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{what}: {who} scores, block {b}");
                    assert_eq!(got_keep, want_keep, "{what}: {who} survivors, block {b}, threshold {thr}");
                    // The mask is the definition: bit t ⇔ score_t >= threshold.
                    for t in 0..BLOCK {
                        assert_eq!((got_keep >> t) & 1 == 1, want[t] >= thr, "{what}: {who} bit {t}");
                    }
                }
            }
            for k in [1, 7, 50, n + 5] {
                let want = push_everything(lut, &blocks, scales, &ids, s_m, k);
                let got = scan(kernel, lut, &blocks, scales, &ids, s_m, k);
                assert_eq!(bits(&got), bits(&want), "{what}: {who} scan, k = {k}");
                // Padding never surfaces: only real ids, never more than n.
                assert!(got.len() == k.min(n) && got.iter().all(|h| ids.contains(&h.id)), "{what}: {who} padding");
            }
        }
    }

    #[test]
    fn simd_kernels_are_bit_identical_to_scalar_u8() {
        let mut rng = SplitMix64::new(3);
        // Empty list, single code, one short of a block, exactly one block,
        // one over, and longer lists with and without a partial last block.
        for n in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000, 1024] {
            let q = random_query(DIM, &mut rng);
            let lut = LutU8::new(&q);
            let codes = random_codes(n, CODE, &mut rng);
            assert_kernels_agree(&lut, &codes, &random_scales(n, &mut rng), 0.4, &format!("n = {n}"));
            assert_kernels_agree(&lut, &codes, &extreme_scales(n, &mut rng), -0.7, &format!("n = {n}, extreme α′"));
        }
    }

    // --- T4: the round kernels ------------------------------------------------

    /// A sink that keeps everything it is offered, in the order offered,
    /// with a threshold the test moves by hand.
    struct Tape {
        threshold: f32,
        pushed: Vec<(u32, u32)>,
    }

    impl Sink for Tape {
        fn threshold(&self) -> f32 {
            self.threshold
        }

        fn push(&mut self, score: f32, id: u32) {
            self.pushed.push((score.to_bits(), id));
        }
    }

    /// The contract of `scan_list_round`: every member's sink is offered
    /// exactly what `scan_list` offers it alone: the same scores (bits), for
    /// the same ids, in the same order, under that member's own threshold.
    /// For every kernel, every loop nest, 1 to 11 members (so passes of
    /// four, three, two and one all occur: 3 = 3, 7 = 4 + 3, 11 = 4 + 4 + 3), members that are not `0..m`, and lists
    /// with and without a partial last block, at three dimensions.
    #[test]
    fn round_kernels_are_bit_identical_to_single() {
        let mut rng = SplitMix64::new(17);
        for dim in [8usize, 64, DIM, MAX_DIM] {
            let code_bytes = dim / 8;
            for n in [0usize, 1, 31, 32, 33, 100, 321] {
                let codes = random_codes(n, code_bytes, &mut rng);
                let blocks = pack_blocks(&codes, code_bytes);
                let scales = if n % 2 == 0 { random_scales(n, &mut rng) } else { extreme_scales(n, &mut rng) };
                let ids = ids_for(n);
                // Twelve queries; a round uses some of them.
                let luts: Vec<LutU8> = (0..12).map(|_| LutU8::new(&random_query(dim, &mut rng))).collect();
                for m in 1..=11usize {
                    // Members: distinct, not in order of index, not from 0.
                    let members: Vec<u16> = (0..m).map(|j| ((5 + 7 * j) % 12) as u16).collect();
                    let s_m: Vec<f32> = (0..m).map(|j| 0.3 - 0.11 * j as f32).collect();
                    // A different threshold per member: none, low, mid-range.
                    let threshold = |j: usize| [f32::NEG_INFINITY, -0.2, 0.25][j % 3] + s_m[j] * (j % 3 != 0) as u32 as f32;
                    for kernel in Kernel::available() {
                        let alone: Vec<Vec<(u32, u32)>> = (0..m)
                            .map(|j| {
                                let mut tape = Tape { threshold: threshold(j), pushed: Vec::new() };
                                kernel.scan_list(&luts[members[j] as usize], &blocks, &scales, &ids, s_m[j], &mut tape);
                                tape.pushed
                            })
                            .collect();
                        for order in [RoundLoop::ListOuter, RoundLoop::BlockOuter, RoundLoop::Interleaved] {
                            let mut tapes: Vec<Tape> =
                                (0..12).map(|_| Tape { threshold: f32::INFINITY, pushed: Vec::new() }).collect();
                            for j in 0..m {
                                tapes[members[j] as usize].threshold = threshold(j);
                            }
                            kernel.scan_list_round(order, &luts, &mut tapes, &members, &s_m, &blocks, &scales, &ids);
                            for j in 0..m {
                                assert_eq!(
                                    tapes[members[j] as usize].pushed,
                                    alone[j],
                                    "{}, {order:?}, dim {dim}, n {n}, member {j} of {m}",
                                    kernel.name()
                                );
                            }
                            // Queries that are not members are never touched.
                            let untouched = (0..12u16).filter(|q| !members.contains(q));
                            assert!(untouched.into_iter().all(|q| tapes[q as usize].pushed.is_empty()));
                        }
                    }
                }
            }
        }
    }

    /// With real collectors, whose thresholds move as they fill: the round
    /// scan leaves every collector with the candidates the single scan does.
    #[test]
    fn round_kernels_fill_collectors_like_the_single_scan() {
        use crate::collect::Collector;
        let mut rng = SplitMix64::new(23);
        let n = 3000;
        let codes = random_codes(n, CODE, &mut rng);
        let blocks = pack_blocks(&codes, CODE);
        let (scales, ids) = (random_scales(n, &mut rng), ids_for(n));
        let luts: Vec<LutU8> = (0..7).map(|_| LutU8::new(&random_query(DIM, &mut rng))).collect();
        let members: Vec<u16> = vec![6, 0, 3, 1, 5, 2, 4];
        let s_m: Vec<f32> = (0..7).map(|j| 0.05 * j as f32).collect();
        for kernel in Kernel::available() {
            for k in [1usize, 10, 200] {
                let alone: Vec<Vec<u64>> = (0..7)
                    .map(|j| {
                        let mut c = Collector::with_capacity(k);
                        kernel.scan_list(&luts[members[j] as usize], &blocks, &scales, &ids, s_m[j], &mut c);
                        c.finish(true).to_vec()
                    })
                    .collect();
                for order in [RoundLoop::ListOuter, RoundLoop::BlockOuter, RoundLoop::Interleaved] {
                    let mut tops: Vec<Collector> = (0..7).map(|_| Collector::with_capacity(k)).collect();
                    kernel.scan_list_round(order, &luts, &mut tops, &members, &s_m, &blocks, &scales, &ids);
                    for j in 0..7 {
                        let q = members[j] as usize;
                        assert_eq!(tops[q].finish(true), &alone[j][..], "{}, {order:?}, k {k}, member {j}", kernel.name());
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "not finite")]
    fn a_round_refuses_a_non_finite_list_term() {
        let mut rng = SplitMix64::new(1);
        let codes = random_codes(40, CODE, &mut rng);
        let luts = vec![LutU8::new(&random_query(DIM, &mut rng)), LutU8::new(&random_query(DIM, &mut rng))];
        let mut tops = vec![TopK::new(5), TopK::new(5)];
        Kernel::detect().scan_list_round(
            RoundLoop::Interleaved,
            &luts,
            &mut tops,
            &[0, 1],
            &[0.1, f32::NAN],
            &pack_blocks(&codes, CODE),
            &random_scales(40, &mut rng),
            &ids_for(40),
        );
    }

    #[test]
    fn simd_kernels_agree_at_other_dimensions() {
        // 8 (one byte per code, the smallest), 24 (not a power of two), 64
        // and the largest supported.
        let mut rng = SplitMix64::new(4);
        for dim in [8usize, 24, 64, 512, MAX_DIM] {
            let lut = LutU8::new(&random_query(dim, &mut rng));
            for n in [1usize, 33, 70] {
                let codes = random_codes(n, dim / 8, &mut rng);
                assert_kernels_agree(&lut, &codes, &random_scales(n, &mut rng), 0.1, &format!("dim {dim}, n = {n}"));
            }
        }
    }

    #[test]
    fn u16_sums_have_headroom_in_the_worst_case() {
        // Tables of all 255 are the worst case for the accumulators. They
        // cannot come from a real query (every table starts at 0), so build
        // them by hand. D = 256: 64·255 = 16,320. D = 1024: 256·255 = 65,280.
        for (dim, sum) in [(256usize, 16_320f32), (MAX_DIM, 65_280.0)] {
            let lut = LutU8 { tables: vec![255u8; block_bytes(dim)], delta: 1.0, c: 0.0 };
            let block = vec![0xFFu8; block_bytes(dim)];
            for kernel in Kernel::available() {
                let mut scores = [0f32; BLOCK];
                // α′ = 1, s_m = 0: the score is the integer sum itself.
                let keep = kernel.score_block(&lut, &block, &[f16::from_f32(1.0); BLOCK], 0.0, sum, &mut scores);
                assert_eq!(scores, [sum; BLOCK], "{} at dim {dim}", kernel.name());
                assert_eq!(keep, u32::MAX);
            }
        }
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn u8_tables_refuse_dimensions_that_could_overflow() {
        LutU8::new(&vec![0.5; MAX_DIM + 8]);
    }

    #[test]
    #[should_panic(expected = "even number of nibble positions")]
    fn u8_tables_refuse_an_odd_number_of_positions() {
        // `LutF32::new` cannot produce this (dim is a multiple of 8); build
        // it by hand to check that `quantise` does not rely on that.
        LutU8::quantise(&LutF32 { tables: vec![[0.0; 16]; 3] });
    }

    // --- NaN never enters ------------------------------------------------------

    #[test]
    fn non_finite_queries_are_refused() {
        let build = |bad: f32, at: usize| {
            let mut q = vec![0.1f32; DIM];
            q[at] = bad;
            std::panic::catch_unwind(|| LutU8::new(&q)).is_err()
        };
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 5, 255] {
                assert!(build(bad, at), "{bad} at dimension {at} was accepted");
            }
        }
        // Finite, but Δ·acc + C would overflow.
        assert!(build(f32::MAX, 7));
        assert!(build(1e37, 7));
        // Large and small finite queries are fine.
        assert!(!build(1e30, 7) && !build(1e-30, 7) && !build(0.0, 7));
    }

    #[test]
    #[should_panic(expected = "not finite")]
    fn a_nan_query_names_the_problem() {
        LutU8::new(&[f32::NAN; DIM]);
    }

    #[test]
    fn non_finite_list_terms_are_refused() {
        let mut rng = SplitMix64::new(7);
        let lut = LutU8::new(&random_query(DIM, &mut rng));
        let blocks = pack_blocks(&random_codes(3, CODE, &mut rng), CODE);
        let (scales, ids) = (random_scales(3, &mut rng), ids_for(3));
        for kernel in Kernel::available() {
            for s_m in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let refused = std::panic::catch_unwind(|| {
                    kernel.scan_list(&lut, &blocks, &scales, &ids, s_m, &mut TopK::new(5));
                })
                .is_err();
                assert!(refused, "{}: s_m = {s_m} was accepted", kernel.name());
            }
        }
    }

    #[test]
    fn finite_inputs_never_produce_nan() {
        // The corners of the contract: the largest finite scale of either
        // sign, a zero scale, the largest query the tables accept, and a
        // huge s_m. Scores may be ±∞ (overflow) but never NaN, so the
        // kernel's `>=` and the heap's `total_cmp` order them the same way.
        let mut rng = SplitMix64::new(8);
        for magnitude in [1.0f32, 1e30] {
            let q: Vec<f32> = random_query(DIM, &mut rng).iter().map(|x| x * magnitude).collect();
            let lut = LutU8::new(&q);
            let n = 70;
            let blocks = pack_blocks(&random_codes(n, CODE, &mut rng), CODE);
            let scales: Vec<f16> = (0..n).map(|i| [f16::MAX, f16::MIN, f16::ZERO, f16::from_f32(0.05)][i % 4]).collect();
            let ids = ids_for(n);
            for s_m in [0.0f32, f32::MAX, f32::MIN] {
                let want = push_everything(&lut, &blocks, &scales, &ids, s_m, n);
                assert!(want.iter().all(|h| !h.score.is_nan()), "magnitude {magnitude}, s_m {s_m}");
                for kernel in Kernel::available() {
                    for k in [1, 10, n] {
                        let got = scan(kernel, &lut, &blocks, &scales, &ids, s_m, k);
                        assert_eq!(bits(&got), bits(&want[..k]), "{} magnitude {magnitude}, s_m {s_m}", kernel.name());
                    }
                }
            }
        }
    }

    #[test]
    fn padded_slots_never_surface() {
        // A list of 33: the second block has one real slot and 31 padded
        // ones. A padded slot has zero bits and (after `block_alpha`) zero
        // scale, so the kernel computes exactly s_m for it. Make that the
        // best score in the block: give every real code the bits opposite to
        // the query's signs, so its Σ q_i·s_i = −‖q‖₁ < 0 and, with α′ = 1,
        // its score is below s_m. If padding could surface, it would win.
        let mut rng = SplitMix64::new(5);
        let q = random_query(DIM, &mut rng);
        let lut = LutU8::new(&q);
        let opposite: Vec<f32> = q.iter().map(|x| -x).collect();
        let mut code = [0u8; CODE];
        quant::binarize(&opposite, &mut code);
        let blocks = pack_blocks(&code.repeat(33), CODE);
        let scales = vec![f16::from_f32(1.0); 33];
        let ids = ids_for(33);
        let s_m = 5.0;
        for kernel in Kernel::available() {
            for k in [1usize, 33, 64, 100] {
                let hits = scan(kernel, &lut, &blocks, &scales, &ids, s_m, k);
                assert_eq!(hits.len(), k.min(33), "{}", kernel.name());
                assert!(hits.iter().all(|h| ids.contains(&h.id) && h.score < s_m - 1.0), "{}", kernel.name());
            }
        }
    }

    #[test]
    fn threshold_stage_keeps_everything_the_heap_would() {
        // Several lists into one heap, so the threshold is live and rising
        // while later lists are scanned, with many exact ties (a constant
        // scale and few distinct codes) to exercise `>=` against the id
        // tie-break. The oracle pushes every score with no mask at all.
        let mut rng = SplitMix64::new(6);
        let q = random_query(DIM, &mut rng);
        let lut = LutU8::new(&q);
        let patterns = random_codes(5, CODE, &mut rng);
        let lists: Vec<(Vec<u8>, Vec<f16>, Vec<u32>, f32)> = (0..12u32)
            .map(|l| {
                let n = 40 + 13 * l as usize;
                let codes: Vec<u8> =
                    (0..n).flat_map(|_| patterns.chunks_exact(CODE).nth((rng.next_u64() % 5) as usize).unwrap().to_vec()).collect();
                // Descending ids across lists: later lists win ties.
                let ids = (0..n as u32).map(|i| (11 - l) * 10_000 + i).collect();
                (pack_blocks(&codes, CODE), vec![f16::from_f32(0.05); n], ids, 0.1 * (l % 3) as f32)
            })
            .collect();
        for k in [1usize, 10, 200, 500] {
            let mut oracle = TopK::new(k);
            let mut scores = [0f32; BLOCK];
            for (blocks, scales, ids, s_m) in &lists {
                for (b, block) in blocks.chunks_exact(lut.block_bytes()).enumerate() {
                    let mut pad = [f16::ZERO; BLOCK];
                    score_block_scalar(&lut, block, block_alpha(scales, b * BLOCK, &mut pad), *s_m, f32::NEG_INFINITY, &mut scores);
                    for t in 0..(ids.len() - b * BLOCK).min(BLOCK) {
                        oracle.push(scores[t], ids[b * BLOCK + t]);
                    }
                }
            }
            let want = bits(&oracle.into_sorted());
            for kernel in Kernel::available() {
                let mut top = TopK::new(k);
                for (blocks, scales, ids, s_m) in &lists {
                    kernel.scan_list(&lut, blocks, scales, ids, *s_m, &mut top);
                }
                assert_eq!(bits(&top.into_sorted()), want, "{} with k = {k}", kernel.name());
            }
        }
    }

    /// B4: the append buffer behind the same mask. Its threshold is staler
    /// than the heap's (it moves only at a compaction, possibly in the
    /// middle of a block), and the result must still be the heap's, bit for
    /// bit, ties included.
    #[test]
    fn the_append_buffer_collects_what_the_heap_does() {
        use crate::collect::{Collector, unkey};
        let mut rng = SplitMix64::new(9);
        let q = random_query(DIM, &mut rng);
        let lut = LutU8::new(&q);
        let patterns = random_codes(7, CODE, &mut rng);
        let lists: Vec<(Vec<u8>, Vec<f16>, Vec<u32>, f32)> = (0..20u32)
            .map(|l| {
                let n = 33 + 29 * l as usize;
                // Half the lists are a few repeated codes with one scale
                // (exact ties in bulk), half are random.
                let codes: Vec<u8> = if l % 2 == 0 {
                    (0..n).flat_map(|_| patterns.chunks_exact(CODE).nth((rng.next_u64() % 7) as usize).unwrap().to_vec()).collect()
                } else {
                    random_codes(n, CODE, &mut rng)
                };
                let scales = if l % 2 == 0 { vec![f16::from_f32(0.05); n] } else { random_scales(n, &mut rng) };
                let ids = (0..n as u32).map(|i| (19 - l) * 10_000 + i).collect();
                (pack_blocks(&codes, CODE), scales, ids, 0.1 * (l % 3) as f32)
            })
            .collect();
        for k in [1usize, 7, 64, 500, 100_000] {
            for kernel in Kernel::available() {
                let mut heap = TopK::new(k);
                let mut buffer = Collector::with_capacity(k);
                for (blocks, scales, ids, s_m) in &lists {
                    kernel.scan_list(&lut, blocks, scales, ids, *s_m, &mut heap);
                    kernel.scan_list(&lut, blocks, scales, ids, *s_m, &mut buffer);
                }
                let got: Vec<Hit> = buffer.finish(true).iter().map(|&key| unkey(key)).collect();
                assert_eq!(bits(&got), bits(&heap.into_sorted()), "{} with k = {k}", kernel.name());
            }
        }
    }

    proptest! {
        /// Random queries, codes, scales, list lengths and k: every kernel
        /// returns exactly what pushing every scalar-u8 score returns, and
        /// each score is within the hard bound of the f32 estimator.
        #[test]
        fn kernels_agree_on_random_lists(
            q in proptest::collection::vec(-1f32..=1.0, DIM),
            codes in proptest::collection::vec(any::<u8>(), 0..100 * CODE),
            scale_bits in proptest::collection::vec(0u16..0x7C00, 100),
            s_m in -1f32..1.0,
            k in 1usize..120,
        ) {
            let n = codes.len() / CODE;
            let codes = &codes[..n * CODE];
            // Any finite non-negative f16 (0x7C00 is +infinity).
            let scales: Vec<f16> = scale_bits[..n].iter().map(|&b| f16::from_bits(b)).collect();
            let lut = LutU8::new(&q);
            let blocks = pack_blocks(codes, CODE);
            let ids = ids_for(n);
            let want = push_everything(&lut, &blocks, &scales, &ids, s_m, k);
            for kernel in Kernel::available() {
                let got = scan(kernel, &lut, &blocks, &scales, &ids, s_m, k);
                prop_assert_eq!(bits(&got), bits(&want), "{}", kernel.name());
            }
            // Against rung 1, for the scores that came back.
            for hit in &want {
                let j = ids.iter().position(|&id| id == hit.id).unwrap();
                let alpha = scales[j].to_f32();
                let exact = quant::estimate(s_m, alpha, quant::asym_score_scalar(&q, &codes[j * CODE..][..CODE]));
                let bound = alpha * lut.delta * 32.5 + 1e-4 * (1.0 + exact.abs());
                prop_assert!((hit.score - exact).abs() <= bound, "id {}: {} vs {exact}, bound {bound}", hit.id, hit.score);
            }
        }
    }
}
