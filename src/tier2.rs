//! Tier-2 scorer: the SIMD inner loop of the rerank, bit-identical to the
//! scalar reference in [`crate::quant`].
//!
//! The rerank scores a few hundred tier-2 records per query
//! ([`crate::quant::tier2_encode`] has the format) as
//!
//! ```text
//!   score = lo·Σ_i q_i + step·Σ_i q_i·c_i          c_i = the record's b-bit code of dimension i
//! ```
//!
//! [`crate::quant::tier2_score`] computes the sum one dimension at a time,
//! pulling each code out of the bit stream with shifts in a general-purpose
//! register: about 200 ns per record, enough to make the rerank the largest
//! stage of a query. This file computes the same sum sixteen dimensions at a
//! time. The explainer with the measured numbers is docs/engine/quant.md
//! §7.1; this header is the short version.
//!
//! **1. Unpack sixteen codes with two table lookups.** Sixteen `b`-bit codes
//! are exactly `2b` bytes of the stream, so a group of sixteen always starts
//! on a byte boundary. Inside the group, code `j` starts at bit `j·b`: in
//! byte `j·b / 8`, at bit `s = j·b % 8`. A code is at most 8 bits, so it lies
//! in that byte and, if `s + b > 8`, the next one:
//!
//! ```text
//!   c_j = ((byte[j·b/8] >> s) | (byte[j·b/8 + 1] << (8 − s))) & (2^b − 1)
//! ```
//!
//! Which two bytes and which two shifts depends only on `j` and `b`, so they
//! are four constant 16-byte tables per width (`Unpack`). One `TBL` copies
//! each code's first byte into its lane, a second its next byte, one
//! per-lane shift each lines them up, then an OR and an AND. The record
//! layout does not change. At 8 bits a code *is* a byte and this step is
//! skipped.
//!
//! **2. Widen, convert, multiply-add.** The sixteen u8 codes become sixteen
//! f32 (exactly: they are integers below 256) in four registers, and each is
//! multiplied by its four query values and added to its own accumulator with
//! one fused multiply-add.
//!
//! **3. Same order as the scalar reference, so the same bits.** Lane `l` of
//! accumulator `v` only ever sees dimensions `i` with `i % 16 = 4v + l`, in
//! increasing order. That is chain `i % 16` of the reference, and the fused
//! multiply-add is the same correctly rounded operation in both. The fold of
//! the sixteen sums and the final `lo·q_sum + step·sum` are not duplicated
//! at all: both paths call `quant::tier2_finish`. So the SIMD score equals
//! [`quant::tier2_score`] bit for bit, for every width and dimension, and
//! the tests compare them with `==`.
//!
//! | rung | what | agrees with the previous rung |
//! |---|---|---|
//! | 1 | decode the record, then `flat::dot` | — |
//! | 2 | [`quant::tier2_score`] (scalar, sixteen chains) | to float rounding |
//! | 3 | NEON (aarch64) | **bit for bit** |
//!
//! There is no AVX2 rung yet: on x86_64 [`Tier2Scorer::detect`] returns the
//! scalar reference.
//!
//! **Unsafe.** As in kernel.rs: loads and stores through pointers taken from
//! arrays or slices of a known length, and one call into a
//! `#[target_feature]` function after the feature was detected.

use crate::quant::{self, TIER2_CHAINS};

/// Dimensions the SIMD scorer handles per step: one register of sixteen u8
/// codes. Equal to the number of chains, which is what makes lane = chain.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
const GROUP: usize = TIER2_CHAINS;

// ---------------------------------------------------------------------------
// 1. The unpack tables
// ---------------------------------------------------------------------------

/// How to pull sixteen `bits`-wide codes out of the `2·bits` stream bytes
/// that hold them: for output lane `j`,
///
/// ```text
///   c_j = ((bytes[first[j]] >> down[j]) | (bytes[next[j]] << up[j])) & mask
/// ```
///
/// `next[j] = 0xFF` where the code does not reach into a second byte. `TBL`
/// returns 0 for an index outside its 16-byte table, so that lane's second
/// term vanishes without a special case.
///
/// Example, 6 bits (the pattern repeats every 4 codes = 3 bytes):
///
/// ```text
///   j      0   1   2   3   4   5  …
///   first  0   0   1   2   3   3      byte that holds the code's lowest bit
///   down   0   6   4   2   0   6      that bit's position in the byte
///   next   –   1   2   –   –   4      the following byte, if the code needs it
///   up     –   2   4   –   –   2      8 − down
/// ```
// Only the NEON scorer (and the tests) read the tables.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
#[derive(Debug)]
struct Unpack {
    first: [u8; GROUP],
    /// Stored negated: NEON's per-lane shift (`USHL`) shifts left by a
    /// signed count, so a right shift is a negative one.
    down_neg: [i8; GROUP],
    next: [u8; GROUP],
    up: [i8; GROUP],
    mask: u8,
}

#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
impl Unpack {
    const fn new(bits: usize) -> Unpack {
        assert!(bits >= 1 && bits <= 8, "a code must fit in one byte");
        let mut plan = Unpack {
            first: [0; GROUP],
            down_neg: [0; GROUP],
            next: [0xFF; GROUP],
            up: [0; GROUP],
            mask: ((1u32 << bits) - 1) as u8,
        };
        let mut j = 0;
        while j < GROUP {
            let (byte, shift) = (j * bits / 8, j * bits % 8);
            plan.first[j] = byte as u8;
            plan.down_neg[j] = -(shift as i8);
            if shift + bits > 8 {
                plan.next[j] = byte as u8 + 1;
                plan.up[j] = 8 - shift as i8;
            }
            j += 1;
        }
        plan
    }

    /// The tables for a supported width ([`quant::TIER2_BITS`]).
    fn for_bits(bits: u8) -> &'static Unpack {
        static PLANS: [Unpack; 4] = [Unpack::new(4), Unpack::new(5), Unpack::new(6), Unpack::new(8)];
        match bits {
            4 => &PLANS[0],
            5 => &PLANS[1],
            6 => &PLANS[2],
            8 => &PLANS[3],
            _ => panic!("tier-2 bit width must be one of {:?}, got {bits}", quant::TIER2_BITS),
        }
    }

    /// The formula on the type, one lane at a time: what the two `TBL`s, two
    /// shifts, OR and AND compute. For tests, on every architecture.
    #[cfg(test)]
    fn apply(&self, bytes: &[u8; GROUP]) -> [u8; GROUP] {
        std::array::from_fn(|j| {
            let first = bytes[self.first[j] as usize] >> -self.down_neg[j];
            // In u8, as in a SIMD lane: bits shifted past bit 7 are dropped.
            let next = if self.next[j] == 0xFF { 0 } else { bytes[self.next[j] as usize] << self.up[j] };
            (first | next) & self.mask
        })
    }
}

// ---------------------------------------------------------------------------
// 2. NEON
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{GROUP, Unpack};
    use crate::quant::TIER2_CHAINS;
    use std::arch::aarch64::*;

    /// `acc[i % 16] = fma(q_i, c_i, acc[i % 16])` for the dimensions of all
    /// whole groups of sixteen, starting from zero sums. Returns how many
    /// dimensions that was (`16·⌊D/16⌋`); the caller finishes the rest.
    ///
    /// `DIRECT` = the payload is one byte per code (8 bits): skip the unpack.
    /// `payload` must hold at least `D·bits/8` bytes (rounded up).
    #[target_feature(enable = "neon")]
    pub(super) fn accumulate<const DIRECT: bool>(
        q: &[f32],
        payload: &[u8],
        plan: &Unpack,
        group_bytes: usize,
        acc: &mut [f32; TIER2_CHAINS],
    ) -> usize {
        // SAFETY: the four tables are arrays of exactly 16 bytes, which is
        // what `vld1q_u8` / `vld1q_s8` read (any alignment).
        let (first, down, next, up) = unsafe {
            (
                vld1q_u8(plan.first.as_ptr()),
                vld1q_s8(plan.down_neg.as_ptr()),
                vld1q_u8(plan.next.as_ptr()),
                vld1q_s8(plan.up.as_ptr()),
            )
        };
        let mask = vdupq_n_u8(plan.mask);

        // sums[v] lane l = chain 4v + l.
        let mut sums = [vdupq_n_f32(0.0); 4];
        // One group: 16 stream bytes in, sixteen multiply-adds out. `first`
        // and `next` are passed in because the last group may shift them.
        let mut step = |bytes: &[u8; GROUP], first: uint8x16_t, next: uint8x16_t, q16: &[f32]| {
            // SAFETY: `bytes` is an array of exactly 16 bytes.
            let bytes = unsafe { vld1q_u8(bytes.as_ptr()) };
            // Sixteen codes, one per byte lane.
            let codes = if DIRECT {
                bytes
            } else {
                // TBL: out[j] = bytes[index[j]], or 0 if index[j] ≥ 16.
                // USHL: per-lane shift left by a signed count (negative = right).
                let low = vshlq_u8(vqtbl1q_u8(bytes, first), down);
                let high = vshlq_u8(vqtbl1q_u8(bytes, next), up);
                vandq_u8(vorrq_u8(low, high), mask)
            };
            // u8 → u16 → u32: zero-extend, in dimension order.
            let (c_lo, c_hi) = (vmovl_u8(vget_low_u8(codes)), vmovl_high_u8(codes));
            let c = [
                vmovl_u16(vget_low_u16(c_lo)),
                vmovl_high_u16(c_lo),
                vmovl_u16(vget_low_u16(c_hi)),
                vmovl_high_u16(c_hi),
            ];
            for (v, q4) in q16.chunks_exact(4).enumerate() {
                // SAFETY: `chunks_exact(4)` yields exactly 4 f32s (16
                // bytes), which is what `vld1q_f32` reads.
                let q4 = unsafe { vld1q_f32(q4.as_ptr()) };
                // u32 → f32 is exact (codes are below 256).
                // vfmaq_f32(a, b, c) = a + b·c, fused: the reference's
                // `q.mul_add(c, acc)`.
                sums[v] = vfmaq_f32(sums[v], q4, vcvtq_f32_u32(c[v]));
            }
        };

        // A group needs `group_bytes` (= 2·bits ≤ 16) stream bytes, but a
        // register load reads 16. Group g can be loaded from its own start
        // while g·group_bytes + 16 ≤ payload.len(): that is every group at
        // 8 bits, and every group but the last at 4, 5 and 6 bits.
        let groups = q.len() / GROUP;
        let from_start = groups.min((payload.len() + group_bytes).saturating_sub(GROUP) / group_bytes);
        let mut q_groups = q.chunks_exact(GROUP);
        for (g, q16) in q_groups.by_ref().take(from_start).enumerate() {
            let bytes = payload[g * group_bytes..].first_chunk().expect("at least 16 bytes remain");
            step(bytes, first, next, q16);
        }
        // The remaining group(s) must not read past the payload.
        for (g, q16) in (from_start..groups).zip(q_groups) {
            let rest = &payload[g * group_bytes..];
            match payload.last_chunk::<GROUP>() {
                // Load the payload's *last* 16 bytes. The group's bytes then
                // start at register byte `shift`, so `shift` is added to the
                // table indices. Saturating: "no second byte" (0xFF) stays
                // 0xFF, and real indices stay below 16 because they are
                // below the bytes the group has, `rest.len() = 16 − shift`.
                Some(to_end) => {
                    let shift = vdupq_n_u8((GROUP - rest.len()) as u8);
                    step(to_end, vqaddq_u8(first, shift), vqaddq_u8(next, shift), q16);
                }
                // A payload shorter than 16 bytes (D < 32 at 4 bits, say):
                // copy it into a zeroed buffer.
                None => {
                    let mut padded = [0u8; GROUP];
                    padded[..rest.len()].copy_from_slice(rest);
                    step(&padded, first, next, q16);
                }
            }
        }

        for (v, out) in acc.chunks_exact_mut(4).enumerate() {
            // SAFETY: `chunks_exact_mut(4)` yields exactly 4 f32s (16
            // bytes), which is what `vst1q_f32` writes.
            unsafe { vst1q_f32(out.as_mut_ptr(), sums[v]) };
        }
        q.len() / GROUP * GROUP
    }
}

// ---------------------------------------------------------------------------
// 3. Dispatch
// ---------------------------------------------------------------------------

/// Which implementation scores tier-2 records. Chosen once
/// ([`Tier2Scorer::detect`]) and stored in [`crate::search::Codes`].
///
/// As with [`crate::kernel::Kernel`], the field is private: the only ways to
/// get a SIMD scorer are [`Tier2Scorer::detect`] and
/// [`Tier2Scorer::available`], which check the CPU first, so holding the
/// value is proof that its instructions exist.
///
/// Every scorer returns the same f32, bit for bit (the module header says
/// why), so which one runs changes the time of a query and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier2Scorer(Imp);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Imp {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Tier2Scorer {
    /// The scalar reference, [`quant::tier2_score`].
    pub const SCALAR: Tier2Scorer = Tier2Scorer(Imp::Scalar);

    /// Every scorer this CPU can run, scalar first, fastest last.
    pub fn available() -> Vec<Tier2Scorer> {
        // `mut` is only used on an architecture with a SIMD scorer.
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut scorers = vec![Tier2Scorer::SCALAR];
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            scorers.push(Tier2Scorer(Imp::Neon));
        }
        scorers
    }

    /// The fastest scorer this CPU can run.
    pub fn detect() -> Tier2Scorer {
        *Tier2Scorer::available().last().expect("the scalar scorer is always available")
    }

    /// Short name for reports: `scalar` or `neon`.
    pub fn name(self) -> &'static str {
        match self.0 {
            Imp::Scalar => "scalar",
            #[cfg(target_arch = "aarch64")]
            Imp::Neon => "neon",
        }
    }

    /// `⟨q, decode(rec)⟩` for one tier-2 record of `bits` bits per
    /// dimension; `q_sum = Σ q_i`. Equal to [`quant::tier2_score`] bit for
    /// bit. Panics if the record's size does not match `q.len()` and `bits`.
    #[inline]
    pub fn score(self, q: &[f32], q_sum: f32, bits: u8, rec: &[u8]) -> f32 {
        match self.0 {
            Imp::Scalar => quant::tier2_score(q, q_sum, bits, rec),
            #[cfg(target_arch = "aarch64")]
            Imp::Neon => {
                assert_eq!(rec.len(), quant::tier2_record_bytes(q.len(), bits), "tier-2 record has the wrong size");
                let (plan, payload, group_bytes) = (Unpack::for_bits(bits), &rec[4..], 2 * bits as usize);
                let mut acc = [0f32; TIER2_CHAINS];
                // SAFETY: `Imp::Neon` is only constructed in `available`,
                // after `neon` was detected on this CPU.
                let done = unsafe {
                    if bits == 8 {
                        neon::accumulate::<true>(q, payload, plan, group_bytes, &mut acc)
                    } else {
                        neon::accumulate::<false>(q, payload, plan, group_bytes, &mut acc)
                    }
                };
                // The last D % 16 dimensions (none at D = 256), then the
                // fold: the reference's own code for both.
                quant::tier2_accumulate(q, payload, bits, done, &mut acc);
                quant::tier2_finish(&acc, q_sum, bits, rec)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::dot;
    use crate::ivf::SplitMix64;
    use crate::quant::{CodeReader, TIER2_BITS};
    use half::f16;
    use proptest::prelude::*;

    /// Dimensions around every boundary of the SIMD loop: below one group,
    /// exactly one, one and a bit, groups whose last 16-byte load would run
    /// past the payload, and the real one.
    const DIMS: [usize; 16] = [1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 100, 255, 256, 768];

    fn random_query(dim: usize, rng: &mut SplitMix64) -> Vec<f32> {
        (0..dim).map(|_| rng.next_f32_signed()).collect()
    }

    /// A record with the given range and a payload of random bits. If
    /// `dim·bits` is not a multiple of 8, the unused top bits of the last
    /// byte are random too: no scorer may read them.
    fn random_record(dim: usize, bits: u8, lo: f16, hi: f16, rng: &mut SplitMix64) -> Vec<u8> {
        let mut rec: Vec<u8> = (0..quant::tier2_record_bytes(dim, bits)).map(|_| rng.next_u64() as u8).collect();
        rec[0..2].copy_from_slice(&lo.to_le_bytes());
        rec[2..4].copy_from_slice(&hi.to_le_bytes());
        rec
    }

    /// The codes of a record, read with the scalar bit-stream reader.
    fn codes_of(rec: &[u8], bits: u8, dim: usize) -> Vec<u8> {
        CodeReader::new(&rec[4..], bits).take(dim).collect()
    }

    // --- the unpack tables -----------------------------------------------------

    #[test]
    fn unpack_tables_for_6_bits_are_the_documented_ones() {
        let plan = Unpack::for_bits(6);
        assert_eq!(plan.first[..6], [0, 0, 1, 2, 3, 3]);
        assert_eq!(plan.down_neg[..6], [0, -6, -4, -2, 0, -6]);
        assert_eq!(plan.next[..6], [0xFF, 1, 2, 0xFF, 0xFF, 4]);
        assert_eq!(plan.up[..6], [0, 2, 4, 0, 0, 2]);
        assert_eq!(plan.mask, 0x3F);
        // 4 bits: two codes per byte, never a second byte. 8 bits: identity.
        let nibbles = Unpack::for_bits(4);
        assert_eq!(nibbles.first, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]);
        assert_eq!(nibbles.down_neg[..4], [0, -4, 0, -4]);
        assert!(nibbles.next.iter().all(|&i| i == 0xFF));
        let bytes = Unpack::for_bits(8);
        assert_eq!(bytes.first, std::array::from_fn(|j| j as u8));
        assert!(bytes.down_neg.iter().all(|&s| s == 0) && bytes.next.iter().all(|&i| i == 0xFF) && bytes.mask == 0xFF);
    }

    #[test]
    fn unpack_tables_only_index_the_groups_own_bytes() {
        for bits in TIER2_BITS {
            let plan = Unpack::for_bits(bits);
            let group_bytes = 2 * bits;
            for j in 0..GROUP {
                assert!(plan.first[j] < group_bytes, "{bits} bits, lane {j}");
                assert!(plan.next[j] == 0xFF || plan.next[j] < group_bytes, "{bits} bits, lane {j}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "bit width")]
    fn unsupported_widths_have_no_tables() {
        Unpack::for_bits(7);
    }

    proptest! {
        /// The table-driven unpack of 16 bytes equals reading the same bytes
        /// as a bit stream, at every width. Bytes past the group's `2·bits`
        /// are random and must not matter.
        #[test]
        fn unpack_tables_equal_the_bit_stream_reader(bytes in any::<[u8; 16]>()) {
            for bits in TIER2_BITS {
                let want: Vec<u8> = CodeReader::new(&bytes[..2 * bits as usize], bits).take(GROUP).collect();
                prop_assert_eq!(&Unpack::for_bits(bits).apply(&bytes)[..], &want[..], "{} bits", bits);
            }
        }
    }

    // --- every scorer ⇔ the scalar reference -------------------------------------

    /// `scorer.score == quant::tier2_score`, as bits.
    fn assert_same_bits(q: &[f32], bits: u8, rec: &[u8], what: &str) {
        let q_sum: f32 = q.iter().sum();
        let want = quant::tier2_score(q, q_sum, bits, rec);
        for scorer in Tier2Scorer::available() {
            let got = scorer.score(q, q_sum, bits, rec);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{} vs scalar, {what}, {bits} bits, dim {}: {got} vs {want}",
                scorer.name(),
                q.len()
            );
        }
    }

    #[test]
    fn scorers_are_listed_scalar_first() {
        let scorers = Tier2Scorer::available();
        assert_eq!(scorers[0], Tier2Scorer::SCALAR);
        assert_eq!(Tier2Scorer::detect(), *scorers.last().unwrap());
        #[cfg(target_arch = "aarch64")]
        assert_eq!(Tier2Scorer::detect().name(), "neon");
    }

    #[test]
    fn every_scorer_equals_the_reference_on_random_records() {
        let mut rng = SplitMix64::new(1);
        for bits in TIER2_BITS {
            for dim in DIMS {
                for _ in 0..40 {
                    let q = random_query(dim, &mut rng);
                    let rec = random_record(dim, bits, f16::from_f32(-0.21), f16::from_f32(0.17), &mut rng);
                    assert_same_bits(&q, bits, &rec, "random record");
                }
            }
        }
    }

    #[test]
    fn every_scorer_equals_the_reference_on_extreme_ranges_and_codes() {
        // Ranges: zero width (step 0), the smallest and the largest an f16
        // pair can describe, both signs, and one whose end points are the
        // wrong way round (step < 0; the encoder never writes it, the
        // scorers must still agree).
        let ranges = [
            (0.25f32, 0.25f32),
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.0, 5.96e-8),
            (-5.96e-8, 5.96e-8),
            (-65504.0, 65504.0),
            (65504.0, 65504.0),
            (-65504.0, -65504.0),
            (1.0, 1.001),
            (0.3, -0.3),
        ];
        let mut rng = SplitMix64::new(2);
        for bits in TIER2_BITS {
            for dim in DIMS {
                let bytes = quant::tier2_record_bytes(dim, bits);
                for (lo, hi) in ranges {
                    let (lo, hi) = (f16::from_f32(lo), f16::from_f32(hi));
                    // Payloads: random, all codes 0, all codes 2^b − 1.
                    let mut records = vec![random_record(dim, bits, lo, hi, &mut rng)];
                    for fill in [0x00u8, 0xFF] {
                        let mut rec = vec![fill; bytes];
                        rec[0..2].copy_from_slice(&lo.to_le_bytes());
                        rec[2..4].copy_from_slice(&hi.to_le_bytes());
                        records.push(rec);
                    }
                    // Queries: ordinary, all zero, huge, tiny, alternating
                    // signs (the sum cancels), one hot.
                    let mut queries = vec![random_query(dim, &mut rng), vec![0.0; dim], vec![1e30; dim], vec![1e-30; dim]];
                    queries.push((0..dim).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect());
                    queries.push((0..dim).map(|i| if i == dim - 1 { -3.5 } else { 0.0 }).collect());
                    for rec in &records {
                        for q in &queries {
                            assert_same_bits(q, bits, rec, "extreme");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_scorer_equals_the_reference_on_encoded_vectors() {
        // Real records: encoded vectors, scored by a correlated query.
        let mut rng = SplitMix64::new(3);
        for bits in TIER2_BITS {
            for dim in [16usize, 24, 256, 768] {
                let mut rec = vec![0u8; quant::tier2_record_bytes(dim, bits)];
                for scale in [1e-4f32, 0.1, 1.0, 300.0] {
                    let v: Vec<f32> = random_query(dim, &mut rng).iter().map(|x| x * scale).collect();
                    quant::tier2_encode(&v, bits, &mut rec);
                    let q: Vec<f32> = v.iter().map(|x| x / scale + 0.2 * rng.next_f32_signed()).collect();
                    assert_same_bits(&q, bits, &rec, "encoded vector");
                }
            }
        }
    }

    proptest! {
        /// Bit-identity as a property: any payload, any width, a dimension
        /// that leaves a tail, queries with a wide range of magnitudes.
        #[test]
        fn scorers_are_bit_identical(
            payload in proptest::collection::vec(any::<u8>(), 4 + 100),
            q in proptest::collection::vec(-1f32..=1.0, 100),
            magnitude in -20i32..20,
            lo in -2f32..2.0,
            width in 0f32..4.0,
            bits in proptest::sample::select(TIER2_BITS.to_vec()),
        ) {
            let dim = 100;
            let q: Vec<f32> = q.iter().map(|x| x * 2f32.powi(magnitude)).collect();
            let mut rec = payload[..quant::tier2_record_bytes(dim, bits)].to_vec();
            rec[0..2].copy_from_slice(&f16::from_f32(lo).to_le_bytes());
            rec[2..4].copy_from_slice(&f16::from_f32(lo + width).to_le_bytes());
            assert_same_bits(&q, bits, &rec, "proptest");
        }
    }

    // --- the reference's order is the documented one ----------------------------

    /// The four-line definition on [`quant::tier2_score`], written out
    /// naively over an array of decoded codes.
    fn by_the_definition(q: &[f32], q_sum: f32, bits: u8, rec: &[u8]) -> f32 {
        let codes = codes_of(rec, bits, q.len());
        let mut acc = [0f32; 16];
        for i in 0..q.len() {
            acc[i % 16] = q[i].mul_add(codes[i] as f32, acc[i % 16]);
        }
        let lane: Vec<f32> = (0..4).map(|l| (acc[l] + acc[4 + l]) + (acc[8 + l] + acc[12 + l])).collect();
        let (lo, step) = quant::tier2_range(rec, bits);
        lo * q_sum + step * ((lane[0] + lane[1]) + (lane[2] + lane[3]))
    }

    #[test]
    fn the_reference_follows_its_documented_order() {
        let mut rng = SplitMix64::new(4);
        for bits in TIER2_BITS {
            for dim in DIMS {
                let q = random_query(dim, &mut rng);
                let q_sum: f32 = q.iter().sum();
                let rec = random_record(dim, bits, f16::from_f32(-0.4), f16::from_f32(0.9), &mut rng);
                let (got, want) = (quant::tier2_score(&q, q_sum, bits, &rec), by_the_definition(&q, q_sum, bits, &rec));
                assert_eq!(got.to_bits(), want.to_bits(), "{bits} bits, dim {dim}");
            }
        }
    }

    /// Rung 1 ⇔ rung 3 directly: the detected scorer against decoding the
    /// record and taking the dot product, within float rounding.
    #[test]
    fn detected_scorer_matches_decode_then_dot() {
        let mut rng = SplitMix64::new(5);
        let scorer = Tier2Scorer::detect();
        for bits in TIER2_BITS {
            let dim = 256;
            let (v, q) = (random_query(dim, &mut rng), random_query(dim, &mut rng));
            let mut rec = vec![0u8; quant::tier2_record_bytes(dim, bits)];
            quant::tier2_encode(&v, bits, &mut rec);
            let mut back = vec![0f32; dim];
            quant::tier2_decode(&rec, bits, &mut back);
            let (got, want) = (scorer.score(&q, q.iter().sum(), bits, &rec), dot(&back, &q));
            assert!((got - want).abs() < 1e-3, "{bits} bits: {got} vs {want}");
        }
    }

    #[test]
    #[should_panic(expected = "wrong size")]
    fn a_record_of_the_wrong_size_is_refused() {
        Tier2Scorer::detect().score(&[0.5; 32], 16.0, 6, &[0u8; 4 + 23]);
    }

    /// The last group's 16-byte load must stay inside the record. The code
    /// is safe Rust up to the load of a `&[u8; 16]`, so it cannot read past
    /// the slice; what this test pins is that the result does not depend on
    /// what surrounds the record (the shifted load of the last group reads
    /// bytes of the *previous* group, and those must be ignored). The three
    /// load paths are covered: D = 16 (payload shorter than 16 bytes at 4 to
    /// 6 bits), D = 32 and 256 (last group loaded from the payload's end).
    #[test]
    fn nothing_after_the_record_is_read() {
        let mut rng = SplitMix64::new(6);
        for bits in TIER2_BITS {
            for dim in [16usize, 32, 256] {
                let q = random_query(dim, &mut rng);
                let q_sum: f32 = q.iter().sum();
                let rec = random_record(dim, bits, f16::from_f32(-0.2), f16::from_f32(0.2), &mut rng);
                // The same record followed by different bytes.
                let mut zeros = rec.clone();
                zeros.extend_from_slice(&[0x00; 32]);
                let mut ones = rec.clone();
                ones.extend_from_slice(&[0xFF; 32]);
                let exact = rec.clone().into_boxed_slice(); // capacity == length
                for scorer in Tier2Scorer::available() {
                    let a = scorer.score(&q, q_sum, bits, &zeros[..rec.len()]);
                    let b = scorer.score(&q, q_sum, bits, &ones[..rec.len()]);
                    let c = scorer.score(&q, q_sum, bits, &exact);
                    assert!(a.to_bits() == b.to_bits() && b.to_bits() == c.to_bits(), "{} {bits} bits dim {dim}", scorer.name());
                }
            }
        }
    }
}
