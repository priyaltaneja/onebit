//! Quantisation maths: the tier-1 sign codes the scan reads, the tier-2
//! records the rerank reads, and the encoder variants of the ablation.
//!
//! This file is pure per-vector arithmetic. It knows nothing about lists or
//! files; [`crate::search`] decides which vectors get encoded against what and
//! where the bytes live. The full derivations are in docs/engine/quant.md.
//!
//! **Tier 1: one bit per dimension (32 bytes at D = 256) plus one f16.**
//! Take a reference point `m` (by default the *anchor*: the mean of the
//! vector's list) and the residual `r = x − m`. Store
//!
//! - the sign bits `b_i = [r_i > 0]`, packed LSB-first ([`binarize`]);
//! - one scale, by default `α′ = ‖r‖² / ‖r‖₁` ([`alpha_prime`]).
//!
//! Write `s_i = 2·b_i − 1 ∈ {−1, +1}`. The query stays in f32 and the score is
//! estimated as ([`estimate`], [`asym_score_scalar`])
//!
//! ```text
//!   ⟨q, x⟩ = ⟨q, m⟩ + ⟨q, r⟩ ≈ ⟨q, m⟩ + α′ · Σ_i q_i · s_i
//! ```
//!
//! The first term is exact (one dot product per probed list). Only the
//! residual term is approximated, as "r points along its sign vector s, with
//! length chosen so the estimate is exact when q is parallel to r".
//!
//! **Ablation encoders.** [`Encoder`] describes a tier-1 variant as four
//! independent choices (reference, scale, rotation, query form), so every
//! ablation row is the default with one or two knobs turned.
//! [`Encoder::PRESETS`] names them.
//!
//! **Tier 2: `b` bits per dimension, `b ∈ {4, 5, 6, 8}`** (132 / 164 / 196 /
//! 260 bytes at D = 256). A uniform `2^b`-level grid between the vector's own
//! min and max ([`tier2_encode`]), scored against the f32 query without
//! decoding ([`tier2_score`]). Used to re-rank the few hundred candidates
//! that tier 1 lets through. [`tier2_score`] is the scalar reference; the
//! SIMD scorer that the query path uses, and that returns the same bits, is
//! [`crate::tier2`].

use crate::ivf::SplitMix64;
use half::f16;

// ---------------------------------------------------------------------------
// 1. Sign bits
// ---------------------------------------------------------------------------

/// Bytes needed for one sign bit per dimension. `dim` must be a multiple of
/// 8, so a code has no padding bits (a padding bit would have to be masked
/// out of every popcount and every sum).
pub const fn code_bytes(dim: usize) -> usize {
    assert!(dim > 0 && dim.is_multiple_of(8), "dim must be a positive multiple of 8");
    dim / 8
}

/// Pack the sign bits of `v` into `out`: bit `i` is 1 iff `v_i > 0`.
///
/// LSB-first: dimension `i` lives in byte `i / 8` at bit position `i % 8`, so
/// dimension 0 is the lowest bit of byte 0. (The scan kernel's nibble lookup
/// tables rely on this order: the low nibble of byte `j` is dimensions
/// `8j..8j+4`.)
///
/// A value of exactly 0 (or −0, or NaN) gets bit 0, i.e. it is treated as
/// negative. Any fixed rule works as long as the encoder and the estimator
/// agree, and they do because both go through this function and [`bit`].
pub fn binarize(v: &[f32], out: &mut [u8]) {
    assert_eq!(out.len(), code_bytes(v.len()), "code buffer has the wrong size");
    for (byte, chunk) in out.iter_mut().zip(v.chunks_exact(8)) {
        let mut b = 0u8;
        for (i, &x) in chunk.iter().enumerate() {
            b |= ((x > 0.0) as u8) << i;
        }
        *byte = b;
    }
}

/// Bit `i` of a packed code (the inverse of [`binarize`]'s layout).
#[inline]
pub fn bit(code: &[u8], i: usize) -> bool {
    (code[i / 8] >> (i % 8)) & 1 == 1
}

/// `Σ_i q_i · s_i` with `s_i = +1` where the code has a 1 and `−1` where it
/// has a 0: the inner product of the f32 query with the code's sign vector.
/// "Asymmetric" because the query keeps full precision and only the stored
/// side is binary.
///
/// This is the scalar reference. Every faster kernel ([`crate::kernel`])
/// must agree with it.
///
/// Eight running sums, one per bit position, for the same reason as
/// [`crate::flat::dot`]: a single accumulator is one long dependency chain
/// that the compiler may not reorder, eight independent ones vectorise.
pub fn asym_score_scalar(q: &[f32], code: &[u8]) -> f32 {
    assert_eq!(code.len(), code_bytes(q.len()), "code and query disagree on the dimension");
    let mut acc = [0f32; 8];
    for (chunk, &byte) in q.chunks_exact(8).zip(code) {
        for i in 0..8 {
            let sign = if (byte >> i) & 1 == 1 { 1.0 } else { -1.0 };
            acc[i] += sign * chunk[i];
        }
    }
    acc.iter().sum()
}

/// Number of bit positions where two codes differ: `popcount(a xor b)`.
/// Eight bytes at a time, so each step is one `xor` and one `popcnt`/`cnt`.
pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    assert_eq!(a.len(), b.len(), "codes must have the same length");
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: u32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| (x ^ y).count_ones()).sum();
    let body: u32 = ca
        .zip(cb)
        .map(|(x, y)| {
            let x = u64::from_le_bytes(x.try_into().expect("chunk of 8"));
            let y = u64::from_le_bytes(y.try_into().expect("chunk of 8"));
            (x ^ y).count_ones()
        })
        .sum();
    body + tail
}

/// `Σ_i s_i · t_i` for two sign vectors, from their Hamming distance `h`:
/// the `D − h` positions that agree contribute +1 each and the `h` that
/// differ contribute −1, so the sum is `D − 2h`.
///
/// This is how a Hamming distance is turned back into an inner product. It is
/// a decreasing function of `h`, so ranking by it and ranking by `−h` give the
/// same order.
#[inline]
pub fn sign_agreement(h: u32, dim: usize) -> f32 {
    dim as f32 - 2.0 * h as f32
}

// ---------------------------------------------------------------------------
// 2. Per-vector scale and the estimator
// ---------------------------------------------------------------------------

/// `α′ = ‖r‖² / ‖r‖₁`: the default tier-1 scale.
///
/// **Where it comes from.** The code keeps only the sign vector `s` of `r`.
/// Model `r ≈ α·s` and choose `α` so that the estimate `α·⟨q, s⟩` is exact for
/// the query direction that matters most, `q ∥ r`. Then
/// `α·⟨r, s⟩ = ⟨r, r⟩`, and since `⟨r, s⟩ = Σ |r_i| = ‖r‖₁`, `α = ‖r‖²/‖r‖₁`.
///
/// **Why not `mean|r|`** ([`mean_abs`]). That is the `α` minimising the
/// *reconstruction* error `‖r − α·s‖²`. It is smaller than `α′` by the factor
/// `‖r‖₁² / (D·‖r‖²)`, which is `2/π ≈ 0.64` for Gaussian-like residuals. So
/// it under-estimates `⟨q, r⟩` by about 36% for the queries we care about
/// (those close to `x`). Inside one list that is a harmless monotone rescale,
/// but the estimator adds this term to the exact `⟨q, m⟩`, and candidates from
/// different lists have different `⟨q, m⟩`: shrinking only one of the two
/// terms mis-ranks across lists.
///
/// Sums are accumulated in f64, so the result is correctly rounded for any
/// realistic input. A zero residual (the vector *is* its anchor) has no
/// direction; its scale is 0 and the estimate degrades to exactly `⟨q, m⟩`,
/// which is then the true score. A residual containing NaN or infinity gives
/// NaN, so the caller can tell it from a zero residual.
pub fn alpha_prime(r: &[f32]) -> f32 {
    let (mut sq, mut abs) = (0f64, 0f64);
    for &x in r {
        sq += x as f64 * x as f64;
        abs += x.abs() as f64;
    }
    // `abs == 0.0`, not `abs > 0.0`: a NaN in `r` makes both sums NaN, and
    // the result must then be NaN (which `encode_tier1` refuses), not 0.
    if abs == 0.0 { 0.0 } else { (sq / abs) as f32 }
}

/// `‖r‖₁ / D`: the least-squares reconstruction scale (ablation row 4b).
pub fn mean_abs(r: &[f32]) -> f32 {
    let abs: f64 = r.iter().map(|x| x.abs() as f64).sum();
    (abs / r.len() as f64) as f32
}

/// The tier-1 estimate `reference_dot + scale · sign_dot`, where
/// `reference_dot = ⟨q, m⟩` and `sign_dot = Σ q_i s_i`.
///
/// One fused multiply-add: the SIMD float stage of [`crate::kernel`] is
/// bit-identical to this scalar one, and an FMA rounds once where `a*b + c`
/// rounds twice.
#[inline]
pub fn estimate(reference_dot: f32, scale: f32, sign_dot: f32) -> f32 {
    scale.mul_add(sign_dot, reference_dot)
}

// ---------------------------------------------------------------------------
// 3. Encoder variants (the ablation axes)
// ---------------------------------------------------------------------------

/// What is subtracted from `x` before taking signs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// Nothing: `sign(x)`. The Exa 2024 baseline.
    Zero,
    /// The mean of the whole collection: one vector for everything.
    GlobalMean,
    /// The mean of the vector's own list (the default).
    Anchor,
}

/// The per-vector number stored next to the sign bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// `‖r‖² / ‖r‖₁`: exact for `q ∥ r` (the default).
    AlphaPrime,
    /// `mean|r|`: least-squares reconstruction scale.
    MeanAbs,
    /// No per-vector scale: every vector uses the same constant, the mean
    /// `α′` of the collection. The constant is still needed so the residual
    /// term is in the same units as `⟨q, m⟩`; what this variant gives up is
    /// the *per-vector* information (2 bytes per vector).
    Constant,
}

/// What the stored bits are compared with at query time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryMode {
    /// The f32 query: `Σ q_i s_i` (asymmetric; the default).
    Float,
    /// The sign bits of `q` itself; score from the Hamming distance.
    SignRaw,
    /// The sign bits of `q − reference`, i.e. the query is binarised exactly
    /// like the stored vectors. With [`Reference::Anchor`] the query code is
    /// recomputed for every probed list.
    SignCentred,
}

/// One tier-1 encoding, as a point on four independent axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Encoder {
    pub reference: Reference,
    pub scale: Scale,
    /// Apply a seeded random rotation ([`Rotation`]) to the residual before
    /// taking signs, and to the query before scoring. With the anchor
    /// reference and the `α′` scale this is RaBitQ (see [`Rotation`]).
    pub rotate: bool,
    pub query: QueryMode,
}

impl Encoder {
    /// The default tier 1: sign of the residual against the list anchor,
    /// `α′` scale, no rotation, f32 query.
    pub const DEFAULT: Encoder =
        Encoder { reference: Reference::Anchor, scale: Scale::AlphaPrime, rotate: false, query: QueryMode::Float };

    /// The ablation rows: `(name, row label, encoder)`. Each is
    /// [`Encoder::DEFAULT`] with the named knobs changed.
    pub const PRESETS: [(&'static str, &'static str, Encoder); 10] = [
        ("raw", "1  sign(x), no scale", Encoder { reference: Reference::Zero, scale: Scale::Constant, ..Self::DEFAULT }),
        ("raw-scaled", "1b sign(x), α′", Encoder { reference: Reference::Zero, ..Self::DEFAULT }),
        ("global", "2  sign(x − global mean), α′", Encoder { reference: Reference::GlobalMean, ..Self::DEFAULT }),
        ("residual", "3  sign(x − anchor), α′ [default]", Self::DEFAULT),
        ("residual-meanabs", "4b residual, mean|r|", Encoder { scale: Scale::MeanAbs, ..Self::DEFAULT }),
        ("residual-noscale", "4c residual, no per-vector scale", Encoder { scale: Scale::Constant, ..Self::DEFAULT }),
        ("rabitq", "5  RaBitQ: residual + rotation", Encoder { rotate: true, ..Self::DEFAULT }),
        ("hamming", "6  Hamming, query = sign(q − anchor)", Encoder { query: QueryMode::SignCentred, ..Self::DEFAULT }),
        ("hamming-q0", "6b Hamming, query = sign(q)", Encoder { query: QueryMode::SignRaw, ..Self::DEFAULT }),
        (
            "hamming-raw",
            "6c Hamming, sign(x) vs sign(q)",
            Encoder { reference: Reference::Zero, scale: Scale::Constant, rotate: false, query: QueryMode::SignRaw },
        ),
    ];

    /// Look a preset up by name.
    pub fn from_name(name: &str) -> Option<Encoder> {
        Self::PRESETS.iter().find(|(n, _, _)| *n == name).map(|&(_, _, e)| e)
    }

    /// Can this encoder be used at dimension `dim`? Checked once, before any
    /// encoding work, so an unusable combination is a clear message up front
    /// rather than a panic halfway through a build or a sweep.
    pub fn validate(&self, dim: usize) -> Result<(), String> {
        if dim == 0 || !dim.is_multiple_of(8) {
            return Err(format!("sign codes need a dimension that is a positive multiple of 8, got {dim}"));
        }
        if self.rotate && !dim.is_power_of_two() {
            return Err(format!("the Hadamard rotation needs a power-of-two dimension, got {dim}"));
        }
        if self.rotate && self.query != QueryMode::Float {
            return Err("a rotated code with a binarised query is not implemented".to_string());
        }
        Ok(())
    }
}

/// Encode one (already centred, already rotated if applicable) residual:
/// write its sign bits to `code` and return its scale.
///
/// For [`Scale::Constant`] this returns `α′`; the caller averages those over
/// the collection to get the single constant.
///
/// Panics if the scale is not finite, i.e. if `r` contains NaN or infinity.
/// A non-finite scale would turn every score of this vector into NaN, and
/// the scan kernel and the heap disagree about where NaN sorts; refusing it
/// here keeps NaN out of the index altogether. A zero residual is fine: its
/// scale is 0, not 0/0 ([`alpha_prime`]).
pub fn encode_tier1(r: &[f32], scale: Scale, code: &mut [u8]) -> f32 {
    binarize(r, code);
    let scale = match scale {
        Scale::AlphaPrime | Scale::Constant => alpha_prime(r),
        Scale::MeanAbs => mean_abs(r),
    };
    assert!(scale.is_finite(), "tier-1 scale is not finite ({scale}): the residual contains NaN or infinity");
    scale
}

// ---------------------------------------------------------------------------
// 4. Random rotation (RaBitQ)
// ---------------------------------------------------------------------------

/// In-place fast Walsh–Hadamard transform, *unnormalised*: `v ← H·v` where
/// `H` is the `n × n` matrix of ±1 with `H[i][j] = (−1)^popcount(i & j)`.
///
/// `log2(n)` passes; pass `h` replaces each pair `(v[i], v[i+h])` by its sum
/// and difference. `n·log2(n)` additions in total (2,048 for n = 256) instead
/// of the `n²` (65,536) of a dense matrix product.
///
/// `H·H = n·I`, so `H/√n` is orthonormal and its own inverse.
pub fn fwht(v: &mut [f32]) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FWHT needs a power-of-two length, got {n}");
    let mut h = 1;
    while h < n {
        for block in v.chunks_exact_mut(2 * h) {
            let (lo, hi) = block.split_at_mut(h);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        h *= 2;
    }
}

/// A seeded pseudo-random rotation `R = (H/√D)·S₃ · (H/√D)·S₂ · (H/√D)·S₁`,
/// where each `S_k` is a diagonal matrix of random ±1.
///
/// Each factor is orthonormal, so `R` is: it preserves lengths and inner
/// products, `⟨Rq, Rr⟩ = ⟨q, r⟩`. It is not a uniformly random rotation, but
/// three rounds behave like one for this purpose (Andoni et al., "Practical
/// and Optimal LSH for Angular Distance", 2015), at `3·D·log2(D)` additions
/// instead of `D²` multiplications.
///
/// **How this gives RaBitQ** (Gao & Long, SIGMOD 2024). RaBitQ quantises the
/// unit residual `o = r/‖r‖` to the nearest vertex `ō` of a *randomly rotated*
/// hypercube `{±1/√D}^D` and estimates `⟨o, q⟩ ≈ ⟨ō, q⟩ / ⟨ō, o⟩`. In the
/// rotated frame (`r̃ = R·r`, `q̃ = R·q`) the vertex is `sign(r̃)/√D`, so
///
/// ```text
///   ⟨ō, q⟩ = Σ q̃_i s_i / √D            ⟨ō, o⟩ = ‖r̃‖₁ / (√D · ‖r‖)
///   ⟨q, r⟩ = ‖r‖ · ⟨o, q⟩ ≈ ‖r‖ · ⟨ō, q⟩ / ⟨ō, o⟩ = (‖r̃‖² / ‖r̃‖₁) · Σ q̃_i s_i
/// ```
///
/// (using `‖r̃‖ = ‖r‖`). That is exactly our `α′` estimator applied to the
/// rotated residual: RaBitQ's correction factor `1/⟨ō, o⟩` and our `α′` are
/// the same number. What the rotation adds is the *guarantee*: over a
/// **uniformly random** rotation the estimate is unbiased, with an error bound
/// that holds for every vector, however its energy is spread over the
/// coordinates. Both results are proven for uniform (Haar) rotations only.
/// The structured `R` used here is a cheaper stand-in, so for it they are an
/// empirical property (the unbiasedness test below passes), not a theorem.
///
/// **The query is rotated once, not once per list.** The original (Euclidean)
/// RaBitQ rotates `q − c` for each cluster centre `c`. For inner products we
/// split `⟨q, x⟩ = ⟨q, m⟩ + ⟨q, r⟩` first; the anchor term is computed exactly
/// in the original frame and the residual term needs only `R·q`, which does
/// not depend on the list.
#[derive(Debug, Clone)]
pub struct Rotation {
    dim: usize,
    /// `ROUNDS × dim` values, each `±1/√D`: the sign flip of a round with the
    /// transform's `1/√D` normalisation folded in.
    flips: Vec<f32>,
}

impl Rotation {
    /// Sign-flip + Hadamard rounds. One round leaves visible structure (every
    /// output is a ±1 combination of the inputs with a *fixed* pattern up to
    /// column signs); three is the usual choice.
    pub const ROUNDS: usize = 3;

    /// `dim` must be a power of two (256 is).
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(dim.is_power_of_two(), "the Hadamard rotation needs a power-of-two dimension, got {dim}");
        let mut rng = SplitMix64::new(seed);
        let norm = 1.0 / (dim as f32).sqrt();
        // One random bit per coordinate per round (the top bit of each draw).
        let flips = (0..Self::ROUNDS * dim).map(|_| if rng.next_u64() >> 63 == 1 { norm } else { -norm }).collect();
        Self { dim, flips }
    }

    /// `v ← R·v`, in place.
    pub fn apply(&self, v: &mut [f32]) {
        assert_eq!(v.len(), self.dim, "vector has the wrong dimension for this rotation");
        for flips in self.flips.chunks_exact(self.dim) {
            for (x, f) in v.iter_mut().zip(flips) {
                *x *= f;
            }
            fwht(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Tier 2: b-bit scalar quantisation, b ∈ {4, 5, 6, 8}
// ---------------------------------------------------------------------------

/// Bit widths tier 2 supports. Indexes are built with 6 (`build-index`'s
/// default), the smallest width that passes the ceiling test on MS MARCO.
pub const TIER2_BITS: [u8; 4] = [4, 5, 6, 8];

/// Highest code of a `bits`-wide grid, `2^bits − 1`, as the f32 the range
/// arithmetic needs. Panics on an unsupported width.
fn tier2_max_code(bits: u8) -> f32 {
    assert!(TIER2_BITS.contains(&bits), "tier-2 bit width must be one of {TIER2_BITS:?}, got {bits}");
    ((1u32 << bits) - 1) as f32
}

/// Size of one tier-2 record: `[lo: f16][hi: f16][ceil(dim·bits / 8) bytes of
/// codes]`. At D = 256: 132, 164, 196 and 260 bytes for 4, 5, 6 and 8 bits.
///
/// **Code packing.** The codes form one little-endian bit stream with no
/// gaps: code `i` occupies stream bits `i·bits .. (i+1)·bits`, lowest bit
/// first, and stream bit `k` is bit `k % 8` of payload byte `k / 8`. For 4
/// bits that puts dimension `2j` in the low nibble of byte `j` and `2j+1` in
/// the high nibble; for 8 bits it is one byte per dimension; for 5 and 6 a
/// code may straddle two bytes. If `dim·bits` is not a multiple of 8, the
/// unused top bits of the last byte are zero.
pub fn tier2_record_bytes(dim: usize, bits: u8) -> usize {
    tier2_max_code(bits); // validates `bits`
    assert!(dim > 0, "dim must be at least 1");
    4 + (dim * bits as usize).div_ceil(8)
}

/// Reads the codes of a record's payload back out of the bit stream, one
/// `bits`-wide value per call.
///
/// `acc` holds stream bits that have been loaded but not yet consumed, lowest
/// first; `have` says how many. When fewer than `bits` are left, one more
/// byte is placed above them. `acc` never holds more than 7 + 8 bits.
pub(crate) struct CodeReader<'a> {
    bytes: std::slice::Iter<'a, u8>,
    acc: u32,
    have: u32,
    bits: u32,
}

impl<'a> CodeReader<'a> {
    pub(crate) fn new(payload: &'a [u8], bits: u8) -> Self {
        Self { bytes: payload.iter(), acc: 0, have: 0, bits: bits as u32 }
    }
}

impl Iterator for CodeReader<'_> {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.have < self.bits {
            self.acc |= (*self.bytes.next()? as u32) << self.have;
            self.have += 8;
        }
        let code = self.acc & ((1 << self.bits) - 1);
        self.acc >>= self.bits;
        self.have -= self.bits;
        Some(code as u8)
    }
}

/// The next f16 above `h` (towards +∞). For finite inputs only.
///
/// f16 bit patterns are sign-magnitude, so for a positive value the next
/// larger one is `bits + 1`; for a negative value moving up means a smaller
/// magnitude, `bits − 1`; and both zeros step up to the smallest positive
/// subnormal.
fn f16_next_up(h: f16) -> f16 {
    let bits = h.to_bits();
    if bits & 0x7FFF == 0 {
        f16::from_bits(0x0001)
    } else if bits & 0x8000 == 0 {
        f16::from_bits(bits + 1)
    } else {
        f16::from_bits(bits - 1)
    }
}

/// Largest f16 that is `≤ x`, and smallest f16 that is `≥ x`.
///
/// `f16::from_f32` rounds to *nearest*, which may land on either side. The
/// grid's end points must enclose every value of the vector, otherwise the
/// extreme coordinates fall outside the grid and their error is no longer
/// bounded by half a step. So round the minimum down and the maximum up.
///
/// f16 stops at ±65504. A value beyond that would round to ±infinity and
/// make the range (and every score computed from it) infinite or NaN, so the
/// result is clamped to the largest finite f16. Such a coordinate is then
/// outside the grid and is clipped to its end; unit-norm embeddings are
/// nowhere near this.
fn f16_floor(x: f32) -> f16 {
    // Rounding down is rounding up mirrored through zero.
    -f16_ceil(-x)
}

fn f16_ceil(x: f32) -> f16 {
    let h = f16::from_f32(x);
    if !h.is_finite() {
        return if x > 0.0 { f16::MAX } else { f16::MIN };
    }
    if h.to_f32() < x { f16_next_up(h) } else { h }
}

/// `(lo, step)` of a record: the value of code 0 and the spacing of the grid.
/// Both the encoder and the scorer derive them from the *stored* f16 end
/// points with this one function, so they agree to the bit.
#[inline]
pub fn tier2_range(rec: &[u8], bits: u8) -> (f32, f32) {
    let lo = f16::from_le_bytes([rec[0], rec[1]]).to_f32();
    let hi = f16::from_le_bytes([rec[2], rec[3]]).to_f32();
    debug_assert!(lo.is_finite() && hi.is_finite(), "tier-2 record has a non-finite range");
    (lo, (hi - lo) / tier2_max_code(bits))
}

/// Encode `v` as a tier-2 record of `bits` bits per dimension.
///
/// The grid has `2^bits` levels `lo + step·c`, with `lo ≤ min(v)` and
/// `lo + (2^bits − 1)·step ≥ max(v)`; each coordinate goes to its nearest
/// level. So the error per coordinate is at most `step / 2`, and one more bit
/// halves it. The range is *per vector* (4 bytes of overhead) rather than
/// global: a vector with a small range gets a proportionally finer grid.
pub fn tier2_encode(v: &[f32], bits: u8, rec: &mut [u8]) {
    assert_eq!(rec.len(), tier2_record_bytes(v.len(), bits), "tier-2 record has the wrong size");
    debug_assert!(v.iter().all(|x| x.is_finite()), "tier 2 cannot encode NaN or infinity");
    let min = v.iter().copied().fold(f32::INFINITY, f32::min);
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    rec[0..2].copy_from_slice(&f16_floor(min).to_le_bytes());
    rec[2..4].copy_from_slice(&f16_ceil(max).to_le_bytes());
    let (lo, step) = tier2_range(rec, bits);
    let max_code = tier2_max_code(bits);

    // A constant vector has step 0: every code is 0 and decodes to `lo`.
    let inv_step = if step > 0.0 { 1.0 / step } else { 0.0 };

    // Write the codes as one bit stream (layout: `tier2_record_bytes`). `acc`
    // collects bits, lowest first; every full byte is flushed to the payload.
    let payload = &mut rec[4..];
    payload.fill(0);
    let (mut acc, mut have, mut at) = (0u32, 0u32, 0usize);
    for &x in v {
        let code = ((x - lo) * inv_step).round().clamp(0.0, max_code) as u32;
        acc |= code << have;
        have += bits as u32;
        while have >= 8 {
            payload[at] = acc as u8;
            at += 1;
            acc >>= 8;
            have -= 8;
        }
    }
    if have > 0 {
        payload[at] = acc as u8; // the last, partly filled byte
    }
}

/// Reconstruct the vector a record stands for: `out_i = lo + step·code_i`.
/// Only tests and diagnostics need this; scoring never decodes.
pub fn tier2_decode(rec: &[u8], bits: u8, out: &mut [f32]) {
    assert_eq!(rec.len(), tier2_record_bytes(out.len(), bits), "tier-2 record has the wrong size");
    let (lo, step) = tier2_range(rec, bits);
    for (o, code) in out.iter_mut().zip(CodeReader::new(&rec[4..], bits)) {
        *o = lo + step * code as f32;
    }
}

/// Independent running sums in the tier-2 score: dimension `i` is added to
/// sum `i % 16`. Sixteen because that is four SIMD registers of four f32
/// lanes ([`crate::tier2`]), and a fixed number here is what lets the scalar
/// and the SIMD scorer do the same additions in the same order.
pub const TIER2_CHAINS: usize = 16;

/// `⟨q, decode(rec)⟩` without decoding:
///
/// ```text
///   Σ_i q_i·(lo + step·c_i) = lo·Σ_i q_i + step·Σ_i q_i·c_i
/// ```
///
/// `q_sum = Σ q_i` depends only on the query, so it is computed once per
/// query and passed in. What is left per record is one integer-weighted sum
/// over the payload and two multiplies: no per-vector table, no
/// reconstruction buffer. The same formula for every bit width; only the
/// code reader and the grid's top code change.
///
/// **This is the scalar reference, and its order of operations is part of
/// the definition.** Floating-point addition is not associative, so
/// "the same sum" in another order is another f32. The order is fixed as:
///
/// ```text
///   acc[i % 16] = fma(q_i, c_i, acc[i % 16])            for i = 0, 1, …, D−1
///   lane_l      = (acc[l] + acc[4+l]) + (acc[8+l] + acc[12+l])       l = 0..4
///   sum         = (lane_0 + lane_1) + (lane_2 + lane_3)
///   score       = lo·q_sum + step·sum
/// ```
///
/// (`tier2_accumulate`, `tier2_finish`). The SIMD scorer in
/// [`crate::tier2`] does exactly these operations, sixteen dimensions per
/// step, and is tested against this function with `==`.
pub fn tier2_score(q: &[f32], q_sum: f32, bits: u8, rec: &[u8]) -> f32 {
    assert_eq!(rec.len(), tier2_record_bytes(q.len(), bits), "tier-2 record has the wrong size");
    let mut acc = [0f32; TIER2_CHAINS];
    tier2_accumulate(q, &rec[4..], bits, 0, &mut acc);
    tier2_finish(&acc, q_sum, bits, rec)
}

/// The first line of [`tier2_score`]'s definition for dimensions `from..D`:
/// `acc[i % 16] = fma(q_i, c_i, acc[i % 16])`, one dimension at a time.
///
/// `from` must be a multiple of 16. Code `from` then starts on a byte
/// boundary (`from·bits` is a multiple of 8), so the reader can start there.
/// The SIMD scorer calls this with `from` = the dimensions it has already
/// done, for the last `D % 16` dimensions that do not fill a register.
///
/// A fused multiply-add because the SIMD scorer uses one (it is one
/// instruction there instead of two), and IEEE 754 defines its result
/// exactly, so both produce the same bits. `c_i ≤ 255` is exact in f32.
pub(crate) fn tier2_accumulate(q: &[f32], payload: &[u8], bits: u8, from: usize, acc: &mut [f32; TIER2_CHAINS]) {
    debug_assert!(from.is_multiple_of(TIER2_CHAINS) && from <= q.len());
    let codes = CodeReader::new(&payload[from * bits as usize / 8..], bits);
    for (i, (&x, code)) in q[from..].iter().zip(codes).enumerate() {
        // `from` is a multiple of 16, so `i % 16` is the dimension's chain.
        let chain = &mut acc[i % TIER2_CHAINS];
        *chain = x.mul_add(code as f32, *chain);
    }
}

/// The last three lines of [`tier2_score`]'s definition: fold the sixteen
/// sums into one and apply the record's range. Shared by the scalar and the
/// SIMD scorer, so this part of the arithmetic cannot differ between them.
#[inline]
pub(crate) fn tier2_finish(acc: &[f32; TIER2_CHAINS], q_sum: f32, bits: u8, rec: &[u8]) -> f32 {
    let (lo, step) = tier2_range(rec, bits);
    let lane = |l: usize| (acc[l] + acc[4 + l]) + (acc[8 + l] + acc[12 + l]);
    lo * q_sum + step * ((lane(0) + lane(1)) + (lane(2) + lane(3)))
}

/// The tier-2 score in its earlier order of additions: four running sums
/// used round-robin, a separate multiply and add. The same formula as
/// [`tier2_score`], so the two differ by float rounding only (a few units in
/// the last place of the score).
///
/// Nothing on the query path calls this. It is the "before" row of
/// `kernelbench tier2`, and `bench ivft` uses it to check that the current
/// order of additions changes no ranking.
pub fn tier2_score_b4(q: &[f32], q_sum: f32, bits: u8, rec: &[u8]) -> f32 {
    assert_eq!(rec.len(), tier2_record_bytes(q.len(), bits), "tier-2 record has the wrong size");
    let (lo, step) = tier2_range(rec, bits);
    let mut acc = [0f32; 4];
    for (i, (&x, code)) in q.iter().zip(CodeReader::new(&rec[4..], bits)).enumerate() {
        acc[i & 3] += x * code as f32;
    }
    lo * q_sum + step * ((acc[0] + acc[1]) + (acc[2] + acc[3]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat::dot;
    use proptest::prelude::*;

    /// A vector of `dim` values in [-1, 1), from a seed.
    fn random_vec(dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..dim).map(|_| rng.next_f32_signed()).collect()
    }

    /// proptest strategy: a vector of exactly `dim` values in [-1, 1].
    fn vec_of(dim: usize) -> impl Strategy<Value = Vec<f32>> {
        proptest::collection::vec(-1f32..=1.0, dim)
    }

    // --- sign bits ---------------------------------------------------------

    #[test]
    fn packing_is_lsb_first() {
        // Only dimensions 0, 9 and 23 are positive.
        let mut v = [-1.0f32; 24];
        (v[0], v[9], v[23]) = (0.5, 2.0, 1e-9);
        let mut code = [0u8; 3];
        binarize(&v, &mut code);
        // dim 0 -> byte 0 bit 0; dim 9 -> byte 1 bit 1; dim 23 -> byte 2 bit 7.
        assert_eq!(code, [0b0000_0001, 0b0000_0010, 0b1000_0000]);
        // Zero and negative zero count as "not positive".
        let mut code = [0xFFu8; 1];
        binarize(&[0.0, -0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0], &mut code);
        assert_eq!(code, [0]);
    }

    proptest! {
        /// Round trip: unpacking with `bit` gives back exactly `v_i > 0`.
        #[test]
        fn packing_round_trips(v in vec_of(64)) {
            let mut code = [0u8; 8];
            binarize(&v, &mut code);
            for (i, &x) in v.iter().enumerate() {
                prop_assert_eq!(bit(&code, i), x > 0.0);
            }
        }

        /// The 8-accumulator estimator equals its one-line definition
        /// `Σ q_i · (2·b_i − 1)`, for arbitrary bit patterns.
        #[test]
        fn scalar_estimator_equals_its_definition(q in vec_of(256), code in proptest::collection::vec(any::<u8>(), 32)) {
            let want: f64 = (0..256).map(|i| q[i] as f64 * if bit(&code, i) { 1.0 } else { -1.0 }).sum();
            let got = asym_score_scalar(&q, &code) as f64;
            // 256 terms of magnitude <= 1 in f32: rounding error is ~1e-5.
            prop_assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
        }

        /// The Hamming route and the float route are the same sum when the
        /// query is itself a ±1 vector: `Σ s_i t_i = D − 2·hamming(s, t)`.
        #[test]
        fn hamming_matches_the_estimator_on_sign_queries(
            a in proptest::collection::vec(any::<u8>(), 32),
            b in proptest::collection::vec(any::<u8>(), 32),
        ) {
            let signs_of_a: Vec<f32> = (0..256).map(|i| if bit(&a, i) { 1.0 } else { -1.0 }).collect();
            let h = hamming(&a, &b);
            // Small integers: exact in f32, so compare with ==.
            prop_assert_eq!(asym_score_scalar(&signs_of_a, &b), sign_agreement(h, 256));
            // Symmetric, and equal to a bit-by-bit count.
            prop_assert_eq!(h, hamming(&b, &a));
            prop_assert_eq!(h as usize, (0..256).filter(|&i| bit(&a, i) != bit(&b, i)).count());
        }
    }

    #[test]
    fn hamming_identity_on_equal_and_opposite_codes() {
        let x = random_vec(256, 1);
        let mut code = [0u8; 32];
        binarize(&x, &mut code);
        // Equal codes: distance 0, full agreement D.
        assert_eq!(hamming(&code, &code), 0);
        assert_eq!(sign_agreement(0, 256), 256.0);
        // Every bit flipped: distance D, agreement −D.
        let flipped: Vec<u8> = code.iter().map(|b| !b).collect();
        assert_eq!(hamming(&code, &flipped), 256);
        assert_eq!(sign_agreement(256, 256), -256.0);
        // A length that is not a multiple of 8 bytes exercises the tail.
        assert_eq!(hamming(&[0xFF, 0x0F, 0x01], &[0x00, 0x00, 0x00]), 13);
    }

    // --- scales ------------------------------------------------------------

    proptest! {
        /// The defining property of α′: for a query parallel to the residual
        /// the estimate of ⟨q, r⟩ is exact, whatever the length or sign of q.
        #[test]
        fn alpha_prime_is_exact_for_queries_parallel_to_r(r in vec_of(256), t in -3f32..3.0) {
            let norm = dot(&r, &r).sqrt();
            prop_assume!(norm > 1e-3);
            let mut code = [0u8; 32];
            let alpha = encode_tier1(&r, Scale::AlphaPrime, &mut code);

            // q = r/‖r‖: the true inner product is ‖r‖.
            let unit: Vec<f32> = r.iter().map(|x| x / norm).collect();
            let est = estimate(0.0, alpha, asym_score_scalar(&unit, &code));
            prop_assert!((est - norm).abs() < 1e-4 * norm.max(1.0), "unit query: est {est}, true {norm}");

            // q = t·r for any t (negative too): the true inner product is t·‖r‖².
            let q: Vec<f32> = r.iter().map(|x| t * x).collect();
            let truth = t * norm * norm;
            let est = estimate(0.0, alpha, asym_score_scalar(&q, &code));
            prop_assert!((est - truth).abs() < 1e-4 * truth.abs().max(1.0), "q = {t}·r: est {est}, true {truth}");
        }

        /// mean|r| is never larger than α′ (Cauchy–Schwarz: ‖r‖₁² ≤ D·‖r‖²),
        /// so the least-squares scale always shrinks the parallel estimate.
        #[test]
        fn mean_abs_never_exceeds_alpha_prime(r in vec_of(64)) {
            prop_assert!(mean_abs(&r) <= alpha_prime(&r) * (1.0 + 1e-5) + 1e-12);
        }
    }

    #[test]
    fn mean_abs_shrinks_gaussian_residuals_by_two_over_pi() {
        // Sum of 12 uniforms is close to Gaussian. For a Gaussian residual
        // mean|r| / α′ = ‖r‖₁² / (D·‖r‖²) -> (E|z|)² / E[z²] = 2/π.
        let mut rng = SplitMix64::new(3);
        let r: Vec<f32> = (0..4096).map(|_| (0..12).map(|_| rng.next_f32_signed()).sum()).collect();
        let ratio = mean_abs(&r) / alpha_prime(&r);
        assert!((ratio - 2.0 / std::f32::consts::PI).abs() < 0.02, "ratio {ratio}");
    }

    #[test]
    fn zero_residual_has_zero_scale() {
        let mut code = [0xFFu8; 4];
        assert_eq!(encode_tier1(&[0.0; 32], Scale::AlphaPrime, &mut code), 0.0);
        assert_eq!(code, [0; 4]);
        // The estimate is then exactly the reference term.
        assert_eq!(estimate(0.25, 0.0, asym_score_scalar(&[0.5; 32], &code)), 0.25);
    }

    #[test]
    fn non_finite_residuals_are_refused_at_encode_time() {
        // NaN, ±∞ anywhere in the residual, for both scale formulas.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for scale in [Scale::AlphaPrime, Scale::MeanAbs, Scale::Constant] {
                let mut r = [0.25f32; 32];
                r[17] = bad;
                let refused = std::panic::catch_unwind(|| encode_tier1(&r, scale, &mut [0u8; 4])).is_err();
                assert!(refused, "{bad} with {scale:?} was accepted");
            }
        }
        // `alpha_prime` itself reports them as NaN, not as a zero scale.
        assert!(alpha_prime(&[1.0, f32::NAN]).is_nan() && alpha_prime(&[1.0, f32::INFINITY]).is_nan());
        assert_eq!(alpha_prime(&[0.0, -0.0]), 0.0);
        // The extremes of finite f32 are accepted (sums are in f64).
        let mut code = [0u8; 4];
        assert!(encode_tier1(&[f32::MAX; 32], Scale::AlphaPrime, &mut code).is_finite());
        assert!(encode_tier1(&[f32::MIN_POSITIVE; 32], Scale::AlphaPrime, &mut code).is_finite());
    }

    #[test]
    #[should_panic(expected = "tier-1 scale is not finite")]
    fn a_nan_residual_names_the_problem() {
        encode_tier1(&[f32::NAN; 32], Scale::AlphaPrime, &mut [0u8; 4]);
    }

    #[test]
    fn presets_are_named_and_distinct() {
        assert_eq!(Encoder::from_name("residual"), Some(Encoder::DEFAULT));
        assert_eq!(Encoder::from_name("rabitq"), Some(Encoder { rotate: true, ..Encoder::DEFAULT }));
        assert_eq!(Encoder::from_name("nope"), None);
        for (i, a) in Encoder::PRESETS.iter().enumerate() {
            for b in &Encoder::PRESETS[i + 1..] {
                assert!(a.0 != b.0 && a.2 != b.2, "{} and {} collide", a.0, b.0);
            }
        }
    }

    // --- rotation ----------------------------------------------------------

    #[test]
    fn fwht_matches_the_matrix_definition() {
        // H[i][j] = (−1)^popcount(i & j), applied the slow way.
        let v = random_vec(8, 4);
        let mut fast = v.clone();
        fwht(&mut fast);
        for (i, &got) in fast.iter().enumerate() {
            let slow: f32 = (0..8usize).map(|j| if (i & j).count_ones() % 2 == 0 { v[j] } else { -v[j] }).sum();
            assert!((got - slow).abs() < 1e-5, "row {i}: {got} vs {slow}");
        }
    }

    proptest! {
        /// H/√n is orthonormal: it preserves the norm, and applying it twice
        /// gives the input back (H·H = n·I).
        #[test]
        fn fwht_is_orthonormal_up_to_scale(v in vec_of(256)) {
            let n = 256f32;
            let mut w = v.clone();
            fwht(&mut w);
            let (before, after) = (dot(&v, &v), dot(&w, &w) / n);
            prop_assert!((before - after).abs() < 1e-3 * before.max(1.0), "norm² {before} -> {after}");
            fwht(&mut w);
            for (x, y) in v.iter().zip(&w) {
                prop_assert!((x - y / n).abs() < 1e-4);
            }
        }

        /// The full rotation preserves inner products, so rotating both the
        /// residual and the query changes nothing about the true score.
        #[test]
        fn rotation_preserves_inner_products(a in vec_of(256), b in vec_of(256), seed in any::<u64>()) {
            let rot = Rotation::new(256, seed);
            let (mut ra, mut rb) = (a.clone(), b.clone());
            rot.apply(&mut ra);
            rot.apply(&mut rb);
            prop_assert!((dot(&a, &b) - dot(&ra, &rb)).abs() < 1e-3);
            prop_assert!((dot(&a, &a) - dot(&ra, &ra)).abs() < 1e-3 * dot(&a, &a).max(1.0));
        }
    }

    #[test]
    fn rotation_is_seeded() {
        let v = random_vec(64, 5);
        let rotated = |seed| {
            let mut w = v.clone();
            Rotation::new(64, seed).apply(&mut w);
            w
        };
        assert_eq!(rotated(1), rotated(1));
        assert_ne!(rotated(1), rotated(2));
    }

    /// The α′ form used in the code is RaBitQ's estimator as the paper writes
    /// it: `⟨q, r⟩ ≈ ‖r‖ · ⟨ō, q⟩ / ⟨ō, o⟩` with `ō = sign(R·r)/√D`.
    #[test]
    fn rabitq_paper_form_equals_alpha_prime_form() {
        let dim = 256;
        let (r, q) = (random_vec(dim, 6), random_vec(dim, 7));
        let rot = Rotation::new(dim, 8);
        let (mut r_rot, mut q_rot) = (r.clone(), q.clone());
        rot.apply(&mut r_rot);
        rot.apply(&mut q_rot);
        let mut code = vec![0u8; 32];
        let alpha = encode_tier1(&r_rot, Scale::AlphaPrime, &mut code);
        let ours = estimate(0.0, alpha, asym_score_scalar(&q_rot, &code));

        // Paper form, in f64, in the rotated frame.
        let sqrt_d = (dim as f64).sqrt();
        let norm_r = r.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
        let o_bar: Vec<f64> = (0..dim).map(|i| (if bit(&code, i) { 1.0 } else { -1.0 }) / sqrt_d).collect();
        let obar_q: f64 = o_bar.iter().zip(&q_rot).map(|(a, &b)| a * b as f64).sum();
        let obar_o: f64 = o_bar.iter().zip(&r_rot).map(|(a, &b)| a * b as f64 / norm_r).sum();
        let paper = norm_r * obar_q / obar_o;
        assert!((ours as f64 - paper).abs() < 1e-4, "ours {ours}, paper {paper}");
        // ⟨ō, o⟩ concentrates around 0.8 in high dimension (RaBitQ, §3.2).
        assert!((0.7..0.9).contains(&obar_o), "⟨ō, o⟩ = {obar_o}");
    }

    /// RaBitQ's headline property, checked statistically: for one fixed pair
    /// `(q, r)`, the estimate averaged over many random rotations converges to
    /// the true inner product. Seeds are fixed, so the test is deterministic.
    #[test]
    fn rabitq_estimator_is_unbiased_over_rotations() {
        let dim = 256;
        let seeds = 4000u64;
        // A deliberately awkward residual: 90% of its energy sits in 8
        // coordinates. Without a rotation the sign code of such a vector is a
        // poor description of it.
        let mut r = random_vec(dim, 9);
        for x in r.iter_mut().skip(8) {
            *x *= 0.1;
        }
        // The query is correlated with r, as a near neighbour's would be.
        let noise = random_vec(dim, 10);
        let q: Vec<f32> = r.iter().zip(&noise).map(|(a, b)| 0.3 * a + 0.2 * b).collect();
        let truth = dot(&q, &r) as f64;

        let mut code = vec![0u8; 32];
        let (mut sum, mut sum_sq) = (0f64, 0f64);
        for seed in 0..seeds {
            let rot = Rotation::new(dim, seed);
            let (mut r_rot, mut q_rot) = (r.clone(), q.clone());
            rot.apply(&mut r_rot);
            rot.apply(&mut q_rot);
            let alpha = encode_tier1(&r_rot, Scale::AlphaPrime, &mut code);
            let est = estimate(0.0, alpha, asym_score_scalar(&q_rot, &code)) as f64;
            sum += est;
            sum_sq += est * est;
        }
        let mean = sum / seeds as f64;
        let std = (sum_sq / seeds as f64 - mean * mean).sqrt();
        let std_err = std / (seeds as f64).sqrt();
        // Individual estimates do scatter (one bit per dimension) ...
        assert!(std > 1e-3, "std {std}");
        // ... but their mean is the truth, within a 4-standard-error interval.
        assert!(
            (mean - truth).abs() < 4.0 * std_err,
            "mean {mean:.5} vs truth {truth:.5}: off by {:.2} standard errors (std {std:.5})",
            (mean - truth).abs() / std_err
        );
    }

    // --- encoder validation --------------------------------------------------

    #[test]
    fn encoder_validation_names_the_problem() {
        let rabitq = Encoder::from_name("rabitq").unwrap();
        assert!(rabitq.validate(256).is_ok());
        // 24 is a multiple of 8 but not a power of two: fine without the
        // rotation, refused with it.
        assert!(Encoder::DEFAULT.validate(24).is_ok());
        assert!(rabitq.validate(24).unwrap_err().contains("power-of-two"));
        assert!(Encoder::DEFAULT.validate(20).unwrap_err().contains("multiple of 8"));
        let rotated_hamming = Encoder { rotate: true, query: QueryMode::SignRaw, ..Encoder::DEFAULT };
        assert!(rotated_hamming.validate(256).unwrap_err().contains("not implemented"));
    }

    // --- tier 2 ------------------------------------------------------------

    #[test]
    fn tier2_record_sizes_at_256_dims() {
        let sizes: Vec<usize> = TIER2_BITS.iter().map(|&b| tier2_record_bytes(256, b)).collect();
        assert_eq!(sizes, [132, 164, 196, 260]);
        // A bit count that does not fill the last byte rounds up.
        assert_eq!(tier2_record_bytes(3, 5), 4 + 2);
    }

    #[test]
    #[should_panic(expected = "bit width")]
    fn tier2_rejects_unsupported_bit_widths() {
        tier2_record_bytes(256, 7);
    }

    #[test]
    fn f16_floor_and_ceil_enclose_the_value() {
        for &x in &[0.1f32, -0.1, 0.0, 1.0, -1.0, 0.333_333, -0.777_777, 1e-6, -1e-6, 3.0e-5] {
            let (lo, hi) = (f16_floor(x).to_f32(), f16_ceil(x).to_f32());
            assert!(lo <= x && x <= hi, "{lo} <= {x} <= {hi}");
            // Tight: at most one f16 step apart, and equal when x is an f16.
            assert!(f16_next_up(f16_floor(x)).to_f32() >= hi);
            if f16::from_f32(x).to_f32() == x {
                assert_eq!(lo, hi);
            }
        }
        // Beyond f16's range (±65504) the result is the largest finite f16,
        // never infinity.
        assert_eq!(f16_ceil(1e6), f16::MAX);
        assert_eq!(f16_floor(-1e6), f16::MIN);
        assert_eq!(f16_ceil(-1e6), f16::MIN);
    }

    #[test]
    fn tier2_range_stays_finite_for_huge_values() {
        // 1e6 does not fit in f16. The range is clamped, the value clipped
        // to the top of the grid, and scores stay finite.
        let v = [1e6f32, -1e6, 0.0, 1.0];
        for bits in TIER2_BITS {
            let mut rec = vec![0u8; tier2_record_bytes(4, bits)];
            tier2_encode(&v, bits, &mut rec);
            let (lo, step) = tier2_range(&rec, bits);
            assert!(lo.is_finite() && step.is_finite() && step > 0.0);
            assert!(tier2_score(&[1.0, 1.0, 1.0, 1.0], 4.0, bits, &rec).is_finite());
        }
    }

    #[test]
    fn tier2_bit_stream_layout() {
        // Values that sit exactly on the grid: with lo = 0 and hi = 2^b − 1
        // the step is 1 and each value is its own code.
        // 4 bits: dimension 2j in the low nibble of byte j, 2j+1 in the high.
        let mut rec = vec![0u8; tier2_record_bytes(4, 4)];
        tier2_encode(&[0.0, 15.0, 3.0, 10.0], 4, &mut rec);
        assert_eq!(&rec[4..], &[0xF0, 0xA3]);
        // 8 bits: one byte per dimension.
        let mut rec = vec![0u8; tier2_record_bytes(4, 8)];
        tier2_encode(&[0.0, 255.0, 7.0, 128.0], 8, &mut rec);
        assert_eq!(&rec[4..], &[0, 255, 7, 128]);
        // 5 bits, codes 0, 31, 1, 30: stream bits 5..10 are ones (code 1),
        // bit 10 is code 2's low bit, bits 16..20 are code 3's four high bits.
        //   byte 0 = bits 0..8   = 1110_0000
        //   byte 1 = bits 8..16  = 0000_0111
        //   byte 2 = bits 16..24 = 0000_1111 (top 4 bits unused: 20 bits in all)
        let mut rec = vec![0u8; tier2_record_bytes(4, 5)];
        tier2_encode(&[0.0, 31.0, 1.0, 30.0], 5, &mut rec);
        assert_eq!(&rec[4..], &[0b1110_0000, 0b0000_0111, 0b0000_1111]);
        let mut back = [0f32; 4];
        tier2_decode(&rec, 5, &mut back);
        assert_eq!(back, [0.0, 31.0, 1.0, 30.0]);
        // 6 bits, codes 63, 0, 63, 1: bits 0..6 and 12..18 are ones, bit 18 is
        // code 3's low bit.
        let mut rec = vec![0u8; tier2_record_bytes(4, 6)];
        tier2_encode(&[63.0, 0.0, 63.0, 1.0], 6, &mut rec);
        assert_eq!(&rec[4..], &[0b0011_1111, 0b1111_0000, 0b0000_0111]);
    }

    /// proptest strategy: one of the supported tier-2 bit widths.
    fn any_bits() -> impl Strategy<Value = u8> {
        proptest::sample::select(TIER2_BITS.to_vec())
    }

    proptest! {
        /// Every coordinate decodes to within half a grid step of its value,
        /// at every bit width.
        #[test]
        fn tier2_error_is_at_most_half_a_step(v in vec_of(256), shrink in 0.001f32..1.0, bits in any_bits()) {
            // `shrink` varies the range, so narrow vectors are covered too.
            let v: Vec<f32> = v.iter().map(|x| x * shrink).collect();
            let mut rec = vec![0u8; tier2_record_bytes(256, bits)];
            tier2_encode(&v, bits, &mut rec);
            let mut back = vec![0f32; 256];
            tier2_decode(&rec, bits, &mut back);
            let (_, step) = tier2_range(&rec, bits);
            for (x, y) in v.iter().zip(&back) {
                // Tolerance for the f32 arithmetic of encode and decode
                // (which matters more as the step gets small).
                prop_assert!((x - y).abs() <= step * 0.5 * (1.0 + 1e-3) + 1e-6, "{x} -> {y}, step {step}");
            }
        }

        /// Decode-free scoring equals decoding and taking the dot product.
        #[test]
        fn tier2_score_matches_decode_then_dot(v in vec_of(256), q in vec_of(256), bits in any_bits()) {
            let mut rec = vec![0u8; tier2_record_bytes(256, bits)];
            tier2_encode(&v, bits, &mut rec);
            let mut back = vec![0f32; 256];
            tier2_decode(&rec, bits, &mut back);
            let q_sum: f32 = q.iter().sum();
            let (got, want) = (tier2_score(&q, q_sum, bits, &rec), dot(&back, &q));
            prop_assert!((got - want).abs() < 1e-3, "{bits} bits: got {got}, want {want}");
            // The B4 order of additions is the same number up to rounding.
            // |score| ≤ 256 here; 1e-4 is about 4 ulp at that size and far
            // more at the usual one.
            let b4 = tier2_score_b4(&q, q_sum, bits, &rec);
            prop_assert!((got - b4).abs() <= 1e-4, "{bits} bits: got {got}, B4 order {b4}");
        }

        /// One more bit roughly halves the step: the grid of the same vector
        /// at b+1 bits is (2^b − 1)/(2^(b+1) − 1) as wide per level.
        #[test]
        fn tier2_step_shrinks_with_bits(v in vec_of(64)) {
            let step = |bits: u8| {
                let mut rec = vec![0u8; tier2_record_bytes(64, bits)];
                tier2_encode(&v, bits, &mut rec);
                tier2_range(&rec, bits).1
            };
            prop_assert!(step(4) >= step(5) && step(5) >= step(6) && step(6) >= step(8));
            prop_assert!((step(4) * 15.0 - step(8) * 255.0).abs() <= 1e-4 * step(4) * 15.0 + 1e-12);
        }
    }

    #[test]
    fn tier2_handles_constant_vectors() {
        for bits in TIER2_BITS {
            // Zero range: every code is 0 and it decodes to the constant.
            let mut rec = vec![0xFFu8; tier2_record_bytes(8, bits)];
            let mut back = [0f32; 8];
            tier2_encode(&[0.25; 8], bits, &mut rec);
            assert!(rec[4..].iter().all(|&b| b == 0));
            tier2_decode(&rec, bits, &mut back);
            assert_eq!(back, [0.25; 8]);
        }
    }
}
