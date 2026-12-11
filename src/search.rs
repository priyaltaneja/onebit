//! The coded search path: milestones B2 and B4 of PLAN.md (§2.2, §2.5).
//!
//! [`crate::ivf`] decides *which list* each vector lives in. This file decides
//! *what is stored* for it ([`Codes`]) and how a query is answered from that
//! ([`Searcher`], with every buffer in a per-worker [`Scratch`]):
//!
//! ```text
//!   route          score all centroids, partial-select and sort the
//!                  budget's cap of them                           (Searcher::route)
//!   budget         how many of those to scan: fixed nprobe or
//!                  the ε-rule, under a hard cap                   (crate::budget)
//!   tier-1 scan    per probed list: s_m = ⟨q, anchor⟩ once, then
//!                  estimate = s_m + α′ · Σ q_i·(2b_i − 1) per 32-byte code,
//!                  32 codes at a time with the lookup-table kernel
//!                  (crate::kernel), into an append buffer that keeps
//!                  the best k′ candidates                         (crate::collect)
//!   rerank         (dedup by id, when replication is on;) re-score the
//!                  k′ candidates with the b-bit tier-2 record (or exact
//!                  rows, or not at all), sixteen dimensions per step
//!                  (crate::tier2), prefetching ahead; return the
//!                  best k                                         (Searcher::search)
//! ```
//!
//! **Boundary replication (T2).** A replicated index stores some vectors in
//! two lists ([`crate::ivf::Replication`]), each time as its own tier-1 code
//! against that list's anchor. A query that probes both lists meets the
//! vector twice, with two different estimates. The scan therefore keeps
//! `⌈k′·(1+β)⌉` candidates instead of `k′` ([`Searcher::widen`]), the rerank
//! stage sorts them by id, keeps each id's best estimate and cuts back to the
//! best `k′` *distinct* ids, and only those are re-scored. Tier 2 is by id,
//! so a vector has one record however many lists hold it.
//!
//! [`Searcher::search`] is the query path and allocates nothing.
//! [`Codes::scan`], [`Codes::rerank`] and [`Codes::search`] are the same
//! stages behind an allocating, return-a-`Vec` interface for experiments and
//! tests. The line-by-line explainer is docs/engine/search.md.
//!
//! **Memory layout** ([`Codes`]).
//!
//! | array    | order      | bytes per vector | touched by |
//! |----------|------------|------------------|------------|
//! | `tier1`  | list (CSR), 32-code transposed blocks | D/8 = 32 (+ padding) | the scan: every vector of every probed list |
//! | `scale`  | list (CSR) | 2 (f16)          | the scan |
//! | `tier2`  | **id**     | D·b/8 + 4 = 132 at b = 4 (164 / 196 / 260 at b = 5 / 6 / 8) | the rerank: k′ records per query |
//!
//! Tier 1 is in list order because a probe reads a whole list front to back.
//! Tier 2 is in id order because the rerank reads a few hundred records chosen
//! by id; and once boundary replication (T2) stores a vector in two lists, its
//! tier-2 record must still exist only once.
//!
//! **Tier-1 layout (B3).** There is one copy of the sign codes, in the layout
//! the kernel reads: each list is cut into blocks of 32 codes and every block
//! is stored *transposed* ([`kernel::write_code`] has the exact bit map). A
//! list whose length is not a multiple of 32 ends in a partly empty block;
//! its unused slots are zero bits, have no scale and no id, and are masked
//! out by the kernel before anything is pushed. `block_offsets` says where
//! each list's blocks start. Scales (and `Ivf::ids`) are *not* padded: slot
//! `t` of a list's block `b` is that list's position `32b + t`.
//!
//! The scalar paths that need a row-major code (the f32 reference estimator
//! and the Hamming presets) un-transpose one code at a time
//! ([`Codes::read_code`]). That costs them about as much again as the
//! scoring itself; they are reference and ablation paths, and a second,
//! row-major copy would double the hot memory to make them faster.
//!
//! **Which scan runs** is [`Codes::tier1_scan`]: the u8 kernel for every
//! encoder with an f32 query (rotated or not), the scalar estimator
//! otherwise.

use crate::budget::Budget;
use crate::buf::Buf;
use crate::collect::{self, Collector, Sink};
use crate::flat::dot;
use crate::io::Rows;
use crate::ivf::{Ivf, QueryStats};
use crate::kernel::{self, Kernel, LutF32, LutU8};
use crate::quant::{self, Encoder, QueryMode, Reference, Rotation, Scale};
use crate::tier2::Tier2Scorer;
use crate::topk::Hit;
use half::f16;
use rayon::prelude::*;
use std::time::Instant;

/// What the tier-2 record of a vector encodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier2Kind {
    /// The vector `x` itself. Score = `⟨q, decode⟩`.
    Direct,
    /// The residual `x − anchor` (the default). The residual has a smaller
    /// range than `x`, so the same number of levels is finer. Score =
    /// `⟨q, anchor⟩ + ⟨q, decode⟩`, which costs one lookup of the candidate's
    /// list and one extra dot per *distinct* list among the candidates.
    Residual,
}

/// What to compute at encode time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeParams {
    /// Tier-1 variant. [`Encoder::DEFAULT`] unless running an ablation.
    pub encoder: Encoder,
    /// Tier-2 variant, or `None` to skip tier 2 (tier-1-only experiments).
    pub tier2: Option<Tier2Kind>,
    /// Tier-2 bits per dimension: one of [`quant::TIER2_BITS`] (4, 5, 6, 8).
    pub tier2_bits: u8,
    /// Seed of the random rotation (used only when `encoder.rotate`).
    pub rotation_seed: u64,
}

impl CodeParams {
    /// `encoder` with the default tier 2 and rotation seed 0.
    ///
    /// The default tier 2 is the **4-bit residual** code (132 B at D = 256),
    /// the code of the B2–B4 experiments. It fails the 0.97 ceiling test
    /// (0.930 on dbpedia, 0.938 on MS MARCO). B5 decided on **6 bits** (the
    /// smallest width that passes on MS MARCO: 0.984): that is what
    /// `build-index` writes by default and what a production index should
    /// use. This library default was left at 4 so the recorded B2–B4 tables
    /// stay reproducible; pass `tier2_bits: 6` explicitly.
    pub fn new(encoder: Encoder) -> Self {
        Self { encoder, tier2: Some(Tier2Kind::Residual), tier2_bits: 4, rotation_seed: 0 }
    }
}

impl Default for CodeParams {
    fn default() -> Self {
        Self::new(Encoder::DEFAULT)
    }
}

/// How the `k′` tier-1 candidates are turned into the final top-k.
#[derive(Clone, Copy)]
pub enum Rerank<'a> {
    /// Keep the tier-1 order: isolates tier-1 quality.
    None,
    /// Re-score with the tier-2 records (the production path).
    Tier2,
    /// Re-score with full-precision rows read by id from any [`Rows`] source
    /// (an in-memory matrix, or the mmap'd f16 file). The ceiling for any
    /// rerank tier: what is lost here was lost by routing or by tier 1.
    Exact(&'a dyn Rows),
}

/// How the tier-1 scan turns codes into estimates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier1Scan {
    /// The scalar f32 estimator, one code at a time
    /// ([`quant::asym_score_scalar`]): the reference, rung 1 of the kernel's
    /// correctness ladder. Also what the Hamming presets always use.
    Estimator,
    /// The u8 lookup-table kernel, 32 codes at a time ([`crate::kernel`]).
    /// Its scores differ from the estimator's by the table rounding, at most
    /// `α′·Δ·D/8` per code. Only for f32 queries; a Hamming preset ignores
    /// this and uses the estimator path.
    Kernel(Kernel),
}

/// Tier-1 codes and tier-2 records for one [`Ivf`] partition.
pub struct Codes {
    pub params: CodeParams,
    pub dim: usize,
    /// Bytes per tier-1 code (`dim / 8`).
    pub code_bytes: usize,
    /// Tier-1 sign codes as transposed 32-code blocks, list after list.
    /// List `l` owns blocks `block_offsets[l]..block_offsets[l+1]`, each
    /// `32 · code_bytes` bytes; slot `t` of its block `b` is the code of
    /// list position `Ivf::offsets[l] + 32b + t`. Without replication every
    /// vector has exactly one code; with it, a replicated vector has one per
    /// list that holds it, each the residual to *that* list's reference.
    pub tier1: Buf<u8>,
    /// `nlist + 1` list boundaries in `tier1`, in blocks.
    pub block_offsets: Vec<usize>,
    /// How [`Codes::scan`] scores the codes. [`Codes::encode`] picks the
    /// fastest kernel the CPU has when the encoder and the dimension allow
    /// it; set it to [`Tier1Scan::Estimator`] to get the f32 reference.
    pub tier1_scan: Tier1Scan,
    /// Per-code scale (α′ by default) in list order, as f16. Not padded.
    pub scale: Buf<f16>,
    /// Mean of all vectors; empty unless the encoder's reference is
    /// [`Reference::GlobalMean`].
    pub global_mean: Vec<f32>,
    /// The rotation, when the encoder uses one.
    pub rotation: Option<Rotation>,
    /// Bytes per tier-2 record (`ceil(dim · tier2_bits / 8) + 4`).
    pub tier2_bytes: usize,
    /// Tier-2 records **by id**: vector `id` owns bytes
    /// `id·tier2_bytes..(id+1)·tier2_bytes`. Empty when tier 2 was skipped.
    pub tier2: Buf<u8>,
    /// What scores a tier-2 record in the rerank. [`Codes::encode`] picks
    /// the fastest scorer the CPU has. Every scorer returns the same bits
    /// ([`crate::tier2`]), so setting this to [`Tier2Scorer::SCALAR`] changes
    /// the rerank's time and nothing else.
    pub tier2_scorer: Tier2Scorer,
    /// [`Ivf::fingerprint`] of the partition these codes were encoded for.
    /// Position `j` of `tier1` only means something together with that
    /// index's `ids` and `offsets`; checked on every query (`Codes::check_pairing`).
    pub partition: u64,
}

/// The point a vector of `list` is encoded against, or `None` for "nothing
/// subtracted". Shared by the encoder and the query side, so both always use
/// the same reference.
fn reference_row<'a>(reference: Reference, global_mean: &'a [f32], ivf: &'a Ivf, list: u32) -> Option<&'a [f32]> {
    match reference {
        Reference::Zero => None,
        Reference::GlobalMean => Some(global_mean),
        Reference::Anchor => Some(ivf.anchors.row(list as usize)),
    }
}

/// `v ← v − m`.
fn subtract(v: &mut [f32], m: &[f32]) {
    for (x, m) in v.iter_mut().zip(m) {
        *x -= m;
    }
}

impl Codes {
    /// Encode every vector of `rows` for the partition `ivf`. `rows` must be
    /// the data the index was built from (same ids).
    ///
    /// Two passes, both parallel per-item maps with a per-thread row buffer
    /// (so the result does not depend on the thread count, and the full f32
    /// matrix is never needed):
    ///
    /// 1. tier 1, over list positions: `r = x − reference`, optional
    ///    rotation, sign bits and scale;
    /// 2. tier 2, over ids: 4-bit record of `x` or of `x − anchor`.
    pub fn encode<R: Rows + ?Sized>(ivf: &Ivf, rows: &R, params: &CodeParams) -> Codes {
        let (n, dim) = (rows.len(), rows.dim());
        assert_eq!((n, dim), (ivf.n(), ivf.dim), "rows do not match the index they are encoded for");
        // Stored codes: `n` plus the copies of boundary replication.
        let total = ivf.ids.len();
        let enc = params.encoder;
        if let Err(why) = enc.validate(dim) {
            panic!("encoder cannot be used here: {why}");
        }
        let code_bytes = quant::code_bytes(dim);
        let rotation = enc.rotate.then(|| Rotation::new(dim, params.rotation_seed));

        // Global mean, only if this encoder centres on it. Serial, in id
        // order, in f64: one deterministic pass.
        let mut global_mean = Vec::new();
        if enc.reference == Reference::GlobalMean {
            let mut sum = vec![0f64; dim];
            let mut x = vec![0f32; dim];
            for i in 0..n {
                rows.row_into(i, &mut x);
                for (s, &v) in sum.iter_mut().zip(&x) {
                    *s += v as f64;
                }
            }
            global_mean = sum.iter().map(|s| (s / n as f64) as f32).collect();
        }

        // --- Pass 1: tier 1, in list order. Position j holds vector ids[j].
        // Codes are computed row-major first (one per position, in parallel)
        // and transposed into blocks right after.
        //
        // The reference is that of the list the *position* is in. For a home
        // vector that is `list_of[id]`; a copy (T2) sits in another list and
        // is encoded against that list's anchor, so the list is found from
        // the position: the last list whose start is ≤ j (a binary search in
        // `offsets`, 11 steps at 2,200 lists, next to a 256-d encode).
        let mut row_major = vec![0u8; total * code_bytes];
        let mut scale = vec![0f32; total];
        let per_code =
            row_major.par_chunks_mut(code_bytes).zip(scale.par_iter_mut()).zip(ivf.ids.par_iter()).enumerate();
        per_code.for_each_init(
            || vec![0f32; dim],
            |r, (j, ((code, scale), &id))| {
                rows.row_into(id as usize, r);
                // Empty lists repeat an offset; `partition_point` returns the
                // first list starting *after* j, and the one before it is the
                // non-empty list that contains j.
                let list = (ivf.offsets.partition_point(|&start| start <= j) - 1) as u32;
                if let Some(m) = reference_row(enc.reference, &global_mean, ivf, list) {
                    subtract(r, m);
                }
                if let Some(rot) = &rotation {
                    rot.apply(r);
                }
                *scale = quant::encode_tier1(r, enc.scale, code);
            },
        );
        if enc.scale == Scale::Constant {
            // "No per-vector scale": replace every α′ by their mean. (A real
            // file would store the constant once; keeping the array uniform
            // keeps the scan identical for every encoder.)
            let mean = (scale.iter().map(|&a| a as f64).sum::<f64>() / total as f64) as f32;
            scale.fill(mean);
        }
        // f16 keeps 11 significant bits, so rounding to the nearest one is a
        // relative error of at most 2^-11 (half a unit in the last place), on
        // a term that is itself a 1-bit estimate.
        let scale: Vec<f16> = scale.into_iter().map(f16::from_f32).collect();
        // "NaN never enters" (see crate::kernel): `encode_tier1` has already
        // refused non-finite residuals; what can still go wrong is a finite
        // scale beyond f16's range (±65504), which rounds to infinity.
        if let Some(j) = scale.iter().position(|a| !a.is_finite()) {
            panic!("tier-1 scale of vector {} does not fit in f16 (it rounds to {}): the data is not finite or far from unit scale", ivf.ids[j], scale[j]);
        }

        // Transpose into 32-code blocks. `tier1` is allocated once at its
        // final size and cut into one mutable piece per list (the pieces have
        // different lengths, so this is a loop of `split_at_mut`, not
        // `par_chunks_mut`); the lists are then transposed in parallel, each
        // into its own piece. Peak memory is the row-major codes plus the
        // blocks, 64 B per vector; the row-major copy is dropped right after.
        let block_bytes = kernel::BLOCK * code_bytes;
        let mut block_offsets = Vec::with_capacity(ivf.nlist + 1);
        block_offsets.push(0);
        for list in 0..ivf.nlist {
            block_offsets.push(block_offsets[list] + kernel::blocks_for(ivf.list_len(list)));
        }
        let mut tier1 = vec![0u8; block_offsets[ivf.nlist] * block_bytes];
        let mut pieces: Vec<&mut [u8]> = Vec::with_capacity(ivf.nlist);
        let mut rest = tier1.as_mut_slice();
        for list in 0..ivf.nlist {
            let (piece, tail) = rest.split_at_mut((block_offsets[list + 1] - block_offsets[list]) * block_bytes);
            pieces.push(piece);
            rest = tail;
        }
        pieces.into_par_iter().enumerate().for_each(|(list, piece)| {
            let rows = &row_major[ivf.offsets[list] * code_bytes..ivf.offsets[list + 1] * code_bytes];
            kernel::pack_blocks_into(rows, code_bytes, piece);
        });
        drop(row_major);

        // The kernel needs an f32 query (Hamming compares bits with bits) and
        // u16 sums that cannot overflow (dim ≤ 1024).
        let tier1_scan = if enc.query == QueryMode::Float && dim <= kernel::MAX_DIM {
            Tier1Scan::Kernel(Kernel::detect())
        } else {
            Tier1Scan::Estimator
        };

        // --- Pass 2: tier 2, in id order. One record per vector, whatever
        // the number of lists that hold it; a residual record is against the
        // anchor of the vector's home list.
        let bits = params.tier2_bits;
        let tier2_bytes = quant::tier2_record_bytes(dim, bits);
        let mut tier2 = Vec::new();
        if let Some(kind) = params.tier2 {
            tier2 = vec![0u8; n * tier2_bytes];
            tier2.par_chunks_mut(tier2_bytes).enumerate().for_each_init(
                || vec![0f32; dim],
                |x, (id, rec)| {
                    rows.row_into(id, x);
                    if kind == Tier2Kind::Residual {
                        subtract(x, ivf.anchors.row(ivf.list_of[id] as usize));
                    }
                    quant::tier2_encode(x, bits, rec);
                },
            );
        }

        Codes {
            params: *params,
            dim,
            code_bytes,
            tier1: tier1.into(),
            block_offsets,
            tier1_scan,
            scale: scale.into(),
            global_mean,
            rotation,
            tier2_bytes,
            tier2: tier2.into(),
            tier2_scorer: Tier2Scorer::detect(),
            partition: ivf.fingerprint,
        }
    }

    /// Panic unless `ivf` is the partition these codes were encoded for.
    ///
    /// `Codes` and `Ivf` are separate values (so several encoders can share
    /// one partition), which makes it possible to pass the wrong pair. Every
    /// query entry point calls this first. It costs two integer comparisons:
    /// the fingerprint was hashed once, when the index was built.
    fn check_pairing(&self, ivf: &Ivf) {
        assert_eq!(self.scale.len(), ivf.ids.len(), "these codes hold a different number of vectors than the index");
        assert_eq!(self.partition, ivf.fingerprint, "these codes were encoded for a different partition");
    }

    /// The transposed blocks of one list.
    #[inline]
    pub(crate) fn list_blocks(&self, list: usize) -> &[u8] {
        let block_bytes = kernel::BLOCK * self.code_bytes;
        &self.tier1[self.block_offsets[list] * block_bytes..self.block_offsets[list + 1] * block_bytes]
    }

    /// Un-transpose the tier-1 code at position `t` *of its list* (so the
    /// global position is `Ivf::offsets[list] + t`) into `code`, row-major:
    /// dimension `i` at bit `i % 8` of byte `i / 8`.
    pub fn read_code(&self, list: usize, t: usize, code: &mut [u8]) {
        let block_bytes = kernel::BLOCK * self.code_bytes;
        let block = &self.list_blocks(list)[(t / kernel::BLOCK) * block_bytes..][..block_bytes];
        kernel::read_code(block, t % kernel::BLOCK, code);
    }

    /// [`Codes::read_code`] into a fresh vector. For tests and diagnostics.
    pub fn code(&self, list: usize, t: usize) -> Vec<u8> {
        let mut code = vec![0u8; self.code_bytes];
        self.read_code(list, t, &mut code);
        code
    }

    /// The tier-2 record of vector `id`.
    #[inline]
    pub fn tier2_record(&self, id: u32) -> &[u8] {
        &self.tier2[id as usize * self.tier2_bytes..(id as usize + 1) * self.tier2_bytes]
    }

    /// Bytes per *stored code* the scan touches: code + scale + id. PLAN
    /// §1's "hot memory" per vector (target ≤ 40, ≤ 45 with replication) is
    /// this times `(N + copies) / N`. Block padding is not counted: it is at
    /// most 31 codes per list, under 2% at 1,000 codes per list.
    pub fn hot_bytes_per_vector(&self) -> usize {
        self.code_bytes + size_of::<f16>() + size_of::<u32>()
    }

    /// Score every code of one list and push the estimates into `top`.
    ///
    /// `reference_dot` is the exact part of the score, `⟨q, reference⟩`, the
    /// same for the whole list. `query` is the per-code part, and decides the
    /// path: the block kernel, or one of the two scalar loops over
    /// un-transposed codes (`code` is their scratch buffer).
    fn scan_list<S: Sink>(
        &self,
        ivf: &Ivf,
        list: usize,
        reference_dot: f32,
        query: &ListQuery,
        code: &mut [u8],
        top: &mut S,
    ) {
        let (start, end) = (ivf.offsets[list], ivf.offsets[list + 1]);
        if let ListQuery::Lut { kernel, lut } = query {
            let (scales, ids) = (&self.scale[start..end], &ivf.ids[start..end]);
            kernel.scan_list(lut, self.list_blocks(list), scales, ids, reference_dot, top);
            return;
        }
        for (t, j) in (start..end).enumerate() {
            self.read_code(list, t, code);
            // Σ q_i·s_i: from the f32 query, or from a Hamming distance when
            // the query has been reduced to sign bits too.
            let sign_dot = match query {
                ListQuery::Float(q) => quant::asym_score_scalar(q, code),
                ListQuery::Bits { code: q_code, beta } => {
                    beta * quant::sign_agreement(quant::hamming(q_code, code), self.dim)
                }
                ListQuery::Lut { .. } => unreachable!("handled above"),
            };
            top.push(quant::estimate(reference_dot, self.scale[j].to_f32(), sign_dot), ivf.ids[j]);
        }
    }

    /// Stages 1 and 2 for experiments: route, then scan the `nprobe` best
    /// lists. Returns the best `kprime` candidates by estimated score, best
    /// first (ties by lower id), with the estimate in [`Hit::score`].
    /// Overwrites `stats`.
    ///
    /// The candidates for a smaller `kprime` are a prefix of the candidates
    /// for a larger one (the order is a strict total order), which lets an
    /// experiment scan once and evaluate several `k′`.
    ///
    /// A convenience wrapper: it builds a [`Scratch`] and copies the result
    /// out, so it allocates. The serving path is [`Searcher::search`].
    pub fn scan(&self, ivf: &Ivf, q: &[f32], nprobe: usize, kprime: usize, stats: &mut QueryStats) -> Vec<Hit> {
        let searcher = Searcher::new(ivf, self);
        let mut scratch = Scratch::new(&searcher);
        let candidates = searcher.candidates(q, Budget::Fixed(nprobe), kprime, &mut scratch).to_vec();
        *stats = scratch.stats;
        candidates
    }

    /// Stage 3 for experiments: re-score `candidates` and return the best
    /// `k`, best first (ties by lower id). Sets `stats.tier2_reads` and
    /// `stats.rerank_ns`, leaves the other fields alone.
    ///
    /// The candidates can come from [`Codes::scan`] or from anywhere else:
    /// the tier-2 ceiling test feeds it the exact top-500. For
    /// [`Rerank::None`] they must be sorted best first. Allocates, like
    /// [`Codes::scan`].
    pub fn rerank(
        &self,
        ivf: &Ivf,
        q: &[f32],
        candidates: &[Hit],
        k: usize,
        mode: &Rerank,
        stats: &mut QueryStats,
    ) -> Vec<Hit> {
        let searcher = Searcher::new(ivf, self);
        let mut scratch = Scratch::new(&searcher);
        let params = SearchParams { rerank: *mode, ..SearchParams::new(Budget::Fixed(1), candidates.len(), k) };
        let hits = searcher.rerank(q, candidates, &params, &mut scratch).to_vec();
        stats.tier2_reads = scratch.stats.tier2_reads;
        stats.rerank_ns = scratch.stats.rerank_ns;
        hits
    }

    /// The whole coded query at a fixed `nprobe`, for experiments and tests:
    /// [`Searcher::search`] with a fresh [`Scratch`], the hits copied out
    /// (so it allocates). `kprime` is raised to `k` if it is smaller.
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        ivf: &Ivf,
        q: &[f32],
        k: usize,
        nprobe: usize,
        kprime: usize,
        mode: &Rerank,
        stats: &mut QueryStats,
    ) -> Vec<Hit> {
        let searcher = Searcher::new(ivf, self);
        let mut scratch = Scratch::new(&searcher);
        let params = SearchParams { rerank: *mode, ..SearchParams::new(Budget::Fixed(nprobe), kprime, k) };
        let hits = searcher.search(q, &params, &mut scratch).to_vec();
        *stats = scratch.stats;
        hits
    }
}

/// The query as one list's scan sees it.
enum ListQuery<'a> {
    /// The u8 lookup tables of the f32 query (rotated if the codes are) and
    /// the kernel that reads them: asymmetric scoring, 32 codes at a time.
    Lut { kernel: Kernel, lut: &'a LutU8 },
    /// f32 query (rotated if the codes are): asymmetric scoring, one code at
    /// a time. The reference for the kernel.
    Float(&'a [f32]),
    /// Sign code of the query and its scale `β`: symmetric (Hamming) scoring,
    /// `Σ q_i s_i ≈ β · (D − 2·hamming)`.
    Bits { code: &'a [u8], beta: f32 },
}

impl Ivf {
    /// [`Codes::search`] with the codes this index was built with
    /// ([`crate::ivf::IvfParams::codes`]). Panics if it has none.
    pub fn search_coded(
        &self,
        q: &[f32],
        k: usize,
        nprobe: usize,
        kprime: usize,
        mode: &Rerank,
        stats: &mut QueryStats,
    ) -> Vec<Hit> {
        let codes = self.codes.as_ref().expect("this index was built without codes (IvfParams::codes = None)");
        codes.search(self, q, k, nprobe, kprime, mode, stats)
    }
}

// ---------------------------------------------------------------------------
// B4: the allocation-free query pipeline
// ---------------------------------------------------------------------------

/// Tier-2 records fetched ahead of the one being scored, by default (PLAN
/// §2.5 says 8). Measured (docs/engine/search.md §8, provisional), with the
/// SIMD scorer of B4b: prefetch halves the rerank of 500 6-bit records on
/// dbpedia-100k (19 MB of tier 2) and cuts it to a third on 392 MB of
/// synthetic records. 8 is the best distance there; 2 is too short (a
/// record is scored in 25 to 40 ns, a miss takes about 100) and 64 too long.
pub const PREFETCH_AHEAD: usize = 8;

/// What one query asks for. Small and `Copy`: a caller keeps one and changes
/// a field between queries without touching the [`Scratch`].
#[derive(Clone, Copy)]
pub struct SearchParams<'a> {
    /// How many lists to scan ([`crate::budget`]).
    pub budget: Budget,
    /// `k′`: candidates the tier-1 scan keeps for the rerank. Raised to `k`
    /// if smaller, lowered to the number of stored codes if larger.
    pub kprime: usize,
    /// Results to return. At least 1.
    pub k: usize,
    /// How the candidates become results.
    pub rerank: Rerank<'a>,
    /// Remove repeated ids from the candidates before reranking, keeping
    /// each id's best estimate. **Always on for a replicated index**,
    /// whatever this flag says (returning an id twice would be a wrong
    /// answer); the flag forces the same step on an index without copies,
    /// where it is a sort that changes nothing.
    pub dedup: bool,
    /// Tier-2 prefetch distance, in candidates; 0 = no prefetch.
    pub prefetch: usize,
}

impl SearchParams<'static> {
    /// The production shape: tier-2 rerank, no dedup, default prefetch.
    pub fn new(budget: Budget, kprime: usize, k: usize) -> Self {
        Self { budget, kprime, k, rerank: Rerank::Tier2, dedup: false, prefetch: PREFETCH_AHEAD }
    }
}

/// Every buffer one query needs, owned by one worker thread and reused for
/// all its queries (PLAN §2.5, the hot-path rule).
///
/// | buffer | size | stage |
/// |---|---|---|
/// | `centroid_scores` | `nlist` f32 | route: `⟨q, centroid⟩` for every list |
/// | `order` | `nlist` u32 | route: the partial-selection buffer; afterwards its first `probes` entries are the lists to scan, best first |
/// | `best_scores` | `≤ nlist` f32 | route: sorted scores of the budget's cap, the budget rule's input |
/// | `anchor_dot`, `touched` | `nlist` f32, `≤ nlist` u32 | scan and rerank: `⟨q, anchor⟩` per list, computed at most once per query |
/// | `rotated` | `dim` f32 | scan: `R·q` (rotated encoders only) |
/// | `luts` | 4 KB + 1 KB at D = 256 | scan: the f32 tables and their u8 quantisation |
/// | `centred`, `q_code`, `code` | `dim` f32, 2 × `dim/8` bytes | scan: the scalar and Hamming reference paths |
/// | `collector` | `2w` u64, `w = ⌈k′·widen⌉` | scan: the candidate buffer ([`Collector`]); `w = k′` without replication ([`Searcher::widen`]) |
/// | `candidates` | `w` [`Hit`] | scan → dedup → rerank |
/// | `keys` | `k′` u64 | rerank: one key per re-scored candidate |
/// | `row` | `dim` f32 | exact rerank: one decoded row |
/// | `hits` | `k` [`Hit`] | the result [`Searcher::search`] returns a slice of |
/// | `stats` | 56 bytes | the per-query record |
///
/// **When it allocates.** The buffers sized by the index are allocated in
/// [`Scratch::new`]. The four sized by the query (`collector`, `candidates`,
/// `keys`, `hits`) are grown at the start of a query that asks for a larger
/// `k′` or `k` than any query before it on this scratch, and never shrink.
/// They are sized by the parameters' bounds, never by how many candidates a
/// particular query happened to find;
/// [`Scratch::with_capacity`] sizes them up front. So a worker's queries
/// allocate nothing after the first, or nothing at all with `with_capacity`.
/// `tests/zero_alloc.rs` asserts both with a counting allocator.
///
/// A scratch belongs to the index shape it was made for (`nlist`, `dim`,
/// number of codes); [`Searcher::search`] checks that.
pub struct Scratch {
    dim: usize,
    nlist: usize,
    /// Stored tier-1 codes: the most candidates any scan can produce.
    n_codes: usize,
    /// Vectors: the most *distinct* candidates.
    n_vectors: usize,
    /// [`Searcher::widen`] of the searcher this scratch was made for.
    widen: f64,
    centroid_scores: Vec<f32>,
    /// A permutation of `0..nlist`. It is *not* reset between queries: the
    /// selection is by a strict total order, so its result does not depend
    /// on the order the indices start in.
    order: Vec<u32>,
    best_scores: Vec<f32>,
    /// Lists this query scans: `order[..probes]`.
    probes: usize,
    /// `⟨q, anchor⟩` by list; NaN = not computed for this query.
    anchor_dot: Vec<f32>,
    /// The lists whose `anchor_dot` is set, so the next query can clear
    /// exactly those instead of all `nlist`.
    touched: Vec<u32>,
    rotated: Vec<f32>,
    centred: Vec<f32>,
    q_code: Vec<u8>,
    code: Vec<u8>,
    /// `None` when the dimension has no lookup-table kernel.
    luts: Option<(LutF32, LutU8)>,
    collector: Collector,
    candidates: Vec<Hit>,
    keys: Vec<u64>,
    row: Vec<f32>,
    hits: Vec<Hit>,
    /// The record of the last query (PLAN §2.5 item 7). Overwritten by
    /// every [`Searcher::search`].
    pub stats: QueryStats,
}

impl Scratch {
    /// The buffers that depend on the index. The query-sized ones start
    /// empty and are allocated by the first query.
    pub fn new(searcher: &Searcher) -> Self {
        let (ivf, codes) = (searcher.ivf, searcher.codes);
        let (dim, nlist) = (codes.dim, ivf.nlist);
        Self {
            dim,
            nlist,
            n_codes: codes.scale.len(),
            n_vectors: ivf.n(),
            widen: searcher.widen,
            centroid_scores: vec![0.0; nlist],
            order: (0..nlist as u32).collect(),
            best_scores: Vec::with_capacity(nlist),
            probes: 0,
            anchor_dot: vec![f32::NAN; nlist],
            touched: Vec::with_capacity(nlist),
            rotated: vec![0.0; if codes.rotation.is_some() { dim } else { 0 }],
            centred: vec![0.0; dim],
            q_code: vec![0; codes.code_bytes],
            code: vec![0; codes.code_bytes],
            luts: (dim % 8 == 0 && dim <= kernel::MAX_DIM).then(|| (LutF32::zeroed(dim), LutU8::zeroed(dim))),
            collector: Collector::with_capacity(1),
            candidates: Vec::new(),
            keys: Vec::new(),
            row: vec![0.0; dim],
            hits: Vec::new(),
            stats: QueryStats::default(),
        }
    }

    /// [`Scratch::new`] plus the query-sized buffers for queries up to
    /// `kprime` candidates and `k` results: no such query allocates, not
    /// even the first.
    pub fn with_capacity(searcher: &Searcher, kprime: usize, k: usize) -> Self {
        let mut scratch = Self::new(searcher);
        scratch.reserve(kprime, k);
        scratch
    }

    /// Make room for queries up to `kprime` candidates and `k` results:
    /// `2w` collector slots and `w` candidates (`w` = [`Scratch::width`],
    /// which is `k′` without replication), `k′` rerank keys and `min(k, k′)`
    /// hits (`k′` clamped as the pipeline clamps it). Does nothing when the
    /// capacities are already there.
    pub fn reserve(&mut self, kprime: usize, k: usize) {
        let kprime = self.clamp_kprime(kprime, k);
        let width = self.width(kprime);
        self.collector.reset(width);
        // `Vec::reserve(n)` guarantees capacity ≥ len + n, so ask for the
        // part of the bound the current length does not already cover.
        self.candidates.reserve(width.saturating_sub(self.candidates.len()));
        self.keys.reserve(kprime.saturating_sub(self.keys.len()));
        self.hits.reserve(k.min(kprime).saturating_sub(self.hits.len()));
    }

    /// The capacity of every buffer, in a fixed order. Two snapshots are
    /// equal exactly when no buffer was reallocated in between, which is
    /// what `tests/zero_alloc.rs` asserts after every query.
    pub fn capacities(&self) -> [usize; 14] {
        [
            self.centroid_scores.capacity(),
            self.order.capacity(),
            self.best_scores.capacity(),
            self.anchor_dot.capacity(),
            self.touched.capacity(),
            self.rotated.capacity(),
            self.centred.capacity(),
            self.q_code.capacity(),
            self.code.capacity(),
            self.collector.capacity(),
            self.candidates.capacity(),
            self.keys.capacity(),
            self.row.capacity(),
            self.hits.capacity(),
        ]
    }

    /// `k′` as the pipeline uses it: at least `k`, at most every vector.
    pub(crate) fn clamp_kprime(&self, kprime: usize, k: usize) -> usize {
        kprime.max(k).min(self.n_vectors).max(1)
    }

    /// Candidates the scan keeps so that about `k′` *distinct* ids survive
    /// the dedup: `⌈k′ · widen⌉`, at most every stored code. Exactly `k′`
    /// for an index without copies (`widen` = 1).
    pub(crate) fn width(&self, kprime: usize) -> usize {
        if self.widen <= 1.0 {
            return kprime;
        }
        ((kprime as f64 * self.widen).ceil() as usize).clamp(kprime, self.n_codes)
    }

    /// Forget the previous query's anchor dots.
    fn begin(&mut self) {
        for &list in &self.touched {
            self.anchor_dot[list as usize] = f32::NAN;
        }
        self.touched.clear();
    }

    /// The lists the last query scanned, best centroid score first.
    pub fn probes(&self) -> &[u32] {
        &self.order[..self.probes]
    }

    /// Centroid scores of the best lists the last query's budget looked at
    /// (its cap), best first: `best_scores()[i]` belongs to list
    /// `order[i]`, and the first `probes().len()` of them were scanned.
    pub fn best_scores(&self) -> &[f32] {
        &self.best_scores
    }

    /// The candidates the last query handed to the rerank: at most `k′`,
    /// distinct ids when dedup ran. Best first only when the query needed
    /// that order: after [`Searcher::candidates`], or with [`Rerank::None`].
    pub fn candidates(&self) -> &[Hit] {
        &self.candidates
    }

    /// The last query's results, best first (ties by lower id).
    pub fn hits(&self) -> &[Hit] {
        &self.hits
    }

    /// Compactions the candidate collector ran during the last scan.
    pub fn compactions(&self) -> u32 {
        self.collector.compactions()
    }
}

/// An index ready to answer queries: a partition and the codes encoded for
/// it. Two references, `Copy`, shared by all worker threads; everything a
/// query mutates is in the worker's [`Scratch`].
#[derive(Clone, Copy)]
pub struct Searcher<'a> {
    ivf: &'a Ivf,
    codes: &'a Codes,
    /// See [`Searcher::widen`].
    widen: f64,
}

impl<'a> Searcher<'a> {
    /// Pair a partition with codes. Panics unless the codes were encoded
    /// for exactly this partition (the fingerprint test): checked here,
    /// once, so a query does not have to.
    pub fn new(ivf: &'a Ivf, codes: &'a Codes) -> Self {
        codes.check_pairing(ivf);
        // 1 + the realised replication rate: the share of stored codes that
        // are second copies, which is the expected share of duplicates among
        // the candidates when both lists of every replicated vector are
        // probed. Exactly 1 without replication.
        let widen = 1.0 + ivf.copies() as f64 / ivf.n() as f64;
        Self { ivf, codes, widen }
    }

    /// How many candidates the scan keeps per requested `k′` on a replicated
    /// index: the collector holds the best `⌈k′ · widen⌉` codes, the dedup
    /// removes repeated ids, and at most `k′` distinct ids are reranked.
    ///
    /// The default is `1 + copies / N` (`1 + β` when the budget was spent).
    /// That is the *expected* duplicate rate, not a bound: a query whose best
    /// candidates are mostly boundary vectors has more duplicates than that
    /// and reranks a few less than `k′` (`QueryStats::candidates` says how
    /// many). `widen = 2` ([`crate::ivf::MAX_LISTS`]) is the bound: every
    /// vector has at most two codes, so `2k′` codes always hold `k′` distinct
    /// ids when the probed lists do. The price of a wider collector is a
    /// lower threshold during the scan, i.e. more accepted candidates.
    ///
    /// Without replication the value is 1 and nothing is widened.
    pub fn widen(&self) -> f64 {
        self.widen
    }

    /// This searcher with another [`Searcher::widen`] (clamped to
    /// `1..=MAX_LISTS`; ignored, i.e. 1, for an index without copies). A
    /// [`Scratch`] takes the value of the searcher it is made for.
    pub fn with_widen(mut self, widen: f64) -> Self {
        if self.ivf.copies() > 0 {
            assert!(!widen.is_nan(), "widen is NaN");
            self.widen = widen.clamp(1.0, crate::ivf::MAX_LISTS as f64);
        }
        self
    }

    /// The codes the index was built with ([`crate::ivf::IvfParams::codes`]).
    /// Panics if it has none.
    pub fn of(ivf: &'a Ivf) -> Self {
        let codes = ivf.codes.as_ref().expect("this index was built without codes (IvfParams::codes = None)");
        Self::new(ivf, codes)
    }

    pub fn ivf(&self) -> &'a Ivf {
        self.ivf
    }

    pub fn codes(&self) -> &'a Codes {
        self.codes
    }

    /// Panic unless `q` and `scratch` fit this index. Three integer
    /// compares per query.
    pub(crate) fn check(&self, q: &[f32], scratch: &Scratch) {
        assert_eq!(q.len(), self.codes.dim, "query dimension mismatch");
        assert_eq!(
            (scratch.dim, scratch.nlist, scratch.n_codes, scratch.n_vectors),
            (self.codes.dim, self.ivf.nlist, self.codes.scale.len(), self.ivf.n()),
            "this Scratch was made for another index (dim, nlist, codes)"
        );
        assert!(scratch.widen == self.widen, "this Scratch was made for a Searcher with another widen factor");
    }

    /// **The query path.** Route, scan the budgeted lists with tier 1 into
    /// `k′` candidates, rerank, and return the best `k`, best first (ties by
    /// lower id). The slice points into `scratch`; `scratch.stats` holds the
    /// query's record afterwards.
    ///
    /// Allocates nothing once `scratch` has seen (or was sized for) this
    /// `k′` and `k`: see [`Scratch`].
    pub fn search<'s>(&self, q: &[f32], params: &SearchParams, scratch: &'s mut Scratch) -> &'s [Hit] {
        self.check(q, scratch);
        assert!(params.k > 0, "k must be at least 1");
        scratch.begin();
        // Size the query-dependent buffers by their *bounds* (k′ candidates,
        // min(k, k′) hits), not by what this query turns out to produce. A
        // query that finds few candidates must not leave buffers that the
        // next one, with the same parameters and more candidates, outgrows.
        // A no-op once the scratch has seen these parameters.
        scratch.reserve(params.kprime, params.k);
        let kprime = scratch.clamp_kprime(params.kprime, params.k);
        // A replicated index can hand the same id over twice: dedup is not
        // optional there. The scan then keeps `width ≥ k′` candidates so
        // that the dedup still leaves about k′ (see `Searcher::widen`).
        let dedup = params.dedup || self.ivf.copies() > 0;
        let width = if dedup { scratch.width(kprime) } else { kprime };
        // The rerank re-scores every candidate, so the order the scan leaves
        // them in only matters when there is no rerank; and a dedup re-sorts
        // anyway. Skipping the sort saves ordering k′ candidates per query.
        let sorted = matches!(params.rerank, Rerank::None) && !dedup;
        self.route_and_scan(q, params.budget, width, sorted, scratch);
        self.rerank_stage(q, params, dedup.then_some(kprime), scratch);
        &scratch.hits
    }

    /// Stages 1 and 2 only: the best `kprime` candidates by tier-1 estimate,
    /// best first. For experiments that look at tier 1 on its own. On a
    /// replicated index the ids are distinct (each with its best estimate),
    /// by the same widen-dedup-cut as [`Searcher::search`].
    pub fn candidates<'s>(&self, q: &[f32], budget: Budget, kprime: usize, scratch: &'s mut Scratch) -> &'s [Hit] {
        self.check(q, scratch);
        scratch.begin();
        let kprime = scratch.clamp_kprime(kprime, 1);
        if self.ivf.copies() == 0 {
            self.route_and_scan(q, budget, kprime, true, scratch);
        } else {
            let width = scratch.width(kprime);
            self.route_and_scan(q, budget, width, false, scratch);
            let removed = dedup_and_cut(&mut scratch.candidates, kprime);
            scratch.candidates.sort_unstable_by(best_first);
            scratch.stats.duplicate_candidates = removed as u32;
            scratch.stats.candidates = scratch.candidates.len() as u32;
        }
        &scratch.candidates
    }

    /// Stage 3 only, on candidates from anywhere (the tier-2 ceiling test
    /// passes the exact top-500): the best `params.k` after re-scoring.
    /// `params.budget` and `params.kprime` are not used. Sets the rerank
    /// fields of `scratch.stats` and leaves the others.
    pub fn rerank<'s>(&self, q: &[f32], candidates: &[Hit], params: &SearchParams, scratch: &'s mut Scratch) -> &'s [Hit] {
        self.check(q, scratch);
        assert!(params.k > 0, "k must be at least 1");
        scratch.begin();
        scratch.candidates.clear();
        scratch.candidates.extend_from_slice(candidates);
        // The caller's candidates are taken as they are: dedup only when
        // asked for, and no cut.
        self.rerank_stage(q, params, params.dedup.then_some(usize::MAX), scratch);
        &scratch.hits
    }

    /// Stage 1: score every centroid, move the best `cap` to the front of
    /// `order`, sort those, and let the budget decide how many to scan.
    fn route(&self, q: &[f32], budget: Budget, scratch: &mut Scratch) {
        let ivf = self.ivf;
        let Scratch { centroid_scores, order, best_scores, probes, .. } = scratch;
        for (list, score) in centroid_scores.iter_mut().enumerate() {
            *score = dot(ivf.centroids.row(list), q);
        }
        // Score descending, ties by lower list index: a strict total order
        // over the lists. So the best `cap` are one definite set, whatever
        // permutation `order` was left in by the previous query, and "the
        // best p" is a prefix of "the best p + 1" (recall is monotone in p).
        let scores = &*centroid_scores;
        let best_first =
            |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]).then_with(|| a.cmp(b));
        let cap = budget.cap(ivf.nlist);
        if cap < ivf.nlist {
            // Quickselect: O(nlist) to put the best `cap` in front, in any
            // order. A full sort would be O(nlist · log nlist) and order
            // lists nobody will read.
            order.select_nth_unstable_by(cap - 1, best_first);
        }
        // Only the selected prefix is sorted: O(cap · log cap). Best first
        // also means the scan meets the strongest lists first, which raises
        // the collector's threshold early.
        order[..cap].sort_unstable_by(best_first);
        best_scores.clear();
        best_scores.extend(order[..cap].iter().map(|&list| scores[list as usize]));
        *probes = budget.probes(best_scores);
    }

    /// Stages 1 and 2, timed: fills `scratch.candidates` with the best
    /// `kprime` by estimate (best first if `sorted`, otherwise in no
    /// particular order) and overwrites `scratch.stats`.
    fn route_and_scan(&self, q: &[f32], budget: Budget, kprime: usize, sorted: bool, scratch: &mut Scratch) {
        let (ivf, codes) = (self.ivf, self.codes);
        // "NaN never enters" (see crate::kernel). One pass over the query:
        // a NaN or an infinity anywhere makes the sum of magnitudes
        // non-finite. A finite ‖q‖₁ also bounds every Σ q_i·s_i, so the
        // scalar paths cannot overflow into NaN either.
        let l1: f32 = q.iter().map(|x| x.abs()).sum();
        assert!(l1.is_finite(), "the query is not finite (NaN or infinity)");
        let enc = codes.params.encoder;

        let t0 = Instant::now();
        self.route(q, budget, scratch);
        let t1 = Instant::now();

        let Scratch { order, probes, anchor_dot, touched, rotated, centred, q_code, code, luts, collector, candidates, .. } =
            scratch;

        // --- Per-query preparation.
        // RaBitQ: the codes describe rotated residuals, so compare them with
        // the rotated query. Once per query: R·q does not depend on the list.
        let q_scan: &[f32] = match &codes.rotation {
            Some(rot) => {
                rotated.copy_from_slice(q);
                rot.apply(rotated);
                &rotated[..]
            }
            None => q,
        };
        // Hamming modes: the query's own sign code and its scale β = mean|q|,
        // the least-squares scale of "q ≈ β·sign(q)". `SignRaw` computes them
        // once here; `SignCentred` recomputes them per list below.
        let mut beta = 0f32;
        if enc.query == QueryMode::SignRaw {
            quant::binarize(q_scan, q_code);
            beta = quant::mean_abs(q_scan);
        }
        // The kernel's lookup tables: once per query, from the query as the
        // codes see it (rotated if they are), written over the previous
        // query's. Timed on its own.
        let t_lut = Instant::now();
        let lut: Option<(Kernel, &LutU8)> = match codes.tier1_scan {
            Tier1Scan::Kernel(kernel) if enc.query == QueryMode::Float => {
                let (lut_f32, lut_u8) = luts.as_mut().expect("the kernel scan needs a dimension with lookup tables");
                lut_f32.fill(q_scan);
                lut_u8.requantise(lut_f32);
                Some((kernel, &*lut_u8))
            }
            _ => None,
        };
        let lut_ns = if lut.is_some() { t_lut.elapsed().as_nanos() as u64 } else { 0 };

        // --- Scan, most promising list first.
        collector.reset(kprime);
        let (mut scanned, mut largest) = (0usize, 0usize);
        for &list in &order[..*probes] {
            let reference = reference_row(enc.reference, &codes.global_mean, ivf, list);
            // The exact term: one dot product per probed list.
            let reference_dot = reference.map_or(0.0, |m| dot(m, q));
            if enc.reference == Reference::Anchor {
                // Remembered for the rerank: a residual tier-2 record needs
                // the same ⟨q, anchor⟩ of its list.
                anchor_dot[list as usize] = reference_dot;
                touched.push(list);
            }

            if enc.query == QueryMode::SignCentred {
                // Binarise the query the way this list's vectors were:
                // sign(q − reference). Note what this drops: ⟨q, r⟩ =
                // ⟨reference, r⟩ + ⟨q − reference, r⟩, and only the second
                // part is estimated. The first averages to zero over a list
                // (the anchor is the list mean) but is not zero per vector.
                centred.copy_from_slice(q);
                if let Some(m) = reference {
                    subtract(centred, m);
                }
                quant::binarize(centred, q_code);
                beta = quant::mean_abs(centred);
            }
            let query = match (enc.query, &lut) {
                (QueryMode::Float, Some((kernel, lut))) => ListQuery::Lut { kernel: *kernel, lut },
                (QueryMode::Float, None) => ListQuery::Float(q_scan),
                (QueryMode::SignRaw | QueryMode::SignCentred, _) => ListQuery::Bits { code: q_code, beta },
            };

            let list = list as usize;
            codes.scan_list(ivf, list, reference_dot, &query, code, collector);
            scanned += ivf.list_len(list);
            largest = largest.max(ivf.list_len(list));
        }
        // Out of the collector: the best k′ keys, back to (score, id).
        candidates.clear();
        candidates.reserve(kprime);
        candidates.extend(collector.finish(sorted).iter().map(|&key| collect::unkey(key)));
        let t2 = Instant::now();

        scratch.stats = QueryStats {
            lists_probed: scratch.probes as u32,
            codes_scanned: scanned as u32,
            largest_list: largest as u32,
            candidates: scratch.candidates.len() as u32,
            centroid_ns: (t1 - t0).as_nanos() as u64,
            lut_ns,
            scan_ns: ((t2 - t1).as_nanos() as u64).saturating_sub(lut_ns),
            ..QueryStats::default()
        };
    }

    /// Stage 3, timed: optional dedup (`dedup = Some(cut)`: one candidate
    /// per id, then at most the best `cut` of them), then re-score
    /// `scratch.candidates` and write the best `k` to `scratch.hits`. Sets
    /// `stats.candidates` (the candidates actually reranked),
    /// `duplicate_candidates`, `tier2_reads` and `rerank_ns`.
    fn rerank_stage(&self, q: &[f32], params: &SearchParams, dedup: Option<usize>, scratch: &mut Scratch) {
        let (ivf, codes) = (self.ivf, self.codes);
        let t = Instant::now();
        let Scratch { candidates, keys, hits, anchor_dot, touched, row, .. } = scratch;

        let mut duplicates = 0;
        if let Some(cut) = dedup {
            duplicates = dedup_and_cut(candidates, cut);
            if matches!(params.rerank, Rerank::None) {
                // No rerank: the answer is the head of the estimate order.
                candidates.sort_unstable_by(best_first);
            }
        }
        let k = params.k.min(candidates.len());
        hits.clear();
        hits.reserve(k);
        keys.clear();
        keys.reserve(candidates.len());

        let mut tier2_reads = 0;
        match params.rerank {
            // Candidates are sorted by estimate (the caller's contract).
            Rerank::None => hits.extend_from_slice(&candidates[..k]),
            Rerank::Tier2 => {
                let kind = codes.params.tier2.expect("these codes were built without tier 2");
                let (bits, scorer) = (codes.params.tier2_bits, codes.tier2_scorer);
                // Σ q_i, the query-only half of the decode-free score.
                let q_sum: f32 = q.iter().sum();
                for (i, c) in candidates.iter().enumerate() {
                    // Ask for the record `prefetch` candidates ahead now, so
                    // that it is in cache when the loop reaches it. Tier 2
                    // is in id order and the candidates are not, so every
                    // record is a jump the hardware prefetcher cannot guess.
                    if params.prefetch > 0 {
                        // `checked_add`: a huge distance means "none", not a wrapped index.
                        if let Some(ahead) = i.checked_add(params.prefetch).and_then(|j| candidates.get(j)) {
                            prefetch_read(codes.tier2_record(ahead.id));
                            if kind == Tier2Kind::Residual {
                                prefetch_read(std::slice::from_ref(&ivf.list_of[ahead.id as usize]));
                            }
                        }
                    }
                    let mut score = scorer.score(q, q_sum, bits, codes.tier2_record(c.id));
                    if kind == Tier2Kind::Residual {
                        // The record encodes x − anchor of the vector's own
                        // list: add ⟨q, anchor⟩ back. Usually the scan has
                        // computed it (the list was probed); otherwise once
                        // here. NaN marks "not yet for this query".
                        let list = ivf.list_of[c.id as usize];
                        if anchor_dot[list as usize].is_nan() {
                            anchor_dot[list as usize] = dot(ivf.anchors.row(list as usize), q);
                            touched.push(list);
                        }
                        score += anchor_dot[list as usize];
                    }
                    keys.push(collect::key(score, c.id));
                }
                tier2_reads = candidates.len();
                best_into(keys, k, hits);
            }
            Rerank::Exact(rows) => {
                // Candidate ids index straight into `rows`, so it must be the
                // collection this index was built from.
                assert_eq!(
                    (rows.len(), rows.dim()),
                    (ivf.n(), codes.dim),
                    "exact rerank: the rows source does not match the index (rows, dim)"
                );
                for c in candidates.iter() {
                    rows.row_into(c.id as usize, row);
                    // Same argument order as flat::search, so the bits match.
                    keys.push(collect::key(dot(row, q), c.id));
                }
                best_into(keys, k, hits);
            }
        }
        scratch.stats.candidates = scratch.candidates.len() as u32;
        scratch.stats.duplicate_candidates = duplicates as u32;
        scratch.stats.tier2_reads = tier2_reads as u32;
        scratch.stats.rerank_ns = t.elapsed().as_nanos() as u64;
    }

    // -----------------------------------------------------------------------
    // T4: the per-query halves of a burst-batched round (crate::batch).
    //
    // `Searcher::search_round` runs the same three stages as `search`, but
    // the tier-1 scan of all queries of a round is one shared pass over the
    // union of their lists. These helpers are the parts of `route_and_scan`
    // that stay per query, cut at the two points where the shared scan sits.
    // Each computes what `route_and_scan` computes, with the same operations
    // on the same inputs, which is what makes the round bit-identical
    // (docs/engine/batch.md §4).
    // -----------------------------------------------------------------------

    /// The kernel of the tier-1 scan, when the scan is the lookup-table
    /// kernel on an f32 query: the only scan a round shares. `None` for the
    /// scalar reference estimator and the Hamming presets, which
    /// `search_round` answers one query at a time.
    pub(crate) fn round_kernel(&self) -> Option<Kernel> {
        match self.codes.tier1_scan {
            Tier1Scan::Kernel(kernel) if self.codes.params.encoder.query == QueryMode::Float => Some(kernel),
            _ => None,
        }
    }

    /// Before the shared scan: route `q` into `scratch` (its probe list is
    /// `scratch.probes()` afterwards) and build its u8 lookup tables into
    /// `lut`. Starts the query's stats record (`lists_probed`, `centroid_ns`,
    /// `lut_ns`; `scan_ns` holds the query rotation so far).
    pub(crate) fn round_prepare(&self, q: &[f32], budget: Budget, scratch: &mut Scratch, lut: &mut LutU8) {
        let codes = self.codes;
        let l1: f32 = q.iter().map(|x| x.abs()).sum();
        assert!(l1.is_finite(), "the query is not finite (NaN or infinity)");
        scratch.begin();

        let t0 = Instant::now();
        self.route(q, budget, scratch);
        let t1 = Instant::now();
        let Scratch { rotated, luts, .. } = scratch;
        let q_scan: &[f32] = match &codes.rotation {
            Some(rot) => {
                rotated.copy_from_slice(q);
                rot.apply(rotated);
                &rotated[..]
            }
            None => q,
        };
        let t_lut = Instant::now();
        let (lut_f32, _) = luts.as_mut().expect("the kernel scan needs a dimension with lookup tables");
        lut_f32.fill(q_scan);
        lut.requantise(lut_f32);
        let t2 = Instant::now();
        scratch.stats = QueryStats {
            lists_probed: scratch.probes as u32,
            centroid_ns: (t1 - t0).as_nanos() as u64,
            lut_ns: (t2 - t_lut).as_nanos() as u64,
            scan_ns: (t_lut - t1).as_nanos() as u64,
            ..QueryStats::default()
        };
    }

    /// During the shared scan: the exact term `⟨q, reference⟩` of `list` for
    /// this query, remembered for the rerank exactly as the unbatched scan
    /// remembers it.
    #[inline]
    pub(crate) fn round_reference(&self, q: &[f32], list: u32, scratch: &mut Scratch) -> f32 {
        let enc = self.codes.params.encoder;
        let reference = reference_row(enc.reference, &self.codes.global_mean, self.ivf, list);
        let reference_dot = reference.map_or(0.0, |m| dot(m, q));
        if enc.reference == Reference::Anchor {
            scratch.anchor_dot[list as usize] = reference_dot;
            scratch.touched.push(list);
        }
        reference_dot
    }

    /// After the shared scan: take the query's candidates out of its
    /// collector and run the rerank stage. `kprime` is already clamped,
    /// `width` is the collector's size, `scan_ns` this query's share of the
    /// shared scan (added to what [`Searcher::round_prepare`] recorded).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn round_finish(
        &self,
        q: &[f32],
        params: &SearchParams,
        kprime: usize,
        width: usize,
        collector: &mut Collector,
        scan_ns: u64,
        scratch: &mut Scratch,
    ) {
        let dedup = params.dedup || self.ivf.copies() > 0;
        let sorted = matches!(params.rerank, Rerank::None) && !dedup;
        let t = Instant::now();
        scratch.candidates.clear();
        scratch.candidates.reserve(width);
        scratch.candidates.extend(collector.finish(sorted).iter().map(|&key| collect::unkey(key)));
        scratch.stats.candidates = scratch.candidates.len() as u32;
        scratch.stats.scan_ns += scan_ns + t.elapsed().as_nanos() as u64;
        // `rerank_stage` writes the rerank fields of the record and leaves
        // the others, like after `route_and_scan`.
        self.rerank_stage(q, params, dedup.then_some(kprime), scratch);
    }
}

/// Keep one candidate per id, the one with the highest estimate. Leaves the
/// candidates sorted by id.
///
/// Sort by (id ascending, score descending): equal ids become neighbours
/// with the best first, and `dedup_by_key` keeps the first of every run.
/// In place: an unstable sort and a compaction, no allocation.
pub fn dedup_by_id(candidates: &mut Vec<Hit>) {
    candidates.sort_unstable_by(|a, b| a.id.cmp(&b.id).then_with(|| b.score.total_cmp(&a.score)));
    candidates.dedup_by_key(|h| h.id);
}

/// Estimate descending, ties by lower id: the candidate order everywhere.
fn best_first(a: &Hit, b: &Hit) -> std::cmp::Ordering {
    b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
}

/// [`dedup_by_id`], then keep at most the best `cut` of the distinct
/// candidates (by estimate, ties by lower id; in no particular order).
/// Returns how many duplicates were removed. In place, no allocation: a
/// sort, a compaction and a quickselect.
///
/// This is the step that makes "rerank `k′` candidates" mean `k′` *vectors*
/// on a replicated index: the scan collected more than `k′` codes
/// ([`Searcher::widen`]) because some of them are the same vector twice.
fn dedup_and_cut(candidates: &mut Vec<Hit>, cut: usize) -> usize {
    let before = candidates.len();
    dedup_by_id(candidates);
    let duplicates = before - candidates.len();
    if candidates.len() > cut {
        if cut > 0 {
            candidates.select_nth_unstable_by(cut - 1, best_first);
        }
        candidates.truncate(cut);
    }
    duplicates
}

/// The best `k` of `keys` (`k ≤ keys.len()`), best first, appended to
/// `hits` as (score, id). Reorders `keys`.
///
/// The rerank re-scores every candidate, so there is no threshold to prune
/// with: write all the scores, select once (O(k′)), sort the k winners.
fn best_into(keys: &mut [u64], k: usize, hits: &mut Vec<Hit>) {
    if k == 0 {
        return;
    }
    if k < keys.len() {
        collect::select_best(keys, k);
    }
    keys[..k].sort_unstable_by(|a, b| b.cmp(a));
    hits.extend(keys[..k].iter().map(|&key| collect::unkey(key)));
}

/// Hint the CPU to load the cache lines of `data` (for reading, into L1).
///
/// A prefetch is only a hint: it cannot fault, reads nothing the program can
/// observe and changes no result, so it can only move time around. One
/// instruction per 64 bytes plus one for the last byte (a record does not
/// start on a line boundary); on a CPU with larger lines (Apple silicon:
/// 128 bytes) some of them are redundant and cost about nothing.
#[inline(always)]
pub fn prefetch_read<T>(data: &[T]) {
    let bytes = std::mem::size_of_val(data);
    if bytes == 0 {
        return;
    }
    let start = data.as_ptr().cast::<u8>();
    // Every address below is inside `data` (offset ≤ bytes − 1).
    for offset in (0..bytes).step_by(64) {
        prefetch_line(start.wrapping_add(offset));
    }
    prefetch_line(start.wrapping_add(bytes - 1));
}

/// One prefetch instruction for the cache line that holds `address`.
#[inline(always)]
fn prefetch_line(address: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` (prefetch for load, into L1, keep it there)
    // is a hint instruction: it never raises a fault whatever the address,
    // writes no register and no memory, and leaves the flags alone, which is
    // what the three options declare. The intrinsic for it
    // (`core::arch::aarch64::_prefetch`) is not stable yet, hence one line
    // of inline assembly.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{address}]", address = in(reg) address, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `PREFETCHT0` is a hint and never faults; SSE is part of the
    // x86_64 baseline, so the instruction exists on every such CPU.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(address.cast::<i8>());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flat;
    use crate::io::testutil::{TempDir, write_f16};
    use crate::io::{F16Matrix, Matrix};
    use crate::ivf::{IvfParams, SplitMix64};
    use std::collections::HashSet;

    const DIM: usize = 64; // a power of two, so the rotation works
    const N: usize = 2000;
    const NLIST: usize = 16;

    fn unit(mut v: Vec<f32>) -> Vec<f32> {
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// `n` unit vectors scattered around `centers` cluster centres.
    fn clustered(n: usize, centers: usize, seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(seed);
        let mut random = |scale: f32| -> Vec<f32> { (0..DIM).map(|_| scale * rng.next_f32_signed()).collect() };
        let centres: Vec<Vec<f32>> = (0..centers).map(|_| unit(random(1.0))).collect();
        let mut data = Vec::with_capacity(n * DIM);
        for i in 0..n {
            let noise = random(0.12);
            data.extend(unit(centres[i % centers].iter().zip(&noise).map(|(c, e)| c + e).collect()));
        }
        Matrix::new(DIM, data)
    }

    fn fixture() -> (Matrix, Matrix, Ivf) {
        let base = clustered(N, 12, 1);
        let queries = clustered(40, 12, 2);
        let ivf = Ivf::build(&base, &IvfParams { seed: 3, ..IvfParams::new(NLIST, 1.2) }).unwrap();
        (base, queries, ivf)
    }

    fn encode(ivf: &Ivf, base: &Matrix, name: &str, tier2: Tier2Kind) -> Codes {
        let params = CodeParams { tier2: Some(tier2), ..CodeParams::new(Encoder::from_name(name).unwrap()) };
        Codes::encode(ivf, base, &params)
    }

    #[test]
    fn one_code_per_vector_in_list_order() {
        let (base, _, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        // Every list is padded to whole 32-code blocks; scales are not padded.
        let blocks: usize = (0..NLIST).map(|l| ivf.list_len(l).div_ceil(32)).sum();
        assert_eq!(codes.tier1.len(), blocks * 32 * DIM / 8);
        assert_eq!(*codes.block_offsets.last().unwrap(), blocks);
        assert!(blocks * 32 > N, "the fixture should have at least one partial block");
        assert_eq!(codes.scale.len(), N);
        assert_eq!(codes.tier2.len(), N * (DIM / 2 + 4));
        assert_eq!(codes.partition, ivf.fingerprint);
        assert_eq!(codes.hot_bytes_per_vector(), DIM / 8 + 2 + 4);

        // Recompute every code from the definition: r = x − anchor of its
        // list, b_i = [r_i > 0], α′ = ‖r‖²/‖r‖₁ rounded to f16.
        for list in 0..NLIST {
            for j in ivf.offsets[list]..ivf.offsets[list + 1] {
                let x = base.row(ivf.ids[j] as usize);
                let r: Vec<f32> = x.iter().zip(ivf.anchors.row(list)).map(|(x, m)| x - m).collect();
                let code = codes.code(list, j - ivf.offsets[list]);
                for (i, &ri) in r.iter().enumerate() {
                    assert_eq!(quant::bit(&code, i), ri > 0.0, "position {j}, dim {i}");
                }
                let l2: f64 = r.iter().map(|&v| v as f64 * v as f64).sum();
                let l1: f64 = r.iter().map(|&v| v.abs() as f64).sum();
                assert_eq!(codes.scale[j], f16::from_f32((l2 / l1) as f32), "position {j}");
            }
            // The slots after the list's last code are zero bits.
            for t in ivf.list_len(list)..ivf.list_len(list).div_ceil(32) * 32 {
                assert!(codes.code(list, t).iter().all(|&b| b == 0), "list {list}, padded slot {t}");
            }
        }
    }

    /// What `scan` should return for vector `x`, recomputed from the raw
    /// vectors alone, in f64, by a separate code path. Nothing here reads the
    /// stored bits or scales; it only shares `Rotation` (whose own properties
    /// are tested in quant.rs).
    ///
    /// `reference` is the point the encoder centres on (`None` = nothing) and
    /// `constant` is the collection-wide scale of `Scale::Constant`.
    fn expected_estimate(enc: Encoder, x: &[f32], q: &[f32], reference: Option<&[f32]>, constant: f32) -> f64 {
        let minus_ref = |v: &[f32]| -> Vec<f32> {
            match reference {
                Some(m) => v.iter().zip(m).map(|(a, b)| a - b).collect(),
                None => v.to_vec(),
            }
        };
        let f64_dot = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() };
        let abs_sum = |v: &[f32]| -> f64 { v.iter().map(|&x| x.abs() as f64).sum() };
        let sign = |x: f32| if x > 0.0 { 1.0f32 } else { -1.0 };

        // Stored side: residual, optionally rotated, then its sign vector.
        let mut r = minus_ref(x);
        let mut q_float = q.to_vec();
        if enc.rotate {
            let rot = Rotation::new(DIM, 0);
            rot.apply(&mut r);
            rot.apply(&mut q_float);
        }
        let s: Vec<f32> = r.iter().map(|&v| sign(v)).collect();
        let scale = match enc.scale {
            Scale::AlphaPrime => (f64_dot(&r, &r) / abs_sum(&r)) as f32,
            Scale::MeanAbs => (abs_sum(&r) / DIM as f64) as f32,
            Scale::Constant => constant,
        };
        // The index stores the scale as f16.
        let scale = f16::from_f32(scale).to_f32() as f64;

        // Query side: Σ q_i·s_i, or its sign-bit approximation β·Σ t_i·s_i.
        let sign_dot = match enc.query {
            QueryMode::Float => f64_dot(&q_float, &s),
            QueryMode::SignRaw | QueryMode::SignCentred => {
                let basis = if enc.query == QueryMode::SignCentred { minus_ref(q) } else { q.to_vec() };
                let t: Vec<f32> = basis.iter().map(|&v| sign(v)).collect();
                let beta = (abs_sum(&basis) / DIM as f64) as f32;
                beta as f64 * f64_dot(&t, &s)
            }
        };
        reference.map_or(0.0, |m| dot(m, q) as f64) + scale * sign_dot
    }

    #[test]
    fn scan_scores_are_the_documented_estimator_for_every_preset() {
        let (base, queries, ivf) = fixture();
        // The collection mean, computed here rather than read from `Codes`.
        let global_mean: Vec<f32> =
            (0..DIM).map(|d| ((0..N).map(|i| base.row(i)[d] as f64).sum::<f64>() / N as f64) as f32).collect();

        for (name, _, enc) in Encoder::PRESETS {
            let mut codes = encode(&ivf, &base, name, Tier2Kind::Direct);
            // This test is about the estimator's definition, so use the f32
            // reference scan. The kernel's (bounded) deviation from it is
            // `kernel_scan_is_the_default_and_stays_within_its_bound`.
            codes.tier1_scan = Tier1Scan::Estimator;
            let reference_of = |id: u32| -> Option<&[f32]> {
                match enc.reference {
                    Reference::Zero => None,
                    Reference::GlobalMean => Some(&global_mean),
                    Reference::Anchor => Some(ivf.anchors.row(ivf.list_of[id as usize] as usize)),
                }
            };
            // `Scale::Constant`: the mean α′ of all vectors (unrotated; no
            // preset combines the rotation with a constant scale).
            let constant = (0..N as u32)
                .map(|id| {
                    let x = base.row(id as usize);
                    let r: Vec<f32> = match reference_of(id) {
                        Some(m) => x.iter().zip(m).map(|(a, b)| a - b).collect(),
                        None => x.to_vec(),
                    };
                    quant::alpha_prime(&r) as f64
                })
                .sum::<f64>()
                / N as f64;

            let mut st = QueryStats::default();
            for qi in 0..3 {
                let q = queries.row(qi);
                // Probe everything and keep everything: one estimate per vector.
                let all = codes.scan(&ivf, q, NLIST, N, &mut st);
                assert_eq!(all.len(), N);
                for hit in &all {
                    let want =
                        expected_estimate(enc, base.row(hit.id as usize), q, reference_of(hit.id), constant as f32);
                    assert!(
                        (hit.score as f64 - want).abs() < 1e-4,
                        "{name}, query {qi}, id {}: scan gave {}, the definition gives {want}",
                        hit.id,
                        hit.score
                    );
                }
                // Best first, and a smaller k′ is a prefix of a larger one.
                assert!(all.windows(2).all(|w| w[0].score >= w[1].score));
                assert_eq!(codes.scan(&ivf, q, NLIST, 100, &mut st), all[..100]);
            }
        }
    }

    #[test]
    fn kernel_scan_is_the_default_and_stays_within_its_bound() {
        let (base, queries, ivf) = fixture();
        for (name, _, enc) in Encoder::PRESETS {
            let mut codes = encode(&ivf, &base, name, Tier2Kind::Direct);
            // Default: the detected kernel for f32 queries, the estimator for
            // Hamming.
            let default = codes.tier1_scan;
            let float = enc.query == QueryMode::Float;
            assert_eq!(default == Tier1Scan::Kernel(Kernel::detect()), float, "{name}");
            assert_eq!(default == Tier1Scan::Estimator, !float, "{name}");

            let max_scale = codes.scale.iter().map(|a| a.to_f32().abs()).fold(0f32, f32::max);
            let mut st = QueryStats::default();
            for qi in 0..3 {
                let q = queries.row(qi);
                // The step Δ of this query's tables (rotated like the scan
                // rotates it), for the bound α′·Δ·D/8.
                let mut q_scan = q.to_vec();
                if let Some(rot) = &codes.rotation {
                    rot.apply(&mut q_scan);
                }
                let bound = max_scale * LutU8::new(&q_scan).delta() * (DIM / 8) as f32 + 1e-4;

                codes.tier1_scan = Tier1Scan::Estimator;
                let reference = codes.scan(&ivf, q, NLIST, N, &mut st);
                assert_eq!(st.lut_ns, 0, "{name}: the estimator builds no tables");
                let by_id: std::collections::HashMap<u32, f32> = reference.iter().map(|h| (h.id, h.score)).collect();

                // Every kernel the CPU has, forced. A Hamming preset ignores
                // the setting and must return the estimator's bits.
                for kernel in Kernel::available() {
                    codes.tier1_scan = Tier1Scan::Kernel(kernel);
                    let got = codes.scan(&ivf, q, NLIST, N, &mut st);
                    assert_eq!(got.len(), N, "{name}: padded slots must not add or remove candidates");
                    if !float {
                        assert_eq!(got, reference, "{name}");
                        assert_eq!(st.lut_ns, 0, "{name}");
                        continue;
                    }
                    assert!(st.lut_ns > 0 && st.scan_ns > 0, "{name}: {st:?}");
                    for hit in &got {
                        let want = by_id[&hit.id];
                        assert!(
                            (hit.score - want).abs() <= bound,
                            "{name}, {}, query {qi}, id {}: kernel {} vs estimator {want}, bound {bound}",
                            kernel.name(),
                            hit.id,
                            hit.score
                        );
                    }
                    // Every kernel returns the same bits as the scalar u8 one.
                    codes.tier1_scan = Tier1Scan::Kernel(Kernel::SCALAR);
                    assert_eq!(got, codes.scan(&ivf, q, NLIST, N, &mut st), "{name}, {}", kernel.name());
                    // And a partial probe with a small k′ (a live threshold).
                    let few_scalar = codes.scan(&ivf, q, 5, 40, &mut st);
                    codes.tier1_scan = Tier1Scan::Kernel(kernel);
                    assert_eq!(codes.scan(&ivf, q, 5, 40, &mut st), few_scalar, "{name}, {}", kernel.name());
                }
                codes.tier1_scan = default;
            }
        }
    }

    #[test]
    fn every_tier2_scorer_returns_the_same_hits() {
        // The whole pipeline with the scalar tier-2 scorer and with every
        // SIMD scorer the CPU has: the same ids and the same score bits, at
        // every width, for both tier-2 variants.
        let (base, queries, ivf) = fixture();
        for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
            for width in quant::TIER2_BITS {
                let params = CodeParams { tier2: Some(kind), tier2_bits: width, ..CodeParams::default() };
                let mut codes = Codes::encode(&ivf, &base, &params);
                assert_eq!(codes.tier2_scorer, Tier2Scorer::detect(), "the fastest scorer should be the default");
                let mut st = QueryStats::default();
                for qi in 0..queries.len() {
                    let q = queries.row(qi);
                    codes.tier2_scorer = Tier2Scorer::SCALAR;
                    let want = codes.search(&ivf, q, 30, 6, 200, &Rerank::Tier2, &mut st);
                    assert_eq!((want.len(), st.tier2_reads), (30, 200));
                    for scorer in Tier2Scorer::available() {
                        codes.tier2_scorer = scorer;
                        let got = codes.search(&ivf, q, 30, 6, 200, &Rerank::Tier2, &mut st);
                        assert_eq!(bits(&got), bits(&want), "{kind:?} {width}-bit, {}, query {qi}", scorer.name());
                    }
                }
            }
        }
    }

    // --- NaN never enters -----------------------------------------------------

    /// `encode` on the fixture with one value of one row replaced.
    fn encode_with(bad: f32, name: &str) -> bool {
        let (mut base, _, ivf) = fixture();
        base.data[37 * DIM + 5] = bad;
        let params = CodeParams::new(Encoder::from_name(name).unwrap());
        std::panic::catch_unwind(|| Codes::encode(&ivf, &base, &params)).is_ok()
    }

    #[test]
    fn non_finite_vectors_are_refused_at_encode_time() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for name in ["residual", "raw", "global", "rabitq", "residual-meanabs", "hamming"] {
                assert!(!encode_with(bad, name), "{name}: a vector containing {bad} was encoded");
            }
        }
        // Finite, but its scale (about 1e9) is beyond f16's range.
        assert!(!encode_with(1e9, "residual"));
        // An ordinary value in the same place is accepted.
        assert!(encode_with(0.5, "residual"));
    }

    #[test]
    #[should_panic(expected = "does not fit in f16")]
    fn a_scale_beyond_f16_names_the_vector() {
        let (mut base, _, ivf) = fixture();
        base.data[37 * DIM + 5] = 1e9;
        Codes::encode(&ivf, &base, &CodeParams::default());
    }

    #[test]
    fn non_finite_queries_are_refused_at_query_time() {
        let (base, queries, ivf) = fixture();
        // One kernel encoder, one rotated, one Hamming; both scans.
        for name in ["residual", "rabitq", "hamming"] {
            for scan in [None, Some(Tier1Scan::Estimator)] {
                let mut codes = encode(&ivf, &base, name, Tier2Kind::Direct);
                if let Some(scan) = scan {
                    codes.tier1_scan = scan;
                }
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut q = queries.row(0).to_vec();
                    q[9] = bad;
                    let refused = std::panic::catch_unwind(|| {
                        codes.search(&ivf, &q, 10, 4, 50, &Rerank::None, &mut QueryStats::default())
                    })
                    .is_err();
                    assert!(refused, "{name}, {scan:?}: a query containing {bad} was answered");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "the query is not finite")]
    fn a_nan_query_names_the_problem() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        let mut q = queries.row(0).to_vec();
        q[0] = f32::NAN;
        codes.scan(&ivf, &q, 4, 50, &mut QueryStats::default());
    }

    #[test]
    fn expected_estimate_is_sensitive_to_each_term() {
        // Guard for the test above: its oracle must not be satisfiable by a
        // scan that drops the residual term. For an anchor-referenced vector
        // the full estimate and the bare ⟨q, anchor⟩ differ by far more than
        // the 1e-4 tolerance, for almost every vector.
        let (base, queries, ivf) = fixture();
        let q = queries.row(0);
        let far = (0..N as u32)
            .filter(|&id| {
                let anchor = ivf.anchors.row(ivf.list_of[id as usize] as usize);
                let full = expected_estimate(Encoder::DEFAULT, base.row(id as usize), q, Some(anchor), 0.0);
                (full - dot(anchor, q) as f64).abs() > 1e-3
            })
            .count();
        assert!(far > N * 9 / 10, "only {far} of {N} estimates differ from the anchor term alone");
    }

    #[test]
    fn exact_rerank_of_all_candidates_is_flat_search() {
        // nprobe = nlist and k′ = N means nothing is filtered, so the exact
        // rerank must reproduce exact search bit for bit, whatever the codes.
        let (base, queries, ivf) = fixture();
        for (name, _, _) in Encoder::PRESETS {
            let codes = encode(&ivf, &base, name, Tier2Kind::Direct);
            let mut st = QueryStats::default();
            for qi in 0..10 {
                let q = queries.row(qi);
                let got = codes.search(&ivf, q, 10, NLIST, N, &Rerank::Exact(&base), &mut st);
                let want = flat::search(&base, q, 10);
                let bits = |h: &[Hit]| h.iter().map(|h| (h.id, h.score.to_bits())).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{name}, query {qi}");
            }
        }
    }

    #[test]
    fn tier2_rerank_scores_are_decode_then_dot() {
        let (base, queries, ivf) = fixture();
        let everyone: Vec<Hit> = (0..N as u32).map(|id| Hit { score: 0.0, id }).collect();
        for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
            let codes = encode(&ivf, &base, "residual", kind);
            let mut st = QueryStats::default();
            let q = queries.row(0);
            let hits = codes.rerank(&ivf, q, &everyone, N, &Rerank::Tier2, &mut st);
            assert_eq!(st.tier2_reads as usize, N);
            let mut decoded = vec![0f32; DIM];
            for hit in &hits {
                quant::tier2_decode(codes.tier2_record(hit.id), 4, &mut decoded);
                let mut want = dot(&decoded, q);
                if kind == Tier2Kind::Residual {
                    // The record holds x − anchor, so add the anchor back.
                    want += dot(ivf.anchors.row(ivf.list_of[hit.id as usize] as usize), q);
                }
                assert!((hit.score - want).abs() < 1e-4, "{kind:?}, id {}: {} vs {want}", hit.id, hit.score);
                // And the 4-bit score is close to the true one.
                let truth = dot(base.row(hit.id as usize), q);
                assert!((hit.score - truth).abs() < 0.05, "{kind:?}, id {}: {} vs true {truth}", hit.id, hit.score);
            }
        }
    }

    #[test]
    fn residual_tier2_has_a_finer_grid() {
        // The point of the fallback: residuals span a smaller range than the
        // vectors, so the same 16 levels are closer together.
        let (base, _, ivf) = fixture();
        let mean_step = |kind| {
            let codes = encode(&ivf, &base, "residual", kind);
            (0..N as u32).map(|id| quant::tier2_range(codes.tier2_record(id), 4).1 as f64).sum::<f64>() / N as f64
        };
        let (direct, residual) = (mean_step(Tier2Kind::Direct), mean_step(Tier2Kind::Residual));
        assert!(residual < direct, "residual step {residual} vs direct {direct}");
    }

    /// Mean recall@10 against exact search for one configuration.
    fn recall(codes: &Codes, ivf: &Ivf, base: &Matrix, queries: &Matrix, kprime: usize, mode: &Rerank) -> f64 {
        let mut st = QueryStats::default();
        let mut found = 0;
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let truth: HashSet<u32> = flat::search(base, q, 10).iter().map(|h| h.id).collect();
            let hits = codes.search(ivf, q, 10, NLIST, kprime, mode, &mut st);
            found += hits.iter().filter(|h| truth.contains(&h.id)).count();
        }
        found as f64 / (10 * queries.len()) as f64
    }

    #[test]
    fn reranking_improves_on_tier1_alone() {
        let (base, queries, ivf) = fixture();
        for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
            let codes = encode(&ivf, &base, "residual", kind);
            let tier1_only = recall(&codes, &ivf, &base, &queries, 200, &Rerank::None);
            let tier2 = recall(&codes, &ivf, &base, &queries, 200, &Rerank::Tier2);
            let exact = recall(&codes, &ivf, &base, &queries, 200, &Rerank::Exact(&base));
            assert!(tier1_only < tier2 && tier2 <= exact, "{kind:?}: {tier1_only} / {tier2} / {exact}");
            assert!(tier2 > 0.8, "{kind:?}: tier-2 recall {tier2}");
        }
    }

    #[test]
    fn stats_describe_the_coded_query() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        let q = queries.row(0);
        let (mut coded, mut exact) = (QueryStats::default(), QueryStats::default());
        let hits = codes.search(&ivf, q, 10, 3, 50, &Rerank::Tier2, &mut coded);
        ivf.search(q, 10, 3, &mut exact);
        assert_eq!(hits.len(), 10);
        // Same routing as the exact path, so the same work counters.
        assert_eq!(
            (coded.lists_probed, coded.codes_scanned, coded.largest_list),
            (exact.lists_probed, exact.codes_scanned, exact.largest_list)
        );
        assert_eq!((coded.candidates, coded.tier2_reads), (50, 50));
        assert_eq!((exact.candidates, exact.tier2_reads, exact.rerank_ns), (0, 0, 0));
        // No tier-2 reads in the other modes; k′ is raised to k; and k′ is
        // capped by what the probed lists hold.
        codes.search(&ivf, q, 10, 3, 50, &Rerank::None, &mut coded);
        assert_eq!((coded.candidates, coded.tier2_reads), (50, 0));
        codes.search(&ivf, q, 10, 3, 1, &Rerank::Exact(&base), &mut coded);
        assert_eq!((coded.candidates, coded.tier2_reads), (10, 0));
        codes.search(&ivf, q, 10, 1, N, &Rerank::Tier2, &mut coded);
        assert_eq!(coded.candidates, coded.codes_scanned);
        assert_eq!(coded.tier2_reads, coded.codes_scanned);
    }

    #[test]
    fn build_flag_computes_codes_and_needs_no_stored_rows() {
        let (base, queries, reference) = fixture();
        let params = CodeParams::default();
        let p = IvfParams { seed: 3, store_rows: false, codes: Some(params), ..IvfParams::new(NLIST, 1.2) };
        let ivf = Ivf::build(&base, &p).unwrap();
        assert!(ivf.vecs.is_none());
        // Same bytes as encoding the same partition afterwards.
        let built = ivf.codes.as_ref().expect("codes requested");
        let later = Codes::encode(&reference, &base, &params);
        assert_eq!(built.tier1, later.tier1);
        assert_eq!(built.scale, later.scale);
        assert_eq!(built.tier2, later.tier2);
        // The coded path runs without the f32 rows.
        let mut st = QueryStats::default();
        let got = ivf.search_coded(queries.row(0), 10, 4, 100, &Rerank::Tier2, &mut st);
        let want = later.search(&reference, queries.row(0), 10, 4, 100, &Rerank::Tier2, &mut st);
        assert_eq!(got, want);
    }

    #[test]
    fn codes_do_not_depend_on_the_thread_count() {
        let (base, _, ivf) = fixture();
        let encode_with = |threads: usize, name: &str| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| encode(&ivf, &base, name, Tier2Kind::Residual))
        };
        for name in ["residual", "rabitq", "global", "residual-noscale"] {
            let (a, b) = (encode_with(1, name), encode_with(5, name));
            assert_eq!(a.tier1, b.tier1, "{name}");
            assert_eq!(a.scale, b.scale, "{name}");
            assert_eq!(a.tier2, b.tier2, "{name}");
        }
    }

    #[test]
    fn encoder_variants_store_what_they_say() {
        let (base, _, ivf) = fixture();
        // Global mean: the stored reference is the mean of all rows.
        let global = encode(&ivf, &base, "global", Tier2Kind::Direct);
        for d in 0..DIM {
            let mean = (0..N).map(|i| base.row(i)[d] as f64).sum::<f64>() / N as f64;
            assert!((global.global_mean[d] as f64 - mean).abs() < 1e-6);
        }
        // No per-vector scale: one value everywhere, the mean α′.
        let default = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        let constant = encode(&ivf, &base, "residual-noscale", Tier2Kind::Direct);
        let mean_alpha = default.scale.iter().map(|a| a.to_f32() as f64).sum::<f64>() / N as f64;
        assert!(constant.scale.iter().all(|&s| s == constant.scale[0]));
        assert!((constant.scale[0].to_f32() as f64 - mean_alpha).abs() < 1e-3 * mean_alpha);
        // ... with the very same sign bits; only the scale differs.
        assert_eq!(constant.tier1, default.tier1);
        // mean|r| is the smaller scale, vector by vector.
        let mean_abs = encode(&ivf, &base, "residual-meanabs", Tier2Kind::Direct);
        assert!(mean_abs.scale.iter().zip(&default.scale).all(|(m, a)| m <= a));
        // The rotation changes the bits but not the routing or the ids.
        let rabitq = encode(&ivf, &base, "rabitq", Tier2Kind::Direct);
        assert_ne!(rabitq.tier1, default.tier1);
        assert!(rabitq.rotation.is_some() && default.rotation.is_none());
    }

    #[test]
    fn default_tier2_is_the_4_bit_residual_code() {
        let p = CodeParams::default();
        assert_eq!((p.encoder, p.tier2, p.tier2_bits), (Encoder::DEFAULT, Some(Tier2Kind::Residual), 4));
    }

    #[test]
    fn tier2_bit_width_is_configurable() {
        // For every supported width and both variants: the record array has
        // the documented size, rerank scores equal decode-then-dot, and the
        // score error against the true inner product shrinks as bits grow.
        let (base, queries, ivf) = fixture();
        let q = queries.row(0);
        let everyone: Vec<Hit> = (0..N as u32).map(|id| Hit { score: 0.0, id }).collect();
        for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
            let mut previous_rmse = f64::INFINITY;
            for bits in quant::TIER2_BITS {
                let params = CodeParams { tier2: Some(kind), tier2_bits: bits, ..CodeParams::default() };
                let codes = Codes::encode(&ivf, &base, &params);
                let record = (DIM * bits as usize).div_ceil(8) + 4;
                assert_eq!((codes.tier2_bytes, codes.tier2.len()), (record, N * record), "{kind:?}, {bits} bits");

                let mut st = QueryStats::default();
                let hits = codes.rerank(&ivf, q, &everyone, N, &Rerank::Tier2, &mut st);
                let mut decoded = vec![0f32; DIM];
                let mut err_sq = 0f64;
                for hit in &hits {
                    quant::tier2_decode(codes.tier2_record(hit.id), bits, &mut decoded);
                    let mut want = dot(&decoded, q);
                    if kind == Tier2Kind::Residual {
                        want += dot(ivf.anchors.row(ivf.list_of[hit.id as usize] as usize), q);
                    }
                    assert!((hit.score - want).abs() < 1e-4, "{kind:?}, {bits} bits, id {}", hit.id);
                    err_sq += ((hit.score - dot(base.row(hit.id as usize), q)) as f64).powi(2);
                }
                let rmse = (err_sq / N as f64).sqrt();
                assert!(rmse < previous_rmse, "{kind:?}: {bits} bits has rmse {rmse}, fewer bits had {previous_rmse}");
                previous_rmse = rmse;
            }
        }
    }

    #[test]
    fn f16_file_build_matches_matrix_build_end_to_end() {
        // The real 8.8M path in miniature: vectors in an f16 file on disk,
        // read through the mmap, rows not stored, codes computed at build
        // time. It must produce the same index and the same codes as
        // building from an f32 matrix that holds the same f16-rounded values.
        let (base, queries, _) = fixture();
        let dir = TempDir::new("search-f16-e2e");
        let path = dir.join("base.f16");
        write_f16(&path, &base.data);
        std::fs::write(dir.join("meta.json"), format!(r#"{{"n": {N}, "dims": {{"base.f16": {DIM}}}}}"#)).unwrap();
        let file = F16Matrix::open_with_meta(&path).unwrap();
        let rounded = file.to_matrix();
        assert_eq!(rounded.data, base.data.iter().map(|&x| f16::from_f32(x).to_f32()).collect::<Vec<_>>());

        let p = IvfParams {
            seed: 3,
            store_rows: false,
            codes: Some(CodeParams::default()),
            ..IvfParams::new(NLIST, 1.2)
        };
        let from_file = Ivf::build(&file, &p).unwrap();
        let from_matrix = Ivf::build(&rounded, &p).unwrap();
        assert!(from_file.vecs.is_none());
        assert_eq!(from_file.ids, from_matrix.ids);
        assert_eq!(from_file.offsets, from_matrix.offsets);
        assert_eq!(from_file.fingerprint, from_matrix.fingerprint);
        assert_eq!(from_file.anchors.data, from_matrix.anchors.data);
        let (a, b) = (from_file.codes.as_ref().unwrap(), from_matrix.codes.as_ref().unwrap());
        assert_eq!(a.tier1, b.tier1);
        assert_eq!(a.scale, b.scale);
        assert_eq!(a.tier2, b.tier2);

        // And the same answers, including an exact rerank straight from the file.
        let mut st = QueryStats::default();
        for qi in 0..5 {
            let q = queries.row(qi);
            for mode in [Rerank::Tier2, Rerank::Exact(&file)] {
                let got = from_file.search_coded(q, 10, 4, 100, &mode, &mut st);
                let want = match mode {
                    Rerank::Exact(_) => from_matrix.search_coded(q, 10, 4, 100, &Rerank::Exact(&rounded), &mut st),
                    _ => from_matrix.search_coded(q, 10, 4, 100, &mode, &mut st),
                };
                assert_eq!(got, want, "query {qi}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "different partition")]
    fn codes_refuse_another_partition() {
        // Same data, same list count, another k-means seed: the arrays have
        // the right sizes, but position j means a different vector.
        let (base, queries, ivf) = fixture();
        let other = Ivf::build(&base, &IvfParams { seed: 4, ..IvfParams::new(NLIST, 1.2) }).unwrap();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        codes.scan(&other, queries.row(0), 4, 50, &mut QueryStats::default());
    }

    #[test]
    #[should_panic(expected = "different number of vectors")]
    fn codes_refuse_an_index_of_another_size() {
        let (base, queries, ivf) = fixture();
        let smaller = Ivf::build(&base.head(N / 2), &IvfParams::new(NLIST, 1.2)).unwrap();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        codes.rerank(&smaller, queries.row(0), &[], 10, &Rerank::None, &mut QueryStats::default());
    }

    #[test]
    #[should_panic(expected = "rows source does not match")]
    fn exact_rerank_refuses_rows_of_another_shape() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Direct);
        let wrong = base.head(N / 2);
        codes.search(&ivf, queries.row(0), 10, 4, 100, &Rerank::Exact(&wrong), &mut QueryStats::default());
    }

    #[test]
    #[should_panic(expected = "power-of-two")]
    fn encoding_refuses_an_encoder_the_dimension_cannot_support() {
        // 24 dimensions: fine for sign codes, not for the Hadamard rotation.
        let mut rng = SplitMix64::new(9);
        let base = Matrix::new(24, (0..200 * 24).map(|_| rng.next_f32_signed()).collect());
        let ivf = Ivf::build(&base, &IvfParams::new(4, 1.2)).unwrap();
        Codes::encode(&ivf, &base, &CodeParams::new(Encoder::from_name("rabitq").unwrap()));
    }
    // --- B4: Searcher, Scratch, budget, dedup --------------------------------

    fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
    }

    #[test]
    fn fixed_budget_probes_the_lists_ivf_route_returns() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        // One scratch for everything: `order` is never reset, and must not
        // need to be.
        let mut scratch = Scratch::new(&searcher);
        for nprobe in [1, 2, 5, NLIST - 1, NLIST, NLIST + 7, 0] {
            for qi in 0..queries.len() {
                let q = queries.row(qi);
                searcher.search(q, &SearchParams::new(Budget::Fixed(nprobe), 50, 10), &mut scratch);
                let want = ivf.route(q, nprobe);
                assert_eq!(scratch.probes(), want.iter().map(|&(_, list)| list).collect::<Vec<_>>(), "nprobe {nprobe}");
                assert_eq!(scratch.best_scores(), want.iter().map(|&(score, _)| score).collect::<Vec<_>>());
                assert_eq!(scratch.stats.lists_probed as usize, nprobe.clamp(1, NLIST));
            }
        }
    }

    #[test]
    fn a_reused_scratch_gives_the_answers_of_a_fresh_one() {
        let (base, queries, ivf) = fixture();
        for (name, kind) in [("residual", Tier2Kind::Residual), ("rabitq", Tier2Kind::Direct), ("hamming", Tier2Kind::Residual)] {
            let codes = encode(&ivf, &base, name, kind);
            let searcher = Searcher::new(&ivf, &codes);
            let mut reused = Scratch::new(&searcher);
            // Different budgets, k′, k and rerank modes back to back on one
            // scratch: nothing of one query may leak into the next (stale
            // anchor dots, stale tables, a stale threshold, leftover hits).
            let shapes = [
                SearchParams::new(Budget::Fixed(3), 80, 10),
                SearchParams { rerank: Rerank::Exact(&base), ..SearchParams::new(Budget::Fixed(NLIST), N, 25) },
                SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(1), 40, 40) },
                SearchParams::new(Budget::Epsilon { eps: 0.1, p_min: 2, p_cap: 9 }, 200, 50),
                SearchParams { dedup: true, prefetch: 0, ..SearchParams::new(Budget::Fixed(5), 60, 5) },
            ];
            for qi in 0..queries.len() {
                let params = &shapes[qi % shapes.len()];
                let q = queries.row(qi);
                let got = bits(searcher.search(q, params, &mut reused));
                let got_stats = reused.stats;
                let mut fresh = Scratch::new(&searcher);
                assert_eq!(got, bits(searcher.search(q, params, &mut fresh)), "{name}, query {qi}");
                let want = fresh.stats;
                assert_eq!(
                    (got_stats.lists_probed, got_stats.codes_scanned, got_stats.largest_list, got_stats.candidates, got_stats.tier2_reads),
                    (want.lists_probed, want.codes_scanned, want.largest_list, want.candidates, want.tier2_reads)
                );
            }
        }
    }

    /// `search` skips the candidate sort when a rerank follows. The result
    /// must be what the staged path (sorted candidates, then rerank) gives.
    #[test]
    fn search_equals_scan_then_rerank() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher);
        let mut st = QueryStats::default();
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let candidates = codes.scan(&ivf, q, 4, 120, &mut st);
            for mode in [Rerank::Tier2, Rerank::Exact(&base), Rerank::None] {
                let want = codes.rerank(&ivf, q, &candidates, 20, &mode, &mut st);
                let params = SearchParams { rerank: mode, ..SearchParams::new(Budget::Fixed(4), 120, 20) };
                assert_eq!(bits(searcher.search(q, &params, &mut scratch)), bits(&want));
                // The candidate *set* is the same either way.
                let mut got: Vec<_> = bits(scratch.candidates());
                let mut all = bits(&candidates);
                got.sort_unstable();
                all.sort_unstable();
                assert_eq!(got, all);
            }
        }
    }

    #[test]
    fn prefetch_distance_changes_no_result() {
        let (base, queries, ivf) = fixture();
        for kind in [Tier2Kind::Direct, Tier2Kind::Residual] {
            let codes = encode(&ivf, &base, "residual", kind);
            let searcher = Searcher::new(&ivf, &codes);
            let mut scratch = Scratch::new(&searcher);
            for qi in 0..queries.len() {
                let q = queries.row(qi);
                let base_params = SearchParams::new(Budget::Fixed(4), 150, 30);
                let off = bits(searcher.search(q, &SearchParams { prefetch: 0, ..base_params }, &mut scratch));
                for ahead in [1, 8, 149, 150, 10_000, usize::MAX] {
                    let on = bits(searcher.search(q, &SearchParams { prefetch: ahead, ..base_params }, &mut scratch));
                    assert_eq!(on, off, "prefetch {ahead}");
                }
            }
        }
    }

    #[test]
    fn epsilon_budget_scans_a_prefix_bounded_by_the_cap() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher);
        let (p_min, p_cap) = (2, 9);
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let all = ivf.route(q, NLIST);
            let mut last = 0;
            for eps in [0.0f32, 0.02, 0.05, 0.1, 0.3, 1.0, 5.0] {
                let params = SearchParams::new(Budget::Epsilon { eps, p_min, p_cap }, 100, 10);
                searcher.search(q, &params, &mut scratch);
                let p = scratch.probes().len();
                // Against the definition, from an independent routing.
                let within = all.iter().filter(|&&(s, _)| s >= all[0].0 - eps).count();
                assert_eq!(p, within.clamp(p_min, p_cap), "query {qi}, eps {eps}");
                // The probed lists are the best p, in order.
                assert_eq!(scratch.probes(), all[..p].iter().map(|&(_, l)| l).collect::<Vec<_>>());
                // Monotone in ε, and the cap bounds the work.
                assert!(p >= last);
                last = p;
                assert!(scratch.stats.codes_scanned as usize <= p_cap * ivf.stats.capacity);
                assert_eq!(scratch.stats.lists_probed as usize, p);
            }
            // ε beyond every gap is Fixed(p_cap), result and work.
            let wide = SearchParams::new(Budget::Epsilon { eps: 5.0, p_min, p_cap }, 100, 10);
            let got = bits(searcher.search(q, &wide, &mut scratch));
            let codes_scanned = scratch.stats.codes_scanned;
            let fixed = bits(searcher.search(q, &SearchParams::new(Budget::Fixed(p_cap), 100, 10), &mut scratch));
            assert_eq!((got, codes_scanned), (fixed, scratch.stats.codes_scanned));
        }
    }

    #[test]
    fn dedup_keeps_the_best_estimate_of_each_id() {
        let hit = |score: f32, id: u32| Hit { score, id };
        let mut c = vec![hit(0.5, 7), hit(0.9, 3), hit(0.7, 7), hit(0.1, 3), hit(0.4, 1), hit(0.7, 7)];
        dedup_by_id(&mut c);
        assert_eq!(c, vec![hit(0.4, 1), hit(0.9, 3), hit(0.7, 7)]);
        let mut empty: Vec<Hit> = Vec::new();
        dedup_by_id(&mut empty);
        assert!(empty.is_empty());
    }

    /// What boundary replication (T2) will produce: the same vector found in
    /// two lists, so twice among the candidates, with two different
    /// estimates. Simulated by doubling a candidate list by hand.
    #[test]
    fn rerank_with_dedup_returns_each_vector_once() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher);
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let unique = searcher.candidates(q, Budget::Fixed(4), 60, &mut scratch).to_vec();
            // Every candidate a second time, with a slightly worse estimate.
            let mut doubled = unique.clone();
            doubled.extend(unique.iter().map(|h| Hit { score: h.score - 0.01, id: h.id }));

            for mode in [Rerank::Tier2, Rerank::Exact(&base), Rerank::None] {
                let params = SearchParams { rerank: mode, ..SearchParams::new(Budget::Fixed(4), 60, 20) };
                let want = bits(searcher.rerank(q, &unique, &params, &mut scratch));

                let with = SearchParams { dedup: true, ..params };
                let got = bits(searcher.rerank(q, &doubled, &with, &mut scratch));
                assert_eq!(got, want, "query {qi}");
                assert_eq!(scratch.stats.candidates as usize, unique.len(), "one candidate per id is reranked");

                // Without it, tier-2 and exact reranks return ids twice.
                if !matches!(mode, Rerank::None) {
                    let ids: Vec<u32> = searcher.rerank(q, &doubled, &params, &mut scratch).iter().map(|h| h.id).collect();
                    let distinct: HashSet<u32> = ids.iter().copied().collect();
                    assert!(distinct.len() < ids.len(), "expected duplicates without dedup");
                }
            }
        }
    }

    /// Without replication no id repeats, so dedup must change nothing.
    #[test]
    fn dedup_is_a_no_op_without_replication() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher);
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            for mode in [Rerank::Tier2, Rerank::Exact(&base), Rerank::None] {
                let params = SearchParams { rerank: mode, ..SearchParams::new(Budget::Fixed(5), 90, 20) };
                let plain = bits(searcher.search(q, &params, &mut scratch));
                let deduped = bits(searcher.search(q, &SearchParams { dedup: true, ..params }, &mut scratch));
                assert_eq!(deduped, plain);
                assert_eq!(scratch.stats.candidates, 90);
            }
        }
    }

    #[test]
    fn searcher_of_uses_the_codes_built_with_the_index() {
        let (base, queries, _) = fixture();
        let p = IvfParams { seed: 3, codes: Some(CodeParams::default()), ..IvfParams::new(NLIST, 1.2) };
        let ivf = Ivf::build(&base, &p).unwrap();
        let searcher = Searcher::of(&ivf);
        let mut scratch = Scratch::with_capacity(&searcher, 100, 10);
        let mut st = QueryStats::default();
        let q = queries.row(0);
        let got = bits(searcher.search(q, &SearchParams::new(Budget::Fixed(4), 100, 10), &mut scratch));
        assert_eq!(got, bits(&ivf.search_coded(q, 10, 4, 100, &Rerank::Tier2, &mut st)));
    }

    #[test]
    #[should_panic(expected = "this Scratch was made for another index")]
    fn a_scratch_of_another_index_is_refused() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let other = Ivf::build(&base, &IvfParams { seed: 3, ..IvfParams::new(NLIST / 2, 1.2) }).unwrap();
        let other_codes = encode(&other, &base, "residual", Tier2Kind::Residual);
        let mut scratch = Scratch::new(&Searcher::new(&other, &other_codes));
        Searcher::new(&ivf, &codes).search(queries.row(0), &SearchParams::new(Budget::Fixed(4), 50, 10), &mut scratch);
    }

    #[test]
    #[should_panic(expected = "k must be at least 1")]
    fn zero_results_is_refused() {
        let (base, queries, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        searcher.search(queries.row(0), &SearchParams::new(Budget::Fixed(4), 50, 0), &mut Scratch::new(&searcher));
    }

    // --- T2: boundary replication -------------------------------------------

    use crate::ivf::{Replication, SecondList};

    const SECOND_LISTS: [SecondList; 2] = [SecondList::Closest, SecondList::Soar { lambda: 1.0 }];

    /// The fixture's data on a replicated partition (same seed, so the same
    /// centroids, home lists and anchors as `fixture()`).
    fn replicated_fixture(beta: f64, second: SecondList) -> (Matrix, Matrix, Ivf) {
        let base = clustered(N, 12, 1);
        let queries = clustered(40, 12, 2);
        let p = IvfParams { seed: 3, replication: Some(Replication::new(beta, second)), ..IvfParams::new(NLIST, 1.2) };
        let ivf = Ivf::build(&base, &p).unwrap();
        assert!(ivf.copies() > 0 && ivf.copies() <= (beta * N as f64) as usize);
        (base, queries, ivf)
    }

    #[test]
    fn a_copy_is_encoded_against_the_anchor_of_its_own_list() {
        let (base, _, plain) = fixture();
        let plain_codes = encode(&plain, &base, "residual", Tier2Kind::Residual);
        for second in SECOND_LISTS {
            let (base, _, ivf) = replicated_fixture(0.15, second);
            let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
            // One code and one scale per stored position, copies included.
            assert_eq!(codes.scale.len(), N + ivf.copies());
            let blocks: usize = (0..NLIST).map(|l| ivf.list_len(l).div_ceil(32)).sum();
            assert_eq!(codes.tier1.len(), blocks * 32 * DIM / 8);
            let mut copies = 0;
            for list in 0..NLIST {
                for j in ivf.offsets[list]..ivf.offsets[list + 1] {
                    let id = ivf.ids[j] as usize;
                    copies += (ivf.list_of[id] as usize != list) as usize;
                    // The residual to the anchor of the list the position is
                    // in: for a copy that is *not* the vector's home anchor.
                    let r: Vec<f32> = base.row(id).iter().zip(ivf.anchors.row(list)).map(|(x, m)| x - m).collect();
                    let code = codes.code(list, j - ivf.offsets[list]);
                    for (i, &ri) in r.iter().enumerate() {
                        assert_eq!(quant::bit(&code, i), ri > 0.0, "position {j}, dim {i}");
                    }
                    let l2: f64 = r.iter().map(|&v| v as f64 * v as f64).sum();
                    let l1: f64 = r.iter().map(|&v| v.abs() as f64).sum();
                    assert_eq!(codes.scale[j], f16::from_f32((l2 / l1) as f32), "position {j}");
                }
            }
            assert_eq!(copies, ivf.copies());
            // Tier 2 is by id against the home anchor, and replication moved
            // neither: the records are those of the unreplicated index.
            assert_eq!(codes.tier2.len(), N * codes.tier2_bytes);
            assert_eq!(&codes.tier2[..], &plain_codes.tier2[..]);
            assert_ne!(codes.partition, plain_codes.partition);
        }
    }

    /// The dedup correctness test of T2: everything probed, everything kept,
    /// exact rerank. Every replicated vector is met twice with two different
    /// tier-1 estimates; the answer must still be exact search, bit for bit.
    #[test]
    fn replicated_exhaustive_probe_with_exact_rerank_is_flat_search() {
        for second in SECOND_LISTS {
            for beta in [0.05, 0.15, 0.6] {
                let (base, queries, ivf) = replicated_fixture(beta, second);
                for name in ["residual", "rabitq", "hamming"] {
                    let codes = encode(&ivf, &base, name, Tier2Kind::Residual);
                    let searcher = Searcher::new(&ivf, &codes);
                    let mut scratch = Scratch::new(&searcher);
                    for qi in 0..queries.len() {
                        let q = queries.row(qi);
                        let params = SearchParams { rerank: Rerank::Exact(&base), ..SearchParams::new(Budget::Fixed(NLIST), N, 50) };
                        let got = bits(searcher.search(q, &params, &mut scratch));
                        assert_eq!(got, bits(&flat::search(&base, q, 50)), "{name}, beta {beta}, query {qi}");
                        let st = scratch.stats;
                        assert_eq!(st.codes_scanned as usize, N + ivf.copies());
                        // Every copy was a duplicate; all N vectors were reranked.
                        assert_eq!((st.duplicate_candidates as usize, st.candidates as usize), (ivf.copies(), N));
                        // k′ beyond N is clamped to N, not to the code count.
                        let over = SearchParams { kprime: 10 * N, ..params };
                        assert_eq!(bits(searcher.search(q, &over, &mut scratch)), got);
                    }
                }
            }
        }
    }

    #[test]
    fn replicated_search_returns_distinct_ids_and_reranks_k_prime_vectors() {
        let (kprime, k) = (120, 30);
        for second in SECOND_LISTS {
            let (base, queries, ivf) = replicated_fixture(0.15, second);
            let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
            let searcher = Searcher::new(&ivf, &codes);
            assert!((searcher.widen() - (1.0 + ivf.copies() as f64 / N as f64)).abs() < 1e-12);
            // The bound: two codes per vector at most, so 2k′ codes always
            // hold k′ distinct ids.
            let exact = searcher.with_widen(2.0);
            let (mut scratch, mut scratch_exact) = (Scratch::new(&searcher), Scratch::new(&exact));
            let (mut duplicates, mut short) = (0, 0);
            for nprobe in [2, 5, NLIST] {
                for qi in 0..queries.len() {
                    let q = queries.row(qi);
                    for mode in [Rerank::Tier2, Rerank::Exact(&base), Rerank::None] {
                        // `dedup: false` is overridden on a replicated index.
                        let params = SearchParams { rerank: mode, dedup: false, ..SearchParams::new(Budget::Fixed(nprobe), kprime, k) };
                        let hits = searcher.search(q, &params, &mut scratch).to_vec();
                        let st = scratch.stats;
                        let distinct: HashSet<u32> = hits.iter().map(|h| h.id).collect();
                        assert_eq!((hits.len(), distinct.len()), (k, k), "nprobe {nprobe}, query {qi}: an id twice");
                        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
                        // At most k′ vectors reach the rerank, and exactly k′
                        // unless duplicates ate more than the widening allows.
                        let width = (kprime as f64 * searcher.widen()).ceil() as usize;
                        // (The probed lists hold more than `width` codes here.)
                        assert_eq!(st.candidates as usize, kprime.min(width - st.duplicate_candidates as usize));
                        if !matches!(mode, Rerank::None) {
                            duplicates += st.duplicate_candidates;
                            short += (kprime - st.candidates as usize > 0) as usize;
                        }
                        if matches!(mode, Rerank::Tier2) {
                            assert_eq!(st.tier2_reads, st.candidates);
                        }

                        // With the bound, exactly k′ distinct vectors, always:
                        // the best k′ by their best estimate.
                        let got = exact.search(q, &params, &mut scratch_exact).to_vec();
                        assert_eq!(scratch_exact.stats.candidates as usize, kprime, "nprobe {nprobe}, query {qi}");
                        let ids: HashSet<u32> = got.iter().map(|h| h.id).collect();
                        assert_eq!(ids.len(), k);
                        // Reference: all codes of the probed lists, best
                        // estimate per id, top k′, then the same rerank.
                        let all = exact.with_widen(2.0);
                        let mut big = Scratch::new(&all);
                        let everything = all.candidates(q, Budget::Fixed(nprobe), N, &mut big).to_vec();
                        let want = bits(all.rerank(q, &everything[..kprime], &params, &mut big));
                        assert_eq!(bits(&got), want, "nprobe {nprobe}, query {qi}");
                    }
                }
            }
            assert!(duplicates > 0, "the test needs queries that meet a vector twice");
            // The default widening is the expected duplicate rate, not a
            // bound: on this fixture some queries do come up short of k′.
            assert!(short > 0, "expected a query with more duplicates than the default widening covers");
        }
    }

    #[test]
    fn replicated_candidates_are_distinct_and_search_is_scan_then_rerank() {
        let (base, queries, ivf) = replicated_fixture(0.15, SecondList::Closest);
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher);
        let mut st = QueryStats::default();
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let candidates = codes.scan(&ivf, q, 6, 90, &mut st);
            let distinct: HashSet<u32> = candidates.iter().map(|h| h.id).collect();
            assert_eq!(distinct.len(), candidates.len());
            assert!(candidates.len() <= 90 && candidates.len() as u32 == st.candidates);
            assert!(candidates.windows(2).all(|w| best_first(&w[0], &w[1]).is_lt()), "best first");
            let want = bits(&codes.rerank(&ivf, q, &candidates, 20, &Rerank::Tier2, &mut st));
            let got = bits(searcher.search(q, &SearchParams::new(Budget::Fixed(6), 90, 20), &mut scratch));
            assert_eq!(got, want, "query {qi}");
            // No rerank: the head of the deduplicated estimate order.
            let none = SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(6), 90, 20) };
            assert_eq!(bits(searcher.search(q, &none, &mut scratch)), bits(&candidates[..20]));
        }
    }

    #[test]
    fn replication_finds_neighbours_the_unreplicated_lists_miss() {
        // Same probes (same centroids), more vectors behind them: with an
        // exact rerank of everything scanned, recall can only go up.
        let (base, queries, plain) = fixture();
        let plain_codes = encode(&plain, &base, "residual", Tier2Kind::Residual);
        let (_, _, ivf) = replicated_fixture(0.15, SecondList::Closest);
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let (a, b) = (Searcher::new(&plain, &plain_codes), Searcher::new(&ivf, &codes));
        let (mut sa, mut sb) = (Scratch::new(&a), Scratch::new(&b));
        let (mut gained, mut scanned) = (0usize, (0u64, 0u64));
        for qi in 0..queries.len() {
            let q = queries.row(qi);
            let truth: HashSet<u32> = flat::search(&base, q, 20).iter().map(|h| h.id).collect();
            for nprobe in [1, 2, 3] {
                let params = SearchParams { rerank: Rerank::Exact(&base), ..SearchParams::new(Budget::Fixed(nprobe), N, 20) };
                let without = a.search(q, &params, &mut sa).iter().filter(|h| truth.contains(&h.id)).count();
                let with = b.search(q, &params, &mut sb).iter().filter(|h| truth.contains(&h.id)).count();
                assert_eq!(sa.probes(), sb.probes());
                assert!(with >= without, "query {qi}, nprobe {nprobe}");
                gained += with - without;
                scanned = (scanned.0 + sa.stats.codes_scanned as u64, scanned.1 + sb.stats.codes_scanned as u64);
            }
        }
        assert!(gained > 0);
        // The price: at most (1 + β) times the codes per probe on average.
        assert!(scanned.1 > scanned.0 && scanned.1 as f64 <= scanned.0 as f64 * 1.5);
    }

    #[test]
    #[should_panic(expected = "another widen factor")]
    fn a_scratch_of_another_widen_factor_is_refused() {
        let (base, queries, ivf) = replicated_fixture(0.15, SecondList::Closest);
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        let mut scratch = Scratch::new(&searcher.with_widen(2.0));
        searcher.search(queries.row(0), &SearchParams::new(Budget::Fixed(4), 50, 10), &mut scratch);
    }

    #[test]
    fn widen_is_one_without_replication() {
        let (base, _, ivf) = fixture();
        let codes = encode(&ivf, &base, "residual", Tier2Kind::Residual);
        let searcher = Searcher::new(&ivf, &codes);
        assert_eq!(searcher.widen(), 1.0);
        assert_eq!(searcher.with_widen(2.0).widen(), 1.0);
    }
}
