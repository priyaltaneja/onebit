//! The coded search path: milestone B2 of PLAN.md (§2.2, §2.5).
//!
//! [`crate::ivf`] decides *which list* each vector lives in. This file decides
//! *what is stored* for it and how a query is answered from that:
//!
//! ```text
//!   route          score all centroids, pick nprobe lists        (Ivf::route)
//!   tier-1 scan    per probed list: s_m = ⟨q, anchor⟩ once, then
//!                  estimate = s_m + α′ · Σ q_i·(2b_i − 1) per 32-byte code,
//!                  into a bounded heap of k′ candidates           (Codes::scan)
//!   rerank         re-score the k′ candidates with the b-bit
//!                  tier-2 record (or exact rows, or not at all),
//!                  return the best k                              (Codes::rerank)
//! ```
//!
//! **Memory layout** ([`Codes`]).
//!
//! | array    | order      | bytes per vector | touched by |
//! |----------|------------|------------------|------------|
//! | `tier1`  | list (CSR) | D/8 = 32         | the scan: every vector of every probed list |
//! | `scale`  | list (CSR) | 2 (f16)          | the scan |
//! | `tier2`  | **id**     | D·b/8 + 4 = 132 at b = 4 (164 / 196 / 260 at b = 5 / 6 / 8) | the rerank: k′ records per query |
//!
//! Tier 1 is in list order because a probe reads a whole list front to back.
//! Tier 2 is in id order because the rerank reads a few hundred records chosen
//! by id; and once boundary replication (T2) stores a vector in two lists, its
//! tier-2 record must still exist only once.
//!
//! **Seam for B3.** `tier1` is row-major here: code `j` is bytes
//! `j·32..(j+1)·32`. The SIMD kernel wants 32-code *transposed* blocks. The
//! only code that knows the row-major layout is [`Codes::code`] (read) and
//! the tier-1 pass of [`Codes::encode`] (write), and the only loop that scores
//! codes is `Codes::scan_list`. B3 replaces those three; nothing else moves.

use crate::flat::dot;
use crate::io::Rows;
use crate::ivf::{Ivf, QueryStats};
use crate::quant::{self, Encoder, QueryMode, Reference, Rotation, Scale};
use crate::topk::{Hit, TopK};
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
    /// The default tier 2 is the **4-bit residual** code (132 B at D = 256).
    /// It fails the 0.97 ceiling test on dbpedia (0.930), so it is a
    /// placeholder: the MS MARCO ceiling test (B5) picks the smallest bit
    /// width that passes, and this default changes to that.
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

/// Tier-1 codes and tier-2 records for one [`Ivf`] partition.
pub struct Codes {
    pub params: CodeParams,
    pub dim: usize,
    /// Bytes per tier-1 code (`dim / 8`).
    pub code_bytes: usize,
    /// Tier-1 sign codes in list order, row-major: position `j` (the same `j`
    /// that indexes `Ivf::ids`) owns bytes `j·code_bytes..(j+1)·code_bytes`.
    /// With replication off every vector has exactly one code.
    pub tier1: Vec<u8>,
    /// Per-code scale (α′ by default) in list order, as f16.
    pub scale: Vec<f16>,
    /// Mean of all vectors; empty unless the encoder's reference is
    /// [`Reference::GlobalMean`].
    pub global_mean: Vec<f32>,
    /// The rotation, when the encoder uses one.
    pub rotation: Option<Rotation>,
    /// Bytes per tier-2 record (`ceil(dim · tier2_bits / 8) + 4`).
    pub tier2_bytes: usize,
    /// Tier-2 records **by id**: vector `id` owns bytes
    /// `id·tier2_bytes..(id+1)·tier2_bytes`. Empty when tier 2 was skipped.
    pub tier2: Vec<u8>,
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
        assert_eq!((n, dim), (ivf.ids.len(), ivf.dim), "rows do not match the index they are encoded for");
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
        // (B3 seam: this is the write side of the row-major layout.)
        let mut tier1 = vec![0u8; n * code_bytes];
        let mut scale = vec![0f32; n];
        let per_code = tier1.par_chunks_mut(code_bytes).zip(scale.par_iter_mut()).zip(ivf.ids.par_iter());
        per_code.for_each_init(
            || vec![0f32; dim],
            |r, ((code, scale), &id)| {
                rows.row_into(id as usize, r);
                if let Some(m) = reference_row(enc.reference, &global_mean, ivf, ivf.list_of[id as usize]) {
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
            let mean = (scale.iter().map(|&a| a as f64).sum::<f64>() / n as f64) as f32;
            scale.fill(mean);
        }
        // f16 keeps 11 significant bits, so rounding to the nearest one is a
        // relative error of at most 2^-11 (half a unit in the last place), on
        // a term that is itself a 1-bit estimate.
        let scale: Vec<f16> = scale.into_iter().map(f16::from_f32).collect();

        // --- Pass 2: tier 2, in id order.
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
            tier1,
            scale,
            global_mean,
            rotation,
            tier2_bytes,
            tier2,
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
        assert_eq!(
            self.tier1.len(),
            ivf.ids.len() * self.code_bytes,
            "these codes hold a different number of vectors than the index"
        );
        assert_eq!(self.partition, ivf.fingerprint, "these codes were encoded for a different partition");
    }

    /// The tier-1 code at list position `j`. (B3 seam: the read side of the
    /// row-major layout.)
    #[inline]
    pub fn code(&self, j: usize) -> &[u8] {
        &self.tier1[j * self.code_bytes..(j + 1) * self.code_bytes]
    }

    /// The tier-2 record of vector `id`.
    #[inline]
    pub fn tier2_record(&self, id: u32) -> &[u8] {
        &self.tier2[id as usize * self.tier2_bytes..(id as usize + 1) * self.tier2_bytes]
    }

    /// Bytes per vector the scan touches: code + scale + id. PLAN §1's "hot
    /// memory" (target ≤ 40).
    pub fn hot_bytes_per_vector(&self) -> usize {
        self.code_bytes + size_of::<f16>() + size_of::<u32>()
    }

    /// Score every code of one list and push the estimates into `top`.
    ///
    /// `reference_dot` is the exact part of the score, `⟨q, reference⟩`, the
    /// same for the whole list. `query` is the per-code part.
    ///
    /// **B3 seam.** This loop is what the block kernel replaces: same inputs,
    /// same pushes, 32 codes at a time from transposed blocks.
    fn scan_list(&self, ivf: &Ivf, list: usize, reference_dot: f32, query: &ListQuery, top: &mut TopK) {
        for j in ivf.offsets[list]..ivf.offsets[list + 1] {
            let code = self.code(j);
            // Σ q_i·s_i: from the f32 query, or from a Hamming distance when
            // the query has been reduced to sign bits too.
            let sign_dot = match query {
                ListQuery::Float(q) => quant::asym_score_scalar(q, code),
                ListQuery::Bits { code: q_code, beta } => {
                    beta * quant::sign_agreement(quant::hamming(q_code, code), self.dim)
                }
            };
            top.push(quant::estimate(reference_dot, self.scale[j].to_f32(), sign_dot), ivf.ids[j]);
        }
    }

    /// Stages 1 and 2: route, then scan the probed lists with tier-1 codes.
    /// Returns the best `kprime` candidates by estimated score, best first
    /// (ties by lower id), with the estimate in [`Hit::score`]. Overwrites
    /// `stats`.
    ///
    /// The candidates for a smaller `kprime` are a prefix of the candidates
    /// for a larger one (the order is a strict total order), which lets an
    /// experiment scan once and evaluate several `k′`.
    pub fn scan(&self, ivf: &Ivf, q: &[f32], nprobe: usize, kprime: usize, stats: &mut QueryStats) -> Vec<Hit> {
        assert_eq!(q.len(), self.dim, "query dimension mismatch");
        self.check_pairing(ivf);
        let enc = self.params.encoder;

        let t0 = Instant::now();
        let probes = ivf.route(q, nprobe);
        let t1 = Instant::now();

        // --- Per-query preparation.
        // RaBitQ: the codes describe rotated residuals, so compare them with
        // the rotated query. Once per query: R·q does not depend on the list.
        let mut rotated = Vec::new();
        let q_scan: &[f32] = match &self.rotation {
            Some(rot) => {
                rotated.extend_from_slice(q);
                rot.apply(&mut rotated);
                &rotated
            }
            None => q,
        };
        // Hamming modes: the query's own sign code and its scale β = mean|q|,
        // the least-squares scale of "q ≈ β·sign(q)". `SignRaw` computes them
        // once here; `SignCentred` recomputes them per list below.
        let mut q_code = vec![0u8; self.code_bytes];
        let mut beta = 0f32;
        let mut centred = Vec::new();
        if enc.query == QueryMode::SignRaw {
            quant::binarize(q_scan, &mut q_code);
            beta = quant::mean_abs(q_scan);
        }

        // --- Scan, most promising list first.
        let mut top = TopK::new(kprime);
        let (mut scanned, mut largest) = (0usize, 0usize);
        for &(_, list) in &probes {
            let reference = reference_row(enc.reference, &self.global_mean, ivf, list);
            // The exact term: one dot product per probed list.
            let reference_dot = reference.map_or(0.0, |m| dot(m, q));

            if enc.query == QueryMode::SignCentred {
                // Binarise the query the way this list's vectors were:
                // sign(q − reference). Note what this drops: ⟨q, r⟩ =
                // ⟨reference, r⟩ + ⟨q − reference, r⟩, and only the second
                // part is estimated. The first averages to zero over a list
                // (the anchor is the list mean) but is not zero per vector.
                centred.clear();
                centred.extend_from_slice(q);
                if let Some(m) = reference {
                    subtract(&mut centred, m);
                }
                quant::binarize(&centred, &mut q_code);
                beta = quant::mean_abs(&centred);
            }
            let query = match enc.query {
                QueryMode::Float => ListQuery::Float(q_scan),
                QueryMode::SignRaw | QueryMode::SignCentred => ListQuery::Bits { code: &q_code, beta },
            };

            let list = list as usize;
            self.scan_list(ivf, list, reference_dot, &query, &mut top);
            scanned += ivf.list_len(list);
            largest = largest.max(ivf.list_len(list));
        }
        // Seam for T2 (replication): a vector stored in two lists would
        // appear twice here; sort by id and keep the max before reranking.
        let candidates = top.into_sorted();
        let t2 = Instant::now();

        *stats = QueryStats {
            lists_probed: probes.len() as u32,
            codes_scanned: scanned as u32,
            largest_list: largest as u32,
            kprime: candidates.len() as u32,
            centroid_ns: (t1 - t0).as_nanos() as u64,
            scan_ns: (t2 - t1).as_nanos() as u64,
            ..QueryStats::default()
        };
        candidates
    }

    /// Stage 3: re-score `candidates` and return the best `k`, best first
    /// (ties by lower id). Sets `stats.tier2_reads` and `stats.rerank_ns`,
    /// leaves the other fields alone.
    ///
    /// The candidates can come from [`Codes::scan`] or from anywhere else:
    /// the tier-2 ceiling test feeds it the exact top-500.
    pub fn rerank(
        &self,
        ivf: &Ivf,
        q: &[f32],
        candidates: &[Hit],
        k: usize,
        mode: &Rerank,
        stats: &mut QueryStats,
    ) -> Vec<Hit> {
        assert_eq!(q.len(), self.dim, "query dimension mismatch");
        self.check_pairing(ivf);
        let t = Instant::now();
        let mut tier2_reads = 0;
        let hits = match mode {
            // Candidates are already sorted by estimate.
            Rerank::None => candidates[..k.min(candidates.len())].to_vec(),
            Rerank::Tier2 => {
                let kind = self.params.tier2.expect("these codes were built without tier 2");
                let bits = self.params.tier2_bits;
                // Σ q_i, the query-only half of the decode-free score.
                let q_sum: f32 = q.iter().sum();
                // Residual records need ⟨q, anchor⟩ of each candidate's list.
                // Computed on first use and remembered: candidates come from
                // at most nprobe lists. NaN marks "not computed yet".
                let mut anchor_dot = match kind {
                    Tier2Kind::Residual => vec![f32::NAN; ivf.nlist],
                    Tier2Kind::Direct => Vec::new(),
                };
                let mut top = TopK::new(k);
                for c in candidates {
                    let mut score = quant::tier2_score(q, q_sum, bits, self.tier2_record(c.id));
                    if kind == Tier2Kind::Residual {
                        let list = ivf.list_of[c.id as usize] as usize;
                        if anchor_dot[list].is_nan() {
                            anchor_dot[list] = dot(ivf.anchors.row(list), q);
                        }
                        score += anchor_dot[list];
                    }
                    top.push(score, c.id);
                }
                tier2_reads = candidates.len();
                top.into_sorted()
            }
            Rerank::Exact(rows) => {
                // Candidate ids index straight into `rows`, so it must be the
                // collection this index was built from.
                assert_eq!(
                    (rows.len(), rows.dim()),
                    (ivf.ids.len(), self.dim),
                    "exact rerank: the rows source does not match the index (rows, dim)"
                );
                let mut x = vec![0f32; self.dim];
                let mut top = TopK::new(k);
                for c in candidates {
                    rows.row_into(c.id as usize, &mut x);
                    // Same argument order as flat::search, so the bits match.
                    top.push(dot(&x, q), c.id);
                }
                top.into_sorted()
            }
        };
        stats.tier2_reads = tier2_reads as u32;
        stats.rerank_ns = t.elapsed().as_nanos() as u64;
        hits
    }

    /// The whole coded query: route, tier-1 scan into `kprime` candidates,
    /// rerank, top `k`. `kprime` is raised to `k` if it is smaller (there is
    /// no way to return k results from fewer candidates).
    ///
    /// Allocation: the heaps, the candidate list and a few query-sized
    /// buffers are allocated per call. PLAN §2.5's zero-allocation rule
    /// arrives with the per-worker `Scratch` in B4.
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
        let candidates = self.scan(ivf, q, nprobe, kprime.max(k), stats);
        self.rerank(ivf, q, &candidates, k, mode, stats)
    }
}

/// The query as one list's scan sees it.
enum ListQuery<'a> {
    /// f32 query (rotated if the codes are): asymmetric scoring.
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
        assert_eq!(codes.tier1.len(), N * DIM / 8);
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
                for (i, &ri) in r.iter().enumerate() {
                    assert_eq!(quant::bit(codes.code(j), i), ri > 0.0, "position {j}, dim {i}");
                }
                let l2: f64 = r.iter().map(|&v| v as f64 * v as f64).sum();
                let l1: f64 = r.iter().map(|&v| v.abs() as f64).sum();
                assert_eq!(codes.scale[j], f16::from_f32((l2 / l1) as f32), "position {j}");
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
            let codes = encode(&ivf, &base, name, Tier2Kind::Direct);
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
        assert_eq!((coded.kprime, coded.tier2_reads), (50, 50));
        assert_eq!((exact.kprime, exact.tier2_reads, exact.rerank_ns), (0, 0, 0));
        // No tier-2 reads in the other modes; k′ is raised to k; and k′ is
        // capped by what the probed lists hold.
        codes.search(&ivf, q, 10, 3, 50, &Rerank::None, &mut coded);
        assert_eq!((coded.kprime, coded.tier2_reads), (50, 0));
        codes.search(&ivf, q, 10, 3, 1, &Rerank::Exact(&base), &mut coded);
        assert_eq!((coded.kprime, coded.tier2_reads), (10, 0));
        codes.search(&ivf, q, 10, 1, N, &Rerank::Tier2, &mut coded);
        assert_eq!(coded.kprime, coded.codes_scanned);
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
}
