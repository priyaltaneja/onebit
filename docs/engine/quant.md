# `src/quant.rs` and `src/search.rs` explained

Milestone B2: 32-byte tier-1 codes, the rerank tier (4 to 8 bits per dimension), and the coded query path. Spec: [PLAN.md](../../PLAN.md) §2.1–2.3 and §2.5. Results: the B2 section of the [README](../../README.md). The partition these codes sit on is described in [ivf.md](ivf.md).

- `src/quant.rs` is per-vector maths with no knowledge of lists or files.
- `src/search.rs` stores the codes for an `Ivf` partition (`Codes`) and answers queries from them.

All numbers quoted here are from dbpedia-100k at 256-d, nlist 100, slack 1.2 (`bench data/dbpedia100k ivfq 100 256 1.2`).

## 1. The idea in six sentences

- Exact scoring reads 1,024 bytes per vector (256 × f32). Tier 1 reads 34: one **sign bit** per dimension plus one f16.
- The bits are the signs of the **residual** `r = x − m`, where `m` is the **anchor**: the mean of the vector's list.
- The query stays in f32. Its score against `x` is estimated as `⟨q, m⟩ + α′ · Σ q_i·(±1)`: one exact dot product per probed list, then one signed sum per code.
- That estimate is noisy (about ±0.04 on scores whose top 50 span 0.17), so it is only used to pick `k′` candidates, a few hundred.
- **Tier 2** re-scores those candidates with a finer code, `b` bits per dimension (default 4: 132 bytes, noise about ±0.006), and returns the top 50.
- Tier 1 is laid out by list because a probe reads whole lists; tier 2 is laid out by id because the rerank reads a few hundred scattered records.

## 2. The tier-1 estimator, derived

Start from an identity. For any reference point `m`:

```
⟨q, x⟩ = ⟨q, m⟩ + ⟨q, x − m⟩ = ⟨q, m⟩ + ⟨q, r⟩
```

- `⟨q, m⟩` is computed **exactly**: `m` is one f32 vector per list, so it costs one dot product per probed list (32 dots at nprobe 32, against about 32,000 codes scanned).
- `⟨q, r⟩` is the part we approximate. All we stored about `r` is its sign vector `s`, with `s_i = +1` if `r_i > 0` and `−1` otherwise, and one number.

Model the residual as "its sign vector, times a length": `r ≈ α·s`. Then

```
⟨q, r⟩ ≈ α · ⟨q, s⟩ = α · Σ_i q_i · s_i = α · Σ_i q_i · (2·b_i − 1)
```

where `b_i ∈ {0, 1}` is the stored bit. Putting the two parts together:

```
⟨q, x⟩ ≈ ⟨q, m⟩ + α · Σ_i q_i · (2·b_i − 1)
```

In the code: `quant::binarize` packs the bits, `quant::asym_score_scalar` computes `Σ q_i·(2b_i − 1)`, and `quant::estimate(reference_dot, scale, sign_dot)` is the one fused multiply-add that combines them. "Asymmetric" means the query keeps full precision and only the stored side is binary.

**Bit packing.** Bit `i` lives in byte `i / 8` at position `i % 8` (LSB-first), so dimension 0 is the lowest bit of byte 0. B3's nibble lookup tables depend on this: the low nibble of byte `j` covers dimensions `8j..8j+4`. A coordinate that is exactly 0 gets bit 0 (treated as negative); any fixed rule works as long as encoder and estimator agree.

## 3. Why α′ = ‖r‖² / ‖r‖₁

The model `r ≈ α·s` leaves `α` free. Two natural choices:

| | Definition | What it optimises |
|---|---|---|
| **α′** (ours) | `‖r‖² / ‖r‖₁` | the *inner-product estimate* is exact when `q ∥ r` |
| mean abs (row 4b) | `‖r‖₁ / D` | the *reconstruction* `‖r − α·s‖²` is minimal |

**Derivation of α′.** Ask for the estimate to be exact for a query pointing along `r`. Take `q = r`:

```
true:      ⟨r, r⟩ = ‖r‖²
estimate:  α · ⟨r, s⟩ = α · Σ |r_i| = α · ‖r‖₁        (r_i · sign(r_i) = |r_i|)
```

Setting them equal gives `α′ = ‖r‖² / ‖r‖₁`. The estimate is linear in `q`, so it is then exact for every `q = t·r`, any length, either sign. `alpha_prime_is_exact_for_queries_parallel_to_r` tests exactly this.

**Derivation of mean abs.** Minimise `‖r − α·s‖² = ‖r‖² − 2α‖r‖₁ + α²·D` over `α`: the derivative is zero at `α = ‖r‖₁ / D`.

**How far apart they are.** Their ratio is `(‖r‖₁/D) / (‖r‖²/‖r‖₁) = ‖r‖₁² / (D·‖r‖²)`.

- By Cauchy–Schwarz this is at most 1, with equality only when all `|r_i|` are equal. So mean abs is always the smaller scale.
- For Gaussian-like coordinates it is `(E|z|)² / E[z²] = 2/π ≈ 0.64`. `mean_abs_shrinks_gaussian_residuals_by_two_over_pi` checks that.

So mean abs under-estimates `⟨q, r⟩` by about 36% for the queries that matter (the ones near `x`).

**Why the shrink matters.** Inside one list it would not: every candidate shares the same `⟨q, m⟩`, and multiplying all residual terms by 0.64 is close to a monotone change. But the heap compares candidates from *different* lists. Each has its own exact `⟨q, m⟩`, added to a residual term that has been shrunk. A vector with a small anchor score and a large residual score is pushed down relative to one with the opposite split.

**Measured** (nprobe 32):

| Scale | slope of estimate vs truth | RMSE | tier-1-only recall@50 |
|---|---:|---:|---:|
| α′ | 1.000 | 0.0406 | 0.573 |
| mean abs | 0.758 | 0.0366 | 0.565 |
| one constant for all vectors (row 4c) | 1.001 | 0.0408 | 0.561 |

- The slope is over the whole score, of which the anchor part is exact, which is why it is 0.76 and not 0.64.
- Mean abs has the *lower* RMSE and the *lower* recall. Shrinking an estimate towards zero always reduces its variance; that is what least squares buys. Ranking needs the residual term in the same units as the anchor term, and that is what α′ buys.
- The difference is small on this data: 0.8 points with no rerank, under half a point after reranking 500 candidates.

**Storage.** α′ is stored as f16: 11 significant bits, so rounding to nearest is a relative error of at most 2⁻¹¹ (half a unit in the last place), on a term whose own noise is around 10%.

**Zero residual.** If `x` equals its anchor, `‖r‖₁ = 0`. The scale is defined as 0, and the estimate becomes `⟨q, m⟩`, which is then the exact score.

## 4. Why residuals against anchors

Three choices of reference point, in ablation order:

| Row | Reference | What the bits describe |
|---|---|---|
| 1 | nothing: `sign(x)` | which orthant `x` is in (Exa 2024) |
| 2 | global mean `g` | `x` relative to the centre of the collection |
| 3 | list anchor `m` (default) | `x` relative to the centre of its own list |

- A sign bit splits space at zero along each axis. It carries the most information when about half the vectors fall on each side. Embeddings have a common offset (the collection mean is not zero), so some raw sign bits are nearly constant. Subtracting the global mean re-centres the split.
- Subtracting the *list* mean goes further: vectors in one list are similar by construction, so relative to the origin (or to the global mean) they share most of their sign pattern. Relative to their own mean, the bits describe what distinguishes one list member from another, which is what ranking inside the list needs.
- The residual is also shorter than `x`: averaged over a list, `‖r‖² = 1 − ‖m‖²`. That is about 0.74 here, so `‖r‖ ≈ 0.86` (estimated from the mean cosine to centroid, 0.51; not measured directly). The 1-bit noise is proportional to `‖r‖`, and the part of the score carried by `m` is exact.
- The anchor is the **un-normalised mean of the list's final members**, not the unit centroid used for routing. The mean minimises the summed squared residual. Encoding against the unit centroid instead would leave a constant offset of about `(‖m‖ − 1)·ĉ` in every residual of the list: energy spent on something all members share.

**Cost at query time:** one extra dot product per probed list. The lookup tables of B3 depend only on `q`, not on the list, because the anchor enters through `⟨q, m⟩` and never touches the bits.

**Measured** (nprobe 32, tier-1 only → after exact rerank of 500): raw 0.537 → 0.940; global mean 0.545 → 0.944; anchor 0.573 → 0.956. The order is as predicted; the gaps are a few points. dbpedia-100k is weakly clustered (mean cosine to centroid 0.51), so a list's members are not that similar and the anchor removes less than it would on tighter lists.

## 5. What RaBitQ adds, and how the default differs

RaBitQ (Gao & Long, SIGMOD 2024) in its own terms:

1. Normalise the residual: `o = r / ‖r‖`.
2. Pick a random rotation `P`. The codebook is the rotated hypercube: the `2^D` unit vectors `P·x̄` with `x̄ ∈ {±1/√D}^D`.
3. Quantise `o` to the nearest codebook vector `ō`. That is `x̄ = sign(P⁻¹·o) / √D`: rotate back, take signs.
4. Estimate `⟨o, q⟩ ≈ ⟨ō, q⟩ / ⟨ō, o⟩`. The denominator is the **correction factor**: one number per vector, computed at index time.

**The estimator is our α′.** Work in the rotated frame, `r̃ = P⁻¹·r` and `q̃ = P⁻¹·q` (rotations preserve inner products and lengths):

```
⟨ō, q⟩ = ⟨x̄, q̃⟩ = (1/√D) · Σ q̃_i · s_i
⟨ō, o⟩ = ⟨x̄, r̃⟩ / ‖r‖ = ‖r̃‖₁ / (√D · ‖r‖)

⟨q, r⟩ = ‖r‖ · ⟨o, q⟩ ≈ ‖r‖ · ⟨ō, q⟩ / ⟨ō, o⟩ = (‖r̃‖² / ‖r̃‖₁) · Σ q̃_i · s_i
```

So RaBitQ is: rotate the residual, take signs, scale by α′ of the rotated residual. `rabitq_paper_form_equals_alpha_prime_form` checks the two forms give the same number. In the code, the `rabitq` encoder is the default with `rotate: true`; nothing else changes.

**What the rotation buys.**

- **Unbiasedness.** Over a uniformly random `P`, `E[⟨ō, q⟩ / ⟨ō, o⟩] = ⟨o, q⟩` for every fixed pair. Sketch: split `q` into its part along `o` and its part `q⊥` orthogonal to `o`. The first contributes exactly `⟨o, q⟩`. The second contributes `⟨ō, q⊥⟩ / ⟨ō, o⟩`, and a uniformly random rotation is equally likely to send `q⊥` to `−q⊥` while leaving `o` alone, so that term averages to zero. `rabitq_estimator_is_unbiased_over_rotations` checks it on one awkward pair (90% of the residual's energy in 8 coordinates) over 4,000 seeds, within a 4-standard-error interval.
- **An error bound that holds for every vector.** With high probability,
  `|⟨ō, q⟩/⟨ō, o⟩ − ⟨o, q⟩| ≤ sqrt((1 − ⟨ō, o⟩²) / ⟨ō, o⟩²) · ε₀ / √(D − 1)`
  for unit `q`, where `⟨ō, o⟩` concentrates around 0.8 and the paper uses `ε₀ = 1.9`. The error shrinks as `1/√D`, which is asymptotically optimal for D bits.
- **Plugging in our numbers:** one standard deviation is about `sqrt(0.36/0.64) / √255 ≈ 0.047` on unit vectors, times `‖r‖ ≈ 0.86`, so about 0.040 in score units. The measured RMSE is 0.0401 with the rotation and 0.0406 without.

**Without the rotation** (our default) the estimator is deterministic. It is exact for `q ∥ r` by construction, but for a particular `(q, r)` it has a fixed error that no averaging removes, and a residual whose energy sits in a few coordinates is described badly by its signs (`⟨r, s⟩/(‖r‖√D)` far below 0.8). The rotation spreads the energy over all coordinates so that every vector looks typical.

**Why the default has no rotation.**

- Measured, the rotation changes little here: tier-1-only recall@50 0.579 vs 0.573, and after reranking 500 candidates 0.9552 vs 0.9558. The residuals of this embedding model are evidently already well spread.
- It saves a transform per query and per vector at build time. That saving is small (see below), so this is a judgement call that the MS MARCO ablation should revisit.

**Implementation: `Rotation`.**

- `P⁻¹` is three rounds of "flip random signs, then Walsh–Hadamard": `R = (H/√D)·S₃·(H/√D)·S₂·(H/√D)·S₁`. Each factor is orthonormal, so `R` is.
- `fwht` is the in-place fast Walsh–Hadamard transform: `log₂ D` passes of sums and differences, `D·log₂ D` additions (2,048 at D = 256) instead of `D²` multiplications (65,536) for a dense rotation matrix. `H·H = D·I`, so `H/√D` is its own inverse.
- This is not a uniformly random rotation, so the unbiasedness proof does not strictly apply. Three rounds are the standard substitute (Andoni et al. 2015), and the statistical test passes with them.
- D must be a power of two. 256 is.

**The query is rotated once per query, not once per list.** Euclidean RaBitQ rotates `q − c` for each cluster centre. For inner products the anchor term is split off first and computed exactly in the original frame, and the residual term needs only `R·q`, which does not depend on the list.

**What we do not use from the paper:** the error bound as a pruning rule (skip a candidate whose upper bound is below the heap threshold). Our tier 2 re-ranks a fixed `k′` instead.

## 6. Hamming scoring (row 6)

Reduce the query to sign bits too. For two sign vectors `s` and `t` with Hamming distance `h`:

```
Σ s_i · t_i = (D − h)·(+1) + h·(−1) = D − 2h
```

`quant::hamming` is `popcount(a xor b)`, eight bytes at a time; `quant::sign_agreement` is `D − 2h`. To get back to an inner-product estimate, model the query like the vectors, `q ≈ β·sign(q)` with `β = mean|q|`, so `Σ q_i s_i ≈ β·(D − 2h)`.

Three variants:

| Row | Stored bits | Query bits | Estimate |
|---|---|---|---|
| 6 | `sign(x − m)` | `sign(q − m)`, per list | `⟨q, m⟩ + α′·β·(D − 2h)`, `β = mean|q − m|` |
| 6b | `sign(x − m)` | `sign(q)`, once | `⟨q, m⟩ + α′·β·(D − 2h)`, `β = mean|q|` |
| 6c | `sign(x)` | `sign(q)`, once | `c·β·(D − 2h)`: ranking by `−h` (Exa's symmetric baseline) |

Row 6 binarises the query exactly as the vectors were, but it drops a term: `⟨q, r⟩ = ⟨m, r⟩ + ⟨q − m, r⟩`, and only the second part is estimated. `⟨m, r⟩` averages to zero over a list (the anchor is the mean) but is not zero for an individual vector.

**Measured** (nprobe 32, tier-1 only): 0.386 (row 6), 0.411 (6b), 0.372 (6c), against 0.573 for the f32 query. The best Hamming row (6b) needs 1,000 candidates to keep 0.92 of the true top-50; the f32 query keeps 0.96 with 500.

## 7. Tier 2: b-bit scalar quantisation

The bit width `b` is a parameter, one of 4, 5, 6 or 8 (`quant::TIER2_BITS`, `CodeParams::tier2_bits`). Everything below is the same code for every width; only the number of grid levels changes.

**Encoding** (`tier2_encode`). For one vector `v` (256-d):

1. `lo` = min of `v` rounded **down** to f16; `hi` = max rounded **up** to f16.
2. `step = (hi − lo) / (2^b − 1)`. The grid is the `2^b` values `lo + step·c`, `c = 0..2^b − 1`.
3. Each coordinate becomes `c_i = round((v_i − lo) / step)`, a `b`-bit code.

Record: `[lo: f16][hi: f16][⌈D·b/8⌉ bytes of codes]`.

| b | Levels | Record at D = 256 |
|---:|---:|---:|
| 4 | 16 | 132 B |
| 5 | 32 | 164 B |
| 6 | 64 | 196 B |
| 8 | 256 | 260 B |

**Bit packing.** The codes are one little-endian bit stream with no gaps:

- code `i` occupies stream bits `i·b .. (i+1)·b`, lowest bit first;
- stream bit `k` is bit `k % 8` of payload byte `k / 8`.

What that means per width:

- **4 bits:** dimension `2j` is the low nibble of byte `j`, dimension `2j+1` the high nibble.
- **8 bits:** one byte per dimension.
- **5 and 6 bits:** a code may straddle two bytes. Example at 5 bits, codes 0, 31, 1, 30: the bytes are `1110_0000`, `0000_0111`, `0000_1111` (`tier2_bit_stream_layout` checks exactly this).
- If `D·b` is not a multiple of 8, the unused top bits of the last byte are zero. At D = 256 every width fills its bytes exactly.

Writing (`tier2_encode`): an accumulator collects codes at increasing bit positions and flushes each full byte. Reading (`CodeReader`, an iterator): the accumulator holds loaded-but-unused bits; when fewer than `b` remain it loads one more byte above them, then hands out the low `b` bits. One byte is always enough because `b ≤ 8`.

Why one generic stream instead of a layout per width: one encoder, one reader and one test cover all four, and the two widths with a natural layout (4 and 8) come out as that layout anyway. A SIMD scorer would want its own unpacking per width; that is a later optimisation and does not change the bytes.

**Error bound.** Every coordinate lies inside `[lo, hi]`, so its nearest grid point is at most `step/2` away. That is why the end points are rounded *outwards*: `f16::from_f32` rounds to nearest, and if `lo` landed above the true minimum the smallest coordinate would fall off the grid. `f16_floor` / `f16_ceil` step one f16 in the right direction when needed.

**Range safety.** f16 stops at ±65504. A value beyond that would round to ±infinity and make the step, and every score, infinite or NaN. `f16_ceil` / `f16_floor` clamp to the largest finite f16 instead (the coordinate is then clipped to the end of the grid), and `tier2_range` has a `debug_assert` that the stored range is finite. Unit-norm embeddings are nowhere near this.

**Decode-free scoring** (`tier2_score`), identical for every width:

```
⟨q, decode⟩ = Σ_i q_i·(lo + step·c_i) = lo·Σ_i q_i + step·Σ_i q_i·c_i
```

- `Σ q_i` depends only on the query: computed once per query.
- Per record: one sum of `q_i · c_i` over the payload, two multiplies, one add. No reconstruction buffer, no per-vector table.

**Expected error.** Rounding to a grid of spacing `step` leaves an error roughly uniform in `±step/2`, with standard deviation `step/√12` per coordinate. The score error is `Σ q_i·e_i`; with independent errors and `‖q‖ = 1` its standard deviation is `step/√12`. One more bit roughly halves the step, so it halves the error.

**Residual variant** (`Tier2Kind::Residual`, the default). Encode `r = x − m` instead of `x`; score = `⟨q, m⟩ + tier2_score(q, record)`. The residual has a smaller range, so the grid is 17% finer at the same `b`. Costs: a lookup of the candidate's list (`Ivf::list_of[id]`) and one anchor dot product per distinct list among the candidates (cached per query).

**The ceiling test.** Re-rank the *exact* 256-d top-500 with tier 2 alone; require recall@50 ≥ 0.97.

| Variant | b | Bytes | mean step | predicted σ = step/√12 | measured score RMSE | Recall@50 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| of `x` | 4 | 132 | 0.02455 | 0.00709 | 0.00709 | 0.9149 | fail |
| of `x` | 5 | 164 | 0.01188 | 0.00343 | 0.00341 | 0.9578 | fail |
| of `x` | 6 | 196 | 0.00585 | 0.00169 | 0.00169 | 0.9780 | pass |
| of `x` | 8 | 260 | 0.00144 | 0.00042 | 0.00042 | 0.9942 | pass |
| of `x − m` (default) | 4 | 132 | 0.02035 | 0.00587 | 0.00575 | 0.9302 | fail |
| of `x − m` | 5 | 164 | 0.00985 | 0.00284 | 0.00278 | 0.9644 | fail |
| of `x − m` | 6 | 196 | 0.00484 | 0.00140 | 0.00137 | 0.9821 | pass |
| of `x − m` | 8 | 260 | 0.00120 | 0.00035 | 0.00034 | 0.9950 | pass |

- The mean score gap between ranks 50 and 51 is 0.00075. The 4-bit noise is about 8 times that (residual) to 9 times that (direct); at 6 bits it is about twice the gap, and that is enough for 0.98.
- Each row is the same for the top-100, top-200 and top-1000: the loss is swaps right at the rank-50 boundary, not good candidates buried deep. A larger `k′` cannot fix it; only a smaller error can.
- `scripts/tier2_bits_whatif.py` repeats the direct rows in numpy, independently of the engine, and agrees to 0.0001.

**Which width ships.** The default stays the 4-bit residual code until this test is repeated on MS MARCO (B5); the rule is "the smallest `b` that reaches 0.97 there". dbpedia cannot decide it: the verdict depends on the rank-50 score gap, which is a property of the model and the collection.

## 8. Memory layout

`search::Codes`, for N vectors at D = 256:

| Array | Order | Bytes per vector | Read by |
|---|---|---:|---|
| `tier1` | list (CSR, same positions as `Ivf::ids`) | 32 | the scan: every vector of every probed list |
| `scale` (α′, f16) | list | 2 | the scan |
| `Ivf::ids` (u32) | list | 4 | the scan |
| **hot total** | | **38** | PLAN target ≤ 40 |
| `tier2` | **id** | 132 at b = 4 (164 / 196 / 260 at b = 5 / 6 / 8) | the rerank: `k′` records per query |
| `Ivf::list_of` (u32) | id | 4 | the rerank, residual tier 2 only |

- Tier 1 is in list order so that a probe is one sequential read.
- Tier 2 is in id order because the rerank reads a few hundred records chosen by id, wherever they are; and when boundary replication (T2) puts a vector in two lists, it should still have one tier-2 record.
- At 8.8M vectors: hot 336 MB; tier 2 1.17 / 1.45 / 1.73 / 2.30 GB at b = 4 / 5 / 6 / 8.
- **Pairing check.** `Codes` and `Ivf` are separate values, so that several encoders can share one partition. Position `j` of `tier1` only means something with that index's `ids` and `offsets`, so `Ivf` carries a `fingerprint` (FNV-1a over `nlist`, `offsets` and `ids`, hashed once at build time), `Codes` remembers the one it was encoded for, and `scan` and `rerank` assert that it matches and that there is one scale per vector of the index. Two integer comparisons per call.

**Tier-1 layout since B3.** `tier1` is no longer row-major: each list is stored as 32-code *transposed* blocks, padded to a whole block, with `block_offsets` marking where each list starts ([kernel.md](kernel.md) §4 has the bit map). Three places know that layout: pass 1 of `Codes::encode` (write, via `kernel::pack_blocks`), `Codes::read_code` (un-transpose one code, for the scalar reference paths and tests), and `Codes::scan_list` (the only loop that scores codes). The routing, the heap and the rerank did not move.

## 9. The query path

`Codes::search` = `scan` then `rerank`.

**`scan(ivf, q, nprobe, kprime)`**

1. `Ivf::route`: score all centroids, keep the best `nprobe` lists.
2. Per-query preparation: rotate `q` if the codes are rotated; for `SignRaw` Hamming, binarise it.
3. For each probed list, best first: `reference_dot = ⟨q, m⟩` (one dot), then `scan_list` pushes `estimate(reference_dot, α′_j, Σ q_i s_i)` for every code into a `TopK` of size `k′`.
4. Return the candidates sorted best first. `TopK` breaks ties by id, so the order is a strict total order and the candidates for a smaller `k′` are a prefix of those for a larger one.

**`rerank(ivf, q, candidates, k, mode)`**

| Mode | What it does | Used for |
|---|---|---|
| `Rerank::Tier2` | `tier2_score` per candidate (+ anchor dot for the residual variant) | the production path |
| `Rerank::Exact(&dyn Rows)` | exact dot with the full-precision row read by id (f32 matrix or mmap'd f16); asserts the source has the index's row count and dimension | the ceiling for any rerank tier |
| `Rerank::None` | first `k` candidates as they are | isolating tier-1 quality |

`rerank` takes any candidate list. The ceiling test feeds it the exact top-500 instead of tier-1 output.

**Stats** (`QueryStats`): `kprime` (candidates handed to the rerank), `tier2_reads`, `scan_ns` (includes the per-list anchor dots and query preparation), `rerank_ns`, next to B1's `lists_probed`, `codes_scanned`, `largest_list`, `centroid_ns`.

**Since B3** the scan of every f32-query encoder runs the u8 lookup-table kernel by default (`Codes::tier1_scan`; about 2 ns per code against about 100 for the scalar estimator, see [kernel.md](kernel.md)), and `QueryStats` has `lut_ns` for the table build, which `scan_ns` no longer includes. The numbers in this document are from the scalar estimator; the kernel changes recall@50 by at most 0.02 points on this data.

**Not done yet:** `search` allocates its heaps and buffers per call (B4's `Scratch`).

## 10. Encoder variants as four axes

`quant::Encoder` is four independent choices, so each ablation row is the default with one or two knobs turned:

| Axis | Values |
|---|---|
| `reference` | `Zero`, `GlobalMean`, `Anchor` |
| `scale` | `AlphaPrime`, `MeanAbs`, `Constant` |
| `rotate` | `false`, `true` |
| `query` | `Float`, `SignRaw`, `SignCentred` |

`Scale::Constant` is "no per-vector scale": every vector uses the mean α′ of the collection. A constant is still needed so the residual term is in the same units as `⟨q, m⟩`; what the variant gives up is the 2 bytes of per-vector information. (Scale 1 would not do: for a unit query the sign sum varies by about ±1 between vectors, while anchor terms differ by about 0.1, so the anchor term would be drowned.)

`Encoder::PRESETS` names the ten rows: `raw`, `raw-scaled`, `global`, `residual`, `residual-meanabs`, `residual-noscale`, `rabitq`, `hamming`, `hamming-q0`, `hamming-raw`.

`Encoder::validate(dim)` says whether a combination can run at a dimension (sign codes need a multiple of 8; the rotation needs a power of two; rotation plus a binarised query is not implemented). `Codes::encode` calls it, and the bench calls it for every requested encoder before building anything, so a bad request fails before any result line is written.

## 11. Tests

| Property | Test |
|---|---|
| LSB-first packing, round trip | `packing_is_lsb_first`, `packing_round_trips` |
| Scalar estimator = `Σ q_i(2b_i − 1)` | `scalar_estimator_equals_its_definition` |
| α′ exact for `q ∥ r` | `alpha_prime_is_exact_for_queries_parallel_to_r` |
| mean abs ≤ α′; ratio 2/π for Gaussian | `mean_abs_never_exceeds_alpha_prime`, `mean_abs_shrinks_gaussian_residuals_by_two_over_pi` |
| FWHT = matrix definition; orthonormal, self-inverse up to D | `fwht_matches_the_matrix_definition`, `fwht_is_orthonormal_up_to_scale` |
| Rotation preserves inner products | `rotation_preserves_inner_products` |
| RaBitQ paper form = α′ form | `rabitq_paper_form_equals_alpha_prime_form` |
| RaBitQ unbiased over rotations | `rabitq_estimator_is_unbiased_over_rotations` |
| Hamming: `D − 2h` = sign dot; 0 on equal codes | `hamming_matches_the_estimator_on_sign_queries`, `hamming_identity_on_equal_and_opposite_codes` |
| Tier-2 error ≤ step/2, every bit width | `tier2_error_is_at_most_half_a_step` |
| Tier-2 score = decode then dot, every bit width | `tier2_score_matches_decode_then_dot` |
| Tier-2 bit-stream layout at 4, 5, 6, 8 bits | `tier2_bit_stream_layout` |
| Tier-2 range stays finite beyond f16's range | `tier2_range_stays_finite_for_huge_values` |
| Stored codes = the definition, per vector | `search::one_code_per_vector_in_list_order` |
| Scan scores = the documented estimator, for all ten presets, recomputed from the raw vectors | `search::scan_scores_are_the_documented_estimator_for_every_preset` |
| f16 file → mmap → build without rows → codes = the same from a `Matrix` | `search::f16_file_build_matches_matrix_build_end_to_end` |
| Codes refuse another partition, another size, or mismatched exact rows | `search::codes_refuse_another_partition` and neighbours |
| Probe all + keep all + exact rerank = flat search, bit for bit | `search::exact_rerank_of_all_candidates_is_flat_search` |
| Codes independent of thread count | `search::codes_do_not_depend_on_the_thread_count` |

## 12. Deviations from PLAN.md, and why

- **The 4-bit tier-2 ceiling test fails** (0.915 direct, 0.930 residual, target 0.97). PLAN §2.2 anticipated this. Fallback 1 (residual) is not enough on its own. PLAN's fallback 2 was "8-bit"; the code has a configurable width instead (4, 5, 6, 8), and on dbpedia 6 bits is the smallest that passes. The default stays the 4-bit residual code until the MS MARCO test (B5) picks the smallest passing width.
- **The default tier 2 is the residual code**, not PLAN's code of `x`: it is better at every width for the same bytes.
- **`search.rs` exists already.** PLAN schedules it for B4. B2 needs somewhere to put the code store and the coded path; B4 grows this file (`Scratch`, zero allocation, partial sort).
- **Tier-1 codes were row-major in B2.** B3 replaced that with 32-code transposed blocks, padded per list ([kernel.md](kernel.md)). Nothing is 64-byte aligned yet.
- **Three Hamming rows instead of one**, and a `raw-scaled` row. They separate "binarising the query" from "which reference the query is binarised against".
- **"No scale" means one constant scale**, not scale 1 (section 10).
- **The rotation is 3 × (sign flips + FWHT)**, a structured stand-in for RaBitQ's dense random rotation.
- **`scan_ns` includes the anchor dots.** PLAN §2.5 lists "anchors and lookup table" as its own stage. Since B3 the table build is timed separately (`lut_ns`); the anchor dots are still inside `scan_ns`.
- **`Ivf` gained `list_of`** (id → list, 4 bytes per vector, warm), needed by residual tier 2.

## 13. Likely interview questions

**Why keep the query in float when the documents are binary?**
The query is one vector; keeping it exact costs nothing in memory. Binarising it too throws away its magnitudes and costs 16–20 points of tier-1 recall here (section 6). The asymmetric sum is as cheap as Hamming once it is done with nibble lookup tables (B3).

**Why is the anchor term exact but the residual term approximate?**
There are `nlist` anchors and N residuals. Exact anchors cost `nlist × 1 KB` in total and one dot per probed list. Exact residuals would be the original data.

**Why α′ and not the least-squares scale?**
Least squares minimises reconstruction error and shrinks the residual term by `‖r‖₁²/(D‖r‖²)`, about 2/π. We add that term to an exact anchor term and compare across lists, so the two must be in the same units. α′ makes the estimate exact for `q ∥ r`. Measured: least squares has lower RMSE and lower recall (section 3).

**Is the default estimator unbiased?**
Not in RaBitQ's sense: there is no randomness to average over, so each `(q, r)` has a fixed error. Averaged over data it shows no scale bias (slope 1.000 against true scores). RaBitQ gets per-pair unbiasedness from the random rotation.

**What exactly is RaBitQ's correction factor?**
`1/⟨ō, o⟩`, where `ō` is the quantised unit residual. Multiplied by `‖r‖` it equals α′ of the rotated residual (section 5). It corrects for the fact that the code vector is not parallel to the residual: on average `⟨ō, o⟩ ≈ 0.8`.

**Why does `⟨ō, o⟩` concentrate around 0.8?**
`⟨ō, o⟩ = ‖r̃‖₁ / (√D‖r̃‖)`. For Gaussian-like coordinates `‖r̃‖₁ ≈ D·σ·√(2/π)` and `‖r̃‖ ≈ √D·σ`, so the ratio is `√(2/π) ≈ 0.80`.

**How many bits of error does one bit per dimension leave?**
Standard deviation about `0.75·‖r‖/√D` on a unit query: 0.040 here, against a top-50 score spread of 0.17. Enough to shortlist, not to rank; hence the rerank tier.

**Why min/max per vector in tier 2, not a global range?**
A global range must cover the widest vector, so every narrower vector wastes levels. Per-vector range costs 4 bytes in 132. (The model card's own recipe is a global ±0.18 range; not compared here.)

**Why round the minimum down and the maximum up?**
So every coordinate is inside the grid and the half-step bound holds. Round-to-nearest could put `lo` above the true minimum.

**Why does tier 2 fail the ceiling test, and what would fix it?**
At 4 bits its score noise (0.007) is about nine times the gap between ranks 50 and 51 (0.00075). Noise scales with `1/(2^b − 1)`: 6 bits gives 0.0017 and recall 0.978 (0.982 for the residual code), 8 bits 0.0004 and 0.994. The other lever is to shrink the range instead of adding bits (clipping, or the residual variant, which bought 1.5 points at 4 bits). Which width ships is decided on MS MARCO: the smallest that reaches 0.97.

**How are 5- and 6-bit codes stored?**
As one little-endian bit stream: code `i` at bits `i·b..(i+1)·b`. The reader keeps a small accumulator of unread bits and loads a byte when it runs short. 4-bit and 8-bit records come out as plain nibbles and bytes under the same rule.

**Why is tier 2 stored by id and tier 1 by list?**
Access pattern. A probe reads every code of a list: sequential, prefetcher-friendly. The rerank reads a few hundred records scattered over all probed lists; no order makes those contiguous, so use the one that survives replication with a single copy.

**What does a query cost in memory traffic?**
At nprobe 32 on this index: 32,105 codes × 38 B ≈ 1.2 MB for the scan, plus `k′` × 132 B (66 KB at `k′` = 500; 98 KB with 6-bit records) for the rerank, against 32.9 MB for exact rows in the same lists.

**What is the "seam" for B3?**
`Codes::scan_list`: given a list, `⟨q, m⟩`, and the query, push one estimate per code. Since B3 it hands f32-query encoders to the SIMD kernel, which does the same from transposed 32-code blocks with u8 lookup tables ([kernel.md](kernel.md)). The scalar version stays (`Tier1Scan::Estimator`) as the reference the kernel is tested against, and as the Hamming path.
