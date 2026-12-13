# `src/kernel.rs` explained

Milestone B3: the tier-1 scan kernel. Spec: [PLAN.md](../../PLAN.md) §2.4. Results: the B3 section of the [README](../../README.md). The codes it scans and the estimator it implements are derived in [quant.md](quant.md); the lists they sit in are described in [ivf.md](ivf.md).

- `src/kernel.rs` is the block layout, the lookup tables and the three block scorers (scalar, NEON, AVX2). It knows nothing about the index.
- `src/search.rs` stores the tier-1 codes in the kernel's layout and calls it once per probed list.
- `src/bin/kernelbench.rs` is the microbenchmark; `bench … ivfk` is the end-to-end recall check.

Every measured number here was taken on an Apple M5 laptop while an embedding job and several desktop applications were running. Treat all throughput figures as **provisional**.

## 1. The idea in six sentences

- The scan computes `score = s_m + α′ · Σ_i q_i·s_i` for every code of every probed list, where `s_i = ±1` is the code's bit `i`. Doing the sum one dimension at a time costs about 100 ns per code.
- Cut the 256 dimensions into 64 groups of 4. A code's 4 bits in a group can only spell 16 patterns, so the group's contribution to the sum is one of 16 numbers that depend only on the query. Precompute them: 64 small **lookup tables** per query.
- Round the table entries to **bytes**. A 16-entry byte table is exactly one 128-bit register, and one instruction (`TBL` on ARM, `PSHUFB` on x86) performs 16 lookups in it at once.
- For those 16 lookups to be 16 *different codes*, the register of indices must hold the same 4-bit group of 16 codes. So codes are stored **transposed**, 32 to a 1 KB block.
- Sums of 64 bytes fit in **u16**. Per block, the 32 sums are converted to float, scaled and offset with two fused multiply-adds, and compared with the heap's worst kept score.
- Only codes that pass that comparison (a few percent) are pushed into the heap.

The result: about 2 ns per code instead of about 100, with scores that differ from the exact f32 sum by about 0.0005 RMS (the 1-bit estimate itself is off by about 0.04).

## 2. The lookup-table trick

Take the sum over dimensions and group it four at a time:

```
Σ_{i<256} q_i·s_i  =  Σ_{j<64} ( q_{4j}·s_{4j} + q_{4j+1}·s_{4j+1} + q_{4j+2}·s_{4j+2} + q_{4j+3}·s_{4j+3} )
```

The bracket depends on the query (fixed for the whole scan) and on four bits of the code. Call those four bits the code's **nibble** `j`, a number `n` from 0 to 15, where bit `b` of `n` is the code's bit for dimension `4j + b`. Then the bracket is

```
T_j[n] = Σ_{b<4} q_{4j+b} · (2·bit_b(n) − 1)
```

and the whole sum is 64 table reads: `Σ_j T_j[nibble_j]`.

**Worked example.** Suppose dimensions 0..4 of the query are `(0.5, −0.25, 2.0, 1.0)`.

| `n` (binary) | signs for dims 0, 1, 2, 3 | `T_0[n]` |
|---|---|---:|
| `0000` | − − − − | −0.5 + 0.25 − 2.0 − 1.0 = −3.25 |
| `0101` | + − + − | 0.5 + 0.25 + 2.0 − 1.0 = 1.75 |
| `1111` | + + + + | 0.5 − 0.25 + 2.0 + 1.0 = 3.25 |

(Read `n` right to left: its lowest bit is dimension 0.) This is the test `f32_table_entries_are_the_definition`.

**Code.** `LutF32::new` builds the 64 tables: for each group of four query values, 16 sums of four signed terms (three additions each, so 64 × 16 × 3 = 3,072 additions per query). `LutF32::score` reads them for one row-major code; `LutF32::score_block` for a transposed block. This is rung 2 of the ladder (section 12). It is not fast (64 dependent memory reads per code); it exists to separate "is the table idea right" from "is the byte rounding right".

**Where the nibbles are in a stored code.** `quant::binarize` packs dimension `i` at bit `i % 8` of byte `i / 8`. So byte `k` holds dimensions `8k..8k+8`: its low half is nibble `2k` (dimensions `8k..8k+4`) and its high half is nibble `2k + 1`. Bit `b` of a nibble is dimension `4j + b`. Nothing about the code format had to change for the tables to work; that is why B2 chose LSB-first packing.

## 3. Why 4 bits per group and 16 entries per table

The group size is set by the hardware, not by taste.

- **16 entries × 1 byte = 128 bits = one NEON register.** `TBL` (`vqtbl1q_u8`) takes a 16-byte table and 16 one-byte indices and returns 16 looked-up bytes. `PSHUFB` (`_mm_shuffle_epi8`) is the same operation on x86. A 4-bit index is the largest that addresses a table living in one register.
- **Groups of 8 bits** would need 256-entry tables: 32 tables × 256 bytes = 8 KB per query. No instruction looks up 16 bytes in a 256-byte table at once, so each lookup becomes a memory read, one per code per group. That is the scalar speed again.
- **Groups of 2 bits** would have 4-entry tables and twice as many lookups for the same sum.

So 4 bits is the largest group for which "look up 16 codes" is a single register-to-register instruction with no memory access.

**Table memory.** 64 tables × 16 bytes = 1 KB per query, read on every block: it stays in L1.

## 4. The block layout

`TBL` looks up 16 indices that sit in one register. For that to mean "nibble `j` of 16 different codes", the 16 nibbles must be stored next to each other. Row-major codes are the opposite: all 64 nibbles of one code are adjacent. So the codes are **transposed**: stored nibble position by nibble position instead of code by code.

Two nibbles fit in a byte, so one 16-byte register holds nibble `j` of **32** codes: 16 in the low halves and 16 in the high halves. That fixes the block size.

```
one block = 32 codes = 64 nibble positions × 16 bytes = 1,024 bytes (the same bits as 32 row-major codes)

            byte 0        byte 1               byte 15
position 0  [s16 | s0 ]   [s17 | s1 ]   ...    [s31 | s15]     ← nibble 0 (dims 0..4)   of slots 0..31
position 1  [s16 | s0 ]   [s17 | s1 ]   ...    [s31 | s15]     ← nibble 1 (dims 4..8)   of slots 0..31
   ...
position 63 [s16 | s0 ]   [s17 | s1 ]   ...    [s31 | s15]     ← nibble 63 (dims 252..256)

[high half | low half] of one byte; "s5" = the code in slot 5 of the block
```

The exact map, which `write_code` implements and `dimension_i_of_slot_t_lives_where_the_docs_say` tests one bit at a time:

```
dimension i of the code in slot t   →   block byte 16·(i/4) + (t % 16),   bit (i % 4) + 4·(t / 16)
```

- `i / 4` is the nibble position `j`, `i % 4` the bit inside the nibble.
- Slots 0..16 use the low half of bytes 0..16; slots 16..32 use the high half of the same bytes.
- Slot `t` of a list's block `b` is the list's position `32b + t`. The order of codes in a list is unchanged, so `ids` and scales line up with slots without any permutation. (PLAN §2.4 notes that FAISS's AVX2 fast-scan permutes the code order, 0, 8, 1, 9, …, to suit its lane handling. We keep the plain order; the AVX2 kernel in section 9 does not need a permutation.)

**Functions.** `write_code(block, slot, code)` ORs one row-major code into a zeroed slot. `read_code` is its inverse. `pack_blocks_into` transposes a whole list into its preallocated blocks.

**Padding.** A list of `n` codes takes `⌈n/32⌉` blocks. The unused slots of the last block are zero bits. They have no scale and no id: `Codes::scale` and `Ivf::ids` are not padded. Section 8 explains how the kernel keeps them out of the results.

**One layout, not two.** `Codes::tier1` holds only the blocks. Two scalar paths want a row-major code: the f32 reference estimator and the three Hamming presets. They call `Codes::read_code`, which un-transposes one code (64 nibble moves) into a scratch buffer. A second, row-major copy would make those paths slightly faster and would double the hot memory, for paths that are a test oracle and an ablation. Measured: the scalar estimator scan at nprobe 32 took 3.87 ms per query on row-major codes in B2 and takes 3.6 ms now, so the un-transpose is lost in the noise of the 100 ns estimator.

## 5. Byte tables: the rounding and its error bound

`TBL` returns bytes, so the f32 tables must become u8 tables. `LutU8::quantise`:

```
lo_j    = min_n T_j[n]                           the offset of table j
Δ       = max_j ( max T_j − min T_j ) / 255      one step, shared by all 64 tables
u8_j[n] = round( (T_j[n] − lo_j) / Δ )           an integer in 0..=255
C       = Σ_j lo_j                               one number per query

Σ_j T_j[nibble_j]  ≈  Σ_j ( Δ·u8_j[nibble_j] + lo_j )  =  Δ · acc + C        acc = Σ_j u8_j[nibble_j]
```

**Why one shared Δ.** Because the step is the same for every table, the bytes of different tables are in the same unit and can be added as plain integers; the multiplication by `Δ` happens once per code, after the sum. A step per table would use the 8 bits of narrow tables better but would need a multiply inside the loop for each of the 64 lookups.

**Why the offsets may differ per table.** `lo_j` is added once for every code regardless of which entry was read, so the 64 offsets collapse into one constant `C`. Subtracting each table's own minimum makes every table start at 0 and wastes no range on a shared offset.

**Useful facts** (tested in `u8_tables_follow_the_formulas`): `min T_j = −(|q_{4j}| + … + |q_{4j+3}|)`, attained by the nibble whose bits are the opposite of the query's signs; so `C = −‖q‖₁` and table `j`'s range is `2·Σ|q|` over its four dimensions. The widest table reaches 255; narrower tables use fewer levels.

**Hard bound.** Rounding to the nearest integer moves a value by at most half a step: `|Δ·u8_j[n] + lo_j − T_j[n]| ≤ Δ/2` for every entry. A code reads 64 entries, so

```
| (Δ·acc + C) − Σ_j T_j[nibble_j] |  ≤  64 · Δ/2  =  32Δ          in general (D/8)·Δ
```

The score multiplies this sum by `α′`, so the score error is at most `α′ · 32Δ`.

**Typical size.** The worst case needs all 64 rounding errors to have the same sign. If they are independent and uniform in `[−Δ/2, +Δ/2]`, each has variance `Δ²/12`, the sum of 64 has variance `64Δ²/12`, and the RMS error is `Δ·√(64/12) ≈ 2.31Δ`; times `α′` for the score.

**On dbpedia** (printed by `bench … ivfk`): mean `Δ` = 0.00322, mean `α′` = 0.0670.

- RMS error, from the model at the means: `0.0670 × 0.00322 × 2.31` ≈ **0.0005**.
- Hard bound for a code with the mean `α′` under a query with the mean `Δ`: `0.0670 × 0.00322 × 32` = 0.0069. This is a typical bound, not the largest one.
- Hard bound for *any* code and query of this run, `max α′ × max Δ × 32`: **0.0134**.

The tier-1 estimate itself has RMSE 0.04 against the true score ([quant.md](quant.md)): the table rounding is about 1/80 of the noise that is already there in RMS terms, and a third of it even in the worst case. Section 13 shows it does not move recall.

**Tests.** `u8_error_is_within_the_hard_bound` (property test: no code exceeds 32Δα′, plus half a step of slack for f32 rounding in both paths) and `u8_error_rms_matches_the_uniform_rounding_model` (40,000 codes: RMS below PLAN's limit of 3Δα′, and within 0.3 of the model's 2.31).

**Edge cases.** An all-zero query has `Δ = 0`; every byte is then set to 0 and the score is exactly `s_m`. The cast `as u8` saturates, so an entry that float rounding pushed to 255.0001 is 255. The code divides by `Δ` rather than multiplying by a precomputed `1/Δ`: the reciprocal is rounded once and the product again, which can move a value that sits almost exactly half-way between two integers to the wrong side; one division is correctly rounded. It is 1,024 divisions per query.

**Invariants.** The fields of `LutU8` and `LutF32` are private (only `delta()` is exposed, for reports), so only `quantise` can build a `LutU8`, and it asserts what the kernels rely on: a positive, **even** number of tables (the AVX2 kernel loads two per register; an odd count would leave the last one unread), at most `MAX_DIM / 4` of them (the u16 sums cannot wrap, section 6), and finite `Δ`, `C` and `C + Δ·255·(D/4)` (section 8).

## 6. Why u16 sums, and how much room there is

`acc` adds 64 bytes of at most 255: the largest possible value is `64 × 255 = 16,320`. A u16 holds 65,535, so there is a factor of four of headroom at D = 256.

- **Not u8.** A u8 sum overflows after two entries. Some product-quantisation scan kernels add table bytes with *saturating* u8 adds and accept the clipping. We do not: PLAN §2.4 forbids partial u8 accumulation because entries reach 255 by construction (the widest table always does), and a clipped sum would break the error bound.
- **Not u32.** A 128-bit register holds 8 u16 lanes or 4 u32 lanes. u32 sums would need twice as many accumulator registers and twice as many widening adds per position, for range that is never used.
- **The limit.** `(D/4) × 255 ≤ 65,535` gives `D ≤ 1,028`. `kernel::MAX_DIM` is 1,024 and `LutU8::quantise` asserts it. `Codes::encode` falls back to the scalar estimator for larger dimensions. `u16_sums_have_headroom_in_the_worst_case` drives all-255 tables through every kernel at D = 256 (sum 16,320) and D = 1,024 (sum 65,280).

## 7. The NEON kernel, instruction by instruction

`neon::score_block` scores one block. It has three stages.

### 7.1 Integer stage (64 iterations, one per nibble position)

Four accumulator registers of eight u16 lanes each: `acc[0]` = slots 0..8, `acc[1]` = 8..16, `acc[2]` = 16..24, `acc[3]` = 24..32.

| # | intrinsic | instruction | what it does |
|---|---|---|---|
| 1 | `vld1q_u8(codes)` | `LDR q` | load the 16 code bytes of this position: nibble `j` of all 32 slots |
| 2 | `vld1q_u8(table)` | `LDR q` | load table `j`: 16 bytes |
| 3 | `vandq_u8(codes, 0x0F)` | `AND` | keep the low halves: 16 indices for slots 0..16 |
| 4 | `vshrq_n_u8(codes, 4)` | `USHR` | shift each byte right by 4: 16 indices for slots 16..32 |
| 5 | `vqtbl1q_u8(table, low)` | `TBL` | 16 lookups: `out[c] = table[low[c]]` |
| 6 | `vqtbl1q_u8(table, high)` | `TBL` | 16 lookups for the other 16 slots |
| 7 | `vaddw_u8(acc[0], low half of 5)` | `UADDW` | widen 8 bytes to u16 and add: slots 0..8 |
| 8 | `vaddw_high_u8(acc[1], 5)` | `UADDW2` | the same for the upper 8 bytes: slots 8..16 |
| 9 | `vaddw_u8(acc[2], low half of 6)` | `UADDW` | slots 16..24 |
| 10 | `vaddw_high_u8(acc[3], 6)` | `UADDW2` | slots 24..32 |

Eight arithmetic instructions and two loads per position; `vget_low_u8` is free (it is a register view). Over a block: 512 arithmetic instructions and 128 loads for 32 codes, i.e. 16 instructions per code. The compiler unrolls the loop by two and emits exactly this sequence (checked in the disassembly; the loads become two `LDP`).

`TBL` needs indices below 16 to index a 16-byte table (an index of 16 or more returns 0). Both index vectors are below 16 by construction: one was masked with `0x0F`, the other is a byte shifted right by 4.

### 7.2 Float stage (8 iterations, 4 slots each)

| intrinsic | instruction | what it does |
|---|---|---|
| `vmovl_u16` / `vmovl_high_u16` | `USHLL` / `USHLL2` | 4 of the u16 sums → u32 |
| `vcvtq_f32_u32` | `UCVTF` | u32 → f32. Exact: every integer below 2²⁴ is an f32 |
| `vld1_u16` + `vcvt_f32_f16` | `LDR d` + `FCVTL` | load 4 scales (f16) and widen to f32. Exact |
| `vfmaq_f32(C, Δ, sums)` | `FMLA` | `sign_dot = C + Δ·acc`, one rounding |
| `vfmaq_f32(s_m, α′, sign_dot)` | `FMLA` | `score = s_m + α′·sign_dot`, one rounding |
| `vst1q_f32` | `STR q` | store the 4 scores |
| `vcgeq_f32(score, threshold)` | `FCMGE` | all-ones in a lane where `score ≥ threshold`, else zero |

About 8 instructions per 4 slots, 64 per block.

**Why this is bit-identical to scalar.** The scalar kernel computes `quant::estimate(s_m, α′, Δ.mul_add(acc, C))`, i.e. the same two fused multiply-adds with the same operands. IEEE 754 defines the result of an FMA as the exact value of `a·b + c` rounded once, so there is exactly one correct answer and every conforming implementation returns it. The steps before it (integer sums, integer → float, f16 → f32) are exact. So no step has any freedom, and the scalar and SIMD scores are the same 32 bits. If either side computed `a*b + c` with two roundings instead, the low bit would differ now and then; a mutation that does exactly that makes four tests fail.

### 7.3 Mask stage: NEON has no `movemask`

x86 has an instruction that collects one bit per lane into an integer. NEON does not. After the float stage there are eight registers of four u32 lanes, each lane all-ones or all-zeros. Each lane is 32 copies of one bit, so most of it can be discarded with narrowing steps:

| step | intrinsic | effect | bits per slot |
|---|---|---|---:|
| start | | lanes of `0xFFFFFFFF` or `0` | 32 |
| 1 | `vuzp1q_u16(a, b)` | keep the even u16 lanes of two registers = the low half of every u32 | 16 |
| 2 | `vuzp1q_u8(a, b)` | keep the even bytes of two registers = the low byte of every u16 | 8 |
| 3 | `vshrn_n_u16(x, 4)` | view the 16 bytes as 8 u16, shift each right by 4, keep the low 8 bits | 4 |
| 4 | `vget_lane_u64` | move the 8 bytes to a general register | |

Step 3 is the trick. Two adjacent mask bytes `B0, B1` form the u16 `B1·256 + B0`. Shifted right by 4 and truncated to 8 bits, that leaves the high nibble of `B0` and the low nibble of `B1`: one nibble from each byte, in order. Sixteen slots become a 64-bit integer with **one nibble per slot**: `0xF` where the slot survives, `0x0` where it does not.

A block is two such integers (slots 0..16 and 16..32). To walk the survivors, `scan_list` keeps one bit per nibble (`& 0x1111…`), clears the nibbles of padded slots, and loops: `t = trailing_zeros / 4`, push, clear the lowest set bit (`m &= m − 1`). Most blocks have no survivor and the loop body never runs.

`neon::to_bits` converts the nibble masks to one bit per slot. It is only used by `Kernel::score_block` (tests, diagnostics); the scan uses the nibbles directly.

## 8. Threshold and padding

**Threshold.** `TopK::threshold()` is the worst score the heap currently keeps (−∞ until it holds `k′` hits). A candidate below it cannot enter. A candidate *equal* to it can (it wins the tie if its id is lower), so the kernel's test is `score ≥ threshold`, not `>`.

The threshold is read **once per block**. Pushes inside the block can only raise it, so the value used is never too high: the mask lets through everything the up-to-date threshold would, plus possibly a few that `TopK::push` then rejects. Nothing that belongs in the heap is dropped. `threshold_stage_keeps_everything_the_heap_would` checks this against an oracle that pushes every score with no mask, with many exact ties and a threshold that rises across twelve lists.

**No block skipping.** One could hope to skip a whole block when no code in it can beat the threshold. That needs an upper bound on the block's scores, and `score = s_m + α′·sign_dot` with a different `α′` per code has no useful one without reading the block (PLAN §2.4).

**Padding.** PLAN describes padded slots as "id `u32::MAX`, score −∞". The implementation is stricter and simpler: the survivor mask is ANDed with a mask of the slots that exist (`low_bits(valid)` or `low_nibbles(valid)`, from the list length) before anything is pushed. A padded slot's score is computed (the kernel does not branch on it) and then never looked at, and no id is read for it, so no placeholder id is needed and `ids` stays unpadded.

Forcing the score to −∞ would not have been enough on its own: while the heap is not full the threshold is also −∞, and `−∞ ≥ −∞` is true. `padded_slots_never_surface` builds the case where padding would win if it could (every real score is below what a padded slot computes) and checks all kernels.

**NaN never enters.** The mask is `score ≥ threshold`, which is false for a NaN score. `TopK::push` orders with `total_cmp`, under which NaN sorts above every number, so the heap would *keep* a NaN. A scan that pushed every score (the estimator path) and a scan that masks first (the kernel) would then return different candidates. Rather than teach the mask about NaN, NaN is kept out at the three places it could come from:

| input | where it is refused | message |
|---|---|---|
| a vector with NaN or ±∞ | `quant::encode_tier1`: its scale is not finite (`alpha_prime` returns NaN for such a residual; a zero residual is fine and gets scale 0) | "tier-1 scale is not finite" |
| a finite scale beyond f16's ±65504 | `Codes::encode`, after rounding to f16 | "does not fit in f16" |
| a query with NaN or ±∞ | `Codes::scan` (`‖q‖₁` must be finite; covers the estimator and Hamming paths too) and `LutU8::quantise` (table entries, `Δ`, `C` and the largest `Δ·acc + C` must be finite) | "the query is not finite" / "too large" |
| a non-finite `s_m` | `Kernel::scan_list` | "exact term … is not finite" |

All of these are panics: a non-finite vector or query is a bug upstream, not a condition to recover from. With finite `α′`, finite `Δ·acc + C` and finite `s_m`, the score `fma(α′, sign_dot, s_m)` can overflow to ±∞ but cannot be NaN (NaN needs `0·∞` or `∞ − ∞`, and no operand is infinite). ±∞ is ordered the same way by `≥` and by `total_cmp`. The kernel's public `scan_list` checks scales only in debug builds (a pass over the list per scan would be a few percent); the release guarantee comes from the encoder. Tests: `non_finite_queries_are_refused`, `non_finite_list_terms_are_refused`, `finite_inputs_never_produce_nan` (kernel.rs), `non_finite_residuals_are_refused_at_encode_time` (quant.rs), `non_finite_vectors_are_refused_at_encode_time`, `a_scale_beyond_f16_names_the_vector`, `non_finite_queries_are_refused_at_query_time` (search.rs).

**Scales of the last block.** The kernels always load 32 scales. For a full block they come straight from the list's scale array. For the last, partial block, `block_alpha` copies the scales that exist into a zeroed 32-entry stack buffer, so no load ever reads past the end of the list.

## 9. The AVX2 kernel: what differs

Same integer sums, same two FMAs, same comparison. Three things change.

**Two positions per register.** AVX2 registers are 256 bits, but `_mm256_shuffle_epi8` (`VPSHUFB`) is two independent 128-bit lookups: the lower 16 indices look only into the lower 16 table bytes, the upper into the upper. So one 32-byte load takes the codes of positions `j` and `j + 1`, another takes tables `j` and `j + 1` (both arrays are 16 bytes per position, back to back), and one `VPSHUFB` does both positions for 16 slots. The number of positions is always even (D is a multiple of 8).

**Nibble split.** AVX2 has no per-byte shift. `_mm256_srli_epi16(codes, 4)` shifts 16-bit lanes, which drags the low nibble of each odd byte into the high nibble of the even byte below it; `& 0x0F` removes it. The mask is also required for correctness: `PSHUFB` returns 0 for any index byte with its top bit set.

**Accumulators with two partial sums.** After the lookup, the lower half of the register holds position `j`'s values for slots 0..16 and the upper half holds position `j + 1`'s values *for the same slots*. `_mm256_unpacklo_epi8(v, zero)` / `unpackhi` interleave with zero bytes, which widens u8 to u16 (little-endian: value byte, then zero byte), separately in each half. So each of the four accumulators holds, for the same eight slots, a sum over even positions in its lower half and a sum over odd positions in its upper half. One `_mm_add_epi16` of the two halves at the end gives the full sums, in the same slot order as NEON. Each half adds at most 32 × 255 = 8,160; the total is the same 16,320.

**Float stage.** Eight slots at a time: `_mm256_cvtepu16_epi32`, `_mm256_cvtepi32_ps`, `_mm256_cvtph_ps` for the scales (needs `F16C`), two `_mm256_fmadd_ps` (needs `FMA`), `_mm256_cmp_ps` with `_CMP_GE_OQ` (ordered: false if either side is NaN, like scalar `>=`), and `_mm256_movemask_ps`, which gives 8 mask bits directly. Four groups make the 32-bit mask.

**Detection.** `Kernel::available` offers AVX2 only if `avx2`, `fma` and `f16c` are all detected. Without them the scalar kernel runs; its `mul_add` is still a true fused operation (a library call when the CPU has no FMA), so results do not change, only speed.

**Status: tested on x86.** The AVX2 path was written and type-checked on the Mac (`cargo check --release --target x86_64-apple-darwin --all-targets`) and first executed on the AMD EPYC 7443P of P2 ([p2.md](../results/p2.md)). The tests that pin NEON to the scalar kernel loop over `Kernel::available()`, so `cargo test --release` there covered AVX2 with no new test code: all of them pass, and `the_scalar_kernel_is_always_available_and_detect_picks_the_last` asserts that AVX2 is offered exactly when `avx2`, `fma` and `f16c` are all detected. End to end, the EPYC's top-50 at nprobe 220, k′ 2,000 equals the M5's NEON top-50, row for row, on all 28,273 sub-queries.

## 10. Dispatch

`Kernel` is a small `Copy` value that says which scorer to use. `Kernel::detect()` returns the fastest one the CPU has; `Codes::encode` calls it once and stores the result in `Codes::tier1_scan`. `Kernel::scan_list` then does one `match` per list and calls that scorer's own `scan_list`, which contains the block loop. Nothing is decided per block.

`Kernel` wraps a private enum. Code outside the module cannot construct the NEON or AVX2 variant; it can only get one from `detect()` or `available()`, which check the CPU first. Holding a `Kernel` is therefore proof that its instructions exist. This is what lets `scan_list` be a safe function.

## 11. Every `unsafe`, justified

There are ten `unsafe` blocks, of two kinds. Since Rust 1.86 a `#[target_feature]` function can be a safe `fn`, and since 1.87 the intrinsics that take no pointers are safe to call inside one, so the arithmetic (`TBL`, adds, FMAs, compares) needs no `unsafe` at all. The NEON f16 conversion (`vcvt_f32_f16`, `vreinterpret_f16_u16`) is stable since 1.94, which is why `Cargo.toml` declares `rust-version = "1.94"`. (The crate has only been built with 1.100, so nothing older has been tried.)

**Kind 1: loads and stores through raw pointers (6).** The intrinsic reads or writes a fixed number of bytes at a pointer; the claim to defend is that those bytes are inside a live slice.

| where | intrinsic | bytes | why they are in bounds |
|---|---|---:|---|
| NEON integer loop | `vld1q_u8` × 2 | 16 | pointer from `chunks_exact(16)`, which only yields 16-byte slices |
| NEON float loop | `vld1_u16` | 8 | pointer from `alpha.chunks_exact(4)`: 4 `f16`; `half::f16` is `repr(transparent)` over `u16`, so the cast reads 4 u16 |
| NEON float loop | `vst1q_f32` | 16 | pointer from `scores.chunks_exact_mut(4)`: 4 f32, exclusively borrowed |
| AVX2 integer loop | `_mm256_loadu_si256` × 2 | 32 | pointer from `chunks_exact(32)` |
| AVX2 float loop | `_mm_loadu_si128` | 16 | pointer from `alpha.chunks_exact(8)`: 8 `f16` |
| AVX2 float loop | `_mm256_storeu_ps` | 32 | pointer from `scores.chunks_exact_mut(8)`: 8 f32 |

All of them are the unaligned variants, so alignment is not a precondition. The slice that produced each pointer is created on the line above the `unsafe`, so the proof is local: no arithmetic on indices, no lengths passed in from elsewhere.

**Kind 2: calling a `#[target_feature]` function (4).** `Kernel::score_block` and `Kernel::scan_list` each call the NEON or the AVX2 implementation. Executing an instruction the CPU lacks is undefined behaviour, so the claim to defend is that the features are present. They are, because the variant being matched can only have been constructed by `Kernel::available`, after `is_aarch64_feature_detected!("neon")` and `("fp16")`, or `is_x86_feature_detected!("avx2")`, `("fma")` and `("f16c")`.

Everything else, including the survivor loops and the indexing `ids[start + t]`, is safe Rust with bounds checks. `check_list` asserts up front that the blocks, scales and ids describe the same list.

## 12. The correctness ladder and its tests

| rung | implementation | compared with the rung above | test |
|---|---|---|---|
| 1 | `quant::asym_score_scalar` | (its definition, in quant.rs) | `scalar_estimator_equals_its_definition` |
| 2 | `LutF32::score`, `score_block` | equal to 1e-4 (float rounding) | `f32_tables_equal_the_estimator` |
| 3 | scalar u8 kernel | within `32Δα′`; RMS `≈ 2.31Δα′` | `u8_error_is_within_the_hard_bound`, `u8_error_rms_matches_the_uniform_rounding_model` |
| 4 | NEON | bit-identical: 32 scores and the survivor mask per block, and whole scans | `simd_kernels_are_bit_identical_to_scalar_u8`, `simd_kernels_agree_at_other_dimensions`, `kernels_agree_on_random_lists` |
| 5 | AVX2 | the same tests, run on x86 | the same tests (pass on the EPYC of P2) |

What the bit-identity tests cover:

- list lengths 0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000, 1024 (empty, single code, every side of a block and half-block boundary);
- scales that stress the float stage: ±0, the smallest subnormal f16, the largest and most negative finite f16, and random finite f16 bit patterns;
- thresholds −∞, +∞, NaN, and actual scores from the block (so `≥` is tested at equality);
- dimensions 8, 24, 64, 256, 512, 1024;
- a property test over random queries, codes, scales, list lengths and `k`, which also checks rung 3 against rung 1.

Layout tests: `dimension_i_of_slot_t_lives_where_the_docs_say`, `two_codes_share_a_byte`, `transpose_round_trips`. The NaN contract's tests are listed in section 8, and `u8_tables_refuse_an_odd_number_of_positions` / `u8_tables_refuse_dimensions_that_could_overflow` cover the table invariants. In `search.rs`: `kernel_scan_is_the_default_and_stays_within_its_bound` runs every preset through the estimator and through every available kernel on a real partition (with partial blocks) and checks the bound, the bit-identity between kernels, and that Hamming presets ignore the kernel.

**Do the tests have teeth?** Four deliberate bugs were put into the NEON kernel one at a time (shift the high nibble by 3 instead of 4; compare with `>` instead of `≥`; drop the padding mask; replace the FMA by multiply-then-add). Each made at least four tests fail.

## 13. Integration in `search.rs`

- `Codes::tier1` is the blocks; `Codes::block_offsets` (`nlist + 1` entries, in blocks) says where each list starts.
- `Codes::encode` computes row-major codes as before, allocates `tier1` once at its final size, cuts it into one mutable piece per list (`split_at_mut` at the block offsets) and transposes the lists in parallel, each into its own piece (`kernel::pack_blocks_into`). Then the row-major buffer is dropped. Peak: 64 B per vector (both copies) during the transpose, 32 B after.
- `Codes::tier1_scan` selects the scan: `Tier1Scan::Kernel(k)` (the default whenever the encoder uses an f32 query and D ≤ 1,024) or `Tier1Scan::Estimator` (the f32 reference; always used by the Hamming presets). It is a public field, so an experiment can flip it.
- **Rotated presets (RaBitQ)** need nothing special: the tables are built from the rotated query, and the codes are bits like any others.
- `Codes::scan` builds the tables once per query and times that separately as `QueryStats::lut_ns`; `scan_ns` no longer includes it. `engine::WorkRecord` and the load generator's CSV carry `lut_ns` too (a new last column), so the stage split under load includes the table build.
- `bench … ivfq` (the B2 ablation) pins every encoder to the estimator, so its tables stay comparable across encoders and reproducible.

**Recall equivalence** (`bench data/dbpedia100k ivfk 100 256 1.2`): recall@50 against the 256-d truth, 1,000 queries, default encoder, residual tier 2.

| nprobe | k′ | tier 2 | f32 estimator | u8 kernel | difference (points) |
|---:|---:|---|---:|---:|---:|
| 16 | 200 | 4-bit | 0.8353 | 0.8354 | +0.01 |
| 16 | 200 | 6-bit | 0.8497 | 0.8497 | +0.00 |
| 16 | 500 | 4-bit | 0.8785 | 0.8786 | +0.02 |
| 16 | 500 | 6-bit | 0.9093 | 0.9094 | +0.01 |
| 32 | 200 | 4-bit | 0.8609 | 0.8609 | +0.00 |
| 32 | 200 | 6-bit | 0.8787 | 0.8788 | +0.01 |
| 32 | 500 | 4-bit | 0.9091 | 0.9092 | +0.01 |
| 32 | 500 | 6-bit | 0.9486 | 0.9488 | +0.01 |
| 64 | 200 | 4-bit | 0.8694 | 0.8695 | +0.01 |
| 64 | 200 | 6-bit | 0.8892 | 0.8891 | −0.01 |
| 64 | 500 | 4-bit | 0.9192 | 0.9191 | −0.01 |
| 64 | 500 | 6-bit | 0.9630 | 0.9629 | −0.01 |

Largest difference 0.02 points, against a limit of 0.5. Tier 1 alone (no rerank) moves by at most 0.02 points too. The f32 column reproduces the B2 README numbers exactly. On every query and nprobe, the NEON candidates equalled the scalar-u8 candidates in ids and score bits.

Mean scan time per query in the same run (one thread, loaded machine, provisional): 2,020 / 3,667 / 7,032 µs with the estimator and 128 / 156 / 227 µs with the kernel at nprobe 16 / 32 / 64, plus 2 µs to build the tables. The kernel times include the anchor dots, the heap and the final sort of 500 candidates.

## 14. Measured throughput and the roofline

`cargo run --release --bin kernelbench`. One thread, D = 256, lists of 1,024 codes (32 full blocks, so every slot scored is a code counted), 31 short runs per row; "best" is the fastest run. Every row, the roofline and the table build are appended to `results/runs.jsonl` with the git revision.

**Provisional:** the machine was running an embedding job (GPU and some CPU), a music player, a browser and a Bluetooth daemon that together kept three to four cores busy. The NEON kernel lands on one of two levels, about 0.496 and about 0.56 G codes/s, a ratio of 9/8 that looks like the performance cores changing clock step, not like measurement noise. Over four invocations its L2 median was 0.496, 0.496, 0.512 and 0.552.

The recorded run:

| data | workload | scalar u8, median (best) | NEON, median (best) | NEON GB/s of codes (best) | NEON cycles/code at 4.4 GHz (best) |
|---|---|---:|---:|---:|---:|
| L2 (32 lists, 1 MB) | kernel only | 0.051 (0.055) | **0.496 (0.496)** | 15.9 | 8.9 |
| L2 (32 lists, 1 MB) | scan, k′ = 500, new heap per pass (32 distinct lists) | 0.041 (0.045) | 0.201 (0.201) | 6.4 | 21.9 |
| DRAM (4,000 lists, 131 MB) | kernel only | 0.049 (0.053) | 0.494 (0.558) | 17.9 | 7.9 |
| DRAM (4,000 lists, 131 MB) | scan, k′ = 500, one heap per pass | 0.049 (0.052) | 0.478 (0.479) | 15.3 | 9.2 |

Units: G codes/s/core. For scale, the f32 estimator on row-major codes (rung 1) does 0.011. Table build: 1.4 µs per query (1.4 to 1.8 across invocations), allocations included.

**AVX2, on the EPYC 7443P of P2** (pinned, one core; cycles assume 4.04 GHz; [p2.md](../results/p2.md)): kernel 0.537 G codes/s in L2 and 0.476 from DRAM; scan with the append buffer 0.367 and 0.466; scalar u8 0.032. A read-only pass over the same blocks runs at 27.3 GB/s against the kernel's 15 to 17, so the x86 scan is compute-bound too.

- **"Kernel only"** scans into a heap whose threshold is +∞: every code is scored and compared, none is pushed.
- **"Scan"** includes the heap. In the L2 case each pass is one simulated nprobe-32 query: a fresh heap and 32 distinct lists (32,768 codes), so no code meets the same heap twice. In the DRAM case one heap sees 4.1 M codes and almost nothing is pushed after the start.
- **Cycles per code are derived**, not measured: `4.4e9 / (codes per second)`. macOS has no unprivileged cycle counter on Apple silicon. If the cores ran below 4.4 GHz during the run, which the load makes likely, the true count is lower.

**Against the exit target (≥ 0.5 G codes/s/core in L2; stretch 1 G).** Not established. The kernel alone sits *at* the line: 0.496 on the lower clock level, 0.55–0.56 on the higher one, and which level a run gets is not under our control on this machine. The stretch is not met. The full scan at a realistic survivor rate is 0.20, well below the target, and the difference is entirely the heap (see below). A verdict needs a quiet machine.

**Roofline.** Just reading the same 131 MB (a sum of 64-bit words) runs at 57 GB/s median (63.5 best). The kernel streams codes from DRAM at 15.8 GB/s median, 28% of that, and its DRAM rate equals its L2 rate (0.494 vs 0.496). So the scan is **compute-bound**: memory could deliver codes more than three times faster than the kernel consumes them. Faster arithmetic would still pay; a memory-layout change would not.

**Against the instruction count.** A block costs 512 integer-stage instructions, 128 loads and about 75 float- and mask-stage instructions: roughly 18 SIMD instructions per code. At four SIMD instructions per cycle that is 4.6 cycles per code, which at 4.4 GHz would be 0.96 G codes/s, PLAN's "about 1 G" ceiling. We measure about half of that. Not explained yet; candidates are a lower clock than assumed, and fewer than four of these particular instructions per cycle. Settling it needs a quiet machine and a real cycle counter (Instruments).

**Things tried that did not help.** Splitting the accumulators into two independent sets (even and odd positions), to halve the chain of dependent adds: no measurable change in an A/B of best-of-31 runs, so the simpler single set stayed. This is consistent with the arithmetic: 64 dependent adds at 2 cycles each is 128 cycles per block, the same as 512 instructions at four per cycle, so the chain is not the tighter limit.

**What the heap costs.** In the nprobe-32-shaped L2 scan the heap takes the rate from 0.50 to 0.20: more time goes to `TopK` than to scoring. The end-to-end timings say the same: going from nprobe 16 to 64 adds about 2 ns per extra code (the kernel's rate), on top of roughly 90 µs that does not scale with the codes scanned, mostly the first few thousand pushes while the heap fills and the threshold is still loose. `TopK::push` was changed to overwrite the worst hit in place (one sift instead of a pop and a push), which is safe and a little faster, but the heap is now the largest item in a short scan. That is B4's "partial sort" work, not kernel work.

**Update (B4).** Done: the scan now appends survivors to a buffer and selects the best k′ when it fills (`src/collect.rs`, [search.md](search.md) §5). On the same workload the scan went from 0.17–0.20 to 0.36 G codes/s and the collector's share of a 32,768-code scan from about 120 µs to about 25 µs. `Kernel::scan_list` is generic over a `Sink` so that the heap and the buffer can be measured through the same loop; `kernelbench` reports both.

## 15. What is not done

- **The 0.5 G codes/s exit is not established** (section 14): the kernel alone is at the line, the scan with its heap is at 0.20.
- **The clock is assumed**, so cycles per code are nominal (section 14).
- **No hardware prefetch hints and no 64-byte alignment** of the blocks. The DRAM numbers suggest the hardware prefetcher keeps up with a sequential scan; alignment was not measured.
- **Allocation.** Fixed in B4: the tables are rebuilt in place (`LutF32::fill`, `LutU8::requantise`) inside a per-worker `Scratch`, and the query path makes no allocator call ([search.md](search.md) §2). `LutU8::new` still exists for tests and tools and allocates.
- **The f16 → f32 conversion on aarch64 needs `fp16`** (ARMv8.2). Every Apple silicon chip and every recent server ARM core has it; on a CPU without it the scalar kernel is used.
- **Several queries per block** is T4: `Kernel::scan_list_round` scores each block for all the queries of a round that probe the list, with three loop nests (`RoundLoop`); the NEON `score_block_multi` loads and splits each nibble vector once for four queries. Bit-identical per query to `scan_list` (`round_kernels_are_bit_identical_to_single`). Design and measurements: [batch.md](batch.md) §3. AVX2 has the block-outer nest only: `RoundLoop::Interleaved` runs block-outer there.
- **Scalar u8 is not tuned.** It is a reference: 64 dependent table reads per code, about ten times slower than NEON.

## 16. Questions an interviewer might ask

**Why not XOR and popcount?**
Popcount computes a Hamming distance between two bit strings, so the query has to be reduced to bits as well. That throws away the query's magnitudes: on this data the Hamming presets lose 16–20 points of tier-1 recall and need twice the candidates to recover ([quant.md](quant.md) §6). The lookup tables keep the query in full precision (to 8 bits per table entry) at a similar cost per code, and they let each code carry its own scale `α′`, which a popcount cannot weight.

**Why u16 accumulators and not u32?**
The largest possible sum is 64 × 255 = 16,320, which fits u16 with a factor of four to spare. u32 lanes would halve the lanes per register and double the widening adds for range that is never used.

**Why not u8 accumulators with saturating adds?**
A byte overflows after two table entries. Saturating adds clip large sums, which is tolerable if you only want a rough filter, but it breaks the error bound and makes the result depend on the order of additions. Widening to u16 costs one instruction per 8 slots and removes the question.

**Why 32 codes per block?**
One 16-byte register holds the same nibble of 32 codes: 16 in low halves, 16 in high halves. 32 is the natural unit of one load.

**Why is one global Δ enough? Don't narrow tables waste bits?**
They do: a table with a small range uses only a few of the 256 levels. But the *absolute* rounding error is `≤ Δ/2` for every table regardless, and the bound only cares about absolute error. A per-table step would reduce the error further and cost a multiply per lookup. The measured error (0.0005) is already 80 times below the estimator's own noise.

**How do you know the SIMD code is right?**
It is compared bit for bit with a scalar implementation of the same integer sums and the same two fused multiply-adds, over every list-length boundary, extreme scales, and random inputs. The scalar implementation is in turn bounded against the f32 tables, and those against the per-dimension estimator. Each rung changes one thing.

**Why can scalar and SIMD be bit-identical at all? Floating point is not associative.**
Because nothing is reordered. The only floating-point operations are two FMAs per code with the same operands in both versions, and IEEE 754 fixes the result of an FMA exactly. All the summation is done in integers, where order does not matter.

**NEON has no movemask. What do you do?**
Narrow the comparison result until each slot is 4 bits, with `vshrn_n_u16(x, 4)` as the last step, and move 64 bits (16 slots) to a general register. Then iterate set nibbles with `trailing_zeros / 4`.

**What happens to the unused slots of the last block?**
Their bits are zero and they get a scale of zero, so the kernel computes a harmless score for them without branching. The survivor mask is then ANDed with a mask built from the list length, so they are never pushed and no id is read for them.

**Why read the heap threshold once per block rather than per code?**
A per-code threshold would put a data-dependent load and compare inside the SIMD stage. A stale threshold is always lower than the fresh one, so it only lets a few extra candidates through to `push`, which rejects them. Correctness does not depend on freshness.

**Is the scan limited by memory or by compute?**
Compute. The kernel streams about 16 GB/s of codes from DRAM; the same core reads the same memory at 57 GB/s when it does no work on it, and the kernel is as fast from DRAM as from L2.

**What would you try next to make it faster?**
First measure properly (quiet machine, cycle counter) to see why it is at half the instruction-count ceiling. Then the heap: collect survivors into a buffer and select, instead of pushing one by one (done in B4, [search.md](search.md) §5). On x86 with AVX-512, `VPSHUFB` handles four positions per register.

**Why is building the tables not a problem?**
It is 3,072 additions (64 tables × 16 entries × 3) and 1,024 divide-and-round steps, about 1.4 µs, once per query, against 100–200 µs of scan.

**What happens if a NaN gets in?**
It cannot, by construction, and that is deliberate. The mask `score ≥ threshold` drops NaN while the heap's `total_cmp` would keep it, so the two scan paths would disagree. Non-finite vectors are refused when encoding, non-finite queries when scanning, and with finite inputs the two multiply-adds can produce ±∞ but never NaN (section 8).
