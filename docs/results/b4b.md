# B4b: SIMD tier-2 scorer

> Stage notebook for onebit. Moved out of the top-level README on 2026-12-11; the text is unchanged apart from heading levels and link paths. Paths in code spans are relative to the repository root. Numbers are as measured at this stage: later corrections are listed under [What I got wrong](../../README.md#what-i-got-wrong) in the README. [All stages](README.md).

After B4 the rerank was the largest stage of a query: a scalar loop pulled each `b`-bit code out of the record's bit stream, 215 to 330 ns per 6-bit record depending on the machine's state. `src/tier2.rs` now scores sixteen dimensions per step with NEON, with the same record bytes, the same formula and an f32 query. Explainer: [docs/engine/quant.md](../engine/quant.md) §7.1 (unpacking, the bit-identity argument, paths not taken, interview questions); pipeline notes in [docs/engine/search.md](../engine/search.md) §7, §8 and §10.

```sh
cargo run --release --bin kernelbench -- tier2                        # ns per record, every width and scorer; prefetch distance
cargo run --release --bin bench -- data/dbpedia100k ivft 100 256 1.2  # scalar vs SIMD end to end; ranking check against B4's order
cargo run --release --bin bench -- data/dbpedia100k ivfs 100 256 1.2  # the B4 grid again, now with 8-bit tier 2
```

**Every time below is provisional**, more so than usual: the laptop was running the embedding job and other work, and its speed moved in steps during the session (the same scalar loop measured 140 to 470 ns per record at different moments). Rows that are compared were therefore measured in turns inside one run, and ratios are more trustworthy than absolute numbers. Recall, robustness and work counters are deterministic.

**What was built**

- **Unpack from the existing stream, no layout change.** Sixteen `b`-bit codes are exactly `2b` bytes, so groups of sixteen are byte-aligned, and inside a group each code lies in a fixed byte and at most the next one at a fixed shift. Two `TBL`s fetch those two bytes into the code's lane, two per-lane shifts line them up, then OR and mask: six instructions for sixteen codes, from four constant 16-byte tables per width (built by a `const fn`). One loop serves 4, 5 and 6 bits; 8 bits skips the unpack.
- **Widen, convert, fused multiply-add** into four accumulators of four lanes.
- **Scalar reference and SIMD are bit-identical.** The reference (`quant::tier2_score`) fixes the order of additions: dimension `i` goes to running sum `i mod 16`, the sixteen sums are folded in a fixed tree. Sixteen sums are four registers of four lanes, so NEON performs the same operations; the fold and the final `lo·Σq + step·Σq·c` are one shared function. Tests compare with `==`.
- **No read past a record.** The last group of a 4-, 5- or 6-bit record has fewer than 16 bytes left; the scorer loads the payload's last 16 bytes instead and shifts the lookup indices. Every load is of a `&[u8; 16]` taken from the slice.
- **Dispatch** as in the kernel: `tier2::Tier2Scorer` (private enum; `detect()`, `available()`, `SCALAR`), stored in `Codes::tier2_scorer`.
- Still zero allocations per query (`tests/zero_alloc.rs`, now with both scorers at every width).

**ns per record** (`kernelbench tier2`; D = 256, synthetic records; median of 31 runs, best run in brackets; all cells measured in turns):

| tier 2 | scorer | 64 records (in L1) | random from 2 M records, no prefetch | same, prefetch 8 ahead |
|---|---|---:|---:|---:|
| 4-bit, 132 B | scalar (B4) | 287.5 (235.9) | 400.0 (341.9) | 281.8 (243.2) |
| 4-bit, 132 B | **NEON** | **41.7 (35.1)** | 144.2 (111.8) | **42.5 (36.1)** |
| 5-bit, 164 B | scalar (B4) | 281.5 (235.0) | 435.0 (343.1) | 313.7 (244.4) |
| 5-bit, 164 B | **NEON** | **45.7 (35.1)** | 144.3 (122.7) | **47.4 (36.8)** |
| 6-bit, 196 B | scalar (B4) | 327.6 (246.5) | 438.1 (357.4) | 334.0 (257.8) |
| 6-bit, 196 B | **NEON** | **41.1 (35.2)** | 139.4 (127.0) | **42.3 (36.5)** |
| 8-bit, 260 B | scalar (B4) | 340.5 (272.7) | 477.3 (385.5) | 341.0 (272.7) |
| 8-bit, 260 B | **NEON** | **32.5 (25.0)** | 103.3 (92.6) | **32.8 (28.1)** |

- About **7× at 4, 5 and 6 bits and 10 to 11× at 8 bits**, in every machine state seen (6.9 to 7.2× at 6 bits when timed back to back). 6-bit: 35 to 41 ns here, 20 ns in the fastest state seen; 8-bit: 25 to 33 ns, 14 ns in the fastest.
- The new scalar reference costs what B4's scalar code did (the bit reader dominates both); its rows are in `results/runs.jsonl`.
- 8 bits is the cheapest to score despite the largest record: there is nothing to unpack.
- A record that is not in cache costs 70 to 100 ns to fetch, more than scoring it. With the record 8 candidates ahead prefetched the miss disappears (within 1 to 2 ns of the in-cache case).

**End to end on dbpedia-100k** (`bench ivft`; 256-d, nlist 100, slack 1.2, residual tier 2, 1,000 queries; scalar and NEON in alternating passes, median of 11, best pass in brackets):

| tier 2 | nprobe | k′ | recall@10 | recall@50 | rerank µs, scalar | rerank µs, NEON | QPS/core, scalar | QPS/core, NEON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6-bit | 32 | 750 | 0.9665 | 0.9578 | 215.1 (188.6) | **34.8 (30.0)** | 3,101 (3,538) | **6,882 (7,988)** |
| 6-bit | 48 | 500 | 0.9726 | 0.9594 | 157.5 (127.3) | **23.7 (20.3)** | 3,285 (4,061) | **6,139 (7,186)** |
| 8-bit | 32 | 750 | 0.9799 | 0.9654 | 233.4 (208.5) | **26.2 (21.3)** | 2,946 (3,297) | **7,670 (9,490)** |
| 8-bit | 48 | 500 | 0.9875 | 0.9664 | 158.0 (128.5) | **18.2 (15.2)** | 3,422 (4,214) | **6,605 (7,927)** |

- Rerank stage: 6.2 to 6.6× faster at 6 bits, 8.7 to 8.9× at 8 bits. Whole query: 1.9 to 2.6×.
- **The scan is the largest stage again**: at (48, 500) about 100 µs of scan against 18 to 24 µs of rerank.
- In the `ivfs` grid, rerun with the NEON scorer, the 6-bit rows that B4 measured at 3,485 QPS (32, 750) and 4,555 QPS (48, 500) came out at 8,454 and 8,004 QPS (p50 0.114 and 0.124 ms, p99 0.153 and 0.147 ms; rerank 28.5 and 18.4 µs), with scan times close to B4's (85 and 102 µs against 91 and 102), so the machine was in a comparable state for those rows. It was slower during that run's 8-bit rows; use the table above to compare widths.
- **Prefetch matters more now.** Rerank of 500 6-bit records in the pipeline: 66.1 µs without, 30.0 µs with (B4, scalar scorer: 127.6 and 110.5). On 392 MB of synthetic 6-bit records: 73.1 → 23.7 µs. The distance now has an optimum: 2 is too short, 8 is the minimum at 6 and 8 bits, 64 loses about a quarter. The default stays 8.

**Recall against B4**

- **Scalar reference against NEON**: the same top-50 ids and the same score bits on every query, at all four widths and four (nprobe, k′) points (`bench ivft` exits non-zero otherwise; unit tests cover it on synthetic data).
- **Against B4's scores**: not bit-identical, by a deliberate choice (see deviations). The order of additions changed, so scores differ by rounding, at most 3.0e-7 on scores of 0.5 to 0.9. `bench ivft` re-scores every query's candidates in B4's order and requires the new top-50 to be a correct top-50 of those scores up to 2e-6; it passes everywhere.
- **At B4's two passing points**, (32, 750) and (48, 500), 6-bit and 8-bit: the top-50 set and recall@10/@50 are the same on all 1,000 queries; the order inside the top-50 differs on 0 to 2 queries (two neighbours tied to the last bits swap). Recall, robustness and worst-1% equal B4's table: 0.9665 / 0.9578 / 0.942 / 0.760 and 0.9726 / 0.9594 / 0.955 / 0.802.
- **Over B4's whole recorded grid** (98 rows, 4-bit and 6-bit): recall@10, robustness, worst-1% and codes scanned are identical in all 98. Recall@50 is identical in 89 rows and **higher by 0.00002 in 9** (one hit, in one query, of 50,000: a tie at the rank-50 boundary that now falls the other way). Every row printed in the B4 section above is among the 89. Two of the 15 ε-budget rows move by the same single hit (0.92024 → 0.92028 and 0.91712 → 0.91716).

**6-bit or 8-bit?** Scoring cost no longer separates them: 8-bit is the cheaper one to score, and with prefetch its larger record costs nothing extra per read. What is left is memory against recall.

| | 6-bit | 8-bit |
|---|---:|---:|
| bytes per vector | 196 | 260 |
| tier 2 at 8.8 M vectors | 1.73 GB | 2.30 GB |
| ceiling test on dbpedia (B2; pass ≥ 0.97) | 0.982 | 0.995 |
| grid points with recall@50 ≥ 0.95 | 19 of 49 | 24 of 49 |
| least work that reaches 0.95 | nprobe 32, k′ 750 (0.9578) | nprobe 24, k′ 750 (0.9510) |
| recall@10 / @50 at (32, 500) | 0.9655 / 0.9488 | 0.9789 / 0.9547 |
| recall@10 / @50 at (48, 500) | 0.9726 / 0.9594 | 0.9875 / 0.9664 |
| recall@10 / @50 at (64, 1000) | 0.9762 / 0.9762 | 0.9919 / 0.9872 |
| NEON ns per record (in cache) | 41 | 33 |

- On dbpedia 8-bit is the better default *if the memory is acceptable*: it reaches the 0.95 line with a quarter fewer codes scanned (24,231 against 32,105), gains 1.3 to 1.6 points of recall@10 wherever both pass, and costs less per record. The price is 64 bytes per vector of memory that is read only by the rerank: 0.57 GB at 8.8 M vectors.
- This does not change PLAN's rule by itself. The rule ("smallest `b` that reaches 0.97 on the MS MARCO ceiling test") optimises bytes, and the ceiling test is about whether a width *can* rank the top 50, which B5 must still measure on MS MARCO. The suggestion for B5: run the ceiling test for 6 and 8 bits as planned, and if both pass, also compare them at matched service time (8-bit may reach the recall target at a smaller nprobe or k′), since scoring speed is no longer an argument for the narrower code.

**Tests**: 183 (`cargo test --release`), 14 new: 13 in `tier2.rs` (unpack tables against the bit-stream reader at every width; every scorer against the reference **bit for bit** on random records at 16 dimensions from 1 to 768, on zero / tiny / huge / reversed ranges with all-zero and all-max codes and extreme queries, on encoded vectors, and as a property test; the reference against its written-out definition; independence from the bytes around a record; a wrong-sized record is refused) and one in `search.rs` (the pipeline returns the same hits with every scorer, every width, direct and residual). `tier2_score_matches_decode_then_dot` also ties the new order to B4's within rounding. The zero-allocation test runs both scorers. No warnings.

**Deviations and caveats**

- **Tier-2 scores are not bit-identical to B4's.** Keeping B4's order (4 sums, separate multiply and add) in SIMD is possible and would make every number above provably unchanged, but each lane is then a chain of 64 dependent additions per record and cannot use the fused form: 48 ns against 34 per 6-bit record in the prototype. The reference was redefined instead (16 sums, fused multiply-add), which is what moved one hit in 9 of 98 grid rows. If exact equality with B4 matters more than those 14 ns, the change is confined to `quant::tier2_accumulate` / `tier2_finish` and the accumulator count in `tier2.rs`.
- **No bit-plane layout.** The brief for this stage suggested splitting 6-bit codes into a 4-bit and a 2-bit plane. The stream unpack needs fewer instructions, was faster in the prototype (40 against 48 ns per record with the same accumulators), covers 4 and 5 bits with the same loop and keeps the record format, so there is no changed packing and no new round-trip test; the existing layout tests stand.
- **No integer (`SDOT`) route**: it would quantise the query in the stage that exists to resolve gaps of 0.0007.
- **No AVX2 tier-2 scorer.** On x86_64 `Tier2Scorer::detect()` returns the scalar reference (it compiles for `x86_64-apple-darwin`; nothing was run there). Like B3's AVX2 kernel, it needs the x86 box.
- **5-bit is vectorised too**, not left scalar: it is the same loop with other constants.
- `quant::tier2_score_b4` (B4's order) is kept only as the "before" row of `kernelbench` and the oracle of `bench ivft`.
- `bench ivfs` now sweeps 8-bit as well (147 grid rows); its budget and prefetch sweeps stay at 6 bits. `kernelbench tier2` holds 1.5 GB of synthetic records at once so that all rows can take turns.
- The numbers recorded in `results/runs.jsonl` for this stage are one `kernelbench tier2` run, one `ivft` run and one `ivfs` run, chosen as the least disturbed of several; the discarded runs gave the same recall and the same ratios.
