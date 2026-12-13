# onebit

**Visual walkthrough:** [onebit-psi.vercel.app](https://onebit-psi.vercel.app) (source in `site/`).

A CPU vector search engine in Rust, built to answer one question: **what sets tail latency when an AI agent fires many searches at once, and what cuts it without losing relevance?**

- **The engine:** a balanced IVF index over 32-byte residual sign codes, scanned with a lookup-table kernel (NEON, AVX2), reranked with 6-bit codes, on an allocation-free query path over a memory-mapped index.
- **The design** comes from 2025–26 research against targets Exa has published (billion-scale, under 100 ms, few bytes per vector, p95 that does not stall parallel tool calls), not from Exa's 2024 design. The techniques are prior art (RaBitQ, SOAR, SPANN, FAISS fast-scan); the contribution is the integration and the fan-out measurement, including the ideas that did not pay and the numbers showing why.
- **Measured** on the full MS MARCO v1 passage collection, 8,841,823 vectors: build, quality and work on one 16 GB Apple M5 laptop; every tail-latency result under load on a pinned bare-metal AMD EPYC 7443P (Linux, AVX2).
- **Extrapolated, never measured:** 1B vectors ([below](#1b-extrapolation)).

**How to read the numbers.** *Deterministic* (the results): recall, nDCG/MRR, codes scanned, bytes. *Timed on Linux bare metal* ([P2](docs/results/p2.md)): T1, T4 and T2 under load, single-query p99.9, throughput per core. *Provisional* (orders of magnitude and same-session ratios only): every time measured on the Mac, which was shared and whose clock moved in steps.

## Headline results

MS MARCO 8.8M, 256-d Matryoshka prefix of `arctic-embed-m-v1.5`, one thread, Apple M5 (NEON) unless marked. Default configuration: 2,200 balanced lists (slack 1.2), nprobe 256, k′ = 2,000, 6-bit residual rerank, top 50 returned.

| | Value | Status |
|---|---|---|
| Hot memory (scan path) | **38.1 B/vector**: 32 B code + 2 B scale + 4 B id, block padding included | measured |
| Warm memory (rerank only) | 196 B/vector tier 2 + 4 B/vector list map; 239 B/vector on disk in total | measured |
| nDCG@10, dev-small (6,980 queries) | **0.4063** vs 0.4202 for exact 768-d float search: **Δ −0.0138 [95% CI −0.0170, −0.0106]** | measured, paired bootstrap |
| MRR@10, dev-small | 0.3426 vs 0.3545: Δ −0.0119 [−0.0154, −0.0085] | measured, paired bootstrap |
| Where the nDCG loss comes from | truncation to 256-d: −0.0077 [−0.0103, −0.0051]; the index itself: −0.0061 [−0.0082, −0.0041] | measured |
| recall@50 vs exact 256-d search | **0.9547** strict, 0.9567 tie-tolerant; 9.7% of queries fall below 0.9 | measured |
| Work per query | 1,037,927 codes scanned, 11.7% of the corpus. Cheapest point on the 0.95 line: nprobe 220, 891,714 codes (10.1%), recall 0.9502, nDCG@10 0.4060 | measured |
| Throughput at that quality | **about 300 QPS/core** pinned on the EPYC (316 with one worker, 903 with three at nprobe 220); about 400 on the Mac. Target was 1,500: **missed** | measured (Linux); provisional (Mac) |
| Same results on x86 | AVX2 top-50 identical to NEON's, row for row, on all 28,273 sub-queries; 289 tests pass on the EPYC | measured |
| vs FAISS 1.16.1 at equal bytes (same lists, queries, truth, one thread) | 1.1 to 1.4× IVF-PQ64x4 fast-scan + SQ6 refine at recall@50 0.75 to 0.90, 1.7 to 2.2× at 0.93 to 0.94; 2.4 to 4.7× IVF-RaBitQ fast-scan | provisional (same-pass ratios) |
| Build | 270 s on 10 threads, I/O included (target < 15 min) | provisional |
| Fan-out: w = 8 burst round, 3 workers, half load | EPYC: round p95 **27.5 ms [26.4–28.5]** (TREC RAG rounds) and 26.5 ms [25.3–27.5] (BrowseComp-Plus) for a query that takes 3.3 ms; Mac: 20.9 and 19.7 ms | measured (Linux); provisional (Mac) |
| Single-query tail, open loop | p99.9 **8.65 ms [8.37–9.22]** at half load (p50 3.42): within the plan's p99 ≤ 2× and p99.9 ≤ 3× p50. Missed above that: 3.7× at ρ 0.7, 5.7× at 0.9 | measured (Linux) |
| Cutting the fan-out tail (w = 8, ρ 0.9) | balanced batched scan: round p95 **−31 to −32%**, nothing dropped; admission control: p95 **−80 to −82%** for 16 to 17% of rounds shed | measured (Linux) |

Sources: [B5](docs/results/b5.md) (`results/b5/`), [T2](docs/results/t2.md) (`results/t2/`), [E3](docs/results/e3.md) (`results/e3/report.md`, `faiss_report.md`), [P2](docs/results/p2.md) (`results/linux/`).

## How it works

```
query: 256-d f32, unit length
  │
  ├─ route     score 2,200 unit centroids, partial-select the best nprobe          3% of the query
  ├─ budget    fixed nprobe, or capped ε-rule (learned rule: offline study only)
  ├─ tier 1    per probed list: ⟨q, anchor⟩ + α′ · Σ qᵢ·(±1) over 32 B sign codes
  │            64 u8 lookup tables per query; NEON TBL over 32-code blocks;
  │            u16 sums → FMA float stage → compare with threshold → bitmask      93%
  ├─ collect   append buffer of 2k′ + quickselect: exact top-k′, no heap pushes
  └─ tier 2    6-bit residual codes (196 B, by id), prefetched 8 ahead, NEON       4%
               → top 50
```

- **Partition** ([ivf.md](docs/engine/ivf.md)). Balanced spherical k-means with the list-size cap enforced inside every iteration, then a regret-ordered capacity assignment. The cap bounds the largest list at 1.2× the mean (unconstrained k-means on this data: 3.75×) at no recall cost per code scanned.
  - Why: SPANN's balanced lists (NeurIPS'21) and Helmsman's fixed-size clusters (OSDI'26), the strongest tail evidence for a partition engine in my literature sweep.
  - Why partitions, not a graph: filters, rebuild time and bytes per vector at 1B, and partition indexes rarely return nothing relevant at equal mean recall (Robustness-δ@K, arXiv 2507.00379).
- **Tier 1: residual sign codes** ([quant.md](docs/engine/quant.md)). One bit per dimension of the residual against the list's anchor (the mean of its members), plus one f16 scale α′ = ‖r‖²/‖r‖₁, scored against the float query. This is RaBitQ's estimator (SIGMOD'24) without the rotation, with the centred, asymmetric scoring that MHR (arXiv 2609.07276) recommends for 1-bit Matryoshka codes.
  - dbpedia ablation, recall@50 with no rerank: raw sign bits (Exa's 2024 scheme) 0.537, global centring 0.545, anchor residuals 0.573, Hamming scoring 0.372 to 0.411.
  - The RaBitQ rotation adds +0.6 points with no rerank and nothing after one.
- **Scan kernel** ([kernel.md](docs/engine/kernel.md)). FAISS fast-scan's layout: 32-code transposed blocks, sixteen-entry byte tables, one table lookup per 4-bit group. A correctness ladder ties each rung to the one above (f32 estimator, f32 tables, scalar u8 within a proven rounding bound, SIMD bit-identical to scalar u8).
  - M5 (provisional): about 0.5 G codes/s/core, compute-bound: it consumes 16 GB/s of codes where the core can read 57 GB/s.
  - EPYC, AVX2: the same shape, 0.54 G codes/s in L2, 0.47 from DRAM, 15 GB/s against a 27 GB/s read-only pass on one core.
- **Collector and pipeline** ([search.md](docs/engine/search.md)). An append buffer with a cached threshold replaces per-candidate heap pushes: 1.8 to 2.1× the scan rate on short scans, provably the same top-k′. Every buffer lives in a per-worker scratch; a counting allocator in the tests asserts zero allocations per query. Why: Elastic's simdvec post (May 2026), where removing per-comparison copies took p99.9 from 237 to 30 ms.
- **Tier 2: 6-bit rerank** ([quant.md §7](docs/engine/quant.md)). A scalar code of the residual with a per-vector range: the multi-bit rerank tier that Extended RaBitQ (SIGMOD'25) and SAQ (SIGMOD'26) argue for in place of f16 originals. The NEON scorer is about 7× the scalar one (6.9 to 7.2× timed back to back; 41 ns per 6-bit record in cache) and bit-identical to its reference. No x86 port: on the EPYC the rerank runs scalar, about 0.19 ms of a 3.3 ms query.
- **Probe budgets** ([budget.md](docs/engine/budget.md), [budget_learned.md](docs/engine/budget_learned.md)). Fixed nprobe, a capped SPANN-style ε-rule, and an offline study of a learned pre-search budget (Helmsman, QASP).
- **Index on disk** ([index_format.md](docs/engine/index_format.md)). One checksummed, 64-byte-aligned file per array, memory-mapped; the manifest is written last, so a build that dies leaves nothing loadable.
- **Measurement** ([eval.md](docs/eval.md), [workloads.md](docs/workloads.md), [groundtruth.md](docs/groundtruth.md)).
  - An open-loop load generator that measures from the intended arrival time (no coordinated omission), with semi-open tasks made of rounds.
  - A trace-driven replay through an ideal queue, block-bootstrap intervals over time, and an A/A noise floor.
  - Relevance as paired deltas against exact search, with metrics verified against `pytrec_eval`.

Design record and sources: [PLAN.md](PLAN.md), [docs/research.md](docs/research.md).

## What I found

1. **Relevance is nearly preserved, at a price in work** ([B5](docs/results/b5.md)). The default keeps 96.7% of exact 768-d nDCG@10 but scans 10 to 12% of the corpus to do it.
   - The configuration that would meet the throughput target (nprobe 64: 1,737 QPS/core in the same pass) has recall@50 0.887 and loses 0.0304 nDCG@10 [−0.0347, −0.0263].
   - TREC DL'19/'20 cannot tell the default from exact search: Δ −0.0045 [−0.0180, +0.0080] and +0.0003 [−0.0155, +0.0150] on 43 and 54 queries.
2. **Routing, not compression, is the bottleneck** ([B5](docs/results/b5.md)). With exact scoring inside the probed lists, 64 of 2,200 lists (2.9% of the corpus) hold 0.9007 of the true top-50, 128 hold 0.9408 and 256 hold 0.9696. The 1-bit scan and 6-bit rerank lose only 1.0 to 2.0 points below that ceiling.
   - The need is very uneven: the median query has 95% of its top-50 inside 37 lists, the 90th-percentile query needs 441, the 99th 1,269.
   - Neither unbalanced lists (33 / 415 / 1,256) nor four times as many lists remove that tail.
3. **A 4-bit rerank tier cannot pass, so it is 6-bit** ([B2](docs/results/b2.md), [B5](docs/results/b5.md)). Reranking the exact 256-d top-500 with tier 2 alone must keep recall@50 ≥ 0.97. On MS MARCO the residual code scores 0.9378 at 4 bits, 0.9686 at 5 (fails strict, passes with tie tolerance by 0.0002), **0.9836 at 6**, 0.9955 at 8. The 4-bit score error (RMSE 0.0045) is six times the mean gap between ranks 50 and 51 (0.00074), so no larger k′ recovers it.
4. **The fan-out tail is queueing, and burst arrival is the cost** ([E3](docs/results/e3.md)).
   - On w = 8 burst rounds, queue wait is the largest component for 96 to 100% of the slowest 0.1% of sub-queries (73% in the one near-idle case, sequential DeepResearchGym sessions at ρ = 0.3). Work per query is flat by construction (codes scanned p99/p50 = 1.08), and service time regressed on codes scanned has R² ≤ 0.08.
   - The same w = 8 rounds at the same offered load have 3.7 to 6.4× the round p95 when all eight land on one node than when they are dispersed (20.9 vs 5.7 ms and 19.7 vs 4.7 ms at half load; 76.2 vs 12.0 and 48.2 vs 11.5 at ρ = 0.8).
   - Order statistics hold: dispersed, a round's quantile q is the single-query quantile q^(1/8), with measured ÷ predicted 0.94 to 1.01 at p50, p95 and p99. An ideal three-server FIFO queue fed the recorded service times reproduces the measured rounds to within 1.00 to 1.02, so the harness adds nothing measurable.
5. **FIFO already serves rounds together; what cuts the tail is admission control** ([T1](docs/results/t1.md), timed in [P2](docs/results/p2.md#t1-timed-scheduling-and-admission-control)).
   - A burst is enqueued atomically, so FIFO, round-SRPT and EDF serve in the same order. Timed on the EPYC, they are within the A/A floor (0 to 3%) in 61 of 64 comparisons at uniform width, and the three exceptions are worse.
   - With mixed widths, round-SRPT is worse at every load: round p95 +6 to +14%, p99 +7 to +20% (the model predicted +6% / +5% at ρ 0.9).
   - Admission control (shed-round, deadline 2× the half-load p50) at ρ 0.9 cuts admitted round p95 by 80 to 82% and p99 by 86 to 88% for 16 to 17% of rounds shed, and doubles the rounds completed within the deadline (75 against 33 to 37 per second). At deadline 4×: 6% shed, p95 −63 to −67%.
6. **Batching a round cuts a third of the tail under load** ([T4](docs/results/t4.md), timed in [P2](docs/results/p2.md#t4-timed-the-balanced-split)).
   - Eight sub-queries of a decomposed round share 63 to 66% of their list visits at the operating nprobe, 220 to 256 (shuffled control: 45 to 53%, because each query probes a tenth of all lists).
   - Scanning each shared list once is bit-identical per query. On the M5 it saves 63 to 65% of the bytes loaded but only 2 to 4% of single-thread round time, because the scan is bound by table lookups, not memory. Splitting each nibble vector once for four queries in registers (the interleaved nest, NEON only) raises that to 13 to 14% per w = 8 round.
   - x86 has no interleaved nest, so the EPYC runs the shared-load (block-outer) nest. There, sharing the loads alone saves 9 to 10% per real w = 8 round (9.3 to 9.5% at nprobe 220). Every timed T4 result is that kernel.
   - Under load the saving compounds through the queue. Cutting each round into one near-equal group per worker (the balanced split) passes its pre-registered acceptance test in 120 of 120 checks: round p95 −11 to −14% at half load and −31 to −32% at ρ 0.9 on real w = 8 rounds (−12 to −13% on shuffled ones), and no load at which it is worse.
   - Fixed groups do better at ρ 0.9 (g8: −40%) but worse at half load (g8: +23%; cross-round g16: +81%), which is why the split is balanced.
7. **Boundary replication does not reduce work at the 0.95 target, and it costs tail latency** ([T2](docs/results/t2.md), [P2](docs/results/p2.md#t2-timed-boundary-replication-costs-tail-latency)).
   - Timed on the EPYC at equal recall (0.952), SOAR β 0.10 at nprobe 200 is slower than the base index at nprobe 220 in 15 of 15 cells: +4 to +5% at round p95 at half load, +22 to +34% at ρ 0.9. It scans about 1% more codes per query, its service time is 2.6% longer, and queueing amplifies the gap.
   - Within the 45 B/vector budget (β ≤ 0.15), copying border vectors into a second list reaches recall@50 0.95 with fewer probes (192 to 212 instead of 220) but 0.4 to 3.1% *more* codes scanned. SOAR's second list beats the closest one on every row and would save 15.3% at β = 1, for 76 B/vector hot.
   - An oracle shows why: a closest-second copy of every vector is worth about what doubling nprobe is worth (routing recall 0.9042 vs 0.9007 at nprobe 32), the margin picks copies only about 1.8× better than random, and the capacity bound then redirects 37 to 65% of them.
8. **A learned probe budget is a throughput lever, not a tail fix** ([T3](docs/engine/budget_learned.md), offline simulation on routing recall).
   - At equal routing recall and Robustness it scans 16.0% fewer codes than fixed nprobe 256 (the capped ε-rule: 15.0%).
   - But a round waits for its most expensive member: at matched mean work the learned rule's round max is 1.2 to 1.3× the fixed rule's, and the ε-rule's round p95 sits at its cap (1.93 to 1.95×) at every width. Capped at 1.25× it is equivalent to fixed nprobe 320 for 19% less mean work.
   - Measured in the engine (B5), the capped ε-rule gives recall@50 0.9633 against 0.9548 for 4% more codes, with codes p99/p50 of 3.2 instead of 1.08.
9. **No public trace shows parallel fan-out width** ([E2](docs/workloads.md)). In the released GPT-5 BrowseComp-Plus run (830 tasks, 21.7 search calls per task), 43 of 17,899 rounds are wider than one call (0.2%). In DeepResearchGym's 14.3M-request log, merging requests logged in the same second gives a mean width of 1.16. Every w ≥ 4 result here therefore rests on constructed rounds (LLM-decomposed TREC RAG 2025 and BrowseComp-Plus questions, each with a shuffled control).
10. **Where FAISS wins** ([E3](docs/results/e3.md)): build time (under 2 minutes on 8 threads against 4.5 on 10), recall per probe at nprobe 16 (0.781 vs 0.775), a batched call path (+20 to 30%), and, with a 64 B larger refine store, IVF-RaBitQ matches onebit's recall at about 0.4 of its speed.

## What I got wrong

- **"Memory-bound at 46 GB/s"** (Day 1). The first README said exact search was bound by memory bandwidth. The effective scan rate rises to about 70 GB/s at ≤ 256-d, so 46 GB/s was not a ceiling. Measured later on the M5: a read-only pass runs at 57 GB/s and the kernel consumes 16 GB/s, so the scan is compute-bound. I made the same assumption again in T4 (that a round's cost is list traffic), and on the M5 the measurement refuted it again (on the EPYC shared loads are worth more; next item).
- **What the EPYC's batching saving was.** The first P2 write-up credited the interleaved register-reuse nest with the 9.9 to 10.4% per w = 8 round measured on the EPYC. x86 has no interleaved nest (`RoundLoop::Interleaved` runs block-outer there), so that saving, and every timed T4 gain, comes from sharing list loads, which on the M5 was worth only 2 to 4%.
- **The scan budget, by about 8×.** PLAN budgeted a scan of 1 to 2% of the corpus per query (90–180k codes). The 0.95 line costs about 10%, which is why the 1,500 QPS/core target is missed. The per-code rates in the plan held; the amount of work did not.
- **B5's "1.04 M codes" was grid resolution.** B5 reported the cheapest configuration at recall 0.95 as nprobe 256 (11.7% of the corpus), the next point of a coarse grid (128, 192, 256). In steps of 4 lists it is nprobe 220: 891,714 codes, 10.1%. Against the coarse figure every replication variant would have looked 11 to 14% cheaper than it is.
- **The 4-bit rerank tier.** Planned as the default, it fails the ceiling test on both datasets; on dbpedia nothing in the grid reached 0.95 with it (best 0.9299, every list probed).
- **An off-by-one list capacity.** Slack was an f32, so 1.2 × 99,000 / 100 came out as 1,188.00005 and the cap rounded up to 1,189. Slack is now f64 with a guard, and a test pins the value.
- **How much the scale α′ matters.** PLAN argued at length for α′ over the least-squares scale mean|r| (which shrinks the residual term by about 36%). Measured, it is worth 0.8 points of recall with no rerank and under half a point after one: right direction, smaller than the argument suggested.
- **Two wrong premises in the tail plan.** T1's row said FIFO "interleaves rounds"; it never did (finding 5). T4's exit said the shuffled control would show "no gain"; at nprobe 220 unrelated queries share 45 to 51% of their list visits by chance, so the control gains about two thirds of what real rounds gain.
- **The T4 gate statistic.** The gate was first read as pairwise Jaccard ≥ 0.30, which fails in all 18 cells (0.19 to 0.28), then redefined as the share of list visits merged, which passes. Both readings are in [workloads.md §6](docs/workloads.md); on the M5 the outcome (2 to 4% from shared loads) suggests the first reading was the better predictor.
- **The T2 latency prediction.** I predicted the replication A/B would show nothing beyond the A/A spread, since it does not reduce work. Timed, it is slower in every cell: about 1% more codes per query becomes +22 to +34% at round p95 under high load. A small difference in work is not a small difference in tail.
- **A diagnostic I ran wrong on the server.** To test whether workers on separate chiplets scale better, I first pinned with `taskset` on the isolated CPUs, where the kernel does no load balancing, so all threads shared one core (102 QPS per worker). The rerun on non-isolated CPUs is the one reported ([P2](docs/results/p2.md#memory-headroom-does-a-third-worker-slow-the-others)); the bad runs are kept and named there.
- **A noisy table I nearly reported.** An early four-thread T4 run on the M5 showed a 27 to 37% gain; it was taken while another job was running and was noise. The repeat shows 6 to 7% for shared loads and 16% interleaved.
- **Bugs that tests or replays caught:**
  - the admission rule as specified locked itself out (11 of 32 replayed rows shed more than 99% of rounds); a round that finds the queue empty is now always admitted;
  - the per-query collectors in the batched scan were created at capacity 1 (caught by the zero-allocation test on its first run);
  - the first rerank path sized its buffers by each query's outcome;
  - the E3 driver passed `load --out` a name containing a dot, so every run of a family overwrote one summary file; summaries were rebuilt from the per-query CSVs and are marked `"reconstructed": true`.
- **The E3 machine state.** The first "clean" latency session ran with the laptop lid closed: DarkWake, maintenance daemons, six sleeps, a 1.4 to 2× swing in speed across the day. The A/A spread of the real engine between sessions is 0.5% at round p95 for ρ = 0.5 but 29% for ρ = 0.8. Timed scripts now refuse to run on battery or in Low Power Mode (`scripts/machine_guard.py`), and the timed results moved to Linux.

## 1B extrapolation

**Arithmetic on measured per-shard numbers. Never measured.** 113 shards of this index (113 × 8.84M = 0.999B), every query sent to every shard, results merged. Assumes independent shards, uniform difficulty, no network or merge cost.

At 8.8M the per-stage roofline (work × rates from earlier microbenchmarks) predicts 2.29 ms per query (437 QPS) at the default configuration, against 2.03 to 2.55 ms measured: within the 2× the plan required.

| Per 1B query, default configuration | Extrapolated |
|---|---|
| Core time | 113 × 2.3 ms = 0.26 core-seconds |
| Bytes read | 113 × 38.3 MB = 4.3 GB |
| Throughput | 3.9 QPS/core; 1,000 QPS needs about 260 cores |
| Memory | 38 GB hot + 196 GB rerank tier + 4 GB list map + 0.5 GB routing ≈ 239 GB |
| At nprobe 64 (recall@50 0.89) | 0.07 core-seconds, 1.3 GB, about 15 QPS/core |

- **"Under 100 ms at 1B" is a statement about cores, not the kernel.** 0.26 core-seconds fits in 100 ms only with the shard searches spread over roughly three cores' worth of free capacity, before fan-out and merge.
- **The shard p99 is the floor, not the tail.** A 1B query waits for its slowest shard, so its p50 is the shard p99.39 and its p99 is the shard p99.991. A w = 32 round waits for the slowest of 3,616 shard searches: its p95 is the shard p99.9986. That quantile needs millions of clean samples per configuration. The Linux run measured single-shard query p99.9 (8.65 ms at half load) from about 10,000 queries per point, not p99.99 and beyond.

Full table and assumptions: [B5, roofline](docs/results/b5.md#per-stage-roofline-and-the-1b-extrapolation), `results/b5/roofline.json`.

## Status

**Built and measured on work and quality:** the engine (B1–B5), harness (E1), workloads (E2), baseline (E3), boundary replication (T2), learned budget offline (T3), scheduling and admission policies (T1), batched scan kernel (T4).

**Timed on pinned Linux bare metal** (P2, AMD EPYC 7443P, 17 h, €4.91): the AVX2 kernel's first execution, the T1 grid (589 runs), T4's balanced split with its acceptance test (800) and fixed-group grid (643), and T2's latency A/B (186). 289 tests pass (`cargo test --release`) on both the M5 and the EPYC, including bit-identity with exact search at nprobe = nlist and zero allocations per query.

**Not done:**

- **From P2's plan:** rounds at w up to 32 (w ≤ 8 was run), thread scaling beyond three workers, FAISS under the same load generator.
- **x86 gaps:** no AVX2 tier-2 scorer (x86 reranks scalar) and no AVX2 interleaved nest (x86 batches with block-outer).
- **T3 in the engine.** T3 has no engine implementation; its results are an offline simulation.
- **Not built:** metadata filters, online updates, a near-duplicate query cache, a hierarchical centroid stage for 1B.

## Reproduce

Rust 1.94 or later, [uv](https://docs.astral.sh/uv/) for the Python scripts. Nothing calls a paid API.

```sh
cargo test --release                                   # 289 tests

# Small and fast: dbpedia-100k (OpenAI 3072-d), exact search and the truncation sweep
uv run scripts/fetch_dbpedia.py
cargo run --release --bin gt -- data/dbpedia100k/base.fvecs data/dbpedia100k/queries.fvecs data/dbpedia100k/gt100.ivecs
cargo run --release --bin bench -- data/dbpedia100k flat 256

# MS MARCO 8.8M: fetch, embed (about 8 h on an M5, resumable), exact ground truth
uv run scripts/fetch_msmarco.py
uv run scripts/embed.py queries && uv run scripts/embed.py base
sh scripts/gt_all.sh

# Build the default index (4.5 min), then recall, work and timing on dev-small
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json \
    --nlist 2200 --slack 1.2 --tier2-bits 6 --out data/index/msmarco_n2200_s1.2_b6
cargo run --release --bin bench -- index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --truth data/msmarco/gt/dev.d256.top100.ivecs --nprobe 220,256 --kprime 2000

# Under load: saturation, then open-loop bursts of 8 on 3 workers at half load
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --nprobe 256 --kprime 2000 --workers 3 --saturate
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --nprobe 256 --kprime 2000 --workers 3 \
    --mode burst --width 8 --rho 0.5 --sat-qps <QPS> --duration 10 --out results/load/coded_w8
uv run scripts/analyze_load.py results/load/coded_w8.json
```

Full pipelines, with every flag:

- data and embedding: [data.md](docs/data.md); ground truth and metrics: [groundtruth.md](docs/groundtruth.md);
- agent workloads: [workloads.md §9](docs/workloads.md); the harness and the E3, T1 and T4 grids: [eval.md](docs/eval.md);
- relevance evaluation and sweeps: [B5](docs/results/b5.md); FAISS comparison: [E3](docs/results/e3.md);
- the timed Linux run: [scripts/cloud/README.md](scripts/cloud/README.md); every script: [scripts/README.md](scripts/README.md).

## Repository layout

```
src/            the engine: partition (ivf), codes (quant), scan kernel, collector, search, batched rounds,
                budgets, index format, load generator (loadgen)
src/bin/        build-index, gt, bench, load, kernelbench, roundbench
tests/          end-to-end CLI test and the zero-allocation tests
scripts/        data, ground truth, workloads, timed-run drivers and reports (Python via uv, shell)
docs/engine/    line-by-line explainers of each core module
docs/results/   the stage-by-stage notebook (B1–B5, E1–E3, T1–T4, P2)
docs/           data, ground truth, workloads, harness (eval.md), research notes
results/        committed summaries behind every table; results/linux/ is the timed P2 run
```

## Caveats

- **The model flatters the numbers.** `arctic-embed-m-v1.5` was trained on MS MARCO train queries and with Matryoshka truncation to 256-d. The 256-d ceiling (0.8785 recall@50 of the 768-d truth) and everything measured against it would be worse for a generic model or another domain. Queries further from the corpus already route worse: recall@50 is 0.972 on the TREC RAG sub-queries but 0.932 on BrowseComp-Plus and 0.934 on DeepResearchGym queries.
- **The Mac is not a server.** Four performance cores, no pinning, a clock that changes with load and power state. Mac latencies are provisional; the timed tails are from the Linux box.
- **One Linux machine, one boot.** The EPYC's A/A floor (0 to 3%) measures noise within the run, not between machines. Boost was left on, the tier-2 rerank is scalar on x86, and round tails were run at w ≤ 8 only ([P2 caveats](docs/results/p2.md#caveats)). Memory bandwidth is not a factor: three workers use about a third of it, and per-worker throughput with three is 95.8% of one ([P2](docs/results/p2.md#memory-headroom-does-a-third-worker-slow-the-others)).
- **The timed batching gains are the shared-load kernel.** x86 has no interleaved nest, so P2's T4 results did not use the nest that pays most on the M5.
- **Fan-out width is constructed.** No public trace shows it (finding 9). Width, think times and the round model are assumptions informed by DeepResearchGym and BrowseComp-Plus; DeepResearchGym queries come from another corpus and are used for structure and latency, never relevance.
- **T3 is an offline simulation**, labelled as such; it has no engine implementation.
- **FAISS fairness.** FAISS was tuned over nprobe, k′, two refine widths and both call modes, not over its other switches. Its fast-scan kernels target AVX2/AVX-512 and ran here through a NEON translation layer, so the x86 comparison may differ.
- **Data licences.** MS MARCO is non-commercial: this repository holds code and metrics only, no passages, queries, qrels or embeddings. BrowseComp-Plus text (questions, trajectories, derived sub-queries, their embeddings) is never published; only counts and metrics are. DeepResearchGym logs are CC-BY-4.0 and stay local too.
- **One seed, one index build** for most engine results; k-means seed variance was not measured.

## Notebook

Every table, command and caveat from each stage, in the order the work was done: [docs/results/](docs/results/README.md).

| | | |
|---|---|---|
| [Day 1](docs/results/day1.md): exact search, truncation | [B1](docs/results/b1.md): balanced IVF | [E1](docs/results/e1.md): load harness |
| [B2](docs/results/b2.md): codes, ceiling test, ablation | [B3](docs/results/b3.md): scan kernel | [B4](docs/results/b4.md): pipeline, collector, budgets |
| [B4b](docs/results/b4b.md): SIMD rerank | [B5 prep](docs/results/b5-prep.md): index on disk | [B5](docs/results/b5.md): MS MARCO 8.8M |
| [E2](docs/workloads.md): agent workloads | [E3](docs/results/e3.md): baseline under fan-out, FAISS | [T2](docs/results/t2.md): boundary replication |
| [T3](docs/engine/budget_learned.md): learned budget | [T1](docs/results/t1.md): scheduling, admission | [T4](docs/results/t4.md): batched scan |
| [P2](docs/results/p2.md): Linux bare metal, timed T1/T4/T2 | | |
