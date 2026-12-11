# onebit

A CPU vector search engine in Rust (balanced IVF + 32-byte residual sign codes + SIMD lookup-table scan + 4-bit rerank), built to answer one question: **what sets tail latency when AI agents fire many searches per task, and what cuts it without losing quality?**

> Status (2026-12-11): **B0–B5 done.** The engine (balanced IVF, 32-byte residual sign codes, NEON lookup-table scan, 6-bit rerank, allocation-free query path, mmap'd index) runs on the full MS MARCO passage collection (8.8M). Default configuration: 2,200 lists, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000 → recall@50 0.955 vs exact 256-d search, **nDCG@10 0.4063 on dev-small, −0.0138 [−0.0170, −0.0106] vs exact 768-d float search**, 38 B/vector hot, 4.5 min build. It costs a scan of 11.7% of the corpus per query (about 400 QPS/core on a shared laptop, provisional), so the 1,500 QPS/core target is missed at that quality: routing, not the codes, is the bottleneck ([B5](#b5-ms-marco-88m)). Also done: the open-loop fan-out load harness (E1), agent workloads (E2a), ground truth and relevance evaluation. Next: E3 (baseline report, FAISS curve), then T2/T3 (replication, probe budgets), which is where the routing cost gets attacked. The design comes from 2025–26 research against the targets Exa cares about; the focus is **tail latency under agent fan-out**. See [PLAN.md](PLAN.md).

## Quickstart

```sh
uv run scripts/fetch_dbpedia.py                     # 100k × 3072-d OpenAI embeddings → data/dbpedia100k
cargo run --release --bin gt -- data/dbpedia100k/base.fvecs data/dbpedia100k/queries.fvecs data/dbpedia100k/gt100.ivecs
uv run scripts/verify_gt.py data/dbpedia100k        # Rust ground truth vs numpy
cargo run --release --bin bench -- data/dbpedia100k flat        # exact, 3072-d
cargo run --release --bin bench -- data/dbpedia100k flat 256    # exact, Matryoshka-truncated to 256-d
cargo test --release
```

Every run appends a JSON line to `results/runs.jsonl`.

## Results so far

### Day 1: exact search and Matryoshka truncation (dbpedia-100k, Apple M5, 1 core)

The ground truth (top-100, 3072-d) was cross-checked against numpy on 200 queries: 100% set overlap and identical k-th scores. 98% of the lists match in exact order; the rest differ only by swapping near-tied neighbours.

| dims | bytes/vec | recall@10 vs 3072-d truth | QPS/core | p50 | p99 |
|---:|---:|---:|---:|---:|---:|
| 3072 | 12,288 | 1.000 | 37.6 | 26.4 ms | 29.6 ms |
| 1536 | 6,144 | 0.891 | 85.8 | 11.4 ms | 13.4 ms |
| 1024 | 4,096 | 0.834 | 134 | 7.2 ms | 8.7 ms |
| 512 | 2,048 | 0.721 | 305 | 3.2 ms | 3.8 ms |
| 256 | 1,024 | 0.567 | 678 | 1.5 ms | 1.8 ms |
| 128 | 512 | 0.394 | 1,390 | 0.71 ms | 0.87 ms |
| 64 | 256 | 0.219 | 2,753 | 0.36 ms | 0.45 ms |

**First observations**
- Truncating to 256-d alone keeps only 57% of the true top-10, so it only works as a first stage that over-fetches candidates and then rescores them. The k′ sweep (Experiment A) measures how many candidates that takes.
- The truth set here is 3072-d neighbours, not relevance. Losing a "true" neighbour may not hurt search quality at all. Measuring that needs human judgements (MS MARCO qrels, Day 7).
- Throughput roughly tracks bytes scanned, but not exactly. The effective scan rate rises from 46 GB/s at 3072-d (1.2 GB per query) to about 70 GB/s at 64–256-d (25–101 MB per query). So 46 GB/s is not this core's bandwidth ceiling, and "memory-bound" is not yet established. *Correction (Day 2): an earlier version of this README said it was.* Pinning that down needs an L1-resident kernel ceiling and a thread-scaling run. The direction still holds: fewer bytes per vector means faster scans, which is the case for 1-bit codes (32 bytes per vector instead of 12,288).

### B1: balanced IVF on dbpedia-100k (256-d)

`src/ivf.rs` is a CSR inverted file built with balanced spherical k-means: the list-size cap `L_max = ⌈slack · N / nlist⌉` is enforced inside every k-means iteration and again in the final assignment. Scoring inside lists is still exact f32, so this section measures **routing only**: which lists get probed, and how much work that is. Line-by-line explainer: [docs/engine/ivf.md](docs/engine/ivf.md).

```sh
# 256-d truth, so IVF loss can be separated from truncation loss
cargo run --release --bin gt -- data/dbpedia100k/base.fvecs data/dbpedia100k/queries.fvecs data/dbpedia100k/gt100_d256.ivecs 100 256
cargo run --release --bin bench -- data/dbpedia100k ivf 100 256 1.2    # <NLIST> [DIMS] [SLACK]; SLACK=inf is unconstrained
```

Setup: N = 99,000, 1,000 queries, top-50 fetched per query, 64 training rows per list, 10 iterations, seed 0. Recall and work counters are over all 1,000 queries; latency is over 980, because the first 20 are an untimed warm-up. Recall is against the **256-d** exact neighbours. Since in-list scoring is exact, recall@50 here *is* routing recall (the share of the true top-50 sitting in the probed lists).

**Correctness on real data.** At `nprobe = nlist` all nine 256-d configurations below return recall@10 = recall@50 = 1.0000 against the 256-d truth. So does the full 3072-d index (nlist 100, slack 1.2) against `gt100.ivecs`. The unit tests check the stronger property: ids and score bits identical to `flat::search`.

**List balance** (sizes in vectors):

| nlist | slack | L_max | min / median / max | max ÷ mean | not in top-1 list | beyond top-8 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1.05 | 3,249 | 2,157 / 3,249 / 3,249 | 1.05 | 11.5% | 0.24% |
| 32 | 1.2 | 3,713 | 1,416 / 3,203 / 3,713 | 1.20 | 7.7% | 0.00% |
| 32 | ∞ | – | 1,494 / 2,615 / 7,397 | 2.39 | 0% | 0% |
| 100 | 1.05 | 1,040 | 399 / 1,040 / 1,040 | 1.05 | 10.5% | 0.66% |
| 100 | 1.2 | 1,188 | 265 / 1,136 / 1,188 | 1.20 | 7.1% | 0.13% |
| 100 | ∞ | – | 218 / 928 / 2,515 | 2.54 | 0% | 0% |
| 316 | 1.05 | 329 | 108 / 329 / 329 | 1.05 | 11.1% | 1.54% |
| 316 | 1.2 | 376 | 56 / 367 / 376 | 1.20 | 7.2% | 0.16% |
| 316 | ∞ | – | 34 / 289 / 833 | 2.66 | 0% | 0% |

**Recall and work vs nprobe, nlist = 100.** Each cell pair is `recall@10 / recall@50` and `mean / p99 vectors scanned` per query.

| nprobe | slack 1.05 recall | scanned | slack 1.2 recall | scanned | slack ∞ recall | scanned |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.473 / 0.422 | 1,013 / 1,040 | 0.497 / 0.446 | 1,068 / 1,188 | 0.514 / 0.462 | 1,181 / 2,515 |
| 2 | 0.627 / 0.565 | 2,016 / 2,080 | 0.649 / 0.590 | 2,097 / 2,376 | 0.670 / 0.614 | 2,284 / 3,937 |
| 4 | 0.763 / 0.707 | 4,015 / 4,160 | 0.780 / 0.727 | 4,151 / 4,752 | 0.798 / 0.750 | 4,467 / 6,877 |
| 8 | 0.868 / 0.826 | 8,009 / 8,320 | 0.879 / 0.839 | 8,223 / 9,504 | 0.900 / 0.859 | 8,741 / 12,297 |
| 16 | 0.942 / 0.916 | 15,951 / 16,640 | 0.951 / 0.926 | 16,292 / 18,850 | 0.959 / 0.934 | 17,234 / 24,015 |
| 32 | 0.982 / 0.971 | 31,780 / 33,145 | 0.986 / 0.975 | 32,105 / 36,209 | 0.987 / 0.977 | 33,312 / 42,232 |
| 64 | 0.998 / 0.996 | 63,528 / 65,229 | 0.998 / 0.996 | 63,682 / 67,026 | 0.998 / 0.996 | 64,801 / 71,538 |
| 100 | 1.000 / 1.000 | 99,000 | 1.000 / 1.000 | 99,000 | 1.000 / 1.000 | 99,000 |

**Other list counts** (recall@50 and `mean / p99` vectors scanned; slack 1.2 vs ∞):

| nlist | nprobe | slack 1.2 recall@50 | scanned | slack ∞ recall@50 | scanned |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0.498 | 3,249 / 3,713 | 0.535 | 3,664 / 7,397 |
| 32 | 4 | 0.817 | 12,865 / 14,852 | 0.839 | 13,577 / 19,507 |
| 32 | 8 | 0.924 | 25,257 / 28,588 | 0.932 | 25,887 / 34,030 |
| 316 | 1 | 0.373 | 338 / 376 | 0.404 | 388 / 778 |
| 316 | 8 | 0.753 | 2,625 / 3,008 | 0.769 | 2,730 / 3,851 |
| 316 | 32 | 0.921 | 10,378 / 11,891 | 0.925 | 10,584 / 13,480 |
| 316 | 64 | 0.969 | 20,622 / 23,242 | 0.970 | 20,881 / 25,294 |

The full sweep (all slacks, recall against both truths, latency, per-stage time) is in `results/runs.jsonl`.

**Observations**
- **Unconstrained k-means is lopsided here too, and the cap removes it.** With slack ∞ the largest list is 2.4–2.7× the mean at every nlist. That shows up directly in the work tail: at nlist 100, nprobe 1, the p99 query scans 2,515 vectors against a mean of 1,181 (2.1×). With slack 1.2 it is 1,188 against 1,068 (1.1×), and with slack 1.05 it is 1,040 against 1,013. At nprobe 8 the p99 ÷ mean ratios are 1.41 (∞), 1.16 (1.2) and 1.04 (1.05).
- **Balance is not free: at the same nprobe it costs routing recall.** nlist 100, nprobe 8: recall@50 is 0.859 unconstrained, 0.839 at slack 1.2, 0.826 at slack 1.05. Across the sweep the gap at nprobe ≤ 8 is about 1–4 points at slack 1.2 and up to 5 at slack 1.05; by nprobe 32 it is under half a point at slack 1.2. Balanced lists also scan fewer vectors at the same nprobe (mean 8,223 vs 8,741; p99 9,504 vs 12,297), so the same-nprobe comparison flatters the unconstrained index. This sweep doubles nprobe at each step, which is too coarse to say which one wins at matched p99 work. That comparison needs a finer sweep and is not shown.
- **Slack 1.2 looks like the better trade than 1.05 on this data.** Going from 1.2 to 1.05 raises the share of vectors denied their best list from about 7% to about 11%, raises the share pushed outside their top-8 lists up to 1.54% (nlist 316), and costs a further 1–2.5 points of recall@50 at nprobe ≤ 16, for a worst-case list about 12% smaller.
- **Routing, not scoring, is the limit on this dataset.** Reaching recall@50 ≈ 0.92 takes 25k scanned vectors at nlist 32 (nprobe 8), 16k at nlist 100 (nprobe 16) and 10k at nlist 316 (nprobe 32): more, smaller lists are cheaper, but even the best of these scans 10% of the collection. The mean cosine between a vector and its centroid is only 0.46–0.55, so the data is weakly clustered at this size.

**Caveats**
- **Latency numbers from this run are provisional and are not tabulated.** Other heavy jobs were running on the machine (load average 6–20 across the runs). Exact 256-d search, measured during the first sweep, took 8–13 ms at p50 against 1.46 ms on Day 1, so timings were inflated by up to roughly 6×, and unevenly. `results/runs.jsonl` holds the raw QPS, p50/p99 and per-stage times; treat them as an upper bound. "Vectors scanned" is deterministic and is the number to trust here. For orientation only, at nlist 100, slack 1.2, nprobe 16 the loaded machine measured p50 1.3 ms, of which centroid scoring was about 10 µs.
- **dbpedia-100k is small.** 99,000 vectors give only 313–3,094 per list, and the sample of 64 training rows per list is 2–20% of the data. Balance effects at 8.8M vectors and thousands of lists may differ. MS MARCO (B0) is the real test.
- **The queries are 1,000 held-out documents**, not user queries. They are distributed like the base set, which makes routing easier than real query traffic would.
- **One seed.** No variance across k-means seeds was measured.
- Recall here is agreement with exact 256-d search, not search quality.

### E1: load harness (open-loop, fan-out aware)

`src/bin/load.rs` drives any engine with agent-shaped load and `scripts/analyze_load.py` turns the records into round and task latencies. How it works and why: [docs/eval.md](docs/eval.md).

- **Open loop.** Tasks arrive on a precomputed, seeded Poisson schedule. Latency is measured from the *intended* time, so a stalled server cannot hide the queries it delayed (no coordinated omission; there is a unit test for exactly that).
- **Semi-open tasks.** A task's next round is released when the previous one completes, plus think time. `burst` mode enqueues a round's w sub-queries at once; `dispersed` mode spreads them as a Poisson stream and reassembles rounds afterwards.
- **Server.** c = 3 worker threads, one FIFO queue, one query per worker; the generator spin-waits on the fourth performance core. Records are preallocated.
- **Analysis.** Round latency = slowest sub-query. Bootstrap 95% intervals resampled over rounds. A trace-driven simulation replays the same arrivals and recorded service times through an ideal 3-server FIFO queue; measured ÷ simulated shows what queueing alone does not explain. An A/A pair gives the noise floor.

```sh
cargo run --release --bin load -- --engine null --workers 3 --saturate
cargo run --release --bin load -- --engine null --null-us 100 --workers 3 --mode burst --width 8 \
    --rho 0.5 --sat-qps <QPS> --duration 10 --out results/load/null_w8_a
uv run scripts/analyze_load.py results/load/null_w8_a.json --aa results/load/null_w8_b.json
uv run scripts/test_analyze_load.py
```

**Smoke runs. Every number below is provisional and must not be quoted.** They were taken on 2026-12-10 while the MS MARCO embedding job and other heavy processes were running (load average 34–55 on a 10-core laptop; a clean run needs it near the worker count). They show that the pipeline works end to end and how much a busy machine distorts latency. They do not characterise the harness or the index. All runs: burst mode, c = 3, ρ = 0.5 of a saturation throughput measured moments earlier, 10–12 s, 1 s warm-up. Times in ms; brackets are bootstrap 95% intervals.

| Run | Rounds | Service p50 / p99 | Query p50 | Query p99 | Round p50 | Round p95 | Round p99 | Round p50 measured ÷ simulated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| null 100 µs, w = 1 | 92,979 | 0.100 / 0.543 | 0.138 | 136.7 | 0.138 [0.137–0.139] | 92.4 [91.1–93.2] | 136.7 [136.1–137.6] | 1.38 |
| null 100 µs, w = 8 (A) | 11,641 | 0.100 / 0.383 | 0.436 | 166.8 | 0.579 [0.568–0.590] | 67.4 [64.6–69.5] | 167.9 [158.8–174.2] | 1.63 |
| null 100 µs, w = 8 (B, same config) | 11,641 | 0.100 / 0.144 | 0.308 | 72.4 | 0.359 [0.351–0.370] | 25.6 [21.7–29.9] | 72.8 [70.2–76.6] | 1.20 |
| IVF 256-d, nlist 100, slack 1.2, nprobe 16, w = 8 | 564 | 1.914 / 12.741 | 5.444 | 107.9 | 7.47 [7.01–7.97] | 43.3 [35.1–68.7] | 119.8 [99.2–131.0] | 1.10 |

What these provisional runs do and do not show:

- **The medians behave as the model says.** The null engine's median service time is its configured 100 µs. At w = 8 on 3 workers the burst floor is ⌈8/3⌉ = 3 service times = 0.30 ms, and the round p50 was 0.36–0.58 ms. For IVF the floor is 5.7 ms and the round p50 was 7.5 ms.
- **The tails are the machine, not the harness.** A 100 µs spin recorded service times up to 44–113 ms, and the generator thread itself was up to 44–76 ms late (p99 27–36 ms). Both mean the OS took the cores away. The harness reports this instead of hiding it: generator lag is a column in every analysis.
- **The A/A spread is enormous here.** Two identical null runs differed by 38% at round p50 and 57–62% at round p95/p99, and the bootstrap intervals of the difference exclude zero. So on this loaded machine, between-run drift dwarfs within-run sampling error, and no comparison between configurations would be valid. Saturation throughput itself moved between 18.5k and 28.6k QPS within five minutes (the ideal is 30k).
- **The IVF row has only 564 rounds**, far below the 10,000 per point that PLAN §4.4 requires, and the B1 index still allocates per query.

Summaries, analyses and CCDF plots are in `results/load/`; the raw per-query CSVs are in `results/raw/` (gitignored). The E1 exit criterion, "harness tail characterised; A/A spread known", needs these runs repeated on an idle machine.

### B2: 32-byte codes and the 4-bit rerank tier (dbpedia-100k)

`src/quant.rs` and `src/search.rs` add the compressed path on top of the B1 partition. Line-by-line explainer with the derivations: [docs/engine/quant.md](docs/engine/quant.md).

- **Tier 1 (scan):** per vector, the sign bits of its residual against the list anchor (32 B) plus one f16 scale α′ = ‖r‖²/‖r‖₁. Score estimate: ⟨q, x⟩ ≈ ⟨q, anchor⟩ + α′ · Σ qᵢ(2bᵢ − 1). With the 4 B id that is 38 B per vector on the scan path.
- **Tier 2 (rerank):** a b-bit scalar code with per-vector min/max, stored by id; b ∈ {4, 5, 6, 8}, of the vector itself ("direct") or of its residual against the anchor. The default is the 4-bit residual code, 132 B. The scan keeps the best k′ candidates; tier 2 re-scores them and returns the top 50.
- **Memory (review finding, fixed here):** `Ivf::build` now reads rows through a `Rows` trait, implemented by the in-memory f32 `Matrix` and by a new mmap'd f16 file type (`io::F16Matrix`). The list-ordered f32 copy of the rows is optional. The 8.8M build therefore needs neither the 9 GB f32 matrix nor a second copy of it.

```sh
cargo run --release --bin bench -- data/dbpedia100k ivfq 100 256 1.2    # <NLIST> [DIMS] [SLACK] [ENCODERS]
uv run scripts/tier2_bits_whatif.py data/dbpedia100k                    # numpy cross-check of the direct ceiling rows
```

Setup: the B1 index (N = 99,000, 256-d, nlist 100, slack 1.2, seed 0), 1,000 queries, k = 50. Every recall below is recall@50 against the exact **256-d** neighbours unless it says otherwise. This stage measures recall only; the scan is the scalar reference estimator, not the B3 kernel.

**Tier-2 ceiling test: 4 and 5 bits fail, 6 and 8 pass.** Take the *exact* 256-d top-500 for each query, re-rank it with tier 2 alone, and measure recall@50. Routing and tier 1 are not involved, so this is the most any pipeline ending in that tier-2 code can reach. Target (PLAN §2.2, B2 exit): ≥ 0.97.

| Tier-2 code | Bits per dim | Bytes per record | Recall@50 from the exact top-500 | Score RMSE | Verdict |
|---|---:|---:|---:|---:|---|
| of x (direct) | 4 | 132 | 0.9149 | 0.00709 | fail |
| of x (direct) | 5 | 164 | 0.9578 | 0.00341 | fail |
| of x (direct) | 6 | 196 | 0.9780 | 0.00169 | pass |
| of x (direct) | 8 | 260 | 0.9942 | 0.00042 | pass |
| **of x − anchor (residual), default** | **4** | **132** | **0.9302** | 0.00575 | **fail** |
| of x − anchor (residual) | 5 | 164 | 0.9644 | 0.00278 | fail |
| of x − anchor (residual) | 6 | 196 | 0.9821 | 0.00137 | pass |
| of x − anchor (residual) | 8 | 260 | 0.9950 | 0.00034 | pass |

- For scale: the mean exact-score gap between ranks 50 and 51 is 0.00075, and the top 50 span 0.165.
- Every row is the same to within 0.0001 from the exact top-100, top-200 and top-1000.
- All eight configurations run in the engine (`CodeParams::tier2_bits`, `Tier2Kind`). Record size is ⌈256·b/8⌉ + 4 bytes, codes packed as one bit stream; scoring is decode-free at every width.
- `scripts/tier2_bits_whatif.py` repeats the direct rows in numpy, independently of the Rust code: 0.9149 / 0.9578 / 0.9780 / 0.9942.

**Decision rule.** The default stays the 4-bit residual code until the same test has been run on MS MARCO (B5). Then: **the smallest b that reaches 0.97 there becomes the default.** dbpedia does not decide it, because the verdict depends on the score gap at rank 50, and this is a different model (see the caveats).

**Upper bound: exact rows inside the probed lists** (the B1 path; this is routing recall).

| nprobe | Recall@50 vs 256-d | Recall@50 vs 3072-d | Vectors scanned (mean) |
|---:|---:|---:|---:|
| 8 | 0.8392 | 0.5132 | 8,223 |
| 16 | 0.9264 | 0.5384 | 16,292 |
| 32 | 0.9753 | 0.5513 | 32,105 |
| 64 | 0.9960 | 0.5579 | 63,682 |

**Tier-1 encoder ablation** at nprobe 32 (routing ceiling 0.9753). All encoders store 32 B of sign bits per vector on the same partition; only what the bits describe, the scale, and the form of the query change. Both tier-2 columns are the **4-bit** codes ("Tier-2 rerank" = direct, "Residual tier-2" = residual); the wider codes were only run through the ceiling test above. "Exact rerank" re-scores the k′ candidates with the f32 rows, so it equals the share of the true top-50 that tier 1 kept among its k′ candidates. The last three columns compare the tier-1 estimate with the true score over every scanned code of 100 queries.

| # | Encoder | Tier 1 only | Tier-2 rerank, k′ = 200 | k′ = 500 | Residual tier-2, k′ = 200 | k′ = 500 | Exact rerank, k′ = 200 | k′ = 500 | Corr. | Slope | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | sign(x), no scale (Exa 2024) | 0.5372 | 0.8280 | 0.8869 | 0.8341 | 0.8998 | 0.8476 | 0.9399 | 0.880 | 1.00 | 0.0479 |
| 1b | sign(x), α′ | 0.5406 | 0.8304 | 0.8891 | 0.8372 | 0.9025 | 0.8510 | 0.9434 | 0.881 | 1.00 | 0.0478 |
| 2 | sign(x − global mean), α′ | 0.5449 | 0.8360 | 0.8892 | 0.8423 | 0.9026 | 0.8574 | 0.9442 | 0.892 | 1.00 | 0.0444 |
| **3** | **sign(x − anchor), α′ (default)** | **0.5731** | **0.8527** | **0.8955** | **0.8609** | **0.9091** | **0.8800** | **0.9558** | 0.907 | 1.00 | 0.0406 |
| 4b | residual, scale = mean\|r\| | 0.5651 | 0.8460 | 0.8928 | 0.8537 | 0.9066 | 0.8708 | 0.9510 | 0.912 | 0.76 | 0.0366 |
| 4c | residual, no per-vector scale | 0.5606 | 0.8466 | 0.8939 | 0.8540 | 0.9073 | 0.8710 | 0.9520 | 0.907 | 1.00 | 0.0408 |
| 5 | RaBitQ (residual + random rotation) | 0.5793 | 0.8546 | 0.8948 | 0.8636 | 0.9089 | 0.8840 | 0.9552 | 0.909 | 1.00 | 0.0401 |
| 6 | Hamming, query = sign(q − anchor) | 0.3861 | 0.6772 | 0.8180 | 0.6781 | 0.8242 | 0.6799 | 0.8386 | 0.784 | 0.70 | 0.0553 |
| 6b | Hamming, query = sign(q), residual codes | 0.4108 | 0.7077 | 0.8327 | 0.7095 | 0.8401 | 0.7121 | 0.8580 | 0.834 | 0.76 | 0.0488 |
| 6c | Hamming, sign(x) vs sign(q) | 0.3724 | 0.6425 | 0.7872 | 0.6432 | 0.7913 | 0.6443 | 0.8010 | 0.764 | 0.66 | 0.0907 |

Rows 1b, 6b and 6c are additions to PLAN's list. "No per-vector scale" (1, 4c, 6c) uses one constant for all vectors, the collection's mean α′.

**Default encoder, nprobe sweep.**

| nprobe | Tier 1 only | Tier-2 rerank, k′ = 200 | k′ = 500 | k′ = 1000 | Residual tier-2, k′ = 500 | Exact rerank, k′ = 500 | k′ = 1000 | Exact rows in lists |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.5424 | 0.7736 | 0.8041 | 0.8073 | 0.8122 | 0.8330 | 0.8384 | 0.8392 |
| 16 | 0.5652 | 0.8282 | 0.8667 | 0.8716 | 0.8785 | 0.9132 | 0.9243 | 0.9264 |
| 32 | 0.5731 | 0.8527 | 0.8955 | 0.9011 | 0.9091 | 0.9558 | 0.9712 | 0.9753 |
| 64 | 0.5753 | 0.8617 | 0.9051 | 0.9114 | 0.9192 | 0.9724 | 0.9907 | 0.9960 |

Against the 3072-d truth, the default with the tier-2 rerank at k′ = 500 reaches 0.506 / 0.531 / 0.544 / 0.549 at nprobe 8 / 16 / 32 / 64. Exact 256-d search itself reaches 0.5593 (the `"index":"exact_same_dim"` row in `results/runs.jsonl`, printed by the same bench run).

The full sweep (every encoder, k′ ∈ {50, 100, 200, 500, 1000}) is in `results/runs.jsonl` under `"index":"ivfq"`, `"index":"tier2_ceiling"` and `"index":"exact_same_dim"`.

**Observations**
- **The 4-bit rerank tier is the bottleneck, and it misses the B2 exit criterion.** Re-ranking the exact top-500 gives 0.915 (0.930 with the residual variant) against a target of 0.97. The tier-2 score error (RMSE 0.0071, exactly PLAN's estimate) is about nine times the gap between ranks 50 and 51. The result does not move between N = 100 and N = 1000, so the loss is swaps at the rank-50 boundary, and no larger k′ recovers it. The end-to-end numbers show the same thing: at nprobe 64, k′ = 1000, tier 1 hands over 0.991 of the true top-50 and 4-bit tier 2 returns 0.911. With a 4-bit tier 2, B4's exit criterion (recall@50 ≥ 0.95 on dbpedia) is out of reach.
- **Each extra bit halves the tier-2 error, and 6 bits is the first width that passes here.** RMSE goes 0.0071 → 0.0034 → 0.0017 → 0.0004 for 4 / 5 / 6 / 8 bits, as a grid with 2ᵇ − 1 steps predicts. The residual variant is worth 0.1–1.5 points at equal size (1.5 at 4 bits, 0.4 at 6, 0.1 at 8) but does not change which width passes: 196 B either way. The wider codes have only been through the ceiling test; their end-to-end recall behind tier 1 was not run.
- **Tier 1 does its job as a candidate filter.** At nprobe 32 the default keeps 0.956 of the true top-50 in 500 candidates and 0.971 in 1,000, against a routing ceiling of 0.975, while scanning 38 B per vector instead of 1,024 B. On its own it is a poor ranker (0.573 with no rerank), as expected from an estimate with RMSE 0.04 on scores whose top 50 span 0.165.
- **The ablation ranks the encoders as PLAN expected, but the gaps are small on this data.** Tier 1 only: raw signs 0.537, global centring 0.545, anchor residuals 0.573. After an exact rerank of 500 candidates the same three are 0.940, 0.944 and 0.956. The scale matters less than the reference: α′ beats mean|r| by 0.8 points and a single constant by 1.3 points with no rerank, and by under half a point at k′ = 500. mean|r| has the lowest RMSE of all rows and a slope of 0.76: it is the better reconstruction and the worse ranker, which is the argument for α′ in one line of the table.
- **The RaBitQ rotation buys little here.** +0.6 points with no rerank, nothing at k′ = 500 (0.9552 vs 0.9558). Its estimator is the same α′ formula in a rotated frame; what the rotation adds is a per-vector guarantee, and these residuals appear to be well spread already. Differences of this size are not established: one k-means seed, one rotation seed, no confidence intervals.
- **Binarising the query is expensive.** Hamming scoring loses 16–20 points with no rerank, and the best Hamming row needs 1,000 candidates (0.924) to keep fewer true neighbours than the f32 query keeps with 500 (0.956). Binarising the query against each list's anchor (row 6) is worse than binarising it once against the origin (row 6b); row 6 drops the ⟨anchor, r⟩ term, which is the likely reason, but that was not isolated.

**Caveats**
- **The queries are 1,000 held-out documents**, not user queries. They are distributed like the base set, which makes routing easier than real query traffic would; the effect on the codes was not measured.
- **This is the 256-d prefix of a 3072-d OpenAI model, not our MS MARCO model** (arctic-embed-m-v1.5, 768-d, trained for a 256-d prefix). Score gaps, residual shapes and value ranges may differ, and the tier-2 verdict depends directly on the rank-50 score gap. The ceiling test has to be repeated on MS MARCO before choosing a fallback. Against the 3072-d truth every row here is capped near 0.56 by the truncation itself.
- **dbpedia-100k is small and weakly clustered** (990 vectors per list, mean cosine to centroid 0.51). Anchor residuals should help more on tighter lists; not measured.
- **One seed, no confidence intervals.** Treat differences under about a point between encoders as unresolved.
- **No latency numbers.** The scan is the scalar reference (about 100 ns per code on a loaded machine; B3 targets 1–2 ns), and the embedding job was running throughout.
- Recall here is agreement with exact 256-d search, not search quality.

### B3: SIMD lookup-table scan kernel

`src/kernel.rs` replaces the scalar tier-1 scan. Codes are stored as 32-code transposed blocks (1 KB each); per query the 256 dimensions become 64 sixteen-entry u8 lookup tables; one `TBL` instruction then scores a 4-bit group of 16 codes, sums go into u16 lanes, and a float stage (two fused multiply-adds, a compare against the heap threshold, a bitmask) pushes only the survivors. Line-by-line explainer with the derivations and every `unsafe` justified: [docs/engine/kernel.md](docs/engine/kernel.md).

```sh
cargo run --release --bin kernelbench                                   # microbenchmark
cargo run --release --bin bench -- data/dbpedia100k ivfk 100 256 1.2    # f32 estimator vs u8 kernel, end to end
```

**All timings in this section are provisional.** The machine was loaded throughout (embedding job on the GPU and some CPU, plus desktop applications keeping three to four cores busy), and cycles per code assume a 4.4 GHz clock that was not measured.

**Correctness ladder** (125 tests, 30 of them new):

| rung | implementation | agreement with the rung above | status |
|---|---|---|---|
| 1 | f32 estimator, per dimension (`quant::asym_score_scalar`) | — | B2 |
| 2 | f32 lookup tables | to float rounding (1e-4) | tested |
| 3 | scalar u8 tables, u16 sums | within α′·32Δ per code; RMS 2.3Δα′ (limit 3Δα′) | tested |
| 4 | NEON | **bit-identical** scores, survivor masks and scan results | tested |
| 5 | AVX2 (`avx2` + `fma` + `f16c`, runtime-detected, scalar fallback) | same tests | **UNTESTED: compiles for x86_64, has never executed** (no x86 emulation on this machine; first run is P2, on Linux) |

**NaN never enters.** The kernel's survivor test `score ≥ threshold` drops a NaN, while the heap (`total_cmp`) would keep one, so NaN is refused at the inputs instead: non-finite vectors (and scales beyond f16) panic at encode time, non-finite queries panic at query time, and with finite inputs the float stage cannot produce NaN. Details and tests: kernel.md §8.

**Microbenchmark** (`kernelbench`; one thread, D = 256, lists of 1,024 codes = 32 full blocks, 31 short runs per row, G codes/s/core as median (best run)):

| data | workload | f32 estimator | scalar u8 | NEON | NEON, GB/s of codes | NEON, cycles/code at 4.4 GHz |
|---|---|---:|---:|---:|---:|---:|
| L2 (32 lists, 1 MB) | kernel only (nothing survives the threshold) | 0.011 | 0.051 (0.055) | **0.496 (0.496)** | 15.9 | 8.9 |
| L2 | scan into a k′ = 500 heap, new heap per pass over the 32 distinct lists | | 0.041 (0.045) | 0.201 (0.201) | 6.4 | 21.9 |
| DRAM (4,000 lists, 4.1 M codes, 131 MB) | kernel only | | 0.049 (0.053) | 0.494 (0.558) | 17.9 | 7.9 |
| DRAM | scan into a k′ = 500 heap, one heap per pass | | 0.049 (0.052) | 0.478 (0.479) | 15.3 | 9.2 |

GB/s and cycles are from the best run. Read-only pass over the same 131 MB (the memory roofline): 57 GB/s median, 63.5 best. Table build: 1.4 µs per query. All rows, the roofline and the table build are in `results/runs.jsonl` under `"index":"kernelbench"`, with the git revision.

- **Exit target (≥ 0.5 G codes/s/core in L2): not established.** The kernel alone sits at the line. It lands on one of two levels, about 0.496 and about 0.56 (a 9/8 ratio that looks like a clock step, not noise); over four invocations the L2 median was 0.496, 0.496, 0.512 and 0.552. The 1 G stretch is not met. A verdict needs a quiet machine.
- **The scan is compute-bound.** From DRAM the kernel consumes about 16 GB/s of codes where the core can read 57 GB/s, and it is as fast from DRAM as from L2.
- **The heap now costs more than the kernel in short scans.** In an nprobe-32-shaped scan (fresh k′ = 500 heap, 32,768 distinct codes) the rate drops from 0.50 to 0.20. That is B4's partial-sort work.
- **Half the instruction-count ceiling.** About 18 SIMD instructions per code should take 4.6 cycles at four per cycle; we see 8–9 at the assumed clock. Unexplained until measured on a quiet machine with a cycle counter.

**Recall equivalence** (`bench … ivfk`; dbpedia-100k, 256-d, nlist 100, slack 1.2, default encoder, residual tier 2, 1,000 queries, recall@50 vs the 256-d truth):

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

- **Largest difference: 0.02 points** (limit 0.5). On this data the table rounding is about 0.0005 RMS in score units (mean Δ = 0.0032, mean α′ = 0.067) and at most 0.0134 for any code and query of the run (max α′ · max Δ · 32), against an estimator RMSE of 0.04.
- The NEON candidates equalled the scalar-u8 candidates (ids and score bits) on every query at every nprobe.
- **Mean tier-1 scan time per query** in the same run (one thread, provisional): 2,020 / 3,667 / 7,032 µs with the f32 estimator and 128 / 156 / 227 µs with the kernel at nprobe 16 / 32 / 64, plus 2 µs for the tables. The kernel figures include the anchor dots, the heap and the final sort.
- Side result: with the 6-bit residual tier 2, nprobe 64 and k′ = 500 reach 0.963, above B4's 0.95 line (0.949 at nprobe 32). Before this run the 6-bit code had only been through the ceiling test.

**Changes outside the kernel**
- `Codes::tier1` is now the transposed blocks, padded per list; there is no row-major copy. The scalar reference and the Hamming presets un-transpose one code at a time.
- The kernel is the default scan for every f32-query encoder (rotated ones included); Hamming presets stay scalar. `Codes::tier1_scan` switches, and `bench … ivfq` pins the estimator so the B2 tables are unchanged.
- `QueryStats::lut_ns` times the table build; `scan_ns` no longer includes it. `engine::WorkRecord` carries it and the load generator's CSV has a new last column `lut_ns` (older CSVs lack it; the analysis script does not read it).
- Non-finite vectors and queries are now refused (see above); `quant::alpha_prime` returns NaN, not 0, for a residual containing NaN.
- `Cargo.toml` declares `rust-version = "1.87"`, the floor `kernel.rs` needs. Only 1.100 has actually been used to build.
- `TopK::push` overwrites the worst hit in place (one heap sift instead of two).

**Caveats**
- **AVX2 is untested**, as above: it has never executed. It will first run in P2 (Linux bare metal).
- Padded slots are masked by the list length rather than given id `u32::MAX` and score −∞ as PLAN words it; the effect is the same and `ids` stays unpadded.
- Synthetic codes in the microbenchmark are random bits in whole-block lists; real lists (with partial last blocks) were only timed end to end.

### B4: allocation-free query pipeline

`Searcher::search(q, &params, &mut scratch) -> &[Hit]` is now the query path: route → probe budget → tier-1 kernel scan → tier-2 rerank, with every buffer in a per-worker `Scratch` and **no allocator call per query**. Line-by-line explainers: [docs/engine/search.md](docs/engine/search.md) (pipeline, `Scratch`, the candidate collector and its exactness argument, rerank, prefetch) and [docs/engine/budget.md](docs/engine/budget.md) (fixed nprobe vs the ε-rule).

```sh
cargo run --release --bin bench -- data/dbpedia100k ivfs 100 256 1.2    # the pipeline: grid, budgets, prefetch
cargo run --release --bin kernelbench                                   # heap vs append buffer; rerank prefetch
cargo test --release --test zero_alloc                                  # the counting-allocator test
cargo run --release --bin load -- --engine coded --data data/dbpedia100k --dims 256 --nlist 100 \
    --nprobe 48 --kprime 500 --tier2-bits 6 --workers 3 --mode burst --width 8 --rho 0.5 --duration 10 --out results/load/coded_w8
```

**Recall, robustness and work counters below are deterministic. Every time is provisional**: one thread on a laptop that was also running the embedding job and desktop applications.

**What was built**

- **`Scratch`** (about 25 KB per worker at k′ = 500): centroid scores, the partial-selection buffer, anchor dots, the lookup tables (rebuilt in place), the candidate collector, rerank keys, the output hits and the stats record. Query-sized buffers are sized by the parameters' bounds (k′ and min(k, k′)), never by how many candidates a query happened to find, and grow only when a query asks for a larger k′ or k than any before; `Scratch::with_capacity` sizes them up front.
- **Zero-allocation test** (`tests/zero_alloc.rs`, 14 tests): a counting `#[global_allocator]` with per-thread counters asserts 0 allocations and 0 frees inside `search()` after one warm-up query, for the default encoder with the kernel, tier 2 at 4/5/6/8 bits direct and residual, exact rerank, no rerank, fixed and ε budgets, dedup, all ten encoder presets (and the scalar scan), extreme k′, lists of very different lengths (no capacity limit, one list probed, k′ no list can fill), lists shorter than k, and `CodedEngine` through the `Engine` trait. Every query is run from three different warm-up queries and in three orders, and every `Scratch` buffer's capacity is asserted unchanged after each one. With `with_capacity` the first query allocates nothing either. A control test shows the allocating wrapper being caught.
- **Partial selection of centroids**: `select_nth_unstable_by` on a preallocated index buffer (ties by list index), then a sort of only the selected prefix.
- **Candidate collector** (`src/collect.rs`): an append buffer of 2k′ with a cached threshold replaces the per-candidate heap pushes. When it fills, a quickselect keeps the best k′ and raises the threshold the kernel masks against. The result is exactly the top-k′ by (score desc, id asc), as `TopK` gives it (proof in search.md §5.3; property tests against `TopK` with ties, repeated ids, ±0 and NaN; all `nprobe = nlist` exactness tests pass through it).
- **Probe budget** (`src/budget.rs`): `Budget::Fixed(nprobe)` and `Budget::Epsilon { eps, p_min, p_cap }` (probe while s_j ≥ s₁ − ε, clamped), each with a hard cap that bounds codes scanned. The learned rule (T3) is a documented seam, not a variant.
- **Rerank**: tier-2 scores for all k′ candidates, one quickselect, sort the top 50. Dedup by id (keep the best estimate) behind `SearchParams::dedup`, for T2's replication. Tier-2 records are prefetched 8 candidates ahead (inline-asm `prfm` on aarch64, `_mm_prefetch` on x86_64).
- **Wiring**: `engine::CodedEngine` puts the pipeline under the load generator (`--engine coded`); `WorkRecord` and the CSV carry lists, codes, largest list, k′, tier-2 reads and ns for centroids, tables, scan and rerank.

**Candidate collector, before and after** (`kernelbench`, NEON, L2 case: a fresh collector per simulated nprobe-32 query of 32,768 codes, k′ = 500; G codes/s/core, median (best) of 31 runs):

| workload | G codes/s | µs per query | of which collector |
|---|---:|---:|---:|
| kernel only | 0.496 (0.496) | 66 | — |
| scan into the heap (B3) | 0.174 (0.202) | 188 | 122 |
| scan into the append buffer (B4) | **0.359 (0.359)** | **91** | **25** |

- 1.8–2.1× the scan rate; the collector's own cost is down four- to five-fold and is now 27% of a short scan instead of 65%.
- No change when one collector sees 4.1 M codes (0.60 vs 0.61): hardly anything is pushed there with either.
- Storing candidates as one `u64` key (order-preserving score bits, then `!id`) instead of (f32, u32) pairs is **not** measurably faster (0.396 vs 0.395 in the quietest run). It is kept because it turns the tie rule into one integer compare.
- End to end, mean tier-1 scan time per query at k′ = 500: 43 / 83 / 126 µs at nprobe 16 / 32 / 64 (B3, with the heap: 128 / 156 / 227).

**Recall and work on dbpedia-100k** (256-d, nlist 100, slack 1.2, default encoder, residual tier 2, 1,000 queries, recall vs the 256-d truth; robustness = share of queries with recall@50 ≥ 0.9; worst 1% = mean recall@50 of the 10 worst queries). The free check passes first: nprobe = nlist, k′ = N, exact rerank reproduces the truth exactly.

| tier 2 | nprobe | k′ | recall@10 | recall@50 | robust. 0.9@50 | worst 1% | codes scanned | QPS/core | p50 ms | p99 ms | scan µs | rerank µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6-bit | 16 | 500 | 0.9347 | 0.9094 | 0.701 | 0.568 | 16,292 | 6,473 | 0.153 | 0.182 | 43 | 108 |
| 6-bit | 32 | 500 | 0.9655 | 0.9488 | 0.909 | 0.728 | 32,105 | 4,680 | 0.215 | 0.241 | 83 | 126 |
| 6-bit | **32** | **750** | 0.9665 | **0.9578** | 0.942 | 0.760 | 32,105 | 3,485 | 0.286 | 0.328 | 91 | 191 |
| 6-bit | **48** | **500** | 0.9726 | **0.9594** | 0.955 | 0.802 | 47,777 | 4,555 | 0.219 | 0.252 | 102 | 114 |
| 6-bit | 64 | 500 | 0.9751 | 0.9629 | 0.972 | 0.840 | 63,682 | 4,127 | 0.244 | 0.273 | 126 | 112 |
| 6-bit | 64 | 1000 | 0.9762 | 0.9762 | 0.998 | 0.900 | 63,682 | 2,825 | 0.349 | 0.400 | 135 | 215 |
| 6-bit | 100 | 2000 | 0.9778 | 0.9816 | 1.000 | 0.934 | 99,000 | 1,528 | 0.663 | 0.738 | 216 | 434 |
| 4-bit | 32 | 500 | 0.9123 | 0.9092 | 0.712 | 0.716 | 32,105 | 4,670 | 0.207 | 0.385 | 85 | 124 |
| 4-bit | 64 | 1000 | 0.9192 | 0.9263 | 0.871 | 0.834 | 63,682 | 2,917 | 0.344 | 0.399 | 136 | 203 |
| 4-bit | 100 | 2000 | 0.9209 | 0.9299 | 0.900 | 0.842 | 99,000 | 1,605 | 0.628 | 0.721 | 215 | 403 |

The full 7 × 7 grid for both widths (98 rows) is in `results/runs.jsonl` under `"index":"ivfs"`. Routing adds about 3 µs and the tables 1 µs per query.

**Exit: recall@50 ≥ 0.95 vs the 256-d truth**

- **6-bit residual tier 2: met** at 19 of 49 grid points. Least work: **nprobe 32, k′ = 750 → 0.9578** (32,105 codes, 750 tier-2 reads). Fastest as measured: **nprobe 48, k′ = 500 → 0.9594** (0.22 ms mean, about 4,500 QPS/core, provisional). nprobe 32, k′ = 500 misses narrowly (0.9488). The recalls at B3's points are reproduced exactly (0.9629 at nprobe 64, k′ = 500).
- **4-bit residual tier 2: cannot.** Nothing in the grid reaches 0.95; the best is 0.9299 with every list probed and k′ = 2,000, which is the 4-bit ceiling B2 measured (0.930). The loss is in the rerank's own scores.
- **Zero-allocation test: passes.**

**Fixed nprobe vs the ε-rule at approximately matched mean codes scanned** (6-bit, k′ = 500; "capped" = p_min nprobe/2, p_cap 2·nprobe; "free" = p_min 1, p_cap nlist). **ε is fitted on the 500 even-numbered queries** (bisection, to the fixed budget's mean codes) **and every row is measured on the 500 odd-numbered queries.** Out of sample the ε rows scan 1.5–3.8% (capped) and 2.1–7.6% (free) more codes than the fixed row beside them, so the comparison leans slightly towards ε. Worst 1% is 5 queries here and noisy.

| budget | mean codes | codes p99/p50 | recall@50 | robust. 0.9 | worst 1% |
|---|---:|---:|---:|---:|---:|
| fixed nprobe 8 | 8,283 | 1.15 | 0.8289 | 0.404 | 0.316 |
| ε = 0.124, capped [4, 16] | 8,549 | 2.60 | 0.8452 | 0.402 | 0.436 |
| ε = 0.123, free [1, 100] | 8,872 | 5.56 | 0.8413 | 0.374 | 0.408 |
| fixed nprobe 16 | 16,379 | 1.17 | 0.9087 | 0.710 | 0.532 |
| ε = 0.174, capped [8, 32] | 17,003 | 2.24 | 0.9202 | 0.776 | 0.608 |
| ε = 0.174, free [1, 100] | 17,619 | 4.12 | 0.9171 | 0.770 | 0.560 |
| fixed nprobe 32 | 32,181 | 1.13 | 0.9494 | 0.932 | 0.724 |
| ε = 0.235, capped [16, 64] | 33,082 | 2.17 | 0.9541 | 0.956 | 0.812 |
| ε = 0.236, free [1, 100] | 33,470 | 2.95 | 0.9527 | 0.954 | 0.764 |
| fixed nprobe 48 | 47,873 | 1.08 | 0.9595 | 0.964 | 0.800 |
| ε = 0.280, capped [24, 96] | 49,007 | 2.14 | 0.9618 | 0.980 | 0.852 |
| ε = 0.284, free [1, 100] | 49,206 | 2.08 | 0.9616 | 0.982 | 0.852 |
| fixed nprobe 64 | 63,760 | 1.05 | 0.9625 | 0.984 | 0.844 |
| ε = 0.325, capped [32, 100] | 64,706 | 1.51 | 0.9635 | 0.984 | 0.856 |
| ε = 0.329, free [1, 100] | 65,068 | 1.47 | 0.9635 | 0.988 | 0.856 |

- **Mean recall**: the capped ε-rule is higher at every budget, by +1.6 / +1.2 / +0.5 / +0.2 / +0.1 points at the budgets of nprobe 8 / 16 / 32 / 48 / 64. Worst-1% recall rises by 12 / 8 / 9 / 5 / 1 points.
- **Robustness-0.9**: better at 16, 32 and 48 (0.710 → 0.776, 0.932 → 0.956, 0.964 → 0.980), unchanged at 64, and **worse at nprobe 8**: the capped rule lowers it (0.402 against 0.404; 0.412 against 0.426 when fitted and measured on all 1,000 queries) and the free rule lowers it further (0.374; 0.380 in-sample).
- **Work is no longer flat**: codes p99/p50 goes from 1.05–1.17 to 1.5–2.6 with the cap.
- **The cap**: at the budgets of nprobe 8, 16 and 32 the free rule's tail is much worse (5.6 / 4.1 / 3.0 against 2.6 / 2.2 / 2.2) with lower recall and more work. At 48 and 64 it is not worse: the two rules are the same within noise and the free rule's p99/p50 is marginally lower (2.08 against 2.14, 1.47 against 1.51), because 2·nprobe is nearly the whole index there.
- Whether the trade helps round latency under load is T3's question; this table cannot answer it. Full table with ε, lists and percentiles: budget.md §5.

**Prefetch helps.** Rerank of 500 6-bit records, with the record 8 candidates ahead prefetched: 127.6 → 110.5 µs on dbpedia-100k in the pipeline (19 MB of tier 2; median of 7 alternating passes), and 151.3 → 104.0 µs on 392 MB of synthetic records (`kernelbench`), where it hides the cache misses completely. Distances 4, 8 and 16 are indistinguishable.

**The rerank is now the largest stage at most passing configurations**: at nprobe ≤ 48, or k′ ≥ 1000. (At nprobe 64 with k′ = 500 and at nprobe 100 with k′ = 500 or 750, the scan is still larger.) It costs about 215 ns per 6-bit record (scalar bit-unpacking) against 2–3 ns per scanned code. Vectorising the tier-2 scorer is the next step for service time; it was not in B4.

**Deviations and caveats**

- PLAN §2.5 step 5 says "bounded top-k′ heap (`TopK`)". The scan now uses the append buffer; `TopK` remains for exact search, the exact-rows IVF path and as the test oracle.
- `Budget` has no `Learned` variant. The seam is `Budget::probes(&sorted_top_scores) -> count`; see budget.md §4.
- `IvfEngine` (exact rows, B1) is unchanged and still allocates, as does `FlatEngine`; the coded pipeline is a new `CodedEngine`.
- `Codes::scan` / `rerank` / `search` keep their B2 signatures as allocating wrappers over the same stages, for experiments and tests.
- Candidates are left unsorted when a rerank follows (the rerank re-scores all of them); only `Rerank::None` and `Searcher::candidates` sort.
- Dedup runs after the collector's cut to k′, so with replication fewer than k′ distinct vectors would reach the rerank. T2 has to widen the collector.
- Page faults are not in the stats record yet (Linux, P2).
- The load generator's CSV has three new last columns (`candidates`, `tier2_reads`, `rerank_ns`); `scripts/test_analyze_load.py` passes unchanged. `candidates` is the realised count handed to the rerank (the requested k′, or fewer when the probed lists hold fewer); the requested k′ is in the run's configuration. The same field is `QueryStats::candidates` and `WorkRecord::candidates`.
- `lut_ns` times the table build only. PLAN §2.5 words that stage "anchors and lookup table"; here the anchor dots (one per probed list) and the query rotation are part of `scan_ns`.
- The grid and prefetch rows in `results/runs.jsonl` were recorded before the review fix that sizes the rerank buffers by their bounds (one no-op `reserve` call per query); the budget rows after it. Recall and work are unaffected.
- The coded engine under load was only smoke-tested (5 s, 3 workers, burst width 8, ρ = 0.5: mean service 0.28 ms, round p95 1.8 ms, measured ÷ simulated FIFO 1.01). No load result is recorded for it yet.

### B4b: SIMD tier-2 scorer

After B4 the rerank was the largest stage of a query: a scalar loop pulled each `b`-bit code out of the record's bit stream, 215 to 330 ns per 6-bit record depending on the machine's state. `src/tier2.rs` now scores sixteen dimensions per step with NEON, with the same record bytes, the same formula and an f32 query. Explainer: [docs/engine/quant.md](docs/engine/quant.md) §7.1 (unpacking, the bit-identity argument, paths not taken, interview questions); pipeline notes in [docs/engine/search.md](docs/engine/search.md) §7, §8 and §10.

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

### B5 prep: persistent index

Stage 5a makes the index a directory on disk, so B5 can build MS MARCO once per configuration and sweep without rebuilding. Explainer: [docs/engine/index_format.md](docs/engine/index_format.md). Everything below was measured **on the first 2M MS MARCO passages, with the base embedding job and the ground-truth job running (load average 70 to 90)**: times are provisional and pessimistic; sizes and memory are not affected.

```sh
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json \
    --nlist 2200 --slack 1.2 --tier2-bits 6 --tier2-kind residual --encoder residual --seed 0 \
    --out data/index/msmarco_n2200_s1.2_b6          # add --estimate to print the memory estimate and exit
cargo run --release --bin bench -- index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --truth <256-d truth>.ivecs --nprobe 8,16,32,64 --kprime 200,500,1000
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/workloads/drg/queries.256.f16 --queries-meta data/workloads/drg/queries.meta.json \
    --tasks-file data/workloads/drg/tasks.jsonl --think-scale 0.001 --nprobe 32 --kprime 500 --rho 0.5
```

**Format.** A JSON manifest (shape, slack, seed, encoder, tier-2 kind and bits, build statistics, partition fingerprint, git revision, source file with size and mtime) plus one file per array: `offsets.u64`, `ids.u32`, `tier1.u8` (the kernel's 32-code transposed blocks), `alpha.f16`, `centroids.f32`, `anchors.f32`, `tier2.u8` (by id), `list_of.u32`. Each file is a 64-byte header (magic, version, type, count, XXH64 of the values, name) followed by little-endian values, so mapped data starts 64-byte aligned. The manifest is written last and renamed into place: a build that dies leaves nothing loadable.

**Loading.** The three `nlist`-sized arrays are decoded into owned memory; the five per-vector arrays are memory-mapped and viewed in place through `Buf<T>`, whose constructor checks bounds, the alignment of the actual address and byte order before the one pointer cast. Full verification (default) also checksums every array and checks that the arrays form one partition; shape-only loading skips that and costs milliseconds. Either way a damaged file can only produce a wrong answer or a panic, since every access after the cast is bounds-checked. A loaded index runs through the same `Searcher`/`Scratch` with zero allocations per query (`tests/zero_alloc.rs`).

**Smoke test** (2,000,000 × 256, 1,000 lists, slack 1.2, 6-bit residual tier 2):

| | |
|---|---|
| build | 96.5 s (train 27.3, score 64.0, assign 0.67, encode 2.5) |
| index on disk | 457 MiB (239.7 bytes per vector; tier 2 is 392 MB of it) |
| save (with `fsync`) / load verified / load shape-only | 0.72 s / 0.4 to 1.3 s / 2.1 ms |
| peak RSS / peak anonymous footprint | 1.47 GiB / 0.52 GiB (estimate 0.45 GiB) |
| recall@50 on the subset, 500 dev queries, exact subset truth | 0.875 at nprobe 32, k′ 500; 0.929 at nprobe 64, k′ 1000; 0.983 with every list probed and k′ 5000 |

The recall row is a pipeline check on a subset, not an MS MARCO result.

**Memory for the full collection** (8,841,823 vectors, estimated per phase by `build-index --estimate`): 0.67 GB during assignment, 0.70 GB while encoding tier 1, and **2.11 GB for the finished index at 6 bits** (2.67 GB at 8 bits), which is the peak of anonymous memory. Resident pages of the mapped 4.53 GB source can add up to that much RSS, so worst-case RSS is 6.6 GB (7.2 GB at 8 bits); those pages are reclaimable page cache. The measured footprint on the subset was 16% over the estimate, so expect 2.1 to 2.5 GB.

**Capacity-assignment fallback** (flagged in the B1 review as serial): measured at slack 1.05, 1.4 to 1.5% of vectors fall beyond their top-8 lists and the serial scan takes 3.6 s of a 79 s build at 1,000 lists and 6.8 s of 240 s at 2,200 lists. It is bounded at (fraction beyond top-8) × (threads) of the parallel scoring pass at any N and nlist, so it was left as it is.

**Also added.** `load --queries FILE.f16 [--queries-meta META | --qdim D]`, `load --index DIR [--no-verify]`, per-round `think_ms` from `tasks.jsonl` with `--think-scale` and `--ignore-think-ms`; `bench index` (recall@10/@50 against `--truth` and `--truth-alt`, Robustness-0.9@50, worst 1%, timing, and `--out-ids` for the top-50 per query as TSV or ivecs); `gt` in f16 mode (exact truth over a mapped f16 file); `centroids.fvecs` in every index directory and `build-index --dump-centroids`.

**Tests**: 214 (`cargo test --release`), 31 new: 17 in `index.rs` (XXH64 against the reference implementation; round trip of arrays, fingerprint and hits bit for bit; truncated files; flipped bytes; damaged headers; swapped files; fourteen manifest edits; intact files that describe no valid partition; no out-of-bounds read after an unverified load), 4 in `buf.rs`, 4 in `loadgen.rs` for `think_ms`, one each in `mem.rs`, `ivf.rs` and `flat.rs`, 2 in `tests/zero_alloc.rs` for loaded indexes, and `tests/cli.rs`, which drives `build-index` → `gt` → `bench index` → `load --index` end to end. No warnings.

**Deviations and caveats**

- **The binary is `build-index`, not `build`**: Cargo reserves the name `build`. The source is `src/bin/build.rs` as specified.
- **`Ivf::ids`, `Ivf::list_of`, `Codes::tier1`, `Codes::scale` and `Codes::tier2` are `Buf<T>` now, not `Vec<T>`.** They dereference to slices, so the query path is unchanged; code that needs a `Vec` calls `.to_vec()`.
- **`Task` gained `think_ns`** (and `Task::new`); a tasks file without `think_ms` yields exactly the plans it did before.
- **No cold-cache numbers**: dropping the page cache needs root on macOS. Every "load" time above is with a warm cache.
- **All times are from a busy machine** and should be re-taken before they are quoted.

### B5: MS MARCO 8.8M

The full collection: 8,841,823 passages, `arctic-embed-m-v1.5`, 256-d prefix (f16), residual sign codes, residual tier 2. Eight saved indexes, the tier-2 ceiling test, nprobe × k′ sweeps on the 6,980 dev-small queries, relevance (nDCG@10 / MRR@10) against exact search, fixed vs ε-rule budgets, thread scaling and a per-stage roofline.

```sh
B="cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json"
$B --nlist 2200 --slack 1.2 --tier2-bits 6 --out data/index/msmarco_n2200_s1.2_b6        # likewise nlist 880 / 8800, slack 1.05 / 1.5 / inf
$B --reuse-partition data/index/msmarco_n2200_s1.2_b6 --tier2-bits 8 --out data/index/msmarco_n2200_s1.2_b8   # same lists, 8-bit tier 2
uv run scripts/gt.py --dim 256 --sets dev --k 500                  # exact 256-d top-500 for the ceiling test
cargo run --release --bin bench -- ceiling --index data/index/msmarco_n2200_s1.2_b6 --rows data/msmarco/emb/base256.f16 \
    --queries data/msmarco/emb/queries/dev.256.f16 --cands data/msmarco/gt/dev.d256.top500.ivecs --cand-scores data/msmarco/gt/dev.d256.top500.fvecs
sh scripts/b5_sweep.sh                           # nprobe x k' on every index, top-50 of every configuration as .ivecs
uv run scripts/routing_recall.py data/index/msmarco_n2200_s1.2_b6    # share of the true top-50 inside the probed lists
uv run scripts/b5_report.py                      # results/b5/{builds,sweep,cheapest}.json + the tables below
uv run scripts/b5_eval.py msmarco_n2200_s1.2_b6:256:2000 ...        # nDCG@10 / MRR@10, paired deltas (results/b5/headline.json)
cargo run --release --bin bench -- budget --index data/index/msmarco_n2200_s1.2_b6 --fit-queries data/msmarco/emb/queries/label.256.f16 \
    --queries data/msmarco/emb/queries/dev.256.f16 --truth data/msmarco/gt/dev.d256.top100.ivecs --nprobe 16,32,64,128,256 --kprime 2000
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 --queries data/msmarco/emb/queries/dev.256.f16 \
    --nprobe 256 --kprime 2000 --workers 4 --saturate --sat-secs 10
```

**How to read this section.** Recall, nDCG/MRR, Robustness and codes scanned are deterministic and are the result. **Every time, QPS and latency below is provisional**: a 16 GB Apple M5 laptop shared with another job (a local LLM on the GPU plus its Python driver; load average 3 to 30 during the runs), no core pinning, and a clock that moves in steps (the same configuration measured 300 to 700 QPS/core over eight passes). No p99.9 is claimed anywhere. Small summaries are in `results/b5/`; raw logs and run files under `results/raw/b5/` (not committed).

**The three results that matter**

1. **Relevance is nearly preserved, at a price.** The default configuration (below) scores **nDCG@10 0.4063 and MRR@10 0.3426 on dev-small: −0.0138 nDCG [95% CI −0.0170, −0.0106] and −0.0119 MRR [−0.0154, −0.0085] against exact 768-d float search** (0.4202 / 0.3545). Of the nDCG loss, 0.0077 is the truncation to 256-d and 0.0061 [0.0041, 0.0082] is the index (routing, 1-bit scan, 6-bit rerank).
2. **Routing is the bottleneck, and PLAN's work estimate was wrong by about 8×.** PLAN §1 budgeted a scan of 1 to 2% of the corpus. On these queries recall@50 ≥ 0.95 against the 256-d truth needs **nprobe 256 of 2,200: 1.04 M codes, 11.7% of the corpus**, with any slack and any tier-2 width that passes the ceiling test (8.8% at best, with 8-bit tier 2 or 8,800 lists). The cause is which lists get probed, not the codes: with *exact* scoring inside the probed lists, 64 lists (2.9% of the corpus) hold 0.90 of the true top-50 and 128 lists 0.94. The need is very uneven: the median query has 95% of its top-50 inside 37 lists, the 90th-percentile query needs 441.
3. **So the binding throughput target is missed at the quality target.** About 400 QPS/core (300 to 700 over the session) at recall@50 0.955, against the 1,500 target. 1,500 to 1,800 QPS/core is where nprobe 64 sits, at recall@50 0.89 and −0.030 nDCG@10. This is what T2 (boundary replication) and T3 (probe budgets) exist to attack; the ε-rule row below already recovers a quarter of the scan at equal recall.

#### Builds

Residual encoder, seed 0, 64 training rows per list (max 1M), 10 k-means iterations, 10 threads. One build at a time; `--estimate` first (1.96 to 1.99 GiB anonymous at 6 bits, 2.50 at 8). "Wall" is the whole command: open, finite check, build, save with `fsync`, verifying reload.

| nlist | slack | tier 2 | L_max | median / max list | not in top-1 | beyond top-8 | train | score | assign | pack + encode | **wall** | peak footprint (estimate) | peak RSS | on disk | load avg at start |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 1.2 | 6-bit | 12,058 | 11,949 / 12,058 | 6.86% | 0.20% | 10 s | 128 s | 2.1 s | 8 s | **155 s** | 2.37 GiB (1.96) | 5.74 GiB | 1.96 GiB | 11.8 |
| **2,200** | **1.2** | **6-bit** | 4,823 | 4,768 / 4,823 | 7.06% | 0.21% | 9 s | 189 s | 5.2 s | 56 s | **270 s** | 2.06 GiB (1.97) | 4.67 GiB | 1.97 GiB, 239 B/vector | 2.6 |
| 8,800 | 1.2 | 6-bit | 1,206 | 1,206 / 1,206 | 7.66% | 0.31% | 995 s | 1,464 s | 5.9 s | 5 s | **2,474 s** | 2.61 GiB (1.99) | 6.16 GiB | 1.99 GiB | 16.0 |
| 2,200 | 1.05 | 6-bit | 4,220 | 4,220 / 4,220 | 10.81% | 1.34% | 52 s | 366 s | 12.1 s (11.0 fallback) | 18 s | 455 s | 2.32 GiB (1.97) | 5.33 GiB | 1.97 GiB | 15.9 |
| 2,200 | 1.5 | 6-bit | 6,029 | 4,297 / 6,029 | 3.32% | 0.02% | 62 s | 366 s | 1.5 s | 11 s | 448 s | 2.57 GiB (1.97) | 5.91 GiB | 1.97 GiB | 15.7 |
| 2,200 | ∞ | 6-bit | none | 3,961 / 15,072 | 0% | 0% | 59 s | 365 s | 1.1 s | 11 s | 442 s | 2.07 GiB (1.97) | 5.93 GiB | 1.97 GiB | 17.0 |
| 2,200 | 1.2 | 8-bit, `--reuse-partition` | same partition | | | | – | – | – | 3.6 s encode | **8.6 s** | 2.78 GiB (2.50) | 6.71 GiB | 2.49 GiB, 303 B/vector | 16.5 |
| 2,200 | 1.2 | 5-bit, `--reuse-partition` | same partition | | | | – | – | – | 4.4 s encode | **8.3 s** | 1.99 GiB (1.70) | 6.65 GiB | 1.70 GiB, 207 B/vector | 14.5 |

- **PLAN target (< 15 min at the chosen nlist, I/O included): met at 2,200 lists, 4.5 min** on the one build that had the machine mostly to itself, 7.5 min with the other job busy. **8,800 lists miss it: 41 min** under load. That is not only the load: its training alone is 563,200 sample rows × 8,800 centroids × 10 iterations, 0.64 of the scoring pass, so a quiet machine would still need roughly 20 min. The 189 s vs 366 s of the same scoring pass at 2,200 lists is the size of the machine noise.
- **Hot memory: 38.1 B/vector** (tier 1 283.8 MB + ids 35.4 MB + α′ 17.7 MB = 336.9 MB), inside the ≤ 40 B target. Warm: tier 2 1.73 GB (196 B) and `list_of` 35 MB. Routing: 4.5 MB.
- **Footprint** is 0.1 to 0.6 GiB over the estimate (the allocator holding freed build scratch while tier 2 is allocated, as on the 2M smoke test). Peak RSS adds resident pages of the mapped 4.2 GiB source, which are reclaimable.
- **Two tier-2 widths without redoing k-means: `build-index --reuse-partition DIR`** (new). It loads and verifies DIR, keeps its lists, centroids and anchors, and encodes again from `--rows` with the widths given. The result has the same partition fingerprint and byte-identical `ids`, `tier1`, `alpha`, `centroids`, `anchors` and `list_of` (tested), so 5, 6 and 8 bits below differ in tier 2 and nothing else. Its manifest keeps the original build's statistics and records where the partition came from.
- With slack 1.2 the *median* list sits at the cap (4,768 of 4,823): most lists are full and a few are nearly empty (smallest: 2 vectors). The balance constraint is active for the bulk of the lists, not a tail correction.

#### Tier-2 ceiling test and the width decision

PLAN §2.2: take the exact 256-d top-500 of every dev query, rerank it with tier 2 alone, require recall@50 ≥ 0.97; pick the smallest width that passes. `bench ceiling` runs it on a saved partition (the residual variant needs the anchors) with the engine's own encoder and scorer. 6,980 queries; mean exact-score gap between ranks 50 and 51 is 0.00074 (dbpedia: 0.0007).

| tier 2 | bits | bytes | recall@50, strict | tolerant (τ = 1e-4) | Robustness-0.9 | worst 1% | score RMSE | verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| direct | 4 | 132 | 0.8988 | 0.9003 | 0.614 | 0.717 | 0.00743 | fail |
| direct | 5 | 164 | 0.9487 | 0.9503 | 0.955 | 0.841 | 0.00359 | fail |
| direct | 6 | 196 | 0.9737 | 0.9753 | 0.999 | 0.908 | 0.00177 | pass |
| direct | 8 | 260 | 0.9926 | 0.9942 | 1.000 | 0.958 | 0.00044 | pass |
| residual | 4 | 132 | 0.9378 | 0.9393 | 0.903 | 0.822 | 0.00450 | fail |
| residual | 5 | 164 | 0.9686 | 0.9702 | 0.997 | 0.893 | 0.00217 | **on the line** |
| **residual** | **6** | **196** | **0.9836** | **0.9853** | 1.000 | 0.936 | 0.00107 | **pass** |
| residual | 8 | 260 | 0.9955 | 0.9969 | 1.000 | 0.971 | 0.00026 | pass |

Reranking only the top-100 or top-200 gives the same numbers to four digits: the loss is at the rank-50 boundary, not deep in the pool.

- **Decision: 6-bit residual, 196 B.** It is the smallest width that passes under both scorings, with a margin of 1.4 points.
- **5-bit residual is a coin toss on the line**: 0.9686 strict (fails by 0.0014), 0.9702 with the tie tolerance PLAN §1 prescribes (passes by 0.0002). It was not chosen: the verdict flips with the scoring convention, the residual variant depends on the partition (the anchors), and end to end it costs more than it saves. On the same partition it needs nprobe 384 to reach recall@50 0.95 where 6 bits need 256 (table below), i.e. 50% more scan to save 32 B/vector of warm memory.
- **Both 6 and 8 bits pass.** 8 bits buys 1.2 points of ceiling and, end to end, the 0.95 line with 25% less scan (nprobe 192 instead of 256) or +0.7 to +1.0 points of recall@50 at equal work, for 64 B/vector (0.57 GB here) of memory that only the rerank reads. The rule optimises bytes, so the default is 6; 8-bit is the better choice whenever that memory is free, as B4b suspected. In nDCG@10 the two are indistinguishable at nprobe 256 (0.4063 vs 0.4064).
- The residual variant is worth 0.3 to 3.9 points over direct at equal bytes (3.9 at 4 bits, 2.0 at 5, 1.0 at 6, 0.3 at 8), more than on dbpedia.
- The 4-bit default of PLAN §2.2 fails here as it did on dbpedia. `build-index` now defaults to `--tier2-bits 6`.

| same partition, recall@10 / @50 (strict) | 5-bit | 6-bit | 8-bit |
|---|---:|---:|---:|
| nprobe 128, k′ 1000 | 0.9173 / 0.9139 | 0.9359 / 0.9240 | 0.9499 / 0.9309 |
| nprobe 192, k′ 2000 | 0.9300 / 0.9338 | 0.9495 / 0.9452 | 0.9641 / **0.9533** |
| nprobe 256, k′ 2000 | 0.9374 / 0.9427 | 0.9573 / **0.9547** | 0.9724 / 0.9633 |
| nprobe 384, k′ 2000 | 0.9438 / **0.9519** | 0.9642 / 0.9647 | 0.9796 / 0.9739 |
| nprobe 512, k′ 2000 | 0.9482 / 0.9567 | 0.9689 / 0.9700 | 0.9845 / 0.9796 |

#### The main index: nlist 2,200, slack 1.2, 6-bit

6,980 dev queries, top-50 per query, one thread, closed loop. "Routing" is the share of the true 256-d top-50 inside the probed lists (`scripts/routing_recall.py`): the ceiling for every k′ and tier 2 at that nprobe. Recall@50 is strict / tolerant (τ = 1e-4; `bench index --truth-scores`, equal to `scripts/eval_run.py recall` to the last digit). Robustness-0.9 and worst 1% use the tolerant score (the strict ones are lower by at most 0.006 and 0.002). "vs 768-d" is tolerant recall@50 against the exact 768-d truth; **the exact 256-d ceiling for that column is 0.8785** (Robustness-0.9 ceiling 0.523). Times are from one uninterrupted pass over the grid and provisional.

| nprobe | k′ | codes scanned, mean (% of corpus) | codes p99 / p50 | routing | recall@10 | **recall@50** | Robustness-0.9 | worst 1% | vs 768-d (ceiling 0.8785) | QPS/core | p50 / p99 ms | centroids / scan / rerank µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1000 | 32,702 (0.37) | 1.15 | 0.7021 | 0.7389 | 0.6969 / 0.6989 | 0.381 | 0.007 | 0.6540 | 5,156 | 0.20 / 0.22 | 55 / 99 / 39 |
| 16 | 1000 | 65,215 (0.74) | 1.16 | 0.7825 | 0.8125 | 0.7749 / 0.7771 | 0.486 | 0.038 | 0.7207 | 3,732 | 0.27 / 0.30 | 56 / 171 / 39 |
| 32 | 1000 | 129,894 (1.47) | 1.15 | 0.8481 | 0.8668 | 0.8376 / 0.8397 | 0.591 | 0.097 | 0.7722 | 2,356 | 0.42 / 0.51 | 60 / 322 / 42 |
| 64 | 1000 | 259,542 (2.94) | 1.13 | 0.9007 | 0.9076 | 0.8872 / 0.8893 | 0.704 | 0.181 | 0.8109 | 1,737 | 0.58 / 0.67 | 50 / 489 / 35 |
| 128 | 1000 | 518,859 (5.87) | 1.11 | 0.9408 | 0.9376 | 0.9240 / 0.9261 | 0.806 | 0.313 | 0.8385 | 890 | 1.12 / 1.41 | 57 / 1,024 / 41 |
| 192 | 2000 | 778,288 (8.80) | 1.09 | | 0.9512 | 0.9452 / 0.9472 | 0.872 | 0.436 | 0.8522 | 551 | 1.77 / 3.03 | 63 / 1,665 / 86 |
| 256 | 1000 | 1,037,927 (11.74) | 1.08 | 0.9696 | 0.9585 | 0.9499 / 0.9519 | 0.884 | 0.507 | 0.8571 | 471 | 2.00 / 3.40 | 59 / 2,008 / 54 |
| **256** | **2000** | 1,037,927 (11.74) | 1.08 | 0.9696 | 0.9589 | **0.9547 / 0.9567** | 0.903 | 0.521 | 0.8590 | 392 (300–700 over eight passes) | 2.55 / 3.44 | 69 / 2,376 / 106 |
| 384 | 2000 | 1,558,642 (17.63) | 1.07 | | 0.9658 | 0.9647 / 0.9666 | 0.935 | 0.619 | 0.8659 | 279 | 3.51 / 5.00 | 70 / 3,410 / 108 |
| 512 | 2000 | 2,079,674 (23.52) | 1.06 | 0.9870 | 0.9704 | 0.9700 / 0.9718 | 0.954 | 0.696 | 0.8695 | 230 | 4.29 / 5.99 | 67 / 4,182 / 99 |

(recall@10 is the tolerant value.) The full grid (9 nprobe × 4 k′ for this partition at each width, 7 to 9 × 3 for the others, plus refinements near the 0.95 line) is in `results/b5/sweep.json`.

- **Recall follows routing.** The pipeline loses 1.0 to 2.0 points to the routing ceiling at k′ = 1000 to 2000 (0.9696 → 0.9547 at nprobe 256). Everything else is lists not probed.
- **k′ has to grow with the scan.** At nprobe 256, k′ = 200 / 500 / 1000 / 2000 gives 0.8939 / 0.9380 / 0.9499 / 0.9547: the 1-bit scan has to keep the true top-50 among a million candidates, and k′ = 500 (the dbpedia setting) no longer does. The rerank of 2,000 records is 4% of the query.
- **The tail of quality is poor even where the mean passes.** At the default, 9.7% of queries are below recall 0.9 and the worst 1% (70 queries) average 0.52. These are the queries whose neighbours are spread over hundreds of lists.
- **Work is flat by construction**: codes p99 / p50 is 1.06 to 1.16 with fixed nprobe on capped lists.
- **System quality**: 0.859 of the exact 768-d top-50 at the default, against the 0.8785 that exact 256-d search reaches. The index costs 2 points of 768-d recall on top of the truncation's 12.
- **Stage split at the default**: the scan is 93% of the query, centroids 3%, rerank 4%. Scan rate 0.44 to 0.55 G codes/s over five passes (0.34 after the clock stepped down), around B3's 0.48 to 0.50.

#### List size (slack 1.2, 6-bit, k′ = 1000)

| nlist | codes per list | nprobe | codes scanned (% of corpus) | routing | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | QPS/core | p50 ms | centroids / scan / rerank µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 10,047 | 16 | 162,841 (1.84) | 0.8203 | 0.8097 / 0.8117 | 0.537 | 0.056 | 1,957 | 0.51 | 27 / 433 / 49 |
| 880 | | 64 | 650,345 (7.36) | 0.9352 | 0.9172 / 0.9193 | 0.785 | 0.303 | 630 | 1.59 | 29 / 1,498 / 59 |
| 880 | | 128 | 1,298,792 (14.69) | 0.9682 | 0.9465 / 0.9485 | 0.872 | 0.495 | 421 | 2.32 | 24 / 2,304 / 44 |
| 880 | | 160 | 1,623,759 (18.36) | | 0.9526 / 0.9546 | 0.895 | 0.545 | 358 | 2.81 | 23 / 2,730 / 41 |
| 2,200 | 4,019 | 32 | 129,894 (1.47) | 0.8481 | 0.8376 / 0.8397 | 0.591 | 0.097 | 2,356 | 0.42 | 60 / 322 / 42 |
| 2,200 | | 128 | 518,859 (5.87) | 0.9408 | 0.9240 / 0.9261 | 0.806 | 0.313 | 890 | 1.12 | 57 / 1,024 / 41 |
| 2,200 | | 256 | 1,037,927 (11.74) | 0.9696 | 0.9499 / 0.9519 | 0.884 | 0.507 | 471 | 2.00 | 59 / 2,008 / 54 |
| 8,800 | 1,005 | 128 | 129,350 (1.46) | 0.8988 | 0.8873 / 0.8894 | 0.705 | 0.203 | 1,926 | 0.52 | 186 / 294 / 37 |
| 8,800 | | 512 | 517,312 (5.85) | 0.9605 | 0.9440 / 0.9460 | 0.865 | 0.453 | 748 | 1.33 | 200 / 1,083 / 52 |
| 8,800 | | 768 | 776,229 (8.78) | | 0.9543 / 0.9562 | 0.897 | 0.536 | 551 | 1.82 | 205 / 1,559 / 49 |
| 8,800 | | 1024 | 1,035,433 (11.71) | 0.9790 | 0.9604 / 0.9623 | 0.915 | 0.597 | 430 | 2.32 | 209 / 2,064 / 53 |

- **Smaller lists route better per code scanned**: scanning 1.5% of the corpus gives recall@50 0.838 with 2,200 lists and 0.887 with 8,800 (880 lists: 0.810 at 1.8%); scanning 5.9% gives 0.924 and 0.944 (880 lists: 0.917 at 7.4%). The 0.95 line costs 14.7% / 11.7% / 8.8% of the corpus at k′ ≤ 2000.
- **The centroid stage pays for it**: 24 to 29 µs, 50 to 60 µs, 186 to 209 µs. (PLAN estimated 32 µs and 130 µs for 2,200 and 8,800. The measured stage includes selecting and sorting the probed lists, and at large nprobe the scan evicts the centroids from the cache between queries.) At the 0.95 line the totals are 2.4 / 2.0 to 2.5 / 1.8 ms: 8,800 lists are about 10 to 30% faster per query there, no faster below recall 0.85 (where their centroid stage is half the query), and took 9× the wall time to build (4 to 5× expected on an equally idle machine).
- At 8,800 lists the per-query need is even more skewed: median 61 lists for 95% of the top-50, 90th percentile 1,264.

#### Slack (nlist 2,200, 6-bit, k′ = 1000)

| slack | not in top-1 list | max ÷ mean list | recall@50 at nprobe 32 | 64 | 128 | 256 | 512 | codes at nprobe 256, mean / p99 | routing at 256 | smallest nprobe covering 95% of a query's top-50: p50 / p90 / p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.05 | 10.81% | 1.05 | 0.8315 | 0.8826 | 0.9218 | 0.9483 | 0.9636 | 1,030,544 / 1,073,124 | 0.9679 | 44 / 445 / 1,258 |
| **1.2** | 7.06% | 1.20 | 0.8376 | 0.8872 | 0.9240 | 0.9499 | 0.9647 | 1,037,927 / 1,127,661 | 0.9696 | 37 / 441 / 1,269 |
| 1.5 | 3.32% | 1.50 | 0.8381 | 0.8877 | 0.9240 | 0.9495 | 0.9648 | 1,055,835 / 1,175,488 | 0.9693 | 36 / 433 / 1,218 |
| ∞ | 0% | 3.75 | 0.8431 | 0.8913 | 0.9273 | 0.9508 | 0.9651 | 1,109,269 / 1,296,119 | 0.9706 | 33 / 415 / 1,256 |

(strict recall@50.)

- **Balancing costs almost nothing in recall and is not the reason routing is hard.** Unconstrained k-means is 0.0 to 0.6 points better at equal nprobe, and scans 7% more codes on average and 15% more at p99 to get there (the best lists of a query are the big ones). Per code scanned the four are the same index.
- Slack 1.05 is slightly worse everywhere (10.8% of vectors are not in their best list) and the tightest in work (codes p99 / mean 1.04). Slack 1.2 keeps p99 / mean at 1.09; unconstrained, 1.17.
- **Slack 1.2 stays the default**: bounded work at no measurable recall cost.

#### Cheapest configuration reaching recall@50 ≥ 0.95 (vs 256-d truth, strict)

Least codes scanned, then least k′, over each index's grid (refined near the line: nprobe 192 for 2,200 lists, 160 and 192 for 880, 768 for 8,800; k′ up to 2000).

| index | nprobe | k′ | codes scanned (% of corpus) | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | vs 768-d (tolerant) | QPS/core | p50 / p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nlist 880, slack 1.2, 6-bit | 128 | 2000 | 1,298,792 (14.69) | 0.9521 / 0.9540 | 0.896 | 0.509 | 0.8580 | 410 | 2.37 / 3.73 |
| **nlist 2,200, slack 1.2, 6-bit** | **256** | **2000** | 1,037,927 (11.74) | 0.9547 / 0.9567 | 0.903 | 0.521 | 0.8590 | 392 (300–700) | 2.55 / 3.44 |
| nlist 2,200, slack 1.2, 8-bit | 192 | 2000 | 778,288 (8.80) | 0.9533 / 0.9553 | 0.873 | 0.436 | 0.8531 | 399 | 2.51 / 3.09 |
| nlist 2,200, slack 1.2, 5-bit | 384 | 2000 | 1,558,642 (17.63) | 0.9519 / 0.9537 | 0.925 | 0.618 | 0.8631 | 258 | 3.85 / 4.57 |
| nlist 8,800, slack 1.2, 6-bit | 768 | 1000 | 776,229 (8.78) | 0.9543 / 0.9562 | 0.897 | 0.536 | 0.8589 | 551 | 1.82 / 2.05 |
| nlist 2,200, slack 1.05, 6-bit | 256 | 2000 | 1,030,544 (11.66) | 0.9531 / 0.9550 | 0.897 | 0.515 | 0.8577 | 496 | 2.01 / 2.42 |
| nlist 2,200, slack 1.5, 6-bit | 256 | 2000 | 1,055,835 (11.94) | 0.9545 / 0.9564 | 0.900 | 0.499 | 0.8587 | 482 | 2.05 / 2.77 |
| nlist 2,200, slack ∞, 6-bit | 256 | 1000 | 1,109,269 (12.55) | 0.9508 / 0.9527 | 0.886 | 0.494 | 0.8577 | 492 | 2.03 / 2.43 |

- Under the tolerant score k′ = 1000 is enough at nprobe 256 for every 2,200-list 6-bit index (0.9503 to 0.9527) and nprobe 192, k′ = 1000 for 8 bits (0.9501).
- The QPS column compares rows measured at different moments; differences under 30% between rows mean nothing. The work columns do.

**Default configuration (decided): nlist 2,200, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000.** nlist 2,200 is the only list size that meets the build target and its centroid stage stays at 3% of the query; slack 1.2 bounds work for free; 6 bits by the ceiling rule; nprobe 256 is the smallest probe count on the grid that reaches 0.95, and k′ = 2,000 the smallest that reaches it under both recall conventions.

#### Headline: nDCG@10 and MRR@10 against exact search

`scripts/b5_eval.py` over the engine's top-50 (`--out-ids`, read as `.ivecs`), with `scripts/eval_run.py`'s paired statistics: per-query delta engine − exact, 10,000-resample bootstrap CI, 100,000-sample sign-flip randomisation test (p = 1e-5 is its floor). dev-small has 6,980 queries with binary judgements.

| dev-small (6,980 queries) | nDCG@10 | Δ vs exact 768-d [95% CI] | Δ vs exact 256-d [95% CI] | MRR@10 | Δ vs exact 768-d [95% CI] | Δ vs exact 256-d [95% CI] |
|---|---:|---|---|---:|---|---|
| exact 768-d float | 0.4202 | | | 0.3545 | | |
| exact 256-d (ceiling) | 0.4125 | −0.0077 [−0.0103, −0.0051] | | 0.3468 | −0.0077 [−0.0108, −0.0047] | |
| nprobe 32, k′ 1000 | 0.3757 | −0.0445 [−0.0495, −0.0396] | −0.0368 [−0.0412, −0.0325] | 0.3186 | −0.0359 [−0.0409, −0.0310] | −0.0282 [−0.0323, −0.0241] |
| nprobe 64, k′ 1000 | 0.3897 | −0.0304 [−0.0347, −0.0263] | −0.0228 [−0.0263, −0.0193] | 0.3297 | −0.0248 [−0.0292, −0.0206] | −0.0171 [−0.0205, −0.0138] |
| nprobe 128, k′ 1000 | 0.4008 | −0.0193 [−0.0230, −0.0158] | −0.0117 [−0.0143, −0.0091] | 0.3384 | −0.0161 [−0.0200, −0.0124] | −0.0084 [−0.0110, −0.0059] |
| **default: nprobe 256, k′ 2000** | **0.4063** | **−0.0138 [−0.0170, −0.0106]** | **−0.0061 [−0.0082, −0.0041]** | **0.3426** | **−0.0119 [−0.0154, −0.0085]** | **−0.0042 [−0.0062, −0.0022]** |
| ε-rule, capped [128, 512], matched to nprobe 256 (+4% codes) | 0.4090 | −0.0111 [−0.0141, −0.0081] | −0.0035 [−0.0052, −0.0018] | 0.3445 | −0.0101 [−0.0134, −0.0068] | −0.0024 [−0.0041, −0.0007] |
| nprobe 512, k′ 2000 | 0.4101 | −0.0101 [−0.0130, −0.0071] | −0.0024 [−0.0040, −0.0008] | 0.3453 | −0.0093 [−0.0125, −0.0060] | −0.0016 [−0.0032, +0.0000] |
| 8-bit tier 2, nprobe 192, k′ 2000 | 0.4045 | −0.0156 [−0.0190, −0.0123] | −0.0080 [−0.0101, −0.0059] | 0.3412 | −0.0133 [−0.0169, −0.0098] | −0.0056 [−0.0076, −0.0037] |
| 8-bit tier 2, nprobe 256, k′ 2000 | 0.4064 | −0.0138 [−0.0170, −0.0107] | −0.0061 [−0.0080, −0.0043] | 0.3427 | −0.0119 [−0.0153, −0.0084] | −0.0042 [−0.0059, −0.0025] |
| 5-bit tier 2, nprobe 256, k′ 2000 | 0.4062 | −0.0140 [−0.0173, −0.0107] | −0.0063 [−0.0087, −0.0039] | 0.3431 | −0.0115 [−0.0151, −0.0079] | −0.0038 [−0.0062, −0.0013] |
| nlist 8,800, nprobe 768, k′ 1000 | 0.4047 | −0.0154 [−0.0188, −0.0122] | −0.0078 [−0.0100, −0.0056] | 0.3406 | −0.0140 [−0.0176, −0.0104] | −0.0063 [−0.0084, −0.0042] |
| nlist 880, nprobe 128, k′ 2000 | 0.4069 | −0.0133 [−0.0165, −0.0101] | −0.0056 [−0.0077, −0.0037] | 0.3427 | −0.0119 [−0.0153, −0.0084] | −0.0041 [−0.0062, −0.0022] |

Rows without an index name are the main index (nlist 2,200, slack 1.2, 6-bit). Every delta against exact 768-d has p = 1e-5 (the floor); against exact 256-d all are p ≤ 1e-4 except nprobe 512 (p = 0.003 for nDCG, 0.06 for MRR), the ε-rule row's MRR (0.007) and the 5-bit row's MRR (0.002).

- **The default keeps 96.7% of exact 768-d nDCG@10 and 98.5% of exact 256-d nDCG@10.** The index's own loss (0.006) is smaller than the truncation's (0.008), and both are measured, not zero: every interval in the table excludes 0 except MRR@10 against exact 256-d at nprobe 512.
- **Relevance is as sensitive to routing as recall is.** nprobe 64, the configuration that meets the throughput target, loses 0.030 nDCG@10 (7% relative): four times the truncation loss. There is no cheap operating point where relevance is intact and the scan is 3% of the corpus.
- **Tier-2 width does not move relevance at nprobe 256** (0.4062 / 0.4063 / 0.4064 for 5 / 6 / 8 bits). Width decides who is 50th, not who is in the top 10. The "cheapest passing" configurations of the finer or wider indexes (nprobe 192 with 8 bits, 768 of 8,800) score 0.002 *lower* in nDCG@10 than the default at equal recall@50: they pass the recall line with fewer lists probed, and nDCG follows the lists.
- **The capped ε-rule is the one row that beats its budget**: +0.0027 nDCG@10 over fixed nprobe 256 at 4% more codes (paired, same queries; see the budget table for recall).

TREC DL (graded judgements; **small**: 43 and 54 queries, CIs of ±0.01 to ±0.05, most deltas not significant):

| | DL'19 nDCG@10 | Δ vs exact 768-d [95% CI], p | Δ vs exact 256-d [95% CI], p | DL'20 nDCG@10 | Δ vs exact 768-d [95% CI], p | Δ vs exact 256-d [95% CI], p |
|---|---:|---|---|---:|---|---|
| exact 768-d / exact 256-d | 0.7431 / 0.7330 | | | 0.7212 / 0.7255 | | |
| nprobe 64, k′ 1000 | 0.6986 | −0.0445 [−0.1027, −0.0042], 0.06 | −0.0343 [−0.0877, +0.0021], 0.17 | 0.7150 | −0.0062 [−0.0347, +0.0167], 0.70 | −0.0105 [−0.0281, +0.0042], 0.25 |
| nprobe 128, k′ 1000 | 0.7156 | −0.0275 [−0.0813, +0.0046], 0.26 | −0.0174 [−0.0637, +0.0081], 0.96 | 0.7122 | −0.0090 [−0.0373, +0.0139], 0.56 | −0.0133 [−0.0308, +0.0012], 0.12 |
| **default: nprobe 256, k′ 2000** | 0.7386 | −0.0045 [−0.0180, +0.0080], 0.51 | +0.0057 [+0.0015, +0.0108], 0.02 | 0.7215 | +0.0003 [−0.0155, +0.0150], 0.97 | −0.0040 [−0.0100, +0.0024], 0.23 |
| ε-rule capped, matched to 256 | 0.7361 | −0.0071 [−0.0193, +0.0041], 0.26 | +0.0031 [+0.0004, +0.0066], 0.07 | 0.7201 | −0.0011 [−0.0150, +0.0114], 0.88 | −0.0054 [−0.0101, −0.0012], 0.02 |
| nprobe 512, k′ 2000 | 0.7361 | −0.0071 [−0.0193, +0.0041], 0.26 | +0.0031 [+0.0004, +0.0066], 0.07 | 0.7221 | +0.0009 [−0.0134, +0.0139], 0.91 | −0.0034 [−0.0073, +0.0001], 0.08 |
| 8-bit, nprobe 256, k′ 2000 | 0.7355 | −0.0076 [−0.0209, +0.0052], 0.27 | +0.0026 [−0.0007, +0.0070], 0.37 | 0.7226 | +0.0014 [−0.0142, +0.0159], 0.87 | −0.0029 [−0.0085, +0.0030], 0.34 |

At the default the TREC DL sets cannot tell the engine from exact search (the "+0.0057, p = 0.02" on DL'19 against exact 256-d is one of dozens of tests on 43 queries; read it as noise in the engine's favour, not a gain). MRR@10 at the default: DL'19 0.8391 (exact 256-d 0.8391, exact 768-d 0.8605), DL'20 0.8422 (0.8495, 0.8715); from nprobe 128 up every MRR delta has p ≥ 0.12. All rows: `results/b5/headline.json`.

#### Fixed nprobe vs the ε-rule, out of sample

Main index, k′ = 2,000. **ε is fitted on the 20,000 label queries** (train queries; bisection on their routing alone, to the mean codes the fixed budget scans there) **and every row is measured on the 6,980 dev queries.** "Capped" = p_min nprobe/2, p_cap 2·nprobe; "free" = p_min 1, p_cap nlist. Out of sample the capped rows scan 3.8 to 4.3% more codes than the fixed row beside them and the free rows 10 to 13% more (the fit does not transfer exactly from train queries to dev queries), so the comparison leans towards ε by that much; for scale, +50% codes on the fixed rule (nprobe 256 → 384) buys 1.0 point of recall@50.

| budget | lists, mean | codes, mean | codes p50 | codes p99 | p99 / p50 | recall@50 strict / tolerant | Robustness-0.9 | worst 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed nprobe 32 | 32.0 | 129,894 | 131,372 | 150,561 | 1.15 | 0.8405 / 0.8426 | 0.599 | 0.097 |
| ε = 0.119, capped [16, 64] | 33.1 | 135,242 | 86,162 | 293,915 | 3.41 | 0.8547 / 0.8569 | 0.605 | 0.161 |
| ε = 0.101, free | 35.7 | 146,735 | 54,198 | 1,508,365 | 27.8 | 0.8205 / 0.8228 | 0.505 | 0.133 |
| fixed nprobe 64 | 64.0 | 259,542 | 260,958 | 295,387 | 1.13 | 0.8909 / 0.8929 | 0.716 | 0.183 |
| ε = 0.146, capped [32, 128] | 66.3 | 270,040 | 164,535 | 572,769 | 3.48 | 0.9052 / 0.9073 | 0.734 | 0.291 |
| ε = 0.125, free | 71.6 | 293,156 | 99,036 | 3,071,249 | 31.0 | 0.8800 / 0.8823 | 0.652 | 0.248 |
| fixed nprobe 128 | 128.0 | 518,859 | 520,892 | 577,028 | 1.11 | 0.9284 / 0.9305 | 0.823 | 0.317 |
| ε = 0.174, capped [64, 256] | 132.7 | 540,221 | 336,914 | 1,122,285 | 3.33 | 0.9407 / 0.9427 | 0.851 | 0.476 |
| ε = 0.154, free | 142.0 | 579,731 | 203,152 | 5,152,588 | 25.4 | 0.9257 / 0.9278 | 0.798 | 0.386 |
| **fixed nprobe 256** | 256.0 | 1,037,927 | 1,042,075 | 1,127,661 | 1.08 | 0.9548 / 0.9567 | 0.903 | 0.521 |
| **ε = 0.204, capped [128, 512]** | 266.0 | 1,082,691 | 685,746 | 2,197,501 | 3.20 | **0.9633 / 0.9652** | **0.933** | **0.667** |
| ε = 0.189, free | 280.4 | 1,140,794 | 479,688 | 7,385,223 | 15.4 | 0.9564 / 0.9584 | 0.914 | 0.574 |

(Robustness and worst 1% are tolerant. nprobe 16 is in `results/b5/budget.json`: the capped rule gains 1.1 points of recall there and loses 2 points of Robustness-0.9.)

- **The capped ε-rule helps at every budget from 32 up**: +1.4 / +1.4 / +1.2 / +0.9 points of recall@50, Robustness-0.9 +0.006 to +0.030, and the worst 1% up by 6 to 16 points (0.52 → 0.67 at the default budget). At the default it gives the recall of fixed nprobe ≈ 370 for the mean work of 266: about a quarter of the scan saved at equal mean recall.
- **It pays with the work tail**: codes p99 / p50 goes from 1.1 to 3.2–3.5, and p99 codes is 2× the fixed rule's. Whether that trade helps a round of 32 is T3's question; mean recall cannot answer it.
- **The free rule is worse than fixed nprobe below the default budget and has a tail 15 to 31× its median**: without a cap it spends its budget on a few queries with flat centroid scores (p99 up to 7.4 M codes, 84% of the corpus) and starves the rest. The cap is not optional.
- The gain is smaller than on dbpedia in relative terms and larger in what it is worth: here every point of recall costs tens of thousands of codes.

#### Thread scaling (provisional)

`load --saturate`: c workers, closed loop, each with its own scratch, walking the dev queries from different offsets; 10 s per point, twice. The machine was in its slow state for these runs (one worker: 300 QPS, against 390 to 420 in `bench` minutes earlier) and the other job was running.

| workers | default (nprobe 256, k′ 2000): QPS | QPS/worker | relative | nprobe 64, k′ 1000: QPS/worker | relative | nprobe 8, k′ 200: QPS/worker | relative |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 299 / 302 | 299 / 302 | 1.00 | 973 | 1.00 | 4,835 / 4,848 | 1.00 |
| 2 | 451 / 452 | 225 / 226 | 0.75 | 759 | 0.78 | 3,516 / 3,678 | 0.73–0.76 |
| 3 | 633 / 628 | 211 / 209 | 0.70 | 690 | 0.71 | 3,173 / 3,379 | 0.66–0.70 |
| 4 | 744 / 746 | 186 / 186 | 0.62 | 640 | 0.66 | 3,134 / 3,125 | 0.65 |

- **It does not scale linearly: four workers deliver 2.5× one.**
- **But the loss is not memory bandwidth.** The control columns touch 11.4 MB and 3.4 MB per query instead of 38 MB (below) and lose the same 34 to 38% per worker. A bandwidth limit would hit the large configuration and spare the small one. What the three share is the machine: four performance cores, one or more of them busy with the other job, no pinning, and a clock that drops as cores wake. At four workers the default configuration reads 745 × 38 MB = 28 GB/s in total, half of what *one* core read in B3's roofline run (57 GB/s).
- So: no bandwidth contention visible up to 4 workers on this machine, and no scaling claim either. The thread-scaling result belongs to the pinned Linux box (P2).

#### Per-stage roofline and the 1B extrapolation

Default configuration, one query. "Predicted" multiplies the work by rates measured in earlier stages' microbenchmarks (Day 1: 14.7 ns per 256-d dot; B3 `kernelbench`: 0.478 G codes/s scanning from DRAM into a k′ heap, 57 GB/s read-only; B4b: 42.3 ns per 6-bit record, random, prefetched). "Measured" is the stage split of `bench index` over seven passes of the 6,980 dev queries: five in the machine's usual ("fast") state, two after its clock stepped down.

| stage | work per query | bytes touched | predicted | measured (fast state; slow state) | measured ÷ predicted |
|---|---|---:|---:|---:|---:|
| centroids | 2,200 dots of 256-d f32, then select and sort 256 | 2.25 MB | 32 µs | 54–69 µs; 86 | 1.7–2.2 (2.7) |
| lookup table | 64 × 16 u8 entries | 1 KB | 1.4 µs | 1.3–1.6 µs; 1.9 | 0.9–1.1 |
| tier-1 scan | 1,037,927 codes in 256 lists (+ 256 anchor dots) | 35.6 MB (33.2 codes + 2.1 α′ + 0.3 anchors) | 2,171 µs | 1,897–2,376 µs; 3,040 | 0.87–1.09 (1.40) |
| tier-2 rerank | 2,000 records by id (+ their list numbers, + one anchor dot per distinct list) | 0.5 MB in 2,000 random places | 85 µs | 100–117 µs; 183 | 1.2–1.4 (2.2) |
| **total** | | **38.3 MB** | **2.29 ms (437 QPS)** | 2.03–2.55 ms p50 (392–487 QPS); 3.31 ms (302 QPS) | **0.89–1.11 (1.45)** |

- **Predicted vs measured at 8.8M: within 2× in total (PLAN's requirement) and for the scan, which is 93% of the query.** The centroid stage is the one outside it in the slow state: the model has no term for selecting and sorting 256 lists, nor for the 36 MB scan evicting the 2.25 MB of centroids between queries (the same stage measures 34 µs at nprobe 8).
- **The query is compute-bound, 3.4× inside the memory roofline**: 38 MB at 57 GB/s would be 0.67 ms; the kernel takes 2.2 ms for the same bytes. One worker at 437 QPS reads 17 GB/s.
- An eighth pass, inside the budget run, was faster than all of these (1.42 ms mean, 704 QPS; `results/b5/budget.json`). It did not record a stage split and was not repeated, so it is not in the table.

**1B vectors, extrapolated, never measured.** 113 shards of this index (113 × 8.84 M = 0.999 B), every query sent to every shard, results merged (scatter-gather):

| per 1B query, default configuration | value | from |
|---|---:|---|
| core time | 113 × 2.3 ms = **0.26 core-seconds** | predicted per-shard total |
| bytes read | 113 × 38.3 MB = **4.3 GB** | per-stage bytes |
| throughput | **3.9 QPS/core** (437 / 113); 1,000 QPS needs ≈ 260 cores | |
| latency with a free core per shard | the slowest of 113 shard searches, plus fan-out and merge (not modelled) | |
| memory | 38 GB hot (38.1 B/vector) + 196 GB tier 2 + 4 GB `list_of` + 0.5 GB routing ≈ **239 GB** | index bytes × 113 |
| centroid work | 113 × 2,200 = 248,600 dots, 3% of the core time | sharding keeps this flat; one global 250k-list index would not (T6) |
| at nprobe 64, k′ 1000 (recall@50 0.89) | 0.07 core-seconds, 1.3 GB, ≈ 15 QPS/core | measured 0.58 ms p50 and 11.4 MB per shard |

**What the scatter-gather does to the tail** (independent shard latencies; PLAN §0's argument made concrete). A 1B query waits for its slowest shard; a round of w = 32 queries waits for the slowest of 32 × 113 = 3,616 shard searches:

| to control this quantile … | … the per-shard quantile that matters is |
|---|---|
| one 1B query, p50 | p99.39 |
| one 1B query, p99 | p99.991 |
| a w = 32 round, p50 | p99.981 |
| a w = 32 round, p95 | p99.9986 |

- **The per-shard p99 is not a tail at 1B: it is the floor.** At least one of 113 shards exceeds its own p99 in 68% of queries, and at least one of 3,616 in every round (1 − 0.99³⁶¹⁶). The shard p99 / p50 of 1.2 to 2.2 measured here bounds the *typical* 1B query from below; what bounds a round is the shard's p99.98 to p99.999.
- That quantile needs millions of clean samples per configuration. This laptop cannot produce them (p99 itself moved between 2.6 and 5.6 ms across passes of the same configuration), so **no p99.9-or-beyond figure is given**; it is the purpose of the pinned Linux runs (P2) and of E1's trace-driven round simulation.
- "Under 100 ms at 1B" is therefore a statement about cores, not about the kernel: 0.26 core-seconds per query fits in 100 ms only with the 113 shard searches spread over more than three cores' worth of free capacity, and the round arithmetic above decides the rest.

#### What changed in the code

- `build-index --reuse-partition DIR` (above); `build-index --tier2-bits` now defaults to 6. The library default `CodeParams::default()` stays 4-bit so the recorded B2–B4 tables remain reproducible.
- `bench index --truth-scores T.fvecs [--truth-alt-scores …]`: tie-tolerant recall@10/@50, Robustness-0.9 and worst 1% next to the strict ones (τ = 1e-4; identical to `eval_run.py recall` on the run files), and a codes-p99 column. The score file is checked to be finite and sorted, which also refuses a file of the wrong kind.
- `bench ceiling` (the B2 ceiling test on a saved partition and the f16 base) and `bench budget` (fixed vs ε-rule with ε fitted on one query file and evaluated on another).
- `scripts/routing_recall.py`, `scripts/b5_sweep.sh`, `scripts/b5_report.py`, `scripts/b5_eval.py`.
- Tests: 215 (`cargo test --release`), one new in `tests/cli.rs` driving `--reuse-partition` (same fingerprint, byte-identical arrays, refusal with `--nlist`), `bench ceiling`, tolerant recall and `bench budget` end to end. No warnings.

#### Caveats

- **Model and data flatter the numbers.** `arctic-embed-m-v1.5` was trained on MS MARCO train queries and with Matryoshka truncation to 256-d. The 256-d ceiling (0.8785 recall@50 of the 768-d truth, −0.008 nDCG@10) and everything measured against 256-d truth would be worse for a generic model or another domain. The ε-rule was fitted on train queries, which the model has seen; it was evaluated on dev, which it has not.
- **Routing difficulty is a property of these queries on this partition**, not a law. Short questions against passages are out of distribution for centroids trained on passages; DeepResearchGym or sub-query workloads may route better or worse and were not scored here (they have no relevance judgements; their 256-d truth exists).
- **Mac timings.** Shared laptop, no pinning, clock steps. Use the work columns (codes, lists, bytes) to compare configurations; use times as orders of magnitude. No p99.9.
- **`bench index`'s `.tsv` output and `eval_run.py`'s TSV input disagree on column order** (`qid, docid, rank, score` vs `qid, rank, pid, score`): feeding one to the other would silently score ranks as passage ids. Every relevance number here went through `.ivecs` + `--qids`. One of the two formats should change.
- **The sweep grid was extended beyond the plan** (nprobe to 512 at 2,200 lists, 2,048 at 8,800; k′ to 2,000), because nothing in the planned grid (nprobe ≤ 128, k′ ≤ 1,000) reaches 0.95 at 2,200 lists: its best point is 0.9240.
- **Build times mix two machine states** (see the load-average column); only the main build ran on a mostly idle machine.
- **1B is arithmetic on measured per-shard numbers**: independent shards, no network, no merge cost, no replication, uniform shard difficulty.
- The first pass of the sweeps ran while indexes were still building and was discarded for timing (kept as `results/raw/b5/runs_first_pass_under_build_load.jsonl`); its recall and work values are identical to the rerun's.
