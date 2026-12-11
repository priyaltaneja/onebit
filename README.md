# onebit

A CPU vector search engine in Rust (balanced IVF + 32-byte residual sign codes + SIMD lookup-table scan + 4-bit rerank), built to answer one question: **what sets tail latency when AI agents fire many searches per task, and what cuts it without losing quality?**

> Status (2026-12-11): **B0–B5 and E1–E3 done; base gate passed with caveats** ([E3](#e3-baseline-tail-latency-under-agent-fan-out-mac-provisional-where-noted)). The engine (balanced IVF, 32-byte residual sign codes, NEON lookup-table scan, 6-bit rerank, allocation-free query path, mmap'd index) runs on the full MS MARCO passage collection (8.8M). Default configuration: 2,200 lists, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000 → recall@50 0.955 vs exact 256-d search, **nDCG@10 0.4063 on dev-small, −0.0138 [−0.0170, −0.0106] vs exact 768-d float search**, 38 B/vector hot, 4.5 min build. It costs a scan of 11.7% of the corpus per query (about 400 QPS/core on a shared laptop, provisional), so the 1,500 QPS/core target is missed at that quality: routing, not the codes, is the bottleneck ([B5](#b5-ms-marco-88m)). Also done: the open-loop fan-out load harness (E1), agent workloads (E2a), ground truth and relevance evaluation. E3 baseline: at half load a w = 8 burst round on three workers has p95 20 ms for a 3 ms query; the tail is queueing plus load-dependent service time, not heavy queries; onebit is 1.1 to 2× faster than FAISS IVF-PQ fast-scan at equal bytes (Mac, lid closed: provisional in absolute terms). **T2 (boundary replication, closest and SOAR second lists) is built and measured on recall and work: within the 45 B/vector budget it reaches recall@50 0.95 with 9 to 13% fewer probes but not with fewer codes scanned (+0.4 to +3.1%), so it does not reduce work at the target; SOAR beats the closest rule, and at β = 1 (76 B/vector) it would save 15%** ([T2](#t2-boundary-replication); its latency A/B is pending). A finer grid also corrects B5's cost of the 0.95 line from 11.7% to 10.1% of the corpus (nprobe 220). Next: T1 and T3 (admission, probe budgets). The design comes from 2025–26 research against the targets Exa cares about; the focus is **tail latency under agent fan-out**. See [PLAN.md](PLAN.md).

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

Summaries, analyses and CCDF plots are in `results/load/`; the raw per-query CSVs are in `results/raw/` (gitignored). The E1 exit criterion, "harness tail characterised; A/A spread known", needs these runs repeated on an idle machine. **Done in [E3](#e3-baseline-tail-latency-under-agent-fan-out-mac-provisional-where-noted)**: the null engine is within 2 to 9% of an ideal queue and the A/A spread is about 1% at round p50 and p95 on quiet runs.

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

### E3: baseline tail latency under agent fan-out (Mac, provisional where noted)

The baseline the T milestones will be measured against: the B5 default engine (nlist 2,200, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000) under open-loop agent-shaped load, with the harness characterised first and FAISS measured next to it. Everything was run on 2026-12-11 on one 16 GB Apple M5 (4 performance + 6 efficiency cores), c = 3 workers plus the generator.

```sh
uv run scripts/e3_runs.py all                    # null, sat, grid, aa, dispersed, drg: 366 load runs, interleaved, resumable (~5 h)
uv run scripts/e3_report.py analyze              # pool the seeds of each point, block-bootstrap CIs, simulation, attribution, quality
uv run scripts/e3_report.py tables && uv run scripts/e3_report.py counterfactual && uv run scripts/e3_report.py plots
uv run scripts/faiss_compare.py build            # FAISS 1.16.1: IVF-RaBitQ, IVF-RaBitQ fast-scan, IVF-PQ64x4 fast-scan, SQ6/SQ8 refine stores
uv run scripts/faiss_compare.py sweep --passes 3 && uv run scripts/faiss_compare.py report
uv run scripts/test_analyze_load.py              # 21 tests
```

Per-run summaries: `results/e3/runs/`; pooled analyses: `results/e3/points/`; every table below in full: `results/e3/report.md`, `faiss_report.md`, `counterfactual.md`; raw per-query CSVs: `results/raw/e3/` (not committed).

**Read this first: the state of the machine.** These were meant to be the first clean Mac-grade latencies. They are not clean, and the reasons are specific:

- **The laptop's lid was closed for the whole load session** (05:12 to 12:10). macOS held it in DarkWake, ran its maintenance work there (`mediaanalysisd` at about 2 cores, Spotlight indexing, a stuck `BTLEServer` at 1 core: load average 6 to 11 with nothing of ours running), and **put it to sleep six times** (07:47, three times around 08:56, 08:59 to 09:14, 10:19 to 10:35). I did not stop those daemons and could not open the lid.
- **Eight runs overlapped a sleep.** They were set aside (`results/raw/e3/sleep_contaminated/`) and repeated in the afternoon; the driver now detects a sleep itself (wall clock ahead of the monotonic clock) and repeats the run. The repeats ran in a faster machine state than their neighbours, which widens the per-seed range of those eight points slightly.
- **The machine's speed is not one number.** The same closed-loop saturation run gave 288 QPS on one worker and 564 on three in the morning, and 500 and 815 at 14:05 with the lid open; `bench` measured the default configuration at 375 to 733 QPS/core within two hours. Inside the load runs, median service time rises from 2.4–2.9 ms at ρ = 0.3 to 4.2–4.5 ms at ρ = 0.9 (below).
- **So:** ratios taken minutes apart (real vs shuffled, measured ÷ simulated, onebit vs FAISS within a pass) and work metrics are the result. Absolute milliseconds describe this laptop in this state. Per PLAN §4.4 nothing beyond query p99 is claimed, and round p95 only at w ≤ 8; w = 16 is a labelled stress row. No p99.9.
- **Run summaries were rebuilt.** The first version of the driver passed `load --out` a name containing a dot (`…_r0.5__s3`), `load` cut it at the dot, and every run of a family overwrote one summary file. The per-query CSVs, which are the measurement, were written to explicit paths and are complete. `scripts/e3_fix_summaries.py` rebuilt each summary from its CSV, its name and the driver log (rebuilt files say `"reconstructed": true`; their load average is the value the driver printed after each run). The driver is fixed.

#### Harness: null engine and the A/A noise floor

A null engine that spins for exactly 100 µs, burst mode, c = 3, 12 s per run (≥ 20k rounds), each point run four times with the identical schedule (A to D), interleaved. Times in ms.

| w | ρ | run | rounds | service p50 / p99 | query p99 | round p50 | round p95 [block CI] | round p99 | measured ÷ simulated p50 / p95 / p99 | generator lag p99 / max | load avg |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 | A | 164548 | 0.100 / 0.100 | 0.207 | 0.108 | 0.167 [0.166–0.168] | 0.207 | 1.08 / 1.05 / 1.05 | 0.001 / 0.09 | 8.2 |
| 1 | 0.5 | B | 164548 | 0.100 / 0.100 | 0.207 | 0.109 | 0.167 [0.167–0.168] | 0.207 | 1.09 / 1.06 / 1.05 | 0.001 / 0.08 | 8.7 |
| 1 | 0.5 | C | 164548 | 0.100 / 0.100 | 0.211 | 0.109 | 0.168 [0.167–0.170] | 0.211 | 1.09 / 1.06 / 1.07 | 0.001 / 0.23 | 8.0 |
| 1 | 0.5 | D | 164548 | 0.100 / 0.100 | 0.210 | 0.108 | 0.168 [0.166–0.170] | 0.210 | 1.08 / 1.06 / 1.06 | 0.001 / 0.18 | 8.7 |
| 1 | 0.8 | A | 263269 | 0.100 / 0.100 | 0.498 | 0.138 | 0.329 [0.316–0.346] | 0.498 | 1.08 / 1.05 / 1.05 | 0.001 / 0.53 | 8.1 |
| 1 | 0.8 | B | 263269 | 0.100 / 0.100 | 0.474 | 0.137 | 0.325 [0.315–0.336] | 0.474 | 1.07 / 1.05 / 1.06 | 0.000 / 0.36 | 8.2 |
| 1 | 0.8 | C | 263269 | 0.100 / 0.100 | 0.473 | 0.138 | 0.323 [0.314–0.333] | 0.473 | 1.08 / 1.05 / 1.07 | 0.001 / 0.43 | 7.8 |
| 1 | 0.8 | D | 263269 | 0.100 / 0.100 | 0.464 | 0.137 | 0.321 [0.312–0.331] | 0.464 | 1.07 / 1.04 / 1.04 | 0.001 / 0.25 | 8.7 |
| 8 | 0.5 | A | 20570 | 0.100 / 0.100 | 1.109 | 0.329 | 0.875 [0.836–0.911] | 1.218 | 1.04 / 1.02 / 1.02 | 0.000 / 0.17 | 8.2 |
| 8 | 0.5 | B | 20570 | 0.100 / 0.100 | 1.085 | 0.326 | 0.862 [0.836–0.885] | 1.187 | 1.04 / 1.02 / 1.02 | 0.000 / 0.03 | 8.3 |
| 8 | 0.5 | C | 20570 | 0.100 / 0.100 | 1.087 | 0.326 | 0.863 [0.835–0.883] | 1.190 | 1.04 / 1.02 / 1.02 | 0.000 / 0.53 | 7.9 |
| 8 | 0.5 | D | 20570 | 0.100 / 0.100 | 1.142 | 0.329 | 0.880 [0.855–0.906] | 1.258 | 1.05 / 1.03 / 1.06 | 0.000 / 0.23 | 9.3 |
| 8 | 0.8 | A | 32926 | 0.100 / 0.100 | 2.878 | 0.648 | 2.039 [1.854–2.192] | 3.008 | 1.03 / 1.03 / 1.03 | 0.000 / 0.08 | 8.3 |
| 8 | 0.8 | B | 32926 | 0.100 / 0.104 | 72.663 | 0.699 | 9.655 [1.896–65.985] | 72.878 | 1.04 / 1.74 / 1.04 | 0.068 / 7.91 | 8.1 |
| 8 | 0.8 | C | 32926 | 0.100 / 0.100 | 2.860 | 0.648 | 2.038 [1.854–2.191] | 2.976 | 1.03 / 1.03 / 1.02 | 0.000 / 0.06 | 8.3 |
| 8 | 0.8 | D | 32926 | 0.100 / 0.100 | 2.886 | 0.649 | 2.055 [1.860–2.214] | 3.010 | 1.03 / 1.03 / 1.02 | 0.000 / 0.17 | 9.7 |

- **The harness is close to an ideal queue.** Measured ÷ simulated is 1.02 to 1.09 at every percentile: 8 µs of wake-up and dispatch on a 100 µs service at w = 1, 12 to 20 µs on a 0.33 to 0.65 ms round at w = 8. Service time is 100 µs at p50 and p99; generator lag p99 is 1 µs. This is the E1 exit criterion ("harness tail characterised"), which the loaded machine of 2026-12-10 could not give.
- **One run in sixteen caught a stall** (w = 8, ρ = 0.8, run B): query p99 73 ms instead of 2.9, generator 7.9 ms late. The other fifteen agree within a few percent.

A/A pairs (B − A, same configuration and schedule):

| point | metric | A (ms) | B (ms) | B − A | relative | 95% CI of the difference (block bootstrap) | excludes 0? | range over all repeats (ms) |
|---|---|---:|---:|---:|---:|---|---|---:|
| null_w1_burst_r0.5 | query p99 | 0.207 | 0.207 | +0.000 | +0.1% | -0.002 – +0.002 | no | 0.207–0.211 (4 runs) |
| null_w1_burst_r0.5 | round p50 | 0.108 | 0.109 | +0.001 | +0.8% | +0.000 – +0.001 | yes | 0.108–0.109 (4 runs) |
| null_w1_burst_r0.5 | round p95 | 0.167 | 0.167 | +0.001 | +0.4% | -0.000 – +0.001 | no | 0.167–0.168 (4 runs) |
| null_w1_burst_r0.8 | query p99 | 0.498 | 0.474 | -0.023 | -4.7% | -0.196 – +0.036 | no | 0.464–0.498 (4 runs) |
| null_w1_burst_r0.8 | round p50 | 0.138 | 0.137 | -0.001 | -0.6% | -0.002 – +0.000 | no | 0.137–0.138 (4 runs) |
| null_w1_burst_r0.8 | round p95 | 0.329 | 0.325 | -0.005 | -1.4% | -0.022 – +0.009 | no | 0.321–0.329 (4 runs) |
| null_w8_burst_r0.5 | query p99 | 1.109 | 1.085 | -0.024 | -2.2% | -0.046 – -0.002 | yes | 1.085–1.142 (4 runs) |
| null_w8_burst_r0.5 | round p50 | 0.329 | 0.326 | -0.003 | -0.9% | -0.009 – +0.001 | no | 0.326–0.329 (4 runs) |
| null_w8_burst_r0.5 | round p95 | 0.875 | 0.862 | -0.013 | -1.5% | -0.038 – +0.004 | no | 0.862–0.880 (4 runs) |
| null_w8_burst_r0.8 | query p99 | 2.878 | 72.663 | +69.785 | +2424.6% | -0.027 – +72.255 | no | 2.860–72.663 (4 runs) |
| null_w8_burst_r0.8 | round p50 | 0.648 | 0.699 | +0.050 | +7.8% | -0.001 – +0.172 | no | 0.648–0.699 (4 runs) |
| null_w8_burst_r0.8 | round p95 | 2.039 | 9.655 | +7.616 | +373.6% | +0.001 – +63.977 | yes | 2.038–9.655 (4 runs) |

- **Null-engine noise floor: under 1% at round p50, 0.4 to 1.5% at round p95, up to 5% at p99, on quiet runs; one stall moves p95 by 370%.** The stalled pair is the case the block bootstrap exists for: its interval for the difference is [+0.001, +64] ms.

The same check on the real engine, at the level every point below is reported at (five seeds pooled, 10.6k rounds; the second copy of each seed ran 0.5 to 3.5 h after the first):

| point | metric | A (ms) | B (ms) | B − A | relative | 95% CI of the difference (block bootstrap) | excludes 0? |
|---|---|---:|---:|---:|---:|---|---|
| subq-trecrag_real_w8_burst_r0.5 | query p99 | 28.521 | 25.979 | -2.541 | -8.9% | -11.928 – +0.849 | no |
| subq-trecrag_real_w8_burst_r0.5 | round p50 | 9.632 | 9.130 | -0.502 | -5.2% | -0.727 – -0.258 | yes |
| subq-trecrag_real_w8_burst_r0.5 | round p95 | 20.858 | 20.954 | +0.096 | +0.5% | -1.220 – +1.329 | no |
| subq-trecrag_real_w8_burst_r0.5 | round p99 | 32.151 | 29.977 | -2.173 | -6.8% | -12.305 – +1.476 | no |
| subq-trecrag_real_w8_burst_r0.8 | query p99 | 182.064 | 135.618 | -46.446 | -25.5% | -151.818 – +100.240 | no |
| subq-trecrag_real_w8_burst_r0.8 | round p50 | 20.026 | 16.546 | -3.480 | -17.4% | -4.351 – -2.630 | yes |
| subq-trecrag_real_w8_burst_r0.8 | round p95 | 76.206 | 54.378 | -21.829 | -28.6% | -46.257 – -3.009 | yes |
| subq-trecrag_real_w8_burst_r0.8 | round p99 | 189.119 | 142.116 | -47.004 | -24.9% | -151.215 – +98.192 | no |

- **Coded-engine noise floor between sessions: 0.5% at round p95 for ρ = 0.5 but 29% for ρ = 0.8 (17% at round p50).** At high load a pooled point moves by a quarter between morning and mid-morning on this machine. No later claim about a ρ ≥ 0.7 row may be smaller than that unless it comes from runs interleaved minutes apart, and the per-seed ranges in the tables are the honest width.

**Block bootstrap** (new in `analyze_load.py`; docs/eval.md §6). E1 noted that resampling rounds independently is too narrow when a stall slows a run of consecutive rounds. Intervals are now resampled in 1-second blocks of time; the old scheme is `--bootstrap iid`. Width of the 95% interval of round p95 under both:

| point | round p95 | i.i.d. CI | block CI (1 s) | block ÷ i.i.d. width | blocks | per-seed range |
|---|---:|---|---|---:|---:|---|
| drg-samesec_real_native_burst_r0.8 | 17.406 | 16.976–17.783 | 12.907–22.015 | 11.3 | 72 | 11.538–23.263 |
| drg_real_native_burst_r0.8 | 13.975 | 13.643–14.282 | 10.892–21.101 | 16.0 | 72 | 10.437–26.134 |
| null_w1_burst_r0.5@a | 0.167 | 0.166–0.167 | 0.166–0.168 | 1.8 | 12 | – |
| null_w1_burst_r0.8@a | 0.329 | 0.328–0.331 | 0.316–0.346 | 11.7 | 12 | – |
| null_w8_burst_r0.5@a | 0.875 | 0.860–0.888 | 0.836–0.911 | 2.7 | 12 | – |
| null_w8_burst_r0.8@a | 2.039 | 2.007–2.064 | 1.854–2.192 | 6.0 | 12 | – |
| subq-bcp_real_w8_burst_r0.5 | 19.708 | 19.206–19.987 | 18.679–20.400 | 2.2 | 297 | 16.564–22.814 |
| subq-bcp_real_w8_burst_r0.8 | 48.201 | 46.964–49.620 | 42.928–54.669 | 4.4 | 191 | 37.062–70.435 |
| subq-bcp_shuffled_w8_burst_r0.5 | 18.232 | 17.801–18.691 | 17.359–19.052 | 1.9 | 297 | 16.657–21.137 |
| subq-bcp_shuffled_w8_burst_r0.8 | 47.307 | 46.083–48.288 | 42.726–55.125 | 5.6 | 191 | 39.912–84.049 |
| subq-trecrag_real_w8_burst_r0.5 | 20.858 | 20.428–21.380 | 19.861–22.287 | 2.5 | 297 | 18.108–23.662 |
| subq-trecrag_real_w8_burst_r0.8 | 76.206 | 73.169–80.119 | 60.149–103.148 | 6.2 | 191 | 47.218–184.342 |
| subq-trecrag_shuffled_w8_burst_r0.5 | 21.574 | 21.147–22.167 | 20.360–22.977 | 2.6 | 297 | 17.711–25.882 |
| subq-trecrag_shuffled_w8_burst_r0.8 | 75.228 | 72.381–78.102 | 62.763–93.181 | 5.3 | 191 | 49.337–122.637 |

- The block interval is 2 to 6 times wider on the sub-query points and 11 to 16 times wider on DRG sessions (whose rounds chain on each other), which is closer to the per-seed range, though still narrower than it (a block interval describes the pooled runs, not a different hour). Every interval below is a block interval. The null runs last 12 s, so theirs rest on 12 blocks: read them as rough.

#### Saturation

Closed loop (`load --saturate`), 10 s, three interleaved passes, morning state. "default" is nprobe 256, k′ 2,000; "cheap" is nprobe 64, k′ 1,000 (recall@50 0.887 instead of 0.955 on dev, −0.030 nDCG@10: B5).

| configuration | queries | workers | QPS median (passes) | QPS per worker | mean service (ms) | load avg at start |
|---|---|---:|---:|---:|---:|---:|
| default | subq | 3 | 578 (582, 578, 564) | 193 | 5.19 | 9.1–10.8 |
| default | subq | 1 | 303 (303, 307, 287) | 303 | 3.30 | 9.4–10.5 |
| cheap | subq | 3 | 2161 (2162, 2114, 2161) | 720 | 1.39 | 9.2–9.8 |
| cheap | subq | 1 | 1124 (1124, 1117, 1135) | 1124 | 0.89 | 9.7–10.2 |
| default | drg | 3 | 626 (585, 626, 645) | 209 | 4.79 | 8.9–10.0 |
| default | drg | 1 | 314 (304, 314, 322) | 314 | 3.18 | 9.4–10.8 |
| default | dev | 3 | 564 (555, 564, 585) | 188 | 5.32 | 9.1–9.8 |
| default | dev | 1 | 288 (285, 301, 288) | 288 | 3.47 | 9.2–10.2 |
| cheap | dev | 3 | 2086 (2068, 2116, 2086) | 695 | 1.44 | 8.9–9.8 |
| cheap | dev | 1 | 1041 (1041, 1056, 997) | 1041 | 0.96 | 9.8–10.3 |
| default | subq | 2 | 449 (449, 454, 448) | 224 | 4.46 | 9.5–9.9 |
| default | subq | 4 | 722 (722, 662, 747) | 181 | 5.54 | 8.8–9.4 |

- **ρ in every table below is a fraction of 578 QPS** (default, c = 3, sub-query set; 626 for DRG queries).
- **Three workers deliver 1.9× one** (193 against 303 QPS per worker), and the cheap configuration loses the same share (720 against 1,124), as in B5. It is still there with the lid open and the daemons quiet (14:05: 500 QPS on one worker, 815 on three, 1.63×; the QoS class makes no difference, 497 vs 498 and 815 vs 827). Per-query service at saturation is 5.2 ms against 3.3 ms alone.
- The cheap point has 3.7× the capacity (2,161 QPS) for 6.8 points of recall@50.

#### Main table: decomposed sub-query rounds, burst, default configuration

TREC RAG 2025 narratives (105 tasks) and BrowseComp-Plus questions (300 tasks) decomposed into w sub-queries (E2b). The sets are far below 10k rounds, so **the task list is cycled** and each point pools **five arrival seeds × 2,100 rounds** (w = 16: 5 × 1,000). Same tasks, different Poisson arrivals. Times in ms; brackets are 95% block-bootstrap intervals; "per-seed range" is the lowest and highest of the five single-seed p95s. Quality is recall@50 against the exact 256-d truth (tie-tolerant) and Robustness-0.9@50, over the sub-queries the run served, from an offline pass of the same index and parameters; there are no deadlines, so it does not move with load.

| source | w | ρ nominal (utilisation) | rounds | service p50 | query p50 / p99 | round p50 [95% CI] | round p95 [95% CI] | round p95, per-seed range | SLO attainment %: 25 / 50 / 100 ms | measured ÷ simulated: p50 / p95 | recall@50 / Robustness-0.9@50 | load avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trecrag | 4 | 0.3 (0.17) | 10608 | 2.9 | 3.2 / 11.7 | 5.8 [5.8–5.9] | 9.2 [8.8–9.7] | 6.4–11.4 | 99.9 / 99.9 / 100.0 | 1.00 / 1.00 | 0.973 / 0.973 | 9.3–13.5 |
| trecrag | 4 | 0.5 (0.32) | 10631 | 3.1 | 4.4 / 15.6 | 6.6 [6.3–6.8] | 12.1 [11.4–12.6] | 8.9–15.4 | 99.9 / 100.0 / 100.0 | 1.00 / 1.00 | 0.973 / 0.974 | 4.4–7.5 |
| trecrag | 4 | 0.7 (0.56) | 10642 | 4.2 | 7.3 / 928.2 | 9.0 [8.8–9.4] | 68.2 [25.0–714.8] | 15.0–932.6 | 90.9 / 94.4 / 95.2 | 1.00 / 1.01 | 0.973 / 0.974 | 4.8–8.5 |
| trecrag | 4 | 0.8 (0.69) | 10629 | 4.4 | 9.8 / 156.1 | 11.8 [11.1–12.6] | 65.6 [35.6–125.6] | 25.5–157.9 | 84.3 / 93.9 / 96.9 | 1.00 / 1.00 | 0.973 / 0.974 | 5.1–13.3 |
| trecrag | 4 | 0.9 (0.80) | 10648 | 4.5 | 14.1 / 351.8 | 16.3 [14.7–17.9] | 133.3 [57.4–264.6] | 33.9–353.1 | 69.2 / 87.9 / 93.7 | 1.00 / 1.02 | 0.973 / 0.974 | 8.5–13.3 |
| trecrag | 8 | 0.3 (0.15) | 10614 | 2.6 | 5.0 / 17.0 | 8.3 [7.9–8.6] | 14.6 [14.1–15.4] | 9.6–17.6 | 99.6 / 100.0 / 100.0 | 1.00 / 1.00 | 0.972 / 0.975 | 3.2–8.6 |
| trecrag | 8 | 0.5 (0.31) | 10606 | 3.0 | 6.7 / 28.5 | 9.6 [9.4–9.9] | 20.9 [19.9–22.3] | 18.1–23.7 | 97.6 / 99.7 / 99.9 | 1.00 / 1.00 | 0.972 / 0.975 | 4.2–8.6 |
| trecrag | 8 | 0.7 (0.54) | 10604 | 4.1 | 10.9 / 97.1 | 14.7 [14.0–15.5] | 48.7 [42.3–60.3] | 28.7–103.7 | 78.6 / 95.3 / 98.9 | 1.00 / 1.00 | 0.972 / 0.975 | 7.1–8.7 |
| trecrag | 8 | 0.8 (0.66) | 10612 | 4.3 | 14.9 / 182.1 | 20.0 [18.9–21.2] | 76.2 [60.1–103.1] | 47.2–184.3 | 63.2 / 88.8 / 97.1 | 1.00 / 1.00 | 0.972 / 0.975 | 7.8–11.6 |
| trecrag | 8 | 0.9 (0.76) | 10629 | 4.4 | 20.5 / 309.9 | 25.2 [23.9–27.1] | 109.2 [82.0–205.6] | 66.0–316.4 | 49.3 / 79.8 / 94.4 | 1.00 / 1.00 | 0.972 / 0.975 | 8.4–13.9 |
| trecrag | 16 † | 0.3 (0.16) | 5108 | 2.6 | 9.3 / 31.5 | 16.4 [15.9–16.7] | 27.1 [26.0–28.4] | 22.6–31.4 | 92.7 / 99.7 / 100.0 | 1.00 / 1.00 | 0.971 / 0.976 | 4.1–8.2 |
| trecrag | 16 † | 0.5 (0.30) | 5114 | 2.9 | 11.6 / 56.7 | 17.9 [17.7–18.6] | 44.8 [42.1–47.5] | 22.2–58.5 | 72.4 / 96.8 / 99.9 | 1.00 / 1.00 | 0.971 / 0.975 | 4.7–9.0 |
| trecrag | 16 † | 0.7 (0.61) | 5113 | 4.3 | 24.8 / 338.1 | 34.5 [31.9–37.6] | 215.3 [147.5–273.4] | 79.5–280.2 | 22.7 / 67.5 / 86.7 | 1.00 / 1.00 | 0.971 / 0.975 | 7.2–9.8 |
| trecrag | 16 † | 0.8 (0.63) | 5105 | 4.2 | 23.3 / 168.3 | 32.1 [30.0–34.7] | 111.7 [98.7–138.8] | 94.7–154.8 | 28.5 / 71.9 / 92.9 | 1.00 / 1.00 | 0.971 / 0.975 | 7.9–9.8 |
| trecrag | 16 † | 0.9 (0.75) | 5105 | 4.3 | 38.2 / 315.2 | 48.0 [44.4–54.1] | 212.6 [174.6–264.9] | 151.3–307.7 | 13.3 / 51.7 / 78.8 | 1.00 / 1.00 | 0.971 / 0.975 | 7.8–16.1 |
| bcp | 4 | 0.3 (0.17) | 10608 | 2.9 | 3.3 / 10.3 | 5.8 [5.7–5.8] | 8.5 [8.3–8.6] | 7.0–9.0 | 100.0 / 100.0 / 100.0 | 1.00 / 1.00 | 0.933 / 0.833 | 7.0–8.7 |
| bcp | 4 | 0.5 (0.29) | 10631 | 2.9 | 3.5 / 12.6 | 5.8 [5.8–5.9] | 9.8 [9.4–10.5] | 8.5–11.4 | 100.0 / 100.0 / 100.0 | 1.00 / 1.00 | 0.933 / 0.833 | 4.3–8.3 |
| bcp | 4 | 0.7 (0.51) | 10642 | 3.9 | 6.1 / 28.0 | 8.3 [8.1–8.5] | 19.9 [18.2–22.1] | 13.2–23.4 | 97.8 / 99.9 / 100.0 | 1.00 / 1.00 | 0.933 / 0.833 | 6.5–9.1 |
| bcp | 4 | 0.8 (0.64) | 10629 | 4.2 | 8.4 / 45.4 | 9.9 [9.4–10.4] | 28.6 [25.3–33.6] | 22.8–31.7 | 92.6 / 99.1 / 100.0 | 1.00 / 1.00 | 0.933 / 0.833 | 6.9–13.2 |
| bcp | 4 | 0.9 (0.75) | 10648 | 4.3 | 10.9 / 66.8 | 12.7 [12.1–13.5] | 41.7 [36.4–49.7] | 30.9–53.9 | 82.0 / 97.2 / 99.8 | 1.00 / 1.00 | 0.933 / 0.833 | 8.1–15.3 |
| bcp | 8 | 0.3 (0.15) | 10614 | 2.4 | 5.0 / 15.2 | 7.6 [7.5–7.8] | 13.3 [13.0–13.8] | 12.0–15.8 | 99.9 / 100.0 / 100.0 | 1.00 / 1.00 | 0.932 / 0.827 | 5.7–7.7 |
| bcp | 8 | 0.5 (0.29) | 10606 | 2.9 | 6.3 / 24.8 | 9.1 [9.0–9.3] | 19.7 [18.7–20.4] | 16.6–22.8 | 98.3 / 100.0 / 100.0 | 1.00 / 1.00 | 0.932 / 0.828 | 4.2–9.2 |
| bcp | 8 | 0.7 (0.44) | 10604 | 3.4 | 8.2 / 52.1 | 12.2 [11.0–12.6] | 35.0 [31.9–39.7] | 9.2–49.2 | 88.2 / 98.3 / 100.0 | 1.00 / 1.00 | 0.932 / 0.827 | 3.5–9.1 |
| bcp | 8 | 0.8 (0.60) | 10612 | 4.0 | 12.0 / 75.8 | 15.6 [14.9–16.4] | 48.2 [42.9–54.7] | 37.1–70.4 | 76.4 / 95.5 / 99.5 | 1.00 / 1.00 | 0.932 / 0.827 | 8.1–12.0 |
| bcp | 8 | 0.9 (0.72) | 10629 | 4.2 | 16.8 / 126.8 | 21.9 [20.7–23.0] | 72.9 [63.2–91.3] | 57.0–114.3 | 58.8 / 87.1 / 97.8 | 1.00 / 1.00 | 0.932 / 0.827 | 8.2–16.8 |
| bcp | 16 † | 0.3 (0.15) | 5108 | 2.5 | 9.0 / 28.9 | 15.3 [15.1–15.6] | 25.1 [24.2–26.2] | 22.5–28.7 | 94.9 / 99.9 / 100.0 | 1.00 / 1.00 | 0.931 / 0.827 | 4.3–8.1 |
| bcp | 16 † | 0.5 (0.29) | 5114 | 2.8 | 11.0 / 54.7 | 17.3 [17.1–17.6] | 41.4 [38.8–43.7] | 20.4–55.7 | 78.2 / 97.4 / 99.9 | 1.00 / 1.00 | 0.931 / 0.826 | 4.3–12.1 |
| bcp | 16 † | 0.7 (0.56) | 5113 | 4.1 | 21.0 / 150.8 | 28.4 [27.0–30.3] | 95.1 [82.1–109.6] | 64.8–138.9 | 32.9 / 79.1 / 95.8 | 1.00 / 1.00 | 0.931 / 0.826 | 7.1–9.9 |
| bcp | 16 † | 0.8 (0.61) | 5105 | 4.0 | 21.5 / 148.1 | 29.2 [27.5–31.2] | 100.5 [89.6–112.3] | 70.2–141.1 | 34.4 / 75.6 / 95.0 | 1.00 / 1.00 | 0.932 / 0.826 | 6.9–12.3 |
| bcp | 16 † | 0.9 (0.74) | 5105 | 4.2 | 33.9 / 218.7 | 43.7 [40.9–47.8] | 150.8 [133.6–172.6] | 140.4–173.6 | 17.3 / 56.3 / 83.9 | 1.00 / 1.00 | 0.932 / 0.826 | 9.1–13.8 |

† w = 16 is a stress row: half the rounds, and beyond what the Mac may claim for round p95 (PLAN §4.4).

SLO attainment in full for w = 8 (share of rounds within the bound). The bounds PLAN names (2, 5, 10, 25 ms) are scaled to the service time: at about 3 ms per query, a w = 8 round on three workers cannot finish under three service times, so 50 and 100 ms are added.

| source | rounds | w | ρ | offered QPS | 2 ms | 5 ms | 10 ms | 25 ms | 50 ms | 100 ms | round p99 | task p50 | task p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trecrag | real | 8 | 0.3 | 173 | 0.0 | 7.7 | 81.8 | 99.6 | 100.0 | 100.0 | 20.2 | 8.3 | 14.6 |
| trecrag | real | 8 | 0.5 | 289 | 0.0 | 0.0 | 54.8 | 97.6 | 99.7 | 99.9 | 32.2 | 9.6 | 20.9 |
| trecrag | real | 8 | 0.7 | 405 | 0.0 | 0.0 | 12.2 | 78.6 | 95.3 | 98.9 | 103.7 | 14.7 | 48.7 |
| trecrag | real | 8 | 0.8 | 462 | 0.0 | 0.0 | 3.4 | 63.2 | 88.8 | 97.1 | 189.1 | 20.0 | 76.2 |
| trecrag | real | 8 | 0.9 | 520 | 0.0 | 0.0 | 0.8 | 49.3 | 79.8 | 94.4 | 316.3 | 25.2 | 109.2 |
| bcp | real | 8 | 0.3 | 173 | 0.0 | 0.4 | 85.5 | 99.9 | 100.0 | 100.0 | 18.0 | 7.6 | 13.3 |
| bcp | real | 8 | 0.5 | 289 | 0.0 | 0.0 | 60.7 | 98.3 | 100.0 | 100.0 | 28.6 | 9.1 | 19.7 |
| bcp | real | 8 | 0.7 | 405 | 0.0 | 10.8 | 36.2 | 88.2 | 98.3 | 100.0 | 57.7 | 12.2 | 35.0 |
| bcp | real | 8 | 0.8 | 462 | 0.0 | 0.0 | 10.3 | 76.4 | 95.5 | 99.5 | 80.2 | 15.6 | 48.2 |
| bcp | real | 8 | 0.9 | 520 | 0.0 | 0.0 | 2.1 | 58.8 | 87.1 | 97.8 | 132.8 | 21.9 | 72.9 |

Goodput at 99% attainment: the largest tested load at which at least 99% of rounds meet the bound (the grid is coarse: 173, 289, 405, 462, 520 QPS).

| source | rounds | w | 25 ms | 50 ms | 100 ms |
|---|---|---:|---|---|---|
| trecrag | real | 4 | 289 QPS (ρ 0.5) | 289 QPS (ρ 0.5) | 289 QPS (ρ 0.5) |
| trecrag | shuffled | 4 | 289 QPS (ρ 0.5) | 405 QPS (ρ 0.7) | 520 QPS (ρ 0.9) |
| trecrag | real | 8 | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) | 289 QPS (ρ 0.5) |
| trecrag | shuffled | 8 | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) | 405 QPS (ρ 0.7) |
| trecrag | real | 16 | none (< 99% at ρ 0.3) | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) |
| trecrag | shuffled | 16 | none (< 99% at ρ 0.3) | none (< 99% at ρ 0.3) | none (< 99% at ρ 0.3) |
| bcp | real | 4 | 289 QPS (ρ 0.5) | 462 QPS (ρ 0.8) | 520 QPS (ρ 0.9) |
| bcp | shuffled | 4 | 289 QPS (ρ 0.5) | 405 QPS (ρ 0.7) | 405 QPS (ρ 0.7) |
| bcp | real | 8 | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) | 462 QPS (ρ 0.8) |
| bcp | shuffled | 8 | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) | 462 QPS (ρ 0.8) |
| bcp | real | 16 | none (< 99% at ρ 0.3) | 173 QPS (ρ 0.3) | 289 QPS (ρ 0.5) |
| bcp | shuffled | 16 | none (< 99% at ρ 0.3) | none (< 99% at ρ 0.3) | none (< 99% at ρ 0.3) |

![Round p95 vs load](results/e3/round_p95_vs_rho.png)

- **The round, not the query, is what degrades.** At ρ = 0.5 and w = 8 a query takes 3.0 ms on a worker, the median round takes 9 to 10 ms (the ⌈8/3⌉ = 3 service-time floor), and round p95 is 20 to 21 ms. At ρ = 0.8 round p95 is 48 to 76 ms and at ρ = 0.9 it is 73 to 109 ms, 17 to 25 service times.
- **A 25 ms round SLO holds for 99% of w = 8 rounds only at ρ = 0.3** (173 QPS on three cores); 50 ms holds to ρ = 0.5; 100 ms to ρ = 0.5 (TREC RAG) or 0.8 (BrowseComp-Plus). At w = 16 no tested load meets 25 ms.
- **Measured ÷ simulated is 1.00 to 1.02 everywhere.** Given the service times the workers recorded, an ideal three-server queue reproduces the round latencies. The harness adds nothing measurable at these service times; whatever is wrong is inside the service times (attribution, below).
- **Nominal ρ overstates utilisation**: ρ = 0.9 is 0.72 to 0.80 of worker time, because queries are served faster under partial load (2.4–2.9 ms at ρ = 0.3, 4.2–4.5 ms at ρ = 0.9) than in the closed-loop run that defines saturation (5.2 ms).
- **The two rows that stand out are machine stalls, not the workload**: TREC RAG at w = 4, ρ = 0.7 (query p99 928 ms, p95 interval [25, 715]) is one seed of five (round p95 933 ms), the first run after a three-minute pause of the driver, with 79 services over 20 ms and one of 256 ms; the other four seeds have round p95 15 to 33 ms. The ρ = 0.8 and 0.9 rows beside it each contain one slow seed too (158 and 353 ms against 26 to 51 and 34 to 86). They are left in, since nothing but the outcome identifies them, and they are why the goodput rows for TREC RAG w = 4 stop at ρ = 0.5.
- **Quality differs by source, not by load**: recall@50 0.972 on the TREC RAG sub-queries, 0.932 on BrowseComp-Plus (Robustness-0.9 0.975 and 0.827), against 0.957 on dev. The second set is further from MS MARCO.

![Round-latency CCDFs](results/e3/ccdf_w8.png)

#### Real rounds vs shuffled controls

The control keeps the same sub-queries and randomises which round each belongs to. In E2b real rounds share 49 to 57% of their probed lists at w = 8 against 12 to 33% for the controls (nprobe 16 to 64). The baseline engine does nothing with that overlap, so this table asks whether overlap changes latency by itself (cache reuse between sibling scans). Each real run and its control ran back to back; "per-seed Δ%" is shuffled ÷ real − 1 for round p95 over those five adjacent pairs.

| source | w | ρ | service p50 real / shuffled | round p50 real | shuffled | Δ% | round p95 real [CI] | shuffled [CI] | Δ% | per-seed Δ% of p95 (5 adjacent pairs): median, range | seeds with shuffled slower | query p99 real | shuffled | recall@50 real / shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trecrag | 4 | 0.3 | 2.92 / 2.93 | 5.8 | 5.9 | +0.1 | 9.2 [8.8–9.7] | 9.0 [8.7–9.2] | -2.3 | -2, -18 to +10 | 2 / 5 | 11.7 | 10.9 | 0.973 / 0.973 |
| trecrag | 4 | 0.5 | 3.11 / 3.02 | 6.6 | 6.0 | -7.9 | 12.1 [11.4–12.6] | 10.2 [9.6–10.6] | -16.1 | -1, -41 to +3 | 2 / 5 | 15.6 | 13.2 | 0.973 / 0.973 |
| trecrag | 4 | 0.7 | 4.18 / 4.13 | 9.0 | 8.8 | -2.7 | 68.2 [25.0–714.8] | 23.1 [20.9–26.5] | -66.1 | -7, -97 to +1 | 2 / 5 | 928.2 | 37.8 | 0.973 / 0.973 |
| trecrag | 4 | 0.8 | 4.39 / 4.35 | 11.8 | 10.5 | -11.3 | 65.6 [35.6–125.6] | 41.3 [33.2–53.0] | -37.1 | -21, -82 to +65 | 1 / 5 | 156.1 | 71.5 | 0.973 / 0.973 |
| trecrag | 4 | 0.9 | 4.49 / 4.48 | 16.3 | 15.5 | -4.6 | 133.3 [57.4–264.6] | 55.3 [46.4–65.1] | -58.5 | -3, -86 to +25 | 2 / 5 | 351.8 | 90.9 | 0.973 / 0.973 |
| trecrag | 8 | 0.3 | 2.58 / 2.68 | 8.3 | 8.8 | +5.6 | 14.6 [14.1–15.4] | 14.7 [14.1–15.2] | +0.1 | +5, -19 to +34 | 4 / 5 | 17.0 | 16.7 | 0.972 / 0.972 |
| trecrag | 8 | 0.5 | 3.02 / 3.04 | 9.6 | 9.8 | +1.6 | 20.9 [19.9–22.3] | 21.6 [20.4–23.0] | +3.4 | +9, -24 to +19 | 4 / 5 | 28.5 | 28.6 | 0.972 / 0.972 |
| trecrag | 8 | 0.7 | 4.11 / 4.13 | 14.7 | 14.8 | +0.8 | 48.7 [42.3–60.3] | 45.1 [40.9–51.8] | -7.4 | +2, -38 to +7 | 3 / 5 | 97.1 | 71.0 | 0.972 / 0.972 |
| trecrag | 8 | 0.8 | 4.30 / 4.35 | 20.0 | 20.5 | +2.4 | 76.2 [60.1–103.1] | 75.2 [62.8–93.2] | -1.3 | +3, -33 to +39 | 4 / 5 | 182.1 | 130.7 | 0.972 / 0.972 |
| trecrag | 8 | 0.9 | 4.35 / 4.41 | 25.2 | 27.6 | +9.3 | 109.2 [82.0–205.6] | 266.5 [134.7–360.6] | +144.1 | +5, -5 to +55 | 4 / 5 | 309.9 | 445.2 | 0.972 / 0.972 |
| trecrag | 16 | 0.5 | 2.93 / 3.00 | 17.9 | 18.7 | +4.3 | 44.8 [42.1–47.5] | 50.6 [46.1–55.8] | +12.9 | +4, -1 to +30 | 4 / 5 | 56.7 | 70.8 | 0.971 / 0.971 |
| trecrag | 16 | 0.8 | 4.16 / 4.27 | 32.1 | 34.8 | +8.6 | 111.7 [98.7–138.8] | 126.1 [107.4–145.0] | +12.9 | +4, -10 to +13 | 3 / 5 | 168.3 | 186.0 | 0.971 / 0.971 |
| bcp | 4 | 0.3 | 2.89 / 2.77 | 5.8 | 5.6 | -3.0 | 8.5 [8.3–8.6] | 7.9 [7.5–8.2] | -6.9 | -6, -26 to +0 | 1 / 5 | 10.3 | 9.2 | 0.933 / 0.933 |
| bcp | 4 | 0.5 | 2.90 / 2.96 | 5.8 | 6.0 | +3.4 | 9.8 [9.4–10.5] | 11.3 [10.4–11.9] | +14.7 | +3, -1 to +28 | 3 / 5 | 12.6 | 14.5 | 0.933 / 0.933 |
| bcp | 4 | 0.7 | 3.89 / 3.81 | 8.3 | 8.3 | -0.2 | 19.9 [18.2–22.1] | 21.4 [18.9–26.0] | +7.7 | +2, -3 to +99 | 3 / 5 | 28.0 | 46.5 | 0.933 / 0.933 |
| bcp | 4 | 0.8 | 4.17 / 4.20 | 9.9 | 10.4 | +6.0 | 28.6 [25.3–33.6] | 43.3 [31.4–73.5] | +51.5 | +0, -35 to +233 | 3 / 5 | 45.4 | 102.0 | 0.933 / 0.933 |
| bcp | 4 | 0.9 | 4.25 / 4.26 | 12.7 | 12.9 | +2.1 | 41.7 [36.4–49.7] | 43.1 [36.8–54.9] | +3.2 | +9, -17 to +16 | 4 / 5 | 66.8 | 75.3 | 0.933 / 0.933 |
| bcp | 8 | 0.3 | 2.41 / 2.57 | 7.6 | 8.3 | +9.0 | 13.3 [13.0–13.8] | 13.6 [13.2–14.0] | +2.0 | +1, -17 to +22 | 3 / 5 | 15.2 | 15.5 | 0.932 / 0.932 |
| bcp | 8 | 0.5 | 2.91 / 2.89 | 9.1 | 8.9 | -2.7 | 19.7 [18.7–20.4] | 18.2 [17.4–19.1] | -7.5 | -1, -27 to +6 | 2 / 5 | 24.8 | 23.3 | 0.932 / 0.932 |
| bcp | 8 | 0.7 | 3.37 / 3.76 | 12.2 | 12.8 | +4.4 | 35.0 [31.9–39.7] | 38.2 [34.5–42.1] | +9.4 | +6, -6 to +23 | 3 / 5 | 52.1 | 53.6 | 0.932 / 0.932 |
| bcp | 8 | 0.8 | 4.00 / 3.96 | 15.6 | 15.1 | -2.9 | 48.2 [42.9–54.7] | 47.3 [42.7–55.1] | -1.9 | +4, +0 to +19 | 5 / 5 | 75.8 | 88.7 | 0.932 / 0.932 |
| bcp | 8 | 0.9 | 4.16 / 4.18 | 21.9 | 21.8 | -0.3 | 72.9 [63.2–91.3] | 76.2 [66.1–94.5] | +4.4 | +7, -19 to +18 | 4 / 5 | 126.8 | 137.2 | 0.932 / 0.932 |
| bcp | 16 | 0.5 | 2.83 / 3.08 | 17.3 | 20.3 | +17.2 | 41.4 [38.8–43.7] | 46.4 [43.6–50.2] | +12.1 | +4, -4 to +60 | 4 / 5 | 54.7 | 63.0 | 0.931 / 0.931 |
| bcp | 16 | 0.8 | 4.04 / 4.17 | 29.2 | 33.1 | +13.3 | 100.5 [89.6–112.3] | 113.5 [99.7–136.0] | +12.9 | +9, +1 to +64 | 5 / 5 | 148.1 | 186.6 | 0.932 / 0.931 |

- **At w ≤ 8 there is no detectable difference.** The pooled Δ of round p95 changes sign from row to row, the paired medians run from −21% to +9%, and the control is slower in 59 of 100 pairs. The large pooled gaps (TREC RAG w = 4 at ρ ≥ 0.7, w = 8 at ρ = 0.9, BrowseComp-Plus w = 4 at ρ = 0.8) are single stalled seeds, visible as a per-seed range that reaches +65 to +233% or −97%.
- **At w = 16 the control is slower in all four cells** (pooled round p95 +12 to +13%, round p50 +4 to +17%, 16 of 20 pairs, median service time 2 to 9% higher). That is what sixteen siblings re-reading each other's lists would look like, but it is a stress row on the Mac, the effect is half the high-load A/A spread, and it is not claimed.
- **Consequence for T4 (burst-batched scan):** the baseline gains nothing from overlap at w ≤ 8, so any T4 gain will have to come from the batching itself, and the shuffled control is a valid no-gain reference at this noise level.

#### DeepResearchGym sessions at native width

Real sessions (w = 1 per step; `drg-samesec` merges steps logged in the same second, width 1 to 9), each round released when the previous one completes plus the recorded think time. **Think times are scaled by 0.001** (`--think-scale 0.001`): the recorded gaps have a median of 7 s and a mean of 25 s (whole seconds, up to 10 minutes), which become 7 ms and 25 ms, so a run finishes and the semi-open chaining is still exercised. Five seeds × the first 2,000 sessions of the file (6,640 rounds per seed); every seed replays the same sessions with different arrivals. Task latency is therefore mostly scaled think time and is not a claim about real agents.

| source | ρ | sessions | rounds | widths | query p50 | query p99 | round p50 [CI] | round p95 [CI] | round p99 | task p50 | task p95 | SLO % at 5 / 10 / 25 / 50 ms | measured ÷ simulated p50 / p95 | recall@50 / Robustness-0.9 | load avg |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drg | 0.3 | 9726 | 32175 | 1–1 | 2.5 | 4.5 | 2.5 [2.5–2.6] | 3.6 [3.4–3.9] | 4.5 | 6.6 | 311.7 | 99.5 / 100.0 / 100.0 / 100.0 | 1.00 / 1.00 | 0.934 / 0.820 | 7.3–8.5 |
| drg | 0.5 | 9568 | 31735 | 1–1 | 3.0 | 6.9 | 3.0 [2.9–3.0] | 4.8 [4.5–5.2] | 6.9 | 7.7 | 323.1 | 95.9 / 99.9 / 100.0 / 100.0 | 1.00 / 1.00 | 0.934 / 0.819 | 6.3–7.3 |
| drg | 0.7 | 9385 | 31263 | 1–1 | 3.9 | 13.1 | 3.9 [3.5–4.2] | 8.7 [7.6–10.2] | 13.1 | 10.8 | 331.7 | 78.4 / 96.9 / 100.0 / 100.0 | 1.00 / 1.01 | 0.934 / 0.818 | 5.8–8.3 |
| drg | 0.8 | 9276 | 30985 | 1–1 | 4.3 | 28.5 | 4.3 [4.1–4.5] | 14.0 [10.9–21.1] | 28.5 | 14.2 | 343.9 | 65.2 / 89.5 / 98.4 / 100.0 | 1.00 / 1.01 | 0.934 / 0.818 | 6.4–7.7 |
| drg | 0.9 | 9180 | 30712 | 1–1 | 5.7 | 48.9 | 5.7 [5.0–6.7] | 33.7 [19.3–43.9] | 48.9 | 23.3 | 381.0 | 43.5 / 73.4 / 92.6 / 99.2 | 1.00 / 1.00 | 0.934 / 0.818 | 6.4–7.6 |
| drg-samesec | 0.3 | 9726 | 28369 | 1–9 | 2.4 | 6.1 | 2.4 [2.4–2.5] | 3.5 [3.3–4.0] | 5.7 | 5.8 | 308.9 | 98.4 / 99.9 / 100.0 / 100.0 | 1.00 / 1.00 | 0.934 / 0.820 | 6.6–7.0 |
| drg-samesec | 0.5 | 9568 | 27964 | 1–9 | 3.0 | 9.5 | 3.0 [2.9–3.0] | 5.9 [5.3–6.6] | 9.2 | 7.5 | 321.8 | 91.9 / 99.3 / 100.0 / 100.0 | 1.00 / 1.00 | 0.934 / 0.819 | 6.0–7.7 |
| drg-samesec | 0.7 | 9385 | 27516 | 1–9 | 3.7 | 16.8 | 3.7 [3.5–4.0] | 10.4 [8.5–12.3] | 16.5 | 10.5 | 325.4 | 77.7 / 94.6 / 100.0 / 100.0 | 1.00 / 1.00 | 0.934 / 0.818 | 6.0–8.0 |
| drg-samesec | 0.8 | 9276 | 27269 | 1–9 | 4.4 | 29.9 | 4.3 [4.2–4.6] | 17.4 [12.9–22.0] | 29.2 | 14.4 | 342.1 | 61.9 / 86.0 / 98.3 / 100.0 | 1.00 / 1.01 | 0.934 / 0.818 | 6.3–7.5 |
| drg-samesec | 0.9 | 9180 | 27022 | 1–9 | 6.8 | 53.5 | 6.6 [5.7–7.9] | 39.1 [27.3–47.1] | 53.5 | 26.6 | 389.9 | 37.4 / 65.7 / 87.8 / 98.3 | 1.00 / 1.00 | 0.934 / 0.818 | 5.9–8.4 |

- At w = 1 a round is a query: round p95 is 3.6 ms at ρ = 0.3 and 14 ms at ρ = 0.8, about a quarter of the w = 8 burst rounds at the same load.
- Same-second merging (mean width 1.16) raises round p95 by 16 to 24% from ρ = 0.5 up and not at all at ρ = 0.3.
- recall@50 is 0.934 with Robustness-0.9 0.82: the DRG queries (another corpus) route as badly as BrowseComp-Plus.

#### Dispersed mode and the order-statistics check

The same w = 8 rounds, but every sub-query arrives on its own Poisson clock (the round's siblings land on other nodes); rounds are reassembled afterwards. If the eight responses are independent, the round's quantile q is the query's quantile q^(1/8).

| source | ρ | rounds | query p50 | query p99 | round p50 | round p95 [CI] | burst round p50 / p95 (same ρ) | round quantile | = query quantile | predicted q^(1/w) | measured | measured ÷ predicted | measured ÷ simulated p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| trecrag | 0.5 | 11905 | 3.0 | 5.2 | 3.6 | 5.7 [5.4–6.1] | 9.6 / 20.9 | p50 | p91.70 | 3.6 | 3.6 | 0.99 | 1.02 |
| trecrag | 0.5 | 11905 | 3.0 | 5.2 | 3.6 | 5.7 [5.4–6.1] | 9.6 / 20.9 | p95 | p99.36 | 5.7 | 5.7 | 0.99 | 1.02 |
| trecrag | 0.5 | 11905 | 3.0 | 5.2 | 3.6 | 5.7 [5.4–6.1] | 9.6 / 20.9 | p99 | p99.87 | 112.6 | 105.8 | 0.94 | 1.02 |
| trecrag | 0.8 | 11157 | 4.3 | 11.2 | 7.3 | 12.0 [11.7–12.1] | 20.0 / 76.2 | p50 | p91.70 | 7.3 | 7.3 | 0.99 | 1.00 |
| trecrag | 0.8 | 11157 | 4.3 | 11.2 | 7.3 | 12.0 [11.7–12.1] | 20.0 / 76.2 | p95 | p99.36 | 12.0 | 12.0 | 1.00 | 1.00 |
| trecrag | 0.8 | 11157 | 4.3 | 11.2 | 7.3 | 12.0 [11.7–12.1] | 20.0 / 76.2 | p99 | p99.87 | 14.6 | 14.6 | 1.00 | 1.00 |
| bcp | 0.5 | 11905 | 2.9 | 4.5 | 3.1 | 4.7 [4.7–4.8] | 9.1 / 19.7 | p50 | p91.70 | 3.2 | 3.1 | 0.99 | 1.00 |
| bcp | 0.5 | 11905 | 2.9 | 4.5 | 3.1 | 4.7 [4.7–4.8] | 9.1 / 19.7 | p95 | p99.36 | 4.7 | 4.7 | 1.00 | 1.00 |
| bcp | 0.5 | 11905 | 2.9 | 4.5 | 3.1 | 4.7 [4.7–4.8] | 9.1 / 19.7 | p99 | p99.87 | 5.7 | 5.7 | 1.00 | 1.00 |
| bcp | 0.8 | 11157 | 4.1 | 10.6 | 6.7 | 11.5 [11.1–12.1] | 15.6 / 48.2 | p50 | p91.70 | 6.7 | 6.7 | 1.00 | 1.01 |
| bcp | 0.8 | 11157 | 4.1 | 10.6 | 6.7 | 11.5 [11.1–12.1] | 15.6 / 48.2 | p95 | p99.36 | 11.6 | 11.5 | 1.00 | 1.01 |
| bcp | 0.8 | 11157 | 4.1 | 10.6 | 6.7 | 11.5 [11.1–12.1] | 15.6 / 48.2 | p99 | p99.87 | 93.9 | 91.5 | 0.97 | 1.01 |

- **The order-statistics rule holds: measured ÷ predicted is 0.94 to 1.01** at p50, p95 and p99 (the two p99 cells near 100 ms come from one stalled seed each, and the rule tracks them too).
- **Bursting costs 3.6 to 6.4× at round p95** at equal offered load: 20.9 against 5.7 ms and 76 against 12.0 ms (TREC RAG), 19.7 against 4.7 and 48 against 11.5 (BrowseComp-Plus). In dispersed mode the round p95 is the query p99.36, which is why PLAN treats the shard-level p99.9 as the number that matters at scale.

#### Tail attribution

For the slowest 0.1% of sub-queries of each pooled point: the excess of the response over the median response is split into queue wait, large work (the fitted cost of the codes it scanned above the median), rerank, and the residual of the service time after the fit; the query is classed by its largest part. **Page faults are not recorded on macOS** (PLAN's per-thread `getrusage` counter is Linux-only); a fault lands in the residual.

| run | sub-queries | tail (n) | tail threshold (ms) | queue wait | large work | rerank | unexplained | tail mean wait / service (ms) | all: mean wait / service | service fit: µs + ns/code (R²) | service residual p99 / max (ms) | service p50 with 0 / 1 / 2 other workers busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| subq-trecrag_real_w8_burst_r0.3 | 84912 | 85 | 28.3 | 96% | 0% | 4% | 0% | 33.0 / 7.0 | 3.0 / 2.6 | 333 + 2.06 (0.02) | 1.7 / 9.9 | 2.66 / 2.64 / 2.56 |
| subq-trecrag_real_w8_burst_r0.5 | 84848 | 85 | 94.4 | 98% | 0% | 1% | 1% | 112.0 / 10.7 | 5.0 / 3.2 | 377 + 2.55 (0.03) | 1.3 / 48.2 | 3.06 / 3.06 / 3.01 |
| subq-trecrag_real_w8_burst_r0.8 | 84896 | 85 | 276.8 | 100% | 0% | 0% | 0% | 284.8 / 5.4 | 19.7 / 4.3 | 533 + 3.42 (0.02) | 2.5 / 64.1 | 4.34 / 4.28 / 4.30 |
| subq-trecrag_real_w8_burst_r0.9 | 85032 | 86 | 452.8 | 100% | 0% | 0% | 0% | 464.3 / 5.8 | 31.2 / 4.4 | 757 + 3.27 (0.04) | 1.9 / 19.8 | 4.42 / 4.37 / 4.35 |
| subq-bcp_real_w8_burst_r0.3 | 84912 | 85 | 22.5 | 100% | 0% | 0% | 0% | 23.2 / 3.3 | 2.9 / 2.5 | 450 + 2.00 (0.04) | 1.5 / 9.8 | 2.51 / 2.53 / 2.39 |
| subq-bcp_real_w8_burst_r0.5 | 84848 | 85 | 39.3 | 100% | 0% | 0% | 0% | 41.8 / 4.2 | 4.4 / 3.0 | 512 + 2.42 (0.05) | 1.3 / 6.5 | 2.93 / 2.95 / 2.90 |
| subq-bcp_real_w8_burst_r0.8 | 84896 | 85 | 126.8 | 100% | 0% | 0% | 0% | 129.7 / 4.7 | 12.3 / 3.9 | 575 + 3.15 (0.05) | 1.4 / 19.8 | 3.86 / 3.71 / 4.01 |
| subq-bcp_real_w8_burst_r0.9 | 85032 | 86 | 218.7 | 100% | 0% | 0% | 0% | 225.2 / 4.8 | 20.3 / 4.1 | 668 + 3.31 (0.07) | 1.5 / 12.5 | 4.19 / 4.18 / 4.16 |
| subq-trecrag_real_w8_dispersed_r0.5 | 95240 | 96 | 141.0 | 100% | 0% | 0% | 0% | 216.1 / 11.4 | 0.3 / 3.0 | 597 + 2.21 (0.01) | 1.3 / 90.3 | 2.96 / 2.96 / 2.97 |
| subq-trecrag_real_w8_dispersed_r0.8 | 89256 | 90 | 14.8 | 100% | 0% | 0% | 0% | 12.1 / 4.4 | 0.8 / 4.0 | 545 + 3.14 (0.05) | 0.5 / 6.1 | 4.11 / 4.18 / 4.20 |
| drg_real_native_burst_r0.3 | 32175 | 33 | 6.3 | 73% | 0% | 0% | 27% | 2.4 / 5.0 | 0.0 / 2.6 | 140 + 2.38 (0.07) | 1.5 / 6.9 | 2.47 / 2.60 / 2.77 |
| drg_real_native_burst_r0.5 | 31735 | 32 | 9.4 | 97% | 0% | 0% | 3% | 5.9 / 4.3 | 0.1 / 3.2 | 100 + 2.94 (0.07) | 1.4 / 4.3 | 2.89 / 2.93 / 3.09 |
| drg_real_native_burst_r0.8 | 30985 | 31 | 40.4 | 100% | 0% | 0% | 0% | 37.9 / 5.6 | 2.0 / 3.9 | 200 + 3.55 (0.08) | 1.5 / 15.5 | 3.51 / 3.67 / 4.10 |
| null_w8_burst_r0.5@a | 164560 | 165 | 1.6 | 98% | 0% | 0% | 2% | 1.6 / 0.1 | 0.2 / 0.1 | – | 0.0 / 3.2 | 0.10 / 0.10 / 0.10 |
| null_w8_burst_r0.8@a | 263408 | 264 | 3.7 | 100% | 0% | 0% | 0% | 3.7 / 0.1 | 0.6 / 0.1 | – | 0.0 / 3.9 | 0.10 / 0.10 / 0.10 |

- **Queue wait is the largest part for 96 to 100% of the tail queries in burst mode.** The slowest 0.1% waited 23 to 464 ms and were then served in 3 to 11 ms.
- **Large work explains nothing, by construction.** With fixed nprobe on capped lists the codes scanned vary by 7% (p99 ÷ p50), and service time regressed on codes scanned has R² of 0.01 to 0.08. No tail query is classed as large work, and rerank appears in two rows (4% and 1%). The one row with a real share of unexplained service time is DRG at ρ = 0.3 (27%), where there is almost no queue to wait in.
- **What a worker's time depends on is the load level, not its neighbours.** Median service time is the same whether 0, 1 or 2 other workers are busy at dequeue (3.06 / 3.06 / 3.01 ms at ρ = 0.5), but it rises with ρ: 2.6 → 3.0 → 4.1 → 4.3 → 4.4 ms from ρ = 0.3 to 0.9, and 5.2 ms closed-loop. That points at how the machine paces its performance cores under sustained duty (frequency or thermal management, lid closed), not at memory-bandwidth contention between scans; B5 reached the same conclusion from the thread-scaling controls. Linux with pinned cores has to confirm it.
- **The service residual itself is small at p99 (0.5 to 2.5 ms) with rare large outliers (4 to 90 ms)**: preemption or stalls, a handful per 85k queries.

"Queue wait" is the mechanism, not the cause, so the same arrivals were replayed through the ideal queue with the service times altered (w = 8, single-round tasks, so arrivals do not depend on the server):

| source | ρ | measured round p50 / p95 / query p99 | replay, recorded service | replay, work-only service (fit on codes scanned) | replay, service scaled to its ρ = 0.3 median |
|---|---:|---:|---:|---:|---:|
| trecrag | 0.5 | 9.6 / 20.9 / 28.5 | 9.6 / 20.8 / 28.5 | 9.7 / 19.0 / 24.1 | 8.0 / 16.8 / 21.7 |
| trecrag | 0.7 | 14.7 / 48.7 / 97.1 | 14.6 / 48.6 / 96.7 | 14.5 / 37.9 / 47.3 | 8.2 / 18.2 / 24.2 |
| trecrag | 0.8 | 20.0 / 76.2 / 182.1 | 20.0 / 76.2 / 181.9 | 20.5 / 56.0 / 78.2 | 8.3 / 19.6 / 25.8 |
| trecrag | 0.9 | 25.2 / 109.2 / 309.9 | 25.2 / 108.9 / 309.7 | 25.2 / 81.0 / 123.8 | 8.7 / 21.0 / 27.4 |
| bcp | 0.5 | 9.1 / 19.7 / 24.8 | 9.1 / 19.7 / 24.8 | 9.3 / 17.9 / 21.9 | 7.4 / 15.1 / 18.4 |
| bcp | 0.7 | 12.2 / 35.0 / 52.1 | 12.2 / 34.8 / 51.8 | 10.3 / 25.1 / 31.0 | 8.0 / 18.4 / 24.5 |
| bcp | 0.8 | 15.6 / 48.2 / 75.8 | 15.6 / 48.2 / 75.6 | 16.0 / 42.2 / 55.2 | 7.7 / 16.3 / 20.6 |
| bcp | 0.9 | 21.9 / 72.9 / 126.8 | 21.8 / 72.9 / 126.7 | 22.0 / 64.6 / 95.7 | 7.9 / 18.0 / 22.7 |

- **Removing the load-dependent slowdown removes most of the tail.** If queries at ρ = 0.8 were served as fast as at ρ = 0.3 (same shape, median scaled), round p95 would be 16 to 20 ms instead of 48 to 76 and query p99 21 to 26 ms instead of 76 to 182.
- **Removing service-time variation alone** (every query costs what its codes predict at that load) takes 9 to 28% off round p95 and 12 to 60% off query p99.
- So the baseline tail on this machine is, in order: bursts queueing on three workers; service time that grows by half as load grows; rare stalls. Not the work per query, which is flat.

![Null engine and DRG CCDFs](results/e3/ccdf_null_drg.png)

#### Offline FAISS comparison

FAISS 1.16.1 (`faiss-cpu` wheel, NEON), same 8,841,823 256-d vectors (inner product on unit vectors, streamed from the f16 file), **same list count (2,200; spherical k-means on 563,200 sampled rows, 20 iterations, one set of centroids for all three indexes), same queries (dev-small, 6,980), same truth, one thread** (`faiss.omp_set_num_threads(1)`), swept over nprobe and the refine factor k′/50, with onebit's `bench index` run right after FAISS at each nprobe. Three passes over the main grid, two over the extra points (nprobe 192, 384; k′ 4,000).

| | tier-1 bytes per vector | refine store | build (8.8M) |
|---|---|---|---|
| onebit | 32 B code + 2 B α′ + 4 B id = 38 B | 6-bit residual, 196 B | 270 s, 10 threads (B5); balanced lists, largest 4,823 |
| FAISS IVF-RaBitQ, and its fast-scan variant | 40 B (32 B code + 8 B factors) + 8 B id | `IndexRefine` over SQ6, 192 B | k-means 42 s + add 38–41 s, 8 threads; unbalanced lists, largest 13,741 |
| FAISS IVF-PQ64x4 fast-scan | 32 B + 8 B id | SQ6, 192 B (and one row with SQ8, 256 B) | add 46 s |

Recall@50 against the exact 256-d truth (strict) @ QPS per core. The machine changed speed by about 2× between passes (onebit's median and best differ by that much below), so each cell shows the **best pass**; FAISS cells show one query per call / all queries in batched calls of 2,000.

| nprobe | k′ | onebit: recall@50 @ QPS/core (best pass) | onebit median of passes | onebit in B5 | FAISS IVF-PQ64x4 fast-scan + SQ6: recall @ QPS one-per-call / batched | FAISS IVF-RaBitQ fast-scan + SQ6 | FAISS IVF-RaBitQ fast-scan + SQ8 (more bytes) | FAISS IVF-RaBitQ (no fast-scan) + SQ6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1000 | 0.7749 @ 5853 | 3211 | 3732 | 0.7732 @ 1438 / 1838 | 0.7814 @ 880 / 921 | 0.7919 @ 878 / 971 | 0.7814 @ 399 / 412 |
| 32 | 1000 | 0.8376 @ 4018 | 2129 | 2356 | 0.8240 @ 2249 / 2909 | 0.8345 @ 1265 / 1347 | 0.8467 @ 1309 / 1310 | 0.8344 @ 390 / 404 |
| 64 | 1000 | 0.8872 @ 2464 | 1273 | 1737 | 0.8644 @ 1603 / 2069 | 0.8760 @ 860 / 899 | 0.8901 @ 878 / 882 | 0.8759 @ 207 / 214 |
| 64 | 2000 | 0.8909 @ 2212 | 1144 | – | 0.8778 @ 1202 / 1429 | 0.8831 @ 625 / 650 | 0.8981 @ 646 / 674 | 0.8831 @ 196 / 202 |
| 128 | 1000 | 0.9240 @ 1388 | 730 | 890 | 0.8935 @ 1035 / 1344 | 0.9061 @ 539 / 545 | 0.9220 @ 536 / 535 | 0.9061 @ 108 / 110 |
| 128 | 2000 | 0.9284 @ 1246 | 673 | – | 0.9086 @ 831 / 1022 | 0.9143 @ 430 / 432 | 0.9315 @ 432 / 432 | 0.9143 @ 105 / 107 |
| 192 | 2000 | 0.9452 @ 843 | 777 | 551 | 0.9222 @ 636 / 813 | 0.9280 @ 307 / 327 | 0.9462 @ 309 / 338 | – |
| 256 | 1000 | 0.9499 @ 680 | 637 | 471 | 0.9138 @ 626 / 824 | 0.9266 @ 284 / 301 | 0.9440 @ 287 / 303 | – |
| 256 | 2000 | 0.9547 @ 642 | 602 | 392 | 0.9299 @ 549 / 694 | 0.9358 @ 253 / 267 | 0.9548 @ 245 / 270 | – |
| 256 | 4000 | 0.9566 @ 608 | 550 | – | 0.9380 @ 438 / 528 | 0.9405 @ 205 / 204 | 0.9604 @ 221 / 218 | – |
| 384 | 2000 | 0.9647 @ 440 | 387 | 279 | 0.9382 @ 411 / 517 | 0.9442 @ 178 / 197 | 0.9639 @ 187 / 200 | – |
| 384 | 4000 | 0.9667 @ 405 | 361 | – | 0.9466 @ 287 / 410 | 0.9489 @ 170 / 161 | 0.9698 @ 157 / 160 | – |
| 512 | 2000 | 0.9700 @ 372 | 350 | 230 | 0.9421 @ 333 / 424 | 0.9480 @ 160 / 158 | 0.9683 @ 162 / 158 | – |
| 512 | 4000 | 0.9720 @ 340 | 322 | – | 0.9506 @ 285 / 351 | 0.9529 @ 138 / 134 | 0.9744 @ 137 / 131 | – |

Fastest configuration of each engine reaching a recall level (best pass; FAISS is given the better of its two call modes). The last column is the same-pass ratio: in each pass that measured onebit's pick, that measurement over the fastest equal-bytes FAISS measurement of the same pass that reaches the level.

| recall@50 ≥ | onebit | ivf_pq_fs | ivf_rabitq_fs | ivf_rabitq_fs+sq8 | ivf_rabitq | onebit ÷ best FAISS at equal bytes, same pass |
|---:|---|---|---|---|---|---|
| 0.75 | **6599** (nprobe 16, k′ 500; recall 0.7691) | **4042** (nprobe 32, k′ 500; recall 0.8004) | **1702** (nprobe 32, k′ 500; recall 0.8229) | **1310** (nprobe 32, k′ 1000; recall 0.8467) | **412** (nprobe 16, k′ 1000; recall 0.7814) | 1.4× (1.1–1.6; 3 passes) |
| 0.80 | **4287** (nprobe 32, k′ 500; recall 0.8298) | **4042** (nprobe 32, k′ 500; recall 0.8004) | **1702** (nprobe 32, k′ 500; recall 0.8229) | **1310** (nprobe 32, k′ 1000; recall 0.8467) | **404** (nprobe 32, k′ 1000; recall 0.8344) | 1.1× (1.1–1.1; 3 passes) |
| 0.85 | **2611** (nprobe 64, k′ 500; recall 0.8777) | **2069** (nprobe 64, k′ 1000; recall 0.8644) | **1070** (nprobe 64, k′ 500; recall 0.8619) | **934** (nprobe 32, k′ 2000; recall 0.8528) | **214** (nprobe 64, k′ 1000; recall 0.8759) | 1.3× (1.2–1.3; 3 passes) |
| 0.90 | **1451** (nprobe 128, k′ 500; recall 0.9133) | **1023** (nprobe 192, k′ 1000; recall 0.9064) | **545** (nprobe 128, k′ 1000; recall 0.9061) | **536** (nprobe 128, k′ 1000; recall 0.9220) | **110** (nprobe 128, k′ 1000; recall 0.9061) | 1.4× (1.3–1.5; 3 passes) |
| 0.92 | **1388** (nprobe 128, k′ 1000; recall 0.9240) | **813** (nprobe 192, k′ 2000; recall 0.9222) | **327** (nprobe 192, k′ 2000; recall 0.9280) | **536** (nprobe 128, k′ 1000; recall 0.9220) | not reached | – |
| 0.93 | **932** (nprobe 192, k′ 1000; recall 0.9406) | **528** (nprobe 256, k′ 4000; recall 0.9380) | **267** (nprobe 256, k′ 2000; recall 0.9358) | **432** (nprobe 128, k′ 2000; recall 0.9315) | not reached | 1.7× (1.7–1.8; 2 passes) |
| 0.94 | **932** (nprobe 192, k′ 1000; recall 0.9406) | **424** (nprobe 512, k′ 2000; recall 0.9421) | **205** (nprobe 256, k′ 4000; recall 0.9405) | **338** (nprobe 192, k′ 2000; recall 0.9462) | not reached | 2.2× (2.1–2.3; 2 passes) |
| 0.95 | **642** (nprobe 256, k′ 2000; recall 0.9547) | **351** (nprobe 512, k′ 4000; recall 0.9506) | **138** (nprobe 512, k′ 4000; recall 0.9529) | **270** (nprobe 256, k′ 2000; recall 0.9548) | not reached | – |

![onebit vs FAISS](results/e3/faiss_vs_onebit.png)

- **At equal bytes onebit is ahead at every recall level measured, by a margin that grows with recall**: 1.1 to 1.4× over the best FAISS variant (IVF-PQ fast-scan with SQ6 refine, batched calls) from recall 0.75 to 0.90, 1.7 to 2.2× at 0.93 to 0.94, and 1.8× at 0.95 (642 against 351 QPS; best pass against best pass, since no pass measured both points).
- **Against the like-for-like method, FAISS IVF-RaBitQ fast-scan, onebit is 2.4 to 4.7× faster** (0.95: 642 against 138 QPS). Two reasons show in the table: FAISS needs nprobe 512 and k′ 4,000 to reach 0.95 with a 6-bit refine store where onebit needs 256 and 2,000, and going from no refine to k′ = 2,000 costs FAISS 0.25 to 0.45 µs per candidate (a larger result heap in the scan plus `IndexRefine`) against 0.05 µs for onebit's rerank.
- **Where FAISS wins:**
  - **Build time**: under 2 minutes for one index and its refine store on 8 threads (sample 12 s, k-means 42 s, add about 45 s) against 4.5 minutes on 10 (onebit's scoring pass and capacity-constrained assignment).
  - **Recall per probe at small nprobe**: at nprobe 16 FAISS IVF-RaBitQ + SQ6 has 0.781 against onebit's 0.775 (unbalanced lists route slightly better there, as B5's slack sweep found); from nprobe 32 up onebit is ahead (0.887 vs 0.876 at 64; 0.955 vs 0.936 at 256).
  - **Batched calls**: FAISS IVF-PQ fast-scan gains 20 to 30% when handed 2,000 queries at once (1,603 → 2,069 QPS at nprobe 64; IVF-RaBitQ fast-scan about 5%); onebit has no batched path. The ratios above already give FAISS this.
  - **With 64 more bytes per vector** (SQ8 refine, 256 B) FAISS IVF-RaBitQ matches onebit's recall at equal nprobe and k′ (0.9548 vs 0.9547 at 256 / 2,000), at about 0.4 of onebit's speed.
- **A FAISS defect found on the way:** `IndexIVFRaBitQFastScan.search` returns wrong neighbours for the queries beyond nq × nprobe = 2²¹ in one call (6,980 queries at nprobe 512: recall@50 0.37 instead of 0.60 without refine). Batches are cut to 2,000 queries, and the nprobe 512 rows were measured again that way.
- **Caveats on fairness.** FAISS was tuned over nprobe, k′, two refine widths and both call modes, not over `qb`, PQ training or its many implementation switches; its fast-scan kernels are written for AVX2/AVX-512 and run here through a NEON translation layer, so the x86 comparison (P2) may differ; `IndexRefine` with a 6-bit scalar quantiser is a generic path, not FAISS's best foot. onebit's numbers are 1.4 to 1.6× higher than in B5 at the same recall (642 against 392 QPS at the default) because the machine was in a faster state, which is the same reason only same-pass or best-pass comparisons are quoted.

#### Findings

1. **The harness is not the tail.** A 100 µs null engine comes within 2 to 9% of an ideal queue with an A/A spread of about 1% at round p50 and p95, and with the real engine measured ÷ simulated is 1.00 to 1.02 at every point. One null run in sixteen and a few of the coded seeds caught a machine stall; the block bootstrap now shows those as wide intervals instead of hiding them.
2. **Fan-out on one node is expensive before any tail effect**: w = 8 bursts on three workers put the median round at three service times and round p95 at 20 ms for a 3 ms query at half load; the same rounds dispersed have round p95 of 5 to 6 ms, and the q^(1/w) rule predicts those within 6%. A 25 ms round SLO at 99% holds only up to ρ = 0.3.
3. **The baseline tail is queueing plus a service time that grows with load, not heavy queries.** Work per query is flat (R² ≤ 0.08 against codes scanned); 96 to 100% of the slowest 0.1% are queue wait; service time grows 1.5× from ρ = 0.3 to 0.9 on this machine and that growth accounts for most of round p95 at high load. T1 (admission) and T2/T3 (less work per query) attack the first two; pinned Linux has to say how much of the third is the laptop.
4. **Probed-list overlap does not help or hurt the baseline at w ≤ 8**: real rounds and shuffled controls are indistinguishable within the noise. At w = 16 real rounds are about 12% faster at p95 in all four cells, which is suggestive and unclaimed.
5. **onebit beats FAISS at equal bytes on this machine**, 1.1 to 1.4× over IVF-PQ fast-scan below recall 0.90 and about 2× from 0.93, 2.4 to 4.7× over IVF-RaBitQ fast-scan; FAISS builds faster, batches, and routes slightly better at very small nprobe.
6. **The Mac was not a clean instrument today, and the write-up says how.** Lid closed, DarkWake, maintenance daemons, six sleeps, a 1.4 to 2× swing in speed across the day, and a 29% session-to-session spread at ρ = 0.8. The tables are a baseline for *interleaved* comparisons on this laptop and a rehearsal of the Linux protocol; they are not publishable absolute latencies.

#### Base gate (PLAN §5)

The gate is "B1–B5 and E1–E3 done". **Passed, with caveats.**

- **Done:** B0–B5 (B5 decided the default and reported the missed throughput target); E1 (harness built, and now characterised: tail within 2–9% of ideal, A/A spread known); E2 (four workload sources, overlap on the real index); E3 (this section: full metrics table with quality in every row, CCDFs, attribution table, offline FAISS curve).
- **Caveat 1, machine state:** the E3 latencies were taken with the lid closed and are provisional in absolute terms. Repeating `scripts/e3_runs.py all` once with the machine awake (about 5 hours, $0) would replace them; nothing downstream depends on their absolute values, since T1–T3 exits are relative and P2 produces the published numbers.
- **Caveat 2, noise floor:** T-milestone gains measured on the Mac at ρ ≥ 0.7 must be interleaved with their baseline and exceed the per-seed spread; a gain under about 30% at ρ = 0.8 from separate sessions is not a result.
- **Caveat 3, carried from B5:** the binding throughput target (1,500 QPS/core at recall@50 ≥ 0.95) is missed (about 300 to 700 depending on machine state). The gate does not require it; T2/T3 exist for it.
- **Caveat 4:** per-run summaries of this session were reconstructed from the CSVs (above).

#### What changed in the code

- `scripts/analyze_load.py`: block bootstrap over time (`--bootstrap block|iid`, `--block-secs`), pooling of seeds (`--pool`, `--aa-pool`), configurable SLOs (`--slo-ms`), worker utilisation, tail attribution with the service-time regression and service time by concurrency (`--tail-frac`). 21 tests in `scripts/test_analyze_load.py` (9 new: block grouping, agreement with the i.i.d. bootstrap on independent data, calibration under stalls, pooled runs, attribution with injected causes).
- New: `scripts/e3_runs.py` (the measurement plan; interleaved, resumable, repeats a run the machine slept through), `scripts/e3_report.py` (pooling, quality join, tables, counterfactual replays, plots), `scripts/faiss_compare.py` (build, interleaved sweep, report), `scripts/e3_fix_summaries.py` (the one-off repair described above).
- No Rust changes. docs/eval.md §6, §7 and §7a describe the analysis.

### T2: boundary replication

PLAN §2.3 item 4 and the T2 row of §5: store the vectors nearest a list border in a second list, so that either probe finds them. B5 found routing to be the bottleneck (0.97 of the true top-50 reachable at nprobe 256), which is what replication attacks. Design and maths: [docs/engine/ivf.md](docs/engine/ivf.md) §12; query side: [docs/engine/search.md](docs/engine/search.md) §7.1; format version 2: [docs/engine/index_format.md](docs/engine/index_format.md) §2a.

```sh
sh scripts/t2_build.sh            # beta 0.05 / 0.10 / 0.15 x closest / soar on the B5 default partition (--reuse-partition + --replicate)
sh scripts/t2_sweep.sh            # nprobe x k' on the baseline and every replicated index; top-50 per configuration
uv run scripts/t2_report.py       # results/t2/{builds,sweep,equal_recall,cheapest}.json + the tables below
uv run scripts/t2_oracle.py       # what a second list could buy at best (results/t2/oracle.json)
uv run scripts/t2_eval.py msmarco_n2200_s1.2_b6_r0.15_soar:192:2000 ...   # nDCG@10 / MRR@10, paired against the B5 default run
```

**How to read this section.** Everything here is recall, routing recall, codes scanned and duplicate counts: deterministic, and what T2 is judged on at this stage. **There are no latency numbers**: the machine was on battery and ran three sweeps at once. The latency A/B (round p95 at equal QPS, PLAN's second exit) is still to be run, interleaved and under `scripts/machine_guard.py`. Small summaries are in `results/t2/`; logs and run files under `results/raw/t2/` (not committed).

**The result in four lines**

1. **Within PLAN's budget (β ≤ 0.15) replication does not reduce the work at the quality target.** It reaches recall@50 ≥ 0.95 with fewer *probes* (192 to 212 lists instead of 220) but not with fewer *codes*: 0.4% to 3.1% **more** codes scanned than the unreplicated index, for 5 to 15% more hot memory. The first half of T2's exit ("fewer probes at equal recall") is met; the half that matters for the tail (less work per query) is not.
2. **Below the target it helps a little**: at recall@50 0.85 to 0.90 the best variant (β 0.15, SOAR) scans 5 to 7% fewer codes at equal recall. The gain shrinks to zero by recall 0.95.
3. **SOAR's second list beats the closest one everywhere**, by up to 3 points of codes at equal recall within the budget (1.5 to 3 at β ≥ 0.10), and decisively without one: at β = 1 SOAR reaches the target with **15% fewer codes** (755,525 vs 891,714) where the closest rule needs 3% more. That configuration costs 76 B/vector of hot memory against a cap of 45 and is reported as a measurement, not proposed.
4. **Why**: on this data a neighbour is missed almost regardless of how close its vector is to a list border, so "copy the border vectors" selects copies that are only about 1.8× as useful as copying a random vector, and a copy of a random vector is worth about what probing twice the lists is worth. The capacity bound then sends half of the copies to a worse list. Details under "Why it does not pay".

**A correction to B5 on the way.** B5 reported the cheapest configuration reaching 0.95 as nprobe 256 (1.04 M codes, 11.7% of the corpus). That was the next point of a coarse grid (128, 192, 256). With steps of 4 lists near the line, the same index reaches 0.9502 at **nprobe 220: 891,714 codes, 10.1% of the corpus**. All T2 comparisons use that finer baseline; against B5's figure every replicated variant would have looked 11 to 14% cheaper than it is.

#### Design, in short

- **Rule**: copy x into list j ≠ home when `s(x, ĉ_j) ≥ s(x, ĉ_home) − τ`; at most two lists per vector; at most ⌊β·N⌋ copies. τ is derived: the build ranks all vectors by their margin `s_home − s_second` and copies the smallest until the budget is spent; the realised τ is stored in the manifest. Vectors the capacity rule pushed out of their best list have negative margins and come first.
- **Capacity**: the home assignment is unchanged (cap ⌈slack·N/nlist⌉ = 4,823); copies fill lists up to `L_max = ⌈slack·(1+β)·N/nlist⌉` (5,064 / 5,306 / 5,547). A copy whose list is full goes to the vector's next candidate with room, or is skipped.
- **Second list**: (a) the closest, or (b) SOAR (arXiv 2404.00774): the candidate minimising `‖r′‖² + λ·⟨r′, r̂⟩²` with `r = x − ĉ_home`, `r′ = x − ĉ_j`, λ = 1, over the vector's top-8 centroids. Adapted to spherical routing by taking the residuals to the unit centroids, so that λ = 0 is exactly the closest rule. The same vectors are copied under both rules; only the destination differs.
- **Anchors are the means of the home members; copies do not count** (the decision PLAN left open). So centroids, home lists, anchors and all of tier 2 are byte-identical to the unreplicated index, the comparison below isolates the copies, and replication can be added to an existing index (`build-index --reuse-partition DIR --replicate β`: one scoring pass, no k-means). Each copy has its own tier-1 code and α′ against the anchor of the list it sits in. Tier 2 stays one record per vector, by id; `list_of` stays the home list.
- **Query side**: a vector can be a candidate twice. The scan keeps ⌈k′·(1+β)⌉ candidates, the rerank stage sorts them by id, keeps each id's best estimate and cuts to the best k′; exactly up to k′ distinct vectors are reranked (the gap B4's review found). No allocation. New stat: `duplicate_candidates`.
- **Format version 2**: `total_codes ≥ n`, a `replication` object in the manifest (β, rule, λ, copies, τ, skipped, caps). Version-1 indexes load unchanged: the baseline rows below are the B5 index read by the new code, and its nprobe 256 / k′ 2,000 run is identical to B5's, hit for hit.

#### Builds

On the B5 default partition (nlist 2,200, slack 1.2, 6-bit residual tier 2), via `--reuse-partition`: load the B5 index, score the top-8 centroids of every vector again, place the copies, encode, save, verify. One at a time; `--estimate` first.

| replication | copies (% of N) | τ realised | copies not in the closest second list | skipped (lists full) | mean \|cos(r, r′)\| | L_max | median / max list | hot B/vector | on disk | wall (score + select + encode + save + verify) | peak footprint (estimate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (B5) | 0 | | | | | 4,823 | 4,768 / 4,823 | 38.1 | 1.97 GiB | (B5: 270 s from scratch) | |
| β 0.05, closest | 442,091 (5.00) | -0.00265 | 289,229 (65%) | 36,295 | 0.674 | 5,064 | 4,950 / 5,064 | 40.1 | 1.98 GiB | 84 s | 2.88 GiB (1.98) |
| β 0.05, soar | 442,091 (5.00) | -0.00276 | 366,218 (83%) | 29,992 | 0.606 | 5,064 | 4,941 / 5,064 | 40.1 | 1.98 GiB | 100 s | 2.88 GiB (1.98) |
| β 0.1, closest | 884,182 (10.00) | +0.00241 | 439,360 (50%) | 31,885 | 0.680 | 5,306 | 5,181 / 5,306 | 41.9 | 2.00 GiB | 72 s | 2.64 GiB (2.00) |
| β 0.1, soar | 884,182 (10.00) | +0.00234 | 622,886 (70%) | 21,038 | 0.604 | 5,306 | 5,152 / 5,306 | 41.9 | 2.00 GiB | 85 s | 2.92 GiB (2.00) |
| β 0.15, closest | 1,326,273 (15.00) | +0.00521 | 490,787 (37%) | 53,611 | 0.683 | 5,547 | 5,402 / 5,547 | 43.8 | 2.01 GiB | 97 s | 2.95 GiB (2.02) |
| β 0.15, soar | 1,326,273 (15.00) | +0.00511 | 833,356 (63%) | 35,671 | 0.604 | 5,547 | 5,345 / 5,547 | 43.8 | 2.01 GiB | 92 s | 2.95 GiB (2.02) |
| β 1, closest | 8,772,102 (99.21) | +0.60750 | 1,278,625 (15%) | 69,721 | 0.690 | 9,646 | 9,473 / 9,646 | 75.8 | 2.28 GiB | 115 s | 3.44 GiB (2.28) |
| β 1, soar | 8,833,186 (99.90) | +0.60750 | 5,009,893 (57%) | 8,637 | 0.596 | 9,646 | 8,922 / 9,646 | 76.1 | 2.28 GiB | 300 s | 3.44 GiB (2.28) |

- **Build time.** 72 to 100 s per replicated index on the reused partition (scoring pass 67 to 93 s, placing the copies 0.4 to 2.7 s, encode 1.3 to 2.2 s, the rest save and verify). **From scratch** (`--nlist 2200 --replicate 0.10 --second-list soar`, k-means included): **150 s wall** (train 15 s, score 113 s, assign 2.7 s, copies 2.7 s, pack + encode 12 s, save 3 s), with the same fingerprint and the same eight array checksums as the reused-partition build. Replication adds a few seconds to a build; the times themselves are from a shared laptop and provisional (B5 measured 270 s for the unreplicated build on a busier day). The 300 s of the β = 1 SOAR build are 183 s of the serial placement loop reading rows while three sweeps had pushed the source file out of the page cache.
- **Hot memory: 40.1 / 41.9 / 43.8 B/vector** at β = 0.05 / 0.10 / 0.15 (tier 1 + ids + α′, block padding included), inside PLAN's ≤ 45 B with replication. Warm memory (tier 2 196 B, `list_of` 4 B) does not grow. β = 1 is 76 B.
- **Build memory**: peak footprint 2.6 to 3.1 GiB against an estimate of 2.0. The estimate counts the copies correctly (tested) but the gap to the measured footprint, 0.1 to 0.6 GiB in B5, is 0.6 to 1.1 GiB here; not investigated. It fits the 16 GB machine with room.
- **At β = 0.05 the whole budget goes to displaced vectors**: τ is negative (−0.0026), i.e. every copy is of a vector that is not in its best list (7.06% of the collection are), and not even all of those are served. Border vectors proper only get copies once β exceeds that 7%.
- **Capacity bites.** The median list is at the home cap, so most lists have exactly β·4,823 free slots, and the displaced vectors all want the lists that are full. Under the closest rule 37 to 65% of the copies are not in their closest second list, and 32 to 54 thousand vectors are skipped. Under SOAR the share "not closest" is higher by construction (it moves about half of the vectors on purpose).
- **SOAR lowers the mean |cos(r, r′)| from 0.68 to 0.60**, not to zero: both residuals contain the vector's own offset from the centroids.

#### Routing recall

Share of the true 256-d top-50 stored in a probed list (home list or the copy's list), computed in `bench index` from the probes of every query (it equals `scripts/routing_recall.py` on the baseline: 0.9696 at nprobe 256). 6,980 dev queries.

| replication | nprobe 32 | nprobe 64 | nprobe 96 | nprobe 128 | nprobe 160 | nprobe 192 | nprobe 224 | nprobe 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none (B5) | 0.8481 | 0.9007 | 0.9250 | 0.9408 | 0.9514 | 0.9591 | 0.9651 | 0.9696 |
| β 0.05, closest | 0.8537 | 0.9047 | 0.9281 | 0.9433 | 0.9536 | 0.9610 | 0.9667 | 0.9710 |
| β 0.05, soar | 0.8543 | 0.9051 | 0.9284 | 0.9435 | 0.9537 | 0.9611 | 0.9668 | 0.9711 |
| β 0.1, closest | 0.8580 | 0.9078 | 0.9305 | 0.9453 | 0.9553 | 0.9624 | 0.9681 | 0.9722 |
| β 0.1, soar | 0.8595 | 0.9090 | 0.9314 | 0.9461 | 0.9558 | 0.9629 | 0.9685 | 0.9726 |
| β 0.15, closest | 0.8622 | 0.9109 | 0.9330 | 0.9473 | 0.9569 | 0.9638 | 0.9693 | 0.9732 |
| β 0.15, soar | 0.8646 | 0.9127 | 0.9344 | 0.9485 | 0.9579 | 0.9647 | 0.9700 | 0.9739 |
| β 1, closest | 0.9036 | 0.9417 | 0.9582 | 0.9681 | 0.9747 | 0.9792 | 0.9828 | 0.9853 |
| β 1, soar | 0.9183 | 0.9523 | 0.9667 | 0.9751 | 0.9806 | 0.9844 | 0.9873 | 0.9893 |

- At equal nprobe routing recall rises by 0.1 to 1.7 points within the budget (most at small nprobe) and by 1.6 to 7.0 points at β = 1.
- Per query, the smallest nprobe that covers 95% of its true top-50 (`scripts/routing_recall.py`, which now reads copies and agrees with `bench` to the last digit): median 37 → 31 and 90th percentile 441 → 401 with β 0.10 SOAR. The hard queries stay hard.

#### recall@50 vs 256-d truth, strict, k′ = 2,000

| replication | nprobe 32 | nprobe 64 | nprobe 96 | nprobe 128 | nprobe 160 | nprobe 192 | nprobe 224 | nprobe 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none (B5) | 0.8405 | 0.8909 | 0.9137 | 0.9284 | 0.9382 | 0.9452 | 0.9508 | 0.9547 |
| β 0.05, closest | 0.8458 | 0.8946 | 0.9166 | 0.9307 | 0.9402 | 0.9470 | 0.9522 | 0.9560 |
| β 0.05, soar | 0.8463 | 0.8949 | 0.9168 | 0.9309 | 0.9404 | 0.9471 | 0.9523 | 0.9560 |
| β 0.1, closest | 0.8499 | 0.8975 | 0.9188 | 0.9325 | 0.9417 | 0.9482 | 0.9534 | 0.9570 |
| β 0.1, soar | 0.8513 | 0.8986 | 0.9196 | 0.9333 | 0.9423 | 0.9487 | 0.9538 | 0.9574 |
| β 0.15, closest | 0.8539 | 0.9004 | 0.9212 | 0.9344 | 0.9432 | 0.9495 | 0.9545 | 0.9580 |
| β 0.15, soar | 0.8562 | 0.9021 | 0.9224 | 0.9355 | 0.9440 | 0.9503 | 0.9551 | 0.9585 |
| β 1, closest | 0.8934 | 0.9295 | 0.9447 | 0.9539 | 0.9600 | 0.9641 | 0.9674 | 0.9697 |
| β 1, soar | 0.9071 | 0.9390 | 0.9524 | 0.9600 | 0.9650 | 0.9685 | 0.9710 | 0.9728 |

(k′ = 1,000 is 0.3 to 0.5 points lower in every cell and gives the same picture; both are in `results/t2/sweep.json`. Replication adds 0.1 to 1.6 points of recall at equal *nprobe* within the budget, most at small nprobe. It also adds 5 to 15% of codes at equal nprobe, which is the next table.)

#### Codes scanned at equal recall@50, vs the unreplicated index

For each replicated configuration: the codes the baseline needs to reach the same strict recall@50 (recall taken as linear in log codes between baseline grid points; k′ = 2,000), and how much of that the replicated index saves. Positive = replication scans fewer codes; negative = more. In brackets, the baseline nprobe that gives the same recall.

| replication | nprobe 32 | nprobe 64 | nprobe 96 | nprobe 128 | nprobe 160 | nprobe 192 | nprobe 224 | nprobe 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| β 0.05, closest | +2.2% (= baseline nprobe 34) | +1.4% (= baseline nprobe 68) | +0.5% (= baseline nprobe 101) | +0.1% (= baseline nprobe 135) | +0.2% (= baseline nprobe 168) | -0.4% (= baseline nprobe 201) | -0.2% (= baseline nprobe 235) | beyond grid |
| β 0.05, soar | +2.9% (= baseline nprobe 35) | +2.1% (= baseline nprobe 69) | +1.0% (= baseline nprobe 102) | +0.6% (= baseline nprobe 135) | +0.6% (= baseline nprobe 169) | -0.0% (= baseline nprobe 202) | +0.1% (= baseline nprobe 236) | beyond grid |
| β 0.1, closest | +2.9% (= baseline nprobe 36) | +1.8% (= baseline nprobe 72) | +0.0% (= baseline nprobe 106) | -0.7% (= baseline nprobe 140) | -0.8% (= baseline nprobe 175) | -1.9% (= baseline nprobe 208) | -1.2% (= baseline nprobe 244) | beyond grid |
| β 0.1, soar | +4.8% (= baseline nprobe 37) | +3.7% (= baseline nprobe 73) | +1.7% (= baseline nprobe 108) | +1.2% (= baseline nprobe 143) | +1.0% (= baseline nprobe 178) | -0.4% (= baseline nprobe 211) | +0.4% (= baseline nprobe 248) | beyond grid |
| β 0.15, closest | +3.7% (= baseline nprobe 38) | +2.2% (= baseline nprobe 76) | -0.1% (= baseline nprobe 111) | -1.1% (= baseline nprobe 146) | -1.5% (= baseline nprobe 182) | -2.9% (= baseline nprobe 216) | -2.0% (= baseline nprobe 254) | beyond grid |
| β 0.15, soar | +6.8% (= baseline nprobe 40) | +5.2% (= baseline nprobe 78) | +2.4% (= baseline nprobe 114) | +1.5% (= baseline nprobe 150) | +0.7% (= baseline nprobe 186) | -0.7% (= baseline nprobe 220) | beyond grid | beyond grid |
| β 1, closest | +3.3% (= baseline nprobe 67) | +1.4% (= baseline nprobe 131) | -2.1% (= baseline nprobe 189) | -3.6% (= baseline nprobe 249) | beyond grid | beyond grid | beyond grid | beyond grid |
| β 1, soar | +23.9% (= baseline nprobe 85) | +20.5% (= baseline nprobe 163) | +17.7% (= baseline nprobe 236) | beyond grid | beyond grid | beyond grid | beyond grid | beyond grid |

- **Within the budget the sign changes between recall 0.94 and 0.95.** SOAR at β 0.15 saves 6.8% at nprobe 32 (recall 0.856) and costs 0.7% at nprobe 192 (recall 0.950). The closest rule is 1.5 to 3 points worse at β ≥ 0.10 and turns negative from recall 0.92.
- **More budget helps SOAR and hurts closest** at high recall: each further closest copy is worth less than the code it costs.
- The same table at equal *routing* recall is within 0.4 points of this one (`results/t2/equal_recall.json`): the pipeline behind the routing behaves the same with and without copies.

#### Cheapest configuration reaching recall@50 ≥ 0.95

Strict, vs 256-d truth; least codes scanned, then least k′; nprobe in steps of 4 near the line for every index (k′ = 1,000 and 2,000).

| replication | nprobe | k′ | codes scanned (% of corpus) | vs baseline | routing | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | hot B/vector |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (B5) | 220 | 2000 | 891,714 (10.09) | +0.0% | 0.9645 | 0.9502 / 0.9522 | 0.886 | 0.483 | 38.1 |
| β 0.05, closest | 212 | 2000 | 904,501 (10.23) | +1.4% | 0.9647 | 0.9504 / 0.9523 | 0.888 | 0.475 | 40.1 |
| β 0.05, soar | 212 | 2000 | 904,192 (10.23) | +1.4% | 0.9648 | 0.9504 / 0.9524 | 0.889 | 0.475 | 40.1 |
| β 0.1, closest | 204 | 2000 | 913,591 (10.33) | +2.5% | 0.9646 | 0.9502 / 0.9522 | 0.887 | 0.464 | 41.9 |
| β 0.1, soar | 200 | 2000 | 895,127 (10.12) | +0.4% | 0.9644 | 0.9501 / 0.9520 | 0.888 | 0.465 | 41.9 |
| β 0.15, closest | 196 | 2000 | 919,551 (10.40) | +3.1% | 0.9646 | 0.9502 / 0.9522 | 0.886 | 0.465 | 43.8 |
| β 0.15, soar | 192 | 2000 | 899,951 (10.18) | +0.9% | 0.9647 | 0.9503 / 0.9522 | 0.886 | 0.464 | 43.8 |
| β 1, closest | 112 | 2000 | 915,646 (10.36) | +2.7% | 0.9642 | 0.9504 / 0.9523 | 0.889 | 0.445 | 75.8 |
| β 1, soar | 92 | 2000 | 755,525 (8.54) | -15.3% | 0.9653 | 0.9511 / 0.9530 | 0.891 | 0.434 | 76.1 |

- **Baseline: nprobe 220, 891,714 codes (10.09% of the corpus)**; B5's 1.04 M (12%) was grid resolution (above).
- **Best within the budget: β 0.10 SOAR at nprobe 200, +0.4% codes; β 0.15 SOAR at nprobe 192, +0.9%.** 9 to 13% fewer probes, the same work. The closest rule costs 1.4 to 3.1% more work. (Steps of 4 lists are steps of 1.8 to 2.1% in codes, so differences under 2% here are within the grid.)
- **Robustness-0.9 is unchanged (0.886 to 0.889) and the worst 1% is slightly worse (0.464 to 0.475 against 0.483)** at equal mean recall: replication moves recall from the hardest queries, which need many lists, to the average ones.
- **β = 1 SOAR: nprobe 92, 755,525 codes, −15.3%**, at twice the hot memory. β = 1 closest: +2.7%.

#### Detail at k′ = 2,000

Robustness-0.9 and worst 1% use the tolerant score (τ = 1e-4). "vs 768-d" is tolerant recall@50 against the exact 768-d truth (ceiling 0.8785). The full grid is in `results/t2/sweep.json`.

| replication | nprobe | codes scanned, mean (% of corpus) | codes p99 | routing | recall@10 | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | vs 768-d | duplicates / query (% of k′) | queries short of k′ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (B5) | 64 | 259,542 (2.94) | 295,387 | 0.9007 | 0.9080 | 0.8909 / 0.8929 | 0.716 | 0.183 | 0.8125 | 0.0 (0.0) | 0.00% |
| none (B5) | 128 | 518,859 (5.87) | 577,028 | 0.9408 | 0.9380 | 0.9284 / 0.9305 | 0.823 | 0.317 | 0.8403 | 0.0 (0.0) | 0.00% |
| none (B5) | 192 | 778,288 (8.80) | 853,265 | 0.9591 | 0.9512 | 0.9452 / 0.9472 | 0.872 | 0.436 | 0.8522 | 0.0 (0.0) | 0.00% |
| none (B5) | 256 | 1,037,927 (11.74) | 1,127,661 | 0.9696 | 0.9589 | 0.9547 / 0.9567 | 0.903 | 0.521 | 0.8590 | 0.0 (0.0) | 0.00% |
| β 0.1, soar | 64 | 286,677 (3.24) | 327,771 | 0.9090 | 0.9148 | 0.8986 / 0.9006 | 0.738 | 0.200 | 0.8181 | 70.0 (3.5) | 0.34% |
| β 0.1, soar | 128 | 573,032 (6.48) | 639,937 | 0.9461 | 0.9423 | 0.9333 / 0.9353 | 0.837 | 0.337 | 0.8437 | 79.0 (4.0) | 0.46% |
| β 0.1, soar | 192 | 859,425 (9.72) | 944,993 | 0.9629 | 0.9543 | 0.9487 / 0.9507 | 0.883 | 0.455 | 0.8546 | 83.2 (4.2) | 0.50% |
| β 0.1, soar | 256 | 1,145,975 (12.96) | 1,247,934 | 0.9726 | 0.9612 | 0.9574 / 0.9594 | 0.911 | 0.541 | 0.8608 | 85.6 (4.3) | 0.56% |
| β 0.15, closest | 64 | 300,531 (3.40) | 345,283 | 0.9109 | 0.9159 | 0.9004 / 0.9025 | 0.744 | 0.203 | 0.8194 | 117.9 (5.9) | 0.03% |
| β 0.15, closest | 128 | 600,676 (6.79) | 674,331 | 0.9473 | 0.9430 | 0.9344 / 0.9364 | 0.841 | 0.345 | 0.8444 | 128.3 (6.4) | 0.07% |
| β 0.15, closest | 192 | 900,804 (10.19) | 994,207 | 0.9638 | 0.9549 | 0.9495 / 0.9515 | 0.883 | 0.461 | 0.8551 | 132.9 (6.6) | 0.11% |
| β 0.15, closest | 256 | 1,201,086 (13.58) | 1,313,168 | 0.9732 | 0.9615 | 0.9580 / 0.9599 | 0.911 | 0.545 | 0.8612 | 135.6 (6.8) | 0.14% |
| β 0.15, soar | 64 | 300,248 (3.40) | 344,364 | 0.9127 | 0.9173 | 0.9021 / 0.9042 | 0.748 | 0.209 | 0.8207 | 106.2 (5.3) | 0.01% |
| β 0.15, soar | 128 | 600,106 (6.79) | 672,328 | 0.9485 | 0.9439 | 0.9355 / 0.9375 | 0.842 | 0.351 | 0.8452 | 119.1 (6.0) | 0.06% |
| β 0.15, soar | 192 | 899,951 (10.18) | 992,048 | 0.9647 | 0.9555 | 0.9503 / 0.9522 | 0.886 | 0.464 | 0.8556 | 124.9 (6.2) | 0.10% |
| β 0.15, soar | 256 | 1,199,944 (13.57) | 1,309,074 | 0.9739 | 0.9622 | 0.9585 / 0.9605 | 0.913 | 0.551 | 0.8617 | 128.3 (6.4) | 0.11% |
| β 1, soar | 64 | 526,202 (5.95) | 597,407 | 0.9523 | 0.9477 | 0.9390 / 0.9409 | 0.856 | 0.343 | 0.8474 | 875.8 (43.8) | 0.00% |
| β 1, soar | 128 | 1,049,742 (11.87) | 1,169,199 | 0.9751 | 0.9639 | 0.9600 / 0.9619 | 0.920 | 0.521 | 0.8623 | 935.2 (46.8) | 0.00% |
| β 1, soar | 192 | 1,572,142 (17.78) | 1,726,971 | 0.9844 | 0.9701 | 0.9685 / 0.9703 | 0.950 | 0.632 | 0.8680 | 959.9 (48.0) | 0.00% |
| β 1, soar | 256 | 2,094,310 (23.69) | 2,280,118 | 0.9893 | 0.9732 | 0.9728 / 0.9746 | 0.966 | 0.696 | 0.8711 | 973.5 (48.7) | 0.00% |

- **Work stays flat per query**: codes p99 / mean is 1.09 with and without copies (fixed nprobe on capped lists; the cap is 1+β higher).
- **Duplicates are fewer than β**: 2.2 to 2.3% of k′ at β = 0.05, 4.3 to 4.5% at β = 0.10 and 6.4 to 6.8% at β = 0.15 (nprobe 256), because many copies sit in a list that is not probed together with the home list. With the default widening of 1+β, 0.1 to 0.7% of queries rerank slightly fewer than k′ vectors at β ≥ 0.10 (never fewer than 1,882 of 2,000) and 2 to 5% at β = 0.05 (never fewer than 1,832), where the duplicate rate is nearest to the widening.
- **Widening to the bound changes nothing measurable**: `--widen 2` (always exactly k′ distinct vectors) gives recall@50 0.93332 and 0.95741 at nprobe 128 and 256 for β 0.10 SOAR, and 0.93545 and 0.95854 for β 0.15 SOAR: the same five digits as the default. The default stays 1+β.

#### Relevance (dev-small, 6,980 queries)

nDCG@10 and MRR@10 of the cheapest ≥ 0.95 configuration of each variant, as paired deltas against **the B5 default run** (no replication, nprobe 256, k′ 2,000: nDCG@10 0.4063, MRR@10 0.3426) and against exact 768-d search (0.4202 / 0.3545). Bootstrap 95% CI over queries, randomisation p (`scripts/eval_run.py`).

| replication | nprobe | k′ | codes scanned | recall@50 (strict) | nDCG@10 | Δ vs the B5 default run [95% CI], p | Δ vs exact 768-d | MRR@10 | Δ vs the B5 default run | Δ vs exact 768-d |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---|
| none | 220 | 2,000 | 891,714 | 0.9502 | 0.4060 | -0.0004 [-0.0011, +0.0003], p = 0.36 | -0.0142 [-0.0174, -0.0109], p = 1e-05 | 0.3425 | -0.0002 [-0.0010, +0.0005], p = 0.64 | -0.0121 [-0.0156, -0.0086], p = 1e-05 |
| β 0.05, soar | 212 | 2,000 | 904,192 | 0.9504 | 0.4061 | -0.0003 [-0.0014, +0.0009], p = 0.64 | -0.0141 [-0.0174, -0.0108], p = 1e-05 | 0.3427 | +0.0000 [-0.0011, +0.0011], p = 0.97 | -0.0119 [-0.0155, -0.0083], p = 1e-05 |
| β 0.1, soar | 200 | 2,000 | 895,127 | 0.9501 | 0.4054 | -0.0009 [-0.0022, +0.0003], p = 0.14 | -0.0147 [-0.0180, -0.0115], p = 1e-05 | 0.3420 | -0.0006 [-0.0018, +0.0006], p = 0.33 | -0.0125 [-0.0160, -0.0089], p = 1e-05 |
| β 0.15, soar | 192 | 2,000 | 899,951 | 0.9503 | 0.4054 | -0.0010 [-0.0022, +0.0003], p = 0.13 | -0.0148 [-0.0180, -0.0115], p = 1e-05 | 0.3419 | -0.0007 [-0.0019, +0.0005], p = 0.27 | -0.0126 [-0.0161, -0.0090], p = 1e-05 |
| β 0.15, closest | 196 | 2,000 | 919,551 | 0.9502 | 0.4051 | -0.0012 [-0.0024, -0.0001], p = 0.036 | -0.0150 [-0.0183, -0.0117], p = 1e-05 | 0.3417 | -0.0009 [-0.0020, +0.0001], p = 0.092 | -0.0128 [-0.0164, -0.0093], p = 1e-05 |
| β 0.15, soar | 256 | 2,000 | 1,199,944 | 0.9585 | 0.4073 | +0.0010 [+0.0002, +0.0018], p = 0.015 | -0.0128 [-0.0159, -0.0097], p = 1e-05 | 0.3434 | +0.0008 [+0.0001, +0.0016], p = 0.033 | -0.0111 [-0.0145, -0.0077], p = 1e-05 |
| β 1, soar (76 B hot) | 92 | 2,000 | 755,525 | 0.9511 | 0.4064 | +0.0001 [-0.0018, +0.0019], p = 0.93 | -0.0137 [-0.0169, -0.0106], p = 1e-05 | 0.3427 | +0.0001 [-0.0016, +0.0018], p = 0.91 | -0.0118 [-0.0152, -0.0084], p = 1e-05 |

- **Indistinguishable from the B5 default at the 0.95 line**, as expected at equal recall: the cheapest T2 configuration within the budget (β 0.10 SOAR, nprobe 200) is −0.0009 nDCG@10 [−0.0022, +0.0003] and −0.0006 MRR@10 [−0.0018, +0.0006]; the one with the fewest probes (β 0.15 SOAR, nprobe 192) −0.0010 [−0.0022, +0.0003] and −0.0007 [−0.0019, +0.0005]; the unreplicated index at nprobe 220 −0.0004 [−0.0011, +0.0003]. Only the closest rule at β 0.15 is distinguishable, and lower (−0.0012 [−0.0024, −0.0001]).
- At equal nprobe (256) replication is +0.0010 nDCG@10 [+0.0002, +0.0018] for 16% more codes.

#### Why it does not pay: the ceiling of a second list

`scripts/t2_oracle.py` asks, for every (dev query, true neighbour) pair on the unreplicated partition, where the neighbour's home list and its second list rank among the query's lists. That gives the routing recall of an *unlimited* budget (every vector in two lists, no capacity bound) without building anything, and it matches the routing recall of the β = 1 builds above to within 0.0011 (those have the capacity bound; the difference is its effect).

| nprobe | codes scanned | routing, home list only | home or closest second (β = 1) | home or SOAR second (β = 1) | home only at **2× nprobe** (the same codes) | of the missed neighbours: second list probed |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 129,894 | 0.8481 | 0.9042 | 0.9194 | 0.9007 | 37% |
| 64 | 259,542 | 0.9007 | 0.9422 | 0.9528 | 0.9408 | 42% |
| 128 | 518,860 | 0.9408 | 0.9684 | 0.9755 | 0.9696 | 47% |
| 192 | 778,287 | 0.9591 | 0.9795 | 0.9846 | 0.9808 | 50% |
| 256 | 1,037,927 | 0.9696 | 0.9855 | 0.9894 | 0.9870 | 52% |

- **Doubling every vector into its closest second list is worth about what doubling nprobe is worth** (0.9042 vs 0.9007 at 32; 0.9684 vs 0.9696 at 128), and both cost twice the codes. The closest second list is, on average, not a better use of a code than the next list in the query's own order.
- **SOAR's list is better than that** (0.9194, 0.9755): it is the reason β = 1 SOAR wins 15 to 24% at equal recall.
- **A budget only helps if it can pick copies much better than average. The margin cannot.** Per neighbour pair, by the margin of the neighbour vector (share of the pair missed by the home list / share a closest-second copy would recover, at nprobe 64):

| margin `s_home − s_second` | share of true-neighbour pairs | missed at nprobe 64 | recovered by a copy | missed at nprobe 256 | recovered by a copy |
|---|---:|---:|---:|---:|---:|
| < −0.02 (displaced far) | 1.8% | 0.192 | 0.121 | 0.054 | 0.038 |
| −0.02 to −0.005 | 2.1% | 0.159 | 0.076 | 0.047 | 0.026 |
| −0.005 to 0 | 2.6% | 0.156 | 0.069 | 0.049 | 0.027 |
| 0 to 0.0025 | 3.0% | 0.160 | 0.074 | 0.050 | 0.028 |
| 0.0025 to 0.005 | 4.2% | 0.154 | 0.070 | 0.047 | 0.025 |
| 0.005 to 0.01 | 9.2% | 0.143 | 0.064 | 0.044 | 0.024 |
| 0.01 to 0.02 | 16.7% | 0.128 | 0.054 | 0.039 | 0.021 |
| 0.02 to 0.05 | 31.9% | 0.094 | 0.037 | 0.029 | 0.015 |
| > 0.05 (deep inside) | 28.4% | 0.044 | 0.014 | 0.014 | 0.006 |
| all | 100% | 0.099 | 0.042 | 0.030 | 0.016 |

  - A copy of a vector exactly on a border recovers 7% of its pairs at nprobe 64; a copy of an average vector 4.2%. **The best 10 to 15% by margin are about 1.8× the average**, not 10×. Only the far-displaced 1.8% are worth 3×.
  - Neighbours are missed at nearly the same rate (13 to 19% at nprobe 64) for every margin below 0.02. **The misses come from the queries, not from where the vectors sit**: a query far from every centroid has its neighbours spread over hundreds of lists (B5: the 90th-percentile query needs 441 lists for 95% of its top-50), and one extra copy does not change that.
- **Then capacity takes half of that 1.8×**: 37 to 65% of the copies do not get the list the rule picked.
- Net: within β ≤ 0.15 on capped lists a copy is worth about one code of "probe more" (a little more at small nprobe, a little less at large), which is the measured result.

#### Findings

1. **T2's exit is half met.** Fewer probes at equal recall@50: yes, 9 to 13% fewer at the 0.95 line (β 0.10 to 0.15, SOAR). Fewer codes scanned: no (+0.4 to +1.4% for SOAR, +1.4 to +3.1% for closest); at recall 0.85 to 0.90, 4 to 7% fewer for SOAR at β ≥ 0.10. Since E3 found the tail to be queue wait, i.e. set by work per query, **no round-p95 gain is to be expected from replication inside the 45 B budget**, and the latency A/B, when it is run, is predicted to show none beyond the A/A spread. It should still be run rather than assumed.
2. **SOAR does beat the closest second list**, on every row: up to +0.24 points of routing recall at equal probes within the budget and up to 3 points of codes at equal recall; at β = 1, 18 points of codes. If replication is used at all, it should be SOAR; the closest rule at β ≥ 0.10 is worse than no replication from recall 0.92 up.
3. **Replication does not pay at equal memory within the budget.** 2.0 to 5.7 B/vector of hot memory buy no reduction in work at the target. Memory spent on tier 2 buys more per query, though it is ten times as many bytes and warm, not hot: B5 measured 8-bit tier 2 (+64 B) at recall@50 0.9533 with nprobe 192, 13% fewer codes than the 6-bit index needs at nprobe 220.
4. **It would pay with a budget PLAN does not allow**: β = 1 SOAR, −15% codes at the target and −24% at recall 0.91, for +38 B/vector of hot memory (2× the scan's working set). Whether that trade is right depends on what a byte of hot memory costs against a code scanned; on a 16 GB laptop it fits (0.67 GB hot), at 1B vectors it is 38 GB.
5. **The reason is measurable and specific to this data and layout**: routing loss is nearly independent of the margin, so border vectors are not where the loss is; and fixed-size lists leave little room exactly where copies want to go. An index with unbounded lists, or a collection whose misses concentrate at borders, could behave differently. Not tested.
6. **What this says about T3**: the loss is per query, not per vector. A per-query probe budget addresses that directly, where a per-vector copy cannot. B5's ε-rule already recovered a quarter of the scan at equal recall.
7. **B5's "1.04 M codes" is corrected to 0.89 M** (nprobe 220), from the finer grid.

#### What changed in the code

- `src/ivf.rs`: `Replication`, `SecondList`, `ReplicationInfo`; `plan_copies` (margins, serial placement under the cap, both rules), `group_with_copies`, `Ivf::replicate`, `replicated_capacity`; the memory estimate counts copies; the exact-rows path skips a copy whose home list is probed. `QueryStats::duplicate_candidates`.
- `src/search.rs`: `Codes::encode` encodes every stored position against its own list's anchor; `Searcher::widen` / `with_widen`; widen → dedup → cut to k′ in `search` and `candidates`; dedup always on for a replicated index.
- `src/index.rs`: format version 2 (reads 1 and 2), the `replication` manifest object, the two-bitmap partition check.
- `src/bin/build.rs`: `--replicate`, `--second-list`, `--soar-lambda`, `--replicate-tau`; `--reuse-partition` + `--replicate` keeps the home partition and recomputes the copies. `src/bin/bench.rs`: routing recall, duplicate and candidate counts, `--widen`, the new JSON fields.
- Tests: 238 (`cargo test --release`), 23 of them new: 10 in `ivf.rs`, 7 in `search.rs`, 3 in `index.rs`, 2 in `tests/zero_alloc.rs`, 1 in `tests/cli.rs` (build from scratch = build on a reused partition, byte for byte; `bench index` on a replicated index). [ivf.md](docs/engine/ivf.md) §12.8 and [search.md](docs/engine/search.md) §11 say what each pins down. One existing engine test compared each stage time with zero and failed about one run in five on this clock (a stage of a 16-d toy query can take less than one 42 ns tick); it now checks the sum.
- Scripts: `t2_build.sh`, `t2_sweep.sh`, `t2_report.py`, `t2_oracle.py`, `t2_eval.py`.

### T1: round-aware scheduling and admission control

PLAN §5, T1 row. E3 found that queue wait is 96–100% of the slowest 0.1% of sub-queries and that a burst costs 3.7–6.3× the round p95 of the same load dispersed. T1 puts two policies into the load generator's server model: the order in which workers take sub-queries, and whether a round is queued at all. Design, flags and commands: [docs/eval.md](docs/eval.md) §7b.

**Status: built and tested; not yet measured.** The timed grid has not been run. `scripts/machine_guard.py` refused (the laptop was on battery), which is what it is for. Everything below the next heading is either a proof, a test, or a **trace-driven prediction** from E3's recorded runs, and is labelled as such. The measured tables (round p50/p95/p99, query p99, shed rate, goodput, measured ÷ simulated, recall@50) come from three commands on AC power:

```sh
uv run scripts/t1_runs.py all        # saturation, deadlines, then 580 interleaved runs (3 to 6 h); refuses on battery / Low Power Mode
uv run scripts/t1_report.py analyze  # pool the 5 seeds per point, block bootstrap, paired per-seed deltas vs the A/A copy
uv run scripts/t1_report.py tables   # results/t1/report.md
```

A short smoke pass of the same code path was run on battery, with another benchmark competing for the cores (`results/t1/smoke/`, headed "NOT A RESULT"). It shows the pipeline works end to end, shedding included. None of its numbers is quoted here.

#### The policies

| Flag | Policy |
|---|---|
| `--sched fifo` | The E1/E3 baseline, unchanged (same code path, same config hash). |
| `--sched round-srpt` | A free worker takes the next sub-query of the round with the fewest **unserved** sub-queries, ties to the round released first. Priority `release + unserved × age` (`--srpt-age-ms`, default 10; `inf` = pure SRPT), which bounds how long a wide round can be passed. |
| `--sched edf` | Earliest round deadline first (`release + --deadline-ms`). |
| `--admit shed-round` | At release, reject the **whole** round if something is queued and `lag + (queued + w) × EWMA(service) ÷ c > deadline`. The agent gets "busy" at once. |
| `--serve-late` | The deadline orders and admits but nothing is dropped at dequeue, so quality does not depend on load. |

- **Rein, adapted.** Rein (Reda et al., EuroSys'17) orders multigets by their bottleneck, the server holding most of their work (Shortest Bottleneck First), because a multiget is as slow as its slowest operation. A round is a multiget whose operations all sit on one node and all cost about the same (E3: ~7% spread in work). Its bottleneck is then simply the count of its sub-queries not yet handed to a worker. Rein's second idea, giving the slack of non-bottleneck operations to others, has nothing to act on with one node.
- **Queue.** FIFO keeps its ring buffer. The other two use a preallocated binary heap of *rounds*. Serving from the root round lowers or keeps its key, so it stays the root: O(1) per dequeue, O(log R) only when a round is exhausted or enqueued (R = queued rounds). Nothing is allocated in the timed path; the capacity is checked before and after each run.
- **No starvation.** A round released more than `(r − 1) × age` after a round with `r` unserved sub-queries can never pass it. Proof sketch in `loadgen.rs`; the test feeds an endless stream of narrow rounds past a wide one (pure SRPT starves it, aged SRPT serves it after exactly the rounds inside the window).

#### Findings so far (proofs, tests, and replays of E3's traces; no T1 timing)

1. **FIFO already serves rounds together.** PLAN's T1 row says "serve one task's round together instead of interleaving rounds". This server never interleaved them: a burst is enqueued under one lock, so its sub-queries are consecutive in a FIFO queue. With one width per run, a round in service always has fewer unserved sub-queries than any round behind it, and equal relative deadlines are release order. **FIFO, round-srpt and edf then serve in exactly the same order.** Tested on random interleavings in Rust and in the simulator; replaying all 16 E3 points (trecrag / bcp × w 4, 8 × ρ 0.5–0.9, ~10.6k rounds each) under each discipline gives completion times identical to the nanosecond. On the E3 workloads the three-way comparison is an A/A/A by construction. **No gain is possible there, and any measured difference will be noise.**
2. **With mixed widths SRPT moves latency from narrow rounds to wide ones; it does not lower the tail.** Model (not measurement): Poisson rounds alternating w = 4 and w = 8, service times resampled from E3's trecrag w = 8 run of that load, 40k rounds, times in ms:

   | ρ | discipline | all rounds p50 / p95 / p99 | w = 4 p50 / p95 / p99 | w = 8 p50 / p95 / p99 |
   |---:|---|---|---|---|
   | 0.8 | fifo (= edf) | 15.5 / 40.6 / 56.3 | 14.6 / 39.1 / 54.9 | 16.4 / 42.0 / 57.7 |
   | 0.8 | round-srpt, age 3 ms | 14.1 / 40.8 / 56.6 | 10.9 / 27.9 / 44.0 | 18.7 / 46.1 / 61.8 |
   | 0.8 | round-srpt, age 10 ms (default) | 13.3 / 43.1 / 62.1 | 10.1 / 17.3 / 23.5 | 19.4 / 51.7 / 69.3 |
   | 0.8 | round-srpt, pure | 13.1 / 43.9 / 65.4 | 9.8 / 15.4 / 17.5 | 19.4 / 53.2 / 75.0 |
   | 0.9 | fifo (= edf) | 19.2 / 57.7 / 82.5 | 18.0 / 56.0 / 81.0 | 20.8 / 59.2 / 84.1 |
   | 0.9 | round-srpt, age 3 ms | 17.4 / 57.0 / 82.1 | 12.8 / 44.9 / 70.5 | 24.2 / 63.8 / 88.3 |
   | 0.9 | round-srpt, age 10 ms (default) | 14.9 / 61.0 / 86.3 | 11.1 / 25.2 / 49.1 | 25.3 / 71.6 / 95.7 |
   | 0.9 | round-srpt, pure | 13.7 / 62.9 / 97.8 | 10.4 / 16.0 / 18.1 | 25.5 / 78.6 / 112.5 |

   At ρ 0.9 the default cuts the median round by 22% and the narrow rounds' p95 by 55%, and raises the wide rounds' p95 by 21% and the pooled p95 / p99 by 6% / 5%. That is what SRPT is known for (better mean, worse for the large jobs). **Predicted verdict for scheduling: the exit criterion (round p95/p99 down) is not met by any discipline, on any cell.** The mixed cells are in the grid so the measurement can confirm or refute this.
3. **EDF with one relative deadline is FIFO**, with any mix of widths. It would differ only with per-round deadlines, which no workload here has.
4. **Admission control is predicted to cut the admitted rounds' p95 by 43–87% at ρ 0.9 (8–78% at ρ 0.7–0.8, the low end at the looser deadline), for a shed rate that must be read with it.** Replay of E3's FIFO traces (recorded arrivals and service times; nprobe 256; provisional Mac absolutes) with the shedding rule deciding. D = 2× and 4× the cell's round p50 at ρ 0.5. Times in ms; w = 8 rows (w = 4 and the per-row detail: `results/t1/whatif.md`):

   | source | ρ | D (ms) | FIFO round p95 / p99 | **shed rate** | admitted round p50 / p95 / p99 | Δ p95 | Δ p99 | offered rounds within D: FIFO → shed-round | goodput, rounds/s within D: FIFO → shed-round |
   |---|---:|---:|---|---:|---|---:|---:|---|---|
   | trecrag | 0.5 | 19.2 (2×) | 20.8 / 32.1 | **2.6%** | 9.5 / 18.1 / 21.5 | −13% | −33% | 93.1% → 94.1% | 33.6 → 33.9 (+1%) |
   | trecrag | 0.5 | 38.5 (4×) | 20.8 / 32.1 | **0.2%** | 9.6 / 20.5 / 29.1 | −2% | −10% | 99.4% → 99.6% | 35.8 → 35.9 (+0%) |
   | trecrag | 0.7 | 19.2 (2×) | 48.6 / 102.7 | **12.9%** | 13.2 / 22.2 / 25.1 | −54% | −76% | 65.1% → 74.5% | 32.8 → 37.6 (+15%) |
   | trecrag | 0.7 | 38.5 (4×) | 48.6 / 102.7 | **2.5%** | 14.2 / 34.2 / 41.0 | −30% | −60% | 91.3% → 95.3% | 46.1 → 48.1 (+4%) |
   | trecrag | 0.8 | 19.2 (2×) | 76.2 / 189.0 | **18.9%** | 14.1 / 23.0 / 25.4 | −70% | −87% | 48.2% → 65.5% | 27.8 → 37.8 (+36%) |
   | trecrag | 0.8 | 38.5 (4×) | 76.2 / 189.0 | **4.9%** | 17.4 / 37.5 / 42.5 | −51% | −78% | 82.0% → 91.4% | 47.4 → 52.8 (+11%) |
   | trecrag | 0.9 | 19.2 (2×) | 108.9 / 316.0 | **23.0%** | 14.6 / 23.0 / 25.1 | −79% | −92% | 35.2% → 60.2% | 22.9 → 39.1 (+71%) |
   | trecrag | 0.9 | 38.5 (4×) | 108.9 / 316.0 | **7.3%** | 20.4 / 38.7 / 42.6 | −64% | −87% | 70.2% → 87.8% | 45.6 → 57.1 (+25%) |
   | bcp | 0.5 | 18.2 (2×) | 19.7 / 28.6 | **2.5%** | 9.0 / 17.0 / 20.2 | −13% | −29% | 93.5% → 94.5% | 33.7 → 34.1 (+1%) |
   | bcp | 0.5 | 36.5 (4×) | 19.7 / 28.6 | **0.1%** | 9.1 / 19.6 / 27.3 | −1% | −5% | 99.8% → 99.8% | 36.0 → 36.0 (+0%) |
   | bcp | 0.7 | 18.2 (2×) | 34.8 / 57.6 | **8.9%** | 10.9 / 19.9 / 23.1 | −43% | −60% | 76.0% → 82.1% | 38.3 → 41.4 (+8%) |
   | bcp | 0.7 | 36.5 (4×) | 34.8 / 57.6 | **1.5%** | 12.1 / 29.3 / 36.9 | −16% | −36% | 95.5% → 97.4% | 48.2 → 49.1 (+2%) |
   | bcp | 0.8 | 18.2 (2×) | 48.2 / 80.1 | **14.7%** | 12.9 / 21.3 / 23.7 | −56% | −70% | 58.4% → 71.1% | 33.7 → 41.1 (+22%) |
   | bcp | 0.8 | 36.5 (4×) | 48.2 / 80.1 | **3.0%** | 14.6 / 33.7 / 38.8 | −30% | −52% | 89.7% → 94.5% | 51.8 → 54.5 (+5%) |
   | bcp | 0.9 | 18.2 (2×) | 72.9 / 132.5 | **21.4%** | 13.8 / 21.7 / 23.6 | −70% | −82% | 40.1% → 62.2% | 26.1 → 40.5 (+55%) |
   | bcp | 0.9 | 36.5 (4×) | 72.9 / 132.5 | **6.0%** | 18.4 / 36.1 / 40.2 | −50% | −70% | 76.8% → 89.7% | 49.9 → 58.4 (+17%) |

   How to read it:
   - **The latency gain is bought with the shed rate, not found.** At D = 2× and ρ 0.9 a fifth of the rounds are turned away. What the server gains is goodput: more of the *offered* rounds finish within D (60–62% against 35–40%), because it stops spending worker time on rounds that would be late anyway.
   - **At ρ 0.5 there is almost nothing to shed** (0.1–2.6%) and almost nothing to gain.
   - **Admitted rounds overshoot D by up to two service times** (p99 of 25 ms against D = 19.2): the estimate ignores the residual of the queries in service and rounds a partial wave of c down.
   - **The replay is pessimistic about service time and silent about it.** It reuses the service times recorded under the full FIFO load; with a fifth of the work shed the workers would be less busy and E3 showed service time rising ~1.5× with load. The measurement can come out better than this table on latency, and its shed rate lower.
5. **The rule as first specified had a lock-out state.** The service-time average only moves when a query is served. In the replay a stall pushed it past `D × c ÷ w`; from then on every round was shed and nothing was left to pull the average back. With that rule 11 of the 32 (point, deadline) rows of the replay shed more than 99% of their rounds and four more shed 44–60% (`results/t1/whatif.md` §2 lists them). A round that finds the queue empty is now always admitted. Unit-tested in Rust and in the simulator.
6. **Quality.** recall@50 at this operating point (nprobe 220, k′ 2000; exact 256-d truth, tie-tolerant), averaged over the sub-queries of each workload: trecrag 0.970 (w = 4) / 0.969 (w = 8), bcp 0.929 / 0.927; Robustness-0.9@50 0.964 / 0.967 and 0.814 / 0.803. No policy changes it for a served sub-query, and nothing is dropped (`--serve-late`). With shedding the report gives two numbers per row: over admitted rounds (shed rounds retried elsewhere: unchanged), and with shed rounds as zero (recall × (1 − shed rate) to first order, e.g. 0.969 → about 0.79 at a 19% shed rate).

#### Exit (PLAN: round p95/p99 down beyond the A/A spread, at equal quality and offered QPS, shed rate reported)

- **Not met yet: there is no clean measurement.** The guard refused; the grid is one command away.
- **Scheduling (fifo vs round-srpt vs edf): expected to fail the exit, by proof on uniform widths and by the model on mixed ones.** Round-aware ordering is not a tail fix for a single node whose sub-queries cost the same, because FIFO over bursts is already round-aware. Rein's gain comes from heterogeneous request sizes and from several servers; neither is in this workload.
- **Admission control: expected to meet the latency half of the exit for admitted rounds at ρ ≥ 0.7, with shed rates of 0.7–23%.** "Equal quality" holds only in the retried-elsewhere view. In the zero-for-shed view quality falls by the shed rate; that is the trade, and the tables carry both.

#### What changed in the code

- `src/loadgen.rs`: `Sched`, `Admit`, `SchedQueue` (ring buffer or round heap), `shed_decision`, `completion_estimate_ns`, `ewma_step`; `RunCfg` gains `sched`, `srpt_age_ns`, `admit`, `service_init_ns`, `serve_late`; the dispatcher decides admission under the queue lock and chains the next round after a rejection; records and the CSV gain `shed`. The FIFO path is the same `VecDeque`; the service average is only maintained when admission is on.
- `src/bin/load.rs`: `--sched`, `--srpt-age-ms`, `--admit`, `--service-est-ms`, `--serve-late`; policy keys enter the config hash only when not the baseline.
- `scripts/analyze_load.py`: `simulate_policy` (the three disciplines, optional admission), policy-aware replay so measured ÷ simulated stays meaningful, shed rate / goodput / deadline shares with block-bootstrap intervals, latencies over admitted rounds, round latency by width.
- `scripts/t1_runs.py` (guarded, interleaved, resumable driver; `smoke`, `list`), `scripts/t1_report.py` (`analyze`, `tables`, `whatif`).
- Tests: 9 new in `loadgen.rs` (26; dequeue order of each discipline on hand-made queues, the three disciplines identical at one width, no starvation under aged SRPT, shedding as a pure function, whole-round shedding and task chaining in a run, queue capacity unchanged under every discipline in both modes, a narrow round passing a wide one in a run). 7 new in `scripts/test_analyze_load.py` (28; the simulator under SRPT, EDF and shedding against hand-computed traces, the lock-out case, FIFO equivalence, ratio 1 on ideal traces of each discipline, shed accounting).

### T4: burst-batched scan (gate + kernel)

PLAN §5, the T4 paragraph: scan each probed list once for all the sub-queries of one agent round that probe it. This stage is the **gate**, the **kernel** (`Searcher::search_round`), its tests and a **single-thread microbenchmark**. The load-generator runs (round p95 / p99 at equal QPS) come after T1. Design, proof and Q&A: [docs/engine/batch.md](docs/engine/batch.md).

```sh
# Step 0, the gate: overlap on the real index centroids at the operating nprobe (seconds)
W=data/workloads; C=data/index/msmarco_n2200_s1.2_b6/centroids.fvecs
uv run scripts/overlap.py compute --centroids $C --queries $W/subq/queries.256.f16 --nprobe 64,220,256 --min-tasks 1 \
    --out results/t4/gate_overlap.msmarco_n2200_s1.2_b6.json --tasks $W/subq/{trecrag,bcp}.w{4,8,16}.tasks.jsonl
uv run scripts/overlap.py compute --centroids $C --queries $W/subq/queries.256.f16 --nprobe 64,220,256 --min-tasks 1 \
    --out results/t4/gate_overlap_shuffled.msmarco_n2200_s1.2_b6.json --tasks $W/shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl

# The microbenchmark: real rounds, every arm checked bit for bit, then timed (results/t4/roundbench.{jsonl,md})
uv run scripts/t4_roundbench.py
```

**How to read this section.** The gate numbers, the sharing fractions, the block counts and the bit-identity are deterministic. **Every time is provisional**: the machine was on battery (Low Power Mode off) with another build-and-test job running, so the run is labelled dirty (`ONEBIT_ALLOW_DIRTY_MACHINE=1`, recorded in every result line). Ratios between arms of one run are more trustworthy than the absolute milliseconds; they have to be re-taken on AC under `scripts/machine_guard.py`.

**The result in five lines**

1. **The gate passes.** At the operating nprobe the eight sub-queries of a decomposed round share **63 to 66% of their list visits** (bar: 25%), 13 to 18 points above the shuffled control.
2. **The shuffled control is not zero: it shares 45 to 53%.** A query at nprobe 220 probes a tenth of all lists, so unrelated queries collide by chance. PLAN's exit "the shuffled control shows ~no gain" cannot hold at this nprobe; the control gains about two thirds of what real rounds gain, as its sharing predicts.
3. **The kernel is exact.** Every query of a batched round returns the same ids and the same score bits as `search` alone: a proof (per-list pushes are bit-identical, and the collector does not depend on push order) and a property test over widths 1 to 32, budgets, k′, all ten encoders, three rerank modes, replication on and off, three loop nests and the union cap. Zero allocations per round.
4. **Sharing the loads saves almost no time: 2 to 4% of a single-thread round at w = 8, for 63% fewer bytes loaded.** The tier-1 scan on this machine is bound by its table lookups (about 1.3 ns per code), not by memory: lists are read sequentially and the prefetcher keeps up. The premise of T4, that a round's cost is list traffic, is **wrong on this hardware at one thread**.
5. **What does pay is sharing arithmetic: 13 to 14% at w = 8 (10% at w = 4, 16 to 18% at w = 16) of the round** with the *interleaved* loop, which loads and splits each 16-byte nibble vector once for four queries and looks it up in four tables while it is in a register. With four threads scanning at once the load-only nests reach 6 to 7% and interleaved 16%.

#### The gate (step 0)

Shared-scan fraction `1 − distinct lists ÷ (w·nprobe)`, mean over rounds, on the centroids of `msmarco_n2200_s1.2_b6` (the B5 default index), decomposed sub-query rounds only, against the same queries shuffled across rounds. nprobe 220 is the 0.95-recall line T2 corrected B5 to; 256 is B5's grid point.

| rounds | w | nprobe 220 real | shuffled | nprobe 256 real | shuffled |
|---|---|---|---|---|---|
| trecrag (105 rounds) | 4 | 0.442 | 0.275 | 0.455 | 0.296 |
| trecrag | **8** | **0.631** | 0.454 | **0.644** | 0.481 |
| trecrag | 16 | 0.765 | 0.624 | 0.776 | 0.652 |
| bcp (300 rounds) | 4 | 0.461 | 0.326 | 0.472 | 0.345 |
| bcp | **8** | **0.652** | 0.508 | **0.662** | 0.530 |
| bcp | 16 | 0.787 | 0.660 | 0.795 | 0.681 |

- Standard errors are 0.002 to 0.006. For trecrag at w = 8 the 10th-percentile real round (0.58) is above the 90th-percentile shuffled round (0.50); for bcp the two distributions meet (0.57 vs 0.58).
- **Verdict: pass** (≥ 0.25 at w = 8, and 13 to 18 points above the control at w = 8).
- Compared with the nprobe 16 to 64 reading in E2b (real 0.49 to 0.57, shuffled 0.12 to 0.33), real rounds share somewhat more and **the control shares much more**: sharing by chance grows with the fraction of lists a query probes, and the topical margin stays at about 15 points. Pairwise Jaccard at nprobe 220: 0.32 / 0.35 real, 0.14 / 0.18 shuffled.

#### What was built

- **`Searcher::search_round(queries, params, &mut RoundScratch)`** (`src/batch.rs`): route and build tables per query; invert the probe sets into list → [queries] with two counting passes; scan each distinct list once, scoring every 32-code block for each interested query (own tables, own `⟨q, anchor⟩`, own collector and threshold); then dedup, tier-2 rerank and top-k per query, by the unbatched code. Results in `round.hits(i)`, records in `round.query_stats(i)` and `round.stats`.
- **Three loop nests** (`kernel::RoundLoop`), same results, chosen by measurement: *list-outer* (later queries read the list from L2), *block-outer* (from L1), *interleaved* (from registers; NEON `score_block_multi`, four queries per pass). **Default: interleaved.**
- **The union is scanned rank by rank** (every query's best list first), so each query still meets its strong lists early: about 20% more collector compactions than best-first per query (28 → 34 per round of eight), under 1% of the round.
- **`w = 1` is `Searcher::search`** on slot 0 of the round scratch; a list with one interested query is the unchanged single-query kernel; encoders without the lookup-table kernel are answered one by one.
- **`max_union_lists`** caps the distinct lists of one shared scan: a larger round is cut into consecutive groups, a query that fits with nobody is scanned alone. Changes no result.
- **`Engine::search_round`** with a default that loops over `search` (null, flat, ivf and `CodedEngine` keep working, and `CodedEngine` is the unbatched control), and **`BatchedEngine`**, the same pipeline with the shared scan. The load generator does not call it yet.

#### Exactness

Per list, a query's collector is offered the same scores for the same codes as in the single scan: the integer sums are the same table bytes added in the same lanes, and the float stage is the same two correctly rounded FMAs. The lists arrive in another order, and the collector's final content is the top k′ by a strict total order (score, then id) for any order of pushes. Dedup, rerank and the final selection are functions of that set. So ids and score bits are identical; the order of the unsorted candidate buffer and the number of compactions are not. Full argument: [batch.md](docs/engine/batch.md) §4.

Tests (18 new; `cargo test --release` passes 265 with T1's work in progress in the same tree):

- `batch::tests::rounds_are_bit_identical_to_single_queries`: 400 random cases × 2 rounds each, over plain / replicated-closest / replicated-SOAR indexes, the ten encoder presets (kernel, scalar-kernel and non-kernel paths), w ∈ {1, 2, 3, 8, 16, 32}, neighbouring / unrelated / repeated queries, fixed and ε budgets from one list to all, k′ from 1 to 2N, three rerank modes, forced dedup, three loop nests, five union caps, and a scratch that is undersized or exactly sized. Compares hits (ids, score bits), candidate sets, probe lists and work counters with `search`.
- Eight more in `batch.rs` (every width on one reused scratch; the counters are the overlap statistic; disjoint probe sets share nothing; the cap's greedy split; `w = 1`; scan order; refusals), three in `kernel.rs` (every push of every member recorded and compared with `scan_list`, for every kernel, nest, 1 to 11 members, four dimensions; real collectors; non-finite terms), one in `engine.rs`.
- Mutation check: two one-line bugs (the interleaved kernel using member 0's `⟨q, anchor⟩`; dropping the last member of every list) each fail four tests.
- `tests/zero_alloc.rs`, five new: no allocator call and no capacity change in any `search_round`, the first included, for 27 rounds × 2 passes × 3 nests × 3 caps on nine parameter sets, every encoder, replicated and memory-mapped indexes, and through `BatchedEngine`; an undersized scratch is seen growing once. **This test found a bug on its first run**: the per-query collectors were created at capacity 1 and grown by the first shared scan.

#### Microbenchmark: real rounds, one thread

Machine state: DIRTY, provisional: on battery (plug in: battery timings were ~2x off in E3). git 6a0a51b-dirty, kernel neon.

**One thread, nprobe 220, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 4 | 0.442 | 0.446 | 4.91 | 4.78 (2.6%) | 4.73 (3.6%) | 4.42 (10.0%) | 10.8% | 10.0% |
| trecrag, shuffled | 4 | 0.275 | 0.280 | 5.06 | 4.99 (1.3%) | 5.05 (0.2%) | 4.83 (4.6%) | 5.2% | 4.6% |
| trecrag, real | 8 | 0.631 | 0.634 | 10.20 | 9.92 (2.7%) | 9.81 (3.8%) | 8.82 (13.6%) | 14.7% | 13.6% |
| trecrag, shuffled | 8 | 0.454 | 0.459 | 10.42 | 10.19 (2.2%) | 10.07 (3.4%) | 9.46 (9.2%) | 10.0% | 9.2% |
| trecrag, real | 16 | 0.765 | 0.766 | 20.37 | 19.74 (3.1%) | 19.60 (3.8%) | 17.08 (16.2%) | 17.3% | 16.2% |
| trecrag, shuffled | 16 | 0.624 | 0.628 | 20.93 | 20.40 (2.5%) | 20.13 (3.8%) | 18.26 (12.8%) | 13.7% | 12.8% |
| bcp, real | 4 | 0.466 | 0.466 | 5.10 | 5.01 (1.7%) | 4.97 (2.4%) | 4.61 (9.5%) | 10.4% | 9.5% |
| bcp, shuffled | 4 | 0.326 | 0.322 | 5.07 | 5.09 (-0.2%) | 5.05 (0.5%) | 4.82 (5.1%) | 5.7% | 5.1% |
| bcp, real | 8 | 0.656 | 0.654 | 10.15 | 9.97 (1.8%) | 9.85 (3.0%) | 8.80 (13.3%) | 14.4% | 13.3% |
| bcp, shuffled | 8 | 0.511 | 0.505 | 10.43 | 10.35 (0.8%) | 10.17 (2.5%) | 9.40 (9.9%) | 10.7% | 9.9% |
| bcp, real | 16 | 0.787 | 0.785 | 21.12 | 20.13 (4.7%) | 19.66 (6.9%) | 17.25 (18.3%) | 19.5% | 18.3% |
| bcp, shuffled | 16 | 0.660 | 0.653 | 21.69 | 21.04 (3.0%) | 20.64 (4.8%) | 18.68 (13.9%) | 14.7% | 13.9% |

**One thread, nprobe 256, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 8 | 0.644 | 0.647 | 10.99 | 10.68 (2.8%) | 10.56 (3.9%) | 9.34 (15.0%) | 15.9% | 15.0% |
| trecrag, shuffled | 8 | 0.481 | 0.487 | 11.31 | 11.10 (1.8%) | 10.86 (3.9%) | 10.11 (10.6%) | 11.3% | 10.6% |
| bcp, real | 8 | 0.666 | 0.664 | 11.02 | 10.56 (4.1%) | 10.43 (5.4%) | 9.26 (15.9%) | 16.8% | 15.9% |
| bcp, shuffled | 8 | 0.532 | 0.526 | 11.34 | 11.08 (2.3%) | 10.89 (4.0%) | 10.08 (11.2%) | 11.8% | 11.2% |

**4 threads at once, nprobe 220** (each thread answers every round, one lap per arm, arms interleaved; ms per round per thread: median lap [fastest, slowest lap], and the time saved vs unbatched)

| rounds | w | unbatched ms | list-outer | block-outer | interleaved | rounds/s unbatched → interleaved |
|---|---|---|---|---|---|---|
| trecrag, real | 8 | 14.03 [13.03, 14.67] | 13.18 [11.64, 13.67] (6.1%) | 13.09 [11.80, 13.55] (6.7%) | 11.81 [10.74, 12.17] (15.8%) | 285 → 339 |
| trecrag, shuffled | 8 | 15.01 [14.05, 17.68] | 14.83 [13.91, 16.92] (1.2%) | 14.62 [13.88, 16.97] (2.6%) | 13.88 [13.12, 16.31] (7.5%) | 267 → 288 |

**w = 1** (`search` vs `search_round` with one query; ms per query, mean over queries of the median repeat; in brackets the lowest and highest per-repeat mean, i.e. each arm's spread against itself)

| queries | nprobe | search | search_round | ratio |
|---|---|---|---|---|
| 840 (trecrag) | 220 | 1.2723 [1.2420, 1.5983] | 1.2811 [1.2359, 1.6484] | 1.0070 |

- **Predicted vs measured sharing.** The engine's own counters reproduce the gate statistic to three decimals (trecrag w = 8: predicted 0.631, measured 0.631; bcp 0.652 against 0.656 on its first 105 rounds). In bytes ("loads saved": code bytes not loaded again) the saving is within 0.6 points of that either way: lists are near-equal in length (slack 1.2).
- **Loop order.** List-outer and block-outer share only the loads; interleaved also shares the nibble split, 3 of the 10 operations per nibble position. That is the difference between the columns.
- **Shuffled control.** It gains less than the real rounds in every row (9 to 10% against 13 to 14% at w = 8), in proportion to its sharing, not "nothing". The topical overlap of real rounds is worth 3 to 5 points of round time.
- **Four threads.** Each thread's unbatched round slows from 10.2 to 14.0 ms when four scan at once. Shared loads are then worth 6 to 7%, but the laps spread by ±6%, so only the interleaved column (16%) is clearly separated. An earlier, non-interleaved version of this table, taken while another job was running, showed 27 to 37%; it was noise and is not reported.
- **Absolute milliseconds drift between tables** (the nprobe 256 table was taken later on a cooler machine). Compare arms within a row.
- **`w = 1`**: `search_round` with one query is `search` on slot 0; the measured ratio is 1.007, far inside the repeat-to-repeat spread of either arm.

#### Caveats

- **Provisional times**: on battery, a second build-and-test job on the machine, and a system daemon (`BTLEServer`) that was seen holding one core at 100%. One run of the nprobe 220 table; the nprobe 256 and four-thread tables were re-taken after a disturbed first attempt. The sharing fractions and block counts are exact.
- **No tail-latency claim yet.** The exits of PLAN §5 (round p95 / p99 beyond the A/A spread at equal recall, Robustness and offered QPS) need the load generator to hand a worker several sub-queries of one round; that is designed in [batch.md](docs/engine/batch.md) §7 and not built. A fully batched round also runs on one worker: with idle workers that is slower than spreading it, so the group size per worker is a scheduling decision that has to be swept.
- **No public trace shows parallel width**, so w is constructed (E2), and every number here is scoped to those constructed rounds.
- **AVX2**: block-outer only, compiled for x86_64 and never executed (no Rosetta on this machine). P2.
- **One index, one machine.** A machine with less memory bandwidth per core, or an index too large for the page cache, would move the result towards the memory-bound case where shared loads are worth more.

#### What changed in the code

- `src/batch.rs` (new): `RoundScratch`, `RoundStats`, `Searcher::search_round`, `form_group`, `invert`, `scan_group`.
- `src/kernel.rs`: `RoundLoop`, `Kernel::scan_list_round`, `scan_list_round_scalar`, NEON `accumulate` / `finish_block` / `score_block_multi` / `round_group` / `scan_list_round`, AVX2 `scan_list_round`. The single-query `score_block` and `scan_list` are untouched.
- `src/search.rs`: `round_kernel`, `round_prepare`, `round_reference`, `round_finish` (`pub(crate)`); four private helpers made `pub(crate)`. `route_and_scan`, `rerank_stage` and `search` are untouched.
- `src/engine.rs`: `Engine::search_round` (default), `BatchedEngine`.
- `src/bin/roundbench.rs` (new), `scripts/t4_roundbench.py` (new), `tests/zero_alloc.rs` (five tests), `docs/engine/batch.md` (new).
