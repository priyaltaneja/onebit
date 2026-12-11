# onebit

A CPU vector search engine in Rust (balanced IVF + 32-byte residual sign codes + SIMD lookup-table scan + 4-bit rerank), built to answer one question: **what sets tail latency when AI agents fire many searches per task, and what cuts it without losing quality?**

> Status: exact-search oracle, benchmark harness and truncation sweep done. Next: balanced IVF (`src/ivf.rs`, milestone B1) and MS MARCO embedding (B0). The design comes from 2025–26 research against the targets Exa cares about; the focus is **tail latency under agent fan-out**. See [PLAN.md](PLAN.md).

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
