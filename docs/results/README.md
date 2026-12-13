# Stage-by-stage notebook

The lab notebook behind the [top-level README](../../README.md): one file per stage, in the order the work was done. Each file is the section that used to live in the README, moved here on 2026-12-11 with its text unchanged (only heading levels and link paths differ). Every table, command and caveat is kept.

**Read these as a record, not as the current state.** A stage reports what was known when it was written. Where a later stage corrected an earlier one, the correction is listed in the README under [What I got wrong](../../README.md#what-i-got-wrong); the best-known cases are B5's "1.04 M codes" (0.89 M on a finer grid, see T2) and Day 1's "memory-bound" claim (see B3 and T4). Paths in code spans are relative to the repository root.

| Stage | File | What it covers | Data | Timings |
|---|---|---|---|---|
| Day 1 | [day1.md](day1.md) | Exact search, ground-truth cross-check, Matryoshka truncation sweep | dbpedia-100k | clean, one core |
| B1 | [b1.md](b1.md) | Balanced IVF: list-size cap inside k-means, slack sweep, routing recall | dbpedia-100k | not tabulated (loaded machine) |
| E1 | [e1.md](e1.md) | Open-loop, fan-out-aware load harness; smoke runs | null engine, dbpedia | provisional, not to be quoted |
| B2 | [b2.md](b2.md) | 32-byte residual sign codes, tier-2 ceiling test, encoder ablation (raw sign, centred, residual, RaBitQ, Hamming) | dbpedia-100k | none (recall only) |
| B3 | [b3.md](b3.md) | NEON lookup-table scan kernel, correctness ladder, roofline | synthetic + dbpedia | provisional |
| B4 | [b4.md](b4.md) | Allocation-free pipeline, append-buffer collector, fixed vs ε-rule budgets, prefetch | dbpedia-100k | provisional |
| B4b | [b4b.md](b4b.md) | NEON tier-2 scorer, 6-bit vs 8-bit | dbpedia-100k | provisional |
| B5 prep | [b5-prep.md](b5-prep.md) | Persistent mmap index, build memory, 2M-row smoke test | MS MARCO, first 2M | provisional |
| B5 | [b5.md](b5.md) | **MS MARCO 8.8M**: builds, ceiling test, sweeps, nDCG/MRR vs exact, ε-rule, thread scaling, roofline, 1B extrapolation | MS MARCO 8.8M | provisional |
| E2 | [../workloads.md](../workloads.md) | Agent workloads: DeepResearchGym sessions, decomposed sub-query rounds, shuffled controls, probed-list overlap | DRG, TREC RAG 2025, BrowseComp-Plus | none |
| E3 | [e3.md](e3.md) | **Baseline tail latency under fan-out**: harness A/A, saturation, burst and dispersed rounds, attribution, FAISS comparison, base gate | MS MARCO 8.8M | provisional absolutes (lid closed, six sleeps) |
| T2 | [t2.md](t2.md) | Boundary replication (closest and SOAR second lists), the second-list oracle | MS MARCO 8.8M | none (recall and work only) |
| T3 | [../engine/budget_learned.md](../engine/budget_learned.md) | Learned probe budget, offline half (Python simulation on routing recall; no Rust) | MS MARCO 8.8M | none |
| T1 | [t1.md](t1.md) | Round-aware scheduling and admission control: proofs, tests, replays of E3 traces | E3 traces | none (timed in P2) |
| T4 | [t4.md](t4.md) | Burst-batched scan: overlap gate, kernel, single-thread microbenchmark | MS MARCO 8.8M | provisional, machine labelled dirty (timed in P2) |
| P2 | [p2.md](p2.md) | **Linux bare metal (EPYC 7443P, pinned)**: AVX2 first run and cross-arch identity, kernel, memory-headroom test, timed T1, T4 balanced split (acceptance) and fixed groups, T2 latency A/B, single-query p99.9 | MS MARCO 8.8M, E2 rounds | **timed, pinned** |

Not moved, because they were never README sections: ground truth and metric definitions ([../groundtruth.md](../groundtruth.md)), the data pipeline ([../data.md](../data.md)), the harness design ([../eval.md](../eval.md)), and the per-module explainers in [../engine/](../engine/). Other documents that say "README, B5" or "README T4" mean the files above.

Raw summaries behind every table are under `results/` (`b5/`, `e3/`, `t1/`, `t2/`, `t3/`, `t4/`, `gt/`, `workloads/`, `linux/` for P2, and `runs.jsonl` for the dbpedia stages). Per-query CSVs and run logs are under `results/raw/`, which is not committed.
