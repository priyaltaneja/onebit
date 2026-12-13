# scripts

Python and shell around the Rust binaries: data, ground truth, workloads, drivers for timed runs, and the
reports behind `docs/results/`. Every Python script declares its dependencies inline, so `uv run
scripts/<name>.py` is enough; each file's header says what it reads, what it writes, and how to call it.
Inputs live under `data/` and raw outputs (per-query CSVs, logs, top-k files) under `results/raw/`, both
gitignored; the committed summaries and reports are under `results/`.

**Data and ground truth** ([data.md](../docs/data.md), [groundtruth.md](../docs/groundtruth.md))

| | |
|---|---|
| `fetch_dbpedia.py` | dbpedia-100k (OpenAI 3072-d) as `.fvecs`: the Day 1 to B4 dataset |
| `verify_gt.py` | numpy cross-check of the Rust `gt` binary's dbpedia ground truth |
| `fetch_msmarco.py` | MS MARCO v1 passages, queries, qrels, TREC DL'19/'20, the train splits |
| `embed.py` | arctic-embed-m-v1.5 embeddings of the 8.8M passages and the query sets (768-d and 256-d) |
| `embed_queries.py` | the same recipe for a workload's query file (imports `embed.py`) |
| `gt.py`, `gt_all.sh` | exact top-100 by inner product for every query set, 768-d and 256-d |
| `gt_check.py` | float64, Rust and noise checks of `gt.py` (`results/gt/`) |
| `eval_run.py` | nDCG@10, MRR@10, recall, paired bootstrap deltas, exact baselines |
| `test_eval_run.py` | `eval_run.py` against `pytrec_eval` and hand cases |

**Agent workloads, E2** ([workloads.md](../docs/workloads.md))

| | |
|---|---|
| `fetch_workloads.py` | DeepResearchGym logs, TREC RAG 2025 topics, BrowseComp-Plus questions and runs |
| `drg.py` | DeepResearchGym statistics and the `drg` workload |
| `decompose.py` | research questions to w sub-queries with a local model, plus shuffled controls |
| `knn_workload.py` | kNN-cluster rounds from the load pool and their shuffled control |
| `workload_manifest.py` | validates every tasks file and pairs it with its query matrix |
| `overlap.py` | probed-list overlap per round (the T4 gate) |

**Engine sweeps, B2 and B5** ([b2.md](../docs/results/b2.md), [b5.md](../docs/results/b5.md))

| | |
|---|---|
| `tier2_bits_whatif.py` | numpy cross-check of the tier-2 ceiling test at 4 to 8 bits |
| `b5_sweep.sh` | `bench index` over nprobe and k′ on every saved MS MARCO index |
| `b5_report.py` | build, sweep and cheapest-configuration summaries (`results/b5/`) |
| `b5_eval.py` | nDCG@10 and MRR@10 of engine configurations against exact search |
| `routing_recall.py` | share of each query's true top-k in the best nprobe lists |

**Load harness and baseline, E1 and E3** ([eval.md](../docs/eval.md), [e3.md](../docs/results/e3.md))

| | |
|---|---|
| `analyze_load.py` | round, task and query latencies of a `load` run, A/A comparison, ideal-queue replay |
| `test_analyze_load.py` | tests of `analyze_load.py` (queueing results, pooling, bootstrap) |
| `machine_guard.py` | refuses to time on a machine state that distorts latency; pinning on Linux |
| `e3_runs.py`, `e3_report.py` | the E3 grid driver, then pooling, tables, replays and plots (`results/e3/`) |
| `faiss_compare.py` | FAISS IVF-PQ fast-scan and IVF-RaBitQ at equal bytes against onebit |

**Tail-latency studies, T1 to T4** ([t1.md](../docs/results/t1.md), [t2.md](../docs/results/t2.md), [t4.md](../docs/results/t4.md), [budget_learned.md](../docs/engine/budget_learned.md), [p2.md](../docs/results/p2.md))

| | |
|---|---|
| `t2_build.sh`, `t2_sweep.sh` | boundary-replicated builds and their recall and work sweeps |
| `t2_report.py`, `t2_eval.py` | T2 at equal recall (`results/t2/`) and its relevance check |
| `t2_oracle.py` | how much routing recall a second list can buy at all |
| `t2_runs.py`, `t2ab_report.py` | the timed T2 A/B under load (`results/linux/t2ab/`) |
| `budget_labels.py`, `budget_train.py`, `budget_eval.py`, `budget_common.py` | T3, the learned probe budget, offline (`results/t3/`) |
| `t1_runs.py`, `t1_report.py` | scheduling and admission control under load, and the replays made before it (`results/linux/t1/`, `results/t1/`) |
| `t4_roundbench.py` | single-thread microbenchmark of the batched scan on real rounds |
| `t4_runs.py`, `t4_report.py` | the batched scan under load, the balanced split's acceptance test (`results/linux/t4/`, `results/t4/`) |

**Linux bare metal, P2** ([cloud/README.md](cloud/README.md)): `bundle.sh` stages and uploads code and data,
`remote_setup.sh` tunes the server, `run_all.sh` runs the tests and every timed grid in order, `watch.sh`
follows it, `pull.sh` copies the results back into `results/linux/`.
