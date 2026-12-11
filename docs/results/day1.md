# Day 1: exact search and Matryoshka truncation (dbpedia-100k, Apple M5, 1 core)

> Stage notebook for onebit. Moved out of the top-level README on 2026-12-11; the text is unchanged apart from heading levels and link paths. Paths in code spans are relative to the repository root. Numbers are as measured at this stage: later corrections are listed under [What I got wrong](../../README.md#what-i-got-wrong) in the README. [All stages](README.md).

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
