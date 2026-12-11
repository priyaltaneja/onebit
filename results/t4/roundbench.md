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
