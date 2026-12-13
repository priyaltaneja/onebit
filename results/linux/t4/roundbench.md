Machine state: Linux, pinned to CPUs [6, 7, 8, 9], governor ['performance'], isolated 6-9, SMT off, boost on. git 7344932-dirty, kernel avx2.

**One thread, nprobe 220, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 4 | 0.442 | 0.446 | 13.14 | 12.45 (5.2%) | 12.27 (6.6%) | 12.28 (6.5%) | 8.8% | 6.5% |
| trecrag, shuffled | 4 | 0.275 | 0.280 | 13.16 | 12.84 (2.4%) | 12.71 (3.4%) | 12.71 (3.4%) | 5.0% | 3.4% |
| trecrag, real | 8 | 0.631 | 0.634 | 26.19 | 24.16 (7.7%) | 23.76 (9.3%) | 23.76 (9.3%) | 12.3% | 9.3% |
| trecrag, shuffled | 8 | 0.454 | 0.459 | 26.34 | 25.18 (4.4%) | 24.80 (5.8%) | 24.79 (5.9%) | 8.3% | 5.9% |
| trecrag, real | 16 | 0.765 | 0.766 | 52.08 | 46.95 (9.8%) | 46.21 (11.3%) | 46.20 (11.3%) | 14.5% | 11.3% |
| trecrag, shuffled | 16 | 0.624 | 0.628 | 52.53 | 49.07 (6.6%) | 48.15 (8.3%) | 48.16 (8.3%) | 11.3% | 8.3% |
| bcp, real | 4 | 0.466 | 0.466 | 12.96 | 12.32 (4.9%) | 12.12 (6.5%) | 12.13 (6.4%) | 8.6% | 6.4% |
| bcp, shuffled | 4 | 0.326 | 0.322 | 12.99 | 12.66 (2.5%) | 12.52 (3.6%) | 12.51 (3.7%) | 5.1% | 3.7% |
| bcp, real | 8 | 0.656 | 0.654 | 25.87 | 23.83 (7.9%) | 23.41 (9.5%) | 23.44 (9.4%) | 12.1% | 9.4% |
| bcp, shuffled | 8 | 0.511 | 0.505 | 25.91 | 24.81 (4.3%) | 24.39 (5.9%) | 24.39 (5.9%) | 7.9% | 5.9% |
| bcp, real | 16 | 0.787 | 0.785 | 51.59 | 46.30 (10.2%) | 45.52 (11.8%) | 45.53 (11.7%) | 14.7% | 11.7% |
| bcp, shuffled | 16 | 0.660 | 0.653 | 51.93 | 48.42 (6.8%) | 47.44 (8.6%) | 47.42 (8.7%) | 11.0% | 8.7% |

**One thread, nprobe 256, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 8 | 0.644 | 0.647 | 28.85 | 26.38 (8.6%) | 26.01 (9.9%) | 26.00 (9.9%) | 12.4% | 9.9% |
| trecrag, shuffled | 8 | 0.481 | 0.487 | 28.88 | 27.55 (4.6%) | 27.13 (6.1%) | 27.12 (6.1%) | 8.4% | 6.1% |
| bcp, real | 8 | 0.666 | 0.664 | 28.54 | 26.10 (8.6%) | 25.60 (10.3%) | 25.57 (10.4%) | 13.0% | 10.4% |
| bcp, shuffled | 8 | 0.532 | 0.526 | 28.59 | 27.13 (5.1%) | 26.58 (7.0%) | 26.57 (7.1%) | 9.1% | 7.1% |

**w = 1** (`search` vs `search_round` with one query; ms per query, mean over queries of the median repeat; in brackets the lowest and highest per-repeat mean, i.e. each arm's spread against itself)

| queries | nprobe | search | search_round | ratio |
|---|---|---|---|---|
| 840 (trecrag) | 220 | 3.2668 [3.2745, 3.2765] | 3.2677 [3.2748, 3.2788] | 1.0003 |
