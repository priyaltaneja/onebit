# T4 what-if: predicted round latency with the burst-batched scan

**A prediction, not a measurement.** Each row replays the recorded release times and per-sub-query service times of E3's FIFO runs (decomposed sub-query rounds and their shuffled controls, burst, c = 3, nprobe 256, k′ 2000; five seeds pooled, ≈ 10.6k rounds per point; Mac, provisional absolutes) through an ideal 3-server FIFO queue (`analyze_load.simulate_fifo`), once as recorded and once with **grouped service**: every round's sub-queries in consecutive groups of g, one job per group on one worker, lasting the sum of its members' recorded service times × (1 − saving), all members done together. That is what `load --engine batched --group g` does (docs/eval.md §7c). The rows **balanced** are `--group balanced`: the round cut into min(c, w) near-equal parts (2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8), each part one job (§4). The rows **scope = queue** are the cross-round variant (`--group-scope queue`): an ideal queue in which a free server takes the next up to g released sub-queries of *any* round. A one-round group is credited the saving of its own rounds, a group of two whole rounds the saving measured for exactly that (§1b). Times in ms. Changes are relative to the replayed baseline of the same row and are given as **median of the five per-seed changes (lowest to highest seed); change of the pooled percentile**. The per-seed median is the paired comparison the timed grid makes and the number to read; the pooled percentile of five seeds is set by the worst seed (a stall in one E3 seed owns the pooled p99), so its change can lie outside the seeds' range.

What the replay cannot show: (1) the service times are the ones recorded with three workers scanning at once at that load, and the saving was measured on one thread; with four threads the roundbench saving was larger (15.8% against 13.6% at w = 8), so memory-bandwidth relief is not credited; (2) E3 ran at nprobe 256, the T4 grid at 220; (3) a lighter queue also shortens the single services (E3: service p50 grows ~1.5× from ρ 0.3 to 0.9), which favours batching and is not credited either.

## 1. The saving per group (measured, one thread)

`uv run scripts/t4_report.py savings`: roundbench at nprobe 220, k′ 2000, on the load test's rounds cut into the groups a worker is handed (groups of g out of rounds of w; g = w is the whole round; for g = 3 the whole groups of three only, two per round of 8 and one per round of 4). Machine state: clean (AC, Low Power Mode off, caffeinated).

| rounds | w | group of | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| trecrag, real | 4 | 2 | 210 | 2.42 | 2.26 | 6.4% | 0.235 |
| trecrag, real | 4 | 3 | 105 | 3.63 | 3.28 | 9.6% | 0.356 |
| trecrag, real | 4 | 4 | 105 | 4.80 | 4.26 | 11.2% | 0.442 |
| trecrag, real | 8 | 2 | 420 | 2.40 | 2.24 | 6.5% | 0.242 |
| trecrag, real | 8 | 3 | 210 | 3.61 | 3.27 | 9.3% | 0.369 |
| trecrag, real | 8 | 4 | 210 | 4.79 | 4.21 | 12.1% | 0.455 |
| trecrag, real | 8 | 8 | 105 | 9.58 | 8.16 | 14.9% | 0.631 |
| trecrag, shuffled | 4 | 2 | 210 | 2.42 | 2.36 | 2.8% | 0.112 |
| trecrag, shuffled | 4 | 3 | 105 | 3.63 | 3.44 | 5.1% | 0.211 |
| trecrag, shuffled | 4 | 4 | 105 | 4.83 | 4.52 | 6.5% | 0.275 |
| trecrag, shuffled | 8 | 2 | 420 | 2.41 | 2.34 | 2.9% | 0.121 |
| trecrag, shuffled | 8 | 3 | 210 | 3.63 | 3.43 | 5.3% | 0.207 |
| trecrag, shuffled | 8 | 4 | 210 | 4.85 | 4.49 | 7.5% | 0.274 |
| trecrag, shuffled | 8 | 8 | 105 | 9.66 | 8.62 | 10.7% | 0.454 |
| bcp, real | 4 | 2 | 210 | 2.33 | 2.18 | 6.2% | 0.247 |
| bcp, real | 4 | 3 | 105 | 3.50 | 3.17 | 9.5% | 0.378 |
| bcp, real | 4 | 4 | 105 | 4.64 | 4.10 | 11.7% | 0.466 |
| bcp, real | 8 | 2 | 420 | 2.31 | 2.18 | 5.9% | 0.244 |
| bcp, real | 8 | 3 | 210 | 3.48 | 3.16 | 9.2% | 0.379 |
| bcp, real | 8 | 4 | 210 | 4.63 | 4.11 | 11.4% | 0.464 |
| bcp, real | 8 | 8 | 105 | 9.26 | 7.86 | 15.2% | 0.656 |
| bcp, shuffled | 4 | 2 | 210 | 2.35 | 2.26 | 3.9% | 0.143 |
| bcp, shuffled | 4 | 3 | 105 | 3.50 | 3.29 | 5.9% | 0.242 |
| bcp, shuffled | 4 | 4 | 105 | 4.69 | 4.32 | 7.8% | 0.326 |
| bcp, shuffled | 8 | 2 | 420 | 2.42 | 2.33 | 3.7% | 0.148 |
| bcp, shuffled | 8 | 3 | 210 | 3.65 | 3.44 | 6.0% | 0.252 |
| bcp, shuffled | 8 | 4 | 210 | 4.97 | 4.56 | 8.2% | 0.330 |
| bcp, shuffled | 8 | 8 | 105 | 9.96 | 8.81 | 11.5% | 0.511 |

## 1b. The saving of a cross-round group (measured, one thread)

`uv run scripts/t4_report.py savings-cross`: roundbench at nprobe 220, k′ 2000, on consecutive rounds of the load test joined in pairs: the group a worker is handed with `--group-scope queue` and g = 2w when two rounds are queued. Consecutive rounds are different tasks. Machine state: AC power, Low Power Mode off, caffeinated (still a laptop: provisional). The last column is the saving of one whole round of w from §1, for comparison (taken in another session).

| rounds | w | group | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction | one round of w (§1) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| trecrag, real | 4 | 2 rounds = 8 sub-queries | 52 | 9.58 | 8.43 | 12.0% | 0.562 | 11.2% |
| trecrag, real | 8 | 2 rounds = 16 sub-queries | 52 | 19.03 | 16.11 | 15.3% | 0.724 | 14.9% |
| trecrag, shuffled | 4 | 2 rounds = 8 sub-queries | 52 | 9.61 | 8.77 | 8.7% | 0.452 | 6.5% |
| trecrag, shuffled | 8 | 2 rounds = 16 sub-queries | 52 | 19.18 | 16.80 | 12.4% | 0.627 | 10.7% |
| bcp, real | 4 | 2 rounds = 8 sub-queries | 105 | 9.39 | 8.37 | 10.9% | 0.581 | 11.7% |
| bcp, real | 8 | 2 rounds = 16 sub-queries | 105 | 18.73 | 15.88 | 15.2% | 0.738 | 15.2% |
| bcp, shuffled | 4 | 2 rounds = 8 sub-queries | 105 | 9.23 | 8.39 | 9.1% | 0.511 | 7.8% |
| bcp, shuffled | 8 | 2 rounds = 16 sub-queries | 105 | 18.54 | 16.35 | 11.8% | 0.665 | 11.5% |

Joining a second, unrelated round adds -0.8 to 0.8 points of saving for real rounds: the second round shares lists with the first only at the chance rate, while its own members already shared with each other.


## 2. Predicted round latency

- **baseline**: the recorded queue (one sub-query per dequeue).
- **scan only**: every service × (1 − saving of a whole round), no grouping: what the saving would be worth if it cost nothing. Not buildable (the saving exists only inside a group); an optimistic bound.
- **g = …**: grouped service as built. **grouping only** is the same with saving 0 (the control arm `coded-g4`): what handing a worker several sub-queries costs by itself.

- **scope = queue**: cross-round groups, for the arms of the grid (g = 4 everywhere; g = 2w where the scope can change the groups). In brackets the savings credited, the mean group size the replay formed and the share of its multi-member groups that span rounds. Its **grouping only** is the same queue with no saving.

| rounds | w | ρ | rounds | baseline p50 / p95 / p99 (pooled) | scan only: Δp95, Δp99 (seed median) | arm (service saved) | p50 / p95 / p99 (pooled) | Δ p50 (seed median) | Δ p95: seed median (range); pooled | Δ p99: seed median (range); pooled | grouping only: Δp95 (seed median) |
|---|---:|---:|---:|---|---|---|---|---:|---|---|---:|
| trecrag, real | 4 | 0.3 | 10608 | 5.8 / 9.1 / 12.8 | -13%, -15% (−11.2%) | batched g = 2 (−6.4%) | 5.7 / 10.6 / 14.8 | -2% | +17% (+13 to +24); +17% | +15% (+3 to +17); +16% | +27% |
| | | | | | | batched g = 4 (−11.2%) | 10.4 / 15.4 / 19.2 | +78% | +53% (+46 to +70); +69% | +37% (+27 to +62); +50% | +76% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.4% of 2) | 5.6 / 8.8 / 12.5 | -4% | -4% (-4 to -2); -3% | -4% (-5 to -0); -2% | +2% |
| | | | | | | batched g = 4, scope = queue (−11.2% one round; group 4.00, 0% x-round) | 10.4 / 15.4 / 19.2 | +78% | +53% (+46 to +70); +69% | +37% (+27 to +62); +50% | +76% |
| | | | | | | batched g = 8, scope = queue (−11.2% one round, −12.0% two; group 4.01, 0% x-round) | 10.4 / 15.5 / 20.5 | +78% | +53% (+46 to +70); +69% | +37% (+30 to +69); +60% | +76% |
| trecrag, real | 4 | 0.5 | 10631 | 6.5 / 12.1 / 17.2 | -15%, -17% (−11.2%) | batched g = 2 (−6.4%) | 6.7 / 13.5 / 17.2 | -2% | +10% (+3 to +17); +11% | -0% (-3 to +1); +0% | +21% |
| | | | | | | batched g = 4 (−11.2%) | 11.1 / 16.0 / 20.6 | +78% | +26% (+22 to +38); +33% | +18% (+10 to +26); +20% | +48% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.4% of 2) | 6.4 / 11.4 / 16.3 | -4% | -5% (-7 to -5); -6% | -5% (-6 to -3); -5% | -0% |
| | | | | | | batched g = 4, scope = queue (−11.2% one round; group 4.00, 0% x-round) | 11.1 / 16.0 / 20.6 | +78% | +26% (+22 to +38); +33% | +18% (+10 to +26); +20% | +48% |
| | | | | | | batched g = 8, scope = queue (−11.2% one round, −12.0% two; group 4.04, 1% x-round) | 11.1 / 16.2 / 28.8 | +78% | +26% (+24 to +37); +34% | +71% (+55 to +88); +68% | +51% |
| trecrag, real | 4 | 0.7 | 10642 | 9.0 / 67.7 / 932.6 | -26%, -25% (−11.2%) | batched g = 2 (−6.4%) | 9.8 / 33.1 / 679.7 | +7% | -8% (-27 to -1); -51% | -14% (-20 to -0); -27% | +10% |
| | | | | | | batched g = 4 (−11.2%) | 15.2 / 30.9 / 495.1 | +57% | -2% (-47 to +19); -54% | -18% (-31 to +14); -47% | +29% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.4% of 2) | 8.6 / 43.2 / 796.1 | -5% | -9% (-15 to -6); -36% | -8% (-15 to -6); -15% | +0% |
| | | | | | | batched g = 4, scope = queue (−11.2% one round; group 4.00, 0% x-round) | 15.2 / 30.9 / 495.1 | +57% | -2% (-47 to +19); -54% | -18% (-31 to +14); -47% | +29% |
| | | | | | | batched g = 8, scope = queue (−11.2% one round, −12.0% two; group 4.30, 8% x-round) | 15.2 / 42.1 / 478.8 | +57% | +40% (-49 to +63); -38% | +10% (-26 to +60); -49% | +74% |
| trecrag, real | 4 | 0.8 | 10629 | 11.8 / 65.5 / 159.0 | -29%, -33% (−11.2%) | batched g = 2 (−6.4%) | 13.0 / 39.5 / 74.0 | +11% | -12% (-54 to -9); -40% | -16% (-54 to -9); -53% | +7% |
| | | | | | | batched g = 4 (−11.2%) | 16.5 / 37.0 / 61.6 | +41% | -6% (-64 to -4); -43% | -14% (-61 to -12); -61% | +25% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.4% of 2) | 11.0 / 49.7 / 104.4 | -8% | -11% (-34 to -9); -24% | -11% (-34 to -9); -34% | -0% |
| | | | | | | batched g = 4, scope = queue (−11.2% one round; group 4.00, 0% x-round) | 16.5 / 37.0 / 61.6 | +41% | -6% (-64 to -4); -43% | -14% (-61 to -12); -61% | +25% |
| | | | | | | batched g = 8, scope = queue (−11.2% one round, −12.0% two; group 4.48, 12% x-round) | 16.4 / 48.0 / 71.2 | +40% | +28% (-57 to +36); -27% | +5% (-55 to +16); -55% | +60% |
| trecrag, real | 4 | 0.9 | 10648 | 16.2 / 131.0 / 352.7 | -38%, -43% (−11.2%) | batched g = 2 (−6.4%) | 15.6 / 62.4 / 178.9 | -7% | -20% (-50 to -13); -52% | -25% (-34 to -10); -49% | +5% |
| | | | | | | batched g = 4 (−11.2%) | 18.0 / 50.1 / 89.0 | +5% | -27% (-77 to -9); -62% | -35% (-53 to -15); -75% | +13% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.4% of 2) | 14.2 / 92.8 / 267.7 | -12% | -12% (-24 to -11); -29% | -14% (-17 to -7); -24% | +1% |
| | | | | | | batched g = 4, scope = queue (−11.2% one round; group 4.00, 0% x-round) | 18.0 / 50.1 / 89.0 | +5% | -27% (-77 to -9); -62% | -35% (-53 to -15); -75% | +13% |
| | | | | | | batched g = 8, scope = queue (−11.2% one round, −12.0% two; group 4.79, 20% x-round) | 17.9 / 57.6 / 94.3 | +4% | -13% (-75 to +15); -56% | -29% (-52 to -1); -73% | +34% |
| trecrag, real | 8 | 0.3 | 10614 | 8.3 / 14.6 / 20.0 | -18%, -19% (−14.9%) | batched g = 2 (−6.5%) | 9.6 / 14.7 / 19.2 | +21% | -4% (-6 to +0); +1% | -5% (-6 to +8); -4% | +3% |
| | | | | | | batched g = 4 (−12.1%) | 10.1 / 17.3 / 22.2 | +21% | +16% (+15 to +20); +18% | +11% (+7 to +28); +11% | +35% |
| | | | | | | batched g = 8 (−14.9%) | 17.7 / 24.6 / 29.8 | +124% | +66% (+47 to +78); +69% | +32% (+30 to +107); +49% | +95% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.3% of 3, −6.5% of 2) | 7.8 / 13.2 / 18.1 | -6% | -11% (-11 to -4); -10% | -11% (-13 to +9); -10% | +1% |
| | | | | | | batched g = 4, scope = queue (−12.1% one round; group 4.00, 0% x-round) | 10.1 / 17.3 / 22.2 | +21% | +16% (+15 to +20); +18% | +11% (+7 to +28); +11% | +35% |
| | | | | | | batched g = 16, scope = queue (−14.9% one round, −15.3% two; group 8.01, 0% x-round) | 17.7 / 24.7 / 30.1 | +124% | +66% (+47 to +78); +69% | +37% (+31 to +107); +50% | +95% |
| trecrag, real | 8 | 0.5 | 10606 | 9.6 / 20.8 / 32.1 | -20%, -24% (−14.9%) | batched g = 2 (−6.5%) | 11.3 / 19.9 / 30.2 | +21% | -5% (-7 to -3); -5% | -6% (-23 to -2); -6% | +5% |
| | | | | | | batched g = 4 (−12.1%) | 11.6 / 22.7 / 30.4 | +19% | +10% (+7 to +12); +9% | -5% (-39 to +2); -5% | +28% |
| | | | | | | batched g = 8 (−14.9%) | 20.5 / 29.7 / 38.0 | +120% | +37% (+28 to +51); +42% | +16% (-27 to +25); +18% | +67% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.3% of 3, −6.5% of 2) | 8.9 / 18.5 / 27.6 | -8% | -12% (-12 to -11); -11% | -16% (-32 to -13); -14% | +1% |
| | | | | | | batched g = 4, scope = queue (−12.1% one round; group 4.00, 0% x-round) | 11.6 / 22.7 / 30.4 | +19% | +10% (+7 to +12); +9% | -5% (-39 to +2); -5% | +28% |
| | | | | | | batched g = 16, scope = queue (−14.9% one round, −15.3% two; group 8.07, 1% x-round) | 20.5 / 29.8 / 51.2 | +120% | +37% (+28 to +53); +43% | +49% (-3 to +70); +59% | +71% |
| trecrag, real | 8 | 0.7 | 10604 | 14.6 / 48.6 / 102.7 | -30%, -33% (−14.9%) | batched g = 2 (−6.5%) | 16.2 / 41.4 / 72.5 | +7% | -10% (-32 to -8); -15% | -17% (-38 to -8); -29% | +3% |
| | | | | | | batched g = 4 (−12.1%) | 17.0 / 40.1 / 63.2 | +14% | -12% (-42 to -5); -18% | -19% (-51 to -8); -39% | +13% |
| | | | | | | batched g = 8 (−14.9%) | 28.7 / 47.7 / 70.2 | +90% | +6% (-33 to +16); -2% | -6% (-49 to +5); -32% | +43% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.3% of 3, −6.5% of 2) | 13.0 / 37.8 / 63.9 | -14% | -19% (-41 to -17); -22% | -24% (-47 to -16); -38% | +1% |
| | | | | | | batched g = 4, scope = queue (−12.1% one round; group 4.00, 0% x-round) | 17.0 / 40.1 / 63.2 | +14% | -12% (-42 to -5); -18% | -19% (-51 to -8); -39% | +13% |
| | | | | | | batched g = 16, scope = queue (−14.9% one round, −15.3% two; group 8.38, 5% x-round) | 28.7 / 66.5 / 94.7 | +90% | +40% (-9 to +57); +37% | +28% (-33 to +57); -8% | +104% |
| trecrag, real | 8 | 0.8 | 10612 | 20.0 / 76.2 / 189.0 | -38%, -38% (−14.9%) | batched g = 2 (−6.5%) | 18.4 / 59.1 / 116.4 | -10% | -16% (-44 to -11); -22% | -18% (-39 to -13); -38% | +3% |
| | | | | | | batched g = 4 (−12.1%) | 21.0 / 51.7 / 81.0 | +4% | -22% (-61 to -15); -32% | -24% (-60 to -23); -57% | +13% |
| | | | | | | batched g = 8 (−14.9%) | 30.1 / 57.7 / 84.6 | +47% | -7% (-58 to -2); -24% | -19% (-61 to -16); -55% | +30% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.3% of 3, −6.5% of 2) | 16.5 / 53.4 / 94.2 | -19% | -25% (-56 to -18); -30% | -25% (-47 to -21); -50% | +0% |
| | | | | | | batched g = 4, scope = queue (−12.1% one round; group 4.00, 0% x-round) | 21.0 / 51.7 / 81.0 | +4% | -22% (-61 to -15); -32% | -24% (-60 to -23); -57% | +13% |
| | | | | | | batched g = 16, scope = queue (−14.9% one round, −15.3% two; group 8.72, 9% x-round) | 30.1 / 79.6 / 105.8 | +47% | +34% (-46 to +37); +4% | +2% (-49 to +16); -44% | +77% |
| trecrag, real | 8 | 0.9 | 10629 | 25.2 / 108.9 / 316.0 | -45%, -42% (−14.9%) | batched g = 2 (−6.5%) | 22.2 / 81.2 / 183.7 | -12% | -21% (-42 to -15); -25% | -21% (-47 to -14); -42% | +2% |
| | | | | | | batched g = 4 (−12.1%) | 24.7 / 63.8 / 122.7 | -1% | -32% (-62 to -23); -41% | -30% (-66 to -24); -61% | +9% |
| | | | | | | batched g = 8 (−14.9%) | 31.5 / 67.2 / 113.7 | +27% | -26% (-65 to -17); -38% | -29% (-68 to -21); -64% | +23% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.3% of 3, −6.5% of 2) | 20.2 / 70.5 / 150.7 | -20% | -30% (-52 to -24); -35% | -29% (-57 to -20); -52% | +0% |
| | | | | | | batched g = 4, scope = queue (−12.1% one round; group 4.00, 0% x-round) | 24.7 / 63.8 / 122.7 | -1% | -32% (-62 to -23); -41% | -30% (-66 to -24); -61% | +9% |
| | | | | | | batched g = 16, scope = queue (−14.9% one round, −15.3% two; group 9.10, 14% x-round) | 31.3 / 86.5 / 130.1 | +27% | -1% (-60 to +13); -21% | -14% (-63 to -6); -59% | +50% |
| trecrag, shuffled | 4 | 0.3 | 10608 | 5.8 / 8.9 / 12.0 | -7%, -8% (−6.5%) | batched g = 2 (−2.8%) | 5.9 / 10.8 / 14.3 | +2% | +24% (+22 to +26); +21% | +21% (+15 to +22); +19% | +27% |
| | | | | | | batched g = 4 (−6.5%) | 11.1 / 16.2 / 18.2 | +88% | +60% (+54 to +68); +81% | +51% (+39 to +71); +52% | +71% |
| | | | | | | batched balanced, 2 + 1 + 1 (−2.8% of 2) | 5.8 / 8.9 / 11.9 | -1% | -1% (-1 to +0); -1% | -1% (-2 to +2); -1% | +2% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 11.1 / 16.2 / 18.2 | +88% | +60% (+54 to +68); +81% | +51% (+39 to +71); +52% | +71% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −8.7% two; group 4.01, 0% x-round) | 11.1 / 16.2 / 18.7 | +88% | +60% (+54 to +68); +82% | +67% (+42 to +80); +56% | +72% |
| trecrag, shuffled | 4 | 0.5 | 10631 | 6.0 / 10.2 / 14.7 | -9%, -9% (−6.5%) | batched g = 2 (−2.8%) | 6.3 / 12.0 / 16.2 | +1% | +22% (+20 to +23); +18% | +5% (+3 to +7); +10% | +25% |
| | | | | | | batched g = 4 (−6.5%) | 11.2 / 16.0 / 18.9 | +88% | +43% (+37 to +49); +58% | +30% (+23 to +36); +29% | +54% |
| | | | | | | batched balanced, 2 + 1 + 1 (−2.8% of 2) | 6.0 / 10.0 / 14.3 | -1% | -2% (-3 to -2); -2% | -2% (-3 to -1); -2% | +0% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 11.2 / 16.0 / 18.9 | +88% | +43% (+37 to +49); +58% | +30% (+23 to +36); +29% | +54% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −8.7% two; group 4.04, 1% x-round) | 11.2 / 16.2 / 26.2 | +88% | +44% (+39 to +49); +59% | +81% (+74 to +94); +78% | +55% |
| trecrag, shuffled | 4 | 0.7 | 10642 | 8.7 / 23.1 / 40.7 | -14%, -17% (−6.5%) | batched g = 2 (−2.8%) | 9.9 / 23.8 / 38.4 | +22% | +3% (-3 to +5); +3% | -2% (-11 to +6); -6% | +10% |
| | | | | | | batched g = 4 (−6.5%) | 15.9 / 26.9 / 40.1 | +80% | +15% (+5 to +27); +16% | +5% (-21 to +17); -2% | +31% |
| | | | | | | batched balanced, 2 + 1 + 1 (−2.8% of 2) | 8.7 / 22.3 / 38.6 | -1% | -3% (-6 to -2); -4% | -5% (-6 to -4); -5% | +1% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 15.9 / 26.9 / 40.1 | +80% | +15% (+5 to +27); +16% | +5% (-21 to +17); -2% | +31% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −8.7% two; group 4.25, 6% x-round) | 15.9 / 37.4 / 50.4 | +79% | +58% (+36 to +77); +62% | +27% (-4 to +65); +24% | +81% |
| trecrag, shuffled | 4 | 0.8 | 10629 | 10.4 / 41.2 / 74.3 | -22%, -18% (−6.5%) | batched g = 2 (−2.8%) | 12.3 / 39.3 / 68.1 | +16% | -3% (-9 to +24); -5% | -6% (-8 to +4); -8% | +6% |
| | | | | | | batched g = 4 (−6.5%) | 17.1 / 39.7 / 63.9 | +49% | -5% (-9 to +43); -4% | -14% (-17 to +37); -14% | +18% |
| | | | | | | batched balanced, 2 + 1 + 1 (−2.8% of 2) | 10.4 / 39.0 / 70.3 | -2% | -5% (-6 to -0); -5% | -5% (-6 to -1); -5% | +1% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 17.1 / 39.7 / 63.9 | +49% | -5% (-9 to +43); -4% | -14% (-17 to +37); -14% | +18% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −8.7% two; group 4.47, 12% x-round) | 17.0 / 49.4 / 72.7 | +48% | +17% (+6 to +47); +20% | -2% (-8 to +55); -2% | +47% |
| trecrag, shuffled | 4 | 0.9 | 10648 | 15.5 / 55.1 / 93.8 | -30%, -24% (−6.5%) | batched g = 2 (−2.8%) | 16.6 / 49.4 / 81.0 | +6% | -8% (-13 to -4); -10% | -7% (-15 to -6); -14% | +5% |
| | | | | | | batched g = 4 (−6.5%) | 19.5 / 46.9 / 73.8 | +24% | -14% (-26 to +2); -15% | -13% (-27 to -9); -21% | +17% |
| | | | | | | batched balanced, 2 + 1 + 1 (−2.8% of 2) | 14.7 / 50.9 / 86.3 | -5% | -7% (-9 to -6); -7% | -7% (-12 to -4); -8% | +0% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 19.5 / 46.9 / 73.8 | +24% | -14% (-26 to +2); -15% | -13% (-27 to -9); -21% | +17% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −8.7% two; group 4.89, 22% x-round) | 19.2 / 54.6 / 79.0 | +22% | +2% (-21 to +24); -1% | -7% (-30 to +2); -16% | +41% |
| trecrag, shuffled | 8 | 0.3 | 10614 | 8.7 / 14.6 / 19.9 | -14%, -14% (−10.7%) | batched g = 2 (−2.9%) | 10.3 / 15.5 / 19.7 | +25% | +0% (-3 to +3); +6% | -1% (-2 to -0); -1% | +3% |
| | | | | | | batched g = 4 (−7.5%) | 11.0 / 18.3 / 22.7 | +27% | +24% (+23 to +26); +25% | +16% (+9 to +22); +15% | +35% |
| | | | | | | batched g = 8 (−10.7%) | 19.0 / 25.5 / 31.2 | +132% | +67% (+52 to +82); +74% | +45% (+30 to +55); +57% | +87% |
| | | | | | | batched balanced, 3 + 3 + 2 (−5.3% of 3, −2.9% of 2) | 8.4 / 13.8 / 18.8 | -3% | -6% (-6 to -5); -6% | -6% (-8 to -5); -5% | +1% |
| | | | | | | batched g = 4, scope = queue (−7.5% one round; group 4.00, 0% x-round) | 11.0 / 18.3 / 22.7 | +27% | +24% (+23 to +26); +25% | +16% (+9 to +22); +15% | +35% |
| | | | | | | batched g = 16, scope = queue (−10.7% one round, −12.4% two; group 8.01, 0% x-round) | 19.0 / 25.5 / 31.4 | +132% | +67% (+52 to +83); +74% | +45% (+31 to +55); +58% | +87% |
| trecrag, shuffled | 8 | 0.5 | 10606 | 9.8 / 21.6 / 32.0 | -15%, -16% (−10.7%) | batched g = 2 (−2.9%) | 11.9 / 21.7 / 32.2 | +26% | -0% (-1 to +3); +1% | +1% (-1 to +3); +1% | +4% |
| | | | | | | batched g = 4 (−7.5%) | 12.6 / 25.0 / 33.7 | +27% | +15% (+14 to +18); +16% | +1% (+1 to +8); +5% | +28% |
| | | | | | | batched g = 8 (−10.7%) | 21.5 / 31.6 / 40.8 | +131% | +48% (+30 to +53); +47% | +25% (+23 to +43); +28% | +67% |
| | | | | | | batched balanced, 3 + 3 + 2 (−5.3% of 3, −2.9% of 2) | 9.6 / 20.2 / 29.6 | -3% | -7% (-7 to -6); -6% | -8% (-8 to -5); -7% | +1% |
| | | | | | | batched g = 4, scope = queue (−7.5% one round; group 4.00, 0% x-round) | 12.6 / 25.0 / 33.7 | +27% | +15% (+14 to +18); +16% | +1% (+1 to +8); +5% | +28% |
| | | | | | | batched g = 16, scope = queue (−10.7% one round, −12.4% two; group 8.07, 1% x-round) | 21.5 / 31.8 / 55.7 | +131% | +48% (+33 to +54); +47% | +70% (+62 to +85); +74% | +69% |
| trecrag, shuffled | 8 | 0.7 | 10604 | 14.7 / 45.0 / 76.9 | -22%, -25% (−10.7%) | batched g = 2 (−2.9%) | 16.9 / 43.8 / 70.7 | +11% | -3% (-6 to +1); -3% | -6% (-11 to -3); -8% | +4% |
| | | | | | | batched g = 4 (−7.5%) | 18.5 / 43.1 / 65.5 | +27% | -4% (-11 to +1); -4% | -10% (-21 to -6); -15% | +15% |
| | | | | | | batched g = 8 (−10.7%) | 30.5 / 50.4 / 70.5 | +100% | +14% (-1 to +24); +12% | -2% (-14 to +14); -8% | +38% |
| | | | | | | batched balanced, 3 + 3 + 2 (−5.3% of 3, −2.9% of 2) | 14.0 / 39.9 / 65.1 | -8% | -10% (-15 to -10); -11% | -13% (-23 to -11); -15% | -0% |
| | | | | | | batched g = 4, scope = queue (−7.5% one round; group 4.00, 0% x-round) | 18.5 / 43.1 / 65.5 | +27% | -4% (-11 to +1); -4% | -10% (-21 to -6); -15% | +15% |
| | | | | | | batched g = 16, scope = queue (−10.7% one round, −12.4% two; group 8.43, 5% x-round) | 30.4 / 70.2 / 92.5 | +100% | +60% (+37 to +72); +56% | +31% (+9 to +54); +20% | +93% |
| trecrag, shuffled | 8 | 0.8 | 10612 | 20.5 / 74.8 / 136.8 | -32%, -33% (−10.7%) | batched g = 2 (−2.9%) | 20.3 / 68.6 / 118.3 | -1% | -7% (-13 to -3); -8% | -10% (-13 to -5); -14% | +3% |
| | | | | | | batched g = 4 (−7.5%) | 23.8 / 62.2 / 98.7 | +16% | -13% (-30 to -4); -17% | -16% (-29 to -12); -28% | +12% |
| | | | | | | batched g = 8 (−10.7%) | 32.3 / 66.4 / 97.1 | +52% | -5% (-30 to +5); -11% | -11% (-30 to -8); -29% | +25% |
| | | | | | | batched balanced, 3 + 3 + 2 (−5.3% of 3, −2.9% of 2) | 18.5 / 62.9 / 105.8 | -9% | -17% (-24 to -10); -16% | -18% (-22 to -12); -23% | +1% |
| | | | | | | batched g = 4, scope = queue (−7.5% one round; group 4.00, 0% x-round) | 23.8 / 62.2 / 98.7 | +16% | -13% (-30 to -4); -17% | -16% (-29 to -12); -28% | +12% |
| | | | | | | batched g = 16, scope = queue (−10.7% one round, −12.4% two; group 8.85, 11% x-round) | 32.2 / 86.5 / 118.4 | +51% | +24% (-10 to +44); +16% | +10% (-20 to +17); -13% | +60% |
| trecrag, shuffled | 8 | 0.9 | 10629 | 27.6 / 266.3 / 451.5 | -35%, -45% (−10.7%) | batched g = 2 (−2.9%) | 26.2 / 190.1 / 357.9 | -3% | -12% (-22 to -8); -29% | -12% (-19 to -6); -21% | +2% |
| | | | | | | batched g = 4 (−7.5%) | 28.7 / 115.2 / 258.7 | +7% | -19% (-42 to -15); -57% | -27% (-40 to -14); -43% | +7% |
| | | | | | | batched g = 8 (−10.7%) | 34.5 / 99.7 / 205.9 | +29% | -16% (-54 to -9); -63% | -32% (-52 to -13); -54% | +21% |
| | | | | | | batched balanced, 3 + 3 + 2 (−5.3% of 3, −2.9% of 2) | 23.7 / 149.9 / 305.2 | -13% | -19% (-32 to -14); -44% | -23% (-29 to -12); -32% | +0% |
| | | | | | | batched g = 4, scope = queue (−7.5% one round; group 4.00, 0% x-round) | 28.7 / 115.2 / 258.7 | +7% | -19% (-42 to -15); -57% | -27% (-40 to -14); -43% | +7% |
| | | | | | | batched g = 16, scope = queue (−10.7% one round, −12.4% two; group 9.45, 18% x-round) | 34.2 / 111.5 / 203.7 | +28% | +5% (-55 to +16); -58% | -24% (-52 to +3); -55% | +48% |
| bcp, real | 4 | 0.3 | 10608 | 5.7 / 8.4 / 11.2 | -13%, -14% (−11.7%) | batched g = 2 (−6.2%) | 5.6 / 10.1 / 13.0 | -0% | +22% (+17 to +25); +20% | +13% (+7 to +19); +16% | +30% |
| | | | | | | batched g = 4 (−11.7%) | 10.2 / 13.8 / 15.4 | +76% | +64% (+37 to +73); +64% | +33% (+25 to +59); +37% | +86% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.2% of 2) | 5.5 / 8.1 / 10.7 | -4% | -4% (-5 to -2); -4% | -4% (-5 to -4); -4% | +2% |
| | | | | | | batched g = 4, scope = queue (−11.7% one round; group 4.00, 0% x-round) | 10.2 / 13.8 / 15.4 | +76% | +64% (+37 to +73); +64% | +33% (+25 to +59); +37% | +86% |
| | | | | | | batched g = 8, scope = queue (−11.7% one round, −10.9% two; group 4.01, 0% x-round) | 10.2 / 13.9 / 15.5 | +76% | +65% (+37 to +73); +64% | +35% (+26 to +60); +39% | +87% |
| bcp, real | 4 | 0.5 | 10631 | 5.8 / 9.8 / 13.9 | -15%, -16% (−11.7%) | batched g = 2 (−6.2%) | 5.8 / 11.1 / 15.0 | -1% | +17% (+12 to +20); +14% | +0% (-4 to +3); +8% | +26% |
| | | | | | | batched g = 4 (−11.7%) | 10.2 / 14.6 / 17.2 | +75% | +35% (+26 to +40); +49% | +24% (+10 to +27); +24% | +55% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.2% of 2) | 5.6 / 9.4 / 13.2 | -5% | -5% (-6 to -4); -4% | -5% (-8 to -4); -5% | +0% |
| | | | | | | batched g = 4, scope = queue (−11.7% one round; group 4.00, 0% x-round) | 10.2 / 14.6 / 17.2 | +75% | +35% (+26 to +40); +49% | +24% (+10 to +27); +24% | +55% |
| | | | | | | batched g = 8, scope = queue (−11.7% one round, −10.9% two; group 4.03, 1% x-round) | 10.2 / 14.7 / 22.9 | +75% | +35% (+26 to +41); +50% | +61% (+35 to +81); +65% | +55% |
| bcp, real | 4 | 0.7 | 10642 | 8.3 / 19.8 / 30.2 | -21%, -25% (−11.7%) | batched g = 2 (−6.2%) | 8.6 / 19.3 / 27.9 | +12% | -1% (-6 to +6); -2% | -6% (-14 to -0); -7% | +11% |
| | | | | | | batched g = 4 (−11.7%) | 14.3 / 22.1 / 29.4 | +69% | +9% (+2 to +20); +11% | -3% (-15 to +14); -3% | +37% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.2% of 2) | 7.9 / 18.4 / 27.6 | -5% | -7% (-8 to -6); -7% | -7% (-10 to -5); -9% | +0% |
| | | | | | | batched g = 4, scope = queue (−11.7% one round; group 4.00, 0% x-round) | 14.3 / 22.1 / 29.4 | +69% | +9% (+2 to +20); +11% | -3% (-15 to +14); -3% | +37% |
| | | | | | | batched g = 8, scope = queue (−11.7% one round, −10.9% two; group 4.18, 5% x-round) | 14.3 / 32.1 / 41.2 | +69% | +53% (+33 to +59); +62% | +40% (+6 to +63); +36% | +89% |
| bcp, real | 4 | 0.8 | 10629 | 9.8 / 28.5 / 47.9 | -31%, -36% (−11.7%) | batched g = 2 (−6.2%) | 11.1 / 26.0 / 39.5 | +11% | -11% (-13 to -5); -9% | -17% (-21 to -8); -18% | +8% |
| | | | | | | batched g = 4 (−11.7%) | 15.2 / 27.2 / 37.5 | +49% | -7% (-9 to +2); -5% | -23% (-28 to -9); -22% | +27% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.2% of 2) | 9.3 / 25.8 / 41.8 | -6% | -11% (-13 to -6); -10% | -12% (-16 to -7); -13% | -1% |
| | | | | | | batched g = 4, scope = queue (−11.7% one round; group 4.00, 0% x-round) | 15.2 / 27.2 / 37.5 | +49% | -7% (-9 to +2); -5% | -23% (-28 to -9); -22% | +27% |
| | | | | | | batched g = 8, scope = queue (−11.7% one round, −10.9% two; group 4.35, 9% x-round) | 15.1 / 38.3 / 48.4 | +48% | +30% (+27 to +46); +34% | +4% (-12 to +18); +1% | +63% |
| bcp, real | 4 | 0.9 | 10648 | 12.6 / 41.7 / 68.5 | -35%, -40% (−11.7%) | batched g = 2 (−6.2%) | 13.5 / 34.6 / 55.2 | +6% | -16% (-25 to -10); -17% | -19% (-32 to -9); -19% | +5% |
| | | | | | | batched g = 4 (−11.7%) | 16.1 / 33.3 / 48.8 | +26% | -17% (-30 to -11); -20% | -27% (-44 to -13); -29% | +21% |
| | | | | | | batched balanced, 2 + 1 + 1 (−6.2% of 2) | 11.6 / 36.3 / 61.1 | -9% | -11% (-19 to -11); -13% | -11% (-19 to -7); -11% | -0% |
| | | | | | | batched g = 4, scope = queue (−11.7% one round; group 4.00, 0% x-round) | 16.1 / 33.3 / 48.8 | +26% | -17% (-30 to -11); -20% | -27% (-44 to -13); -29% | +21% |
| | | | | | | batched g = 8, scope = queue (−11.7% one round, −10.9% two; group 4.60, 15% x-round) | 16.1 / 43.9 / 60.4 | +25% | +10% (-11 to +22); +5% | -4% (-34 to +5); -12% | +49% |
| bcp, real | 8 | 0.3 | 10614 | 7.6 / 13.3 / 17.9 | -18%, -20% (−15.2%) | batched g = 2 (−5.9%) | 9.0 / 13.7 / 17.3 | +21% | -2% (-5 to +8); +3% | -4% (-5 to -0); -4% | +5% |
| | | | | | | batched g = 4 (−11.4%) | 9.4 / 15.7 / 20.0 | +22% | +18% (+15 to +19); +18% | +13% (+7 to +15); +11% | +34% |
| | | | | | | batched g = 8 (−15.2%) | 16.6 / 22.6 / 28.2 | +122% | +67% (+44 to +88); +70% | +42% (+26 to +77); +57% | +98% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.2% of 3, −5.9% of 2) | 7.2 / 12.0 / 16.1 | -6% | -10% (-11 to -9); -10% | -11% (-11 to -9); -10% | +1% |
| | | | | | | batched g = 4, scope = queue (−11.4% one round; group 4.00, 0% x-round) | 9.4 / 15.7 / 20.0 | +22% | +18% (+15 to +19); +18% | +13% (+7 to +15); +11% | +34% |
| | | | | | | batched g = 16, scope = queue (−15.2% one round, −15.2% two; group 8.01, 0% x-round) | 16.6 / 22.7 / 28.4 | +122% | +67% (+44 to +88); +70% | +42% (+27 to +78); +58% | +98% |
| bcp, real | 8 | 0.5 | 10606 | 9.1 / 19.7 / 28.6 | -18%, -22% (−15.2%) | batched g = 2 (−5.9%) | 11.0 / 18.6 / 27.3 | +21% | -5% (-6 to -4); -6% | -4% (-6 to +1); -5% | +4% |
| | | | | | | batched g = 4 (−11.4%) | 11.1 / 21.2 / 28.5 | +20% | +14% (+9 to +15); +8% | -2% (-8 to +1); -0% | +31% |
| | | | | | | batched g = 8 (−15.2%) | 19.7 / 28.4 / 34.0 | +119% | +35% (+32 to +37); +44% | +22% (+11 to +27); +19% | +62% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.2% of 3, −5.9% of 2) | 8.4 / 17.3 / 24.8 | -8% | -10% (-12 to -9); -12% | -13% (-14 to -11); -13% | +1% |
| | | | | | | batched g = 4, scope = queue (−11.4% one round; group 4.00, 0% x-round) | 11.1 / 21.2 / 28.5 | +20% | +14% (+9 to +15); +8% | -2% (-8 to +1); -0% | +31% |
| | | | | | | batched g = 16, scope = queue (−15.2% one round, −15.2% two; group 8.05, 1% x-round) | 19.7 / 28.5 / 43.9 | +119% | +35% (+32 to +38); +45% | +57% (+49 to +79); +53% | +62% |
| bcp, real | 8 | 0.7 | 10604 | 12.2 / 34.8 / 57.6 | -30%, -31% (−15.2%) | batched g = 2 (−5.9%) | 13.5 / 32.3 / 51.4 | +15% | -8% (-9 to -2); -7% | -10% (-12 to -2); -11% | +6% |
| | | | | | | batched g = 4 (−11.4%) | 14.5 / 32.1 / 48.6 | +19% | -9% (-11 to +17); -8% | -15% (-18 to +2); -16% | +18% |
| | | | | | | batched g = 8 (−15.2%) | 23.2 / 39.0 / 54.7 | +103% | +8% (+5 to +46); +12% | -3% (-12 to +28); -5% | +45% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.2% of 3, −5.9% of 2) | 11.0 / 29.3 / 46.7 | -10% | -17% (-20 to -7); -16% | -19% (-20 to -8); -19% | +1% |
| | | | | | | batched g = 4, scope = queue (−11.4% one round; group 4.00, 0% x-round) | 14.5 / 32.1 / 48.6 | +19% | -9% (-11 to +17); -8% | -15% (-18 to +2); -16% | +18% |
| | | | | | | batched g = 16, scope = queue (−15.2% one round, −15.2% two; group 8.24, 3% x-round) | 23.2 / 52.5 / 76.2 | +103% | +46% (+32 to +54); +51% | +30% (+26 to +51); +32% | +104% |
| bcp, real | 8 | 0.8 | 10612 | 15.6 / 48.2 / 80.1 | -33%, -36% (−15.2%) | batched g = 2 (−5.9%) | 16.1 / 42.3 / 65.1 | +9% | -9% (-20 to -9); -12% | -14% (-23 to -9); -19% | +4% |
| | | | | | | batched g = 4 (−11.4%) | 17.5 / 40.2 / 58.5 | +13% | -14% (-26 to -10); -17% | -24% (-31 to -10); -27% | +13% |
| | | | | | | batched g = 8 (−15.2%) | 27.9 / 46.0 / 61.4 | +81% | -1% (-23 to +7); -5% | -16% (-33 to -1); -23% | +34% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.2% of 3, −5.9% of 2) | 13.3 / 38.2 / 59.5 | -16% | -19% (-29 to -18); -21% | -23% (-30 to -17); -26% | +0% |
| | | | | | | batched g = 4, scope = queue (−11.4% one round; group 4.00, 0% x-round) | 17.5 / 40.2 / 58.5 | +13% | -14% (-26 to -10); -17% | -24% (-31 to -10); -27% | +13% |
| | | | | | | batched g = 16, scope = queue (−15.2% one round, −15.2% two; group 8.48, 6% x-round) | 27.9 / 66.0 / 81.2 | +81% | +42% (+8 to +58); +37% | +14% (-19 to +40); +1% | +84% |
| bcp, real | 8 | 0.9 | 10629 | 21.8 / 72.9 / 132.5 | -45%, -46% (−15.2%) | batched g = 2 (−5.9%) | 19.7 / 57.8 / 103.7 | -9% | -19% (-27 to -13); -21% | -21% (-32 to -14); -22% | +3% |
| | | | | | | batched g = 4 (−11.4%) | 22.3 / 52.6 / 83.5 | +3% | -29% (-40 to -18); -28% | -33% (-50 to -23); -37% | +10% |
| | | | | | | batched g = 8 (−15.2%) | 29.5 / 56.0 / 79.1 | +38% | -23% (-42 to -12); -23% | -30% (-54 to -21); -40% | +27% |
| | | | | | | batched balanced, 3 + 3 + 2 (−9.2% of 3, −5.9% of 2) | 17.5 / 51.9 / 89.5 | -19% | -30% (-37 to -20); -29% | -32% (-45 to -20); -32% | +0% |
| | | | | | | batched g = 4, scope = queue (−11.4% one round; group 4.00, 0% x-round) | 22.3 / 52.6 / 83.5 | +3% | -29% (-40 to -18); -28% | -33% (-50 to -23); -37% | +10% |
| | | | | | | batched g = 16, scope = queue (−15.2% one round, −15.2% two; group 8.89, 11% x-round) | 29.4 / 75.6 / 99.1 | +38% | +6% (-24 to +24); +4% | -11% (-45 to -3); -25% | +58% |
| bcp, shuffled | 4 | 0.3 | 10608 | 5.6 / 7.9 / 10.1 | -9%, -9% (−7.8%) | batched g = 2 (−3.9%) | 5.6 / 9.6 / 12.2 | +1% | +26% (+25 to +28); +22% | +20% (+13 to +25); +20% | +32% |
| | | | | | | batched g = 4 (−7.8%) | 10.4 / 13.1 / 15.5 | +86% | +64% (+56 to +80); +66% | +46% (+38 to +52); +53% | +78% |
| | | | | | | batched balanced, 2 + 1 + 1 (−3.9% of 2) | 5.5 / 7.7 / 9.8 | -1% | -1% (-2 to +0); -2% | -2% (-3 to -1); -3% | +2% |
| | | | | | | batched g = 4, scope = queue (−7.8% one round; group 4.00, 0% x-round) | 10.4 / 13.1 / 15.5 | +86% | +64% (+56 to +80); +66% | +46% (+38 to +52); +53% | +78% |
| | | | | | | batched g = 8, scope = queue (−7.8% one round, −9.1% two; group 4.01, 0% x-round) | 10.4 / 13.1 / 15.5 | +86% | +64% (+56 to +80); +66% | +46% (+38 to +52); +54% | +78% |
| bcp, shuffled | 4 | 0.5 | 10631 | 6.0 / 11.2 / 15.9 | -10%, -12% (−7.8%) | batched g = 2 (−3.9%) | 6.4 / 13.0 / 16.9 | +2% | +20% (+8 to +22); +16% | +3% (+1 to +5); +6% | +25% |
| | | | | | | batched g = 4 (−7.8%) | 10.9 / 16.1 / 20.2 | +85% | +39% (+30 to +45); +43% | +26% (+20 to +32); +27% | +53% |
| | | | | | | batched balanced, 2 + 1 + 1 (−3.9% of 2) | 6.0 / 10.9 / 15.4 | -2% | -3% (-4 to -1); -3% | -3% (-5 to -2); -4% | -0% |
| | | | | | | batched g = 4, scope = queue (−7.8% one round; group 4.00, 0% x-round) | 10.9 / 16.1 / 20.2 | +85% | +39% (+30 to +45); +43% | +26% (+20 to +32); +27% | +53% |
| | | | | | | batched g = 8, scope = queue (−7.8% one round, −9.1% two; group 4.04, 1% x-round) | 10.9 / 16.3 / 28.5 | +85% | +39% (+35 to +46); +45% | +79% (+59 to +93); +79% | +54% |
| bcp, shuffled | 4 | 0.7 | 10642 | 8.3 / 21.3 / 46.6 | -16%, -16% (−7.8%) | batched g = 2 (−3.9%) | 9.0 / 21.6 / 37.7 | +17% | +3% (-29 to +8); +1% | -1% (-19 to +7); -19% | +11% |
| | | | | | | batched g = 4 (−7.8%) | 14.9 / 24.9 / 37.5 | +75% | +15% (-26 to +28); +17% | +6% (-29 to +18); -19% | +35% |
| | | | | | | batched balanced, 2 + 1 + 1 (−3.9% of 2) | 8.1 / 20.4 / 41.9 | -2% | -5% (-19 to -4); -4% | -5% (-12 to -1); -10% | +1% |
| | | | | | | batched g = 4, scope = queue (−7.8% one round; group 4.00, 0% x-round) | 14.9 / 24.9 / 37.5 | +75% | +15% (-26 to +28); +17% | +6% (-29 to +18); -19% | +35% |
| | | | | | | batched g = 8, scope = queue (−7.8% one round, −9.1% two; group 4.21, 5% x-round) | 14.9 / 34.9 / 48.1 | +75% | +65% (+0 to +68); +63% | +35% (-23 to +69); +3% | +87% |
| bcp, shuffled | 4 | 0.8 | 10629 | 10.4 / 43.0 / 105.3 | -17%, -25% (−7.8%) | batched g = 2 (−3.9%) | 12.1 / 36.2 / 75.2 | +16% | +0% (-28 to +1); -16% | -8% (-31 to -4); -29% | +8% |
| | | | | | | batched g = 4 (−7.8%) | 16.3 / 36.2 / 65.1 | +54% | +10% (-38 to +17); -16% | -6% (-39 to -4); -38% | +30% |
| | | | | | | batched balanced, 2 + 1 + 1 (−3.9% of 2) | 10.2 / 38.3 / 89.3 | -2% | -5% (-15 to -4); -11% | -6% (-22 to -4); -15% | -0% |
| | | | | | | batched g = 4, scope = queue (−7.8% one round; group 4.00, 0% x-round) | 16.3 / 36.2 / 65.1 | +54% | +10% (-38 to +17); -16% | -6% (-39 to -4); -38% | +30% |
| | | | | | | batched g = 8, scope = queue (−7.8% one round, −9.1% two; group 4.45, 11% x-round) | 16.2 / 45.6 / 75.9 | +54% | +47% (-28 to +64); +6% | +20% (-35 to +23); -28% | +72% |
| bcp, shuffled | 4 | 0.9 | 10648 | 12.9 / 43.1 / 78.2 | -26%, -27% (−7.8%) | batched g = 2 (−3.9%) | 14.5 / 38.1 / 66.0 | +11% | -8% (-15 to -3); -12% | -10% (-19 to -7); -16% | +6% |
| | | | | | | batched g = 4 (−7.8%) | 17.2 / 38.1 / 59.3 | +31% | -7% (-19 to +1); -12% | -19% (-36 to -9); -24% | +20% |
| | | | | | | batched balanced, 2 + 1 + 1 (−3.9% of 2) | 12.2 / 39.4 / 69.9 | -5% | -8% (-11 to -6); -8% | -6% (-15 to -5); -11% | +0% |
| | | | | | | batched g = 4, scope = queue (−7.8% one round; group 4.00, 0% x-round) | 17.2 / 38.1 / 59.3 | +31% | -7% (-19 to +1); -12% | -19% (-36 to -9); -24% | +20% |
| | | | | | | batched g = 8, scope = queue (−7.8% one round, −9.1% two; group 4.71, 18% x-round) | 17.1 / 47.3 / 65.3 | +30% | +16% (-6 to +27); +10% | -7% (-33 to +12); -17% | +49% |
| bcp, shuffled | 8 | 0.3 | 10614 | 8.3 / 13.6 / 18.0 | -15%, -14% (−11.5%) | batched g = 2 (−3.7%) | 9.8 / 13.7 / 17.6 | +25% | -2% (-3 to +7); +1% | -2% (-3 to +2); -2% | +2% |
| | | | | | | batched g = 4 (−8.2%) | 10.5 / 16.8 / 20.8 | +25% | +22% (+21 to +24); +23% | +15% (+14 to +23); +16% | +36% |
| | | | | | | batched g = 8 (−11.5%) | 18.3 / 23.0 / 26.6 | +133% | +65% (+52 to +71); +69% | +44% (+31 to +51); +48% | +87% |
| | | | | | | batched balanced, 3 + 3 + 2 (−6.0% of 3, −3.7% of 2) | 8.1 / 12.7 / 17.0 | -4% | -7% (-7 to -6); -7% | -7% (-8 to -6); -6% | +1% |
| | | | | | | batched g = 4, scope = queue (−8.2% one round; group 4.00, 0% x-round) | 10.5 / 16.8 / 20.8 | +25% | +22% (+21 to +24); +23% | +15% (+14 to +23); +16% | +36% |
| | | | | | | batched g = 16, scope = queue (−11.5% one round, −11.8% two; group 8.01, 0% x-round) | 18.3 / 23.0 / 28.0 | +133% | +65% (+52 to +71); +69% | +48% (+32 to +52); +55% | +87% |
| bcp, shuffled | 8 | 0.5 | 10606 | 8.9 / 18.2 / 26.8 | -14%, -17% (−11.5%) | batched g = 2 (−3.7%) | 11.1 / 18.0 / 26.6 | +26% | -2% (-3 to -1); -1% | +2% (-3 to +3); -1% | +3% |
| | | | | | | batched g = 4 (−8.2%) | 11.2 / 20.9 / 28.2 | +24% | +19% (+14 to +20); +15% | +4% (-4 to +8); +5% | +31% |
| | | | | | | batched g = 8 (−11.5%) | 20.4 / 26.7 / 33.6 | +132% | +43% (+39 to +48); +46% | +29% (+16 to +35); +25% | +64% |
| | | | | | | batched balanced, 3 + 3 + 2 (−6.0% of 3, −3.7% of 2) | 8.5 / 16.9 / 24.3 | -4% | -6% (-8 to -6); -7% | -7% (-15 to -7); -9% | +0% |
| | | | | | | batched g = 4, scope = queue (−8.2% one round; group 4.00, 0% x-round) | 11.2 / 20.9 / 28.2 | +24% | +19% (+14 to +20); +15% | +4% (-4 to +8); +5% | +31% |
| | | | | | | batched g = 16, scope = queue (−11.5% one round, −11.8% two; group 8.06, 1% x-round) | 20.4 / 27.2 / 47.1 | +132% | +43% (+39 to +48); +49% | +81% (+57 to +96); +76% | +64% |
| bcp, shuffled | 8 | 0.7 | 10604 | 12.8 / 38.2 / 58.7 | -23%, -26% (−11.5%) | batched g = 2 (−3.7%) | 15.7 / 36.7 / 54.7 | +12% | -5% (-5 to -2); -4% | -4% (-7 to +1); -7% | +4% |
| | | | | | | batched g = 4 (−8.2%) | 15.8 / 36.6 / 53.9 | +25% | -4% (-6 to +21); -4% | -10% (-14 to +10); -8% | +16% |
| | | | | | | batched g = 8 (−11.5%) | 28.4 / 44.1 / 60.1 | +102% | +12% (+10 to +46); +15% | +1% (-5 to +38); +2% | +42% |
| | | | | | | batched balanced, 3 + 3 + 2 (−6.0% of 3, −3.7% of 2) | 12.1 / 33.4 / 51.3 | -7% | -12% (-13 to -6); -13% | -10% (-14 to -6); -13% | +0% |
| | | | | | | batched g = 4, scope = queue (−8.2% one round; group 4.00, 0% x-round) | 15.8 / 36.6 / 53.9 | +25% | -4% (-6 to +21); -4% | -10% (-14 to +10); -8% | +16% |
| | | | | | | batched g = 16, scope = queue (−11.5% one round, −11.8% two; group 8.32, 4% x-round) | 28.4 / 64.6 / 82.5 | +102% | +64% (+46 to +76); +69% | +38% (+34 to +54); +41% | +99% |
| bcp, shuffled | 8 | 0.8 | 10612 | 15.1 / 47.3 / 92.9 | -25%, -29% (−11.5%) | batched g = 2 (−3.7%) | 16.4 / 44.1 / 78.8 | +11% | -6% (-24 to -4); -7% | -8% (-22 to -6); -15% | +4% |
| | | | | | | batched g = 4 (−8.2%) | 18.2 / 43.2 / 72.8 | +20% | -8% (-30 to -4); -9% | -15% (-34 to -9); -22% | +12% |
| | | | | | | batched g = 8 (−11.5%) | 29.2 / 49.2 / 75.8 | +87% | +5% (-27 to +12); +4% | -9% (-35 to +4); -18% | +35% |
| | | | | | | batched balanced, 3 + 3 + 2 (−6.0% of 3, −3.7% of 2) | 13.7 / 40.4 / 72.3 | -10% | -13% (-30 to -11); -15% | -15% (-31 to -11); -22% | +0% |
| | | | | | | batched g = 4, scope = queue (−8.2% one round; group 4.00, 0% x-round) | 18.2 / 43.2 / 72.8 | +20% | -8% (-30 to -4); -9% | -15% (-34 to -9); -22% | +12% |
| | | | | | | batched g = 16, scope = queue (−11.5% one round, −11.8% two; group 8.55, 7% x-round) | 29.2 / 70.1 / 92.8 | +87% | +46% (-5 to +59); +48% | +20% (-28 to +42); -0% | +80% |
| bcp, shuffled | 8 | 0.9 | 10629 | 21.8 / 76.0 / 144.0 | -34%, -32% (−11.5%) | batched g = 2 (−3.7%) | 21.0 / 66.4 / 122.9 | -4% | -10% (-19 to -7); -13% | -13% (-21 to -9); -15% | +3% |
| | | | | | | batched g = 4 (−8.2%) | 24.1 / 59.2 / 104.2 | +12% | -19% (-33 to -13); -22% | -20% (-40 to -17); -28% | +10% |
| | | | | | | batched g = 8 (−11.5%) | 31.3 / 62.6 / 98.3 | +43% | -13% (-34 to -7); -18% | -21% (-47 to -14); -32% | +23% |
| | | | | | | batched balanced, 3 + 3 + 2 (−6.0% of 3, −3.7% of 2) | 19.1 / 60.0 / 114.0 | -12% | -19% (-26 to -13); -21% | -21% (-31 to -15); -21% | +0% |
| | | | | | | batched g = 4, scope = queue (−8.2% one round; group 4.00, 0% x-round) | 24.1 / 59.2 / 104.2 | +12% | -19% (-33 to -13); -22% | -20% (-40 to -17); -28% | +10% |
| | | | | | | batched g = 16, scope = queue (−11.5% one round, −11.8% two; group 9.05, 13% x-round) | 31.2 / 83.4 / 117.8 | +42% | +16% (-18 to +31); +10% | -1% (-39 to +14); -18% | +57% |

## 3. Summary: the predicted change of round latency

Median over the ten per-seed changes of a cell (two sources × five seeds), with the lowest and highest of them for p95.

| rounds | w | g | ρ 0.3: Δp50 / Δp95 (range) / Δp99 | ρ 0.5: Δp50 / Δp95 (range) / Δp99 | ρ 0.7: Δp50 / Δp95 (range) / Δp99 | ρ 0.8: Δp50 / Δp95 (range) / Δp99 | ρ 0.9: Δp50 / Δp95 (range) / Δp99 |
|---|---:|---:|---|---|---|---|---|
| real | 4 | balanced | -4% / -4% (-5 to -2) / -4% | -4% / -5% (-7 to -4) / -5% | -5% / -7% (-15 to -6) / -8% | -6% / -11% (-34 to -6) / -11% | -9% / -12% (-24 to -11) / -12% |
| real | 4 | 2 | -2% / +20% (+13 to +25) / +14% | -2% / +16% (+3 to +20) / -0% | +9% / -3% (-27 to +6) / -7% | +11% / -12% (-54 to -5) / -17% | +3% / -16% (-50 to -10) / -20% |
| real | 4 | 4 | +77% / +59% (+37 to +73) / +35% | +77% / +32% (+22 to +40) / +19% | +66% / +9% (-47 to +20) / -5% | +48% / -7% (-64 to +2) / -19% | +20% / -20% (-77 to -9) / -29% |
| real | 4 | 4 (queue) | +77% / +59% (+37 to +73) / +35% | +77% / +32% (+22 to +40) / +19% | +66% / +9% (-47 to +20) / -5% | +48% / -7% (-64 to +2) / -19% | +20% / -20% (-77 to -9) / -29% |
| real | 4 | 8 (queue) | +77% / +59% (+37 to +73) / +36% | +77% / +32% (+24 to +41) / +63% | +65% / +45% (-49 to +63) / +32% | +47% / +30% (-57 to +46) / +4% | +19% / +4% (-75 to +22) / -8% |
| real | 8 | balanced | -6% / -10% (-11 to -4) / -11% | -8% / -11% (-12 to -9) / -14% | -11% / -19% (-41 to -7) / -19% | -18% / -20% (-56 to -18) / -24% | -19% / -30% (-52 to -20) / -29% |
| real | 8 | 2 | +21% / -4% (-6 to +8) / -4% | +21% / -5% (-7 to -3) / -4% | +15% / -9% (-32 to -2) / -11% | -4% / -11% (-44 to -9) / -16% | -10% / -21% (-42 to -13) / -21% |
| real | 8 | 4 | +22% / +17% (+15 to +20) / +12% | +20% / +11% (+7 to +15) / -4% | +19% / -10% (-42 to +17) / -16% | +8% / -15% (-61 to -10) / -24% | +1% / -30% (-62 to -18) / -31% |
| real | 8 | 4 (queue) | +22% / +17% (+15 to +20) / +12% | +20% / +11% (+7 to +15) / -4% | +19% / -10% (-42 to +17) / -16% | +8% / -15% (-61 to -10) / -24% | +1% / -30% (-62 to -18) / -31% |
| real | 8 | 8 | +122% / +66% (+44 to +88) / +37% | +120% / +35% (+28 to +51) / +20% | +103% / +8% (-33 to +46) / -6% | +64% / -4% (-58 to +7) / -17% | +34% / -23% (-65 to -12) / -29% |
| real | 8 | 16 (queue) | +122% / +66% (+44 to +88) / +38% | +120% / +35% (+28 to +53) / +56% | +103% / +43% (-9 to +57) / +29% | +64% / +35% (-46 to +58) / +9% | +33% / +4% (-60 to +24) / -12% |
| shuffled | 4 | balanced | -1% / -1% (-2 to +0) / -2% | -1% / -2% (-4 to -1) / -3% | -1% / -4% (-19 to -2) / -5% | -2% / -5% (-15 to -0) / -5% | -5% / -7% (-11 to -6) / -6% |
| shuffled | 4 | 2 | +1% / +26% (+22 to +28) / +20% | +2% / +21% (+8 to +23) / +4% | +18% / +3% (-29 to +8) / -2% | +16% / -2% (-28 to +24) / -6% | +9% / -8% (-15 to -3) / -10% |
| shuffled | 4 | 4 | +87% / +60% (+54 to +80) / +50% | +86% / +41% (+30 to +49) / +27% | +77% / +15% (-26 to +28) / +5% | +51% / +2% (-38 to +43) / -10% | +27% / -13% (-26 to +2) / -16% |
| shuffled | 4 | 4 (queue) | +87% / +60% (+54 to +80) / +50% | +86% / +41% (+30 to +49) / +27% | +77% / +15% (-26 to +28) / +5% | +51% / +2% (-38 to +43) / -10% | +27% / -13% (-26 to +2) / -16% |
| shuffled | 4 | 8 (queue) | +87% / +61% (+54 to +80) / +50% | +86% / +41% (+35 to +49) / +81% | +77% / +62% (+0 to +77) / +34% | +51% / +31% (-28 to +64) / +8% | +25% / +6% (-21 to +27) / -7% |
| shuffled | 8 | balanced | -3% / -6% (-7 to -5) / -7% | -4% / -7% (-8 to -6) / -7% | -7% / -11% (-15 to -6) / -13% | -10% / -14% (-30 to -10) / -17% | -12% / -19% (-32 to -13) / -22% |
| shuffled | 8 | 2 | +25% / -2% (-3 to +7) / -1% | +26% / -1% (-3 to +3) / +2% | +12% / -4% (-6 to +1) / -5% | +5% / -7% (-24 to -3) / -9% | -4% / -11% (-22 to -7) / -12% |
| shuffled | 8 | 4 | +25% / +23% (+21 to +26) / +16% | +25% / +17% (+14 to +20) / +3% | +26% / -4% (-11 to +21) / -10% | +20% / -11% (-30 to -4) / -16% | +11% / -19% (-42 to -13) / -22% |
| shuffled | 8 | 4 (queue) | +25% / +23% (+21 to +26) / +16% | +25% / +17% (+14 to +20) / +3% | +26% / -4% (-11 to +21) / -10% | +20% / -11% (-30 to -4) / -16% | +11% / -19% (-42 to -13) / -22% |
| shuffled | 8 | 8 | +132% / +67% (+52 to +82) / +44% | +132% / +44% (+30 to +53) / +28% | +101% / +13% (-1 to +46) / -1% | +79% / +2% (-30 to +12) / -10% | +39% / -15% (-54 to -7) / -22% |
| shuffled | 8 | 16 (queue) | +132% / +67% (+52 to +83) / +47% | +132% / +45% (+33 to +54) / +74% | +101% / +62% (+37 to +76) / +35% | +79% / +41% (-10 to +59) / +14% | +38% / +10% (-55 to +31) / -10% |

### Cross-round groups: what the replay formed

Mean group size, and the share of multi-member groups that span more than one round (mean of the two sources).

| rounds | w | g (queue) | ρ 0.3: group size / x-round | ρ 0.5: group size / x-round | ρ 0.7: group size / x-round | ρ 0.8: group size / x-round | ρ 0.9: group size / x-round |
|---|---:|---:|---|---|---|---|---|
| real | 4 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| real | 4 | 8 | 4.01 / 0% | 4.03 / 1% | 4.24 / 6% | 4.41 / 10% | 4.69 / 17% |
| real | 8 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| real | 8 | 16 | 8.01 / 0% | 8.06 / 1% | 8.31 / 4% | 8.60 / 7% | 8.99 / 12% |
| shuffled | 4 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| shuffled | 4 | 8 | 4.01 / 0% | 4.04 / 1% | 4.23 / 6% | 4.46 / 12% | 4.80 / 20% |
| shuffled | 8 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| shuffled | 8 | 16 | 8.01 / 0% | 8.07 / 1% | 8.38 / 5% | 8.70 / 9% | 9.25 / 16% |

How to read it. With c = 3 workers a round of 8 needs ⌈8/3⌉ = 3 waves of single services when the server is idle; one worker serving all 8 needs 8 × (1 − saving) ≈ 7 of them, and two groups of 4 need 4 × (1 − saving) ≈ 3.6. So grouping lengthens the *median* round at every load (Δp50 > 0), most for g = w, and the scan saving has to pay that back in the queue. It does where the queue is the latency: the tail at high ρ. The `grouping only` column is the price, `scan only` the most the saving could buy.

Cross-round groups (the `(queue)` rows).

- **g = 4, scope = queue is group for group the same as g = 4, scope = round** on this grid, and the replay shows it (0% cross-round groups, identical rows). The reason is arithmetic, not load: a burst enqueues a whole round, every width here (4, 8) is a multiple of 4, and FIFO hands out the queue in order, so the queue always starts at a group boundary and the next 4 sub-queries are always one round's. The scope can only change the groups when g is larger than what round scope would take (g > w, or widths that are not multiples of g), under a discipline that reorders, or with drops.
- **g = 2w, scope = queue** is where the batch grows under load: one round when one is queued (the groups of round-scope g = w), two rounds when two or more are. It is predicted to be **no better than round-scope g = w, and worse in the tail**: the second round adds -0.8 to 0.8 points of saving (§1b), doubles the time one worker is held, and ties the first round's completion to the second's (a group completes together); at ρ 0.9, 12 to 20% of the groups are two rounds. Compare the `8 (queue)` row with `4` at w = 4 and `16 (queue)` with `8` at w = 8.
- What the replay cannot credit is the same as above, plus one thing in favour of large groups: fewer, longer scans leave the other workers' memory bandwidth alone for longer. The timed grid decides.

## 4. The balanced split (`--group balanced`): every cell

**A replay prediction, like everything above.** The rule: a round of w is cut, by position, into min(c, w) consecutive parts whose sizes differ by at most one, largest first (c = 3: 2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8), and a free worker takes the head round's sub-queries up to the next part boundary. No worker idles while a round has work, and no group is longer than the ⌈w/c⌉ waves FIFO needs for the round. Replayed by `analyze_load.simulate_balanced` on the same traces; a group of n is credited the saving measured for groups of n in §1 (groups of 3 are measured, not interpolated: bcp real 9.2% (the line between 2 and 4 gave 8.7%), bcp shuffled 6.0% (the line between 2 and 4 gave 5.9%), trecrag real 9.3% (the line between 2 and 4 gave 9.3%), trecrag shuffled 5.3% (the line between 2 and 4 gave 5.2%)).

Median over the ten per-seed changes of a cell (two sources × five seeds); for p95 the lowest and highest seed.

| rounds | w | arm | ρ 0.3: Δp50 / Δp95 (range) / Δp99 | ρ 0.5: Δp50 / Δp95 (range) / Δp99 | ρ 0.7: Δp50 / Δp95 (range) / Δp99 | ρ 0.8: Δp50 / Δp95 (range) / Δp99 | ρ 0.9: Δp50 / Δp95 (range) / Δp99 | mean group |
|---|---:|---|---|---|---|---|---|---|
| real | 4 | **batched-bal** (measured savings) | -3.9% / -3.8% (-5 to -2) / -4.5% | -4.5% / -5.0% (-7 to -4) / -5.3% | -4.6% / -7.4% (-15 to -6) / -7.6% | -6.3% / -10.8% (-34 to -6) / -11.5% | -9.3% / -11.6% (-24 to -11) / -12.4% | 1.33 |
| real | 4 | coded-bal (grouping only, no saving) | +2.3% / +1.9% (-1 to +4) / +0.7% | +2.0% / -0.0% (-0 to +1) / +0.4% | +1.8% / +0.2% (-1 to +1) / -0.2% | +1.3% / -0.2% (-1 to +2) / +0.2% | +0.6% / +0.1% (-1 to +2) / +0.4% | 1.33 |
| real | 4 | batched-bal, half the saving | -0.8% / -1.0% (-3 to +1) / -1.7% | -1.2% / -2.5% (-4 to -1) / -2.5% | -1.3% / -3.7% (-7 to -2) / -3.7% | -2.4% / -5.9% (-19 to -3) / -5.8% | -4.8% / -6.3% (-13 to -5) / -5.8% | 1.33 |
| real | 8 | **batched-bal** (measured savings) | -6.1% / -10.4% (-11 to -4) / -10.9% | -8.0% / -10.8% (-12 to -9) / -13.7% | -11.0% / -18.8% (-41 to -7) / -19.0% | -17.6% / -19.9% (-56 to -18) / -23.7% | -19.1% / -30.1% (-52 to -20) / -29.2% | 2.67 |
| real | 8 | coded-bal (grouping only, no saving) | +4.0% / +0.6% (+0 to +8) / +0.9% | +1.7% / +1.1% (+0 to +2) / +0.3% | +1.8% / +0.8% (-1 to +5) / +0.6% | +0.9% / +0.4% (-1 to +2) / +0.2% | +0.9% / +0.4% (+0 to +1) / +0.2% | 2.67 |
| real | 8 | batched-bal, half the saving | -1.0% / -4.8% (-5 to +3) / -5.1% | -3.1% / -5.3% (-6 to -4) / -7.4% | -4.9% / -9.6% (-26 to -0) / -10.6% | -8.8% / -9.8% (-31 to -8) / -13.0% | -9.6% / -16.5% (-28 to -11) / -14.3% | 2.67 |
| real | 8 | batched-bal, groups of 3 interpolated | -5.8% / -10.0% (-11 to -4) / -10.2% | -7.8% / -10.8% (-12 to -9) / -13.3% | -10.7% / -18.5% (-41 to -6) / -18.3% | -16.5% / -19.2% (-56 to -17) / -23.5% | -18.7% / -29.5% (-52 to -19) / -29.2% | 2.67 |
| shuffled | 4 | **batched-bal** (measured savings) | -0.7% / -1.0% (-2 to +0) / -1.6% | -0.9% / -2.0% (-4 to -1) / -2.7% | -0.9% / -4.5% (-19 to -2) / -4.7% | -2.4% / -5.4% (-15 to -0) / -4.9% | -5.2% / -7.5% (-11 to -6) / -6.2% | 1.33 |
| shuffled | 4 | coded-bal (grouping only, no saving) | +2.5% / +2.0% (+0 to +3) / +1.3% | +2.1% / +0.2% (-1 to +1) / +0.2% | +2.0% / +0.5% (-3 to +2) / +0.4% | +1.6% / +0.3% (-2 to +2) / +0.6% | +0.3% / +0.4% (-1 to +1) / -0.0% | 1.33 |
| shuffled | 4 | batched-bal, half the saving | +0.9% / +0.5% (-1 to +2) / +0.2% | +0.5% / -0.9% (-3 to -0) / -1.2% | +0.5% / -2.0% (-11 to -0) / -2.5% | -0.5% / -2.3% (-7 to +0) / -2.3% | -2.9% / -3.9% (-7 to -3) / -3.1% | 1.33 |
| shuffled | 8 | **batched-bal** (measured savings) | -3.3% / -6.0% (-7 to -5) / -6.5% | -3.7% / -6.5% (-8 to -6) / -7.5% | -7.4% / -11.4% (-15 to -6) / -12.6% | -9.6% / -14.4% (-30 to -10) / -16.9% | -12.5% / -18.9% (-32 to -13) / -21.5% | 2.67 |
| shuffled | 8 | coded-bal (grouping only, no saving) | +2.7% / +1.1% (-0 to +2) / +0.5% | +2.0% / +0.7% (-1 to +2) / +0.2% | +1.9% / +0.4% (-0 to +2) / +0.9% | +1.3% / +0.6% (-0 to +1) / +0.2% | +1.2% / +0.4% (-1 to +1) / +0.1% | 2.67 |
| shuffled | 8 | batched-bal, half the saving | -0.4% / -2.5% (-4 to -2) / -3.2% | -0.9% / -3.0% (-5 to -2) / -3.3% | -2.8% / -5.7% (-7 to -2) / -6.3% | -4.6% / -7.4% (-18 to -5) / -8.9% | -6.0% / -9.4% (-20 to -7) / -11.7% | 2.67 |
| shuffled | 8 | batched-bal, groups of 3 interpolated | -3.2% / -5.9% (-7 to -5) / -6.4% | -3.6% / -6.3% (-8 to -6) / -7.3% | -7.2% / -11.0% (-15 to -6) / -12.3% | -9.5% / -14.2% (-30 to -10) / -16.6% | -12.3% / -18.7% (-32 to -13) / -21.4% | 2.67 |

| arm | cell medians above 0 | worst cell median | single (seed, percentile) changes above +2% | worst single seed |
|---|---:|---|---:|---:|
| **batched-bal** (measured savings) | 0 of 60 | -0.7% (shuffled w4 ρ 0.3 p50) | 3 of 600 | +9% |
| coded-bal (grouping only, no saving) | 56 of 60 | +4.0% (real w8 ρ 0.3 p50) | 109 of 600 | +20% |
| batched-bal, half the saving | 5 of 60 | +0.9% (shuffled w4 ρ 0.3 p50) | 14 of 600 | +15% |
| batched-bal, groups of 3 interpolated | 0 of 60 | -0.7% (shuffled w4 ρ 0.3 p50) | 3 of 600 | +9% |

**Prediction: no percentile worse.** All 60 cell medians (p50 / p95 / p99 × ρ × w × real / shuffled) are at or below zero; the one closest to zero is -0.7% (shuffled w4 ρ 0.3 p50).
Single seeds can still be worse: 3 of the 600 per-seed changes are above +2% (the worst +9%), so the timed grid is judged on cell medians against its A/A pairs (docs/eval.md §7c).

The control says where the gain comes from. Grouping alone costs a little (coded-bal: up to +4.0% on a cell median, real w8 ρ 0.3 p50): the parts of a round complete together instead of one by one, and a part of 3 holds its worker as long as three singles. Everything below zero in the batched-bal rows is the scan saving, so it scales with it (the half-saving rows), and rounds of 4 gain least: with three workers only one of their three groups has two members.

What the replay cannot show is listed at the top of this file; all of it applies. In particular the saving is the single-thread one, and the service times are those recorded with single sub-queries per dequeue.

