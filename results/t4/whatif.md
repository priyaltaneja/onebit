# T4 what-if: predicted round latency with the burst-batched scan

**A prediction, not a measurement.** Each row replays the recorded release times and per-sub-query service times of E3's FIFO runs (decomposed sub-query rounds and their shuffled controls, burst, c = 3, nprobe 256, k′ 2000; five seeds pooled, ≈ 10.6k rounds per point; Mac, provisional absolutes) through an ideal 3-server FIFO queue (`analyze_load.simulate_fifo`), once as recorded and once with **grouped service**: every round's sub-queries in consecutive groups of g, one job per group on one worker, lasting the sum of its members' recorded service times × (1 − saving), all members done together. That is what `load --engine batched --group g` does (docs/eval.md §7c). The rows **scope = queue** are the cross-round variant (`--group-scope queue`): an ideal queue in which a free server takes the next up to g released sub-queries of *any* round. A one-round group is credited the saving of its own rounds, a group of two whole rounds the saving measured for exactly that (§1b). Times in ms. Changes are relative to the replayed baseline of the same row and are given as **median of the five per-seed changes (lowest to highest seed); change of the pooled percentile**. The per-seed median is the paired comparison the timed grid makes and the number to read; the pooled percentile of five seeds is set by the worst seed (a stall in one E3 seed owns the pooled p99), so its change can lie outside the seeds' range.

What the replay cannot show: (1) the service times are the ones recorded with three workers scanning at once at that load, and the saving was measured on one thread; with four threads the roundbench saving was larger (15.8% against 13.6% at w = 8), so memory-bandwidth relief is not credited; (2) E3 ran at nprobe 256, the T4 grid at 220; (3) a lighter queue also shortens the single services (E3: service p50 grows ~1.5× from ρ 0.3 to 0.9), which favours batching and is not credited either.

## 1. The saving per group (measured, one thread)

`uv run scripts/t4_report.py savings`: roundbench at nprobe 220, k′ 2000, on the load test's rounds cut into the groups a worker is handed (groups of g out of rounds of w; g = w is the whole round). Machine state: DIRTY, provisional: on battery (plug in: battery timings were ~2x off in E3).

| rounds | w | group of | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| trecrag, real | 4 | 2 | 210 | 2.54 | 2.38 | 6.2% | 0.235 |
| trecrag, real | 4 | 4 | 105 | 5.03 | 4.48 | 10.9% | 0.442 |
| trecrag, real | 8 | 2 | 420 | 2.58 | 2.45 | 4.9% | 0.242 |
| trecrag, real | 8 | 4 | 210 | 5.28 | 4.72 | 10.5% | 0.455 |
| trecrag, real | 8 | 8 | 105 | 10.59 | 9.05 | 14.5% | 0.631 |
| trecrag, shuffled | 4 | 2 | 210 | 2.70 | 2.63 | 2.6% | 0.112 |
| trecrag, shuffled | 4 | 4 | 105 | 5.38 | 5.07 | 5.9% | 0.275 |
| trecrag, shuffled | 8 | 2 | 420 | 2.70 | 2.63 | 2.7% | 0.121 |
| trecrag, shuffled | 8 | 4 | 210 | 5.33 | 5.03 | 5.7% | 0.274 |
| trecrag, shuffled | 8 | 8 | 105 | 10.47 | 9.48 | 9.4% | 0.454 |
| bcp, real | 4 | 2 | 210 | 2.53 | 2.38 | 5.6% | 0.247 |
| bcp, real | 4 | 4 | 105 | 5.07 | 4.53 | 10.6% | 0.466 |
| bcp, real | 8 | 2 | 420 | 2.51 | 2.39 | 5.0% | 0.244 |
| bcp, real | 8 | 4 | 210 | 5.12 | 4.65 | 9.2% | 0.464 |
| bcp, real | 8 | 8 | 105 | 10.51 | 8.95 | 14.8% | 0.656 |
| bcp, shuffled | 4 | 2 | 210 | 2.71 | 2.62 | 3.0% | 0.143 |
| bcp, shuffled | 4 | 4 | 105 | 5.43 | 5.08 | 6.5% | 0.326 |
| bcp, shuffled | 8 | 2 | 420 | 2.75 | 2.67 | 3.1% | 0.148 |
| bcp, shuffled | 8 | 4 | 210 | 5.55 | 5.21 | 6.1% | 0.330 |
| bcp, shuffled | 8 | 8 | 105 | 11.01 | 9.86 | 10.4% | 0.511 |

## 1b. The saving of a cross-round group (measured, one thread)

`uv run scripts/t4_report.py savings-cross`: roundbench at nprobe 220, k′ 2000, on consecutive rounds of the load test joined in pairs: the group a worker is handed with `--group-scope queue` and g = 2w when two rounds are queued. Consecutive rounds are different tasks. Machine state: AC power, Low Power Mode off, caffeinated (still a laptop: provisional). The last column is the saving of one whole round of w from §1, for comparison (taken in another session).

| rounds | w | group | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction | one round of w (§1) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| trecrag, real | 4 | 2 rounds = 8 sub-queries | 52 | 9.58 | 8.43 | 12.0% | 0.562 | 10.9% |
| trecrag, real | 8 | 2 rounds = 16 sub-queries | 52 | 19.03 | 16.11 | 15.3% | 0.724 | 14.5% |
| trecrag, shuffled | 4 | 2 rounds = 8 sub-queries | 52 | 9.61 | 8.77 | 8.7% | 0.452 | 5.9% |
| trecrag, shuffled | 8 | 2 rounds = 16 sub-queries | 52 | 19.18 | 16.80 | 12.4% | 0.627 | 9.4% |
| bcp, real | 4 | 2 rounds = 8 sub-queries | 105 | 9.39 | 8.37 | 10.9% | 0.581 | 10.6% |
| bcp, real | 8 | 2 rounds = 16 sub-queries | 105 | 18.73 | 15.88 | 15.2% | 0.738 | 14.8% |
| bcp, shuffled | 4 | 2 rounds = 8 sub-queries | 105 | 9.23 | 8.39 | 9.1% | 0.511 | 6.5% |
| bcp, shuffled | 8 | 2 rounds = 16 sub-queries | 105 | 18.54 | 16.35 | 11.8% | 0.665 | 10.4% |

Joining a second, unrelated round adds 0.2 to 1.1 points of saving for real rounds: the second round shares lists with the first only at the chance rate, while its own members already shared with each other.


## 2. Predicted round latency

- **baseline**: the recorded queue (one sub-query per dequeue).
- **scan only**: every service × (1 − saving of a whole round), no grouping: what the saving would be worth if it cost nothing. Not buildable (the saving exists only inside a group); an optimistic bound.
- **g = …**: grouped service as built. **grouping only** is the same with saving 0 (the control arm `coded-g4`): what handing a worker several sub-queries costs by itself.

- **scope = queue**: cross-round groups, for the arms of the grid (g = 4 everywhere; g = 2w where the scope can change the groups). In brackets the savings credited, the mean group size the replay formed and the share of its multi-member groups that span rounds. Its **grouping only** is the same queue with no saving.

| rounds | w | ρ | rounds | baseline p50 / p95 / p99 (pooled) | scan only: Δp95, Δp99 (seed median) | arm (service saved) | p50 / p95 / p99 (pooled) | Δ p50 (seed median) | Δ p95: seed median (range); pooled | Δ p99: seed median (range); pooled | grouping only: Δp95 (seed median) |
|---|---:|---:|---:|---|---|---|---|---:|---|---|---:|
| trecrag, real | 4 | 0.5 | 10631 | 6.5 / 12.1 / 17.2 | -14%, -17% (−10.9%) | batched g = 2 (−6.2%) | 6.7 / 13.5 / 17.3 | -2% | +10% (+3 to +18); +12% | +0% (-3 to +1); +1% | +21% |
| | | | | | | batched g = 4 (−10.9%) | 11.1 / 16.1 / 20.7 | +78% | +27% (+22 to +38); +33% | +18% (+11 to +27); +20% | +48% |
| | | | | | | batched g = 4, scope = queue (−10.9% one round; group 4.00, 0% x-round) | 11.1 / 16.1 / 20.7 | +78% | +27% (+22 to +38); +33% | +18% (+11 to +27); +20% | +48% |
| | | | | | | batched g = 8, scope = queue (−10.9% one round, −12.0% two; group 4.04, 1% x-round) | 11.1 / 16.2 / 28.9 | +78% | +27% (+25 to +38); +34% | +71% (+55 to +88); +68% | +51% |
| trecrag, real | 4 | 0.7 | 10642 | 9.0 / 67.7 / 932.6 | -26%, -24% (−10.9%) | batched g = 2 (−6.2%) | 9.9 / 33.4 / 687.0 | +7% | -8% (-26 to -1); -51% | -14% (-20 to +0); -26% | +10% |
| | | | | | | batched g = 4 (−10.9%) | 15.2 / 31.0 / 504.2 | +58% | -1% (-46 to +19); -54% | -17% (-30 to +14); -46% | +29% |
| | | | | | | batched g = 4, scope = queue (−10.9% one round; group 4.00, 0% x-round) | 15.2 / 31.0 / 504.2 | +58% | -1% (-46 to +19); -54% | -17% (-30 to +14); -46% | +29% |
| | | | | | | batched g = 8, scope = queue (−10.9% one round, −12.0% two; group 4.30, 8% x-round) | 15.2 / 42.2 / 480.4 | +58% | +41% (-48 to +63); -38% | +10% (-25 to +60); -48% | +74% |
| trecrag, real | 4 | 0.8 | 10629 | 11.8 / 65.5 / 159.0 | -29%, -33% (−10.9%) | batched g = 2 (−6.2%) | 13.0 / 40.0 / 75.2 | +11% | -12% (-53 to -9); -39% | -16% (-53 to -8); -53% | +7% |
| | | | | | | batched g = 4 (−10.9%) | 16.5 / 37.3 / 62.2 | +41% | -5% (-63 to -3); -43% | -14% (-60 to -12); -61% | +25% |
| | | | | | | batched g = 4, scope = queue (−10.9% one round; group 4.00, 0% x-round) | 16.5 / 37.3 / 62.2 | +41% | -5% (-63 to -3); -43% | -14% (-60 to -12); -61% | +25% |
| | | | | | | batched g = 8, scope = queue (−10.9% one round, −12.0% two; group 4.48, 12% x-round) | 16.4 / 48.1 / 71.3 | +40% | +28% (-57 to +36); -27% | +6% (-55 to +16); -55% | +60% |
| trecrag, real | 4 | 0.9 | 10648 | 16.2 / 131.0 / 352.7 | -37%, -42% (−10.9%) | batched g = 2 (−6.2%) | 15.6 / 63.2 / 183.6 | -6% | -19% (-48 to -13); -52% | -25% (-33 to -9); -48% | +5% |
| | | | | | | batched g = 4 (−10.9%) | 18.1 / 51.1 / 90.0 | +6% | -26% (-76 to -9); -61% | -34% (-52 to -14); -74% | +13% |
| | | | | | | batched g = 4, scope = queue (−10.9% one round; group 4.00, 0% x-round) | 18.1 / 51.1 / 90.0 | +6% | -26% (-76 to -9); -61% | -34% (-52 to -14); -74% | +13% |
| | | | | | | batched g = 8, scope = queue (−10.9% one round, −12.0% two; group 4.79, 20% x-round) | 17.9 / 57.7 / 94.5 | +5% | -13% (-75 to +15); -56% | -29% (-52 to -1); -73% | +34% |
| trecrag, real | 8 | 0.5 | 10606 | 9.6 / 20.8 / 32.1 | -20%, -24% (−14.5%) | batched g = 2 (−4.9%) | 11.5 / 20.3 / 31.1 | +23% | -3% (-5 to -1); -3% | -2% (-15 to -0); -3% | +5% |
| | | | | | | batched g = 4 (−10.5%) | 11.9 / 23.2 / 31.3 | +21% | +12% (+10 to +14); +11% | -3% (-29 to +5); -3% | +28% |
| | | | | | | batched g = 8 (−14.5%) | 20.6 / 29.8 / 38.4 | +121% | +37% (+29 to +52); +43% | +17% (-26 to +26); +20% | +67% |
| | | | | | | batched g = 4, scope = queue (−10.5% one round; group 4.00, 0% x-round) | 11.9 / 23.2 / 31.3 | +21% | +12% (+10 to +14); +11% | -3% (-29 to +5); -3% | +28% |
| | | | | | | batched g = 16, scope = queue (−14.5% one round, −15.3% two; group 8.07, 1% x-round) | 20.6 / 29.9 / 51.3 | +121% | +38% (+29 to +54); +44% | +50% (-3 to +70); +60% | +71% |
| trecrag, real | 8 | 0.7 | 10604 | 14.6 / 48.6 / 102.7 | -29%, -32% (−14.5%) | batched g = 2 (−4.9%) | 16.5 / 43.2 / 77.9 | +9% | -6% (-27 to -5); -11% | -12% (-30 to -6); -24% | +3% |
| | | | | | | batched g = 4 (−10.5%) | 17.5 / 42.0 / 66.7 | +18% | -9% (-39 to -2); -14% | -17% (-49 to -6); -35% | +13% |
| | | | | | | batched g = 8 (−14.5%) | 28.8 / 47.9 / 70.9 | +91% | +7% (-32 to +17); -1% | -6% (-49 to +6); -31% | +43% |
| | | | | | | batched g = 4, scope = queue (−10.5% one round; group 4.00, 0% x-round) | 17.5 / 42.0 / 66.7 | +18% | -9% (-39 to -2); -14% | -17% (-49 to -6); -35% | +13% |
| | | | | | | batched g = 16, scope = queue (−14.5% one round, −15.3% two; group 8.38, 5% x-round) | 28.8 / 66.6 / 94.6 | +91% | +41% (-10 to +57); +37% | +29% (-32 to +57); -8% | +104% |
| trecrag, real | 8 | 0.8 | 10612 | 20.0 / 76.2 / 189.0 | -38%, -38% (−14.5%) | batched g = 2 (−4.9%) | 19.0 / 62.3 / 133.7 | -7% | -12% (-35 to -7); -18% | -13% (-32 to -9); -29% | +3% |
| | | | | | | batched g = 4 (−10.5%) | 21.8 / 54.5 / 89.3 | +8% | -18% (-59 to -10); -28% | -20% (-52 to -18); -53% | +13% |
| | | | | | | batched g = 8 (−14.5%) | 30.3 / 58.2 / 85.6 | +48% | -6% (-58 to -1); -24% | -18% (-61 to -15); -55% | +30% |
| | | | | | | batched g = 4, scope = queue (−10.5% one round; group 4.00, 0% x-round) | 21.8 / 54.5 / 89.3 | +8% | -18% (-59 to -10); -28% | -20% (-52 to -18); -53% | +13% |
| | | | | | | batched g = 16, scope = queue (−14.5% one round, −15.3% two; group 8.73, 9% x-round) | 30.2 / 79.7 / 106.1 | +48% | +34% (-46 to +37); +5% | +3% (-48 to +17); -44% | +77% |
| trecrag, real | 8 | 0.9 | 10629 | 25.2 / 108.9 / 316.0 | -44%, -41% (−14.5%) | batched g = 2 (−4.9%) | 23.0 / 88.1 / 213.1 | -8% | -16% (-33 to -11); -19% | -17% (-39 to -10); -33% | +2% |
| | | | | | | batched g = 4 (−10.5%) | 25.6 / 68.4 / 135.4 | +2% | -28% (-57 to -20); -37% | -27% (-62 to -21); -57% | +9% |
| | | | | | | batched g = 8 (−14.5%) | 31.7 / 67.9 / 116.2 | +28% | -25% (-64 to -16); -38% | -28% (-68 to -20); -63% | +23% |
| | | | | | | batched g = 4, scope = queue (−10.5% one round; group 4.00, 0% x-round) | 25.6 / 68.4 / 135.4 | +2% | -28% (-57 to -20); -37% | -27% (-62 to -21); -57% | +9% |
| | | | | | | batched g = 16, scope = queue (−14.5% one round, −15.3% two; group 9.10, 14% x-round) | 31.5 / 86.7 / 130.3 | +28% | -1% (-60 to +12); -20% | -14% (-63 to -6); -59% | +50% |
| trecrag, shuffled | 4 | 0.5 | 10631 | 6.0 / 10.2 / 14.7 | -8%, -9% (−5.9%) | batched g = 2 (−2.6%) | 6.3 / 12.0 / 16.2 | +1% | +22% (+20 to +23); +19% | +5% (+3 to +7); +10% | +25% |
| | | | | | | batched g = 4 (−5.9%) | 11.3 / 16.1 / 19.1 | +89% | +44% (+38 to +50); +59% | +32% (+24 to +37); +30% | +54% |
| | | | | | | batched g = 4, scope = queue (−5.9% one round; group 4.00, 0% x-round) | 11.3 / 16.1 / 19.1 | +89% | +44% (+38 to +50); +59% | +32% (+24 to +37); +30% | +54% |
| | | | | | | batched g = 8, scope = queue (−5.9% one round, −8.7% two; group 4.04, 1% x-round) | 11.3 / 16.3 / 26.3 | +89% | +45% (+41 to +50); +60% | +82% (+74 to +94); +79% | +55% |
| trecrag, shuffled | 4 | 0.7 | 10642 | 8.7 / 23.1 / 40.7 | -13%, -15% (−5.9%) | batched g = 2 (−2.6%) | 9.9 / 23.9 / 38.9 | +22% | +4% (-2 to +6); +4% | -2% (-10 to +6); -4% | +10% |
| | | | | | | batched g = 4 (−5.9%) | 16.0 / 27.3 / 40.9 | +81% | +16% (+6 to +29); +18% | +6% (-17 to +18); +0% | +31% |
| | | | | | | batched g = 4, scope = queue (−5.9% one round; group 4.00, 0% x-round) | 16.0 / 27.3 / 40.9 | +81% | +16% (+6 to +29); +18% | +6% (-17 to +18); +0% | +31% |
| | | | | | | batched g = 8, scope = queue (−5.9% one round, −8.7% two; group 4.25, 6% x-round) | 16.0 / 37.6 / 50.5 | +81% | +58% (+37 to +77); +62% | +27% (-4 to +66); +24% | +81% |
| trecrag, shuffled | 4 | 0.8 | 10629 | 10.4 / 41.2 / 74.3 | -20%, -17% (−5.9%) | batched g = 2 (−2.6%) | 12.3 / 39.6 / 68.6 | +17% | -2% (-9 to +24); -4% | -5% (-7 to +4); -8% | +6% |
| | | | | | | batched g = 4 (−5.9%) | 17.2 / 40.6 / 65.1 | +50% | -3% (-8 to +44); -1% | -12% (-15 to +38); -12% | +18% |
| | | | | | | batched g = 4, scope = queue (−5.9% one round; group 4.00, 0% x-round) | 17.2 / 40.6 / 65.1 | +50% | -3% (-8 to +44); -1% | -12% (-15 to +38); -12% | +18% |
| | | | | | | batched g = 8, scope = queue (−5.9% one round, −8.7% two; group 4.48, 12% x-round) | 17.2 / 49.5 / 72.2 | +49% | +18% (+6 to +47); +20% | -2% (-13 to +56); -3% | +47% |
| trecrag, shuffled | 4 | 0.9 | 10648 | 15.5 / 55.1 / 93.8 | -27%, -22% (−5.9%) | batched g = 2 (−2.6%) | 16.7 / 49.8 / 81.6 | +6% | -8% (-12 to -3); -10% | -6% (-15 to -6); -13% | +5% |
| | | | | | | batched g = 4 (−5.9%) | 19.8 / 48.3 / 75.8 | +26% | -12% (-22 to +3); -12% | -11% (-24 to -7); -19% | +17% |
| | | | | | | batched g = 4, scope = queue (−5.9% one round; group 4.00, 0% x-round) | 19.8 / 48.3 / 75.8 | +26% | -12% (-22 to +3); -12% | -11% (-24 to -7); -19% | +17% |
| | | | | | | batched g = 8, scope = queue (−5.9% one round, −8.7% two; group 4.90, 22% x-round) | 19.4 / 54.7 / 78.5 | +23% | +2% (-21 to +24); -1% | -6% (-30 to +2); -16% | +41% |
| trecrag, shuffled | 8 | 0.5 | 10606 | 9.8 / 21.6 / 32.0 | -13%, -14% (−9.4%) | batched g = 2 (−2.7%) | 11.9 / 21.8 / 32.4 | +26% | +0% (-1 to +3); +1% | +2% (-1 to +3); +1% | +4% |
| | | | | | | batched g = 4 (−5.7%) | 12.9 / 25.6 / 34.6 | +30% | +19% (+17 to +21); +19% | +4% (+4 to +11); +8% | +28% |
| | | | | | | batched g = 8 (−9.4%) | 21.8 / 32.1 / 41.8 | +134% | +50% (+32 to +55); +49% | +28% (+26 to +46); +31% | +67% |
| | | | | | | batched g = 4, scope = queue (−5.7% one round; group 4.00, 0% x-round) | 12.9 / 25.6 / 34.6 | +30% | +19% (+17 to +21); +19% | +4% (+4 to +11); +8% | +28% |
| | | | | | | batched g = 16, scope = queue (−9.4% one round, −12.4% two; group 8.08, 1% x-round) | 21.8 / 32.3 / 56.2 | +134% | +51% (+36 to +57); +50% | +73% (+63 to +86); +76% | +69% |
| trecrag, shuffled | 8 | 0.7 | 10604 | 14.7 / 45.0 / 76.9 | -20%, -24% (−9.4%) | batched g = 2 (−2.7%) | 17.0 / 44.0 / 71.2 | +12% | -2% (-5 to +1); -2% | -5% (-11 to -3); -7% | +4% |
| | | | | | | batched g = 4 (−5.7%) | 19.0 / 45.1 / 69.5 | +30% | +1% (-7 to +4); +0% | -5% (-17 to -1); -10% | +15% |
| | | | | | | batched g = 8 (−9.4%) | 30.9 / 51.8 / 73.0 | +103% | +17% (+3 to +27); +15% | +2% (-12 to +17); -5% | +38% |
| | | | | | | batched g = 4, scope = queue (−5.7% one round; group 4.00, 0% x-round) | 19.0 / 45.1 / 69.5 | +30% | +1% (-7 to +4); +0% | -5% (-17 to -1); -10% | +15% |
| | | | | | | batched g = 16, scope = queue (−9.4% one round, −12.4% two; group 8.45, 6% x-round) | 30.9 / 71.0 / 93.4 | +103% | +61% (+38 to +72); +58% | +33% (+9 to +55); +21% | +93% |
| trecrag, shuffled | 8 | 0.8 | 10612 | 20.5 / 74.8 / 136.8 | -28%, -30% (−9.4%) | batched g = 2 (−2.7%) | 20.4 / 69.1 / 119.6 | -1% | -7% (-12 to -2); -8% | -9% (-12 to -5); -13% | +3% |
| | | | | | | batched g = 4 (−5.7%) | 24.6 / 66.5 / 107.2 | +20% | -9% (-22 to -1); -11% | -12% (-22 to -8); -22% | +12% |
| | | | | | | batched g = 8 (−9.4%) | 32.8 / 69.1 / 102.2 | +54% | -2% (-26 to +8); -8% | -10% (-27 to -3); -25% | +25% |
| | | | | | | batched g = 4, scope = queue (−5.7% one round; group 4.00, 0% x-round) | 24.6 / 66.5 / 107.2 | +20% | -9% (-22 to -1); -11% | -12% (-22 to -8); -22% | +12% |
| | | | | | | batched g = 16, scope = queue (−9.4% one round, −12.4% two; group 8.89, 11% x-round) | 32.7 / 87.5 / 120.3 | +54% | +25% (-10 to +46); +17% | +11% (-19 to +18); -12% | +60% |
| trecrag, shuffled | 8 | 0.9 | 10629 | 27.6 / 266.3 / 451.5 | -32%, -41% (−9.4%) | batched g = 2 (−2.7%) | 26.4 / 195.3 / 363.2 | -3% | -11% (-21 to -8); -27% | -11% (-18 to -5); -20% | +2% |
| | | | | | | batched g = 4 (−5.7%) | 29.9 / 143.1 / 293.6 | +11% | -14% (-35 to -10); -46% | -22% (-30 to -11); -35% | +7% |
| | | | | | | batched g = 8 (−9.4%) | 35.3 / 106.1 / 232.9 | +31% | -12% (-48 to -6); -60% | -27% (-47 to -10); -48% | +21% |
| | | | | | | batched g = 4, scope = queue (−5.7% one round; group 4.00, 0% x-round) | 29.9 / 143.1 / 293.6 | +11% | -14% (-35 to -10); -46% | -22% (-30 to -11); -35% | +7% |
| | | | | | | batched g = 16, scope = queue (−9.4% one round, −12.4% two; group 9.49, 19% x-round) | 34.8 / 112.4 / 205.7 | +30% | +6% (-54 to +17); -58% | -24% (-52 to +4); -54% | +48% |
| bcp, real | 4 | 0.5 | 10631 | 5.8 / 9.8 / 13.9 | -14%, -15% (−10.6%) | batched g = 2 (−5.6%) | 5.9 / 11.2 / 15.1 | -1% | +18% (+13 to +21); +14% | +1% (-3 to +3); +9% | +26% |
| | | | | | | batched g = 4 (−10.6%) | 10.4 / 14.8 / 17.5 | +77% | +37% (+28 to +42); +51% | +26% (+12 to +29); +26% | +55% |
| | | | | | | batched g = 4, scope = queue (−10.6% one round; group 4.00, 0% x-round) | 10.4 / 14.8 / 17.5 | +77% | +37% (+28 to +42); +51% | +26% (+12 to +29); +26% | +55% |
| | | | | | | batched g = 8, scope = queue (−10.6% one round, −10.9% two; group 4.03, 1% x-round) | 10.4 / 14.9 / 23.1 | +77% | +37% (+28 to +44); +53% | +62% (+37 to +84); +66% | +55% |
| bcp, real | 4 | 0.7 | 10642 | 8.3 / 19.8 / 30.2 | -19%, -23% (−10.6%) | batched g = 2 (−5.6%) | 8.7 / 19.6 / 28.3 | +13% | +0% (-5 to +7); -1% | -5% (-13 to +0); -6% | +11% |
| | | | | | | batched g = 4 (−10.6%) | 14.4 / 22.5 / 30.0 | +71% | +12% (+4 to +22); +14% | -1% (-12 to +16); -1% | +37% |
| | | | | | | batched g = 4, scope = queue (−10.6% one round; group 4.00, 0% x-round) | 14.4 / 22.5 / 30.0 | +71% | +12% (+4 to +22); +14% | -1% (-12 to +16); -1% | +37% |
| | | | | | | batched g = 8, scope = queue (−10.6% one round, −10.9% two; group 4.19, 5% x-round) | 14.4 / 32.4 / 41.3 | +71% | +57% (+45 to +59); +63% | +41% (+6 to +64); +37% | +89% |
| bcp, real | 4 | 0.8 | 10629 | 9.8 / 28.5 / 47.9 | -29%, -33% (−10.6%) | batched g = 2 (−5.6%) | 11.2 / 26.4 / 40.2 | +12% | -10% (-12 to -4); -7% | -17% (-19 to -7); -16% | +8% |
| | | | | | | batched g = 4 (−10.6%) | 15.4 / 27.9 / 38.8 | +51% | -6% (-7 to +4); -2% | -20% (-26 to -6); -19% | +27% |
| | | | | | | batched g = 4, scope = queue (−10.6% one round; group 4.00, 0% x-round) | 15.4 / 27.9 / 38.8 | +51% | -6% (-7 to +4); -2% | -20% (-26 to -6); -19% | +27% |
| | | | | | | batched g = 8, scope = queue (−10.6% one round, −10.9% two; group 4.35, 9% x-round) | 15.3 / 38.6 / 48.7 | +50% | +31% (+28 to +47); +35% | +5% (-11 to +18); +2% | +63% |
| bcp, real | 4 | 0.9 | 10648 | 12.6 / 41.7 / 68.5 | -32%, -37% (−10.6%) | batched g = 2 (−5.6%) | 13.7 / 35.2 / 56.7 | +7% | -14% (-24 to -9); -15% | -18% (-29 to -8); -17% | +5% |
| | | | | | | batched g = 4 (−10.6%) | 16.4 / 34.5 / 50.4 | +28% | -14% (-27 to -8); -17% | -25% (-41 to -10); -26% | +21% |
| | | | | | | batched g = 4, scope = queue (−10.6% one round; group 4.00, 0% x-round) | 16.4 / 34.5 / 50.4 | +28% | -14% (-27 to -8); -17% | -25% (-41 to -10); -26% | +21% |
| | | | | | | batched g = 8, scope = queue (−10.6% one round, −10.9% two; group 4.61, 15% x-round) | 16.3 / 44.2 / 60.7 | +27% | +11% (-9 to +22); +6% | -2% (-33 to +6); -11% | +49% |
| bcp, real | 8 | 0.5 | 10606 | 9.1 / 19.7 / 28.6 | -18%, -22% (−14.8%) | batched g = 2 (−5.0%) | 11.1 / 18.9 / 27.6 | +22% | -4% (-4 to -3); -4% | -2% (-4 to +3); -3% | +4% |
| | | | | | | batched g = 4 (−9.2%) | 11.4 / 21.9 / 29.4 | +23% | +17% (+13 to +18); +11% | +1% (-3 to +5); +3% | +31% |
| | | | | | | batched g = 8 (−14.8%) | 19.8 / 28.5 / 34.2 | +120% | +35% (+33 to +38); +45% | +22% (+12 to +28); +20% | +62% |
| | | | | | | batched g = 4, scope = queue (−9.2% one round; group 4.00, 0% x-round) | 11.4 / 21.9 / 29.4 | +23% | +17% (+13 to +18); +11% | +1% (-3 to +5); +3% | +31% |
| | | | | | | batched g = 16, scope = queue (−14.8% one round, −15.2% two; group 8.05, 1% x-round) | 19.8 / 28.6 / 44.0 | +120% | +35% (+32 to +38); +45% | +57% (+50 to +79); +54% | +62% |
| bcp, real | 8 | 0.7 | 10604 | 12.2 / 34.8 / 57.6 | -29%, -30% (−14.8%) | batched g = 2 (−5.0%) | 13.7 / 33.1 / 52.7 | +16% | -6% (-8 to -0); -5% | -8% (-10 to -1); -9% | +6% |
| | | | | | | batched g = 4 (−9.2%) | 14.9 / 33.7 / 51.2 | +23% | -4% (-7 to +21); -3% | -10% (-12 to +5); -11% | +18% |
| | | | | | | batched g = 8 (−14.8%) | 23.3 / 39.3 / 55.2 | +104% | +9% (+6 to +46); +13% | -2% (-11 to +28); -4% | +45% |
| | | | | | | batched g = 4, scope = queue (−9.2% one round; group 4.00, 0% x-round) | 14.9 / 33.7 / 51.2 | +23% | -4% (-7 to +21); -3% | -10% (-12 to +5); -11% | +18% |
| | | | | | | batched g = 16, scope = queue (−14.8% one round, −15.2% two; group 8.24, 3% x-round) | 23.3 / 53.2 / 76.4 | +104% | +46% (+33 to +55); +53% | +30% (+24 to +52); +33% | +104% |
| bcp, real | 8 | 0.8 | 10612 | 15.6 / 48.2 / 80.1 | -32%, -35% (−14.8%) | batched g = 2 (−5.0%) | 16.3 / 43.5 / 67.1 | +11% | -7% (-18 to -7); -10% | -12% (-20 to -7); -16% | +4% |
| | | | | | | batched g = 4 (−9.2%) | 18.2 / 42.8 / 62.0 | +18% | -9% (-21 to -5); -11% | -18% (-25 to -7); -23% | +13% |
| | | | | | | batched g = 8 (−14.8%) | 28.0 / 46.2 / 62.0 | +82% | -0% (-22 to +8); -4% | -16% (-32 to -1); -23% | +34% |
| | | | | | | batched g = 4, scope = queue (−9.2% one round; group 4.00, 0% x-round) | 18.2 / 42.8 / 62.0 | +18% | -9% (-21 to -5); -11% | -18% (-25 to -7); -23% | +13% |
| | | | | | | batched g = 16, scope = queue (−14.8% one round, −15.2% two; group 8.49, 6% x-round) | 28.0 / 66.1 / 81.4 | +82% | +42% (+8 to +58); +37% | +14% (-19 to +40); +2% | +84% |
| bcp, real | 8 | 0.9 | 10629 | 21.8 / 72.9 / 132.5 | -44%, -46% (−14.8%) | batched g = 2 (−5.0%) | 20.2 / 60.1 / 108.3 | -8% | -17% (-23 to -11); -18% | -16% (-27 to -11); -18% | +3% |
| | | | | | | batched g = 4 (−9.2%) | 23.4 / 56.2 / 92.3 | +7% | -23% (-34 to -13); -23% | -28% (-44 to -18); -30% | +10% |
| | | | | | | batched g = 8 (−14.8%) | 29.6 / 56.5 / 80.3 | +39% | -22% (-40 to -11); -22% | -30% (-53 to -21); -39% | +27% |
| | | | | | | batched g = 4, scope = queue (−9.2% one round; group 4.00, 0% x-round) | 23.4 / 56.2 / 92.3 | +7% | -23% (-34 to -13); -23% | -28% (-44 to -18); -30% | +10% |
| | | | | | | batched g = 16, scope = queue (−14.8% one round, −15.2% two; group 8.90, 11% x-round) | 29.5 / 75.8 / 99.2 | +39% | +6% (-24 to +24); +4% | -11% (-44 to -3); -25% | +58% |
| bcp, shuffled | 4 | 0.5 | 10631 | 6.0 / 11.2 / 15.9 | -9%, -10% (−6.5%) | batched g = 2 (−3.0%) | 6.5 / 13.2 / 17.1 | +3% | +21% (+10 to +23); +17% | +4% (+2 to +7); +7% | +25% |
| | | | | | | batched g = 4 (−6.5%) | 11.0 / 16.3 / 20.6 | +88% | +41% (+33 to +47); +45% | +28% (+23 to +34); +29% | +53% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 11.0 / 16.3 / 20.6 | +88% | +41% (+33 to +47); +45% | +28% (+23 to +34); +29% | +53% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −9.1% two; group 4.05, 1% x-round) | 11.0 / 16.5 / 29.3 | +88% | +42% (+38 to +48); +47% | +80% (+59 to +94); +84% | +54% |
| bcp, shuffled | 4 | 0.7 | 10642 | 8.3 / 21.3 / 46.6 | -14%, -14% (−6.5%) | batched g = 2 (−3.0%) | 9.2 / 22.1 / 40.1 | +19% | +5% (-20 to +10); +3% | +1% (-14 to +9); -14% | +11% |
| | | | | | | batched g = 4 (−6.5%) | 15.2 / 25.5 / 39.3 | +77% | +19% (-22 to +31); +20% | +9% (-25 to +20); -16% | +35% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 15.2 / 25.5 / 39.3 | +77% | +19% (-22 to +31); +20% | +9% (-25 to +20); -16% | +35% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −9.1% two; group 4.22, 6% x-round) | 15.1 / 35.2 / 48.9 | +77% | +66% (+2 to +75); +65% | +36% (-20 to +70); +5% | +87% |
| bcp, shuffled | 4 | 0.8 | 10629 | 10.4 / 43.0 / 105.3 | -14%, -21% (−6.5%) | batched g = 2 (−3.0%) | 12.3 / 37.8 / 82.1 | +17% | +2% (-22 to +2); -12% | -3% (-27 to -2); -22% | +8% |
| | | | | | | batched g = 4 (−6.5%) | 16.5 / 38.0 / 70.6 | +57% | +13% (-33 to +20); -12% | -2% (-34 to +0); -33% | +30% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 16.5 / 38.0 / 70.6 | +57% | +13% (-33 to +20); -12% | -2% (-34 to +0); -33% | +30% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −9.1% two; group 4.47, 12% x-round) | 16.5 / 46.2 / 77.4 | +56% | +48% (-26 to +63); +7% | +22% (-34 to +24); -27% | +72% |
| bcp, shuffled | 4 | 0.9 | 10648 | 12.9 / 43.1 / 78.2 | -23%, -21% (−6.5%) | batched g = 2 (−3.0%) | 14.7 / 39.3 / 68.0 | +13% | -5% (-12 to -1); -9% | -8% (-14 to -3); -13% | +6% |
| | | | | | | batched g = 4 (−6.5%) | 17.6 / 39.7 / 62.5 | +34% | -4% (-16 to +4); -8% | -14% (-29 to -6); -20% | +20% |
| | | | | | | batched g = 4, scope = queue (−6.5% one round; group 4.00, 0% x-round) | 17.6 / 39.7 / 62.5 | +34% | -4% (-16 to +4); -8% | -14% (-29 to -6); -20% | +20% |
| | | | | | | batched g = 8, scope = queue (−6.5% one round, −9.1% two; group 4.73, 18% x-round) | 17.4 / 47.7 / 65.6 | +32% | +18% (-5 to +28); +11% | -7% (-33 to +13); -16% | +49% |
| bcp, shuffled | 8 | 0.5 | 10606 | 8.9 / 18.2 / 26.8 | -13%, -15% (−10.4%) | batched g = 2 (−3.1%) | 11.1 / 18.2 / 26.8 | +26% | -1% (-2 to -1); -0% | +3% (-2 to +3); +0% | +3% |
| | | | | | | batched g = 4 (−6.1%) | 11.4 / 21.5 / 29.3 | +27% | +22% (+17 to +23); +18% | +7% (-1 to +11); +9% | +31% |
| | | | | | | batched g = 8 (−10.4%) | 20.7 / 27.2 / 34.2 | +135% | +45% (+41 to +51); +49% | +31% (+18 to +37); +28% | +64% |
| | | | | | | batched g = 4, scope = queue (−6.1% one round; group 4.00, 0% x-round) | 11.4 / 21.5 / 29.3 | +27% | +22% (+17 to +23); +18% | +7% (-1 to +11); +9% | +31% |
| | | | | | | batched g = 16, scope = queue (−10.4% one round, −11.8% two; group 8.06, 1% x-round) | 20.7 / 27.6 / 47.7 | +135% | +45% (+41 to +50); +52% | +82% (+58 to +98); +78% | +64% |
| bcp, shuffled | 8 | 0.7 | 10604 | 12.8 / 38.2 / 58.7 | -21%, -24% (−10.4%) | batched g = 2 (−3.1%) | 15.8 / 37.2 / 55.8 | +13% | -3% (-4 to -1); -3% | -2% (-6 to +2); -5% | +4% |
| | | | | | | batched g = 4 (−6.1%) | 16.2 / 38.4 / 56.2 | +29% | +1% (-0 to +24); +0% | -5% (-9 to +13); -4% | +16% |
| | | | | | | batched g = 8 (−10.4%) | 28.8 / 45.1 / 61.8 | +105% | +15% (+13 to +47); +18% | +4% (-2 to +40); +5% | +42% |
| | | | | | | batched g = 4, scope = queue (−6.1% one round; group 4.00, 0% x-round) | 16.2 / 38.4 / 56.2 | +29% | +1% (-0 to +24); +0% | -5% (-9 to +13); -4% | +16% |
| | | | | | | batched g = 16, scope = queue (−10.4% one round, −11.8% two; group 8.33, 4% x-round) | 28.7 / 64.9 / 82.5 | +104% | +65% (+48 to +76); +70% | +40% (+35 to +49); +41% | +99% |
| bcp, shuffled | 8 | 0.8 | 10612 | 15.1 / 47.3 / 92.9 | -23%, -27% (−10.4%) | batched g = 2 (−3.1%) | 16.5 / 44.8 / 80.5 | +12% | -5% (-20 to -3); -5% | -7% (-19 to -6); -13% | +4% |
| | | | | | | batched g = 4 (−6.1%) | 18.9 / 45.5 / 76.6 | +25% | -3% (-26 to +1); -4% | -9% (-30 to -5); -18% | +12% |
| | | | | | | batched g = 8 (−10.4%) | 29.5 / 50.3 / 78.4 | +90% | +8% (-26 to +14); +7% | -7% (-33 to +7); -16% | +35% |
| | | | | | | batched g = 4, scope = queue (−6.1% one round; group 4.00, 0% x-round) | 18.9 / 45.5 / 76.6 | +25% | -3% (-26 to +1); -4% | -9% (-30 to -5); -18% | +12% |
| | | | | | | batched g = 16, scope = queue (−10.4% one round, −11.8% two; group 8.57, 7% x-round) | 29.5 / 70.7 / 94.1 | +90% | +47% (-4 to +60); +50% | +23% (-28 to +43); +1% | +80% |
| bcp, shuffled | 8 | 0.9 | 10629 | 21.8 / 76.0 / 144.0 | -33%, -30% (−10.4%) | batched g = 2 (−3.1%) | 21.3 / 68.2 / 124.9 | -2% | -8% (-16 to -5); -10% | -11% (-17 to -8); -13% | +3% |
| | | | | | | batched g = 4 (−6.1%) | 25.1 / 64.0 / 114.7 | +17% | -13% (-26 to -7); -16% | -14% (-31 to -12); -20% | +10% |
| | | | | | | batched g = 8 (−10.4%) | 31.8 / 64.6 / 103.1 | +45% | -11% (-31 to -4); -15% | -20% (-44 to -11); -28% | +23% |
| | | | | | | batched g = 4, scope = queue (−6.1% one round; group 4.00, 0% x-round) | 25.1 / 64.0 / 114.7 | +17% | -13% (-26 to -7); -16% | -14% (-31 to -12); -20% | +10% |
| | | | | | | batched g = 16, scope = queue (−10.4% one round, −11.8% two; group 9.08, 14% x-round) | 31.7 / 84.2 / 118.2 | +44% | +18% (-18 to +32); +11% | +3% (-38 to +15); -18% | +57% |

## 3. Summary: the predicted change of round latency

Median over the ten per-seed changes of a cell (two sources × five seeds), with the lowest and highest of them for p95.

| rounds | w | g | ρ 0.5: Δp50 / Δp95 (range) / Δp99 | ρ 0.7: Δp50 / Δp95 (range) / Δp99 | ρ 0.8: Δp50 / Δp95 (range) / Δp99 | ρ 0.9: Δp50 / Δp95 (range) / Δp99 |
|---|---:|---:|---|---|---|---|
| real | 4 | 2 | -1% / +17% (+3 to +21) / +1% | +10% / -2% (-26 to +7) / -6% | +12% / -10% (-53 to -4) / -16% | +5% / -14% (-48 to -9) / -18% |
| real | 4 | 4 | +78% / +33% (+22 to +42) / +20% | +67% / +11% (-46 to +22) / -3% | +50% / -5% (-63 to +4) / -17% | +22% / -17% (-76 to -8) / -26% |
| real | 4 | 4 (queue) | +78% / +33% (+22 to +42) / +20% | +67% / +11% (-46 to +22) / -3% | +50% / -5% (-63 to +4) / -17% | +22% / -17% (-76 to -8) / -26% |
| real | 4 | 8 (queue) | +78% / +33% (+25 to +44) / +64% | +67% / +47% (-48 to +63) / +33% | +49% / +30% (-57 to +47) / +5% | +21% / +4% (-75 to +22) / -8% |
| real | 8 | 2 | +23% / -3% (-5 to -1) / -2% | +16% / -6% (-27 to -0) / -9% | -2% / -8% (-35 to -7) / -12% | -8% / -16% (-33 to -11) / -16% |
| real | 8 | 4 | +23% / +14% (+10 to +18) / -0% | +23% / -6% (-39 to +21) / -11% | +13% / -11% (-59 to -5) / -20% | +5% / -25% (-57 to -13) / -27% |
| real | 8 | 4 (queue) | +23% / +14% (+10 to +18) / -0% | +23% / -6% (-39 to +21) / -11% | +13% / -11% (-59 to -5) / -20% | +5% / -25% (-57 to -13) / -27% |
| real | 8 | 8 | +121% / +35% (+29 to +52) / +21% | +104% / +8% (-32 to +46) / -6% | +65% / -3% (-58 to +8) / -16% | +34% / -23% (-64 to -11) / -29% |
| real | 8 | 16 (queue) | +121% / +36% (+29 to +54) / +56% | +104% / +44% (-10 to +57) / +30% | +65% / +35% (-46 to +58) / +9% | +34% / +5% (-60 to +24) / -12% |
| shuffled | 4 | 2 | +2% / +21% (+10 to +23) / +4% | +20% / +4% (-20 to +10) / -1% | +17% / -1% (-22 to +24) / -4% | +10% / -7% (-12 to -1) / -7% |
| shuffled | 4 | 4 | +88% / +43% (+33 to +50) / +29% | +79% / +17% (-22 to +31) / +9% | +54% / +4% (-33 to +44) / -7% | +29% / -10% (-22 to +4) / -12% |
| shuffled | 4 | 4 (queue) | +88% / +43% (+33 to +50) / +29% | +79% / +17% (-22 to +31) / +9% | +54% / +4% (-33 to +44) / -7% | +29% / -10% (-22 to +4) / -12% |
| shuffled | 4 | 8 (queue) | +88% / +44% (+38 to +50) / +82% | +79% / +63% (+2 to +77) / +35% | +54% / +32% (-26 to +63) / +8% | +27% / +6% (-21 to +28) / -7% |
| shuffled | 8 | 2 | +26% / -1% (-2 to +3) / +2% | +12% / -3% (-5 to +1) / -4% | +5% / -5% (-20 to -2) / -8% | -3% / -9% (-21 to -5) / -11% |
| shuffled | 8 | 4 | +28% / +20% (+17 to +23) / +6% | +30% / +1% (-7 to +24) / -5% | +25% / -5% (-26 to +1) / -10% | +15% / -13% (-35 to -7) / -16% |
| shuffled | 8 | 4 (queue) | +28% / +20% (+17 to +23) / +6% | +30% / +1% (-7 to +24) / -5% | +25% / -5% (-26 to +1) / -10% | +15% / -13% (-35 to -7) / -16% |
| shuffled | 8 | 8 | +135% / +46% (+32 to +55) / +30% | +104% / +16% (+3 to +47) / +2% | +81% / +6% (-26 to +14) / -8% | +41% / -11% (-48 to -4) / -20% |
| shuffled | 8 | 16 (queue) | +135% / +46% (+36 to +57) / +76% | +104% / +63% (+38 to +76) / +36% | +81% / +42% (-10 to +60) / +15% | +40% / +11% (-54 to +32) / -9% |

### Cross-round groups: what the replay formed

Mean group size, and the share of multi-member groups that span more than one round (mean of the two sources).

| rounds | w | g (queue) | ρ 0.5: group size / x-round | ρ 0.7: group size / x-round | ρ 0.8: group size / x-round | ρ 0.9: group size / x-round |
|---|---:|---:|---|---|---|---|
| real | 4 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| real | 4 | 8 | 4.04 / 1% | 4.25 / 6% | 4.42 / 10% | 4.70 / 18% |
| real | 8 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| real | 8 | 16 | 8.06 / 1% | 8.31 / 4% | 8.61 / 8% | 9.00 / 13% |
| shuffled | 4 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| shuffled | 4 | 8 | 4.04 / 1% | 4.24 / 6% | 4.48 / 12% | 4.81 / 20% |
| shuffled | 8 | 4 | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% | 4.00 / 0% |
| shuffled | 8 | 16 | 8.07 / 1% | 8.39 / 5% | 8.73 / 9% | 9.29 / 16% |

How to read it. With c = 3 workers a round of 8 needs ⌈8/3⌉ = 3 waves of single services when the server is idle; one worker serving all 8 needs 8 × (1 − saving) ≈ 7 of them, and two groups of 4 need 4 × (1 − saving) ≈ 3.6. So grouping lengthens the *median* round at every load (Δp50 > 0), most for g = w, and the scan saving has to pay that back in the queue. It does where the queue is the latency: the tail at high ρ. The `grouping only` column is the price, `scan only` the most the saving could buy.

Cross-round groups (the `(queue)` rows).

- **g = 4, scope = queue is group for group the same as g = 4, scope = round** on this grid, and the replay shows it (0% cross-round groups, identical rows). The reason is arithmetic, not load: a burst enqueues a whole round, every width here (4, 8) is a multiple of 4, and FIFO hands out the queue in order, so the queue always starts at a group boundary and the next 4 sub-queries are always one round's. The scope can only change the groups when g is larger than what round scope would take (g > w, or widths that are not multiples of g), under a discipline that reorders, or with drops.
- **g = 2w, scope = queue** is where the batch grows under load: one round when one is queued (the groups of round-scope g = w), two rounds when two or more are. It is predicted to be **no better than round-scope g = w, and worse in the tail**: the second round adds 0.2 to 1.1 points of saving (§1b), doubles the time one worker is held, and ties the first round's completion to the second's (a group completes together); at ρ 0.9, 13 to 20% of the groups are two rounds. Compare the `8 (queue)` row with `4` at w = 4 and `16 (queue)` with `8` at w = 8.
- What the replay cannot credit is the same as above, plus one thing in favour of large groups: fewer, longer scans leave the other workers' memory bandwidth alone for longer. The timed grid decides.

