# T1 what-if: trace-driven predictions from E3's recorded runs

**Simulation, not measurement.** Each row replays the recorded release times and per-sub-query service times of E3's FIFO runs (decomposed sub-query rounds, burst, c = 3, nprobe 256, k′ 2000; five seeds pooled, ≈ 10.6k rounds per point; Mac, provisional absolutes) through `analyze_load.simulate_policy`. The service times are the ones recorded under FIFO at that load; a policy that changes the load on the workers (shedding) would also change them (E3: service p50 grows ~1.5× from ρ 0.3 to 0.9), which the replay cannot show. Times in ms.

## 1. One width per run: the three disciplines are the same queue

Largest difference between the simulated completion times of FIFO and of each other discipline, over all sub-queries of the point (0 = identical order of service).

| source | w | ρ | rounds | FIFO round p50 / p95 / p99 (simulated) | max abs diff, pure SRPT (ns) | aged SRPT, 10 ms (ns) | EDF (ns) |
|---|---:|---:|---:|---|---:|---:|---:|
| trecrag | 4 | 0.5 | 10631 | 6.5 / 12.1 / 17.2 | 0 | 0 | 0 |
| trecrag | 4 | 0.7 | 10642 | 9.0 / 67.7 / 932.6 | 0 | 0 | 0 |
| trecrag | 4 | 0.8 | 10629 | 11.8 / 65.5 / 159.0 | 0 | 0 | 0 |
| trecrag | 4 | 0.9 | 10648 | 16.2 / 131.0 / 352.7 | 0 | 0 | 0 |
| trecrag | 8 | 0.5 | 10606 | 9.6 / 20.8 / 32.1 | 0 | 0 | 0 |
| trecrag | 8 | 0.7 | 10604 | 14.6 / 48.6 / 102.7 | 0 | 0 | 0 |
| trecrag | 8 | 0.8 | 10612 | 20.0 / 76.2 / 189.0 | 0 | 0 | 0 |
| trecrag | 8 | 0.9 | 10629 | 25.2 / 108.9 / 316.0 | 0 | 0 | 0 |
| bcp | 4 | 0.5 | 10631 | 5.8 / 9.8 / 13.9 | 0 | 0 | 0 |
| bcp | 4 | 0.7 | 10642 | 8.3 / 19.8 / 30.2 | 0 | 0 | 0 |
| bcp | 4 | 0.8 | 10629 | 9.8 / 28.5 / 47.9 | 0 | 0 | 0 |
| bcp | 4 | 0.9 | 10648 | 12.6 / 41.7 / 68.5 | 0 | 0 | 0 |
| bcp | 8 | 0.5 | 10606 | 9.1 / 19.7 / 28.6 | 0 | 0 | 0 |
| bcp | 8 | 0.7 | 10604 | 12.2 / 34.8 / 57.6 | 0 | 0 | 0 |
| bcp | 8 | 0.8 | 10612 | 15.6 / 48.2 / 80.1 | 0 | 0 | 0 |
| bcp | 8 | 0.9 | 10629 | 21.8 / 72.9 / 132.5 | 0 | 0 | 0 |

## 2. Admission control (shed-round) on the same traces

D = 2× and 4× the cell's simulated FIFO round p50 at ρ = 0.5. The estimate starts from the saturation run's mean service time (c ÷ saturation QPS) and then follows the EWMA of the replayed services. Goodput = rounds within D per second.

| source | w | ρ | D (ms) | FIFO p95 / p99 | **predicted shed rate** | admitted p50 / p95 / p99 | p95 change | p99 change | FIFO: rounds within D | shed-round: offered rounds within D | goodput FIFO → shed-round (rounds/s) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|
| trecrag | 4 | 0.5 | 13.1 | 12.1 / 17.2 | **0.9%** | 6.5 / 11.4 / 14.5 | -6% | -16% | 96.6% | 97.1% | 69.9 → 70.2 |
| trecrag | 4 | 0.5 | 26.2 | 12.1 / 17.2 | **0.0%** | 6.5 / 12.1 / 17.2 | -0% | -0% | 100.0% | 100.0% | 72.3 → 72.3 |
| trecrag | 4 | 0.7 | 13.1 | 67.7 / 932.6 | **6.3%** | 8.7 / 15.0 / 17.5 | -78% | -98% | 74.7% | 83.1% | 75.7 → 84.2 |
| trecrag | 4 | 0.7 | 26.2 | 67.7 / 932.6 | **1.2%** | 8.9 / 22.0 / 28.1 | -68% | -97% | 91.4% | 96.9% | 92.7 → 98.2 |
| trecrag | 4 | 0.8 | 13.1 | 65.5 / 159.0 | **11.3%** | 9.6 / 16.0 / 18.1 | -76% | -89% | 57.0% | 71.7% | 66.0 → 83.0 |
| trecrag | 4 | 0.8 | 26.2 | 65.5 / 159.0 | **2.8%** | 11.1 / 25.4 / 30.2 | -61% | -81% | 85.5% | 93.3% | 98.9 → 108.0 |
| trecrag | 4 | 0.9 | 13.1 | 131.0 / 352.7 | **15.7%** | 10.3 / 16.4 / 18.5 | -87% | -95% | 39.1% | 63.6% | 51.0 → 82.9 |
| trecrag | 4 | 0.9 | 26.2 | 131.0 / 352.7 | **5.2%** | 13.0 / 27.0 / 30.6 | -79% | -91% | 71.2% | 88.5% | 92.8 → 115.4 |
| trecrag | 8 | 0.5 | 19.2 | 20.8 / 32.1 | **2.6%** | 9.5 / 18.1 / 21.5 | -13% | -33% | 93.1% | 94.1% | 33.6 → 33.9 |
| trecrag | 8 | 0.5 | 38.5 | 20.8 / 32.1 | **0.2%** | 9.6 / 20.5 / 29.1 | -2% | -10% | 99.4% | 99.6% | 35.8 → 35.9 |
| trecrag | 8 | 0.7 | 19.2 | 48.6 / 102.7 | **12.9%** | 13.2 / 22.2 / 25.1 | -54% | -76% | 65.1% | 74.5% | 32.8 → 37.6 |
| trecrag | 8 | 0.7 | 38.5 | 48.6 / 102.7 | **2.5%** | 14.2 / 34.2 / 41.0 | -30% | -60% | 91.3% | 95.3% | 46.1 → 48.1 |
| trecrag | 8 | 0.8 | 19.2 | 76.2 / 189.0 | **18.9%** | 14.1 / 23.0 / 25.4 | -70% | -87% | 48.2% | 65.5% | 27.8 → 37.8 |
| trecrag | 8 | 0.8 | 38.5 | 76.2 / 189.0 | **4.9%** | 17.4 / 37.5 / 42.5 | -51% | -78% | 82.0% | 91.4% | 47.4 → 52.8 |
| trecrag | 8 | 0.9 | 19.2 | 108.9 / 316.0 | **23.0%** | 14.6 / 23.0 / 25.1 | -79% | -92% | 35.2% | 60.2% | 22.9 → 39.1 |
| trecrag | 8 | 0.9 | 38.5 | 108.9 / 316.0 | **7.3%** | 20.4 / 38.7 / 42.6 | -64% | -87% | 70.2% | 87.8% | 45.6 → 57.1 |
| bcp | 4 | 0.5 | 11.6 | 9.8 / 13.9 | **0.6%** | 5.8 / 9.5 / 12.4 | -3% | -10% | 97.6% | 97.8% | 70.6 → 70.7 |
| bcp | 4 | 0.5 | 23.3 | 9.8 / 13.9 | **0.0%** | 5.8 / 9.8 / 13.9 | -0% | -0% | 99.9% | 99.9% | 72.2 → 72.2 |
| bcp | 4 | 0.7 | 11.6 | 19.8 / 30.2 | **5.7%** | 8.2 / 13.0 / 15.4 | -34% | -49% | 77.9% | 83.0% | 78.9 → 84.1 |
| bcp | 4 | 0.7 | 23.3 | 19.8 / 30.2 | **0.7%** | 8.3 / 18.3 / 23.5 | -8% | -22% | 97.1% | 98.1% | 98.5 → 99.4 |
| bcp | 4 | 0.8 | 11.6 | 28.5 / 47.9 | **10.2%** | 8.8 / 14.1 / 16.1 | -51% | -66% | 60.9% | 71.9% | 70.4 → 83.2 |
| bcp | 4 | 0.8 | 23.3 | 28.5 / 47.9 | **1.9%** | 9.5 / 21.9 / 25.7 | -23% | -46% | 91.1% | 94.9% | 105.4 → 109.8 |
| bcp | 4 | 0.9 | 11.6 | 41.7 / 68.5 | **14.7%** | 9.2 / 14.5 / 16.2 | -65% | -76% | 44.3% | 64.1% | 57.8 → 83.6 |
| bcp | 4 | 0.9 | 23.3 | 41.7 / 68.5 | **4.0%** | 11.4 / 23.7 / 26.6 | -43% | -61% | 79.7% | 90.5% | 103.9 → 117.9 |
| bcp | 8 | 0.5 | 18.2 | 19.7 / 28.6 | **2.5%** | 9.0 / 17.0 / 20.2 | -13% | -29% | 93.5% | 94.5% | 33.7 → 34.1 |
| bcp | 8 | 0.5 | 36.5 | 19.7 / 28.6 | **0.1%** | 9.1 / 19.6 / 27.3 | -1% | -5% | 99.8% | 99.8% | 36.0 → 36.0 |
| bcp | 8 | 0.7 | 18.2 | 34.8 / 57.6 | **8.9%** | 10.9 / 19.9 / 23.1 | -43% | -60% | 76.0% | 82.1% | 38.3 → 41.4 |
| bcp | 8 | 0.7 | 36.5 | 34.8 / 57.6 | **1.5%** | 12.1 / 29.3 / 36.9 | -16% | -36% | 95.5% | 97.4% | 48.2 → 49.1 |
| bcp | 8 | 0.8 | 18.2 | 48.2 / 80.1 | **14.7%** | 12.9 / 21.3 / 23.7 | -56% | -70% | 58.4% | 71.1% | 33.7 → 41.1 |
| bcp | 8 | 0.8 | 36.5 | 48.2 / 80.1 | **3.0%** | 14.6 / 33.7 / 38.8 | -30% | -52% | 89.7% | 94.5% | 51.8 → 54.5 |
| bcp | 8 | 0.9 | 18.2 | 72.9 / 132.5 | **21.4%** | 13.8 / 21.7 / 23.6 | -70% | -82% | 40.1% | 62.2% | 26.1 → 40.5 |
| bcp | 8 | 0.9 | 36.5 | 72.9 / 132.5 | **6.0%** | 18.4 / 36.1 / 40.2 | -50% | -70% | 76.8% | 89.7% | 49.9 → 58.4 |

**Lock-out without the empty-queue rule.** With the rule as first specified (shed whenever the estimate exceeds D, even into an empty queue), 11 of these 32 rows shed more than 99% of their rounds: trecrag w4 ρ 0.7 D 2×, trecrag w4 ρ 0.7 D 4×, trecrag w8 ρ 0.7 D 2×, trecrag w8 ρ 0.8 D 2×, trecrag w8 ρ 0.9 D 2×, bcp w4 ρ 0.7 D 2×, bcp w4 ρ 0.8 D 2×, bcp w4 ρ 0.9 D 2×, bcp w8 ρ 0.7 D 2×, bcp w8 ρ 0.8 D 2×, bcp w8 ρ 0.9 D 2×. The average only moves when a query is served, so once a stall lifts it past D × c ÷ w nothing is admitted and nothing can bring it down. The table above uses the fixed rule.

## 3. Mixed widths (model): where round-SRPT is not FIFO

A queueing model, one step further from the data: Poisson round arrivals, widths 4 and 8 alternating, at the sub-query rate of the E3 trecrag w = 8 run of that ρ, with service times drawn (i.i.d., so without the stalls' time structure) from that run's recorded ones. 40k rounds per row. `age` is the SRPT ageing step per unserved sub-query; age 0 is FIFO, `inf` is pure SRPT.

| ρ | discipline | all rounds p50 / p95 / p99 | w = 4: p50 / p95 / p99 | w = 8: p50 / p95 / p99 | worst round |
|---:|---|---|---|---|---:|
| 0.5 | fifo | 9.2 / 15.0 / 20.6 | 6.2 / 13.9 / 18.9 | 9.7 / 16.2 / 21.5 | 70.4 |
| 0.5 | round-srpt, age 3 ms | 8.9 / 15.1 / 21.7 | 6.2 / 10.3 / 12.5 | 9.9 / 17.9 / 24.5 | 70.2 |
| 0.5 | round-srpt, age 10 ms (default) | 8.9 / 15.2 / 22.1 | 6.2 / 10.0 / 11.7 | 9.9 / 18.2 / 24.8 | 70.2 |
| 0.5 | round-srpt, age 30 ms | 8.9 / 15.2 / 22.2 | 6.2 / 9.9 / 11.6 | 9.9 / 18.2 / 25.0 | 70.2 |
| 0.5 | round-srpt, pure | 8.9 / 15.2 / 22.2 | 6.2 / 9.9 / 11.6 | 9.9 / 18.2 / 25.0 | 70.2 |
| 0.5 | edf | 9.2 / 15.0 / 20.6 | 6.2 / 13.9 / 18.9 | 9.7 / 16.2 / 21.5 | 70.4 |
| 0.7 | fifo | 12.7 / 28.9 / 40.9 | 10.2 / 27.6 / 39.9 | 13.3 / 30.1 / 41.9 | 97.1 |
| 0.7 | round-srpt, age 3 ms | 12.2 / 29.6 / 41.4 | 8.9 / 17.8 / 28.4 | 14.8 / 34.0 / 45.9 | 87.9 |
| 0.7 | round-srpt, age 10 ms (default) | 11.9 / 29.9 / 44.4 | 8.7 / 14.8 / 18.1 | 15.2 / 35.9 / 50.7 | 98.2 |
| 0.7 | round-srpt, age 30 ms | 11.8 / 30.2 / 44.9 | 8.6 / 14.2 / 16.6 | 15.2 / 36.5 / 51.4 | 108.2 |
| 0.7 | round-srpt, pure | 11.8 / 30.2 / 45.4 | 8.6 / 14.1 / 16.5 | 15.2 / 36.5 / 52.0 | 108.0 |
| 0.7 | edf | 12.7 / 28.9 / 40.9 | 10.2 / 27.6 / 39.9 | 13.3 / 30.1 / 41.9 | 97.1 |
| 0.8 | fifo | 15.5 / 40.6 / 56.3 | 14.6 / 39.1 / 54.9 | 16.4 / 42.0 / 57.7 | 104.6 |
| 0.8 | round-srpt, age 3 ms | 14.1 / 40.8 / 56.6 | 10.9 / 27.9 / 44.0 | 18.7 / 46.1 / 61.8 | 104.9 |
| 0.8 | round-srpt, age 10 ms (default) | 13.3 / 43.1 / 62.1 | 10.1 / 17.3 / 23.5 | 19.4 / 51.7 / 69.3 | 111.2 |
| 0.8 | round-srpt, age 30 ms | 13.1 / 43.7 / 64.8 | 9.9 / 15.7 / 17.9 | 19.4 / 52.7 / 74.1 | 122.5 |
| 0.8 | round-srpt, pure | 13.1 / 43.9 / 65.4 | 9.8 / 15.4 / 17.5 | 19.4 / 53.2 / 75.0 | 122.8 |
| 0.8 | edf | 15.5 / 40.6 / 56.3 | 14.6 / 39.1 / 54.9 | 16.4 / 42.0 / 57.7 | 104.6 |
| 0.9 | fifo | 19.2 / 57.7 / 82.5 | 18.0 / 56.0 / 81.0 | 20.8 / 59.2 / 84.1 | 142.0 |
| 0.9 | round-srpt, age 3 ms | 17.4 / 57.0 / 82.1 | 12.8 / 44.9 / 70.5 | 24.2 / 63.8 / 88.3 | 144.1 |
| 0.9 | round-srpt, age 10 ms (default) | 14.9 / 61.0 / 86.3 | 11.1 / 25.2 / 49.1 | 25.3 / 71.6 / 95.7 | 150.1 |
| 0.9 | round-srpt, age 30 ms | 13.9 / 62.4 / 96.2 | 10.5 / 16.6 / 19.4 | 25.5 / 78.0 / 110.8 | 168.9 |
| 0.9 | round-srpt, pure | 13.7 / 62.9 / 97.8 | 10.4 / 16.0 / 18.1 | 25.5 / 78.6 / 112.5 | 187.2 |
| 0.9 | edf | 19.2 / 57.7 / 82.5 | 18.0 / 56.0 / 81.0 | 20.8 / 59.2 / 84.1 | 142.0 |
