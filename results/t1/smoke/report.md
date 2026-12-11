# T1 SMOKE RUN: NOT A RESULT

Machine state: `{"platform": "darwin", "checked": true, "on_ac": false, "low_power_mode": false, "caffeinated": false, "dirty": ["on battery (plug in: battery timings were ~2x off in E3)"]}`. One seed, a few hundred rounds per point, taken to exercise the code path end to end. Do not quote any number below.

# T1: round-aware scheduling and admission control (smoke)

- engine `coded(nlist=2200,dim=256,budget=Fixed(220),kprime=2000,rerank=6bit-residual)`, c = 3, burst; saturation 1241 QPS (median of 1 passes, mean service 2.42 ms); git ['6a0a51b-dirty']
- every policy of a (cell, ρ) is offered the same sub-query rate, ρ × saturation, with the same arrival seeds
- times in ms; [·] = 95% block-bootstrap interval (1 s blocks); latencies are of admitted rounds

## Deadlines (frozen by the calibration run: FIFO, ρ = 0.5)

| cell | round p50 at ρ 0.5 | D = 2× | D = 4× |
|---|---:|---:|---:|
| subq-trecrag_w8 | 5.49 | 10.99 | 21.98 |
| subq-trecrag_wmix | 5.21 | 10.41 | 20.83 |

## Queue discipline: fifo vs round-srpt vs edf (no admission control)

| cell | ρ (utilisation) | policy | rounds | service p50 | query p99 | round p50 | round p95 [CI] | round p99 [CI] | Δ p95 vs fifo: pooled (per seed: median, range) | Δ p99 vs fifo | A/A floor p95 / p99 (largest per-seed) | verdict p95 / p99 | measured ÷ simulated p50 / p95 / p99 | shed rate | recall@50 |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---:|---:|
| subq-trecrag_w8 | 0.9 (0.81) | fifo | 337 | 2.3 | 42.7 | 12.5 | 34.3 [24.7–36.3] | 44.7 [31.6–54.7] |  |  | 3% / 0% |  | 1.00 / 1.00 / 1.00 | 0 | 0.969 |
| subq-trecrag_w8 | 0.9 (0.79) | fifo (A/A copy) | 337 | 2.2 | 42.7 | 11.7 | 33.3 [24.0–36.5] | 44.6 [31.0–54.5] | -3% (seeds: -3%, -3 to -3) | -0% (seeds: -0%, -0 to -0) | 3% / 0% |  | 1.00 / 1.00 / 1.00 | 0 | 0.969 |
| subq-trecrag_w8 | 0.9 (0.80) | round-srpt (age 10 ms) | 337 | 2.2 | 43.3 | 12.2 | 33.5 [24.3–36.6] | 44.5 [31.4–54.2] | -2% (seeds: -2%, -2 to -2) | -0% (seeds: -0%, -0 to -0) | 3% / 0% | n/a (1 seed) / n/a (1 seed) | 1.00 / 1.00 / 1.00 | 0 | 0.969 |
| subq-trecrag_w8 | 0.9 (0.80) | edf | 337 | 2.2 | 42.6 | 12.0 | 33.3 [24.2–36.5] | 44.1 [31.7–52.9] | -3% (seeds: -3%, -3 to -3) | -1% (seeds: -1%, -1 to -1) | 3% / 0% | n/a (1 seed) / n/a (1 seed) | 1.00 / 1.00 / 1.00 | 0 | 0.969 |
| subq-trecrag_wmix | 0.9 (0.83) | fifo | 336 | 2.3 | 38.9 | 10.7 | 35.5 [25.3–37.7] | 39.9 [37.8–42.0] |  |  | 0% / 1% |  | 1.00 / 1.00 / 1.00 | 0 | 0.970 |
| subq-trecrag_wmix | 0.9 (0.81) | fifo (A/A copy) | 336 | 2.2 | 38.9 | 10.4 | 35.6 [25.4–37.3] | 40.4 [39.2–41.7] | +0% (seeds: +0%, +0 to +0) | +1% (seeds: +1%, +1 to +1) | 0% / 1% |  | 1.00 / 1.00 / 1.00 | 0 | 0.970 |
| subq-trecrag_wmix | 0.9 (1.18) | round-srpt (age 10 ms) | 336 | 3.3 | 384.8 | 152.4 | 345.2 [163.1–372.9] | 387.9 [191.1–388.9] | +873% (seeds: +873%, +873 to +873) | +872% (seeds: +872%, +872 to +872) | 0% / 1% | n/a (1 seed) / n/a (1 seed) | 1.00 / 1.00 / 1.00 | 0 | 0.970 |
| subq-trecrag_wmix | 0.9 (1.19) | edf | 336 | 3.3 | 555.3 | 369.1 | 536.0 [358.3–547.0] | 558.6 [395.8–562.3] | +1411% (seeds: +1411%, +1411 to +1411) | +1300% (seeds: +1300%, +1300 to +1300) | 0% / 1% | n/a (1 seed) / n/a (1 seed) | 1.00 / 1.00 / 1.00 | 0 | 0.970 |

### Mixed widths, by width (round p50 / p95 / p99)

| cell | ρ | policy | w = 4 | w = 8 |
|---|---|---|---|---|
| subq-trecrag_wmix | 0.9 | fifo | 9.9 / 35.0 / 38.5 | 11.9 / 36.0 / 42.0 |
| subq-trecrag_wmix | 0.9 | round-srpt (age 10 ms) | 112.3 / 321.1 / 339.1 | 189.8 / 372.9 / 388.9 |
| subq-trecrag_wmix | 0.9 | edf | 371.4 / 534.9 / 555.5 | 368.5 / 536.0 / 559.2 |

## Admission control: fifo vs fifo + shed-round

Goodput = rounds completed within D per second; for the FIFO rows it is computed at the deadline of the shedding row it is compared with. recall@50: admitted rounds / shed rounds counted as zero.

| cell | ρ | policy | D (ms) | **shed rate [CI]** | admitted rounds | round p50 | round p95 [CI] | round p99 [CI] | query p99 | Δ p95 vs fifo: pooled (per seed) | Δ p99 vs fifo | A/A floor p95 / p99 | verdict p95 / p99 | goodput (rounds/s) | fifo goodput at D | share of offered rounds within D: policy / fifo | measured ÷ simulated p50 / p95 / p99 | recall@50 admitted / zero-for-shed |
|---|---|---|---:|---|---:|---:|---|---|---:|---|---|---|---|---:|---:|---|---|---|
| subq-trecrag_w8 | 0.9 | fifo | – | 0 | 337 | 12.5 | 34.3 [24.7–36.3] | 44.7 [31.6–54.7] | 42.7 | | | 3% / 0% | | | | | 1.00 / 1.00 / 1.00 | 0.969 |
| subq-trecrag_w8 | 0.9 | fifo + shed-round, D = 2× | 11.0 | **16.0% [14.7–17.0]** | 283 | 7.4 | 12.4 [12.0–12.5] | 13.1 [13.0–13.1] | 12.0 | -64% (seeds: -64%, -64 to -64) | -71% (seeds: -71%, -71 to -71) | 3% / 0% | n/a (1 seed) / n/a (1 seed) | 88.7 | 51.2 | 67.4% / 38.9% | 1.00 / 1.00 / 1.00 | 0.969 / 0.814 |
| subq-trecrag_w8 | 0.9 | fifo + shed-round, D = 4× | 22.0 | **4.7% [2.4–6.7]** | 321 | 11.3 | 21.2 [18.5–22.0] | 23.2 [22.2–24.3] | 21.8 | -38% (seeds: -38%, -38 to -38) | -48% (seeds: -48%, -48 to -48) | 3% / 0% | n/a (1 seed) / n/a (1 seed) | 120.8 | 113.7 | 91.7% / 86.4% | 1.00 / 1.00 / 1.00 | 0.969 / 0.923 |
| subq-trecrag_wmix | 0.9 | fifo | – | 0 | 336 | 10.7 | 35.5 [25.3–37.7] | 39.9 [37.8–42.0] | 38.9 | | | 0% / 1% | | | | | 1.00 / 1.00 / 1.00 | 0.970 |
