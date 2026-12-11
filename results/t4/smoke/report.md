# T4 SMOKE RUN: NOT A RESULT

Machine state: `{"platform": "darwin", "checked": true, "on_ac": false, "low_power_mode": false, "caffeinated": false, "dirty": ["on battery (plug in: battery timings were ~2x off in E3)"]}`. One seed, a few hundred rounds per point, taken to exercise the code path end to end (grouped dequeue, the batched engine, the grouped simulation, this report). Do not quote any number below.

# T4: burst-batched scan under load (smoke)

- baseline engine `coded(nlist=2200,dim=256,budget=Fixed(220),kprime=2000,rerank=6bit-residual)`, c = 3, burst, FIFO; saturation of the baseline 1934 QPS (median of 1 passes, mean service 1.55 ms). ρ is a fraction of that for **every** arm: all arms of a row block were offered the same sub-query rate with the same arrival schedule.
- up to 1 seed(s) per point, pooled; 95% CIs are block bootstraps over 1-second blocks; git ['6d03192-dirty'].
- `coded` = one sub-query per dequeue. `batched-gG` = a free worker takes up to G queued sub-queries of one round and scans their lists once. `coded-gG` = the same grouping without a shared scan (what serialising costs by itself). Members of a group complete together (no streaming of results).
- **group** = mean group size realised; **shared** = shared-scan fraction realised, 1 − list loads ÷ list scans; **svc/q** = worker time per sub-query (a group's service time ÷ its size), the quantity batching is meant to lower; **util** = share of worker time busy.
- Δ = arm ÷ coded − 1, pooled, then per seed (median, range). Verdict: beyond the largest per-seed A/A delta of the cell (or of the nearest A/A cell) and ≥ 4 of 5 seeds agreeing in sign.

## subq-bcp_real_w4

| ρ | arm | group | shared | svc/q (ms) | util | round p50 | round p95 [CI] | round p99 [CI] | Δ p95 vs coded | Δ p99 vs coded | verdict p95 / p99 | p95 measured ÷ simulated | recall@50 |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|
| 0.5 | coded | 1.00 | 0.000 | 1.58 | 0.52 | 3.3 | 7.4 [6.1–8.6] | 12.0 [7.4–12.2] | – | – | – | 1.03 | 0.930 |
| 0.5 | batched-g2 | 2.00 | 0.242 | 1.45 | 0.48 | 3.4 | 8.2 [5.8–10.0] | 14.7 [6.4–14.9] | +10% (seeds: +10%, +10 to +10) | +22% (seeds: +22%, +22 to +22) | n/a (1 seed) / n/a (1 seed) | 1.08 | 0.930 |
| 0.5 | batched-g4 | 4.00 | 0.463 | 1.28 | 0.42 | 5.1 | 7.3 [6.9–7.4] | 9.0 [8.3–9.4] | -2% (seeds: -2%, -2 to -2) | -25% (seeds: -25%, -25 to -25) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.930 |
| 0.9 | coded | 1.00 | 0.000 | 1.83 | 1.18 | 71.8 | 135.2 [135.2–135.2] | 137.9 [137.9–137.9] | – | – | – | 1.00 | 0.929 |
| 0.9 | batched-g2 | 2.00 | 0.239 | 1.75 | 1.13 | 64.8 | 108.0 [108.0–108.0] | 110.5 [110.5–110.5] | -20% (seeds: -20%, -20 to -20) | -20% (seeds: -20%, -20 to -20) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.929 |
| 0.9 | batched-g4 | 4.00 | 0.459 | 1.60 | 1.03 | 35.5 | 56.1 [56.1–56.1] | 59.4 [59.4–59.4] | -59% (seeds: -59%, -59 to -59) | -57% (seeds: -57%, -57 to -57) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.929 |

## subq-trecrag_real_w8

| ρ | arm | group | shared | svc/q (ms) | util | round p50 | round p95 [CI] | round p99 [CI] | Δ p95 vs coded | Δ p99 vs coded | verdict p95 / p99 | p95 measured ÷ simulated | recall@50 |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|
| 0.5 | coded | 1.00 | 0.000 | 1.56 | 0.48 | 5.1 | 14.6 [10.7–18.7] | 19.4 [15.1–21.4] | – | – | – | 1.04 | 0.969 |
| 0.5 | coded (A/A copy) | 1.00 | 0.000 | 1.54 | 0.47 | 5.2 | 14.1 [10.4–17.4] | 18.4 [14.5–19.9] | -4% (seeds: -4%, -4 to -4) | -5% (seeds: -5%, -5 to -5) | – | 1.00 | 0.969 |
| 0.5 | coded-g4 | 4.00 | 0.000 | 1.51 | 0.46 | 7.1 | 16.4 [12.5–19.9] | 21.1 [17.6–23.1] | +12% (seeds: +12%, +12 to +12) | +8% (seeds: +8%, +8 to +8) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.5 | batched-g2 | 2.00 | 0.243 | 1.44 | 0.44 | 5.9 | 12.8 [10.8–15.2] | 16.6 [13.2–19.3] | -12% (seeds: -12%, -12 to -12) | -15% (seeds: -15%, -15 to -15) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.5 | batched-g4 | 4.00 | 0.456 | 1.33 | 0.40 | 5.8 | 12.1 [11.1–13.6] | 18.0 [12.6–18.2] | -17% (seeds: -17%, -17 to -17) | -7% (seeds: -7%, -7 to -7) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.5 | batched-g8 | 8.00 | 0.631 | 1.21 | 0.37 | 9.6 | 15.0 [11.6–17.0] | 19.2 [15.6–20.6] | +2% (seeds: +2%, +2 to +2) | -2% (seeds: -2%, -2 to -2) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | coded | 1.00 | 0.000 | 1.69 | 0.98 | 17.6 | 82.0 [38.1–94.6] | 97.4 [52.3–100.0] | – | – | – | 1.00 | 0.969 |
| 0.9 | coded (A/A copy) | 1.00 | 0.000 | 1.76 | 1.02 | 26.1 | 88.4 [44.7–103.0] | 105.2 [57.9–108.0] | +8% (seeds: +8%, +8 to +8) | +8% (seeds: +8%, +8 to +8) | – | 1.00 | 0.969 |
| 0.9 | coded-g4 | 4.00 | 0.000 | 1.78 | 1.03 | 32.4 | 98.6 [50.5–115.0] | 115.7 [61.6–119.2] | +20% (seeds: +20%, +20 to +20) | +19% (seeds: +19%, +19 to +19) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | batched-g2 | 2.00 | 0.242 | 1.68 | 0.98 | 21.0 | 75.6 [43.3–87.7] | 90.3 [56.1–93.0] | -8% (seeds: -8%, -8 to -8) | -7% (seeds: -7%, -7 to -7) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | batched-g4 | 4.00 | 0.456 | 1.53 | 0.89 | 12.6 | 56.2 [24.4–64.0] | 66.6 [41.4–69.1] | -32% (seeds: -32%, -32 to -32) | -32% (seeds: -32%, -32 to -32) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | batched-g8 | 8.00 | 0.632 | 1.43 | 0.83 | 13.4 | 46.9 [21.9–52.8] | 55.4 [36.8–58.3] | -43% (seeds: -43%, -43 to -43) | -43% (seeds: -43%, -43 to -43) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |

## subq-trecrag_shuffled_w8

| ρ | arm | group | shared | svc/q (ms) | util | round p50 | round p95 [CI] | round p99 [CI] | Δ p95 vs coded | Δ p99 vs coded | verdict p95 / p99 | p95 measured ÷ simulated | recall@50 |
|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|
| 0.5 | coded | 1.00 | 0.000 | 1.57 | 0.48 | 5.3 | 13.1 [10.5–18.6] | 19.0 [13.7–20.5] | – | – | – | 1.00 | 0.969 |
| 0.5 | batched-g2 | 2.00 | 0.122 | 1.51 | 0.46 | 6.1 | 13.6 [10.9–16.8] | 18.0 [14.2–19.3] | +3% (seeds: +3%, +3 to +3) | -5% (seeds: -5%, -5 to -5) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.5 | batched-g4 | 4.00 | 0.274 | 1.43 | 0.44 | 6.4 | 13.5 [12.1–16.6] | 19.4 [15.5–21.1] | +3% (seeds: +3%, +3 to +3) | +2% (seeds: +2%, +2 to +2) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.5 | batched-g8 | 8.00 | 0.453 | 1.32 | 0.40 | 10.5 | 16.7 [14.7–19.5] | 21.6 [18.2–22.5] | +27% (seeds: +27%, +27 to +27) | +14% (seeds: +14%, +14 to +14) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | coded | 1.00 | 0.000 | 1.84 | 1.07 | 44.0 | 128.8 [57.6–144.7] | 147.0 [68.9–150.0] | – | – | – | 1.00 | 0.969 |
| 0.9 | batched-g2 | 2.00 | 0.122 | 1.81 | 1.05 | 37.6 | 108.3 [54.0–124.2] | 127.1 [66.6–129.7] | -16% (seeds: -16%, -16 to -16) | -14% (seeds: -14%, -14 to -14) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | batched-g4 | 4.00 | 0.274 | 1.73 | 1.00 | 24.5 | 84.2 [44.1–97.9] | 101.6 [56.4–104.0] | -35% (seeds: -35%, -35 to -35) | -31% (seeds: -31%, -31 to -31) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |
| 0.9 | batched-g8 | 8.00 | 0.453 | 1.65 | 0.96 | 21.8 | 72.6 [41.8–82.7] | 86.4 [54.4–90.9] | -44% (seeds: -44%, -44 to -44) | -41% (seeds: -41%, -41 to -41) | n/a (1 seed) / n/a (1 seed) | 1.00 | 0.969 |

## A/A noise floor (coded vs coded, same seed and schedule)

| cell | ρ | round p95: per-seed deltas | round p99: per-seed deltas |
|---|---:|---|---|
| subq-trecrag_real_w8 | 0.5 | -4% | -5% |
| subq-trecrag_real_w8 | 0.9 | +8% | +8% |

