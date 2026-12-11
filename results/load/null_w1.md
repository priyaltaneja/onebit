### null_w1 (PROVISIONAL)

- engine `null(service_us=100)`, mode **burst**, c = 3, w = 1, ρ = 0.5 (offered 10330 QPS, saturation 20659 QPS, measured 10330 QPS)
- 92979 sub-queries, 92979 rounds, 92979 tasks after warm-up; git `c09a0e5-dirty`; machine load average 49.4
- service: mean 0.141, p50 0.100, p99 0.543, p99.9 9.712 ms; wait: p50 0.036, p99 136.530 ms; generator lag: p50 0.000, p99 26.915, max 45.905 ms

| metric | value (ms) | 95% CI (bootstrap over rounds/tasks, B = 1000) |
|---|---:|---|
| query response p50 | 0.138 | 0.137 – 0.139 |
| query response p99 | 136.703 | 136.096 – 137.575 |
| query response p99.9 | 153.383 | 153.149 – 153.525 |
| round latency p50 | 0.138 | 0.137 – 0.139 |
| round latency p95 | 92.443 | 91.112 – 93.248 |
| round latency p99 | 136.703 | 136.096 – 137.575 |
| task latency p50 | 0.138 | 0.137 – 0.139 |
| task latency p95 | 92.443 | 90.957 – 93.295 |

| SLO: rounds within | attainment | 95% CI |
|---|---:|---|
| 2 ms | 74.63% | 74.35 – 74.90% |
| 5 ms | 77.53% | 77.26 – 77.80% |
| 10 ms | 80.04% | 79.79 – 80.31% |
| 25 ms | 83.06% | 82.81 – 83.30% |

| round latency | measured (ms) | simulated ideal 3-server FIFO (ms) | measured ÷ simulated | 95% CI |
|---|---:|---:|---:|---|
| p50 | 0.138 | 0.100 | 1.38 | 1.37 – 1.39 |
| p95 | 92.443 | 57.769 | 1.60 | 1.58 – 1.67 |
| p99 | 136.703 | 92.262 | 1.48 | 1.47 – 1.48 |

- burst floor, w = 1: ⌈w/c⌉ = 1 service times = 0.100 ms (median service); measured round p50 = 0.138 ms. The closed-form q^(1/w) rule does not apply in burst mode.

