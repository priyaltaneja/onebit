### ivf_d256_nlist100_np16_w8 (PROVISIONAL)

- engine `ivf(nlist=100,dim=256,nprobe=16)`, mode **burst**, c = 3, w = 8, ρ = 0.5 (offered 408 QPS, saturation 816 QPS, measured 396 QPS)
- 4512 sub-queries, 564 rounds, 564 tasks after warm-up; git `c09a0e5-dirty`; machine load average 33.6
- service: mean 2.481, p50 1.914, p99 12.741, p99.9 43.146 ms; wait: p50 3.522, p99 104.064 ms; generator lag: p50 0.000, p99 20.783, max 43.858 ms

| metric | value (ms) | 95% CI (bootstrap over rounds/tasks, B = 1000) |
|---|---:|---|
| query response p50 | 5.444 | 5.152 – 5.676 |
| query response p99 | 107.940 | 81.495 – 117.097 |
| query response p99.9 | 128.166 | 119.363 – 133.403 |
| round latency p50 | 7.468 | 7.010 – 7.967 |
| round latency p95 | 43.259 | 35.065 – 68.723 |
| round latency p99 | 119.807 | 99.153 – 131.048 |
| task latency p50 | 7.468 | 7.047 – 8.013 |
| task latency p95 | 43.259 | 34.565 – 68.723 |

| SLO: rounds within | attainment | 95% CI |
|---|---:|---|
| 2 ms | 0.00% | 0.00 – 0.00% |
| 5 ms | 8.33% | 6.03 – 10.64% |
| 10 ms | 64.54% | 60.64 – 68.62% |
| 25 ms | 89.54% | 87.06 – 91.84% |

| round latency | measured (ms) | simulated ideal 3-server FIFO (ms) | measured ÷ simulated | 95% CI |
|---|---:|---:|---:|---|
| p50 | 7.468 | 6.786 | 1.10 | 1.06 – 1.16 |
| p95 | 43.259 | 30.443 | 1.42 | 1.20 – 1.73 |
| p99 | 119.807 | 81.938 | 1.46 | 1.34 – 1.66 |

- burst floor, w = 8: ⌈w/c⌉ = 3 service times = 5.743 ms (median service); measured round p50 = 7.468 ms. The closed-form q^(1/w) rule does not apply in burst mode.

