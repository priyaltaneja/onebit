### null_w8_a (PROVISIONAL)

- engine `null(service_us=100)`, mode **burst**, c = 3, w = 8, ρ = 0.5 (offered 10330 QPS, saturation 20659 QPS, measured 10376 QPS)
- 93128 sub-queries, 11641 rounds, 11641 tasks after warm-up; git `c09a0e5-dirty`; machine load average 42.7
- service: mean 0.136, p50 0.100, p99 0.383, p99.9 8.006 ms; wait: p50 0.332, p99 166.362 ms; generator lag: p50 0.000, p99 35.793, max 76.212 ms

| metric | value (ms) | 95% CI (bootstrap over rounds/tasks, B = 1000) |
|---|---:|---|
| query response p50 | 0.436 | 0.426 – 0.448 |
| query response p99 | 166.784 | 157.712 – 173.580 |
| query response p99.9 | 182.303 | 181.520 – 184.128 |
| round latency p50 | 0.579 | 0.568 – 0.590 |
| round latency p95 | 67.357 | 64.606 – 69.540 |
| round latency p99 | 167.883 | 158.795 – 174.164 |
| task latency p50 | 0.579 | 0.567 – 0.590 |
| task latency p95 | 67.357 | 64.644 – 69.557 |

| SLO: rounds within | attainment | 95% CI |
|---|---:|---|
| 2 ms | 73.10% | 72.35 – 73.89% |
| 5 ms | 77.37% | 76.60 – 78.09% |
| 10 ms | 79.64% | 78.93 – 80.34% |
| 25 ms | 84.16% | 83.53 – 84.84% |

| round latency | measured (ms) | simulated ideal 3-server FIFO (ms) | measured ÷ simulated | 95% CI |
|---|---:|---:|---:|---|
| p50 | 0.579 | 0.356 | 1.63 | 1.59 – 1.65 |
| p95 | 67.357 | 39.289 | 1.71 | 1.66 – 1.80 |
| p99 | 167.883 | 60.420 | 2.78 | 2.64 – 2.88 |

- burst floor, w = 8: ⌈w/c⌉ = 3 service times = 0.301 ms (median service); measured round p50 = 0.579 ms. The closed-form q^(1/w) rule does not apply in burst mode.

### null_w8_b (PROVISIONAL)

- engine `null(service_us=100)`, mode **burst**, c = 3, w = 8, ρ = 0.5 (offered 10330 QPS, saturation 20659 QPS, measured 10376 QPS)
- 93128 sub-queries, 11641 rounds, 11641 tasks after warm-up; git `c09a0e5-dirty`; machine load average 38.6
- service: mean 0.111, p50 0.100, p99 0.144, p99.9 0.747 ms; wait: p50 0.208, p99 72.270 ms; generator lag: p50 0.000, p99 26.799, max 43.957 ms

| metric | value (ms) | 95% CI (bootstrap over rounds/tasks, B = 1000) |
|---|---:|---|
| query response p50 | 0.308 | 0.308 – 0.309 |
| query response p99 | 72.419 | 69.709 – 76.149 |
| query response p99.9 | 95.050 | 93.472 – 95.983 |
| round latency p50 | 0.359 | 0.351 – 0.370 |
| round latency p95 | 25.588 | 21.719 – 29.885 |
| round latency p99 | 72.776 | 70.233 – 76.623 |
| task latency p50 | 0.359 | 0.350 – 0.369 |
| task latency p95 | 25.588 | 21.943 – 29.884 |

| SLO: rounds within | attainment | 95% CI |
|---|---:|---|
| 2 ms | 92.97% | 92.46 – 93.43% |
| 5 ms | 93.68% | 93.22 – 94.10% |
| 10 ms | 93.83% | 93.38 – 94.27% |
| 25 ms | 94.92% | 94.53 – 95.33% |

| round latency | measured (ms) | simulated ideal 3-server FIFO (ms) | measured ÷ simulated | 95% CI |
|---|---:|---:|---:|---|
| p50 | 0.359 | 0.301 | 1.20 | 1.17 – 1.23 |
| p95 | 25.588 | 2.160 | 11.85 | 2.75 – 18.29 |
| p99 | 72.776 | 59.866 | 1.22 | 1.18 – 1.27 |

- burst floor, w = 8: ⌈w/c⌉ = 3 service times = 0.300 ms (median service); measured round p50 = 0.359 ms. The closed-form q^(1/w) rule does not apply in burst mode.

### A/A noise floor: null_w8_a vs null_w8_b (PROVISIONAL)

Same configuration, run twice. The true difference is zero, so the spread below is the smallest effect this setup can distinguish from noise.

| metric | A (ms) | B (ms) | B − A (ms) | 95% CI of the difference | relative | CI excludes 0? |
|---|---:|---:|---:|---|---:|---|
| query response p50 | 0.436 | 0.308 | -0.128 | -0.139 – -0.118 | -29.3% | yes |
| query response p99 | 166.784 | 72.419 | -94.365 | -101.605 – -84.748 | -56.6% | yes |
| query response p99.9 | 182.303 | 95.050 | -87.254 | -89.820 – -85.768 | -47.9% | yes |
| round latency p50 | 0.579 | 0.359 | -0.220 | -0.235 – -0.203 | -37.9% | yes |
| round latency p95 | 67.357 | 25.588 | -41.769 | -46.423 – -36.600 | -62.0% | yes |
| round latency p99 | 167.883 | 72.776 | -95.107 | -101.839 – -84.686 | -56.7% | yes |
| task latency p50 | 0.579 | 0.359 | -0.220 | -0.235 – -0.203 | -37.9% | yes |
| task latency p95 | 67.357 | 25.588 | -41.769 | -46.337 – -36.740 | -62.0% | yes |

