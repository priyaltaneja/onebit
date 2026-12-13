# T2 latency A/B: boundary replication at equal offered QPS (Linux bare metal, pinned)

- **base**: `data/index/msmarco_n2200_s1.2_b6`, nprobe 220. **t2**: `data/index/msmarco_n2200_s1.2_b6_r0.10_soar`, nprobe 200. Coded engine, k′ 2000, c = 3, burst, FIFO.
- Saturation (closed loop, median of 3 alternating passes): base 904 QPS (mean service 3.318 ms), t2 881 QPS (3.405 ms; -2.6%). **ρ is a fraction of the base arm's saturation for both arms**: the same absolute sub-query rate and, per seed, the same arrival schedule.
- up to 5 seed(s) per point, pooled; 95% CIs are block bootstraps over 1-second blocks; git ['7344932-dirty']; machine: {"arch": "x86_64", "cpu": "AMD EPYC 7443P 24-Core Processor", "logical_cpus": 1, "os": "linux", "performance_cores": null}; `--pin` base ['6'], every thread pinned: True.
- Δ = t2 ÷ base − 1, pooled, then per seed (median, range). Verdict: beyond the largest per-seed A/A delta of the cell (or of the nearest A/A cell at that load) and ≥ 4 of 5 seeds agreeing in sign. Prediction before the run: within A/A everywhere (replication does not reduce work at the 0.95 line).
- The w = 1 cell is single sub-queries (a round of one): its round percentiles are query percentiles.

## Recall of the two arms (offline, `t2_runs.py quality`)

Tie-tolerant recall@50 against the exact 256-d truth; the load runs return the same ids (same index, nprobe and k′). `dev` is the query set on which the two nprobes were matched (docs/results/t2.md); `subq` is what the load runs serve.

| arm | index | nprobe | dev recall@50 | subq recall@50 | subq Robustness-0.9@50 |
|---|---|---:|---:|---:|---:|
| base | `data/index/msmarco_n2200_s1.2_b6` | 220 | 0.9522 | 0.8798 | 0.594 |
| t2 | `data/index/msmarco_n2200_s1.2_b6_r0.10_soar` | 200 | 0.9521 | 0.8827 | 0.604 |

## single_w1

| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| 0.5 | base | 0.51 | 3.346 | 866,772 | 3.42 | 5.32 [5.27–5.37] | 6.65 [6.53–6.78] | 6.65 | 8.65 [8.37–9.22] | 0.8795 |
| 0.5 | t2 | 0.52 | 3.433 | 874,665 | 3.52 | 5.55 [5.50–5.61] | 6.98 [6.85–7.12] | 6.98 | 9.01 [8.76–9.71] | 0.8825 |
| 0.7 | base | 0.71 | 3.327 | 866,761 | 3.57 | 7.60 [7.41–7.76] | 10.06 [9.77–10.38] | 10.06 | 13.08 [12.31–13.86] | 0.8794 |
| 0.7 | t2 | 0.72 | 3.416 | 874,654 | 3.71 | 8.22 [8.00–8.40] | 10.92 [10.56–11.27] | 10.92 | 14.02 [13.41–15.10] | 0.8824 |
| 0.9 | base | 0.90 | 3.314 | 866,781 | 6.35 | 19.03 [17.28–21.28] | 28.06 [24.74–30.34] | 28.06 | 36.27 [32.61–38.48] | 0.8794 |
| 0.9 | t2 | 0.93 | 3.402 | 874,678 | 7.83 | 25.52 [23.05–28.35] | 34.96 [31.69–37.59] | 34.96 | 43.92 [39.30–46.17] | 0.8824 |

| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |
|---:|---|---|---|---|---|---|---|
| 0.5 | +2.8% (seeds: +2.8%, +2.7 to +2.8) | +4.5% (seeds: +4.5%, +4.1 to +4.6) | +4.9% (seeds: +5.0%, +4.4 to +5.4) | +4.9% (seeds: +5.0%, +4.4 to +5.4) | +4.2% (seeds: +4.3%, +3.7 to +5.4) | **higher** / **higher** / **higher** / **higher** / **higher** | 0.6%, 1.2%; subq-bcp_w8 |
| 0.7 | +4.0% (seeds: +4.0%, +3.9 to +4.5) | +8.1% (seeds: +7.7%, +7.6 to +9.0) | +8.5% (seeds: +8.6%, +7.3 to +9.2) | +8.5% (seeds: +8.6%, +7.3 to +9.2) | +7.2% (seeds: +7.6%, +6.5 to +8.5) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.0%, 1.0%; subq-bcp_w8 |
| 0.9 | +23.3% (seeds: +21.0%, +19.9 to +29.7) | +34.1% (seeds: +28.3%, +23.2 to +35.1) | +24.6% (seeds: +22.9%, +16.9 to +31.4) | +24.6% (seeds: +22.9%, +16.9 to +31.4) | +21.1% (seeds: +21.5%, +13.8 to +24.2) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.2%, 0.9%; subq-bcp_w8 |

## subq-bcp_w4

| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| 0.5 | base | 0.49 | 3.269 | 848,569 | 6.73 | 14.40 [13.85–14.92] | 18.99 [17.95–20.39] | 17.79 | 24.80 [22.86–27.06] | 0.9292 |
| 0.5 | t2 | 0.51 | 3.354 | 855,960 | 6.94 | 15.13 [14.56–15.74] | 20.02 [18.77–21.35] | 18.69 | 26.37 [23.96–28.73] | 0.9303 |
| 0.7 | base | 0.69 | 3.245 | 848,541 | 8.44 | 22.68 [20.96–25.23] | 33.72 [29.57–37.34] | 32.28 | 42.49 [39.06–44.81] | 0.9293 |
| 0.7 | t2 | 0.71 | 3.333 | 855,931 | 8.99 | 24.77 [22.50–27.86] | 37.39 [32.33–41.42] | 35.84 | 46.87 [42.59–48.23] | 0.9304 |
| 0.9 | base | 0.88 | 3.227 | 848,471 | 15.66 | 59.12 [46.67–74.08] | 87.59 [63.65–103.10] | 85.94 | 117.30 [87.98–122.01] | 0.9292 |
| 0.9 | t2 | 0.90 | 3.313 | 855,847 | 18.80 | 74.42 [56.57–98.22] | 114.41 [77.72–129.16] | 112.72 | 139.21 [109.73–148.15] | 0.9303 |

| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |
|---:|---|---|---|---|---|---|---|
| 0.5 | +3.0% (seeds: +3.0%, +2.8 to +3.3) | +5.1% (seeds: +5.5%, +4.7 to +6.7) | +5.4% (seeds: +6.3%, +3.8 to +8.9) | +5.1% (seeds: +5.0%, +4.1 to +6.8) | +6.3% (seeds: +4.8%, +3.7 to +7.8) | **higher** / **higher** / **higher** / **higher** / **higher** | 0.6%, 1.2%; subq-bcp_w8 |
| 0.7 | +6.5% (seeds: +6.8%, +6.1 to +7.7) | +9.2% (seeds: +8.6%, +5.7 to +12.1) | +10.9% (seeds: +7.9%, +5.7 to +17.4) | +11.1% (seeds: +9.4%, +7.4 to +16.2) | +10.3% (seeds: +8.5%, +5.9 to +14.5) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.0%, 1.0%; subq-bcp_w8 |
| 0.9 | +20.0% (seeds: +18.8%, +17.1 to +23.5) | +25.9% (seeds: +19.7%, +18.2 to +36.4) | +30.6% (seeds: +17.7%, +12.8 to +44.3) | +31.2% (seeds: +17.5%, +12.1 to +43.8) | +18.7% (seeds: +12.9%, +10.8 to +37.0) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.2%, 0.9%; subq-bcp_w8 |

## subq-trecrag_w4

| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| 0.5 | base | 0.50 | 3.340 | 899,804 | 6.89 | 15.00 [14.38–15.55] | 19.77 [18.65–21.21] | 18.56 | 25.77 [23.72–27.32] | 0.9704 |
| 0.5 | t2 | 0.52 | 3.421 | 903,489 | 7.10 | 15.78 [15.15–16.39] | 20.78 [19.70–22.42] | 19.61 | 26.98 [24.72–28.79] | 0.9710 |
| 0.7 | base | 0.70 | 3.325 | 899,806 | 8.93 | 24.47 [22.39–27.49] | 37.10 [31.93–41.01] | 35.41 | 46.64 [42.13–47.75] | 0.9704 |
| 0.7 | t2 | 0.72 | 3.401 | 903,483 | 9.42 | 26.48 [23.96–29.82] | 39.72 [34.29–44.98] | 38.31 | 49.59 [44.91–50.93] | 0.9709 |
| 0.9 | base | 0.90 | 3.306 | 899,782 | 18.73 | 74.12 [56.28–99.30] | 116.30 [75.99–129.90] | 114.22 | 140.77 [112.74–148.66] | 0.9704 |
| 0.9 | t2 | 0.92 | 3.385 | 903,480 | 23.17 | 94.01 [67.81–122.71] | 138.94 [96.68–157.37] | 138.14 | 169.71 [127.14–179.81] | 0.9710 |

| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |
|---:|---|---|---|---|---|---|---|
| 0.5 | +3.1% (seeds: +2.9%, +2.7 to +3.6) | +5.2% (seeds: +5.4%, +4.5 to +6.2) | +5.1% (seeds: +4.4%, +3.6 to +8.8) | +5.7% (seeds: +4.7%, +4.0 to +5.1) | +4.7% (seeds: +6.6%, +3.3 to +7.7) | **higher** / **higher** / **higher** / **higher** / **higher** | 0.6%, 1.2%; subq-bcp_w8 |
| 0.7 | +5.5% (seeds: +5.8%, +4.6 to +6.7) | +8.2% (seeds: +8.0%, +7.3 to +9.8) | +7.1% (seeds: +6.9%, +5.2 to +9.7) | +8.2% (seeds: +8.4%, +4.8 to +10.9) | +6.3% (seeds: +9.1%, +2.4 to +12.7) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.0%, 1.0%; subq-bcp_w8 |
| 0.9 | +23.8% (seeds: +24.9%, +17.5 to +25.8) | +26.8% (seeds: +25.5%, +17.1 to +28.4) | +19.5% (seeds: +22.8%, +10.9 to +28.8) | +20.9% (seeds: +23.5%, +10.5 to +29.6) | +20.6% (seeds: +27.8%, +9.9 to +30.4) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.2%, 0.9%; subq-bcp_w8 |

## subq-bcp_w8

| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| 0.5 | base | 0.49 | 3.226 | 848,025 | 10.40 | 26.52 [25.38–27.51] | 35.69 [33.66–38.20] | 32.40 | 44.82 [41.44–46.76] | 0.9275 |
| 0.5 | base (A/A copy) | 0.49 | 3.226 | 848,025 | 10.40 | 26.45 [25.45–27.50] | 35.62 [33.76–38.13] | 32.36 | 44.69 [41.40–46.85] | 0.9275 |
| 0.5 | t2 | 0.50 | 3.314 | 855,500 | 10.78 | 27.93 [26.67–29.18] | 37.55 [35.52–40.14] | 34.33 | 47.53 [43.98–50.71] | 0.9286 |
| 0.7 | base | 0.68 | 3.214 | 848,065 | 15.72 | 42.86 [39.63–46.97] | 63.59 [55.88–70.73] | 59.96 | 79.94 [71.89–83.68] | 0.9274 |
| 0.7 | base (A/A copy) | 0.68 | 3.213 | 848,065 | 15.72 | 42.89 [39.67–47.09] | 63.27 [55.80–70.77] | 59.66 | 79.97 [71.55–83.48] | 0.9274 |
| 0.7 | t2 | 0.70 | 3.300 | 855,544 | 16.83 | 46.65 [42.82–51.50] | 70.26 [61.63–78.18] | 66.06 | 86.88 [78.76–91.43] | 0.9285 |
| 0.9 | base | 0.87 | 3.204 | 848,076 | 28.69 | 111.72 [88.75–135.08] | 168.94 [125.12–195.31] | 164.56 | 223.27 [175.49–233.70] | 0.9275 |
| 0.9 | base (A/A copy) | 0.87 | 3.205 | 848,076 | 28.73 | 111.92 [89.19–135.63] | 168.59 [125.30–196.13] | 164.81 | 224.31 [174.69–234.19] | 0.9275 |
| 0.9 | t2 | 0.89 | 3.290 | 855,542 | 34.77 | 139.56 [108.76–178.81] | 217.26 [149.53–243.00] | 212.95 | 265.27 [213.58–279.68] | 0.9286 |

| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |
|---:|---|---|---|---|---|---|---|
| 0.5 | +3.7% (seeds: +3.6%, +3.2 to +4.2) | +5.3% (seeds: +6.4%, +4.8 to +7.0) | +5.2% (seeds: +5.1%, +3.9 to +5.5) | +5.9% (seeds: +4.8%, +4.0 to +6.9) | +6.0% (seeds: +4.8%, +4.6 to +8.8) | **higher** / **higher** / **higher** / **higher** / **higher** | 0.6%, 1.2%; subq-bcp_w8 |
| 0.7 | +7.1% (seeds: +7.2%, +6.0 to +7.3) | +8.8% (seeds: +8.0%, +6.1 to +12.7) | +10.5% (seeds: +8.5%, +7.1 to +14.4) | +10.2% (seeds: +8.5%, +7.2 to +12.9) | +8.7% (seeds: +9.0%, +5.9 to +10.7) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.0%, 1.0%; subq-bcp_w8 |
| 0.9 | +21.2% (seeds: +23.6%, +16.1 to +26.5) | +24.9% (seeds: +25.1%, +14.8 to +33.6) | +28.6% (seeds: +17.9%, +14.6 to +35.1) | +29.4% (seeds: +19.1%, +15.2 to +36.1) | +18.8% (seeds: +15.2%, +13.2 to +32.3) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.2%, 0.9%; subq-bcp_w8 |

## subq-trecrag_w8

| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |
|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|
| 0.5 | base | 0.50 | 3.289 | 898,555 | 10.59 | 27.54 [26.44–28.66] | 36.99 [34.78–39.70] | 33.76 | 47.23 [43.08–50.35] | 0.9691 |
| 0.5 | base (A/A copy) | 0.49 | 3.288 | 898,555 | 10.59 | 27.50 [26.46–28.57] | 37.27 [34.62–39.48] | 33.79 | 46.83 [42.81–49.68] | 0.9691 |
| 0.5 | t2 | 0.51 | 3.367 | 902,273 | 11.02 | 28.96 [27.79–30.23] | 38.68 [36.36–41.58] | 35.53 | 49.90 [45.41–53.56] | 0.9696 |
| 0.7 | base | 0.69 | 3.277 | 898,562 | 16.57 | 45.66 [41.71–50.06] | 68.58 [59.02–76.43] | 64.59 | 84.75 [78.10–88.63] | 0.9691 |
| 0.7 | base (A/A copy) | 0.69 | 3.277 | 898,562 | 16.57 | 45.57 [41.78–50.22] | 68.52 [59.13–76.77] | 64.69 | 85.01 [78.08–88.79] | 0.9691 |
| 0.7 | t2 | 0.71 | 3.354 | 902,284 | 17.46 | 49.16 [44.58–54.58] | 73.99 [63.60–83.21] | 70.38 | 91.34 [83.63–95.17] | 0.9696 |
| 0.9 | base | 0.89 | 3.266 | 898,572 | 33.03 | 129.27 [101.50–164.34] | 199.79 [139.99–227.49] | 195.97 | 253.21 [203.18–260.88] | 0.9691 |
| 0.9 | base (A/A copy) | 0.89 | 3.265 | 898,572 | 32.86 | 129.81 [101.41–165.96] | 201.95 [139.82–229.19] | 198.31 | 255.08 [206.41–262.52] | 0.9691 |
| 0.9 | t2 | 0.91 | 3.344 | 902,302 | 39.56 | 157.83 [124.61–211.14] | 247.14 [176.08–278.28] | 243.39 | 298.87 [232.54–321.63] | 0.9696 |

| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |
|---:|---|---|---|---|---|---|---|
| 0.5 | +4.0% (seeds: +4.1%, +3.5 to +4.5) | +5.2% (seeds: +5.5%, +5.0 to +6.9) | +4.6% (seeds: +4.8%, +3.7 to +6.4) | +5.3% (seeds: +4.9%, +4.1 to +6.2) | +5.7% (seeds: +4.1%, +3.4 to +5.7) | **higher** / **higher** / **higher** / **higher** / **higher** | 0.6%, 0.7%; subq-trecrag_w8 |
| 0.7 | +5.4% (seeds: +5.2%, +4.5 to +7.0) | +7.7% (seeds: +6.6%, +6.5 to +11.0) | +7.9% (seeds: +7.3%, +6.2 to +10.8) | +9.0% (seeds: +8.2%, +5.9 to +11.5) | +7.8% (seeds: +8.1%, +4.3 to +9.8) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.2%, 1.9%; subq-trecrag_w8 |
| 0.9 | +19.8% (seeds: +20.4%, +16.9 to +23.6) | +22.1% (seeds: +23.0%, +13.4 to +26.9) | +23.7% (seeds: +15.9%, +11.3 to +31.6) | +24.2% (seeds: +15.7%, +11.0 to +31.8) | +18.0% (seeds: +23.6%, +10.4 to +25.3) | **higher** / **higher** / **higher** / **higher** / **higher** | 1.7%, 1.4%; subq-trecrag_w8 |

## A/A noise floor (base vs base, same seed and schedule)

| cell | ρ | round p95: per-seed deltas | round p99: per-seed deltas | query p99.9: per-seed deltas |
|---|---:|---|---|---|
| subq-bcp_w8 | 0.5 | -0.4%, +0.6%, +0.5%, -0.3%, -0.5% | -0.1%, +0.3%, -0.1%, -0.3%, -1.2% | +0.2%, +0.3%, -0.7%, -0.5%, +0.6% |
| subq-bcp_w8 | 0.7 | -1.0%, +0.1%, -0.1%, +0.3%, -0.5% | -0.6%, -0.9%, -0.4%, -0.0%, -1.0% | -0.4%, +0.5%, +0.1%, +0.1%, -0.7% |
| subq-bcp_w8 | 0.9 | +0.8%, -1.2%, +0.1%, +0.4%, +0.9% | +0.8%, +0.2%, +0.1%, +0.0%, +0.9% | +1.4%, +0.1%, +1.4%, -0.0%, +1.8% |
| subq-trecrag_w8 | 0.5 | +0.4%, -0.1%, +0.6%, +0.6%, +0.4% | +0.2%, -0.1%, -0.3%, +0.7%, -0.3% | -1.9%, -0.7%, -0.9%, +0.7%, -1.3% |
| subq-trecrag_w8 | 0.7 | -0.3%, -0.7%, -0.6%, -1.2%, +0.2% | +1.0%, -1.9%, -0.6%, +0.5%, +1.2% | -0.9%, -0.5%, -0.2%, +0.4%, +0.4% |
| subq-trecrag_w8 | 0.9 | -1.7%, +0.6%, +1.3%, -0.1%, -0.8% | -0.5%, +0.9%, +0.9%, +1.1%, -1.4% | +1.0%, +0.8%, +0.0%, +0.9%, -1.8% |

## Summary

- round_p95: 15 of 15 (cell, ρ) rows beyond the A/A floor: single_w1 ρ 0.5: higher; single_w1 ρ 0.7: higher; single_w1 ρ 0.9: higher; subq-bcp_w4 ρ 0.5: higher; subq-bcp_w4 ρ 0.7: higher; subq-bcp_w4 ρ 0.9: higher; subq-trecrag_w4 ρ 0.5: higher; subq-trecrag_w4 ρ 0.7: higher; subq-trecrag_w4 ρ 0.9: higher; subq-bcp_w8 ρ 0.5: higher; subq-bcp_w8 ρ 0.7: higher; subq-bcp_w8 ρ 0.9: higher; subq-trecrag_w8 ρ 0.5: higher; subq-trecrag_w8 ρ 0.7: higher; subq-trecrag_w8 ρ 0.9: higher.
- round_p99: 15 of 15 (cell, ρ) rows beyond the A/A floor: single_w1 ρ 0.5: higher; single_w1 ρ 0.7: higher; single_w1 ρ 0.9: higher; subq-bcp_w4 ρ 0.5: higher; subq-bcp_w4 ρ 0.7: higher; subq-bcp_w4 ρ 0.9: higher; subq-trecrag_w4 ρ 0.5: higher; subq-trecrag_w4 ρ 0.7: higher; subq-trecrag_w4 ρ 0.9: higher; subq-bcp_w8 ρ 0.5: higher; subq-bcp_w8 ρ 0.7: higher; subq-bcp_w8 ρ 0.9: higher; subq-trecrag_w8 ρ 0.5: higher; subq-trecrag_w8 ρ 0.7: higher; subq-trecrag_w8 ρ 0.9: higher.

