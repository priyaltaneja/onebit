# T4: acceptance of the balanced split (Linux bare metal, pinned)

The test of docs/eval.md §7c. Per-seed change of round latency against `coded` of the same seed and schedule; a cell passes a percentile if the median change is ≤ 0, or is positive but below the cell's largest A/A per-seed change with fewer than 4 of 5 seeds positive. `coded-bal` must be within +4% at p50. Ids are bit-identical by the test suite at the commit of the runs (`cargo test --release`), not by this report.

**PASS**: 120 of 120 cell × ρ × percentile checks pass (0 of them within A/A, 0 incomplete); control: 40 of 40.

| cell | ρ | percentile | batched-bal: median (lowest to highest seed) | seeds > 0 | largest A/A | outcome |
|---|---:|---|---|---:|---:|---|
| subq-bcp_real_w4 | 0.3 | round_p50 | -2.7% (-2.9% to -2.6%) | 0 of 5 | +0.1% | pass |
| subq-bcp_real_w4 | 0.3 | round_p95 | -3.3% (-3.9% to -2.3%) | 0 of 5 | +0.5% | pass |
| subq-bcp_real_w4 | 0.3 | round_p99 | -3.6% (-4.9% to -2.0%) | 0 of 5 | +1.0% | pass |
| subq-bcp_real_w4 | 0.5 | round_p50 | -2.8% (-3.0% to -2.4%) | 0 of 5 | +0.3% | pass |
| subq-bcp_real_w4 | 0.5 | round_p95 | -5.3% (-5.9% to -4.1%) | 0 of 5 | +0.7% | pass |
| subq-bcp_real_w4 | 0.5 | round_p99 | -4.7% (-6.2% to -4.1%) | 0 of 5 | +0.9% | pass |
| subq-bcp_real_w4 | 0.7 | round_p50 | -5.6% (-5.9% to -5.4%) | 0 of 5 | +0.9% | pass |
| subq-bcp_real_w4 | 0.7 | round_p95 | -7.4% (-8.9% to -4.8%) | 0 of 5 | +0.3% | pass |
| subq-bcp_real_w4 | 0.7 | round_p99 | -7.2% (-10.7% to -5.8%) | 0 of 5 | +1.9% | pass |
| subq-bcp_real_w4 | 0.8 | round_p50 | -7.0% (-9.1% to -6.3%) | 0 of 5 | +1.3% | pass |
| subq-bcp_real_w4 | 0.8 | round_p95 | -8.2% (-12.0% to -7.1%) | 0 of 5 | +1.3% | pass |
| subq-bcp_real_w4 | 0.8 | round_p99 | -6.5% (-15.8% to -6.2%) | 0 of 5 | +2.2% | pass |
| subq-bcp_real_w4 | 0.9 | round_p50 | -11.0% (-15.1% to -10.3%) | 0 of 5 | +1.5% | pass |
| subq-bcp_real_w4 | 0.9 | round_p95 | -12.0% (-19.4% to -8.3%) | 0 of 5 | +2.9% | pass |
| subq-bcp_real_w4 | 0.9 | round_p99 | -11.0% (-18.6% to -4.6%) | 0 of 5 | +2.2% | pass |
| subq-bcp_real_w8 | 0.3 | round_p50 | -5.1% (-5.2% to -4.9%) | 0 of 5 | +0.1% | pass |
| subq-bcp_real_w8 | 0.3 | round_p95 | -7.2% (-7.9% to -6.5%) | 0 of 5 | +0.5% | pass |
| subq-bcp_real_w8 | 0.3 | round_p99 | -9.1% (-9.3% to -6.4%) | 0 of 5 | +1.0% | pass |
| subq-bcp_real_w8 | 0.5 | round_p50 | -6.1% (-6.6% to -5.8%) | 0 of 5 | +0.5% | pass |
| subq-bcp_real_w8 | 0.5 | round_p95 | -11.3% (-12.4% to -11.2%) | 0 of 5 | +0.5% | pass |
| subq-bcp_real_w8 | 0.5 | round_p99 | -11.7% (-15.2% to -10.4%) | 0 of 5 | +1.4% | pass |
| subq-bcp_real_w8 | 0.7 | round_p50 | -13.3% (-14.0% to -12.8%) | 0 of 5 | +0.4% | pass |
| subq-bcp_real_w8 | 0.7 | round_p95 | -15.0% (-18.5% to -13.9%) | 0 of 5 | +1.0% | pass |
| subq-bcp_real_w8 | 0.7 | round_p99 | -19.3% (-20.6% to -15.5%) | 0 of 5 | +2.7% | pass |
| subq-bcp_real_w8 | 0.8 | round_p50 | -14.8% (-16.5% to -12.7%) | 0 of 5 | +0.5% | pass |
| subq-bcp_real_w8 | 0.8 | round_p95 | -21.1% (-27.0% to -18.2%) | 0 of 5 | +1.2% | pass |
| subq-bcp_real_w8 | 0.8 | round_p99 | -22.8% (-33.7% to -15.3%) | 0 of 5 | +1.3% | pass |
| subq-bcp_real_w8 | 0.9 | round_p50 | -26.2% (-31.3% to -24.8%) | 0 of 5 | +3.0% | pass |
| subq-bcp_real_w8 | 0.9 | round_p95 | -31.2% (-52.8% to -22.1%) | 0 of 5 | +2.1% | pass |
| subq-bcp_real_w8 | 0.9 | round_p99 | -26.7% (-48.9% to -16.3%) | 0 of 5 | +1.1% | pass |
| subq-bcp_shuffled_w4 | 0.3 | round_p50 | -0.3% (-0.6% to -0.2%) | 0 of 5 | +0.1% | pass |
| subq-bcp_shuffled_w4 | 0.3 | round_p95 | -2.3% (-2.4% to -1.2%) | 0 of 5 | +1.1% | pass |
| subq-bcp_shuffled_w4 | 0.3 | round_p99 | -1.6% (-3.1% to -0.6%) | 0 of 5 | +0.7% | pass |
| subq-bcp_shuffled_w4 | 0.5 | round_p50 | -0.2% (-0.4% to +0.2%) | 1 of 5 | +0.2% | pass |
| subq-bcp_shuffled_w4 | 0.5 | round_p95 | -2.5% (-3.6% to -2.0%) | 0 of 5 | +0.9% | pass |
| subq-bcp_shuffled_w4 | 0.5 | round_p99 | -2.6% (-3.3% to -0.7%) | 0 of 5 | +1.5% | pass |
| subq-bcp_shuffled_w4 | 0.7 | round_p50 | -2.9% (-3.4% to -2.6%) | 0 of 5 | +0.7% | pass |
| subq-bcp_shuffled_w4 | 0.7 | round_p95 | -3.7% (-7.0% to -2.7%) | 0 of 5 | +0.7% | pass |
| subq-bcp_shuffled_w4 | 0.7 | round_p99 | -3.8% (-4.2% to -2.5%) | 0 of 5 | +2.0% | pass |
| subq-bcp_shuffled_w4 | 0.8 | round_p50 | -3.6% (-4.3% to -2.6%) | 0 of 5 | +0.8% | pass |
| subq-bcp_shuffled_w4 | 0.8 | round_p95 | -3.7% (-4.5% to -3.3%) | 0 of 5 | +1.7% | pass |
| subq-bcp_shuffled_w4 | 0.8 | round_p99 | -2.6% (-5.4% to -0.8%) | 0 of 5 | +2.5% | pass |
| subq-bcp_shuffled_w4 | 0.9 | round_p50 | -6.2% (-7.7% to -5.3%) | 0 of 5 | +0.5% | pass |
| subq-bcp_shuffled_w4 | 0.9 | round_p95 | -5.3% (-11.9% to -2.8%) | 0 of 5 | +3.1% | pass |
| subq-bcp_shuffled_w4 | 0.9 | round_p99 | -5.6% (-12.0% to -5.0%) | 0 of 5 | +3.7% | pass |
| subq-bcp_shuffled_w8 | 0.3 | round_p50 | -1.7% (-1.8% to -1.6%) | 0 of 5 | +0.2% | pass |
| subq-bcp_shuffled_w8 | 0.3 | round_p95 | -3.7% (-3.8% to -2.7%) | 0 of 5 | +0.3% | pass |
| subq-bcp_shuffled_w8 | 0.3 | round_p99 | -4.0% (-5.2% to -2.7%) | 0 of 5 | +1.0% | pass |
| subq-bcp_shuffled_w8 | 0.5 | round_p50 | -2.3% (-2.7% to -1.9%) | 0 of 5 | +0.7% | pass |
| subq-bcp_shuffled_w8 | 0.5 | round_p95 | -5.6% (-5.7% to -4.7%) | 0 of 5 | +1.4% | pass |
| subq-bcp_shuffled_w8 | 0.5 | round_p99 | -4.5% (-5.4% to -3.7%) | 0 of 5 | +0.6% | pass |
| subq-bcp_shuffled_w8 | 0.7 | round_p50 | -6.2% (-6.6% to -5.6%) | 0 of 5 | +0.6% | pass |
| subq-bcp_shuffled_w8 | 0.7 | round_p95 | -6.1% (-8.2% to -6.0%) | 0 of 5 | +1.2% | pass |
| subq-bcp_shuffled_w8 | 0.7 | round_p99 | -8.0% (-9.1% to -6.6%) | 0 of 5 | +0.3% | pass |
| subq-bcp_shuffled_w8 | 0.8 | round_p50 | -7.3% (-9.1% to -6.3%) | 0 of 5 | +0.8% | pass |
| subq-bcp_shuffled_w8 | 0.8 | round_p95 | -9.1% (-10.8% to -8.3%) | 0 of 5 | +2.0% | pass |
| subq-bcp_shuffled_w8 | 0.8 | round_p99 | -10.1% (-12.9% to -5.4%) | 0 of 5 | +2.3% | pass |
| subq-bcp_shuffled_w8 | 0.9 | round_p50 | -12.9% (-16.8% to -11.4%) | 0 of 5 | +1.8% | pass |
| subq-bcp_shuffled_w8 | 0.9 | round_p95 | -11.8% (-25.4% to -10.1%) | 0 of 5 | +2.0% | pass |
| subq-bcp_shuffled_w8 | 0.9 | round_p99 | -12.0% (-22.4% to -5.4%) | 0 of 5 | +1.2% | pass |
| subq-trecrag_real_w4 | 0.3 | round_p50 | -3.6% (-3.9% to -3.4%) | 0 of 5 | +0.3% | pass |
| subq-trecrag_real_w4 | 0.3 | round_p95 | -4.4% (-4.9% to -4.3%) | 0 of 5 | +0.4% | pass |
| subq-trecrag_real_w4 | 0.3 | round_p99 | -4.4% (-7.4% to -2.5%) | 0 of 5 | +1.8% | pass |
| subq-trecrag_real_w4 | 0.5 | round_p50 | -4.0% (-4.1% to -3.6%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_real_w4 | 0.5 | round_p95 | -6.7% (-8.1% to -5.6%) | 0 of 5 | +1.1% | pass |
| subq-trecrag_real_w4 | 0.5 | round_p99 | -6.0% (-10.5% to -5.3%) | 0 of 5 | +1.2% | pass |
| subq-trecrag_real_w4 | 0.7 | round_p50 | -7.1% (-7.6% to -6.2%) | 0 of 5 | +0.8% | pass |
| subq-trecrag_real_w4 | 0.7 | round_p95 | -9.4% (-12.9% to -8.8%) | 0 of 5 | +0.4% | pass |
| subq-trecrag_real_w4 | 0.7 | round_p99 | -9.5% (-14.0% to -6.9%) | 0 of 5 | +1.0% | pass |
| subq-trecrag_real_w4 | 0.8 | round_p50 | -11.0% (-12.0% to -9.3%) | 0 of 5 | +1.7% | pass |
| subq-trecrag_real_w4 | 0.8 | round_p95 | -11.1% (-17.2% to -10.6%) | 0 of 5 | +1.8% | pass |
| subq-trecrag_real_w4 | 0.8 | round_p99 | -10.5% (-16.5% to -5.3%) | 0 of 5 | +2.3% | pass |
| subq-trecrag_real_w4 | 0.9 | round_p50 | -19.3% (-21.3% to -16.8%) | 0 of 5 | +2.6% | pass |
| subq-trecrag_real_w4 | 0.9 | round_p95 | -21.3% (-27.6% to -15.0%) | 0 of 5 | +1.9% | pass |
| subq-trecrag_real_w4 | 0.9 | round_p99 | -13.4% (-31.0% to -13.1%) | 0 of 5 | +2.2% | pass |
| subq-trecrag_real_w8 | 0.3 | round_p50 | -5.5% (-5.6% to -5.3%) | 0 of 5 | +0.2% | pass |
| subq-trecrag_real_w8 | 0.3 | round_p95 | -8.0% (-8.6% to -7.5%) | 0 of 5 | +0.3% | pass |
| subq-trecrag_real_w8 | 0.3 | round_p99 | -10.0% (-10.3% to -8.3%) | 0 of 5 | +0.7% | pass |
| subq-trecrag_real_w8 | 0.5 | round_p50 | -7.0% (-7.5% to -6.6%) | 0 of 5 | +0.6% | pass |
| subq-trecrag_real_w8 | 0.5 | round_p95 | -13.5% (-13.7% to -11.9%) | 0 of 5 | +0.8% | pass |
| subq-trecrag_real_w8 | 0.5 | round_p99 | -13.3% (-13.9% to -10.8%) | 0 of 5 | +1.0% | pass |
| subq-trecrag_real_w8 | 0.7 | round_p50 | -15.1% (-16.0% to -12.2%) | 0 of 5 | +0.7% | pass |
| subq-trecrag_real_w8 | 0.7 | round_p95 | -18.0% (-23.0% to -15.7%) | 0 of 5 | +0.9% | pass |
| subq-trecrag_real_w8 | 0.7 | round_p99 | -19.2% (-23.1% to -18.9%) | 0 of 5 | +1.1% | pass |
| subq-trecrag_real_w8 | 0.8 | round_p50 | -15.8% (-19.4% to -15.1%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_real_w8 | 0.8 | round_p95 | -24.1% (-27.1% to -20.4%) | 0 of 5 | +2.4% | pass |
| subq-trecrag_real_w8 | 0.8 | round_p99 | -24.9% (-35.8% to -15.9%) | 0 of 5 | +2.5% | pass |
| subq-trecrag_real_w8 | 0.9 | round_p50 | -30.4% (-37.9% to -28.3%) | 0 of 5 | +1.5% | pass |
| subq-trecrag_real_w8 | 0.9 | round_p95 | -32.4% (-57.5% to -28.2%) | 0 of 5 | +2.7% | pass |
| subq-trecrag_real_w8 | 0.9 | round_p99 | -29.6% (-54.2% to -21.8%) | 0 of 5 | +2.9% | pass |
| subq-trecrag_shuffled_w4 | 0.3 | round_p50 | -0.4% (-0.7% to -0.3%) | 0 of 5 | +0.1% | pass |
| subq-trecrag_shuffled_w4 | 0.3 | round_p95 | -1.8% (-2.2% to -1.2%) | 0 of 5 | +0.9% | pass |
| subq-trecrag_shuffled_w4 | 0.3 | round_p99 | -3.6% (-5.2% to -2.7%) | 0 of 5 | +1.8% | pass |
| subq-trecrag_shuffled_w4 | 0.5 | round_p50 | -0.8% (-1.0% to -0.8%) | 0 of 5 | +0.4% | pass |
| subq-trecrag_shuffled_w4 | 0.5 | round_p95 | -3.3% (-3.8% to -2.9%) | 0 of 5 | +0.7% | pass |
| subq-trecrag_shuffled_w4 | 0.5 | round_p99 | -3.0% (-3.8% to -2.1%) | 0 of 5 | +0.8% | pass |
| subq-trecrag_shuffled_w4 | 0.7 | round_p50 | -3.6% (-4.0% to -3.2%) | 0 of 5 | +0.8% | pass |
| subq-trecrag_shuffled_w4 | 0.7 | round_p95 | -4.3% (-4.9% to -2.8%) | 0 of 5 | +0.8% | pass |
| subq-trecrag_shuffled_w4 | 0.7 | round_p99 | -3.0% (-5.1% to -0.1%) | 0 of 5 | +2.2% | pass |
| subq-trecrag_shuffled_w4 | 0.8 | round_p50 | -4.7% (-6.3% to -4.4%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_shuffled_w4 | 0.8 | round_p95 | -5.8% (-6.7% to -3.3%) | 0 of 5 | +1.9% | pass |
| subq-trecrag_shuffled_w4 | 0.8 | round_p99 | -4.7% (-6.1% to -3.1%) | 0 of 5 | +1.4% | pass |
| subq-trecrag_shuffled_w4 | 0.9 | round_p50 | -6.3% (-6.7% to -5.3%) | 0 of 5 | +1.8% | pass |
| subq-trecrag_shuffled_w4 | 0.9 | round_p95 | -5.4% (-8.3% to -0.7%) | 0 of 5 | +3.9% | pass |
| subq-trecrag_shuffled_w4 | 0.9 | round_p99 | -4.9% (-8.3% to -1.2%) | 0 of 5 | +2.6% | pass |
| subq-trecrag_shuffled_w8 | 0.3 | round_p50 | -2.2% (-2.2% to -2.1%) | 0 of 5 | +0.2% | pass |
| subq-trecrag_shuffled_w8 | 0.3 | round_p95 | -3.9% (-4.4% to -3.5%) | 0 of 5 | +0.4% | pass |
| subq-trecrag_shuffled_w8 | 0.3 | round_p99 | -4.4% (-5.1% to -3.4%) | 0 of 5 | +0.7% | pass |
| subq-trecrag_shuffled_w8 | 0.5 | round_p50 | -3.3% (-4.1% to -2.6%) | 0 of 5 | +0.4% | pass |
| subq-trecrag_shuffled_w8 | 0.5 | round_p95 | -5.4% (-6.5% to -5.0%) | 0 of 5 | +0.3% | pass |
| subq-trecrag_shuffled_w8 | 0.5 | round_p99 | -4.8% (-5.9% to -4.4%) | 0 of 5 | +0.6% | pass |
| subq-trecrag_shuffled_w8 | 0.7 | round_p50 | -6.2% (-6.4% to -6.1%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_shuffled_w8 | 0.7 | round_p95 | -6.7% (-9.7% to -4.4%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_shuffled_w8 | 0.7 | round_p99 | -7.7% (-9.7% to -4.1%) | 0 of 5 | +1.4% | pass |
| subq-trecrag_shuffled_w8 | 0.8 | round_p50 | -7.6% (-9.6% to -6.4%) | 0 of 5 | +0.5% | pass |
| subq-trecrag_shuffled_w8 | 0.8 | round_p95 | -8.9% (-9.5% to -8.2%) | 0 of 5 | +1.1% | pass |
| subq-trecrag_shuffled_w8 | 0.8 | round_p99 | -7.5% (-11.0% to -4.6%) | 0 of 5 | +1.0% | pass |
| subq-trecrag_shuffled_w8 | 0.9 | round_p50 | -13.5% (-16.6% to -11.5%) | 0 of 5 | +0.6% | pass |
| subq-trecrag_shuffled_w8 | 0.9 | round_p95 | -13.2% (-17.2% to -7.3%) | 0 of 5 | +3.5% | pass |
| subq-trecrag_shuffled_w8 | 0.9 | round_p99 | -10.5% (-17.9% to -8.4%) | 0 of 5 | +3.6% | pass |

| cell | ρ | coded-bal: Δ round p50, median (lowest to highest seed) | outcome (≤ +4%) |
|---|---:|---|---|
| subq-bcp_real_w4 | 0.3 | +0.7% (+0.7% to +1.1%) | pass |
| subq-bcp_real_w4 | 0.5 | +0.7% (+0.5% to +1.0%) | pass |
| subq-bcp_real_w4 | 0.7 | +0.3% (+0.1% to +0.8%) | pass |
| subq-bcp_real_w4 | 0.8 | +0.3% (-0.8% to +1.0%) | pass |
| subq-bcp_real_w4 | 0.9 | +1.2% (+0.3% to +3.2%) | pass |
| subq-bcp_real_w8 | 0.3 | +0.5% (+0.3% to +0.8%) | pass |
| subq-bcp_real_w8 | 0.5 | +0.3% (-0.2% to +0.7%) | pass |
| subq-bcp_real_w8 | 0.7 | +0.7% (+0.1% to +0.9%) | pass |
| subq-bcp_real_w8 | 0.8 | +0.3% (-0.4% to +0.7%) | pass |
| subq-bcp_real_w8 | 0.9 | -0.2% (-1.3% to +2.9%) | pass |
| subq-bcp_shuffled_w4 | 0.3 | +1.4% (+1.1% to +1.5%) | pass |
| subq-bcp_shuffled_w4 | 0.5 | +1.5% (+1.3% to +1.7%) | pass |
| subq-bcp_shuffled_w4 | 0.7 | -0.2% (-0.4% to -0.1%) | pass |
| subq-bcp_shuffled_w4 | 0.8 | +0.3% (-0.9% to +1.1%) | pass |
| subq-bcp_shuffled_w4 | 0.9 | -0.3% (-1.3% to +1.7%) | pass |
| subq-bcp_shuffled_w8 | 0.3 | +0.9% (+0.8% to +1.0%) | pass |
| subq-bcp_shuffled_w8 | 0.5 | +1.2% (+0.7% to +1.4%) | pass |
| subq-bcp_shuffled_w8 | 0.7 | +0.1% (-0.3% to +1.1%) | pass |
| subq-bcp_shuffled_w8 | 0.8 | +0.1% (-0.2% to +0.5%) | pass |
| subq-bcp_shuffled_w8 | 0.9 | -0.2% (-1.6% to +2.7%) | pass |
| subq-trecrag_real_w4 | 0.3 | +0.5% (+0.4% to +0.7%) | pass |
| subq-trecrag_real_w4 | 0.5 | +0.9% (+0.6% to +1.0%) | pass |
| subq-trecrag_real_w4 | 0.7 | +0.2% (-0.9% to +0.6%) | pass |
| subq-trecrag_real_w4 | 0.8 | -0.4% (-1.3% to +0.5%) | pass |
| subq-trecrag_real_w4 | 0.9 | -1.6% (-2.9% to +0.6%) | pass |
| subq-trecrag_real_w8 | 0.3 | +0.8% (+0.6% to +1.0%) | pass |
| subq-trecrag_real_w8 | 0.5 | +0.5% (+0.3% to +0.7%) | pass |
| subq-trecrag_real_w8 | 0.7 | +0.1% (-0.2% to +0.9%) | pass |
| subq-trecrag_real_w8 | 0.8 | -0.1% (-1.5% to +0.5%) | pass |
| subq-trecrag_real_w8 | 0.9 | +0.1% (-0.6% to +0.2%) | pass |
| subq-trecrag_shuffled_w4 | 0.3 | +1.3% (+1.2% to +1.5%) | pass |
| subq-trecrag_shuffled_w4 | 0.5 | +1.1% (+0.6% to +1.4%) | pass |
| subq-trecrag_shuffled_w4 | 0.7 | -0.1% (-1.1% to +0.0%) | pass |
| subq-trecrag_shuffled_w4 | 0.8 | -0.2% (-1.2% to +0.4%) | pass |
| subq-trecrag_shuffled_w4 | 0.9 | -0.9% (-1.7% to +0.4%) | pass |
| subq-trecrag_shuffled_w8 | 0.3 | +0.9% (+0.8% to +1.0%) | pass |
| subq-trecrag_shuffled_w8 | 0.5 | +0.6% (+0.4% to +1.3%) | pass |
| subq-trecrag_shuffled_w8 | 0.7 | +0.0% (-0.2% to +0.8%) | pass |
| subq-trecrag_shuffled_w8 | 0.8 | +0.1% (-0.7% to +0.7%) | pass |
| subq-trecrag_shuffled_w8 | 0.9 | +1.5% (-0.5% to +1.9%) | pass |
