# The learned probe budget (T3, offline half)

Milestone T3, the part that needs no engine: labels, features, model, export, and a simulation of fixed nprobe vs the capped ε-rule vs the learned rule. Spec: [PLAN.md](../../PLAN.md) §2.5 step 2. The two rules that already exist and the seam the learned one plugs into: [budget.md](budget.md). The Rust half (a `Budget::Learned` variant, the parity test, recall@50 and round p95 under load) is not written.

Index: `data/index/msmarco_n2200_s1.2_b6` (fingerprint `81b94cdba1d33680`; nlist 2,200, slack 1.2). The model is tied to this build: the label and every feature depend on the centroids.

```sh
uv run scripts/budget_labels.py     # 20 s:  data/budget/{label,dev,subq}.npz, results/t3/labels.json
uv run scripts/budget_train.py      # 50 s:  results/t3/budget_model.json, budget_test_vectors.json, train.json
uv run scripts/budget_eval.py       # 10 s:  results/t3/eval.json, report.md
```

`scripts/budget_common.py` holds what the three share (features, tree walk, rules, metrics) and is the reference implementation for the Rust port.

## 1. Summary

- **The learned rule matches the capped ε-rule on quality and has a much flatter cost.** At the mean work of fixed nprobe 256 on dev, both gain 0.9 points of routing recall and 3 to 4 points of Robustness-0.95 over fixed. The ε-rule's p99 query scans 2.20 M codes (1.95× the fixed rule's p99), the learned rule's 1.82 M (1.61×); codes p99/p50 is 3.2 against 1.8.
- **At equal quality it saves about 16% of the scan.** Matching fixed nprobe 256's routing recall *and* Robustness-0.95 on held-out dev queries takes 16% fewer codes (ε-rule: 15%); matching recall alone takes 21 to 23% fewer. At the budget of nprobe 128 the saving is 10%, at 64 it is nil.
- **It makes an isolated round slower, not faster.** With one worker per sub-query a round costs what its most expensive member costs. Fixed nprobe: 1.04× the mean. Learned at matched mean work: 1.2 to 1.3× the fixed rule's round max. ε-rule: 1.3 to 1.75×, and its round p95 is at the cap (1.94×) at every width. Adaptive probing buys mean work, and pays for it in the round max.
- **The cap sets the round max; most of the quality gain survives a tight cap.** Learned with `p_cap = 1.25·n` keeps 0.56 of the 0.87 points and holds the round max at 1.23× fixed. It is then equivalent to fixed nprobe 320 (same recall within 0.001, same round max) for 19% less mean work.
- **The features carry little beyond two numbers.** `s1` and `s1 − s512` hold most of the signal; dropping the prefix-norm ratio, the extra features, or half the trees changes nothing measurable. An oracle that knew the label would scan 43% fewer codes than fixed 256 at higher recall, so the limit is what centroid scores can tell about a query, not the model.
- **Not measured here:** end-to-end recall@50 (1.0 to 2.0 points below routing recall at k′ 1000 to 2000, README B5) and round p95 under load at equal QPS. A queueing sketch (§8) says the 16% saving should outweigh the added variance at ρ ≥ 0.5; that is a model.

## 2. The label

For a query, route it as the engine does: score all 2,200 unit centroids with the 256-d query (f32 inner product), order by score descending, ties by lower list number. Routing recall at `p` is the share of the query's exact 256-d top-50 that lies in the best `p` lists (`list_of.u32` maps a passage to its list).

```text
label = min { p : routing recall at p ≥ 0.97 }, censored at p_cap = 512
```

- "≥ 0.97" on 50 neighbours means 49 of 50 (`ceil(0.97·50)`). Labels for 0.95 (48) and 0.99 (all 50) are stored too.
- **Why 0.97 and not PLAN's 0.95.** B5 found that end-to-end recall@50 ≈ 0.95 needs routing recall ≈ 0.97 (the pipeline loses 1 to 2 points after routing). Trained on the 0.95 label the result at matched work is the same within noise (§5), because the shift (§6) recalibrates the level anyway.
- **Censoring.** A query that needs more than 512 lists gets label 512 and a flag. The uncensored value is kept for statistics.

| set | queries | censored at 512 | required p (uncensored): p10 | p25 | p50 | p75 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| label (training) | 19,757 | 9.9% | 2 | 9 | 47 | 191 | 508 | 811 | 1,427 | 2,182 |
| dev (evaluation) | 6,980 | 12.0% | 2 | 10 | 57 | 226 | 596 | 920 | 1,503 | 2,106 |
| subq (rounds) | 28,273 | 13.8% | 30 | 78 | 184 | 355 | 592 | 783 | 1,204 | 2,188 |

(For the 0.95 label: censored 6.6% / 8.1% / 7.1%; dev p50 37, p90 441, the numbers B5 reported. For 0.99: 18.3% / 20.6% / 29.5%.)

- The spread is three orders of magnitude and the upper tail is long: no fixed nprobe fits both a p10 and a p90 query.
- **Train queries are easier than dev queries** (p50 47 against 57; routing recall at 256 lists 0.9742 against 0.9696), as PLAN warned: arctic-embed was trained on MS MARCO train queries. The decomposed sub-queries are a different population again: almost none are trivially easy (p10 30 against 2).

### Leakage

- **Split.** `label.ids` and `load.ids` are the files in `data/msmarco/splits/`; 20,000 and 100,000 unique qids, **0 shared**, and 0 shared with dev (asserted by `budget_labels.py`).
- **Paraphrases.** A label query is removed if its cosine to another query is ≥ 0.98 in the 256-d or the 768-d embedding:

| near-duplicate of | 256-d | 768-d | either |
|---|---:|---:|---:|
| an earlier label query | 24 | 20 | 24 |
| a dev query | 16 | 14 | 16 |
| a load-pool query | 189 | 157 | 189 |
| a DRG workload query | 22 | 18 | 22 |
| a decomposed sub-query | 0 | 0 | 0 |
| **removed (union)** | | | **243 of 20,000** |

- Disjoint qids did not mean disjoint questions: 189 label queries have a paraphrase in the load pool. They are removed so that a load test does not replay training queries.
- Dev and subq are never used for fitting anything in sections A, C and D: every knob there comes from the label queries. Section B (equal quality) fits one scalar on half of dev and reads the other half.

## 3. Features

Input: `s[1..=512]`, the 512 best centroid scores, best first (f32), which is what `Budget::probes` receives when `cap = 512`; and `r`, the prefix-norm ratio. 30 features, in this order:

| # | name | formula | arithmetic |
|---:|---|---|---|
| 0–15 | `s1` … `s16` | `s[i]` | f32, as given |
| 16–21 | `gap2, gap4, gap8, gap16, gap32, gap64` | `s[1] − s[i]` | one f32 subtraction |
| 22 | `entropy64` | entropy (nats) of `softmax(s[1..=64] / T)`, T = 0.05 | f64, see below |
| 23 | `norm_ratio` | `‖q768[0..256]‖ / ‖q768‖` | f32 |
| 24–26 | `gap128, gap256, gap512` | `s[1] − s[i]` | one f32 subtraction |
| 27–29 | `within010, within015, within020` | `#{ j ≤ 512 : s[j] ≥ s[1] − e }`, e = 0.10, 0.15, 0.20 | f32 compare, count as f32 |

Features 0–23 are PLAN's list. 24–29 are additions: the far gaps describe the score profile out to the cap, and `within_e` is exactly the count the ε-rule returns, so the model can reproduce that rule.

**Entropy, exactly.** Widen the 64 scores to f64. Then, summing in index order:

```text
z_i = (s_i − s_1) / T          (≤ 0)
w_i = exp(z_i)
Z   = Σ w_i        E = Σ w_i · z_i          (i = 1..64, in order)
H   = ln Z − E / Z                          → cast to f32
```

Subtracting `s_1` first keeps `exp` in range. T = 0.05 is in score units: the fitted ε values are 0.12 to 0.20, so T is a third to a quarter of the window the ε-rule looks at, and the softmax weighs lists roughly as "within 0.05 of the best". T = 0.02 and 0.10 give the same result (§5).

**`within_e`** uses `floor = s[1] − (e as f32)` and `s[j] ≥ floor` in f32: `Budget::Epsilon`'s own test.

**`norm_ratio`.** The 256-d query is the first 256 dimensions of the 768-d embedding, renormalised. The ratio is the norm of those 256 raw dimensions over the norm of all 768 (≈ 1 for the stored unit vectors): how much of the vector the prefix holds. Mean 0.750, standard deviation 0.012 on dev. It is not derivable from the 256-d query, so the engine must compute it at truncation or accept it with the query. **It contributes nothing measurable** (§5); a Rust port can pass a constant 0.75 and lose nothing, or the model can be retrained without it (`budget_train.py` lists that variant).

**Reproducibility in Rust.**
- The gaps, the counts and `s1..s16` are single IEEE operations on the given scores: bit-exact.
- `entropy64` depends on `exp` and `ln` of the platform's libm: reproducible to about 1e-7 relative, not to the bit. The parity test compares it with a tolerance of 1e-5.
- The scores themselves depend on the summation order of the centroid dot product (the engine's SIMD kernel against numpy's BLAS here): differences of 1e-7. A tree threshold is crossed by such a difference with negligible probability, and the consequence is one leaf value of one tree.
- Cost: 16 copies, 9 subtractions, 64 `exp`, one 512-element compare pass (three thresholds; the scores are sorted, so three binary searches do it). A few hundred nanoseconds.

**Importance** (increase in dev pinball loss when one feature is shuffled; baseline 0.2829): `s1` 0.0419, `gap512` 0.0259, `s2` 0.0058, `gap64` 0.0031, `entropy64` 0.0030, `gap128` 0.0014, `within020` 0.0013, `gap32` 0.0011; everything else below 0.001 (`norm_ratio` 0.0004).

- A high best score with a steep fall to the 512th: the query sits in one cluster, few lists needed. A low best score and a flat profile: the neighbours are spread out.

## 4. The model

- **Target** `y = log2(label)`, label = the censored 0.97 label, so y ∈ [0, 9].
- **Loss**: quantile (pinball) loss, τ = 0.9. The model predicts a `p` that 90% of queries with these features do not exceed.
- **Model**: gradient-boosted regression trees, 100 trees, depth ≤ 6, ≤ 31 leaves per tree, learning rate 0.1, min 40 samples per leaf, L2 1.0. 6,100 nodes in total (3,100 leaves), deepest path 6. A walk is at most 600 comparisons.
- **Library**: scikit-learn's `HistGradientBoostingRegressor`, the same histogram algorithm as LightGBM. The LightGBM and XGBoost wheels need a system `libomp` on macOS, which this machine does not have; scikit-learn bundles its own. The export format does not depend on the library.
- **Censoring**: the censored value 512 is used as the target as it is. For a quantile this is harmless where it matters: censoring at `c` leaves every conditional quantile *below* `c` unchanged, and one at or above `c` becomes `c`, which is what the cap would do to the prediction anyway. A mean-squared loss would have been biased downward for hard queries.
- **Cross-validation**: 5 folds over the 19,757 label queries. The out-of-fold predictions are kept (`data/budget/oof.npz`) and are what every shift is fitted on, so the calibration never sees in-sample predictions.

| | pinball loss (τ 0.9) | constant-quantile baseline | coverage: label ≤ prediction |
|---|---:|---:|---:|
| label, 5-fold CV | 0.2895 (folds 0.2867–0.2934) | 0.3758 | 0.861 |
| label, in sample | 0.2782 | | 0.859 |
| dev | 0.2829 | 0.3598 | 0.830 (0.893 after rounding up and the cap) |

- The loss is 23% below a constant: the features help, modestly.
- Coverage is below the nominal 0.9 for two reasons. Where the true quantile is at the cap, the prediction lands just under log2(512) and every censored query counts as a miss; after `ceil` and the cap, dev coverage is 0.893. And dev is harder than train (12.0% censored against 9.9%). The level is corrected by the shift in §6 in any case.
- In-sample and out-of-fold losses are close (0.278 against 0.290): the model is not overfitting, and 200 trees do no better than 50.
- At shift 0 on dev the predicted p is 44 / 303 / 512 at p10 / p50 / p90 and 16% of queries are sent to the cap: a τ = 0.9 model on a noisy label is conservative, so the deployed rule shifts it down.

## 5. Variants

Each variant is cross-validated; its shift is fitted on its own out-of-fold predictions to the mean codes of fixed nprobe n on the label queries; dev is reported. Selection would use the label columns only. Entries are routing recall / Robustness-0.95 (/ dev codes against fixed).

| variant | CV pinball | label OOF, budget 256, clamp [128, 512] | dev, budget 256, clamp [128, 512] | dev, budget 64, clamp [32, 128] |
|---|---:|---:|---:|---:|
| **main: 30 features, τ 0.9, label 0.97** | 0.2895 | 0.9812 / 0.887 | 0.9783 / 0.861 / +2.9% | 0.9141 / 0.596 / +2.8% |
| PLAN features only (24) | 0.2898 | 0.9812 / 0.887 | 0.9781 / 0.862 / +2.9% | 0.9147 / 0.600 / +2.9% |
| without `norm_ratio` | 0.2893 | 0.9812 / 0.887 | 0.9782 / 0.863 / +3.1% | 0.9144 / 0.598 / +3.1% |
| without `within_e` | 0.2893 | 0.9813 / 0.888 | 0.9782 / 0.861 / +3.0% | 0.9143 / 0.596 / +3.0% |
| without far gaps | 0.2894 | 0.9812 / 0.888 | 0.9783 / 0.862 / +2.7% | 0.9144 / 0.597 / +2.8% |
| τ 0.5 | (0.7319) | 0.9814 / 0.885 | 0.9790 / 0.867 / +3.5% | 0.9150 / 0.586 / +3.5% |
| τ 0.75 | (0.5616) | 0.9818 / 0.888 | 0.9795 / 0.869 / +3.5% | 0.9149 / 0.588 / +3.5% |
| τ 0.95 | (0.1598) | 0.9797 / 0.880 | 0.9763 / 0.856 / +1.1% | 0.9109 / 0.599 / +1.0% |
| label 0.95 | (0.3018) | 0.9819 / 0.888 | 0.9796 / 0.870 / +3.4% | 0.9147 / 0.590 / +3.4% |
| label 0.99 | (0.2591) | 0.9791 / 0.877 | 0.9755 / 0.853 / +1.1% | 0.9105 / 0.601 / +1.5% |
| entropy T 0.02 | 0.2888 | 0.9812 / 0.887 | 0.9783 / 0.861 / +3.0% | 0.9144 / 0.597 / +3.0% |
| entropy T 0.10 | 0.2888 | 0.9812 / 0.887 | 0.9782 / 0.861 / +2.9% | 0.9144 / 0.596 / +2.8% |
| 50 trees | 0.2895 | 0.9811 / 0.887 | 0.9782 / 0.861 / +2.8% | 0.9140 / 0.596 / +2.7% |
| depth 4 | 0.2895 | 0.9812 / 0.887 | 0.9782 / 0.862 / +2.6% | 0.9139 / 0.595 / +2.5% |
| 200 trees (over the size limit) | 0.2902 | 0.9812 / 0.887 | 0.9783 / 0.862 / +3.4% | 0.9144 / 0.598 / +3.3% |

(Pinball losses in brackets have a different τ or label and are not comparable with the rest.)

- **Nothing here moves the result by more than 0.1 points on the label queries.** Feature set, temperature and model size are immaterial. The exported model is the main row, as specified; a 50-tree, 24-feature model would do the same job in half the time.
- τ and the label threshold look like they matter on dev, but the rows with higher recall also scan more (+3.5% against +2.9%), and after the shift the remaining difference is how much of the range ends at the cap. τ 0.95 and label 0.99 saturate more queries at the cap and lose a little.

## 6. Export format

`results/t3/budget_model.json` (208 KiB), format `onebit-budget-trees-v1`:

```text
{
  "format": "onebit-budget-trees-v1",
  "index", "fingerprint", "nlist"     the build the model belongs to; refuse to load on another fingerprint
  "n_features": 30, "features": [...] names, in column order
  "feature_spec": { "horizon": 512, "top": 16, "gaps": [2,4,8,16,32,64], "far_gaps": [128,256,512],
                    "entropy_top": 64, "entropy_temperature": 0.05, "within_eps": [0.1,0.15,0.2] }
  "base_score": f64
  "trees": [ { "feature":   [i32; nodes]     feature index, −1 at a leaf
               "threshold": [f64; nodes]     0 at a leaf
               "left":      [i32; nodes]     child if x[feature] ≤ threshold, −1 at a leaf
               "right":     [i32; nodes]     child otherwise, −1 at a leaf
               "value":     [f64; nodes] },  the leaf value, 0 at an inner node
             … 100 trees ]
  "post": { "shift": −0.2837, "p_min": 128, "p_cap": 512, "matched_nprobe": 256 }
  "calibrations": [ { "matched_nprobe", "p_min", "p_cap", "shift", "target_codes_label" }, … 15 rows ]
}
```

Evaluation:

```text
raw = base_score
for each tree, in order:
    i = 0
    while feature[i] ≥ 0:
        i = if (x[feature[i]] as f64) ≤ threshold[i] { left[i] } else { right[i] }
    raw += value[i]
p = clamp( ceil( 2^(raw + shift) ), p_min, p_cap )        (the cap wins if p_min > p_cap)
```

- Features are f32, widened to f64 for the comparison; thresholds and the sum are f64. Adding the leaf values in tree order makes `raw` reproducible to the last bit given the features.
- No missing-value branch: every feature is always finite. No categorical splits.
- **`shift`** is the one calibration knob, in log2 units: `shift = −1` halves every prediction. It plays the part ε plays for the ε-rule. `calibrations` lists the shift for each (fixed nprobe to match in mean work, clamp) pair, fitted by bisection on the out-of-fold predictions of the label queries; `post` is the default, the row matched to fixed nprobe 256 with B5's clamp [128, 512].
- The rule needs the 512 best scores whatever `p_cap` is (the features reach to `s512`), so `Budget::cap` is 512 for the feature horizon and `p_cap ≤ 512` for the answer.
- `budget_train.py` asserts that the exported trees, walked by `budget_common.raw_predict`, reproduce the library's predictions on dev (max difference 0.0).

**Test vectors:** `results/t3/budget_test_vectors.json`. 20 dev queries spread evenly over the predicted range, each with `scores` (512 f32), `norm_ratio`, `features` (30 f32), `raw` (f64), `p` under the default `post` (128 to 459; six sit on `p_min`), and `p_shift0_clamp_1_512` (2 to 512; four on the cap). A Rust test should get `features` from the inputs (exactly, `entropy64` to 1e-5), `raw` from `features` to 1e-12, and both `p` values from `raw` exactly. A scalar re-implementation written from this section alone reproduces all 20.

## 7. Dev results

Simulated from the routing arrays: for a query and a `p`, codes scanned is the summed size of its best `p` lists and routing recall is the share of its top-50 in them. Both are exact. Robustness-0.95 = share of queries with routing recall ≥ 0.95; worst 1% = mean routing recall of the 70 worst queries.

### Matched mean work

ε and the shift are fitted on the label queries to the mean codes of fixed nprobe n there, and measured on dev. As in B5, the adaptive rules then scan 1 to 5% more than fixed on dev (dev is harder than the label queries), so the comparison leans towards them by that much; +50% codes on the fixed rule buys 1.1 points here.

| rule | knob | lists, mean | codes, mean | vs fixed | codes p50 | codes p99 | p99 / p50 | routing recall | Robustness-0.95 | worst 1% | at cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **fixed 64** | | 64.0 | 259,542 | | 260,964 | 295,384 | 1.13 | 0.9007 | 0.591 | 0.185 | |
| ε [32, 128] | ε 0.146 | 66.2 | 269,505 | +3.8% | 162,442 | 572,674 | 3.53 | 0.9150 | 0.595 | 0.291 | 24% |
| learned [32, 128] | shift −2.286 | 65.8 | 266,777 | +2.8% | 252,785 | 470,267 | 1.86 | 0.9141 | 0.596 | 0.272 | 0% |
| learned [16, 80] | shift −1.259 | 64.8 | 262,235 | +1.0% | 305,410 | 365,667 | 1.20 | 0.9098 | 0.603 | 0.222 | 65% |
| **fixed 128** | | 128.0 | 518,860 | | 520,894 | 576,936 | 1.11 | 0.9408 | 0.716 | 0.320 | |
| ε [64, 256] | ε 0.174 | 132.4 | 539,202 | +3.9% | 335,352 | 1,122,176 | 3.35 | 0.9534 | 0.736 | 0.481 | 23% |
| learned [64, 256] | shift −1.285 | 131.6 | 533,532 | +2.8% | 504,734 | 924,286 | 1.83 | 0.9530 | 0.743 | 0.455 | 0% |
| learned [32, 160] | shift −0.259 | 129.4 | 524,286 | +1.0% | 617,222 | 714,156 | 1.16 | 0.9489 | 0.739 | 0.387 | 64% |
| **fixed 256** | | 256.0 | 1,037,927 | | 1,042,106 | 1,127,539 | 1.08 | 0.9696 | 0.829 | 0.529 | |
| ε [128, 512] | ε 0.204 | 265.4 | 1,080,460 | +4.1% | 681,178 | 2,195,198 | 3.22 | 0.9788 | 0.866 | 0.676 | 23% |
| ε [32, 512] | ε 0.217 | 267.2 | 1,088,330 | +4.9% | 902,468 | 2,199,950 | 2.44 | 0.9777 | 0.864 | 0.655 | 29% |
| **learned [128, 512]** | shift −0.284 | 262.9 | 1,067,612 | +2.9% | 1,009,844 | 1,816,669 | 1.80 | 0.9783 | 0.861 | 0.645 | 0% |
| learned [32, 512] | shift −0.158 | 264.4 | 1,073,794 | +3.5% | 1,103,450 | 1,976,243 | 1.79 | 0.9787 | 0.864 | 0.644 | 0% |
| learned [1, 512] | shift −0.149 | 264.6 | 1,074,574 | +3.5% | 1,109,823 | 1,988,547 | 1.79 | 0.9784 | 0.861 | 0.647 | 0% |
| learned [128, 384] | shift −0.174 | 261.7 | 1,062,428 | +2.4% | 1,091,162 | 1,661,347 | 1.52 | 0.9775 | 0.859 | 0.627 | 34% |
| learned [64, 320] | shift 0.737 | 258.5 | 1,049,217 | +1.1% | 1,248,791 | 1,398,086 | 1.12 | 0.9752 | 0.853 | 0.590 | 64% |
| oracle: p = the 0.97 label | | 145.5 | 588,201 | −43.3% | 231,046 | 2,168,733 | 9.39 | 0.9766 | 0.919 | 0.714 | 12% |

(All rows, including ε [32, 512] and learned [32, 512] / [1, 512] at the smaller budgets: `results/t3/report.md` §A. The ε [n/2, 2n] rows reproduce B5's fitted ε to three digits.)

- **Both adaptive rules gain about the same**: +1.3 to +1.4 points of routing recall at the budget of nprobe 64, +1.2 at 128, +0.9 at 256; worst 1% up by 9 to 15 points. Robustness-0.95 gains 3 to 4 points at 256, 2 to 3 at 128 and nothing at 64.
- **The learned rule does it with half the spread.** Codes p99/p50 is 1.8 against 3.2 to 3.5. The ε-rule sends 23% of dev queries to its cap and the median query to two thirds of the fixed budget; the learned rule sends none to the cap, and its median query scans about what the fixed rule scans. Its range is narrow because a τ = 0.9 fit of a noisy label is pulled towards the middle: it gives up on calling queries easy, and only moves work among the uncertain and the hard.
- **`p_min` barely matters for the learned rule** ([1, 512] against [128, 512]: the same within 0.0005) because it rarely predicts very low. For the ε-rule a low `p_min` costs Robustness at small budgets (B5; ε [32, 512] at budget 64: 0.552 against fixed 0.591).
- **`p_cap` trades tail for recall, gently.** Cap 2n → 1.5n → 1.25n at budget 256: recall 0.9783 → 0.9775 → 0.9752, codes p99 1.82 M → 1.66 M → 1.40 M. Two thirds of the gain over fixed remains at 1.25n.
- **The oracle row is the headroom**: knowing each query's label would give higher Robustness (0.919) for 57% of the work. The features recover little of that; the pre-search signal is weak.

### Equal quality

PLAN's exit is "mean codes scanned ↓ at equal recall@50 and Robustness". Two-fold over dev: on one half, the knob is the smallest value that reaches fixed-n's routing recall (and, in the second column pair, also its Robustness-0.95); codes and quality are read on the other half and averaged over the two folds.

| target | rule | codes at equal recall | Δ Robustness-0.95 | codes at equal recall and Robustness | Δ recall | Δ worst 1% | codes p99 vs fixed |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed 64 | ε [32, 128] | −14.2% | −0.043 | +2.1% | +0.0131 | +0.104 | 1.94× |
| fixed 64 | learned [32, 128] | −14.7% | −0.032 | +0.1% | +0.0117 | +0.079 | 1.55× |
| fixed 64 | learned [16, 80] | −13.6% | −0.030 | −3.5% | +0.0067 | +0.037 | 1.24× |
| fixed 128 | ε [64, 256] | −18.5% | −0.039 | −4.6% | +0.0083 | +0.142 | 1.94× |
| fixed 128 | learned [64, 256] | −17.8% | −0.020 | −9.9% | +0.0053 | +0.085 | 1.37× |
| fixed 128 | learned [32, 160] | −19.4% | −0.020 | −12.3% | +0.0033 | +0.064 | 1.23× |
| fixed 256 | ε [128, 512] | −20.7% | −0.016 | −15.0% | +0.0026 | +0.096 | 1.94× |
| fixed 256 | **learned [128, 512]** | −20.6% | −0.010 | **−16.0%** | +0.0022 | +0.060 | 1.27× |
| fixed 256 | learned [32, 512] | −23.3% | −0.014 | −17.2% | +0.0026 | +0.066 | 1.41× |
| fixed 256 | learned [64, 320] | −22.8% | −0.012 | −14.8% | +0.0025 | +0.051 | 1.24× |

- **Robustness is the binding constraint.** Equal mean recall is reached with 14 to 23% fewer codes, but then 1 to 4 points of queries drop below 0.95: an adaptive rule takes lists from queries that looked easy and some of them were not. Holding Robustness too costs back a third to all of the saving.
- **At the default budget the saving is 16%** (1.04 M → 0.87 M codes) with recall +0.2 points and worst 1% +6 points. At the budget of 128 it is 10 to 12%; at 64 it is zero to 3.5%: with a mean of 64 lists there is no slack to take from anyone.
- The learned rule's saving is equal to the ε-rule's at 256 and about twice it at 128, and its p99 query costs 1.2 to 1.4× the fixed rule's where the ε-rule's costs 1.94×.

## 8. Rounds: does adaptive probing make a fan-out round slower?

**Yes, for a round in isolation, at every width and for every adaptive rule. The cap decides by how much.**

Decomposed sub-query rounds (`data/workloads/subq/*.w{4,8,16}.tasks.jsonl`): 105 TREC RAG 2025 questions and 300 BrowseComp-Plus questions, each one round of w sub-queries; 10,230 distinct sub-queries, exact truth from `subq.d256.top100`. Per round:

- **round max**: the codes of its most expensive sub-query. With one worker per sub-query this is the round's service time.
- **makespan-3**: the round on 3 workers, sub-queries taken in order by the first free worker (E3 ran 3 threads).
- Knobs: **transferred** = fitted on the MS MARCO label queries (§7), as deployed; **rematched** = refitted so that the mean codes over the pooled sub-queries equal the fixed rule's; **equal quality** = the knob that matches fixed-n's routing recall and Robustness-0.95 on dev.

Budget of fixed nprobe 256. Ratios are against the fixed row of the same file; "max" and "makespan-3" are mean / p95 over rounds.

| rounds | rule | codes per query | routing recall | Rob.-0.95 | round max, mean / p95 | makespan-3, mean / p95 | rounds touching the cap |
|---|---|---:|---:|---:|---:|---:|---:|
| trecrag w8 | **fixed 256** | 1,045,334 | 0.9879 | 0.931 | 1.00× / 1.00× | 1.00× / 1.00× | |
| | ε [128, 512], transferred | +1.6% | 0.9920 | 0.960 | 1.62× / 1.94× | 1.07× / 1.72× | 60% |
| | ε [128, 512], rematched | −4.4% | 0.9908 | 0.949 | 1.56× / 1.94× | 1.01× / 1.64× | 53% |
| | ε [128, 512], equal quality | −22.2% | 0.9878 | 0.931 | 1.30× / 1.93× | 0.81× / 1.30× | 31% |
| | learned [128, 512], transferred | +8.8% | 0.9925 | 0.958 | 1.47× / 1.60× | 1.12× / 1.50× | 0% |
| | learned [128, 512], rematched | −5.4% | 0.9902 | 0.948 | 1.26× / 1.37× | 0.97× / 1.28× | 0% |
| | learned [128, 512], equal quality | −12.6% | 0.9889 | 0.942 | 1.15× / 1.26× | 0.89× / 1.17× | 0% |
| | learned [64, 320], rematched | −5.2% | 0.9896 | 0.942 | 1.19× / 1.23× | 0.98× / 1.22× | 91% |
| trecrag w16 | **fixed 256** | 1,038,855 | 0.9870 | 0.927 | 1.00× / 1.00× | 1.00× / 1.00× | |
| | ε [128, 512], rematched | −5.2% | 0.9899 | 0.945 | 1.66× / 1.93× | 0.93× / 1.50× | 66% |
| | ε [128, 512], equal quality | −23.3% | 0.9861 | 0.921 | 1.44× / 1.92× | 0.76× / 1.19× | 45% |
| | learned [128, 512], rematched | −5.4% | 0.9894 | 0.946 | 1.30× / 1.37× | 0.92× / 1.19× | 0% |
| | learned [128, 512], equal quality | −12.5% | 0.9879 | 0.935 | 1.19× / 1.26× | 0.85× / 1.09× | 0% |
| | learned [64, 320], rematched | −4.4% | 0.9894 | 0.943 | 1.21× / 1.23× | 0.93× / 1.16× | 93% |
| bcp w4 | **fixed 256** | 989,916 | 0.9758 | 0.837 | 1.00× / 1.00× | 1.00× / 1.00× | |
| | ε [128, 512], rematched | −0.7% | 0.9780 | 0.847 | 1.41× / 1.95× | 0.93× / 1.48× | 40% |
| | learned [128, 512], rematched | +1.6% | 0.9803 | 0.869 | 1.21× / 1.38× | 0.94× / 1.31× | 0% |
| | learned [128, 512], equal quality | −6.5% | 0.9775 | 0.848 | 1.11× / 1.26× | 0.86× / 1.19× | 0% |
| bcp w8 | **fixed 256** | 989,072 | 0.9748 | 0.829 | 1.00× / 1.00× | 1.00× / 1.00× | |
| | ε [128, 512], transferred | +8.1% | 0.9792 | 0.865 | 1.65× / 1.95× | 1.13× / 1.76× | 61% |
| | ε [128, 512], rematched | +1.5% | 0.9771 | 0.846 | 1.60× / 1.95× | 1.06× / 1.65× | 56% |
| | ε [128, 512], equal quality | −17.6% | 0.9692 | 0.786 | 1.37× / 1.94× | 0.87× / 1.44× | 36% |
| | learned [128, 512], transferred | +18.5% | 0.9836 | 0.899 | 1.48× / 1.61× | 1.22× / 1.55× | 0% |
| | learned [128, 512], rematched | +2.2% | 0.9795 | 0.867 | 1.27× / 1.38× | 1.05× / 1.33× | 0% |
| | learned [128, 512], equal quality | −6.0% | 0.9766 | 0.846 | 1.16× / 1.26× | 0.97× / 1.21× | 0% |
| | learned [64, 320], rematched | +2.2% | 0.9783 | 0.861 | 1.19× / 1.24× | 1.05× / 1.24× | 91% |
| bcp w16 | **fixed 256** | 989,450 | 0.9710 | 0.803 | 1.00× / 1.00× | 1.00× / 1.00× | |
| | ε [128, 512], rematched | +1.4% | 0.9737 | 0.824 | 1.75× / 1.95× | 0.99× / 1.56× | 72% |
| | ε [128, 512], equal quality | −17.4% | 0.9647 | 0.760 | 1.57× / 1.94× | 0.81× / 1.31× | 52% |
| | learned [128, 512], rematched | +1.5% | 0.9755 | 0.836 | 1.32× / 1.38× | 0.98× / 1.27× | 0% |
| | learned [128, 512], equal quality | −6.6% | 0.9723 | 0.811 | 1.21× / 1.26× | 0.90× / 1.15× | 0% |
| | learned [64, 320], rematched | +1.1% | 0.9743 | 0.829 | 1.23× / 1.24× | 0.98× / 1.21× | 96% |

(Every row, all six files, the budget of nprobe 64 and absolute codes are in `results/t3/report.md` §C. "Rematched" is over the pooled sub-queries, so a single file is a few percent off the fixed mean. In absolute terms the fixed rule's round max is 1.03 to 1.09 M codes, about 2.3 to 2.4 ms of scan at 0.45 G codes/s; the ε-rule's round p95 is 2.13 to 2.18 M, about 4.8 ms; the learned [128, 512] rule's, rematched, is 1.51 to 1.54 M, about 3.4 ms. Provisional rate.)

What it shows:

- **Fixed nprobe is as flat as a round can be.** Its round max is 1.04× the mean work at any width: lists have a hard size limit, so every sub-query costs the same.
- **The ε-rule's round p95 is its cap, at every width**: 1.93 to 1.95× the fixed rule's, already at w = 4. At w = 8 more than half the rounds contain a sub-query that hits the cap, at w = 16 two thirds to three quarters. Its mean round max is 1.3 to 1.4× at w = 4 and 1.65 to 1.75× at w = 16.
- **The learned rule's round max is 1.2 to 1.3× at matched work** (p95 1.37×) and 1.1 to 1.2× at equal quality (p95 1.26×), and it does not grow much with width (w = 4 → 16: 1.21× → 1.32×), because its work distribution has no mass at the cap.
- **Tightening the cap bounds it.** Learned [64, 320] holds the round max at 1.23× by construction (nearly every round touches the cap, and the cap is 1.25 n).
- **On three workers the mean round is not slower, the tail is.** Makespan-3 mean is 0.84 to 1.05× at matched work and 0.78 to 0.97× at equal quality (the round's total work is what three workers feel), but its p95 is 1.2 to 1.3× for the learned rule and 1.5 to 1.65× for the ε-rule. Fixed work packs perfectly; uneven work does not.
- **The mean is not under control when the workload shifts.** Fitted on MS MARCO queries, the learned rule scans 7 to 9% more than fixed on the TREC RAG sub-queries and 17 to 18% more on BrowseComp-Plus; the ε-rule 1 to 8% more. Sub-queries written by a planner have flatter centroid scores (median required p 184 against 57), and an adaptive rule answers that with more work where a fixed rule answers it with lower recall. A capacity plan for an adaptive budget needs the workload's own queries.
- **The learned rule transfers its quality better.** With the knob that equals fixed 256 on dev, on BrowseComp-Plus it stays above fixed (w16: recall 0.9723 against 0.9710, Robustness 0.811 against 0.803) where the ε-rule falls below (0.9647, 0.760).
- **Difficulty is slightly clustered within a round.** Dealing the same sub-queries into random rounds gives a round max 5 to 7% *higher* for the learned rule and 7 to 16% higher for the ε-rule (bcp w8, learned, rematched: 1.41 M shuffled against 1.32 M real; the fixed rule: 1%). Real rounds are a little kinder than the independence assumption.

### Why the round max must rise, and what the comparison really is

For independent queries the mean round max against width (dev, matched mean work; ratio to fixed):

| budget 256 | w = 1 | w = 4 | w = 8 | w = 16 | w = 32 |
|---|---:|---:|---:|---:|---:|
| ε [128, 512] | 1.04× | 1.66× | 1.87× | 1.93× | 1.94× |
| learned [128, 512] | 1.03× | 1.45× | 1.55× | 1.58× | 1.60× |
| learned [128, 384] | 1.03× | 1.39× | 1.45× | 1.46× | 1.47× |
| learned [64, 320] | 1.02× | 1.22× | 1.23× | 1.24× | 1.24× |

An adaptive rule with the same mean as fixed must give some queries more than the mean, and a wide round almost surely contains one of them. So with a worker per sub-query, an adaptive rule's round costs what **fixed nprobe at its cap** costs. That is the fair comparison (dev):

| rule | codes, mean | routing recall | Robustness-0.95 | worst 1% | round max, w = 8 |
|---|---:|---:|---:|---:|---:|
| fixed 256 | 1,037,927 | 0.9696 | 0.829 | 0.529 | 1.10 M |
| learned [64, 320] at the budget of 256 | 1,049,217 | 0.9752 | 0.853 | 0.590 | 1.36 M |
| fixed 320 | 1,298,206 | 0.9762 | 0.859 | 0.591 | 1.37 M |
| learned [128, 384] at the budget of 256 | 1,062,428 | 0.9775 | 0.859 | 0.627 | 1.60 M |
| fixed 384 | 1,558,641 | 0.9808 | 0.883 | 0.631 | 1.64 M |
| learned [128, 512] at the budget of 256 | 1,067,612 | 0.9783 | 0.861 | 0.645 | 1.71 M |
| fixed 512 | 2,079,674 | 0.9870 | 0.919 | 0.714 | 2.17 M |

- **Learned [64, 320] is fixed nprobe 320 for 19% less mean work**: recall within 0.001, the same worst 1%, the same round max. With a looser cap the adaptive rule falls further behind the fixed rule at that cap (0.9783 against 0.9870 at 512) while saving more work (49%).
- So the learned budget is **a throughput feature, not a latency feature**. It never beats a fixed rule on the service time of a wide round at equal recall. What it does is deliver nearly the recall of fixed nprobe `p_cap` at the mean cost of a much smaller nprobe.

### Under load (a sketch, not a measurement)

Round latency under load is waiting plus service. An M/G/1 queue with service time proportional to codes scanned (Pollaczek–Khinchine, mean wait = λ E[S²] / (2 (1 − ρ))), arrival rate set so that the fixed rule runs at ρ = 0.5 or 0.8, dev queries:

| budget 256 | E[S] vs fixed | cv² of S | mean wait vs fixed, ρ 0.5 | ρ 0.8 |
|---|---:|---:|---:|---:|
| fixed 256 | 1.000 | 0.002 | 1.00× | 1.00× |
| ε [128, 512], matched work | 1.041 | 0.381 | 1.56× | 1.79× |
| learned [128, 512], matched work | 1.029 | 0.214 | 1.32× | 1.45× |
| learned [64, 320], matched work | 1.011 | 0.136 | 1.17× | 1.21× |
| ε [128, 512], equal quality | 0.854 | 0.437 | 0.91× | 0.66× |
| learned [128, 512], equal quality | 0.840 | 0.156 | 0.70× | 0.50× |
| learned [64, 320], equal quality | 0.849 | 0.242 | 0.78× | 0.56× |

- **At matched mean work an adaptive rule only adds variance, and waiting gets worse** (1.2 to 1.8×). Matched work is the right comparison for recall and the wrong operating point for latency.
- **At equal quality the 15 to 16% of work saved lowers ρ, and near saturation that dominates**: the wait halves at ρ = 0.8 for the learned rule. E3 measured round p95 going from about 20 ms to 48 to 76 ms between its 0.5 and 0.8 load points on the w = 8 rounds, so this is where the gain would be.
- At the budget of nprobe 64 there is no saving at equal quality and the same sketch says 1.2× worse; the learned budget is for the high-recall configuration.
- The real system has bursts of w sub-queries and several workers. `results/t3/report.md` §F has all rows; the Rust load test decides.

**Recommendation for the Rust half.** Run three points at equal QPS on the w = 8 and w = 16 rounds: fixed 256; learned [128, 512] at the equal-quality shift (−0.64 on dev routing recall; refit it on recall@50 from the engine); learned [64, 320] at its equal-quality shift (−0.26). Report round p95 and recall@50 / Robustness, at ρ 0.5 and 0.8. Expect the learned rule to lose at low load (service-dominated, round max 1.15 to 1.25×) and to win at high load (queueing-dominated).

## 9. What is not done

- No Rust: no `Budget::Learned`, no parity test, no end-to-end recall@50, no latency. Routing recall is the ceiling, not the result.
- One index build. The model must be retrained for any other build (other nlist, slack, or replication from T2: with a vector in two lists the list sizes and the routing recall curves both change). The three scripts take 80 s.
- Censoring is handled by training on the censored value, not by a censored-likelihood loss. With τ = 0.9 and 10% censored, the top decile of predictions is effectively "the cap".
- The model's monotonicity in the scores is not constrained, and it is not checked that a flatter score profile never lowers `p`.
- The equal-quality comparison matches routing recall, not recall@50. A query given fewer lists also puts fewer candidates through the 1-bit scan, so the k′ loss may differ between rules; B5 saw the same 1 to 2 points for fixed and ε.
- The sub-query workload was not used to fit anything. A deployment would calibrate the shift on a sample of its own traffic (no labels needed for matching work; labels needed for matching quality).

## 10. Questions an interviewer might ask

**Why decide the budget before the search, and not adapt during the scan?**
Three reasons. The cost is known before the first list is read: `p ≤ p_cap` lists of at most `L_max` codes, which is what makes the round's worst case a statement and not a hope. The scan stays a branch-free loop over a fixed list of lists; a stopping rule inside it (stop when the k-th candidate stops improving) needs a heap inspection per list and a tuned patience, and its signal comes from 1-bit scores, which are too noisy to tell "nothing better is coming". And the pre-search signal is free: the centroid scores are computed anyway. The price is that a pre-search rule cannot see what the lists contain; the oracle row shows how much that costs (43% of the scan).

**Why a quantile loss, and why τ = 0.9?**
The two errors are not symmetric. Predicting too many lists costs a little time; predicting too few costs recall on that query, and Robustness counts queries. A squared loss on log p predicts the conditional mean, which under-probes about half the queries with those features. The 0.9 quantile under-probes about one in ten. In practice the level is then reset by the shift, and τ between 0.5 and 0.9 gives the same curve at matched work; τ mostly decides how much of the range piles up at the cap.

**How do you avoid leakage?**
Four layers. The training queries are a split of MS MARCO train with no qid in common with the load pool or dev (asserted). Near-duplicates by embedding (cosine ≥ 0.98 in either dimension) of any dev, load-pool, DRG or sub-query vector are removed, 243 in all: disjoint ids did not mean disjoint questions. Every calibration (ε, shift) is fitted on label queries, the learned rule's on out-of-fold predictions, so no number on dev comes from a knob that saw dev; the one exception, equal quality, is two-fold within dev. And what remains is stated: the embedding model itself was trained on MS MARCO train queries, so the label queries are easier than dev (median required p 47 against 57), and the rules scan 3 to 4% more on dev than they were fitted to.

**The label is routing recall. Why not recall@50 of the whole pipeline?**
Routing recall at every p comes from one sort per query: 512 labels for the price of one. End-to-end recall needs a search per (query, p). Routing is also where the loss is (B5: 0.9696 routing, 0.9547 end to end at the default), and it does not depend on k′ or the tier-2 width, so the model survives changes to those.

**Your features hardly matter. Why keep a model at all?**
Fair. Two numbers, the best score and its gap to the 512th, carry most of it, and a 50-tree model on PLAN's features is as good. Against the ε-rule the learned rule's advantage is not accuracy but shape: equal recall with half the spread in work, a p99 at 1.6× instead of 1.95× the fixed rule's, and better transfer to the sub-query workload. If T3 has to be cut, the ε-rule with a tight cap is the fallback, as PLAN says.

**Does it help the tail?**
Not the service-time tail: a round's slowest sub-query gets slower, by 1.2 to 1.3× at matched work. It helps the mean, 16% fewer codes at equal quality at the default budget, which lowers utilisation, and under load most of round p95 is waiting. So it should help round p95 at high load and hurt at low load. That is a prediction from a queueing sketch; the measurement is the Rust half.

**What does the cap do?**
It is the round's worst case. With `p_cap = 1.25 n` the round max is 1.23× fixed and two thirds of the recall gain remains; with `2 n` the rule can spend twice the budget on one query and a wide round almost always contains such a query. A capped adaptive rule is best understood as fixed nprobe `p_cap` with a discount on the mean.

**Why does the model have to be retrained per index build?**
The label is defined by the partition (which lists hold the neighbours) and the features are scores against its centroids. Another nlist changes the scale of every feature: at 8,800 lists the 512th centroid is much closer to the best than at 2,200. The export carries the index fingerprint so that a model cannot be loaded against the wrong build.
