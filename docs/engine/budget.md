# `src/budget.rs` explained: the probe budget

Milestone B4 (the fixed and ε rules) and the seam for T3 (the learned rule). Spec: [PLAN.md](../../PLAN.md) §2.5 step 2. Where it sits in the query: [search.md](search.md) §3–4.

The numbers below are from `cargo run --release --bin bench -- data/dbpedia100k ivfs 100 256 1.2`. Recall and work are deterministic.

## 1. What the budget decides

Routing scores all centroids and sorts the best few. The budget answers one question: **how many of those lists does this query scan?**

- Scan time is proportional to codes scanned, so the budget *is* the query's cost.
- Its spread across queries is the spread of service time. Under fan-out, a round waits for its slowest sub-query, so that spread goes straight into round latency.
- Lists have a hard size limit `L_max` (balanced IVF, [ivf.md](ivf.md)), so "number of lists" converts to "at most this many codes".

## 2. The two rules that exist

```rust
pub enum Budget {
    Fixed(usize),
    Epsilon { eps: f32, p_min: usize, p_cap: usize },
}
```

**`Fixed(nprobe)`**: always the best `nprobe` lists (clamped to `1..=nlist`; `probes` itself clamps to the scores it is given, so it is right for any slice).

- Every query scans nearly the same number of codes: on dbpedia-100k the p99/p50 ratio of codes scanned is 1.05 to 1.17.
- But an easy query (one cluster clearly the best) pays for lists it does not need, and a hard one (several clusters about equally good) gets no more than the rest.

**`Epsilon { eps, p_min, p_cap }`** (an additive inner-product variant of SPANN's rule; SPANN's own is multiplicative on distance, `dist ≤ (1 + ε)·dist_best`): scan list `j`, best first, while

```text
s_j ≥ s_1 − ε          s_j = ⟨q, centroid_j⟩, s_1 the best
```

then clamp the count to `[p_min, p_cap]`.

- ε is in centroid-score units. Queries and centroids are unit vectors, so scores are cosines.
- A query inside one cluster has one high score and then a gap: few lists pass. A query between clusters has many near-equal scores: many pass.
- The scores are sorted, so the lists that pass are a prefix and counting them is one `take_while`.

```rust
let floor = best[0] - eps;
let within = best.iter().take_while(|&&s| s >= floor).count();
within.max(p_min).max(1).min(best.len())
```

Edge cases, all tested:

- `eps = 0` scans the lists that tie the best one (usually one).
- A negative or NaN `eps` matches nothing, so the answer is `p_min`.
- `p_min > p_cap`: the cap wins (`max` first, then `min`).
- `p_min = 0` is raised to 1; `p_cap` beyond `nlist` is lowered to `nlist`.

## 3. The cap is hard

`budget.cap(nlist)` is the most lists the rule can return: `nprobe` for `Fixed`, `p_cap` for `Epsilon`. Three things follow from it.

1. Routing selects and sorts exactly `cap` centroids, no more ([search.md](search.md) §3).
2. `probes` only ever sees those `cap` scores, so it cannot return more.
3. A query scans at most `cap · L_max` codes, whatever its vector looks like.

An adaptive rule without a cap does not remove the tail. It moves it from "this query got poor recall" to "this query scanned the whole index".

## 4. The seam for the learned rule (T3)

PLAN's third rule is `p = clamp(f(features), p_min, p_cap)` with a small gradient-boosted model. Its main features are the top centroid scores and the gaps between them. `Budget::probes(&self, best: &[f32]) -> usize` already receives exactly that slice (the sorted scores of the `cap` best lists) and returns a count. A `Learned` variant is one more `match` arm; routing, the scan and the scratch do not change. It is not written, and there is deliberately no placeholder variant that would panic if selected.

## 5. Fixed vs ε-rule at (approximately) matched mean work

6-bit residual tier 2, k′ = 500. Two clamp settings: **capped** = `p_min = nprobe/2`, `p_cap = 2·nprobe`; **free** = `p_min = 1`, `p_cap = nlist`.

**ε is fitted on one half of the queries and every row is measured on the other half.**

- *Fit*: on the 500 even-numbered queries, for each fixed `nprobe`, ε is the smallest value whose mean codes scanned reaches the fixed budget's. Bisection on the routing alone: mean codes is a non-decreasing step function of ε and needs only the sorted centroid scores and the list lengths.
- *Evaluate*: fixed and ε rules run through the pipeline on the 500 odd-numbered queries.
- Out of sample the work no longer matches exactly: the ε rows scan **1.5–3.8% (capped) and 2.1–7.6% (free) more codes** than the fixed row they are compared with. So the comparison leans slightly towards ε. For scale: going from nprobe 32 to 48 is 49% more codes for 1.0 point of recall, so 3% more work is worth roughly 0.06 points there (0.3 points at the budget of nprobe 8).

| budget | ε (fitted) | mean lists | mean codes | codes p50 | codes p99 | p99/p50 | recall@50 | robust. 0.9 | worst 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed 8 | | 8.00 | 8,283 | 8,239 | 9,504 | 1.15 | 0.8289 | 0.404 | 0.316 |
| ε capped [4, 16] | 0.1237 | 8.27 | 8,549 | 7,076 | 18,430 | 2.60 | 0.8452 | 0.402 | 0.436 |
| ε free [1, 100] | 0.1230 | 8.58 | 8,872 | 6,914 | 38,460 | 5.56 | 0.8413 | 0.374 | 0.408 |
| fixed 16 | | 16.00 | 16,379 | 16,142 | 18,956 | 1.17 | 0.9087 | 0.710 | 0.532 |
| ε capped [8, 32] | 0.1736 | 16.63 | 17,003 | 15,234 | 34,146 | 2.24 | 0.9202 | 0.776 | 0.608 |
| ε free [1, 100] | 0.1737 | 17.26 | 17,619 | 15,234 | 62,733 | 4.12 | 0.9171 | 0.770 | 0.560 |
| fixed 32 | | 32.00 | 32,181 | 31,932 | 35,952 | 1.13 | 0.9494 | 0.932 | 0.724 |
| ε capped [16, 64] | 0.2346 | 32.86 | 33,082 | 30,061 | 65,324 | 2.17 | 0.9541 | 0.956 | 0.812 |
| ε free [1, 100] | 0.2365 | 33.25 | 33,470 | 30,304 | 89,523 | 2.95 | 0.9527 | 0.954 | 0.764 |
| fixed 48 | | 48.00 | 47,873 | 47,888 | 51,614 | 1.08 | 0.9595 | 0.964 | 0.800 |
| ε capped [24, 96] | 0.2797 | 48.97 | 49,007 | 44,722 | 95,632 | 2.14 | 0.9618 | 0.980 | 0.852 |
| ε free [1, 100] | 0.2843 | 49.16 | 49,206 | 47,011 | 97,812 | 2.08 | 0.9616 | 0.982 | 0.852 |
| fixed 64 | | 64.00 | 63,760 | 63,912 | 67,396 | 1.05 | 0.9625 | 0.984 | 0.844 |
| ε capped [32, 100] | 0.3253 | 64.83 | 64,706 | 65,561 | 99,000 | 1.51 | 0.9635 | 0.984 | 0.856 |
| ε free [1, 100] | 0.3291 | 65.15 | 65,068 | 67,174 | 99,000 | 1.47 | 0.9635 | 0.988 | 0.856 |

Robust. 0.9 = share of queries with recall@50 ≥ 0.9. Worst 1% = mean recall@50 of the 5 worst of the 500 queries, so it is a noisy number.

What it shows:

- **The capped ε-rule has higher recall at every budget**: +1.6 points at the budget of nprobe 8, +1.2 at 16, +0.5 at 32, +0.2 at 48, +0.1 at 64, for 1.5–3.8% more work. The gain shrinks as the budget grows, because routing matters less once most relevant lists are scanned anyway.
- **It helps the weak queries most.** Worst-1% recall rises by 12, 8, 9, 5 and 1 points. At the budget of nprobe 32 the capped rule is above B4's 0.95 line (0.9541) where fixed nprobe 32 is just below (0.9494).
- **Robustness-0.9 improves at the middle budgets and not at the ends.** 0.710 → 0.776 at 16, 0.932 → 0.956 at 32, 0.964 → 0.980 at 48; unchanged at 64 (0.984).
- **At the smallest budget it gets worse.** At the budget of nprobe 8 the capped rule lowers Robustness-0.9 (0.402 against 0.404 here; 0.412 against 0.426 when fitted and measured on all 1,000 queries) and the free rule lowers it further (0.374; 0.380 in-sample), even though both raise mean recall. With a mean of 8 lists, giving the easy-looking queries only 4 (or 1) pushes some of them below 0.9. `p_min` is doing real work and needs tuning.
- **The price is flat work.** Fixed nprobe keeps codes p99/p50 at 1.05–1.17. The capped rule is at 1.5–2.6: its p99 query scans about twice the fixed budget (that is what `p_cap = 2·nprobe` allows), and its median query scans 6–15% less (except at the budget of nprobe 64, where the cap is the whole index).
- **The cap matters at small budgets only.** At the budgets of nprobe 8, 16 and 32 the free rule has a much worse tail (p99/p50 of 5.6, 4.1 and 3.0 against 2.6, 2.2 and 2.2; at nprobe 8 its p99 query scans 38,460 codes, more than four times the mean), does more work, and still has lower recall than the capped rule. At 48 and 64 the two are the same within noise, and the free rule's p99/p50 is marginally *lower* (2.08 against 2.14, 1.47 against 1.51): there `2·nprobe` is 96 and 100 of 100 lists, so the cap hardly binds.

What it does not show: whether the trade is good **under load**. Recall at matched *mean* work says nothing about round latency, where a 2× p99 in codes scanned is a 2× p99 in service time for that sub-query. That comparison (round p95 at equal QPS, fixed vs ε vs learned, each capped) is T3's experiment, with the load generator. It also says nothing about another dataset: ε is in score units and will have to be refitted per index.

## 6. Tests

- `fixed_is_nprobe_clamped_to_the_index`: Fixed reproduces the old `Ivf::route` clamp (0 → 1, beyond nlist → nlist), also when `probes` is handed more scores than `nprobe`. In `search.rs`, `fixed_budget_probes_the_lists_ivf_route_returns` checks the pipeline end to end against `Ivf::route`.
- `epsilon_counts_the_lists_within_eps_of_the_best`, `epsilon_ties_with_the_best_are_all_probed_at_eps_zero`: hand-computed cases, inclusive boundary.
- `epsilon_is_clamped_to_p_min_and_p_cap`: the clamps and the degenerate parameters.
- `epsilon_is_monotone_and_capped` (property test): a larger ε never probes fewer lists; the answer is within the clamps; and it equals the definition.
- `epsilon_degenerates_to_fixed` (property test): ε beyond every gap equals `Fixed(p_cap)`; `p_min = p_cap` equals `Fixed` whatever ε is.
- In `search.rs`, `epsilon_budget_scans_a_prefix_bounded_by_the_cap`: in the pipeline, the probed lists are the right prefix, the count is monotone in ε, and codes scanned never exceed `p_cap · L_max`.

## 7. Questions an interviewer might ask

**Why not always use a fixed nprobe? It is simple and its cost is flat.**
It is the baseline for exactly that reason, and with balanced lists its codes p99/p50 is already about 1.1. Its weakness is that it spends the same on a query in the middle of a cluster as on one between five clusters. At about the same mean work (3% more, out of sample) the capped ε-rule gets 0.5 points more recall@50 and 9 points more on the worst 1% of queries (at the budget of nprobe 32).

**Why does ε make sense as a rule?**
The centroid score is the only cheap signal of how relevant a list is. If the second-best centroid scores almost as high as the best, the query's neighbours are plausibly split between the two lists. If it is far behind, they probably are not.

**How do you compare two budget rules fairly?**
At matched mean codes scanned: tune ε until the ε-rule does the same average work as the fixed rule, then compare recall, robustness and the work distribution. And fit ε on different queries from the ones you report on, or the rule is being scored on its own training set. Comparing at "the same parameter" is meaningless since the parameters are different things.

**How did you find the matching ε?**
Bisection. Mean codes scanned is a non-decreasing step function of ε, and it can be computed from the routing alone (sorted centroid scores and list lengths), without scanning anything.

**What does the cap cost?**
Nothing in recall at the budgets tested: the capped rule's recall is equal to or better than the uncapped one's, with less work. In the tail it matters at small budgets (codes p99/p50 of 2.2–2.6 instead of 3.0–5.6) and not at large ones, where `2·nprobe` is close to the whole index anyway.

**What goes wrong with an adaptive budget under load?**
Service time stops being uniform. A sub-query that scans twice the codes holds its worker twice as long, and a fan-out round waits for its slowest member. Better mean recall per unit of work can still mean a worse round p95. That is why the cap exists and why the final comparison is done with the load generator.

**What would the learned rule add?**
More features than "gap to the best": the shape of the top-16 scores, an entropy over the top-64, the query's prefix-norm ratio; and a quantile loss, so it can be trained to under-probe rarely rather than to be right on average. Same input and output as the ε-rule, so it slots into `Budget::probes`.
