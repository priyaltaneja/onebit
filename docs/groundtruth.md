# Ground truth and relevance evaluation (milestone 5b)

This covers `scripts/gt.py` (exact top-100 by inner product), `scripts/gt_check.py`
(its cross-checks), `scripts/eval_run.py` (nDCG, MRR, recall, paired tests) and
`scripts/test_eval_run.py`. PLAN.md §1 says what the numbers are for; §3 is the
ground-truth plan. Small summaries with every number quoted here are in
`results/gt/`. The ground truth itself is under `data/msmarco/gt/`, which is
gitignored: it is derived from MS MARCO and is not published.

## How to run

```
sh scripts/gt_all.sh            # everything below, in order; safe to rerun
sh scripts/gt_all.sh --wait     # same, but first wait for the base embedding to finish
```

which is:

```
uv run scripts/gt.py --dim 768 --sets dev,dl19,dl20,label
uv run scripts/gt.py --dim 256 --sets dev,dl19,dl20,label,load
uv run scripts/gt_check.py final        # shards vs final file, tie statistics
uv run scripts/eval_run.py baselines    # exact runs, their metrics, the ceiling, the decision rule
uv run scripts/gt.py --dim 256 --sets subq,drg
```

and the checks, which need only a subset of the base:

```
uv run scripts/gt.py --dim 256 --sets dev,dl19,dl20 --rows 1000000 --tag sub1m
uv run scripts/gt.py --dim 768 --sets dev,dl19,dl20 --rows 1000000 --tag sub1m
uv run scripts/gt_check.py f64  --dim 256 --rows 1000000 --tag sub1m      # and --dim 768
uv run scripts/gt.py --dim 256 --sets dev --rows 200000 --nq 200 --tag sub200k
uv run scripts/gt_check.py rust --dim 256 --rows 200000 --tag sub200k     # and --dim 768
uv run scripts/gt_check.py noise --rows 3000000
uv run scripts/test_eval_run.py
```

## Files

Under `data/msmarco/gt/`, for `<set>` in `dev`, `dl19`, `dl20`, `label`
(768-d and 256-d) and `load`, `drg`, `subq` (256-d only):

| File | Layout |
|---|---|
| `<set>.d<dim>.top100.ivecs` | one row per query, in the query file's row order: int32 `100`, then 100 int32 base row ids, best first. Row id = pid for this collection |
| `<set>.d<dim>.top100.fvecs` | the same shape; the f32 inner products, parallel to the ids |
| `<set>.d<dim>.top100.json` | provenance: query file and its SHA-1, base, numpy and BLAS, FLOPs, seconds |
| `runs/exact<dim>.<set>.tsv` | the exact runs for dev, dl19, dl20: `qid \t rank \t pid \t score` |
| `sub1m/`, `sub200k/` | subset runs used by the checks; not ground truth for anything else |

Query row order is `data/msmarco/emb/queries/<set>.ids` (docs/data.md) and, for
`drg` and `subq`, the line order of `data/workloads/<set>/queries.txt`
(docs/workloads.md).

## Method

One sequential pass over the base serves every query set of one dimension.

1. Read 262,144 base rows from the f16 file through `np.memmap` and convert
   them to f32 (0.8 GB at 768-d). The 13.6 GB file is never loaded whole.
2. For each block of 1,024 queries (8 blocks in parallel threads) and each
   tile of 4,096 base rows, compute `S = Q @ B.T` with numpy, which calls
   `sgemm` from Apple Accelerate (`np.show_config()` reports `accelerate`;
   numpy 2.5.5 from PyPI). A tile's scores are 16 MB and stay in cache.
3. Select candidates with a threshold instead of a sort. Each query carries
   its current 100th-best score. A row max over the tile finds the queries
   with any score at or above their threshold; only those rows are compared
   element-wise. After a few hundred thousand base rows almost no query has
   a candidate in a given tile, so selection costs less than the multiply. A
   full comparison of every score against its threshold cost five times the
   multiply at 256-d, and `argpartition` more.
4. Merge the candidates into the running top-100 with one `lexsort` per
   query block, keyed by (score descending, id ascending).

**Ties.** The comparison in step 3 is `>=`, so every score equal to the current
100th is kept as a candidate, and the merge then orders by id. The result is
the top-100 under (score desc, id asc) regardless of block and tile
boundaries, which is the rule of the Rust `TopK`. The threshold can be stale
within a block; it only ever rises, so a stale one selects too many candidates
and never drops one. `test_eval_run.py` checks the merge against a full sort on
data that is mostly exact ties, fed in random order.

Exact ties are real in this data, not a corner case: see "Noise and the tie
tolerance" below.

**Resuming.** The state (ids, scores, rows done) is checkpointed every two
minutes to `gt/.ckpt.d<dim>.<key>.npz` and at the end of the available base.
A rerun of the same command carries on from the saved row. The checkpoint is
per base block, not per query block, because all queries advance together.
The base can be the final `base<dim>.f16` or the finished shards, and may
change between runs: the checkpoint stores a SHA-1 of the first and the last
1,000 rows folded in, and a resume refuses to continue if the new source's
bytes differ. This is how the full ground truth was computed: most rows from
shards while the embedding run was still going, the rest from the final file.
A test run stopped at row 350,000 and resumed from a different source gave
byte-identical ids and scores to an uninterrupted run.

## Precision

- **Truth is computed on the f16-stored vectors.** Queries and base are IEEE
  binary16 on disk. The engine reads the same files, so these are the vectors
  it sees, and this truth is exact for them. It is not the truth of the
  original f32 model outputs, which were not kept.
- **Arithmetic is f32.** Every f16 value is exactly representable in f32, so
  the conversion loses nothing. The f32 dot products differ from f64 ones on
  the same vectors by at most 9e-7 (768-d) and 5e-7 (256-d) over 20M pairs,
  mean 4e-8.
- **Stored rows are not exactly unit length** (norms 0.99976 to 1.00024). The
  truth is inner product on the vectors as stored, with no re-normalisation,
  again because that is what the engine scores.
- **Effect of f16 storage.** Rounding a unit vector to f16 moves a score by
  1.2e-5 standard deviation at 768-d and 1.8e-5 at 256-d (components are
  larger at 256-d, so the f16 step is too). Measured over 20M pairs:

  | | mean | p99 | p99.9 | max |
  |---|---|---|---|---|
  | 768-d, abs score change from f16 rounding | 9.6e-6 | 3.1e-5 | 4.0e-5 | 7.0e-5 |
  | 256-d | 1.5e-5 | 4.8e-5 | 6.2e-5 | 1.1e-4 |

  The pre-rounding vectors are gone, so this is measured on generic unit
  vectors with the same component sizes (a stored vector plus 5% of another,
  re-normalised in f64, then rounded). `results/gt/noise.json`.
- Upstream of storage, fp16 inference on MPS moved scores by up to 3.9e-4
  against fp32 on CPU in the 50-query spot check (docs/data.md). That noise is
  baked into the stored vectors; nothing here can see it or undo it.

## Noise and the tie tolerance

PLAN §1 scores recall "with a small tie tolerance, because MS MARCO has
near-duplicate passages". What the data shows:

- **The collection has no byte-identical passages** (checked on the first 6.4M).
- **It has twins**: passages equal after lower-casing and collapsing
  whitespace, 602 pairs in the first 3M rows. The model's tokenizer is uncased
  and splits on whitespace, so twins are the same token ids. All 602 pairs have
  **bitwise identical** stored vectors at both dimensions (twins have the same
  length and neighbouring pids, so the length-sorted batching puts them in the
  same batch with the same padding). So exact score ties exist for every query
  that retrieves a twin, and the id rule decides which one is "in" the top-k.
- Beyond twins there are near-duplicates whose scores differ by less than the
  f16 rounding noise above. Which of them ranks 50th and which 51st is decided
  by rounding, not by the model.

**Definition.** With `s_k` the exact k-th score for a query and τ the
tolerance, a retrieved id is a hit if its exact score is `>= s_k − τ`. Tolerant
recall@k is hits / k over the first k retrieved ids. Strict recall@k is
`|retrieved[:k] ∩ truth[:k]| / k`. Both are always reported.

**τ = 1e-4.** That is the largest f16 storage error seen on a single score at
256-d (1.1e-4 in 20M pairs; p99.9 is 6e-5) and 4 to 6 standard deviations of
the error on a gap between two scores (√2 × 1.2e-5 to 1.8e-5). A passage that
misses the top-k by less than that is not distinguishable from one that made
it, given how the vectors are stored. It is far below any gap that changes a
relevance metric. τ = 0 still accepts exact ties and nothing else.

**Why the scores file exists.** The exact score of a retrieved id is read from
`.fvecs` when the id is in the stored top-100. An id outside the top-100 has an
exact score ≤ `s_100`, so it is a certain miss whenever `s_100 < s_k − τ`. Only
when the tie group at rank k runs past rank 100 is the stored truth not
enough; `eval_run.py recall` then rescores those ids from the base file, or,
if the base is absent, counts them as misses and reports how many queries were
affected.

**How much it matters** (full ground truth, `results/gt/final_checks.json`):

| Truth | Queries | Gap between ranks 50 and 51 under 1e-4 | Exact tie at 50/51 | Rank 100 within 1e-4 of rank 50 |
|---|---|---|---|---|
| dev 768-d | 6,980 | 14.5% | 0.24% | 0 |
| dev 256-d | 6,980 | 15.4% | 0.24% | 0 |
| label 768-d / 256-d | 20,000 | 16.2% / 16.8% | 0.35% / 0.35% | 0 |
| load 256-d | 100,000 | 16.8% | 0.35% | 0 |
| drg 256-d | 246,812 | 22.1% | 0.14% | 0 |
| subq 256-d | 18,174 | 29.2% | 0.13% | 0 |

- About one query in six has its 50th and 51st neighbours closer than τ. The
  mean gap between adjacent ranks near 50 is about 1e-3, so this is mostly
  ordinary crowding, not duplicates. For each such query the tolerance can
  forgive one or two ids, so the effect on mean recall@50 is about +0.001
  (0.8772 strict to 0.8785 tolerant for the 256-d ceiling on dev, with 446 of
  6,980 queries changed).
- Exact ties at the 50/51 boundary (twins) occur for 0.1% to 0.35% of queries.
- At k = 50 the tie group never reaches rank 100, so the stored top-100 always
  decides tolerant recall@50 and no rescoring is needed. At k = 100 it always
  needs the base file: 922 hits on dev were found by rescoring.

## Cross-checks

`gt.py` was compared with two independent implementations. A differing id is
excused only if its reference score is within 1e-6 of the reference 100th
score (a swap between near-ties); anything else fails the check.

| Check | Subset | Queries with identical id sets | Mean set overlap | Ids differing, near-tied / not | Identical ordered lists |
|---|---|---|---|---|---|
| numpy float64, full stable sort, 256-d | first 1M rows, 200 dev queries | 200 / 200 | 1.00000 | 0 / 0 | 99.5% |
| numpy float64, full stable sort, 768-d | first 1M rows, 200 dev queries | 200 / 200 | 1.00000 | 0 / 0 | 97.0% |
| Rust `flat::search_batch` (`target/release/gt`), 256-d | first 200k rows, 200 dev queries | 200 / 200 | 1.00000 | 0 / 0 | 99.5% |
| Rust `flat::search_batch`, 768-d | first 200k rows, 200 dev queries | 200 / 200 | 1.00000 | 0 / 0 | 97.5% |

- The float64 reference uses no thresholds, no tiles and no f32 BLAS: it
  builds the whole 200 × 1M score matrix and sorts it.
- The Rust reference is a scalar loop with its own heap, run on an fvecs
  export of the same rows. No Rust code was changed.
- The id sets agree for every query. The ordered lists differ for a few
  queries where two neighbours' scores differ by under 1e-6 and f32 rounding
  orders them differently from f64 (or from Rust's summation order). Largest
  f32-vs-f64 score difference: 6e-7 at 256-d, 1.2e-6 at 768-d.
- `results/gt/crosscheck.{f64,rust}.dev.d{256,768}.json`.

**On the full ground truth.**

- 20 queries each of dev 768-d, dev 256-d, load 256-d and drg 256-d were
  recomputed in float64 against all 8,841,823 rows: 80 of 80 ordered lists
  identical (`crosscheck.f64.*.full.json`).
- The pass read shards for the first rows and the final file for the rest, so
  `gt_check.py final` compared 200 random 1,000-row windows of
  `shards_backup/` with `base768.f16` and `base256.f16`: all bytes equal.
- Every checked row of ids is duplicate-free and every score row is sorted.
- Exact 768-d search reproduces the model card's dev numbers to within 2e-4
  (see "Exact baselines"), which checks the whole chain: prefix, pooling,
  pid mapping, search and the metric code.

## Cost

FLOPs are counted as 2 × base rows × queries × dim (one multiply and one add
per element). "GFLOP/s effective" divides that by wall time, so it includes
reading, the f16 conversion, selection and merging.

| Pass | Queries | FLOPs | Measured wall time | Effective rate |
|---|---|---|---|---|
| 768-d: dev, dl19, dl20, label | 27,077 | 3.68e14 | 18.9 min | 323 GFLOP/s |
| 256-d: dev, dl19, dl20, label, load | 127,077 | 5.75e14 | 24.0 min | 399 GFLOP/s |
| 256-d: subq, drg | 264,986 | 1.20e15 | 42.3 min | 473 GFLOP/s |
| Total | | 2.14e15 | 85 min | |

Per set, pro rata by query count (each pass serves its sets together):

| Set | 768-d | 256-d |
|---|---|---|
| dev (6,980) | 4.9 min | 1.3 min |
| dl19 (43) / dl20 (54) | 2 s / 2 s | 0.5 s / 0.6 s |
| label (20,000) | 14.0 min | 3.8 min |
| load (100,000) | not computed | 18.9 min |
| subq (18,174) | not computed | 2.9 min |
| drg (246,812) | not computed | 39.4 min |

**These times are with the machine shared.** The passes ran at `nice 15`
beside the base embedding job (and each other's checks), which is why they are
slow. With the machine idle, the same code measured **1,606 GFLOP/s at 768-d**
(20,000 queries × 1.5M rows) and **1,075 GFLOP/s at 256-d** (100,000 queries ×
1.5M rows), start-up blocks included. A rerun from scratch on an idle M5 should
therefore take about 4 min (768-d), 9 min (256-d MS MARCO sets) and 19 min
(256-d drg + subq): roughly half an hour in all. The first block of a pass is
the slowest, because thresholds are still loose and many candidates are merged.

768-d truth for the 100k load pool, drg and subq was not computed: PLAN §3
asks for 256-d there. It would cost 5.0e15 FLOPs, about 50 min idle
(`uv run scripts/gt.py --dim 768 --sets load,subq,drg`).

Memory: the resident set peaked at about 1.8 GB (one f32 base block, the
queries, the running top-100 and eight 16 MB tiles).

## Metric definitions (`eval_run.py`)

**Run formats.** Either a TSV, `qid \t rank \t pid \t score` (rank from 1; the
score is optional and ignored, the rank is what is scored), or an `.ivecs` of
pids with `--qids FILE`, one qid per line in row order. A run is evaluated in
its own rank order. (`trec_eval` re-sorts by score and breaks ties by docid
descending, so a run with tied scores can score differently there.)

| Metric | Definition |
|---|---|
| nDCG@10 | `trec_eval` `ndcg_cut.10`: gain = the qrel grade (negative grades count as 0), discount `1 / log2(rank + 1)`, ideal DCG from the query's judged grades sorted descending. Unjudged passages have gain 0 |
| MRR@10 | 1 / rank of the first relevant passage in the top 10, else 0. On dev-small relevant = rel ≥ 1, which is the official MS MARCO definition |
| recall@100, @1000 | relevant passages in the top k / all relevant passages for the query. @1000 is reported only if the run is that deep |
| Binary relevance | rel ≥ 1 for binary qrels (dev); rel ≥ 2 for graded qrels (TREC DL), the TREC convention. Override with `--min-rel`. nDCG always uses the grades |
| Averaging | over every query in the qrels. A query missing from the run scores 0 and is counted in the output, as in the official MS MARCO evaluator and `trec_eval -c` |

**Paired comparison** (`compare`, and inside `baselines`): per-query deltas
b − a over the same queries;

- a percentile **bootstrap 95% CI** of the mean delta, resampling queries
  10,000 times (seed 0);
- a two-sided **paired randomisation test** of mean delta = 0: the sign of
  each query's delta is flipped at random 100,000 times, and
  p = (count of |mean| ≥ |observed| + 1) / (100,000 + 1). Checked against
  full enumeration of the 2^8 sign patterns on an 8-query example.

On the 43 and 54 TREC DL queries the two can disagree at the margin (a CI that
just excludes 0 with p just above 0.05), because few queries have a non-zero
delta. Treat those sets as PLAN §1 says: small, CI about ±0.04.

**Recall vs exact truth** (`recall`): strict and tolerant recall@k as defined
above, plus Robustness-0.9@k (share of queries with recall ≥ 0.9) and the mean
recall of the worst 1% of queries, for both.

**Verification against `trec_eval`.** `test_eval_run.py` compares every metric
with `pytrec_eval` (the `trec_eval` C code; `pytrec-eval-terrier` 0.5.x
installs through uv) on four random graded and binary cases, including
negative grades and depth 1000, and on real qrels with a real exact run for
dev, dl19 and dl20. The means agree exactly:
the largest absolute difference in any mean was 0.0 at double precision
(`results/gt/metric_verification.json`). All 15 tests pass.

## Exact baselines

From the full ground truth (`results/gt/baselines.json`, `baselines.txt`;
run files in `data/msmarco/gt/runs/`). Exact 768-d float is the headline
reference of PLAN §1. Exact 256-d is the ceiling row: the best any engine that
ranks by the 256-d vector can do.

| Set | Run | nDCG@10 | MRR@10 | recall@100 (qrels) |
|---|---|---|---|---|
| dev-small (6,980) | exact 768-d | 0.4202 | 0.3545 | 0.8986 |
| | exact 256-d | 0.4125 | 0.3468 | 0.8942 |
| TREC DL'19 (43) | exact 768-d | 0.7431 | 0.8605 | 0.6475 |
| | exact 256-d | 0.7330 | 0.8391 | 0.6451 |
| TREC DL'20 (54) | exact 768-d | 0.7212 | 0.8715 | 0.7430 |
| | exact 256-d | 0.7255 | 0.8495 | 0.7410 |

MRR and recall use rel ≥ 1 on dev and rel ≥ 2 on TREC DL.

**Paired delta, exact 256-d minus exact 768-d:**

| Set | Metric | Mean delta | Bootstrap 95% CI | Randomisation p | Better / worse / equal |
|---|---|---|---|---|---|
| dev | nDCG@10 | −0.0077 | [−0.0103, −0.0051] | 1e-5 (the floor at 100,000 samples) | 728 / 1,072 / 5,180 |
| dev | MRR@10 | −0.0077 | [−0.0108, −0.0047] | 1e-5 | 713 / 1,048 / 5,219 |
| dl19 | nDCG@10 | −0.0102 | [−0.0229, +0.0016] | 0.11 | 13 / 21 / 9 |
| dl19 | MRR@10 | −0.0213 | [−0.0581, 0.0000] | 0.25 | 0 / 3 / 40 |
| dl20 | nDCG@10 | +0.0043 | [−0.0102, +0.0173] | 0.57 | 26 / 20 / 8 |
| dl20 | MRR@10 | −0.0220 | [−0.0590, +0.0021] | 0.50 | 2 / 2 / 50 |

Truncating to 256-d costs 0.008 nDCG@10 and 0.008 MRR@10 on dev-small, a real
but small loss (about 2% relative). The TREC DL sets cannot resolve a
difference of that size.

**The ceiling: recall of exact 256-d against exact 768-d truth** (τ = 1e-4):

| Set | k | Strict | Tolerant | Robustness-0.9 (tolerant) | Worst 1% (tolerant) |
|---|---|---|---|---|---|
| dev | 10 | 0.8772 | 0.8789 | 0.679 | 0.509 |
| dev | **50** | 0.8772 | **0.8785** | 0.523 | 0.599 |
| dev | 100 | 0.8721 | 0.8734 | 0.460 | 0.604 |
| dl19 | 50 | 0.8809 | 0.8819 | 0.628 | 0.700 |
| dl20 | 50 | 0.8900 | 0.8907 | 0.537 | 0.720 |

**Decision rule (PLAN §1).** The 256-d ceiling's recall@50 against 768-d truth
is **0.8785** on dev-small (0.8772 strict), above the 0.85 line, so **tier 2
stays on the 256-d vector**. The margin is 0.03, and three things follow:

- System recall@50 against 768-d truth cannot exceed 0.88 while the final
  ranking uses 256-d scores. Print it next to this row, as PLAN says.
- Per query the ceiling is uneven: only 52% of dev queries reach 0.9, and the
  worst 1% average 0.60. "Robustness-0.9@50 vs 768-d" is capped at 0.52.
- On the first 1M base rows alone the same number was 0.855. A subset is not
  a guide to the full-collection value here.

**Sanity check against the model card.** The Hugging Face card of
`Snowflake/snowflake-arctic-embed-m-v1.5` reports, for "MTEB MSMARCO" (split
dev, the same 6,980 queries and 8.84M passages, 768-d float):

| Metric | Model card | Exact 768-d here | Difference |
|---|---|---|---|
| MRR@10 | 0.3547 | 0.3545 | −0.0002 |
| nDCG@10 | 0.4203 | 0.4202 | −0.0001 |
| recall@100 | 0.8988 | 0.8986 | −0.0001 |

No discrepancy. The remaining 1e-4 to 2e-4 is the size expected from fp16
inference and f16 storage. The card also says 256-d keeps 99% of the MTEB
retrieval score (54.2 vs 55.14 averaged over tasks); here 256-d keeps 98.2% of
dev nDCG@10.

## Not done

- 768-d truth for load, drg and subq (not in the plan; command above).
- `subq` was regenerated by the full decomposition run (docs/workloads.md):
  it now has 28,273 rows in a new order, and its truth was recomputed with
  `uv run scripts/gt.py --dim 256 --sets subq --force` (3.1 min with the CPU
  shared, 685 GFLOP/s). The `subq` rows of the tables above (18,174 queries,
  tie statistics, timing) and of `results/gt/final_checks.json` describe the
  earlier file and have not been redone. `gt.py` records the query file's
  SHA-1 only inside the JSON, so any later regeneration needs `--force` again.
- The Rust cross-check used the `gt` binary already in `target/release`
  (built 2026-12-11 00:47); it was not rebuilt, because `src/` was being
  edited by another task.
