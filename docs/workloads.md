# Agent workloads (E2): sources, calibration, overlap

This explains the files under `data/workloads/` and the scripts that make them:
`fetch_workloads.py`, `drg.py`, `embed_queries.py`, `knn_workload.py`,
`decompose.py`, `overlap.py` and `workload_manifest.py`. PLAN.md §4.1 is the
spec. Summaries with every number quoted here are in `results/workloads/`.

The one-line version: **real agent traces give the round counts, think times
and repetition; they do not give width. Width comes from two labelled
constructions (LLM-decomposed questions and kNN clusters), each with a shuffled
control, and one statistic, probed-list overlap, says how much each source
would let an engine share work inside a round.**

Status on 2026-12-11: all four sources are built. The decomposition ran in
full (§5), overlap is measured on the engine's own centroids (§6), and the
T4 gate (§6): **not met on pairwise Jaccard, but passes on the shared-scan fraction PLAN §5 adopted on 2026-12-11**, and **passes again re-measured at the operating nprobe** (220 and 256: 0.63 to 0.66 shared at w = 8 against 0.45 to 0.53 for the shuffled control; second update in §6).

## 1. Files, and how a run pairs tasks with queries

Every source is a `tasks.jsonl` in the load generator's format (docs/eval.md):

```json
{"task_id": "54f7…", "source": "drg", "rounds": [[1], [2], [3]], "think_ms": [0, 0, 43000]}
```

**An index in `rounds` is a 0-based row of one query matrix.** A tasks file
means nothing without that matrix, and there are three:

| Query set | Matrix (256-d / 768-d, raw f16, same row order) | Rows | Row → meaning |
|---|---|---|---|
| `load` | `data/msmarco/emb/queries/load.{256,768}.f16` | 100,000 | `load.ids`: MS MARCO train qid per line |
| `drg` | `data/workloads/drg/queries.{256,768}.f16` | 246,812 | `drg/queries.txt`: distinct query text per line |
| `subq` | `data/workloads/subq/queries.{256,768}.f16` | 28,273 | `subq/queries.txt` (local only) |

`data/workloads/manifest.json` (copied to `results/workloads/manifest.json`)
lists every tasks file with its query set, and counts. `workload_manifest.py`
writes it and fails if any index is out of range.

| Tasks file | Query set | Tasks | Sub-queries | Width |
|---|---|---|---|---|
| `drg/tasks.jsonl` | drg | 95,994 | 345,113 | 1 (3.6 rounds per task) |
| `drg/tasks.samesec.jsonl` | drg | 95,994 | 345,113 | 1.16 mean; see §3 |
| `knn/{mix,rep,spec,expl}.w{4,8,16,32}.tasks.jsonl` | load | 12,000 each (16 files) | 12,000 × w | w, one round |
| `shuffled/{mix,rep,spec,expl}.w{4,8,16,32}.tasks.jsonl` | load | 12,000 each (16 files) | 12,000 × w | w, one round |
| `subq/trecrag.w{4,8,16}.tasks.jsonl` | subq | 105 each | 420 / 840 / 1,680 | w, one round |
| `subq/bcp.w{4,8,16}.tasks.jsonl` | subq | 300 each | 1,200 / 2,400 / 4,800 | w, one round |
| `shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl` | subq | 105 and 300 each | as above | w, one round |
| `subq/bcp-traj.qwen3-embed-8b.gpt5.tasks.jsonl` | subq | 830 | 18,046 | 1.01 (21.6 rounds per task) |

The query embeddings use the same model, prefix, pooling and 256-d recipe as
the MS MARCO queries: `embed_queries.py` imports `Embedder`, `QUERY_PREFIX`,
`truncate_renorm`, `check` and `write_atomic` from `embed.py` instead of
re-implementing them.

**Update (stage 5a): all three requests below are implemented.** `load` takes
`--queries FILE.f16 --queries-meta queries.meta.json` (or `--qdim 256`), reads
`think_ms` for round chaining (`--think-scale F` compresses the gaps,
`--ignore-think-ms` drops them), and every saved index directory holds
`centroids.fvecs` (`build-index --dump-centroids PATH` writes it elsewhere).
See docs/eval.md §8–9. The original requests, for the record:

**What the load generator needs before it can run these** (requests for the
Rust side; nothing under `src/` was changed here):

1. **A query-file flag.** `load.rs` reads only `DIR/queries.fvecs`. It needs
   something like `--queries FILE.f16 --qdim 256`; `io::F16Matrix::open(path,
   dim).to_matrix()` already does the conversion. Until then the tasks files
   validate against the current binary with the null engine and `--nq ROWS`
   (checked: all files parse, and an index ≥ `nq` is rejected).
2. **`think_ms`.** The parser ignores unknown fields, so the field is harmless
   but unused. `think_ms[r]` is the gap in milliseconds before round `r`
   (`think_ms[0]` is always 0), at whole-second resolution. Until the generator
   reads it, the closest setting is `--think-ms 5000 --think-dist fixed` (the
   DRG median). The mean is 24,159 ms because the tail is heavy (p90 60 s, p99
   289 s), so an exponential with the right median has the wrong mean and vice
   versa. Real gaps are also far longer than a 10 s run: replaying them needs
   either long runs or a stated time-compression factor.
3. **A centroid dump**, for §6: `io::write_fvecs(path, &ivf.centroids)`.

## 2. Source 1, `drg`: DeepResearchGym sessions at native width

**What.** `cx-cmu/deepresearchgym-agentic-search-logs`: 14.3M search requests
from external agent clients of an open search API, grouped into sessions by
the authors (Ning et al., *Agentic Search in the Wild*, arXiv 2601.17617).
Fields: `session_id, session_len, query_id, query, time_offset,
retrieval_depth`.

**Why.** It is the only public trace of real agent search traffic at scale. It
supplies what cannot be invented: how many rounds a task has, how long the
agent waits between them, and how similar consecutive queries are.

**How it is used.** One session is one task. Each step is one round of width 1,
in order, with the logged gap as that round's think time. The session is
never widened: inventing parallel siblings would inflate overlap and cache
hit rates (PLAN §4.1).

**Sample.** 50,000 sessions with at least 2 steps, drawn uniformly without
replacement (seed 0), plus 45,994 single-query sessions so that single-query
sessions keep their share of the log (47.9%). No length cap: the longest
sampled session has 640 steps. 345,113 steps, 246,812 distinct query strings.
Identical strings share one row, so an exact re-issue is the same index.

**Cleaning.** 15,475 of the file's 14.36M lines do not have six fields. A
query that begins with a double quote has swallowed the fields after it, and
a few thousand lines of a different, raw log schema are embedded in the
released file; those carry request identifiers and what look like network
addresses. `drg.py` drops every line that does not parse as the six documented
fields (20,271 rows), then drops whole any session whose surviving rows are
not exactly steps 1..`session_len` with non-decreasing offsets (12,439 more
rows). Nothing from a malformed line is kept anywhere. 14,326,259 rows in
3,985,597 sessions remain.

### DRG statistics against the paper

Whole log after cleaning unless marked "sample" (the seeded sample above).

| Statistic | Paper | Measured here |
|---|---|---|
| Requests / sessions | 14.44M / 3.97M | 14.33M / 3.99M (released file, cleaned) |
| Single-query sessions | 47.77% | 47.91% |
| Mean session length, all sessions | ~3.6 (14.44M ÷ 3.97M) | 3.59 |
| Mean / median length, multi-step sessions | not stated | 5.98 / 4 |
| Multi-step sessions with ≤ 10 steps | "over 90%" | 90.2% |
| Length p95 / p99 / max, multi-step | not stated | 16 / 37 / 884 |
| Gaps ≤ 10 s | 56.12% ("0–10 seconds") | 60.3% (≤ 10 s), 58.8% (< 10 s) |
| Gaps < 60 s | 89.21% | 90.0% |
| Gap median / mean | medians of 6–14 s by type | 5 s / 24.1 s |
| Gap = 0 s (same logged second) | not stated | 19.3% |
| Repetition share of transitions | 32.15% (LLM label, sessions of 2–10 steps) | 33.4% at cos ≥ 0.95 (sample; 34.0% in sessions of 2–10) |
| Exact text re-issue of the previous query | not stated | 18.8% (sample) |
| Step repeats *any* earlier query of its session, exact text | not stated | 30.3% (sample) |
| Mean similarity of consecutive queries | 0.55 / 0.78–0.80 / 0.97 by type (Qwen3-Embedding-0.6B) | 0.54 / 0.88 / 0.99 by band (arctic 256-d; §4) |
| Median gap by type | exploration 14 s, repetition 6 s | exploration 16 s, repetition 7 s (sample, sessions of 2–10) |

The brief's "mean ~4 steps" is the all-session mean, 3.6. The small gap in the
≤ 10 s row is consistent with a different bin edge; the paper's wording does
not say whether 10 s is inside.

**Transition similarity** (sample, 249,119 transitions, arctic 256-d cosine):
mean 0.79; percentiles p5 0.34, p10 0.45, p25 0.66, p50 0.86, p75 0.98, p90
1.00. Two random DRG queries have mean cosine 0.16 (p99 0.41), so even the 5th
percentile of transitions is well above chance. Near-duplicate rates: 22.6% at
cos ≥ 0.99, 33.4% at ≥ 0.95, 43.5% at ≥ 0.90; 14.5% are ≥ 0.95 without being
the same string.

## 3. Width is in no trace (labelled assumption)

No public trace records which searches an agent issued in parallel. Two
partial signals exist, and both say native width is small:

- **DRG, same-second runs.** `time_offset` has one-second resolution, and
  19.3% of gaps are 0 s. Grouping consecutive steps that share a second gives
  runs of mean width 1.16: 90.0% of runs are single queries, 6.6% have 2,
  2.9% have 3–4, 0.5% have 5 or more, and the widest is 59. `drg/tasks.samesec.jsonl`
  (source `drg-samesec`) uses those runs as rounds. **Assumption:** two
  requests logged in the same second were issued in parallel. That is an upper
  bound on native width, since a fast sequential client also produces 0 s
  gaps. It is a sensitivity variant, not the primary DRG source.
- **BrowseComp-Plus released trajectories** (one run fetched: GPT-5 with the
  Qwen3-Embedding-8B retriever). 830 tasks, 18,046 search calls, 21.7 per task
  (median 22, max 53). Calls with no reasoning step between them count as one
  round: 43 of 17,899 rounds are wider than 1 (0.2%). This agent searches
  sequentially. `subq/bcp-traj.*.tasks.jsonl` (source `bcp-traj`) holds these
  as tasks; it is a second real, sequential source, and it is local only.

So every result at w ≥ 4 rests on a construction, never on an observed
parallel trace, and PLAN §4.1's label stands: "dozens of parallel calls" is
not visible in public data. Only the decomposed sub-query sets (§5) may be
used for width effects and overlap-gated decisions; the kNN source is a
stress test.

## 4. Sources 3 and 4, `knn` and `shuffled`: a controllable stress test

**What.** A task is one round of w queries from the 100k MS MARCO load pool: a
seed and w−1 siblings chosen by their cosine to the seed (arctic 256-d). The
seed's position in the round is random. w ∈ {4, 8, 16, 32}, 12,000 tasks per
file, seeds drawn without replacement.

**Why.** It turns "how related are the queries of a round" into a knob, on
queries that have ground truth and quality labels (the load pool gets 256-d
top-100 ground truth, PLAN §3). The shuffled control holds the query multiset
fixed and breaks the relatedness, so any difference between the two is caused
by within-round similarity and nothing else.

### Calibration: bands from DRG's transitions

The paper labels each consecutive pair with an LLM: Repetition 32.15%,
Specialization 21.76%, Generalization 9.02%, Exploration 37.07% (sessions of
2–10 steps). Those labels are not in the released data, and its similarity
numbers use a different embedding model. The bands are therefore recomputed
in arctic space by **rank matching**:

1. Take the cosine of every transition in sampled sessions of 2–10 steps
   (137,442 transitions).
2. The paper's types are ordered by similarity (repetition > specialization ≈
   generalization > exploration). Call the top 32.15% of transitions by cosine
   the repetition band, the bottom 37.07% the exploration band, and the middle
   30.78% the specialization band. Specialization and generalization are
   merged: they differ in direction (adding or dropping constraints), not in
   similarity, and direction has no meaning for an unordered round.
3. The exploration band's lower edge is the 5th percentile of transitions, so
   that near-unrelated pairs (topic changes inside a session) are left out.

| Band | Cosine range (arctic 256-d) | Share | Mean cos | Median gap | Paper's mean (Qwen3) and median gap |
|---|---|---|---|---|---|
| repetition | ≥ 0.957 | 32.15% | 0.992 | 7 s | 0.967, 6 s |
| specialization (+ generalization) | 0.774 – 0.957 | 30.78% | 0.878 | 9 s | 0.78–0.80, not stated |
| exploration | 0.321 – 0.774 | 37.07% | 0.541 | 16 s | 0.551, 14 s |

Two independent checks support the bucketing. The repetition threshold lands
at 0.957, next to the conventional 0.95 near-duplicate cut. And the bands'
median gaps, which played no part in the bucketing, reproduce the paper's
ordering and values (repetition fast, exploration slow). It remains a
bucketing by similarity rank, not the paper's labels: a narrowing step that
changes many words lands in "exploration" here.

Inside a band, siblings follow DRG's distribution, not the pool's. Each band
is cut into 4 sub-bins of equal DRG probability; a sibling picks a sub-bin
uniformly, then a pool query uniformly inside it. Sampling the band uniformly
would put almost every sibling at the band's low edge, where the pool has
thousands of candidates per seed against a handful near the top. In the
repetition band, 60.8% of DRG transitions have cos ≥ 0.999 (57.7% are the same
string), so a repetition sibling is an exact copy of the seed with that
probability.

**Variants.** `mix`: each sibling draws its band from the mixture above.
`rep`, `spec`, `expl`: all siblings from one band.

### What the pool cannot supply

The load pool is 100,000 distinct human queries. It has almost no query pairs
as close as an agent's reformulations:

| Sub-bin | Pool neighbours per seed (mean) | Seeds with none |
|---|---|---|
| repetition 0.957 – 0.999 (4 sub-bins) | 0.005 – 0.008 each | 99.3 – 99.5% |
| specialization 0.924 – 0.957 | 0.03 | 97.5% |
| specialization 0.884 – 0.924 | 0.06 | 95.6% |
| specialization 0.834 – 0.884 | 0.14 | 90.8% |
| specialization 0.774 – 0.834 | 0.36 | 80.6% |
| exploration 0.702 – 0.774 | 1.2 | 60.5% |
| exploration 0.609 – 0.702 | 6.4 | 25.7% |
| exploration 0.482 – 0.609 | 79 | 1.2% |
| exploration 0.321 – 0.482 | 2,107 | 0% |

A seed's nearest pool neighbour has mean cosine 0.70; its 31st has 0.50. So:

- **Exploration is calibrated.** Realised sibling cosine is 0.53 at w = 4 and
  0.48 at w = 32, against DRG's 0.54. The drift with w comes from the upper
  sub-bins running out.
- **Repetition is exact copies.** 99–100% of repetition siblings are the seed
  itself (cosine 1.0 against DRG's 0.992). That is right for the 61% of DRG
  repetitions that are exact, and slightly too similar for the rest. A `rep`
  round is w copies of one query: a pure cache and dedup stress test.
- **Specialization falls short.** When a seed's band is empty the sibling is
  the seed's nearest unused pool neighbour (kind `specialization-nearest`),
  the closest the pool can get. That is 86% of `spec` siblings at w = 4 and
  98% at w = 32. Realised cosine is 0.66 (w = 4), 0.62, 0.58, 0.55 (w = 32)
  against DRG's 0.88. **`spec` files are "nearest neighbours in the pool",
  not DRG-level specialization**, and `mix` inherits the gap for its 31% of
  specialization siblings (realised mean 0.73 at w = 4, 0.68 at w = 32, against
  0.79 for DRG transitions).

`results/workloads/knn_summary.json` has, per file, the realised cosine
(mean, p10, p50, p90), the mean pairwise cosine in a round, and the share of
each sibling kind. Shuffled rounds have mean pairwise cosine 0.15–0.17, the
pool's chance level.

Closing the specialization gap needs a denser pool. Embedding the 688,731
held-out train queries (about 15 minutes of GPU) would raise neighbour counts
roughly eightfold, to about 5 specialization neighbours per seed: enough for
w = 4, still short for w ≥ 8. Realistic near-duplicates at large w need
generated reformulations, which is what source 2 provides.

### Shuffled control

For each knn file, all 12,000 × w indices are permuted (seeded) and regrouped
into rounds of w. Same queries, same multiplicities, same w, same task count;
only round membership changes. `shuffled/subq-*.tasks.jsonl` is the same
control for source 2, which is the pairing PLAN §4.1 names.

## 5. Source 2, parallel sub-query sets

**What.** A research question is decomposed by a language model into w search
queries meant to be issued together; one question is one single-round task.
w ∈ {4, 8, 16}.

**Why.** It is the closest available stand-in for a real parallel fan-out:
sub-queries that one planner wrote for one information need, rather than
neighbours picked by a similarity rule. PLAN §4.1 makes it the only source for
width effects and overlap-gated decisions.

**Questions.**

- **TREC RAG 2025**: 105 narratives, from
  `https://trec-rag.github.io/assets/jsonl/trec_rag_2025_queries.jsonl`. Long
  multi-facet information needs (mean 329 characters) written for MS MARCO
  v2.1, so they are in-domain for this corpus family.
- **BrowseComp-Plus**: 300 of the 830 questions (`Tevatron/browsecomp-plus`,
  MIT), drawn uniformly without replacement (`--sample 300`, seed 0; the ids
  are in `subq/browsecomp_plus/sample.ids`, and `build` keeps only those). Only
  the `query_id` and `query` columns are read, by HTTP range requests against
  the 2.8 GB parquet, and de-obfuscated with the key the dataset card
  publishes. Its corpus is not MS MARCO: these questions are out of domain
  here and serve as a workload shape, not a relevance test.

**Decomposition** (`decompose.py`): `mlx-community/Qwen3-4B-Instruct-2507-4bit`
(Apache-2.0, 2.3 GB) through MLX, one fixed system and user prompt (hash
recorded in every output line), greedy decoding, seed 0. An answer with fewer
than w distinct strings is retried up to twice at temperature 0.7 with seed
`0 + attempt`. Output is resumable. Without MLX, `--backend openai --base-url
http://127.0.0.1:8080/v1` sends the same messages to a local llama.cpp
`llama-server`; the script refuses non-local URLs.

**Full run** (2026-12-11, idle GPU, CPU shared with index builds;
`results/workloads/decompose_stats.json`):

| Set | Questions | w | OK | Failed | Needed a retry | Sub-queries | Time | s per question |
|---|---|---|---|---|---|---|---|---|
| TREC RAG 2025 | 105 of 105 | 4 | 105 | 0 | 0 | 420 | 2.2 min | 1.3 |
| | | 8 | 105 | 0 | 0 | 840 | 4.6 min | 2.7 |
| | | 16 | 105 | 0 | 0 | 1,680 | 7.3 min | 4.3 |
| BrowseComp-Plus | 300 of 830 | 4 | 300 | 0 | 0 | 1,200 | 10.6 min | 2.1 |
| | | 8 | 300 | 0 | 0 | 2,400 | 17.2 min | 3.5 |
| | | 16 | 300 | 0 | 5 (6 extra calls) | 4,800 | 33.7 min | 6.8 |

Every one of the 1,215 decompositions is exactly w distinct, non-empty
strings (`decompose.py stats` asserts it). The only retries are 5
BrowseComp-Plus questions at w = 16 whose greedy answer held fewer than 16
distinct strings; 4 succeeded on the second attempt and 1 on the third.
Nothing failed. Decomposition took 14 minutes for TREC RAG and 62 minutes for
BrowseComp-Plus, 76 minutes in all; embedding the 28,273 rows of the `subq`
set (10,230 distinct sub-query strings and 18,043 distinct trajectory search strings) took 25 s,
and their 256-d ground truth 3.1 minutes. The times cover the questions run
here; 3 TREC topics and 1 sampled BrowseComp-Plus question were already done
in the smoke test with the same model, prompt and decoding.

Sub-queries average 5.2 to 6.8 words. One TREC example at w = 4, for a
narrative about what makes up a community: *"definition of community in
scientific research"*, *"grassroots organizations and community boundaries"*,
*"community preparedness and disaster response"*, *"civilized community vs.
societal development"*.

**How similar are the members of a round?** Mean pairwise cosine (arctic
256-d) inside a round, and the 10th / 50th / 90th percentile of pairs:

| Set | w = 4 | w = 8 | w = 16 |
|---|---|---|---|
| TREC RAG | 0.52 (0.37 / 0.51 / 0.67) | 0.53 (0.38 / 0.53 / 0.69) | 0.53 (0.36 / 0.53 / 0.70) |
| BrowseComp-Plus | 0.41 (0.21 / 0.40 / 0.65) | 0.44 (0.21 / 0.41 / 0.72) | 0.45 (0.21 / 0.42 / 0.75) |

This answers an assumption of §7. A planner's parallel sub-queries sit at the
level of DRG's *exploration* band (mean 0.54), not at DRG's overall transition
mean (0.79): the prompt asks for different facets, so there are no
repetitions and almost no specializations (the 90th percentile of pairs is
0.67 to 0.75, below the specialization band's lower edge of 0.774). Of the
kNN variants, `expl` is the one that resembles a decomposed round; `mix`,
with a third of its siblings exact copies, is far more self-similar than
anything a single planning step produced here.

The sets are small (105 and 300 tasks per width), so a load run cycles through
them many times to reach 10k rounds; the bootstrap should resample tasks, and
the number of distinct tasks bounds what the result can claim.

## 6. The overlap statistic, on the real index

The link from a workload to engine behaviour: **how many of the lists a round
probes are shared between its members.** For each query the probed lists are
the `nprobe` centroids with the largest inner product. Per tasks file and
nprobe ∈ {16, 32, 64}, `overlap.py` reports:

- **jaccard**: mean over rounds of the mean pairwise Jaccard of members' probe
  sets (rounds with w ≥ 2). It also records the 10th, 50th and 90th percentile
  over rounds and the share of rounds at or above 0.30;
- **distinct**: mean over rounds of |union of probe sets| ÷ (w · nprobe). 1.0
  means nothing is shared; 1/w means every member probes the same lists.
  1 − distinct is the share of list visits that a task-batched scan would
  merge;
- **next_jaccard**: for multi-round tasks, Jaccard between the probe sets of
  consecutive rounds. For `drg` this is the overlap between consecutive steps,
  which is what a cross-round cache would see.

**Centroids.** `data/index/msmarco_n2200_s1.2_b6/centroids.fvecs`: the
engine's 2,200 balanced centroids over all 8.84M passages (largest list 1.2×
the mean). Output: `results/workloads/overlap.msmarco_n2200_s1.2_b6.json`.
The `_b5` and `_b8` indexes have byte-identical centroids. The earlier proxy
(plain k-means on a 200k sample) has been removed from `results/`; it was
close: no number it shared with this table moved by more than 0.006.

### Source 2: the decomposed sub-query sets

Mean pairwise Jaccard within a round, ± one standard error over rounds:

| Set | w | Rounds | Jaccard @16 | @32 | @64 | Rounds with Jaccard ≥ 0.30 @16 / @32 / @64 |
|---|---|---|---|---|---|---|
| subq-trecrag | 4 | 105 | 0.204 ± 0.010 | 0.219 ± 0.010 | 0.240 ± 0.009 | 18% / 21% / 27% |
| subq-trecrag | 8 | 105 | 0.218 ± 0.009 | 0.234 ± 0.008 | 0.257 ± 0.007 | 16% / 19% / 26% |
| subq-trecrag | 16 | 105 | 0.210 ± 0.008 | 0.229 ± 0.007 | 0.253 ± 0.006 | 13% / 18% / 20% |
| subq-bcp | 4 | 300 | 0.192 ± 0.008 | 0.226 ± 0.008 | 0.260 ± 0.008 | 21% / 28% / 32% |
| subq-bcp | 8 | 300 | 0.210 ± 0.007 | 0.240 ± 0.007 | 0.272 ± 0.007 | 21% / 28% / 35% |
| subq-bcp | 16 | 300 | 0.215 ± 0.007 | 0.244 ± 0.007 | 0.275 ± 0.007 | 21% / 26% / 34% |
| shuffled-subq-trecrag | 4 – 16 | 105 | 0.018 – 0.022 | 0.035 – 0.038 | 0.060 – 0.062 | 0% |
| shuffled-subq-bcp | 4 – 16 | 300 | 0.034 – 0.035 | 0.054 | 0.086 – 0.087 | 0 – 1% |

Share of list visits merged (1 − distinct), with the shuffled control of the
same queries, width and nprobe in brackets:

| Set | w | @16 | @32 | @64 |
|---|---|---|---|---|
| subq-trecrag | 4 | 0.32 (0.05) | 0.34 (0.09) | 0.37 (0.14) |
| subq-trecrag | 8 | 0.49 (0.12) | 0.52 (0.18) | 0.55 (0.26) |
| subq-trecrag | 16 | 0.62 (0.20) | 0.65 (0.30) | 0.69 (0.40) |
| subq-bcp | 4 | 0.30 (0.08) | 0.34 (0.12) | 0.38 (0.18) |
| subq-bcp | 8 | 0.49 (0.16) | 0.53 (0.23) | 0.57 (0.33) |
| subq-bcp | 16 | 0.65 (0.27) | 0.69 (0.37) | 0.72 (0.48) |

### T4 gate verdict: superseded (see the update below)

> **Update, 2026-12-11.** PLAN §5 now defines the T4 gate as the **shared-scan fraction** (1 − distinct ÷ (w·nprobe)) ≥ 25% at w = 8 on the decomposed rounds, clearly above the shuffled control, measured on the real index at the B5 operating nprobe. On nlist 2200 at nprobe 16 / 32 / 64: trecrag w8 is 0.49 / 0.52 / 0.55 vs shuffled 0.12 / 0.18 / 0.26; bcp w8 is 0.49 / 0.53 / 0.57 vs 0.16 / 0.23 / 0.33. That **passes** the new gate, pending a measurement at nprobe 256. The pairwise-Jaccard analysis below is kept as the original reading. The per-index `overlap.subq.*.json` keys were relabelled: `shuffled-subq-*` = controls, bare `trecrag.wN` / `bcp.wN` = real rounds.

> **Update, 2026-12-11 (T4 step 0): the gate is re-measured at the operating nprobe and passes.** Real index `msmarco_n2200_s1.2_b6`, decomposed rounds only, `results/t4/gate_overlap.msmarco_n2200_s1.2_b6.json` (real) and `gate_overlap_shuffled.…json` (controls). Shared-scan fraction, mean over rounds (SE ≤ 0.006):
>
> | rounds | w | nprobe 220 real | shuffled | nprobe 256 real | shuffled |
> |---|---|---|---|---|---|
> | trecrag (105) | 4 | 0.442 | 0.275 | 0.455 | 0.296 |
> | trecrag | 8 | **0.631** | 0.454 | **0.644** | 0.481 |
> | trecrag | 16 | 0.765 | 0.624 | 0.776 | 0.652 |
> | bcp (300) | 4 | 0.461 | 0.326 | 0.472 | 0.345 |
> | bcp | 8 | **0.652** | 0.508 | **0.662** | 0.530 |
> | bcp | 16 | 0.787 | 0.660 | 0.795 | 0.681 |
>
> Pairwise Jaccard at nprobe 220 / 256: 0.32 / 0.34 (trecrag), 0.35 / 0.36 (bcp) real, 0.14 / 0.15 and 0.18 / 0.20 shuffled. Two things changed from the nprobe 16–64 reading: the real rounds share more (0.63 vs 0.55), and **the shuffled control shares far more (0.45 to 0.53 vs 0.26 to 0.33)**, because a query now probes a tenth of all lists and any two queries collide by chance. The margin over the control is 13 to 18 points. The gate (≥ 25% and clearly above the control) holds; "the control shows no gain" does not, and T4's write-up reports the control's gain next to the real one (README T4).
>
> ```sh
> W=data/workloads; C=data/index/msmarco_n2200_s1.2_b6/centroids.fvecs
> uv run scripts/overlap.py compute --centroids $C --queries $W/subq/queries.256.f16 --nprobe 64,220,256 --min-tasks 1 \
>     --out results/t4/gate_overlap.msmarco_n2200_s1.2_b6.json --tasks $W/subq/{trecrag,bcp}.w{4,8,16}.tasks.jsonl
> uv run scripts/overlap.py compute --centroids $C --queries $W/subq/queries.256.f16 --nprobe 64,220,256 --min-tasks 1 \
>     --out results/t4/gate_overlap_shuffled.msmarco_n2200_s1.2_b6.json --tasks $W/shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl
> ```

PLAN §7 gates the task-batched scan (T4) on "probed-list overlap ≥ 30% in real
parallel sub-query sets". Read as this section's overlap statistic, the mean
pairwise Jaccard of a round's probe sets, **the gate fails in all 18 cells**
(2 sets × 3 widths × 3 nprobe): the means run from 0.19 to 0.28, and the
highest, BrowseComp-Plus at w = 16 and nprobe 64, is 0.275 ± 0.007, more than
three standard errors below 0.30. Between 13% and 35% of rounds reach 0.30;
the median round is at 0.15 to 0.25. T4 stays unbuilt.

What qualifies the verdict:

- **The other reading of "overlap" passes.** The share of list visits that
  batching would merge (1 − distinct) is 0.30 to 0.32 at w = 4, about 0.5 at
  w = 8 and 0.62 to 0.72 at w = 16. It grows with w by construction, because
  16 probe sets of 16 lists collide even when they are unrelated: the shuffled
  control merges 5% to 48%. And a merged visit is not a saved scan: each query
  still scores every code of the shared list against its own lookup table, so
  the saving is the memory traffic of loading the list once, not the
  arithmetic. PLAN does not say which statistic the 30% refers to. The
  pairwise one is used here because it does not depend on w and is the
  statistic this document defined before the data existed. If T4 is revisited,
  the case for it is the w ≥ 8 rows of the second table, and it should be
  argued from a measured cost model, not from this threshold.
- **The numbers are an upper bound for an in-domain deployment.** These
  queries are foreign to the corpus to different degrees, and foreign queries
  crowd into fewer lists: unrelated sub-queries overlap at 0.02 (TREC RAG) and
  0.034 (BrowseComp-Plus) at nprobe 16, against 0.007 for MS MARCO queries.
- **It is stable across the n = 2,200 indexes.** With the balance factor at
  1.05, 1.5 or unconstrained, every cell is within 0.01 of the table
  (`overlap.subq.msmarco_n2200_s{1.05,1.5,inf}_b6.json`).
- **It moves with nlist as expected.** With 8,800 lists the Jaccard at nprobe
  16 to 64 is 0.13 to 0.21, and still only 0.23 to 0.27 at nprobe 256. With
  880 lists it is 0.22 to 0.27 at nprobe 16 and reaches 0.30 only at nprobe 64
  (0.29 to 0.35; 5 of 6 cells), which probes 7% of the lists
  (`overlap.subq.msmarco_n{880,8800}_s1.2_b6.json`).
- **Scope.** One 4B planner, one prompt that asks for different facets, 105
  and 300 questions. A planner that issues reformulations of one query in
  parallel would overlap more; no public trace shows one (§3).

### The other sources

Within-round overlap, same index (`overlap.msmarco_n2200_s1.2_b6.json`):

| Source | w | Jaccard @16 / @32 / @64 | Distinct @16 / @32 / @64 |
|---|---|---|---|
| knn-rep | 4 | 0.998 / 0.998 / 0.998 | 0.251 / 0.251 / 0.251 |
| knn-rep | 32 | 1.000 / 1.000 / 1.000 | 0.031 / 0.031 / 0.031 |
| knn-mix | 4 | 0.405 / 0.424 / 0.447 | 0.545 / 0.525 / 0.502 |
| knn-mix | 8 | 0.348 / 0.369 / 0.393 | 0.438 / 0.411 / 0.381 |
| knn-mix | 16 | 0.316 / 0.339 / 0.363 | 0.357 / 0.325 / 0.290 |
| knn-mix | 32 | 0.291 / 0.314 / 0.340 | 0.293 / 0.256 / 0.218 |
| knn-spec | 4 | 0.282 / 0.304 / 0.330 | 0.620 / 0.594 / 0.564 |
| knn-spec | 8 | 0.241 / 0.264 / 0.290 | 0.508 / 0.473 / 0.434 |
| knn-spec | 16 | 0.212 / 0.235 / 0.262 | 0.415 / 0.373 / 0.327 |
| knn-spec | 32 | 0.187 / 0.211 / 0.239 | 0.336 / 0.289 / 0.241 |
| knn-expl | 4 | 0.176 / 0.203 / 0.233 | 0.721 / 0.685 / 0.646 |
| knn-expl | 8 | 0.152 / 0.179 / 0.209 | 0.614 / 0.566 / 0.513 |
| knn-expl | 16 | 0.136 / 0.163 / 0.194 | 0.517 / 0.458 / 0.396 |
| knn-expl | 32 | 0.123 / 0.150 / 0.181 | 0.427 / 0.361 / 0.295 |
| shuffled (any variant) | 4 | 0.007 / 0.013 / 0.025 | 0.98 / 0.97 / 0.94 |
| shuffled (any variant) | 32 | 0.007 / 0.013 / 0.025 | 0.85 / 0.74 / 0.59 |
| drg-samesec (rounds with w ≥ 2 only) | 1.16 mean | 0.582 / 0.602 / 0.621 | 0.587 / 0.575 / 0.564 |

Between consecutive rounds (`next_jaccard` @16 / @32 / @64): `drg` 0.553 /
0.575 / 0.597; `bcp-traj` 0.254 / 0.285 / 0.322. DRG consecutive steps split
by band (100,000 pairs):

| DRG band | Mean cos | Jaccard @16 / @32 / @64 |
|---|---|---|
| repetition | 0.992 | 0.901 / 0.908 / 0.914 |
| specialization | 0.875 | 0.489 / 0.517 / 0.544 |
| exploration | 0.556 | 0.310 / 0.343 / 0.372 |

Reading these:

- The shuffled control sits at chance, so in the knn source all overlap is due
  to round membership, as intended.
- **`knn-mix` would have passed the gate that the real sets fail** (0.29 to
  0.45 against 0.19 to 0.28), which is why PLAN §4.1 bars it from the
  decision. A third of its siblings are exact copies of the seed.
- **Decomposed rounds behave like `knn-expl`, a little above it**: 0.19 to
  0.22 against 0.14 to 0.18 at nprobe 16 and w = 4 to 16, at a similar
  within-round cosine (§5). The out-of-domain inflation below accounts for
  some of the difference.
- **Out-of-domain queries inflate overlap.** On the proxy centroids, random
  pairs of DRG queries overlapped at 0.018 @16 and BrowseComp-Plus trajectory
  queries at 0.041, against 0.007 for MS MARCO queries: queries foreign to the
  corpus crowd into fewer lists (their top-1 lists had an effective count of
  330 and 84, against 1,139 for MS MARCO queries, of 2,200). The shuffled
  sub-query controls above show the same on the real index. So DRG's 0.31 for
  exploration pairs is not directly comparable with `knn-expl`'s 0.18 at a
  similar cosine, and overlap measured with DRG or BrowseComp-Plus queries on
  an MS MARCO index is an upper bound for an in-domain deployment.
- The `spec` gap of §4 shows up here: DRG specialization pairs overlap at
  0.49, `knn-spec` rounds at 0.19–0.28.
- Sequential agents share more across rounds than a parallel planner shares
  inside one: 0.55 between consecutive DRG steps and 0.25 between consecutive
  BrowseComp-Plus trajectory searches. That is the cross-round cache's case
  (T5), not the batched scan's.

## 7. Assumptions, in one place

| Assumption | Where it enters | Status |
|---|---|---|
| Parallel width w ≥ 4 exists in production agents | every w ≥ 4 file | **not observed** in any public trace (§3) |
| Same-second requests were parallel | `drg-samesec` only | upper bound; sensitivity variant |
| The paper's transition types are ordered by similarity, so cosine rank can stand in for the labels | band edges | supported by the gap check (§4), not by labels |
| DRG transition similarity is the right target for similarity *within* a parallel round | knn bands | **not supported.** Decomposed rounds have mean pairwise cosine 0.41–0.53, DRG's exploration band; only `knn-expl` resembles them (§5) |
| A 4B local model decomposes questions the way a production planner would | source 2 | untested; prompt and model are fixed and recorded |
| Queries from other domains (DRG's web corpus, BrowseComp-Plus) are a fair load for an MS MARCO index | `drg`, `bcp`, `bcp-traj` | they stress the engine realistically in shape, but inflate overlap (§6) and carry no relevance labels |
| Proxy centroids approximate the engine's | no longer used | §6 is on the engine's centroids; the proxy was within 0.006 |
| DRG sessions are tasks | `drg` | the sessionization is the authors' (semantic continuity plus a 10-minute cutoff), not ground truth |

## 8. Licences and terms

| Data | Terms | What this repo does |
|---|---|---|
| DeepResearchGym logs | CC-BY-4.0; cite arXiv 2601.17617 | Raw file, sample, embeddings and tasks stay under `data/` (gitignored). Only aggregate statistics are in `results/` and here. No query text is committed. Malformed lines, which contain raw request metadata, are dropped unread (§2) |
| MS MARCO queries (load pool) | non-commercial research | indices and aggregate statistics only (docs/data.md) |
| TREC RAG 2025 topics | posted publicly by the track; no licence stated on the page | kept under `data/`; one decomposition example is quoted in §5, no narrative text is committed |
| BrowseComp-Plus questions and trajectories | MIT, but distributed obfuscated with the canary "BENCHMARK DATA SHOULD NEVER APPEAR AS PLAIN TEXT ONLINE" (inherited from OpenAI's BrowseComp) | **local only.** De-obfuscated questions, the agent's search strings, the sub-queries derived from them and `subq/queries.txt` stay under `data/` (gitignored). Nothing in `results/`, `docs/` or any commit contains their text; `results/workloads/decompose_stats.json` and `decompose_smoke.json` hold counts and metrics only for these questions. Embeddings of that text also stay local |
| Qwen3-4B-Instruct-2507 (MLX 4-bit), arctic-embed-m-v1.5 | Apache-2.0 | downloaded to the Hugging Face cache |

Cost: $0. No paid API is called anywhere; `decompose.py` accepts only a local
model or a local server.

## 9. How to run everything

```sh
# Raw inputs (1.2 GB DRG log; TREC RAG topics; BrowseComp-Plus questions; one trajectory run)
uv run scripts/fetch_workloads.py drg trecrag bcp
uv run scripts/fetch_workloads.py bcp-runs --run qwen3-embed-8b/gpt5      # optional, 255 MB

# Source 1: DRG
uv run scripts/drg.py full-stats          # whole-log statistics          (10 s)
uv run scripts/drg.py sample              # seeded 50k + 46k sessions     (10 s)
uv run scripts/embed_queries.py --in data/workloads/drg/queries.txt --out-dir data/workloads/drg   # 5.5 min on MPS
uv run scripts/drg.py stats               # transitions, near-duplicates, bands
uv run scripts/drg.py tasks               # tasks.jsonl, tasks.samesec.jsonl

# Sources 3 and 4: kNN clusters and shuffled control (reads the bands from results/workloads/drg_stats.json)
uv run scripts/knn_workload.py            # 4 min; the neighbour table is cached

# Source 2: decomposed sub-queries (76 min on an idle GPU; resumable)
uv run scripts/decompose.py run --dataset trecrag --widths 4,8,16
uv run scripts/decompose.py run --dataset bcp --sample 300 --widths 8,4,16
uv run scripts/decompose.py build         # queries.txt, tasks, shuffled control, trajectory tasks
uv run scripts/embed_queries.py --in data/workloads/subq/queries.txt --out-dir data/workloads/subq   # 25 s
uv run scripts/decompose.py stats         # counts, retries, within-round cosine; asserts w distinct strings
uv run scripts/gt.py --dim 256 --sets subq --force                        # 3 min; row order changed

# Manifest and overlap
uv run scripts/workload_manifest.py
I=msmarco_n2200_s1.2_b6
uv run scripts/overlap.py suite --centroids data/index/$I/centroids.fvecs --label $I                  # 4.5 min
# Sub-query sets only, on another index (seconds):
uv run scripts/overlap.py compute --centroids data/index/<index>/centroids.fvecs --label subq.<index> \
  --queries data/workloads/subq/queries.256.f16 \
  --tasks data/workloads/subq/{trecrag,bcp}.w{4,8,16}.tasks.jsonl data/workloads/shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl
# The proxy used before an index existed (superseded):
uv run scripts/overlap.py proxy-centroids --nlist 2200
```

Everything is seeded (seed 0) and deterministic given the same inputs, except
that MPS fp16 embeddings can differ in the last bit between runs.

`results/workloads/`: `drg_full_stats.json`, `drg_stats.json` (includes the
bands), `drg_tasks.json`, `knn_summary.json`,
`overlap.msmarco_n2200_s1.2_b6.json` (all sources, real index),
`overlap.subq.<index>.json` (sub-query sets on five other indexes),
`decompose_stats.json`, `decompose_smoke.json`, `manifest.json`.

## 10. Open points

- **The T4 verdict depends on which statistic "overlap" means** (§6). The
  pairwise Jaccard fails the 30% gate; the merged-visit share passes it. PLAN
  should name one.
- **BrowseComp-Plus is a 300-question sample**, not all 830. To add the
  rest, delete `sample.ids` and rerun without `--sample` (about 2 more hours;
  finished questions are skipped). The row order of the `subq` set then
  changes, so the embedding and ground truth must be redone.
- **Overlap is at n = 2,200.** If B5 picks another nlist, the sub-query
  sensitivity files cover 880 and 8,800; rerun the suite for the rest.
- **The specialization band is not reachable from the load pool** (§4).
- **The load generator could not read an f16 query file or `think_ms`** when this was written; it can since stage 5a (§1).
- **Only one BrowseComp-Plus trajectory run was fetched** (of four released:
  BM25 or Qwen3-Embedding-8B, with GPT-5 or o3). The others may batch calls
  differently.
- **Tasks have ground truth but no relevance labels.** `load`, `drg` and
  `subq` rows have exact 256-d top-100 (docs/groundtruth.md), so recall can be
  reported; none has qrels.
