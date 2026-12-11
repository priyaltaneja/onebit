# Agent workloads (E2, part 1): sources, calibration, overlap

This explains the files under `data/workloads/` and the scripts that make them:
`fetch_workloads.py`, `drg.py`, `embed_queries.py`, `knn_workload.py`,
`decompose.py`, `overlap.py` and `workload_manifest.py`. PLAN.md §4.1 is the
spec. Summaries with every number quoted here are in `results/workloads/`.

The one-line version: **real agent traces give the round counts, think times
and repetition; they do not give width. Width comes from two labelled
constructions (LLM-decomposed questions and kNN clusters), each with a shuffled
control, and one statistic, probed-list overlap, says how much each source
would let an engine share work inside a round.**

Status on 2026-12-11: sources 1, 3 and 4 are built. Source 2 (decomposed
sub-queries) is set up and smoke-tested on 5 questions; the full run waits for
the base embedding to release the GPU. All overlap numbers are provisional:
they use proxy centroids, not the engine's.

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
| `subq` | `data/workloads/subq/queries.{256,768}.f16` | grows with the decomposition | `subq/queries.txt` (local only) |

`data/workloads/manifest.json` (copied to `results/workloads/manifest.json`)
lists every tasks file with its query set, and counts. `workload_manifest.py`
writes it and fails if any index is out of range.

| Tasks file | Query set | Tasks | Sub-queries | Width |
|---|---|---|---|---|
| `drg/tasks.jsonl` | drg | 95,994 | 345,113 | 1 (3.6 rounds per task) |
| `drg/tasks.samesec.jsonl` | drg | 95,994 | 345,113 | 1.16 mean; see §3 |
| `knn/{mix,rep,spec,expl}.w{4,8,16,32}.tasks.jsonl` | load | 12,000 each (16 files) | 12,000 × w | w, one round |
| `shuffled/{mix,rep,spec,expl}.w{4,8,16,32}.tasks.jsonl` | load | 12,000 each (16 files) | 12,000 × w | w, one round |
| `subq/{trecrag,bcp}.w{4,8,16}.tasks.jsonl` | subq | 3 and 2 (smoke test only) | | w, one round |
| `shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl` | subq | 3 and 2 (smoke test only) | | w, one round |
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

## 5. Source 2, parallel sub-query sets (set up; full run pending)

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
- **BrowseComp-Plus**: 830 questions (`Tevatron/browsecomp-plus`, MIT). Only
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

**Smoke test** (2026-12-11, 3 TREC topics and 2 BrowseComp-Plus questions,
w = 4, 8, 16): all 15 decompositions returned exactly w distinct queries on
the first attempt. One TREC example at w = 4, for a narrative about what makes
up a community: *"definition of community in scientific research"*,
*"grassroots organizations and community boundaries"*, *"community
preparedness and disaster response"*, *"civilized community vs. societal
development"*. With the GPU shared with the base embedding it took 3.6 / 6.2 /
9.4 s per TREC topic and 5.5 / 9.4 / 18.1 s per BrowseComp-Plus question at
w = 4 / 8 / 16. At those rates the full run is about 35 minutes for TREC RAG
and about 7.5 hours for BrowseComp-Plus; it should be faster on an idle GPU
(not measured), and `--limit` caps the question count.

The sets are small (105 and 830 tasks per width), so a load run cycles through
them many times to reach 10k rounds; the bootstrap should resample tasks, and
the number of distinct tasks bounds what the result can claim.

## 6. The overlap statistic (provisional)

The link from a workload to engine behaviour: **how many of the lists a round
probes are shared between its members.** For each query the probed lists are
the `nprobe` centroids with the largest inner product. Per tasks file and
nprobe ∈ {16, 32, 64}, `overlap.py` reports:

- **jaccard**: mean over rounds of the mean pairwise Jaccard of members' probe
  sets (rounds with w ≥ 2);
- **distinct**: mean over rounds of |union of probe sets| ÷ (w · nprobe). 1.0
  means nothing is shared; 1/w means every member probes the same lists.
  1 − distinct is the share of list scans a task-batched scan could save;
- **next_jaccard**: for multi-round tasks, Jaccard between the probe sets of
  consecutive rounds. For `drg` this is the overlap between consecutive steps,
  which is what a cross-round cache would see.

**The centroids are provisional proxies.** The Rust side cannot dump centroids
yet, and the base embedding is unfinished. `overlap.py proxy-centroids` runs a
plain spherical k-means (10 Lloyd iterations, seed 0, nlist 2,200) on 200,000
passages sampled from the first 99 finished shards (the first 4.95M passages
of the collection). They are not balanced (largest list is 3× the mean), not
the engine's, and not trained on the whole corpus. Rerun with real centroids:
`overlap.py suite --centroids C.fvecs --label <index name>`.

Within-round overlap, proxy centroids, nlist 2,200 (`results/workloads/overlap.proxy.json`):

| Source | w | Jaccard @16 / @32 / @64 | Distinct @16 / @32 / @64 |
|---|---|---|---|
| knn-rep | 4 | 0.998 / 0.998 / 0.998 | 0.251 / 0.251 / 0.251 |
| knn-rep | 32 | 1.000 / 1.000 / 1.000 | 0.031 / 0.031 / 0.031 |
| knn-mix | 4 | 0.404 / 0.422 / 0.445 | 0.545 / 0.525 / 0.503 |
| knn-mix | 8 | 0.347 / 0.367 / 0.390 | 0.437 / 0.412 / 0.383 |
| knn-mix | 16 | 0.315 / 0.336 / 0.360 | 0.357 / 0.325 / 0.291 |
| knn-mix | 32 | 0.290 / 0.312 / 0.336 | 0.292 / 0.257 / 0.219 |
| knn-spec | 4 | 0.280 / 0.301 / 0.327 | 0.620 / 0.595 / 0.565 |
| knn-spec | 8 | 0.239 / 0.261 / 0.287 | 0.509 / 0.474 / 0.436 |
| knn-spec | 16 | 0.210 / 0.233 / 0.259 | 0.416 / 0.374 / 0.329 |
| knn-spec | 32 | 0.185 / 0.208 / 0.235 | 0.336 / 0.290 / 0.243 |
| knn-expl | 4 | 0.175 / 0.200 / 0.230 | 0.721 / 0.686 / 0.648 |
| knn-expl | 8 | 0.152 / 0.177 / 0.207 | 0.615 / 0.567 / 0.516 |
| knn-expl | 16 | 0.136 / 0.161 / 0.191 | 0.517 / 0.460 / 0.399 |
| knn-expl | 32 | 0.123 / 0.148 / 0.178 | 0.427 / 0.363 / 0.297 |
| shuffled (any variant) | 4 | 0.007 / 0.013 / 0.025 | 0.98 / 0.97 / 0.94 |
| shuffled (any variant) | 32 | 0.007 / 0.013 / 0.025 | 0.84 / 0.74 / 0.59 |
| drg-samesec (rounds with w ≥ 2 only) | 1.16 mean | 0.582 / 0.598 / 0.619 | 0.587 / 0.577 / 0.565 |

Between consecutive rounds (`next_jaccard` @16 / @32 / @64): `drg` 0.550 /
0.571 / 0.595; `bcp-traj` 0.255 / 0.288 / 0.325. DRG consecutive steps split
by band (100,000 pairs):

| DRG band | Mean cos | Jaccard @16 / @32 / @64 |
|---|---|---|
| repetition | 0.992 | 0.902 / 0.907 / 0.914 |
| specialization | 0.875 | 0.488 / 0.513 / 0.544 |
| exploration | 0.556 | 0.303 / 0.333 / 0.367 |

Reading these, with the proxy caveat on every number:

- The shuffled control sits at chance, so in the knn source all overlap is due
  to round membership, as intended.
- `knn-mix` shares 45–71% of its list scans inside a round (1 − distinct at
  nprobe 16, w = 4 to 32), and a third of its siblings are exact copies of the
  seed. That is the headroom
  a batched scan has on this source, and it is why this source may not be used
  to decide whether batching is worth building.
- **Out-of-domain queries inflate overlap.** Random pairs of DRG queries
  overlap at 0.018 @16 and BrowseComp-Plus trajectory queries at 0.041,
  against 0.007 for MS MARCO queries: queries foreign to the corpus crowd into
  fewer lists (their top-1 lists have an effective count of 330 and 84, against
  1,139 for MS MARCO queries, of 2,200). So DRG's 0.30 for exploration pairs is
  not directly comparable with `knn-expl`'s 0.18 at a similar cosine. Overlap
  measured with DRG or BrowseComp-Plus queries on an MS MARCO index is an
  upper bound for an in-domain deployment.
- The `spec` gap of §4 shows up here: DRG specialization pairs overlap at
  0.49, `knn-spec` rounds at 0.19–0.28.

## 7. Assumptions, in one place

| Assumption | Where it enters | Status |
|---|---|---|
| Parallel width w ≥ 4 exists in production agents | every w ≥ 4 file | **not observed** in any public trace (§3) |
| Same-second requests were parallel | `drg-samesec` only | upper bound; sensitivity variant |
| The paper's transition types are ordered by similarity, so cosine rank can stand in for the labels | band edges | supported by the gap check (§4), not by labels |
| DRG transition similarity is the right target for similarity *within* a parallel round | knn bands | untested; sequential reformulation and parallel decomposition may differ. Source 2 will show |
| A 4B local model decomposes questions the way a production planner would | source 2 | untested; prompt and model are fixed and recorded |
| Queries from other domains (DRG's web corpus, BrowseComp-Plus) are a fair load for an MS MARCO index | `drg`, `bcp`, `bcp-traj` | they stress the engine realistically in shape, but inflate overlap (§6) and carry no relevance labels |
| Proxy centroids approximate the engine's | all of §6 | provisional; rerun once the index exists |
| DRG sessions are tasks | `drg` | the sessionization is the authors' (semantic continuity plus a 10-minute cutoff), not ground truth |

## 8. Licences and terms

| Data | Terms | What this repo does |
|---|---|---|
| DeepResearchGym logs | CC-BY-4.0; cite arXiv 2601.17617 | Raw file, sample, embeddings and tasks stay under `data/` (gitignored). Only aggregate statistics are in `results/` and here. No query text is committed. Malformed lines, which contain raw request metadata, are dropped unread (§2) |
| MS MARCO queries (load pool) | non-commercial research | indices and aggregate statistics only (docs/data.md) |
| TREC RAG 2025 topics | posted publicly by the track; no licence stated on the page | kept under `data/`; one decomposition example is quoted in §5, no narrative text is committed |
| BrowseComp-Plus questions and trajectories | MIT, but distributed obfuscated with the canary "BENCHMARK DATA SHOULD NEVER APPEAR AS PLAIN TEXT ONLINE" (inherited from OpenAI's BrowseComp) | **local only.** De-obfuscated questions, the agent's search strings, the sub-queries derived from them and `subq/queries.txt` stay under `data/` (gitignored). Nothing in `results/`, `docs/` or any commit contains their text; `results/workloads/decompose_smoke.json` records counts only for these questions. Embeddings of that text also stay local |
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

# Source 2: decomposed sub-queries (run after the base embedding frees the GPU)
uv run scripts/decompose.py run --dataset trecrag --widths 4,8,16
uv run scripts/decompose.py run --dataset bcp --widths 4,8,16
uv run scripts/decompose.py build         # queries.txt, tasks, shuffled control, trajectory tasks
uv run scripts/embed_queries.py --in data/workloads/subq/queries.txt --out-dir data/workloads/subq

# Manifest and overlap
uv run scripts/workload_manifest.py
uv run scripts/overlap.py proxy-centroids --nlist 2200                    # provisional proxy
uv run scripts/overlap.py suite --centroids data/workloads/proxy_centroids.nlist2200.fvecs --label proxy
# With the engine's centroids, once it can dump them:
uv run scripts/overlap.py suite --centroids <centroids.fvecs> --label <index name>
```

Everything is seeded (seed 0) and deterministic given the same inputs, except
that MPS fp16 embeddings can differ in the last bit between runs.

`results/workloads/`: `drg_full_stats.json`, `drg_stats.json` (includes the
bands), `drg_tasks.json`, `knn_summary.json`, `overlap.proxy.json`,
`decompose_smoke.json`, `manifest.json`.

## 10. Open points

- **The full decomposition has not run.** Source 2 holds 5 questions. Until it
  runs there is no width result that PLAN §4.1 allows to be claimed.
- **Overlap is on proxy centroids** and must be redone on the built index, at
  the nlist the B5 sweep picks.
- **The specialization band is not reachable from the load pool** (§4).
- **The load generator could not read an f16 query file or `think_ms`** when this was written; it can since stage 5a (§1).
- **Only one BrowseComp-Plus trajectory run was fetched** (of four released:
  BM25 or Qwen3-Embedding-8B, with GPT-5 or o3). The others may batch calls
  differently.
- **Tasks have no quality labels yet.** `load` rows get 256-d ground truth in
  B5; `drg` and `subq` rows have none, so rows using them report latency and
  work, not recall.
