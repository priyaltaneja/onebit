# `src/ivf.rs` explained

Milestone B1: a balanced inverted-file index with exact f32 scoring inside lists. Spec: [PLAN.md](../../PLAN.md) §2.3 and §2.5. Results: the B1 section of the [README](../../README.md).

Milestone T2 added **boundary replication** to this file: a vector near the border of two lists can be stored in both. It is described in one place, [section 12](#12-boundary-replication-t2), with its own questions; the sections before it describe the index without copies, which is also what a replicated index is underneath (same centroids, same home lists, same anchors).

This page walks the file top to bottom, then covers the design questions an interviewer is likely to ask.

## 1. The idea in five sentences

- Exact search scores the query against all N vectors.
- IVF splits the N vectors into `nlist` lists, each summarised by one unit vector, its **centroid**.
- A query scores the `nlist` centroids, picks the `nprobe` best, and scans only those lists.
- Query cost is roughly `nlist + (vectors in the probed lists)` dot products, so **the largest list a query can hit sets the latency tail**.
- "Balanced" means no list may exceed `L_max = ⌈slack · N / nlist⌉` vectors.

## 2. Walkthrough, in file order

### `SplitMix64`

A seeded pseudo-random generator, written out to avoid depending on `rand`.

- State is one `u64` counter. Each call adds the golden-ratio constant `0x9E3779B97F4A7C15` (odd, so the counter cycles through all 2⁶⁴ values) and then scrambles the result with two xor-shift-multiply rounds.
- `below(n)` maps the 64 random bits to `0..n` by taking the high half of the 128-bit product `x · n`. Read it as "x / 2⁶⁴ is a fraction in [0, 1); scale it by n". It avoids a division, and the bias is at most n / 2⁶⁴.
- `next_f32_signed()` uses the top 24 bits (all an f32 mantissa holds) to produce a value in [−1, 1).
- A test pins the first three outputs for seed 0 to the reference implementation's values.

It is used in three places: drawing the training sample, picking initial centroids (the first `nlist` sample rows), and the direction of the perturbation when an empty cluster is re-seeded.

### `IvfParams`, `IvfError`, `list_capacity`

- `IvfParams::new(nlist, slack)` fills in the PLAN defaults: 64 training rows per list, at most 1M training rows, 10 iterations, seed 0.
- `Ivf::build` returns `Result<Ivf, IvfError>`. It refuses `nlist == 0`, `N < nlist`, `slack < 1` (or NaN), and N above `u32::MAX`. The check is `slack.is_nan() || slack < 1.0`: every comparison with NaN is false, so `slack < 1.0` alone would let NaN through.
- `IvfParams` also carries `store_rows` (keep the list-ordered f32 copy; default `true`) and `codes` (compute tier-1/tier-2 codes at build time; default `None`). The defaults give exactly the B1 index.
- `Ivf::build` takes any `Rows` source: an in-memory f32 `Matrix` or the mmap'd f16 file (`F16Matrix`). See "`Ivf` (the struct) and `Ivf::build`" below.
- It also refuses any row containing NaN or an infinity (`IvfError::NonFiniteRow { row }`, naming the first bad row). The check is one parallel pass before any expensive work. Without it a NaN row would compare false against everything and be filed in list 0, or trip the fallback's assertion after the full scoring pass.
- `list_capacity(n, nlist, slack) = ⌈slack · n / nlist⌉`, clamped to `n`. Infinite slack gives `n`, meaning "a list may hold everything".
- **Slack is f64 end to end**, parsed from the command-line string straight to f64. As an f32, 1.2 is really 1.2000000477, which turned 1.2 · 99,000 / 100 = 1,188 into 1,188.00005 and rounded up to 1,189. That was a real bug in the first version of this file.
- f64 alone is not a guarantee, because 1.2 is not exact in binary either. So the function shaves a relative 10⁻¹² off before rounding up, and then takes the maximum with the integer `⌈n / nlist⌉` so that all n points always fit. A test pins `list_capacity(99000, 100, 1.2) == 1188`.
- Exact caps for the experiment grid (N = 99,000): nlist 32 gives 3,249 at slack 1.05 and 3,713 at 1.2; nlist 100 gives 1,040 and 1,188; nlist 316 gives 329 and 376.
- For any slack ≥ 1, `nlist · L_max ≥ n`, so a valid assignment always exists.
- PLAN's formula has a factor `(1 + β)` for replicated copies. β is 0 until boundary replication (T2) is built.

### `top_centroids`

For every point, find its best `m = min(8, nlist)` centroids by inner product.

- Output is two flat arrays of `n × m` (indices and scores) rather than a `Vec` per point: one allocation, cache-friendly, and trivially splittable for rayon.
- Per point it keeps a sorted array of `m` entries and inserts with a strict `>` comparison while visiting centroids in increasing index. An equal score therefore never overtakes an earlier centroid: **ties go to the lower index**.
- It is the only expensive step (`n · nlist · dim` multiply-adds), so it is the parallel one. `par_chunks_mut(m)` hands each point's `m` output slots to exactly one task, and each task reads only immutable inputs. The result cannot depend on scheduling.

### `assign_with_capacity`

Greedy assignment under the cap. Used on the training sample in every k-means iteration and once on all N at the end.

1. Compute each point's **regret** `s1 − s2`: what it loses if it is denied its best list and takes its second best.
2. Sort points by regret, largest first, ties by id.
3. Walk the points in that order. Each takes the best list among its top-8 that still has room.
4. If all eight are full, it takes the best list among `open`, the set of lists that still have room.
5. When a list reaches `cap` it is removed from `open`.

Details worth knowing:

- **`open` bookkeeping.** `open` is a `Vec<u32>` and `open_pos[c]` stores where list `c` sits in it. Removing a full list is `swap_remove` (O(1)), followed by fixing `open_pos` for the element that got moved into the hole. `swap_remove` scrambles the order of `open`, which does not matter because the fallback picks by score and breaks ties by list index.
- **Why not rescan all centroids on fallback?** The full lists cannot accept the point, so scoring them is wasted work. Scanning `open` costs `|open| · dim`, and `open` only shrinks.
- **The sort is parallel but deterministic.** `par_sort_unstable_by` is given a comparator that is a strict total order (regret, then unique id), so there is exactly one valid output.
- **The loop is serial on purpose.** Each choice depends on the list sizes left by every earlier choice.
- **Unconstrained case.** With `cap ≥ n` no list fills, every point takes its rank-0 centroid, and this is plain argmax. There is no separate code path; a test checks the outcome against an independent argmax.
- It also returns `not_top1`, `beyond_top_m` and the summed score (the k-means objective).

### `group_by_list`

A counting sort that turns "list of each point" into CSR.

- Pass 1 counts members per list and prefix-sums the counts into `offsets` (length `nlist + 1`).
- Pass 2 writes each id at its list's cursor.
- Points are visited in id order, so every list is sorted by id.
- O(n + nlist), serial.

### `list_means`

The arithmetic mean of each list's members, **not normalised**.

- Parallel over lists; each list sums its members in stored order into f64 accumulators, then divides and casts to f32.
- A fixed summation order per list means a fixed result whatever the thread count.
- `for_each_init` gives each worker thread one reusable accumulator buffer.
- Empty lists yield a zero row; both callers handle that.

### `train_centroids`

Balanced spherical k-means on a sample.

1. **Sample.** `S = min(64 · nlist, max_train, N)`, floored at `nlist` so there is one initial point per list. Drawn with a partial Fisher–Yates shuffle: for `i` in `0..S`, swap position `i` with a random position in `i..N`. The first `S` entries are then a uniform sample without repeats.
2. **Copy** the sample rows into one contiguous matrix, because every iteration scans all of it.
3. **Init.** The first `nlist` sample rows, normalised. They are distinct rows in random order.
4. **Iterate** `iters` times:
   - `top_centroids` on the sample;
   - `assign_with_capacity` with the cap scaled to the sample, `⌈slack · S / nlist⌉`;
   - log the objective (mean cosine to the assigned centroid) with `eprintln!`;
   - new centroid = normalised mean of its members (if a mean is exactly zero, keep the old centroid);
   - re-seed empty clusters (below).
5. Return the centroids and the objective history.

**Empty clusters.** Pick the largest cluster (ties to the lowest index). Draw a random unit direction `d`. Set the empty cluster's centroid to `normalise(c_big + ε·d)` and the big one's to `normalise(c_big − ε·d)`, with ε = 0.01. The next iteration's assignment step then divides the big cluster's members between the two, and its update step moves the two centroids apart.

**No split on the last iteration.** There is no later iteration to train the two halves. A split there would ship two centroids 2ε apart, and the final pass would cut one list in two almost at random. An empty cluster in the last iteration keeps its previous centroid instead, and the log says so. On the dbpedia runs no cluster was ever empty, so this path did not fire there; a unit test covers it. The size bookkeeping is halved, so several empty clusters split different large clusters.

### `BuildStats`, `QueryStats`

- `BuildStats`: list-size min / median / max / mean, max ÷ mean, % of vectors not in their top-1 list, % outside their top-8, objective per iteration, and wall time for the four phases (train, score, assign, pack).
- `QueryStats`: `lists_probed`, `codes_scanned`, `largest_list`, `kprime`, `tier2_reads`, `duplicate_candidates` (T2), `centroid_ns`, `scan_ns`, `rerank_ns`. The caller owns the record and passes `&mut`; `search` overwrites all of it. That matches PLAN §2.5's "write into a preallocated slot" and means recording never allocates. The exact path has no candidate stage, so it leaves `kprime`, `tier2_reads` and `rerank_ns` at zero; the coded path (`src/search.rs`, [quant.md](quant.md)) fills them.

### `Ivf` (the struct) and `Ivf::build`

Fields, CSR layout:

| field | shape | meaning |
|---|---|---|
| `offsets` | `nlist + 1` | list `c` owns positions `offsets[c]..offsets[c+1]` |
| `ids` | `N` | original ids in list order |
| `list_of` | `N` | the inverse map: `list_of[id]` = the list holding vector `id` |
| `vecs` | `Option`, `N × dim` | the f32 rows copied into list order; `None` when `store_rows = false` |
| `centroids` | `nlist × dim` | unit vectors, used for routing |
| `anchors` | `nlist × dim` | un-normalised mean of each list's final members |
| `codes` | `Option<Codes>` | tier-1 codes and tier-2 records, when `IvfParams::codes` is set (see [quant.md](quant.md)) |

**Input: the `Rows` trait (B2).** `build` is generic over `R: Rows`, defined in `src/io.rs`:

```rust
pub trait Rows: Sync {
    fn len(&self) -> usize;
    fn dim(&self) -> usize;
    fn row_into(&self, i: usize, out: &mut [f32]);   // copy row i, as f32, into the caller's buffer
    fn is_empty(&self) -> bool { self.len() == 0 }   // provided
}
```

- Implemented by `Matrix` (f32 in RAM; `row_into` is a `memcpy`) and by `F16Matrix` (a `memmap2` mapping of a raw little-endian f16 file; `row_into` converts with `half`).
- Why: MS MARCO is 8.8M × 256. As f32 that is 9 GB, and B1's build held the input *and* a list-ordered copy, about 19 GB on a 16 GB laptop. Through the trait the build reads one row at a time into a per-thread buffer (`for_each_init` creates the buffer once per worker), so the 4.5 GB f16 file can stay on disk under the page cache.
- Why copy into a caller buffer instead of returning `&[f32]`: an f16 file has no f32 slice to hand out. The copy costs one row of `memcpy` for `Matrix`, against the `nlist` dot products spent on that row.
- What the build still allocates: the training sample as f32 (at most `max_train` = 1M rows, 1 GB at 256-d), and 64 bytes per vector for the top-8 (index, score) pairs of the final assignment (566 MB at 8.8M).

**Optional rows (`IvfParams::store_rows`, default `true`).** The list-ordered f32 copy is only needed by `Ivf::search` (exact scoring inside lists: the B1 baseline and the reference in the tests). The coded path does not read it. With `store_rows = false`, `vecs` is `None` and `Ivf::search` panics with a message that says so.

The stored copy is f32, not f16. With f32 rows, `nprobe = nlist` is bit-identical to exact search on the input (section 7); an f16 copy would halve the memory and turn that equality into an approximation. A build that cannot afford 4 bytes per value should store no rows and take exact scores from the mmap'd file by id (`Rerank::Exact`).

`build` runs up to four timed phases:

1. **Train** centroids (`train_centroids`).
2. **Assign** all N: `top_centroids` on the full base (parallel), then `assign_with_capacity` with `L_max` (serial).
3. **Pack:** `group_by_list`, compute anchors with `list_means`, and (if `store_rows`) copy rows into list order (parallel; each destination row is written by one task). An empty list gets its centroid as its anchor.
4. **Encode** (only if `IvfParams::codes` is set): `Codes::encode` in `src/search.rs` computes tier-1 codes in list order and tier-2 records in id order. It needs only the finished partition, so it can also be called afterwards on an existing `Ivf`; the bench does that to put ten encoders on one partition.

Tier-1 codes are stored as 32-code transposed blocks, each list padded to a whole block, with their own block offsets (`Codes::block_offsets`; B3, see [kernel.md](kernel.md)). `ids` and the scales are not padded: the kernel masks the unused slots of a list's last block by the list length, so a padded slot has no id at all rather than a `u32::MAX` placeholder.

### `Ivf::route` and `Ivf::search`

`route` is stage 1 of both search paths (exact here, coded in `src/search.rs`):

1. Clamp `nprobe` to `1..=nlist`.
2. Score all centroids with `flat::dot` into `Vec<(score, list)>`.
3. If `nprobe < nlist`, `select_nth_unstable_by` moves the best `nprobe` to the front in O(nlist), then truncate. The comparator is (score descending, list index ascending), a strict total order, so the chosen set is unique.
4. Sort the survivors best-first. This does not change the result. It fills the heap with strong candidates early, which threshold pruning (B3) will depend on.

`search` then:

5. Scans each probed list with the stored f32 rows: `top.push(dot(row, q), id)`.
6. Fills in `QueryStats` from three `Instant::now()` readings.

Timing is always on: three clock reads cost tens of nanoseconds against a scan of tens of microseconds or more.

## 3. Why the regret order

The cap means some points will not get their first choice. The question is which ones.

- A point deep inside a cluster has a large gap between its best and second-best centroid. Moving it is expensive: it lands far from its new centroid and queries looking for it will probe the wrong list.
- A point on the boundary between two clusters has a gap near zero. Moving it to its second choice costs almost nothing.
- So let the points with the most to lose choose first. By the time lists fill up, the points still waiting are the boundary points, which are cheap to redirect.

This is the same idea as Vogel's approximation for transportation problems: serve the row with the largest penalty first. It is a greedy heuristic, not an optimal assignment. The optimal version is a min-cost flow, or an auction algorithm (PLAN lists that as a v2 upgrade).

A limitation to state plainly: regret looks only at the top two choices. A point whose first and second lists both fill can still be thrown far.

## 4. Why capacity goes inside the k-means loop

The alternative is plain k-means followed by a cap at assignment time.

- Plain k-means puts centroids where the *unconstrained* clusters are. A dense region gets one centroid and a list several times the mean (2.4–2.7× on dbpedia-100k).
- Capping afterwards evicts that list's overflow into neighbouring lists. Their centroids were fitted without those points, so the evicted points sit far from their centroid and a query for them probes the wrong lists.
- With the cap inside the loop, the update step computes each centroid from a membership that already respects the cap. A dense region that cannot fit in one list overflows into neighbours, those neighbours' centroids move toward it on the next update, and after a few iterations the region is covered by several centroids.

The training log shows this. On dbpedia-100k, nlist 100, slack 1.2, the share of sample points not in their best list falls from 22.6% in iteration 1 to 3.2% in iteration 10, while the mean cosine rises from 0.356 to 0.534.

Measured cost of balance on this data (final assignment over all N): 7–8% of vectors are not in their best list at slack 1.2 and 10–12% at slack 1.05; at most 1.541% are outside their top-8 (nlist 316, slack 1.05).

## 5. Why anchors are un-normalised means

Two different jobs, two different vectors per list:

- **Centroid (unit):** routing. Queries and vectors are compared to it by inner product, and normalising makes the comparison a cosine, with no list favoured for having a longer centroid.
- **Anchor (plain mean):** the reference point for B2's residual codes, which encode `x − anchor`. The plain mean is the point that minimises the summed squared distance to the members, so it gives the smallest residuals to quantise. Normalising it would push it out to the unit sphere, away from the members (the mean of distinct unit vectors always has norm below 1), and every residual would grow.

Anchors are computed from the **final** membership over all N, not from the training sample, because that is the set the residuals will be taken over.

## 6. Determinism

Goal: same seed gives a byte-identical index on any number of threads. A test builds with 1, 2 and 7 threads and compares bit patterns.

- **One seeded PRNG**, used only in serial code, so the sequence of draws is fixed.
- **Parallel steps are pure per-item maps.** `top_centroids`, `list_means` and the row copy each write disjoint output slots from immutable inputs. There is no parallel reduction anywhere, so no floating-point sum whose order depends on scheduling.
- **Order-dependent steps run in a fixed order.** The greedy assignment is serial. Each list's mean is summed in stored order.
- **Every tie has a rule.** Centroid ties go to the lower index; regret ties to the lower id; list-selection ties at query time to the lower list index; score ties in the result to the lower id (`TopK`).

Why it matters: a failing recall number can be reproduced exactly, and two benchmark runs differ only in timing.

## 7. Why `nprobe = nlist` is bit-identical to flat

- The lists partition the ids, so probing all lists visits every vector exactly once.
- Rows are copied bit-for-bit and scored with the same `flat::dot(row, q)`, so each score has the same bits.
- IVF visits vectors in list order, flat in id order. `TopK` keeps the top-k by (score descending, id ascending) regardless of arrival order, so ties at the k-th place resolve identically.

The duplicates test (3,000 rows, 60 distinct integer-valued vectors, k = 70) exists to break this if any of the three stops holding.

## 8. Complexity

`n` = points in the pass (S for training, N for the final pass), `m` = 8, `F` = points that fall back beyond their top-8, `p` = nprobe, `L` = vectors in the probed lists.

| phase | time | parallel | extra memory |
|---|---|---|---|
| sample | O(N + S·dim) | no | 4N bytes (permutation) + S·dim floats |
| `top_centroids` | O(n · nlist · dim) | yes | 8·n·m bytes |
| `assign_with_capacity` | O(n log n + n·m + F · \|open\| · dim) | sort only | O(n + nlist) |
| `group_by_list` | O(n + nlist) | no | O(n + nlist) |
| `list_means` | O(n · dim) | yes | nlist·dim floats |
| k-means total | O(iters · S · nlist · dim) | mostly | as above |
| final pass + pack | O(N · nlist · dim) | mostly | N·dim floats (the list-ordered copy) |
| `search` | O(nlist·dim + nlist + p log p + L·dim + L log k) | no | nlist pairs + k hits |

Notes:

- With S = 64 · nlist, training is **quadratic in nlist**: `iters · 64 · nlist² · dim`. At nlist = 8,800 and dim 256 that is about 1.3 × 10¹³ multiply-adds, minutes on ten cores. The final pass over 8.8M vectors is about 2 × 10¹³. A two-level (hierarchical) k-means is the standard fix if that becomes too slow.
- The `L log k` term in search is a worst case; a candidate only touches the heap when it beats the current k-th score.
- Measured on dbpedia-100k at 256-d (loaded machine, provisional): the whole build takes 0.2–1.6 s. At 3072-d with nlist 100 it takes about 9 s.

## 9. Deviations from PLAN.md, and why

- **`offsets` is `Vec<usize>`, not on-disk `u64`; no 64-byte alignment or mmap.** B1 is in-memory only. The on-disk format arrives with the codes.
- **Build input is any `Rows` source** (since B2): an in-memory f32 matrix or the mmap'd 256-d f16 file PLAN asks for. The list-ordered f32 copy of the rows is optional (`store_rows`); see section 2.
- **`build` returns `Result`** rather than panicking on bad input.
- **`nprobe = 0` is treated as 1.**
- **The sample is floored at `nlist` rows** so initialisation always has enough points.
- **Splitting moves both centroids (±ε)**, not only the new one. If only the copy moved, the two would compete for the same members with the original holding an arbitrary advantage.
- **An empty final list gets its centroid as anchor**, so the anchor array has no undefined rows.
- **Slack 1.5** from PLAN's sweep is covered by tests but was not in the B1 experiment grid.
- **No split on the last k-means iteration** (see section 2).

**T2 (boundary replication), where the build departs from or decides beyond PLAN §2.3 item 4:**

- **The home assignment keeps the cap without β**; only copies use the `(1+β)` room. PLAN's formula is read as the cap *including* copies (§12.2).
- **Anchors exclude copies** (§12.4). PLAN left it open.
- **τ is derived from the budget** and reported; an explicit τ is optional (`Replication::tau`).
- **Both rules copy the same vectors** (smallest margin to the closest second list); the rule picks the destination only (§12.3).
- **A copy whose list is full falls back** to the vector's next candidate with room instead of being dropped.
- **SOAR residuals are taken to the unit centroids**, the adaptation to spherical routing (§12.3).
- **β is not capped at 0.15 in code** (any value in (0, 1]); the README reports β = 1 as an out-of-budget measurement.

## 10. Known limits

- **Fallback cost at scale.** Each fallback point scans `open`. On dbpedia this is negligible (assignment takes about 10 ms). At 8.8M vectors, slack 1.05 and thousands of lists, 1% fallbacks would mean roughly 10⁵ points × thousands of open lists × 256 dims, in serial. If it shows up in the build profile, the fix is to compute a longer candidate list (top-32) for only the points that overflow, in parallel.
  - **Measured in stage 5a** on the first 2M MS MARCO vectors at slack 1.05 (`BuildStats::fallback_time`): 3.6 s of a 79 s build at 1,000 lists, 6.8 s of 240 s at 2,200 lists; 1.4 to 1.5% of vectors fall through. It is bounded at (fraction beyond top-8) × (threads) of the scoring pass, whatever N and nlist. Left serial; the numbers and the argument are in [index_format.md](index_format.md) §7.
- **No lower bound on list size.** The cap is one-sided: at slack 1.2 the smallest list on dbpedia (nlist 100) has 265 vectors against a mean of 990.
- **Sampling noise vs slack.** Centroids are balanced on a sample of 64 rows per list. A list's share of the full data differs from its share of the sample by sampling noise on the order of 1/√64 ≈ 12%, the same size as the slack. This is the likely reason the final pass displaces more vectors (7% at slack 1.2) than the last training iteration did (3%). Not verified; raising `train_sample_per_list` would test it.
- **`search` allocates** (the centroid score vector and the heap). PLAN's zero-allocation rule arrives with the per-worker `Scratch` in B4.
- **Greedy, not optimal.** See section 3.
- **Replication (T2) is capacity-bound where it is wanted.** With slack 1.2 most lists are at the home cap, so each has room for only β·L copies and 37 to 65% of the copies of the closest rule end up outside their closest second list (§12.2). A cap on the *sum* of work rather than per list, or copies that displace home vectors of small regret, would place more of them; not tried.
- **The margin is a weak predictor of routing loss** on MS MARCO (§12.6, README): selecting copies by it is about 1.8× better than random. A selection learned from training queries (which vectors are actually missed) is the obvious alternative; not tried.
- **The serial placement loop reads one row per copy at random.** Under memory pressure (the source file evicted from the page cache) the β = 1 SOAR build spent 183 s there instead of roughly 16 (extrapolated from 2.5 s for 1.33 M copies).

## 11. Likely interview questions

**Why IVF and not HNSW?**
IVF scans contiguous memory, so it pairs well with compact codes and SIMD, its memory overhead is one id per vector, and its cost per query is predictable (centroids plus list sizes). HNSW gives better recall per distance computation but does random memory access, stores a graph that is large next to 32-byte codes, and is harder to bound in the tail. This project's target is tail latency with tiny codes, which favours IVF.

**How do you choose nlist?**
A query costs about `nlist + nprobe · N / nlist` dot products. For fixed nprobe that is minimised near `nlist = √(nprobe · N)`, which is where the √N rule of thumb comes from. In practice centroid scoring is against full-precision vectors while list scanning will be against cheap codes, so the balance point shifts toward larger lists. PLAN sweeps list sizes of 1k, 4k and 10k.

**Why spherical k-means?**
The vectors are unit length and scored by inner product, so cosine is the similarity that matters. Re-normalising centroids keeps the assignment step (argmax of inner product) consistent with the update step and stops a centroid's length from biasing routing. For unit vectors, maximising cosine and minimising Euclidean distance to a unit centroid give the same assignment.

**Why does a big list hurt the tail more than the mean?**
Queries are not spread evenly over lists. A list that holds 2.5× the mean number of vectors also tends to attract more queries, and each of those scans 2.5× the work. On dbpedia at nlist 100, nprobe 1, the unconstrained p99 query scans 2,515 vectors against a mean of 1,181. With slack 1.2 (L_max = 1,188) it is 1,188 against 1,068.

**What does balance cost?**
Recall at a fixed nprobe. On dbpedia, nlist 100, nprobe 8: recall@50 is 0.859 unconstrained, 0.839 at slack 1.2, 0.826 at slack 1.05. Balanced lists also scan fewer vectors at the same nprobe, so the fair comparison is recall at matched work, which the current sweep is too coarse to settle.

**Is the greedy assignment optimal? What would be?**
No. The exact problem is a transportation problem (min-cost flow), cubic-ish in general. Auction algorithms get near-optimal solutions and parallelise. Greedy-by-regret is O(n log n) after the scoring pass, deterministic, and easy to explain. PLAN keeps the auction as a v2 upgrade.

**Why top-8? What if all eight are full?**
Eight covers nearly every point (at most 1.541% fell through on dbpedia, at slack 1.05 with 316 lists) for 64 bytes per point. Points that fall through take the best list that still has room, found by scanning the shrinking `open` set.

**How do you know the index is correct?**
The invariant: probing every list must reproduce exact search bit for bit, including under heavy score ties, for every slack. The bench re-checks it on real data for free: at `nprobe = nlist`, recall@50 against the same-dimension truth must be exactly 1 or the run aborts, which also catches a stale or mismatched truth file. Plus structural tests: the lists partition the ids, no list exceeds `L_max`, slack ∞ equals argmax, anchors equal member means, builds are identical across thread counts, and per-query recall never drops as nprobe grows.

**Why is recall monotone in nprobe?**
List selection uses a strict total order, so the top-p lists are a subset of the top-(p+1) lists. The candidate set only grows, and the top-k of a superset contains every true neighbour the subset's top-k contained.

**How is the build parallel yet deterministic?**
Only per-item maps run in parallel, each writing its own output slot. Anything order-dependent is serial or has a fixed order. See section 6.

**Why copy the vectors instead of storing ids and looking rows up?**
A probe becomes one sequential scan, which the hardware prefetcher handles. Looking rows up by id would be a cache miss per vector. The cost is one extra copy of the data, and after B2 the scanned data is 32-byte codes anyway.

**How do you build over 8.8M vectors on a 16 GB laptop?**
The input is a 4.5 GB f16 file, memory-mapped. The build reads it through the `Rows` trait one row at a time into a per-thread f32 buffer, so the 9 GB f32 matrix never exists. What it keeps in RAM is the training sample (≤ 1 GB), 64 bytes per vector of assignment scratch, and the outputs: ids, 32-byte codes, 132-byte tier-2 records. The list-ordered f32 copy is switched off (`store_rows = false`).

**What happens with duplicate vectors?**
Duplicates tie on every score. They sort by id in the regret order, and the capacity rule may place them in different lists. Search still returns them in id order because `TopK` breaks ties by id. The duplicates test covers exactly this.

**Where does the time go in a query?**
Two stages, both recorded per query: centroid scoring (`nlist · dim`, fixed) and the list scan (`L · dim`, varies with list sizes). At nlist 100 the scan dominates by two orders of magnitude at nprobe 16. At nlist ≈ 8.8k and 256-d the centroid stage is 2.25M multiply-adds per query and stops being negligible, which is why it has its own timer.

**What would you change at 1B vectors?**
Hierarchical k-means for training; the centroid stage needs its own index or quantised centroids; the serial assignment pass would be sharded; and the layout would be memory-mapped per shard (PLAN §2.3 item 6).

## 12. Boundary replication (T2)

PLAN §2.3 item 4. Code: section "7. Boundary replication" of `src/ivf.rs` (`plan_copies`, `group_with_copies`, `Ivf::replicate`), the dedup in `src/search.rs` ([search.md](search.md) §7), format version 2 ([index_format.md](index_format.md)). Results: the T2 section of the [README](../../README.md).

### 12.1 The problem and the rule

- A query probes the `nprobe` lists whose centroids score highest. A true neighbour x is lost when its list is not among them. B5 measured that this, not the codes, sets recall on MS MARCO: 0.9696 of the true top-50 are reachable at nprobe 256, and the pipeline returns 0.9547.
- A vector on the border of two lists has `s(x, ĉ_home) ≈ s(x, ĉ_second)`. A query near it can just as well rank the second list first and stop before the home list.
- **Rule:** store x a second time, in list j ≠ home, when `s(x, ĉ_j) ≥ s(x, ĉ_home) − τ`. At most `R = 2` lists per vector (`MAX_LISTS`), at most `⌊β·N⌋` copies in total.
- **τ is derived, not given.** Every vector gets a **margin** `s_home − s_second`, where `s_second` is its best centroid that is not the home list. The vectors are sorted by (margin, id) and copied in that order until the budget is spent. The margin of the last copy is the τ the build realised; it is printed and stored in the manifest. `Replication::tau` (`build-index --replicate-tau`) can cap it explicitly; the budget still applies.
- **Negative margins exist and come first.** A vector the capacity rule pushed out of its best list (7.06% of MS MARCO at slack 1.2) has `s_home < s_second`. Copying it back into its best list is the most obviously useful copy there is.

```text
margin = s_home − s_second        (per vector, from the top-8 scores the assignment already computed)

   < 0     displaced by the capacity rule: the best list was full
   ≈ 0     on a border
   large   deep inside its list

copy the ⌊β·N⌋ smallest;  τ = the largest margin among them
```

On MS MARCO (2,200 lists, slack 1.2): β = 0.05 gives τ = −0.0026 (the whole budget goes to displaced vectors and does not even cover them), β = 0.10 gives τ = +0.0024, β = 0.15 gives τ = +0.0052. For scale: the mean cosine to the home centroid is 0.714.

### 12.2 Capacity: the home assignment does not change

- The home assignment runs exactly as without replication, under `⌈slack·N/nlist⌉` (4,823 on MS MARCO).
- Copies then fill lists up to `L_max = ⌈slack·(1+β)·N/nlist⌉` (5,306 at β = 0.10). PLAN's formula, read as "the cap *including* copies".
- So every list, even one full of home vectors, has room for `β·slack·N/nlist` copies (483), and no list exceeds `L_max`: the bound on one probe's work is kept, just 1+β higher.
- **Why not assign homes under the larger cap?** Then the dense lists would fill up to `L_max` with home vectors and have no room for copies exactly where borders are crowded; and the home partition would differ from the unreplicated one, so a comparison would mix two effects.
- **When the chosen list is full,** the copy goes to the vector's next-best candidate with room (its top-8 centroids minus the home list). If none has room the vector is skipped (`skipped_full`) and the budget passes to the next margin.
- **This matters in practice.** With slack 1.2 the median list is at the home cap, so most lists have exactly 483 free slots, and displaced vectors, who come first, all want the same full lists. At β = 0.10 half of the copies of the "closest" rule (439,360 of 884,182) end up in a list that is not their closest second list, and 31,885 vectors are skipped. The manifest reports both numbers (`not_closest`, `skipped_full`).

### 12.3 Which second list: closest or SOAR

Candidates are the vector's top-8 centroids (already computed for the assignment) minus its home list.

**Closest** takes them in score order.

**SOAR** (Sun et al., *SOAR: Improved Indexing for Approximate Nearest Neighbor Search*, arXiv 2404.00774) orders them by

```text
loss(j) = ‖r′‖² + λ · ⟨r′, r̂⟩²        r = x − ĉ_home,   r̂ = r / ‖r‖,   r′ = x − ĉ_j,   λ = 1
```

Why this is the right penalty, in our terms:

- The routing score of list j for a query q is `⟨q, ĉ_j⟩`, and `⟨q, x⟩ = ⟨q, ĉ_j⟩ + ⟨q, r_j⟩`. So `⟨q, r_j⟩` is how much the centroid *under-states* x for this query.
- The home list fails to be probed for the queries with a large `⟨q, r⟩`: queries that point along r.
- A second list whose residual r′ is parallel to r is under-stated for the *same* queries. The copy is in a list that fails exactly when the home list fails, and buys nothing.
- A second list with r′ orthogonal to r fails for other queries. SOAR therefore pays `λ·⟨r′, r̂⟩²` (the squared length of r′ along r) on top of the plain distance `‖r′‖²`.

**The adaptation to spherical routing.** The paper states the loss for Euclidean k-means centroids and maximum-inner-product queries. Here the centroids are unit vectors and the vectors are (f16-rounded) unit vectors, and three things follow:

- The residuals are taken to the **unit centroid** ĉ, not to the anchor (the un-normalised mean). Lists are ranked by `⟨q, ĉ⟩`, so `x − ĉ` is the vector whose inner product with q is the routing error. The anchor is the reference of the *codes*; it plays no part in routing.
- For unit x and ĉ, `‖x − ĉ_j‖² = 2 − 2·s(x, ĉ_j)`. The first term of the loss is the closest rule in another unit, so **λ = 0 is exactly "closest"** (tested, up to floating-point near-ties) and λ interpolates away from it.
- Both residuals contain x's own offset from the centroid cloud, so they are strongly parallel whatever the rule: mean `|cos(r, r′)|` is 0.68 under the closest rule and 0.60 under SOAR on MS MARCO. SOAR moves the second list of about half the vectors, but it cannot make the residuals orthogonal.

**Vector by vector, SOAR never picks a more parallel list than closest.** If SOAR picks j where closest picks k, then `‖r′_j‖² ≥ ‖r′_k‖²` (k is the closest) and `loss(j) ≤ loss(k)`, so `⟨r′_j, r̂⟩² ≤ ⟨r′_k, r̂⟩²`: a smaller projection over a larger norm, hence a smaller cosine. The SOAR sanity test asserts this per vector on synthetic data with unconstrained lists.

**The same vectors are copied under both rules.** The margin that ranks the vectors is always the margin to the *closest* second list; the rule only decides the destination. That makes closest-vs-SOAR a comparison of one decision. (The alternative, ranking SOAR's vectors by their margin to SOAR's list, would change the copied set as well.)

### 12.4 What does not change: anchors, `list_of`, tier 2

- `list_of[id]` stays the **home** list. A position j of list c is a copy exactly when `list_of[ids[j]] != c`; nothing else records it.
- **Anchors are the mean of each list's home members. Copies do not count.** PLAN left this open. The reasons for "home only":
  - The residual tier-2 record of a vector is `x − anchor(home)`. With home-only anchors that anchor is the mean of exactly the vectors encoded against it in tier 2, as before.
  - Nothing about the unreplicated index moves: centroids, home lists, anchors and all of tier 2 are byte-identical (tested), so the replicated index *is* the baseline plus codes, an A/B between the two isolates the copies, and replication can be added to or removed from a finished partition (`Ivf::replicate`, `build-index --reuse-partition DIR --replicate β`) for one scoring pass instead of a k-means.
  - The cost: a copy's tier-1 residual `x − anchor(j)` is slightly longer than it would be against a mean that included the copies. Copies are at most β/(1+β) of a list and sit on its borders in every direction, so the shift would be small; and α′ absorbs the length of each code's residual anyway.
- **Each copy has its own tier-1 code and α′**, the residual to the anchor of the list it sits in (`Codes::encode` finds a position's list from `offsets`, not from `list_of`). Tested by recomputing every code of a replicated index from the raw vectors.
- **Tier 2 is by id: one record per vector**, whatever the number of lists that hold it.
- Inside each list, ids stay strictly increasing (home vectors and copies merged; one sort per list after the copies are appended).

### 12.5 Complexity and determinism

- Margins: a parallel per-vector map over the top-8 scores that already exist (plus one dot product for the 0.2% whose home list is beyond their top-8).
- Order: one parallel sort of N (margin, id) pairs, a strict total order.
- Placement: serial, in that order, because each decision depends on the room left by the earlier ones. One row read and about `8 · dim` multiply-adds per copy; 0.4 to 2.7 s for 0.44 to 1.33 M copies on MS MARCO.
- Extra memory while it runs: 8 B per vector (margin, order) and 8 B per copy, next to the 64 B per vector of top-8 scores. `build-index --estimate` includes it.
- The result does not depend on the thread count (tested with 1, 2 and 7 threads).
- `Ivf::replicate` on a finished index needs the top-8 scores again: one scoring pass (67 to 113 s on MS MARCO on a shared laptop, by far the largest part), then the same code. It produces exactly the lists `Ivf::build` produces with the same parameters (tested).

### 12.6 Result on MS MARCO, in one paragraph

Full tables: README, "T2: boundary replication". On the B5 default partition (2,200 lists, slack 1.2), dev queries, k′ = 2,000: the unreplicated index reaches recall@50 0.95 at nprobe 220 (891,714 codes). With β = 0.05 / 0.10 / 0.15 the SOAR variant reaches it at nprobe 212 / 200 / 192, scanning 904,192 / 895,127 / 899,951 codes: **fewer probes, the same work** (the closest rule: 1.4 to 3.1% more work). At recall 0.85 to 0.90 SOAR at β ≥ 0.10 saves 4 to 7% of the codes. Routing recall at equal nprobe rises by 0.1 to 1.7 points. At β = 1, outside PLAN's memory cap, SOAR saves 15% at the 0.95 line and the closest rule costs 3%. The reason (`scripts/t2_oracle.py`): a true neighbour is missed at nearly the same rate whatever its vector's margin, so the smallest margins are only about 1.8× better copies than average, and an average copy is worth one more code of probing.

### 12.7 The exact-rows path

`Ivf::search` (f32 rows inside lists, the B1 reference) would push a replicated vector twice. Its two exact scores are the same bits, so there is nothing to compare: a copy is skipped when its home list is probed too (one `list_of` lookup per copy and a `probed` flag per list). With `nprobe = nlist` the result is still bit-identical to flat search, heavy ties included (tested). The coded path cannot afford a random `list_of` read per accepted candidate and dedups by sorting instead ([search.md](search.md) §7).

### 12.8 Tests

| test | what it pins down |
|---|---|
| `replication_stores_each_vector_in_one_or_two_lists_within_budget_and_capacity` | every vector in 1..=2 lists, once at home; copies ≤ ⌊β·N⌋ and the budget is accounted for (copied + skipped); home lists ≤ the home cap, lists ≤ `L_max` (caps written out by hand); centroids, anchors, `list_of` bit-identical to the unreplicated build; rows travel with positions; a copy is within the vector's top-8 lists |
| `copies_are_the_smallest_margins` | with unconstrained lists the copied set is exactly the ⌊β·N⌋ smallest margins, τ is the largest of them, closest = the best non-home centroid; an explicit τ stops earlier |
| `a_vector_pushed_out_of_its_best_list_is_copied_back_first` | displaced vectors (negative margin) are served before border vectors |
| `soar_picks_second_lists_with_less_parallel_residuals` | same vectors copied under both rules; per vector SOAR's `\|cos(r, r′)\|` ≤ closest's; lower on average; SOAR's lists score lower (the price); λ = 0 is the closest rule |
| `exhaustive_probe_with_replication_is_bit_identical_to_flat` | the exact-rows path with copies, random and heavily tied data; no id twice at partial probes |
| `replication_only_adds_to_what_a_probe_finds` | per query and nprobe, recall ≥ the unreplicated index (same probes, supersets) |
| `replicate_on_a_finished_partition_equals_building_with_replication` | `Ivf::replicate` = `Ivf::build` with replication; switching the rule and removing the copies start from the home partition |
| `replication_is_deterministic_across_threads`, `bad_replication_parameters_are_clear_errors`, `build_memory_estimate_with_replication` | as named |

### 12.9 Questions an interviewer might ask

**Why would storing a vector twice help recall?**
Routing recall is the share of true neighbours whose list is probed. A neighbour stored in two lists is reachable when either is probed. The gain of one copy is the probability that the second list is probed and the home list is not.

**Why not just probe more lists?**
That is the right baseline, and the honest answer on this data is: within the budget PLAN allows, replication is about as good as probing more lists, not clearly better. A copy costs one code in every query that probes its list, like a longer list does. On MS MARCO the gain of a copy is nearly the same for every vector (missing a neighbour at nprobe 64 happens to 16% of border vectors and 4% of the deepest ones; the gain of a copy is 7% against 1.4%), so "copy the smallest margins" picks copies only about 1.8× better than average, and the average copy is worth about what doubling the probes is worth for that vector. Capacity then sends half the copies to a worse list. The measured result is in the README; the diagnostic is `scripts/t2_oracle.py`.

**Where does replication pay, then?**
When the second copy is cheap relative to the probes it saves: at β = 1 (every vector twice, SOAR's setting), where SOAR's choice of list is worth clearly more than the closest one; in indexes whose lists are not capacity-bound; and where probes are expensive in themselves (a disk read or a network hop per list, as in SPANN or DiskANN-style systems). Here a probe is a sequential scan of in-memory codes, so only codes count.

**Why R = 2 and not more?**
Each further copy is in a worse list (lower probability of being probed when the others are not) at the same price. PLAN fixes R = 2; the format's `max_lists` field and the loader's two bitmaps are where a larger R would start.

**What is the SOAR loss, and what does λ do?**
`‖r′‖² + λ·⟨r′, r̂⟩²`: distance to the second centroid plus a penalty on the component of the second residual along the first. λ = 0 is the closest list; larger λ trades distance for orthogonality. The paper's and our default is 1.

**How did you adapt SOAR to cosine routing?**
Residuals to the unit centroids (the vectors that routing compares the query with), not to the anchors. For unit vectors the first term is the closest rule, so the adaptation degrades gracefully to it.

**Why do displaced vectors come first?**
Their margin is negative: their best list is not their home list. That is the largest routing error a single copy can remove. It also means that at β = 0.05 the whole budget goes to undoing the balance constraint for the worst-placed 5% of the vectors, which B5's slack sweep already showed is worth little.

**Why are copies not counted in the anchor?**
See 12.4: so that tier 2 and the home codes are untouched and replication is purely additive. The loss is a slightly longer residual for the copies.

**How does the capacity bound survive replication?**
The home cap is unchanged and copies are admitted only while a list is below `⌈slack·(1+β)·N/nlist⌉`. A probe therefore scans at most 1+β times what it could scan before, whatever the data; on MS MARCO codes p99/p50 at fixed nprobe stays where it was.

**What does a copy cost in memory?**
One tier-1 code, one α′, one id: 38 B. Hot memory per vector goes from 38.1 B to 38.1·(1+β): 41.9 B at β = 0.10, 43.8 B at β = 0.15, inside PLAN's 45 B cap. Tier 2 and `list_of` do not grow.

**How is the query side kept correct?**
A vector can now be among the candidates twice. The scan keeps more candidates, the rerank stage sorts them by id, keeps the best estimate of each and reranks at most k′ distinct ones. With every list probed and an exact rerank the result is flat search, bit for bit (tested on built and on loaded indexes). Details in [search.md](search.md) §7.
