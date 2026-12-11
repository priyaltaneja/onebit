# `src/ivf.rs` explained

Milestone B1: a balanced inverted-file index with exact f32 scoring inside lists. Spec: [PLAN.md](../../PLAN.md) §2.3 and §2.5. Results: the B1 section of the [README](../../README.md).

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
- `Ivf::build` returns `Result<Ivf, IvfError>`. It refuses `nlist == 0`, `N < nlist`, `slack < 1` (or NaN), and N above `u32::MAX`. The check `!(slack >= 1.0)` is written that way on purpose: every comparison with NaN is false, so NaN fails it.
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
- `QueryStats`: `lists_probed`, `codes_scanned`, `largest_list`, `kprime`, `tier2_reads`, `centroid_ns`, `scan_ns`, `rerank_ns`. The caller owns the record and passes `&mut`; `search` overwrites all of it. That matches PLAN §2.5's "write into a preallocated slot" and means recording never allocates. The exact path has no candidate stage, so it leaves `kprime`, `tier2_reads` and `rerank_ns` at zero; the coded path (`src/search.rs`, [quant.md](quant.md)) fills them.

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

## 10. Known limits

- **Fallback cost at scale.** Each fallback point scans `open`. On dbpedia this is negligible (assignment takes about 10 ms). At 8.8M vectors, slack 1.05 and thousands of lists, 1% fallbacks would mean roughly 10⁵ points × thousands of open lists × 256 dims, in serial. If it shows up in the build profile, the fix is to compute a longer candidate list (top-32) for only the points that overflow, in parallel.
  - **Measured in stage 5a** on the first 2M MS MARCO vectors at slack 1.05 (`BuildStats::fallback_time`): 3.6 s of a 79 s build at 1,000 lists, 6.8 s of 240 s at 2,200 lists; 1.4 to 1.5% of vectors fall through. It is bounded at (fraction beyond top-8) × (threads) of the scoring pass, whatever N and nlist. Left serial; the numbers and the argument are in [index_format.md](index_format.md) §7.
- **No lower bound on list size.** The cap is one-sided: at slack 1.2 the smallest list on dbpedia (nlist 100) has 265 vectors against a mean of 990.
- **Sampling noise vs slack.** Centroids are balanced on a sample of 64 rows per list. A list's share of the full data differs from its share of the sample by sampling noise on the order of 1/√64 ≈ 12%, the same size as the slack. This is the likely reason the final pass displaces more vectors (7% at slack 1.2) than the last training iteration did (3%). Not verified; raising `train_sample_per_list` would test it.
- **`search` allocates** (the centroid score vector and the heap). PLAN's zero-allocation rule arrives with the per-worker `Scratch` in B4.
- **Greedy, not optimal.** See section 3.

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
