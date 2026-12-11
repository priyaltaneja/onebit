# `src/batch.rs` explained: the burst-batched scan

Milestone T4. Spec: [PLAN.md](../../PLAN.md) §5 (the T4 paragraph: gate, design constraints, exit). Results: the T4 section of the [README](../../README.md). The single-query pipeline this builds on: [search.md](search.md). The block kernel: [kernel.md](kernel.md). Where the overlap numbers come from: [workloads.md](../workloads.md) §6.

- `src/batch.rs`: `RoundScratch`, `RoundStats`, `Searcher::search_round`, the probe-set inversion and the union cap.
- `src/kernel.rs`: `Kernel::scan_list_round` and `RoundLoop` (the three loop nests), the NEON `score_block_multi`.
- `src/search.rs`: `round_prepare`, `round_reference`, `round_finish`, the per-query halves of `route_and_scan` cut at the shared scan.
- `src/engine.rs`: `Engine::search_round` (default: a loop over `search`) and `BatchedEngine`.
- `src/bin/roundbench.rs`, `scripts/t4_roundbench.py`: the microbenchmark.
- `tests/zero_alloc.rs`: the round path does not allocate.

Every time in this document was taken on an Apple M5 laptop **on battery**, with another build and test job running on the machine. Times are **provisional** (`ONEBIT_ALLOW_DIRTY_MACHINE=1`; the run records it). Work counters, sharing fractions and the bit-identity are deterministic.

## 1. The idea in six sentences

1. An agent step sends `w` sub-queries at once (a *round*), and the round is done when its slowest sub-query is.
2. Sub-queries of one step are about one topic, so they probe many of the same lists: at nlist 2200 and nprobe 220, eight decomposed sub-queries make 1,760 list visits to about 650 distinct lists (63% shared).
3. Unbatched, each visit reads the list from memory again: 130 KB of codes, 8 KB of scales, 16 KB of ids.
4. `search_round` inverts the probe sets (list → the queries that probe it) and walks each distinct list **once**, scoring every 32-code block for each interested query while the block is in L1, or for four queries at a time while each of its 64 nibble vectors is in a register.
5. Each query keeps its own lookup tables, its own `⟨q, anchor⟩`, its own collector and threshold; nothing a query computes depends on another query, so every query's result is bit-identical to running it alone.
6. What is shared is memory traffic and the nibble split, not the table lookups: the scan still does `w·nprobe` lists' worth of lookups, which is why the time saved (§8) is far smaller than the loads saved.

## 2. The round, step by step

```text
search_round(queries[0..w], params, round)

  for each query i                                    (per query, as `search`)
      route:   score 2,200 centroids, select and sort the budget's cap     → per[i].probes()
      tables:  64 × 16 bytes from the (rotated) query                       → luts[i]
      collectors[i].reset(⌈k′·widen⌉)

  repeat until every query is in a group:             (the union cap, §5)
      group = the longest run of consecutive queries whose probe sets
              cover at most max_union_lists distinct lists
      invert(group):   union   = the group's distinct lists, in scan order
                       members = for each union list, the queries that probe it
      for each list of union:                         (the shared scan)
          for each member m:  s_m[m] = ⟨q_m, anchor(list)⟩       one dot product per (query, list)
          kernel.scan_list_round(luts, collectors, members, s_m, blocks, scales, ids)
      for each query i of the group                   (per query, as `search`)
          candidates ← collectors[i].finish()
          dedup (replicated index), rerank with tier 2, best k             → per[i].hits()
```

**The per-query state** is a full `Scratch` per slot of the round (`RoundScratch::per`): routing buffers, anchor dots, candidates, rerank keys, hits, stats. At nlist 2,200 and k′ = 2,000 that is about 150 KB per slot (44 KB of routing and anchor buffers, 64 KB of candidates, keys and the slot's own unused single-query collector, 5 KB of tables, plus the round's collector, `2·k′` u64 = 32 KB, and its 1 KB table), so a worker sized for rounds of 16 holds about 2.4 MB. It is the simple choice: the per-query stages are the unbatched code running on a `Scratch`, not a second implementation.

**The inversion** is two counting passes over the `Σ nprobe` (query, list) pairs, no sort, into preallocated arrays:

| array | size | content |
|---|---|---|
| `slot_of` | `nlist` u32 | list → its position in `union`, or "absent"; reset by walking `union`, not all `nlist` |
| `union` | `min(nlist, max_w·p_cap)` u32 | the distinct lists in scan order |
| `starts` | `union + 1` u32 | CSR offsets into `members` |
| `members` | `max_w·p_cap` u16 | query indices, ascending within a list |

Pass 1 walks the probe lists *rank by rank* (every query's best list, then every query's second, …), appends a list to `union` the first time it is seen and counts its members. A prefix sum turns counts into offsets. Pass 2 drops each query index into its lists' ranges. At w = 8, nprobe 220 this is 1,760 pairs and a few microseconds of a 10 ms round (the prepare stage, inversion included, is 0.316 ms against 0.310 ms unbatched).

**Scan order of the union.** Rank-major order puts a list at the position of the best rank any member gives it, so each query still meets its strong lists early. That matters for work, not for results: a collector's threshold rises fastest when the best candidates arrive first, and a low threshold lets more candidates through to `push`. Measured on the trecrag w = 8 rounds: 28.3 collector compactions per round unbatched (each query in its own best-first order) against 34.5 in the shared scan, i.e. less than one extra quickselect per query. For a single query the order is exactly its own.

**A list with one interested query** is scanned by the unchanged `Kernel::scan_list`. A round whose probe sets are disjoint therefore runs the same kernel calls as the unbatched path, in a different list order, plus the inversion.

**One query** (`w = 1`) does not enter any of this: `search_round` calls `Searcher::search` on slot 0. Indexes whose tier-1 scan is not the lookup-table kernel (the scalar reference estimator, the Hamming presets) have no tables to share and are also answered query by query.

## 3. The loop order

There are three ways to nest "lists, blocks, queries", and `kernel::RoundLoop` has all three so that the choice is a measurement:

| nest | what the 2nd and later queries read | code |
|---|---|---|
| **list-outer**: for each member, scan the whole list | the list from **L2** (130 KB does not fit L1) | `Kernel::scan_list`, unchanged, called `m` times |
| **block-outer**: for each 1 KB block, score it for each member | the block from **L1** | `score_block`, unchanged, called `m` times per block |
| **interleaved**: block-outer, members four (then two) at a time; for each of the block's 64 nibble positions, load the 16-byte vector and split it into low and high nibbles **once**, then look it up in each of the four queries' tables | the nibble vectors from **registers** | `neon::score_block_multi`: one integer pass for `N` queries, then `N` float stages |

The integer stage of the single-query kernel does, per nibble position: load 16 code bytes, AND, shift (the split), load the table, two `TBL`, four widening adds: ten operations, of which the first three do not depend on the query. Interleaving four queries does them once instead of four times, so a member of a full group costs 7.75 operations per position instead of 10. The four queries' sixteen u16 accumulators, the two index vectors and the temporaries fit the 32 NEON registers; eight queries (32 accumulators) would not, which is why the group is four.

Measured on the real index, w = 8, nprobe 220, k′ = 2,000, ms per round (time saved against unbatched in brackets; §8 has every row):

| rounds | threads | unbatched | list-outer | block-outer | interleaved |
|---|---|---|---|---|---|
| trecrag, real (63% of list visits shared) | 1 | 10.20 | 9.92 (2.7%) | 9.81 (3.8%) | **8.82 (13.6%)** |
| bcp, real (66%) | 1 | 10.15 | 9.97 (1.8%) | 9.85 (3.0%) | **8.80 (13.3%)** |
| trecrag, real | 4 at once | 14.03 | 13.18 (6.1%) | 13.09 (6.7%) | **11.81 (15.8%)** |

**Decision: interleaved** (`RoundLoop::Interleaved`, the default). List-outer and block-outer share only memory loads, and on this machine that is worth 2 to 4% of a single-thread round at w = 8: the tier-1 scan runs at about 1.3 ns per code (0.77 G codes/s, 25 GB/s of code bytes), the lists are read sequentially, and the hardware prefetcher keeps up, so a list coming from DRAM instead of cache costs little. The scan is bound by its table lookups. The interleaved nest is the only one that removes arithmetic, and it is where most of the saving comes from. With four threads scanning at once the memory side matters somewhat more (the unbatched round slows from 10.2 to 14.0 ms per thread as the threads compete for bandwidth and for the performance cores) and shared loads alone are worth 6 to 7%; the laps of that table spread by ±6%, so only the interleaved column is clearly separated from unbatched there.

The AVX2 and scalar kernels implement block-outer only (an interleaved AVX2 nest belongs to P2, where it can be measured). `RoundLoop::Interleaved` on those kernels runs block-outer.

## 4. Exactness: why every query's result is bit-identical

Claim: for every query `i` of a round, `round.hits(i)` equals `Searcher::search(q_i, params)`: same ids, same score bits, same order. The argument has four steps; each is a test.

**Step 1: the same inputs reach the scan.** Routing, the rotation and the lookup tables are computed per query by the same code on the same query (`round_prepare` calls `Searcher::route` and `LutF32::fill` / `LutU8::requantise` as `route_and_scan` does). `⟨q, anchor⟩` is the same `dot(reference_row, q)` (`round_reference`). So query `i` has the same probe list, the same tables and the same exact term per list as alone. *(Test: `assert_round_is_exact` compares `probes()`.)*

**Step 2: for each list, the collector is offered the same candidates.** `scan_list_round` gives member `m`'s sink exactly what `scan_list` gives it alone: the same scores, bit for bit, for the same ids in the same slot order, filtered by that sink's own threshold read once per block. The scores are the same because a score is `fma(α′, fma(Δ, acc, C), s_m)` with `acc` an integer sum of table bytes: the interleaved nest adds the same bytes into the same u16 lanes (integer addition, exact in any order), and then runs the same two fused multiply-adds, which IEEE 754 rounds correctly, so there is one right answer. *(Test: `round_kernels_are_bit_identical_to_single` records every push of every member with a tape sink, for every kernel, every nest, 1 to 11 members, four dimensions and seven list lengths, and compares with `scan_list`.)*

**Step 3: the order of the lists does not matter.** This is the one place where the round differs from the single query: query `i` meets its lists in the union's order, not its own best-first order, so its collector's threshold takes different values on the way and different candidates are filtered early. The final content is the same, because the collector is exact for any push order ([`collect.rs`](../../src/collect.rs), "Exactness"):

- candidates are ordered by a *strict total order* (score descending, id ascending, as one u64 key), so "the best `k′` of a multiset of candidates" is one definite multiset;
- a candidate is dropped only when `k′` candidates that beat it are known (it fell below the `k′`-th of a full buffer, or below a threshold that was the `k′`-th best of an earlier buffer);
- so no member of the true top `k′` is ever dropped, and `finish` selects exactly them.

The kernel's float pre-filter (`score >= threshold`) is a superset of the collector's exact test (`key >= threshold_key`), with a stale threshold at worst, so it never removes a candidate the collector would keep ([kernel.md](kernel.md) §8). Hence after the shared scan, collector `i` holds the same multiset of `(score, id)` as after the single scan. *(Tests: `collect::tests::equals_topk` and the tie tests, for any push order; `round_kernels_fill_collectors_like_the_single_scan`; and `assert_round_is_exact` compares the candidate sets.)*

On a replicated index the same vector can be offered twice (two lists, two estimates). That changes nothing here: the two are two different candidates of the multiset (or two equal keys, which a multiset holds twice), and the collector is widened exactly as in the single query.

**Step 4: everything after the collector is a function of that multiset.** The candidates leave the collector in an unspecified order when no sorted order is needed, and that order *does* differ between the two paths. It does not reach the result:

- with a rerank (tier 2 or exact rows), each candidate is re-scored on its own (its record, its list's `⟨q, anchor⟩`, both independent of the other candidates and of the order), the keys are selected and sorted by the strict total order, and the best `k` come out in one definite order;
- with dedup, the candidates are first sorted by (id, score), one per id is kept and the best `k′` by the total order are selected: again a function of the multiset;
- with no rerank and no dedup, the collector is asked for sorted output.

*(Test: `rounds_are_bit_identical_to_single_queries`, a property test over fixture (plain, replicated closest, replicated SOAR), all ten encoder presets, w ∈ {1, 2, 3, 8, 16, 32}, overlapping / disjoint / repeated queries, fixed and ε budgets from 1 list to all, k′ from 1 to beyond N, k, the three rerank modes, forced dedup, the three loop nests, the scalar kernel, the union cap, and a cold or warm, under- or correctly-sized scratch. It compares hits (ids and score bits), candidate sets, probes and work counters. Two deliberate bugs, each a one-line change, were used to check that it can fail: giving the interleaved kernel member 0's exact term, and dropping the last member of every list. Both fail four tests.)*

What is *not* identical: the order of `Scratch::candidates()` in unsorted mode, the number of collector compactions, and the stage times.

## 5. Bounded work: the union cap

Batching turns `w` small scans into one long one. Two things grow with the union: the time one worker is occupied without a break, and the footprint of the inversion. `RoundScratch::max_union_lists` bounds both:

- Groups are formed greedily over the queries in the order given: add the next query while the group's probe sets cover at most `max_union_lists` distinct lists; otherwise close the group and start the next with that query.
- Each group gets its own inversion and shared scan. A query that fits with no other (or probes more than the cap by itself) is a group of one and is scanned by the single-query kernel, in its own best-first order: the unbatched scan.
- The cap changes no result (it is part of the property test) and the round's counters say what happened: `groups`, `batched_queries`, `list_loads`.

The default is no cap. The union of a round can never exceed `nlist`, and `w·p_cap` pairs is what the buffers are sized for either way. What the cap is *for* is the load generator: a worker that takes a round of 16 scans about 830 distinct lists and is busy for the length of a dozen single queries, and nothing queued behind it can start. The cap (or giving each worker only part of the round, §7) trades sharing for that.

*(Test: `the_union_cap_splits_the_round` replays the greedy split from the probe sets alone and checks groups, loads and batched queries for seven caps, including "every query alone" and "one group".)*

## 6. Zero allocation

`RoundScratch::new(searcher, max_w, p_cap, k′, k)` allocates everything: `max_w` per-query scratches sized for `k′` and `k`, `max_w` tables and collectors of `2·⌈k′·widen⌉`, and the inversion arrays for `max_w·p_cap` pairs. A round within those bounds makes no allocator call, the first round included. A round beyond one of them (wider, more probes, larger `k′`) grows the buffers once, like `Scratch::reserve`, and later rounds of that size allocate nothing.

`tests/zero_alloc.rs` (the counting allocator of B4) asserts it: every `search_round` in 27 rounds × 2 passes × 3 loop nests × 3 union caps makes zero allocations and zero frees and leaves every capacity of the round scratch unchanged (the snapshot covers each slot's `Scratch` and collector), for nine parameter sets, every encoder preset, the scalar kernel, replicated indexes, a memory-mapped index, and through `BatchedEngine` with no warm-up. One more test checks the other direction: an undersized scratch is *seen* allocating, once.

The test caught a real bug on its first run: the collectors were created with capacity 1 and grown by the first shared scan.

## 7. The engine hook, and what the load generator has to do

```rust
trait Engine {
    fn search(&self, q: &[f32], k: usize, scratch: &mut Self::Scratch, rec: &mut WorkRecord) -> usize;

    /// Default: a loop over `search`.
    fn search_round(&self, queries: &[&[f32]], k: usize, scratch: &mut Self::Scratch, recs: &mut [WorkRecord]) -> usize;
}
```

- **`CodedEngine`** keeps the default: it answers a round one query after the other. It is the unbatched arm.
- **`BatchedEngine { searcher, params, max_w, max_union_lists }`** overrides it with `Searcher::search_round`. Its scratch is a `RoundScratch`; its `search` is `Searcher::search` on slot 0. It is a second adapter rather than an override on `CodedEngine` because the per-worker state has another type, and a trait's associated type cannot differ per method.
- The two engines return the same results and the same per-query work counters for the same calls, so a run with one and a run with the other differ in the scan and in nothing else. `recs[i].scan_ns` of a batched round is the query's share of the shared scan by codes scored; the shares add up to the scan time.

What the load generator (T1's `src/loadgen.rs`) needs. **All five are now built** (`load --group G --engine batched`; design, tests, prediction and run commands in docs/eval.md §7c). The timed grid is still to run. The list as it was written before the integration:

1. **Hand a worker several sub-queries of one round at once.** Today a worker pops one sub-query. For T4 it pops up to `g` sub-queries *of the same round that are already in the queue* and calls `engine.search_round`. It must not wait for more to arrive: no window (PLAN §5). With burst arrival all `w` are in the queue at the same instant, so this is a pop-many, not a timer.
2. **Choose `g`, the group size per worker.** This is the real design question, and it is a scheduling one. Handing the whole round to one worker maximises sharing and serialises the round: with idle workers, eight sub-queries on four workers finish in two service times unbatched, and in about seven on one worker batched (eight, less the saving). Batching only pays when workers are scarce, which is exactly the regime E3 found the tail in (queue wait 96 to 100% of the slowest 0.1%). A reasonable first rule: `g = ⌈w / workers⌉` when the queue is empty, the whole round when it is not; or simply sweep `g ∈ {1, 2, 4, 8, w}`. `max_union_lists` is the same knob expressed in lists.
3. **Record completion per sub-query at the instant the round returns.** All sub-queries of a batched group complete together; their latency is the group's. Service time per sub-query is not separable (the shares of `scan_ns` are an attribution, not a measurement).
4. **A reusable `Vec<&[f32]>`-shaped buffer per worker** for the round's query references and one of `WorkRecord`s, so the timed path stays allocation-free. (`&[&[f32]]` borrows the query matrix; a per-worker `Vec` cleared and refilled each round keeps its capacity.)
5. **Arms.** `--engine coded` with rounds through the default `search_round` (control) vs `--engine coded-batched`; both on the real rounds and on the shuffled control, at equal offered QPS, with recall@50 and Robustness in every row (they are identical by construction, and the run should show it).

## 8. Measured

`uv run scripts/t4_roundbench.py` (the `roundbench` binary; real index `msmarco_n2200_s1.2_b6`, 8.8 M vectors, nlist 2,200, 6-bit residual tier 2; the first 105 rounds of each tasks file; k′ = 2,000, k = 50; every arm's hits compared with the unbatched ones bit for bit before timing).

Machine state: DIRTY, provisional: on battery (plug in: battery timings were ~2x off in E3). git 6a0a51b-dirty, kernel neon.

**One thread, nprobe 220, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 4 | 0.442 | 0.446 | 4.91 | 4.78 (2.6%) | 4.73 (3.6%) | 4.42 (10.0%) | 10.8% | 10.0% |
| trecrag, shuffled | 4 | 0.275 | 0.280 | 5.06 | 4.99 (1.3%) | 5.05 (0.2%) | 4.83 (4.6%) | 5.2% | 4.6% |
| trecrag, real | 8 | 0.631 | 0.634 | 10.20 | 9.92 (2.7%) | 9.81 (3.8%) | 8.82 (13.6%) | 14.7% | 13.6% |
| trecrag, shuffled | 8 | 0.454 | 0.459 | 10.42 | 10.19 (2.2%) | 10.07 (3.4%) | 9.46 (9.2%) | 10.0% | 9.2% |
| trecrag, real | 16 | 0.765 | 0.766 | 20.37 | 19.74 (3.1%) | 19.60 (3.8%) | 17.08 (16.2%) | 17.3% | 16.2% |
| trecrag, shuffled | 16 | 0.624 | 0.628 | 20.93 | 20.40 (2.5%) | 20.13 (3.8%) | 18.26 (12.8%) | 13.7% | 12.8% |
| bcp, real | 4 | 0.466 | 0.466 | 5.10 | 5.01 (1.7%) | 4.97 (2.4%) | 4.61 (9.5%) | 10.4% | 9.5% |
| bcp, shuffled | 4 | 0.326 | 0.322 | 5.07 | 5.09 (-0.2%) | 5.05 (0.5%) | 4.82 (5.1%) | 5.7% | 5.1% |
| bcp, real | 8 | 0.656 | 0.654 | 10.15 | 9.97 (1.8%) | 9.85 (3.0%) | 8.80 (13.3%) | 14.4% | 13.3% |
| bcp, shuffled | 8 | 0.511 | 0.505 | 10.43 | 10.35 (0.8%) | 10.17 (2.5%) | 9.40 (9.9%) | 10.7% | 9.9% |
| bcp, real | 16 | 0.787 | 0.785 | 21.12 | 20.13 (4.7%) | 19.66 (6.9%) | 17.25 (18.3%) | 19.5% | 18.3% |
| bcp, shuffled | 16 | 0.660 | 0.653 | 21.69 | 21.04 (3.0%) | 20.64 (4.8%) | 18.68 (13.9%) | 14.7% | 13.9% |

**One thread, nprobe 256, k′ 2000** (ms per round: mean over rounds of the median repeat; shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; loads saved = share of code bytes not loaded again)

| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |
|---|---|---|---|---|---|---|---|---|---|
| trecrag, real | 8 | 0.644 | 0.647 | 10.99 | 10.68 (2.8%) | 10.56 (3.9%) | 9.34 (15.0%) | 15.9% | 15.0% |
| trecrag, shuffled | 8 | 0.481 | 0.487 | 11.31 | 11.10 (1.8%) | 10.86 (3.9%) | 10.11 (10.6%) | 11.3% | 10.6% |
| bcp, real | 8 | 0.666 | 0.664 | 11.02 | 10.56 (4.1%) | 10.43 (5.4%) | 9.26 (15.9%) | 16.8% | 15.9% |
| bcp, shuffled | 8 | 0.532 | 0.526 | 11.34 | 11.08 (2.3%) | 10.89 (4.0%) | 10.08 (11.2%) | 11.8% | 11.2% |

**4 threads at once, nprobe 220** (each thread answers every round, one lap per arm, arms interleaved; ms per round per thread: median lap [fastest, slowest lap], and the time saved vs unbatched)

| rounds | w | unbatched ms | list-outer | block-outer | interleaved | rounds/s unbatched → interleaved |
|---|---|---|---|---|---|---|
| trecrag, real | 8 | 14.03 [13.03, 14.67] | 13.18 [11.64, 13.67] (6.1%) | 13.09 [11.80, 13.55] (6.7%) | 11.81 [10.74, 12.17] (15.8%) | 285 → 339 |
| trecrag, shuffled | 8 | 15.01 [14.05, 17.68] | 14.83 [13.91, 16.92] (1.2%) | 14.62 [13.88, 16.97] (2.6%) | 13.88 [13.12, 16.31] (7.5%) | 267 → 288 |

**w = 1** (`search` vs `search_round` with one query; ms per query, mean over queries of the median repeat; in brackets the lowest and highest per-repeat mean, i.e. each arm's spread against itself)

| queries | nprobe | search | search_round | ratio |
|---|---|---|---|---|
| 840 (trecrag) | 220 | 1.2723 [1.2420, 1.5983] | 1.2811 [1.2359, 1.6484] | 1.0070 |

How to read it:

- **Predicted vs measured sharing.** "shared" is `1 − list loads ÷ list scans`, measured by the engine's own counters over the rounds it answered. It is the gate statistic of `scripts/overlap.py` and agrees with it to the third decimal (0.631 for trecrag w = 8 at nprobe 220, both ways): the engine's routing is the script's routing. "loads saved" is the same thing weighted by list length (code bytes): within 0.6 points either way, because the lists are near-equal in length.
- **Loads saved is not time saved.** At w = 8 the shared scan loads 63 to 65% fewer bytes and the round is 2 to 4% faster with the two nests that share only loads. The interleaved nest reaches 13 to 14% (10% at w = 4, 16 to 18% at w = 16; 15 to 16% at nprobe 256). The scan is compute-bound (§3).
- **The shuffled control is not a zero.** At nprobe 220 unrelated queries share 45% of their list visits, so the control's rounds are batched too and gain two thirds to three quarters of what the real rounds gain (9 to 10% against 13 to 14% at w = 8). The topical overlap of real rounds is worth the difference between the two rows: 3 to 5 points of round time.
- **`w = 1` is unchanged**: `search_round` with one query is `search` (the ratio, 1.007, is far inside each arm's own repeat-to-repeat spread of 1.24 to 1.60 ms).
- **Absolute milliseconds drift between tables** (the nprobe 256 table was taken later, on a cooler machine, and its unbatched rounds are barely slower than nprobe 220's). Compare arms within a row, not rows across tables.

## 9. What is not done

- **No timed load-generator run.** Round p95 / p99 at equal offered QPS, the exit of PLAN §5. The integration of §7 is built and smoke-tested (docs/eval.md §7c, `scripts/t4_runs.py`); the grid waits for AC power. A trace-driven prediction is in `results/t4/whatif.md`. The microbenchmark says the service time of a fully batched round drops by 13 to 14% at w = 8; what that does to the tail depends on `g` and the utilisation, and on a serialised round being worse when workers are idle.
- **No AVX2 interleaved nest**, and the AVX2 block-outer nest is compiled for x86_64 but **has not been run** (this machine has no Rosetta): the kernel tests iterate `Kernel::available()`, so the first `cargo test` on the Linux box covers it.
- **No clean-machine timing.** Battery, another job running.
- **Groups are consecutive runs**, not chosen by overlap. Sorting the queries of a round so that neighbours share most would raise the sharing of a capped round; uncapped it changes nothing.
- **The per-query stages are not batched**: routing (2,200 dot products per query, 3% of the round) and the rerank (4%) run once per query. Scoring the centroids for several queries per pass is the same idea one level up.
- **Tables for a wider group** (eight queries per pass) would need the accumulators in memory.

## 10. Questions an interviewer might ask

**Why is this not a waiting window?**
A window delays a query in the hope that a companion arrives: it adds latency to every query to save work on some, and its length is a tuning parameter that trades one tail for another. Here the companions are already there. An agent round is `w` sub-queries issued by one step at one instant; `search_round` takes the queries the caller holds and never waits for one it does not. The latency cost of batching is zero by construction; the only cost is that a group completes together (§7). A windowed variant would be a different system and, per PLAN, a separately labelled row.

**What if sub-queries don't overlap?**
Then every list has one interested query, every list is scanned by the single-query kernel, and the round costs the unbatched scan plus the inversion (two passes over `w·nprobe` integers, a few microseconds at w = 8 against a 10 ms round). The sharing is measured, not assumed: `RoundStats` reports list scans and list loads for every round. On this index it is never near zero at the operating point, because at nprobe 220 a query probes a tenth of all lists and even unrelated queries collide: the shuffled control shares 45%.

**You saved 63% of the list loads and 3% of the time. Why build it?**
Because the gate measured sharing, and sharing was the hypothesis: PLAN's premise was that the scan is memory traffic. The measurement says it is not, on this machine: 1.3 ns per code, sequential reads the prefetcher covers, 25 GB/s per core of code bytes with the lists in DRAM. That is a result worth having in the README next to the gate that passed. The part of the design that does pay is the one that removes arithmetic: one nibble split for four queries. The memory side grows a little with concurrency: four threads scanning at once slow each other by about 40%, and there shared loads alone are worth 6 to 7%.

**How do you know the batched result is exactly the unbatched one, and not just close?**
§4. Per list, each query's collector is offered bit-identical scores (integer sums and two correctly rounded FMAs, the same for every nest), and the collector's content after all lists is the top `k′` by a strict total order whatever the order of the pushes. Everything downstream is a function of that set. Then a property test compares ids and score bits over every width, budget, encoder, rerank mode and replication setting, and two deliberate bugs confirm it can fail.

**Why can the list order differ if thresholds evolve with it?**
The threshold is an optimisation, not part of the answer. It only ever discards a candidate that `k′` better ones have already beaten, so a different order changes *when* a loser is discarded (at the kernel's compare, at `push`, or at a compaction), never *whether*. A worse order costs more pushes: about 20% more compactions here (28 → 34 per round of eight), under 1% of the round.

**Why per-query lookup tables? Couldn't the queries share a table?**
A table is the query: `T_j[n] = Σ_b q_{4j+b}·(2·bit_b(n) − 1)`. Two queries with one table would be one query. What they can share is the *index* into the tables, the code nibbles, and that is what the interleaved nest shares.

**Why four queries per pass, not eight?**
Registers. Each query needs four u16 accumulators (32 slots × 16 bits); four queries need sixteen, plus the two nibble index vectors, the mask and temporaries: about 24 of NEON's 32. Eight queries would spill accumulators to the stack inside the hottest loop. On AVX2 (16 registers) the same reasoning gives two.

**What does the cap protect against?**
A round of 16 at nprobe 220 covers about 830 distinct lists (107 MB of codes) and scores 3,520 lists' worth of blocks: one uninterrupted scan on one worker, about thirteen times as long as a single query. Any query queued behind it waits for all of it. The cap bounds the length of one shared scan in lists; beyond it the round is cut into consecutive groups, and a query that fits with nobody is scanned alone. It changes no result.

**Doesn't one worker doing eight queries make the round slower than eight workers doing one each?**
Yes, when eight workers are idle. Batching reduces *work*, not *latency*, and helps where work is the constraint: a saturated server, where the round's sub-queries would otherwise wait in the queue. That is the regime E3 measured (queue wait is 96 to 100% of the slowest 0.1%). The group size per worker is the knob, and it is the load generator's (§7).

**How is the per-query scan time reported when the scan is shared?**
It is not measured; it is attributed. Reading a clock per block per query would cost more than the block. `scan_ns` of a query in a batched group is the group's scan time times the query's share of the codes scored. The shares sum to the measured total, and the round's own record (`RoundStats`) has the real stage times.

**What happens with an ε-budget, where queries probe different numbers of lists?**
Nothing special. The inversion takes each query's own probe list, whatever its length; the rank-major walk simply runs out of ranks for the shorter ones. The property test draws ε budgets as often as fixed ones.

**Is the shared scan cache-friendlier for the tier-2 rerank too?**
No, and it was not expected to be. Tier 2 is read by id, `k′` records per query, and sub-queries of a round rarely share candidates in the way they share lists. The rerank is per query, unchanged.
