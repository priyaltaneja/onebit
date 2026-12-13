# `src/search.rs` explained: the allocation-free query pipeline

Milestone B4, with the B4b tier-2 scorer (marked where it changes something). Spec: [PLAN.md](../../PLAN.md) §2.5. Results: the B4 and B4b sections of the [README](../../README.md). What is stored and how it is scored: [quant.md](quant.md). The scan kernel: [kernel.md](kernel.md). The lists: [ivf.md](ivf.md). The probe budget on its own: [budget.md](budget.md).

- `src/search.rs` holds the storage (`Codes`, from B2) and the query path: `Searcher`, `Scratch`, `SearchParams`.
- `src/collect.rs` is the candidate collector the scan fills (`Collector`) and the `Sink` trait the kernel pushes into.
- `src/budget.rs` decides how many lists a query scans.
- `tests/zero_alloc.rs` proves the query path does not allocate.
- `src/engine.rs` (`CodedEngine`) puts the pipeline behind the load generator; `bench … ivfs` measures it.

Every time in this document was taken on an Apple M5 laptop with an embedding job and desktop applications running. Times are **provisional**. Recall, robustness and work counters are deterministic.

## 1. The pipeline on one page

```text
query q (256 floats)
  │
  ├─ 1. route      100 dot products ⟨q, centroid⟩; quickselect the budget's cap of
  │                them to the front; sort only those                 ~3 µs
  ├─ 2. budget     how many of the sorted lists to scan (fixed, or ε-rule)
  ├─ 3. tables     64 lookup tables of 16 bytes, written over the last query's   ~1 µs
  ├─ 4. scan       per list: one exact dot ⟨q, anchor⟩, then the kernel scores
  │                32 codes at a time and appends survivors to the collector   2–3 ns per code
  ├─ 5. select     the collector's best k′ = 500 candidates (not sorted)
  ├─ 6. rerank     (replicated index: sort the ⌈k′·(1+β)⌉ candidates by id, keep each
  │                id's best estimate, cut to the best k′; §7;) score each candidate's
  │                tier-2 record, prefetching 8 ahead; select and sort the top 50   ~0.2 µs per candidate
  └─ 7. stats      one 56-byte record: lists, codes, k′, tier-2 reads, ns per stage
```

The public entry point:

```rust
let searcher = Searcher::new(&ivf, &codes);          // two references, Copy, shared by all threads
let mut scratch = Scratch::with_capacity(&searcher, 500, 50);   // one per worker thread
let params = SearchParams::new(Budget::Fixed(48), 500, 50);     // budget, k′, k

let hits: &[Hit] = searcher.search(q, &params, &mut scratch);   // allocates nothing
let record = scratch.stats;                                     // after the hits are used
```

- `Searcher` is the immutable half: the partition (`Ivf`) and the codes encoded for it. It checks once, in `new`, that the two belong together (the partition fingerprint).
- `Scratch` is the mutable half: every buffer a query writes. One per worker, never shared, so there is no lock anywhere on the query path.
- `SearchParams` is a small `Copy` struct: `budget`, `kprime`, `k`, `rerank` (`Tier2`, `Exact(rows)` or `None`), `dedup`, `prefetch`. On an index with boundary replication (T2) dedup runs whatever the flag says.
- The result is a slice into the scratch. That is why `search` borrows the scratch mutably for as long as the hits are alive: the caller copies out what it needs, then reads `scratch.stats`.

`Codes::scan`, `Codes::rerank` and `Codes::search` (the B2 interface) still exist. They build a `Scratch`, call the same stages and copy the result into a `Vec`. They are for experiments and tests; they allocate and say so.

## 2. `Scratch`, and why zero allocation matters

**The rule** (PLAN §2.5): after warm-up, a query makes no call to the allocator. Not "few". None.

**Why.** An allocation usually costs tens of nanoseconds, which is nothing next to a 200 µs query. The problem is the cases that are not usual:

- `malloc` takes a lock or a slow path when a thread's cache of free blocks runs out or when memory has to come from the OS (a page fault, sometimes a system call).
- Freed blocks from one thread can land in another thread's cache; the allocator then has to move them back, under contention, at a moment nobody chose.
- Each fresh buffer is cold memory. A reused buffer is already in the worker's L1/L2.

None of that shows in a median. It shows at p99.9, and p99.9 is what a fan-out of 16 sub-queries waits for. The measured example in [research.md](../research.md) (headline conclusion 4): Elastic's simdvec work took p99.9 from 237 ms to 30 ms and p99.99 from 9.1 s to 55 ms on 18M MS MARCO vectors by removing per-comparison heap copies. This project measures tail latency; if the baseline allocated, its tail would partly be the allocator's, and every later comparison would be measuring that.

**What is in the scratch.**

| buffer | size | written by |
|---|---|---|
| `centroid_scores` | `nlist` f32 | route |
| `order` | `nlist` u32 | route: the partial-selection buffer. Afterwards `order[..probes]` are the lists to scan |
| `best_scores` | ≤ `nlist` f32 | route: the sorted scores the budget rule reads |
| `anchor_dot`, `touched` | `nlist` f32, ≤ `nlist` u32 | scan and rerank: `⟨q, anchor⟩` per list, at most once per query |
| `rotated` | `dim` f32 | scan, rotated encoders only: `R·q` |
| `luts` | 4 KB of f32 tables + 1 KB of u8 tables at D = 256 | scan |
| `centred`, `q_code`, `code` | `dim` f32, 2 × `dim/8` bytes | the scalar and Hamming reference scans |
| `collector` | `2k′` u64 | scan |
| `candidates` | `k′` × 8 bytes | scan → rerank |
| `keys` | `k′` u64 | rerank |
| `row` | `dim` f32 | exact rerank |
| `hits` | `k` × 8 bytes | the returned slice |
| `stats` | 56 bytes | every stage |

At D = 256, nlist = 100, k′ = 500, k = 50 that is about 25 KB per worker.

**When it allocates.** The buffers sized by the index are allocated in `Scratch::new`. The four sized by the query (`collector`, `candidates`, `keys`, `hits`) are grown at the start of a query that asks for a larger `k′` or `k` than any query before it on that scratch (`Scratch::reserve`, called first thing in `search`; a no-op when the capacity is there), and never shrink.

**They are sized by the parameters' bounds, not by the query's outcome**: `2k′` collector slots, `k′` candidates, `k′` rerank keys, `min(k, k′)` hits. The first version of this code reserved the rerank buffers by the number of candidates the current query had found. That passes any test where every query finds the same number, and fails as soon as one query lands in a short list and the next in a long one: the second outgrows the buffers and allocates. A review caught it; two tests now pin it (lists of very different lengths with one list probed, and lists shorter than `k`). `Scratch::with_capacity(searcher, k′, k)` sizes them up front; `CodedEngine::new_scratch` uses it, so under the load generator not even a worker's first query allocates.

`k′` is clamped before any buffer is sized: at least `k`, at most the number of stored codes. So `kprime = usize::MAX` means "everything" and does not try to allocate 2⁶⁴ slots.

**Things that had to change to get to zero.**

- `LutU8::new` allocated two vectors per query. `LutF32::fill` and `LutU8::requantise` now overwrite tables that live in the scratch; `new` is `zeroed` + `fill`, so both paths run the same code and produce the same bytes.
- Routing allocated its score vector (`Ivf::route` still does, for the exact-rows path).
- The heap and its `into_sorted` vector are gone from the query path (§5).
- The rerank's per-query `vec![NaN; nlist]` of anchor dots is now `anchor_dot` in the scratch, shared with the scan (§7).

**The test** (`tests/zero_alloc.rs`). An integration test, so its `#[global_allocator]` affects no other binary. The allocator forwards to `System` and bumps two counters, allocations (including reallocations) and frees, **per thread**: the test harness runs tests on several threads and allocates on its own. The counters are `thread_local!` `Cell<u64>`s with `const` initialisers, which need no lazy initialisation and have no destructor, so reading them inside the allocator cannot itself allocate.

Each case is run from three different warm-up queries (first, middle, last). After the warm-up on a fresh `Scratch::new`, every query is run three times over in different orders (forwards, backwards, strides of 7), and each run must make 0 allocations and 0 frees inside `search` **and** leave every scratch buffer at the capacity it had after the warm-up (`Scratch::capacities`, a snapshot of all 14). The orders matter because queries differ in how many candidates they find. The hits are checked against the allocating wrapper so the pass is not vacuous. Covered:

- the default encoder with the kernel;
- tier 2 at 4, 5, 6 and 8 bits, direct and residual;
- exact rerank and no rerank;
- fixed budgets (1, 6, all lists) and the ε-rule at four ε and two clamp settings;
- dedup on, prefetch off and beyond the candidate count;
- all ten encoder presets (rotated and Hamming included), each also with the scalar estimator scan;
- `k′` larger than the probed lists hold, `k′` below `k`, `k′ = usize::MAX`;
- lists of very different lengths (clusters from 1/78 to 12/78 of the data, no capacity limit), one list probed, `k′` no list can fill, all three rerank modes with and without dedup;
- lists shorter than `k` (600 vectors in 16 lists, `k` = 50), so queries return fewer than `k` hits;
- a scratch from `with_capacity`: zero on the **first** query;
- `CodedEngine` through the `Engine` trait, with no warm-up.

Two more tests keep the instrument honest: the counter counts a `Vec::with_capacity` as exactly one allocation, and the allocating wrapper `Codes::search` is seen allocating.

## 3. Routing: partial selection

`Searcher::route`:

```rust
for (list, score) in centroid_scores.iter_mut().enumerate() {
    *score = dot(ivf.centroids.row(list), q);
}
let best_first = |a: &u32, b: &u32|
    scores[*b as usize].total_cmp(&scores[*a as usize]).then_with(|| a.cmp(b));
let cap = budget.cap(ivf.nlist);
if cap < ivf.nlist {
    order.select_nth_unstable_by(cap - 1, best_first);
}
order[..cap].sort_unstable_by(best_first);
```

- `order` is an array of list indices. `select_nth_unstable_by(cap − 1, …)` is a quickselect: it rearranges `order` so that position `cap − 1` holds the element that would be there in a full sort, everything before it compares better and everything after worse. Average O(nlist), in place, no allocation.
- Then only the first `cap` entries are sorted: O(cap · log cap). A full sort would be O(nlist · log nlist) and would order lists nobody reads. At nlist = 100 the difference is small (about 3 µs for the whole routing either way, most of it the 100 dot products). At the nlist ≈ 2,200 PLAN plans for MS MARCO, with a cap of 64, it is the difference between ordering 64 entries and ordering 2,200.
- **The order is strict and total**: score descending, ties by lower list index. Two different lists never compare equal. Consequences: the best `cap` are one definite set; "the best p" is a prefix of "the best p + 1" (so recall is monotone in nprobe); and the result is identical on every run and every machine.
- **`order` is never reset to 0, 1, 2, ….** It stays a permutation of the list indices, and since the selection is by a strict total order its result does not depend on which permutation it starts from. A test runs many budgets on one scratch and compares with `Ivf::route` (the B1 routing, which builds its array fresh each time).
- Sorting the prefix also puts the most promising list first in the scan, which fills the collector with strong candidates early and raises its threshold early (§5).

The sorted scores of the prefix go to `best_scores`, the budget rule returns a count `p`, and the lists to scan are `order[..p]`.

## 4. The budget

Details and the measured comparison: [budget.md](budget.md). In short:

```rust
pub enum Budget {
    Fixed(usize),                                         // nprobe
    Epsilon { eps: f32, p_min: usize, p_cap: usize },     // scan while s_j ≥ s_1 − ε, clamped
}
```

- `budget.cap(nlist)` is the most lists the rule can ever return. Routing selects and sorts exactly that many. With lists of at most `L_max` vectors, a query can scan at most `cap · L_max` codes, whatever its vector is.
- `budget.probes(&best_scores)` returns the count, between 1 and `cap`.
- The learned rule (T3) is not built. It needs the same input (the sorted top scores) and returns the same thing (a count), so it will be a third variant and nothing else in the pipeline changes.

## 5. The candidate collector

### 5.1 The problem

The scan keeps the best `k′` of everything it scores. B3 used a binary heap (`TopK`) and measured the consequence: the kernel alone scores 0.50 G codes/s; an nprobe-32-shaped scan into a heap of 500 runs at 0.20. More time went into the heap than into scoring. Every accepted candidate costs a sift of up to `log2(500) ≈ 9` levels, each an unpredictable compare, and in a short scan a few thousand candidates are accepted before the threshold gets tight.

### 5.2 The design (`src/collect.rs`)

```text
buffer of 2k′ slots          threshold = −∞

push(score, id):   worse than the threshold?   drop it
                   otherwise                   append it
                   buffer full (2k′)?          compact

compact:           quickselect the best k′ to the front (O(2k′))
                   forget the other k′
                   threshold ← the k′-th best

finish:            quickselect the best k′ once more; sort them only if asked
```

- An accepted candidate costs one store and one compare.
- A compaction costs one quickselect over `2k′` entries and happens once per `k′` accepted candidates, so the amortised cost per accepted candidate is a small constant instead of `log k′`.
- The kernel reads `threshold()` once per block and masks the 32 scores against it, exactly as it did with the heap. The buffer's threshold is *staler* than a heap's (it only moves at a compaction), so somewhat more candidates get through the mask: about `k′·log2(n/k′)` over a scan of `n` codes in random order, against `k′·ln(n/k′)` for the heap, 1.44 times as many. Each costs far less.

The kernel is generic over a small trait, so both collectors run behind the same scan loop and can be measured against each other:

```rust
pub trait Sink {
    fn threshold(&self) -> f32;
    fn push(&mut self, score: f32, id: u32);
}
```

### 5.3 Why the result is exact

Claim: `finish` returns exactly the top `k′` by (score descending, id ascending), the set and order `TopK` gives, whatever order the candidates were pushed in.

1. **The order is a strict total order.** Ties in score are broken by id, and a (score, id) pair is never equal to a different one. So "the best `k′` of a set" is one well-defined set.
2. **A candidate is only discarded when `k′` candidates that beat it are known.**
   - At a compaction it ranked below the `k′`-th of the buffer: the `k′` kept ones beat it.
   - At a push it ranked below the threshold, which is the `k′`-th best of an earlier buffer: again `k′` candidates beat it.
   - Those `k′` better candidates are either still in the buffer or were themselves displaced by even better ones. Either way, at the end at least `k′` candidates beat the discarded one, so it is not in the top `k′` of everything pushed.
3. **So every member of the true top `k′` is in the buffer at `finish`**, and the final selection picks exactly them.

The kernel's mask is a float compare, `score >= threshold`, on a threshold that may be stale. Both differences only let *more* candidates through to `push`, never fewer, and `push` makes the exact decision. This is the argument that keeps `nprobe = nlist` + exact rerank bit-identical to brute-force search; `bench … ivfs` asserts that as a free check before every run.

### 5.4 One integer per candidate

A candidate is stored as a `u64` key; a larger key is a better candidate.

```rust
pub fn key(score: f32, id: u32) -> u64 {
    let bits = score.to_bits();
    let ordered = if bits >> 31 == 0 { bits | 0x8000_0000 } else { !bits };
    ((ordered as u64) << 32) | (!id) as u64
}
```

- **High half: the score.** An IEEE-754 bit pattern already sorts like the number when the sign bit is clear. Negative numbers sort backwards (a larger magnitude is a smaller number). So: for a non-negative float set the top bit, which puts all of them above all negatives; for a negative float flip every bit, which reverses their order. Read as an unsigned integer the result is ordered exactly like `f32::total_cmp`, the comparison `TopK` uses (−0 below +0, NaN at the ends).
- **Low half: `!id`**, so that among equal scores the *lower* id has the larger key.
- `unkey` inverts it exactly for every one of the 2⁶⁴ patterns (property-tested).

With that, the whole order is one integer compare: the push filter is `key < threshold_key`, and selection and sorting run on plain `u64`s with no float comparator. The rerank reuses the same keys for its own top-k.

**Is it faster than storing (f32, u32) pairs?** No, not measurably. `kernelbench` has a row for the same algorithm on pairs with a two-field comparator: 0.395 vs 0.396 G codes/s in the quietest run. The key is kept because the tie rule lives in the representation instead of in a comparator that every call site must repeat correctly, not for speed.

### 5.5 Measured

`cargo run --release --bin kernelbench`, L2 case: one simulated nprobe-32 query = a fresh collector and 32 distinct lists of 1,024 codes; NEON; G codes/s/core, median (best) of 31 runs. The buffer rows include `finish(false)`, the final selection; the heap rows include allocating the heap, as B3's did.

| workload | G codes/s | µs per 32,768-code query | collector's share |
|---|---:|---:|---:|
| kernel only (nothing survives) | 0.496 (0.496) | 66 | — |
| scan into the heap (`TopK`), k′ = 500 | 0.174 (0.202) | 188 | 122 µs |
| scan into the buffer (`Collector`), k′ = 500 | **0.359 (0.359)** | **91** | **25 µs** |
| the same on (f32, u32) pairs | 0.312 (0.354) | | |

- The scan is 1.8 to 2.1 times faster and the collector's own cost falls by a factor of four to five. It is still 27% of a short scan.
- In the DRAM case (one collector over 4.1 M codes) nothing changes, 0.60 vs 0.61: almost nothing is pushed after the start with either collector.
- With the scalar kernel the collector hardly matters (0.056 vs 0.058): scoring dominates.
- End to end (`bench … ivfs`, k′ = 500, mean scan time per query including the anchor dots and the final selection): 43 / 83 / 126 µs at nprobe 16 / 32 / 64. B3 measured 128 / 156 / 227 µs with the heap. Different runs on a loaded machine; the direction is not in doubt, the ratios are.

**Tried and not kept.** A buffer of `3k′` or `4k′` instead of `2k′` (fewer compactions, an even staler threshold): 0.447 vs 0.441 for 3 against 2 in one sitting, no difference. `2k′` is the smallest that keeps compaction amortised.

### 5.6 What `TopK` is still for

The heap stays in `topk.rs`: exact search (`flat.rs`), the exact-rows IVF path (`Ivf::search`), and as the oracle in the collector's tests. It is also the better structure when the threshold must tighten after every push; the tier-1 scan is not that case.

## 6. The scan stage

`Searcher::route_and_scan`, after routing:

1. **Finite check** (`assert_finite_query`). `Σ|q_i|` must be finite. One pass over the query; it is what lets the kernel assume no NaN ever appears ([kernel.md](kernel.md) §8).
2. **Rotation** (`query_as_coded`; RaBitQ presets only): `R·q` into `scratch.rotated`, once per query.

The batched round (`Searcher::round_prepare`, [batch.md](batch.md)) calls the same two helpers, so its per-query preparation is the same code, not a copy.
3. **Tables**: `lut_f32.fill(q)` then `lut_u8.requantise(&lut_f32)`, in place. About 0.9 µs; timed separately as `lut_ns`, which covers this step and nothing else.
4. **`collector.reset(k′)`**: clears the buffer, sets the threshold to −∞.
5. **Per probed list**, best first:
   - `s_m = ⟨q, anchor⟩`, one exact dot product. It is the list-wide part of every score in the list. It is also stored in `anchor_dot[list]` for the rerank (§7).
   - `kernel.scan_list(...)` over the list's blocks, pushing survivors into the collector.
6. **`collector.finish(sorted)`**, decoded into `scratch.candidates`.

**The candidates are not sorted when a rerank follows.** A tier-2 or exact rerank re-scores every candidate and selects its own top-k, so the order the scan leaves them in cannot affect the result; only the *set* matters. Skipping the sort of 500 keys per query is free speed. `Rerank::None` returns the head of the estimate order, so there (and in `Searcher::candidates`, the experiment entry point) the candidates are sorted. A test checks `search` against sorted-scan-then-rerank for all three modes.

The scalar estimator and the two Hamming modes push into the same collector, one code at a time. They are reference and ablation paths and are covered by the same zero-allocation test.

## 7. Rerank and dedup

`Searcher::rerank_stage`:

```rust
for (i, c) in candidates.iter().enumerate() {
    if params.prefetch > 0 {
        if let Some(ahead) = i.checked_add(params.prefetch).and_then(|j| candidates.get(j)) {
            prefetch_read(codes.tier2_record(ahead.id));
            ...
        }
    }
    let mut score = scorer.score(q, q_sum, bits, codes.tier2_record(c.id));
    if kind == Tier2Kind::Residual {
        let list = ivf.list_of[c.id as usize];
        if anchor_dot[list as usize].is_nan() {
            anchor_dot[list as usize] = dot(ivf.anchors.row(list as usize), q);
            touched.push(list);
        }
        score += anchor_dot[list as usize];
    }
    keys.push(collect::key(score, c.id));
}
best_into(keys, k, hits);
```

- **Scoring.** `scorer` is `codes.tier2_scorer`, a `tier2::Tier2Scorer`: the NEON scorer where the CPU has one, the scalar reference `quant::tier2_score` otherwise. Both compute `⟨q, decode(record)⟩` without decoding and return the same bits, so the choice changes the rerank's time and nothing else ([quant.md](quant.md) §7.1; B4b). A residual record encodes `x − anchor`, so `⟨q, anchor⟩` of the vector's list is added back.
- **Anchor dots are computed at most once per list per query.** `anchor_dot` is indexed by list, with NaN meaning "not yet". The scan already filled the entry of every list it probed (it needed the same number as `s_m`, computed with the same arguments in the same order, so the bits are identical to what the rerank would compute). The lazy branch only fires for a candidate whose home list was not probed: never today, possible once replication stores a vector in a second list, and always in the ceiling test, which reranks candidates that did not come from a scan.
- **Resetting it is O(lists touched), not O(nlist).** `touched` records which entries were set; the next query's `begin` puts NaN back into exactly those. At nlist = 100 a `fill` would do; at tens of thousands of lists it would be the largest write of the query.
- **The top k.** The rerank scores every candidate, so there is no threshold to prune with. It writes all `k′` keys, runs one quickselect for the best `k` and sorts those 50: `best_into`. O(k′ + k·log k).
- **`Rerank::Exact(rows)`** reads each candidate's full-precision row into `scratch.row` and takes the dot product: the ceiling for any rerank tier. **`Rerank::None`** returns the first `k` candidates by estimate.

### 7.1 Dedup, and what `k′` means with replication (T2)

Boundary replication ([ivf.md](ivf.md) §12) stores some vectors in two lists, each time as its own tier-1 code against that list's anchor. A query that probes both lists meets the vector twice, with two *different* estimates. Three things have to hold:

1. no id is returned twice;
2. "rerank `k′` candidates" still means `k′` *vectors*, not `k′` codes of which some are the same vector;
3. nothing allocates.

```rust
// Searcher::search
let dedup = params.dedup || self.ivf.copies() > 0;            // not optional on a replicated index
let width = if dedup { scratch.width(kprime) } else { kprime }; // ⌈k′ · widen⌉, at most every stored code
self.route_and_scan(q, params.budget, width, sorted, scratch);  // the collector keeps the best `width` codes
self.rerank_stage(q, params, dedup.then_some(kprime), scratch);

fn dedup_and_cut(candidates: &mut Vec<Hit>, cut: usize) -> usize {
    let before = candidates.len();
    dedup_by_id(candidates);                                   // sort by (id asc, estimate desc); keep the first of each run
    let duplicates = before - candidates.len();
    if candidates.len() > cut {
        candidates.select_nth_unstable_by(cut - 1, best_first); // the best `cut` distinct ids, by their best estimate
        candidates.truncate(cut);
    }
    duplicates
}
```

- **`dedup_by_id`** sorts by (id ascending, estimate descending): the two codes of a vector become neighbours with the better estimate first, and `dedup_by_key` keeps the first of each run. In place.
- **The gap B4's review found.** B4 deduplicated *after* the collector had cut to `k′`. With replication the best `k′` codes contain duplicates, so fewer than `k′` distinct vectors reached the rerank. Now the collector is **widened** to `⌈k′ · widen⌉` codes, and the cut back to `k′` happens after the dedup, with a quickselect on the estimates.
- **`widen`** is a property of the `Searcher` (`Searcher::widen`, `with_widen`), copied into each `Scratch` so that the buffers are sized once:
  - default `1 + copies / N`, which is `1 + β` when the budget was spent: the *expected* duplicate rate if both lists of every replicated vector were always probed;
  - `2` (`MAX_LISTS`) is the *bound*: a vector has at most two codes, so `2k′` codes always contain `k′` distinct ids when the probed lists hold that many. `bench index --widen 2`;
  - `1` for an index without copies: nothing is widened and the pipeline is B4's.
- **Why the default is not the bound.** A wider collector has a lower threshold, so more candidates pass the kernel's filter and are appended; `2k′` would double the collector for a duplicate rate that is in fact *below* β. Measured on MS MARCO at nprobe 256, k′ = 2,000 (duplicates per query, mean; closest / SOAR): 45.8 / 43.7 at β = 0.05 (2.3% of k′), 90.3 / 85.6 at β = 0.10 (4.5%), 135.6 / 128.3 at β = 0.15 (6.8%), against a widening of 100, 200 and 300. It is an expectation, so a query whose candidates are unusually rich in replicated vectors comes up short: 4.2 to 4.7% of queries at β = 0.05, 0.6 to 0.7% at β = 0.10 and 0.1% at β = 0.15 rerank fewer than 2,000, and never fewer than 1,832. The mean is 1,999.8 or more in every row, and `QueryStats::candidates` says how many each query got.
- **The duplicate rate is below β because of where copies go.** Half the copies are displaced vectors or sit in a list that is not their closest second one (ivf.md §12.2); for those, the two lists are often not both probed.
- **Exactness, where it can be tested.** With `nprobe = nlist` and `k′ = N` the collector holds every stored code, the dedup leaves exactly the `N` vectors, and an exact rerank returns flat search bit for bit; `stats.duplicate_candidates` equals the number of copies. Tested for both second-list rules, three encoders, three budgets, on built and on loaded indexes. With `widen = 2` at partial probes the reranked set is exactly "the best `k′` distinct ids by their best estimate over all scanned codes" (tested against a reference that keeps everything).
- **After the dedup the candidates are in id order** (or in selection order after a cut), which the rerank does not care about: it re-scores all of them. With `Rerank::None` they are sorted by estimate again, since the answer is then the head of that order.
- **Cost.** One unstable sort of ⌈k′(1+β)⌉ 8-byte hits per query plus a quickselect: about 2,200 elements at the default. It is inside `rerank_ns`.
- **Why not a "seen" bitmap or a stamp array?** N bits per worker is 1.1 MB at 8.8M vectors and a random write per candidate; a u32 stamp per vector is 35 MB per worker. PLAN §2.3 rules both out. A sort of two thousand integers stays in L1.
- **Why not skip a copy when its home list is probed too** (what the exact-rows path `Ivf::search` does)? It needs `list_of[id]`, a random read into a 35 MB array, for every candidate that passes the scan's threshold (several times k′ per query; the collector compacts a handful of times), each a likely cache miss. The sort touches only the two thousand survivors.
- **Without replication** no id repeats and dedup is a sort that changes nothing; `params.dedup` forces it anyway (tests use it).
- **Tier 2 needs nothing.** It is stored by id against the home anchor, so a vector found through its copy is re-scored from the same record. Its home list may not have been probed; then `anchor_dot` for it is computed lazily, once (the branch described above, which until T2 only the ceiling test reached).
- **`stats.duplicate_candidates`** is the number of duplicates removed; `stats.candidates` the number reranked.

## 8. Prefetch

Tier 2 is stored by id; the candidates arrive in no useful order. Every record is a jump the hardware prefetcher cannot predict. At D = 256 a 6-bit record is 196 bytes: two or four cache lines. So while candidate `i` is being scored, the loop asks for the record of candidate `i + 8`.

```rust
unsafe {
    std::arch::asm!("prfm pldl1keep, [{address}]", address = in(reg) address,
                    options(nostack, readonly, preserves_flags));
}
```

- **Why inline assembly.** The intrinsic (`core::arch::aarch64::_prefetch`) is not stable. `prfm pldl1keep` is "prefetch for load, into L1, keep it there". On x86_64 the stable `_mm_prefetch(_, _MM_HINT_T0)` is used.
- **Why it is sound.** `PRFM` is a hint. The architecture guarantees it never faults, even on an unmapped address; it writes no register and no memory and leaves the flags alone, which is what the three options state. It cannot change a result, only move time. A test runs five prefetch distances and compares the hits bit for bit.
- The index of the record to fetch is `i.checked_add(prefetch)`: a distance of `usize::MAX` means "nothing to fetch", not a wrapped index. A test includes that distance.
- One instruction per 64 bytes of the record plus one for its last byte (records do not start on line boundaries). For residual records the candidate's `list_of` entry is prefetched too.

**Does it help? Yes.**

| where | no prefetch | ahead 4 | ahead 8 | ahead 16 |
|---|---:|---:|---:|---:|
| dbpedia-100k in the pipeline: 19.4 MB of tier 2, rerank of 500, µs (median of 7 alternating passes) | 127.6 | 110.4 | 110.5 | 110.6 |
| synthetic, 100k records (20 MB), µs per 500 (`kernelbench`) | 114.4 | 107.7 | 108.4 | 108.5 |
| synthetic, 2M records (392 MB), µs per 500 | 151.3 | 103.6 | 104.0 | 105.6 |

- About 13% less rerank time on dbpedia-100k and about 31% on a tier 2 that is far larger than the cache, which is the case that matters (MS MARCO's tier 2 will be 1.2–1.7 GB). With prefetch the 392 MB case costs the same as the 20 MB case: the misses are hidden completely.
- Distances 4, 8 and 16 are indistinguishable. A record takes about 200 ns to score and a miss costs about 100 ns, so any distance ≥ 1 gives the memory enough time. 8 is PLAN's number and it stays.
- The settings were alternated run by run so that a clock step or a noisy neighbour hits all of them alike.

**After B4b** the same question has a sharper answer, because a record is now scored in 25 to 40 ns and no longer hides its own miss. NEON scorer, µs per rerank of 500 (median of the alternating passes or runs):

| where | no prefetch | ahead 2 | ahead 4 | ahead 8 | ahead 16 | ahead 32 | ahead 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dbpedia-100k in the pipeline, 6-bit (19.4 MB) | 66.1 | | 30.8 | 30.0 | 30.6 | | |
| synthetic, 6-bit, 100k records (19 MB) | 33.1 | 23.5 | 23.1 | 23.2 | 23.3 | 23.5 | 23.9 |
| synthetic, 6-bit, 2M records (392 MB) | 73.1 | 28.6 | 24.5 | 23.7 | 24.4 | 26.4 | 29.4 |
| synthetic, 8-bit, 100k records (26 MB) | 56.4 | 31.1 | 25.2 | 26.1 | 26.5 | 27.4 | 29.2 |
| synthetic, 8-bit, 2M records (520 MB) | 59.8 | 29.7 | 22.3 | 19.5 | 21.1 | 21.4 | 25.0 |

- Prefetch now halves the rerank on dbpedia-100k (66 → 30 µs) and cuts it to a third on records far larger than the cache (73 → 24 µs at 6 bits, 60 → 20 at 8). Before B4b it was worth 13% and 31%: the scalar scorer spent so long on each record that most of the next miss was already paid for.
- The distance matters now. 2 is too short on the large sets, 8 is the minimum, 16 is close, 64 loses about a quarter. PLAN's 8 still stands, for a different reason than before.
- The pipeline row and the synthetic rows were taken at different times on a machine whose speed was changing; compare within a row.

## 9. The stats record and the engine

`QueryStats` (in the scratch, overwritten by every query): `lists_probed`, `codes_scanned`, `largest_list`, `candidates` (how many were actually handed to the rerank: the requested `k′`, or fewer when the probed lists hold fewer distinct vectors), `tier2_reads`, `duplicate_candidates` (T2: candidates dropped because their id was already there; 0 without replication; not yet copied into the load generator's `WorkRecord`), and `centroid_ns`, `lut_ns`, `scan_ns`, `rerank_ns`. Seven clock readings per query, tens of nanoseconds each.

**What each timer covers.** `centroid_ns`: the centroid dots, the selection and the budget. `lut_ns`: the table build only. `scan_ns`: everything else before the rerank, i.e. the query rotation, one `⟨q, anchor⟩` dot per probed list, the kernel, the collector and its final selection. `rerank_ns`: dedup, tier-2 scoring and the top-k. PLAN §2.5 names the second stage "anchors and lookup table"; that is not how it is cut here, because the anchor dots are computed inside the scan loop, list by list. Page faults (PLAN's last item) are Linux-only and not recorded yet.

`engine::CodedEngine` is the adapter for the load generator: `Scratch = search::Scratch`, `new_scratch` sizes it for the engine's `k′` and `k`, `search` calls `Searcher::search` and copies the stats into the harness's `WorkRecord`. `WorkRecord` gained `candidates`, `tier2_reads` and `rerank_ns`; the load generator's CSV has them as three new last columns (older CSVs lack them; the analysis script reads columns by name and does not use them yet).

```sh
cargo run --release --bin load -- --engine coded --data data/dbpedia100k --dims 256 \
    --nlist 100 --nprobe 48 --kprime 500 --tier2-bits 6 --workers 3 --mode burst --width 8 \
    --rho 0.5 --duration 10 --out results/load/coded_w8
```

## 10. Results on dbpedia-100k

`cargo run --release --bin bench -- data/dbpedia100k ivfs 100 256 1.2`: 99,000 vectors at 256-d, nlist 100, slack 1.2 (lists of 265 to 1,188), default encoder, residual tier 2, NEON kernel, 1,000 queries, k = 50, one thread, closed loop. Recall is against the exact 256-d top-50.

- **Robustness-0.9@50**: the share of queries whose own recall@50 is at least 0.9.
- **Worst-1%**: the mean recall@50 of the 10 worst queries.

The run starts with a free check: `nprobe = nlist`, `k′ = N`, exact rerank must reproduce the truth exactly (recall@50 = 1). It does.

**6-bit tier 2** (196 B per record). Part of the 7 × 7 grid; all 49 rows per width are in `results/runs.jsonl` under `"index":"ivfs","sweep":"grid"`.

| nprobe | k′ | recall@10 | recall@50 | robust. 0.9 | worst 1% | codes | QPS/core | p50 ms | p99 ms | scan µs | rerank µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 500 | 0.9347 | 0.9094 | 0.701 | 0.568 | 16,292 | 6,473 | 0.153 | 0.182 | 43 | 108 |
| 24 | 500 | 0.9557 | 0.9362 | 0.818 | 0.660 | 24,231 | 5,780 | 0.174 | 0.204 | 59 | 110 |
| 24 | 1000 | 0.9568 | 0.9476 | 0.867 | 0.692 | 24,231 | 3,468 | 0.290 | 0.333 | 67 | 217 |
| 32 | 300 | 0.9637 | 0.9216 | 0.736 | 0.668 | 32,105 | 7,165 | 0.140 | 0.159 | 68 | 68 |
| 32 | 500 | 0.9655 | 0.9488 | 0.909 | 0.728 | 32,105 | 4,680 | 0.215 | 0.241 | 83 | 126 |
| **32** | **750** | 0.9665 | **0.9578** | 0.942 | 0.760 | 32,105 | 3,485 | 0.286 | 0.328 | 91 | 191 |
| **48** | **500** | 0.9726 | **0.9594** | 0.955 | 0.802 | 47,777 | 4,555 | 0.219 | 0.252 | 102 | 114 |
| 48 | 1000 | 0.9737 | 0.9722 | 0.990 | 0.858 | 47,777 | 2,915 | 0.342 | 0.390 | 114 | 225 |
| 64 | 500 | 0.9751 | 0.9629 | 0.972 | 0.840 | 63,682 | 4,127 | 0.244 | 0.273 | 126 | 112 |
| 64 | 1000 | 0.9762 | 0.9762 | 0.998 | 0.900 | 63,682 | 2,825 | 0.349 | 0.400 | 135 | 215 |
| 100 | 2000 | 0.9778 | 0.9816 | 1.000 | 0.934 | 99,000 | 1,528 | 0.663 | 0.738 | 216 | 434 |

Routing and tables add about 3 µs and 1 µs to every row. (The nprobe-32 rows at k′ ≥ 500 ran during a slow patch of the machine; in an earlier run of the same binary they took 0.176 and 0.234 ms.)

**B4 exit: recall@50 ≥ 0.95.**

- **6-bit: met**, at 19 of the 49 grid points.
  - *Least work*: **nprobe 32, k′ = 750 → 0.9578** (32,105 codes scanned, 750 tier-2 reads).
  - *Fastest as measured*: **nprobe 48, k′ = 500 → 0.9594** (47,777 codes, 500 reads; 0.220 ms mean, 4,555 QPS/core, p99 0.252 ms). It scans more and reranks less, and a reranked candidate costs roughly 100 times what a scanned code does (about 215 ns against 2 to 3 ns).
  - nprobe 32, k′ = 500 misses by a hair (0.9488).
- **4-bit: cannot.** No grid point reaches 0.95. The best is **0.9299** at nprobe 100 (every list) and k′ = 2,000, which is the tier-2 ceiling B2 measured for the 4-bit residual code (0.930). More probing or more candidates cannot help: the 4-bit rerank itself misorders the top 50.

| 4-bit: nprobe | k′ | recall@50 | robust. 0.9 | worst 1% |
|---:|---:|---:|---:|---:|
| 32 | 500 | 0.9092 | 0.712 | 0.716 |
| 64 | 1000 | 0.9263 | 0.871 | 0.834 |
| 100 | 2000 | 0.9299 | 0.900 | 0.842 |

**B4b: the same grid with the SIMD tier-2 scorer.** Recall, robustness, worst-1% and work counters of the rows above are unchanged (they are compared with the recorded B4 rows; see [quant.md](quant.md) §7.1 for the 9 other grid rows where recall@50 moved by one hit in 50,000). What changed is the rerank column. `bench … ivft` runs the pipeline with the scalar reference and with the NEON scorer in alternating passes, so the two columns of a row share the machine's state (median of 11 passes, best pass in brackets):

| tier 2 | nprobe | k′ | recall@10 | recall@50 | rerank µs, scalar | rerank µs, NEON | QPS/core, scalar | QPS/core, NEON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6-bit | 32 | 750 | 0.9665 | 0.9578 | 215.1 (188.6) | **34.8 (30.0)** | 3,101 (3,538) | **6,882 (7,988)** |
| 6-bit | 48 | 500 | 0.9726 | 0.9594 | 157.5 (127.3) | **23.7 (20.3)** | 3,285 (4,061) | **6,139 (7,186)** |
| 8-bit | 32 | 750 | 0.9799 | 0.9654 | 233.4 (208.5) | **26.2 (21.3)** | 2,946 (3,297) | **7,670 (9,490)** |
| 8-bit | 48 | 500 | 0.9875 | 0.9664 | 158.0 (128.5) | **18.2 (15.2)** | 3,422 (4,214) | **6,605 (7,927)** |

- The rerank stage is 6.2 to 6.6 times faster at 6 bits and 8.7 to 8.9 times at 8 bits; the query as a whole about twice as fast (1.9 to 2.6 times).
- Per record the stage costs 46 to 48 ns at 6 bits and 35 to 36 ns at 8: scoring, the `list_of` lookup and anchor add, the key, and a share of the final selection. Scoring alone is 41 and 33 ns in `kernelbench` (another run, so only roughly comparable).
- **The scan is the largest stage again** at every passing point: at (48, 500) about 100 µs of scan against 18 to 24 µs of rerank.
- 8-bit tier 2 (new in the grid) passes 0.95 at 24 of 49 points against 19 for 6-bit, and at smaller budgets: (24, 750) → 0.9510 and (32, 500) → 0.9547, where 6-bit gives 0.9450 and 0.9488. Its recall@10 is 1.3 to 1.6 points higher wherever both pass. Rows: `"index":"ivfs"` with `"tier2_bits":8` and `"index":"ivft"` in `results/runs.jsonl`.

**What the table says about cost** (as of B4, before the SIMD scorer).

- **The rerank is now the largest stage at most passing points**: at nprobe ≤ 48, or k′ ≥ 1000. At (64, 500), (100, 500) and (100, 750) the scan is still larger. The rerank costs about 215 ns per 6-bit record, scalar bit-unpacking, against 2 to 3 ns per scanned code. B3 made the scan 16 times faster and B4 removed most of the heap; the tier-2 scorer is what is left. It is not vectorised and that is the obvious next step for service time (not in B4's scope).
- Mean recall hides the weak queries: at the least-work passing point, 5.8% of queries are below 0.9 and the worst 1% average 0.76. That is the motivation for an adaptive budget.

**Fixed nprobe vs the ε-rule at approximately matched mean codes scanned** (6-bit, k′ = 500; ε fitted on the even-numbered queries, everything measured on the odd-numbered ones): see [budget.md](budget.md) §5 for the table. Summary: with a cap, the ε-rule gains 0.1 to 1.6 points of recall@50 and 1 to 12 points on the worst 1% for 1.5–3.8% more work, and pays with a codes p99/p50 of 1.5 to 2.6 where fixed nprobe has 1.05 to 1.17. Robustness-0.9 improves at the middle budgets and gets slightly worse at the smallest (nprobe 8). The cap improves the tail at small budgets and makes no difference at nprobe 48 and 64.

## 11. Tests

183 in total (`cargo test --release`): 169 as of B4 (44 of them new in B4), 14 new in B4b (13 in `tier2.rs`, listed in [quant.md](quant.md) §11, and `search::every_tier2_scorer_returns_the_same_hits`). The zero-allocation test now runs every tier-2 width with both scorers.

- `collect.rs` (11): the key order is `total_cmp` then lower id; the key round-trips every bit pattern; `Collector` equals `TopK` for random scores, for heavy ties in random order, for repeated ids, and for ±0, ±∞ and NaN; threshold behaviour at the tie; unsorted `finish`; reset.
- `budget.rs` (6): Fixed equals the old clamp (also when handed more scores than nprobe); the ε count against hand-computed cases; ties at ε = 0; the clamps (and that the cap wins over `p_min`); monotone in ε and capped (property test against the definition); the two degenerate cases that reduce to Fixed.
- `kernel.rs` (1 new): every kernel scanning 20 lists into a `Collector` gives the heap's result bit for bit, at k from 1 to "everything".
- `search.rs` (11 new): fixed budget probes exactly `Ivf::route`'s lists on a reused scratch; a reused scratch gives the answers of a fresh one across mixed parameters; `search` equals sorted-scan-then-rerank; prefetch changes nothing; the ε-rule in the pipeline against an independent routing; dedup; scratch/index mismatch and `k = 0` are refused.
- `engine.rs` (1 new): `CodedEngine` returns the searcher's hits and fills every work field.
- `tests/zero_alloc.rs` (14): §2.
- All 125 earlier tests pass unchanged, including the ones that pin `nprobe = nlist` to exact search bit for bit: they now run through the collector.

**T2 (boundary replication)** added 7 tests in `search.rs`, 10 in `ivf.rs` ([ivf.md](ivf.md) §12.8), 3 in `index.rs` and 2 in `tests/zero_alloc.rs`:

- `a_copy_is_encoded_against_the_anchor_of_its_own_list`: every stored code and α′ of a replicated index recomputed from the raw vectors; tier 2 byte-identical to the unreplicated index.
- `replicated_exhaustive_probe_with_exact_rerank_is_flat_search`: the dedup-correctness test (both rules, β = 0.05 / 0.15 / 0.6, three encoders): bit-identical to flat, `duplicate_candidates` = copies, `candidates` = N.
- `replicated_search_returns_distinct_ids_and_reranks_k_prime_vectors`: no id twice for every rerank mode; the candidate count is `min(k′, width − duplicates)`; with `widen = 2` exactly `k′` and equal to the keep-everything reference; the default widening does come up short on some queries.
- `replicated_candidates_are_distinct_and_search_is_scan_then_rerank`, `replication_finds_neighbours_the_unreplicated_lists_miss`, `a_scratch_of_another_widen_factor_is_refused`, `widen_is_one_without_replication`.
- `tests/zero_alloc.rs`: `a_replicated_index_allocates_nothing` (both rules; nprobe 1 / 6 / all; three rerank modes; k′ from k to N; widen 1, default and 2) and `a_loaded_replicated_index_allocates_nothing` (mapped arrays, ε-budget, the engine adapter).

## 12. What is not done

- ~~The tier-2 scorer is scalar.~~ Done in B4b for aarch64 (`src/tier2.rs`). **There is no AVX2 tier-2 scorer**: on x86_64 the rerank still runs the scalar reference.
- **The learned budget** (T3) is a seam, not code.
- ~~Dedup happens after the collector's cut.~~ Done in T2 (§7.1): the collector is widened and the cut to `k′` follows the dedup.
- **The default widening is an expectation, not a bound** (§7.1): under 1% of queries rerank slightly fewer than `k′` on a replicated index. `Searcher::with_widen(2.0)` is the bound.
- **`WorkRecord` has no `duplicate_candidates` column**: the load generator's CSV is unchanged by T2.
- ~~One query at a time.~~ T4 adds `Searcher::search_round`: the queries of one agent round share one tier-1 pass over the union of their lists, each with a result bit-identical to `search` ([batch.md](batch.md)). The per-query stages of this document (route, tables, collector, dedup, rerank) are reused unchanged, through `round_prepare`, `round_reference` and `round_finish`.
- **Page faults** are not in the stats record.
- **`Ivf::route` and `Searcher::route` are two implementations** of the same routing (one allocating, for the exact-rows path). A test ties them together.
- **`FlatEngine` and `IvfEngine` still allocate.** They are reference engines; only `CodedEngine` is held to the rule.
- **All timings are provisional**, and the collector's remaining 25 µs per short scan has not been profiled.

## 13. Questions an interviewer might ask

**Why not just allocate? `malloc` is fast.**
On average. The query path is measured at p99.9 under fan-out, and an allocator's slow paths (refilling a thread cache, returning cross-thread frees, asking the OS for pages) are rare, long, and not under the engine's control. Elastic measured p99.9 going from 237 ms to 30 ms from removing per-comparison copies. Also, a reused buffer is warm in cache and a fresh one is not.

**How do you know it does not allocate?**
A counting global allocator in an integration test, per-thread counters, zero allocations and zero frees asserted inside `search` for every rerank mode, tier-2 width, budget rule and encoder preset, with queries in several orders on indexes with uneven lists, plus a snapshot of every buffer's capacity that must not change. And a test that the same query through the allocating wrapper *is* caught.

**Your first version had an allocation bug. What was it?**
The rerank buffers were reserved by the number of candidates the current query found, not by `k′`. With equal-sized lists every query finds the same number and the test passed. With one short list probed and then a long one, the second query outgrew the buffer. The fix is to size every buffer by the bound the parameters imply, once, at the top of `search`; the lesson is that a zero-allocation test needs inputs whose *work varies*, and a capacity snapshot as a second, independent check.

**Why per-thread counters?**
The test harness runs tests in parallel and allocates itself (output capture, thread spawn). A global counter would see that. The counters are `const`-initialised thread-locals without destructors so that touching them inside `alloc` cannot recurse.

**A heap gives top-k in O(n log k). What is wrong with it?**
Nothing asymptotically. In practice each accepted candidate is a sift through about nine levels of unpredictable branches, and in a short scan a few thousand candidates are accepted before the threshold is tight. Measured: the kernel scores 0.50 G codes/s and the scan with the heap ran at 0.20.

**What do you do instead?**
Append to a buffer of `2k′`. When it fills, quickselect the best `k′`, drop the rest, and set the threshold to the `k′`-th best. One store per accepted candidate, one O(k′) selection per `k′` accepted candidates. 0.36 G codes/s on the same workload.

**Prove the buffer returns the same top-k′ as the heap.**
The order (score desc, id asc) is strict and total, so the top `k′` is one definite set. A candidate is only dropped when `k′` candidates that beat it are known (at a compaction: the `k′` kept; at a push: the `k′` that defined the threshold). Those can only be replaced by better ones, so at the end `k′` candidates still beat it and it is not in the top `k′`. Hence nothing in the true top `k′` is ever dropped, and the final selection returns exactly it. Insertion order never enters the argument.

**The kernel filters on a stale float threshold. Is that safe?**
Stale means lower, and `>=` on floats accepts every finite score the exact key compare would (the two differ only at ±0, in the permissive direction, and NaN is refused at the inputs). Both let more through, never less. `push` makes the exact decision.

**Why does the buffer accept more candidates than a heap, and why is that fine?**
Its threshold only moves at compactions, so for `n` codes in random order it accepts about `k′·log2(n/k′)` against the heap's `k′·ln(n/k′)`: 1.44 times as many. Each costs a store instead of a sift.

**Why a `u64` key? Is it faster?**
It makes the whole order one integer compare: the float's bits remapped to sort like `total_cmp`, then the complemented id so lower ids win ties. Measured against (f32, u32) pairs it is not faster. It is kept because the tie rule cannot be gotten wrong at a call site.

**How does the float-to-integer trick work?**
Non-negative IEEE floats already sort by their bit patterns. Negatives sort in reverse. Set the sign bit of the non-negatives (moving them above all negatives) and invert the negatives (reversing them). The result sorts as unsigned exactly like `total_cmp`.

**Why `select_nth_unstable` for routing rather than a sort?**
Only the best `cap` centroids are needed. Quickselect puts them in front in O(nlist); then sort those `cap`. A full sort orders the lists nobody will scan.

**You never reset the index array between queries. Is that a bug?**
No. It remains a permutation of the list indices, and the selection is by a strict total order (ties by list index), so the selected set and its sorted order do not depend on the starting permutation. A test checks this against a fresh routing.

**Why are the candidates not sorted before the rerank?**
The rerank scores every candidate and takes its own top-k; the input order cannot change the output. Sorting 500 keys per query would be wasted. Only the no-rerank mode needs the order, and gets it.

**What is the ε-rule and why cap it?**
Scan list j while its centroid score is within ε of the best. A query in the middle of a cluster stops early; one between clusters keeps going. Without a cap the unlucky query scans the whole index and the tail just moves from "bad recall" to "slow query". The cap bounds codes scanned at `cap · L_max`.

**Does the ε-rule help?**
On dbpedia-100k, with ε fitted on half the queries and measured on the other half, capped, at the budget of nprobe 32: +0.5 points of recall@50 and +9 points on the worst 1%, for 3% more codes. The price is that work per query is no longer flat: codes p99/p50 goes from 1.13 to 2.17. And it is not uniformly better: at the smallest budget (nprobe 8) the share of queries above 0.9 recall goes slightly down. Whether that trade is good is a question about round latency under load, which T3 measures.

**Why does the rerank need dedup, and why is it off?**
With boundary replication a vector lives in two lists and can be a candidate twice, with two estimates. Sort by id, keep the best per id. Without replication no id repeats, so the sort would be pure cost.

**Is the inline-assembly prefetch safe?**
`PRFM` is a hint instruction: it cannot fault on any address, and it changes no register, flag or memory. The worst a wrong address can do is waste a cache line.

**Did prefetch help? How did you measure it?**
With the scalar scorer: 13% less rerank time on a tier 2 that mostly fits in cache, 31% on one that does not. With the SIMD scorer (B4b): a half and two thirds, because a record is scored faster than it can be fetched (§8). Measured with the settings alternating pass by pass so that drift affects all of them equally. With the scalar scorer the distance barely mattered because scoring a record took longer than a cache miss.

**Where does the time go now?**
After B4b, at nprobe 48, k′ = 500 with 6-bit tier 2: about 3 µs routing, 1 µs tables, 100 µs scanning 47,777 codes and 18 to 24 µs reranking 500 records, so the scan is the largest stage again. Before B4b the split was: about 3 µs routing, 1 µs tables, 102 µs scanning 47,777 codes, 114 µs reranking 500 records. The rerank was scalar bit-unpacking at about 215 ns per record, which is what B4b vectorised ([quant.md](quant.md) §7.1).

**Why can 4-bit tier 2 not reach 0.95?**
Its ceiling is 0.93: even reranking the exact top-500 with 4-bit residual records gets 0.930 (B2's ceiling test), and the full pipeline tops out at 0.9299 with every list probed and 2,000 candidates. The error is in the rerank's own scores, so no amount of probing fixes it. 6 bits pass.

**(T2) A vector is stored in two lists. What changes at query time?**
It can be a candidate twice, with two estimates. The scan keeps ⌈k′(1+β)⌉ candidates instead of k′, the rerank stage sorts them by id, keeps each id's best estimate, cuts to the best k′ and reranks those. Tier 2 is by id, so there is one record to read however the vector was found.

**(T2) Why does the collector have to be wider? Could you not dedup the k′ you have?**
Then duplicates use up slots: with 5% duplicates only 0.95·k′ vectors are reranked, and the ones that fell out are the weakest estimates, which is exactly where a 1-bit scan needs the margin. Widening first and cutting after the dedup keeps "k′" meaning k′ vectors.

**(T2) Why 1+β and not 2, if only 2 is a guarantee?**
Cost against need. The measured duplicate rate is under β (4% of k′ at β = 0.10), and a collector of 2k′ lowers the scan's threshold for every query to cover the under-1% that come up a few candidates short. The factor is a `Searcher` setting; 2 is one call away (`bench index --widen 2`; the README has the measured difference).

**(T2) Which of the two estimates do you keep, and does it matter?**
The higher one, so a vector is not cut because one of its lists describes it badly. For the result it does not matter beyond the cut: the rerank re-scores from tier 2 and never looks at the estimate again.

**(T2) How do you know the dedup is right?**
Probe every list, keep everything, rerank exactly: the answer must be flat search bit for bit, with as many duplicates removed as there are copies. Then the same on a saved and reloaded index.
