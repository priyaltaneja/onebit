# onebit: build plan

**One-line pitch:** a CPU vector search engine in Rust, designed from 2025–26 research to meet the targets Exa cares about (billion-scale, under 100 ms, small bytes per vector), and optimised for one thing: **tail latency when AI agents fire many searches per task.**

**Why that metric:**
- Exa's Dec 2026 post (Exa 3.1): *"Tail latency is important for agentic workflows where slow p95 searches can stall parallel tool calls and spike end-to-end task latency."*
- A round of w parallel searches waits for the slowest one. With independent queries, the round's quantile q equals the single-query quantile q^(1/w). At w = 32, the round's p95 is the single-query p99.84.
- At 1B vectors, one query is itself a scatter-gather over ~113 shards the size of our 8.8M index. So a w = 32 round needs **shard-level p99.99**. That's why this stage's tail matters even though the search itself is sub-millisecond and query embedding takes milliseconds.
- Exa publishes no vector-DB latency or recall numbers.

Evidence and sources: [docs/research.md](docs/research.md) (2025–26 sweep at the bottom). This plan was red-teamed by a Fable advisor on 2026-12-10; its fixes are folded in.

---

## 0. Ground rules

- **The design follows the spec, not Exa's 2024 post.** Exa's 2024 configuration (raw sign bits, plain k-means) appears only as one row in the ablation table.
- **Search runs on CPU, in Rust.**
  - NEON on the Apple M5 for development.
  - AVX2 on a rented **bare-metal** Linux box for confirmation. That box is the only source of published p99.9 numbers.
- **Minimal compute spend.**
  - $0 until the base gate. Embedding and ground truth run locally (M5 GPU via MPS; numpy with Apple Accelerate).
  - One pre-approved exception: if local embedding runs below 300 passages/s, spend about $2 on a rented GPU for B0.
  - After the gate: about $30 total.
- **Who writes what (changed 2026-12-10):** subagents implement everything, stage by stage: small step → test → review → commit.
  - Every core module (`ivf.rs`, `quant.rs`, `kernel.rs`, `search.rs`, `budget.rs`) ships with a line-by-line explainer in `docs/engine/`, so Priyal can study and defend it in interviews.
- **Fable advisors review** each milestone's design and code before it's called done.
- **v1 scope (about 2 weeks):** B0–B5, E1–E3, T1–T3, plus the Linux confirmation day (P2). Everything else is in §7, "v2 / not built", and the README says so.
- **Out of scope:** metadata filters and online updates (the design leaves room: per-(value, list) bitmaps, SPFresh-style split/merge), GPU search, learned compression heads, hybrid BM25.

## 1. Spec and targets (MS MARCO 8.8M, one core, warm unless stated)

### Quality (headline = relevance, not self-referential recall)
- **Headline:** nDCG@10 and MRR@10 on dev-small (6,980 queries), each as a **paired delta vs exact 768-d float search**, with bootstrap CIs. TREC DL'19/'20 nDCG@10 are reported too, flagged as small (43/54 queries, CI about ±0.04).
- **Index quality:** recall@50 vs exact 256-d search (target ≥ 0.95). This isolates what routing and compression lose.
- **System quality:** recall@50 vs exact 768-d search, always printed next to the **"exact 256-d" ceiling row**, since no k′ can beat the truncation ceiling.
- **Decision rule:** if the 256-d ceiling's recall@50 vs 768-d is below 0.85, tier 2 moves to the 768-d vector (§2.2).
- **Per query:** Robustness-0.9@50 (share of queries with recall ≥ 0.9) and worst-1% recall in every latency row. Recall is scored with a small tie tolerance, because MS MARCO has near-duplicate passages.

### Latency, throughput, memory, build

| Metric | Target |
|---|---|
| Throughput | ≥ 1,500 QPS/core at the quality target (stretch 2,000). **This is the binding target** |
| Single-query tail | p99 ≤ 2× p50, p99.9 ≤ 3× p50 (p99.9 from Linux only) |
| Round latency | Measured vs **trace-driven simulation** of the same arrivals with recorded service times. The gap is correlation plus interference (§4.3) |
| Hot memory | ≤ 40 B/vector without replication, ≤ 45 B with (32 B code + 4 B id + 2 B α, times the replication factor). The tier-2 warm store is reported separately |
| Build | < 15 min at the chosen nlist on the laptop, I/O included |

### Per-query time budget (500 µs at 2,000 QPS)

| Stage | Estimate | Assumption |
|---|---|---|
| Centroid scoring | 32 µs (nlist 2.2k) / 130 µs (8.8k) | 14.7 ns per 256-d f32 dot, measured on Day 1 |
| Anchor dots for probed lists | ~1 µs | p ≈ 32–64 extra dots |
| Tier-1 scan | 100–400 µs | 1–2% of the corpus (90–180k codes) at 0.5–1 G codes/s |
| Tier-2 rerank | 30–100 µs | k′ = 500–1000, 132 B records, prefetched |
| **Total** | **~250–630 µs** | feasible only near nlist ≈ 2.2k with a fast kernel. The B5 sweep decides |

**B5 result (2026-12-11): the scan estimate was wrong by about 8×.** On the dev queries recall@50 ≥ 0.95 needs nprobe 256 of 2,200, i.e. 1.04 M codes (11.7% of the corpus), not 90–180k: the scan is about 2.2 ms of a 2.3 ms query (≈ 400 QPS/core, provisional), and the centroid stage measures 55–70 µs. The rates in the table held (0.44–0.55 G codes/s; rerank 50 ns per record); the *amount of work* did not, because routing is the bottleneck (64 lists hold only 0.90 of the true top-50). The 1,500 QPS/core target is met only at nprobe ≈ 64 (recall@50 0.89, −0.030 nDCG@10). Closing that gap is T2's and T3's job. README, "B5: MS MARCO 8.8M".

### 1B extrapolation
A per-stage roofline (bytes and time per query at 1B, including a ~113-shard scatter-gather row), plus a thread-scaling run to measure memory-bandwidth contention. Predicted vs measured must be within 2× at 8.8M. We never claim measured 1B.

## 2. Architecture

### 2.1 Data flow

```
OFFLINE (build)                                         ONLINE (query)
B0: embed → 768-d f16 (13.6 GB, mmap, eval only)        q (precomputed embedding for eval)
          → 256-d prefix f16 (4.5 GB, build input)        │ truncate 256-d, renormalise
  │ renormalise 256-d                                     ▼
  ├─ balanced spherical k-means (capacity in loop) ─►   score all ĉ (unit centroids, f32) → partial sort
  │    unit centroids ĉ (routing)                         │
  ├─ final capacity-constrained assignment                ├─ budget: fixed / ε-rule / learned, hard cap p_cap
  ├─ [T2] boundary replication                            ▼
  ├─ per-list anchor m = mean of members (not unit)     for probed lists: s_m = ⟨q, m⟩  (p dots)
  ├─ residual r = x − m                                   per 32-code block: u8 LUT kernel → u16 acc
  ├─ tier 1: sign(r) (32 B) + α′ = ‖r‖²/‖r‖₁ (f16)          → f32 score = s_m + α′·(Δ·acc + C)
  ├─ tier 2: 4-bit code (132 B, by id)                      → SIMD compare vs heap threshold → push survivors
  └─ CSR file (§2.3)                                    sort + dedup k′ candidates by id (keep max)
                                                        tier-2 rerank → top-50
                                                        [eval only] tier-3: exact 768-d f16
```

### 2.2 Representation

- **Model:** Snowflake `arctic-embed-m-v1.5` is the control model.
  - 768-d, Matryoshka-trained to 256-d, Apache-2.0.
  - Query prefix `Represent this sentence for searching relevant passages: `; documents get none. *(Verify on the model card before B0.)*
  - The bake-off against 2025–26 models happens after the gate (§6).
- **Routing:** unit centroids ĉ on the renormalised 256-d prefix.
- **Tier-1 encoding:** against a per-list **anchor** m = the actual mean of the list's final members, not unit-normalised. With unit centroids and mean cosine around 0.7, encoding against ĉ would leave a per-list offset of about −0.3ĉ in every residual, spending roughly 15% of residual energy on a constant.
  - r = x − m, b = sign(r) packed into 256 bits.
  - **Scale α′ = ‖r‖² / ‖r‖₁ (f16).**
  - Estimator: ⟨q, x⟩ ≈ ⟨q, m⟩ + α′ · Σ_i q_i (2b_i − 1). It's exact when q ∥ r; this is RaBitQ's ‖r‖²/⟨r, s⟩ scale without the rotation.
  - Why not α = mean|r|: that is the least-squares *reconstruction* scale, and it shrinks ⟨q, r⟩ by about 2/π (≈0.64) for Gaussian-like residuals. Within a list that barely matters, but across lists the exact ⟨q, m⟩ term is added to a residual term shrunk by 36%.
  - **Query-time cost:** p extra 256-d dots (⟨q, m⟩ for probed lists) plus one f16→f32 multiply-add per candidate. The lookup table depends only on q, not on the list.
- **Ablation rows (B2), all 32 B tier-1 codes:**
  1. raw sign(x) (Exa 2024);
  2. sign(x − global mean);
  3. sign of the residual vs the anchor (default);
  4. α′ vs mean|r| (4b) vs no scale (4c);
  5. RaBitQ (residual + FWHT rotation + its correction factor);
  6. Hamming scoring (query also binarised).

  Note: the MHR evidence (.422 → .521 → .568 nDCG@10) supports **global** centring (row 2); residual coding (row 3) is motivated by RaBitQ. The ablation decides. MHR's table values still need checking against the PDF.
- **Tier 2:** 4-bit scalar code of the 256-d prefix with per-vector min/max (2 × f16), 132 B, stored by id.
  - **Ceiling test (B2 exit):** take the exact 256-d top-500, re-rank it with tier 2, and require recall@50 ≥ 0.97. Rough estimate: tier-2 dot error σ ≈ 0.007 against a likely rank spacing near rank 50 of 0.0005–0.001, so this may fail.
  - **B2 result (dbpedia-100k, 256-d):** the 4-bit code fails, 0.915 for x and 0.930 for the residual. The bit width is now configurable, b ∈ {4, 5, 6, 8} (132 / 164 / 196 / 260 B), for both variants. On dbpedia 5 bits still fail (0.958 / 0.964) and 6 bits pass (0.978 / 0.982). Full table in the README.
  - **Decision rule (B5):** repeat the ceiling test on MS MARCO for every (b, variant) and take the **smallest b that reaches 0.97**. Until then the default stays the 4-bit residual code. dbpedia does not decide this: it is another model, and the verdict depends on the rank-50 score gap.
  - **Decided (B5, 2026-12-11): 6-bit residual, 196 B.** MS MARCO dev, 6,980 queries, strict / tie-tolerant recall@50: residual 4-bit 0.938 / 0.939 (fail), 5-bit 0.9686 / 0.9702 (on the line: fails strict, passes tolerant by 0.0002), **6-bit 0.9836 / 0.9853**, 8-bit 0.9955 / 0.9969; direct is 0.3–3.9 points lower at every width. 5 bits was not taken: its verdict depends on the scoring convention and end to end it needs 50% more scan than 6 bits to reach recall@50 0.95. 8 bits also passes and reaches 0.95 with 25% less scan for +64 B/vector of warm memory; it is the documented alternative when that memory is free. `build-index` defaults to 6.
  - **Fallbacks, in order:**
    1. 4-bit code of the *residual* (about 23% less error);
    2. 8-bit (260 B);
    3. tier 2 on the 768-d vector, triggered by the §1 decision rule (variance-aware allocation, SAQ-style).
- **Tier 3 (evaluation only):** exact 768-d f16 from mmap. Never on the latency path.

### 2.3 Partitioning (`ivf.rs`)

1. **Build input:** the 256-d f16 prefix file (4.5 GB), not the 768-d file (13.6 GB doesn't stay cached in 16 GB).
2. **Balanced spherical k-means.** Capacity is enforced **inside** the iterations, not bolted on afterwards. (Plain k-means on text embeddings typically gives max/mean list sizes of 3–5×; a post-hoc cap would push about 15–20% of vectors into far lists where they become unfindable.)
   - Sample S = 64 × nlist (max 1M); 10 iterations; seeded init.
   - Each iteration runs the capacity-constrained assignment below on the sample, then recomputes the means.
   - Empty clusters are re-seeded by splitting the largest. Log the objective per iteration.
3. **Capacity-constrained assignment** (used in training and for the final pass over all N):
   - L_max = ⌈slack · (1 + β) · N / nlist⌉, where β is the replication budget (0 without T2).
   - Compute each vector's top-8 centroids. Order vectors by regret (s₁ − s₂), descending.
   - Assign each to its best centroid with room. Fall back down its top-8; past that, use a shrinking "lists with room" set (no full global scan).
   - **Sweep slack ∈ {1.05, 1.2, 1.5, ∞}.** Exit metrics:
     - % of vectors not in their top-1 centroid;
     - % assigned beyond top-8;
     - routing recall (true top-50 inside probed lists) vs unconstrained;
     - p99 codes scanned.
   - **Upgrade (v2):** auction assignment (Cluster with Auctions, 2026).
4. **Boundary replication (T2):**
   - Copy x into list j ≠ home if s(x, ĉ_j) ≥ s(x, ĉ_home) − τ.
   - At most R = 2 copies; global budget β ≤ 15%; capacity already includes β.
   - Each copy gets its own residual code against list j's anchor.
   - Variants: closest second list vs SOAR's orthogonality-penalised second list.
   - Dedup at query time: sort the k′ candidates by id and keep the max score before tier 2. No N-sized stamp array (35 MB per worker, cache-hostile).
5. **List-size sweep:** L ∈ {1k, 4k, 10k} codes per list → nlist ≈ 8.8k / 2.2k / 880.
6. **Layout (CSR, 64-byte aligned, `memmap2`-loadable):**
   - `offsets[nlist+1]` (u64);
   - `ids[total]` (u32, list order);
   - `tier1[total_padded × 32 B]` in 32-code transposed blocks;
   - `alpha[total]` (f16);
   - `centroids[nlist × 256]` (f32, unit);
   - `anchors[nlist × 256]` (f32);
   - `tier2[N × 132 B]` (by id).
   - Padded slots carry id `u32::MAX` and score −∞.

### 2.4 Tier-1 scan kernel (`kernel.rs`)

- **Lookup tables:** 64 sub-vectors × 4 dims → T_j[n] = Σ_{b<4} q_{4j+b} · (2·bit_b(n) − 1).
- **u8 tables:**
  - Global step Δ = max_j (max T_j − min T_j) / 255.
  - u8_j[n] = round((T_j[n] − min T_j)/Δ); C = Σ_j min T_j.
  - acc = Σ_j u8_j[nibble_j] in **u16** (≤ 64 × 255 = 16,320). No u8 partial accumulation; entries reach 255.
- **Error, in final-score units:**
  - worst case ≤ α′ · 32Δ (about 0.005, far below the ~0.035 noise of a 1-bit code);
  - RMS ≈ α′ · Δ · √(64/12) ≈ 2.3Δα′.
  - Tests check both: the hard bound, and RMS ≤ 3Δα′.
- **Block layout:** 32 codes per block; per nibble position j, 16 bytes with code t in the low nibble and code t+16 in the high nibble (FAISS fast-scan). A block is 1 KB. *(FAISS also permutes code order (0, 8, 1, 9, …) for its AVX2 path; we document whichever order we choose.)*
- **NEON, per nibble position (about 8–10 ops):**
  1. `vld1q_u8` the code bytes;
  2. `vandq_u8` / `vshrq_n_u8` to split nibbles;
  3. 2× `vqtbl1q_u8`;
  4. widen-add (`vaddw_u8` ×2) into two u16x8 pairs.
- **Float stage per block (after the u16 accumulation):**
  - u16→f32, then `fma(α′, Δ·acc + C, s_m)`;
  - compare with the heap threshold;
  - narrow to a bitmask (`vshrn_n_u16` trick; NEON has no movemask);
  - push only the survivors. About 5–7% of kernel cost.
  - There is no block-level skipping (no sound bound exists once α′ varies per vector).
- **AVX2 (Linux):** `_mm256_shuffle_epi8` processes two nibble positions per 256-bit register. Same algorithm.
- **Throughput target:** **≥ 0.5 G codes/s/core** (16 GB/s of codes) with data in L2; stretch 1 G. At 16–20 ops/code and ~4 SIMD ops/cycle the ceiling is about 1 G. Report cycles/code.
- **Correctness ladder:** f32 scalar estimator ⇔ scalar f32 lookup table ⇔ scalar u8 lookup table ⇔ NEON ⇔ AVX2.
  - The u8 versions agree with f32 within the bounds above.
  - NEON and AVX2 are bit-identical to scalar u8, because scalar uses `mul_add` in the float stage.

### 2.5 Query pipeline (`search.rs`)

1. Truncate and renormalise q; score all ĉ; partial-sort the top p_cap.
2. **Probe budget (`budget.rs`)** gives p ≤ p_cap:
   - **Fixed:** p = nprobe.
   - **ε-rule (SPANN):** probe while s_j ≥ s₁ − ε.
   - **Learned (T3):** p = clamp(f(features), p_min, p_cap).
     - Features: top-16 centroid scores, gaps s₁ − s_i, entropy of a softmax over the top-64, and the prefix-norm ratio ‖q₍₂₅₆₎‖/‖q₍₇₆₈₎‖.
     - f: a gradient-boosted model, quantile loss τ = 0.9.
     - Label: the smallest p whose lists contain ≥ 95% of the query's exact 256-d top-50 (*routing* recall), censored at p_cap.
     - Training queries: 20k MS MARCO train queries, paraphrases removed, **disjoint from the load pool**. Evaluated on dev.
     - The label depends on the index build, so retrain per build. Caveat: arctic-embed was trained on MS MARCO train queries, so those embeddings are easier than dev queries.
     - Exported as JSON trees; inference in Rust is a hand-written tree walk.
3. Compute s_m = ⟨q, m⟩ for the p probed lists.
4. Build the u8 lookup table (~1 KB) once per query.
5. Scan the probed lists with the kernel and float stage into a bounded top-k′ heap (`TopK`, ties broken by id).
6. Sort and dedup the candidates (only when replication is on). Rerank with tier 2, prefetching 8 records ahead. Return the top 50.
7. Write the per-query stats record into a preallocated slot:
   - lists probed, codes scanned, largest list, k′, tier-2 reads;
   - nanoseconds per stage (centroids, anchors and lookup table, scan, rerank);
   - page faults (Linux, `getrusage` per thread).

**Hot-path rule (from B4, not deferred):**
- All buffers live in a per-worker `Scratch` allocated once.
- A counting global allocator in tests asserts **zero allocations** inside `search()` after warm-up.
- Without this the baseline tail would be an allocator artifact (Elastic's simdvec post: p99.9 237 → 30 ms from removing per-comparison copies).

---

## 3. Data and compute

| Asset | How | Cost |
|---|---|---|
| dbpedia-100k (3072-d OpenAI) | in `data/dbpedia100k`; development and correctness only | — |
| **B0: MS MARCO v1 passages** (8,841,823) | `scripts/embed.py`: sentence-transformers on MPS, fp16, sharded and resumable. Writes `base768.f16` (13.6 GB) and `base256.f16` (4.5 GB). **Start day 1.** Measure on a 50k shard first: expect 200–500 passages/s, i.e. 5–12 h; below 300/s, use the ~$2 GPU exception | $0 (≤ $2) |
| Queries | dev-small (6,980), DL'19/'20 (43/54 judged); train queries split into: 20k learned-budget labels, 100k load pool, held-out rest | $0 |
| Agent workloads | DeepResearchGym logs (14.3M rows, CC-BY-4.0), ~50k multi-step sessions embedded; parallel sub-query sets (§4.1) | $0 |
| Ground truth | `scripts/gt.py`: numpy + Accelerate, streaming f16 shards, **queries in blocks** (27k × 100k × 4 B = 10.8 GB unblocked would not fit). 768-d top-100 for dev, DL and labels (~3.7e14 flops, < 1 h); **256-d top-100 for the whole load pool** (~1–2 h), so every load row carries quality. Cross-checked against Rust `flat` on a sample | $0 |
| After the gate | P2 Linux bare-metal day(s) (~$10–20); P1 model bake-off (~$5) | ≤ ~$30 |

- **Memory on 16 GB:** tier 1 ≈ 0.35 GB, tier 2 ≈ 1.2 GB, centroids and anchors < 20 MB. The 768-d store is mmap'd for tier-3 eval only.
- **New code before B5:** `io.rs` gains an mmap f16 matrix type (`memmap2` + `half`).
- **Licence:** MS MARCO is non-commercial; publish code and metrics only.

---

## 4. Phase 2: fan-out tail-latency eval

### 4.1 Workload model

- **Task** = a sequence of **rounds**. A round = w sub-queries issued together.
  - Round latency = max over its sub-queries.
  - Task latency = Σ over rounds of (round latency + think time).
- **Arrivals are semi-open:** tasks arrive as a Poisson process. Each next round starts when the previous one completes plus a think time sampled from DeepResearchGym's within-session gaps.
- **Sources** (one format: `tasks.jsonl` = `{task_id, source, rounds: [[query_id…]…]}`):
  1. **DeepResearchGym sessions, at native width only** (w = 1 per step; sequential). Gives real round counts, think times, drift and repetition (32% near-duplicates). Never widened; widening would invent parallel siblings and inflate overlap and cache hit rates.
  2. **Real parallel sub-query sets.**
     - LLM decomposition (local model, $0) of TREC RAG 2025 narratives and BrowseComp-Plus questions into w sub-queries each.
     - Plus released BrowseComp-Plus trajectories, if available.
     - These are the only source used for width effects and for any overlap-gated decision.
  3. **kNN clusters of load-pool queries:** a seed plus w−1 neighbours in a cosine band. The bands are recomputed with arctic embeddings from DeepResearchGym's transition types. Used as a controllable stress test.
  4. **Shuffled control:** source 2's queries with round membership randomised.
- **Sweep:** w ∈ {1, 4, 8, 16, 32}. Public traces show 6–24 calls per task. **Labelled assumption:** Exa's "dozens of parallel calls" isn't visible in any public trace.

### 4.2 Load generator (`src/bin/load.rs`)

- **Precomputed task arrival schedule.** Latency is measured from the intended arrival time (Tene / wrk2: no coordinated omission).
- **Server:** c worker threads with one FIFO queue, one query per worker (no intra-query parallelism). The generator has its own core and spin-waits.
  - Mac: c = 3, since the generator takes one of the 4 performance cores.
  - Linux: pinned cores, isolated CPUs.
- **Per query:** `t_intended`, `t_dequeue`, `t_done` plus the stats record, written as Parquet tagged with the git SHA and a config hash.
- **Modes:**
  - **burst:** a whole round on this node;
  - **dispersed:** a Poisson stream of sub-queries, rounds reassembled afterwards.
- **Load:** ρ ∈ {0.3, 0.5, 0.7, 0.8, 0.9} of the measured saturation throughput.
- **`Engine` trait:**
  - null (fixed 100 µs spin, to measure the harness tail);
  - onebit;
  - FAISS IVF-RaBitQ via a C shim, single-threaded, parameters tuned (P2).

### 4.3 Metrics

- **Latency:**
  - Query p50/p99/p99.9; round p50/p95/p99; task p50/p95; SLO attainment (% of rounds under 2/5/10/25 ms); goodput at 99% attainment.
  - **Round prediction:** a trace-driven simulation replays the same arrivals with the recorded service times through an ideal c-server FIFO queue. Measured ÷ simulated isolates correlation and interference.
  - The closed-form q^(1/w) is shown only for dispersed mode, where it applies; in burst mode, ⌈w/c⌉ service times is the floor.
- **Quality, in the same row:** recall@50 (256-d), Robustness-0.9@50, worst-1% recall; nDCG@10/MRR@10 for rows that use dev queries. Partial results under a deadline count unfinished sub-queries as zero.
- **Attribution:** a table classifying the slowest 0.1% of queries:
  - queue wait;
  - large work (codes scanned, largest list);
  - rerank misses or faults;
  - allocator activity / page faults;
  - unexplained.
- **Offline FAISS comparison (E3, $0):** FAISS IVF-RaBitQ recall/QPS curve at equal bytes on the laptop, so the base gate includes a comparison.

### 4.4 Rigour and where each claim may come from

- **Sample sizes:** ≥ 10k rounds per point; bootstrap CIs resampled over rounds/tasks; ≥ 5 arrival seeds.
- **Noise floor:** an A/A run of the same config; no claimed gain may be smaller than its spread.
- **Mac** (thread QoS user-interactive, configs interleaved to cancel thermal drift):
  - work metrics (codes scanned, lists probed, Robustness);
  - query p99;
  - round p95 at w ≤ 8 only.
- **Linux (pinned, bare metal):** p99.9, round p95/p99 at w up to 32, thread scaling. Linux hours are budgeted per T milestone in P2.

---

## 5. Milestones and schedule (v1)

| Days | # | Work | Owner | Exit |
|---|---|---|---|---|
| 1 | **B0** | Embed MS MARCO: 50k-shard throughput test, then the full overnight run | C | both f16 files written; spot-check against reference encodings |
| 1–3 | **B1** | CSR IVF: balanced spherical k-means, capacity assignment, f32 scoring in lists, per-query stats | P (tests and bench: C) | `nprobe = nlist` bit-identical to flat; partition, determinism and capacity tests; slack sweep metrics on dbpedia |
| 1–3 | **E1** | `load.rs`, null engine, Parquet records, analysis + simulation script (in parallel with B1–B3) | C | harness tail characterised; A/A spread known |
| 3–4 | **B2** | `quant.rs`: anchor residual codes, α′, scalar estimator, tier-2 codes, ablation encoders | P | property tests; ablation rows 1–6 on dbpedia; **tier-2 ceiling test** |
| 4–6 | **B3** | `kernel.rs`: u8 lookup-table kernel, scalar → NEON, float stage | P | ladder tests; ≥ 0.5 G codes/s/core in L2; recall within 0.5 pt of f32 |
| 6–7 | **B4** | `search.rs`: full pipeline, `Scratch`, partial sort, **zero-allocation test** | P | recall@50 ≥ 0.95 vs 256-d truth on dbpedia; zero-alloc test passes |
| 7–8 | **B5** | MS MARCO: ground truth, mmap store, build, sweeps (slack × list size × nprobe × k′), thread scaling, roofline | C + P | §1 targets reported with stage split, nDCG/MRR deltas, ceiling row. **Done 2026-12-11. Decided default: nlist 2,200, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000** (the only list size inside the 15-min build target, 4.5 min; slack 1.2 bounds work at no recall cost; 6 bits by the ceiling rule; nprobe 256 / k′ 2,000 is the least work reaching recall@50 ≥ 0.95, strict 0.9547). dev nDCG@10 0.4063 = −0.0138 [−0.0170, −0.0106] vs exact 768-d. The 1,500 QPS/core target is **missed** at this quality (≈ 400, provisional) |
| 6–8 | **E2** | Workloads (all 4 sources) | C | probed-list overlap per source and w |
| 9 | **E3** | Baseline report + offline FAISS curve | C + P | full metrics table, CCDFs, attribution table. **Done 2026-12-11** (README, E3): harness within 2–9% of an ideal queue, null A/A ≈ 1%, coded A/A up to 29% at ρ = 0.8; w = 8 burst round p95 20 ms at ρ = 0.5 for a 3 ms query; tail = queueing + load-dependent service time, not work; onebit 1.1–2× faster than FAISS IVF-PQ fast-scan at equal bytes. Mac latencies provisional: lid closed, DarkWake, six sleeps |
| | | **→ Base gate. Paid compute unlocks.** **Passed with caveats, 2026-12-11** (README, "Base gate"): absolute Mac latencies provisional; Mac gains at ρ ≥ 0.7 must be interleaved and exceed the per-seed spread; B5's throughput target still missed | | |
| next | **T1** | Admission control (shed or defer when estimated wait > deadline) **plus round-aware scheduling**: serve one task's round together instead of interleaving rounds (Rein, EuroSys'17); pinned workers on Linux | P + C | round p95/p99 ↓ beyond the A/A spread at equal quality and offered QPS; **shed rate reported next to every latency gain**. **Built and tested 2026-12-11; timed grid not run (machine guard refused: battery)** (README, T1; commands in docs/eval.md §7b). Known without timing: with one width per run FIFO, round-SRPT and EDF serve in the identical order (bursts are enqueued atomically, so FIFO never interleaved rounds), hence no scheduling gain is possible on the E3 workloads; with mixed widths SRPT is predicted to trade narrow rounds' p95 (−55%) for wide rounds' (+21%), pooled p95/p99 +6% / +5% at ρ 0.9. Shed-round replayed on E3's traces: admitted round p95 −43 to −87% at ρ 0.9 for a 4–23% shed rate, goodput +14 to +71%; a lock-out in the specified rule was found and fixed (always admit into an empty queue). **Timed 2026-12-12 on Linux bare metal (P2, EPYC 7443P, 589 runs; docs/results/p2.md): disciplines within the 0–3% A/A floor in 61 of 64 uniform-width comparisons (3 exceptions worse); mixed-width round-SRPT worse at every load (p95 +6 to +14%); shed-round at ρ 0.9, D = 2×: admitted round p95 −80 to −82%, p99 −86 to −88%, 16–17% shed, on-time rounds/s 75 vs 33–37. Exit met for admission control (shed rate reported); not met for scheduling.** |
| 10–11 | **T2** | Boundary replication with fixed-size lists (closest vs SOAR second list) | P | fewer probes at equal routing recall; round p95 ↓ at equal QPS. **Built and measured on recall and work, 2026-12-11** (README, T2): fewer probes at equal recall@50, yes (0.95 at nprobe 192–212 instead of 220); fewer codes, **no** within β ≤ 0.15 (+0.4 to +3.1% at the 0.95 line; SOAR −5 to −7% only at recall 0.85–0.90), for 40–44 B/vector hot. SOAR beats closest on every row; β = 1 SOAR would save 15% at 76 B/vector. Cause: routing loss is nearly independent of a vector's margin, and capped lists redirect half the copies. Finer grid corrects B5's 0.95 line to nprobe 220, 0.89 M codes (10.1%). dev nDCG@10 at the 0.95 line unchanged (−0.0009 [−0.0022, +0.0003] vs the B5 default). **Latency A/B (round p95) not yet run; no gain expected, since work is not reduced** **Timed latency A/B 2026-12-12 (P2): at equal dev recall (0.952), SOAR β 0.10 / nprobe 200 is slower than base / nprobe 220 in 15 of 15 cells (round p95 +4–5% at ρ 0.5, +22–34% at ρ 0.9; ~1% more codes, +2.6% service). Exit not met; prediction (within A/A) wrong.** |
| later | **T3** | Budget: fixed vs ε-rule vs learned, each capped. **Offline result committed (128c9af): ~16% fewer codes at equal routing recall and Robustness; round max work 1.1–1.4× fixed under fan-out, so it's a throughput lever, not a tail fix. Wire into timed runs only if time allows** | P (+ training script: C) | **mean codes scanned ↓ at equal recall@50 and Robustness**; round p95 at equal QPS. (Fixed nprobe on fixed-size lists already has codes p99/p50 = 1, so that ratio is not an exit) |
| 12–13 | **P2** | Linux bare-metal: AVX2 kernel, pinned p99.9, rounds at w ≤ 32, FAISS under the same load generator | C + P | Linux tables in README **Done 2026-12-12 on Cherry Servers EPYC 7443P (Vultr sign-up refused; Scaleway out of EPYC stock), 17 h, €4.91: AVX2 first run (289 tests pass; top-50 ids identical to NEON on 28,273 sub-queries), kernelbench, memory-headroom test (3 workers 95.8% of 1 per worker), timed T1, T4 balanced (acceptance PASS 120/120) and fixed groups, T2 A/B, single-query p99.9 8.65 ms at ρ 0.5. Not done: w ≤ 32 (ran w ≤ 8), thread scaling beyond 3, FAISS under the load generator, AVX2 tier-2.** |
| 13–14 | — | Write-up: README results, "what I got wrong", honest caveats | C + P | — |

**T4 (gated, added 2026-12-11 at Priyal's request): burst-batched scan.** Scan each probed list once for all queries of one agent round that probe it (per-query lookup tables, shared block loads), instead of once per query. It's the only planned tail fix specific to fan-out.
- **When (revised 2026-12-11):** right after T1, no longer waiting on T2/T3. It must not displace P2 or the write-up. Time-box: ~1 day of agent work, then stop and report. $0 compute.
- **Go/no-go gate, measured before any T4 code:**
  1. Overlap computed on the **real B5 index centroids**, at the **B5 operating nprobe**. Proxy centroids don't count.
  2. Source: **decomposed sub-queries only** (E2 source 2). The kNN, drg and bcp-traj sources are context only; out-of-domain queries inflate overlap.
  3. **Statistic:** shared-scan fraction (1 − distinct lists ÷ (w·nprobe)) **≥ 25% at w = 8**, AND clearly above the shuffled control at the same w and nprobe. (E2b also reported pairwise Jaccard, 0.19–0.28, which would fail a 30% bar. The gate uses the shared fraction because that's the share of list visits a batched scan merges.)
  4. If the gate fails, don't build; write the negative result into the README with the numbers.
  - First reading (E2b, nlist 2200, nprobe 16–64): trecrag w8 shared 0.49 / 0.52 / 0.55 vs shuffled 0.12 / 0.18 / 0.26; bcp w8 0.49 / 0.53 / 0.57 vs 0.16 / 0.23 / 0.33. This passes, but it must be re-measured at the operating nprobe (256).
  - **Gate result (2026-12-11, real index `msmarco_n2200_s1.2_b6`, `scripts/overlap.py`, `results/t4/gate_overlap*.json`): PASSED.** Shared-scan fraction at w = 8, real vs shuffled control:

    | nprobe | trecrag real | trecrag shuffled | bcp real | bcp shuffled |
    |---|---|---|---|---|
    | 220 (T2's corrected 0.95 line) | **0.631** | 0.454 | **0.652** | 0.508 |
    | 256 (B5 default) | **0.644** | 0.481 | **0.662** | 0.530 |

    Standard errors ≤ 0.004 (105 and 300 rounds); for trecrag the 10th-percentile real round (0.58 / 0.60) is above the 90th-percentile shuffled round (0.50 / 0.53); for bcp the two distributions meet there (0.57 / 0.59 vs 0.58 / 0.59), so the separation is of the means, not of every round. Both conditions hold: ≥ 25%, and 13 to 18 points above the control.
  - **What the gate did not anticipate:** at nprobe 220 a query probes 10% of all lists, so *unrelated* queries share 45 to 53% of their list visits at w = 8 by chance. The topical part of the sharing is the 13 to 18 points on top. The "shuffled control shows ~no gain" exit below is therefore wrong as written at this nprobe: the control must show a *smaller* gain, in proportion to its smaller sharing (it does; README T4).
  - **Kernel result (README "T4: burst-batched scan (gate + kernel)", provisional times):** built, bit-identical, zero-allocation. The shared scan removes 63% of the list loads of a w = 8 round and only 2 to 4% of its single-thread time, because the tier-1 scan on this machine is bound by arithmetic, not by memory. Sharing the nibble split across four queries in registers (the interleaved loop) is what pays: 13 to 14% of the round at w = 8, 16 to 18% at w = 16; the shuffled control gains 9 to 10%. **Timed load-generator runs (the exits below) are still to do, after T1 lands.**
- **Design constraints (each one a test):**
  - every query's batched result is bit-identical to running it alone (ids and score bits), property-tested across w and nprobe;
  - zero allocations per round (extend tests/zero_alloc.rs);
  - batch only queries that arrive together in one round, with no waiting window (a windowed variant would be a separate labelled row);
  - the w = 1 path is unchanged, with overhead within the A/A spread;
  - per-round work is bounded: cap the union of lists per round, or fall back to unbatched.
- **Exit:**
  - round p95/p99 drops beyond the A/A spread at equal recall@50, Robustness-0.9@50 and offered QPS, on the decomposed workload;
  - list scans and codes saved per round, measured vs predicted from the overlap statistic;
  - the shuffled control shows ~no gain *(revised by the gate result above: at nprobe 220 the control shares 45 to 53% of its list visits by chance, so the exit is "a smaller gain than the real rounds, in proportion to its sharing")*;
  - README caveat: no public trace shows parallel width, so w is constructed, and the claim is scoped to that.
- **Timed result (2026-12-12, P2, EPYC 7443P; docs/results/p2.md):** exit met. The balanced split (`--group balanced`) passed its pre-registered acceptance, 120 of 120 cell × ρ × percentile checks plus 40 of 40 control checks. Real w = 8 rounds: round p95 −11 to −14% at ρ 0.5 and −31 to −32% at ρ 0.9, at equal recall and offered QPS. Shuffled control: −12 to −13% at ρ 0.9, about half of the real rounds' gain, in line with its sharing. The fixed-group grid shows why the split is balanced: g8 −40% at ρ 0.9 but +23% at ρ 0.5.

**Reprioritised 2026-12-11 (Priyal), from E3.** Queue wait is 96–100% of the slowest 0.1% of sub-queries; burst arrival costs 3.7–6.3× round p95 over dispersed at equal load; real sub-query rounds share ~50% of probed lists. Hence the order is **T1 → T4 → T2 timed runs → T3 timed runs (if time allows)**. Timed runs must be on AC, with Low Power Mode off, under `caffeinate -dims` (scripts/machine_guard.py).

**If behind, cut in this order:** T3 timed runs → T2's SOAR variant → T2 timed runs → E2's kNN source. **Protected:** T1, T4, P2, the write-up.
**Never cut:** the zero-allocation test, the tier-2 ceiling test, the quality-in-every-row rule, and P2.

## 6. After v1 (only if v1 is solid)
- **P1: embedding-model bake-off.** Qwen3-Embedding-0.6B and voyage-4-nano vs arctic-m-v1.5 at equal bytes, measuring nDCG and recall. About $5.

## 7. v2 / not built (documented in the README as future work)
- **T4** moved into v1 as a gated milestone (§5).
- **T5: near-duplicate query cache** (DeepResearchGym's 32% repetition; HaS, QVCache).
- **T6: centroid stage at 1B scale.** 100k centroids, two-level or 1-bit, as a microbenchmark.
- **Engine features:** auction-based assignment; a SAQ-style tier 2 on 768-d (unless the §1 decision rule pulls it into v1).
- **Wider scope:** SymphonyQG baseline, filters, online updates, 113M MS MARCO v2.1.

## 8. Honesty rules for the write-up
- **Scale:** never claim billion-scale. Say "8.8M measured; 1B extrapolated from per-stage rooflines and a shard scatter-gather model."
- **Hardware:** p99.9 and wide-fan-out round tails only from the pinned Linux box; Mac numbers are relative comparisons. Name the CPU on every table.
- **Assumptions:** fan-out width, think times and the round model are assumptions informed by DeepResearchGym and BrowseComp-Plus; say so.
- **Workload mismatch:** DeepResearchGym queries come from a different corpus (ClueWeb/FineWeb). They're used for query *structure* and latency, never for relevance.
- **Model bias:** arctic-embed was trained with Matryoshka truncation to 256-d and on MS MARCO train queries, so both flatter our numbers vs a generic model and a new domain.
- **Prior art:** residual sign codes, RaBitQ, balanced clusters, learned probing and replication are prior art; cite them. Our contribution is the integration and the fan-out tail measurement.
- **Publish:** baseline configs, and every case where FAISS wins.
