# onebit: design plan

The design record: the targets, the architecture as specified before it was built, and each milestone's exit criterion with its outcome. Where the build departed from the plan, the outcome says so; the measured results are in the [README](README.md) and the [stage notebook](docs/results/README.md).

**Pitch:** a CPU vector search engine in Rust, designed from 2025–26 research to meet the targets Exa cares about (billion-scale, under 100 ms, small bytes per vector), and optimised for one thing: **tail latency when AI agents fire many searches per task.**

**Why that metric:**
- Exa's Dec 2026 post (Exa 3.1): *"Tail latency is important for agentic workflows where slow p95 searches can stall parallel tool calls and spike end-to-end task latency."*
- A round of w parallel searches waits for the slowest one. With independent queries, the round's quantile q equals the single-query quantile q^(1/w). At w = 32, the round's p95 is the single-query p99.84.
- At 1B vectors, one query is itself a scatter-gather over ~113 shards the size of the 8.8M index. So a w = 32 round needs **shard-level p99.99**. That is why this stage's tail matters even though the search itself takes milliseconds.
- Exa publishes no vector-DB latency or recall numbers.

Evidence and sources: [docs/research.md](docs/research.md). The plan was red-teamed by an advisor review on 2026-12-10 and its fixes folded in.

## 0. Ground rules

- **The design follows the spec, not Exa's 2024 post.** Exa's 2024 configuration (raw sign bits, plain k-means) appears only as one row in the ablation table.
- **Search runs on CPU, in Rust:** NEON on an Apple M5 for development; AVX2 on a rented **bare-metal** Linux box, the only source of published p99.9 numbers.
- **Minimal compute spend:** embedding and ground truth run locally; paid compute only after the base gate.
- **Every core module** (`ivf.rs`, `quant.rs`, `kernel.rs`, `search.rs`, `budget.rs`) ships with a line-by-line explainer in `docs/engine/`, and each milestone's design and code are reviewed before it is called done.
- **Out of scope:** metadata filters and online updates (the design leaves room: per-(value, list) bitmaps, SPFresh-style split/merge), GPU search, learned compression heads, hybrid BM25.

## 1. Spec and targets (MS MARCO 8.8M, one core, warm unless stated)

### Quality (headline = relevance, not self-referential recall)
- **Headline:** nDCG@10 and MRR@10 on dev-small (6,980 queries), each as a **paired delta vs exact 768-d float search**, with bootstrap CIs. TREC DL'19/'20 nDCG@10 too, flagged as small (43/54 queries, CI about ±0.04).
- **Index quality:** recall@50 vs exact 256-d search (target ≥ 0.95). This isolates what routing and compression lose.
- **System quality:** recall@50 vs exact 768-d search, always next to the **"exact 256-d" ceiling row**, since no k′ can beat the truncation ceiling.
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
| **Total** | **~250–630 µs** | feasible only near nlist ≈ 2.2k with a fast kernel |

**Outcome (B5): the scan estimate was wrong by about 8×.** recall@50 ≥ 0.95 on dev needs nprobe 256 of 2,200, i.e. 1.04 M codes (11.7% of the corpus; 0.89 M at nprobe 220 on T2's finer grid), not 90–180k. The rates held (0.44–0.55 G codes/s; rerank 50 ns per record; centroid stage 55–70 µs); the *amount of work* did not, because routing is the bottleneck (64 lists hold only 0.90 of the true top-50). The 1,500 QPS/core target is met only at nprobe ≈ 64 (recall@50 0.89, −0.030 nDCG@10).

### 1B extrapolation
A per-stage roofline (bytes and time per query at 1B, including a ~113-shard scatter-gather row), plus a thread-scaling run to measure memory-bandwidth contention. Predicted vs measured must be within 2× at 8.8M. Never claim measured 1B.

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
  ├─ tier 2: b-bit residual code (by id)                    → SIMD compare vs threshold → keep survivors
  └─ CSR file (§2.3)                                    dedup k′ candidates by id (keep max)
                                                        tier-2 rerank → top-50
                                                        [eval only] tier-3: exact 768-d f16
```

### 2.2 Representation

- **Model:** Snowflake `arctic-embed-m-v1.5`: 768-d, Matryoshka-trained to 256-d, Apache-2.0. Query prefix `Represent this sentence for searching relevant passages: `; documents get none (verified on the model card, [docs/data.md](docs/data.md)).
- **Routing:** unit centroids ĉ on the renormalised 256-d prefix.
- **Tier-1 encoding:** against a per-list **anchor** m = the actual mean of the list's final members, not unit-normalised. With unit centroids and mean cosine around 0.7, encoding against ĉ would leave a per-list offset of about −0.3ĉ in every residual, spending roughly 15% of residual energy on a constant.
  - r = x − m, b = sign(r) packed into 256 bits.
  - **Scale α′ = ‖r‖² / ‖r‖₁ (f16).**
  - Estimator: ⟨q, x⟩ ≈ ⟨q, m⟩ + α′ · Σ_i q_i (2b_i − 1). It is exact when q ∥ r; this is RaBitQ's ‖r‖²/⟨r, s⟩ scale without the rotation.
  - Why not α = mean|r|: that is the least-squares *reconstruction* scale, and it shrinks ⟨q, r⟩ by about 2/π (≈0.64) for Gaussian-like residuals. Within a list that barely matters, but across lists the exact ⟨q, m⟩ term is added to a residual term shrunk by 36%.
  - **Query-time cost:** p extra 256-d dots (⟨q, m⟩ for probed lists) plus one f16→f32 multiply-add per candidate. The lookup table depends only on q, not on the list.
- **Ablation rows (B2), all 32 B tier-1 codes:** (1) raw sign(x) (Exa 2024); (2) sign(x − global mean); (3) sign of the residual vs the anchor (default); (4) α′ vs mean|r| (4b) vs no scale (4c); (5) RaBitQ (residual + FWHT rotation + its correction factor); (6) Hamming scoring (query also binarised). The MHR evidence supports global centring (row 2); residual coding (row 3) is motivated by RaBitQ. The ablation decides.
- **Tier 2:** a scalar code of the 256-d residual with per-vector min/max (2 × f16), stored by id. Planned at 4 bits (132 B).
  - **Ceiling test:** take the exact 256-d top-500, re-rank it with tier 2, and require recall@50 ≥ 0.97. Take the **smallest b that passes on MS MARCO** (dbpedia does not decide: another model, another rank-50 gap).
  - **Outcome: 6-bit residual, 196 B.** dbpedia: 4 bits fail (0.915 direct / 0.930 residual), 6 pass. MS MARCO dev, strict / tie-tolerant recall@50: residual 4-bit 0.938 / 0.939 (fail), 5-bit 0.9686 / 0.9702 (fails strict, passes tolerant by 0.0002), **6-bit 0.9836 / 0.9853**, 8-bit 0.9955 / 0.9969; direct is 0.3–3.9 points lower at every width. 5 bits was not taken: its verdict depends on the scoring convention, and end to end it needs 50% more scan than 6 bits to reach recall@50 0.95. 8 bits reaches 0.95 with 25% less scan for +64 B/vector of warm memory, the documented alternative when that memory is free.
  - **Fallbacks, in order:** 8-bit (260 B); tier 2 on the 768-d vector, triggered by the §1 decision rule (variance-aware allocation, SAQ-style).
- **Tier 3 (evaluation only):** exact 768-d f16 from mmap. Never on the latency path.

### 2.3 Partitioning (`ivf.rs`)

1. **Build input:** the 256-d f16 prefix file (4.5 GB), not the 768-d file (13.6 GB does not stay cached in 16 GB).
2. **Balanced spherical k-means.** Capacity is enforced **inside** the iterations, not bolted on afterwards. (Plain k-means on text embeddings typically gives max/mean list sizes of 3–5×; a post-hoc cap would push about 15–20% of vectors into far lists where they become unfindable.)
   - Sample S = 64 × nlist (max 1M); 10 iterations; seeded init.
   - Each iteration runs the capacity-constrained assignment below on the sample, then recomputes the means.
   - Empty clusters are re-seeded by splitting the largest. Log the objective per iteration.
3. **Capacity-constrained assignment** (used in training and for the final pass over all N):
   - L_max = ⌈slack · (1 + β) · N / nlist⌉, where β is the replication budget (0 without T2).
   - Compute each vector's top-8 centroids. Order vectors by regret (s₁ − s₂), descending.
   - Assign each to its best centroid with room. Fall back down its top-8; past that, use a shrinking "lists with room" set (no full global scan).
   - **Sweep slack ∈ {1.05, 1.2, 1.5, ∞}.** Exit metrics: % of vectors not in their top-1 centroid; % assigned beyond top-8; routing recall (true top-50 inside probed lists) vs unconstrained; p99 codes scanned.
4. **Boundary replication (T2):**
   - Copy x into list j ≠ home if s(x, ĉ_j) ≥ s(x, ĉ_home) − τ. At most R = 2 copies; global budget β ≤ 15%; capacity already includes β.
   - Each copy gets its own residual code against list j's anchor.
   - Variants: closest second list vs SOAR's orthogonality-penalised second list.
   - Dedup at query time by id, keeping the max score, before tier 2. No N-sized stamp array (35 MB per worker, cache-hostile).
5. **List-size sweep:** L ∈ {1k, 4k, 10k} codes per list → nlist ≈ 8.8k / 2.2k / 880.
6. **Layout (CSR, 64-byte aligned, memory-mappable):** `offsets[nlist+1]` (u64); `ids[total]` (u32, list order); `tier1[total_padded × 32 B]` in 32-code transposed blocks; `alpha[total]` (f16); `centroids[nlist × 256]` (f32, unit); `anchors[nlist × 256]` (f32); `tier2[N × record]` (by id). Padded slots carry id `u32::MAX` and score −∞. As built: [docs/engine/index_format.md](docs/engine/index_format.md).

### 2.4 Tier-1 scan kernel (`kernel.rs`)

- **Lookup tables:** 64 sub-vectors × 4 dims → T_j[n] = Σ_{b<4} q_{4j+b} · (2·bit_b(n) − 1).
- **u8 tables:** global step Δ = max_j (max T_j − min T_j) / 255; u8_j[n] = round((T_j[n] − min T_j)/Δ); C = Σ_j min T_j. acc = Σ_j u8_j[nibble_j] in **u16** (≤ 64 × 255 = 16,320). No u8 partial accumulation; entries reach 255.
- **Error, in final-score units:** worst case ≤ α′ · 32Δ (about 0.005, far below the ~0.035 noise of a 1-bit code); RMS ≈ α′ · Δ · √(64/12) ≈ 2.3Δα′. Tests check both: the hard bound, and RMS ≤ 3Δα′.
- **Block layout:** 32 codes per block; per nibble position j, 16 bytes with code t in the low nibble and code t+16 in the high nibble (FAISS fast-scan). A block is 1 KB. (FAISS also permutes code order (0, 8, 1, 9, …) for its AVX2 path; document whichever order is chosen.)
- **NEON, per nibble position (about 8–10 ops):** `vld1q_u8` the code bytes; `vandq_u8` / `vshrq_n_u8` to split nibbles; 2× `vqtbl1q_u8`; widen-add into u16 accumulators.
- **Float stage per block:** u16→f32, then `fma(α′, Δ·acc + C, s_m)`; compare with the heap threshold; narrow to a bitmask (`vshrn_n_u16` trick; NEON has no movemask); push only the survivors. About 5–7% of kernel cost. No block-level skipping (no sound bound exists once α′ varies per vector).
- **AVX2 (Linux):** `_mm256_shuffle_epi8` processes two nibble positions per 256-bit register. Same algorithm.
- **Throughput target:** **≥ 0.5 G codes/s/core** (16 GB/s of codes) with data in L2; stretch 1 G. At 16–20 ops/code and ~4 SIMD ops/cycle the ceiling is about 1 G. Report cycles/code.
- **Correctness ladder:** f32 scalar estimator ⇔ scalar f32 lookup table ⇔ scalar u8 lookup table ⇔ NEON ⇔ AVX2. The u8 versions agree with f32 within the bounds above; NEON and AVX2 are bit-identical to scalar u8, because scalar uses `mul_add` in the float stage.

### 2.5 Query pipeline (`search.rs`)

1. Truncate and renormalise q; score all ĉ; partial-sort the top p_cap.
2. **Probe budget (`budget.rs`)** gives p ≤ p_cap:
   - **Fixed:** p = nprobe.
   - **ε-rule (SPANN):** probe while s_j ≥ s₁ − ε.
   - **Learned (T3):** p = clamp(f(features), p_min, p_cap).
     - Features: top-16 centroid scores, gaps s₁ − s_i, entropy of a softmax over the top-64, and the prefix-norm ratio ‖q₍₂₅₆₎‖/‖q₍₇₆₈₎‖.
     - f: a gradient-boosted model, quantile loss τ = 0.9.
     - Label: the smallest p whose lists contain ≥ 95% of the query's exact 256-d top-50 (*routing* recall), censored at p_cap.
     - Training queries: 20k MS MARCO train queries, paraphrases removed, **disjoint from the load pool**. Evaluated on dev. The label depends on the index build, so retrain per build. Caveat: arctic-embed was trained on MS MARCO train queries, so those embeddings are easier than dev queries.
     - Exported as JSON trees; inference in Rust is a hand-written tree walk.
3. Compute s_m = ⟨q, m⟩ for the p probed lists.
4. Build the u8 lookup table (~1 KB) once per query.
5. Scan the probed lists with the kernel and float stage into a bounded top-k′ heap (`TopK`, ties broken by id).
6. Dedup the candidates (only when replication is on). Rerank with tier 2, prefetching 8 records ahead. Return the top 50.
7. Write the per-query stats record into a preallocated slot: lists probed, codes scanned, largest list, k′, tier-2 reads; nanoseconds per stage (centroids, anchors and lookup table, scan, rerank); page faults (Linux, `getrusage` per thread).

**Hot-path rule (from B4):** all buffers live in a per-worker `Scratch` allocated once, and a counting global allocator in the tests asserts **zero allocations** inside `search()` after warm-up. Without this the baseline tail would be an allocator artifact (Elastic's simdvec post: p99.9 237 → 30 ms from removing per-comparison copies).

## 3. Data

| Asset | How |
|---|---|
| dbpedia-100k (3072-d OpenAI) | development and correctness only |
| **B0: MS MARCO v1 passages** (8,841,823) | `scripts/embed.py`: sentence-transformers on the M5 GPU (MPS), fp16, sharded and resumable. Writes `base768.f16` (13.6 GB) and `base256.f16` (4.5 GB) |
| Queries | dev-small (6,980), DL'19/'20 (43/54 judged); train queries split into 20k learned-budget labels, a 100k load pool, held-out rest |
| Agent workloads | DeepResearchGym logs (14.3M rows, CC-BY-4.0), multi-step sessions embedded; parallel sub-query sets (§4.1) |
| Ground truth | `scripts/gt.py`: numpy + Accelerate, streaming f16 shards, queries in blocks. 768-d top-100 for dev, DL and labels; **256-d top-100 for the whole load pool**, so every load row carries quality. Cross-checked against Rust `gt` on a sample |

- **Memory on 16 GB:** tier 1 ≈ 0.35 GB, centroids and anchors < 20 MB; the 768-d store is memory-mapped for tier-3 evaluation only.
- **Licence:** MS MARCO is non-commercial; publish code and metrics only.

Pipelines: [docs/data.md](docs/data.md), [docs/groundtruth.md](docs/groundtruth.md), [docs/workloads.md](docs/workloads.md).

## 4. Fan-out tail-latency evaluation

### 4.1 Workload model

- **Task** = a sequence of **rounds**. A round = w sub-queries issued together. Round latency = max over its sub-queries; task latency = Σ over rounds of (round latency + think time).
- **Arrivals are semi-open:** tasks arrive as a Poisson process; each next round starts when the previous one completes plus a think time sampled from DeepResearchGym's within-session gaps.
- **Sources** (one format: `tasks.jsonl` = `{task_id, source, rounds: [[query_id…]…]}`):
  1. **DeepResearchGym sessions, at native width only** (w = 1 per step; sequential): real round counts, think times, drift and repetition. Never widened; widening would invent parallel siblings and inflate overlap.
  2. **Real parallel sub-query sets:** LLM decomposition (local model) of TREC RAG 2025 narratives and BrowseComp-Plus questions into w sub-queries each, plus released BrowseComp-Plus trajectories. The only source used for width effects and for any overlap-gated decision.
  3. **kNN clusters of load-pool queries:** a seed plus w−1 neighbours in a cosine band calibrated on DeepResearchGym's transitions. A controllable stress test.
  4. **Shuffled control:** source 2's queries with round membership randomised.
- **Sweep:** w ∈ {1, 4, 8, 16, 32}. Public traces show 6–24 calls per task. **Labelled assumption:** Exa's "dozens of parallel calls" is not visible in any public trace.

### 4.2 Load generator (`src/bin/load.rs`)

- **Precomputed task arrival schedule.** Latency is measured from the intended arrival time (Tene / wrk2: no coordinated omission).
- **Server:** c worker threads with one FIFO queue, one query per worker (no intra-query parallelism). The generator has its own core and spin-waits. Mac: c = 3 (the generator takes one of 4 performance cores). Linux: pinned, isolated CPUs.
- **Per query:** `t_intended`, `t_dequeue`, `t_done` plus the stats record, tagged with the git SHA and a config hash.
- **Modes:** **burst** (a whole round on this node) and **dispersed** (a Poisson stream of sub-queries, rounds reassembled afterwards).
- **Load:** ρ ∈ {0.3, 0.5, 0.7, 0.8, 0.9} of the measured saturation throughput.
- **`Engine` trait:** null (fixed 100 µs spin, to measure the harness tail); onebit; FAISS under the same generator (P2).

As built: [docs/eval.md](docs/eval.md).

### 4.3 Metrics

- **Latency:** query p50/p99/p99.9; round p50/p95/p99; task p50/p95; SLO attainment (% of rounds under 2/5/10/25 ms); goodput at 99% attainment.
- **Round prediction:** a trace-driven simulation replays the same arrivals with the recorded service times through an ideal c-server FIFO queue; measured ÷ simulated isolates correlation and interference. The closed-form q^(1/w) applies only in dispersed mode; in burst mode ⌈w/c⌉ service times is the floor.
- **Quality, in the same row:** recall@50 (256-d), Robustness-0.9@50, worst-1% recall; nDCG@10/MRR@10 for rows that use dev queries. Under a deadline, unfinished sub-queries count as zero.
- **Attribution:** the slowest 0.1% of queries classified as queue wait, large work (codes scanned, largest list), rerank misses or faults, allocator activity / page faults, or unexplained.
- **Offline FAISS comparison (E3):** FAISS IVF-RaBitQ recall/QPS at equal bytes, so the base gate includes a comparison.

### 4.4 Rigour and where each claim may come from

- **Sample sizes:** ≥ 10k rounds per point; bootstrap CIs resampled over rounds/tasks; ≥ 5 arrival seeds.
- **Noise floor:** an A/A run of the same config; no claimed gain may be smaller than its spread.
- **Mac** (thread QoS user-interactive, configs interleaved to cancel thermal drift): work metrics, query p99, and round p95 at w ≤ 8 only.
- **Linux (pinned, bare metal):** p99.9, round p95/p99 at w up to 32, thread scaling.

## 5. Milestones and outcomes

| # | Work | Exit | Outcome |
|---|---|---|---|
| **B0** | Embed MS MARCO locally | both f16 files written; spot-check against reference encodings | done ([data.md](docs/data.md)) |
| **B1** | CSR IVF: balanced spherical k-means, capacity assignment, f32 scoring in lists, per-query stats | `nprobe = nlist` bit-identical to flat; partition, determinism and capacity tests; slack sweep on dbpedia | done ([B1](docs/results/b1.md)) |
| **E1** | `load.rs`, null engine, records, analysis + simulation script | harness tail characterised; A/A spread known | built in E1, characterised in E3: within 2–9% of an ideal queue, null A/A ≈ 1% |
| **B2** | `quant.rs`: anchor residual codes, α′, scalar estimator, tier-2 codes, ablation encoders | property tests; ablation rows 1–6 on dbpedia; tier-2 ceiling test | done; 4-bit tier 2 fails ([B2](docs/results/b2.md)) |
| **B3** | `kernel.rs`: u8 lookup-table kernel, scalar → NEON, float stage | ladder tests; ≥ 0.5 G codes/s/core in L2; recall within 0.5 pt of f32 | done ([B3](docs/results/b3.md)) |
| **B4** | `search.rs`: full pipeline, `Scratch`, partial sort, zero-allocation test | recall@50 ≥ 0.95 vs 256-d truth on dbpedia; zero-alloc test passes | done ([B4](docs/results/b4.md), [B4b](docs/results/b4b.md)) |
| **B5** | MS MARCO: ground truth, mmap store, build, sweeps (slack × list size × nprobe × k′), thread scaling, roofline | §1 targets reported with stage split, nDCG/MRR deltas, ceiling row | **Default: nlist 2,200, slack 1.2, 6-bit residual tier 2, nprobe 256, k′ 2,000** (the only list size inside the 15-min build target, 4.5 min; slack 1.2 bounds work at no recall cost; 6 bits by the ceiling rule; least work reaching recall@50 ≥ 0.95, strict 0.9547). dev nDCG@10 0.4063 = −0.0138 [−0.0170, −0.0106] vs exact 768-d. 1,500 QPS/core **missed** (≈ 400, provisional) ([B5](docs/results/b5.md)) |
| **E2** | Workloads (all four sources) | probed-list overlap per source and w | done ([workloads.md](docs/workloads.md)) |
| **E3** | Baseline report + offline FAISS curve | full metrics table, CCDFs, attribution table | done: w = 8 burst round p95 20 ms at ρ = 0.5 for a 3 ms query; tail = queueing + load-dependent service time, not work; onebit 1.1–2× FAISS IVF-PQ fast-scan at equal bytes. Mac latencies provisional (lid closed, six sleeps) ([E3](docs/results/e3.md)) |
| | **Base gate** | B1–B5 and E1–E3 done | passed with caveats: Mac absolute latencies provisional; B5's throughput target missed |
| **T1** | Admission control (shed or defer when estimated wait > deadline) plus round-aware scheduling (Rein, EuroSys'17) | round p95/p99 ↓ beyond the A/A spread at equal quality and offered QPS; shed rate reported next to every gain | **met for admission control, not for scheduling.** FIFO never interleaved rounds (bursts are enqueued atomically), so the disciplines are within the 0–3% A/A floor in 61 of 64 uniform-width comparisons; mixed-width round-SRPT is worse (p95 +6 to +14%). Shed-round at ρ 0.9, D = 2×: admitted round p95 −80 to −82%, p99 −86 to −88%, 16–17% shed, on-time rounds/s 75 vs 33–37 ([T1](docs/results/t1.md), timed in [P2](docs/results/p2.md)) |
| **T2** | Boundary replication with fixed-size lists (closest vs SOAR second list) | fewer probes at equal routing recall; round p95 ↓ at equal QPS | **not met.** Fewer probes, yes (0.95 at nprobe 192–212 instead of 220); fewer codes, no within β ≤ 0.15 (+0.4 to +3.1%). Timed at equal recall (0.952), SOAR β 0.10 / nprobe 200 is slower than base / nprobe 220 in 15 of 15 cells (round p95 +4–5% at ρ 0.5, +22–34% at ρ 0.9) ([T2](docs/results/t2.md), [P2](docs/results/p2.md)) |
| **T3** | Budget: fixed vs ε-rule vs learned, each capped | mean codes scanned ↓ at equal recall@50 and Robustness; round p95 at equal QPS | offline only: ~16% fewer codes at equal routing recall and Robustness, but at matched mean work the round max is 1.2–1.3× the fixed rule's, so a throughput lever, not a tail fix. No engine implementation ([budget_learned.md](docs/engine/budget_learned.md)) |
| **T4** | Burst-batched scan (below) | below | **met** (balanced split, timed in P2) |
| **P2** | Linux bare metal: AVX2 kernel, pinned p99.9, rounds at w ≤ 32, FAISS under the same load generator | Linux tables in the README | done on an EPYC 7443P, 17 h, €4.91: 289 tests pass, top-50 identical to NEON on 28,273 sub-queries; timed T1, T4, T2; single-query p99.9 8.65 ms at ρ 0.5. Not done: w > 8, thread scaling beyond 3, FAISS under the load generator, AVX2 tier 2 ([P2](docs/results/p2.md)) |

**T4: burst-batched scan.** Scan each probed list once for all queries of one agent round that probe it (per-query lookup tables, shared block loads), instead of once per query. It is the only planned tail fix specific to fan-out.
- **Go/no-go gate, measured before any T4 code:** overlap on the **real B5 index centroids** at the **operating nprobe**, on **decomposed sub-queries only** (E2 source 2). Statistic: shared-scan fraction (1 − distinct lists ÷ (w·nprobe)) **≥ 25% at w = 8**, AND clearly above the shuffled control. (E2 first read the gate as pairwise Jaccard ≥ 0.30, which fails at 0.19–0.28; the shared fraction is the share of list visits a batched scan merges.) If the gate fails, do not build; report the negative result.
- **Gate result: passed.** Shared-scan fraction at w = 8, real vs shuffled control (`results/t4/gate_overlap*.json`):

  | nprobe | trecrag real | trecrag shuffled | bcp real | bcp shuffled |
  |---|---|---|---|---|
  | 220 (T2's corrected 0.95 line) | **0.631** | 0.454 | **0.652** | 0.508 |
  | 256 (B5 default) | **0.644** | 0.481 | **0.662** | 0.530 |

  What the gate did not anticipate: at nprobe 220 a query probes 10% of all lists, so *unrelated* queries share 45 to 53% of their list visits by chance. The topical part of the sharing is the 13 to 18 points on top.
- **Design constraints (each one a test):** every query's batched result bit-identical to running it alone; zero allocations per round; batch only queries that arrive together in one round, with no waiting window; the w = 1 path unchanged; per-round work bounded (cap on the union of lists).
- **Exit:** round p95/p99 drops beyond the A/A spread at equal recall@50, Robustness-0.9@50 and offered QPS on the decomposed workload; list scans saved measured vs predicted; the shuffled control gains less, in proportion to its smaller sharing (originally "~no gain", corrected by the gate result); w is constructed, and the claim is scoped to that.
- **Outcome.** Kernel ([T4](docs/results/t4.md)): bit-identical, zero-allocation; on the M5 shared loads save only 2 to 4% of a single-thread w = 8 round, the interleaved nest 13 to 14%. Timed ([P2](docs/results/p2.md#t4-timed-the-balanced-split)): the balanced split passed its pre-registered acceptance, 120 of 120 checks plus 40 of 40 control checks; real w = 8 rounds: round p95 −11 to −14% at ρ 0.5 and −31 to −32% at ρ 0.9; shuffled control −12 to −13% at ρ 0.9. Fixed groups: g8 −40% at ρ 0.9 but +23% at ρ 0.5. On x86 these runs used the block-outer kernel (no AVX2 interleaved nest).

**Never cut:** the zero-allocation test, the tier-2 ceiling test, the quality-in-every-row rule, and P2.

## 6. After v1

- **P1: embedding-model bake-off.** Qwen3-Embedding-0.6B and voyage-4-nano vs arctic-m-v1.5 at equal bytes, measuring nDCG and recall. Not run.

## 7. v2 / not built

- **T5: near-duplicate query cache** (DeepResearchGym's 32% repetition; HaS, QVCache).
- **T6: centroid stage at 1B scale.** 100k centroids, two-level or 1-bit, as a microbenchmark.
- **Engine features:** auction-based assignment (Cluster with Auctions, 2026); a SAQ-style tier 2 on 768-d; an AVX2 tier-2 scorer and interleaved nest.
- **Wider scope:** SymphonyQG baseline, filters, online updates, 113M MS MARCO v2.1.

## 8. Honesty rules for the write-up

- **Scale:** never claim billion-scale. Say "8.8M measured; 1B extrapolated from per-stage rooflines and a shard scatter-gather model."
- **Hardware:** p99.9 and wide-fan-out round tails only from the pinned Linux box; Mac numbers are relative comparisons. Name the CPU on every table.
- **Assumptions:** fan-out width, think times and the round model are assumptions informed by DeepResearchGym and BrowseComp-Plus; say so.
- **Workload mismatch:** DeepResearchGym queries come from a different corpus (ClueWeb/FineWeb). They are used for query *structure* and latency, never for relevance.
- **Model bias:** arctic-embed was trained with Matryoshka truncation to 256-d and on MS MARCO train queries, so both flatter the numbers vs a generic model and a new domain.
- **Prior art:** residual sign codes, RaBitQ, balanced clusters, learned probing and replication are prior art; cite them. The contribution is the integration and the fan-out tail measurement.
- **Publish:** baseline configs, and every case where FAISS wins.
