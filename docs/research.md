# Research notes (compiled 2026-12-10)

The literature and product review behind [PLAN.md](../PLAN.md), as it stood before the build. Gathered by research subagents from primary sources (exa.ai blog, arXiv, vendor engineering blogs). Items marked *(unverified)* were not confirmed from a primary source. Two Exa quotes (EU post, Exa 3.1 latency table) were re-fetched and confirmed verbatim.

Starting point: search on **CPU, in Rust**, against the parameters Exa cares about; a strong evaluation of **tail latency under agent fan-out**; then literature-proven techniques that improve it. The second half of this page (the 2025–26 sweep) is what turned "recreate Exa's 2024 design" into "design from the spec".

## What Exa has published about its vector database

### Dec 2024: "How we built a web-scale vector database" (exa.ai/blog/building-web-scale-vector-db)
- Requirements: billions of 4096-d vectors, metadata filters (dates, domains), **< 100 ms per query, > 500 QPS** at reasonable cost.
- Matryoshka truncation 4096 → 256 dims; f16 originals.
- Sign binarization → 256 bits = **32 bytes/vector**.
- Asymmetric scoring: float query vs binary docs; Hamming rejected as too lossy. Query split into **4-dim (sometimes 8-dim) sub-vectors**, 16-entry lookup table of partial dot products per sub-vector; tables **held in CPU registers** (PQ fast-scan / PSHUFB trick).
- **IVF with 100,000 clusters**; search "that cluster and nearby ones"; ~1000× throughput.
- Rerank: fetch extra results, rerank with uncompressed vectors.
- Filters: inverted index per filter value; chose IVF over HNSW because clustering composes with filters and shards by cluster.
- Footnote: SIMD hot path written in C++ ("instead of Rust"); title says Rust.
- **Not reported:** recall, ground truth method, measured p50/p99, achieved QPS, nprobe, rerank depth, where rerank vectors live, hardware, vector count, filter selectivity effects.

### 2025–2026 (no vector-DB-specific numbers published since 2024)
- Oct 2025 (exa-api-2-0): "new clustering algorithms, new lexical compression, and several assembly optimizations. All in Rust of course." Crawl/refresh tens of billions of pages "every minute".
- Apr 2026 (composing-a-search-engine, "Canon"): search is a typed DAG; example: `dense` (50 results) ∥ `sparse` BM25 (30 results) → RRF fuse (k=60) → fetch content. "Serving a query in 250ms means running classification, localization, retrieval, and ranking… across multiple indexes concurrently."
- May 2025 (evals-at-exa): candidates from embeddings or term match → reranker < 1B params. Dense retrieval degrades faster than sparse as the index grows.
- May 2026 (Series C): "built new vector databases for the very high query rates agents generate"; aiming at "100s of thousands of searches per second".
- Oct 2026 (exa-3): 2T URLs tracked, ~100B pages served; ~2B requests/month (≈770/s average).
- Nov 2026 (eu-data-residency, verified): "API routers, vector databases, inference, rerankers and highlights services all run on our own GPUs in Stockholm." Doesn't say whether ANN search uses GPU kernels.
- **Dec 2026 (exa-3-1, verified):** end-to-end search latency, not vector-DB-only:

  | | Exa Lite | Exa Auto |
  |---|---|---|
  | p50 | 408 → 134 ms | 1,378 → 843 ms |
  | p90 | 1,053 → 293 ms | 2,730 → 1,524 ms |
  | p95 | 1,298 → 501 ms | 3,617 → 2,006 ms |

  "Tail latency is important for agentic workflows where slow p95 searches can stall parallel tool calls and spike end-to-end task latency." No p99 published.
- Agent products (Deep, Deep Max, Websets, Monitors) fan out "dozens of parallel calls to Exa Search".
- Pages get "an embedding or set of embeddings" (chunking / multi-vector).

## Literature-proven techniques (shortlist)

### Quantization / scoring
- **RaBitQ** (SIGMOD 2024, arXiv 2405.12497): centroid residual → random rotation (FWHT) → sign bits + one correction scalar per vector. Unbiased estimator, O(1/√D) error bound, same 32 B and same LUT kernel. Industry default now (Elastic BBQ, Milvus, LanceDB, FAISS, turbopuffer).
- **Extended RaBitQ** (SIGMOD 2025, arXiv 2409.09913): multi-bit; 1-bit code is the MSB, so scan 1 bit then fetch low bits for survivors.
- **Error-bound-pruned rerank**: rerank only candidates whose lower bound can beat the current k-th; turbopuffer reports < 1% of candidates reranked.
- **PQ fast-scan 4-bit** (FAISS `PQ64x4fs` = 32 B at 256-d): equal-bytes baseline using the same kernel structure.
- TurboQuant (ICLR 2026): disputed by RaBitQ authors (arXiv 2604.19528); low priority.

### Partitioning / probing (tail latency relevant)
- **Balanced k-means / list-size caps** (SPANN, NeurIPS 2021): uneven lists → latency variance.
- **SOAR spilling** (NeurIPS 2023, arXiv 2404.00774): one extra, orthogonality-penalized assignment; ~2× QPS at 90% R@10 on 1B sets for ~17% memory.
- **Adaptive nprobe**: SPANN ε rule (probe j only if d(q,c_j) ≤ (1+ε)·d(q,c_1)); **Quake APS** (OSDI 2025, arXiv 2506.03437) probes until estimated recall ≥ target; DARTH (SIGMOD 2026) learned early termination.
- **Hierarchical centroids** (turbopuffer ANN v3, SPFresh-style tree): centroid scoring itself becomes expensive at 100k+ clusters.
- Tail-latency literature gap: no paper found plotting p99 vs list-size cap or vs skewed traffic directly (SPANN, Ada-IVF, Quake discuss imbalance qualitatively).

### Filters
- Bitmaps keyed by (value, cluster) to skip clusters with no matches (turbopuffer); planner switches to brute force below ~1% selectivity (Vespa defaults; SIGMOD'26 study arXiv 2508.16263).

## Data options
- Dev: dbpedia-100k, OpenAI text-embedding-3-large 3072-d (in `data/dbpedia100k`).
- Main: MS MARCO v1 passages (8.84M) embedded with **Snowflake arctic-embed-m-v1.5** (768-d, Matryoshka to 256; Apache-2.0); TREC DL'19/'20 judgements for nDCG@10. (Embedded locally in the end, about 8 h on the M5: [data.md](data.md).)
- Scale: MS MARCO v2.1 segmented (113.5M) — Snowflake published arctic-embed-m-v1.5 embeddings (licence not stated *(unverified)*); has URLs → real domain filters; DL'21–23 qrels.
- MS MARCO is non-commercial: publish code and metrics, never re-host text or embeddings.
- Not usable for truncation: Cohere v3 embeddings (not Matryoshka-trained); big-ann 1B sets (96–200-d, not Matryoshka).

---

# 2025–2026 research sweep (Fable advisors, 2026-12-10)

The sweep was design-neutral: it asked which recent work best serves the metrics Exa cares about, not how to copy Exa's 2024 design. Three advisors covered three lanes: (1) index/search algorithms, (2) representations/compression, (3) agent workloads and tail latency. **Verified by a direct fetch:** Helmsman's title, venue and abstract; MHR's abstract numbers; the DRGym dataset card. Everything else comes from the advisors' reading. Several items are preprints, and several numbers came from abstracts only.

## Spec (design-neutral, from Exa's published priorities)
- ≥1B vectors.
- Vector stage < 100 ms.
- Per-query p99.9 under agent fan-out.
- QPS/core and cost per query.
- recall@50 into a reranker (Canon's dense node returns 50), plus nDCG.
- Bytes/vector in RAM.
- Filters (domain, date).
- Freshness (online updates).
- Fast full rebuilds (the embedding model changes 2–3×/year).
- CPU serving in Rust; GPUs available offline.

## Headline conclusions
1. **Partitions still fit this spec best.** Filters, freshness, rebuild time, bytes/vector and graceful failure all favour them at 1B.
   - Robustness-δ@K (arXiv 2507.00379): at equal mean recall, partition indexes rarely return zero relevant results. DiskANN returns none for 4.8% of MS MARCO queries at recall 0.9.
   - Graphs win QPS/core in RAM at ≤100M. SymphonyQG (SIGMOD'25), confirmed independently by the VIBE benchmark (arXiv 2505.17810), is 3.5–17× faster than HNSWlib. But it needs ~2.2 KB/vector, about 2 TB at 1B. Use it as the challenger baseline, not the design.
2. **What changed since 2024 is every component around the partition:**
   - balanced or fixed-size lists;
   - learned, pre-search probe budgets;
   - multi-tier codes;
   - task-level batching;
   - an allocation-free hot path.
3. **Matryoshka + 1-bit is not superseded at 32 B, if done properly:**
   - use a quantization-aware model;
   - **mean-centre before taking signs**;
   - score asymmetrically with a float query.
   - MHR's Table 12 (arXiv 2609.07276, AAAI'27): off-the-shelf nomic at 256 bits scores .422 nDCG@10 (Hamming) → .521 (asymmetric) → **.568 (centred asymmetric)**. A trained MHR head reaches .570. *(Table values come from a model-extracted summary; verify them against the PDF.)*
   - **Superseded:** Hamming scoring; f16 as the only rerank tier (use 2–4 bit/dim codes instead); and 1-bit codes below 32 B, where learned hash codes win clearly (MHR 16 B .502 vs .404 for the best compact baseline, verified in the abstract).
4. **Extreme tails are often implementation artifacts.** Elastic's simdvec post (May 2026) took p99.9 from 237 to 30 ms and p99.99 from 9.1 s to 55 ms on 18M MS MARCO vectors by removing per-comparison heap copies.
5. **Public traces don't show "dozens in parallel".**
   - DeepResearchGym logs: 14.3M queries, CC-BY-4.0, `cx-cmu/deepresearchgym-agentic-search-logs` (verified). Sessions average ~4 steps, are mostly sequential, and 32% of transitions are near-duplicate repetitions.
   - BrowseComp-Plus (ACL'26): 6–24 search calls per task depending on the agent.
   - The workload model should therefore be rounds × width, with repetition, not one N-wide burst.

## Techniques by evidence (2025–26)

| Technique | Source | Evidence | Status |
|---|---|---|---|
| Fixed-size clusters + boundary replication, learned pre-search pruning | **Helmsman**, OSDI'26 (RedNote, clustering-based ANN on flash) | Venue and "leveling-learned pruning" verified. p99.9 < 20 ms at 90% recall on SIFT-100M and 1.1–1.6× throughput from learned pruning are from the advisor's full-text read | strongest tail evidence for a partition engine |
| Capacity-constrained learned partition (auction) + probe network | Cluster with Auctions, arXiv 2607.13728 (Meta) | 4.7× / 2.4× QPS on out-of-distribution (OOD) sets; 1.1–1.3× in-distribution. Weak baselines; no code | preprint, NeurIPS'26 poster |
| Pre-search recall-curve prediction → nprobe | QASP, arXiv 2607.29606 (Amazon, ICDE'27) | "99% recall with 80% less data access"; no tail numbers | code available |
| Adaptive partition scanning + maintenance | Quake, OSDI'25 | **means only, no percentiles**; recall std 0.025 → 0.008 | don't cite as tail evidence |
| Task-batched search (shared reads across a batch of related queries) | CoWalk, arXiv 2610.38404; CaGR-RAG / CALL | 31–67% of a batch's I/Os are redundant; 3–6.9× throughput (graph on SSD); "up to" 51.6% p99 cut (disk IVF) | preprints; no CPU in-RAM IVF paper exists, so this is a gap |
| Near-duplicate query cache | QVCache, HaS (ICDE'26) | 24–37% lower latency for 1–2% accuracy loss | justified by the 32% repetition rate |
| Variance-aware multi-bit codes | SAQ, SIGMOD'26 | 2.5–2.7× lower error than Extended RaBitQ at 4 bits; 68–85× faster encode; ≤10M scale | rerank-tier candidate; C++ code (AVX-512) |
| Block FWHT + fixed Lloyd-Max codebooks sized for PSHUFB | RSLM, arXiv 2608.30384 (Google) | beats ScaNN at 1 bit on GloVe; no RaBitQ comparison | preprint |
| Learned hash head (GPU-trained) | MHR, AAAI'27 | wins at 8–16 B; ties centred sign bits at 32 B; prefix cascade 1.6–3.7× faster | the frozen-encoder variant is untested, an open experiment |
| In-RAM code prefix + bound-pruned SSD reads | RaBitQ-SSD, arXiv 2610.02652 | 10B vectors on one machine, > 3k QPS (abstract only) | preprint |
| Pipelined SSD graph search | PipeANN, OSDI'25 | 35% of DiskANN latency at 1B; struggles under high concurrency | rerank tier only |

## Embedding models (no equal-bytes cross-model table exists; measure it)
- Qwen3-Embedding-0.6B (Apache, Matryoshka): strong float scores; no published binary retention.
- voyage-4-nano (Apache, 2048→256, quantization-aware training claimed): benchmark-dependent swings.
- jina-v5-text-small: binary costs 1.9 pts on MTEB retrieval, but the licence is **CC-BY-NC**.
- EmbeddingGemma 2 (Oct 2026): no binary numbers.
- HAKARI-Bench (arXiv 2606.22778, 33 models): average loss is −6.5 pts for binary, −1.95 for int8, −0.93 for binary + float rescoring of the top 100.
- arXiv 2611.06859's "binary keeps 13% at 256-d" used naive numeric scoring without asymmetric scoring or rescoring. The scoring protocol dominates.

## Eval sources (agent workloads)
- DeepResearchGym agentic search logs (above).
- BrowseComp-Plus: 830 queries, 100k-doc corpus, real agent sub-query sets.
- TREC RAG 2025 narratives on MS MARCO v2.1 (participants issued ~10 sub-queries per topic).
- No public benchmark measures tail latency under concurrent fan-out.
