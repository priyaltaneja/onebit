# onebit: project brief

## Why this exists
Priyal is applying to Exa's **Software Engineer, Intern** role (San Francisco, in person) through a referral. `onebit` is the portfolio project that closes the two gaps on the resume: **Rust/C++ systems work** and **search/retrieval work**. The target is a showcase-ready v1 in about 2 weeks.

## What the job posting says
- **Requirements**
  - Enrolled in CS, Engineering, Physics or a related field.
  - Willing to take a semester off to work full-time in SF. No remote or part-time.
  - Experience with a high-performance language (C++, Rust, etc.).
  - "You often code technically difficult or interesting projects for fun."
  - "You care about the problem of finding high quality information."
- **Example projects** listed in the posting:
  1. Recreate Google-level keyword search over 10B pages in 1 month.
  2. Build a state-of-the-art crawler that works optimally for any website.
  3. **Build a custom vector database that runs over a billion vectors in under 100 ms.** (This one.)
- **Pay and logistics:** $100K–$200K annualized. Visa sponsorship offered. Projects are assigned flexibly by interest.
- **Reported interview loop** (third-party sources, weakly sourced): a rapid-fire 15-minute screen (CS facts, probability, back-of-envelope design), then a take-home, then a paid working-trial day in SF.

## What Exa is
- **Product:** a search engine built for AI agents rather than people. Exa runs its own crawler, trains its own embedding models, and built its own vector database in Rust.
  - The vector database design is IVF clustering, Matryoshka truncation, binary quantization, SIMD scoring and inverted-index filters ([blog](https://exa.ai/blog/building-web-scale-vector-db)).
- **Products:** Search/Contents API, Deep (parallel research agents), Websets, Monitors, and newer data products: Exa Flights, Exa for Finance, Exa Library.
- **Customers:** Cursor, Cognition, AWS, Vercel and others. Exa reports 1M+ developers and 8,000 companies.
- **Funding:** $500M Series D at a $7B valuation, led by Menlo Ventures, announced Dec 9 2026. Menlo says Exa has passed $100M ARR. About 100 people, all in SF.

## Why the vector database over the other two ideas
- **Keyword search:** tantivy, an existing Rust search library, is very hard to beat, so the likely headline is "slower than tantivy".
- **Crawler:** network-bound, hard to measure reproducibly, and carries legal and politeness risk.
- **Vector database:** it closes the Rust gap and plays to Priyal's strength in controlled experiments. Her Multi-LoRA benchmark asked "what actually limits X?" and this project asks the same question. It also mirrors a design Exa has published, so an Exa engineer will recognise the problem straight away.

## How it compares to the industry (be honest about this)
1-bit or binary quantization with full-precision rescoring is **mainstream** now:
- **RaBitQ** (SIGMOD 2024): 1-bit codes with theoretical error bounds. FAISS has IVF-RaBitQ indexes.
- **Elasticsearch BBQ:** derived from RaBitQ.
- **Qdrant, Weaviate, Milvus:** binary quantization with oversampling and rescoring.
- **Cohere and mixedbread:** ship binary embeddings.
- **ScaNN:** anisotropic quantization with 4-bit fast-scan lookup tables.
- **turbopuffer and LanceDB:** IVF on object storage.
- **DiskANN and SPANN:** SSD-resident indexes.

So the technique is not novel. **What is new is the measurement**, focused on one question (decided Dec 10 2026): **what sets tail latency when an agent fans out dozens of parallel searches, and what cuts it?** Exa's Dec 2026 Exa 3.1 post names exactly this ("slow p95 searches can stall parallel tool calls"), yet Exa publishes no vector-DB latency or recall numbers. Supporting measurements: the recall cost of each compression step, and ANN recall versus real relevance (nDCG@10 on TREC DL).

**RaBitQ must be included** (as the upgrade over Exa's raw sign bits). It is the obvious question an Exa engineer will ask.

Exa's published numbers (2024 design and 2025–26 posts) and the literature shortlist are in [docs/research.md](docs/research.md).

## State as of Dec 11 2026 (v1 built; timed tail runs and Linux pending)
- **Deliverable:** [README.md](README.md) is now the short write-up (headline table, how it works, findings, corrections, 1B extrapolation, status). The stage-by-stage notebook it replaced is in [docs/results/](docs/results/README.md), one file per stage, text unchanged.
- **Built and measured on work and quality** (last commit 6d03192; 265 tests): balanced IVF, 32-byte residual sign codes, NEON lookup-table kernel, append-buffer collector, 6-bit NEON rerank, allocation-free pipeline, mmap index (B1–B5); open-loop fan-out harness (E1); agent workloads (E2); baseline under fan-out plus the FAISS comparison (E3); boundary replication (T2); learned budget, offline only (T3); scheduling and admission policies (T1); batched-scan kernel (T4).
- **Headline (MS MARCO 8.8M, default nprobe 256, k′ 2,000):** 38.1 B/vector hot; nDCG@10 0.4063 on dev-small, −0.0138 [−0.0170, −0.0106] vs exact 768-d; recall@50 0.9547 vs exact 256-d; about 400 QPS/core (provisional), so the 1,500 QPS/core target is **missed** at this quality; 1.1 to 2.2× FAISS IVF-PQ fast-scan at equal bytes (provisional, same-pass ratios). The 0.95 line is really nprobe 220 (891,714 codes, 10.1% of the corpus).
- **Findings:** routing, not compression, is the bottleneck; 4-bit rerank cannot pass, so 6-bit; replication does not cut work at the target; the learned budget is a throughput lever, not a tail fix; FIFO already serves rounds together; batching shares arithmetic, not memory; no public trace shows parallel width. The fan-out tail is queue wait (96 to 100% of the slowest 0.1% on w = 8 bursts), and bursting costs 3.7 to 6.4× round p95 over dispersed.
- **Not yet true, do not claim:** any measured 1B number; any p99.9; any Linux or AVX2 result (AVX2 compiles, has never run); any *timed* gain from T1, T2, T3 or T4 (T1 and T3 are replays and simulations, T4 a single-thread microbenchmark on a machine labelled dirty). All Mac latencies are provisional.
- **Pending:** timed T1 and T4 grids on AC power (`scripts/run_pending_timed.sh`; docs/eval.md §7b, §7c); T2 and T3 timed runs if time allows; P2 Linux bare-metal confirmation, awaiting approval to spend.
- **Who wrote the code:** subagents, stage by stage, with a line-by-line explainer per core module in `docs/engine/` for interview prep (see Decisions).

## Decisions (Dec 10 2026)
- Search runs on **CPU in Rust** (Exa's vector DB is Rust; their published design is CPU SIMD). Rented GPUs (vast.ai) only for offline embedding and k-means.
- **Design is spec-first, from 2025–26 research, not a copy of Exa's 2024 post** (decided after a design-neutral research sweep; see docs/research.md). Phases: (1) base engine (balanced IVF, residual sign codes, NEON LUT kernel, 4-bit rerank), (2) fan-out tail-latency eval, (3) tail cuts (admission control, boundary replication, learned probe budget). v1 scope and day plan in PLAN.md §5; red-teamed by a Fable advisor.
- Compute: $0 until the base gate (local MPS embedding + numpy ground truth), then ≤ ~$30. Model bake-off only after the gate. No learned compression head.
- Embedding model: Snowflake arctic-embed-m-v1.5 (replaces nomic-embed-text-v1.5).
- Fable subagents act as advisors at each milestone (design review, eval design, code review).
- **Subagents now write all code, including the core engine** (Priyal's decision, Dec 10). Each core module gets a line-by-line explainer in `docs/engine/` for interview prep. One git commit per tested stage.

## Next steps
1. Run the pending timed grids on AC power, lid open, nothing else running; add their tables to `docs/results/t1.md` and `t4.md` and one line each to the README's findings and status.
2. P2 (Linux bare metal, about $10–20) once approved: AVX2 kernel's first run, pinned p99.9, rounds at w ≤ 32, FAISS under the same load generator.
3. Read the `docs/engine/` explainers until every line of the core modules can be defended in an interview.
4. Fill in the `[X]` numbers in the resume's onebit bullets (`~/Documents/exa-application/resume/Priyal_Taneja_Resume_Exa.tex`) from the README's headline table, then apply through the referral link.
