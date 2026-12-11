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

## State as of Dec 10 2026 (Day 1 done)
- **Built:** exact-search oracle, top-k heap, fvecs I/O, recall and latency metrics, `gt` and `bench` binaries, and the dbpedia-100k dataset (3072-d OpenAI embeddings). All 7 tests pass. Ground truth was cross-checked against numpy: 100% set overlap.
- **Finding:** truncating to 256-d alone keeps 57% of the true top-10, so truncation needs rescoring. Throughput roughly tracks bytes scanned, but the effective rate rises from 46 GB/s (3072-d) to ~70 GB/s (≤256-d), so "memory-bound at 46 GB/s" was wrong and is corrected in README.md.
- **Harness fixes (Dec 10):** `TopK` now breaks ties by id regardless of insertion order (needed for IVF ≡ flat); `recall_at_k` counts duplicate ids once (needed for SOAR). 9 tests pass.
- **Stubs left for Priyal to write:** `src/ivf.rs` (Day 2), `src/quant.rs` (Day 3), `src/kernel.rs` (Days 4–5). She has to be able to explain every line of these in an interview, so **guide, review and test, but don't write the core engine for her unless she asks.**

## Decisions (Dec 10 2026)
- Search runs on **CPU in Rust** (Exa's vector DB is Rust; their published design is CPU SIMD). Rented GPUs (vast.ai) only for offline embedding and k-means.
- **Design is spec-first, from 2025–26 research, not a copy of Exa's 2024 post** (decided after a design-neutral research sweep; see docs/research.md). Phases: (1) base engine (balanced IVF, residual sign codes, NEON LUT kernel, 4-bit rerank), (2) fan-out tail-latency eval, (3) tail cuts (admission control, boundary replication, learned probe budget). v1 scope and day plan in PLAN.md §5; red-teamed by a Fable advisor.
- Compute: $0 until the base gate (local MPS embedding + numpy ground truth), then ≤ ~$30. Model bake-off only after the gate. No learned compression head.
- Embedding model: Snowflake arctic-embed-m-v1.5 (replaces nomic-embed-text-v1.5).
- Fable subagents act as advisors at each milestone (design review, eval design, code review).
- **Subagents now write all code, including the core engine** (Priyal's decision, Dec 10). Each core module gets a line-by-line explainer in `docs/engine/` for interview prep. One git commit per tested stage.

## Next steps
1. **B0 (Claude):** embed MS MARCO 8.8M locally with arctic-embed-m-v1.5 (50k-shard throughput test first).
2. **B1 (Priyal):** balanced spherical k-means + capacity assignment + CSR IVF in `src/ivf.rs`. Invariant: nprobe = nlist is bit-identical to flat.
3. Keep README.md results current after every experiment. The README is the deliverable an interviewer reads.
4. When v1 lands, fill in the `[X]` numbers in the resume's onebit bullets (`~/Documents/exa-application/resume/Priyal_Taneja_Resume_Exa.tex`), then apply through the referral link.
