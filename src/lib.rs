//! onebit: a CPU vector search engine. A balanced IVF partition over 32-byte
//! residual sign codes, scanned with a SIMD lookup-table kernel and reranked
//! with 6-bit codes, on an allocation-free query path over a memory-mapped
//! index; plus the open-loop load generator that measures it.
//!
//! Query path, in order: [`search::Searcher`] routes to centroids ([`ivf`]),
//! picks how many lists to scan ([`budget`]), scans their codes ([`kernel`])
//! into a candidate buffer ([`collect`]), and reranks the best `k′` with
//! tier-2 records ([`tier2`], maths in [`quant`]). [`batch`] answers the
//! sub-queries of one round with one shared scan.
//!
//! - [`io`]      — [`io::Matrix`] (f32 in RAM), [`io::F16Matrix`] (mmap'd f16 file), the
//!   [`io::Rows`] trait over both, and `.fvecs` / `.ivecs` readers/writers.
//! - [`topk`]    — bounded top-k heap: exact search, the exact-rows IVF path, and the oracle
//!   the collector is tested against.
//! - [`flat`]    — exact brute-force search. Ground truth and the correctness oracle.
//! - [`metrics`] — recall@k and latency percentiles.
//! - [`ivf`]     — balanced spherical k-means and the CSR inverted lists; boundary replication.
//! - [`quant`]   — tier-1 sign codes and the α′ estimator, tier-2 b-bit records, the
//!   ablation encoders and the RaBitQ rotation. Pure per-vector maths.
//! - [`search`]  — the per-vector codes of a partition ([`search::Codes`]) and the
//!   allocation-free query pipeline over them: route → budget → scan → rerank.
//! - [`budget`]  — how many lists a query scans: fixed nprobe or the capped ε-rule.
//! - [`collect`] — the tier-1 candidate collector: an append buffer with a cached threshold,
//!   exact top-k′ without a heap.
//! - [`kernel`]  — the tier-1 scan kernel: 32-code transposed blocks, u8 lookup tables,
//!   scalar / NEON / AVX2 block scorers with a float + threshold stage.
//! - [`tier2`]   — the rerank's tier-2 scorer, scalar / NEON, bit-identical to [`quant`].
//! - [`batch`]   — the burst-batched scan: one shared tier-1 pass for the queries of a round,
//!   bit-identical per query to `Searcher::search`.
//! - [`buf`]     — [`buf::Buf`]: an array that is owned or a checked view of a mapped file.
//! - [`index`]   — the persistent index: a directory of checksummed arrays, loaded by mmap.
//! - [`mem`]     — peak RSS and physical footprint, for build and load reports.
//! - [`engine`]  — the `Engine` trait and its null / flat / ivf / coded / batched adapters.
//! - [`loadgen`] — the open-loop load generator: schedules, queue disciplines, admission,
//!   workers and one record per sub-query.
//! - [`fanout`]  — the fan-out timing stand-in: one question = S shard searches on a pool of
//!   T threads, merged into the global top k.
//! - [`cli`]     — flag parsing shared by the binaries.

pub mod batch;
pub mod budget;
pub mod buf;
pub mod cli;
pub mod collect;
pub mod engine;
pub mod fanout;
pub mod flat;
pub mod index;
pub mod io;
pub mod ivf;
pub mod kernel;
pub mod loadgen;
pub mod mem;
pub mod metrics;
pub mod quant;
pub mod search;
pub mod tier2;
pub mod topk;
