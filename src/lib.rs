//! onebit: a filtered, 1-bit IVF vector search engine.
//!
//! Layout (see PLAN.md for the day-by-day build order):
//! - [`io`]      — [`io::Matrix`] (f32 in RAM), [`io::F16Matrix`] (mmap'd f16 file), the
//!   [`io::Rows`] trait over both, and `.fvecs` / `.ivecs` readers/writers.
//! - [`topk`]    — bounded top-k heap: exact search, the exact-rows IVF path, and the oracle
//!   the collector is tested against.
//! - [`flat`]    — exact brute-force search. Ground truth and the correctness oracle.
//! - [`metrics`] — recall@k and latency percentiles.
//! - [`ivf`]     — balanced spherical k-means + CSR inverted file index (B1).
//! - [`engine`]  — `Engine` trait + null / flat / ivf adapters for the load generator (E1).
//! - [`loadgen`] — open-loop load generator core: schedules, FIFO server, records (E1).
//! - [`quant`]   — 1-bit sign codes, the α′ estimator, ablation encoders, RaBitQ rotation,
//!   4-bit tier-2 records (B2). Pure per-vector maths.
//! - [`search`]  — tier-1 / tier-2 storage for an IVF partition (B2) and the allocation-free
//!   query pipeline over it: `Searcher`, `Scratch`, route → budget → scan → rerank (B4).
//! - [`budget`]  — how many lists a query scans: fixed nprobe or the ε-rule, with a hard cap (B4).
//! - [`collect`] — the tier-1 candidate collector: an append buffer with a cached threshold,
//!   exact top-k′ without a heap (B4).
//! - [`kernel`]  — the tier-1 scan kernel: 32-code transposed blocks, u8 lookup tables,
//!   scalar / NEON / AVX2 block scorers with a float + threshold stage (B3).
//! - [`buf`]     — [`buf::Buf`]: an array that is owned or a checked view of a mapped file (5a).
//! - [`index`]   — the persistent index: save to a directory of checksummed arrays, load by
//!   memory-mapping (5a).
//! - [`mem`]     — peak RSS and physical footprint, for build and load reports (5a).
//! - [`batch`]   — the burst-batched scan: one shared tier-1 pass for the queries of a round,
//!   bit-identical per query to `Searcher::search` (T4).
//! - [`tier2`]   — the tier-2 scorer of the rerank: sixteen b-bit codes unpacked and scored per
//!   step, scalar / NEON, bit-identical to the reference in [`quant`] (B4b).

pub mod batch;
pub mod budget;
pub mod buf;
pub mod collect;
pub mod engine;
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
