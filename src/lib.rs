//! onebit: a filtered, 1-bit IVF vector search engine.
//!
//! Layout (see PLAN.md for the day-by-day build order):
//! - [`io`]      — [`io::Matrix`] (f32 in RAM), [`io::F16Matrix`] (mmap'd f16 file), the
//!   [`io::Rows`] trait over both, and `.fvecs` / `.ivecs` readers/writers.
//! - [`topk`]    — bounded top-k heap shared by every index.
//! - [`flat`]    — exact brute-force search. Ground truth and the correctness oracle.
//! - [`metrics`] — recall@k and latency percentiles.
//! - [`ivf`]     — balanced spherical k-means + CSR inverted file index (B1).
//! - [`engine`]  — `Engine` trait + null / flat / ivf adapters for the load generator (E1).
//! - [`loadgen`] — open-loop load generator core: schedules, FIFO server, records (E1).
//! - [`quant`]   — 1-bit sign codes, the α′ estimator, ablation encoders, RaBitQ rotation,
//!   4-bit tier-2 records (B2). Pure per-vector maths.
//! - [`search`]  — tier-1 / tier-2 storage for an IVF partition and the coded query path:
//!   route → tier-1 scan → rerank (B2).
//! - [`kernel`]  — the tier-1 scan kernel: 32-code transposed blocks, u8 lookup tables,
//!   scalar / NEON / AVX2 block scorers with a float + threshold stage (B3).

pub mod engine;
pub mod flat;
pub mod io;
pub mod ivf;
pub mod kernel;
pub mod loadgen;
pub mod metrics;
pub mod quant;
pub mod search;
pub mod topk;
