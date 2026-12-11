//! onebit: a filtered, 1-bit IVF vector search engine.
//!
//! Layout (see PLAN.md for the day-by-day build order):
//! - [`io`]      — `.fvecs` / `.ivecs` readers/writers and the [`io::Matrix`] type.
//! - [`topk`]    — bounded top-k heap shared by every index.
//! - [`flat`]    — exact brute-force search. Ground truth and the correctness oracle.
//! - [`metrics`] — recall@k and latency percentiles.
//! - [`ivf`]     — k-means + inverted file index.            (TODO: Day 2)
//! - [`quant`]   — Matryoshka truncation + 1-bit codes.       (TODO: Day 3)
//! - [`kernel`]  — scalar + NEON scoring kernels.             (TODO: Day 4–5)

pub mod flat;
pub mod io;
pub mod ivf;
pub mod kernel;
pub mod metrics;
pub mod quant;
pub mod topk;
