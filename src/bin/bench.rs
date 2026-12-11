//! Benchmark harness: runs every query one at a time on one thread, records
//! per-query latency and recall against ground truth, prints a summary and
//! appends JSON lines to results/runs.jsonl for plotting.
//!
//!   cargo run --release --bin bench -- data/dbpedia100k flat [DIMS]
//!   cargo run --release --bin bench -- data/dbpedia100k ivf <NLIST> [DIMS] [SLACK]
//!   cargo run --release --bin bench -- data/dbpedia100k ivfq <NLIST> [DIMS] [SLACK] [ENCODERS]
//!   cargo run --release --bin bench -- data/dbpedia100k ivfk <NLIST> [DIMS] [SLACK]
//!   cargo run --release --bin bench -- data/dbpedia100k ivfs <NLIST> [DIMS] [SLACK]
//!   cargo run --release --bin bench -- data/dbpedia100k ivft <NLIST> [DIMS] [SLACK]
//!   cargo run --release --bin bench -- index --index <DIR> --queries <Q.f16> --truth <T.ivecs> [...]
//!   cargo run --release --bin bench -- ceiling --index <DIR> --rows <BASE.f16> --queries <Q.f16> --cands <TOP500.ivecs> --cand-scores <TOP500.fvecs>
//!   cargo run --release --bin bench -- budget --index <DIR> --fit-queries <FIT.f16> --queries <Q.f16> --truth <T.ivecs> [...]
//!
//! Every arm but `index` expects <dir>/base.fvecs, <dir>/queries.fvecs and <dir>/gt100.ivecs.
//!
//! - DIMS: Matryoshka-truncate base and queries to DIMS and renormalise.
//!   Omitted, `full`, or equal to the stored dimension = no truncation.
//! - SLACK (ivf, ivfq, ivfk, ivfs, ivft): capacity slack, default 1.2; `inf` = unconstrained.
//! - ENCODERS (ivfq): `all` (default) or a comma-separated list of the preset
//!   names in `quant::Encoder::PRESETS`, e.g. `residual,rabitq`.
//!
//! **The `ivfq` arm (B2)** measures recall, not latency. On one partition it
//! runs (1) the tier-2 ceiling test for every bit width (4, 5, 6, 8) and both
//! variants, (2) the exact-rows reference and (3) the tier-1 encoder
//! ablation; see `bench_ivfq`. It needs the same-dimension truth file
//! described below.
//!
//! **The `ivfk` arm (B3)** compares the two tier-1 scans on one partition and
//! the default encoder: the scalar f32 estimator and the u8 lookup-table
//! kernel. Recall after the tier-2 rerank must agree within 0.5 points; see
//! `bench_ivfk`. It needs the same-dimension truth file too.
//!
//! **The `ivfs` arm (B4)** runs the real query pipeline
//! (`Searcher::search` with one reused `Scratch`: no allocation per query)
//! and reports recall, robustness, work and the stage split over a grid of
//! nprobe × k′ for 4-, 6- and 8-bit tier 2, the fixed budget against the
//! ε-rule at matched mean work, and the rerank with and without prefetch;
//! see `bench_ivfs`. It needs the same-dimension truth file too.
//!
//! **The `ivft` arm (B4b)** checks and times the tier-2 scorer end to end:
//! the pipeline with the scalar reference and with the SIMD scorer must
//! return the same hits (ids and score bits) on every query, and recall must
//! equal that of B4's order of additions; see `bench_ivft`. It needs the
//! same-dimension truth file too.
//!
//! **The `index` arm (B5)** runs the same pipeline on a *saved* index
//! (`build-index`, docs/engine/index_format.md) with f16 queries and a truth
//! file, so a sweep over nprobe × k′ costs no rebuild; see `bench_index` for
//! its flags and docs/eval.md for the result-file formats. **`ceiling`** is
//! the tier-2 ceiling test of `ivfq` on a saved partition and an f16 base
//! (`bench_ceiling`); **`budget`** is the fixed-vs-ε comparison of `ivfs`
//! with ε fitted on one query file and evaluated on another (`bench_budget`).
//!
//! **Same work for every index.** Both arms fetch the top `K` = 50 per query,
//! so their QPS columns are comparable; recall@10 is read off the first 10 of
//! those 50 hits.
//!
//! **Warm-up.** The first `WARMUP` queries are run first and never timed, so
//! page faults and cold caches don't land in the numbers. They are not run a
//! second time either: a repeated query would find its own lists already in
//! cache and look faster than a fresh one. Their results still count for
//! recall, which does not depend on timing, so recall is over all queries
//! and latency over the rest (`queries_timed` in the JSON).
//!
//! **Two ground truths (ivf arm).** `gt100.ivecs` holds the neighbours in the
//! full stored dimension, so recall against it mixes truncation loss with IVF
//! loss. To isolate the IVF loss, the ivf arm also reads the neighbours
//! computed *at the truncated dimension*, from `<dir>/gt100_d<DIMS>.ivecs`
//! (or the path in the env var `ONEBIT_GT_SAME_DIM`), if that file exists:
//!
//!   cargo run --release --bin gt -- data/dbpedia100k/base.fvecs \
//!       data/dbpedia100k/queries.fvecs data/dbpedia100k/gt100_d256.ivecs 100 256
//!
//! That file is checked for free: at `nprobe = nlist` the index is exact, so
//! recall@50 against it must be exactly 1. Anything else means the truth file
//! is stale or belongs to another dimension or dataset, and the run aborts.
//!
//! Note: this is closed-loop, one query at a time — it measures service time,
//! not latency under load. The open-loop load generator (E1) is separate, to
//! avoid coordinated omission.

use onebit::budget::Budget;
use onebit::index::{self, LoadOptions, Verify};
use onebit::io::{self, F16Matrix, Matrix, Rows};
use onebit::ivf::{Ivf, IvfParams, QueryStats};
use onebit::quant::{self, Encoder};
use onebit::kernel::{Kernel, LutU8};
use onebit::search::{CodeParams, Codes, Rerank, Scratch, SearchParams, Searcher, Tier1Scan, Tier2Kind};
use onebit::tier2::Tier2Scorer;
use onebit::topk::Hit;
use onebit::{flat, metrics};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: bench index --index DIR --queries Q.f16 --truth T.ivecs [see the header of bench_index]\n       bench ceiling ... | bench budget ...  [see the headers of bench_ceiling, bench_budget]\n       bench <data-dir> flat [DIMS]\n       bench <data-dir> ivf <NLIST> [DIMS] [SLACK]\n       bench <data-dir> ivfq <NLIST> [DIMS] [SLACK] [ENCODERS]\n       bench <data-dir> ivfk <NLIST> [DIMS] [SLACK]\n       bench <data-dir> ivfs <NLIST> [DIMS] [SLACK]\n       bench <data-dir> ivft <NLIST> [DIMS] [SLACK]";

/// Hits fetched per query by every index.
const K: usize = 50;

/// Queries run before timing starts (fewer if the query set is tiny).
const WARMUP: usize = 20;

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Short git SHA of the working tree, with `-dirty` appended when there are
/// uncommitted changes, or "unknown" outside a git checkout. Stored with
/// every result line so a number can be traced to the code that produced it.
fn git_sha() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match run(&["rev-parse", "--short", "HEAD"]) {
        Some(sha) if !sha.is_empty() => {
            // Untracked files are ignored: only edits to tracked code count.
            let dirty = run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{sha}-dirty") } else { sha }
        }
        _ => "unknown".to_string(),
    }
}

fn append_result(line: &str) -> std::io::Result<()> {
    std::fs::create_dir_all("results")?;
    let mut f = OpenOptions::new().create(true).append(true).open("results/runs.jsonl")?;
    writeln!(f, "{line}")
}

/// Parse the optional DIMS argument and truncate if it asks for fewer
/// dimensions than are stored.
fn maybe_truncate(arg: Option<&String>, base: Matrix, queries: Matrix) -> (Matrix, Matrix) {
    match arg.map(String::as_str) {
        None | Some("full") => (base, queries),
        Some(s) => {
            let d: usize = s.parse().expect("DIMS must be an integer or 'full'");
            if d == base.dim {
                (base, queries)
            } else {
                (base.truncate_dims(d, true), queries.truncate_dims(d, true))
            }
        }
    }
}

/// One run over the query set.
struct Pass {
    /// Result ids for every query, warm-up queries included (for recall).
    results: Vec<Vec<u32>>,
    /// Latency of each timed query, i.e. queries `warmup..`, in query order.
    lat: Vec<Duration>,
    /// Number of leading queries that were run untimed.
    warmup: usize,
}

/// Run `search(i)` once for every query `i` in `0..nq`: first the warm-up
/// queries, untimed, then the rest, timed one by one. Only the search call
/// itself sits between the two clock readings.
fn run_pass(nq: usize, mut search: impl FnMut(usize) -> Vec<Hit>) -> Pass {
    let ids = |hits: Vec<Hit>| -> Vec<u32> { hits.into_iter().map(|h| h.id).collect() };
    // At most half the queries, so a tiny query set still has a timed part.
    let warmup = WARMUP.min(nq / 2);
    let mut results = Vec::with_capacity(nq);
    let mut lat = Vec::with_capacity(nq - warmup);

    // Pass 1: warm-up, not timed.
    for i in 0..warmup {
        results.push(ids(std::hint::black_box(search(i))));
    }
    // Pass 2: the measured set. No query from pass 1 is repeated.
    for i in warmup..nq {
        let t = Instant::now();
        let hits = search(i);
        lat.push(t.elapsed());
        results.push(ids(hits));
    }
    Pass { results, lat, warmup }
}

/// Mean recall@k of `results` (one id list per query) against `truth`.
fn mean_recall(results: &[Vec<u32>], truth: &[Vec<u32>], k: usize) -> f64 {
    results.iter().zip(truth).map(|(r, t)| metrics::recall_at_k(r, t, k)).sum::<f64>() / results.len() as f64
}

/// Exact search: one configuration, recall against the full-dimension truth.
fn bench_flat(base: &Matrix, queries: &Matrix, gt: &[Vec<u32>]) -> std::io::Result<()> {
    let nq = queries.len();
    let pass = run_pass(nq, |i| flat::search(base, queries.row(i), K));
    let (r10, r50) = (mean_recall(&pass.results, gt, 10), mean_recall(&pass.results, gt, K));
    let timed = pass.lat.len();
    let total: Duration = pass.lat.iter().sum();
    let s = metrics::summarize(pass.lat);
    let qps = timed as f64 / total.as_secs_f64();

    println!(
        "index=flat n={} dim={} queries={nq} (timed {timed}) k={K}\n  recall@10={r10:.4} recall@{K}={r50:.4}  QPS/core={qps:.1}\n  p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.3}ms",
        base.len(), base.dim, ms(s.p50), ms(s.p95), ms(s.p99), ms(s.max)
    );
    append_result(&format!(
        r#"{{"index":"flat","n":{},"dim":{},"queries":{nq},"queries_timed":{timed},"k":{K},"recall_at_10":{r10:.5},"recall_at_50":{r50:.5},"qps_per_core":{qps:.2},"p50_ms":{:.4},"p95_ms":{:.4},"p99_ms":{:.4},"max_ms":{:.4},"git":"{}"}}"#,
        base.len(), base.dim, ms(s.p50), ms(s.p95), ms(s.p99), ms(s.max), git_sha()
    ))
}

/// Balanced IVF: build once, then sweep nprobe in-process.
///
/// `gt_full` is the truth in the stored dimension; `gt_same` (optional) is
/// the truth in the dimension the index was built at. Because scoring inside
/// a list is exact, recall@50 against `gt_same` is exactly PLAN's "routing
/// recall": the fraction of the true top-50 that lies in the probed lists.
fn bench_ivf(
    base: &Matrix,
    queries: &Matrix,
    gt_full: &[Vec<u32>],
    gt_same: Option<&[Vec<u32>]>,
    nlist: usize,
    slack: f64,
) -> std::io::Result<()> {
    let ivf = match Ivf::build(base, &IvfParams::new(nlist, slack)) {
        Ok(ivf) => ivf,
        Err(e) => {
            eprintln!("ivf build failed: {e}");
            std::process::exit(2);
        }
    };
    let b = &ivf.stats;
    println!("{b}");
    let build_s = (b.train_time + b.score_time + b.assign_time + b.pack_time).as_secs_f64();

    let sha = git_sha();
    let nq = queries.len();
    // JSON has no infinity: unconstrained slack is written as null. A recall
    // that was not measured (no same-dimension truth file) is null as well,
    // so it can never be mistaken for a number.
    let slack_json = if slack.is_finite() { format!("{slack}") } else { "null".to_string() };
    let json_or_null = |r: Option<f64>| r.map_or("null".to_string(), |v| format!("{v:.5}"));
    let show = |r: Option<f64>| r.map_or("-".to_string(), |v| format!("{v:.4}"));

    let mut nprobes: Vec<usize> = [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&p| p < nlist).collect();
    nprobes.push(nlist);

    println!(
        "{:>6} {:>8} {:>8} {:>8} {:>8} {:>9} {:>8} {:>8} {:>9} {:>9} {:>8} {:>8}",
        "nprobe", "r10full", "r50full", "r10same", "r50same", "QPS/core", "p50_ms", "p99_ms", "codes", "codes_p99", "cent_ns", "scan_ns"
    );
    for nprobe in nprobes {
        // The search closure also files each query's stats record. That
        // happens inside the timed region but is a single 32-byte push into
        // a preallocated vector.
        let mut st = QueryStats::default();
        let mut stats: Vec<QueryStats> = Vec::with_capacity(nq);
        let pass = run_pass(nq, |i| {
            let hits = ivf.search(queries.row(i), K, nprobe, &mut st);
            stats.push(st);
            hits
        });

        let (r10_full, r50_full) = (mean_recall(&pass.results, gt_full, 10), mean_recall(&pass.results, gt_full, K));
        let r10_same = gt_same.map(|gt| mean_recall(&pass.results, gt, 10));
        let r50_same = gt_same.map(|gt| mean_recall(&pass.results, gt, K));

        // Free check of the truth file: probing every list is exact search,
        // so it must reproduce the same-dimension truth completely.
        if nprobe == nlist {
            if let Some(r) = r50_same {
                assert!(
                    r == 1.0,
                    "recall@{K} at nprobe = nlist is {r}, expected exactly 1: the same-dimension truth \
                     (ONEBIT_GT_SAME_DIM or <dir>/gt100_d<DIMS>.ivecs) does not match this base/queries/DIMS"
                );
            }
        }

        // Work counters are deterministic, so they are reported over all
        // queries. Times are reported over the timed queries only.
        let mut codes: Vec<u32> = stats.iter().map(|s| s.codes_scanned).collect();
        codes.sort_unstable();
        let codes_mean = codes.iter().map(|&c| c as f64).sum::<f64>() / nq as f64;
        // Nearest-rank p99, same definition as metrics::percentile.
        let codes_p99 = codes[((0.99 * nq as f64).ceil() as usize).clamp(1, nq) - 1];

        let timed = pass.lat.len();
        let timed_stats = &stats[pass.warmup..];
        let centroid_mean = timed_stats.iter().map(|s| s.centroid_ns as f64).sum::<f64>() / timed as f64;
        let scan_mean = timed_stats.iter().map(|s| s.scan_ns as f64).sum::<f64>() / timed as f64;
        let total: Duration = pass.lat.iter().sum();
        let s = metrics::summarize(pass.lat);
        let qps = timed as f64 / total.as_secs_f64();

        println!(
            "{nprobe:>6} {r10_full:>8.4} {r50_full:>8.4} {:>8} {:>8} {qps:>9.1} {:>8.4} {:>8.4} {codes_mean:>9.1} {codes_p99:>9} {centroid_mean:>8.0} {scan_mean:>8.0}",
            show(r10_same), show(r50_same), ms(s.p50), ms(s.p99)
        );
        append_result(&format!(
            concat!(
                r#"{{"index":"ivf","n":{},"dim":{},"queries":{},"queries_timed":{},"k":{},"nlist":{},"slack":{},"nprobe":{},"#,
                r#""recall_at_10":{:.5},"recall_at_50":{:.5},"recall_at_10_same_dim":{},"recall_at_50_same_dim":{},"#,
                r#""qps_per_core":{:.2},"p50_ms":{:.4},"p95_ms":{:.4},"p99_ms":{:.4},"max_ms":{:.4},"#,
                r#""codes_scanned_mean":{:.1},"codes_scanned_p99":{},"centroid_ns_mean":{:.0},"scan_ns_mean":{:.0},"#,
                r#""l_max":{},"list_min":{},"list_median":{},"list_max":{},"list_max_over_mean":{:.4},"#,
                r#""pct_not_top1":{:.3},"pct_beyond_top8":{:.3},"build_s":{:.3},"git":"{}"}}"#
            ),
            base.len(), base.dim, nq, timed, K, nlist, slack_json, nprobe,
            r10_full, r50_full, json_or_null(r10_same), json_or_null(r50_same),
            qps, ms(s.p50), ms(s.p95), ms(s.p99), ms(s.max),
            codes_mean, codes_p99, centroid_mean, scan_mean,
            b.capacity, b.min_list, b.median_list, b.max_list, b.max_over_mean,
            b.pct_not_top1, b.pct_beyond_top_m, build_s, sha
        ))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// B2: codes, the rerank tier and the encoder ablation
// ---------------------------------------------------------------------------

/// Probe counts swept by the `ivfq` arm.
const NPROBES: [usize; 4] = [8, 16, 32, 64];
/// The probe count at which every encoder is compared.
const ABLATION_NPROBE: usize = 32;
/// Candidate budgets k′. The scan runs once at the largest; the candidates
/// for a smaller k′ are a prefix of that list.
const KPRIMES: [usize; 5] = [50, 100, 200, 500, 1000];
/// The tier-2 ceiling test reranks the exact top `CEILING_DEPTH` (PLAN §2.2)
/// and must reach `CEILING_TARGET` recall@50.
const CEILING_DEPTH: usize = 500;
const CEILING_TARGET: f64 = 0.97;
/// Queries used for the estimator diagnostics (every scanned code of each).
const DIAG_QUERIES: usize = 100;

fn ids_of(hits: &[Hit]) -> Vec<u32> {
    hits.iter().map(|h| h.id).collect()
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// How well an estimator tracks the true score over a set of (estimate,
/// truth) pairs.
#[derive(Default)]
struct EstimatorFit {
    n: f64,
    sum_e: f64,
    sum_t: f64,
    sum_ee: f64,
    sum_tt: f64,
    sum_et: f64,
}

impl EstimatorFit {
    fn add(&mut self, estimate: f32, truth: f32) {
        let (e, t) = (estimate as f64, truth as f64);
        self.n += 1.0;
        self.sum_e += e;
        self.sum_t += t;
        self.sum_ee += e * e;
        self.sum_tt += t * t;
        self.sum_et += e * t;
    }

    /// `(correlation, slope, rmse)`.
    /// - correlation: Pearson, between estimate and truth (1 = perfect up to
    ///   an affine map; what ranking inside one list depends on);
    /// - slope: least-squares slope of estimate on truth (1 = unbiased scale;
    ///   below 1 = the estimator shrinks differences);
    /// - rmse: root-mean-square of `estimate − truth`, in score units.
    fn summary(&self) -> (f64, f64, f64) {
        let (me, mt) = (self.sum_e / self.n, self.sum_t / self.n);
        let cov = self.sum_et / self.n - me * mt;
        let (var_e, var_t) = (self.sum_ee / self.n - me * me, self.sum_tt / self.n - mt * mt);
        let mse = (self.sum_ee - 2.0 * self.sum_et + self.sum_tt) / self.n;
        (cov / (var_e * var_t).sqrt(), cov / var_t, mse.sqrt())
    }
}

/// B2 experiments on one partition (PLAN §5 row B2). Recall only: every
/// tier-1 scan here is pinned to the scalar reference estimator
/// (`Tier1Scan::Estimator`), so that all encoders, Hamming included, are
/// compared on the same footing and the B2 tables stay reproducible. Its
/// timings therefore say nothing about the B3 kernel; `ivfk` measures that.
///
/// 1. **Tier-2 ceiling test.** Rerank the *exact* top-500 with tier 2 and
///    measure recall@50, for every bit width and both variants (code of `x`,
///    code of `x − anchor`). Routing and tier 1 are out of the picture, so
///    this is the best any pipeline ending in that tier-2 code can do.
/// 2. **Exact-rows reference.** The B1 path (exact scores inside the probed
///    lists): the routing ceiling at each nprobe.
/// 3. **Encoder ablation.** For each tier-1 encoder: tier-1-only recall, then
///    recall after reranking k′ candidates with tier 2 (both variants) and
///    with exact rows. The exact-rerank number is also the share of the true
///    top-50 that tier 1 kept among its k′ candidates (an exact rerank finds
///    every true neighbour that is still there), i.e. the ceiling for any
///    rerank tier at that k′.
///
/// All recalls are recall@50 against the truth at the index's dimension
/// (`gt_same`) unless a column says "full" (truth at the stored dimension).
fn bench_ivfq(
    base: &Matrix,
    queries: &Matrix,
    gt_full: &[Vec<u32>],
    gt_same: &[Vec<u32>],
    nlist: usize,
    slack: f64,
    encoders: &[(&str, &str, Encoder)],
) -> std::io::Result<()> {
    // Every encoder is checked against the dimension before any work is done
    // or any result line is written: a sweep that dies halfway (RaBitQ needs
    // a power-of-two dimension) would leave a partial table in runs.jsonl.
    for (name, _, encoder) in encoders {
        if let Err(why) = encoder.validate(base.dim) {
            eprintln!("encoder '{name}' cannot run at dim {}: {why}", base.dim);
            std::process::exit(2);
        }
    }

    let ivf = match Ivf::build(base, &IvfParams::new(nlist, slack)) {
        Ok(ivf) => ivf,
        Err(e) => {
            eprintln!("ivf build failed: {e}");
            std::process::exit(2);
        }
    };
    println!("{}", ivf.stats);
    let sha = git_sha();
    let nq = queries.len();
    let slack_json = if slack.is_finite() { format!("{slack}") } else { "null".to_string() };
    let max_kprime = *KPRIMES.last().unwrap();
    let mut st = QueryStats::default();

    // Tier 2 does not depend on the tier-1 encoder, so every (variant, bit
    // width) is encoded once here; the ablation reuses the two 4-bit ones.
    let t = Instant::now();
    let variants = [(Tier2Kind::Direct, "direct"), (Tier2Kind::Residual, "residual")];
    let tier2: Vec<(&str, u8, Codes)> = variants
        .into_iter()
        .flat_map(|(kind, name)| quant::TIER2_BITS.map(|bits| (kind, name, bits)))
        .map(|(kind, name, bits)| {
            let params = CodeParams { tier2: Some(kind), tier2_bits: bits, ..CodeParams::default() };
            (name, bits, Codes::encode(&ivf, base, &params))
        })
        .collect();
    let four_bit = |variant: &str| -> &Codes {
        &tier2.iter().find(|(name, bits, _)| *name == variant && *bits == 4).expect("4-bit codes encoded").2
    };
    let (direct4, residual4) = (four_bit("direct"), four_bit("residual"));
    println!(
        "encoded tier 1 + tier 2 for {} tier-2 configurations in {:.2?}; hot {} B/vector",
        tier2.len(),
        t.elapsed(),
        direct4.hot_bytes_per_vector()
    );

    // ---- 1. Tier-2 ceiling test --------------------------------------------
    // Exact top-1000 per query (parallel across queries; not timed).
    let exact: Vec<Vec<Hit>> = flat::search_batch(base, queries, max_kprime);
    let exact_ids: Vec<Vec<u32>> = exact.iter().map(|h| ids_of(h)).collect();
    assert!(
        mean_recall(&exact_ids, gt_same, K) == 1.0,
        "exact search does not reproduce the same-dimension truth: wrong truth file for this base/queries/DIMS"
    );
    // What truncation alone costs: exact search at this dimension, scored
    // against the truth at the stored dimension. No approximation of ours can
    // beat this number in a "full" column.
    let exact_vs_full = mean_recall(&exact_ids, gt_full, K);
    println!("\nexact {}-d search: recall@{K} vs stored-dimension truth = {exact_vs_full:.4}", base.dim);
    append_result(&format!(
        r#"{{"index":"exact_same_dim","n":{},"dim":{},"queries":{nq},"k":{K},"recall_at_50_same_dim":1.00000,"recall_at_50_full_dim":{exact_vs_full:.5},"git":"{sha}"}}"#,
        base.len(), base.dim
    ))?;

    // How tight is the race at the cut? Mean score gap between ranks 50 and 51.
    let gap_50_51 = mean(&exact.iter().map(|h| (h[K - 1].score - h[K].score) as f64).collect::<Vec<_>>());
    let spread_1_50 = mean(&exact.iter().map(|h| (h[0].score - h[K - 1].score) as f64).collect::<Vec<_>>());
    println!("\n== 1. tier-2 ceiling test: rerank the exact top-N with tier 2, recall@{K} vs {}-d truth ==", base.dim);
    println!(
        "exact scores: mean gap rank {K} -> {} = {gap_50_51:.5}; mean spread rank 1 -> {K} = {spread_1_50:.4}; target {CEILING_TARGET} at N={CEILING_DEPTH}",
        K + 1
    );
    println!(
        "{:>9} {:>5} {:>6} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>8}",
        "tier2", "bits", "bytes", "N=100", "N=200", "N=500", "N=1000", "score_rmse", "mean_step", "verdict"
    );
    for (name, bits, codes) in &tier2 {
        let depths = [100, 200, CEILING_DEPTH, 1000];
        let mut recall = [0f64; 4];
        let mut err_sq = 0f64;
        for qi in 0..nq {
            let q = queries.row(qi);
            for (r, &depth) in recall.iter_mut().zip(&depths) {
                let hits = codes.rerank(&ivf, q, &exact[qi][..depth], K, &Rerank::Tier2, &mut st);
                *r += metrics::recall_at_k(&ids_of(&hits), &gt_same[qi], K) / nq as f64;
            }
            // Tier-2 score error over the top-500 (rerank everything, keep all).
            let all = codes.rerank(&ivf, q, &exact[qi][..CEILING_DEPTH], CEILING_DEPTH, &Rerank::Tier2, &mut st);
            let truth: HashMap<u32, f32> = exact[qi].iter().map(|h| (h.id, h.score)).collect();
            err_sq += all.iter().map(|h| ((h.score - truth[&h.id]) as f64).powi(2)).sum::<f64>();
        }
        let rmse = (err_sq / (nq * CEILING_DEPTH) as f64).sqrt();
        let step = mean(&(0..base.len() as u32)
            .map(|id| quant::tier2_range(codes.tier2_record(id), *bits).1 as f64)
            .collect::<Vec<_>>());
        let pass = recall[2] >= CEILING_TARGET;
        println!(
            "{name:>9} {bits:>5} {:>6} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {rmse:>10.5} {step:>10.5} {:>8}",
            codes.tier2_bytes, recall[0], recall[1], recall[2], recall[3],
            if pass { "PASS" } else { "FAIL" }
        );
        append_result(&format!(
            concat!(
                r#"{{"index":"tier2_ceiling","tier2":"{}","bits":{},"record_bytes":{},"n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"#,
                r#""recall_at_50_top100":{:.5},"recall_at_50_top200":{:.5},"recall_at_50_top500":{:.5},"recall_at_50_top1000":{:.5},"#,
                r#""score_rmse":{:.6},"mean_step":{:.6},"gap_50_51":{:.6},"target":{},"pass":{},"git":"{}"}}"#
            ),
            name, bits, codes.tier2_bytes, base.len(), base.dim, nq, K, nlist, slack_json,
            recall[0], recall[1], recall[2], recall[3], rmse, step, gap_50_51, CEILING_TARGET, pass, sha
        ))?;
    }

    // ---- 2. Exact-rows reference (B1 path) ----------------------------------
    println!("\n== 2. exact rows inside the probed lists (B1 path): the routing ceiling ==");
    println!("{:>6} {:>8} {:>8} {:>8} {:>10}", "nprobe", "r50same", "r10same", "r50full", "codes");
    let mut routing_ceiling = [0f64; NPROBES.len()];
    for (slot, &nprobe) in routing_ceiling.iter_mut().zip(&NPROBES) {
        let mut codes_scanned = 0f64;
        let results: Vec<Vec<u32>> = (0..nq)
            .map(|qi| {
                let hits = ivf.search(queries.row(qi), K, nprobe, &mut st);
                codes_scanned += st.codes_scanned as f64 / nq as f64;
                ids_of(&hits)
            })
            .collect();
        *slot = mean_recall(&results, gt_same, K);
        println!(
            "{nprobe:>6} {:>8.4} {:>8.4} {:>8.4} {codes_scanned:>10.1}",
            *slot,
            mean_recall(&results, gt_same, 10),
            mean_recall(&results, gt_full, K)
        );
    }

    // ---- 3. Encoder ablation -------------------------------------------------
    println!(
        "\n== 3. tier-1 encoders: recall@{K} vs {}-d truth (\"full\" = vs stored-dimension truth); tier 2 here is 4-bit ==",
        base.dim
    );
    // One summary row per encoder at ABLATION_NPROBE, printed at the end.
    let mut summary: Vec<String> = Vec::new();
    for &(name, label, encoder) in encoders {
        // Tier-1 only: the rerank tiers come from `tier2` above.
        let mut codes = Codes::encode(&ivf, base, &CodeParams { encoder, tier2: None, ..CodeParams::default() });
        codes.tier1_scan = Tier1Scan::Estimator;
        // The default encoder gets the nprobe sweep, the others one point.
        let nprobes: &[usize] = if encoder == Encoder::DEFAULT { &NPROBES } else { &[ABLATION_NPROBE] };

        for &nprobe in nprobes {
            // Per k′: recall@K after each kind of rerank.
            let mut after_direct = [0f64; KPRIMES.len()];
            let mut after_residual = [0f64; KPRIMES.len()];
            let mut after_exact = [0f64; KPRIMES.len()];
            let mut direct_full = [0f64; KPRIMES.len()];
            let (mut tier1_only, mut tier1_only_10) = (0f64, 0f64);
            let (mut scan_ns, mut rerank_ns) = (0f64, 0f64);
            let mut fit = EstimatorFit::default();

            for qi in 0..nq {
                let (q, truth) = (queries.row(qi), &gt_same[qi]);
                // One scan at the largest k′; smaller budgets are prefixes.
                let candidates = codes.scan(&ivf, q, nprobe, max_kprime, &mut st);
                scan_ns += st.scan_ns as f64 / nq as f64;
                let tier1_ids = ids_of(&candidates[..K.min(candidates.len())]);
                tier1_only += metrics::recall_at_k(&tier1_ids, truth, K) / nq as f64;
                tier1_only_10 += metrics::recall_at_k(&tier1_ids, truth, 10) / nq as f64;

                for (i, &kprime) in KPRIMES.iter().enumerate() {
                    let prefix = &candidates[..kprime.min(candidates.len())];
                    let hits = direct4.rerank(&ivf, q, prefix, K, &Rerank::Tier2, &mut st);
                    if kprime == CEILING_DEPTH {
                        rerank_ns += st.rerank_ns as f64 / nq as f64;
                    }
                    let ids = ids_of(&hits);
                    after_direct[i] += metrics::recall_at_k(&ids, truth, K) / nq as f64;
                    direct_full[i] += metrics::recall_at_k(&ids, &gt_full[qi], K) / nq as f64;
                    let hits = residual4.rerank(&ivf, q, prefix, K, &Rerank::Tier2, &mut st);
                    after_residual[i] += metrics::recall_at_k(&ids_of(&hits), truth, K) / nq as f64;
                    let hits = codes.rerank(&ivf, q, prefix, K, &Rerank::Exact(base), &mut st);
                    after_exact[i] += metrics::recall_at_k(&ids_of(&hits), truth, K) / nq as f64;
                }

                // Estimator diagnostics: every scanned code of the first few
                // queries, estimate against the true inner product.
                if nprobe == ABLATION_NPROBE && qi < DIAG_QUERIES {
                    for hit in codes.scan(&ivf, q, nprobe, base.len(), &mut st) {
                        fit.add(hit.score, flat::dot(base.row(hit.id as usize), q));
                    }
                }
            }

            println!("\n{label}  [{name}]  nprobe={nprobe}");
            println!(
                "  tier-1 only (no rerank): recall@{K}={tier1_only:.4} recall@10={tier1_only_10:.4}   \
                 mean scan {:.0} us, tier-2 rerank of {CEILING_DEPTH} {:.0} us (scalar, provisional)",
                scan_ns / 1e3,
                rerank_ns / 1e3
            );
            let row = |title: &str, v: &[f64]| {
                let cells: Vec<String> = v.iter().map(|x| format!("{x:>7.4}")).collect();
                println!("  {title:<28} {}", cells.join(" "));
            };
            let header: Vec<String> = KPRIMES.iter().map(|k| format!("{k:>7}")).collect();
            println!("  {:<28} {}", "k'", header.join(" "));
            row("after tier-2 (direct)", &after_direct);
            row("after tier-2 (residual)", &after_residual);
            row("after exact rerank", &after_exact);
            row("after tier-2 (direct), full", &direct_full);

            let fit_json = if nprobe == ABLATION_NPROBE {
                let (corr, slope, rmse) = fit.summary();
                println!("  estimate vs true score over scanned codes: corr={corr:.4} slope={slope:.3} rmse={rmse:.4}");
                let at = |k: usize| KPRIMES.iter().position(|&x| x == k).expect("k' in sweep");
                summary.push(format!(
                    "{label:<38} {tier1_only:>7.4} {:>7.4} {:>7.4} {:>8.4} {:>8.4} {:>7.4} {:>7.4} {corr:>6.3} {slope:>6.3} {rmse:>7.4}",
                    after_direct[at(200)], after_direct[at(500)],
                    after_residual[at(200)], after_residual[at(500)],
                    after_exact[at(200)], after_exact[at(500)],
                ));
                format!(r#""est_corr":{corr:.5},"est_slope":{slope:.5},"est_rmse":{rmse:.6},"#)
            } else {
                String::new()
            };
            for (i, &kprime) in KPRIMES.iter().enumerate() {
                append_result(&format!(
                    concat!(
                        r#"{{"index":"ivfq","encoder":"{}","n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"nprobe":{},"kprime":{},"#,
                        r#""recall_at_50_tier1_only":{:.5},"recall_at_50_tier2_direct":{:.5},"#,
                        r#""recall_at_50_tier2_residual":{:.5},"recall_at_50_exact_rerank":{:.5},"recall_at_50_tier2_direct_full_dim":{:.5},"#,
                        r#"{}"scan_ns_mean":{:.0},"git":"{}"}}"#
                    ),
                    name, base.len(), base.dim, nq, K, nlist, slack_json, nprobe, kprime,
                    tier1_only, after_direct[i], after_residual[i], after_exact[i], direct_full[i],
                    fit_json, scan_ns, sha
                ))?;
            }
        }
    }

    let at = NPROBES.iter().position(|&p| p == ABLATION_NPROBE).expect("ablation nprobe in sweep");
    println!(
        "\n== ablation summary at nprobe={ABLATION_NPROBE}, recall@{K} vs {}-d truth (exact rows in lists: {:.4}) ==",
        base.dim, routing_ceiling[at]
    );
    println!(
        "{:<38} {:>7} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>6} {:>6} {:>7}",
        "encoder", "t1only", "t2@200", "t2@500", "t2r@200", "t2r@500", "ex@200", "ex@500", "corr", "slope", "rmse"
    );
    for line in &summary {
        println!("{line}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// B3: the u8 kernel against the f32 estimator, end to end
// ---------------------------------------------------------------------------

/// Probe counts and candidate budgets of the `ivfk` comparison.
const EQ_NPROBES: [usize; 3] = [16, 32, 64];
const EQ_KPRIMES: [usize; 2] = [200, 500];
/// Largest recall difference (in points, i.e. hundredths) the kernel may
/// cause (PLAN §5 row B3).
const EQ_TOLERANCE_PT: f64 = 0.5;

/// B3 exit check (PLAN §5 row B3): does scanning with the u8 lookup-table
/// kernel change the answers?
///
/// One partition, the default encoder. For each nprobe the tier-1 scan runs
/// twice per query, once with the f32 estimator and once with the kernel,
/// and both candidate lists go through the same tier-2 rerank (4-bit and
/// 6-bit residual). Reported: recall@50 against the same-dimension truth for
/// both, their difference in points, and the mean scan time of both (one
/// thread, closed loop; the estimator path un-transposes every code, so its
/// time is an upper bound on what a row-major scalar scan would take).
///
/// Also checked on every query: the detected SIMD kernel returns exactly the
/// candidates (ids and score bits) of the scalar u8 kernel.
fn bench_ivfk(base: &Matrix, queries: &Matrix, gt_same: &[Vec<u32>], nlist: usize, slack: f64) -> std::io::Result<()> {
    let ivf = match Ivf::build(base, &IvfParams::new(nlist, slack)) {
        Ok(ivf) => ivf,
        Err(e) => {
            eprintln!("ivf build failed: {e}");
            std::process::exit(2);
        }
    };
    println!("{}", ivf.stats);
    let sha = git_sha();
    let nq = queries.len();
    let slack_json = if slack.is_finite() { format!("{slack}") } else { "null".to_string() };

    // Same tier 1 in both; they differ in the tier-2 bit width only.
    let encode = |bits: u8| Codes::encode(&ivf, base, &CodeParams { tier2_bits: bits, ..CodeParams::default() });
    let mut tiers = [(4u8, encode(4)), (6u8, encode(6))];
    let detected = Kernel::detect();
    assert_eq!(tiers[0].1.tier1_scan, Tier1Scan::Kernel(detected), "the kernel should be the default scan here");
    println!("default encoder, tier-2 residual; default tier-1 scan = the {} kernel", detected.name());

    // How large is the table rounding on this data? Mean step Δ over the
    // queries and mean scale α′ over the vectors, then the two error figures
    // of PLAN §2.4 in final-score units.
    let positions = (base.dim / 4) as f64;
    let deltas: Vec<f64> = (0..nq).map(|qi| LutU8::new(queries.row(qi)).delta() as f64).collect();
    let alphas: Vec<f64> = tiers[0].1.scale.iter().map(|a| a.to_f32() as f64).collect();
    let (delta, alpha) = (mean(&deltas), mean(&alphas));
    let (max_delta, max_alpha) = (deltas.iter().copied().fold(0.0, f64::max), alphas.iter().copied().fold(0.0, f64::max));
    println!(
        "table step Δ: mean {delta:.5}, max {max_delta:.5}; scale α′: mean {alpha:.4}, max {max_alpha:.4}\n\
         u8 score error: ≈ {:.5} RMS (mean α′ · mean Δ · {:.2}); hard bound at the means {:.5}; \
         hard bound for any code and query here {:.5} (max α′ · max Δ · {:.0})",
        alpha * delta * (positions / 12.0).sqrt(),
        (positions / 12.0).sqrt(),
        alpha * delta * positions / 2.0,
        max_alpha * max_delta * positions / 2.0,
        positions / 2.0
    );

    let max_kprime = *EQ_KPRIMES.last().unwrap();
    let mut st = QueryStats::default();
    let mut worst_pt = 0f64;
    let mut simd_identical = true;
    println!(
        "\n{:>6} {:>4} {:>6} | {:>9} {:>9} {:>8} | {:>10} {:>10} {:>8} {:>7}",
        "nprobe", "k'", "tier2", "r50 f32", "r50 u8", "diff pt", "f32 scan", "u8 scan", "u8 LUT", "speedup"
    );
    for nprobe in EQ_NPROBES {
        // recall[scan][tier][k′], scan 0 = estimator, 1 = kernel.
        let mut recall = [[[0f64; EQ_KPRIMES.len()]; 2]; 2];
        let mut tier1_only = [0f64; 2];
        let (mut scan_ns, mut lut_ns) = ([0f64; 2], 0f64);
        for qi in 0..nq {
            let (q, truth) = (queries.row(qi), &gt_same[qi]);
            for (s, scan) in [Tier1Scan::Estimator, Tier1Scan::Kernel(detected)].into_iter().enumerate() {
                // Tier 1 is the same in both `Codes`; scan with the first.
                tiers[0].1.tier1_scan = scan;
                let candidates = tiers[0].1.scan(&ivf, q, nprobe, max_kprime, &mut st);
                scan_ns[s] += st.scan_ns as f64 / nq as f64;
                if s == 1 {
                    lut_ns += st.lut_ns as f64 / nq as f64;
                    tiers[0].1.tier1_scan = Tier1Scan::Kernel(Kernel::SCALAR);
                    let scalar = tiers[0].1.scan(&ivf, q, nprobe, max_kprime, &mut st);
                    let bits = |h: &[Hit]| h.iter().map(|h| (h.id, h.score.to_bits())).collect::<Vec<_>>();
                    simd_identical &= bits(&scalar) == bits(&candidates);
                }
                tier1_only[s] += metrics::recall_at_k(&ids_of(&candidates[..K.min(candidates.len())]), truth, K) / nq as f64;
                for (t, (_, codes)) in tiers.iter().enumerate() {
                    for (i, &kprime) in EQ_KPRIMES.iter().enumerate() {
                        let prefix = &candidates[..kprime.min(candidates.len())];
                        let hits = codes.rerank(&ivf, q, prefix, K, &Rerank::Tier2, &mut st);
                        recall[s][t][i] += metrics::recall_at_k(&ids_of(&hits), truth, K) / nq as f64;
                    }
                }
            }
        }
        for (i, &kprime) in EQ_KPRIMES.iter().enumerate() {
            for (t, (bits, _)) in tiers.iter().enumerate() {
                let (f32_recall, u8_recall) = (recall[0][t][i], recall[1][t][i]);
                let diff_pt = 100.0 * (u8_recall - f32_recall);
                worst_pt = worst_pt.max(diff_pt.abs());
                println!(
                    "{nprobe:>6} {kprime:>4} {:>6} | {f32_recall:>9.4} {u8_recall:>9.4} {diff_pt:>+8.2} | {:>7.0} us {:>7.0} us {:>5.1} us {:>6.1}x",
                    format!("{bits}-bit"),
                    scan_ns[0] / 1e3,
                    scan_ns[1] / 1e3,
                    lut_ns / 1e3,
                    scan_ns[0] / (scan_ns[1] + lut_ns)
                );
                append_result(&format!(
                    concat!(
                        r#"{{"index":"ivfk","encoder":"residual","kernel":"{}","n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"nprobe":{},"kprime":{},"tier2_bits":{},"#,
                        r#""recall_at_50_f32":{:.5},"recall_at_50_u8":{:.5},"diff_pt":{:.3},"recall_at_50_tier1_only_f32":{:.5},"recall_at_50_tier1_only_u8":{:.5},"#,
                        r#""scan_ns_mean_f32":{:.0},"scan_ns_mean_u8":{:.0},"lut_ns_mean":{:.0},"git":"{}"}}"#
                    ),
                    detected.name(), base.len(), base.dim, nq, K, nlist, slack_json, nprobe, kprime, bits,
                    f32_recall, u8_recall, diff_pt, tier1_only[0], tier1_only[1],
                    scan_ns[0], scan_ns[1], lut_ns, sha
                ))?;
            }
        }
        let diff_pt = 100.0 * (tier1_only[1] - tier1_only[0]);
        worst_pt = worst_pt.max(diff_pt.abs());
        println!(
            "{nprobe:>6} {:>4} {:>6} | {:>9.4} {:>9.4} {diff_pt:>+8.2} |   (tier 1 alone, top {K} by estimate)",
            "-", "none", tier1_only[0], tier1_only[1]
        );
    }
    println!(
        "\nlargest |recall difference| = {worst_pt:.2} pt (limit {EQ_TOLERANCE_PT}): {}",
        if worst_pt <= EQ_TOLERANCE_PT { "PASS" } else { "FAIL" }
    );
    println!(
        "{} candidates == scalar-u8 candidates (ids and score bits) on every query and nprobe: {}",
        detected.name(),
        if simd_identical { "yes" } else { "NO" }
    );
    if worst_pt > EQ_TOLERANCE_PT || !simd_identical {
        std::process::exit(1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// B4: the full pipeline
// ---------------------------------------------------------------------------

/// Grid of the `ivfs` sweep (nprobe values at or above nlist collapse to
/// nlist).
const S_NPROBES: [usize; 7] = [8, 16, 24, 32, 48, 64, 100];
const S_KPRIMES: [usize; 7] = [200, 300, 500, 750, 1000, 1500, 2000];
/// Tier-2 widths compared (all residual). 8 was added in B4b.
const S_BITS: [u8; 3] = [4, 6, 8];
/// The width the budget and prefetch sweeps run at (as in B4).
const S_MATCH_BITS: u8 = 6;
/// B4's exit line: recall@50 against the same-dimension truth.
const S_TARGET: f64 = 0.95;
/// "Robustness-0.9@50": the share of queries whose own recall@50 is at
/// least this.
const S_ROBUST: f64 = 0.9;
/// Fixed probe counts the ε-rule is matched against, and the k′ used there.
const S_MATCH_NPROBES: [usize; 5] = [8, 16, 32, 48, 64];
const S_MATCH_KPRIME: usize = 500;
/// Alternating passes per setting in the prefetch comparison.
const S_PREFETCH_PASSES: usize = 7;

/// Everything measured in one pass over the query set with one parameter
/// set. All buffers are allocated before the pass: the timed region holds
/// the search call and nothing else.
struct PipelineRun {
    /// Recall@10 and recall@50 of every query (warm-up included).
    r10: Vec<f64>,
    r50: Vec<f64>,
    /// The record of every query.
    stats: Vec<QueryStats>,
    /// Latency of the timed queries (`warmup..`).
    lat: Vec<Duration>,
    warmup: usize,
}

impl PipelineRun {
    fn mean_r10(&self) -> f64 {
        mean(&self.r10)
    }

    fn mean_r50(&self) -> f64 {
        mean(&self.r50)
    }

    /// Share of queries with recall@50 ≥ `S_ROBUST`.
    fn robustness(&self) -> f64 {
        self.r50.iter().filter(|&&r| r >= S_ROBUST).count() as f64 / self.r50.len() as f64
    }

    /// Mean recall@50 of the worst 1% of queries (at least one query).
    fn worst_1pct(&self) -> f64 {
        let mut r = self.r50.clone();
        r.sort_by(f64::total_cmp);
        let n = r.len().div_ceil(100);
        mean(&r[..n])
    }

    /// (mean, p50, p99) of codes scanned, nearest-rank percentiles.
    fn codes(&self) -> (f64, u32, u32) {
        let mut c: Vec<u32> = self.stats.iter().map(|s| s.codes_scanned).collect();
        c.sort_unstable();
        let rank = |p: f64| c[((p * c.len() as f64).ceil() as usize).clamp(1, c.len()) - 1];
        (c.iter().map(|&x| x as f64).sum::<f64>() / c.len() as f64, rank(0.50), rank(0.99))
    }

    fn mean_lists(&self) -> f64 {
        self.stats.iter().map(|s| s.lists_probed as f64).sum::<f64>() / self.stats.len() as f64
    }

    /// Mean stage times over the timed queries, in µs:
    /// (centroids, lookup table, scan, rerank).
    fn stages_us(&self) -> [f64; 4] {
        let timed = &self.stats[self.warmup..];
        let avg = |f: fn(&QueryStats) -> u64| timed.iter().map(|s| f(s) as f64).sum::<f64>() / timed.len() as f64 / 1e3;
        [avg(|s| s.centroid_ns), avg(|s| s.lut_ns), avg(|s| s.scan_ns), avg(|s| s.rerank_ns)]
    }

    /// (QPS, mean ms, p50 ms, p99 ms) over the timed queries.
    fn latency(&self) -> (f64, f64, f64, f64) {
        let total: Duration = self.lat.iter().sum();
        let s = metrics::summarize(self.lat.clone());
        (self.lat.len() as f64 / total.as_secs_f64(), ms(s.mean), ms(s.p50), ms(s.p99))
    }
}

/// One pass over all queries through `Searcher::search`. The first `WARMUP`
/// queries are run but not timed.
fn run_pipeline(
    searcher: &Searcher,
    queries: &Matrix,
    gt: &[Vec<u32>],
    params: &SearchParams,
    scratch: &mut Scratch,
) -> PipelineRun {
    let nq = queries.len();
    let warmup = WARMUP.min(nq / 2);
    let mut run = PipelineRun {
        r10: Vec::with_capacity(nq),
        r50: Vec::with_capacity(nq),
        stats: Vec::with_capacity(nq),
        lat: Vec::with_capacity(nq - warmup),
        warmup,
    };
    let mut ids = [0u32; K];
    for qi in 0..nq {
        let q = queries.row(qi);
        let t = Instant::now();
        let hits = std::hint::black_box(searcher.search(q, params, scratch));
        let elapsed = t.elapsed();
        // Everything below is bookkeeping, outside the timed region.
        let n = hits.len();
        for (slot, h) in ids.iter_mut().zip(hits) {
            *slot = h.id;
        }
        if qi >= warmup {
            run.lat.push(elapsed);
        }
        run.stats.push(scratch.stats);
        run.r10.push(metrics::recall_at_k(&ids[..n], &gt[qi], 10));
        run.r50.push(metrics::recall_at_k(&ids[..n], &gt[qi], K));
    }
    run
}

/// Mean codes scanned over the query set under `budget`, from routing alone
/// (no scan): `routed[q]` is every list of query `q` as (centroid score,
/// list length), best first.
fn mean_codes(routed: &[Vec<(f32, usize)>], scores: &[Vec<f32>], budget: Budget) -> f64 {
    let nlist = routed[0].len();
    let cap = budget.cap(nlist);
    let total: usize = routed
        .iter()
        .zip(scores)
        .map(|(lists, s)| lists[..budget.probes(&s[..cap])].iter().map(|&(_, len)| len).sum::<usize>())
        .sum();
    total as f64 / routed.len() as f64
}

/// The smallest ε (to bisection accuracy) for which the ε-rule with these
/// clamps scans at least `target` codes per query on average, or `None` if
/// even ε = 4 (every list within the cap) scans fewer. Mean codes is a
/// non-decreasing step function of ε, so bisection applies.
fn match_epsilon(routed: &[Vec<(f32, usize)>], scores: &[Vec<f32>], p_min: usize, p_cap: usize, target: f64) -> Option<f32> {
    let at = |eps: f32| mean_codes(routed, scores, Budget::Epsilon { eps, p_min, p_cap });
    // Centroids and queries are unit vectors: no two scores differ by more than 2.
    let (mut lo, mut hi) = (0f32, 4f32);
    if at(hi) < target {
        return None;
    }
    if at(lo) >= target {
        return Some(lo);
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if at(mid) >= target { hi = mid } else { lo = mid }
    }
    Some(hi)
}

/// B4 (PLAN §5 row B4): the allocation-free pipeline end to end, on one
/// partition, the default tier-1 encoder and residual tier 2.
///
/// 0. **Free check.** `nprobe = nlist`, `k′ = N`, exact rerank is exact
///    search, so its recall@50 against the truth must be exactly 1. That
///    exercises the collector at its largest and ties the truth file to the
///    data.
/// 1. **Grid.** nprobe × k′ for 4-, 6- and 8-bit tier 2: recall@10 and @50,
///    Robustness-0.9@50, worst-1% recall, codes scanned, QPS, p50, p99 and
///    the mean stage split. Then, per width, the cheapest configuration
///    that reaches recall@50 ≥ 0.95 (or the statement that none does).
/// 2. **Fixed vs ε-rule** at matched mean codes scanned. ε is *fitted* on
///    the even-numbered queries (bisection on their routing alone) and every
///    rule is then *evaluated* on the odd-numbered queries, so the reported
///    numbers are out of sample and the mean codes match only approximately.
/// 3. **Prefetch** on and off, alternating passes, at one configuration.
///
/// Recall and work are deterministic. Times are one thread, closed loop,
/// and only as quiet as the machine was.
fn bench_ivfs(base: &Matrix, queries: &Matrix, gt: &[Vec<u32>], nlist: usize, slack: f64) -> std::io::Result<()> {
    let ivf = match Ivf::build(base, &IvfParams { store_rows: false, ..IvfParams::new(nlist, slack) }) {
        Ok(ivf) => ivf,
        Err(e) => {
            eprintln!("ivf build failed: {e}");
            std::process::exit(2);
        }
    };
    println!("{}", ivf.stats);
    let sha = git_sha();
    let nq = queries.len();
    let slack_json = if slack.is_finite() { format!("{slack}") } else { "null".to_string() };
    let tiers: Vec<(u8, Codes)> = S_BITS
        .iter()
        .map(|&bits| (bits, Codes::encode(&ivf, base, &CodeParams { tier2_bits: bits, ..CodeParams::default() })))
        .collect();
    let scan_name = match tiers[0].1.tier1_scan {
        Tier1Scan::Kernel(k) => k.name(),
        Tier1Scan::Estimator => "f32 estimator",
    };
    println!(
        "default encoder, residual tier 2 ({} B per record, {} scorer), tier-1 scan: {scan_name}; hot {} B/vector",
        tiers.iter().map(|(_, c)| c.tier2_bytes.to_string()).collect::<Vec<_>>().join(" / "),
        tiers[0].1.tier2_scorer.name(),
        tiers[0].1.hot_bytes_per_vector()
    );

    // ---- 0. Free check ------------------------------------------------------
    {
        let searcher = Searcher::new(&ivf, &tiers[0].1);
        let mut scratch = Scratch::new(&searcher);
        let params = SearchParams { rerank: Rerank::Exact(base), ..SearchParams::new(Budget::Fixed(nlist), base.len(), K) };
        let run = run_pipeline(&searcher, queries, gt, &params, &mut scratch);
        assert!(
            run.mean_r50() == 1.0,
            "nprobe = nlist, k' = N, exact rerank gave recall@{K} = {}, expected exactly 1: \
             wrong truth file, or the pipeline lost a candidate",
            run.mean_r50()
        );
        println!("check: nprobe = nlist, k' = N, exact rerank reproduces the {}-d truth exactly (recall@{K} = 1)", base.dim);
    }

    // ---- 1. Grid --------------------------------------------------------------
    let mut nprobes: Vec<usize> = S_NPROBES.iter().map(|&p| p.min(nlist)).collect();
    nprobes.dedup();
    println!("\n== 1. fixed nprobe x k': recall vs {}-d truth, {nq} queries, k = {K} ==", base.dim);
    println!(
        "{:>5} {:>6} {:>5} | {:>6} {:>6} {:>6} {:>7} | {:>7} | {:>8} {:>7} {:>7} | {:>5} {:>4} {:>6} {:>6}",
        "tier2", "nprobe", "k'", "r@10", "r@50", "rob.9", "worst1%", "codes", "QPS/core", "p50 ms", "p99 ms", "cent", "lut", "scan", "rerank"
    );
    // Per width: every grid point as (nprobe, k′, recall@50, mean codes, mean ms).
    let mut grid: Vec<Vec<(usize, usize, f64, f64, f64)>> = vec![Vec::new(); tiers.len()];
    for (t, (bits, codes)) in tiers.iter().enumerate() {
        let searcher = Searcher::new(&ivf, codes);
        let mut scratch = Scratch::with_capacity(&searcher, *S_KPRIMES.last().unwrap(), K);
        for &nprobe in &nprobes {
            for kprime in S_KPRIMES {
                let params = SearchParams::new(Budget::Fixed(nprobe), kprime, K);
                let run = run_pipeline(&searcher, queries, gt, &params, &mut scratch);
                let (r10, r50, rob, worst) = (run.mean_r10(), run.mean_r50(), run.robustness(), run.worst_1pct());
                let (codes_mean, codes_p50, codes_p99) = run.codes();
                let (qps, mean_ms, p50, p99) = run.latency();
                let [cent, lut, scan, rerank] = run.stages_us();
                println!(
                    "{:>5} {nprobe:>6} {kprime:>5} | {r10:>6.4} {r50:>6.4} {rob:>6.3} {worst:>7.3} | {codes_mean:>7.0} | {qps:>8.0} {p50:>7.3} {p99:>7.3} | {cent:>5.1} {lut:>4.1} {scan:>6.1} {rerank:>6.1}",
                    format!("{bits}-bit")
                );
                append_result(&format!(
                    concat!(
                        r#"{{"index":"ivfs","sweep":"grid","encoder":"residual","scan":"{}","tier2":"residual","tier2_bits":{},"n":{},"dim":{},"queries":{},"queries_timed":{},"k":{},"nlist":{},"slack":{},"#,
                        r#""budget":"fixed","nprobe":{},"kprime":{},"recall_at_10":{:.5},"recall_at_50":{:.5},"robustness_0.9_at_50":{:.4},"worst_1pct_recall_at_50":{:.4},"#,
                        r#""codes_scanned_mean":{:.1},"codes_scanned_p50":{},"codes_scanned_p99":{},"qps_per_core":{:.1},"mean_ms":{:.4},"p50_ms":{:.4},"p99_ms":{:.4},"#,
                        r#""centroid_us_mean":{:.2},"lut_us_mean":{:.2},"scan_us_mean":{:.2},"rerank_us_mean":{:.2},"git":"{}"}}"#
                    ),
                    scan_name, bits, base.len(), base.dim, nq, run.lat.len(), K, nlist, slack_json,
                    nprobe, kprime, r10, r50, rob, worst,
                    codes_mean, codes_p50, codes_p99, qps, mean_ms, p50, p99,
                    cent, lut, scan, rerank, sha
                ))?;
                grid[t].push((nprobe, kprime, r50, codes_mean, mean_ms));
            }
        }
    }

    println!("\n== B4 exit: recall@{K} >= {S_TARGET} vs {}-d truth ==", base.dim);
    for (t, (bits, _)) in tiers.iter().enumerate() {
        let passing: Vec<_> = grid[t].iter().filter(|g| g.2 >= S_TARGET).collect();
        let best = grid[t].iter().max_by(|a, b| a.2.total_cmp(&b.2)).expect("grid is not empty");
        if passing.is_empty() {
            println!(
                "{bits}-bit: NO configuration of the grid passes. Best: recall@{K} = {:.4} at nprobe {}, k' {}",
                best.2, best.0, best.1
            );
            continue;
        }
        // Deterministic: fewest codes scanned, then fewest tier-2 reads.
        let least_work =
            passing.iter().min_by(|a, b| a.3.total_cmp(&b.3).then_with(|| a.1.cmp(&b.1))).expect("non-empty");
        // Measured: lowest mean service time in this run (provisional).
        let fastest = passing.iter().min_by(|a, b| a.4.total_cmp(&b.4)).expect("non-empty");
        println!(
            "{bits}-bit: PASS in {} of {} grid points. Least work: nprobe {}, k' {} (recall {:.4}, {:.0} codes, {:.3} ms mean). \
             Fastest measured: nprobe {}, k' {} (recall {:.4}, {:.0} codes, {:.3} ms mean). Best recall {:.4} at nprobe {}, k' {}",
            passing.len(), grid[t].len(),
            least_work.0, least_work.1, least_work.2, least_work.3, least_work.4,
            fastest.0, fastest.1, fastest.2, fastest.3, fastest.4,
            best.2, best.0, best.1
        );
    }

    // ---- 2. Fixed vs ε-rule at matched mean codes ---------------------------------
    let (match_bits, match_codes) = tiers.iter().find(|(bits, _)| *bits == S_MATCH_BITS).expect("S_MATCH_BITS is one of S_BITS");
    let searcher = Searcher::new(&ivf, match_codes);
    let mut scratch = Scratch::with_capacity(&searcher, S_MATCH_KPRIME, K);
    // Fit on the even-numbered queries, evaluate on the odd-numbered ones:
    // an ε tuned on the queries it is scored on would flatter the rule.
    // Routing of every fit query: all lists, best first, with their lengths.
    let routed: Vec<Vec<(f32, usize)>> = (0..nq)
        .step_by(2)
        .map(|qi| ivf.route(queries.row(qi), nlist).into_iter().map(|(s, l)| (s, ivf.list_len(l as usize))).collect())
        .collect();
    let scores: Vec<Vec<f32>> = routed.iter().map(|r| r.iter().map(|&(s, _)| s).collect()).collect();
    let held_out: Vec<usize> = (1..nq).step_by(2).collect();
    let eval_queries =
        Matrix::new(queries.dim, held_out.iter().flat_map(|&qi| queries.row(qi).iter().copied()).collect());
    let eval_gt: Vec<Vec<u32>> = held_out.iter().map(|&qi| gt[qi].clone()).collect();
    println!(
        "\n== 2. fixed vs epsilon-rule at matched mean codes scanned ({match_bits}-bit tier 2, k' = {S_MATCH_KPRIME}) ==\n\
         eps is fitted on the {} even-numbered queries: the smallest value whose mean codes reach the fixed\n\
         budget's there (bisection on routing only). Every row is measured on the {} odd-numbered queries.\n\
         'capped' = p_min nprobe/2, p_cap 2*nprobe; 'free' = p_min 1, p_cap nlist.",
        routed.len(),
        held_out.len()
    );
    println!(
        "{:<26} {:>8} | {:>6} {:>8} {:>7} {:>7} {:>8} | {:>6} {:>6} {:>7} | {:>7}",
        "budget", "eps", "lists", "codes", "p50", "p99", "p99/p50", "r@50", "rob.9", "worst1%", "mean ms"
    );
    for nprobe in S_MATCH_NPROBES.into_iter().filter(|&p| p < nlist) {
        let fixed = Budget::Fixed(nprobe);
        let target = mean_codes(&routed, &scores, fixed);
        let mut rules: Vec<(String, Budget)> = vec![(format!("fixed nprobe {nprobe}"), fixed)];
        for (label, p_min, p_cap) in [("capped", (nprobe / 2).max(1), (2 * nprobe).min(nlist)), ("free", 1, nlist)] {
            match match_epsilon(&routed, &scores, p_min, p_cap, target) {
                Some(eps) => rules.push((format!("eps {label} [{p_min},{p_cap}]"), Budget::Epsilon { eps, p_min, p_cap })),
                None => println!("eps {label} [{p_min},{p_cap}]: cannot reach {target:.0} mean codes"),
            }
        }
        for (label, budget) in rules {
            let params = SearchParams::new(budget, S_MATCH_KPRIME, K);
            let run = run_pipeline(&searcher, &eval_queries, &eval_gt, &params, &mut scratch);
            let (codes_mean, codes_p50, codes_p99) = run.codes();
            let (r50, rob, worst) = (run.mean_r50(), run.robustness(), run.worst_1pct());
            let (_, mean_ms, _, _) = run.latency();
            let eps = match budget {
                Budget::Epsilon { eps, .. } => format!("{eps:.5}"),
                Budget::Fixed(_) => "-".to_string(),
            };
            let ratio = codes_p99 as f64 / codes_p50 as f64;
            println!(
                "{label:<26} {eps:>8} | {:>6.2} {codes_mean:>8.0} {codes_p50:>7} {codes_p99:>7} {ratio:>8.2} | {r50:>6.4} {rob:>6.3} {worst:>7.3} | {mean_ms:>7.3}",
                run.mean_lists()
            );
            let (kind, eps_json, p_min, p_cap) = match budget {
                Budget::Fixed(p) => ("fixed", "null".to_string(), p, p),
                Budget::Epsilon { eps, p_min, p_cap } => ("epsilon", format!("{eps}"), p_min, p_cap),
            };
            append_result(&format!(
                concat!(
                    r#"{{"index":"ivfs","sweep":"budget","eps_fit":"even queries","evaluated_on":"odd queries","tier2_bits":{},"n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"kprime":{},"#,
                    r#""budget":"{}","matched_nprobe":{},"eps":{},"p_min":{},"p_cap":{},"lists_probed_mean":{:.3},"#,
                    r#""codes_scanned_mean":{:.1},"codes_scanned_p50":{},"codes_scanned_p99":{},"codes_p99_over_p50":{:.4},"#,
                    r#""recall_at_50":{:.5},"robustness_0.9_at_50":{:.4},"worst_1pct_recall_at_50":{:.4},"mean_ms":{:.4},"git":"{}"}}"#
                ),
                match_bits, base.len(), base.dim, held_out.len(), K, nlist, slack_json, S_MATCH_KPRIME,
                kind, nprobe, eps_json, p_min, p_cap, run.mean_lists(),
                codes_mean, codes_p50, codes_p99, ratio, r50, rob, worst, mean_ms, sha
            ))?;
        }
    }

    // ---- 3. Prefetch on / off -----------------------------------------------------
    let nprobe = 64.min(nlist);
    println!(
        "\n== 3. tier-2 prefetch ({match_bits}-bit, {} B records, {:.1} MB of tier 2; nprobe {nprobe}, k' = {S_MATCH_KPRIME}) ==",
        match_codes.tier2_bytes,
        match_codes.tier2.len() as f64 / 1e6
    );
    let settings = [0usize, 4, 8, 16];
    let mut rerank_us: Vec<Vec<f64>> = vec![Vec::new(); settings.len()];
    let mut reference: Option<f64> = None;
    for _ in 0..S_PREFETCH_PASSES {
        // Alternating, so a clock step or a noisy neighbour hits all settings alike.
        for (i, &ahead) in settings.iter().enumerate() {
            let params = SearchParams { prefetch: ahead, ..SearchParams::new(Budget::Fixed(nprobe), S_MATCH_KPRIME, K) };
            let run = run_pipeline(&searcher, queries, gt, &params, &mut scratch);
            rerank_us[i].push(run.stages_us()[3]);
            // A hint cannot change an answer.
            assert_eq!(*reference.get_or_insert(run.mean_r50()), run.mean_r50(), "prefetch changed the results");
        }
    }
    println!("{:>6} | {:>22} {:>10}   ({S_PREFETCH_PASSES} alternating passes of {nq} queries)", "ahead", "rerank us, median pass", "best pass");
    for (i, &ahead) in settings.iter().enumerate() {
        rerank_us[i].sort_by(f64::total_cmp);
        let (median, best) = (rerank_us[i][S_PREFETCH_PASSES / 2], rerank_us[i][0]);
        println!("{ahead:>6} | {median:>22.1} {best:>10.1}");
        append_result(&format!(
            r#"{{"index":"ivfs","sweep":"prefetch","tier2_bits":{match_bits},"n":{},"dim":{},"queries":{nq},"nlist":{nlist},"nprobe":{nprobe},"kprime":{S_MATCH_KPRIME},"prefetch_ahead":{ahead},"rerank_us_median_pass":{median:.2},"rerank_us_best_pass":{best:.2},"passes":{S_PREFETCH_PASSES},"git":"{sha}"}}"#,
            base.len(), base.dim
        ))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// B4b: the tier-2 scorer end to end
// ---------------------------------------------------------------------------

/// (nprobe, k′) of the `ivft` check: B4's two passing points for 6-bit
/// tier 2 (least work, and fastest as measured), and two points where the
/// `ivfs` grid shows recall@50 one hit away from B4's record (a tie that
/// the new order of additions breaks the other way; see `bench_ivft`).
const T_POINTS: [(usize, usize); 4] = [(32, 750), (48, 500), (16, 1000), (48, 300)];
/// Timed passes over the query set per row; the rows take turns.
const T_PASSES: usize = 11;
/// Largest difference allowed between a tier-2 score and the same score in
/// B4's order of additions. Both are sums of 256 f32 terms in different
/// orders. The largest difference seen on dbpedia is 3.0e-7 (4-bit) on
/// scores of 0.5 to 0.9, where one unit in the last place is 6e-8; this is
/// about seven times that. Measured, not a proven bound: the worst case of
/// the two orders' rounding errors is far looser (about 1e-5).
const T_SCORE_TOL: f32 = 2e-6;

/// B4b exit check: did vectorising the tier-2 scorer change any answer, and
/// what did it buy end to end?
///
/// One partition, the default encoder, residual tier 2 at every width. Per
/// width and per (nprobe, k′) of `T_POINTS`:
///
/// 1. **Scalar against SIMD.** The pipeline runs with `Tier2Scorer::SCALAR`
///    and with every other scorer the CPU has. The top-50 of every query
///    must be the same ids with the same score bits. Anything else exits
///    with status 1.
/// 2. **Against B4's order of additions.** B4b changed the order in which
///    the reference adds its 256 terms (16 chains and a fused multiply-add,
///    where B2 to B4 had 4 chains and a separate multiply and add), so
///    scores move by float rounding, and two candidates whose scores tie to
///    the last bits can swap. Here the same candidates are re-scored with
///    `quant::tier2_score_b4` and ranked by the same rule. Required, or the
///    run exits with status 1: every score within `T_SCORE_TOL` of its
///    B4-order value, and the new top-50 is a correct top-50 of the B4-order
///    scores up to that tolerance (nothing left out that beats the 50th by
///    more than `2·T_SCORE_TOL`, no two hits out of order by more than
///    that). Reported: how many queries have the same list, the same set and
///    the same recall@10 and @50, and the largest score difference.
/// 3. **Time.** `T_PASSES` passes per (width, point, scorer), all of them
///    taking turns pass by pass: mean rerank time and QPS of the median
///    pass and of the best pass. Provisional, like every time here.
fn bench_ivft(base: &Matrix, queries: &Matrix, gt: &[Vec<u32>], nlist: usize, slack: f64) -> std::io::Result<()> {
    let ivf = match Ivf::build(base, &IvfParams { store_rows: false, ..IvfParams::new(nlist, slack) }) {
        Ok(ivf) => ivf,
        Err(e) => {
            eprintln!("ivf build failed: {e}");
            std::process::exit(2);
        }
    };
    println!("{}", ivf.stats);
    let sha = git_sha();
    let nq = queries.len();
    let slack_json = if slack.is_finite() { format!("{slack}") } else { "null".to_string() };
    let scorers = Tier2Scorer::available();
    let names: Vec<&str> = scorers.iter().map(|s| s.name()).collect();
    println!("default encoder, residual tier 2; tier-2 scorers {names:?}; {nq} queries; {T_PASSES} timed passes per row, in turns");
    println!(
        "\n{:>4} {:>5} {:>6} {:>5} | {:>6} {:>6} {:>6} {:>7} | {:>8} {:>9} {:>9} {:>9} {:>7} | {:<6} {:>15} {:>15} {:>15}",
        "bits", "bytes", "nprobe", "k'", "r@10", "r@50", "rob.9", "worst1%", "r@50 B4", "same list", "same set", "same rec.", "max dS", "scorer", "rerank us (best)", "ns/rec (best)", "QPS/core (best)"
    );
    let key_bits = |hits: &[Hit]| hits.iter().map(|h| (h.id, h.score.to_bits())).collect::<Vec<_>>();
    let mut ok = true;
    let mut tiers: Vec<Codes> = quant::TIER2_BITS
        .iter()
        .map(|&bits| Codes::encode(&ivf, base, &CodeParams { tier2_bits: bits, ..CodeParams::default() }))
        .collect();

    /// What steps 1 and 2 found at one (width, nprobe, k′).
    struct Check {
        tier: usize,
        nprobe: usize,
        kprime: usize,
        identical: bool,
        within_tolerance: bool,
        same_list: usize,
        same_set: usize,
        same_recall: usize,
        max_diff: f32,
        b4_r10: f64,
        b4_r50: f64,
    }
    let mut checks: Vec<Check> = Vec::new();
    for (tier, codes) in tiers.iter_mut().enumerate() {
        let bits = codes.params.tier2_bits;
        for (nprobe, kprime) in T_POINTS {
            let params = SearchParams::new(Budget::Fixed(nprobe), kprime, K);

            // --- 1. Scalar against every other scorer: ids and score bits.
            let mut reference: Vec<Vec<Hit>> = Vec::new();
            let mut identical = true;
            for &scorer in &scorers {
                codes.tier2_scorer = scorer;
                let searcher = Searcher::new(&ivf, codes);
                let mut scratch = Scratch::new(&searcher);
                let hits: Vec<Vec<Hit>> = (0..nq).map(|qi| searcher.search(queries.row(qi), &params, &mut scratch).to_vec()).collect();
                if scorer == Tier2Scorer::SCALAR {
                    reference = hits;
                } else {
                    let differ = (0..nq).filter(|&qi| key_bits(&hits[qi]) != key_bits(&reference[qi])).count();
                    if differ > 0 {
                        println!("FAIL: {bits}-bit, nprobe {nprobe}, k' {kprime}: {} differs from scalar on {differ} of {nq} queries", scorer.name());
                        identical = false;
                    }
                }
            }

            // --- 2. The same candidates in B4's order of additions.
            let (mut same_list, mut same_set, mut max_diff) = (0usize, 0usize, 0f32);
            let mut within_tolerance = true;
            let (mut new_r10, mut new_r50) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
            let (mut b4_r10, mut b4_r50) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
            let mut st = QueryStats::default();
            for qi in 0..nq {
                let q = queries.row(qi);
                let q_sum: f32 = q.iter().sum();
                let mut b4: Vec<Hit> = codes
                    .scan(&ivf, q, nprobe, kprime, &mut st)
                    .iter()
                    .map(|c| {
                        let anchor = flat::dot(ivf.anchors.row(ivf.list_of[c.id as usize] as usize), q);
                        Hit { score: quant::tier2_score_b4(q, q_sum, bits, codes.tier2_record(c.id)) + anchor, id: c.id }
                    })
                    .collect();
                // The pipeline's order: score descending, then id ascending.
                b4.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                let b4_score: HashMap<u32, f32> = b4.iter().map(|h| (h.id, h.score)).collect();
                b4.truncate(K);
                let (new_ids, b4_ids) = (ids_of(&reference[qi]), ids_of(&b4));
                same_list += (new_ids == b4_ids) as usize;
                let (mut a, mut b) = (new_ids.clone(), b4_ids.clone());
                a.sort_unstable();
                b.sort_unstable();
                same_set += (a == b) as usize;
                // The new hits, with their scores in B4's order.
                let in_b4_order: Vec<f32> = reference[qi].iter().map(|h| b4_score[&h.id]).collect();
                for (h, &s) in reference[qi].iter().zip(&in_b4_order) {
                    max_diff = max_diff.max((h.score - s).abs());
                    within_tolerance &= (h.score - s).abs() <= T_SCORE_TOL;
                }
                // A correct top-K of the B4-order scores, up to the tolerance.
                let kth = b4.last().map_or(f32::NEG_INFINITY, |h| h.score);
                within_tolerance &= in_b4_order.iter().all(|&s| s >= kth - 2.0 * T_SCORE_TOL);
                within_tolerance &= in_b4_order.windows(2).all(|w| w[0] >= w[1] - 2.0 * T_SCORE_TOL);
                new_r10.push(metrics::recall_at_k(&new_ids, &gt[qi], 10));
                new_r50.push(metrics::recall_at_k(&new_ids, &gt[qi], K));
                b4_r10.push(metrics::recall_at_k(&b4_ids, &gt[qi], 10));
                b4_r50.push(metrics::recall_at_k(&b4_ids, &gt[qi], K));
            }
            if !within_tolerance {
                println!(
                    "FAIL: {bits}-bit, nprobe {nprobe}, k' {kprime}: the top-{K} is not the B4-order top-{K} up to {T_SCORE_TOL:e} \
                     (largest score difference {max_diff:e}; recall@{K} {:.5}, in B4's order {:.5})",
                    mean(&new_r50),
                    mean(&b4_r50)
                );
            }
            ok &= identical && within_tolerance;
            // Queries whose recall@10 and @50 are both unchanged.
            let same_recall = (0..nq).filter(|&qi| new_r10[qi] == b4_r10[qi] && new_r50[qi] == b4_r50[qi]).count();
            checks.push(Check {
                tier,
                nprobe,
                kprime,
                identical,
                within_tolerance,
                same_list,
                same_set,
                same_recall,
                max_diff,
                b4_r10: mean(&b4_r10),
                b4_r50: mean(&b4_r50),
            });
        }
    }

    // --- 3. Time. Every (width, point, scorer) takes one turn per pass, so
    // that a slow stretch of the machine hits all of them alike and the rows
    // can be compared with each other.
    let mut runs: Vec<Vec<Vec<PipelineRun>>> = checks.iter().map(|_| scorers.iter().map(|_| Vec::new()).collect()).collect();
    for _ in 0..T_PASSES {
        for (c, check) in checks.iter().enumerate() {
            let params = SearchParams::new(Budget::Fixed(check.nprobe), check.kprime, K);
            for (i, &scorer) in scorers.iter().enumerate() {
                tiers[check.tier].tier2_scorer = scorer;
                let searcher = Searcher::new(&ivf, &tiers[check.tier]);
                let mut scratch = Scratch::new(&searcher);
                runs[c][i].push(run_pipeline(&searcher, queries, gt, &params, &mut scratch));
            }
        }
    }
    for (c, check) in checks.iter().enumerate() {
        let Check { nprobe, kprime, same_list, same_set, same_recall, max_diff, b4_r10, b4_r50, identical, within_tolerance, .. } = *check;
        let codes = &tiers[check.tier];
        let bits = codes.params.tier2_bits;
        let first = &runs[c][0][0];
        let (r10, r50) = (first.mean_r10(), first.mean_r50());
        for (i, scorer) in scorers.iter().enumerate() {
            // Median pass and best pass, by rerank time and by QPS.
            let mut rerank: Vec<f64> = runs[c][i].iter().map(|r| r.stages_us()[3]).collect();
            let mut qps: Vec<f64> = runs[c][i].iter().map(|r| r.latency().0).collect();
            rerank.sort_by(f64::total_cmp);
            qps.sort_by(f64::total_cmp);
            let (rerank_us, rerank_best, qps, qps_best) = (rerank[T_PASSES / 2], rerank[0], qps[T_PASSES / 2], qps[T_PASSES - 1]);
            let reads = first.stats[0].tier2_reads.max(1) as f64;
            let (ns_per_record, ns_best) = (rerank_us * 1e3 / reads, rerank_best * 1e3 / reads);
            println!(
                "{bits:>4} {:>5} {nprobe:>6} {kprime:>5} | {r10:>6.4} {r50:>6.4} {:>6.3} {:>7.3} | {b4_r50:>8.4} {:>9} {:>9} {:>9} {max_diff:>7.1e} | {:<6} {rerank_us:>6.1} ({rerank_best:>6.1}) {ns_per_record:>6.1} ({ns_best:>6.1}) {qps:>6.0} ({qps_best:>6.0})",
                codes.tier2_bytes,
                first.robustness(),
                first.worst_1pct(),
                format!("{same_list}/{nq}"),
                format!("{same_set}/{nq}"),
                format!("{same_recall}/{nq}"),
                scorer.name()
            );
            append_result(&format!(
                concat!(
                    r#"{{"index":"ivft","encoder":"residual","tier2":"residual","tier2_bits":{},"record_bytes":{},"scorer":"{}","n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"nprobe":{},"kprime":{},"#,
                    r#""recall_at_10":{:.5},"recall_at_50":{:.5},"robustness_0.9_at_50":{:.4},"worst_1pct_recall_at_50":{:.4},"recall_at_10_b4_order":{:.5},"recall_at_50_b4_order":{:.5},"#,
                    r#""top50_same_list_as_b4_order":{},"top50_same_set_as_b4_order":{},"same_recall_as_b4_order":{},"max_abs_score_diff_vs_b4_order":{:e},"b4_order_top50_within_tolerance":{},"score_tolerance":{:e},"identical_to_scalar":{},"#,
                    r#""rerank_us_mean_median_pass":{:.2},"rerank_us_mean_best_pass":{:.2},"rerank_ns_per_record":{:.1},"rerank_ns_per_record_best_pass":{:.1},"qps_median_pass":{:.1},"qps_best_pass":{:.1},"passes":{},"git":"{}"}}"#
                ),
                bits, codes.tier2_bytes, scorer.name(), base.len(), base.dim, nq, K, nlist, slack_json, nprobe, kprime,
                r10, r50, first.robustness(), first.worst_1pct(), b4_r10, b4_r50,
                same_list, same_set, same_recall, max_diff, within_tolerance, T_SCORE_TOL, identical,
                rerank_us, rerank_best, ns_per_record, ns_best, qps, qps_best, T_PASSES, sha
            ))?;
        }
    }
    println!(
        "\nevery scorer == scalar (ids and score bits) on every query, and every top-{K} == the B4-order top-{K} up to {T_SCORE_TOL:e}: {}",
        if ok { "yes" } else { "NO" }
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The `index` arm: a saved index, f16 queries, a truth file (B5)
// ---------------------------------------------------------------------------

/// What one configuration of the `index` arm measured, plus the hits of
/// every query (`K` per query, row-major; short results padded with
/// [`NO_HIT`]) for the result files.
struct IndexRun {
    run: PipelineRun,
    hits: Vec<Hit>,
    /// Routing recall of every query: the share of its true top-`K` whose
    /// vector is stored in a probed list (home list or, with boundary
    /// replication, the list of its copy). The ceiling of recall@`K` for any
    /// `k′` and tier 2 at this budget.
    routing: Vec<f64>,
}

/// `second[id]` = the list holding the copy of vector `id`, or `u32::MAX`
/// when it has none (always, without boundary replication). One pass over
/// the lists: a position is a copy when its list is not the id's home list.
fn second_lists(ivf: &Ivf) -> Vec<u32> {
    let mut second = vec![u32::MAX; ivf.n()];
    if ivf.copies() > 0 {
        for list in 0..ivf.nlist {
            for &id in &ivf.ids[ivf.offsets[list]..ivf.offsets[list + 1]] {
                if ivf.list_of[id as usize] as usize != list {
                    second[id as usize] = list as u32;
                }
            }
        }
    }
    second
}

/// Padding for a result row with fewer than `K` hits: id `u32::MAX`, which
/// reads as −1 in an `.ivecs` file.
const NO_HIT: Hit = Hit { score: f32::NEG_INFINITY, id: u32::MAX };

/// One pass over the queries, like [`run_pipeline`], that also keeps the
/// hits. The copy out of the scratch is outside the timed region.
fn run_index_pass(
    searcher: &Searcher,
    queries: &Matrix,
    gt: &[Vec<u32>],
    second: &[u32],
    params: &SearchParams,
    scratch: &mut Scratch,
) -> IndexRun {
    let nq = queries.len();
    let ivf = searcher.ivf();
    let mut probed = vec![false; ivf.nlist];
    let mut routing = Vec::with_capacity(nq);
    let warmup = WARMUP.min(nq / 2);
    let mut run = PipelineRun {
        r10: Vec::with_capacity(nq),
        r50: Vec::with_capacity(nq),
        stats: Vec::with_capacity(nq),
        lat: Vec::with_capacity(nq - warmup),
        warmup,
    };
    let mut all = vec![NO_HIT; nq * K];
    let mut ids = [0u32; K];
    for qi in 0..nq {
        let t = Instant::now();
        let hits = std::hint::black_box(searcher.search(queries.row(qi), params, scratch));
        let elapsed = t.elapsed();
        let n = hits.len();
        all[qi * K..qi * K + n].copy_from_slice(hits);
        for (slot, h) in ids.iter_mut().zip(hits) {
            *slot = h.id;
        }
        if qi >= warmup {
            run.lat.push(elapsed);
        }
        run.stats.push(scratch.stats);
        run.r10.push(metrics::recall_at_k(&ids[..n], &gt[qi], 10));
        run.r50.push(metrics::recall_at_k(&ids[..n], &gt[qi], K));
        // Routing recall, outside the timed region: which of the true top-K
        // sit in a list this query probed.
        scratch.probes().iter().for_each(|&list| probed[list as usize] = true);
        let reachable = |&&id: &&u32| {
            let (home, copy) = (ivf.list_of[id as usize], second[id as usize]);
            probed[home as usize] || (copy != u32::MAX && probed[copy as usize])
        };
        routing.push(gt[qi][..K].iter().filter(reachable).count() as f64 / K as f64);
        scratch.probes().iter().for_each(|&list| probed[list as usize] = false);
    }
    IndexRun { run, hits: all, routing }
}

/// Mean recall@k of row-major `hits` (`K` per query) against `truth`.
fn recall_of_hits(hits: &[Hit], truth: &[Vec<u32>], k: usize) -> f64 {
    let mut ids = [0u32; K];
    let total: f64 = hits
        .chunks_exact(K)
        .zip(truth)
        .map(|(row, t)| {
            let n = row.iter().take_while(|h| h.id != NO_HIT.id).count();
            for (slot, h) in ids.iter_mut().zip(row) {
                *slot = h.id;
            }
            metrics::recall_at_k(&ids[..n], t, k)
        })
        .sum();
    total / truth.len() as f64
}

/// Write the hits of one configuration. The format follows the extension:
///
/// - `.ivecs`: row `i` = the `K` result ids of query row `i`, best first,
///   as little-endian i32 after the usual i32 dimension. A query with fewer
///   than `K` results is padded with −1.
/// - anything else (`.tsv`): one line per hit, `qid <TAB> rank <TAB> pid
///   <TAB> score`, rank from 1, no header. This is exactly the format
///   `scripts/eval_run.py` reads. `qid` is line `i` of `--qids` (e.g. `dev.ids`),
///   or the query row index without it; `pid` is the vector id, which for the
///   MS MARCO base files is the passage id.
fn write_hits(path: &Path, hits: &[Hit], qids: Option<&[String]>) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    if path.extension().is_some_and(|e| e == "ivecs") {
        let rows: Vec<Vec<u32>> = hits.chunks_exact(K).map(|row| row.iter().map(|h| h.id).collect()).collect();
        return io::write_ivecs(path, &rows);
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    for (qi, row) in hits.chunks_exact(K).enumerate() {
        for (rank, h) in row.iter().take_while(|h| h.id != NO_HIT.id).enumerate() {
            match qids {
                Some(qids) => writeln!(w, "{}\t{}\t{}\t{}", qids[qi], rank + 1, h.id, h.score)?,
                None => writeln!(w, "{qi}\t{}\t{}\t{}", rank + 1, h.id, h.score)?,
            }
        }
    }
    w.flush()
}

/// `PATH` with `.p<nprobe>.k<kprime>` inserted before the extension, so a
/// sweep writes one file per configuration.
fn hits_path(base: &Path, label: &str, single: bool) -> PathBuf {
    if single {
        return base.to_path_buf();
    }
    let stem = base.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let ext = base.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    base.with_file_name(format!("{stem}.{label}{ext}"))
}

/// Tie tolerance τ of tolerant recall (docs/groundtruth.md): a retrieved id
/// is a hit at depth `k` if its exact score is at least `s_k − τ`.
const TAU: f32 = 1e-4;

/// Exact scores parallel to a truth file, for tie-tolerant recall
/// (`scripts/eval_run.py recall` is the reference implementation; the two
/// agree to the last digit on the B5 run files).
struct TruthScores {
    scores: Matrix,
}

impl TruthScores {
    fn read(path: &str, truth: &[Vec<u32>]) -> std::io::Result<Self> {
        let scores = io::read_fvecs(path)?;
        if scores.len() < truth.len() || scores.dim != truth[0].len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{path}: {} x {} scores do not match the truth ids ({} x {})", scores.len(), scores.dim, truth.len(), truth[0].len()),
            ));
        }
        // Exact scores are finite and best first. This also catches a file
        // of another kind (ids read as floats) or of another truth.
        for qi in 0..truth.len() {
            let row = scores.row(qi);
            if row.iter().any(|x| !x.is_finite()) || row.windows(2).any(|w| w[0] < w[1]) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{path}: row {qi} is not a list of finite scores in descending order"),
                ));
            }
        }
        Ok(Self { scores })
    }

    /// Tolerant recall@k of one query: the share of `retrieved[..k]` whose
    /// exact score is ≥ `s_k − TAU`. Ids outside the stored truth count as
    /// misses, which is exact unless the tie group at rank `k` runs past
    /// the end of the stored list; that case is counted in `ambiguous`.
    fn recall(&self, qi: usize, retrieved: &[u32], truth: &[u32], k: usize, ambiguous: &mut usize) -> f64 {
        let s = self.scores.row(qi);
        let cut = s[k - 1] - TAU;
        let accepted = s.iter().take_while(|&&x| x >= cut).count();
        if accepted == s.len() {
            *ambiguous += 1;
        }
        let top = &retrieved[..retrieved.len().min(k)];
        top.iter().filter(|id| truth[..accepted].contains(id)).count() as f64 / k as f64
    }

    /// Tolerant recall@k of every query of row-major `hits` (`K` per query).
    fn recalls(&self, hits: &[Hit], truth: &[Vec<u32>], k: usize) -> (Vec<f64>, usize) {
        let mut ambiguous = 0;
        let mut ids = [0u32; K];
        let r = hits
            .chunks_exact(K)
            .zip(truth)
            .enumerate()
            .map(|(qi, (row, t))| {
                let n = row.iter().take_while(|h| h.id != NO_HIT.id).count();
                for (slot, h) in ids.iter_mut().zip(row) {
                    *slot = h.id;
                }
                self.recall(qi, &ids[..n], t, k, &mut ambiguous)
            })
            .collect();
        (r, ambiguous)
    }
}

/// (mean, share ≥ `S_ROBUST`, mean of the worst 1%) of per-query recalls.
fn recall_summary(r: &[f64]) -> (f64, f64, f64) {
    let mut sorted = r.to_vec();
    sorted.sort_by(f64::total_cmp);
    let worst = sorted.len().div_ceil(100);
    (mean(r), r.iter().filter(|&&x| x >= S_ROBUST).count() as f64 / r.len() as f64, mean(&sorted[..worst]))
}

/// `--name value` flags of the B5 arms (`index`, `ceiling`, `budget`).
struct Flags {
    arm: &'static str,
    map: HashMap<String, String>,
}

impl Flags {
    fn parse(arm: &'static str, args: &[String], switches: &[&str]) -> Self {
        let mut flags = Self { arm, map: HashMap::new() };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let Some(name) = a.strip_prefix("--") else { flags.die(&format!("unexpected argument '{a}'")) };
            if switches.contains(&name) {
                flags.map.insert(name.to_string(), "true".to_string());
            } else {
                let Some(v) = it.next() else { flags.die(&format!("--{name} needs a value")) };
                flags.map.insert(name.to_string(), v.clone());
            }
        }
        flags
    }

    fn die(&self, msg: &str) -> ! {
        eprintln!("bench {}: {msg}\n(see the header of bench_{} in src/bin/bench.rs)", self.arm, self.arm);
        std::process::exit(2)
    }

    fn get(&self, k: &str) -> Option<&String> {
        self.map.get(k)
    }

    fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    fn need(&self, k: &str) -> &String {
        self.map.get(k).unwrap_or_else(|| self.die(&format!("--{k} is required")))
    }

    fn list(&self, k: &str, default: &[usize]) -> Vec<usize> {
        match self.map.get(k) {
            None => default.to_vec(),
            Some(s) => s
                .split(',')
                .map(|x| x.trim().parse().unwrap_or_else(|_| self.die(&format!("--{k}: '{x}' is not an integer"))))
                .collect(),
        }
    }

    /// An f16 query file as f32 rows: `--<key>`, shape from `--<key>-meta`,
    /// `--qdim`, or the `meta.json` next to the file; `--nq` keeps a prefix.
    fn queries(&self, key: &str, dim: usize, nq: Option<usize>) -> Matrix {
        let path = self.need(key);
        let opened = match (self.get(&format!("{key}-meta")), self.get("qdim")) {
            (Some(meta), _) => F16Matrix::open_with_meta_file(path, meta),
            (None, Some(d)) => F16Matrix::open(path, d.parse().unwrap_or_else(|_| self.die("--qdim must be an integer"))),
            (None, None) => F16Matrix::open_with_meta(path),
        };
        let mut queries = opened.unwrap_or_else(|e| self.die(&format!("cannot open --{key} {path}: {e}")));
        if let Some(nq) = nq {
            queries = queries.head(nq);
        }
        if queries.dim() != dim {
            self.die(&format!("--{key} has dim {}, the index has dim {dim}", queries.dim()));
        }
        queries.to_matrix()
    }

    /// A truth file for `nq` queries over a collection of `n` vectors, at
    /// least `depth` ids per row.
    fn truth(&self, path: &str, nq: usize, n: usize, depth: usize) -> Vec<Vec<u32>> {
        let mut t = io::read_ivecs(path).unwrap_or_else(|e| self.die(&format!("cannot read truth {path}: {e}")));
        if t.len() < nq {
            self.die(&format!("{path} has {} rows, but there are {nq} queries", t.len()));
        }
        t.truncate(nq);
        if t[0].len() < depth {
            self.die(&format!("{path} holds {} neighbours per query; at least {depth} are needed", t[0].len()));
        }
        // Ids outside the index mean the truth belongs to another collection
        // (e.g. the full base against an index built on a subset).
        if let Some(bad) = t.iter().flat_map(|row| &row[..depth]).find(|&&id| id as usize >= n) {
            self.die(&format!("{path} names vector {bad}, but the index holds only {n} vectors: truth for another collection"));
        }
        t
    }

    fn truth_scores(&self, key: &str, truth: &[Vec<u32>]) -> Option<TruthScores> {
        self.get(key).map(|p| TruthScores::read(p, truth).unwrap_or_else(|e| self.die(&format!("--{key}: {e}"))))
    }
}

/// B5: sweep a saved index without rebuilding it.
///
/// ```text
/// bench index --index DIR --queries Q.f16 --truth T.ivecs
///     [--queries-meta META.json | --qdim D]   shape of Q [meta.json next to it]
///     [--truth-alt T2.ivecs]                  a second truth (e.g. 768-d): extra recall columns
///     [--truth-scores T.fvecs]                exact scores parallel to --truth: adds tie-tolerant recall
///     [--truth-alt-scores T2.fvecs]           the same for --truth-alt
///     [--nprobe 8,16,32,64]  [--kprime 200,500,1000]      the grid (comma-separated)
///     [--eps E [--p-min P] [--p-cap P]]       the ε-rule instead of the --nprobe list
///     [--nq N]                                first N queries only
///     [--no-verify]                           map the index without checksumming it
///     [--widen W]                             replicated index only: the scan keeps ceil(k'·W) candidates
///                                             before the dedup [1 + copies/n]; 2 = always k' distinct
///     [--out-ids PATH.tsv|PATH.ivecs [--qids FILE.ids]]   per-query top-50 ids (see `write_hits`)
///     [--tag TEXT]                            copied into the result lines
/// ```
///
/// Reports, per configuration: recall@10 and @50 against `--truth` (and
/// `--truth-alt`), Robustness-0.9@50, worst-1% recall@50, routing recall
/// (the share of the true top-50 stored in a probed list: recall's ceiling
/// at that budget), codes scanned, QPS, p50, p99 and the stage split; on an
/// index with boundary replication also the duplicate candidates per query
/// and the candidates left to rerank; one JSON line each in
/// results/runs.jsonl. Truth rows must hold at least 50 ids in the index's
/// id space, row `i` for query row `i`. `K` is 50.
///
/// Times are one thread, closed loop. With `--no-verify` the first pass
/// runs on a cold mapping and its latencies include page faults; run the
/// same configuration twice to see cold against warm.
fn bench_index(args: &[String]) -> std::io::Result<()> {
    let flags = Flags::parse("index", args, &["no-verify"]);
    let die = |msg: &str| -> ! { flags.die(msg) };
    let need = |k: &str| flags.need(k);
    let list = |k: &str, default: &[usize]| flags.list(k, default);

    // ---- inputs -------------------------------------------------------------
    let dir = need("index");
    let verify = if flags.has("no-verify") { Verify::Shape } else { Verify::Full };
    let loaded =
        index::load(dir, &LoadOptions { verify }).unwrap_or_else(|e| die(&format!("cannot load --index {dir}: {e}")));
    let ivf = &loaded.ivf;
    let codes = ivf.codes.as_ref().expect("a loaded index has codes");
    let (n, nlist) = (ivf.list_of.len(), ivf.nlist);
    println!(
        "index: {dir} loaded in {:.1?} ({}; {} mapped; footprint {})",
        loaded.elapsed,
        if verify == Verify::Full { "checksums verified" } else { "not verified: cold mapping" },
        onebit::mem::gib(loaded.mapped_bytes),
        onebit::mem::footprint().map_or("n/a".to_string(), |f| onebit::mem::gib(f.0)),
    );
    println!("{}", ivf.stats);
    let rerank = match codes.params.tier2 {
        Some(_) => Rerank::Tier2,
        None => {
            println!("no tier 2 in this index: results are the tier-1 order");
            Rerank::None
        }
    };

    let qpath = need("queries");
    let nq_flag = flags.get("nq").map(|s| s.parse().unwrap_or_else(|_| die("--nq must be a positive integer")));
    let queries = flags.queries("queries", ivf.dim, nq_flag);
    let nq = queries.len();

    let truth = flags.truth(need("truth"), nq, n, K);
    let truth_alt = flags.get("truth-alt").map(|p| flags.truth(p, nq, n, K));
    // Exact scores parallel to the truth ids: adds tie-tolerant recall.
    let tol = flags.truth_scores("truth-scores", &truth);
    let tol_alt = match &truth_alt {
        Some(t) => flags.truth_scores("truth-alt-scores", t),
        None => None,
    };
    let qids: Option<Vec<String>> = flags.get("qids").map(|p| {
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("cannot read --qids {p}: {e}")));
        let ids: Vec<String> = text.lines().map(|l| l.trim().to_string()).collect();
        if ids.len() < nq {
            die(&format!("--qids {p} has {} lines, but there are {nq} queries", ids.len()));
        }
        ids
    });
    let out_ids = flags.get("out-ids").map(PathBuf::from);
    let tag = flags.get("tag").cloned().unwrap_or_default();

    // ---- grid ---------------------------------------------------------------
    let kprimes = list("kprime", &[200, 500, 1000]);
    let budgets: Vec<(String, Budget)> = match flags.get("eps") {
        Some(eps) => {
            let eps: f32 = eps.parse().unwrap_or_else(|_| die("--eps must be a number"));
            let p_min = list("p-min", &[1])[0];
            let p_cap = list("p-cap", &[nlist])[0];
            vec![(format!("eps{eps}"), Budget::Epsilon { eps, p_min, p_cap })]
        }
        None => {
            let mut nprobes: Vec<usize> = list("nprobe", &[8, 16, 32, 64]).iter().map(|&p| p.clamp(1, nlist)).collect();
            nprobes.dedup();
            nprobes.into_iter().map(|p| (format!("p{p}"), Budget::Fixed(p))).collect()
        }
    };
    let configs = budgets.len() * kprimes.len();
    let mut searcher = Searcher::of(ivf);
    if let Some(w) = flags.get("widen") {
        searcher = searcher.with_widen(w.parse().unwrap_or_else(|_| die("--widen must be a number")));
    }
    let second = second_lists(ivf);
    if ivf.copies() > 0 {
        println!(
            "boundary replication: {} copies ({:.2}% of n), collector widened by {:.4}; 'dup' = duplicate candidates per query, 'cand' = candidates reranked (mean), 'short' = share of queries reranking fewer than k'",
            ivf.copies(),
            100.0 * ivf.copies() as f64 / n as f64,
            searcher.widen()
        );
    }
    let mut scratch = Scratch::with_capacity(&searcher, kprimes.iter().copied().max().unwrap_or(K), K);
    let sha = git_sha();
    let m = &loaded.manifest;
    let scan_name = match codes.tier1_scan {
        Tier1Scan::Kernel(k) => k.name(),
        Tier1Scan::Estimator => "f32 estimator",
    };
    println!(
        "\n== saved index: {nq} queries ({qpath}), truth {}, k = {K}, tier-1 scan {scan_name}, tier-2 scorer {} ==",
        need("truth"),
        codes.tier2_scorer.name()
    );
    if tol.is_some() {
        println!("t@10 / t@50 / trob.9 / tworst1%: the same four with the tie tolerance tau = {TAU:e} (docs/groundtruth.md); talt@50 likewise");
    }
    println!(
        "{:>8} {:>5} | {:>6} {:>6} {:>6} {:>7}{}{}{} | {:>6} {:>7} {:>7} {:>6}{} | {:>8} {:>7} {:>7} | {:>5} {:>4} {:>6} {:>6}",
        "budget", "k'", "r@10", "r@50", "rob.9", "worst1%",
        if tol.is_some() { "   t@10   t@50 trob.9 tworst1%" } else { "" },
        if truth_alt.is_some() { "  alt@10 alt@50" } else { "" },
        if tol_alt.is_some() { " talt@50" } else { "" },
        "route", "codes", "c.p99", "lists",
        if ivf.copies() > 0 { "    dup    cand  short" } else { "" },
        "QPS/core", "p50 ms", "p99 ms", "cent", "lut", "scan", "rerank"
    );
    for (label, budget) in &budgets {
        for &kprime in &kprimes {
            let params = SearchParams { rerank, ..SearchParams::new(*budget, kprime, K) };
            let IndexRun { run, hits, routing } = run_index_pass(&searcher, &queries, &truth, &second, &params, &mut scratch);
            let (route, route_rob, route_worst) = recall_summary(&routing);
            // Dedup: duplicates removed and candidates reranked per query,
            // and how often fewer than k′ distinct candidates were left
            // although the scan had collected its full width.
            let dup = mean(&run.stats.iter().map(|s| s.duplicate_candidates as f64).collect::<Vec<_>>());
            let cand = mean(&run.stats.iter().map(|s| s.candidates as f64).collect::<Vec<_>>());
            let cand_min = run.stats.iter().map(|s| s.candidates).min().unwrap_or(0);
            let short = run.stats.iter().filter(|s| (s.candidates as usize) < kprime.min(n)).count() as f64 / nq as f64;
            let (r10, r50, rob, worst) = (run.mean_r10(), run.mean_r50(), run.robustness(), run.worst_1pct());
            let alt = truth_alt.as_ref().map(|t| (recall_of_hits(&hits, t, 10), recall_of_hits(&hits, t, K)));
            // Tolerant variants: (r@10, r@50, robustness, worst 1%, ambiguous queries).
            let tolerant = tol.as_ref().map(|ts| {
                let (t10, _) = ts.recalls(&hits, &truth, 10);
                let (t50, ambiguous) = ts.recalls(&hits, &truth, K);
                let (m50, rob, worst) = recall_summary(&t50);
                (mean(&t10), m50, rob, worst, ambiguous)
            });
            let tolerant_alt = tol_alt.as_ref().zip(truth_alt.as_ref()).map(|(ts, t)| {
                let (t50, _) = ts.recalls(&hits, t, K);
                recall_summary(&t50)
            });
            let (codes_mean, codes_p50, codes_p99) = run.codes();
            let lists = run.mean_lists();
            let (qps, mean_ms, p50, p99) = run.latency();
            let [cent, lut, scan, rerank_us] = run.stages_us();
            println!(
                "{label:>8} {kprime:>5} | {r10:>6.4} {r50:>6.4} {rob:>6.3} {worst:>7.3}{}{}{} | {route:>6.4} {codes_mean:>7.0} {codes_p99:>7} {lists:>6.1}{} | {qps:>8.0} {p50:>7.3} {p99:>7.3} | {cent:>5.1} {lut:>4.1} {scan:>6.1} {rerank_us:>6.1}",
                tolerant.map_or(String::new(), |(t10, t50, trob, tworst, _)| format!(" {t10:>6.4} {t50:>6.4} {trob:>6.3} {tworst:>8.3}")),
                alt.map_or(String::new(), |(a10, a50)| format!("  {a10:>6.4} {a50:>6.4}")),
                tolerant_alt.map_or(String::new(), |(t50, _, _)| format!(" {t50:>7.4}")),
                if ivf.copies() > 0 { format!(" {dup:>6.1} {cand:>7.1} {short:>6.3}") } else { String::new() },
            );
            let hits_file = out_ids.as_ref().map(|base| hits_path(base, &format!("{label}.k{kprime}"), configs == 1));
            if let Some(path) = &hits_file {
                write_hits(path, &hits, qids.as_deref())?;
            }
            let (budget_json, eps_json, p_lo, p_hi) = match *budget {
                Budget::Fixed(p) => ("fixed", "null".to_string(), p, p),
                Budget::Epsilon { eps, p_min, p_cap } => ("epsilon", format!("{eps}"), p_min, p_cap),
            };
            let quote = |s: &str| serde_json::Value::String(s.to_string()).to_string();
            append_result(&format!(
                concat!(
                    r#"{{"index":"saved","index_dir":{},"fingerprint":{},"index_git":{},"encoder":{},"tier2":{},"scan":"{}","verified":{},"tag":{},"#,
                    r#""queries_file":{},"truth_file":{},"n":{},"dim":{},"queries":{},"queries_timed":{},"k":{},"nlist":{},"slack":{},"#,
                    r#""budget":"{}","eps":{},"p_min":{},"p_cap":{},"kprime":{},"lists_probed_mean":{:.2},"#,
                    r#""replication":{},"copies":{},"widen":{:.6},"routing_recall_at_50":{:.5},"routing_robustness_0.9":{:.4},"routing_worst_1pct":{:.4},"#,
                    r#""duplicate_candidates_mean":{:.2},"candidates_mean":{:.2},"candidates_min":{},"short_of_kprime":{:.5},"#,
                    r#""recall_at_10":{:.5},"recall_at_50":{:.5},"robustness_0.9_at_50":{:.4},"worst_1pct_recall_at_50":{:.4},"alt_recall_at_10":{},"alt_recall_at_50":{},"#,
                    r#""tolerant":{},"tolerant_alt":{},"#,
                    r#""codes_scanned_mean":{:.1},"codes_scanned_p50":{},"codes_scanned_p99":{},"qps_per_core":{:.1},"mean_ms":{:.4},"p50_ms":{:.4},"p99_ms":{:.4},"#,
                    r#""centroid_us_mean":{:.2},"lut_us_mean":{:.2},"scan_us_mean":{:.2},"rerank_us_mean":{:.2},"hits_file":{},"git":"{}"}}"#
                ),
                quote(dir), m["fingerprint"], m["git"], m["encoder"], m["tier2"], scan_name, verify == Verify::Full, quote(&tag),
                quote(qpath), quote(need("truth")), n, ivf.dim, nq, run.lat.len(), K, nlist, m["slack"],
                budget_json, eps_json, p_lo, p_hi, kprime, lists,
                m["replication"], ivf.copies(), searcher.widen(), route, route_rob, route_worst,
                dup, cand, cand_min, short,
                r10, r50, rob, worst,
                alt.map_or("null".to_string(), |a| format!("{:.5}", a.0)),
                alt.map_or("null".to_string(), |a| format!("{:.5}", a.1)),
                tolerant.map_or("null".to_string(), |(t10, t50, trob, tworst, amb)| format!(
                    r#"{{"tau":{TAU:e},"recall_at_10":{t10:.5},"recall_at_50":{t50:.5},"robustness_0.9_at_50":{trob:.4},"worst_1pct_recall_at_50":{tworst:.4},"ambiguous_queries":{amb}}}"#
                )),
                tolerant_alt.map_or("null".to_string(), |(t50, trob, tworst)| format!(
                    r#"{{"tau":{TAU:e},"recall_at_50":{t50:.5},"robustness_0.9_at_50":{trob:.4},"worst_1pct_recall_at_50":{tworst:.4}}}"#
                )),
                codes_mean, codes_p50, codes_p99, qps, mean_ms, p50, p99,
                cent, lut, scan, rerank_us,
                hits_file.as_ref().map_or("null".to_string(), |p| quote(&p.to_string_lossy())),
                sha
            ))?;
        }
    }
    if let Some(base) = &out_ids {
        println!(
            "wrote top-{K} ids per query: {}{}",
            base.display(),
            if configs == 1 { "" } else { " (one file per configuration: .<budget>.k<k'> before the extension)" }
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The `ceiling` arm: the tier-2 ceiling test on a saved partition (B5)
// ---------------------------------------------------------------------------

/// B5 / PLAN §2.2 decision rule: rerank the *exact* top-N of every query
/// with tier 2 alone, for every bit width and both variants, and report
/// recall@50 against the exact truth. Routing and tier 1 are not involved.
///
/// ```text
/// bench ceiling --index DIR --rows BASE.f16 --queries Q.f16
///     --cands TOP500.ivecs --cand-scores TOP500.fvecs    exact top-N and its scores (N >= 500)
///     [--rows-meta META.json] [--queries-meta META.json | --qdim D] [--nq N]
///     [--bits 4,5,6,8] [--tag TEXT]
/// ```
///
/// The partition of DIR supplies the anchors of the residual variant; its
/// stored codes are not used. Each (variant, width) is encoded for the whole
/// collection with [`Codes::encode`] and scored by [`Searcher::rerank`], i.e.
/// the code the engine runs, then dropped: peak memory is one tier-2 array.
/// The truth is the first 50 of `--cands`; tolerant recall uses
/// `--cand-scores` (τ = [`TAU`]).
fn bench_ceiling(args: &[String]) -> std::io::Result<()> {
    use rayon::prelude::*;
    let flags = Flags::parse("ceiling", args, &[]);
    let dir = flags.need("index");
    let loaded = index::load(dir, &LoadOptions { verify: Verify::Shape })
        .unwrap_or_else(|e| flags.die(&format!("cannot load --index {dir}: {e}")));
    let ivf = &loaded.ivf;
    let n = ivf.list_of.len();
    let rows_path = flags.need("rows");
    let rows = match flags.get("rows-meta") {
        Some(meta) => F16Matrix::open_with_meta_file(rows_path, meta),
        None => F16Matrix::open_with_meta(rows_path),
    }
    .unwrap_or_else(|e| flags.die(&format!("cannot open --rows {rows_path}: {e}")));
    let nq_flag = flags.get("nq").map(|s| s.parse().unwrap_or_else(|_| flags.die("--nq must be a positive integer")));
    let queries = flags.queries("queries", ivf.dim, nq_flag);
    let nq = queries.len();
    let cands = flags.truth(flags.need("cands"), nq, n, CEILING_DEPTH);
    let exact = TruthScores::read(flags.need("cand-scores"), &cands).unwrap_or_else(|e| flags.die(&format!("--cand-scores: {e}")));
    let bits_list = flags.list("bits", &[4, 5, 6, 8]);
    let tag = flags.get("tag").cloned().unwrap_or_default();
    let sha = git_sha();
    let depths = [100usize, 200, CEILING_DEPTH];

    let gap = |a: usize, b: usize| mean(&(0..nq).map(|qi| (exact.scores.row(qi)[a] - exact.scores.row(qi)[b]) as f64).collect::<Vec<_>>());
    println!(
        "== tier-2 ceiling test: {nq} queries, exact top-{CEILING_DEPTH} reranked with tier 2 alone, recall@{K} vs the exact truth ==\n\
         partition {dir} ({} lists, fingerprint {:016x}); exact scores: mean gap rank {K} -> {} = {:.5}, mean spread rank 1 -> {K} = {:.4}; target {CEILING_TARGET} at N = {CEILING_DEPTH}",
        ivf.nlist, ivf.fingerprint, K + 1, gap(K - 1, K), gap(0, K - 1)
    );
    println!(
        "{:>9} {:>4} {:>5} | {:>7} {:>7} {:>7} | {:>7} {:>6} {:>7} | {:>10} {:>7}",
        "tier2", "bits", "bytes", "N=100", "N=200", "N=500", "tol@500", "rob.9", "worst1%", "score_rmse", "verdict"
    );
    for (kind, name) in [(Tier2Kind::Direct, "direct"), (Tier2Kind::Residual, "residual")] {
        for &bits in &bits_list {
            let bits = u8::try_from(bits).ok().filter(|b| quant::TIER2_BITS.contains(b)).unwrap_or_else(|| flags.die("--bits must be among 4,5,6,8"));
            let params = CodeParams { tier2: Some(kind), tier2_bits: bits, ..CodeParams::default() };
            let codes = Codes::encode(ivf, &rows, &params);
            let searcher = Searcher::new(ivf, &codes);
            // Per query: strict recall at each depth, tolerant recall at the
            // full depth, squared score error over the full depth.
            let per_query: Vec<([f64; 3], f64, f64)> = (0..nq)
                .into_par_iter()
                .map_init(
                    || Scratch::with_capacity(&searcher, CEILING_DEPTH, CEILING_DEPTH),
                    |scratch, qi| {
                        let q = queries.row(qi);
                        let (ids, scores) = (&cands[qi], exact.scores.row(qi));
                        let pool: Vec<Hit> = ids[..CEILING_DEPTH].iter().zip(scores).map(|(&id, &score)| Hit { score, id }).collect();
                        let mut strict = [0f64; 3];
                        let mut tolerant = 0.0;
                        for (slot, &depth) in strict.iter_mut().zip(&depths) {
                            let p = SearchParams { rerank: Rerank::Tier2, ..SearchParams::new(Budget::Fixed(1), depth, K) };
                            let top = ids_of(searcher.rerank(q, &pool[..depth], &p, scratch));
                            *slot = metrics::recall_at_k(&top, ids, K);
                            if depth == CEILING_DEPTH {
                                tolerant = exact.recall(qi, &top, ids, K, &mut 0);
                            }
                        }
                        // Tier-2 score of every candidate against its exact score.
                        let p = SearchParams { rerank: Rerank::Tier2, ..SearchParams::new(Budget::Fixed(1), CEILING_DEPTH, CEILING_DEPTH) };
                        let truth: HashMap<u32, f32> = pool.iter().map(|h| (h.id, h.score)).collect();
                        let err: f64 = searcher.rerank(q, &pool, &p, scratch).iter().map(|h| ((h.score - truth[&h.id]) as f64).powi(2)).sum();
                        (strict, tolerant, err)
                    },
                )
                .collect();
            let strict: Vec<f64> = (0..3).map(|d| mean(&per_query.iter().map(|x| x.0[d]).collect::<Vec<_>>())).collect();
            let strict_500: Vec<f64> = per_query.iter().map(|x| x.0[2]).collect();
            let (_, rob, worst) = recall_summary(&strict_500);
            let (tol, tol_rob, tol_worst) = recall_summary(&per_query.iter().map(|x| x.1).collect::<Vec<_>>());
            let rmse = (per_query.iter().map(|x| x.2).sum::<f64>() / (nq * CEILING_DEPTH) as f64).sqrt();
            let pass = strict[2] >= CEILING_TARGET;
            println!(
                "{name:>9} {bits:>4} {:>5} | {:>7.4} {:>7.4} {:>7.4} | {tol:>7.4} {rob:>6.3} {worst:>7.3} | {rmse:>10.5} {:>7}",
                codes.tier2_bytes, strict[0], strict[1], strict[2],
                if pass { "PASS" } else { "FAIL" }
            );
            let quote = |s: &str| serde_json::Value::String(s.to_string()).to_string();
            append_result(&format!(
                concat!(
                    r#"{{"index":"tier2_ceiling_saved","index_dir":{},"fingerprint":"{:016x}","tag":{},"tier2":"{}","bits":{},"record_bytes":{},"n":{},"dim":{},"queries":{},"k":{},"nlist":{},"#,
                    r#""recall_at_50_top100":{:.5},"recall_at_50_top200":{:.5},"recall_at_50_top500":{:.5},"tolerant_recall_at_50_top500":{:.5},"#,
                    r#""robustness_0.9_top500":{:.4},"worst_1pct_top500":{:.4},"tolerant_robustness_0.9_top500":{:.4},"tolerant_worst_1pct_top500":{:.4},"#,
                    r#""score_rmse":{:.6},"gap_50_51":{:.6},"target":{},"pass":{},"git":"{}"}}"#
                ),
                quote(dir), ivf.fingerprint, quote(&tag), name, bits, codes.tier2_bytes, n, ivf.dim, nq, K, ivf.nlist,
                strict[0], strict[1], strict[2], tol, rob, worst, tol_rob, tol_worst,
                rmse, gap(K - 1, K), CEILING_TARGET, pass, sha
            ))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The `budget` arm: fixed nprobe vs the ε-rule on a saved index (B5)
// ---------------------------------------------------------------------------

/// Every list of every query as (centroid score, list length), best first,
/// plus the scores alone: the inputs of [`mean_codes`] and [`match_epsilon`].
fn route_all(ivf: &Ivf, queries: &Matrix) -> (Vec<Vec<(f32, usize)>>, Vec<Vec<f32>>) {
    use rayon::prelude::*;
    let routed: Vec<Vec<(f32, usize)>> = (0..queries.len())
        .into_par_iter()
        .map(|qi| ivf.route(queries.row(qi), ivf.nlist).into_iter().map(|(s, l)| (s, ivf.list_len(l as usize))).collect())
        .collect();
    let scores = routed.iter().map(|lists| lists.iter().map(|&(s, _)| s).collect()).collect();
    (routed, scores)
}

/// B5: fixed nprobe against the ε-rule at matched mean codes, out of sample.
///
/// ```text
/// bench budget --index DIR --fit-queries FIT.f16 --queries EVAL.f16 --truth T.ivecs
///     [--truth-scores T.fvecs] [--fit-queries-meta M.json] [--queries-meta M.json | --qdim D]
///     [--nprobe 16,32,64] [--kprime 500] [--nq N] [--tag TEXT]
/// ```
///
/// For each nprobe P: ε is fitted **on `--fit-queries`** (bisection on their
/// routing alone) so that the rule scans as many codes on average as
/// `Fixed(P)` does there, once "capped" (p_min P/2, p_cap 2P) and once
/// "free" (p_min 1, p_cap nlist). All three rules are then **evaluated on
/// `--queries`**, so the mean codes match only approximately.
fn bench_budget(args: &[String]) -> std::io::Result<()> {
    let flags = Flags::parse("budget", args, &["no-verify"]);
    let dir = flags.need("index");
    let verify = if flags.has("no-verify") { Verify::Shape } else { Verify::Full };
    let loaded = index::load(dir, &LoadOptions { verify }).unwrap_or_else(|e| flags.die(&format!("cannot load --index {dir}: {e}")));
    let ivf = &loaded.ivf;
    let (n, nlist) = (ivf.list_of.len(), ivf.nlist);
    let fit = flags.queries("fit-queries", ivf.dim, None);
    let nq_flag = flags.get("nq").map(|s| s.parse().unwrap_or_else(|_| flags.die("--nq must be a positive integer")));
    let queries = flags.queries("queries", ivf.dim, nq_flag);
    let nq = queries.len();
    let truth = flags.truth(flags.need("truth"), nq, n, K);
    let tol = flags.truth_scores("truth-scores", &truth);
    let kprime = flags.list("kprime", &[500])[0];
    let tag = flags.get("tag").cloned().unwrap_or_default();
    let sha = git_sha();
    let m = &loaded.manifest;

    let (routed, scores) = route_all(ivf, &fit);
    let searcher = Searcher::of(ivf);
    let second = second_lists(ivf);
    let mut scratch = Scratch::with_capacity(&searcher, kprime, K);
    println!(
        "== fixed nprobe vs the eps-rule on {dir}: eps fitted on {} queries ({}), evaluated on {nq} ({}); k' = {kprime} ==",
        fit.len(), flags.need("fit-queries"), flags.need("queries")
    );
    println!(
        "{:<24} {:>8} | {:>6} {:>8} {:>7} {:>7} {:>8} | {:>6} {:>6} {:>7}{} | {:>7} {:>7}",
        "budget", "eps", "lists", "codes", "p50", "p99", "p99/p50", "r@50", "rob.9", "worst1%",
        if tol.is_some() { "   t@50 trob.9 tworst1%" } else { "" },
        "mean ms", "p99 ms"
    );
    for nprobe in flags.list("nprobe", &[16, 32, 64]).into_iter().filter(|&p| p < nlist) {
        let fixed = Budget::Fixed(nprobe);
        let target = mean_codes(&routed, &scores, fixed);
        let mut rules: Vec<(String, Budget)> = vec![(format!("fixed nprobe {nprobe}"), fixed)];
        for (label, p_min, p_cap) in [("capped", (nprobe / 2).max(1), (2 * nprobe).min(nlist)), ("free", 1, nlist)] {
            match match_epsilon(&routed, &scores, p_min, p_cap, target) {
                Some(eps) => rules.push((format!("eps {label} [{p_min},{p_cap}]"), Budget::Epsilon { eps, p_min, p_cap })),
                None => println!("eps {label} [{p_min},{p_cap}]: cannot reach {target:.0} mean codes"),
            }
        }
        for (label, budget) in rules {
            let params = SearchParams::new(budget, kprime, K);
            let IndexRun { run, hits, .. } = run_index_pass(&searcher, &queries, &truth, &second, &params, &mut scratch);
            let (codes_mean, codes_p50, codes_p99) = run.codes();
            let (r50, rob, worst) = (run.mean_r50(), run.robustness(), run.worst_1pct());
            let tolerant = tol.as_ref().map(|ts| recall_summary(&ts.recalls(&hits, &truth, K).0));
            let (_, mean_ms, _, p99_ms) = run.latency();
            let (kind, eps, p_min, p_cap) = match budget {
                Budget::Fixed(p) => ("fixed", None, p, p),
                Budget::Epsilon { eps, p_min, p_cap } => ("epsilon", Some(eps), p_min, p_cap),
            };
            let ratio = codes_p99 as f64 / codes_p50 as f64;
            println!(
                "{label:<24} {:>8} | {:>6.2} {codes_mean:>8.0} {codes_p50:>7} {codes_p99:>7} {ratio:>8.2} | {r50:>6.4} {rob:>6.3} {worst:>7.3}{} | {mean_ms:>7.3} {p99_ms:>7.3}",
                eps.map_or("-".to_string(), |e| format!("{e:.5}")),
                run.mean_lists(),
                tolerant.map_or(String::new(), |(t50, trob, tworst)| format!(" {t50:>6.4} {trob:>6.3} {tworst:>8.3}")),
            );
            let quote = |s: &str| serde_json::Value::String(s.to_string()).to_string();
            append_result(&format!(
                concat!(
                    r#"{{"index":"saved","sweep":"budget","index_dir":{},"fingerprint":{},"tier2":{},"tag":{},"eps_fit":{},"evaluated_on":{},"fit_queries":{},"n":{},"dim":{},"queries":{},"k":{},"nlist":{},"slack":{},"kprime":{},"#,
                    r#""budget":"{}","matched_nprobe":{},"fit_target_codes":{:.1},"eps":{},"p_min":{},"p_cap":{},"lists_probed_mean":{:.3},"#,
                    r#""codes_scanned_mean":{:.1},"codes_scanned_p50":{},"codes_scanned_p99":{},"codes_p99_over_p50":{:.4},"#,
                    r#""recall_at_50":{:.5},"robustness_0.9_at_50":{:.4},"worst_1pct_recall_at_50":{:.4},"tolerant":{},"mean_ms":{:.4},"p99_ms":{:.4},"git":"{}"}}"#
                ),
                quote(dir), m["fingerprint"], m["tier2"], quote(&tag), quote(flags.need("fit-queries")), quote(flags.need("queries")), fit.len(),
                n, ivf.dim, nq, K, nlist, m["slack"], kprime,
                kind, nprobe, target, eps.map_or("null".to_string(), |e| format!("{e}")), p_min, p_cap, run.mean_lists(),
                codes_mean, codes_p50, codes_p99, ratio, r50, rob, worst,
                tolerant.map_or("null".to_string(), |(t50, trob, tworst)| format!(
                    r#"{{"tau":{TAU:e},"recall_at_50":{t50:.5},"robustness_0.9_at_50":{trob:.4},"worst_1pct_recall_at_50":{tworst:.4}}}"#
                )),
                mean_ms, p99_ms, sha
            ))?;
        }
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("index") => return bench_index(&args[2..]),
        Some("ceiling") => return bench_ceiling(&args[2..]),
        Some("budget") => return bench_budget(&args[2..]),
        _ => {}
    }
    if args.len() < 3 {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let base = io::read_fvecs(dir.join("base.fvecs"))?;
    let queries = io::read_fvecs(dir.join("queries.fvecs"))?;
    // Truth in the full stored dimension: how far each approximation
    // (truncation included) drifts from the *real* neighbours.
    let gt = io::read_ivecs(dir.join("gt100.ivecs"))?;
    assert_eq!(gt.len(), queries.len(), "gt / queries mismatch");

    match args[2].as_str() {
        "flat" => {
            let (base, queries) = maybe_truncate(args.get(3), base, queries);
            bench_flat(&base, &queries, &gt)
        }
        arm @ ("ivf" | "ivfq" | "ivfk" | "ivfs" | "ivft") => {
            let Some(nlist) = args.get(3).and_then(|s| s.parse::<usize>().ok()) else {
                eprintln!("{USAGE}");
                std::process::exit(2);
            };
            let full_dim = base.dim;
            let (base, queries) = maybe_truncate(args.get(4), base, queries);
            // Parsed straight from the string to f64 (never through f32, which
            // would turn 1.2 into 1.2000000477 and shift L_max). Rust's float
            // parser accepts "inf" for the unconstrained case.
            let slack: f64 = args.get(5).map_or(1.2, |s| s.parse().expect("SLACK must be a number or 'inf'"));

            // Truth at the index's own dimension. At full dimension that is
            // just `gt`; otherwise look for the truncated-truth file.
            let gt_same: Option<Vec<Vec<u32>>> = if base.dim == full_dim {
                Some(gt.clone())
            } else {
                let path = std::env::var_os("ONEBIT_GT_SAME_DIM")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| dir.join(format!("gt100_d{}.ivecs", base.dim)));
                match io::read_ivecs(&path) {
                    Ok(t) => {
                        assert_eq!(t.len(), queries.len(), "{} / queries mismatch", path.display());
                        Some(t)
                    }
                    Err(e) => {
                        eprintln!("no same-dimension truth at {} ({e}); r10same/r50same not reported", path.display());
                        None
                    }
                }
            };
            if arm == "ivf" {
                return bench_ivf(&base, &queries, &gt, gt_same.as_deref(), nlist, slack);
            }

            // ivfq, ivfk, ivfs, ivft: every number they report is against the same-dimension truth.
            let Some(gt_same) = gt_same else {
                eprintln!("{arm} needs the same-dimension truth file (see the header of bench.rs)");
                std::process::exit(2);
            };
            if arm == "ivfk" {
                return bench_ivfk(&base, &queries, &gt_same, nlist, slack);
            }
            if arm == "ivfs" {
                return bench_ivfs(&base, &queries, &gt_same, nlist, slack);
            }
            if arm == "ivft" {
                return bench_ivft(&base, &queries, &gt_same, nlist, slack);
            }
            let encoders: Vec<(&str, &str, Encoder)> = match args.get(6).map(String::as_str) {
                None | Some("all") => Encoder::PRESETS.to_vec(),
                Some(list) => list
                    .split(',')
                    .map(|name| {
                        *Encoder::PRESETS.iter().find(|(n, _, _)| *n == name).unwrap_or_else(|| {
                            let known: Vec<&str> = Encoder::PRESETS.iter().map(|p| p.0).collect();
                            eprintln!("unknown encoder '{name}' (known: {})", known.join(", "));
                            std::process::exit(2);
                        })
                    })
                    .collect(),
            };
            bench_ivfq(&base, &queries, &gt, &gt_same, nlist, slack, &encoders)
        }
        other => {
            eprintln!("unknown index '{other}' (implemented: flat, ivf, ivfq, ivfk, ivfs, ivft)\n{USAGE}");
            std::process::exit(2);
        }
    }
}
