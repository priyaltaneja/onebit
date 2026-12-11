//! Benchmark harness: runs every query one at a time on one thread, records
//! per-query latency and recall against ground truth, prints a summary and
//! appends JSON lines to results/runs.jsonl for plotting.
//!
//!   cargo run --release --bin bench -- data/dbpedia100k flat [DIMS]
//!   cargo run --release --bin bench -- data/dbpedia100k ivf <NLIST> [DIMS] [SLACK]
//!   cargo run --release --bin bench -- data/dbpedia100k ivfq <NLIST> [DIMS] [SLACK] [ENCODERS]
//!   cargo run --release --bin bench -- data/dbpedia100k ivfk <NLIST> [DIMS] [SLACK]
//!
//! Expects <dir>/base.fvecs, <dir>/queries.fvecs and <dir>/gt100.ivecs.
//!
//! - DIMS: Matryoshka-truncate base and queries to DIMS and renormalise.
//!   Omitted, `full`, or equal to the stored dimension = no truncation.
//! - SLACK (ivf, ivfq, ivfk): capacity slack, default 1.2; `inf` = unconstrained.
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

use onebit::io::{self, Matrix};
use onebit::ivf::{Ivf, IvfParams, QueryStats};
use onebit::quant::{self, Encoder};
use onebit::kernel::{Kernel, LutU8};
use onebit::search::{CodeParams, Codes, Rerank, Tier1Scan, Tier2Kind};
use onebit::topk::Hit;
use onebit::{flat, metrics};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: bench <data-dir> flat [DIMS]\n       bench <data-dir> ivf <NLIST> [DIMS] [SLACK]\n       bench <data-dir> ivfq <NLIST> [DIMS] [SLACK] [ENCODERS]\n       bench <data-dir> ivfk <NLIST> [DIMS] [SLACK]";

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

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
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
        arm @ ("ivf" | "ivfq" | "ivfk") => {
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

            // ivfq, ivfk: every number they report is against the same-dimension truth.
            let Some(gt_same) = gt_same else {
                eprintln!("{arm} needs the same-dimension truth file (see the header of bench.rs)");
                std::process::exit(2);
            };
            if arm == "ivfk" {
                return bench_ivfk(&base, &queries, &gt_same, nlist, slack);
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
            eprintln!("unknown index '{other}' (implemented: flat, ivf, ivfq, ivfk)\n{USAGE}");
            std::process::exit(2);
        }
    }
}
