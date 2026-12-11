//! Benchmark harness: runs every query one at a time on one thread, records
//! per-query latency and recall against ground truth, prints a summary and
//! appends JSON lines to results/runs.jsonl for plotting.
//!
//!   cargo run --release --bin bench -- data/dbpedia100k flat [DIMS]
//!   cargo run --release --bin bench -- data/dbpedia100k ivf <NLIST> [DIMS] [SLACK]
//!
//! Expects <dir>/base.fvecs, <dir>/queries.fvecs and <dir>/gt100.ivecs.
//!
//! - DIMS: Matryoshka-truncate base and queries to DIMS and renormalise.
//!   Omitted, `full`, or equal to the stored dimension = no truncation.
//! - SLACK (ivf): capacity slack, default 1.2; `inf` = unconstrained.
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
use onebit::topk::Hit;
use onebit::{flat, metrics};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: bench <data-dir> flat [DIMS]\n       bench <data-dir> ivf <NLIST> [DIMS] [SLACK]";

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
        "ivf" => {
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
            bench_ivf(&base, &queries, &gt, gt_same.as_deref(), nlist, slack)
        }
        other => {
            eprintln!("unknown index '{other}' (implemented: flat, ivf)\n{USAGE}");
            std::process::exit(2);
        }
    }
}
