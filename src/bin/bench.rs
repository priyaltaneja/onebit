//! Benchmark harness: runs every query one at a time on one thread, records
//! per-query latency and recall@k against ground truth, prints a summary and
//! appends one JSON line to results/runs.jsonl for plotting.
//!
//!   cargo run --release --bin bench -- data/dbpedia100k flat [DIMS]
//!
//! Expects <dir>/base.fvecs, <dir>/queries.fvecs and <dir>/gt100.ivecs.
//! Add a new arm to `run_index` for each index you build (ivf, ivf-1bit, ...).
//!
//! Note: this is closed-loop, one query at a time — it measures service time,
//! not latency under load. The open-loop load generator (Day 10) is separate,
//! to avoid coordinated omission.

use onebit::io::{self, Matrix};
use onebit::{flat, metrics};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

const K: usize = 10;

fn run_index(name: &str, base: &Matrix, q: &[f32]) -> Vec<u32> {
    match name {
        "flat" => flat::search(base, q, K).into_iter().map(|h| h.id).collect(),
        other => panic!("unknown index '{other}' (implemented: flat)"),
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench <data-dir> <index> [DIMS]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let index = args[2].as_str();
    let mut base = io::read_fvecs(dir.join("base.fvecs"))?;
    let mut queries = io::read_fvecs(dir.join("queries.fvecs"))?;
    let dims = args.get(3).map(|s| s.parse::<usize>().expect("DIMS"));
    if let Some(d) = dims {
        base = base.truncate_dims(d, true);
        queries = queries.truncate_dims(d, true);
    }
    // Ground truth is always full-dimension: we measure how far each
    // approximation (truncation included) drifts from the *real* neighbours.
    let gt = io::read_ivecs(dir.join("gt100.ivecs"))?;
    assert_eq!(gt.len(), queries.len(), "gt / queries mismatch");

    // Warm-up pass so page faults and cold caches don't land in the numbers.
    for i in 0..queries.len().min(20) {
        std::hint::black_box(run_index(index, &base, queries.row(i)));
    }

    let mut lat = Vec::with_capacity(queries.len());
    let mut recall_sum = 0.0;
    for i in 0..queries.len() {
        let t = Instant::now();
        let ids = run_index(index, &base, queries.row(i));
        lat.push(t.elapsed());
        recall_sum += metrics::recall_at_k(&ids, &gt[i], K);
    }
    let recall = recall_sum / queries.len() as f64;
    let total: Duration = lat.iter().sum();
    let s = metrics::summarize(lat);
    let qps = queries.len() as f64 / total.as_secs_f64();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;

    println!(
        "index={index} n={} dim={} queries={}\n  recall@{K}={recall:.4}  QPS/core={qps:.1}\n  p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.3}ms",
        base.len(), base.dim, queries.len(), ms(s.p50), ms(s.p95), ms(s.p99), ms(s.max)
    );

    std::fs::create_dir_all("results")?;
    let mut f = OpenOptions::new().create(true).append(true).open("results/runs.jsonl")?;
    writeln!(
        f,
        r#"{{"index":"{index}","n":{},"dim":{},"queries":{},"recall_at_{K}":{recall:.5},"qps_per_core":{qps:.2},"p50_ms":{:.4},"p95_ms":{:.4},"p99_ms":{:.4},"max_ms":{:.4}}}"#,
        base.len(), base.dim, queries.len(), ms(s.p50), ms(s.p95), ms(s.p99), ms(s.max)
    )?;
    Ok(())
}
