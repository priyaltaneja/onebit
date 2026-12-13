//! The fan-out timing stand-in (P3): how long one question takes when it fans
//! out to `S` shard searches on a pool of `T` threads and their results are
//! merged into the global top `k` (`onebit::fanout`). `S = 113` shards of the
//! 8.8M index stand in for a 1B index; each shard search is the same index
//! with a different query drawn at random from the query set.
//!
//! ```text
//! # one question at a time (closed loop): question latency, slowest / median shard
//! target/release/fanout --index data/index/msmarco_n2200_s1.2_b6 --no-verify \
//!     --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json \
//!     --nprobe 220 --kprime 2000 --shards 113 --threads 14 --pin-cpus 10-23 \
//!     --questions 2000 --warmup 20 --out results/p3/fanout_T14.json
//!
//! # throughput: C questions in flight (closed loop)
//!     ... --concurrency 4 --out results/p3/fanout_T14_C4.json
//! ```
//!
//! Options (defaults in brackets):
//!
//! ```text
//! index     --index DIR [--no-verify]                (--no-verify maps it without reading it)
//! queries   --queries FILE.f16 [--queries-meta META.json | --qdim D]
//! search    --nprobe P [220]  --kprime K' [2000]  --k K [50]   (k: per shard and merged)
//! fan-out   --shards S [113]  --questions N [2000]  --warmup Q [20]  --seed N [1]
//!           --concurrency C [1]                      (questions in flight, closed loop)
//! threads   --threads T [the --pin-cpus count, else every available CPU]
//!           --pin-cpus LIST                          (Linux: worker i on LIST[i mod len], e.g. 10-23
//!                                                     or 0,2,4-7; never isolated CPUs: the kernel does
//!                                                     not balance threads there)  --no-qos (macOS)
//! output    --out PATH.json  [--csv PATH.csv]        (summary; one row per question)
//! ```

use onebit::budget::Budget;
use onebit::cli::{self, Args};
use onebit::fanout::{self, FanoutCfg, QuestionRecord};
use onebit::index::{self, LoadOptions, Verify, git_sha};
use onebit::io::F16Matrix;
use onebit::search::{SearchParams, Searcher};
use serde_json::{Value, json};
use std::io::{BufWriter, Write};
use std::path::Path;

const SWITCHES: &[&str] = &["no-verify", "no-qos", "help"];
const USAGE: &str = "see the header of src/bin/fanout.rs for usage";

fn die(msg: &str) -> ! {
    cli::die("fanout", USAGE, msg)
}

/// Nearest-rank percentile of a sorted slice (the rule of `load` and `metrics::percentile`).
fn pct(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Mean, p50, p95, p99, p99.9 and max of nanosecond samples, in ms (three decimals).
fn dist_ms(mut v: Vec<u64>) -> Value {
    v.sort_unstable();
    let ms = |ns: f64| (ns / 1e6 * 1e3).round() / 1e3;
    let mean = if v.is_empty() { 0.0 } else { v.iter().sum::<u64>() as f64 / v.len() as f64 };
    json!({
        "mean": ms(mean), "p50": ms(pct(&v, 50.0) as f64), "p95": ms(pct(&v, 95.0) as f64),
        "p99": ms(pct(&v, 99.0) as f64), "p99_9": ms(pct(&v, 99.9) as f64),
        "max": ms(v.last().copied().unwrap_or(0) as f64),
    })
}

fn machine_info() -> Value {
    let cpu = if cfg!(target_os = "macos") {
        std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    } else {
        std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
            s.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).map(|m| m.trim().to_string())
        })
    };
    json!({
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH, "cpu": cpu,
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).ok(),
    })
}

fn loadavg() -> f64 {
    let mut v = [0.0f64; 3];
    // SAFETY: getloadavg writes at most 3 doubles into the buffer we pass.
    unsafe { libc::getloadavg(v.as_mut_ptr(), 3) };
    v[0]
}

fn main() -> std::io::Result<()> {
    let args = Args::parse("fanout", USAGE, std::env::args().skip(1), SWITCHES);
    if args.has("help") {
        println!("{USAGE}");
        return Ok(());
    }
    // ---- inputs -----------------------------------------------------------
    let qpath = args.need("queries");
    let opened = match (args.str("queries-meta"), args.get::<usize>("qdim")) {
        (Some(_), Some(_)) => die("give --queries-meta or --qdim, not both"),
        (Some(meta), None) => F16Matrix::open_with_meta_file(qpath, meta),
        (None, Some(dim)) => F16Matrix::open(qpath, dim),
        (None, None) => F16Matrix::open_with_meta(qpath),
    };
    let queries = opened.unwrap_or_else(|e| die(&format!("cannot open --queries {qpath}: {e}"))).to_matrix();
    if queries.is_empty() || queries.data.iter().any(|x| !x.is_finite()) {
        die(&format!("--queries {qpath}: empty, or holds a non-finite value"));
    }
    let dir = args.need("index");
    let verify = if args.has("no-verify") { Verify::Shape } else { Verify::Full };
    let loaded = index::load(dir, &LoadOptions { verify }).unwrap_or_else(|e| die(&format!("cannot load --index {dir}: {e}")));
    let ivf = &loaded.ivf;
    if queries.dim != ivf.dim {
        die(&format!("--queries has dim {}, the index has dim {}", queries.dim, ivf.dim));
    }
    if ivf.codes.as_ref().is_none_or(|c| c.params.tier2.is_none()) {
        die("this index has no codes or no tier 2; fanout reranks with tier 2");
    }
    println!(
        "index: {dir} ({}; n={} nlist={} dim={}); queries: {qpath} ({} x {})",
        if verify == Verify::Full { "checksums verified" } else { "not verified" },
        ivf.n(),
        ivf.nlist,
        ivf.dim,
        queries.len(),
        queries.dim
    );

    // ---- configuration ----------------------------------------------------
    let pin_cpus = match args.str("pin-cpus") {
        Some(s) => fanout::parse_cpu_list(s).unwrap_or_else(|e| die(&format!("--pin-cpus: {e}"))),
        None => Vec::new(),
    };
    if !pin_cpus.is_empty() && !cfg!(target_os = "linux") {
        eprintln!("fanout: --pin-cpus is Linux-only and is ignored here (macOS uses the QoS class instead)");
    }
    let default_threads =
        if pin_cpus.is_empty() { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { pin_cpus.len() };
    let cfg = FanoutCfg {
        shards: args.or("shards", 113),
        threads: args.or("threads", default_threads),
        concurrency: args.or("concurrency", 1),
        questions: args.or("questions", 2000),
        warmup: args.or("warmup", 20),
        seed: args.or("seed", 1),
        pin_cpus: if cfg!(target_os = "linux") { pin_cpus.clone() } else { Vec::new() },
        qos: !args.has("no-qos"),
    };
    if cfg.shards == 0 || cfg.threads == 0 || cfg.concurrency == 0 || cfg.questions == 0 {
        die("--shards, --threads, --concurrency and --questions must be at least 1");
    }
    let (nprobe, kprime, k): (usize, usize, usize) = (args.or("nprobe", 220), args.or("kprime", 2000), args.or("k", 50));
    if k == 0 {
        die("--k must be at least 1");
    }
    let params = SearchParams::new(Budget::Fixed(nprobe), kprime, k);
    let searcher = Searcher::of(ivf);
    let load_before = loadavg();
    println!(
        "fanout: S={} shards, T={} threads{}, C={} in flight, {} questions + {} warm-up, nprobe {nprobe}, k' {kprime}, k {k}",
        cfg.shards,
        cfg.threads,
        if cfg.pin_cpus.is_empty() { String::new() } else { format!(" pinned to {:?}", cfg.pin_cpus) },
        cfg.concurrency,
        cfg.questions,
        cfg.warmup
    );

    // ---- run --------------------------------------------------------------
    let out = fanout::run(searcher, params, &queries, &cfg);
    let measured: Vec<&QuestionRecord> = out.records.iter().filter(|r| !r.warmup).collect();
    let field = |f: fn(&QuestionRecord) -> u64| measured.iter().map(|r| f(r)).collect::<Vec<u64>>();
    let t0 = measured.iter().map(|r| r.t_start_ns).min().unwrap_or(0);
    let t1 = measured.iter().map(|r| r.t_done_ns).max().unwrap_or(0);
    let span_s = (t1 - t0) as f64 / 1e9;
    let busy_ns: u64 = measured.iter().map(|r| r.shard_service_sum_ns).sum();
    let qps = measured.len() as f64 / span_s;
    let latency = dist_ms(field(QuestionRecord::latency_ns));
    let summary = json!({
        "kind": "fanout", "provisional": true, "git": git_sha(), "machine": machine_info(),
        "placement_ok": out.placement_ok, "loadavg_before": load_before, "loadavg_after": loadavg(),
        "config": {
            "index": {"path": dir, "fingerprint": format!("{:016x}", ivf.fingerprint), "n": ivf.n(), "verified": verify == Verify::Full},
            "queries": {"path": qpath, "rows": queries.len(), "dim": queries.dim},
            "nprobe": nprobe, "kprime": kprime, "k": k,
            "shards": cfg.shards, "threads": cfg.threads, "concurrency": cfg.concurrency,
            "questions": cfg.questions, "warmup": cfg.warmup, "seed": cfg.seed,
            "pin_cpus": pin_cpus, "qos_requested": cfg.qos,
        },
        "run": {
            "measured_questions": measured.len(), "span_secs": span_s, "elapsed_secs": out.elapsed_ns as f64 / 1e9,
            "questions_per_sec": qps, "searches_per_sec": qps * cfg.shards as f64,
            // Share of the T threads' time spent searching (the merge and the queue are the rest).
            "utilisation": busy_ns as f64 / (cfg.threads as f64 * (t1 - t0) as f64),
        },
        "ms": {
            "question_latency": latency,
            "slowest_shard_service": dist_ms(field(|r| r.slowest_shard_ns)),
            "median_shard_service": dist_ms(field(|r| r.median_shard_ns)),
            "last_shard_to_merged": dist_ms(field(|r| r.t_done_ns - r.t_last_shard_ns)),
            "core_time_per_question": dist_ms(field(|r| r.shard_service_sum_ns)),
        },
    });
    println!(
        "done: {} questions in {span_s:.2} s = {qps:.2} questions/s, utilisation {:.2}; question latency ms: {latency}",
        measured.len(),
        summary["run"]["utilisation"].as_f64().unwrap_or(0.0)
    );
    if !out.placement_ok {
        println!("WARNING: a pin or QoS request was refused");
    }

    // ---- output -----------------------------------------------------------
    if let Some(csv) = args.str("csv") {
        if let Some(d) = Path::new(csv).parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut w = BufWriter::new(std::fs::File::create(csv)?);
        writeln!(w, "question,warmup,t_start_ns,t_last_shard_ns,t_done_ns,slowest_shard_ns,median_shard_ns,shard_service_sum_ns,n_hits")?;
        for (i, r) in out.records.iter().enumerate() {
            writeln!(
                w,
                "{i},{},{},{},{},{},{},{},{}",
                r.warmup as u8,
                r.t_start_ns,
                r.t_last_shard_ns,
                r.t_done_ns,
                r.slowest_shard_ns,
                r.median_shard_ns,
                r.shard_service_sum_ns,
                r.n_hits
            )?;
        }
        w.flush()?;
        println!("wrote {csv}");
    }
    match args.str("out") {
        Some(path) => {
            if let Some(d) = Path::new(path).parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(path, serde_json::to_string_pretty(&summary)? + "\n")?;
            println!("wrote {path}");
        }
        None => println!("(no --out given: nothing written)"),
    }
    Ok(())
}
