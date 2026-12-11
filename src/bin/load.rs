//! Open-loop load generator (PLAN §4.2). The measurement logic lives in
//! `onebit::loadgen`; this file parses arguments, builds the engine, and
//! writes the records (CSV) and the run summary (JSON).
//!
//! ```text
//! # how fast can c workers go? (closed loop; sets the scale for --rho)
//! cargo run --release --bin load -- --engine null --workers 3 --saturate
//!
//! # harness tail: null engine, bursts of 8, half of saturation, 10 s
//! cargo run --release --bin load -- --engine null --null-us 100 --workers 3 \
//!     --mode burst --width 8 --rho 0.5 --duration 10 --warmup-secs 1 \
//!     --out results/load/null_w8
//!
//! # the B1 index under the same load shape
//! cargo run --release --bin load -- --engine ivf --data data/dbpedia100k --dims 256 \
//!     --nlist 100 --slack 1.2 --nprobe 16 --workers 3 --mode burst --width 8 \
//!     --rho 0.5 --duration 10 --out results/load/ivf_w8
//!
//! # the real pipeline (B4): kernel scan, 6-bit tier-2 rerank, no allocation per query
//! cargo run --release --bin load -- --engine coded --data data/dbpedia100k --dims 256 \
//!     --nlist 100 --slack 1.2 --nprobe 64 --kprime 500 --tier2-bits 6 --workers 3 \
//!     --mode burst --width 8 --rho 0.5 --duration 10 --out results/load/coded_w8
//! ```
//!
//! Options (defaults in brackets):
//!
//! ```text
//! engine    --engine null|flat|ivf|coded [null]   --null-us U [100]   --k K [50]
//!           --data DIR  --dims D|full [full]         (flat, ivf, coded: DIR/base.fvecs, DIR/queries.fvecs)
//!           --nlist N [100]  --slack S [1.2]  --nprobe P [16]     (ivf, coded)
//!           --kprime K' [500]  --tier2-bits 4|5|6|8 [4]           (coded)
//!           --eps E  [--p-min P [1]]  [--p-cap P [nlist]]         (coded: the ε-rule instead of --nprobe)
//!           --nq N [1000]                             (null: size of the dummy query set)
//! workload  --tasks-file tasks.jsonl                  ({task_id, source, rounds: [[query_idx…]…]})
//!           or synthetic: --width W [1]  --rounds R [1]   (query indices uniform at random)
//!           --mode burst|dispersed [burst]
//!           --think-ms T [0]  --think-dist fixed|exp [fixed]
//! load      --rho F   (fraction of saturation QPS; measured first unless --sat-qps X is given)
//!           or --rate QPS   (offered sub-queries per second)
//!           --duration SECS [10]  or  --tasks N
//!           --warmup-secs S [1]   --seed N [1]   --deadline-ms D [none]
//! server    --workers C [3]   --idle park|spin [park]   --no-qos   --pin BASE_CORE (Linux)
//! modes     --saturate [--sat-secs S [2]]             (closed loop: report max throughput and exit)
//! output    --out PREFIX   writes PREFIX.json, and the records to --csv PATH
//!           [results/raw/<basename of PREFIX>.csv]
//! ```
//!
//! `--rate` and `--rho` are in **sub-queries per second**. Tasks arrive at
//! that rate divided by the mean number of sub-queries per task.

use onebit::budget::Budget;
use onebit::engine::{CodedEngine, Engine, FlatEngine, IvfEngine, NullEngine};
use onebit::io::{self, Matrix};
use onebit::ivf::{Ivf, IvfParams};
use onebit::loadgen::{self, Idle, Mode, Plan, PlanCfg, Record, RunCfg, Saturation, Think};
use onebit::search::{CodeParams, SearchParams, Searcher};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Flags that take no value.
const SWITCHES: &[&str] = &["saturate", "no-qos", "help"];

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> Self {
        let mut map = HashMap::new();
        let mut it = std::env::args().skip(1);
        while let Some(a) = it.next() {
            let Some(name) = a.strip_prefix("--") else { die(&format!("unexpected argument '{a}'")) };
            if SWITCHES.contains(&name) {
                map.insert(name.to_string(), "true".to_string());
            } else {
                let v = it.next().unwrap_or_else(|| die(&format!("--{name} needs a value")));
                map.insert(name.to_string(), v);
            }
        }
        Self(map)
    }

    fn has(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }

    fn str(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(String::as_str)
    }

    fn get<T: std::str::FromStr>(&self, k: &str) -> Option<T> {
        self.str(k).map(|s| s.parse().unwrap_or_else(|_| die(&format!("--{k}: cannot parse '{s}'"))))
    }

    fn or<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.get(k).unwrap_or(default)
    }
}

fn die(msg: &str) -> ! {
    eprintln!("load: {msg}\n(see the header of src/bin/load.rs for usage)");
    std::process::exit(2);
}

/// Short git SHA with `-dirty` when tracked files have uncommitted edits.
/// (Same rule as the bench binary, which this milestone must not edit.)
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
            let dirty = run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{sha}-dirty") } else { sha }
        }
        _ => "unknown".to_string(),
    }
}

fn command_output(cmd: &str, args: &[&str]) -> Option<String> {
    let o = std::process::Command::new(cmd).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// 1-, 5- and 15-minute load averages: how busy the machine was. A run taken
/// with a load average well above the worker count is not a clean measurement.
fn loadavg() -> [f64; 3] {
    let mut v = [0.0f64; 3];
    // SAFETY: getloadavg writes at most 3 doubles into the buffer we pass.
    unsafe { libc::getloadavg(v.as_mut_ptr(), 3) };
    v
}

fn machine_info() -> Value {
    let cpu = if cfg!(target_os = "macos") {
        command_output("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
            s.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).map(|m| m.trim().to_string())
        })
    };
    let perf_cores =
        command_output("sysctl", &["-n", "hw.perflevel0.physicalcpu"]).and_then(|s| s.parse::<u32>().ok());
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu": cpu,
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).ok(),
        "performance_cores": perf_cores,
    })
}

/// Nearest-rank percentile of a sorted slice (same rule as `metrics::percentile`).
fn pct(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn dist_us(mut v: Vec<u64>) -> Value {
    v.sort_unstable();
    let us = |ns: u64| (ns as f64 / 1e3 * 10.0).round() / 10.0;
    let mean = if v.is_empty() { 0.0 } else { v.iter().sum::<u64>() as f64 / v.len() as f64 };
    json!({
        "mean": (mean / 1e3 * 10.0).round() / 10.0,
        "p50": us(pct(&v, 50.0)), "p99": us(pct(&v, 99.0)), "p99_9": us(pct(&v, 99.9)),
        "max": us(v.last().copied().unwrap_or(0)),
    })
}

fn saturation_json(s: &Saturation) -> Value {
    json!({
        "measured": true, "workers": s.workers, "secs": s.secs, "queries": s.queries,
        "qps": s.qps, "mean_service_us": s.mean_service_ns / 1e3,
    })
}

/// FNV-1a over the canonical config text: two runs with the same hash were
/// asked to do the same thing (the A/A check in the analysis relies on it).
fn config_hash(config: &Value) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in config.to_string().bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn write_json(path: &Path, v: &Value) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(v)? + "\n")
}

/// Everything after the engine exists. Generic so each engine is
/// monomorphised: no dynamic dispatch in the timed path.
fn drive<E: Engine>(engine: &E, queries: &Matrix, args: &Args) -> std::io::Result<()> {
    let workers: usize = args.or("workers", 3);
    let cfg = RunCfg {
        workers,
        k: args.or("k", 50),
        warmup_ns: (args.or("warmup-secs", 1.0f64) * 1e9) as u64,
        deadline_ns: args.get::<f64>("deadline-ms").map(|ms| (ms * 1e6) as u64),
        idle: match args.str("idle").unwrap_or("park") {
            "park" => Idle::Park,
            "spin" => Idle::Spin,
            other => die(&format!("--idle must be park or spin, got '{other}'")),
        },
        qos: !args.has("no-qos"),
        pin_base: args.get("pin"),
    };
    if cfg.pin_base.is_some() && !cfg!(target_os = "linux") {
        eprintln!("load: --pin is Linux-only and is ignored here (macOS uses the QoS class instead)");
    }
    let out_prefix = args.str("out").map(PathBuf::from);
    let sat_secs: f64 = args.or("sat-secs", 2.0);
    let load_before = loadavg();
    println!("engine={} workers={workers} loadavg={:.1}", engine.describe(), load_before[0]);

    // ---- saturation -------------------------------------------------------
    if args.has("saturate") {
        let s = loadgen::saturate(engine, queries, &cfg, Duration::from_secs_f64(sat_secs));
        println!(
            "saturation: {:.0} QPS with {workers} workers ({:.0} QPS/worker), mean service {:.1} us, {} queries in {:.2} s",
            s.qps, s.qps / workers as f64, s.mean_service_ns / 1e3, s.queries, s.secs
        );
        if let Some(prefix) = &out_prefix {
            let path = prefix.with_extension("json");
            write_json(
                &path,
                &json!({
                    "kind": "saturation", "provisional": true, "git": git_sha(),
                    "engine": engine.describe(), "k": cfg.k, "qos_requested": cfg.qos,
                    "machine": machine_info(), "loadavg_before": load_before, "loadavg_after": loadavg(),
                    "saturation": saturation_json(&s),
                }),
            )?;
            println!("wrote {}", path.display());
        }
        return Ok(());
    }

    // ---- offered load -----------------------------------------------------
    let (query_rate, rho, sat) = match (args.get::<f64>("rho"), args.get::<f64>("rate")) {
        (Some(_), Some(_)) => die("give --rho or --rate, not both"),
        (None, None) => die("give --rho F or --rate QPS (or --saturate)"),
        (None, Some(rate)) => (rate, None, Value::Null),
        (Some(rho), None) => {
            let (qps, sat) = match args.get::<f64>("sat-qps") {
                Some(qps) => (qps, json!({"measured": false, "qps": qps})),
                None => {
                    let s = loadgen::saturate(engine, queries, &cfg, Duration::from_secs_f64(sat_secs));
                    println!("saturation: {:.0} QPS, mean service {:.1} us", s.qps, s.mean_service_ns / 1e3);
                    (s.qps, saturation_json(&s))
                }
            };
            (rho * qps, Some(rho), sat)
        }
    };
    if query_rate <= 0.0 || !query_rate.is_finite() {
        die("offered rate must be positive");
    }

    // ---- workload ---------------------------------------------------------
    let mode = match args.str("mode").unwrap_or("burst") {
        "burst" => Mode::Burst,
        "dispersed" => Mode::Dispersed,
        other => die(&format!("--mode must be burst or dispersed, got '{other}'")),
    };
    let seed: u64 = args.or("seed", 1);
    let duration: f64 = args.or("duration", 10.0);
    let think_ns = (args.or("think-ms", 0.0f64) * 1e6) as u64;
    let think = match args.str("think-dist").unwrap_or("fixed") {
        "fixed" => Think::Fixed(think_ns),
        "exp" => Think::Exp(think_ns),
        other => die(&format!("--think-dist must be fixed or exp, got '{other}'")),
    };
    let (width, rounds): (usize, usize) = (args.or("width", 1), args.or("rounds", 1));
    let (tasks, n_tasks, workload) = match args.str("tasks-file") {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            let tasks = loadgen::parse_tasks_jsonl(&text, queries.len()).unwrap_or_else(|e| die(&e));
            let n = args.get("tasks").unwrap_or_else(|| loadgen::tasks_for_duration(&tasks, query_rate, duration));
            let desc = json!({"source": "file", "path": path, "distinct_tasks": tasks.len()});
            (tasks, n, desc)
        }
        None => {
            if width == 0 || rounds == 0 {
                die("--width and --rounds must be at least 1");
            }
            let per_task = (width * rounds) as f64;
            let n = args.get("tasks").unwrap_or_else(|| ((query_rate * duration / per_task).round() as usize).max(1));
            let tasks = loadgen::synthetic_tasks(n, rounds, width, queries.len(), seed);
            (tasks, n, json!({"source": "synthetic", "width": width, "rounds": rounds}))
        }
    };
    let plan = Plan::build(&tasks, &PlanCfg { mode, query_rate, n_tasks, think, seed });

    // Everything that defines the experiment (and nothing that is measured).
    let config = json!({
        "engine": engine.describe(), "k": cfg.k, "workers": workers, "mode": mode.as_str(),
        "workload": workload, "n_tasks": n_tasks, "n_queries": plan.n_queries(),
        "rho": rho, "query_rate_qps": query_rate, "seed": seed,
        "think_ms": think_ns as f64 / 1e6, "think_dist": args.str("think-dist").unwrap_or("fixed"),
        "warmup_secs": cfg.warmup_ns as f64 / 1e9,
        "deadline_ms": cfg.deadline_ns.map(|d| d as f64 / 1e6),
        "idle": args.str("idle").unwrap_or("park"), "qos_requested": cfg.qos, "pin_base": cfg.pin_base,
    });
    println!(
        "plan: mode={} tasks={n_tasks} sub-queries={} offered={query_rate:.0} QPS{} seed={seed}",
        mode.as_str(),
        plan.n_queries(),
        rho.map_or(String::new(), |r| format!(" (rho={r})"))
    );

    // ---- run --------------------------------------------------------------
    let out = loadgen::run(engine, queries, &plan, &cfg);
    let load_after = loadavg();

    let measured: Vec<&Record> = out.records.iter().filter(|r| !r.warmup).collect();
    let field = |f: fn(&Record) -> u64| measured.iter().map(|r| f(r)).collect::<Vec<u64>>();
    let response = dist_us(field(|r| r.t_done_ns - r.t_intended_ns));
    let wait = dist_us(field(|r| r.t_dequeue_ns - r.t_intended_ns));
    let service = dist_us(field(|r| r.t_done_ns - r.t_dequeue_ns));
    let lag = dist_us(field(|r| r.t_enqueue_ns - r.t_intended_ns));
    let busy_ns: u64 = out.records.iter().map(|r| r.t_done_ns - r.t_dequeue_ns).sum();
    let elapsed_s = out.elapsed_ns as f64 / 1e9;
    let utilisation = busy_ns as f64 / (out.elapsed_ns as f64 * workers as f64);
    let dropped = out.records.iter().filter(|r| r.dropped).count();
    println!(
        "done: {:.2} s, {:.0} QPS completed, utilisation {:.2}, {} measured / {} warm-up, {dropped} dropped",
        elapsed_s,
        out.records.len() as f64 / elapsed_s,
        utilisation,
        measured.len(),
        out.records.len() - measured.len()
    );
    println!("  response us: {response}\n  wait     us: {wait}\n  service  us: {service}\n  gen lag  us: {lag}");
    println!("  (quick look only; scripts/analyze_load.py computes rounds, tasks, CIs and the simulation)");
    if load_after[0] > workers as f64 + 1.0 {
        println!("  WARNING: load average {:.1} — the machine was busy; treat latencies as provisional", load_after[0]);
    }

    // ---- output -----------------------------------------------------------
    let Some(prefix) = out_prefix else {
        println!("(no --out given: nothing written)");
        return Ok(());
    };
    let name = prefix.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "run".into());
    let csv_path = args.str("csv").map(PathBuf::from).unwrap_or_else(|| Path::new("results/raw").join(format!("{name}.csv")));
    if let Some(dir) = csv_path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut w = BufWriter::new(std::fs::File::create(&csv_path)?);
    loadgen::write_csv(&mut w, &plan, &tasks, &out.records)?;
    w.flush()?;

    let json_path = prefix.with_extension("json");
    let summary = json!({
        "kind": "load", "name": name, "provisional": true,
        "git": git_sha(), "config_hash": config_hash(&config), "config": config,
        "csv": csv_path.to_string_lossy(),
        "machine": machine_info(),
        "placement_ok": out.placement_ok,
        "loadavg_before": load_before, "loadavg_after": load_after,
        "saturation": sat,
        "run": {
            "elapsed_secs": elapsed_s,
            "completed_qps": out.records.len() as f64 / elapsed_s,
            "utilisation": utilisation,
            "records": out.records.len(), "measured_records": measured.len(), "dropped": dropped,
            "queue_capacity_before_after": [out.queue_capacity.0, out.queue_capacity.1],
        },
        "quick_us": { "response": response, "wait": wait, "service": service, "generator_lag": lag },
    });
    write_json(&json_path, &summary)?;
    println!("wrote {} and {}", json_path.display(), csv_path.display());
    Ok(())
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    if args.has("help") {
        println!("see the header of src/bin/load.rs (or docs/eval.md) for usage");
        return Ok(());
    }
    let engine = args.str("engine").unwrap_or("null");
    if engine == "null" {
        let service = Duration::from_micros(args.or("null-us", 100));
        // The null engine ignores vectors; it only needs rows to index.
        let queries = Matrix::new(1, vec![0.0; args.or("nq", 1000usize).max(1)]);
        return drive(&NullEngine::new(service), &queries, &args);
    }

    let dir = PathBuf::from(args.str("data").unwrap_or_else(|| die("--data DIR is required for flat, ivf and coded")));
    let mut base = io::read_fvecs(dir.join("base.fvecs"))?;
    let mut queries = io::read_fvecs(dir.join("queries.fvecs"))?;
    // Matryoshka truncation, same convention as the bench binary.
    if let Some(d) = args.str("dims").filter(|&d| d != "full") {
        let d: usize = d.parse().unwrap_or_else(|_| die("--dims must be an integer or 'full'"));
        if d != base.dim {
            base = base.truncate_dims(d, true);
            queries = queries.truncate_dims(d, true);
        }
    }
    match engine {
        "flat" => drive(&FlatEngine { base: &base }, &queries, &args),
        "ivf" => {
            let params = IvfParams::new(args.or("nlist", 100), args.or("slack", 1.2f64));
            let ivf = Ivf::build(&base, &params).unwrap_or_else(|e| die(&format!("ivf build failed: {e}")));
            drive(&IvfEngine { ivf: &ivf, nprobe: args.or("nprobe", 16) }, &queries, &args)
        }
        "coded" => {
            let nlist: usize = args.or("nlist", 100);
            let code_params = CodeParams { tier2_bits: args.or("tier2-bits", 4u8), ..CodeParams::default() };
            // The coded path never reads the f32 rows: do not keep a copy.
            let params =
                IvfParams { store_rows: false, codes: Some(code_params), ..IvfParams::new(nlist, args.or("slack", 1.2f64)) };
            let ivf = Ivf::build(&base, &params).unwrap_or_else(|e| die(&format!("ivf build failed: {e}")));
            let budget = match args.str("eps") {
                Some(eps) => Budget::Epsilon {
                    eps: eps.parse().unwrap_or_else(|_| die("--eps must be a number")),
                    p_min: args.or("p-min", 1),
                    p_cap: args.or("p-cap", nlist),
                },
                None => Budget::Fixed(args.or("nprobe", 16)),
            };
            let params = SearchParams::new(budget, args.or("kprime", 500), args.or("k", 50));
            drive(&CodedEngine { searcher: Searcher::of(&ivf), params }, &queries, &args)
        }
        other => die(&format!("unknown engine '{other}' (null, flat, ivf, coded)")),
    }
}
