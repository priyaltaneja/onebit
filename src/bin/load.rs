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
//!
//! # a saved index (build-index), f16 queries, a real agent trace with its own think times
//! cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
//!     --queries data/workloads/drg/queries.256.f16 --queries-meta data/workloads/drg/queries.meta.json \
//!     --tasks-file data/workloads/drg/tasks.jsonl --think-scale 0.001 \
//!     --nprobe 32 --kprime 500 --workers 3 --rho 0.5 --duration 10 --out results/load/drg
//! ```
//!
//! Options (defaults in brackets):
//!
//! ```text
//! engine    --engine null|flat|ivf|coded|batched [null]   --null-us U [100]   --k K [50]
//!           (batched: the coded pipeline with the burst-batched scan of T4; same flags as coded,
//!            same results. It shares a scan only among sub-queries handed to it together: --group)
//!           --max-union-lists N [none]                (batched: cap on the distinct lists of one shared scan)
//!           --data DIR  --dims D|full [full]         (flat, ivf, coded: DIR/base.fvecs, DIR/queries.fvecs)
//!           --index DIR  [--no-verify]                (coded: load a saved index instead of building
//!                                                      one from --data; needs --queries. --no-verify
//!                                                      maps it without reading it: a cold start)
//! queries   --queries FILE.f16                        (raw f16 query matrix, replaces DIR/queries.fvecs;
//!                                                      any engine. Shape from the sidecar:)
//!           --queries-meta META.json [meta.json next to FILE]   or   --qdim D
//!           --nlist N [100]  --slack S [1.2]  --nprobe P [16]     (ivf, coded)
//!           --kprime K' [500]  --tier2-bits 4|5|6|8 [4]           (coded)
//!           --eps E  [--p-min P [1]]  [--p-cap P [nlist]]         (coded: the ε-rule instead of --nprobe)
//!           --nq N [1000]                             (null: size of the dummy query set)
//! workload  --tasks-file tasks.jsonl                  ({task_id, source, rounds: [[query_idx…]…]})
//!           or synthetic: --width W [1]  --rounds R [1]   (query indices uniform at random)
//!           --mode burst|dispersed [burst]
//!           --think-ms T [0]  --think-dist fixed|exp [fixed]
//!           --think-scale F [1]  --ignore-think-ms    (tasks with a `think_ms` array use it, times F,
//!                                                      instead of --think-ms; --ignore-think-ms
//!                                                      drops the recorded gaps)
//! load      --rho F   (fraction of saturation QPS; measured first unless --sat-qps X is given)
//!           or --rate QPS   (offered sub-queries per second)
//!           --duration SECS [10]  or  --tasks N
//!           --warmup-secs S [1]   --seed N [1]   --deadline-ms D [none]
//! server    --workers C [3]   --idle park|spin [park]   --no-qos   --pin BASE_CORE (Linux)
//! policy    --sched fifo|round-srpt|edf [fifo]        (T1. round-srpt: the round with the fewest unserved
//!                                                      sub-queries first; edf: earliest round deadline
//!                                                      first, needs --deadline-ms)
//!           --srpt-age-ms A|inf [10]                  (round-srpt: each unserved sub-query counts as A ms
//!                                                      of later release, which bounds waiting; inf = pure)
//!           --admit none|shed-round [none]            (shed-round: at release, reject the whole round if
//!                                                      (queued + w) x EWMA(service) / C > --deadline-ms;
//!                                                      burst mode only)
//!           --service-est-ms S                        (shed-round: service estimate before the first
//!                                                      completion [the saturation run's mean, if measured])
//!           --serve-late                              (with --deadline-ms: do not drop sub-queries that are
//!                                                      dequeued past the deadline; it then only orders
//!                                                      and admits)
//!           --group G [1]                             (T4, grouped dequeue: a free worker takes the next
//!                                                      sub-query and up to G-1 more queued sub-queries of
//!                                                      the same round, and answers them in one call. Never
//!                                                      waits for one to arrive. Burst mode only. 1 = off)
//!           --group balanced [--group-cap G [4]]      (the balanced split: the group is sized from the
//!                                                      round at the dequeue. A round of w is cut into
//!                                                      min(workers, w) near-equal consecutive parts,
//!                                                      largest first (3 workers: 2+1+1 for w 4, 3+3+2 for
//!                                                      w 8), and a free worker takes the round's queued
//!                                                      sub-queries up to the next part boundary. No worker
//!                                                      idles while a round has work, no group is longer
//!                                                      than FIFO's ceil(w/workers) waves, nothing waits.
//!                                                      G caps a group; round scope only)
//!           --group-scope round|queue [round]         (with --group: `queue` fills the group with the next
//!                                                      queued sub-queries of ANY round, in the discipline's
//!                                                      order: the picked round's first, then the next
//!                                                      round's. Still never waits. A separately labelled
//!                                                      variant; `round` is the T4 baseline)
//! modes     --saturate [--sat-secs S [2]]             (closed loop: report max throughput and exit)
//! output    --out PREFIX   writes PREFIX.json, and the records to --csv PATH
//!           [results/raw/<basename of PREFIX>.csv]
//! ```
//!
//! `--rate` and `--rho` are in **sub-queries per second**. Tasks arrive at
//! that rate divided by the mean number of sub-queries per task.
//!
//! Saturation (`--saturate`, and the run `--rho` measures first) is always
//! closed-loop over **single** queries, whatever `--group` and the engine:
//! rho is a fraction of the unbatched capacity, so a batched arm and its
//! unbatched control given the same `--rho --sat-qps` are offered the same
//! rate.

use onebit::budget::Budget;
use onebit::engine::{BatchedEngine, CodedEngine, Engine, FlatEngine, IvfEngine, NullEngine};
use onebit::index::{self, LoadOptions, Verify};
use onebit::io::{self, F16Matrix, Matrix};
use onebit::ivf::{Ivf, IvfParams};
use onebit::loadgen::{self, Admit, GroupScope, GroupSplit, Idle, Mode, Plan, PlanCfg, Record, RunCfg, Saturation, Sched, Think};
use onebit::search::{CodeParams, SearchParams, Searcher};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Flags that take no value.
const SWITCHES: &[&str] = &["saturate", "no-qos", "help", "no-verify", "ignore-think-ms", "serve-late"];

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
///
/// `setup` describes inputs the engine's own description does not cover (a
/// loaded index, an f16 query file); it goes into the config, and so into
/// the config hash, only when present.
fn drive<E: Engine>(engine: &E, queries: &Matrix, args: &Args, setup: &Value) -> std::io::Result<()> {
    let workers: usize = args.or("workers", 3);
    let sched = match args.str("sched").unwrap_or("fifo") {
        "fifo" => Sched::Fifo,
        "round-srpt" => Sched::RoundSrpt,
        "edf" => Sched::Edf,
        other => die(&format!("--sched must be fifo, round-srpt or edf, got '{other}'")),
    };
    let admit = match args.str("admit").unwrap_or("none") {
        "none" => Admit::None,
        "shed-round" => Admit::ShedRound,
        other => die(&format!("--admit must be none or shed-round, got '{other}'")),
    };
    let srpt_age_ns = match args.str("srpt-age-ms") {
        None => loadgen::SRPT_DEFAULT_AGE_NS,
        Some("inf") => loadgen::SRPT_PURE_AGE_NS,
        Some(a) => match a.parse::<f64>() {
            Ok(ms) if ms.is_finite() && ms >= 0.0 => ((ms * 1e6) as u64).min(loadgen::SRPT_PURE_AGE_NS),
            _ => die("--srpt-age-ms must be a non-negative number of milliseconds or 'inf'"),
        },
    };
    if (sched == Sched::Edf || admit != Admit::None) && !args.has("deadline-ms") {
        die("--sched edf and --admit shed-round need --deadline-ms");
    }
    if args.has("srpt-age-ms") && sched != Sched::RoundSrpt {
        die("--srpt-age-ms is for --sched round-srpt");
    }
    if args.has("service-est-ms") && admit == Admit::None {
        die("--service-est-ms is for --admit shed-round");
    }
    if args.has("serve-late") && !args.has("deadline-ms") {
        die("--serve-late is for --deadline-ms");
    }
    let (group, group_split) = group_size(args);
    let group_scope = match args.str("group-scope").unwrap_or("round") {
        "round" => GroupScope::Round,
        "queue" if group_split == GroupSplit::Balanced => die("--group balanced cuts one round: it is for --group-scope round"),
        "queue" if group > 1 => GroupScope::Queue,
        "queue" => die("--group-scope queue is for --group G with G > 1"),
        other => die(&format!("--group-scope must be round or queue, got '{other}'")),
    };
    let mut cfg = RunCfg {
        workers,
        k: args.or("k", 50),
        warmup_ns: (args.or("warmup-secs", 1.0f64) * 1e9) as u64,
        deadline_ns: args.get::<f64>("deadline-ms").map(|ms| (ms * 1e6) as u64),
        serve_late: args.has("serve-late"),
        sched,
        srpt_age_ns,
        admit,
        service_init_ns: (args.or("service-est-ms", 0.0f64) * 1e6) as u64,
        group,
        group_scope,
        group_split,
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
                    if admit != Admit::None && !args.has("service-est-ms") {
                        cfg.service_init_ns = s.mean_service_ns as u64;
                    }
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
            let mut tasks = loadgen::parse_tasks_jsonl(&text, queries.len()).unwrap_or_else(|e| die(&e));
            let n = args.get("tasks").unwrap_or_else(|| loadgen::tasks_for_duration(&tasks, query_rate, duration));
            let mut desc = json!({"source": "file", "path": path, "distinct_tasks": tasks.len()});
            // Recorded think times (`think_ms` per round) replace --think-ms
            // for the tasks that have them, after time compression.
            let recorded = tasks.iter().filter(|t| t.think_ns.is_some()).count();
            let think_scale: f64 = args.or("think-scale", 1.0);
            if !(think_scale.is_finite() && think_scale >= 0.0) {
                die("--think-scale must be a non-negative number");
            }
            if args.has("ignore-think-ms") {
                loadgen::clear_think(&mut tasks);
                if recorded > 0 {
                    println!("think: ignoring the think_ms of {recorded} tasks (--ignore-think-ms); using --think-ms");
                    desc["think"] = json!({"source": "flag", "ignored_recorded_tasks": recorded});
                }
            } else if recorded > 0 {
                loadgen::scale_think(&mut tasks, think_scale);
                let gaps: Vec<u64> =
                    tasks.iter().filter_map(|t| t.think_ns.as_ref()).flat_map(|t| t[1..].iter().copied()).collect();
                let mean_ms = gaps.iter().sum::<u64>() as f64 / gaps.len().max(1) as f64 / 1e6;
                println!(
                    "think: think_ms from the file for {recorded} of {} tasks, x{think_scale} (mean gap {mean_ms:.3} ms after scaling){}",
                    tasks.len(),
                    if recorded < tasks.len() { "; the rest use --think-ms" } else { "" }
                );
                if mode == Mode::Dispersed {
                    println!("think: note that dispersed mode has no round chaining; gaps only enter the task latency");
                }
                desc["think"] = json!({"source": "file", "tasks_with_think_ms": recorded, "scale": think_scale});
            } else if args.has("think-scale") {
                die("--think-scale was given, but the tasks file has no think_ms");
            }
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
    if admit != Admit::None && mode != Mode::Burst {
        die("--admit shed-round rejects whole rounds and needs --mode burst");
    }
    if group > 1 && mode != Mode::Burst {
        die("--group takes sub-queries of one round together and needs --mode burst");
    }
    let cfg = cfg;

    // Everything that defines the experiment (and nothing that is measured).
    let mut config = json!({
        "engine": engine.describe(), "k": cfg.k, "workers": workers, "mode": mode.as_str(),
        "workload": workload, "n_tasks": n_tasks, "n_queries": plan.n_queries(),
        "rho": rho, "query_rate_qps": query_rate, "seed": seed,
        "think_ms": think_ns as f64 / 1e6, "think_dist": args.str("think-dist").unwrap_or("fixed"),
        "warmup_secs": cfg.warmup_ns as f64 / 1e9,
        "deadline_ms": cfg.deadline_ns.map(|d| d as f64 / 1e6),
        "idle": args.str("idle").unwrap_or("park"), "qos_requested": cfg.qos, "pin_base": cfg.pin_base,
    });
    for (key, value) in setup.as_object().into_iter().flatten() {
        config[key.as_str()] = value.clone();
    }
    // The server policy enters the config (and its hash) only when it is not
    // the baseline, so a FIFO run hashes as it did before T1.
    if sched != Sched::Fifo {
        config["sched"] = json!(sched.as_str());
    }
    if sched == Sched::RoundSrpt {
        config["srpt_age_ms"] =
            if srpt_age_ns >= loadgen::SRPT_PURE_AGE_NS { json!("inf") } else { json!(srpt_age_ns as f64 / 1e6) };
    }
    if admit != Admit::None {
        config["admit"] = json!(admit.as_str());
        // The estimate before the first completion; a measured one (the
        // in-process saturation run) differs from run to run and stays out.
        if args.has("service-est-ms") {
            config["service_est_ms"] = json!(cfg.service_init_ns as f64 / 1e6);
        }
    }
    if cfg.serve_late {
        config["serve_late"] = json!(true);
    }
    // Like the policy keys: only when it is not the baseline, so a run
    // without --group hashes as it did before T4.
    if group > 1 {
        config["group"] = json!(group);
    }
    // And the scope only when it is not the default: a `--group G` run
    // hashes as it did before cross-round groups existed.
    if group_scope != GroupScope::Round {
        config["group_scope"] = json!(group_scope.as_str());
    }
    // And the split only when it is not the fixed size: `group` is then the
    // cap, and a `--group G` run hashes as it did before the balanced split.
    if group_split != GroupSplit::Fixed {
        config["group_split"] = json!(group_split.as_str());
    }
    println!(
        "plan: mode={} tasks={n_tasks} sub-queries={} offered={query_rate:.0} QPS{} seed={seed} sched={} admit={} group={group}{}",
        mode.as_str(),
        plan.n_queries(),
        rho.map_or(String::new(), |r| format!(" (rho={r})")),
        sched.as_str(),
        admit.as_str(),
        if group_split == GroupSplit::Balanced { " (cap; balanced split)" } else { "" }
    );

    // ---- run --------------------------------------------------------------
    let out = loadgen::run(engine, queries, &plan, &cfg);
    let load_after = loadavg();

    // Shed rounds were never served: they are counted, not timed.
    let measured: Vec<&Record> = out.records.iter().filter(|r| !r.warmup && !r.shed).collect();
    let shed_queries = out.records.iter().filter(|r| r.shed).count();
    let field = |f: fn(&Record) -> u64| measured.iter().map(|r| f(r)).collect::<Vec<u64>>();
    let response = dist_us(field(|r| r.t_done_ns - r.t_intended_ns));
    let wait = dist_us(field(|r| r.t_dequeue_ns - r.t_intended_ns));
    let service = dist_us(field(|r| r.t_done_ns - r.t_dequeue_ns));
    let lag = dist_us(field(|r| r.t_enqueue_ns - r.t_intended_ns));
    // A group's service time is on each of its members: count it once.
    let busy_ns: u64 = out.records.iter().map(|r| (r.t_done_ns - r.t_dequeue_ns) / r.group.max(1) as u64).sum();
    // Groups served (each member carries 1/size of one), and what they shared.
    let served: Vec<&Record> = out.records.iter().filter(|r| !r.shed && !r.dropped).collect();
    let n_groups = served.iter().map(|r| 1.0 / r.group.max(1) as f64).sum::<f64>();
    let list_scans: u64 = served.iter().map(|r| r.work.lists_probed as u64).sum();
    let list_loads = served.iter().map(|r| r.group_list_loads as f64 / r.group.max(1) as f64).sum::<f64>();
    let mean_group = if n_groups > 0.0 { served.len() as f64 / n_groups } else { 0.0 };
    // Groups whose members come from more than one round (only possible
    // with --group-scope queue). A group is its worker and dequeue instant.
    let cross_round_groups = {
        let mut rounds_of: std::collections::HashMap<(u32, u64), (u32, bool)> = std::collections::HashMap::new();
        for (i, r) in out.records.iter().enumerate().filter(|(_, r)| !r.shed && !r.dropped && r.group > 1) {
            let round = plan.queries[i].round_gid;
            let e = rounds_of.entry((r.worker, r.t_dequeue_ns)).or_insert((round, false));
            e.1 |= e.0 != round;
        }
        rounds_of.values().filter(|e| e.1).count()
    };
    let shared = if list_scans > 0 { 1.0 - list_loads / list_scans as f64 } else { 0.0 };
    let elapsed_s = out.elapsed_ns as f64 / 1e9;
    let utilisation = busy_ns as f64 / (out.elapsed_ns as f64 * workers as f64);
    let dropped = out.records.iter().filter(|r| r.dropped).count();
    println!(
        "done: {:.2} s, {:.0} QPS completed, utilisation {:.2}, {} measured / {} warm-up, {dropped} dropped",
        elapsed_s,
        out.records.len() as f64 / elapsed_s,
        utilisation,
        measured.len(),
        out.records.iter().filter(|r| r.warmup).count()
    );
    if admit != Admit::None {
        println!(
            "  shed: {} of {} rounds ({:.2}%), {shed_queries} sub-queries; times below are of admitted sub-queries; service EWMA at the end {:.1} us",
            out.shed_rounds,
            plan.rounds.len(),
            100.0 * out.shed_rounds as f64 / plan.rounds.len() as f64,
            out.ewma_service_ns as f64 / 1e3
        );
    }
    if group > 1 {
        println!(
            "  groups: {:.0} of mean size {mean_group:.2} (--group {}, scope {}; {cross_round_groups} span more than one round); \
             shared-scan fraction realised {shared:.3}; 'service' below is the group's, on each member{}",
            n_groups,
            if group_split == GroupSplit::Balanced { format!("balanced, cap {group}") } else { group.to_string() },
            group_scope.as_str(),
            if out.group_buffers_grew { "; WARNING: a group buffer grew (allocation in the timed path)" } else { "" }
        );
    }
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
            "rounds": plan.rounds.len(), "shed_rounds": out.shed_rounds, "shed_records": shed_queries,
            "service_init_us": cfg.service_init_ns as f64 / 1e3, "service_ewma_end_us": out.ewma_service_ns as f64 / 1e3,
            "queue_capacity_before_after": [out.queue_capacity.0, out.queue_capacity.1],
            "group": group, "groups": n_groups.round() as u64, "mean_group_size": mean_group,
            "shared_scan_fraction": shared, "group_buffers_grew": out.group_buffers_grew,
            "group_scope": group_scope.as_str(), "cross_round_groups": cross_round_groups,
            "group_split": group_split.as_str(),
        },
        "quick_us": { "response": response, "wait": wait, "service": service, "generator_lag": lag },
    });
    write_json(&json_path, &summary)?;
    println!("wrote {} and {}", json_path.display(), csv_path.display());
    Ok(())
}

/// `--group G`: sub-queries of one round a worker takes at once (T4), or
/// `--group balanced [--group-cap G]`: the balanced split with at most `G`
/// per group. Returns the size (the cap, for the split) and the rule.
fn group_size(args: &Args) -> (usize, GroupSplit) {
    if args.str("group") == Some("balanced") {
        return match args.or("group-cap", loadgen::BALANCED_DEFAULT_CAP) {
            0 | 1 => die("--group-cap must be at least 2 (a cap of 1 is no grouping: leave --group out)"),
            cap => (cap, GroupSplit::Balanced),
        };
    }
    if args.has("group-cap") {
        die("--group-cap is for --group balanced");
    }
    match args.or("group", 1usize) {
        0 => die("--group must be at least 1"),
        g => (g, GroupSplit::Fixed),
    }
}

/// `--engine batched`: the coded engine's searcher and parameters with the
/// burst-batched scan. Its round scratch is sized for the widest group a
/// worker can be handed, which is `--group`.
fn batched<'a>(searcher: Searcher<'a>, params: SearchParams<'a>, args: &Args) -> BatchedEngine<'a> {
    let max_union_lists = match args.get::<usize>("max-union-lists") {
        Some(0) => die("--max-union-lists must be at least 1"),
        Some(n) => n,
        None => usize::MAX,
    };
    BatchedEngine { searcher, params, max_w: group_size(args).0, max_union_lists }
}

/// The f16 query file named by `--queries`, converted to f32 in memory
/// (query sets are a few MB to a few hundred MB), and its description for
/// the run config. `None` without the flag.
fn f16_queries(args: &Args) -> Option<(Matrix, Value)> {
    let path = args.str("queries")?;
    let opened = match (args.str("queries-meta"), args.get::<usize>("qdim")) {
        (Some(_), Some(_)) => die("give --queries-meta or --qdim, not both"),
        (Some(meta), None) => F16Matrix::open_with_meta_file(path, meta),
        (None, Some(dim)) => F16Matrix::open(path, dim),
        (None, None) => F16Matrix::open_with_meta(path),
    };
    let queries = opened.unwrap_or_else(|e| die(&format!("cannot open --queries {path}: {e}"))).to_matrix();
    if let Some(i) = queries.data.iter().position(|x| !x.is_finite()) {
        die(&format!("--queries {path}: row {} holds a non-finite value", i / queries.dim));
    }
    println!("queries: {path} ({} x {} f16)", queries.len(), queries.dim);
    let desc = json!({"path": path, "rows": queries.len(), "dim": queries.dim});
    Some((queries, desc))
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    if args.has("help") {
        println!("see the header of src/bin/load.rs (or docs/eval.md) for usage");
        return Ok(());
    }
    let engine = args.str("engine").unwrap_or("null");
    let f16 = f16_queries(&args);
    let mut setup = json!({});
    if let Some((_, desc)) = &f16 {
        setup["queries"] = desc.clone();
    }
    if args.has("index") && !matches!(engine, "coded" | "batched") {
        die("--index is for --engine coded or batched");
    }
    if args.has("max-union-lists") && engine != "batched" {
        die("--max-union-lists is for --engine batched");
    }
    if engine == "null" {
        let service = Duration::from_micros(args.or("null-us", 100));
        // The null engine ignores vectors; it only needs rows to index: the
        // real query file's if one was given, else --nq dummy rows.
        let queries = match f16 {
            Some((queries, _)) => queries,
            None => Matrix::new(1, vec![0.0; args.or("nq", 1000usize).max(1)]),
        };
        return drive(&NullEngine::new(service), &queries, &args, &setup);
    }

    let coded_params = |nlist: usize| {
        let budget = match args.str("eps") {
            Some(eps) => Budget::Epsilon {
                eps: eps.parse().unwrap_or_else(|_| die("--eps must be a number")),
                p_min: args.or("p-min", 1),
                p_cap: args.or("p-cap", nlist),
            },
            None => Budget::Fixed(args.or("nprobe", 16)),
        };
        SearchParams::new(budget, args.or("kprime", 500), args.or("k", 50))
    };

    // ---- a saved index: nothing is built, nothing but the queries is read ----
    if let Some(dir) = args.str("index") {
        for flag in ["data", "dims", "nlist", "slack", "tier2-bits"] {
            if args.has(flag) {
                die(&format!("--{flag} describes a build and cannot be combined with --index (the index has its own)"));
            }
        }
        let (queries, _) = f16.unwrap_or_else(|| die("--index needs --queries FILE.f16"));
        let verify = if args.has("no-verify") { Verify::Shape } else { Verify::Full };
        let loaded = index::load(dir, &LoadOptions { verify }).unwrap_or_else(|e| die(&format!("cannot load --index {dir}: {e}")));
        let ivf = &loaded.ivf;
        println!(
            "index: {dir} loaded in {:.1?} ({}; {} mapped, {:.1} MB decoded; n={} nlist={} dim={} fingerprint {:016x})",
            loaded.elapsed,
            if verify == Verify::Full { "checksums verified" } else { "not verified" },
            onebit::mem::gib(loaded.mapped_bytes),
            loaded.copied_bytes as f64 / 1e6,
            ivf.n(),
            ivf.nlist,
            ivf.dim,
            ivf.fingerprint
        );
        if queries.dim != ivf.dim {
            die(&format!("--queries has dim {}, the index has dim {}", queries.dim, ivf.dim));
        }
        if ivf.codes.as_ref().is_some_and(|c| c.params.tier2.is_none()) {
            die("this index was built without tier 2 (--tier2-kind none); the load generator reranks with tier 2");
        }
        setup["index"] = json!({
            "path": dir, "fingerprint": format!("{:016x}", ivf.fingerprint), "verified": verify == Verify::Full,
            "n": ivf.n(), "copies": ivf.copies(), "git": loaded.manifest["git"], "slack": loaded.manifest["slack"],
            "encoder": loaded.manifest["encoder"], "tier2": loaded.manifest["tier2"],
        });
        let params = coded_params(ivf.nlist);
        return if engine == "batched" {
            drive(&batched(Searcher::of(ivf), params, &args), &queries, &args, &setup)
        } else {
            drive(&CodedEngine { searcher: Searcher::of(ivf), params }, &queries, &args, &setup)
        };
    }

    let dir = PathBuf::from(args.str("data").unwrap_or_else(|| die("--data DIR is required for flat, ivf and coded")));
    let mut base = io::read_fvecs(dir.join("base.fvecs"))?;
    let mut fvecs_queries = match f16 {
        Some(_) => None,
        None => Some(io::read_fvecs(dir.join("queries.fvecs"))?),
    };
    // Matryoshka truncation, same convention as the bench binary.
    if let Some(d) = args.str("dims").filter(|&d| d != "full") {
        let d: usize = d.parse().unwrap_or_else(|_| die("--dims must be an integer or 'full'"));
        if d != base.dim {
            base = base.truncate_dims(d, true);
            fvecs_queries = fvecs_queries.map(|q| q.truncate_dims(d, true));
        }
    }
    // An f16 query file is used as it is (it is already at its dimension).
    let queries = fvecs_queries.or(f16.map(|(q, _)| q)).expect("one of the two query sources");
    if queries.dim != base.dim {
        die(&format!("the queries have dim {}, the base has dim {}", queries.dim, base.dim));
    }
    match engine {
        "flat" => drive(&FlatEngine { base: &base }, &queries, &args, &setup),
        "ivf" => {
            let params = IvfParams::new(args.or("nlist", 100), args.or("slack", 1.2f64));
            let ivf = Ivf::build(&base, &params).unwrap_or_else(|e| die(&format!("ivf build failed: {e}")));
            drive(&IvfEngine { ivf: &ivf, nprobe: args.or("nprobe", 16) }, &queries, &args, &setup)
        }
        "coded" | "batched" => {
            let nlist: usize = args.or("nlist", 100);
            let code_params = CodeParams { tier2_bits: args.or("tier2-bits", 4u8), ..CodeParams::default() };
            // The coded path never reads the f32 rows: do not keep a copy.
            let params =
                IvfParams { store_rows: false, codes: Some(code_params), ..IvfParams::new(nlist, args.or("slack", 1.2f64)) };
            let ivf = Ivf::build(&base, &params).unwrap_or_else(|e| die(&format!("ivf build failed: {e}")));
            if engine == "batched" {
                drive(&batched(Searcher::of(&ivf), coded_params(nlist), &args), &queries, &args, &setup)
            } else {
                drive(&CodedEngine { searcher: Searcher::of(&ivf), params: coded_params(nlist) }, &queries, &args, &setup)
            }
        }
        other => die(&format!("unknown engine '{other}' (null, flat, ivf, coded, batched)")),
    }
}
