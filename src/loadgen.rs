//! Open-loop load generator core (PLAN §4.2). The binary `src/bin/load.rs`
//! is only argument parsing and file output around this module, so everything
//! that affects a measurement can be unit-tested here.
//!
//! # The model
//!
//! - A **task** is a sequence of **rounds**; a round is `w` sub-queries issued
//!   together. The client needs all `w` answers, so a round is as slow as its
//!   slowest sub-query.
//! - The **server** is `c` worker threads behind one FIFO queue. A worker runs
//!   one query at a time on its own core with its own scratch.
//! - The **generator** is one dispatcher thread on its own core. It never
//!   sleeps: it spin-waits until each scheduled instant and then enqueues.
//!
//! # Coordinated omission
//!
//! Every query has an **intended** time fixed by the schedule, not by the
//! generator or the server. Latency is `t_done − t_intended`. If the server
//! stalls for 50 ms, the queries that were *scheduled* during the stall are
//! still stamped with their scheduled times, so the stall appears in their
//! latency. A closed-loop client ("send, wait for the answer, send the next")
//! would simply not send during the stall and would record one slow query
//! instead of hundreds; that under-reporting is coordinated omission.
//!
//! # Arrivals are semi-open
//!
//! Tasks arrive as a Poisson process whose arrival times are **precomputed**
//! from a seed (open loop: arrivals do not depend on the server). *Within* a
//! task the loop is closed, as it is for a real agent: round `r+1` cannot be
//! issued before round `r` has returned. Its intended time is
//! `completion(round r) + think`, where completion is the largest `t_done`
//! in round `r` and `think` is presampled.
//!
//! # Two modes
//!
//! - [`Mode::Burst`]: the whole round lands on this node. All `w` sub-queries
//!   of a round are enqueued at once with the same intended time. With
//!   `w > c` they must queue behind each other, so the round can never beat
//!   `⌈w/c⌉` service times.
//! - [`Mode::Dispersed`]: models a cluster in which a round's sub-queries are
//!   spread over many nodes, so *this* node sees no bursts. The node receives
//!   one Poisson stream of single sub-queries at the same total query rate.
//!   Concretely: all sub-queries of all tasks are laid out, `Q` Poisson
//!   arrival instants are drawn, and a seeded random permutation assigns
//!   instants to sub-queries. Each sub-query has its own intended time and is
//!   measured from it. Rounds are **reassembled afterwards** by the analysis:
//!   round latency = max response time over the round's members, task latency
//!   = Σ round latencies + think times. There is no feedback in this mode
//!   (it is fully open), and members of a round are far apart in time, hence
//!   close to independent; that is the setting in which the order-statistics
//!   rule "round quantile q = query quantile q^(1/w)" applies.
//!
//! # No allocation in the timed path
//!
//! Before the clock starts the generator allocates: one record slot per
//! sub-query, the FIFO queue with capacity for every sub-query, the release
//! inbox and heap with one entry per task. During the run threads only write
//! into those. (Engines may still allocate internally; see `engine.rs`.)
//!
//! # Threads and shared state
//!
//! ```text
//!  dispatcher ──push──▶ Mutex<VecDeque<u32>> + Condvar ──pop──▶ worker 0..c
//!      ▲                                                          │
//!      └──── inbox: Mutex<Vec<(release_ns, round)>> ◀─────────────┘
//!                   (burst mode: "round r finished, release r+1 at T")
//! ```
//!
//! The queue is a `std::sync::Mutex` + `Condvar`, not a lock-free queue. The
//! critical section is a pointer bump (tens of nanoseconds), there are only
//! `c + 1 = 4` threads, and a mutex-protected deque is trivially FIFO, which
//! is what the trace-driven simulation in `scripts/analyze_load.py` assumes.
//! What the mutex cannot avoid is the cost of *waking* a parked worker; the
//! null engine measures it, and [`Idle::Spin`] removes it for comparison.

use crate::engine::{Engine, WorkRecord};
use crate::io::Matrix;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Barrier, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------

/// SplitMix64. Small, seedable, and good enough for schedules. A private copy
/// (ivf.rs has its own) so the load generator's schedules do not change if
/// the index's generator ever does.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// An independent stream for sub-purpose `k` of the same user seed.
    pub fn stream(seed: u64, k: u64) -> Self {
        let mut r = Self(seed ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93));
        r.next_u64();
        r
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in 0..n (multiply-shift; the bias is below 2^-32 for any n
    /// that fits in u32, far below anything a schedule can show).
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 32) * n as u64 >> 32) as usize
    }

    /// Exponential with the given mean (inverse-CDF sampling).
    pub fn exp(&mut self, mean: f64) -> f64 {
        -mean * (1.0 - self.next_f64()).ln()
    }
}

// ---------------------------------------------------------------------------
// Tasks
// ---------------------------------------------------------------------------

/// One line of `tasks.jsonl`:
/// `{task_id, source, rounds: [[query_idx…]…], think_ms: [ms…]}` (the last
/// two fields optional).
#[derive(Debug, Clone, PartialEq)]
pub struct Task {
    pub id: String,
    pub source: String,
    /// `rounds[r]` = indices into the query matrix issued together in round r.
    pub rounds: Vec<Vec<u32>>,
    /// Recorded think time before each round, in nanoseconds, one per round:
    /// `think_ns[r]` is the gap between the completion of round `r − 1` and
    /// the release of round `r`. Entry 0 is never used (a task's first round
    /// is released at the task's arrival). `None` when the file has no
    /// `think_ms` for this task: the plan then samples [`PlanCfg::think`].
    pub think_ns: Option<Vec<u64>>,
}

impl Task {
    /// A task without recorded think times.
    pub fn new(id: impl Into<String>, source: impl Into<String>, rounds: Vec<Vec<u32>>) -> Self {
        Self { id: id.into(), source: source.into(), rounds, think_ns: None }
    }
}

/// Multiply every recorded think time by `factor` (time compression: real
/// agent gaps are seconds to minutes, a run is seconds). `factor` must be
/// finite and non-negative; 0 removes the gaps but keeps them "recorded", so
/// the plan does not fall back to sampling.
pub fn scale_think(tasks: &mut [Task], factor: f64) {
    assert!(factor.is_finite() && factor >= 0.0, "think scale must be finite and non-negative");
    for think in tasks.iter_mut().filter_map(|t| t.think_ns.as_mut()) {
        for ns in think.iter_mut() {
            *ns = (*ns as f64 * factor).round() as u64;
        }
    }
}

/// Forget the recorded think times, so every round uses [`PlanCfg::think`].
pub fn clear_think(tasks: &mut [Task]) {
    tasks.iter_mut().for_each(|t| t.think_ns = None);
}

/// Built-in generator for testing: `n` tasks of `rounds` rounds, each round
/// `width` query indices drawn uniformly from `0..nq`.
pub fn synthetic_tasks(n: usize, rounds: usize, width: usize, nq: usize, seed: u64) -> Vec<Task> {
    assert!(rounds > 0 && width > 0 && nq > 0);
    let mut rng = Rng::stream(seed, 1);
    (0..n)
        .map(|i| Task {
            id: i.to_string(),
            source: "synthetic".to_string(),
            rounds: (0..rounds).map(|_| (0..width).map(|_| rng.below(nq) as u32).collect()).collect(),
            think_ns: None,
        })
        .collect()
}

/// Parse `tasks.jsonl`. `task_id` may be a string or a number; `source` is
/// optional. Rejects empty tasks, empty rounds and query indices `>= nq`.
///
/// `think_ms` is optional (absent or `null` = none recorded). When present
/// it must hold one finite, non-negative number of milliseconds per round;
/// anything else is an error rather than a silent fallback, because a run
/// with the wrong think times looks exactly like a valid one.
pub fn parse_tasks_jsonl(text: &str, nq: usize) -> Result<Vec<Task>, String> {
    let mut tasks = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let err = |m: &str| format!("tasks.jsonl line {}: {m}", ln + 1);
        let v: serde_json::Value = serde_json::from_str(line).map_err(|e| err(&e.to_string()))?;
        let id = match &v["task_id"] {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Number(n) => n.to_string(),
            _ => return Err(err("task_id must be a string or a number")),
        };
        let source = v["source"].as_str().unwrap_or("").to_string();
        let rounds_json = v["rounds"].as_array().ok_or_else(|| err("rounds must be an array of arrays"))?;
        let mut rounds = Vec::with_capacity(rounds_json.len());
        for r in rounds_json {
            let r = r.as_array().ok_or_else(|| err("each round must be an array of query indices"))?;
            let mut round = Vec::with_capacity(r.len());
            for q in r {
                let q = q.as_u64().ok_or_else(|| err("query index must be a non-negative integer"))?;
                if q as usize >= nq {
                    return Err(err(&format!("query index {q} out of range (query set has {nq})")));
                }
                round.push(q as u32);
            }
            if round.is_empty() {
                return Err(err("empty round"));
            }
            rounds.push(round);
        }
        if rounds.is_empty() {
            return Err(err("task has no rounds"));
        }
        let think_ns = match &v["think_ms"] {
            serde_json::Value::Null => None,
            serde_json::Value::Array(ms) => {
                if ms.len() != rounds.len() {
                    return Err(err(&format!("think_ms has {} entries for {} rounds", ms.len(), rounds.len())));
                }
                let mut think = Vec::with_capacity(ms.len());
                for t in ms {
                    let t = t
                        .as_f64()
                        .filter(|t| t.is_finite() && *t >= 0.0)
                        .ok_or_else(|| err("think_ms entries must be non-negative numbers (milliseconds)"))?;
                    think.push((t * 1e6).round() as u64);
                }
                Some(think)
            }
            _ => return Err(err("think_ms must be an array of milliseconds, one per round")),
        };
        tasks.push(Task { id, source, rounds, think_ns });
    }
    if tasks.is_empty() {
        return Err("tasks.jsonl holds no tasks".to_string());
    }
    Ok(tasks)
}

// ---------------------------------------------------------------------------
// Schedules and plans
// ---------------------------------------------------------------------------

/// `n` arrival times (ns from run start, non-decreasing) of a Poisson process
/// with `rate_per_sec` events per second: the gaps are i.i.d. exponential.
/// Times are accumulated in f64 nanoseconds (exact to the nanosecond for runs
/// far longer than any we do: 2^53 ns is about 104 days).
pub fn poisson_arrivals(rate_per_sec: f64, n: usize, rng: &mut Rng) -> Vec<u64> {
    assert!(rate_per_sec > 0.0 && rate_per_sec.is_finite(), "arrival rate must be positive");
    let mean_gap_ns = 1e9 / rate_per_sec;
    let mut t = 0.0f64;
    (0..n)
        .map(|_| {
            t += rng.exp(mean_gap_ns);
            t as u64
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// A round's sub-queries are enqueued together; rounds chain on completion.
    Burst,
    /// One Poisson stream of single sub-queries; rounds reassembled offline.
    Dispersed,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Burst => "burst",
            Mode::Dispersed => "dispersed",
        }
    }
}

/// Think time between a round's completion and the next round's release.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Think {
    Fixed(u64),
    /// Exponential with this mean (ns).
    Exp(u64),
}

impl Think {
    fn sample(self, rng: &mut Rng) -> u64 {
        match self {
            Think::Fixed(ns) => ns,
            Think::Exp(mean) => rng.exp(mean as f64) as u64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PlanCfg {
    pub mode: Mode,
    /// Offered load in sub-queries per second (long-run average). The task
    /// arrival rate is this divided by the mean number of sub-queries per task.
    pub query_rate: f64,
    /// Task instances to run. Instance `i` uses `tasks[i % tasks.len()]`.
    pub n_tasks: usize,
    /// Think time for tasks that carry none of their own
    /// ([`Task::think_ns`]). A task with recorded think times uses those.
    pub think: Think,
    pub seed: u64,
}

/// Static description of one sub-query. Its index in [`Plan::queries`] is the
/// record index used everywhere else.
#[derive(Debug, Clone, Copy)]
pub struct QueryPlan {
    /// Task instance (unique within the run).
    pub task: u32,
    pub round_idx: u32,
    /// Position inside the round.
    pub pos: u32,
    /// Row of the query matrix.
    pub query_idx: u32,
    /// Index into [`Plan::rounds`].
    pub round_gid: u32,
}

/// Static description of one round. A task's rounds are contiguous in
/// [`Plan::rounds`], and a round's sub-queries are contiguous in
/// [`Plan::queries`].
#[derive(Debug, Clone, Copy)]
pub struct RoundPlan {
    pub first_rec: u32,
    pub len: u32,
    pub task: u32,
    pub round_idx: u32,
    /// Think time before this round is released (0 for a task's first round).
    pub think_before_ns: u64,
    /// Whether the same task has another round after this one.
    pub has_next: bool,
}

/// One precomputed dispatch: at `t_ns`, enqueue records
/// `first_rec .. first_rec + len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub t_ns: u64,
    pub first_rec: u32,
    pub len: u32,
}

/// Everything about a run that is decided before the clock starts.
#[derive(Debug, Clone)]
pub struct Plan {
    pub mode: Mode,
    pub queries: Vec<QueryPlan>,
    pub rounds: Vec<RoundPlan>,
    /// The precomputed, time-sorted schedule.
    /// - Burst: one event per task (its first round, at the task's arrival).
    ///   Later rounds are released at run time by completions.
    /// - Dispersed: one event per sub-query.
    pub events: Vec<Event>,
    /// Burst: Poisson arrival time of each task instance. Dispersed: empty.
    pub task_arrival_ns: Vec<u64>,
    /// `tasks[task_src[i]]` is the source task of instance `i`.
    pub task_src: Vec<u32>,
}

/// How many task instances give about `secs` of load at `query_rate`.
pub fn tasks_for_duration(tasks: &[Task], query_rate: f64, secs: f64) -> usize {
    let per_task = tasks.iter().map(|t| t.rounds.iter().map(Vec::len).sum::<usize>()).sum::<usize>() as f64
        / tasks.len() as f64;
    ((query_rate * secs / per_task).round() as usize).max(1)
}

impl Plan {
    pub fn build(tasks: &[Task], cfg: &PlanCfg) -> Plan {
        assert!(!tasks.is_empty(), "no tasks");
        assert!(cfg.n_tasks > 0, "n_tasks must be positive");
        let mut think_rng = Rng::stream(cfg.seed, 2);

        let mut queries = Vec::new();
        let mut rounds = Vec::new();
        let mut task_src = Vec::with_capacity(cfg.n_tasks);
        for i in 0..cfg.n_tasks {
            let src = i % tasks.len();
            task_src.push(src as u32);
            let t = &tasks[src];
            for (r, round) in t.rounds.iter().enumerate() {
                assert!(!round.is_empty(), "task {} has an empty round", t.id);
                let gid = rounds.len() as u32;
                rounds.push(RoundPlan {
                    first_rec: queries.len() as u32,
                    len: round.len() as u32,
                    task: i as u32,
                    round_idx: r as u32,
                    // A recorded gap wins over the configured distribution.
                    // The generator's stream is only advanced for rounds that
                    // sample from it, so a file without `think_ms` produces
                    // the same plan as before the field existed.
                    think_before_ns: match (r, &t.think_ns) {
                        (0, _) => 0,
                        (_, Some(recorded)) => {
                            assert_eq!(recorded.len(), t.rounds.len(), "task {}: one think time per round", t.id);
                            recorded[r]
                        }
                        (_, None) => cfg.think.sample(&mut think_rng),
                    },
                    has_next: r + 1 < t.rounds.len(),
                });
                for (pos, &q) in round.iter().enumerate() {
                    queries.push(QueryPlan { task: i as u32, round_idx: r as u32, pos: pos as u32, query_idx: q, round_gid: gid });
                }
            }
        }
        assert!(queries.len() < u32::MAX as usize, "too many sub-queries for u32 record indices");

        let mut arr_rng = Rng::stream(cfg.seed, 3);
        let (events, task_arrival_ns) = match cfg.mode {
            Mode::Burst => {
                // Task rate chosen so the long-run sub-query rate is query_rate.
                let per_task = queries.len() as f64 / cfg.n_tasks as f64;
                let arrivals = poisson_arrivals(cfg.query_rate / per_task, cfg.n_tasks, &mut arr_rng);
                let first_round_of_task: Vec<&RoundPlan> = rounds.iter().filter(|r| r.round_idx == 0).collect();
                let events = arrivals
                    .iter()
                    .zip(first_round_of_task)
                    .map(|(&t_ns, r)| Event { t_ns, first_rec: r.first_rec, len: r.len })
                    .collect();
                (events, arrivals)
            }
            Mode::Dispersed => {
                let arrivals = poisson_arrivals(cfg.query_rate, queries.len(), &mut arr_rng);
                // Fisher–Yates: slot[j] = which sub-query arrives j-th.
                let mut slot: Vec<u32> = (0..queries.len() as u32).collect();
                let mut perm_rng = Rng::stream(cfg.seed, 4);
                for j in (1..slot.len()).rev() {
                    slot.swap(j, perm_rng.below(j + 1));
                }
                let events = arrivals.iter().zip(slot).map(|(&t_ns, rec)| Event { t_ns, first_rec: rec, len: 1 }).collect();
                (events, Vec::new())
            }
        };
        Plan { mode: cfg.mode, queries, rounds, events, task_arrival_ns, task_src }
    }

    pub fn n_queries(&self) -> usize {
        self.queries.len()
    }

    pub fn n_tasks(&self) -> usize {
        self.task_src.len()
    }
}

// ---------------------------------------------------------------------------
// Thread placement
// ---------------------------------------------------------------------------

/// Ask the OS to treat the calling thread as latency-critical.
///
/// macOS has no CPU affinity on Apple silicon. The lever it offers is the QoS
/// class: `USER_INTERACTIVE` threads are scheduled on performance cores ahead
/// of everything else, and are not parked on efficiency cores. Returns whether
/// the call succeeded. A no-op elsewhere (Linux uses [`pin_to_core`]).
#[cfg(target_os = "macos")]
pub fn set_thread_qos_interactive() -> bool {
    // SAFETY: plain FFI call affecting only the calling thread.
    unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) == 0 }
}

#[cfg(not(target_os = "macos"))]
pub fn set_thread_qos_interactive() -> bool {
    false
}

/// Pin the calling thread to one CPU (Linux only; elsewhere returns false).
#[cfg(target_os = "linux")]
pub fn pin_to_core(core: usize) -> bool {
    // SAFETY: cpu_set_t is plain data; the call affects only this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_to_core(_core: usize) -> bool {
    false
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

/// What an idle worker does while the queue is empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Idle {
    /// Block on the condition variable (what a real server does). Each wake-up
    /// costs a kernel round trip, which shows up as queue wait.
    Park,
    /// Busy-poll the queue. Burns the core but removes wake-up latency; used
    /// to tell "harness wake-up cost" apart from "engine cost".
    Spin,
}

#[derive(Debug, Clone)]
pub struct RunCfg {
    /// Worker threads `c`.
    pub workers: usize,
    pub k: usize,
    /// Records whose intended time is below this are flagged `warmup`.
    pub warmup_ns: u64,
    /// If set, a query dequeued later than `t_intended + deadline` is dropped
    /// without being searched (flagged `dropped`; it still completes its round).
    pub deadline_ns: Option<u64>,
    pub idle: Idle,
    /// macOS: raise worker and dispatcher threads to QOS_CLASS_USER_INTERACTIVE.
    pub qos: bool,
    /// Linux: pin worker `i` to core `base + i` and the dispatcher to
    /// `base + workers`.
    pub pin_base: Option<usize>,
}

impl RunCfg {
    pub fn new(workers: usize) -> Self {
        Self { workers, k: 10, warmup_ns: 0, deadline_ns: None, idle: Idle::Park, qos: true, pin_base: None }
    }
}

/// One finished sub-query. All times are nanoseconds from the run start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Record {
    /// When the schedule said this query should enter the system.
    pub t_intended_ns: u64,
    /// When the dispatcher actually enqueued it (`− t_intended` = generator lag).
    pub t_enqueue_ns: u64,
    /// When a worker took it off the queue.
    pub t_dequeue_ns: u64,
    /// When the worker finished it.
    pub t_done_ns: u64,
    pub worker: u32,
    pub n_results: u32,
    pub dropped: bool,
    pub warmup: bool,
    pub work: WorkRecord,
}

pub struct RunOutput {
    /// One record per sub-query, in [`Plan::queries`] order.
    pub records: Vec<Record>,
    /// Run start to last completion.
    pub elapsed_ns: u64,
    /// Whether the QoS / pin request succeeded on every thread.
    pub placement_ok: bool,
    /// (before, after) capacity of the FIFO queue: equal means it never grew.
    pub queue_capacity: (usize, usize),
    /// (before, after) capacity of the release inbox.
    pub inbox_capacity: (usize, usize),
}

/// A record slot written by two threads in turn: the dispatcher fills the
/// first two fields before the index is pushed on the queue, the worker that
/// pops the index fills the rest. Plain atomics with relaxed ordering compile
/// to ordinary stores; they are used so this needs no `unsafe`. The queue's
/// mutex provides the hand-off ordering between the two writers.
///
/// Aligned to 128 bytes (the Apple-silicon cache line) so two workers
/// finishing neighbouring records never write the same line.
#[repr(align(128))]
#[derive(Default)]
struct Slot {
    t_intended: AtomicU64,
    t_enqueue: AtomicU64,
    t_dequeue: AtomicU64,
    t_done: AtomicU64,
    centroid_ns: AtomicU64,
    lut_ns: AtomicU64,
    scan_ns: AtomicU64,
    rerank_ns: AtomicU64,
    worker: AtomicU32,
    n_results: AtomicU32,
    lists_probed: AtomicU32,
    codes_scanned: AtomicU32,
    largest_list: AtomicU32,
    candidates: AtomicU32,
    tier2_reads: AtomicU32,
    dropped: AtomicBool,
}

struct Shared {
    queue: Mutex<VecDeque<u32>>,
    cv: Condvar,
    /// Queue length hint for spinning workers (the mutex is the truth).
    queued: AtomicUsize,
    shutdown: AtomicBool,
    /// Set by the dispatcher once every thread is ready; all timestamps are
    /// nanoseconds since this instant.
    epoch: OnceLock<Instant>,
    slots: Vec<Slot>,
    /// Burst mode, per round: sub-queries not yet finished.
    round_remaining: Vec<AtomicU32>,
    /// Burst mode, per round: largest `t_done` so far.
    round_done_max: Vec<AtomicU64>,
    /// Burst mode: (release time, round) messages from workers to the dispatcher.
    inbox: Mutex<Vec<(u64, u32)>>,
    inbox_len: AtomicUsize,
    placement_ok: AtomicBool,
}

#[inline]
fn ns_since(epoch: Instant) -> u64 {
    epoch.elapsed().as_nanos() as u64
}

/// Apply the QoS class (macOS) and the pin (Linux) to the calling thread;
/// clears `ok` if the OS refused either.
fn place_thread(ok: &AtomicBool, cfg: &RunCfg, core_offset: usize) {
    if cfg.qos && cfg!(target_os = "macos") && !set_thread_qos_interactive() {
        ok.store(false, Ordering::Relaxed);
    }
    if let Some(base) = cfg.pin_base
        && !pin_to_core(base + core_offset)
    {
        ok.store(false, Ordering::Relaxed);
    }
}

/// Take the next record index, or `None` once the queue is empty *and* the
/// dispatcher has finished.
fn pop(sh: &Shared, idle: Idle) -> Option<u32> {
    match idle {
        Idle::Park => {
            let mut q = sh.queue.lock().unwrap();
            loop {
                if let Some(rec) = q.pop_front() {
                    sh.queued.fetch_sub(1, Ordering::Relaxed);
                    return Some(rec);
                }
                if sh.shutdown.load(Ordering::Relaxed) {
                    return None;
                }
                q = sh.cv.wait(q).unwrap();
            }
        }
        Idle::Spin => loop {
            let shutting_down = sh.shutdown.load(Ordering::Relaxed);
            if sh.queued.load(Ordering::Relaxed) > 0 || shutting_down {
                let mut q = sh.queue.lock().unwrap();
                if let Some(rec) = q.pop_front() {
                    sh.queued.fetch_sub(1, Ordering::Relaxed);
                    return Some(rec);
                }
                if shutting_down {
                    return None;
                }
            }
            std::hint::spin_loop();
        },
    }
}

fn worker_loop<E: Engine>(sh: &Shared, ready: &Barrier, engine: &E, queries: &Matrix, plan: &Plan, cfg: &RunCfg, wid: u32) {
    place_thread(&sh.placement_ok, cfg, wid as usize);
    let mut scratch = engine.new_scratch();
    let mut work = WorkRecord::default();
    ready.wait();
    while let Some(rec) = pop(sh, cfg.idle) {
        // The epoch is set before the first record can be enqueued.
        let epoch = *sh.epoch.get().expect("epoch set before any dispatch");
        let t_dequeue = ns_since(epoch);
        let slot = &sh.slots[rec as usize];
        let qp = &plan.queries[rec as usize];

        let expired = cfg.deadline_ns.is_some_and(|d| t_dequeue > slot.t_intended.load(Ordering::Relaxed) + d);
        let n_results = if expired {
            work = WorkRecord::default();
            0
        } else {
            engine.search(queries.row(qp.query_idx as usize), cfg.k, &mut scratch, &mut work)
        };
        let t_done = ns_since(epoch);

        slot.t_dequeue.store(t_dequeue, Ordering::Relaxed);
        slot.t_done.store(t_done, Ordering::Relaxed);
        slot.worker.store(wid, Ordering::Relaxed);
        slot.n_results.store(n_results as u32, Ordering::Relaxed);
        slot.dropped.store(expired, Ordering::Relaxed);
        slot.lists_probed.store(work.lists_probed, Ordering::Relaxed);
        slot.codes_scanned.store(work.codes_scanned, Ordering::Relaxed);
        slot.largest_list.store(work.largest_list, Ordering::Relaxed);
        slot.candidates.store(work.candidates, Ordering::Relaxed);
        slot.tier2_reads.store(work.tier2_reads, Ordering::Relaxed);
        slot.centroid_ns.store(work.centroid_ns, Ordering::Relaxed);
        slot.lut_ns.store(work.lut_ns, Ordering::Relaxed);
        slot.scan_ns.store(work.scan_ns, Ordering::Relaxed);
        slot.rerank_ns.store(work.rerank_ns, Ordering::Relaxed);

        if plan.mode == Mode::Burst {
            // Round bookkeeping. Every worker publishes its t_done *before*
            // decrementing, so whoever takes the counter to zero reads the
            // true maximum: the instant the round completed.
            let g = qp.round_gid as usize;
            sh.round_done_max[g].fetch_max(t_done, Ordering::SeqCst);
            if sh.round_remaining[g].fetch_sub(1, Ordering::SeqCst) == 1 && plan.rounds[g].has_next {
                let round_done = sh.round_done_max[g].load(Ordering::SeqCst);
                let release = round_done + plan.rounds[g + 1].think_before_ns;
                let mut inbox = sh.inbox.lock().unwrap();
                inbox.push((release, g as u32 + 1)); // capacity reserved: no allocation
                sh.inbox_len.store(inbox.len(), Ordering::Release);
            }
        }
    }
}

/// Stamp and enqueue records `first .. first + len` with intended time `t`.
fn dispatch(sh: &Shared, epoch: Instant, idle: Idle, t_intended: u64, first: u32, len: u32) {
    // One clock read for the whole burst: how late the generator itself was.
    let t_enqueue = ns_since(epoch);
    for rec in first..first + len {
        let slot = &sh.slots[rec as usize];
        slot.t_intended.store(t_intended, Ordering::Relaxed);
        slot.t_enqueue.store(t_enqueue, Ordering::Relaxed);
    }
    {
        let mut q = sh.queue.lock().unwrap();
        q.extend(first..first + len); // capacity reserved: no allocation
        sh.queued.fetch_add(len as usize, Ordering::Relaxed);
    }
    if idle == Idle::Park {
        if len == 1 { sh.cv.notify_one() } else { sh.cv.notify_all() }
    }
}

/// The generator thread. Walks the precomputed schedule, and in burst mode
/// also releases follow-up rounds reported by the workers. Returns when every
/// round (burst) or sub-query (dispersed) has been enqueued.
fn dispatcher_loop(sh: &Shared, epoch: Instant, plan: &Plan, idle: Idle) {
    // Follow-up rounds waiting for their release time, earliest first. At
    // most one per task can be pending, so this never reallocates.
    let mut pending: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::with_capacity(plan.n_tasks() + 1);
    let mut next_event = 0usize;
    let total = match plan.mode {
        Mode::Burst => plan.rounds.len(),
        Mode::Dispersed => plan.events.len(),
    };
    let mut released = 0usize;

    while released < total {
        if sh.inbox_len.load(Ordering::Acquire) > 0 {
            let mut inbox = sh.inbox.lock().unwrap();
            for m in inbox.drain(..) {
                pending.push(Reverse(m));
            }
            sh.inbox_len.store(0, Ordering::Release);
        }

        // Earliest of: next scheduled arrival, next pending release.
        let arrival = plan.events.get(next_event);
        let release = pending.peek().map(|r| r.0);
        let take_release = match (arrival, release) {
            (Some(a), Some((t, _))) => t < a.t_ns,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (None, None) => {
                // Everything scheduled is out; rounds are still in flight.
                std::hint::spin_loop();
                continue;
            }
        };
        let (t, first, len) = if take_release {
            let (t, g) = release.unwrap();
            let r = &plan.rounds[g as usize];
            (t, r.first_rec, r.len)
        } else {
            let e = arrival.unwrap();
            (e.t_ns, e.first_rec, e.len)
        };

        // Spin until the intended instant. Never sleep: a sleeping generator
        // wakes late and would delay arrivals by its own scheduling latency.
        if ns_since(epoch) < t {
            std::hint::spin_loop();
            continue;
        }
        dispatch(sh, epoch, idle, t, first, len);
        if take_release {
            pending.pop();
        } else {
            next_event += 1;
        }
        released += 1;
    }
}

/// Run `plan` against `engine` and return one record per sub-query.
///
/// Blocks until every sub-query has completed. The calling thread becomes the
/// dispatcher; `cfg.workers` scoped threads are the server.
pub fn run<E: Engine>(engine: &E, queries: &Matrix, plan: &Plan, cfg: &RunCfg) -> RunOutput {
    assert!(cfg.workers > 0, "need at least one worker");
    let n = plan.n_queries();
    let sh = Shared {
        queue: Mutex::new(VecDeque::with_capacity(n)),
        cv: Condvar::new(),
        queued: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
        epoch: OnceLock::new(),
        slots: (0..n).map(|_| Slot::default()).collect(),
        round_remaining: plan.rounds.iter().map(|r| AtomicU32::new(r.len)).collect(),
        round_done_max: plan.rounds.iter().map(|_| AtomicU64::new(0)).collect(),
        inbox: Mutex::new(Vec::with_capacity(plan.n_tasks() + 1)),
        inbox_len: AtomicUsize::new(0),
        placement_ok: AtomicBool::new(true),
    };
    let queue_cap_before = sh.queue.lock().unwrap().capacity();
    let inbox_cap_before = sh.inbox.lock().unwrap().capacity();
    let ready = Barrier::new(cfg.workers + 1);

    std::thread::scope(|s| {
        for wid in 0..cfg.workers {
            let (sh, ready) = (&sh, &ready);
            s.spawn(move || worker_loop(sh, ready, engine, queries, plan, cfg, wid as u32));
        }
        place_thread(&sh.placement_ok, cfg, cfg.workers);
        ready.wait();
        let epoch = Instant::now();
        sh.epoch.set(epoch).expect("epoch set once");

        dispatcher_loop(&sh, epoch, plan, cfg.idle);

        // Everything is enqueued. Workers drain the queue, then exit. The
        // flag is set under the queue lock so a worker cannot check it, miss
        // it, and then park forever.
        {
            let _q = sh.queue.lock().unwrap();
            sh.shutdown.store(true, Ordering::Relaxed);
        }
        sh.cv.notify_all();
    });

    let records: Vec<Record> = sh
        .slots
        .iter()
        .map(|s| {
            let t_intended_ns = s.t_intended.load(Ordering::Relaxed);
            Record {
                t_intended_ns,
                t_enqueue_ns: s.t_enqueue.load(Ordering::Relaxed),
                t_dequeue_ns: s.t_dequeue.load(Ordering::Relaxed),
                t_done_ns: s.t_done.load(Ordering::Relaxed),
                worker: s.worker.load(Ordering::Relaxed),
                n_results: s.n_results.load(Ordering::Relaxed),
                dropped: s.dropped.load(Ordering::Relaxed),
                warmup: t_intended_ns < cfg.warmup_ns,
                work: WorkRecord {
                    lists_probed: s.lists_probed.load(Ordering::Relaxed),
                    codes_scanned: s.codes_scanned.load(Ordering::Relaxed),
                    largest_list: s.largest_list.load(Ordering::Relaxed),
                    candidates: s.candidates.load(Ordering::Relaxed),
                    tier2_reads: s.tier2_reads.load(Ordering::Relaxed),
                    centroid_ns: s.centroid_ns.load(Ordering::Relaxed),
                    lut_ns: s.lut_ns.load(Ordering::Relaxed),
                    scan_ns: s.scan_ns.load(Ordering::Relaxed),
                    rerank_ns: s.rerank_ns.load(Ordering::Relaxed),
                },
            }
        })
        .collect();
    let last_done = records.iter().map(|r| r.t_done_ns).max().unwrap_or(0);
    RunOutput {
        records,
        elapsed_ns: last_done.max(1),
        placement_ok: sh.placement_ok.load(Ordering::Relaxed),
        queue_capacity: (queue_cap_before, sh.queue.lock().unwrap().capacity()),
        inbox_capacity: (inbox_cap_before, sh.inbox.lock().unwrap().capacity()),
    }
}

// ---------------------------------------------------------------------------
// Saturation
// ---------------------------------------------------------------------------

/// Result of a closed-loop saturation run.
#[derive(Debug, Clone, Copy)]
pub struct Saturation {
    pub workers: usize,
    pub secs: f64,
    pub queries: u64,
    /// Maximum sustainable throughput: completed queries per second with all
    /// `c` workers busy back to back. `ρ` is defined as a fraction of this.
    pub qps: f64,
    pub mean_service_ns: f64,
}

/// Closed loop on purpose: `c` workers each run queries back to back for
/// `dur`, with no queue and no arrivals. That measures *capacity*, not
/// latency. The open-loop run then offers `ρ × qps`.
pub fn saturate<E: Engine>(engine: &E, queries: &Matrix, cfg: &RunCfg, dur: Duration) -> Saturation {
    assert!(cfg.workers > 0 && !queries.is_empty());
    let ready = Barrier::new(cfg.workers);
    let placement_ok = AtomicBool::new(true);
    let per_worker: Vec<(u64, f64)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..cfg.workers)
            .map(|wid| {
                let (ready, placement_ok) = (&ready, &placement_ok);
                s.spawn(move || {
                    place_thread(placement_ok, cfg, wid);
                    let mut scratch = engine.new_scratch();
                    let mut work = WorkRecord::default();
                    // Workers walk the query set from different offsets.
                    let mut i = wid * queries.len() / cfg.workers;
                    ready.wait();
                    let start = Instant::now();
                    let mut done = 0u64;
                    while start.elapsed() < dur {
                        engine.search(queries.row(i), cfg.k, &mut scratch, &mut work);
                        done += 1;
                        i = (i + 1) % queries.len();
                    }
                    (done, start.elapsed().as_secs_f64())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("saturation worker panicked")).collect()
    });
    let queries_done: u64 = per_worker.iter().map(|w| w.0).sum();
    let busy: f64 = per_worker.iter().map(|w| w.1).sum();
    Saturation {
        workers: cfg.workers,
        secs: busy / cfg.workers as f64,
        queries: queries_done,
        qps: per_worker.iter().map(|&(n, secs)| n as f64 / secs).sum(),
        mean_service_ns: busy * 1e9 / queries_done.max(1) as f64,
    }
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

pub const CSV_HEADER: &str = "task,task_id,round_idx,pos,query_idx,worker,warmup,dropped,\
t_intended_ns,t_enqueue_ns,t_dequeue_ns,t_done_ns,think_before_ns,n_results,\
lists_probed,codes_scanned,largest_list,centroid_ns,scan_ns,lut_ns,candidates,tier2_reads,rerank_ns";

/// One CSV row per sub-query. `task` is the run-unique task instance;
/// `task_id` is the id from tasks.jsonl (instances repeat it when the task
/// list is cycled). `think_before_ns` is the think time before the row's round.
pub fn write_csv<W: Write>(w: &mut W, plan: &Plan, tasks: &[Task], records: &[Record]) -> std::io::Result<()> {
    assert_eq!(plan.n_queries(), records.len());
    writeln!(w, "{CSV_HEADER}")?;
    for (qp, r) in plan.queries.iter().zip(records) {
        let id = &tasks[plan.task_src[qp.task as usize] as usize].id;
        // Ids are free text: keep the CSV one-field-per-comma.
        let id: String = id.chars().map(|ch| if matches!(ch, ',' | '"' | '\n' | '\r') { '_' } else { ch }).collect();
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            qp.task,
            id,
            qp.round_idx,
            qp.pos,
            qp.query_idx,
            r.worker,
            r.warmup as u8,
            r.dropped as u8,
            r.t_intended_ns,
            r.t_enqueue_ns,
            r.t_dequeue_ns,
            r.t_done_ns,
            plan.rounds[qp.round_gid as usize].think_before_ns,
            r.n_results,
            r.work.lists_probed,
            r.work.codes_scanned,
            r.work.largest_list,
            r.work.centroid_ns,
            r.work.scan_ns,
            r.work.lut_ns,
            r.work.candidates,
            r.work.tier2_reads,
            r.work.rerank_ns
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::NullEngine;

    /// The null engine ignores the query vector; any matrix with enough rows
    /// will do.
    fn dummy_queries(n: usize) -> Matrix {
        Matrix::new(1, vec![0.0; n])
    }

    fn plan_cfg(mode: Mode, query_rate: f64, n_tasks: usize, think: Think) -> PlanCfg {
        PlanCfg { mode, query_rate, n_tasks, think, seed: 7 }
    }

    // --- schedule generation ------------------------------------------------

    #[test]
    fn poisson_schedule_has_the_requested_rate_and_exponential_gaps() {
        let n = 200_000;
        let rate = 2_000.0;
        let t = poisson_arrivals(rate, n, &mut Rng::new(42));
        assert!(t.windows(2).all(|w| w[0] <= w[1]), "arrival times must be sorted");

        let measured = n as f64 / (*t.last().unwrap() as f64 / 1e9);
        assert!((measured / rate - 1.0).abs() < 0.01, "rate {measured} vs {rate}");

        // Exponential gaps have standard deviation = mean (CV = 1). A
        // constant-gap schedule (CV 0) would pass the rate check but is not
        // Poisson and produces far less queueing.
        let gaps: Vec<f64> = t.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let var = gaps.iter().map(|g| (g - mean) * (g - mean)).sum::<f64>() / gaps.len() as f64;
        let cv = var.sqrt() / mean;
        assert!((cv - 1.0).abs() < 0.02, "gap CV {cv}");
    }

    #[test]
    fn schedule_is_deterministic_for_a_seed() {
        let a = poisson_arrivals(500.0, 1000, &mut Rng::new(9));
        let b = poisson_arrivals(500.0, 1000, &mut Rng::new(9));
        let c = poisson_arrivals(500.0, 1000, &mut Rng::new(10));
        assert_eq!(a, b);
        assert_ne!(a, c);

        let tasks = synthetic_tasks(50, 2, 4, 100, 3);
        assert_eq!(tasks, synthetic_tasks(50, 2, 4, 100, 3));
        for mode in [Mode::Burst, Mode::Dispersed] {
            let cfg = plan_cfg(mode, 1000.0, 50, Think::Exp(1_000_000));
            let (p, q) = (Plan::build(&tasks, &cfg), Plan::build(&tasks, &cfg));
            assert_eq!(p.events, q.events);
            let thinks = |p: &Plan| p.rounds.iter().map(|r| r.think_before_ns).collect::<Vec<_>>();
            assert_eq!(thinks(&p), thinks(&q));
            let other = Plan::build(&tasks, &PlanCfg { seed: 8, ..cfg });
            assert_ne!(p.events, other.events);
        }
    }

    #[test]
    fn burst_plan_offers_the_requested_query_rate() {
        // 3 rounds × 8 = 24 sub-queries per task: tasks must arrive at
        // query_rate / 24 for the node to see query_rate.
        let tasks = synthetic_tasks(100, 3, 8, 100, 1);
        let n_tasks = 20_000;
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 12_000.0, n_tasks, Think::Fixed(0)));
        assert_eq!(p.events.len(), n_tasks);
        assert_eq!(p.n_queries(), n_tasks * 24);
        let task_rate = n_tasks as f64 / (p.events.last().unwrap().t_ns as f64 / 1e9);
        assert!((task_rate / 500.0 - 1.0).abs() < 0.03, "task rate {task_rate}");
        assert_eq!(tasks_for_duration(&tasks, 12_000.0, 10.0), 5_000);
    }

    // --- round structure ----------------------------------------------------

    #[test]
    fn dispersed_plan_spreads_a_round_and_reassembles() {
        let (n_tasks, rounds, w) = (50usize, 2usize, 4usize);
        let tasks = synthetic_tasks(n_tasks, rounds, w, 100, 5);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Dispersed, 5_000.0, n_tasks, Think::Fixed(0)));
        let nq = n_tasks * rounds * w;

        // One single-query event per sub-query, each sub-query exactly once.
        assert_eq!(p.events.len(), nq);
        assert!(p.events.iter().all(|e| e.len == 1));
        assert!(p.events.windows(2).all(|e| e[0].t_ns <= e[1].t_ns));
        let mut seen = vec![false; nq];
        for e in &p.events {
            assert!(!std::mem::replace(&mut seen[e.first_rec as usize], true), "sub-query scheduled twice");
        }

        // Reassembly: grouping by (task, round) recovers w members at
        // positions 0..w, and they did not arrive together.
        let mut t_of = vec![0u64; nq];
        for e in &p.events {
            t_of[e.first_rec as usize] = e.t_ns;
        }
        let mut spread_rounds = 0;
        for r in &p.rounds {
            let members = &p.queries[r.first_rec as usize..(r.first_rec + r.len) as usize];
            assert_eq!(members.len(), w);
            for (pos, m) in members.iter().enumerate() {
                assert_eq!((m.task, m.round_idx, m.pos as usize), (r.task, r.round_idx, pos));
            }
            let times = &t_of[r.first_rec as usize..(r.first_rec + r.len) as usize];
            let (lo, hi) = (times.iter().min().unwrap(), times.iter().max().unwrap());
            // Mean gap is 200 µs; a round spread over < 1 ms would be a burst.
            spread_rounds += (hi - lo > 1_000_000) as usize;
        }
        assert!(spread_rounds * 10 >= p.rounds.len() * 9, "rounds are not dispersed: {spread_rounds}");

        // And the run stamps each sub-query with exactly its scheduled time.
        let engine = NullEngine::new(Duration::from_micros(20));
        let out = run(&engine, &dummy_queries(100), &p, &RunCfg::new(2));
        for e in &p.events {
            assert_eq!(out.records[e.first_rec as usize].t_intended_ns, e.t_ns);
        }
    }

    #[test]
    fn burst_rounds_share_an_intended_time_and_chain_on_completion() {
        let (n_tasks, rounds, w) = (30usize, 3usize, 4usize);
        let think = 300_000u64; // 300 µs
        let tasks = synthetic_tasks(n_tasks, rounds, w, 100, 11);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 4_000.0, n_tasks, Think::Fixed(think)));
        let engine = NullEngine::new(Duration::from_micros(50));
        let out = run(&engine, &dummy_queries(100), &p, &RunCfg::new(2));
        assert_eq!(out.records.len(), n_tasks * rounds * w);

        for (g, r) in p.rounds.iter().enumerate() {
            let recs = &out.records[r.first_rec as usize..(r.first_rec + r.len) as usize];
            // Burst: every member carries the same intended time …
            let t_int = recs[0].t_intended_ns;
            assert!(recs.iter().all(|x| x.t_intended_ns == t_int));
            if r.round_idx == 0 {
                // … which for a first round is the task's scheduled arrival,
                assert_eq!(t_int, p.task_arrival_ns[r.task as usize]);
                assert_eq!(r.think_before_ns, 0);
            } else {
                // … and otherwise the previous round's completion plus think.
                let prev = &p.rounds[g - 1];
                assert_eq!((prev.task, prev.round_idx + 1), (r.task, r.round_idx));
                let prev_done = out.records[prev.first_rec as usize..(prev.first_rec + prev.len) as usize]
                    .iter()
                    .map(|x| x.t_done_ns)
                    .max()
                    .unwrap();
                assert_eq!(t_int, prev_done + think, "round {g} released at the wrong time");
            }
            for x in recs {
                // The generator can only be late, never early; stages are ordered.
                assert!(x.t_intended_ns <= x.t_enqueue_ns);
                assert!(x.t_enqueue_ns <= x.t_dequeue_ns);
                assert!(x.t_dequeue_ns < x.t_done_ns);
                assert!(x.worker < 2);
                // w = 4 on c = 2 workers at 50 µs each: nothing in a round can
                // finish before one service time, and the round as a whole
                // needs at least ⌈w/c⌉ = 2 of them.
                assert!(x.t_done_ns - x.t_intended_ns >= 50_000);
            }
            let round_latency = recs.iter().map(|x| x.t_done_ns).max().unwrap() - t_int;
            assert!(round_latency >= 100_000, "round beat the ⌈w/c⌉ floor: {round_latency} ns");
        }
    }

    // --- coordinated omission -----------------------------------------------

    #[test]
    fn a_server_stall_shows_up_in_the_latency_of_queries_scheduled_during_it() {
        // One worker, 100 µs service, 2,000 QPS (20% load). Call number 50
        // stalls for 50 ms. About 100 queries are *scheduled* inside the stall.
        let stall = Duration::from_millis(50);
        let engine = NullEngine::new(Duration::from_micros(100)).with_stall(50, stall);
        let tasks = synthetic_tasks(400, 1, 1, 10, 1);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Dispersed, 2_000.0, 400, Think::Fixed(0)));
        let out = run(&engine, &dummy_queries(10), &p, &RunCfg::new(1));

        let service = |r: &Record| r.t_done_ns - r.t_dequeue_ns;
        let response = |r: &Record| r.t_done_ns - r.t_intended_ns;
        let stalled = out.records.iter().max_by_key(|r| service(r)).unwrap();
        assert!(service(stalled) >= stall.as_nanos() as u64);

        let victims: Vec<&Record> = out
            .records
            .iter()
            .filter(|r| r.t_intended_ns > stalled.t_dequeue_ns && r.t_intended_ns < stalled.t_done_ns)
            .collect();
        assert!(victims.len() >= 30, "expected ~100 arrivals during the stall, got {}", victims.len());

        // Their intended times are the schedule's, untouched by the stall …
        let scheduled: std::collections::HashSet<u64> = p.events.iter().map(|e| e.t_ns).collect();
        assert!(victims.iter().all(|r| scheduled.contains(&r.t_intended_ns)));
        // … so each waited at least until the stall ended, and the wait is in
        // its response time. The earliest victim saw nearly the whole 50 ms.
        for r in &victims {
            assert!(r.t_done_ns > stalled.t_done_ns);
            assert!(response(r) >= stalled.t_done_ns - r.t_intended_ns);
        }
        let worst = victims.iter().map(|r| response(r)).max().unwrap();
        assert!(worst >= 25_000_000, "worst victim response {worst} ns hides the stall");
        let slow = victims.iter().filter(|r| response(r) >= 1_000_000).count();
        assert!(slow * 10 >= victims.len() * 9, "only {slow}/{} victims show the wait", victims.len());

        // What a coordinated-omission-prone measurement would report instead:
        // the victims' own service times, which are perfectly ordinary.
        let mut victim_service: Vec<u64> = victims.iter().map(|r| service(r)).collect();
        victim_service.sort_unstable();
        assert!(victim_service[victim_service.len() / 2] < 5_000_000);
    }

    // --- preallocation and bookkeeping --------------------------------------

    #[test]
    fn records_and_queues_are_preallocated() {
        let tasks = synthetic_tasks(40, 3, 5, 10, 2);
        for mode in [Mode::Burst, Mode::Dispersed] {
            let p = Plan::build(&tasks, &plan_cfg(mode, 20_000.0, 40, Think::Fixed(0)));
            let engine = NullEngine::new(Duration::from_micros(20));
            let out = run(&engine, &dummy_queries(10), &p, &RunCfg::new(3));
            // One record per planned sub-query, every one of them completed.
            assert_eq!(out.records.len(), p.n_queries());
            assert_eq!(out.records.len(), 40 * 3 * 5);
            assert!(out.records.iter().all(|r| r.t_done_ns > 0 && r.t_done_ns >= r.t_dequeue_ns));
            // The queue and inbox never grew past what was reserved up front.
            assert!(out.queue_capacity.0 >= p.n_queries());
            assert_eq!(out.queue_capacity.0, out.queue_capacity.1);
            assert_eq!(out.inbox_capacity.0, out.inbox_capacity.1);
        }
    }

    #[test]
    fn spinning_workers_complete_the_same_plan() {
        let tasks = synthetic_tasks(30, 2, 4, 10, 2);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 20_000.0, 30, Think::Fixed(0)));
        let engine = NullEngine::new(Duration::from_micros(20));
        let out = run(&engine, &dummy_queries(10), &p, &RunCfg { idle: Idle::Spin, ..RunCfg::new(2) });
        assert!(out.records.iter().all(|r| r.t_done_ns > r.t_dequeue_ns));
    }

    #[test]
    fn warmup_flag_follows_the_intended_time() {
        let tasks = synthetic_tasks(200, 1, 1, 10, 2);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Dispersed, 10_000.0, 200, Think::Fixed(0)));
        let engine = NullEngine::new(Duration::from_micros(10));
        let warmup_ns = 5_000_000;
        let out = run(&engine, &dummy_queries(10), &p, &RunCfg { warmup_ns, ..RunCfg::new(2) });
        assert!(out.records.iter().any(|r| r.warmup) && out.records.iter().any(|r| !r.warmup));
        assert!(out.records.iter().all(|r| r.warmup == (r.t_intended_ns < warmup_ns)));
    }

    #[test]
    fn deadline_drops_late_queries_but_still_finishes_rounds() {
        // One worker, 8-wide bursts of 200 µs queries, 500 µs deadline: the
        // tail of every burst is dequeued after its deadline and is dropped.
        let tasks = synthetic_tasks(20, 2, 8, 10, 2);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 2_000.0, 20, Think::Fixed(0)));
        let engine = NullEngine::new(Duration::from_micros(200));
        let cfg = RunCfg { deadline_ns: Some(500_000), ..RunCfg::new(1) };
        let out = run(&engine, &dummy_queries(10), &p, &cfg);
        let dropped = out.records.iter().filter(|r| r.dropped).count();
        assert!(dropped > 0 && dropped < out.records.len());
        for r in &out.records {
            assert_eq!(r.dropped, r.t_dequeue_ns > r.t_intended_ns + 500_000);
        }
        // Every round was released, including the ones after a dropped query.
        assert!(out.records.iter().all(|r| r.t_done_ns > 0));
    }

    #[test]
    fn saturation_matches_the_null_service_time() {
        let engine = NullEngine::new(Duration::from_micros(200));
        let s = saturate(&engine, &dummy_queries(10), &RunCfg::new(2), Duration::from_millis(100));
        // Each worker can finish at most 1 / 200 µs = 5,000 queries a second.
        assert!(s.qps <= 10_000.0 * 1.001, "saturation {} exceeds the physical limit", s.qps);
        assert!(s.qps > 1_000.0, "saturation {} implausibly low", s.qps);
        assert!(s.mean_service_ns >= 200_000.0);
    }

    // --- input / output -----------------------------------------------------

    #[test]
    fn tasks_jsonl_round_trip_and_validation() {
        let text = "{\"task_id\": \"a\", \"source\": \"drg\", \"rounds\": [[0, 1], [2]]}\n\n\
                    {\"task_id\": 7, \"rounds\": [[3, 3, 3]]}\n";
        let tasks = parse_tasks_jsonl(text, 4).unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0], Task::new("a", "drg", vec![vec![0, 1], vec![2]]));
        assert_eq!((tasks[1].id.as_str(), tasks[1].rounds.len()), ("7", 1));

        assert!(parse_tasks_jsonl(text, 3).unwrap_err().contains("out of range"));
        assert!(parse_tasks_jsonl("{\"task_id\": 1, \"rounds\": [[]]}", 4).unwrap_err().contains("empty round"));
        assert!(parse_tasks_jsonl("{\"task_id\": 1, \"rounds\": []}", 4).is_err());
        assert!(parse_tasks_jsonl("not json", 4).is_err());
        assert!(parse_tasks_jsonl("", 4).is_err());
    }

    #[test]
    fn think_ms_is_parsed_per_round_and_validated() {
        let text = "{\"task_id\": \"a\", \"rounds\": [[0], [1], [2]], \"think_ms\": [0, 1.5, 43000]}\n\
                    {\"task_id\": \"b\", \"rounds\": [[3], [3]]}\n\
                    {\"task_id\": \"c\", \"rounds\": [[1]], \"think_ms\": null}\n";
        let tasks = parse_tasks_jsonl(text, 4).unwrap();
        // Milliseconds in the file, nanoseconds in memory; fractions survive.
        assert_eq!(tasks[0].think_ns, Some(vec![0, 1_500_000, 43_000_000_000]));
        assert_eq!(tasks[1].think_ns, None);
        assert_eq!(tasks[2].think_ns, None);

        let line = |think: &str| format!("{{\"task_id\": 1, \"rounds\": [[0], [1]], \"think_ms\": {think}}}");
        assert!(parse_tasks_jsonl(&line("[0, 5]"), 4).is_ok());
        assert!(parse_tasks_jsonl(&line("[0]"), 4).unwrap_err().contains("1 entries for 2 rounds"));
        assert!(parse_tasks_jsonl(&line("[0, 1, 2]"), 4).unwrap_err().contains("3 entries for 2 rounds"));
        assert!(parse_tasks_jsonl(&line("[0, -1]"), 4).unwrap_err().contains("non-negative"));
        assert!(parse_tasks_jsonl(&line("[0, \"5\"]"), 4).unwrap_err().contains("non-negative"));
        assert!(parse_tasks_jsonl(&line("5"), 4).unwrap_err().contains("must be an array"));
    }

    #[test]
    fn recorded_think_times_replace_the_sampled_ones_per_task() {
        // Task 0 carries its own gaps, task 1 does not.
        let recorded = Task { think_ns: Some(vec![999, 2_000, 7_000]), ..Task::new("rec", "", vec![vec![0], vec![1], vec![2]]) };
        let plain = Task::new("plain", "", vec![vec![0], vec![1]]);
        let tasks = vec![recorded, plain.clone()];
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1_000.0, 4, Think::Fixed(50)));
        let thinks: Vec<(u32, u32, u64)> = p.rounds.iter().map(|r| (r.task, r.round_idx, r.think_before_ns)).collect();
        assert_eq!(
            thinks,
            vec![
                // Recorded: entry 0 is ignored (the first round starts at the arrival).
                (0, 0, 0), (0, 1, 2_000), (0, 2, 7_000),
                // Not recorded: the configured think time.
                (1, 0, 0), (1, 1, 50),
                // Instances cycle through the task list.
                (2, 0, 0), (2, 1, 2_000), (2, 2, 7_000),
                (3, 0, 0), (3, 1, 50),
            ]
        );

        // Recorded gaps do not consume the think-time stream: the sampled
        // gaps of the plain tasks are the ones a file of only plain tasks
        // gets, instance for instance.
        let exp = Think::Exp(10_000);
        let mixed = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1_000.0, 6, exp));
        let alone = Plan::build(&[plain], &plan_cfg(Mode::Burst, 1_000.0, 3, exp));
        // In `mixed` the plain task is every odd instance; in `alone`, every instance.
        let second_round_gaps = |p: &Plan, keep: fn(u32) -> bool| -> Vec<u64> {
            p.rounds.iter().filter(|r| r.round_idx == 1 && keep(r.task)).map(|r| r.think_before_ns).collect()
        };
        let from_mixed = second_round_gaps(&mixed, |task| task % 2 == 1);
        assert_eq!(from_mixed, second_round_gaps(&alone, |_| true));
        assert_eq!(from_mixed.len(), 3);
        assert!(from_mixed.iter().any(|&g| g != from_mixed[0]), "exponential gaps should differ");
    }

    #[test]
    fn think_scale_compresses_and_clear_forgets() {
        let mut tasks = vec![
            Task { think_ns: Some(vec![0, 43_000_000_000, 1_000_000]), ..Task::new("a", "", vec![vec![0], vec![1], vec![2]]) },
            Task::new("b", "", vec![vec![0], vec![1]]),
        ];
        scale_think(&mut tasks, 0.001);
        assert_eq!(tasks[0].think_ns, Some(vec![0, 43_000_000, 1_000]));
        assert_eq!(tasks[1].think_ns, None);
        // Scale 0: still "recorded" (no fallback to the flag), all gaps zero.
        scale_think(&mut tasks, 0.0);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1_000.0, 2, Think::Fixed(77)));
        assert_eq!(p.rounds.iter().map(|r| r.think_before_ns).collect::<Vec<_>>(), vec![0, 0, 0, 0, 77]);
        clear_think(&mut tasks);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1_000.0, 2, Think::Fixed(77)));
        assert_eq!(p.rounds.iter().map(|r| r.think_before_ns).collect::<Vec<_>>(), vec![0, 77, 77, 0, 77]);
    }

    #[test]
    fn recorded_think_times_chain_the_rounds_of_a_run() {
        // Semi-open chaining with per-round gaps from the file: round r is
        // released exactly `think_ns[r]` after round r − 1 completed.
        let gaps = [0u64, 400_000, 150_000, 900_000];
        let task = Task { think_ns: Some(gaps.to_vec()), ..Task::new("t", "", vec![vec![0, 1], vec![2], vec![3, 4, 5], vec![6]]) };
        let tasks = vec![task];
        let n_tasks = 30;
        // The flag's think time (5 ms) must not appear anywhere.
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 3_000.0, n_tasks, Think::Fixed(5_000_000)));
        let engine = NullEngine::new(Duration::from_micros(20));
        let out = run(&engine, &dummy_queries(8), &p, &RunCfg::new(2));
        assert_eq!(out.records.len(), n_tasks * 7);
        for (g, r) in p.rounds.iter().enumerate() {
            let recs = &out.records[r.first_rec as usize..(r.first_rec + r.len) as usize];
            let t_int = recs[0].t_intended_ns;
            assert!(recs.iter().all(|x| x.t_intended_ns == t_int));
            if r.round_idx == 0 {
                assert_eq!(t_int, p.task_arrival_ns[r.task as usize]);
            } else {
                let prev = &p.rounds[g - 1];
                let prev_done = out.records[prev.first_rec as usize..(prev.first_rec + prev.len) as usize]
                    .iter()
                    .map(|x| x.t_done_ns)
                    .max()
                    .unwrap();
                assert_eq!(t_int, prev_done + gaps[r.round_idx as usize], "round {g} released at the wrong time");
            }
        }
        // The CSV carries the recorded gap of each row's round.
        let mut buf = Vec::new();
        write_csv(&mut buf, &p, &tasks, &out.records).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let think_col = CSV_HEADER.split(',').position(|c| c == "think_before_ns").unwrap();
        let round_col = CSV_HEADER.split(',').position(|c| c == "round_idx").unwrap();
        for line in text.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let round: usize = cols[round_col].parse().unwrap();
            assert_eq!(cols[think_col].parse::<u64>().unwrap(), gaps[round]);
        }
    }

    #[test]
    fn csv_has_one_row_per_sub_query() {
        let tasks = vec![Task::new("x,y", "", vec![vec![0, 1], vec![1]])];
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1_000.0, 2, Think::Fixed(1000)));
        let records = vec![Record::default(); p.n_queries()];
        let mut buf = Vec::new();
        write_csv(&mut buf, &p, &tasks, &records).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1 + 6);
        let cols = CSV_HEADER.split(',').count();
        assert!(lines.iter().all(|l| l.split(',').count() == cols), "ragged CSV");
        // task instance 1, source id sanitised, round 1, think 1000 ns.
        assert!(lines[6].starts_with("1,x_y,1,0,1,"));
        assert!(lines[6].contains(",1000,"));
    }
}
