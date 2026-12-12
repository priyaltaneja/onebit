//! Open-loop load generator core (PLAN §4.2). The binary `src/bin/load.rs`
//! is only argument parsing and file output around this module, so everything
//! that affects a measurement can be unit-tested here.
//!
//! # The model
//!
//! - A **task** is a sequence of **rounds**; a round is `w` sub-queries issued
//!   together. The client needs all `w` answers, so a round is as slow as its
//!   slowest sub-query.
//! - The **server** is `c` worker threads behind one queue (FIFO by default;
//!   see "Server policy" below). A worker runs one query at a time on its own
//!   core with its own scratch.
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
//! sub-query, the queue with capacity for every sub-query (FIFO) or every
//! round (the round heap), the release inbox and heap with one entry per task. During the run threads only write
//! into those. (Engines may still allocate internally; see `engine.rs`.)
//!
//! # Server policy (T1): queue discipline and admission control
//!
//! The queue is a [`SchedQueue`]; [`Sched`] picks the order of service.
//!
//! - [`Sched::Fifo`]: sub-queries in enqueue order (the E1/E3 baseline; the
//!   code path is the same `VecDeque` as before).
//! - [`Sched::RoundSrpt`]: adapted from Rein (Reda et al., EuroSys'17). Rein
//!   schedules *multiget* requests in a key-value store: a multiget finishes
//!   when its slowest operation does, and that is set by its **bottleneck**,
//!   the server on which it has the most work. Its policy, Shortest
//!   Bottleneck First, serves the operations of the multiget with the
//!   smallest bottleneck first (SRPT applied to the request, not to the
//!   operation), and it hands the slack of non-bottleneck operations to
//!   others. Here a round is the multiget, and everything is simpler: one
//!   node holds the whole round, so the bottleneck *is* this queue, and a
//!   sub-query costs nearly the same whatever it is (E3: work varies ~7%), so
//!   the bottleneck's size is just the **number of the round's sub-queries
//!   not yet handed to a worker**. A worker therefore takes the next
//!   sub-query of the round with the fewest unserved sub-queries, ties to the
//!   round released first. There is no slack to redistribute on one node.
//!   Because a round's count only falls while it is being served, a round in
//!   service keeps its place unless a smaller round arrives: rounds are
//!   served together, never interleaved.
//! - [`Sched::Edf`]: the round whose deadline (`release + deadline`) is
//!   earliest. With one relative deadline for every round this is "rounds in
//!   release order", which a FIFO queue of bursts already is.
//!
//! **What FIFO already does.** A burst is enqueued under one lock, so a FIFO
//!   queue never interleaves the sub-queries of two rounds either. When every
//!   round has the same width, the three disciplines serve in the *same
//!   order* (`uniform_width_makes_all_three_disciplines_identical`). They
//!   differ only when widths are mixed: SRPT then lets a narrow round pass a
//!   wide one.
//!
//! **No starvation.** Pure SRPT can starve a wide round behind an endless
//! stream of narrow ones. The priority is therefore a time, not a count:
//!
//! ```text
//! key(round) = release_ns + unserved × age_ns        (smallest key first)
//! ```
//!
//! `age_ns` ([`RunCfg::srpt_age_ns`]) is how much later a round is treated as
//! having arrived per unserved sub-query. Proof that waiting is bounded: let
//! round X be released at `t` with `r` unserved sub-queries. Its key is at
//! most `t + r·age` and only falls. Any round Y released at `t' > t +
//! (r − 1)·age` has key `≥ t' + age > t + r·age ≥ key(X)` for as long as it
//! has anything queued, so Y never passes X. Only rounds released before
//! `t + (r − 1)·age` can be served ahead of X; that is a fixed, finite set
//! of sub-queries, so X is reached once they are done (as soon as FIFO would
//! have reached it, plus at most the work released in that window).
//! `age = 0` is release order (FIFO, EDF); a huge `age`
//! ([`SRPT_PURE_AGE_NS`]) is pure SRPT with ties by release.
//!
//! **Data structure.** FIFO is a ring buffer of record indices. The other two
//! use a binary min-heap with one entry per *queued round* (key, arrival
//! sequence number, the range of its records not yet served), preallocated
//! for every round of the plan. A dequeue reads the root and advances its
//! range. The root's key can only fall (SRPT) or stay (EDF), so it remains
//! the root: that is O(1). Only the dequeue that empties a round removes
//! the root, O(log R) for R queued rounds; so does a round's enqueue. Per
//! sub-query the cost is O(1 + log R / w) amortised, against ~3 ms of
//! service. A bucket per unserved-count would give O(1) for pure SRPT but
//! cannot express the aged key or a deadline; an ordered map allocates.
//!
//! **Admission control** ([`Admit::ShedRound`]). At a round's release the
//! dispatcher estimates when the round would finish if admitted:
//!
//! ```text
//! estimate = generator lag + (queued sub-queries + w) × EWMA(service) ÷ c
//! ```
//!
//! and rejects the *whole* round if that exceeds the deadline
//! ([`shed_decision`]), **unless the queue is empty**. The exception is a
//! liveness rule, not a courtesy: the average only moves when a query is
//! served, so if one stall pushed it above `deadline × c ÷ w`, a rule without
//! the exception would shed every later round and never see the service
//! time recover (found by replaying E3's traces: `results/t1/whatif.md` §2). A
//! round that finds the queue empty is always admitted; its `w` services
//! pull the average back by `(7/8)^w`. The EWMA (weight 1/8) is over completed services, so
//! it follows the load-dependent service time E3 found. The estimate is a
//! fluid one: it ignores the residual of the queries already on workers
//! (under one service time) and the rounding of the last wave of `c` (under
//! another), so an admitted round can finish up to two service times late
//! even with exact service times. It also assumes FIFO. A shed round costs the server nothing: its records are
//! flagged `shed`, completed at the decision instant (the agent's fast
//! "busy" answer), and the task's next round is released a think time later.
//! Partial rounds are never produced by admission.
//!
//! # Grouped dequeue (T4): several sub-queries of one round per worker
//!
//! With [`RunCfg::group`] `= g > 1` a free worker takes the next sub-query
//! under the discipline **plus up to `g − 1` more sub-queries of the same
//! round that are already queued**, under the same lock, and answers them
//! with one [`Engine::search_round_counted`] call (an engine with a shared
//! scan, [`crate::engine::BatchedEngine`], then scans each list once for the
//! group). Rules:
//!
//! - **No waiting window.** The group is whatever of that round is in the
//!   queue at the instant of the dequeue. A worker never waits for a
//!   companion to arrive. With burst arrival a round's `w` sub-queries are
//!   enqueued under one lock, so the groups of a round are its records cut
//!   into consecutive runs of `g` (the last one shorter), whatever the load.
//! - **A group never mixes rounds**, and it is taken only from the round
//!   the discipline picked ([`SchedQueue::pop_group`]): under FIFO the round
//!   at the head, under round-SRPT / EDF the round at the root of the heap.
//!   Admission control is unchanged (it decides before anything is queued).
//! - **Timestamps.** Every member gets the same `t_dequeue` (the pop) and the
//!   same `t_done` (the instant the group returns). The second is a known
//!   pessimism: a server that streamed results would answer the group's
//!   first member earlier. Round latency is the latest `t_done` of the
//!   round's members, as before. `t_done − t_dequeue` of a grouped record is
//!   the **group's** service time, not the member's; a member's stage times
//!   in its work record are attributed shares (`engine.rs`). The record
//!   carries the group's size and its list loads, so the analysis can count
//!   a group's service once.
//! - **The service-time average of admission control** stays per sub-query:
//!   a group of `n` contributes `n` samples of `service ÷ n`.
//! - **Burst mode only.** Dispersed sub-queries arrive one at a time.
//! - `g = 1` is the code path of every run before T4 ([`run`] does not enter
//!   the grouped worker at all).
//!
//! Each worker owns its group buffers (record indices, query references,
//! work records, result counts), allocated for `g` before the clock starts;
//! [`RunOutput::group_buffers_grew`] reports whether any of them grew.
//!
//! ## Balanced groups ([`GroupSplit::Balanced`], `--group balanced`)
//!
//! A fixed `g` is wrong at both ends. With `c` workers and a round of `w`,
//! `g = w` hands the whole round to one worker while the others idle (the
//! round takes `w` services, less the saving, instead of `⌈w/c⌉`), and any
//! fixed `g` that does not cut the round into `c` parts either leaves a
//! worker without a share of a fresh round or makes one worker's share
//! longer than a FIFO wave. The replay of E3's traces shows the price: the
//! median round is slower at every load (results/t4/whatif.md).
//!
//! The balanced split sizes the group **from the round, at the dequeue**
//! ([`balanced_take`]): a round of `w` is cut, by position, into
//! `min(c, w)` consecutive parts whose sizes differ by at most one, largest
//! first (`c = 3`: 2 + 1 + 1 for `w = 4`, 3 + 3 + 2 for `w = 8`), and a free
//! worker takes the picked round's queued sub-queries up to the next part
//! boundary. The partition is static: it depends on `(w, c)` and nothing
//! else, not on the queue, the clock or which workers are free.
//!
//! - **It never waits, and never idles a worker while a part is queued.** The size is computed under
//!   the queue lock from the head record's `(w, pos)`; the group is what is
//!   queued. A part never holds more than `⌈w/c⌉` sub-queries and there are
//!   `min(c, w)` parts, so on an idle server every worker gets a share of a
//!   fresh round (or one sub-query each when `w < c`), and no group holds
//!   more sub-queries than the `⌈w/c⌉` waves FIFO needs for the round (a
//!   count, not a time: a part of slow sub-queries can outlast FIFO).
//! - **Under load nothing changes**: the parts are taken in order by
//!   whichever workers come free, exactly as FIFO hands out single
//!   sub-queries, only `min(c, w)` dequeues per round instead of `w`.
//! - [`RunCfg::group`] is the **cap** (the size the group buffers and the
//!   engine's round scratch are built for; 4 = one pass of the interleaved
//!   kernel). A round so wide that its largest part would exceed the cap
//!   (`⌈w/c⌉ > cap`) is cut into runs of `cap` like a fixed `g`.
//! - Round scope only: a part is a piece of one round. Everything else
//!   (timestamps, the service average, deadline drops, burst mode only) is
//!   as for a fixed `g`. A round of one sub-query is a group of one, which
//!   the engine answers with its unbatched search.
//!
//! ## Cross-round groups ([`GroupScope::Queue`], `--group-scope queue`)
//!
//! A separately labelled variant. The default ([`GroupScope::Round`]) is
//! everything above. With `Queue` a free worker takes **the next `g`
//! sub-queries the discipline would serve, whatever their rounds**
//! ([`SchedQueue::pop_group_any`]): first the discipline's pick and the rest
//! of its round, then, while the group has room, the next round the
//! discipline picks, and so on. Why: at nprobe 220 a query probes a tenth of
//! all lists, so even unrelated queries share 45 to 53% of their list visits
//! (the shuffled control of the kernel benchmark gains 9 to 10%), and under
//! load the queue holds sub-queries of several rounds. Under round scope a
//! group is at most what is left of one round; under queue scope it is full
//! (`g`) whenever `g` sub-queries are waiting, which is when the tail forms.
//!
//! - **Order of the members**: the order of `g` consecutive
//!   [`SchedQueue::pop`]s. FIFO: the next `g` records in the queue.
//!   Round-SRPT / EDF: the unserved records of the root round, then those of
//!   the next root, … . So the *sequence* in which sub-queries leave the
//!   queue is exactly the discipline's, cut into runs of up to `g`: grouping
//!   never serves a sub-query ahead of one the discipline ranks before it.
//! - **No round starves.** The ageing bound of round-SRPT is a statement
//!   about that sequence (a round released at `t` with `r` unserved can only
//!   be passed by rounds released before `t + (r − 1)·age`), and the
//!   sequence is unchanged. FIFO and EDF serve in release order as before.
//! - **No waiting window**, as before: the group is what is queued at the
//!   instant of the dequeue. One record queued gives a group of one.
//! - **Timestamps.** All members share `t_dequeue` and `t_done` (the group's
//!   return; the same pessimism as above, now also across rounds: a round's
//!   member can wait for another round's sub-queries in its group). **Round
//!   latency is each member's own round's**: every member is booked to its
//!   own round, and the round completes at its last member's `t_done`.
//! - **Deadline drops are per member**, since members have different
//!   releases: a member dequeued past its own round's deadline is dropped
//!   (not searched, `t_done = t_dequeue`, `group = 1`), the others are
//!   answered together and record the number actually answered.
//! - Bounded work is unchanged: at most `g` sub-queries per call, and the
//!   engine's union cap applies to the group. `g = 1` is the plain worker.
//!
//! # Threads and shared state
//!
//! ```text
//!  dispatcher ──push──▶ Mutex<SchedQueue> + Condvar ──pop──▶ worker 0..c
//!      ▲                                                          │
//!      └──── inbox: Mutex<Vec<(release_ns, round)>> ◀─────────────┘
//!                   (burst mode: "round r finished, release r+1 at T")
//! ```
//!
//! The queue is a `std::sync::Mutex` + `Condvar`, not a lock-free queue. The
//! critical section is a pointer bump or a heap step (tens of nanoseconds),
//! there are only `c + 1 = 4` threads, and under a mutex the order of service
//! is exactly the discipline's, which is what the trace-driven simulation in
//! `scripts/analyze_load.py` assumes.
//! What the mutex cannot avoid is the cost of *waking* a parked worker; the
//! null engine measures it, and [`Idle::Spin`] removes it for comparison.

use crate::engine::{Engine, WorkRecord};
use crate::io::Matrix;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::io::Write;
use std::collections::binary_heap::PeekMut;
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
// Server policy: queue discipline and admission (T1; see the module docs)
// ---------------------------------------------------------------------------

/// Order in which workers take sub-queries off the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sched {
    /// Enqueue order.
    Fifo,
    /// The round with the fewest unserved sub-queries first (aged; Rein's
    /// Shortest Bottleneck First on one node with uniform cost).
    RoundSrpt,
    /// The round with the earliest deadline first.
    Edf,
}

impl Sched {
    pub fn as_str(self) -> &'static str {
        match self {
            Sched::Fifo => "fifo",
            Sched::RoundSrpt => "round-srpt",
            Sched::Edf => "edf",
        }
    }
}

/// What happens to a round at its release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    /// Every round is enqueued.
    None,
    /// A round whose estimated completion is past the deadline is rejected
    /// whole, at once.
    ShedRound,
}

impl Admit {
    pub fn as_str(self) -> &'static str {
        match self {
            Admit::None => "none",
            Admit::ShedRound => "shed-round",
        }
    }
}

/// Which queued sub-queries a grouped dequeue ([`RunCfg::group`] `> 1`) may
/// put in one group (module docs, "Grouped dequeue").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupScope {
    /// Only sub-queries of the round the discipline picked (the T4 baseline).
    #[default]
    Round,
    /// The next `g` sub-queries in discipline order, from any rounds.
    Queue,
}

impl GroupScope {
    pub fn as_str(self) -> &'static str {
        match self {
            GroupScope::Round => "round",
            GroupScope::Queue => "queue",
        }
    }
}

/// How a grouped dequeue ([`RunCfg::group`] `> 1`) sizes a group (module
/// docs, "Balanced groups").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSplit {
    /// Up to [`RunCfg::group`] queued sub-queries of the round: the T4
    /// baseline.
    Fixed,
    /// The picked round's sub-queries up to the next boundary of its
    /// balanced partition over the workers ([`balanced_take`]), at most
    /// [`RunCfg::group`].
    Balanced,
}

impl GroupSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            GroupSplit::Fixed => "fixed",
            GroupSplit::Balanced => "balanced",
        }
    }
}

/// The group cap of `--group balanced` when none is given: one pass of the
/// interleaved kernel.
pub const BALANCED_DEFAULT_CAP: usize = 4;

/// **The balanced split.** How many sub-queries a free worker takes from a
/// round of `w` whose next unserved sub-query is at position `pos`, with `c`
/// workers and groups of at most `cap`.
///
/// The round is cut, by position, into `min(c, w)` consecutive parts of
/// `⌈w/parts⌉` or `⌊w/parts⌋` sub-queries, the larger ones first; the
/// answer is the distance from `pos` to the end of the part it lies in. So
/// from a part boundary it is the whole part, and the parts
///
/// - are `min(c, w)` in number, sum to `w` and differ by at most one;
/// - never exceed `⌈w/c⌉`, the number of waves FIFO needs for the round.
///
/// If the largest part would exceed `cap` (a round wider than `c · cap`),
/// the round is cut into runs of `cap` instead, as a fixed group size does:
/// `min(cap, w − pos)`.
///
/// A pure function of its arguments: it reads no queue, no clock and no
/// worker state, so it cannot wait. Always in `1 ..= min(cap, w − pos)`.
pub fn balanced_take(w: usize, pos: usize, c: usize, cap: usize) -> usize {
    assert!(pos < w, "position {pos} is outside a round of {w}");
    assert!(c >= 1 && cap >= 1, "need a worker and a group of at least one");
    let parts = c.min(w);
    let (small, larger) = (w / parts, w % parts); // `larger` parts of `small + 1`, then the rest of `small`
    if small + (larger > 0) as usize > cap {
        return cap.min(w - pos);
    }
    let boundary = larger * (small + 1); // where the parts of `small` begin
    let end = if pos < boundary {
        (pos / (small + 1) + 1) * (small + 1)
    } else {
        boundary + ((pos - boundary) / small + 1) * small
    };
    end - pos
}

/// `age_ns` large enough that [`Sched::RoundSrpt`] is pure SRPT (fewest
/// unserved first, ties by release) for any run shorter than 2^40 ns ≈ 18
/// minutes, and small enough that `unserved × age` cannot overflow.
pub const SRPT_PURE_AGE_NS: u64 = 1 << 40;

/// Default ageing step of [`Sched::RoundSrpt`]: each unserved sub-query makes
/// a round count as released 10 ms later (about three service times at the
/// MS MARCO operating point). A round of width `w` can then be passed only by
/// rounds released less than `(w − 1) × 10 ms` after it.
pub const SRPT_DEFAULT_AGE_NS: u64 = 10_000_000;

/// One queued round (in dispersed mode: one sub-query): the heap entry.
/// Ordered by `key`, then by arrival sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Group {
    key: u64,
    seq: u64,
    /// Next record to hand out; `next..end` are the unserved ones.
    next: u32,
    end: u32,
    release_ns: u64,
}

/// The server's queue. All of its memory is reserved by
/// [`SchedQueue::with_capacity`]; `push_round` and `pop` never allocate as
/// long as no more than the reserved number of records / rounds are queued
/// (checked by the run through [`SchedQueue::capacity`]).
#[derive(Debug)]
pub struct SchedQueue {
    sched: Sched,
    /// SRPT: ageing step per unserved sub-query.
    age_ns: u64,
    /// EDF: relative deadline.
    deadline_ns: u64,
    fifo: VecDeque<u32>,
    heap: BinaryHeap<Reverse<Group>>,
    seq: u64,
    /// Sub-queries queued.
    len: usize,
}

impl SchedQueue {
    /// `n_records` bounds the sub-queries ever queued at once, `n_groups` the
    /// rounds (dispatch units). Only the structure the discipline uses is
    /// reserved.
    pub fn with_capacity(sched: Sched, n_records: usize, n_groups: usize, age_ns: u64, deadline_ns: u64) -> Self {
        let (fifo, heap) = match sched {
            Sched::Fifo => (VecDeque::with_capacity(n_records), BinaryHeap::new()),
            _ => (VecDeque::new(), BinaryHeap::with_capacity(n_groups)),
        };
        Self { sched, age_ns, deadline_ns, fifo, heap, seq: 0, len: 0 }
    }

    fn key(&self, release_ns: u64, unserved: u32) -> u64 {
        match self.sched {
            Sched::Fifo => 0,
            Sched::RoundSrpt => release_ns.saturating_add((unserved as u64).saturating_mul(self.age_ns)),
            Sched::Edf => release_ns.saturating_add(self.deadline_ns),
        }
    }

    /// Enqueue records `first .. first + len`, released together at `release_ns`.
    pub fn push_round(&mut self, release_ns: u64, first: u32, len: u32) {
        debug_assert!(len > 0);
        match self.sched {
            Sched::Fifo => self.fifo.extend(first..first + len),
            _ => {
                let g = Group { key: self.key(release_ns, len), seq: self.seq, next: first, end: first + len, release_ns };
                self.seq += 1;
                self.heap.push(Reverse(g));
            }
        }
        self.len += len as usize;
    }

    /// The next record to serve under the discipline.
    pub fn pop(&mut self) -> Option<u32> {
        let rec = match self.sched {
            Sched::Fifo => self.fifo.pop_front()?,
            _ => {
                let key_after = {
                    let g = &self.heap.peek()?.0;
                    self.key(g.release_ns, g.end - g.next - 1)
                };
                let mut top = self.heap.peek_mut()?;
                let rec = top.0.next;
                if rec + 1 == top.0.end {
                    PeekMut::pop(top);
                } else {
                    // The key falls or stays, so the entry is still the
                    // smallest: the sift-down on drop stops at the root.
                    top.0.next = rec + 1;
                    top.0.key = key_after;
                }
                rec
            }
        };
        self.len -= 1;
        Some(rec)
    }

    /// Sub-queries queued.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The next record to serve under the discipline **and up to `max − 1`
    /// more records of the same round that are queued right now** (T4,
    /// grouped dequeue). Fills `out` (cleared first) in service order and
    /// returns how many it took; 0 means the queue is empty. Never allocates
    /// as long as `out.capacity() >= max`.
    ///
    /// The group comes from the round the discipline picked and from nothing
    /// else: under FIFO the run of records at the head for which
    /// `same_round(first, record)` holds (a burst is enqueued contiguously,
    /// so that is the round's queued remainder); otherwise the unserved
    /// range of the heap's root. `pop_group(1, …)` is [`SchedQueue::pop`].
    pub fn pop_group(&mut self, max: usize, same_round: impl Fn(u32, u32) -> bool, out: &mut Vec<u32>) -> usize {
        self.pop_group_by(|_| max, same_round, out)
    }

    /// [`SchedQueue::pop_group`] with the size chosen **from the head
    /// record**: `max_of(first)` is called once, with the record the
    /// discipline serves next (under FIFO the head of the ring, otherwise
    /// the next unserved record of the heap's root), and at most that many
    /// records of its round are taken. This is how the balanced split
    /// ([`balanced_take`]) reads the round's width and the position inside
    /// it, under the same lock as the dequeue. An empty queue returns 0
    /// without calling `max_of`.
    pub fn pop_group_by(
        &mut self,
        max_of: impl FnOnce(u32) -> usize,
        same_round: impl Fn(u32, u32) -> bool,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        match self.sched {
            Sched::Fifo => {
                let Some(first) = self.fifo.pop_front() else { return 0 };
                let max = max_of(first);
                debug_assert!(max >= 1);
                out.push(first);
                while out.len() < max {
                    match self.fifo.front() {
                        Some(&rec) if same_round(first, rec) => {
                            self.fifo.pop_front();
                            out.push(rec);
                        }
                        _ => break,
                    }
                }
            }
            _ => {
                let Some(g) = self.heap.peek().map(|g| g.0) else { return 0 };
                let max = max_of(g.next);
                debug_assert!(max >= 1);
                let n = (max.min(u32::MAX as usize) as u32).min(g.end - g.next);
                let key_after = self.key(g.release_ns, g.end - g.next - n);
                let mut top = self.heap.peek_mut().expect("peeked above");
                out.extend(g.next..g.next + n);
                if g.next + n == g.end {
                    PeekMut::pop(top);
                } else {
                    // As in `pop`: the key falls or stays, the root stays the root.
                    top.0.next = g.next + n;
                    top.0.key = key_after;
                }
            }
        }
        self.len -= out.len();
        out.len()
    }

    /// The next `max` records to serve under the discipline, **whatever
    /// their rounds** (T4, [`GroupScope::Queue`]): exactly what `max`
    /// consecutive [`SchedQueue::pop`]s would return, in that order, taken
    /// at once. Fills `out` (cleared first) and returns how many it took: all
    /// that is queued when that is fewer than `max`, 0 for an empty queue.
    /// Never allocates as long as `out.capacity() >= max`.
    ///
    /// FIFO: the head of the ring. Round-SRPT / EDF: the unserved records of
    /// the root round, then (the root being exhausted and removed) those of
    /// the new root, until the group is full. Taking from a round can only
    /// lower its key, so within the call a round is never left for another
    /// before it is empty: the group is whole rounds in discipline order
    /// plus at most one partial round at its end.
    pub fn pop_group_any(&mut self, max: usize, out: &mut Vec<u32>) -> usize {
        debug_assert!(max >= 1);
        out.clear();
        match self.sched {
            Sched::Fifo => {
                let n = max.min(self.fifo.len());
                out.extend(self.fifo.drain(..n));
            }
            _ => {
                while out.len() < max {
                    let Some(g) = self.heap.peek().map(|g| g.0) else { break };
                    let n = ((max - out.len()).min(u32::MAX as usize) as u32).min(g.end - g.next);
                    let key_after = self.key(g.release_ns, g.end - g.next - n);
                    let mut top = self.heap.peek_mut().expect("peeked above");
                    out.extend(g.next..g.next + n);
                    if g.next + n == g.end {
                        PeekMut::pop(top);
                    } else {
                        // As in `pop`: the key falls or stays, the root stays the root.
                        top.0.next = g.next + n;
                        top.0.key = key_after;
                    }
                }
            }
        }
        self.len -= out.len();
        out.len()
    }

    /// Reserved size of the structure in use (records for FIFO, rounds otherwise).
    pub fn capacity(&self) -> usize {
        match self.sched {
            Sched::Fifo => self.fifo.capacity(),
            _ => self.heap.capacity(),
        }
    }
}

/// Estimated time from now until a round of `w` sub-queries would finish if
/// it joined `queued` sub-queries on `c` workers whose recent service time is
/// `ewma_service_ns`: everything ahead of it and the round itself, shared
/// among the workers.
pub fn completion_estimate_ns(queued: usize, w: u32, ewma_service_ns: u64, c: usize) -> u64 {
    ((queued as u128 + w as u128) * ewma_service_ns as u128 / c.max(1) as u128).min(u64::MAX as u128) as u64
}

/// The shedding rule: reject when something is queued and the time already
/// lost (`lag_ns`: release to decision) plus the estimate exceeds the
/// deadline. A round that finds the queue empty is always admitted (the
/// liveness rule of the module docs). A pure function of its arguments, so a
/// decision can be replayed from the recorded state.
pub fn shed_decision(queued: usize, w: u32, ewma_service_ns: u64, c: usize, lag_ns: u64, deadline_ns: u64) -> bool {
    queued > 0 && lag_ns.saturating_add(completion_estimate_ns(queued, w, ewma_service_ns, c)) > deadline_ns
}

/// One step of the service-time average: `e + (s − e) / 8`, in integers.
/// A zero average means "no sample yet" and is replaced by the sample.
pub fn ewma_step(ewma_ns: u64, sample_ns: u64) -> u64 {
    if ewma_ns == 0 {
        sample_ns
    } else {
        (ewma_ns as i64 + (sample_ns as i64 - ewma_ns as i64) / 8) as u64
    }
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
    /// The round deadline, relative to the round's release. If set, a query
    /// dequeued later than `t_intended + deadline` is dropped without being
    /// searched (flagged `dropped`; it still completes its round), unless
    /// [`RunCfg::serve_late`]. Also the key of [`Sched::Edf`] and the bound of
    /// [`Admit::ShedRound`].
    pub deadline_ns: Option<u64>,
    /// Keep serving queries that are past the deadline (no drops): the
    /// deadline then only orders (EDF) and admits (shed-round), and quality
    /// does not depend on load.
    pub serve_late: bool,
    pub sched: Sched,
    /// [`Sched::RoundSrpt`]: ageing step per unserved sub-query (module docs).
    pub srpt_age_ns: u64,
    pub admit: Admit,
    /// [`Admit::ShedRound`]: service-time estimate before the first
    /// completion (0 = none: admit until a service time has been observed).
    pub service_init_ns: u64,
    /// Grouped dequeue (T4): a worker takes up to this many queued
    /// sub-queries of one round at once and answers them with one
    /// [`Engine::search_round_counted`] call. 1 = one sub-query per dequeue,
    /// the path of every run before T4. Burst mode only when above 1.
    pub group: usize,
    /// Grouped dequeue: whether a group is taken from one round (the
    /// default, the T4 baseline) or from the whole queue in discipline
    /// order. Ignored when `group` is 1.
    pub group_scope: GroupScope,
    /// Grouped dequeue: `group` sub-queries per dequeue (the default), or
    /// the round's balanced split over the workers with `group` as the cap
    /// (module docs, "Balanced groups"; round scope only). Ignored when
    /// `group` is 1.
    pub group_split: GroupSplit,
    pub idle: Idle,
    /// macOS: raise worker and dispatcher threads to QOS_CLASS_USER_INTERACTIVE.
    pub qos: bool,
    /// Linux: pin worker `i` to core `base + i` and the dispatcher to
    /// `base + workers`.
    pub pin_base: Option<usize>,
}

impl RunCfg {
    pub fn new(workers: usize) -> Self {
        Self {
            workers,
            k: 10,
            warmup_ns: 0,
            deadline_ns: None,
            serve_late: false,
            sched: Sched::Fifo,
            srpt_age_ns: SRPT_DEFAULT_AGE_NS,
            admit: Admit::None,
            service_init_ns: 0,
            group: 1,
            group_scope: GroupScope::Round,
            group_split: GroupSplit::Fixed,
            idle: Idle::Park,
            qos: true,
            pin_base: None,
        }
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
    /// The round was rejected at release (admission control): never queued,
    /// `t_dequeue = t_done = t_enqueue` = the instant of the "busy" answer.
    pub shed: bool,
    pub warmup: bool,
    /// Sub-queries answered together with this one, itself included: 1
    /// without grouped dequeue, 0 for a shed record (never served). With
    /// `group > 1`, `t_dequeue` and `t_done` are the group's, shared by all
    /// its members.
    pub group: u32,
    /// Lists the group loaded (`GroupWork::list_loads`): the same number on
    /// every member. Equal to `work.lists_probed` for an ungrouped record.
    pub group_list_loads: u32,
    pub work: WorkRecord,
}

pub struct RunOutput {
    /// One record per sub-query, in [`Plan::queries`] order.
    pub records: Vec<Record>,
    /// Run start to last completion.
    pub elapsed_ns: u64,
    /// Whether the QoS / pin request succeeded on every thread.
    pub placement_ok: bool,
    /// (before, after) capacity of the queue (FIFO ring: records; round heap:
    /// rounds): equal means it never grew.
    pub queue_capacity: (usize, usize),
    /// Rounds rejected by admission control.
    pub shed_rounds: usize,
    /// The service-time average at the end of the run (0 unless shedding).
    pub ewma_service_ns: u64,
    /// (before, after) capacity of the release inbox.
    pub inbox_capacity: (usize, usize),
    /// Grouped dequeue: whether any worker's group buffer (record indices,
    /// query references) ended the run larger than it was allocated. Always
    /// false with `group = 1` (there are no such buffers).
    pub group_buffers_grew: bool,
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
    /// Written by the grouped worker only (0 = served ungrouped, or shed).
    group: AtomicU32,
    group_list_loads: AtomicU32,
    dropped: AtomicBool,
    shed: AtomicBool,
}

struct Shared {
    queue: Mutex<SchedQueue>,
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
    /// Admission control: moving average of completed service times (ns).
    ewma_service: AtomicU64,
    shed_rounds: AtomicUsize,
    /// Grouped dequeue: set by a worker whose group buffers grew.
    group_buffers_grew: AtomicBool,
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
                if let Some(rec) = q.pop() {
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
                if let Some(rec) = q.pop() {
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

        let expired =
            !cfg.serve_late && cfg.deadline_ns.is_some_and(|d| t_dequeue > slot.t_intended.load(Ordering::Relaxed) + d);
        let n_results = if expired {
            work = WorkRecord::default();
            0
        } else {
            engine.search(queries.row(qp.query_idx as usize), cfg.k, &mut scratch, &mut work)
        };
        let t_done = ns_since(epoch);
        if cfg.admit != Admit::None && !expired {
            // Only when admission needs it, so the baseline path is untouched.
            let mut e = sh.ewma_service.load(Ordering::Relaxed);
            while let Err(seen) = sh.ewma_service.compare_exchange_weak(
                e,
                ewma_step(e, t_done - t_dequeue),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                e = seen;
            }
        }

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

/// [`pop`] for grouped dequeue: fill `out` with the next sub-query and up to
/// `max − 1` more queued sub-queries: of its round ([`SchedQueue::pop_group`];
/// with [`GroupSplit::Balanced`] only up to the round's next part boundary,
/// [`balanced_take`]) or, with [`GroupScope::Queue`], of any round in
/// discipline order ([`SchedQueue::pop_group_any`]).
/// Returns false once the queue is empty *and* the dispatcher has finished.
/// It blocks (or spins) only while the queue is **empty**: with one record
/// queued it returns a group of one at once.
fn pop_group(sh: &Shared, cfg: &RunCfg, plan: &Plan, out: &mut Vec<u32>) -> bool {
    let (idle, max, workers) = (cfg.idle, cfg.group, cfg.workers);
    let same_round = |a: u32, b: u32| plan.queries[a as usize].round_gid == plan.queries[b as usize].round_gid;
    // The balanced split: the head record's round and its position in it.
    let part = |first: u32| {
        let round = &plan.rounds[plan.queries[first as usize].round_gid as usize];
        balanced_take(round.len as usize, (first - round.first_rec) as usize, workers, max)
    };
    let take = |q: &mut SchedQueue, out: &mut Vec<u32>| match (cfg.group_scope, cfg.group_split) {
        (GroupScope::Round, GroupSplit::Fixed) => q.pop_group(max, same_round, out),
        (GroupScope::Round, GroupSplit::Balanced) => q.pop_group_by(part, same_round, out),
        (GroupScope::Queue, _) => q.pop_group_any(max, out),
    };
    match idle {
        Idle::Park => {
            let mut q = sh.queue.lock().unwrap();
            loop {
                let n = take(&mut q, out);
                if n > 0 {
                    sh.queued.fetch_sub(n, Ordering::Relaxed);
                    return true;
                }
                if sh.shutdown.load(Ordering::Relaxed) {
                    return false;
                }
                q = sh.cv.wait(q).unwrap();
            }
        }
        Idle::Spin => loop {
            let shutting_down = sh.shutdown.load(Ordering::Relaxed);
            if sh.queued.load(Ordering::Relaxed) > 0 || shutting_down {
                let mut q = sh.queue.lock().unwrap();
                let n = take(&mut q, out);
                if n > 0 {
                    sh.queued.fetch_sub(n, Ordering::Relaxed);
                    return true;
                }
                if shutting_down {
                    return false;
                }
            }
            std::hint::spin_loop();
        },
    }
}

/// The worker of grouped dequeue (`cfg.group > 1`, burst mode): like
/// [`worker_loop`], but each dequeue is a group of up to `cfg.group`
/// sub-queries of one round (or, with [`GroupScope::Queue`], of any rounds:
/// [`serve_cross_round_group`]), answered by one
/// [`Engine::search_round_counted`] call. See "Grouped dequeue" in the module
/// docs for what the timestamps of a grouped record mean.
fn worker_loop_grouped<E: Engine>(sh: &Shared, ready: &Barrier, engine: &E, queries: &Matrix, plan: &Plan, cfg: &RunCfg, wid: u32) {
    place_thread(&sh.placement_ok, cfg, wid as usize);
    let g = cfg.group;
    let mut scratch = engine.new_scratch();
    // The group's buffers, sized once: nothing below allocates.
    let mut recs: Vec<u32> = Vec::with_capacity(g);
    let mut qrefs: Vec<&[f32]> = Vec::with_capacity(g);
    let mut works = vec![WorkRecord::default(); g];
    let mut counts = vec![0u32; g];
    // Cross-round groups only: the members dropped at the dequeue.
    let mut late: Vec<u32> = Vec::with_capacity(if cfg.group_scope == GroupScope::Queue { g } else { 0 });
    let caps = (recs.capacity(), qrefs.capacity(), late.capacity());
    ready.wait();
    while pop_group(sh, cfg, plan, &mut recs) {
        let epoch = *sh.epoch.get().expect("epoch set before any dispatch");
        let t_dequeue = ns_since(epoch);
        if cfg.group_scope == GroupScope::Queue {
            serve_cross_round_group(sh, engine, queries, plan, cfg, wid, t_dequeue, &mut scratch, &mut recs, &mut late, &mut qrefs, &mut works, &mut counts);
            continue;
        }
        let n = recs.len();
        let round = plan.queries[recs[0] as usize].round_gid as usize;

        // One round, one release: every member has the same intended time,
        // so the group expires together or not at all.
        let t_intended = sh.slots[recs[0] as usize].t_intended.load(Ordering::Relaxed);
        let expired = !cfg.serve_late && cfg.deadline_ns.is_some_and(|d| t_dequeue > t_intended + d);
        let group_work = if expired {
            works[..n].fill(WorkRecord::default());
            counts[..n].fill(0);
            crate::engine::GroupWork::default()
        } else {
            qrefs.clear();
            qrefs.extend(recs.iter().map(|&rec| queries.row(plan.queries[rec as usize].query_idx as usize)));
            engine.search_round_counted(&qrefs, cfg.k, &mut scratch, &mut works[..n], &mut counts[..n])
        };
        let t_done = ns_since(epoch);
        if cfg.admit != Admit::None && !expired {
            // The average stays per sub-query: n samples of the group's
            // service time shared equally.
            let sample = (t_done - t_dequeue) / n as u64;
            for _ in 0..n {
                let mut e = sh.ewma_service.load(Ordering::Relaxed);
                while let Err(seen) =
                    sh.ewma_service.compare_exchange_weak(e, ewma_step(e, sample), Ordering::Relaxed, Ordering::Relaxed)
                {
                    e = seen;
                }
            }
        }

        for (i, &rec) in recs.iter().enumerate() {
            let (slot, work) = (&sh.slots[rec as usize], &works[i]);
            slot.t_dequeue.store(t_dequeue, Ordering::Relaxed);
            slot.t_done.store(t_done, Ordering::Relaxed);
            slot.worker.store(wid, Ordering::Relaxed);
            slot.n_results.store(counts[i], Ordering::Relaxed);
            slot.dropped.store(expired, Ordering::Relaxed);
            slot.group.store(n as u32, Ordering::Relaxed);
            slot.group_list_loads.store(group_work.list_loads, Ordering::Relaxed);
            slot.lists_probed.store(work.lists_probed, Ordering::Relaxed);
            slot.codes_scanned.store(work.codes_scanned, Ordering::Relaxed);
            slot.largest_list.store(work.largest_list, Ordering::Relaxed);
            slot.candidates.store(work.candidates, Ordering::Relaxed);
            slot.tier2_reads.store(work.tier2_reads, Ordering::Relaxed);
            slot.centroid_ns.store(work.centroid_ns, Ordering::Relaxed);
            slot.lut_ns.store(work.lut_ns, Ordering::Relaxed);
            slot.scan_ns.store(work.scan_ns, Ordering::Relaxed);
            slot.rerank_ns.store(work.rerank_ns, Ordering::Relaxed);
        }

        // Round bookkeeping as in `worker_loop`, for n members at once
        // (grouping is burst-only, so there always is a round to chain).
        sh.round_done_max[round].fetch_max(t_done, Ordering::SeqCst);
        if sh.round_remaining[round].fetch_sub(n as u32, Ordering::SeqCst) == n as u32 && plan.rounds[round].has_next {
            let round_done = sh.round_done_max[round].load(Ordering::SeqCst);
            let release = round_done + plan.rounds[round + 1].think_before_ns;
            let mut inbox = sh.inbox.lock().unwrap();
            inbox.push((release, round as u32 + 1)); // capacity reserved: no allocation
            sh.inbox_len.store(inbox.len(), Ordering::Release);
        }
    }
    if (recs.capacity(), qrefs.capacity(), late.capacity()) != caps {
        sh.group_buffers_grew.store(true, Ordering::Relaxed);
    }
}

/// Book one finished (or dropped) sub-query to its round, and release the
/// task's next round when it was the round's last: the bookkeeping of
/// [`worker_loop`], for a member of a cross-round group.
fn finish_member(sh: &Shared, plan: &Plan, rec: u32, t_done: u64) {
    let round = plan.queries[rec as usize].round_gid as usize;
    // Published before the decrement, so whoever takes the counter to zero
    // reads the true maximum.
    sh.round_done_max[round].fetch_max(t_done, Ordering::SeqCst);
    if sh.round_remaining[round].fetch_sub(1, Ordering::SeqCst) == 1 && plan.rounds[round].has_next {
        let round_done = sh.round_done_max[round].load(Ordering::SeqCst);
        let release = round_done + plan.rounds[round + 1].think_before_ns;
        let mut inbox = sh.inbox.lock().unwrap();
        inbox.push((release, round as u32 + 1)); // capacity reserved: no allocation
        sh.inbox_len.store(inbox.len(), Ordering::Release);
    }
}

/// One dequeue of [`GroupScope::Queue`]: `recs` holds up to `g` sub-queries
/// in discipline order, possibly of several rounds, taken at `t_dequeue`.
/// Members past their own round's deadline are dropped (moved to `late`);
/// the others are answered by one [`Engine::search_round_counted`] call and
/// complete together. Every member is booked to **its own** round. Allocates
/// nothing: every buffer was sized for `g` by the caller.
#[allow(clippy::too_many_arguments)]
fn serve_cross_round_group<'q, E: Engine>(
    sh: &Shared,
    engine: &E,
    queries: &'q Matrix,
    plan: &Plan,
    cfg: &RunCfg,
    wid: u32,
    t_dequeue: u64,
    scratch: &mut E::Scratch,
    recs: &mut Vec<u32>,
    late: &mut Vec<u32>,
    qrefs: &mut Vec<&'q [f32]>,
    works: &mut [WorkRecord],
    counts: &mut [u32],
) {
    late.clear();
    if let Some(d) = cfg.deadline_ns.filter(|_| !cfg.serve_late) {
        recs.retain(|&rec| {
            let expired = t_dequeue > sh.slots[rec as usize].t_intended.load(Ordering::Relaxed) + d;
            if expired {
                late.push(rec);
            }
            !expired
        });
    }
    // A dropped member is not served: it completes at the dequeue, alone.
    for &rec in late.iter() {
        let slot = &sh.slots[rec as usize];
        slot.t_dequeue.store(t_dequeue, Ordering::Relaxed);
        slot.t_done.store(t_dequeue, Ordering::Relaxed);
        slot.worker.store(wid, Ordering::Relaxed);
        slot.dropped.store(true, Ordering::Relaxed);
        slot.group.store(1, Ordering::Relaxed);
        finish_member(sh, plan, rec, t_dequeue);
    }
    let n = recs.len();
    if n == 0 {
        return;
    }
    qrefs.clear();
    qrefs.extend(recs.iter().map(|&rec| queries.row(plan.queries[rec as usize].query_idx as usize)));
    let group_work = engine.search_round_counted(qrefs, cfg.k, scratch, &mut works[..n], &mut counts[..n]);
    let epoch = *sh.epoch.get().expect("epoch set before any dispatch");
    let t_done = ns_since(epoch);
    if cfg.admit != Admit::None {
        // Per sub-query, as in the round-scope worker.
        let sample = (t_done - t_dequeue) / n as u64;
        for _ in 0..n {
            let mut e = sh.ewma_service.load(Ordering::Relaxed);
            while let Err(seen) =
                sh.ewma_service.compare_exchange_weak(e, ewma_step(e, sample), Ordering::Relaxed, Ordering::Relaxed)
            {
                e = seen;
            }
        }
    }
    for (i, &rec) in recs.iter().enumerate() {
        let (slot, work) = (&sh.slots[rec as usize], &works[i]);
        slot.t_dequeue.store(t_dequeue, Ordering::Relaxed);
        slot.t_done.store(t_done, Ordering::Relaxed);
        slot.worker.store(wid, Ordering::Relaxed);
        slot.n_results.store(counts[i], Ordering::Relaxed);
        slot.dropped.store(false, Ordering::Relaxed);
        slot.group.store(n as u32, Ordering::Relaxed);
        slot.group_list_loads.store(group_work.list_loads, Ordering::Relaxed);
        slot.lists_probed.store(work.lists_probed, Ordering::Relaxed);
        slot.codes_scanned.store(work.codes_scanned, Ordering::Relaxed);
        slot.largest_list.store(work.largest_list, Ordering::Relaxed);
        slot.candidates.store(work.candidates, Ordering::Relaxed);
        slot.tier2_reads.store(work.tier2_reads, Ordering::Relaxed);
        slot.centroid_ns.store(work.centroid_ns, Ordering::Relaxed);
        slot.lut_ns.store(work.lut_ns, Ordering::Relaxed);
        slot.scan_ns.store(work.scan_ns, Ordering::Relaxed);
        slot.rerank_ns.store(work.rerank_ns, Ordering::Relaxed);
    }
    // After every member's record is written: a round may complete here and
    // its successor be released.
    for &rec in recs.iter() {
        finish_member(sh, plan, rec, t_done);
    }
}

/// Stamp records `first .. first + len` with intended time `t` and enqueue
/// them, or reject the round (admission control). Returns `Ok(())` if it was
/// enqueued and `Err(t)` with the instant of the rejection otherwise.
fn dispatch(sh: &Shared, epoch: Instant, cfg: &RunCfg, t_intended: u64, first: u32, len: u32) -> Result<(), u64> {
    // One clock read for the whole burst: how late the generator itself was.
    let t_enqueue = ns_since(epoch);
    for rec in first..first + len {
        let slot = &sh.slots[rec as usize];
        slot.t_intended.store(t_intended, Ordering::Relaxed);
        slot.t_enqueue.store(t_enqueue, Ordering::Relaxed);
    }
    let admitted = {
        let mut q = sh.queue.lock().unwrap();
        // Decided under the queue lock: the queue length is exact.
        let shed = cfg.admit == Admit::ShedRound
            && shed_decision(
                q.len(),
                len,
                sh.ewma_service.load(Ordering::Relaxed),
                cfg.workers,
                t_enqueue.saturating_sub(t_intended),
                cfg.deadline_ns.expect("checked in run"),
            );
        if !shed {
            q.push_round(t_intended, first, len); // capacity reserved: no allocation
            sh.queued.fetch_add(len as usize, Ordering::Relaxed);
        }
        !shed
    };
    if !admitted {
        for rec in first..first + len {
            let slot = &sh.slots[rec as usize];
            slot.t_dequeue.store(t_enqueue, Ordering::Relaxed);
            slot.t_done.store(t_enqueue, Ordering::Relaxed);
            slot.shed.store(true, Ordering::Relaxed);
        }
        sh.shed_rounds.fetch_add(1, Ordering::Relaxed);
        return Err(t_enqueue);
    }
    if cfg.idle == Idle::Park {
        if len == 1 { sh.cv.notify_one() } else { sh.cv.notify_all() }
    }
    Ok(())
}

/// The generator thread. Walks the precomputed schedule, and in burst mode
/// also releases follow-up rounds reported by the workers. Returns when every
/// round (burst) or sub-query (dispersed) has been enqueued.
fn dispatcher_loop(sh: &Shared, epoch: Instant, plan: &Plan, cfg: &RunCfg) {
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
        let outcome = dispatch(sh, epoch, cfg, t, first, len);
        if take_release {
            pending.pop();
        } else {
            next_event += 1;
        }
        if let Err(t_rejected) = outcome {
            // The agent got its "busy" answer at once; its next round follows
            // a think time later, like after any other completed round.
            // (Admission is burst-only, so `first` starts a round.)
            let g = plan.queries[first as usize].round_gid as usize;
            if plan.rounds[g].has_next {
                pending.push(Reverse((t_rejected + plan.rounds[g + 1].think_before_ns, g as u32 + 1)));
            }
        }
        released += 1;
    }
}

impl Shared {
    /// The state of a run of `plan`, before anything is enqueued: every
    /// structure at its final capacity.
    fn new(plan: &Plan, cfg: &RunCfg) -> Shared {
        let n = plan.n_queries();
        // Dispatch units: rounds in burst mode, single sub-queries when dispersed.
        let n_groups = match plan.mode {
            Mode::Burst => plan.rounds.len(),
            Mode::Dispersed => n,
        };
        Shared {
            queue: Mutex::new(SchedQueue::with_capacity(cfg.sched, n, n_groups, cfg.srpt_age_ns, cfg.deadline_ns.unwrap_or(0))),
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
            ewma_service: AtomicU64::new(cfg.service_init_ns),
            shed_rounds: AtomicUsize::new(0),
            group_buffers_grew: AtomicBool::new(false),
        }
    }
}

/// The records of a finished run, in [`Plan::queries`] order.
fn records_of(sh: &Shared, cfg: &RunCfg) -> Vec<Record> {
    sh.slots
        .iter()
        .map(|s| {
            let t_intended_ns = s.t_intended.load(Ordering::Relaxed);
            let (shed, group) = (s.shed.load(Ordering::Relaxed), s.group.load(Ordering::Relaxed));
            Record {
                t_intended_ns,
                t_enqueue_ns: s.t_enqueue.load(Ordering::Relaxed),
                t_dequeue_ns: s.t_dequeue.load(Ordering::Relaxed),
                t_done_ns: s.t_done.load(Ordering::Relaxed),
                worker: s.worker.load(Ordering::Relaxed),
                n_results: s.n_results.load(Ordering::Relaxed),
                dropped: s.dropped.load(Ordering::Relaxed),
                shed,
                warmup: t_intended_ns < cfg.warmup_ns,
                // The plain worker does not write the two group fields: a
                // record it served is a group of one that loaded its own lists.
                group: if shed { 0 } else { group.max(1) },
                group_list_loads: if group == 0 {
                    s.lists_probed.load(Ordering::Relaxed)
                } else {
                    s.group_list_loads.load(Ordering::Relaxed)
                },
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
        .collect()
}

/// Run `plan` against `engine` and return one record per sub-query.
///
/// Blocks until every sub-query has completed. The calling thread becomes the
/// dispatcher; `cfg.workers` scoped threads are the server.
pub fn run<E: Engine>(engine: &E, queries: &Matrix, plan: &Plan, cfg: &RunCfg) -> RunOutput {
    // `group = 1` never enters the grouped worker: the path of every run
    // before T4, instruction for instruction.
    run_with(engine, queries, plan, cfg, cfg.group > 1)
}

/// [`run`] with the choice of worker loop made explicit (`grouped` = the
/// grouped-dequeue worker even for `group = 1`), so a test can check that
/// the grouped worker with groups of one is the plain one.
fn run_with<E: Engine>(engine: &E, queries: &Matrix, plan: &Plan, cfg: &RunCfg, grouped: bool) -> RunOutput {
    assert!(cfg.workers > 0, "need at least one worker");
    assert!(cfg.group >= 1, "group size must be at least 1");
    assert!(cfg.group == 1 || plan.mode == Mode::Burst, "grouped dequeue takes sub-queries of one round: burst mode only");
    assert!(
        cfg.group_split == GroupSplit::Fixed || cfg.group_scope == GroupScope::Round,
        "the balanced split cuts one round: round scope only"
    );
    assert!(cfg.sched != Sched::Edf || cfg.deadline_ns.is_some(), "EDF needs a deadline");
    assert!(cfg.admit == Admit::None || cfg.deadline_ns.is_some(), "admission control needs a deadline");
    assert!(cfg.admit == Admit::None || plan.mode == Mode::Burst, "admission control is per round: burst mode only");
    let sh = Shared::new(plan, cfg);
    let queue_cap_before = sh.queue.lock().unwrap().capacity();
    let inbox_cap_before = sh.inbox.lock().unwrap().capacity();
    let ready = Barrier::new(cfg.workers + 1);

    std::thread::scope(|s| {
        for wid in 0..cfg.workers {
            let (sh, ready) = (&sh, &ready);
            if grouped {
                s.spawn(move || worker_loop_grouped(sh, ready, engine, queries, plan, cfg, wid as u32));
            } else {
                s.spawn(move || worker_loop(sh, ready, engine, queries, plan, cfg, wid as u32));
            }
        }
        place_thread(&sh.placement_ok, cfg, cfg.workers);
        ready.wait();
        let epoch = Instant::now();
        sh.epoch.set(epoch).expect("epoch set once");

        dispatcher_loop(&sh, epoch, plan, cfg);

        // Everything is enqueued. Workers drain the queue, then exit. The
        // flag is set under the queue lock so a worker cannot check it, miss
        // it, and then park forever.
        {
            let _q = sh.queue.lock().unwrap();
            sh.shutdown.store(true, Ordering::Relaxed);
        }
        sh.cv.notify_all();
    });

    let records = records_of(&sh, cfg);
    let last_done = records.iter().map(|r| r.t_done_ns).max().unwrap_or(0);
    RunOutput {
        records,
        elapsed_ns: last_done.max(1),
        placement_ok: sh.placement_ok.load(Ordering::Relaxed),
        queue_capacity: (queue_cap_before, sh.queue.lock().unwrap().capacity()),
        inbox_capacity: (inbox_cap_before, sh.inbox.lock().unwrap().capacity()),
        shed_rounds: sh.shed_rounds.load(Ordering::Relaxed),
        ewma_service_ns: sh.ewma_service.load(Ordering::Relaxed),
        group_buffers_grew: sh.group_buffers_grew.load(Ordering::Relaxed),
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
lists_probed,codes_scanned,largest_list,centroid_ns,scan_ns,lut_ns,candidates,tier2_reads,rerank_ns,shed,\
group,group_list_loads";

/// One CSV row per sub-query. `task` is the run-unique task instance;
/// `task_id` is the id from tasks.jsonl (instances repeat it when the task
/// list is cycled). `think_before_ns` is the think time before the row's round.
/// `shed` = 1 for the sub-queries of a round rejected by admission control.
/// `group` = how many sub-queries were answered together with the row's
/// (itself included; 1 without `--group`, 0 if shed); rows of one group share
/// `worker`, `t_dequeue_ns` and `t_done_ns`. `group_list_loads` = the lists
/// that group loaded (the row's own `lists_probed` when ungrouped).
pub fn write_csv<W: Write>(w: &mut W, plan: &Plan, tasks: &[Task], records: &[Record]) -> std::io::Result<()> {
    assert_eq!(plan.n_queries(), records.len());
    writeln!(w, "{CSV_HEADER}")?;
    for (qp, r) in plan.queries.iter().zip(records) {
        let id = &tasks[plan.task_src[qp.task as usize] as usize].id;
        // Ids are free text: keep the CSV one-field-per-comma.
        let id: String = id.chars().map(|ch| if matches!(ch, ',' | '"' | '\n' | '\r') { '_' } else { ch }).collect();
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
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
            r.work.rerank_ns,
            r.shed as u8,
            r.group,
            r.group_list_loads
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

    // --- T1: queue disciplines ------------------------------------------------

    /// Push `(release, first, len)` rounds, then drain.
    fn drain(q: &mut SchedQueue) -> Vec<u32> {
        std::iter::from_fn(|| q.pop()).collect()
    }

    fn queue(sched: Sched, age_ns: u64, deadline_ns: u64) -> SchedQueue {
        SchedQueue::with_capacity(sched, 64, 16, age_ns, deadline_ns)
    }

    #[test]
    fn fifo_serves_in_enqueue_order() {
        let mut q = queue(Sched::Fifo, 0, 0);
        q.push_round(100, 0, 3); // round A: records 0..3
        q.push_round(50, 3, 2); // round B, enqueued later (its earlier release is irrelevant to FIFO)
        assert_eq!(q.len(), 5);
        assert_eq!(q.pop(), Some(0));
        q.push_round(200, 5, 1);
        assert_eq!(drain(&mut q), vec![1, 2, 3, 4, 5]);
        assert!(q.is_empty() && q.pop().is_none());
    }

    #[test]
    fn round_srpt_serves_the_round_with_the_fewest_unserved_first() {
        // Pure SRPT. A: 4 sub-queries (records 0..4), B: 2 (4..6), C: 3 (6..9).
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        q.push_round(0, 0, 4);
        q.push_round(10, 4, 2);
        q.push_round(20, 6, 3);
        // B (2) first, whole; then C (3); then A (4). Rounds are not interleaved.
        assert_eq!(drain(&mut q), vec![4, 5, 6, 7, 8, 0, 1, 2, 3]);

        // The count is of *unserved* sub-queries: once A has had two of its
        // four served it has 2 left and beats a newly arrived round of 3 …
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        q.push_round(0, 0, 4);
        assert_eq!((q.pop(), q.pop()), (Some(0), Some(1)));
        q.push_round(30, 4, 3);
        // … but not a round of 1, which jumps in; A then resumes, and the
        // round of 3 goes last.
        q.push_round(40, 7, 1);
        assert_eq!(drain(&mut q), vec![7, 2, 3, 4, 5, 6]);

        // Ties go to the round released first, whatever the push order.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        q.push_round(500, 0, 2);
        q.push_round(100, 2, 2);
        assert_eq!(drain(&mut q), vec![2, 3, 0, 1]);
        // Same release too: the one pushed first.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        q.push_round(100, 0, 2);
        q.push_round(100, 2, 2);
        assert_eq!(drain(&mut q), vec![0, 1, 2, 3]);
    }

    #[test]
    fn edf_serves_the_earliest_deadline_first() {
        // One relative deadline: earliest release = earliest deadline,
        // whatever the widths and the push order.
        let mut q = queue(Sched::Edf, 0, 1_000);
        q.push_round(300, 0, 1); // deadline 1300
        q.push_round(100, 1, 3); // deadline 1100
        q.push_round(200, 4, 2); // deadline 1200
        assert_eq!(drain(&mut q), vec![1, 2, 3, 4, 5, 0]);
        // Equal deadlines: push order.
        let mut q = queue(Sched::Edf, 0, 1_000);
        q.push_round(100, 0, 2);
        q.push_round(100, 2, 1);
        assert_eq!(drain(&mut q), vec![0, 1, 2]);
    }

    #[test]
    fn uniform_width_makes_all_three_disciplines_identical() {
        // The finding that decides what T1 can gain: with one width (and
        // rounds pushed in release order, as the dispatcher does), FIFO, SRPT
        // (pure or aged) and EDF hand out records in exactly the same order,
        // under any interleaving of arrivals and services.
        let mut rng = Rng::new(5);
        for w in [1u32, 4, 8] {
            let mut qs = [
                queue(Sched::Fifo, 0, 0),
                queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0),
                queue(Sched::RoundSrpt, 7, 0),
                queue(Sched::Edf, 0, 12_345),
            ];
            let (mut t, mut next_rec, mut pushed) = (0u64, 0u32, 0);
            let mut orders: [Vec<u32>; 4] = Default::default();
            while pushed < 16 || !qs[0].is_empty() {
                if pushed < 16 && (qs[0].is_empty() || rng.below(3) == 0) {
                    t += rng.below(50) as u64; // may repeat a release time
                    qs.iter_mut().for_each(|q| q.push_round(t, next_rec, w));
                    next_rec += w;
                    pushed += 1;
                } else {
                    for (q, o) in qs.iter_mut().zip(orders.iter_mut()) {
                        o.push(q.pop().unwrap());
                    }
                }
            }
            assert_eq!(orders[0].len(), 16 * w as usize);
            assert!(orders.iter().all(|o| *o == orders[0]), "w = {w}: the disciplines disagree");
        }
    }

    #[test]
    fn aged_srpt_cannot_starve_a_wide_round() {
        // A wide round X (8 sub-queries, released at 0) faces an endless
        // stream of narrow rounds (2 sub-queries), one released every 1,000
        // ns, and two records are served per arrival: the narrow rounds alone
        // saturate the server.
        let feed = |q: &mut SchedQueue, steps: usize| -> Vec<(u64, u32)> {
            q.push_round(0, 0, 8);
            let mut served = Vec::new(); // (time, record)
            for i in 0..steps {
                let t = 1_000 * (i as u64 + 1);
                q.push_round(t, 8 + 2 * i as u32, 2);
                for _ in 0..2 {
                    served.push((t, q.pop().unwrap()));
                }
            }
            served
        };
        // Pure SRPT starves X for as long as the stream lasts.
        let mut pure = SchedQueue::with_capacity(Sched::RoundSrpt, 0, 2_048, SRPT_PURE_AGE_NS, 0);
        assert!(feed(&mut pure, 1_000).iter().all(|&(_, rec)| rec >= 8), "pure SRPT should not have reached X");

        // Aged, 500 ns per unserved sub-query: X's key is 0 + 8 × 500 = 4,000.
        // A narrow round released at t has key t + 1,000 (then t + 500), so
        // the rounds released at 1,000 and 2,000 pass X; the one released at
        // 3,000 ties with X and loses (X arrived first). That is within the
        // bound t < release(X) + (8 − 1) × 500 = 3,500. X is then served whole.
        let age = 500;
        let mut aged = SchedQueue::with_capacity(Sched::RoundSrpt, 0, 2_048, age, 0);
        let served = feed(&mut aged, 1_000);
        let x_last = served.iter().rposition(|&(_, rec)| rec < 8).expect("X was served");
        let x_first = served.iter().position(|&(_, rec)| rec < 8).unwrap();
        assert_eq!(served[x_first..=x_last].iter().map(|&(_, rec)| rec).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        // Nothing released after the bound was served before X finished.
        let bound = (8 - 1) * age;
        for &(_, rec) in &served[..x_first] {
            let release = 1_000 * ((rec as u64 - 8) / 2 + 1);
            assert!(release < bound, "a round released at {release} passed X (bound {bound})");
        }
        assert_eq!(x_first, 4, "two narrow rounds (released at 1,000 and 2,000) pass, then X");
        assert_eq!(aged.capacity(), 2_048, "the round heap never grew");
    }

    // --- T1: admission control ------------------------------------------------

    #[test]
    fn shedding_is_a_pure_function_of_the_state() {
        // (queued + w) × ewma ÷ c: 10 queued + 8 of its own, 3 ms each, 3 workers = 18 ms.
        assert_eq!(completion_estimate_ns(10, 8, 3_000_000, 3), 18_000_000);
        assert_eq!(completion_estimate_ns(0, 8, 3_000_000, 3), 8_000_000);
        assert_eq!(completion_estimate_ns(5, 4, 0, 3), 0); // no service sample yet: admit
        // Strictly past the deadline sheds; on it, admits.
        assert!(!shed_decision(10, 8, 3_000_000, 3, 0, 18_000_000));
        assert!(shed_decision(10, 8, 3_000_000, 3, 0, 17_999_999));
        // Time already lost between release and decision counts.
        assert!(shed_decision(10, 8, 3_000_000, 3, 1, 18_000_000));
        // An empty queue admits whatever the estimate says: otherwise an
        // inflated average could never come down (nothing would be served).
        assert!(!shed_decision(0, 8, 1_000_000_000, 3, 0, 1));
        assert!(shed_decision(1, 8, 1_000_000_000, 3, 0, 1));
        // Monotone in every input, and the same answer every time.
        for queued in 1..40 {
            for w in [1u32, 4, 8] {
                let a = shed_decision(queued, w, 2_500_000, 3, 100, 20_000_000);
                assert_eq!(a, shed_decision(queued, w, 2_500_000, 3, 100, 20_000_000));
                assert_eq!(a, 100 + (queued as u64 + w as u64) * 2_500_000 / 3 > 20_000_000);
                if a {
                    assert!(shed_decision(queued + 1, w, 2_500_000, 3, 100, 20_000_000));
                    assert!(shed_decision(queued, w + 1, 2_500_000, 3, 100, 20_000_000));
                    assert!(shed_decision(queued, w, 2_600_000, 3, 100, 20_000_000));
                    assert!(!shed_decision(queued, w, 2_500_000, 3, 100, u64::MAX));
                }
            }
        }
        // The moving average: first sample replaces "none", then 1/8 steps, both directions.
        assert_eq!(ewma_step(0, 800), 800);
        assert_eq!(ewma_step(800, 1_600), 900);
        assert_eq!(ewma_step(800, 0), 700);
        assert_eq!(ewma_step(800, 800), 800);
    }

    #[test]
    fn shed_rounds_are_recorded_whole_and_the_task_goes_on() {
        // 200 µs service known in advance, 2 workers, rounds of 4: an empty
        // queue predicts (0 + 4) × 200 ÷ 2 = 400 µs.
        let tasks = synthetic_tasks(40, 3, 4, 10, 2);
        let think = 50_000u64;
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 8_000.0, 40, Think::Fixed(think)));
        let engine = NullEngine::new(Duration::from_micros(200));
        let shed_cfg = |deadline_ns| RunCfg {
            admit: Admit::ShedRound,
            deadline_ns: Some(deadline_ns),
            serve_late: true,
            service_init_ns: 200_000,
            ..RunCfg::new(2)
        };

        // A deadline no round can meet (even an empty queue predicts 400 µs):
        // a round is admitted only when it finds the queue empty (the
        // liveness rule), everything else is shed, and the answer is immediate.
        let out = run(&engine, &dummy_queries(10), &p, &shed_cfg(1));
        assert!(!out.records[p.events[0].first_rec as usize].shed, "the first round finds an empty queue");
        assert!(out.shed_rounds > 0 && out.shed_rounds < p.rounds.len(), "shed {} of {}", out.shed_rounds, p.rounds.len());
        for r in out.records.iter().filter(|r| r.shed) {
            assert!(!r.dropped && r.n_results == 0);
            assert!(r.t_dequeue_ns == r.t_enqueue_ns && r.t_done_ns == r.t_enqueue_ns);
        }
        // The task still walks its rounds: after a rejection the next one is
        // released one think time later, as after any completed round.
        let mut followed = 0;
        for (g, r) in p.rounds.iter().enumerate().filter(|(_, r)| r.round_idx > 0) {
            let prev = &out.records[p.rounds[g - 1].first_rec as usize];
            if prev.shed {
                assert_eq!(out.records[r.first_rec as usize].t_intended_ns, prev.t_done_ns + think);
                followed += 1;
            }
        }
        assert!(followed > 0, "no shed round had a successor to check");

        // A generous deadline: nothing is shed and the run is an ordinary one.
        let out = run(&engine, &dummy_queries(10), &p, &shed_cfg(10_000_000_000));
        assert_eq!(out.shed_rounds, 0);
        assert!(out.records.iter().all(|r| !r.shed && r.t_done_ns > r.t_dequeue_ns));
        assert!(out.ewma_service_ns >= 200_000);

        // In between (overload: 8,000 QPS offered to a 10,000 QPS server in
        // bursts of 4): some rounds are shed, and always whole rounds.
        let out = run(&engine, &dummy_queries(10), &p, &shed_cfg(500_000));
        assert!(out.shed_rounds > 0 && out.shed_rounds < p.rounds.len(), "shed {} of {}", out.shed_rounds, p.rounds.len());
        let mut shed_rounds = 0;
        for r in &p.rounds {
            let recs = &out.records[r.first_rec as usize..(r.first_rec + r.len) as usize];
            assert!(recs.iter().all(|x| x.shed == recs[0].shed), "a round was shed in part");
            shed_rounds += recs[0].shed as usize;
            // serve_late: an admitted query is served even when it turns out late.
            assert!(recs.iter().all(|x| !x.dropped));
        }
        assert_eq!(shed_rounds, out.shed_rounds);
        assert_eq!(out.queue_capacity.0, out.queue_capacity.1);
        assert_eq!(out.inbox_capacity.0, out.inbox_capacity.1);
    }

    // --- T1: the disciplines inside a run -------------------------------------

    #[test]
    fn every_discipline_completes_a_run_without_growing_its_queue() {
        // Mixed widths (1, 3, 8) so the orders really differ; three rounds per
        // task so releases keep arriving while the queue is busy.
        let tasks: Vec<Task> = (0..30)
            .map(|i| Task::new(i.to_string(), "", vec![vec![0; 1 + (i % 3) * 3 + (i % 3 / 2)], vec![1; 8], vec![2; 3]]))
            .collect();
        for mode in [Mode::Burst, Mode::Dispersed] {
            let p = Plan::build(&tasks, &plan_cfg(mode, 30_000.0, 30, Think::Fixed(10_000)));
            for (sched, age) in [(Sched::Fifo, 0), (Sched::RoundSrpt, SRPT_PURE_AGE_NS), (Sched::RoundSrpt, 100_000), (Sched::Edf, 0)] {
                let cfg = RunCfg { sched, srpt_age_ns: age, deadline_ns: Some(1_000_000), serve_late: true, ..RunCfg::new(3) };
                let engine = NullEngine::new(Duration::from_micros(20));
                let out = run(&engine, &dummy_queries(10), &p, &cfg);
                assert_eq!(out.records.len(), p.n_queries());
                assert!(out.records.iter().all(|r| r.t_done_ns > r.t_dequeue_ns && !r.dropped && !r.shed));
                // Reserved up front (records for FIFO, rounds for the heap), never grown.
                let need = if sched == Sched::Fifo || mode == Mode::Dispersed { p.n_queries() } else { p.rounds.len() };
                assert!(out.queue_capacity.0 >= need, "{sched:?} {mode:?}");
                assert_eq!(out.queue_capacity.0, out.queue_capacity.1, "{sched:?} {mode:?}: the queue reallocated");
                assert_eq!(out.inbox_capacity.0, out.inbox_capacity.1);
            }
        }
    }

    #[test]
    fn round_srpt_lets_a_narrow_round_pass_a_wide_one_in_a_run() {
        // One worker, 300 µs service. Task 0 (16 wide) arrives first, task 1
        // (2 wide) just after: under FIFO the narrow round waits for all 16,
        // under SRPT it is served as soon as the query in service finishes.
        let tasks = vec![Task::new("wide", "", vec![vec![0; 16]]), Task::new("narrow", "", vec![vec![0; 2]])];
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 100_000.0, 2, Think::Fixed(0)));
        let gap = p.task_arrival_ns[1] - p.task_arrival_ns[0];
        assert!(gap < 2_000_000, "the narrow round must arrive while the wide one is in service (gap {gap} ns)");
        let engine = NullEngine::new(Duration::from_micros(300));
        let narrow_done = |sched| {
            let out = run(&engine, &dummy_queries(1), &p, &RunCfg { sched, srpt_age_ns: SRPT_PURE_AGE_NS, ..RunCfg::new(1) });
            let narrow = out.records[16..].iter().map(|r| r.t_done_ns).max().unwrap();
            let wide = out.records[..16].iter().map(|r| r.t_done_ns).max().unwrap();
            (narrow, wide)
        };
        let (narrow, wide) = narrow_done(Sched::Fifo);
        assert!(narrow > wide, "FIFO: the narrow round is served after the wide one");
        let (narrow, wide) = narrow_done(Sched::RoundSrpt);
        assert!(narrow < wide, "SRPT: the narrow round passes");
    }

    // --- T4: grouped dequeue ----------------------------------------------------

    /// Drain a queue in groups of at most `g`.
    fn drain_groups(q: &mut SchedQueue, g: usize, round_of: &[u32]) -> Vec<Vec<u32>> {
        let mut out = Vec::with_capacity(g);
        let mut groups = Vec::new();
        while q.pop_group(g, |a, b| round_of[a as usize] == round_of[b as usize], &mut out) > 0 {
            assert!(out.len() <= g && out.capacity() == g, "the group buffer grew");
            groups.push(out.clone());
        }
        groups
    }

    #[test]
    fn a_group_of_one_is_pop_under_every_discipline() {
        // Mixed widths, random interleaving of releases and dequeues: the
        // grouped dequeue with g = 1 hands out exactly what `pop` does.
        let mut rng = Rng::new(11);
        for (sched, age, deadline) in
            [(Sched::Fifo, 0, 0), (Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0), (Sched::RoundSrpt, 40, 0), (Sched::Edf, 0, 777)]
        {
            let mut plain = SchedQueue::with_capacity(sched, 256, 64, age, deadline);
            let mut grouped = SchedQueue::with_capacity(sched, 256, 64, age, deadline);
            let (mut t, mut next_rec, mut pushed) = (0u64, 0u32, 0);
            let mut round_of = Vec::new();
            let mut out = Vec::with_capacity(1);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            while pushed < 40 || !plain.is_empty() {
                if pushed < 40 && (plain.is_empty() || rng.below(3) == 0) {
                    t += rng.below(60) as u64;
                    let w = 1 + rng.below(6) as u32;
                    plain.push_round(t, next_rec, w);
                    grouped.push_round(t, next_rec, w);
                    round_of.extend(std::iter::repeat_n(pushed, w as usize));
                    next_rec += w;
                    pushed += 1;
                } else {
                    a.push(plain.pop().unwrap());
                    assert_eq!(grouped.pop_group(1, |x, y| round_of[x as usize] == round_of[y as usize], &mut out), 1);
                    b.push(out[0]);
                    assert_eq!(plain.len(), grouped.len());
                }
            }
            assert_eq!(a, b, "{sched:?}");
            assert_eq!(a.len(), next_rec as usize);
            assert!(grouped.is_empty() && grouped.pop_group(1, |_, _| true, &mut out) == 0);
        }
    }

    #[test]
    fn a_group_is_one_round_and_only_what_is_queued() {
        // Rounds A (records 0..3), B (3..5), C (5..13).
        let round_of: Vec<u32> = [vec![0; 3], vec![1; 2], vec![2; 8]].concat();
        let push_all = |q: &mut SchedQueue| {
            q.push_round(0, 0, 3);
            q.push_round(10, 3, 2);
            q.push_round(20, 5, 8);
        };
        // FIFO: rounds in enqueue order, each cut into runs of g. A group
        // stops at the end of its round even with room left and more queued.
        for (g, want) in [
            (8usize, vec![vec![0, 1, 2], vec![3, 4], vec![5, 6, 7, 8, 9, 10, 11, 12]]),
            (2, vec![vec![0, 1], vec![2], vec![3, 4], vec![5, 6], vec![7, 8], vec![9, 10], vec![11, 12]]),
            (3, vec![vec![0, 1, 2], vec![3, 4], vec![5, 6, 7], vec![8, 9, 10], vec![11, 12]]),
        ] {
            let mut q = queue(Sched::Fifo, 0, 0);
            push_all(&mut q);
            assert_eq!(drain_groups(&mut q, g, &round_of), want, "fifo, g = {g}");
            assert!(q.is_empty());
        }
        // Pure SRPT: the round the discipline picks (fewest unserved: B, A,
        // then C), and the group is taken from that round alone.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        push_all(&mut q);
        assert_eq!(
            drain_groups(&mut q, 4, &round_of),
            vec![vec![3, 4], vec![0, 1, 2], vec![5, 6, 7, 8], vec![9, 10, 11, 12]]
        );
        // EDF with one relative deadline: release order.
        let mut q = queue(Sched::Edf, 0, 1_000);
        push_all(&mut q);
        assert_eq!(drain_groups(&mut q, 4, &round_of), vec![vec![0, 1, 2], vec![3, 4], vec![5, 6, 7, 8], vec![9, 10, 11, 12]]);

        // The count that orders SRPT falls by the whole group: C (8) has 4
        // left after one group of 4 and still loses to a new round of 3, but
        // after a second group it is empty and gone.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        let mut out = Vec::with_capacity(4);
        let same = |a: u32, b: u32| a / 100 == b / 100;
        q.push_round(0, 0, 8);
        assert_eq!((q.pop_group(4, same, &mut out), out.clone(), q.len()), (4, vec![0, 1, 2, 3], 4));
        q.push_round(5, 100, 3);
        assert_eq!((q.pop_group(4, same, &mut out), out.clone()), (3, vec![100, 101, 102]));
        q.push_round(6, 200, 5);
        assert_eq!((q.pop_group(4, same, &mut out), out.clone()), (4, vec![4, 5, 6, 7]));
        assert_eq!((q.pop_group(4, same, &mut out), out.clone(), q.len()), (4, vec![200, 201, 202, 203], 1));

        // No waiting: a group is what is there. One record queued gives a
        // group of one, at once, for any g; an empty queue gives nothing.
        for sched in [Sched::Fifo, Sched::RoundSrpt, Sched::Edf] {
            let mut q = queue(sched, 0, 0);
            let mut out = Vec::with_capacity(8);
            assert_eq!(q.pop_group(8, |_, _| true, &mut out), 0);
            q.push_round(0, 7, 1);
            assert_eq!((q.pop_group(8, |_, _| true, &mut out), out.clone()), (1, vec![7]));
            // A round of which part was already taken one by one: the rest, not more.
            q.push_round(1, 10, 4);
            assert_eq!(q.pop(), Some(10));
            assert_eq!((q.pop_group(8, |_, _| true, &mut out), out.clone()), (3, vec![11, 12, 13]));
            assert_eq!((q.len(), out.capacity(), q.capacity()), (0, 8, if sched == Sched::Fifo { 64 } else { 16 }));
        }
    }

    /// The groups of a run: for every round, its members' (pos, group size,
    /// worker, t_dequeue, t_done), checked to be whole groups of one round.
    /// Returns the group sizes of each round in position order.
    fn groups_of(p: &Plan, records: &[Record]) -> Vec<Vec<u32>> {
        let mut by_key: std::collections::HashMap<(u32, u64), Vec<usize>> = std::collections::HashMap::new();
        for (i, r) in records.iter().enumerate().filter(|(_, r)| !r.shed) {
            by_key.entry((r.worker, r.t_dequeue_ns)).or_default().push(i);
        }
        for members in by_key.values() {
            let first = &records[members[0]];
            let round = p.queries[members[0]].round_gid;
            assert_eq!(first.group as usize, members.len(), "the recorded group size is the number of members");
            for w in members.windows(2) {
                assert_eq!(w[0] + 1, w[1], "a group is consecutive sub-queries of its round");
            }
            for &m in members {
                assert_eq!(p.queries[m].round_gid, round, "a group mixed two rounds");
                assert_eq!((records[m].t_done_ns, records[m].group), (first.t_done_ns, first.group));
                assert_eq!(records[m].group_list_loads, first.group_list_loads);
            }
        }
        p.rounds
            .iter()
            .map(|r| {
                let mut sizes = Vec::new();
                let mut pos = r.first_rec as usize;
                while pos < (r.first_rec + r.len) as usize && !records[pos].shed {
                    sizes.push(records[pos].group);
                    pos += records[pos].group as usize;
                }
                sizes
            })
            .collect()
    }

    #[test]
    fn grouped_runs_never_mix_rounds_and_take_all_that_is_queued() {
        // Mixed widths (1, 4, 7, 8, 3), three rounds per task, overloaded on
        // purpose so that rounds queue behind each other.
        let tasks: Vec<Task> = (0..30)
            .map(|i| Task::new(i.to_string(), "", vec![vec![0; 1 + (i % 3) * 3], vec![1; 8], vec![2; 3]]))
            .collect();
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 60_000.0, 30, Think::Fixed(10_000)));
        let engine = NullEngine::new(Duration::from_micros(20));
        for g in [2usize, 3, 8] {
            for (sched, age, admit) in [
                (Sched::Fifo, 0, Admit::None),
                (Sched::RoundSrpt, SRPT_PURE_AGE_NS, Admit::None),
                (Sched::RoundSrpt, 100_000, Admit::None),
                (Sched::Edf, 0, Admit::None),
                (Sched::Fifo, 0, Admit::ShedRound),
            ] {
                let cfg = RunCfg {
                    sched,
                    srpt_age_ns: age,
                    admit,
                    deadline_ns: Some(if admit == Admit::None { 1_000_000 } else { 150_000 }),
                    serve_late: true,
                    service_init_ns: 20_000,
                    group: g,
                    ..RunCfg::new(3)
                };
                let out = run(&engine, &dummy_queries(10), &p, &cfg);
                let what = format!("g = {g}, {sched:?}, {admit:?}");
                assert!(out.records.iter().all(|r| r.t_done_ns > 0 && !r.dropped), "{what}");
                // A burst is enqueued under one lock and a dequeue takes all
                // it may: every round is cut into runs of g, the last one
                // shorter. A worker that waited, or took less than was
                // queued, would show another pattern.
                let mut shed_rounds = 0;
                for (r, sizes) in p.rounds.iter().zip(groups_of(&p, &out.records)) {
                    if out.records[r.first_rec as usize].shed {
                        shed_rounds += 1;
                        assert!(sizes.is_empty());
                        assert!(out.records[r.first_rec as usize..(r.first_rec + r.len) as usize].iter().all(|x| x.shed && x.group == 0));
                        continue;
                    }
                    let want: Vec<u32> = (0..r.len).step_by(g).map(|at| (r.len - at).min(g as u32)).collect();
                    assert_eq!(sizes, want, "{what}: round of {}", r.len);
                }
                assert_eq!(shed_rounds, out.shed_rounds, "{what}");
                assert!(admit == Admit::None || out.ewma_service_ns > 0, "{what}");
                // Capacity: queue, inbox and the workers' group buffers.
                assert_eq!(out.queue_capacity.0, out.queue_capacity.1, "{what}: the queue reallocated");
                assert_eq!(out.inbox_capacity.0, out.inbox_capacity.1, "{what}");
                assert!(!out.group_buffers_grew, "{what}: a group buffer grew");
            }
        }
        // And the plain path reports groups of one and no group buffers.
        let out = run(&engine, &dummy_queries(10), &p, &RunCfg::new(3));
        assert!(out.records.iter().all(|r| r.group == 1 && r.group_list_loads == r.work.lists_probed) && !out.group_buffers_grew);
    }

    /// A grouped worker never holds a sub-query back for a companion, at the
    /// level of a run. The plan is one task of 60 rounds of **one**
    /// sub-query each, chained: round `r + 1` is released 200 µs after round
    /// `r` *completes*. So at every instant at most one sub-query exists,
    /// and the only companion a worker could wait for is one that its own
    /// completion releases. A worker with a waiting window would therefore
    /// never finish (the watchdog below reports it instead of hanging), and
    /// a correct one serves every sub-query alone, before the next is due.
    ///
    /// Everything asserted is an order of events the harness causes, not a
    /// duration, so the other tests of this binary (which spin on every
    /// core) cannot change the outcome. The earlier form of this test drew
    /// Poisson arrivals on the wall clock and failed in 3 of 12 full
    /// parallel lib runs: see docs/engine/batch.md §13. A median-latency
    /// bound (below) catches a waiting window of a millisecond or more.
    #[test]
    fn a_grouped_worker_never_waits_for_a_companion() {
        for group_scope in [GroupScope::Round, GroupScope::Queue] {
            for (group, group_split) in [(8, GroupSplit::Fixed), (4, GroupSplit::Balanced)] {
                if (group_scope, group_split) == (GroupScope::Queue, GroupSplit::Balanced) {
                    continue; // not a configuration (`run` refuses it)
                }
                let what = format!("{group_scope:?}, {group_split:?}");
                // On its own thread, so that a worker that did wait shows as
                // a failure with a message rather than as a test that hangs.
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let tasks = synthetic_tasks(1, 60, 1, 10, 4);
                    let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 100.0, 1, Think::Fixed(200_000)));
                    let engine = NullEngine::new(Duration::from_micros(20));
                    let cfg = RunCfg { group, group_scope, group_split, ..RunCfg::new(2) };
                    let out = run(&engine, &dummy_queries(10), &p, &cfg);
                    let _ = tx.send((p, out.records));
                });
                let (p, records) = rx.recv_timeout(Duration::from_secs(120)).unwrap_or_else(|e| match e {
                    std::sync::mpsc::RecvTimeoutError::Timeout => {
                        panic!("{what}: the run did not finish: a worker is holding a lone sub-query back")
                    }
                    std::sync::mpsc::RecvTimeoutError::Disconnected => panic!("{what}: the run panicked"),
                });
                assert_eq!((p.rounds.len(), records.len()), (60, 60));
                // Served alone, each of them.
                assert!(records.iter().all(|r| r.group == 1 && !r.dropped && !r.shed), "{what}");
                // And before the next one was due, each of them: the next
                // round's release is this one's completion plus the think
                // time, so a sub-query held back for a companion would have
                // had to finish before the companion existed.
                for (r, w) in records.windows(2).enumerate() {
                    assert_eq!(w[1].t_intended_ns, w[0].t_done_ns + 200_000, "{what}: round {} was not released by round {r}", r + 1);
                    assert!(w[0].t_dequeue_ns <= w[0].t_done_ns && w[0].t_done_ns < w[1].t_intended_ns, "{what}: round {r}");
                    assert!(w[1].t_enqueue_ns >= w[1].t_intended_ns, "{what}: round {} entered the queue before it was due", r + 1);
                }
                // A *bounded* wait (a worker holding a lone sub-query for a
                // few ms hoping for a companion) satisfies every order above,
                // so bound the time too. The median over 60 sub-queries of
                // release-to-done is a few tens of µs on an idle machine (20 µs
                // of service plus a wake-up); 1 ms is 50x that, so a busy
                // machine cannot fail it, but a waiting window of ≥ 1 ms on
                // most sub-queries does.
                let mut lat: Vec<u64> = records.iter().map(|r| r.t_done_ns - r.t_intended_ns).collect();
                lat.sort_unstable();
                let median = lat[lat.len() / 2];
                assert!(median < 1_000_000, "{what}: median release-to-done {median} ns: a worker waits for companions");
            }
        }
    }

    /// Deterministic unit vectors for a toy index.
    fn toy_matrix(n: usize, dim: usize, seed: u64) -> Matrix {
        let mut rng = Rng::new(seed);
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let row: Vec<f32> = (0..dim).map(|_| rng.next_f64() as f32 * 2.0 - 1.0).collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            data.extend(row.iter().map(|x| x / norm));
        }
        Matrix::new(dim, data)
    }

    /// An engine that also writes down the ids it returned for each query
    /// row (the harness records only how many). `ids_of(scratch, i)` reads
    /// the hits of query `i` of the last call; `shares_rounds` says whether
    /// the wrapped engine answers a round itself or query by query.
    struct Tap<'a, E: Engine> {
        inner: E,
        queries: &'a Matrix,
        ids_of: fn(&E::Scratch, usize) -> Vec<u32>,
        shares_rounds: bool,
        seen: Mutex<Vec<Option<Vec<u32>>>>,
    }

    impl<'a, E: Engine> Tap<'a, E> {
        fn new(inner: E, queries: &'a Matrix, shares_rounds: bool, ids_of: fn(&E::Scratch, usize) -> Vec<u32>) -> Self {
            Self { inner, queries, ids_of, shares_rounds, seen: Mutex::new(vec![None; queries.len()]) }
        }

        fn note(&self, q: &[f32], ids: Vec<u32>) {
            let row = (q.as_ptr() as usize - self.queries.data.as_ptr() as usize) / (4 * self.queries.dim);
            assert!(self.seen.lock().unwrap()[row].replace(ids).is_none(), "query row {row} was answered twice");
        }
    }

    impl<E: Engine> Engine for Tap<'_, E> {
        type Scratch = E::Scratch;

        fn describe(&self) -> String {
            self.inner.describe()
        }

        fn new_scratch(&self) -> E::Scratch {
            self.inner.new_scratch()
        }

        fn search(&self, q: &[f32], k: usize, scratch: &mut E::Scratch, rec: &mut WorkRecord) -> usize {
            let n = self.inner.search(q, k, scratch, rec);
            self.note(q, (self.ids_of)(scratch, 0));
            n
        }

        fn search_round_counted(
            &self,
            queries: &[&[f32]],
            k: usize,
            scratch: &mut E::Scratch,
            recs: &mut [WorkRecord],
            n_results: &mut [u32],
        ) -> crate::engine::GroupWork {
            if self.shares_rounds {
                let work = self.inner.search_round_counted(queries, k, scratch, recs, n_results);
                for (i, q) in queries.iter().enumerate() {
                    self.note(q, (self.ids_of)(scratch, i));
                }
                return work;
            }
            // The trait's default, through `Tap::search`.
            let mut scans = 0;
            for ((q, rec), n) in queries.iter().zip(recs).zip(n_results) {
                *n = self.search(q, k, scratch, rec) as u32;
                scans += rec.lists_probed;
            }
            crate::engine::GroupWork { list_scans: scans, list_loads: scans }
        }
    }

    #[test]
    fn grouped_and_batched_runs_return_the_results_of_the_plain_coded_run() {
        use crate::budget::Budget;
        use crate::engine::{BatchedEngine, CodedEngine};
        use crate::ivf::{Ivf, IvfParams};
        use crate::search::{CodeParams, SearchParams, Searcher};

        // A small deterministic index; 120 query rows, each used exactly
        // once, in rounds of 5 and 8 (two rounds per task).
        let base = toy_matrix(1500, 16, 3);
        let queries = toy_matrix(130, 16, 4);
        let ivf = Ivf::build(&base, &IvfParams { codes: Some(CodeParams::default()), ..IvfParams::new(12, 1.2) })
            .expect("build");
        let searcher = Searcher::of(&ivf);
        let params = SearchParams::new(Budget::Fixed(4), 60, 10);
        let tasks: Vec<Task> = (0..10u32)
            .map(|t| Task::new(t.to_string(), "", vec![(13 * t..13 * t + 5).collect(), (13 * t + 5..13 * t + 13).collect()]))
            .collect();
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 50_000.0, 10, Think::Fixed(1_000)));
        let coded_ids: fn(&crate::search::Scratch, usize) -> Vec<u32> = |s, _| s.hits().iter().map(|h| h.id).collect();
        let batched_ids: fn(&crate::batch::RoundScratch, usize) -> Vec<u32> = |s, i| s.hits(i).iter().map(|h| h.id).collect();
        let counters = |r: &Record| (r.n_results, r.work.lists_probed, r.work.codes_scanned, r.work.largest_list, r.work.candidates, r.work.tier2_reads);

        // The reference: the coded engine, one sub-query per dequeue.
        let coded = Tap::new(CodedEngine { searcher, params }, &queries, false, coded_ids);
        let reference = run(&coded, &queries, &p, &RunCfg { k: 10, ..RunCfg::new(2) });
        let want = coded.seen.into_inner().unwrap();
        assert!(want.iter().all(|ids| ids.as_ref().is_some_and(|ids| ids.len() == 10)), "every row answered with k ids");
        assert!(reference.records.iter().all(|r| r.n_results == 10 && r.group == 1));

        let fixed = [1usize, 3, 8].into_iter().flat_map(|g| [(g, GroupScope::Round), (g, GroupScope::Queue)]);
        // And the balanced split (cap 4): two workers cut the rounds of 5
        // and 8 into 3 + 2 and 4 + 4.
        let arms = fixed.map(|(g, scope)| (g, scope, GroupSplit::Fixed)).chain([(4, GroupScope::Round, GroupSplit::Balanced)]);
        for (g, group_scope, group_split) in arms {
            for sched in [Sched::Fifo, Sched::RoundSrpt] {
                let cfg = RunCfg { k: 10, group: g, group_scope, group_split, sched, ..RunCfg::new(2) };
                // The batched engine: a shared scan per group.
                let batched = Tap::new(BatchedEngine { searcher, params, max_w: g, max_union_lists: usize::MAX }, &queries, true, batched_ids);
                let out = run_with(&batched, &queries, &p, &cfg, true);
                assert_eq!(batched.seen.into_inner().unwrap(), want, "batched, g = {g}, {group_scope:?}, {sched:?}: ids differ from the coded run");
                // The coded engine through the same grouped worker: the
                // control that groups without sharing.
                let control = Tap::new(CodedEngine { searcher, params }, &queries, false, coded_ids);
                let ctl = run_with(&control, &queries, &p, &cfg, true);
                assert_eq!(control.seen.into_inner().unwrap(), want, "coded, g = {g}, {sched:?}");

                for (o, name) in [(&out, "batched"), (&ctl, "coded")] {
                    for (r, x) in o.records.iter().zip(&reference.records) {
                        assert_eq!(counters(r), counters(x), "{name}, g = {g}: per-query work");
                    }
                    assert!(!o.group_buffers_grew, "{name}, g = {g}");
                    assert_eq!(o.queue_capacity.0, o.queue_capacity.1);
                    match (group_scope, group_split) {
                        (GroupScope::Round, GroupSplit::Fixed) => drop(groups_of(&p, &o.records)),
                        (GroupScope::Round, GroupSplit::Balanced) => {
                            let sizes = groups_of(&p, &o.records);
                            assert!(sizes.iter().all(|s| *s == [3, 2] || *s == [4, 4]), "{name}, balanced: {sizes:?}");
                        }
                        (GroupScope::Queue, _) => drop(cross_round_groups_of(&p, &o.records, g)),
                    }
                }
                // Sharing: the control loads every list it scans; the batched
                // engine loads fewer as soon as a group has two queries
                // (4 probes each out of 12 lists: 8 queries cannot be disjoint).
                let scans: u32 = out.records.iter().map(|r| r.work.lists_probed).sum();
                let loads = |o: &RunOutput| o.records.iter().map(|r| r.group_list_loads as f64 / r.group as f64).sum::<f64>();
                assert_eq!(loads(&ctl).round() as u32, scans, "g = {g}: the control shares nothing");
                if g == 1 {
                    assert_eq!(loads(&out).round() as u32, scans);
                } else {
                    assert!(loads(&out) < scans as f64, "g = {g}: the batched engine shared no list");
                }
                if g == 8 && group_scope == GroupScope::Round {
                    assert!(loads(&out) <= 12.0 * p.rounds.len() as f64 + 0.5, "a whole round loads at most every list once");
                }
            }
        }
    }

    #[test]
    fn the_grouped_worker_with_groups_of_one_is_the_plain_worker() {
        // One worker, FIFO, one round per task: the order of service is the
        // schedule's, so the two worker loops must produce the same records
        // in everything that is not a clock reading.
        use crate::budget::Budget;
        use crate::engine::CodedEngine;
        use crate::ivf::{Ivf, IvfParams};
        use crate::search::{CodeParams, SearchParams, Searcher};
        let base = toy_matrix(800, 16, 5);
        let queries = toy_matrix(40, 16, 6);
        let ivf = Ivf::build(&base, &IvfParams { codes: Some(CodeParams::default()), ..IvfParams::new(8, 1.2) })
            .expect("build");
        let engine = CodedEngine { searcher: Searcher::of(&ivf), params: SearchParams::new(Budget::Fixed(3), 40, 5) };
        let tasks = synthetic_tasks(50, 1, 4, queries.len(), 9);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 20_000.0, 50, Think::Fixed(0)));
        let cfg = RunCfg { k: 5, warmup_ns: 2_000_000, ..RunCfg::new(1) };
        assert_eq!(cfg.group, 1, "the default is one sub-query per dequeue");
        let plain = run(&engine, &queries, &p, &cfg);
        let grouped = run_with(&engine, &queries, &p, &cfg, true);

        let fixed = |r: &Record| {
            ((r.t_intended_ns, r.worker, r.n_results, r.dropped, r.shed, r.warmup, r.group, r.group_list_loads),
             (r.work.lists_probed, r.work.codes_scanned, r.work.largest_list, r.work.candidates, r.work.tier2_reads))
        };
        let order = |o: &RunOutput| {
            let mut idx: Vec<usize> = (0..o.records.len()).collect();
            idx.sort_by_key(|&i| o.records[i].t_dequeue_ns);
            idx
        };
        assert_eq!(plain.records.len(), grouped.records.len());
        for (a, b) in plain.records.iter().zip(&grouped.records) {
            assert_eq!(fixed(a), fixed(b));
            assert!(b.t_enqueue_ns <= b.t_dequeue_ns && b.t_dequeue_ns < b.t_done_ns);
        }
        assert_eq!(order(&plain), order(&grouped), "same order of service");
        assert_eq!(order(&plain), (0..plain.records.len()).collect::<Vec<_>>(), "FIFO on one worker: schedule order");
        assert!(plain.records.iter().all(|r| r.group == 1 && r.group_list_loads == 3));
        assert_eq!((plain.queue_capacity, plain.inbox_capacity), (grouped.queue_capacity, grouped.inbox_capacity));

        // The same with the cross-round scope: a group of one has one round.
        let queue = run_with(&engine, &queries, &p, &RunCfg { group_scope: GroupScope::Queue, ..cfg.clone() }, true);
        for (a, b) in plain.records.iter().zip(&queue.records) {
            assert_eq!(fixed(a), fixed(b), "queue scope, g = 1");
            assert!(b.t_enqueue_ns <= b.t_dequeue_ns && b.t_dequeue_ns < b.t_done_ns);
        }
        assert_eq!(order(&plain), order(&queue), "queue scope, g = 1: same order of service");
        assert!(!queue.group_buffers_grew);
    }

    // --- T4 fix: the balanced split (GroupSplit::Balanced) -----------------------

    /// The parts `balanced_take` cuts a round into, walking from position 0.
    fn parts_of(w: usize, c: usize, cap: usize) -> Vec<usize> {
        let (mut pos, mut parts) = (0, Vec::new());
        while pos < w {
            let n = balanced_take(w, pos, c, cap);
            assert!((1..=cap.min(w - pos)).contains(&n), "w {w}, pos {pos}, c {c}, cap {cap}: took {n}");
            parts.push(n);
            pos += n;
        }
        parts
    }

    #[test]
    fn the_balanced_parts_are_min_c_w_in_number_sum_to_w_and_differ_by_at_most_one() {
        // The two shapes of the T4 grid, three workers.
        assert_eq!(parts_of(4, 3, 4), [2, 1, 1]);
        assert_eq!(parts_of(8, 3, 4), [3, 3, 2]);
        for w in 1..=48usize {
            for c in 1..=9usize {
                for cap in 1..=9usize {
                    let parts = parts_of(w, c, cap);
                    let what = format!("w {w}, c {c}, cap {cap}: {parts:?}");
                    assert_eq!(parts.iter().sum::<usize>(), w, "{what}");
                    if w.div_ceil(c.min(w)) > cap {
                        // Wider than c groups of `cap`: runs of `cap`, the last one shorter.
                        assert!(parts[..parts.len() - 1].iter().all(|&n| n == cap) && parts.len() == w.div_ceil(cap), "{what}");
                        continue;
                    }
                    assert_eq!(parts.len(), c.min(w), "{what}");
                    let (min, max) = (*parts.iter().min().unwrap(), *parts.iter().max().unwrap());
                    assert!(max - min <= 1, "{what}");
                    assert!(parts.windows(2).all(|p| p[0] >= p[1]), "{what}: largest first");
                    // No group is longer than the waves FIFO needs for the round.
                    assert_eq!(max, w.div_ceil(c), "{what}");
                    // From inside a part: the rest of that part, never across its end.
                    let mut start = 0;
                    for &n in &parts {
                        for pos in start..start + n {
                            assert_eq!(balanced_take(w, pos, c, cap), start + n - pos, "{what}, pos {pos}");
                        }
                        start += n;
                    }
                }
            }
        }
        // One worker: the whole round (up to the cap). One sub-query: itself.
        assert_eq!((parts_of(4, 1, 4), parts_of(1, 3, 4), parts_of(2, 3, 4)), (vec![4], vec![1], vec![1, 1]));
    }

    #[test]
    #[should_panic(expected = "outside a round")]
    fn the_balanced_split_refuses_a_position_outside_the_round() {
        balanced_take(4, 4, 3, 4);
    }

    /// `pop_group_by` with the balanced size, under every discipline: each
    /// round leaves the queue as its parts, whole, in position order, and a
    /// dequeue never returns less than what the rule allows of what is
    /// queued (it does not wait), nor grows the buffer.
    #[test]
    fn balanced_dequeues_hand_out_the_parts_of_each_round_under_every_discipline() {
        let widths = [8u32, 4, 1, 2, 7, 3, 13, 8, 5, 4];
        let (c, cap) = (3usize, 4usize);
        let first_of: Vec<u32> = widths.iter().scan(0, |at, &w| { *at += w; Some(*at - w) }).collect();
        let round_of: Vec<u32> = widths.iter().enumerate().flat_map(|(r, &w)| std::iter::repeat_n(r as u32, w as usize)).collect();
        let size = |rec: u32| {
            let r = round_of[rec as usize] as usize;
            balanced_take(widths[r] as usize, (rec - first_of[r]) as usize, c, cap)
        };
        for sched in [Sched::Fifo, Sched::RoundSrpt, Sched::Edf] {
            let mut q = SchedQueue::with_capacity(sched, round_of.len(), widths.len(), 1_000, 50_000);
            let capacity = q.capacity();
            for (r, &w) in widths.iter().enumerate() {
                q.push_round(100 * r as u64, first_of[r], w);
            }
            let mut out = Vec::with_capacity(cap);
            let mut got: Vec<Vec<usize>> = vec![Vec::new(); widths.len()];
            let mut next: Vec<u32> = first_of.clone();
            while q.pop_group_by(size, |a, b| round_of[a as usize] == round_of[b as usize], &mut out) > 0 {
                let r = round_of[out[0] as usize] as usize;
                assert!(out.iter().all(|&x| round_of[x as usize] as usize == r), "{sched:?}: a group mixed rounds");
                assert!(out.iter().enumerate().all(|(i, &x)| x == next[r] + i as u32), "{sched:?}: round {r} out of position order");
                assert_eq!(out.capacity(), cap, "{sched:?}: the group buffer grew");
                next[r] += out.len() as u32;
                got[r].push(out.len());
            }
            for (r, &w) in widths.iter().enumerate() {
                assert_eq!(got[r], parts_of(w as usize, c, cap), "{sched:?}: round {r} of {w}");
            }
            assert!(q.is_empty() && q.capacity() == capacity, "{sched:?}");
            // An empty queue gives nothing and does not ask for a size.
            assert_eq!(q.pop_group_by(|_| panic!("no head record"), |_, _| true, &mut out), 0);
        }
        // A fixed size through the same door is `pop_group`.
        let (mut a, mut b) = (queue(Sched::RoundSrpt, 1_000, 0), queue(Sched::RoundSrpt, 1_000, 0));
        for q in [&mut a, &mut b] {
            q.push_round(0, 0, 8);
            q.push_round(5, 8, 3);
        }
        let same = |x: u32, y: u32| (x < 8) == (y < 8);
        let (mut oa, mut ob) = (Vec::with_capacity(4), Vec::with_capacity(4));
        while a.pop_group(4, same, &mut oa) > 0 {
            assert_eq!((b.pop_group_by(|_| 4, same, &mut ob), &ob), (oa.len(), &oa));
        }
        assert!(b.is_empty());
    }

    /// The null engine behind a rendezvous: a group's service begins only
    /// once `parties` workers are inside the engine with a group each. A
    /// round of at least `parties` parts therefore completes only if that
    /// many **different** workers took a part of it (a worker inside the
    /// rendezvous cannot dequeue), whatever the threads' timing. If a worker
    /// stayed away, the others give up after `PATIENCE` and say so.
    struct Rendezvous {
        inner: NullEngine,
        parties: usize,
        /// (workers waiting, meetings held).
        state: Mutex<(usize, u64)>,
        cv: Condvar,
        gave_up: AtomicBool,
    }

    const PATIENCE: Duration = Duration::from_secs(20);

    impl Rendezvous {
        fn new(parties: usize) -> Self {
            Self {
                inner: NullEngine::new(Duration::from_micros(20)),
                parties,
                state: Mutex::new((0, 0)),
                cv: Condvar::new(),
                gave_up: AtomicBool::new(false),
            }
        }

        fn meet(&self) {
            let mut st = self.state.lock().unwrap();
            st.0 += 1;
            if st.0 == self.parties {
                *st = (0, st.1 + 1);
                self.cv.notify_all();
                return;
            }
            let meeting = st.1;
            while st.1 == meeting {
                let (guard, timeout) = self.cv.wait_timeout(st, PATIENCE).unwrap();
                st = guard;
                if timeout.timed_out() && st.1 == meeting {
                    // Let the run end; the test reads the flag.
                    self.gave_up.store(true, Ordering::Relaxed);
                    *st = (0, st.1 + 1);
                    self.cv.notify_all();
                    return;
                }
            }
        }
    }

    impl Engine for Rendezvous {
        type Scratch = ();

        fn describe(&self) -> String {
            format!("rendezvous({})", self.parties)
        }

        fn new_scratch(&self) {}

        fn search(&self, q: &[f32], k: usize, scratch: &mut (), rec: &mut WorkRecord) -> usize {
            self.inner.search(q, k, scratch, rec)
        }

        fn search_round_counted(
            &self,
            queries: &[&[f32]],
            k: usize,
            scratch: &mut (),
            recs: &mut [WorkRecord],
            n_results: &mut [u32],
        ) -> crate::engine::GroupWork {
            self.meet();
            self.inner.search_round_counted(queries, k, scratch, recs, n_results)
        }
    }

    /// On an idle server every worker takes a group of a fresh round: no
    /// worker idles while the round has work. One task whose rounds are
    /// chained on completion, so each round is released to a server with
    /// nothing queued and nothing in service; the rendezvous engine makes
    /// "all of them took a part" a condition of the round completing at all
    /// (deterministic: it does not depend on who wakes first).
    #[test]
    fn on_an_idle_server_every_worker_takes_a_group_of_a_fresh_round() {
        for (w, c, want) in [(8usize, 3usize, vec![3u32, 3, 2]), (4, 3, vec![2, 1, 1]), (2, 3, vec![1, 1]), (7, 4, vec![2, 2, 2, 1]), (12, 3, vec![4, 4, 4])] {
            for sched in [Sched::Fifo, Sched::RoundSrpt, Sched::Edf] {
                let what = format!("w {w}, c {c}, {sched:?}");
                let tasks = synthetic_tasks(1, 6, w, 10, 9);
                let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1000.0, 1, Think::Fixed(50_000)));
                let engine = Rendezvous::new(c.min(w));
                let cfg = RunCfg {
                    group: BALANCED_DEFAULT_CAP,
                    group_split: GroupSplit::Balanced,
                    sched,
                    deadline_ns: (sched == Sched::Edf).then_some(10_000_000_000),
                    serve_late: true,
                    ..RunCfg::new(c)
                };
                let out = run(&engine, &dummy_queries(10), &p, &cfg);
                assert!(!engine.gave_up.load(Ordering::Relaxed), "{what}: a worker idled while a round had work");
                assert!(!out.group_buffers_grew, "{what}: a group buffer grew");
                let sizes = groups_of(&p, &out.records);
                assert_eq!(sizes.len(), 6, "{what}");
                for (r, round) in p.rounds.iter().enumerate() {
                    assert_eq!(sizes[r], want, "{what}: round {r}");
                    // One worker per part, all different.
                    let (mut workers, mut pos) = (Vec::new(), round.first_rec as usize);
                    for &n in &sizes[r] {
                        workers.push(out.records[pos].worker);
                        pos += n as usize;
                    }
                    workers.sort_unstable();
                    workers.dedup();
                    assert_eq!(workers.len(), c.min(w), "{what}: round {r} was served by workers {workers:?}");
                }
            }
        }
    }

    /// A round of one sub-query under the balanced split is a group of one,
    /// record for record what the plain worker does with it; and the split
    /// is refused where it has no meaning.
    #[test]
    fn the_balanced_split_leaves_single_sub_queries_alone() {
        let tasks = synthetic_tasks(40, 2, 1, 10, 5);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 4000.0, 40, Think::Fixed(0)));
        let engine = NullEngine::new(Duration::from_micros(20));
        let cfg = RunCfg { group: BALANCED_DEFAULT_CAP, group_split: GroupSplit::Balanced, ..RunCfg::new(3) };
        let out = run(&engine, &dummy_queries(10), &p, &cfg);
        assert!(out.records.iter().all(|r| r.group == 1 && r.group_list_loads == r.work.lists_probed && !r.dropped));
        assert!(!out.group_buffers_grew);
        assert_eq!(RunCfg::new(3).group_split, GroupSplit::Fixed, "the default is the T4 baseline");
        assert_eq!((GroupSplit::Fixed.as_str(), GroupSplit::Balanced.as_str()), ("fixed", "balanced"));
    }

    #[test]
    #[should_panic(expected = "round scope only")]
    fn the_balanced_split_refuses_queue_scope() {
        let tasks = synthetic_tasks(2, 1, 4, 10, 1);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 100.0, 2, Think::Fixed(0)));
        let cfg = RunCfg { group: 4, group_split: GroupSplit::Balanced, group_scope: GroupScope::Queue, ..RunCfg::new(2) };
        run(&NullEngine::new(Duration::from_micros(5)), &dummy_queries(10), &p, &cfg);
    }

    // --- T4, idea 1: cross-round groups (GroupScope::Queue) ----------------------

    #[test]
    fn a_cross_round_group_is_the_next_g_pops_under_every_discipline() {
        // Mixed widths, random interleaving of releases and dequeues. Taking
        // a group of up to g with `pop_group_any` hands out exactly what g
        // consecutive `pop`s do, in that order: the discipline's sequence of
        // service is unchanged (which is why no round can starve that would
        // not starve ungrouped), and a group is short only when the queue is.
        let mut rng = Rng::new(23);
        for g in [1usize, 2, 4, 8] {
            for (sched, age, deadline) in
                [(Sched::Fifo, 0, 0), (Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0), (Sched::RoundSrpt, 40, 0), (Sched::Edf, 0, 777)]
            {
                let mut plain = SchedQueue::with_capacity(sched, 512, 128, age, deadline);
                let mut grouped = SchedQueue::with_capacity(sched, 512, 128, age, deadline);
                let caps = (plain.capacity(), grouped.capacity());
                let (mut t, mut next_rec, mut pushed, mut spanning) = (0u64, 0u32, 0u32, 0);
                let mut round_of = Vec::new();
                let mut out = Vec::with_capacity(g);
                let (mut a, mut b) = (Vec::new(), Vec::new());
                while pushed < 80 || !plain.is_empty() {
                    if pushed < 80 && (plain.is_empty() || rng.below(3) > 0) {
                        t += rng.below(60) as u64;
                        let w = 1 + rng.below(6) as u32;
                        plain.push_round(t, next_rec, w);
                        grouped.push_round(t, next_rec, w);
                        round_of.extend(std::iter::repeat_n(pushed, w as usize));
                        next_rec += w;
                        pushed += 1;
                    } else {
                        let queued = grouped.len();
                        let n = grouped.pop_group_any(g, &mut out);
                        assert_eq!(n, g.min(queued), "{sched:?}, g = {g}: took {n} of {queued} queued");
                        assert_eq!((out.len(), out.capacity()), (n, g), "the group buffer grew");
                        for &rec in &out {
                            a.push(plain.pop().unwrap());
                            b.push(rec);
                        }
                        spanning += (round_of[out[0] as usize] != round_of[out[n - 1] as usize]) as usize;
                        assert_eq!(plain.len(), grouped.len());
                    }
                }
                assert_eq!(a, b, "{sched:?}, g = {g}");
                assert_eq!(a.len(), next_rec as usize);
                assert_eq!(caps, (plain.capacity(), grouped.capacity()), "{sched:?}, g = {g}: a queue grew");
                assert!(grouped.is_empty() && grouped.pop_group_any(g, &mut out) == 0 && out.is_empty());
                assert_eq!(spanning > 0, g > 1, "{sched:?}, g = {g}: groups spanning rounds");
            }
        }
    }

    #[test]
    fn cross_round_groups_take_the_picked_round_first_then_the_global_order() {
        // Rounds A (records 0..3), B (3..5), C (5..13), as in the round-scope test.
        let push_all = |q: &mut SchedQueue| {
            q.push_round(0, 0, 3);
            q.push_round(10, 3, 2);
            q.push_round(20, 5, 8);
        };
        let drain = |q: &mut SchedQueue, g: usize| {
            let (mut out, mut groups) = (Vec::with_capacity(g), Vec::new());
            while q.pop_group_any(g, &mut out) > 0 {
                groups.push(out.clone());
            }
            groups
        };
        // FIFO: the next g in the queue, across the round boundaries.
        let mut q = queue(Sched::Fifo, 0, 0);
        push_all(&mut q);
        assert_eq!(drain(&mut q, 4), vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11], vec![12]]);
        // Pure SRPT: the picked round (B, fewest unserved) first, then the
        // next pick (A), then C; a round is finished before the next is begun.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        push_all(&mut q);
        assert_eq!(drain(&mut q, 4), vec![vec![3, 4, 0, 1], vec![2, 5, 6, 7], vec![8, 9, 10, 11], vec![12]]);
        // EDF with one relative deadline: release order.
        let mut q = queue(Sched::Edf, 0, 1_000);
        push_all(&mut q);
        assert_eq!(drain(&mut q, 8), vec![vec![0, 1, 2, 3, 4, 5, 6, 7], vec![8, 9, 10, 11, 12]]);
        // The SRPT count falls by what was taken from each round: after a
        // group took 3 of C's 8, C (5 left) loses to a new round of 4.
        let mut q = queue(Sched::RoundSrpt, SRPT_PURE_AGE_NS, 0);
        let mut out = Vec::with_capacity(4);
        q.push_round(0, 0, 1);
        q.push_round(1, 10, 8);
        assert_eq!((q.pop_group_any(4, &mut out), out.clone(), q.len()), (4, vec![0, 10, 11, 12], 5));
        q.push_round(2, 100, 4);
        assert_eq!((q.pop_group_any(4, &mut out), out.clone()), (4, vec![100, 101, 102, 103]));
        assert_eq!((q.pop_group_any(4, &mut out), out.clone()), (4, vec![13, 14, 15, 16]));
        assert_eq!((q.pop_group_any(4, &mut out), out.clone(), q.len()), (1, vec![17], 0));
    }

    #[test]
    fn fifo_cross_round_groups_of_aligned_widths_are_whole_rounds() {
        // What the scope can and cannot change. With FIFO and every width a
        // multiple of g, the queue always starts at a round boundary and at
        // a group boundary, so "the next g of any round" is "the next g of
        // the head round": queue scope forms exactly the round-scope groups,
        // whatever the load (random interleaving of releases and dequeues).
        // With g = 2 x width it forms one whole round or two, never a part.
        let mut rng = Rng::new(5);
        for (g, widths, same_as_round_scope) in [(4usize, [4u32, 8], true), (8, [4, 4], false), (16, [8, 8], false)] {
            let mut by_round = SchedQueue::with_capacity(Sched::Fifo, 1024, 0, 0, 0);
            let mut any = SchedQueue::with_capacity(Sched::Fifo, 1024, 0, 0, 0);
            let (mut next_rec, mut pushed, mut doubles) = (0u32, 0u32, 0);
            let mut round_of = Vec::new();
            let (mut a, mut b) = (Vec::with_capacity(g), Vec::with_capacity(g));
            while pushed < 120 || !any.is_empty() {
                if pushed < 120 && (any.is_empty() || rng.below(2) == 0) {
                    let w = widths[rng.below(2)];
                    by_round.push_round(pushed as u64, next_rec, w);
                    any.push_round(pushed as u64, next_rec, w);
                    round_of.extend(std::iter::repeat_n(pushed, w as usize));
                    next_rec += w;
                    pushed += 1;
                    continue;
                }
                any.pop_group_any(g, &mut b);
                let (first, last) = (round_of[b[0] as usize], round_of[*b.last().unwrap() as usize]);
                if same_as_round_scope {
                    by_round.pop_group(g, |x, y| round_of[x as usize] == round_of[y as usize], &mut a);
                    assert_eq!(a, b, "g = {g}: queue scope differs from round scope");
                    assert_eq!(first, last);
                } else {
                    // Whole rounds: the group starts a round and ends one.
                    assert!(b[0] == 0 || round_of[b[0] as usize - 1] != first, "g = {g}: a group starts inside a round");
                    assert!(round_of.get(*b.last().unwrap() as usize + 1) != Some(&last), "g = {g}: a group ends inside a round");
                    assert!(last - first <= 1, "g = {g}: more than two rounds");
                    doubles += (last != first) as usize;
                }
            }
            assert_eq!(doubles > 0, !same_as_round_scope, "g = {g}");
        }
    }

    #[test]
    fn aged_srpt_with_cross_round_groups_cannot_starve_a_wide_round() {
        // The starvation test of T1 with grouped service: X (8 sub-queries,
        // released at 0) against one narrow round (2) every 1,000 ns, one
        // group of up to 4 served per two arrivals (the narrow rounds alone
        // saturate the server).
        let age = 500;
        let mut q = SchedQueue::with_capacity(Sched::RoundSrpt, 0, 2_048, age, 0);
        let mut out = Vec::with_capacity(4);
        q.push_round(0, 0, 8);
        let mut served = Vec::new();
        for i in 0..1_000u32 {
            q.push_round(1_000 * (i as u64 + 1), 8 + 2 * i, 2);
            if i % 2 == 1 {
                q.pop_group_any(4, &mut out);
                served.extend_from_slice(&out);
            }
        }
        let x_first = served.iter().position(|&rec| rec < 8).expect("X was served");
        assert_eq!(served[x_first..x_first + 8], (0..8).collect::<Vec<_>>()[..], "X is served whole once reached");
        // The same bound as ungrouped: only rounds released before
        // release(X) + (8 − 1) × age pass X.
        for &rec in &served[..x_first] {
            let release = 1_000 * ((rec as u64 - 8) / 2 + 1);
            assert!(release < 7 * age, "a round released at {release} passed X");
        }
        assert_eq!(x_first, 4, "two narrow rounds pass, then X");
    }

    /// The groups of a cross-round run, by (worker, dequeue instant), each
    /// checked: at most `g` served members that share `t_done`, the group
    /// size and the list loads. Returns each group's records, ascending.
    fn cross_round_groups_of(p: &Plan, records: &[Record], g: usize) -> Vec<Vec<usize>> {
        let mut by_key: std::collections::BTreeMap<(u64, u32), Vec<usize>> = std::collections::BTreeMap::new();
        for (i, r) in records.iter().enumerate().filter(|(_, r)| !r.shed && !r.dropped) {
            by_key.entry((r.t_dequeue_ns, r.worker)).or_default().push(i);
        }
        for members in by_key.values() {
            let first = &records[members[0]];
            assert!(members.len() <= g, "a group of {} with g = {g}", members.len());
            assert_eq!(first.group as usize, members.len(), "the recorded group size is the number of members served");
            for &m in members {
                assert_eq!((records[m].t_done_ns, records[m].group, records[m].group_list_loads), (first.t_done_ns, first.group, first.group_list_loads));
                assert!(records[m].t_intended_ns <= first.t_dequeue_ns, "a member was taken before its release: a wait");
            }
        }
        // Every round completes at the last `t_done` of its *own* members:
        // the task's next round is released exactly a think time after it.
        for (gid, r) in p.rounds.iter().enumerate().filter(|(_, r)| r.has_next) {
            let own = &records[r.first_rec as usize..(r.first_rec + r.len) as usize];
            let done = own.iter().map(|x| x.t_done_ns).max().unwrap();
            let next = &p.rounds[gid + 1];
            assert_eq!(records[next.first_rec as usize].t_intended_ns, done + next.think_before_ns, "round {gid}: its own completion releases the next");
        }
        by_key.into_values().collect()
    }

    /// The worker's side of a cross-round group, step by step on this
    /// thread (no worker threads, no dispatcher, so nothing depends on
    /// timing): three rounds of different tasks are enqueued, and each
    /// dequeue of up to 4 takes the next sub-queries whatever their rounds.
    /// Every group spans rounds, is recorded with its size on every member,
    /// and each member is booked to its own round, whose completion (and
    /// nothing else) releases that task's next round.
    #[test]
    fn a_cross_round_group_is_booked_to_each_members_own_round() {
        // First rounds of 2, 3 and 1 sub-queries; each task has a second round.
        let tasks: Vec<Task> =
            [2usize, 3, 1].iter().enumerate().map(|(i, &w)| Task::new(i.to_string(), "", vec![vec![0; w], vec![1; 2]])).collect();
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 1000.0, 3, Think::Fixed(7_000)));
        let engine = NullEngine::new(Duration::from_micros(5));
        let queries = dummy_queries(10);
        for sched in [Sched::Fifo, Sched::Edf] {
            let cfg = RunCfg { group: 4, group_scope: GroupScope::Queue, sched, deadline_ns: Some(1 << 40), serve_late: true, ..RunCfg::new(1) };
            let sh = Shared::new(&p, &cfg);
            let epoch = Instant::now();
            sh.epoch.set(epoch).unwrap();
            // The dispatcher's part, by hand: the three first rounds, in task order.
            let firsts: Vec<usize> = (0..p.rounds.len()).filter(|&g| p.rounds[g].round_idx == 0).collect();
            for (i, &g) in firsts.iter().enumerate() {
                dispatch(&sh, epoch, &cfg, i as u64, p.rounds[g].first_rec, p.rounds[g].len).unwrap();
            }
            // Nothing more will be enqueued: an empty queue ends the loop.
            sh.shutdown.store(true, Ordering::Relaxed);
            // The worker's part: `worker_loop_grouped` for queue scope.
            let (mut recs, mut late, mut qrefs) = (Vec::with_capacity(4), Vec::with_capacity(4), Vec::with_capacity(4));
            let (mut works, mut counts) = (vec![WorkRecord::default(); 4], vec![0u32; 4]);
            let mut groups: Vec<Vec<u32>> = Vec::new();
            while pop_group(&sh, &cfg, &p, &mut recs) {
                groups.push(recs.clone());
                let t_dequeue = ns_since(epoch);
                serve_cross_round_group(&sh, &engine, &queries, &p, &cfg, 0, t_dequeue, &mut (), &mut recs, &mut late, &mut qrefs, &mut works, &mut counts);
            }
            let rec_of = |g: usize, i: u32| p.rounds[g].first_rec + i;
            let (a, b, c) = (firsts[0], firsts[1], firsts[2]);
            // 2 + 3 + 1 sub-queries in groups of up to 4: all of A with two
            // of B, then the rest of B with C. Both span two rounds.
            assert_eq!(groups, [vec![rec_of(a, 0), rec_of(a, 1), rec_of(b, 0), rec_of(b, 1)], vec![rec_of(b, 2), rec_of(c, 0)]], "{sched:?}");
            let slot = |rec: u32| &sh.slots[rec as usize];
            for group in &groups {
                let done = slot(group[0]).t_done.load(Ordering::Relaxed);
                for &rec in group {
                    assert_eq!(slot(rec).group.load(Ordering::Relaxed) as usize, group.len(), "{sched:?}: record {rec}");
                    assert_eq!(slot(rec).t_done.load(Ordering::Relaxed), done, "{sched:?}: a group completes together");
                }
            }
            // Each round is complete, and completed at its own last member:
            // A with the first group, B and C with the second.
            let done_of = |g: usize| sh.round_done_max[g].load(Ordering::SeqCst);
            let (first_done, second_done) = (slot(groups[0][0]).t_done.load(Ordering::Relaxed), slot(groups[1][0]).t_done.load(Ordering::Relaxed));
            assert!(first_done < second_done);
            assert_eq!((done_of(a), done_of(b), done_of(c)), (first_done, second_done, second_done), "{sched:?}");
            assert!(firsts.iter().all(|&g| sh.round_remaining[g].load(Ordering::SeqCst) == 0));
            // And each released its task's next round a think time after itself.
            let mut inbox = sh.inbox.lock().unwrap().clone();
            inbox.sort_unstable();
            let mut want: Vec<(u64, u32)> = firsts.iter().map(|&g| (done_of(g) + 7_000, g as u32 + 1)).collect();
            want.sort_unstable();
            assert_eq!(inbox, want, "{sched:?}");
            // The records, as a run would return them, pass the group check
            // of the threaded tests; the second rounds were never served.
            let records = records_of(&sh, &cfg);
            let spanning = groups.iter().filter(|g| p.queries[g[0] as usize].round_gid != p.queries[*g.last().unwrap() as usize].round_gid).count();
            assert_eq!((spanning, records.iter().filter(|r| r.group == 4).count(), records.iter().filter(|r| r.group == 2).count()), (2, 4, 2));
        }
    }

    #[test]
    fn groups_span_rounds_only_with_queue_scope() {
        // The overloaded plan of the round-scope test: mixed widths (1, 4,
        // 7, 8, 3), three rounds per task, rounds queueing behind each other.
        let tasks: Vec<Task> = (0..30)
            .map(|i| Task::new(i.to_string(), "", vec![vec![0; 1 + (i % 3) * 3], vec![1; 8], vec![2; 3]]))
            .collect();
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 60_000.0, 30, Think::Fixed(10_000)));
        let engine = NullEngine::new(Duration::from_micros(20));
        let spans = |members: &[usize]| members.iter().any(|&m| p.queries[m].round_gid != p.queries[members[0]].round_gid);
        for g in [2usize, 3, 8] {
            for (sched, age, admit) in [
                (Sched::Fifo, 0, Admit::None),
                (Sched::RoundSrpt, SRPT_PURE_AGE_NS, Admit::None),
                (Sched::RoundSrpt, 100_000, Admit::None),
                (Sched::Edf, 0, Admit::None),
                (Sched::Fifo, 0, Admit::ShedRound),
            ] {
                let cfg = RunCfg {
                    sched,
                    srpt_age_ns: age,
                    admit,
                    deadline_ns: Some(if admit == Admit::None { 1_000_000 } else { 150_000 }),
                    serve_late: true,
                    service_init_ns: 20_000,
                    group: g,
                    group_scope: GroupScope::Queue,
                    ..RunCfg::new(3)
                };
                let what = format!("g = {g}, {sched:?}, {admit:?}");
                let out = run(&engine, &dummy_queries(10), &p, &cfg);
                assert!(out.records.iter().all(|r| r.t_done_ns > 0 && !r.dropped), "{what}");
                let groups = cross_round_groups_of(&p, &out.records, g);
                let served = out.records.iter().filter(|r| !r.shed).count();
                assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), served, "{what}: every served record is in one group");
                // Whether two rounds meet in the queue of a threaded run is
                // a matter of timing (they usually do here, and then
                // `cross_round_groups_of` has checked how they were booked),
                // so it is not asserted: on a busy machine no group spanned
                // rounds about once in ten runs of this test. That a
                // cross-round group *is* formed and booked member by member
                // is `a_cross_round_group_is_booked_to_each_members_own_round`,
                // which has no threads and no clock in it.
                let _ = groups.iter().filter(|m| spans(m)).count();
                // Capacity: queue, inbox and the workers' group buffers.
                assert_eq!(out.queue_capacity.0, out.queue_capacity.1, "{what}: the queue reallocated");
                assert_eq!(out.inbox_capacity.0, out.inbox_capacity.1, "{what}");
                assert!(!out.group_buffers_grew, "{what}: a group buffer grew");
                assert_eq!(out.records.iter().filter(|r| r.shed).count() > 0, out.shed_rounds > 0, "{what}");

                // The same run with the default scope: no group spans rounds
                // (`groups_of` asserts it), and the mean group is no larger.
                let round = run(&engine, &dummy_queries(10), &p, &RunCfg { group_scope: GroupScope::Round, ..cfg });
                groups_of(&p, &round.records);
                assert!(!round.group_buffers_grew);
            }
        }
        assert_eq!(RunCfg::new(3).group_scope, GroupScope::Round, "the default is the T4 baseline");
    }

    #[test]
    fn cross_round_groups_drop_late_members_one_by_one() {
        // One slow worker, a tight deadline, drops allowed: members of one
        // group have different releases, so some are past their deadline at
        // the dequeue and some are not. The late ones are dropped alone (no
        // search, done at the dequeue); the others are answered together.
        let tasks = synthetic_tasks(200, 1, 3, 10, 5);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 30_000.0, 200, Think::Fixed(0)));
        let engine = NullEngine::new(Duration::from_micros(50));
        let cfg = RunCfg { group: 8, group_scope: GroupScope::Queue, deadline_ns: Some(400_000), ..RunCfg::new(1) };
        let out = run(&engine, &dummy_queries(10), &p, &cfg);
        let dropped: Vec<&Record> = out.records.iter().filter(|r| r.dropped).collect();
        assert!(!dropped.is_empty() && dropped.len() < out.records.len(), "{} of {} dropped", dropped.len(), out.records.len());
        for r in &dropped {
            assert_eq!((r.group, r.group_list_loads, r.n_results, r.t_done_ns), (1, 0, 0, r.t_dequeue_ns));
            assert!(r.t_dequeue_ns > r.t_intended_ns + 400_000, "dropped before its deadline");
        }
        for r in out.records.iter().filter(|r| !r.dropped) {
            assert!(r.t_dequeue_ns <= r.t_intended_ns + 400_000, "served past its deadline");
        }
        let groups = cross_round_groups_of(&p, &out.records, 8);
        // Some dequeue took late and live members together.
        let mixed = groups.iter().any(|m| {
            let key = (out.records[m[0]].worker, out.records[m[0]].t_dequeue_ns);
            dropped.iter().any(|d| (d.worker, d.t_dequeue_ns) == key)
        });
        assert!(mixed, "no dequeue mixed dropped and served members");
        assert!(!out.group_buffers_grew);
    }

    #[test]
    #[should_panic(expected = "burst mode only")]
    fn grouped_dequeue_refuses_dispersed_mode() {
        let tasks = synthetic_tasks(4, 1, 4, 10, 2);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Dispersed, 1_000.0, 4, Think::Fixed(0)));
        run(&NullEngine::new(Duration::from_micros(5)), &dummy_queries(10), &p, &RunCfg { group: 2, ..RunCfg::new(1) });
    }

    #[test]
    fn csv_carries_the_group_columns() {
        let tasks = synthetic_tasks(6, 1, 5, 10, 2);
        let p = Plan::build(&tasks, &plan_cfg(Mode::Burst, 50_000.0, 6, Think::Fixed(0)));
        let out = run(&NullEngine::new(Duration::from_micros(20)), &dummy_queries(10), &p, &RunCfg { group: 2, ..RunCfg::new(1) });
        let mut buf = Vec::new();
        write_csv(&mut buf, &p, &tasks, &out.records).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let col = |name: &str| CSV_HEADER.split(',').position(|c| c == name).unwrap();
        assert_eq!((col("group"), col("group_list_loads")), (24, 25));
        // One worker, rounds of 5, g = 2: every round is served as 2, 2, 1.
        let sizes: Vec<u32> = text.lines().skip(1).map(|l| l.split(',').nth(col("group")).unwrap().parse().unwrap()).collect();
        assert_eq!(sizes, [2, 2, 2, 2, 1].repeat(6));
    }

}
