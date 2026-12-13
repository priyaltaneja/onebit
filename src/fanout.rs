//! The fan-out timing stand-in (P3): one **question** is answered by `S`
//! shard searches, run on a fixed pool of `T` threads, whose results are
//! merged into the global top `k` by score.
//!
//! It stands in for a 1B-vector index split into `S` shards of the size of
//! the one index there is (8.8M: `S = 113`). Every "shard search" searches
//! the same index with a *different* query, drawn uniformly at random from
//! the query set ([`question_queries`]), so the per-shard work varies as it
//! would across real shards. Ids can repeat across the stand-in shards; the
//! merge takes the best `k` by score and keeps repeats.
//!
//! Closed loop with `C` questions in flight (`C = 1`: one question at a
//! time, the latency of one question alone). A question's `S` searches go
//! onto one FIFO queue that the `T` workers drain; the worker that finishes
//! a question's last search merges the `S` result lists, records the
//! question, and starts the next question in the same slot. So the time of a
//! question is: queueing behind the other in-flight questions' searches, the
//! slowest wave of its own searches, and the merge.
//!
//! **No allocation per question.** Every buffer is sized before the timed
//! part: the queue holds at most `C · S` items, each worker owns a
//! [`Scratch`] sized for `k′` and `k`, a merge buffer of `S · k` hits and a
//! buffer of `S` service times, and the per-question records and merged
//! results are preallocated for every question of the run.

use crate::loadgen::{Rng, pin_to_core, set_thread_qos_interactive};
use crate::io::Matrix;
use crate::search::{Scratch, SearchParams, Searcher};
use crate::topk::Hit;
use std::cmp::Ordering as CmpOrdering;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Barrier, Condvar, Mutex};
use std::time::Instant;

/// Best first: higher score, then lower id (the order of [`crate::topk`]).
pub fn best_first(a: &Hit, b: &Hit) -> CmpOrdering {
    b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
}

/// Cut `buf` to its best `k` hits, best first ([`best_first`]). In place,
/// no allocation: a selection, a truncation and a sort of `k`.
pub fn top_k_in_place(buf: &mut Vec<Hit>, k: usize) {
    assert!(k > 0, "k must be at least 1");
    if buf.len() > k {
        buf.select_nth_unstable_by(k - 1, best_first);
        buf.truncate(k);
    }
    buf.sort_unstable_by(best_first);
}

/// The global top `k` of the union of `lists` into `out`, best first.
/// Repeated ids are kept (each list's hit is a separate result). Allocates
/// nothing when `out` can hold every input hit.
pub fn merge_topk<'a>(lists: impl IntoIterator<Item = &'a [Hit]>, k: usize, out: &mut Vec<Hit>) {
    out.clear();
    for l in lists {
        out.extend_from_slice(l);
    }
    top_k_in_place(out, k);
}

/// The query indices of question `question`'s `shards` searches: uniform at
/// random over `0..nq`, from a stream of its own (so they do not depend on
/// which thread starts the question, or when).
pub fn question_queries(seed: u64, question: usize, shards: usize, nq: usize, out: &mut Vec<u32>) {
    let mut rng = Rng::stream(seed, question as u64);
    out.clear();
    out.extend((0..shards).map(|_| rng.below(nq) as u32));
}

/// Parse a CPU list such as `10-23` or `0,2,4-7` (the `taskset -c` syntax).
pub fn parse_cpu_list(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let num = |x: &str| x.trim().parse::<usize>().map_err(|_| format!("'{x}' in CPU list '{s}' is not a CPU number"));
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (num(a)?, num(b)?);
                if a > b {
                    return Err(format!("empty range '{part}' in CPU list '{s}'"));
                }
                out.extend(a..=b);
            }
            None => out.push(num(part)?),
        }
    }
    if out.is_empty() {
        return Err(format!("empty CPU list '{s}'"));
    }
    Ok(out)
}

/// What to run.
#[derive(Debug, Clone)]
pub struct FanoutCfg {
    /// `S`: searches per question.
    pub shards: usize,
    /// `T`: worker threads.
    pub threads: usize,
    /// `C`: questions in flight (closed loop).
    pub concurrency: usize,
    /// Measured questions.
    pub questions: usize,
    /// Questions run first and marked `warmup` (not measured).
    pub warmup: usize,
    /// Seed of the query draws ([`question_queries`]).
    pub seed: u64,
    /// Worker `i` is pinned to `pin_cpus[i % len]` (Linux); empty = unpinned.
    pub pin_cpus: Vec<usize>,
    /// Raise the QoS class of the workers (macOS).
    pub qos: bool,
}

/// One question. Times in ns from the run start.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QuestionRecord {
    /// One of the first `warmup` questions.
    pub warmup: bool,
    /// Its searches were queued.
    pub t_start_ns: u64,
    /// Its last search finished.
    pub t_last_shard_ns: u64,
    /// The merged top `k` was ready: the end of the question.
    pub t_done_ns: u64,
    /// Longest service time (dequeue to done) among its searches.
    pub slowest_shard_ns: u64,
    /// Median service time of its searches (the lower median for even `S`).
    pub median_shard_ns: u64,
    /// Sum of its searches' service times: the core-time it cost.
    pub shard_service_sum_ns: u64,
    /// Hits in the merged result (`k`, unless the shards returned fewer).
    pub n_hits: u32,
}

impl QuestionRecord {
    /// Start to merged top `k`.
    pub fn latency_ns(&self) -> u64 {
        self.t_done_ns - self.t_start_ns
    }
}

/// What [`run`] returns.
pub struct FanoutOutput {
    /// One record per question, warm-up first, in question order.
    pub records: Vec<QuestionRecord>,
    /// The merged hits of question `i` are `hits[i * k .. i * k + records[i].n_hits]`.
    pub hits: Vec<Hit>,
    /// Run start to the last question's end.
    pub elapsed_ns: u64,
    /// Whether every pin (Linux) / QoS request (macOS) succeeded.
    pub placement_ok: bool,
}

/// One search to do: shard `shard` of the question in slot `slot`, query row `query`.
#[derive(Clone, Copy)]
struct Item {
    slot: u32,
    shard: u32,
    query: u32,
}

struct QueueState {
    items: VecDeque<Item>,
    next_question: usize,
    completed: usize,
}

/// One search's output, written by the worker that ran it.
struct ShardOut {
    hits: Vec<Hit>,
    service_ns: u64,
    done_ns: u64,
}

/// A question in flight.
struct Slot {
    question: AtomicUsize,
    t_start_ns: AtomicU64,
    remaining: AtomicUsize,
}

struct Shared<'a> {
    searcher: Searcher<'a>,
    params: SearchParams<'a>,
    queries: &'a Matrix,
    cfg: &'a FanoutCfg,
    total: usize,
    epoch: Instant,
    queue: Mutex<QueueState>,
    work: Condvar,
    finished: Condvar,
    slots: Vec<Slot>,
    shard_out: Vec<Mutex<ShardOut>>,
    records: Mutex<(Vec<QuestionRecord>, Vec<Hit>)>,
    placement_ok: AtomicBool,
}

impl Shared<'_> {
    fn now_ns(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    /// Start the next question in `slot`, if any is left. Called with the queue locked.
    fn start_next(&self, q: &mut QueueState, slot: usize, draw: &mut Vec<u32>) -> bool {
        if q.next_question >= self.total {
            return false;
        }
        let question = q.next_question;
        q.next_question += 1;
        let s = &self.slots[slot];
        question_queries(self.cfg.seed, question, self.cfg.shards, self.queries.len(), draw);
        s.question.store(question, Ordering::Relaxed);
        s.remaining.store(self.cfg.shards, Ordering::Relaxed);
        s.t_start_ns.store(self.now_ns(), Ordering::Relaxed);
        for (shard, &query) in draw.iter().enumerate() {
            q.items.push_back(Item { slot: slot as u32, shard: shard as u32, query });
        }
        true
    }
}

/// Run `cfg.warmup + cfg.questions` questions, `cfg.concurrency` at a time,
/// on `cfg.threads` workers. `params.k` is the merged `k` as well as each
/// shard's.
pub fn run(searcher: Searcher, params: SearchParams, queries: &Matrix, cfg: &FanoutCfg) -> FanoutOutput {
    assert!(cfg.shards > 0 && cfg.threads > 0 && cfg.concurrency > 0, "shards, threads and concurrency must be positive");
    assert!(params.k > 0 && !queries.is_empty(), "k must be positive and the query set non-empty");
    let (s, k) = (cfg.shards, params.k);
    let total = cfg.warmup + cfg.questions;
    let c = cfg.concurrency.min(total.max(1));
    let sh = Shared {
        searcher,
        params,
        queries,
        cfg,
        total,
        epoch: Instant::now(),
        queue: Mutex::new(QueueState { items: VecDeque::with_capacity(c * s), next_question: 0, completed: 0 }),
        work: Condvar::new(),
        finished: Condvar::new(),
        slots: (0..c)
            .map(|_| Slot { question: AtomicUsize::new(0), t_start_ns: AtomicU64::new(0), remaining: AtomicUsize::new(0) })
            .collect(),
        shard_out: (0..c * s)
            .map(|_| Mutex::new(ShardOut { hits: Vec::with_capacity(k), service_ns: 0, done_ns: 0 }))
            .collect(),
        records: Mutex::new((vec![QuestionRecord::default(); total], vec![Hit { score: 0.0, id: 0 }; total * k])),
        placement_ok: AtomicBool::new(true),
    };
    let ready = Barrier::new(cfg.threads + 1);
    std::thread::scope(|scope| {
        for wid in 0..cfg.threads {
            let (sh, ready) = (&sh, &ready);
            scope.spawn(move || worker(sh, ready, wid));
        }
        ready.wait(); // every worker placed, its scratch sized
        let mut q = sh.queue.lock().unwrap();
        let mut draw = Vec::with_capacity(s);
        for slot in 0..c {
            sh.start_next(&mut q, slot, &mut draw);
        }
        sh.work.notify_all();
        while q.completed < total {
            q = sh.finished.wait(q).unwrap();
        }
        drop(q);
        sh.work.notify_all();
    });
    let (records, hits) = sh.records.into_inner().unwrap();
    let elapsed_ns = records.iter().map(|r| r.t_done_ns).max().unwrap_or(0);
    FanoutOutput { records, hits, elapsed_ns, placement_ok: sh.placement_ok.load(Ordering::Relaxed) }
}

fn worker(sh: &Shared, ready: &Barrier, wid: usize) {
    if sh.cfg.qos && cfg!(target_os = "macos") && !set_thread_qos_interactive() {
        sh.placement_ok.store(false, Ordering::Relaxed);
    }
    if !sh.cfg.pin_cpus.is_empty() && !pin_to_core(sh.cfg.pin_cpus[wid % sh.cfg.pin_cpus.len()]) {
        sh.placement_ok.store(false, Ordering::Relaxed);
    }
    let (s, k) = (sh.cfg.shards, sh.params.k);
    let mut scratch = Scratch::with_capacity(&sh.searcher, sh.params.kprime, k);
    let mut merged: Vec<Hit> = Vec::with_capacity(s * k);
    let mut service: Vec<u64> = Vec::with_capacity(s);
    let mut draw: Vec<u32> = Vec::with_capacity(s);
    ready.wait();
    loop {
        let item = {
            let mut q = sh.queue.lock().unwrap();
            loop {
                if let Some(it) = q.items.pop_front() {
                    break it;
                }
                if q.completed >= sh.total {
                    return;
                }
                q = sh.work.wait(q).unwrap();
            }
        };
        let t0 = sh.now_ns();
        let hits = sh.searcher.search(sh.queries.row(item.query as usize), &sh.params, &mut scratch);
        let t1 = sh.now_ns();
        let slot = item.slot as usize;
        {
            let mut out = sh.shard_out[slot * s + item.shard as usize].lock().unwrap();
            out.hits.clear();
            out.hits.extend_from_slice(hits);
            out.service_ns = t1 - t0;
            out.done_ns = t1;
        }
        if sh.slots[slot].remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            continue;
        }
        // The question's last search: merge, record, start the next question here.
        merged.clear();
        service.clear();
        let mut last = 0;
        for shard in 0..s {
            let out = sh.shard_out[slot * s + shard].lock().unwrap();
            merged.extend_from_slice(&out.hits);
            service.push(out.service_ns);
            last = last.max(out.done_ns);
        }
        top_k_in_place(&mut merged, k);
        let t_done = sh.now_ns();
        let sum: u64 = service.iter().sum();
        let slowest = service.iter().copied().max().unwrap_or(0);
        let mid = (s - 1) / 2;
        let median = *service.select_nth_unstable(mid).1;
        let question = sh.slots[slot].question.load(Ordering::Relaxed);
        let rec = QuestionRecord {
            warmup: question < sh.cfg.warmup,
            t_start_ns: sh.slots[slot].t_start_ns.load(Ordering::Relaxed),
            t_last_shard_ns: last,
            t_done_ns: t_done,
            slowest_shard_ns: slowest,
            median_shard_ns: median,
            shard_service_sum_ns: sum,
            n_hits: merged.len() as u32,
        };
        {
            let mut r = sh.records.lock().unwrap();
            r.0[question] = rec;
            r.1[question * k..question * k + merged.len()].copy_from_slice(&merged);
        }
        let mut q = sh.queue.lock().unwrap();
        q.completed += 1;
        if sh.start_next(&mut q, slot, &mut draw) {
            sh.work.notify_all();
        } else if q.completed >= sh.total {
            sh.work.notify_all();
            sh.finished.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::ivf::{Ivf, IvfParams};
    use crate::search::CodeParams;

    fn hit(score: f32, id: u32) -> Hit {
        Hit { score, id }
    }

    /// The reference merge: sort everything, keep the first k.
    fn sort_all(lists: &[Vec<Hit>], k: usize) -> Vec<Hit> {
        let mut all: Vec<Hit> = lists.iter().flatten().copied().collect();
        all.sort_by(best_first);
        all.truncate(k);
        all
    }

    #[test]
    fn merge_is_the_global_top_k_with_repeats_and_ties() {
        let lists = vec![
            vec![hit(0.9, 7), hit(0.5, 3), hit(0.1, 1)],
            vec![hit(0.9, 7), hit(0.8, 2), hit(0.5, 2)],
            vec![],
            vec![hit(0.95, 4), hit(0.5, 1)],
        ];
        let mut out = Vec::new();
        merge_topk(lists.iter().map(Vec::as_slice), 5, &mut out);
        // id 7 is kept twice (two stand-in shards); the 0.5 tie goes to the lower id.
        assert_eq!(out, vec![hit(0.95, 4), hit(0.9, 7), hit(0.9, 7), hit(0.8, 2), hit(0.5, 1)]);
        assert_eq!(out, sort_all(&lists, 5));
        // Fewer hits than k: all of them, sorted.
        merge_topk(lists.iter().map(Vec::as_slice), 100, &mut out);
        assert_eq!(out, sort_all(&lists, 100));
        assert_eq!(out.len(), 8);
    }

    #[test]
    fn merge_matches_the_sort_on_random_lists() {
        let mut rng = Rng::new(5);
        let mut out = Vec::with_capacity(1000);
        for trial in 0..200 {
            let n_lists = 1 + rng.below(20);
            let lists: Vec<Vec<Hit>> = (0..n_lists)
                .map(|_| {
                    // Coarse scores so ties are common.
                    let mut l: Vec<Hit> =
                        (0..rng.below(30)).map(|_| hit(rng.below(16) as f32 / 4.0, rng.below(50) as u32)).collect();
                    l.sort_by(best_first);
                    l
                })
                .collect();
            let k = 1 + rng.below(40);
            let cap = out.capacity();
            merge_topk(lists.iter().map(Vec::as_slice), k, &mut out);
            assert_eq!(out, sort_all(&lists, k), "trial {trial}");
            assert_eq!(out.capacity(), cap, "the merge allocated");
        }
    }

    #[test]
    fn cpu_lists() {
        assert_eq!(parse_cpu_list("10-13").unwrap(), vec![10, 11, 12, 13]);
        assert_eq!(parse_cpu_list("0,2, 4-5").unwrap(), vec![0, 2, 4, 5]);
        assert_eq!(parse_cpu_list("7").unwrap(), vec![7]);
        for bad in ["", "a", "5-3", "1-", ","] {
            assert!(parse_cpu_list(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn question_draws_are_deterministic_and_in_range() {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        question_queries(3, 17, 113, 40, &mut a);
        question_queries(3, 17, 113, 40, &mut b);
        assert_eq!(a, b);
        assert_eq!(a.len(), 113);
        assert!(a.iter().all(|&i| i < 40));
        question_queries(3, 18, 113, 40, &mut b);
        assert_ne!(a, b);
    }

    fn toy(n: usize, dim: usize, seed: u64) -> Matrix {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let mut row: Vec<f32> = (0..dim)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x /= norm);
            data.extend(row);
        }
        Matrix::new(dim, data)
    }

    /// On a small index: every question's merged result is the global top k
    /// of plain searches of its drawn queries, for any thread count and
    /// concurrency; with one shard it is exactly the plain search.
    #[test]
    fn questions_merge_plain_searches() {
        let base = toy(900, 16, 3);
        let queries = toy(30, 16, 4);
        let ivf =
            Ivf::build(&base, &IvfParams { codes: Some(CodeParams::default()), ..IvfParams::new(8, 1.2) }).expect("build");
        let searcher = Searcher::of(&ivf);
        let params = SearchParams::new(Budget::Fixed(3), 40, 10);
        let mut scratch = Scratch::new(&searcher);
        let mut draw = Vec::new();
        for (shards, threads, concurrency) in [(1, 1, 1), (1, 3, 2), (7, 3, 1), (7, 2, 3), (13, 4, 4)] {
            let cfg = FanoutCfg { shards, threads, concurrency, questions: 9, warmup: 2, seed: 11, pin_cpus: vec![], qos: false };
            let out = run(searcher, params, &queries, &cfg);
            assert_eq!(out.records.len(), 11);
            assert_eq!(out.records.iter().filter(|r| r.warmup).count(), 2);
            for (qi, r) in out.records.iter().enumerate() {
                question_queries(cfg.seed, qi, shards, queries.len(), &mut draw);
                let lists: Vec<Vec<Hit>> =
                    draw.iter().map(|&i| searcher.search(queries.row(i as usize), &params, &mut scratch).to_vec()).collect();
                let got = &out.hits[qi * params.k..qi * params.k + r.n_hits as usize];
                assert_eq!(got, sort_all(&lists, params.k), "S={shards} T={threads} C={concurrency} question {qi}");
                if shards == 1 {
                    assert_eq!(got, lists[0].as_slice());
                }
                assert!(r.t_start_ns <= r.t_last_shard_ns && r.t_last_shard_ns <= r.t_done_ns);
                assert!(r.median_shard_ns <= r.slowest_shard_ns && r.slowest_shard_ns <= r.shard_service_sum_ns);
                assert!(r.latency_ns() >= r.slowest_shard_ns);
            }
            assert!(out.placement_ok);
            assert_eq!(out.elapsed_ns, out.records.iter().map(|r| r.t_done_ns).max().unwrap());
        }
    }
}
