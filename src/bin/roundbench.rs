//! Microbenchmark of the burst-batched scan (PLAN §5, milestone T4).
//!
//!   cargo run --release --bin roundbench -- \
//!       --index data/index/msmarco_n2200_s1.2_b6 \
//!       --queries data/workloads/subq/queries.256.f16 \
//!       --tasks data/workloads/subq/trecrag.w8.tasks.jsonl,data/workloads/shuffled/subq-trecrag.w8.tasks.jsonl \
//!       --nprobe 220 --kprime 2000 --k 50 --reps 5
//!
//! (scripts/t4_roundbench.py runs the whole T4 table under the machine guard.)
//!
//! One thread, a saved index, real rounds. Every round of every tasks file
//! is answered by each *arm*:
//!
//! - `unbatched`: `Searcher::search` for each query of the round, one after
//!   the other, on one `Scratch`;
//! - `list-outer`, `block-outer`, `interleaved`: `Searcher::search_round`
//!   with that loop nest (`kernel::RoundLoop`).
//!
//! The work is deterministic. Before anything is timed, every arm's hits are
//! compared with the unbatched ones, bit for bit, for every query of every
//! round; a difference aborts the run.
//!
//! **What is reported**, per tasks file and arm:
//!
//! - *work per round*: list scans (`Σ nprobe`), list loads (the union),
//!   blocks scored and blocks loaded. `1 − loads / scans` on lists is the
//!   shared-scan fraction scripts/overlap.py predicts; on blocks it is the
//!   saving in memory traffic the scan realises (lists differ in length, so
//!   the two are close but not equal);
//! - *time per round*: for each round the **median over `--reps` repeats**,
//!   then the mean, median and p95 of that over the rounds; and the mean of
//!   the best repeat. Stage means (prepare, scan, rerank) come from the
//!   same repeats;
//! - *saving*: `1 − arm / unbatched` on mean round time and on scan time.
//!
//! **Order of measurement.** Repeats are outermost, then arms, then rounds.
//! Between two visits to the same round every other round has been answered
//! by every arm, which is far more list data than the caches hold (8 queries
//! × 220 lists × 130 KB ≈ 230 MB per round at w = 8), so every arm meets
//! every round with its lists in DRAM, not in cache, as a server would.
//! One untimed pass first maps the index pages in.
//!
//! **`--threads N`** (N > 1) adds a second table: N threads answer the same
//! rounds at once, each with its own scratch; one lap per arm, the arms
//! interleaved lap by lap, the median lap reported. One thread
//! measures what batching does to the arithmetic; several measure what it
//! does when the workers also compete for memory bandwidth.
//!
//! **`--w1`**: the same queries one at a time, `search` vs `search_round`
//! with a round of one, to show that the single-query path is unchanged.
//!
//! **`--rerank-profile`** (with `--group G` to cut every round into the
//! consecutive groups of `G` a worker is handed): instead of the tables
//! above, profile the tier-2 rerank of each group, to decide whether a
//! *shared* rerank would pay (docs/engine/batch.md §12). Per group it counts
//! the tier-2 records the group's queries ask for and how many of them more
//! than one query asks for, and times (a) the round, (b) the per-query
//! rerank of the group's candidates, cold (right after a scan) and hot
//! (again at once), and (c) a prototype of the shared rerank: sort the
//! (id, query) pairs, fetch and prefetch each distinct record once, score it
//! for every query that asked. The prototype's hits are checked against the
//! round's, bit for bit.
//!
//! Appends one JSON line per (tasks file, arm) to `--out` (default
//! results/t4/roundbench.jsonl). `--machine JSON` is copied into every line:
//! the caller's record of AC power, Low Power Mode and caffeinate.

use onebit::batch::{RoundLoop, RoundScratch, RoundStats};
use onebit::budget::Budget;
use onebit::index::{self, LoadOptions, Verify};
use onebit::io::{F16Matrix, Matrix};
use onebit::search::{Rerank, Scratch, SearchParams, Searcher, Tier2Kind, prefetch_read};
use onebit::topk::Hit;
use serde_json::{Value, json};
use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

fn die(msg: &str) -> ! {
    eprintln!("roundbench: {msg}");
    std::process::exit(2);
}

/// `--name value` pairs and bare `--flag`s.
struct Args(Vec<String>);

impl Args {
    fn str(&self, name: &str) -> Option<&str> {
        let flag = format!("--{name}");
        self.0.iter().position(|a| *a == flag).and_then(|i| self.0.get(i + 1)).map(String::as_str)
    }

    fn has(&self, name: &str) -> bool {
        self.0.iter().any(|a| *a == format!("--{name}"))
    }

    fn or<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        match self.str(name) {
            Some(v) => v.parse().unwrap_or_else(|_| die(&format!("--{name}: cannot parse '{v}'"))),
            None => default,
        }
    }
}

/// The rounds of a tasks file: each a list of rows of the query matrix.
fn read_rounds(path: &str, nq: usize) -> Vec<Vec<usize>> {
    let file = std::fs::File::open(path).unwrap_or_else(|e| die(&format!("cannot open {path}: {e}")));
    let mut rounds = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line.unwrap_or_else(|e| die(&format!("{path}: {e}")));
        if line.trim().is_empty() {
            continue;
        }
        let task: Value = serde_json::from_str(&line).unwrap_or_else(|e| die(&format!("{path}: {e}")));
        for round in task["rounds"].as_array().unwrap_or_else(|| die(&format!("{path}: a task without rounds"))) {
            let rows: Vec<usize> = round
                .as_array()
                .unwrap_or_else(|| die(&format!("{path}: a round that is not an array")))
                .iter()
                .map(|v| v.as_u64().unwrap_or_else(|| die(&format!("{path}: a query index that is not an integer"))) as usize)
                .collect();
            if let Some(&bad) = rows.iter().find(|&&r| r >= nq) {
                die(&format!("{path}: query index {bad} is out of range for {nq} query rows"));
            }
            if !rows.is_empty() {
                rounds.push(rows);
            }
        }
    }
    rounds
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Unbatched,
    Round(RoundLoop),
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Arm::Unbatched => "unbatched",
            Arm::Round(RoundLoop::ListOuter) => "list-outer",
            Arm::Round(RoundLoop::BlockOuter) => "block-outer",
            Arm::Round(RoundLoop::Interleaved) => "interleaved",
        }
    }
}

/// One answered round: wall time and stage times (ns), and the work.
#[derive(Clone, Copy, Default)]
struct Sample {
    total_ns: u64,
    prepare_ns: u64,
    scan_ns: u64,
    rerank_ns: u64,
    /// Collector compactions, summed over the round's queries.
    compactions: u32,
    work: RoundStats,
}

struct Bench<'a> {
    searcher: Searcher<'a>,
    queries: &'a Matrix,
    params: SearchParams<'static>,
    single: Scratch,
    round: RoundScratch,
}

impl Bench<'_> {
    /// Answer one round with one arm. `keep`, when given, receives every
    /// query's hits (for the bit-identity check).
    fn run(&mut self, arm: Arm, rows: &[usize], keep: Option<&mut Vec<Vec<Hit>>>) -> Sample {
        // The slice of query references is built outside the timed region:
        // a server holds the round's queries already.
        let queries = self.queries;
        let local: Vec<&[f32]> = rows.iter().map(|&r| queries.row(r)).collect();
        let mut sample = Sample::default();
        match arm {
            Arm::Unbatched => {
                let t = Instant::now();
                let mut work = RoundStats { queries: rows.len() as u32, ..RoundStats::default() };
                let (mut prepare, mut scan, mut rerank) = (0u64, 0u64, 0u64);
                for q in &local {
                    black_box(self.searcher.search(black_box(q), &self.params, &mut self.single));
                    let st = &self.single.stats;
                    prepare += st.centroid_ns + st.lut_ns;
                    scan += st.scan_ns;
                    rerank += st.rerank_ns;
                    work.list_scans += st.lists_probed;
                    work.codes_scored += st.codes_scanned as u64;
                    sample.compactions += self.single.compactions();
                }
                sample.total_ns = t.elapsed().as_nanos() as u64;
                (sample.prepare_ns, sample.scan_ns, sample.rerank_ns) = (prepare, scan, rerank);
                (work.list_loads, work.codes_loaded, work.groups) = (work.list_scans, work.codes_scored, rows.len() as u32);
                sample.work = work;
                if let Some(keep) = keep {
                    keep.clear();
                    for q in &local {
                        keep.push(self.searcher.search(q, &self.params, &mut self.single).to_vec());
                    }
                }
            }
            Arm::Round(order) => {
                self.round.scan = order;
                let t = Instant::now();
                self.searcher.search_round(black_box(&local), &self.params, &mut self.round);
                black_box(self.round.hits(0));
                sample.total_ns = t.elapsed().as_nanos() as u64;
                let st = self.round.stats;
                (sample.prepare_ns, sample.scan_ns, sample.rerank_ns) = (st.prepare_ns + st.invert_ns, st.scan_ns, st.rerank_ns);
                sample.work = st;
                sample.compactions = (0..rows.len()).map(|i| self.round.compactions(i)).sum();
                if let Some(keep) = keep {
                    keep.clear();
                    keep.extend((0..rows.len()).map(|i| self.round.hits(i).to_vec()));
                }
            }
        }
        sample
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// Nearest-rank percentile of an unsorted slice.
fn percentile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((p * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1]
}

fn median_u64(v: &mut [u64]) -> f64 {
    v.sort_unstable();
    let n = v.len();
    if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] + v[n / 2]) as f64 / 2.0 }
}

fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
    hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
}

/// Buffers of the shared-rerank prototype (`--rerank-profile`), reused for
/// every group: nothing in the timed part allocates after the first group.
struct SharedRerank {
    /// `(id << 16) | query`, sorted: the union of the group's candidates
    /// with, for each record, the queries that asked for it.
    pairs: Vec<u64>,
    keys: Vec<Vec<u64>>,
    /// Per query: `⟨q, anchor⟩` by list, NaN = not computed yet.
    anchor: Vec<Vec<f32>>,
    touched: Vec<Vec<u32>>,
    q_sum: Vec<f32>,
    hits: Vec<Vec<Hit>>,
}

impl SharedRerank {
    fn new(w: usize, nlist: usize) -> Self {
        Self {
            pairs: Vec::new(),
            keys: vec![Vec::new(); w],
            anchor: vec![vec![f32::NAN; nlist]; w],
            touched: vec![Vec::new(); w],
            q_sum: vec![0.0; w],
            hits: vec![Vec::new(); w],
        }
    }

    /// Rerank the candidates of every query of a group in one pass over the
    /// union of their ids: each distinct tier-2 record is prefetched once
    /// and read once, and scored for each query that has it among its
    /// candidates, with the operations of `Searcher::rerank_stage` (the same
    /// scorer on the same record and query, plus the same `⟨q, anchor⟩`), so
    /// the keys are the same bits. Returns (union build ns, scoring and
    /// selection ns).
    fn run(&mut self, searcher: &Searcher, queries: &[&[f32]], cands: &[Vec<Hit>], k: usize, prefetch: usize) -> (u64, u64) {
        let (ivf, codes) = (searcher.ivf(), searcher.codes());
        let t0 = Instant::now();
        self.pairs.clear();
        for (i, c) in cands.iter().enumerate() {
            self.pairs.extend(c.iter().map(|h| (h.id as u64) << 16 | i as u64));
        }
        self.pairs.sort_unstable();
        let t1 = Instant::now();
        let kind = codes.params.tier2.expect("these codes were built without tier 2");
        let (bits, scorer) = (codes.params.tier2_bits, codes.tier2_scorer);
        for (i, q) in queries.iter().enumerate() {
            for &list in &self.touched[i] {
                self.anchor[i][list as usize] = f32::NAN;
            }
            self.touched[i].clear();
            self.keys[i].clear();
            self.q_sum[i] = q.iter().sum();
        }
        let pairs = &self.pairs;
        for (j, &pair) in pairs.iter().enumerate() {
            if prefetch > 0
                && let Some(&ahead) = pairs.get(j + prefetch)
                && ahead >> 16 != pairs[j + prefetch - 1] >> 16
            {
                // Once per distinct record.
                let id = (ahead >> 16) as u32;
                prefetch_read(codes.tier2_record(id));
                if kind == Tier2Kind::Residual {
                    prefetch_read(std::slice::from_ref(&ivf.list_of[id as usize]));
                }
            }
            let (id, i) = ((pair >> 16) as u32, (pair & 0xffff) as usize);
            let q = queries[i];
            let mut score = scorer.score(q, self.q_sum[i], bits, codes.tier2_record(id));
            if kind == Tier2Kind::Residual {
                let list = ivf.list_of[id as usize];
                let anchor = &mut self.anchor[i];
                if anchor[list as usize].is_nan() {
                    anchor[list as usize] = onebit::flat::dot(ivf.anchors.row(list as usize), q);
                    self.touched[i].push(list);
                }
                score += anchor[list as usize];
            }
            self.keys[i].push(onebit::collect::key(score, id));
        }
        for (keys, hits) in self.keys.iter_mut().zip(&mut self.hits).take(queries.len()) {
            let k = k.min(keys.len());
            hits.clear();
            if k > 0 {
                if k < keys.len() {
                    onebit::collect::select_best(keys, k);
                }
                keys[..k].sort_unstable_by(|a, b| b.cmp(a));
                hits.extend(keys[..k].iter().map(|&key| onebit::collect::unkey(key)));
            }
        }
        (t1.duration_since(t0).as_nanos() as u64, t1.elapsed().as_nanos() as u64)
    }
}

/// `--rerank-profile`: see the module docs. One JSON line per tasks file.
#[allow(clippy::too_many_arguments)]
fn rerank_profile(
    searcher: Searcher,
    queries: &Matrix,
    params: SearchParams<'static>,
    groups: &[Vec<usize>],
    reps: usize,
    path: &str,
    g: usize,
    machine: &Value,
    out: &mut std::fs::File,
) {
    let (ivf, codes) = (searcher.ivf(), searcher.codes());
    let (nprobe, kprime, k) = (params.budget.cap(ivf.nlist), params.kprime, params.k);
    let max_w = groups.iter().map(Vec::len).max().unwrap();
    let mut round = RoundScratch::new(&searcher, max_w, nprobe, kprime, k);
    let mut single = Scratch::with_capacity(&searcher, kprime, k);
    let mut shared = SharedRerank::new(max_w, ivf.nlist);
    // The cache state a rerank starts from in the round path: right after
    // the group's shared scan. A round without a rerank reproduces it.
    let scan_only = SearchParams { rerank: Rerank::None, ..params };

    // Per group: the counts (deterministic) and the per-repeat times.
    let mut counts: Vec<[f64; 3]> = Vec::with_capacity(groups.len()); // requests, distinct, asked for by >= 2
    let mut times: Vec<Vec<[u64; 7]>> = vec![Vec::with_capacity(reps); groups.len()];
    let mut cands: Vec<Vec<Vec<Hit>>> = Vec::with_capacity(groups.len());
    for rows in groups {
        let local: Vec<&[f32]> = rows.iter().map(|&r| queries.row(r)).collect();
        searcher.search_round(&local, &params, &mut round);
        let c: Vec<Vec<Hit>> = (0..rows.len()).map(|i| round.query(i).candidates().to_vec()).collect();
        // The prototype must return the round's hits, bit for bit.
        shared.run(&searcher, &local, &c, k, params.prefetch);
        for i in 0..rows.len() {
            if bits(&shared.hits[i]) != bits(round.hits(i)) {
                die(&format!("{path}: the shared-rerank prototype differs from the round on query {i} of group {rows:?}"));
            }
            if bits(searcher.rerank(local[i], &c[i], &params, &mut single)) != bits(round.hits(i)) {
                die(&format!("{path}: Searcher::rerank differs from the round on query {i} of group {rows:?}"));
            }
        }
        let mut ids: Vec<u32> = c.iter().flatten().map(|h| h.id).collect();
        ids.sort_unstable();
        let requests = ids.len();
        let (mut distinct, mut multi, mut at) = (0usize, 0usize, 0usize);
        while at < ids.len() {
            let run = ids[at..].iter().take_while(|&&x| x == ids[at]).count();
            distinct += 1;
            multi += (run > 1) as usize;
            at += run;
        }
        counts.push([requests as f64, distinct as f64, multi as f64]);
        cands.push(c);
    }
    for _ in 0..reps {
        for (gi, rows) in groups.iter().enumerate() {
            let local: Vec<&[f32]> = rows.iter().map(|&r| queries.row(r)).collect();
            let c = &cands[gi];
            // (0, 1) the round as built, and the rerank stage inside it.
            let t = Instant::now();
            searcher.search_round(black_box(&local), &params, &mut round);
            black_box(round.hits(0));
            let total = t.elapsed().as_nanos() as u64;
            let in_round: u64 = (0..rows.len()).map(|i| round.query_stats(i).rerank_ns).sum();
            // (2) per-query rerank, cold: after a scan of the group.
            searcher.search_round(&local, &scan_only, &mut round);
            let t = Instant::now();
            for (q, c) in local.iter().zip(c) {
                black_box(searcher.rerank(q, c, &params, &mut single));
            }
            let cold = t.elapsed().as_nanos() as u64;
            // (3) the same again at once: every record is in cache.
            let t = Instant::now();
            for (q, c) in local.iter().zip(c) {
                black_box(searcher.rerank(q, c, &params, &mut single));
            }
            let hot = t.elapsed().as_nanos() as u64;
            // (4, 5) the shared prototype, cold.
            searcher.search_round(&local, &scan_only, &mut round);
            let (union_ns, score_ns) = shared.run(&searcher, black_box(&local), c, k, params.prefetch);
            black_box(&shared.hits);
            // (6) and hot.
            let (_, score_hot) = shared.run(&searcher, black_box(&local), c, k, params.prefetch);
            times[gi].push([total, in_round, cold, hot, union_ns, score_ns, score_hot]);
        }
    }
    let col = |j: usize| -> f64 { mean(&times.iter().map(|s| median_u64(&mut s.iter().map(|x| x[j]).collect::<Vec<_>>()) / 1e6).collect::<Vec<_>>()) };
    let [round_ms, in_round, cold, hot, union_ms, score_ms, score_hot] = [col(0), col(1), col(2), col(3), col(4), col(5), col(6)];
    let cnt = |j: usize| mean(&counts.iter().map(|c| c[j]).collect::<Vec<_>>());
    let (requests, distinct, multi) = (cnt(0), cnt(1), cnt(2));
    // Means over groups of the per-group fractions.
    let multi_records = mean(&counts.iter().map(|c| c[2] / c[1].max(1.0)).collect::<Vec<_>>());
    let dup_requests = mean(&counts.iter().map(|c| 1.0 - c[1] / c[0].max(1.0)).collect::<Vec<_>>());
    let w_mean = groups.iter().map(Vec::len).sum::<usize>() as f64 / groups.len() as f64;
    println!(
        "\n{path} (groups of {g}): {} groups, mean size {w_mean:.2}\n  tier-2 requests/group {requests:.0}, distinct records {distinct:.0}, asked for by >= 2 queries {multi:.0} \
         ({:.1}% of the records); requests a shared fetch saves {:.1}%\n  round {round_ms:.3} ms; rerank inside it {in_round:.3} ms ({:.1}% of the round)\n  \
         per-query rerank of the group: cold {cold:.3} ms, hot {hot:.3} ms (memory wait {:.0}% of cold)\n  \
         shared prototype: union build {union_ms:.3} ms + score {score_ms:.3} ms (hot {score_hot:.3})\n  \
         round time saved: {:+.2}% as built (union build included), {:+.2}% if the union were free",
        groups.len(),
        100.0 * multi_records,
        100.0 * dup_requests,
        100.0 * in_round / round_ms,
        100.0 * (1.0 - hot / cold),
        100.0 * (cold - union_ms - score_ms) / round_ms,
        100.0 * (cold - score_ms) / round_ms,
    );
    let line = json!({
        "bench": "rerank-profile", "tasks": path, "group": g, "groups": groups.len(), "mean_group_size": w_mean,
        "nprobe": nprobe, "kprime": kprime, "k": k, "reps": reps, "tier2_bytes": codes.tier2_bytes, "prefetch": params.prefetch,
        "requests_per_group": requests, "distinct_records_per_group": distinct, "multi_requested_records_per_group": multi,
        "multi_requested_record_fraction": multi_records, "duplicate_request_fraction": dup_requests,
        "round_ms": round_ms, "rerank_in_round_ms": in_round, "rerank_share_of_round": in_round / round_ms,
        "per_query_rerank_ms": {"cold": cold, "hot": hot},
        "shared_rerank_ms": {"union_build": union_ms, "score": score_ms, "score_hot": score_hot},
        "round_saving": {"as_built": (cold - union_ms - score_ms) / round_ms, "union_free": (cold - score_ms) / round_ms},
        "kernel": onebit::kernel::Kernel::detect().name(), "arch": std::env::consts::ARCH,
        "machine": machine, "git": index::git_sha(),
    });
    writeln!(out, "{line}").unwrap_or_else(|e| die(&format!("--out: {e}")));
}

fn main() {
    let args = Args(std::env::args().skip(1).collect());
    let dir = args.str("index").unwrap_or_else(|| die("--index DIR is required"));
    let verify = if args.has("verify") { Verify::Full } else { Verify::Shape };
    let loaded = index::load(dir, &LoadOptions { verify }).unwrap_or_else(|e| die(&format!("cannot load {dir}: {e}")));
    let ivf = &loaded.ivf;
    let searcher = Searcher::of(ivf);
    let qpath = args.str("queries").unwrap_or_else(|| die("--queries FILE.f16 is required"));
    let queries = F16Matrix::open(qpath, ivf.dim).unwrap_or_else(|e| die(&format!("cannot open {qpath}: {e}"))).to_matrix();
    let tasks: Vec<&str> = args.str("tasks").unwrap_or_else(|| die("--tasks A.jsonl[,B.jsonl…] is required")).split(',').collect();
    let (nprobe, kprime, k): (usize, usize, usize) = (args.or("nprobe", 220), args.or("kprime", 2000), args.or("k", 50));
    let reps: usize = args.or("reps", 5).max(1);
    let max_rounds: usize = args.or("max-rounds", usize::MAX);
    let max_union: usize = args.or("max-union-lists", usize::MAX);
    let threads: usize = args.or("threads", 1);
    let single_table = !args.has("threads-only");
    let out_path = args.str("out").unwrap_or("results/t4/roundbench.jsonl");
    let machine: Value = args.str("machine").map_or(Value::Null, |m| serde_json::from_str(m).unwrap_or(json!(m)));
    let arms: Vec<Arm> = match args.str("arms") {
        None => vec![Arm::Unbatched, Arm::Round(RoundLoop::ListOuter), Arm::Round(RoundLoop::BlockOuter), Arm::Round(RoundLoop::Interleaved)],
        Some(list) => list
            .split(',')
            .map(|a| match a {
                "unbatched" => Arm::Unbatched,
                "list-outer" => Arm::Round(RoundLoop::ListOuter),
                "block-outer" => Arm::Round(RoundLoop::BlockOuter),
                "interleaved" => Arm::Round(RoundLoop::Interleaved),
                other => die(&format!("unknown arm '{other}' (unbatched, list-outer, block-outer, interleaved)")),
            })
            .collect(),
    };
    if arms.first() != Some(&Arm::Unbatched) {
        die("the first arm must be 'unbatched' (it is the reference for the bit-identity check and the savings)");
    }

    let mut params = SearchParams::new(Budget::Fixed(nprobe), kprime, k);
    // Tier-2 prefetch distance (0 = none): only to show what the rerank costs without it.
    params.prefetch = args.or("prefetch", params.prefetch);
    println!(
        "roundbench: {dir} (n {} + {} copies, nlist {}, dim {}), nprobe {nprobe}, k' {kprime}, k {k}, {reps} reps, kernel {}",
        ivf.n(),
        ivf.copies(),
        ivf.nlist,
        ivf.dim,
        onebit::kernel::Kernel::detect().name()
    );
    if machine != Value::Null {
        println!("machine: {machine}");
    }
    let git = index::git_sha();
    std::fs::create_dir_all(std::path::Path::new(out_path).parent().unwrap_or(std::path::Path::new("."))).ok();
    let mut out = OpenOptions::new().create(true).append(true).open(out_path).unwrap_or_else(|e| die(&format!("{out_path}: {e}")));

    for path in tasks {
        let mut rounds = read_rounds(path, queries.len());
        if !args.has("rerank-profile") {
            rounds.truncate(max_rounds);
        }
        if rounds.is_empty() {
            die(&format!("{path}: no rounds"));
        }
        if args.has("rerank-profile") {
            let g: usize = args.or("group", usize::MAX).max(1);
            let mut groups: Vec<Vec<usize>> = rounds.iter().flat_map(|r| r.chunks(g).map(<[usize]>::to_vec)).collect();
            groups.truncate(max_rounds);
            let g = groups.iter().map(Vec::len).max().unwrap();
            rerank_profile(searcher, &queries, params, &groups, reps, path, g, &machine, &mut out);
            continue;
        }
        let max_w = rounds.iter().map(Vec::len).max().unwrap();
        let mut bench = Bench {
            searcher,
            queries: &queries,
            params,
            single: Scratch::with_capacity(&searcher, kprime, k),
            round: RoundScratch::new(&searcher, max_w, nprobe, kprime, k),
        };
        bench.round.max_union_lists = max_union;

        // ---- Untimed: map the pages in, and check every arm, bit for bit.
        let (mut want, mut got) = (Vec::new(), Vec::new());
        for rows in &rounds {
            bench.run(Arm::Unbatched, rows, Some(&mut want));
            for &arm in &arms[1..] {
                bench.run(arm, rows, Some(&mut got));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    if bits(g) != bits(w) {
                        die(&format!("{path}: arm {} differs from the unbatched search on query {i} of round {rows:?}", arm.name()));
                    }
                }
            }
        }

        // ---- Timed: reps × arms × rounds.
        let mut samples: Vec<Vec<Vec<Sample>>> = vec![vec![Vec::with_capacity(reps); rounds.len()]; arms.len()];
        for _ in 0..if single_table { reps } else { 0 } {
            for (a, &arm) in arms.iter().enumerate() {
                for (r, rows) in rounds.iter().enumerate() {
                    samples[a][r].push(bench.run(arm, rows, None));
                }
            }
        }

        // ---- Report.
        let w_mean = rounds.iter().map(Vec::len).sum::<usize>() as f64 / rounds.len() as f64;
        println!("\n{path}: {} rounds, mean width {w_mean:.2}", rounds.len());
        if single_table {
            println!(
            "  {:<12} {:>9} {:>9} {:>7} {:>11} {:>11} {:>7} | {:>9} {:>9} {:>9} {:>9} | {:>8} {:>8} {:>8} | {:>7} {:>7} | {:>7}",
            "arm", "scans/rd", "loads/rd", "shared", "blk scored", "blk loaded", "saved", "mean ms", "med ms", "p95 ms", "best ms", "prep ms", "scan ms", "rerank", "Δround", "Δscan", "compact"
            );
        }
        let mut base = (0.0, 0.0);
        for (a, &arm) in arms.iter().enumerate().filter(|_| single_table) {
            let per_round = |f: &dyn Fn(&Sample) -> u64| -> Vec<f64> {
                samples[a].iter().map(|s| median_u64(&mut s.iter().map(f).collect::<Vec<_>>()) / 1e6).collect()
            };
            let total = per_round(&|s| s.total_ns);
            let best: Vec<f64> = samples[a].iter().map(|s| s.iter().map(|x| x.total_ns).min().unwrap() as f64 / 1e6).collect();
            let (prepare, scan, rerank) = (mean(&per_round(&|s| s.prepare_ns)), mean(&per_round(&|s| s.scan_ns)), mean(&per_round(&|s| s.rerank_ns)));
            let work = |f: &dyn Fn(&RoundStats) -> f64| mean(&samples[a].iter().map(|s| f(&s[0].work)).collect::<Vec<_>>());
            let (scans, loads) = (work(&|w| w.list_scans as f64), work(&|w| w.list_loads as f64));
            // Blocks: the unbatched arm reports none of its own (it would be
            // the `block_scores` of any round arm), so take them from codes.
            let (scored, loaded) = (work(&|w| w.codes_scored as f64) / 32.0, work(&|w| w.codes_loaded as f64) / 32.0);
            // Mean over rounds of the per-round shared fraction: the
            // statistic of scripts/overlap.py.
            let shared = work(&|w| 1.0 - w.list_loads as f64 / w.list_scans.max(1) as f64);
            let saved = work(&|w| 1.0 - w.codes_loaded as f64 / w.codes_scored.max(1) as f64);
            let groups = work(&|w| w.groups as f64);
            let compactions = mean(&samples[a].iter().map(|s| s[0].compactions as f64).collect::<Vec<_>>());
            if arm == Arm::Unbatched {
                base = (mean(&total), scan);
            }
            let (d_round, d_scan) = (1.0 - mean(&total) / base.0, 1.0 - scan / base.1);
            println!(
                "  {:<12} {:>9.1} {:>9.1} {:>7.3} {:>11.0} {:>11.0} {:>7.3} | {:>9.3} {:>9.3} {:>9.3} {:>9.3} | {:>8.3} {:>8.3} {:>8.3} | {:>6.1}% {:>6.1}% | {:>7.1}",
                arm.name(), scans, loads, shared, scored, loaded, saved,
                mean(&total), percentile(&total, 0.5), percentile(&total, 0.95), mean(&best),
                prepare, scan, rerank, 100.0 * d_round, 100.0 * d_scan, compactions
            );
            let line = json!({
                "bench": "roundbench", "tasks": path, "arm": arm.name(), "index": dir, "queries": qpath,
                "nprobe": nprobe, "kprime": kprime, "k": k, "reps": reps, "rounds": rounds.len(), "mean_width": w_mean,
                "max_union_lists": if max_union == usize::MAX { Value::Null } else { json!(max_union) },
                "groups_per_round": groups, "collector_compactions_per_round": compactions,
                "list_scans_per_round": scans, "list_loads_per_round": loads, "shared_scan_fraction": shared,
                "blocks_scored_per_round": scored, "blocks_loaded_per_round": loaded, "code_load_saving": saved,
                "round_ms": {"mean": mean(&total), "p50": percentile(&total, 0.5), "p95": percentile(&total, 0.95), "mean_of_best": mean(&best)},
                "stage_ms": {"prepare": prepare, "scan": scan, "rerank": rerank},
                "saving_vs_unbatched": {"round": d_round, "scan": d_scan},
                "kernel": onebit::kernel::Kernel::detect().name(), "arch": std::env::consts::ARCH,
                "machine": machine, "git": git,
            });
            writeln!(out, "{line}").unwrap_or_else(|e| die(&format!("{out_path}: {e}")));
        }

        // ---- Several workers at once: the same rounds, every thread its own
        // scratch and its own starting round, all arms in turn. Per arm: the
        // mean time a thread needs per round while the others are scanning
        // too (they compete for memory bandwidth and, beyond the
        // performance cores, for fast cores).
        if threads > 1 {
            println!("  {threads} threads, each answering all {} rounds, {reps} laps per arm (arms interleaved lap by lap):", rounds.len());
            // laps[arm][lap] = (mean ms per round over the threads, slowest thread, mean scan ms)
            let mut laps: Vec<Vec<(f64, f64, f64)>> = vec![Vec::with_capacity(reps); arms.len()];
            for _ in 0..reps {
                for (a, &arm) in arms.iter().enumerate() {
                    let barrier = std::sync::Barrier::new(threads);
                    let (rounds, queries, barrier) = (&rounds, &queries, &barrier);
                    let per_thread: Vec<(f64, f64)> = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..threads)
                            .map(|t| {
                                scope.spawn(move || {
                                    let mut bench = Bench {
                                        searcher,
                                        queries,
                                        params,
                                        single: Scratch::with_capacity(&searcher, kprime, k),
                                        round: RoundScratch::new(&searcher, max_w, nprobe, kprime, k),
                                    };
                                    bench.round.max_union_lists = max_union;
                                    let first = t * rounds.len() / threads;
                                    // A few untimed rounds so every thread's scratch is warm.
                                    for r in 0..rounds.len().min(4) {
                                        bench.run(arm, &rounds[(first + r) % rounds.len()], None);
                                    }
                                    barrier.wait();
                                    let (mut total, mut scan) = (0u64, 0u64);
                                    for r in 0..rounds.len() {
                                        let s = bench.run(arm, &rounds[(first + r) % rounds.len()], None);
                                        total += s.total_ns;
                                        scan += s.scan_ns;
                                    }
                                    let n = rounds.len() as f64;
                                    (total as f64 / n / 1e6, scan as f64 / n / 1e6)
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().expect("a bench thread panicked")).collect()
                    });
                    let totals: Vec<f64> = per_thread.iter().map(|p| p.0).collect();
                    let slowest = totals.iter().cloned().fold(0.0, f64::max);
                    laps[a].push((mean(&totals), slowest, mean(&per_thread.iter().map(|p| p.1).collect::<Vec<_>>())));
                }
            }
            let mut base = 0.0;
            for (a, &arm) in arms.iter().enumerate() {
                let col = |f: &dyn Fn(&(f64, f64, f64)) -> f64| -> Vec<f64> { laps[a].iter().map(f).collect() };
                let rounds_ms = col(&|l| l.0);
                let (round_ms, slowest, scan_ms) = (percentile(&rounds_ms, 0.5), percentile(&col(&|l| l.1), 0.5), percentile(&col(&|l| l.2), 0.5));
                let (lo, hi) = (rounds_ms.iter().cloned().fold(f64::MAX, f64::min), rounds_ms.iter().cloned().fold(0.0, f64::max));
                if arm == Arm::Unbatched {
                    base = round_ms;
                }
                println!(
                    "    {:<12} {:>8.3} ms/round (median lap; laps {:.3}..{:.3}; slowest thread {:.3}), scan {:>8.3} ms, {:>7.1} rounds/s, Δround {:>5.1}%",
                    arm.name(), round_ms, lo, hi, slowest, scan_ms, threads as f64 * 1e3 / round_ms, 100.0 * (1.0 - round_ms / base)
                );
                let line = json!({
                    "bench": "roundbench-threads", "tasks": path, "arm": arm.name(), "index": dir, "threads": threads,
                    "nprobe": nprobe, "kprime": kprime, "k": k, "laps": reps, "rounds": rounds.len(), "mean_width": w_mean,
                    "round_ms": {"mean": round_ms, "lap_min": lo, "lap_max": hi, "slowest_thread": slowest}, "scan_ms": scan_ms,
                    "rounds_per_s": threads as f64 * 1e3 / round_ms, "saving_vs_unbatched": 1.0 - round_ms / base,
                    "machine": machine, "git": git,
                });
                writeln!(out, "{line}").unwrap_or_else(|e| die(&format!("{out_path}: {e}")));
            }
        }

        // ---- The single-query path: `search` vs a round of one.
        if args.has("w1") {
            let rows: Vec<usize> = {
                let mut all: Vec<usize> = rounds.iter().flatten().copied().collect();
                all.sort_unstable();
                all.dedup();
                all
            };
            let mut t = [vec![Vec::with_capacity(reps); rows.len()], vec![Vec::with_capacity(reps); rows.len()]];
            for rep in 0..2 * reps {
                // Alternate which arm goes first, so neither always follows the other.
                for arm in [rep % 2, 1 - rep % 2] {
                    for (i, &row) in rows.iter().enumerate() {
                        let q = queries.row(row);
                        let t0 = Instant::now();
                        if arm == 0 {
                            black_box(bench.searcher.search(black_box(q), &params, &mut bench.single));
                        } else {
                            bench.searcher.search_round(black_box(&[q]), &params, &mut bench.round);
                            black_box(bench.round.hits(0));
                        }
                        t[arm][i].push(t0.elapsed().as_nanos() as u64);
                    }
                }
            }
            let per = |arm: usize| -> Vec<f64> { t[arm].iter().map(|s| median_u64(&mut s.clone()) / 1e6).collect() };
            let (single, round) = (per(0), per(1));
            // Per-repeat means: the spread of each arm against itself.
            let rep_means = |arm: usize| -> Vec<f64> {
                (0..2 * reps).map(|r| t[arm].iter().map(|s| s[r] as f64).sum::<f64>() / rows.len() as f64 / 1e6).collect()
            };
            let (rs, rr) = (rep_means(0), rep_means(1));
            let spread = |v: &[f64]| (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max));
            println!(
                "  w = 1, {} distinct queries, {} repeats each: search {:.4} ms/query (repeat means {:.4}..{:.4}), search_round {:.4} ms/query ({:.4}..{:.4}), ratio {:.4}",
                rows.len(), 2 * reps, mean(&single), spread(&rs).0, spread(&rs).1, mean(&round), spread(&rr).0, spread(&rr).1, mean(&round) / mean(&single)
            );
            let line = json!({
                "bench": "roundbench-w1", "tasks": path, "index": dir, "nprobe": nprobe, "kprime": kprime, "k": k,
                "queries": rows.len(), "repeats": 2 * reps,
                "search_ms": {"mean": mean(&single), "repeat_mean_min": spread(&rs).0, "repeat_mean_max": spread(&rs).1},
                "search_round_ms": {"mean": mean(&round), "repeat_mean_min": spread(&rr).0, "repeat_mean_max": spread(&rr).1},
                "ratio": mean(&round) / mean(&single), "machine": machine, "git": git,
            });
            writeln!(out, "{line}").unwrap_or_else(|e| die(&format!("{out_path}: {e}")));
        }
    }
}
