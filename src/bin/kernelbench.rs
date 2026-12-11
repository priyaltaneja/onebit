//! Microbenchmark of the tier-1 scan kernel (PLAN §2.4, milestone B3).
//!
//!   cargo run --release --bin kernelbench
//!
//! One thread, synthetic data, D = 256 (32-byte codes, 1 KB blocks), lists of
//! 1,024 codes = 32 full blocks. Lists are whole blocks on purpose: every
//! slot the kernel scores is then a code that is counted, so "codes per
//! second" is not flattered by padding. (The partial last block of a real
//! list costs the same as a full one; it is covered by the tests, not here.)
//! Appends one JSON line per row to results/runs.jsonl.
//!
//! **Two data sizes.**
//!
//! - *L2*: 32 distinct lists = 1,024 blocks = 1 MB of codes (plus 64 KB of
//!   scales and 128 KB of ids), scanned over and over. Eight times the L1
//!   data cache (128 KB on an M5 performance core), a fraction of L2
//!   (16 MB): this measures the kernel's compute cost.
//! - *DRAM*: 4,000 lists = 4.1 M codes = 128,000 blocks = 131 MB, scanned
//!   once per run. Larger than every cache: this measures what the kernel
//!   does when each block comes from memory.
//!
//! **Two workloads per size.**
//!
//! - *kernel*: the heap threshold is +∞, so every code is scored and
//!   compared but none survives. The cost of the integer stage, the float
//!   stage and the mask, and nothing else.
//! - *scan*: the real thing, keeping the best k′ = 500, with a fresh
//!   collector for every pass over the data. In the L2 case a pass is 32
//!   distinct lists, 32,768 codes: the shape of an `nprobe = 32` query (no
//!   code is seen twice by the same collector). In the DRAM case a pass is
//!   all 4.1 M codes, so almost nothing is pushed after the start.
//!
//!   Each scan row exists twice (B4): *heap* is B3's `TopK` (a binary heap,
//!   one sift per accepted candidate; allocated per pass, as B3 did), and
//!   *buffer* is `collect::Collector` (append, select the best k′ when 2k′
//!   have piled up; one preallocated buffer, and the final selection down
//!   to k′ is inside the timed region).
//!
//! **Rerank prefetch (B4).** A third table times the tier-2 rerank loop on
//! synthetic 6-bit records (196 B): 500 records at random ids per query,
//! with the record `d` candidates ahead prefetched, for `d` = 0 (off), 4, 8
//! and 16. Two sizes: 100,000 records (20 MB, the size of dbpedia-100k's
//! tier 2) and 2,000,000 records (392 MB, far beyond every cache).
//!
//! **Roofline.** For the DRAM case the same 131 MB are also just *read*
//! (a wrapping sum of 64-bit words): the single-stream bandwidth of this core
//! right now. A scan near that number is memory-bound and cannot be made
//! faster by better arithmetic; a scan far below it is compute-bound.
//!
//! **Cycles per code** are derived, not measured: seconds × an assumed clock
//! (4.4 GHz, an M5 performance core at full speed; override with the env var
//! `ONEBIT_GHZ`). macOS offers no unprivileged cycle counter on Apple
//! silicon. If the core is throttled or shared, the true cycle count is lower
//! than reported.
//!
//! **Method.** Each row: one untimed warm-up run, then `RUNS` short timed
//! runs (a few milliseconds each). The table shows the **median** run and
//! the **best** run. On a quiet machine the two agree. On a busy one the
//! median says what this process got, and the best run (the one least
//! disturbed by other processes) is the closer estimate of what the code
//! costs; noise can only make a run slower, never faster. Inputs and outputs
//! go through `std::hint::black_box` so the work cannot be optimised away.

use half::f16;
use onebit::ivf::SplitMix64;
use onebit::collect::{Collector, Sink};
use onebit::kernel::{self, Kernel, LutF32, LutU8};
use onebit::quant;
use onebit::search::prefetch_read;
use onebit::topk::{Hit, TopK};
use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

const DIM: usize = 256;
const CODE_BYTES: usize = DIM / 8;
/// Codes per list: 32 full blocks (see the header for why not 1,000).
const LIST: usize = 1024;
/// Lists in the L2 case: one simulated `nprobe = 32` query.
const L2_LISTS: usize = 32;
const KPRIME: usize = 500;
/// Timed runs per row.
const RUNS: usize = 31;
/// Synthetic lists in the layout `search::Codes` uses: per list, whole
/// blocks; scales and ids unpadded.
struct Data {
    lists: usize,
    blocks: Vec<u8>,
    scales: Vec<f16>,
    ids: Vec<u32>,
    /// `⟨q, anchor⟩` stand-in, one per list.
    s_m: Vec<f32>,
}

impl Data {
    /// Random bits (random bytes written straight into the blocks; every
    /// slot is a real code), scales around 0.05 like dbpedia residuals, and
    /// a different exact term per list.
    fn new(lists: usize, rng: &mut SplitMix64) -> Self {
        let blocks_per_list = kernel::blocks_for(LIST);
        let mut blocks = vec![0u8; lists * blocks_per_list * kernel::block_bytes(DIM)];
        for word in blocks.chunks_exact_mut(8) {
            word.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        let n = lists * LIST;
        Self {
            lists,
            blocks,
            scales: (0..n).map(|_| f16::from_f32(0.05 + 0.02 * rng.next_f32_signed())).collect(),
            ids: (0..n as u32).collect(),
            s_m: (0..lists).map(|_| 0.3 + 0.1 * rng.next_f32_signed()).collect(),
        }
    }

    fn codes(&self) -> usize {
        self.lists * LIST
    }

    /// Scan list `l` into `top`.
    #[inline]
    fn scan_list<S: Sink>(&self, kernel: Kernel, lut: &LutU8, l: usize, top: &mut S) {
        let list_bytes = kernel::blocks_for(LIST) * kernel::block_bytes(DIM);
        kernel.scan_list(
            lut,
            &self.blocks[l * list_bytes..(l + 1) * list_bytes],
            &self.scales[l * LIST..(l + 1) * LIST],
            &self.ids[l * LIST..(l + 1) * LIST],
            self.s_m[l],
            top,
        );
    }
}

/// The `Collector` algorithm with the candidates kept as `(score, id)`
/// structs and compared field by field, instead of as one `u64` key. Exists
/// only here, to measure what the key representation is worth.
struct PairBuffer {
    k: usize,
    hits: Vec<Hit>,
    threshold: f32,
}

impl PairBuffer {
    fn with_capacity(k: usize) -> Self {
        Self { k, hits: Vec::with_capacity(2 * k), threshold: f32::NEG_INFINITY }
    }

    fn reset(&mut self) {
        self.hits.clear();
        self.threshold = f32::NEG_INFINITY;
    }

    fn best_first(a: &Hit, b: &Hit) -> std::cmp::Ordering {
        b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
    }

    fn finish(&mut self) -> &[Hit] {
        if self.hits.len() > self.k {
            self.hits.select_nth_unstable_by(self.k - 1, Self::best_first);
            self.hits.truncate(self.k);
        }
        &self.hits
    }
}

impl Sink for PairBuffer {
    fn threshold(&self) -> f32 {
        self.threshold
    }

    #[inline]
    fn push(&mut self, score: f32, id: u32) {
        if score < self.threshold {
            return;
        }
        self.hits.push(Hit { score, id });
        if self.hits.len() == 2 * self.k {
            let (_, kth, _) = self.hits.select_nth_unstable_by(self.k - 1, Self::best_first);
            self.threshold = kth.score;
            self.hits.truncate(self.k);
        }
    }
}

/// A heap whose threshold is +∞: nothing can enter, so a scan into it is
/// pure kernel work.
fn closed_heap() -> TopK {
    let mut top = TopK::new(1);
    top.push(f32::INFINITY, 0);
    top
}

/// Median, min and max of `RUNS` timings of `run` (seconds), after one
/// untimed call.
fn time(mut run: impl FnMut()) -> (f64, f64, f64) {
    run();
    let mut secs: Vec<f64> = (0..RUNS)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed().as_secs_f64()
        })
        .collect();
    secs.sort_by(f64::total_cmp);
    (secs[RUNS / 2], secs[0], secs[RUNS - 1])
}

/// Short git SHA of the working tree, `-dirty` if tracked files have
/// uncommitted changes, "unknown" outside a checkout (as in bench.rs).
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

/// Append one line to results/runs.jsonl: `fields` (the inside of a JSON
/// object, no braces) plus what every kernelbench row carries.
fn append_result(fields: &str, sha: &str) -> std::io::Result<()> {
    std::fs::create_dir_all("results")?;
    let mut out = OpenOptions::new().create(true).append(true).open("results/runs.jsonl")?;
    writeln!(
        out,
        r#"{{"index":"kernelbench","arch":"{}",{fields},"dim":{DIM},"list":{LIST},"runs":{RUNS},"git":"{sha}"}}"#,
        std::env::consts::ARCH
    )
}

struct Row {
    case: &'static str,
    what: String,
    /// Codes scored per timed run.
    codes: f64,
    /// Seconds per run: median, fastest, slowest.
    secs: (f64, f64, f64),
}

fn report(rows: &[Row], ghz: f64, sha: &str) -> std::io::Result<()> {
    println!(
        "\n{:<5} {:<46} {:>9} {:>9} {:>9} | {:>11} {:>10}   (cycles and GB/s from the best run)",
        "case", "what", "median", "best", "worst", "cycles/code", "GB/s codes"
    );
    println!("{:<5} {:<46} {:>29} |", "", "", "G codes/s");
    for r in rows {
        let rate = |secs: f64| r.codes / secs / 1e9;
        let (median, slow, fast) = (rate(r.secs.0), rate(r.secs.2), rate(r.secs.1));
        println!(
            "{:<5} {:<46} {:>9.3} {:>9.3} {:>9.3} | {:>11.2} {:>10.1}",
            r.case,
            r.what,
            median,
            fast,
            slow,
            ghz / fast,
            fast * CODE_BYTES as f64
        );
        append_result(
            &format!(
                r#""case":"{}","what":"{}","kprime":{KPRIME},"codes_per_run":{},"gcodes_per_s_median":{median:.4},"gcodes_per_s_worst":{slow:.4},"gcodes_per_s_best":{fast:.4},"assumed_ghz":{ghz},"cycles_per_code_best":{:.3},"gb_per_s_codes_best":{:.2}"#,
                r.case,
                r.what,
                r.codes,
                ghz / fast,
                fast * CODE_BYTES as f64
            ),
            sha,
        )?;
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let ghz: f64 = std::env::var("ONEBIT_GHZ").ok().and_then(|s| s.parse().ok()).unwrap_or(4.4);
    let kernels = Kernel::available();
    let names: Vec<&str> = kernels.iter().map(|k| k.name()).collect();
    println!("arch {}; kernels {names:?}; cycles assume {ghz} GHz", std::env::consts::ARCH);
    if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        println!("note: an x86_64 binary on Apple silicon runs under Rosetta 2: these numbers are emulation, not AVX2 hardware");
    }

    let mut rng = SplitMix64::new(1);
    let q: Vec<f32> = {
        let v: Vec<f32> = (0..DIM).map(|_| rng.next_f32_signed()).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / norm).collect()
    };
    let lut = LutU8::new(&q);
    let sha = git_sha();
    let mut rows = Vec::new();

    // ---- Table build: once per query, so in ns rather than codes/s.
    let (build, build_fast, build_slow) = time(|| {
        for _ in 0..1000 {
            black_box(LutU8::new(black_box(&q)));
        }
    });
    // 1,000 builds per run: seconds per run × 1e6 = ns per build.
    println!(
        "table build (f32 tables + u8 quantisation, allocations included): median {:.0} ns per query, best {:.0}, worst {:.0}",
        build * 1e6,
        build_fast * 1e6,
        build_slow * 1e6
    );
    append_result(
        &format!(
            r#""case":"query","what":"table build","table_build_us_median":{:.3},"table_build_us_best":{:.3},"table_build_us_worst":{:.3}"#,
            build * 1e3,
            build_fast * 1e3,
            build_slow * 1e3
        ),
        &sha,
    )?;
    // The same build into tables that already exist (what `Scratch` does).
    let (mut f32_tables, mut u8_tables) = (LutF32::zeroed(DIM), LutU8::zeroed(DIM));
    let (build, build_fast, build_slow) = time(|| {
        for _ in 0..1000 {
            f32_tables.fill(black_box(&q));
            u8_tables.requantise(&f32_tables);
            black_box(&u8_tables);
        }
    });
    println!(
        "table build in place (no allocation):                              median {:.0} ns per query, best {:.0}, worst {:.0}",
        build * 1e6,
        build_fast * 1e6,
        build_slow * 1e6
    );
    append_result(
        &format!(
            r#""case":"query","what":"table build in place","table_build_us_median":{:.3},"table_build_us_best":{:.3},"table_build_us_worst":{:.3}"#,
            build * 1e3,
            build_fast * 1e3,
            build_slow * 1e3
        ),
        &sha,
    )?;

    // ---- L2 case.
    let small = Data::new(L2_LISTS, &mut rng);
    let passes = 50; // 1.6 M codes per timed run
    {
        // Rung 1 for scale: the f32 estimator on row-major codes.
        let mut row_major = vec![0u8; small.codes() * CODE_BYTES];
        let block_bytes = kernel::block_bytes(DIM);
        for (j, code) in row_major.chunks_exact_mut(CODE_BYTES).enumerate() {
            // Lists are whole blocks, so position j is slot j % 32 of block j / 32.
            let block = &small.blocks[(j / kernel::BLOCK) * block_bytes..][..block_bytes];
            kernel::read_code(block, j % kernel::BLOCK, code);
        }
        let few = 2;
        let secs = time(|| {
            for _ in 0..few {
                let mut top = closed_heap();
                for (j, code) in black_box(&row_major).chunks_exact(CODE_BYTES).enumerate() {
                    let score = quant::estimate(small.s_m[j / LIST], small.scales[j].to_f32(), quant::asym_score_scalar(&q, code));
                    if score >= top.threshold() {
                        top.push(score, small.ids[j]);
                    }
                }
                black_box(top);
            }
        });
        rows.push(Row { case: "L2", what: "f32 estimator, row-major (rung 1)".into(), codes: (few * small.codes()) as f64, secs });
    }
    for &k in &kernels {
        let secs = time(|| {
            let mut top = closed_heap();
            for _ in 0..passes {
                for l in 0..small.lists {
                    black_box(&small).scan_list(k, black_box(&lut), l, &mut top);
                }
            }
            black_box(top);
        });
        rows.push(Row { case: "L2", what: format!("{}: kernel", k.name()), codes: (passes * small.codes()) as f64, secs });

        let secs = time(|| {
            for _ in 0..passes {
                // One query: a fresh heap, 32 distinct lists.
                let mut top = TopK::new(KPRIME);
                for l in 0..small.lists {
                    black_box(&small).scan_list(k, black_box(&lut), l, &mut top);
                }
                black_box(top);
            }
        });
        rows.push(Row {
            case: "L2",
            what: format!("{}: scan, k'={KPRIME} per 32 lists, heap", k.name()),
            codes: (passes * small.codes()) as f64,
            secs,
        });

        let mut buffer = Collector::with_capacity(KPRIME);
        let secs = time(|| {
            for _ in 0..passes {
                // One query: the buffer reset, 32 distinct lists, and the
                // final selection down to k′.
                buffer.reset(KPRIME);
                for l in 0..small.lists {
                    black_box(&small).scan_list(k, black_box(&lut), l, &mut buffer);
                }
                black_box(buffer.finish(false));
            }
        });
        rows.push(Row {
            case: "L2",
            what: format!("{}: scan, k'={KPRIME} per 32 lists, buffer", k.name()),
            codes: (passes * small.codes()) as f64,
            secs,
        });

        let mut pairs = PairBuffer::with_capacity(KPRIME);
        let secs = time(|| {
            for _ in 0..passes {
                pairs.reset();
                for l in 0..small.lists {
                    black_box(&small).scan_list(k, black_box(&lut), l, &mut pairs);
                }
                black_box(pairs.finish());
            }
        });
        rows.push(Row {
            case: "L2",
            what: format!("{}: same, buffer of (f32, u32) pairs", k.name()),
            codes: (passes * small.codes()) as f64,
            secs,
        });
    }
    report(&rows, ghz, &sha)?;
    rows.clear();

    // ---- DRAM case.
    let big = Data::new(4000, &mut rng);
    let hot_mb = (big.blocks.len() + 2 * big.scales.len() + 4 * big.ids.len()) as f64 / 1e6;
    println!("\nDRAM case: {} codes, {:.0} MB of blocks, {hot_mb:.0} MB with scales and ids", big.codes(), big.blocks.len() as f64 / 1e6);

    // Roofline: read the blocks and do almost nothing with them.
    let (read, read_fast, read_slow) = time(|| {
        let mut sum = 0u64;
        for word in black_box(&big.blocks).chunks_exact(8) {
            sum = sum.wrapping_add(u64::from_le_bytes(word.try_into().expect("chunk of 8")));
        }
        black_box(sum);
    });
    let gbs = |secs: f64| big.blocks.len() as f64 / secs / 1e9;
    println!(
        "roofline (read-only pass over the blocks): median {:.1} GB/s, best {:.1}, worst {:.1}; best = {:.2} G codes/s if scoring were free",
        gbs(read),
        gbs(read_fast),
        gbs(read_slow),
        gbs(read_fast) / CODE_BYTES as f64
    );
    append_result(
        &format!(
            r#""case":"DRAM","what":"roofline: read-only pass over the blocks","bytes":{},"gb_per_s_median":{:.2},"gb_per_s_best":{:.2},"gb_per_s_worst":{:.2}"#,
            big.blocks.len(),
            gbs(read),
            gbs(read_fast),
            gbs(read_slow)
        ),
        &sha,
    )?;

    for &k in &kernels {
        let secs = time(|| {
            let mut top = closed_heap();
            for l in 0..big.lists {
                black_box(&big).scan_list(k, black_box(&lut), l, &mut top);
            }
            black_box(top);
        });
        rows.push(Row { case: "DRAM", what: format!("{}: kernel", k.name()), codes: big.codes() as f64, secs });

        let secs = time(|| {
            let mut top = TopK::new(KPRIME);
            for l in 0..big.lists {
                black_box(&big).scan_list(k, black_box(&lut), l, &mut top);
            }
            black_box(top);
        });
        rows.push(Row { case: "DRAM", what: format!("{}: scan, k'={KPRIME} per pass, heap", k.name()), codes: big.codes() as f64, secs });

        let mut buffer = Collector::with_capacity(KPRIME);
        let secs = time(|| {
            buffer.reset(KPRIME);
            for l in 0..big.lists {
                black_box(&big).scan_list(k, black_box(&lut), l, &mut buffer);
            }
            black_box(buffer.finish(false));
        });
        rows.push(Row { case: "DRAM", what: format!("{}: scan, k'={KPRIME} per pass, buffer", k.name()), codes: big.codes() as f64, secs });
    }
    report(&rows, ghz, &sha)?;
    drop(big);

    rerank_prefetch(&q, &mut rng, &sha)
}

/// Tier-2 bit width of the prefetch table (the width that passes B4's exit).
const RERANK_BITS: u8 = 6;
/// Simulated queries per timed run, each reranking `KPRIME` candidates.
const RERANK_QUERIES: usize = 200;

/// The rerank loop of `search.rs` on synthetic tier-2 records, with the
/// record `ahead` candidates further on prefetched (0 = no prefetch).
/// Returns the sum of the scores so the work cannot be optimised away.
fn rerank_pass(q: &[f32], q_sum: f32, records: &[u8], record_bytes: usize, ids: &[u32], ahead: usize) -> f32 {
    let record = |id: u32| &records[id as usize * record_bytes..(id as usize + 1) * record_bytes];
    let mut sum = 0f32;
    for candidates in ids.chunks_exact(KPRIME) {
        for (i, &id) in candidates.iter().enumerate() {
            if ahead > 0 {
                if let Some(&next) = candidates.get(i + ahead) {
                    prefetch_read(record(next));
                }
            }
            sum += quant::tier2_score(q, q_sum, RERANK_BITS, record(id));
        }
    }
    sum
}

fn rerank_prefetch(q: &[f32], rng: &mut SplitMix64, sha: &str) -> std::io::Result<()> {
    let record_bytes = quant::tier2_record_bytes(DIM, RERANK_BITS);
    let q_sum: f32 = q.iter().sum();
    // A real record header (lo, hi) so the scores are ordinary numbers; the
    // payload is random bits, which is what a 6-bit code of noise looks like.
    let mut header = vec![0u8; record_bytes];
    let v: Vec<f32> = (0..DIM).map(|_| 0.1 * rng.next_f32_signed()).collect();
    quant::tier2_encode(&v, RERANK_BITS, &mut header);

    println!(
        "\nrerank prefetch: {KPRIME} tier-2 records ({RERANK_BITS}-bit, {record_bytes} B) at random ids per query, {RERANK_QUERIES} queries per run"
    );
    println!("{:<28} {:>6} | {:>14} {:>14} | {:>12}", "tier 2", "ahead", "us per rerank", "(best)", "ns per record");
    for (label, n) in [("100k records (20 MB)", 100_000usize), ("2M records (392 MB)", 2_000_000)] {
        let mut records = vec![0u8; n * record_bytes];
        for word in records.chunks_exact_mut(8) {
            word.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        for rec in records.chunks_exact_mut(record_bytes) {
            rec[..4].copy_from_slice(&header[..4]);
        }
        let ids: Vec<u32> = (0..RERANK_QUERIES * KPRIME).map(|_| rng.below(n) as u32).collect();
        // The settings take turns, run by run, so that a clock step or a
        // noisy neighbour hits all of them alike (unlike `time`, which
        // finishes one row before starting the next).
        let settings = [0usize, 4, 8, 16];
        let mut secs = vec![Vec::with_capacity(RUNS); settings.len()];
        for run in 0..=RUNS {
            for (i, &ahead) in settings.iter().enumerate() {
                let t = Instant::now();
                black_box(rerank_pass(black_box(q), q_sum, black_box(&records), record_bytes, black_box(&ids), ahead));
                if run > 0 {
                    // Run 0 is the warm-up.
                    secs[i].push(t.elapsed().as_secs_f64());
                }
            }
        }
        for (i, &ahead) in settings.iter().enumerate() {
            secs[i].sort_by(f64::total_cmp);
            let (median, best) = (secs[i][RUNS / 2], secs[i][0]);
            let per_rerank = |secs: f64| secs / RERANK_QUERIES as f64 * 1e6;
            println!(
                "{label:<28} {ahead:>6} | {:>14.1} {:>14.1} | {:>12.1}",
                per_rerank(median),
                per_rerank(best),
                median / (RERANK_QUERIES * KPRIME) as f64 * 1e9
            );
            append_result(
                &format!(
                    r#""case":"rerank","what":"tier-2 rerank, prefetch ahead","records":{n},"record_bytes":{record_bytes},"tier2_bits":{RERANK_BITS},"kprime":{KPRIME},"prefetch_ahead":{ahead},"rerank_us_median":{:.2},"rerank_us_best":{:.2}"#,
                    per_rerank(median),
                    per_rerank(best)
                ),
                sha,
            )?;
        }
    }
    Ok(())
}
