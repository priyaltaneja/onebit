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
//! - *scan*: the real thing, into a bounded heap of k′ = 500, with a fresh
//!   heap for every pass over the data. In the L2 case a pass is 32 distinct
//!   lists, 32,768 codes: the shape of an `nprobe = 32` query (no code is
//!   seen twice by the same heap). In the DRAM case a pass is all 4.1 M
//!   codes, so almost nothing is pushed after the start.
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
use onebit::kernel::{self, Kernel, LutU8};
use onebit::quant;
use onebit::topk::TopK;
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
    fn scan_list(&self, kernel: Kernel, lut: &LutU8, l: usize, top: &mut TopK) {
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
        "\n{:<5} {:<38} {:>9} {:>9} {:>9} | {:>11} {:>10}   (cycles and GB/s from the best run)",
        "case", "what", "median", "best", "worst", "cycles/code", "GB/s codes"
    );
    println!("{:<5} {:<38} {:>29} |", "", "", "G codes/s");
    for r in rows {
        let rate = |secs: f64| r.codes / secs / 1e9;
        let (median, slow, fast) = (rate(r.secs.0), rate(r.secs.2), rate(r.secs.1));
        println!(
            "{:<5} {:<38} {:>9.3} {:>9.3} {:>9.3} | {:>11.2} {:>10.1}",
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
            what: format!("{}: scan, k'={KPRIME} per 32 lists", k.name()),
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
        rows.push(Row { case: "DRAM", what: format!("{}: scan, k'={KPRIME} per pass", k.name()), codes: big.codes() as f64, secs });
    }
    report(&rows, ghz, &sha)
}
