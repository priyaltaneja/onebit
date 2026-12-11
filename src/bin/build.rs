//! `build-index`: build an index from a memory-mapped f16 file and save it to
//! a directory (docs/engine/index_format.md). (The binary cannot be called
//! `build`: Cargo reserves that name. See `[[bin]]` in Cargo.toml.) The index is built with
//! `store_rows = false`: the N × D f32 matrix never exists, rows are decoded
//! one at a time from the mapping.
//!
//! ```text
//! # what will it cost? (prints the memory estimate and exits; reads nothing)
//! cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
//!     --meta data/msmarco/emb/meta.json --nlist 2200 --tier2-bits 6 --estimate
//!
//! # build and save
//! cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
//!     --meta data/msmarco/emb/meta.json --nlist 2200 --slack 1.2 \
//!     --tier2-bits 6 --tier2-kind residual --encoder residual --seed 0 \
//!     --out data/index/msmarco_n2200_s1.2_b6
//! ```
//!
//! Options (defaults in brackets):
//!
//! ```text
//! input   --rows FILE.f16            the vectors, raw little-endian f16, row-major
//!         --meta META.json           shape sidecar [meta.json next to FILE]; or --dim D (no sidecar)
//!         --limit N                  build on the first N rows only
//! index   --nlist N                  number of lists (required)
//!         --slack S [1.2]            capacity slack; `inf` = unconstrained
//!         --seed N [0]   --iters N [10]   --train-per-list N [64]   --max-train N [1000000]
//! codes   --encoder NAME [residual]  a preset of quant::Encoder::PRESETS
//!         --tier2-bits 4|5|6|8 [4]   --tier2-kind residual|direct|none [residual]
//! output  --out DIR                  index directory (created; an index already there is replaced)
//!         --dump-centroids F.fvecs   also write the unit centroids as fvecs (DIR/centroids.fvecs
//!                                    is always written)
//!         --no-verify                skip the reload-and-compare check after saving
//! other   --estimate                 print the memory estimate and exit
//! ```
//!
//! Threads: rayon uses every core; set `RAYON_NUM_THREADS` to use fewer.
//!
//! The report at the end gives the time of each phase, the peak RSS
//! (`getrusage`, which counts resident pages of the mapped source file) and,
//! on macOS, the peak physical footprint (which does not); see `onebit::mem`.

use onebit::index::{self, LoadOptions, Provenance, Source, Verify};
use onebit::io::{self, F16Matrix, Rows};
use onebit::ivf::{self, Ivf, IvfParams};
use onebit::mem::{self, gib};
use onebit::quant::Encoder;
use onebit::search::{CodeParams, Tier2Kind};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

/// Flags that take no value.
const SWITCHES: &[&str] = &["estimate", "no-verify", "help"];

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
    eprintln!("build-index: {msg}\n(see the header of src/bin/build.rs for usage)");
    std::process::exit(2);
}

fn main() {
    let args = Args::parse();
    if args.has("help") {
        println!("see the header of src/bin/build.rs (or docs/engine/index_format.md) for usage");
        return;
    }

    // ---- parameters ---------------------------------------------------------
    let rows_path = PathBuf::from(args.str("rows").unwrap_or_else(|| die("--rows FILE.f16 is required")));
    let nlist: usize = args.get("nlist").unwrap_or_else(|| die("--nlist N is required"));
    // Parsed straight to f64 (never through f32); Rust accepts "inf".
    let slack: f64 = args.or("slack", 1.2);
    let encoder_name = args.str("encoder").unwrap_or("residual");
    let encoder = Encoder::from_name(encoder_name).unwrap_or_else(|| {
        let known: Vec<&str> = Encoder::PRESETS.iter().map(|p| p.0).collect();
        die(&format!("unknown encoder '{encoder_name}' (known: {})", known.join(", ")))
    });
    let tier2 = match args.str("tier2-kind").unwrap_or("residual") {
        "residual" => Some(Tier2Kind::Residual),
        "direct" => Some(Tier2Kind::Direct),
        "none" => None,
        other => die(&format!("--tier2-kind must be residual, direct or none, got '{other}'")),
    };
    let tier2_bits: u8 = args.or("tier2-bits", CodeParams::default().tier2_bits);
    if !onebit::quant::TIER2_BITS.contains(&tier2_bits) {
        die(&format!("--tier2-bits must be one of {:?}", onebit::quant::TIER2_BITS));
    }
    let code_params = CodeParams { encoder, tier2, tier2_bits, rotation_seed: 0 };
    let params = IvfParams {
        seed: args.or("seed", 0),
        iters: args.or("iters", 10),
        train_sample_per_list: args.or("train-per-list", 64),
        max_train: args.or("max-train", 1_000_000),
        // The coded path never reads f32 rows; at 8.8M x 256 they are 9 GB.
        store_rows: false,
        codes: Some(code_params),
        ..IvfParams::new(nlist, slack)
    };

    // ---- input ----------------------------------------------------------------
    let t_open = Instant::now();
    let opened = match (args.str("meta"), args.get::<usize>("dim")) {
        (Some(_), Some(_)) => die("give --meta or --dim, not both"),
        (Some(meta), None) => F16Matrix::open_with_meta_file(&rows_path, meta),
        (None, Some(dim)) => F16Matrix::open(&rows_path, dim),
        (None, None) => F16Matrix::open_with_meta(&rows_path),
    };
    let mut rows = opened.unwrap_or_else(|e| die(&format!("cannot open {}: {e}", rows_path.display())));
    if let Some(limit) = args.get::<usize>("limit") {
        if limit == 0 {
            die("--limit must be at least 1");
        }
        rows = rows.head(limit);
    }
    let open_time = t_open.elapsed();
    let (n, dim) = (rows.len(), rows.dim());
    if let Err(why) = encoder.validate(dim) {
        die(&format!("encoder '{encoder_name}' cannot be used at dim {dim}: {why}"));
    }
    println!(
        "rows: {} ({n} x {dim} f16, {})   nlist={nlist} slack={slack} seed={} encoder={encoder_name} tier2={}",
        rows_path.display(),
        gib((n * dim * 2) as u64),
        params.seed,
        match tier2 {
            Some(Tier2Kind::Residual) => format!("{tier2_bits}-bit residual"),
            Some(Tier2Kind::Direct) => format!("{tier2_bits}-bit direct"),
            None => "none".to_string(),
        }
    );

    // ---- memory estimate, before anything large is touched ----------------------
    let est = ivf::estimate_build_memory(n, dim, &params);
    println!("memory estimate (anonymous memory alive per phase):");
    println!("  train {}   assign {}   encode tier 1 {}   finished index {}", gib(est.train), gib(est.assign), gib(est.encode_tier1), gib(est.finished));
    println!(
        "  peak anonymous {}   + up to {} of the source file resident (page cache, reclaimable)",
        gib(est.peak_anonymous()),
        gib(est.source_mapped)
    );
    if args.has("estimate") {
        return;
    }
    let out = PathBuf::from(args.str("out").unwrap_or_else(|| die("--out DIR is required")));

    // ---- build ------------------------------------------------------------------
    let t_build = Instant::now();
    let built = Ivf::build(&rows, &params).unwrap_or_else(|e| die(&format!("build failed: {e}")));
    let build_time = t_build.elapsed();
    println!("{}", built.stats);
    let stats = built.stats.clone();
    let s = &stats;
    let phases = s.train_time + s.score_time + s.assign_time + s.pack_time + s.encode_time;
    let check_time = build_time.saturating_sub(phases);
    let rss_built = mem::peak_rss_bytes();
    let footprint_built = mem::footprint();

    // ---- save ---------------------------------------------------------------------
    let source = Source::of(&rows_path).ok();
    let extra = json!({
        "command": std::env::args().collect::<Vec<_>>().join(" "),
        "threads": rayon::current_num_threads(),
        "rows_used": n,
        "open_secs": open_time.as_secs_f64(),
        "finite_check_secs": check_time.as_secs_f64(),
        "build_secs": build_time.as_secs_f64(),
        "peak_rss_bytes_after_build": rss_built,
        "peak_footprint_bytes_after_build": footprint_built.map(|f| f.1),
        "estimated_peak_anonymous_bytes": est.peak_anonymous(),
    });
    let provenance = Provenance { params: &params, source, git: index::git_sha(), extra };
    let saved = index::save(&built, &out, &provenance).unwrap_or_else(|e| die(&format!("save failed: {e}")));
    if let Some(path) = args.str("dump-centroids") {
        io::write_fvecs(path, &built.centroids).unwrap_or_else(|e| die(&format!("cannot write {path}: {e}")));
        println!("wrote centroids ({nlist} x {dim} f32) to {path}");
    }

    // ---- verify: load what was written and compare --------------------------------
    let fingerprint = built.fingerprint;
    let mut load_times = None;
    if !args.has("no-verify") {
        // Free the built index first: the check is of the files alone.
        drop(built);
        let full = index::load(&out, &LoadOptions { verify: Verify::Full }).unwrap_or_else(|e| die(&format!("the saved index does not load: {e}")));
        if full.ivf.fingerprint != fingerprint {
            die("the saved index has another fingerprint than the one that was built");
        }
        let full_time = full.elapsed;
        drop(full);
        let shape = index::load(&out, &LoadOptions { verify: Verify::Shape }).unwrap_or_else(|e| die(&format!("the saved index does not load: {e}")));
        load_times = Some((full_time, shape.elapsed, shape.mapped_bytes, shape.copied_bytes));
    }

    // ---- report ---------------------------------------------------------------------
    println!("\nphases:");
    println!("  open            {:>9.2?}", open_time);
    println!("  finite check    {:>9.2?}   (one pass over every row; includes first page-in of the source)", check_time);
    println!("  train           {:>9.2?}", s.train_time);
    println!("  score (top-8)   {:>9.2?}", s.score_time);
    println!("  assign          {:>9.2?}   (of which fallback beyond top-8: {:.2?}, {:.2}% of vectors)", s.assign_time, s.fallback_time, s.pct_beyond_top_m);
    println!("  pack            {:>9.2?}", s.pack_time);
    println!("  encode          {:>9.2?}", s.encode_time);
    println!("  build total     {:>9.2?}", build_time);
    println!("  save            {:>9.2?}   ({} in {} files, fsync'd)", saved.elapsed, gib(saved.bytes), saved.files.len());
    if let Some((full, shape, mapped, copied)) = load_times {
        println!("  load (verify)   {:>9.2?}   (checksums + partition check; warm page cache)", full);
        println!("  load (shape)    {:>9.2?}   ({} mapped, {:.1} MB decoded)", shape, gib(mapped), copied as f64 / 1e6);
    }
    println!("memory:");
    println!("  peak RSS after build     {}   (includes resident pages of the mapped source)", gib(rss_built));
    if let Some((_, peak)) = footprint_built {
        println!("  peak footprint at build  {}   (anonymous memory; estimate was {})", gib(peak), gib(est.peak_anonymous()));
    }
    println!("  peak RSS at exit         {}", gib(mem::peak_rss_bytes()));
    println!("index: {}   fingerprint {fingerprint:016x}", out.display());
    for (file, bytes) in &saved.files {
        println!("  {file:<18} {bytes:>14} B");
    }
}
