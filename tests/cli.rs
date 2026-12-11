//! End-to-end test of the stage-5a command lines: `build-index` → `gt`
//! (f16 mode) → `bench index` → `load --index`, on a small synthetic
//! collection written in the on-disk formats of the real data (raw f16 rows
//! with a JSON sidecar, `tasks.jsonl` with `think_ms`).
//!
//! The library tests cover the logic; this covers what only the binaries
//! do: flag parsing, the three sidecar layouts, the files they write.
//! Every child runs with the scratch directory as its working directory, so
//! `results/` files land there and not in the repository.

use half::f16;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const DIM: usize = 64;
const N: usize = 3000;
const NQ: usize = 40;
const NLIST: usize = 16;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("onebit-cli-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `n` unit vectors around 10 centres, from a small xorshift generator.
fn clustered(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let unit = |v: &mut [f32]| {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
    };
    let mut centres: Vec<f32> = (0..10 * DIM).map(|_| next()).collect();
    centres.chunks_mut(DIM).for_each(unit);
    let mut data = Vec::with_capacity(n * DIM);
    for i in 0..n {
        let c = &centres[(i % 10) * DIM..(i % 10 + 1) * DIM];
        let mut row: Vec<f32> = c.iter().map(|&x| x + 0.15 * next()).collect();
        unit(&mut row);
        data.extend(row);
    }
    data
}

fn write_f16(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
    std::fs::write(path, bytes).unwrap();
}

/// Run a binary of this crate in `dir`; panic with its output if it fails.
fn run(dir: &Path, exe: &str, args: &[&str]) -> String {
    let out = Command::new(exe).args(args).current_dir(dir).output().expect("the binary starts");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{exe} {args:?} failed:\n{text}");
    text
}

/// Run a binary that is expected to refuse its arguments; return its output.
fn run_refused(dir: &Path, exe: &str, args: &[&str]) -> String {
    let out = Command::new(exe).args(args).current_dir(dir).output().expect("the binary starts");
    assert!(!out.status.success(), "{exe} {args:?} should have failed");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn build_then_bench_then_load_from_the_saved_index() {
    let tmp = TempDir::new("pipeline");
    let dir = tmp.0.as_path();
    let (build, gt, bench, load) = (
        env!("CARGO_BIN_EXE_build-index"),
        env!("CARGO_BIN_EXE_gt"),
        env!("CARGO_BIN_EXE_bench"),
        env!("CARGO_BIN_EXE_load"),
    );

    // ---- inputs, in the formats of the real data ------------------------------
    // Base: meta.json layout 1 (dims keyed by file name), kept in a
    // subdirectory so that --meta has to be honoured.
    write_f16(&tmp.path("base64.f16"), &clustered(N, 1));
    std::fs::create_dir_all(tmp.path("meta")).unwrap();
    std::fs::write(tmp.path("meta/base.json"), format!(r#"{{"n": {N}, "dims": {{"base64.f16": {DIM}}}}}"#)).unwrap();
    // Queries: layout 3 (workloads: top-level "files"), sidecar not named meta.json.
    write_f16(&tmp.path("queries.64.f16"), &clustered(NQ, 2));
    std::fs::write(
        tmp.path("queries.meta.json"),
        format!(r#"{{"n": {NQ}, "dims": {{"64": {DIM}}}, "files": {{"64": "queries.64.f16"}}}}"#),
    )
    .unwrap();
    let qids: String = (0..NQ).map(|i| format!("{}\n", 1000 + i)).collect();
    std::fs::write(tmp.path("queries.ids"), qids).unwrap();
    // Tasks: one with recorded think times, one without.
    std::fs::write(
        tmp.path("tasks.jsonl"),
        "{\"task_id\": \"rec\", \"source\": \"drg\", \"rounds\": [[0], [1, 2], [3]], \"think_ms\": [0, 2000, 500]}\n\
         {\"task_id\": \"plain\", \"source\": \"knn\", \"rounds\": [[4, 5], [6]]}\n",
    )
    .unwrap();

    // ---- build-index ----------------------------------------------------------
    let common = ["--rows", "base64.f16", "--meta", "meta/base.json", "--nlist", "16", "--tier2-bits", "6"];
    let estimate = run(dir, build, &[&common[..], &["--estimate"]].concat());
    assert!(estimate.contains("memory estimate") && !tmp.path("idx").exists(), "{estimate}");
    let full = ["--slack", "1.2", "--tier2-kind", "residual", "--encoder", "residual", "--seed", "0", "--out", "idx", "--dump-centroids", "centroids.fvecs"];
    let built = run(dir, build, &[&common[..], &full[..]].concat());
    assert!(built.contains("load (verify)") && built.contains("peak RSS"), "{built}");
    let manifest = json(&tmp.path("idx/manifest.json"));
    assert_eq!((manifest["n"].as_u64(), manifest["dim"].as_u64(), manifest["nlist"].as_u64()), (Some(3000), Some(64), Some(16)));
    assert_eq!(manifest["tier2"]["bits"], 6);
    assert_eq!(manifest["source"]["bytes"], (N * DIM * 2) as u64);
    assert!(manifest["build_env"]["peak_rss_bytes_after_build"].as_u64().unwrap() > 0);
    // The requested centroid dump is the one inside the index directory.
    let dumped = std::fs::read(tmp.path("centroids.fvecs")).unwrap();
    assert_eq!(dumped.len(), NLIST * (4 + 4 * DIM));
    assert_eq!(dumped, std::fs::read(tmp.path("idx/centroids.fvecs")).unwrap());
    // Without a shape (no sidecar next to the file, no --dim) it refuses.
    let err = run_refused(dir, build, &["--rows", "base64.f16", "--nlist", "16", "--out", "idx2"]);
    assert!(err.contains("cannot open"), "{err}");
    assert!(!tmp.path("idx2").exists());

    // ---- exact truth over the f16 file ----------------------------------------
    run(
        dir,
        gt,
        &["--rows", "base64.f16", "--dim", "64", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json", "--k", "100", "--out", "gt.ivecs"],
    );
    assert_eq!(std::fs::metadata(tmp.path("gt.ivecs")).unwrap().len(), (NQ * (4 + 4 * 100)) as u64);

    // ---- bench index: recall against that truth, result files -----------------
    let sweep = run(
        dir,
        bench,
        &[
            "index", "--index", "idx", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json",
            "--truth", "gt.ivecs", "--truth-alt", "gt.ivecs", "--nprobe", "4,16", "--kprime", "3000",
            "--out-ids", "hits/run.tsv", "--qids", "queries.ids", "--tag", "cli-test",
        ],
    );
    assert!(sweep.contains("checksums verified"), "{sweep}");
    let lines: Vec<Value> = std::fs::read_to_string(tmp.path("results/runs.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    let (partial, exhaustive) = (&lines[0], &lines[1]);
    assert_eq!((partial["index"].as_str(), partial["tag"].as_str()), (Some("saved"), Some("cli-test")));
    assert_eq!(partial["fingerprint"], manifest["fingerprint"]);
    assert_eq!((partial["lists_probed_mean"].as_f64(), exhaustive["lists_probed_mean"].as_f64()), (Some(4.0), Some(16.0)));
    assert_eq!(exhaustive["codes_scanned_mean"].as_f64(), Some(N as f64));
    // Every list probed, every vector reranked: what is left is the 6-bit
    // tier-2 error on the order of the top 50.
    let r50 = exhaustive["recall_at_50"].as_f64().unwrap();
    assert!(r50 > 0.9 && r50 >= partial["recall_at_50"].as_f64().unwrap(), "recall@50 = {r50}");
    assert_eq!(exhaustive["alt_recall_at_50"], exhaustive["recall_at_50"]);

    // TSV: qid, docid, rank, score; 50 lines per query, ranks 1..=50, scores falling.
    let tsv = std::fs::read_to_string(tmp.path("hits/run.p16.k3000.tsv")).unwrap();
    let rows: Vec<Vec<&str>> = tsv.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), NQ * 50);
    assert!(tmp.path("hits/run.p4.k3000.tsv").exists());
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 4);
        assert_eq!(row[0], (1000 + i / 50).to_string(), "qid comes from --qids");
        assert!(row[1].parse::<usize>().unwrap() < N);
        assert_eq!(row[2], (i % 50 + 1).to_string());
        if i % 50 > 0 {
            assert!(row[3].parse::<f32>().unwrap() <= rows[i - 1][3].parse::<f32>().unwrap());
        }
    }
    // ivecs: one row of 50 ids per query; the same ids as the TSV.
    run(
        dir,
        bench,
        &[
            "index", "--index", "idx", "--queries", "queries.64.f16", "--qdim", "64", "--truth", "gt.ivecs",
            "--nprobe", "16", "--kprime", "3000", "--no-verify", "--out-ids", "hits/one.ivecs",
        ],
    );
    let ivecs = std::fs::read(tmp.path("hits/one.ivecs")).unwrap();
    assert_eq!(ivecs.len(), NQ * (4 + 4 * 50));
    for (i, row) in rows.iter().enumerate() {
        let at = (i / 50) * 204 + 4 + (i % 50) * 4;
        let id = u32::from_le_bytes(ivecs[at..at + 4].try_into().unwrap());
        assert_eq!(id.to_string(), row[1], "hit {i}");
    }
    // A truth file for another collection is refused, not scored.
    let ids: Vec<u8> = (0..NQ).flat_map(|_| std::iter::once(50u32).chain(5000..5050).flat_map(u32::to_le_bytes)).collect();
    std::fs::write(tmp.path("other.ivecs"), ids).unwrap();
    let err = run_refused(dir, bench, &["index", "--index", "idx", "--queries", "queries.64.f16", "--qdim", "64", "--truth", "other.ivecs"]);
    assert!(err.contains("another collection"), "{err}");

    // ---- load: the saved index, f16 queries, think_ms from the tasks file ------
    let ran = run(
        dir,
        load,
        &[
            "--engine", "coded", "--index", "idx", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json",
            "--tasks-file", "tasks.jsonl", "--think-scale", "0.001", "--think-ms", "0.25", "--nprobe", "4",
            "--kprime", "200", "--workers", "2", "--rate", "2000", "--tasks", "40", "--warmup-secs", "0",
            "--out", "out/run", "--csv", "out/run.csv",
        ],
    );
    assert!(ran.contains("think_ms from the file for 1 of 2 tasks"), "{ran}");
    let summary = json(&tmp.path("out/run.json"));
    let config = &summary["config"];
    assert_eq!(config["index"]["fingerprint"], manifest["fingerprint"]);
    assert_eq!(config["queries"]["rows"], NQ as u64);
    assert_eq!(config["workload"]["think"], serde_json::json!({"source": "file", "tasks_with_think_ms": 1, "scale": 0.001}));
    assert!(config["engine"].as_str().unwrap().contains("rerank=6bit-residual"));
    let csv = std::fs::read_to_string(tmp.path("out/run.csv")).unwrap();
    let mut lines = csv.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |name: &str| header.iter().position(|c| *c == name).unwrap();
    let (task_id, round, think, results, codes) =
        (col("task_id"), col("round_idx"), col("think_before_ns"), col("n_results"), col("codes_scanned"));
    let mut seen = 0;
    for line in lines {
        let f: Vec<&str> = line.split(',').collect();
        // Recorded gaps (2000 ms, 500 ms) times 0.001; the other task uses --think-ms.
        let want = match (f[task_id], f[round]) {
            (_, "0") => 0,
            ("rec", "1") => 2_000_000,
            ("rec", "2") => 500_000,
            ("plain", "1") => 250_000,
            other => panic!("unexpected row {other:?}"),
        };
        assert_eq!(f[think].parse::<u64>().unwrap(), want, "{line}");
        assert_eq!(f[results], "50");
        assert!(f[codes].parse::<u64>().unwrap() > 0);
        seen += 1;
    }
    // 20 instances of each task: 4 + 3 sub-queries.
    assert_eq!(seen, 20 * 4 + 20 * 3);

    // --ignore-think-ms falls back to --think-ms for every task.
    run(
        dir,
        load,
        &[
            "--engine", "null", "--null-us", "20", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json",
            "--tasks-file", "tasks.jsonl", "--ignore-think-ms", "--think-ms", "0.25", "--workers", "2",
            "--rate", "2000", "--tasks", "10", "--warmup-secs", "0", "--out", "out/null", "--csv", "out/null.csv",
        ],
    );
    let csv = std::fs::read_to_string(tmp.path("out/null.csv")).unwrap();
    assert!(csv.lines().skip(1).all(|l| {
        let f: Vec<&str> = l.split(',').collect();
        f[think] == if f[round] == "0" { "0" } else { "250000" }
    }));
    assert_eq!(json(&tmp.path("out/null.json"))["config"]["workload"]["think"]["source"], "flag");

    // Refusals: a query index beyond the f16 file, queries of another
    // dimension, and build flags next to --index.
    std::fs::write(tmp.path("bad.jsonl"), "{\"task_id\": 1, \"rounds\": [[40]]}\n").unwrap();
    let null = ["--engine", "null", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json", "--rate", "100"];
    let err = run_refused(dir, load, &[&null[..], &["--tasks-file", "bad.jsonl"]].concat());
    assert!(err.contains("out of range (query set has 40)"), "{err}");
    let coded = ["--engine", "coded", "--index", "idx", "--rate", "100", "--tasks", "5"];
    let err = run_refused(dir, load, &[&coded[..], &["--queries", "queries.64.f16", "--qdim", "32"]].concat());
    assert!(err.contains("dim 32") && err.contains("dim 64"), "{err}");
    let err = run_refused(dir, load, &[&coded[..], &["--queries", "queries.64.f16", "--qdim", "64", "--nlist", "8"]].concat());
    assert!(err.contains("cannot be combined with --index"), "{err}");
    let err = run_refused(dir, load, &coded);
    assert!(err.contains("--index needs --queries"), "{err}");

    // A damaged index is refused by every consumer.
    let tier2 = tmp.path("idx/tier2.u8");
    let mut bytes = std::fs::read(&tier2).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&tier2, &bytes).unwrap();
    let err = run_refused(dir, load, &[&coded[..], &["--queries", "queries.64.f16", "--qdim", "64"]].concat());
    assert!(err.contains("checksum"), "{err}");
    let err = run_refused(dir, bench, &["index", "--index", "idx", "--queries", "queries.64.f16", "--qdim", "64", "--truth", "gt.ivecs"]);
    assert!(err.contains("checksum"), "{err}");
}
