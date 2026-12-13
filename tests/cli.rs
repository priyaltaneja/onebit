//! End-to-end test of the command lines: `build-index` → `gt`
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

    // TSV: qid, rank, pid, score (eval_run.py's format); 50 lines per query, ranks 1..=50, scores falling.
    let tsv = std::fs::read_to_string(tmp.path("hits/run.p16.k3000.tsv")).unwrap();
    let rows: Vec<Vec<&str>> = tsv.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), NQ * 50);
    assert!(tmp.path("hits/run.p4.k3000.tsv").exists());
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 4);
        assert_eq!(row[0], (1000 + i / 50).to_string(), "qid comes from --qids");
        assert_eq!(row[1], (i % 50 + 1).to_string());
        assert!(row[2].parse::<usize>().unwrap() < N);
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
        assert_eq!(id.to_string(), row[2], "hit {i}");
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

    // ---- load --engine batched --group: the same answers, served in groups ---
    let grouped = |out: &str, extra: &[&str]| {
        let mut argv = vec![
            "--index", "idx", "--queries", "queries.64.f16", "--queries-meta", "queries.meta.json",
            "--tasks-file", "tasks.jsonl", "--ignore-think-ms", "--nprobe", "4", "--kprime", "200", "--workers", "2",
            "--rate", "2000", "--tasks", "40", "--warmup-secs", "0",
        ];
        argv.extend_from_slice(extra);
        let (prefix, csv) = (format!("out/{out}"), format!("out/{out}.csv"));
        argv.extend_from_slice(&["--out", &prefix, "--csv", &csv]);
        run(dir, load, &argv);
        (json(&tmp.path(&format!("out/{out}.json"))), std::fs::read_to_string(tmp.path(&csv)).unwrap())
    };
    let (plain, plain_csv) = grouped("g1", &["--engine", "coded"]);
    let (batched, batched_csv) = grouped("g3", &["--engine", "batched", "--group", "3", "--max-union-lists", "12"]);
    // The baseline's config has no `group` key (its hash is unchanged);
    // the grouped run names its group size and its engine.
    assert!(plain["config"].get("group").is_none() && plain["run"]["group"] == 1);
    assert_eq!(batched["config"]["group"], 3);
    let engine = batched["config"]["engine"].as_str().unwrap();
    assert!(engine.starts_with("batched-coded(") && engine.ends_with("[max_w=3,max_union_lists=12]"), "{engine}");
    assert_eq!(plain["run"]["mean_group_size"].as_f64(), Some(1.0));
    assert_eq!(plain["run"]["shared_scan_fraction"].as_f64(), Some(0.0));
    // Rounds of 2, 1, 1 and of 2, 1 sub-queries: 7 sub-queries in 5 groups.
    assert_eq!(batched["run"]["groups"].as_u64(), Some(20 * 5));
    assert!((batched["run"]["mean_group_size"].as_f64().unwrap() - 1.4).abs() < 1e-9);
    assert!(batched["run"]["shared_scan_fraction"].as_f64().unwrap() >= 0.0);
    assert_eq!(batched["run"]["group_buffers_grew"], false);
    // Row for row: the same sub-query, the same number of results and the
    // same work; members of a group share worker, dequeue and completion.
    let rows = |csv: &str| csv.lines().skip(1).map(|l| l.split(',').map(str::to_string).collect::<Vec<_>>()).collect::<Vec<_>>();
    let (a, b) = (rows(&plain_csv), rows(&batched_csv));
    let (qidx, tdeq, tdone, worker, pos, lists, group, loads) = (
        col("query_idx"), col("t_dequeue_ns"), col("t_done_ns"), col("worker"), col("pos"), col("lists_probed"), col("group"), col("group_list_loads"),
    );
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        for c in [task_id, round, pos, qidx, results, codes, lists] {
            assert_eq!(x[c], y[c], "row {i}, column {c}");
        }
        assert_eq!((x[group].as_str(), x[loads].as_str()), ("1", "4"));
        let size: usize = y[group].parse().unwrap();
        assert!(size == 1 || size == 2, "row {i}: group of {size}");
        if size == 2 && y[pos] == "0" {
            let mate = &b[i + 1];
            assert_eq!((&y[tdeq], &y[tdone], &y[worker], &y[group], &y[loads]), (&mate[tdeq], &mate[tdone], &mate[worker], &mate[group], &mate[loads]));
            assert_eq!((&y[task_id], &y[round]), (&mate[task_id], &mate[round]));
            assert!(y[loads].parse::<u32>().unwrap() <= 8);
        }
    }
    // ---- --group-scope queue: groups across rounds, the same answers --------
    // The default scope leaves the config (and so the hash) as it was.
    assert!(batched["config"].get("group_scope").is_none());
    assert_eq!((&batched["run"]["group_scope"], &batched["run"]["cross_round_groups"]), (&serde_json::json!("round"), &serde_json::json!(0)));
    // Overloaded on purpose (one worker, a rate far above its capacity), so
    // that sub-queries of several rounds are queued at every dequeue.
    let (queue, queue_csv) = grouped("g3q", &["--engine", "batched", "--group", "3", "--group-scope", "queue", "--workers", "1", "--rate", "200000"]);
    assert_eq!((&queue["config"]["group"], &queue["config"]["group_scope"]), (&serde_json::json!(3), &serde_json::json!("queue")));
    assert_ne!(queue["config_hash"], batched["config_hash"]);
    assert_eq!(queue["run"]["group_buffers_grew"], false);
    assert!(queue["run"]["cross_round_groups"].as_u64().unwrap() > 0, "no group spanned two rounds: {}", queue["run"]);
    assert!(queue["run"]["mean_group_size"].as_f64().unwrap() > 1.4, "queue scope should fill groups beyond a round's remainder");
    let c = rows(&queue_csv);
    assert_eq!(a.len(), c.len());
    let mut members: std::collections::HashMap<(&str, &str), Vec<usize>> = std::collections::HashMap::new();
    for (i, (x, y)) in a.iter().zip(&c).enumerate() {
        for col in [task_id, round, pos, qidx, results, codes, lists] {
            assert_eq!(x[col], y[col], "queue scope, row {i}, column {col}");
        }
        members.entry((&y[worker], &y[tdeq])).or_default().push(i);
    }
    for rows_of in members.values() {
        let first = &c[rows_of[0]];
        assert!(rows_of.len() <= 3 && first[group] == rows_of.len().to_string(), "a group of {} recorded as {}", rows_of.len(), first[group]);
        assert!(rows_of.iter().all(|&i| c[i][tdone] == first[tdone] && c[i][loads] == first[loads]));
    }
    let err = run_refused(dir, load, &["--engine", "null", "--group-scope", "queue", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--group-scope queue is for --group"), "{err}");
    let err = run_refused(dir, load, &["--engine", "null", "--group", "2", "--group-scope", "window", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--group-scope must be round or queue"), "{err}");

    // ---- --group balanced: the group is sized from the round, the same answers
    // Two workers: a round of 2 is cut 1 + 1, so every group is one sub-query
    // (7 per pair of tasks). One worker: the whole round, as `--group 4`.
    let (bal, bal_csv) = grouped("bal", &["--engine", "batched", "--group", "balanced"]);
    assert_eq!((&bal["config"]["group"], &bal["config"]["group_split"]), (&serde_json::json!(4), &serde_json::json!("balanced")));
    assert!(batched["config"].get("group_split").is_none() && batched["run"]["group_split"] == "fixed");
    assert_eq!((bal["run"]["groups"].as_u64(), bal["run"]["mean_group_size"].as_f64()), (Some(20 * 7), Some(1.0)));
    let (bal1, bal1_csv) = grouped("bal1", &["--engine", "batched", "--group", "balanced", "--group-cap", "3", "--workers", "1"]);
    assert_eq!((&bal1["config"]["group"], bal1["run"]["groups"].as_u64()), (&serde_json::json!(3), Some(20 * 5)));
    assert_eq!((bal1["run"]["group_buffers_grew"].as_bool(), bal["run"]["group_buffers_grew"].as_bool()), (Some(false), Some(false)));
    let (fixed4, _) = grouped("g4", &["--engine", "batched", "--group", "4"]);
    assert_ne!(fixed4["config_hash"], bal["config_hash"], "the split must be part of the config hash");
    for (name, csv) in [("two workers", &bal_csv), ("one worker", &bal1_csv)] {
        let d = rows(csv);
        assert_eq!(a.len(), d.len());
        for (i, (x, y)) in a.iter().zip(&d).enumerate() {
            for col in [task_id, round, pos, qidx, results, codes, lists] {
                assert_eq!(x[col], y[col], "balanced, {name}, row {i}, column {col}");
            }
        }
    }
    let err = run_refused(dir, load, &["--engine", "null", "--group", "balanced", "--group-scope", "queue", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--group balanced cuts one round"), "{err}");
    let err = run_refused(dir, load, &["--engine", "null", "--group", "2", "--group-cap", "4", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--group-cap is for --group balanced"), "{err}");

    let err = run_refused(dir, load, &["--engine", "null", "--group", "2", "--mode", "dispersed", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--group") && err.contains("burst"), "{err}");
    let err = run_refused(dir, load, &["--engine", "null", "--max-union-lists", "9", "--rate", "100", "--tasks", "5"]);
    assert!(err.contains("--max-union-lists is for --engine batched"), "{err}");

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

/// `build-index --reuse-partition`, `bench index
/// --truth-scores` (tie-tolerant recall), `bench ceiling` and `bench budget`.
#[test]
fn reuse_a_partition_then_ceiling_tolerant_recall_and_budgets() {
    let tmp = TempDir::new("b5");
    let dir = tmp.0.as_path();
    let (build, gt, bench) = (env!("CARGO_BIN_EXE_build-index"), env!("CARGO_BIN_EXE_gt"), env!("CARGO_BIN_EXE_bench"));
    const DEPTH: usize = 500;

    let (base, queries) = (clustered(N, 1), clustered(NQ, 2));
    write_f16(&tmp.path("base64.f16"), &base);
    std::fs::write(tmp.path("meta.json"), format!(r#"{{"n": {N}, "dims": {{"base64.f16": {DIM}}}}}"#)).unwrap();
    write_f16(&tmp.path("queries.64.f16"), &queries);

    // ---- one partition, two tier-2 widths --------------------------------------
    run(dir, build, &["--rows", "base64.f16", "--nlist", "16", "--tier2-bits", "6", "--out", "idx6"]);
    let reused = run(dir, build, &["--rows", "base64.f16", "--reuse-partition", "idx6", "--tier2-bits", "8", "--out", "idx8"]);
    assert!(reused.contains("partition reused from idx6"), "{reused}");
    let (m6, m8) = (json(&tmp.path("idx6/manifest.json")), json(&tmp.path("idx8/manifest.json")));
    assert_eq!(m6["fingerprint"], m8["fingerprint"]);
    assert_eq!((m6["tier2"]["bits"].as_u64(), m8["tier2"]["bits"].as_u64()), (Some(6), Some(8)));
    assert_eq!((&m8["nlist"], &m8["slack"], &m8["seed"], &m8["train"]), (&m6["nlist"], &m6["slack"], &m6["seed"], &m6["train"]));
    assert_eq!(m8["build_env"]["reused_partition"]["fingerprint"], m6["fingerprint"]);
    assert_eq!(m8["build"]["train_secs"], m6["build"]["train_secs"], "the partition's statistics are carried over");
    // Everything but tier 2 is the same bytes.
    for file in ["offsets.u64", "ids.u32", "tier1.u8", "alpha.f16", "centroids.f32", "anchors.f32", "list_of.u32"] {
        assert_eq!(std::fs::read(tmp.path(&format!("idx6/{file}"))).unwrap(), std::fs::read(tmp.path(&format!("idx8/{file}"))).unwrap(), "{file}");
    }
    let record = |bits: usize| (64 + N * ((DIM * bits).div_ceil(8) + 4)) as u64;
    assert_eq!(std::fs::metadata(tmp.path("idx6/tier2.u8")).unwrap().len(), record(6));
    assert_eq!(std::fs::metadata(tmp.path("idx8/tier2.u8")).unwrap().len(), record(8));
    // A new partition and a reused one cannot both be asked for.
    let err = run_refused(dir, build, &["--rows", "base64.f16", "--reuse-partition", "idx6", "--nlist", "8", "--out", "idx9"]);
    assert!(err.contains("--nlist describes a new partition"), "{err}");
    assert!(!tmp.path("idx9").exists());

    // ---- exact top-500 and its scores (on the f16-rounded values, as stored) ---
    run(dir, gt, &["--rows", "base64.f16", "--dim", "64", "--queries", "queries.64.f16", "--qdim", "64", "--k", "500", "--out", "top500.ivecs"]);
    let rounded = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| f16::from_f32(x).to_f32()).collect() };
    let (base, queries) = (rounded(&base), rounded(&queries));
    let ivecs = std::fs::read(tmp.path("top500.ivecs")).unwrap();
    let mut fvecs = Vec::new();
    for (qi, row) in ivecs.chunks_exact(4 + 4 * DEPTH).enumerate() {
        fvecs.extend((DEPTH as u32).to_le_bytes());
        let q = &queries[qi * DIM..(qi + 1) * DIM];
        for id in row[4..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) {
            let dot: f32 = q.iter().zip(&base[id * DIM..(id + 1) * DIM]).map(|(a, b)| a * b).sum();
            fvecs.extend(dot.to_le_bytes());
        }
    }
    std::fs::write(tmp.path("top500.fvecs"), fvecs).unwrap();
    let lines = |tmp: &TempDir| -> Vec<Value> {
        std::fs::read_to_string(tmp.path("results/runs.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    };

    // ---- bench ceiling: 2 variants x 4 widths, wider is never worse -------------
    let q = ["--queries", "queries.64.f16", "--qdim", "64"];
    let out = run(dir, bench, &[&["ceiling", "--index", "idx6", "--rows", "base64.f16", "--cands", "top500.ivecs", "--cand-scores", "top500.fvecs"][..], &q[..]].concat());
    assert!(out.contains("tier-2 ceiling test"), "{out}");
    let rows = lines(&tmp);
    assert_eq!(rows.len(), 8);
    for variant in rows.chunks(4) {
        let recall: Vec<f64> = variant.iter().map(|r| r["recall_at_50_top500"].as_f64().unwrap()).collect();
        let rmse: Vec<f64> = variant.iter().map(|r| r["score_rmse"].as_f64().unwrap()).collect();
        assert!(recall.windows(2).all(|w| w[0] <= w[1] + 0.02) && recall[3] > 0.9, "{recall:?}");
        assert!(rmse.windows(2).all(|w| w[0] > w[1]), "{rmse:?}");
        for r in variant {
            assert_eq!(r["index"], "tier2_ceiling_saved");
            assert!(r["tolerant_recall_at_50_top500"].as_f64() >= r["recall_at_50_top500"].as_f64());
        }
    }

    // ---- bench index with scores: tolerant recall is never below strict ---------
    let truth = ["--truth", "top500.ivecs", "--truth-scores", "top500.fvecs"];
    run(dir, bench, &[&["index", "--index", "idx8", "--nprobe", "4,16", "--kprime", "3000"][..], &q[..], &truth[..]].concat());
    let rows = lines(&tmp);
    assert_eq!(rows.len(), 10);
    for r in &rows[8..] {
        let t = &r["tolerant"];
        assert!(t["recall_at_50"].as_f64() >= r["recall_at_50"].as_f64() && t["recall_at_10"].as_f64() >= r["recall_at_10"].as_f64());
        assert_eq!(t["ambiguous_queries"], 0);
        assert_eq!(r["tier2"]["bits"], 8);
    }
    // Scores of another shape than the truth are refused.
    let err = run_refused(dir, bench, &[&["index", "--index", "idx8", "--truth", "top500.ivecs", "--truth-scores", "top500.ivecs"][..], &q[..]].concat());
    assert!(err.contains("--truth-scores"), "{err}");

    // ---- bench budget: per nprobe a fixed row and two eps rows ------------------
    let out = run(dir, bench, &[&["budget", "--index", "idx6", "--fit-queries", "queries.64.f16", "--nprobe", "2,4", "--kprime", "300"][..], &q[..], &truth[..]].concat());
    assert!(out.contains("eps capped [1,4]") && out.contains("eps free [1,16]"), "{out}");
    let rows = lines(&tmp);
    assert_eq!(rows.len(), 16);
    for group in rows[10..].chunks(3) {
        assert_eq!((group[0]["budget"].as_str(), group[1]["budget"].as_str()), (Some("fixed"), Some("epsilon")));
        let fixed = group[0]["codes_scanned_mean"].as_f64().unwrap();
        for r in group {
            assert_eq!(r["sweep"], "budget");
            // Fitted and evaluated on the same queries here: at least the fixed budget's work.
            assert!(r["codes_scanned_mean"].as_f64().unwrap() >= fixed, "{r}");
        }
    }
}

/// `build-index --replicate` (from scratch and on a reused home
/// partition), format version 2, and `bench index` on a replicated index
/// (routing recall, duplicate counts, `--widen`, exact results at full probe).
#[test]
fn replicate_from_scratch_and_on_a_reused_partition_then_bench() {
    let tmp = TempDir::new("t2");
    let dir = tmp.0.as_path();
    let (build, gt, bench) = (env!("CARGO_BIN_EXE_build-index"), env!("CARGO_BIN_EXE_gt"), env!("CARGO_BIN_EXE_bench"));
    write_f16(&tmp.path("base64.f16"), &clustered(N, 1));
    std::fs::write(tmp.path("meta.json"), format!(r#"{{"n": {N}, "dims": {{"base64.f16": {DIM}}}}}"#)).unwrap();
    write_f16(&tmp.path("queries.64.f16"), &clustered(NQ, 2));
    let same = |a: &str, b: &str, file: &str| std::fs::read(tmp.path(&format!("{a}/{file}"))).unwrap() == std::fs::read(tmp.path(&format!("{b}/{file}"))).unwrap();
    let common = ["--rows", "base64.f16", "--tier2-bits", "6"];

    // ---- the estimate counts the copies; bad flags are refused -----------------
    let plain = run(dir, build, &[&common[..], &["--nlist", "16", "--estimate"]].concat());
    let with = run(dir, build, &[&common[..], &["--nlist", "16", "--replicate", "0.5", "--estimate"]].concat());
    assert!(with.contains("replication=beta 0.5 (closest)") && plain.contains("replication=none"), "{with}");
    for bad in [&["--replicate", "1.5"][..], &["--replicate", "0.1", "--second-list", "nearest"], &["--second-list", "soar"]] {
        run_refused(dir, build, &[&common[..], &["--nlist", "16", "--out", "bad"], bad].concat());
        assert!(!tmp.path("bad").exists());
    }

    // ---- from scratch, and added to the unreplicated index: the same index -----
    run(dir, build, &[&common[..], &["--nlist", "16", "--out", "plain"]].concat());
    let scratch = run(dir, build, &[&common[..], &["--nlist", "16", "--replicate", "0.1", "--second-list", "soar", "--out", "soar"]].concat());
    assert!(scratch.contains("replication: 300 copies (10.00% of n), 3300 codes stored"), "{scratch}");
    let added = run(dir, build, &[&common[..], &["--reuse-partition", "plain", "--replicate", "0.1", "--second-list", "soar", "--out", "soar2"]].concat());
    assert!(added.contains("home partition reused from plain") && added.contains("copies recomputed"), "{added}");
    let (mp, ms, ms2) = (json(&tmp.path("plain/manifest.json")), json(&tmp.path("soar/manifest.json")), json(&tmp.path("soar2/manifest.json")));
    assert_eq!((mp["version"].as_u64(), ms["version"].as_u64()), (Some(2), Some(2)));
    assert!(mp["replication"].is_null());
    assert_eq!((ms["n"].as_u64(), ms["total_codes"].as_u64()), (Some(N as u64), Some(N as u64 + 300)));
    let r = &ms["replication"];
    assert_eq!((r["copies"].as_u64(), r["budget"].as_u64(), r["beta"].as_f64(), r["second_list"].as_str(), r["soar_lambda"].as_f64()), (Some(300), Some(300), Some(0.1), Some("soar"), Some(1.0)));
    assert!(r["tau"].as_f64().is_some() && r["capacity"].as_u64() > r["home_capacity"].as_u64());
    assert_eq!(ms["fingerprint"], ms2["fingerprint"]);
    assert_ne!(ms["fingerprint"], mp["fingerprint"]);
    for file in ["offsets.u64", "ids.u32", "tier1.u8", "alpha.f16", "centroids.f32", "anchors.f32", "list_of.u32", "tier2.u8"] {
        assert!(same("soar", "soar2", file), "{file}: build --replicate and --reuse-partition --replicate differ");
    }
    // The replicated index is the plain one plus codes: routing, home lists
    // and all of tier 2 are the same bytes.
    for file in ["centroids.f32", "anchors.f32", "list_of.u32", "tier2.u8"] {
        assert!(same("plain", "soar", file), "{file} changed with replication");
    }
    assert!(!same("plain", "soar", "ids.u32"));

    // ---- reuse without --replicate keeps the copies; --replicate 0 removes them -
    run(dir, build, &["--rows", "base64.f16", "--reuse-partition", "soar", "--tier2-bits", "8", "--out", "soar8"]);
    let m8 = json(&tmp.path("soar8/manifest.json"));
    assert_eq!((&m8["fingerprint"], &m8["replication"]["copies"], m8["tier2"]["bits"].as_u64()), (&ms["fingerprint"], &r["copies"], Some(8)));
    assert!(same("soar", "soar8", "ids.u32") && same("soar", "soar8", "tier1.u8"));
    run(dir, build, &[&common[..], &["--reuse-partition", "soar", "--replicate", "0", "--out", "stripped"]].concat());
    assert_eq!(json(&tmp.path("stripped/manifest.json"))["fingerprint"], mp["fingerprint"]);
    for file in ["ids.u32", "tier1.u8", "alpha.f16", "offsets.u64"] {
        assert!(same("plain", "stripped", file), "{file}");
    }
    // Switching the rule on a replicated index starts from its home partition.
    run(dir, build, &[&common[..], &["--reuse-partition", "soar", "--replicate", "0.1", "--second-list", "closest", "--out", "closest"]].concat());
    let mc = json(&tmp.path("closest/manifest.json"));
    assert_eq!((mc["replication"]["second_list"].as_str(), mc["replication"]["copies"].as_u64()), (Some("closest"), Some(300)));
    assert!(mc["replication"]["soar_lambda"].is_null());

    // ---- bench index on the replicated index ------------------------------------
    run(dir, gt, &["--rows", "base64.f16", "--dim", "64", "--queries", "queries.64.f16", "--qdim", "64", "--k", "100", "--out", "gt.ivecs"]);
    let q = ["--queries", "queries.64.f16", "--qdim", "64", "--truth", "gt.ivecs"];
    let lines = |tmp: &TempDir| -> Vec<Value> {
        std::fs::read_to_string(tmp.path("results/runs.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    };
    let out = run(dir, bench, &[&["index", "--index", "soar", "--nprobe", "2,16", "--kprime", "200,4000", "--out-ids", "soar.ivecs"][..], &q[..]].concat());
    assert!(out.contains("boundary replication: 300 copies") && out.contains("route") && out.contains("dup"), "{out}");
    run(dir, bench, &[&["index", "--index", "plain", "--nprobe", "2,16", "--kprime", "200,4000"][..], &q[..]].concat());
    run(dir, bench, &[&["index", "--index", "soar", "--nprobe", "2", "--kprime", "200", "--widen", "2"][..], &q[..]].concat());
    let rows = lines(&tmp);
    assert_eq!(rows.len(), 9);
    let (soar, plain, wide) = (&rows[..4], &rows[4..8], &rows[8]);
    for (s, p) in soar.iter().zip(plain) {
        assert_eq!((&s["p_min"], &s["kprime"]), (&p["p_min"], &p["kprime"]));
        assert_eq!((s["copies"].as_u64(), p["copies"].as_u64()), (Some(300), Some(0)));
        assert_eq!(s["replication"]["second_list"], "soar");
        assert!(p["replication"].is_null());
        // Same probes, more vectors behind them: routing recall can only rise,
        // and the scan is longer by at most the copies.
        let (rs, rp) = (s["routing_recall_at_50"].as_f64().unwrap(), p["routing_recall_at_50"].as_f64().unwrap());
        assert!(rs >= rp && rs <= 1.0, "{rs} < {rp}");
        let (cs, cp) = (s["codes_scanned_mean"].as_f64().unwrap(), p["codes_scanned_mean"].as_f64().unwrap());
        assert!(cs >= cp && cs <= cp + 300.0);
        assert_eq!(p["duplicate_candidates_mean"].as_f64(), Some(0.0));
        assert!((s["widen"].as_f64().unwrap() - 1.1).abs() < 1e-6 && p["widen"].as_f64() == Some(1.0));
        // Recall cannot exceed its routing ceiling.
        assert!(s["recall_at_50"].as_f64().unwrap() <= rs + 1e-9 && p["recall_at_50"].as_f64().unwrap() <= rp + 1e-9);
    }
    // Everything probed, everything kept: every copy is a duplicate, all N
    // vectors are reranked, routing recall is 1.
    let full = &soar[3];
    assert_eq!((full["p_min"].as_u64(), full["kprime"].as_u64()), (Some(16), Some(4000)));
    assert_eq!((full["duplicate_candidates_mean"].as_f64(), full["candidates_mean"].as_f64(), full["routing_recall_at_50"].as_f64()), (Some(300.0), Some(N as f64), Some(1.0)));
    assert_eq!(full["codes_scanned_mean"].as_f64(), Some(N as f64 + 300.0));
    assert!(soar[0]["routing_recall_at_50"].as_f64().unwrap() < 1.0);
    // --widen 2: exactly k' distinct candidates for every query.
    assert_eq!((wide["widen"].as_f64(), wide["candidates_min"].as_u64(), wide["short_of_kprime"].as_f64()), (Some(2.0), Some(200), Some(0.0)));
    // The result files hold distinct ids per query.
    let ids = std::fs::read(tmp.path("soar.p2.k200.ivecs")).unwrap();
    for row in ids.chunks_exact(4 + 4 * 50) {
        let mut row: Vec<i32> = row[4..].chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).filter(|&id| id >= 0).collect();
        let n = row.len();
        row.sort_unstable();
        row.dedup();
        assert_eq!(row.len(), n, "an id twice in a result row");
    }
}

/// `fanout` (P3) on a small saved index: one closed-loop run and one with
/// questions in flight write their summaries and one CSV row per question;
/// a bad CPU list is refused. (The merge itself is tested in `onebit::fanout`.)
#[test]
fn fanout_on_a_saved_index() {
    let tmp = TempDir::new("fanout");
    let dir = tmp.0.as_path();
    let (build, fanout) = (env!("CARGO_BIN_EXE_build-index"), env!("CARGO_BIN_EXE_fanout"));
    write_f16(&tmp.path("base.f16"), &clustered(N, 1));
    write_f16(&tmp.path("queries.f16"), &clustered(NQ, 2));
    run(
        dir,
        build,
        &["--rows", "base.f16", "--dim", "64", "--nlist", "16", "--tier2-bits", "6", "--tier2-kind", "residual", "--out", "idx"],
    );
    let common = ["--index", "idx", "--queries", "queries.f16", "--qdim", "64", "--nprobe", "4", "--kprime", "200", "--k", "10"];
    for (shards, threads, concurrency) in [("1", "1", "1"), ("7", "3", "2")] {
        let out = format!("fo_{shards}_{concurrency}.json");
        let text = run(
            dir,
            fanout,
            &[
                &common[..],
                &["--shards", shards, "--threads", threads, "--concurrency", concurrency, "--questions", "12", "--warmup", "2"],
                &["--out", &out, "--csv", "fo.csv"],
            ]
            .concat(),
        );
        assert!(text.contains("questions/s"), "{text}");
        let s = json(&tmp.path(&out));
        assert_eq!(s["kind"], "fanout");
        assert_eq!(s["config"]["shards"].as_u64(), Some(shards.parse().unwrap()));
        assert_eq!(s["run"]["measured_questions"].as_u64(), Some(12));
        assert!(s["run"]["questions_per_sec"].as_f64().unwrap() > 0.0);
        let lat = &s["ms"]["question_latency"];
        assert!(lat["p50"].as_f64().unwrap() <= lat["p99_9"].as_f64().unwrap());
        assert!(lat["p99_9"].as_f64().unwrap() <= lat["max"].as_f64().unwrap());
        let csv = std::fs::read_to_string(tmp.path("fo.csv")).unwrap();
        assert_eq!(csv.lines().count(), 1 + 14);
        assert!(csv.lines().skip(1).all(|l| l.ends_with(",10")), "every question has k = 10 merged hits");
    }
    let err = run_refused(dir, fanout, &[&common[..], &["--pin-cpus", "5-3"]].concat());
    assert!(err.contains("--pin-cpus"), "{err}");
}
