# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""B5 summaries from results/runs.jsonl ("tag":"b5"), the index manifests and
the build logs. Writes small JSON files under results/b5/ and prints the
README tables as Markdown.

  uv run scripts/b5_report.py [--tag b5]

Raw material (not committed): results/raw/b5/build_<index>.log,
results/raw/b5/sweep_<index>.log, results/raw/b5/runs/*.ivecs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "b5"
RAW = ROOT / "results" / "raw" / "b5"
IDX = ROOT / "data" / "index"
N = 8_841_823
TARGET = 0.95


def name_of(index_dir: str) -> str:
    return Path(index_dir).name


def builds() -> list[dict]:
    rows = []
    for d in sorted(IDX.glob("msmarco_*")):
        mf = d / "manifest.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        b, env = m["build"], m["build_env"]
        log = RAW / f"build_{d.name}.log"
        text = log.read_text() if log.exists() else ""
        grab = lambda pat: (lambda x: float(x.group(1)) if x else None)(re.search(pat, text))  # noqa: E731
        size = sum(f.stat().st_size for f in d.iterdir())
        reused = env.get("reused_partition")
        rows.append({
            "index": d.name, "nlist": m["nlist"], "slack": m["slack"], "tier2_bits": m["tier2"]["bits"],
            "fingerprint": m["fingerprint"], "git": m["git"], "reused_partition_from": reused and reused["from"],
            "capacity": b["capacity"], "min_list": b["min_list"], "median_list": b["median_list"], "max_list": b["max_list"],
            "max_over_mean": b["max_over_mean"], "pct_not_top1": b["pct_not_top1"], "pct_beyond_top8": b["pct_beyond_top_m"],
            "final_objective": b["final_objective"],
            "secs": {"finite_check": env["finite_check_secs"], "train": b["train_secs"], "score": b["score_secs"],
                     "assign": b["assign_secs"], "fallback": b["fallback_secs"], "pack": b["pack_secs"], "encode": b["encode_secs"],
                     "build_total": env["build_secs"], "save": grab(r"save\s+([\d.]+)s"), "wall_with_io_and_verify": grab(r"([\d.]+) real")},
            "loadavg_at_start": grab(r"load averages: ([\d.]+)"),
            "peak_rss_gib": (grab(r"(\d+)\s+maximum resident set size") or 0) / 2**30,
            "peak_footprint_gib": (grab(r"(\d+)\s+peak memory footprint") or 0) / 2**30,
            "estimated_peak_anonymous_gib": env["estimated_peak_anonymous_bytes"] / 2**30,
            "disk_bytes": size, "bytes_per_vector": size / m["n"],
        })
    return rows


def sweep(tag: str) -> list[dict]:
    """Last record per (index, budget, nprobe/eps, k') with this tag."""
    last: dict[tuple, dict] = {}
    for line in open(ROOT / "results" / "runs.jsonl"):
        if f'"tag":"{tag}"' not in line or '"index":"saved"' not in line or '"sweep":"budget"' in line:
            continue
        r = json.loads(line)
        if "dev.256" not in r["queries_file"] or r["queries"] != 6980:
            continue
        last[(name_of(r["index_dir"]), r["budget"], r["p_cap"], r["eps"], r["kprime"])] = r
    rows = []
    for (name, budget, p, eps, kp), r in last.items():
        t, ta = r["tolerant"], r["tolerant_alt"]
        rows.append({
            "index": name, "nlist": r["nlist"], "slack": r["slack"], "tier2_bits": r["tier2"]["bits"], "nprobe": p, "kprime": kp,
            "r10": r["recall_at_10"], "r50": r["recall_at_50"], "rob": r["robustness_0.9_at_50"], "worst1": r["worst_1pct_recall_at_50"],
            "t10": t["recall_at_10"], "t50": t["recall_at_50"], "trob": t["robustness_0.9_at_50"], "tworst1": t["worst_1pct_recall_at_50"],
            "r50_768": r["alt_recall_at_50"], "t50_768": ta["recall_at_50"], "trob_768": ta["robustness_0.9_at_50"],
            "codes_mean": r["codes_scanned_mean"], "codes_p50": r["codes_scanned_p50"], "codes_p99": r["codes_scanned_p99"],
            "pct_corpus": 100 * r["codes_scanned_mean"] / N,
            "qps": r["qps_per_core"], "p50_ms": r["p50_ms"], "p99_ms": r["p99_ms"],
            "centroid_us": r["centroid_us_mean"], "lut_us": r["lut_us_mean"], "scan_us": r["scan_us_mean"], "rerank_us": r["rerank_us_mean"],
            "hits_file": r["hits_file"], "git": r["git"],
        })
    rows.sort(key=lambda r: (r["index"], r["nprobe"], r["kprime"]))
    return rows


def cheapest(rows: list[dict]) -> list[dict]:
    """Per index: the passing configuration with the least work (codes
    scanned, then tier-2 reads), under the tolerant and the strict score."""
    out = []
    for name in sorted({r["index"] for r in rows}):
        mine = [r for r in rows if r["index"] == name]
        entry = {"index": name}
        for key in ("t50", "r50"):
            ok = sorted((r for r in mine if r[key] >= TARGET), key=lambda r: (r["codes_mean"], r["kprime"]))
            entry["tolerant" if key == "t50" else "strict"] = ok[0] if ok else None
        best = max(mine, key=lambda r: r["t50"])
        entry["best_in_grid"] = best
        out.append(entry)
    return out


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b5")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    b = builds()
    (OUT / "builds.json").write_text(json.dumps(b, indent=1) + "\n")
    print("### builds\n")
    print("| index | nlist | slack | tier 2 | L_max | median / max list | max ÷ mean | not in top-1 | beyond top-8 | train | score | assign | pack | encode | build | wall incl. save + verify | peak footprint | peak RSS | on disk | load avg |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in b:
        s = r["secs"]
        slack = "∞" if r["slack"] is None else r["slack"]
        if r["reused_partition_from"]:
            print(f"| {r['index']} | {r['nlist']:,} | {slack} | {r['tier2_bits']}-bit | (reused partition) | | | | | – | – | – | – | {s['encode']:.0f} s | {s['build_total']:.0f} s | {s['wall_with_io_and_verify']:.0f} s | {r['peak_footprint_gib']:.2f} GiB | {r['peak_rss_gib']:.2f} GiB | {r['disk_bytes'] / 2**30:.2f} GiB ({r['bytes_per_vector']:.0f} B/vec) | {r['loadavg_at_start']} |")
            continue
        print(f"| {r['index']} | {r['nlist']:,} | {slack} | {r['tier2_bits']}-bit | {r['capacity']:,} | {r['median_list']:,} / {r['max_list']:,} | {r['max_over_mean']:.2f} | {r['pct_not_top1']:.2f}% | {r['pct_beyond_top8']:.2f}% | "
              f"{s['train']:.0f} s | {s['score']:.0f} s | {s['assign']:.1f} s | {s['pack']:.0f} s | {s['encode']:.0f} s | {s['build_total']:.0f} s | {s['wall_with_io_and_verify']:.0f} s | "
              f"{r['peak_footprint_gib']:.2f} GiB | {r['peak_rss_gib']:.2f} GiB | {r['disk_bytes'] / 2**30:.2f} GiB ({r['bytes_per_vector']:.0f} B/vec) | {r['loadavg_at_start']} |")

    rows = sweep(a.tag)
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=0) + "\n")
    for name in sorted({r["index"] for r in rows}):
        print(f"\n### sweep {name}\n")
        print("| nprobe | k′ | codes (mean / p99) | % corpus | r@10 | r@50 | tol r@10 | tol r@50 | rob-0.9 | worst 1% | r@50 vs 768-d (tol) | QPS | p50 ms | p99 ms | cent / lut / scan / rerank µs |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in (r for r in rows if r["index"] == name):
            print(f"| {r['nprobe']} | {r['kprime']} | {fmt_int(r['codes_mean'])} / {fmt_int(r['codes_p99'])} | {r['pct_corpus']:.2f} | {r['r10']:.4f} | {r['r50']:.4f} | {r['t10']:.4f} | {r['t50']:.4f} | {r['trob']:.3f} | {r['tworst1']:.3f} | "
                  f"{r['r50_768']:.4f} ({r['t50_768']:.4f}) | {r['qps']:.0f} | {r['p50_ms']:.3f} | {r['p99_ms']:.3f} | {r['centroid_us']:.0f} / {r['lut_us']:.0f} / {r['scan_us']:.0f} / {r['rerank_us']:.0f} |")

    c = cheapest(rows)
    (OUT / "cheapest.json").write_text(json.dumps(c, indent=1) + "\n")
    print(f"\n### cheapest configuration with recall@50 >= {TARGET} vs 256-d truth\n")
    print("| index | score | nprobe | k′ | codes | % corpus | r@50 strict | r@50 tol | rob-0.9 | worst 1% | tol r@50 vs 768-d | QPS | p50 | p99 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for e in c:
        for kind in ("tolerant", "strict"):
            r = e[kind]
            if r is None:
                g = e["best_in_grid"]
                print(f"| {e['index']} | {kind} | none in the grid (best: nprobe {g['nprobe']}, k′ {g['kprime']}: {g['r50']:.4f} / {g['t50']:.4f}) | | | | | | | | | | | |")
                continue
            print(f"| {e['index']} | {kind} | {r['nprobe']} | {r['kprime']} | {fmt_int(r['codes_mean'])} | {r['pct_corpus']:.2f} | {r['r50']:.4f} | {r['t50']:.4f} | {r['trob']:.3f} | {r['tworst1']:.3f} | {r['t50_768']:.4f} | {r['qps']:.0f} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} |")


if __name__ == "__main__":
    main()
