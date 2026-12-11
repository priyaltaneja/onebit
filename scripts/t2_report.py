# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""T2 summaries from results/runs.jsonl ("tag":"t2"), the index manifests and
the build logs. Writes results/t2/{builds,sweep,equal_recall,cheapest}.json
and prints the README tables as Markdown.

  uv run scripts/t2_report.py [--tag t2] [--kprime 2000]

The comparison that matters is at **equal recall**: for every replicated
configuration, how many codes the unreplicated index (the B5 default, same
centroids, same home lists, same tier 2) has to scan to reach the same strict
recall@50. That baseline curve is known at the swept nprobe values only, so it
is interpolated: recall is taken as linear in log(codes) between neighbouring
grid points (it is close to that on this grid). "saved" is then
1 - codes(replicated) / codes(baseline at equal recall); negative = costs more.

Raw material (not committed): results/raw/t2/build_<index>.log,
results/raw/t2/sweep_<index>.log, results/raw/t2/runs/*.ivecs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "t2"
RAW = ROOT / "results" / "raw" / "t2"
IDX = ROOT / "data" / "index"
BASE = "msmarco_n2200_s1.2_b6"
N = 8_841_823
TARGET = 0.95


def label(name: str) -> str:
    m = re.fullmatch(rf"{BASE}_r([\d.]+)_(\w+)", name)
    return "none (B5)" if name == BASE else f"β {float(m.group(1)):g}, {m.group(2)}"


def builds() -> list[dict]:
    rows = []
    for d in [IDX / BASE, *sorted(IDX.glob(f"{BASE}_r*"))]:
        mf = d / "manifest.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        rep, env, arrays = m.get("replication"), m["build_env"], m["arrays"]
        log = RAW / f"build_{d.name}.log"
        text = log.read_text() if log.exists() else ""
        grab = lambda pat: (lambda x: float(x.group(1)) if x else None)(re.search(pat, text))  # noqa: E731
        hot = arrays["tier1"]["bytes"] + arrays["ids"]["bytes"] + arrays["alpha"]["bytes"]
        row = {
            "index": d.name, "label": label(d.name), "fingerprint": m["fingerprint"], "version": m["version"],
            "n": m["n"], "total_codes": m["total_codes"], "capacity": m["build"]["capacity"],
            "median_list": m["build"]["median_list"], "max_list": m["build"]["max_list"],
            "hot_bytes": hot, "hot_bytes_per_vector": hot / m["n"],
            "warm_bytes": arrays["tier2"]["bytes"] + arrays["list_of"]["bytes"],
            "disk_bytes": sum(f.stat().st_size for f in d.iterdir()),
            "replication": rep,
            "secs": {"encode": m["build"]["encode_secs"], "build_total": env["build_secs"],
                     "wall_with_io_and_verify": grab(r"([\d.]+) real")},
            "peak_footprint_gib": (grab(r"(\d+)\s+peak memory footprint") or 0) / 2**30,
            "estimated_peak_anonymous_gib": env["estimated_peak_anonymous_bytes"] / 2**30,
        }
        rows.append(row)
    return rows


def sweep(tag: str) -> dict[str, dict[tuple[int, int], dict]]:
    """index -> (nprobe, k') -> the last result line with this tag."""
    out: dict[str, dict[tuple[int, int], dict]] = {}
    for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines():
        if f'"tag":"{tag}"' not in line:
            continue
        r = json.loads(line)
        if r.get("budget") != "fixed":
            continue
        out.setdefault(Path(r["index_dir"]).name, {})[(r["p_min"], r["kprime"])] = r
    return out


def baseline_codes_at(curve: list[tuple[float, float]], recall: float) -> float | None:
    """Codes the baseline needs for `recall`: linear in log(codes) between
    grid points. None outside the swept range."""
    for (c0, r0), (c1, r1) in zip(curve, curve[1:]):
        if r0 <= recall <= r1:
            if r1 == r0:
                return c0
            return math.exp(math.log(c0) + (recall - r0) / (r1 - r0) * (math.log(c1) - math.log(c0)))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t2")
    ap.add_argument("--kprime", type=int, default=2000)
    ap.add_argument("--cols", type=lambda v: [int(x) for x in v.split(",")], default=[32, 64, 96, 128, 160, 192, 224, 256],
                    help="nprobe values shown in the wide tables")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    b = builds()
    (OUT / "builds.json").write_text(json.dumps(b, indent=1) + "\n")
    print("#### Builds\n")
    print("| replication | copies (% of N) | τ realised | copies not in the closest second list | skipped (lists full) | mean \\|cos(r, r′)\\| | L_max | median / max list | hot B/vector | on disk | wall (score + select + encode + save + verify) | peak footprint (estimate) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in b:
        rep = r["replication"]
        wall = r["secs"]["wall_with_io_and_verify"]
        if rep:
            print(f"| {r['label']} | {rep['copies']:,} ({100 * rep['copies'] / r['n']:.2f}) | {rep['tau']:+.5f} | {rep['not_closest']:,} ({100 * rep['not_closest'] / rep['copies']:.0f}%) "
                  f"| {rep['skipped_full']:,} | {rep['mean_abs_cos']:.3f} | {rep['capacity']:,} | {r['median_list']:,} / {r['max_list']:,} | {r['hot_bytes_per_vector']:.1f} "
                  f"| {r['disk_bytes'] / 2**30:.2f} GiB | {wall:.0f} s | {r['peak_footprint_gib']:.2f} GiB ({r['estimated_peak_anonymous_gib']:.2f}) |")
        else:
            print(f"| {r['label']} | 0 | | | | | {r['capacity']:,} | {r['median_list']:,} / {r['max_list']:,} | {r['hot_bytes_per_vector']:.1f} | {r['disk_bytes'] / 2**30:.2f} GiB | (B5: 270 s from scratch) | |")

    s = sweep(a.tag)
    if BASE not in s:
        raise SystemExit(f"no '{a.tag}' lines for the baseline {BASE} in results/runs.jsonl")
    names = [BASE, *sorted(n for n in s if n != BASE)]
    slim = {n: [{"nprobe": p, "kprime": k, "routing": r["routing_recall_at_50"], "recall_at_50": r["recall_at_50"],
                 "recall_at_10": r["recall_at_10"],
                 "tolerant_recall_at_50": r["tolerant"]["recall_at_50"], "robustness_0.9": r["tolerant"]["robustness_0.9_at_50"],
                 "worst_1pct": r["tolerant"]["worst_1pct_recall_at_50"], "vs_768_tolerant": (r.get("tolerant_alt") or {}).get("recall_at_50"),
                 "codes_mean": r["codes_scanned_mean"], "codes_p99": r["codes_scanned_p99"],
                 "duplicates_mean": r["duplicate_candidates_mean"], "candidates_mean": r["candidates_mean"],
                 "candidates_min": r["candidates_min"], "short_of_kprime": r["short_of_kprime"], "widen": r["widen"]}
                for (p, k), r in sorted(s[n].items())] for n in names}
    (OUT / "sweep.json").write_text(json.dumps(slim, indent=1) + "\n")

    kp = a.kprime
    # The wide tables show the main grid; the finer steps near the 0.95 line
    # (176..220) are used by the interpolation and the "cheapest" table.
    probes = [p for p in sorted({p for (p, k) in s[BASE] if k == kp}) if p in a.cols]
    for what, key, fmt in [("Routing recall (share of the true 256-d top-50 stored in a probed list)", lambda r: r["routing_recall_at_50"], "{:.4f}"),
                           (f"recall@50 vs 256-d, strict (k′ = {kp})", lambda r: r["recall_at_50"], "{:.4f}"),
                           ("Codes scanned, mean", lambda r: r["codes_scanned_mean"], "{:,.0f}")]:
        print(f"\n#### {what}\n")
        print("| replication | " + " | ".join(f"nprobe {p}" for p in probes) + " |")
        print("|---|" + "---:|" * len(probes))
        for n in names:
            cells = [fmt.format(key(s[n][(p, kp)])) if (p, kp) in s[n] else "" for p in probes]
            print(f"| {label(n)} | " + " | ".join(cells) + " |")

    # ---- equal recall ---------------------------------------------------------
    eq = []
    for metric, key in [("recall_at_50", lambda r: r["recall_at_50"]), ("routing", lambda r: r["routing_recall_at_50"])]:
        curve = sorted((r["codes_scanned_mean"], key(r)) for (p, k), r in s[BASE].items() if k == kp)
        for n in names[1:]:
            for (p, k), r in sorted(s[n].items()):
                if k != kp:
                    continue
                need = baseline_codes_at(curve, key(r))
                eq.append({"index": n, "label": label(n), "metric": metric, "kprime": kp, "nprobe": p, "value": key(r),
                           "codes": r["codes_scanned_mean"], "baseline_codes_at_equal_value": need,
                           "baseline_nprobe_at_equal_value": need and need / (curve[0][0] / min(pp for (pp, kk) in s[BASE] if kk == kp)),
                           "codes_saved": need and 1 - r["codes_scanned_mean"] / need})
    (OUT / "equal_recall.json").write_text(json.dumps(eq, indent=1) + "\n")
    for metric, title in [("recall_at_50", f"Codes saved at equal recall@50 (strict, k′ = {kp})"), ("routing", "Codes saved at equal routing recall")]:
        print(f"\n#### {title}: 1 − codes(replicated) / codes(baseline at the same value); negative = replication scans more\n")
        print("| replication | " + " | ".join(f"nprobe {p}" for p in probes) + " |")
        print("|---|" + "---:|" * len(probes))
        for n in names[1:]:
            row = {e["nprobe"]: e for e in eq if e["index"] == n and e["metric"] == metric}
            cells = []
            for p in probes:
                e = row.get(p)
                cells.append("" if e is None else "beyond grid" if e["codes_saved"] is None else f"{100 * e['codes_saved']:+.1f}% (= baseline nprobe {e['baseline_nprobe_at_equal_value']:.0f})")
            print(f"| {label(n)} | " + " | ".join(cells) + " |")

    # ---- per-index detail at k' ---------------------------------------------
    print(f"\n#### Detail (k′ = {kp}; Robustness and worst 1% are tolerant)\n")
    print("| replication | nprobe | codes scanned, mean (% of corpus) | codes p99 | routing | recall@10 | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | vs 768-d | duplicates / query (% of k′) | queries short of k′ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        for p in probes:
            r = s[n].get((p, kp))
            if r is None:
                continue
            t = r["tolerant"]
            alt = (r.get("tolerant_alt") or {}).get("recall_at_50")
            print(f"| {label(n)} | {p} | {r['codes_scanned_mean']:,.0f} ({100 * r['codes_scanned_mean'] / N:.2f}) | {r['codes_scanned_p99']:,} | {r['routing_recall_at_50']:.4f} "
                  f"| {t['recall_at_10']:.4f} | {r['recall_at_50']:.4f} / {t['recall_at_50']:.4f} | {t['robustness_0.9_at_50']:.3f} | {t['worst_1pct_recall_at_50']:.3f} "
                  f"| {'' if alt is None else f'{alt:.4f}'} | {r['duplicate_candidates_mean']:.1f} ({100 * r['duplicate_candidates_mean'] / kp:.1f}) | {100 * r['short_of_kprime']:.2f}% |")

    # ---- cheapest configuration reaching the target ---------------------------
    cheapest = []
    print(f"\n#### Cheapest configuration reaching recall@50 ≥ {TARGET} (strict, vs 256-d): least codes, then least k′\n")
    print("| replication | nprobe | k′ | codes scanned (% of corpus) | vs baseline | routing | recall@50 strict / tolerant | Robustness-0.9 | worst 1% | hot B/vector |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    hot = {r["index"]: r["hot_bytes_per_vector"] for r in b}
    base_best = None
    for n in names:
        ok = sorted(((r["codes_scanned_mean"], k, p) for (p, k), r in s[n].items() if r["recall_at_50"] >= TARGET))
        if not ok:
            print(f"| {label(n)} | not reached on this grid | | | | | | | | {hot.get(n, 0):.1f} |")
            continue
        codes, k, p = ok[0]
        r = s[n][(p, k)]
        base_best = base_best or codes
        t = r["tolerant"]
        cheapest.append({"index": n, "label": label(n), "nprobe": p, "kprime": k, "codes_mean": codes, "codes_vs_baseline": codes / base_best - 1,
                         "routing": r["routing_recall_at_50"], "recall_at_50": r["recall_at_50"], "tolerant_recall_at_50": t["recall_at_50"],
                         "robustness_0.9": t["robustness_0.9_at_50"], "worst_1pct": t["worst_1pct_recall_at_50"], "hot_bytes_per_vector": hot.get(n)})
        print(f"| {label(n)} | {p} | {k} | {codes:,.0f} ({100 * codes / N:.2f}) | {100 * (codes / base_best - 1):+.1f}% | {r['routing_recall_at_50']:.4f} | {r['recall_at_50']:.4f} / {t['recall_at_50']:.4f} "
              f"| {t['robustness_0.9_at_50']:.3f} | {t['worst_1pct_recall_at_50']:.3f} | {hot.get(n, 0):.1f} |")
    (OUT / "cheapest.json").write_text(json.dumps(cheapest, indent=1) + "\n")


if __name__ == "__main__":
    main()
