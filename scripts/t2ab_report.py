# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T2 latency A/B: analysis and tables for the runs of scripts/t2_runs.py.

    uv run scripts/t2ab_report.py analyze [--smoke] [--force] [--boot N]   # results/t2ab/points/<point>.json
    uv run scripts/t2ab_report.py tables  [--smoke]                        # results/t2ab/report.md

(scripts/t2_report.py is the recall / work report of T2; this is the timed A/B.)

A *point* is (cell, rho, arm); its runs differ in the arrival seed and are
pooled as in E3 / T1 / T4 (scripts/analyze_load.py: block bootstrap over
1-second blocks). Reported per point: round p50 / p95 / p99, query p99 and
p99.9, mean service time, worker utilisation, mean codes scanned, and
recall@50 of the sub-queries the runs served, taken from the offline quality
run of the same index and nprobe (`t2_runs.py quality`; tie-tolerant, exact
256-d truth). Query p99.9 is a Linux number: PLAN §4.4 does not allow it
from the Mac, and the report says so in its heading there.

**How a difference is judged** (the rule of T1 and T4): paired by seed,
`t2(seed) ÷ base(seed) − 1`, against the same quantity for the A/A copy of
the base arm (key cells; another cell borrows the nearest A/A cell of its
load). A difference counts only if the median of its per-seed deltas exceeds
the largest A/A per-seed delta and at least 4 of 5 seeds agree in sign.
The prediction written down before the run (docs/results/t2.md, conclusion
1) is "within A/A" on every row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_load as al  # noqa: E402
import e3_report  # noqa: E402  (per_query_recall, the ivecs / fvecs readers)
import machine_guard  # noqa: E402
import t2_runs  # noqa: E402  (the arms, the query sets, the directories)
from t1_report import ms, seed_deltas, val, val_ci  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"((?:subq-\w+?|single)_w(\d+))_r([\d.]+)_(base|t2)__s(\d+)([a-z]?)")
KS = ("round_p50", "round_p95", "round_p99", "query_p99", "query_p99.9")


def dirs(smoke: bool):
    d = t2_runs.SMOKE if smoke else t2_runs.FULL
    return d.base, d.runs, d.base / "points"


# --------------------------------------------------------------------------- quality

_quality: dict[tuple[str, str], np.ndarray | None] = {}


def recall_per_query(arm: str, qset: str) -> np.ndarray | None:
    """Tie-tolerant recall@50 per query of `arm` on `qset`, from the offline run; None if it was not made."""
    if (arm, qset) not in _quality:
        _, nprobe = t2_runs.ARMS[arm]
        hits = t2_runs.QUALITY / arm / f"{qset}.p{nprobe}.k{t2_runs.KPRIME}.ivecs"
        _, truth, scores = t2_runs.QSETS[qset]
        if hits.exists() and (ROOT / truth).exists():
            _, tol = e3_report.per_query_recall(e3_report.read_ivecs(hits), e3_report.read_ivecs(ROOT / truth),
                                                e3_report.read_fvecs(ROOT / scores))
            _quality[(arm, qset)] = tol
        else:
            _quality[(arm, qset)] = None
    return _quality[(arm, qset)]


def quality_of(arm: str, df) -> dict | None:
    rec = recall_per_query(arm, "subq")
    if rec is None:
        return None
    d = df[(df["warmup"] == 0) & (df["dropped"] == 0)]
    r = rec[d["query_idx"].to_numpy()]
    return {"recall50_served": float(r.mean()), "robustness09_served": float((r >= 0.9).mean()), "served": int(len(d))}


# --------------------------------------------------------------------------- analyze


def discover(runs: Path) -> dict[str, list[Path]]:
    pts: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(runs.glob("*.json")):
        m = NAME.fullmatch(p.stem)
        if m:
            cell, _, rho, arm, _, rep = m.groups()
            pts[f"{cell}_r{rho}_{arm}" + (f"@{rep}" if rep else "")].append(p)
    return pts


def cmd_analyze(args) -> None:
    _, runs, points = dirs(args.smoke)
    points.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)  # the summaries name their CSVs relative to the repository
    for name, paths in discover(runs).items():
        if args.only and not re.search(args.only, name):
            continue
        out = points / f"{name}.json"
        if out.exists() and out.stat().st_mtime > max(p.stat().st_mtime for p in paths) and not args.force:
            continue
        loaded = [al.load_run(p) for p in paths]
        meta, df = al.pool_runs(loaded) if len(loaded) > 1 else loaded[0]
        m = NAME.fullmatch(paths[0].stem)
        res = al.analyze(meta, df, n_boot=args.boot, seed=0, bootstrap="block", block_secs=1.0)
        served = df[(df["warmup"] == 0) & (df["dropped"] == 0)]
        res["quality"] = quality_of(m.group(4), df)
        res["work"] = {k: float(served[k].mean()) for k in ("codes_scanned", "lists_probed", "candidates") if k in served}
        res.update(point=name, runs=[p.stem for p in paths], cell=m.group(1), width=int(m.group(2)), arm=m.group(4),
                   git_runs=sorted({mm.get("git") for mm, _ in loaded}),
                   placement_ok=all(mm.get("placement_ok") for mm, _ in loaded),
                   pin_base=sorted({str(mm["config"].get("pin_base")) for mm, _ in loaded}),
                   machine=loaded[0][0].get("machine"))
        out.write_text(json.dumps(al.public(res), indent=1) + "\n")
        mt = res["metrics_ns"]
        print(f"{name}: {res['n_rounds']} rounds, round p50 {mt['round_p50']['value'] / 1e6:.2f} p95 "
              f"{mt['round_p95']['value'] / 1e6:.2f} p99 {mt['round_p99']['value'] / 1e6:.2f} ms; "
              f"query p99.9 {mt['query_p99.9']['value'] / 1e6:.2f} ms", flush=True)


# --------------------------------------------------------------------------- tables


def aa_floor(pts: dict, cell: str, rho: str, k: str) -> tuple[float | None, str]:
    """Largest per-seed |A/A delta| of this cell and load, or of the nearest A/A cell at this load."""
    others = sorted({p["cell"] for n, p in pts.items() if n.endswith("@b")})
    for c in [cell, *others]:
        a, b = pts.get(f"{c}_r{rho}_base"), pts.get(f"{c}_r{rho}_base@b")
        if a and b:
            d = seed_deltas(b, a, k)
            if d:
                return max(abs(x) for x in d), c
    return None, ""


def verdict(pts: dict, pt: dict, ref: dict, cell: str, rho: str, k: str) -> str:
    d = seed_deltas(pt, ref, k)
    floor, _ = aa_floor(pts, cell, rho, k)
    if not d or floor is None:
        return "n/a"
    if len(d) < 3:
        return f"n/a ({len(d)} seed{'s' if len(d) > 1 else ''})"
    med = float(np.median(d))
    agree = sum(1 for x in d if x * med > 0)
    if abs(med) > floor and agree >= math.ceil(0.8 * len(d)):
        return "**lower**" if med < 0 else "**higher**"
    return "within A/A"


def delta(pt: dict, ref: dict, k: str) -> str:
    d = seed_deltas(pt, ref, k)
    if not d:
        return "–"
    pooled = pt["metrics_ns"][k]["value"] / ref["metrics_ns"][k]["value"] - 1
    return f"{pooled * 100:+.1f}% (seeds: {np.median(d) * 100:+.1f}%, {min(d) * 100:+.1f} to {max(d) * 100:+.1f})"


def offline_quality_lines() -> list[str]:
    L = ["## Recall of the two arms (offline, `t2_runs.py quality`)", "",
         "Tie-tolerant recall@50 against the exact 256-d truth; the load runs return the same ids (same index, "
         "nprobe and k′). `dev` is the query set on which the two nprobes were matched (docs/results/t2.md); "
         "`subq` is what the load runs serve.", "",
         "| arm | index | nprobe | dev recall@50 | subq recall@50 | subq Robustness-0.9@50 |", "|---|---|---:|---:|---:|---:|"]
    for arm, (index, nprobe) in t2_runs.ARMS.items():
        dev, subq = recall_per_query(arm, "dev"), recall_per_query(arm, "subq")
        f = lambda x: "not run" if x is None else f"{x.mean():.4f}"  # noqa: E731
        rob = "not run" if subq is None else f"{(subq >= 0.9).mean():.3f}"
        L.append(f"| {arm} | `{index}` | {nprobe} | {f(dev)} | {f(subq)} | {rob} |")
    return L + [""]


def cmd_tables(args) -> None:
    base, _, points = dirs(args.smoke)
    pts = {p.stem: json.loads(p.read_text()) for p in sorted(points.glob("*.json"))}
    if not pts:
        sys.exit(f"no analysed points in {points} (run `t2ab_report.py analyze` first)")
    sat = json.loads((base / "saturation.json").read_text())
    cells = sorted({p["cell"] for p in pts.values()}, key=lambda c: (int(c.rsplit("_w", 1)[1]), c))
    rhos = sorted({NAME.fullmatch(r).group(3) for p in pts.values() for r in p["runs"]}, key=float)
    any_pt = next(iter(pts.values()))
    n_seeds = max(len(p["runs"]) for p in pts.values())
    linux = (any_pt.get("machine") or {}).get("os") == "linux"
    L = []
    if args.smoke:
        L += ["# T2 A/B SMOKE RUN: NOT A RESULT", "",
              "One seed, a few hundred rounds per point, taken to exercise the code path. Do not quote any number below.", ""]
    a = sat["arms"]
    L += [f"# T2 latency A/B: boundary replication at equal offered QPS ({'smoke' if args.smoke else machine_guard.platform_label()})", "",
          f"- **base**: `{a['base']['index']}`, nprobe {a['base']['nprobe']}. **t2**: `{a['t2']['index']}`, nprobe {a['t2']['nprobe']}. "
          f"Coded engine, k′ {sat['config']['kprime']}, c = {sat['config']['workers']}, burst, FIFO.",
          f"- Saturation (closed loop, median of {len(sat['passes_qps'])} alternating passes): base {a['base']['qps']:.0f} QPS "
          f"(mean service {a['base']['mean_service_us'] / 1e3:.3f} ms), t2 {a['t2']['qps']:.0f} QPS "
          f"({a['t2']['mean_service_us'] / 1e3:.3f} ms; {100 * (sat['t2_over_base_qps'] - 1):+.1f}%). "
          "**ρ is a fraction of the base arm's saturation for both arms**: the same absolute sub-query rate and, per seed, "
          "the same arrival schedule.",
          f"- up to {n_seeds} seed(s) per point, pooled; 95% CIs are block bootstraps over 1-second blocks; "
          f"git {sorted({g for p in pts.values() for g in p.get('git_runs', [])})}; "
          f"machine: {json.dumps(any_pt.get('machine'))}; `--pin` base {sorted({b for p in pts.values() for b in p.get('pin_base', [])})}, "
          f"every thread pinned: {all(p.get('placement_ok') for p in pts.values())}.",
          "- Δ = t2 ÷ base − 1, pooled, then per seed (median, range). Verdict: beyond the largest per-seed A/A delta of the "
          "cell (or of the nearest A/A cell at that load) and ≥ 4 of 5 seeds agreeing in sign. Prediction before the run: "
          "within A/A everywhere (replication does not reduce work at the 0.95 line).",
          "- The w = 1 cell is single sub-queries (a round of one): its round percentiles are query percentiles."
          + ("" if linux else " **Query p99.9 is shown for completeness only: PLAN §4.4 takes it from pinned Linux, not from this machine.**"),
          ""]
    L += offline_quality_lines()

    for cell in cells:
        L += [f"## {cell}", "",
              "| ρ | arm | util | svc mean (ms) | codes / query | round p50 | round p95 [CI] | round p99 [CI] | query p99 | query p99.9 [CI] | recall@50 |",
              "|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|"]
        for rho in rhos:
            for arm in ("base", "base@b", "t2"):
                pt = pts.get(f"{cell}_r{rho}_{arm}")
                if pt is None:
                    continue
                q, wk = pt.get("quality"), pt.get("work") or {}
                L.append(f"| {rho} | {arm.replace('@b', ' (A/A copy)')} | {pt['utilisation']:.2f} | "
                         f"{ms(pt['components_ns']['service_mean'], 3)} | {wk.get('codes_scanned', float('nan')):,.0f} | "
                         f"{val(pt, 'round_p50', 2)} | {val_ci(pt, 'round_p95', 2)} | {val_ci(pt, 'round_p99', 2)} | "
                         f"{val(pt, 'query_p99', 2)} | {val_ci(pt, 'query_p99.9', 2)} | "
                         + (f"{q['recall50_served']:.4f} |" if q else "– |"))
        L += ["", "| ρ | Δ round p50 | Δ round p95 | Δ round p99 | Δ query p99 | Δ query p99.9 | verdict p50 / p95 / p99 / q99 / q99.9 | largest A/A (p95, p99; cell) |",
              "|---:|---|---|---|---|---|---|---|"]
        for rho in rhos:
            ref, pt = pts.get(f"{cell}_r{rho}_base"), pts.get(f"{cell}_r{rho}_t2")
            if not (ref and pt):
                continue
            f95, c95 = aa_floor(pts, cell, rho, "round_p95")
            f99, _ = aa_floor(pts, cell, rho, "round_p99")
            floor = "–" if f95 is None else f"{f95 * 100:.1f}%, {f99 * 100:.1f}%; {c95}"
            L.append(f"| {rho} | " + " | ".join(delta(pt, ref, k) for k in KS) + " | "
                     + " / ".join(verdict(pts, pt, ref, cell, rho, k) for k in KS) + f" | {floor} |")
        L.append("")

    L += ["## A/A noise floor (base vs base, same seed and schedule)", "",
          "| cell | ρ | round p95: per-seed deltas | round p99: per-seed deltas | query p99.9: per-seed deltas |", "|---|---:|---|---|---|"]
    for cell in cells:
        for rho in rhos:
            x, y = pts.get(f"{cell}_r{rho}_base"), pts.get(f"{cell}_r{rho}_base@b")
            if x and y:
                c = [", ".join(f"{v * 100:+.1f}%" for v in seed_deltas(y, x, k)) for k in ("round_p95", "round_p99", "query_p99.9")]
                L.append(f"| {cell} | {rho} | {c[0]} | {c[1]} | {c[2]} |")

    # One line a reader can quote: how many (cell, rho) rows moved beyond A/A.
    rows = [(c, r) for c in cells for r in rhos if pts.get(f"{c}_r{r}_base") and pts.get(f"{c}_r{r}_t2")]
    moved = {k: [(c, r, verdict(pts, pts[f"{c}_r{r}_t2"], pts[f"{c}_r{r}_base"], c, r, k)) for c, r in rows] for k in ("round_p95", "round_p99")}
    L += ["", "## Summary", ""]
    for k, vs in moved.items():
        out = [f"{c} ρ {r}: {v.strip('*')}" for c, r, v in vs if v.startswith("**")]
        L.append(f"- {k}: {len(out)} of {len(vs)} (cell, ρ) rows beyond the A/A floor" + (": " + "; ".join(out) if out else "") + ".")
    L.append("")
    out = base / "report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--boot", type=int, default=1000)
    a.add_argument("--only", help="regex on the point name")
    a.add_argument("--force", action="store_true")
    t = sub.add_parser("tables")
    t.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    {"analyze": cmd_analyze, "tables": cmd_tables}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
