# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""E3 baseline report: pool the runs of scripts/e3_runs.py per point, analyse
them with scripts/analyze_load.py, attach quality, and write the tables and
plots of the README's E3 section.

    uv run scripts/e3_report.py analyze   # results/e3/points/<point>.json (cached; --force to redo)
    uv run scripts/e3_report.py tables    # results/e3/report.md
    uv run scripts/e3_report.py plots     # results/e3/*.png

A *point* is every run that shares a name up to the seed suffix
(`<point>__s<seed>`); the seeds are pooled (`analyze_load.pool_runs`), so the
percentiles are over >= 10k rounds, the intervals are block-bootstrap
intervals over 1-second blocks, and the per-seed values give the run-to-run
range. Runs with a repetition letter (`__s1b`) form a separate point
`<point>@b`: the A/A copies.

Quality is attached per point from the offline `bench index` runs of the same
index and parameters (results/raw/e3/quality/*.ivecs): recall@50 against the
exact 256-d truth with the tie tolerance of docs/groundtruth.md, averaged over
the sub-queries the run actually served (a query that is issued twice counts
twice). No deadline is set in E3, so quality does not depend on load.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze_load as al  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/e3/runs"
POINTS = ROOT / "results/e3/points"
CURVES = ROOT / "results/raw/e3/curves"
OUT = ROOT / "results/e3"
SLO_MS = (2, 5, 10, 25, 50, 100)
GT = ROOT / "data/msmarco/gt"
QUALITY = ROOT / "results/raw/e3/quality"
RHOS = (0.3, 0.5, 0.7, 0.8, 0.9)


# --------------------------------------------------------------------------- quality


def read_ivecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<i4")
    return raw.reshape(-1, raw[0] + 1)[:, 1:]


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<i4")
    return raw.reshape(-1, raw[0] + 1)[:, 1:].view("<f4")


def per_query_recall(hits: np.ndarray, truth: np.ndarray, scores: np.ndarray, k: int = 50, tau: float = 1e-4):
    """(strict, tolerant) recall@k per query. Tolerant: a retrieved id counts
    when its exact score is at least s_k − tau; ids outside the stored truth
    count as misses (docs/groundtruth.md)."""
    n = len(hits)
    strict = np.empty(n)
    tol = np.empty(n)
    for i in range(n):
        h = hits[i, :k]
        strict[i] = np.isin(h, truth[i, :k]).sum() / k
        ok = truth[i][scores[i] >= scores[i, k - 1] - tau]
        tol[i] = min(np.isin(h, ok).sum(), k) / k
    return strict, tol


_quality_cache: dict[str, dict] = {}


def quality_for(qset: str, nprobe: int, kprime: int) -> dict | None:
    key = f"{qset}.p{nprobe}.k{kprime}"
    if key in _quality_cache:
        return _quality_cache[key]
    cache = QUALITY / f"{key}.recall.npz"
    if cache.exists():
        z = np.load(cache)
        out = {"strict": z["strict"], "tolerant": z["tolerant"]}
    else:
        cands = [QUALITY / f"{qset}.p{nprobe}.k{kprime}.ivecs", QUALITY / f"{qset}.ivecs"]
        hits = next((p for p in cands if p.exists()), None)
        if hits is None:
            return None
        strict, tol = per_query_recall(read_ivecs(hits), read_ivecs(GT / f"{qset}.d256.top100.ivecs"),
                                       read_fvecs(GT / f"{qset}.d256.top100.fvecs"))
        np.savez(cache, strict=strict, tolerant=tol)
        out = {"strict": strict, "tolerant": tol}
    _quality_cache[key] = out
    return out


def quality_row(meta: dict, query_idx: np.ndarray) -> dict | None:
    cfg = meta["config"]
    eng = cfg["engine"]
    m = re.search(r"Fixed\((\d+)\),kprime=(\d+)", eng)
    if not m:
        return None
    qfile = json.dumps(cfg)
    qset = "subq" if "workloads/subq" in qfile else "drg" if "workloads/drg" in qfile else "dev"
    q = quality_for(qset, int(m.group(1)), int(m.group(2)))
    if q is None:
        return None
    t, s = q["tolerant"][query_idx], q["strict"][query_idx]
    worst = np.sort(t)[: max(1, len(t) // 100)]
    return {
        "query_set": qset, "nprobe": int(m.group(1)), "kprime": int(m.group(2)), "truth": "exact 256-d top-50",
        "recall50": float(t.mean()), "recall50_strict": float(s.mean()), "robustness09": float((t >= 0.9).mean()),
        "worst1pct": float(worst.mean()), "distinct_queries": int(len(np.unique(query_idx))), "served": int(len(t)),
    }


# --------------------------------------------------------------------------- analyze


def discover() -> dict[str, list[Path]]:
    pts: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(RUNS.glob("*.json")):
        m = re.fullmatch(r"(.+)__s(\d+)([a-z]?)", p.stem)
        if not m or p.stem.startswith("sat_"):
            continue
        point, _, rep = m.groups()
        if point.startswith("null_"):
            pts[f"{point}@{rep}"].append(p)       # each null repetition is its own point
        else:
            pts[point + (f"@{rep}" if rep else "")].append(p)
    return pts


def analyze_point(name: str, paths: list[Path], n_boot: int) -> dict:
    runs = [al.load_run(p) for p in paths]
    meta, df = al.pool_runs(runs) if len(runs) > 1 else runs[0]
    res = al.analyze(meta, df, n_boot=n_boot, seed=0, bootstrap="block", block_secs=1.0, slo_ms=SLO_MS)
    # The same intervals with the old i.i.d. bootstrap, for the comparison in the README.
    iid = al.analyze(meta, df, n_boot=min(n_boot, 300), seed=0, bootstrap="iid", slo_ms=SLO_MS)
    res["iid_ci"] = {k: [v["ci_lo"], v["ci_hi"]] for k, v in iid["metrics_ns"].items()
                     if k in ("round_p50", "round_p95", "round_p99", "query_p99")}
    measured = df[df["warmup"] == 0]
    res["quality"] = quality_row(meta, measured["query_idx"].to_numpy())
    res["point"] = name
    res["runs"] = [p.stem for p in paths]
    res["workload"] = meta["config"].get("workload")
    res["engine_full"] = meta["config"]["engine"]
    CURVES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CURVES / f"{name}.npz", **{k: np.sort(v) for k, v in res["_curves"].items()})
    return res


def cmd_analyze(args) -> None:
    POINTS.mkdir(parents=True, exist_ok=True)
    reps = {}
    found = discover()
    for name, paths in found.items():
        if args.only and not re.search(args.only, name):
            continue
        out = POINTS / f"{name}.json"
        newest = max(p.stat().st_mtime for p in paths)
        # Points of an A/A pair are always recomputed: the comparison needs
        # their bootstrap replicates, which are not stored.
        in_aa = "@" in name or f"{name}@b" in found
        if out.exists() and out.stat().st_mtime > newest and not args.force and not in_aa:
            continue
        res = analyze_point(name, paths, args.boot)
        reps[name] = res
        out.write_text(json.dumps(al.public(res), indent=1) + "\n")
        m = res["metrics_ns"]
        print(f"{name}: {res['n_rounds']} rounds, round p50 {m['round_p50']['value'] / 1e6:.2f} "
              f"p95 {m['round_p95']['value'] / 1e6:.2f} ms, query p99 {m['query_p99']['value'] / 1e6:.2f} ms", flush=True)
    # A/A comparisons need the bootstrap replicates, so they are made here.
    aa_out = {}
    for name, res in reps.items():
        if name.endswith("@b"):
            a = reps.get(name[:-2] + "@a") or reps.get(name[:-2])
            if a is not None:
                aa_out[name[:-2]] = al.aa_compare(a, res)
    if aa_out:
        path = OUT / "aa.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        old.update(aa_out)
        path.write_text(json.dumps(old, indent=1) + "\n")
        print(f"wrote {path} ({len(aa_out)} pairs)")


# --------------------------------------------------------------------------- tables


def load_points() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(POINTS.glob("*.json"))}


def ms(x: float, nd: int = 2) -> str:
    return f"{x / 1e6:.{nd}f}"


def val(pt: dict, k: str, nd: int = 2) -> str:
    return ms(pt["metrics_ns"][k]["value"], nd)


def val_ci(pt: dict, k: str, nd: int = 1) -> str:
    m = pt["metrics_ns"][k]
    return f"{ms(m['value'], nd)} [{ms(m['ci_lo'], nd)}–{ms(m['ci_hi'], nd)}]"


def ratio(pt: dict, k: str) -> str:
    m = pt["metrics_ns"][k]
    return f"{m['value']:.2f} [{m['ci_lo']:.2f}–{m['ci_hi']:.2f}]"


def slo(pt: dict, t: float) -> str:
    return f"{pt['metrics_ns'][f'slo_{t:g}ms']['value'] * 100:.1f}"


def seed_range(pt: dict, k: str, nd: int = 1) -> str:
    pr = pt.get("per_run") or []
    if len(pr) < 2:
        return "–"
    return f"{ms(min(r[k] for r in pr), nd)}–{ms(max(r[k] for r in pr), nd)}"


def loadavg(pt: dict) -> str:
    xs = [x for x in (pt.get("loadavg_before_runs") or []) if x is not None]
    if not xs:
        xs = [(pt.get("loadavg_before") or pt.get("loadavg") or [float("nan")])[0]]
    return f"{min(xs):.1f}–{max(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"


def qual(pt: dict) -> str:
    q = pt.get("quality")
    return f"{q['recall50']:.3f} / {q['robustness09']:.3f}" if q else "–"


def pname(src: str, kind: str, w, mode: str, rho: float) -> str:
    return f"{src}_{kind}_w{w}_{mode}_r{rho}"


def goodput(pts: dict, src: str, kind: str, w, mode: str, slo_ms: float) -> str:
    """Largest tested offered load whose pooled round-SLO attainment is >= 99%."""
    best = None
    for rho in RHOS:  # ascending; stop at the first load that misses
        pt = pts.get(pname(src, kind, w, mode, rho))
        if not pt or pt["metrics_ns"][f"slo_{slo_ms:g}ms"]["value"] < 0.99:
            break
        best = (rho, pt["offered_qps"])
    return f"{best[1]:.0f} QPS (ρ {best[0]})" if best else "none (< 99% at ρ 0.3)"


def cmd_tables(_args) -> None:
    pts = load_points()
    L: list[str] = []
    aa = json.loads((OUT / "aa.json").read_text()) if (OUT / "aa.json").exists() else {}

    # ---- harness
    L += ["## Harness: null engine (100 µs spin), c = 3, burst", "",
          "| w | ρ | run | rounds | service p50 / p99 | query p99 | round p50 | round p95 [block CI] | round p99 | measured ÷ simulated p50 / p95 / p99 | generator lag p99 / max | load avg |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in (1, 8):
        for rho in (0.5, 0.8):
            for rep in "abcd":
                pt = pts.get(f"null_w{w}_burst_r{rho}@{rep}")
                if not pt:
                    continue
                c = pt["components_ns"]
                m = pt["metrics_ns"]
                L.append(f"| {w} | {rho} | {rep.upper()} | {pt['n_rounds']} | {ms(c['service_p50'], 3)} / {ms(c['service_p99'], 3)} | "
                         f"{val(pt, 'query_p99', 3)} | {val(pt, 'round_p50', 3)} | {val_ci(pt, 'round_p95', 3)} | {val(pt, 'round_p99', 3)} | "
                         f"{m['ratio_round_p50']['value']:.2f} / {m['ratio_round_p95']['value']:.2f} / {m['ratio_round_p99']['value']:.2f} | "
                         f"{ms(c['generator_lag_p99'], 3)} / {ms(c['generator_lag_max'], 2)} | {loadavg(pt)} |")
    L += ["", "### A/A noise floor (identical configuration and schedule, run again)", "",
          "| point | metric | A (ms) | B (ms) | B − A | relative | 95% CI of the difference (block bootstrap) | excludes 0? | range over all repeats (ms) |",
          "|---|---|---:|---:|---:|---:|---|---|---:|"]
    for point, a in aa.items():
        reps = [pts[k] for k in (point, *(f"{point}@{r}" for r in "abcd")) if k in pts]
        for k in ("query_p99", "round_p50", "round_p95", "round_p99"):
            r = a["diff_ns"].get(k)
            if not r:
                continue
            vals = [p["metrics_ns"][k]["value"] for p in reps]
            rel = f"{r['rel_diff'] * 100:+.1f}%" if r["rel_diff"] is not None else "n/a"
            L.append(f"| {point} | {k.replace('_', ' ')} | {ms(r['a'], 3)} | {ms(r['b'], 3)} | {r['diff'] / 1e6:+.3f} | {rel} | "
                     f"{r['ci_lo'] / 1e6:+.3f} – {r['ci_hi'] / 1e6:+.3f} | {'yes' if r['ci_excludes_zero'] else 'no'} | "
                     f"{ms(min(vals), 3)}–{ms(max(vals), 3)} ({len(vals)} runs) |")

    # ---- block vs iid
    L += ["", "### Block bootstrap vs i.i.d. bootstrap (width of the 95% interval of round p95, ms)", "",
          "| point | round p95 | i.i.d. CI | block CI (1 s) | block ÷ i.i.d. width | blocks | per-seed range |", "|---|---:|---|---|---:|---:|---|"]
    for name, pt in pts.items():
        if "iid_ci" not in pt or ("@" in name and not name.endswith("@a")):
            continue
        if not (name.startswith("null") or "_w8_burst_r0.5" in name or "_w8_burst_r0.8" in name or "native_burst_r0.8" in name):
            continue
        m = pt["metrics_ns"]["round_p95"]
        lo, hi = pt["iid_ci"]["round_p95"]
        wi, wb = hi - lo, m["ci_hi"] - m["ci_lo"]
        L.append(f"| {name} | {ms(m['value'], 3)} | {ms(lo, 3)}–{ms(hi, 3)} | {ms(m['ci_lo'], 3)}–{ms(m['ci_hi'], 3)} | "
                 f"{wb / wi if wi > 0 else float('nan'):.1f} | {pt['n_blocks']} | {seed_range(pt, 'round_p95', 3)} |")

    # ---- saturation
    sat_path = OUT / "saturation.json"
    if sat_path.exists():
        s = json.loads(sat_path.read_text())
        L += ["", "## Saturation (closed loop, 10 s, three interleaved passes)", "",
              "| configuration | queries | workers | QPS median (passes) | QPS per worker | mean service (ms) | load avg at start |", "|---|---|---:|---:|---:|---:|---:|"]
        for key, qps in s["median_qps"].items():
            cfg, c, qset = key.split("_")
            c = int(c[1:])
            L.append(f"| {cfg} | {qset} | {c} | {qps:.0f} ({', '.join(f'{x:.0f}' for x in s['passes'][key])}) | {qps / c:.0f} | "
                     f"{s['median_service_us'][key] / 1e3:.2f} | {min(s['loadavg'][key]):.1f}–{max(s['loadavg'][key]):.1f} |")

    # ---- main table
    def main_rows(src, kinds, ws, mode="burst"):
        rows = []
        for w in ws:
            for rho in RHOS:
                for kind in kinds:
                    pt = pts.get(pname(src, kind, w, mode, rho))
                    if not pt:
                        continue
                    stress = " †" if w == 16 else ""
                    m = pt["metrics_ns"]
                    rows.append(
                        f"| {src.replace('subq-', '')} | {w}{stress} | {rho} ({pt['utilisation']:.2f}) | {pt['n_rounds']} | {ms(pt['components_ns']['service_p50'], 1)} | "
                        f"{val(pt, 'query_p50', 1)} / {val(pt, 'query_p99', 1)} | "
                        f"{val_ci(pt, 'round_p50')} | {val_ci(pt, 'round_p95')} | {seed_range(pt, 'round_p95')} | "
                        f"{slo(pt, 25)} / {slo(pt, 50)} / {slo(pt, 100)} | {m['ratio_round_p50']['value']:.2f} / {m['ratio_round_p95']['value']:.2f} | "
                        f"{qual(pt)} | {loadavg(pt)} |")
        return rows

    head = ["| source | w | ρ nominal (utilisation) | rounds | service p50 | query p50 / p99 | round p50 [95% CI] | round p95 [95% CI] | round p95, per-seed range | SLO attainment %: 25 / 50 / 100 ms | measured ÷ simulated: p50 / p95 | recall@50 / Robustness-0.9@50 | load avg |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L += ["", "## Main table: decomposed sub-query rounds, burst, c = 3, default configuration (times in ms)", ""] + head
    for src in ("subq-trecrag", "subq-bcp"):
        L += main_rows(src, ("real",), (4, 8, 16))
    L += ["", "† w = 16 is a stress row: 5 × 1,000 rounds, and beyond what the Mac may claim for round p95 (PLAN §4.4).", ""]

    L += ["## Full SLO attainment (% of rounds within the bound) and task latency", "",
          "| source | rounds | w | ρ | offered QPS | 2 ms | 5 ms | 10 ms | 25 ms | 50 ms | 100 ms | round p99 | task p50 | task p95 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for src in ("subq-trecrag", "subq-bcp"):
        for w in (4, 8, 16):
            for rho in RHOS:
                pt = pts.get(pname(src, "real", w, "burst", rho))
                if pt:
                    L.append(f"| {src.replace('subq-', '')} | real | {w} | {rho} | {pt['offered_qps']:.0f} | " + " | ".join(slo(pt, t) for t in SLO_MS)
                             + f" | {val(pt, 'round_p99', 1)} | {val(pt, 'task_p50', 1)} | {val(pt, 'task_p95', 1)} |")

    L += ["", "## Goodput at 99% round-SLO attainment (largest tested load that keeps ≥ 99% of rounds within the bound)", "",
          "| source | rounds | w | 25 ms | 50 ms | 100 ms |", "|---|---|---:|---|---|---|"]
    for src in ("subq-trecrag", "subq-bcp"):
        for w in (4, 8, 16):
            for kind in ("real", "shuffled"):
                if pname(src, kind, w, "burst", 0.5) in pts:
                    L.append(f"| {src.replace('subq-', '')} | {kind} | {w} | " + " | ".join(goodput(pts, src, kind, w, "burst", t) for t in (25, 50, 100)) + " |")

    # ---- real vs shuffled
    L += ["", "## Real rounds vs shuffled controls (same queries, round membership randomised)", "",
          "| source | w | ρ | service p50 real / shuffled | round p50 real | shuffled | Δ% | round p95 real [CI] | shuffled [CI] | Δ% | per-seed Δ% of p95 (5 adjacent pairs): median, range | seeds with shuffled slower | query p99 real | shuffled | recall@50 real / shuffled |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for src in ("subq-trecrag", "subq-bcp"):
        for w in (4, 8, 16):
            for rho in RHOS:
                a, b = pts.get(pname(src, "real", w, "burst", rho)), pts.get(pname(src, "shuffled", w, "burst", rho))
                if not (a and b):
                    continue
                d = lambda k: (b["metrics_ns"][k]["value"] / a["metrics_ns"][k]["value"] - 1) * 100  # noqa: E731
                pa, pb = a.get("per_run") or [], b.get("per_run") or []
                pair = sorted((y["round_p95"] / x["round_p95"] - 1) * 100 for x, y in zip(pa, pb))
                paired = f"{pair[len(pair) // 2]:+.0f}, {pair[0]:+.0f} to {pair[-1]:+.0f}" if pair else "–"
                slower = f"{sum(v > 0 for v in pair)} / {len(pair)}" if pair else "–"
                L.append(f"| {src.replace('subq-', '')} | {w} | {rho} | {ms(a['components_ns']['service_p50'])} / {ms(b['components_ns']['service_p50'])} | "
                         f"{val(a, 'round_p50', 1)} | {val(b, 'round_p50', 1)} | {d('round_p50'):+.1f} | "
                         f"{val_ci(a, 'round_p95')} | {val_ci(b, 'round_p95')} | {d('round_p95'):+.1f} | {paired} | {slower} | {val(a, 'query_p99', 1)} | {val(b, 'query_p99', 1)} | "
                         f"{a['quality']['recall50']:.3f} / {b['quality']['recall50']:.3f} |")

    # ---- DRG
    L += ["", "## DeepResearchGym sessions, native width, recorded think times × 0.001, burst, c = 3", "",
          "| source | ρ | sessions | rounds | widths | query p50 | query p99 | round p50 [CI] | round p95 [CI] | round p99 | task p50 | task p95 | SLO % at 5 / 10 / 25 / 50 ms | measured ÷ simulated p50 / p95 | recall@50 / Robustness-0.9 | load avg |",
          "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for src in ("drg", "drg-samesec"):
        for rho in RHOS:
            pt = pts.get(pname(src, "real", "native", "burst", rho).replace("_wnative", "_native"))
            if not pt:
                continue
            ws = pt["widths"]
            L.append(f"| {src} | {rho} | {pt['n_tasks']} | {pt['n_rounds']} | {min(ws)}–{max(ws)} | {val(pt, 'query_p50', 1)} | {val(pt, 'query_p99', 1)} | {val_ci(pt, 'round_p50')} | {val_ci(pt, 'round_p95')} | "
                     f"{val(pt, 'round_p99', 1)} | {val(pt, 'task_p50', 1)} | {val(pt, 'task_p95', 1)} | {slo(pt, 5)} / {slo(pt, 10)} / {slo(pt, 25)} / {slo(pt, 50)} | "
                     f"{pt['metrics_ns']['ratio_round_p50']['value']:.2f} / {pt['metrics_ns']['ratio_round_p95']['value']:.2f} | {qual(pt)} | {loadavg(pt)} |")

    # ---- dispersed
    L += ["", "## Dispersed mode (w = 8, each sub-query its own Poisson arrival) and the order-statistics check", "",
          "| source | ρ | rounds | query p50 | query p99 | round p50 | round p95 [CI] | burst round p50 / p95 (same ρ) | round quantile | = query quantile | predicted q^(1/w) | measured | measured ÷ predicted | measured ÷ simulated p95 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|"]
    for src in ("subq-trecrag", "subq-bcp"):
        for rho in (0.5, 0.8):
            pt = pts.get(pname(src, "real", 8, "dispersed", rho))
            bu = pts.get(pname(src, "real", 8, "burst", rho))
            if not pt:
                continue
            for o in pt["order_statistics"]:
                L.append(f"| {src.replace('subq-', '')} | {rho} | {pt['n_rounds']} | {val(pt, 'query_p50', 1)} | {val(pt, 'query_p99', 1)} | {val(pt, 'round_p50', 1)} | {val_ci(pt, 'round_p95')} | "
                         f"{val(bu, 'round_p50', 1) if bu else '–'} / {val(bu, 'round_p95', 1) if bu else '–'} | p{o['round_pct']:g} | p{o['query_pct_equiv']:.2f} | "
                         f"{ms(o['predicted_ns'], 1)} | {ms(o['measured_ns'], 1)} | {o['measured_over_predicted']:.2f} | {pt['metrics_ns']['ratio_round_p95']['value']:.2f} |")

    # ---- attribution
    L += ["", "## Tail attribution: the slowest 0.1% of sub-queries", "",
          "| run | sub-queries | tail (n) | tail threshold (ms) | queue wait | large work | rerank | unexplained | tail mean wait / service (ms) | all: mean wait / service | service fit: µs + ns/code (R²) | service residual p99 / max (ms) | service p50 with 0 / 1 / 2 other workers busy |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    keys = [pname(s, "real", 8, "burst", r) for s in ("subq-trecrag", "subq-bcp") for r in (0.3, 0.5, 0.8, 0.9)]
    keys += [pname("subq-trecrag", "real", 8, "dispersed", r) for r in (0.5, 0.8)]
    keys += [f"drg_real_native_burst_r{r}" for r in (0.3, 0.5, 0.8)] + ["null_w8_burst_r0.5@a", "null_w8_burst_r0.8@a"]
    for k in keys:
        pt = pts.get(k)
        if not pt:
            continue
        t = pt["tail_attribution"]
        sh = {c["cause"].split(" (")[0]: c["share"] * 100 for c in t["classes"]}
        f = t["fit"]
        conc = " / ".join(ms(r["service_p50"]) for r in t["service_by_concurrency"])
        fit = f"{f['intercept_ns'] / 1e3:.0f} + {f['ns_per_code']:.2f} ({f['r2']:.2f})" if f["has_work"] else "–"
        L.append(f"| {k} | {t['n']} | {t['n_tail']} | {ms(t['threshold_ns'], 1)} | {sh['queue wait']:.0f}% | {sh['large work']:.0f}% | {sh['rerank']:.0f}% | {sh['unexplained']:.0f}% | "
                 f"{ms(t['tail_means_ns']['wait'], 1)} / {ms(t['tail_means_ns']['service'], 1)} | {ms(t['all_means_ns']['wait'], 1)} / {ms(t['all_means_ns']['service'], 1)} | {fit} | "
                 f"{ms(t['service_residual_ns']['p99'], 1)} / {ms(t['service_residual_ns']['max'], 1)} | {conc} |")

    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# --------------------------------------------------------------------------- counterfactuals


def cmd_counterfactual(_args) -> None:
    """What would the round tail be with the same arrivals and different
    service times? Single-round tasks only (their arrivals do not depend on
    the server), ideal c-server FIFO queue, per point:

      recorded     the run's own service times (the "simulated" column)
      work only    service = fit(codes scanned) + rerank: no variation beyond the work
      low-load     recorded service times scaled so that their median is the
                   median measured at rho = 0.3 for the same workload: the
                   load-dependent slowdown removed, the variation kept
    """
    pts = load_points()
    found = discover()
    rows = []
    for src in ("subq-trecrag", "subq-bcp"):
        base = pts[pname(src, "real", 8, "burst", 0.3)]["components_ns"]["service_p50"]
        for rho in (0.5, 0.7, 0.8, 0.9):
            name = pname(src, "real", 8, "burst", rho)
            meta, df = al.pool_runs([al.load_run(p) for p in found[name]])
            c = int(meta["config"]["workers"])
            df["service"] = df["t_done_ns"] - df["t_dequeue_ns"]
            arr = df["t_intended_ns"].to_numpy()
            svc = df["service"].to_numpy(np.float64)
            core = svc - df["rerank_ns"].to_numpy()
            codes = df["codes_scanned"].to_numpy(np.float64)
            b, a = np.polyfit(codes, core, 1)
            variants = {
                "recorded": svc,
                "work_only": a + b * codes + df["rerank_ns"].to_numpy(),
                "low_load": svc * (base / np.median(svc)),
            }
            keep = (df["warmup"] == 0).to_numpy()
            key = df["task"].to_numpy()
            out = {"point": name, "rho": rho, "source": src,
                   "measured_round_p50": pts[name]["metrics_ns"]["round_p50"]["value"],
                   "measured_round_p95": pts[name]["metrics_ns"]["round_p95"]["value"],
                   "measured_query_p99": pts[name]["metrics_ns"]["query_p99"]["value"]}
            for vname, s_ in variants.items():
                _, done = al.simulate_fifo(arr, s_, c)
                resp = pd.Series((done - arr)[keep])
                rnd = resp.groupby(key[keep]).max().to_numpy()
                out[f"{vname}_round_p50"], out[f"{vname}_round_p95"] = (float(x) for x in al.pct(rnd, (50, 95)))
                out[f"{vname}_query_p99"] = float(al.pct(resp.to_numpy(), 99))
            rows.append(out)
            print(name, {k: round(v / 1e6, 1) for k, v in out.items() if isinstance(v, float) and v > 1})
    (OUT / "counterfactual.json").write_text(json.dumps(rows, indent=1) + "\n")
    L = ["## Counterfactual replays (same arrivals, ideal 3-server FIFO, different service times), w = 8, times in ms", "",
         "| source | ρ | measured round p50 / p95 / query p99 | replay, recorded service | replay, work-only service (fit on codes scanned) | replay, service scaled to its ρ = 0.3 median |",
         "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        f = lambda v: f"{ms(r[v + '_round_p50'], 1)} / {ms(r[v + '_round_p95'], 1)} / {ms(r[v + '_query_p99'], 1)}"  # noqa: E731
        L.append(f"| {r['source'].replace('subq-', '')} | {r['rho']} | {f('measured')} | {f('recorded')} | {f('work_only')} | {f('low_load')} |")
    (OUT / "counterfactual.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# --------------------------------------------------------------------------- plots

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"


def _style(ax):
    import matplotlib.ticker as mt

    if ax.get_xscale() == "log":
        ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.grid(True, which="major", color=GRID, linewidth=1)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _ccdf(ax, x, color, style, label, lw=2):
    x = np.asarray(x) / 1e6
    y = 1.0 - np.arange(1, len(x) + 1) / len(x)
    ax.step(x[:-1], y[:-1], where="post", color=color, linestyle=style, linewidth=lw, label=label)


def cmd_plots(_args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    pts = load_points()

    # 1. CCDFs: real vs shuffled vs ideal-queue simulation, w = 8, two loads, both sources.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), dpi=160, sharex=True, sharey=True)
    for i, src in enumerate(("subq-trecrag", "subq-bcp")):
        for j, rho in enumerate((0.5, 0.8)):
            ax = axes[i][j]
            for kind, color in (("real", BLUE), ("shuffled", ORANGE)):
                f = CURVES / f"{pname(src, kind, 8, 'burst', rho)}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                _ccdf(ax, z["round"], color, "-", f"round latency, {kind} rounds")
                if kind == "real":
                    _ccdf(ax, z["sim_round"], AQUA, "--", "round latency, ideal 3-server FIFO simulation", 1.6)
                    _ccdf(ax, z["query"], MUTED, ":", "sub-query response (real rounds)", 1.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 1)
            ax.axhline(0.05, color=GRID, linewidth=1, zorder=0)
            ax.annotate("p95", xy=(1.0, 0.05), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=MUTED)
            ax.set_title(f"{src.replace('subq-', '')}, w = 8, ρ = {rho}", fontsize=10, color=INK, loc="left")
            _style(ax)
            if i == 1:
                ax.set_xlabel("latency (ms)", color=MUTED)
            if j == 0:
                ax.set_ylabel("fraction slower", color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK, loc="lower center", ncol=4)
    fig.suptitle("E3 baseline: round-latency CCDFs, burst mode, c = 3, Apple M5 (y axis cut at p99.9: not claimable from the Mac)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "ccdf_w8.png")
    plt.close(fig)

    # 2. Round p95 vs rho, one panel per w; real vs shuffled per source.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), dpi=160)
    for ax, w in zip(axes, (4, 8, 16)):
        for src, color in (("subq-trecrag", BLUE), ("subq-bcp", ORANGE)):
            for kind, style, marker in (("real", "-", "o"), ("shuffled", "--", "s")):
                xs, ys, lo, hi = [], [], [], []
                for rho in RHOS:
                    pt = pts.get(pname(src, kind, w, "burst", rho))
                    if pt:
                        m = pt["metrics_ns"]["round_p95"]
                        xs.append(rho), ys.append(m["value"] / 1e6), lo.append(m["ci_lo"] / 1e6), hi.append(m["ci_hi"] / 1e6)
                if xs:
                    ax.plot(xs, ys, color=color, linestyle=style, marker=marker, markersize=6, linewidth=2,
                            label=f"{src.replace('subq-', '')}, {kind}", markeredgecolor="white", markeredgewidth=1)
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0)
        pt = pts.get(pname("subq-trecrag", "real", w, "burst", 0.3))
        if pt:
            floor = pt["burst_floor"][0]["floor_ns"] / 1e6
            ax.axhline(floor, color=MUTED, linewidth=1, linestyle=":")
            ax.annotate(f"⌈w/c⌉ × service p50 = {floor:.0f} ms", xy=(0.3, floor), xytext=(0, 4), textcoords="offset points",
                        fontsize=8, color=MUTED)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(v)[0] in "235" else ""))
        ax.set_xticks(RHOS)
        ax.set_xlabel("offered load ρ (fraction of saturation)", color=MUTED)
        ax.set_title(f"w = {w}" + (" (stress row, 5k rounds)" if w == 16 else ""), fontsize=10, color=INK, loc="left")
        _style(ax)
    axes[0].set_ylabel("round p95 (ms), 95% block-bootstrap band", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("E3 baseline: round p95 vs load, decomposed sub-query rounds and shuffled controls, burst, c = 3, Apple M5",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "round_p95_vs_rho.png")
    plt.close(fig)

    # 3. Harness CCDF (null engine) and DRG CCDF.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax = axes[0]
    for (w, rho), color in zip(((1, 0.5), (1, 0.8), (8, 0.5), (8, 0.8)), (BLUE, ORANGE, AQUA, YELLOW)):
        f = CURVES / f"null_w{w}_burst_r{rho}@a.npz"
        if f.exists():
            z = np.load(f)
            _ccdf(ax, z["round"], color, "-", f"w = {w}, ρ = {rho}")
            _ccdf(ax, z["sim_round"], color, ":", None, 1.2)
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_ylim(1e-3, 1)
    ax.set_title("null engine (100 µs): round latency; dotted = ideal-queue simulation", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("latency (ms)", color=MUTED), ax.set_ylabel("fraction slower", color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _style(ax)
    ax = axes[1]
    for rho, color in zip((0.3, 0.5, 0.8, 0.9), (BLUE, ORANGE, AQUA, YELLOW)):
        f = CURVES / f"drg_real_native_burst_r{rho}.npz"
        if f.exists():
            z = np.load(f)
            _ccdf(ax, z["round"], color, "-", f"ρ = {rho}")
            _ccdf(ax, z["sim_round"], color, ":", None, 1.2)
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_ylim(1e-3, 1)
    ax.set_title("DRG sessions (w = 1): round latency; dotted = simulation", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("latency (ms)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "ccdf_null_drg.png")
    plt.close(fig)

    # 4. FAISS vs onebit: recall@50 vs QPS per core.
    fs = OUT / "faiss_sweep.json"
    if fs.exists():
        rows = json.loads(fs.read_text())["rows"]
        agg = defaultdict(list)
        for r in rows:
            agg[(r["kind"], r["nprobe"], r["kprime"])].append(r)
        series = [("onebit", "onebit (1-bit residual + 6-bit rerank)", BLUE, "o", "qps_single"),
                  ("ivf_rabitq_fs", "FAISS IVF-RaBitQ fast-scan + SQ6 refine", ORANGE, "s", "qps_single"),
                  ("ivf_pq_fs", "FAISS IVF-PQ64x4 fast-scan + SQ6 refine", AQUA, "^", "qps_single"),
                  ("ivf_rabitq", "FAISS IVF-RaBitQ + SQ6 refine", YELLOW, "D", "qps_single")]
        fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=160)
        for kind, label, color, marker, field in series:
            for kp, style in ((2000, "-"), (1000, "--")):
                p = sorted((npb, np.median([r["recall50"] for r in rs]), max(r[field] for r in rs))
                           for (k, npb, kpp), rs in agg.items() if k == kind and kpp == kp)
                if p:
                    ax.plot([x[1] for x in p], [x[2] for x in p], color=color, linestyle=style, marker=marker, markersize=6,
                            linewidth=2, markeredgecolor="white", markeredgewidth=1, label=f"{label}, k′ = {kp}")
        ax.set_yscale("log")
        ax.axvline(0.95, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xlabel("recall@50 vs exact 256-d search (dev-small, 6,980 queries)", color=MUTED)
        ax.set_ylabel("QPS per core, one query per call (best pass)", color=MUTED)
        ax.set_title("MS MARCO 8.8M, 256-d, 2,200 lists, 32-byte codes, one thread, Apple M5", fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower left")
        _style(ax)
        fig.tight_layout()
        fig.savefig(OUT / "faiss_vs_onebit.png")
        plt.close(fig)
    print("wrote plots to", OUT)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--boot", type=int, default=1000)
    a.add_argument("--force", action="store_true")
    a.add_argument("--only", help="regex on point names")
    sub.add_parser("tables")
    sub.add_parser("plots")
    sub.add_parser("counterfactual")
    args = ap.parse_args()
    {"analyze": cmd_analyze, "tables": cmd_tables, "plots": cmd_plots, "counterfactual": cmd_counterfactual}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
