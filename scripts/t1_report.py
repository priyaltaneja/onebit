# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T1 report: pool the runs of scripts/t1_runs.py per point, analyse them with
scripts/analyze_load.py, attach quality, and write the tables of the README's
T1 section. Also: the trace-driven predictions made before any T1 run.

    uv run scripts/t1_report.py analyze [--smoke]   # results/t1/points/<point>.json
    uv run scripts/t1_report.py tables  [--smoke]   # results/t1/report.md
    uv run scripts/t1_report.py whatif              # results/t1/whatif.md  (no T1 run needed: replays E3's traces)

A *point* is (cell, rho, policy); its runs differ in the arrival seed and are
pooled (`analyze_load.pool_runs`): percentiles over >= 10k rounds, block
bootstrap over 1-second blocks, per-seed values for the run-to-run range.
`<point>@b` is the A/A copy of a FIFO point (same seeds, same schedules).

How a gain is judged (PLAN §4.4, "beyond the A/A spread"). Policies were run
back to back within each seed, so the comparison is paired by seed:

    delta(seed) = policy(seed) / fifo(seed) - 1          for round p95 and p99

and the same quantity for the A/A copy, fifo@b(seed) / fifo(seed) - 1, is the
noise of exactly this comparison. A change counts only if the median of its
per-seed deltas is larger in size than the largest A/A per-seed delta of the
cell (or, for cells without their own A/A pair, of the A/A cell with the same
source or width) and at least 4 of 5 seeds agree in sign.

Quality (PLAN §4.3). recall@50 against the exact 256-d truth of the
sub-queries, tie-tolerant, from an offline `bench index` run at the same
index and parameters (results/raw/t1/quality). No sub-query is dropped in T1
(`--serve-late`), so without shedding the number does not depend on load.
With shedding it is reported twice:

    admitted  mean over the sub-queries that were served: the shed rounds were
              answered "busy" and are assumed to be retried elsewhere
    zero      shed rounds count as recall 0 (the partial-result rule)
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
import e3_report  # noqa: E402  (per-query recall from the offline quality run)
import machine_guard  # noqa: E402  (platform_label: how the report heads its numbers)

ROOT = Path(__file__).resolve().parent.parent
E3_RUNS = ROOT / "results/e3/runs"
POLICY_LABEL = {"fifo": "fifo", "srpt": "round-srpt", "edf": "edf", "shed2": "fifo + shed-round, D = 2×",
                "shed4": "fifo + shed-round, D = 4×"}
NAME = re.compile(r"(subq-(\w+)_w(\w+))_r([\d.]+)_(\w+?)__s(\d+)([a-z]?)")


def dirs(smoke: bool):
    base = ROOT / "results/t1" / ("smoke" if smoke else "")
    return base, base / "runs", base / "points"


# --------------------------------------------------------------------------- analyze


def discover(runs: Path) -> dict[str, list[Path]]:
    pts: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(runs.glob("subq-*.json")):
        m = NAME.fullmatch(p.stem)
        if m:
            cell, _, _, rho, policy, _, rep = m.groups()
            pts[f"{cell}_r{rho}_{policy}" + (f"@{rep}" if rep else "")].append(p)
    return pts


def quality_views(meta: dict, df) -> dict | None:
    e3_report.QUALITY = ROOT / "results/raw/t1/quality"
    m = re.search(r"Fixed\((\d+)\),kprime=(\d+)", meta["config"]["engine"])
    q = e3_report.quality_for("subq", int(m.group(1)), int(m.group(2))) if m else None
    if q is None:
        return None
    d = df[df["warmup"] == 0]
    rec = q["tolerant"][d["query_idx"].to_numpy()]
    shed = d["shed"].to_numpy() == 1 if "shed" in d else np.zeros(len(d), bool)
    served = ~shed & (d["dropped"].to_numpy() == 0)
    credit = np.where(served, rec, 0.0)  # an unserved sub-query returned nothing
    return {
        "recall50_admitted": float(credit[~shed].mean()) if (~shed).any() else math.nan,
        "recall50_zero_for_shed": float(credit.mean()),
        "robustness09_admitted": float((credit[~shed] >= 0.9).mean()) if (~shed).any() else math.nan,
        "served": int(served.sum()), "shed": int(shed.sum()), "dropped": int((d["dropped"] == 1).sum()),
    }


def cmd_analyze(args) -> None:
    base, runs, points = dirs(args.smoke)
    points.mkdir(parents=True, exist_ok=True)
    deadlines = json.loads((base / "deadlines.json").read_text())
    os.chdir(ROOT)  # the summaries name their CSVs relative to the repository
    for name, paths in discover(runs).items():
        if args.only and not re.search(args.only, name):
            continue
        out = points / f"{name}.json"
        if out.exists() and out.stat().st_mtime > max(p.stat().st_mtime for p in paths) and not args.force:
            continue
        loaded = [al.load_run(p) for p in paths]
        meta, df = al.pool_runs(loaded) if len(loaded) > 1 else loaded[0]
        cell = NAME.fullmatch(paths[0].stem).group(1)
        d = deadlines[cell]
        # The cell's two deadlines as SLOs, so that a FIFO point reports the
        # share of rounds within each (its goodput at that deadline).
        res = al.analyze(meta, df, n_boot=args.boot, seed=0, bootstrap="block", block_secs=1.0, slo_ms=(d["2"], d["4"]))
        res["quality"] = quality_views(meta, df)
        res.update(point=name, runs=[p.stem for p in paths], cell=cell, deadlines_ms={"2": d["2"], "4": d["4"]},
                   git_runs=sorted({m.get("git") for m, _ in loaded}))
        out.write_text(json.dumps(al.public(res), indent=1) + "\n")
        m = res["metrics_ns"]
        shed = f", shed {m['shed_rate']['value'] * 100:.1f}%" if "shed_rate" in m else ""
        print(f"{name}: {res['n_rounds']} rounds, round p50 {m['round_p50']['value'] / 1e6:.2f} p95 "
              f"{m['round_p95']['value'] / 1e6:.2f} p99 {m['round_p99']['value'] / 1e6:.2f} ms{shed}", flush=True)


# --------------------------------------------------------------------------- tables


def ms(x: float, nd: int = 1) -> str:
    return "–" if x is None or math.isnan(x) else f"{x / 1e6:.{nd}f}"


def val(pt: dict, k: str, nd: int = 1) -> str:
    return ms(pt["metrics_ns"][k]["value"], nd)


def val_ci(pt: dict, k: str, nd: int = 1) -> str:
    m = pt["metrics_ns"][k]
    return f"{ms(m['value'], nd)} [{ms(m['ci_lo'], nd)}–{ms(m['ci_hi'], nd)}]"


def pct_ci(pt: dict, k: str) -> str:
    m = pt["metrics_ns"].get(k)
    return "0" if m is None else f"{m['value'] * 100:.1f}% [{m['ci_lo'] * 100:.1f}–{m['ci_hi'] * 100:.1f}]"


def seed_deltas(pt: dict, ref: dict, k: str) -> list[float]:
    """policy(seed) / reference(seed) − 1, for the seeds both have."""
    a = {r["run"]: r[k] for r in ref["per_run"]}
    return [r[k] / a[r["run"]] - 1 for r in pt["per_run"] if r["run"] in a and a[r["run"]] > 0]


def delta_cell(pt: dict, ref: dict, k: str) -> str:
    d = seed_deltas(pt, ref, k)
    if not d:
        return "–"
    pooled = pt["metrics_ns"][k]["value"] / ref["metrics_ns"][k]["value"] - 1
    return f"{pooled * 100:+.0f}% (seeds: {np.median(d) * 100:+.0f}%, {min(d) * 100:+.0f} to {max(d) * 100:+.0f})"


def aa_floor(pts: dict, cell: str, rho: str, k: str) -> tuple[float | None, str]:
    """Largest per-seed |A/A delta| for this cell and load, or of the nearest
    cell that has an A/A pair (same source, then same width)."""
    m = re.fullmatch(r"subq-(\w+)_w(\w+)", cell)
    src, w = m.groups()
    for c in (cell, f"subq-{src}_w8", f"subq-trecrag_w{w}", "subq-trecrag_w8"):
        a, b = pts.get(f"{c}_r{rho}_fifo"), pts.get(f"{c}_r{rho}_fifo@b")
        if a and b:
            d = seed_deltas(b, a, k)
            if d:
                return max(abs(x) for x in d), c
    return None, ""


def verdict(pts: dict, pt: dict, ref: dict, cell: str, rho: str, k: str, floor_of=None) -> str:
    """The judging rule of T1, T4 and T2's A/B: `floor_of` is the report's own
    A/A-floor lookup (this module's `aa_floor` by default)."""
    d = seed_deltas(pt, ref, k)
    floor, _ = (floor_of or aa_floor)(pts, cell, rho, k)
    if not d or floor is None:
        return "n/a"
    if len(d) < 3:
        return f"n/a ({len(d)} seed{'s' if len(d) > 1 else ''})"
    med = float(np.median(d))
    agree = sum(1 for x in d if x * med > 0)
    if abs(med) > floor and agree >= math.ceil(0.8 * len(d)):
        return "**lower**" if med < 0 else "**higher**"
    return "within A/A"


def quality_cell(pt: dict) -> str:
    q = pt.get("quality")
    if not q:
        return "–"
    if q["shed"] == 0:
        return f"{q['recall50_admitted']:.3f}"
    return f"{q['recall50_admitted']:.3f} / {q['recall50_zero_for_shed']:.3f}"


def goodput(pt: dict, d_ms: float) -> tuple[float, float]:
    """(rounds within d_ms per second, share of offered rounds within it)."""
    m = pt["metrics_ns"]
    pol = pt["policy"]
    if pol["deadline_ns"] is not None and abs(pol["deadline_ns"] / 1e6 - d_ms) < 1e-6 and "goodput_rps" in m:
        return m["goodput_rps"]["value"], m["deadline_ok_offered"]["value"]
    share = m[f"slo_{d_ms:g}ms"]["value"] * (1 - m.get("shed_rate", {"value": 0.0})["value"])
    return share * pt["offered_rounds_per_sec"], share


def cmd_tables(args) -> None:
    base, _, points = dirs(args.smoke)
    pts = {p.stem: json.loads(p.read_text()) for p in sorted(points.glob("*.json"))}
    if not pts:
        sys.exit(f"no analysed points in {points} (run `t1_report.py analyze` first)")
    sat = json.loads((base / "saturation.json").read_text())
    deadlines = json.loads((base / "deadlines.json").read_text())
    cells = sorted({p["cell"] for p in pts.values()}, key=lambda c: (c.split("_w")[1], c))
    rhos = sorted({NAME.fullmatch(r).group(4) for p in pts.values() for r in p["runs"]}, key=float)
    any_pt = next(iter(pts.values()))
    L = []
    if args.smoke:
        state = json.loads((base / "machine_state.json").read_text())
        L += ["# T1 SMOKE RUN: NOT A RESULT", "",
              f"Machine state: `{json.dumps(state['state'])}`. One seed, a few hundred rounds per point, taken to "
              "exercise the code path end to end. Do not quote any number below.", ""]
    L += [f"# T1: round-aware scheduling and admission control ({'smoke' if args.smoke else machine_guard.platform_label()})", "",
          f"- engine `{any_pt['engine']}`, c = {any_pt['workers']}, burst; saturation {sat['qps']:.0f} QPS "
          f"(median of {len(sat['passes_qps'])} passes, mean service {sat['mean_service_us'] / 1e3:.2f} ms); "
          f"git {sorted({g for p in pts.values() for g in p['git_runs']})}",
          "- every policy of a (cell, ρ) is offered the same sub-query rate, ρ × saturation, with the same arrival seeds",
          "- times in ms; [·] = 95% block-bootstrap interval (1 s blocks); latencies are of admitted rounds", "",
          "## Deadlines (frozen by the calibration run: FIFO, ρ = 0.5)", "",
          "| cell | round p50 at ρ 0.5 | D = 2× | D = 4× |", "|---|---:|---:|---:|"]
    for c in cells:
        d = deadlines[c]
        L.append(f"| {c} | {d['round_p50_ms_rho0.5']:.2f} | {d['2']:.2f} | {d['4']:.2f} |")

    L += ["", "## Queue discipline: fifo vs round-srpt vs edf (no admission control)", "",
          "| cell | ρ (utilisation) | policy | rounds | service p50 | query p99 | round p50 | round p95 [CI] | round p99 [CI] | "
          "Δ p95 vs fifo: pooled (per seed: median, range) | Δ p99 vs fifo | A/A floor p95 / p99 (largest per-seed) | "
          "verdict p95 / p99 | measured ÷ simulated p50 / p95 / p99 | shed rate | recall@50 |",
          "|---|---|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---:|---:|"]
    for c in cells:
        for rho in rhos:
            ref = pts.get(f"{c}_r{rho}_fifo")
            if not ref:
                continue
            f95, _ = aa_floor(pts, c, rho, "round_p95")
            f99, src = aa_floor(pts, c, rho, "round_p99")
            floor = "–" if f95 is None else f"{f95 * 100:.0f}% / {f99 * 100:.0f}%" + ("" if src == c else f" (from {src})")
            for pol in ("fifo", "fifo@b", "srpt", "edf"):
                pt = pts.get(f"{c}_r{rho}_{pol}")
                if not pt:
                    continue
                m = pt["metrics_ns"]
                is_ref = pol == "fifo"
                L.append(
                    f"| {c} | {rho} ({pt['utilisation']:.2f}) | {'fifo (A/A copy)' if pol == 'fifo@b' else pt['policy']['label']} | "
                    f"{pt['n_rounds']} | {ms(pt['components_ns']['service_p50'])} | {val(pt, 'query_p99')} | {val(pt, 'round_p50')} | "
                    f"{val_ci(pt, 'round_p95')} | {val_ci(pt, 'round_p99')} | "
                    f"{'' if is_ref else delta_cell(pt, ref, 'round_p95')} | {'' if is_ref else delta_cell(pt, ref, 'round_p99')} | "
                    f"{floor} | "
                    + ("" if is_ref or pol == "fifo@b" else
                       f"{verdict(pts, pt, ref, c, rho, 'round_p95')} / {verdict(pts, pt, ref, c, rho, 'round_p99')}")
                    + f" | {m['ratio_round_p50']['value']:.2f} / {m['ratio_round_p95']['value']:.2f} / "
                    f"{m['ratio_round_p99']['value']:.2f} | {pct_ci(pt, 'shed_rate')} | {quality_cell(pt)} |")

    mixed = [c for c in cells if c.endswith("_wmix")]
    if mixed:
        L += ["", "### Mixed widths, by width (round p50 / p95 / p99)", "",
              "| cell | ρ | policy | w = 4 | w = 8 |", "|---|---|---|---|---|"]
        for c in mixed:
            for rho in rhos:
                for pol in ("fifo", "srpt", "edf"):
                    pt = pts.get(f"{c}_r{rho}_{pol}")
                    if pt:
                        bw = {b["width"]: b for b in pt["by_width"]}
                        cellw = lambda w: " / ".join(ms(bw[w][f"round_p{p}"]) for p in (50, 95, 99)) if w in bw else "–"  # noqa: E731
                        L.append(f"| {c} | {rho} | {pt['policy']['label']} | {cellw(4)} | {cellw(8)} |")

    L += ["", "## Admission control: fifo vs fifo + shed-round", "",
          "Goodput = rounds completed within D per second; for the FIFO rows it is computed at the deadline of the "
          "shedding row it is compared with. recall@50: admitted rounds / shed rounds counted as zero.", "",
          "| cell | ρ | policy | D (ms) | **shed rate [CI]** | admitted rounds | round p50 | round p95 [CI] | round p99 [CI] | query p99 | "
          "Δ p95 vs fifo: pooled (per seed) | Δ p99 vs fifo | A/A floor p95 / p99 | verdict p95 / p99 | "
          "goodput (rounds/s) | fifo goodput at D | share of offered rounds within D: policy / fifo | "
          "measured ÷ simulated p50 / p95 / p99 | recall@50 admitted / zero-for-shed |",
          "|---|---|---|---:|---|---:|---:|---|---|---:|---|---|---|---|---:|---:|---|---|---|"]
    for c in cells:
        for rho in rhos:
            ref = pts.get(f"{c}_r{rho}_fifo")
            if not ref:
                continue
            f95, _ = aa_floor(pts, c, rho, "round_p95")
            f99, src = aa_floor(pts, c, rho, "round_p99")
            floor = "–" if f95 is None else f"{f95 * 100:.0f}% / {f99 * 100:.0f}%" + ("" if src == c else f" (from {src})")
            L.append(f"| {c} | {rho} | fifo | – | 0 | {ref['n_rounds']} | {val(ref, 'round_p50')} | {val_ci(ref, 'round_p95')} | "
                     f"{val_ci(ref, 'round_p99')} | {val(ref, 'query_p99')} | | | {floor} | | | | | "
                     f"{ref['metrics_ns']['ratio_round_p50']['value']:.2f} / {ref['metrics_ns']['ratio_round_p95']['value']:.2f} / "
                     f"{ref['metrics_ns']['ratio_round_p99']['value']:.2f} | {quality_cell(ref)} |")
            for pol in ("shed2", "shed4"):
                pt = pts.get(f"{c}_r{rho}_{pol}")
                if not pt:
                    continue
                m = pt["metrics_ns"]
                d_ms = pt["policy"]["deadline_ns"] / 1e6
                g, share = goodput(pt, d_ms)
                gf, share_f = goodput(ref, d_ms)
                L.append(
                    f"| {c} | {rho} | {POLICY_LABEL[pol]} | {d_ms:.1f} | **{pct_ci(pt, 'shed_rate')}** | {pt['n_rounds']} | "
                    f"{val(pt, 'round_p50')} | {val_ci(pt, 'round_p95')} | {val_ci(pt, 'round_p99')} | {val(pt, 'query_p99')} | "
                    f"{delta_cell(pt, ref, 'round_p95')} | {delta_cell(pt, ref, 'round_p99')} | {floor} | "
                    f"{verdict(pts, pt, ref, c, rho, 'round_p95')} / {verdict(pts, pt, ref, c, rho, 'round_p99')} | "
                    f"{g:.1f} | {gf:.1f} | {share * 100:.1f}% / {share_f * 100:.1f}% | "
                    f"{m['ratio_round_p50']['value']:.2f} / {m['ratio_round_p95']['value']:.2f} / {m['ratio_round_p99']['value']:.2f} | "
                    f"{quality_cell(pt)} |")
    out = base / "report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


# --------------------------------------------------------------------------- what-if (no T1 run needed)


def e3_point(src: str, w: int, rho: float):
    paths = [E3_RUNS / f"subq-{src}_real_w{w}_burst_r{rho}__s{s}.json" for s in (1, 2, 3, 4, 5)]
    loaded = [al.load_run(p) for p in paths if p.exists()]
    if not loaded:
        return None
    meta, df = al.pool_runs(loaded)
    df["service"] = df["t_done_ns"] - df["t_dequeue_ns"]
    df["rid"] = df["task"] * (int(df["round_idx"].max()) + 1) + df["round_idx"]
    return meta, df


def round_lat(df, done) -> np.ndarray:
    """Latency of each measured round (warm-up rounds dropped), given `done` per row."""
    resp = np.asarray(done) - df["t_intended_ns"].to_numpy()
    d = df.assign(_r=resp)
    g = d.groupby("rid").agg(lat=("_r", "max"), warm=("warmup", "max"))
    return g.loc[g["warm"] == 0, "lat"].to_numpy()


def cmd_whatif(args) -> None:
    """Trace-driven predictions from E3's recorded FIFO runs (nprobe 256,
    provisional Mac latencies): what would each T1 policy have done to the
    same arrivals and service times? These are simulations, not measurements."""
    os.chdir(ROOT)
    rhos = (0.5, 0.7, 0.8, 0.9)
    c = 3
    out: dict = {"uniform": [], "shed": [], "mixed": []}
    L = ["# T1 what-if: trace-driven predictions from E3's recorded runs", "",
         "**Simulation, not measurement.** Each row replays the recorded release times and per-sub-query service times "
         "of E3's FIFO runs (decomposed sub-query rounds, burst, c = 3, nprobe 256, k′ 2000; five seeds pooled, "
         "≈ 10.6k rounds per point; Mac, provisional absolutes) through `analyze_load.simulate_policy`. "
         "The service times are the ones recorded under FIFO at that load; a policy that changes the load on the "
         "workers (shedding) would also change them (E3: service p50 grows ~1.5× from ρ 0.3 to 0.9), which the replay "
         "cannot show. Times in ms.", "",
         "## 1. One width per run: the three disciplines are the same queue", "",
         "Largest difference between the simulated completion times of FIFO and of each other discipline, over all "
         "sub-queries of the point (0 = identical order of service).", "",
         "| source | w | ρ | rounds | FIFO round p50 / p95 / p99 (simulated) | max abs diff, pure SRPT (ns) | aged SRPT, 10 ms (ns) | EDF (ns) |",
         "|---|---:|---:|---:|---|---:|---:|---:|"]
    cache = {}
    for src in ("trecrag", "bcp"):
        for w in (4, 8):
            for rho in rhos:
                pt = e3_point(src, w, rho)
                if pt is None:
                    continue
                meta, df = pt
                a, s, g = df["t_intended_ns"].to_numpy(), df["service"].to_numpy(), df["rid"].to_numpy()
                _, fifo, _ = al.simulate_policy(a, s, g, c, "fifo")
                cache[(src, w, rho)] = (df, a, s, g, fifo)
                diffs = [float(np.abs(al.simulate_policy(a, s, g, c, **kw)[1] - fifo).max())
                         for kw in (dict(sched="round-srpt"), dict(sched="round-srpt", age_ns=10e6),
                                    dict(sched="edf", deadline_ns=50e6))]
                lat = round_lat(df, fifo)
                p = al.pct(lat, (50, 95, 99))
                out["uniform"].append({"src": src, "w": w, "rho": rho, "rounds": len(lat), "max_abs_diff_ns": diffs})
                L.append(f"| {src} | {w} | {rho} | {len(lat)} | {ms(p[0])} / {ms(p[1])} / {ms(p[2])} | "
                         + " | ".join(f"{d:.0f}" for d in diffs) + " |")

    L += ["", "## 2. Admission control (shed-round) on the same traces", "",
          "D = 2× and 4× the cell's simulated FIFO round p50 at ρ = 0.5. The estimate starts from the saturation run's "
          "mean service time (c ÷ saturation QPS) and then follows the EWMA of the replayed services. "
          "Goodput = rounds within D per second.", "",
          "| source | w | ρ | D (ms) | FIFO p95 / p99 | **predicted shed rate** | admitted p50 / p95 / p99 | p95 change | p99 change | "
          "FIFO: rounds within D | shed-round: offered rounds within D | goodput FIFO → shed-round (rounds/s) |",
          "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|"]
    for src in ("trecrag", "bcp"):
        for w in (4, 8):
            if (src, w, 0.5) not in cache:
                continue
            df0, _, _, _, fifo0 = cache[(src, w, 0.5)]
            p50 = float(al.pct(round_lat(df0, fifo0), 50))
            for rho in rhos:
                if (src, w, rho) not in cache:
                    continue
                df, a, s, g, fifo = cache[(src, w, rho)]
                sat_qps = float((json.loads((E3_RUNS / f"subq-{src}_real_w{w}_burst_r{rho}__s1.json").read_text())
                                 ["saturation"] or {}).get("qps") or 578.0)
                lat_f = round_lat(df, fifo)
                warm = df.groupby("rid")["warmup"].max()
                span = df.loc[df["warmup"] == 0].groupby("run")["t_intended_ns"].agg(["min", "max"])
                span_s = float((span["max"] - span["min"]).sum()) / 1e9
                for mult in (2, 4):
                    D = mult * p50
                    _, done, shed = al.simulate_policy(a, s, g, c, "fifo", deadline_ns=D, admit="shed-round",
                                                       ewma0=c / sat_qps * 1e9)
                    keep = (warm == 0).to_numpy()
                    r_shed = df.assign(_s=shed).groupby("rid")["_s"].max().to_numpy()[keep]
                    # The rule as first specified (no admission into an empty queue), for the lock-out count.
                    _, _, shed0 = al.simulate_policy(a, s, g, c, "fifo", deadline_ns=D, admit="shed-round",
                                                     ewma0=c / sat_qps * 1e9, admit_into_empty=False)
                    naive = float(df.assign(_s=shed0).groupby("rid")["_s"].max().to_numpy()[keep].mean())
                    lat = round_lat(df, done)[~r_shed]
                    pf, pa = al.pct(lat_f, (50, 95, 99)), al.pct(lat, (50, 95, 99))
                    ok_f, ok_s = float((lat_f <= D).mean()), float((lat <= D).sum() / len(r_shed))
                    n = len(r_shed)
                    row = {"src": src, "w": w, "rho": rho, "mult": mult, "deadline_ms": D / 1e6, "shed_rate": float(r_shed.mean()),
                           "fifo_p95": float(pf[1]), "fifo_p99": float(pf[2]), "adm_p50": float(pa[0]), "adm_p95": float(pa[1]),
                           "adm_p99": float(pa[2]), "fifo_ok": ok_f, "shed_ok_offered": ok_s,
                           "shed_rate_without_empty_queue_rule": naive,
                           "goodput_fifo": ok_f * n / span_s, "goodput_shed": ok_s * n / span_s}
                    out["shed"].append(row)
                    L.append(f"| {src} | {w} | {rho} | {D / 1e6:.1f} | {ms(pf[1])} / {ms(pf[2])} | **{r_shed.mean() * 100:.1f}%** | "
                             f"{ms(pa[0])} / {ms(pa[1])} / {ms(pa[2])} | {(pa[1] / pf[1] - 1) * 100:+.0f}% | "
                             f"{(pa[2] / pf[2] - 1) * 100:+.0f}% | {ok_f * 100:.1f}% | {ok_s * 100:.1f}% | "
                             f"{row['goodput_fifo']:.1f} → {row['goodput_shed']:.1f} |")

    locked = [r for r in out["shed"] if r["shed_rate_without_empty_queue_rule"] > 0.99]
    L += ["", f"**Lock-out without the empty-queue rule.** With the rule as first specified (shed whenever the estimate "
          f"exceeds D, even into an empty queue), {len(locked)} of these {len(out['shed'])} rows shed more than 99% of "
          "their rounds: "
          + ", ".join(f"{r['src']} w{r['w']} ρ {r['rho']} D {r['mult']}×" for r in locked)
          + ". The average only moves when a query is served, so once a stall "
          "lifts it past D × c ÷ w nothing is admitted and nothing can bring it down. The table above uses the fixed rule."]
    L += ["", "## 3. Mixed widths (model): where round-SRPT is not FIFO", "",
          "A queueing model, one step further from the data: Poisson round arrivals, widths 4 and 8 alternating, "
          "at the sub-query rate of the E3 trecrag w = 8 run of that ρ, with service times drawn (i.i.d., so without "
          "the stalls' time structure) from that run's recorded ones. 40k rounds per row. `age` is the SRPT ageing "
          "step per unserved sub-query; age 0 is FIFO, `inf` is pure SRPT.", "",
          "| ρ | discipline | all rounds p50 / p95 / p99 | w = 4: p50 / p95 / p99 | w = 8: p50 / p95 / p99 | worst round |",
          "|---:|---|---|---|---|---:|"]
    rng = np.random.default_rng(7)
    n_rounds = 40_000
    for rho in rhos:
        if ("trecrag", 8, rho) not in cache:
            continue
        df, a, s, _, _ = cache[("trecrag", 8, rho)]
        m = (df["warmup"] == 0).to_numpy()
        span = df.loc[m].groupby("run")["t_intended_ns"].agg(["min", "max"])
        q_rate = m.sum() / float((span["max"] - span["min"]).sum())  # sub-queries per ns
        widths = np.where(np.arange(n_rounds) % 2 == 0, 4, 8)
        rel = np.repeat(np.cumsum(rng.exponential(6 / q_rate, n_rounds)), widths)
        grp = np.repeat(np.arange(n_rounds), widths)
        svc = rng.choice(s[m], len(grp))
        first = np.cumsum(widths) - widths
        for label, kw in (("fifo", dict(sched="fifo")), ("round-srpt, age 3 ms", dict(sched="round-srpt", age_ns=3e6)),
                          ("round-srpt, age 10 ms (default)", dict(sched="round-srpt", age_ns=10e6)),
                          ("round-srpt, age 30 ms", dict(sched="round-srpt", age_ns=30e6)),
                          ("round-srpt, pure", dict(sched="round-srpt")), ("edf", dict(sched="edf", deadline_ns=50e6))):
            _, done, _ = al.simulate_policy(rel, svc, grp, c, **kw)
            lat = np.maximum.reduceat(done - rel, first)
            cells = [" / ".join(ms(x) for x in al.pct(v, (50, 95, 99))) for v in (lat, lat[widths == 4], lat[widths == 8])]
            out["mixed"].append({"rho": rho, "discipline": label,
                                 **{f"p{p}": float(x) for p, x in zip((50, 95, 99), al.pct(lat, (50, 95, 99)))},
                                 "w4_p95": float(al.pct(lat[widths == 4], 95)), "w8_p95": float(al.pct(lat[widths == 8], 95)),
                                 "w8_p99": float(al.pct(lat[widths == 8], 99)), "max": float(lat.max())})
            L.append(f"| {rho} | {label} | {cells[0]} | {cells[1]} | {cells[2]} | {ms(lat.max())} |")
    base = ROOT / "results/t1"
    base.mkdir(parents=True, exist_ok=True)
    (base / "whatif.md").write_text("\n".join(L) + "\n")
    (base / "whatif.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {base / 'whatif.md'} and whatif.json")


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
    sub.add_parser("whatif")
    args = ap.parse_args()
    {"analyze": cmd_analyze, "tables": cmd_tables, "whatif": cmd_whatif}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
