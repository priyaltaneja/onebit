# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""P3 driver: does admission control fix the single-search tail?

    uv run scripts/p3_runs.py sat      # closed-loop saturation (3 passes x 10 s), median frozen
    uv run scripts/p3_runs.py calib    # FIFO at rho 0.5, one run -> deadlines 2x, 2.5x, 3x its p50
    uv run scripts/p3_runs.py grid     # rho x policy x seed, policies rotated by seed; resumable
    uv run scripts/p3_runs.py report [--boot N]   # results/p3/report.md + results/p3/points.json
    uv run scripts/p3_runs.py all      # sat, calib, grid, report
    uv run scripts/p3_runs.py smoke [N]   # the same code path, N searches per run [300] (never a result)
    uv run scripts/p3_runs.py list     # print the commands without running anything (also: --dry-run)
    uv run scripts/p3_runs.py eta [SAT_QPS]

On the EPYC (docs/results/p2.md), single searches under FIFO (open loop,
w = 1, base index at nprobe 220, k' 2000, c = 3 workers) have query
p99.9 / p50 = 2.53 at rho 0.5 but 3.66 at 0.7 and 5.71 at 0.9. The goals:
**p99.9 / p50 <= 3 and p99 / p50 <= 2**. Fix C of T4 (the balanced split)
cannot help a round of one; this measures the other route, admission
control: `load --admit shed-round` refuses a search at arrival when the
queue ahead of it, at the recent service time, would carry it past a
deadline (src/loadgen.rs, `shed_decision`). Refused searches get an
immediate "busy" (the caller can retry elsewhere); the accepted ones are
served to completion (`--serve-late`: no drop at dequeue).

Policies: fifo (no admission) and shed@2x, shed@2.5x, shed@3x, the deadline
being that multiple of the FIFO rho-0.5 p50 response time measured once by
`calib` (its own seed) and frozen in results/p3/deadlines.json. The shed
runs start their service estimate at the saturation run's mean service time.

Grid: rho 0.5, 0.7, 0.9 (fractions of the saturation measured by `sat`,
frozen in results/p3/saturation.json) x the four policies x seeds 1-5,
16,800 measured searches per run (as T2's w = 1 cell: 84,000 per point).
Within a (seed, rho) the four policies run back to back, their order rotated
by seed. Every policy at a given (seed, rho) gets the same arrival schedule.

Report, per (rho, policy), the five seeds pooled (scripts/analyze_load.py:
block bootstrap over 1-second blocks): share of searches refused; response
time (intended arrival to done = wait + service) of the ACCEPTED searches:
p50, p99, p99.9 [95% CI], p99/p50 and p99.9/p50 [CI from the same
resamples]; and the same two ratios against a fixed "typical" time, the
pooled FIFO rho-0.5 p50 (admission lowers the accepted p50, which flatters a
ratio to its own p50).

Layout: results/p3/runs/single_r<rho>_<policy>__s<seed>.json, records in
results/raw/p3/. Linux: every `load` gets `--pin BASE` (ONEBIT_PIN_BASE):
workers on BASE..BASE+2, generator on BASE+3. Timed phases refuse to start
unless scripts/machine_guard.py passes; `smoke` runs anywhere with
ONEBIT_ALLOW_DIRTY_MACHINE=1 and writes under results/p3/smoke/.

The fan-out stand-in of P3 (113 shard searches per question) is a separate
binary, target/release/fanout (src/bin/fanout.rs); scripts/cloud/run_all.sh
p3 runs it after this grid.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_runs  # noqa: E402  (machine_note: stray-process check and machine log)
import t1_runs  # noqa: E402  (run: one guarded load run, resumable)
import t2_runs  # noqa: E402  (engine_args, n_tasks, W1_QUERIES: the w = 1 cell of T2)
from machine_guard import require_clean_machine  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOAD = t2_runs.LOAD
ARM = "base"  # data/index/msmarco_n2200_s1.2_b6, nprobe 220
INDEX = t2_runs.ARMS[ARM][0]
RHOS = (0.5, 0.7, 0.9)
SEEDS = (1, 2, 3, 4, 5)
SEARCHES = t2_runs.W1_QUERIES  # 16,800 measured searches per run
CALIB_SEED = 101
POLICIES = ("fifo", "shed2", "shed2.5", "shed3")
MULT = {"shed2": 2.0, "shed2.5": 2.5, "shed3": 3.0}
GOALS = {"p99": 2.0, "p99.9": 3.0}  # ratio to p50 at or below
NAME = re.compile(r"single_r([\d.]+)_(fifo|shed[\d.]+)__s(\d+)")


class Dirs:
    def __init__(self, base: Path, raw: Path):
        self.base, self.runs, self.raw = base, base / "runs", raw
        self.sat, self.deadlines = base / "saturation.json", base / "deadlines.json"


FULL = Dirs(ROOT / "results/p3", ROOT / "results/raw/p3")
SMOKE = Dirs(ROOT / "results/p3/smoke", ROOT / "results/raw/p3/smoke")


def run_name(rho: float, policy: str, seed: int) -> str:
    return f"single_r{rho}_{policy}__s{seed}"


def policy_args(policy: str, deadlines: dict, service_est_ms: float) -> list[str]:
    if policy == "fifo":
        return []
    return ["--admit", "shed-round", "--deadline-ms", f"{deadlines[f'{MULT[policy]:g}']:.3f}", "--serve-late",
            "--service-est-ms", f"{service_est_ms:.3f}"]


def load_cmd(d: Dirs, name: str, rho: float, seed: int, sat: float, searches: int, extra: list[str]) -> list[str]:
    # Single searches: a task is one round of one. `load` derives the summary
    # path with Path::with_extension, which would cut "…_r0.5_fifo__s1" at
    # its last dot: pass the full file name.
    return [str(LOAD.relative_to(ROOT)), *t2_runs.engine_args(ARM), "--mode", "burst", "--width", "1", "--rounds", "1",
            "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", str(t2_runs.n_tasks(searches, rho, sat, 1)),
            "--warmup-secs", "1", "--seed", str(seed), *extra,
            "--out", str((d.runs / f"{name}.json").relative_to(ROOT)),
            "--csv", str((d.raw / f"{name}.csv").relative_to(ROOT))]


def check_inputs() -> None:
    if not (ROOT / INDEX / "manifest.json").exists():
        sys.exit(f"p3_runs: no index at {INDEX}")
    if not LOAD.exists():
        sys.exit("p3_runs: no target/release/load (cargo build --release)")


def warm_index() -> None:
    """Read the index and the queries once, so that they are in the page cache
    before anything is timed (the runs map the index with --no-verify)."""
    t0, n = time.monotonic(), 0
    for path in [*sorted((ROOT / INDEX).iterdir()), ROOT / t2_runs.QUERIES[0]]:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                n += len(chunk)
    print(f"index and queries read into the page cache: {n / 1e9:.2f} GB in {time.monotonic() - t0:.1f} s", flush=True)


# --------------------------------------------------------------------------- phases


def phase_sat(d: Dirs, secs: float = 10, passes: int = 3) -> None:
    if d.sat.exists():
        return
    check_inputs()
    e3_runs.machine_note("p3 sat")
    warm_index()
    d.runs.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in range(passes):
        out = d.runs / f"sat__p{p}.json"
        if not out.exists():
            subprocess.run([str(LOAD), *t2_runs.engine_args(ARM), "--saturate", "--sat-secs", str(secs),
                            "--out", str(out.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        runs.append(json.loads(out.read_text()))
        s = runs[-1]["saturation"]
        print(f"sat pass {p}: {s['qps']:.0f} QPS, service {s['mean_service_us']:.0f} us", flush=True)
    qps = [r["saturation"]["qps"] for r in runs]
    res = {
        "passes_qps": qps, "passes_spread": max(qps) / min(qps) - 1, "qps": statistics.median(qps),
        "mean_service_us": statistics.median(r["saturation"]["mean_service_us"] for r in runs),
        "config": {"index": INDEX, "nprobe": t2_runs.ARMS[ARM][1], "kprime": t2_runs.KPRIME, "workers": t2_runs.WORKERS,
                   "sat_secs": secs, "pin": e3_runs.machine_guard.pin_args()},
        "git": runs[0].get("git"),
    }
    if passes > 1 and res["passes_spread"] > 0.15:
        # rho for the whole grid hangs on this number: do not freeze a shaky one.
        sys.exit(f"saturation passes disagree by more than 15% ({qps}): the machine is not steady; "
                 f"remove {d.runs.relative_to(ROOT)}/sat__p*.json and repeat `sat`")
    d.sat.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saturation: {res['qps']:.1f} QPS (median of {passes}), service {res['mean_service_us']:.0f} us", flush=True)


def sat_of(d: Dirs) -> tuple[float, float]:
    s = json.loads(d.sat.read_text())
    return s["qps"], s["mean_service_us"] / 1e3


def phase_calib(d: Dirs, searches: int = SEARCHES) -> None:
    """p50 response time of single searches under FIFO at rho 0.5 -> the deadlines. Frozen once written."""
    if d.deadlines.exists():
        return
    import analyze_load as al  # numpy / pandas only here

    check_inputs()
    e3_runs.machine_note("p3 calib")
    sat, _ = sat_of(d)
    name = f"calib_{run_name(0.5, 'fifo', CALIB_SEED)}"
    t1_runs.run(d, name, load_cmd(d, name, 0.5, CALIB_SEED, sat, searches, []))
    os.chdir(ROOT)  # the summary names its CSV relative to the repository
    meta, df = al.load_run(d.runs / f"{name}.json")
    res = al.analyze(meta, df, n_boot=10)
    p50 = res["metrics_ns"]["query_p50"]["value"] / 1e6
    out = {"p50_ms_fifo_rho0.5": p50, **{f"{m:g}": round(m * p50, 3) for m in MULT.values()},
           "searches": res["n_queries"], "run": name}
    d.deadlines.write_text(json.dumps(out, indent=1) + "\n")
    print(f"calib: FIFO rho 0.5 p50 {p50:.3f} ms -> deadlines "
          + ", ".join(f"{m:g}x = {m * p50:.3f} ms" for m in MULT.values()), flush=True)


def plan(seeds=SEEDS, rhos=RHOS, policies=POLICIES):
    """(name, rho, seed, policy) of every grid run, in execution order. The
    policy order rotates with the seed, so that a drift within a (seed, rho)
    block is not always charged to the same policy."""
    for i, seed in enumerate(seeds):
        for rho in rhos:
            k = i % len(policies)
            for pol in policies[k:] + policies[:k]:
                yield run_name(rho, pol, seed), rho, seed, pol


def grid(d: Dirs, seeds, rhos, searches: int, sat: float | None = None, service_ms: float | None = None,
         deadlines: dict | None = None):
    if sat is None:
        sat, service_ms = sat_of(d)
    if deadlines is None:
        deadlines = json.loads(d.deadlines.read_text())
    for name, rho, seed, pol in plan(seeds, rhos):
        yield name, load_cmd(d, name, rho, seed, sat, searches, policy_args(pol, deadlines, service_ms))


def phase_grid(d: Dirs, seeds=SEEDS, rhos=RHOS, searches: int = SEARCHES) -> None:
    check_inputs()
    e3_runs.machine_note("p3 grid")
    warm_index()
    for name, cmd in grid(d, seeds, rhos, searches):
        t1_runs.run(d, name, cmd)


# --------------------------------------------------------------------------- report


def _fmt(ns: float) -> str:
    return f"{ns / 1e6:.2f}"


def _ok(x: float, goal: float) -> str:
    return "yes" if x <= goal else "**no**"


def _label(p: dict) -> str:
    return "FIFO" if p["policy"] == "fifo" else f"shed @ {MULT[p['policy']]:g}× ({p['deadline_ms']:.2f} ms)"


def analyze_points(d: Dirs, n_boot: int) -> list[dict]:
    import numpy as np  # numpy / pandas only here
    import analyze_load as al

    os.chdir(ROOT)  # the summaries name their CSVs relative to the repository
    by_point: dict[tuple[float, str], list[Path]] = {}
    for p in sorted(d.runs.glob("single_r*.json")):
        m = NAME.fullmatch(p.stem)
        if m:
            by_point.setdefault((float(m.group(1)), m.group(2)), []).append(p)
    points = []
    for (rho, pol), paths in sorted(by_point.items(), key=lambda kv: (kv[0][0], POLICIES.index(kv[0][1]))):
        loaded = [al.load_run(p) for p in paths]
        meta, df = al.pool_runs(loaded) if len(loaded) > 1 else loaded[0]
        res = al.analyze(meta, df, n_boot=n_boot, seed=0, bootstrap="block", block_secs=1.0)
        mt, reps = res["metrics_ns"], res["_reps"]

        def m(k: str) -> dict:
            return {"value": mt[k]["value"], "ci_lo": mt[k]["ci_lo"], "ci_hi": mt[k]["ci_hi"]}

        def ratio(k: str) -> dict:
            r = reps[f"query_{k}"] / reps["query_p50"]
            lo, hi = np.nanpercentile(r, [2.5, 97.5])
            return {"value": mt[f"query_{k}"]["value"] / mt["query_p50"]["value"], "ci_lo": float(lo), "ci_hi": float(hi)}

        per_seed = [{"run": paths[r["run"]].stem, "query_p50": r["query_p50"], "query_p99": r["query_p99"],
                     "query_p99.9": r["query_p99.9"], "shed_rate": r.get("shed_rate", 0.0)} for r in res["per_run"]]
        points.append({
            "rho": rho, "policy": pol, "runs": [p.stem for p in paths], "seeds": res["pooled_seeds"] or [res["seed"]],
            "deadline_ms": res["policy"]["deadline_ns"] / 1e6 if res["policy"]["deadline_ns"] else None,
            "offered": res["n_rounds_offered"], "accepted": res["n_rounds"],
            "refused": m("shed_rate") if "shed_rate" in mt else {"value": 0.0, "ci_lo": 0.0, "ci_hi": 0.0},
            "utilisation": res["utilisation"],
            "p50_ns": m("query_p50"), "p99_ns": m("query_p99"), "p99.9_ns": m("query_p99.9"),
            "p99_over_p50": ratio("p99"), "p99.9_over_p50": ratio("p99.9"),
            "per_seed": per_seed, "n_blocks": res["n_blocks"], "n_boot": n_boot,
            "git": sorted({mm.get("git") for mm, _ in loaded}),
            "placement_ok": all(mm.get("placement_ok") for mm, _ in loaded),
            "machine": loaded[0][0].get("machine"),
        })
        print(f"r{rho} {pol}: {len(paths)} run(s), refused {points[-1]['refused']['value'] * 100:.2f}%, p50 "
              f"{_fmt(mt['query_p50']['value'])} p99 {_fmt(mt['query_p99']['value'])} p99.9 "
              f"{_fmt(mt['query_p99.9']['value'])} ms", flush=True)
    # The fixed "typical": pooled FIFO p50 at rho 0.5.
    ref = next((p for p in points if p["rho"] == 0.5 and p["policy"] == "fifo"), None)
    for p in points:
        if ref:
            t = ref["p50_ns"]["value"]
            p["typical_p50_ns"] = t
            p["p99_over_typical"] = p["p99_ns"]["value"] / t
            p["p99.9_over_typical"] = {k: p["p99.9_ns"][k] / t for k in ("value", "ci_lo", "ci_hi")}
    return points


def phase_report(d: Dirs, n_boot: int = 1000, smoke: bool = False) -> None:
    import machine_guard

    points = analyze_points(d, n_boot)
    if not points:
        sys.exit(f"p3_runs: no runs in {d.runs.relative_to(ROOT)}")
    (d.base / "points.json").write_text(json.dumps(points, indent=1) + "\n")
    sat = json.loads(d.sat.read_text())
    dl = json.loads(d.deadlines.read_text()) if d.deadlines.exists() else {}
    n_seeds = max(len(p["runs"]) for p in points)
    linux = (points[0].get("machine") or {}).get("os") == "linux"
    dl_text = ", ".join(f"shed@{k}x = {v:.3f} ms" for k, v in dl.items() if re.fullmatch(r"[\d.]+", k))
    L = []
    if smoke:
        L += ["# P3 SMOKE RUN: NOT A RESULT", "", "Short runs that exercise the code path. Do not quote any number below.", ""]
    L += [f"# P3: admission control and the single-search tail ({'smoke' if smoke else machine_guard.platform_label()})", "",
          f"- Single searches (open loop, Poisson, w = 1), `{INDEX}`, nprobe {t2_runs.ARMS[ARM][1]}, k′ {t2_runs.KPRIME}, "
          f"c = {t2_runs.WORKERS} workers. Saturation {sat['qps']:.0f} QPS (median of {len(sat['passes_qps'])} passes, "
          f"mean service {sat['mean_service_us'] / 1e3:.3f} ms); ρ is a fraction of it.",
          f"- Deadlines: {dl_text} "
          f"(multiples of the FIFO ρ 0.5 p50 of the `calib` run, {dl.get('p50_ms_fifo_rho0.5', float('nan')):.3f} ms). "
          "shed = `--admit shed-round --serve-late`: a search is refused at arrival if the queue ahead of it would carry it "
          "past the deadline; accepted searches are always served.",
          f"- Up to {n_seeds} seed(s) per point, pooled ({sum(p['accepted'] for p in points) // max(1, len(points)):,} "
          "accepted searches per point on average). Response time = intended arrival to done (wait + service), of the "
          "**accepted** searches. 95% CIs: block bootstrap over 1-second blocks (scripts/analyze_load.py); the ratio CIs "
          "come from the same resamples.",
          f"- Goals: p99 ÷ p50 ≤ {GOALS['p99']:g} and p99.9 ÷ p50 ≤ {GOALS['p99.9']:g}. Admission lowers the accepted p50, "
          "so the second table divides by a fixed typical time instead: the pooled FIFO ρ 0.5 p50"
          + (f" ({_fmt(points[0].get('typical_p50_ns', float('nan')))} ms)." if points[0].get("typical_p50_ns") else " (not measured)."),
          f"- git {sorted({g for p in points for g in p['git']})}; machine {json.dumps(points[0].get('machine'))}; "
          f"every thread pinned: {all(p['placement_ok'] for p in points)}."
          + ("" if linux else " **Not Linux: p99.9 here is not a P2-grade number.**"), "",
          "## Against its own p50", "",
          "| ρ | policy | refused % [CI] | util | p50 ms | p99 ms | p99.9 ms [CI] | p99÷p50 | p99.9÷p50 [CI] | p99 goal | p99.9 goal |",
          "|---:|---|---|---:|---:|---:|---|---:|---|:---:|:---:|"]
    for p in points:
        r, q99, q999 = p["refused"], p["p99_over_p50"], p["p99.9_over_p50"]
        L.append(f"| {p['rho']:g} | {_label(p)} | {100 * r['value']:.2f} [{100 * r['ci_lo']:.2f}, {100 * r['ci_hi']:.2f}] | "
                 f"{p['utilisation']:.2f} | {_fmt(p['p50_ns']['value'])} | {_fmt(p['p99_ns']['value'])} | "
                 f"{_fmt(p['p99.9_ns']['value'])} [{_fmt(p['p99.9_ns']['ci_lo'])}, {_fmt(p['p99.9_ns']['ci_hi'])}] | "
                 f"{q99['value']:.2f} | {q999['value']:.2f} [{q999['ci_lo']:.2f}, {q999['ci_hi']:.2f}] | "
                 f"{_ok(q99['value'], GOALS['p99'])} | {_ok(q999['value'], GOALS['p99.9'])} |")
    if points[0].get("typical_p50_ns"):
        L += ["", "## Against the fixed typical (FIFO ρ 0.5 p50)", "",
              "| ρ | policy | refused % | p99 ÷ typical | p99.9 ÷ typical [CI] | p99 goal | p99.9 goal | per-seed p99.9 ÷ typical (min–max) |",
              "|---:|---|---:|---:|---|:---:|:---:|---|"]
        for p in points:
            t = p["p99.9_over_typical"]
            ps = [s["query_p99.9"] / p["typical_p50_ns"] for s in p["per_seed"]]
            L.append(f"| {p['rho']:g} | {_label(p)} | {100 * p['refused']['value']:.2f} | {p['p99_over_typical']:.2f} | "
                     f"{t['value']:.2f} [{t['ci_lo']:.2f}, {t['ci_hi']:.2f}] | {_ok(p['p99_over_typical'], GOALS['p99'])} | "
                     f"{_ok(t['value'], GOALS['p99.9'])} | {min(ps):.2f}–{max(ps):.2f} |")
    L += ["", "A goal is met (\"yes\") on the pooled point estimate; when the CI straddles the goal, the seeds disagree "
          "and the verdict is not firm. Refusing is not free: a refused search must be retried or answered elsewhere.", ""]
    out = d.base / "report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out.relative_to(ROOT)} and {(d.base / 'points.json').relative_to(ROOT)}")


# --------------------------------------------------------------------------- smoke, list, eta


def phase_smoke(state: dict, searches: int = 300) -> None:
    d = SMOKE
    d.base.mkdir(parents=True, exist_ok=True)
    (d.base / "machine_state.json").write_text(json.dumps(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state, "dirty": bool(state.get("dirty")),
         "note": "smoke run: exercises the code path only; none of these numbers is a result"}, indent=1) + "\n")
    phase_sat(d, secs=3, passes=1)
    phase_calib(d, searches=searches)
    phase_grid(d, seeds=(1,), rhos=RHOS, searches=searches)
    phase_report(d, n_boot=50, smoke=True)


def run_seconds(rho: float, sat: float, searches: int = SEARCHES) -> float:
    return t2_runs.n_tasks(searches, rho, sat, 1) / (rho * sat) + t2_runs.RUN_OVERHEAD_S


def p3_eta(sat: float) -> tuple[int, float]:
    """(runs, seconds) of sat + calib + grid + report."""
    runs = [run_seconds(rho, sat) for _, rho, _, _ in plan()]
    return len(runs) + 1, sum(runs) + run_seconds(0.5, sat) + 3 * 12 + 12 * 20


def phase_eta(sat: float | None = None) -> None:
    if sat is None:
        sat, note = t2_runs.known_saturation()
    else:
        note = "given"
    n, s = p3_eta(sat)
    print(f"saturation {sat:.0f} QPS ({note}); {SEARCHES} measured searches per run")
    print(f"P3 grid: {n - 1} runs ({len(SEEDS)} seeds x rho {RHOS} x {len(POLICIES)} policies) + calib, "
          f"{s / 60:.0f} min with sat and report")


def phase_list() -> None:
    print("# build, then the guard-checked driver")
    print("cargo build --release")
    print("uv run scripts/p3_runs.py sat && uv run scripts/p3_runs.py calib && uv run scripts/p3_runs.py grid "
          "&& uv run scripts/p3_runs.py report")
    print(f"target/release/load {' '.join(t2_runs.engine_args(ARM))} --saturate --sat-secs 10 --out results/p3/runs/sat__p<0|1|2>")
    have = FULL.sat.exists() and FULL.deadlines.exists()
    if have:
        sat, service_ms = sat_of(FULL)
        dl = json.loads(FULL.deadlines.read_text())
    else:
        print("# saturation.json / deadlines.json not frozen yet: <SAT>, <S> and <D…> stand for them")
        sat, service_ms, dl = 0.0, 0.0, {f"{m:g}": 0.0 for m in MULT.values()}
    calib = f"calib_{run_name(0.5, 'fifo', CALIB_SEED)}"
    lines = [" ".join(load_cmd(FULL, calib, 0.5, CALIB_SEED, sat or 1.0, SEARCHES, []))]
    lines += [" ".join(cmd) for _, cmd in grid(FULL, SEEDS, RHOS, SEARCHES, sat or 1.0, service_ms, dl)]
    for line in lines:
        if not have:
            line = re.sub(r"--sat-qps \S+", "--sat-qps <SAT>", line)
            line = re.sub(r"--tasks \S+", "--tasks <n>", line)
            line = re.sub(r"--service-est-ms \S+", "--service-est-ms <S>", line)
            line = re.sub(r"--deadline-ms \S+ (.*_(shed[\d.]+)__)", r"--deadline-ms <D_\2> \1", line)
        print(line)


if __name__ == "__main__":
    argv = sys.argv[1:] or ["all"]
    if argv[0] in ("list", "--dry-run") or "--dry-run" in argv:
        phase_list()
        sys.exit(0)
    if argv[0] == "eta":
        phase_eta(float(argv[1]) if len(argv) > 1 else None)
        sys.exit(0)
    if argv[0] == "report":  # analysis only: no guard
        smoke = "--smoke" in argv
        boot = int(argv[argv.index("--boot") + 1]) if "--boot" in argv else 1000
        phase_report(SMOKE if smoke else FULL, n_boot=boot, smoke=smoke)
        sys.exit(0)
    state = require_clean_machine()
    if argv[0] == "smoke":
        e3_runs.MACHINE_LOG = SMOKE.base / "machine.log"
        phase_smoke(state, int(argv[1]) if len(argv) > 1 else 300)
        sys.exit(0)
    if state.get("dirty"):
        sys.exit("p3_runs: the machine guard was overridden; only `smoke` may run on a dirty machine")
    which = ["sat", "calib", "grid", "report"] if argv == ["all"] else argv
    e3_runs.MACHINE_LOG = FULL.base / "machine.log"
    for name in which:
        if name not in ("sat", "calib", "grid", "report"):
            sys.exit(f"p3_runs: unknown phase '{name}' (sat, calib, grid, report, all, smoke, list, eta)")
        {"sat": phase_sat, "calib": phase_calib, "grid": phase_grid, "report": phase_report}[name](FULL)
