# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T2 latency A/B driver: boundary replication under load, at equal offered QPS.

    uv run scripts/t2_runs.py quality  # offline recall of both arms (subq and dev queries); not timed
    uv run scripts/t2_runs.py sat      # closed-loop saturation of both arms, passes interleaved
    uv run scripts/t2_runs.py grid     # both arms at every point, interleaved within each seed
    uv run scripts/t2_runs.py all      # quality, sat, grid
    uv run scripts/t2_runs.py smoke    # a short pass over the same code path (never a result)
    uv run scripts/t2_runs.py list     # print the commands of the grid without running anything
    uv run scripts/t2_runs.py eta [SAT_QPS]   # how long the grid will take

PLAN §5, T2's second exit: "round p95 ↓ at equal QPS". T2 measured recall and
work only (docs/results/t2.md): replication reaches recall@50 0.95 with 9% fewer
probes and +0.4% codes, so the prediction is **no difference beyond the A/A
spread**. This is the run that checks it.

Arms (coded engine, k' 2000, c = 3 workers, burst mode, FIFO, no admission):

    base     data/index/msmarco_n2200_s1.2_b6            nprobe 220   no replication: the corrected 0.95 line
    base@b   the same again, same seed and schedule: the A/A pair (key cells)
    t2       data/index/msmarco_n2200_s1.2_b6_r0.10_soar nprobe 200   beta 0.10, SOAR second list: the best T2
                                                         configuration inside the 45 B budget, at its
                                                         matched-recall nprobe (dev recall@50 0.9503 vs
                                                         0.9502; results/t2/cheapest.json)

ONEBIT_T2_INDEX and ONEBIT_T2_NPROBE replace the T2 arm's index directory and
nprobe (e.g. the beta 0.15 SOAR index at nprobe 192); the run names do not
change, so use a clean results/t2ab for another pair.

Cells (one tasks file each; a task is one round, tasks are cycled as in E3):

    trecrag / bcp  x  w = 4, 8     the decomposed sub-query rounds of E3 and T4 (real rounds)
    single, w = 1                  single sub-queries, uniform at random from the same query set,
                                   Poisson arrivals: the row without fan-out. 16,800 sub-queries
                                   per run, so that query p99.9 rests on 84,000 after five seeds

**Equal offered QPS.** rho is a fraction of the saturation QPS of the *base*
arm, measured here (`sat`, three passes) and frozen in
results/t2ab/saturation.json. Both arms of a (cell, rho) get the same
`--rho --sat-qps`, hence the same absolute sub-query rate and, with the same
seed, the same arrival schedule. The T2 arm's own saturation is measured in
the same phase (its passes alternate with the base arm's) and recorded next
to it, so the report can say what utilisation of its own capacity it ran at;
it never sets a rate.

Grid: rho 0.5, 0.7, 0.9; seeds 1 … 5; 2,100 measured rounds per run (>= 10k
rounds per point after pooling). The arms are the innermost loop and their
order alternates from seed to seed, so the two being compared run back to
back and neither always runs first. 12 runs per (seed, rho), 180 in all.

Quality (`quality`): `bench index` for each arm at its nprobe, on the
sub-queries the load runs serve (truth: data/msmarco/gt/subq.d256.top100) and
on the dev queries on which the two nprobes were matched (dev.d256.top100).
Top-50 ids under results/raw/t2ab/quality/<arm>/; the report computes
recall@50 from them. The index checksums are verified by these runs (the
load runs map the index with --no-verify).

Layout: results/t2ab/runs/<cell>_r<rho>_<arm>__s<seed>[b].json, records in
results/raw/t2ab/. Resumable: a run whose summary exists is skipped. Analysis:
scripts/t2ab_report.py.

Linux: every `load` is given `--pin BASE` (ONEBIT_PIN_BASE, default 2): the
three workers on CPUs 2, 3, 4 and the generator thread on 5. Timed phases
refuse to start unless scripts/machine_guard.py passes. `smoke` runs anywhere
with ONEBIT_ALLOW_DIRTY_MACHINE=1; it writes under results/t2ab/smoke/, and
nothing in it is a result.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_runs  # noqa: E402  (machine_note: stray-process check and machine log)
from machine_guard import pin_args, require_clean_machine, require_placement  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "target/release/load"
BENCH = ROOT / "target/release/bench"
QUERIES = ("data/workloads/subq/queries.256.f16", "data/workloads/subq/queries.meta.json")
KPRIME, WORKERS = 2000, 3

# arm -> (index directory, nprobe). `base` sets the scale of rho.
ARMS = {
    "base": ("data/index/msmarco_n2200_s1.2_b6", 220),
    "t2": (os.environ.get("ONEBIT_T2_INDEX", "data/index/msmarco_n2200_s1.2_b6_r0.10_soar"),
           int(os.environ.get("ONEBIT_T2_NPROBE", "200"))),
}
# Offline quality runs: (name, queries, truth ids, exact truth scores).
QSETS = {
    "subq": (QUERIES[0], "data/msmarco/gt/subq.d256.top100.ivecs", "data/msmarco/gt/subq.d256.top100.fvecs"),
    "dev": ("data/msmarco/emb/queries/dev.256.f16", "data/msmarco/gt/dev.d256.top100.ivecs",
            "data/msmarco/gt/dev.d256.top100.fvecs"),
}

RHOS = (0.5, 0.7, 0.9)
SEEDS = (1, 2, 3, 4, 5)
ROUNDS = 2100  # per run after warm-up; 5 seeds -> >= 10k rounds per point
W1_QUERIES = 8 * ROUNDS  # the w = 1 cell: as many sub-queries per run as a w = 8 run
# (source, w); ("single", 1) is the synthetic w = 1 cell.
ALL_CELLS = [("trecrag", 4), ("bcp", 4), ("trecrag", 8), ("bcp", 8), ("single", 1)]
KEY_CELLS = {("trecrag", 8), ("bcp", 8)}  # the A/A pair runs here
RUN_OVERHEAD_S = 3.0  # process start, mapping the index, reading the queries, the warm-up window, draining


class Dirs:
    def __init__(self, base: Path, raw: Path):
        self.base, self.runs, self.raw = base, base / "runs", raw
        self.sat = base / "saturation.json"


FULL = Dirs(ROOT / "results/t2ab", ROOT / "results/raw/t2ab")
SMOKE = Dirs(ROOT / "results/t2ab/smoke", ROOT / "results/raw/t2ab/smoke")
QUALITY = ROOT / "results/raw/t2ab/quality"


def cell_name(src: str, w: int) -> str:
    return "single_w1" if src == "single" else f"subq-{src}_w{w}"


def arms_of(cell: tuple[str, int]) -> list[str]:
    return ["base", "base@b", "t2"] if cell in KEY_CELLS else ["base", "t2"]


def engine_args(arm: str) -> list[str]:
    index, nprobe = ARMS[arm]
    return ["--engine", "coded", "--index", index, "--no-verify", "--queries", QUERIES[0], "--queries-meta", QUERIES[1],
            "--nprobe", str(nprobe), "--kprime", str(KPRIME), "--workers", str(WORKERS),
            *pin_args()]  # Linux only: `--pin BASE` (ONEBIT_PIN_BASE, default 2)


def rounds_of(cell: tuple[str, int], rounds: int) -> int:
    """Measured tasks of a run: `rounds` rounds, or the same number of sub-queries as a w = 8 run at w = 1."""
    return rounds * 8 if cell[0] == "single" else rounds


def n_tasks(rounds: int, rho: float, sat: float, w: int) -> int:
    # One round per task. Rounds released during the 1 s warm-up are dropped, so add them.
    return rounds + math.ceil(rho * sat / w) + 20


def load_cmd(d: Dirs, name: str, cell, rho: float, seed: int, sat: float, rounds: int, arm: str) -> list[str]:
    src, w = cell
    workload = (["--width", "1", "--rounds", "1"] if src == "single"
                else ["--tasks-file", f"data/workloads/subq/{src}.w{w}.tasks.jsonl"])
    # `load` derives the summary path with Path::with_extension("json"), which
    # would cut a name like "…_r0.5_base__s1" at its last dot: pass the full file name.
    return [str(LOAD.relative_to(ROOT)), *engine_args(arm), "--mode", "burst", *workload,
            "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", str(n_tasks(rounds_of(cell, rounds), rho, sat, w)),
            "--warmup-secs", "1", "--seed", str(seed),
            "--out", str((d.runs / f"{name}.json").relative_to(ROOT)),
            "--csv", str((d.raw / f"{name}.csv").relative_to(ROOT))]


def run(d: Dirs, name: str, cmd: list[str]) -> None:
    out = d.runs / f"{name}.json"
    if out.exists():
        return
    d.runs.mkdir(parents=True, exist_ok=True)
    d.raw.mkdir(parents=True, exist_ok=True)
    # Wall clock ahead of the monotonic clock = the machine slept: repeat the run.
    for attempt in range(4):
        e3_runs.machine_guard.wait_for_clean_power()
        t0, m0 = time.time(), time.monotonic()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(f"run {name} failed")
        wall, mono = time.time() - t0, time.monotonic() - m0
        if wall - mono < 1.0 and e3_runs.machine_guard.clean_power():
            break
        aside = d.raw / "sleep_contaminated"
        aside.mkdir(exist_ok=True)
        out.rename(aside / f"{name}.attempt{attempt}.json")
        (d.raw / f"{name}.csv").rename(aside / f"{name}.attempt{attempt}.csv")
        print(f"{time.strftime('%H:%M:%S')} {name}: the machine slept {wall - mono:.0f}s during the run; set aside, repeating",
              flush=True)
        time.sleep(20)
    else:
        sys.exit(f"run {name}: four attempts, a sleep in each")
    summary = json.loads(out.read_text())
    require_placement(summary, name)
    s = summary["run"]
    print(f"{time.strftime('%H:%M:%S')} {name}  {wall:.0f}s  load {os.getloadavg()[0]:.1f}  util {s['utilisation']:.2f}", flush=True)


# ---------------------------------------------------------------------------


def warm_indexes() -> None:
    """Read both indexes and the queries once, so that they are in the page
    cache before anything is timed (every run maps its index with
    --no-verify, which reads nothing; scripts/t4_runs.py `warm_index`)."""
    t0, n = time.monotonic(), 0
    paths = [p for index, _ in ARMS.values() for p in sorted((ROOT / index).iterdir())] + [ROOT / QUERIES[0]]
    for path in paths:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                n += len(chunk)
    print(f"both indexes and the queries read into the page cache: {n / 1e9:.2f} GB in {time.monotonic() - t0:.1f} s", flush=True)


def check_inputs() -> None:
    for arm, (index, _) in ARMS.items():
        if not (ROOT / index / "manifest.json").exists():
            sys.exit(f"t2_runs: arm {arm}: no index at {index}")


def phase_quality() -> None:
    """recall@50 of each arm at its nprobe, offline, one thread. Not a latency
    run (its times are not used); it also verifies the index checksums."""
    check_inputs()
    for arm, (index, nprobe) in ARMS.items():
        for qset, (queries, truth, scores) in QSETS.items():
            out = QUALITY / arm / f"{qset}.p{nprobe}.k{KPRIME}.ivecs"
            if out.exists():
                continue
            if not (ROOT / truth).exists():
                print(f"quality {arm} {qset}: no truth at {truth}, skipped", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            meta = ["--queries-meta", QUERIES[1]] if qset == "subq" else []
            cmd = [str(BENCH), "index", "--index", index, "--queries", queries, *meta, "--truth", truth,
                   "--truth-scores", scores, "--nprobe", str(nprobe), "--kprime", str(KPRIME),
                   "--out-ids", str(out.relative_to(ROOT)), "--tag", f"t2ab-{arm}"]
            with open(out.parent / f"{qset}.log", "w") as log:
                subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"quality {arm} {qset}: wrote {out.relative_to(ROOT)}", flush=True)


def phase_sat(d: Dirs, secs: float = 10, passes: int = 3) -> None:
    """Closed-loop saturation of both arms, single queries, the passes
    alternating. The base arm's median is the scale of rho for both."""
    if d.sat.exists():
        return
    check_inputs()
    e3_runs.machine_note("t2ab sat")
    warm_indexes()
    d.runs.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for p in range(passes):
        for arm in ARMS:
            out = d.runs / f"sat_{arm}__p{p}.json"
            if not out.exists():
                subprocess.run([str(LOAD), *engine_args(arm), "--saturate", "--sat-secs", str(secs),
                                "--out", str(out.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            runs[arm].append(json.loads(out.read_text()))
            s = runs[arm][-1]["saturation"]
            print(f"sat {arm} pass {p}: {s['qps']:.0f} QPS, service {s['mean_service_us']:.0f} us", flush=True)

    def summary(arm: str) -> dict:
        qps = [r["saturation"]["qps"] for r in runs[arm]]
        return {"passes_qps": qps, "passes_spread": max(qps) / min(qps) - 1, "qps": statistics.median(qps),
                "mean_service_us": statistics.median(r["saturation"]["mean_service_us"] for r in runs[arm]),
                "index": ARMS[arm][0], "nprobe": ARMS[arm][1]}

    arms = {arm: summary(arm) for arm in ARMS}
    base = arms["base"]
    res = {
        # Top level = the base arm: the scale of rho for BOTH arms.
        "qps": base["qps"], "mean_service_us": base["mean_service_us"], "passes_qps": base["passes_qps"],
        "passes_spread": base["passes_spread"],
        "engine": "coded, base arm (single queries; both arms' rho is a fraction of this)",
        "arms": arms, "t2_over_base_qps": arms["t2"]["qps"] / base["qps"],
        "config": {"kprime": KPRIME, "workers": WORKERS, "sat_secs": secs, "pin": pin_args()},
        "git": runs["base"][0].get("git"),
    }
    if passes > 1 and max(a["passes_spread"] for a in arms.values()) > 0.15:
        # rho for the whole grid hangs on this number: do not freeze a shaky one.
        sys.exit(f"saturation passes disagree by more than 15% ({ {a: v['passes_qps'] for a, v in arms.items()} }): "
                 f"the machine is not steady; remove {d.runs.relative_to(ROOT)}/sat_*.json and repeat `sat`")
    d.sat.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saturation: base {base['qps']:.1f} QPS (median of {passes}), t2 {arms['t2']['qps']:.1f} QPS "
          f"({100 * (res['t2_over_base_qps'] - 1):+.1f}%)")


def sat_of(d: Dirs) -> float:
    return json.loads(d.sat.read_text())["qps"]


def plan(seeds=SEEDS, rhos=RHOS, cells=ALL_CELLS):
    """(run name, cell, rho, seed, arm) of every grid run, in execution order."""
    for i, seed in enumerate(seeds):
        for rho in rhos:
            for cell in cells:
                arms = arms_of(cell)
                # Rotate the order by seed, so that a drift within a cell's
                # block of runs is not charged to one arm.
                k = i % len(arms)
                for arm in arms[k:] + arms[:k]:
                    base, rep = (arm.split("@") + [""])[:2]
                    yield f"{cell_name(*cell)}_r{rho}_{base}__s{seed}{rep}", cell, rho, seed, base


def grid(d: Dirs, seeds, rhos, cells, rounds: int):
    sat = sat_of(d)
    for name, cell, rho, seed, arm in plan(seeds, rhos, cells):
        yield name, load_cmd(d, name, cell, rho, seed, sat, rounds, arm)


def phase_grid(d: Dirs, seeds=SEEDS, rhos=RHOS, cells=ALL_CELLS, rounds: int = ROUNDS) -> None:
    check_inputs()
    e3_runs.machine_note("t2ab grid")
    warm_indexes()
    for name, cmd in grid(d, seeds, rhos, cells, rounds):
        run(d, name, cmd)


def phase_smoke(state: dict) -> None:
    d = SMOKE
    d.base.mkdir(parents=True, exist_ok=True)
    (d.base / "machine_state.json").write_text(json.dumps(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state, "dirty": bool(state.get("dirty")),
         "note": "smoke run: exercises the code path only; none of these numbers is a result"}, indent=1) + "\n")
    phase_sat(d, secs=3, passes=1)
    phase_grid(d, seeds=(1,), rhos=(0.5, 0.9), cells=[("trecrag", 8), ("single", 1)], rounds=300)


# --------------------------------------------------------------------------- eta


def run_seconds(cell: tuple[str, int], rounds: int, rho: float, sat: float) -> float:
    """Wall time of one open-loop run: its schedule (tasks ÷ task rate) plus the fixed overhead."""
    w = cell[1]
    return n_tasks(rounds_of(cell, rounds), rho, sat, w) * w / (rho * sat) + RUN_OVERHEAD_S


def t2_eta(sat: float) -> tuple[int, float]:
    runs = [run_seconds(cell, ROUNDS, rho, sat) for _, cell, rho, _, _ in plan()]
    # + the saturation passes (3 per arm, 10 s and a start each) and the four offline quality runs (~1 min each)
    return len(runs), sum(runs) + 2 * 3 * 12 + 4 * 60


def known_saturation() -> tuple[float, str]:
    for path in (FULL.sat, ROOT / "results/t4/saturation.json", ROOT / "results/t1/saturation.json"):
        if path.exists():
            return json.loads(path.read_text())["qps"], str(path.relative_to(ROOT))
    return 1200.0, "assumed"


def phase_eta(sat: float | None = None) -> None:
    sat, note = (sat, "given") if sat else known_saturation()
    n, s = t2_eta(sat)
    per = {}
    for _, cell, rho, _, _ in plan():
        per[cell[1]] = per.get(cell[1], 0.0) + run_seconds(cell, ROUNDS, rho, sat)
    print(f"saturation {sat:.0f} QPS ({note}); {ROUNDS} measured rounds per run ({W1_QUERIES} sub-queries at w = 1), "
          f"{RUN_OVERHEAD_S:g} s overhead per run")
    print(f"T2 A/B grid: {n} runs ({len(SEEDS)} seeds x rho {RHOS} x {len(ALL_CELLS)} cells x 2 arms, + the A/A copy on "
          f"{len(KEY_CELLS)} cells), {s / 3600:.1f} h with the saturation passes and the quality runs")
    print("  by width: " + ", ".join(f"w = {w}: {t / 60:.0f} min" for w, t in sorted(per.items())))
    print("(a run's length is its schedule, rounds x w / (rho x saturation): half the saturation, twice the time)")


def phase_list() -> None:
    print("# 0. build, then the guard-checked driver")
    print("cargo build --release")
    print("uv run scripts/t2_runs.py quality && uv run scripts/t2_runs.py sat && uv run scripts/t2_runs.py grid")
    print("uv run scripts/t2ab_report.py analyze && uv run scripts/t2ab_report.py tables")
    if not FULL.sat.exists():
        print("# the grid's commands depend on results/t2ab/saturation.json (phase sat); with SAT = the base arm's QPS:")
        for arm in ARMS:
            print(f"#   {arm:5s}: target/release/load {' '.join(engine_args(arm))} --mode burst "
                  "--tasks-file <cell>.tasks.jsonl | --width 1 --rounds 1  --rho <rho> --sat-qps <SAT> --tasks <n> --warmup-secs 1 --seed <seed>")
        print(f"# {sum(1 for _ in plan())} runs:")
        for name, *_ in plan():
            print(f"#   {name}")
        return
    for _, cmd in grid(FULL, SEEDS, RHOS, ALL_CELLS, ROUNDS):
        print(" ".join(cmd))


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["list"]:
        phase_list()
        sys.exit(0)
    if which[0] == "eta":
        phase_eta(float(which[1]) if len(which) > 1 else None)
        sys.exit(0)
    if which == ["quality"]:  # deterministic work, not a latency measurement: no guard
        phase_quality()
        sys.exit(0)
    state = require_clean_machine()
    if which == ["smoke"]:
        e3_runs.MACHINE_LOG = SMOKE.base / "machine.log"
        phase_smoke(state)
        sys.exit(0)
    if state.get("dirty"):
        sys.exit("t2_runs: the machine guard was overridden; only `smoke` may run on a dirty machine")
    if which == ["all"]:
        which = ["quality", "sat", "grid"]
    e3_runs.MACHINE_LOG = FULL.base / "machine.log"
    for name in which:
        if name == "quality":
            phase_quality()
        else:
            {"sat": phase_sat, "grid": phase_grid}[name](FULL)
