# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T1 measurement driver: round-aware scheduling and admission control.

    uv run scripts/t1_runs.py sat      # closed-loop saturation at the T1 operating point (3 passes)
    uv run scripts/t1_runs.py calib    # FIFO at rho 0.5 per cell -> the deadlines (2x and 4x the round p50)
    uv run scripts/t1_runs.py grid     # every policy at every point, interleaved within each seed
    uv run scripts/t1_runs.py all      # sat, calib, grid
    uv run scripts/t1_runs.py smoke    # a short pass over the same code path (never a result)
    uv run scripts/t1_runs.py list     # print the commands of the grid without running anything

Operating point: index msmarco_n2200_s1.2_b6, nprobe 220 (the corrected
recall@50 = 0.95 line of T2), k' 2000, c = 3 workers, burst mode.

Cells (one tasks file each; a task is one round, tasks are cycled as in E3):

    trecrag / bcp  x  w = 4, 8      the decomposed sub-query rounds of E3
    trecrag / bcp  x  w = "mix"     the w = 4 and w = 8 rounds of one source,
                                    alternating: the only cells in which the
                                    disciplines can serve in a different order
                                    (with one width they provably do not)

Policies (the innermost loop, so the ones being compared run back to back):

    fifo     baseline
    fifo@b   the baseline again, same seed and schedule: the A/A pair (key cells)
    srpt     --sched round-srpt (default ageing)
    edf      --sched edf --deadline-ms D4 --serve-late
    shed2    --admit shed-round --deadline-ms D2 --serve-late --service-est-ms S
    shed4    --admit shed-round --deadline-ms D4 --serve-late --service-est-ms S

D2 and D4 are 2x and 4x the cell's round p50 under FIFO at rho 0.5, measured
once by the `calib` phase (its own seed, so the grid's FIFO runs stay
interleaved with the others) and then frozen in results/t1/deadlines.json.
S is the mean service time of the saturation run. `--serve-late` means no
sub-query is dropped at dequeue: quality is that of the admitted rounds.
The mixed cells are not run with shedding.

Every run of the grid offers the same sub-query rate per (cell, rho): rho x
the saturation QPS frozen in results/t1/saturation.json.

Layout: results/t1/runs/<cell>_r<rho>_<policy>__s<seed>[b].json, records in
results/raw/t1/. Resumable: a run whose summary exists is skipped. A run
during which the machine slept is set aside and repeated (as in E3).

Linux: every `load` is given `--pin BASE` (ONEBIT_PIN_BASE, default 2;
`none` = no pinning): the c = 3 workers on CPUs BASE … BASE + 2 and the
generator thread on BASE + 3, i.e. the isolated CPUs 2 to 5 that
scripts/cloud/remote_setup.sh sets up. Nothing is added on the Mac.

Timed phases refuse to start unless scripts/machine_guard.py passes (Mac: AC
power, Low Power Mode off, caffeinate; Linux: performance governor, the
pinned CPUs isolated, SMT off). `smoke` runs anywhere with
ONEBIT_ALLOW_DIRTY_MACHINE=1; it writes under results/t1/smoke/ and records
the machine state, and nothing in it is a result.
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
from machine_guard import require_clean_machine  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "target/release/load"
INDEX = "data/index/msmarco_n2200_s1.2_b6"
QUERIES = ("data/workloads/subq/queries.256.f16", "data/workloads/subq/queries.meta.json")
NPROBE, KPRIME, WORKERS = 220, 2000, 3

RHOS = (0.5, 0.7, 0.8, 0.9)
SEEDS = (1, 2, 3, 4, 5)
CALIB_SEED = 101
ROUNDS = 2100  # per run after warm-up; 5 seeds -> >= 10k rounds per point
SOURCES = ("trecrag", "bcp")
WIDTHS = (4, 8, "mix")
DEADLINE_MULTS = (2, 4)
# A/A pairs: FIFO twice with the same seed.
AA_CELLS = {("trecrag", 8), ("bcp", 8), ("trecrag", "mix")}


class Dirs:
    def __init__(self, base: Path, raw: Path):
        self.base, self.runs, self.raw = base, base / "runs", raw
        self.sat, self.deadlines = base / "saturation.json", base / "deadlines.json"


FULL = Dirs(ROOT / "results/t1", ROOT / "results/raw/t1")
SMOKE = Dirs(ROOT / "results/t1/smoke", ROOT / "results/raw/t1/smoke")


def cell_name(src: str, w) -> str:
    return f"subq-{src}_w{w}"


def mean_width(w) -> float:
    return 6.0 if w == "mix" else float(w)


def tasks_file(src: str, w) -> str:
    """The cell's tasks file. The mixed file is built on first use: the w = 4
    and w = 8 rounds of the source, alternating (deterministic)."""
    if w != "mix":
        return f"data/workloads/subq/{src}.w{w}.tasks.jsonl"
    rel = f"data/workloads/t1/{src}.wmix.tasks.jsonl"
    path = ROOT / rel
    if not path.exists():
        a = (ROOT / f"data/workloads/subq/{src}.w4.tasks.jsonl").read_text().splitlines()
        b = (ROOT / f"data/workloads/subq/{src}.w8.tasks.jsonl").read_text().splitlines()
        n = min(len(a), len(b))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{a[i]}\n{b[i]}\n" for i in range(n)))
    return rel


def base_args() -> list[str]:
    return ["--engine", "coded", "--index", INDEX, "--no-verify", "--queries", QUERIES[0], "--queries-meta", QUERIES[1],
            "--nprobe", str(NPROBE), "--kprime", str(KPRIME), "--workers", str(WORKERS),
            *e3_runs.machine_guard.pin_args()]  # Linux only: `--pin BASE` (ONEBIT_PIN_BASE, default 2)


def policy_args(policy: str, deadlines: dict | None, service_est_ms: float) -> list[str]:
    if policy == "fifo":
        return []
    if policy == "srpt":
        return ["--sched", "round-srpt"]
    if policy == "edf":
        return ["--sched", "edf", "--deadline-ms", f"{deadlines['4']:.3f}", "--serve-late"]
    if policy in ("shed2", "shed4"):
        return ["--admit", "shed-round", "--deadline-ms", f"{deadlines[policy[-1]]:.3f}", "--serve-late",
                "--service-est-ms", f"{service_est_ms:.3f}"]
    raise ValueError(policy)


def load_cmd(d: Dirs, name: str, src: str, w, rho: float, seed: int, sat: float, rounds: int, extra: list[str]) -> list[str]:
    # One round per task. Rounds released during the 1 s warm-up are dropped, so add them.
    n = rounds + math.ceil(rho * sat / mean_width(w)) + 20
    # `load` derives the summary path with Path::with_extension("json"), which
    # would cut a name like "…_r0.5_fifo__s1" at its last dot: pass the full file name.
    return [str(LOAD.relative_to(ROOT)), *base_args(), "--mode", "burst", "--tasks-file", tasks_file(src, w),
            "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", str(n), "--warmup-secs", "1", "--seed", str(seed),
            *extra, "--out", str((d.runs / f"{name}.json").relative_to(ROOT)),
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
    e3_runs.machine_guard.require_placement(summary, name)
    s = summary["run"]
    print(f"{time.strftime('%H:%M:%S')} {name}  {wall:.0f}s  load {os.getloadavg()[0]:.1f}  "
          f"shed {s['shed_rounds']}/{s['rounds']}", flush=True)


# ---------------------------------------------------------------------------


def phase_sat(d: Dirs, secs: float = 10, passes: int = 3) -> None:
    if d.sat.exists():
        return
    e3_runs.machine_note("t1 sat")
    d.runs.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in range(passes):
        out = d.runs / f"sat__p{p}.json"
        if not out.exists():
            subprocess.run([str(LOAD), *base_args(), "--saturate", "--sat-secs", str(secs),
                            "--out", str(out.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        runs.append(json.loads(out.read_text()))
        s = runs[-1]["saturation"]
        print(f"sat pass {p}: {s['qps']:.0f} QPS, service {s['mean_service_us']:.0f} us", flush=True)
    res = {
        "passes_qps": [r["saturation"]["qps"] for r in runs],
        "qps": statistics.median(r["saturation"]["qps"] for r in runs),
        "mean_service_us": statistics.median(r["saturation"]["mean_service_us"] for r in runs),
        "config": {"index": INDEX, "nprobe": NPROBE, "kprime": KPRIME, "workers": WORKERS, "sat_secs": secs},
        "git": runs[0].get("git"),
    }
    d.sat.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saturation: {res['qps']:.1f} QPS (median of {passes}), service {res['mean_service_us']:.0f} us")


def sat_of(d: Dirs) -> tuple[float, float]:
    s = json.loads(d.sat.read_text())
    return s["qps"], s["mean_service_us"] / 1e3


def phase_calib(d: Dirs, rounds: int = ROUNDS, cells=None) -> None:
    """Round p50 under FIFO at rho 0.5 per cell -> deadlines. Frozen once written."""
    if d.deadlines.exists():
        return
    import analyze_load as al  # numpy / pandas only here

    e3_runs.machine_note("t1 calib")
    sat, _ = sat_of(d)
    out = {}
    for src, w in cells or [(src, w) for src in SOURCES for w in WIDTHS]:
        name = f"calib_{cell_name(src, w)}_r0.5_fifo__s{CALIB_SEED}"
        run(d, name, load_cmd(d, name, src, w, 0.5, CALIB_SEED, sat, rounds, []))
        os.chdir(ROOT)  # the summary names its CSV relative to the repository
        meta, df = al.load_run(d.runs / f"{name}.json")
        res = al.analyze(meta, df, n_boot=10)
        p50 = res["metrics_ns"]["round_p50"]["value"] / 1e6
        out[cell_name(src, w)] = {"round_p50_ms_rho0.5": p50, **{str(m): round(m * p50, 3) for m in DEADLINE_MULTS},
                                  "rounds": res["n_rounds"], "run": name}
        print(f"calib {cell_name(src, w)}: round p50 {p50:.2f} ms -> deadlines "
              + ", ".join(f"{m}x = {m * p50:.2f} ms" for m in DEADLINE_MULTS), flush=True)
    d.deadlines.write_text(json.dumps(out, indent=1) + "\n")


def grid(d: Dirs, seeds, rhos, cells, rounds: int):
    """(name, command) of every grid run, in execution order."""
    sat, service_ms = sat_of(d)
    deadlines = json.loads(d.deadlines.read_text())
    for seed in seeds:
        for rho in rhos:
            for src, w in cells:
                cell = cell_name(src, w)
                policies = ["fifo", "srpt", "edf"] + ([] if w == "mix" else ["shed2", "shed4"])
                if (src, w) in AA_CELLS:
                    policies.insert(1, "fifo@b")
                for policy in policies:
                    pol, rep = (policy.split("@") + [""])[:2]
                    name = f"{cell}_r{rho}_{pol}__s{seed}{rep}"
                    extra = policy_args(pol, deadlines[cell], service_ms)
                    yield name, load_cmd(d, name, src, w, rho, seed, sat, rounds, extra)


ALL_CELLS = [(src, w) for w in WIDTHS for src in SOURCES]


def phase_grid(d: Dirs, seeds=SEEDS, rhos=RHOS, cells=ALL_CELLS, rounds: int = ROUNDS) -> None:
    e3_runs.machine_note("t1 grid")
    for name, cmd in grid(d, seeds, rhos, cells, rounds):
        run(d, name, cmd)


def phase_smoke(state: dict) -> None:
    d = SMOKE
    d.base.mkdir(parents=True, exist_ok=True)
    (d.base / "machine_state.json").write_text(json.dumps(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state, "dirty": bool(state.get("dirty")),
         "note": "smoke run: exercises the code path only; none of these numbers is a result"}, indent=1) + "\n")
    cells = [("trecrag", 8), ("trecrag", "mix")]
    phase_sat(d, secs=3, passes=1)
    phase_calib(d, rounds=300, cells=cells)
    phase_grid(d, seeds=(1,), rhos=(0.9,), cells=cells, rounds=300)


def phase_list() -> None:
    """The exact commands of the real runs (the grid needs the two frozen files)."""
    print("# 0. build, then the guard-checked driver (AC power, Low Power Mode off; it re-execs under caffeinate -dims)")
    print("cargo build --release")
    print("uv run scripts/t1_runs.py sat && uv run scripts/t1_runs.py calib && uv run scripts/t1_runs.py grid")
    print("uv run scripts/t1_report.py analyze && uv run scripts/t1_report.py tables")
    if not (FULL.sat.exists() and FULL.deadlines.exists()):
        print("# the grid's commands depend on results/t1/saturation.json and deadlines.json (phases sat, calib);")
        print("# with SAT = saturation QPS, S = mean service ms, D2/D4 = the cell's deadlines, each run is:")
        for pol in ("fifo", "srpt", "edf", "shed2", "shed4"):
            extra = policy_args(pol, {"2": float("nan"), "4": float("nan")}, float("nan"))
            extra = [{"nan": "<D2|D4|S>"}.get(x, x) for x in extra]
            print(f"#   {pol:5s}: target/release/load {' '.join(base_args())} --mode burst --tasks-file <cell>.tasks.jsonl "
                  f"--rho <rho> --sat-qps <SAT> --tasks <n> --warmup-secs 1 --seed <seed> {' '.join(extra)}")
        return
    for name, cmd in grid(FULL, SEEDS, RHOS, ALL_CELLS, ROUNDS):
        print(" ".join(cmd))


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["list"]:
        phase_list()
        sys.exit(0)
    state = require_clean_machine()
    if which == ["smoke"]:
        e3_runs.MACHINE_LOG = SMOKE.base / "machine.log"
        phase_smoke(state)
        sys.exit(0)
    if state.get("dirty"):
        sys.exit("t1_runs: the machine guard was overridden; only `smoke` may run on a dirty machine")
    if which == ["all"]:
        which = ["sat", "calib", "grid"]
    e3_runs.MACHINE_LOG = FULL.base / "machine.log"
    for name in which:
        {"sat": phase_sat, "calib": phase_calib, "grid": phase_grid}[name](FULL)
