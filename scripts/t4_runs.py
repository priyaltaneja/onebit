# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T4 measurement driver: the burst-batched scan under load (grouped dequeue).

    uv run scripts/t4_runs.py sat      # closed-loop saturation of the *coded* engine at the operating point (3 passes)
    uv run scripts/t4_runs.py grid     # every arm at every point, interleaved within each seed
    uv run scripts/t4_runs.py all      # sat, grid
    uv run scripts/t4_runs.py bal      # the acceptance grid of the balanced split (its own runs; see below)
    uv run scripts/t4_runs.py smoke    # a short pass over the same code path (never a result)
    uv run scripts/t4_runs.py list     # print the commands of the grid without running anything
    uv run scripts/t4_runs.py eta      # how long the T4 grid (and the pending T1 grid) will take

Operating point (the same as T1): index msmarco_n2200_s1.2_b6, nprobe 220,
k' 2000, c = 3 workers, burst mode, FIFO, no admission control.

Cells (one tasks file each; a task is one round, tasks are cycled as in E3):

    trecrag / bcp  x  w = 4, 8  x  real / shuffled
        real      the decomposed sub-query rounds of E3
        shuffled  the same sub-queries with round membership randomised: the
                  control. At nprobe 220 unrelated queries still share ~45%
                  of their list visits, so the control gains too, only less
                  (docs/engine/batch.md §8).

Arms (the innermost loop, so the ones being compared run back to back; the
order is rotated from seed to seed so no arm always runs first):

    coded              --engine coded                 baseline: one sub-query per dequeue
    batched-g4         --engine batched --group 4     the shared scan, groups of one round
  on the w = 4 cells also:
    batched-g8-queue   --engine batched --group 8 --group-scope queue
                                                      CROSS-ROUND groups (a separately labelled
                                                      variant): a free worker takes the next 8
                                                      queued sub-queries of any round, i.e. one
                                                      round of 4 when one is queued (= batched-g4)
                                                      and two when two are: the batch grows under load
  on the two key cells (trecrag and bcp, real, w = 8) also:
    coded@b            the baseline again, same seed and schedule: the A/A pair
    coded-g4           --engine coded --group 4       control: grouped dequeue *without* a shared
                                                      scan (what serialising a round costs by itself)
    batched-g2, -g8    --engine batched --group G     the other round-scope group sizes
    batched-g4-queue   --group 4 --group-scope queue  cross-round with the group size of batched-g4.
                                                      With FIFO and widths that are multiples of 4
                                                      this forms exactly the groups of batched-g4
                                                      (the queue always starts at a round boundary):
                                                      a replicate of that arm, and the check that
                                                      the scope alone changes nothing here
    batched-g16-queue  --group 16 --group-scope queue cross-round where it can differ at w = 8: one
                                                      round when one is queued (= batched-g8), two
                                                      when two are

The round-scope sizes 2 and 8 were on every cell before the cross-round arms
existed; they are now on the key cells only, so the grid is still 32 runs per
(seed, rho) and takes the same time (`eta`). The prediction says g = 4 is the
round-scope size to test everywhere, and that the cross-round arms will not
beat it (results/t4/whatif.md).

**The balanced split (`bal`).** A fixed group size makes the median round
slower at every load (results/t4/whatif.md §3): it idles workers or
serialises a round. `--group balanced` sizes the group from the round at the
dequeue instead: a round of w is cut into min(c, w) near-equal consecutive
parts, largest first (three workers: 2 + 1 + 1 for w = 4, 3 + 3 + 2 for
w = 8), and a free worker takes the head round's sub-queries up to the next
part boundary. Its grid is separate from the one above, so that its baseline
runs back to back with it:

    coded              --engine coded                   baseline
    coded@b            the baseline again: the A/A pair, on EVERY cell
    batched-bal        --engine batched --group balanced   the balanced split with the shared scan
    coded-bal          --engine coded --group balanced     control: the same grouping WITHOUT the
                                                        shared scan (what grouping costs by itself)

on all eight cells (trecrag / bcp x w 4, 8 x real / shuffled), rho 0.3, 0.5,
0.7, 0.8, 0.9, five paired seeds, arms rotated as above; runs under
results/t4/bal/runs, records under results/raw/t4/bal, rho on the scale of
the same frozen saturation (results/t4/saturation.json). Judged by
`t4_report.py analyze --bal`, `tables --bal` and `accept` (the acceptance
test of docs/eval.md §7c).

There is no shared-rerank arm: the profile (results/t4/rerank_profile.md)
measured at most 1.4% of a round to gain even if repeated tier-2 reads were
free, below the 2% gate, so it was not built.

**Equal offered load.** rho is a fraction of the saturation QPS of the
*coded* engine, measured once (`sat`) and frozen in results/t4/saturation.json.
Every arm of a (cell, rho) is given the same `--rho --sat-qps`, hence the same
absolute sub-query rate and, with the same seed, the same arrival schedule.
A batched arm is therefore at a lower utilisation of its own capacity: that
is the effect being measured, not a confound.

Layout: results/t4/runs/<cell>_r<rho>_<arm>__s<seed>[b].json, records in
results/raw/t4/. Resumable: a run whose summary exists is skipped. A run
during which the machine slept is set aside and repeated (as in E3).

Linux: every `load` is given `--pin BASE` (ONEBIT_PIN_BASE, default 2;
`none` = no pinning): the c = 3 workers on CPUs BASE … BASE + 2 and the
generator thread on BASE + 3, i.e. the isolated CPUs 2 to 5 that
scripts/cloud/remote_setup.sh sets up. Nothing is added on the Mac.

Timed phases refuse to start unless scripts/machine_guard.py passes (Mac: AC
power, Low Power Mode off, caffeinate; Linux: performance governor, the
pinned CPUs isolated, SMT off). `smoke` runs anywhere with
ONEBIT_ALLOW_DIRTY_MACHINE=1; it writes under results/t4/smoke/ and records
the machine state, and nothing in it is a result.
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
from machine_guard import require_clean_machine  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "target/release/load"
INDEX = "data/index/msmarco_n2200_s1.2_b6"
QUERIES = ("data/workloads/subq/queries.256.f16", "data/workloads/subq/queries.meta.json")
NPROBE, KPRIME, WORKERS = 220, 2000, 3

RHOS = (0.5, 0.7, 0.8, 0.9)
# The acceptance grid of the balanced split: its arms on every cell, and E3's lightest load too.
BAL_RHOS = (0.3, 0.5, 0.7, 0.8, 0.9)
BAL_ARMS = ("coded", "coded@b", "batched-bal", "coded-bal")
SEEDS = (1, 2, 3, 4, 5)
ROUNDS = 2100  # per run after warm-up; 5 seeds -> >= 10k rounds per point
SOURCES = ("trecrag", "bcp")
WIDTHS = (4, 8)
KINDS = ("real", "shuffled")
GROUP = 4  # the round-scope group size run on every cell
KEY_GROUPS = (2, 8)  # the other round-scope sizes, on the key cells only
# A/A pairs (the baseline twice with the same seed) and the grouped-unbatched control.
KEY_CELLS = {("trecrag", "real", 8), ("bcp", "real", 8)}
CONTROL_GROUP = 4
ALL_CELLS = [(src, kind, w) for w in WIDTHS for src in SOURCES for kind in KINDS]
# Seconds a run takes beyond its schedule: process start, mapping the index,
# reading the queries, the 1 s warm-up window, draining the queue.
RUN_OVERHEAD_S = 3.0


class Dirs:
    def __init__(self, base: Path, raw: Path):
        self.base, self.runs, self.raw = base, base / "runs", raw
        self.sat = base / "saturation.json"


FULL = Dirs(ROOT / "results/t4", ROOT / "results/raw/t4")
SMOKE = Dirs(ROOT / "results/t4/smoke", ROOT / "results/raw/t4/smoke")
# The balanced split's grid: its own runs, the saturation (the scale of rho) of the T4 grid.
BAL = Dirs(ROOT / "results/t4/bal", ROOT / "results/raw/t4/bal")
BAL.sat = FULL.sat
SMOKE_BAL = Dirs(ROOT / "results/t4/smoke/bal", ROOT / "results/raw/t4/smoke/bal")
SMOKE_BAL.sat = SMOKE.sat


def cell_name(src: str, kind: str, w: int) -> str:
    return f"subq-{src}_{kind}_w{w}"


def arms_of(cell: tuple[str, str, int]) -> list[str]:
    """The arms of a cell, baseline first (see the module docs)."""
    w = cell[2]
    if cell in KEY_CELLS:
        return (["coded", "coded@b", f"coded-g{CONTROL_GROUP}"]
                + [f"batched-g{g}" for g in sorted({GROUP, *KEY_GROUPS}) if g <= w]
                + [f"batched-g{GROUP}-queue", f"batched-g{2 * w}-queue"])
    # Cross-round groups of two rounds on the narrow cells; at w = 8 they are on the key cells.
    return ["coded", f"batched-g{GROUP}"] + ([f"batched-g{2 * w}-queue"] if w == 4 else [])


def bal_arms_of(cell: tuple[str, str, int]) -> list[str]:
    """The arms of the balanced split's acceptance grid: the same on every cell."""
    return list(BAL_ARMS)


ARM = re.compile(r"(coded|batched)(?:-g(\d+)|-(bal))?(-queue)?")


def arm_args(arm: str) -> list[str]:
    """`coded`, `coded-gG`, `batched-gG`, `…-gG-queue`, or `coded-bal` / `batched-bal` (the
    balanced split) -> the engine, group and scope flags."""
    m = ARM.fullmatch(arm)
    if not m:
        raise ValueError(arm)
    engine, g, bal, queue = m.groups()
    if (engine == "batched" and not (g or bal)) or (queue and not g):
        raise ValueError(arm)
    group = ["--group", "balanced"] if bal else (["--group", g] if g else [])
    return ["--engine", engine] + group + (["--group-scope", "queue"] if queue else [])


def common_args() -> list[str]:
    return ["--index", INDEX, "--no-verify", "--queries", QUERIES[0], "--queries-meta", QUERIES[1],
            "--nprobe", str(NPROBE), "--kprime", str(KPRIME), "--workers", str(WORKERS),
            *e3_runs.machine_guard.pin_args()]  # Linux only: `--pin BASE` (ONEBIT_PIN_BASE, default 2)


def n_tasks(rounds: int, rho: float, sat: float, w: float) -> int:
    # One round per task. Rounds released during the 1 s warm-up are dropped, so add them.
    return rounds + math.ceil(rho * sat / w) + 20


def load_cmd(d: Dirs, name: str, cell, rho: float, seed: int, sat: float, rounds: int, arm: str) -> list[str]:
    src, kind, w = cell
    # `load` derives the summary path with Path::with_extension("json"), which
    # would cut a name like "…_r0.5_coded__s1" at its last dot: pass the full file name.
    return [str(LOAD.relative_to(ROOT)), *arm_args(arm), *common_args(), "--mode", "burst",
            "--tasks-file", e3_runs.tasks_file(src, kind, w),
            "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", str(n_tasks(rounds, rho, sat, w)),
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
    e3_runs.machine_guard.require_placement(summary, name)
    s = summary["run"]
    if s.get("group_buffers_grew"):
        sys.exit(f"run {name}: a group buffer grew (an allocation in the timed path)")
    print(f"{time.strftime('%H:%M:%S')} {name}  {wall:.0f}s  load {os.getloadavg()[0]:.1f}  "
          f"util {s['utilisation']:.2f}  group {s['mean_group_size']:.2f}  shared {s['shared_scan_fraction']:.3f}", flush=True)


# ---------------------------------------------------------------------------


def warm_index() -> None:
    """Read the index files once, so they are in the page cache before
    anything is timed. Every run maps the index with `--no-verify`, which
    reads nothing; on a cold cache the first seconds of the first run are
    page-ins from disk (the first T4 smoke measured a "saturation" of 79 QPS
    that way, against ~1,240 warm), and rho is a fraction of that number."""
    t0, n = time.monotonic(), 0
    for path in sorted((ROOT / INDEX).iterdir()) + [ROOT / QUERIES[0]]:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 24):
                n += len(chunk)
    print(f"index and queries read into the page cache: {n / 1e9:.2f} GB in {time.monotonic() - t0:.1f} s", flush=True)


def phase_sat(d: Dirs, secs: float = 10, passes: int = 3) -> None:
    """Saturation of the coded engine, single queries: the scale of rho for every arm."""
    if d.sat.exists():
        return
    e3_runs.machine_note("t4 sat")
    warm_index()
    d.runs.mkdir(parents=True, exist_ok=True)
    runs = []
    for p in range(passes):
        out = d.runs / f"sat__p{p}.json"
        if not out.exists():
            subprocess.run([str(LOAD), "--engine", "coded", *common_args(), "--saturate", "--sat-secs", str(secs),
                            "--out", str(out.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        runs.append(json.loads(out.read_text()))
        s = runs[-1]["saturation"]
        print(f"sat pass {p}: {s['qps']:.0f} QPS, service {s['mean_service_us']:.0f} us", flush=True)
    res = {
        "passes_qps": [r["saturation"]["qps"] for r in runs],
        "passes_spread": max(r["saturation"]["qps"] for r in runs) / min(r["saturation"]["qps"] for r in runs) - 1,
        "qps": statistics.median(r["saturation"]["qps"] for r in runs),
        "mean_service_us": statistics.median(r["saturation"]["mean_service_us"] for r in runs),
        "engine": "coded (single queries; every arm's rho is a fraction of this)",
        "config": {"index": INDEX, "nprobe": NPROBE, "kprime": KPRIME, "workers": WORKERS, "sat_secs": secs},
        "git": runs[0].get("git"),
    }
    if passes > 1 and res["passes_spread"] > 0.15:
        # rho for the whole grid hangs on this number: do not freeze a shaky one.
        sys.exit(f"saturation passes disagree by {res['passes_spread'] * 100:.0f}% ({res['passes_qps']}): "
                 "the machine is not steady; remove results/t4/runs/sat__p*.json and repeat `sat`")
    d.sat.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saturation: {res['qps']:.1f} QPS (median of {passes}), service {res['mean_service_us']:.0f} us")


def sat_of(d: Dirs) -> float:
    return json.loads(d.sat.read_text())["qps"]


def plan(seeds=SEEDS, rhos=RHOS, cells=ALL_CELLS, arms_of=arms_of):
    """(run name, cell, rho, seed, arm) of every grid run, in execution order."""
    for i, seed in enumerate(seeds):
        for rho in rhos:
            for cell in cells:
                arms = arms_of(cell)
                # Rotate the order by seed: over five seeds every arm takes
                # (nearly) every place, so a drift within a cell's block of
                # runs is not charged to one arm.
                k = i % len(arms)
                for arm in arms[k:] + arms[:k]:
                    base, rep = (arm.split("@") + [""])[:2]
                    yield f"{cell_name(*cell)}_r{rho}_{base}__s{seed}{rep}", cell, rho, seed, base


def grid(d: Dirs, seeds, rhos, cells, rounds: int, arms_of=arms_of):
    sat = sat_of(d)
    for name, cell, rho, seed, arm in plan(seeds, rhos, cells, arms_of):
        yield name, load_cmd(d, name, cell, rho, seed, sat, rounds, arm)


def phase_grid(d: Dirs, seeds=SEEDS, rhos=RHOS, cells=ALL_CELLS, rounds: int = ROUNDS, arms_of=arms_of, note: str = "t4 grid") -> None:
    e3_runs.machine_note(note)
    warm_index()
    for name, cmd in grid(d, seeds, rhos, cells, rounds, arms_of):
        run(d, name, cmd)


def phase_bal(d: Dirs = BAL) -> None:
    """The acceptance grid of the balanced split (module docs). rho is a
    fraction of the T4 grid's frozen saturation, measured first if it is
    not there yet."""
    phase_sat(FULL)
    phase_grid(d, rhos=BAL_RHOS, arms_of=bal_arms_of, note="t4 balanced grid")


def phase_smoke(state: dict) -> None:
    d = SMOKE
    d.base.mkdir(parents=True, exist_ok=True)
    (d.base / "machine_state.json").write_text(json.dumps(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state, "dirty": bool(state.get("dirty")),
         "note": "smoke run: exercises the code path only; none of these numbers is a result"}, indent=1) + "\n")
    phase_sat(d, secs=3, passes=1)
    cells = [("trecrag", "real", 8), ("trecrag", "shuffled", 8), ("bcp", "real", 4)]
    phase_grid(d, seeds=(1,), rhos=(0.5, 0.9), cells=cells, rounds=300)
    # And the balanced split's arms, the same way (its own directory).
    phase_grid(SMOKE_BAL, seeds=(1,), rhos=(0.3, 0.9), cells=cells, rounds=300, arms_of=bal_arms_of, note="t4 balanced grid (smoke)")


# --------------------------------------------------------------------------- eta


def run_seconds(rounds: int, rho: float, sat: float, w: float) -> float:
    """Wall time of one open-loop run: its schedule (tasks ÷ task rate) plus the fixed overhead."""
    return n_tasks(rounds, rho, sat, w) * w / (rho * sat) + RUN_OVERHEAD_S


def t4_eta(sat: float) -> tuple[int, float]:
    runs = [run_seconds(ROUNDS, rho, sat, cell[2]) for _, cell, rho, _, _ in plan()]
    return len(runs), sum(runs) + 3 * 12  # + the three saturation passes


def bal_eta(sat: float) -> tuple[int, float]:
    runs = [run_seconds(ROUNDS, rho, sat, cell[2]) for _, cell, rho, _, _ in plan(rhos=BAL_RHOS, arms_of=bal_arms_of)]
    return len(runs), sum(runs)


def t1_eta(sat: float) -> tuple[int, float]:
    """The pending T1 grid (scripts/t1_runs.py), from its own constants."""
    import t1_runs as t1

    runs = [run_seconds(t1.ROUNDS, 0.5, sat, t1.mean_width(w)) for _, w in t1.ALL_CELLS]  # calib
    for _seed in t1.SEEDS:
        for rho in t1.RHOS:
            for src, w in t1.ALL_CELLS:
                n = 3 + (0 if w == "mix" else 2) + ((src, w) in t1.AA_CELLS)
                runs += [run_seconds(t1.ROUNDS, rho, sat, t1.mean_width(w))] * n
    return len(runs), sum(runs) + 3 * 12


def known_saturation() -> tuple[float, str]:
    for path, note in ((FULL.sat, "results/t4/saturation.json"),
                       (ROOT / "results/t1/saturation.json", "results/t1/saturation.json"),
                       (SMOKE.sat, "the T4 smoke run, on battery: a clean machine is usually faster, so this is an upper bound"),
                       (ROOT / "results/t1/smoke/saturation.json", "the T1 smoke run, on battery: likewise an upper bound")):
        if path.exists():
            return json.loads(path.read_text())["qps"], note
    return 1200.0, "assumed"


def phase_eta(sat: float | None = None) -> None:
    sat, note = (sat, "given") if sat else known_saturation()
    fmt = lambda s: f"{s / 3600:.1f} h"  # noqa: E731
    n4, s4 = t4_eta(sat)
    n1, s1 = t1_eta(sat)
    print(f"saturation {sat:.0f} QPS ({note}); {ROUNDS} measured rounds per run, {RUN_OVERHEAD_S:g} s overhead per run")
    print(f"T1 grid: {n1} runs, {fmt(s1)}")
    print(f"T4 grid: {n4} runs, {fmt(s4)}")
    nb, sb = bal_eta(sat)
    print(f"T4 balanced-split acceptance grid (`bal`): {nb} runs, {fmt(sb)}")
    print(f"both, plus the two analyses (~10 min): {fmt(s1 + s4 + 600)}")
    print("(a run's length is its schedule, 2,100 rounds x w / (rho x saturation): half the saturation, twice the time)")


def phase_list() -> None:
    """The exact commands of the real runs (the grid needs the frozen saturation)."""
    print("# 0. build, then the guard-checked driver (AC power, Low Power Mode off; it re-execs under caffeinate -dims)")
    print("cargo build --release")
    print("uv run scripts/t4_runs.py sat && uv run scripts/t4_runs.py grid")
    print("uv run scripts/t4_report.py analyze && uv run scripts/t4_report.py tables")
    print("# the balanced split's acceptance grid (separate runs, the same saturation):")
    print("uv run scripts/t4_runs.py bal")
    print("uv run scripts/t4_report.py analyze --bal && uv run scripts/t4_report.py tables --bal && uv run scripts/t4_report.py accept")
    if not FULL.sat.exists():
        print("# the grid's commands depend on results/t4/saturation.json (phase sat); with SAT = that QPS, each run is:")
        for arm in ("coded", f"coded-g{CONTROL_GROUP}", "batched-g2", f"batched-g{GROUP}", "batched-g8",
                    f"batched-g{GROUP}-queue", "batched-g8-queue", "batched-g16-queue", "batched-bal", "coded-bal"):
            print(f"#   {arm:17s}: target/release/load {' '.join(arm_args(arm))} {' '.join(common_args())} --mode burst "
                  "--tasks-file <cell>.tasks.jsonl --rho <rho> --sat-qps <SAT> --tasks <n> --warmup-secs 1 --seed <seed>")
        print(f"# {sum(1 for _ in plan())} runs:")
        for name, *_ in plan():
            print(f"#   {name}")
        print(f"# and the balanced split's grid (`bal`), {sum(1 for _ in plan(rhos=BAL_RHOS, arms_of=bal_arms_of))} runs under results/t4/bal/runs:")
        for name, *_ in plan(rhos=BAL_RHOS, arms_of=bal_arms_of):
            print(f"#   {name}")
        return
    for _, cmd in grid(FULL, SEEDS, RHOS, ALL_CELLS, ROUNDS):
        print(" ".join(cmd))
    for _, cmd in grid(BAL, SEEDS, BAL_RHOS, ALL_CELLS, ROUNDS, bal_arms_of):
        print(" ".join(cmd))


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["list"]:
        phase_list()
        sys.exit(0)
    if which[0] == "eta":
        phase_eta(float(which[1]) if len(which) > 1 else None)
        sys.exit(0)
    state = require_clean_machine()
    if which == ["smoke"]:
        e3_runs.MACHINE_LOG = SMOKE.base / "machine.log"
        phase_smoke(state)
        sys.exit(0)
    if state.get("dirty"):
        sys.exit("t4_runs: the machine guard was overridden; only `smoke` may run on a dirty machine")
    if which == ["all"]:
        which = ["sat", "grid"]
    e3_runs.MACHINE_LOG = FULL.base / "machine.log"
    for name in which:
        if name == "bal":
            phase_bal()
        else:
            {"sat": phase_sat, "grid": phase_grid}[name](FULL)
