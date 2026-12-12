# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""E3 measurement driver: every load run of the baseline report, in an
interleaved order, resumable (a run whose summary exists is skipped).

    uv run scripts/e3_runs.py null       # harness: null engine, A/A/A/A per point
    uv run scripts/e3_runs.py sat        # closed-loop saturation, 3 interleaved passes
    uv run scripts/e3_runs.py grid       # decomposed sub-query rounds + shuffled controls
    uv run scripts/e3_runs.py aa         # the key coded points again (same seeds): noise floor
    uv run scripts/e3_runs.py drg        # DeepResearchGym sessions, recorded think times x0.001
    uv run scripts/e3_runs.py dispersed  # subq w = 8 as a Poisson stream of single sub-queries
    uv run scripts/e3_runs.py all

Layout: one summary per run in results/e3/runs/<point>__s<seed>[<rep>].json,
its records in results/raw/e3/<same>.csv. A *point* is (source, kind, w, mode,
rho); its runs differ in the arrival seed and are pooled by scripts/e3_report.py.

Interleaving (PLAN §4.4): the outer loops are seed and rho, the inner loop is
the configuration, so the configurations being compared (real vs shuffled, the
widths) run back to back in the same thermal state, and every point is spread
over the whole session.

A run during which the machine slept (wall clock ahead of the monotonic
clock) is set aside under results/raw/e3/sleep_contaminated/ and repeated.

On Linux every `load` gets `--pin BASE` (scripts/machine_guard.py: BASE is
ONEBIT_PIN_BASE, default 2): worker i on CPU BASE + i, the generator thread
on BASE + workers; a run whose summary says a thread could not be pinned is
an error. On the Mac nothing is added (no affinity there; QoS class instead).

Before each phase the script refuses to start while another bench / load /
faiss process is running, and logs the load average and the five busiest
processes to results/e3/machine.log. Each run's own summary carries the load
average before and after.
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
import machine_guard  # noqa: E402
from machine_guard import require_clean_machine  # noqa: E402  (AC power, no Low Power Mode, no sleep)

ROOT = Path(__file__).resolve().parent.parent
LOAD = ROOT / "target/release/load"
INDEX = "data/index/msmarco_n2200_s1.2_b6"
RUNS = ROOT / "results/e3/runs"
RAW = ROOT / "results/raw/e3"
SAT = ROOT / "results/e3/saturation.json"
MACHINE_LOG = ROOT / "results/e3/machine.log"

DEFAULT = {"nprobe": 256, "kprime": 2000}
CHEAP = {"nprobe": 64, "kprime": 1000}
RHOS = (0.3, 0.5, 0.7, 0.8, 0.9)
SEEDS = (1, 2, 3, 4, 5)
THINK_SCALE = 0.001

QSETS = {
    "subq": ("data/workloads/subq/queries.256.f16", "data/workloads/subq/queries.meta.json"),
    "drg": ("data/workloads/drg/queries.256.f16", "data/workloads/drg/queries.meta.json"),
    "dev": ("data/msmarco/emb/queries/dev.256.f16", "data/msmarco/emb/queries/meta.json"),
}


def tasks_file(src: str, kind: str, w: int) -> str:
    if kind == "real":
        return f"data/workloads/subq/{src}.w{w}.tasks.jsonl"
    return f"data/workloads/shuffled/subq-{src}.w{w}.tasks.jsonl"


def machine_note(phase: str) -> None:
    """Wait for stray measurement processes to go away, then log the state."""
    me = os.getpid()
    for _ in range(120):
        out = subprocess.run(["pgrep", "-fl", r"target/release/(bench|load|build-index|gt)|faiss_compare|gt\.py|scripts/embed(_queries)?\.py"],
                             capture_output=True, text=True).stdout
        stray = [ln for ln in out.splitlines() if str(me) not in ln.split()[0] and "e3_runs" not in ln and "pgrep" not in ln]
        if not stray:
            break
        print(f"waiting for: {stray[0][:100]}", flush=True)
        time.sleep(10)
    else:
        sys.exit("another measurement process is still running")
    # Busiest first: BSD ps sorts by CPU with -r; procps (Linux) needs --sort (its -r means "running only").
    by_cpu = ["-r"] if sys.platform == "darwin" else ["--sort=-pcpu"]
    top = subprocess.run(["ps", "-Ao", "pcpu,comm", *by_cpu], capture_output=True, text=True).stdout.splitlines()[1:6]
    la = os.getloadavg()
    MACHINE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(MACHINE_LOG, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase, "loadavg": la,
                            "top_cpu": [" ".join(t.split()) for t in top]}) + "\n")
    print(f"[{phase}] load average {la[0]:.1f} {la[1]:.1f} {la[2]:.1f}; busiest: {top[0].strip()[:90]}", flush=True)


def run(name: str, args: list[str]) -> None:
    out = RUNS / f"{name}.json"
    if out.exists():
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    # `load` derives the summary path with Path::with_extension("json"), which
    # would cut a name like "…_r0.3__s1" at its last dot: pass the full file name.
    cmd = [str(LOAD), *args, "--out", str(out.relative_to(ROOT)),
           "--csv", str((RAW / f"{name}.csv").relative_to(ROOT))]
    # A laptop that goes to sleep in the middle of a run ruins it (the queue
    # backs up across the gap and the cores come back cold). The wall clock
    # keeps counting through a sleep and the monotonic clock does not, so a
    # gap between the two is a sleep: set the run aside and repeat it.
    for attempt in range(4):
        machine_guard.wait_for_clean_power()
        t0, m0 = time.time(), time.monotonic()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(f"run {name} failed")
        wall, mono = time.time() - t0, time.monotonic() - m0
        slept = wall - mono
        if slept < 1.0 and machine_guard.clean_power():
            machine_guard.require_placement(json.loads(out.read_text()), name)
            break
        aside = RAW / "sleep_contaminated"
        aside.mkdir(exist_ok=True)
        out.rename(aside / f"{name}.attempt{attempt}.json")
        (RAW / f"{name}.csv").rename(aside / f"{name}.attempt{attempt}.csv")
        print(f"{time.strftime('%H:%M:%S')} {name}: the machine slept {slept:.0f}s during the run; set aside, repeating", flush=True)
        time.sleep(20)  # let the wake-up settle
    else:
        sys.exit(f"run {name}: four attempts, a sleep in each")
    print(f"{time.strftime('%H:%M:%S')} {name}  {wall:.0f}s  load {os.getloadavg()[0]:.1f}", flush=True)


def coded_args(qset: str, cfg: dict, workers: int = 3) -> list[str]:
    q, meta = QSETS[qset]
    return ["--engine", "coded", "--index", INDEX, "--no-verify", "--queries", q, "--queries-meta", meta,
            "--nprobe", str(cfg["nprobe"]), "--kprime", str(cfg["kprime"]), "--workers", str(workers),
            *machine_guard.pin_args()]  # Linux: workers on CPUs BASE.., the generator after them; nothing on the Mac


def sat_qps(key: str) -> float:
    return json.loads(SAT.read_text())["median_qps"][key]


# ---------------------------------------------------------------------------


def phase_null() -> None:
    machine_note("null")
    sat = RUNS / "null_saturation.json"
    if not sat.exists():
        RUNS.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(LOAD), "--engine", "null", "--workers", "3", *machine_guard.pin_args(), "--saturate", "--sat-secs", "5",
                        "--out", str(sat.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True)
    qps = json.loads(sat.read_text())["saturation"]["qps"]
    # Four identical runs per point (same seed, same schedule): reps a, b, c, d,
    # interleaved across the four points.
    for rep in "abcd":
        for w in (1, 8):
            for rho in (0.5, 0.8):
                # >= 10k rounds after warm-up: w = 8 at rho 0.5 offers ~1.9k rounds/s.
                run(f"null_w{w}_burst_r{rho}__s1{rep}",
                    ["--engine", "null", "--null-us", "100", "--workers", "3", *machine_guard.pin_args(), "--mode", "burst", "--width", str(w),
                     "--rho", str(rho), "--sat-qps", f"{qps:.1f}", "--duration", "12", "--warmup-secs", "1", "--seed", "1"])


def phase_sat() -> None:
    machine_note("sat")
    combos = [
        ("default_c3_subq", "subq", DEFAULT, 3), ("default_c1_subq", "subq", DEFAULT, 1),
        ("cheap_c3_subq", "subq", CHEAP, 3), ("cheap_c1_subq", "subq", CHEAP, 1),
        ("default_c3_drg", "drg", DEFAULT, 3), ("default_c1_drg", "drg", DEFAULT, 1),
        ("default_c3_dev", "dev", DEFAULT, 3), ("default_c1_dev", "dev", DEFAULT, 1),
        ("cheap_c3_dev", "dev", CHEAP, 3), ("cheap_c1_dev", "dev", CHEAP, 1),
        ("default_c2_subq", "subq", DEFAULT, 2), ("default_c4_subq", "subq", DEFAULT, 4),
    ]
    passes = 3
    for p in range(passes):
        for key, qset, cfg, c in combos:
            out = RUNS / f"sat_{key}__p{p}.json"
            if out.exists():
                continue
            subprocess.run([str(LOAD), *coded_args(qset, cfg, c), "--saturate", "--sat-secs", "10",
                            "--out", str(out.relative_to(ROOT).with_suffix(""))], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
            s = json.loads(out.read_text())
            print(f"sat {key} pass {p}: {s['saturation']['qps']:.0f} QPS, service {s['saturation']['mean_service_us']:.0f} us, "
                  f"load {s['loadavg_before'][0]:.1f}", flush=True)
    res = {"passes": {}, "median_qps": {}, "median_service_us": {}, "loadavg": {}}
    for key, _, cfg, c in combos:
        runs = [json.loads((RUNS / f"sat_{key}__p{p}.json").read_text()) for p in range(passes)]
        qps = [r["saturation"]["qps"] for r in runs]
        res["passes"][key] = qps
        res["median_qps"][key] = statistics.median(qps)
        res["median_service_us"][key] = statistics.median(r["saturation"]["mean_service_us"] for r in runs)
        res["loadavg"][key] = [r["loadavg_before"][0] for r in runs]
    res["config"] = {"default": DEFAULT, "cheap": CHEAP, "index": INDEX, "sat_secs": 10}
    SAT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["median_qps"], indent=1))


def subq_run(src: str, kind: str, w: int, rho: float, seed: int, mode: str, rounds: int, sat: float, rep: str = "") -> None:
    # One round per task. Rounds released during the 1 s warm-up are dropped
    # (in dispersed mode: rounds with any member arriving in it), so add them.
    rate_rounds = rho * sat / w
    extra = rate_rounds * 1.0 if mode == "burst" else rounds * 0.25
    n = rounds + math.ceil(extra) + 20
    run(f"subq-{src}_{kind}_w{w}_{mode}_r{rho}__s{seed}{rep}",
        [*coded_args("subq", DEFAULT), "--mode", mode, "--tasks-file", tasks_file(src, kind, w),
         "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", str(n), "--warmup-secs", "1", "--seed", str(seed)])


def phase_grid() -> None:
    machine_note("grid")
    sat = sat_qps("default_c3_subq")
    for seed in SEEDS:
        for rho in RHOS:
            if seed == 1:
                machine_note(f"grid seed {seed} rho {rho}")
            for w in (4, 8, 16):
                for src in ("trecrag", "bcp"):
                    for kind in ("real", "shuffled"):
                        if w == 16 and kind == "shuffled" and rho not in (0.5, 0.8):
                            continue  # the stress row's control only at the two key loads
                        # 5 seeds x 2,100 rounds >= 10k per point; the w = 16 stress row gets 5 x 1,000.
                        subq_run(src, kind, w, rho, seed, "burst", 1000 if w == 16 else 2100, sat)


def phase_aa() -> None:
    """The key points a second time with the same seeds (identical schedules)."""
    machine_note("aa")
    sat = sat_qps("default_c3_subq")
    for seed in SEEDS:
        for rho in (0.5, 0.8):
            for src in ("trecrag",):
                subq_run(src, "real", 8, rho, seed, "burst", 2100, sat, rep="b")


def phase_drg() -> None:
    machine_note("drg")
    sat = sat_qps("default_c3_drg")
    for seed in SEEDS:
        for rho in RHOS:
            for name, path in (("drg", "data/workloads/drg/tasks.jsonl"), ("drg-samesec", "data/workloads/drg/tasks.samesec.jsonl")):
                # 2,000 sessions (~7.2k / 6.2k rounds) per seed; warm-up drops the first second.
                run(f"{name}_real_native_burst_r{rho}__s{seed}",
                    [*coded_args("drg", DEFAULT), "--mode", "burst", "--tasks-file", path, "--think-scale", str(THINK_SCALE),
                     "--rho", str(rho), "--sat-qps", f"{sat:.1f}", "--tasks", "2000", "--warmup-secs", "1", "--seed", str(seed)])


def phase_dispersed() -> None:
    machine_note("dispersed")
    sat = sat_qps("default_c3_subq")
    for seed in SEEDS:
        for rho in (0.5, 0.8):
            for src in ("trecrag", "bcp"):
                subq_run(src, "real", 8, rho, seed, "dispersed", 2100, sat)


PHASES = {"null": phase_null, "sat": phase_sat, "grid": phase_grid, "aa": phase_aa, "drg": phase_drg,
          "dispersed": phase_dispersed}

if __name__ == "__main__":
    require_clean_machine()
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = list(PHASES)
    for name in which:
        PHASES[name]()
