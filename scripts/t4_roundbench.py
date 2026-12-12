# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""T4 microbenchmark: the burst-batched scan on real decomposed rounds.

Runs `roundbench` (src/bin/roundbench.rs) on the saved MS MARCO index for the
decomposed sub-query rounds (trecrag, bcp; w = 4, 8, 16) and their shuffled
controls, one thread, and then w = 8 again with four threads and at the B5
nprobe. Everything is deterministic work; only the times depend on the
machine, so the run goes through scripts/machine_guard.py: on AC, Low Power
Mode off, under caffeinate, or labelled dirty with
ONEBIT_ALLOW_DIRTY_MACHINE=1.

  uv run scripts/t4_roundbench.py                 # the README table
  uv run scripts/t4_roundbench.py --quick         # w = 8 only, 2 repeats
  uv run scripts/t4_roundbench.py --part threads  # re-run one part (single220, single256, threads, w1)
  uv run scripts/t4_roundbench.py --report-only   # re-print the tables from the last run

Writes results/t4/roundbench.jsonl (one line per tasks file and arm) and
results/t4/roundbench.md (the tables below).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from machine_guard import require_clean_machine, state_text, taskset_prefix  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
WL = REPO / "data" / "workloads"
OUT = REPO / "results" / "t4"
INDEX = "data/index/msmarco_n2200_s1.2_b6"
QUERIES = "data/workloads/subq/queries.256.f16"


def tasks(source: str, w: int, shuffled: bool) -> str:
    return f"data/workloads/shuffled/subq-{source}.w{w}.tasks.jsonl" if shuffled else f"data/workloads/subq/{source}.w{w}.tasks.jsonl"


def run(binary: Path, out: Path, files: list[str], machine: dict, *extra: str) -> None:
    # Linux: one thread on the first isolated CPU (`taskset -c BASE`); nothing on the Mac.
    cmd = [*taskset_prefix(), str(binary), "--index", INDEX, "--queries", QUERIES, "--tasks", ",".join(files),
           "--out", str(out), "--machine", json.dumps(machine), *extra]
    print("+ " + " ".join(cmd[:len(taskset_prefix()) + 9]) + " …", file=sys.stderr, flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def label(path: str) -> tuple[str, str, int]:
    name = Path(path).name.split(".")
    shuffled = "shuffled" in path
    return name[0].removeprefix("subq-"), "shuffled" if shuffled else "real", int(name[1][1:])


def report(lines: list[dict]) -> str:
    md = []
    single = [l for l in lines if l["bench"] == "roundbench"]
    for nprobe in sorted({l["nprobe"] for l in single}):
        rows = [l for l in single if l["nprobe"] == nprobe]
        kprime = rows[0]["kprime"]
        md.append(f"\n**One thread, nprobe {nprobe}, k′ {kprime}** (ms per round: mean over rounds of the median repeat; "
                  "shared = 1 − distinct lists ÷ (w·nprobe), the gate statistic as the engine realised it; "
                  "loads saved = share of code bytes not loaded again)\n")
        md.append("| rounds | w | shared | loads saved | unbatched ms | list-outer | block-outer | interleaved | scan saved (interleaved) | round saved (interleaved) |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        seen = []
        for l in rows:
            if l["tasks"] not in seen:
                seen.append(l["tasks"])
        for t in seen:
            arms = {l["arm"]: l for l in rows if l["tasks"] == t}
            src, kind, w = label(t)
            b = arms.get("interleaved") or next(iter(arms.values()))

            def cell(arm: str) -> str:
                if arm not in arms:
                    return "—"
                a = arms[arm]
                return f"{a['round_ms']['mean']:.2f} ({100 * a['saving_vs_unbatched']['round']:.1f}%)"

            md.append(f"| {src}, {kind} | {w} | {b['shared_scan_fraction']:.3f} | {b['code_load_saving']:.3f} | "
                      f"{arms['unbatched']['round_ms']['mean']:.2f} | {cell('list-outer')} | {cell('block-outer')} | {cell('interleaved')} | "
                      f"{100 * b['saving_vs_unbatched']['scan']:.1f}% | {100 * b['saving_vs_unbatched']['round']:.1f}% |")
    threads = [l for l in lines if l["bench"] == "roundbench-threads"]
    if threads:
        n = threads[0]["threads"]
        md.append(f"\n**{n} threads at once, nprobe {threads[0]['nprobe']}** (each thread answers every round, one lap per arm, arms interleaved; ms per round per thread: median lap [fastest, slowest lap], and the time saved vs unbatched)\n")
        md.append("| rounds | w | unbatched ms | list-outer | block-outer | interleaved | rounds/s unbatched → interleaved |")
        md.append("|---|---|---|---|---|---|---|")
        seen = []
        for l in threads:
            if l["tasks"] not in seen:
                seen.append(l["tasks"])
        for t in seen:
            arms = {l["arm"]: l for l in threads if l["tasks"] == t}
            src, kind, w = label(t)
            cell = lambda a: (f"{arms[a]['round_ms']['mean']:.2f} [{arms[a]['round_ms']['lap_min']:.2f}, {arms[a]['round_ms']['lap_max']:.2f}] "  # noqa: E731
                              f"({100 * arms[a]['saving_vs_unbatched']:.1f}%)") if a in arms else "—"
            md.append(f"| {src}, {kind} | {w} | {cell('unbatched').rsplit(' (', 1)[0]} | {cell('list-outer')} | {cell('block-outer')} | "
                      f"{cell('interleaved')} | {arms['unbatched']['rounds_per_s']:.0f} → {arms['interleaved']['rounds_per_s']:.0f} |")
    w1 = [l for l in lines if l["bench"] == "roundbench-w1"]
    if w1:
        md.append("\n**w = 1** (`search` vs `search_round` with one query; ms per query, mean over queries of the median repeat; "
                  "in brackets the lowest and highest per-repeat mean, i.e. each arm's spread against itself)\n")
        md.append("| queries | nprobe | search | search_round | ratio |")
        md.append("|---|---|---|---|---|")
        for l in w1:
            s, r = l["search_ms"], l["search_round_ms"]
            md.append(f"| {l['queries']} ({label(l['tasks'])[0]}) | {l['nprobe']} | {s['mean']:.4f} [{s['repeat_mean_min']:.4f}, {s['repeat_mean_max']:.4f}] | "
                      f"{r['mean']:.4f} [{r['repeat_mean_min']:.4f}, {r['repeat_mean_max']:.4f}] | {l['ratio']:.4f} |")
    m = lines[0].get("machine") or {}
    md.insert(0, f"Machine state: {state_text(m)}. git {lines[0].get('git')}, kernel {single[0].get('kernel')}.")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-rounds", type=int, default=105, help="rounds per tasks file (trecrag has 105, bcp 300)")
    ap.add_argument("--kprime", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4, help="the concurrent table (performance cores of the Mac)")
    ap.add_argument("--part", default="all", help="all, or a comma list of: single220, single256, threads, w1")
    args = ap.parse_args()
    out = OUT / "roundbench.jsonl"
    if not args.report_only:
        machine = require_clean_machine()
        target = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
        target = target if target.is_absolute() else REPO / target
        subprocess.run(["cargo", "build", "--release", "--bin", "roundbench"], cwd=REPO, check=True)
        binary = target / "release" / "roundbench"
        OUT.mkdir(parents=True, exist_ok=True)
        common = ["--kprime", str(args.kprime), "--k", "50", "--max-rounds", str(args.max_rounds)]
        reps = ["--reps", str(2 if args.quick else args.reps)]
        widths = [8] if args.quick else [4, 8, 16]
        pairs = [tasks(s, w, sh) for s in ("trecrag", "bcp") for w in widths for sh in (False, True)]
        w8 = [tasks(s, 8, sh) for s in ("trecrag", "bcp") for sh in (False, True)]
        # Each part replaces its own lines of the result file and leaves the
        # others, so one part can be re-run (`--part`) after a disturbed run.
        parts = {
            "single220": (lambda l: l["bench"] == "roundbench" and l["nprobe"] == 220,
                          lambda tmp: run(binary, tmp, pairs, machine, "--nprobe", "220", *common, *reps)),
            "single256": (lambda l: l["bench"] == "roundbench" and l["nprobe"] == 256,
                          lambda tmp: run(binary, tmp, w8, machine, "--nprobe", "256", *common, *reps)),
            "threads": (lambda l: l["bench"] == "roundbench-threads",
                        lambda tmp: run(binary, tmp, w8[:2], machine, "--nprobe", "220", *common, *reps,
                                        "--threads", str(args.threads), "--threads-only")),
            "w1": (lambda l: l["bench"] == "roundbench-w1",
                   lambda tmp: run(binary, tmp, w8[:1], machine, "--nprobe", "220", *common, *reps, "--arms", "unbatched", "--w1")),
        }
        for name in (parts if args.part == "all" else args.part.split(",")):
            mine, go = parts[name]
            tmp = OUT / f"roundbench.{name}.tmp"
            tmp.unlink(missing_ok=True)
            go(tmp)
            kept = [l for l in (out.read_text().splitlines() if out.exists() else []) if l.strip() and not mine(json.loads(l))]
            new = [l for l in tmp.read_text().splitlines() if l.strip() and mine(json.loads(l))]
            out.write_text("\n".join(kept + new) + "\n")
            tmp.unlink()
    lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    md = report(lines)
    (OUT / "roundbench.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
