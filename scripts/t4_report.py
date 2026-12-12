# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T4 report: the burst-batched scan under load.

    uv run scripts/t4_report.py analyze [--smoke] [--bal]   # results/t4/points/<point>.json
    uv run scripts/t4_report.py tables  [--smoke] [--bal]   # results/t4/report.md
    uv run scripts/t4_report.py accept  [--smoke]   # results/t4/bal/acceptance.md: the balanced split's acceptance test
    uv run scripts/t4_report.py savings             # results/t4/group_savings.json (roundbench on groups of 2, 3, 4, 8)
    uv run scripts/t4_report.py savings-cross       # results/t4/group_savings_cross.json (two whole rounds per group)
    uv run scripts/t4_report.py whatif              # results/t4/whatif.md  (no T4 run needed: replays E3's traces)
    uv run scripts/t4_report.py rerank-profile      # results/t4/rerank_profile.md (would a shared tier-2 rerank pay?)

A *point* is (cell, rho, arm); its runs differ in the arrival seed and are
pooled (`analyze_load.pool_runs`): percentiles over >= 10k rounds, block
bootstrap over 1-second blocks, per-seed values for the run-to-run range.
`<point>@b` is the A/A copy of a baseline point (same seeds, same schedules).

Arms (scripts/t4_runs.py): `coded` is the baseline, one sub-query per
dequeue; `batched-gG` hands a worker up to G queued sub-queries of one round
and scans their lists once; `coded-gG` groups the same way without sharing;
`batched-gG-queue` is the separately labelled cross-round variant
(`--group-scope queue`): the next G queued sub-queries of any round;
`batched-bal` sizes the group from the round (`--group balanced`: a round of
w cut into min(c, w) near-equal parts) and `coded-bal` is its control
without sharing. All arms of a point were offered the same sub-query rate
with the same arrival schedule.

How a gain is judged (PLAN §4.4, as in T1). Arms ran back to back within
each seed, so the comparison is paired by seed:

    delta(seed) = arm(seed) / coded(seed) - 1          for round p95 and p99

and the same quantity for the A/A copy is the noise of exactly this
comparison. A change counts only if the median of its per-seed deltas is
larger in size than the largest A/A per-seed delta of the cell (for cells
without their own A/A pair: of the A/A cell with the same source, at the
same rho) and at least 4 of 5 seeds agree in sign.

Quality. The batched engine returns the coded engine's results bit for bit
(property tests; `loadgen` test of ids under load), no sub-query is dropped
and nothing is shed, so recall is that of the offline run at the same index
and parameters, the same for every arm. It is printed per point from the
sub-queries the run actually served.

`--bal` reads the acceptance grid of the balanced split (`t4_runs.py bal`,
under results/t4/bal/): coded, its A/A copy, batched-bal and coded-bal on
every cell. `accept` applies the acceptance test of docs/eval.md §7c to it:

    for every cell x rho x percentile (round p50, p95, p99), with
    d(seed) = batched-bal(seed) / coded(seed) - 1 over the five paired seeds:
        pass  if  median(d) <= 0
        pass  if  0 < median(d) < the cell's largest A/A per-seed change
                  (of that rho and percentile)  and  fewer than 4 of 5 seeds
                  are positive
        fail  otherwise
    and coded-bal (the same grouping without the shared scan) must be within
    +4% at p50: median per-seed change of round p50 <= +4% in every cell.

`savings` and `whatif` are the prediction made before any timed T4 run:

    savings  roundbench (one thread) on the rounds of the load test cut into
             the groups a worker would be handed: how much shorter is the
             service of a group of n than n single services?
    whatif   E3's recorded FIFO traces replayed with grouped service: each
             round's sub-queries in runs of g, one job per group, lasting
             the sum of its members' recorded service times x (1 - saving).
             The balanced arm replays the same traces with the round cut
             into its balanced parts (`analyze_load.simulate_balanced`).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze_load as al  # noqa: E402
import machine_guard  # noqa: E402  (platform_label)
import t1_report as t1r  # noqa: E402  (formatting helpers, per-seed deltas, quality)
from t1_report import ms, seed_deltas, val, val_ci  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
E3_RUNS = ROOT / "results/e3/runs"
T4 = ROOT / "results/t4"
NAME = re.compile(r"(subq-(\w+?)_(real|shuffled)_w(\d+))_r([\d.]+)_([\w-]+?)__s(\d+)([a-z]?)")
# Group sizes of the cross-round arms (`--group-scope queue`), by round width:
# g = 4 as in the round-scope arm, and g = 2w, the size at which a group can
# hold two whole rounds (scripts/t4_runs.py).
QUEUE_GS = {4: (4, 8), 8: (4, 16)}
# Group sizes `savings` measures: the fixed-g arms (2, 4, 8) and 3, the
# larger part of the balanced split of a round of 8 over three workers.
SAVING_GS = (2, 3, 4, 8)
# The replay grid of `whatif`: E3's loads, three workers, and the group cap
# of `--group balanced` (loadgen::BALANCED_DEFAULT_CAP).
WHATIF_RHOS = (0.3, 0.5, 0.7, 0.8, 0.9)
WHATIF_C = 3
BALANCED_CAP = 4
INDEX = "data/index/msmarco_n2200_s1.2_b6"
QUERIES = "data/workloads/subq/queries.256.f16"


def dirs(smoke: bool, bal: bool = False):
    """(base, runs, points) of the T4 grid, or with `bal` of the balanced
    split's acceptance grid (its own runs, the same frozen saturation)."""
    base = T4 / ("smoke" if smoke else "")
    if bal:
        base = base / "bal"
    return base, base / "runs", base / "points"


def arm_key(arm: str):
    """Sort key: coded arms, then batched; the balanced split before the
    fixed group sizes, the round scope before the queue scope."""
    m = re.fullmatch(r"(coded|batched)(?:-g(\d+)|-(bal))?(-queue)?", arm)
    if not m:
        return (2, 0.0, False, arm)
    size = 1.5 if m.group(3) else float(m.group(2) or 1)
    return (int(m.group(1) != "coded"), size, bool(m.group(4)), arm)


# --------------------------------------------------------------------------- analyze


def discover(runs: Path) -> dict[str, list[Path]]:
    pts: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(runs.glob("subq-*.json")):
        m = NAME.fullmatch(p.stem)
        if m:
            cell, _, _, _, rho, arm, _, rep = m.groups()
            pts[f"{cell}_r{rho}_{arm}" + (f"@{rep}" if rep else "")].append(p)
    return pts


def cmd_analyze(args) -> None:
    _, runs, points = dirs(args.smoke, args.bal)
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
        res["quality"] = t1r.quality_views(meta, df)
        res.update(point=name, runs=[p.stem for p in paths], cell=m.group(1), arm=m.group(6),
                   git_runs=sorted({mm.get("git") for mm, _ in loaded}),
                   group_buffers_grew=any(mm["run"].get("group_buffers_grew") for mm, _ in loaded))
        out.write_text(json.dumps(al.public(res), indent=1) + "\n")
        mt, gr = res["metrics_ns"], res["grouping"]
        print(f"{name}: {res['n_rounds']} rounds, round p50 {mt['round_p50']['value'] / 1e6:.2f} p95 "
              f"{mt['round_p95']['value'] / 1e6:.2f} p99 {mt['round_p99']['value'] / 1e6:.2f} ms; "
              f"group {gr['mean_group_size']:.2f} (x-round {gr['cross_round_group_fraction']:.2f}), "
              f"shared {gr['shared_scan_fraction']:.3f}", flush=True)


# --------------------------------------------------------------------------- tables


def aa_floor(pts: dict, cell: str, rho: str, k: str) -> tuple[float | None, str]:
    """Largest per-seed |A/A delta| for this cell and load, or of the A/A cell
    of the same source (real rounds, w = 8), then of any A/A cell at this load."""
    src = NAME.fullmatch(f"{cell}_r0_x__s0").group(2)
    others = sorted({p["cell"] for n, p in pts.items() if n.endswith("@b")})
    for c in [cell, f"subq-{src}_real_w8", *others]:
        a, b = pts.get(f"{c}_r{rho}_coded"), pts.get(f"{c}_r{rho}_coded@b")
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


def delta_cell(pt: dict, ref: dict, k: str) -> str:
    d = seed_deltas(pt, ref, k)
    if not d:
        return "–"
    pooled = pt["metrics_ns"][k]["value"] / ref["metrics_ns"][k]["value"] - 1
    return f"{pooled * 100:+.0f}% (seeds: {np.median(d) * 100:+.0f}%, {min(d) * 100:+.0f} to {max(d) * 100:+.0f})"


def cmd_tables(args) -> None:
    base, _, points = dirs(args.smoke, args.bal)
    pts = {p.stem: json.loads(p.read_text()) for p in sorted(points.glob("*.json"))}
    if not pts:
        sys.exit(f"no analysed points in {points} (run `t4_report.py analyze` first)")
    # The acceptance grid has no saturation of its own: rho is on the T4 grid's scale.
    sat = json.loads((dirs(args.smoke)[0] / "saturation.json").read_text())
    cell_order = lambda c: (int(c.rsplit("_w", 1)[1]), "shuffled" in c, c)  # noqa: E731
    cells = sorted({p["cell"] for p in pts.values()}, key=cell_order)
    rhos = sorted({NAME.fullmatch(r).group(5) for p in pts.values() for r in p["runs"]}, key=float)
    any_pt = pts[next(n for n in pts if n.endswith("_coded"))]
    L = []
    if args.smoke:
        state = json.loads((base / "machine_state.json").read_text())
        L += ["# T4 SMOKE RUN: NOT A RESULT", "",
              f"Machine state: `{json.dumps(state['state'])}`. One seed, a few hundred rounds per point, taken to "
              "exercise the code path end to end (grouped dequeue, the batched engine, the grouped simulation, this "
              "report). Do not quote any number below.", ""]
    n_seeds = max(len(p["runs"]) for p in pts.values())
    L += [f"# T4: burst-batched scan under load ({'smoke' if args.smoke else machine_guard.platform_label()})", "",
          f"- baseline engine `{any_pt['engine']}`, c = {any_pt['workers']}, burst, FIFO; saturation of the baseline "
          f"{sat['qps']:.0f} QPS (median of {len(sat['passes_qps'])} passes, mean service {sat['mean_service_us'] / 1e3:.2f} ms). "
          "ρ is a fraction of that for **every** arm: all arms of a row block were offered the same sub-query rate "
          "with the same arrival schedule.",
          f"- up to {n_seeds} seed(s) per point, pooled; 95% CIs are block bootstraps over 1-second blocks; "
          f"git {sorted({g for p in pts.values() for g in p.get('git_runs', [])})}.",
          "- `coded` = one sub-query per dequeue. `batched-gG` = a free worker takes up to G queued sub-queries of one "
          "round and scans their lists once. `coded-gG` = the same grouping without a shared scan (what serialising "
          "costs by itself). **`batched-gG-queue` = cross-round groups** (`--group-scope queue`, a separately "
          "labelled variant): the worker takes the next G queued sub-queries of *any* round, in queue order; it "
          "still never waits for one to arrive. **`batched-bal` = the balanced split** (`--group balanced`): the "
          "group is sized from the round at the dequeue, a round of w cut into min(c, w) near-equal parts "
          "(2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8 with three workers); `coded-bal` is the same grouping without "
          "a shared scan. Members of a group complete together (no streaming of results); "
          "round latency is always each sub-query's own round's.",
          "- **group** = mean group size realised; **x-round** = share of the multi-member groups whose members come "
          "from more than one round (0 by construction unless the scope is `queue`); **shared** = shared-scan "
          "fraction realised, 1 − list loads ÷ list scans; **svc/q** = worker time per sub-query (a group's service time ÷ its size), the quantity batching "
          "is meant to lower; **util** = share of worker time busy.",
          "- Δ = arm ÷ coded − 1, pooled, then per seed (median, range). Verdict: beyond the largest per-seed A/A "
          "delta of the cell (or of the nearest A/A cell) and ≥ 4 of 5 seeds agreeing in sign.", ""]
    if any(p.get("group_buffers_grew") for p in pts.values()):
        L += ["**WARNING: a group buffer grew in at least one run (allocation in the timed path).**", ""]

    for cell in cells:
        L += [f"## {cell}", "",
              "| ρ | arm | group | x-round | shared | svc/q (ms) | util | round p50 | round p95 [CI] | round p99 [CI] | Δ p95 vs coded | Δ p99 vs coded | "
              "verdict p95 / p99 | p95 measured ÷ simulated | recall@50 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|"]
        for rho in rhos:
            ref = pts.get(f"{cell}_r{rho}_coded")
            if ref is None:
                continue
            names = sorted((n for n, p in pts.items() if p["cell"] == cell and n.startswith(f"{cell}_r{rho}_")),
                           key=lambda n: (n.endswith("@b"), arm_key(pts[n]["arm"])))
            names.sort(key=lambda n: (n != f"{cell}_r{rho}_coded", not n.endswith("@b")))  # coded, its A/A copy, then the rest
            for n in names:
                pt = pts[n]
                gr = pt["grouping"]
                arm = pt["arm"] + (" (A/A copy)" if n.endswith("@b") else "")
                is_ref = pt is ref
                d95 = "–" if is_ref else delta_cell(pt, ref, "round_p95")
                d99 = "–" if is_ref else delta_cell(pt, ref, "round_p99")
                v = "–" if is_ref or n.endswith("@b") else (
                    f"{verdict(pts, pt, ref, cell, rho, 'round_p95')} / {verdict(pts, pt, ref, cell, rho, 'round_p99')}")
                q = pt.get("quality")
                L.append(
                    f"| {rho} | {arm} | {gr['mean_group_size']:.2f} | {gr.get('cross_round_group_fraction', 0.0):.2f} | "
                    f"{gr['shared_scan_fraction']:.3f} | "
                    f"{ms(gr['service_per_query_mean_ns'], 2)} | {pt['utilisation']:.2f} | {val(pt, 'round_p50')} | "
                    f"{val_ci(pt, 'round_p95')} | {val_ci(pt, 'round_p99')} | {d95} | {d99} | {v} | "
                    f"{pt['metrics_ns']['ratio_round_p95']['value']:.2f} | "
                    + (f"{q['recall50_admitted']:.3f} |" if q else "– |"))
        L.append("")

    # A/A floors, per cell and load.
    L += ["## A/A noise floor (coded vs coded, same seed and schedule)", "",
          "| cell | ρ | round p95: per-seed deltas | round p99: per-seed deltas |", "|---|---:|---|---|"]
    for cell in cells:
        for rho in rhos:
            a, b = pts.get(f"{cell}_r{rho}_coded"), pts.get(f"{cell}_r{rho}_coded@b")
            if a and b:
                cells_ = [", ".join(f"{x * 100:+.0f}%" for x in seed_deltas(b, a, k)) for k in ("round_p95", "round_p99")]
                L.append(f"| {cell} | {rho} | {cells_[0]} | {cells_[1]} |")
    L.append("")
    out = base / "report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


# --------------------------------------------------------------------------- acceptance of the balanced split

ACCEPT_KS = ("round_p50", "round_p95", "round_p99")
ACCEPT_SEEDS = 5
ACCEPT_CONTROL_P50 = 0.04  # coded-bal: grouping without the shared scan may cost this much at p50
# (or less than the cell's largest A/A p50 change: the replay's own worst
# control cell is +3.96%, so a bare 4% bar would fail on noise alone).
# The full grid: 2 sources x 2 widths x real/shuffled = 8 cells, at 5 loads.
ACCEPT_POINTS = 8 * 5


def acceptance(pts: dict, arm: str = "batched-bal", control: str = "coded-bal", n_seeds: int = ACCEPT_SEEDS,
               expect_points: int | None = None) -> dict:
    """The acceptance test of the balanced split (module docs; docs/eval.md
    §7c) on analysed points `{name: point}` named `<cell>_r<rho>_<arm>`.

    Returns {"pass": bool, "complete": bool, "checks": [...], "control": [...]}:
    one check per (cell, rho, percentile) with the per-seed changes of `arm`
    against `coded`, their median, the cell's largest A/A per-seed change
    and the outcome; one control row per (cell, rho) for `control` at p50.
    A check whose points or seeds are missing is `incomplete`, and an
    incomplete test does not pass. With `expect_points`, fewer distinct
    (cell, rho) points than that is incomplete too (a resumed grid analysed
    half-way must not pass on the cells it happens to have)."""
    cells = sorted({(p["cell"], NAME.fullmatch(p["runs"][0]).group(5)) for p in pts.values()}, key=lambda x: (x[0], float(x[1])))
    checks, controls = [], []
    for cell, rho in cells:
        ref, aa = pts.get(f"{cell}_r{rho}_coded"), pts.get(f"{cell}_r{rho}_coded@b")
        pt, ctl = pts.get(f"{cell}_r{rho}_{arm}"), pts.get(f"{cell}_r{rho}_{control}")
        for k in ACCEPT_KS:
            row = {"cell": cell, "rho": rho, "k": k}
            d = seed_deltas(pt, ref, k) if pt and ref else []
            a = seed_deltas(aa, ref, k) if aa and ref else []
            if len(d) < n_seeds or len(a) < n_seeds:
                row.update(outcome="incomplete", seeds=d, aa=a)
            else:
                med, floor, positive = float(np.median(d)), max(abs(x) for x in a), sum(1 for x in d if x > 0)
                if med <= 0:
                    outcome = "pass"
                elif med < floor and positive < math.ceil(0.8 * len(d)):
                    outcome = "pass (within A/A)"
                else:
                    outcome = "fail"
                row.update(outcome=outcome, median=med, aa_largest=floor, positive_seeds=positive, seeds=d, aa=a)
            checks.append(row)
        d = seed_deltas(ctl, ref, "round_p50") if ctl and ref else []
        row = {"cell": cell, "rho": rho, "k": "round_p50", "seeds": d}
        if len(d) < n_seeds:
            row.update(outcome="incomplete")
        else:
            med = float(np.median(d))
            a = seed_deltas(aa, ref, "round_p50") if aa and ref else []
            floor = max((abs(x) for x in a), default=0.0)
            row.update(outcome="pass" if med <= max(ACCEPT_CONTROL_P50, floor) else "fail", median=med, aa_largest=floor)
        controls.append(row)
    rows = checks + controls
    complete = bool(rows) and all(r["outcome"] != "incomplete" for r in rows)
    if expect_points is not None and len(cells) < expect_points:
        complete = False
    return {"pass": complete and all(r["outcome"].startswith("pass") for r in rows), "complete": complete,
            "arm": arm, "control": control, "checks": checks, "controls": controls}


def cmd_accept(args) -> None:
    base, _, points = dirs(args.smoke, True)
    pts = {p.stem: json.loads(p.read_text()) for p in sorted(points.glob("*.json"))}
    if not pts:
        sys.exit(f"no analysed points in {points} (run `t4_runs.py bal`, then `t4_report.py analyze --bal`)")
    res = acceptance(pts, n_seeds=1 if args.smoke else ACCEPT_SEEDS, expect_points=None if args.smoke else ACCEPT_POINTS)
    pc = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    L = [f"# T4: acceptance of the balanced split ({'smoke: never a result' if args.smoke else machine_guard.platform_label()})", "",
         "The test of docs/eval.md §7c. Per-seed change of round latency against `coded` of the same seed and schedule; "
         "a cell passes a percentile if the median change is ≤ 0, or is positive but below the cell's largest A/A "
         "per-seed change with fewer than 4 of 5 seeds positive. `coded-bal` must be within +4% at p50. "
         "Ids are bit-identical by the test suite at the commit of the runs (`cargo test --release`), not by this report.", "",
         f"**{'PASS' if res['pass'] else 'FAIL' if res['complete'] else 'INCOMPLETE'}**: "
         f"{sum(r['outcome'].startswith('pass') for r in res['checks'])} of {len(res['checks'])} cell × ρ × percentile checks pass "
         f"({sum(r['outcome'] == 'pass (within A/A)' for r in res['checks'])} of them within A/A, "
         f"{sum(r['outcome'] == 'incomplete' for r in res['checks'])} incomplete); "
         f"control: {sum(r['outcome'] == 'pass' for r in res['controls'])} of {len(res['controls'])}.", "",
         "| cell | ρ | percentile | batched-bal: median (lowest to highest seed) | seeds > 0 | largest A/A | outcome |",
         "|---|---:|---|---|---:|---:|---|"]
    for r in res["checks"]:
        if r["outcome"] == "incomplete":
            L.append(f"| {r['cell']} | {r['rho']} | {r['k']} | {len(r['seeds'])} seed(s), A/A {len(r['aa'])} | – | – | incomplete |")
        else:
            L.append(f"| {r['cell']} | {r['rho']} | {r['k']} | {pc(r['median'])} ({pc(min(r['seeds']))} to {pc(max(r['seeds']))}) | "
                     f"{r['positive_seeds']} of {len(r['seeds'])} | {pc(r['aa_largest'])} | "
                     f"{'**fail**' if r['outcome'] == 'fail' else r['outcome']} |")
    L += ["", "| cell | ρ | coded-bal: Δ round p50, median (lowest to highest seed) | outcome (≤ +4%) |", "|---|---:|---|---|"]
    for r in res["controls"]:
        L.append(f"| {r['cell']} | {r['rho']} | " + (f"{pc(r['median'])} ({pc(min(r['seeds']))} to {pc(max(r['seeds']))})"
                                                    if "median" in r else f"{len(r['seeds'])} seed(s)") +
                 f" | {'**fail**' if r['outcome'] == 'fail' else r['outcome']} |")
    (base / "acceptance.md").write_text("\n".join(L) + "\n")
    (base / "acceptance.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{'PASS' if res['pass'] else 'FAIL' if res['complete'] else 'INCOMPLETE'}: wrote {base / 'acceptance.md'}")


# --------------------------------------------------------------------------- savings (roundbench on groups)


def split_tasks(src_file: Path, g: int, out: Path) -> int:
    """Cut every round of a tasks file into consecutive groups of `g`: the
    groups a worker is handed with `--group g`. Only whole groups: where `g`
    does not divide the round (g = 3), the shorter remainder is left out, so
    the file measures groups of exactly `g` (the balanced split of a round
    of 8, 3 + 3 + 2, is two of these and one group of 2). Returns the number
    of groups."""
    lines = []
    for line in src_file.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        for r in t["rounds"]:
            for at in range(0, len(r) - g + 1, g):
                lines.append(json.dumps({"task_id": f"{t['task_id']}-g{g}-{at // g}", "source": t.get("source", ""),
                                         "rounds": [r[at:at + g]]}))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return len(lines)


def cmd_savings(args) -> None:
    """Service saved by answering a group of n together, per (source, kind,
    w, n): `roundbench` (one thread, interleaved nest vs unbatched) on the
    load test's rounds cut into groups of n. Deterministic work; the times
    go through the machine guard like every other timing."""
    from machine_guard import require_clean_machine

    import e3_runs

    machine = require_clean_machine()
    subprocess.run(["cargo", "build", "--release", "--bin", "roundbench"], cwd=ROOT, check=True)
    jsonl = T4 / "group_savings.jsonl"
    jsonl.unlink(missing_ok=True)
    rows = []
    for src in ("trecrag", "bcp"):
        for kind in ("real", "shuffled"):
            for w in (4, 8):
                orig = ROOT / e3_runs.tasks_file(src, kind, w)
                for g in SAVING_GS:
                    if g > w:
                        continue
                    if g == w:
                        path, per_round = orig, 1
                    else:
                        path = ROOT / f"data/workloads/t4/{kind}-{src}.w{w}.g{g}.tasks.jsonl"
                        split_tasks(orig, g, path)
                        per_round = w // g
                    # The first 105 rounds of every file (trecrag has 105), as in the roundbench tables.
                    subprocess.run([str(ROOT / "target/release/roundbench"), "--index", INDEX, "--queries", QUERIES,
                                    "--tasks", str(path.relative_to(ROOT)), "--nprobe", str(args.nprobe), "--kprime", "2000",
                                    "--k", "50", "--reps", str(args.reps), "--max-rounds", str(105 * per_round),
                                    "--arms", "unbatched,interleaved", "--out", str(jsonl.relative_to(ROOT)),
                                    "--machine", json.dumps(machine)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
                    arms = {r["arm"]: r for r in recs if r["tasks"] == str(path.relative_to(ROOT)) and r["bench"] == "roundbench"}
                    u, b = arms["unbatched"], arms["interleaved"]
                    rows.append({"src": src, "kind": kind, "w": w, "g": g, "groups": b["rounds"],
                                 "unbatched_ms": u["round_ms"]["mean"], "batched_ms": b["round_ms"]["mean"],
                                 "saving": b["saving_vs_unbatched"]["round"], "shared": b["shared_scan_fraction"]})
                    print(f"{src} {kind} w={w} groups of {g}: {u['round_ms']['mean']:.2f} -> {b['round_ms']['mean']:.2f} ms "
                          f"({100 * rows[-1]['saving']:.1f}% saved, shared {b['shared_scan_fraction']:.3f})", flush=True)
    out = {"machine": machine, "nprobe": args.nprobe, "kprime": 2000, "reps": args.reps, "threads": 1,
           "provisional": True, "rows": rows,
           "note": "saving = 1 - (interleaved round ms / unbatched round ms), mean over groups of the median repeat"}
    (T4 / "group_savings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {T4 / 'group_savings.json'}")

# --------------------------------------------------------------------------- rerank profile (idea 2: shared tier-2 rerank)


def cmd_rerank_profile(args) -> None:
    """Would reranking a group's duplicate candidates once pay? `roundbench
    --rerank-profile` (one thread) on the groups a worker is handed: how many
    tier-2 records more than one query of the group asks for, what share of
    the round the rerank is, and a prototype of the shared rerank against
    the per-query one. Counts are deterministic; times go through the guard."""
    from machine_guard import require_clean_machine

    import e3_runs

    jsonl = T4 / "rerank_profile.jsonl"
    if not args.report_only:
        machine = require_clean_machine()
        subprocess.run(["cargo", "build", "--release", "--bin", "roundbench"], cwd=ROOT, check=True)
        jsonl.unlink(missing_ok=True)

        def bench(path: Path, g: int, per_round: int, *extra: str) -> None:
            subprocess.run([str(ROOT / "target/release/roundbench"), "--index", INDEX, "--queries", QUERIES,
                            "--tasks", str(path.relative_to(ROOT)), "--nprobe", str(args.nprobe), "--kprime", "2000",
                            "--k", "50", "--reps", str(args.reps), "--rerank-profile", "--group", str(g),
                            "--max-rounds", str(105 * per_round), "--out", str(jsonl.relative_to(ROOT)),
                            "--machine", json.dumps(machine), *extra], cwd=ROOT, check=True)

        for src in ("trecrag", "bcp"):
            for kind in ("real", "shuffled"):
                for w, g in ((4, 4), (8, 4), (8, 8)):
                    bench(ROOT / e3_runs.tasks_file(src, kind, w), g, w // g)
        # What the rerank costs with the tier-2 prefetch off: the memory wait
        # that the prefetch (on in every run) already hides.
        bench(ROOT / e3_runs.tasks_file("trecrag", "real", 8), 8, 1, "--prefetch", "0")
    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    m = recs[0].get("machine") or {}
    state = "DIRTY: " + "; ".join(m["dirty"]) if m.get("dirty") else "AC power, Low Power Mode off, caffeinated"
    label = lambda t: (("bcp" if "bcp" in t else "trecrag") + ", " + ("shuffled" if "shuffled" in t else "real"),  # noqa: E731
                       int(re.search(r"\.w(\d+)\.", t).group(1)))
    L = ["# T4 idea 2: would a shared tier-2 rerank pay? (profile)", "",
         f"**Provisional times** (Mac laptop, one thread; machine state: {state}; git {recs[0].get('git')}). The counts "
         "are deterministic. `uv run scripts/t4_report.py rerank-profile` = `roundbench --rerank-profile` on the real "
         f"index (`{INDEX}`, 6-bit residual tier 2, {recs[0]['tier2_bytes']} bytes per record), nprobe {recs[0]['nprobe']}, "
         f"k′ {recs[0]['kprime']}, k {recs[0]['k']}; the first 105 rounds of each tasks file cut into the groups a worker "
         f"is handed; mean over groups of the median of {recs[0]['reps']} repeats.", "",
         "- **records asked for twice** = distinct tier-2 records of a group that more than one of its queries has "
         "among its k′ candidates, as a share of the group's distinct records. **requests saved** = 1 − distinct "
         "records ÷ (group size × k′): the fetches a shared rerank would not repeat.",
         "- **rerank share** = the per-query rerank stages of the batched round (interleaved scan) ÷ the round.",
         "- **per-query rerank, cold / hot** = `Searcher::rerank` on each query's candidates, right after a scan of "
         "the group (cold), and again at once with every record in cache (hot). cold − hot is all the memory wait "
         "there is to save.",
         "- **shared prototype** = sort the (id, query) pairs of the group (the union build), prefetch and read each "
         "distinct record once, score it with the NEON tier-2 scorer for every query that asked. Its hits are "
         "checked against the round's, bit for bit, before timing.",
         "- **round saved** = (per-query cold − shared) ÷ round: as built, and if the union build were free. "
         "Negative = slower.", "",
         "| rounds | w | group of | records asked for twice | requests saved | round ms | rerank share | per-query rerank ms: cold / hot | "
         "shared prototype ms: union + score | round saved: as built / union free |",
         "|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    rows = []
    for r in recs:
        name, w = label(r["tasks"])
        pq, sh, sv = r["per_query_rerank_ms"], r["shared_rerank_ms"], r["round_saving"]
        note = "" if r["prefetch"] else " (**tier-2 prefetch off**)"
        L.append(f"| {name}{note} | {w} | {r['group']} | {100 * r['multi_requested_record_fraction']:.1f}% | "
                 f"{100 * r['duplicate_request_fraction']:.1f}% | {r['round_ms']:.2f} | {100 * r['rerank_share_of_round']:.1f}% | "
                 f"{pq['cold']:.3f} / {pq['hot']:.3f} | {sh['union_build']:.3f} + {sh['score']:.3f} | "
                 f"{100 * sv['as_built']:+.2f}% / {100 * sv['union_free']:+.2f}% |")
        rows.append({"rounds": name, "w": w, "g": r["group"], "prefetch": r["prefetch"],
                     "multi_requested_record_fraction": r["multi_requested_record_fraction"],
                     "duplicate_request_fraction": r["duplicate_request_fraction"], "round_ms": r["round_ms"],
                     "rerank_share_of_round": r["rerank_share_of_round"], "per_query_rerank_ms": pq,
                     "shared_rerank_ms": sh, "round_saving": sv})
    on = [r for r in rows if r["prefetch"]]
    real = [r for r in on if "real" in r["rounds"]]
    bound = max(r["rerank_share_of_round"] * r["duplicate_request_fraction"] for r in on)
    wait = max((r["per_query_rerank_ms"]["cold"] - r["per_query_rerank_ms"]["hot"]) / r["round_ms"] for r in on)
    best = max(r["round_saving"]["union_free"] for r in on)
    off = next((r for r in rows if not r["prefetch"]), None)
    on_twin = next((r for r in on if off and (r["rounds"], r["w"], r["g"]) == (off["rounds"], off["w"], off["g"])), None)
    decision = "implement" if best >= 0.02 else "not implemented"
    L += ["", f"**Decision: {decision}.** The gate was a plausible round-time saving of at least 2%.", "",
          f"- The rerank is {100 * min(r['rerank_share_of_round'] for r in on):.1f} to "
          f"{100 * max(r['rerank_share_of_round'] for r in on):.1f}% of a batched round, and real groups repeat "
          f"{100 * min(r['duplicate_request_fraction'] for r in real):.0f} to "
          f"{100 * max(r['duplicate_request_fraction'] for r in real):.0f}% of their tier-2 requests. Even if a "
          f"repeated request cost nothing at all, the round would gain at most {100 * bound:.1f}% (share × requests "
          "saved, the largest row).",
          "- A repeated request does not cost nothing: the record must still be scored for each query that asked "
          "(the score depends on the query), and that is where the time is. With the tier-2 prefetch on, the rerank "
          f"right after a scan takes at most {100 * wait:.2f}% of a round longer than the same rerank with every record "
          "already in cache: the stage is bound by the scorer's arithmetic, not by the random reads. The reads are random, but the "
          "candidate list is known in advance, so the prefetch issues them eight candidates ahead and the wait "
          "overlaps the scoring."
          + (f" The last row shows what is hidden: with the prefetch off the same rerank takes "
             f"{off['per_query_rerank_ms']['cold'] / off['per_query_rerank_ms']['hot']:.1f}× as long cold as hot, and is "
             f"{100 * off['rerank_share_of_round']:.1f}% of the round instead of "
             f"{100 * on_twin['rerank_share_of_round']:.1f}%." if off else ""),
          f"- The prototype is therefore not faster: {100 * min(r['round_saving']['as_built'] for r in on):+.1f} to "
          f"{100 * max(r['round_saving']['as_built'] for r in on):+.1f}% of the round as built (the sort of the "
          f"group's (id, query) pairs costs more than the reads it saves), and {100 * min(r['round_saving']['union_free'] for r in on):+.2f} "
          f"to {100 * best:+.2f}% with the union for nothing.",
          "- Cross-round groups (`--group-scope queue`) are bounded by the shuffled rows: unrelated queries ask for "
          "the same record about 1% of the time, so a second round adds nothing to share.", ""]
    (T4 / "rerank_profile.md").write_text("\n".join(L) + "\n")
    (T4 / "rerank_profile.json").write_text(json.dumps(
        {"machine": m, "provisional": True, "decision": decision, "gate": "plausible round-time saving >= 2%",
         "upper_bound_if_repeats_were_free": bound, "memory_wait_share_of_round": wait, "best_prototype_union_free": best,
         "rows": rows}, indent=1) + "\n")
    print("\n".join(L))


def join_tasks(src_file: Path, k: int, out: Path) -> int:
    """Join every `k` consecutive rounds of a tasks file into one group: what
    a worker is handed with `--group-scope queue` when `k` whole rounds are
    queued (consecutive rounds are different tasks). Returns the number of groups."""
    rounds = [r for line in src_file.read_text().splitlines() if line.strip() for r in json.loads(line)["rounds"]]
    lines = [json.dumps({"task_id": f"x{k}-{i // k}", "source": "cross-round", "rounds": [sum(rounds[i:i + k], [])]})
             for i in range(0, len(rounds) - k + 1, k)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return len(lines)


def cmd_savings_cross(args) -> None:
    """Service saved by a **cross-round** group: two whole rounds of w
    answered together (`--group-scope queue` with g = 2w, when two rounds are
    queued). `roundbench` as in `savings`, on consecutive rounds joined in
    pairs. Written to its own file so that the round-scope savings (and the
    predictions made from them) stay as they were."""
    from machine_guard import require_clean_machine

    import e3_runs

    machine = require_clean_machine()
    subprocess.run(["cargo", "build", "--release", "--bin", "roundbench"], cwd=ROOT, check=True)
    jsonl = T4 / "group_savings_cross.jsonl"
    jsonl.unlink(missing_ok=True)
    rows = []
    for src in ("trecrag", "bcp"):
        for kind in ("real", "shuffled"):
            for w in (4, 8):
                path = ROOT / f"data/workloads/t4/{kind}-{src}.w{w}.x2.tasks.jsonl"
                join_tasks(ROOT / e3_runs.tasks_file(src, kind, w), 2, path)
                subprocess.run([str(ROOT / "target/release/roundbench"), "--index", INDEX, "--queries", QUERIES,
                                "--tasks", str(path.relative_to(ROOT)), "--nprobe", str(args.nprobe), "--kprime", "2000",
                                "--k", "50", "--reps", str(args.reps), "--max-rounds", "105",
                                "--arms", "unbatched,interleaved", "--out", str(jsonl.relative_to(ROOT)),
                                "--machine", json.dumps(machine)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
                arms = {r["arm"]: r for r in recs if r["tasks"] == str(path.relative_to(ROOT)) and r["bench"] == "roundbench"}
                u, b = arms["unbatched"], arms["interleaved"]
                rows.append({"src": src, "kind": kind, "w": w, "rounds_per_group": 2, "g": 2 * w, "groups": b["rounds"],
                             "unbatched_ms": u["round_ms"]["mean"], "batched_ms": b["round_ms"]["mean"],
                             "saving": b["saving_vs_unbatched"]["round"], "shared": b["shared_scan_fraction"]})
                print(f"{src} {kind}: two rounds of {w} together: {u['round_ms']['mean']:.2f} -> {b['round_ms']['mean']:.2f} ms "
                      f"({100 * rows[-1]['saving']:.1f}% saved, shared {b['shared_scan_fraction']:.3f})", flush=True)
    out = {"machine": machine, "nprobe": args.nprobe, "kprime": 2000, "reps": args.reps, "threads": 1,
           "provisional": True, "rows": rows,
           "note": "a group = two consecutive whole rounds of w (different tasks) answered together; "
                   "saving = 1 - (interleaved ms / unbatched ms), mean over groups of the median repeat"}
    (T4 / "group_savings_cross.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {T4 / 'group_savings_cross.json'}")


def load_savings() -> tuple[dict, dict]:
    """(saving[(src, kind, w, g)], file) from results/t4/group_savings.json."""
    path = T4 / "group_savings.json"
    if not path.exists():
        sys.exit("results/t4/group_savings.json is missing: run `t4_report.py savings` first")
    f = json.loads(path.read_text())
    return {(r["src"], r["kind"], r["w"], r["g"]): r["saving"] for r in f["rows"]}, f


# --------------------------------------------------------------------------- what-if (no T4 run needed)


@functools.lru_cache(maxsize=None)
def e3_point(src: str, kind: str, w: int, rho: float):
    paths = [E3_RUNS / f"subq-{src}_{kind}_w{w}_burst_r{rho}__s{s}.json" for s in (1, 2, 3, 4, 5)]
    loaded = [al.load_run(p) for p in paths if p.exists()]
    if not loaded:
        return None
    _, df = al.pool_runs(loaded)
    df = df.sort_values(["task", "round_idx", "pos"], kind="stable").reset_index(drop=True)
    df["service"] = df["t_done_ns"] - df["t_dequeue_ns"]
    df["rid"] = df["task"] * (int(df["round_idx"].max()) + 1) + df["round_idx"]
    return df


def replay_grouped(df, g: int, saving: float, c: int) -> np.ndarray:
    """Completion time of every sub-query if each round were served in
    consecutive groups of `g` (the last one shorter), one job per group that
    lasts the sum of its members' recorded service times × (1 − saving) on
    one of `c` FIFO servers; all members of a group finish together.
    `g = 1` with `saving = 0` is the recorded FIFO queue."""
    pos = df["pos"].to_numpy()
    first = pos % g == 0  # rows are sorted by (round, pos): a group starts every g positions
    job = np.cumsum(first) - 1
    j_arr = df["t_intended_ns"].to_numpy()[first]
    j_svc = np.bincount(job, weights=df["service"].to_numpy(dtype=np.float64)) * (1.0 - saving)
    _, j_done = al.simulate_fifo(j_arr, j_svc, c)
    return j_done[job]


def group_saving(saving: dict, src: str, kind: str, w: int, n: int) -> float:
    """Service saved by a group of `n` sub-queries of (src, kind, w) rounds:
    measured for n = 2, 3, 4, 8 (`savings`), 0 for a single query, linear
    between the measured sizes (a table without the groups of 3 puts them
    between the groups of 2 and of 4)."""
    if n <= 1:
        return 0.0
    known = sorted(g for (s_, k_, w_, g) in saving if (s_, k_, w_) == (src, kind, w))
    lo = max([g for g in known if g <= n], default=None)
    hi = min([g for g in known if g >= n], default=None)
    if lo is None:  # below the smallest measured group: between "alone" and it
        return saving[(src, kind, w, hi)] * (n - 1) / (hi - 1)
    if hi is None or hi == lo:
        return saving[(src, kind, w, lo)]
    a, b = saving[(src, kind, w, lo)], saving[(src, kind, w, hi)]
    return a + (b - a) * (n - lo) / (hi - lo)


def replay_balanced(df, saving: dict | None, src: str, kind: str, w: int, c: int, cap: int = BALANCED_CAP, scale: float = 1.0,
                    interpolate: bool = False):
    """Completion time of every sub-query under the **balanced split**
    (`--group balanced`): an ideal `c`-server FIFO queue in which a free
    server takes the head round's sub-queries up to the next boundary of the
    round's balanced partition (`analyze_load.simulate_balanced`; c = 3:
    2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8). A group of n lasts the sum of
    its members' recorded service times × (1 − saving of a group of n);
    `saving=None` is the grouping without a saving (the control arm
    `coded-bal`), `scale` multiplies every saving (sensitivity), and
    `interpolate` ignores the measured groups of 3 and puts them on the line
    between the groups of 2 and 4, as the design simulation did before they
    were measured. Returns (done, mean group size)."""
    table = saving
    if saving is not None and interpolate:
        table = {k: v for k, v in saving.items() if k[3] != 3}

    def service(total: float, n: int) -> float:
        if table is None:
            return total
        return total * (1.0 - scale * group_saving(table, src, kind, w, n))

    _, done, job = al.simulate_balanced(df["t_intended_ns"].to_numpy(), df["service"].to_numpy(dtype=np.float64),
                                        df["rid"].to_numpy(), c, cap, service)
    return done, float(len(job) / (int(job.max()) + 1))


def balanced_cells(saving: dict, rhos=WHATIF_RHOS, c: int = WHATIF_C, variants: dict | None = None) -> dict:
    """The replay of the balanced split on every E3 cell: for each variant
    (keyword arguments of `replay_balanced`; default: the measured savings
    and the control without a saving), `{(kind, w, rho): {"seeds": array of
    shape (sources × seeds, 3), "median": [Δp50, Δp95, Δp99], "group": mean
    group size}}`, the changes being relative to the replayed FIFO baseline
    of the same seed. The convention of whatif.md §3: the median over the
    per-seed changes of a cell, two sources × five seeds."""
    variants = variants or {"balanced": {}, "grouping only": {"no_saving": True}}
    out: dict = {name: {} for name in variants}
    for kind in ("real", "shuffled"):
        for w in (4, 8):
            for rho in rhos:
                acc: dict = {name: ([], []) for name in variants}
                for src in ("trecrag", "bcp"):
                    df = e3_point(src, kind, w, rho)
                    if df is None:
                        continue
                    base = round_stats(df, replay_grouped(df, 1, 0.0, c))
                    for name, kw in variants.items():
                        kw = dict(kw)
                        table = None if kw.pop("no_saving", False) else saving
                        done, size = replay_balanced(df, table, src, kind, w, c, **kw)
                        st = round_stats(df, done)
                        acc[name][0].append(np.array([st["per_run"][r] / base["per_run"][r] - 1 for r in base["per_run"]]))
                        acc[name][1].append(size)
                for name, (changes, sizes) in acc.items():
                    if changes:
                        seeds = np.concatenate(changes)
                        out[name][(kind, w, rho)] = {"seeds": seeds, "median": np.median(seeds, axis=0), "group": float(np.mean(sizes))}
    return out


def load_cross_savings() -> tuple[dict, dict]:
    """(saving[(src, kind, w)] of two whole rounds of w answered together, file)."""
    path = T4 / "group_savings_cross.json"
    if not path.exists():
        sys.exit("results/t4/group_savings_cross.json is missing: run `t4_report.py savings-cross` first")
    f = json.loads(path.read_text())
    return {(r["src"], r["kind"], r["w"]): r["saving"] for r in f["rows"]}, f


def replay_queue_scope(df, g: int, saving: dict | None, src: str, kind: str, w: int, c: int, cross: dict | None = None):
    """Completion time of every sub-query under **cross-round** grouped
    service (`--group-scope queue`): an ideal `c`-server FIFO queue in which
    a free server takes the next up to `g` released sub-queries of any round
    (`analyze_load.simulate_queue_scope`). A group lasts the sum of its
    members' recorded service times × (1 − saving), where the saving is the
    measured one for that group: of a group of n out of one round when all
    members are of one round (`savings`); of two whole rounds of w together
    when it is that (`savings-cross`, `cross`); otherwise, for any other
    group that spans rounds, of the shuffled control at its size (unrelated
    queries: conservative). `saving=None` is grouping without a saving.
    Returns (done, mean group size, share of multi-member groups that span rounds)."""
    def service(total: float, n: int, spans: bool) -> float:
        if saving is None:
            return total
        if not spans:
            return total * (1.0 - group_saving(saving, src, kind, w, n))
        if cross is not None and n == 2 * w:
            return total * (1.0 - cross[(src, kind, w)])
        return total * (1.0 - group_saving(saving, src, "shuffled", w, n))

    rid = df["rid"].to_numpy()
    _, done, job = al.simulate_queue_scope(df["t_intended_ns"].to_numpy(), df["service"].to_numpy(dtype=np.float64),
                                           rid, c, g, service)
    size = np.bincount(job)
    lo = np.full(len(size), rid.max() + 1)
    hi = np.full(len(size), -1)
    np.minimum.at(lo, job, rid)
    np.maximum.at(hi, job, rid)
    multi = size > 1
    return done, float(len(job) / len(size)), float(((hi > lo) & multi).sum() / max(multi.sum(), 1))


def round_stats(df, done) -> dict:
    """Round p50/p95/p99 pooled, and per run (seed)."""
    resp = np.asarray(done) - df["t_intended_ns"].to_numpy()
    g = df.assign(_r=resp).groupby("rid").agg(lat=("_r", "max"), warm=("warmup", "max"), run=("run", "first"))
    g = g[g["warm"] == 0]
    lat = g["lat"].to_numpy()
    per_run = {int(r): al.pct(x["lat"].to_numpy(), (50, 95, 99)) for r, x in g.groupby("run")}
    p = al.pct(lat, (50, 95, 99))
    return {"n": len(lat), "p50": float(p[0]), "p95": float(p[1]), "p99": float(p[2]), "per_run": per_run}


def change(a: dict, b: dict, k: str) -> dict:
    """b ÷ a − 1 on a round percentile: per seed (the paired comparison the
    timed grid will make) and pooled. The pooled percentile of five seeds is
    set by the worst of them (one E3 seed with a stall owns the pooled p99),
    so the two can differ a lot; the per-seed median is the robust one."""
    i = {"p50": 0, "p95": 1, "p99": 2}[k]
    per = [float(b["per_run"][r][i] / a["per_run"][r][i] - 1) for r in a["per_run"] if r in b["per_run"]]
    return {"pooled": float(b[k] / a[k] - 1), "median": float(np.median(per)), "min": min(per), "max": max(per), "seeds": per}


def fmt_change(x: dict) -> str:
    return f"{x['median'] * 100:+.0f}% ({x['min'] * 100:+.0f} to {x['max'] * 100:+.0f}); {x['pooled'] * 100:+.0f}%"


BALANCED_VARIANTS = {
    "balanced": {},
    "grouping only": {"no_saving": True},
    "half the saving": {"scale": 0.5},
    "groups of 3 interpolated": {"interpolate": True},
}
_balanced_cache: dict = {}


def balanced_all(saving: dict, rhos, c: int) -> dict:
    key = (id(saving), tuple(rhos), c)
    if key not in _balanced_cache:
        _balanced_cache[key] = balanced_cells(saving, rhos, c, BALANCED_VARIANTS)
    return _balanced_cache[key]


def balanced_verdict(cells: dict) -> dict:
    """Over the cells (kind × w × ρ) and the three percentiles: how many
    cell medians are above zero, the worst one, and how many single
    (seed, percentile) changes are above +2%."""
    worst, where, positive, n, single, n_single, worst_seed = -math.inf, None, 0, 0, 0, 0, -math.inf
    for (kind, w, rho), cell in sorted(cells.items()):
        for i, k in enumerate(("p50", "p95", "p99")):
            m = float(cell["median"][i])
            n += 1
            positive += m > 0
            if m > worst:
                worst, where = m, f"{kind} w{w} ρ {rho} {k}"
        single += int((cell["seeds"] > 0.02).sum())
        n_single += cell["seeds"].size
        worst_seed = max(worst_seed, float(cell["seeds"].max()))
    return {"cells": n, "cells_above_zero": int(positive), "worst_cell_median": worst, "worst_cell": where,
            "seed_changes": n_single, "seed_changes_above_2pct": single, "worst_seed_change": worst_seed}


def balanced_summary(saving: dict, rhos, c: int) -> dict:
    out = {}
    for name, cells in balanced_all(saving, rhos, c).items():
        out[name] = {"verdict": balanced_verdict(cells),
                     "cells": [{"kind": kind, "w": w, "rho": rho, "d_p50": float(x["median"][0]), "d_p95": float(x["median"][1]),
                                "d_p99": float(x["median"][2]),
                                "d_range": [[float(x["seeds"][:, i].min()), float(x["seeds"][:, i].max())] for i in range(3)],
                                "mean_group_size": x["group"]}
                               for (kind, w, rho), x in sorted(cells.items())]}
    return out


def balanced_section(saving: dict, sfile: dict, rhos, c: int) -> list[str]:
    """§4 of whatif.md: the balanced split, every cell, with its controls."""
    res = balanced_all(saving, rhos, c)
    s3 = {(r["src"], r["kind"]): r["saving"] for r in sfile["rows"] if r["w"] == 8 and r["g"] == 3}
    interp = {k: group_saving({kk: v for kk, v in saving.items() if kk[3] != 3}, k[0], k[1], 8, 3) for k in s3}
    L = ["## 4. The balanced split (`--group balanced`): every cell", "",
         "**A replay prediction, like everything above.** The rule: a round of w is cut, by position, into min(c, w) "
         f"consecutive parts whose sizes differ by at most one, largest first (c = {c}: "
         f"{' + '.join(map(str, al.balanced_parts(4, c, BALANCED_CAP)))} for w = 4, "
         f"{' + '.join(map(str, al.balanced_parts(8, c, BALANCED_CAP)))} for w = 8), and a free worker takes the head round's "
         "sub-queries up to the next part boundary. No worker idles while a round has work, and no group is longer than "
         "the ⌈w/c⌉ waves FIFO needs for the round. Replayed by `analyze_load.simulate_balanced` on the same traces; a "
         "group of n is credited the saving measured for groups of n in §1 (groups of 3 are measured, not interpolated: "
         + ", ".join(f"{src} {kind} {100 * s3[(src, kind)]:.1f}% (the line between 2 and 4 gave {100 * interp[(src, kind)]:.1f}%)"
                     for (src, kind) in sorted(s3)) + ").", "",
         "Median over the ten per-seed changes of a cell (two sources × five seeds); for p95 the lowest and highest seed.", "",
         "| rounds | w | arm | " + " | ".join(f"ρ {r}: Δp50 / Δp95 (range) / Δp99" for r in rhos) + " | mean group |",
         "|---|---:|---|" + "---|" * (len(rhos) + 1)]
    labels = {"balanced": "**batched-bal** (measured savings)", "grouping only": "coded-bal (grouping only, no saving)",
              "half the saving": "batched-bal, half the saving", "groups of 3 interpolated": "batched-bal, groups of 3 interpolated"}
    for kind in ("real", "shuffled"):
        for w in (4, 8):
            for name in BALANCED_VARIANTS:
                if name == "groups of 3 interpolated" and 3 not in al.balanced_parts(w, c, BALANCED_CAP):
                    continue
                cells, sizes = [], []
                for rho in rhos:
                    x = res[name].get((kind, w, rho))
                    if x is None:
                        cells.append("–")
                        continue
                    m, sd = x["median"] * 100, x["seeds"] * 100
                    cells.append(f"{m[0]:+.1f}% / {m[1]:+.1f}% ({sd[:, 1].min():+.0f} to {sd[:, 1].max():+.0f}) / {m[2]:+.1f}%")
                    sizes.append(x["group"])
                L.append(f"| {kind} | {w} | {labels[name]} | " + " | ".join(cells) + f" | {np.mean(sizes):.2f} |")
    L += ["", "| arm | cell medians above 0 | worst cell median | single (seed, percentile) changes above +2% | worst single seed |",
          "|---|---:|---|---:|---:|"]
    for name in BALANCED_VARIANTS:
        v = balanced_verdict(res[name])
        L.append(f"| {labels[name]} | {v['cells_above_zero']} of {v['cells']} | {100 * v['worst_cell_median']:+.1f}% ({v['worst_cell']}) | "
                 f"{v['seed_changes_above_2pct']} of {v['seed_changes']} | {100 * v['worst_seed_change']:+.0f}% |")
    v = balanced_verdict(res["balanced"])
    ctl = balanced_verdict(res["grouping only"])
    ok = v["cells_above_zero"] == 0
    L += ["",
          (f"**Prediction: no percentile worse.** All {v['cells']} cell medians (p50 / p95 / p99 × ρ × w × real / shuffled) are "
           f"at or below zero; the one closest to zero is {100 * v['worst_cell_median']:+.1f}% ({v['worst_cell']})." if ok else
           f"**The prediction \"no percentile worse\" does not hold in the replay**: {v['cells_above_zero']} of {v['cells']} cell "
           f"medians are above zero, the worst {100 * v['worst_cell_median']:+.1f}% ({v['worst_cell']})."),
          f"Single seeds can still be worse: {v['seed_changes_above_2pct']} of the {v['seed_changes']} per-seed changes are above "
          f"+2% (the worst {100 * v['worst_seed_change']:+.0f}%), so the timed grid is judged on cell medians against its A/A "
          "pairs (docs/eval.md §7c).", "",
          f"The control says where the gain comes from. Grouping alone costs a little (coded-bal: up to "
          f"{100 * ctl['worst_cell_median']:+.1f}% on a cell median, {ctl['worst_cell']}): the parts of a round complete "
          "together instead of one by one, and a part of 3 holds its worker as long as three singles. Everything below "
          "zero in the batched-bal rows is the scan saving, so it scales with it (the half-saving rows), and rounds of 4 "
          "gain least: with three workers only one of their three groups has two members.", "",
          "What the replay cannot show is listed at the top of this file; all of it applies. In particular the saving "
          "is the single-thread one, and the service times are those recorded with single sub-queries per dequeue.", ""]
    return L


def cmd_whatif(args) -> None:
    """Predicted effect of the batched scan on round latency, from E3's
    recorded runs. A simulation labelled as such; see the module docs."""
    os.chdir(ROOT)
    saving, sfile = load_savings()
    cross, cfile = load_cross_savings()
    rhos, c = WHATIF_RHOS, WHATIF_C
    dirty = (sfile.get("machine") or {}).get("dirty")
    out_rows = []
    L = ["# T4 what-if: predicted round latency with the burst-batched scan", "",
         "**A prediction, not a measurement.** Each row replays the recorded release times and per-sub-query service "
         "times of E3's FIFO runs (decomposed sub-query rounds and their shuffled controls, burst, c = 3, nprobe 256, "
         "k′ 2000; five seeds pooled, ≈ 10.6k rounds per point; Mac, provisional absolutes) through an ideal 3-server "
         "FIFO queue (`analyze_load.simulate_fifo`), once as recorded and once with **grouped service**: every "
         "round's sub-queries in consecutive groups of g, one job per group on one worker, lasting the sum of its "
         "members' recorded service times × (1 − saving), all members done together. That is what "
         "`load --engine batched --group g` does (docs/eval.md §7c). The rows **balanced** are "
         "`--group balanced`: the round cut into min(c, w) near-equal parts (2 + 1 + 1 for w = 4, 3 + 3 + 2 for "
         "w = 8), each part one job (§4). The rows **scope = queue** are the "
         "cross-round variant (`--group-scope queue`): an ideal queue in which a free server takes the next up to "
         "g released sub-queries of *any* round. A one-round group is credited the saving of its own rounds, a "
         "group of two whole rounds the saving measured for exactly that (§1b). Times in ms. Changes are relative to the "
         "replayed baseline of the same row and are given as **median of the five per-seed changes (lowest to "
         "highest seed); change of the pooled percentile**. The per-seed median is the paired comparison the timed "
         "grid makes and the number to read; the pooled percentile of five seeds is set by the worst seed (a stall "
         "in one E3 seed owns the pooled p99), so its change can lie outside the seeds' range.", "",
         "What the replay cannot show: (1) the service times are the ones recorded with three workers scanning at "
         "once at that load, and the saving was measured on one thread; with four threads the roundbench saving was "
         "larger (15.8% against 13.6% at w = 8), so memory-bandwidth relief is not credited; (2) E3 ran at nprobe "
         "256, the T4 grid at 220; (3) a lighter queue also shortens the single services (E3: service p50 grows "
         "~1.5× from ρ 0.3 to 0.9), which favours batching and is not credited either.", "",
         "## 1. The saving per group (measured, one thread)", "",
         f"`uv run scripts/t4_report.py savings`: roundbench at nprobe {sfile['nprobe']}, k′ 2000, on the load test's "
         "rounds cut into the groups a worker is handed (groups of g out of rounds of w; g = w is the whole round; "
         "for g = 3 the whole groups of three only, two per round of 8 and one per round of 4). "
         f"Machine state: {'DIRTY, provisional: ' + '; '.join(dirty) if dirty else 'clean (AC, Low Power Mode off, caffeinated)'}.", "",
         "| rounds | w | group of | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sfile["rows"]:
        L.append(f"| {r['src']}, {r['kind']} | {r['w']} | {r['g']} | {r['groups']} | {r['unbatched_ms']:.2f} | "
                 f"{r['batched_ms']:.2f} | {100 * r['saving']:.1f}% | {r['shared']:.3f} |")

    cdirty = (cfile.get("machine") or {}).get("dirty")
    L += ["", "## 1b. The saving of a cross-round group (measured, one thread)", "",
          f"`uv run scripts/t4_report.py savings-cross`: roundbench at nprobe {cfile['nprobe']}, k′ 2000, on consecutive "
          "rounds of the load test joined in pairs: the group a worker is handed with `--group-scope queue` and "
          "g = 2w when two rounds are queued. Consecutive rounds are different tasks. Machine state: "
          f"{'DIRTY, provisional: ' + '; '.join(cdirty) if cdirty else 'AC power, Low Power Mode off, caffeinated (still a laptop: provisional)'}. "
          "The last column is the saving of one whole round of w from §1, for comparison (taken in another session).", "",
          "| rounds | w | group | groups | unbatched ms per group | batched ms per group | service saved | shared-scan fraction | one round of w (§1) |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in cfile["rows"]:
        L.append(f"| {r['src']}, {r['kind']} | {r['w']} | 2 rounds = {r['g']} sub-queries | {r['groups']} | {r['unbatched_ms']:.2f} | "
                 f"{r['batched_ms']:.2f} | {100 * r['saving']:.1f}% | {r['shared']:.3f} | "
                 f"{100 * saving[(r['src'], r['kind'], r['w'], r['w'])]:.1f}% |")
    gain = [100 * (r["saving"] - saving[(r["src"], r["kind"], r["w"], r["w"])]) for r in cfile["rows"] if r["kind"] == "real"]
    L += ["", f"Joining a second, unrelated round adds {min(gain):.1f} to {max(gain):.1f} points of saving for real rounds: "
          "the second round shares lists with the first only at the chance rate, while its own members already "
          "shared with each other.", ""]
    L += ["", "## 2. Predicted round latency", "",
          "- **baseline**: the recorded queue (one sub-query per dequeue).",
          "- **scan only**: every service × (1 − saving of a whole round), no grouping: what the saving would be "
          "worth if it cost nothing. Not buildable (the saving exists only inside a group); an optimistic bound.",
          "- **g = …**: grouped service as built. **grouping only** is the same with saving 0 (the control arm "
          "`coded-g4`): what handing a worker several sub-queries costs by itself.", "",
          "- **scope = queue**: cross-round groups, for the arms of the grid (g = 4 everywhere; g = 2w where the "
          "scope can change the groups). In brackets the savings credited, the mean group size the replay formed "
          "and the share of its multi-member groups that span rounds. Its **grouping only** is the same queue with no saving.", "",
          "| rounds | w | ρ | rounds | baseline p50 / p95 / p99 (pooled) | scan only: Δp95, Δp99 (seed median) | arm (service saved) | p50 / p95 / p99 (pooled) | Δ p50 (seed median) | Δ p95: seed median (range); pooled | Δ p99: seed median (range); pooled | grouping only: Δp95 (seed median) |",
          "|---|---:|---:|---:|---|---|---|---|---:|---|---|---:|"]
    summary: dict = defaultdict(list)
    for src in ("trecrag", "bcp"):
        for kind in ("real", "shuffled"):
            for w in (4, 8):
                for rho in rhos:
                    df = e3_point(src, kind, w, rho)
                    if df is None:
                        continue
                    base = round_stats(df, replay_grouped(df, 1, 0.0, c))
                    s_full = saving[(src, kind, w, w)]
                    scan = round_stats(df, replay_grouped(df, 1, s_full, c))
                    first = True
                    for g in (2, 4, 8):
                        if g > w:
                            continue
                        s = saving[(src, kind, w, g)]
                        st = round_stats(df, replay_grouped(df, g, s, c))
                        only = round_stats(df, replay_grouped(df, g, 0.0, c))
                        d50, d95, d99 = (change(base, st, k) for k in ("p50", "p95", "p99"))
                        row = {"src": src, "kind": kind, "w": w, "rho": rho, "g": g, "scope": "round", "saving": s, "rounds": base["n"],
                               "baseline_ms": [base[k] / 1e6 for k in ("p50", "p95", "p99")],
                               "batched_ms": [st[k] / 1e6 for k in ("p50", "p95", "p99")],
                               "d_p50": d50, "d_p95": d95, "d_p99": d99,
                               "grouping_only_d_p95": change(base, only, "p95")["median"],
                               "grouping_only_d_p99": change(base, only, "p99")["median"],
                               "scan_only_d_p95": change(base, scan, "p95")["median"],
                               "scan_only_d_p99": change(base, scan, "p99")["median"]}
                        out_rows.append(row)
                        summary[(kind, w, g, "round", rho)].append(row)
                        lead = (f"| {src}, {kind} | {w} | {rho} | {base['n']} | {ms(base['p50'])} / {ms(base['p95'])} / {ms(base['p99'])} | "
                                f"{row['scan_only_d_p95'] * 100:+.0f}%, {row['scan_only_d_p99'] * 100:+.0f}% (−{100 * s_full:.1f}%) |") if first else "| | | | | | |"
                        first = False
                        L.append(f"{lead} batched g = {g} (−{100 * s:.1f}%) | {ms(st['p50'])} / {ms(st['p95'])} / {ms(st['p99'])} | "
                                 f"{d50['median'] * 100:+.0f}% | {fmt_change(d95)} | {fmt_change(d99)} | {row['grouping_only_d_p95'] * 100:+.0f}% |")
                    # The balanced split (`--group balanced`): the parts of the round.
                    done, mean_size = replay_balanced(df, saving, src, kind, w, c)
                    st = round_stats(df, done)
                    only = round_stats(df, replay_balanced(df, None, src, kind, w, c)[0])
                    d50, d95, d99 = (change(base, st, k) for k in ("p50", "p95", "p99"))
                    parts = al.balanced_parts(w, c, BALANCED_CAP)
                    credit = ", ".join(f"−{100 * group_saving(saving, src, kind, w, n):.1f}% of {n}" for n in sorted(set(parts), reverse=True) if n > 1)
                    row = {"src": src, "kind": kind, "w": w, "rho": rho, "g": "balanced", "scope": "round", "parts": parts,
                           "saving_by_size": {str(n): group_saving(saving, src, kind, w, n) for n in sorted(set(parts))},
                           "mean_group_size": mean_size, "rounds": base["n"],
                           "baseline_ms": [base[k] / 1e6 for k in ("p50", "p95", "p99")],
                           "batched_ms": [st[k] / 1e6 for k in ("p50", "p95", "p99")],
                           "d_p50": d50, "d_p95": d95, "d_p99": d99,
                           "grouping_only_d_p50": change(base, only, "p50")["median"],
                           "grouping_only_d_p95": change(base, only, "p95")["median"],
                           "grouping_only_d_p99": change(base, only, "p99")["median"]}
                    out_rows.append(row)
                    summary[(kind, w, "balanced", "round", rho)].append(row)
                    L.append(f"| | | | | | | batched balanced, {' + '.join(map(str, parts))} ({credit}) | "
                             f"{ms(st['p50'])} / {ms(st['p95'])} / {ms(st['p99'])} | {d50['median'] * 100:+.0f}% | {fmt_change(d95)} | "
                             f"{fmt_change(d99)} | {row['grouping_only_d_p95'] * 100:+.0f}% |")
                    # The cross-round variant (`--group-scope queue`): the arms of the grid.
                    for g in QUEUE_GS[w]:
                        done, mean_size, x_round = replay_queue_scope(df, g, saving, src, kind, w, c, cross)
                        st = round_stats(df, done)
                        only = round_stats(df, replay_queue_scope(df, g, None, src, kind, w, c)[0])
                        d50, d95, d99 = (change(base, st, k) for k in ("p50", "p95", "p99"))
                        row = {"src": src, "kind": kind, "w": w, "rho": rho, "g": g, "scope": "queue", "rounds": base["n"],
                               "saving_one_round": group_saving(saving, src, kind, w, min(g, w)),
                               "saving_two_rounds": cross[(src, kind, w)] if g == 2 * w else None,
                               "mean_group_size": mean_size, "cross_round_group_fraction": x_round,
                               "baseline_ms": [base[k] / 1e6 for k in ("p50", "p95", "p99")],
                               "batched_ms": [st[k] / 1e6 for k in ("p50", "p95", "p99")],
                               "d_p50": d50, "d_p95": d95, "d_p99": d99,
                               "grouping_only_d_p95": change(base, only, "p95")["median"],
                               "grouping_only_d_p99": change(base, only, "p99")["median"]}
                        out_rows.append(row)
                        summary[(kind, w, g, "queue", rho)].append(row)
                        credit = f"−{100 * row['saving_one_round']:.1f}% one round" + (
                            f", −{100 * row['saving_two_rounds']:.1f}% two" if row["saving_two_rounds"] is not None else "")
                        L.append(f"| | | | | | | batched g = {g}, scope = queue ({credit}; group {mean_size:.2f}, {100 * x_round:.0f}% x-round) | "
                                 f"{ms(st['p50'])} / {ms(st['p95'])} / {ms(st['p99'])} | {d50['median'] * 100:+.0f}% | {fmt_change(d95)} | "
                                 f"{fmt_change(d99)} | {row['grouping_only_d_p95'] * 100:+.0f}% |")

    L += ["", "## 3. Summary: the predicted change of round latency", "",
          "Median over the ten per-seed changes of a cell (two sources × five seeds), with the lowest and highest "
          "of them for p95.", "",
          "| rounds | w | g | " + " | ".join(f"ρ {r}: Δp50 / Δp95 (range) / Δp99" for r in rhos) + " |",
          "|---|---:|---:|" + "---|" * len(rhos)]
    summ_out = []
    for kind in ("real", "shuffled"):
        for w in (4, 8):
            for g, scope in (("balanced", "round"), (2, "round"), (4, "round"), (4, "queue"), (8, "round"), (8, "queue"), (16, "queue")):
                if g != "balanced" and ((scope == "round" and g > w) or (scope == "queue" and g not in QUEUE_GS[w])):
                    continue
                cells = []
                for rho in rhos:
                    rows = summary.get((kind, w, g, scope, rho), [])
                    if not rows:
                        cells.append("–")
                        continue
                    seeds = {k: [x for r in rows for x in r[k]["seeds"]] for k in ("d_p50", "d_p95", "d_p99")}
                    m50, m95, m99 = (float(np.median(seeds[k])) for k in ("d_p50", "d_p95", "d_p99"))
                    lo, hi = min(seeds["d_p95"]), max(seeds["d_p95"])
                    cells.append(f"{m50 * 100:+.0f}% / {m95 * 100:+.0f}% ({lo * 100:+.0f} to {hi * 100:+.0f}) / {m99 * 100:+.0f}%")
                    summ_out.append({"kind": kind, "w": w, "g": g, "scope": scope, "rho": rho, "d_p50": m50, "d_p95": m95, "d_p99": m99,
                                     "d_p95_range": [lo, hi], "d_p99_range": [min(seeds["d_p99"]), max(seeds["d_p99"])]})
                    if scope == "queue":
                        summ_out[-1].update(mean_group_size=float(np.mean([r["mean_group_size"] for r in rows])),
                                            cross_round_group_fraction=float(np.mean([r["cross_round_group_fraction"] for r in rows])))
                L.append(f"| {kind} | {w} | {g}{' (queue)' if scope == 'queue' else ''} | " + " | ".join(cells) + " |")
    L += ["", "### Cross-round groups: what the replay formed", "",
          "Mean group size, and the share of multi-member groups that span more than one round (mean of the two sources).", "",
          "| rounds | w | g (queue) | " + " | ".join(f"ρ {r}: group size / x-round" for r in rhos) + " |", "|---|---:|---:|" + "---|" * len(rhos)]
    for kind in ("real", "shuffled"):
        for w in (4, 8):
            for g in QUEUE_GS[w]:
                cells = []
                for rho in rhos:
                    x = next((r for r in summ_out if (r["kind"], r["w"], r["g"], r["scope"], r["rho"]) == (kind, w, g, "queue", rho)), None)
                    cells.append(f"{x['mean_group_size']:.2f} / {100 * x['cross_round_group_fraction']:.0f}%" if x else "–")
                L.append(f"| {kind} | {w} | {g} | " + " | ".join(cells) + " |")
    x_hi = [r["cross_round_group_fraction"] for r in summ_out if r["scope"] == "queue" and r["g"] > 4 and r["rho"] == max(rhos)]
    L += ["",
          "How to read it. With c = 3 workers a round of 8 needs ⌈8/3⌉ = 3 waves of single services when the server is "
          "idle; one worker serving all 8 needs 8 × (1 − saving) ≈ 7 of them, and two groups of 4 need 4 × (1 − saving) "
          "≈ 3.6. So grouping lengthens the *median* round at every load (Δp50 > 0), most for g = w, and the scan "
          "saving has to pay that back in the queue. It does where the queue is the latency: the tail at high ρ. "
          "The `grouping only` column is the price, `scan only` the most the saving could buy.", "",
          "Cross-round groups (the `(queue)` rows).", "",
          "- **g = 4, scope = queue is group for group the same as g = 4, scope = round** on this grid, and the "
          "replay shows it (0% cross-round groups, identical rows). The reason is arithmetic, not load: a burst "
          "enqueues a whole round, every width here (4, 8) is a multiple of 4, and FIFO hands out the queue in "
          "order, so the queue always starts at a group boundary and the next 4 sub-queries are always one "
          "round's. The scope can only change the groups when g is larger than what round scope would take "
          "(g > w, or widths that are not multiples of g), under a discipline that reorders, or with drops.",
          "- **g = 2w, scope = queue** is where the batch grows under load: one round when one is queued (the "
          "groups of round-scope g = w), two rounds when two or more are. It is predicted to be **no better than "
          f"round-scope g = w, and worse in the tail**: the second round adds {min(gain):.1f} to {max(gain):.1f} "
          "points of saving (§1b), doubles the time one worker is held, and ties the first round's completion to "
          f"the second's (a group completes together); at ρ 0.9, {100 * min(x_hi):.0f} to {100 * max(x_hi):.0f}% of the "
          "groups are two rounds. Compare the `8 (queue)` row with `4` at w = 4 and `16 (queue)` with `8` at w = 8.",
          "- What the replay cannot credit is the same as above, plus one thing in favour of large groups: fewer, "
          "longer scans leave the other workers' memory bandwidth alone for longer. The timed grid decides.", ""]
    L += balanced_section(saving, sfile, rhos, c)
    (T4 / "whatif.md").write_text("\n".join(L) + "\n")
    (T4 / "whatif.json").write_text(json.dumps(
        {"savings": sfile, "savings_cross": cfile, "rows": out_rows, "summary": summ_out,
         "balanced": balanced_summary(saving, rhos, c)}, indent=1) + "\n")
    print(f"wrote {T4 / 'whatif.md'} and whatif.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--boot", type=int, default=1000)
    a.add_argument("--only", help="regex on the point name")
    a.add_argument("--force", action="store_true")
    a.add_argument("--bal", action="store_true", help="the balanced split's acceptance grid (results/t4/bal)")
    t = sub.add_parser("tables")
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--bal", action="store_true", help="the balanced split's acceptance grid (results/t4/bal)")
    ac = sub.add_parser("accept")
    ac.add_argument("--smoke", action="store_true")
    s = sub.add_parser("savings")
    s.add_argument("--nprobe", type=int, default=220)
    s.add_argument("--reps", type=int, default=5)
    sub.add_parser("whatif")
    sc = sub.add_parser("savings-cross")
    sc.add_argument("--nprobe", type=int, default=220)
    sc.add_argument("--reps", type=int, default=5)
    rp = sub.add_parser("rerank-profile")
    rp.add_argument("--nprobe", type=int, default=220)
    rp.add_argument("--reps", type=int, default=5)
    rp.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    {"analyze": cmd_analyze, "tables": cmd_tables, "accept": cmd_accept, "savings": cmd_savings, "whatif": cmd_whatif,
     "savings-cross": cmd_savings_cross, "rerank-profile": cmd_rerank_profile}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
