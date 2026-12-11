# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""T4 report: the burst-batched scan under load.

    uv run scripts/t4_report.py analyze [--smoke]   # results/t4/points/<point>.json
    uv run scripts/t4_report.py tables  [--smoke]   # results/t4/report.md
    uv run scripts/t4_report.py savings             # results/t4/group_savings.json (roundbench on groups of 2, 4, 8)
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
(`--group-scope queue`): the next G queued sub-queries of any round. All arms
of a point were offered the same sub-query rate with the same arrival
schedule.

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

`savings` and `whatif` are the prediction made before any timed T4 run:

    savings  roundbench (one thread) on the rounds of the load test cut into
             the groups a worker would be handed: how much shorter is the
             service of a group of n than n single services?
    whatif   E3's recorded FIFO traces replayed with grouped service: each
             round's sub-queries in runs of g, one job per group, lasting
             the sum of its members' recorded service times x (1 - saving).
"""

from __future__ import annotations

import argparse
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
INDEX = "data/index/msmarco_n2200_s1.2_b6"
QUERIES = "data/workloads/subq/queries.256.f16"


def dirs(smoke: bool):
    base = T4 / ("smoke" if smoke else "")
    return base, base / "runs", base / "points"


def arm_key(arm: str):
    """Sort key: coded arms, then batched by group size, the round scope before the queue scope."""
    m = re.fullmatch(r"(coded|batched)(?:-g(\d+))?(-queue)?", arm)
    if not m:
        return (2, 0, arm)
    return (int(m.group(1) != "coded"), int(m.group(2) or 1), bool(m.group(3)))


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
    base, _, points = dirs(args.smoke)
    pts = {p.stem: json.loads(p.read_text()) for p in sorted(points.glob("*.json"))}
    if not pts:
        sys.exit(f"no analysed points in {points} (run `t4_report.py analyze` first)")
    sat = json.loads((base / "saturation.json").read_text())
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
    L += [f"# T4: burst-batched scan under load ({'smoke' if args.smoke else 'Mac, provisional'})", "",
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
          "still never waits for one to arrive. Members of a group complete together (no streaming of results); "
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


# --------------------------------------------------------------------------- savings (roundbench on groups)


def split_tasks(src_file: Path, g: int, out: Path) -> int:
    """Cut every round of a tasks file into consecutive groups of `g`: the
    groups a worker is handed with `--group g`. Returns the number of groups."""
    lines = []
    for line in src_file.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        for r in t["rounds"]:
            for at in range(0, len(r), g):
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
                for g in (2, 4, 8):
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
    measured for n = 2, 4, 8 (`savings`), 0 for a single query, linear in
    between (a group of 3 lies between the groups of 2 and of 4)."""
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


def cmd_whatif(args) -> None:
    """Predicted effect of the batched scan on round latency, from E3's
    recorded runs. A simulation labelled as such; see the module docs."""
    os.chdir(ROOT)
    saving, sfile = load_savings()
    cross, cfile = load_cross_savings()
    rhos, c = (0.5, 0.7, 0.8, 0.9), 3
    dirty = (sfile.get("machine") or {}).get("dirty")
    out_rows = []
    L = ["# T4 what-if: predicted round latency with the burst-batched scan", "",
         "**A prediction, not a measurement.** Each row replays the recorded release times and per-sub-query service "
         "times of E3's FIFO runs (decomposed sub-query rounds and their shuffled controls, burst, c = 3, nprobe 256, "
         "k′ 2000; five seeds pooled, ≈ 10.6k rounds per point; Mac, provisional absolutes) through an ideal 3-server "
         "FIFO queue (`analyze_load.simulate_fifo`), once as recorded and once with **grouped service**: every "
         "round's sub-queries in consecutive groups of g, one job per group on one worker, lasting the sum of its "
         "members' recorded service times × (1 − saving), all members done together. That is what "
         "`load --engine batched --group g` does (docs/eval.md §7c). The rows **scope = queue** are the "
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
         "rounds cut into the groups a worker is handed (groups of g out of rounds of w; g = w is the whole round). "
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
            for g, scope in ((2, "round"), (4, "round"), (4, "queue"), (8, "round"), (8, "queue"), (16, "queue")):
                if (scope == "round" and g > w) or (scope == "queue" and g not in QUEUE_GS[w]):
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
    (T4 / "whatif.md").write_text("\n".join(L) + "\n")
    (T4 / "whatif.json").write_text(json.dumps(
        {"savings": sfile, "savings_cross": cfile, "rows": out_rows, "summary": summ_out}, indent=1) + "\n")
    print(f"wrote {T4 / 'whatif.md'} and whatif.json")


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
    {"analyze": cmd_analyze, "tables": cmd_tables, "savings": cmd_savings, "whatif": cmd_whatif,
     "savings-cross": cmd_savings_cross, "rerank-profile": cmd_rerank_profile}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
