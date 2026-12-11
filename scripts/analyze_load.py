# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""Analyse one run of the load generator (src/bin/load.rs), or compare two.

    uv run scripts/analyze_load.py results/load/null_w8.json
    uv run scripts/analyze_load.py results/load/null_w8.json --aa results/load/null_w8_b.json
    uv run scripts/analyze_load.py results/load/ivf_w8.json --plot results/load/ivf_w8_ccdf.png

Input: the run's JSON summary (which names the CSV of per-sub-query records).
Output: a markdown report on stdout and `<run>.analysis.json` next to the
summary (`<run>.aa.json` for an A/A comparison).

Definitions (all times are ns from the run start in the CSV, ms in reports):

    wait     = t_dequeue - t_intended     time before a worker picked it up
    service  = t_done    - t_dequeue      time a worker spent on it
    response = t_done    - t_intended     what the client experienced

`t_intended` is the *scheduled* time, so a late generator or a stalled server
shows up in `wait` (no coordinated omission).

    round latency = max response over the round's sub-queries
    task latency  = sum of its round latencies + the think times between rounds

Statistics:

- Percentiles are nearest-rank (numpy `inverted_cdf`), the same rule as
  `metrics::percentile` in Rust.
- Confidence intervals are bootstrap percentile intervals. The resampling unit
  is the **round** (the **task** for task metrics): sub-queries of one round
  share a burst and a queue state, so they are not independent samples, and
  resampling single queries would make the intervals too narrow.
- Warm-up rows (flagged by the generator) are dropped before any statistic,
  but they are kept for the simulation, because the queue they left behind is
  real.

Trace-driven simulation: replay the recorded intended arrival times and the
recorded per-query service times through an ideal `c`-server FIFO queue (no
wake-up cost, no lock, no generator lag). "measured / simulated" then says how
much of the round latency the ideal queue already explains. A ratio near 1
means the tail is queueing; above 1 is harness or interference overhead
*beyond* what the service times already contain.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SLO_MS = (2, 5, 10, 25)
QUERY_PCTS = (50, 99, 99.9)
ROUND_PCTS = (50, 95, 99)
TASK_PCTS = (50, 95)


# --------------------------------------------------------------------------
# Building blocks (unit-tested in scripts/test_analyze_load.py)
# --------------------------------------------------------------------------


def pct(x: np.ndarray, q: float | tuple[float, ...]) -> np.ndarray:
    """Nearest-rank percentile(s): the smallest value with at least q% of the
    sample at or below it."""
    return np.percentile(np.asarray(x), q, method="inverted_cdf")


def simulate_fifo(arrival, service, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Ideal c-server first-come-first-served queue.

    Jobs are served in arrival order (ties keep input order). Each job starts
    when it has arrived *and* a server is free, on the server that frees up
    first. Returns (start, done) in the input order.

    The heap holds the time at which each of the c servers next becomes free;
    the top is the earliest. That is the whole algorithm: because service is
    FIFO, job i always takes the earliest-free server.
    """
    arrival = np.asarray(arrival)
    service = np.asarray(service)
    order = np.argsort(arrival, kind="stable")
    a = arrival[order].tolist()
    s = service[order].tolist()
    free = [-math.inf] * c
    start = [0] * len(a)
    done = [0] * len(a)
    for i in range(len(a)):
        earliest = free[0]
        t = a[i] if a[i] > earliest else earliest
        d = t + s[i]
        heapq.heapreplace(free, d)
        start[i], done[i] = t, d
    out_start = np.empty(len(a), dtype=np.float64)
    out_done = np.empty(len(a), dtype=np.float64)
    out_start[order] = start
    out_done[order] = done
    return out_start, out_done


def aggregate_rounds(q: pd.DataFrame, response_col: str = "response") -> pd.DataFrame:
    """One row per (task, round): latency = max response of its sub-queries.

    In burst mode all members share `t_intended` (the release time), so this
    is exactly "last answer minus release". In dispersed mode each member is
    measured from its own arrival and the max is the reassembled round.
    """
    g = q.groupby(["task", "round_idx"], sort=True)
    return g.agg(
        latency=(response_col, "max"),
        width=(response_col, "size"),
        think_before=("think_before_ns", "first"),
        release=("t_intended_ns", "min"),
        last_done=("t_done_ns", "max"),
        warmup=("warmup", "max"),
    ).reset_index()


def aggregate_tasks(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per task: latency = sum(round latency) + sum(think between rounds)."""
    g = rounds.groupby("task", sort=True)
    t = g.agg(
        round_sum=("latency", "sum"),
        think_sum=("think_before", "sum"),
        rounds=("latency", "size"),
        first_release=("release", "min"),
        last_done=("last_done", "max"),
        warmup=("warmup", "max"),
    ).reset_index()
    t["latency"] = t["round_sum"] + t["think_sum"]
    return t


def bootstrap_ci(values, stat, n_boot: int, rng: np.random.Generator, level: float = 0.95):
    """Percentile-bootstrap interval for `stat(values)` with i.i.d. units.

    Resample the units with replacement `n_boot` times, recompute the
    statistic each time, and take the middle `level` of those values.
    Returns (point, lo, hi, replicates)."""
    values = np.asarray(values)
    n = len(values)
    reps = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(reps, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
    return stat(values), lo, hi, reps


def erlang_c_mean_wait(lam: float, mu: float, c: int) -> float:
    """Mean queueing delay of M/M/c (Erlang C). For c = 1 this is rho/(mu-lam)."""
    a = lam / mu
    tail = a**c / math.factorial(c) * c / (c - a)
    p_wait = tail / (sum(a**k / math.factorial(k) for k in range(c)) + tail)
    return p_wait / (c * mu - lam)


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------


def load_run(summary_path: Path, csv_override: str | None = None) -> tuple[dict, pd.DataFrame]:
    meta = json.loads(Path(summary_path).read_text())
    csv = Path(csv_override or meta["csv"])
    if not csv.exists():
        # The summary stores the path relative to where `load` was run.
        alt = Path(summary_path).parent / csv.name
        if alt.exists():
            csv = alt
        else:
            sys.exit(f"records not found: {csv} (pass --csv)")
    return meta, pd.read_csv(csv)


def _round_layout(q: pd.DataFrame):
    """Sort sub-queries by round; return (sorted frame, start offset and
    length of each round), which is what the cluster bootstrap indexes."""
    q = q.sort_values(["task", "round_idx", "pos"], kind="stable").reset_index(drop=True)
    key = q["task"].to_numpy() * (int(q["round_idx"].max()) + 1) + q["round_idx"].to_numpy()
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    lens = np.diff(np.r_[starts, len(q)])
    return q, starts, lens


def _gather(starts: np.ndarray, lens: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """Row indices of all sub-queries belonging to the picked rounds."""
    s, n = starts[pick], lens[pick]
    ends = np.cumsum(n)
    # For each output row: (start of its round) + (its offset inside the round).
    return np.repeat(s - (ends - n), n) + np.arange(ends[-1])


def analyze(meta: dict, df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Compute every reported number for one run. The returned dict has a
    private `_reps` entry (bootstrap replicates) used by the A/A comparison."""
    cfg = meta["config"]
    c, mode = int(cfg["workers"]), cfg["mode"]
    rng = np.random.default_rng(seed)

    df = df.copy()
    df["wait"] = df["t_dequeue_ns"] - df["t_intended_ns"]
    df["service"] = df["t_done_ns"] - df["t_dequeue_ns"]
    df["response"] = df["t_done_ns"] - df["t_intended_ns"]

    # Simulate on the full trace (warm-up included: its backlog is real).
    _, sim_done = simulate_fifo(df["t_intended_ns"].to_numpy(), df["service"].to_numpy(), c)
    df["sim_response"] = sim_done - df["t_intended_ns"].to_numpy()

    # A round is dropped if any member is warm-up; a task if any round is.
    rounds_all = aggregate_rounds(df)
    tasks_all = aggregate_tasks(rounds_all)
    keep_round = rounds_all.loc[rounds_all["warmup"] == 0, ["task", "round_idx"]]
    q = df.merge(keep_round, on=["task", "round_idx"])
    q, starts, lens = _round_layout(q)
    n_rounds = len(starts)
    if n_rounds < 2:
        sys.exit("fewer than 2 measured rounds: nothing to analyse (shorter --warmup-secs?)")

    resp = q["response"].to_numpy(dtype=np.float64)
    sim = q["sim_response"].to_numpy(dtype=np.float64)
    r_meas = np.maximum.reduceat(resp, starts)
    r_sim = np.maximum.reduceat(sim, starts)
    tasks = tasks_all[tasks_all["warmup"] == 0]
    t_lat = tasks["latency"].to_numpy(dtype=np.float64)

    def round_stats(pick: np.ndarray | None) -> dict[str, float]:
        """All round-resampled statistics for one (re)sample of rounds."""
        if pick is None:
            qr, rm, rs = resp, r_meas, r_sim
        else:
            qr, rm, rs = resp[_gather(starts, lens, pick)], r_meas[pick], r_sim[pick]
        out = {}
        for p, v in zip(QUERY_PCTS, pct(qr, QUERY_PCTS)):
            out[f"query_p{p:g}"] = v
        m, s = pct(rm, ROUND_PCTS), pct(rs, ROUND_PCTS)
        for p, vm, vs in zip(ROUND_PCTS, m, s):
            out[f"round_p{p:g}"] = vm
            out[f"sim_round_p{p:g}"] = vs
            out[f"ratio_round_p{p:g}"] = vm / vs if vs > 0 else math.nan
        for ms in SLO_MS:
            out[f"slo_{ms}ms"] = float(np.mean(rm <= ms * 1e6))
        return out

    point = round_stats(None)
    reps: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        for k, v in round_stats(rng.integers(0, n_rounds, n_rounds)).items():
            reps[k].append(v)

    task_stat = lambda x: pct(x, TASK_PCTS)  # noqa: E731
    if len(t_lat) >= 2:
        tp, _, _, treps = bootstrap_ci(t_lat, task_stat, n_boot, rng)
        for i, p in enumerate(TASK_PCTS):
            point[f"task_p{p:g}"] = tp[i]
            reps[f"task_p{p:g}"] = treps[:, i].tolist()

    reps_np = {k: np.asarray(v, dtype=np.float64) for k, v in reps.items()}
    metrics = {}
    for k, v in point.items():
        lo, hi = np.nanpercentile(reps_np[k], [2.5, 97.5])
        metrics[k] = {"value": float(v), "ci_lo": float(lo), "ci_hi": float(hi)}

    service = q["service"].to_numpy(dtype=np.float64)
    wait = q["wait"].to_numpy(dtype=np.float64)
    lag = (q["t_enqueue_ns"] - q["t_intended_ns"]).to_numpy(dtype=np.float64)
    widths = np.unique(lens)
    span_s = (q["t_intended_ns"].max() - q["t_intended_ns"].min()) / 1e9

    res = {
        "name": meta.get("name", ""),
        "provisional": bool(meta.get("provisional", True)),
        "git": meta.get("git"),
        "config_hash": meta.get("config_hash"),
        "engine": cfg["engine"],
        "mode": mode,
        "workers": c,
        "rho": cfg.get("rho"),
        "offered_qps": cfg.get("query_rate_qps"),
        "saturation_qps": (meta.get("saturation") or {}).get("qps"),
        "loadavg": meta.get("loadavg_after"),
        "n_queries": int(len(q)),
        "n_rounds": int(n_rounds),
        "n_tasks": int(len(tasks)),
        "widths": [int(w) for w in widths],
        "measured_qps": float(len(q) / span_s) if span_s > 0 else None,
        "dropped_frac": float(q["dropped"].mean()),
        "n_boot": n_boot,
        "metrics_ns": metrics,
        "components_ns": {
            "wait_p50": float(pct(wait, 50)), "wait_p99": float(pct(wait, 99)),
            "service_mean": float(service.mean()), "service_p50": float(pct(service, 50)),
            "service_p99": float(pct(service, 99)), "service_p99_9": float(pct(service, 99.9)),
            "generator_lag_p50": float(pct(lag, 50)), "generator_lag_p99": float(pct(lag, 99)),
            "generator_lag_max": float(lag.max()),
        },
        "_reps": reps_np,
        "_curves": {"query": resp, "round": r_meas, "sim_round": r_sim},
    }

    deadline = cfg.get("deadline_ms")
    if deadline:
        late = (q["dropped"].to_numpy() == 1) | (resp > deadline * 1e6)
        res["deadline_ms"] = deadline
        res["deadline_miss_frac"] = float(late.mean())

    if mode == "burst":
        # Sanity identity: with rounds chained on completion, the task latency
        # defined as a sum equals "last answer - first release" exactly.
        res["task_identity_max_err_ns"] = float(
            (tasks_all["last_done"] - tasks_all["first_release"] - tasks_all["latency"]).abs().max()
        )
        # No round of width w can beat ceil(w/c) back-to-back service times.
        med = float(pct(service, 50))
        res["burst_floor"] = [
            {
                "width": int(w),
                "ceil_w_over_c": math.ceil(w / c),
                "floor_ns": math.ceil(w / c) * med,
                "round_p50_ns": float(pct(r_meas[lens == w], 50)),
            }
            for w in widths
        ]
    else:
        # Order statistics: if a round's w responses are independent draws
        # from the query distribution F, then P(max <= x) = F(x)^w, so the
        # round's q-quantile is the query's q^(1/w)-quantile.
        pred = []
        for w in widths:
            rm = r_meas[lens == w]
            for p in ROUND_PCTS:
                q_equiv = (p / 100) ** (1 / w) * 100
                predicted = float(pct(resp, q_equiv))
                measured = float(pct(rm, p))
                pred.append({
                    "width": int(w), "round_pct": p, "query_pct_equiv": q_equiv,
                    "predicted_ns": predicted, "measured_ns": measured,
                    "measured_over_predicted": measured / predicted if predicted > 0 else None,
                })
        res["order_statistics"] = pred
    return res


def public(res: dict) -> dict:
    """Strip the private arrays before writing JSON."""
    return {k: v for k, v in res.items() if not k.startswith("_")}


# --------------------------------------------------------------------------
# A/A comparison
# --------------------------------------------------------------------------

AA_KEYS = [f"query_p{p:g}" for p in QUERY_PCTS] + [f"round_p{p:g}" for p in ROUND_PCTS] + [
    f"task_p{p:g}" for p in TASK_PCTS
]


def aa_compare(a: dict, b: dict) -> dict:
    """Difference B - A of each percentile, with a bootstrap CI.

    The two runs are independent, so replicate i of A is paired with
    replicate i of B and the CI is taken over the differences. With the same
    config on both sides the true difference is zero: whatever this reports
    is the noise floor, and no claimed improvement may be smaller than it.
    """
    rows = {}
    for k in AA_KEYS:
        if k not in a["metrics_ns"] or k not in b["metrics_ns"]:
            continue
        va, vb = a["metrics_ns"][k]["value"], b["metrics_ns"][k]["value"]
        ra, rb = a["_reps"][k], b["_reps"][k]
        n = min(len(ra), len(rb))
        lo, hi = np.percentile(rb[:n] - ra[:n], [2.5, 97.5])
        rows[k] = {
            "a": va, "b": vb, "diff": vb - va, "ci_lo": float(lo), "ci_hi": float(hi),
            "rel_diff": (vb - va) / va if va else None,
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
        }
    return {
        "a": a["name"], "b": b["name"],
        "same_config": a.get("config_hash") == b.get("config_hash"),
        "provisional": True,
        "diff_ns": rows,
    }


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _ms(ns: float) -> str:
    return f"{ns / 1e6:.3f}"


LABELS = {"query": "query response", "round": "round latency", "task": "task latency"}


def render_markdown(res: dict) -> str:
    m, comp = res["metrics_ns"], res["components_ns"]
    tag = " (PROVISIONAL)" if res["provisional"] else ""
    width = "/".join(str(w) for w in res["widths"])
    rho = f"{res['rho']:g}" if res.get("rho") is not None else "n/a"
    sat = f"{res['saturation_qps']:.0f}" if res.get("saturation_qps") else "n/a"
    load = f"{res['loadavg'][0]:.1f}" if res.get("loadavg") else "n/a"
    lines = [
        f"### {res['name']}{tag}",
        "",
        f"- engine `{res['engine']}`, mode **{res['mode']}**, c = {res['workers']}, w = {width}, "
        f"ρ = {rho} (offered {res['offered_qps']:.0f} QPS, saturation {sat} QPS, measured {res['measured_qps']:.0f} QPS)",
        f"- {res['n_queries']} sub-queries, {res['n_rounds']} rounds, {res['n_tasks']} tasks after warm-up; "
        f"git `{res['git']}`; machine load average {load}",
        f"- service: mean {_ms(comp['service_mean'])}, p50 {_ms(comp['service_p50'])}, p99 {_ms(comp['service_p99'])}, "
        f"p99.9 {_ms(comp['service_p99_9'])} ms; wait: p50 {_ms(comp['wait_p50'])}, p99 {_ms(comp['wait_p99'])} ms; "
        f"generator lag: p50 {_ms(comp['generator_lag_p50'])}, p99 {_ms(comp['generator_lag_p99'])}, "
        f"max {_ms(comp['generator_lag_max'])} ms",
        "",
        f"| metric | value (ms) | 95% CI (bootstrap over rounds/tasks, B = {res['n_boot']}) |",
        "|---|---:|---|",
    ]
    for kind, pcts in (("query", QUERY_PCTS), ("round", ROUND_PCTS), ("task", TASK_PCTS)):
        for p in pcts:
            k = f"{kind}_p{p:g}"
            if k in m:
                lines.append(f"| {LABELS[kind]} p{p:g} | {_ms(m[k]['value'])} | {_ms(m[k]['ci_lo'])} – {_ms(m[k]['ci_hi'])} |")
    lines += ["", "| SLO: rounds within | attainment | 95% CI |", "|---|---:|---|"]
    for ms in SLO_MS:
        s = m[f"slo_{ms}ms"]
        lines.append(f"| {ms} ms | {s['value'] * 100:.2f}% | {s['ci_lo'] * 100:.2f} – {s['ci_hi'] * 100:.2f}% |")
    lines += [
        "",
        f"| round latency | measured (ms) | simulated ideal {res['workers']}-server FIFO (ms) | measured ÷ simulated | 95% CI |",
        "|---|---:|---:|---:|---|",
    ]
    for p in ROUND_PCTS:
        r, s, x = m[f"round_p{p:g}"], m[f"sim_round_p{p:g}"], m[f"ratio_round_p{p:g}"]
        lines.append(f"| p{p:g} | {_ms(r['value'])} | {_ms(s['value'])} | {x['value']:.2f} | {x['ci_lo']:.2f} – {x['ci_hi']:.2f} |")
    lines.append("")
    if res["mode"] == "burst":
        for f in res["burst_floor"]:
            lines.append(
                f"- burst floor, w = {f['width']}: ⌈w/c⌉ = {f['ceil_w_over_c']} service times "
                f"= {_ms(f['floor_ns'])} ms (median service); measured round p50 = {_ms(f['round_p50_ns'])} ms. "
                "The closed-form q^(1/w) rule does not apply in burst mode."
            )
    else:
        lines += [
            "| w | round quantile | equals query quantile | predicted q^(1/w) (ms) | measured (ms) | measured ÷ predicted |",
            "|---:|---|---|---:|---:|---:|",
        ]
        for o in res["order_statistics"]:
            lines.append(
                f"| {o['width']} | p{o['round_pct']:g} | p{o['query_pct_equiv']:.3f} | {_ms(o['predicted_ns'])} | "
                f"{_ms(o['measured_ns'])} | {o['measured_over_predicted']:.2f} |"
            )
    if "deadline_ms" in res:
        lines.append(f"- deadline {res['deadline_ms']} ms: {res['deadline_miss_frac'] * 100:.2f}% of sub-queries missed it "
                     f"({res['dropped_frac'] * 100:.2f}% dropped unserved)")
    return "\n".join(lines) + "\n"


def render_aa(aa: dict) -> str:
    lines = [
        f"### A/A noise floor: {aa['a']} vs {aa['b']} (PROVISIONAL)",
        "",
        "Same configuration, run twice. The true difference is zero, so the spread below is the smallest "
        "effect this setup can distinguish from noise.",
        "",
    ]
    if not aa["same_config"]:
        lines += ["**Warning: the two runs have different config hashes; this is not an A/A pair.**", ""]
    lines += ["| metric | A (ms) | B (ms) | B − A (ms) | 95% CI of the difference | relative | CI excludes 0? |",
              "|---|---:|---:|---:|---|---:|---|"]
    for k, r in aa["diff_ns"].items():
        kind, p = k.split("_p")
        rel = f"{r['rel_diff'] * 100:+.1f}%" if r["rel_diff"] is not None else "n/a"
        lines.append(
            f"| {LABELS[kind]} p{p} | {_ms(r['a'])} | {_ms(r['b'])} | {r['diff'] / 1e6:+.3f} | "
            f"{r['ci_lo'] / 1e6:+.3f} – {r['ci_hi'] / 1e6:+.3f} | {rel} | {'yes' if r['ci_excludes_zero'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def plot_ccdf(res: dict, path: Path) -> None:
    """Complementary CDF, log-log: the y axis is "fraction slower than x", so
    p99 sits at 10^-2 and p99.9 at 10^-3 and the tail is a visible line
    instead of the last pixel of a CDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    series = [
        ("query response", res["_curves"]["query"], "#257de0", "-"),
        ("round latency, measured", res["_curves"]["round"], "#f47230", "-"),
        ("round latency, ideal FIFO simulation", res["_curves"]["sim_round"], "#00b894", "--"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    for label, x, color, style in series:
        x = np.sort(np.asarray(x)) / 1e6
        ccdf = 1.0 - np.arange(1, len(x) + 1) / len(x)
        ax.step(x[:-1], ccdf[:-1], where="post", color=color, linestyle=style, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("latency (ms)", color=muted)
    ax.set_ylabel("fraction slower", color=muted)
    for frac, name in ((1e-1, "p90"), (1e-2, "p99"), (1e-3, "p99.9")):
        if frac > 1.0 / max(len(res["_curves"]["query"]), 2):
            ax.axhline(frac, color=grid, linewidth=1, zorder=0)
            ax.annotate(name, xy=(1.0, frac), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=muted)
    ax.grid(True, which="major", axis="x", color=grid, linewidth=1)
    ax.tick_params(colors=muted, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    width = "/".join(str(w) for w in res["widths"])
    tag = " — provisional" if res["provisional"] else ""
    ax.set_title(f"{res['name']}: {res['engine']}, {res['mode']}, c={res['workers']}, w={width}{tag}",
                 fontsize=10, color=ink, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="run summary JSON written by `load --out`")
    ap.add_argument("--aa", type=Path, help="second run of the same config: report the noise floor")
    ap.add_argument("--csv", help="records CSV for RUN (default: the path stored in the summary)")
    ap.add_argument("--aa-csv", help="records CSV for the --aa run")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples [1000]")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed [0]")
    ap.add_argument("--json-out", type=Path, help="where to write the JSON summary")
    ap.add_argument("--plot", type=Path, help="write a CCDF PNG here")
    args = ap.parse_args(argv)

    meta, df = load_run(args.run, args.csv)
    res = analyze(meta, df, args.boot, args.seed)
    print(render_markdown(res))
    out = public(res)

    if args.aa:
        meta_b, df_b = load_run(args.aa, args.aa_csv)
        res_b = analyze(meta_b, df_b, args.boot, args.seed + 1)
        print(render_markdown(res_b))
        aa = aa_compare(res, res_b)
        print(render_aa(aa))
        out = {"a": out, "b": public(res_b), "aa": aa}

    json_out = args.json_out or args.run.with_suffix(".aa.json" if args.aa else ".analysis.json")
    json_out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {json_out}", file=sys.stderr)
    if args.plot:
        plot_ccdf(res, args.plot)
        print(f"wrote {args.plot}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
