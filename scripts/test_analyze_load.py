# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8", "pytest>=8"]
# ///
"""Tests for scripts/analyze_load.py.

    uv run scripts/test_analyze_load.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import analyze_load as al  # noqa: E402


# --- the queue simulator against textbook results ---------------------------


def _poisson_arrivals(rng, lam, n):
    return np.cumsum(rng.exponential(1 / lam, n))


def _mean_wait(arrival, service, c):
    start, _ = al.simulate_fifo(arrival, service, c)
    return float(np.mean(start - arrival))


def test_simulator_reproduces_mm1_mean_wait():
    # M/M/1: Poisson arrivals, exponential service. Wq = rho / (mu - lam).
    rng = np.random.default_rng(1)
    lam, mu, n = 0.5, 1.0, 600_000
    got = _mean_wait(_poisson_arrivals(rng, lam, n), rng.exponential(1 / mu, n), 1)
    want = (lam / mu) / (mu - lam)
    assert got == pytest.approx(want, rel=0.03)


def test_simulator_reproduces_md1_mean_wait():
    # M/D/1: constant service (the null engine). Wq = rho / (2 mu (1 - rho)),
    # exactly half the M/M/1 wait: removing service variance halves queueing.
    rng = np.random.default_rng(2)
    lam, mu, n = 0.7, 1.0, 600_000
    got = _mean_wait(_poisson_arrivals(rng, lam, n), np.full(n, 1 / mu), 1)
    rho = lam / mu
    assert got == pytest.approx(rho / (2 * mu * (1 - rho)), rel=0.03)


def test_simulator_reproduces_mmc_mean_wait():
    # M/M/3 (our c = 3): the Erlang C formula.
    rng = np.random.default_rng(3)
    lam, mu, c, n = 2.1, 1.0, 3, 600_000
    got = _mean_wait(_poisson_arrivals(rng, lam, n), rng.exponential(1 / mu, n), c)
    assert got == pytest.approx(al.erlang_c_mean_wait(lam, mu, c), rel=0.04)
    assert al.erlang_c_mean_wait(0.5, 1.0, 1) == pytest.approx(0.5 / (1.0 - 0.5))


def test_simulator_by_hand():
    # Two servers, four jobs arriving together, 10 units each: two start at
    # once, two wait 10. Then a late job finds both servers idle.
    start, done = al.simulate_fifo([0, 0, 0, 0, 100], [10, 10, 10, 10, 5], 2)
    assert start.tolist() == [0, 0, 10, 10, 100]
    assert done.tolist() == [10, 10, 20, 20, 105]
    # Input order need not be arrival order; results come back in input order.
    start, done = al.simulate_fifo([5, 0], [1, 10], 1)
    assert start.tolist() == [10, 0] and done.tolist() == [11, 10]


def test_burst_floor_in_the_simulator():
    # A burst of w = 8 on c = 3 with service s finishes at ceil(8/3) * s = 3s.
    _, done = al.simulate_fifo(np.zeros(8), np.full(8, 100.0), 3)
    assert done.max() == 300.0


# --- bootstrap ---------------------------------------------------------------


def test_percentile_is_nearest_rank():
    x = np.arange(1, 101)
    assert al.pct(x, 50) == 50 and al.pct(x, 99) == 99 and al.pct(x, 100) == 100
    assert al.pct(x, 99.9) == 100


def test_bootstrap_ci_covers_the_truth_about_95_percent_of_the_time():
    # 300 independent experiments: draw 400 exponentials, build a 95% CI for
    # the median, check whether it contains the true median ln 2. A correct
    # 95% interval contains it in roughly 95% of experiments.
    rng = np.random.default_rng(4)
    truth, trials, hits = np.log(2), 300, 0
    for _ in range(trials):
        x = rng.exponential(1.0, 400)
        _, lo, hi, _ = al.bootstrap_ci(x, np.median, 200, rng)
        hits += lo <= truth <= hi
    assert 0.90 <= hits / trials <= 0.99, hits / trials


def test_gather_expands_rounds_to_their_queries():
    starts, lens = np.array([0, 2, 5]), np.array([2, 3, 1])
    assert al._gather(starts, lens, np.array([2, 0, 0, 1])).tolist() == [5, 0, 1, 0, 1, 2, 3, 4]


# --- aggregation on a hand-made trace ----------------------------------------

COLS = ["task", "task_id", "round_idx", "pos", "query_idx", "worker", "warmup", "dropped", "t_intended_ns",
        "t_enqueue_ns", "t_dequeue_ns", "t_done_ns", "think_before_ns", "n_results", "lists_probed",
        "codes_scanned", "largest_list", "centroid_ns", "scan_ns", "lut_ns"]


def _row(task, rnd, pos, t_int, t_deq, t_done, think=0, warmup=0, worker=0):
    return [task, str(task), rnd, pos, 0, worker, warmup, 0, t_int, t_int, t_deq, t_done, think, 0, 0, 0, 0, 0, 0, 0]


def tiny_trace() -> pd.DataFrame:
    """Burst mode, one worker.

    task 0: round 0 = 2 queries released at 0, done at 100 and 250
            think 1000, so round 1 (1 query) is released at 250 + 1000 = 1250, done at 1400
    task 1: round 0 = 2 queries released at 2000, done at 2100 and 2600
    """
    return pd.DataFrame(
        [
            _row(0, 0, 0, 0, 0, 100),
            _row(0, 0, 1, 0, 100, 250),
            _row(0, 1, 0, 1250, 1300, 1400, think=1000),
            _row(1, 0, 0, 2000, 2000, 2100),
            _row(1, 0, 1, 2000, 2100, 2600),
        ],
        columns=COLS,
    )


def test_round_and_task_aggregation_by_hand():
    df = tiny_trace()
    df["response"] = df["t_done_ns"] - df["t_intended_ns"]
    rounds = al.aggregate_rounds(df)
    # round latency = slowest sub-query, from the round's release
    assert rounds["latency"].tolist() == [250, 150, 600]
    assert rounds["width"].tolist() == [2, 1, 2]
    tasks = al.aggregate_tasks(rounds)
    # task 0 = 250 + think 1000 + 150; task 1 = 600
    assert tasks["latency"].tolist() == [1400, 600]
    # burst identity: the same number as "last answer - first release"
    assert (tasks["last_done"] - tasks["first_release"]).tolist() == [1400, 600]


def _meta(mode="burst", workers=1, **extra):
    cfg = {"engine": "null(service_us=100)", "workers": workers, "mode": mode, "rho": 0.5, "query_rate_qps": 1000.0}
    cfg.update(extra)
    return {"name": "tiny", "provisional": True, "git": "test", "config_hash": "h", "config": cfg,
            "saturation": {"qps": 2000.0}, "loadavg_after": [1.0, 1.0, 1.0]}


def test_analyze_tiny_trace_and_warmup_exclusion():
    df = tiny_trace()
    res = al.analyze(_meta(), df, n_boot=50)
    assert (res["n_queries"], res["n_rounds"], res["n_tasks"]) == (5, 3, 2)
    m = res["metrics_ns"]
    assert m["round_p50"]["value"] == 250 and m["round_p99"]["value"] == 600
    assert m["task_p50"]["value"] == 600 and m["task_p95"]["value"] == 1400
    assert m["slo_2ms"]["value"] == 1.0
    assert res["task_identity_max_err_ns"] == 0
    # The trace is already an ideal 1-server FIFO, so the simulation agrees.
    assert m["ratio_round_p99"]["value"] == pytest.approx(1.0)
    assert res["burst_floor"][-1]["ceil_w_over_c"] == 2

    # Flag task 0's first round as warm-up: the round goes, and so does the
    # whole task (a task latency with a missing round would be wrong).
    df.loc[(df["task"] == 0) & (df["round_idx"] == 0), "warmup"] = 1
    res = al.analyze(_meta(), df, n_boot=50)
    assert (res["n_queries"], res["n_rounds"], res["n_tasks"]) == (3, 2, 1)
    assert res["metrics_ns"]["round_p50"]["value"] == 150


def _synthetic_run(seed: int, mode: str, w: int = 4, n_rounds: int = 3000, c: int = 3) -> pd.DataFrame:
    """An ideal c-server FIFO trace built with the simulator itself."""
    rng = np.random.default_rng(seed)
    n = n_rounds * w
    service = rng.exponential(100_000, n).round()
    if mode == "burst":
        release = np.repeat(np.cumsum(rng.exponential(w * 100_000 / (0.5 * c), n_rounds)), w).round()
    else:
        release = rng.permutation(np.cumsum(rng.exponential(100_000 / (0.5 * c), n))).round()
    start, done = al.simulate_fifo(release, service, c)
    rows = [
        _row(i // w, 0, i % w, int(release[i]), int(start[i]), int(done[i]))
        for i in range(n)
    ]
    return pd.DataFrame(rows, columns=COLS)


def test_measured_over_simulated_is_one_on_an_ideal_trace():
    res = al.analyze(_meta(workers=3), _synthetic_run(5, "burst"), n_boot=100)
    for p in al.ROUND_PCTS:
        r = res["metrics_ns"][f"ratio_round_p{p}"]
        assert r["value"] == pytest.approx(1.0) and r["ci_lo"] == pytest.approx(1.0)
    # CIs bracket their point estimates.
    for k, v in res["metrics_ns"].items():
        assert v["ci_lo"] <= v["value"] <= v["ci_hi"], k


def test_order_statistics_prediction_holds_when_dispersed():
    # Dispersed: members of a round are scattered, so the round maximum
    # behaves like the max of w independent draws.
    res = al.analyze(_meta(mode="dispersed", workers=3), _synthetic_run(6, "dispersed", n_rounds=6000), n_boot=20)
    by_pct = {o["round_pct"]: o for o in res["order_statistics"]}
    assert by_pct[50]["query_pct_equiv"] == pytest.approx(0.5 ** (1 / 4) * 100)
    assert by_pct[50]["measured_over_predicted"] == pytest.approx(1.0, rel=0.05)
    assert by_pct[95]["measured_over_predicted"] == pytest.approx(1.0, rel=0.10)


def test_aa_of_a_run_with_itself_is_zero_and_two_seeds_overlap_zero():
    a = al.analyze(_meta(workers=3), _synthetic_run(7, "burst"), n_boot=200, seed=0)
    same = al.aa_compare(a, a)
    assert same["same_config"]
    assert all(r["diff"] == 0 for r in same["diff_ns"].values())

    b = al.analyze(_meta(workers=3), _synthetic_run(8, "burst"), n_boot=200, seed=1)
    aa = al.aa_compare(a, b)
    # Same process, different seed: the median difference is noise.
    r = aa["diff_ns"]["round_p50"]
    assert r["ci_lo"] <= 0 <= r["ci_hi"]
    assert abs(r["rel_diff"]) < 0.10


def test_cli_end_to_end(tmp_path, capsys):
    df = _synthetic_run(9, "burst", n_rounds=400)
    for name in ("a", "b"):
        df.to_csv(tmp_path / f"{name}.csv", index=False)
        meta = _meta(workers=3)
        meta.update(name=name, csv=str(tmp_path / f"{name}.csv"))
        (tmp_path / f"{name}.json").write_text(json.dumps(meta))
    png = tmp_path / "ccdf.png"
    assert al.main([str(tmp_path / "a.json"), "--boot", "30", "--plot", str(png)]) == 0
    out = capsys.readouterr().out
    assert "round latency p95" in out and "measured ÷ simulated" in out and "PROVISIONAL" in out
    analysis = json.loads((tmp_path / "a.analysis.json").read_text())
    assert analysis["n_rounds"] == 400 and "_reps" not in analysis
    assert png.stat().st_size > 1000

    assert al.main([str(tmp_path / "a.json"), "--aa", str(tmp_path / "b.json"), "--boot", "30"]) == 0
    assert "A/A noise floor" in capsys.readouterr().out
    assert json.loads((tmp_path / "a.aa.json").read_text())["aa"]["same_config"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
