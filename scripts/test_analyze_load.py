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


def test_time_blocks_group_units_by_time():
    t = np.array([0.0, 0.4, 2.5, 0.9, 2.1, 5.0]) * 1e9 + 7e9  # offset: edges are relative to the earliest unit
    blocks = al.time_blocks(t, 1e9)
    assert [sorted(b.tolist()) for b in blocks] == [[0, 1, 3], [2, 4], [5]]  # empty seconds produce no block
    rng = np.random.default_rng(0)
    pick = al.block_resample(blocks, rng)
    # A resample is a union of whole blocks: units of one block appear together.
    counts = np.bincount(pick, minlength=6)
    assert counts[0] == counts[1] == counts[3] and counts[2] == counts[4]
    assert al.time_blocks([], 1e9) == []


def test_block_bootstrap_agrees_with_iid_bootstrap_on_independent_data():
    rng = np.random.default_rng(12)
    x = rng.lognormal(0, 1, 20_000)
    t = np.sort(rng.uniform(0, 200e9, len(x)))  # 200 one-second blocks of ~100 units
    stat = lambda v: al.pct(v, 95)  # noqa: E731
    _, lo_i, hi_i, _ = al.bootstrap_ci(x, stat, 400, rng)
    _, lo_b, hi_b, _ = al.block_bootstrap_ci(x, t, stat, 400, rng)
    assert (hi_b - lo_b) == pytest.approx(hi_i - lo_i, rel=0.25)


def _stall_trace(rng, secs=120, per_sec=200, stall_prob=0.04):
    """Units at a steady rate; in a few random seconds a stall makes ~60% of
    that second's units 50x slower, all together. About 2.4% of all units are
    slow, so the p99 lies inside the stalls and moves with their number."""
    n = secs * per_sec
    t = (np.arange(n) / per_sec) * 1e9
    x = rng.lognormal(0, 0.3, n)
    sec = np.arange(n) // per_sec
    stalled = rng.random(secs) < stall_prob
    within = (np.arange(n) % per_sec) < 0.6 * per_sec
    slow = stalled[sec] & within
    x[slow] *= 50
    return t, x


def test_block_bootstrap_is_wider_and_better_calibrated_under_stalls():
    # The statistic is the share of slow units (SLO violations), whose true
    # value is known exactly: 0.04 * 0.6. The i.i.d. bootstrap treats the
    # ~120 slow units of a stall as 120 independent observations and reports
    # an interval several times too narrow; the block bootstrap resamples the
    # stall as one unit.
    rng = np.random.default_rng(13)
    truth = 0.04 * 0.6
    stat = lambda v: float(np.mean(v > 10))  # noqa: E731
    cover = {"iid": 0, "block": 0}
    width = {"iid": 0.0, "block": 0.0}
    trials = 120
    for _ in range(trials):
        t, x = _stall_trace(rng)
        _, lo, hi, _ = al.bootstrap_ci(x, stat, 200, rng)
        cover["iid"] += lo <= truth <= hi
        width["iid"] += hi - lo
        _, lo, hi, _ = al.block_bootstrap_ci(x, t, stat, 200, rng)
        cover["block"] += lo <= truth <= hi
        width["block"] += hi - lo
    assert width["block"] > 3 * width["iid"], width
    assert cover["iid"] / trials < 0.60, cover          # badly over-confident
    assert cover["block"] / trials > 0.80, cover        # close to the nominal 95% (few stalls per trace)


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
    # (These synthetic traces last under a second: the i.i.d. bootstrap is the
    # right one, and the block bootstrap would have a single block.)
    a = al.analyze(_meta(workers=3), _synthetic_run(7, "burst"), n_boot=200, seed=0, bootstrap="iid")
    same = al.aa_compare(a, a)
    assert same["same_config"]
    assert all(r["diff"] == 0 for r in same["diff_ns"].values())

    b = al.analyze(_meta(workers=3), _synthetic_run(8, "burst"), n_boot=200, seed=1, bootstrap="iid")
    aa = al.aa_compare(a, b)
    assert a["bootstrap"] == "iid"
    # Same process, different seed: the median difference is noise.
    r = aa["diff_ns"]["round_p50"]
    assert r["ci_lo"] <= 0 <= r["ci_hi"]
    assert abs(r["rel_diff"]) < 0.10


def test_analyze_with_block_bootstrap_and_custom_slos():
    df = _synthetic_run(10, "burst", n_rounds=4000)  # ~1.07 s of trace
    res = al.analyze(_meta(workers=3), df, n_boot=100, bootstrap="block", block_secs=0.02, slo_ms=(0.2, 0.5, 50))
    assert res["bootstrap"] == "block" and res["n_blocks"] > 30
    m = res["metrics_ns"]
    assert set(k for k in m if k.startswith("slo_")) == {"slo_0.2ms", "slo_0.5ms", "slo_50ms"}
    assert m["slo_50ms"]["value"] == 1.0 and 0 < m["slo_0.2ms"]["value"] < 1
    for k, v in m.items():
        assert v["ci_lo"] <= v["value"] <= v["ci_hi"], k
    assert m["round_p95"]["ci_lo"] < m["round_p95"]["ci_hi"]
    # An ideal trace stays ideal under any resampling.
    assert m["ratio_round_p95"]["ci_lo"] == pytest.approx(1.0) and m["ratio_round_p95"]["ci_hi"] == pytest.approx(1.0)
    assert "block bootstrap over time" in al.render_markdown(res)
    with pytest.raises(ValueError):
        al.analyze(_meta(workers=3), df, n_boot=10, bootstrap="nope")


def test_pooled_runs_are_simulated_separately_and_reported_per_run():
    runs = [(_meta(workers=3, seed=s), _synthetic_run(20 + s, "burst", n_rounds=1500)) for s in (1, 2, 3)]
    meta, df = al.pool_runs(runs)
    assert df["task"].nunique() == 4500 and sorted(df["run"].unique()) == [0, 1, 2]
    # Runs are separated by idle time, so no 1-second block mixes two runs.
    blk = (df["t_intended_ns"] // 1_000_000_000).to_numpy()
    assert all(len(set(df["run"][blk == b])) == 1 for b in np.unique(blk))
    res = al.analyze(meta, df, n_boot=50, block_secs=0.05)
    assert res["n_rounds"] == 4500 and res["pooled_seeds"] == [1, 2, 3]
    assert [r["n_rounds"] for r in res["per_run"]] == [1500, 1500, 1500]
    # Each run is an ideal FIFO trace; pooling must not create queueing between them.
    assert res["metrics_ns"]["ratio_round_p99"]["value"] == pytest.approx(1.0)
    one = al.analyze(*runs[0], n_boot=10, block_secs=0.05)
    assert res["per_run"][0]["round_p95"] == one["metrics_ns"]["round_p95"]["value"]
    # The measured rate is per second of load, not per second including the gaps.
    assert res["measured_qps"] == pytest.approx(one["measured_qps"], rel=0.1)


def test_concurrency_at_dequeue_by_hand():
    #         query: 0        1        2         3
    deq = np.array([0, 10, 20, 100])
    done = np.array([50, 60, 30, 110])
    # at t=0 nobody else; at 10 query 0; at 20 queries 0 and 1; at 100 nobody
    assert al.concurrency_at_dequeue(deq, done).tolist() == [0, 1, 2, 0]


def _attribution_trace(rng, n=20_000):
    """One worker's view: service = 100 us + 2 ns per code + small noise."""
    codes = rng.integers(90_000, 110_000, n)
    service = (100_000 + 2.0 * codes + rng.normal(0, 2_000, n)).round()
    df = pd.DataFrame({
        "t_intended_ns": np.arange(n) * 10_000_000, "codes_scanned": codes, "largest_list": 4_000,
        "rerank_ns": 10_000, "wait": 1_000.0, "service": service,
    })
    return df


def _finish(df):
    df["t_dequeue_ns"] = df["t_intended_ns"] + df["wait"]
    df["t_done_ns"] = df["t_dequeue_ns"] + df["service"]
    df["response"] = df["wait"] + df["service"]
    return df


def test_tail_attribution_names_the_cause_that_was_injected():
    rng = np.random.default_rng(31)
    n = 20_000
    k = 20  # the slowest 0.1%

    # (a) 20 queries waited 5 ms in the queue.
    df = _attribution_trace(rng, n)
    df.loc[rng.choice(n, k, replace=False), "wait"] = 5_000_000
    t = al.attribute_tail(_finish(df), c=1)
    assert t["n_tail"] == k and t["fit"]["ns_per_code"] == pytest.approx(2.0, rel=0.05) and t["fit"]["r2"] > 0.8
    by = {c["cause"]: c["count"] for c in t["classes"]}
    assert by["queue wait"] == k

    # (b) 20 queries scanned 10x the codes: slow, but exactly as slow as the fit says.
    df = _attribution_trace(rng, n)
    big = rng.choice(n, k, replace=False)
    df.loc[big, "codes_scanned"] = 1_000_000
    df.loc[big, "service"] = 100_000 + 2.0 * 1_000_000
    t = al.attribute_tail(_finish(df), c=1)
    by = {c["cause"]: c["count"] for c in t["classes"]}
    assert by["large work"] == k
    assert t["tail_means_ns"]["codes"] == pytest.approx(1_000_000)

    # (c) 20 queries took 3 ms longer for no reason the records know: interference.
    df = _attribution_trace(rng, n)
    df.loc[rng.choice(n, k, replace=False), "service"] += 3_000_000
    t = al.attribute_tail(_finish(df), c=1)
    by = {c["cause"]: c["count"] for c in t["classes"]}
    assert by["unexplained (service residual)"] == k
    assert t["service_residual_ns"]["max"] == pytest.approx(3_000_000, rel=0.05)

    # (d) 20 queries with a slow rerank.
    df = _attribution_trace(rng, n)
    slow = rng.choice(n, k, replace=False)
    df.loc[slow, "rerank_ns"] = 2_000_000
    df.loc[slow, "service"] += 2_000_000 - 10_000
    t = al.attribute_tail(_finish(df), c=1)
    by = {c["cause"]: c["count"] for c in t["classes"]}
    assert by["rerank"] == k


# --- T1: the policy simulator against hand-computed traces -------------------


def test_policy_simulator_as_fifo_equals_the_fifo_simulator():
    rng = np.random.default_rng(11)
    for c in (1, 3):
        for w in (1, 4):
            n_rounds = 400
            release = np.repeat(np.cumsum(rng.exponential(w * 100 / (0.8 * c), n_rounds)).round(), w)
            service = rng.exponential(100, n_rounds * w).round()
            group = np.repeat(np.arange(n_rounds), w)
            start, done = al.simulate_fifo(release, service, c)
            p_start, p_done, shed = al.simulate_policy(release, service, group, c, "fifo")
            assert np.array_equal(start, p_start) and np.array_equal(done, p_done) and not shed.any()
            # One width: SRPT (pure or aged) and EDF serve in the same order as FIFO.
            for kw in (dict(sched="round-srpt"), dict(sched="round-srpt", age_ns=250.0), dict(sched="edf", deadline_ns=1e4)):
                assert np.array_equal(al.simulate_policy(release, service, group, c, **kw)[1], done), kw


def test_srpt_simulator_by_hand():
    # One server, every service 1. Round A = 3 sub-queries released at 0,
    # round B = 1 sub-query released at 0.5.
    arrival = [0, 0, 0, 0.5]
    service = [1, 1, 1, 1]
    group = [0, 0, 0, 1]
    # FIFO: A0 0-1, A1 1-2, A2 2-3, B 3-4. Round latencies: A 3, B 3.5.
    _, done, _ = al.simulate_policy(arrival, service, group, 1, "fifo")
    assert done.tolist() == [1, 2, 3, 4]
    # Pure SRPT: A0 is already in service when B arrives (no preemption). At
    # t = 1, A has 2 unserved and B has 1: B runs 1-2, then A1 2-3, A2 3-4.
    # Round latencies: A 4, B 1.5. The mean falls from 3.25 to 2.75.
    start, done, shed = al.simulate_policy(arrival, service, group, 1, "round-srpt")
    assert start.tolist() == [0, 2, 3, 1] and done.tolist() == [1, 3, 4, 2] and not shed.any()
    # Aged SRPT, key = release + unserved × age. At t = 1: A = 0 + 2 × age,
    # B = 0.5 + 1 × age. B passes only if age > 0.5.
    assert al.simulate_policy(arrival, service, group, 1, "round-srpt", age_ns=0.4)[1].tolist() == [1, 2, 3, 4]
    assert al.simulate_policy(arrival, service, group, 1, "round-srpt", age_ns=0.6)[1].tolist() == [1, 3, 4, 2]
    # A tie on the key goes to the round released first.
    assert al.simulate_policy(arrival, service, group, 1, "round-srpt", age_ns=0.5)[1].tolist() == [1, 2, 3, 4]

    # The count is of *unserved* sub-queries. A = 4 at t = 0, B = 3 at t = 1.5:
    # at t = 2 A has 2 left and keeps the server; B runs last.
    _, done, _ = al.simulate_policy([0, 0, 0, 0, 1.5, 1.5, 1.5], [1] * 7, [0, 0, 0, 0, 1, 1, 1], 1, "round-srpt")
    assert done.tolist() == [1, 2, 3, 4, 5, 6, 7]
    # … whereas a round of 1 arriving then would pass: A0 0-1, A1 1-2, C 2-3, A2 3-4, A3 4-5.
    _, done, _ = al.simulate_policy([0, 0, 0, 0, 1.5], [1] * 5, [0, 0, 0, 0, 1], 1, "round-srpt")
    assert done.tolist() == [1, 2, 4, 5, 3]

    # Two servers, rounds are not interleaved: A = 3 and B = 2 both at 0, C = 1 at 0.
    # Pure SRPT order: C, B, B, A, A, A on two servers with service 1:
    # C 0-1, B0 0-1, B1 1-2, A0 1-2, A1 2-3, A2 2-3.
    _, done, _ = al.simulate_policy([0] * 6, [1] * 6, [0, 0, 0, 1, 1, 2], 2, "round-srpt")
    assert done.tolist() == [2, 3, 3, 1, 2, 1]


def test_edf_simulator_by_hand():
    # One relative deadline: the earliest release has the earliest deadline.
    # One server, service 1. A (2 sub-queries) at 0, B (1) at 0.2, C (2) at 0.1,
    # given out of release order on purpose: C must be served before B.
    arrival = [0, 0, 0.2, 0.1, 0.1]
    group = [0, 0, 1, 2, 2]
    start, done, _ = al.simulate_policy(arrival, [1] * 5, group, 1, "edf", deadline_ns=10)
    # A0 0-1, A1 1-2, C0 2-3, C1 3-4, B 4-5.
    assert done.tolist() == [1, 2, 5, 3, 4]
    assert start.tolist() == [0, 1, 4, 2, 3]
    with pytest.raises(ValueError):
        al.simulate_policy(arrival, [1] * 5, group, 1, "edf")


def test_shed_round_simulator_by_hand():
    # One server, service 1, known in advance (ewma0 = 1), deadline 3, rounds
    # of 2. Rule: shed if (queued + w) × ewma ÷ c > deadline.
    #   t = 0    queue empty:            (0 + 2) × 1 = 2 <= 3   admit; A0 0-1
    #   t = 0.5  A1 queued:              (1 + 2) × 1 = 3 <= 3   admit (on the deadline is not past it)
    #   t = 1    A1, B0, B1 queued:      (3 + 2) × 1 = 5 >  3   shed  (the release is seen before the dequeue at t = 1)
    #   t = 4    queue empty again:      (0 + 2) × 1 = 2 <= 3   admit; D0 4-5, D1 5-6
    arrival = [0, 0, 0.5, 0.5, 1, 1, 4, 4]
    group = [0, 0, 1, 1, 2, 2, 3, 3]
    start, done, shed = al.simulate_policy(arrival, [1] * 8, group, 1, "fifo", deadline_ns=3, admit="shed-round", ewma0=1)
    assert shed.tolist() == [False, False, False, False, True, True, False, False]
    assert done.tolist() == [1, 2, 3, 4, 1, 1, 5, 6]
    assert start[4] == done[4] == 1  # the "busy" answer is immediate
    # Without a first estimate nothing can be shed until a service has completed.
    _, _, shed = al.simulate_policy(arrival[:6], [1] * 6, group[:6], 1, "fifo", deadline_ns=0.5, admit="shed-round")
    assert shed.tolist() == [False, False, False, False, True, True]  # t = 1: A0 done, ewma = 1, (3 + 2) > 0.5

    # The moving average follows the completed services: services of 2,
    # estimate 1. Deadline 4.2, rounds of 2 at 0 and 2.
    #   t = 0  (0 + 2) × 1 = 2                  admit; A0 0-2
    #   t = 2  A0 done: ewma = 1 + (2 − 1)/8 = 1.125; A1 queued: (1 + 2) × 1.125 = 3.375 <= 4.2  admit
    #   t = 4  A1 done (2-4): ewma = 1.234375; B0, B1 queued: (2 + 2) × 1.234 = 4.94 > 4.2  shed
    _, done, shed = al.simulate_policy([0, 0, 2, 2, 4, 4], [2] * 6, [0, 0, 1, 1, 2, 2], 1, "fifo", deadline_ns=4.2,
                                       admit="shed-round", ewma0=1)
    assert shed.tolist() == [False, False, False, False, True, True]
    assert done.tolist() == [2, 4, 6, 8, 4, 4]
    # No lock-out. A wildly inflated estimate (1000 per query against a
    # deadline of 3) would shed everything for ever, since nothing served
    # means nothing to correct it with. A round that finds the queue empty is
    # admitted regardless, and its services pull the average down:
    #   t = 0   empty: admit; A0 0-1, A1 1-2
    #   t = 0.5 A1 queued, (1 + 2) × 1000 > 3: shed
    #   t = 10  empty: admit; ewma = 1000 → 875.1 → 765.8 after A's two services
    arr = [0, 0, 0.5, 0.5, 10, 10]
    _, l_done, lock = al.simulate_policy(arr, [1] * 6, [0, 0, 1, 1, 2, 2], 1, "fifo", deadline_ns=3, admit="shed-round",
                                         ewma0=1000)
    assert lock.tolist() == [False, False, True, True, False, False] and l_done.tolist() == [1, 2, 0.5, 0.5, 11, 12]
    # Without the rule the same trace is locked out from the first round on.
    assert al.simulate_policy(arr, [1] * 6, [0, 0, 1, 1, 2, 2], 1, "fifo", deadline_ns=3, admit="shed-round", ewma0=1000,
                              admit_into_empty=False)[2].all()
    # Deterministic: the same inputs give the same decisions.
    again = al.simulate_policy([0, 0, 2, 2, 4, 4], [2] * 6, [0, 0, 1, 1, 2, 2], 1, "fifo", deadline_ns=4.2,
                               admit="shed-round", ewma0=1)
    assert np.array_equal(again[2], shed) and np.array_equal(again[1], done)


def _policy_run(seed: int, sched: str, c: int = 3, n_rounds: int = 3000, **kw) -> pd.DataFrame:
    """An ideal trace under a policy, built with the policy simulator: rounds
    of width 2 and 8 alternate, so the disciplines really differ."""
    rng = np.random.default_rng(seed)
    widths = np.where(np.arange(n_rounds) % 2 == 0, 2, 8)
    group = np.repeat(np.arange(n_rounds), widths)
    release = np.repeat(np.cumsum(rng.exponential(5 * 100_000 / (0.8 * c), n_rounds)).round(), widths)
    service = rng.exponential(100_000, len(group)).round()
    start, done, shed = al.simulate_policy(release, service, group, c, sched, **kw)
    pos = np.arange(len(group)) - np.repeat(np.cumsum(widths) - widths, widths)
    df = pd.DataFrame([_row(int(group[i]), 0, int(pos[i]), int(release[i]), int(start[i]), int(done[i]))
                       for i in range(len(group))], columns=COLS)
    df["shed"] = shed.astype(int)
    return df


def test_measured_over_simulated_is_one_under_each_discipline():
    # The analysis replays the run's own discipline, so an ideal SRPT / EDF
    # trace has ratio 1; replayed as FIFO it does not.
    for sched, cfg, kw in (
        ("round-srpt", {"sched": "round-srpt", "srpt_age_ms": "inf"}, {}),
        ("round-srpt", {"sched": "round-srpt", "srpt_age_ms": 0.5}, {"age_ns": 500_000.0}),
        ("edf", {"sched": "edf", "deadline_ms": 5, "serve_late": True}, {"deadline_ns": 5e6}),
    ):
        df = _policy_run(21, sched, **kw)
        res = al.analyze(_meta(workers=3, **cfg), df, n_boot=30)
        for p in al.ROUND_PCTS:
            assert res["metrics_ns"][f"ratio_round_p{p}"]["value"] == pytest.approx(1.0), (sched, p)
        assert res["policy"]["sched"] == sched and "shed_rate" not in res["metrics_ns"]
    # SRPT really reordered this trace: a FIFO replay disagrees.
    df = _policy_run(21, "round-srpt")
    as_fifo = al.analyze(_meta(workers=3), df, n_boot=30)["metrics_ns"]
    assert as_fifo["ratio_round_p50"]["value"] < 0.99
    # And it does what SRPT is for: the median round is faster than under FIFO.
    fifo = al.analyze(_meta(workers=3), _policy_run(21, "fifo"), n_boot=30)["metrics_ns"]
    assert as_fifo["round_p50"]["value"] < fifo["round_p50"]["value"]


def test_shed_rounds_are_counted_and_kept_out_of_the_latencies():
    # tiny_trace plus a shed round (task 2, released and answered at 3000)
    # and a deadline of 300 ns: rounds have latency 250, 150, 600.
    df = tiny_trace()
    df["shed"] = 0
    shed_rows = pd.DataFrame([_row(2, 0, 0, 3000, 3000, 3000), _row(2, 0, 1, 3000, 3000, 3000)], columns=COLS)
    shed_rows["shed"] = 1
    df = pd.concat([df, shed_rows], ignore_index=True)
    meta = _meta(admit="shed-round", deadline_ms=300e-6, serve_late=True)
    res = al.analyze(meta, df, n_boot=50)
    m = res["metrics_ns"]
    assert (res["n_rounds_offered"], res["n_rounds"], res["n_rounds_shed"], res["n_queries"]) == (4, 3, 1, 5)
    assert m["shed_rate"]["value"] == pytest.approx(0.25)
    # Latencies are those of the admitted rounds: unchanged by the shed one.
    assert m["round_p50"]["value"] == 250 and m["round_p99"]["value"] == 600
    assert m["ratio_round_p99"]["value"] == pytest.approx(1.0)
    # Two of four offered rounds (250, 150) met the deadline; two of three admitted.
    assert m["deadline_ok_offered"]["value"] == pytest.approx(0.5)
    assert m["deadline_ok_admitted"]["value"] == pytest.approx(2 / 3)
    # Goodput: 2 rounds within the deadline over the 3000 ns between the first and last release.
    assert m["goodput_rps"]["value"] == pytest.approx(2 / 3000e-9)
    assert 0.0 <= m["shed_rate"]["ci_lo"] <= 0.25 <= m["shed_rate"]["ci_hi"] <= 1.0
    md = al.render_markdown(res)
    assert "shed rate" in md and "1 of 4 offered rounds" in md and "goodput" in md
    # A pre-T1 CSV (no `shed` column) and a FIFO config report no policy rows.
    old = al.analyze(_meta(), tiny_trace(), n_boot=20)
    assert "shed_rate" not in old["metrics_ns"] and "goodput_rps" not in old["metrics_ns"]
    assert old["n_rounds_offered"] == old["n_rounds"] == 3


def test_shedding_simulation_trades_shed_rate_for_tail():
    # An overloaded stretch: admission caps the admitted rounds' latency near
    # the deadline, and what it sheds is reported.
    rng = np.random.default_rng(4)
    n_rounds, w, c = 4000, 4, 3
    release = np.repeat(np.cumsum(rng.exponential(w * 100 / (0.9 * c), n_rounds)), w)
    service = np.full(n_rounds * w, 100.0)
    group = np.repeat(np.arange(n_rounds), w)
    _, done, _ = al.simulate_policy(release, service, group, c, "fifo")
    lat = (done - release).reshape(n_rounds, w).max(axis=1)
    deadline = 2 * float(np.median(lat))
    _, s_done, shed = al.simulate_policy(release, service, group, c, "fifo", deadline_ns=deadline, admit="shed-round",
                                         ewma0=100.0)
    r_shed = shed.reshape(n_rounds, w)
    assert (r_shed.all(axis=1) | ~r_shed.any(axis=1)).all(), "rounds are shed whole"
    kept = ~r_shed[:, 0]
    s_lat = (s_done - release).reshape(n_rounds, w).max(axis=1)[kept]
    assert 0.01 < 1 - kept.mean() < 0.5
    # The estimate is a fluid one: it ignores the residual of the queries in
    # service (under one service time) and the rounding of the last wave of c
    # (under another). An admitted round is at most two service times late.
    assert s_lat.max() <= deadline + 200.0
    assert np.percentile(s_lat, 99) < np.percentile(lat, 99)


# --- T4: grouped dequeue ------------------------------------------------------


def test_grouped_simulator_by_hand():
    # One server. Round A = 4 sub-queries at t = 0, served as two groups of
    # two (3 time units each). Round B = 1 sub-query at t = 1 (1 unit).
    arr, svc, rnd, size = [0, 0, 1], [3, 3, 1], [0, 0, 1], [2, 2, 1]
    # FIFO: a group holds the server for its whole service time.
    start, done, shed = al.simulate_policy(arr, svc, rnd, 1, "fifo", size=size)
    assert start.tolist() == [0, 3, 6] and done.tolist() == [3, 6, 7] and not shed.any()
    assert np.array_equal(done, al.simulate_fifo(arr, svc, 1)[1])
    # Pure SRPT at t = 3: A has one group = 2 sub-queries left, B has 1. B passes.
    assert al.simulate_policy(arr, svc, rnd, 1, "round-srpt", size=size)[1].tolist() == [3, 7, 4]
    # Aged SRPT counts unserved *sub-queries*, as the Rust queue does: with
    # age 2, A's key is 0 + 2 x 2 = 4 and B's is 1 + 1 x 2 = 3, so B passes.
    # Counting groups instead (no sizes) would give A the key 2 and serve it first.
    assert al.simulate_policy(arr, svc, rnd, 1, "round-srpt", age_ns=2.0, size=size)[1].tolist() == [3, 7, 4]
    assert al.simulate_policy(arr, svc, rnd, 1, "round-srpt", age_ns=2.0)[1].tolist() == [3, 6, 7]

    # Admission counts sub-queries too, and a finished group of n feeds the
    # average n samples of service / n. One server, deadline 3.5, estimate 1:
    #   X (4 sub-queries, one group, 4 units) at 0   -> served 0-4
    #   Y (2, one group, 2 units) at 1               -> queue empty: admitted, served 4-6
    #   Z (2) at 2: (2 queued + 2) x 1 = 4 > 3.5     -> shed  (counting groups: (1 + 1) x 1 = 2, admitted)
    #   U (1, 1 unit) at 4.5                          -> queue empty (Y is in service): admitted, served 6-7
    #   T (2, 2 units) at 5: X is done, 4 samples of 4 / 4 = 1 leave the average at 1;
    #       (1 queued + 2) x 1 = 3 <= 3.5            -> admitted, served 7-9
    #       (one sample of 4 would make it 1.375 and shed T)
    arr, svc, rnd, size = [0, 1, 2, 4.5, 5], [4, 2, 2, 1, 2], [0, 1, 2, 3, 4], [4, 2, 2, 1, 2]
    start, done, shed = al.simulate_policy(arr, svc, rnd, 1, "fifo", deadline_ns=3.5, admit="shed-round", ewma0=1, size=size)
    assert shed.tolist() == [False, False, True, False, False]
    assert done.tolist() == [4, 6, 2, 7, 9]
    assert not al.simulate_policy(arr, svc, rnd, 1, "fifo", deadline_ns=3.5, admit="shed-round", ewma0=1)[2][2]


def test_group_jobs_names_each_group_once():
    # Rows 0-1 and 3-4 are two groups of two (same worker, same dequeue);
    # row 2 was served alone at the same instant by another worker; row 5 has
    # the dequeue time of the first group but is ungrouped (group = 1).
    df = pd.DataFrame({"worker": [0, 0, 1, 0, 0, 0], "t_dequeue_ns": [10, 10, 10, 50, 50, 10], "group": [2, 2, 1, 2, 2, 1]})
    assert al.group_jobs(df).tolist() == [0, 0, 1, 2, 2, 3]
    # Pooled runs: the same (worker, dequeue) in another run is another group.
    df["run"] = [0, 0, 0, 1, 1, 1]
    df["t_dequeue_ns"] = 10
    assert al.group_jobs(df).tolist() == [0, 0, 1, 2, 2, 3]
    # Records from before T4 have no `group` column: every row is its own job.
    assert al.group_jobs(df.drop(columns="group")).tolist() == list(range(6))


def _grouped_run(seed: int, w: int = 8, g: int = 4, n_rounds: int = 3000, c: int = 3, rho: float = 0.6) -> pd.DataFrame:
    """An ideal trace of grouped service: every round of w is served as
    ceil(w / g) groups; a group holds one of c servers for its (random)
    service time and its members finish together. Each sub-query probes 10
    lists; a group of n loads 10 + 5 (n - 1) of them."""
    rng = np.random.default_rng(seed)
    sizes = [min(g, w - at) for at in range(0, w, g)]
    per_round = len(sizes)
    j_size = np.tile(sizes, n_rounds)
    j_round = np.repeat(np.arange(n_rounds), per_round)
    j_service = (rng.exponential(60_000, len(j_size)) * j_size).round()
    release = np.cumsum(rng.exponential(j_service.mean() * per_round / (rho * c), n_rounds)).round()
    start, done = al.simulate_fifo(release[j_round], j_service, c)
    rows = []
    for j in range(len(j_size)):
        r, k = j_round[j], j % per_round
        for m in range(j_size[j]):
            row = _row(int(r), 0, sum(sizes[:k]) + m, int(release[r]), int(start[j]), int(done[j]), worker=k % c)
            rows.append(row + [int(j_size[j]), int(10 + 5 * (j_size[j] - 1))])
    df = pd.DataFrame(rows, columns=COLS + ["group", "group_list_loads"])
    df["lists_probed"] = 10
    df["codes_scanned"] = 1000 + 10 * df["pos"]
    return df


def test_grouped_trace_is_simulated_as_groups_and_reports_its_sharing():
    w, g, c = 8, 4, 3
    df = _grouped_run(31, w, g, c=c)
    res = al.analyze(_meta(workers=c, group=g), df, n_boot=30)
    m = res["metrics_ns"]
    # The simulation serves the recorded groups: an ideal grouped trace has ratio 1.
    for p in al.ROUND_PCTS:
        assert m[f"ratio_round_p{p}"]["value"] == pytest.approx(1.0), p
    # Round latency is what it always was: last completion minus release.
    rounds = df.assign(response=df["t_done_ns"] - df["t_intended_ns"]).groupby("task")["response"].max()
    assert m["round_p95"]["value"] == al.pct(rounds.to_numpy(), 95)
    gr = res["grouping"]
    assert (gr["group"], gr["grouped"], gr["n_groups"]) == (g, True, len(df) // g)
    assert gr["mean_group_size"] == pytest.approx(4.0)
    # Two groups of four per round: 2 x 25 loads for 80 scans.
    assert gr["shared_scan_fraction"] == pytest.approx(1 - 50 / 80)
    # A group's time is counted once: utilisation is the busy share of the servers.
    jobs = df.drop_duplicates(["worker", "t_dequeue_ns"])
    busy = (jobs["t_done_ns"] - jobs["t_dequeue_ns"]).sum()
    span = df["t_intended_ns"].max() - df["t_intended_ns"].min()
    assert res["utilisation"] == pytest.approx(busy / (c * span))
    assert 0.5 < res["utilisation"] < 0.7
    assert gr["service_per_query_mean_ns"] == pytest.approx(busy / len(df))
    # ceil(ceil(8 / 4) / 3) = 1 group service time.
    assert res["burst_floor"][0]["ceil_w_over_c"] == 1 and res["burst_floor"][0]["group"] == g
    # The concurrency table counts a group as one occupant: never more than c - 1 others.
    assert max(r["others_in_service"] for r in res["tail_attribution"]["service_by_concurrency"]) <= c - 1
    assert "grouped dequeue, g = 4" in al.render_markdown(res) and "shared-scan fraction realised 0.375" in al.render_markdown(res)

    # Read as ungrouped records (every member a job of the group's length),
    # the same trace would look far better than an "ideal" queue: that is the
    # mistake the group columns prevent.
    naive = al.analyze(_meta(workers=c), df.drop(columns=["group", "group_list_loads"]), n_boot=30)
    assert naive["metrics_ns"]["ratio_round_p50"]["value"] < 0.8
    assert naive["utilisation"] > 1.5 and naive["grouping"]["shared_scan_fraction"] == pytest.approx(0.0)

    # Uneven groups (w = 5, g = 2: 2, 2, 1) under SRPT and with pooled runs.
    a, b = _grouped_run(32, 5, 2, n_rounds=800), _grouped_run(33, 5, 2, n_rounds=800)
    meta = _meta(workers=3, group=2)
    res = al.analyze(*al.pool_runs([(meta, a), (meta, b)]), n_boot=30)
    assert res["grouping"]["mean_group_size"] == pytest.approx(5 / 3)
    assert res["grouping"]["shared_scan_fraction"] == pytest.approx(1 - 40 / 50)
    assert res["metrics_ns"]["ratio_round_p95"]["value"] == pytest.approx(1.0)
    one_width = al.analyze(_meta(workers=3, group=2, sched="round-srpt"), a, n_boot=30)
    assert one_width["metrics_ns"]["ratio_round_p95"]["value"] == pytest.approx(1.0)  # one width: SRPT is FIFO


# --- T4, idea 1: cross-round groups (--group-scope queue) ---------------------


def test_queue_scope_simulator_by_hand():
    # One server, g = 3. A (1 sub-query, 2 units) at 0; B (2 sub-queries, 1
    # unit each) at 1; C (1 sub-query, 1 unit) at 1.5; D (1, 1 unit) at 9.
    #   t = 0: only A is released -> a group of one (never waits), done 2
    #   t = 2: B0, B1, C0 are queued -> one group across two rounds, 3 units, done 5
    #   t = 9: D alone
    arr, svc, rnd = [0, 1, 1, 1.5, 9], [2, 1, 1, 1, 1], [0, 1, 1, 2, 3]
    start, done, job = al.simulate_queue_scope(arr, svc, rnd, 1, 3)
    assert start.tolist() == [0, 2, 2, 2, 9] and done.tolist() == [2, 5, 5, 5, 10] and job.tolist() == [0, 1, 1, 1, 2]
    # g = 2 cuts the queue in runs of two: (B0, B1) then (C0).
    assert al.simulate_queue_scope(arr, svc, rnd, 1, 2)[1].tolist() == [2, 4, 4, 5, 10]
    # g = 1 is the plain FIFO queue.
    assert np.array_equal(al.simulate_queue_scope(arr, svc, rnd, 1, 1)[1], al.simulate_fifo(arr, svc, 1)[1])
    # The group's service: a saving only for groups of two or more, a
    # smaller one when the group spans rounds. (B0, B1, C0) spans: 3 x 0.9.
    saving = lambda total, n, spans: total * (1 - (0 if n == 1 else 0.1 if spans else 0.2))  # noqa: E731
    assert al.simulate_queue_scope(arr, svc, rnd, 1, 3, saving)[1].tolist() == pytest.approx([2, 4.7, 4.7, 4.7, 10])
    assert al.simulate_queue_scope(arr, svc, rnd, 1, 2, saving)[1].tolist() == pytest.approx([2, 3.6, 3.6, 4.6, 10])
    # Two servers: the second one takes B at its release, without waiting for C.
    start, done, job = al.simulate_queue_scope(arr, svc, rnd, 2, 3)
    assert start.tolist() == [0, 1, 1, 2, 9] and done.tolist() == [2, 3, 3, 3, 10]


def _cross_round_run(seed: int, w: int = 5, g: int = 4, n_rounds: int = 3000, c: int = 3, rho: float = 0.85) -> pd.DataFrame:
    """An ideal trace of cross-round grouped service (`simulate_queue_scope`):
    a free server takes the next up to g released sub-queries of any round.
    Each sub-query probes 10 lists; a group of n loads 10 + 5 (n - 1)."""
    rng = np.random.default_rng(seed)
    n = n_rounds * w
    service = rng.exponential(60_000, n).round()
    release = np.repeat(np.cumsum(rng.exponential(w * 60_000 / (rho * c), n_rounds)), w).round()
    rnd = np.repeat(np.arange(n_rounds), w)
    start, done, job = al.simulate_queue_scope(release, service, rnd, c, g)
    size = np.bincount(job)[job]
    rows = [_row(int(rnd[i]), 0, i % w, int(release[i]), int(start[i]), int(done[i]), worker=int(job[i]) % c)
            + [int(size[i]), int(10 + 5 * (size[i] - 1))] for i in range(n)]
    df = pd.DataFrame(rows, columns=COLS + ["group", "group_list_loads"])
    df["lists_probed"] = 10
    return df


def test_cross_round_groups_are_simulated_and_rounds_keep_their_own_latency():
    # Rounds of 5 served in groups of up to 4: the fifth sub-query of a round
    # is left in the queue and joins whatever is released next.
    w, g, c = 5, 4, 3
    df = _cross_round_run(41, w, g, c=c)
    # The trace has what the scope is for: groups that span rounds. (Workers
    # are numbered by job here, so (worker, dequeue) can merge two groups
    # that started at the same instant only if they share job % c: they do not.)
    jobs = df.groupby(["worker", "t_dequeue_ns"])
    spans = jobs["task"].nunique() > 1
    assert spans.sum() > 100 and (jobs.size() <= g).all()
    res = al.analyze(_meta(workers=c, group=g, group_scope="queue"), df, n_boot=30)
    m, gr = res["metrics_ns"], res["grouping"]
    # Round latency is each member's own round: last completion of the
    # round's sub-queries minus the round's release, whatever groups served them.
    rounds = df.assign(response=df["t_done_ns"] - df["t_intended_ns"]).groupby("task")["response"].max()
    for p in (50, 95, 99):
        assert m[f"round_p{p}"]["value"] == al.pct(rounds.to_numpy(), p)
    # The simulation serves the recorded groups, each from its last member's
    # release: an ideal cross-round trace has ratio 1.
    for p in al.ROUND_PCTS:
        assert m[f"ratio_round_p{p}"]["value"] == pytest.approx(1.0), p
    assert gr["group_scope"] == "queue" and gr["grouped"]
    multi = jobs.size() > 1
    assert (gr["n_multi_member_groups"], gr["n_cross_round_groups"]) == (int(multi.sum()), int((spans & multi).sum()))
    assert 0 < gr["cross_round_group_fraction"] <= 1
    assert gr["mean_group_size"] == pytest.approx(len(df) / len(jobs))
    assert gr["shared_scan_fraction"] == pytest.approx(1 - (10 + 5 * (jobs.size() - 1)).sum() / (10 * len(df)))
    # A group's time is counted once.
    first = df.drop_duplicates(["worker", "t_dequeue_ns"])
    busy = (first["t_done_ns"] - first["t_dequeue_ns"]).sum()
    span = df["t_intended_ns"].max() - df["t_intended_ns"].min()
    assert res["utilisation"] == pytest.approx(busy / (c * span))
    md = al.render_markdown(res)
    assert "group scope: queue" in md and "span more than one round" in md

    # Round-scope groups report no cross-round group, and their scope.
    rs = al.analyze(_meta(workers=3, group=4), _grouped_run(31, 8, 4), n_boot=30)["grouping"]
    assert (rs["group_scope"], rs["n_cross_round_groups"], rs["cross_round_group_fraction"]) == ("round", 0, 0.0)
    assert "group scope" not in al.render_markdown(al.analyze(_meta(workers=3, group=4), _grouped_run(31, 8, 4), n_boot=30))

    # Pooled runs, and a second seed.
    a, b = _cross_round_run(42, 6, 4, n_rounds=800), _cross_round_run(43, 6, 4, n_rounds=800)
    meta = _meta(workers=3, group=4, group_scope="queue")
    pooled = al.analyze(*al.pool_runs([(meta, a), (meta, b)]), n_boot=30)
    assert pooled["metrics_ns"]["ratio_round_p95"]["value"] == pytest.approx(1.0)
    assert pooled["grouping"]["n_cross_round_groups"] > 0


def test_a_cross_round_job_cannot_start_before_its_last_member_is_released():
    # One server, measured slower than ideal. A (released at 0) is recorded
    # as served 0-100. A cross-round group {B (released at 10), C (released
    # at 500)} is recorded as dequeued at 600 and done at 650 (50 of service).
    # D and E only make the trace long enough to analyse.
    #   Ideal queue handed these groups: A 0-100; the group cannot start
    #   before C exists, so 500-550: B's round takes 540, C's 50.
    #   (Started at A's completion it would be 100-150, and C's round would
    #   have finished 350 before it was released.)
    rows = [_row(0, 0, 0, 0, 0, 100) + [1, 0],
            _row(1, 0, 0, 10, 600, 650) + [2, 0],
            _row(2, 0, 0, 500, 600, 650) + [2, 0],
            _row(3, 0, 0, 5000, 5000, 5100) + [1, 0],
            _row(4, 0, 0, 9000, 9000, 9100) + [1, 0]]
    df = pd.DataFrame(rows, columns=COLS + ["group", "group_list_loads"])
    res = al.analyze(_meta(workers=1, group=2, group_scope="queue"), df, n_boot=20)
    m = res["metrics_ns"]
    # Simulated round latencies: 100, 540, 50, 100, 100 -> the largest is B's.
    assert max(m[k]["value"] for k in m if k.startswith("sim_round_p")) == 540
    assert min(m[k]["value"] for k in m if k.startswith("sim_round_p")) >= 50
    # Measured: A 100, B 640, C 150.
    assert max(m[k]["value"] for k in m if k.startswith("round_p")) == 640
    assert res["grouping"]["n_cross_round_groups"] == 1


# --- T4 fix: the balanced split (--group balanced) ------------------------------


def test_balanced_parts_are_min_c_w_in_number_sum_to_w_and_differ_by_at_most_one():
    # The mirror of loadgen::balanced_take, and its test.
    assert al.balanced_parts(4, 3, 4) == [2, 1, 1] and al.balanced_parts(8, 3, 4) == [3, 3, 2]
    assert al.balanced_parts(4, 1, 4) == [4] and al.balanced_parts(1, 3, 4) == [1] and al.balanced_parts(2, 3, 4) == [1, 1]
    for w in range(1, 49):
        for c in range(1, 10):
            for cap in range(1, 10):
                parts = al.balanced_parts(w, c, cap)
                assert sum(parts) == w
                if -(-w // min(c, w)) > cap:  # wider than c groups of `cap`: runs of `cap`
                    assert parts == [cap] * (w // cap) + ([w % cap] if w % cap else [])
                    continue
                assert len(parts) == min(c, w) and max(parts) - min(parts) <= 1
                assert parts == sorted(parts, reverse=True) and max(parts) == -(-w // c)
                start = 0
                for n in parts:  # from inside a part: the rest of that part
                    assert [al.balanced_take(w, pos, c, cap) for pos in range(start, start + n)] == list(range(n, 0, -1))
                    start += n
    with pytest.raises(ValueError):
        al.balanced_take(4, 4, 3, 4)


def test_balanced_simulator_by_hand():
    # Two servers. Round A = 4 sub-queries at t = 0 (1, 2, 3, 4 units): parts
    # 2 + 2, jobs of 3 and 7 units, one on each server. Round B = 3
    # sub-queries at t = 1 (1 unit each): parts 2 + 1; the first waits for
    # the server that frees at 3, the second for the same server at 5.
    # Round C = one sub-query at t = 10: alone, at once.
    arr, svc, rnd = [0, 0, 0, 0, 1, 1, 1, 10], [1, 2, 3, 4, 1, 1, 1, 2], [0, 0, 0, 0, 1, 1, 1, 2]
    start, done, job = al.simulate_balanced(arr, svc, rnd, 2)
    assert start.tolist() == [0, 0, 0, 0, 3, 3, 5, 10]
    assert done.tolist() == [3, 3, 7, 7, 5, 5, 6, 12]
    assert job.tolist() == [0, 0, 1, 1, 2, 2, 3, 4]
    # A saving for groups of two or more only: half.
    half = lambda total, n: total * (0.5 if n > 1 else 1.0)  # noqa: E731
    assert al.simulate_balanced(arr, svc, rnd, 2, 4, half)[1].tolist() == [1.5, 1.5, 3.5, 3.5, 2.5, 2.5, 3.5, 12]
    # Four servers: A is 1 + 1 + 1 + 1, every server takes one (no worker
    # idles while the round has work); B is 1 + 1 + 1 behind them.
    start, done, job = al.simulate_balanced(arr, svc, rnd, 4)
    assert done.tolist() == [1, 2, 3, 4, 2, 3, 3, 12] and job.tolist() == list(range(8))
    # One server takes the whole round (up to the cap), like --group 4.
    assert al.simulate_balanced(arr, svc, rnd, 1)[1].tolist() == [10, 10, 10, 10, 13, 13, 13, 15]
    # A cap of one is the plain FIFO queue.
    for c in (1, 2, 3):
        assert np.array_equal(al.simulate_balanced(arr, svc, rnd, c, cap=1)[1], al.simulate_fifo(arr, svc, c)[1])


def test_balanced_simulator_is_fifo_over_the_parts():
    # The partition is static, so with burst arrival the balanced queue is
    # the FIFO queue whose jobs are the parts, in order: no worker idles
    # while a part is queued, and a round is never served in fewer, longer
    # groups than its parts.
    rng = np.random.default_rng(5)
    for w, c in ((8, 3), (4, 3), (7, 4), (5, 2), (2, 3)):
        n_rounds = 2000
        release = np.repeat(np.cumsum(rng.exponential(w * 50.0 / (0.8 * c), n_rounds)), w)
        service = rng.exponential(50.0, n_rounds * w)
        rnd = np.repeat(np.arange(n_rounds), w)
        saving = lambda total, n: total * (1.0 - 0.03 * (n - 1))  # noqa: E731
        start, done, job = al.simulate_balanced(release, service, rnd, c, 4, saving)
        parts = al.balanced_parts(w, c, 4)
        assert np.array_equal(np.bincount(job), np.tile(parts, n_rounds))  # every round, exactly its parts
        j_arr = release[np.r_[True, job[1:] != job[:-1]]]
        j_svc = np.array([saving(t, n) for t, n in zip(np.bincount(job, weights=service), np.bincount(job))])
        j_start, j_done = al.simulate_fifo(j_arr, j_svc, c)
        assert np.allclose(done, j_done[job]) and np.allclose(start, j_start[job])
        assert (start >= release).all()


def test_balanced_split_is_never_worse_on_the_e3_traces(monkeypatch):
    """The claim the balanced split was built on, as a test: replayed on
    E3's recorded traces with the measured group savings
    (results/t4/group_savings.json), **every** cell median is at or below
    zero: Δp50, Δp95 and Δp99 × ρ 0.3 to 0.9 × w 4 and 8 × real and
    shuffled rounds, each the median over the ten per-seed changes of the
    cell (two sources × five seeds, the convention of results/t4/whatif.md
    §3). A prediction; the timed grid is judged by docs/eval.md §7c."""
    import t4_report as t4r

    monkeypatch.chdir(t4r.ROOT)
    run_json = t4r.E3_RUNS / "subq-trecrag_real_w8_burst_r0.9__s1.json"
    if not run_json.exists():  # the cloud bundle ships no results/ (scripts/cloud/bundle.sh)
        pytest.skip("E3 run summaries absent (results/ is not in the cloud bundle)")
    probe = json.loads(run_json.read_text())["csv"]
    if not (t4r.ROOT / probe).exists() or not (t4r.T4 / "group_savings.json").exists():
        pytest.skip("E3's recorded traces (results/raw/e3) or the group savings are not on this machine")
    saving, sfile = t4r.load_savings()
    assert {r["g"] for r in sfile["rows"]} >= {2, 3, 4}, "the groups of 3 must be measured, not interpolated"
    res = t4r.balanced_cells(saving)
    cells = res["balanced"]
    assert sorted(cells) == sorted((kind, w, rho) for kind in ("real", "shuffled") for w in (4, 8) for rho in t4r.WHATIF_RHOS)
    assert t4r.WHATIF_RHOS == (0.3, 0.5, 0.7, 0.8, 0.9)
    worse = {f"{kind} w{w} rho {rho} {k}": round(100 * float(cell["median"][i]), 2)
             for (kind, w, rho), cell in cells.items() for i, k in enumerate(("p50", "p95", "p99")) if cell["median"][i] > 0}
    assert all(cell["seeds"].shape == (10, 3) for cell in cells.values())
    assert not worse, f"cell medians above zero (%): {worse}"
    # The control: the same grouping without a saving is not free, so the
    # result above is the scan saving and not an artefact of the replay.
    assert max(float(cell["median"].max()) for cell in res["grouping only"].values()) > 0


def _point(cell, rho, arm, p50, p95=None, p99=None):
    """An analysed point with five seeds, as `t4_report.py analyze` writes it."""
    rep = "b" if arm.endswith("@b") else ""
    base = arm.split("@")[0]
    per_run = [{"run": i, "round_p50": float(a), "round_p95": float(b), "round_p99": float(c)}
               for i, (a, b, c) in enumerate(zip(p50, p95 or p50, p99 or p50))]
    return f"{cell}_r{rho}_{arm}", {"cell": cell, "arm": base, "per_run": per_run,
                                    "runs": [f"{cell}_r{rho}_{base}__s{i + 1}{rep}" for i in range(len(per_run))]}


def test_acceptance_of_the_balanced_split():
    import t4_report as t4r

    cell = "subq-trecrag_real_w8"
    coded = [100.0] * 5

    def run(bal, ctl=(101,) * 5, aa=(98, 101, 103, 99, 100), n=5):
        pts = dict([_point(cell, "0.5", "coded", coded[:n]), _point(cell, "0.5", "coded@b", aa[:n]),
                    _point(cell, "0.5", "batched-bal", bal[:n]), _point(cell, "0.5", "coded-bal", ctl[:n])])
        return t4r.acceptance(pts)

    # Median at or below zero: passes, whatever single seeds do.
    res = run([95, 96, 100, 104, 99])
    assert res["pass"] and res["complete"] and [r["outcome"] for r in res["checks"]] == ["pass"] * 3
    assert res["checks"][0]["median"] == pytest.approx(-0.01) and res["checks"][0]["aa_largest"] == pytest.approx(0.03)
    assert len(res["controls"]) == 1 and res["controls"][0]["median"] == pytest.approx(0.01)
    # Positive, but below the largest A/A change (3%) and only 3 of 5 seeds positive: within A/A.
    res = run([102, 102, 102, 99, 98])
    assert res["pass"] and res["checks"][0]["outcome"] == "pass (within A/A)" and res["checks"][0]["positive_seeds"] == 3
    # Positive and below A/A, but 4 of 5 seeds agree: fails.
    assert not run([102, 102, 102, 101, 98])["pass"]
    # Positive and above the largest A/A change: fails, even with few positive seeds.
    res = run([104, 104, 104, 90, 90])
    assert not res["pass"] and res["complete"] and res["checks"][0]["outcome"] == "fail"
    # The control: grouping without the scan may cost up to 4% at p50, not more.
    assert run([95] * 5, ctl=[103.5] * 5)["pass"] and not run([95] * 5, ctl=[104.5] * 5)["pass"]
    # ... or less than the cell's largest A/A p50 change (here 6%).
    assert run([95] * 5, ctl=[105] * 5, aa=(94, 100, 100, 100, 100))["pass"]
    # A partial grid is incomplete when the full grid is expected, never a pass.
    pts = dict([_point(cell, "0.5", "coded", coded), _point(cell, "0.5", "coded@b", (98, 101, 103, 99, 100)),
                _point(cell, "0.5", "batched-bal", [95] * 5), _point(cell, "0.5", "coded-bal", [101] * 5)])
    assert t4r.acceptance(pts)["pass"]
    res = t4r.acceptance(pts, expect_points=t4r.ACCEPT_POINTS)
    assert not res["pass"] and not res["complete"]
    # Fewer than five paired seeds, or no A/A pair: incomplete, which is not a pass.
    res = run([95] * 5, n=4)
    assert not res["pass"] and not res["complete"] and res["checks"][0]["outcome"] == "incomplete"
    pts = dict([_point(cell, "0.5", "coded", coded), _point(cell, "0.5", "batched-bal", [95] * 5), _point(cell, "0.5", "coded-bal", [100] * 5)])
    assert not t4r.acceptance(pts)["complete"]


def test_the_grid_names_the_balanced_arms():
    import t4_report as t4r
    import t4_runs

    assert t4_runs.arm_args("batched-bal") == ["--engine", "batched", "--group", "balanced"]
    assert t4_runs.arm_args("coded-bal") == ["--engine", "coded", "--group", "balanced"]
    assert t4_runs.arm_args("coded") == ["--engine", "coded"] and t4_runs.arm_args("batched-g4") == ["--engine", "batched", "--group", "4"]
    assert t4_runs.arm_args("batched-g8-queue") == ["--engine", "batched", "--group", "8", "--group-scope", "queue"]
    for bad in ("batched", "coded-queue", "batched-bal-queue", "bal"):
        with pytest.raises(ValueError):
            t4_runs.arm_args(bad)
    # The acceptance grid: the four arms on all eight cells at E3's five loads, five seeds.
    runs = list(t4_runs.plan(rhos=t4_runs.BAL_RHOS, arms_of=t4_runs.bal_arms_of))
    assert len(runs) == 8 * 5 * 5 * 4 and len({name for name, *_ in runs}) == len(runs)
    assert {arm for *_, arm in runs} == {"coded", "batched-bal", "coded-bal"}
    assert sum(name.endswith("b") for name, *_ in runs) == 8 * 5 * 5  # the A/A copies
    assert {rho for _, _, rho, _, _ in runs} == {0.3, 0.5, 0.7, 0.8, 0.9}
    # The unchanged T4 grid has none of them.
    assert not any("bal" in name for name, *_ in t4_runs.plan())
    # Report order: coded arms first, the balanced split before the fixed sizes.
    arms = ["batched-g4", "coded-bal", "batched-bal", "coded", "batched-g8-queue", "coded-g4", "batched-g2"]
    assert sorted(arms, key=t4r.arm_key) == ["coded", "coded-bal", "coded-g4", "batched-bal", "batched-g2", "batched-g4", "batched-g8-queue"]
    m = t4r.NAME.fullmatch("subq-bcp_shuffled_w4_r0.3_batched-bal__s3")
    assert m and (m.group(1), m.group(5), m.group(6), m.group(7)) == ("subq-bcp_shuffled_w4", "0.3", "batched-bal", "3")


def test_ungrouped_records_are_unchanged_by_the_group_columns():
    # A run without --group: adding the two columns as the generator writes
    # them (group = 1, loads = lists probed) changes no number.
    df = _synthetic_run(5, "burst", n_rounds=600)
    df["lists_probed"] = 7
    before = al.public(al.analyze(_meta(workers=3), df, n_boot=30))
    with_cols = df.assign(group=1, group_list_loads=7)
    after = al.public(al.analyze(_meta(workers=3), with_cols, n_boot=30))
    assert json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True)
    assert before["grouping"] == {**before["grouping"], "group": 1, "grouped": False, "mean_group_size": 1.0,
                                  "shared_scan_fraction": 0.0}
    assert "grouped dequeue" not in al.render_markdown(al.analyze(_meta(workers=3), df, n_boot=30))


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
    assert "block bootstrap over time" in out and "Tail attribution" in out
    assert al.main([str(tmp_path / "a.json"), "--boot", "30", "--bootstrap", "iid", "--slo-ms", "1,50",
                    "--pool", str(tmp_path / "b.json"), "--json-out", str(tmp_path / "pooled.json")]) == 0
    out = capsys.readouterr().out
    assert "i.i.d." in out and "| 50 ms |" in out and "2 pooled runs" in out
    assert json.loads((tmp_path / "pooled.json").read_text())["n_rounds"] == 800
    analysis = json.loads((tmp_path / "a.analysis.json").read_text())
    assert analysis["n_rounds"] == 400 and "_reps" not in analysis
    assert png.stat().st_size > 1000

    assert al.main([str(tmp_path / "a.json"), "--aa", str(tmp_path / "b.json"), "--boot", "30"]) == 0
    assert "A/A noise floor" in capsys.readouterr().out
    assert json.loads((tmp_path / "a.aa.json").read_text())["aa"]["same_config"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
