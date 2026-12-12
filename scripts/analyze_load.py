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
- Confidence intervals are bootstrap percentile intervals. Sub-queries of one
  round share a burst and a queue state, so the round (the task, for task
  metrics) is the smallest unit that is ever resampled. By default the unit is
  larger still: a **block of time** (`--bootstrap block`, 1-second blocks of
  round release times, `--block-secs`). Rounds that are close in time share a
  queue backlog and any machine stall, so they are not independent either;
  resampling whole seconds keeps that dependence inside the unit. `--bootstrap
  iid` is the older scheme (rounds drawn independently), kept for comparison:
  it is too narrow whenever a stall spans many rounds.
- Several runs of one point (arrival seeds) can be pooled (`--pool`): each run
  is simulated on its own, blocks never span runs, and the per-run values are
  reported next to the pooled one.
- Warm-up rows (flagged by the generator) are dropped before any statistic,
  but they are kept for the simulation, because the queue they left behind is
  real.

Trace-driven simulation: replay the recorded intended arrival times and the
recorded per-query service times through an ideal `c`-server queue (no
wake-up cost, no lock, no generator lag). "measured / simulated" then says how
much of the round latency the ideal queue already explains. A ratio near 1
means the tail is queueing; above 1 is harness or interference overhead
*beyond* what the service times already contain.

Server policies (T1). The run's config names the queue discipline (`sched`:
fifo, round-srpt, edf) and the admission rule (`admit`: none, shed-round):

- The simulation replays the *same discipline* (`simulate_policy`), so
  measured / simulated keeps its meaning under every policy. Admission
  decisions are taken as recorded: a shed round has no service time to
  replay, so the simulated queue holds exactly the admitted rounds.
- A shed round was never served. Latency percentiles are over **admitted**
  rounds, and the **shed rate** (shed rounds / offered rounds) is reported
  next to them, with the same bootstrap.
- With a deadline: **goodput** = rounds completed within the deadline per
  second (shed rounds and late rounds do not count), and the share of
  offered / of admitted rounds that met it.

Grouped dequeue (T4, `load --group g`). A worker may answer several
sub-queries of one round in one call. The CSV then has `group` (how many were
answered together) and `group_list_loads` (lists that group loaded); the
members of a group share `worker`, `t_dequeue_ns` and `t_done_ns`.

- **Round latency is unchanged in definition**: last `t_done` of the round's
  sub-queries minus the release. So is query response. A grouped sub-query's
  `t_done` is its group's (results are not streamed), which can only
  overstate a member's response, never the round's.
- `service = t_done − t_dequeue` of a grouped row is the **group's** service
  time. Worker utilisation counts it once per group, and the report adds the
  per-sub-query service (`service ÷ group`).
- **The simulation serves groups**: one job per recorded group, occupying one
  server for the group's recorded service time, all members done together
  (`group_jobs`, `simulate_policy(..., size=)`). With burst arrival the groups
  of a round do not depend on timing (its records in runs of `g`), so the
  recorded groups are the ones an ideal queue would form.
- Per run: **mean group size** and the **shared-scan fraction realised**,
  `1 − Σ group_list_loads ÷ Σ lists_probed` (0 for an engine that shares
  nothing, and for `g = 1`).

Balanced groups (`load --group balanced`). The group is sized from the
round at the dequeue: a round of w is cut, by position, into min(c, w)
near-equal consecutive parts, largest first (c = 3: 2 + 1 + 1 for w = 4,
3 + 3 + 2 for w = 8), and a free worker takes the head round's queued
sub-queries up to the next part boundary (`balanced_take`, the mirror of
`loadgen::balanced_take`). The CSV is that of any grouped run and is analysed
the same way: with burst arrival the parts do not depend on timing either.
`simulate_balanced` is the ideal queue that forms these groups itself (the
replay prediction of `t4_report.py whatif`, and the tests).

Cross-round groups (`load --group g --group-scope queue`). A group may then
hold sub-queries of several rounds (the next g in the queue, in discipline
order). Nothing in the CSV changes; what changes is what a group *is*:

- **Round latency still uses each member's own round**: the round of a
  sub-query is its (task, round_idx), whatever group served it.
- **The simulated job of a group becomes available when its last member is
  released** (`max` of the members' release times; for a one-round group that
  is the round's release, as before). It then holds one server for the
  group's recorded service time and every member completes with it; a
  member's simulated response is that completion minus its *own* release.
- Unlike the groups of a burst, cross-round groups **depend on timing** (on
  what was queued at each dequeue), so the simulation is an ideal queue
  *handed the recorded groups*, not one that forms its own. Under round-SRPT
  or EDF a cross-round job is ordered by the round of its first member (the
  discipline's pick); the T4 grid is FIFO, where the order is by release.
  `simulate_queue_scope` is the ideal queue that does form its own groups
  (used for predictions and by the tests).
- Per run: `group_scope` and the **share of multi-member groups that span
  more than one round**.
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


SRPT_DEFAULT_AGE_NS = 10e6  # loadgen::SRPT_DEFAULT_AGE_NS


def simulate_policy(arrival, service, group, c: int, sched: str = "fifo", age_ns: float = math.inf,
                    deadline_ns: float | None = None, admit: str = "none", ewma0: float = 0.0,
                    admit_into_empty: bool = True, size=None):
    """Ideal c-server queue under the server policies of `loadgen.rs` (T1).

    One row per sub-query: its arrival (release) time, its service time and
    the round it belongs to (`group`). Rows of one round with one arrival time
    are released together, as a burst. Returns (start, done, shed) in the
    input order.

    Disciplines (which queued sub-query a free server takes):

      fifo        release order (ties: input order)
      round-srpt  the round with the smallest  release + unserved × age_ns,
                  ties to the round released first. `age_ns = inf` is pure
                  "fewest unserved sub-queries first".
      edf         the round with the earliest  release + deadline_ns

    Admission (`admit="shed-round"`): at its release a round of w sub-queries
    is rejected whole when something is queued and

        (queued sub-queries + w) × ewma ÷ c  >  deadline_ns

    where `ewma` is the moving average (weight 1/8, first sample replaces
    `ewma0 = 0`) of the service times completed so far. A round that finds
    the queue empty is always admitted: the average only moves when
    something is served, so without that rule one stall could lock every
    later round out (`loadgen::shed_decision`). `admit_into_empty=False`
    switches the rule off, to show that lock-out. A shed row has
    start = done = arrival and shed = True. The default (`admit="none"`)
    admits everything; to replay a measured run, pass only its admitted rows.

    Arrivals are replayed as given: a round that the workload chained on an
    earlier round's completion keeps its recorded release time.

    Grouped dequeue (T4): pass one row per *group* (`group_jobs`), with
    `size` = the number of sub-queries in it and `service` = the group's
    service time. A row is then a job that holds one server for that time.
    Everything the policies count in sub-queries still is: `unserved` and
    the queue length of the admission rule are sums of sizes, and a finished
    job of n sub-queries feeds the moving average n samples of service ÷ n
    (as `loadgen::worker_loop_grouped` does). `size=None` is all ones.

    Event loop: `free` holds the instants at which the c servers become free.
    The next event is the next release, if it is no later than the next
    possible dequeue (a tie goes to the release), otherwise a dequeue at
    max(earliest free server, last release). The queue is a heap of rounds;
    serving from the top round can only lower its key, so it stays on top
    (the same argument as `SchedQueue::pop`).
    """
    if sched not in ("fifo", "round-srpt", "edf"):
        raise ValueError(f"unknown discipline {sched!r}")
    if admit not in ("none", "shed-round"):
        raise ValueError(f"unknown admission rule {admit!r}")
    if (sched == "edf" or admit != "none") and deadline_ns is None:
        raise ValueError("edf and shed-round need a deadline")
    arrival = np.asarray(arrival, dtype=np.float64)
    service = np.asarray(service, dtype=np.float64)
    group = np.asarray(group)
    n = len(arrival)
    order = np.argsort(arrival, kind="stable")
    a, g, s = arrival[order].tolist(), group[order].tolist(), service[order].tolist()
    z = [1] * n if size is None else np.asarray(size, dtype=np.int64)[order].tolist()
    # Release units: maximal runs of equal (arrival, round) in arrival order.
    bounds = [0] + [i for i in range(1, n) if a[i] != a[i - 1] or g[i] != g[i - 1]] + [n]
    start, done, shed = [0.0] * n, [0.0] * n, [False] * n
    free = [-math.inf] * c
    heap: list[list] = []  # [key, seq, next, end, release, unserved sub-queries]
    completions: list[tuple[float, float]] = []  # (done, service), for the moving average
    ewma, queued, now, u, n_units = float(ewma0), 0, -math.inf, 0, len(bounds) - 1
    pure = math.isinf(age_ns)

    def key(release: float, unserved: int, seq: int):
        if sched == "fifo":
            return seq
        if sched == "edf":
            return release + deadline_ns
        return (unserved, release) if pure else release + unserved * age_ns

    while u < n_units or heap:
        if u < n_units and (not heap or a[bounds[u]] <= max(free[0], now)):
            lo, hi = bounds[u], bounds[u + 1]
            now = a[lo]
            w = sum(z[lo:hi])
            if admit == "shed-round":
                while completions and completions[0][0] <= now:
                    _, x, reps = heapq.heappop(completions)
                    for _ in range(reps):
                        ewma = x if ewma == 0 else ewma + (x - ewma) / 8
                if (queued > 0 or not admit_into_empty) and (queued + w) * ewma / c > deadline_ns:
                    for i in range(lo, hi):
                        start[i] = done[i] = now
                        shed[i] = True
                    u += 1
                    continue
            heapq.heappush(heap, [key(now, w, u), u, lo, hi, now, w])
            queued += w
            u += 1
            continue
        t = max(free[0], now)
        top = heap[0]
        i = top[2]
        start[i], done[i] = t, t + s[i]
        heapq.heapreplace(free, done[i])
        if admit == "shed-round":
            heapq.heappush(completions, (done[i], s[i] / z[i], z[i]))
        queued -= z[i]
        top[5] -= z[i]
        if i + 1 == top[3]:
            heapq.heappop(heap)
        else:
            top[2] = i + 1
            top[0] = key(top[4], top[5], top[1])  # falls or stays: still the top
    out = [np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=bool)]
    out[0][order], out[1][order], out[2][order] = start, done, shed
    return tuple(out)


def simulate_queue_scope(arrival, service, rnd, c: int, g: int, group_service=None):
    """Ideal c-server FIFO queue with **cross-round grouped dequeue**
    (`load --group g --group-scope queue`): whenever a server is free and
    something is queued, it takes the next up to `g` released sub-queries in
    release order (ties keep input order), whatever their rounds, and holds
    them for one group service time; all of them complete together. It never
    waits for a sub-query that has not been released.

    `group_service(total, n, spans)` gives the group's service time from the
    sum of its members' service times, its size and whether it spans more
    than one round; the default is the sum (grouping without a saving).

    Returns (start, done, job) in the input order; `job` numbers the groups
    in the order they were served.
    """
    arrival = np.asarray(arrival, dtype=np.float64)
    order = np.argsort(arrival, kind="stable")
    a = arrival[order].tolist()
    s = np.asarray(service, dtype=np.float64)[order].tolist()
    r = np.asarray(rnd)[order].tolist()
    n = len(a)
    free = [-math.inf] * c
    start, done, job = [0.0] * n, [0.0] * n, [0] * n
    i = j_id = 0
    while i < n:
        t = max(free[0], a[i])
        j = i + 1
        while j < n and j - i < g and a[j] <= t:
            j += 1
        total = sum(s[i:j])
        spans = any(r[m] != r[i] for m in range(i + 1, j))
        d = t + (total if group_service is None else group_service(total, j - i, spans))
        heapq.heapreplace(free, d)
        for m in range(i, j):
            start[m], done[m], job[m] = t, d, j_id
        i, j_id = j, j_id + 1
    out = [np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=np.int64)]
    out[0][order], out[1][order], out[2][order] = start, done, job
    return tuple(out)


def balanced_take(w: int, pos: int, c: int, cap: int) -> int:
    """How many sub-queries a free worker takes from a round of `w` whose
    next unserved sub-query is at position `pos`, with `c` workers and groups
    of at most `cap`: the mirror of `loadgen::balanced_take`.

    The round is cut, by position, into min(c, w) consecutive parts of
    ceil(w / parts) or floor(w / parts) sub-queries, the larger ones first;
    the answer is the distance from `pos` to the end of its part. If the
    largest part would exceed `cap`, the round is cut into runs of `cap`
    instead (a fixed group size)."""
    if not 0 <= pos < w:
        raise ValueError(f"position {pos} is outside a round of {w}")
    if c < 1 or cap < 1:
        raise ValueError("need a worker and a group of at least one")
    parts = min(c, w)
    small, larger = divmod(w, parts)  # `larger` parts of small + 1, then the rest of `small`
    if small + (1 if larger else 0) > cap:
        return min(cap, w - pos)
    boundary = larger * (small + 1)
    if pos < boundary:
        end = (pos // (small + 1) + 1) * (small + 1)
    else:
        end = boundary + ((pos - boundary) // small + 1) * small
    return end - pos


def balanced_parts(w: int, c: int, cap: int) -> list[int]:
    """The groups a round of `w` is served in under the balanced split."""
    out, pos = [], 0
    while pos < w:
        out.append(balanced_take(w, pos, c, cap))
        pos += out[-1]
    return out


def simulate_balanced(arrival, service, rnd, c: int, cap: int = 4, group_service=None):
    """Ideal c-server FIFO queue with the **balanced split**
    (`load --group balanced`, cap `cap`): whenever a server is free and
    something is queued, it takes the head round's queued sub-queries up to
    the next boundary of that round's balanced partition (`balanced_take`)
    and holds them for one group service time; all of them complete
    together. It never waits for a sub-query that has not been released and
    never takes sub-queries of two rounds.

    A sub-query's round is `rnd`; its position is its rank among the rows of
    its round in the input order, and the round's width is their number
    (rows of one round must share an arrival time, as a burst does).
    `group_service(total, n)` gives the group's service time from the sum of
    its members' service times and its size; the default is the sum
    (grouping without a saving).

    Returns (start, done, job) in the input order; `job` numbers the groups
    in the order they were served.
    """
    arrival = np.asarray(arrival, dtype=np.float64)
    order = np.argsort(arrival, kind="stable")
    a = arrival[order].tolist()
    s = np.asarray(service, dtype=np.float64)[order].tolist()
    r = np.asarray(rnd)[order].tolist()
    n = len(a)
    width: dict = {}
    for x in r:
        width[x] = width.get(x, 0) + 1
    seen: dict = {}
    pos = [0] * n
    for i, x in enumerate(r):
        pos[i] = seen.get(x, 0)
        seen[x] = pos[i] + 1
    free = [-math.inf] * c
    start, done, job = [0.0] * n, [0.0] * n, [0] * n
    i = j_id = 0
    while i < n:
        t = max(free[0], a[i])
        take = balanced_take(width[r[i]], pos[i], c, cap)
        j = i + 1
        while j < n and j - i < take and r[j] == r[i] and a[j] <= t:
            j += 1
        total = sum(s[i:j])
        d = t + (total if group_service is None else group_service(total, j - i))
        heapq.heapreplace(free, d)
        for m in range(i, j):
            start[m], done[m], job[m] = t, d, j_id
        i, j_id = j, j_id + 1
    out = [np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64), np.empty(n, dtype=np.int64)]
    out[0][order], out[1][order], out[2][order] = start, done, job
    return tuple(out)


def group_jobs(df: pd.DataFrame) -> np.ndarray:
    """The job each row was served in: rows of one group (grouped dequeue,
    `group` > 1) get the same id, every other row its own. Ids are dense and
    numbered by first appearance, so `np.unique(job, return_index=True)`
    gives each job's first row in record order.

    A group is identified by what its members share and nothing else can:
    the run, the worker and the nanosecond of the dequeue."""
    n = len(df)
    size = df["group"].to_numpy() if "group" in df else np.ones(n, dtype=np.int64)
    grouped = size > 1
    key = np.arange(n, dtype=np.int64)
    if grouped.any():
        run = df["run"].to_numpy()[grouped] if "run" in df else np.zeros(int(grouped.sum()), dtype=np.int64)
        codes, _ = pd.MultiIndex.from_arrays(
            [run, df["worker"].to_numpy()[grouped], df["t_dequeue_ns"].to_numpy()[grouped]]).factorize()
        # The first row of each group stands for it.
        rows = np.flatnonzero(grouped)
        first = np.full(codes.max() + 1, n, dtype=np.int64)
        np.minimum.at(first, codes, rows)
        key[grouped] = first[codes]
    return pd.factorize(key)[0]


def policy_of(cfg: dict) -> dict:
    """The server policy named by a run's config (absent keys = the baseline)."""
    age = cfg.get("srpt_age_ms", SRPT_DEFAULT_AGE_NS / 1e6)
    deadline = cfg.get("deadline_ms")
    return {
        "sched": cfg.get("sched", "fifo"),
        "admit": cfg.get("admit", "none"),
        "age_ns": math.inf if age == "inf" else float(age) * 1e6,
        "deadline_ns": float(deadline) * 1e6 if deadline else None,
        "serve_late": bool(cfg.get("serve_late", False)),
    }


def policy_label(pol: dict) -> str:
    out = pol["sched"]
    if pol["sched"] == "round-srpt":
        out += " (pure)" if math.isinf(pol["age_ns"]) else f" (age {pol['age_ns'] / 1e6:g} ms)"
    if pol["admit"] != "none":
        out += f" + {pol['admit']}"
    return out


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


def time_blocks(t_ns, block_ns: float) -> list[np.ndarray]:
    """Group unit indices by the block of time their timestamp falls in.

    Returns one index array per non-empty block, in time order. Block edges
    are multiples of `block_ns` from the earliest timestamp."""
    t = np.asarray(t_ns, dtype=np.float64)
    if len(t) == 0:
        return []
    bid = np.floor((t - t.min()) / block_ns).astype(np.int64)
    order = np.argsort(bid, kind="stable")
    cuts = np.flatnonzero(np.diff(bid[order])) + 1
    return np.split(order, cuts)


def block_resample(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One block-bootstrap resample: draw as many blocks as there are, with
    replacement, and return the unit indices they contain (so the resample
    size varies a little when blocks differ in size, as it should: the number
    of rounds in a second is itself random)."""
    draw = rng.integers(0, len(blocks), len(blocks))
    return np.concatenate([blocks[i] for i in draw])


def block_bootstrap_ci(values, t_ns, stat, n_boot: int, rng: np.random.Generator, block_ns: float = 1e9,
                       level: float = 0.95):
    """Percentile-bootstrap interval for `stat(values)` when units close in
    time are dependent: resample blocks of time, not units.

    With i.i.d. units this agrees with `bootstrap_ci`; with a stall that makes
    a run of consecutive units slow it is wider, because a resample now
    contains the whole stall zero, one or several times instead of an almost
    constant share of it. Returns (point, lo, hi, replicates)."""
    values = np.asarray(values)
    blocks = time_blocks(t_ns, block_ns)
    reps = np.array([stat(values[block_resample(blocks, rng)]) for _ in range(n_boot)])
    lo, hi = np.percentile(reps, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
    return stat(values), lo, hi, reps


def pool_runs(runs: list[tuple[dict, pd.DataFrame]], gap_ns: int = 10_000_000_000) -> tuple[dict, pd.DataFrame]:
    """Concatenate several runs of one point (e.g. arrival seeds) into one
    trace: task numbers are made unique and each run is shifted to start
    `gap_ns` after the previous one ended, so that the simulation's queue is
    empty at every run boundary (each run is in effect simulated alone) and
    no 1-second bootstrap block contains rounds of two runs. A `run` column
    records where each row came from."""
    frames, t0, task0 = [], 0, 0
    time_cols = ["t_intended_ns", "t_enqueue_ns", "t_dequeue_ns", "t_done_ns"]
    for i, (_, df) in enumerate(runs):
        df = df.copy()
        df["run"] = i
        df["task"] += task0
        for col in time_cols:
            df[col] += t0
        task0 = int(df["task"].max()) + 1
        t0 = (int(df[time_cols].to_numpy().max()) // gap_ns + 2) * gap_ns
        frames.append(df)
    meta = json.loads(json.dumps(runs[0][0]))
    meta["pooled_runs"] = [m.get("name", "") for m, _ in runs]
    meta["pooled_seeds"] = [m["config"].get("seed") for m, _ in runs]
    meta["loadavg_before_runs"] = [m.get("loadavg_before", [None])[0] for m, _ in runs]
    meta["loadavg_after_runs"] = [m.get("loadavg_after", [None])[0] for m, _ in runs]
    if len(runs) > 1:
        meta["name"] = meta.get("name", "") + f"+{len(runs) - 1}"
    return meta, pd.concat(frames, ignore_index=True)


def concurrency_at_dequeue(t_dequeue, t_done) -> np.ndarray:
    """For each query, how many *other* queries were in service at the moment
    it was dequeued (0 … c−1)."""
    t_dequeue = np.asarray(t_dequeue)
    done_sorted = np.sort(np.asarray(t_done))
    deq_sorted = np.sort(t_dequeue)
    started = np.searchsorted(deq_sorted, t_dequeue, side="right")  # dequeued at or before, itself included
    finished = np.searchsorted(done_sorted, t_dequeue, side="right")  # already done
    return started - finished - 1


def attribute_tail(q: pd.DataFrame, c: int, frac: float = 0.001) -> dict:
    """Why were the slowest `frac` of sub-queries slow? (PLAN §4.3)

    response = wait + service. Service time is regressed on the work done
    (codes scanned), fitted by least squares on all measured queries:

        service ≈ a + b · codes_scanned         residual = service − fit

    The fit is what the work explains; the residual is everything else that
    happened while the query was on a worker (preemption, memory-bandwidth
    contention from the other workers, cache and page effects). For each tail
    query the excess of its response over the median response is split into

        wait     queue wait minus the median wait
        work     b · (codes − median codes): it scanned more than usual
        rerank   rerank time minus the median rerank time
        residual what is left of the service time

    and the query is classed by its largest part. "unexplained" is the
    residual class. Page faults are not recorded on macOS; a fault during the
    scan lands in the residual.

    With grouped dequeue the service time of a row is its group's, so the
    caller passes the group's totals in `codes_scanned` and `rerank_ns`
    (`analyze` does) and a `job` column; the fit is then "group service on
    group work", and the concurrency table counts a group as one occupant.
    """
    resp = q["response"].to_numpy(np.float64)
    wait = q["wait"].to_numpy(np.float64)
    service = q["service"].to_numpy(np.float64)
    codes = q["codes_scanned"].to_numpy(np.float64) if "codes_scanned" in q else np.zeros(len(q))
    rerank = q["rerank_ns"].to_numpy(np.float64) if "rerank_ns" in q else np.zeros(len(q))
    largest = q["largest_list"].to_numpy(np.float64) if "largest_list" in q else np.zeros(len(q))
    n = len(q)
    has_work = bool(codes.std() > 0)
    if has_work:
        b, a = np.polyfit(codes, service - rerank, 1)
        fit = a + b * codes
        ss_res = float(np.sum((service - rerank - fit) ** 2))
        ss_tot = float(np.sum((service - rerank - (service - rerank).mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else math.nan
    else:
        a, b, r2 = float(np.median(service - rerank)), 0.0, math.nan
        fit = np.full(n, a)
    resid = service - rerank - fit
    k = max(1, int(math.ceil(n * frac)))
    idx = np.argsort(resp)[-k:]
    med = {name: float(np.median(v)) for name, v in
           (("wait", wait), ("codes", codes), ("rerank", rerank), ("resid", resid), ("resp", resp), ("service", service))}
    parts = np.stack([
        wait[idx] - med["wait"],
        b * (codes[idx] - med["codes"]),
        rerank[idx] - med["rerank"],
        resid[idx] - med["resid"],
    ], axis=1)
    names = ["queue wait", "large work", "rerank", "unexplained (service residual)"]
    cls = parts.argmax(axis=1)
    excess = resp[idx] - med["resp"]
    if "job" in q and q["job"].duplicated().any():
        # Grouped dequeue: a group is one occupant of a worker, not several.
        first = ~q["job"].duplicated().to_numpy()
        per_job = pd.Series(concurrency_at_dequeue(q["t_dequeue_ns"].to_numpy()[first], q["t_done_ns"].to_numpy()[first]),
                            index=q["job"].to_numpy()[first])
        conc = per_job.reindex(q["job"].to_numpy()).to_numpy()
    else:
        conc = concurrency_at_dequeue(q["t_dequeue_ns"].to_numpy(), q["t_done_ns"].to_numpy())
    by_conc = []
    for level in range(c):
        m = conc == level
        if m.sum() >= 20:
            by_conc.append({"others_in_service": level, "n": int(m.sum()), "service_p50": float(pct(service[m], 50)),
                            "service_mean": float(service[m].mean()), "service_p99": float(pct(service[m], 99))})
    # How far the slowest services are from their fit: the interference tail.
    k_s = max(1, int(math.ceil(n * 0.01)))
    return {
        "frac": frac, "n_tail": int(k), "n": int(n),
        "threshold_ns": float(resp[idx].min()), "tail_mean_response_ns": float(resp[idx].mean()),
        "median_response_ns": med["resp"],
        "fit": {"intercept_ns": float(a), "ns_per_code": float(b), "r2": float(r2), "has_work": has_work,
                "codes_p50": med["codes"], "codes_p99": float(pct(codes, 99)), "codes_max": float(codes.max())},
        "classes": [
            {"cause": nm, "count": int((cls == i).sum()), "share": float((cls == i).mean()),
             "mean_part_of_excess": float(np.mean(parts[:, i] / np.maximum(excess, 1.0)))}
            for i, nm in enumerate(names)
        ],
        "tail_means_ns": {"wait": float(wait[idx].mean()), "service": float(service[idx].mean()),
                          "rerank": float(rerank[idx].mean()), "residual": float(resid[idx].mean()),
                          "codes": float(codes[idx].mean()), "largest_list": float(largest[idx].mean())},
        "all_means_ns": {"wait": float(wait.mean()), "service": float(service.mean()), "rerank": float(rerank.mean()),
                         "codes": float(codes.mean()), "largest_list": float(largest.mean())},
        "service_residual_ns": {"p50": float(pct(resid, 50)), "p99": float(pct(resid, 99)),
                                "p99_9": float(pct(resid, 99.9)), "max": float(resid.max()),
                                "std": float(resid.std()),
                                "slowest_1pct_service_mean_residual": float(resid[np.argsort(service)[-k_s:]].mean())},
        "service_by_concurrency": by_conc,
    }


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


def analyze(meta: dict, df: pd.DataFrame, n_boot: int = 1000, seed: int = 0, bootstrap: str = "block",
            block_secs: float = 1.0, slo_ms: tuple[float, ...] = SLO_MS, tail_frac: float = 0.001) -> dict:
    """Compute every reported number for one run (or a pooled set of runs,
    see `pool_runs`). The returned dict has a private `_reps` entry (bootstrap
    replicates) used by the A/A comparison.

    `bootstrap` is "block" (resample `block_secs`-second blocks of time; the
    default) or "iid" (resample rounds and tasks independently)."""
    if bootstrap not in ("block", "iid"):
        raise ValueError("bootstrap must be 'block' or 'iid'")
    cfg = meta["config"]
    c, mode = int(cfg["workers"]), cfg["mode"]
    rng = np.random.default_rng(seed)

    pol = policy_of(cfg)
    deadline_ns = pol["deadline_ns"]

    df = df.copy()
    df["wait"] = df["t_dequeue_ns"] - df["t_intended_ns"]
    df["service"] = df["t_done_ns"] - df["t_dequeue_ns"]
    df["response"] = df["t_done_ns"] - df["t_intended_ns"]
    if "shed" not in df:
        df["shed"] = 0  # records written before T1
    if "run" not in df:
        df["run"] = 0
    if "group" not in df:
        df["group"] = 1  # records written before T4: one sub-query per dequeue
    if "group_list_loads" not in df:
        df["group_list_loads"] = df["lists_probed"] if "lists_probed" in df else 0
    # Grouped dequeue: `service` of a row is its group's. `job` names the group.
    df["job"] = group_jobs(df)
    df["gsize"] = np.maximum(df["group"].to_numpy(), 1)

    # Simulate on the full trace (warm-up included: its backlog is real).
    # Pooled runs are separated by an idle gap, so one pass simulates each alone.
    # Shed rounds are left out: they were never queued and have no service time.
    # One job per recorded group (per sub-query when ungrouped): it holds one
    # server for the group's service time and its members finish together.
    adm = (df["shed"] == 0).to_numpy()
    t_int = df["t_intended_ns"].to_numpy()[adm]
    _, j_first, j_of, j_size = np.unique(df["job"].to_numpy()[adm], return_index=True, return_inverse=True, return_counts=True)
    j_svc = df["service"].to_numpy()[adm][j_first]
    # A job can start once its last member is released. Members of a
    # one-round group share one release; a cross-round group (`--group-scope
    # queue`) has several.
    j_arr = np.full(len(j_first), -np.inf)
    np.maximum.at(j_arr, j_of, t_int)
    if pol["sched"] == "fifo":
        _, j_done = simulate_fifo(j_arr, j_svc, c)
    else:
        rid = df["task"].to_numpy()[adm] * (int(df["round_idx"].max()) + 1) + df["round_idx"].to_numpy()[adm]
        _, j_done, _ = simulate_policy(j_arr, j_svc, rid[j_first], c, pol["sched"], pol["age_ns"], deadline_ns, size=j_size)
    df["sim_response"] = 0.0
    df.loc[adm, "sim_response"] = j_done[j_of] - t_int

    # A round is dropped if any member is warm-up; a task if any round is.
    rounds_all = aggregate_rounds(df)
    tasks_all = aggregate_tasks(rounds_all)
    keep_round = rounds_all.loc[rounds_all["warmup"] == 0, ["task", "round_idx"]]
    q = df.merge(keep_round, on=["task", "round_idx"])
    # Offered rounds (the bootstrap units), in (task, round) order …
    q_all, starts_all, _ = _round_layout(q)
    n_offered = len(starts_all)
    r_shed = q_all["shed"].to_numpy()[starts_all] == 1
    n_shed = int(r_shed.sum())
    r_release = np.minimum.reduceat(q_all["t_intended_ns"].to_numpy(dtype=np.float64), starts_all)
    span_all = q_all.groupby("run")["t_intended_ns"].agg(["min", "max"])
    span_s = float((span_all["max"] - span_all["min"]).sum()) / 1e9
    # … and the admitted ones, which are the only ones with a latency.
    # `adm_of[i]` is offered round i's position among the admitted (−1: shed).
    q, starts, lens = _round_layout(q_all[q_all["shed"] == 0])
    n_rounds = len(starts)
    adm_of = np.where(r_shed, -1, np.cumsum(~r_shed) - 1)
    has_policy_rows = pol["admit"] != "none" or n_shed > 0
    if n_rounds < 2:
        sys.exit("fewer than 2 measured (admitted) rounds: nothing to analyse (shorter --warmup-secs?)")

    resp = q["response"].to_numpy(dtype=np.float64)
    sim = q["sim_response"].to_numpy(dtype=np.float64)
    r_meas = np.maximum.reduceat(resp, starts)
    r_sim = np.maximum.reduceat(sim, starts)
    tasks = tasks_all[tasks_all["warmup"] == 0]
    t_lat = tasks["latency"].to_numpy(dtype=np.float64)
    block_ns = block_secs * 1e9
    r_blocks = time_blocks(r_release, block_ns) if bootstrap == "block" else []
    t_blocks = time_blocks(tasks["first_release"].to_numpy(), block_ns) if bootstrap == "block" else []

    def round_stats(pick: np.ndarray | None) -> dict[str, float]:
        """All round-resampled statistics for one (re)sample of *offered*
        rounds. Latencies are of the admitted rounds among them."""
        if pick is None:
            qr, rm, rs, offered = resp, r_meas, r_sim, n_offered
        else:
            offered = len(pick)
            pick = adm_of[pick]
            pick = pick[pick >= 0]
            if len(pick) == 0:  # a resample in which every round was shed
                qr = rm = rs = np.array([math.nan])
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
        for ms in slo_ms:
            out[f"slo_{ms:g}ms"] = float(np.mean(rm <= ms * 1e6))
        admitted = int(np.sum(~np.isnan(rm)))
        if has_policy_rows:
            out["shed_rate"] = 1.0 - admitted / offered
        if deadline_ns is not None:
            ok = int(np.sum(rm <= deadline_ns))
            out["deadline_ok_offered"] = ok / offered
            out["deadline_ok_admitted"] = ok / admitted if admitted else math.nan
            # Rounds within the deadline per second. The time span of a block
            # resample is the original one (same number of blocks), so the
            # resampled rate is the offered rate times the share that made it.
            out["goodput_rps"] = ok / offered * (n_offered / span_s) if span_s > 0 else math.nan
        return out

    point = round_stats(None)
    reps: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        pick = block_resample(r_blocks, rng) if bootstrap == "block" else rng.integers(0, n_offered, n_offered)
        for k, v in round_stats(pick).items():
            reps[k].append(v)

    task_stat = lambda x: pct(x, TASK_PCTS)  # noqa: E731
    if len(t_lat) >= 2:
        if bootstrap == "block":
            tp, _, _, treps = block_bootstrap_ci(t_lat, tasks["first_release"].to_numpy(), task_stat, n_boot, rng, block_ns)
        else:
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
    gsize = q["gsize"].to_numpy(dtype=np.float64)
    busy = service / gsize  # a group's service time, counted once over its members
    served = (q["dropped"].to_numpy() == 0)
    n_groups = float((1.0 / gsize[served]).sum())
    list_scans = float(q["lists_probed"].to_numpy()[served].sum()) if "lists_probed" in q else 0.0
    list_loads = float((q["group_list_loads"].to_numpy()[served] / gsize[served]).sum())
    is_grouped = bool((gsize > 1).any())
    g_cfg = int(cfg.get("group", 1))
    # Groups of two or more served members, and those whose members come from
    # more than one round (possible only with `--group-scope queue`).
    multi = q[served & (gsize > 1)]
    if len(multi):
        # One number per round; a job spans rounds when its members' differ.
        rid_of = multi["task"].to_numpy() * (int(q["round_idx"].max()) + 1) + multi["round_idx"].to_numpy()
        span = pd.Series(rid_of).groupby(multi["job"].to_numpy()).agg(["min", "max"])
        n_multi, n_cross = int(len(span)), int((span["min"] != span["max"]).sum())
    else:
        n_multi = n_cross = 0
    q_attr = q
    if is_grouped:
        # Tail attribution regresses service on work: give it the group's work.
        q_attr = q.copy()
        by_job = q.groupby("job")
        for col in ("codes_scanned", "rerank_ns"):
            if col in q:
                q_attr[col] = by_job[col].transform("sum")
        if "largest_list" in q:
            q_attr["largest_list"] = by_job["largest_list"].transform("max")
    wait = q["wait"].to_numpy(dtype=np.float64)
    lag = (q["t_enqueue_ns"] - q["t_intended_ns"]).to_numpy(dtype=np.float64)
    widths = np.unique(lens)

    # Per-run values of the headline percentiles (the spread across arrival seeds).
    per_run = []
    run_of_round = q["run"].to_numpy()[starts]
    run_of_query = q["run"].to_numpy()
    for r in np.unique(run_of_round):
        rm, qm = r_meas[run_of_round == r], resp[run_of_query == r]
        row = {"run": int(r), "n_rounds": int(len(rm))}
        for p_, v in zip(ROUND_PCTS, pct(rm, ROUND_PCTS)):
            row[f"round_p{p_:g}"] = float(v)
        for p_, v in zip(QUERY_PCTS, pct(qm, QUERY_PCTS)):
            row[f"query_p{p_:g}"] = float(v)
        row["service_p50"] = float(pct(service[run_of_query == r], 50))
        if has_policy_rows:
            in_run = q_all["run"].to_numpy()[starts_all] == r
            row["n_rounds_offered"] = int(in_run.sum())
            row["shed_rate"] = float(r_shed[in_run].mean())
        if deadline_ns is not None:
            row["deadline_ok_offered"] = float(np.sum(rm <= deadline_ns) / max(1, row.get("n_rounds_offered", len(rm))))
        per_run.append(row)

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
        "loadavg_before": meta.get("loadavg_before"),
        "loadavg_before_runs": meta.get("loadavg_before_runs"),
        "loadavg_after_runs": meta.get("loadavg_after_runs"),
        "pooled_runs": meta.get("pooled_runs"),
        "pooled_seeds": meta.get("pooled_seeds"),
        "seed": cfg.get("seed"),
        "bootstrap": bootstrap,
        "block_secs": block_secs if bootstrap == "block" else None,
        "n_blocks": len(r_blocks) if bootstrap == "block" else None,
        "slo_ms": [float(x) for x in slo_ms],
        "per_run": per_run,
        # Round latency by width (admitted rounds): a discipline that favours
        # narrow rounds moves these apart while the pooled percentiles hide it.
        "by_width": [
            {"width": int(w), "n_rounds": int((lens == w).sum()),
             **{f"round_p{p_:g}": float(v) for p_, v in zip(ROUND_PCTS, pct(r_meas[lens == w], ROUND_PCTS))},
             **{f"sim_round_p{p_:g}": float(v) for p_, v in zip(ROUND_PCTS, pct(r_sim[lens == w], ROUND_PCTS))}}
            for w in widths
        ],
        "tail_attribution": attribute_tail(q_attr, c, tail_frac),
        # Grouped dequeue (T4). `group` is the configured g; the rest is what
        # the run realised over its served sub-queries.
        "grouping": {
            "group": g_cfg, "grouped": is_grouped, "n_groups": int(round(n_groups)),
            "mean_group_size": float(served.sum() / n_groups) if n_groups > 0 else None,
            "list_scans": list_scans, "list_loads": list_loads,
            "shared_scan_fraction": float(1.0 - list_loads / list_scans) if list_scans > 0 else None,
            "service_per_query_mean_ns": float(busy.mean()), "service_per_query_p50_ns": float(pct(busy, 50)),
            "group_scope": cfg.get("group_scope", "round"), "n_multi_member_groups": n_multi,
            "n_cross_round_groups": n_cross,
            "cross_round_group_fraction": float(n_cross / n_multi) if n_multi else 0.0,
        },
        "policy": {**pol, "age_ns": None if math.isinf(pol["age_ns"]) else pol["age_ns"], "label": policy_label(pol)},
        "n_queries": int(len(q)),
        "n_rounds": int(n_rounds),
        "n_rounds_offered": int(n_offered),
        "n_rounds_shed": n_shed,
        "offered_rounds_per_sec": float(n_offered / span_s) if span_s > 0 else None,
        "n_tasks": int(len(tasks)),
        "widths": [int(w) for w in widths],
        "measured_qps": float(len(q) / span_s) if span_s > 0 else None,
        # Share of worker time spent serving: what "rho" turned out to be. It
        # differs from the nominal rho when service time under this load is not
        # the service time of the closed-loop saturation run.
        "utilisation": float(busy.sum() / (c * span_s * 1e9)) if span_s > 0 else None,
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
        # No round of width w can beat ceil(w/c) back-to-back service times;
        # served in groups of g, ceil(ceil(w/g)/c) group service times (the
        # median is then over groups' times, the short last group included).
        # With `--group balanced` the cap is `group` and the parts are
        # balanced_parts(w, c, cap): one wave of groups when they fit.
        med = float(pct(service, 50))
        split = cfg.get("group_split", "fixed")

        def waves(w: int) -> int:
            n = len(balanced_parts(int(w), c, g_cfg)) if split == "balanced" else math.ceil(w / g_cfg)
            return math.ceil(n / c)

        res["burst_floor"] = [
            {
                "width": int(w),
                "group": g_cfg,
                "group_split": split,
                "ceil_w_over_c": waves(w),
                "floor_ns": waves(w) * med,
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


def _boot_label(res: dict) -> str:
    if res.get("bootstrap") == "block":
        return f"block bootstrap over time, {res['block_secs']:g} s blocks, {res['n_blocks']} blocks"
    return "bootstrap over rounds/tasks, i.i.d."


def render_attribution(res: dict) -> list[str]:
    t = res.get("tail_attribution")
    if not t:
        return []
    f, tm, am, sr = t["fit"], t["tail_means_ns"], t["all_means_ns"], t["service_residual_ns"]
    lines = [
        "",
        f"**Tail attribution**: the slowest {t['frac'] * 100:g}% of sub-queries ({t['n_tail']} of {t['n']}, "
        f"response ≥ {_ms(t['threshold_ns'])} ms; median response {_ms(t['median_response_ns'])} ms).",
        "",
        "| cause (largest part of the excess over the median) | queries | share | mean part of the excess |",
        "|---|---:|---:|---:|",
    ]
    for c_ in t["classes"]:
        lines.append(f"| {c_['cause']} | {c_['count']} | {c_['share'] * 100:.1f}% | {c_['mean_part_of_excess'] * 100:.1f}% |")
    lines += [
        "",
        f"- tail means: wait {_ms(tm['wait'])} ms, service {_ms(tm['service'])} ms (rerank {_ms(tm['rerank'])}), "
        f"codes scanned {tm['codes']:.0f}; all queries: wait {_ms(am['wait'])} ms, service {_ms(am['service'])} ms, "
        f"codes {am['codes']:.0f}",
    ]
    if f["has_work"]:
        lines.append(
            f"- service − rerank ≈ {f['intercept_ns'] / 1e3:.0f} µs + {f['ns_per_code']:.3f} ns × codes scanned "
            f"(R² = {f['r2']:.3f}; codes p50 {f['codes_p50']:.0f}, p99 {f['codes_p99']:.0f})"
        )
    lines.append(
        f"- service residual (interference; page faults are not recorded on macOS): p50 {_ms(sr['p50'])}, "
        f"p99 {_ms(sr['p99'])}, max {_ms(sr['max'])} ms; the slowest 1% of services are on average "
        f"{_ms(sr['slowest_1pct_service_mean_residual'])} ms above their fit"
    )
    if t["service_by_concurrency"]:
        lines.append("- service p50 by number of other workers busy at dequeue: " + ", ".join(
            f"{r['others_in_service']} → {_ms(r['service_p50'])} ms (n = {r['n']})" for r in t["service_by_concurrency"]))
    return lines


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
        f"ρ = {rho} (offered {res['offered_qps']:.0f} QPS, saturation {sat} QPS, measured {res['measured_qps']:.0f} QPS, "
        f"worker utilisation {res['utilisation']:.2f})",
        f"- {res['n_queries']} sub-queries, {res['n_rounds']} rounds, {res['n_tasks']} tasks after warm-up; "
        f"git `{res['git']}`; machine load average {load}",
        f"- service: mean {_ms(comp['service_mean'])}, p50 {_ms(comp['service_p50'])}, p99 {_ms(comp['service_p99'])}, "
        f"p99.9 {_ms(comp['service_p99_9'])} ms; wait: p50 {_ms(comp['wait_p50'])}, p99 {_ms(comp['wait_p99'])} ms; "
        f"generator lag: p50 {_ms(comp['generator_lag_p50'])}, p99 {_ms(comp['generator_lag_p99'])}, "
        f"max {_ms(comp['generator_lag_max'])} ms",
    ]
    gr = res.get("grouping") or {}
    if gr.get("grouped") or gr.get("group", 1) > 1:
        lines.append(
            f"- **grouped dequeue, g = {gr['group']}**: {gr['n_groups']} groups, mean group size {gr['mean_group_size']:.2f}; "
            f"shared-scan fraction realised {gr['shared_scan_fraction']:.3f} "
            f"({gr['list_loads']:.0f} list loads for {gr['list_scans']:.0f} list scans); the service times above are per "
            f"group, per sub-query: mean {_ms(gr['service_per_query_mean_ns'])}, p50 {_ms(gr['service_per_query_p50_ns'])} ms. "
            "Members of a group complete together (no streaming); the simulation serves the recorded groups.")
        if gr.get("group_scope", "round") != "round" or gr.get("n_cross_round_groups"):
            lines.append(
                f"- **group scope: {gr.get('group_scope')}** (groups may hold sub-queries of several rounds): "
                f"{gr['n_cross_round_groups']} of {gr['n_multi_member_groups']} multi-member groups "
                f"({100 * gr['cross_round_group_fraction']:.0f}%) span more than one round. Round latency is each "
                "member's own round's; a simulated group starts no earlier than its last member's release.")
    lines += [
        "",
        f"| metric | value (ms) | 95% CI ({_boot_label(res)}, B = {res['n_boot']}) |",
        "|---|---:|---|",
    ]
    for kind, pcts in (("query", QUERY_PCTS), ("round", ROUND_PCTS), ("task", TASK_PCTS)):
        for p in pcts:
            k = f"{kind}_p{p:g}"
            if k in m:
                lines.append(f"| {LABELS[kind]} p{p:g} | {_ms(m[k]['value'])} | {_ms(m[k]['ci_lo'])} – {_ms(m[k]['ci_hi'])} |")
    pol = res.get("policy") or {}
    if "shed_rate" in m or "goodput_rps" in m:
        lines += ["", f"| policy: {pol.get('label', 'fifo')} | value | 95% CI |", "|---|---:|---|"]
        if "shed_rate" in m:
            x = m["shed_rate"]
            lines.append(f"| **shed rate** ({res['n_rounds_shed']} of {res['n_rounds_offered']} offered rounds; the latencies "
                         f"above are of the admitted ones) | {x['value'] * 100:.2f}% | {x['ci_lo'] * 100:.2f} – {x['ci_hi'] * 100:.2f}% |")
        if "goodput_rps" in m:
            d = pol["deadline_ns"] / 1e6
            for k, label, scale, unit in (
                ("goodput_rps", f"goodput: rounds completed within {d:g} ms, per second "
                                f"(offered {res['offered_rounds_per_sec']:.1f}/s)", 1.0, ""),
                ("deadline_ok_offered", f"share of offered rounds within {d:g} ms", 100.0, "%"),
                ("deadline_ok_admitted", f"share of admitted rounds within {d:g} ms", 100.0, "%"),
            ):
                x = m[k]
                lines.append(f"| {label} | {x['value'] * scale:.2f}{unit} | {x['ci_lo'] * scale:.2f} – {x['ci_hi'] * scale:.2f}{unit} |")
    lines += ["", "| SLO: rounds within | attainment | 95% CI |", "|---|---:|---|"]
    for ms in res.get("slo_ms", SLO_MS):
        s = m[f"slo_{ms:g}ms"]
        lines.append(f"| {ms:g} ms | {s['value'] * 100:.2f}% | {s['ci_lo'] * 100:.2f} – {s['ci_hi'] * 100:.2f}% |")
    lines += [
        "",
        f"| round latency | measured (ms) | simulated ideal {res['workers']}-server {res.get('policy', {}).get('sched', 'fifo')} queue (ms) | measured ÷ simulated | 95% CI |",
        "|---|---:|---:|---:|---|",
    ]
    for p in ROUND_PCTS:
        r, s, x = m[f"round_p{p:g}"], m[f"sim_round_p{p:g}"], m[f"ratio_round_p{p:g}"]
        lines.append(f"| p{p:g} | {_ms(r['value'])} | {_ms(s['value'])} | {x['value']:.2f} | {x['ci_lo']:.2f} – {x['ci_hi']:.2f} |")
    lines.append("")
    if res["mode"] == "burst":
        for f in res["burst_floor"]:
            what = ("⌈w/c⌉" if f.get("group", 1) == 1
                    else f"⌈parts/c⌉ (balanced split, cap {f['group']}, group service)" if f.get("group_split") == "balanced"
                    else f"⌈⌈w/g⌉/c⌉ (g = {f['group']}, group service)")
            lines.append(
                f"- burst floor, w = {f['width']}: {what} = {f['ceil_w_over_c']} service times "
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
    if res.get("per_run") and len(res["per_run"]) > 1:
        pr = res["per_run"]
        spread = lambda k: f"{_ms(min(r[k] for r in pr))}–{_ms(max(r[k] for r in pr))}"  # noqa: E731
        lines.append(f"- {len(pr)} pooled runs (seeds {res.get('pooled_seeds')}); per-run range: query p99 {spread('query_p99')}, "
                     f"round p50 {spread('round_p50')}, p95 {spread('round_p95')}, p99 {spread('round_p99')} ms")
    lines += render_attribution(res)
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
        (f"round latency, ideal {(res.get('policy') or {}).get('sched', 'fifo')} simulation", res["_curves"]["sim_round"], "#00b894", "--"),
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
    ap.add_argument("--pool", type=Path, nargs="*", default=[],
                    help="more runs of the same point (other arrival seeds) to pool with RUN")
    ap.add_argument("--aa-pool", type=Path, nargs="*", default=[], help="likewise for the --aa side")
    ap.add_argument("--bootstrap", choices=("block", "iid"), default="block",
                    help="block: resample blocks of time (default); iid: resample rounds independently")
    ap.add_argument("--block-secs", type=float, default=1.0, help="block length for --bootstrap block [1.0]")
    ap.add_argument("--slo-ms", default=",".join(str(x) for x in SLO_MS),
                    help="round-latency SLOs in ms, comma-separated [2,5,10,25]")
    ap.add_argument("--tail-frac", type=float, default=0.001, help="tail attribution: slowest share of queries [0.001]")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples [1000]")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed [0]")
    ap.add_argument("--json-out", type=Path, help="where to write the JSON summary")
    ap.add_argument("--plot", type=Path, help="write a CCDF PNG here")
    args = ap.parse_args(argv)

    slo = tuple(float(x) for x in args.slo_ms.split(","))
    kw = dict(bootstrap=args.bootstrap, block_secs=args.block_secs, slo_ms=slo, tail_frac=args.tail_frac)
    meta, df = load_run(args.run, args.csv)
    if args.pool:
        meta, df = pool_runs([(meta, df)] + [load_run(p) for p in args.pool])
    res = analyze(meta, df, args.boot, args.seed, **kw)
    print(render_markdown(res))
    out = public(res)

    if args.aa:
        meta_b, df_b = load_run(args.aa, args.aa_csv)
        if args.aa_pool:
            meta_b, df_b = pool_runs([(meta_b, df_b)] + [load_run(p) for p in args.aa_pool])
        res_b = analyze(meta_b, df_b, args.boot, args.seed + 1, **kw)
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
