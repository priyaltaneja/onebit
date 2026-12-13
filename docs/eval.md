# The load harness (E1): how latency under load is measured

This explains `src/engine.rs`, `src/loadgen.rs`, `src/bin/load.rs` and `scripts/analyze_load.py`: what they do, why each choice was made, and how to run them. PLAN.md §4 is the spec.

The one-line version: **tasks arrive on a precomputed schedule, latency is measured from the scheduled time, rounds are scored by their slowest sub-query, and every number comes with a simulated baseline, a confidence interval and a noise floor.**

## 1. What is being measured

An agent task is a sequence of **rounds**. A round is `w` searches issued together; the agent cannot continue until all `w` have answered. So:

- **round latency** = the slowest of its `w` sub-queries;
- **task latency** = the sum of its round latencies plus the think times between rounds.

That is why the tail matters. If a round has 8 sub-queries and each independently has a 1% chance of being slow, the round is slow with probability 1 − 0.99⁸ ≈ 7.7%. The single-query p99 has become roughly the round's p92.

Three times are recorded per sub-query, all in nanoseconds from the start of the run:

| Timestamp | Meaning |
|---|---|
| `t_intended` | when the schedule said the query should enter the system |
| `t_dequeue` | when a worker took it off the queue |
| `t_done` | when the worker finished it |

From these: **wait** = dequeue − intended, **service** = done − dequeue, **response** = done − intended. Response is what a client experiences. (`t_enqueue`, when the generator actually pushed it, is also kept; enqueue − intended is the generator's own lateness.)

## 2. Open loop, closed loop, and coordinated omission

A **closed-loop** benchmark sends a query, waits for the answer, then sends the next. `bench.rs` works this way, and it is the right tool for measuring *service time*. It is the wrong tool for latency under load, for one reason:

> When the server stalls, a closed-loop client stops sending. The requests that *would have arrived* during the stall are never issued, so they are never measured.

Suppose the server freezes for 50 ms while requests are meant to arrive every 0.5 ms. In reality about 100 users waited between 0 and 50 ms. The closed-loop client records one 50 ms sample and 99 fast ones that it sent after the stall ended. The load generator and the server have *coordinated* to *omit* the bad samples. Gil Tene named this coordinated omission; `wrk2` was written to fix it.

The fix has two parts, and the harness does both:

1. **Open loop.** Arrival times are fixed before the run starts and do not depend on how the server is doing.
2. **Measure from the intended time.** Latency is `t_done − t_intended`, not `t_done − (time the generator got around to sending)`. If the generator itself is late, that lateness counts as latency.

The unit test `a_server_stall_shows_up_in_the_latency_of_queries_scheduled_during_it` (in `loadgen.rs`) checks this directly. A null engine stalls one call for 50 ms on a single worker. The test finds the ~100 queries scheduled inside the stall and asserts that their response times contain the wait (the worst is at least 25 ms), while their *service* times, which is what a coordinated-omission-prone measurement would report, stay ordinary.

## 3. The semi-open task model

Fully open arrivals are wrong for agents in one respect: an agent cannot issue round 2 before round 1 has answered. So the model is **semi-open**:

- **Tasks** arrive as a Poisson process (open: independent of the server). Poisson means the gaps between arrivals are independent exponentials; it is the standard model for many independent users.
- **Within a task** the loop is closed. Round `r+1` is released at `completion(round r) + think`, where completion is the largest `t_done` in round `r`.

For the first round of a task, `t_intended` is the Poisson arrival time. For a later round it is the release time just defined. In both cases it is a time the *workload* determines, never the generator. If the dispatcher is slow to notice a completed round, that delay lands in the next round's wait.

Think times are presampled from the seed (`--think-ms`, `--think-dist fixed|exp`), or read per round from the tasks file (`think_ms`, §8), which is how DeepResearchGym's recorded gaps are replayed.

**Load is set as ρ.** `--saturate` runs the workers closed-loop, back to back, and reports the maximum throughput. `--rho 0.5` then offers half of that, in sub-queries per second. Tasks arrive at that rate divided by the mean number of sub-queries per task.

## 4. Burst versus dispersed

The same tasks can hit a node in two ways (`--mode`):

**Burst.** The whole round lands on this node. All `w` sub-queries are enqueued at the same instant with the same intended time. With `c` workers and `w > c`, the sub-queries must queue behind each other, so even on an idle node:

> round latency ≥ ⌈w / c⌉ × service time

At `w = 8`, `c = 3` that floor is 3 service times. This models a single-node deployment, or one shard that receives every sub-query.

**Dispersed.** The round's sub-queries go to different nodes, so this node sees no bursts. It receives one Poisson stream of single sub-queries at the same total rate. In the implementation, all sub-queries are laid out, one Poisson arrival time is drawn per sub-query, and a seeded random permutation assigns times to sub-queries. Each sub-query is measured from its own arrival. Rounds are **reassembled afterwards** in the analysis: round latency is the largest response among the round's members, wherever in the run they landed. There is no feedback in this mode, so task latency is the sum of reassembled round latencies and think times.

Dispersed mode is the setting in which the textbook order-statistics rule holds. If the `w` responses are independent draws from the query latency distribution F, then P(max ≤ x) = F(x)^w, so:

> round quantile q = query quantile q^(1/w)

For w = 8, the round p95 is the query p99.36, and the round p99 is the query p99.87.

## 5. Why a simulation instead of the closed form

In burst mode the `w` responses of a round are **not** independent. They share one queue at one instant: the eighth sub-query waits behind the first seven. The q^(1/w) rule assumes independence and would be badly wrong here, so the analysis does not print it for burst runs. It prints the ⌈w/c⌉ floor instead.

What replaces it is a **trace-driven simulation**. The script takes the run's own intended arrival times and its own recorded per-query service times, and pushes them through an ideal `c`-server first-come-first-served queue. The simulator is a few lines: keep the time each server next becomes free in a min-heap; each job starts at `max(its arrival, earliest free time)`.

The ideal queue has no wake-up cost, no lock, and a generator that is never late. Therefore:

- **measured ÷ simulated ≈ 1** means queueing explains the round latency. To reduce it you must cut service time or its variance.
- **measured ÷ simulated > 1** means something beyond ideal queueing: worker wake-up latency, generator lag, lock contention, or the OS descheduling a thread while work was queued.

One subtlety: the simulation reuses the *recorded* service times. If interference made a query slow while it was being served, that slowness is in both numerator and denominator. The ratio isolates overhead *between* services, not inflation *of* them. The null engine covers the second kind: its service time should be exactly 100 µs, so any excess in its recorded service times is machine noise.

The simulator is tested against queueing theory in `scripts/test_analyze_load.py`: it reproduces the mean wait of M/M/1 (ρ/(μ−λ)), M/D/1 (ρ/(2μ(1−ρ)), exactly half of M/M/1 because constant service removes half the variability), and M/M/3 (Erlang C) to within a few percent on 600k-job traces.

## 6. Bootstrap confidence intervals: blocks of time, never single queries

A percentile from one run is an estimate. The bootstrap gives it an interval without assuming a distribution: resample the data with replacement many times (1,000 by default), recompute the percentile each time, and report the middle 95% of those values. What matters is the *unit* that is resampled, because the bootstrap treats units as independent.

**Not the query.** Sub-queries of one round share a burst and a queue state; they are strongly correlated. Treating 80,000 correlated sub-queries as 80,000 independent samples would make every interval far too narrow. A round's sub-queries always travel together (a cluster bootstrap), and task metrics resample tasks.

**Not the round either: the default unit is a block of time** (`--bootstrap block`, E3). Rounds that are released close together wait in the same backlog, and one stall of the machine makes every round of that moment slow. So rounds are not independent of their neighbours. The block bootstrap cuts the run into 1-second blocks of round release time (`--block-secs`), draws whole blocks with replacement (as many as the run has), and takes every round of each drawn block. Dependence inside a second stays inside the unit; a 30 ms stall is resampled as one event instead of as its ~hundred victims. Task metrics do the same with the task's first release. The number of rounds in a resample varies a little, as it should: how many rounds a second holds is itself random.

- `--bootstrap iid` is the older scheme (rounds drawn independently), kept for comparison. On independent data the two agree (tested: interval widths within 25%). On a synthetic trace with stalls, where a few random seconds make 60% of their units 50× slower, the i.i.d. interval for the share of slow units is more than 3× too narrow and covers the truth in under 60% of trials; the block interval covers it in over 80% (`test_block_bootstrap_is_wider_and_better_calibrated_under_stalls`). On the E3 runs the block interval of round p95 is 2 to 6× wider than the i.i.d. one for single-round tasks and 11 to 16× wider for DRG sessions, whose rounds chain on each other (README, E3).
- **How long a block?** It must be longer than the dependence (queue busy periods and stalls: tens of milliseconds here, up to a few hundred at ρ = 0.9) and short enough to leave many blocks. One second gives 70 to 300 blocks per pooled E3 point (and only 12 for the 12-second null runs, whose block intervals are rough). A run shorter than about 20 blocks cannot support a block interval; the report prints the block count.
- The same resample feeds the measured and simulated percentiles, which is how the measured ÷ simulated ratio gets its own interval.

**What the interval still does not cover.** It captures sampling error *within* the runs given to it. It knows nothing about the machine being in a different state on another day. That is what pooling several runs and the A/A check are for.

### Pooling the runs of one point (arrival seeds)

PLAN §4.4 asks for ≥ 5 arrival seeds per key point. `analyze_load.py RUN --pool RUN2 RUN3 …` (and `scripts/e3_report.py`) analyse them as one point: `pool_runs` renumbers the tasks and shifts each run to start well after the previous one ended, so the simulation's queue is empty at every boundary (each run is in effect simulated alone) and no bootstrap block contains rounds of two runs. The report gives the pooled percentiles, their block-bootstrap intervals, and the per-run range of each percentile, which is the direct view of seed-to-seed (and minute-to-minute) variation.

## 7. The A/A noise floor

Run the identical configuration twice and compare (`--aa`). The true difference is zero, so whatever difference appears is noise: thermal state, background processes, scheduler luck. The rule from PLAN §4.4: **no claimed improvement may be smaller than the A/A spread.**

The script reports, for each percentile, B − A with a bootstrap interval on the difference (block bootstrap by default), and whether that interval excludes zero. On a quiet machine it should not. If it does, between-run variation is larger than within-run sampling error, the intervals alone are too optimistic, and comparisons need several interleaved runs per configuration. `--aa-pool` pools further runs into the B side, so a whole multi-seed point can be compared with its repetition.

Two runs count as an A/A pair when their `config_hash` matches. Pass `--sat-qps` to both so they offer exactly the same rate (otherwise each measures its own saturation and the rates differ slightly).

## 7a. What else the analysis reports (E3)

- **SLO attainment** is the share of rounds within a bound. The bounds are a flag (`--slo-ms 2,5,10,25,50,100`), because they only mean something relative to the service time: at 3.5 ms per query and w = 8 on three workers no round can finish under 10 ms. **Goodput at 99% attainment** is computed across the runs of a load sweep (`scripts/e3_report.py`): the largest tested offered load at which at least 99% of rounds meet the bound.
- **Utilisation** is the share of worker time spent serving (Σ service ÷ (c × span)). It is what ρ turned out to be. The nominal ρ is a fraction of the *closed-loop* saturation throughput; if queries are served faster at partial load than at saturation (they are on the M5: 2.4 to 4.5 ms depending on load against 5.2 ms closed-loop, see the README), utilisation is below the nominal ρ.
- **Tail attribution** (`attribute_tail`, PLAN §4.3). For the slowest 0.1% of sub-queries (`--tail-frac`): response = wait + service; service minus rerank time is regressed on codes scanned by least squares over all measured queries; the fit is what the work explains and the residual is everything else that happened while the query was on a worker (preemption, contention, cache and page effects). The excess of each tail query's response over the median response is split into queue wait, large work (slope × codes above the median), rerank, and service residual, and the query is classed by the largest part. "Unexplained" is the residual class. **Page faults are not recorded on macOS** (the `getrusage` per-thread counter PLAN names is Linux-only), so a fault during the scan lands in the residual. The report also gives the residual's own p99 and maximum, and the median service time by the number of other workers busy at dequeue (0 … c − 1), a direct view of interference between workers.
- **Query p99.9** is still computed, but it is not a claim on the Mac (PLAN §4.4).

`scripts/e3_runs.py` is the E3 measurement plan as code (phases `null`, `sat`, `grid`, `aa`, `dispersed`, `drg`; interleaved order; resumable), and `scripts/e3_report.py` pools, analyses, attaches quality from the offline `bench index --out-ids` runs of the same configuration, and writes `results/e3/report.md` and the plots.

## 7b. Server policies (T1): queue discipline and admission control

The server model in `src/loadgen.rs` has two policy knobs. Both live in the harness, not in the engine: they decide *which* queued sub-query a free worker takes and *whether* a round is queued at all.

**New `load` flags**

| Flag | Meaning |
|---|---|
| `--sched fifo` | Default. Sub-queries in enqueue order: the E1/E3 baseline, same code path and same `config_hash` as before. |
| `--sched round-srpt` | A free worker takes the next sub-query of the round with the **fewest unserved sub-queries** (ties: the round released first). Adapted from Rein's Shortest Bottleneck First (below). |
| `--srpt-age-ms A` or `inf` | Ageing step of `round-srpt`, default 10. The priority is `release + unserved × A`, smallest first. `inf` is pure SRPT; 0 is release order. |
| `--sched edf` | Earliest round deadline first: `release + --deadline-ms`. Needs `--deadline-ms`. |
| `--admit shed-round` | At a round's release, reject the whole round if the queue is not empty and `lag + (queued + w) × EWMA(service) ÷ c > --deadline-ms`. Burst mode only. |
| `--service-est-ms S` | The service estimate before the first completion. Default: the mean of the in-process saturation run, or none (admit until a query has been served) with `--sat-qps`. |
| `--serve-late` | With `--deadline-ms`: do not drop sub-queries dequeued past the deadline. The deadline then only orders (EDF) and admits (shed-round), so quality does not depend on load. Without it, the E1 behaviour stays: late sub-queries are dropped and count as zero. |

The CSV gains a last column `shed` (1 for every sub-query of a rejected round; such rows have `t_dequeue = t_done = t_enqueue`, the instant of the "busy" answer). The summary's `run` object gains `rounds`, `shed_rounds`, `shed_records`, `service_init_us`, `service_ewma_end_us`. Policy keys (`sched`, `srpt_age_ms`, `admit`, `service_est_ms`, `serve_late`) enter `config`, and so the hash, only when they differ from the baseline.

**Rein, adapted.** Rein (Reda et al., EuroSys'17) schedules multiget requests in a key-value store. A multiget is done when its slowest operation is done, and that is decided by its *bottleneck*: the server on which it has the most work queued. Shortest Bottleneck First serves the multigets with the smallest bottleneck first, and gives the slack of their non-bottleneck operations to other requests. A round here is a multiget, with two simplifications. The whole round is on one node, so its bottleneck is this queue. And a sub-query costs about the same whatever it is (E3: work varies ~7% at a fixed nprobe on fixed-size lists), so the size of the bottleneck is just the *count* of the round's sub-queries not yet handed to a worker. That gives "fewest unserved first". There is no slack to hand out on a single node.

**What FIFO already does.** A burst is enqueued under one lock, so a FIFO queue serves a round's sub-queries consecutively. It never interleaves two rounds. When every round has the same width, FIFO, round-srpt (any ageing) and edf serve in exactly the same order: a round in service has fewer unserved sub-queries than any round behind it, and equal relative deadlines mean release order. This is tested on random interleavings in Rust (`uniform_width_makes_all_three_disciplines_identical`) and in the simulator, and the replay of all 16 E3 points gives identical completion times to the nanosecond (`results/t1/whatif.md` §1). The disciplines differ only when widths are mixed, which is why `scripts/t1_runs.py` adds mixed-width cells (the w = 4 and w = 8 rounds of one source, alternating).

**No starvation.** Pure SRPT can keep a wide round waiting behind an endless stream of narrow ones. With the aged key `release + unserved × A`, a round X released at `t` with `r` unserved sub-queries has key ≤ `t + r·A`, and the key only falls. A round released after `t + (r − 1)·A` has key > `t + r·A` for as long as anything of it is queued, so it never passes X. Only rounds released in a window of `(r − 1)·A` after X can; that is a finite amount of work. Test: `aged_srpt_cannot_starve_a_wide_round` (pure SRPT starves X for the whole stream; aged, exactly the rounds inside the window pass).

**Data structure.** FIFO is the same ring buffer of record indices as before. The other two use a binary min-heap with one entry per *queued round* (key, arrival sequence, the range of its unserved records), reserved for every round of the plan before the clock starts. A dequeue reads the root and advances its range; the root's key can only fall (SRPT) or stay (EDF), so it is still the root and nothing moves: O(1). Only the dequeue that empties a round, and a round's enqueue, cost O(log R) for R queued rounds. Per sub-query that is O(1 + log R ÷ w) amortised under a lock held for tens of nanoseconds, against milliseconds of service. One bucket per unserved-count would be O(1) for pure SRPT but cannot hold an aged key or a deadline; a tree map allocates. The run reports the heap's capacity before and after (`queue_capacity_before_after`); the tests assert they are equal.

**Admission control.** The estimate is everything ahead of the round plus the round itself, shared among the workers, at the recent service time:

```text
estimate = (queued sub-queries + w) × EWMA(service) ÷ c        shed if queued > 0 and lag + estimate > deadline
```

- The EWMA has weight 1/8 and is updated at every completed service (only when admission is on, so the baseline path is untouched). It follows the load-dependent service time E3 measured.
- **The empty-queue exception is a liveness rule.** The average only moves when something is served. Replaying E3's traces without the exception, a stall inflated the average past `deadline × c ÷ w` and the rule then shed every remaining round: 11 of the 32 (point, deadline) rows shed more than 99% of their rounds (`results/t1/whatif.md` §2; `simulate_policy(..., admit_into_empty=False)` reproduces it). A round that finds the queue empty is always admitted, and its `w` services pull the average back.
- The estimate is a fluid one. It ignores the residual of the queries already on workers and the rounding of the last wave of `c`, so an admitted round can be up to two service times late even with exact service times. It assumes FIFO order.
- A shed round is rejected **whole and at once**: no worker time is spent on it, the agent has its answer at the decision instant and could retry elsewhere. The task's next round is released one think time later.
- The decision is a pure function of (queued, w, EWMA, c, lag, deadline), taken under the queue lock: `loadgen::shed_decision`.

**What the analysis reports** (`scripts/analyze_load.py`, from the run's config):

- **Shed rate** = shed rounds ÷ offered rounds, with a block-bootstrap interval, printed next to the latencies. Latency percentiles are over admitted rounds only.
- With a deadline: **goodput** = rounds completed within the deadline per second, and the share of offered and of admitted rounds within it.
- **The simulation replays the run's own discipline** (`simulate_policy`: fifo, round-srpt with the run's ageing, edf), so measured ÷ simulated keeps its meaning. Admission decisions are taken as recorded: a shed round has no service time to replay. `simulate_policy` can also *decide* admissions (`admit="shed-round"`), which is how the predictions in `results/t1/whatif.md` were made.
- Round latency by width (`by_width`), since a discipline that favours narrow rounds moves the widths apart while the pooled percentiles hardly change.

**Quality with shedding** is reported twice (`scripts/t1_report.py`): over the served sub-queries (the shed rounds are assumed retried elsewhere), and with every sub-query of a shed round counted as recall 0 (PLAN §4.3's partial-result rule).

### Running T1

```sh
cargo test --release --lib loadgen          # 26 tests: dequeue orders, no starvation, shedding, capacities
uv run scripts/test_analyze_load.py         # 28 tests: the policy simulator by hand, shed accounting

# Predictions from E3's recorded traces (no timing; runs anywhere)
uv run scripts/t1_report.py whatif          # results/t1/whatif.md

# The measurement. Must be on AC power, Low Power Mode off; the driver refuses
# otherwise and re-executes itself under `caffeinate -dims`. Lid open, nothing
# else running (it waits for stray bench / load processes).
cargo build --release
uv run scripts/t1_runs.py sat               # 3 × 10 s closed loop at nprobe 220, k' 2000, c = 3  -> results/t1/saturation.json
uv run scripts/t1_runs.py calib             # FIFO, rho 0.5, 2,100 rounds per cell, seed 101      -> results/t1/deadlines.json (D = 2x, 4x round p50)
uv run scripts/t1_runs.py grid              # 5 seeds x rho {0.5, 0.7, 0.8, 0.9} x 6 cells x policies, 2,100 rounds each; resumable
uv run scripts/t1_report.py analyze         # pools the seeds per point: results/t1/points/*.json
uv run scripts/t1_report.py tables          # results/t1/report.md (the README's T1 tables)

uv run scripts/t1_runs.py list              # prints every `load` command of the grid without running it
```

The grid, innermost loop first, so that the policies being compared run back to back inside each seed:

| Loop | Values |
|---|---|
| policy | `fifo`; `fifo` again with the same seed (the A/A pair, on trecrag w = 8, bcp w = 8, trecrag mixed); `round-srpt`; `edf` (D = 4×, `--serve-late`); `shed-round` at D = 2× and D = 4× (`--serve-late`; not on the mixed cells) |
| cell | trecrag, bcp × w = 4, 8, mixed 4 + 8 (tasks cycled, one round per task) |
| ρ | 0.5, 0.7, 0.8, 0.9 of the frozen saturation QPS, so every policy of a point is offered the same rate |
| seed | 1 … 5 |

That is 580 runs of 2,100 measured rounds: 29 per (seed, ρ). The grid was timed on the EPYC in P2 ([p2.md](results/p2.md#t1-timed-scheduling-and-admission-control)). One `load` command of the grid looks like this (`SAT`, `S`, `D` come from the two frozen files):

```sh
target/release/load --engine coded --index data/index/msmarco_n2200_s1.2_b6 --no-verify \
    --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json \
    --nprobe 220 --kprime 2000 --workers 3 --mode burst --tasks-file data/workloads/subq/trecrag.w8.tasks.jsonl \
    --rho 0.8 --sat-qps SAT --tasks N --warmup-secs 1 --seed 1 \
    --admit shed-round --deadline-ms D --serve-late --service-est-ms S \
    --out results/t1/runs/subq-trecrag_w8_r0.8_shed2__s1.json --csv results/raw/t1/subq-trecrag_w8_r0.8_shed2__s1.csv
# fifo: no policy flags.   round-srpt: --sched round-srpt.   edf: --sched edf --deadline-ms D4 --serve-late
```

The offline quality run that the report reads (recall@50 of the same index and parameters; not a latency run):

```sh
target/release/bench index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json \
    --truth data/msmarco/gt/subq.d256.top100.ivecs --truth-scores data/msmarco/gt/subq.d256.top100.fvecs \
    --nprobe 220 --kprime 2000 --out-ids results/raw/t1/quality/subq.p220.k2000.ivecs
```

**How a gain is judged.** Paired by seed: `policy(seed) ÷ fifo(seed) − 1` for round p95 and p99, against the same quantity for the A/A copy of the cell and load. A change counts only if the median of its per-seed deltas is larger than the largest A/A per-seed delta and at least 4 of 5 seeds agree in sign (`t1_report.py`, column "verdict").

`uv run scripts/t1_runs.py smoke` runs one seed of two cells at 300 rounds through the same code path, into `results/t1/smoke/` (not kept in the repository). With `ONEBIT_ALLOW_DIRTY_MACHINE=1` it runs on battery; it records the machine state and its report is headed "NOT A RESULT".

## 7c. Burst-batched scan under load (T4): grouped dequeue

T4's kernel (`docs/engine/batch.md`) answers several queries with one pass over the lists they share. It only helps if a worker *holds* several queries of one round at the same moment. This section is the harness side: how a worker gets them, what is recorded, and what the timed grids compare: the design, the tests, the prediction made before any timed run, and the commands. The grids were timed on the EPYC in P2 ([p2.md](results/p2.md#t4-timed-the-balanced-split)); there the batched engine runs the block-outer nest, since x86 has no interleaved one ([batch.md](engine/batch.md)). Two follow-ups are at the end of the section: **cross-round groups** (`--group-scope queue`, built, in the grid) and a **shared tier-2 rerank** (profiled, not built).

### Design

A free worker takes the next sub-query under the queue discipline **plus up to g − 1 more sub-queries of the same round that are already in the queue**, in one critical section, and answers them with one engine call.

- **No waiting window.** The group is whatever of that round is queued at the instant of the dequeue. A worker never holds a sub-query back for a companion. With burst arrival a round's `w` sub-queries are enqueued under one lock, so its groups are its records cut into consecutive runs of `g` (the last one shorter), at any load. A test asserts exactly that pattern on every round of a run, and another that sub-queries arriving alone are served alone, before the next one is due.
- **One round per group, and only the round the discipline picked.** `SchedQueue::pop_group`: under FIFO, the run of records at the head that belong to the first one's round; under round-SRPT / EDF, the unserved range of the heap's root. So grouping composes with T1: SRPT still decides *which* round, and its key still counts unserved sub-queries (a group of `n` lowers it by `n`). Admission control is untouched (it decides before anything is queued); its service-time average stays per sub-query, a group of `n` contributing `n` samples of `service ÷ n`.
- **Timestamps.** Every member of a group gets the same `t_dequeue` (the pop) and the same `t_done` (the instant the group returns). The second is a **known pessimism**: a server that streamed results would answer the first member of a group earlier. It cannot flatter the batched arm. Round latency is unchanged in definition: the latest `t_done` of the round minus its release.
- **Service time.** `t_done − t_dequeue` of a grouped row is the *group's* service time. A member's `scan_ns` is its attributed share of the shared scan (by codes scored), not a measurement. The record therefore carries the group's size and its list loads, so that nothing downstream counts a group's time `n` times.
- **`g = 1` is the old code path.** `loadgen::run` enters the grouped worker only when `g > 1`; without `--group` the worker loop, the records and the config hash are those of every run before T4 (`the_grouped_worker_with_groups_of_one_is_the_plain_worker` runs both loops on one schedule and compares everything that is not a clock reading).
- **Burst mode only.** Dispersed sub-queries arrive one at a time; `--group` with `--mode dispersed` is refused.
- **No allocation in the timed path.** Each worker owns its group buffers (record indices, query references, work records, result counts), sized for `g` before the clock starts, and the batched engine's `RoundScratch` is sized for rounds of `g`. The run reports `group_buffers_grew`; the driver aborts on it. `tests/zero_alloc.rs` runs the grouped path (pop a group, refill the query references, answer) under a counting allocator: zero calls for both engines, g ∈ {1, 2, 4, 8}, all three disciplines.
- **The engine call.** `Engine::search_round_counted` is `search_round` plus two things the harness needs and `search_round` does not return: the number of results *per query*, and the group's `GroupWork { list_scans, list_loads }`. The default is the default `search_round` (a loop over `search`, nothing shared); `BatchedEngine` overrides both.
- **ρ means the same for every arm.** Saturation (`--saturate`, and what `--rho` measures first) is always closed-loop over single queries. `scripts/t4_runs.py` measures it once for the coded engine and passes the same `--rho --sat-qps` to every arm, so a batched arm sees the same absolute rate and, with the same seed, the same arrival schedule. It then runs at a lower utilisation of its own capacity: that is the effect, not a confound.

### Flags and outputs

| Flag | Meaning |
|---|---|
| `--engine batched` | `BatchedEngine`: the coded pipeline with the shared scan. Same flags as `coded` (`--index` or `--data`, `--nprobe` / `--eps`, `--kprime`), same results bit for bit. It shares a scan only among sub-queries handed to it together, i.e. with `--group`. |
| `--max-union-lists N` | Batched engine: cap on the distinct lists of one shared scan (default none). |
| `--group G` | Grouped dequeue, default 1 (off). Works with any engine: `--engine coded --group 4` is the control that groups without sharing. |
| `--group balanced` | The **balanced split**: the group is sized from the round at the dequeue. A round of w is cut into min(c, w) near-equal consecutive parts, largest first (c = 3: 2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8), and a free worker takes the picked round's queued sub-queries up to the next part boundary. `--group-cap G` (default 4) caps a group. Never waits; round scope only. See "The balanced split" below. |
| `--group-scope round\|queue` | With `--group`. `round` (default): a group is sub-queries of one round, as above. `queue`: the next G queued sub-queries of **any** round, in the discipline's order (see "Cross-round groups" below). A separately labelled variant; never waits either. Refused without `--group` > 1. |

- **CSV**: two last columns. `group` = sub-queries answered together with this one, itself included (1 without `--group`, 0 for a shed row). `group_list_loads` = lists that group loaded, the same on each member (the row's own `lists_probed` when ungrouped). Rows of one group share `worker`, `t_dequeue_ns`, `t_done_ns`.
- **Summary** (`run`): `group`, `groups`, `mean_group_size`, `shared_scan_fraction`, `group_buffers_grew`. `utilisation` counts a group's time once.
- **Summary** (`run`), cross-round: `group_scope`, `cross_round_groups` (groups whose members come from more than one round; 0 unless the scope is `queue`).
- **Summary** (`run`), balanced: `group_split` (`fixed` or `balanced`); `group` is then the cap.
- **Config**: `group` enters `config`, and so the hash, only when it is above 1; `group_scope` only when it is `queue`; `group_split` only when it is `balanced` (with `group` = the cap). A run without the flags hashes as before T4, and a `--group G` run as before the scope existed. The batched engine's description names `max_w` (= `--group`) and `max_union_lists`.

### What the analysis does with grouped records

`scripts/analyze_load.py`:

- **Round latency, query response, the bootstrap**: unchanged.
- **Groups** are recovered from the rows (`group_jobs`: same run, worker and dequeue nanosecond, among rows with `group > 1`).
- **The simulation serves groups**: one job per recorded group, holding one of the `c` ideal servers for the group's recorded service time, all members done together (`simulate_policy(..., size=)`; SRPT's key and the admission rule still count sub-queries). Because the groups of a burst do not depend on timing, the recorded groups are the ones an ideal queue would form, and measured ÷ simulated keeps its meaning. A grouped ideal trace gives ratio 1; the same trace read as ungrouped rows gives 0.8 or less and a "utilisation" above 1.5, which is the mistake the two columns prevent (test).
- **Per run**: mean group size; **shared-scan fraction realised** = 1 − Σ group list loads ÷ Σ lists probed (0 for `g = 1` and for an engine that shares nothing); service per sub-query (group time ÷ size) next to the group service time.
- Utilisation counts a group once. The burst floor becomes ⌈⌈w/g⌉/c⌉ group service times. The tail attribution regresses group service on group work, and counts a group as one occupant of a worker.
- **Cross-round groups** (`group_scope = queue`): round latency still uses **each member's own round**. The simulated job of a group becomes available at its **last** member's release (for a one-round group that is the round's release, so nothing changes there) and each member's simulated response is the job's completion minus its own release. These groups depend on timing, so the simulation is an ideal queue *handed the recorded groups*; `simulate_queue_scope` is the ideal queue that forms its own (used by the prediction and the tests). The analysis adds `group_scope` and the share of multi-member groups that span rounds.

### Expected effect (a prediction, not a measurement)

Two inputs, both provisional (battery):

1. **Service saved per group**, one thread, nprobe 220 (`uv run scripts/t4_report.py savings`: roundbench on the load test's rounds cut into the groups a worker is handed). Real rounds: 5 to 6% for a group of 2, 9 to 11% for 4, 14.5 to 14.8% for a whole round of 8 (the roundbench table's 13 to 14%, re-measured). Shuffled controls: 3%, 6%, 9 to 10%. The shared-scan fractions are 0.24, 0.46 and 0.63 for real groups of 2, 4 and 8 (`results/t4/group_savings.json`).
2. **E3's recorded FIFO traces** (nprobe 256, five seeds, ≈ 10.6k rounds per point), replayed through the ideal 3-server queue once as recorded and once with grouped service: each round in runs of `g`, one job per group lasting the sum of its members' recorded service times × (1 − saving), members done together (`uv run scripts/t4_report.py whatif`, `results/t4/whatif.md`). This is the T1 what-if method with the service scaled by the measured factor *and* the serialisation that the saving costs.

Predicted change of round latency against the unbatched replay, real rounds: the median of the ten per-seed changes (two sources × five seeds), with the range of the p95 changes in brackets.

| w | g | ρ 0.5: Δp50 / Δp95 / Δp99 | ρ 0.7 | ρ 0.8 | ρ 0.9 |
|---:|---:|---|---|---|---|
| 4 | 2 | −1% / +17% (+3 to +21) / +1% | +10% / −2% (−26 to +7) / −6% | +12% / −10% (−53 to −4) / −16% | +5% / −14% (−48 to −9) / −18% |
| 4 | 4 | +78% / +33% (+22 to +42) / +20% | +67% / +11% (−46 to +22) / −3% | +50% / −5% (−63 to +4) / −17% | +22% / −17% (−76 to −8) / −26% |
| 8 | 2 | +23% / −3% (−5 to −1) / −2% | +16% / −6% (−27 to 0) / −9% | −2% / −8% (−35 to −7) / −12% | −8% / −16% (−33 to −11) / −16% |
| 8 | 4 | +23% / +14% (+10 to +18) / 0% | +23% / −6% (−39 to +21) / −11% | +13% / −11% (−59 to −5) / −20% | +5% / −25% (−57 to −13) / −27% |
| 8 | 8 | +121% / +35% (+29 to +52) / +21% | +104% / +8% (−32 to +46) / −6% | +65% / −3% (−58 to +8) / −16% | +34% / −23% (−64 to −11) / −29% |

How to read it:

- **Batching lowers work, not latency, and pays only where the queue is the latency.** With c = 3 an idle server answers a round of 8 in ⌈8/3⌉ = 3 single services. One worker holding all 8 needs 8 × (1 − 0.145) ≈ 6.8 of them; two groups of 4 need 4 × 0.9 = 3.6. So the *median* round gets slower at every load for g ≥ 4 (+5 to +23% for g = 4 at w = 8, +34 to +121% for g = 8), and at ρ = 0.5 so does the tail (p95 +14% and +35%).
- **At ρ ≥ 0.8 the tail is predicted to fall**: round p95 −11% (ρ 0.8) and −25% (ρ 0.9), p99 −20% and −27%, for g = 4 at w = 8. g = 8 gets about the same p99 at ρ 0.9 (−29%) for a much worse median. g = 2 is the cautious choice at w = 8: p95 −3% at ρ 0.5 and −8 to −16% at ρ ≥ 0.8, for a median that is 23% slower at ρ 0.5 and no slower at ρ ≥ 0.8.
- **Predicted best fixed g at w = 8: 4**, i.e. about ⌈w/c⌉ rounded up to the kernel's four-query pass. A load-aware rule (take a group only when no worker is idle) would avoid the low-load penalty; it is not built.
- **The shuffled control gains about half as much** (w = 8, g = 4, ρ 0.9: p95 −13%, p99 −16%), in proportion to its smaller saving, as PLAN §5 was corrected to expect.
- **The price and the bound.** Grouping without a saving (the `coded-g4` control arm) is predicted to *raise* p95 at w = 8: by 28 to 31% at ρ 0.5, falling to 9 to 10% at ρ 0.9. If the saving of a whole round cost no serialisation at all (not buildable: the saving exists only inside a group), p95 would fall 29 to 44% and p99 30 to 46% at ρ 0.7 to 0.9. Near saturation the queue amplifies a 14.5% saving about three-fold, which is also why the seed-to-seed range of every predicted gain is wide.
- **What the replay cannot credit**: the saving was measured on one thread and is larger with all cores scanning (15.8% against 13.6% at w = 8, four threads); a shorter queue also shortens single services (E3: service p50 grows ~1.5× from ρ 0.3 to 0.9); E3 ran at nprobe 256, the grid at 220. All three point the same way, so the timed result may be larger than this. The timed fixed-group grid is in [p2.md](results/p2.md#t4-timed-fixed-group-sizes) (on x86, with the block-outer nest).

### Tests

```sh
cargo test --release --lib loadgen          # 47 tests; the T4 ones (the cross-round ones are listed in batch.md §11):
#   a_group_of_one_is_pop_under_every_discipline              pop_group(1) == pop, random interleavings, mixed widths
#   a_group_is_one_round_and_only_what_is_queued              never mixes rounds, takes from the picked round, never waits
#   grouped_runs_never_mix_rounds_and_take_all_that_is_queued whole runs, 3 group sizes x 4 disciplines + shedding; capacities unchanged
#   a_grouped_worker_never_waits_for_a_companion              chained lone sub-queries: each served alone, before the next is due (no wall-clock assertion)
#   the balanced split (batch.md §13): the_balanced_parts_are_min_c_w_in_number_sum_to_w_and_differ_by_at_most_one,
#     balanced_dequeues_hand_out_the_parts_of_each_round_under_every_discipline,
#     on_an_idle_server_every_worker_takes_a_group_of_a_fresh_round, the_balanced_split_leaves_single_sub_queries_alone
#   grouped_and_batched_runs_return_the_results_of_the_plain_coded_run   ids per query under load, small deterministic index
#   the_grouped_worker_with_groups_of_one_is_the_plain_worker same records as the plain worker
#   grouped_dequeue_refuses_dispersed_mode, csv_carries_the_group_columns
cargo test --release --test zero_alloc      # 25 tests; the_grouped_dequeue_path_allocates_nothing, the_balanced_dequeue_path_allocates_nothing
cargo test --release --test cli             # load --engine batched --group 3 against --engine coded, row for row
uv run scripts/test_analyze_load.py         # 41 tests (balanced: parts, simulator by hand, = FIFO over the parts, the E3 replay
                                            #   is never worse on any cell median, the acceptance rule, the grid's arms); grouped simulator by hand, group_jobs, grouped trace -> ratio 1,
                                            #   ungrouped records unchanged by the new columns; cross-round: the queue-scope
                                            #   simulator by hand, ideal cross-round trace -> ratio 1 with each member's own
                                            #   round, a job never starts before its last member's release
```

### Running T4

```sh
# Predictions (no load run). `savings` times roundbench, so it goes through the machine guard.
uv run scripts/t4_report.py savings         # results/t4/group_savings.json
uv run scripts/t4_report.py savings-cross   # results/t4/group_savings_cross.json (two whole rounds per group; its own file)
uv run scripts/t4_report.py whatif          # results/t4/whatif.md
uv run scripts/t4_report.py rerank-profile  # results/t4/rerank_profile.md (the shared-rerank profile; `--report-only` re-renders)

# The measurement. AC power, Low Power Mode off; the driver refuses otherwise and
# re-executes itself under `caffeinate -dims`. Lid open, nothing else running.
cargo build --release
uv run scripts/t4_runs.py sat               # coded engine, 3 x 10 s closed loop at nprobe 220, k' 2000, c = 3 -> results/t4/saturation.json
uv run scripts/t4_runs.py grid              # 640 runs of 2,100 measured rounds; resumable
uv run scripts/t4_report.py analyze         # pools the seeds per point: results/t4/points/*.json
uv run scripts/t4_report.py tables          # results/t4/report.md

uv run scripts/t4_runs.py list              # every run of the grid, without running it
uv run scripts/t4_runs.py eta               # how long the grids will take at the frozen saturation
```

On the Linux server, `scripts/cloud/run_all.sh` runs the T1 grid, the T4 balanced and fixed-group grids and the T2 A/B in order, each with its report ([scripts/cloud/README.md](../scripts/cloud/README.md)).

The grid, innermost loop first, so that the arms being compared run back to back inside each seed (their order is rotated from seed to seed):

| Loop | Values |
|---|---|
| arm | every cell: `coded` (g = 1, baseline), `batched-g4`. The w = 4 cells also: `batched-g8-queue` (cross-round). The two key cells also: `coded` again with the same seed (the A/A pair), `coded-g4` (grouped dequeue without sharing), `batched-g2`, `batched-g8`, `batched-g4-queue` and `batched-g16-queue` (cross-round) |
| cell | trecrag, bcp × w = 4, 8 × real, shuffled (8 cells; key cells: trecrag and bcp, real, w = 8) |
| ρ | 0.5, 0.7, 0.8, 0.9 of the frozen saturation QPS **of the coded engine**: every arm of a point is offered the same rate |
| seed | 1 … 5 |

That is 32 runs per (seed, ρ), 640 in all, ≥ 10,500 rounds per point: the same count and the same time as before the cross-round arms, because the round-scope sizes 2 and 8 moved from every cell to the key cells (the prediction says 4 is the size to test everywhere). One command of the grid (`SAT` from the frozen file):

```sh
target/release/load --engine batched --group 4 --index data/index/msmarco_n2200_s1.2_b6 --no-verify \
    --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json \
    --nprobe 220 --kprime 2000 --workers 3 --mode burst --tasks-file data/workloads/subq/trecrag.w8.tasks.jsonl \
    --rho 0.8 --sat-qps SAT --tasks N --warmup-secs 1 --seed 1 \
    --out results/t4/runs/subq-trecrag_real_w8_r0.8_batched-g4__s1.json --csv results/raw/t4/subq-trecrag_real_w8_r0.8_batched-g4__s1.csv
# coded: --engine coded, no --group.   coded-g4: --engine coded --group 4.   shuffled: data/workloads/shuffled/subq-trecrag.w8.tasks.jsonl
# batched-g8-queue: --engine batched --group 8 --group-scope queue   (likewise -g4-queue, -g16-queue)
```

**How a gain is judged**: as in T1. Paired by seed, `arm(seed) ÷ coded(seed) − 1` for round p95 and p99, against the same quantity for the A/A copy; a change counts only if the median of its per-seed deltas exceeds the largest A/A per-seed delta and at least 4 of 5 seeds agree in sign. Every row carries the realised group size, the shared-scan fraction, worker time per sub-query, utilisation, measured ÷ simulated, and recall@50 of the sub-queries it served (the same for every arm: the results are identical by construction, and nothing is dropped or shed).

**Time.** `uv run scripts/t4_runs.py eta`: a run lasts 2,100 rounds × w ÷ (ρ × saturation) plus about 3 s (640 runs: 240 at w = 4, 400 at w = 8).

**Smoke run.** `ONEBIT_ALLOW_DIRTY_MACHINE=1 uv run scripts/t4_runs.py smoke`, then `t4_report.py analyze --smoke` and `tables --smoke`: one seed, 300 rounds, three cells, ρ 0.5 and 0.9, into `results/t4/smoke/` (report headed NOT A RESULT; smoke outputs are not kept in the repository).

**A cold page cache poisons the saturation** (found in a smoke run on the M5). Every run maps the index with `--no-verify`, which reads nothing. That smoke run measured a "saturation" of 79 QPS (38 ms per query: page-ins from disk) where the warm figure was 1,934; ρ is a fraction of that number, so every run of that session would have been at 4% of the intended load. `t4_runs.py` and `t2_runs.py` now read the index and query files before `sat` and before the grid, and `t4_runs.py` refuses to freeze a saturation whose three passes differ by more than 15%. `scripts/cloud/run_all.sh` does the same read before T1's `sat`, whose median of three passes otherwise absorbs one cold pass but not two.

### The balanced split (`--group balanced`): the fix for the fixed group size

Design, the argument that it cannot idle a worker, exactness, allocation and tests are in docs/engine/batch.md §13; this is the harness view. **Timed in P2: acceptance PASS, 120 of 120 checks** ([p2.md](results/p2.md#t4-timed-the-balanced-split)).

- **The problem.** The replay above says a fixed `g` makes the median round slower at every load and the tail worse at low load: it leaves workers idle (g = w), or uses two of three (g = 4 at w = 8), or makes one worker's share longer than a FIFO wave.
- **The rule.** `loadgen::balanced_take(w, pos, c, cap)`: a round of `w` is cut, by position, into `min(c, w)` consecutive parts whose sizes differ by at most one, largest first; a free worker takes the picked round's queued sub-queries up to the next part boundary (`SchedQueue::pop_group_by`, the size read from the head record under the dequeue's lock, for the FIFO ring and the heap disciplines alike). With c = 3: 2 + 1 + 1 for w = 4, 3 + 3 + 2 for w = 8. `--group-cap` (default 4) bounds a group; a round whose largest part would exceed it is cut into runs of the cap.
- **What it guarantees.** It never waits (the group is what is queued; the size is arithmetic on the round). No worker idles while a part of a round is still *queued* (a round has `min(c, w)` parts); once every part is taken, a worker that finishes a short part (the 2 of 3+3+2) idles while the others still hold unstarted members. No group holds more sub-queries than the `⌈w/c⌉` waves FIFO needs for the round; that bounds the count, not the time, and a part of three slow sub-queries can outlast FIFO (the replay's worst single seed: +9%). A round of one sub-query is a group of one, answered by the unbatched search. Results are bit-identical, nothing allocates in the timed path, the union cap applies as before.
- **Records and analysis.** As for any round-scope group: the CSV, `group_jobs` and the grouped simulation need nothing new, because the parts of a burst do not depend on timing. The summary has `group_split = balanced` and `group` = the cap; the config hash includes the split.
- **Arms** (`scripts/t4_runs.py bal`, a grid of its own so that its baseline runs back to back with it): `coded`, `coded@b` (the A/A copy), **`batched-bal`** (`--engine batched --group balanced`) and its no-saving control **`coded-bal`** (`--engine coded --group balanced`: the same grouping, each sub-query scanned alone), on all eight cells (trecrag, bcp × w 4, 8 × real, shuffled), ρ 0.3, 0.5, 0.7, 0.8, 0.9 of the T4 grid's frozen saturation, five paired seeds, the arm order rotated by seed: 800 runs (`t4_runs.py eta` prints the time). The P2 outputs are under `results/linux/t4/bal/`.

**Prediction** (`results/t4/whatif.md` §4; a replay of E3's traces with the measured group savings, **not a measurement**). The saving of a group of 3 is now measured (roundbench, one thread, AC power): 9.2 to 9.6% for real rounds, 5.1 to 6.0% for shuffled, against 5.9 to 6.5% / 2.8 to 3.9% for a group of 2 and 11.2 to 12.1% / 6.5 to 8.2% for 4. Change of round latency against the unbatched replay, median of the ten per-seed changes of a cell, Δp50 / Δp95 / Δp99:

| rounds | w | ρ 0.3 | ρ 0.5 | ρ 0.7 | ρ 0.8 | ρ 0.9 |
|---|---:|---|---|---|---|---|
| real | 4 | −3.9 / −3.8 / −4.5% | −4.5 / −5.0 / −5.3% | −4.6 / −7.4 / −7.6% | −6.3 / −10.8 / −11.5% | −9.3 / −11.6 / −12.4% |
| real | 8 | −6.1 / −10.4 / −10.9% | −8.0 / −10.8 / −13.7% | −11.0 / −18.8 / −19.0% | −17.6 / −19.9 / −23.7% | −19.1 / −30.1 / −29.2% |
| shuffled | 4 | −0.7 / −1.0 / −1.6% | −0.9 / −2.0 / −2.7% | −0.9 / −4.5 / −4.7% | −2.4 / −5.4 / −4.9% | −5.2 / −7.5 / −6.2% |
| shuffled | 8 | −3.3 / −6.0 / −6.5% | −3.7 / −6.5 / −7.5% | −7.4 / −11.4 / −12.6% | −9.6 / −14.4 / −16.9% | −12.5 / −18.9 / −21.5% |

All 60 cell medians are at or below zero (the closest, −0.7%: shuffled, w = 4, ρ 0.3, p50), and `test_balanced_split_is_never_worse_on_the_e3_traces` asserts that on the traces. Three of the 600 single per-seed changes are above +2% (the worst +9%). The control `coded-bal` is predicted *above* zero on 56 of the 60 cell medians, by up to +4.0% (real, w = 8, ρ 0.3, p50): grouping is not free, and everything below zero in the table is the scan saving. With half the measured saving 5 of the 60 medians turn positive (up to +0.9%).

**The acceptance test for the timed runs** (`uv run scripts/t4_report.py accept`, after `t4_runs.py bal` and `t4_report.py analyze --bal`; written down before any timed run):

- **Arms**: `coded`, `coded@b` (A/A), `batched-bal`, `coded-bal`; real and shuffled rounds; w = 4 and 8; ρ 0.3, 0.5, 0.7, 0.8, 0.9; five paired seeds (the same seed gives every arm the same arrival schedule), on AC power under the machine guard.
- **Per cell (source × real/shuffled × w), ρ and percentile (round p50, p95, p99)**: with `d(seed) = batched-bal(seed) ÷ coded(seed) − 1`, the check **passes** if the median of the five `d` is ≤ 0, **or** if it is positive but smaller than the cell's largest A/A per-seed change (`|coded@b(seed) ÷ coded(seed) − 1|` at the same ρ and percentile) **and** fewer than 4 of the 5 seeds are positive. Otherwise it fails. The test passes if every check passes: 8 cells × 5 loads × 3 percentiles = 120 checks. Outside `--smoke`, fewer than the full 40 (cell, load) points is *incomplete*, so a resumed grid analysed half-way cannot pass.
- **The control**: `coded-bal` must be within about +4% at p50 (median per-seed change of round p50 ≤ +4%, or below the cell's largest A/A p50 change, in every cell and load; the replay's own worst control cell is +3.96%, so a bare 4% bar would fail on noise alone. Amended after code review, before any timed run). More than that would mean grouping costs more than the replay's model of it (parts complete together, nothing else), and the prediction above would not carry over.
- **Ids must be bit-identical**: `cargo test --release` at the commit of the runs (the property tests of the round scan, and the ids of every sub-query under load with the balanced split against the plain coded run). The timed runs record result counts, not ids.
- Fewer than five paired seeds, or a missing A/A pair, is *incomplete*, which is not a pass. A failed check is reported as measured; the rule is not adjusted afterwards.

```sh
uv run scripts/t4_runs.py bal               # 800 runs; needs results/t4/saturation.json (measures it first if missing); resumable
uv run scripts/t4_report.py analyze --bal   # results/t4/bal/points/*.json
uv run scripts/t4_report.py tables --bal    # results/t4/bal/report.md
uv run scripts/t4_report.py accept          # results/t4/bal/acceptance.{md,json}: PASS / FAIL / INCOMPLETE, every check listed
# One run of it:
#   target/release/load --engine batched --group balanced  <the common flags of the grid above>   (coded-bal: --engine coded --group balanced)
```

The fixed-g tables earlier in this section ("Expected effect", "Cross-round groups") were written from the first measurement of the group savings, taken on battery. `results/t4/whatif.md` has since been regenerated from savings re-measured on AC power together with the groups of 3 (real rounds: 5.9 to 6.5% / 11.2 to 12.1% / 14.9 to 15.2% for groups of 2 / 4 / 8, where the battery run had 4.9 to 6.2% / 9.2 to 10.9% / 14.5 to 14.8%), and now includes ρ 0.3; its fixed-g rows differ from the tables here by up to about five points (a larger saving, so somewhat better tails), and the conclusions drawn here are unchanged.

### Cross-round groups (`--group-scope queue`): a separately labelled variant

Design, correctness and tests are in docs/engine/batch.md §11; this is the harness view.

- **What it does.** A free worker takes the next `g` queued sub-queries in the discipline's order, whatever their rounds: `SchedQueue::pop_group_any(g)` = what `g` consecutive `pop`s return. FIFO: the next `g` in the queue. Round-SRPT / EDF: the picked round's unserved members, then the next pick's. The sequence of service is the discipline's, so no round starves that would not starve ungrouped (the ageing bound of §7b is about that sequence). It never waits.
- **Records.** As for any group: members share `worker`, `t_dequeue_ns`, `t_done_ns`, `group`, `group_list_loads`. Each member is booked to its own round, so round latency, the release of the task's next round and the deadline (drops are per member) are each round's own.
- **When it differs from round scope.** With FIFO and widths that are multiples of `g`, never: the queue always starts at a round boundary and at a group boundary, so `batched-g4-queue` forms exactly the groups of `batched-g4` on this grid (`x-round` = 0 in the report). It is in the grid on the two key cells as that check, and as a replicate of `batched-g4`. The arms that test the idea are **`batched-g8-queue` at w = 4 and `batched-g16-queue` at w = 8**: one round per group when one is queued (the groups of round-scope g = w), two whole rounds when two or more are.
- **Prediction** (`results/t4/whatif.md` §1b, §3; a replay, not a measurement). Two real rounds answered together save 10.9 to 12.0% at w = 4 and 15.2 to 15.3% at w = 8, against 10.6 to 10.9% and 14.5 to 14.8% for one round: the second round shares with the first only at the chance rate. Replayed, the cross-round arms form two-round groups 1% of the time at ρ 0.5 and 13 to 18% at ρ 0.9 (real rounds), and round latency against the unbatched baseline is:

  | w | arm | ρ 0.5: Δp50 / Δp95 / Δp99 | ρ 0.7 | ρ 0.8 | ρ 0.9 |
  |---:|---|---|---|---|---|
  | 4 | `batched-g4` | +78% / +33% / +20% | +67% / +11% / −3% | +50% / −5% / −17% | +22% / −17% / −26% |
  | 4 | `batched-g8-queue` | +78% / +33% / +64% | +67% / +47% / +33% | +49% / +30% / +5% | +21% / +4% / −8% |
  | 8 | `batched-g8` | +121% / +35% / +21% | +104% / +8% / −6% | +65% / −3% / −16% | +34% / −23% / −29% |
  | 8 | `batched-g16-queue` | +121% / +36% / +56% | +104% / +44% / +30% | +65% / +35% / +9% | +34% / +5% / −12% |
  | 8 | `batched-g4` = `batched-g4-queue` | +23% / +14% / 0% | +23% / −6% / −11% | +13% / −11% / −20% | +5% / −25% / −27% |

  So the prediction is that growing the batch across rounds **costs tail latency** here: about one point more saving, for two rounds completing together on one worker. The replay cannot credit lighter memory traffic from fewer, longer scans; the grid measures it.
- **Where it should pay, and is not measured**: traffic without rounds (w = 1), where round scope has nothing to batch and queue scope batches only when a queue exists, with no low-load penalty.

### Shared tier-2 rerank: profiled, not built

`uv run scripts/t4_report.py rerank-profile` (`results/t4/rerank_profile.md`, docs/engine/batch.md §12). The gate was a plausible saving of ≥ 2% of round time. Measured at nprobe 220, k′ 2,000 (provisional times, deterministic counts): the rerank is 4.6 to 4.8% of a batched round; a real group of 8 repeats 22 to 30% of its tier-2 requests (a group of 4: 9 to 18%; shuffled groups: about 1%), so the ceiling is 1.4% even if repeats were free; with the prefetch on, the rerank right after a scan is 5 to 8% slower than with every record in cache (≤ 0.4% of a round is memory wait); and the prototype (sort the pairs, fetch once, score per query) is 1.1 to 1.5% of a round *slower*. There is therefore **no `+shared-rerank` arm** in the grid.

### Limitations

- **No streaming.** A member's response is its group's. The round's is exact. With cross-round groups the group can hold another round's sub-queries, so a round can also wait for work that is not its own.
- **A fixed g is fixed per run**, not chosen from the queue state. The prediction says that costs p50 at every load and p95 at low load. `--group balanced` (above) sizes the group from the round instead; it does not look at the queue either.
- **Groups are consecutive records of a round**, not chosen by overlap (batch.md §9).
- **The control arm `coded-g4` runs on the two key cells only**, and so do the round-scope sizes 2 and 8 and the w = 8 cross-round arms. Elsewhere the price of grouping is read from the simulation. There is no cross-round control without sharing (`coded-g8-queue`).
- **Grouped tail attribution** attributes a group's service to the group's total work; it cannot say which member was slow.

## 8. How the generator is built

```text
 dispatcher ──push──▶ Mutex<SchedQueue> + Condvar ──pop──▶ worker 0 … c−1
     ▲                                                          │
     └──── inbox: Mutex<Vec<(release_ns, round)>> ◀─────────────┘
```

- **One dispatcher thread** on its own core. It walks the precomputed schedule and **spin-waits** to each instant. It never sleeps, because a sleeping thread wakes up late by an amount the OS chooses.
- **`c` worker threads**, one shared queue (FIFO unless `--sched` says otherwise, §7b), one query per worker at a time (several of one round with `--group`, §7c), one scratch per worker allocated before the clock starts. On the Mac c = 3: the M5 has 4 performance cores and the dispatcher needs one.
- **Round chaining (burst).** Each worker publishes its `t_done` into a per-round atomic maximum, then decrements the round's remaining count. Whoever takes the count to zero reads the maximum (the exact completion time) and posts "release the next round at completion + think" to the dispatcher's inbox. The dispatcher polls the inbox while it spins and keeps pending releases in a min-heap.
- **Queue choice.** A `std::sync::Mutex` + `Condvar`, not a lock-free queue. The critical section is a pointer bump, there are 4 threads, and it is trivially FIFO, which the simulation assumes. Its real cost is waking a parked worker; `--idle spin` makes workers busy-poll instead, to measure how much of the null-engine tail is wake-up latency.
- **No allocation in the timed path.** Record slots (one per sub-query, 128-byte aligned so two workers never write the same cache line), the queue, the inbox and the heap are all sized before the run. A test checks the queue capacity is unchanged afterwards. The *engines* at B1 still allocate inside `flat::search` / `Ivf::search`; B4's `Scratch` removes that.
- **Thread priority.** macOS has no core pinning on Apple silicon. The harness sets `QOS_CLASS_USER_INTERACTIVE` on every thread, which keeps them on performance cores. On Linux, `--pin BASE` pins worker `i` to core `BASE + i` and the dispatcher to `BASE + c`.
- **Warm-up.** Records whose intended time falls inside `--warmup-secs` are flagged. The analysis drops them (a round with any warm-up member, a task with any warm-up round) but still feeds them to the simulation, because the backlog they leave is real.
- **Deadline (optional).** With `--deadline-ms`, a query dequeued after its deadline is dropped unserved and flagged. The round still completes. T1 adds `--serve-late` (keep serving) and admission control at release (§7b).

### The `Engine` trait

```rust
pub trait Engine: Sync {
    type Scratch: Send;
    fn describe(&self) -> String;
    fn new_scratch(&self) -> Self::Scratch;
    fn search(&self, q: &[f32], k: usize, scratch: &mut Self::Scratch, rec: &mut WorkRecord) -> usize;
}
```

- `NullEngine` busy-spins for a fixed time (100 µs by default). Whatever tail it shows under load belongs to the harness and the machine, not to any index. No engine result below that floor means anything.
- `FlatEngine` and `IvfEngine` are thin adapters over `flat::search` and `Ivf::search`. `WorkRecord` carries the same fields as the index's `QueryStats` (lists probed, codes scanned, largest list, stage times) into each CSV row, so a slow query can later be attributed to queue wait or to large work.
- **Inputs added in stage 5a.**
  - `--queries FILE.f16` reads a raw f16 query matrix (`io::F16Matrix`) instead of `DIR/queries.fvecs`, for any engine. Its shape comes from `--queries-meta META.json`, from the `meta.json` next to the file, or from `--qdim D`. All three sidecar layouts in use are understood (base files, MS MARCO query sets, workload query sets). The null engine uses the file's row count in place of `--nq`.
  - `--index DIR` (coded engine) loads an index saved by `build-index` instead of building one from `--data`; it needs `--queries`, and refuses build flags (`--nlist`, `--slack`, `--tier2-bits`, `--dims`, `--data`). The index is checksummed while loading unless `--no-verify` is given, which maps it without reading it (a cold start). The index path, fingerprint and build revision go into the run's config, and so into its config hash.
  - **`think_ms` from the tasks file.** A task line may carry `"think_ms": [0, 3000, 500]`, one number per round: the gap in milliseconds between the completion of round `r − 1` and the release of round `r` (entry 0 is not used). Tasks that have it use it for the semi-open chaining; tasks that do not use `--think-ms` / `--think-dist` as before, and a file with no `think_ms` at all produces exactly the plan it produced before. A wrong length, a negative or a non-numeric entry is an error. `--think-scale F` multiplies the recorded gaps (real agent gaps are seconds to minutes; `--think-scale 0.001` replays them at 1000×), and `--ignore-think-ms` drops them. The CSV's `think_before_ns` column holds the gap actually used, so the analysis script needs no change.
- `CodedEngine` (B4) is the real pipeline: `Searcher::search` with a per-worker `Scratch`, no allocation per query (`--engine coded`, with `--nprobe` or `--eps/--p-min/--p-cap`, `--kprime`, `--tier2-bits`). It fills every `WorkRecord` field; the CSV gained three last columns, `candidates` (the realised count handed to the rerank), `tier2_reads` and `rerank_ns`. The two reference adapters above still allocate per query.

## 9. How to run everything

```sh
# Tests
cargo test --release                      # Rust: schedules, coordinated omission, round logic
uv run scripts/test_analyze_load.py       # Python: simulator vs queueing theory, bootstrap, aggregation

# 1. Capacity of the null engine on 3 workers (closed loop)
cargo run --release --bin load -- --engine null --workers 3 --saturate --out results/load/null_saturation

# 2. Harness tail: null engine, bursts of 1 and 8, at half of saturation.
#    Pass the QPS from step 1 as --sat-qps so repeated runs offer the same rate.
cargo run --release --bin load -- --engine null --null-us 100 --workers 3 --mode burst \
    --width 8 --rho 0.5 --sat-qps <QPS> --duration 10 --warmup-secs 1 --out results/load/null_w8_a

# 3. Analyse one run; compare an A/A pair; draw the CCDF
uv run scripts/analyze_load.py results/load/null_w8_a.json
uv run scripts/analyze_load.py results/load/null_w8_a.json --aa results/load/null_w8_b.json
uv run scripts/analyze_load.py results/load/null_w8_a.json --plot results/load/null_w8_a_ccdf.png
#    Options: --bootstrap block|iid [block]  --block-secs 1.0  --slo-ms 2,5,10,25,50,100
#             --pool RUN2.json RUN3.json (more seeds of the same point)  --tail-frac 0.001

# 3a. The whole E3 baseline: runs, pooled analysis, tables, plots
uv run scripts/e3_runs.py all        # or: null | sat | grid | aa | dispersed | drg
uv run scripts/e3_report.py analyze && uv run scripts/e3_report.py tables && uv run scripts/e3_report.py plots
uv run scripts/faiss_compare.py build && uv run scripts/faiss_compare.py sweep --passes 3

# 4. A real index under the same load shape (saturation measured first, in-process)
cargo run --release --bin load -- --engine ivf --data data/dbpedia100k --dims 256 \
    --nlist 100 --slack 1.2 --nprobe 16 --workers 3 --mode burst --width 8 \
    --rho 0.5 --duration 12 --out results/load/ivf_d256_nlist100_np16_w8

# Real workloads (E2) use a tasks file instead of --width/--rounds:
#   {"task_id": "t1", "source": "drg", "rounds": [[12, 40, 7], [3]], "think_ms": [0, 3000]}
cargo run --release --bin load -- ... --tasks-file tasks.jsonl --think-ms 50 --think-dist exp

# 5. A saved index (docs/engine/index_format.md), f16 queries, recorded think times at 1000x
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
    --meta data/msmarco/emb/meta.json --nlist 2200 --slack 1.2 --tier2-bits 6 \
    --out data/index/msmarco_n2200_s1.2_b6
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/workloads/drg/queries.256.f16 --queries-meta data/workloads/drg/queries.meta.json \
    --tasks-file data/workloads/drg/tasks.jsonl --think-scale 0.001 \
    --nprobe 32 --kprime 500 --workers 3 --rho 0.5 --duration 10 --out results/load/drg_n2200

# 6. Quality of the same index, offline: recall against a truth file, and the top-50 per query
cargo run --release --bin bench -- index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --truth <dev 256-d top-100>.ivecs \
    --truth-alt <dev 768-d top-100>.ivecs --nprobe 8,16,32,64 --kprime 200,500,1000 \
    --qids data/msmarco/emb/queries/dev.ids --out-ids results/raw/b5/dev.tsv
```

**`bench index` inputs and outputs.**

- `--truth` is an `.ivecs` file: row `i` holds the exact neighbours of query row `i`, best first, at least 50 per row, as vector ids of the indexed collection. A file naming an id the index does not hold is refused (truth for another collection). `--truth-alt` adds recall@10/@50 against a second truth, e.g. the 768-d one, so truncation loss and index loss can be read from one run.
- Per configuration it prints and appends to `results/runs.jsonl` (`"index":"saved"`): recall@10 and @50, Robustness-0.9@50 (share of queries with recall@50 ≥ 0.9), worst-1% recall@50, codes scanned (mean, p50, p99), lists probed, QPS per core, p50 and p99, the stage split, plus the index directory, its fingerprint and build revision.
- `--out-ids PATH` writes the top-50 of every query, one file per configuration (`PATH` with `.p<nprobe>.k<k′>` before the extension when the grid has more than one point). The extension picks the format:
  - **`.tsv`** (anything but `.ivecs`): one line per hit, `qid <TAB> rank <TAB> pid <TAB> score`, no header, rank from 1, best first. This is exactly the format `scripts/eval_run.py` reads. `qid` is line `i` of `--qids` (for example `dev.ids`), or the query row index without it. `pid` is the vector id, which for the MS MARCO base files is the passage id (docs/data.md: pid = row). `score` is the tier-2 estimate of the inner product, printed with Rust's shortest round-trip formatting.
  - **`.ivecs`**: row `i` = the 50 result ids of query row `i`, best first (i32 dimension 50, then 50 little-endian i32). A query with fewer than 50 results is padded with −1.
- **Tie-tolerant recall (B5).** `--truth-scores T.fvecs` (the exact scores parallel to `--truth`, as `scripts/gt.py` writes them) adds `t@10`, `t@50`, `trob.9` and `tworst1%`: the same four numbers with a retrieved id counted as a hit when its exact score is at least `s_k − 1e-4` (docs/groundtruth.md). `--truth-alt-scores` does the same for `--truth-alt`. An id outside the stored truth counts as a miss, which is exact unless the tie group at rank k reaches the end of the stored list; the JSON line counts those queries (`ambiguous_queries`, 0 on every B5 run). The numbers equal `scripts/eval_run.py recall` on the same run file to the last digit. The score file must be finite and sorted best first per row, which also refuses a file of another kind. The JSON gains `"tolerant"` and `"tolerant_alt"` objects, and the table a `c.p99` column (p99 codes scanned).
- **Either format works with `scripts/eval_run.py`** (`.tsv` directly; `.ivecs` with `--qids`). The TSV column order was changed on 2026-12-11 to match eval_run.py; it used to be `qid, docid, rank, score`.
- **`bench ceiling`** (B5) is the tier-2 ceiling test of PLAN §2.2 on a saved partition: `--index DIR --rows BASE.f16 --queries Q.f16 --cands TOP500.ivecs --cand-scores TOP500.fvecs [--bits 4,5,6,8]`. For both variants and each width it encodes the whole collection for DIR's partition (`Codes::encode`; one tier-2 array alive at a time), reranks the exact top-100/200/500 of every query with `Searcher::rerank`, and reports strict and tolerant recall@50, Robustness-0.9, worst 1% and the RMSE of the tier-2 score. Result lines have `"index":"tier2_ceiling_saved"`. The exact top-500 comes from `uv run scripts/gt.py --dim 256 --sets dev --k 500`.
- **`bench budget`** (B5) compares fixed nprobe with the ε-rule out of sample: `--index DIR --fit-queries FIT.f16 --queries EVAL.f16 --truth T.ivecs [--truth-scores T.fvecs] [--nprobe 16,32,64] [--kprime 500]`. For each nprobe P it fits ε on the routing of `--fit-queries` (bisection to the mean codes `Fixed(P)` scans there), once capped (p_min P/2, p_cap 2P) and once free (1, nlist), then runs all three rules on `--queries`. Result lines have `"sweep":"budget"`.
- `gt` has an f16 mode (`gt --rows base.f16 --queries q.f16 --nq 500 --k 100 --out t.ivecs`) that computes exact truth over a mapped f16 file, for checking an index built on a subset or a sample of `scripts/gt.py`'s output.

Each load run writes `<out>.json` (config, config hash, git SHA with `-dirty` if the tree is modified, machine, load average before and after, saturation, a quick summary) and one CSV row per sub-query under `results/raw/` (gitignored). The analysis writes `<out>.analysis.json` or `<out>.aa.json`. The full option list is at the top of `src/bin/load.rs`.

## 10. Limitations and open points

- **Records are CSV, not Parquet.** PLAN §4.2 says Parquet; CSV avoids a heavy dependency for now and holds the same columns. At 10⁶ sub-queries the file is about 85 MB.
- **The admission estimate is FIFO-shaped.** Under `round-srpt` a narrow round can finish sooner than `(queued + w) × service ÷ c` says and a wide one later; T1 only measures shedding with FIFO.
- **The simulation replays recorded release times.** For multi-round burst tasks, later rounds' release times already contain the measured delay of earlier rounds. A stricter version would re-derive them inside the simulator. For single-round tasks the two are identical.
- **Dispersed mode drops a whole round if any member is in the warm-up window.** With w = 8 and 10% warm-up that keeps about 43% of rounds. It is unbiased, because the permutation is random, but wasteful; use a short warm-up relative to the run.
- **Block-bootstrap intervals assume independent seconds.** That holds for stalls and busy periods shorter than a block; it does not cover a machine that is in a different state for minutes (thermal state, a background job). Pooled seeds, interleaved runs and the A/A spread cover that.
- **ρ is nominal.** It is a fraction of closed-loop saturation; the realised utilisation is reported next to it and is lower on the Mac.
- **The Mac is not a latency instrument.** QoS is a hint, there is no pinning, and background work preempts the dispatcher (visible as generator lag). PLAN §4.4 limits Mac claims to work metrics, query p99 and round p95 at w ≤ 8; p99.9 comes from pinned bare-metal Linux.
- **`--pin` was used for every P2 run** (workers on CPUs 6 to 8, the dispatcher on 9). macOS has no pinning.
- **`load --out` treats the text after the last dot as an extension.** `--out results/x_r0.5__s3` writes `results/x_r0.json`. Pass the full file name (`….json`), as `scripts/e3_runs.py` now does; the first E3 session lost its per-run summaries to this and rebuilt them from the CSVs with a one-off script, since removed (the rebuilt files say `"reconstructed": true`).
- **A laptop asleep is not a server.** With the lid closed macOS ran the E3 session in DarkWake and slept through parts of it. `e3_runs.py` repeats any run during which the wall clock ran ahead of the monotonic clock; keep the machine awake and the lid open for anything that is to be quoted.
