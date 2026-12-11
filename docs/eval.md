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

Think times are presampled from the seed (`--think-ms`, `--think-dist fixed|exp`). DeepResearchGym's measured gaps replace this in E2.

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

That is 580 runs of 2,100 measured rounds: 29 per (seed, ρ), about 3 to 6 hours on the M5 depending on the saturation rate. One `load` command of the grid looks like this (`SAT`, `S`, `D` come from the two frozen files):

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

`uv run scripts/t1_runs.py smoke` runs one seed of two cells at 300 rounds through the same code path, into `results/t1/smoke/`. With `ONEBIT_ALLOW_DIRTY_MACHINE=1` it runs on battery; it records the machine state and its report is headed "NOT A RESULT".

## 8. How the generator is built

```text
 dispatcher ──push──▶ Mutex<SchedQueue> + Condvar ──pop──▶ worker 0 … c−1
     ▲                                                          │
     └──── inbox: Mutex<Vec<(release_ns, round)>> ◀─────────────┘
```

- **One dispatcher thread** on its own core. It walks the precomputed schedule and **spin-waits** to each instant. It never sleeps, because a sleeping thread wakes up late by an amount the OS chooses.
- **`c` worker threads**, one shared queue (FIFO unless `--sched` says otherwise, §7b), one query per worker at a time, one scratch per worker allocated before the clock starts. On the Mac c = 3: the M5 has 4 performance cores and the dispatcher needs one.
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
- **`--pin` is written but untested** (no Linux machine yet).
- **`load --out` treats the text after the last dot as an extension.** `--out results/x_r0.5__s3` writes `results/x_r0.json`. Pass the full file name (`….json`), as `scripts/e3_runs.py` now does; the first E3 session lost its per-run summaries to this and rebuilt them from the CSVs (`scripts/e3_fix_summaries.py`).
- **A laptop asleep is not a server.** With the lid closed macOS ran the E3 session in DarkWake and slept through parts of it. `e3_runs.py` repeats any run during which the wall clock ran ahead of the monotonic clock; keep the machine awake and the lid open for anything that is to be quoted.
