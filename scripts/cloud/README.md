# Timed benchmarks on a rented bare-metal server (P2)

The runbook behind [docs/results/p2.md](../../docs/results/p2.md). The Mac's timings were not reliable
(battery, sleeps, thermal state), so everything timed ran on one rented Linux machine, pinned: the T1 grid,
the T4 balanced-split acceptance grid and its `accept` step, the T4 fixed-g grid, and the T2 latency A/B. It
was also milestone **P2**: the AVX2 kernel and the x86 tier-2 paths had never executed, so the whole test
suite runs there first, and nothing is timed until it has passed. Outputs are pulled into `results/linux/`.

Machine used: Cherry Servers AMD EPYC 7443P (24 cores, SMT off, 64 GB, 4 x DDR4-3200), Ubuntu 24.04, root
over SSH with `~/.ssh/onebit_vultr_ed25519`. The defaults below (CPUs 2-5 isolated, `--pin 2`) are for a
6-core box; the EPYC run used CPUs 6-9 (step 0). `IP` below is the server's address.

> **The server is billed by the hour from the moment it is deployed until it is DESTROYED.** Stopping or
> powering it off does not stop the bill. The last step of this page is not optional.

## The steps

```sh
# 0. Deploy (coordinator, provider web console): Bare Metal, AMD EPYC, Ubuntu 24.04 x64, the onebit SSH key.
#    Used (2026-12-12): Cherry Servers AMD EPYC 7443P (24 cores, 64 GB, 4 x DDR4-3200), Chicago, hourly
#    (EUR 0.289/h; 17 h, EUR 4.91). Vultr refused the sign-up; Scaleway had no EPYC in stock.
#    Cherry's Ubuntu logs in as root. On a provider whose Ubuntu logs in as `ubuntu`, copy the key first:
#      ssh -i ~/.ssh/onebit_vultr_ed25519 ubuntu@$IP 'sudo install -m600 ~/.ssh/authorized_keys /root/.ssh/authorized_keys'
#    On a 6-core-per-chiplet EPYC, keep the workers on one chiplet away from CPU 0 (results/linux/p2/scaling):
#      echo -e 'ONEBIT_ISOL_CPUS=6-9\nONEBIT_PIN_BASE=6\nONEBIT_HOUSE_CPUS=0-5' >> /etc/environment
#    Note the IP. First boot takes a few minutes.
IP=203.0.113.7        # <- the real one

# 1. On the Mac: what will be sent (nothing is written), then stage and upload. ~2.6 GB; 3 to 20 min.
scripts/cloud/bundle.sh --dry-run
scripts/cloud/bundle.sh --push $IP            # after a broken upload: scripts/cloud/bundle.sh --push-only $IP

# 2. On the server: packages, Rust, uv, the kernel command line, run-time tuning, machine_state.json.
ssh -i ~/.ssh/onebit_vultr_ed25519 root@$IP
cd /root/onebit
scripts/cloud/remote_setup.sh                 # ends with "MACHINE REBOOT NEEDED" (exit 3): expected the first time

# 3. Still before the reboot (all six cores are available now, only CPUs 0-1 afterwards):
#    build, the FULL `cargo test --release`, the Python tests. ~15 to 25 min. Must end in "TESTS DONE".
tmux new -s onebit
scripts/cloud/run_all.sh tests                # a failure stops here; see results/p2/cargo_test.log

# 4. Reboot into the isolated layout, log in again, verify.
reboot
ssh -i ~/.ssh/onebit_vultr_ed25519 root@$IP
cd /root/onebit
cat /sys/devices/system/cpu/isolated          # must print 2-5
scripts/cloud/remote_setup.sh --tune-only     # must end with "MACHINE TUNED"

# 5. Everything else, inside tmux (it survives the SSH session). 9 to 15 h; the ETA is printed first.
tmux new -s onebit                            # or: tmux attach -t onebit
scripts/cloud/run_all.sh
#    detach: ctrl-b d.   It is resumable: if it stops, start the same command again.

# 6. On the Mac, at any time: watch.
scripts/cloud/watch.sh $IP                    # steps done, runs per grid, last lines; exit 1 = a step failed,
                                              # 2 = nothing is running and it is not done
scripts/cloud/watch.sh $IP -f                 # follow the PROGRESS / failure / saturation / acceptance lines

# 7. On the Mac, when watch says ALL DONE (or earlier, for a look): pull.
scripts/cloud/pull.sh $IP                     # -> results/linux/ and results/raw/linux/ (no CSVs)
scripts/cloud/pull.sh $IP --raw               # optional: the per-sub-query CSVs too (several GB); do it BEFORE step 8

# 8. DELETE THE SERVER. Provider console > Bare Metal / Elastic Metal > the server > Delete. Check that it is gone from the list.
```

If a step fails, `run_all.sh` prints `PROGRESS … status=FAIL` and stops; fix the cause and start it again.
The clock keeps running while it sits there failed: if it cannot be fixed within the hour, pull what
exists (`pull.sh`) and destroy the server; the bundle can be pushed to a new one later.

## What goes to the server (`bundle.sh`)

| | |
|---|---|
| code | a clone of the repository at HEAD with `.git` (run summaries carry the commit), checked out **without `results/`**, plus the uncommitted working-tree files outside `results/` and `data/` (listed in `CLOUD_BUNDLE.json`, diff in `cloud_overlay.patch`). With uncommitted changes to tracked files the records say `<sha>-dirty`: commit before bundling if they should not |
| indexes | `data/index/msmarco_n2200_s1.2_b6` (T1, T4, the T2 base arm at nprobe 220) and `data/index/msmarco_n2200_s1.2_b6_r0.10_soar` (the T2 arm: β 0.10 SOAR at nprobe 200, the best configuration inside the budget, docs/results/t2.md). The arrays the two share byte for byte (`tier2.u8`, 1.7 GB, and three small ones) are sent once and hard-linked on the server |
| workloads | `data/workloads/subq/queries.256.f16` + meta, the real rounds `subq/{trecrag,bcp}.w{4,8,16}`, the shuffled controls `shuffled/subq-{trecrag,bcp}.w{4,8,16}`, the mixed-width T1 files `t1/*.wmix` |
| truth | `data/msmarco/gt/{subq,dev}.d256.top100.{ivecs,fvecs}` (the recall columns), `data/msmarco/emb/queries/dev.256.f16` (T2: recall on the set the nprobes were matched on) |
| reference | `reference/mac/subq.p220.k2000.ivecs`: the Mac's top-50 ids at the operating point, compared with the server's (NEON vs AVX2) |
| **not** sent | the Mac's `results/` (runs, frozen `saturation.json` / `deadlines.json`: the server starts clean), the 18 GB of embeddings, the other 14 indexes |

Total 2.55 GB.

## How the machine is set up (`remote_setup.sh`)

| | |
|---|---|
| CPU layout | CPUs 0-1: kernel, IRQs, sshd, tmux, Python drivers, `load`'s main thread. CPUs 2, 3, 4: the three workers. CPU 5: the load generator thread (it spin-waits until each scheduled instant) |
| kernel command line | `nosmt isolcpus=nohz,domain,managed_irq,2-5 nohz_full=2-5 rcu_nocbs=2-5 irqaffinity=0-1` via `/etc/default/grub.d/99-onebit.cfg` and `update-grub`; one reboot; verified from `/sys/devices/system/cpu/isolated` |
| SMT | off (`nosmt`, and `echo off > /sys/devices/system/cpu/smt/control`) |
| frequency | governor `performance` on every CPU (cpupower, or sysfs), EPP `performance` under amd-pstate |
| boost | **on** (default; `--boost off` to change). Reason: the absolute numbers are then those of the machine as it would be deployed, and every comparison in the grids is paired by seed and run back to back with the order rotated, so slow frequency drift cancels. What boost adds is a frequency that depends on how many cores are awake, which depends on the load; so the deep idle states are disabled on CPUs 2-5 (below), which keeps the four pinned cores awake whatever ρ is. The state is recorded. If the three saturation passes disagree by more than a few percent or the A/A spreads are wide, rerun with `--boost off` and say so in the write-up |
| idle states | on CPUs 2-5, states with an exit latency above 10 µs are disabled (`ONEBIT_MAX_CSTATE_US`; `-1` leaves them): a parked worker then wakes in about a microsecond instead of tens to hundreds |
| IRQs | every movable interrupt to CPUs 0-1, irqbalance stopped; the ones the kernel keeps on 2-5 are listed in `machine_state.json` |
| services | unattended-upgrades, the apt, snapd, fwupd, man-db, fstrim and motd timers, multipathd, packagekit: stopped and disabled |
| misc | unbound workqueues to CPUs 0-1, swap off, NMI watchdog off, `vm.stat_interval` 120 |
| record | `results/machine_state.json` (CPU, kernel, microcode, command line, isolated, nohz_full, governors, driver, boost, idle states, IRQs on the isolated CPUs, flags incl. avx2 / fma / f16c / avx512*, toolchain), `results/machine/{lscpu,cpuinfo_flags,cmdline,dmidecode,…}.txt` |

None of the run-time settings survives a reboot; `run_all.sh` reapplies them (`remote_setup.sh --tune-only`)
before anything is timed, and refuses to continue unless CPUs 2-5 are isolated.

**Pinning in the drivers.** On Linux `scripts/t1_runs.py`, `t4_runs.py`, `t2_runs.py` and `e3_runs.py` pass
`--pin 2` to every `load` (worker *i* on CPU 2 + *i*, the generator on CPU 2 + c = 5). `ONEBIT_PIN_BASE`
changes the base, `ONEBIT_PIN_BASE=none` turns pinning off. A run whose summary says `placement_ok: false`
is an error. `scripts/machine_guard.py` refuses to time on Linux unless the pinned CPUs have the
`performance` governor, are isolated, and SMT is off (`ONEBIT_ALLOW_UNTUNED_LINUX=1` downgrades that to a
recorded warning). On the Mac nothing changes: no `--pin`, the AC / Low Power Mode / caffeinate guard as before.

## What runs (`run_all.sh`)

| # | step | output |
|---:|---|---|
| 1 | `cargo build --release` | |
| 2 | **`cargo test --release`, every suite** (first AVX2 execution; a failure stops everything) | `results/p2/cargo_test.log` |
| 3 | Python tests | `results/p2/py_test_*.log` |
| 4 | tune and verify | `results/machine_state.json` |
| 5 | offline quality at nprobe 220 (verifies the index checksums; says which kernel was detected; compares the top-50 ids with the Mac's) | `results/p2/cross_arch_ids.txt`, `kernel_detected.txt` |
| 6 | `kernelbench` on CPU 2 (the AVX2 kernel and tier-2 rows) | `results/p2/kernelbench.txt`, `results/runs.jsonl` |
| 7 | `roundbench`, one thread on CPU 2 (nprobe 220, 256, w = 1) | `results/t4/roundbench.md` |
| 8 | T1: `sat`, `calib`, `grid`, `analyze`, `tables` (589 runs) | `results/t1/report.md` |
| 9 | T4: `sat`, `bal`, `analyze --bal`, `tables --bal`, `accept` (3 + 800 runs) | `results/t4/bal/report.md`, `acceptance.md` |
| 10 | T4 fixed-g `grid`, `analyze`, `tables` (640 runs) | `results/t4/report.md` |
| 11 | T2 latency A/B: `quality`, `sat`, `grid`, `analyze`, `tables` (186 runs) | `results/t2ab/report.md` |
| 12 | P3 admission control: `scripts/p3_runs.py` `sat`, `calib`, `grid`, `report` (64 runs) | `results/p3/report.md`, `points.json` |
| 13 | P3 fan-out stand-in: `target/release/fanout`, 113 searches per question, 14 threads on CPUs 10-23 (`ONEBIT_FANOUT_CPUS`; never isolated CPUs), C = 1, 2, 4 | `results/p3/fanout_T14{,_C2,_C4}.json` |

**P3 alone** (`scripts/cloud/run_all.sh p3`): steps 1-4, then 12 and 13, skipping 5-11. On the EPYC
(saturation ~904 QPS) about 40 min for step 12 and under 5 min for step 13, after the build and the tests.
Step 12: single searches (w = 1), base index at nprobe 220, c = 3, ρ ∈ {0.5, 0.7, 0.9} × {FIFO,
shed-round at 2×, 2.5×, 3× the FIFO ρ 0.5 p50} × 5 seeds, 16,800 searches per run; is p99.9 ÷ p50 ≤ 3 and
p99 ÷ p50 ≤ 2 for the accepted searches, and at what share refused. Step 13: one question = 113 searches of
the 8.8M index, each with another random query, merged into the global top 50 (a 1B index in 113 shards).

**The T2 A/B** (`scripts/t2_runs.py`, `scripts/t2ab_report.py`): base index at nprobe 220 against the β 0.10
SOAR index at nprobe 200, coded engine, k′ 2000, c = 3. ρ ∈ {0.5, 0.7, 0.9} of the **base** arm's saturation,
so both arms are offered the same absolute rate and, per seed, the same arrival schedule. Cells: real rounds
of trecrag and bcp at w = 4 and 8, and a w = 1 cell of single sub-queries. Five seeds, arms back to back with
the order rotated, an A/A copy of the base arm on the two w = 8 cells. Reported: round p50 / p95 / p99, query
p99 and p99.9, recall@50 of the sub-queries served. Prediction (docs/results/t2.md): no difference beyond A/A.

## Time and cost

`scripts/cloud/run_all.sh eta` prints this; a run lasts `2,100 rounds × w ÷ (ρ × saturation)` plus about 3 s,
so everything scales with one over the saturation QPS at c = 3, nprobe 220, which is not known until step 8
measures it (the Mac measured 1,240 to 2,130).

| saturation (QPS) | T1 | T4 bal | T4 grid | T2 A/B | tests, benches, analyses | total |
|---:|---:|---:|---:|---:|---:|---:|
| 1,200 | 3.2 h | 5.2 h | 3.7 h | 1.2 h | 1.4 h | 14.7 h |
| 1,600 | 2.6 h | 4.1 h | 2.9 h | 1.0 h | 1.4 h | 12.0 h |
| 2,000 | 2.2 h | 3.5 h | 2.5 h | 0.8 h | 1.4 h | 10.4 h |
| 2,600 | 1.8 h | 2.9 h | 2.1 h | 0.7 h | 1.4 h | 8.9 h |

Add about 1 h for deploy, upload, setup, the reboot and the pull: **10 to 16 h of server time**. Multiply by
the hourly price shown in the provider console when deploying (this page does not quote one: check it there),
and remember that the meter stops only at **Destroy**.

## Risks

- **First AVX2 execution.** If `cargo test --release` fails, nothing is timed; the fix happens on the Mac
  (no x86 there), is re-bundled and pushed (`bundle.sh --push`, the server keeps its `target/`), and the
  server bills meanwhile. Decide quickly whether to keep it.
- **Top-50 ids differ from the Mac's** (step 5): expected only as rare tie-level differences if a float
  stage rounds differently; a mean overlap far below 1 is a bug in the x86 path, and the latencies after it
  mean nothing until it is understood.
- **CPU numbering.** `--pin 2` needs CPUs 2-5 to be four different cores; `remote_setup.sh` checks and stops
  if the kernel numbers SMT siblings adjacently.
- **`nohz_full` not available** in the stock kernel: reported as a problem but not fatal; a 250 Hz tick stays
  on the pinned CPUs, and the report should say so.
- **No boost control in sysfs** (amd-pstate on the 6.8 kernel): boost stays as the firmware set it and
  `machine_state.json` says `unknown`.
- **Build and tests after the reboot run on CPUs 0-1 only**: slow, and timing-sensitive tests are more
  likely to fail there. That is why step 3 comes before the reboot.
- **The 4-thread `roundbench` table, thread scaling, w up to 32 and FAISS under the load generator** (the
  rest of P2's row) are not part of this run.
- A saturation whose three passes differ by more than 15% stops T4 and T2 (`sat`): the machine is not
  steady; look at `results/machine_state.json` and consider `--boost off`.
