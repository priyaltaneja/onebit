#!/bin/sh
# Every timed run that is waiting for a clean machine, in PLAN §5's order:
# the T1 grid (round-aware scheduling, admission control), then the T4 grid
# (burst-batched scan), each followed by its analysis and report.
#
#   scripts/run_pending_timed.sh          # run everything that is not done yet
#   scripts/run_pending_timed.sh eta      # only print the estimate
#
# Requirements (scripts/machine_guard.py refuses otherwise; this script checks
# first so that it fails in the first second, not after the build):
#   - on AC power, Low Power Mode off
#   - lid open, nothing else running (the drivers wait for stray bench / load
#     processes and log the busiest processes into results/t{1,4}/machine.log)
# The drivers re-execute themselves under `caffeinate -dims`, so the machine
# cannot sleep while they run.
#
# On Linux (the bare-metal box; scripts/cloud/) there is no pmset and no
# caffeinate: the requirement is the tuned machine of
# scripts/cloud/remote_setup.sh (performance governor, CPUs 2-5 isolated, SMT
# off), checked by `scripts/machine_guard.py check`, and every `load` is pinned
# (`--pin $ONEBIT_PIN_BASE`, default 2). scripts/cloud/run_all.sh is the full
# sequence there (tests and microbenchmarks first, the T2 A/B last); this
# script runs the same T1 and T4 steps on either system.
#
# ETA on the M5 (c = 3, nprobe 220, k' 2000; `uv run scripts/t4_runs.py eta`):
#   T1  586 runs  2.3 h   (580 grid runs + 6 calibration runs)
#   T4  640 runs  2.6 h
#   both, with the two analyses: 5.0 h at a saturation of 1,934 QPS (the T4
#   smoke run: battery, warm page cache), 6.9 h at 1,241 QPS (the T1 smoke
#   run). A run lasts 2,100 rounds x w / (rho x saturation) + ~3 s, so the
#   estimate printed below is redone from the freshest saturation on disk.
#
# Resumable: a run whose summary exists is skipped, and so are the frozen
# files (results/t{1,4}/saturation.json, results/t1/deadlines.json). Stop it
# with ctrl-C and start it again; it continues where it was. To start a grid
# from nothing, remove its results/t?/runs and frozen files first.
#
# Nothing here commits or edits tracked sources. Output:
#   results/t1/report.md   results/t1/points/   results/raw/t1/   (gitignored CSVs)
#   results/t4/report.md   results/t4/points/   results/raw/t4/
set -eu
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

uv run scripts/t4_runs.py eta
[ "${1:-}" = "eta" ] && exit 0

if [ "$(uname)" = "Darwin" ]; then
    pmset -g batt | grep -q "AC Power" || { echo "run_pending_timed: on battery; plug in first" >&2; exit 1; }
    pmset -g | awk '$1 == "lowpowermode" && $2 == "1" { found = 1 } END { exit !found }' \
        && { echo "run_pending_timed: Low Power Mode is on (System Settings > Battery)" >&2; exit 1; }
fi
if [ "$(uname)" = "Linux" ] && [ "${ONEBIT_ALLOW_UNTUNED_LINUX:-}" != "1" ]; then
    python3 scripts/machine_guard.py check > /dev/null \
        || { echo "run_pending_timed: this machine is not tuned (scripts/cloud/remote_setup.sh; or ONEBIT_ALLOW_UNTUNED_LINUX=1)" >&2; exit 1; }
fi
if [ "${ONEBIT_ALLOW_DIRTY_MACHINE:-}" = "1" ]; then
    echo "run_pending_timed: ONEBIT_ALLOW_DIRTY_MACHINE is set; the grids only run on a clean machine" >&2
    exit 1
fi

step() { printf '\n=== %s  %s ===\n' "$(date '+%H:%M:%S')" "$*"; "$@"; }

step cargo build --release
step cargo test --release --lib loadgen
# The index is mapped, not read, by every run (--no-verify): put it in the
# page cache before the first saturation pass (t4_runs.py does the same).
step sh -c 'cat data/index/msmarco_n2200_s1.2_b6/* data/workloads/subq/queries.256.f16 > /dev/null'

# ---- T1: saturation, deadlines, grid, report -------------------------------
step uv run scripts/t1_runs.py sat
step uv run scripts/t1_runs.py calib
step uv run scripts/t1_runs.py grid
step uv run scripts/t1_report.py analyze
step uv run scripts/t1_report.py tables

# ---- T4: its own saturation (same operating point, this session) ----------
step uv run scripts/t4_runs.py sat
# The balanced-split acceptance grid first: it decides the final design
# (docs/eval.md §7c; ~3.6 h). Then the older fixed-g grid.
step uv run scripts/t4_runs.py bal
step uv run scripts/t4_report.py analyze --bal
step uv run scripts/t4_report.py tables --bal
step uv run scripts/t4_report.py accept
step uv run scripts/t4_runs.py grid
step uv run scripts/t4_report.py analyze
step uv run scripts/t4_report.py tables

printf '\n=== %s  done ===\n' "$(date '+%H:%M:%S')"
echo "results/t1/report.md and results/t4/report.md are written; the README's T1 and T4 rows still read 'not run'."
