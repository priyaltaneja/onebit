#!/usr/bin/env bash
# Everything the Linux bare-metal server runs (milestone P2 + the pending timed grids), in order.
# Runs ON THE SERVER, from the repository root, inside tmux (scripts/cloud/README.md).
#
#   scripts/cloud/run_all.sh            # everything that is not done yet
#   scripts/cloud/run_all.sh tests      # steps 1-3 only (build, cargo test, Python tests). Run this BEFORE the
#                                       # isolation reboot: it then has all six cores instead of CPUs 0-1
#   scripts/cloud/run_all.sh p3         # steps 1-4, then P3 only (12, 13): skips the older grids 5-11
#   scripts/cloud/run_all.sh eta [QPS]  # the estimate only (from the frozen saturation, or a table of guesses)
#   scripts/cloud/run_all.sh status     # steps done, runs written per grid, the last log lines
#
# Steps (a failed step stops everything; nothing is timed before the test suite has passed on this machine):
#    1 build         cargo build --release                       (target-cpu=native: built here, for this CPU)
#    2 cargo-test    cargo test --release, every suite            THE FIRST EXECUTION OF THE AVX2 KERNEL AND THE
#                                                                 x86 TIER-2 PATHS. Log: results/p2/cargo_test.log
#    3 py-tests      scripts/test_analyze_load.py, test_eval_run.py
#    4 tune          scripts/cloud/remote_setup.sh --tune-only    governor, boost, IRQs, idle states; refuses to
#                                                                 go on unless CPUs 2-5 are isolated
#    5 quality       bench index at the operating point            recall columns of T1 / T4; index checksums; and
#                                                                 the AVX2 top-50 ids against the Mac's (NEON)
#    6 kernelbench   taskset -c 2 kernelbench                      the AVX2 kernel and tier-2 rows of P2
#    7 roundbench    t4_roundbench.py, one thread on CPU 2         (nprobe 220 and 256, and the w = 1 check)
#    8 t1            sat, calib, grid, analyze, tables             results/t1/report.md
#    9 t4-bal        sat, bal, analyze --bal, tables --bal, accept results/t4/bal/{report,acceptance}.md
#   10 t4-grid       grid, analyze, tables                         results/t4/report.md
#   11 t2ab          quality, sat, grid, analyze, tables           results/t2ab/report.md
#   12 p3            scripts/p3_runs.py sat, calib, grid, report   results/p3/report.md: does admission control
#                                                                 (shed@2x/2.5x/3x the FIFO p50) fix the w = 1 tail
#   13 p3-fanout     target/release/fanout, S = 113 shards          results/p3/fanout_T<T>{,_C2,_C4}.json: one
#                                                                 question fanned out to 113 searches and merged,
#                                                                 T threads on ONEBIT_FANOUT_CPUS (default 10-23,
#                                                                 never isolated CPUs); C = 1, then 2 and 4 in flight
#
# Resumable: start it again after a stop or a failure. The drivers skip every run whose summary exists and
# keep their frozen saturation / deadline files; the one-off steps leave a stamp in results/.done/ (the test
# stamps are keyed by a hash of the sources, so tests passed before the reboot are not repeated, and are
# repeated if the code changed). To redo a step, remove its stamp; to redo a grid, remove its runs/ directory
# and its frozen files.
#
# Log: results/linux_run.log (appended). Lines a watcher can grep:
#   PROGRESS <time> step=<k>/<n> name=<step> status=start|done|skip|FAIL [secs=<s>]
#   PROGRESS <time> ALL DONE          (or: PROGRESS <time> TESTS DONE)
# and the drivers' own line per run (`HH:MM:SS <run name>  <secs>s  load …`).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
PIN_BASE=${ONEBIT_PIN_BASE:-2}
INDEX=data/index/msmarco_n2200_s1.2_b6
LOG=results/linux_run.log
DONE=results/.done
N=13

eta() {
    python3 - "${1:-}" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import p3_runs, t2_runs, t4_runs

given = float(sys.argv[1]) if sys.argv[1] else None
frozen = next((p for p in ("results/t1/saturation.json", "results/t4/saturation.json", "results/t2ab/saturation.json",
                           "results/p3/saturation.json") if Path(p).exists()), None)
if not sys.platform.startswith("linux"):
    frozen = None  # a saturation frozen on the Mac says nothing about the server
sats = [given] if given else [json.loads(Path(frozen).read_text())["qps"]] if frozen else [1200.0, 1600.0, 2000.0, 2600.0]
FIXED = {"build + cargo test + Python tests": 25, "tune, quality, kernelbench, roundbench": 20, "analyses and tables (4)": 40,
         "P3 fan-out (3 runs of 2,000 questions)": 5}
print("ETA of scripts/cloud/run_all.sh" + ("" if given or frozen else "  (no saturation measured yet: a table of guesses)"))
for sat in sats:
    (n1, s1), (nb, sb), (n4, s4), (n2, s2) = t4_runs.t1_eta(sat), t4_runs.bal_eta(sat), t4_runs.t4_eta(sat), t2_runs.t2_eta(sat)
    n3, s3 = p3_runs.p3_eta(sat)
    total = s1 + sb + s4 + s2 + s3 + 60 * sum(FIXED.values())
    print(f"  at a saturation of {sat:.0f} QPS (c = 3, nprobe 220): T1 {n1} runs {s1 / 3600:.1f} h | T4 bal {nb} runs {sb / 3600:.1f} h | "
          f"T4 grid {n4} runs {s4 / 3600:.1f} h | T2 A/B {n2} runs {s2 / 3600:.1f} h | P3 {n3} runs {s3 / 3600:.1f} h | "
          f"fixed {sum(FIXED.values())} min => {total / 3600:.1f} h in all")
    print(f"  run_all.sh p3 alone: P3 {s3 / 60:.0f} min + fan-out {FIXED['P3 fan-out (3 runs of 2,000 questions)']} min "
          "(+ build and tests if not yet stamped)")
print("  fixed part: " + "; ".join(f"{k} ~{v} min" for k, v in FIXED.items()))
print("  (a run lasts rounds x w / (rho x saturation) + ~3 s: the total scales with 1 / saturation)")
EOF
}

status() {
    echo "== steps =="
    grep -a 'PROGRESS' "$LOG" 2>/dev/null | tail -n 14 || echo "(no log yet)"
    echo "== runs written (summaries; complete at: t1 589, t4/bal 800, t4 643, t2ab 186, p3 64, with the saturation and calibration runs) =="
    for d in t1 t4/bal t4 t2ab p3; do
        printf '  %-7s %s\n' "$d" "$(find "results/$d/runs" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' ')"
    done
    echo "== stamps: $(ls $DONE 2>/dev/null | tr '\n' ' ')"
    echo "== reports: $(ls results/t1/report.md results/t4/bal/report.md results/t4/bal/acceptance.md results/t4/report.md results/t2ab/report.md results/p3/report.md results/p3/fanout_*.json 2>/dev/null | tr '\n' ' ')"
    echo "== load: $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null); running: $(pgrep -fl 'target/release/(load|bench|kernelbench|roundbench|fanout)' | head -n 1 || true)"
    echo "== last lines =="
    tail -n 5 "$LOG" 2>/dev/null || true
}

case ${1:-all} in
    eta) eta "${2:-}"; exit 0 ;;
    status) status; exit 0 ;;
    all|tests|p3) what=${1:-all} ;;
    -h|--help) sed -n '2,43p' "$0"; exit 0 ;;
    *) echo "run_all.sh: unknown argument '$1' (all | tests | p3 | eta | status)" >&2; exit 2 ;;
esac

[ "$(uname -s)" = Linux ] || { echo "run_all.sh: this runs on the Linux server (try: scripts/cloud/run_all.sh eta)" >&2; exit 1; }
mkdir -p results/p2 "$DONE"
exec 9> results/.run_all.lock
flock -n 9 || { echo "run_all.sh: another run_all.sh is running (results/.run_all.lock)" >&2; exit 1; }
exec > >(tee -a "$LOG") 2>&1

now() { date '+%Y-%m-%d %H:%M:%S'; }
progress() { echo "PROGRESS $(now) $*"; }
CUR="" CUR_K=0 T0=0
trap 'rc=$?; [ $rc = 0 ] || progress "step=$CUR_K/$N name=$CUR status=FAIL rc=$rc  (fix it, then start run_all.sh again: it resumes)"' EXIT

# begin K NAME [STAMP]: returns 1 (skip) if the stamp exists.
begin() {
    CUR_K=$1 CUR=$2 T0=$SECONDS
    if [ "$what" = p3 ] && [ "$1" -ge 5 ] && [ "$1" -le 11 ]; then progress "step=$CUR_K/$N name=$CUR status=skip (run_all.sh p3)"; return 1; fi
    if [ -n "${3:-}" ] && [ -e "$DONE/$3" ]; then progress "step=$CUR_K/$N name=$CUR status=skip (stamp $DONE/$3)"; return 1; fi
    progress "step=$CUR_K/$N name=$CUR status=start"
}
finish() {
    [ -z "${1:-}" ] || { date '+%Y-%m-%d %H:%M:%S' > "$DONE/$1"; }
    progress "step=$CUR_K/$N name=$CUR status=done secs=$((SECONDS - T0))"
}
run() { printf '+ %s\n' "$*"; "$@"; }

echo
progress "run_all.sh $what starting on $(hostname): $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'), kernel $(uname -r), git $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
eta ""

# The tests are tied to the sources they tested.
SRC_HASH=$(find src tests Cargo.toml Cargo.lock .cargo scripts -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.lock' -o -name '*.py' \) -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)

# ---- 1 build -------------------------------------------------------------------
begin 1 build && {
    run cargo build --release
    finish
}

# ---- 2 the whole Rust test suite: first execution of the AVX2 paths ------------------
begin 2 cargo-test "cargo-test.$SRC_HASH" && {
    echo "CPU flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|fma|f16c|avx512f|avx512bw|avx512vl|avx512vnni)$' | tr '\n' ' ')"
    echo "online CPUs for the tests: $(nproc) (isolated: $(cat /sys/devices/system/cpu/isolated))"
    set +e
    cargo test --release 2>&1 | tee results/p2/cargo_test.log
    rc=${PIPESTATUS[0]}
    set -e
    grep -aE '^test result|^running [0-9]+ test|Running |FAILED|panicked' results/p2/cargo_test.log > results/p2/cargo_test.summary.txt || true
    if [ "$rc" != 0 ]; then
        echo "cargo test --release FAILED on this machine (rc $rc). Nothing will be timed. Log: results/p2/cargo_test.log"
        exit "$rc"
    fi
    echo "cargo test --release: $(grep -ac '^test result: ok' results/p2/cargo_test.log) suites ok, $(grep -a '^test result' results/p2/cargo_test.log | awk '{ p += $4; f += $6; i += $8 } END { print p " passed, " f " failed, " i " ignored" }')"
    finish "cargo-test.$SRC_HASH"
}

# ---- 3 Python tests ----------------------------------------------------------------
begin 3 py-tests "py-tests.$SRC_HASH" && {
    run uv run scripts/test_analyze_load.py 2>&1 | tee results/p2/py_test_analyze_load.log
    run uv run scripts/test_eval_run.py 2>&1 | tee results/p2/py_test_eval_run.log
    finish "py-tests.$SRC_HASH"
}

if [ "$what" = tests ]; then
    progress "TESTS DONE  (next: reboot into the isolated kernel command line, then scripts/cloud/run_all.sh)"
    exit 0
fi

# ---- 4 tune and verify (nothing below runs on an untuned machine) -----------------------
begin 4 tune && {
    run scripts/cloud/remote_setup.sh --tune-only
    run python3 scripts/machine_guard.py check
    finish
}

# The index is mapped, not read, by every load run (--no-verify): put it in the page cache.
cat "$INDEX"/* data/workloads/subq/queries.256.f16 > /dev/null

# ---- 5 offline quality at the operating point + the cross-architecture id check -----------
QUALITY=results/raw/t1/quality/subq.p220.k2000.ivecs
begin 5 quality quality && {
    mkdir -p "$(dirname "$QUALITY")"
    # No --no-verify: this also checks every array of the uploaded index against its checksum.
    run target/release/bench index --index "$INDEX" \
        --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json \
        --truth data/msmarco/gt/subq.d256.top100.ivecs --truth-scores data/msmarco/gt/subq.d256.top100.fvecs \
        --nprobe 220 --kprime 2000 --out-ids "$QUALITY" --tag p2-quality 2>&1 | tee results/raw/t1/quality/subq.log
    [ -s "$QUALITY" ] || { echo "the quality run wrote no ids"; exit 1; }
    grep -a 'tier-1 scan' results/raw/t1/quality/subq.log | tee results/p2/kernel_detected.txt || true
    if [ -f reference/mac/subq.p220.k2000.ivecs ]; then
        python3 - "$QUALITY" reference/mac/subq.p220.k2000.ivecs <<'EOF' | tee results/p2/cross_arch_ids.txt
import struct, sys
def rows(path):
    b = open(path, "rb").read()
    d = struct.unpack_from("<i", b)[0]
    n = len(b) // (4 * (d + 1))
    return [struct.unpack_from(f"<{d}i", b, 4 * (d + 1) * i + 4) for i in range(n)]
a, m = rows(sys.argv[1]), rows(sys.argv[2])
same = sum(x == y for x, y in zip(a, m))
sets = sum(set(x) == set(y) for x, y in zip(a, m))
overlap = sum(len(set(x) & set(y)) for x, y in zip(a, m)) / (50 * len(a))
print(f"top-50 ids, this machine (x86) vs the Mac (NEON), nprobe 220, k' 2000: {len(a)} vs {len(m)} queries; "
      f"identical rows {same} ({100 * same / len(a):.3f}%), identical sets {sets} ({100 * sets / len(a):.3f}%), mean overlap {overlap:.6f}")
print("IDENTICAL" if len(a) == len(m) and same == len(a) else
      "NOT IDENTICAL: expected only if a float stage rounds differently on the two architectures; "
      "an overlap far below 1 would be a bug in the AVX2 path. Look before trusting any latency below.")
EOF
    else
        echo "no reference/mac ids in the bundle: cross-architecture check skipped" | tee results/p2/cross_arch_ids.txt
    fi
    finish quality
}

# ---- 6 kernelbench: one thread on the first isolated CPU -------------------------------------
begin 6 kernelbench kernelbench && {
    # Cycles per code are derived from an assumed clock (src/bin/kernelbench.rs): give it this CPU's top frequency.
    khz=$(cat "/sys/devices/system/cpu/cpu$PIN_BASE/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo 0)
    [ "$khz" -gt 0 ] && export ONEBIT_GHZ=$(awk -v k="$khz" 'BEGIN { printf "%.2f", k / 1e6 }')
    echo "kernelbench on CPU $PIN_BASE, ONEBIT_GHZ=${ONEBIT_GHZ:-default} (cpuinfo_max_freq; the cycle counts are derived from it)"
    run taskset -c "$PIN_BASE" target/release/kernelbench 2>&1 | tee results/p2/kernelbench.txt
    unset ONEBIT_GHZ
    finish kernelbench
}

# ---- 7 roundbench: the round scan, one thread (the 4-thread table is left out: unpinned threads
#        do not spread over isolated CPUs) ---------------------------------------------------------
begin 7 roundbench roundbench && {
    run uv run scripts/t4_roundbench.py --part single220,single256,w1 2>&1 | tee results/p2/roundbench.log
    finish roundbench
}

# ---- 8 T1 ---------------------------------------------------------------------------------------
begin 8 t1 t1 && {
    run uv run scripts/t1_runs.py sat
    run uv run scripts/t1_runs.py calib
    eta ""
    run uv run scripts/t1_runs.py grid
    run uv run scripts/t1_report.py analyze
    run uv run scripts/t1_report.py tables
    finish t1
}

# ---- 9 T4: its own saturation, then the balanced split's acceptance grid (it decides the design) -----
begin 9 t4-bal t4-bal && {
    run uv run scripts/t4_runs.py sat
    run uv run scripts/t4_runs.py bal
    run uv run scripts/t4_report.py analyze --bal
    run uv run scripts/t4_report.py tables --bal
    run uv run scripts/t4_report.py accept
    grep -m1 -aE 'PASS|FAIL|INCOMPLETE' results/t4/bal/acceptance.md | sed 's/^/ACCEPTANCE: /' || true
    finish t4-bal
}

# ---- 10 T4: the fixed-g grid ----------------------------------------------------------------------
begin 10 t4-grid t4-grid && {
    run uv run scripts/t4_runs.py grid
    run uv run scripts/t4_report.py analyze
    run uv run scripts/t4_report.py tables
    finish t4-grid
}

# ---- 11 T2 latency A/B ------------------------------------------------------------------------------
begin 11 t2ab t2ab && {
    run uv run scripts/t2_runs.py quality
    run uv run scripts/t2_runs.py sat
    run uv run scripts/t2_runs.py grid
    run uv run scripts/t2ab_report.py analyze
    run uv run scripts/t2ab_report.py tables
    finish t2ab
}

# ---- 12 P3: admission control and the single-search tail (w = 1, base index, nprobe 220, c = 3) --------
begin 12 p3 p3 && {
    run uv run scripts/p3_runs.py sat
    run uv run scripts/p3_runs.py calib
    eta ""
    run uv run scripts/p3_runs.py grid
    run uv run scripts/p3_runs.py report
    finish p3
}

# ---- 13 P3: the 1B fan-out stand-in. One question = 113 searches of the 8.8M index (each with another
#        query), merged into the global top 50, on T threads pinned one per CPU of ONEBIT_FANOUT_CPUS.
#        Those CPUs must NOT be isolated: under isolcpus the kernel balances nothing there. -----------------
begin 13 p3-fanout p3-fanout && {
    FANOUT_CPUS=${ONEBIT_FANOUT_CPUS:-10-23}
    T=$(python3 - "$FANOUT_CPUS" "$(cat /sys/devices/system/cpu/isolated 2>/dev/null)" <<'EOF'
import os, sys
def cpus(s):
    out = set()
    for p in filter(None, (x.strip() for x in s.split(","))):
        a, _, b = p.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out
want, isolated = cpus(sys.argv[1]), cpus(sys.argv[2])
if want & isolated:
    sys.exit(f"fan-out CPUs {sorted(want & isolated)} are isolated (isolcpus): set ONEBIT_FANOUT_CPUS to non-isolated CPUs")
if not want <= os.sched_getaffinity(0):
    sys.exit(f"fan-out CPUs {sorted(want - os.sched_getaffinity(0))} are not schedulable here (online, non-isolated)")
print(len(want))
EOF
)
    mkdir -p results/p3 results/raw/p3
    FANOUT=(target/release/fanout --index "$INDEX" --no-verify
            --queries data/workloads/subq/queries.256.f16 --queries-meta data/workloads/subq/queries.meta.json
            --nprobe 220 --kprime 2000 --k 50 --shards 113 --threads "$T" --pin-cpus "$FANOUT_CPUS"
            --questions 2000 --warmup 20 --seed 1)
    for C in 1 2 4; do
        tag=fanout_T$T$([ "$C" = 1 ] || echo "_C$C")
        if [ -f "results/p3/$tag.json" ]; then echo "results/p3/$tag.json exists: skipped"; continue; fi
        run "${FANOUT[@]}" --concurrency "$C" --out "results/p3/$tag.json" --csv "results/raw/p3/$tag.csv"
    done
    finish p3-fanout
}

# The state the machine ended in (a governor or an IRQ that moved during the run would show here).
scripts/cloud/remote_setup.sh --verify > results/machine/verify_at_end.txt 2>&1 || echo "WARNING: the machine is no longer tuned at the end: results/machine/verify_at_end.txt"
if [ "$what" = p3 ]; then
    progress "ALL DONE (p3)  reports: results/p3/report.md results/p3/fanout_T*.json"
else
    progress "ALL DONE  reports: results/t1/report.md results/t4/bal/report.md results/t4/bal/acceptance.md results/t4/report.md results/t2ab/report.md results/p3/report.md"
fi
echo "Pull the results (scripts/cloud/pull.sh <ip>, on the Mac), then DELETE THE SERVER in the provider console: it bills until it is deleted."
