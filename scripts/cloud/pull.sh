#!/usr/bin/env bash
# Copy the server's results back, into a place of their own: Linux results never
# land in results/t1, results/t4 … next to the Mac's.
#
#   scripts/cloud/pull.sh IP          # reports, points, run summaries, saturation / deadline files,
#                                     # machine_state.json, test and benchmark logs, linux_run.log
#   scripts/cloud/pull.sh IP --raw    # also the per-sub-query CSVs (several GB)
#
#   server results/<x>      ->  results/linux/<x>        (x = t1, t4, t2ab, p2, p3, machine, …)
#   server results/raw/<x>  ->  results/raw/linux/<x>    (gitignored here, as results/raw is: quality ids and
#                                                         logs; the CSVs only with --raw)
#
# Safe to run while run_all.sh is still going (it only reads), and again later: rsync sends what changed.
# The reports name their CSVs relative to the server's repository; to re-analyse locally, pull with --raw
# and point the analysis at results/raw/linux.
set -euo pipefail
cd "$(dirname "$0")/../.."
KEY=${ONEBIT_SSH_KEY:-$HOME/.ssh/onebit_vultr_ed25519}
REMOTE_DIR=${ONEBIT_REMOTE_DIR:-/root/onebit}
ip=${1:?usage: scripts/cloud/pull.sh IP [--raw]}
raw=${2:-}
[ -z "$raw" ] || [ "$raw" = --raw ] || { echo "pull.sh: unknown argument '$raw'" >&2; exit 2; }
[ -f "$KEY" ] || { echo "pull.sh: no SSH key at $KEY (ONEBIT_SSH_KEY)" >&2; exit 1; }
SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new"

mkdir -p results/linux results/raw/linux
rsync -rlptz --exclude '/raw/' --exclude '/.done/' --exclude '.run_all.lock' -e "$SSH" "root@$ip:$REMOTE_DIR/results/" results/linux/
csv=(--exclude '*.csv')
[ "$raw" != --raw ] || csv=()
rsync -rlptz ${csv[@]+"${csv[@]}"} -e "$SSH" "root@$ip:$REMOTE_DIR/results/raw/" results/raw/linux/ || echo "pull.sh: no results/raw on the server yet"
# What was run: the bundle's manifest and the uncommitted diff it carried.
rsync -rlptz -e "$SSH" "root@$ip:$REMOTE_DIR/CLOUD_BUNDLE.json" "root@$ip:$REMOTE_DIR/cloud_overlay.patch" results/linux/ 2>/dev/null || true

echo
echo "pulled into results/linux ($(du -sh results/linux | cut -f1)) and results/raw/linux ($(du -sh results/raw/linux | cut -f1))"
grep -a 'PROGRESS' results/linux/linux_run.log 2>/dev/null | tail -n 3 || true
for f in t1/report.md t4/bal/report.md t4/bal/acceptance.md t4/report.md t2ab/report.md p3/report.md p3/fanout_T14.json machine_state.json p2/cargo_test.log p2/kernelbench.txt; do
    [ -f "results/linux/$f" ] && echo "  have     results/linux/$f" || echo "  MISSING  results/linux/$f"
done
if grep -aq 'ALL DONE' results/linux/linux_run.log 2>/dev/null; then
    echo
    echo "run_all.sh has finished and the results are here. DESTROY THE SERVER NOW (provider console > the server > Delete):"
    echo "a stopped bare-metal server is still billed; only a deleted one is not."
else
    echo
    echo "run_all.sh has not finished (no 'ALL DONE' in the log): pull again later. The server keeps billing until it is destroyed."
fi
