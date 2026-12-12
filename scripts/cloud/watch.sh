#!/usr/bin/env bash
# Watch the run on the server from here.
#
#   scripts/cloud/watch.sh IP        # once: steps done, runs written per grid, the last log lines
#   scripts/cloud/watch.sh IP -f     # follow: every PROGRESS line, failure, saturation and acceptance line
#   scripts/cloud/watch.sh IP -F     # follow the whole log (one line per run)
#
# Exit status of the one-shot form: 0 while running or done, 1 if the last PROGRESS line is a FAIL,
# 2 if nothing is running and the log does not end in ALL DONE (the tmux session died: start run_all.sh again).
set -euo pipefail
KEY=${ONEBIT_SSH_KEY:-$HOME/.ssh/onebit_vultr_ed25519}
REMOTE_DIR=${ONEBIT_REMOTE_DIR:-/root/onebit}
ip=${1:?usage: scripts/cloud/watch.sh IP [-f|-F]}
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "root@$ip")
case ${2:-} in
    -f) exec "${SSH[@]}" "tail -n +1 -F $REMOTE_DIR/results/linux_run.log | grep --line-buffered -aE 'PROGRESS|FAIL|FAILED|refusing|panicked|ACCEPTANCE|saturation:|sat pass|test result|IDENTICAL|WARNING'" ;;
    -F) exec "${SSH[@]}" "tail -n 50 -F $REMOTE_DIR/results/linux_run.log" ;;
    "") ;;
    *) echo "watch.sh: unknown argument '$2'" >&2; exit 2 ;;
esac
out=$("${SSH[@]}" "cd $REMOTE_DIR && scripts/cloud/run_all.sh status; echo; pgrep -f 'scripts/cloud/run_all.sh' >/dev/null && echo RUN_ALL=running || echo RUN_ALL=stopped")
printf '%s\n' "$out"
last=$(printf '%s\n' "$out" | grep -a '^PROGRESS' | tail -n 1 || true)
case $last in
    *status=FAIL*) exit 1 ;;
    *"ALL DONE"*) echo "finished: scripts/cloud/pull.sh $ip, then destroy the server"; exit 0 ;;
esac
case $out in *RUN_ALL=running*) exit 0 ;; *) exit 2 ;; esac
