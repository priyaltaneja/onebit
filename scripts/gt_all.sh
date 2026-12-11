#!/bin/sh
# Ground truth and exact baselines on the full 8.84M base (milestone 5b), start
# to finish. Safe to rerun: finished sets are skipped and an interrupted pass
# resumes from its checkpoint.
#
#   sh scripts/gt_all.sh          # needs emb/base768.f16 and emb/base256.f16
#   sh scripts/gt_all.sh --wait   # first wait for the base embedding run to finish
#
# Time on an idle M5 laptop, from scratch (docs/groundtruth.md): 768-d ~4 min,
# 256-d MS MARCO sets ~9 min, checks and baselines ~1 min, 256-d drg + subq
# ~19 min. Three to four times longer if the machine is busy.
set -eu
cd "$(dirname "$0")/.."
EMB=data/msmarco/emb

if [ "${1:-}" = "--wait" ]; then
    # embed.py writes meta.json after both base files are in place.
    while [ ! -f $EMB/meta.json ]; do sleep 60; done
fi
for f in base768.f16 base256.f16; do
    [ -f $EMB/$f ] || { echo "$EMB/$f is missing: the base embedding run has not finished" >&2; exit 1; }
done

uv run scripts/gt.py --dim 768 --sets dev,dl19,dl20,label
uv run scripts/gt.py --dim 256 --sets dev,dl19,dl20,label,load
uv run scripts/gt_check.py final
uv run scripts/eval_run.py baselines
# Lower priority, and two thirds of all the work: the agent-workload query sets.
uv run scripts/gt.py --dim 256 --sets subq,drg
uv run scripts/gt_check.py final
