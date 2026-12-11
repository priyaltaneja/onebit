#!/bin/sh
# T2 search sweeps on the replicated MS MARCO indexes and the B5 baseline
# (no rebuild). One thread per index, closed loop. Recall, routing recall,
# codes scanned and duplicate counts are deterministic and are the result;
# the times in these logs are NOT (several sweeps share the machine).
#   sh scripts/t2_sweep.sh                 # baseline + every data/index/*_r<beta>_<rule>
#   sh scripts/t2_sweep.sh NAME ...        # only these (directory names under data/index/)
#   NP=... KPRIME=... WIDEN=... TAG=...    # overrides
# Result lines: results/runs.jsonl with "tag":"t2"; top-50 per configuration:
# results/raw/t2/runs/<index>.p<nprobe>.k<k'>.ivecs; logs: results/raw/t2/sweep_<index>.log.
set -e
cd "$(dirname "$0")/.."
G=data/msmarco/gt
Q=data/msmarco/emb/queries
mkdir -p results/raw/t2/runs
[ $# -gt 0 ] || set -- msmarco_n2200_s1.2_b6 $(cd data/index && ls -d msmarco_n2200_s1.2_b6_r* 2>/dev/null)
np=${NP:-32,64,96,128,160,192,224,256}; kp=${KPRIME:-1000,2000}
for name in "$@"; do
  [ -f data/index/$name/manifest.json ] || { echo "no index $name, skipped"; continue; }
  suffix=${WIDEN:+.w$WIDEN}
  ./target/release/bench index --index data/index/$name \
    --queries $Q/dev.256.f16 --qids $Q/dev.ids \
    --truth $G/dev.d256.top100.ivecs --truth-scores $G/dev.d256.top100.fvecs \
    --truth-alt $G/dev.d768.top100.ivecs --truth-alt-scores $G/dev.d768.top100.fvecs \
    --nprobe $np --kprime $kp ${WIDEN:+--widen $WIDEN} \
    --out-ids results/raw/t2/runs/$name$suffix.ivecs --tag ${TAG:-t2} >> results/raw/t2/sweep_$name$suffix.log 2>&1
  echo "$name$suffix done"
done
