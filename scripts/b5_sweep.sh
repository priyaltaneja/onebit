#!/bin/sh
# B5 search sweeps on the saved MS MARCO indexes (no rebuild). One thread,
# closed loop; recall and work counters are deterministic, times are not.
#   sh scripts/b5_sweep.sh              # every index under data/index/ that exists
#   sh scripts/b5_sweep.sh NAME ...     # only these (directory names under data/index/)
# Result lines go to results/runs.jsonl with "tag":"b5"; the top-50 of every
# configuration to results/raw/b5/runs/<index>.p<nprobe>.k<k'>.ivecs.
set -e
cd "$(dirname "$0")/.."
G=data/msmarco/gt
Q=data/msmarco/emb/queries
mkdir -p results/raw/b5/runs
[ $# -gt 0 ] || set -- msmarco_n880_s1.2_b6 msmarco_n2200_s1.2_b6 msmarco_n8800_s1.2_b6 \
    msmarco_n2200_s1.05_b6 msmarco_n2200_s1.5_b6 msmarco_n2200_sinf_b6 msmarco_n2200_s1.2_b8 msmarco_n2200_s1.2_b5
for name in "$@"; do
  [ -f data/index/$name/manifest.json ] || { echo "no index $name, skipped"; continue; }
  # The grid: the brief's nprobe 8..128 and k' 200/500/1000, extended upwards
  # because nothing below nprobe 256 of 2,200 reaches recall@50 = 0.95 on dev;
  # the main partition (slack 1.2, every tier-2 width) gets two intermediate
  # probe counts and k' = 2000. NP=... / KPRIME=... override.
  case $name in
    *n880_*)        np=8,16,32,64,128,256;                 kp=200,500,1000 ;;
    *n8800_*)       np=8,16,32,64,128,256,512,1024,2048;   kp=200,500,1000 ;;
    *n2200_s1.2_*)  np=8,16,32,64,128,192,256,384,512;     kp=200,500,1000,2000 ;;
    *)              np=8,16,32,64,128,256,512;             kp=200,500,1000 ;;
  esac
  np=${NP:-$np}; kp=${KPRIME:-$kp}
  ./target/release/bench index --index data/index/$name \
    --queries $Q/dev.256.f16 --qids $Q/dev.ids \
    --truth $G/dev.d256.top100.ivecs --truth-scores $G/dev.d256.top100.fvecs \
    --truth-alt $G/dev.d768.top100.ivecs --truth-alt-scores $G/dev.d768.top100.fvecs \
    --nprobe $np --kprime $kp \
    --out-ids results/raw/b5/runs/$name.ivecs --tag ${TAG:-b5} 2>&1 | tee results/raw/b5/sweep_$name.log
done
