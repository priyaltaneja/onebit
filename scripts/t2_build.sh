#!/bin/sh
# T2 builds: boundary replication on the B5 default partition (nlist 2,200,
# slack 1.2, 6-bit residual tier 2). One build at a time (16 GB machine).
#   sh scripts/t2_build.sh                       # beta 0.10 first, then 0.05 and 0.15; closest and soar
#   sh scripts/t2_build.sh 0.10:closest ...      # only these
# Each build reuses the home partition of data/index/msmarco_n2200_s1.2_b6
# (--reuse-partition + --replicate: no k-means, one scoring pass, an encode),
# so centroids, anchors, home lists and tier 2 are byte-identical to the
# baseline and only the copies differ. Logs: results/raw/t2/build_<name>.log.
set -e
cd "$(dirname "$0")/.."
BASE=data/index/msmarco_n2200_s1.2_b6
mkdir -p results/raw/t2
[ $# -gt 0 ] || set -- 0.10:closest 0.10:soar 0.05:closest 0.05:soar 0.15:closest 0.15:soar
for spec in "$@"; do
  beta=${spec%%:*}; rule=${spec##*:}
  name=msmarco_n2200_s1.2_b6_r${beta}_${rule}
  [ -f data/index/$name/manifest.json ] && { echo "$name exists, skipped"; continue; }
  /usr/bin/time -l ./target/release/build-index --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json \
    --reuse-partition $BASE --replicate $beta --second-list $rule --tier2-bits 6 \
    --out data/index/$name > results/raw/t2/build_$name.log 2>&1
  tail -3 results/raw/t2/build_$name.log | head -1
done
echo done > results/raw/t2/build_chain.done
