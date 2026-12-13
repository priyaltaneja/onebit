#!/usr/bin/env bash
# Stage exactly what the Linux bare-metal server needs to run the pending timed
# benchmarks (scripts/cloud/README.md), and optionally push it.
#
#   scripts/cloud/bundle.sh --dry-run        # list the contents and the size; writes nothing
#   scripts/cloud/bundle.sh                  # build the stage: target/cloud_bundle/onebit/
#   scripts/cloud/bundle.sh --push IP        # build it, then rsync it to root@IP:/root/onebit/
#   scripts/cloud/bundle.sh --push-only IP   # rsync an existing stage (resumes a broken upload)
#
# The stage is the server's repository root:
#
#   code   a clone of this repository at HEAD (with .git, so every run summary
#          carries the commit), checked out WITHOUT results/ (sparse checkout:
#          the Mac's committed results stay here and cannot mix with Linux
#          ones), plus the working tree's uncommitted changes outside results/
#          and data/ (modified and untracked files; listed in CLOUD_BUNDLE.json,
#          the diff in cloud_overlay.patch). With uncommitted changes to
#          tracked files the Linux records say `<sha>-dirty`; commit first if
#          they should not.
#   data   hard links (no copy) to the files the drivers name:
#            data/index/msmarco_n2200_s1.2_b6               T1, T4, T2 base arm (nprobe 220); P3 (p3_runs.py and
#                                                           the fanout binary need only this index and
#                                                           data/workloads/subq/queries.256.f16 + meta)
#            data/index/msmarco_n2200_s1.2_b6_r0.10_soar    T2 arm: beta 0.10 SOAR (nprobe 200),
#                                                           the best configuration inside the budget
#                                                           (docs/results/t2.md); the arrays that are
#                                                           byte-identical to the base index (tier2.u8,
#                                                           1.7 GB, and three small ones; same size and
#                                                           xxh64 in both manifests) are not sent twice:
#                                                           data/DEDUP.tsv lists them and
#                                                           remote_setup.sh hard-links them on the server
#            data/workloads/subq/{queries.256.f16,queries.meta.json,{trecrag,bcp}.w{4,8,16}.tasks.jsonl}
#            data/workloads/shuffled/subq-{trecrag,bcp}.w{4,8,16}.tasks.jsonl     (T4 controls, roundbench)
#            data/workloads/t1/{trecrag,bcp}.wmix.tasks.jsonl                    (T1 mixed-width cells)
#            data/msmarco/gt/{subq,dev}.d256.top100.{ivecs,fvecs,json}           (truth: the recall columns)
#            data/msmarco/emb/queries/{dev.256.f16,dev.ids,meta.json}            (T2: recall on the matching set)
#   reference/mac/subq.p220.k2000.ivecs    the Mac's (NEON) top-50 ids at the operating point, for the
#                                          cross-architecture check of P2 (run_all.sh compares the AVX2 ids)
#
# Not included: the 18 GB of embeddings, every other index, the Mac's results/
# (run directories, frozen saturation / deadline files: the server starts clean).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD

KEY=${ONEBIT_SSH_KEY:-$HOME/.ssh/onebit_vultr_ed25519}
REMOTE_DIR=${ONEBIT_REMOTE_DIR:-/root/onebit}
STAGE=$ROOT/target/cloud_bundle/onebit
BASE_INDEX=data/index/msmarco_n2200_s1.2_b6
T2_INDEX=${ONEBIT_T2_INDEX:-data/index/msmarco_n2200_s1.2_b6_r0.10_soar}

mode=build ip=
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) mode=dry ;;
        --push) mode=push; ip=${2:?--push needs the server IP}; shift ;;
        --push-only) mode=push-only; ip=${2:?--push-only needs the server IP}; shift ;;
        -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
        *) echo "bundle.sh: unknown argument '$1'" >&2; exit 2 ;;
    esac
    shift
done

push() {
    [ -f "$KEY" ] || { echo "bundle.sh: no SSH key at $KEY (ONEBIT_SSH_KEY)" >&2; exit 1; }
    [ -d "$STAGE/.git" ] || { echo "bundle.sh: no stage at $STAGE; run without --push-only first" >&2; exit 1; }
    echo "pushing $STAGE/ to root@$ip:$REMOTE_DIR/ (resumable: run again with --push-only $ip after a broken upload)"
    ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "root@$ip" \
        "command -v rsync >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync); mkdir -p '$REMOTE_DIR'"
    # -rlpt, not -a: files arrive owned by root. No --delete: results on the server survive a second push.
    rsync -rlpt --partial --stats -e "ssh -i $KEY -o StrictHostKeyChecking=accept-new" "$STAGE/" "root@$ip:$REMOTE_DIR/"
    echo
    echo "pushed. Next, on the server (scripts/cloud/README.md):"
    echo "  ssh -i $KEY root@$ip"
    echo "  cd $REMOTE_DIR && scripts/cloud/remote_setup.sh"
}

if [ "$mode" = push-only ]; then push; exit 0; fi

# ---- the data files, from the drivers' constants ------------------------------
data_files() {
    local f s w
    for f in "$BASE_INDEX"/* "$T2_INDEX"/*; do echo "$f"; done
    echo data/workloads/subq/queries.256.f16
    echo data/workloads/subq/queries.meta.json
    for s in trecrag bcp; do
        for w in 4 8 16; do
            echo "data/workloads/subq/$s.w$w.tasks.jsonl"
            echo "data/workloads/shuffled/subq-$s.w$w.tasks.jsonl"
        done
        echo "data/workloads/t1/$s.wmix.tasks.jsonl"
    done
    for s in subq dev; do
        for f in ivecs fvecs json; do echo "data/msmarco/gt/$s.d256.top100.$f"; done
    done
    echo data/msmarco/emb/queries/dev.256.f16
    echo data/msmarco/emb/queries/dev.ids
    echo data/msmarco/emb/queries/meta.json
}

# T2-index arrays identical to the base index's (same file name, size and xxh64 in the manifests).
dedup_list() {
    python3 - "$BASE_INDEX" "$T2_INDEX" <<'EOF'
import json, os, sys
base, t2 = sys.argv[1:3]
a = json.load(open(f"{base}/manifest.json"))["arrays"]
b = json.load(open(f"{t2}/manifest.json"))["arrays"]
for k, v in sorted(b.items()):
    u = a.get(k)
    if u and u["file"] == v["file"] and u["bytes"] == v["bytes"] and u["xxh64"] == v["xxh64"] \
            and os.path.getsize(f"{base}/{u['file']}") == os.path.getsize(f"{t2}/{v['file']}"):
        print(f"{base}/{u['file']}\t{t2}/{v['file']}")
# centroids.fvecs is an extra without a checksum: identical when centroids.f32 is.
if a["centroids"]["xxh64"] == b["centroids"]["xxh64"] and all(os.path.exists(f"{d}/centroids.fvecs") for d in (base, t2)) \
        and os.path.getsize(f"{base}/centroids.fvecs") == os.path.getsize(f"{t2}/centroids.fvecs"):
    print(f"{base}/centroids.fvecs\t{t2}/centroids.fvecs")
EOF
}

# The mixed-width T1 files are derived (scripts/t1_runs.py builds them on first use); make sure they exist.
python3 - <<'EOF'
import sys
sys.path.insert(0, "scripts")
import t1_runs
for src in t1_runs.SOURCES:
    t1_runs.tasks_file(src, "mix")
EOF

DEDUP=$(dedup_list)
skip_list=$(printf '%s\n' "$DEDUP" | cut -f2)
missing=0 total=0 n=0
listing=""
while IFS= read -r f; do
    [ -f "$f" ] || { echo "bundle.sh: MISSING $f" >&2; missing=1; continue; }
    if printf '%s\n' "$skip_list" | grep -qxF "$f"; then continue; fi
    sz=$(stat -f %z "$f" 2>/dev/null || stat -c %s "$f")
    total=$((total + sz)); n=$((n + 1))
    listing+=$(printf '%12d  %s' "$sz" "$f")$'\n'
done < <(data_files)
[ "$missing" = 0 ] || exit 1

REF_SRC=results/raw/t1/quality/subq.p220.k2000.ivecs
ref_note="(not found: the cross-architecture id check will be skipped)"
if [ -f "$REF_SRC" ]; then
    sz=$(stat -f %z "$REF_SRC" 2>/dev/null || stat -c %s "$REF_SRC")
    total=$((total + sz)); ref_note="$sz bytes"
fi

head_sha=$(git rev-parse --short HEAD)
# Uncommitted changes that go with the code: modified / untracked (not ignored) files outside results/ and data/.
overlay=$( (git ls-files -m; git ls-files -o --exclude-standard) | grep -v -e '^results/' -e '^data/' | sort -u || true)
deleted=$(git ls-files -d | grep -v -e '^results/' -e '^data/' || true)
code_bytes=$(git archive HEAD -- . ':(exclude)results' | wc -c | tr -d ' ')
git_bytes=$(du -sk .git | cut -f1)

echo "== onebit cloud bundle (HEAD $head_sha) =="
echo "code: git archive of HEAD without results/: $(awk -v b="$code_bytes" 'BEGIN { printf "%.1f MB", b / 1e6 }') uncompressed, + .git $(awk -v k="$git_bytes" 'BEGIN { printf "%.0f MB", k / 1024 }')"
echo "uncommitted files overlaid on it ($(printf '%s\n' "$overlay" | grep -c . || true)):"
printf '%s\n' "$overlay" | sed 's/^/    /'
[ -z "$deleted" ] || { echo "deleted in the working tree (removed from the stage):"; printf '%s\n' "$deleted" | sed 's/^/    /'; }
echo "data files ($n):"
printf '%s' "$listing" | sed 's/^/  /'
echo "not sent twice (identical to the base index; hard-linked on the server by remote_setup.sh):"
printf '%s\n' "$DEDUP" | awk -F'\t' '{ print "    " $2 "  =  " $1 }'
echo "reference/mac/subq.p220.k2000.ivecs: $ref_note"
echo "excluded: results/ (the Mac's runs, saturation and deadline files), data/msmarco/emb (18 GB), every other index"
awk -v d="$total" -v c="$code_bytes" -v g="$git_bytes" 'BEGIN {
    printf "TOTAL to upload: %.2f GB (data %.2f GB + code and .git %.0f MB)\n", (d + c + g * 1024) / 1e9, d / 1e9, (c + g * 1024) / 1e6
    printf "  upload time: ~%.0f min at 20 Mbit/s, ~%.0f min at 100 Mbit/s\n", (d + c) * 8 / 20e6 / 60, (d + c) * 8 / 100e6 / 60 }'

[ "$mode" != dry ] || { echo "(dry run: nothing written)"; exit 0; }

# ---- build the stage --------------------------------------------------------
case $STAGE in "$ROOT"/target/cloud_bundle/onebit) ;; *) echo "bundle.sh: refusing to rebuild a stage at $STAGE" >&2; exit 1 ;; esac
rm -rf "$STAGE"
mkdir -p "$(dirname "$STAGE")"
git clone -q --no-checkout --no-hardlinks "$ROOT" "$STAGE"
git -C "$STAGE" remote remove origin
git -C "$STAGE" sparse-checkout set --no-cone '/*' '!/results/'
git -C "$STAGE" checkout -q --detach "$(git rev-parse HEAD)"
[ -z "$(git -C "$STAGE" status --porcelain --untracked-files=no)" ] || { echo "bundle.sh: the fresh stage is not clean" >&2; exit 1; }
[ ! -e "$STAGE/results" ] || { echo "bundle.sh: results/ was checked out into the stage" >&2; exit 1; }

printf '%s\n' "$overlay" | while IFS= read -r f; do
    [ -n "$f" ] && [ -f "$f" ] || continue
    mkdir -p "$STAGE/$(dirname "$f")"
    cp -p "$f" "$STAGE/$f"
done
printf '%s\n' "$deleted" | while IFS= read -r f; do [ -z "$f" ] || rm -f "$STAGE/$f"; done
git diff HEAD -- . ':(exclude)results' ':(exclude)data' > "$STAGE/cloud_overlay.patch"

link() {  # hard link (same volume: no copy); a copy if the link fails
    mkdir -p "$(dirname "$2")"
    ln "$1" "$2" 2>/dev/null || cp -p "$1" "$2"
}
while IFS= read -r f; do
    if printf '%s\n' "$skip_list" | grep -qxF "$f"; then continue; fi
    link "$f" "$STAGE/$f"
done < <(data_files)
printf '%s\n' "$DEDUP" > "$STAGE/data/DEDUP.tsv"
[ ! -f "$REF_SRC" ] || link "$REF_SRC" "$STAGE/reference/mac/subq.p220.k2000.ivecs"

python3 - "$STAGE" "$head_sha" "$total" <<EOF
import json, subprocess, sys, time
stage, sha, data_bytes = sys.argv[1:4]
overlay = """$overlay""".split()
json.dump({
    "built": time.strftime("%Y-%m-%d %H:%M:%S"), "head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "head_short": sha, "overlay_files": overlay, "overlay_patch": "cloud_overlay.patch (git diff HEAD; untracked files are whole)",
    "tracked_files_modified": bool(subprocess.run(["git", "-C", stage, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()),
    "data_bytes": int(data_bytes), "base_index": "$BASE_INDEX", "t2_index": "$T2_INDEX",
    "results": "not included: the server starts with an empty results/",
}, open(f"{stage}/CLOUD_BUNDLE.json", "w"), indent=1)
EOF
echo
echo "stage built: $STAGE  (git: $(cd "$STAGE" && git rev-parse --short HEAD)$([ -z "$(git -C "$STAGE" status --porcelain --untracked-files=no)" ] || echo -dirty))"

if [ "$mode" = push ]; then push; else echo "push it with: scripts/cloud/bundle.sh --push-only <ip>"; fi
