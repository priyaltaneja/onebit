# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Routing recall of a saved index (B5): which share of each query's exact
top-k sits in the best `nprobe` lists, by centroid score. This is the ceiling
of any (k', tier-2) setting at that nprobe: a neighbour in an unprobed list
cannot be returned.

  uv run scripts/routing_recall.py data/index/msmarco_n2200_s1.2_b6 --set dev [--k 50] [--json OUT]

Reads `centroids.f32` and `list_of.u32` (64-byte header, then the values;
docs/engine/index_format.md) and the 256-d truth of the query set. For every
(query, true neighbour) it computes the *rank* of the neighbour's list in the
query's centroid ordering; routing recall at nprobe p is the share of ranks
below p. Also reports the codes scanned at each p and, per query, the
smallest p that covers 95% of its top-k (the label of PLAN §2.5's learned
budget).

With boundary replication (T2, format version 2) a vector may be stored in a
second list; it then counts as reachable when either list is probed, i.e. its
rank is the better of the two. The copies are found from `ids.u32`: a position
of list c is a copy when `list_of[id] != c`. `bench index` prints the same
number per configuration ("route")."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt import GT, load_queries  # noqa: E402

HEADER = 64


def arr(d: Path, name: str, dtype: str) -> np.ndarray:
    return np.fromfile(d / name, dtype=dtype, offset=HEADER)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", type=Path)
    ap.add_argument("--set", default="dev")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--nprobe", default="1,2,4,8,16,32,64,128,256,512,1024")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    man = json.loads((a.index / "manifest.json").read_text())
    nlist, dim = man["nlist"], man["dim"]
    cent = arr(a.index, "centroids.f32", "<f4").reshape(nlist, dim)
    list_of = arr(a.index, "list_of.u32", "<u4")
    sizes = np.diff(arr(a.index, "offsets.u64", "<u8")).astype(np.int64)
    # second[id] = the list of the vector's copy, or -1 (always, without replication).
    second = None
    if man.get("total_codes", man["n"]) != man["n"]:
        ids = arr(a.index, "ids.u32", "<u4").astype(np.int64)
        lists = np.repeat(np.arange(nlist, dtype=np.int64), sizes)
        is_copy = list_of[ids] != lists
        second = np.full(len(list_of), -1, dtype=np.int64)
        second[ids[is_copy]] = lists[is_copy]
        print(f"boundary replication: {int(is_copy.sum())} copies ({100 * is_copy.sum() / len(list_of):.2f}% of n)")
    q, _ = load_queries(a.set, dim)
    g = np.fromfile(GT / f"{a.set}.d{dim}.top100.ivecs", dtype="<i4")
    truth = g.reshape(-1, g[0] + 1)[:, 1 : 1 + a.k]
    nq = len(q)

    ranks = np.empty((nq, a.k), dtype=np.int32)      # rank of each true neighbour's list
    cum = None
    probes = [p for p in (int(x) for x in a.nprobe.split(",")) if p <= nlist]
    codes = np.zeros((nq, len(probes)), dtype=np.int64)
    for s in range(0, nq, 1024):
        sc = q[s : s + 1024] @ cent.T
        # Score descending, ties by lower list index: the engine's order.
        order = np.lexsort((np.broadcast_to(np.arange(nlist), sc.shape), -sc), axis=1)
        rank_of = np.empty_like(order)
        np.put_along_axis(rank_of, order, np.broadcast_to(np.arange(nlist), order.shape), axis=1)
        t = truth[s : s + 1024]
        ranks[s : s + 1024] = np.take_along_axis(rank_of, list_of[t].astype(np.int64), axis=1)
        if second is not None:
            # Reachable through the home list or the copy: the better rank.
            copy = second[t]
            copy_rank = np.take_along_axis(rank_of, np.maximum(copy, 0), axis=1)
            ranks[s : s + 1024] = np.where(copy >= 0, np.minimum(ranks[s : s + 1024], copy_rank), ranks[s : s + 1024])
        cum = np.cumsum(sizes[order], axis=1)
        codes[s : s + 1024] = cum[:, [p - 1 for p in probes]]

    need = int(np.ceil(0.95 * a.k))                    # neighbours that must be covered
    p95 = np.sort(ranks, axis=1)[:, need - 1] + 1      # smallest p covering 95% of the top-k
    out = {"index": str(a.index), "fingerprint": man["fingerprint"], "nlist": nlist, "slack": man["slack"],
           "set": a.set, "queries": nq, "k": a.k, "rows": [],
           "min_nprobe_for_95pct": {f"p{x}": int(np.percentile(p95, x)) for x in (50, 90, 99)} | {"mean": float(p95.mean()), "max": int(p95.max())}}
    print(f"{a.index}  nlist {nlist}  slack {man['slack']}  {a.set}: {nq} queries, routing recall@{a.k}")
    print(f"{'nprobe':>7} {'% lists':>8} {'routing':>8} {'rob.9':>6} {'worst1%':>8} {'codes':>9} {'% corpus':>9}")
    worst = max(1, round(nq * 0.01))
    for j, p in enumerate(probes):
        r = (ranks < p).mean(axis=1)
        row = {"nprobe": p, "routing_recall": float(r.mean()), "robustness_0.9": float((r >= 0.9).mean()),
               "worst_1pct": float(np.sort(r)[:worst].mean()), "codes_mean": float(codes[:, j].mean()),
               "codes_p99": int(np.percentile(codes[:, j], 99))}
        out["rows"].append(row)
        print(f"{p:>7} {100 * p / nlist:>8.2f} {row['routing_recall']:>8.4f} {row['robustness_0.9']:>6.3f} {row['worst_1pct']:>8.3f} "
              f"{row['codes_mean']:>9.0f} {100 * row['codes_mean'] / len(list_of):>9.2f}")
    m = out["min_nprobe_for_95pct"]
    print(f"smallest nprobe covering 95% of a query's top-{a.k}: p50 {m['p50']}  p90 {m['p90']}  p99 {m['p99']}  mean {m['mean']:.1f}  max {m['max']}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
