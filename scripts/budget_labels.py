# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Labels and raw inputs for the learned probe budget (T3, PLAN §2.5 step 2).

  uv run scripts/budget_labels.py [data/index/msmarco_n2200_s1.2_b6] [--out data/budget]

For each query set (label = training, dev and subq = evaluation only) this
routes every query against the index's unit centroids exactly as the engine
does (score = <q256, centroid>, f32; best first, ties by lower list number)
and stores, per query:

  scores   (nq, H)   f32   the H = 512 best centroid scores, best first
  codes    (nq, H)   i32   codes scanned if the best p lists are probed (p = 1..H)
  hits     (nq, H)   u8    how many of the exact 256-d top-50 are in the best p lists
  ranks    (nq, 50)  i16   0-based rank of each true neighbour's list (uncapped)
  ratio    (nq,)     f32   prefix-norm ratio ||q768[:256]|| / ||q768||
  need_XX  (nq,)     i16   label: smallest p with routing recall >= 0.XX,
                           censored at P_CAP (need = P_CAP and cens_XX = True)
  cens_XX  (nq,)     bool

Routing recall of a query at p is hits[p-1] / 50. "recall >= t" means
hits >= ceil(50 t): 48 / 49 / 50 neighbours for t = 0.95 / 0.97 / 0.99.

For the label set it also writes `keep` (bool): False for a query removed by
the paraphrase / leakage filter (cosine >= 0.98, in the 256-d or the 768-d
embedding, to an earlier label query or to any query of dev, subq, drg or
the load pool), and checks that the label qids are disjoint from the load
pool's and from dev's.

Output: <out>/<set>.npz and <out>/labels.json (statistics).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt import EMB, GT, MS, ROOT, load_queries, query_path  # noqa: E402

H = 512            # feature horizon = p_cap: routing sorts this many lists
P_CAP = 512
K = 50
THRESH = {"95": 48, "97": 49, "99": 50}   # neighbours of 50 that must be covered
DUP_COS = 0.98


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def read_fvecs(p: Path) -> np.ndarray:
    a = np.fromfile(p, dtype="<i4")
    d = int(a[0])
    return a.reshape(-1, d + 1)[:, 1:].copy().view("<f4")


def q768(name: str) -> np.ndarray:
    return np.frombuffer(query_path(name, 768).read_bytes(), dtype="<f2").reshape(-1, 768).astype(np.float32)


def route(name: str, cent: np.ndarray, list_of: np.ndarray, sizes: np.ndarray) -> dict:
    nlist, dim = cent.shape
    q, sha = load_queries(name, dim)
    g = np.fromfile(GT / f"{name}.d{dim}.top100.ivecs", dtype="<i4")
    truth = g.reshape(-1, g[0] + 1)[:, 1 : 1 + K]
    nq = len(q)
    assert len(truth) == nq, (name, len(truth), nq)
    scores = np.empty((nq, H), np.float32)
    codes = np.empty((nq, H), np.int32)
    ranks = np.empty((nq, K), np.int16)
    idx = np.arange(nlist)
    for s in range(0, nq, 1024):
        sc = q[s : s + 1024] @ cent.T
        # Score descending, ties by lower list number: the engine's order.
        order = np.lexsort((np.broadcast_to(idx, sc.shape), -sc), axis=1)
        rank_of = np.empty_like(order)
        np.put_along_axis(rank_of, order, np.broadcast_to(idx, order.shape), axis=1)
        ranks[s : s + 1024] = np.take_along_axis(rank_of, list_of[truth[s : s + 1024]].astype(np.int64), axis=1)
        top = order[:, :H]
        scores[s : s + 1024] = np.take_along_axis(sc, top, axis=1)
        codes[s : s + 1024] = np.cumsum(sizes[top], axis=1)
    # hits[q, p-1] = number of true neighbours whose list has rank < p
    hits = np.zeros((nq, H + 1), np.int16)
    r = np.minimum(ranks, H)                       # ranks >= H never count within the horizon
    np.add.at(hits, (np.repeat(np.arange(nq), K), r.ravel()), 1)
    hits = np.cumsum(hits[:, :H], axis=1).astype(np.uint8)
    out = {"scores": scores, "codes": codes, "hits": hits, "ranks": ranks}
    srt = np.sort(ranks, axis=1)
    for tag, n in THRESH.items():
        need = srt[:, n - 1].astype(np.int32) + 1  # uncensored smallest p
        out[f"needraw_{tag}"] = need.astype(np.int16)
        out[f"need_{tag}"] = np.minimum(need, P_CAP).astype(np.int16)
        out[f"cens_{tag}"] = need > P_CAP
    v = q768(name)
    assert len(v) == nq
    # f32, sequential-order-insensitive enough: sum of 256 / 768 squares.
    out["ratio"] = (np.sqrt((v[:, :dim] ** 2).sum(axis=1, dtype=np.float32))
                    / np.sqrt((v**2).sum(axis=1, dtype=np.float32))).astype(np.float32)
    out["query_sha1"] = np.array(sha)
    return out


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def max_cos(a: np.ndarray, b: np.ndarray, strictly_earlier: bool = False) -> np.ndarray:
    """For each row of a, the largest cosine to a row of b (to an earlier row of a if `strictly_earlier`)."""
    out = np.full(len(a), -1.0, np.float32)
    for s in range(0, len(a), 2048):
        c = a[s : s + 2048] @ b.T
        if strictly_earlier:
            ii = np.arange(s, min(s + 2048, len(a)))
            c[np.arange(len(b))[None, :] >= ii[:, None]] = -1.0
        out[s : s + 2048] = c.max(axis=1)
    return out


def dedup() -> tuple[np.ndarray, dict]:
    """keep[i] for the label queries, and the counts."""
    stats: dict = {"threshold_cosine": DUP_COS, "rule": "removed if cosine >= threshold in the 256-d or the 768-d embedding"}
    lab = {d: unit(load_queries("label", d)[0]) if d == 256 else unit(q768("label")) for d in (256, 768)}
    n = len(lab[256])
    drop = np.zeros(n, bool)
    why = {}
    for other in ("label", "dev", "subq", "drg", "load"):
        flag = {}
        for d in (256, 768):
            if other == "label":
                m = max_cos(lab[d], lab[d], strictly_earlier=True)
            else:
                o = unit(load_queries(other, 256)[0]) if d == 256 else unit(q768(other))
                m = max_cos(lab[d], o)
            flag[d] = m >= DUP_COS
        either = flag[256] | flag[768]
        why[other] = {"d256": int(flag[256].sum()), "d768": int(flag[768].sum()), "either": int(either.sum())}
        log(f"dedup label vs {other}: {why[other]}")
        drop |= either
    stats["near_duplicates_of"] = why
    stats["removed"] = int(drop.sum())
    stats["kept"] = int((~drop).sum())
    stats["note"] = ("label vs label removes the later query of a pair; the per-set counts overlap, `removed` is the union")
    return ~drop, stats


def id_checks() -> dict:
    ids = lambda p: [int(x) for x in Path(p).read_text().split()]
    lab = ids(EMB / "queries" / "label.ids")
    load = ids(EMB / "queries" / "load.ids")
    dev = ids(EMB / "queries" / "dev.ids")
    split_lab = ids(MS / "splits" / "train.label.ids")
    split_load = ids(MS / "splits" / "train.load.ids")
    out = {
        "label_qids": len(lab), "label_qids_unique": len(set(lab)),
        "load_qids": len(load), "load_qids_unique": len(set(load)),
        "label_and_load_shared_qids": len(set(lab) & set(load)),
        "label_and_dev_shared_qids": len(set(lab) & set(dev)),
        "label_ids_equal_split_file": lab == split_lab,
        "load_ids_equal_split_file": load == split_load,
    }
    assert out["label_and_load_shared_qids"] == 0, "label and load pool share qids"
    assert out["label_and_dev_shared_qids"] == 0
    return out


def dist(x: np.ndarray) -> dict:
    return {"mean": float(x.mean()), **{f"p{p}": int(np.percentile(x, p)) for p in (10, 25, 50, 75, 90, 95, 99)}, "max": int(x.max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("index", type=Path, nargs="?", default=ROOT / "data/index/msmarco_n2200_s1.2_b6")
    ap.add_argument("--out", type=Path, default=ROOT / "data/budget")
    ap.add_argument("--sets", default="label,dev,subq")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    man = json.loads((a.index / "manifest.json").read_text())
    nlist, dim = man["nlist"], man["dim"]
    cent = read_fvecs(a.index / "centroids.fvecs")
    assert cent.shape == (nlist, dim), cent.shape
    assert np.array_equal(cent.ravel(), np.fromfile(a.index / "centroids.f32", dtype="<f4", offset=64)), "fvecs != f32"
    list_of = np.fromfile(a.index / "list_of.u32", dtype="<u4", offset=64)
    sizes = np.diff(np.fromfile(a.index / "offsets.u64", dtype="<u8", offset=64)).astype(np.int64)
    assert len(sizes) == nlist and sizes.sum() == len(list_of)

    stats: dict = {"index": str(a.index.relative_to(ROOT)) if a.index.is_absolute() else str(a.index),
                   "fingerprint": man["fingerprint"], "nlist": nlist, "dim": dim, "k": K,
                   "horizon": H, "p_cap": P_CAP,
                   "label_definition": "smallest p whose best-p lists hold >= ceil(50 t) of the exact 256-d top-50; censored at p_cap",
                   "neighbours_required": THRESH, "sets": {}}
    stats["id_checks"] = id_checks()
    log(f"id checks: {stats['id_checks']}")

    for name in a.sets.split(","):
        log(f"routing {name}")
        d = route(name, cent, list_of, sizes)
        s = {"queries": int(len(d["ratio"]))}
        if name == "label":
            keep, ds = dedup()
            d["keep"] = keep
            stats["dedup"] = ds
        sel = d.get("keep", np.ones(len(d["ratio"]), bool))
        s["used"] = int(sel.sum())
        for tag in THRESH:
            s[f"need_{tag}"] = {"censored_share": float(d[f"cens_{tag}"][sel].mean()),
                                "censored_at_p_cap": dist(d[f"need_{tag}"][sel]),
                                "uncensored": dist(d[f"needraw_{tag}"][sel])}
        s["routing_recall_at"] = {str(p): float(d["hits"][sel, p - 1].mean() / K) for p in (32, 64, 128, 256, 384, 512)}
        s["codes_mean_at"] = {str(p): float(d["codes"][sel, p - 1].mean()) for p in (32, 64, 128, 256, 384, 512)}
        s["ratio"] = {"mean": float(d["ratio"][sel].mean()), "std": float(d["ratio"][sel].std())}
        stats["sets"][name] = s
        np.savez(a.out / f"{name}.npz", **d)
        n97 = s["need_97"]
        log(f"{name}: {s['used']} of {s['queries']} used; need_97 censored {n97['censored_share']:.3f} "
            f"p50 {n97['uncensored']['p50']} p90 {n97['uncensored']['p90']}; routing@256 {s['routing_recall_at']['256']:.4f}")
    (a.out / "labels.json").write_text(json.dumps(stats, indent=1) + "\n")
    res = ROOT / "results" / "t3"
    res.mkdir(parents=True, exist_ok=True)
    (res / "labels.json").write_text(json.dumps(stats, indent=1) + "\n")
    log(f"wrote {a.out}/*.npz, labels.json")


if __name__ == "__main__":
    main()
