# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""T2 diagnostic: how much routing recall can a second list buy at all?

For every (dev query, true 256-d neighbour) pair on the B5 default partition
this computes the rank, in the query's centroid ordering, of

  - the neighbour's home list (what the unreplicated index needs probed),
  - its closest second list (best centroid that is not the home list),
  - its best list (rank 0 of the vector; differs from home for the 7% the
    capacity rule displaced).

Routing recall with an *unlimited* budget (every vector copied into its
closest second list, beta = 1, no capacity) is then the share of pairs whose
home OR second list is probed. That is the ceiling of the closest-second-list
rule; real replication (beta <= 0.15) sits between the home-only column and
it. The table puts it next to what the same codes buy by probing more lists.

  uv run scripts/t2_oracle.py [--index data/index/msmarco_n2200_s1.2_b6] [--k 50] [--json OUT]

Also splits the neighbours the baseline misses at each nprobe by where their
second list ranks: "second probed" (a copy would have found it) vs not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt import EMB, GT, load_queries  # noqa: E402

HEADER = 64


def arr(d: Path, name: str, dtype: str) -> np.ndarray:
    return np.fromfile(d / name, dtype=dtype, offset=HEADER)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=Path("data/index/msmarco_n2200_s1.2_b6"))
    ap.add_argument("--set", default="dev")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--nprobe", default="32,64,128,192,256,512")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    man = json.loads((a.index / "manifest.json").read_text())
    nlist, dim, n = man["nlist"], man["dim"], man["n"]
    if man.get("total_codes", n) != n:
        raise SystemExit("give the unreplicated index: list_of alone must describe the lists")
    cent = arr(a.index, "centroids.f32", "<f4").reshape(nlist, dim)
    list_of = arr(a.index, "list_of.u32", "<u4").astype(np.int64)
    sizes = np.diff(arr(a.index, "offsets.u64", "<u8")).astype(np.int64)
    q, _ = load_queries(a.set, dim)
    g = np.fromfile(GT / f"{a.set}.d{dim}.top100.ivecs", dtype="<i4")
    truth = g.reshape(-1, g[0] + 1)[:, 1 : 1 + a.k].astype(np.int64)
    nq = len(q)
    base = np.memmap(EMB / f"base{dim}.f16", dtype="<f2", mode="r").reshape(-1, dim)

    # Per distinct neighbour: its closest second list and its best list.
    uniq, inv = np.unique(truth, return_inverse=True)
    inv = inv.reshape(truth.shape)
    home_u = list_of[uniq]
    second_u = np.empty(len(uniq), dtype=np.int64)
    best_u = np.empty(len(uniq), dtype=np.int64)
    margin_u = np.empty(len(uniq), dtype=np.float32)
    soar_u = np.empty(len(uniq), dtype=np.int64)     # SOAR's second list (lambda = 1, top-8 candidates)
    for s in range(0, len(uniq), 8192):
        x = np.asarray(base[uniq[s : s + 8192]], dtype=np.float32)
        sc = x @ cent.T
        rows = np.arange(len(x))
        best_u[s : s + 8192] = sc.argmax(axis=1)
        s_home = sc[rows, home_u[s : s + 8192]].copy()
        sc[rows, home_u[s : s + 8192]] = -np.inf
        second_u[s : s + 8192] = sc.argmax(axis=1)
        margin_u[s : s + 8192] = s_home - sc.max(axis=1)
        # SOAR among the 7 best non-home lists: argmin |r'|^2 + <r', r_hat>^2,
        # r = x - c_home, r' = x - c_j (the engine's rule, src/ivf.rs).
        cand = np.argsort(-sc, axis=1)[:, :7]
        r = x - cent[home_u[s : s + 8192]]
        rr = (r * r).sum(axis=1)
        rp = x[:, None, :] - cent[cand]
        loss = (rp * rp).sum(axis=2) + np.einsum("ncd,nd->nc", rp, r) ** 2 / rr[:, None]
        soar_u[s : s + 8192] = cand[rows, loss.argmin(axis=1)]

    rank_home = np.empty((nq, a.k), dtype=np.int32)
    rank_second = np.empty((nq, a.k), dtype=np.int32)
    rank_soar = np.empty((nq, a.k), dtype=np.int32)
    probes = [p for p in (int(x) for x in a.nprobe.split(",")) if p <= nlist]
    codes = np.zeros((nq, len(probes)), dtype=np.int64)
    for s in range(0, nq, 1024):
        sc = q[s : s + 1024] @ cent.T
        order = np.lexsort((np.broadcast_to(np.arange(nlist), sc.shape), -sc), axis=1)
        rank_of = np.empty_like(order)
        np.put_along_axis(rank_of, order, np.broadcast_to(np.arange(nlist), order.shape), axis=1)
        t = inv[s : s + 1024]
        rank_home[s : s + 1024] = np.take_along_axis(rank_of, home_u[t], axis=1)
        rank_second[s : s + 1024] = np.take_along_axis(rank_of, second_u[t], axis=1)
        rank_soar[s : s + 1024] = np.take_along_axis(rank_of, soar_u[t], axis=1)
        codes[s : s + 1024] = np.cumsum(sizes[order], axis=1)[:, [p - 1 for p in probes]]

    margin = margin_u[inv]
    displaced = float((margin < 0).mean())
    out = {"index": str(a.index), "set": a.set, "queries": nq, "k": a.k, "n": n,
           "neighbours_displaced": displaced,
           "neighbour_margin_percentiles": {str(p): float(np.percentile(margin, p)) for p in (5, 25, 50, 75, 95)},
           "rows": []}
    print(f"{a.index}: {nq} queries x top-{a.k}; {100 * displaced:.2f}% of the true neighbours are not in their best list")
    out["soar_differs_from_closest"] = float((soar_u != second_u).mean())
    print(f"SOAR (lambda 1) picks another list than the closest second one for {100 * out['soar_differs_from_closest']:.1f}% of the neighbours")
    print(f"{'nprobe':>7} {'codes':>9} | {'home':>7} {'home|2nd':>9} {'gain':>7} {'home|soar':>10} | {'missed':>7} {'2nd probed':>11} | "
          f"{'home at 2x codes':>17}")
    for j, p in enumerate(probes):
        h = rank_home < p
        e = h | (rank_second < p)
        missed = ~h
        saved = (missed & (rank_second < p)).sum() / max(1, missed.sum())
        row = {"nprobe": p, "codes_mean": float(codes[:, j].mean()), "routing_home": float(h.mean()),
               "routing_home_or_second": float(e.mean()), "routing_home_or_soar": float((h | (rank_soar < p)).mean()),
               "missed_share_with_second_probed": float(saved),
               "routing_home_at_2x_nprobe": float((rank_home < 2 * p).mean())}
        out["rows"].append(row)
        print(f"{p:>7} {row['codes_mean']:>9.0f} | {row['routing_home']:>7.4f} {row['routing_home_or_second']:>9.4f} "
              f"{row['routing_home_or_second'] - row['routing_home']:>+7.4f} {row['routing_home_or_soar']:>10.4f} | {1 - row['routing_home']:>7.4f} {saved:>11.3f} | "
              f"{row['routing_home_at_2x_nprobe']:>17.4f}")
    # Where the value is: pairs bucketed by the neighbour's margin
    # s_home - s_second (negative = displaced by the capacity rule). "gain" is
    # the share of the bucket's pairs a copy in the closest second list would
    # add (home missed, second probed): the value of one copy in that bucket.
    edges = [-np.inf, -0.02, -0.005, 0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, np.inf]
    out["by_margin"] = []
    cols = [p for p in (64, 256) if p in probes] or probes[:2]
    print(f"\n{'margin bucket':>20} {'% of pairs':>10} | " + " | ".join(f"missed@{p:<4} gain@{p:<4}" for p in cols))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (margin >= lo) & (margin < hi)
        row = {"lo": float(lo), "hi": float(hi), "share": float(m.mean())}
        cells = []
        for p in cols:
            missed = float((rank_home[m] >= p).mean())
            gain = float(((rank_home[m] >= p) & (rank_second[m] < p)).mean())
            row[f"missed@{p}"], row[f"gain@{p}"] = missed, gain
            cells.append(f"{missed:>11.4f} {gain:>9.4f}")
        out["by_margin"].append(row)
        print(f"{f'[{lo:g}, {hi:g})':>20} {100 * row['share']:>10.2f} | " + " | ".join(cells))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
