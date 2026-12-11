# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
# ]
# ///
"""kNN-cluster workload and its shuffled control (PLAN §4.1, sources 3 and 4).

A task is one round of w queries from the 100k MS MARCO load pool: a seed plus
w-1 siblings whose cosine to the seed (arctic 256-d) falls in a band taken from
DeepResearchGym's measured transition similarities (results/workloads/drg_stats.json):

  repetition       top band; DRG's near-duplicate reformulations
  specialization   middle band; narrowing and broadening (merged)
  exploration      low band; facet pivots inside one topic

Each band is cut into equal-probability sub-bins of DRG's own distribution,
and a sibling is drawn by picking a sub-bin uniformly, then a pool query
uniformly inside it. Sampling a whole band uniformly would instead pile
siblings at the band's low edge, because far more pool queries lie there.

Repetition needs care: the pool holds 100k distinct queries, so it has almost
no near-duplicates. DRG's repetition band is largely exact re-issues, so a
repetition sibling is an exact copy of the seed with the probability DRG shows
(cos >= 0.999 inside the band), otherwise a pool neighbour from the band's
remaining sub-bins, and a copy of the seed when the pool has none left.

The same sparsity limits the specialization band: a seed has on average well
under one pool neighbour at DRG's specialization similarity. When a seed's
band is used up, the sibling is the seed's nearest unused pool neighbour
instead (kind `<band>-nearest`), which is the closest the pool can get. Every
file's realised similarity and the share of each sibling kind are written to
results/workloads/knn_summary.json; docs/workloads.md discusses the gap.

Variants (one file per variant and width, `source` = knn-<variant>):
  mix    every sibling draws its band from DRG's mixture of transition types
  rep / spec / expl   all siblings from one band (the controllable knob)

Shuffled control: the same multiset of queries as the matching knn file, with
round membership randomised (`source` = shuffled-<variant>).

Query indices are rows of data/msmarco/emb/queries/load.{256,768}.f16
(row i = line i of load.ids).

Run:
  uv run scripts/knn_workload.py            # neighbours (cached), then all files
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
LOAD = REPO / "data" / "msmarco" / "emb" / "queries" / "load.256.f16"
OUT = REPO / "data" / "workloads"
RES = REPO / "results" / "workloads"
BANDS = ["repetition", "specialization", "exploration"]
SHORT = {"repetition": "rep", "specialization": "spec", "exploration": "expl"}
KEEP = 31  # siblings kept per (seed, sub-bin): enough for w = 32 from one sub-bin
EXACT = 0.999


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def load_f16(path: Path, dim: int) -> np.ndarray:
    x = np.fromfile(path, dtype="<f2").reshape(-1, dim).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sub_bins(stats: dict, n_sub: int) -> tuple[list[tuple[str, float, float]], float]:
    """[(band, lo, hi)] sub-bins, descending cosine, and P(exact | repetition)."""
    out = []
    for b in BANDS:
        edges = stats["bands"]["sub_bin_edges"][b]
        assert len(edges) == n_sub + 1, (b, edges)
        out += [(b, edges[i], edges[i + 1]) for i in range(n_sub)]
    return out, stats["bands"]["repetition"]["exact_share"]


def neighbours(q: np.ndarray, bins: list, seed: int, block: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every query and sub-bin: up to KEEP pool rows drawn uniformly from
    the rows whose cosine lies in the sub-bin (-1 padded), and the full count.
    Also every query's KEEP nearest pool rows, nearest first."""
    n, nb = len(q), len(bins)
    lows = np.array([lo for _, lo, _ in bins])
    his = np.array([hi for _, _, hi in bins])
    floor = lows.min()
    nbr = np.full((n, nb, KEEP), -1, dtype=np.int32)
    cnt = np.zeros((n, nb), dtype=np.int32)
    near = np.empty((n, KEEP), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for a in range(0, n, block):
        s = q[a:a + block] @ q.T
        s[np.arange(len(s)), np.arange(a, a + len(s))] = -2.0  # never its own sibling
        top = np.argpartition(-s, KEEP - 1, axis=1)[:, :KEEP]
        near[a:a + len(s)] = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, axis=1), axis=1), axis=1)
        rows, cols = np.nonzero(s >= floor)
        v = s[rows, cols]
        # Sub-bin of each candidate: bins are disjoint half-open intervals.
        which = np.full(len(v), -1, dtype=np.int64)
        for k in range(nb):
            which[(v >= lows[k]) & (v < his[k])] = k
        ok = which >= 0
        rows, cols, which = rows[ok], cols[ok], which[ok]
        # Random order inside each (row, bin) group, then keep the first KEEP.
        order = np.lexsort((rng.random(len(rows)), which, rows))
        rows, cols, which = rows[order], cols[order], which[order]
        key = rows * nb + which
        start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        size = np.diff(np.r_[start, len(key)])
        rank = np.arange(len(key)) - np.repeat(start, size)
        cnt[a + rows[start], which[start]] = size
        m = rank < KEEP
        nbr[a + rows[m], which[m], rank[m]] = cols[m]
        if a % 20_000 == 0:
            log(f"  neighbours {a}/{n}")
    return nbr, cnt, near


class Builder:
    def __init__(self, q, bins, p_exact, mixture, nbr, cnt, near, seed):
        self.q, self.bins, self.p_exact, self.nbr, self.cnt, self.near = q, bins, p_exact, nbr, cnt, near
        self.mix = np.array([mixture[b] for b in BANDS])
        self.mix = self.mix / self.mix.sum()
        self.by_band = {b: [k for k, (bb, _, _) in enumerate(bins) if bb == b] for b in BANDS}
        self.seed = seed

    def round_for(self, s: int, bands: list[str], rng) -> tuple[list[int], list[str]]:
        """Siblings for seed s, one per entry of `bands`, and the kind of each."""
        used = {k: 0 for k in range(len(self.bins))}
        avail = {k: int(min(self.cnt[s, k], KEEP)) for k in used}
        out, kinds = [], []
        taken = {s}  # pool rows already in the round (exact copies of the seed aside)
        # Bands with real pool neighbours are served first, so that a
        # nearest-neighbour stand-in never takes a row a later sibling needs.
        for b in sorted(bands, key=BANDS.index, reverse=True):
            ks = self.by_band[b]
            if b == "repetition" and rng.random() < self.p_exact:
                out.append(s)
                kinds.append("rep-exact")
                continue
            # A uniformly chosen sub-bin; if it is used up, the nearest one of the band.
            k0 = int(rng.integers(len(ks)))
            cand = None
            for j in sorted(range(len(ks)), key=lambda j: abs(j - k0)):
                k = ks[j]
                while used[k] < avail[k] and cand is None:
                    c = int(self.nbr[s, k, used[k]])
                    used[k] += 1
                    if c not in taken:
                        cand, kind = c, (b if j == k0 else b + "-moved")
                if cand is not None:
                    break
            if cand is None and b == "repetition":
                out.append(s)
                kinds.append("rep-fallback")
                continue
            if cand is None:
                cand, kind = next(int(c) for c in self.near[s] if int(c) not in taken), b + "-nearest"
            taken.add(cand)
            out.append(cand)
            kinds.append(kind)
        return out, kinds

    def build(self, variant: str, w: int, n_tasks: int) -> tuple[list[dict], dict]:
        rng = np.random.default_rng([self.seed, w, ["mix", "rep", "spec", "expl"].index(variant)])
        order = rng.permutation(len(self.q))
        tasks, kinds_all, sims, pair = [], [], [], []
        for s in order.tolist():
            if len(tasks) == n_tasks:
                break
            if variant == "mix":
                bands = [BANDS[i] for i in rng.choice(3, size=w - 1, p=self.mix)]
            else:
                bands = [next(b for b in BANDS if SHORT[b] == variant)] * (w - 1)
            sib, kinds = self.round_for(s, bands, rng)
            members = [s] + sib
            pos = rng.permutation(w).tolist()  # the seed is not always first
            tasks.append({"task_id": f"{variant}-w{w}-{len(tasks)}", "source": f"knn-{variant}",
                          "rounds": [[members[i] for i in pos]]})
            kinds_all += kinds
            v = self.q[members]
            g = v @ v.T
            sims.append(g[0, 1:])
            pair.append((g.sum() - np.trace(g)) / (w * (w - 1)))
        sims = np.concatenate(sims)
        kinds_all = np.array(kinds_all)
        info = {
            "tasks": len(tasks), "width": w,
            "sibling_cos_to_seed": {"mean": float(sims.mean()), "p10": float(np.quantile(sims, 0.1)),
                                    "p50": float(np.median(sims)), "p90": float(np.quantile(sims, 0.9))},
            "mean_pairwise_cos_in_round": float(np.mean(pair)),
            "sibling_kinds": {k: float((kinds_all == k).mean()) for k in sorted(set(kinds_all.tolist()))},
            "distinct_queries": int(len({i for t in tasks for i in t["rounds"][0]})),
        }
        return tasks, info


def shuffle(tasks: list[dict], q: np.ndarray, variant: str, w: int, seed: int) -> tuple[list[dict], dict]:
    rng = np.random.default_rng([seed, w, 99, ["mix", "rep", "spec", "expl"].index(variant)])
    flat = np.array([i for t in tasks for i in t["rounds"][0]])
    flat = flat[rng.permutation(len(flat))].reshape(-1, w)
    out = [{"task_id": f"shuffled-{variant}-w{w}-{i}", "source": f"shuffled-{variant}", "rounds": [r.tolist()]}
           for i, r in enumerate(flat)]
    pair = []
    for r in flat[:2000]:
        g = q[r] @ q[r].T
        pair.append((g.sum() - np.trace(g)) / (w * (w - 1)))
    return out, {"tasks": len(out), "width": w, "mean_pairwise_cos_in_round": float(np.mean(pair))}


def write(path: Path, tasks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t in tasks:
            f.write(json.dumps(t, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--widths", default="4,8,16,32")
    ap.add_argument("--tasks", type=int, default=12_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true", help="recompute the cached neighbour table")
    args = ap.parse_args()

    stats = json.loads((RES / "drg_stats.json").read_text())
    n_sub = stats["bands"]["n_sub_bins"]
    bins, p_exact = sub_bins(stats, n_sub)
    q = load_f16(LOAD, 256)
    cache = OUT / "knn" / "neighbours.npz"
    tag = json.dumps([bins, args.seed, KEEP, "near"])
    if cache.exists() and not args.rebuild and str(np.load(cache)["tag"]) == tag:
        z = np.load(cache)
        nbr, cnt, near = z["nbr"], z["cnt"], z["near"]
    else:
        log(f"computing neighbours for {len(q)} pool queries in {len(bins)} sub-bins")
        nbr, cnt, near = neighbours(q, bins, args.seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, nbr=nbr, cnt=cnt, near=near, tag=tag)

    summary = {
        "pool": "data/msmarco/emb/queries/load.256.f16 (100,000 MS MARCO train queries, the load split)",
        "query_index": "row of load.{256,768}.f16 = line of load.ids",
        "bands_from": "results/workloads/drg_stats.json",
        "sub_bins": [{"band": b, "cos_min": lo, "cos_max": hi,
                      "pool_neighbours_per_seed": {"mean": float(cnt[:, k].mean()), "median": float(np.median(cnt[:, k])),
                                                   "share_of_seeds_with_none": float((cnt[:, k] == 0).mean())}}
                     for k, (b, lo, hi) in enumerate(bins)],
        "p_exact_copy_given_repetition": p_exact,
        "nearest_neighbour_cos": {"rank_1_mean": float((q * q[near[:, 0]]).sum(1).mean()),
                                  f"rank_{KEEP}_mean": float((q * q[near[:, -1]]).sum(1).mean())},
        "mixture": stats["bands"]["mixture"],
        "seed": args.seed, "knn": {}, "shuffled": {},
    }
    bld = Builder(q, bins, p_exact, stats["bands"]["mixture"], nbr, cnt, near, args.seed)
    for w in [int(x) for x in args.widths.split(",")]:
        for variant in ["mix", "rep", "spec", "expl"]:
            tasks, info = bld.build(variant, w, args.tasks)
            write(OUT / "knn" / f"{variant}.w{w}.tasks.jsonl", tasks)
            sh, sinfo = shuffle(tasks, q, variant, w, args.seed)
            write(OUT / "shuffled" / f"{variant}.w{w}.tasks.jsonl", sh)
            summary["knn"][f"{variant}.w{w}"] = info
            summary["shuffled"][f"{variant}.w{w}"] = sinfo
            log(f"{variant} w={w}: {info['tasks']} tasks, "
                f"sibling cos {info['sibling_cos_to_seed']['mean']:.3f}, pairwise {info['mean_pairwise_cos_in_round']:.3f} "
                f"(shuffled {sinfo['mean_pairwise_cos_in_round']:.3f})")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "knn_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
