# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
# ]
# ///
"""Probed-list overlap of a workload: how much of a round's IVF work is shared.

For every query, the probed lists are the `nprobe` centroids with the largest
inner product (centroids are unit vectors, as in src/ivf.rs). For a round of w
queries this script reports, per tasks file and nprobe:

  jaccard        mean over rounds of the mean pairwise Jaccard |A∩B| / |A∪B|
                 of the members' probe sets (rounds with w >= 2)
  distinct       mean over rounds of |union of probe sets| / (w * nprobe):
                 1.0 = nothing shared; 1/w = all members probe the same lists.
                 1 - distinct is the share of list scans a task-batched scan
                 could save.
  next_jaccard   multi-round tasks only: mean Jaccard between the probe-set
                 unions of consecutive rounds (for the w = 1 drg source this
                 is the overlap between consecutive steps of a session)

Centroid file: `.fvecs` (every saved index directory has `centroids.fvecs`),
`.npy`, or raw little-endian f32 with --dim. `proxy-centroids` is the stand-in
used before an index existed: a plain spherical k-means on a sample of the
base shards, not balanced and not the engine's. Its numbers are superseded by
results/workloads/overlap.<index name>.json.

Run:
  uv run scripts/overlap.py proxy-centroids --nlist 2200
  uv run scripts/overlap.py suite --centroids data/workloads/proxy_centroids.nlist2200.fvecs --label proxy
  uv run scripts/overlap.py suite --centroids data/index/msmarco_n2200_s1.2_b6/centroids.fvecs --label msmarco_n2200_s1.2_b6
  uv run scripts/overlap.py compute --centroids C.fvecs --queries Q.256.f16 --tasks a.jsonl b.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WL = REPO / "data" / "workloads"
RES = REPO / "results" / "workloads"
LOAD_Q = REPO / "data" / "msmarco" / "emb" / "queries" / "load.256.f16"
SHARD_DIRS = [REPO / "data" / "msmarco" / "emb" / "shards", REPO / "data" / "msmarco" / "emb" / "shards_backup"]
SHARD_ROWS = 50_000


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_f16(path: Path, dim: int) -> np.ndarray:
    return unit(np.fromfile(path, dtype="<f2").reshape(-1, dim).astype(np.float32))


def read_fvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<i4")
    d = int(raw[0])
    return raw.reshape(-1, d + 1)[:, 1:].copy().view("<f4")


def write_fvecs(path: Path, x: np.ndarray) -> None:
    n, d = x.shape
    out = np.empty((n, d + 1), dtype="<i4")
    out[:, 0] = d
    out[:, 1:] = x.astype("<f4").view("<i4")
    out.tofile(path)


def load_centroids(path: Path, dim: int | None) -> np.ndarray:
    if path.suffix == ".fvecs":
        c = read_fvecs(path)
    elif path.suffix == ".npy":
        c = np.load(path).astype(np.float32)
    else:
        assert dim, "raw f32 centroids need --dim"
        c = np.fromfile(path, dtype="<f4").reshape(-1, dim)
    return unit(c.astype(np.float32))


def read_tasks(path: Path) -> list[list[list[int]]]:
    return [json.loads(line)["rounds"] for line in path.open() if line.strip()]


# ------------------------------------------------------------ proxy centroids

def cmd_proxy(args) -> None:
    """Spherical k-means (Lloyd, seeded) on a uniform sample of finished 256-d shards."""
    rng = np.random.default_rng(args.seed)
    shards = []
    for d in SHARD_DIRS:
        if d.is_dir():
            shards = sorted(p for p in d.glob("base256.*.f16") if p.stat().st_size == SHARD_ROWS * 256 * 2)
            if shards:
                break
    assert shards, "no finished 256-d shards found"
    per = -(-args.sample // len(shards))
    x = np.concatenate([
        np.memmap(p, dtype="<f2", mode="r").reshape(-1, 256)[np.sort(rng.choice(SHARD_ROWS, per, replace=False))].astype(np.float32)
        for p in shards])[:args.sample]
    x = unit(x)
    log(f"sample {x.shape} from {len(shards)} shards of {shards[0].parent}")
    c = x[rng.choice(len(x), args.nlist, replace=False)].copy()
    for it in range(args.iters):
        assign = np.empty(len(x), dtype=np.int64)
        obj = 0.0
        for a in range(0, len(x), 20_000):
            s = x[a:a + 20_000] @ c.T
            assign[a:a + 20_000] = s.argmax(1)
            obj += float(s.max(1).sum())
        sums = np.zeros_like(c)
        np.add.at(sums, assign, x)
        sizes = np.bincount(assign, minlength=args.nlist)
        empty = sizes == 0
        sums[empty] = x[rng.choice(len(x), int(empty.sum()), replace=False)]
        c = unit(sums)
        log(f"  iter {it}: mean cos to centroid {obj / len(x):.4f}, empty {int(empty.sum())}, "
            f"largest/mean list {sizes.max() / sizes.mean():.1f}")
    out = Path(args.out) if args.out else WL / f"proxy_centroids.nlist{args.nlist}.fvecs"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_fvecs(out, c)
    meta = {"provisional_proxy": True, "nlist": args.nlist, "dim": 256, "seed": args.seed, "iters": args.iters,
            "sample": len(x), "shards": len(shards), "shard_dir": str(shards[0].parent.relative_to(REPO)),
            "passages_covered": len(shards) * SHARD_ROWS,
            "method": "plain spherical k-means (Lloyd), random init; NOT balanced, NOT the engine's centroids",
            "list_size_max_over_mean": float(sizes.max() / sizes.mean())}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"wrote {out}")


# ------------------------------------------------------------------- overlap

def probes(q: np.ndarray, c: np.ndarray, rows: np.ndarray, pmax: int) -> dict[int, np.ndarray]:
    """row -> its pmax best lists, best first (so a prefix is the set for a smaller nprobe)."""
    out = {}
    for a in range(0, len(rows), 4096):
        r = rows[a:a + 4096]
        s = q[r] @ c.T
        top = np.argpartition(-s, pmax - 1, axis=1)[:, :pmax]
        order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        for i, row in enumerate(r.tolist()):
            out[row] = top[i]
    return out


def overlap(tasks: list, q: np.ndarray, c: np.ndarray, nprobes: list[int], max_tasks: int | None = None, seed: int = 0) -> dict:
    if max_tasks and len(tasks) > max_tasks:
        pick = np.random.default_rng(seed).choice(len(tasks), max_tasks, replace=False)
        tasks = [tasks[i] for i in np.sort(pick)]
    rows = np.unique(np.fromiter((i for t in tasks for r in t for i in r), dtype=np.int64))
    assert rows.max() < len(q), f"query index {rows.max()} out of range for {len(q)} query rows"
    top = probes(q, c, rows, max(nprobes))
    nlist = len(c)
    widths = np.array([len(r) for t in tasks for r in t])
    res = {"tasks": len(tasks), "rounds": int(len(widths)), "mean_width": float(widths.mean()), "nprobe": {}}
    for p in nprobes:
        jac, distinct, nxt = [], [], []
        m = np.zeros((int(widths.max()), nlist), dtype=np.float32)
        for t in tasks:
            prev = None
            for r in t:
                w = len(r)
                m[:w] = 0
                for i, row in enumerate(r):
                    m[i, top[row][:p]] = 1
                union = m[:w].max(0)
                if w >= 2:
                    g = m[:w] @ m[:w].T
                    iu = np.triu_indices(w, 1)
                    inter = g[iu]
                    jac.append(float((inter / (2 * p - inter)).mean()))
                    distinct.append(float(union.sum() / (w * p)))
                if prev is not None:
                    inter = float((union * prev).sum())
                    nxt.append(inter / float(union.sum() + prev.sum() - inter))
                prev = union.copy()

        def ms(v: list) -> dict | None:
            if not v:
                return None
            a = np.array(v)
            return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None, "n": len(a),
                    "p10": float(np.percentile(a, 10)), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
                    "share_ge_0.3": float((a >= 0.3).mean())}

        res["nprobe"][str(p)] = {"jaccard": ms(jac), "distinct": ms(distinct), "next_jaccard": ms(nxt)}
    return res


def drg_by_band(q: np.ndarray, c: np.ndarray, nprobes: list[int], max_pairs: int = 100_000, seed: int = 0) -> dict | None:
    """Probe-set Jaccard of consecutive DRG steps, split by the cosine band of
    the transition (results/workloads/drg_stats.json). This is the target the
    knn bands are meant to reproduce inside a round."""
    stats_path, tasks_path = RES / "drg_stats.json", WL / "drg" / "tasks.jsonl"
    if not (stats_path.exists() and tasks_path.exists()):
        return None
    bands = json.loads(stats_path.read_text())["bands"]
    hi, lo = bands["repetition"]["cos_min"], bands["specialization"]["cos_min"]
    pairs = np.array([(a[0], b[0]) for t in read_tasks(tasks_path) for a, b in zip(t, t[1:])], dtype=np.int64)
    if len(pairs) > max_pairs:
        pairs = pairs[np.sort(np.random.default_rng(seed).choice(len(pairs), max_pairs, replace=False))]
    cos = np.einsum("ij,ij->i", q[pairs[:, 0]], q[pairs[:, 1]])
    top = probes(q, c, np.unique(pairs), max(nprobes))
    out = {"pairs": int(len(pairs)), "bands": {}}
    masks = {"repetition": cos >= hi, "specialization": (cos >= lo) & (cos < hi), "exploration": cos < lo}
    for p in nprobes:
        j = np.array([len(np.intersect1d(top[a][:p], top[b][:p], assume_unique=True)) for a, b in pairs.tolist()], dtype=np.float64)
        j = j / (2 * p - j)
        for name, m in masks.items():
            out["bands"].setdefault(name, {"share": float(m.mean()), "mean_cos": float(cos[m].mean()), "jaccard": {}})
            out["bands"][name]["jaccard"][str(p)] = float(j[m].mean())
    return out


def suite_files() -> list[tuple[str, Path, Path]]:
    """(name, tasks file, 256-d query file) for everything under data/workloads."""
    out = []
    drg_q = WL / "drg" / "queries.256.f16"
    for name, f in (("drg", "tasks.jsonl"), ("drg-samesec", "tasks.samesec.jsonl")):
        if (WL / "drg" / f).exists():
            out.append((name, WL / "drg" / f, drg_q))
    for src in ("knn", "shuffled"):
        for p in sorted((WL / src).glob("*.w*.tasks.jsonl"), key=lambda p: (p.name.split(".")[0], int(p.name.split(".")[1][1:]))):
            variant, w = p.name.split(".")[:2]
            if variant.startswith("subq"):
                continue
            out.append((f"{src}-{variant}.{w}", p, LOAD_Q))
    subq_q = WL / "subq" / "queries.256.f16"
    if subq_q.exists():
        for p in sorted((WL / "subq").glob("*.w*.tasks.jsonl")) + sorted((WL / "shuffled").glob("subq-*.w*.tasks.jsonl")):
            out.append((("shuffled-" if p.parent.name == "shuffled" else "") + ".".join(p.name.split(".")[:2]), p, subq_q))
        for p in sorted((WL / "subq").glob("bcp-traj.*.tasks.jsonl")):
            out.append((p.name[: -len(".tasks.jsonl")], p, subq_q))
    return out


def run(files, args) -> None:
    c = load_centroids(Path(args.centroids), args.dim)
    nprobes = [int(x) for x in args.nprobe.split(",")]
    meta_path = Path(args.centroids).with_suffix(".json")
    result = {
        "label": args.label, "centroids": str(args.centroids), "nlist": len(c), "dim": c.shape[1],
        "centroid_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
        "definitions": {
            "jaccard": "mean over rounds (w >= 2) of the mean pairwise Jaccard of members' top-nprobe list sets",
            "distinct": "mean over rounds of |union of probe sets| / (w * nprobe)",
            "next_jaccard": "mean Jaccard between the probe-set unions of consecutive rounds of one task",
        },
        "sources": {},
    }
    cache: dict = {}
    for name, tasks_path, q_path in files:
        if q_path not in cache:
            cache[q_path] = load_f16(q_path, c.shape[1])
        tasks = read_tasks(tasks_path)
        if len(tasks) < args.min_tasks:
            log(f"{name:28s} skipped: {len(tasks)} tasks < --min-tasks {args.min_tasks}")
            continue
        r = overlap(tasks, cache[q_path], c, nprobes, args.max_tasks)
        r["tasks_file"] = str(tasks_path.relative_to(REPO)) if tasks_path.is_relative_to(REPO) else str(tasks_path)
        result["sources"][name] = r
        cells = []
        for p in nprobes:
            x = r["nprobe"][str(p)]
            parts = [f"{k}={x[key]['mean']:.3f}" for k, key in (("J", "jaccard"), ("d", "distinct"), ("Jnext", "next_jaccard")) if x[key]]
            cells.append(f"np{p}: " + " ".join(parts))
        log(f"{name:28s} w={r['mean_width']:.2f}  " + "  ".join(cells))
    if args.cmd == "suite" and (WL / "drg" / "queries.256.f16") in cache:
        result["drg_consecutive_steps_by_band"] = drg_by_band(cache[WL / "drg" / "queries.256.f16"], c, nprobes)
        log(f"drg by band: {json.dumps(result['drg_consecutive_steps_by_band'])}")
    out = Path(args.out) if args.out else RES / f"overlap.{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proxy-centroids")
    p.add_argument("--nlist", type=int, default=2200)
    p.add_argument("--sample", type=int, default=200_000)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    for name in ("suite", "compute"):
        p = sub.add_parser(name)
        p.add_argument("--centroids", required=True)
        p.add_argument("--dim", type=int, help="only for raw f32 centroid files")
        p.add_argument("--nprobe", default="16,32,64")
        p.add_argument("--label", default="proxy", help="names the output file: results/workloads/overlap.<label>.json")
        p.add_argument("--max-tasks", type=int, default=None, help="subsample tasks per file (seeded)")
        p.add_argument("--min-tasks", type=int, default=100, help="skip files with fewer tasks (smoke-test leftovers)")
        p.add_argument("--out")
        if name == "compute":
            p.add_argument("--queries", required=True, help="f16 query matrix whose rows the tasks index")
            p.add_argument("--tasks", required=True, nargs="+")
    args = ap.parse_args()
    if args.cmd == "proxy-centroids":
        cmd_proxy(args)
    elif args.cmd == "suite":
        run(suite_files(), args)
    else:
        run([(Path(t).name, Path(t).resolve(), Path(args.queries)) for t in args.tasks], args)


if __name__ == "__main__":
    main()
