# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Exact top-K ground truth by inner product for MS MARCO (milestone 5b).

One sequential pass over the f16 base serves every query set of one dimension:
each base block is converted to f32 and multiplied against the queries in
tiles (sgemm, Apple Accelerate), and a running top-K per query is kept with
the Rust `TopK` rule (score desc, then id asc). docs/groundtruth.md explains
the method, the precision and the tie handling.

Run:
  uv run scripts/gt.py --dim 768 --sets dev,dl19,dl20,label
  uv run scripts/gt.py --dim 256 --sets dev,dl19,dl20,label,load,subq,drg
  uv run scripts/gt.py --dim 256 --sets dev --rows 1000000 --tag sub1m   # subset
  uv run scripts/gt.py --dim 768 --sets dev --estimate                   # FLOPs only

Output, per query set, under data/msmarco/gt/ (gitignored):
  <set>.d<dim>.top100.ivecs   row ids (= pids), best first
  <set>.d<dim>.top100.fvecs   the f32 scores, parallel to the ids
  <set>.d<dim>.top100.json    provenance

The base is `emb/base<dim>.f16` if it exists, else the finished shards. With
shards the pass stops at the last finished one, saves a checkpoint and exits;
rerun the same command later (on shards or on the final file) and it carries
on from that row. Final files are only written once every base row is seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MS = ROOT / "data" / "msmarco"
EMB = MS / "emb"
GT = MS / "gt"
N_BASE = 8_841_823
SHARD_ROWS = 50_000
MSMARCO_SETS = ("dev", "dl19", "dl20", "label", "load")
WORKLOAD_SETS = ("drg", "subq")
EMPTY_ID = np.iinfo(np.int32).max


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------ inputs
def query_path(name: str, dim: int) -> Path:
    if name in MSMARCO_SETS:
        return EMB / "queries" / f"{name}.{dim}.f16"
    if name in WORKLOAD_SETS:
        return ROOT / "data" / "workloads" / name / f"queries.{dim}.f16"
    raise SystemExit(f"unknown query set {name!r}; known: {MSMARCO_SETS + WORKLOAD_SETS}")


def load_queries(name: str, dim: int) -> tuple[np.ndarray, str]:
    p = query_path(name, dim)
    raw = p.read_bytes()
    q = np.frombuffer(raw, dtype="<f2").reshape(-1, dim).astype(np.float32)
    if not np.isfinite(q).all():
        raise SystemExit(f"{p}: non-finite values")
    return q, hashlib.sha1(raw).hexdigest()


class Base:
    """Rows of the f16 base, from the final file or from finished shards."""

    def __init__(self, dim: int, source: str = "auto"):
        self.dim = dim
        final = EMB / f"base{dim}.f16"
        if source == "auto":
            source = "file" if final.exists() else "shards"
        if source == "file":
            self.mm = np.memmap(final, dtype="<f2", mode="r").reshape(-1, dim)
            self.n = len(self.mm)
            self.desc = str(final.relative_to(ROOT))
            if self.n != N_BASE:
                raise SystemExit(f"{final}: {self.n} rows, expected {N_BASE}")
        else:
            d = EMB / ("shards_backup" if source == "shards" else source)  # an absolute path replaces EMB
            self.mm, self.shards = None, []
            k = 0
            while True:
                p = d / f"base{dim}.{k:04d}.f16"
                rows = min(SHARD_ROWS, N_BASE - k * SHARD_ROWS)
                if rows <= 0 or not p.exists() or p.stat().st_size != rows * dim * 2:
                    break
                self.shards.append(p)
                k += 1
            self.n = min(k * SHARD_ROWS, N_BASE)
            self.desc = f"{d.relative_to(ROOT) if d.is_relative_to(ROOT) else d} ({k} shards)"

    def rows(self, a: int, b: int) -> np.ndarray:
        """Rows [a, b) as f16 (a view or a fresh array; never the whole file)."""
        if self.mm is not None:
            return self.mm[a:b]
        parts = []
        for k in range(a // SHARD_ROWS, (b - 1) // SHARD_ROWS + 1):
            lo, hi = max(a, k * SHARD_ROWS), min(b, (k + 1) * SHARD_ROWS)
            parts.append(
                np.fromfile(self.shards[k], dtype="<f2", count=(hi - lo) * self.dim,
                            offset=(lo - k * SHARD_ROWS) * self.dim * 2)
            )
        return np.concatenate(parts).reshape(-1, self.dim)

    def digest(self, a: int, b: int) -> str:
        return hashlib.sha1(np.ascontiguousarray(self.rows(a, b)).tobytes()).hexdigest()


# ------------------------------------------------------------------ top-k
def merge_topk(ids: np.ndarray, scores: np.ndarray, cq: np.ndarray, cid: np.ndarray, cs: np.ndarray) -> None:
    """Merge candidates (query row cq, id cid, score cs) into the running
    top-k `ids`/`scores` (nq x k, best first), in place. Order is score desc,
    then id asc, so the result does not depend on the order candidates arrive.
    Empty slots hold (-inf, EMPTY_ID) and sort last."""
    nq, k = ids.shape
    if len(cq) == 0:
        return
    touched = np.unique(cq)
    # Only the queries that received candidates need re-sorting.
    remap = np.full(nq, -1, dtype=np.int64)
    remap[touched] = np.arange(len(touched))
    q_all = np.concatenate([np.repeat(np.arange(len(touched)), k), remap[cq]])
    id_all = np.concatenate([ids[touched].ravel(), cid])
    s_all = np.concatenate([scores[touched].ravel(), cs])
    order = np.lexsort((id_all, -s_all, q_all))
    q_sorted = q_all[order]
    starts = np.searchsorted(q_sorted, np.arange(len(touched)))
    take = order[(starts[:, None] + np.arange(k)[None, :]).ravel()]
    ids[touched] = id_all[take].reshape(-1, k)
    scores[touched] = s_all[take].reshape(-1, k)


def scan_block(block: np.ndarray, row0: int, queries: np.ndarray, ids: np.ndarray, scores: np.ndarray,
               qa: int, qb: int, tile: int) -> None:
    """Fold base rows `block` (f32, global ids row0..) into the top-k of
    queries [qa, qb). Touches only those rows of ids/scores, so calls on
    disjoint query ranges can run in parallel threads."""
    k = ids.shape[1]
    Q = queries[qa:qb]
    my_ids, my_scores = ids[qa:qb], scores[qa:qb]
    thr = my_scores[:, k - 1].copy()  # -inf until k rows have been seen
    cq, cid, cs, pending = [], [], [], 0
    S_buf = np.empty((len(Q), tile), dtype=np.float32)
    for t0 in range(0, len(block), tile):
        B = block[t0 : t0 + tile]
        S = np.matmul(Q, B.T, out=S_buf[:, : len(B)])  # sgemm; (nq, nb)
        if np.isneginf(thr[0]) and len(B) >= k:
            # First tile ever: no threshold yet. Take this tile's k-th best.
            thr = np.partition(S, len(B) - k, axis=1)[:, len(B) - k]
        # Two steps, because almost no query has a candidate in a given tile
        # once a few hundred thousand rows are in: a row max (cheap, SIMD)
        # picks the queries that do, and only their rows are compared.
        # `>=` keeps every tie with the current k-th score; merge_topk then
        # decides ties by id. The threshold may be stale (it only ever rises),
        # which over-selects slightly and never drops a hit.
        hit = np.flatnonzero(S.max(axis=1) >= thr)
        if len(hit):
            sub = S[hit]
            r, col = np.nonzero(sub >= thr[hit, None])
            cq.append(hit[r])
            cid.append((col + (row0 + t0)).astype(np.int32))
            cs.append(sub[r, col])
            pending += len(r)
        if pending > len(Q) * k // 2:
            # Many candidates (the first tiles): merge now to raise the threshold.
            merge_topk(my_ids, my_scores, np.concatenate(cq), np.concatenate(cid), np.concatenate(cs))
            thr = my_scores[:, k - 1].copy()
            cq, cid, cs, pending = [], [], [], 0
    if cq:
        merge_topk(my_ids, my_scores, np.concatenate(cq), np.concatenate(cid), np.concatenate(cs))


# ------------------------------------------------------------------ files
def write_vecs(path: Path, a: np.ndarray) -> None:
    """fvecs/ivecs: each row is an int32 length followed by the values."""
    n, k = a.shape
    out = np.empty((n, k + 1), dtype="<i4")
    out[:, 0] = k
    out[:, 1:] = a.astype("<i4") if a.dtype.kind == "i" else a.astype("<f4").view("<i4")
    tmp = path.with_name(path.name + ".tmp")
    out.tofile(tmp)
    tmp.rename(path)


def blas_name() -> str:
    cfg = np.show_config(mode="dicts")
    return str(cfg.get("Build Dependencies", {}).get("blas", {}).get("name", "unknown"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, required=True, choices=(768, 256))
    ap.add_argument("--sets", required=True, help="comma-separated query sets: " + ",".join(MSMARCO_SETS + WORKLOAD_SETS))
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--rows", type=int, default=None, help="use only the first ROWS base rows (subset run; needs --tag)")
    ap.add_argument("--nq", type=int, default=None, help="use only the first NQ queries of each set (subset run; needs --tag)")
    ap.add_argument("--tag", default=None, help="write to gt/<tag>/ instead of gt/")
    ap.add_argument("--base", default="auto", help="auto | file | shards | a directory of shards (absolute, or a name under emb/)")
    ap.add_argument("--block", type=int, default=262_144, help="base rows read and converted at a time")
    ap.add_argument("--tile", type=int, default=4096, help="base rows per sgemm call")
    ap.add_argument("--qblock", type=int, default=1024, help="queries per sgemm call")
    ap.add_argument("--threads", type=int, default=8, help="query blocks scanned in parallel (Accelerate threads sgemm itself too)")
    ap.add_argument("--ckpt-secs", type=float, default=120.0)
    ap.add_argument("--assume-gflops", type=float, default=1000.0,
                    help="rate used for the up-front time estimate (measured: ~1600 at 768-d, ~1075 at 256-d on an idle M5; 320-470 when shared)")
    ap.add_argument("--estimate", action="store_true", help="print the FLOP and time estimate and exit")
    ap.add_argument("--force", action="store_true", help="recompute sets whose output already exists")
    args = ap.parse_args()

    if (args.rows or args.nq) and not args.tag:
        raise SystemExit("--rows/--nq make a subset; give it a --tag so it cannot be mistaken for the full truth")
    dim, k = args.dim, args.k
    out_dir = GT / args.tag if args.tag else GT
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [s for s in args.sets.split(",") if s]
    out = lambda s, ext: out_dir / f"{s}.d{dim}.top{k}.{ext}"  # noqa: E731
    if not args.force:
        done = [s for s in names if out(s, "ivecs").exists() and out(s, "fvecs").exists()]
        for s in done:
            log(f"{s}.d{dim}: output exists, skipping (use --force to redo)")
        names = [s for s in names if s not in done]
    if not names:
        return

    qs, shas, spans, off = [], {}, {}, 0
    for s in names:
        q, sha = load_queries(s, dim)
        if args.nq:
            q = q[: args.nq]
        qs.append(q)
        shas[s] = sha
        spans[s] = (off, off + len(q))
        off += len(q)
    queries = np.ascontiguousarray(np.concatenate(qs))
    nq = len(queries)

    base = Base(dim, args.base)
    n_target = min(args.rows, N_BASE) if args.rows else N_BASE
    n_avail = min(base.n, n_target)

    flops = 2.0 * n_target * nq * dim
    est = flops / (args.assume_gflops * 1e9)
    log(f"numpy {np.__version__}, BLAS = {blas_name()}")
    log(f"base {base.desc}: {base.n:,} rows available, target {n_target:,} x {dim}")
    log(f"queries: {nq:,} = " + ", ".join(f"{s} {b - a:,}" for s, (a, b) in spans.items()))
    log(f"estimate: 2 x {n_target:,} x {nq:,} x {dim} = {flops:.3e} flops; "
        f"at {args.assume_gflops:.0f} GFLOP/s effective (sgemm + selection) = {est / 60:.1f} min")
    if args.estimate:
        return
    if blas_name() != "accelerate":
        log("WARNING: numpy is not linked against Accelerate; expect a different sgemm rate")

    # -------- state, possibly from a checkpoint
    key = hashlib.sha1(json.dumps([dim, k, args.nq, sorted(shas.items()), names]).encode()).hexdigest()[:12]
    ckpt = out_dir / f".ckpt.d{dim}.{key}.npz"
    ids = np.full((nq, k), EMPTY_ID, dtype=np.int32)
    scores = np.full((nq, k), -np.inf, dtype=np.float32)
    rows_done, spent, head_sha, tail_sha = 0, 0.0, None, None
    if ckpt.exists():
        z = np.load(ckpt)
        rows_done, spent = int(z["rows_done"]), float(z["seconds"])
        if rows_done > n_target:
            raise SystemExit(f"checkpoint {ckpt} covers {rows_done} rows, more than the target {n_target}")
        ids, scores = z["ids"], z["scores"]
        head_sha, tail_sha = str(z["head_sha"]), str(z["tail_sha"])
        # The base may now be a different file (shards before, final file now).
        # Check that the rows already folded in are the same bytes.
        a = max(0, rows_done - 1000)
        if base.digest(0, min(1000, rows_done)) != head_sha or base.digest(a, rows_done) != tail_sha:
            raise SystemExit(f"checkpoint {ckpt} was made from different base bytes; delete it to start over")
        log(f"resuming from {ckpt.name}: {rows_done:,} rows done, {spent / 60:.1f} min spent so far")
    if n_avail <= rows_done and rows_done < n_target:
        raise SystemExit(f"no new base rows: {rows_done:,} done, {n_avail:,} available, {n_target:,} needed")

    def save_ckpt() -> None:
        a = max(0, rows_done - 1000)
        tmp = ckpt.with_name(ckpt.name + ".tmp.npz")
        np.savez(tmp, rows_done=rows_done, seconds=spent + time.time() - t_start, ids=ids, scores=scores,
                 head_sha=base.digest(0, min(1000, rows_done)), tail_sha=base.digest(a, rows_done))
        tmp.rename(ckpt)

    # -------- the pass
    t_start = time.time()
    last_ckpt = t_start
    first_row = rows_done
    qranges = [(a, min(a + args.qblock, nq)) for a in range(0, nq, args.qblock)]
    with ThreadPoolExecutor(args.threads) as pool:
        while rows_done < n_avail:
            a, b = rows_done, min(rows_done + args.block, n_avail)
            t0 = time.time()
            block = np.ascontiguousarray(base.rows(a, b), dtype=np.float32)
            if not np.isfinite(block).all():
                raise SystemExit(f"non-finite values in base rows {a}..{b}")
            t_read = time.time() - t0
            list(pool.map(lambda r: scan_block(block, a, queries, ids, scores, r[0], r[1], args.tile), qranges))
            rows_done = b
            dt = time.time() - t0
            run = time.time() - t_start
            rate = 2.0 * (rows_done - first_row) * nq * dim / run / 1e9
            eta = (n_target - rows_done) / ((rows_done - first_row) / run)
            log(f"rows {rows_done:>9,}/{n_target:,}  block {dt:5.1f}s (read+f32 {t_read:4.1f}s) "
                f"{2.0 * (b - a) * nq * dim / dt / 1e9:6.1f} GFLOP/s  run avg {rate:6.1f}  ETA {eta / 60:5.1f} min")
            if time.time() - last_ckpt > args.ckpt_secs and rows_done < n_target:
                save_ckpt()
                last_ckpt = time.time()

    total = spent + time.time() - t_start
    if rows_done < n_target:
        save_ckpt()
        log(f"stopped at row {rows_done:,} of {n_target:,}: the base is not finished. "
            f"Checkpoint saved; rerun the same command to carry on.")
        return

    assert (ids != EMPTY_ID).all() and np.isfinite(scores).all()
    assert (np.diff(scores, axis=1) <= 0).all(), "scores not sorted"
    for s, (a, b) in spans.items():
        write_vecs(out(s, "ivecs"), ids[a:b])
        write_vecs(out(s, "fvecs"), scores[a:b])
        meta = {
            "set": s, "dim": dim, "k": k, "n_queries": b - a, "n_base": n_target,
            "query_file": str(query_path(s, dim).relative_to(ROOT)), "query_sha1": shas[s],
            "base": base.desc, "metric": "inner product, f32 arithmetic on the f16-stored vectors",
            "order": "score desc, then id asc",
            "numpy": np.__version__, "blas": blas_name(),
            "flops_this_set": 2.0 * n_target * (b - a) * dim,
            "pass_seconds_all_sets": round(total, 1), "pass_queries_all_sets": nq,
            "pass_gflops": round(2.0 * n_target * nq * dim / total / 1e9, 1),
            "seconds_this_set_pro_rata": round(total * (b - a) / nq, 1),
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        out(s, "json").write_text(json.dumps(meta, indent=2) + "\n")
        log(f"wrote {out(s, '{ivecs,fvecs,json}').relative_to(ROOT)}  ({b - a:,} queries)")
    if ckpt.exists():
        ckpt.unlink()
    log(f"done: {nq:,} queries x {n_target:,} rows x {dim} in {total / 60:.1f} min "
        f"({2.0 * n_target * nq * dim / total / 1e9:.0f} GFLOP/s effective)")


if __name__ == "__main__":
    main()
