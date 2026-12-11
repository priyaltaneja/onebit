# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Checks on scripts/gt.py. Each writes a small JSON under results/gt/.

  f64    Recompute a subset in float64 with a full sort (no thresholds, no
         tiles, no BLAS f32) and compare. Needs a gt.py subset run first:
           uv run scripts/gt.py --dim 256 --sets dev --rows 1000000 --tag sub1m
           uv run scripts/gt_check.py f64 --dim 256 --set dev --rows 1000000 --tag sub1m --nq 200
         The same on the full truth, for a few queries (1.4 GB of f64 scores for 20):
           uv run scripts/gt_check.py f64 --dim 768 --set dev --rows 8841823 --tag "" --nq 20

  rust   Export a small subset as fvecs, run the Rust `gt` binary (src/flat.rs,
         a scalar loop with its own TopK) and compare with gt.py on the same rows:
           uv run scripts/gt.py --dim 256 --sets dev --rows 200000 --nq 200 --tag sub200k
           uv run scripts/gt_check.py rust --dim 256 --set dev --rows 200000 --tag sub200k --nq 200

  noise  Measure how much scores move for reasons that are not relevance:
         f16 storage rounding, f32 vs f64 arithmetic, and "twin" passages (same
         tokens, embedded twice). This is where the tie tolerance comes from.
           uv run scripts/gt_check.py noise --rows 1000000

  final  After the base run: confirm the shards and the final file hold the
         same bytes for sampled rows (only meaningful while both exist), and
         print basic facts about the full ground-truth files.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt import EMB, GT, MS, N_BASE, ROOT, Base, load_queries  # noqa: E402

RES = ROOT / "results" / "gt"
NEAR_TIE = 1e-6


def read_vecs(p: Path, dtype: str) -> np.ndarray:
    a = np.fromfile(p, dtype="<i4")
    return a.reshape(-1, a[0] + 1)[:, 1:].view(dtype)


def write_fvecs(p: Path, a: np.ndarray) -> None:
    out = np.empty((a.shape[0], a.shape[1] + 1), dtype="<i4")
    out[:, 0] = a.shape[1]
    out[:, 1:] = a.astype("<f4").view("<i4")
    out.tofile(p)


def save(name: str, obj: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2) + "\n")
    print(f"wrote {(RES / name).relative_to(ROOT)}")


def compare(ids: np.ndarray, ref_ids: np.ndarray, ref_scores_of) -> dict:
    """ids vs ref_ids (both nq x k). `ref_scores_of(qi, id_array)` returns the
    reference scores. A differing id is excused only if its reference score is
    within NEAR_TIE of the reference k-th score: a swap between near-ties."""
    nq, k = ids.shape
    same_order = float((ids == ref_ids).all(axis=1).mean())
    overlap, unexcused, swapped = [], 0, 0
    for i in range(nq):
        a, b = set(ids[i].tolist()), set(ref_ids[i].tolist())
        overlap.append(len(a & b) / k)
        diff = np.array(sorted(a ^ b), dtype=np.int64)
        if len(diff):
            kth = ref_scores_of(i, ref_ids[i, -1:])[0]
            bad = np.abs(ref_scores_of(i, diff) - kth) >= NEAR_TIE
            unexcused += int(bad.sum())
            swapped += int((~bad).sum())
    return {
        "queries": nq, "k": k,
        "identical_ordered_lists": same_order,
        "mean_set_overlap": float(np.mean(overlap)),
        "queries_with_identical_sets": float(np.mean(np.array(overlap) == 1.0)),
        "ids_differing_but_near_tied": swapped,
        "ids_differing_not_near_tied": unexcused,
        "near_tie_abs_score": NEAR_TIE,
    }


# ------------------------------------------------------------------ f64
def cmd_f64(args) -> None:
    dim, n = args.dim, args.rows
    ids = read_vecs(GT / args.tag / f"{args.set}.d{dim}.top100.ivecs", "<i4")[: args.nq]
    sc = read_vecs(GT / args.tag / f"{args.set}.d{dim}.top100.fvecs", "<f4")[: args.nq]
    q, _ = load_queries(args.set, dim)
    q = q[: args.nq].astype(np.float64)
    base = Base(dim, "shards" if not (EMB / f"base{dim}.f16").exists() else "file")
    t = time.time()
    S = np.empty((len(q), n), dtype=np.float64)  # 200 x 1M x 8 B = 1.6 GB
    for a in range(0, n, 100_000):
        b = min(a + 100_000, n)
        S[:, a:b] = q @ base.rows(a, b).astype(np.float64).T
    # Stable sort of -score: ties stay in id order, i.e. (score desc, id asc).
    ref = np.argsort(-S, axis=1, kind="stable")[:, : ids.shape[1]].astype(np.int32)
    out = compare(ids, ref, lambda i, x: S[i, x])
    own = np.take_along_axis(S, ids.astype(np.int64), axis=1)
    out |= {
        "check": "gt.py (f32 sgemm, thresholds) vs numpy float64 full sort",
        "set": args.set, "dim": dim, "base_rows": n,
        "max_abs_f32_minus_f64_score": float(np.abs(sc - own).max()),
        "seconds": round(time.time() - t, 1),
    }
    print(json.dumps(out, indent=2))
    save(f"crosscheck.f64.{args.set}.d{dim}{'.full' if n == N_BASE else ''}.json", out)
    if out["ids_differing_not_near_tied"]:
        sys.exit("MISMATCH: gt.py disagrees with the float64 brute force beyond near-ties")


# ------------------------------------------------------------------ rust
def cmd_rust(args) -> None:
    dim, n = args.dim, args.rows
    binary = ROOT / "target" / "release" / "gt"
    if not binary.exists():
        sys.exit(f"{binary} not found; build it with `cargo build --release --bin gt`")
    ids = read_vecs(GT / args.tag / f"{args.set}.d{dim}.top100.ivecs", "<i4")[: args.nq]
    q, _ = load_queries(args.set, dim)
    q = q[: args.nq]
    base = Base(dim, "shards" if not (EMB / f"base{dim}.f16").exists() else "file")
    b32 = base.rows(0, n).astype(np.float32)
    tmp = GT / args.tag / "rust_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        write_fvecs(tmp / "base.fvecs", b32)
        write_fvecs(tmp / "queries.fvecs", q)
        t = time.time()
        r = subprocess.run([str(binary), str(tmp / "base.fvecs"), str(tmp / "queries.fvecs"), str(tmp / "gt.ivecs"), "100"],
                           capture_output=True, text=True)
        print(r.stderr.strip())
        if r.returncode:
            sys.exit("rust gt failed")
        rust = read_vecs(tmp / "gt.ivecs", "<i4")
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()
    S = q.astype(np.float64) @ b32.astype(np.float64).T
    out = compare(ids, rust, lambda i, x: S[i, x])
    out |= {
        "check": "gt.py vs Rust flat::search_batch (target/release/gt) on an fvecs export",
        "set": args.set, "dim": dim, "base_rows": n, "rust_seconds": round(time.time() - t, 1),
    }
    print(json.dumps(out, indent=2))
    save(f"crosscheck.rust.{args.set}.d{dim}.json", out)
    if out["ids_differing_not_near_tied"]:
        sys.exit("MISMATCH: gt.py disagrees with the Rust flat search beyond near-ties")


# ------------------------------------------------------------------ noise
def pct(x: np.ndarray) -> dict:
    x = np.abs(x)
    return {"mean": float(x.mean()), "p50": float(np.quantile(x, 0.5)), "p99": float(np.quantile(x, 0.99)),
            "p99.9": float(np.quantile(x, 0.999)), "max": float(x.max()), "n": int(x.size)}


def cmd_noise(args) -> None:
    rng = np.random.default_rng(0)
    out: dict = {"base_rows": args.rows}
    for dim in (768, 256):
        base = Base(dim, "shards" if not (EMB / f"base{dim}.f16").exists() else "file")
        q16 = np.fromfile(EMB / "queries" / f"dev.{dim}.f16", dtype="<f2").reshape(-1, dim)[:1000]
        b16 = base.rows(0, 20_000)
        q64, b64 = q16.astype(np.float64), b16.astype(np.float64)

        # (a) f32 vs f64 arithmetic on the same stored vectors.
        arith = (q16.astype(np.float32) @ b16.astype(np.float32).T).astype(np.float64) - q64 @ b64.T

        # (b) f16 storage rounding. The pre-rounding f32 vectors were not kept,
        # so make generic unit vectors with the same component sizes (a stored
        # vector plus 5% of another, re-normalised in f64), round them to f16,
        # and see how far scores move.
        def generic(x: np.ndarray) -> np.ndarray:
            y = x + 0.05 * x[rng.permutation(len(x))]
            return y / np.linalg.norm(y, axis=1, keepdims=True)

        gq, gb = generic(q64), generic(b64)
        rq, rb = gq.astype(np.float16).astype(np.float64), gb.astype(np.float16).astype(np.float64)
        store = rq @ rb.T - gq @ gb.T
        norms = np.linalg.norm(base.rows(0, 200_000).astype(np.float64), axis=1)
        out[f"d{dim}"] = {
            "f32_vs_f64_arithmetic_abs_score_diff": pct(arith),
            "f16_storage_rounding_abs_score_diff": pct(store),
            "f16_rounding_std": float(store.std()),
            "stored_norm_min_max": [float(norms.min()), float(norms.max())],
        }

    # (c) Twin passages: texts that differ only in letter case or whitespace.
    # (The collection has no byte-identical passages.) The model's tokenizer
    # is uncased and splits on whitespace, so both twins are the same token
    # ids, embedded twice in different batches with different padding, in fp16
    # on MPS. Any score gap between twins is pure pipeline noise, and it is
    # what makes "the" top-k arbitrary at a near-tie.
    t = time.time()
    seen: dict[int, int] = {}
    pairs = []
    with open(MS / "collection.tsv", "rb") as f:
        for i, line in enumerate(f):
            if i >= args.rows:
                break
            j = seen.setdefault(hash(b" ".join(line.split(b"\t", 1)[1].lower().split())), i)
            if j != i:
                pairs.append((j, i))
    del seen
    pairs_a = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    out["twins"] = {"rows_scanned": args.rows, "twin_rows": len(pairs), "scan_seconds": round(time.time() - t, 1),
                    "definition": "equal after lower-casing and collapsing whitespace; identical token ids for an uncased tokenizer"}
    if not len(pairs_a):
        print(json.dumps(out, indent=2))
        save("noise.json", out)
        return
    if len(pairs_a) > 3000:
        pairs_a = pairs_a[np.sort(rng.choice(len(pairs_a), 3000, replace=False))]
    for dim in (768, 256):
        base = Base(dim, "shards" if not (EMB / f"base{dim}.f16").exists() else "file")
        q = np.fromfile(EMB / "queries" / f"dev.{dim}.f16", dtype="<f2").reshape(-1, dim)[:1000].astype(np.float64)
        A = np.stack([base.rows(i, i + 1)[0] for i in pairs_a[:, 0]]).astype(np.float64)
        B = np.stack([base.rows(i, i + 1)[0] for i in pairs_a[:, 1]]).astype(np.float64)
        d = q @ (A - B).T  # (1000 queries, pairs)
        out["twins"][f"d{dim}"] = {
            "pairs_used": len(pairs_a),
            "pairs_bitwise_identical": float((A == B).all(axis=1).mean()),
            "cosine_between_copies_min": float(np.min(np.sum(A * B, axis=1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1))),
            "abs_score_gap_between_copies": pct(d),
            "share_of_gaps_over_1e-4": float((np.abs(d) > 1e-4).mean()),
            "share_of_gaps_over_1e-3": float((np.abs(d) > 1e-3).mean()),
        }
    print(json.dumps(out, indent=2))
    save("noise.json", out)


# ------------------------------------------------------------------ final
def cmd_final(args) -> None:
    rng = np.random.default_rng(0)
    out: dict = {}
    for dim in (768, 256):
        final = EMB / f"base{dim}.f16"
        if not final.exists():
            print(f"{final.name}: not there yet")
            continue
        f = Base(dim, "file")
        out[f"base{dim}_rows"] = f.n
        if (EMB / "shards_backup").exists():
            s = Base(dim, "shards")
            rows = np.sort(rng.choice(min(s.n, f.n) - 1000, 200, replace=False))
            ok = all(np.array_equal(np.asarray(f.rows(r, r + 1000)), s.rows(r, r + 1000)) for r in rows)
            out[f"base{dim}_matches_shards_backup_200x1000_rows"] = bool(ok)
    for p in sorted(GT.glob("*.top100.ivecs")):
        ids = read_vecs(p, "<i4")
        sc = read_vecs(p.with_suffix(".fvecs"), "<f4")
        gap = sc[:, 49] - sc[:, 50]
        tie100 = sc[:, 49] - sc[:, 99]
        out[p.name] = {
            "queries": len(ids), "id_max": int(ids.max()),
            "rows_have_distinct_ids": bool(all(len(set(r)) == len(r) for r in ids[:2000].tolist())),
            "share_gap50_51_under_1e-4": float((gap < 1e-4).mean()),
            "share_exact_tie_at_50_51": float((gap == 0).mean()),
            "share_where_rank100_within_1e-4_of_rank50": float((tie100 < 1e-4).mean()),
            "mean_top1_score": float(sc[:, 0].mean()), "mean_rank100_score": float(sc[:, 99].mean()),
        }
    print(json.dumps(out, indent=2))
    save("final_checks.json", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("f64", "rust"):
        p = sub.add_parser(name)
        p.add_argument("--dim", type=int, required=True, choices=(768, 256))
        p.add_argument("--set", default="dev")
        p.add_argument("--rows", type=int, required=True)
        p.add_argument("--tag", required=True)
        p.add_argument("--nq", type=int, default=200)
    p = sub.add_parser("noise")
    p.add_argument("--rows", type=int, default=1_000_000)
    sub.add_parser("final")
    args = ap.parse_args()
    {"f64": cmd_f64, "rust": cmd_rust, "noise": cmd_noise, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
