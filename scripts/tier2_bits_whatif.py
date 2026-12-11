# /// script
# dependencies = ["numpy"]
# ///
"""Cross-check, numpy only: the tier-2 ceiling test for the direct code at every bit width.

    uv run scripts/tier2_bits_whatif.py data/dbpedia100k

Same test as section 1 of `bench <dir> ivfq` (rerank the exact 256-d top-500 with
a per-vector min/max scalar code of x, recall@50 vs exact 256-d), written
independently of the Rust engine. It mirrors the Rust encoder: lo is rounded
down and hi up to f16, a zero range encodes as all-zero codes. Its rows should
match the "direct" rows of the bench to about 1e-3 (ties and float order differ).
The residual variant needs the index's anchors and is only in the bench.
"""
import sys
import numpy as np

def fvecs(path, d_keep):
    raw = np.memmap(path, dtype="<f4", mode="r")
    dim = int(raw[:1].view("<i4")[0])
    m = raw.reshape(-1, dim + 1)[:, 1 : 1 + d_keep]
    m = np.array(m, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)

d = sys.argv[1]
base, q = fvecs(f"{d}/base.fvecs", 256), fvecs(f"{d}/queries.fvecs", 256)
scores = q @ base.T
top = np.argsort(-scores, axis=1)[:, :500]
truth = top[:, :50]

def ceiling(decoded):
    s = np.einsum("qd,qnd->qn", q, decoded[top])
    order = np.argsort(-s, axis=1, kind="stable")[:, :50]
    got = np.take_along_axis(top, order, axis=1)
    rec = np.mean([len(set(g) & set(t)) / 50 for g, t in zip(got, truth)])
    err = s - np.take_along_axis(scores, top, axis=1)
    return rec, float(np.sqrt(np.mean(err**2)))

# Per-vector range as f16, rounded outwards so every coordinate is inside it
# (astype rounds to nearest; step one f16 outwards where that landed inside).
mn, mx = base.min(axis=1, keepdims=True), base.max(axis=1, keepdims=True)
lo16, hi16 = mn.astype(np.float16), mx.astype(np.float16)
lo16 = np.where(lo16.astype(np.float32) > mn, np.nextafter(lo16, np.float16(-np.inf)), lo16)
hi16 = np.where(hi16.astype(np.float32) < mx, np.nextafter(hi16, np.float16(np.inf)), hi16)
lo, hi = lo16.astype(np.float32), hi16.astype(np.float32)
assert (lo <= mn).all() and (hi >= mx).all()

for bits in (4, 5, 6, 8):
    levels = 2**bits - 1
    step = (hi - lo) / levels
    # A constant vector has step 0: all codes 0, decodes to lo.
    inv_step = np.divide(1.0, step, out=np.zeros_like(step), where=step > 0)
    dec = lo + step * np.clip(np.rint((base - lo) * inv_step), 0, levels)
    rec, rmse = ceiling(dec)
    print(f"bits={bits} bytes={256*bits//8+4} recall@50={rec:.4f} score_rmse={rmse:.5f}")
