# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Cross-check the Rust ground truth against numpy (BLAS) for a sample of
queries. Two independent implementations agreeing is the only reason to trust
every recall number downstream.

Run:  uv run scripts/verify_gt.py data/dbpedia100k [N_CHECK=100]
"""

import sys
from pathlib import Path

import numpy as np


def read_fvecs(p: Path) -> np.ndarray:
    a = np.fromfile(p, dtype=np.float32)
    d = a[:1].view(np.int32)[0]
    return a.reshape(-1, d + 1)[:, 1:]


def read_ivecs(p: Path) -> np.ndarray:
    a = np.fromfile(p, dtype=np.int32)
    return a.reshape(-1, a[0] + 1)[:, 1:]


def main() -> None:
    d = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    base, q, gt = read_fvecs(d / "base.fvecs"), read_fvecs(d / "queries.fvecs")[:n], read_ivecs(d / "gt100.ivecs")[:n]
    k = gt.shape[1]
    scores = q @ base.T
    ref = np.argsort(-scores, axis=1, kind="stable")[:, :k]

    exact = (ref == gt).all(axis=1).mean()
    # Near-ties can legitimately swap order between implementations, so also
    # check set overlap and that the k-th score matches.
    overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(ref, gt)])
    kth_ref = np.take_along_axis(scores, ref[:, -1:], 1).ravel()
    kth_gt = np.take_along_axis(scores, gt[:, -1:], 1).ravel()
    print(f"checked {n} queries, k={k}")
    print(f"  identical ordered lists : {exact:.3f}")
    print(f"  mean set overlap        : {overlap:.5f}")
    print(f"  max |kth score diff|    : {np.abs(kth_ref - kth_gt).max():.2e}")
    if overlap < 0.999:
        sys.exit("MISMATCH: Rust ground truth disagrees with numpy")


if __name__ == "__main__":
    main()
