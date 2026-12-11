# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Shared pieces of the learned probe budget (T3): the feature definition,
the exported-tree evaluator, the three budget rules and the work / recall
metrics. Imported by budget_train.py and budget_eval.py; not a command.

Everything here works on the arrays budget_labels.py wrote
(data/budget/<set>.npz) and is written to be mirrored line by line in Rust:
docs/engine/budget_learned.md §3 is the specification, this file is the
reference implementation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUDGET = ROOT / "data" / "budget"
RESULTS = ROOT / "results" / "t3"
K = 50
H = 512                                   # scores handed to the rule: the 512 best, best first

# ---------------------------------------------------------------- features
TOP = 16                                  # s_1 .. s_16
GAPS = (2, 4, 8, 16, 32, 64)              # s_1 - s_i   (PLAN)
FAR_GAPS = (128, 256, 512)                # s_1 - s_i   (extra)
ENT_TOP = 64
ENT_T = 0.05                              # softmax temperature, in score units
EPS_COUNTS = (0.10, 0.15, 0.20)           # lists within eps of the best (extra; the eps-rule's own count)

FEATURES = (
    [f"s{i}" for i in range(1, TOP + 1)]
    + [f"gap{i}" for i in GAPS]
    + ["entropy64", "norm_ratio"]
    + [f"gap{i}" for i in FAR_GAPS]
    + [f"within{int(round(e * 100)):03d}" for e in EPS_COUNTS]
)
SPEC_FEATURES = FEATURES[: TOP + len(GAPS) + 2]     # the PLAN's list, without the extras


def features(scores: np.ndarray, ratio: np.ndarray, temperature: float = ENT_T) -> np.ndarray:
    """(nq, 512) f32 sorted scores and (nq,) f32 ratio -> (nq, 30) f32, columns as FEATURES.

    Arithmetic, so that Rust can reproduce it:
      s_i, gaps   f32; a gap is one f32 subtraction, exact to the last bit.
      within_e    count of j <= 512 with s_j >= s_1 - e, the comparison in f32
                  with floor = s_1 - (e as f32): Budget::Epsilon's own test.
      entropy64   f64: z_i = (s_i - s_1) / T from the f32 scores widened to f64,
                  w_i = exp(z_i), Z = sum w_i, E = sum w_i z_i, both summed
                  i = 1..64 in order; H = ln Z - E / Z; then cast to f32.
    """
    s = np.ascontiguousarray(scores, dtype=np.float32)
    assert s.ndim == 2 and s.shape[1] >= H
    s1 = s[:, 0]
    cols = [s[:, i] for i in range(TOP)]
    cols += [s1 - s[:, i - 1] for i in GAPS]
    z = (s[:, :ENT_TOP].astype(np.float64) - s1.astype(np.float64)[:, None]) / temperature
    w = np.exp(z)
    zsum = np.cumsum(w, axis=1)[:, -1]            # cumsum = strictly sequential summation
    esum = np.cumsum(w * z, axis=1)[:, -1]
    cols.append((np.log(zsum) - esum / zsum).astype(np.float32))
    cols.append(np.asarray(ratio, dtype=np.float32))
    cols += [s1 - s[:, i - 1] for i in FAR_GAPS]
    for e in EPS_COUNTS:
        floor = s1 - np.float32(e)
        cols.append((s[:, :H] >= floor[:, None]).sum(axis=1).astype(np.float32))
    x = np.stack(cols, axis=1).astype(np.float32)
    assert x.shape[1] == len(FEATURES) and np.isfinite(x).all()
    return x


# ---------------------------------------------------------------- the exported model
def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def raw_predict(model: dict, x: np.ndarray) -> np.ndarray:
    """The Rust tree walk, vectorised: raw = base + sum over trees (in order) of the leaf value. f64."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)      # features are f32, compared as f64
    out = np.full(len(x), model["base_score"], dtype=np.float64)
    rows = np.arange(len(x))
    for t in model["trees"]:
        feat = np.asarray(t["feature"], dtype=np.int64)
        thr = np.asarray(t["threshold"], dtype=np.float64)
        left = np.asarray(t["left"], dtype=np.int64)
        right = np.asarray(t["right"], dtype=np.int64)
        val = np.asarray(t["value"], dtype=np.float64)
        node = np.zeros(len(x), dtype=np.int64)
        while True:
            f = feat[node]
            live = f >= 0
            if not live.any():
                break
            go_left = x[rows, np.where(live, f, 0)] <= thr[node]
            node = np.where(live, np.where(go_left, left[node], right[node]), node)
        out += val[node]
    return out


def post(raw: np.ndarray, shift: float, p_min: int, p_cap: int) -> np.ndarray:
    """p = clamp(ceil(2^(raw + shift)), p_min, p_cap); the cap wins if p_min > p_cap."""
    p = np.ceil(np.exp2(np.asarray(raw, dtype=np.float64) + shift))
    return np.minimum(np.maximum(p, max(p_min, 1)), p_cap).astype(np.int64)


# ---------------------------------------------------------------- rules -> probes
def eps_count(scores: np.ndarray, eps: float) -> np.ndarray:
    s = scores[:, :H]
    return (s >= (s[:, 0] - np.float32(eps))[:, None]).sum(axis=1)


def eps_probes(scores: np.ndarray, eps: float, p_min: int, p_cap: int) -> np.ndarray:
    return np.minimum(np.maximum(eps_count(scores, eps), max(p_min, 1)), p_cap).astype(np.int64)


def codes_of(d: dict, p: np.ndarray) -> np.ndarray:
    return d["codes"][np.arange(len(p)), p - 1].astype(np.int64)


def hits_of(d: dict, p: np.ndarray) -> np.ndarray:
    return d["hits"][np.arange(len(p)), p - 1].astype(np.int64)


def bisect(mean_codes, target: float, lo: float, hi: float, iters: int = 60) -> float:
    """Smallest knob in [lo, hi] whose mean codes reaches `target` (mean codes is non-decreasing in the knob)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mean_codes(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def fit_eps(d: dict, target: float, p_min: int, p_cap: int) -> float:
    return bisect(lambda e: codes_of(d, eps_probes(d["scores"], e, p_min, p_cap)).mean(), target, 0.0, 1.0)


def fit_shift(d: dict, raw: np.ndarray, target: float, p_min: int, p_cap: int) -> float:
    return bisect(lambda s: codes_of(d, post(raw, s, p_min, p_cap)).mean(), target, -12.0, 12.0)


# ---------------------------------------------------------------- metrics
def clamp_set(n: int, p_cap: int = H) -> list[tuple[int, int]]:
    """The [p_min, p_cap] clamps compared at the budget of fixed nprobe n (duplicates removed, order kept)."""
    c = [(n // 2, min(2 * n, p_cap)), (32, p_cap), (1, p_cap), (n // 2, min(n * 3 // 2, p_cap)), (n // 4, min(n * 5 // 4, p_cap))]
    return list(dict.fromkeys(c))


def metrics(d: dict, p: np.ndarray, sel: np.ndarray | None = None, cap: int | None = None) -> dict:
    """Work and routing recall of a per-query probe count p (1..512). `cap`: the rule's p_cap, for share_at_cap."""
    c, h = codes_of(d, p), hits_of(d, p)
    if sel is not None:
        c, h, p = c[sel], h[sel], p[sel]
    r = h / K
    worst = max(1, round(len(r) * 0.01))
    p50, p99 = np.percentile(c, 50), np.percentile(c, 99)
    return {
        "queries": int(len(r)),
        "lists_mean": float(p.mean()),
        "codes_mean": float(c.mean()),
        "codes_p50": float(p50),
        "codes_p99": float(p99),
        "codes_p99_over_p50": float(p99 / p50),
        "routing_recall": float(r.mean()),
        "robustness_0.95": float((h >= 48).mean()),          # share of queries with routing recall >= 0.95
        "robustness_0.9": float((h >= 45).mean()),
        "worst_1pct": float(np.sort(r)[:worst].mean()),
        "share_at_cap": float((p == (p.max() if cap is None else cap)).mean()),
        "codes_cv2": float(c.var() / c.mean() ** 2),
    }


def load_set(name: str) -> dict:
    z = np.load(BUDGET / f"{name}.npz")
    return {k: z[k] for k in z.files}
