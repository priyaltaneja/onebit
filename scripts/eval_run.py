# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Relevance metrics and recall from run files (milestone 5b).

  metrics    nDCG@10, MRR@10, recall@100/@1000 of one run against qrels
  compare    paired per-query deltas of two runs: bootstrap CI + randomisation test
  recall     recall@k against exact ground truth, strict and with tie tolerance
  baselines  exact 768-d and exact 256-d runs from the ground truth, their
             metrics, the paired delta, and the 256-d ceiling's recall vs 768-d

A run is either
  * a TSV, `qid \\t rank \\t pid \\t score` (rank from 1; the score column is
    optional and unused: the rank is what is scored), or
  * an .ivecs of pids, one row per query, plus `--qids FILE` with one qid per
    line in the same row order (e.g. data/msmarco/emb/queries/dev.ids).

Examples:
  uv run scripts/eval_run.py metrics --run my.tsv --qrels data/msmarco/qrels.dev.tsv
  uv run scripts/eval_run.py metrics --run out.ivecs --qids data/msmarco/emb/queries/dev.ids \\
      --qrels data/msmarco/qrels.dev.tsv
  uv run scripts/eval_run.py compare --run-a exact768.tsv --run-b mine.tsv --qrels data/msmarco/qrels.dev.tsv
  uv run scripts/eval_run.py recall --run out.ivecs --set dev --dim 256 --k 50
  uv run scripts/eval_run.py baselines

Definitions are in docs/groundtruth.md; scripts/test_eval_run.py checks them
against pytrec_eval.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gt import EMB, GT, MS, ROOT, Base, load_queries  # noqa: E402

RES = ROOT / "results" / "gt"
TAU = 1e-4
# Model card of Snowflake/snowflake-arctic-embed-m-v1.5 (README metadata, read
# 2026-12-11): "MTEB MSMARCO", split dev, 768-d float. Same 6,980 queries and
# 8.84M passages as here. Values are fractions, not percent.
PUBLISHED_DEV_768 = {"mrr@10": 0.35473, "ndcg@10": 0.42027, "recall@100": 0.89878}
SANITY_TOLERANCE = 0.01

Run = dict[int, list[int]]
Qrels = dict[int, dict[int, int]]


# ------------------------------------------------------------------ reading
def read_vecs(p: Path, dtype: str) -> np.ndarray:
    a = np.fromfile(p, dtype="<i4")
    return a.reshape(-1, a[0] + 1)[:, 1:].view(dtype)


def read_qrels(p: Path) -> Qrels:
    """`qid \\t pid \\t rel` (this repo) or TREC `qid 0 pid rel`."""
    q: Qrels = {}
    for line in open(p):
        f = line.split()
        if not f:
            continue
        qid, pid, rel = (int(f[0]), int(f[1]), int(f[2])) if len(f) == 3 else (int(f[0]), int(f[2]), int(f[3]))
        q.setdefault(qid, {})[pid] = rel
    return q


def read_qids(p: Path) -> list[int]:
    return [int(x) for x in open(p).read().split()]


def read_run(p: Path, qids: Path | None = None) -> Run:
    if p.suffix == ".ivecs":
        if qids is None:
            raise SystemExit(f"{p}: an .ivecs run needs --qids")
        ids, names = read_vecs(p, "<i4"), read_qids(qids)
        if len(ids) != len(names):
            raise SystemExit(f"{p}: {len(ids)} rows but {qids} has {len(names)} qids")
        return {q: row.tolist() for q, row in zip(names, ids)}
    rows: dict[int, list[tuple[int, int]]] = {}
    for line in open(p):
        f = line.split("\t")
        if len(f) < 3:
            raise SystemExit(f"{p}: expected `qid \\t rank \\t pid [\\t score]`, got {line!r}")
        rows.setdefault(int(f[0]), []).append((int(f[1]), int(f[2])))
    run: Run = {}
    for q, r in rows.items():
        r.sort()
        pids = [pid for _, pid in r]
        if len(set(pids)) != len(pids):
            raise SystemExit(f"{p}: query {q} lists a pid twice")
        run[q] = pids
    return run


def write_run_tsv(p: Path, qids: list[int], ids: np.ndarray, scores: np.ndarray) -> None:
    with open(p, "w") as f:
        for q, row, sc in zip(qids, ids.tolist(), scores.tolist()):
            for r, (pid, s) in enumerate(zip(row, sc), 1):
                f.write(f"{q}\t{r}\t{pid}\t{s:.7f}\n")


# ------------------------------------------------------------------ metrics
def ndcg_at(pids: list[int], rels: dict[int, int], k: int) -> float:
    """trec_eval ndcg_cut: gain = grade (negatives count as 0), discount
    1/log2(rank + 1), ideal = the query's judged grades sorted descending."""
    dcg = sum(max(rels.get(p, 0), 0) / math.log2(i + 2) for i, p in enumerate(pids[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at(pids: list[int], rels: dict[int, int], k: int, min_rel: int) -> float:
    for i, p in enumerate(pids[:k]):
        if rels.get(p, 0) >= min_rel:
            return 1.0 / (i + 1)
    return 0.0


def recall_at(pids: list[int], rels: dict[int, int], k: int, min_rel: int) -> float:
    n_rel = sum(1 for r in rels.values() if r >= min_rel)
    if n_rel == 0:
        return float("nan")
    return sum(1 for p in pids[:k] if rels.get(p, 0) >= min_rel) / n_rel


def default_min_rel(qrels: Qrels) -> int:
    """MS MARCO dev is binary (relevant = 1). TREC DL is graded 0..3, and the
    TREC convention for binary measures is relevant = grade >= 2."""
    return 2 if max(max(r.values()) for r in qrels.values()) > 1 else 1


def per_query(run: Run, qrels: Qrels, min_rel: int) -> tuple[list[int], dict[str, np.ndarray], dict]:
    """Per-query values over every qrels query. A query the run does not
    contain scores 0, as in the official MS MARCO evaluator (and `trec_eval -c`)."""
    qids = sorted(qrels)
    depth = min((len(run[q]) for q in qids if q in run), default=0)
    names = ["ndcg@10", "mrr@10"] + [f"recall@{k}" for k in (100, 1000) if depth >= k]
    vals: dict[str, list[float]] = {n: [] for n in names}
    for q in qids:
        pids, rels = run.get(q, []), qrels[q]
        vals["ndcg@10"].append(ndcg_at(pids, rels, 10))
        vals["mrr@10"].append(mrr_at(pids, rels, 10, min_rel))
        for k in (100, 1000):
            if f"recall@{k}" in vals:
                vals[f"recall@{k}"].append(recall_at(pids, rels, k, min_rel))
    info = {
        "queries": len(qids), "queries_missing_from_run": sum(q not in run for q in qids),
        "run_queries_without_qrels": sum(q not in qrels for q in run),
        "run_depth": depth, "binary_relevance_threshold": min_rel,
    }
    return qids, {n: np.array(v) for n, v in vals.items()}, info


def summarise(vals: dict[str, np.ndarray]) -> dict[str, float]:
    return {n: float(np.nanmean(v)) for n, v in vals.items()}


# ------------------------------------------------------------------ paired tests
def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, n_perm: int = 100_000, seed: int = 0) -> dict:
    """b - a per query. Percentile bootstrap 95% CI of the mean delta
    (resampling queries), and a two-sided paired randomisation (sign-flip)
    test of mean delta = 0."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (b - a)[ok]
    n = len(d)
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    boot = np.concatenate([d[rng.integers(0, n, size=(c, n))].mean(axis=1) for c in _chunks(n_boot, n)])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    ge = 0
    for c in _chunks(n_perm, n):
        signs = rng.integers(0, 2, size=(c, n), dtype=np.int8) * 2 - 1
        ge += int((np.abs((signs * d).mean(axis=1)) >= abs(obs) - 1e-15).sum())
    return {
        "n": n, "mean_a": float(a[ok].mean()), "mean_b": float(b[ok].mean()), "mean_delta": obs,
        "ci95": [float(lo), float(hi)], "p_randomisation": (ge + 1) / (n_perm + 1),
        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
        "bootstrap_resamples": n_boot, "randomisation_samples": n_perm,
    }


def _chunks(total: int, n: int, budget: int = 8_000_000) -> list[int]:
    step = max(1, budget // max(n, 1))
    return [min(step, total - i) for i in range(0, total, step)]


# ------------------------------------------------------------------ recall vs exact truth
def recall_vs_truth(run_ids: np.ndarray, gt_ids: np.ndarray, gt_scores: np.ndarray, k: int, tau: float = TAU,
                    rescore=None) -> dict:
    """Recall@k of `run_ids` (nq x >=k) against exact truth (nq x K, K >= k).

    strict:   |run[:k] ∩ truth[:k]| / k
    tolerant: a retrieved id is a hit if its exact score >= s_k - tau, where
              s_k is the exact k-th score. Hits are capped at k (they cannot
              exceed it: the run's ids are distinct).

    The exact score of a retrieved id is read from the stored truth when the id
    is in the top K. An id outside the top K has an exact score <= s_K, so it
    is a certain miss whenever s_K < s_k - tau. Only if the tie group reaches
    past rank K is the stored truth not enough; then `rescore(qi, ids)` is
    called for exact scores, or, without it, the id counts as a miss and the
    query is reported as ambiguous."""
    nq, K = gt_ids.shape
    assert run_ids.shape[0] == nq and run_ids.shape[1] >= k and K >= k
    strict, tol, ambiguous, rescued = np.empty(nq), np.empty(nq), 0, 0
    for i in range(nq):
        r = run_ids[i, :k]
        assert len(set(r.tolist())) == k, f"query row {i}: duplicate ids in the run"
        strict[i] = np.isin(r, gt_ids[i, :k]).mean()
        cut = gt_scores[i, k - 1] - tau
        hits = int(np.isin(r, gt_ids[i][gt_scores[i] >= cut]).sum())
        if gt_scores[i, K - 1] >= cut:  # tie group runs off the end of the stored list
            outside = r[~np.isin(r, gt_ids[i])]
            if len(outside):
                if rescore is not None:
                    extra = int((rescore(i, outside) >= cut).sum())
                    hits += extra
                    rescued += extra
                else:
                    ambiguous += 1
        tol[i] = hits / k
    worst = max(1, int(round(nq * 0.01)))
    out = {"k": k, "tau": tau, "queries": nq, "ambiguous_queries_counted_as_misses": ambiguous,
           "hits_found_by_rescoring_outside_stored_truth": rescued}
    for name, v in (("strict", strict), ("tolerant", tol)):
        out[name] = {"recall": float(v.mean()), "robustness_0.9": float((v >= 0.9).mean()),
                     "worst_1pct_mean": float(np.sort(v)[:worst].mean()), "min": float(v.min())}
    out["queries_changed_by_tolerance"] = int((tol != strict).sum())
    return out


def make_rescorer(set_name: str, dim: int):
    """Exact f32 scores of arbitrary ids for one query, from the f16 base."""
    if not (EMB / f"base{dim}.f16").exists():
        return None
    base, (q, _) = Base(dim, "file"), load_queries(set_name, dim)
    return lambda qi, ids: base.mm[np.sort(ids)].astype(np.float32) @ q[qi]


def gt_paths(set_name: str, dim: int, tag: str | None) -> tuple[Path, Path]:
    d = GT / tag if tag else GT
    return d / f"{set_name}.d{dim}.top100.ivecs", d / f"{set_name}.d{dim}.top100.fvecs"


# ------------------------------------------------------------------ commands
def cmd_metrics(args) -> None:
    qrels = read_qrels(args.qrels)
    min_rel = args.min_rel or default_min_rel(qrels)
    _, vals, info = per_query(read_run(args.run, args.qids), qrels, min_rel)
    out = {"run": str(args.run), "qrels": str(args.qrels)} | info | summarise(vals)
    print(json.dumps(out, indent=2))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


def cmd_compare(args) -> None:
    qrels = read_qrels(args.qrels)
    min_rel = args.min_rel or default_min_rel(qrels)
    qids, va, ia = per_query(read_run(args.run_a, args.qids), qrels, min_rel)
    _, vb, ib = per_query(read_run(args.run_b, args.qids), qrels, min_rel)
    out = {"run_a": str(args.run_a), "run_b": str(args.run_b), "delta": "b - a", "info_a": ia, "info_b": ib}
    for n in va:
        if n in vb:
            out[n] = paired(va[n], vb[n], seed=args.seed)
            r = out[n]
            print(f"{n:11s} a {r['mean_a']:.4f}  b {r['mean_b']:.4f}  delta {r['mean_delta']:+.4f} "
                  f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  p = {r['p_randomisation']:.4g}  "
                  f"(+{r['wins']} / -{r['losses']} / ={r['ties']}, n = {r['n']})")
    if args.per_query:
        with open(args.per_query, "w") as f:
            names = [n for n in va if n in vb]
            f.write("qid\t" + "\t".join(f"{n}.a\t{n}.b\t{n}.delta" for n in names) + "\n")
            for i, q in enumerate(qids):
                f.write(f"{q}\t" + "\t".join(f"{va[n][i]:.6f}\t{vb[n][i]:.6f}\t{vb[n][i] - va[n][i]:+.6f}" for n in names) + "\n")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


def cmd_recall(args) -> None:
    gi, gs = gt_paths(args.set, args.dim, args.tag)
    gt_ids, gt_scores = read_vecs(gi, "<i4"), read_vecs(gs, "<f4")
    if args.run.suffix == ".ivecs":
        run_ids = read_vecs(args.run, "<i4")
    else:
        run, qids = read_run(args.run), read_qids(query_ids_path(args.set))
        run_ids = np.array([run[q][: args.k] for q in qids], dtype=np.int32)
    out = {"run": str(args.run), "truth": str(gi.relative_to(ROOT))}
    out |= recall_vs_truth(run_ids, gt_ids, gt_scores, args.k, args.tau, make_rescorer(args.set, args.dim))
    print(json.dumps(out, indent=2))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


def query_ids_path(set_name: str) -> Path:
    return EMB / "queries" / f"{set_name}.ids"


def cmd_baselines(args) -> None:
    """Exact 768-d (the headline reference) and exact 256-d (the ceiling row)."""
    runs_dir = (GT / args.tag if args.tag else GT) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"tag": args.tag or "full", "tau": args.tau, "sets": {}}
    lines = []
    for s in ("dev", "dl19", "dl20"):
        qids = read_qids(query_ids_path(s))
        qrels = read_qrels(MS / f"qrels.{s}.tsv")
        min_rel = default_min_rel(qrels)
        res: dict = {}
        vals = {}
        truth = {}
        for dim in (768, 256):
            gi, gs = gt_paths(s, dim, args.tag)
            ids, sc = read_vecs(gi, "<i4"), read_vecs(gs, "<f4")
            if args.tag:  # subset runs may hold only the first queries
                qids = qids[: len(ids)]
            truth[dim] = (ids, sc)
            write_run_tsv(runs_dir / f"exact{dim}.{s}.tsv", qids, ids, sc)
            run = {q: row.tolist() for q, row in zip(qids, ids)}
            sub_qrels = {q: qrels[q] for q in qids if q in qrels}
            _, vals[dim], info = per_query(run, sub_qrels, min_rel)
            res[f"exact{dim}"] = info | summarise(vals[dim])
        res["delta_256_minus_768"] = {n: paired(vals[768][n], vals[256][n]) for n in vals[768]}
        rescore = make_rescorer(s, 768) if not args.tag else None
        res["exact256_recall_vs_exact768"] = {
            f"@{k}": recall_vs_truth(truth[256][0], truth[768][0], truth[768][1], k, args.tau, rescore) for k in (10, 50, 100)
        }
        out["sets"][s] = res
        for dim in (768, 256):
            m = res[f"exact{dim}"]
            lines.append(f"{s:5s} exact {dim}-d  nDCG@10 {m['ndcg@10']:.4f}  MRR@10 {m['mrr@10']:.4f}  "
                         f"recall@100 {m['recall@100']:.4f}  (n = {m['queries']}, binary rel >= {min_rel})")
        for n in ("ndcg@10", "mrr@10"):
            r = res["delta_256_minus_768"][n]
            lines.append(f"{s:5s} 256 - 768  {n:8s} {r['mean_delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  p = {r['p_randomisation']:.4g}")
        for k in (10, 50, 100):
            r = res["exact256_recall_vs_exact768"][f"@{k}"]
            lines.append(f"{s:5s} ceiling    recall@{k:<3d} of exact 256-d vs exact 768-d truth: strict {r['strict']['recall']:.4f}  "
                         f"tolerant {r['tolerant']['recall']:.4f}  robustness-0.9 {r['tolerant']['robustness_0.9']:.3f}  "
                         f"worst-1% {r['tolerant']['worst_1pct_mean']:.3f}")
    if not args.tag:
        mine = out["sets"]["dev"]["exact768"]
        out["sanity_vs_model_card"] = {
            n: {"published": v, "here": mine[n], "diff": mine[n] - v, "flag": bool(abs(mine[n] - v) > SANITY_TOLERANCE)}
            for n, v in PUBLISHED_DEV_768.items()
        }
        for n, r in out["sanity_vs_model_card"].items():
            lines.append(f"sanity     dev exact 768-d {n:10s} here {r['here']:.4f}  model card {r['published']:.4f}  "
                         f"diff {r['diff']:+.4f}" + ("   <-- FLAG: off by more than 0.01" if r["flag"] else ""))
    c = out["sets"]["dev"]["exact256_recall_vs_exact768"]["@50"]["tolerant"]["recall"]
    out["decision_rule"] = {
        "input": "dev, exact 256-d recall@50 vs exact 768-d truth (tolerant)", "value": c, "threshold": 0.85,
        "tier2_moves_to_768d": bool(c < 0.85),
    }
    lines.append(f"decision rule (PLAN §1): ceiling recall@50 = {c:.4f} vs 0.85 -> "
                 + ("BELOW: tier 2 moves to the 768-d vector" if c < 0.85 else "at or above: tier 2 stays 256-d"))
    print("\n".join(lines))
    RES.mkdir(parents=True, exist_ok=True)
    name = f"baselines.{args.tag}.json" if args.tag else "baselines.json"
    (RES / name).write_text(json.dumps(out, indent=2) + "\n")
    (RES / name.replace(".json", ".txt")).write_text("\n".join(lines) + "\n")
    print(f"wrote results/gt/{name}; run files in {runs_dir.relative_to(ROOT)}/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("metrics")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--qids", type=Path)
    p.add_argument("--qrels", type=Path, required=True)
    p.add_argument("--min-rel", type=int, help="grade that counts as relevant for MRR and recall (default 1 for binary qrels, 2 for graded)")
    p.add_argument("--json", type=Path)

    p = sub.add_parser("compare")
    p.add_argument("--run-a", type=Path, required=True, help="the reference, e.g. exact 768-d")
    p.add_argument("--run-b", type=Path, required=True)
    p.add_argument("--qids", type=Path, help="for .ivecs runs")
    p.add_argument("--qrels", type=Path, required=True)
    p.add_argument("--min-rel", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-query", type=Path, help="write the per-query values and deltas here (TSV)")
    p.add_argument("--json", type=Path)

    p = sub.add_parser("recall")
    p.add_argument("--run", type=Path, required=True, help=".ivecs in the query set's row order, or a TSV run")
    p.add_argument("--set", required=True)
    p.add_argument("--dim", type=int, required=True, choices=(768, 256), help="which exact truth to score against")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--tau", type=float, default=TAU)
    p.add_argument("--tag", help="use the subset truth under gt/<tag>/")
    p.add_argument("--json", type=Path)

    p = sub.add_parser("baselines")
    p.add_argument("--tau", type=float, default=TAU)
    p.add_argument("--tag", help="use the subset truth under gt/<tag>/ (a smoke test, not a result)")

    args = ap.parse_args()
    {"metrics": cmd_metrics, "compare": cmd_compare, "recall": cmd_recall, "baselines": cmd_baselines}[args.cmd](args)


if __name__ == "__main__":
    main()
