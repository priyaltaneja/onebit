# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0", "pytest>=8", "pytrec-eval-terrier>=0.5.6"]
# ///
"""Tests for scripts/eval_run.py: the metrics against pytrec_eval (the
trec_eval C code), and the recall and paired-test logic against hand cases.

    uv run scripts/test_eval_run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import pytrec_eval

sys.path.insert(0, str(Path(__file__).parent))
import eval_run as er  # noqa: E402
from gt import EMPTY_ID, merge_topk  # noqa: E402

MS = er.MS


def trec(run: er.Run, qrels: er.Qrels, min_rel: int) -> dict[str, float]:
    """Mean trec_eval measures. Scores fall with rank, so trec_eval's own
    ordering (score desc) is the run's rank order."""
    q = {str(k): {str(p): r for p, r in v.items()} for k, v in qrels.items()}
    r = {str(k): {str(p): float(len(v) - i) for i, p in enumerate(v)} for k, v in run.items()}
    graded = pytrec_eval.RelevanceEvaluator(q, {"ndcg_cut.10"})
    binary = pytrec_eval.RelevanceEvaluator(q, {"recip_rank", "recall.100,1000"}, relevance_level=min_rel)
    g, b = graded.evaluate(r), binary.evaluate(r)
    out = {"ndcg@10": np.mean([g[k]["ndcg_cut_10"] for k in q]),
           "recall@100": np.mean([b[k]["recall_100"] for k in q]),
           "recall@1000": np.mean([b[k]["recall_1000"] for k in q])}
    # trec_eval has no cutoff on recip_rank; cut the run at 10 for MRR@10.
    r10 = {k: dict(sorted(v.items(), key=lambda kv: -kv[1])[:10]) for k, v in r.items()}
    b10 = pytrec_eval.RelevanceEvaluator(q, {"recip_rank"}, relevance_level=min_rel).evaluate(r10)
    out["mrr@10"] = np.mean([b10[k]["recip_rank"] for k in q])
    return out


def random_case(rng, n_q, n_docs, depth, max_rel, with_negative=False):
    qrels, run = {}, {}
    for q in range(1, n_q + 1):
        judged = rng.choice(n_docs, size=rng.integers(1, 40), replace=False)
        lo = -1 if with_negative else 0
        rels = {int(p): int(rng.integers(lo, max_rel + 1)) for p in judged}
        rels[int(judged[0])] = max_rel  # at least one relevant
        qrels[q] = rels
        run[q] = [int(p) for p in rng.choice(n_docs, size=depth, replace=False)]
    return run, qrels


@pytest.mark.parametrize("max_rel,min_rel,depth,neg", [(1, 1, 100, False), (3, 2, 1000, False), (3, 2, 1000, True), (3, 1, 10, False)])
def test_metrics_match_trec_eval_on_random_runs(max_rel, min_rel, depth, neg):
    rng = np.random.default_rng(max_rel * 100 + depth)
    run, qrels = random_case(rng, n_q=300, n_docs=400 if depth <= 100 else 1500, depth=depth, max_rel=max_rel, with_negative=neg)
    _, vals, info = er.per_query(run, qrels, min_rel)
    mine, ref = er.summarise(vals), trec(run, qrels, min_rel)
    assert info["queries_missing_from_run"] == 0
    for name in mine:
        assert mine[name] == pytest.approx(ref[name], abs=1e-4), name  # pytrec_eval reports 4 decimals' worth of float32
    assert ("recall@1000" in mine) == (depth >= 1000)


def test_ndcg_hand_example():
    rels = {1: 3, 2: 2, 3: 0, 4: 1}
    run = [3, 1, 9, 4]
    dcg = 3 / np.log2(3) + 1 / np.log2(5)
    idcg = 3 / np.log2(2) + 2 / np.log2(3) + 1 / np.log2(4)
    assert er.ndcg_at(run, rels, 10) == pytest.approx(dcg / idcg)
    assert er.mrr_at(run, rels, 10, 2) == pytest.approx(1 / 2)
    assert er.mrr_at(run, rels, 10, 1) == pytest.approx(1 / 2)
    assert er.mrr_at([3, 9, 4], rels, 10, 2) == 0.0
    assert er.mrr_at([9] * 10 + [1], rels, 10, 1) == 0.0  # relevant at rank 11
    assert er.recall_at(run, rels, 100, 2) == pytest.approx(1 / 2)


def test_missing_query_scores_zero():
    qrels = {1: {5: 1}, 2: {6: 1}}
    _, vals, info = er.per_query({1: [5]}, qrels, 1)
    assert info["queries_missing_from_run"] == 1
    assert er.summarise(vals)["mrr@10"] == pytest.approx(0.5)


@pytest.mark.skipif(not (er.GT / "sub1m" / "dev.d768.top100.ivecs").exists(), reason="needs the sub1m subset run")
@pytest.mark.parametrize("s,min_rel", [("dev", 1), ("dl19", 2), ("dl20", 2)])
def test_metrics_match_trec_eval_on_real_runs(s, min_rel):
    """Real qrels and a real (subset) exact run, read through the ivecs path."""
    qrels = er.read_qrels(MS / f"qrels.{s}.tsv")
    run = er.read_run(er.GT / "sub1m" / f"{s}.d768.top100.ivecs", er.query_ids_path(s))
    _, vals, _ = er.per_query(run, qrels, min_rel)
    mine, ref = er.summarise(vals), trec(run, qrels, min_rel)
    for name in mine:
        assert mine[name] == pytest.approx(ref[name], abs=1e-4), name


def test_tsv_and_ivecs_runs_agree(tmp_path):
    ids = np.array([[7, 3, 9], [1, 2, 4]], dtype=np.int32)
    sc = np.array([[0.9, 0.8, 0.7], [0.5, 0.4, 0.3]], dtype=np.float32)
    er.write_run_tsv(tmp_path / "r.tsv", [11, 22], ids, sc)
    out = np.empty((2, 4), dtype="<i4"); out[:, 0] = 3; out[:, 1:] = ids
    out.tofile(tmp_path / "r.ivecs")
    (tmp_path / "q.ids").write_text("11\n22\n")
    assert er.read_run(tmp_path / "r.tsv") == er.read_run(tmp_path / "r.ivecs", tmp_path / "q.ids") == {11: [7, 3, 9], 22: [1, 2, 4]}


# --- recall with tie tolerance ------------------------------------------------


def test_recall_strict_and_tolerant():
    gt_ids = np.array([[10, 11, 12, 13, 14, 15]], dtype=np.int32)
    gt_sc = np.array([[0.9, 0.8, 0.70000, 0.69995, 0.5, 0.4]], dtype=np.float32)
    # k = 3. Id 13 is 5e-5 below the 3rd score: a tie under tau = 1e-4.
    r = er.recall_vs_truth(np.array([[10, 11, 13]], dtype=np.int32), gt_ids, gt_sc, 3, 1e-4)
    assert r["strict"]["recall"] == pytest.approx(2 / 3) and r["tolerant"]["recall"] == 1.0
    assert r["queries_changed_by_tolerance"] == 1
    # Id 14 is a real miss, and so is an id outside the stored truth.
    for miss in (14, 999):
        r = er.recall_vs_truth(np.array([[10, 11, miss]], dtype=np.int32), gt_ids, gt_sc, 3, 1e-4)
        assert r["tolerant"]["recall"] == pytest.approx(2 / 3) and r["ambiguous_queries_counted_as_misses"] == 0
    # tau = 0 still accepts exact ties, nothing else.
    r = er.recall_vs_truth(np.array([[10, 11, 13]], dtype=np.int32), gt_ids, gt_sc, 3, 0.0)
    assert r["tolerant"]["recall"] == pytest.approx(2 / 3)


def test_recall_tie_group_past_the_stored_list():
    gt_ids = np.array([[1, 2, 3, 4]], dtype=np.int32)
    gt_sc = np.array([[0.9, 0.5, 0.5, 0.5]], dtype=np.float32)  # the tie at rank 2 runs off the end
    run = np.array([[1, 77]], dtype=np.int32)
    r = er.recall_vs_truth(run, gt_ids, gt_sc, 2, 1e-4)
    assert r["ambiguous_queries_counted_as_misses"] == 1 and r["tolerant"]["recall"] == 0.5
    r = er.recall_vs_truth(run, gt_ids, gt_sc, 2, 1e-4, rescore=lambda qi, ids: np.full(len(ids), 0.5, dtype=np.float32))
    assert r["tolerant"]["recall"] == 1.0 and r["hits_found_by_rescoring_outside_stored_truth"] == 1


# --- paired tests ----------------------------------------------------------------


def test_paired_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(1)
    a = rng.random(2000)
    r = er.paired(a, a + 0.01 + 0.05 * rng.standard_normal(2000), n_perm=20_000)
    assert r["ci95"][0] < 0.01 < r["ci95"][1] and r["ci95"][0] > 0 and r["p_randomisation"] < 0.001
    # The bootstrap CI half-width should be about 1.96 standard errors.
    assert (r["ci95"][1] - r["ci95"][0]) / 2 == pytest.approx(1.96 * 0.05 / np.sqrt(2000), rel=0.1)
    r = er.paired(a, a + 0.05 * rng.standard_normal(2000), n_perm=20_000)
    assert r["ci95"][0] < 0 < r["ci95"][1] and r["p_randomisation"] > 0.01
    r = er.paired(a, a.copy(), n_perm=1000)
    assert r["mean_delta"] == 0 and r["p_randomisation"] == 1.0


def test_randomisation_p_matches_exact_enumeration():
    d = np.array([0.3, -0.1, 0.2, 0.4, -0.05, 0.15, 0.25, 0.1])
    signs = np.array([[1 if (m >> i) & 1 else -1 for i in range(8)] for m in range(256)])
    exact = (np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-15).mean()
    r = er.paired(np.zeros(8), d, n_perm=200_000)
    assert r["p_randomisation"] == pytest.approx(exact, abs=0.003)


# --- gt.py's merge rule ------------------------------------------------------------


def test_merge_topk_is_score_desc_then_id_asc_in_any_arrival_order():
    rng = np.random.default_rng(0)
    nq, k, n = 5, 10, 400
    scores = rng.integers(0, 12, size=(nq, n)).astype(np.float32)  # many exact ties
    want = np.stack([np.lexsort((np.arange(n), -scores[q]))[:k] for q in range(nq)])
    for trial in range(5):
        ids = np.full((nq, k), EMPTY_ID, dtype=np.int32)
        sc = np.full((nq, k), -np.inf, dtype=np.float32)
        order = rng.permutation(n)
        for part in np.array_split(order, 7):
            cq = np.repeat(np.arange(nq), len(part))
            cid = np.tile(part, nq).astype(np.int32)
            merge_topk(ids, sc, cq, cid, scores[cq, cid])
        assert (ids == want).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
