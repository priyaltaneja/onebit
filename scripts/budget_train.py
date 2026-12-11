# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0", "scikit-learn>=1.5"]
# ///
"""Train and export the learned probe budget (T3, PLAN §2.5 step 2).

  uv run scripts/budget_labels.py          # first: data/budget/{label,dev,subq}.npz
  uv run scripts/budget_train.py

Model: gradient-boosted regression trees, quantile (pinball) loss tau = 0.9,
on y = log2(label), label = smallest p with routing recall >= 0.97, censored
at 512 (the censored value is used as the target; docs/engine/budget_learned.md
§2 says why that is harmless for a quantile below the cap). 100 trees, depth
<= 6, <= 31 leaves.

Library: scikit-learn's HistGradientBoostingRegressor, the same histogram
algorithm as LightGBM. LightGBM and XGBoost wheels need a system libomp on
macOS, which this machine does not have; scikit-learn bundles its own.

Steps: 5-fold cross-validation on the (deduplicated) label queries; a table
of variants selected on the out-of-fold predictions only; the final model
trained on all label queries; evaluation on dev; export to JSON trees with a
check that the exported trees reproduce the library's predictions; 20 test
vectors for the Rust parity test.

Writes:
  results/t3/budget_model.json          the model (trees, post-transform, calibrations)
  results/t3/budget_test_vectors.json   20 x (512 scores, ratio) -> features -> raw -> p
  results/t3/train.json                 CV, variants, dev, importances
  data/budget/oof.npz                   out-of-fold raw predictions on label (for budget_eval.py)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_common as bc  # noqa: E402

TAU = 0.9
P_CAP = 512
PARAMS = dict(max_iter=100, max_depth=6, max_leaf_nodes=31, learning_rate=0.1, min_samples_leaf=40,
              l2_regularization=1.0, early_stopping=False, random_state=0)
BUDGETS = (64, 128, 256)


def clamps(n: int) -> dict[str, tuple[int, int]]:
    return {f"{lo}_{hi}": (lo, hi) for lo, hi in bc.clamp_set(n, P_CAP)}


def fit(x: np.ndarray, y: np.ndarray, tau: float = TAU, **over) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=tau, **{**PARAMS, **over}).fit(x, y)


def pinball(y: np.ndarray, pred: np.ndarray, tau: float = TAU) -> float:
    d = y - pred
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def oof_predict(x: np.ndarray, y: np.ndarray, tau: float = TAU, folds: int = 5, **over) -> tuple[np.ndarray, list]:
    oof = np.empty(len(y))
    per = []
    for tr, te in KFold(folds, shuffle=True, random_state=0).split(x):
        m = fit(x[tr], y[tr], tau, **over)
        oof[te] = m.predict(x[te])
        const = np.quantile(y[tr], tau)
        per.append({"pinball": pinball(y[te], oof[te], tau), "pinball_constant": pinball(y[te], np.full(len(te), const), tau),
                    "coverage": float((y[te] <= oof[te]).mean())})
    return oof, per


def export(m: HistGradientBoostingRegressor, names: list[str]) -> dict:
    trees = []
    for (pred,) in m._predictors:
        n = pred.nodes
        leaf = n["is_leaf"].astype(bool)
        assert not n["is_categorical"].any()
        trees.append({
            "feature": [-1 if l else int(f) for l, f in zip(leaf, n["feature_idx"])],
            "threshold": [0.0 if l else float(t) for l, t in zip(leaf, n["num_threshold"])],
            "left": [-1 if l else int(v) for l, v in zip(leaf, n["left"])],
            "right": [-1 if l else int(v) for l, v in zip(leaf, n["right"])],
            "value": [float(v) if l else 0.0 for l, v in zip(leaf, n["value"])],
        })
    return {"base_score": float(np.ravel(m._baseline_prediction)[0]), "trees": trees, "features": names}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--default-budget", type=int, default=256, help="fixed nprobe whose mean work the default post-transform matches")
    ap.add_argument("--default-clamp", default="128_512", help="p_min_p_cap of the default post-transform; one of budget_common.clamp_set")
    ap.add_argument("--skip-variants", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    lab, dev = bc.load_set("label"), bc.load_set("dev")
    keep = lab["keep"]
    labk = {k: v[keep] for k, v in lab.items() if getattr(v, "ndim", 0) >= 1 and len(v) == len(keep)}
    labels_meta = json.loads((bc.BUDGET / "labels.json").read_text())

    def xy(d: dict, tag: str = "97", cols: list[str] | None = None, temp: float = bc.ENT_T):
        x = bc.features(d["scores"], d["ratio"], temp)
        if cols is not None:
            x = x[:, [bc.FEATURES.index(c) for c in cols]]
        return x, np.log2(d[f"need_{tag}"].astype(np.float64))

    def at_matched_work(raw_fit: np.ndarray, raw_dev: np.ndarray, n: int, lo: int, hi: int) -> dict:
        """Fit the shift on label (out-of-fold raw) to fixed-n's mean codes there; measure label OOF and dev."""
        target = float(labk["codes"][:, n - 1].mean())
        s = bc.fit_shift(labk, raw_fit, target, lo, hi)
        return {"shift": s, "label_oof": bc.metrics(labk, bc.post(raw_fit, s, lo, hi)), "dev": bc.metrics(dev, bc.post(raw_dev, s, lo, hi))}

    # ---------------- main model: CV, then all label queries
    x, y = xy(labk)
    xd, yd = xy(dev)
    oof, per_fold = oof_predict(x, y)
    final = fit(x, y)
    raw_dev_lib = final.predict(xd)
    model = export(final, list(bc.FEATURES))
    raw_dev = bc.raw_predict(model, xd)
    raw_lab_insample = bc.raw_predict(model, x)
    parity = float(np.abs(raw_dev - raw_dev_lib).max())
    assert parity < 1e-9, f"exported trees differ from the library by {parity}"
    nodes = [len(t["feature"]) for t in model["trees"]]
    leaves = [sum(f < 0 for f in t["feature"]) for t in model["trees"]]

    def depth(t: dict, i: int = 0) -> int:
        return 0 if t["feature"][i] < 0 else 1 + max(depth(t, t["left"][i]), depth(t, t["right"][i]))

    out: dict = {
        "library": "scikit-learn HistGradientBoostingRegressor", "params": PARAMS, "tau": TAU,
        "target": "log2(min(need_97, 512))", "train_queries": int(len(y)), "dev_queries": int(len(yd)),
        "features": list(bc.FEATURES), "entropy_temperature": bc.ENT_T,
        "size": {"trees": len(nodes), "nodes_total": int(sum(nodes)), "leaves_total": int(sum(leaves)),
                 "leaves_max": int(max(leaves)), "depth_max": max(depth(t) for t in model["trees"])},
        "export_parity_max_abs_diff": parity,
        "cv": {"folds": per_fold,
               "pinball_mean": float(np.mean([f["pinball"] for f in per_fold])),
               "pinball_constant_mean": float(np.mean([f["pinball_constant"] for f in per_fold])),
               "coverage_mean": float(np.mean([f["coverage"] for f in per_fold])),
               "coverage_uncensored_p": float((labk["needraw_97"] <= np.ceil(np.exp2(oof))).mean()),
               "note": "coverage = share of queries whose label is <= the prediction (target 0.9); "
                       "coverage_uncensored_p compares the uncensored need with ceil(2^raw), no clamp"},
        "dev": {"pinball": pinball(yd, raw_dev), "pinball_constant": pinball(yd, np.full(len(yd), np.quantile(y, TAU))),
                "coverage": float((yd <= raw_dev).mean()),
                "coverage_uncensored_p": float((dev["needraw_97"] <= np.ceil(np.exp2(raw_dev))).mean()),
                "coverage_of_capped_p": float((dev["need_97"] <= bc.post(raw_dev, 0.0, 1, P_CAP)).mean()),
                "predicted_p": {f"p{q}": float(np.percentile(bc.post(raw_dev, 0.0, 1, P_CAP), q)) for q in (10, 50, 90)},
                "share_predicted_at_cap": float((bc.post(raw_dev, 0.0, 1, P_CAP) == P_CAP).mean()),
                "mean_codes_at_shift0": bc.metrics(dev, bc.post(raw_dev, 0.0, 1, P_CAP))},
        "label_insample": {"pinball": pinball(y, raw_lab_insample), "coverage": float((y <= raw_lab_insample).mean())},
    }
    print(f"model: {out['size']}; export parity {parity:.1e}")
    print(f"CV pinball {out['cv']['pinball_mean']:.4f} (constant {out['cv']['pinball_constant_mean']:.4f}), coverage {out['cv']['coverage_mean']:.3f}; "
          f"dev pinball {out['dev']['pinball']:.4f} (constant {out['dev']['pinball_constant']:.4f}), coverage {out['dev']['coverage']:.3f}")

    # permutation importance on dev (increase in pinball loss when one column is shuffled)
    rng = np.random.default_rng(0)
    imp = {}
    for j, name in enumerate(bc.FEATURES):
        xs = xd.copy()
        xs[:, j] = xs[rng.permutation(len(xs)), j]
        imp[name] = pinball(yd, bc.raw_predict(model, xs)) - out["dev"]["pinball"]
    out["permutation_importance_dev"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    print("importance:", ", ".join(f"{k} {v:.4f}" for k, v in list(out["permutation_importance_dev"].items())[:8]))

    # ---------------- calibrations: shift per (matched fixed budget, clamp), fitted on label OOF
    cal = []
    for n in BUDGETS:
        for cname, (lo, hi) in clamps(n).items():
            r = at_matched_work(oof, raw_dev, n, lo, hi)
            cal.append({"matched_nprobe": n, "clamp": cname, "p_min": lo, "p_cap": hi, "shift": r["shift"],
                        "target_codes_label": float(labk["codes"][:, n - 1].mean())})
    default = next(c for c in cal if c["matched_nprobe"] == a.default_budget and c["clamp"] == a.default_clamp)

    # ---------------- variants, compared on label out-of-fold (selection) and dev (report)
    if not a.skip_variants:
        spec = list(bc.SPEC_FEATURES)
        variants = {
            "main (30 features, tau 0.9, label 0.97)": {},
            "PLAN features only (24)": {"cols": spec},
            "without norm_ratio": {"cols": [f for f in bc.FEATURES if f != "norm_ratio"]},
            "without within-eps counts": {"cols": [f for f in bc.FEATURES if not f.startswith("within")]},
            "without far gaps": {"cols": [f for f in bc.FEATURES if f not in ("gap128", "gap256", "gap512")]},
            "tau 0.5": {"tau": 0.5},
            "tau 0.75": {"tau": 0.75},
            "tau 0.95": {"tau": 0.95},
            "label 0.95": {"tag": "95"},
            "label 0.99": {"tag": "99"},
            "entropy T 0.02": {"temp": 0.02},
            "entropy T 0.10": {"temp": 0.10},
            "50 trees": {"over": {"max_iter": 50}},
            "depth 4": {"over": {"max_depth": 4}},
            "200 trees (over the size limit)": {"over": {"max_iter": 200}},
        }
        rows = []
        for name, v in variants.items():
            tau, tag, cols, temp, over = v.get("tau", TAU), v.get("tag", "97"), v.get("cols"), v.get("temp", bc.ENT_T), v.get("over", {})
            xv, yv = xy(labk, tag, cols, temp)
            xdv, ydv = xy(dev, tag, cols, temp)
            o, pf = oof_predict(xv, yv, tau, **over)
            rd = fit(xv, yv, tau, **over).predict(xdv)
            row = {"variant": name, "cv_pinball": float(np.mean([f["pinball"] for f in pf])), "dev_pinball": pinball(ydv, rd, tau)}
            for n, (lo, hi) in ((256, (128, 512)), (256, (32, 512)), (64, (32, 128))):
                r = at_matched_work(o, rd, n, lo, hi)
                row[f"n{n}_[{lo},{hi}]"] = {s: {k: r[s][k] for k in ("codes_mean", "routing_recall", "robustness_0.95", "worst_1pct")} for s in ("label_oof", "dev")}
            rows.append(row)
            k = "n256_[128,512]"
            print(f"{name:42s} cv pinball {row['cv_pinball']:.4f}  label-oof recall {row[k]['label_oof']['routing_recall']:.4f} rob {row[k]['label_oof']['robustness_0.95']:.3f}"
                  f" | dev recall {row[k]['dev']['routing_recall']:.4f} rob {row[k]['dev']['robustness_0.95']:.3f} codes {row[k]['dev']['codes_mean']:.0f}")
        out["variants"] = rows
        out["variants_note"] = ("each variant: shift fitted on its own label out-of-fold predictions to the mean codes of fixed nprobe n on label, "
                                "clamp [p_min, p_cap]; pinball losses are comparable only between variants with the same tau and label")

    # ---------------- export
    model = {
        "format": "onebit-budget-trees-v1",
        "index": labels_meta["index"], "fingerprint": labels_meta["fingerprint"], "nlist": labels_meta["nlist"],
        "trained": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": "log2 of the smallest p with routing recall@50 >= 0.97, censored at 512", "loss": f"quantile, tau = {TAU}",
        "inputs": {"scores": "the 512 best centroid scores, best first (f32)", "norm_ratio": "||q768[:256]|| / ||q768|| (f32)"},
        "n_features": len(bc.FEATURES), "features": list(bc.FEATURES),
        "feature_spec": {"horizon": bc.H, "top": bc.TOP, "gaps": list(bc.GAPS), "far_gaps": list(bc.FAR_GAPS),
                         "entropy_top": bc.ENT_TOP, "entropy_temperature": bc.ENT_T, "within_eps": list(bc.EPS_COUNTS)},
        "node_rule": "at node i: if feature[i] < 0 it is a leaf, add value[i]; else go to left[i] if (x[feature[i]] as f64) <= threshold[i], else right[i]; root is node 0",
        "base_score": model["base_score"],
        "post": {"transform": "p = clamp(ceil(2^(raw + shift)), p_min, p_cap), raw = base_score + sum of leaf values in tree order (f64)",
                 "shift": default["shift"], "p_min": default["p_min"], "p_cap": default["p_cap"],
                 "matched_nprobe": default["matched_nprobe"]},
        "calibrations": cal,
        "trees": model["trees"],
    }
    bc.RESULTS.mkdir(parents=True, exist_ok=True)
    (bc.RESULTS / "budget_model.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    np.savez(bc.BUDGET / "oof.npz", oof=oof, raw_dev=raw_dev)

    # 20 test vectors from dev, spread over the predicted range (so both clamps are hit)
    pst = model["post"]
    pdev = bc.post(raw_dev, pst["shift"], pst["p_min"], pst["p_cap"])
    order = np.argsort(raw_dev, kind="stable")
    pick = order[np.linspace(0, len(order) - 1, 20).round().astype(int)]
    vecs = [{"dev_row": int(i), "scores": [float(v) for v in dev["scores"][i]], "norm_ratio": float(dev["ratio"][i]),
             "features": [float(v) for v in xd[i]], "raw": float(raw_dev[i]), "p": int(pdev[i]),
             "p_shift0_clamp_1_512": int(bc.post(raw_dev[i : i + 1], 0.0, 1, P_CAP)[0])} for i in pick]
    (bc.RESULTS / "budget_test_vectors.json").write_text(json.dumps({
        "model": "results/t3/budget_model.json", "fingerprint": model["fingerprint"], "post": pst,
        "note": "scores and features are f32 values printed as the exact decimal of the f32; raw is f64. "
                "A Rust test should reproduce `features` from (scores, norm_ratio) (exactly, except entropy64: to 1e-5), "
                "`raw` from `features` to 1e-12, and `p` from `raw` exactly.",
        "features": list(bc.FEATURES), "vectors": vecs}, separators=(",", ":")) + "\n")
    out["default_post"] = pst
    out["seconds"] = round(time.time() - t0, 1)
    (bc.RESULTS / "train.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote results/t3/budget_model.json ({(bc.RESULTS / 'budget_model.json').stat().st_size / 1024:.0f} KiB), budget_test_vectors.json, train.json in {out['seconds']} s")


if __name__ == "__main__":
    main()
