# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""Offline evaluation of the probe budgets (T3): fixed nprobe vs the capped
eps-rule vs the learned rule, simulated from the routing arrays.

  uv run scripts/budget_labels.py && uv run scripts/budget_train.py
  uv run scripts/budget_eval.py

No engine is run. For a query and a probe count p the simulation is exact for
the two things it reports: codes scanned (sum of the sizes of the best p
lists) and routing recall (share of the exact 256-d top-50 in those lists).
End-to-end recall@50 is 1.0 to 2.0 points below routing recall at k' = 1000
to 2000 (README, B5) and is measured later in Rust.

Sections (results/t3/eval.json, results/t3/report.md):
  A  dev, matched mean work: every adaptive rule's knob (eps, or the learned
     rule's shift) is fitted on the label queries to the mean codes fixed
     nprobe n scans there (the learned rule on its out-of-fold predictions),
     then all rules are measured on dev.
  B  dev, equal quality: two-fold over dev. On one half the knob is set to
     the smallest value that reaches fixed-n's routing recall and Robustness
     there; codes and quality are read on the other half.
  C  fan-out rounds (decomposed sub-queries, data/workloads/subq): per round,
     the largest and the summed codes scanned, and the makespan on 3 workers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_common as bc  # noqa: E402

P_CAP = 512
BUDGETS = (64, 128, 256)
SCAN_RATE = 0.45e9          # codes per second, one core (README B5: 0.44 to 0.55 G codes/s; provisional)
ROUND_FILES = ("trecrag.w4", "trecrag.w8", "trecrag.w16", "bcp.w4", "bcp.w8", "bcp.w16")


def rule_set(n: int) -> list[tuple[str, str, int, int]]:
    """(name, kind, p_min, p_cap) of the adaptive rules compared at the budget of fixed nprobe n."""
    cs = bc.clamp_set(n, P_CAP)
    return [(f"eps [{lo}, {hi}]", "eps", lo, hi) for lo, hi in cs[:2]] + [(f"learned [{lo}, {hi}]", "learned", lo, hi) for lo, hi in cs]


def probes(kind: str, d: dict, raw: np.ndarray | None, knob: float, lo: int, hi: int) -> np.ndarray:
    return bc.eps_probes(d["scores"], knob, lo, hi) if kind == "eps" else bc.post(raw, knob, lo, hi)


def fit_knob(kind: str, d: dict, raw: np.ndarray | None, target: float, lo: int, hi: int, sel=None) -> float:
    f = (lambda k: bc.codes_of(d, probes(kind, d, raw, k, lo, hi))[sel if sel is not None else slice(None)].mean())
    return bc.bisect(f, target, 0.0, 1.0) if kind == "eps" else bc.bisect(f, target, -12.0, 12.0)


def fit_quality(kind: str, d: dict, raw, lo: int, hi: int, sel: np.ndarray, rec: float, rob: float | None) -> float | None:
    """Smallest knob whose routing recall (and Robustness-0.95, if given) on `sel` reaches the targets; None if the cap forbids it."""
    def ok(k: float) -> bool:
        h = bc.hits_of(d, probes(kind, d, raw, k, lo, hi))[sel]
        return h.mean() / bc.K >= rec and (rob is None or (h >= 48).mean() >= rob)
    lo_k, hi_k = (0.0, 1.0) if kind == "eps" else (-12.0, 12.0)
    if not ok(hi_k):
        return None
    for _ in range(50):
        mid = 0.5 * (lo_k + hi_k)
        if ok(mid):
            hi_k = mid
        else:
            lo_k = mid
    return hi_k


def makespan(costs: np.ndarray, workers: int) -> float:
    """Sub-queries taken in order by the first free worker; when the last one finishes."""
    free = np.zeros(workers)
    for c in costs:
        i = int(free.argmin())
        free[i] += c
    return float(free.max())


def round_stats(d: dict, p: np.ndarray, rounds: list[list[int]], cap: int) -> dict:
    c, h = bc.codes_of(d, p), bc.hits_of(d, p)
    mx = np.array([c[r].max() for r in rounds], dtype=np.float64)
    sm = np.array([c[r].sum() for r in rounds], dtype=np.float64)
    m3 = np.array([makespan(c[r], 3) for r in rounds])
    rmin = np.array([h[r].min() / bc.K for r in rounds])
    members = np.concatenate([np.asarray(r) for r in rounds])
    pc = lambda x, q: float(np.percentile(x, q))
    return {
        "rounds": len(rounds), "width": len(rounds[0]),
        "codes_mean_per_query": float(c[members].mean()),
        "lists_mean": float(p[members].mean()),
        "routing_recall": float(h[members].mean() / bc.K),
        "robustness_0.95": float((h[members] >= 48).mean()),
        "round_min_recall_mean": float(rmin.mean()),
        "rounds_all_members_ge_0.95": float(np.mean([(h[r] >= 48).all() for r in rounds])),
        "round_max_codes": {"mean": float(mx.mean()), "p50": pc(mx, 50), "p95": pc(mx, 95), "p99": pc(mx, 99)},
        "round_sum_codes": {"mean": float(sm.mean()), "p50": pc(sm, 50), "p95": pc(sm, 95), "p99": pc(sm, 99)},
        "round_makespan3_codes": {"mean": float(m3.mean()), "p50": pc(m3, 50), "p95": pc(m3, 95), "p99": pc(m3, 99)},
        "rounds_with_member_at_cap": float(np.mean([(p[r] == cap).any() for r in rounds])),
        "members_at_cap": float((p[members] == cap).mean()),
    }


def main() -> None:
    lab, dev, sub = bc.load_set("label"), bc.load_set("dev"), bc.load_set("subq")
    keep = lab["keep"]
    labk = {k: v[keep] for k, v in lab.items() if getattr(v, "ndim", 0) >= 1 and len(v) == len(keep)}
    model = bc.load_model(bc.RESULTS / "budget_model.json")
    oof = np.load(bc.BUDGET / "oof.npz")["oof"]
    raw = {"label": oof,
           "dev": bc.raw_predict(model, bc.features(dev["scores"], dev["ratio"])),
           "subq": bc.raw_predict(model, bc.features(sub["scores"], sub["ratio"]))}
    out: dict = {"index": model["index"], "fingerprint": model["fingerprint"], "scan_rate_codes_per_s": SCAN_RATE}
    md: list[str] = []
    fixed = lambda d, n: np.full(len(d["ratio"]), n, dtype=np.int64)

    # ------------------------------------------------------------ A: dev at matched mean work
    out["A_matched_work_dev"] = []
    knobs: dict = {}
    md += ["## A. Dev (6,980 queries), matched mean work", "",
           "Knobs fitted on the label queries (learned: out-of-fold predictions) to the mean codes of fixed nprobe n there.", "",
           "| rule | knob | lists, mean | codes, mean | vs fixed | codes p50 | codes p99 | p99 / p50 | routing recall | Robustness-0.95 | worst 1% | at cap |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def row_md(name: str, knob: str, m: dict, base: dict) -> str:
        return (f"| {name} | {knob} | {m['lists_mean']:.1f} | {m['codes_mean']:,.0f} | {100 * (m['codes_mean'] / base['codes_mean'] - 1):+.1f}% | {m['codes_p50']:,.0f} | {m['codes_p99']:,.0f} | "
                f"{m['codes_p99_over_p50']:.2f} | {m['routing_recall']:.4f} | {m['robustness_0.95']:.3f} | {m['worst_1pct']:.3f} | {100 * m['share_at_cap']:.0f}% |")

    for n in BUDGETS:
        target = float(labk["codes"][:, n - 1].mean())
        base = bc.metrics(dev, fixed(dev, n))
        out["A_matched_work_dev"].append({"budget": n, "rule": f"fixed {n}", "kind": "fixed", "fit_target_codes": target, **base})
        md.append(row_md(f"**fixed {n}**", "", base, base).replace("| 100% |", "| |"))
        for name, kind, lo, hi in rule_set(n):
            k = fit_knob(kind, labk, raw["label"], target, lo, hi)
            knobs[(n, name)] = (kind, lo, hi, k)
            m = bc.metrics(dev, probes(kind, dev, raw["dev"], k, lo, hi), cap=hi)
            out["A_matched_work_dev"].append({"budget": n, "rule": name, "kind": kind, "p_min": lo, "p_cap": hi, "knob": k, "fit_target_codes": target,
                                              "label_fit": bc.metrics(labk, probes(kind, labk, raw["label"], k, lo, hi)), **m})
            md.append(row_md(name, f"{'ε' if kind == 'eps' else 'shift'} {k:.3f}", m, base))
        # reference: a rule that knew the label
        m = bc.metrics(dev, dev["need_97"].astype(np.int64))
        if n == BUDGETS[-1]:
            out["oracle_need97_dev"] = m
            md.append(row_md("oracle: p = the 0.97 label (≤ 512)", "", m, base))
    md.append("")

    # ------------------------------------------------------------ B: dev at equal quality (two-fold)
    out["B_equal_quality_dev"] = []
    md += ["## B. Dev, equal quality: codes needed to match fixed nprobe n", "",
           "Two-fold over dev (even / odd rows). On the fit half the knob is the smallest value reaching fixed-n's routing recall "
           "(\"recall\") or its routing recall and its Robustness-0.95 (\"recall + Rob.\"); the numbers are from the other half, averaged over the two folds. "
           "Δ are against fixed n on the same half.", "",
           "| target | rule | matched on | codes, mean | vs fixed | Δ routing recall | Δ Robustness-0.95 | Δ worst 1% | codes p99 / p50 | codes p99 vs fixed |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    halves = [np.arange(len(dev["ratio"])) % 2 == 0, np.arange(len(dev["ratio"])) % 2 == 1]
    for n in BUDGETS:
        for name, kind, lo, hi in rule_set(n):
            for both in (False, True):
                acc = []
                for a, b in ((0, 1), (1, 0)):
                    fa = bc.metrics(dev, fixed(dev, n), halves[a])
                    fb = bc.metrics(dev, fixed(dev, n), halves[b])
                    k = fit_quality(kind, dev, raw["dev"], lo, hi, halves[a], fa["routing_recall"], fa["robustness_0.95"] if both else None)
                    if k is None:
                        acc = None
                        break
                    m = bc.metrics(dev, probes(kind, dev, raw["dev"], k, lo, hi), halves[b])
                    acc.append((k, m, fb))
                rec = {"budget": n, "rule": name, "matched_on": "recall+robustness" if both else "recall"}
                if acc is None:
                    rec["reachable"] = False
                    md.append(f"| fixed {n} | {name} | {'recall + Rob.' if both else 'recall'} | not reachable under this cap | | | | | | |")
                else:
                    avg = lambda f: float(np.mean([f(m, fb) for _, m, fb in acc]))
                    rec.update({"reachable": True, "knobs": [k for k, _, _ in acc],
                                "codes_mean": avg(lambda m, fb: m["codes_mean"]),
                                "codes_ratio": avg(lambda m, fb: m["codes_mean"] / fb["codes_mean"]),
                                "d_routing_recall": avg(lambda m, fb: m["routing_recall"] - fb["routing_recall"]),
                                "d_robustness_0.95": avg(lambda m, fb: m["robustness_0.95"] - fb["robustness_0.95"]),
                                "d_worst_1pct": avg(lambda m, fb: m["worst_1pct"] - fb["worst_1pct"]),
                                "codes_p99_over_p50": avg(lambda m, fb: m["codes_p99_over_p50"]),
                                "codes_p99_ratio": avg(lambda m, fb: m["codes_p99"] / fb["codes_p99"])})
                    md.append(f"| fixed {n} | {name} | {'recall + Rob.' if both else 'recall'} | {rec['codes_mean']:,.0f} | {100 * (rec['codes_ratio'] - 1):+.1f}% | "
                              f"{rec['d_routing_recall']:+.4f} | {rec['d_robustness_0.95']:+.3f} | {rec['d_worst_1pct']:+.3f} | {rec['codes_p99_over_p50']:.2f} | {rec['codes_p99_ratio']:.2f}× |")
                out["B_equal_quality_dev"].append(rec)
    md.append("")
    # knobs for section C's equal-quality rows: fitted on all of dev (recall + robustness)
    eq_knobs = {}
    for n in BUDGETS:
        f = bc.metrics(dev, fixed(dev, n))
        for name, kind, lo, hi in rule_set(n):
            k = fit_quality(kind, dev, raw["dev"], lo, hi, np.ones(len(dev["ratio"]), bool), f["routing_recall"], f["robustness_0.95"])
            if k is not None:
                eq_knobs[(n, name)] = (kind, lo, hi, k)

    # ------------------------------------------------------------ C: fan-out rounds
    sub_dir = bc.ROOT / "data" / "workloads" / "subq"
    files = {f: [r for line in (sub_dir / f"{f}.tasks.jsonl").read_text().splitlines() for r in json.loads(line)["rounds"]] for f in ROUND_FILES}
    used = np.zeros(len(sub["ratio"]), bool)
    for rounds in files.values():
        for r in rounds:
            used[r] = True
    out["C_rounds"] = {"queries_in_rounds": int(used.sum()), "files": {}}
    rng = np.random.default_rng(0)
    md += ["## C. Fan-out rounds (decomposed sub-queries)", "",
           f"{int(used.sum()):,} distinct sub-queries in the w = 4 / 8 / 16 rounds of TREC RAG 2025 (105 questions) and BrowseComp-Plus (300). "
           "\"transferred\": the knob from section A (fitted on MS MARCO label queries), as it would be deployed. "
           "\"rematched\": the knob refitted so that the mean codes over these sub-queries equals the fixed rule's. "
           "\"equal quality\": the knob that matches fixed-n's routing recall and Robustness-0.95 on dev. "
           f"Round max = the codes of the round's most expensive sub-query (the round's latency with one worker per sub-query); "
           f"makespan-3 = the round on 3 workers, sub-queries taken in order; ms at {SCAN_RATE / 1e9:.2f} G codes/s (scan only, provisional).", ""]
    for n in (256, 64):
        target_sub = float(sub["codes"][used, n - 1].mean())
        configs: list[tuple[str, np.ndarray, int]] = [(f"**fixed {n}**", fixed(sub, n), n)]
        for name, kind, lo, hi in rule_set(n):
            _, _, _, k = knobs[(n, name)]
            configs.append((f"{name}, transferred", probes(kind, sub, raw["subq"], k, lo, hi), hi))
            k2 = fit_knob(kind, sub, raw["subq"], target_sub, lo, hi, sel=used)
            configs.append((f"{name}, rematched", probes(kind, sub, raw["subq"], k2, lo, hi), hi))
            if (n, name) in eq_knobs:
                configs.append((f"{name}, equal quality", probes(kind, sub, raw["subq"], eq_knobs[(n, name)][3], lo, hi), hi))
        for f, rounds in files.items():
            w = len(rounds[0])
            md += [f"### {f}: {len(rounds)} rounds of {w}, budget of fixed nprobe {n}", "",
                   "| rule | codes / query, mean | vs fixed | routing recall | Rob.-0.95 | round-min recall | round max codes: mean | p95 | p99 | round max vs fixed (mean / p95) | round max ms (mean / p95) | makespan-3 vs fixed (mean / p95) | round sum vs fixed | rounds touching the cap |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            base = None
            recs = []
            for name, p, cap in configs:
                s = round_stats(sub, p, rounds, cap)
                base = base or s
                s["rule"] = name
                recs.append(s)
                at_cap = "" if name.startswith("**fixed") else f"{100 * s['rounds_with_member_at_cap']:.0f}%"
                mx, bm = s["round_max_codes"], base["round_max_codes"]
                m3, b3 = s["round_makespan3_codes"], base["round_makespan3_codes"]
                md.append(f"| {name} | {s['codes_mean_per_query']:,.0f} | {100 * (s['codes_mean_per_query'] / base['codes_mean_per_query'] - 1):+.1f}% | {s['routing_recall']:.4f} | {s['robustness_0.95']:.3f} | "
                          f"{s['round_min_recall_mean']:.3f} | {mx['mean']:,.0f} | {mx['p95']:,.0f} | {mx['p99']:,.0f} | {mx['mean'] / bm['mean']:.2f}× / {mx['p95'] / bm['p95']:.2f}× | "
                          f"{1e3 * mx['mean'] / SCAN_RATE:.2f} / {1e3 * mx['p95'] / SCAN_RATE:.2f} | {m3['mean'] / b3['mean']:.2f}× / {m3['p95'] / b3['p95']:.2f}× | "
                          f"{s['round_sum_codes']['mean'] / base['round_sum_codes']['mean']:.2f}× | {at_cap} |")
            # shuffled control: the same sub-queries dealt into random rounds (is difficulty clustered within a round?)
            members = np.concatenate([np.asarray(r) for r in rounds])
            ctrl = {}
            for name, p, _ in configs:
                if "rematched" in name or name.startswith("**fixed"):
                    c = bc.codes_of(sub, p)
                    ms = [np.mean([c[r].max() for r in rng.permutation(members).reshape(-1, w)]) for _ in range(20)]
                    ctrl[name] = float(np.mean(ms))
            out["C_rounds"]["files"].setdefault(f, {})[f"budget_{n}"] = {"rows": recs, "shuffled_round_max_mean": ctrl}
            md += ["", "Shuffled control (same sub-queries dealt into random rounds, 20 draws), round max mean: "
                   + "; ".join(f"{k} {v:,.0f}" for k, v in ctrl.items()) + ".", ""]

    # ------------------------------------------------------------ D: width sweep on dev (independent draws)
    md += ["## D. Round max against width, independent queries (dev)", "",
           "Rounds of w dev queries drawn at random (2,000 rounds per width), rules at matched mean work (section A knobs). "
           "Mean round max in codes, and its ratio to the fixed rule's.", "",
           "| budget | rule | w = 1 | w = 4 | w = 8 | w = 16 | w = 32 |", "|---|---|---:|---:|---:|---:|---:|"]
    out["D_width_dev"] = []
    for n in BUDGETS:
        cfgs = [(f"**fixed {n}**", fixed(dev, n))] + [(name, probes(kind, dev, raw["dev"], knobs[(n, name)][3], lo, hi)) for name, kind, lo, hi in rule_set(n)]
        base_row = None
        for name, p in cfgs:
            c = bc.codes_of(dev, p)
            vals = [float(c[rng.integers(0, len(c), size=(2000, w))].max(axis=1).mean()) for w in (1, 4, 8, 16, 32)]
            base_row = base_row or vals
            out["D_width_dev"].append({"budget": n, "rule": name, "round_max_mean": dict(zip(("1", "4", "8", "16", "32"), vals))})
            md.append(f"| {n} | {name} | " + " | ".join(f"{v:,.0f} ({v / b:.2f}×)" for v, b in zip(vals, base_row)) + " |")
    md.append("")

    # ------------------------------------------------------------ E: against the fixed rule at the adaptive rule's cap
    md += ["## E. Dev: an adaptive rule against fixed nprobe at its own cap", "",
           "With one worker per sub-query a wide round costs about what its most expensive member costs, and for a capped rule that tends to the cap. "
           "So the fixed rule with nprobe = p_cap has about the same round max. Each adaptive row (section A knob, matched to fixed n) is followed by fixed p_cap.", "",
           "| rule | codes, mean | routing recall | Robustness-0.95 | worst 1% | round max, w = 8 (mean) |", "|---|---:|---:|---:|---:|---:|"]
    out["E_fixed_at_cap_dev"] = []
    rmax = lambda p: float(bc.codes_of(dev, p)[rng.integers(0, len(p), size=(4000, 8))].max(axis=1).mean())
    for n in BUDGETS:
        for name, kind, lo, hi in rule_set(n):
            if kind != "learned" or lo == 1 or (lo, hi) == (32, P_CAP):
                continue
            pa = probes(kind, dev, raw["dev"], knobs[(n, name)][3], lo, hi)
            for label, p in ((f"fixed {n}", fixed(dev, n)), (f"{name} at the budget of {n}", pa), (f"fixed {hi}", fixed(dev, hi))):
                m = bc.metrics(dev, p)
                m.update({"budget": n, "rule": label, "round_max_w8_mean": rmax(p)})
                out["E_fixed_at_cap_dev"].append(m)
                md.append(f"| {label} | {m['codes_mean']:,.0f} | {m['routing_recall']:.4f} | {m['robustness_0.95']:.3f} | {m['worst_1pct']:.3f} | {m['round_max_w8_mean']:,.0f} |")
    md.append("")

    # ------------------------------------------------------------ F: a queueing sketch (model, not measurement)
    md += ["## F. Queueing sketch (a model, not a measurement)", "",
           "M/G/1, service time proportional to codes scanned, Pollaczek-Khinchine mean wait W = λ E[S²] / (2 (1 − ρ)). "
           "Arrival rate fixed so that the fixed rule runs at ρ = 0.5 or 0.8; the adaptive rule at the same arrival rate. "
           "Dev queries; knobs: matched work (section A) and equal quality (recall + Robustness, fitted on all of dev). "
           "Real arrivals are bursts of w sub-queries on several workers, so this only shows the direction: less mean work against more variance.", "",
           "| budget | rule | knob from | E[S] vs fixed | cv² of S | ρ (fixed at 0.5) | mean wait vs fixed | ρ (fixed at 0.8) | mean wait vs fixed |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    out["F_queueing_sketch_dev"] = []
    for n in BUDGETS:
        cf = bc.codes_of(dev, fixed(dev, n)).astype(np.float64)
        pk = lambda c, lam: lam * np.mean(c**2) / (2 * (1 - lam * c.mean()))
        md.append(f"| {n} | **fixed {n}** | | 1.000 | {cf.var() / cf.mean() ** 2:.3f} | 0.50 | 1.00× | 0.80 | 1.00× |")
        for name, kind, lo, hi in rule_set(n):
            for src, kn in (("matched work", knobs), ("equal quality", eq_knobs)):
                if (n, name) not in kn:
                    continue
                c = bc.codes_of(dev, probes(kind, dev, raw["dev"], kn[(n, name)][3], lo, hi)).astype(np.float64)
                rec = {"budget": n, "rule": name, "knob_from": src, "mean_ratio": float(c.mean() / cf.mean()), "cv2": float(c.var() / c.mean() ** 2)}
                cells = []
                for rho in (0.5, 0.8):
                    lam = rho / cf.mean()
                    r2 = lam * c.mean()
                    wr = float(pk(c, lam) / pk(cf, lam)) if r2 < 1 else float("inf")
                    rec[f"rho_at_fixed_{rho}"] = float(r2)
                    rec[f"wait_ratio_at_fixed_{rho}"] = wr
                    cells += [f"{r2:.2f}", f"{wr:.2f}×"]
                out["F_queueing_sketch_dev"].append(rec)
                md.append(f"| {n} | {name} | {src} | {rec['mean_ratio']:.3f} | {rec['cv2']:.3f} | " + " | ".join(cells) + " |")
    md.append("")
    out["equal_quality_knobs_all_dev"] = [{"budget": n, "rule": name, "kind": k[0], "p_min": k[1], "p_cap": k[2], "knob": k[3]} for (n, name), k in eq_knobs.items()]

    (bc.RESULTS / "eval.json").write_text(json.dumps(out, indent=1) + "\n")
    (bc.RESULTS / "report.md").write_text("# T3 offline: probe budgets, simulated from routing (generated by scripts/budget_eval.py)\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
