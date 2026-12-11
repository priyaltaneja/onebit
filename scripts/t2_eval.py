# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""T2 relevance check: dev nDCG@10 and MRR@10 of replicated configurations,
as paired deltas against the **B5 default run** (nlist 2,200, slack 1.2,
6-bit, nprobe 256, k' 2,000, no replication) and against exact 768-d and
exact 256-d search. Bootstrap CI and randomisation p from scripts/eval_run.py.

  uv run scripts/t2_eval.py INDEX:NPROBE:KPRIME [...]
  e.g. msmarco_n2200_s1.2_b6_r0.15_soar:192:2000

Run files: results/raw/t2/runs/<index>.p<nprobe>.k<k'>.ivecs (scripts/t2_sweep.sh)
and results/raw/b5/runs/msmarco_n2200_s1.2_b6.p256.k2000.ivecs (scripts/b5_sweep.sh).
Writes results/t2/headline.json and prints the README table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_run import default_min_rel, paired, per_query, read_qrels, read_run  # noqa: E402
from gt import EMB, GT, MS, ROOT  # noqa: E402

T2 = ROOT / "results" / "raw" / "t2" / "runs"
B5_DEFAULT = ROOT / "results" / "raw" / "b5" / "runs" / "msmarco_n2200_s1.2_b6.p256.k2000.ivecs"
OUT = ROOT / "results" / "t2"


def main() -> None:
    configs = [(a.split(":")[0], int(a.split(":")[1]), int(a.split(":")[2])) for a in sys.argv[1:]]
    qrels = read_qrels(MS / "qrels.dev.tsv")
    min_rel = default_min_rel(qrels)
    qids = EMB / "queries" / "dev.ids"
    ref = {name: per_query(read_run(path, qids if path.suffix == ".ivecs" else None), qrels, min_rel)[1]
           for name, path in [("exact768", GT / "runs" / "exact768.dev.tsv"), ("exact256", GT / "runs" / "exact256.dev.tsv"),
                              ("b5_default", B5_DEFAULT)]}
    out, lines = [], []

    def cell(p: dict) -> str:
        return f"{p['mean_delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], p = {p['p_randomisation']:.2g}"

    for index, nprobe, kprime in configs:
        run = T2 / f"{index}.p{nprobe}.k{kprime}.ivecs"
        _, vals, info = per_query(read_run(run, qids), qrels, min_rel)
        row = {"set": "dev", "queries": len(qrels), "index": index, "nprobe": nprobe, "kprime": kprime,
               "run": str(run.relative_to(ROOT)), "info": info}
        for metric in ("ndcg@10", "mrr@10"):
            row[metric] = {"value": float(vals[metric].mean())} | {f"vs_{name}": paired(ref[name][metric], vals[metric]) for name in ref}
        out.append(row)
        n, m = row["ndcg@10"], row["mrr@10"]
        lines.append(f"| {index.removeprefix('msmarco_n2200_s1.2_b6').lstrip('_') or 'none'} | {nprobe} | {kprime} | {n['value']:.4f} | {cell(n['vs_b5_default'])} | {cell(n['vs_exact768'])} "
                     f"| {m['value']:.4f} | {cell(m['vs_b5_default'])} | {cell(m['vs_exact768'])} |")
        print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "headline.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n| replication | nprobe | k′ | nDCG@10 | Δ vs the B5 default run [95% CI], p | Δ vs exact 768-d | MRR@10 | Δ vs the B5 default run | Δ vs exact 768-d |")
    print("|---|---:|---:|---:|---|---|---:|---|---|")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
