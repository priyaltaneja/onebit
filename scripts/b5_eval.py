# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.0"]
# ///
"""B5 headline: nDCG@10 and MRR@10 of engine configurations, as paired
deltas against exact 768-d and exact 256-d search (bootstrap CI,
randomisation p; scripts/eval_run.py does the statistics).

  uv run scripts/b5_eval.py INDEX:NPROBE:KPRIME [...]   e.g. msmarco_n2200_s1.2_b6:256:2000
  (NPROBE may be an eps-rule, eps<E>/<p_min>/<p_cap>, e.g. eps0.20424/128/512)

dev uses the top-50 written by scripts/b5_sweep.sh
(results/raw/b5/runs/<index>.p<nprobe>.k<k'>.ivecs); for TREC DL'19/'20 the
same configuration is run here with `bench index` on those queries. Writes
results/b5/headline.json and prints the README table.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_run import default_min_rel, paired, per_query, read_qrels, read_run  # noqa: E402
from gt import EMB, GT, MS, ROOT  # noqa: E402

RUNS = ROOT / "results" / "raw" / "b5" / "runs"
OUT = ROOT / "results" / "b5"
SETS = ("dev", "dl19", "dl20")


def engine_run(index: str, budget: str, kprime: int, qset: str) -> Path:
    """`budget` is a probe count ("256") or an eps-rule ("eps0.20424/128/512" =
    eps / p_min / p_cap)."""
    label = budget.replace("/", "-")
    if qset == "dev" and budget.isdigit():
        p = RUNS / f"{index}.p{budget}.k{kprime}.ivecs"
        if p.exists():
            return p
    p = RUNS / f"{index}.{qset}.p{label}.k{kprime}.ivecs"
    if not p.exists():
        q = EMB / "queries"
        if budget.isdigit():
            how = ["--nprobe", budget]
        else:
            eps, p_min, p_cap = budget.removeprefix("eps").split("/")
            how = ["--eps", eps, "--p-min", p_min, "--p-cap", p_cap]
        rel = lambda x: str(Path(x).relative_to(ROOT))  # noqa: E731  (paths end up in results/runs.jsonl)
        subprocess.run(
            ["target/release/bench", "index", "--index", f"data/index/{index}", "--no-verify",
             "--queries", rel(q / f"{qset}.256.f16"), "--truth", rel(GT / f"{qset}.d256.top100.ivecs"),
             *how, "--kprime", str(kprime), "--out-ids", rel(p), "--tag", f"b5-{qset}"],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return p


def main() -> None:
    configs = [(a.split(":")[0], a.split(":")[1], int(a.split(":")[2])) for a in sys.argv[1:]]
    out, lines = [], []
    for qset in SETS:
        qrels = read_qrels(MS / f"qrels.{qset}.tsv")
        min_rel = default_min_rel(qrels)
        qids_file = EMB / "queries" / f"{qset}.ids"
        ref = {}
        for dim in (768, 256):
            _, vals, _ = per_query(read_run(GT / "runs" / f"exact{dim}.{qset}.tsv"), qrels, min_rel)
            ref[dim] = vals
        for index, nprobe, kprime in configs:
            run = engine_run(index, nprobe, kprime, qset)
            _, vals, info = per_query(read_run(run, qids_file), qrels, min_rel)
            row = {"set": qset, "queries": len(qrels), "index": index, "nprobe": nprobe, "kprime": kprime, "run": str(run.relative_to(ROOT)), "info": info}
            for metric in ("ndcg@10", "mrr@10"):
                row[metric] = {"value": float(vals[metric].mean()),
                               "vs_exact768": paired(ref[768][metric], vals[metric]),
                               "vs_exact256": paired(ref[256][metric], vals[metric])}
            out.append(row)

            def cell(p: dict) -> str:
                return f"{p['mean_delta']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}], p = {p['p_randomisation']:.2g}"
            n, m = row["ndcg@10"], row["mrr@10"]
            lines.append(f"| {qset} | {index.removeprefix('msmarco_')} | {nprobe} | {kprime} | {n['value']:.4f} | {cell(n['vs_exact768'])} | {cell(n['vs_exact256'])} "
                         f"| {m['value']:.4f} | {cell(m['vs_exact768'])} | {cell(m['vs_exact256'])} |")
            print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "headline.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n| set | index | nprobe | k′ | nDCG@10 | Δ vs exact 768-d [95% CI], p | Δ vs exact 256-d [95% CI], p | MRR@10 | Δ vs exact 768-d | Δ vs exact 256-d |")
    print("|---|---|---:|---:|---:|---|---|---:|---|---|")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
