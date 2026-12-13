# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Validate every tasks file under data/workloads and write the manifest that
pairs it with its query matrix.

A tasks file holds indices; it means nothing without the matrix they index.
The manifest records, per tasks file: the query files (256-d and 768-d f16),
their row count, the row -> text or row -> qid mapping, and task, round and
sub-query counts. Every index is checked against the row count.

  data/workloads/manifest.json       the pairing (paths relative to the repo)
  results/workloads/manifest.json    the same; it holds counts and paths only

Run:
  uv run scripts/workload_manifest.py
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WL = REPO / "data" / "workloads"
MSQ = REPO / "data" / "msmarco" / "emb" / "queries"

QUERY_SETS = {
    "drg": {"q256": WL / "drg" / "queries.256.f16", "q768": WL / "drg" / "queries.768.f16",
            "row_map": WL / "drg" / "queries.txt", "row_map_kind": "text, line i = row i (distinct DRG query strings)"},
    "load": {"q256": MSQ / "load.256.f16", "q768": MSQ / "load.768.f16",
             "row_map": MSQ / "load.ids", "row_map_kind": "MS MARCO train qid, line i = row i"},
    "subq": {"q256": WL / "subq" / "queries.256.f16", "q768": WL / "subq" / "queries.768.f16",
             "row_map": WL / "subq" / "queries.txt",
             "row_map_kind": "text, line i = row i (decomposed sub-queries and BrowseComp-Plus trajectory searches; local only)"},
}


def query_set_of(path: Path) -> str:
    top = path.relative_to(WL).parts[0]
    if top == "drg":
        return "drg"
    if top in ("subq", "t1") or path.name.startswith("subq-"):  # t1/*.wmix: T1's mixed-width sub-query rounds
        return "subq"
    return "load"


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def main() -> None:
    sets = {}
    for name, s in QUERY_SETS.items():
        if not s["q256"].exists():
            continue
        n = s["q256"].stat().st_size // (2 * 256)
        assert s["q256"].stat().st_size == n * 512 and s["q768"].stat().st_size == n * 1536, f"{name}: file sizes disagree"
        sets[name] = {"rows": n, "q256": rel(s["q256"]), "q768": rel(s["q768"]),
                      "row_map": rel(s["row_map"]), "row_map_kind": s["row_map_kind"],
                      "format": "raw little-endian f16, row-major, no header; unit rows to f16 precision"}
    files = []
    for path in sorted(WL.rglob("*tasks*.jsonl")):
        qs = query_set_of(path)
        n_tasks = n_rounds = n_sub = 0
        mx, wmax, sources, has_think = -1, 0, set(), False
        distinct: set = set()
        for line in path.open():
            t = json.loads(line)
            n_tasks += 1
            sources.add(t.get("source", ""))
            has_think |= "think_ms" in t
            for r in t["rounds"]:
                assert r, f"{path}: empty round"
                n_rounds += 1
                n_sub += len(r)
                wmax = max(wmax, len(r))
                mx = max(mx, max(r))
                distinct.update(r)
        assert qs in sets, f"{path}: its query set '{qs}' has no embedding file yet"
        assert mx < sets[qs]["rows"], f"{path}: index {mx} >= {sets[qs]['rows']} rows of query set {qs}"
        files.append({"tasks_file": rel(path), "query_set": qs, "source": sorted(sources), "tasks": n_tasks, "rounds": n_rounds,
                      "sub_queries": n_sub, "mean_width": round(n_sub / n_rounds, 3), "max_width": wmax,
                      "mean_rounds_per_task": round(n_rounds / n_tasks, 3), "distinct_queries": len(distinct),
                      "has_think_ms": has_think})
    out = {
        "how_to_pair": "Every index in a tasks file is a 0-based row of the query matrix named by its query_set. "
                       "Use q256 with a 256-d index and q768 for 768-d evaluation; both have the same row order.",
        "query_sets": sets, "tasks_files": files,
    }
    text = json.dumps(out, indent=2) + "\n"
    (WL / "manifest.json").write_text(text)
    (REPO / "results" / "workloads").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "workloads" / "manifest.json").write_text(text)
    for f in files:
        print(f"{f['tasks_file']:62s} {f['query_set']:5s} tasks={f['tasks']:6d} rounds={f['rounds']:7d} "
              f"subq={f['sub_queries']:7d} w={f['mean_width']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
