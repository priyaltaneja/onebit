# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "polars>=1.0",
#   "numpy>=1.26",
# ]
# ///
"""DeepResearchGym agentic search logs -> statistics and the `drg` workload (PLAN §4.1, source 1).

Input: data/workloads/drg/raw/agentic_search_sessions.tsv (scripts/fetch_workloads.py drg).
Dataset: cx-cmu/deepresearchgym-agentic-search-logs, CC-BY-4.0, Ning et al.,
"Agentic Search in the Wild", arXiv 2601.17617.

Steps (run in this order; `embed` is the separate script in between):

  full-stats  whole log: session lengths, gaps between steps, same-second runs
              -> results/workloads/drg_full_stats.json
  sample      seeded sample: N multi-step sessions plus single-query sessions
              in the log's own proportion
              -> data/workloads/drg/sample.steps.parquet, queries.txt
  (embed)     uv run scripts/embed_queries.py --in data/workloads/drg/queries.txt --out-dir data/workloads/drg
  stats       transition similarity (arctic 256-d), near-duplicate rates, the
              cosine bands used by scripts/knn_workload.py
              -> results/workloads/drg_stats.json
  tasks       -> data/workloads/drg/tasks.jsonl (+ tasks.samesec.jsonl)
              -> results/workloads/drg_tasks.json

  uv run scripts/drg.py full-stats && uv run scripts/drg.py sample
  uv run scripts/drg.py stats && uv run scripts/drg.py tasks      # after the embed step

Cleaning. About 0.1% of the TSV's lines are malformed: a query that begins
with a double quote swallowed the tab-separated fields after it, and a few
thousand lines of a different, raw log schema are embedded in the file. Every
line that does not parse as the six documented fields is dropped, and then
every session whose surviving rows are not exactly steps 1..session_len is
dropped whole. Nothing from the malformed lines is kept.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parent.parent
DRG = REPO / "data" / "workloads" / "drg"
RAW = DRG / "raw" / "agentic_search_sessions.tsv"
RES = REPO / "results" / "workloads"

# Ning et al. 2026 (arXiv 2601.17617), for comparison only.
PAPER = {
    "requests": 14.44e6,
    "sessions": 3.97e6,
    "single_query_share": 0.4777,
    "mean_session_len": 14.44 / 3.97,  # derived: requests / sessions
    "multi_share_len_le_10": 0.90,  # "over 90%"
    "gap_share_le_10s": 0.5612,
    "gap_share_lt_60s": 0.8921,
    # Table 4: LLM-labelled transition types on sessions of length 2..10.
    # Dense similarity there is Qwen3-Embedding-0.6B, not arctic.
    "transition_share": {"specialization": 0.2176, "generalization": 0.0902, "exploration": 0.3707, "repetition": 0.3215},
    "transition_mean_dense_sim_qwen3": {"specialization": 0.7818, "generalization": 0.8007, "exploration": 0.5508, "repetition": 0.9670},
    "transition_median_gap_s": {"exploration": 14.0, "repetition": 6.0},
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_clean() -> tuple[pl.DataFrame, dict]:
    """All rows of every well-formed session, in file order (sessions are contiguous)."""
    df = pl.read_csv(
        RAW, separator="\t", quote_char=None, ignore_errors=True, truncate_ragged_lines=True,
        schema_overrides={"session_id": pl.Utf8, "session_len": pl.Int32, "query_id": pl.Int32,
                          "query": pl.Utf8, "time_offset": pl.Int64, "retrieval_depth": pl.Int32},
    )
    n_lines = len(df)
    df = df.drop_nulls().with_columns(pl.col("query").str.replace_all(r"[\t\r\n]+", " ").str.strip_chars())
    df = df.filter(pl.col("query").str.len_chars() > 0)
    n_parsed = len(df)
    # A session is kept only if its rows are exactly steps 1..session_len, in
    # order, starting at offset 0 with non-decreasing offsets. Sessions are
    # contiguous in the file, so a session is a run of equal session_id.
    sid = df["session_id"]
    start = (sid != sid.shift(1)).fill_null(True).to_numpy()
    run = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    n = np.diff(np.append(first, len(df)))
    pos = np.arange(len(df)) - first[run]
    t = df["time_offset"].to_numpy()
    dt = np.diff(t, prepend=0)
    ok_row = ((df["query_id"].to_numpy() == pos + 1) & (df["session_len"].to_numpy() == n[run])
              & np.where(start, t == 0, dt >= 0))
    ok_run = np.bincount(run, weights=~ok_row, minlength=len(n)) == 0
    ids = sid.to_numpy()[first]
    ok_run &= ~pl.Series(ids).is_duplicated().to_numpy()  # an id split into two runs
    df = df.filter(pl.Series(ok_run[run]))
    info = {"lines": n_lines, "rows_parsed": n_parsed, "rows_kept": len(df),
            "rows_dropped_malformed": n_lines - n_parsed, "rows_dropped_broken_sessions": n_parsed - len(df)}
    log(f"clean: {info}")
    return df, info


def pct(x: np.ndarray, qs=(10, 25, 50, 75, 90, 95, 99)) -> dict:
    return {f"p{q:g}": float(v) for q, v in zip(qs, np.percentile(x, qs))}


def hist(x: np.ndarray, edges: list, labels: list[str]) -> dict:
    """Shares of x in [edges[i], edges[i+1])."""
    c, _ = np.histogram(x, bins=edges)
    return {lab: float(v / len(x)) for lab, v in zip(labels, c)}


def gaps_and_runs(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Within-session gaps (s) between consecutive steps, and the sizes of
    maximal runs of consecutive steps sharing one time_offset (one second)."""
    sid = df["session_id"].to_numpy()
    t = df["time_offset"].to_numpy()
    same = sid[1:] == sid[:-1]
    gap = (t[1:] - t[:-1])[same]
    # A new run starts at a session start or whenever the offset changes.
    start = np.ones(len(t), dtype=bool)
    start[1:] = ~same | (t[1:] != t[:-1])
    idx = np.flatnonzero(start)
    runs = np.diff(np.append(idx, len(t)))
    return gap.astype(np.float64), runs


def session_stats(lens: np.ndarray) -> dict:
    multi = lens[lens > 1]
    return {
        "sessions": int(len(lens)),
        "queries": int(lens.sum()),
        "single_query_share": float((lens == 1).mean()),
        "mean_len": float(lens.mean()),
        "multi_mean_len": float(multi.mean()),
        "multi_len_percentiles": pct(multi, (50, 75, 90, 95, 99, 99.9, 100)),
        "multi_share_len_le_10": float((multi <= 10).mean()),
        "len_hist_all_sessions": hist(lens, [1, 2, 3, 4, 5, 6, 8, 11, 21, 51, 10**9],
                                      ["1", "2", "3", "4", "5", "6-7", "8-10", "11-20", "21-50", "51+"]),
    }


def gap_stats(gap: np.ndarray) -> dict:
    return {
        "n": int(len(gap)),
        "resolution": "whole seconds (time_offset is an integer)",
        "mean_s": float(gap.mean()),
        "percentiles_s": pct(gap),
        "share_eq_0s": float((gap == 0).mean()),
        "share_le_10s": float((gap <= 10).mean()),
        "share_lt_60s": float((gap < 60).mean()),
        "share_ge_300s": float((gap >= 300).mean()),
    }


def run_stats(runs: np.ndarray) -> dict:
    return {
        "what": "maximal runs of consecutive steps of one session with the same integer time_offset",
        "runs": int(len(runs)),
        "mean_width": float(runs.mean()),
        "query_weighted_mean_width": float((runs.astype(np.float64) ** 2).sum() / runs.sum()),
        "share_of_runs_by_width": hist(runs, [1, 2, 3, 5, 9, 17, 33, 10**9], ["1", "2", "3-4", "5-8", "9-16", "17-32", "33+"]),
        "share_of_queries_in_runs_wider_than_1": float(runs[runs > 1].sum() / runs.sum()),
        "width_percentiles": pct(runs, (50, 90, 99, 99.9, 100)),
    }


def cmd_full_stats(_args) -> None:
    df, info = load_clean()
    lens = df.group_by("session_id", maintain_order=True).agg(pl.len())["len"].to_numpy()
    gap, runs = gaps_and_runs(df)
    out = {
        "source": "cx-cmu/deepresearchgym-agentic-search-logs (CC-BY-4.0), whole file after cleaning",
        "cleaning": info,
        "sessions": session_stats(lens),
        "gaps": gap_stats(gap),
        "same_second_runs": run_stats(runs),
        "retrieval_depth_share": {str(k): float(v / len(df)) for k, v in
                                  df["retrieval_depth"].value_counts(sort=True).head(6).iter_rows()},
        "paper": PAPER,
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "drg_full_stats.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def cmd_sample(args) -> None:
    df, _ = load_clean()
    sess = df.group_by("session_id", maintain_order=True).agg(pl.len().alias("n"))
    ids, lens = sess["session_id"].to_numpy(), sess["n"].to_numpy()
    single_share = float((lens == 1).mean())
    n_multi = args.multi
    n_single = round(n_multi * single_share / (1 - single_share))
    rng = np.random.default_rng(args.seed)
    multi_pick = rng.choice(np.flatnonzero(lens > 1), size=n_multi, replace=False)
    single_pick = rng.choice(np.flatnonzero(lens == 1), size=n_single, replace=False)
    pick = np.sort(np.concatenate([multi_pick, single_pick]))  # file order
    keep = pl.DataFrame({"session_id": ids[pick], "sess": np.arange(len(pick), dtype=np.int32)})
    s = df.join(keep, on="session_id", how="inner", maintain_order="left")
    # Row = index of the distinct query text, in order of first appearance.
    uniq = s.select(pl.col("query").unique(maintain_order=True)).with_row_index("row")
    s = s.join(uniq, on="query", how="left", maintain_order="left")
    s = s.select("sess", "session_id", "session_len", (pl.col("query_id") - 1).alias("step"),
                 pl.col("row").cast(pl.Int32), "time_offset", "retrieval_depth")
    DRG.mkdir(parents=True, exist_ok=True)
    s.write_parquet(DRG / "sample.steps.parquet")
    (DRG / "queries.txt").write_text("\n".join(uniq["query"].to_list()) + "\n", encoding="utf-8")
    meta = {"seed": args.seed, "multi_sessions": n_multi, "single_sessions": n_single,
            "single_share_of_log": single_share, "steps": len(s), "distinct_queries": len(uniq),
            "sampling": "uniform without replacement within each of {len == 1, len >= 2}; no length cap"}
    (DRG / "sample.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(json.dumps(meta))


def load_sample():
    s = pl.read_parquet(DRG / "sample.steps.parquet")
    texts = (DRG / "queries.txt").read_text(encoding="utf-8").split("\n")[:-1]
    return s, texts


def load_f16(path: Path, dim: int) -> np.ndarray:
    x = np.fromfile(path, dtype="<f2").reshape(-1, dim).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().casefold()


def cmd_stats(args) -> None:
    s, texts = load_sample()
    q = load_f16(DRG / "queries.256.f16", 256)
    assert len(q) == len(texts), (len(q), len(texts))
    sess, row = s["sess"].to_numpy(), s["row"].to_numpy()
    t, slen = s["time_offset"].to_numpy(), s["session_len"].to_numpy()
    lens = s.group_by("sess", maintain_order=True).agg(pl.len())["len"].to_numpy()

    same = sess[1:] == sess[:-1]
    a, b = row[:-1][same], row[1:][same]
    cos = np.einsum("ij,ij->i", q[a], q[b]).astype(np.float64)
    gap = (t[1:] - t[:-1])[same].astype(np.float64)
    in_2_10 = (slen[1:][same] <= 10)
    exact = a == b
    ntext = np.array([norm_text(x) for x in texts], dtype=object)
    _, nid = np.unique(ntext, return_inverse=True)
    norm_eq = nid[a] == nid[b]

    # Does a step repeat ANY earlier query of its session (exact text)?
    seen: set = set()
    rep_any = np.zeros(len(row), dtype=bool)
    prev = -1
    for i, (ss, r) in enumerate(zip(sess.tolist(), row.tolist())):
        if ss != prev:
            seen = set()
            prev = ss
        rep_any[i] = r in seen
        seen.add(r)
    later = np.ones(len(row), dtype=bool)
    later[0] = False
    later[1:] = same

    # Bands by rank matching: the paper labels 32.15% of transitions
    # Repetition, 30.78% Specialization or Generalization and 37.07%
    # Exploration (sessions of length 2..10), and their mean similarity is
    # ordered repetition > spec/gen > exploration. So the top 32.15% of
    # transitions by arctic cosine are called the repetition band, and so on.
    P = PAPER["transition_share"]
    ref = cos[in_2_10]
    hi = float(np.quantile(ref, 1 - P["repetition"]))
    lo = float(np.quantile(ref, P["exploration"]))
    floor = float(np.quantile(ref, 0.05))  # the exploration band's lower edge
    band = np.where(cos >= hi, 2, np.where(cos >= lo, 1, 0))
    # Equal-probability sub-bins of each band (used by knn_workload.py so that
    # siblings follow DRG's distribution inside a band, not the pool's).
    # Inside the repetition band, cos >= EXACT is treated as an exact re-issue.
    EXACT, NSUB = 0.999, 4
    qs = np.linspace(0, 1, NSUB + 1)
    rep_ref = ref[ref >= hi]
    rep_exact_share = float((rep_ref >= EXACT).mean())
    sub_edges = {
        "repetition": np.quantile(rep_ref[rep_ref < EXACT], qs).tolist(),
        "specialization": np.quantile(ref[(ref >= lo) & (ref < hi)], qs).tolist(),
        "exploration": np.quantile(ref[(ref >= floor) & (ref < lo)], qs).tolist(),
    }
    sub_edges["repetition"][0], sub_edges["repetition"][-1] = hi, EXACT
    sub_edges["specialization"][0], sub_edges["specialization"][-1] = lo, hi
    sub_edges["exploration"][0], sub_edges["exploration"][-1] = floor, lo
    names = ["exploration", "specialization", "repetition"]

    def band_row(k: int, mask: np.ndarray) -> dict:
        m = (band == k) & mask
        return {"share": float(m.sum() / mask.sum()), "mean_cos": float(cos[m].mean()), "median_cos": float(np.median(cos[m])),
                "median_gap_s": float(np.median(gap[m])), "exact_text_share": float(exact[m].mean())}

    rng = np.random.default_rng(args.seed)
    ra, rb = rng.integers(0, len(q), 200_000), rng.integers(0, len(q), 200_000)
    rand = np.einsum("ij,ij->i", q[ra], q[rb])

    edges = [-1.0] + [round(0.05 * i, 2) for i in range(4, 20)] + [0.999, 1.01]
    labels = [f"<{edges[1]:.2f}"] + [f"{edges[i]:.2f}-{edges[i + 1]:.2f}" for i in range(1, len(edges) - 3)] + ["0.95-0.999", ">=0.999"]
    gap_runs = gaps_and_runs(s.select(pl.col("sess").alias("session_id"), "time_offset"))
    out = {
        "source": "seeded sample of the DRG log; see data/workloads/drg/sample.meta.json",
        "sample": json.loads((DRG / "sample.meta.json").read_text()),
        "embedding": "Snowflake/snowflake-arctic-embed-m-v1.5, query prefix, first 256 dims renormalised (f16 on disk)",
        "sessions": session_stats(lens),
        "gaps": gap_stats(gap_runs[0]),
        "same_second_runs": run_stats(gap_runs[1]),
        "transitions": {
            "n": int(len(cos)),
            "n_in_sessions_len_2_10": int(in_2_10.sum()),
            "cos256_mean": float(cos.mean()),
            "cos256_percentiles": pct(cos, (5, 10, 25, 50, 75, 90, 95)),
            "cos256_hist": hist(cos, edges, labels),
            "random_pair_cos256": {"mean": float(rand.mean()), **pct(rand, (50, 95, 99, 99.9))},
            "near_duplicate": {
                "exact_text": float(exact.mean()),
                "normalised_text (casefold, whitespace)": float(norm_eq.mean()),
                "cos256_ge_0.99": float((cos >= 0.99).mean()),
                "cos256_ge_0.95": float((cos >= 0.95).mean()),
                "cos256_ge_0.90": float((cos >= 0.90).mean()),
                "cos256_ge_0.95_excluding_exact": float(((cos >= 0.95) & ~exact).mean()),
                "exact_text_in_sessions_len_2_10": float(exact[in_2_10].mean()),
                "cos256_ge_0.95_in_sessions_len_2_10": float((cos[in_2_10] >= 0.95).mean()),
            },
            "step_repeats_any_earlier_query_of_its_session (exact text)": float(rep_any[later].mean()),
        },
        "bands": {
            "method": "rank matching against the paper's label shares, on transitions in sessions of length 2..10; "
                      "specialization and generalization are merged (their similarity distributions overlap)",
            "repetition": {"cos_min": hi, "cos_max": 1.0, "exact_threshold": EXACT, "exact_share": rep_exact_share},
            "n_sub_bins": NSUB,
            "sub_bin_edges": sub_edges,
            "specialization": {"cos_min": lo, "cos_max": hi},
            "exploration": {"cos_min": floor, "cos_max": lo, "note": "lower edge = 5th percentile of all transitions"},
            "mixture": {"repetition": P["repetition"], "specialization": P["specialization"] + P["generalization"],
                        "exploration": P["exploration"]},
            "per_band_len_2_10": {names[k]: band_row(k, in_2_10) for k in (2, 1, 0)},
            "per_band_all_sessions": {names[k]: band_row(k, np.ones(len(cos), dtype=bool)) for k in (2, 1, 0)},
        },
        "paper": PAPER,
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "drg_stats.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def cmd_tasks(_args) -> None:
    s, texts = load_sample()
    n_rows = len(texts)
    native, samesec = [], []
    thinks = []
    for (sid,), g in s.group_by("session_id", maintain_order=True):
        rows, t = g["row"].to_list(), g["time_offset"].to_list()
        think = [0] + [1000 * (t[i] - t[i - 1]) for i in range(1, len(t))]
        thinks += think[1:]
        native.append({"task_id": sid, "source": "drg", "rounds": [[r] for r in rows], "think_ms": think})
        # Variant: steps that share one integer second form one round.
        rounds, th = [[rows[0]]], [0]
        for i in range(1, len(rows)):
            if t[i] == t[i - 1]:
                rounds[-1].append(rows[i])
            else:
                rounds.append([rows[i]])
                th.append(1000 * (t[i] - t[i - 1]))
        samesec.append({"task_id": sid, "source": "drg-samesec", "rounds": rounds, "think_ms": th})
    for name, tasks in (("tasks.jsonl", native), ("tasks.samesec.jsonl", samesec)):
        with (DRG / name).open("w") as f:
            for task in tasks:
                assert all(0 <= r < n_rows for rd in task["rounds"] for r in rd)
                assert len(task["think_ms"]) == len(task["rounds"])
                f.write(json.dumps(task, separators=(",", ":")) + "\n")
    thinks = np.array(thinks, dtype=np.float64)
    widths = np.array([len(r) for task in samesec for r in task["rounds"]])
    rounds_native = np.array([len(task["rounds"]) for task in native])
    out = {
        "query_file": "data/workloads/drg/queries.{256,768}.f16", "query_rows": n_rows,
        "drg": {"file": "data/workloads/drg/tasks.jsonl", "tasks": len(native), "rounds": int(rounds_native.sum()),
                "sub_queries": int(rounds_native.sum()), "width": 1,
                "rounds_per_task": {"mean": float(rounds_native.mean()), **pct(rounds_native, (50, 90, 99, 100))},
                "think_ms": {"n": int(len(thinks)), "median": float(np.median(thinks)), "mean": float(thinks.mean()),
                             **pct(thinks, (25, 75, 90, 99)), "share_zero": float((thinks == 0).mean())}},
        "drg-samesec": {"file": "data/workloads/drg/tasks.samesec.jsonl", "tasks": len(samesec), "rounds": int(len(widths)),
                        "sub_queries": int(widths.sum()),
                        "assumption": "steps logged in the same second were issued in parallel; an upper bound on native width",
                        "round_width": {"mean": float(widths.mean()), "share_width_1": float((widths == 1).mean()),
                                        **pct(widths, (50, 90, 99, 99.9, 100))}},
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "drg_tasks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["full-stats", "sample", "stats", "tasks"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--multi", type=int, default=50_000, help="sample: number of sessions with >= 2 steps")
    args = ap.parse_args()
    {"full-stats": cmd_full_stats, "sample": cmd_sample, "stats": cmd_stats, "tasks": cmd_tasks}[args.cmd](args)


if __name__ == "__main__":
    main()
