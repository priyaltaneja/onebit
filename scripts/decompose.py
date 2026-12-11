# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "mlx-lm>=0.21",
#   "numpy>=1.26",
# ]
# ///
"""Parallel sub-query sets (PLAN §4.1, source 2): decompose research questions
into w search queries with a small local instruct model. $0, no API.

  run    decompose questions -> data/workloads/subq/<dataset>/decomp.w<w>.jsonl
         one line per question: {id, w, subqueries: [w strings], attempts, ok}
         Resumable: ids already in the output file are skipped.
  stats  counts, retries and within-round cosine -> results/workloads/decompose_stats.json
  build  all decompositions -> one query list and tasks files
         data/workloads/subq/queries.txt              (line i = row i; then embed it)
         data/workloads/subq/<dataset>.w<w>.tasks.jsonl      source = subq-<dataset>
         data/workloads/shuffled/subq-<dataset>.w<w>.tasks.jsonl
                                                      source = shuffled-subq-<dataset>

Datasets (scripts/fetch_workloads.py):
  trecrag  TREC RAG 2025, 105 narratives
  bcp      BrowseComp-Plus, 830 questions. LOCAL ONLY: the benchmark asks that
           its data never appear as plain text online. The decompositions
           paraphrase the questions, so they stay under data/ (gitignored) too.

Model: mlx-community/Qwen3-4B-Instruct-2507-4bit (Apache-2.0, 2.3 GB, Apple
silicon via MLX). Decoding is greedy (temperature 0), so a fixed prompt gives
a fixed output; a retry after a malformed answer samples at temperature 0.7
from `--seed + attempt`.

Without MLX (Linux, or no Metal): the same prompt works with llama.cpp, e.g.
  llama-server -hf Qwen/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --temp 0 --seed 0
and `--backend openai --base-url http://127.0.0.1:8080/v1`, which sends the
identical messages to any local OpenAI-compatible server.

Run:
  uv run scripts/decompose.py run --dataset trecrag --widths 4,8,16 --limit 5   # smoke test
  uv run scripts/decompose.py run --dataset trecrag --widths 4,8,16
  uv run scripts/decompose.py run --dataset bcp --sample 300 --widths 8,4,16
  uv run scripts/decompose.py build
  uv run scripts/embed_queries.py --in data/workloads/subq/queries.txt --out-dir data/workloads/subq
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SUBQ = REPO / "data" / "workloads" / "subq"
MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DATASETS = {
    # name: (file, id field, text field)
    "trecrag": (SUBQ / "trec_rag_2025" / "queries.jsonl", "id", "title"),
    "bcp": (SUBQ / "browsecomp_plus" / "queries.jsonl", "query_id", "query"),
}
OUT_DIR = {"trecrag": SUBQ / "trec_rag_2025", "bcp": SUBQ / "browsecomp_plus"}

SYSTEM = (
    "You plan web searches for a research agent. Given a question, you write the search queries "
    "the agent will send to a search engine all at once, in parallel, before reading any result."
)
USER = """Question:
{question}

Write exactly {w} search queries for this question.

Rules:
- Each query is a short keyword-style or natural-language search string (3 to 12 words), not a full sentence copied from the question.
- The {w} queries must cover different facets, entities, constraints or sub-questions. No two may be paraphrases of each other.
- Each query must stand alone: no pronouns or references to the other queries.
- Do not answer the question. Do not number or explain the queries.

Output only one JSON array of exactly {w} strings on a single line, like ["first query", "second query"]."""


def prompt_sha() -> str:
    return hashlib.sha256((SYSTEM + "\n" + USER).encode()).hexdigest()[:12]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def parse(text: str, w: int) -> list[str] | None:
    """Every JSON string literal in the answer, in order, deduplicated; None
    unless there are at least w. Small models often emit one array per line
    instead of a single array, so the array brackets are not relied on."""
    out, seen = [], set()
    for lit in re.findall(r'"(?:[^"\\\n]|\\.)*"', text):
        try:
            x = json.loads(lit)
        except json.JSONDecodeError:
            continue
        x = re.sub(r"\s+", " ", x).strip()
        k = x.casefold()
        if len(x) >= 3 and k not in seen:
            seen.add(k)
            out.append(x)
    return out[:w] if len(out) >= w else None


class Mlx:
    def __init__(self, model: str):
        from mlx_lm import load
        self.model, self.tok = load(model)

    def chat(self, messages: list[dict], temp: float, seed: int, max_tokens: int) -> str:
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(self.model, self.tok, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=temp), verbose=False)


class OpenAICompat:
    """Any local OpenAI-compatible server (llama.cpp's llama-server, for one)."""

    def __init__(self, base_url: str, model: str):
        assert re.match(r"https?://(127\.0\.0\.1|localhost)[:/]", base_url), "local servers only: this project spends $0 on APIs"
        self.url, self.model = base_url.rstrip("/") + "/chat/completions", model

    def chat(self, messages: list[dict], temp: float, seed: int, max_tokens: int) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": temp, "seed": seed, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


def sample_file(ds: str) -> Path:
    return OUT_DIR[ds] / "sample.ids"


def cmd_run(args) -> None:
    path, idf, textf = DATASETS[args.dataset]
    questions = [json.loads(line) for line in path.open() if line.strip()]
    if args.sample:
        # Seeded uniform subset without replacement, kept in drawn order so that
        # --limit N afterwards is the first N of the sample. The ids are written
        # next to the outputs; `build` then keeps only those questions.
        order = np.random.default_rng([args.seed, args.sample]).permutation(len(questions))[:args.sample]
        questions = [questions[i] for i in order]
        sample_file(args.dataset).write_text("".join(f"{qn[idf]}\n" for qn in questions))
    if args.limit:
        questions = questions[:args.limit]
    llm = Mlx(args.model) if args.backend == "mlx" else OpenAICompat(args.base_url, args.model)
    log(f"{args.dataset}: {len(questions)} questions, model {args.model}, prompt {prompt_sha()}")
    for w in [int(x) for x in args.widths.split(",")]:
        out = OUT_DIR[args.dataset] / f"decomp.w{w}.jsonl"
        done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
        t0, n_new, n_bad, toks = time.time(), 0, 0, 0
        with out.open("a") as f:
            for qn in questions:
                qid = str(qn[idf])
                if qid in done:
                    continue
                messages = [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": USER.format(question=qn[textf].strip(), w=w)}]
                subs, attempts = None, 0
                while subs is None and attempts < args.retries:
                    ans = llm.chat(messages, 0.0 if attempts == 0 else 0.7, args.seed + attempts, 40 * w + 64)
                    subs = parse(ans, w)
                    attempts += 1
                    toks += len(ans) // 4
                if subs is None:
                    n_bad += 1
                f.write(json.dumps({"id": qid, "w": w, "subqueries": subs, "attempts": attempts, "ok": subs is not None,
                                    "model": args.model, "prompt": prompt_sha(), "seed": args.seed}, ensure_ascii=False) + "\n")
                f.flush()
                n_new += 1
        dt = time.time() - t0
        log(f"  w={w}: {n_new} new ({n_bad} failed), {dt:.0f} s, {dt / max(n_new, 1):.1f} s/question -> {out}")


def cmd_build(args) -> None:
    rows: dict[str, int] = {}
    texts: list[str] = []
    summary = {}
    for ds in DATASETS:
        for path in sorted(OUT_DIR[ds].glob("decomp.w*.jsonl"), key=lambda p: int(p.stem.split("w")[-1])):
            w = int(path.stem.split("w")[-1])
            tasks = []
            keep = set(sample_file(ds).read_text().split()) if sample_file(ds).exists() else None
            for line in path.open():
                d = json.loads(line)
                if not d["ok"] or (keep is not None and d["id"] not in keep):
                    continue
                r = []
                for s in d["subqueries"]:
                    s = re.sub(r"\s+", " ", s).strip()
                    if s not in rows:
                        rows[s] = len(texts)
                        texts.append(s)
                    r.append(rows[s])
                tasks.append({"task_id": f"{ds}-{d['id']}-w{w}", "source": f"subq-{ds}", "rounds": [r]})
            if not tasks:
                continue
            rng = np.random.default_rng([args.seed, w, list(DATASETS).index(ds)])
            flat = np.array([i for t in tasks for i in t["rounds"][0]])
            flat = flat[rng.permutation(len(flat))].reshape(-1, w)
            shuf = [{"task_id": f"shuffled-{ds}-{i}-w{w}", "source": f"shuffled-subq-{ds}", "rounds": [r.tolist()]}
                    for i, r in enumerate(flat)]
            for p, ts in ((SUBQ / f"{ds}.w{w}.tasks.jsonl", tasks),
                          (SUBQ.parent / "shuffled" / f"subq-{ds}.w{w}.tasks.jsonl", shuf)):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(t, separators=(",", ":")) + "\n" for t in ts))
            summary[f"{ds}.w{w}"] = len(tasks)
    # Released BrowseComp-Plus agent trajectories (fetch_workloads.py bcp-runs):
    # the real search calls of one agent per question. Calls with no reasoning
    # step between them were issued together and form one round.
    for path in sorted((OUT_DIR["bcp"] / "runs").glob("*.searches.jsonl")):
        run = path.name[: -len(".searches.jsonl")]
        tasks = []
        for line in path.open():
            d = json.loads(line)
            rounds, last = [], None
            for c in d["searches"]:
                s = re.sub(r"\s+", " ", c["query"]).strip()
                if not s:
                    continue
                if s not in rows:
                    rows[s] = len(texts)
                    texts.append(s)
                if last is not None and c["step"] == last + 1:
                    rounds[-1].append(rows[s])
                else:
                    rounds.append([rows[s]])
                last = c["step"]
            if rounds:
                tasks.append({"task_id": f"bcp-traj-{d['query_id']}", "source": "bcp-traj", "rounds": rounds})
        (SUBQ / f"bcp-traj.{run}.tasks.jsonl").write_text("".join(json.dumps(t, separators=(",", ":")) + "\n" for t in tasks))
        summary[f"bcp-traj.{run}"] = len(tasks)
    (SUBQ / "queries.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    log(f"{len(texts)} distinct sub-queries -> {SUBQ / 'queries.txt'}; tasks per file: {summary}")
    log("next: uv run scripts/embed_queries.py --in data/workloads/subq/queries.txt --out-dir data/workloads/subq")


def cmd_stats(args) -> None:
    """Counts and checks of the decomposition outputs, and (once queries.256.f16
    exists) the cosine between members of a round. Counts and metrics only: no
    question or sub-query text is written."""
    out: dict = {"model": MODEL, "prompt": prompt_sha(), "decoding": "greedy, seed 0; up to 2 retries at temperature 0.7", "sets": {}}
    qpath, rows = SUBQ / "queries.256.f16", None
    if qpath.exists() and (SUBQ / "queries.txt").exists():
        texts = (SUBQ / "queries.txt").read_text(encoding="utf-8").split("\n")[:-1]
        q = np.fromfile(qpath, dtype="<f2").reshape(-1, 256).astype(np.float32)
        if len(q) == len(texts):
            rows = {t: i for i, t in enumerate(texts)}
    for ds in DATASETS:
        keep = set(sample_file(ds).read_text().split()) if sample_file(ds).exists() else None
        n_questions = sum(1 for line in DATASETS[ds][0].open() if line.strip())
        for path in sorted(OUT_DIR[ds].glob("decomp.w*.jsonl"), key=lambda p: int(p.stem.split("w")[-1])):
            w = int(path.stem.split("w")[-1])
            lines = [json.loads(line) for line in path.open()]
            lines = [d for d in lines if keep is None or d["id"] in keep]
            ok = [d for d in lines if d["ok"]]
            for d in ok:
                subs = [re.sub(r"\s+", " ", x).strip() for x in d["subqueries"]]
                assert len(subs) == w and all(subs) and len({x.casefold() for x in subs}) == w, f"{path}: question {d['id']} is not {w} distinct non-empty strings"
            assert len({d["id"] for d in lines}) == len(lines), f"{path}: duplicate question ids"
            attempts = [d["attempts"] for d in lines]
            words = [len(x.split()) for d in ok for x in d["subqueries"]]
            st = {"questions_in_dataset": n_questions, "questions_run": len(lines), "sampled": keep is not None,
                  "ok": len(ok), "failed": len(lines) - len(ok),
                  "needed_retry": sum(a > 1 for a in attempts), "retry_calls": sum(a - 1 for a in attempts),
                  "attempts_hist": {str(a): attempts.count(a) for a in sorted(set(attempts))},
                  "sub_queries": len(words), "distinct_sub_query_strings": len({x for d in ok for x in d["subqueries"]}),
                  "words_per_sub_query_mean": round(float(np.mean(words)), 2) if words else None}
            if rows is not None and ok:
                pair, lo = [], []
                iu = np.triu_indices(w, 1)
                for d in ok:
                    v = q[[rows[re.sub(r"\s+", " ", x).strip()] for x in d["subqueries"]]]
                    v /= np.linalg.norm(v, axis=1, keepdims=True)
                    c = (v @ v.T)[iu]
                    pair.append(float(c.mean()))
                    lo.append(c)
                allc = np.concatenate(lo)
                st["within_round_cosine_256d"] = {"mean_of_round_means": round(float(np.mean(pair)), 4),
                                                  **{f"pair_p{p}": round(float(np.percentile(allc, p)), 4) for p in (10, 50, 90)}}
            out["sets"][f"{ds}.w{w}"] = st
            log(f"{ds}.w{w}: {st}")
    dst = REPO / "results" / "workloads" / "decompose_stats.json"
    old = json.loads(dst.read_text()) if dst.exists() else {}
    if "timing" in old:
        out["timing"] = old["timing"]      # recorded by hand from the run log
    out["sampling"] = "--sample N: uniform without replacement, numpy default_rng([seed, N]); ids in <dataset dir>/sample.ids (local)"
    dst.write_text(json.dumps(out, indent=2) + "\n")
    log(f"wrote {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "build", "stats"])
    ap.add_argument("--dataset", choices=list(DATASETS), default="trecrag")
    ap.add_argument("--widths", default="4,8,16")
    ap.add_argument("--sample", type=int, default=None, help="seeded random subset of N questions (written to <dataset dir>/sample.ids)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (of the sample, with --sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--backend", choices=["mlx", "openai"], default="mlx")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    args = ap.parse_args()
    {"run": cmd_run, "build": cmd_build, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
