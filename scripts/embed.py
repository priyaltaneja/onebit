# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4",
#   "sentence-transformers>=3.0",
#   "transformers>=4.41",
#   "numpy>=1.26",
# ]
# ///
"""Embed MS MARCO passages and queries with snowflake-arctic-embed-m-v1.5.

Model facts, checked against the Hugging Face model card and repo configs
(see docs/data.md):
  - queries get the prefix QUERY_PREFIX; documents get no prefix;
  - pooling is the CLS token, followed by L2 normalisation;
  - max sequence length 512 tokens (truncation);
  - 768-d, Matryoshka-trained so that the first 256 dims, re-normalised,
    are a usable embedding.

Output (data/msmarco/emb/), all raw little-endian IEEE f16, row-major, no header:
  base768.f16        N x 768, unit-norm rows; row i = i-th line of collection.tsv
  base256.f16        N x 256, first 256 dims re-normalised to unit length
  base.pids.u32      N little-endian u32: row -> pid
  meta.json          n, dims, dtype, model, prefixes, normalisation, file names
  shards/            base768.NNNN.f16 / base256.NNNN.f16 while the run is in
                     progress; concatenated and removed at the end
  queries/<set>.768.f16, <set>.256.f16, <set>.ids, meta.json
                     for <set> in dev, dl19, dl20, label, load

Passages are sorted by token length inside each shard for throughput and
scattered back, so output order is always collection order. The base run is
resumable: a shard counts as done once both of its files exist at full size
(written to a temp name, then renamed). At most one shard of embeddings is
ever in RAM.

Run:
  uv run scripts/embed.py spotcheck            # MPS fp16 vs CPU fp32
  uv run scripts/embed.py queries              # all five query sets
  uv run scripts/embed.py base --max-shards 1  # throughput test (shard 0)
  uv run scripts/embed.py base                 # full run, then concat
  uv run scripts/embed.py concat               # only if base was interrupted after the last shard
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DOC_PREFIX = ""
MAX_LEN = 512
DIM = 768
DIM_SMALL = 256
F16 = np.dtype("<f2")
SHARD = 50_000
N_PASSAGES = 8_841_823

ROOT = Path(__file__).resolve().parent.parent / "data" / "msmarco"
EMB = ROOT / "emb"
SHARDS = EMB / "shards"
QDIR = EMB / "queries"
QUERY_SETS = {
    # name: (query text file, id list or None for "every row of the text file")
    "dev": ("queries.dev.tsv", None),
    "dl19": ("queries.dl19.tsv", None),
    "dl20": ("queries.dl20.tsv", None),
    "label": ("queries.train.tsv", "splits/train.label.ids"),
    "load": ("queries.train.tsv", "splits/train.load.ids"),
}


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def truncate_renorm(x: np.ndarray, d: int = DIM_SMALL) -> np.ndarray:
    y = x[:, :d].astype(np.float32)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


class Embedder:
    """Tokenise, length-sort, batch by padded-token budget, CLS-pool, normalise."""

    def __init__(self, device: str, fp16: bool, batch_tokens: int, max_batch: int):
        st = SentenceTransformer(MODEL, device=device)
        # Guard the facts this script hard-codes against the published config.
        assert st.prompts.get("query") == QUERY_PREFIX, st.prompts
        assert st.max_seq_length == MAX_LEN, st.max_seq_length
        pool = st[1].get_config_dict()
        assert pool.get("pooling_mode") == "cls" or pool.get("pooling_mode_cls_token") is True, pool
        self.tok = st.tokenizer
        self.net = st[0].auto_model.eval()
        if fp16:
            self.net = self.net.half()
        self.device, self.fp16 = device, fp16
        self.batch_tokens, self.max_batch = batch_tokens, max_batch
        self.pad = self.tok.pad_token_id
        self.last_tokens = 0

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-norm float32 (len(texts), 768), in input order."""
        ids = self.tok(texts, truncation=True, max_length=MAX_LEN, padding=False,
                       return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        lens = np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))
        self.last_tokens = int(lens.sum())
        order = np.argsort(-lens, kind="stable")  # longest first: fail fast on OOM
        out = np.empty((len(texts), DIM), dtype=np.float32)
        i = 0
        while i < len(order):
            width = int(lens[order[i]])
            bs = max(1, min(self.max_batch, self.batch_tokens // width))
            idx = order[i:i + bs]
            batch = np.full((len(idx), width), self.pad, dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for r, j in enumerate(idx):
                batch[r, :lens[j]] = ids[j]
                mask[r, :lens[j]] = 1
            h = self.net(input_ids=torch.from_numpy(batch).to(self.device),
                         attention_mask=torch.from_numpy(mask).to(self.device)).last_hidden_state
            cls = torch.nn.functional.normalize(h[:, 0].float(), dim=-1)
            out[idx] = cls.cpu().numpy()
            i += bs
        return out


def make_embedder(args) -> Embedder:
    e = Embedder(args.device, not args.fp32, args.batch_tokens, args.max_batch)
    log(f"model {MODEL} on {args.device} {'fp32' if args.fp32 else 'fp16'}; "
        f"batch_tokens={args.batch_tokens} max_batch={args.max_batch}")
    return e


def model_revision() -> str | None:
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(MODEL, local_files_only=True)).name
    except Exception:
        return None


def write_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    np.ascontiguousarray(arr, dtype=F16).tofile(tmp)
    tmp.rename(path)


def check(x: np.ndarray, what: str) -> None:
    if not np.isfinite(x).all():
        raise SystemExit(f"{what}: non-finite embeddings (fp16 overflow?). Re-run with --fp32.")
    n = np.linalg.norm(x, axis=1)
    if abs(n.min() - 1) > 1e-3 or abs(n.max() - 1) > 1e-3:
        raise SystemExit(f"{what}: norms out of range [{n.min()}, {n.max()}]")


def common_meta(args) -> dict:
    return {
        "model": MODEL,
        "model_revision": model_revision(),
        "query_prefix": QUERY_PREFIX,
        "document_prefix": DOC_PREFIX,
        "pooling": "cls",
        "max_seq_length": MAX_LEN,
        "dtype": "float16",
        "byte_order": "little",
        "layout": "row-major, no header",
        "normalisation": {
            "768": "L2-normalised in float32, then cast to f16",
            "256": "first 256 dims of the float32 768-d vector, re-normalised to unit L2, then cast to f16",
        },
        "inference": {"device": args.device, "precision": "fp32" if args.fp32 else "fp16"},
    }


# ---------------------------------------------------------------- base

def shard_paths(k: int) -> tuple[Path, Path]:
    return SHARDS / f"base768.{k:04d}.f16", SHARDS / f"base256.{k:04d}.f16"


def shard_rows(k: int, n: int) -> int:
    return min(SHARD, n - k * SHARD)


def shard_done(k: int, n: int) -> bool:
    p768, p256 = shard_paths(k)
    rows = shard_rows(k, n)
    return (p768.exists() and p768.stat().st_size == rows * DIM * 2
            and p256.exists() and p256.stat().st_size == rows * DIM_SMALL * 2)


def cmd_base(args) -> None:
    n = N_PASSAGES
    n_shards = -(-n // SHARD)
    if (EMB / "base768.f16").exists() and (EMB / "base256.f16").exists():
        log("base768.f16 and base256.f16 already exist; nothing to do")
        return
    SHARDS.mkdir(parents=True, exist_ok=True)
    todo = [k for k in range(n_shards) if not shard_done(k, n)]
    if args.max_shards is not None:
        todo = todo[:args.max_shards]
    log(f"{n_shards} shards of {SHARD}; {n_shards - len([k for k in range(n_shards) if not shard_done(k, n)])} done, "
        f"{len(todo)} to run now")
    if todo:
        emb = make_embedder(args)
        want, last = set(todo), max(todo)
        t_run, done_rows = time.time(), 0
        remaining_rows = sum(shard_rows(k, n) for k in range(n_shards) if not shard_done(k, n))
        with open(ROOT / "collection.tsv", encoding="utf-8", newline="\n") as f:
            for k in range(last + 1):
                rows = shard_rows(k, n)
                if k not in want:
                    for _ in range(rows):
                        f.readline()
                    continue
                t0 = time.time()
                texts = []
                for r in range(rows):
                    pid, _, text = f.readline().rstrip("\n").partition("\t")
                    assert int(pid) == k * SHARD + r, (pid, k, r)
                    texts.append(DOC_PREFIX + text)
                x = emb.encode(texts)
                check(x, f"shard {k}")
                p768, p256 = shard_paths(k)
                write_atomic(p768, x)
                write_atomic(p256, truncate_renorm(x))
                dt = time.time() - t0
                done_rows += rows
                rate = done_rows / (time.time() - t_run)
                eta_h = (remaining_rows - done_rows) / rate / 3600
                log(f"shard {k:4d}/{n_shards} rows={rows} {dt:6.1f}s {rows / dt:7.1f} passages/s "
                    f"(run avg {rate:7.1f}/s) tokens/passage={emb.last_tokens / rows:5.1f} "
                    f"ETA all remaining {eta_h:5.2f} h")
    if all(shard_done(k, n) for k in range(n_shards)):
        cmd_concat(args)
    else:
        log("not all shards are done; run `base` again to continue")


def cmd_concat(args) -> None:
    n = N_PASSAGES
    n_shards = -(-n // SHARD)
    missing = [k for k in range(n_shards) if not shard_done(k, n)]
    if missing:
        raise SystemExit(f"{len(missing)} shards missing, first {missing[0]}")
    for which, d in ((0, DIM), (1, DIM_SMALL)):
        dst = EMB / f"base{d}.f16"
        tmp = dst.with_name(dst.name + ".tmp")
        log(f"concatenating {n_shards} shards into {dst.name}")
        with open(tmp, "wb") as out:
            for k in range(n_shards):
                with open(shard_paths(k)[which], "rb") as src:
                    shutil.copyfileobj(src, out, 1 << 24)
        assert tmp.stat().st_size == n * d * 2, tmp.stat().st_size
        tmp.rename(dst)
    np.arange(n, dtype="<u4").tofile(EMB / "base.pids.u32")
    meta = common_meta(args) | {
        "n": n,
        "dims": {"base768.f16": DIM, "base256.f16": DIM_SMALL},
        "files": {"768": "base768.f16", "256": "base256.f16"},
        "row_to_pid": "base.pids.u32",
        "row_to_pid_format": "n little-endian u32; row i = i-th line of collection.tsv (pid == i for MS MARCO v1)",
        "source": "collection.tsv",
    }
    (EMB / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(SHARDS)
    log(f"done: base768.f16, base256.f16, base.pids.u32, meta.json in {EMB}")


# ---------------------------------------------------------------- queries

def load_query_set(name: str) -> tuple[list[int], list[str]]:
    text_file, id_file = QUERY_SETS[name]
    text = {}
    with open(ROOT / text_file, encoding="utf-8", newline="\n") as f:
        for line in f:
            qid, _, t = line.rstrip("\n").partition("\t")
            text[int(qid)] = t
    qids = [int(x) for x in (ROOT / id_file).read_text().split()] if id_file else list(text)
    return qids, [text[q] for q in qids]


def cmd_queries(args) -> None:
    QDIR.mkdir(parents=True, exist_ok=True)
    emb = make_embedder(args)
    sets = {}
    for name in QUERY_SETS:
        qids, texts = load_query_set(name)
        t0 = time.time()
        x = emb.encode([QUERY_PREFIX + t for t in texts])
        check(x, name)
        write_atomic(QDIR / f"{name}.768.f16", x)
        write_atomic(QDIR / f"{name}.256.f16", truncate_renorm(x))
        (QDIR / f"{name}.ids").write_text("".join(f"{q}\n" for q in qids))
        dt = time.time() - t0
        log(f"queries {name}: n={len(qids)} {dt:.1f}s {len(qids) / dt:.0f}/s")
        sets[name] = {
            "n": len(qids),
            "files": {"768": f"{name}.768.f16", "256": f"{name}.256.f16"},
            "row_to_qid": f"{name}.ids",
            "source_text": QUERY_SETS[name][0],
            "source_ids": QUERY_SETS[name][1],
        }
    meta = common_meta(args) | {
        "dims": {"768": DIM, "256": DIM_SMALL},
        "row_to_qid_format": "text, one decimal qid per line; line i = row i",
        "sets": sets,
    }
    (QDIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---------------------------------------------------------------- spot check

def cmd_spotcheck(args) -> None:
    """Fast path (this script, MPS) vs. plain SentenceTransformer.encode on CPU fp32."""
    rng = np.random.default_rng(0)
    head = []
    with open(ROOT / "collection.tsv", encoding="utf-8", newline="\n") as f:
        for _ in range(SHARD):
            head.append(f.readline().rstrip("\n").partition("\t")[2])
    passages = [head[i] for i in sorted(rng.choice(SHARD, 200, replace=False))]
    _, dev = load_query_set("dev")
    queries = [dev[i] for i in sorted(rng.choice(len(dev), 50, replace=False))]

    ref = SentenceTransformer(MODEL, device="cpu")
    ref_p = ref.encode(passages, batch_size=16, normalize_embeddings=True)
    ref_q = ref.encode(queries, batch_size=16, normalize_embeddings=True, prompt_name="query")
    del ref

    emb = make_embedder(args)
    # Go through the on-disk representation: f16, and the re-normalised 256-d prefix.
    got_p = emb.encode([DOC_PREFIX + t for t in passages])
    got_q = emb.encode([QUERY_PREFIX + t for t in queries])
    check(got_p, "passages"), check(got_q, "queries")

    def cos(a, b):
        a = a.astype(np.float64); b = b.astype(np.float64)
        return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    report = {"device": args.device, "precision": "fp32" if args.fp32 else "fp16",
              "reference": "SentenceTransformer.encode, CPU fp32", "threshold": 0.999}
    ok = True
    for name, r, g in (("passages", ref_p, got_p), ("queries", ref_q, got_q)):
        c768 = cos(r, g.astype(F16))
        c256 = cos(truncate_renorm(r), truncate_renorm(g).astype(F16))
        report[name] = {"n": len(r),
                        "cos768_min": float(c768.min()), "cos768_mean": float(c768.mean()),
                        "cos256_min": float(c256.min()), "cos256_mean": float(c256.mean())}
        ok &= c768.min() >= 0.999 and c256.min() >= 0.999
    s_ref, s_got = ref_q @ ref_p.T, got_q.astype(F16).astype(np.float32) @ got_p.astype(F16).astype(np.float32).T
    report["max_abs_score_diff_768"] = float(np.abs(s_ref - s_got).max())
    report["top1_agreement_768"] = float((s_ref.argmax(1) == s_got.argmax(1)).mean())
    report["pass"] = bool(ok)
    EMB.mkdir(parents=True, exist_ok=True)
    (EMB / f"spotcheck.{report['precision']}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not ok:
        raise SystemExit("spot check FAILED: cosine < 0.999")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["base", "queries", "spotcheck", "concat"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--fp32", action="store_true", help="run the model in fp32 (default fp16)")
    ap.add_argument("--batch-tokens", type=int, default=16384, help="padded tokens per batch")
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--max-shards", type=int, default=None, help="base: stop after this many shards")
    args = ap.parse_args()
    {"base": cmd_base, "queries": cmd_queries, "spotcheck": cmd_spotcheck, "concat": cmd_concat}[args.cmd](args)


if __name__ == "__main__":
    main()
