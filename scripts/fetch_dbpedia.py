# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow>=15", "numpy>=1.26", "huggingface_hub>=0.24"]
# ///
"""Download the dev dataset and write it as .fvecs.

Dataset: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-100K
  100k DBpedia entity abstracts embedded with OpenAI text-embedding-3-large
  (3072-d, Matryoshka-trained, so prefix truncation is meaningful). ~1.8 GB.

Output (data/dbpedia100k/):
  base.fvecs     99,000 x 3072 f32
  queries.fvecs   1,000 x 3072 f32  (held-out documents used as queries)
  ids.txt        row -> DBpedia _id, so results can be inspected by title

Caveat to state in the README: queries here are documents, not real user
queries. That's fine for ANN recall/latency work; search *quality* (nDCG vs
human judgements) comes later with MS MARCO.

Run:  uv run scripts/fetch_dbpedia.py
"""

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-100K"
COL = "text-embedding-3-large-3072-embedding"
N_SHARDS = 5
N_QUERIES = 1000
SEED = 0
OUT = Path(__file__).resolve().parent.parent / "data" / "dbpedia100k"


def write_fvecs(path: Path, x: np.ndarray) -> None:
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    rec = np.empty((n, d + 1), dtype=np.float32)
    rec[:, 0] = np.array([d], dtype=np.int32).view(np.float32)[0]
    rec[:, 1:] = x
    rec.tofile(path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vecs, ids = [], []
    for i in range(N_SHARDS):
        fname = f"data/train-{i:05d}-of-{N_SHARDS:05d}.parquet"
        print(f"[{i + 1}/{N_SHARDS}] {fname}", file=sys.stderr)
        path = hf_hub_download(REPO, fname, repo_type="dataset")
        t = pq.read_table(path, columns=["_id", COL])
        emb = t.column(COL).combine_chunks()
        flat = emb.values.to_numpy(zero_copy_only=False).astype(np.float32)
        vecs.append(flat.reshape(len(t), -1))
        ids.extend(t.column("_id").to_pylist())

    x = np.concatenate(vecs)
    norms = np.linalg.norm(x, axis=1)
    print(f"loaded {x.shape}, norm min/mean/max = {norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}",
          file=sys.stderr)
    x /= norms[:, None]  # inner product == cosine from here on

    perm = np.random.default_rng(SEED).permutation(len(x))
    q_idx, b_idx = perm[:N_QUERIES], perm[N_QUERIES:]
    write_fvecs(OUT / "base.fvecs", x[b_idx])
    write_fvecs(OUT / "queries.fvecs", x[q_idx])
    (OUT / "ids.txt").write_text("\n".join(ids[j] for j in b_idx) + "\n")
    print(f"wrote base {len(b_idx)} / queries {len(q_idx)} to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
