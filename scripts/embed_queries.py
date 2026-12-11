# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4",
#   "sentence-transformers>=3.0",
#   "transformers>=4.41",
#   "numpy>=1.26",
# ]
# ///
"""Embed a file of workload queries exactly as scripts/embed.py embeds MS MARCO queries.

Same model, query prefix, CLS pooling, L2 normalisation, fp16 inference and
256-d truncate-then-renormalise recipe: the classes and helpers are imported
from embed.py, not re-implemented, so the two cannot drift apart.

Input:  a text file, one query per line; line i becomes row i.
Output: <out-dir>/<name>.768.f16, <name>.256.f16 (raw little-endian f16,
        row-major, no header, as data/msmarco/emb/queries/) and
        <out-dir>/<name>.meta.json.

Run:
  uv run scripts/embed_queries.py --in data/workloads/drg/queries.txt --out-dir data/workloads/drg
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from embed import DIM, DIM_SMALL, QUERY_PREFIX, Embedder, check, common_meta, log, truncate_renorm, write_atomic


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--name", default="queries")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--max-batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=20_000, help="rows per progress chunk")
    args = ap.parse_args()

    texts = args.src.read_text(encoding="utf-8").split("\n")
    if texts and texts[-1] == "":
        texts.pop()
    n = len(texts)
    assert n > 0 and all(t.strip() for t in texts), "empty input or blank line"
    emb = Embedder(args.device, not args.fp32, args.batch_tokens, args.max_batch)
    log(f"{n} queries from {args.src} on {args.device}")

    x = np.empty((n, DIM), dtype=np.float32)
    t0 = time.time()
    for a in range(0, n, args.chunk):
        b = min(n, a + args.chunk)
        x[a:b] = emb.encode([QUERY_PREFIX + t for t in texts[a:b]])
        log(f"  {b}/{n}  {b / (time.time() - t0):.0f} queries/s")
    check(x, args.name)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(args.out_dir / f"{args.name}.768.f16", x)
    write_atomic(args.out_dir / f"{args.name}.256.f16", truncate_renorm(x))
    meta = common_meta(args)
    meta.update({
        "n": n,
        "dims": {"768": DIM, "256": DIM_SMALL},
        "files": {"768": f"{args.name}.768.f16", "256": f"{args.name}.256.f16"},
        "row_to_text": f"{args.src.name}: line i = row i",
        "seconds": round(time.time() - t0, 1),
    })
    (args.out_dir / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"wrote {n} x 768 and {n} x 256 to {args.out_dir} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
