# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""Download MS MARCO v1 passage ranking data and write it in one plain layout.

Sources (all free, official):
  msmarco.z22.web.core.windows.net/msmarcoranking/  collection, queries, qrels
  trec.nist.gov/data/deep/                          TREC DL 2019/2020 qrels

Output (data/msmarco/), every file tab-separated UTF-8, no header:
  collection.tsv          pid \t text       8,841,823 rows, pid == row index
  queries.train.tsv       qid \t text       808,731
  queries.dev.tsv         qid \t text       6,980   (dev-small)
  queries.dl19.tsv        qid \t text       43      (judged only)
  queries.dl20.tsv        qid \t text       54      (judged only)
  qrels.train.tsv         qid \t pid \t rel (binary, rel = 1)
  qrels.dev.tsv           qid \t pid \t rel (binary, rel = 1)
  qrels.dl19.tsv          qid \t pid \t rel (graded 0..3)
  qrels.dl20.tsv          qid \t pid \t rel (graded 0..3)
  splits/train.label.ids  20,000 qids   } a seed-0 permutation of the sorted
  splits/train.load.ids   100,000 qids  } train qids, cut in this order
  splits/train.heldout.ids  the rest    }
  counts.json             the verified counts
  raw/                    the untouched downloads (safe to delete afterwards)

Licence: MS MARCO is for non-commercial research use only. Nothing under
data/ is ever committed or published; only code and metrics are.

Run:  uv run scripts/fetch_msmarco.py
"""

import gzip
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

MS = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
TREC = "https://trec.nist.gov/data/deep/"
FILES = {
    "collection.tar.gz": MS + "collection.tar.gz",
    "queries.tar.gz": MS + "queries.tar.gz",
    "qrels.train.tsv": MS + "qrels.train.tsv",
    "qrels.dev.small.tsv": MS + "qrels.dev.small.tsv",
    "msmarco-test2019-queries.tsv.gz": MS + "msmarco-test2019-queries.tsv.gz",
    "msmarco-test2020-queries.tsv.gz": MS + "msmarco-test2020-queries.tsv.gz",
    "2019qrels-pass.txt": TREC + "2019qrels-pass.txt",
    "2020qrels-pass.txt": TREC + "2020qrels-pass.txt",
}
EXPECT = {
    "passages": 8_841_823,
    "queries.train": 808_731,
    "queries.dev": 6_980,
    "queries.dl19": 43,
    "queries.dl20": 54,
}
SEED = 0
N_LABEL = 20_000
N_LOAD = 100_000
OUT = Path(__file__).resolve().parent.parent / "data" / "msmarco"
RAW = OUT / "raw"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def download(name: str, url: str) -> Path:
    dst = RAW / name
    if dst.exists():
        return dst
    log(f"download {url}")
    tmp = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        shutil.copyfileobj(r, f, 1 << 20)
    if total and tmp.stat().st_size != total:
        raise SystemExit(f"{name}: got {tmp.stat().st_size} bytes, expected {total}")
    tmp.rename(dst)
    return dst


def untar_member(archive: Path, member: str, dst: Path) -> None:
    """Stream one member of a .tar.gz to dst without loading it."""
    if dst.exists():
        return
    log(f"extract {member} from {archive.name}")
    tmp = dst.with_name(dst.name + ".part")
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            if Path(m.name).name == member:
                with tar.extractfile(m) as src, open(tmp, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                tmp.rename(dst)
                return
    raise SystemExit(f"{member} not found in {archive}")


def read_queries(path: Path) -> dict[int, str]:
    opener = gzip.open if path.suffix == ".gz" else open
    out = {}
    with opener(path, "rt", encoding="utf-8", newline="\n") as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t", 1)
            out[int(qid)] = text
    return out


def read_qrels(path: Path) -> list[tuple[int, int, int]]:
    """TREC format: qid, iteration, pid, rel (tab or space separated)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, pid, rel = line.split()
            out.append((int(qid), int(pid), int(rel)))
    return out


def write_queries(path: Path, qids: list[int], text: dict[int, str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in qids:
            f.write(f"{q}\t{text[q]}\n")


def write_qrels(path: Path, rows: list[tuple[int, int, int]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q, p, r in sorted(rows):
            f.write(f"{q}\t{p}\t{r}\n")


def write_ids(path: Path, ids) -> None:
    path.write_text("".join(f"{int(i)}\n" for i in ids))


def check_collection(path: Path) -> int:
    """Count rows and require pid == row index (embed.py relies on it)."""
    n = 0
    with open(path, "rb") as f:
        for line in f:
            pid, _, text = line.partition(b"\t")
            if int(pid) != n:
                raise SystemExit(f"collection row {n} has pid {pid!r}")
            if not text.strip():
                log(f"  note: pid {n} has empty text")
            n += 1
    return n


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    (OUT / "splits").mkdir(exist_ok=True)
    raw = {name: download(name, url) for name, url in FILES.items()}

    untar_member(raw["collection.tar.gz"], "collection.tsv", OUT / "collection.tsv")
    untar_member(raw["queries.tar.gz"], "queries.train.tsv", OUT / "queries.train.tsv")
    untar_member(raw["queries.tar.gz"], "queries.dev.tsv", RAW / "queries.dev.full.tsv")

    counts = {"passages": check_collection(OUT / "collection.tsv")}
    log(f"collection.tsv: {counts['passages']:,} passages, pid == row")

    # Dev-small is the 6,980 queries named by qrels.dev.small.tsv.
    dev_full = read_queries(RAW / "queries.dev.full.tsv")
    dev_qrels = read_qrels(raw["qrels.dev.small.tsv"])
    dev_qids = sorted({q for q, _, _ in dev_qrels})
    write_queries(OUT / "queries.dev.tsv", dev_qids, dev_full)
    write_qrels(OUT / "qrels.dev.tsv", dev_qrels)
    counts["queries.dev"] = len(dev_qids)
    counts["qrels.dev"] = len(dev_qrels)

    # TREC DL: 200 test queries each year, of which NIST judged 43 and 54.
    for year, tag in ((2019, "dl19"), (2020, "dl20")):
        text = read_queries(raw[f"msmarco-test{year}-queries.tsv.gz"])
        qrels = read_qrels(raw[f"{year}qrels-pass.txt"])
        qids = sorted({q for q, _, _ in qrels})
        write_queries(OUT / f"queries.{tag}.tsv", qids, text)
        write_qrels(OUT / f"qrels.{tag}.tsv", qrels)
        counts[f"queries.{tag}"] = len(qids)
        counts[f"qrels.{tag}"] = len(qrels)
        counts[f"qrels.{tag}.by_grade"] = {
            str(g): sum(1 for _, _, r in qrels if r == g) for g in sorted({r for _, _, r in qrels})
        }

    train = read_queries(OUT / "queries.train.tsv")
    train_qrels = read_qrels(raw["qrels.train.tsv"])
    write_qrels(OUT / "qrels.train.tsv", train_qrels)
    counts["queries.train"] = len(train)
    counts["qrels.train"] = len(train_qrels)
    counts["queries.train.with_qrels"] = len({q for q, _, _ in train_qrels})

    # Deterministic split: permute the sorted qids, then cut.
    qids = np.array(sorted(train), dtype=np.int64)
    perm = qids[np.random.default_rng(SEED).permutation(len(qids))]
    label, load, held = perm[:N_LABEL], perm[N_LABEL:N_LABEL + N_LOAD], perm[N_LABEL + N_LOAD:]
    write_ids(OUT / "splits" / "train.label.ids", label)
    write_ids(OUT / "splits" / "train.load.ids", load)
    write_ids(OUT / "splits" / "train.heldout.ids", held)
    counts["split"] = {"seed": SEED, "label": len(label), "load": len(load), "heldout": len(held)}

    eval_qids = set(dev_qids)
    for tag in ("dl19", "dl20"):
        eval_qids |= set(read_queries(OUT / f"queries.{tag}.tsv"))
    counts["train_qids_also_in_eval"] = len(eval_qids & set(train))

    bad = {k: (counts[k], v) for k, v in EXPECT.items() if counts[k] != v}
    (OUT / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    log(json.dumps(counts, indent=2))
    if bad:
        raise SystemExit(f"count mismatch (got, expected): {bad}")
    log(f"all counts verified; wrote {OUT}")


if __name__ == "__main__":
    main()
