# Data: MS MARCO v1 passages (milestone B0)

Everything here lives under `data/msmarco/`, which is gitignored.

**Licence.** MS MARCO is released for non-commercial research use only. This
repo publishes code and metrics, never the data: no passages, no queries, no
qrels and no embeddings derived from them. The TREC DL qrels come from NIST and
are likewise not redistributed. The model (`snowflake-arctic-embed-m-v1.5`) is
Apache-2.0.

Reproduce with:

```
uv run scripts/fetch_msmarco.py          # ~1.1 GB download, ~2 min
uv run scripts/embed.py spotcheck        # MPS fp16 vs CPU fp32
uv run scripts/embed.py queries          # ~2 min
uv run scripts/embed.py base             # ~8 h on an M5 laptop; resumable
```

## Sources and verified counts

Downloaded from the official hosts, with no login and no cost:

- `https://msmarco.z22.web.core.windows.net/msmarcoranking/`: `collection.tar.gz`,
  `queries.tar.gz`, `qrels.train.tsv`, `qrels.dev.small.tsv`,
  `msmarco-test2019-queries.tsv.gz`, `msmarco-test2020-queries.tsv.gz`
- `https://trec.nist.gov/data/deep/`: `2019qrels-pass.txt`, `2020qrels-pass.txt`

`fetch_msmarco.py` fails if any expected count is off, and writes what it found
to `counts.json`:

| Set | Count | Notes |
|---|---|---|
| Passages | 8,841,823 | pid equals the row index, checked for every row |
| Train queries | 808,731 | 502,939 have a qrel; 532,761 qrel rows |
| Dev-small queries | 6,980 | the qids named in `qrels.dev.small.tsv`; 7,437 qrel rows |
| TREC DL 2019 | 43 judged (of 200 test queries) | 9,260 qrel rows; grades 0/1/2/3 = 5,158 / 1,601 / 1,804 / 697 |
| TREC DL 2020 | 54 judged (of 200 test queries) | 11,386 qrel rows; grades 0/1/2/3 = 7,780 / 1,940 / 1,020 / 646 |
| Train split | 20,000 label / 100,000 load / 688,731 held out | seed 0 |

No train qid appears in dev-small, DL19 or DL20.

**Train split.** Sort the 808,731 train qids ascending, apply
`numpy.random.default_rng(0).permutation(n)`, and cut: the first 20,000 are
`label`, the next 100,000 are `load`, the rest are `heldout`. The id files keep
that permuted order. The split is over all train queries, not only those with
a qrel.

**TREC DL grades.** 0 = irrelevant, 1 = related, 2 = highly relevant,
3 = perfectly relevant. For binary metrics (MAP, MRR, recall) the TREC
convention is relevant = grade ≥ 2. nDCG uses the grades as gains.

## Model card findings

Checked on 2026-12-10 against the Hugging Face repo
`Snowflake/snowflake-arctic-embed-m-v1.5` (the README and the config files):

| Fact | Value | Where |
|---|---|---|
| Query prefix | `Represent this sentence for searching relevant passages: ` (with the trailing space) | `config_sentence_transformers.json` → `prompts.query`; README transformers example |
| Document prefix | none | README: "use the query prefix below (just on the query)" |
| Pooling | CLS token | `1_Pooling/config.json` → `pooling_mode_cls_token: true`; README |
| Normalisation | L2, as a model module | `modules.json` → `2_Normalize` |
| Max sequence length | 512 tokens | `sentence_bert_config.json` → `max_seq_length: 512`; README examples use `max_length=512` |
| Dimensions | 768; Matryoshka to 256 | `config.json` → `matryoshka_dimensions: [256]` |
| 256-d recipe | take the first 256 dims, then re-normalise | README "Truncated Embeddings": `normalize(emb[:, :256])` |
| Backbone | BERT-base, 12 layers, uncased WordPiece, 30,522 vocab | `config.json` |
| Licence | Apache-2.0 | README |

All of this matches PLAN.md §2.2. `embed.py` asserts the prefix, the max
length and the pooling mode against the loaded model before it embeds anything.

One note for tier 2: the README's own compression recipe is 4-bit uniform
scalar quantisation of the 256-d vector with one global range, −0.18 to +0.18.

## How the embeddings are made

- The model is loaded through sentence-transformers. The script then calls the
  tokenizer and the transformer directly so it can sort by token length and
  batch by a padded-token budget (16,384 tokens, at most 256 rows).
- Inference is fp16 on MPS. The CLS vector is cast to float32, L2-normalised,
  and only then stored as f16.
- The 256-d vector is the first 256 dims of the float32 768-d vector,
  re-normalised to unit length in float32, then stored as f16.
- Stored rows are unit-norm only to f16 precision: norms fall in
  [0.9997, 1.0003]. Re-normalise after loading if you need exact unit vectors.
- Passages are sorted by length inside each 50,000-row shard and scattered
  back, so the output order is always collection order.
- Passages over 512 tokens are truncated. Mean length is about 73 tokens.

**Precision spot check** (`emb/spotcheck.fp16.json`): 200 passages and 50
dev-small queries, comparing this script's MPS fp16 path after the f16 round
trip against plain `SentenceTransformer.encode` on CPU in fp32. The reference
is a separate code path, so it also checks the prefix and the pooling.

| | 768-d cosine min / mean | 256-d cosine min / mean |
|---|---|---|
| 200 passages | 0.9999988 / 0.9999994 | 0.9999991 / 0.9999995 |
| 50 queries | 0.9999989 / 0.9999993 | 0.9999993 / 0.9999994 |

The largest query–passage score difference is 3.9e-4, and the top-1 passage
agrees for all 50 queries. The requirement was cosine ≥ 0.999, so fp16 is used.

**Throughput** (Apple M5, 16 GB, MPS fp16, on battery in Low Power Mode):
shard 0, 50,000 passages, took 165.2 s including tokenisation, which is
302.6 passages/s. Batch size makes no difference between 2k and 32k padded
tokens; the GPU is the limit. Tokenisation is about 6 s of the 165 s.

The next three shards of the full run ran at 321, 250 and 265 passages/s, for
a running average of about 275/s. Shard 0 therefore passed the 300/s gate only
narrowly, and the sustained rate in that power state is below it. Low Power
Mode throttles the GPU, so on mains power with it off the rate should be
higher; that has not been measured.

## Files

All `.tsv` files are UTF-8, tab-separated, with no header and `\n` line ends.
No text field contains a tab, a `\r` or a newline.

| File | Layout |
|---|---|
| `collection.tsv` | `pid \t text`; 8,841,823 rows; pid = row index, from 0 |
| `queries.train.tsv` | `qid \t text`; 808,731 rows |
| `queries.dev.tsv` | `qid \t text`; 6,980 rows, sorted by qid |
| `queries.dl19.tsv`, `queries.dl20.tsv` | `qid \t text`; 43 and 54 rows (judged only), sorted by qid |
| `qrels.train.tsv`, `qrels.dev.tsv` | `qid \t pid \t rel`; rel is always 1 |
| `qrels.dl19.tsv`, `qrels.dl20.tsv` | `qid \t pid \t rel`; rel in 0..3; includes the judged-irrelevant rows |
| `splits/train.label.ids` | 20,000 qids, one per line |
| `splits/train.load.ids` | 100,000 qids, one per line |
| `splits/train.heldout.ids` | 688,731 qids, one per line |
| `counts.json` | the verified counts |
| `raw/` | the untouched downloads (1.0 GB); safe to delete |
| `embed.log`, `embed.pid` | log and process id of the base embedding run |

Qrels are sorted by (qid, pid).

Under `emb/`, every `.f16` file is raw little-endian IEEE 754 binary16,
row-major, with no header. The row count is the file size divided by 2 × dim.

| File | Layout | Size |
|---|---|---|
| `emb/base768.f16` | 8,841,823 × 768 | 13.58 GB |
| `emb/base256.f16` | 8,841,823 × 256 | 4.53 GB |
| `emb/base.pids.u32` | 8,841,823 little-endian u32; row → pid (the identity for this collection) | 35 MB |
| `emb/meta.json` | n, dims, dtype, model and revision, prefixes, pooling, normalisation, file names | |
| `emb/shards/base768.NNNN.f16`, `base256.NNNN.f16` | shard NNNN holds rows NNNN × 50,000 onward; 177 shards. Present only while the run is in progress | |
| `emb/queries/<set>.768.f16` | n × 768, for `<set>` in `dev`, `dl19`, `dl20`, `label`, `load` | |
| `emb/queries/<set>.256.f16` | n × 256 | |
| `emb/queries/<set>.ids` | text, one qid per line; line i is row i | |
| `emb/queries/meta.json` | the same fields as `emb/meta.json`, plus n and file names per set | |
| `emb/spotcheck.fp16.json` | the precision spot check above | |

Query row counts: dev 6,980; dl19 43; dl20 54; label 20,000; load 100,000.
Row order follows the `.ids` file: sorted qid for dev and DL, split order for
label and load.

While the base run is in progress, `base768.f16`, `base256.f16`,
`base.pids.u32` and `emb/meta.json` do not exist yet. A shard is complete once
it appears under its final name at full size; `.tmp` files are in flight. When
the last shard finishes, the script concatenates the shards, writes the
sidecars and removes `shards/`.

## Reading from Python

```python
import numpy as np

D = 768
base = np.memmap("data/msmarco/emb/base768.f16", dtype="<f2", mode="r").reshape(-1, D)
pids = np.fromfile("data/msmarco/emb/base.pids.u32", dtype="<u4")
assert len(base) == len(pids) == 8_841_823

q = np.fromfile("data/msmarco/emb/queries/dev.768.f16", dtype="<f2").reshape(-1, D)
qids = np.loadtxt("data/msmarco/emb/queries/dev.ids", dtype=np.int64)

# Convert a block to f32 before any arithmetic; numpy f16 maths is slow.
block = base[0:100_000].astype(np.float32)
scores = block @ q[:16].astype(np.float32).T
```

Do not call `.astype(np.float32)` on the whole 768-d base: that is 27 GB.
Work in blocks.

Qrels:

```python
qrels = {}
for line in open("data/msmarco/qrels.dl19.tsv"):
    qid, pid, rel = map(int, line.split("\t"))
    qrels.setdefault(qid, {})[pid] = rel
```

## Reading from Rust

With the `memmap2` and `half` crates (`half` with its `bytemuck` feature, plus
`bytemuck`):

```rust
use half::f16;
use memmap2::Mmap;
use std::fs::File;

pub struct F16Matrix {
    map: Mmap,
    pub n: usize,
    pub dim: usize,
}

impl F16Matrix {
    pub fn open(path: &str, dim: usize) -> std::io::Result<Self> {
        let map = unsafe { Mmap::map(&File::open(path)?)? };
        assert_eq!(map.len() % (2 * dim), 0, "file size is not a multiple of the row size");
        let n = map.len() / (2 * dim);
        Ok(Self { map, n, dim })
    }

    /// Row i as f16. The mmap is page-aligned, so the cast cannot fail on alignment.
    pub fn row(&self, i: usize) -> &[f16] {
        let all: &[f16] = bytemuck::cast_slice(&self.map[..]);
        &all[i * self.dim..(i + 1) * self.dim]
    }

    pub fn row_f32(&self, i: usize, out: &mut [f32]) {
        for (o, x) in out.iter_mut().zip(self.row(i)) {
            *o = x.to_f32();
        }
    }
}
```

- The files are little-endian, and so are aarch64 and x86-64, so the cast needs
  no byte swap. On a big-endian target use `f16::from_le_bytes` per element.
- `half::slice::HalfFloatSliceExt::convert_to_f32_slice` converts a whole row
  and uses the hardware instructions (F16C on x86-64, FP16 on aarch64) when
  they are available.
- `base.pids.u32` reads the same way: `bytemuck::cast_slice::<u8, u32>(&map[..])`.
- The `.ids` files are text: `s.lines().map(|l| l.parse::<u32>())`.
- On 16 GB, `base768.f16` (13.6 GB) does not fit in the page cache alongside
  everything else. Treat it as evaluation-only and read it sequentially or by
  sparse row lookups. `base256.f16` (4.5 GB) fits.
