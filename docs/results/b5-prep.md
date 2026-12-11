# B5 prep: persistent index

> Stage notebook for onebit. Moved out of the top-level README on 2026-12-11; the text is unchanged apart from heading levels and link paths. Paths in code spans are relative to the repository root. Numbers are as measured at this stage: later corrections are listed under [What I got wrong](../../README.md#what-i-got-wrong) in the README. [All stages](README.md).

Stage 5a makes the index a directory on disk, so B5 can build MS MARCO once per configuration and sweep without rebuilding. Explainer: [docs/engine/index_format.md](../engine/index_format.md). Everything below was measured **on the first 2M MS MARCO passages, with the base embedding job and the ground-truth job running (load average 70 to 90)**: times are provisional and pessimistic; sizes and memory are not affected.

```sh
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json \
    --nlist 2200 --slack 1.2 --tier2-bits 6 --tier2-kind residual --encoder residual --seed 0 \
    --out data/index/msmarco_n2200_s1.2_b6          # add --estimate to print the memory estimate and exit
cargo run --release --bin bench -- index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 --truth <256-d truth>.ivecs --nprobe 8,16,32,64 --kprime 200,500,1000
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/workloads/drg/queries.256.f16 --queries-meta data/workloads/drg/queries.meta.json \
    --tasks-file data/workloads/drg/tasks.jsonl --think-scale 0.001 --nprobe 32 --kprime 500 --rho 0.5
```

**Format.** A JSON manifest (shape, slack, seed, encoder, tier-2 kind and bits, build statistics, partition fingerprint, git revision, source file with size and mtime) plus one file per array: `offsets.u64`, `ids.u32`, `tier1.u8` (the kernel's 32-code transposed blocks), `alpha.f16`, `centroids.f32`, `anchors.f32`, `tier2.u8` (by id), `list_of.u32`. Each file is a 64-byte header (magic, version, type, count, XXH64 of the values, name) followed by little-endian values, so mapped data starts 64-byte aligned. The manifest is written last and renamed into place: a build that dies leaves nothing loadable.

**Loading.** The three `nlist`-sized arrays are decoded into owned memory; the five per-vector arrays are memory-mapped and viewed in place through `Buf<T>`, whose constructor checks bounds, the alignment of the actual address and byte order before the one pointer cast. Full verification (default) also checksums every array and checks that the arrays form one partition; shape-only loading skips that and costs milliseconds. Either way a damaged file can only produce a wrong answer or a panic, since every access after the cast is bounds-checked. A loaded index runs through the same `Searcher`/`Scratch` with zero allocations per query (`tests/zero_alloc.rs`).

**Smoke test** (2,000,000 × 256, 1,000 lists, slack 1.2, 6-bit residual tier 2):

| | |
|---|---|
| build | 96.5 s (train 27.3, score 64.0, assign 0.67, encode 2.5) |
| index on disk | 457 MiB (239.7 bytes per vector; tier 2 is 392 MB of it) |
| save (with `fsync`) / load verified / load shape-only | 0.72 s / 0.4 to 1.3 s / 2.1 ms |
| peak RSS / peak anonymous footprint | 1.47 GiB / 0.52 GiB (estimate 0.45 GiB) |
| recall@50 on the subset, 500 dev queries, exact subset truth | 0.875 at nprobe 32, k′ 500; 0.929 at nprobe 64, k′ 1000; 0.983 with every list probed and k′ 5000 |

The recall row is a pipeline check on a subset, not an MS MARCO result.

**Memory for the full collection** (8,841,823 vectors, estimated per phase by `build-index --estimate`): 0.67 GB during assignment, 0.70 GB while encoding tier 1, and **2.11 GB for the finished index at 6 bits** (2.67 GB at 8 bits), which is the peak of anonymous memory. Resident pages of the mapped 4.53 GB source can add up to that much RSS, so worst-case RSS is 6.6 GB (7.2 GB at 8 bits); those pages are reclaimable page cache. The measured footprint on the subset was 16% over the estimate, so expect 2.1 to 2.5 GB.

**Capacity-assignment fallback** (flagged in the B1 review as serial): measured at slack 1.05, 1.4 to 1.5% of vectors fall beyond their top-8 lists and the serial scan takes 3.6 s of a 79 s build at 1,000 lists and 6.8 s of 240 s at 2,200 lists. It is bounded at (fraction beyond top-8) × (threads) of the parallel scoring pass at any N and nlist, so it was left as it is.

**Also added.** `load --queries FILE.f16 [--queries-meta META | --qdim D]`, `load --index DIR [--no-verify]`, per-round `think_ms` from `tasks.jsonl` with `--think-scale` and `--ignore-think-ms`; `bench index` (recall@10/@50 against `--truth` and `--truth-alt`, Robustness-0.9@50, worst 1%, timing, and `--out-ids` for the top-50 per query as TSV or ivecs); `gt` in f16 mode (exact truth over a mapped f16 file); `centroids.fvecs` in every index directory and `build-index --dump-centroids`.

**Tests**: 214 (`cargo test --release`), 31 new: 17 in `index.rs` (XXH64 against the reference implementation; round trip of arrays, fingerprint and hits bit for bit; truncated files; flipped bytes; damaged headers; swapped files; fourteen manifest edits; intact files that describe no valid partition; no out-of-bounds read after an unverified load), 4 in `buf.rs`, 4 in `loadgen.rs` for `think_ms`, one each in `mem.rs`, `ivf.rs` and `flat.rs`, 2 in `tests/zero_alloc.rs` for loaded indexes, and `tests/cli.rs`, which drives `build-index` → `gt` → `bench index` → `load --index` end to end. No warnings.

**Deviations and caveats**

- **The binary is `build-index`, not `build`**: Cargo reserves the name `build`. The source is `src/bin/build.rs` as specified.
- **`Ivf::ids`, `Ivf::list_of`, `Codes::tier1`, `Codes::scale` and `Codes::tier2` are `Buf<T>` now, not `Vec<T>`.** They dereference to slices, so the query path is unchanged; code that needs a `Vec` calls `.to_vec()`.
- **`Task` gained `think_ns`** (and `Task::new`); a tasks file without `think_ms` yields exactly the plans it did before.
- **No cold-cache numbers**: dropping the page cache needs root on macOS. Every "load" time above is with a warm cache.
- **All times are from a busy machine** and should be re-taken before they are quoted.
