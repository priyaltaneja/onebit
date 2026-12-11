# The persistent index: `src/index.rs`, `src/buf.rs`, `build-index`

Stage 5a (B5 prep). Spec: [PLAN.md](../../PLAN.md) §2.3 item 6. What the arrays mean: [ivf.md](ivf.md) (lists, ids, centroids, anchors), [quant.md](quant.md) (tier-1 codes, α′, tier-2 records), [kernel.md](kernel.md) (the 32-code transposed block). How they are searched: [search.md](search.md).

- `src/index.rs` writes an index to a directory (`save`) and loads it back (`load`).
- `src/buf.rs` is `Buf<T>`: an array that is either a `Vec<T>` or a checked view of a memory-mapped file. The per-vector arrays of `Ivf` and `Codes` are `Buf`s, so a built index and a loaded one go through the same query code.
- `src/bin/build.rs` is the `build-index` binary: f16 file in, index directory out, with a memory estimate before and a report after.
- `src/mem.rs` reads peak RSS and (macOS) the physical footprint.

Every time below was measured on an Apple M5 laptop (16 GB) **while an embedding job and a ground-truth job were running; the load average was 70 to 90**. Times are provisional and pessimistic. Sizes, checksums and memory figures do not depend on load.

## 1. Why persist at all

Building the MS MARCO index reads 4.5 GB and does on the order of 10¹³ multiply-adds. B5 sweeps nprobe × k′ × budgets on a fixed index; rebuilding per run would turn every sweep point into minutes. With a saved index a sweep point costs a load (milliseconds to about a second) plus the queries.

It also fixes *what was measured*: the manifest records the parameters, the seed, the source file, the git revision and a fingerprint of the partition, and the load generator and the bench copy the fingerprint into every result.

## 2. The directory

```text
data/index/msmarco_n2200_s1.2_b6/
  manifest.json      parameters, provenance, build statistics, one entry per array
  offsets.u64        nlist + 1 list boundaries                      decoded at load
  centroids.f32      nlist × dim unit centroids (routing)           decoded at load
  anchors.f32        nlist × dim list means (the tier-1 reference)  decoded at load
  ids.u32            total ids, list order                          mmap
  tier1.u8           32-code transposed blocks, list after list     mmap
  alpha.f16          total scales α′, list order                    mmap
  tier2.u8           n records of ceil(dim·b/8) + 4 bytes, by id    mmap
  list_of.u32        n home-list numbers, by id                     mmap
  global_mean.f32    dim values; only for encoders centred on the global mean
  centroids.fvecs    the centroids again, as fvecs, for scripts; not read back
```

- **`total` and `n`.** `n` is the number of vectors, `total` the number of stored codes. Without boundary replication they are equal, and format version 1 requires that. With it (format version 2, §2a) `total = n + copies`: the three list-ordered arrays (`ids`, `tier1`, `alpha`) grow, the two by-id arrays (`tier2`, `list_of`) do not. The two were separate fields from the start so that replication needed a version bump and not a redesign.
- **One file per array.** Each can be mapped, checksummed, inspected (`xxhsum`, `numpy.fromfile(..., offset=64)`) and advised on its own. Tier 2 is read at random by id, tier 1 sequentially by list; they want different read-ahead.
- **`block_offsets` is not stored.** Where each list's blocks start follows from `offsets` (`ceil(len / 32)` blocks per list). Storing derivable data is a way to store contradictions.
- **`centroids.fvecs`** is a convenience for `scripts/overlap.py`. It is listed under `extras` in the manifest, not under `arrays`: nothing checks it and `load` ignores it. `build-index --dump-centroids PATH` writes the same bytes elsewhere.

### The array file

```text
byte   0..8    magic "ONEBITAR"
       8..12   format version (u32) = 2 (1 is read too; the layout did not change)
      12..16   element type tag (u32): 1 u8, 2 u32, 3 u64, 4 f16, 5 f32
      16..24   element count (u64)
      24..32   XXH64 of the values, seed 0 (u64)
      32..36   element size in bytes (u32)
      36..40   zero
      40..64   array name, ASCII, zero-padded
      64..     the values, little-endian, nothing after them
```

- **Alignment.** The header is exactly 64 bytes. `mmap` returns a page-aligned address (16 KiB pages on Apple silicon, 4 KiB on x86), so the values start at a 64-byte-aligned address: aligned for every element type, and on a cache-line boundary for the SIMD loads of the kernel. Alignment is still *checked* at load, not assumed (§5).
- **Little-endian**, like the embedding files. The mapped arrays are viewed in place, so a big-endian machine cannot map them; `Buf::map` refuses instead of returning byte-swapped numbers. The decoded arrays would work anywhere.
- **File size is part of the format**: exactly `64 + count × size`. A truncated copy is detected from the directory entry alone, without reading a byte of data.
- **The header repeats the manifest** (type, count, checksum, name). Either one alone could be edited or swapped; `ids.u32` and `list_of.u32` have the same type and the same count, and only the name in the header tells them apart if the files are exchanged.

### The manifest

`manifest.json` is small, human-readable JSON:

| field | meaning |
|---|---|
| `format`, `version`, `byte_order`, `header_bytes` | `"onebit-index"`, 2 (1 is still read), `"little"`, 64 |
| `n`, `total_codes`, `dim`, `nlist` | the shape; every array's expected count follows from these and `offsets` |
| `slack`, `seed`, `train` | build parameters (`slack` is `null` for unconstrained) |
| `encoder`, `rotation_seed` | a preset name of `quant::Encoder::PRESETS`; the rotation is regenerated from the seed |
| `tier2` | `{kind, bits, record_bytes}` or `null` |
| `code_bytes`, `block_codes` | 32 and 32 at D = 256; checked against `dim` |
| `replication` | version 2: `null`, or what boundary replication did (§2a) |
| `fingerprint` | 64-bit hash of `(nlist, offsets, ids)`, 16 hex digits |
| `build` | list-size statistics, % not in top-1, % beyond top-8, the k-means objective per iteration, seconds per phase |
| `build_env` | command line, threads, peak RSS, peak footprint, the memory estimate |
| `git` | revision of the code that built it (`-dirty` if modified) |
| `source` | path, size and mtime of the f16 file |
| `arrays` | per array: `file`, `dtype`, `count`, `bytes`, `xxh64` |
| `extras` | files in the directory that are not part of the index |

Checksums and the fingerprint are hex strings, not JSON numbers: a 64-bit integer does not survive a JSON reader that uses doubles.

## 2a. Format version 2: boundary replication (T2)

Version 2 is version 1 plus the permission for `total_codes` to exceed `n`, and one manifest object that says why. No array changed type, order or meaning, and no array was added.

**What a replicated index stores** ([ivf.md](ivf.md) §12 for the design):

| array | version 1 | version 2 with copies |
|---|---|---|
| `offsets` | list boundaries over `n` codes | over `n + copies` codes |
| `ids` | each id once | each id once in its home list, and at most once more in another list; increasing inside each list |
| `tier1`, `alpha` | one code and scale per vector | one per stored position; a copy's code is its residual to the anchor of the list it sits in |
| `list_of` | the list of each vector | the **home** list of each vector (unchanged) |
| `tier2` | one record per vector | unchanged: by id, against the home anchor |
| `centroids`, `anchors` | | unchanged: anchors are the means of the home members |

There is no "is a copy" array. Position j of list c is a copy exactly when `list_of[ids[j]] != c`, which the loader, `bench` and the scripts derive when they need it. Storing a flag would be storing something derivable (§2, `block_offsets`).

**The `replication` object:**

```json
"replication": {
  "max_lists": 2,                  "at most this many lists per vector (R)"
  "beta": 0.1,                     "the budget: at most floor(beta · n) copies"
  "second_list": "soar",           "closest | soar"
  "soar_lambda": 1.0,              "null for closest"
  "tau_requested": null,           "an explicit margin threshold, if one was given"
  "budget": 884182,
  "copies": 884182,                "must equal total_codes − n"
  "tau": 0.00234,                  "margin s_home − s_second of the last copy made: the τ this build realised"
  "skipped_full": 21038,           "vectors inside the budget whose candidate lists were all full"
  "not_closest": 622886,           "copies that are not in the vector's closest second list"
  "mean_abs_cos": 0.604,           "mean |cos(x − ĉ_home, x − ĉ_copy)| over the copies"
  "home_capacity": 4823,           "ceil(slack · n / nlist): the cap of the home assignment"
  "capacity": 5306,                "ceil(slack · (1 + beta) · n / nlist): the cap including copies"
  "anchors": "home members only",
  "score_secs": 77.9, "select_secs": 2.7
}
```

`build.capacity` is the cap including copies; `build.median_list`, `max_list` and `mean_list` count copies. The parameters come back as `Ivf::replication` (`ReplicationInfo`) on load, so a loaded index knows its β and rule.

**Backward compatibility.**

- `load` reads versions 1 and 2, in the manifest and in every array header (`MIN_FORMAT_VERSION..=FORMAT_VERSION`). The B5 indexes on disk load unchanged and search to the same bits (the T2 baseline rows were measured that way).
- A version-1 manifest must have `total_codes == n` and its `replication` field, if any, is not read.
- A version-2 manifest without a `replication` object, or with `null`, means "no copies" and then requires `total_codes == n` too.
- `save` always writes version 2. An index written by this code cannot be read by the B5 binary; nothing needs that.
- A version from the future is refused with a message that names the versions this build reads.

**Additional load checks in version 2:**

| check | `Shape` | `Full` |
|---|---|---|
| `n ≤ total_codes ≤ 2n` | ✓ | ✓ |
| `replication.copies == total_codes − n`; `max_lists == 2`; known rule; β and λ in range | ✓ | ✓ |
| every id once in its home list (`list_of`), at most once elsewhere; every vector present at home | | ✓ |

The partition check uses two bitmaps of `n` bits ("seen at home", "seen as a copy") instead of one. An id that appears in a third list, twice in one list, or never in its home list is refused, as is any copy at all in an index whose manifest declares none.

**`--reuse-partition` with replication** has two layers (§7): without `--replicate` the lists of DIR are kept as they are, copies included; with `--replicate β` DIR's *home* partition is kept and its copies are replaced (or removed with β = 0). The second form is how the T2 indexes were built from the B5 one: 70 to 100 s each instead of 270 s.

## 3. Checksums: XXH64, written in the crate

- **What it is for.** Accidental damage: an interrupted copy, a bad sector, two files exchanged, an index directory assembled from two builds. Not an adversary; XXH64 is not cryptographic.
- **Why XXH64.** It has to cover gigabytes without dominating the load. XXH64 consumes 32 bytes per step in four independent lanes and runs at memory bandwidth (several GB/s per core). Byte-at-a-time FNV-1a (what `Ivf::fingerprint` uses over 64-bit *words*) or a table CRC-32 is an order of magnitude slower per byte.
- **Why no dependency.** The algorithm is 40 lines with a public specification. A file format should not change meaning when a crate is upgraded, and one fewer dependency is one fewer thing to audit. The cost is owning the implementation, so it is tested against the reference: the published vectors (`""`, `"a"`, `"abc"`, the python-xxhash README string) and eight prefix lengths around the 32-byte stripe boundary, with expected values computed by Python `xxhash.xxh64`.
- **Checked from outside.** Any xxHash implementation gives the manifest's value for the bytes after the header. Verified on the smoke index with Python: `xxhash.xxh64(open('alpha.f16','rb').read()[64:]).hexdigest()` equals `arrays.alpha.xxh64` (likewise `ids` and `tier1`).
- **Files are hashed in parallel** at load (one rayon task per mapped file).

The checksum is over the *values*, not the header. The header is covered by being compared field by field with the manifest.

## 4. Writing: arrays first, manifest last

`save` does, in order:

1. remove an existing `manifest.json`;
2. write each array file and `fsync` it;
3. write `manifest.json.tmp`, `fsync` it, rename it to `manifest.json`.

A directory is an index only if it has a manifest, and the manifest only appears after every array it names is complete and flushed. A build that crashes, or is killed, at any point leaves a directory that `load` refuses with "manifest.json: No such file". Step 1 makes the same true when overwriting an older index: there is no instant at which an old manifest describes new arrays.

Typed arrays are encoded with `to_le_bytes` into a temporary buffer (at most 4 bytes per vector) instead of being cast to bytes: one more copy on a path that runs once per build, no `unsafe`, and correct on any byte order.

## 5. Loading, and why the `unsafe` is sound

There are two kinds of array, treated differently on purpose.

**Small and read on every query: decoded.** `offsets`, `centroids` and `anchors` are `nlist`-sized (18 MB at 8,800 lists and D = 256). They are read with `std::fs::read`, always checksummed, and decoded element by element with `from_le_bytes` into ordinary `Vec`s. No cast, so no alignment or byte-order assumption, and the routing vectors sit in anonymous memory that is not at the mercy of page-cache eviction.

**Large and per vector: mapped.** `ids`, `tier1`, `alpha`, `tier2` and `list_of` are `mmap`ed read-only and viewed in place as `&[u32]`, `&[u8]`, `&[f16]`. Two `unsafe` blocks do this.

1. **`Mmap::map`** (in `index::map_array`). The danger of mapping a file is that the bytes behind a `&[u8]` change: another process writes or truncates the file. The mapping is read-only and private, so this process cannot write through it. Against other processes there is only the protocol of §4: array files are written once, before the manifest that names them exists, and never modified in place. A rebuild into a directory while a server has it mapped is an operator error the code cannot prevent (it would show up as wrong results, or as `SIGBUS` if a file is truncated). This is the same argument, and the same residual risk, as for the embedding files in `io::F16Matrix`.
2. **`slice::from_raw_parts`** (in `Buf`'s `as_slice`). Reinterpreting bytes as `[T]` needs four things, all established once in `Buf::map` and listed in the `SAFETY` comment:
   - *bounds*: `start + len × size_of::<T>()` is computed with overflow checks and must not exceed the mapping. Before that, `load` has already required the file size to be exactly `64 + count × size`;
   - *alignment*: the actual address `map.as_ptr() + start` must be a multiple of `align_of::<T>()`. It is checked, not inferred from "mmap is page-aligned and 64 is a multiple of 4";
   - *validity*: `T` implements the `unsafe trait Pod` (only `u8`, `u32` and `half::f16`, which is `repr(transparent)` over `u16`): every bit pattern is a value, there is no padding. A NaN in `alpha.f16` is a *valid f16*; whether it is acceptable is a semantic check (below), not a memory-safety one;
   - *byte order*: a multi-byte `T` is refused on a big-endian target.

**The slice is the only unsafe thing.** After it, every access is ordinary bounds-checked indexing. An id read from a damaged `ids.u32` is used as `tier2[id × record_bytes ..]`, which panics if it is out of range; a list number from `list_of` indexes `anchors` the same way. So a corrupt index can produce a wrong answer or a clean panic, never an out-of-bounds read. `a_shape_only_load_of_a_damaged_index_cannot_read_out_of_bounds` loads an index whose ids are 4 billion and checks that a query panics rather than reading.

### What `load` checks

| check | `Verify::Shape` | `Verify::Full` (default) |
|---|---|---|
| manifest parses; format, version, byte order | ✓ | ✓ |
| shape is possible; encoder and tier-2 width exist; products do not overflow | ✓ | ✓ |
| every array: manifest type and count equal what the shape requires | ✓ | ✓ |
| every array: file size is `64 + count × size` | ✓ | ✓ |
| every array: header magic, version, type, count, name, checksum field equal the manifest | ✓ | ✓ |
| `offsets` start at 0, never decrease, end at `total` | ✓ | ✓ |
| small arrays: checksum; centroids and anchors finite | ✓ | ✓ |
| mapped arrays: alignment, bounds (`Buf::map`) | ✓ | ✓ |
| mapped arrays: checksum | | ✓ |
| every id `< n`, present exactly once (version 2: once at home, at most one copy, §2a); `list_of` is the inverse of the (home) lists | | ✓ |
| every α′ finite ("NaN never enters", see kernel.md) | | ✓ |
| fingerprint recomputed from `offsets` and `ids` equals the manifest's | | ✓ |

- **`Full`** reads every byte once. That is also the cheapest way to warm the page cache, so a server that wants no cold-start faults should use it. Measured on the 2M-vector index of §8 (457 MiB), warm cache, machine under load: 0.4 to 1.3 s.
- **`Shape`** reads the manifest, three small files and five 64-byte headers. It took 2 ms on the same index and would take about the same on 8.8M vectors. Pages then arrive on first touch. Use it to measure cold behaviour, or when the files were verified by whoever copied them.
- Neither level can make a query read out of bounds (above). `Shape` trades *detecting* damage for speed.

The scan kernel and the tier-2 scorer are not stored: `load` picks them for the CPU it runs on, exactly as `Codes::encode` does. An index built on the Mac (NEON) loads on x86 (AVX2 or scalar) and returns the same hits; the kernels are bit-identical by construction.

After the checksum pass `load` advises the kernel that `tier2` and `list_of` are read at random (`madvise(MADV_RANDOM)`): the rerank touches a few hundred records per query, chosen by id, and read-ahead would fetch neighbours nobody asked for. Advice changes when pages are read, never what is read.

## 6. `Buf<T>` and the query path

```rust
pub struct Buf<T: Pod>(Repr<T>);       // Owned(Vec<T>) | Mapped { map, start, len }
impl<T: Pod> Deref for Buf<T> { type Target = [T]; }
```

- `Ivf::ids`, `Ivf::list_of`, `Codes::tier1`, `Codes::scale` and `Codes::tier2` changed from `Vec` to `Buf`. A build produces `Owned`, `load` produces `Mapped`, and `Searcher` cannot tell: it only ever takes slices.
- The cost is one predictable branch per `deref`: once per probed list for the scan arrays, once per candidate for `tier2` and `list_of`.
- **Zero allocation holds for a loaded index.** `tests/zero_alloc.rs` saves and loads five variants (6-bit residual verified and cold, 8-bit direct, RaBitQ, global-mean) and runs the same counting-allocator check as for a built index, plus the `CodedEngine` adapter with no warm-up query. A page fault is not an allocation: the kernel fills the page, the process's allocator is not involved.
- **Round trip.** `round_trip_gives_identical_arrays_fingerprint_and_results` compares every array byte for byte, the fingerprint, and the hits (ids and score bits) of fixed, ε-rule, no-rerank and exact-rerank queries between the built index and the loaded one, at both verification levels.

## 7. `build-index`

```sh
# What will it cost? Prints the estimate and exits; reads nothing but the file size.
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
    --meta data/msmarco/emb/meta.json --nlist 2200 --tier2-bits 6 --estimate

# Build, save, reload and compare.
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
    --meta data/msmarco/emb/meta.json --nlist 2200 --slack 1.2 \
    --tier2-bits 6 --tier2-kind residual --encoder residual --seed 0 \
    --out data/index/msmarco_n2200_s1.2_b6
```

- The binary is called `build-index` because Cargo refuses a binary named `build` (it collides with `target/<profile>/build`). The source is `src/bin/build.rs`, declared in `Cargo.toml`.
- `--meta` names the shape sidecar; without it the `meta.json` next to the file is used; `--dim D` needs no sidecar. With a sidecar the row count must match the file (a file cut at a row boundary is otherwise a valid, shorter collection). `--limit N` builds on the first N rows.
- The index is built with `store_rows = false`: rows are decoded one at a time from the mapping into per-thread buffers. The N × D f32 matrix (9 GB at 8.8M × 256) never exists.
- After saving it loads the directory with full verification and compares the fingerprint with the one it built (`--no-verify` skips this), then loads once more shape-only to report that time.
- `RAYON_NUM_THREADS` limits the threads.
- `--tier2-bits` defaults to 6 (the B5 decision; the library's `CodeParams::default()` is still the 4-bit code of the B2–B4 experiments).
- **`--reuse-partition DIR`** (B5) skips k-means and the assignment. It loads the index in DIR with full verification, keeps its lists, centroids and anchors, drops its codes, and runs `Codes::encode` again from `--rows` with the `--encoder` / `--tier2-bits` / `--tier2-kind` given. `--nlist`, `--slack`, `--seed`, `--iters`, `--train-per-list`, `--max-train` and `--limit` are refused next to it (they describe a new partition; the values recorded in DIR's manifest are carried over). The result has DIR's partition fingerprint and byte-identical `offsets`, `ids`, `tier1`, `alpha`, `centroids`, `anchors` and `list_of` (`tests/cli.rs` compares the files), so two tier-2 widths can be compared on the same lists, and the second index costs an encode pass: 8.6 s wall for 8.8M vectors, against 4.5 min for the build. The manifest's `build` block keeps the original train/score/assign/pack times with the new `encode_secs`, and `build_env.reused_partition` records DIR, its fingerprint and that note. DIR is only read.

- **`--replicate β [--second-list closest|soar] [--soar-lambda L] [--replicate-tau T]`** (T2) adds boundary replication ([ivf.md](ivf.md) §12): the ⌊β·N⌋ vectors with the smallest margin `s_home − s_second` are stored in a second list as well. Combined with `--reuse-partition DIR` it keeps DIR's home partition and recomputes only the copies (one scoring pass, an encode); `--replicate 0` removes them. `--estimate` counts the copies.

```sh
# The T2 builds: the B5 default partition plus 10% copies, SOAR's second list.
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 --meta data/msmarco/emb/meta.json \
    --reuse-partition data/index/msmarco_n2200_s1.2_b6 --replicate 0.10 --second-list soar \
    --out data/index/msmarco_n2200_s1.2_b6_r0.10_soar
sh scripts/t2_build.sh        # all six (beta 0.05 / 0.10 / 0.15 x closest / soar), one at a time
```

### Memory, estimated before and measured after

`ivf::estimate_build_memory` adds up the arrays alive in each phase (bytes per vector at D = 256, 6-bit tier 2):

| phase | what is alive | per vector | 8,841,823 vectors |
|---|---|---:|---:|
| train | row permutation (4 B × n) + f32 sample of 64 × nlist rows (≤ 1M) + its assignment | | 0.20 GB at 2,200 lists; 0.68 GB at 8,800 |
| assign | top-8 (index, score) + regret + order + list | 76 B | 0.67 GB |
| encode tier 1 | ids, `list_of`, row-major codes **and** their blocks, scales as f32 and f16 | 78 B | 0.70 GB |
| finished index | ids, `list_of`, α′, tier-1 blocks, tier-2 records | 238 B | **2.11 GB** (8-bit: 2.67 GB; 4-bit: 1.54 GB) |

- **Peak anonymous memory is the finished index: about 2.1 GB** at 6 bits. The build's own scratch (0.7 GB) is released before tier 2 is allocated. `Ivf::build` now drops the top-8 arrays (64 B per vector) right after the assignment; before, they lived until the end of the build and overlapped the encoder.
- **Peak RSS is larger and means less.** `getrusage` counts resident pages of the mapped source file: up to 4.53 GB for `base256.f16`. Those are page-cache pages the OS can drop without swapping. Worst case 2.1 + 4.5 = **6.6 GB RSS** at 6 bits (7.2 GB at 8 bits), under the 8 GB target and well under 16 GB even if every source page stays resident.
- **Measured against the estimate** (2M × 256, 1,000 lists, 6-bit): estimate 0.45 GiB, peak footprint 0.52 GiB (0.53 GiB by `/usr/bin/time -l`), peak RSS 1.47 GiB after the build with a 0.95 GiB source. The 0.07 GiB over the estimate is the allocator holding the just-freed tier-1 scratch while tier 2 is allocated, plus thread stacks. Scaled by 4.42 the same slack is about 0.3 GB, so expect a footprint of **2.1 to 2.5 GB** on the full collection.
- On macOS the report prints both numbers: `peak RSS` and `peak footprint` (`proc_pid_rusage`, the figure Activity Monitor calls Memory), which excludes clean file-backed pages. The footprint is the one that has to fit.

### The capacity-assignment fallback (measured; left serial)

The B1 review flagged that points whose top-8 lists are all full are placed by a serial scan of the open lists (`assign_with_capacity`), and that this might not scale at slack 1.05 with thousands of lists. `BuildStats::fallback_time` now times exactly that path. On the first 2M MS MARCO vectors:

| nlist | slack | beyond top-8 | fallback | assign (serial) | score (parallel) | build |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.05 | 1.43% (28,600 points) | 3.6 s | 4.9 s | 53 s | 79 s |
| 2,200 | 1.05 | 1.54% (30,800 points) | 6.8 s | 7.3 s | 126 s | 240 s |
| 1,000 | 1.2 | 0.31% (6,200 points) | 0.37 s | 0.67 s | 64 s | 97 s |

- The fallback is 3 to 5% of the build at slack 1.05 and under 1% at slack 1.2.
- It cannot grow out of proportion. A fallback point costs at most `nlist × dim` multiply-adds; every point costs exactly that in the parallel scoring pass. So fallback ÷ score ≤ (fraction beyond top-8) × (threads): about 1.5% × 10 = 15% in the worst case, at any N and any nlist, and the fraction beyond top-8 did not move between 1,000 and 2,200 lists.
- These runs shared the machine with two other jobs, which slows the parallel phase more than the serial one. Measured fallback ÷ score was 5 to 7%; on an idle machine it can approach the 15% bound.
- **Training** uses the same function on the sample (140,800 rows at 2,200 lists). Its first iteration starts from random centroids and 23% of the sample falls through: 3.8 s of fallback. From the second iteration on it is 0.24 s falling to 0.03 s (0.5 to 2% of the sample). In total 4.4 s of an 80 s training phase.
- So it was **not changed**. Projected for 8.8M vectors at 2,200 lists and slack 1.05: about 136,000 fallback points, 30 s under the same load, next to a scoring pass of roughly ten minutes. If it ever matters, the exact fix is known: predict the overflow set with a cheap dry run of the greedy loop, compute top-32 for those points in parallel, and consult that list before scanning `open` (the first open list in a point's ranking is the same list the scan finds, so the result is bit-identical).

## 8. Smoke test: the first 2M MS MARCO passages

`data/scratch/base256.sub2m.f16` is the first 40 finished 256-d shards (rows 0 to 1,999,999) concatenated. Machine under load (see top); 10 threads.

```sh
cargo run --release --bin build-index -- --rows data/scratch/base256.sub2m.f16 \
    --meta data/scratch/meta.json --nlist 1000 --slack 1.2 --tier2-bits 6 \
    --tier2-kind residual --encoder residual --seed 0 \
    --out data/scratch/idx_sub2m_n1000_s1.2_b6
```

| | |
|---|---|
| build | 96.5 s: finite check 1.5, train 27.3, score 64.0, assign 0.67, pack 0.55, encode 2.5 |
| lists | L_max 2,400; median 2,343; max/mean 1.200; 7.24% not in top-1; 0.31% beyond top-8 |
| save | 0.72 s, `fsync` included |
| index on disk | **457 MiB** (479,352,045 bytes): tier 2 392.0 MB, tier 1 64.3 MB, ids 8.0, `list_of` 8.0, α′ 4.0, centroids + anchors 2.0, fvecs 1.0 |
| per vector | 239.7 bytes (196 tier 2 + 32.1 tier 1 + 10 + routing) |
| load, full verification | 0.40 to 1.3 s (warm cache; three runs under load) |
| load, shape only | **2.1 ms** (0.44 GiB mapped, 2.1 MB decoded) |
| peak RSS / peak footprint | 1.47 GiB / 0.52 GiB after the build (1.75 GiB RSS at exit, after the verifying reload mapped the index too) |

**Recall on the subset** (not an MS MARCO result: 2M of 8.8M passages, 500 dev queries, exact 256-d truth computed for this subset by `gt` in f16 mode in 33 s):

| nprobe of 1,000 | k′ | recall@10 | recall@50 | Robustness-0.9@50 | worst 1% | codes scanned |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 500 | 0.763 | 0.741 | 0.384 | 0.036 | 16,911 |
| 16 | 500 | 0.838 | 0.816 | 0.508 | 0.132 | 33,593 |
| 32 | 500 | 0.896 | 0.875 | 0.644 | 0.264 | 66,833 |
| 64 | 500 | 0.937 | 0.918 | 0.750 | 0.396 | 132,450 |
| 64 | 1,000 | 0.938 | 0.929 | 0.784 | 0.400 | 132,450 |
| 1,000 (all) | 5,000 | 0.981 | 0.983 | 1.000 | 0.920 | 2,000,000 |

- The last row (first 100 queries) is the pipeline's ceiling here: every list probed, 5,000 candidates reranked with 6-bit tier 2. It ties the truth file to the index.
- Recall rises slowly with nprobe: scanning 6.6% of the codes (64 of 1,000 lists) reaches 0.92, and the worst 1% of queries are far below the mean at every setting. Whether that is routing, list size or the subset is B5's subject, on the full collection with the real truth; nothing here should be quoted.
- Latency columns were printed and are not reproduced: with a load average above 70 they measure the other jobs.

The load generator ran against the same directory (`load --engine coded --index … --queries data/workloads/drg/queries.256.f16 --tasks-file data/workloads/drg/tasks.jsonl --think-scale 0.001`): index loaded and verified in 0.4 s, 246,812 f16 queries read, `think_ms` taken from the file for all 95,994 tasks (mean gap 24.159 ms after the 0.001 scale, i.e. the 24,159 ms of docs/workloads.md).

## 9. Commands for B5 on the full collection

```sh
# 0. Does it fit? (prints the estimate; about 2.0 GiB anonymous + 4.2 GiB of mapped source)
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
    --meta data/msmarco/emb/meta.json --nlist 2200 --tier2-bits 6 --estimate

# 1. Build once per (nlist, slack, tier-2) point. nlist 8800 / 2200 / 880 = lists of 1k / 4k / 10k.
cargo run --release --bin build-index -- --rows data/msmarco/emb/base256.f16 \
    --meta data/msmarco/emb/meta.json --nlist 2200 --slack 1.2 \
    --tier2-bits 6 --tier2-kind residual --encoder residual --seed 0 \
    --out data/index/msmarco_n2200_s1.2_b6

# 2. Sweep nprobe x k' against the 256-d truth (and the 768-d truth as the second column),
#    writing the top-50 per dev query for nDCG / MRR.
cargo run --release --bin bench -- index --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/dev.256.f16 \
    --truth data/msmarco/gt/<dev 256-d top-100>.ivecs --truth-alt data/msmarco/gt/<dev 768-d top-100>.ivecs \
    --nprobe 8,16,32,64,128 --kprime 200,500,1000 \
    --qids data/msmarco/emb/queries/dev.ids --out-ids results/raw/b5/dev_n2200.tsv --tag b5

# 3. Under load, from the same directory.
cargo run --release --bin load -- --engine coded --index data/index/msmarco_n2200_s1.2_b6 \
    --queries data/msmarco/emb/queries/load.256.f16 \
    --tasks-file data/workloads/knn/mix.w8.tasks.jsonl \
    --nprobe 32 --kprime 500 --workers 3 --mode burst --rho 0.5 --duration 10 \
    --out results/load/b5_knn_mix_w8

# 4. Probed-list overlap on the real centroids.
#    data/index/msmarco_n2200_s1.2_b6/centroids.fvecs   (2,200 x 256 f32, fvecs)
```

The truth file names under `data/msmarco/gt/` are whatever `scripts/gt.py` writes; `bench index` needs `.ivecs` with at least 50 ids per row, row `i` for query row `i`, and refuses a file that names an id the index does not hold. Result-file formats are in [eval.md](../eval.md) §9.

## 10. Tests

| file | tests | what they pin down |
|---|---:|---|
| `src/index.rs` | 17 | XXH64 against the reference; header encode/parse; round trip (arrays, fingerprint, hits bit for bit, both verify levels); every stored variant (global mean, RaBitQ, direct, no tier 2, Hamming); manifest contents; re-save; interrupted save; **truncation** of each of seven files at five lengths, and one byte too long; **a flipped byte** in each of eight files; shape-only skips exactly the mapped checksums; five kinds of header damage; swapped files; **fourteen manifest edits**; wrong fingerprint; valid checksums over an invalid partition (decreasing offsets, id out of range, duplicate id, wrong or out-of-range `list_of`, NaN scale, infinite centroid); no out-of-bounds read after a shape-only load |
| `src/buf.rs` | 4 | owned and mapped views agree; f16 bits; out-of-bounds and overflowing ranges refused; misaligned start refused |
| `src/mem.rs` | 1 | readings are plausible and monotone |
| `src/ivf.rs` | +1 | the memory estimate for the B5 build, per phase |
| `src/flat.rs` | +1 | streaming truth over `Rows` equals `flat::search` bit for bit |
| `src/loadgen.rs` | +4 | `think_ms` parsing and validation; recorded gaps replace sampled ones per task without disturbing the sampled stream; scaling and clearing; a run chains rounds on the recorded gaps |
| `src/io.rs` | (extended) | the third sidecar layout; an explicitly named sidecar; a row prefix |
| `tests/zero_alloc.rs` | +2 | a loaded index allocates nothing per query (five variants, four parameter sets); the engine adapter on a loaded index |
| `tests/cli.rs` | 1 | the binaries end to end: `build-index` (estimate, build, centroid dump, refusal without a shape) → `gt` f16 mode → `bench index` (recall lines, TSV and ivecs contents, wrong-collection truth refused) → `load --index` (f16 queries, `think_ms` × scale in the CSV, `--ignore-think-ms`, four refusals, a damaged index refused by both consumers) |
| T2: `src/index.rs` | +3 | a replicated index round-trips (manifest fields, arrays, `ReplicationInfo`, hits bit for bit at both verify levels, exhaustive probe + exact rerank = flat search on the loaded index); a version-1 index (manifest and headers rewritten to 1) still loads and answers identically, version 0 and 3 are refused; a `replication` object that disagrees with the arrays is refused (missing, wrong copy count, three lists, unknown rule, SOAR without λ, β out of range, version 1 with copies; a vector in three lists; a vector missing from its home list) |
| T2: `tests/cli.rs` | +1 | `build-index --replicate` from scratch and `--reuse-partition --replicate` give byte-identical files; replicated = plain + codes (centroids, anchors, `list_of`, tier 2 identical); reuse without `--replicate` keeps the copies, `--replicate 0` removes them; `bench index` on a replicated index (routing recall, duplicates, `--widen 2`, distinct ids in the result files) |

## 11. What is not done

- **No cold-cache measurement.** Dropping the page cache needs `sudo purge` on macOS. The cold numbers (first-query latency after a shape-only load, faults per query) belong to the Linux box in P2, where `posix_fadvise(DONTNEED)` and per-thread fault counters exist.
- **No `mlock` / huge pages.** Under memory pressure the OS may evict index pages; the tail then contains major faults. PLAN §2.5's stats record has a page-fault field for exactly this, still unfilled on macOS.
- ~~No replication in the format.~~ Done in T2: format version 2 (§2a).
- **At most two lists per vector.** `max_lists` is recorded so that a format with more is distinguishable, but the loader's check and the query-side widening (`MAX_LISTS`) assume 2.
- **The source file is recorded, not re-checked.** `load` does not compare the manifest's source size and mtime with the file on disk; exact rerank against a different `base256.f16` would silently be wrong. The fields are there for a script to compare.
- **Big-endian targets cannot load** the mapped arrays (refused, not converted).
- **Fallback left serial**, see §7.
- **Timings are from a loaded machine.** Every time in this document should be re-taken on an idle one before it is quoted.

## 12. Questions an interviewer might ask

**Why memory-map instead of reading the files into memory?**
Three reasons. Start-up: a map is a few system calls whatever the size, and pages arrive when touched; reading 2 GB takes seconds before the first query. Sharing: mapped file pages live in the page cache, so several processes serving the same index share one physical copy, and a restarted process finds the pages still cached. Memory pressure: clean file-backed pages can be dropped by the OS and re-read later; the same bytes in a `Vec` are anonymous memory that must be swapped. The price is that the OS, not the program, decides what is resident.

**What is the page cache, exactly?**
The kernel's cache of file contents, in page-sized units (16 KiB on Apple silicon, 4 KiB on x86 Linux). `read` copies from it into your buffer; `mmap` maps its pages straight into your address space, so there is no copy and no second copy of the data. A page that has not been modified is "clean": identical to the disk, so it can be discarded at any time.

**Cold versus warm: what does a query cost in each?**
Warm, every page is resident and a read is a memory access. Cold, the first touch of a page is a *major fault*: the thread blocks while the kernel reads the page from disk, roughly 100 µs on NVMe, against a warm query of a few hundred µs in total. A query touches `nprobe` lists of tier 1 sequentially (read-ahead helps: the fault brings neighbouring pages) and k′ tier-2 records at random (read-ahead does not help: k′ = 500 can mean 500 faults, tens of milliseconds). So the cold tail is a tier-2 problem. That is why `load` verifies by default (the checksum pass leaves everything warm), why tier 2 is advised `MADV_RANDOM`, and why a latency claim must say which state it measured.

**Why does RSS overstate what the build needs?**
RSS counts every resident page mapped by the process, including the mapped 4.5 GB source file. Those pages are reclaimable page cache. The footprint (anonymous and dirty memory) is what cannot be dropped; for the full build it is about 2.1 GB against a possible RSS of 6.6 GB.

**Is `mmap` always the right choice for a database?**
No ("Are You Sure You Want to Use MMAP in Your Database Management System?", Crotty, Leis and Pavlo, CIDR 2022). The OS evicts without knowing the workload, a fault blocks the thread with no way to do other work meanwhile, I/O errors arrive as signals, and for *writable* data there is no control over when a dirty page reaches disk. This index avoids the worst of it by being read-only and immutable, and by fitting in RAM: after warm-up there is no eviction and no fault. For an index larger than memory the right design is explicit I/O for tier 2 (io_uring, a batch of k′ reads issued at once), which is how DiskANN and SPANN read their on-disk tier.

**What stops a corrupted file from causing undefined behaviour?**
Only one thing is unsafe: viewing mapped bytes as a typed slice. Its preconditions (bounds, alignment, every bit pattern valid, byte order) are checked when the view is created. Everything after is safe indexing, so a bad id is a panic, not a wild read. The checksums are for *correctness* (detect the damage), not for memory safety (which does not depend on them).

**Why can a NaN in a mapped f16 array not be undefined behaviour?**
Because NaN is a valid value of the type. "Valid bit pattern" is a memory-safety property; "finite" is a semantic one. The format checks the first by construction (`Pod`) and the second explicitly (full verification scans α′ for non-finite values, because the scan kernel and the collector disagree about where NaN sorts).

**Why is the header 64 bytes?**
So the values start on a cache-line boundary when the file is mapped, which also satisfies every element alignment. It is checked at run time anyway: a file could be mapped at an offset, or copied into a buffer, by other code.

**Why XXH64 and not CRC-32 or SHA-256?**
CRC-32 without hardware carry-less multiply is a table lookup per byte, slow for gigabytes, and 32 bits. SHA-256 is cryptographic strength nobody needs here at about a tenth of the speed. XXH64 is 64 bits, runs near memory bandwidth, and is simple enough to own.

**Why write the manifest last?**
It is the commit record. Arrays without a manifest are garbage that `load` refuses; a manifest only exists once every array it names is complete and synced, and the rename that publishes it is atomic. The same idea as a database writing its data pages before the log record that makes them visible.

**How would you update the index in place?**
Not in place. Build a new directory, verify it, then switch a pointer (a symlink, or the path in a config) atomically; readers that still have the old files mapped keep them until they close, because an unlinked file lives until its last mapping goes. In-place mutation is exactly what makes `mmap` unsafe.

**Why are centroids copied when everything else is mapped?**
They are small (megabytes), read in full on every query, and the copy removes two assumptions for free: the bytes are decoded, so alignment and byte order do not matter, and they are anonymous memory, so routing never takes a page fault because the page cache was trimmed.

**What breaks at 100× the size?**
The index (210 GB) no longer fits in RAM, so the "warm after verification" assumption goes. Tier 2 needs explicit batched I/O, verification must be incremental (per-block checksums, checked on read) instead of one pass at load, `u32` ids run out at 4.3 billion, and one file per array becomes many shards with their own manifests.
