//! The persistent index: [`save`] an [`Ivf`] (partition + codes) to a
//! directory, [`load`] it back by memory-mapping (PLAN §2.3 item 6). The
//! format, the safety argument and the reasoning are written up in
//! docs/engine/index_format.md; this header is the short version.
//!
//! # On disk
//!
//! A directory with one JSON manifest and one file per array:
//!
//! | file            | type | count                         | loaded as |
//! |-----------------|------|-------------------------------|-----------|
//! | `manifest.json` | JSON | —                             | parsed    |
//! | `offsets.u64`   | u64  | `nlist + 1`                   | decoded copy |
//! | `centroids.f32` | f32  | `nlist · dim` (unit)          | decoded copy |
//! | `anchors.f32`   | f32  | `nlist · dim`                 | decoded copy |
//! | `ids.u32`       | u32  | `total` (list order)          | **mmap** |
//! | `tier1.u8`      | u8   | `blocks · 32 · dim/8`         | **mmap** |
//! | `alpha.f16`     | f16  | `total` (list order)          | **mmap** |
//! | `tier2.u8`      | u8   | `n · record_bytes` (by id)    | **mmap** |
//! | `list_of.u32`   | u32  | `n` (by id)                   | **mmap** |
//! | `global_mean.f32` | f32 | `dim` (only encoders centred on the global mean) | decoded copy |
//! | `centroids.fvecs` | fvecs | `nlist` rows — a convenience copy for scripts, not read back | — |
//!
//! Every array file is a 64-byte header ([`HEADER_BYTES`]) followed by the
//! values, little-endian, nothing else. A mapping starts on a page boundary,
//! so the values start at a 64-byte-aligned address. The header and the
//! manifest both carry the element type, the element count and an XXH64
//! checksum of the values, and must agree.
//!
//! # Loading
//!
//! The three routing arrays are small (`nlist`-sized: 18 MB at 8,800 lists)
//! and read on every query, so they are *decoded* into owned memory with
//! `from_le_bytes`: no cast, no alignment or byte-order assumption. The five
//! per-vector arrays are mapped and viewed in place through
//! [`crate::buf::Buf`], whose constructor checks bounds, alignment and byte
//! order before the one pointer cast.
//!
//! [`load`] always checks the manifest, every header and every file size
//! against the shape the manifest declares, and the list offsets. With
//! [`Verify::Full`] (the default) it also checksums every array and checks
//! that the arrays describe one consistent partition (ids in range, `list_of`
//! the inverse of the lists, the fingerprint). That reads the whole index
//! once, which also puts it in the page cache. [`Verify::Shape`] skips it:
//! the load is then a handful of `mmap` calls and pages come in on demand.
//!
//! # Writing
//!
//! Arrays first, each flushed with `fsync`; `manifest.json` last, written to
//! a temporary name and renamed. A directory without a manifest is not an
//! index, so a build that dies halfway leaves nothing loadable.

use crate::buf::{Buf, MapError, Pod};
use crate::io::{self as vio, Matrix};
use crate::ivf::{
    BuildStats, Ivf, IvfParams, MAX_LISTS, Replication, ReplicationInfo, SecondList, partition_fingerprint,
};
use crate::kernel::{self, Kernel};
use crate::quant::{self, Encoder, QueryMode, Reference, Rotation};
use crate::search::{CodeParams, Codes, Tier1Scan, Tier2Kind};
use crate::tier2::Tier2Scorer;
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

/// Version of the directory layout and of the array header that [`save`]
/// writes.
///
/// - **1** (B5): exactly one code per vector (`total_codes == n`).
/// - **2** (T2): boundary replication. `total_codes` may exceed `n`; the
///   manifest gains a `replication` object (null without it). The array
///   files and their header layout are unchanged, so a version-1 index is a
///   valid version-2 index without replication and [`load`] reads both.
pub const FORMAT_VERSION: u32 = 2;
/// Oldest version [`load`] still reads.
pub const MIN_FORMAT_VERSION: u32 = 1;
/// Size of the header at the start of every array file. Also the alignment
/// of the values: a mapping is page-aligned and the values start here.
pub const HEADER_BYTES: usize = 64;
/// First eight bytes of every array file.
pub const MAGIC: [u8; 8] = *b"ONEBITAR";
/// Name of the manifest inside the index directory.
pub const MANIFEST: &str = "manifest.json";

// ---------------------------------------------------------------------------
// XXH64
// ---------------------------------------------------------------------------

/// XXH64 (Yann Collet's xxHash, 64-bit variant), seed 0 everywhere here.
///
/// Why this hash: the checksum has to detect accidental damage (a truncated
/// copy, a flipped block, two files swapped) in gigabytes of data without
/// dominating the load. XXH64 reads 32 bytes per step in four independent
/// lanes and runs at memory-bandwidth speed; a byte-at-a-time FNV or a table
/// CRC-32 is 10–20× slower. It is not cryptographic and does not need to be.
///
/// Why written here instead of a dependency: it is 40 lines with a public
/// specification and test vectors (checked below), and the format should not
/// change meaning with a crate upgrade. Any xxHash tool computes the same
/// value (`xxhsum -H64`, Python `xxhash.xxh64`), so a file can be checked
/// from outside this code.
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;
    #[inline(always)]
    fn round(acc: u64, input: u64) -> u64 {
        acc.wrapping_add(input.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
    }
    #[inline(always)]
    fn read64(b: &[u8]) -> u64 {
        u64::from_le_bytes(b[..8].try_into().unwrap())
    }

    let mut stripes = data.chunks_exact(32);
    let mut h = if data.len() >= 32 {
        let mut v = [seed.wrapping_add(P1).wrapping_add(P2), seed.wrapping_add(P2), seed, seed.wrapping_sub(P1)];
        for s in &mut stripes {
            v[0] = round(v[0], read64(&s[0..]));
            v[1] = round(v[1], read64(&s[8..]));
            v[2] = round(v[2], read64(&s[16..]));
            v[3] = round(v[3], read64(&s[24..]));
        }
        let mut h = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
        for lane in v {
            h = (h ^ round(0, lane)).wrapping_mul(P1).wrapping_add(P4);
        }
        h
    } else {
        seed.wrapping_add(P5)
    };
    h = h.wrapping_add(data.len() as u64);

    let mut rest = stripes.remainder();
    while rest.len() >= 8 {
        h = (h ^ round(0, read64(rest))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        rest = &rest[8..];
    }
    if rest.len() >= 4 {
        let word = u32::from_le_bytes(rest[..4].try_into().unwrap()) as u64;
        h = (h ^ word.wrapping_mul(P1)).rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
        rest = &rest[4..];
    }
    for &byte in rest {
        h = (h ^ (byte as u64).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Why an index could not be saved or loaded. Loading never panics on a bad
/// directory: every problem is one of these.
#[derive(Debug)]
pub enum IndexError {
    /// The operating system refused something (missing file, permissions).
    Io { path: PathBuf, source: std::io::Error },
    /// `manifest.json` is not valid JSON, is not an index manifest, or lacks
    /// a field.
    Manifest(String),
    /// A written format this code does not read.
    Version { found: u64 },
    /// An array file's size is not `64 + count · element size`: cut short,
    /// or padded, or the wrong file.
    Size { file: String, expected: u64, found: u64 },
    /// An array file does not start with a valid header.
    Header { file: String, problem: String },
    /// The manifest and an array (its header, or the shape the manifest
    /// itself declares) disagree.
    Mismatch { file: String, what: String, manifest: String, found: String },
    /// The values of an array do not hash to the recorded checksum.
    Checksum { file: String, expected: u64, found: u64 },
    /// The mapping cannot be viewed as the array's type.
    Map { file: String, source: MapError },
    /// The arrays are intact but do not describe a valid index.
    Invalid(String),
    /// The index cannot be written in this format.
    Unsupported(String),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            IndexError::Manifest(why) => write!(f, "{MANIFEST}: {why}"),
            IndexError::Version { found } => {
                write!(f, "index format version {found} is not supported (this build reads versions {MIN_FORMAT_VERSION} to {FORMAT_VERSION})")
            }
            IndexError::Size { file, expected, found } => {
                write!(f, "{file}: file is {found} bytes, expected {expected} (truncated or not this index's file)")
            }
            IndexError::Header { file, problem } => write!(f, "{file}: bad header: {problem}"),
            IndexError::Mismatch { file, what, manifest, found } => {
                write!(f, "{file}: {what} is {found}, but the manifest says {manifest}")
            }
            IndexError::Checksum { file, expected, found } => {
                write!(f, "{file}: checksum {found:016x} does not match the recorded {expected:016x} (corrupt data)")
            }
            IndexError::Map { file, source } => write!(f, "{file}: {source}"),
            IndexError::Invalid(why) => write!(f, "inconsistent index: {why}"),
            IndexError::Unsupported(why) => write!(f, "cannot save this index: {why}"),
        }
    }
}

impl std::error::Error for IndexError {}

fn io_err(path: &Path) -> impl FnOnce(std::io::Error) -> IndexError + '_ {
    move |source| IndexError::Io { path: path.to_path_buf(), source }
}

// ---------------------------------------------------------------------------
// Array files
// ---------------------------------------------------------------------------

/// Element type of an array file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    U8,
    U32,
    U64,
    F16,
    F32,
}

impl Dtype {
    const ALL: [Dtype; 5] = [Dtype::U8, Dtype::U32, Dtype::U64, Dtype::F16, Dtype::F32];

    /// The tag stored in the header.
    fn tag(self) -> u32 {
        match self {
            Dtype::U8 => 1,
            Dtype::U32 => 2,
            Dtype::U64 => 3,
            Dtype::F16 => 4,
            Dtype::F32 => 5,
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Dtype::U8 => 1,
            Dtype::F16 => 2,
            Dtype::U32 | Dtype::F32 => 4,
            Dtype::U64 => 8,
        }
    }

    /// The name used in the manifest and as the file extension.
    pub fn name(self) -> &'static str {
        match self {
            Dtype::U8 => "u8",
            Dtype::U32 => "u32",
            Dtype::U64 => "u64",
            Dtype::F16 => "f16",
            Dtype::F32 => "f32",
        }
    }
}

/// The 64-byte header of an array file. All integers little-endian.
///
/// | bytes  | field |
/// |--------|-------|
/// | 0..8   | magic `ONEBITAR` |
/// | 8..12  | format version (u32) |
/// | 12..16 | element type tag (u32): 1 u8, 2 u32, 3 u64, 4 f16, 5 f32 |
/// | 16..24 | element count (u64) |
/// | 24..32 | XXH64 of the values, seed 0 (u64) |
/// | 32..36 | element size in bytes (u32; redundant with the tag, checked) |
/// | 36..40 | zero |
/// | 40..64 | array name, ASCII, zero-padded (24 bytes) |
#[derive(Debug, Clone, PartialEq, Eq)]
struct Header {
    dtype: Dtype,
    count: u64,
    checksum: u64,
    name: String,
}

const NAME_BYTES: usize = 24;

impl Header {
    fn encode(&self) -> [u8; HEADER_BYTES] {
        assert!(self.name.len() <= NAME_BYTES && self.name.is_ascii(), "array name too long or not ASCII");
        let mut h = [0u8; HEADER_BYTES];
        h[0..8].copy_from_slice(&MAGIC);
        h[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&self.dtype.tag().to_le_bytes());
        h[16..24].copy_from_slice(&self.count.to_le_bytes());
        h[24..32].copy_from_slice(&self.checksum.to_le_bytes());
        h[32..36].copy_from_slice(&(self.dtype.size() as u32).to_le_bytes());
        h[40..40 + self.name.len()].copy_from_slice(self.name.as_bytes());
        h
    }

    fn parse(bytes: &[u8], file: &str) -> Result<Header, IndexError> {
        let bad = |problem: String| IndexError::Header { file: file.to_string(), problem };
        let Some(h) = bytes.first_chunk::<HEADER_BYTES>() else {
            return Err(bad(format!("file is shorter than the {HEADER_BYTES}-byte header")));
        };
        let u32_at = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
        if h[0..8] != MAGIC {
            return Err(bad("wrong magic bytes (not a onebit array file)".to_string()));
        }
        if !(MIN_FORMAT_VERSION..=FORMAT_VERSION).contains(&u32_at(8)) {
            return Err(IndexError::Version { found: u32_at(8) as u64 });
        }
        let tag = u32_at(12);
        let dtype = Dtype::ALL
            .into_iter()
            .find(|d| d.tag() == tag)
            .ok_or_else(|| bad(format!("unknown element type tag {tag}")))?;
        if u32_at(32) as usize != dtype.size() {
            return Err(bad(format!("element size {} does not match type {}", u32_at(32), dtype.name())));
        }
        let name_bytes = &h[40..];
        let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        let name = std::str::from_utf8(&name_bytes[..end])
            .ok()
            .filter(|n| n.is_ascii() && name_bytes[end..].iter().all(|&b| b == 0))
            .ok_or_else(|| bad("array name is not zero-padded ASCII".to_string()))?;
        Ok(Header { dtype, count: u64_at(16), checksum: u64_at(24), name: name.to_string() })
    }
}

/// What the manifest records about one array file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    name: String,
    file: String,
    dtype: Dtype,
    count: u64,
    checksum: u64,
}

impl Entry {
    fn to_json(&self) -> Value {
        json!({
            "file": self.file, "dtype": self.dtype.name(), "count": self.count,
            "bytes": HEADER_BYTES as u64 + self.count * self.dtype.size() as u64,
            "xxh64": format!("{:016x}", self.checksum),
        })
    }
}

/// Write one array file: header, then `values` (already little-endian
/// bytes), then `fsync`.
fn write_array(dir: &Path, name: &str, dtype: Dtype, values: &[u8]) -> Result<Entry, IndexError> {
    assert_eq!(values.len() % dtype.size(), 0, "{name}: byte length is not a whole number of elements");
    let entry = Entry {
        name: name.to_string(),
        file: format!("{name}.{}", dtype.name()),
        dtype,
        count: (values.len() / dtype.size()) as u64,
        checksum: xxh64(values, 0),
    };
    let header = Header { dtype, count: entry.count, checksum: entry.checksum, name: name.to_string() };
    let path = dir.join(&entry.file);
    let mut f = File::create(&path).map_err(io_err(&path))?;
    f.write_all(&header.encode()).map_err(io_err(&path))?;
    f.write_all(values).map_err(io_err(&path))?;
    f.sync_all().map_err(io_err(&path))?;
    Ok(entry)
}

/// Little-endian bytes of a typed array. An explicit encode (one temporary
/// copy of at most the largest non-byte array, 4 B per vector) instead of a
/// cast: it is correct on any machine and needs no unsafe.
fn le_bytes<T: Copy, const W: usize>(values: &[T], encode: impl Fn(T) -> [u8; W]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * W);
    for &v in values {
        out.extend_from_slice(&encode(v));
    }
    out
}

// ---------------------------------------------------------------------------
// Save
// ---------------------------------------------------------------------------

/// The file an index was built from, recorded so a stale index can be told
/// from a fresh one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    /// Path as given to the build.
    pub path: String,
    /// File size.
    pub bytes: u64,
    /// Modification time, seconds since the Unix epoch (0 if unavailable).
    pub mtime_unix: u64,
}

impl Source {
    /// Size and modification time of `path` as it is now.
    pub fn of(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref();
        let meta = std::fs::metadata(path)?;
        let mtime_unix =
            meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        Ok(Self { path: path.to_string_lossy().into_owned(), bytes: meta.len(), mtime_unix })
    }
}

/// What [`save`] records about how the index was made. None of it is needed
/// to search; all of it is needed to trust a number six weeks later.
pub struct Provenance<'a> {
    /// The parameters the index was built with (the [`Ivf`] itself keeps
    /// only what a query needs).
    pub params: &'a IvfParams,
    /// The file the vectors came from, if any.
    pub source: Option<Source>,
    /// Git revision of the code that built it ([`git_sha`]).
    pub git: String,
    /// Anything else worth keeping (peak RSS, wall time, the command line).
    /// Stored verbatim under `"build_env"`.
    pub extra: Value,
}

/// What [`save`] wrote.
#[derive(Debug, Clone)]
pub struct Saved {
    /// Total bytes of the directory's files.
    pub bytes: u64,
    /// `(file name, bytes)` for every file, manifest included.
    pub files: Vec<(String, u64)>,
    /// Wall time of the save.
    pub elapsed: Duration,
}

fn tier2_kind_name(kind: Tier2Kind) -> &'static str {
    match kind {
        Tier2Kind::Direct => "direct",
        Tier2Kind::Residual => "residual",
    }
}

fn secs(d: Duration) -> f64 {
    d.as_secs_f64()
}

/// The manifest's `replication` object (docs/engine/index_format.md).
fn replication_json(r: &ReplicationInfo) -> Value {
    json!({
        "max_lists": MAX_LISTS,
        "beta": r.params.beta,
        "second_list": r.params.second.name(),
        "soar_lambda": match r.params.second {
            SecondList::Soar { lambda } => json!(lambda),
            SecondList::Closest => Value::Null,
        },
        "tau_requested": r.params.tau,
        "budget": r.budget,
        "copies": r.copies,
        "tau": r.tau,
        "skipped_full": r.skipped_full,
        "not_closest": r.not_closest,
        "mean_abs_cos": r.mean_abs_cos,
        "home_capacity": r.home_capacity,
        "capacity": r.capacity,
        "anchors": "home members only",
        "score_secs": secs(r.score_time),
        "select_secs": secs(r.select_time),
    })
}

/// Parse the manifest's `replication` object. `copies` is what the shape
/// says (`total_codes − n`) and must agree with the object.
fn replication_from(v: &Value, copies: usize) -> Result<Option<ReplicationInfo>, IndexError> {
    let bad = |why: String| IndexError::Manifest(format!("replication: {why}"));
    if v.is_null() {
        return if copies == 0 { Ok(None) } else { Err(bad(format!("{copies} codes beyond one per vector, but no 'replication' object"))) };
    }
    if v["max_lists"].as_u64() != Some(MAX_LISTS as u64) {
        return Err(bad(format!("max_lists must be {MAX_LISTS}")));
    }
    if v["copies"].as_u64() != Some(copies as u64) {
        return Err(bad(format!("'copies' is {}, but total_codes - n is {copies}", v["copies"])));
    }
    let beta = v["beta"].as_f64().ok_or_else(|| bad("missing 'beta'".into()))?;
    let second = match (v["second_list"].as_str(), v["soar_lambda"].as_f64()) {
        (Some("closest"), _) => SecondList::Closest,
        (Some("soar"), Some(lambda)) => SecondList::Soar { lambda: lambda as f32 },
        _ => return Err(bad("second_list must be \"closest\", or \"soar\" with a soar_lambda".into())),
    };
    let params = Replication { beta, second, tau: v["tau_requested"].as_f64().map(|t| t as f32) };
    params.validate().map_err(|e| IndexError::Manifest(e.to_string()))?;
    let count = |key: &str| v[key].as_u64().unwrap_or(0) as usize;
    Ok(Some(ReplicationInfo {
        params,
        budget: count("budget"),
        copies,
        tau: v["tau"].as_f64().map(|t| t as f32),
        skipped_full: count("skipped_full"),
        not_closest: count("not_closest"),
        mean_abs_cos: v["mean_abs_cos"].as_f64().unwrap_or(0.0),
        home_capacity: count("home_capacity"),
        capacity: count("capacity"),
        score_time: duration_field(&v["score_secs"]),
        select_time: duration_field(&v["select_secs"]),
    }))
}

fn stats_json(s: &BuildStats) -> Value {
    json!({
        "capacity": s.capacity,
        "min_list": s.min_list, "median_list": s.median_list, "max_list": s.max_list,
        "mean_list": s.mean_list, "max_over_mean": s.max_over_mean,
        "pct_not_top1": s.pct_not_top1, "pct_beyond_top_m": s.pct_beyond_top_m,
        "objective": s.objective, "final_objective": s.final_objective,
        "train_secs": secs(s.train_time), "score_secs": secs(s.score_time),
        "assign_secs": secs(s.assign_time), "fallback_secs": secs(s.fallback_time),
        "pack_secs": secs(s.pack_time), "encode_secs": secs(s.encode_time),
    })
}

/// Write `ivf` (which must have codes) to the directory `dir`, creating it
/// if needed and replacing an index already there.
///
/// Order: remove the old manifest, write and `fsync` every array, then
/// write the manifest under a temporary name and rename it into place. At
/// every instant the directory either has no manifest (not loadable) or a
/// manifest whose arrays are all complete.
pub fn save(ivf: &Ivf, dir: impl AsRef<Path>, provenance: &Provenance) -> Result<Saved, IndexError> {
    let t = Instant::now();
    let dir = dir.as_ref();
    let codes =
        ivf.codes.as_ref().ok_or_else(|| IndexError::Unsupported("it has no codes (IvfParams::codes = None)".into()))?;
    let params = codes.params;
    let encoder = Encoder::PRESETS
        .iter()
        .find(|(_, _, e)| *e == params.encoder)
        .map(|(name, _, _)| *name)
        .ok_or_else(|| IndexError::Unsupported("its tier-1 encoder is not one of the named presets".into()))?;
    if codes.partition != ivf.fingerprint {
        return Err(IndexError::Unsupported("its codes were encoded for another partition".into()));
    }

    std::fs::create_dir_all(dir).map_err(io_err(dir))?;
    let manifest_path = dir.join(MANIFEST);
    match std::fs::remove_file(&manifest_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_err(&manifest_path)(e)),
    }

    let offsets: Vec<u64> = ivf.offsets.iter().map(|&o| o as u64).collect();
    let mut entries = vec![
        write_array(dir, "offsets", Dtype::U64, &le_bytes(&offsets, u64::to_le_bytes))?,
        write_array(dir, "ids", Dtype::U32, &le_bytes(&ivf.ids, u32::to_le_bytes))?,
        write_array(dir, "tier1", Dtype::U8, &codes.tier1)?,
        write_array(dir, "alpha", Dtype::F16, &le_bytes(&codes.scale, f16::to_le_bytes))?,
        write_array(dir, "centroids", Dtype::F32, &le_bytes(&ivf.centroids.data, f32::to_le_bytes))?,
        write_array(dir, "anchors", Dtype::F32, &le_bytes(&ivf.anchors.data, f32::to_le_bytes))?,
        write_array(dir, "list_of", Dtype::U32, &le_bytes(&ivf.list_of, u32::to_le_bytes))?,
    ];
    if params.tier2.is_some() {
        entries.push(write_array(dir, "tier2", Dtype::U8, &codes.tier2)?);
    }
    if !codes.global_mean.is_empty() {
        entries.push(write_array(dir, "global_mean", Dtype::F32, &le_bytes(&codes.global_mean, f32::to_le_bytes))?);
    }
    // For scripts (scripts/overlap.py reads fvecs). Not part of the index:
    // not in `arrays`, not read by `load`.
    let fvecs = dir.join("centroids.fvecs");
    vio::write_fvecs(&fvecs, &ivf.centroids).map_err(io_err(&fvecs))?;

    let p = provenance.params;
    let arrays: serde_json::Map<String, Value> = entries.iter().map(|e| (e.name.clone(), e.to_json())).collect();
    let manifest = json!({
        "format": "onebit-index",
        "version": FORMAT_VERSION,
        "byte_order": "little",
        "header_bytes": HEADER_BYTES,
        "checksum": "xxh64 of the values (seed 0), hex",
        "n": ivf.list_of.len(),
        "total_codes": ivf.ids.len(),
        "dim": ivf.dim,
        "nlist": ivf.nlist,
        // Infinite slack (unconstrained) has no JSON number: stored as null.
        "slack": if p.slack.is_finite() { json!(p.slack) } else { Value::Null },
        "seed": p.seed,
        "train": {"sample_per_list": p.train_sample_per_list, "max_train": p.max_train, "iters": p.iters},
        "encoder": encoder,
        "rotation_seed": params.rotation_seed,
        "code_bytes": codes.code_bytes,
        "block_codes": kernel::BLOCK,
        "tier2": match params.tier2 {
            Some(kind) => json!({"kind": tier2_kind_name(kind), "bits": params.tier2_bits, "record_bytes": codes.tier2_bytes}),
            None => Value::Null,
        },
        "replication": ivf.replication.as_ref().map_or(Value::Null, replication_json),
        "fingerprint": format!("{:016x}", ivf.fingerprint),
        "build": stats_json(&ivf.stats),
        "build_env": provenance.extra,
        "git": provenance.git,
        "source": match &provenance.source {
            Some(s) => json!({"path": s.path, "bytes": s.bytes, "mtime_unix": s.mtime_unix}),
            None => Value::Null,
        },
        "arrays": arrays,
        "extras": ["centroids.fvecs"],
    });
    let text = serde_json::to_string_pretty(&manifest).expect("a manifest of plain values serialises") + "\n";
    let tmp = dir.join(format!("{MANIFEST}.tmp"));
    {
        let mut f = File::create(&tmp).map_err(io_err(&tmp))?;
        f.write_all(text.as_bytes()).map_err(io_err(&tmp))?;
        f.sync_all().map_err(io_err(&tmp))?;
    }
    std::fs::rename(&tmp, &manifest_path).map_err(io_err(&manifest_path))?;

    let mut files: Vec<(String, u64)> = entries
        .iter()
        .map(|e| (e.file.clone(), HEADER_BYTES as u64 + e.count * e.dtype.size() as u64))
        .collect();
    for extra in ["centroids.fvecs", MANIFEST] {
        let path = dir.join(extra);
        files.push((extra.to_string(), std::fs::metadata(&path).map_err(io_err(&path))?.len()));
    }
    Ok(Saved { bytes: files.iter().map(|f| f.1).sum(), files, elapsed: t.elapsed() })
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

/// How much of the index [`load`] reads before returning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verify {
    /// Manifest, headers, file sizes, list offsets — and then every
    /// checksum and the consistency of the partition. Reads every byte of
    /// the index once (which also warms the page cache).
    #[default]
    Full,
    /// Manifest, headers, file sizes and list offsets only. Nothing of the
    /// mapped arrays is read: the load costs milliseconds whatever the index
    /// size, and a damaged array shows up as wrong results or a panic (never
    /// as undefined behaviour: every access is bounds-checked).
    Shape,
}

/// Options of [`load`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    /// How much to check before returning.
    pub verify: Verify,
}

/// A loaded index and what loading it involved.
pub struct Loaded {
    /// Ready for [`crate::search::Searcher::of`]. Its per-vector arrays are
    /// views of the mapped files; `vecs` is `None`.
    pub ivf: Ivf,
    /// The manifest as written (parameters, provenance, build statistics).
    pub manifest: Value,
    /// Bytes of the files that are memory-mapped.
    pub mapped_bytes: u64,
    /// Bytes of the files that were decoded into owned memory.
    pub copied_bytes: u64,
    /// Wall time of the load.
    pub elapsed: Duration,
}

/// Field `key` of the manifest as an unsigned integer that fits `usize`.
fn field(manifest: &Value, key: &str) -> Result<usize, IndexError> {
    manifest[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| IndexError::Manifest(format!("missing or non-integer field '{key}'")))
}

fn hex_field(v: &Value, what: &str) -> Result<u64, IndexError> {
    v.as_str()
        .filter(|s| s.len() == 16)
        .and_then(|s| u64::from_str_radix(s, 16).ok())
        .ok_or_else(|| IndexError::Manifest(format!("'{what}' must be 16 hex digits")))
}

/// The manifest's entry for array `name`, checked against the type and the
/// element count the declared shape requires.
fn entry(manifest: &Value, name: &str, dtype: Dtype, count: Option<usize>) -> Result<Entry, IndexError> {
    let e = &manifest["arrays"][name];
    if !e.is_object() {
        return Err(IndexError::Manifest(format!("no entry for array '{name}'")));
    }
    let file = e["file"]
        .as_str()
        // A plain file name: the manifest must not point outside its directory.
        .filter(|f| !f.is_empty() && !f.contains(['/', '\\']) && *f != "." && *f != "..")
        .ok_or_else(|| IndexError::Manifest(format!("array '{name}': 'file' must be a plain file name")))?
        .to_string();
    let found = Entry {
        name: name.to_string(),
        dtype: Dtype::ALL
            .into_iter()
            .find(|d| Some(d.name()) == e["dtype"].as_str())
            .ok_or_else(|| IndexError::Manifest(format!("array '{name}': unknown dtype")))?,
        count: e["count"].as_u64().ok_or_else(|| IndexError::Manifest(format!("array '{name}': missing count")))?,
        checksum: hex_field(&e["xxh64"], &format!("arrays.{name}.xxh64"))?,
        file,
    };
    let mismatch = |what: &str, manifest: String, required: String| IndexError::Mismatch {
        file: found.file.clone(),
        what: what.to_string(),
        manifest,
        found: required,
    };
    if found.dtype != dtype {
        return Err(mismatch("element type required by the format", found.dtype.name().into(), dtype.name().into()));
    }
    if count.is_some_and(|count| found.count != count as u64) {
        let required = count.unwrap_or(0).to_string();
        return Err(mismatch("element count implied by the index shape", found.count.to_string(), required));
    }
    Ok(found)
}

/// Check a file's size and header against its manifest entry. `bytes` is
/// the start of the file (at least the header, if the file has one).
fn check_header(e: &Entry, file_len: u64, bytes: &[u8]) -> Result<(), IndexError> {
    // u128: a hostile count cannot overflow the size computation.
    let expected = HEADER_BYTES as u128 + e.count as u128 * e.dtype.size() as u128;
    if file_len as u128 != expected {
        return Err(IndexError::Size { file: e.file.clone(), expected: expected.min(u64::MAX as u128) as u64, found: file_len });
    }
    let h = Header::parse(bytes, &e.file)?;
    let mismatch = |what: &str, manifest: String, found: String| IndexError::Mismatch {
        file: e.file.clone(),
        what: what.to_string(),
        manifest,
        found,
    };
    if h.name != e.name {
        return Err(mismatch("array name in the header", e.name.clone(), h.name));
    }
    if h.dtype != e.dtype {
        return Err(mismatch("element type in the header", e.dtype.name().into(), h.dtype.name().into()));
    }
    if h.count != e.count {
        return Err(mismatch("element count in the header", e.count.to_string(), h.count.to_string()));
    }
    if h.checksum != e.checksum {
        return Err(mismatch("checksum in the header", format!("{:016x}", e.checksum), format!("{:016x}", h.checksum)));
    }
    Ok(())
}

fn check_sum(e: &Entry, values: &[u8]) -> Result<(), IndexError> {
    let found = xxh64(values, 0);
    if found != e.checksum {
        return Err(IndexError::Checksum { file: e.file.clone(), expected: e.checksum, found });
    }
    Ok(())
}

/// Read a small array fully and decode it. Always checksummed: it is small,
/// and it is about to be trusted as offsets and routing vectors.
fn read_small<T, const W: usize>(dir: &Path, e: &Entry, decode: impl Fn([u8; W]) -> T) -> Result<Vec<T>, IndexError> {
    assert_eq!(W, e.dtype.size());
    let path = dir.join(&e.file);
    let file_len = std::fs::metadata(&path).map_err(io_err(&path))?.len();
    // Size first, so a manifest that lies about the count cannot make us
    // read (or allocate for) more than the file it names really holds.
    let expected = HEADER_BYTES as u128 + e.count as u128 * W as u128;
    if file_len as u128 != expected {
        return Err(IndexError::Size { file: e.file.clone(), expected: expected.min(u64::MAX as u128) as u64, found: file_len });
    }
    let bytes = std::fs::read(&path).map_err(io_err(&path))?;
    check_header(e, bytes.len() as u64, &bytes)?;
    let values = &bytes[HEADER_BYTES..];
    check_sum(e, values)?;
    Ok(values.chunks_exact(W).map(|c| decode(c.try_into().unwrap())).collect())
}

/// Map an array file read-only and check its size and header. The values
/// are not read.
fn map_array(dir: &Path, e: &Entry) -> Result<Mmap, IndexError> {
    let path = dir.join(&e.file);
    let file = File::open(&path).map_err(io_err(&path))?;
    let file_len = file.metadata().map_err(io_err(&path))?.len();
    if file_len < HEADER_BYTES as u64 {
        // Also keeps a zero-length file away from mmap, which rejects it.
        let expected = HEADER_BYTES as u64 + e.count.saturating_mul(e.dtype.size() as u64);
        return Err(IndexError::Size { file: e.file.clone(), expected, found: file_len });
    }
    // SAFETY: `Mmap::map` is unsafe because the bytes behind a `&[u8]` must
    // not change, and a mapped file can be changed or truncated by another
    // process. The mapping is read-only and private (`MAP_PRIVATE`), so
    // nothing in this process can write through it. For other processes we
    // rely on the format's write protocol: an array file is written once,
    // completely, before the manifest that names it exists, and is never
    // modified in place afterwards (`save` replaces the manifest first, and
    // a rebuild into the same directory while an index is loaded from it is
    // an operator error this code cannot prevent). The same argument, and
    // the same residual risk, as for `io::F16Matrix`.
    let map = unsafe { Mmap::map(&file) }.map_err(io_err(&path))?;
    check_header(e, map.len() as u64, &map)?;
    Ok(map)
}

fn as_buf<T: Pod>(map: Mmap, e: &Entry) -> Result<Buf<T>, IndexError> {
    assert_eq!(size_of::<T>(), e.dtype.size());
    // `check_header` has established `map.len() == 64 + count · size`, so
    // the count fits usize and the range is the rest of the file.
    Buf::map(map, HEADER_BYTES, e.count as usize).map_err(|source| IndexError::Map { file: e.file.clone(), source })
}

/// How a mapping is about to be read.
#[derive(Clone, Copy)]
enum Access {
    /// Front to back (the checksum pass): read ahead aggressively.
    Sequential,
    /// The OS default.
    Normal,
    /// A few scattered records per query: read-ahead would fetch pages
    /// nobody asked for.
    Random,
}

/// Tell the OS how a mapping will be read (`madvise`). Advice only: it
/// changes when pages are read, never what is read, and failure is ignored.
fn advise(map: &Mmap, access: Access) {
    #[cfg(unix)]
    let _ = map.advise(match access {
        Access::Sequential => memmap2::Advice::Sequential,
        Access::Normal => memmap2::Advice::Normal,
        Access::Random => memmap2::Advice::Random,
    });
    #[cfg(not(unix))]
    let _ = (map, access);
}

fn invalid(why: String) -> IndexError {
    IndexError::Invalid(why)
}

fn duration_field(v: &Value) -> Duration {
    Duration::try_from_secs_f64(v.as_f64().unwrap_or(0.0)).unwrap_or(Duration::ZERO)
}

/// Rebuild [`BuildStats`] from the manifest. List sizes come from the
/// offsets (authoritative); the rest is what the build recorded, zero when a
/// field is absent.
fn stats_from(manifest: &Value, n: usize, offsets: &[usize]) -> BuildStats {
    let b = &manifest["build"];
    BuildStats {
        capacity: b["capacity"].as_u64().unwrap_or(0) as usize,
        pct_not_top1: b["pct_not_top1"].as_f64().unwrap_or(0.0),
        pct_beyond_top_m: b["pct_beyond_top_m"].as_f64().unwrap_or(0.0),
        objective: b["objective"].as_array().into_iter().flatten().filter_map(|v| v.as_f64()).map(|v| v as f32).collect(),
        final_objective: b["final_objective"].as_f64().unwrap_or(0.0) as f32,
        train_time: duration_field(&b["train_secs"]),
        score_time: duration_field(&b["score_secs"]),
        assign_time: duration_field(&b["assign_secs"]),
        fallback_time: duration_field(&b["fallback_secs"]),
        pack_time: duration_field(&b["pack_secs"]),
        encode_time: duration_field(&b["encode_secs"]),
        // Sizes and copies from the lists themselves.
        ..BuildStats::of_lists(n, offsets)
    }
}

/// Load the index in directory `dir`. See the module header for what is
/// checked at each [`Verify`] level.
pub fn load(dir: impl AsRef<Path>, opts: &LoadOptions) -> Result<Loaded, IndexError> {
    let t = Instant::now();
    let dir = dir.as_ref();

    // ---- 1. Manifest: format, shape, parameters. --------------------------
    let manifest_path = dir.join(MANIFEST);
    let text = std::fs::read(&manifest_path).map_err(io_err(&manifest_path))?;
    let manifest: Value = serde_json::from_slice(&text).map_err(|e| IndexError::Manifest(e.to_string()))?;
    if manifest["format"].as_str() != Some("onebit-index") {
        return Err(IndexError::Manifest("not a onebit index manifest ('format' is not \"onebit-index\")".into()));
    }
    let version = manifest["version"].as_u64().ok_or_else(|| IndexError::Manifest("missing 'version'".into()))?;
    if !(MIN_FORMAT_VERSION as u64..=FORMAT_VERSION as u64).contains(&version) {
        return Err(IndexError::Version { found: version });
    }
    if manifest["byte_order"].as_str() != Some("little") {
        return Err(IndexError::Manifest("'byte_order' must be \"little\"".into()));
    }
    let (n, total, dim, nlist) =
        (field(&manifest, "n")?, field(&manifest, "total_codes")?, field(&manifest, "dim")?, field(&manifest, "nlist")?);
    let bad = |why: String| Err(IndexError::Manifest(why));
    if nlist == 0 || n == 0 || n > u32::MAX as usize || nlist > u32::MAX as usize {
        return bad(format!("impossible shape: n = {n}, nlist = {nlist}"));
    }
    // Version 1 has exactly one code per vector. Version 2 (boundary
    // replication) stores up to MAX_LISTS codes per vector, and says so in
    // its `replication` object.
    if total < n || total > n.saturating_mul(MAX_LISTS) {
        return bad(format!("total_codes ({total}) must be between n ({n}) and {MAX_LISTS} x n"));
    }
    if version == 1 && total != n {
        return bad(format!("total_codes ({total}) must equal n ({n}) in format version 1"));
    }
    let replication = if version == 1 { None } else { replication_from(&manifest["replication"], total - n)? };
    let encoder_name =
        manifest["encoder"].as_str().ok_or_else(|| IndexError::Manifest("missing 'encoder'".into()))?;
    let Some(encoder) = Encoder::from_name(encoder_name) else {
        return bad(format!("unknown encoder '{encoder_name}'"));
    };
    if let Err(why) = encoder.validate(dim) {
        return bad(format!("encoder '{encoder_name}' cannot be used at dim {dim}: {why}"));
    }
    let code_bytes = quant::code_bytes(dim);
    if field(&manifest, "code_bytes")? != code_bytes || field(&manifest, "block_codes")? != kernel::BLOCK {
        return bad(format!("code_bytes / block_codes are not {code_bytes} / {} as dim {dim} requires", kernel::BLOCK));
    }
    let rotation_seed =
        manifest["rotation_seed"].as_u64().ok_or_else(|| IndexError::Manifest("missing 'rotation_seed'".into()))?;
    let tier2_spec: Option<(Tier2Kind, u8)> = match &manifest["tier2"] {
        Value::Null => None,
        t => {
            let kind = match t["kind"].as_str() {
                Some("direct") => Tier2Kind::Direct,
                Some("residual") => Tier2Kind::Residual,
                _ => return bad("tier2.kind must be \"direct\" or \"residual\"".into()),
            };
            let bits = t["bits"].as_u64().filter(|b| quant::TIER2_BITS.iter().any(|&w| w as u64 == *b));
            let Some(bits) = bits else {
                return bad(format!("tier2.bits must be one of {:?}", quant::TIER2_BITS));
            };
            Some((kind, bits as u8))
        }
    };
    let tier2_bits = tier2_spec.map_or(CodeParams::default().tier2_bits, |(_, bits)| bits);
    let tier2_bytes = quant::tier2_record_bytes(dim, tier2_bits);
    let recorded = manifest["tier2"]["record_bytes"].as_u64();
    if recorded.is_some_and(|r| r != tier2_bytes as u64) {
        return bad(format!("tier2.record_bytes does not match: {tier2_bits} bits at dim {dim} is {tier2_bytes} bytes"));
    }
    let fingerprint = hex_field(&manifest["fingerprint"], "fingerprint")?;
    // Products of manifest numbers, checked: a hostile shape must fail here,
    // not wrap around and pass a size comparison.
    let checked = |a: usize, b: usize, what: &str| {
        a.checked_mul(b).ok_or_else(|| IndexError::Manifest(format!("{what} overflows")))
    };
    let routing_count = checked(nlist, dim, "nlist x dim")?;

    // ---- 2. The small arrays: read, checksum, decode. ----------------------
    let offsets_entry = entry(&manifest, "offsets", Dtype::U64, Some(nlist + 1))?;
    let offsets_u64: Vec<u64> = read_small(dir, &offsets_entry, u64::from_le_bytes)?;
    if offsets_u64[0] != 0 || offsets_u64[nlist] != total as u64 || offsets_u64.windows(2).any(|w| w[0] > w[1]) {
        return Err(invalid(format!(
            "offsets must start at 0, never decrease and end at {total} (they start at {} and end at {})",
            offsets_u64[0], offsets_u64[nlist]
        )));
    }
    // Non-decreasing and ending at `total` (a usize): every offset fits.
    let offsets: Vec<usize> = offsets_u64.iter().map(|&o| o as usize).collect();
    let centroids: Vec<f32> =
        read_small(dir, &entry(&manifest, "centroids", Dtype::F32, Some(routing_count))?, f32::from_le_bytes)?;
    let anchors: Vec<f32> =
        read_small(dir, &entry(&manifest, "anchors", Dtype::F32, Some(routing_count))?, f32::from_le_bytes)?;
    let global_mean: Vec<f32> = if encoder.reference == Reference::GlobalMean {
        read_small(dir, &entry(&manifest, "global_mean", Dtype::F32, Some(dim))?, f32::from_le_bytes)?
    } else {
        Vec::new()
    };
    // "NaN never enters" (crate::kernel): a non-finite routing vector would
    // put NaN into every score of a list.
    for (name, values) in [("centroids", &centroids), ("anchors", &anchors), ("global_mean", &global_mean)] {
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(invalid(format!("{name} holds a non-finite value at index {i}")));
        }
    }

    // ---- 3. The per-vector arrays: map, check size and header. -------------
    let mut block_offsets = Vec::with_capacity(nlist + 1);
    block_offsets.push(0usize);
    for list in 0..nlist {
        block_offsets.push(block_offsets[list] + kernel::blocks_for(offsets[list + 1] - offsets[list]));
    }
    let tier1_count = checked(block_offsets[nlist], kernel::BLOCK * code_bytes, "tier-1 size")?;
    let ids_entry = entry(&manifest, "ids", Dtype::U32, Some(total))?;
    let tier1_entry = entry(&manifest, "tier1", Dtype::U8, Some(tier1_count))?;
    let alpha_entry = entry(&manifest, "alpha", Dtype::F16, Some(total))?;
    let list_of_entry = entry(&manifest, "list_of", Dtype::U32, Some(n))?;
    let tier2_entry = match tier2_spec {
        Some(_) => Some(entry(&manifest, "tier2", Dtype::U8, Some(checked(n, tier2_bytes, "tier-2 size")?))?),
        None => None,
    };
    let mut mapped: Vec<(&Entry, Mmap)> = Vec::new();
    for e in [Some(&ids_entry), Some(&tier1_entry), Some(&alpha_entry), Some(&list_of_entry), tier2_entry.as_ref()]
        .into_iter()
        .flatten()
    {
        mapped.push((e, map_array(dir, e)?));
    }
    let mapped_bytes: u64 = mapped.iter().map(|(_, m)| m.len() as u64).sum();
    let copied_bytes = (HEADER_BYTES * 3 + offsets.len() * 8 + (centroids.len() + anchors.len()) * 4) as u64
        + if global_mean.is_empty() { 0 } else { (HEADER_BYTES + global_mean.len() * 4) as u64 };

    // ---- 4. Checksums (full verification): one pass per file, in parallel.
    if opts.verify == Verify::Full {
        mapped.par_iter().try_for_each(|(e, map)| {
            advise(map, Access::Sequential);
            let result = check_sum(e, &map[HEADER_BYTES..]);
            advise(map, Access::Normal);
            result
        })?;
    }

    // ---- 5. Typed views. ---------------------------------------------------
    let mut maps = mapped.into_iter().map(|(_, m)| m);
    let mut next = || maps.next().expect("one mapping per entry");
    let ids: Buf<u32> = as_buf(next(), &ids_entry)?;
    let tier1: Buf<u8> = as_buf(next(), &tier1_entry)?;
    let scale: Buf<f16> = as_buf(next(), &alpha_entry)?;
    let list_of_map = next();
    // Read by id for a few hundred rerank candidates per query: random
    // access, so read-ahead would only fetch pages nobody asked for.
    advise(&list_of_map, Access::Random);
    let list_of: Buf<u32> = as_buf(list_of_map, &list_of_entry)?;
    let tier2: Buf<u8> = match &tier2_entry {
        Some(e) => {
            let map = next();
            advise(&map, Access::Random);
            as_buf(map, e)?
        }
        None => Buf::default(),
    };

    // ---- 6. Consistency of the partition (full verification). --------------
    if opts.verify == Verify::Full {
        // Every id in range; present exactly once in its home list
        // (`list_of`), and at most once more, as a copy in another list.
        // Two bitmaps: "home seen" and "copy seen".
        let mut home_seen = vec![0u64; n.div_ceil(64)];
        let mut copy_seen = vec![0u64; n.div_ceil(64)];
        let mut copies = 0usize;
        for list in 0..nlist {
            for &id in &ids[offsets[list]..offsets[list + 1]] {
                let i = id as usize;
                if i >= n {
                    return Err(invalid(format!("list {list} holds id {id}, but the index has only {n} vectors")));
                }
                let is_home = list_of[i] as usize == list;
                let seen = if is_home { &mut home_seen } else { &mut copy_seen };
                if seen[i / 64] >> (i % 64) & 1 == 1 {
                    return Err(invalid(if is_home {
                        format!("id {id} is stored twice in its home list {list}")
                    } else {
                        format!("id {id} has more than one copy outside its home list {}", list_of[i])
                    }));
                }
                seen[i / 64] |= 1 << (i % 64);
                if !is_home {
                    if replication.is_none() {
                        return Err(invalid(format!("id {id} is in list {list}, but list_of says {}", list_of[i])));
                    }
                    copies += 1;
                }
            }
        }
        // `total − copies` distinct home entries below n must be all n ids.
        if total - copies != n {
            return Err(invalid(format!("{} vectors are missing from their home lists", n - (total - copies).min(n))));
        }
        if let Some(j) = scale.iter().position(|a| !a.is_finite()) {
            return Err(invalid(format!("the tier-1 scale at list position {j} is not finite")));
        }
        let found = partition_fingerprint(nlist, &offsets, &ids);
        if found != fingerprint {
            return Err(invalid(format!(
                "the partition's fingerprint is {found:016x}, but the manifest records {fingerprint:016x}"
            )));
        }
    }

    // ---- 7. Assemble. The scan kernel and the tier-2 scorer are chosen for
    // this CPU, exactly as `Codes::encode` chooses them at build time.
    let tier1_scan = if encoder.query == QueryMode::Float && dim <= kernel::MAX_DIM {
        Tier1Scan::Kernel(Kernel::detect())
    } else {
        Tier1Scan::Estimator
    };
    let codes = Codes {
        params: CodeParams { encoder, tier2: tier2_spec.map(|(kind, _)| kind), tier2_bits, rotation_seed },
        dim,
        code_bytes,
        tier1,
        block_offsets,
        tier1_scan,
        scale,
        global_mean,
        rotation: encoder.rotate.then(|| Rotation::new(dim, rotation_seed)),
        tier2_bytes,
        tier2,
        tier2_scorer: Tier2Scorer::detect(),
        partition: fingerprint,
    };
    let stats = stats_from(&manifest, n, &offsets);
    let ivf = Ivf {
        dim,
        nlist,
        offsets,
        ids,
        list_of,
        vecs: None,
        centroids: Matrix::new(dim, centroids),
        anchors: Matrix::new(dim, anchors),
        codes: Some(codes),
        fingerprint,
        replication,
        stats,
    };
    Ok(Loaded { ivf, manifest, mapped_bytes, copied_bytes, elapsed: t.elapsed() })
}

/// Short git SHA of the working tree, `-dirty` appended when tracked files
/// have uncommitted edits, or "unknown" outside a checkout. Recorded in the
/// manifest so an index can be traced to the code that built it.
pub fn git_sha() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match run(&["rev-parse", "--short", "HEAD"]) {
        Some(sha) if !sha.is_empty() => {
            let dirty = run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty { format!("{sha}-dirty") } else { sha }
        }
        _ => "unknown".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;
    use crate::io::testutil::TempDir;
    use crate::ivf::SplitMix64;
    use crate::search::{Rerank, Scratch, SearchParams, Searcher};
    use crate::topk::Hit;

    const DIM: usize = 64;

    /// `n` unit vectors around 10 cluster centres.
    fn clustered(n: usize, seed: u64) -> Matrix {
        let mut rng = SplitMix64::new(seed);
        let unit = |mut v: Vec<f32>| {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        };
        let mut random = |scale: f32| -> Vec<f32> { (0..DIM).map(|_| scale * rng.next_f32_signed()).collect() };
        let centres: Vec<Vec<f32>> = (0..10).map(|_| unit(random(1.0))).collect();
        let mut data = Vec::with_capacity(n * DIM);
        for i in 0..n {
            let noise = random(0.15);
            data.extend(unit(centres[i % 10].iter().zip(&noise).map(|(c, e)| c + e).collect()));
        }
        Matrix::new(DIM, data)
    }

    fn params(code: CodeParams) -> IvfParams {
        IvfParams { seed: 5, store_rows: false, codes: Some(code), ..IvfParams::new(12, 1.2) }
    }

    fn six_bit() -> CodeParams {
        CodeParams { tier2_bits: 6, ..CodeParams::default() }
    }

    fn build(code: CodeParams) -> (Matrix, Ivf, IvfParams) {
        let base = clustered(1500, 1);
        let p = params(code);
        let ivf = Ivf::build(&base, &p).unwrap();
        (base, ivf, p)
    }

    fn save_to(dir: &Path, ivf: &Ivf, p: &IvfParams) -> Saved {
        let provenance = Provenance { params: p, source: None, git: "test".into(), extra: json!({"peak_rss_bytes": 1}) };
        save(ivf, dir, &provenance).unwrap()
    }

    /// A saved default index in a fresh directory.
    fn saved(tag: &str) -> (TempDir, PathBuf, Ivf) {
        let tmp = TempDir::new(tag);
        let dir = tmp.join("index");
        let (_, ivf, p) = build(six_bit());
        save_to(&dir, &ivf, &p);
        (tmp, dir, ivf)
    }

    fn full() -> LoadOptions {
        LoadOptions { verify: Verify::Full }
    }

    fn shape_only() -> LoadOptions {
        LoadOptions { verify: Verify::Shape }
    }

    fn bits(hits: &[Hit]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
    }

    fn load_err(dir: &Path, opts: &LoadOptions) -> IndexError {
        load(dir, opts).err().expect("this index must be refused")
    }

    /// Rewrite the manifest through `edit`.
    fn edit_manifest(dir: &Path, edit: impl FnOnce(&mut Value)) {
        let path = dir.join(MANIFEST);
        let mut m: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        edit(&mut m);
        std::fs::write(&path, serde_json::to_string_pretty(&m).unwrap()).unwrap();
    }

    /// Replace an array's values with `values`, writing a *valid* header and
    /// fixing the manifest's checksum: damage that only the semantic checks
    /// can see.
    fn replace_array(dir: &Path, name: &str, dtype: Dtype, values: &[u8]) {
        let e = write_array(dir, name, dtype, values).unwrap();
        edit_manifest(dir, |m| m["arrays"][name] = e.to_json());
    }

    #[test]
    fn xxh64_matches_the_reference_vectors() {
        // From the xxHash specification / reference implementation.
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        assert_eq!(xxh64(b"Nobody inspects the spammish repetition", 0), 0xFBCE_A83C_8A37_8BF1);
        // Every tail length around the 32-byte stripe, against values from
        // the reference implementation (Python `xxhash.xxh64`).
        let data: Vec<u8> = (0..100u32).map(|i| (i * 7 + 3) as u8).collect();
        for (len, want) in XXH64_PREFIXES {
            assert_eq!(xxh64(&data[..len], 0), want, "prefix of {len} bytes");
        }
        assert_ne!(xxh64(b"abc", 0), xxh64(b"abc", 1));
    }

    /// `(len, xxh64(bytes((i*7+3) & 255 for i in range(len))))`.
    const XXH64_PREFIXES: [(usize, u64); 8] = [
        (7, 0x9A7B_1499_59CE_60D8),
        (8, 0xDAB9_9D95_C6F9_0092),
        (31, 0xA2AA_5F33_CC4A_6119),
        (32, 0x23C3_C17E_F790_FD97),
        (33, 0x50A7_CFC7_BA58_8784),
        (47, 0xA7C5_465C_C5AD_205E),
        (64, 0x0EB6_4B3E_F6EE_B01F),
        (100, 0xA61F_8D4C_170F_E531),
    ];

    #[test]
    fn header_round_trips_and_rejects_garbage() {
        let h = Header { dtype: Dtype::F16, count: 12345, checksum: 0xDEAD_BEEF_0123_4567, name: "alpha".into() };
        let bytes = h.encode();
        assert_eq!(bytes.len(), HEADER_BYTES);
        assert_eq!(Header::parse(&bytes, "f").unwrap(), h);
        assert!(matches!(Header::parse(&bytes[..63], "f"), Err(IndexError::Header { .. })));
        let mut bad = bytes;
        bad[0] = b'X';
        assert!(matches!(Header::parse(&bad, "f"), Err(IndexError::Header { .. })));
        let mut bad = bytes;
        bad[8] = 9; // version
        assert!(matches!(Header::parse(&bad, "f"), Err(IndexError::Version { found: 9 })));
        let mut bad = bytes;
        bad[12] = 77; // dtype tag
        assert!(matches!(Header::parse(&bad, "f"), Err(IndexError::Header { .. })));
        let mut bad = bytes;
        bad[32] = 4; // element size of an f16
        assert!(matches!(Header::parse(&bad, "f"), Err(IndexError::Header { .. })));
    }

    #[test]
    fn round_trip_gives_identical_arrays_fingerprint_and_results() {
        let tmp = TempDir::new("index-roundtrip");
        let dir = tmp.join("index");
        let (base, built, p) = build(six_bit());
        let queries = clustered(40, 2);
        let wrote = save_to(&dir, &built, &p);
        assert_eq!(wrote.bytes, wrote.files.iter().map(|f| f.1).sum::<u64>());
        for (file, bytes) in &wrote.files {
            assert_eq!(std::fs::metadata(dir.join(file)).unwrap().len(), *bytes, "{file}");
        }

        for opts in [full(), shape_only()] {
            let loaded = load(&dir, &opts).unwrap();
            let ivf = &loaded.ivf;
            let (a, b) = (built.codes.as_ref().unwrap(), ivf.codes.as_ref().unwrap());
            // Same partition, same codes, byte for byte.
            assert_eq!(ivf.fingerprint, built.fingerprint);
            assert_eq!((ivf.dim, ivf.nlist), (built.dim, built.nlist));
            assert_eq!(ivf.offsets, built.offsets);
            assert_eq!(ivf.ids, built.ids);
            assert_eq!(ivf.list_of, built.list_of);
            assert_eq!(ivf.centroids.data, built.centroids.data);
            assert_eq!(ivf.anchors.data, built.anchors.data);
            assert_eq!(b.tier1, a.tier1);
            assert_eq!(b.scale, a.scale);
            assert_eq!(b.tier2, a.tier2);
            assert_eq!(b.block_offsets, a.block_offsets);
            assert_eq!((b.params, b.partition, b.tier2_bytes), (a.params, a.partition, a.tier2_bytes));
            // The per-vector arrays are views of the files, not copies.
            assert!(ivf.ids.is_mapped() && ivf.list_of.is_mapped());
            assert!(b.tier1.is_mapped() && b.scale.is_mapped() && b.tier2.is_mapped());
            assert!(ivf.vecs.is_none());
            assert!(loaded.mapped_bytes > loaded.copied_bytes);
            // Statistics that depend on the partition are recomputed; the
            // recorded ones survive.
            assert_eq!((ivf.stats.n, ivf.stats.max_list, ivf.stats.min_list), (1500, built.stats.max_list, built.stats.min_list));
            assert_eq!(ivf.stats.capacity, built.stats.capacity);
            assert_eq!(ivf.stats.pct_not_top1, built.stats.pct_not_top1);

            // Same answers, bit for bit, through the allocation-free path.
            let (want, got) = (Searcher::of(&built), Searcher::of(ivf));
            let (mut s_want, mut s_got) = (Scratch::new(&want), Scratch::new(&got));
            let exact = Rerank::Exact(&base);
            for params in [
                SearchParams::new(Budget::Fixed(3), 200, 50),
                SearchParams::new(Budget::Fixed(12), 1500, 10),
                SearchParams::new(Budget::Epsilon { eps: 0.05, p_min: 1, p_cap: 8 }, 100, 20),
                SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(4), 80, 30) },
                SearchParams { rerank: exact, ..SearchParams::new(Budget::Fixed(4), 80, 30) },
            ] {
                for qi in 0..queries.len() {
                    let q = queries.row(qi);
                    let w = bits(want.search(q, &params, &mut s_want));
                    assert_eq!(bits(got.search(q, &params, &mut s_got)), w, "query {qi}");
                    assert_eq!(
                        (s_got.stats.codes_scanned, s_got.stats.lists_probed, s_got.stats.candidates),
                        (s_want.stats.codes_scanned, s_want.stats.lists_probed, s_want.stats.candidates)
                    );
                }
            }
        }
    }

    #[test]
    fn manifest_records_parameters_and_provenance() {
        let tmp = TempDir::new("index-manifest");
        let dir = tmp.join("index");
        let (_, ivf, p) = build(six_bit());
        let src_path = tmp.join("source.f16");
        std::fs::write(&src_path, [0u8; 128]).unwrap();
        let source = Source::of(&src_path).unwrap();
        assert_eq!(source.bytes, 128);
        let provenance =
            Provenance { params: &p, source: Some(source.clone()), git: "abc1234".into(), extra: json!({"peak_rss_bytes": 42}) };
        save(&ivf, &dir, &provenance).unwrap();
        let m = load(&dir, &full()).unwrap().manifest;
        assert_eq!(m["format"], "onebit-index");
        assert_eq!(m["version"], FORMAT_VERSION);
        assert_eq!((m["n"].as_u64(), m["dim"].as_u64(), m["nlist"].as_u64()), (Some(1500), Some(64), Some(12)));
        assert_eq!((m["slack"].as_f64(), m["seed"].as_u64()), (Some(1.2), Some(5)));
        assert_eq!(m["encoder"], "residual");
        assert_eq!(m["tier2"], json!({"kind": "residual", "bits": 6, "record_bytes": 52}));
        assert_eq!(m["fingerprint"], format!("{:016x}", ivf.fingerprint));
        assert_eq!(m["git"], "abc1234");
        assert_eq!(m["build_env"]["peak_rss_bytes"], 42);
        assert_eq!(m["source"]["bytes"], 128);
        assert_eq!(m["source"]["path"], source.path);
        assert_eq!(m["build"]["capacity"], ivf.stats.capacity);
        // One entry per array, each with the count the shape implies.
        assert_eq!(m["arrays"]["ids"]["count"], 1500);
        assert_eq!(m["arrays"]["offsets"]["count"], 13);
        assert_eq!(m["arrays"]["tier2"]["count"], 1500 * 52);
        assert_eq!(m["arrays"]["tier2"]["bytes"], 64 + 1500 * 52);
        // The convenience centroid dump is plain fvecs.
        let fvecs = vio::read_fvecs(dir.join("centroids.fvecs")).unwrap();
        assert_eq!(fvecs.data, ivf.centroids.data);
        // Infinite slack is stored as null and still loads.
        let free = IvfParams { slack: f64::INFINITY, ..p.clone() };
        let ivf = Ivf::build(&clustered(1500, 1), &free).unwrap();
        save_to(&dir, &ivf, &free);
        assert_eq!(load(&dir, &full()).unwrap().manifest["slack"], Value::Null);
    }

    #[test]
    fn every_stored_variant_round_trips() {
        let queries = clustered(15, 3);
        let variants = [
            ("global", Some(Tier2Kind::Direct), 4u8),
            ("rabitq", Some(Tier2Kind::Residual), 8),
            ("raw", Some(Tier2Kind::Direct), 5),
            ("hamming", Some(Tier2Kind::Residual), 4),
            ("residual", None, 4),
        ];
        for (name, tier2, bits) in variants {
            let tmp = TempDir::new(&format!("index-variant-{name}"));
            let dir = tmp.join("index");
            let code = CodeParams { tier2, tier2_bits: bits, rotation_seed: 9, ..CodeParams::new(Encoder::from_name(name).unwrap()) };
            let (_, built, p) = build(code);
            save_to(&dir, &built, &p);
            let loaded = load(&dir, &full()).unwrap().ivf;
            let (a, b) = (built.codes.as_ref().unwrap(), loaded.codes.as_ref().unwrap());
            assert_eq!(b.params, a.params, "{name}");
            assert_eq!(b.global_mean, a.global_mean, "{name}");
            assert_eq!(b.rotation.is_some(), a.rotation.is_some(), "{name}");
            assert_eq!(b.tier2.len(), a.tier2.len(), "{name}");
            let rerank = if tier2.is_some() { Rerank::Tier2 } else { Rerank::None };
            let params = SearchParams { rerank, ..SearchParams::new(Budget::Fixed(4), 120, 20) };
            let (want, got) = (Searcher::of(&built), Searcher::of(&loaded));
            let (mut s_want, mut s_got) = (Scratch::new(&want), Scratch::new(&got));
            for qi in 0..queries.len() {
                let w = bits_of(want.search(queries.row(qi), &params, &mut s_want));
                assert_eq!(bits_of(got.search(queries.row(qi), &params, &mut s_got)), w, "{name}, query {qi}");
            }
        }
        fn bits_of(hits: &[Hit]) -> Vec<(u32, u32)> {
            hits.iter().map(|h| (h.id, h.score.to_bits())).collect()
        }
    }

    #[test]
    fn saving_twice_replaces_the_index() {
        let (_tmp, dir, first) = saved("index-resave");
        let base = clustered(900, 7);
        let p = IvfParams { seed: 1, store_rows: false, codes: Some(CodeParams::default()), ..IvfParams::new(6, 1.5) };
        let second = Ivf::build(&base, &p).unwrap();
        save_to(&dir, &second, &p);
        let loaded = load(&dir, &full()).unwrap().ivf;
        assert_eq!(loaded.fingerprint, second.fingerprint);
        assert_ne!(loaded.fingerprint, first.fingerprint);
        assert_eq!(loaded.ids.len(), 900);
    }

    #[test]
    fn an_index_without_codes_or_a_manifest_is_refused() {
        let tmp = TempDir::new("index-nocodes");
        let base = clustered(300, 1);
        let p = IvfParams::new(4, 1.2);
        let ivf = Ivf::build(&base, &p).unwrap();
        let provenance = Provenance { params: &p, source: None, git: String::new(), extra: Value::Null };
        assert!(matches!(save(&ivf, tmp.join("index"), &provenance), Err(IndexError::Unsupported(_))));
        // An empty directory, and one that does not exist.
        std::fs::create_dir_all(tmp.join("empty")).unwrap();
        assert!(matches!(load_err(&tmp.join("empty"), &full()), IndexError::Io { .. }));
        assert!(matches!(load_err(&tmp.join("nowhere"), &full()), IndexError::Io { .. }));
    }

    #[test]
    fn an_interrupted_save_leaves_nothing_loadable() {
        // What a crash between the arrays and the manifest leaves behind:
        // complete arrays, the manifest still under its temporary name.
        let (_tmp, dir, _) = saved("index-interrupted");
        std::fs::rename(dir.join(MANIFEST), dir.join(format!("{MANIFEST}.tmp"))).unwrap();
        assert!(matches!(load_err(&dir, &full()), IndexError::Io { .. }));
    }

    #[test]
    fn a_truncated_file_is_refused_without_reading_it() {
        for name in ["tier2.u8", "ids.u32", "alpha.f16", "tier1.u8", "list_of.u32", "offsets.u64", "anchors.f32"] {
            let (_tmp, dir, _) = saved(&format!("index-trunc-{name}"));
            let path = dir.join(name);
            let bytes = std::fs::read(&path).unwrap();
            for keep in [bytes.len() - 1, bytes.len() - 4096.min(bytes.len() - 65), 64, 10, 0] {
                std::fs::write(&path, &bytes[..keep]).unwrap();
                // Caught at both levels: the size is part of the shape.
                for opts in [full(), shape_only()] {
                    match load_err(&dir, &opts) {
                        IndexError::Size { file, expected, found } => {
                            assert_eq!((file.as_str(), expected, found), (name, bytes.len() as u64, keep as u64));
                        }
                        other => panic!("{name} cut to {keep} bytes: expected a size error, got {other}"),
                    }
                }
            }
            // An appended byte is as wrong as a missing one.
            let mut longer = bytes.clone();
            longer.push(0);
            std::fs::write(&path, &longer).unwrap();
            assert!(matches!(load_err(&dir, &full()), IndexError::Size { .. }), "{name}");
            // Restored, it loads again.
            std::fs::write(&path, &bytes).unwrap();
            load(&dir, &full()).unwrap();
        }
    }

    #[test]
    fn a_flipped_byte_fails_the_checksum() {
        for name in ["tier2.u8", "ids.u32", "alpha.f16", "tier1.u8", "list_of.u32", "offsets.u64", "centroids.f32", "anchors.f32"] {
            let (_tmp, dir, _) = saved(&format!("index-flip-{name}"));
            let path = dir.join(name);
            let mut bytes = std::fs::read(&path).unwrap();
            // The last byte of the values, and one in the middle.
            for at in [bytes.len() - 1, HEADER_BYTES + (bytes.len() - HEADER_BYTES) / 2] {
                bytes[at] ^= 0x10;
                std::fs::write(&path, &bytes).unwrap();
                match load_err(&dir, &full()) {
                    IndexError::Checksum { file, expected, found } => {
                        assert_eq!(file, name);
                        assert_ne!(expected, found);
                    }
                    other => panic!("{name} byte {at}: expected a checksum error, got {other}"),
                }
                bytes[at] ^= 0x10;
            }
            std::fs::write(&path, &bytes).unwrap();
            load(&dir, &full()).unwrap();
        }
    }

    #[test]
    fn shape_only_loading_skips_the_checksums_of_mapped_arrays_only() {
        // Documented behaviour of `Verify::Shape`: damage inside a mapped
        // array is not looked for...
        let (_tmp, dir, _) = saved("index-shape-only");
        let path = dir.join("tier2.u8");
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(load(&dir, &shape_only()).is_ok());
        assert!(matches!(load_err(&dir, &full()), IndexError::Checksum { .. }));
        // ...but the small decoded arrays are always checksummed.
        let (_tmp, dir, _) = saved("index-shape-only-small");
        let path = dir.join("centroids.f32");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER_BYTES + 5] ^= 0x01;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(load_err(&dir, &shape_only()), IndexError::Checksum { .. }));
    }

    #[test]
    fn a_damaged_header_is_refused() {
        let (_tmp, dir, _) = saved("index-header");
        let path = dir.join("ids.u32");
        let good = std::fs::read(&path).unwrap();
        // (byte to change, what the loader should say)
        type Expected = fn(&IndexError) -> bool;
        let cases: [(usize, Expected); 5] = [
            (0, |e| matches!(e, IndexError::Header { .. })),                                    // magic
            (8, |e| matches!(e, IndexError::Version { .. })),                                   // version
            (16, |e| matches!(e, IndexError::Mismatch { what, .. } if what.contains("count"))), // count
            (24, |e| matches!(e, IndexError::Mismatch { what, .. } if what.contains("checksum"))),
            (40, |e| matches!(e, IndexError::Mismatch { what, .. } if what.contains("name"))),
        ];
        for (at, expected) in cases {
            let mut bytes = good.clone();
            bytes[at] ^= 0x01;
            std::fs::write(&path, &bytes).unwrap();
            for opts in [full(), shape_only()] {
                let err = load_err(&dir, &opts);
                assert!(expected(&err), "header byte {at}: {err}");
            }
        }
    }

    #[test]
    fn swapped_files_are_refused() {
        // `ids` and `list_of` have the same type and the same count, so only
        // the name in the header (and the checksum) tells them apart.
        let (_tmp, dir, _) = saved("index-swapped");
        let (a, b) = (dir.join("ids.u32"), dir.join("list_of.u32"));
        let (ids, list_of) = (std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        assert_eq!(ids.len(), list_of.len());
        std::fs::write(&a, &list_of).unwrap();
        std::fs::write(&b, &ids).unwrap();
        for opts in [full(), shape_only()] {
            assert!(matches!(load_err(&dir, &opts), IndexError::Mismatch { .. }));
        }
    }

    #[test]
    fn a_manifest_that_disagrees_with_the_arrays_is_refused() {
        type Edit = fn(&mut Value);
        let cases: [(&str, Edit); 14] = [
            ("more vectors than the arrays hold", |m| {
                m["n"] = json!(1501);
                m["total_codes"] = json!(1501);
            }),
            ("another dimension", |m| m["dim"] = json!(128)),
            ("a dimension sign codes cannot use", |m| m["dim"] = json!(60)),
            ("another list count", |m| m["nlist"] = json!(13)),
            ("another tier-2 width", |m| m["tier2"]["bits"] = json!(8)),
            ("a tier-2 width that does not exist", |m| m["tier2"]["bits"] = json!(7)),
            ("an array count", |m| m["arrays"]["alpha"]["count"] = json!(1499)),
            ("an array type", |m| m["arrays"]["alpha"]["dtype"] = json!("u32")),
            ("an array checksum", |m| m["arrays"]["tier1"]["xxh64"] = json!("0000000000000000")),
            ("a missing array", |m| {
                m["arrays"].as_object_mut().unwrap().remove("list_of");
            }),
            ("an unknown encoder", |m| m["encoder"] = json!("nope")),
            ("a newer format", |m| m["version"] = json!(3)),
            ("another format", |m| m["format"] = json!("something-else")),
            ("a path outside the directory", |m| m["arrays"]["ids"]["file"] = json!("../ids.u32")),
        ];
        for (what, edit) in cases {
            let (_tmp, dir, _) = saved("index-manifest-mismatch");
            edit_manifest(&dir, edit);
            for opts in [full(), shape_only()] {
                let err = load_err(&dir, &opts);
                assert!(
                    matches!(
                        err,
                        IndexError::Manifest(_)
                            | IndexError::Mismatch { .. }
                            | IndexError::Size { .. }
                            | IndexError::Version { .. }
                            // A larger n contradicts the offsets, which end at the real total.
                            | IndexError::Invalid(_)
                    ),
                    "{what}: {err}"
                );
            }
        }
        // Checked one by one above; here, that the untouched index still
        // loads and that a manifest that is not JSON is a manifest error.
        let (_tmp, dir, _) = saved("index-manifest-garbage");
        load(&dir, &full()).unwrap();
        std::fs::write(dir.join(MANIFEST), b"{ not json").unwrap();
        assert!(matches!(load_err(&dir, &full()), IndexError::Manifest(_)));
    }

    #[test]
    fn a_wrong_fingerprint_or_encoder_in_the_manifest_is_caught_by_full_verification() {
        let (_tmp, dir, _) = saved("index-fingerprint");
        edit_manifest(&dir, |m| m["fingerprint"] = json!("0123456789abcdef"));
        assert!(matches!(load_err(&dir, &full()), IndexError::Invalid(_)));
        edit_manifest(&dir, |m| m["fingerprint"] = json!("xyz"));
        assert!(matches!(load_err(&dir, &full()), IndexError::Manifest(_)));
    }

    #[test]
    fn intact_files_that_describe_no_valid_partition_are_refused() {
        let u32s = |v: &[u32]| le_bytes(v, u32::to_le_bytes);
        let u64s = |v: &[u64]| le_bytes(v, u64::to_le_bytes);

        // Offsets that decrease (same first and last value, so only the
        // monotonicity check can object). Caught at both levels.
        let (_tmp, dir, ivf) = saved("index-bad-offsets");
        let mut offsets: Vec<u64> = ivf.offsets.iter().map(|&o| o as u64).collect();
        offsets.swap(3, 4);
        assert_ne!(offsets[3], offsets[4], "the fixture's lists 3 and 4 must not both be empty");
        replace_array(&dir, "offsets", Dtype::U64, &u64s(&offsets));
        for opts in [full(), shape_only()] {
            assert!(matches!(load_err(&dir, &opts), IndexError::Invalid(_)));
        }

        // An id beyond n.
        let (_tmp, dir, ivf) = saved("index-bad-id");
        let mut ids = ivf.ids.to_vec();
        ids[17] = 1500;
        replace_array(&dir, "ids", Dtype::U32, &u32s(&ids));
        let err = load_err(&dir, &full());
        assert!(matches!(&err, IndexError::Invalid(why) if why.contains("1500")), "{err}");

        // An id stored twice (and so another one missing).
        let (_tmp, dir, ivf) = saved("index-dup-id");
        let mut ids = ivf.ids.to_vec();
        ids[1] = ids[0];
        replace_array(&dir, "ids", Dtype::U32, &u32s(&ids));
        let err = load_err(&dir, &full());
        assert!(matches!(&err, IndexError::Invalid(why) if why.contains("twice")), "{err}");

        // `list_of` that is not the inverse of the lists.
        let (_tmp, dir, ivf) = saved("index-bad-list-of");
        let mut list_of = ivf.list_of.to_vec();
        list_of[9] = (list_of[9] + 1) % 12;
        replace_array(&dir, "list_of", Dtype::U32, &u32s(&list_of));
        let err = load_err(&dir, &full());
        assert!(matches!(&err, IndexError::Invalid(why) if why.contains("list_of")), "{err}");

        // A list number beyond nlist, where the kernel would index anchors.
        let (_tmp, dir, ivf) = saved("index-list-out-of-range");
        let mut list_of = ivf.list_of.to_vec();
        list_of[9] = 12;
        replace_array(&dir, "list_of", Dtype::U32, &u32s(&list_of));
        assert!(matches!(load_err(&dir, &full()), IndexError::Invalid(_)));

        // A non-finite scale, and a non-finite centroid.
        let (_tmp, dir, ivf) = saved("index-nan-scale");
        let mut scale = ivf.codes.as_ref().unwrap().scale.to_vec();
        scale[3] = f16::NAN;
        replace_array(&dir, "alpha", Dtype::F16, &le_bytes(&scale, f16::to_le_bytes));
        assert!(matches!(load_err(&dir, &full()), IndexError::Invalid(_)));
        let (_tmp, dir, ivf) = saved("index-nan-centroid");
        let mut centroids = ivf.centroids.data.clone();
        centroids[100] = f32::INFINITY;
        replace_array(&dir, "centroids", Dtype::F32, &le_bytes(&centroids, f32::to_le_bytes));
        for opts in [full(), shape_only()] {
            assert!(matches!(load_err(&dir, &opts), IndexError::Invalid(_)));
        }
    }

    #[test]
    fn a_shape_only_load_of_a_damaged_index_cannot_read_out_of_bounds() {
        // `Verify::Shape` does not look inside the mapped arrays. Whatever
        // they hold, a query must end in a result or a clean panic, never in
        // an out-of-bounds read: ids and list numbers are only ever used as
        // bounds-checked indices.
        let (_tmp, dir, ivf) = saved("index-shape-oob");
        let mut ids = ivf.ids.to_vec();
        ids.iter_mut().step_by(3).for_each(|id| *id = u32::MAX - 1);
        replace_array(&dir, "ids", Dtype::U32, &le_bytes(&ids, u32::to_le_bytes));
        let loaded = load(&dir, &shape_only()).unwrap().ivf;
        let queries = clustered(4, 4);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let searcher = Searcher::of(&loaded);
            let mut scratch = Scratch::new(&searcher);
            for qi in 0..queries.len() {
                searcher.search(queries.row(qi), &SearchParams::new(Budget::Fixed(12), 300, 50), &mut scratch);
            }
        }));
        assert!(outcome.is_err(), "an id of 4 billion must be caught by a bounds check");
    }

    // --- T2: boundary replication, format version 2 --------------------------

    fn replicated_params(second: SecondList) -> IvfParams {
        IvfParams { replication: Some(Replication::new(0.15, second)), ..params(six_bit()) }
    }

    #[test]
    fn a_replicated_index_round_trips() {
        let base = clustered(1500, 1);
        let queries = clustered(40, 2);
        for second in [SecondList::Closest, SecondList::Soar { lambda: 1.0 }] {
            let tmp = TempDir::new("index-replicated");
            let dir = tmp.join("index");
            let p = replicated_params(second);
            let built = Ivf::build(&base, &p).unwrap();
            let copies = built.copies();
            assert!(copies > 0 && copies <= 225);
            save_to(&dir, &built, &p);

            // The manifest says what was done.
            let m: Value = serde_json::from_slice(&std::fs::read(dir.join(MANIFEST)).unwrap()).unwrap();
            assert_eq!((m["version"].as_u64(), m["n"].as_u64(), m["total_codes"].as_u64()), (Some(2), Some(1500), Some(1500 + copies as u64)));
            let r = &m["replication"];
            assert_eq!((r["max_lists"].as_u64(), r["beta"].as_f64(), r["budget"].as_u64(), r["copies"].as_u64()), (Some(2), Some(0.15), Some(225), Some(copies as u64)));
            assert_eq!(r["second_list"], second.name());
            assert_eq!(r["soar_lambda"].as_f64(), if second == SecondList::Closest { None } else { Some(1.0) });
            assert!(r["tau"].as_f64().is_some() && r["tau_requested"].is_null());
            assert_eq!((r["home_capacity"].as_u64(), r["capacity"].as_u64()), (Some(150), Some(173))); // 1.2·125, ceil(1.2·1.15·125)
            assert_eq!(m["build"]["capacity"], 173);
            assert_eq!(m["arrays"]["ids"]["count"], 1500 + copies);
            assert_eq!(m["arrays"]["alpha"]["count"], 1500 + copies);
            assert_eq!(m["arrays"]["list_of"]["count"], 1500);
            assert_eq!(m["arrays"]["tier2"]["count"], 1500 * 52);

            for opts in [full(), shape_only()] {
                let loaded = load(&dir, &opts).unwrap().ivf;
                let (a, b) = (built.codes.as_ref().unwrap(), loaded.codes.as_ref().unwrap());
                assert_eq!((loaded.n(), loaded.copies(), loaded.fingerprint), (1500, copies, built.fingerprint));
                assert_eq!((&loaded.offsets, &loaded.ids, &loaded.list_of), (&built.offsets, &built.ids, &built.list_of));
                assert_eq!((&b.tier1, &b.scale, &b.tier2, &b.block_offsets), (&a.tier1, &a.scale, &a.tier2, &a.block_offsets));
                // What replication did survives, except its timings (seconds
                // as f64 in JSON).
                let (want, got) = (built.replication.as_ref().unwrap(), loaded.replication.as_ref().unwrap());
                assert_eq!(got.params, want.params);
                assert_eq!(
                    (got.budget, got.copies, got.tau, got.skipped_full, got.not_closest, got.home_capacity, got.capacity),
                    (want.budget, want.copies, want.tau, want.skipped_full, want.not_closest, want.home_capacity, want.capacity)
                );
                assert!((got.mean_abs_cos - want.mean_abs_cos).abs() < 1e-12);
                assert_eq!((loaded.stats.copies, loaded.stats.capacity, loaded.stats.max_list), (copies, 173, built.stats.max_list));

                // Same answers, bit for bit; the dedup-correctness check
                // (everything probed, exact rerank = flat search) included.
                let (want, got) = (Searcher::of(&built), Searcher::of(&loaded));
                assert_eq!(got.widen(), want.widen());
                let (mut s_want, mut s_got) = (Scratch::new(&want), Scratch::new(&got));
                let exact = Rerank::Exact(&base);
                for params in [
                    SearchParams::new(Budget::Fixed(3), 200, 50),
                    SearchParams { rerank: exact, ..SearchParams::new(Budget::Fixed(12), 1500, 50) },
                    SearchParams { rerank: Rerank::None, ..SearchParams::new(Budget::Fixed(5), 100, 20) },
                ] {
                    for qi in 0..queries.len() {
                        let q = queries.row(qi);
                        let w = bits(want.search(q, &params, &mut s_want));
                        assert_eq!(bits(got.search(q, &params, &mut s_got)), w, "{second:?}, query {qi}");
                        assert_eq!(s_got.stats.duplicate_candidates, s_want.stats.duplicate_candidates);
                        if matches!(params.rerank, Rerank::Exact(_)) {
                            assert_eq!(w, bits(&crate::flat::search(&base, q, 50)));
                            assert_eq!(s_got.stats.duplicate_candidates as usize, copies);
                        }
                    }
                }
            }
        }
    }

    /// Rewrite a saved index as format version 1 would have written it: the
    /// manifest without `replication` and with `version` 1, and version 1 in
    /// every array header. (Version 2 changed nothing else.)
    fn downgrade_to_v1(dir: &Path) {
        edit_manifest(dir, |m| {
            m["version"] = json!(1);
            m.as_object_mut().unwrap().remove("replication");
        });
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let mut bytes = std::fs::read(&path).unwrap();
            if bytes.len() >= HEADER_BYTES && bytes[0..8] == MAGIC {
                assert_eq!(bytes[8..12], 2u32.to_le_bytes());
                bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
                std::fs::write(&path, bytes).unwrap();
            }
        }
    }

    #[test]
    fn a_version_1_index_still_loads() {
        let (_tmp, dir, built) = saved("index-v1");
        let queries = clustered(20, 2);
        downgrade_to_v1(&dir);
        for opts in [full(), shape_only()] {
            let loaded = load(&dir, &opts).unwrap();
            assert_eq!(loaded.manifest["version"], 1);
            let ivf = &loaded.ivf;
            assert_eq!((ivf.fingerprint, ivf.copies(), ivf.n()), (built.fingerprint, 0, 1500));
            assert!(ivf.replication.is_none());
            assert_eq!(ivf.ids, built.ids);
            let (want, got) = (Searcher::of(&built), Searcher::of(ivf));
            let (mut s_want, mut s_got) = (Scratch::new(&want), Scratch::new(&got));
            let params = SearchParams::new(Budget::Fixed(4), 200, 50);
            for qi in 0..queries.len() {
                let w = bits(want.search(queries.row(qi), &params, &mut s_want));
                assert_eq!(bits(got.search(queries.row(qi), &params, &mut s_got)), w);
            }
        }
        // Mixed versions inside one index are fine too (a header only has to
        // be a version this build reads); a version from the future is not.
        edit_manifest(&dir, |m| m["version"] = json!(2));
        assert!(load(&dir, &full()).is_ok(), "a v2 manifest without 'replication' means no replication");
        edit_manifest(&dir, |m| m["version"] = json!(0));
        assert!(matches!(load_err(&dir, &full()), IndexError::Version { found: 0 }));
    }

    #[test]
    fn replication_that_disagrees_with_the_arrays_is_refused() {
        let base = clustered(1500, 1);
        let p = replicated_params(SecondList::Closest);
        let built = Ivf::build(&base, &p).unwrap();
        let fresh = |tag: &str| {
            let tmp = TempDir::new(tag);
            let dir = tmp.join("index");
            save_to(&dir, &built, &p);
            (tmp, dir)
        };
        type Edit = fn(&mut Value);
        let cases: [(&str, Edit); 7] = [
            ("copies without a replication object", |m| m["replication"] = Value::Null),
            ("another copy count", |m| m["replication"]["copies"] = json!(1)),
            ("three lists per vector", |m| m["replication"]["max_lists"] = json!(3)),
            ("an unknown rule", |m| m["replication"]["second_list"] = json!("nearest")),
            ("soar without lambda", |m| m["replication"]["second_list"] = json!("soar")),
            ("a beta out of range", |m| m["replication"]["beta"] = json!(1.5)),
            ("version 1 with copies", |m| m["version"] = json!(1)),
        ];
        for (what, edit) in cases {
            let (_tmp, dir) = fresh("index-bad-replication");
            edit_manifest(&dir, edit);
            for opts in [full(), shape_only()] {
                let err = load_err(&dir, &opts);
                assert!(matches!(err, IndexError::Manifest(_)), "{what}: {err}");
            }
        }

        let u32s = |v: &[u32]| le_bytes(v, u32::to_le_bytes);
        // A copy turned into a second *copy* of another replicated vector:
        // that vector is now in three lists.
        let (_tmp, dir) = fresh("index-three-lists");
        let position_of_copy = |skip: usize| {
            let mut found = Vec::new();
            for list in 0..built.nlist {
                for j in built.offsets[list]..built.offsets[list + 1] {
                    if built.list_of[built.ids[j] as usize] as usize != list {
                        found.push((j, list));
                    }
                }
            }
            found[skip]
        };
        let (first, first_list) = position_of_copy(0);
        // A copy of another vector, in a list that is neither the first
        // vector's home list nor the one its copy is in.
        let (other, _) = (0..built.copies())
            .map(position_of_copy)
            .find(|&(j, list)| {
                let id = built.ids[first] as usize;
                built.ids[j] != built.ids[first] && list != first_list && list != built.list_of[id] as usize
            })
            .expect("the fixture has copies in several lists");
        let mut ids = built.ids.to_vec();
        ids[other] = ids[first];
        replace_array(&dir, "ids", Dtype::U32, &u32s(&ids));
        let err = load_err(&dir, &full());
        assert!(matches!(&err, IndexError::Invalid(why) if why.contains("more than one copy")), "{err}");

        // A home entry overwritten by a copy's id: a vector is missing from
        // its home list (and another one is there in three places).
        let (_tmp, dir) = fresh("index-missing-home");
        let home = (0..ids.len()).find(|&j| built.ids[j] != built.ids[first] && j != first).unwrap();
        let mut ids = built.ids.to_vec();
        ids[home] = ids[first];
        replace_array(&dir, "ids", Dtype::U32, &u32s(&ids));
        assert!(matches!(load_err(&dir, &full()), IndexError::Invalid(_)));
    }
}
