//! Vector storage and file formats.
//!
//! - [`Matrix`]: dense f32 rows in RAM.
//! - [`F16Matrix`]: a memory-mapped file of f16 rows (the MS MARCO embedding
//!   files, see docs/data.md). Nothing is loaded up front; the OS pages rows
//!   in as they are touched.
//! - [`Rows`]: the one trait both implement, so the index build can read
//!   either without caring which.
//! - Readers/writers for the TEXMEX `.fvecs` / `.ivecs` formats used by every
//!   ANN benchmark (SIFT1M, GIST, big-ann-benchmarks): each record is a
//!   little-endian `i32` dimension followed by `dim` 4-byte values.

use half::f16;
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

/// A read-only table of `len()` vectors of `dim()` f32 values.
///
/// **Why a trait.** MS MARCO is 8.8M × 256 values. As f32 in RAM that is
/// 9 GB; as an f16 file on disk it is 4.5 GB that the OS can page in and out.
/// The index build only ever needs one row at a time (to score it, to add it
/// to a mean, to encode it), so it asks for rows through this trait and never
/// requires the whole matrix as f32.
///
/// **Why copy into a caller buffer** instead of returning `&[f32]`: an f16
/// file has no f32 slice to point at; the row has to be converted somewhere.
/// The caller owns that buffer (one per worker thread), so reading a row never
/// allocates. For [`Matrix`] this costs one `memcpy` of a row, which is noise
/// next to the `nlist` dot products the build then spends on it.
///
/// `Sync` is a supertrait because the build reads rows from many threads.
pub trait Rows: Sync {
    /// Number of rows.
    fn len(&self) -> usize;
    /// Values per row.
    fn dim(&self) -> usize;
    /// Write row `i` into `out` (`out.len() == self.dim()`), as f32.
    fn row_into(&self, i: usize, out: &mut [f32]);
    /// Whether there are no rows.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Dense row-major f32 matrix.
#[derive(Debug, Clone)]
pub struct Matrix {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    /// Wrap row-major `data`; its length must be a multiple of `dim`.
    pub fn new(dim: usize, data: Vec<f32>) -> Self {
        assert!(dim > 0 && data.len().is_multiple_of(dim), "data length must be a multiple of dim");
        Self { dim, data }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    /// Whether the matrix has no rows.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    /// Keep the first `d` dimensions of every row (Matryoshka truncation),
    /// optionally re-normalising each row to unit length.
    pub fn truncate_dims(&self, d: usize, renormalize: bool) -> Matrix {
        assert!(d > 0 && d <= self.dim);
        let mut out = Vec::with_capacity(self.len() * d);
        for i in 0..self.len() {
            let r = &self.row(i)[..d];
            if renormalize {
                let norm = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
                out.extend(r.iter().map(|x| x / norm));
            } else {
                out.extend_from_slice(r);
            }
        }
        Matrix::new(d, out)
    }

    /// A copy of the first `n` rows (all of them if there are fewer).
    pub fn head(&self, n: usize) -> Matrix {
        let n = n.min(self.len());
        Matrix::new(self.dim, self.data[..n * self.dim].to_vec())
    }
}

impl Rows for Matrix {
    fn len(&self) -> usize {
        Matrix::len(self)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn row_into(&self, i: usize, out: &mut [f32]) {
        out.copy_from_slice(self.row(i));
    }
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// A memory-mapped file of f16 rows: raw little-endian IEEE 754 binary16,
/// row-major, no header (docs/data.md). The row count is the file size
/// divided by `2 · dim`.
///
/// Opening costs nothing: `mmap` only reserves address space. A row is read
/// from disk (or the page cache) the first time it is touched, and the OS may
/// drop it again under memory pressure. That is what lets a 16 GB laptop
/// build an index over a 4.5 GB file without also holding 9 GB of f32.
pub struct F16Matrix {
    map: Mmap,
    n: usize,
    dim: usize,
}

impl F16Matrix {
    /// Map `path` as rows of `dim` f16 values.
    pub fn open(path: impl AsRef<Path>, dim: usize) -> io::Result<Self> {
        let path = path.as_ref();
        if dim == 0 {
            return Err(invalid("dim must be at least 1".to_string()));
        }
        let file = File::open(path)?;
        let bytes = file.metadata()?.len() as usize;
        let row_bytes = 2 * dim;
        if bytes == 0 || !bytes.is_multiple_of(row_bytes) {
            return Err(invalid(format!(
                "{}: size {bytes} is not a positive multiple of the row size {row_bytes} (dim {dim})",
                path.display()
            )));
        }
        // SAFETY: `Mmap::map` is unsafe because the mapping would change under
        // us if another process truncated or rewrote the file, which is
        // undefined behaviour for a `&[u8]`. The embedding files are written
        // once (to a temporary name, then renamed) and never modified
        // afterwards, and we map them read-only, so the bytes are stable for
        // the life of the mapping.
        let map = unsafe { Mmap::map(&file)? };
        Ok(Self { map, n: bytes / row_bytes, dim })
    }

    /// Map `path`, taking its shape from the `meta.json` next to it (the
    /// sidecar written by `scripts/embed.py`). See [`shape_from_meta_file`].
    ///
    /// The row count in the sidecar must match the file. A file cut short at
    /// a row boundary (an interrupted copy, a half-finished concatenation)
    /// has a perfectly valid size for *some* number of rows, so the size
    /// check in [`F16Matrix::open`] cannot catch it; the recorded count can.
    pub fn open_with_meta(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        Self::open_with_meta_file(path, path.with_file_name("meta.json"))
    }

    /// [`F16Matrix::open_with_meta`] with the sidecar named explicitly, for
    /// a file whose `meta.json` is not next to it (`--meta` / `--queries-meta`
    /// on the command line). The same row-count check applies.
    pub fn open_with_meta_file(path: impl AsRef<Path>, meta: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        let (n, dim) = shape_from_meta_file(path, meta.as_ref())?;
        let m = Self::open(path, dim)?;
        if m.n != n {
            return Err(invalid(format!(
                "{}: holds {} rows of dim {dim}, but meta.json records {n}",
                path.display(),
                m.n
            )));
        }
        Ok(m)
    }

    /// Keep only the first `n` rows (all of them if the file has fewer).
    /// The mapping is unchanged; rows beyond `n` are simply never read. For
    /// building on a prefix of the collection without copying it.
    pub fn head(mut self, n: usize) -> Self {
        assert!(n > 0, "an F16Matrix needs at least one row");
        self.n = self.n.min(n);
        self
    }

    /// Convert the whole file to an in-memory f32 [`Matrix`]. Meant for
    /// query sets (a few MB), not for the base file.
    pub fn to_matrix(&self) -> Matrix {
        let mut data = vec![0f32; self.n * self.dim];
        for (i, row) in data.chunks_exact_mut(self.dim).enumerate() {
            self.row_into(i, row);
        }
        Matrix::new(self.dim, data)
    }
}

impl Rows for F16Matrix {
    fn len(&self) -> usize {
        self.n
    }

    fn dim(&self) -> usize {
        self.dim
    }

    /// Decodes two bytes at a time with `from_le_bytes`, so it needs no
    /// alignment guarantee and no pointer cast, and is correct on a
    /// big-endian machine too. f16 → f32 is exact (every f16 value is an f32
    /// value), so nothing is lost here beyond what the file already lost.
    fn row_into(&self, i: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.dim, "output buffer must hold exactly one row");
        let row_bytes = 2 * self.dim;
        let src = &self.map[i * row_bytes..(i + 1) * row_bytes];
        for (o, b) in out.iter_mut().zip(src.chunks_exact(2)) {
            *o = f16::from_le_bytes([b[0], b[1]]).to_f32();
        }
    }
}

/// Look up `(rows, dim)` of the f16 file `path` in the sidecar `meta_path`.
/// The entry is found by the *file name* of `path`. Three layouts exist
/// (docs/data.md, docs/workloads.md):
///
/// - base files: `"n": 8841823, "dims": {"base256.f16": 256, ...}`: one row
///   count for the directory, dimensions keyed by file name;
/// - query sets: `"dims": {"256": 256, ...}` plus
///   `"sets": {"dev": {"n": 6980, "files": {"256": "dev.256.f16"}}}`: the file
///   name is found under a set, which gives the row count and the key into
///   `dims`;
/// - workload query sets (`data/workloads/*/queries.meta.json`): `"n": 246812,
///   "dims": {"256": 256, ...}, "files": {"256": "queries.256.f16", ...}`: one
///   row count, the file name found under `files`, whose key indexes `dims`.
///
/// Both numbers are required; a sidecar that does not mention the file, or
/// has no row count for it, is an error rather than a guess.
pub fn shape_from_meta_file(path: &Path, meta_path: &Path) -> io::Result<(usize, usize)> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid(format!("{}: not a file path", path.display())))?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(meta_path)?)
        .map_err(|e| invalid(format!("{}: {e}", meta_path.display())))?;
    let dims = &meta["dims"];

    // Layout 1: dims keyed by file name, row count at the top level.
    let mut shape = (meta["n"].as_u64(), dims[name].as_u64());
    // Layout 2: find the set that lists this file.
    if shape.1.is_none() {
        let sets = meta["sets"].as_object();
        for set in sets.into_iter().flat_map(|s| s.values()) {
            for (key, file) in set["files"].as_object().into_iter().flatten() {
                if file.as_str() == Some(name) {
                    shape = (set["n"].as_u64(), dims[key.as_str()].as_u64());
                }
            }
        }
    }
    // Layout 3: one top-level "files" map, row count at the top level.
    if shape.1.is_none() {
        for (key, file) in meta["files"].as_object().into_iter().flatten() {
            if file.as_str() == Some(name) {
                shape = (meta["n"].as_u64(), dims[key.as_str()].as_u64());
            }
        }
    }
    match shape {
        (Some(n), Some(dim)) if n > 0 && dim > 0 => Ok((n as usize, dim as usize)),
        _ => Err(invalid(format!("{}: no row count and dimension recorded for '{name}'", meta_path.display()))),
    }
}

fn read_all(path: &Path) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(path)?.read_to_end(&mut buf)?;
    Ok(buf)
}

fn records(buf: &[u8]) -> io::Result<(usize, usize)> {
    if buf.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "file too short"));
    }
    let dim = i32::from_le_bytes(buf[..4].try_into().unwrap());
    if dim <= 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad dim {dim}")));
    }
    let dim = dim as usize;
    let rec = 4 + 4 * dim;
    if !buf.len().is_multiple_of(rec) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file size {} not a multiple of record size {rec}", buf.len()),
        ));
    }
    Ok((dim, buf.len() / rec))
}

/// Read a whole `.fvecs` file into a [`Matrix`].
pub fn read_fvecs(path: impl AsRef<Path>) -> io::Result<Matrix> {
    let buf = read_all(path.as_ref())?;
    let (dim, n) = records(&buf)?;
    let mut data = Vec::with_capacity(n * dim);
    for chunk in buf.chunks_exact(4 + 4 * dim) {
        let d = i32::from_le_bytes(chunk[..4].try_into().unwrap()) as usize;
        if d != dim {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "inconsistent dims"));
        }
        data.extend(chunk[4..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
    }
    Ok(Matrix::new(dim, data))
}

/// Read a whole `.ivecs` file, one `Vec` per record.
pub fn read_ivecs(path: impl AsRef<Path>) -> io::Result<Vec<Vec<u32>>> {
    let buf = read_all(path.as_ref())?;
    let (dim, _) = records(&buf)?;
    Ok(buf
        .chunks_exact(4 + 4 * dim)
        .map(|c| c[4..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
        .collect())
}

/// Write `m` as `.fvecs`.
pub fn write_fvecs(path: impl AsRef<Path>, m: &Matrix) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for i in 0..m.len() {
        w.write_all(&(m.dim as i32).to_le_bytes())?;
        for x in m.row(i) {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.flush()
}

/// Write `rows` as `.ivecs`.
pub fn write_ivecs(path: impl AsRef<Path>, rows: &[Vec<u32>]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for r in rows {
        w.write_all(&(r.len() as i32).to_le_bytes())?;
        for x in r {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.flush()
}

/// Test helpers shared with other modules' tests.
#[cfg(test)]
pub(crate) mod testutil {
    use half::f16;
    use std::path::{Path, PathBuf};

    /// A scratch directory that is deleted when the value is dropped, so a
    /// test cleans up after itself even when an assertion fails.
    pub(crate) struct TempDir(PathBuf);

    impl TempDir {
        /// `tag` must be unique per test: tests run in parallel in one process.
        pub(crate) fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("onebit-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub(crate) fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            // Best effort: a failed cleanup must not mask the test's result.
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Write `values` as raw little-endian f16, the on-disk embedding format.
    pub(crate) fn write_f16(path: &Path, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::{TempDir, write_f16};
    use super::*;

    #[test]
    fn fvecs_roundtrip() {
        let dir = TempDir::new("io-fvecs");
        let m = Matrix::new(3, vec![1.0, 2.0, 3.0, -4.0, 5.5, 6.25]);
        let p = dir.join("x.fvecs");
        write_fvecs(&p, &m).unwrap();
        let back = read_fvecs(&p).unwrap();
        assert_eq!(back.dim, 3);
        assert_eq!(back.data, m.data);

        let ids = vec![vec![1, 2], vec![3, 4]];
        let p = dir.join("x.ivecs");
        write_ivecs(&p, &ids).unwrap();
        assert_eq!(read_ivecs(&p).unwrap(), ids);
    }

    #[test]
    fn f16_matrix_reads_rows_as_f32() {
        let dir = TempDir::new("io-f16");
        // Mostly values f16 holds exactly; 0.1 is not, and must come back as
        // the nearest f16, not as 0.1f32.
        let values = [1.0f32, -0.5, 0.25, 0.1, -2.0, 0.0, 1024.0, -0.125, 3.5, 0.75, -1.0, 0.5];
        let p = dir.join("x.f16");
        write_f16(&p, &values);

        let m = F16Matrix::open(&p, 4).unwrap();
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (3, 4));
        let mut row = [0f32; 4];
        for i in 0..3 {
            m.row_into(i, &mut row);
            for (d, got) in row.iter().enumerate() {
                assert_eq!(*got, f16::from_f32(values[i * 4 + d]).to_f32(), "row {i} dim {d}");
            }
        }
        assert_eq!(row, [3.5, 0.75, -1.0, 0.5]);
        // A prefix of the rows, without copying.
        let two = F16Matrix::open(&p, 4).unwrap().head(2);
        assert_eq!(Rows::len(&two), 2);
        assert_eq!(two.to_matrix().data.len(), 8);
        assert_eq!(Rows::len(&F16Matrix::open(&p, 4).unwrap().head(99)), 3);
        // The f32 copy agrees with row-by-row access.
        let dense = m.to_matrix();
        assert_eq!(dense.row(1), [-2.0, 0.0, 1024.0, -0.125]);
        // A size that is not a whole number of rows is refused, as is an empty file.
        assert!(F16Matrix::open(&p, 5).is_err());
        std::fs::write(dir.join("empty.f16"), b"").unwrap();
        assert!(F16Matrix::open(dir.join("empty.f16"), 4).is_err());
    }

    #[test]
    fn f16_dim_comes_from_meta_json_in_both_layouts() {
        // Layout 1 (base files): dims keyed by file name.
        let dir = TempDir::new("io-meta-base");
        write_f16(&dir.join("base256.f16"), &[0.5; 12]);
        std::fs::write(dir.join("meta.json"), r#"{"n": 2, "dims": {"base768.f16": 768, "base256.f16": 6}}"#).unwrap();
        let m = F16Matrix::open_with_meta(dir.join("base256.f16")).unwrap();
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (2, 6));

        // Layout 2 (query sets): file name -> key through "sets", key -> dim.
        let dir = TempDir::new("io-meta-queries");
        write_f16(&dir.join("dev.256.f16"), &[0.5; 12]);
        std::fs::write(
            dir.join("meta.json"),
            r#"{"dims": {"768": 9, "256": 4}, "sets": {"dev": {"n": 3, "files": {"768": "dev.768.f16", "256": "dev.256.f16"}}}}"#,
        )
        .unwrap();
        let m = F16Matrix::open_with_meta(dir.join("dev.256.f16")).unwrap();
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (3, 4));
        // Layout 3 (workload query sets): a top-level "files" map, sidecar
        // under another name.
        std::fs::write(
            dir.join("queries.meta.json"),
            r#"{"n": 3, "dims": {"768": 9, "256": 4}, "files": {"768": "dev.768.f16", "256": "dev.256.f16"}}"#,
        )
        .unwrap();
        let m = F16Matrix::open_with_meta_file(dir.join("dev.256.f16"), dir.join("queries.meta.json")).unwrap();
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (3, 4));
        // A file the sidecar does not mention is an error, not a guess.
        write_f16(&dir.join("other.f16"), &[0.5; 12]);
        assert!(F16Matrix::open_with_meta(dir.join("other.f16")).is_err());
    }

    #[test]
    fn f16_row_count_must_match_meta_json() {
        // meta.json says 3 rows of 4. A file with only 2 rows is a valid
        // size for dim 4, so only the recorded count can expose it.
        let dir = TempDir::new("io-meta-truncated");
        std::fs::write(dir.join("meta.json"), r#"{"n": 3, "dims": {"base256.f16": 4}}"#).unwrap();
        write_f16(&dir.join("base256.f16"), &[0.5; 8]);
        let err = F16Matrix::open_with_meta(dir.join("base256.f16")).err().expect("truncated file must be refused");
        assert!(err.to_string().contains("holds 2 rows") && err.to_string().contains("records 3"), "{err}");
        // The sidecar can also be named explicitly, wherever it lives.
        std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
        std::fs::write(dir.join("elsewhere/shape.json"), r#"{"n": 2, "dims": {"base256.f16": 4}}"#).unwrap();
        let m = F16Matrix::open_with_meta_file(dir.join("base256.f16"), dir.join("elsewhere/shape.json")).unwrap();
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (2, 4));
        // The explicit-dim constructor still opens it (the caller vouches).
        assert!(F16Matrix::open(dir.join("base256.f16"), 4).is_ok());
        // With all 3 rows present it opens.
        write_f16(&dir.join("base256.f16"), &[0.5; 12]);
        assert_eq!(Rows::len(&F16Matrix::open_with_meta(dir.join("base256.f16")).unwrap()), 3);

        // Same for the query layout, and a sidecar without a row count.
        let dir = TempDir::new("io-meta-truncated-queries");
        write_f16(&dir.join("dev.256.f16"), &[0.5; 8]);
        std::fs::write(
            dir.join("meta.json"),
            r#"{"dims": {"256": 4}, "sets": {"dev": {"n": 3, "files": {"256": "dev.256.f16"}}}}"#,
        )
        .unwrap();
        assert!(F16Matrix::open_with_meta(dir.join("dev.256.f16")).is_err());
        std::fs::write(dir.join("meta.json"), r#"{"dims": {"dev.256.f16": 4}}"#).unwrap();
        assert!(F16Matrix::open_with_meta(dir.join("dev.256.f16")).is_err());
    }

    #[test]
    fn matrix_implements_rows() {
        let m = Matrix::new(2, vec![1.0, 2.0, 3.0, 4.0]);
        let mut row = [0f32; 2];
        Rows::row_into(&m, 1, &mut row);
        assert_eq!(row, [3.0, 4.0]);
        assert_eq!((Rows::len(&m), Rows::dim(&m)), (2, 2));
    }

    #[test]
    fn truncate_renormalizes() {
        let m = Matrix::new(4, vec![3.0, 4.0, 100.0, 100.0]);
        let t = m.truncate_dims(2, true);
        assert_eq!(t.dim, 2);
        assert!((t.data[0] - 0.6).abs() < 1e-6 && (t.data[1] - 0.8).abs() < 1e-6);
    }
}
