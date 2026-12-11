//! Readers/writers for the TEXMEX `.fvecs` / `.ivecs` formats used by every
//! ANN benchmark (SIFT1M, GIST, big-ann-benchmarks): each record is a
//! little-endian `i32` dimension followed by `dim` 4-byte values.

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

/// Dense row-major f32 matrix.
#[derive(Debug, Clone)]
pub struct Matrix {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn new(dim: usize, data: Vec<f32>) -> Self {
        assert!(dim > 0 && data.len() % dim == 0, "data length must be a multiple of dim");
        Self { dim, data }
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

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

    /// First `n` rows (cheap way to run on a subset while developing).
    pub fn head(&self, n: usize) -> Matrix {
        let n = n.min(self.len());
        Matrix::new(self.dim, self.data[..n * self.dim].to_vec())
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
    if buf.len() % rec != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("file size {} not a multiple of record size {rec}", buf.len()),
        ));
    }
    Ok((dim, buf.len() / rec))
}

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

pub fn read_ivecs(path: impl AsRef<Path>) -> io::Result<Vec<Vec<u32>>> {
    let buf = read_all(path.as_ref())?;
    let (dim, _) = records(&buf)?;
    Ok(buf
        .chunks_exact(4 + 4 * dim)
        .map(|c| c[4..].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
        .collect())
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fvecs_roundtrip() {
        let dir = std::env::temp_dir().join(format!("onebit-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
    fn truncate_renormalizes() {
        let m = Matrix::new(4, vec![3.0, 4.0, 100.0, 100.0]);
        let t = m.truncate_dims(2, true);
        assert_eq!(t.dim, 2);
        assert!((t.data[0] - 0.6).abs() < 1e-6 && (t.data[1] - 0.8).abs() < 1e-6);
    }
}
