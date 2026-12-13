//! [`Buf<T>`]: a read-only array that is either owned (`Vec<T>`, what a build
//! produces) or a typed view of a memory-mapped file (what
//! [`crate::index::load`] produces).
//!
//! The per-vector arrays of an index ([`crate::ivf::Ivf::ids`],
//! [`crate::ivf::Ivf::list_of`], and the tier-1 blocks, scales and tier-2
//! records of [`crate::search::Codes`]) are `Buf`s. A `Buf` dereferences to
//! `&[T]`, so the query path reads a built index and a loaded one through the
//! same code, with no copy and no allocation.
//!
//! **Unsafe.** The only unsafe code is the cast from the mapped bytes to
//! `&[T]` in [`Mapped::as_slice`]. Everything it relies on is checked once,
//! in [`Buf::map`], and listed there.

use half::f16;
use memmap2::Mmap;
use std::marker::PhantomData;
use std::ops::Deref;

/// Element types a mapped file may be viewed as.
///
/// # Safety
///
/// An implementor must be valid for **every** bit pattern of its size, have
/// no padding bytes and no destructor, and its in-memory representation on a
/// little-endian machine must be the little-endian file encoding. That holds
/// for the fixed-width integers and for `half::f16`, which is
/// `#[repr(transparent)]` over `u16`.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

// SAFETY: plain integers: every bit pattern is a value, no padding.
unsafe impl Pod for u8 {}
// SAFETY: as above.
unsafe impl Pod for u32 {}
// SAFETY: `half::f16` is `#[repr(transparent)]` over `u16`, and every 16-bit
// pattern is an f16 (possibly a NaN, which is a valid value of the type).
unsafe impl Pod for f16 {}

/// `len` elements of `T` starting `start` bytes into a mapping.
struct Mapped<T> {
    map: Mmap,
    start: usize,
    len: usize,
    _elem: PhantomData<T>,
}

impl<T: Pod> Mapped<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        // SAFETY: `Buf::map` is the only constructor and has checked that
        // - `start + len · size_of::<T>()` does not overflow and is within
        //   the mapping, so the whole range is readable memory that lives as
        //   long as `self.map` (which `&self` borrows);
        // - the address `map + start` is a multiple of `align_of::<T>()`;
        // - the target is little-endian whenever `T` is wider than a byte,
        //   so memory order is file order.
        // `T: Pod` makes every bit pattern a valid `T`. The mapping is
        // read-only and private, and nothing in this process writes to it;
        // see `crate::index` for why the file itself does not change.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(self.start).cast::<T>(), self.len) }
    }
}

enum Repr<T> {
    Owned(Vec<T>),
    Mapped(Mapped<T>),
}

/// A read-only array: owned, or a view of a memory-mapped file.
pub struct Buf<T: Pod>(Repr<T>);

/// Why a mapping cannot be viewed as the requested array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MapError {
    /// The byte range `start .. start + len · size` is not inside the mapping
    /// (or its end overflows).
    OutOfBounds { start: usize, len: usize, elem_size: usize, mapped: usize },
    /// The first element would not sit at a multiple of the type's alignment.
    Misaligned { address: usize, align: usize },
    /// Multi-byte elements are stored little-endian; this machine is not.
    BigEndian,
}

impl std::fmt::Display for MapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MapError::OutOfBounds { start, len, elem_size, mapped } => write!(
                f,
                "{len} elements of {elem_size} bytes at offset {start} do not fit in a mapping of {mapped} bytes"
            ),
            MapError::Misaligned { address, align } => {
                write!(f, "mapped data at address {address:#x} is not aligned to {align} bytes")
            }
            MapError::BigEndian => write!(f, "the file is little-endian and cannot be mapped on a big-endian machine"),
        }
    }
}

impl<T: Pod> Buf<T> {
    /// View `len` elements of `T`, `start` bytes into `map`. Takes ownership
    /// of the mapping, which lives as long as the `Buf`.
    ///
    /// Checks everything the cast in [`Mapped::as_slice`] needs: bounds
    /// (with overflow), alignment of the actual address, and byte order.
    pub fn map(map: Mmap, start: usize, len: usize) -> Result<Self, MapError> {
        let elem_size = size_of::<T>();
        let end = len.checked_mul(elem_size).and_then(|bytes| bytes.checked_add(start));
        if end.is_none_or(|end| end > map.len()) {
            return Err(MapError::OutOfBounds { start, len, elem_size, mapped: map.len() });
        }
        // `start ≤ map.len()` now, so the address cannot wrap.
        let address = map.as_ptr() as usize + start;
        if !address.is_multiple_of(align_of::<T>()) {
            return Err(MapError::Misaligned { address, align: align_of::<T>() });
        }
        if elem_size > 1 && cfg!(target_endian = "big") {
            return Err(MapError::BigEndian);
        }
        Ok(Self(Repr::Mapped(Mapped { map, start, len, _elem: PhantomData })))
    }

    /// Whether this is a view of a mapped file (as opposed to owned memory).
    pub fn is_mapped(&self) -> bool {
        matches!(self.0, Repr::Mapped(_))
    }
}

impl<T: Pod> Deref for Buf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match &self.0 {
            Repr::Owned(v) => v,
            Repr::Mapped(m) => m.as_slice(),
        }
    }
}

impl<T: Pod> From<Vec<T>> for Buf<T> {
    fn from(v: Vec<T>) -> Self {
        Self(Repr::Owned(v))
    }
}

impl<T: Pod> Default for Buf<T> {
    fn default() -> Self {
        Self(Repr::Owned(Vec::new()))
    }
}

impl<'a, T: Pod> IntoIterator for &'a Buf<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Two buffers are equal when their contents are, whichever way each is stored.
impl<T: Pod + PartialEq> PartialEq for Buf<T> {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl<T: Pod + std::fmt::Debug> std::fmt::Debug for Buf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = if self.is_mapped() { "mapped" } else { "owned" };
        write!(f, "Buf<{}>({kind}, len {})", std::any::type_name::<T>(), self.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::testutil::TempDir;

    fn map_file(dir: &TempDir, name: &str, bytes: &[u8]) -> Mmap {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: a file this test just wrote in its own scratch directory;
        // nothing modifies it while it is mapped.
        unsafe { Mmap::map(&file).unwrap() }
    }

    #[test]
    fn owned_and_mapped_read_the_same() {
        let dir = TempDir::new("buf-roundtrip");
        let values: Vec<u32> = vec![1, 0xDEAD_BEEF, 7, u32::MAX, 0];
        // 64 bytes of header-like padding, then the values, little-endian.
        let mut bytes = vec![0xAAu8; 64];
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let mapped = Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 64, values.len()).unwrap();
        let owned = Buf::from(values.clone());
        assert!(mapped.is_mapped() && !owned.is_mapped());
        assert_eq!(&mapped[..], &values[..]);
        assert_eq!(&owned[..], &mapped[..]);
        assert_eq!(mapped[1], 0xDEAD_BEEF);
        assert_eq!(mapped.len(), 5);
    }

    #[test]
    fn f16_is_read_as_its_bits() {
        let dir = TempDir::new("buf-f16");
        let values = [f16::from_f32(0.25), f16::from_f32(-1.5), f16::MAX];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mapped = Buf::<f16>::map(map_file(&dir, "a.bin", &bytes), 0, 3).unwrap();
        assert_eq!(&mapped[..], &values[..]);
    }

    #[test]
    fn a_range_outside_the_mapping_is_refused() {
        let dir = TempDir::new("buf-bounds");
        let bytes = vec![0u8; 64 + 16];
        assert!(Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 64, 4).is_ok());
        let err = Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 64, 5).err().unwrap();
        assert_eq!(err, MapError::OutOfBounds { start: 64, len: 5, elem_size: 4, mapped: 80 });
        // A start beyond the end, and a length whose byte size overflows.
        assert!(Buf::<u8>::map(map_file(&dir, "a.bin", &bytes), 81, 0).is_err());
        assert!(Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 64, usize::MAX / 2).is_err());
        // An empty array at the very end is fine.
        assert_eq!(Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 80, 0).unwrap().len(), 0);
    }

    #[test]
    fn a_misaligned_start_is_refused() {
        let dir = TempDir::new("buf-align");
        let bytes = vec![0u8; 64];
        // The mapping is page-aligned, so offset 2 is 2 mod 4.
        let err = Buf::<u32>::map(map_file(&dir, "a.bin", &bytes), 2, 4).err().unwrap();
        assert!(matches!(err, MapError::Misaligned { align: 4, .. }), "{err:?}");
        assert!(Buf::<f16>::map(map_file(&dir, "a.bin", &bytes), 1, 4).is_err());
        // Bytes have no alignment requirement.
        assert!(Buf::<u8>::map(map_file(&dir, "a.bin", &bytes), 3, 4).is_ok());
    }
}
