//! Files in memory: mapped, so that the pages of a large file of weights
//! are read when they are used and shared between processes, or read whole.
//!
//! `unsafe` is used to call the operating system's mapping functions, which
//! the standard library links already, and to see the pages, which are
//! never written and stay mapped as long as a [`Map`] exists, as slices.
#![allow(unsafe_code)]

use crate::error::{Result, StatError};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// A read-only file in memory. A clone is the same memory.
///
/// ```
/// use ferrostat::map::Map;
///
/// let m = Map::from_bytes(&[0, 0, 128, 63])?;
/// assert_eq!(m.floats(0, 1)?, &[1.0]);
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Clone)]
pub struct Map(Arc<Kind>);

enum Kind {
    /// The bytes in memory order, padded to whole words, and their number.
    Own(Vec<f32>, usize),
    /// Bytes that something else keeps.
    Kept(Box<dyn AsRef<[u8]> + Send + Sync>),
    #[cfg(any(unix, windows))]
    Pages(sys::Pages),
}

impl std::fmt::Debug for Map {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Map").field("len", &self.len()).finish()
    }
}

const OPEN: StatError = StatError::InvalidParameter("the file cannot be read");
const RANGE: StatError = StatError::InvalidParameter("the range does not lie in the file");

impl Map {
    /// Maps the file at `path`. An empty one, or one on a system without
    /// mappings, is read.
    ///
    /// # Safety
    ///
    /// While the map or a clone of it exists, no process may write to the
    /// file or shorten it: the slices of the map would change under their
    /// readers, or their pages be gone. Files of weights are written once,
    /// and replaced by a rename, which is allowed. Where that is not
    /// certain, use [`read`](Map::read).
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be opened or
    /// mapped.
    pub unsafe fn open(path: impl AsRef<Path>) -> Result<Self> {
        #[cfg(any(unix, windows))]
        {
            let file = File::open(path.as_ref()).map_err(|_| OPEN)?;
            let info = file.metadata().map_err(|_| OPEN)?;
            let len = usize::try_from(info.len()).map_err(|_| OPEN)?;
            if info.is_file() && len > 0 {
                let p = sys::Pages::new(&file, len).ok_or(OPEN)?;
                return Ok(Self(Arc::new(Kind::Pages(p))));
            }
        }
        Self::read(path)
    }

    /// Reads the whole file at `path`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be read or does
    /// not fit in memory.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path).map_err(|_| OPEN)?;
        let size = file.metadata().map_err(|_| OPEN)?.len();
        let mut v: Vec<f32> = Vec::new();
        v.try_reserve_exact(usize::try_from(size.div_ceil(4)).map_err(|_| OPEN)?)
            .map_err(|_| OPEN)?;
        let mut block = vec![0u8; 1 << 16];
        let (mut have, mut len) = (0, 0);
        loop {
            let n = match file.read(&mut block[have..]) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(OPEN),
            };
            (have, len) = (have + n, len + n);
            let whole = if n == 0 {
                block[have..].iter_mut().take(3).for_each(|b| *b = 0);
                have.next_multiple_of(4)
            } else {
                have / 4 * 4
            };
            v.extend(
                block[..whole]
                    .as_chunks()
                    .0
                    .iter()
                    .map(|b| f32::from_ne_bytes(*b)),
            );
            if n == 0 {
                return Ok(Self(Arc::new(Kind::Own(v, len))));
            }
            block.copy_within(whole..have, 0);
            have -= whole;
        }
    }

    /// A copy of `b`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if it does not fit in memory.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let mut v: Vec<f32> = Vec::new();
        v.try_reserve_exact(b.len().div_ceil(4)).map_err(|_| OPEN)?;
        for b in b.chunks(4) {
            let mut w = [0; 4];
            w[..b.len()].copy_from_slice(b);
            v.push(f32::from_ne_bytes(w));
        }
        Ok(Self(Arc::new(Kind::Own(v, b.len()))))
    }

    /// The bytes that `owner` keeps, such as an `Arc<Vec<u8>>` or a mapping
    /// of the caller's own, without a copy. `owner` lives as long as the map
    /// and its clones. Weights are read where they lie if the bytes start at
    /// a multiple of 4, as those of a mapping do.
    ///
    /// ```
    /// use ferrostat::map::Map;
    /// use std::sync::Arc;
    ///
    /// let file: Arc<[u8]> = Arc::from(*b"a file");
    /// let m = Map::keep(file.clone());
    /// assert_eq!(m.bytes().as_ptr(), file.as_ptr());
    /// ```
    #[must_use]
    pub fn keep(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        Self(Arc::new(Kind::Kept(Box::new(owner))))
    }

    /// The bytes of `v`, as they lie in memory.
    pub(crate) fn from_words(v: Vec<f32>) -> Self {
        let n = v.len() * 4;
        Self(Arc::new(Kind::Own(v, n)))
    }

    /// The number of bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        match &*self.0 {
            Kind::Own(_, n) => *n,
            Kind::Kept(b) => (**b).as_ref().len(),
            #[cfg(any(unix, windows))]
            Kind::Pages(p) => p.bytes().len(),
        }
    }

    /// Whether the file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match &*self.0 {
            Kind::Own(v, n) => {
                let b = bytes_of(v);
                &b[..(*n).min(b.len())]
            }
            Kind::Kept(b) => (**b).as_ref(),
            #[cfg(any(unix, windows))]
            Kind::Pages(p) => p.bytes(),
        }
    }

    /// The `n` floats from byte `at` on, as they lie in memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if they do not lie in the file, or
    /// `at` is not a multiple of 4.
    pub fn floats(&self, at: usize, n: usize) -> Result<&[f32]> {
        let end = n.checked_mul(4).and_then(|n| n.checked_add(at));
        let b = self.bytes().get(at..end.ok_or(RANGE)?).ok_or(RANGE)?;
        if n == 0 {
            return Ok(&[]);
        }
        // SAFETY: every bit pattern is an `f32`; `align_to` splits off
        // what is not aligned.
        let (head, mid, tail) = unsafe { b.align_to::<f32>() };
        if head.is_empty() && tail.is_empty() {
            Ok(mid)
        } else {
            Err(StatError::InvalidParameter(
                "the floats of the file are not aligned",
            ))
        }
    }
}

/// The bytes of floats, as they lie in memory.
pub(crate) fn bytes_of(v: &[f32]) -> &[u8] {
    // SAFETY: a float is four initialized bytes, any of which are `u8`s,
    // and the result borrows `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Integers as words of floats with their bits.
pub(crate) fn words_of_i32(v: &[i32]) -> &[f32] {
    // SAFETY: both types are four bytes of the same alignment, every bit
    // pattern is an `f32`, and the result borrows `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_long, c_void};
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::ptr::NonNull;

    unsafe extern "C" {
        fn mmap(
            at: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: c_long,
        ) -> *mut c_void;
        fn munmap(at: *mut c_void, len: usize) -> c_int;
    }

    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    /// Pages that a file is mapped to.
    pub(super) struct Pages {
        at: NonNull<u8>,
        len: usize,
    }

    // SAFETY: the pages are only read, and unmapped by the last owner.
    unsafe impl Send for Pages {}
    // SAFETY: as above.
    unsafe impl Sync for Pages {}

    impl Pages {
        pub(super) fn new(file: &File, len: usize) -> Option<Self> {
            // SAFETY: a new private mapping of an open file, wherever the
            // system puts it, touches no memory in use. A failure is
            // `MAP_FAILED`, all bits set.
            let at = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if at.addr() == usize::MAX || len > isize::MAX.cast_unsigned() {
                return None;
            }
            NonNull::new(at.cast()).map(|at| Self { at, len })
        }

        pub(super) fn bytes(&self) -> &[u8] {
            // SAFETY: `len` readable bytes are mapped at `at` until `self`
            // is dropped, and `Map::open`'s caller promised that nobody
            // changes them.
            unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `new`, which nothing borrows.
            unsafe { munmap(self.at.as_ptr().cast(), self.len) };
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
    use std::ptr::NonNull;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: RawHandle,
            security: *const c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> RawHandle;
        fn MapViewOfFile(
            map: RawHandle,
            access: u32,
            off_high: u32,
            off_low: u32,
            len: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(at: *const c_void) -> i32;
    }

    const PAGE_READONLY: u32 = 2;
    const FILE_MAP_READ: u32 = 4;

    /// Pages that a file is mapped to.
    pub(super) struct Pages {
        at: NonNull<u8>,
        len: usize,
    }

    // SAFETY: the pages are only read, and unmapped by the last owner.
    unsafe impl Send for Pages {}
    // SAFETY: as above.
    unsafe impl Sync for Pages {}

    impl Pages {
        pub(super) fn new(file: &File, len: usize) -> Option<Self> {
            if len > isize::MAX.cast_unsigned() {
                return None;
            }
            // SAFETY: a read-only mapping of an open file, without a name;
            // null on failure.
            let map = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if map.is_null() {
                return None;
            }
            // SAFETY: the handle was just made, and nothing else owns it.
            // The view keeps the mapping alive after it is closed.
            let map = unsafe { OwnedHandle::from_raw_handle(map) };
            // SAFETY: a view of the first `len` bytes, which the file has;
            // null on failure.
            let at = unsafe { MapViewOfFile(map.as_raw_handle(), FILE_MAP_READ, 0, 0, len) };
            NonNull::new(at.cast()).map(|at| Self { at, len })
        }

        pub(super) fn bytes(&self) -> &[u8] {
            // SAFETY: `len` readable bytes are mapped at `at` until `self`
            // is dropped, and `Map::open`'s caller promised that nobody
            // changes them.
            unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: the view made in `new`, which nothing borrows.
            unsafe { UnmapViewOfFile(self.at.as_ptr().cast()) };
        }
    }
}
