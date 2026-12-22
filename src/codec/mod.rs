//! Decompressors for the files data comes in: gzip, Snappy and Zstandard.
//!
//! They are written from the formats' specifications (RFC 1951, RFC 1952,
//! RFC 8878 and Snappy's format description), in safe Rust. Whatever its
//! bytes, a malformed stream is an error: nothing panics, and memory
//! follows the bytes that are decoded, not the sizes a stream declares.

mod inflate;
mod snappy;
mod zstd;

pub(crate) use inflate::crc32;
pub use inflate::Gunzip;
pub use snappy::snappy;
pub use zstd::zstd;

use crate::error::{Result, StatError};
use std::io::Read;

pub(crate) const MEMORY: StatError = StatError::InvalidParameter("out of memory");
const LARGE: StatError = StatError::InvalidParameter("the data decompresses to more than it may");

/// Appends the content of the gzip stream `src`, of one or more members,
/// to `out`, which may grow by `limit` bytes.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if the stream is malformed, its
/// checksum differs or it holds more than `limit` bytes.
pub fn gunzip(src: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    let mut g = Gunzip::new(src);
    let end = out.len().saturating_add(limit);
    loop {
        let at = out.len();
        // One byte more than fits shows that there is one.
        let n = (1 << 16).min(end - at + 1);
        room(out, n)?;
        out.resize(at + n, 0);
        let read = g.read(&mut out[at..]);
        let n = read.map_err(|_| StatError::InvalidParameter("malformed gzip data"))?;
        out.truncate(at + n);
        if out.len() > end {
            return Err(LARGE);
        }
        if n == 0 {
            return Ok(());
        }
    }
}

/// Makes room for `n` more bytes.
pub(crate) fn room(out: &mut Vec<u8>, n: usize) -> Result<()> {
    out.try_reserve(n).map_err(|_| MEMORY)
}

/// Appends `len` bytes, each a copy of the one `back` before it.
#[inline]
fn repeat(out: &mut Vec<u8>, back: usize, len: usize) {
    let from = out.len() - back;
    if back >= len {
        out.extend_from_within(from..from + len);
        return;
    }
    let mut left = len;
    while left > 0 {
        // What is there repeats itself, so ever longer runs do.
        let n = left.min(out.len() - from);
        out.extend_from_within(from..from + n);
        left -= n;
    }
}

/// The little-endian word at `at`, with zeros past the end.
#[inline]
pub(crate) fn word(b: &[u8], at: usize) -> u64 {
    if let Some(w) = b.get(at..).and_then(|b| b.first_chunk::<8>()) {
        return u64::from_le_bytes(*w);
    }
    let mut w = [0; 8];
    for (w, &b) in w.iter_mut().zip(b.get(at..).unwrap_or(&[])) {
        *w = b;
    }
    u64::from_le_bytes(w)
}

/// Little-endian number of the first `n ≤ 8` bytes of `b`, which it takes.
pub(crate) fn take(b: &mut &[u8], n: usize) -> Option<u64> {
    let (head, rest) = b.split_at_checked(n)?;
    *b = rest;
    Some(word(head, 0))
}
