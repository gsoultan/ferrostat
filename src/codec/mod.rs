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

/// Copies `len` bytes of `src` from `at` on to `out[to..]`. There must be
/// room; a few of the bytes after it may change.
#[inline(always)]
fn put(out: &mut [u8], to: usize, src: &[u8], at: usize, len: usize) {
    if len <= 16 {
        // Copies of a fixed size are cheap.
        let s = src.get(at..).and_then(|s| s.first_chunk::<16>());
        let d = out.get_mut(to..).and_then(|d| d.first_chunk_mut::<16>());
        if let (Some(s), Some(d)) = (s, d) {
            *d = *s;
            return;
        }
    }
    out[to..to + len].copy_from_slice(&src[at..at + len]);
}

/// Writes `len` bytes to `out[to..]`, each a copy of the one `back` before
/// it. There must be room; a few of the bytes after it may change.
#[inline(always)]
fn repeat(out: &mut [u8], to: usize, back: usize, len: usize) {
    let from = to - back;
    if back >= 16 && len <= 64 && to + 64 <= out.len() {
        let mut i = 0;
        while i < len {
            let mut t = [0u8; 16];
            t.copy_from_slice(&out[from + i..from + i + 16]);
            out[to + i..to + i + 16].copy_from_slice(&t);
            i += 16;
        }
        return;
    }
    repeat_long(out, to, back, len);
}

#[inline(never)]
fn repeat_long(out: &mut [u8], to: usize, back: usize, len: usize) {
    let from = to - back;
    if back == 1 {
        let v = out[from];
        out[to..to + len].fill(v);
        return;
    }
    let mut done = 0;
    while done < len {
        // What is there repeats itself, so ever longer runs do.
        let n = (len - done).min(back + done);
        out.copy_within(from..from + n, to + done);
        done += n;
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
