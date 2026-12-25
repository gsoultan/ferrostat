use super::{put, repeat, room, word, LARGE};
use crate::error::{Result, StatError};

const BAD: StatError = StatError::InvalidParameter("malformed Snappy data");

/// Appends the content of the Snappy block `src` (the raw format, without
/// frames) to `out`, which may grow by `limit` bytes.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if the block is malformed or holds more
/// than `limit` bytes.
pub fn snappy(src: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    let (mut size, mut at) = (0u64, 0);
    loop {
        let &b = src.get(at).ok_or(BAD)?;
        if at > 4 {
            return Err(BAD);
        }
        size |= u64::from(b & 0x7f) << (7 * at);
        at += 1;
        if b < 0x80 {
            break;
        }
    }
    let size = usize::try_from(size).map_err(|_| BAD)?;
    if size > limit {
        return Err(LARGE);
    }
    // Three bytes stand for 64 at most.
    if size / 22 > src.len() {
        return Err(BAD);
    }
    room(out, size)?;
    let start = out.len();
    out.resize(start + size, 0);
    let r = decode(&src[at..], &mut out[start..]);
    if r.is_err() {
        out.truncate(start);
    }
    r
}

fn decode(src: &[u8], out: &mut [u8]) -> Result<()> {
    let (mut at, mut to) = (0, 0);
    while at < src.len() {
        let tag = src[at];
        at += 1;
        let next = word(src, at);
        if tag & 3 == 0 {
            let mut len = usize::from(tag >> 2) + 1;
            if len > 60 {
                let n = len - 60;
                len = ((next & (u64::MAX >> (64 - 8 * n))) as usize).saturating_add(1);
                at += n;
            }
            if at > src.len() || len > src.len() - at || len > out.len() - to {
                return Err(BAD);
            }
            put(out, to, src, at, len);
            at += len;
            to += len;
            continue;
        }
        let (len, back, n) = match tag & 3 {
            1 => (
                usize::from(tag >> 2 & 7) + 4,
                usize::from(tag >> 5) << 8 | (next & 0xff) as usize,
                1,
            ),
            2 => (usize::from(tag >> 2) + 1, (next & 0xffff) as usize, 2),
            _ => (usize::from(tag >> 2) + 1, (next & 0xffff_ffff) as usize, 4),
        };
        at += n;
        if at > src.len() || back == 0 || back > to || len > out.len() - to {
            return Err(BAD);
        }
        repeat(out, to, back, len);
        to += len;
    }
    if to == out.len() {
        Ok(())
    } else {
        Err(BAD)
    }
}
