//! Runs of equal values and packed bits, and packed differences.

use super::thrift::{varint, zigzag};
use super::BAD;
use crate::codec::word;
use crate::error::Result;

/// Unpacks numbers of `width ≤ 32` bits, one after another from the
/// lowest bit of the first byte on. Bits past the end are zeros.
fn unpack(b: &[u8], bit: usize, width: u32, out: &mut [u32]) {
    let w = width as usize;
    let mask = (1u64 << width) - 1;
    let (at, off) = (bit / 8, bit % 8);
    if off == 0 {
        // Eight take whole bytes.
        let (eights, _) = out.as_chunks_mut::<8>();
        let n = eights.len();
        let all = b.get(at..).filter(|b| b.len() >= n * w + 8);
        if let Some(b) = all {
            for (o, b) in eights.iter_mut().zip(b.windows(w + 8).step_by(w.max(1))) {
                for (i, o) in o.iter_mut().enumerate() {
                    let k = i * w;
                    *o = (word(b, k / 8) >> (k % 8) & mask) as u32;
                }
            }
            for (i, o) in out.iter_mut().enumerate().skip(8 * n) {
                let k = i * w;
                *o = (word(b, k / 8) >> (k % 8) & mask) as u32;
            }
            return;
        }
    }
    for (i, o) in out.iter_mut().enumerate() {
        let k = bit + i * w;
        *o = (word(b, k / 8) >> (k % 8) & mask) as u32;
    }
}

#[derive(Clone, Copy)]
enum Run {
    Same(u32),
    /// From this bit on.
    Packed(usize),
}

/// A sequence of runs of one value or of packed bits.
#[derive(Clone, Copy)]
pub(super) struct Hybrid {
    at: usize,
    end: usize,
    width: u32,
    run: Run,
    left: usize,
}

impl Hybrid {
    /// The runs in bytes `at..end` of a page, of values of `width` bits.
    pub fn new(at: usize, end: usize, width: u32) -> Result<Self> {
        if width > 32 {
            return Err(BAD);
        }
        Ok(Self {
            at,
            end,
            width,
            run: Run::Same(0),
            left: 0,
        })
    }

    /// Goes to the next run that has values if the last is over.
    fn more(&mut self, page: &[u8]) -> Result<()> {
        while self.left == 0 {
            if self.at >= self.end {
                return Err(BAD);
            }
            let page = page.get(..self.end).ok_or(BAD)?;
            let (h, at) = varint(page, self.at)?;
            let n = usize::try_from(h >> 1).map_err(|_| BAD)?;
            if h & 1 == 0 {
                let bytes = self.width.div_ceil(8) as usize;
                if at + bytes > self.end {
                    return Err(BAD);
                }
                let v = word(page, at) & ((1u64 << self.width) - 1);
                self.run = Run::Same(v as u32);
                self.left = n;
                self.at = at + bytes;
            } else {
                // Some writers cut the padding of the last group off.
                let have = self.end - at;
                let bytes = n.saturating_mul(self.width as usize).min(have);
                self.run = Run::Packed(8 * at);
                self.left = if self.width == 0 {
                    n.saturating_mul(8)
                } else {
                    n.saturating_mul(8).min(8 * bytes / self.width as usize)
                };
                self.at = at + bytes;
            }
        }
        Ok(())
    }

    /// The value of the run that is next and up to `n` values it has left,
    /// if it is one of the same value.
    pub fn same(&mut self, page: &[u8], n: usize) -> Result<Option<(u32, usize)>> {
        self.more(page)?;
        match self.run {
            Run::Same(v) => {
                let n = n.min(self.left);
                self.left -= n;
                Ok(Some((v, n)))
            }
            Run::Packed(_) => Ok(None),
        }
    }

    /// The next up to `out.len()` values; at least one.
    pub fn some(&mut self, page: &[u8], out: &mut [u32]) -> Result<usize> {
        self.more(page)?;
        let n = out.len().min(self.left);
        let out = &mut out[..n];
        match &mut self.run {
            Run::Same(v) => out.fill(*v),
            Run::Packed(bit) => {
                unpack(page, *bit, self.width, out);
                *bit += n * self.width as usize;
            }
        }
        self.left -= n;
        Ok(n)
    }

    /// The next `out.len()` values.
    pub fn fill(&mut self, page: &[u8], mut out: &mut [u32]) -> Result<()> {
        while !out.is_empty() {
            let n = self.some(page, out)?;
            out = &mut out[n..];
        }
        Ok(())
    }
}

/// Integers stored as packed differences.
#[derive(Clone, Copy)]
pub(super) struct Delta {
    at: usize,
    /// Values left, the next of them, and what is in a miniblock.
    left: usize,
    value: u64,
    mini: usize,
    minis: usize,
    /// The least difference of the block, and its miniblocks left: where
    /// their widths are, and where the next miniblock is.
    least: u64,
    widths: (usize, usize),
    /// Of the miniblock: the bit it is at, its width and values left.
    bit: usize,
    width: u32,
    have: usize,
}

impl Delta {
    /// The integers whose header is at `at` in the page.
    pub fn new(page: &[u8], at: usize) -> Result<Self> {
        let (block, at) = varint(page, at)?;
        let (minis, at) = varint(page, at)?;
        let (count, at) = varint(page, at)?;
        let (first, at) = varint(page, at)?;
        let size = |v: u64| usize::try_from(v).map_err(|_| BAD);
        let (block, minis, left) = (size(block)?, size(minis)?, size(count)?);
        let ok = block > 0
            && block.is_multiple_of(128)
            && block <= 1 << 24
            && minis > 0
            && block.is_multiple_of(minis)
            && (block / minis).is_multiple_of(32);
        if !ok {
            return Err(BAD);
        }
        Ok(Self {
            at,
            left,
            value: zigzag(first).cast_unsigned(),
            mini: block / minis,
            minis,
            least: 0,
            widths: (0, 0),
            bit: 0,
            width: 0,
            have: 0,
        })
    }

    pub fn left(&self) -> usize {
        self.left
    }

    /// Opens the next miniblock.
    fn more(&mut self, page: &[u8]) -> Result<()> {
        if self.widths.1 == 0 {
            let (least, at) = varint(page, self.at)?;
            self.least = zigzag(least).cast_unsigned();
            if self.minis > page.len() - at {
                return Err(BAD);
            }
            self.widths = (at, self.minis);
            self.at = at + self.minis;
        }
        self.width = u32::from(page[self.widths.0]);
        self.widths = (self.widths.0 + 1, self.widths.1 - 1);
        let bytes = self.mini / 8 * self.width as usize;
        // The last miniblock may be cut short.
        let need = (self.mini.min(self.left - 1) * self.width as usize).div_ceil(8);
        if self.width > 64 || need > page.len() - self.at {
            return Err(BAD);
        }
        self.bit = 8 * self.at;
        self.have = self.mini;
        self.at = (self.at + bytes).min(page.len());
        Ok(())
    }

    /// The next `out.len()` integers.
    pub fn fill(&mut self, page: &[u8], mut out: &mut [i64]) -> Result<()> {
        if out.len() > self.left {
            return Err(BAD);
        }
        let mut gaps = [0u32; 256];
        while !out.is_empty() {
            if self.have == 0 {
                // The last value has no difference after it.
                if self.left == 1 {
                    out[0] = self.value.cast_signed();
                    self.left = 0;
                    return Ok(());
                }
                self.more(page)?;
            }
            let n = out.len().min(self.have).min(gaps.len());
            let (now, rest) = out.split_at_mut(n);
            out = rest;
            // The last of all is followed by none, and reads what is there.
            if self.width <= 32 {
                let gaps = &mut gaps[..n];
                unpack(page, self.bit, self.width, gaps);
                for (o, &g) in now.iter_mut().zip(&*gaps) {
                    *o = self.value.cast_signed();
                    self.value = self.value.wrapping_add(self.least).wrapping_add(g.into());
                }
            } else {
                for (i, o) in now.iter_mut().enumerate() {
                    let k = self.bit + i * self.width as usize;
                    let (at, off) = (k / 8, k % 8);
                    let mut g = word(page, at) >> off;
                    if off > 0 {
                        g |= word(page, at + 8) << (64 - off);
                    }
                    g &= u64::MAX >> (64 - self.width);
                    *o = self.value.cast_signed();
                    self.value = self.value.wrapping_add(self.least).wrapping_add(g);
                }
            }
            self.bit += n * self.width as usize;
            self.have -= n;
            self.left -= n;
        }
        Ok(())
    }

    /// Where what follows all of the integers begins.
    pub fn end(mut self, page: &[u8]) -> Result<usize> {
        while self.left > 1 {
            self.more(page)?;
            self.left -= self.mini.min(self.left - 1);
        }
        Ok(self.at)
    }
}
