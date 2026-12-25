use super::{put, repeat, room, take, word, LARGE};
use crate::error::{Result, StatError};
use std::cell::Cell;

const BAD: StatError = StatError::InvalidParameter("malformed Zstandard data");
const DICTIONARY: StatError = StatError::InvalidParameter("Zstandard data that needs a dictionary");
/// The most a block holds.
const BLOCK: usize = 1 << 17;

/// Appends the content of the Zstandard frames in `src` to `out`, which may
/// grow by `limit` bytes. Checksums are verified and skippable frames
/// passed over.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] if a frame is malformed or needs a
/// dictionary, or there are more than `limit` bytes.
pub fn zstd(src: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    // Its tables are kept for the thread's next call.
    let mut d = SPARE
        .try_with(Cell::take)
        .ok()
        .flatten()
        .unwrap_or_else(|| Box::new(Decoder::new()));
    let r = d.frames(src, out, out.len().saturating_add(limit));
    let _ = SPARE.try_with(|s| s.set(Some(d)));
    r
}

thread_local! {
    static SPARE: Cell<Option<Box<Decoder>>> = const { Cell::new(None) };
}

/// Bits read from the end of a stream to its start. Those before the start
/// are zeros, and `at` counts them as negative.
struct Back<'a> {
    b: &'a [u8],
    /// The bits not taken yet.
    at: i64,
    /// The next of them, from the top: at least 56 after a `fill`.
    next: u64,
}

impl<'a> Back<'a> {
    fn new(b: &'a [u8]) -> Result<Self> {
        // The highest bit that is set ends the stream.
        let &last = b.last().filter(|&&l| l != 0).ok_or(BAD)?;
        let at = 8 * b.len().cast_signed() as i64 - 1 - i64::from(last.leading_zeros());
        let mut b = Self { b, at, next: 0 };
        b.fill();
        Ok(b)
    }

    #[inline(always)]
    fn fill(&mut self) {
        let at = self.at as usize;
        if self.at >= 64 {
            let w = word(self.b, (at >> 3) - 7);
            self.next = w << (8 - (at & 7));
        } else {
            self.next = match self.at {
                1.. => word(self.b, 0) << (64 - at),
                _ => 0,
            };
        }
    }

    /// The next `n < 56` bits, of those that `fill` made ready.
    #[inline(always)]
    fn bits(&mut self, n: u32) -> u64 {
        let v = self.next >> 1 >> (63 - n);
        self.next <<= n;
        self.at -= i64::from(n);
        v
    }
}

/// What a state of a table stands for, and how to get to the next.
#[derive(Clone, Copy, Default)]
struct State {
    symbol: u8,
    bits: u8,
    next: u16,
}

/// A finite state entropy table of up to `1 << 9` states.
struct Fse {
    log: u32,
    states: [State; 512],
}

impl Fse {
    const fn new() -> Self {
        Self {
            log: 0,
            states: [State {
                symbol: 0,
                bits: 0,
                next: 0,
            }; 512],
        }
    }

    /// A table that always gives `symbol`.
    fn single(&mut self, symbol: u8) {
        self.log = 0;
        self.states[0] = State {
            symbol,
            bits: 0,
            next: 0,
        };
    }

    /// Builds the table of `1 << log` states from how many of them each
    /// symbol has; −1 stands for less than one.
    fn build(&mut self, log: u32, counts: &[i16]) -> Result<()> {
        self.log = log;
        let size = 1usize << log;
        let states = &mut self.states[..size];
        let mut next = [0u16; 256];
        let mut high = size;
        for (s, (&c, next)) in counts.iter().zip(&mut next).enumerate() {
            *next = c.unsigned_abs();
            if c == -1 {
                high = high.checked_sub(1).ok_or(BAD)?;
                states[high].symbol = s as u8;
            }
        }
        let (step, mut at) = ((size >> 1) + (size >> 3) + 3, 0);
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                if at >= high {
                    return Err(BAD);
                }
                states[at].symbol = s as u8;
                loop {
                    at = (at + step) & (size - 1);
                    if at < high || at == 0 {
                        break;
                    }
                }
            }
        }
        if at != 0 {
            return Err(BAD);
        }
        for s in states {
            let n = &mut next[usize::from(s.symbol)];
            let bits = log - n.checked_ilog2().ok_or(BAD)?;
            s.bits = bits as u8;
            s.next = ((usize::from(*n) << bits) - size) as u16;
            *n += 1;
        }
        Ok(())
    }

    /// Reads a table's description, of symbols up to `most` and `1 << log`
    /// states at the most. Returns what follows it.
    fn read<'a>(&mut self, src: &'a [u8], most: usize, log: u32) -> Result<&'a [u8]> {
        let mut at = 4usize;
        let get = |at: usize, n: u32| (word(src, at / 8) >> (at % 8)) as u32 & ((1 << n) - 1);
        let l = get(0, 4) + 5;
        if l > log {
            return Err(BAD);
        }
        let mut counts = [0i16; 256];
        let (mut left, mut s) = (1i32 << l, 0);
        while left > 0 {
            if s > most || at > 8 * src.len() {
                return Err(BAD);
            }
            let bits = (left + 1).ilog2() + 1;
            let mut v = get(at, bits).cast_signed();
            at += bits as usize;
            let low = (1 << (bits - 1)) - 1;
            let few = (1 << bits) - 1 - (left + 1);
            if v & low < few {
                // One bit less names it.
                at -= 1;
                v &= low;
            } else if v > low {
                v -= few;
            }
            let c = v - 1;
            left -= c.abs();
            counts[s] = c as i16;
            s += 1;
            if c == 0 {
                loop {
                    let n = get(at, 2);
                    at += 2;
                    s += n as usize;
                    if n < 3 || s > most {
                        break;
                    }
                }
            }
        }
        if left != 0 || s > most + 1 {
            return Err(BAD);
        }
        self.build(l, &counts[..s])?;
        src.get(at.div_ceil(8)..).ok_or(BAD)
    }
}

/// The values that the codes of lengths start at, and their extra bits.
const LITERALS: [(u32, u8); 36] = {
    let mut t = [(0, 0); 36];
    let bits = [
        1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    ];
    let (mut i, mut v) = (0, 0);
    while i < 36 {
        let b = if i < 16 { 0 } else { bits[i - 16] };
        t[i] = (v, b);
        v += 1 << b;
        i += 1;
    }
    t
};
const MATCHES: [(u32, u8); 53] = {
    let mut t = [(0, 0); 53];
    let bits = [
        1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    ];
    let (mut i, mut v) = (0, 3);
    while i < 53 {
        let b = if i < 32 { 0 } else { bits[i - 32] };
        t[i] = (v, b);
        v += 1 << b;
        i += 1;
    }
    t
};

/// The tables that need no description: of literal lengths, offsets and
/// match lengths.
const GIVEN: [(u32, &[i16]); 3] = [
    (
        6,
        &[
            4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1,
            1, 1, 1, -1, -1, -1, -1,
        ],
    ),
    (
        5,
        &[
            1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1,
            -1,
        ],
    ),
    (
        6,
        &[
            1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
        ],
    ),
];
/// The last symbol of each, and the most states a description may give.
const MOST: [(usize, u32); 3] = [(35, 9), (31, 8), (52, 9)];

/// Entries of the table of literals.
const CODES: usize = 1 << 11;
const SHIFT: u32 = 64 - 11;

/// What a frame keeps from one block to the next.
struct Decoder {
    /// Literals by the next bits: a symbol times 256 plus the bits of its code, and
    /// whether there are any.
    codes: [u16; CODES],
    huffman: bool,
    /// Of literal lengths, offsets and match lengths, and whether they are
    /// there.
    tables: [Fse; 3],
    known: [bool; 3],
    recent: [usize; 3],
    literals: Vec<u8>,
}

impl Decoder {
    fn new() -> Self {
        Self {
            codes: [0; CODES],
            huffman: false,
            tables: [const { Fse::new() }; 3],
            known: [false; 3],
            recent: [1, 4, 8],
            literals: Vec::new(),
        }
    }

    fn frames(&mut self, mut src: &[u8], out: &mut Vec<u8>, end: usize) -> Result<()> {
        while !src.is_empty() {
            match take(&mut src, 4).ok_or(BAD)? {
                0xfd2f_b528 => self.frame(&mut src, out, end)?,
                m if m & 0xffff_fff0 == 0x184d_2a50 => {
                    let n = take(&mut src, 4).ok_or(BAD)? as usize;
                    src = src.get(n..).ok_or(BAD)?;
                }
                _ => return Err(BAD),
            }
        }
        Ok(())
    }

    fn frame(&mut self, src: &mut &[u8], out: &mut Vec<u8>, end: usize) -> Result<()> {
        let mut byte = |n| take(src, n).ok_or(BAD);
        let head = byte(1)?;
        let single = head >> 5 & 1 == 1;
        if head >> 3 & 1 == 1 {
            return Err(BAD);
        }
        if !single {
            byte(1)?; // the window, which is all of the output here
        }
        if byte([0, 1, 2, 4][(head & 3) as usize])? != 0 {
            return Err(DICTIONARY);
        }
        let size = match head >> 6 {
            0 if single => Some(byte(1)?),
            0 => None,
            1 => Some(byte(2)? + 256),
            2 => Some(byte(4)?),
            _ => Some(byte(8)?),
        };
        let start = out.len();
        if size.is_some_and(|s| s > (end - start) as u64) {
            return Err(LARGE);
        }
        self.huffman = false;
        self.known = [false; 3];
        self.recent = [1, 4, 8];
        loop {
            let h = take(src, 3).ok_or(BAD)? as usize;
            let n = h >> 3;
            let left = (end - out.len()).min(BLOCK);
            if n > BLOCK {
                return Err(BAD);
            }
            match h >> 1 & 3 {
                kind @ (0 | 1) => {
                    if n > left {
                        return Err(LARGE);
                    }
                    room(out, n)?;
                    if kind == 0 {
                        let (b, rest) = src.split_at_checked(n).ok_or(BAD)?;
                        out.extend_from_slice(b);
                        *src = rest;
                    } else {
                        let v = take(src, 1).ok_or(BAD)?;
                        out.resize(out.len() + n, v as u8);
                    }
                }
                2 => {
                    let (b, rest) = src.split_at_checked(n).ok_or(BAD)?;
                    *src = rest;
                    self.block(b, out, start, left)?;
                }
                _ => return Err(BAD),
            }
            if h & 1 == 1 {
                break;
            }
        }
        if size.is_some_and(|s| s != (out.len() - start) as u64) {
            return Err(BAD);
        }
        if head >> 2 & 1 == 1 {
            let sum = take(src, 4).ok_or(BAD)?;
            if sum != xxh64(&out[start..]) & 0xffff_ffff {
                return Err(BAD);
            }
        }
        Ok(())
    }

    /// Reads the literals of a block. Returns what follows them.
    fn literals<'a>(&mut self, src: &'a [u8]) -> Result<&'a [u8]> {
        let &first = src.first().ok_or(BAD)?;
        let (kind, form) = (first & 3, first >> 2 & 3);
        self.literals.clear();
        if kind < 2 {
            let (n, len) = match form {
                0 | 2 => (1, usize::from(first >> 3)),
                1 => (2, (word(src, 0) & 0xffff) as usize >> 4),
                _ => (3, (word(src, 0) & 0xff_ffff) as usize >> 4),
            };
            let rest = src.get(n..).ok_or(BAD)?;
            if len > BLOCK {
                return Err(BAD);
            }
            room(&mut self.literals, len)?;
            return if kind == 0 {
                let (b, rest) = rest.split_at_checked(len).ok_or(BAD)?;
                self.literals.extend_from_slice(b);
                Ok(rest)
            } else {
                let (&v, rest) = rest.split_first().ok_or(BAD)?;
                self.literals.resize(len, v);
                Ok(rest)
            };
        }
        let (n, bits) = [(3, 10), (3, 10), (4, 14), (5, 18)][usize::from(form)];
        let w = word(src, 0) >> 4;
        let mask = (1 << bits) - 1;
        let (len, packed) = ((w & mask) as usize, (w >> bits & mask) as usize);
        let src = src.get(n..).ok_or(BAD)?;
        let (mut b, rest) = src.split_at_checked(packed).ok_or(BAD)?;
        if len > BLOCK {
            return Err(BAD);
        }
        if kind == 2 {
            b = self.weights(b)?;
        } else if !self.huffman {
            return Err(BAD);
        }
        room(&mut self.literals, len)?;
        self.literals.resize(len, 0);
        let mut lit = &mut self.literals[..];
        if form == 0 {
            one(&self.codes, &mut Back::new(b)?, lit)?;
            return Ok(rest);
        }
        let part = len.div_ceil(4);
        let w = take(&mut b, 6).ok_or(BAD)? as usize;
        let mut cut = |n: usize| {
            let (s, more) = b.split_at_checked(n).ok_or(BAD)?;
            b = more;
            Back::new(s)
        };
        let mut s = [
            cut(w & 0xffff)?,
            cut(w >> 16 & 0xffff)?,
            cut(w >> 32 & 0xffff)?,
            Back::new(b)?,
        ];
        let mut parts = [0; 4].map(|_| {
            let n = part.min(lit.len());
            let (dst, more) = std::mem::take(&mut lit).split_at_mut(n);
            lit = more;
            dst
        });
        four(&self.codes, &mut s, &mut parts);
        for (s, dst) in s.iter_mut().zip(parts) {
            one(&self.codes, s, dst)?;
        }
        Ok(rest)
    }

    /// Reads the table of the literals' codes. Returns what follows it.
    fn weights<'a>(&mut self, src: &'a [u8]) -> Result<&'a [u8]> {
        let (&h, src) = src.split_first().ok_or(BAD)?;
        let h = usize::from(h);
        let mut w = [0u8; 256];
        let mut n = 0;
        let rest;
        if h >= 128 {
            n = h - 127;
            let (b, r) = src.split_at_checked(n.div_ceil(2)).ok_or(BAD)?;
            for (i, w) in w[..n].iter_mut().enumerate() {
                *w = b[i / 2] >> (4 * (1 - i % 2)) & 15;
            }
            rest = r;
        } else {
            let (b, r) = src.split_at_checked(h).ok_or(BAD)?;
            rest = r;
            let mut t = Fse::new();
            let mut b = Back::new(t.read(b, 255, 6)?)?;
            let mut s = [b.bits(t.log) as usize, b.bits(t.log) as usize];
            if b.at < 0 {
                return Err(BAD);
            }
            // Two states in turns, until one finds no bits.
            for i in 0.. {
                let st = t.states[s[i % 2]];
                if n > 253 {
                    return Err(BAD);
                }
                w[n] = st.symbol;
                n += 1;
                b.fill();
                s[i % 2] = usize::from(st.next) + b.bits(u32::from(st.bits)) as usize;
                if b.at < 0 {
                    w[n] = t.states[s[1 - i % 2]].symbol;
                    n += 1;
                    break;
                }
            }
        }
        // The last symbol takes what the others leave of a power of two.
        let mut sum = 0u32;
        for &w in &w[..n] {
            if w > 11 {
                return Err(BAD);
            }
            sum += (1 << w) >> 1;
        }
        let bits = sum.checked_ilog2().ok_or(BAD)? + 1;
        let left = (1 << bits) - sum;
        if bits > 11 || !left.is_power_of_two() {
            return Err(BAD);
        }
        w[n] = left.ilog2() as u8 + 1;
        n += 1;
        let mut at = 0;
        for l in 1..=bits as u8 {
            for (s, _) in w[..n].iter().enumerate().filter(|(_, &w)| w == l) {
                let len = CODES >> bits << (l - 1);
                self.codes[at..at + len].fill((s as u16) << 8 | (bits as u16 + 1 - u16::from(l)));
                at += len;
            }
        }
        self.huffman = true;
        Ok(rest)
    }

    /// Decodes a block of up to `left` bytes of a frame that began at
    /// `start`.
    fn block(&mut self, src: &[u8], out: &mut Vec<u8>, start: usize, left: usize) -> Result<()> {
        let mut src = self.literals(src)?;
        let first = take(&mut src, 1).ok_or(BAD)? as usize;
        let count = match first {
            0..=127 => first,
            128..=254 => (first - 128) << 8 | take(&mut src, 1).ok_or(BAD)? as usize,
            _ => take(&mut src, 2).ok_or(BAD)? as usize + 0x7f00,
        };
        let lit = &self.literals[..];
        // All that a block may hold, cut to what it does.
        let mut at = out.len();
        let end = at + left;
        room(out, left)?;
        out.resize(end, 0);
        let mut taken = 0;
        if count > 0 {
            let modes = take(&mut src, 1).ok_or(BAD)?;
            if modes & 3 != 0 {
                return Err(BAD);
            }
            for (i, t) in self.tables.iter_mut().enumerate() {
                match modes >> (6 - 2 * i) & 3 {
                    0 => t.build(GIVEN[i].0, GIVEN[i].1)?,
                    1 => {
                        let s = take(&mut src, 1).ok_or(BAD)?;
                        if s as usize > MOST[i].0 {
                            return Err(BAD);
                        }
                        t.single(s as u8);
                    }
                    2 => src = t.read(src, MOST[i].0, MOST[i].1)?,
                    _ if self.known[i] => {}
                    _ => return Err(BAD),
                }
                self.known[i] = true;
            }
            let mut b = Back::new(src)?;
            let [tl, to, tm] = &self.tables;
            let mut sl = b.bits(tl.log) as usize;
            let mut so = b.bits(to.log) as usize;
            let mut sm = b.bits(tm.log) as usize;
            for i in 0..count {
                let (l, o, m) = (
                    tl.states[sl & 511],
                    to.states[so & 511],
                    tm.states[sm & 511],
                );
                b.fill();
                let code = u32::from(o.symbol) & 31;
                let v = (1usize << code) + b.bits(code) as usize;
                let (base, n) = MATCHES[usize::from(m.symbol)];
                let (base2, n2) = LITERALS[usize::from(l.symbol)];
                if code + u32::from(n + n2) > 56 {
                    b.fill();
                }
                let ml = base as usize + b.bits(n.into()) as usize;
                let ll = base2 as usize + b.bits(n2.into()) as usize;
                if i + 1 < count {
                    // Up to 26 bits for the states.
                    if code + u32::from(n + n2) > 30 {
                        b.fill();
                    }
                    sl = usize::from(l.next) + b.bits(l.bits.into()) as usize;
                    sm = usize::from(m.next) + b.bits(m.bits.into()) as usize;
                    so = usize::from(o.next) + b.bits(o.bits.into()) as usize;
                }
                let r = &mut self.recent;
                let back = if v > 3 {
                    *r = [v - 3, r[0], r[1]];
                    v - 3
                } else {
                    // One of the last three, or one less than the last.
                    let i = if ll == 0 { v } else { v - 1 };
                    let back = if i == 3 { r[0].wrapping_sub(1) } else { r[i] };
                    match i {
                        0 => {}
                        1 => *r = [back, r[0], r[2]],
                        _ => *r = [back, r[0], r[1]],
                    }
                    back
                };
                if ll > lit.len() - taken || ll + ml > end - at {
                    return Err(BAD);
                }
                put(out, at, lit, taken, ll);
                taken += ll;
                at += ll;
                if back == 0 || back > at - start {
                    return Err(BAD);
                }
                repeat(out, at, back, ml);
                at += ml;
            }
            if b.at != 0 {
                return Err(BAD);
            }
        } else if !src.is_empty() {
            return Err(BAD);
        }
        let lit = &lit[taken..];
        if lit.len() > end - at {
            return Err(BAD);
        }
        out[at..at + lit.len()].copy_from_slice(lit);
        out.truncate(at + lit.len());
        Ok(())
    }
}

/// Decodes a stream of literals.
fn one(codes: &[u16; CODES], b: &mut Back<'_>, dst: &mut [u8]) -> Result<()> {
    for d in dst.chunks_mut(5) {
        b.fill();
        for d in d {
            let e = codes[(b.next >> SHIFT) as usize];
            *d = (e >> 8) as u8;
            b.bits(u32::from(e & 63));
        }
    }
    if b.at == 0 {
        Ok(())
    } else {
        Err(BAD)
    }
}

/// The literal whose code is at the top of `w`, which it leaves.
#[inline(always)]
fn next(codes: &[u16; CODES], w: &mut u64, d: &mut u8) {
    let e = codes[(*w >> SHIFT) as usize];
    // The symbol is above the bits that count.
    *w = w.wrapping_shl(e.into());
    *d = (e >> 8) as u8;
}

/// Decodes what it can of four streams side by side, which a processor
/// does at the same time.
fn four(codes: &[u16; CODES], s: &mut [Back<'_>; 4], dst: &mut [&mut [u8]; 4]) {
    let mut n = usize::MAX;
    for (s, d) in s.iter().zip(&*dst) {
        // Each step takes up to 55 bits.
        n = n.min(d.len() / 5).min((s.at.max(64) - 64) as usize / 55);
    }
    {
        let [a, b, c, d] = &mut *dst;
        let all = a.as_chunks_mut::<5>().0[..n]
            .iter_mut()
            .zip(&mut b.as_chunks_mut::<5>().0[..n])
            .zip(&mut c.as_chunks_mut::<5>().0[..n])
            .zip(&mut d.as_chunks_mut::<5>().0[..n]);
        let mut at = s.each_ref().map(|s| s.at as usize);
        let src = s.each_ref().map(|s| s.b);
        // The bit under those that are ready tells how many were taken.
        let load = |src: &[u8], at: usize| {
            let mut b = [0; 8];
            b.copy_from_slice(&src[(at >> 3) - 7..][..8]);
            u64::from_le_bytes(b) << (8 - (at & 7)) | 1
        };
        let [mut p, mut q, mut r, mut t] = at;
        for (((a, b), c), d) in all {
            let mut w = load(src[0], p);
            let mut x = load(src[1], q);
            let mut y = load(src[2], r);
            let mut z = load(src[3], t);
            for i in 0..5 {
                next(codes, &mut w, &mut a[i]);
                next(codes, &mut x, &mut b[i]);
                next(codes, &mut y, &mut c[i]);
                next(codes, &mut z, &mut d[i]);
            }
            p -= w.trailing_zeros() as usize;
            q -= x.trailing_zeros() as usize;
            r -= y.trailing_zeros() as usize;
            t -= z.trailing_zeros() as usize;
        }
        at = [p, q, r, t];
        for (s, at) in s.iter_mut().zip(at) {
            s.at = at.cast_signed() as i64;
        }
    }
    for d in dst {
        *d = &mut std::mem::take(d)[5 * n..];
    }
}

/// XXH64 with seed 0.
fn xxh64(b: &[u8]) -> u64 {
    const P: [u64; 5] = [
        0x9e37_79b1_85eb_ca87,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x85eb_ca77_c2b2_ae63,
        0x27d4_eb2f_1656_67c5,
    ];
    let round = |a: u64, v: u64| {
        a.wrapping_add(v.wrapping_mul(P[1]))
            .rotate_left(31)
            .wrapping_mul(P[0])
    };
    let (lines, mut rest) = b.as_chunks::<32>();
    let mut h = P[4];
    if !lines.is_empty() {
        let mut a = [P[0].wrapping_add(P[1]), P[1], 0, 0u64.wrapping_sub(P[0])];
        for l in lines {
            for (a, v) in a.iter_mut().zip(l.as_chunks::<8>().0) {
                *a = round(*a, u64::from_le_bytes(*v));
            }
        }
        h = a[0]
            .rotate_left(1)
            .wrapping_add(a[1].rotate_left(7))
            .wrapping_add(a[2].rotate_left(12))
            .wrapping_add(a[3].rotate_left(18));
        for a in a {
            h = (h ^ round(0, a)).wrapping_mul(P[0]).wrapping_add(P[3]);
        }
    }
    h = h.wrapping_add(b.len() as u64);
    while let Some((v, r)) = rest.split_first_chunk::<8>() {
        h = (h ^ round(0, u64::from_le_bytes(*v)))
            .rotate_left(27)
            .wrapping_mul(P[0])
            .wrapping_add(P[3]);
        rest = r;
    }
    if let Some((v, r)) = rest.split_first_chunk::<4>() {
        h = (h ^ u64::from(u32::from_le_bytes(*v)).wrapping_mul(P[0]))
            .rotate_left(23)
            .wrapping_mul(P[1])
            .wrapping_add(P[2]);
        rest = r;
    }
    for &v in rest {
        h = (h ^ u64::from(v).wrapping_mul(P[4]))
            .rotate_left(11)
            .wrapping_mul(P[0]);
    }
    h = (h ^ h >> 33).wrapping_mul(P[1]);
    h = (h ^ h >> 29).wrapping_mul(P[2]);
    h ^ h >> 32
}
