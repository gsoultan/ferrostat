use super::{repeat, room, take, word, LARGE};
use crate::error::{Result, StatError};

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
pub fn zstd(mut src: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    let end = out.len().saturating_add(limit);
    let mut d = Box::new(Decoder::new());
    while !src.is_empty() {
        match take(&mut src, 4).ok_or(BAD)? {
            0xfd2f_b528 => d.frame(&mut src, out, end)?,
            m if m & 0xffff_fff0 == 0x184d_2a50 => {
                let n = take(&mut src, 4).ok_or(BAD)? as usize;
                src = src.get(n..).ok_or(BAD)?;
            }
            _ => return Err(BAD),
        }
    }
    Ok(())
}

/// Bits read from the end of a stream to its start. Those before the start
/// are zeros, and `at` counts them as negative.
struct Back<'a> {
    b: &'a [u8],
    at: i64,
}

impl<'a> Back<'a> {
    fn new(b: &'a [u8]) -> Result<Self> {
        // The highest bit that is set ends the stream.
        let &last = b.last().filter(|&&l| l != 0).ok_or(BAD)?;
        let at = 8 * b.len().cast_signed() as i64 - 1 - i64::from(last.leading_zeros());
        Ok(Self { b, at })
    }

    /// The `n ≤ 56` bits from `at` on.
    #[inline]
    fn peek(&self, at: i64, n: u32) -> u64 {
        let mask = (1 << n) - 1;
        if at >= 0 {
            return word(self.b, (at >> 3) as usize) >> (at & 7) & mask;
        }
        if at <= -56 {
            return 0;
        }
        word(self.b, 0) << -at & mask
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u64 {
        self.at -= i64::from(n);
        self.peek(self.at, n)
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

/// What a frame keeps from one block to the next.
struct Decoder {
    /// Literals by the next bits: a symbol and the bits of its code. Of
    /// `1 << huffman`, 0 if there is no table.
    codes: [[u8; 2]; 1 << 11],
    huffman: u32,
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
            codes: [[0; 2]; 1 << 11],
            huffman: 0,
            tables: [const { Fse::new() }; 3],
            known: [false; 3],
            recent: [1, 4, 8],
            literals: Vec::new(),
        }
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
        self.huffman = 0;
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
        } else if self.huffman == 0 {
            return Err(BAD);
        }
        room(&mut self.literals, len)?;
        self.literals.resize(len, 0);
        let mut lit = &mut self.literals[..];
        let part = if form == 0 { len } else { len.div_ceil(4) };
        let sizes = if form == 0 {
            [b.len(), 0, 0, 0]
        } else {
            let w = take(&mut b, 6).ok_or(BAD)? as usize;
            let s = [w & 0xffff, w >> 16 & 0xffff, w >> 32 & 0xffff];
            let last = b.len().checked_sub(s.iter().sum()).ok_or(BAD)?;
            [s[0], s[1], s[2], last]
        };
        for &n in &sizes[..if form == 0 { 1 } else { 4 }] {
            let (s, more) = b.split_at_checked(n).ok_or(BAD)?;
            b = more;
            let (dst, more) = lit.split_at_mut(part.min(lit.len()));
            lit = more;
            decode(&self.codes[..1 << self.huffman], self.huffman, s, dst)?;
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
                let len = 1 << (l - 1);
                self.codes[at..at + len].fill([s as u8, bits as u8 + 1 - l]);
                at += len;
            }
        }
        self.huffman = bits;
        Ok(rest)
    }

    /// Decodes a block of up to `left` bytes of a frame that began at
    /// `start`.
    fn block(&mut self, src: &[u8], out: &mut Vec<u8>, start: usize, left: usize) -> Result<()> {
        let mut src = self.literals(src)?;
        room(out, left)?;
        let end = out.len() + left;
        let first = take(&mut src, 1).ok_or(BAD)? as usize;
        let count = match first {
            0..=127 => first,
            128..=254 => (first - 128) << 8 | take(&mut src, 1).ok_or(BAD)? as usize,
            _ => take(&mut src, 2).ok_or(BAD)? as usize + 0x7f00,
        };
        let mut lit = &self.literals[..];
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
                let (l, o, m) = (tl.states[sl], to.states[so], tm.states[sm]);
                let code = u32::from(o.symbol);
                let v = (1usize << code) + b.bits(code) as usize;
                let (base, n) = MATCHES[usize::from(m.symbol)];
                let (base2, n2) = LITERALS[usize::from(l.symbol)];
                let both = b.bits(u32::from(n + n2));
                let ml = base as usize + (both >> n2) as usize;
                let ll = base2 as usize + (both & ((1 << n2) - 1)) as usize;
                if i + 1 < count {
                    let n = u32::from(l.bits + m.bits + o.bits);
                    let v = b.bits(n);
                    let low = |v: u64, n: u8| (v & ((1 << n) - 1)) as usize;
                    sl = usize::from(l.next) + low(v >> (m.bits + o.bits), l.bits);
                    sm = usize::from(m.next) + low(v >> o.bits, m.bits);
                    so = usize::from(o.next) + low(v, o.bits);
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
                let (now, rest) = lit.split_at_checked(ll).ok_or(BAD)?;
                lit = rest;
                if ll + ml > end - out.len() {
                    return Err(BAD);
                }
                out.extend_from_slice(now);
                if back == 0 || back > out.len() - start {
                    return Err(BAD);
                }
                repeat(out, back, ml);
            }
            if b.at != 0 {
                return Err(BAD);
            }
        } else if !src.is_empty() {
            return Err(BAD);
        }
        if lit.len() > end - out.len() {
            return Err(BAD);
        }
        out.extend_from_slice(lit);
        Ok(())
    }
}

/// Decodes a stream of literals with codes of up to `bits` bits.
fn decode(codes: &[[u8; 2]], bits: u32, src: &[u8], dst: &mut [u8]) -> Result<()> {
    let mut b = Back::new(src)?;
    let mask = codes.len() - 1;
    let (fours, rest) = dst.as_chunks_mut::<4>();
    for d in fours {
        // The next 44 bits, the first at the top.
        let w = b.peek(b.at - 44, 44);
        let mut have = 44;
        for d in d {
            let [s, n] = codes[(w >> (have - bits)) as usize & mask];
            *d = s;
            have -= u32::from(n);
        }
        b.at -= i64::from(44 - have);
    }
    for d in rest {
        let [s, n] = codes[b.peek(b.at - i64::from(bits), bits) as usize & mask];
        *d = s;
        b.at -= i64::from(n);
    }
    if b.at == 0 {
        Ok(())
    } else {
        Err(BAD)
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
