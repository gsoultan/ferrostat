use super::repeat;
use std::io::{Error, ErrorKind, Read, Result};

/// The longest code, and the bits the tables look up at once.
const LONGEST: usize = 15;
const FAST: u32 = 10;
/// How far back a match reaches.
const WINDOW: usize = 1 << 15;
/// Bytes decoded before they are handed out.
const AHEAD: usize = 1 << 16;

fn bad() -> Error {
    Error::new(ErrorKind::InvalidData, "malformed gzip data")
}

/// The bits of a stream, from each byte's lowest on.
struct Bits<R> {
    src: R,
    buf: Vec<u8>,
    at: usize,
    len: usize,
    word: u64,
    have: u32,
}

impl<R: Read> Bits<R> {
    fn more(&mut self) -> Result<bool> {
        if self.buf.is_empty() {
            self.buf.try_reserve_exact(WINDOW)?;
            self.buf.resize(WINDOW, 0);
        }
        loop {
            match self.src.read(&mut self.buf) {
                Ok(n) => {
                    (self.at, self.len) = (0, n.min(self.buf.len()));
                    return Ok(n > 0);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Has at least 48 bits ready unless the stream ends before.
    #[inline]
    fn fill(&mut self) -> Result<()> {
        if self.have >= 48 {
            return Ok(());
        }
        if let Some(w) = self.buf[self.at..self.len].first_chunk::<8>() {
            self.word |= u64::from_le_bytes(*w) << self.have;
            let n = (63 - self.have) / 8;
            self.at += n as usize;
            self.have += 8 * n;
            return Ok(());
        }
        while self.have <= 56 {
            if self.at == self.len && !self.more()? {
                break;
            }
            self.word |= u64::from(self.buf[self.at]) << self.have;
            self.at += 1;
            self.have += 8;
        }
        Ok(())
    }

    /// Takes `n ≤ 32` of the bits that are ready.
    #[inline]
    fn take(&mut self, n: u32) -> Result<u32> {
        if n > self.have {
            return Err(bad());
        }
        let v = self.word & ((1 << n) - 1);
        self.word >>= n;
        self.have -= n;
        Ok(v as u32)
    }

    fn bits(&mut self, n: u32) -> Result<u32> {
        self.fill()?;
        self.take(n)
    }

    /// Copies the next whole bytes to `out`, as many as fit or fewer: at
    /// least one.
    fn bytes(&mut self, out: &mut [u8]) -> Result<usize> {
        if self.have > 0 {
            out[0] = self.take(8)? as u8;
            return Ok(1);
        }
        if self.at == self.len && !self.more()? {
            return Err(bad());
        }
        // Bits of the bytes that come next may be there already.
        self.word = 0;
        let n = out.len().min(self.len - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }

    fn align(&mut self) -> Result<()> {
        self.take(self.have % 8).map(drop)
    }
}

/// The codes of an alphabet.
struct Codes {
    /// By the next bits: a symbol times 16 and its length, or 0.
    fast: [u16; 1 << FAST],
    /// How many codes have each length, and the symbols in their order.
    count: [u16; LONGEST + 1],
    symbols: [u16; 288],
}

impl Codes {
    const fn new() -> Self {
        Self {
            fast: [0; 1 << FAST],
            count: [0; LONGEST + 1],
            symbols: [0; 288],
        }
    }

    /// Sets the codes from the length of each symbol's. More codes than
    /// there can be are an error, and so are fewer, but for a single one.
    fn set(&mut self, lengths: &[u8]) -> Result<()> {
        self.count = [0; LONGEST + 1];
        for &l in lengths {
            self.count[usize::from(l)] += 1;
        }
        self.count[0] = 0;
        let mut left = 1i32;
        let mut first = [0u16; LONGEST + 2];
        let mut code = [0u32; LONGEST + 2];
        for l in 1..=LONGEST {
            left = 2 * left - i32::from(self.count[l]);
            if left < 0 {
                return Err(bad());
            }
            first[l + 1] = first[l] + self.count[l];
            code[l + 1] = (code[l] + u32::from(self.count[l])) << 1;
        }
        if left > 0 && first[LONGEST + 1] > 1 {
            return Err(bad());
        }
        self.fast.fill(0);
        for (s, &l) in (0u16..).zip(lengths) {
            if l == 0 {
                continue;
            }
            let n = usize::from(l);
            self.symbols[usize::from(first[n])] = s;
            first[n] += 1;
            let c = code[n];
            code[n] += 1;
            if u32::from(l) <= FAST {
                let from = (c.reverse_bits() >> (32 - u32::from(l))) as usize;
                for e in self.fast[from..].iter_mut().step_by(1 << l) {
                    *e = s << 4 | u16::from(l);
                }
            }
        }
        Ok(())
    }

    /// The next symbol of the bits that are ready.
    #[inline]
    fn next<R: Read>(&self, b: &mut Bits<R>) -> Result<usize> {
        let e = self.fast[(b.word & ((1 << FAST) - 1)) as usize];
        if e != 0 {
            b.take(u32::from(e & 15))?;
            return Ok(usize::from(e >> 4));
        }
        self.long(b)
    }

    #[cold]
    fn long<R: Read>(&self, b: &mut Bits<R>) -> Result<usize> {
        let (mut code, mut first, mut at) = (0i32, 0i32, 0i32);
        let word = b.word;
        for l in 1..=LONGEST {
            code |= (word >> (l - 1) & 1) as i32;
            let n = i32::from(self.count[l]);
            if code - first < n {
                b.take(l as u32)?;
                return Ok(usize::from(self.symbols[(at + code - first) as usize]));
            }
            at += n;
            first = (first + n) << 1;
            code <<= 1;
        }
        Err(bad())
    }
}

/// Where a member is.
#[derive(Clone, Copy, PartialEq)]
enum State {
    Header,
    Block,
    Stored(usize),
    Coded,
    Trailer,
    End,
    Failed,
}

/// The content of a gzip stream of one or more members, as it is read.
/// Checksums are verified; bytes after the last member that are zero are
/// passed over.
///
/// ```
/// use std::io::Read;
/// let gz = [
///     0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x86, 0xa6,
///     0x10, 0x36, 5, 0, 0, 0,
/// ];
/// let mut s = String::new();
/// ferrostat::codec::Gunzip::new(&gz[..]).read_to_string(&mut s)?;
/// assert_eq!(s, "hello");
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct Gunzip<R> {
    bits: Bits<R>,
    state: State,
    last: bool,
    first: bool,
    /// The last of what was handed out, and what was not yet.
    out: Vec<u8>,
    len: usize,
    given: usize,
    crc: u32,
    size: u32,
    codes: Box<[Codes; 2]>,
}

impl<R> std::fmt::Debug for Gunzip<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gunzip").finish_non_exhaustive()
    }
}

/// The values that length and distance symbols start at, and their bits.
const LENGTHS: [(u16, u8); 29] = {
    let mut t = [(0, 0); 29];
    let (mut i, mut v) = (0, 3u16);
    while i < 28 {
        let bits = if i < 8 { 0 } else { (i / 4 - 1) as u8 };
        t[i] = (v, bits);
        v += 1 << bits;
        i += 1;
    }
    t[28] = (258, 0);
    t
};
const DISTANCES: [(u16, u8); 30] = {
    let mut t = [(0, 0); 30];
    let (mut i, mut v) = (0, 1u32);
    while i < 30 {
        let bits = if i < 4 { 0 } else { (i / 2 - 1) as u8 };
        t[i] = (v as u16, bits);
        v += 1 << bits;
        i += 1;
    }
    t
};

impl<R: Read> Gunzip<R> {
    /// Reads `src`, a buffer of 32 KiB at a time.
    pub fn new(src: R) -> Self {
        Self {
            bits: Bits {
                src,
                buf: Vec::new(),
                at: 0,
                len: 0,
                word: 0,
                have: 0,
            },
            state: State::Header,
            last: false,
            first: true,
            out: Vec::new(),
            len: 0,
            given: 0,
            crc: 0,
            size: 0,
            codes: Box::new([Codes::new(), Codes::new()]),
        }
    }

    /// Reads `src` instead, from its start, with the same buffers.
    pub fn reset(&mut self, src: R) {
        let b = &mut self.bits;
        b.src = src;
        (b.at, b.len, b.word, b.have) = (0, 0, 0, 0);
        self.state = State::Header;
        (self.last, self.first) = (false, true);
        (self.len, self.given) = (0, 0);
        (self.crc, self.size) = (0, 0);
    }

    /// Reads a member's header, or the end of the stream.
    fn header(&mut self) -> Result<()> {
        let b = &mut self.bits;
        if !self.first {
            // Another member, or padding.
            loop {
                b.fill()?;
                if b.have == 0 {
                    self.state = State::End;
                    return Ok(());
                }
                if b.word & 0xff != 0 {
                    break;
                }
                b.take(8)?;
            }
        }
        self.first = false;
        if b.bits(16)? != 0x8b1f || b.bits(8)? != 8 {
            return Err(bad());
        }
        let flags = b.bits(8)?;
        if flags & 0xe0 != 0 {
            return Err(bad());
        }
        b.bits(32)?;
        b.bits(16)?;
        if flags & 4 != 0 {
            for _ in 0..b.bits(16)? {
                b.bits(8)?;
            }
        }
        for text in [8, 16] {
            if flags & text != 0 {
                while b.bits(8)? != 0 {}
            }
        }
        if flags & 2 != 0 {
            b.bits(16)?;
        }
        (self.crc, self.size) = (0, 0);
        // A member's matches do not reach into the last one.
        self.len = 0;
        self.given = 0;
        self.state = State::Block;
        Ok(())
    }

    fn block(&mut self) -> Result<()> {
        let b = &mut self.bits;
        self.last = b.bits(1)? == 1;
        let [lit, dist] = &mut *self.codes;
        self.state = State::Coded;
        match b.take(2)? {
            0 => {
                b.align()?;
                let (n, not) = (b.bits(16)?, b.bits(16)?);
                if n != !not & 0xffff {
                    return Err(bad());
                }
                self.state = State::Stored(n as usize);
            }
            1 => {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                lit.set(&l)?;
                dist.set(&[5; 32])?;
            }
            2 => {
                let (nl, nd) = (b.take(5)? as usize + 257, b.take(5)? as usize + 1);
                let n = b.take(4)? as usize + 4;
                const ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                if nl > 286 || nd > 30 {
                    return Err(bad());
                }
                let mut l = [0u8; 320];
                for &i in &ORDER[..n] {
                    l[i] = b.bits(3)? as u8;
                }
                lit.set(&l[..19])?;
                l = [0; 320];
                let mut at = 0;
                while at < nl + nd {
                    b.fill()?;
                    let s = lit.next(b)?;
                    let (v, n) = match s {
                        0..=15 => (s as u8, 1),
                        16 if at == 0 => return Err(bad()),
                        16 => (l[at - 1], 3 + b.take(2)? as usize),
                        17 => (0, 3 + b.take(3)? as usize),
                        _ => (0, 11 + b.take(7)? as usize),
                    };
                    if at + n > nl + nd {
                        return Err(bad());
                    }
                    l[at..at + n].fill(v);
                    at += n;
                }
                if l[256] == 0 {
                    return Err(bad());
                }
                lit.set(&l[..nl])?;
                dist.set(&l[nl..nl + nd])?;
            }
            _ => return Err(bad()),
        }
        Ok(())
    }

    /// Decodes symbols until the block ends or `end` bytes are there.
    fn coded(&mut self, end: usize) -> Result<()> {
        let (b, out) = (&mut self.bits, &mut self.out[..]);
        let mut len = self.len;
        let [lit, dist] = &*self.codes;
        while len < end {
            b.fill()?;
            let mut s = lit.next(b)?;
            if s < 256 {
                out[len] = s as u8;
                len += 1;
                // Two more fit in what is ready.
                s = lit.next(b)?;
                if s < 256 {
                    out[len] = s as u8;
                    len += 1;
                    if b.have < LONGEST as u32 {
                        continue;
                    }
                    s = lit.next(b)?;
                    if s < 256 {
                        out[len] = s as u8;
                        len += 1;
                        continue;
                    }
                }
                b.fill()?;
            }
            if s == 256 {
                self.state = if self.last {
                    State::Trailer
                } else {
                    State::Block
                };
                break;
            }
            let &(v, n) = LENGTHS.get(s - 257).ok_or_else(bad)?;
            let run = usize::from(v) + b.take(u32::from(n))? as usize;
            let &(v, n) = DISTANCES.get(dist.next(b)?).ok_or_else(bad)?;
            let back = usize::from(v) + b.take(u32::from(n))? as usize;
            if back > len {
                return Err(bad());
            }
            repeat(out, len, back, run);
            len += run;
        }
        self.len = len;
        Ok(())
    }

    /// Decodes until there is something to hand out, or the end.
    fn decode(&mut self) -> Result<()> {
        if self.len > WINDOW {
            self.out.copy_within(self.len - WINDOW..self.len, 0);
            self.len = WINDOW;
        }
        self.given = self.len;
        if self.out.is_empty() {
            // The last match may go past what is asked for.
            let size = WINDOW + AHEAD + 512;
            self.out.try_reserve_exact(size)?;
            self.out.resize(size, 0);
        }
        while self.given == self.len && self.state != State::End {
            match self.state {
                State::Header => self.header()?,
                State::Block => self.block()?,
                State::Coded => self.coded(self.given + AHEAD)?,
                State::Stored(left) => {
                    if left == 0 {
                        self.state = if self.last {
                            State::Trailer
                        } else {
                            State::Block
                        };
                        continue;
                    }
                    let to = &mut self.out[self.len..][..left.min(AHEAD)];
                    let n = self.bits.bytes(to)?;
                    self.len += n;
                    self.state = State::Stored(left - n);
                }
                State::Trailer => {
                    self.bits.align()?;
                    if self.bits.bits(32)? != self.crc || self.bits.bits(32)? != self.size {
                        return Err(bad());
                    }
                    self.state = State::Header;
                }
                State::End => {}
                State::Failed => return Err(bad()),
            }
        }
        let new = &self.out[self.given..self.len];
        self.crc = crc32(self.crc, new);
        self.size = self.size.wrapping_add(new.len() as u32);
        Ok(())
    }
}

impl<R: Read> Read for Gunzip<R> {
    fn read(&mut self, dst: &mut [u8]) -> Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.given == self.len {
            if let Err(e) = self.decode() {
                // What it began is not handed out.
                self.len = self.given;
                self.state = State::Failed;
                return Err(e);
            }
        }
        let n = dst.len().min(self.len - self.given);
        dst[..n].copy_from_slice(&self.out[self.given..self.given + n]);
        self.given += n;
        Ok(n)
    }
}

/// What a byte does to the checksum, `k` bytes before the end.
static CRC: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = if c & 1 == 1 {
                c >> 1 ^ 0xedb8_8320
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let c = t[k - 1][i];
            t[k][i] = c >> 8 ^ t[0][(c & 0xff) as usize];
            i += 1;
        }
        k += 1;
    }
    t
};

/// The CRC-32 of what gave `crc` followed by `b`.
pub(crate) fn crc32(crc: u32, b: &[u8]) -> u32 {
    let mut c = !crc;
    let (words, rest) = b.as_chunks::<8>();
    for w in words {
        let v = u64::from_le_bytes(*w) ^ u64::from(c);
        c = 0;
        for (k, t) in CRC.iter().rev().enumerate() {
            c ^= t[(v >> (8 * k) & 0xff) as usize];
        }
    }
    for &b in rest {
        c = c >> 8 ^ CRC[0][usize::from(c as u8 ^ b)];
    }
    !c
}
