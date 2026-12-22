//! The values of column chunks, page by page.

use super::bits::{Delta, Hybrid};
use super::meta::{
    Chunk, Header, Kind, BYTE_STREAM_SPLIT, DELTA_BINARY_PACKED, DELTA_BYTE_ARRAY,
    DELTA_LENGTH_BYTE_ARRAY, PLAIN, PLAIN_DICTIONARY, RLE, RLE_DICTIONARY,
};
use super::thrift::Thrift;
use super::{File, Type, BAD};
use crate::codec::{crc32, gunzip, room, snappy, take, word, zstd};
use crate::error::{Result, StatError};
use std::ops::Range;

/// Values decoded at once.
const STEP: usize = 512;
/// Bytes read at once, and the most a page may hold.
const AHEAD: usize = 1 << 16;
const LARGEST: usize = 1 << 30;
/// The longest header of a page that is read.
const HEADER: usize = 1 << 20;

const ENCODING: StatError = StatError::InvalidParameter("Parquet encoding that is not supported");

/// A type that [`Numbers`] converts to: `f32`, `f64` or `i64`.
pub trait Number: Copy + Default + Send + sealed::Number {}

mod sealed {
    /// Conversions, and what a null is where nothing else tells.
    pub trait Number: Sized {
        const NULL: Option<Self>;
        fn i32(v: i32) -> Self;
        fn i64(v: i64) -> Self;
        fn f32(v: f32) -> Self;
        fn f64(v: f64) -> Self;
    }
}

macro_rules! number {
    ($t:ty, $null:expr) => {
        impl Number for $t {}
        impl sealed::Number for $t {
            const NULL: Option<Self> = $null;
            #[inline(always)]
            fn i32(v: i32) -> Self {
                v as $t
            }
            #[inline(always)]
            fn i64(v: i64) -> Self {
                v as $t
            }
            #[inline(always)]
            fn f32(v: f32) -> Self {
                v as $t
            }
            #[inline(always)]
            fn f64(v: f64) -> Self {
                v as $t
            }
        }
    };
}
number!(f32, Some(f32::NAN));
number!(f64, Some(f64::NAN));
number!(i64, None);

/// The pages of a column chunk, one after another.
#[derive(Default)]
struct Pages {
    file: Option<File>,
    codec: i32,
    /// Where the next page is, and where the chunk ends.
    at: u64,
    end: u64,
    /// Bytes of the file from `from` on.
    ahead: Vec<u8>,
    from: u64,
    /// The page, or the part of it that was compressed.
    open: Vec<u8>,
    /// Where the page is: in `open`, or else `ahead`.
    unpacked: bool,
    page: Range<usize>,
}

impl Pages {
    fn open(&mut self, file: &File, c: &Chunk) {
        self.file = Some(file.clone());
        self.codec = c.codec;
        (self.at, self.end) = (c.start, c.start + c.bytes);
        self.ahead.clear();
        self.from = self.at;
    }

    /// Where in `ahead` the next `n` bytes of the chunk are.
    fn need(&mut self, n: usize) -> Result<Range<usize>> {
        let left = usize::try_from(self.end - self.at).unwrap_or(usize::MAX);
        if n > left {
            return Err(BAD);
        }
        let mut at = (self.at - self.from) as usize;
        let have = self.ahead.len() - at;
        if n > have {
            self.ahead.copy_within(at.., 0);
            self.ahead.truncate(have);
            self.from = self.at;
            at = 0;
            let more = n.max(AHEAD).min(left) - have;
            room(&mut self.ahead, more)?;
            self.ahead.resize(have + more, 0);
            let file = &self.file.as_ref().ok_or(BAD)?.0;
            if let Err(e) = file
                .bytes
                .read(self.at + have as u64, &mut self.ahead[have..])
            {
                self.ahead.truncate(have);
                return Err(e);
            }
        }
        Ok(at..at + n)
    }

    /// Goes to the next page.
    fn next(&mut self) -> Result<Header> {
        let left = usize::try_from(self.end - self.at).unwrap_or(usize::MAX);
        if left == 0 {
            return Err(BAD);
        }
        let mut n = left.min(1 << 10);
        let h = loop {
            let r = self.need(n)?;
            let mut t = Thrift(&self.ahead[r]);
            match Header::read(&mut t) {
                Ok(h) => {
                    self.at += (n - t.0.len()) as u64;
                    break h;
                }
                // The header may be longer: statistics hold values.
                Err(_) if n < left.min(HEADER) => n = (8 * n).min(left).min(HEADER),
                Err(e) => return Err(e),
            }
        };
        if h.size > LARGEST {
            return Err(BAD);
        }
        self.page = self.need(h.packed)?;
        self.at += h.packed as u64;
        self.unpacked = false;
        if h.kind == Kind::Other {
            return Ok(h);
        }
        let b = &self.ahead[self.page.clone()];
        if h.crc.is_some_and(|c| c != crc32(0, b)) {
            return Err(StatError::InvalidParameter(
                "Parquet page with a wrong checksum",
            ));
        }
        if self.codec == 0 || !h.compressed {
            return if h.size == h.packed { Ok(h) } else { Err(BAD) };
        }
        // The levels of a page of the second version are not compressed.
        let plain = match h.kind {
            Kind::Data2 => h.level_bytes.0 + h.level_bytes.1,
            _ => 0,
        };
        let (levels, b) = b.split_at_checked(plain).ok_or(BAD)?;
        self.open.clear();
        self.open.extend_from_slice(levels);
        let size = h.size.checked_sub(plain).ok_or(BAD)?;
        if size > 0 || !b.is_empty() {
            match self.codec {
                1 => snappy(b, &mut self.open, size)?,
                2 => gunzip(b, &mut self.open, size)?,
                _ => zstd(b, &mut self.open, size)?,
            }
        }
        if self.open.len() != h.size {
            return Err(BAD);
        }
        self.unpacked = true;
        self.page = 0..h.size;
        Ok(h)
    }

    fn page(&self) -> &[u8] {
        let b = if self.unpacked {
            &self.open
        } else {
            &self.ahead
        };
        &b[self.page.clone()]
    }
}

/// The part of reading a chunk that does not depend on its values.
#[derive(Default)]
struct Reader {
    pages: Pages,
    kind: Option<Type>,
    length: usize,
    nullable: bool,
    /// Rows of the chunk not in a page yet, and rows of the page.
    left: u64,
    rows: usize,
    /// Whether each row of the page has a value, if any may not.
    levels: Option<Hybrid>,
    dictionary: bool,
    failed: Option<StatError>,
}

impl Reader {
    fn open(&mut self, file: &File, group: usize, column: usize) -> Result<Type> {
        let (col, chunk) = file.chunk(group, column)?;
        self.pages.open(file, &chunk);
        self.kind = Some(col.kind);
        self.length = col.length;
        self.nullable = col.nullable;
        self.left = chunk.values;
        self.rows = 0;
        self.levels = None;
        self.dictionary = false;
        self.failed = None;
        Ok(col.kind)
    }

    /// Goes to the next page with rows. Dictionaries go to `dictionary`,
    /// with how many values they have. Returns the encoding of the page,
    /// where its values are and how many there may be.
    fn next(
        &mut self,
        mut dictionary: impl FnMut(&[u8], usize) -> Result<()>,
    ) -> Result<(i32, Range<usize>)> {
        loop {
            let h = self.pages.next()?;
            let page = self.pages.page();
            let mut at = 0;
            match h.kind {
                Kind::Other => continue,
                Kind::Dictionary => {
                    if self.dictionary || !matches!(h.encoding, PLAIN | PLAIN_DICTIONARY) {
                        return Err(BAD);
                    }
                    dictionary(page, h.values)?;
                    self.dictionary = true;
                    continue;
                }
                Kind::Data if self.nullable => {
                    if h.levels != RLE {
                        return Err(ENCODING);
                    }
                    let mut b = page;
                    let n = take(&mut b, 4).ok_or(BAD)? as usize;
                    if n > b.len() {
                        return Err(BAD);
                    }
                    self.levels = Some(Hybrid::new(4, 4 + n, 1)?);
                    at = 4 + n;
                }
                Kind::Data => {}
                Kind::Data2 => {
                    let (def, rep) = h.level_bytes;
                    if def + rep > page.len() || h.nulls > h.values {
                        return Err(BAD);
                    }
                    at = def + rep;
                    self.levels = None;
                    if self.nullable && h.nulls > 0 {
                        self.levels = Some(Hybrid::new(rep, at, 1)?);
                    }
                }
            }
            if h.values as u64 > self.left {
                return Err(BAD);
            }
            self.left -= h.values as u64;
            self.rows = h.values;
            if h.values > 0 {
                return Ok((h.encoding, at..page.len()));
            }
        }
    }

    /// Which of the next rows, up to `n`, have values: all, none, or as
    /// `valid` tells.
    fn valid(&mut self, n: usize, valid: &mut [u32; STEP]) -> Result<(usize, Valid)> {
        let n = n.min(self.rows).min(STEP);
        let r = match &mut self.levels {
            None => (n, Valid::All),
            Some(l) => {
                let page = self.pages.page();
                match l.same(page, n)? {
                    Some((1, n)) => (n, Valid::All),
                    Some((_, n)) => (n, Valid::None),
                    None => (l.some(page, &mut valid[..n])?, Valid::Some),
                }
            }
        };
        self.rows -= r.0;
        Ok(r)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Valid {
    All,
    None,
    Some,
}

/// How the values of a page are read, and where the next is.
#[derive(Clone, Copy, Default)]
enum Values {
    #[default]
    None,
    Plain(usize),
    /// Bits, from this one on.
    Bits(usize),
    Runs(Hybrid),
    Dictionary(Hybrid),
    Delta(Delta),
    /// Streams of the first, second, ... bytes of all values: where the
    /// first begins, how long each is, and the next value.
    Split(usize, usize, usize),
    /// Lengths, and where the next string is.
    Lengths(Delta, usize),
    /// Lengths shared with the last string, those of the rest, and where
    /// the next rest is.
    Shared(Delta, Delta, usize),
}

/// The streams of `width` bytes per value in `at` of a page.
fn split(at: &Range<usize>, width: usize) -> Result<Values> {
    if width == 0 || !at.len().is_multiple_of(width) {
        return Err(BAD);
    }
    Ok(Values::Split(at.start, at.len() / width, 0))
}

fn dictionary(page: &[u8], at: &Range<usize>, known: bool) -> Result<Values> {
    let width = page.get(at.start).ok_or(BAD)?;
    if !known {
        return Err(BAD);
    }
    let runs = Hybrid::new(at.start + 1, at.end, u32::from(*width))?;
    Ok(Values::Dictionary(runs))
}

/// The numbers of a column in a row group, read in order. Integers and
/// booleans (0 and 1) are read as any of the types; `f32` and `f64` only as
/// `f32` and `f64`, rounded where they do not fit.
///
/// Its buffers are kept when it is [opened](Numbers::open) again. After an
/// error every read gives that error.
#[derive(Default)]
pub struct Numbers<T: Number> {
    r: Reader,
    values: Values,
    entries: Vec<T>,
}

impl<T: Number> std::fmt::Debug for Numbers<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Numbers").finish_non_exhaustive()
    }
}

/// Converts plain values.
fn plain<T: Number>(kind: Type, b: &[u8], out: &mut [T]) {
    match kind {
        Type::Int32 => {
            for (o, b) in out.iter_mut().zip(b.as_chunks().0) {
                *o = T::i32(i32::from_le_bytes(*b));
            }
        }
        Type::Float => {
            for (o, b) in out.iter_mut().zip(b.as_chunks().0) {
                *o = T::f32(f32::from_le_bytes(*b));
            }
        }
        Type::Int64 => {
            for (o, b) in out.iter_mut().zip(b.as_chunks().0) {
                *o = T::i64(i64::from_le_bytes(*b));
            }
        }
        _ => {
            for (o, b) in out.iter_mut().zip(b.as_chunks().0) {
                *o = T::f64(f64::from_le_bytes(*b));
            }
        }
    }
}

/// Bytes of a number, 0 for other types.
fn width(kind: Type) -> usize {
    match kind {
        Type::Int32 | Type::Float => 4,
        Type::Int64 | Type::Double => 8,
        _ => 0,
    }
}

impl<T: Number> Numbers<T> {
    /// A reader that has nothing to read yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes this read another column or row group, or another file.
    ///
    /// # Errors
    ///
    /// As [`File::numbers`].
    pub fn open(&mut self, file: &File, group: usize, column: usize) -> Result<()> {
        self.values = Values::None;
        self.r.left = 0;
        self.r.rows = 0;
        let ok = match self.r.open(file, group, column)? {
            Type::Boolean | Type::Int32 | Type::Int64 => true,
            Type::Float | Type::Double => T::NULL.is_some(),
            _ => false,
        };
        if !ok {
            self.r.left = 0;
            return Err(StatError::InvalidParameter(
                "the Parquet column does not hold such numbers",
            ));
        }
        Ok(())
    }

    /// Reads the next values, up to `out.len()`, and returns how many
    /// there were: fewer only at the end, and then 0. A null is a NaN.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file is malformed or there is
    /// a null and `T` has no NaN, [`StatError::Io`] if reading fails.
    pub fn read(&mut self, out: &mut [T]) -> Result<usize> {
        self.all(out, None)
    }

    /// As [`read`](Self::read), and sets which values are null, those
    /// being 0 then.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read); also if `nulls` is shorter than `out`.
    pub fn read_nulls(&mut self, out: &mut [T], nulls: &mut [bool]) -> Result<usize> {
        if nulls.len() < out.len() {
            return Err(StatError::DimensionMismatch {
                expected: out.len(),
                found: nulls.len(),
            });
        }
        self.all(out, Some(nulls))
    }

    fn all(&mut self, out: &mut [T], nulls: Option<&mut [bool]>) -> Result<usize> {
        if let Some(e) = self.r.failed {
            return Err(e);
        }
        let r = self.fill(out, nulls);
        self.r.failed = r.err();
        r
    }

    fn fill(&mut self, out: &mut [T], mut nulls: Option<&mut [bool]>) -> Result<usize> {
        let mut levels = [0; STEP];
        let mut at = 0;
        while at < out.len() {
            if self.r.rows == 0 {
                if self.r.left == 0 {
                    break;
                }
                self.next()?;
            }
            let (n, valid) = self.r.valid(out.len() - at, &mut levels)?;
            let now = &mut out[at..at + n];
            let null = match &mut nulls {
                None => T::NULL,
                Some(b) => {
                    let b = &mut b[at..at + n];
                    match valid {
                        Valid::All => b.fill(false),
                        Valid::None => b.fill(true),
                        Valid::Some => {
                            for (b, &l) in b.iter_mut().zip(&levels) {
                                *b = l == 0;
                            }
                        }
                    }
                    Some(T::default())
                }
            };
            at += n;
            if valid == Valid::All {
                self.values(now)?;
                continue;
            }
            let null = null.ok_or(StatError::InvalidParameter(
                "null in a Parquet column read without nulls",
            ))?;
            if valid == Valid::None {
                now.fill(null);
                continue;
            }
            let mut have = levels[..n].iter().sum::<u32>() as usize;
            self.values(&mut now[..have])?;
            // From the last on, so that no value is lost.
            for i in (0..n).rev() {
                now[i] = if levels[i] == 1 {
                    have -= 1;
                    now[have]
                } else {
                    null
                };
            }
        }
        Ok(at)
    }

    fn next(&mut self) -> Result<()> {
        let kind = self.r.kind.ok_or(BAD)?;
        let w = width(kind);
        let entries = &mut self.entries;
        let (encoding, at) = self.r.next(|page, n| {
            if w == 0 || n > page.len() / w {
                return Err(BAD);
            }
            entries.clear();
            entries.try_reserve(n).map_err(|_| crate::codec::MEMORY)?;
            entries.resize(n, T::default());
            plain(kind, &page[..n * w], entries);
            Ok(())
        })?;
        let page = self.r.pages.page();
        self.values = match (encoding, kind) {
            (PLAIN, Type::Boolean) => Values::Bits(8 * at.start),
            (PLAIN, _) => Values::Plain(at.start),
            (RLE, Type::Boolean) => {
                let mut b = &page[at.clone()];
                let n = take(&mut b, 4).ok_or(BAD)? as usize;
                if n > b.len() {
                    return Err(BAD);
                }
                Values::Runs(Hybrid::new(at.start + 4, at.start + 4 + n, 1)?)
            }
            (PLAIN_DICTIONARY | RLE_DICTIONARY, _) => dictionary(page, &at, self.r.dictionary)?,
            (DELTA_BINARY_PACKED, Type::Int32 | Type::Int64) => {
                Values::Delta(Delta::new(page, at.start)?)
            }
            (BYTE_STREAM_SPLIT, _) => split(&at, w)?,
            _ => return Err(ENCODING),
        };
        Ok(())
    }

    /// The next values of the page.
    fn values(&mut self, out: &mut [T]) -> Result<()> {
        let page = self.r.pages.page();
        let kind = self.r.kind.ok_or(BAD)?;
        let n = out.len();
        let mut some = [0u32; STEP];
        match &mut self.values {
            Values::Plain(at) => {
                let b = page.get(*at..).and_then(|b| b.get(..n * width(kind)));
                plain(kind, b.ok_or(BAD)?, out);
                *at += n * width(kind);
            }
            Values::Bits(bit) => {
                if *bit + n > 8 * page.len() {
                    return Err(BAD);
                }
                for (o, i) in out.iter_mut().zip(*bit..) {
                    *o = T::i32(i32::from(page[i / 8] >> (i % 8) & 1));
                }
                *bit += n;
            }
            Values::Runs(runs) => {
                let some = &mut some[..n];
                runs.fill(page, some)?;
                for (o, &v) in out.iter_mut().zip(&*some) {
                    *o = T::i32(v.cast_signed());
                }
            }
            Values::Dictionary(runs) => {
                let some = &mut some[..n];
                runs.fill(page, some)?;
                let e = &self.entries[..];
                let most = some.iter().fold(0, |a, &b| a.max(b)) as usize;
                if n > 0 && most >= e.len() {
                    return Err(BAD);
                }
                for (o, &i) in out.iter_mut().zip(&*some) {
                    *o = e[i as usize];
                }
            }
            Values::Delta(d) => {
                let mut all = [0i64; STEP];
                let all = &mut all[..n];
                d.fill(page, all)?;
                for (o, &v) in out.iter_mut().zip(&*all) {
                    // 32-bit integers wrap around.
                    *o = match kind {
                        Type::Int32 => T::i32(v as i32),
                        _ => T::i64(v),
                    };
                }
            }
            Values::Split(at, len, next) => {
                if n > *len - *next {
                    return Err(BAD);
                }
                let w = width(kind);
                let mut b = [0u8; 8 * STEP];
                for k in 0..w {
                    let s = &page[*at + k * *len + *next..][..n];
                    for (b, &s) in b[k..].iter_mut().step_by(w).zip(s) {
                        *b = s;
                    }
                }
                plain(kind, &b[..n * w], out);
                *next += n;
            }
            _ => return Err(BAD),
        }
        Ok(())
    }
}

/// The strings of a column in a row group, read in order.
///
/// Its buffers are kept when it is [opened](Strings::open) again. After an
/// error every read gives that error.
#[derive(Default)]
pub struct Strings {
    r: Reader,
    values: Values,
    /// The dictionary: its bytes, and where each string ends.
    entries: Vec<u8>,
    ends: Vec<usize>,
    /// The string that was put together last.
    last: Vec<u8>,
}

impl std::fmt::Debug for Strings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Strings").finish_non_exhaustive()
    }
}

impl Strings {
    /// A reader that has nothing to read yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes this read another column or row group, or another file.
    ///
    /// # Errors
    ///
    /// As [`File::strings`].
    pub fn open(&mut self, file: &File, group: usize, column: usize) -> Result<()> {
        self.values = Values::None;
        self.r.left = 0;
        self.r.rows = 0;
        match self.r.open(file, group, column)? {
            Type::ByteArray | Type::FixedLenByteArray => Ok(()),
            _ => {
                self.r.left = 0;
                Err(StatError::InvalidParameter(
                    "the Parquet column does not hold strings",
                ))
            }
        }
    }

    /// Gives the next `n` values to `f`, a null as `None`, and returns how
    /// many there were: fewer only at the end.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file is malformed,
    /// [`StatError::Io`] if reading fails, and any error of `f`.
    pub fn read(&mut self, n: usize, f: impl FnMut(Option<&[u8]>) -> Result<()>) -> Result<usize> {
        if let Some(e) = self.r.failed {
            return Err(e);
        }
        let r = self.each(n, f);
        self.r.failed = r.err();
        r
    }

    fn each(&mut self, n: usize, mut f: impl FnMut(Option<&[u8]>) -> Result<()>) -> Result<usize> {
        let mut levels = [0; STEP];
        let mut at = 0;
        while at < n {
            if self.r.rows == 0 {
                if self.r.left == 0 {
                    break;
                }
                self.next()?;
            }
            let (n, valid) = self.r.valid(n - at, &mut levels)?;
            match valid {
                Valid::All => self.values(n, |b| f(Some(b)))?,
                Valid::None => (0..n).try_for_each(|_| f(None))?,
                Valid::Some => {
                    let have = levels[..n].iter().sum::<u32>() as usize;
                    let mut i = 0;
                    self.values(have, |b| {
                        while levels[i] == 0 {
                            f(None)?;
                            i += 1;
                        }
                        i += 1;
                        f(Some(b))
                    })?;
                    (i..n).try_for_each(|_| f(None))?;
                }
            }
            at += n;
        }
        Ok(at)
    }

    fn next(&mut self) -> Result<()> {
        let kind = self.r.kind.ok_or(BAD)?;
        let length = self.r.length;
        let (entries, ends) = (&mut self.entries, &mut self.ends);
        let (encoding, at) = self.r.next(|page, n| {
            // Each takes its length, or that of its length.
            let least = if kind == Type::ByteArray { 4 } else { length };
            if n > page.len() / least.max(1) {
                return Err(BAD);
            }
            entries.clear();
            ends.clear();
            room(entries, page.len())?;
            ends.try_reserve(n).map_err(|_| crate::codec::MEMORY)?;
            let mut b = page;
            for _ in 0..n {
                let s = if kind == Type::ByteArray {
                    string(&mut b)?
                } else {
                    let (s, rest) = b.split_at_checked(length).ok_or(BAD)?;
                    b = rest;
                    s
                };
                entries.extend_from_slice(s);
                ends.push(entries.len());
            }
            Ok(())
        })?;
        let page = self.r.pages.page();
        self.last.clear();
        self.values = match (encoding, kind) {
            (PLAIN, _) => Values::Plain(at.start),
            (PLAIN_DICTIONARY | RLE_DICTIONARY, _) => dictionary(page, &at, self.r.dictionary)?,
            (DELTA_LENGTH_BYTE_ARRAY, Type::ByteArray) => {
                let d = Delta::new(page, at.start)?;
                Values::Lengths(d, d.end(page)?)
            }
            (DELTA_BYTE_ARRAY, _) => {
                let shared = Delta::new(page, at.start)?;
                let rest = Delta::new(page, shared.end(page)?)?;
                if shared.left() != rest.left() {
                    return Err(BAD);
                }
                Values::Shared(shared, rest, rest.end(page)?)
            }
            (BYTE_STREAM_SPLIT, Type::FixedLenByteArray) => split(&at, length)?,
            _ => return Err(ENCODING),
        };
        Ok(())
    }

    /// Gives the next `n ≤ STEP` values of the page to `f`.
    fn values(&mut self, n: usize, mut f: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let page = self.r.pages.page();
        let length = self.r.length;
        let fixed = self.r.kind == Some(Type::FixedLenByteArray);
        let mut lens = [0i64; STEP];
        match &mut self.values {
            Values::Plain(at) => {
                let mut b = page.get(*at..).ok_or(BAD)?;
                for _ in 0..n {
                    if fixed {
                        let (s, rest) = b.split_at_checked(length).ok_or(BAD)?;
                        b = rest;
                        f(s)?;
                    } else {
                        f(string(&mut b)?)?;
                    }
                }
                *at = page.len() - b.len();
            }
            Values::Dictionary(runs) => {
                let mut some = [0u32; STEP];
                let some = &mut some[..n];
                runs.fill(page, some)?;
                for &i in &*some {
                    let i = i as usize;
                    let &end = self.ends.get(i).ok_or(BAD)?;
                    let from = if i == 0 { 0 } else { self.ends[i - 1] };
                    f(&self.entries[from..end])?;
                }
            }
            Values::Lengths(d, at) => {
                let lens = &mut lens[..n];
                d.fill(page, lens)?;
                for &l in &*lens {
                    f(part(page, at, l)?)?;
                }
            }
            Values::Shared(shared, rest, at) => {
                let mut same = [0i64; STEP];
                let (same, lens) = (&mut same[..n], &mut lens[..n]);
                shared.fill(page, same)?;
                rest.fill(page, lens)?;
                for (&s, &l) in same.iter().zip(&*lens) {
                    let s = usize::try_from(s).map_err(|_| BAD)?;
                    let new = part(page, at, l)?;
                    // Strings that share much are longer than the page.
                    if s > self.last.len() || s + new.len() > LARGEST {
                        return Err(BAD);
                    }
                    self.last.truncate(s);
                    room(&mut self.last, new.len())?;
                    self.last.extend_from_slice(new);
                    if fixed && self.last.len() != length {
                        return Err(BAD);
                    }
                    f(&self.last)?;
                }
            }
            Values::Split(at, len, next) => {
                if n > *len - *next {
                    return Err(BAD);
                }
                room(&mut self.last, length)?;
                for i in *next..*next + n {
                    self.last.clear();
                    let one = page[*at + i..].iter().step_by(*len).take(length);
                    self.last.extend(one);
                    f(&self.last)?;
                }
                *next += n;
            }
            _ => return Err(BAD),
        }
        Ok(())
    }
}

/// A string after its length, taken from `b`.
fn string<'a>(b: &mut &'a [u8]) -> Result<&'a [u8]> {
    if b.len() < 4 {
        return Err(BAD);
    }
    let n = (word(b, 0) & 0xffff_ffff) as usize;
    let (s, rest) = b[4..].split_at_checked(n).ok_or(BAD)?;
    *b = rest;
    Ok(s)
}

/// The `len` bytes at `at` in the page.
fn part<'a>(page: &'a [u8], at: &mut usize, len: i64) -> Result<&'a [u8]> {
    let n = usize::try_from(len).map_err(|_| BAD)?;
    let s = page.get(*at..).and_then(|b| b.get(..n)).ok_or(BAD)?;
    *at += n;
    Ok(s)
}
