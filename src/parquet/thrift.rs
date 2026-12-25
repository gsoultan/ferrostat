//! Thrift's compact protocol, as far as Parquet's metadata uses it.

use super::BAD;
use crate::codec::{take, word};
use crate::error::Result;

pub(super) const TRUE: u8 = 1;
pub(super) const FALSE: u8 = 2;
pub(super) const I32: u8 = 5;
pub(super) const BINARY: u8 = 8;
pub(super) const LIST: u8 = 9;
pub(super) const STRUCT: u8 = 12;

/// How deep structs and lists that are skipped may nest.
const DEEPEST: usize = 32;

/// What is left of a message.
#[derive(Clone, Copy)]
pub(super) struct Thrift<'a>(pub &'a [u8]);

impl<'a> Thrift<'a> {
    fn byte(&mut self) -> Result<u8> {
        let (&b, rest) = self.0.split_first().ok_or(BAD)?;
        self.0 = rest;
        Ok(b)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0;
        for i in 0..10 {
            let b = self.byte()?;
            v |= u64::from(b & 0x7f) << (7 * i);
            if b < 0x80 {
                return Ok(v);
            }
        }
        Err(BAD)
    }

    /// An integer of 16, 32 or 64 bits, whose field says that it is `ty`.
    pub fn int(&mut self, ty: u8) -> Result<i64> {
        if !(4..=6).contains(&ty) {
            return Err(BAD);
        }
        Ok(zigzag(self.varint()?))
    }

    pub fn int32(&mut self, ty: u8) -> Result<i32> {
        i32::try_from(self.int(ty)?).map_err(|_| BAD)
    }

    /// A size or count: not negative.
    pub fn size(&mut self, ty: u8) -> Result<u64> {
        u64::try_from(self.int(ty)?).map_err(|_| BAD)
    }

    pub fn binary(&mut self, ty: u8) -> Result<&'a [u8]> {
        if ty != BINARY {
            return Err(BAD);
        }
        let n = usize::try_from(self.varint()?).map_err(|_| BAD)?;
        let (b, rest) = self.0.split_at_checked(n).ok_or(BAD)?;
        self.0 = rest;
        Ok(b)
    }

    pub fn string(&mut self, ty: u8) -> Result<String> {
        Ok(String::from_utf8_lossy(self.binary(ty)?).into_owned())
    }

    /// The type and number of a list's elements, each of which takes at
    /// least `least` bytes.
    fn list(&mut self, ty: u8, least: usize) -> Result<(u8, usize)> {
        if ty != LIST && ty != LIST + 1 {
            return Err(BAD);
        }
        let b = self.byte()?;
        let n = match b >> 4 {
            15 => usize::try_from(self.varint()?).map_err(|_| BAD)?,
            n => usize::from(n),
        };
        if n > self.0.len() / least {
            return Err(BAD);
        }
        Ok((b & 15, n))
    }

    /// Reads a list of structs of at least `least` bytes, each with `f`.
    pub fn structs<T>(
        &mut self,
        ty: u8,
        least: usize,
        mut f: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let (of, n) = self.list(ty, least)?;
        if of != STRUCT && n > 0 {
            return Err(BAD);
        }
        let mut v = Vec::new();
        for _ in 0..n {
            v.push(f(self)?);
        }
        Ok(v)
    }

    /// Reads a struct: `f` gets the number and type of each field, and
    /// reads its value.
    pub fn fields(&mut self, mut f: impl FnMut(&mut Self, i16, u8) -> Result<()>) -> Result<()> {
        let mut id = 0i16;
        loop {
            let b = self.byte()?;
            if b == 0 {
                return Ok(());
            }
            id = match b >> 4 {
                0 => i16::try_from(zigzag(self.varint()?)).map_err(|_| BAD)?,
                d => id.checked_add(i16::from(d)).ok_or(BAD)?,
            };
            f(self, id, b & 15)?;
        }
    }

    pub fn skip(&mut self, ty: u8) -> Result<()> {
        self.skip_at(ty, 0)
    }

    fn skip_at(&mut self, ty: u8, depth: usize) -> Result<()> {
        if depth > DEEPEST {
            return Err(BAD);
        }
        match ty {
            TRUE | FALSE => {}
            3 => drop(self.byte()?),
            4..=6 => drop(self.varint()?),
            7 => drop(take(&mut self.0, 8).ok_or(BAD)?),
            BINARY => drop(self.binary(ty)?),
            LIST | 10 => {
                let (of, n) = self.list(ty, 1)?;
                for _ in 0..n {
                    self.skip_element(of, depth)?;
                }
            }
            11 => {
                let n = usize::try_from(self.varint()?).map_err(|_| BAD)?;
                if n > self.0.len() {
                    return Err(BAD);
                }
                if n > 0 {
                    let b = self.byte()?;
                    for _ in 0..n {
                        self.skip_element(b >> 4, depth)?;
                        self.skip_element(b & 15, depth)?;
                    }
                }
            }
            STRUCT => {
                return self.fields(|t, _, ty| t.skip_at(ty, depth + 1));
            }
            _ => return Err(BAD),
        }
        Ok(())
    }

    /// Booleans take a byte in lists and none in fields.
    fn skip_element(&mut self, ty: u8, depth: usize) -> Result<()> {
        match ty {
            TRUE | FALSE => self.byte().map(drop),
            _ => self.skip_at(ty, depth + 1),
        }
    }
}

/// The signed integer that `u` stands for.
pub(super) const fn zigzag(u: u64) -> i64 {
    (u >> 1).cast_signed() ^ -((u & 1).cast_signed())
}

/// A varint at the start of `b[at..]`, and where it ends.
pub(super) fn varint(b: &[u8], at: usize) -> Result<(u64, usize)> {
    let w = word(b, at);
    if w & 0x80 == 0 && at < b.len() {
        return Ok((w & 0x7f, at + 1));
    }
    let mut t = Thrift(b.get(at..).ok_or(BAD)?);
    let v = t.varint()?;
    Ok((v, b.len() - t.0.len()))
}
