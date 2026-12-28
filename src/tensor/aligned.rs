//! Numbers that start where a cache line does, so that whole vectors and tiles
//! of them never lie across two.
//!
//! This is one of the few modules allowed `unsafe`, to see lines of numbers as
//! numbers.

#![allow(unsafe_code)]

use crate::error::Result;
use crate::ml::try_vec;
use std::ops::{Deref, DerefMut};

/// The numbers of a line.
const LINE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(64))]
struct Line([f32; LINE]);

/// A vector of numbers of a fixed length. It may hold a few more than asked
/// for.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Aligned(Vec<Line>);

impl Aligned {
    /// At least `n` zeros.
    pub fn zeros(n: usize) -> Result<Self> {
        Ok(Self(try_vec(n.div_ceil(LINE), Line([0.0; LINE]))?))
    }
}

impl Deref for Aligned {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: a `Line` is nothing but its numbers: 64 bytes, aligned to as
        // many, so one follows the other without a gap.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * LINE) }
    }
}

impl DerefMut for Aligned {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above, and `self` is borrowed as long as the numbers.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * LINE) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_start_on_a_line() {
        for n in [0, 1, 16, 1000] {
            let mut v = Aligned::zeros(n).unwrap();
            assert!(v.len() >= n && v.as_ptr() as usize % 64 == 0);
            v.iter_mut().zip(0..).for_each(|(v, i)| *v = i as f32);
            assert!(v.clone().iter().zip(0..).all(|(v, i)| *v == i as f32));
        }
    }
}
