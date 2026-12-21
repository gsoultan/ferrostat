//! Shapes and strided views, with their dimensions inline: building and
//! transforming one never allocates.

use crate::error::{Result, StatError};

/// The most dimensions a lazy tensor may have.
pub const MAX_RANK: usize = 8;

/// The sizes of up to [`MAX_RANK`] dimensions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    d: [usize; MAX_RANK],
    n: u8,
}

impl std::fmt::Debug for Dims {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl Dims {
    /// The dimensions `d`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for more than [`MAX_RANK`]
    /// dimensions or a size that overflows.
    pub fn new(d: &[usize]) -> Result<Self> {
        if d.len() > MAX_RANK {
            return Err(StatError::InvalidParameter(
                "a lazy tensor has at most 8 dimensions",
            ));
        }
        // Counted without the zeros, so that strides cannot overflow either.
        let n = d
            .iter()
            .filter(|&&v| v != 0)
            .try_fold(1usize, |a, &b| a.checked_mul(b));
        if n.is_none_or(|n| n > isize::MAX as usize / 8) {
            return Err(StatError::InvalidParameter("tensor size overflows"));
        }
        let mut out = Self {
            d: [1; MAX_RANK],
            n: d.len() as u8,
        };
        out.d[..d.len()].copy_from_slice(d);
        Ok(out)
    }

    /// The sizes.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.d[..usize::from(self.n)]
    }

    /// The number of dimensions.
    #[must_use]
    pub fn rank(&self) -> usize {
        usize::from(self.n)
    }

    /// The number of elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.as_slice().iter().product()
    }

    pub(super) fn set(&mut self, i: usize, v: usize) {
        self.d[i] = v;
    }

    pub(super) fn push(&mut self, v: usize) {
        if self.rank() < MAX_RANK {
            self.d[self.rank()] = v;
            self.n += 1;
        }
    }

    pub(super) fn empty() -> Self {
        Self {
            d: [1; MAX_RANK],
            n: 0,
        }
    }
}

impl std::ops::Index<usize> for Dims {
    type Output = usize;
    fn index(&self, i: usize) -> &usize {
        &self.as_slice()[i]
    }
}

/// How a tensor's elements lie in a buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct View {
    /// The sizes.
    pub shape: Dims,
    /// The distance between neighbours along each dimension.
    pub strides: [isize; MAX_RANK],
    /// Where the first element is.
    pub offset: usize,
}

impl View {
    /// Row-major order from the start of the buffer.
    #[must_use]
    pub fn contiguous(shape: Dims) -> Self {
        let mut strides = [0isize; MAX_RANK];
        let mut s = 1isize;
        for i in (0..shape.rank()).rev() {
            strides[i] = s;
            s = s.wrapping_mul(shape[i].max(1).cast_signed());
        }
        Self {
            shape,
            strides,
            offset: 0,
        }
    }

    /// Whether the elements are adjacent, in row-major order.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        let mut want = 1isize;
        for i in (0..self.shape.rank()).rev() {
            match self.shape[i] {
                1 => continue,
                0 => return true,
                n => {
                    if self.strides[i] != want {
                        return false;
                    }
                    want *= n.cast_signed();
                }
            }
        }
        true
    }

    pub(super) fn permute(&self, perm: &[u8]) -> Self {
        let mut out = *self;
        for (i, &p) in perm.iter().enumerate() {
            out.shape.set(i, self.shape[usize::from(p)]);
            out.strides[i] = self.strides[usize::from(p)];
        }
        out
    }

    pub(super) fn expand(&self, shape: Dims) -> Self {
        let mut out = *self;
        for i in 0..shape.rank() {
            if self.shape[i] == 1 && shape[i] != 1 {
                out.strides[i] = 0;
            }
        }
        out.shape = shape;
        out
    }

    pub(super) fn shrink(&self, starts: &[usize; MAX_RANK], shape: Dims) -> Self {
        let mut out = *self;
        out.shape = shape;
        if shape.numel() > 0 {
            for i in 0..shape.rank() {
                out.offset = out
                    .offset
                    .wrapping_add_signed(starts[i].cast_signed() * self.strides[i]);
            }
        }
        out
    }

    pub(super) fn flip(&self, mask: u8) -> Self {
        let mut out = *self;
        for i in 0..self.shape.rank() {
            if mask >> i & 1 == 1 {
                if self.shape.numel() > 0 {
                    out.offset = out
                        .offset
                        .wrapping_add_signed((self.shape[i].cast_signed() - 1) * self.strides[i]);
                }
                out.strides[i] = -self.strides[i];
            }
        }
        out
    }

    /// The same elements as `shape`, or `None` if that takes a copy.
    pub(super) fn reshape(&self, shape: Dims) -> Option<Self> {
        if self.is_contiguous() {
            return Some(Self {
                offset: self.offset,
                ..Self::contiguous(shape)
            });
        }
        // Group the old dimensions into runs that are contiguous among
        // themselves; each must be a product of whole new dimensions.
        let old = self.coalesce();
        let mut out = Self {
            shape,
            strides: [0; MAX_RANK],
            offset: self.offset,
        };
        let mut d = shape.rank();
        for o in (0..old.shape.rank()).rev() {
            let (mut n, mut s) = (1usize, old.strides[o]);
            while d > 0 && (n < old.shape[o] || shape[d - 1] == 1) {
                d -= 1;
                out.strides[d] = s;
                n *= shape[d];
                s *= shape[d].cast_signed();
            }
            if n != old.shape[o] {
                return None;
            }
        }
        Some(out)
    }

    /// The view with size-1 dimensions dropped and dimensions that run on
    /// into each other merged.
    pub(super) fn coalesce(&self) -> Self {
        let mut out = Self {
            shape: Dims::empty(),
            strides: [0; MAX_RANK],
            offset: self.offset,
        };
        for i in 0..self.shape.rank() {
            let (n, s) = (self.shape[i], self.strides[i]);
            if n == 1 {
                continue;
            }
            let r = out.shape.rank();
            if r > 0 && out.strides[r - 1] == s * n.cast_signed() {
                let merged = out.shape[r - 1] * n;
                out.shape.set(r - 1, merged);
                out.strides[r - 1] = s;
            } else {
                out.shape.push(n);
                out.strides[r] = s;
            }
        }
        out
    }
}

/// Walks a view in row-major order, one run along the innermost dimension
/// at a time, from any element.
pub(super) struct Runs {
    v: View,
    at: [usize; MAX_RANK],
    off: isize,
}

impl Runs {
    /// From element `i` of `v`, which should be coalesced.
    pub(super) fn new(v: &View, mut i: usize) -> Self {
        let mut at = [0usize; MAX_RANK];
        let mut off = v.offset.cast_signed();
        for d in (0..v.shape.rank()).rev() {
            let n = v.shape[d].max(1);
            at[d] = i % n;
            i /= n;
            off += at[d].cast_signed() * v.strides[d];
        }
        Self { v: *v, at, off }
    }

    /// The offset, stride and length of the next run, of at most `max`
    /// elements, and moves past it.
    #[inline]
    pub(super) fn next(&mut self, max: usize) -> (usize, isize, usize) {
        let r = self.v.shape.rank();
        let start = self.off.cast_unsigned();
        if r == 0 {
            return (start, 0, 1.min(max));
        }
        let (n, s) = (self.v.shape[r - 1], self.v.strides[r - 1]);
        let len = (n - self.at[r - 1]).min(max);
        self.at[r - 1] += len;
        self.off += len.cast_signed() * s;
        let mut d = r - 1;
        while self.at[d] == self.v.shape[d] && d > 0 {
            self.off -= self.at[d].cast_signed() * self.v.strides[d];
            self.at[d] = 0;
            d -= 1;
            self.at[d] += 1;
            self.off += self.v.strides[d];
        }
        (start, s, len)
    }
}
