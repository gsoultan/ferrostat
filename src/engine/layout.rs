//! How a tensor is laid out over a mesh of devices.
//!
//! A mesh axis cuts at most one dimension of a tensor. The dimension
//! consists of one or more sections, each of which is cut evenly, so that
//! a weight that several projections share can give every device its part
//! of each. A device holds its parts in the order of the whole tensor.

use super::view::{Dims, MAX_RANK};

/// No axis.
pub(super) const FREE: u8 = u8::MAX;
/// Set in [`Cut::sec`] for the number of a list of lengths.
const LIST: u32 = 1 << 31;
/// The most sections whose lengths are written out.
const MANY: usize = 64;

/// How a dimension is cut.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Cut {
    /// The mesh axis, or [`FREE`].
    pub(super) axis: u8,
    /// The number of its equal sections, or that of a list of lengths.
    pub(super) sec: u32,
}

pub(super) const WHOLE: Cut = Cut { axis: FREE, sec: 1 };

impl Cut {
    pub(super) fn is_whole(self) -> bool {
        self.axis == FREE
    }

    pub(super) fn over(axis: u8) -> Self {
        Self { axis, sec: 1 }
    }
}

/// How a tensor lies over the mesh.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Layout {
    pub(super) cut: [Cut; MAX_RANK],
    /// Over these mesh axes, a bit each, every device holds a part of the
    /// sum, or of the maximum if `max`.
    pub(super) partial: u8,
    pub(super) max: bool,
    /// If not 0, several tensors one after another, each laid out as the
    /// list of this number less 1 says; or, if `piece` is not 0, that one
    /// of them.
    pub(super) pack: u16,
    pub(super) piece: u8,
}

impl Layout {
    /// A copy on every device.
    pub(super) const COPY: Layout = Layout {
        cut: [WHOLE; MAX_RANK],
        partial: 0,
        max: false,
        pack: 0,
        piece: 0,
    };

    /// The same with the partial results combined.
    pub(super) fn clean(self) -> Self {
        Self {
            partial: 0,
            max: false,
            ..self
        }
    }

    /// The dimension cut over `axis`.
    pub(super) fn dim_of(&self, axis: u8) -> Option<usize> {
        self.cut.iter().position(|c| c.axis == axis)
    }

    /// The axes that cut a dimension, a bit each.
    pub(super) fn axes(&self) -> u8 {
        self.cut
            .iter()
            .filter(|c| !c.is_whole())
            .fold(0, |m, c| m | 1 << (c.axis & 7))
    }

    /// Cuts the whole dimension `d` as `c` says if nothing uses its axis.
    pub(super) fn add(&mut self, d: usize, c: Cut) -> bool {
        let free = !c.is_whole()
            && self.cut[d].is_whole()
            && self.dim_of(c.axis).is_none()
            && self.partial >> (c.axis & 7) & 1 == 0;
        if free {
            self.cut[d] = c;
        }
        free
    }

    /// Whether a device can cut its part of `to` out of its part of this.
    pub(super) fn holds(&self, to: &Layout) -> bool {
        self.pack == 0
            && to.pack == 0
            && (self.partial, self.max) == (to.partial, to.max)
            && (self.cut.iter().zip(&to.cut)).all(|(a, b)| a == b || a.is_whole())
    }
}

/// The lists of section lengths that layouts refer to.
#[derive(Default, Debug)]
pub(super) struct Lists {
    all: Vec<Vec<usize>>,
    /// Those asked for, equal lengths or not.
    known: Vec<Vec<usize>>,
}

impl Lists {
    /// The number for sections of these lengths.
    pub(super) fn sec(&mut self, l: &[usize]) -> u32 {
        if l.windows(2).all(|w| w[0] == w[1]) {
            return l.len().max(1) as u32;
        }
        let i = self.all.iter().position(|x| x == l).unwrap_or_else(|| {
            self.all.push(l.to_vec());
            self.all.len() - 1
        });
        LIST | i as u32
    }

    /// Remembers sections asked for.
    pub(super) fn know(&mut self, l: &[usize]) {
        if !self.known.iter().any(|x| x == l) {
            self.known.push(l.to_vec());
        }
    }

    /// The number of equal sections, if they are.
    pub(super) fn equal(sec: u32) -> Option<usize> {
        (sec & LIST == 0).then_some(sec as usize)
    }

    /// The lengths of the sections of a dimension of `n`, if not too many.
    fn lengths(&self, sec: u32, n: usize) -> Option<Vec<usize>> {
        match Self::equal(sec) {
            Some(k) if k > MANY || k == 0 => None,
            Some(k) => Some(vec![n / k; k]),
            None => self.all.get((sec & !LIST) as usize).cloned(),
        }
    }

    /// Calls `f` with the start and length of each section.
    pub(super) fn each(&self, sec: u32, n: usize, mut f: impl FnMut(usize, usize)) {
        if let Some(k) = Self::equal(sec) {
            let l = n / k.max(1);
            (0..k).for_each(|i| f(i * l, l));
        } else if let Some(l) = self.all.get((sec & !LIST) as usize) {
            let mut at = 0;
            for &l in l {
                f(at, l);
                at += l;
            }
        }
    }

    /// The cut of elements `at..at + len` of a dimension of `n` cut as `c`,
    /// if they are whole sections, over `p` devices.
    pub(super) fn slice(&mut self, c: Cut, n: usize, at: usize, len: usize) -> Option<Cut> {
        let sec = if let Some(k) = Self::equal(c.sec) {
            let l = n / k.max(1);
            if l == 0 || !at.is_multiple_of(l) || !len.is_multiple_of(l) || len == 0 {
                return None;
            }
            (len / l) as u32
        } else {
            let l = self.lengths(c.sec, n)?;
            let first = starts(&l).position(|s| s == at)?;
            let end = starts(&l).position(|s| s == at + len)?;
            if end <= first {
                return None;
            }
            self.sec(&l[first..end])
        };
        Some(Cut { axis: c.axis, sec })
    }

    /// The cut of a dimension of `n` that holds parts of the given starts,
    /// lengths and cuts, all over `axis`, and zeros elsewhere, over `p`
    /// devices.
    pub(super) fn join(
        &mut self,
        n: usize,
        parts: &[(usize, usize, Cut)],
        axis: u8,
        p: usize,
    ) -> Option<Cut> {
        // Sections somebody asked for, if the parts are whole ones.
        for i in 0..self.known.len() {
            let l = &self.known[i];
            if l.iter().sum::<usize>() != n || l.iter().any(|l| l % p != 0) {
                continue;
            }
            let sec = self.sec(&self.known[i].clone());
            let c = Cut { axis, sec };
            if (parts.iter()).all(|&(at, len, had)| self.slice(c, n, at, len) == Some(had)) {
                return Some(c);
            }
        }
        let mut l = Vec::new();
        let mut end = 0;
        for &(at, len, c) in parts {
            if at < end {
                return None;
            }
            if at > end {
                l.push(at - end);
            }
            l.extend(self.lengths(c.sec, len)?);
            end = at + len;
        }
        if end < n {
            l.push(n - end);
        }
        if l.len() > MANY || l.iter().any(|l| l % p != 0) {
            return None;
        }
        let sec = self.sec(&l);
        Some(Cut { axis, sec })
    }

    /// How a reshape from `from` to `to` moves the cuts of `lay`: the cuts
    /// of the source it can keep, and those of the result. `sizes` are
    /// those of the mesh.
    pub(super) fn reshape(
        &self,
        from: &Dims,
        to: &Dims,
        lay: &Layout,
        sizes: &[usize],
    ) -> (Layout, Layout) {
        let mut src = Layout {
            cut: [WHOLE; MAX_RANK],
            ..*lay
        };
        let mut out = src;
        if from.numel() == 0 {
            return (src, out);
        }
        let (a, b) = (from.as_slice(), to.as_slice());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            // The smallest groups of equal products.
            let (i0, j0) = (i, j);
            let (mut x, mut y) = (a[i], b[j]);
            (i, j) = (i + 1, j + 1);
            while x != y {
                if x < y {
                    x *= a[i];
                    i += 1;
                } else {
                    y *= b[j];
                    j += 1;
                }
            }
            if i == i0 + 1 && j == j0 + 1 {
                src.cut[i0] = lay.cut[i0];
                out.cut[j0] = lay.cut[i0];
                continue;
            }
            let Some(d) = (i0..i).find(|&d| !lay.cut[d].is_whole()) else {
                continue;
            };
            let c = lay.cut[d];
            let p = sizes[usize::from(c.axis)];
            let (Some(k), before) = (Self::equal(c.sec), a[i0..d].iter().product::<usize>()) else {
                continue;
            };
            let k = k * before;
            let mut lead = 1;
            for (e, &n) in b.iter().enumerate().take(j).skip(j0) {
                if k % lead == 0 && n > 1 && n % (k / lead * p) == 0 && k / lead < LIST as usize {
                    src.cut[d] = c;
                    out.cut[e] = Cut {
                        axis: c.axis,
                        sec: (k / lead) as u32,
                    };
                    break;
                }
                lead *= n;
            }
        }
        (src, out)
    }
}

/// Where each section starts, and the end.
fn starts(l: &[usize]) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(0).chain(l.iter().scan(0, |at, &l| {
        *at += l;
        Some(*at)
    }))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn cut(axis: u8, sec: u32) -> Cut {
        Cut { axis, sec }
    }

    #[test]
    fn a_reshape_carries_the_cuts() {
        let l = Lists::default();
        let d = |s: &[usize]| Dims::new(s).unwrap();
        let go = |from: &[usize], to: &[usize], cuts: &[(usize, Cut)]| {
            let mut lay = Layout::COPY;
            for &(i, c) in cuts {
                lay.cut[i] = c;
            }
            let (src, out) = l.reshape(&d(from), &d(to), &lay, &[2, 4]);
            (src == lay, out.cut)
        };
        // Merged behind 3 others, each row of them is a section.
        let (kept, c) = go(&[3, 8], &[24], &[(1, cut(1, 1))]);
        assert!(kept && c[0] == cut(1, 3));
        // And back.
        let (kept, c) = go(&[24], &[3, 8], &[(0, cut(1, 3))]);
        assert!(kept && c[0] == WHOLE && c[1] == cut(1, 1));
        // Heads out of features, with a dimension before untouched.
        let (kept, c) = go(
            &[6, 5, 32],
            &[6, 5, 8, 4],
            &[(0, cut(0, 1)), (2, cut(1, 1))],
        );
        assert!(kept && c[0] == cut(0, 1) && c[2] == cut(1, 1));
        // Three sections of heads.
        let (kept, c) = go(&[96], &[3, 8, 4], &[(0, cut(1, 3))]);
        assert!(kept && c[0] == WHOLE && c[1] == cut(1, 1));
        // Two cuts in a group: the first stays.
        let (kept, c) = go(&[4, 8], &[32], &[(0, cut(0, 1)), (1, cut(1, 1))]);
        assert!(!kept && c[0] == cut(0, 1));
        // A part of 1 of 2 elements over 4 devices cannot be split off.
        let (kept, c) = go(&[8], &[2, 4], &[(0, cut(1, 1))]);
        assert!(!kept && c == [WHOLE; MAX_RANK]);
    }

    #[test]
    fn sections_are_sliced_and_joined() {
        let mut l = Lists::default();
        let list = l.sec(&[4, 8, 4]);
        let c = cut(0, list);
        assert_eq!(l.slice(c, 16, 4, 8), Some(cut(0, 1)));
        assert_eq!(l.slice(c, 16, 4, 12), Some(cut(0, l.sec(&[8, 4]))));
        assert_eq!(l.slice(c, 16, 2, 4), None);
        let one = cut(0, 1);
        // A gradient of the middle takes the sections that were asked for.
        assert_eq!(
            l.join(16, &[(8, 4, one)], 0, 2),
            Some(cut(0, l.sec(&[8, 4, 4])))
        );
        l.know(&[4, 8, 4]);
        assert_eq!(l.join(16, &[(4, 8, one)], 0, 2), Some(c));
        assert_eq!(
            l.join(12, &[(0, 4, one), (4, 8, cut(0, 2))], 0, 2),
            Some(cut(0, 3))
        );
        assert_eq!(l.join(5, &[(0, 4, one)], 0, 2), None);
    }
}
