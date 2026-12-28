//! Kernels between a row and many others, sixteen at a time.
//!
//! The others lie in groups of sixteen, each by column, so that one vector
//! instruction works on eight of them. A squared distance comes from the
//! product of two rows and their sizes, about a common centre, and
//! exponentials are taken eight at a time.

use super::try_vec;
use crate::error::Result;

/// Rows of a group.
pub(super) const GROUP: usize = 16;

/// Numbers of the rows of a group.
pub(super) type Lanes = [f64; GROUP];

/// Groups that several rows go through before the next, to stay in cache.
const NEAR: usize = 16;

/// Rows that go through them together, at most.
const ROWS: usize = 16;

/// Numbers of those rows.
const ROOM: usize = 1024;

/// A kernel with its `γ` resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Kern {
    /// `a · b`, `exp(−γ ‖a − b‖²)`, `(γ a · b + coef0)^degree` or
    /// `tanh(γ a · b + coef0)`.
    pub kind: u8,
    pub gamma: f64,
    pub coef0: f64,
    pub degree: i32,
}

impl Kern {
    /// The kernel of a row and itself.
    pub fn own(&self, a: &[f64]) -> f64 {
        let size = || a.iter().map(|v| v * v).sum::<f64>();
        match self.kind {
            0 => size(),
            1 => 1.0,
            2 => (self.gamma * size() + self.coef0).powi(self.degree),
            _ => (self.gamma * size() + self.coef0).tanh(),
        }
    }

    /// The kernels of a row of size `own` and those of `sizes`, from their
    /// products.
    #[inline(always)]
    fn finish(&self, own: f64, sizes: &Lanes, dots: &mut Lanes) {
        match self.kind {
            0 => {}
            1 => {
                for (v, s) in dots.iter_mut().zip(sizes) {
                    let square = own + s - 2.0 * *v;
                    *v = -self.gamma * if square > 0.0 { square } else { 0.0 };
                }
                exp(dots);
            }
            2 => {
                let mut power = self.degree.unsigned_abs();
                let mut base = dots.map(|v| self.gamma * v + self.coef0);
                *dots = [1.0; GROUP];
                while power > 0 {
                    if power & 1 == 1 {
                        dots.iter_mut().zip(&base).for_each(|(v, b)| *v *= b);
                    }
                    power >>= 1;
                    base.iter_mut().for_each(|b| *b *= *b);
                }
            }
            _ => dots
                .iter_mut()
                .for_each(|v| *v = (self.gamma * *v + self.coef0).tanh()),
        }
    }
}

/// `eˣ` of numbers that aren't above 0, to 2 units in the last place.
#[inline(always)]
fn exp(v: &mut Lanes) {
    // The nearest whole number of ln 2, in the low bits of a large float.
    const BIG: f64 = 6_755_399_441_055_744.0;
    const LN2_HIGH: f64 = 6.931_471_803_691_238e-1;
    const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;
    // 1/13! down to 1/3!.
    const TERMS: [f64; 11] = [
        1.605_904_383_682_161_3e-10,
        2.087_675_698_786_81e-9,
        2.505_210_838_544_172e-8,
        2.755_731_922_398_589e-7,
        2.755_731_922_398_589_3e-6,
        2.480_158_730_158_73e-5,
        1.984_126_984_126_984e-4,
        1.388_888_888_888_889e-3,
        8.333_333_333_333_333e-3,
        4.166_666_666_666_666_4e-2,
        1.666_666_666_666_666_6e-1,
    ];
    for v in v.iter_mut() {
        // Below this the result has no bits left worth the name.
        let x = if *v > -700.0 { *v } else { -700.0 };
        let t = x * std::f64::consts::LOG2_E + BIG;
        let n = t - BIG;
        let r = (x - n * LN2_HIGH) - n * LN2_LOW;
        let mut p = 0.0;
        for c in TERMS {
            p = p * r + c;
        }
        let p = 1.0 + (r + r * r * (0.5 + r * p));
        let scale = f64::from_bits((t.to_bits() << 52).wrapping_add(1023 << 52));
        *v = if *v > -700.0 { p * scale } else { 0.0 };
    }
}

/// Rows in groups, for their kernels with others.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Groups {
    kern: Kern,
    d: usize,
    /// Taken from every row, where that changes no kernel.
    centre: Vec<f64>,
    /// `d` columns a group; the places past the last row hold 0.
    cols: Vec<Lanes>,
    sizes: Vec<Lanes>,
}

impl Groups {
    /// `groups` groups of rows of `d` numbers around the mean of `rows`.
    pub fn new<'r>(
        kern: Kern,
        d: usize,
        groups: usize,
        rows: impl Iterator<Item = &'r [f64]>,
    ) -> Result<Self> {
        let mut centre = try_vec(d, 0.0)?;
        if kern.kind == 1 {
            let mut n = 0.0;
            for row in rows {
                n += 1.0;
                for (c, v) in centre.iter_mut().zip(row) {
                    *c += (v - *c) / n;
                }
            }
        }
        Ok(Self {
            kern,
            d,
            centre,
            cols: try_vec(groups.saturating_mul(d), [0.0; GROUP])?,
            sizes: try_vec(groups, [0.0; GROUP])?,
        })
    }

    /// Puts `row` at place `at` of all the groups'.
    pub fn put(&mut self, at: usize, row: &[f64]) {
        let (g, lane) = (at / GROUP, at % GROUP);
        let mut size = 0.0;
        let cols = self.cols[g * self.d..].iter_mut();
        for ((c, v), m) in cols.zip(row).zip(&self.centre) {
            let v = v - m;
            c[lane] = v;
            size += v * v;
        }
        self.sizes[g][lane] = size;
    }

    /// Calls `f(row, group, kernels)` for each of the rows `row(0)`, … that
    /// are `count`, and the groups from `first` to `last`, those of a row in
    /// order.
    #[inline]
    pub fn each<'r>(
        &self,
        row: impl Fn(usize) -> &'r [f64],
        count: usize,
        (first, last): (usize, usize),
        mut f: impl FnMut(usize, usize, &Lanes),
    ) -> Result<()> {
        let d = self.d;
        let mut small = [0.0; ROOM];
        let mut large = Vec::new();
        let room = if d <= ROOM {
            &mut small[..]
        } else {
            large = try_vec(d, 0.0)?;
            &mut large[..]
        };
        let most = (room.len() / d.max(1)).clamp(1, ROWS);
        let mut own = [0.0; ROWS];
        let mut from = 0;
        while from < count {
            let rows = most.min(count - from);
            for (i, (q, own)) in room
                .chunks_exact_mut(d)
                .zip(&mut own)
                .take(rows)
                .enumerate()
            {
                *own = 0.0;
                for ((q, v), m) in q.iter_mut().zip(row(from + i)).zip(&self.centre) {
                    *q = v - m;
                    *own += *q * *q;
                }
            }
            for start in (first..last).step_by(NEAR) {
                let end = (start + NEAR).min(last);
                for (i, (q, &own)) in room.chunks_exact(d).zip(&own).take(rows).enumerate() {
                    super::tree::simd::fused(
                        #[inline(always)]
                        |fma| {
                            let groups = self.cols[start * d..end * d].chunks_exact(d);
                            let sizes = &self.sizes[start..end];
                            for (g, (group, sizes)) in groups.zip(sizes).enumerate() {
                                let mut dots = dots(fma, q, group);
                                self.kern.finish(own, sizes, &mut dots);
                                f(from + i, start + g, &dots);
                            }
                        },
                    );
                }
            }
            from += rows;
        }
        drop(large);
        Ok(())
    }
}

/// `sum + a b`.
#[inline(always)]
fn add(fma: bool, sum: f64, a: f64, b: f64) -> f64 {
    if fma {
        a.mul_add(b, sum)
    } else {
        a * b + sum
    }
}

/// The products of `q` with the rows of a group.
#[inline(always)]
fn dots(fma: bool, q: &[f64], group: &[Lanes]) -> Lanes {
    const HALF: usize = GROUP / 2;
    let (mut a, mut b) = ([0.0; HALF], [0.0; HALF]);
    for (&q, c) in q.iter().zip(group) {
        for i in 0..HALF {
            a[i] = add(fma, a[i], q, c[i]);
        }
        for i in 0..HALF {
            b[i] = add(fma, b[i], q, c[HALF + i]);
        }
    }
    let mut out = [0.0; GROUP];
    out[..HALF].copy_from_slice(&a);
    out[HALF..].copy_from_slice(&b);
    out
}

/// Weighted sums of a row's kernels with the support vectors of a machine:
/// `kinds` of rows, each with a weight in some of the sums.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Machine {
    groups: Groups,
    /// `each` lots of weights a group.
    weights: Vec<Lanes>,
    /// The sum that each lot goes to.
    sums: Vec<u32>,
    each: usize,
    start: Vec<f64>,
}

impl Machine {
    /// `rows` in runs of a kind; `sum(kind, lot)` is where a kind's lots of
    /// weights go and `weights(row, lot)` a row's weight. The sums start as
    /// `start`.
    pub fn new(
        kern: Kern,
        x: &crate::linalg::Matrix,
        kinds: &[usize],
        each: usize,
        start: Vec<f64>,
        sum: impl Fn(usize, usize) -> usize,
        weight: impl Fn(usize, usize) -> f64,
    ) -> Result<Self> {
        let count = kinds.iter().map(|n| n.div_ceil(GROUP)).sum::<usize>();
        let d = x.cols();
        let all = x.as_slice().chunks_exact(d.max(1));
        let mut groups = Groups::new(kern, d, count, all)?;
        let mut weights = try_vec(count * each, [0.0; GROUP])?;
        let mut sums = try_vec(count * each, 0u32)?;
        let (mut g, mut row) = (0, 0);
        for (kind, &n) in kinds.iter().enumerate() {
            let filled = g..g + n.div_ceil(GROUP);
            for s in filled.clone() {
                for lot in 0..each {
                    sums[s * each + lot] = sum(kind, lot) as u32;
                }
            }
            for i in 0..n {
                groups.put(g * GROUP + i, x.row(row));
                for lot in 0..each {
                    weights[(g + i / GROUP) * each + lot][i % GROUP] = weight(row, lot);
                }
                row += 1;
            }
            g = filled.end;
        }
        Ok(Self {
            groups,
            weights,
            sums,
            each,
            start,
        })
    }

    /// The sums of each of `count` rows, into `out`.
    pub fn sums<'r>(
        &self,
        row: impl Fn(usize) -> &'r [f64],
        count: usize,
        out: &mut [f64],
    ) -> Result<()> {
        let k = self.start.len();
        for o in out.chunks_exact_mut(k) {
            o.copy_from_slice(&self.start);
        }
        let all = (0, self.groups.sizes.len());
        self.groups.each(row, count, all, |i, g, kernels| {
            let lots = g * self.each..(g + 1) * self.each;
            for (w, &s) in self.weights[lots.clone()].iter().zip(&self.sums[lots]) {
                // Eight sums, then one: quicker than one after another.
                let mut part = [0.0; GROUP / 2];
                let (w, k8) = (
                    w.as_chunks::<{ GROUP / 2 }>().0,
                    kernels.as_chunks::<{ GROUP / 2 }>().0,
                );
                for (w, v) in w.iter().zip(k8) {
                    for ((p, w), v) in part.iter_mut().zip(w).zip(v) {
                        *p += w * v;
                    }
                }
                out[i * k + s as usize] += part.iter().sum::<f64>();
            }
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::linalg::Matrix;
    use crate::random::Rng;

    #[test]
    fn exponentials_are_close() {
        let mut rng = Rng::seed_from_u64(1);
        for scale in [1e-9, 1.0, 40.0, 690.0] {
            for _ in 0..2000 {
                let x: Lanes = std::array::from_fn(|_| -scale * rng.next_f64());
                let mut y = x;
                exp(&mut y);
                for (y, x) in y.iter().zip(x) {
                    let want = x.exp();
                    assert!((y - want).abs() <= 5e-16 * want, "{x}: {y} {want}");
                }
            }
        }
        let mut y = [-1e9; GROUP];
        y[0] = 0.0;
        exp(&mut y);
        assert_eq!((y[0], y[1]), (1.0, 0.0));
    }

    #[test]
    fn groups_give_the_kernels() {
        let mut rng = Rng::seed_from_u64(2);
        for d in [1, 3, 20, 1500] {
            let n = 45;
            let v = (0..n * d).map(|_| 100.0 + rng.standard_normal()).collect();
            let x = Matrix::from_vec(n, d, v).unwrap();
            for kind in 0..4 {
                let kern = Kern {
                    kind,
                    gamma: 0.7 / d as f64 / if kind > 1 { 1e4 } else { 1.0 },
                    coef0: 0.5,
                    degree: 3,
                };
                let rows = x.as_slice().chunks_exact(d);
                let mut g = Groups::new(kern, d, n.div_ceil(GROUP), rows).unwrap();
                for i in 0..n {
                    g.put(i, x.row(i));
                }
                let mut seen = 0;
                g.each(
                    |i| x.row(i),
                    n,
                    (0, 3),
                    |i, g, kernels| {
                        for (lane, v) in kernels.iter().enumerate() {
                            let j = g * GROUP + lane;
                            if j >= n {
                                continue;
                            }
                            let (a, b) = (x.row(i), x.row(j));
                            let dot: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();
                            let inner = kern.gamma * dot + kern.coef0;
                            let want = match kind {
                                0 => dot,
                                1 => (-kern.gamma * super::super::sq_dist(a, b)).exp(),
                                2 => inner.powi(3),
                                _ => inner.tanh(),
                            };
                            assert!((v - want).abs() <= 1e-11 * want.abs(), "{kind} {v} {want}");
                            seen += 1;
                        }
                    },
                )
                .unwrap();
                assert_eq!(seen, n * n);
            }
        }
    }
}
