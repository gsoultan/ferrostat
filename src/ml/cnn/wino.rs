//! Convolutions with windows of 3×3 and their gradients by Winograd's
//! F(4×4, 3×3) (Lavin and Gray, 2016): a tile of 4×4 outputs takes 36
//! multiplications for each pair of channels, not 144.
//!
//! Maps are `[row, column, channel]`, so that the transforms run over whole
//! vectors of channels, and what is left is 36 matrix products of tiles by
//! channels. All three passes use the same products: the gradients are the
//! adjoints of the transforms.
//!
//! Tiles go through in groups that fit in the core's own cache, `[point, tile,
//! channel]`, so that the transforms don't jump about memory. The products run
//! point by point over as many groups as it takes for the weights at a point to
//! be worth fetching: one if all weights fit in the cache, many if not. What
//! comes out is pooled before it is stored, so that no map is kept that isn't
//! needed later.
//!
//! The weights at the points come in strips of output channels, as wide as the
//! CPU's kernels, and once more in strips of input channels for the way back.

use super::{direct, tiled};
use crate::error::Result;
use crate::ml::tree::simd::fused;
use crate::tensor::aligned::Aligned;
use crate::tensor::strips::{height, times, width, Lie};
use crate::tensor::tiles;

/// Outputs of a tile along a side, and inputs that it reads.
const OUT: usize = 4;
const IN: usize = 6;
/// Products for a pair of channels.
pub(super) const POINTS: usize = IN * IN;
/// The taps of a window.
pub(super) const TAPS: usize = 9;

/// Bytes of a core's own cache that a pass fills with tiles, or with weights if
/// they are this small.
const CACHE: usize = 1 << 20;

/// The most channels in for which windows are multiplied as they are.
const FEW: usize = 16;

/// Tiles that share a fetch of larger weights.
const TILES: usize = 56;
/// Channels that a product takes at a time, so that what stays the same from
/// one group to the next stays in the nearest cache.
const STEPS: usize = 84;
/// The most groups that hold them.
const MOST: usize = 64;

/// How a convolution is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Way {
    /// As it is defined, see [`direct`].
    Direct,
    /// By this module's transforms.
    Points,
    /// On the processor's matrix units, see [`tiled`].
    Tiles,
    /// The same with every number as the sum of two halves, which is nearly as
    /// exact as the others. There is no way back.
    Fine,
}

impl Way {
    /// The faster one that keeps to whole `f32`s.
    pub fn whole(inp: usize) -> Self {
        if inp <= FEW {
            Self::Direct
        } else {
            Self::Points
        }
    }
}

/// The size of a convolution whose output is as large as its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub h: usize,
    pub w: usize,
    /// Channels in and out.
    pub inp: usize,
    pub out: usize,
    /// Whether the output is the largest of each 2×2 square.
    pub pool: bool,
    pub way: Way,
}

impl Shape {
    /// With the fastest way that this processor has.
    pub fn new([h, w]: [usize; 2], [inp, out]: [usize; 2], pool: bool) -> Self {
        let way = if tiles::have() {
            Way::Tiles
        } else {
            Way::whole(inp)
        };
        Self {
            h,
            w,
            inp,
            out,
            pool,
            way,
        }
    }

    pub fn weights(&self) -> usize {
        TAPS * self.inp * self.out
    }

    /// The height and width of what comes out.
    pub fn after(&self) -> (usize, usize) {
        if self.pool {
            (self.h / 2, self.w / 2)
        } else {
            (self.h, self.w)
        }
    }

    /// Numbers that go in for each picture, and that come out.
    pub fn sizes(&self) -> (usize, usize) {
        let (h, w) = self.after();
        (self.h * self.w * self.inp, h * w * self.out)
    }

    fn down(&self) -> usize {
        self.h.div_ceil(OUT)
    }

    fn across(&self) -> usize {
        self.w.div_ceil(OUT)
    }

    /// The channels in and out, with room for whole strips.
    fn strips(&self) -> [usize; 2] {
        [self.inp, self.out].map(|n| n.next_multiple_of(width()))
    }

    /// Numbers that [`transform`] writes: the weights at the points, and those
    /// turned around.
    pub fn points(&self) -> [usize; 2] {
        let [a, b] = self.strips();
        match self.way {
            Way::Direct => direct::points(self),
            Way::Points => [POINTS * self.inp * b, POINTS * self.out * a],
            Way::Tiles | Way::Fine => tiled::points(self),
        }
    }

    /// Numbers of the gradient that [`backward`] writes for [`gather`].
    pub fn slopes(&self) -> usize {
        match self.way {
            Way::Tiles => tiled::slopes(self),
            _ => self.points()[0],
        }
    }

    /// Tiles of a group, and groups that go through at once.
    fn groups(&self, n: usize) -> [usize; 2] {
        let [a, b] = self.strips();
        let all = n * self.down() * self.across();
        let small = POINTS * self.inp * b * size_of::<f32>() <= CACHE;
        // Whole tiles of the kernels', at least two for the weights' gradient.
        let fit = CACHE / (POINTS * size_of::<f32>() * if small { a + b } else { a.max(b) });
        let tiles = (fit / height()).max(2) * height();
        let tiles = tiles.min(all);
        let groups = if small { 1 } else { TILES.div_ceil(tiles) };
        [tiles, groups.min(all.div_ceil(tiles.max(1))).min(MOST)]
    }
}

/// Memory for passes of some shapes.
#[derive(Default)]
pub(super) struct Room {
    pub xw: Aligned,
    pub yw: Aligned,
    /// A group's outputs before they are pooled.
    pub full: Aligned,
}

impl Room {
    /// For passes of up to `n` pictures.
    pub fn new(shapes: &[Shape], n: usize) -> Result<Self> {
        let of = |s: &Shape| {
            match s.way {
                Way::Direct => return direct::room(s),
                Way::Tiles | Way::Fine => return tiled::room(s, n),
                Way::Points => {}
            }
            let ([tiles, groups], [a, b]) = (s.groups(n), s.strips());
            let all = POINTS * tiles * groups;
            [all * a, all * b, tiles * OUT * OUT * s.out]
        };
        let most = |i: usize| shapes.iter().map(|s| of(s)[i]).max().unwrap_or(0);
        Ok(Self {
            xw: Aligned::zeros(most(0))?,
            yw: Aligned::zeros(most(1))?,
            full: Aligned::zeros(most(2))?,
        })
    }
}

/// Channels that are transformed at once.
const L: usize = 16;

/// A few channels.
#[derive(Clone, Copy)]
struct V([f32; L]);

impl V {
    /// Those of `s` from `at` on, and zeros past its end.
    #[inline(always)]
    fn at(s: &[f32], at: usize) -> Self {
        let s = &s[at.min(s.len())..];
        if let Some(v) = s.first_chunk() {
            return Self(*v);
        }
        let mut v = [0.0; L];
        v.iter_mut().zip(s).for_each(|(v, s)| *v = *s);
        Self(v)
    }

    /// Writes as many as `to` has from `at` on.
    #[inline(always)]
    fn put(self, to: &mut [f32], at: usize) {
        let to = &mut to[at..];
        if let Some(t) = to.first_chunk_mut() {
            *t = self.0;
        } else {
            to.iter_mut().zip(self.0).for_each(|(t, v)| *t = v);
        }
    }
}

macro_rules! each {
    ($($op:ident $f:ident $s:tt;)*) => {$(
        impl std::ops::$op for V {
            type Output = Self;
            #[inline(always)]
            fn $f(mut self, by: Self) -> Self {
                for (a, b) in self.0.iter_mut().zip(by.0) {
                    *a $s b;
                }
                self
            }
        }
    )*};
}
each! { Add add +=; Sub sub -=; }

impl std::ops::Mul<V> for f32 {
    type Output = V;
    #[inline(always)]
    fn mul(self, mut by: V) -> V {
        by.0.iter_mut().for_each(|v| *v *= self);
        by
    }
}

/// Six inputs as a polynomial's values at 0, ±1, ±2 and infinity.
#[inline(always)]
fn into_points(x: [V; 6]) -> [V; 6] {
    let [a, b, c, d, e, f] = x;
    let (p, q) = (e - 4.0 * c, d - 4.0 * b);
    let (r, s) = (e - c, 2.0 * (d - b));
    [
        4.0 * (a - c) + (e - c),
        p + q,
        p - q,
        r + s,
        r - s,
        4.0 * (b - d) + (f - d),
    ]
}

/// The adjoint of [`into_points`].
#[inline(always)]
fn from_points(x: [V; 6]) -> [V; 6] {
    let [a, b, c, d, e, f] = x;
    let (p, q) = (b + c, b - c);
    let (r, s) = (d + e, 2.0 * (d - e));
    [
        4.0 * a,
        4.0 * (f - q) - s,
        -5.0 * a - 4.0 * p - r,
        q + s - 5.0 * f,
        a + p + r,
        f,
    ]
}

/// Four outputs from the products at six points.
#[inline(always)]
fn read(x: [V; 6]) -> [V; 4] {
    let [a, b, c, d, e, f] = x;
    let (p, q) = (b + c, b - c);
    let (r, s) = (d + e, d - e);
    [a + p + r, q + 2.0 * s, p + 4.0 * r, q + 8.0 * s + f]
}

/// The adjoint of [`read`].
#[inline(always)]
fn spread(x: [V; 4]) -> [V; 6] {
    let [a, b, c, d] = x;
    let (p, q) = (a + c, b + d);
    let (r, s) = (a + 4.0 * c, 2.0 * b + 8.0 * d);
    [a, p + q, p - q, r + s, r - s, d]
}

const SIXTH: f32 = 1.0 / 6.0;

/// A line of a window's three taps.
#[inline(always)]
fn weigh(x: [V; 3]) -> [V; 6] {
    let [a, b, c] = x;
    let p = -SIXTH * (a + c);
    let q = SIXTH * b;
    let r = 0.25 * SIXTH * a + SIXTH * c;
    let s = 0.5 * SIXTH * b;
    [0.25 * a, p - q, p + q, r + s, r - s, c]
}

/// The adjoint of [`weigh`].
#[inline(always)]
fn unweigh(x: [V; 6]) -> [V; 3] {
    let [a, b, c, d, e, f] = x;
    let (p, q) = (-SIXTH * (b + c), SIXTH * (c - b));
    let (r, s) = (SIXTH * (d + e), 0.5 * SIXTH * (d - e));
    [0.25 * a + p + 0.25 * r, q + s, p + r + f]
}

/// Writes the weights, `[tap, in, out]`, at the points: `[point, strip, in,
/// out]`, then `[point, strip, out, in]`, the last of each the ones of a strip.
pub(super) fn transform(s: &Shape, w: &[f32], ww: &mut [f32]) {
    match s.way {
        Way::Direct => return direct::transform(s, w, ww),
        Way::Tiles | Way::Fine => return tiled::transform(s, w, ww),
        Way::Points => {}
    }
    let Shape { inp, out, .. } = *s;
    let (n, wide, [a, b]) = (inp * out, width(), s.strips());
    let w: [&[f32]; TAPS] = std::array::from_fn(|i| &w[i * n..(i + 1) * n]);
    let (ahead, back) = ww.split_at_mut(POINTS * inp * b);
    let mut ahead = lanes::<POINTS>(ahead, inp * b);
    let mut back = lanes::<POINTS>(back, out * a);
    fused(
        #[inline(always)]
        |_| {
            for i in 0..inp {
                for o in (0..out).step_by(L) {
                    let part: [[V; 6]; 3] = std::array::from_fn(|j| {
                        weigh(std::array::from_fn(|k| {
                            V::at(&w[3 * k + j][i * out..(i + 1) * out], o)
                        }))
                    });
                    for p in 0..IN {
                        let v = weigh(std::array::from_fn(|j| part[j][p]));
                        for (q, v) in v.into_iter().enumerate() {
                            // Strips may be narrower than what is transformed.
                            for (c, v) in v.0.into_iter().enumerate().take(out - o) {
                                let o = o + c;
                                let at = (o / wide * inp + i) * wide + o % wide;
                                ahead[IN * p + q][at] = v;
                                let at = (i / wide * out + o) * wide + i % wide;
                                back[IN * p + q][at] = v;
                            }
                        }
                    }
                }
            }
        },
    );
}

/// Adds the gradient by the weights at the points, laid out as [`transform`]
/// does, to that by the weights.
pub(super) fn gather(s: &Shape, gw: &[f32], g: &mut [f32]) {
    match s.way {
        Way::Direct => return direct::gather(s, gw, g),
        Way::Tiles | Way::Fine => return tiled::gather(s, gw, g),
        Way::Points => {}
    }
    let Shape { inp, out, .. } = *s;
    let (wide, b) = (width(), s.strips()[1]);
    let mut g = lanes::<TAPS>(g, inp * out);
    let gw: [&[f32]; POINTS] = std::array::from_fn(|i| &gw[i * inp * b..(i + 1) * inp * b]);
    fused(
        #[inline(always)]
        |_| {
            for from in (0..out).step_by(wide) {
                for i in 0..inp {
                    for c in (0..wide.min(out - from)).step_by(L) {
                        let at = (from / wide * inp + i) * wide;
                        let part: [[V; 3]; IN] = std::array::from_fn(|j| {
                            unweigh(std::array::from_fn(|k| {
                                V::at(&gw[IN * k + j][at..at + wide], c)
                            }))
                        });
                        for p in 0..3 {
                            let v = unweigh(std::array::from_fn(|j| part[j][p]));
                            for (q, v) in v.into_iter().enumerate() {
                                let to = &mut g[3 * p + q][i * out..(i + 1) * out];
                                (V::at(to, from + c) + v).put(to, from + c);
                            }
                        }
                    }
                }
            }
        },
    );
}

/// `N` parts of `n` numbers each.
fn lanes<const N: usize>(s: &mut [f32], n: usize) -> [&mut [f32]; N] {
    let mut parts = s.chunks_exact_mut(n);
    std::array::from_fn(|_| parts.next().unwrap_or_default())
}

/// A group: tiles `from..to` of all pictures'.
struct Part<'a> {
    s: &'a Shape,
    from: usize,
    to: usize,
}

impl Part<'_> {
    fn tiles(&self) -> usize {
        self.to - self.from
    }

    /// Calls `f(tile, picture, row, column)`, the last two of the tile's first
    /// output.
    #[inline(always)]
    fn each(&self, mut f: impl FnMut(usize, usize, usize, usize)) {
        let (down, across) = (self.s.down(), self.s.across());
        for t in self.from..self.to {
            let r = t / across;
            f(t - self.from, r / down, r % down * OUT, t % across * OUT);
        }
    }

    /// Writes the tiles' inputs at the points.
    fn load(&self, x: &[f32], xw: &mut [f32]) {
        let Shape { h, w, inp, .. } = *self.s;
        let wide = self.s.strips()[0];
        let mut xw = lanes::<POINTS>(xw, self.tiles() * wide);
        fused(
            #[inline(always)]
            |_| {
                self.each(
                    #[inline(always)]
                    |t, p, r, c| {
                        let zero: &[f32] = &[];
                        // The tile's inputs, none beyond the edges.
                        let x: [[&[f32]; IN]; IN] = std::array::from_fn(|i| {
                            std::array::from_fn(|j| {
                                let (i, j) = (r + i, c + j);
                                if i == 0 || i > h || j == 0 || j > w {
                                    return zero;
                                }
                                &x[((p * h + i - 1) * w + j - 1) * inp..][..inp]
                            })
                        });
                        for c in (0..inp).step_by(L) {
                            let part: [[V; IN]; IN] = std::array::from_fn(|j| {
                                into_points(std::array::from_fn(|i| V::at(x[i][j], c)))
                            });
                            for i in 0..IN {
                                let v = into_points(std::array::from_fn(|j| part[j][i]));
                                for (j, v) in v.into_iter().enumerate() {
                                    v.put(&mut xw[IN * i + j][t * wide..(t + 1) * wide], c);
                                }
                            }
                        }
                    },
                );
            },
        );
    }

    /// Adds the gradients by the tiles' inputs, given those at the points.
    fn unload(&self, dw: &[f32], d: &mut [f32]) {
        let Shape { h, w, inp, .. } = *self.s;
        let wide = self.s.strips()[0];
        let n = self.tiles() * wide;
        let dw: [&[f32]; POINTS] = std::array::from_fn(|i| &dw[i * n..(i + 1) * n]);
        fused(
            #[inline(always)]
            |_| {
                self.each(
                    #[inline(always)]
                    |t, p, r, k| {
                        let dw: [&[f32]; POINTS] =
                            std::array::from_fn(|i| &dw[i][t * wide..(t + 1) * wide]);
                        for c in (0..inp).step_by(L) {
                            let part: [[V; IN]; IN] = std::array::from_fn(|j| {
                                from_points(std::array::from_fn(|i| V::at(dw[IN * i + j], c)))
                            });
                            for i in 0..IN {
                                let i_ = r + i;
                                if i_ == 0 || i_ > h {
                                    continue;
                                }
                                let v = from_points(std::array::from_fn(|j| part[j][i]));
                                for (j, v) in v.into_iter().enumerate() {
                                    let j = k + j;
                                    if j > 0 && j <= w {
                                        let at = ((p * h + i_ - 1) * w + j - 1) * inp;
                                        let to = &mut d[at..][..inp];
                                        (V::at(to, c) + v).put(to, c);
                                    }
                                }
                            }
                        }
                    },
                );
            },
        );
    }

    /// Writes the outputs, `[tile, row, column, channel]`, from the products.
    fn finish(&self, yw: &[f32], full: &mut [f32]) {
        let (out, wide) = (self.s.out, self.s.strips()[1]);
        let n = self.tiles() * wide;
        let yw: [&[f32]; POINTS] = std::array::from_fn(|i| &yw[i * n..(i + 1) * n]);
        fused(
            #[inline(always)]
            |_| {
                for (t, full) in full.chunks_exact_mut(OUT * OUT * out).enumerate() {
                    if t == self.tiles() {
                        break;
                    }
                    let to = lanes::<{ OUT * OUT }>(full, out);
                    let yw: [&[f32]; POINTS] =
                        std::array::from_fn(|i| &yw[i][t * wide..(t + 1) * wide]);
                    for c in (0..out).step_by(L) {
                        let part: [[V; OUT]; IN] = std::array::from_fn(|j| {
                            read(std::array::from_fn(|i| V::at(yw[IN * i + j], c)))
                        });
                        for i in 0..OUT {
                            let v = read(std::array::from_fn(|j| part[j][i]));
                            for (j, v) in v.into_iter().enumerate() {
                                v.put(to[OUT * i + j], c);
                            }
                        }
                    }
                }
            },
        );
    }

    /// The adjoint of [`finish`](Self::finish).
    fn start(&self, full: &[f32], yw: &mut [f32]) {
        let (out, wide) = (self.s.out, self.s.strips()[1]);
        let mut yw = lanes::<POINTS>(yw, self.tiles() * wide);
        fused(
            #[inline(always)]
            |_| {
                let tiles = full.chunks_exact(OUT * OUT * out).take(self.tiles());
                for (t, full) in tiles.enumerate() {
                    let from: [&[f32]; OUT * OUT] =
                        std::array::from_fn(|i| &full[i * out..(i + 1) * out]);
                    for c in (0..out).step_by(L) {
                        let part: [[V; IN]; OUT] = std::array::from_fn(|j| {
                            spread(std::array::from_fn(|i| V::at(from[OUT * i + j], c)))
                        });
                        for i in 0..IN {
                            let v = spread(std::array::from_fn(|j| part[j][i]));
                            for (j, v) in v.into_iter().enumerate() {
                                v.put(&mut yw[IN * i + j][t * wide..(t + 1) * wide], c);
                            }
                        }
                    }
                }
            },
        );
    }

    /// Writes the outputs where they belong in `y`, the largest of each square
    /// if they are pooled, whose places go to `at`.
    fn store(&self, full: &[f32], y: &mut [f32], at: &mut [u8]) {
        let Shape { out, pool, .. } = *self.s;
        let (h, w) = self.s.after();
        self.each(|t, p, r, c| {
            let full = &full[t * OUT * OUT * out..][..OUT * OUT * out];
            let side = if pool { OUT / 2 } else { OUT };
            let (r, c) = if pool { (r / 2, c / 2) } else { (r, c) };
            for i in 0..side.min(h.saturating_sub(r)) {
                for j in 0..side.min(w.saturating_sub(c)) {
                    let to = ((p * h + r + i) * w + c + j) * out..;
                    let y = &mut y[to.clone()][..out];
                    if pool {
                        let four = std::array::from_fn(|k| {
                            &full[((2 * i + k / 2) * OUT + 2 * j + k % 2) * out..][..out]
                        });
                        largest(four, y, &mut at[to][..out]);
                    } else {
                        y.copy_from_slice(&full[(i * OUT + j) * out..][..out]);
                    }
                }
            }
        });
    }

    /// The adjoint of [`store`](Self::store).
    fn fetch(&self, d: &[f32], at: &[u8], full: &mut [f32]) {
        let Shape { out, pool, .. } = *self.s;
        let (h, w) = self.s.after();
        self.each(|t, p, r, c| {
            let full = &mut full[t * OUT * OUT * out..][..OUT * OUT * out];
            full.fill(0.0);
            let side = if pool { OUT / 2 } else { OUT };
            let (r, c) = if pool { (r / 2, c / 2) } else { (r, c) };
            for i in 0..side.min(h.saturating_sub(r)) {
                for j in 0..side.min(w.saturating_sub(c)) {
                    let from = ((p * h + r + i) * w + c + j) * out..;
                    let d = &d[from.clone()][..out];
                    if pool {
                        let at = &at[from][..out];
                        for k in 0..4 {
                            let to = ((2 * i + k / 2) * OUT + 2 * j + k % 2) * out..;
                            pick(d, at, k as u8, &mut full[to][..out]);
                        }
                    } else {
                        full[(i * OUT + j) * out..][..out].copy_from_slice(d);
                    }
                }
            }
        });
    }
}

/// Writes the largest of four, and which it was, for each channel.
pub(super) fn largest(x: [&[f32]; 4], y: &mut [f32], at: &mut [u8]) {
    let [a, b, c, d] = x;
    fused(
        #[inline(always)]
        |_| {
            let four = a.iter().zip(b).zip(c.iter().zip(d));
            for (((y, at), ((a, b), (c, d))), _) in y.iter_mut().zip(at).zip(four).zip(0..) {
                let (p, i) = if b > a { (*b, 1) } else { (*a, 0) };
                let (q, j) = if d > c { (*d, 3) } else { (*c, 2) };
                (*y, *at) = if q > p { (q, j) } else { (p, i) };
            }
        },
    );
}

/// Writes `d` where `at` is `k`, and 0 elsewhere.
pub(super) fn pick(d: &[f32], at: &[u8], k: u8, to: &mut [f32]) {
    fused(
        #[inline(always)]
        |_| {
            for ((t, d), at) in to.iter_mut().zip(d).zip(at) {
                *t = if *at == k { *d } else { 0.0 };
            }
        },
    );
}

/// The groups of `n` pictures' tiles, a few at a time: calls `f` with each few,
/// and the tiles of a whole group.
fn passes(s: &Shape, n: usize, mut f: impl FnMut(&[Part<'_>], usize)) {
    let all = n * s.down() * s.across();
    let [tiles, groups] = s.groups(n);
    for from in (0..all).step_by((tiles * groups).max(1)) {
        let few: [Part<'_>; MOST] = std::array::from_fn(|g| Part {
            s,
            from: (from + g * tiles).min(all),
            to: (from + (g + 1) * tiles).min(all),
        });
        let count = (all - from).div_ceil(tiles).min(groups);
        f(&few[..count], tiles);
    }
}

/// Convolves `n` maps `x` with the weights at the points and writes what comes
/// out to `y`, and to `at` where in its square each came from, if pooled.
pub(super) fn forward(
    s: &Shape,
    n: usize,
    ww: &[f32],
    x: &[f32],
    y: &mut [f32],
    at: &mut [u8],
    room: &mut Room,
) {
    match s.way {
        Way::Direct => return direct::forward(s, ww, x, y, at, room),
        Way::Tiles | Way::Fine => return tiled::forward(s, n, ww, x, y, at, room),
        Way::Points => {}
    }
    let (wide, inp, [a, b]) = (width(), s.inp, s.strips());
    passes(s, n, |few, tiles| {
        let (xs, ys) = (POINTS * tiles * a, POINTS * tiles * b);
        for (part, xw) in few.iter().zip(room.xw.chunks_exact_mut(xs)) {
            part.load(x, xw);
        }
        for p in 0..POINTS {
            for (q, strip) in ww[p * inp * b..(p + 1) * inp * b]
                .chunks_exact(inp * wide)
                .enumerate()
            {
                for (i, strip) in strip.chunks(STEPS * wide).enumerate() {
                    for (g, part) in few.iter().enumerate() {
                        let t = part.tiles();
                        let from = Lie(&room.xw[g * xs + p * t * a + i * STEPS..], [a, 1]);
                        let to = &mut room.yw[g * ys + p * t * b + q * wide..];
                        let size = [t, strip.len() / wide];
                        times(size, from, (strip, wide), (to, b), i > 0);
                    }
                }
            }
        }
        for (part, yw) in few.iter().zip(room.yw.chunks_exact(ys)) {
            part.finish(yw, &mut room.full);
            part.store(&room.full, y, at);
        }
    });
}

/// Adds to `gw` the gradient by the weights at the points, and to `dx`, if it's
/// asked for, that by the inputs `x`, given that by what came out.
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    s: &Shape,
    n: usize,
    ww: &[f32],
    x: &[f32],
    dy: &[f32],
    at: &[u8],
    gw: &mut [f32],
    mut dx: Option<&mut [f32]>,
    room: &mut Room,
) {
    match s.way {
        Way::Direct => return direct::backward(s, ww, x, dy, at, gw, dx, room),
        Way::Tiles | Way::Fine => return tiled::backward(s, n, ww, x, dy, at, gw, dx, room),
        Way::Points => {}
    }
    let (wide, inp, out, [a, b]) = (width(), s.inp, s.out, s.strips());
    let back = &ww[POINTS * inp * b..];
    passes(s, n, |few, tiles| {
        let (xs, ys) = (POINTS * tiles * a, POINTS * tiles * b);
        for (g, part) in few.iter().enumerate() {
            part.load(x, &mut room.xw[g * xs..]);
            part.fetch(dy, at, &mut room.full);
            part.start(&room.full, &mut room.yw[g * ys..]);
        }
        for p in 0..POINTS {
            let strips = gw[p * inp * b..(p + 1) * inp * b].chunks_exact_mut(inp * wide);
            for (q, strip) in strips.enumerate() {
                for (i, strip) in strip.chunks_mut(STEPS * wide).enumerate() {
                    for (g, part) in few.iter().enumerate() {
                        let t = part.tiles();
                        let from = Lie(&room.xw[g * xs + p * t * a + i * STEPS..], [1, a]);
                        let dy = &room.yw[g * ys + p * t * b + q * wide..];
                        let size = [strip.len() / wide, t];
                        times(size, from, (dy, b), (strip, wide), true);
                    }
                }
            }
            if dx.is_none() {
                continue;
            }
            let strips = back[p * out * a..(p + 1) * out * a].chunks_exact(out * wide);
            for (q, strip) in strips.enumerate() {
                for (i, strip) in strip.chunks(STEPS * wide).enumerate() {
                    for (g, part) in few.iter().enumerate() {
                        let t = part.tiles();
                        let from = Lie(&room.yw[g * ys + p * t * b + i * STEPS..], [b, 1]);
                        let to = &mut room.xw[g * xs + p * t * a + q * wide..];
                        let size = [t, strip.len() / wide];
                        times(size, from, (strip, wide), (to, a), i > 0);
                    }
                }
            }
        }
        if let Some(d) = &mut dx {
            for (part, xw) in few.iter().zip(room.xw.chunks_exact(xs)) {
                part.unload(xw, d);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// Numbers that 16 bits hold as they are.
    fn some(n: usize, rng: &mut Rng) -> Vec<f32> {
        (0..n)
            .map(|_| (rng.standard_normal() as f32 * 16.0).round() / 16.0)
            .collect()
    }

    /// The convolution as it is defined, not pooled.
    fn plain(s: &Shape, n: usize, w: &[f32], x: &[f32]) -> Vec<f64> {
        let mut y = vec![0.0; n * s.h * s.w * s.out];
        for (q, y) in y.chunks_mut(s.out).enumerate() {
            let (p, r, c) = (q / (s.h * s.w), q / s.w % s.h, q % s.w);
            for k in 0..9 {
                let (i, j) = (r + k / 3, c + k % 3);
                if i == 0 || i > s.h || j == 0 || j > s.w {
                    continue;
                }
                let x = &x[((p * s.h + i - 1) * s.w + j - 1) * s.inp..][..s.inp];
                for (a, x) in x.iter().enumerate() {
                    let w = &w[(k * s.inp + a) * s.out..][..s.out];
                    for (y, w) in y.iter_mut().zip(w) {
                        *y += f64::from(*x) * f64::from(*w);
                    }
                }
            }
        }
        y
    }

    #[test]
    fn is_the_convolution_and_its_gradients_are_adjoint() {
        is_right(Way::Direct);
        is_right(Way::Points);
        if tiles::have() {
            is_right(Way::Tiles);
            is_right(Way::Fine);
        }
    }

    fn is_right(way: Way) {
        let mut rng = Rng::seed_from_u64(1);
        for (n, h, w, inp, out, pool) in [
            (3, 8, 8, 16, 32, false),
            (3, 7, 9, 24, 17, false),
            (3, 1, 3, 3, 5, false),
            (3, 15, 15, 20, 64, true),
            (3, 31, 30, 8, 16, true),
            (3, 31, 31, 24, 64, true),
            (3, 3, 3, 70, 33, false),
            (3, 2, 5, 1, 1, true),
            (3, 15, 16, 8, 64, true),
            (3, 16, 7, 12, 40, false),
            // More than one group on the matrix units.
            (40, 13, 13, 24, 33, true),
            (20, 27, 27, 9, 64, true),
            (64, 6, 6, 40, 128, false),
        ] {
            let s = Shape {
                h,
                w,
                inp,
                out,
                pool,
                way,
            };
            let what = format!("{s:?}");
            let (a, b) = s.sizes();
            let (mut x, mut wt) = (some(n * a, &mut rng), some(s.weights(), &mut rng));
            if way == Way::Fine {
                let all = x.iter_mut().chain(&mut wt);
                all.for_each(|v| *v = rng.standard_normal() as f32);
            }
            let mut ww = Aligned::zeros(s.points().iter().sum()).unwrap();
            transform(&s, &wt, &mut ww);
            let mut room = Room::new(&[s], n).unwrap();
            // As another layer may leave it.
            room.xw.fill(9.0);
            room.yw.fill(9.0);
            room.full.fill(9.0);
            let (mut y, mut at) = (vec![0.0; n * b], vec![0; n * b]);
            forward(&s, n, &ww, &x, &mut y, &mut at, &mut room);
            let full = plain(&s, n, &wt, &x);
            let (oh, ow) = s.after();
            let scale = (9.0 * inp as f64).sqrt();
            let near = if way == Way::Fine { 6e-5 } else { 2e-5 };
            for (q, y) in y.iter().enumerate() {
                let (c, q) = (q % out, q / out);
                let (p, r, k) = (q / (oh * ow), q / ow % oh, q % ow);
                let of = |r: usize, k: usize| full[((p * h + r) * w + k) * out + c];
                let want = if pool {
                    let four = [(0, 0), (0, 1), (1, 0), (1, 1)];
                    let four = four.map(|(i, j)| of(2 * r + i, 2 * k + j));
                    four.into_iter().fold(f64::MIN, f64::max)
                } else {
                    of(r, k)
                };
                assert!(
                    (f64::from(*y) - want).abs() < near * scale,
                    "{what}: {y} {want}"
                );
            }
            if way == Way::Fine {
                continue;
            }
            // By the weights and by the inputs the output is linear, so its
            // product with `dy` is that of either with its gradient.
            let dy = some(n * b, &mut rng);
            let (mut g, mut dx) = (vec![0.0; s.weights()], vec![0.0; n * a]);
            let mut gw = Aligned::zeros(s.slopes()).unwrap();
            backward(&s, n, &ww, &x, &dy, &at, &mut gw, Some(&mut dx), &mut room);
            gather(&s, &gw, &mut g);
            let dot = |a: &[f32], b: &[f32]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            };
            let want = dot(&y, &dy);
            let by = 1e-4 * (n * b) as f64 * scale / (n as f64 * b as f64).sqrt();
            assert!(
                (dot(&g, &wt) - want).abs() < by,
                "{what}: {} {want}",
                dot(&g, &wt)
            );
            assert!(
                (dot(&dx, &x) - want).abs() < by,
                "{what}: {} {want}",
                dot(&dx, &x)
            );
        }
    }
}
