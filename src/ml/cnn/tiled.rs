//! Convolutions on a processor's matrix units, see [`crate::tensor::tiles`],
//! whose windows are multiplied as they are: the units are so much faster that
//! [`super::wino`]'s savings don't pay, and they take numbers of 16 bits, too
//! few for its transforms.
//!
//! The pictures of a group lie one below the other in a field, with one row of
//! zeros above each and one column of zeros beside, which is the right border
//! of a row and the left one of the next. A window then starts one place after
//! the last, whatever row or picture it is in, and an output is the sum of
//! three products, one for each row of the window. What comes out at the zeros'
//! places isn't used.
//!
//! That is exact enough to learn by. For answers each number is the sum of two
//! of 16 bits, and all products of such parts are added up but those of the
//! smaller ones, which change no more than about the fifth digit.

use super::wino::{largest, pick, Room, Shape, Way, TAPS};
use crate::tensor::tiles::{halve, pair, pairs, product, rest, turn, Parts, Rows, SIDE, WIDE};

/// The rows and columns of a window.
const WINDOW: usize = 3;

/// Bytes that a group of pictures fills on its way there or back.
const CACHE: usize = 1 << 19;

/// Places that are worth fetching and storing the gradient by the weights for.
const WORTH: usize = 1536;

/// How a group of pictures lies.
#[derive(Clone, Copy)]
struct Field {
    /// Places from one row to the next, and from one picture to the next.
    across: usize,
    each: usize,
    /// Outputs that are computed, in whole tiles, and places that they read.
    outs: usize,
    ins: usize,
}

impl Field {
    fn new(s: &Shape, n: usize) -> Self {
        let across = s.w + 1;
        let each = (s.h + 1) * across;
        let outs = (n * each).next_multiple_of(WIDE);
        Self {
            across,
            each,
            outs,
            ins: (outs + 2 * across + WINDOW).next_multiple_of(WIDE),
        }
    }

    /// The place of row `r` of picture `p` among the outputs. Its inputs are
    /// [`first`](Self::first) places further on.
    fn row(&self, p: usize, r: usize) -> usize {
        p * self.each + r * self.across
    }

    /// The place of the first input: a window starts a row and a column before
    /// its middle.
    fn first(&self) -> usize {
        self.across + 1
    }

    /// The rows of a strip of the gradient by the outputs, with a tile of zeros
    /// before and after.
    fn strip(&self) -> usize {
        self.outs / 2 + 2 * SIDE
    }

    /// The room that so many channels take as halves. Part of the pictures may
    /// end in whole tiles past the end of all, and a row of a window past its
    /// own.
    fn room(&self, channels: usize) -> usize {
        ((self.ins + WIDE) * channels).div_ceil(2) + WIDE
    }
}

/// The channels in and out with room for whole strips.
fn wide(s: &Shape) -> [usize; 2] {
    [s.inp, s.out].map(|n| n.next_multiple_of(WIDE))
}

/// The numbers under a row of the window, in whole tiles.
fn under(channels: usize) -> usize {
    (WINDOW * channels).next_multiple_of(WIDE)
}

/// The rows of a strip of weights.
fn rows(channels: usize) -> usize {
    WINDOW * under(channels) / 2
}

/// Numbers' room that [`transform`] writes: for the way there, and for the way
/// back or the smaller parts.
pub(super) fn points(s: &Shape) -> [usize; 2] {
    let [a, b] = wide(s);
    let ahead = b * rows(s.inp);
    let fine = s.way == Way::Fine;
    [ahead, if fine { ahead } else { a * rows(s.out) }]
}

/// Numbers of the gradient by the weights that [`backward`] writes.
pub(super) fn slopes(s: &Shape) -> usize {
    let [a, b] = wide(s);
    TAPS * a * b
}

/// The pictures of a group, for sums of windows and for the gradient by the
/// weights.
fn groups(s: &Shape, n: usize) -> [usize; 2] {
    let [a, b] = wide(s);
    let places = (s.h + 1) * (s.w + 1);
    let [sums, slopes] = [2 * a + 4 * b, 2 * a + 4 * WIDE].map(|by| CACHE / (places * by));
    let slopes = slopes.max(WORTH.div_ceil(places));
    [sums, slopes].map(|g| g.clamp(1, n.max(1)))
}

/// Numbers that a pass needs, see [`Room`].
pub(super) fn room(s: &Shape, n: usize) -> [usize; 3] {
    let ([a, b], [few, more]) = (wide(s), groups(s, n).map(|g| Field::new(s, g)));
    let full = few.outs * a.max(b);
    if s.way == Way::Fine {
        return [2 * few.room(s.inp), 0, full];
    }
    [
        few.room(s.inp).max(more.room(s.inp) + a * more.ins / 2),
        more.room(s.out) + 2 * WIDE * more.strip(),
        full,
    ]
}

pub(super) fn transform(s: &Shape, w: &[f32], ww: &mut [f32]) {
    let Shape { inp, out, .. } = *s;
    let (ahead, back) = ww.split_at_mut(points(s)[0]);
    lay(s, w, ahead, false);
    if s.way == Way::Fine {
        return lay(s, w, back, true);
    }
    let none = [0.0; WIDE];
    let n = WINDOW * out;
    for (q, to) in back.chunks_exact_mut(rows(out) * WIDE).enumerate() {
        for row in 0..WINDOW {
            for j in (0..n).step_by(2) {
                let mut two = [none; 2];
                for (j, to) in (j..n).zip(&mut two) {
                    // The window turned around.
                    let (tap, o) = (TAPS - 1 - (row * WINDOW + j / out), j % out);
                    let from = w[tap * inp * out..][..inp * out].chunks_exact(out);
                    for (to, w) in to.iter_mut().zip(from.skip(q * WIDE)) {
                        *to = w[o];
                    }
                }
                let row = row * under(out) / 2 + j / 2;
                pair(&two[0], &two[1], to, [row, rows(out)]);
            }
        }
    }
}

/// Lays the weights out for the way there, or what halves leave out of them.
fn lay(s: &Shape, w: &[f32], to: &mut [f32], fine: bool) {
    let Shape { inp, out, .. } = *s;
    for (q, to) in to.chunks_exact_mut(rows(inp) * WIDE).enumerate() {
        for (row, w) in w.chunks_exact(WINDOW * inp * out).enumerate() {
            let cols = q * WIDE..out.min((q + 1) * WIDE);
            for (j, two) in w.chunks(2 * out).enumerate() {
                let mut parts = [[0.0; WIDE]; 2];
                for (to, w) in parts.iter_mut().zip(two.chunks_exact(out)) {
                    let to = &mut to[..cols.len()];
                    to.copy_from_slice(&w[cols.clone()]);
                    if fine {
                        rest(to);
                    }
                }
                let row = row * under(inp) / 2 + j;
                pair(&parts[0], &parts[1], to, [row, rows(inp)]);
            }
        }
    }
}

/// Adds the gradient by the weights as they are laid out to that by them.
pub(super) fn gather(s: &Shape, gw: &[f32], g: &mut [f32]) {
    let Shape { inp, out, .. } = *s;
    let a = wide(s)[0];
    for (q, gw) in gw.chunks_exact(TAPS * a * WIDE).enumerate() {
        let tap = g.chunks_exact_mut(inp * out);
        for (g, gw) in tap.zip(gw.chunks_exact(a * WIDE)) {
            for (g, gw) in g.chunks_exact_mut(out).zip(gw.as_chunks::<WIDE>().0) {
                g[q * WIDE..].iter_mut().zip(gw).for_each(|(g, w)| *g += w);
            }
        }
    }
}

/// Sums up the windows of a field of `channels` channels, by strips of weights,
/// into the rows of `full`, `wide` numbers each, or adds them to what's there.
fn sums(f: &Field, x: Rows<'_>, ww: &[f32], full: &mut [f32], wide: usize, acc: bool) {
    let rows = rows(x.apart);
    let x = Parts {
        rows: x,
        next: SIDE * x.apart,
        k: under(x.apart),
        runs: WINDOW,
        far: f.across * x.apart,
    };
    for (q, ww) in ww.chunks_exact(rows * WIDE).enumerate() {
        product(
            f.outs,
            x,
            (ww, [0, rows]),
            (&mut full[q * WIDE..], wide),
            acc,
        );
    }
}

/// See [`super::wino::forward`].
pub(super) fn forward(
    s: &Shape,
    n: usize,
    ww: &[f32],
    x: &[f32],
    y: &mut [f32],
    at: &mut [u8],
    room: &mut Room,
) {
    let (Shape { w, inp, out, .. }, b) = (*s, wide(s)[1]);
    let ((from, to), [g, _]) = (s.sizes(), groups(s, n));
    let (ww, small) = ww.split_at(points(s)[0]);
    for (q, x) in x[..n * from].chunks(g * from).enumerate() {
        let f = Field::new(s, x.len() / from);
        let place = |i: usize| (f.first() + f.row(i / s.h, i % s.h)) * inp;
        let (field, more) = room.xw.split_at_mut(f.room(inp));
        field.fill(0.0);
        for (i, x) in x.chunks_exact(w * inp).enumerate() {
            halve(x, field, place(i));
        }
        let rows = |halves| Rows {
            halves,
            at: 0,
            apart: inp,
        };
        if s.way == Way::Fine {
            let more = &mut more[..f.room(inp)];
            more.fill(0.0);
            for (i, x) in x.chunks_exact(w * inp).enumerate() {
                let row = &mut room.full[..x.len()];
                row.copy_from_slice(x);
                rest(row);
                halve(row, more, place(i));
            }
            let full = &mut room.full[..f.outs * b];
            sums(&f, rows(field), &small[..ww.len()], full, b, false);
            sums(&f, rows(more), ww, full, b, true);
        }
        let full = &mut room.full[..f.outs * b];
        sums(&f, rows(field), ww, full, b, s.way == Way::Fine);
        let y = &mut y[q * g * to..][..x.len() / from * to];
        let (h, w) = s.after();
        for (i, y) in y.chunks_exact_mut(w * out).enumerate() {
            let (p, r) = (i / h, i % h);
            if !s.pool {
                let full = full[f.row(p, r) * b..].chunks_exact(b);
                for (y, full) in y.chunks_exact_mut(out).zip(full) {
                    y.copy_from_slice(&full[..out]);
                }
                continue;
            }
            let at = &mut at[(q * g * h + i) * w * out..][..w * out];
            let two = [2 * r, 2 * r + 1].map(|r| &full[f.row(p, r) * b..][..2 * w * b]);
            let out = y.chunks_exact_mut(out).zip(at.chunks_exact_mut(out));
            for (c, (y, at)) in out.enumerate() {
                let four = [0, 1, 2, 3].map(|k| &two[k / 2][(2 * c + k % 2) * b..][..y.len()]);
                largest(four, y, at);
            }
        }
    }
}

/// See [`super::wino::backward`].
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
    let (Shape { h, w, inp, out, .. }, [a, _]) = (*s, wide(s));
    let ((from, to), [few, g]) = (s.sizes(), groups(s, n));
    let back = &ww[points(s)[0]..];
    for (q, x) in x[..n * from].chunks(g * from).enumerate() {
        let n = x.len() / from;
        let f = Field::new(s, n);
        // The inputs, channel by channel.
        let (field, turned) = room.xw.split_at_mut(f.room(inp));
        field.fill(0.0);
        for (i, x) in x.chunks_exact(w * inp).enumerate() {
            halve(x, field, (f.first() + f.row(i / h, i % h)) * inp);
        }
        for (i, to) in turned.chunks_exact_mut(f.ins * SIDE / 2).enumerate() {
            let rows = Rows {
                halves: field,
                at: i * SIDE,
                apart: inp,
            };
            if i * SIDE < inp {
                turn(rows, f.ins, to);
            }
        }
        // The gradient by the outputs, before they were pooled.
        let (field, strips) = room.yw.split_at_mut(f.room(out));
        field.fill(0.0);
        let (dy, at) = (&dy[q * g * to..][..n * to], at.get(q * g * to..));
        let (oh, ow) = s.after();
        let row = &mut room.full[..w * out];
        for i in 0..n * h {
            let (p, r) = (i / h, i % h);
            let place = (f.first() + f.row(p, r)) * out;
            if !s.pool {
                halve(&dy[i * w * out..][..w * out], field, place);
                continue;
            }
            // An odd last row and column are not pooled.
            let (Some(at), true) = (at, r / 2 < oh) else {
                continue;
            };
            let from = (p * oh + r / 2) * ow * out..;
            let (dy, at) = (&dy[from.clone()], &at[from]);
            for (c, to) in row.chunks_exact_mut(out).enumerate().take(2 * ow) {
                let (from, k) = (c / 2 * out.., r % 2 * 2 + c % 2);
                pick(&dy[from.clone()][..out], &at[from][..out], k as u8, to);
            }
            halve(&row[..2 * ow * out], field, place);
        }
        // The tap `t` places on multiplies inputs with outputs as many before:
        // whole tiles of inputs with rows of a strip, which hold two places.
        // Those from the first on are for even `t`, those from the last before
        // it for odd ones.
        let all = f.strip();
        let (even, odd) = strips[..2 * all * WIDE].split_at_mut(all * WIDE);
        even.fill(0.0);
        odd.fill(0.0);
        for (q, gw) in gw.chunks_exact_mut(TAPS * a * WIDE).enumerate() {
            for (before, strip) in [&mut *even, &mut *odd].into_iter().enumerate() {
                let rows = Rows {
                    halves: field,
                    at: (f.first() - before) * out + q * WIDE,
                    apart: out,
                };
                pairs(rows, f.outs / 2 + before, strip, [SIDE, all]);
            }
            for i in (0..a).step_by(WIDE) {
                for tap in 0..TAPS {
                    let place = tap / WINDOW * f.across + tap % WINDOW;
                    let (skip, place) = (place / WIDE, place % WIDE);
                    let rows = Rows {
                        halves: &turned[(i * f.ins + skip * WIDE * SIDE) / 2..],
                        at: 0,
                        apart: WIDE,
                    };
                    let x = Parts {
                        rows,
                        next: f.ins * SIDE,
                        k: WIDE,
                        runs: (place + f.outs).div_ceil(WIDE),
                        far: WIDE * SIDE,
                    };
                    let strip = if place % 2 == 0 { &*even } else { &*odd };
                    // Its first row for the first of the inputs' places.
                    let row = SIDE - place / 2;
                    let to = (&mut gw[(tap * a + i) * WIDE..], WIDE);
                    product(WIDE, x, (strip, [row, all]), to, true);
                }
            }
        }
        let Some(dx) = &mut dx else { continue };
        let dx = &mut dx[q * g * from..][..n * from];
        for (q, dx) in dx.chunks_mut(few * from).enumerate() {
            let rows = Rows {
                halves: field,
                at: q * few * f.each * out,
                apart: out,
            };
            let f = Field::new(s, dx.len() / from);
            let full = &mut room.full[..f.outs * a];
            sums(&f, rows, back, full, a, false);
            for (i, dx) in dx.chunks_exact_mut(w * inp).enumerate() {
                let full = full[f.row(i / h, i % h) * a..].chunks_exact(a);
                for (dx, full) in dx.chunks_exact_mut(inp).zip(full) {
                    dx.iter_mut().zip(full).for_each(|(d, f)| *d += f);
                }
            }
        }
    }
}
