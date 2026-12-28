//! Convolutions of few channels, whose windows are multiplied as they are:
//! there [`super::wino`]'s transforms would cost more than they save.
//!
//! A row of outputs is three products, one for each row of the window, whose
//! first matrix is a row of the input: each window starts `inp` numbers after
//! the last. The weights are laid out as `[tap, in, out]`, with room for whole
//! strips, and once more turned, `[row of the window, out, tap and in]`.

use super::wino::{largest, pick, Room, Shape, TAPS};
use crate::tensor::strips::{sum, times, width, Lie};

/// The rows and columns of a window.
const SIDE: usize = 3;

/// The numbers of an input under a row of the window, and the outputs, with
/// room for whole strips.
fn strips(s: &Shape) -> [usize; 2] {
    [SIDE * s.inp, s.out].map(|n| n.next_multiple_of(width()))
}

/// Numbers that [`transform`] writes, for the way there and the way back.
pub(super) fn points(s: &Shape) -> [usize; 2] {
    let [a, b] = strips(s);
    [TAPS * s.inp * b, SIDE * s.out * a]
}

/// Numbers that a pass needs: for a picture's input with a border, for rows of
/// outputs before they are pooled, or the windows of one.
pub(super) fn room(s: &Shape) -> [usize; 3] {
    let [a, b] = strips(s);
    [(s.h + 2) * (s.w + 2) * s.inp, s.h * s.w * b, s.w * a]
}

pub(super) fn transform(s: &Shape, w: &[f32], ww: &mut [f32]) {
    let ([a, b], n) = (strips(s), SIDE * s.inp);
    let (ahead, back) = ww.split_at_mut(points(s)[0]);
    for (q, w) in w.chunks_exact(s.out).enumerate() {
        ahead[q * b..][..s.out].copy_from_slice(w);
        let (row, q) = (q / n, q % n);
        for (o, w) in w.iter().enumerate() {
            back[(row * s.out + o) * a + q] = *w;
        }
    }
}

/// Adds the gradient by the weights as they are laid out to that by them.
pub(super) fn gather(s: &Shape, gw: &[f32], g: &mut [f32]) {
    let b = strips(s)[1];
    for (g, gw) in g.chunks_exact_mut(s.out).zip(gw.chunks_exact(b)) {
        g.iter_mut().zip(gw).for_each(|(g, w)| *g += w);
    }
}

/// Copies a picture to the inside of a border of zeros.
fn frame(s: &Shape, x: &[f32], to: &mut [f32]) {
    let (row, wide) = (s.w * s.inp, (s.w + 2) * s.inp);
    // Other layers have left their numbers here.
    to[..(s.h + 2) * wide].fill(0.0);
    for (x, to) in x.chunks_exact(row).zip(to[wide..].chunks_exact_mut(wide)) {
        to[s.inp..][..row].copy_from_slice(x);
    }
}

/// See [`super::wino::forward`].
pub(super) fn forward(
    s: &Shape,
    ww: &[f32],
    x: &[f32],
    y: &mut [f32],
    at: &mut [u8],
    room: &mut Room,
) {
    let (Shape { w, inp, out, .. }, b, wide) = (*s, strips(s)[1], width());
    let ((from, to), n) = (s.sizes(), SIDE * inp);
    let (x_, full) = (&mut room.xw, &mut room.yw);
    for (p, (x, y)) in x.chunks_exact(from).zip(y.chunks_exact_mut(to)).enumerate() {
        frame(s, x, x_);
        for r in 0..s.h {
            for q in (0..b).step_by(wide) {
                let a = Lie(&x_[r * (w + 2) * inp..], [inp, 1]);
                let (strip, to) = ((&ww[q..], b), (&mut full[r * w * b + q..], b));
                sum([w, n], [SIDE, (w + 2) * inp], a, strip, to, false);
            }
        }
        if s.pool {
            let at = &mut at[p * to..];
            for (i, y) in y.chunks_exact_mut(out).enumerate() {
                largest(square(s, full, i, b), y, &mut at[i * out..][..out]);
            }
        } else {
            for (y, full) in y.chunks_exact_mut(out).zip(full.chunks_exact(b)) {
                y.copy_from_slice(&full[..out]);
            }
        }
    }
}

/// The four outputs of which pooled one `i` is the largest.
fn square<'a>(s: &Shape, full: &'a [f32], i: usize, b: usize) -> [&'a [f32]; 4] {
    std::array::from_fn(|k| &full[corner(s, i, k) * b..][..s.out])
}

/// Where output `k` of pooled one `i`'s square is.
fn corner(s: &Shape, i: usize, k: usize) -> usize {
    let (r, c) = (i / (s.w / 2), i % (s.w / 2));
    (2 * r + k / 2) * s.w + 2 * c + k % 2
}

/// See [`super::wino::backward`].
#[allow(clippy::too_many_arguments)]
pub(super) fn backward(
    s: &Shape,
    ww: &[f32],
    x: &[f32],
    dy: &[f32],
    at: &[u8],
    gw: &mut [f32],
    mut dx: Option<&mut [f32]>,
    room: &mut Room,
) {
    let (Shape { w, inp, out, .. }, [a, b], wide) = (*s, strips(s), width());
    let ((from, to), n) = (s.sizes(), SIDE * inp);
    let back = &ww[points(s)[0]..];
    let Room {
        xw: x_,
        yw: full,
        full: part,
        ..
    } = room;
    for (p, (x, dy)) in x.chunks_exact(from).zip(dy.chunks_exact(to)).enumerate() {
        frame(s, x, x_);
        full[..s.h * w * b].fill(0.0);
        if s.pool {
            let at = &at[p * to..];
            for (i, d) in dy.chunks_exact(out).enumerate() {
                for k in 0..4 {
                    let full = &mut full[corner(s, i, k) * b..][..out];
                    pick(d, &at[i * out..][..out], k as u8, full);
                }
            }
        } else {
            for (d, full) in dy.chunks_exact(out).zip(full.chunks_exact_mut(b)) {
                full[..out].copy_from_slice(d);
            }
        }
        for k in 0..SIDE {
            for q in (0..b).step_by(wide) {
                let to = (&mut gw[k * n * b + q..], b);
                let from = Lie(&x_[k * (w + 2) * inp..], [1, inp]);
                let rows = [s.h, (w + 2) * inp];
                sum([n, w], rows, from, (&full[q..], b), to, true);
            }
        }
        let Some(dx) = &mut dx else { continue };
        let dx = &mut dx[p * from..][..from];
        for r in 0..s.h {
            for k in 0..SIDE {
                // The window's row may lie outside.
                let Some(row) = (r + k).checked_sub(1).filter(|r| *r < s.h) else {
                    continue;
                };
                for q in (0..a).step_by(wide) {
                    let d = Lie(&full[r * w * b..], [b, 1]);
                    let strip = (&back[k * out * a + q..], a);
                    times([w, out], d, strip, (&mut part[q..], a), false);
                }
                let dx = &mut dx[row * w * inp..][..w * inp];
                for (c, part) in part.chunks_exact(a).take(w).enumerate() {
                    // As may its first or last column.
                    let (skip, from) = if c == 0 { (inp, 0) } else { (0, (c - 1) * inp) };
                    let to = dx[from..].iter_mut();
                    to.zip(&part[skip..n]).for_each(|(d, p)| *d += p);
                }
            }
        }
    }
}
