//! Convolutions that look at each channel by itself with one filter, as
//! MobileNet's do. To copy their windows for a matrix product would take
//! longer than the product: here each plane is copied once, with the zeros
//! around it, so that no window reaches past it, and the sums of positions
//! side by side are made together.

use super::{front, tasks, with_scratch, Conv, Failed, PACK_B};
use crate::error::Result;
use looma::prelude::*;

/// The most elements of a window.
const TAPS: usize = 49;

/// The positions side by side that are summed together.
const WIDE: usize = 16;

/// A plane with the zeros around it that its windows reach.
pub(super) struct Frame {
    /// Its sizes, and its elements with room for [`WIDE`] positions from
    /// any on.
    size: [usize; 3],
    room: usize,
    /// How far apart rows of positions are: those of the next plane and
    /// those next to each other. And how many there are of the latter.
    rows: [usize; 2],
    down: usize,
    /// The positions of a row, and how far apart they are.
    wide: usize,
    step: usize,
    /// Where the elements of a window lie, from its first.
    taps: [usize; TAPS],
}

impl Frame {
    /// The frame of `cv`, if that is one of these convolutions, with small
    /// windows and no more padding than such have.
    pub(super) fn of(cv: &Conv) -> Option<Self> {
        if cv.c != 1 || cv.m != 1 || cv.taps() > TAPS {
            return None;
        }
        let mut size = [0; 3];
        for (d, size) in size.iter_mut().enumerate() {
            let last = (cv.o[d] - 1).checked_mul(cv.stride[d])?;
            let window = (cv.k[d] - 1).checked_mul(cv.dil[d])?;
            *size = last.checked_add(window)?.checked_add(1)?;
        }
        let [_, h, w] = size;
        let all = size.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
        let room = all.checked_add((WIDE - 1).checked_mul(cv.stride[2])?)?;
        if room > 4 * cv.image() + 4096 {
            return None;
        }
        let mut taps = [0; TAPS];
        for (t, at) in taps.iter_mut().enumerate().take(cv.taps()) {
            let k = [t / cv.k[2] / cv.k[1], t / cv.k[2] % cv.k[1], t % cv.k[2]];
            *at = (k[0] * cv.dil[0] * h + k[1] * cv.dil[1]) * w + k[2] * cv.dil[2];
        }
        Some(Self {
            size,
            room,
            rows: [cv.stride[0] * h * w, cv.stride[1] * w],
            down: cv.o[1],
            wide: cv.o[2],
            step: cv.stride[2],
            taps,
        })
    }

    /// Where the first window of the `r`-th row of positions begins.
    #[inline(always)]
    fn row(&self, r: usize) -> usize {
        r / self.down * self.rows[0] + r % self.down * self.rows[1]
    }

    /// Calls `f` with each row of the image that lies in the frame: where
    /// it does, where it is in its plane, and its length.
    fn lines(&self, cv: &Conv, mut f: impl FnMut(usize, usize, usize)) {
        let [d, h, w] = [0, 1, 2].map(|d| cv.i[d].min(self.size[d].saturating_sub(cv.pad[d])));
        for r in 0..d * h {
            let (a, b) = (r / h, r % h);
            let to = ((a + cv.pad[0]) * self.size[1] + b + cv.pad[1]) * self.size[2] + cv.pad[2];
            f(to, (a * cv.i[1] + b) * cv.i[2], w);
        }
    }
}

/// The sums of `N` positions of a row at a time, for a row of at least as
/// many: see [`gather`].
#[inline(always)]
fn sums<const N: usize>(taps: &[usize], step: usize, w: &[f32], x: &[f32], out: &mut [f32]) {
    let last = out.len() - N;
    for from in (0..out.len()).step_by(N) {
        // The last of them may take positions of those before it again.
        let from = from.min(last);
        let mut sums = [0.0; N];
        for (&w, &at) in w.iter().zip(taps) {
            let x = &x[at + from * step..][..(N - 1) * step + 1];
            for (j, s) in sums.iter_mut().enumerate() {
                *s += w * x[j * step];
            }
        }
        out[from..from + N].copy_from_slice(&sums);
    }
}

/// [`gather`] for positions `step` apart, a number that the compiler knows
/// where this is inlined.
#[inline(always)]
fn gather_by(step: usize, f: &Frame, w: &[f32], x: &[f32], out: &mut [f32]) {
    for (r, out) in out.chunks_exact_mut(f.wide).enumerate() {
        let x = &x[f.row(r)..];
        match f.wide {
            16.. => sums::<16>(&f.taps, step, w, x, out),
            8.. => sums::<8>(&f.taps, step, w, x, out),
            4.. => sums::<4>(&f.taps, step, w, x, out),
            _ => sums::<1>(&f.taps, step, w, x, out),
        }
    }
}

/// [`weigh`] likewise.
#[inline(always)]
fn weigh_by(step: usize, f: &Frame, x: &[f32], dy: &[f32], sums: &mut [[f32; WIDE]]) {
    for (r, dy) in dy.chunks_exact(f.wide).enumerate() {
        let x = &x[f.row(r)..];
        for (i, dy) in dy.chunks(WIDE).enumerate() {
            let (x, dy) = (&x[i * WIDE * step..], front::<WIDE>(dy));
            for (sums, &at) in sums.iter_mut().zip(&f.taps) {
                let x = &x[at..][..(WIDE - 1) * step + 1];
                for (j, (s, dy)) in sums.iter_mut().zip(dy).enumerate() {
                    *s += dy * x[j * step];
                }
            }
        }
    }
}

simd! {
    /// `out[o] = Σ w[k] · x[window o, element k]` over a plane, whose frame
    /// is `x`.
    fn gather(f: &Frame, w: &[f32], x: &[f32], out: &mut [f32]) {
        match f.step {
            1 => gather_by(1, f, w, x, out),
            2 => gather_by(2, f, w, x, out),
            s => gather_by(s, f, w, x, out),
        }
    }

    /// Adds `w[k] · dy[o]` to `out[window o, element k]` over a plane, whose
    /// frame is `out`.
    fn scatter(f: &Frame, w: &[f32], dy: &[f32], out: &mut [f32]) {
        for (r, dy) in dy.chunks_exact(f.wide).enumerate() {
            let out = &mut out[f.row(r)..];
            for (&w, &at) in w.iter().zip(&f.taps) {
                let out = &mut out[at..][..(f.wide - 1) * f.step + 1];
                for (i, &d) in dy.iter().enumerate() {
                    out[i * f.step] += w * d;
                }
            }
        }
    }

    /// Adds `dy[o] · x[window o, element k]` over a plane, whose frame is
    /// `x`, to the sums of `k`.
    fn weigh(f: &Frame, x: &[f32], dy: &[f32], sums: &mut [[f32; WIDE]]) {
        match f.step {
            1 => weigh_by(1, f, x, dy, sums),
            2 => weigh_by(2, f, x, dy, sums),
            s => weigh_by(s, f, x, dy, sums),
        }
    }
}

/// Calls `task` with each part of `out`, of `size` elements and `work`
/// multiply-adds: its number, room for a frame that begins as zeros and
/// stays as the part before left it, and the part.
fn share(
    f: &Frame,
    out: &mut [f32],
    size: usize,
    work: usize,
    task: impl Fn(usize, &mut [f32], &mut [f32]) + Sync,
) -> Result<()> {
    let parts = out.len() / size;
    let some = parts.div_ceil(tasks(parts.saturating_mul(work)));
    let failed = Failed::default();
    let run = |(i, out): (usize, &mut [f32])| {
        failed.note(with_scratch(&PACK_B, f.room, |frame| {
            frame.fill(0.0);
            for (k, out) in out.chunks_mut(size).enumerate() {
                task(i * some + k, frame, out);
            }
        }));
    };
    if some < parts {
        out.par_chunks_mut(some * size).enumerate().for_each(run);
    } else {
        run((0, out));
    }
    failed.done()
}

/// [`forward`](super::forward), or with `flip` for reversed windows.
pub(super) fn forward(
    cv: &Conv,
    f: &Frame,
    x: &[f32],
    w: &[f32],
    flip: bool,
    out: &mut [f32],
) -> Result<()> {
    let (taps, plane, oo) = (cv.taps(), cv.image(), cv.positions());
    share(f, out, oo, taps * oo, |u, frame, out| {
        let x = &x[u * plane..][..plane];
        f.lines(cv, |to, from, len| {
            frame[to..to + len].copy_from_slice(&x[from..from + len]);
        });
        let mut filter = [0.0; TAPS];
        let filter = &mut filter[..taps];
        filter.copy_from_slice(&w[u % cv.g * taps..][..taps]);
        if flip {
            filter.reverse();
        }
        gather(f, filter, frame, out);
    })
}

/// [`image_grad`](super::image_grad).
pub(super) fn image_grad(
    cv: &Conv,
    f: &Frame,
    dy: &[f32],
    w: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (taps, plane, oo) = (cv.taps(), cv.image(), cv.positions());
    share(f, out, plane, taps * oo, |u, frame, out| {
        frame.fill(0.0);
        scatter(f, &w[u % cv.g * taps..][..taps], &dy[u * oo..][..oo], frame);
        out.fill(0.0);
        f.lines(cv, |from, to, len| {
            out[to..to + len].copy_from_slice(&frame[from..from + len]);
        });
    })
}

/// [`weight_grad`](super::weight_grad).
pub(super) fn weight_grad(
    cv: &Conv,
    f: &Frame,
    x: &[f32],
    dy: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let (taps, plane, oo) = (cv.taps(), cv.image(), cv.positions());
    let work = (cv.n * taps).saturating_mul(oo);
    share(f, out, taps, work, |g, frame, out| {
        let mut sums = [[0.0; WIDE]; TAPS];
        for u in (g..cv.n * cv.g).step_by(cv.g) {
            let x = &x[u * plane..][..plane];
            f.lines(cv, |to, from, len| {
                frame[to..to + len].copy_from_slice(&x[from..from + len]);
            });
            weigh(f, frame, &dy[u * oo..][..oo], &mut sums[..taps]);
        }
        for (o, s) in out.iter_mut().zip(&sums) {
            *o = s.iter().sum();
        }
    })
}
