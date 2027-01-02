//! Every row's scores and the gradients at them, in one step over the rows.

use super::boost::Obj;
use super::quant::Size;
use super::sampled::{gradients, SIDE};
use super::simd::wide;
use crate::error::Result;
use crate::ml::{grown, par};
use looma::prelude::*;

/// At most so many blocks of rows, whatever the cores.
const BLOCKS: usize = 32;

/// How many rows a block has.
fn per(n: usize) -> usize {
    n.div_ceil(BLOCKS).next_multiple_of(16 * SIDE)
}

/// Takes the rows' Hessians and gradients, in turn, which `fill` writes for the
/// rows from one on, and their sizes by block.
pub(super) fn take<'a>(
    grads: &mut [f32],
    sizes: &'a mut Vec<Size>,
    fill: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<&'a [Size]> {
    let n = grads.len() / 2;
    let per = per(n);
    let sizes = grown(sizes, n.div_ceil(per), Size::default())?;
    (grads.par_chunks_mut(2 * per))
        .zip(sizes.par_iter_mut())
        .enumerate()
        .for_each(|(b, (grads, size))| {
            fill(b * per, grads);
            *size = wide(
                #[inline(always)]
                || Size::of(grads),
            );
        });
    Ok(sizes)
}

/// Adds what `say` writes for the rows from one on to their scores, where there is
/// one output, and [`take`]s what the scores then give.
pub(super) fn go_on<'a>(
    obj: Obj,
    y: &[f64],
    scores: &mut [f64],
    grads: &mut [f32],
    sizes: &'a mut Vec<Size>,
    say: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<&'a [Size]> {
    let n = scores.len();
    let per = per(n);
    let sizes = grown(sizes, n.div_ceil(per), Size::default())?;
    let one = |b: usize, scores: &mut [f64], grads: &mut [f32], size: &mut Size| {
        let rows = (scores.chunks_mut(SIDE)).zip(grads.chunks_mut(2 * SIDE));
        for (i, (scores, grads)) in rows.enumerate() {
            let (first, m) = (b * per + i * SIDE, scores.len());
            let mut said = [0.0f32; SIDE];
            say(first, &mut said[..m]);
            let mut side = [[0.0; SIDE]];
            for ((f, s), v) in side[0].iter_mut().zip(&mut *scores).zip(&said) {
                *s += f64::from(*v);
                *f = *s;
            }
            let mut out = [[0.0f32; SIDE]; 2];
            gradients(obj, &side, &y[first..first + m], &mut out);
            let pairs = grads.as_chunks_mut::<2>().0.iter_mut();
            for (o, (h, g)) in pairs.zip(out[0].iter().zip(&out[1])) {
                *o = [*h, *g];
            }
        }
        *size = Size::of(grads);
    };
    if n * 32 < par::MIN_PARALLEL_WORK || looma::current_num_threads() <= 1 {
        let blocks = scores.chunks_mut(per).zip(grads.chunks_mut(2 * per));
        for (b, ((scores, grads), size)) in blocks.zip(&mut *sizes).enumerate() {
            wide(
                #[inline(always)]
                || one(b, scores, grads, size),
            );
        }
    } else {
        (scores.par_chunks_mut(per))
            .zip(grads.par_chunks_mut(2 * per))
            .zip(sizes.par_iter_mut())
            .enumerate()
            .for_each(|(b, ((scores, grads), size))| {
                wide(
                    #[inline(always)]
                    || one(b, scores, grads, size),
                );
            });
    }
    Ok(sizes)
}

/// Adds what `say` writes for the rows from one on to their scores of output `class` of
/// `k`.
pub(super) fn add(
    scores: &mut [f64],
    k: usize,
    class: usize,
    say: impl Fn(usize, &mut [f32]) + Sync,
) {
    par::rows(scores, k, 8, |first, block| {
        wide(
            #[inline(always)]
            || {
                for (i, scores) in block.chunks_mut(SIDE * k).enumerate() {
                    let mut said = [0.0f32; SIDE];
                    say(first + i * SIDE, &mut said[..scores.len() / k]);
                    for (s, v) in scores.chunks_exact_mut(k).zip(&said) {
                        s[class] += f64::from(*v);
                    }
                }
            },
        );
    });
}
