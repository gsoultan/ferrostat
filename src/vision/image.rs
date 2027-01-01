//! Pictures, and how the networks read from files see them.

use crate::engine::{simd, Job};
use crate::error::{Result, StatError};
use crate::ml::par::rows as fill_rows;
use std::cell::RefCell;

/// The most pixels of a picture: 100 × 2²⁰, as mimir's.
const MOST: usize = 100 << 20;
/// Pillow's fixed point: weights of samples are in 2⁻²² parts.
const BITS: u32 = 22;

/// A picture of 8-bit red, green and blue, row by row from the top.
///
/// ```
/// use ferrostat::vision::Image;
///
/// let gray = vec![128u8; 3 * 4 * 2];
/// let img = Image::new(&gray, 4, 2)?;
/// assert_eq!((img.width(), img.height()), (4, 2));
/// assert!(Image::new(&gray, 3, 2).is_err());
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image<'a> {
    rgb: &'a [u8],
    width: usize,
    height: usize,
}

impl<'a> Image<'a> {
    /// The picture of `rgb`, `[height, width, 3]`.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without pixels,
    /// [`StatError::DimensionMismatch`] unless `rgb` has as many, and
    /// [`StatError::MemoryBudget`] for more than 100 megapixels.
    pub fn new(rgb: &'a [u8], width: usize, height: usize) -> Result<Self> {
        let n = width.checked_mul(height).filter(|&n| n <= MOST);
        let n = n.ok_or(StatError::MemoryBudget)?;
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        if rgb.len() != 3 * n {
            return Err(StatError::DimensionMismatch {
                expected: 3 * n,
                found: rgb.len(),
            });
        }
        Ok(Self { rgb, width, height })
    }

    /// Pixels in a row.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// The pixels, `[height, width, 3]`.
    #[must_use]
    pub fn pixels(&self) -> &'a [u8] {
        self.rgb
    }

    /// Writes the part of `w` × `h` pixels at column `x` and row `y`, as far
    /// as the picture goes, on a white square of its longer side to `out`,
    /// and returns that side.
    pub(crate) fn square(
        &self,
        [x, y]: [usize; 2],
        [w, h]: [usize; 2],
        out: &mut Vec<u8>,
    ) -> Result<usize> {
        let (x, y) = (x.min(self.width), y.min(self.height));
        let (w, h) = (w.min(self.width - x), h.min(self.height - y));
        let side = w.max(h);
        // A long picture makes a square of many times its pixels.
        let size = side.checked_mul(side).filter(|&n| n <= MOST);
        let size = 3 * size.ok_or(StatError::MemoryBudget)?;
        out.clear();
        out.try_reserve(size).map_err(|_| StatError::MemoryBudget)?;
        out.resize(size, 255);
        for r in 0..h {
            let from = 3 * ((y + r) * self.width + x);
            out[3 * r * side..][..3 * w].copy_from_slice(&self.rgb[from..from + 3 * w]);
        }
        Ok(side)
    }
}

/// The samples that make each pixel of a resized row, and their weights.
#[derive(Debug, Default)]
struct Taps {
    /// The first sample, their number and where their weights start.
    at: Vec<[usize; 3]>,
    weights: Vec<i32>,
}

/// Pillow's bicubic filter, of a = -0.5.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

impl Taps {
    /// Those of the pixels `from..from + count` of `n`, resized from `len`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn plan(&mut self, len: usize, n: usize, from: usize, count: usize) {
        self.at.clear();
        self.weights.clear();
        let scale = len as f64 / n as f64;
        // Shrinking widens the filter, so that every sample counts.
        let wide = scale.max(1.0);
        let (support, narrow) = (2.0 * wide, 1.0 / wide);
        for i in from..from + count {
            let center = (i as f64 + 0.5) * scale;
            // The casts cut negative numbers to 0.
            let lo = (center - support + 0.5) as usize;
            let hi = ((center + support + 0.5) as usize).min(len);
            let weight = |j: usize| bicubic((j as f64 - center + 0.5) * narrow);
            let total: f64 = (lo..hi).map(weight).sum();
            let total = if total == 0.0 { 1.0 } else { total };
            self.at.push([lo, hi - lo, self.weights.len()]);
            self.weights.extend((lo..hi).map(|j| {
                let w = weight(j) / total * f64::from(1u32 << BITS);
                (w + 0.5f64.copysign(w)) as i32
            }));
        }
    }
}

/// A sum in fixed point as an 8-bit number.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[inline(always)]
fn clip(s: i32) -> u8 {
    (s >> BITS).clamp(0, 255) as u8
}

const HALF: i32 = 1 << (BITS - 1);

/// Resizes one row, whose colors are put apart in `apart` first.
struct Across<'a> {
    row: &'a [u8],
    taps: &'a Taps,
    apart: &'a mut [i32],
    out: &'a mut [u8],
}

impl Job for Across<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        let n = self.row.len() / 3;
        let (r, gb) = self.apart.split_at_mut(n);
        let (g, b) = gb.split_at_mut(n);
        let (px, _) = self.row.as_chunks::<3>();
        for (((p, r), g), b) in px.iter().zip(&mut *r).zip(&mut *g).zip(&mut *b) {
            (*r, *g, *b) = (p[0].into(), p[1].into(), p[2].into());
        }
        let (out, _) = self.out.as_chunks_mut::<3>();
        for (o, &[lo, len, at]) in out.iter_mut().zip(&self.taps.at) {
            let w = &self.taps.weights[at..at + len];
            for (o, c) in o.iter_mut().zip([&*r, &*g, &*b]) {
                let mut s = HALF;
                for (&w, &x) in w.iter().zip(&c[lo..lo + len]) {
                    s = s.wrapping_add(w.wrapping_mul(x));
                }
                *o = clip(s);
            }
        }
    }
}

/// Adds rows of `from`, each times its weight, to a row.
struct Down<'a> {
    from: &'a [u8],
    weights: &'a [i32],
    sums: &'a mut [i32],
    out: &'a mut [u8],
}

impl Job for Down<'_> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        let n = self.out.len();
        let sums = &mut self.sums[..n];
        sums.fill(HALF);
        for (row, &w) in self.from.chunks_exact(n).zip(self.weights) {
            for (s, &x) in sums.iter_mut().zip(row) {
                *s = s.wrapping_add(w.wrapping_mul(i32::from(x)));
            }
        }
        for (o, &s) in self.out.iter_mut().zip(&*sums) {
            *o = clip(s);
        }
    }
}

thread_local! {
    static ROW: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// Calls `f` with a buffer of `n` numbers that each thread keeps.
fn with_row(n: usize, f: impl FnOnce(&mut [i32])) {
    ROW.with(|b| {
        let b = &mut *b.borrow_mut();
        if b.len() < n {
            b.resize(n, 0);
        }
        f(&mut b[..n]);
    });
}

/// Resizes pictures the way that trains networks best: a bicubic filter that
/// widens as a picture shrinks, so that every pixel counts and no fine
/// pattern turns into false stripes, to the bit as Pillow 11 does it.
///
/// Nearest-neighbour picks one pixel in many and bilinear or bicubic filters
/// of fixed width only a few, so a photo shrunk by them flickers with every
/// small change of size. On Imagenette shrunk to 48 × 48, a network reached
/// 57 % on photos shrunk by nearest-neighbour after learning from photos
/// shrunk by this filter, and 90 % on photos shrunk by it.
///
/// It keeps what it works with, so pictures of one size cost no memory after
/// the first.
///
/// ```
/// use ferrostat::vision::{Image, Resizer};
///
/// let gray = vec![128u8; 3 * 40 * 20];
/// let img = Image::new(&gray, 40, 20)?;
/// let mut r = Resizer::new();
/// let mut out = Vec::new();
/// r.middle_square(&img, 8, &mut out)?;
/// assert_eq!(out.len(), 3 * 8 * 8);
/// assert!(out.iter().all(|&v| v == 128));
/// r.resize(&img, 10, 5, &mut out)?;
/// assert_eq!(out.len(), 3 * 10 * 5);
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Debug, Default)]
pub struct Resizer {
    across: Taps,
    down: Taps,
    middle: Vec<u8>,
}

/// Makes `v` `n` long, or fails when memory is short.
fn grow(v: &mut Vec<u8>, n: usize) -> Result<()> {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| StatError::MemoryBudget)?;
    v.resize(n, 0);
    Ok(())
}

impl Resizer {
    /// One that has worked on nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Writes `img` resized to `width` × `height`, stretched if its sides
    /// are not in the same proportion, to `out`, `[height, width, 3]`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a side of 0 or more than 2¹⁶, and
    /// [`StatError::MemoryBudget`] when memory is short.
    pub fn resize(
        &mut self,
        img: &Image<'_>,
        width: usize,
        height: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        sides(width, height)?;
        grow(out, 3 * width * height)?;
        self.part(img, [width, height], [0, 0], [width, height], out)
    }

    /// Writes the middle square of `img`, `side` × `side`, to `out`,
    /// `[side, side, 3]`: the shorter side is resized to `side` and as much
    /// of the longer cut off at each end.
    ///
    /// It is the same as cutting out the middle square first and resizing
    /// that, but for the pixels on the square's edges, whose filter also
    /// reads the few pixels just outside it.
    ///
    /// # Errors
    ///
    /// As [`resize`](Self::resize).
    pub fn middle_square(&mut self, img: &Image<'_>, side: usize, out: &mut Vec<u8>) -> Result<()> {
        sides(side, side)?;
        grow(out, 3 * side * side)?;
        let [nw, nh, left, top] = fitted(img, side, side);
        self.part(img, [nw, nh], [left, top], [side, side], out)
    }

    /// Writes the part `[cw, ch]` at `[left, top]` of `img` resized to
    /// `[nw, nh]` to `out`. Only what ends up in the part is computed.
    fn part(
        &mut self,
        img: &Image<'_>,
        [nw, nh]: [usize; 2],
        [left, top]: [usize; 2],
        [cw, ch]: [usize; 2],
        out: &mut [u8],
    ) -> Result<()> {
        let (w, h) = (img.width, img.height);
        let out = &mut out[..3 * cw * ch];
        self.down.plan(h, nh, top, ch);
        let rows = if nh == h {
            top..top + ch
        } else {
            let first = self.down.at.first().map_or(0, |t| t[0]);
            first..self.down.at.last().map_or(h, |t| t[0] + t[1])
        };
        // With no rows to mix, the columns go straight out.
        let a: &mut [u8] = if nh == h {
            &mut *out
        } else {
            grow(&mut self.middle, 3 * cw * rows.len())?;
            &mut self.middle
        };
        if nw == w {
            for (r, o) in rows.clone().zip(a.chunks_exact_mut(3 * cw)) {
                o.copy_from_slice(&img.rgb[3 * (r * w + left)..][..3 * cw]);
            }
        } else {
            self.across.plan(w, nw, left, cw);
            let taps = &self.across;
            fill_rows(a, 3 * cw, 3 * (taps.weights.len() + w), |first, part| {
                with_row(3 * w, |apart| {
                    for (i, out) in part.chunks_exact_mut(3 * cw).enumerate() {
                        let r = rows.start + first + i;
                        simd(Across {
                            row: &img.rgb[3 * r * w..3 * (r + 1) * w],
                            taps,
                            apart,
                            out,
                        });
                    }
                });
            });
        }
        if nh != h {
            let (taps, a) = (&self.down, &*self.middle);
            let work = 3 * taps.weights.len();
            fill_rows(out, 3 * cw, work, |first, part| {
                with_row(3 * cw, |sums| {
                    for (i, out) in part.chunks_exact_mut(3 * cw).enumerate() {
                        let [lo, len, at] = taps.at[first + i];
                        simd(Down {
                            from: &a[3 * cw * (lo - rows.start)..],
                            weights: &taps.weights[at..at + len],
                            sums,
                            out,
                        });
                    }
                });
            });
        }
        Ok(())
    }
}

/// The most pixels a side of a resized picture may have.
const LONGEST_SIDE: usize = 1 << 16;

/// Checks the sides of a resized picture.
fn sides(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 || w > LONGEST_SIDE || h > LONGEST_SIDE {
        return Err(StatError::InvalidParameter(
            "a resized picture's sides are 1 to 65,536 pixels",
        ));
    }
    Ok(())
}

/// The size `img` is resized to so its shorter side is `short`, and where a
/// part `w` × `h` in its middle starts.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn fitted(img: &Image<'_>, short: usize, size: usize) -> [usize; 4] {
    let (w, h) = (img.width, img.height);
    // As Pillow and torchvision, the longer side is cut, not rounded, and
    // never shorter than the shorter.
    let longer =
        |long: usize, s: usize| ((short as f64 * long as f64 / s as f64) as usize).max(short);
    let (nw, nh) = if w < h {
        (short, longer(h, w))
    } else {
        (longer(w, h), short)
    };
    [nw, nh, (nw - size) / 2, (nh - size) / 2]
}

/// Turns pictures into what an image encoder sees: the shorter side resized
/// by a bicubic filter, to the bit as Pillow 11 does it, the middle square cut
/// out and each color scaled.
#[derive(Debug)]
pub(crate) struct Eye {
    /// The shorter side's length, and the square's.
    resize: usize,
    size: usize,
    /// What each value of each color becomes.
    scaled: Box<[[f32; 256]; 3]>,
    resizer: Resizer,
    seen: Vec<u8>,
}

impl Eye {
    /// One for a square of `size` out of `resize`, which is no less.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(crate) fn new(resize: usize, size: usize, mean: [f64; 3], std: [f64; 3]) -> Self {
        let mut scaled = Box::new([[0.0; 256]; 3]);
        for ((t, m), s) in scaled.iter_mut().zip(mean).zip(std) {
            for (i, x) in t.iter_mut().enumerate() {
                *x = ((i as f64 / 255.0 - m) / s) as f32;
            }
        }
        Self {
            resize: resize.max(size),
            size,
            scaled,
            resizer: Resizer::new(),
            seen: Vec::new(),
        }
    }

    /// Writes what is seen of `img` to `out`, `[3, size, size]`.
    pub(crate) fn see(&mut self, img: &Image<'_>, out: &mut [f32]) -> Result<()> {
        let size = self.size;
        let [nw, nh, left, top] = fitted(img, self.resize, size);
        grow(&mut self.seen, 3 * size * size)?;
        self.resizer
            .part(img, [nw, nh], [left, top], [size, size], &mut self.seen)?;
        let (px, _) = self.seen.as_chunks::<3>();
        let planes = out.chunks_exact_mut(size * size);
        for ((c, t), o) in self.scaled.iter().enumerate().zip(planes) {
            for (o, p) in o.iter_mut().zip(px) {
                *o = t[usize::from(p[c])];
            }
        }
        Ok(())
    }
}
