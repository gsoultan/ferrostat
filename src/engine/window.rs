//! Convolutions, pooling and sliding windows of the lazy engine.

use super::graph::{bad, DType, Engine, Lazy, Op};
use super::view::{Dims, MAX_RANK};
use crate::error::{Result, StatError};
use crate::tensor::conv::Conv;

/// How windows move over an image: the same in every spatial dimension.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Window {
    /// The distance between windows; 0 stands for 1 in a convolution and
    /// for the size of the window in pooling.
    pub stride: usize,
    /// The elements added before and after each spatial dimension.
    pub padding: usize,
    /// The distance between the elements of a window; 0 stands for 1.
    pub dilation: usize,
    /// The groups a convolution's channels are split into; 0 stands for 1.
    pub groups: usize,
}

impl Default for Window {
    fn default() -> Self {
        Self {
            stride: 0,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// What a node with a [`Conv`] computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Slide {
    /// `[b…, d…] → [b…, k…, o…]`, with a fill in the padding.
    Unfold,
    /// The adjoint of `Unfold`.
    Fold,
    /// `(x, w) → y`, and its derivatives `(dy, w) → dx`, `(x, dy) → dw`.
    Conv,
    ConvImage,
    ConvWeight,
    /// `x → y`, `(x, dy) → dx`, and the places of the maxima.
    MaxPool,
    MaxPoolGrad,
    PoolPlaces,
}

const FIT: StatError = StatError::InvalidParameter("the window does not fit the image");

/// The spatial part of a geometry: windows of `kernel` over `image`.
fn geometry(kernel: &[usize], image: &[usize], w: Window, unit: bool) -> Result<Conv> {
    let mut cv = Conv {
        n: 1,
        g: 1,
        c: 1,
        m: 1,
        k: [1; 3],
        stride: [1; 3],
        dil: [1; 3],
        pad: [0; 3],
        i: [1; 3],
        o: [1; 3],
    };
    let s = kernel.len();
    if s == 0 || s > 3 || image.len() != s {
        return bad("windows slide over one to three dimensions");
    }
    for (q, d) in (3 - s..3).enumerate() {
        let k = kernel[q];
        cv.k[d] = k;
        cv.stride[d] = match w.stride {
            0 if unit => 1,
            0 => k,
            v => v,
        };
        cv.dil[d] = w.dilation.max(1);
        cv.pad[d] = w.padding;
        cv.i[d] = image[q];
        let span = k
            .checked_sub(1)
            .and_then(|k| k.checked_mul(cv.dil[d]))
            .and_then(|k| k.checked_add(1))
            .ok_or(FIT)?;
        let room = w
            .padding
            .checked_mul(2)
            .and_then(|p| p.checked_add(image[q]))
            .and_then(|r| r.checked_sub(span))
            .ok_or(FIT)?;
        cv.o[d] = room / cv.stride[d] + 1;
    }
    Ok(cv)
}

/// The dimensions `lead` and then the last `s` of `tail`.
fn shape(lead: &[usize], tails: &[(&[usize; 3], usize)]) -> Result<Dims> {
    let mut d = [0; MAX_RANK];
    let mut n = lead.len();
    if n + tails.iter().map(|t| t.1).sum::<usize>() > MAX_RANK {
        return bad("a lazy tensor has at most 8 dimensions");
    }
    d[..n].copy_from_slice(lead);
    for &(t, s) in tails {
        d[n..n + s].copy_from_slice(&t[3 - s..]);
        n += s;
    }
    Dims::new(&d[..n])
}

impl Engine {
    fn slide(&mut self, kind: Slide, cv: Conv, out: Dims, args: &[Lazy]) -> Result<Lazy> {
        let at = self.window(cv)?;
        let dtype = if kind == Slide::PoolPlaces {
            DType::I32
        } else {
            DType::F32
        };
        self.push(
            Op::Slide {
                kind,
                at,
                fill: 0.0,
            },
            dtype,
            out,
            args,
        )
    }

    fn floats(&self, ts: &[Lazy]) -> Result<()> {
        for &t in ts {
            if !self.at(t)?.dtype.is_float() {
                return bad("the operation takes floats");
            }
        }
        Ok(())
    }

    /// The sliding windows over the last `kernel.len()` dimensions of `t`:
    /// `[b…, d…]` becomes `[b…, k…, o…]`, whose element `[b, k, o]` is
    /// `t[b, o·stride + k·dilation − padding]`, or `fill` in the padding.
    /// The stride defaults to 1.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if a window does not fit, unless `t`
    /// holds floats, or past 8 dimensions.
    pub fn unfold(&mut self, t: Lazy, kernel: &[usize], w: Window, fill: f32) -> Result<Lazy> {
        self.floats(&[t])?;
        let s = self.shape(t)?;
        let lead = s.rank().checked_sub(kernel.len()).ok_or(FIT)?;
        let mut cv = geometry(kernel, &s.as_slice()[lead..], w, true)?;
        cv.n = s.as_slice()[..lead].iter().product();
        self.unfold_as(t, cv, &s.as_slice()[..lead], kernel.len(), fill)
    }

    fn unfold_as(
        &mut self,
        t: Lazy,
        cv: Conv,
        lead: &[usize],
        k: usize,
        fill: f32,
    ) -> Result<Lazy> {
        let out = shape(lead, &[(&cv.k, k), (&cv.o, k)])?;
        let at = self.window(cv)?;
        let op = Op::Slide {
            kind: Slide::Unfold,
            at,
            fill,
        };
        let dtype = self.at(t)?.dtype;
        self.push(op, dtype, out, &[t])
    }

    /// The adjoint of [`unfold`](Engine::unfold): adds the windows
    /// `[b…, k…, o…]` up into `[b…, image…]`.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `t` does not hold the windows of
    /// such an image, otherwise as [`unfold`](Engine::unfold).
    pub fn fold(&mut self, t: Lazy, image: &[usize], kernel: &[usize], w: Window) -> Result<Lazy> {
        self.floats(&[t])?;
        let s = self.shape(t)?;
        let k = kernel.len();
        let lead = s.rank().checked_sub(2 * k).ok_or(FIT)?;
        let mut cv = geometry(kernel, image, w, true)?;
        cv.n = s.as_slice()[..lead].iter().product();
        let want = shape(&s.as_slice()[..lead], &[(&cv.k, k), (&cv.o, k)])?;
        if want != s {
            return Err(StatError::DimensionMismatch {
                expected: want.numel(),
                found: s.numel(),
            });
        }
        let out = shape(&s.as_slice()[..lead], &[(&cv.i, k)])?;
        let y = self.slide(Slide::Fold, cv, out, &[t])?;
        let dtype = self.at(t)?.dtype;
        self.cast(y, dtype)
    }

    fn with_bias(
        &mut self,
        y: Lazy,
        bias: Option<Lazy>,
        channels: usize,
        s: usize,
    ) -> Result<Lazy> {
        let Some(b) = bias else { return Ok(y) };
        let n = self.shape(b)?;
        if n.as_slice() != [channels] {
            return Err(StatError::DimensionMismatch {
                expected: channels,
                found: n.numel(),
            });
        }
        let mut d = [1; 4];
        d[0] = channels;
        let b = self.reshape(b, &d[..=s])?;
        self.add(y, b)
    }

    /// The convolution (cross-correlation, as `torch.nn.functional.conv2d`)
    /// of `x`, `[n, c, d…]` in one to three spatial dimensions, with the
    /// weights `w`, `[out, c / groups, k…]`, plus `bias`, `[out]`.
    ///
    /// ```
    /// use ferrostat::engine::{Engine, Window};
    ///
    /// # fn main() -> ferrostat::Result<()> {
    /// let mut g = Engine::new();
    /// let x = g.data(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4])?;
    /// let w = g.data(&[1.0, 1.0], &[1, 1, 2])?;
    /// let y = g.conv(x, w, None, Window::default())?;
    /// g.realize(&[y])?;
    /// assert_eq!(g.read(y)?, &[3.0, 5.0, 7.0]);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] or [`StatError::InvalidParameter`]
    /// if the shapes do not fit, or unless all hold floats.
    pub fn conv(&mut self, x: Lazy, w: Lazy, bias: Option<Lazy>, opts: Window) -> Result<Lazy> {
        self.floats(&[x, w])?;
        let dtype = self.promoted(&[x, w])?;
        let (xs, ws, g) = (self.shape(x)?, self.shape(w)?, opts.groups.max(1));
        if xs.rank() < 3 || ws.rank() != xs.rank() {
            return bad("a convolution takes [n, c, d…] and weights of as many dimensions");
        }
        if ws[0] % g != 0 || ws[1].checked_mul(g) != Some(xs[1]) {
            return Err(StatError::DimensionMismatch {
                expected: xs[1],
                found: ws[1].saturating_mul(g),
            });
        }
        let s = xs.rank() - 2;
        let mut cv = geometry(&ws.as_slice()[2..], &xs.as_slice()[2..], opts, true)?;
        (cv.n, cv.g, cv.c, cv.m) = (xs[0], g, ws[1], ws[0] / g);
        let out = shape(&[xs[0], ws[0]], &[(&cv.o, s)])?;
        let y = self.slide(Slide::Conv, cv, out, &[x, w])?;
        let y = self.cast(y, dtype)?;
        self.with_bias(y, bias, ws[0], s)
    }

    /// [`conv`](Engine::conv) in two dimensions with strides and dilations
    /// of each, and padding before and after each: `[top, bottom, left,
    /// right]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv2(
        &mut self,
        x: Lazy,
        w: Lazy,
        bias: Option<Lazy>,
        strides: [usize; 2],
        dilations: [usize; 2],
        pads: [usize; 4],
        groups: usize,
    ) -> Result<Lazy> {
        self.floats(&[x, w])?;
        let dtype = self.promoted(&[x, w])?;
        let (xs, ws, g) = (self.shape(x)?, self.shape(w)?, groups);
        if xs.rank() != 4 || ws.rank() != 4 {
            return bad("a convolution takes [n, c, d…] and weights of as many dimensions");
        }
        if g == 0 || ws[0] % g != 0 || ws[1].checked_mul(g) != Some(xs[1]) {
            return Err(StatError::DimensionMismatch {
                expected: xs[1],
                found: ws[1].saturating_mul(g),
            });
        }
        let one = Window::default();
        let mut cv = geometry(&[1, 1], &xs.as_slice()[2..], one, true)?;
        for q in 0..2 {
            let (d, k) = (q + 1, ws[q + 2]);
            let span = k
                .checked_sub(1)
                .and_then(|k| k.checked_mul(dilations[q]))
                .and_then(|k| k.checked_add(1))
                .ok_or(FIT)?;
            let room = xs[q + 2]
                .checked_add(pads[2 * q])
                .and_then(|r| r.checked_add(pads[2 * q + 1]))
                .and_then(|r| r.checked_sub(span))
                .ok_or(FIT)?;
            if strides[q] == 0 || dilations[q] == 0 {
                return Err(FIT);
            }
            (cv.k[d], cv.stride[d], cv.dil[d]) = (k, strides[q], dilations[q]);
            (cv.pad[d], cv.o[d]) = (pads[2 * q], room / strides[q] + 1);
        }
        (cv.n, cv.g, cv.c, cv.m) = (xs[0], g, ws[1], ws[0] / g);
        let out = shape(&[xs[0], ws[0]], &[(&cv.o, 2)])?;
        let y = self.slide(Slide::Conv, cv, out, &[x, w])?;
        let y = self.cast(y, dtype)?;
        self.with_bias(y, bias, ws[0], 2)
    }

    /// The transposed convolution of `x`, `[n, c, d…]`, with the weights
    /// `w`, `[c, out / groups, k…]`, plus `bias`, `[out]`: the gradient of
    /// [`conv`](Engine::conv) with respect to its input. `extra` elements
    /// on one side of the output tell apart the sizes that a stride maps to
    /// one.
    ///
    /// # Errors
    ///
    /// As [`conv`](Engine::conv), and unless `extra` is below the stride.
    pub fn conv_transpose(
        &mut self,
        x: Lazy,
        w: Lazy,
        bias: Option<Lazy>,
        opts: Window,
        extra: usize,
    ) -> Result<Lazy> {
        self.floats(&[x, w])?;
        let dtype = self.promoted(&[x, w])?;
        let (xs, ws, g) = (self.shape(x)?, self.shape(w)?, opts.groups.max(1));
        let stride = opts.stride.max(1);
        if xs.rank() < 3 || xs.rank() > 5 || ws.rank() != xs.rank() {
            return bad("a convolution takes [n, c, d…] and weights of as many dimensions");
        }
        if extra >= stride {
            return bad("the extra output must be less than the stride");
        }
        if xs[1] % g != 0 || ws[0] != xs[1] {
            return Err(StatError::DimensionMismatch {
                expected: xs[1],
                found: ws[0],
            });
        }
        let s = xs.rank() - 2;
        let mut image = [0; 3];
        for d in 0..s {
            let full = |k: usize| {
                let span = k.checked_sub(1)?.checked_mul(opts.dilation.max(1))?;
                let all = xs[2 + d].checked_sub(1)?.checked_mul(stride)?;
                all.checked_add(span)?
                    .checked_add(1 + extra)?
                    .checked_sub(opts.padding.checked_mul(2)?)
            };
            image[d] = full(ws[2 + d]).filter(|&n| n > 0).ok_or(FIT)?;
        }
        let mut cv = geometry(&ws.as_slice()[2..], &image[..s], opts, true)?;
        let channels = ws[1].checked_mul(g).ok_or(FIT)?;
        (cv.n, cv.g, cv.c, cv.m) = (xs[0], g, ws[1], ws[0] / g);
        if cv.o[3 - s..] != xs.as_slice()[2..] {
            return Err(FIT);
        }
        let out = shape(&[xs[0], channels], &[(&cv.i, s)])?;
        let y = self.slide(Slide::ConvImage, cv, out, &[x, w])?;
        let y = self.cast(y, dtype)?;
        self.with_bias(y, bias, channels, s)
    }

    /// The largest element of each window over the last `kernel.len()`
    /// dimensions of `t`, as `torch.nn.functional.max_pool2d`. The stride
    /// defaults to the window's size, the padding holds no element, and the
    /// gradient goes to the first largest element.
    ///
    /// # Errors
    ///
    /// As [`unfold`](Engine::unfold), and if more than half a window is
    /// padding.
    pub fn max_pool(&mut self, t: Lazy, kernel: &[usize], w: Window) -> Result<Lazy> {
        self.floats(&[t])?;
        let (cv, lead) = self.pool(t, kernel, w)?;
        let out = shape(lead.as_slice(), &[(&cv.o, kernel.len())])?;
        let y = self.slide(Slide::MaxPool, cv, out, &[t])?;
        let dtype = self.at(t)?.dtype;
        self.cast(y, dtype)
    }

    /// The mean of each window, otherwise as [`max_pool`](Engine::max_pool);
    /// the padding counts as zeros.
    ///
    /// # Errors
    ///
    /// As [`max_pool`](Engine::max_pool).
    pub fn avg_pool(&mut self, t: Lazy, kernel: &[usize], w: Window) -> Result<Lazy> {
        self.floats(&[t])?;
        let (cv, lead) = self.pool(t, kernel, w)?;
        let k = kernel.len();
        let y = self.unfold_as(t, cv, lead.as_slice(), k, 0.0)?;
        let axes: [usize; 3] = std::array::from_fn(|i| lead.rank() + i);
        self.mean(y, &axes[..k])
    }

    fn pool(&self, t: Lazy, kernel: &[usize], w: Window) -> Result<(Conv, Dims)> {
        let s = self.shape(t)?;
        let lead = s.rank().checked_sub(kernel.len()).ok_or(FIT)?;
        if kernel.iter().any(|&k| w.padding > k / 2) {
            return bad("more than half of a pooling window is padding");
        }
        let mut cv = geometry(kernel, &s.as_slice()[lead..], w, false)?;
        cv.n = s.as_slice()[..lead].iter().product();
        Ok((cv, Dims::new(&s.as_slice()[..lead])?))
    }

    /// The gradients that a [`Slide`] with gradient `g` passes to its
    /// sources `a` and `b`, where wanted.
    pub(super) fn slide_back(
        &mut self,
        kind: Slide,
        at: u32,
        g: Lazy,
        [a, b]: [Lazy; 2],
        want: [bool; 2],
    ) -> Result<[Option<Lazy>; 2]> {
        let cv = self.g.windows[at as usize];
        let (sa, sb) = (self.shape(a)?, self.shape(b)?);
        let one = |e: &mut Self, i: usize, kind, s, args: [Lazy; 2]| -> Result<Option<Lazy>> {
            if want[i] {
                e.slide(kind, cv, s, &args).map(Some)
            } else {
                Ok(None)
            }
        };
        Ok(match kind {
            Slide::Conv => [
                one(self, 0, Slide::ConvImage, sa, [g, b])?,
                one(self, 1, Slide::ConvWeight, sb, [a, g])?,
            ],
            Slide::ConvImage => [
                one(self, 0, Slide::Conv, sa, [g, b])?,
                one(self, 1, Slide::ConvWeight, sb, [g, a])?,
            ],
            Slide::ConvWeight => [
                one(self, 0, Slide::ConvImage, sa, [b, g])?,
                one(self, 1, Slide::Conv, sb, [a, g])?,
            ],
            Slide::MaxPool => [one(self, 0, Slide::MaxPoolGrad, sa, [a, g])?, None],
            Slide::Unfold => [Some(self.slide(Slide::Fold, cv, sa, &[g])?), None],
            Slide::Fold => [Some(self.slide(Slide::Unfold, cv, sa, &[g])?), None],
            Slide::MaxPoolGrad if want[1] => {
                // The result is zero but at the places of the maxima.
                let (plane, oo): (usize, usize) = (cv.i.iter().product(), cv.o.iter().product());
                let flat = Dims::new(&[cv.n, oo])?;
                let p = self.slide(Slide::PoolPlaces, cv, flat, &[a])?;
                let h = self.reshape(g, &[cv.n, plane])?;
                let d = self.gather(h, 1, p)?;
                [None, Some(self.reshape(d, sb.as_slice())?)]
            }
            Slide::MaxPoolGrad | Slide::PoolPlaces => [None, None],
        })
    }
}
