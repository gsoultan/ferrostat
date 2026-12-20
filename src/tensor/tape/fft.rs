//! Discrete Fourier transforms on the tape: `fft`, `ifft`, `rfft` and
//! `irfft` (mimir's `FFT`, `IFFT`, `RFFT` and `IRFFT`; PyTorch's
//! `torch.fft` with its default `norm = "backward"`).
//!
//! A complex tensor of shape `[…, n]` is a real one of shape `[…, n, 2]`
//! holding real and imaginary parts, as `torch.view_as_real` shows it; the
//! axis of a transform counts the complex dimensions. Forward transforms
//! are unnormalized and inverse ones scaled by `1/n`. Every length runs in
//! `O(n log n)`: powers of two by radix-2 butterflies, others by
//! Bluestein's chirp-z algorithm on a power of two. Work is in `f64`
//! whatever the element type, lanes in parallel, and gradients are
//! PyTorch's for the real views.

use super::{bad, no_dual, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::{Float, Shape, MAX_DIMS};
use std::f64::consts::PI;

/// Which transform a node holds.
#[derive(Debug, Clone, Copy)]
pub(super) enum FftKind {
    /// Complex to complex, `e^(−2πi·jk/n)`.
    Forward,
    /// Complex to complex, `e^(2πi·jk/n) / n`.
    Inverse,
    /// Real to the `n/2 + 1` non-negative frequencies.
    Real,
    /// Those frequencies to a real signal.
    InverseReal,
}

/// `(outer, len, inner)` of the lanes along `axis` of `dims`.
fn lanes(dims: &[usize], axis: usize) -> (usize, usize, usize) {
    (
        dims[..axis].iter().product(),
        dims[axis],
        dims[axis + 1..].iter().product(),
    )
}

/// The complex dimensions of `s`, whose last dimension must be 2.
fn complex_dims(s: &Shape) -> Result<&[usize]> {
    let d = s.dims();
    match d.split_last() {
        Some((2, rest)) if !rest.is_empty() => Ok(rest),
        _ => Err(bad(
            "a complex tensor has at least 2 dimensions, the last of length 2",
        )),
    }
}

/// `dims` with `dims[axis]` set to `len`, and a trailing 2 if `complex`.
fn reshaped(dims: &[usize], axis: usize, len: usize, complex: bool) -> Result<Shape> {
    let mut d = [0; MAX_DIMS];
    let nd = dims.len() + usize::from(complex);
    if nd > MAX_DIMS {
        return Err(bad("tensors have at most 6 dimensions"));
    }
    d[..dims.len()].copy_from_slice(dims);
    d[axis] = len;
    if complex {
        d[dims.len()] = 2;
    }
    Shape::new(&d[..nd])
}

/// The plan for transforms of length `n`: a power of two `m ≥ n` and the
/// lengths of its tables in the scratch.
#[derive(Clone, Copy)]
struct Plan {
    n: usize,
    m: usize,
    /// Whether `n` is not a power of two (Bluestein).
    chirp: bool,
}

impl Plan {
    fn new(n: usize) -> Result<Self> {
        if n.is_power_of_two() || n <= 1 {
            return Ok(Plan {
                n,
                m: n.max(1),
                chirp: false,
            });
        }
        let m = (2 * n - 1)
            .checked_next_power_of_two()
            .ok_or_else(|| bad("transform too long"))?;
        Ok(Plan { n, m, chirp: true })
    }

    /// `f64`s of shared tables: twiddles (`m/2` complex) and, for
    /// Bluestein, the chirp (`n`) and its filter's transform (`m`).
    fn tables(&self) -> usize {
        let tw = self.m; // m/2 complex values
        if self.chirp {
            tw + 2 * self.n + 2 * self.m
        } else {
            tw
        }
    }

    /// `f64`s of scratch per lane beyond its `2n` values.
    fn work(&self) -> usize {
        if self.chirp {
            2 * self.m
        } else {
            0
        }
    }

    /// Fills the tables.
    fn fill(&self, tab: &mut [f64]) {
        let (tw, rest) = tab.split_at_mut(self.m);
        let m = self.m;
        for k in 0..m / 2 {
            let a = -2.0 * PI * k as f64 / m as f64;
            tw[2 * k] = a.cos();
            tw[2 * k + 1] = a.sin();
        }
        if !self.chirp {
            return;
        }
        let n = self.n;
        let (chirp, filt) = rest.split_at_mut(2 * n);
        // c_j = e^(−πi·j²/n), j² taken mod 2n so the angle stays exact.
        for j in 0..n {
            let q = ((j as u128 * j as u128) % (2 * n as u128)) as f64;
            let a = -PI * q / n as f64;
            chirp[2 * j] = a.cos();
            chirp[2 * j + 1] = a.sin();
        }
        // b_j = conj(c_j) at j and m − j, transformed.
        filt[..2 * m].iter_mut().for_each(|v| *v = 0.0);
        for j in 0..n {
            let (re, im) = (chirp[2 * j], -chirp[2 * j + 1]);
            filt[2 * j] = re;
            filt[2 * j + 1] = im;
            if j > 0 {
                filt[2 * (m - j)] = re;
                filt[2 * (m - j) + 1] = im;
            }
        }
        radix2(tw, &mut filt[..2 * m], m);
    }

    /// The unnormalized forward transform of the `n` complex values of
    /// `x`, in place; `work` holds [`Plan::work`] values.
    fn forward(&self, tab: &[f64], x: &mut [f64], work: &mut [f64]) {
        let (tw, rest) = tab.split_at(self.m);
        if !self.chirp {
            radix2(tw, x, self.n);
            return;
        }
        let (n, m) = (self.n, self.m);
        let (chirp, filt) = rest.split_at(2 * n);
        let a = &mut work[..2 * m];
        for j in 0..n {
            let (xr, xi, cr, ci) = (x[2 * j], x[2 * j + 1], chirp[2 * j], chirp[2 * j + 1]);
            a[2 * j] = xr * cr - xi * ci;
            a[2 * j + 1] = xr * ci + xi * cr;
        }
        a[2 * n..].iter_mut().for_each(|v| *v = 0.0);
        radix2(tw, a, m);
        // A·B, then the inverse transform as conj(F(conj(·)))/m.
        for k in 0..m {
            let (ar, ai, br, bi) = (a[2 * k], a[2 * k + 1], filt[2 * k], filt[2 * k + 1]);
            a[2 * k] = ar * br - ai * bi;
            a[2 * k + 1] = -(ar * bi + ai * br);
        }
        radix2(tw, a, m);
        let inv = 1.0 / m as f64;
        for k in 0..n {
            let (ar, ai) = (a[2 * k] * inv, -a[2 * k + 1] * inv);
            let (cr, ci) = (chirp[2 * k], chirp[2 * k + 1]);
            x[2 * k] = ar * cr - ai * ci;
            x[2 * k + 1] = ar * ci + ai * cr;
        }
    }

    /// The unnormalized inverse transform (exponent positive), in place.
    fn inverse(&self, tab: &[f64], x: &mut [f64], work: &mut [f64]) {
        for v in x[..2 * self.n].iter_mut().skip(1).step_by(2) {
            *v = -*v;
        }
        self.forward(tab, x, work);
        for v in x[..2 * self.n].iter_mut().skip(1).step_by(2) {
            *v = -*v;
        }
    }
}

/// The unnormalized forward transform of the `n` (a power of two)
/// complex values of `x` in place, by iterative radix-2 butterflies;
/// `tw` holds `e^(−2πi·k/m)` for `k < m/2`, `m` a power-of-two multiple
/// of `n`.
fn radix2(tw: &[f64], x: &mut [f64], n: usize) {
    if n <= 1 {
        return;
    }
    let m2 = tw.len() / 2; // m/2 twiddles
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            x.swap(2 * i, 2 * j);
            x.swap(2 * i + 1, 2 * j + 1);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        // Twiddle k of this stage is tw[k · m/len].
        let stride = 2 * m2 / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (tw[2 * k * stride], tw[2 * k * stride + 1]);
                let (p, q) = (start + k, start + k + half);
                let (ur, ui) = (x[2 * p], x[2 * p + 1]);
                let (vr0, vi0) = (x[2 * q], x[2 * q + 1]);
                let (vr, vi) = (vr0 * wr - vi0 * wi, vr0 * wi + vi0 * wr);
                x[2 * p] = ur + vr;
                x[2 * p + 1] = ui + vi;
                x[2 * q] = ur - vr;
                x[2 * q + 1] = ui - vi;
            }
        }
        len *= 2;
    }
}

/// Runs `lanes` transforms of length `plan.n` in the scratch `w`:
/// `load(l, x)` fills lane `l`'s `2n` values, the transform (inverse if
/// `inverse`) runs in parallel, then `store(l, x)` reads each lane in
/// order.
fn transform_lanes(
    w: &mut Vec<f64>,
    plan: Plan,
    lanes: usize,
    inverse: bool,
    load: impl Fn(usize, &mut [f64]) + Sync,
    mut store: impl FnMut(usize, &[f64]),
) -> Result<()> {
    let nt = plan.tables();
    let per = 2 * plan.n + plan.work();
    let total = lanes
        .checked_mul(per)
        .and_then(|v| v.checked_add(nt))
        .ok_or_else(|| bad("transform too large"))?;
    if w.len() < total {
        w.try_reserve(total - w.len())
            .map_err(|_| bad("allocation too large"))?;
        w.resize(total, 0.0);
    }
    let (tab, body) = w.split_at_mut(nt);
    plan.fill(tab);
    let tab = &*tab;
    let n = plan.n;
    let work = 5 * plan.m * (plan.m.trailing_zeros() as usize + 1);
    crate::ml::par::rows(
        &mut body[..lanes * per],
        per.max(1),
        work,
        |first, block| {
            for (j, lane) in block.chunks_exact_mut(per).enumerate() {
                let (x, scratch) = lane.split_at_mut(2 * n);
                load(first + j, x);
                if inverse {
                    plan.inverse(tab, x, scratch);
                } else {
                    plan.forward(tab, x, scratch);
                }
            }
        },
    );
    for l in 0..lanes {
        store(l, &body[l * per..l * per + 2 * n]);
    }
    Ok(())
}

/// `out = scale · F(src)` along the lanes `(outer, n, inner)` of the
/// complex `src`, `F` the unnormalized transform (inverse if `inverse`).
#[allow(clippy::too_many_arguments)]
fn complex_lanes<T: Float>(
    w: &mut Vec<f64>,
    src: &[T],
    outer: usize,
    n: usize,
    inner: usize,
    inverse: bool,
    scale: f64,
    out: &mut [T],
) -> Result<()> {
    let plan = Plan::new(n)?;
    let at = |l: usize, j: usize| ((l / inner * n + j) * inner + l % inner) * 2;
    transform_lanes(
        w,
        plan,
        outer * inner,
        inverse,
        |l, x| {
            for j in 0..n {
                x[2 * j] = src[at(l, j)].to_f64();
                x[2 * j + 1] = src[at(l, j) + 1].to_f64();
            }
        },
        |l, x| {
            for j in 0..n {
                out[at(l, j)] = T::from_f64(scale * x[2 * j]);
                out[at(l, j) + 1] = T::from_f64(scale * x[2 * j + 1]);
            }
        },
    )
}

impl<T: Float> Tape<T> {
    /// The discrete Fourier transform of the complex `a` (`[…, 2]`) along
    /// complex dimension `axis`, `X[k] = Σ x[j]·e^(−2πi·jk/n)` (PyTorch's
    /// `torch.fft.fft`).
    pub fn fft(&mut self, a: Var, axis: usize) -> Result<Var> {
        no_dual::<T>()?;
        self.complex_transform(a, axis, FftKind::Forward)
    }

    /// The inverse discrete Fourier transform of the complex `a` along
    /// complex dimension `axis`, `x[j] = Σ X[k]·e^(2πi·jk/n) / n`
    /// (PyTorch's `torch.fft.ifft`).
    pub fn ifft(&mut self, a: Var, axis: usize) -> Result<Var> {
        no_dual::<T>()?;
        self.complex_transform(a, axis, FftKind::Inverse)
    }

    fn complex_transform(&mut self, a: Var, axis: usize, kind: FftKind) -> Result<Var> {
        let sa = self.shape_of(a)?;
        let cd = complex_dims(&sa)?;
        if axis >= cd.len() {
            return Err(bad("axis out of range"));
        }
        let (outer, n, inner) = lanes(cd, axis);
        let inverse = matches!(kind, FftKind::Inverse);
        let mut out = self.take_dirty(sa.numel())?;
        let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
        let mut w = std::mem::take(&mut self.wide);
        let r = complex_lanes(
            &mut w,
            self.data(a.0),
            outer,
            n,
            inner,
            inverse,
            scale,
            &mut out,
        );
        self.wide = w;
        if let Err(e) = r {
            self.give(out);
            return Err(e);
        }
        let ng = self.ng(a.0);
        Ok(self.push(sa, out, Op::Fft { a: a.0, axis, kind }, ng))
    }

    /// The `n/2 + 1` non-negative frequencies of the discrete Fourier
    /// transform of the real `a` along `axis`, `n` its length there, as a
    /// complex tensor (PyTorch's `torch.fft.rfft`): the others are their
    /// conjugates.
    pub fn rfft(&mut self, a: Var, axis: usize) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let d = sa.dims();
        if axis >= d.len() {
            return Err(bad("axis out of range"));
        }
        let (outer, n, inner) = lanes(d, axis);
        if n == 0 {
            return Err(bad("rfft needs a non-empty axis"));
        }
        let h = n / 2 + 1;
        let so = reshaped(d, axis, h, true)?;
        let mut out = self.take_dirty(so.numel())?;
        let plan = Plan::new(n)?;
        let mut w = std::mem::take(&mut self.wide);
        let r = {
            let src = self.data(a.0);
            let o = &mut out;
            transform_lanes(
                &mut w,
                plan,
                outer * inner,
                false,
                |l, x| {
                    let (lo, li) = (l / inner, l % inner);
                    for j in 0..n {
                        x[2 * j] = src[(lo * n + j) * inner + li].to_f64();
                        x[2 * j + 1] = 0.0;
                    }
                },
                |l, x| {
                    let (lo, li) = (l / inner, l % inner);
                    for k in 0..h {
                        let at = ((lo * h + k) * inner + li) * 2;
                        o[at] = T::from_f64(x[2 * k]);
                        o[at + 1] = T::from_f64(x[2 * k + 1]);
                    }
                },
            )
        };
        self.wide = w;
        if let Err(e) = r {
            self.give(out);
            return Err(e);
        }
        let ng = self.ng(a.0);
        Ok(self.push(
            so,
            out,
            Op::Fft {
                a: a.0,
                axis,
                kind: FftKind::Real,
            },
            ng,
        ))
    }

    /// The real signal of length `n` whose [`Tape::rfft`] along complex
    /// dimension `axis` is the complex `a` (PyTorch's
    /// `torch.fft.irfft(a, n, dim = axis)`): `a` holds frequencies `0` to
    /// `n/2`, cut or padded with zeros to `n/2 + 1`, and the imaginary
    /// parts of frequency 0 and, for an even `n`, `n/2` are ignored.
    /// `None` means `n = 2(m − 1)` for `m` frequencies.
    pub fn irfft(&mut self, a: Var, axis: usize, n: Option<usize>) -> Result<Var> {
        no_dual::<T>()?;
        let sa = self.shape_of(a)?;
        let cd = complex_dims(&sa)?;
        if axis >= cd.len() {
            return Err(bad("axis out of range"));
        }
        let (outer, m, inner) = lanes(cd, axis);
        let n = match n {
            Some(n) => n,
            None => 2 * m.saturating_sub(1),
        };
        if n == 0 {
            return Err(bad("irfft needs an output length of at least 1"));
        }
        let h = n / 2 + 1;
        let so = reshaped(cd, axis, n, false)?;
        let mut out = self.take_dirty(so.numel())?;
        let plan = Plan::new(n)?;
        let scale = 1.0 / n as f64;
        let mut w = std::mem::take(&mut self.wide);
        let r = {
            let src = self.data(a.0);
            let o = &mut out;
            transform_lanes(
                &mut w,
                plan,
                outer * inner,
                true,
                |l, x| {
                    let (lo, li) = (l / inner, l % inner);
                    // The Hermitian spectrum of length n.
                    for k in 0..h {
                        let (re, im) = if k < m {
                            let at = ((lo * m + k) * inner + li) * 2;
                            (src[at].to_f64(), src[at + 1].to_f64())
                        } else {
                            (0.0, 0.0)
                        };
                        let im = if k == 0 || 2 * k == n { 0.0 } else { im };
                        x[2 * k] = re;
                        x[2 * k + 1] = im;
                        if k > 0 && k < n - k {
                            x[2 * (n - k)] = re;
                            x[2 * (n - k) + 1] = -im;
                        }
                    }
                },
                |l, x| {
                    let (lo, li) = (l / inner, l % inner);
                    for j in 0..n {
                        o[(lo * n + j) * inner + li] = T::from_f64(scale * x[2 * j]);
                    }
                },
            )
        };
        self.wide = w;
        if let Err(e) = r {
            self.give(out);
            return Err(e);
        }
        let ng = self.ng(a.0);
        Ok(self.push(
            so,
            out,
            Op::Fft {
                a: a.0,
                axis,
                kind: FftKind::InverseReal,
            },
            ng,
        ))
    }

    /// The gradient of a transform node `i` of `a`.
    pub(super) fn back_fft(
        &mut self,
        a: usize,
        axis: usize,
        kind: FftKind,
        i: usize,
        dy: &[T],
    ) -> Result<()> {
        let sa = self.shape(a);
        let so = self.shape(i);
        let mut g = self.take_dirty(sa.numel())?;
        let mut w = std::mem::take(&mut self.wide);
        let r = match kind {
            // The adjoint of F is n times the inverse transform, that of
            // the inverse transform F/n.
            FftKind::Forward | FftKind::Inverse => {
                let cd = complex_dims(&sa)?;
                let (outer, n, inner) = lanes(cd, axis);
                let inverse = matches!(kind, FftKind::Forward);
                let scale = if inverse { 1.0 } else { 1.0 / n as f64 };
                complex_lanes(&mut w, dy, outer, n, inner, inverse, scale, &mut g)
            }
            // Re of the inverse transform of gY padded with zeros to n.
            FftKind::Real => {
                let (outer, n, inner) = lanes(sa.dims(), axis);
                let h = n / 2 + 1;
                let plan = Plan::new(n)?;
                let o = &mut g;
                transform_lanes(
                    &mut w,
                    plan,
                    outer * inner,
                    true,
                    |l, x| {
                        let (lo, li) = (l / inner, l % inner);
                        x.iter_mut().for_each(|v| *v = 0.0);
                        for k in 0..h {
                            let at = ((lo * h + k) * inner + li) * 2;
                            x[2 * k] = dy[at].to_f64();
                            x[2 * k + 1] = dy[at + 1].to_f64();
                        }
                    },
                    |l, x| {
                        let (lo, li) = (l / inner, l % inner);
                        for j in 0..n {
                            o[(lo * n + j) * inner + li] = T::from_f64(x[2 * j]);
                        }
                    },
                )
            }
            // rfft(gx)/n, the frequencies that have a mirror image
            // doubled, cut or padded to the input's m.
            FftKind::InverseReal => {
                let cd = complex_dims(&sa)?;
                let (outer, m, inner) = lanes(cd, axis);
                let n = so.dims()[axis];
                let h = n / 2 + 1;
                let plan = Plan::new(n)?;
                let scale = 1.0 / n as f64;
                let o = &mut g;
                transform_lanes(
                    &mut w,
                    plan,
                    outer * inner,
                    false,
                    |l, x| {
                        let (lo, li) = (l / inner, l % inner);
                        for j in 0..n {
                            x[2 * j] = dy[(lo * n + j) * inner + li].to_f64();
                            x[2 * j + 1] = 0.0;
                        }
                    },
                    |l, x| {
                        let (lo, li) = (l / inner, l % inner);
                        for k in 0..m {
                            let at = ((lo * m + k) * inner + li) * 2;
                            let (re, im) = if k < h {
                                let f = if k == 0 || 2 * k == n {
                                    scale
                                } else {
                                    2.0 * scale
                                };
                                let im = if k == 0 || 2 * k == n {
                                    0.0
                                } else {
                                    x[2 * k + 1]
                                };
                                (f * x[2 * k], f * im)
                            } else {
                                (0.0, 0.0)
                            };
                            o[at] = T::from_f64(re);
                            o[at + 1] = T::from_f64(im);
                        }
                    },
                )
            }
        };
        self.wide = w;
        if let Err(e) = r {
            self.give(g);
            return Err(e);
        }
        self.acc(a, g);
        Ok(())
    }
}
