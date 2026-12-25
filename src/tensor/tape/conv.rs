//! 1-D and 3-D convolutions (mimir's `Conv1d`, `Conv3d` and
//! `ConvTranspose1d`; PyTorch's functions of the same names).
//!
//! A 1-D convolution is the 2-D one over images one row high, so it shares
//! that kernel's speed. A 3-D convolution unrolls each volume into columns
//! (`vol2col`) and runs one matrix product per image and group.

use super::{bad, mismatch, Conv2d, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::conv::{Conv, Pass};
use crate::tensor::{Float, Shape};

/// Settings of a 1-D convolution: stride, zero padding on each side,
/// dilation and channel groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1d {
    /// Step between windows.
    pub stride: usize,
    /// Zeros added on each side.
    pub padding: usize,
    /// Spacing between kernel taps.
    pub dilation: usize,
    /// Channel groups (`groups = channels` is a depthwise convolution).
    pub groups: usize,
}

impl Default for Conv1d {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

impl Conv1d {
    /// Stride `s` and padding `p`.
    pub fn new(stride: usize, padding: usize) -> Self {
        Self {
            stride,
            padding,
            ..Self::default()
        }
    }

    fn as_2d(self) -> Conv2d {
        Conv2d {
            stride: (1, self.stride),
            padding: (0, self.padding),
            dilation: (1, self.dilation),
            groups: self.groups,
        }
    }
}

/// Settings of a 3-D convolution: stride, zero padding and dilation, each
/// `(depth, rows, columns)`, and channel groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3d {
    /// Step between windows.
    pub stride: (usize, usize, usize),
    /// Zeros added on each side.
    pub padding: (usize, usize, usize),
    /// Spacing between kernel taps.
    pub dilation: (usize, usize, usize),
    /// Channel groups.
    pub groups: usize,
}

impl Default for Conv3d {
    fn default() -> Self {
        Self {
            stride: (1, 1, 1),
            padding: (0, 0, 0),
            dilation: (1, 1, 1),
            groups: 1,
        }
    }
}

impl Conv3d {
    /// Stride `s` and padding `p` on every axis.
    pub fn new(stride: usize, padding: usize) -> Self {
        Self {
            stride: (stride, stride, stride),
            padding: (padding, padding, padding),
            ..Self::default()
        }
    }

    /// The same, in `groups` channel groups.
    pub fn groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }
}

/// The geometry of a 3-D window over `c × d × h × w`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Geom3 {
    c: usize,
    d: usize,
    h: usize,
    w: usize,
    k: (usize, usize, usize),
    p: Conv3d,
    o: (usize, usize, usize),
}

impl Geom3 {
    fn new(
        c: usize,
        (d, h, w): (usize, usize, usize),
        k: (usize, usize, usize),
        p: Conv3d,
    ) -> Result<Self> {
        let span = |n: usize, k: usize, s: usize, pd: usize, dl: usize| -> Result<usize> {
            if k == 0 || s == 0 || dl == 0 {
                return Err(bad("kernel, stride and dilation must be at least 1"));
            }
            let reach = dl * (k - 1) + 1;
            let full = n + 2 * pd;
            if full < reach {
                return Err(bad("the window is larger than the padded input"));
            }
            Ok((full - reach) / s + 1)
        };
        Ok(Self {
            c,
            d,
            h,
            w,
            k,
            p,
            o: (
                span(d, k.0, p.stride.0, p.padding.0, p.dilation.0)?,
                span(h, k.1, p.stride.1, p.padding.1, p.dilation.1)?,
                span(w, k.2, p.stride.2, p.padding.2, p.dilation.2)?,
            ),
        })
    }

    /// The convolution of `n` images of `g` groups into `m` channels each.
    fn slide(&self, [n, g, m]: [usize; 3]) -> Conv {
        let list = |(a, b, c)| [a, b, c];
        Conv {
            n,
            g,
            c: self.c,
            m,
            k: list(self.k),
            stride: list(self.p.stride),
            dil: list(self.p.dilation),
            pad: list(self.p.padding),
            i: [self.d, self.h, self.w],
            o: list(self.o),
        }
    }

    fn taps(&self) -> usize {
        self.k.0 * self.k.1 * self.k.2
    }

    fn outs(&self) -> usize {
        self.o.0 * self.o.1 * self.o.2
    }

    fn vol(&self) -> usize {
        self.d * self.h * self.w
    }

    /// The input coordinate output `o` reads at tap `k` on an axis.
    #[inline]
    fn coord(o: usize, k: usize, s: usize, pd: usize, dl: usize, n: usize) -> Option<usize> {
        (o * s + k * dl).checked_sub(pd).filter(|&v| v < n)
    }
}

/// `cols` (`c·kd·kh·kw × od·oh·ow`) from one volume `x` (`c × d × h × w`),
/// rows in parallel.
fn vol2col<T: Float>(x: &[T], g: &Geom3, cols: &mut [T]) {
    let n = g.outs();
    let kk = g.taps();
    let (sd, sh, sw) = g.p.stride;
    let (pd, ph, pw) = g.p.padding;
    let (dd, dh, dw) = g.p.dilation;
    crate::ml::par::rows(&mut cols[..g.c * kk * n], n.max(1), n, |first, block| {
        for (i, row) in block.chunks_exact_mut(n.max(1)).enumerate() {
            let r = first + i;
            let c = r / kk;
            let t = r % kk;
            let (kz, ky, kx) = (t / (g.k.1 * g.k.2), (t / g.k.2) % g.k.1, t % g.k.2);
            let vol = &x[c * g.vol()..(c + 1) * g.vol()];
            for oz in 0..g.o.0 {
                for oy in 0..g.o.1 {
                    let out = &mut row[(oz * g.o.1 + oy) * g.o.2..(oz * g.o.1 + oy + 1) * g.o.2];
                    let z = Geom3::coord(oz, kz, sd, pd, dd, g.d);
                    let y = Geom3::coord(oy, ky, sh, ph, dh, g.h);
                    match (z, y) {
                        (Some(z), Some(y)) => {
                            let src = &vol[(z * g.h + y) * g.w..(z * g.h + y + 1) * g.w];
                            for (ox, o) in out.iter_mut().enumerate() {
                                *o = Geom3::coord(ox, kx, sw, pw, dw, g.w)
                                    .map_or(T::ZERO, |xx| src[xx]);
                            }
                        }
                        _ => out.iter_mut().for_each(|v| *v = T::ZERO),
                    }
                }
            }
        }
    });
}

/// Adds `cols` back into one volume's gradient `dx` (the adjoint of
/// [`vol2col`]), channels in parallel.
fn col2vol<T: Float>(cols: &[T], g: &Geom3, dx: &mut [T]) {
    let n = g.outs();
    let kk = g.taps();
    let vol = g.vol();
    let (sd, sh, sw) = g.p.stride;
    let (pd, ph, pw) = g.p.padding;
    let (dd, dh, dw) = g.p.dilation;
    crate::ml::par::rows(&mut dx[..g.c * vol], vol.max(1), kk * n, |first, block| {
        for (i, plane) in block.chunks_exact_mut(vol.max(1)).enumerate() {
            let c = first + i;
            for t in 0..kk {
                let (kz, ky, kx) = (t / (g.k.1 * g.k.2), (t / g.k.2) % g.k.1, t % g.k.2);
                let row = &cols[(c * kk + t) * n..(c * kk + t + 1) * n];
                for oz in 0..g.o.0 {
                    let Some(z) = Geom3::coord(oz, kz, sd, pd, dd, g.d) else {
                        continue;
                    };
                    for oy in 0..g.o.1 {
                        let Some(y) = Geom3::coord(oy, ky, sh, ph, dh, g.h) else {
                            continue;
                        };
                        let dst = &mut plane[(z * g.h + y) * g.w..(z * g.h + y + 1) * g.w];
                        let src = &row[(oz * g.o.1 + oy) * g.o.2..(oz * g.o.1 + oy + 1) * g.o.2];
                        for (ox, &v) in src.iter().enumerate() {
                            if let Some(xx) = Geom3::coord(ox, kx, sw, pw, dw, g.w) {
                                dst[xx] += v;
                            }
                        }
                    }
                }
            }
        }
    });
}

fn ncdhw(s: &Shape) -> Result<[usize; 5]> {
    match *s.dims() {
        [n, c, d, h, w] => Ok([n, c, d, h, w]),
        _ => Err(bad(
            "expected a 5-D (batch, channels, depth, height, width) tensor",
        )),
    }
}

impl<T: Float> Tape<T> {
    /// 1-D convolution (cross-correlation, PyTorch's `conv1d`) of `x`
    /// (`[n, c, l]`) with kernels `w` (`[out, c / groups, k]`).
    pub fn conv1d(&mut self, x: Var, w: Var, p: Conv1d) -> Result<Var> {
        let (sx, sw) = (self.shape_of(x)?, self.shape_of(w)?);
        let ([n, c, l], [o, cg, k]) = (three(&sx)?, three(&sw)?);
        let x4 = self.reshape(x, &[n, c, 1, l])?;
        let w4 = self.reshape(w, &[o, cg, 1, k])?;
        let y = self.conv2d(x4, w4, p.as_2d())?;
        let lo = self.shape(y.0).dims()[3];
        self.reshape_own(y, &[n, o, lo])
    }

    /// Transposed 1-D convolution (PyTorch's `conv_transpose1d`, the
    /// adjoint of [`conv1d`](Self::conv1d)) of `x` (`[n, in, l]`) with
    /// kernels `w` (`[in, out, k]`); `extra` (below the stride) lengthens
    /// the output. Groups must be 1.
    pub fn conv_transpose1d(&mut self, x: Var, w: Var, p: Conv1d, extra: usize) -> Result<Var> {
        let (sx, sw) = (self.shape_of(x)?, self.shape_of(w)?);
        let ([n, c, l], [ci, o, k]) = (three(&sx)?, three(&sw)?);
        let x4 = self.reshape(x, &[n, c, 1, l])?;
        let w4 = self.reshape(w, &[ci, o, 1, k])?;
        let y = self.conv_transpose2d(x4, w4, p.as_2d(), (0, extra))?;
        let lo = self.shape(y.0).dims()[3];
        self.reshape_own(y, &[n, o, lo])
    }

    /// 3-D convolution (cross-correlation, PyTorch's `conv3d`) of `x`
    /// (`[n, c, d, h, w]`) with kernels `w` (`[out, c / groups, kd, kh,
    /// kw]`).
    pub fn conv3d(&mut self, x: Var, w: Var, p: Conv3d) -> Result<Var> {
        let [n, c, d, h, wd] = ncdhw(&self.shape_of(x)?)?;
        let [o, cw, kd, kh, kw] = ncdhw(&self.shape_of(w)?)?;
        let gr = p.groups;
        if gr == 0 || c % gr != 0 || o % gr != 0 {
            return Err(bad("groups must divide the input and output channels"));
        }
        let cg = c / gr;
        if cw != cg {
            return Err(mismatch(cg, cw));
        }
        let og = o / gr;
        let g = Geom3::new(cg, (d, h, wd), (kd, kh, kw), p)?;
        let (ckk, outs, gv) = (cg * g.taps(), g.outs(), cg * g.vol());
        let so = Shape::new(&[n, o, g.o.0, g.o.1, g.o.2])?;
        let mut out = self.take_dirty(so.numel())?;
        let ng = self.nodes[x.0].needs_grad || self.nodes[w.0].needs_grad;
        let cv = g.slide([n, gr, og]);
        if T::slide(Pass::Forward, &cv, self.data(x.0), self.data(w.0), &mut out) {
            return Ok(self.push(so, out, Op::Conv3d(x.0, w.0, p), ng));
        }
        let mut cols = self.take_dirty(ckk * outs)?;
        let (xd, wdat) = (self.data(x.0), self.data(w.0));
        for b in 0..n {
            for gi in 0..gr {
                let xi = (b * gr + gi) * gv;
                vol2col(&xd[xi..xi + gv], &g, &mut cols);
                let oi = (b * o + gi * og) * outs;
                crate::tensor::kernels::gemm(
                    &wdat[gi * og * ckk..(gi + 1) * og * ckk],
                    &cols,
                    &mut out[oi..oi + og * outs],
                    ckk,
                    outs,
                    false,
                );
            }
        }
        self.give(cols);
        Ok(self.push(so, out, Op::Conv3d(x.0, w.0, p), ng))
    }

    pub(super) fn back_conv3d(&mut self, x: usize, w: usize, p: Conv3d, dy: &[T]) -> Result<()> {
        use crate::tensor::kernels as k;
        let [n, c, d, h, wd] = ncdhw(&self.shape(x))?;
        let [o, cg, kd, kh, kw] = ncdhw(&self.shape(w))?;
        let gr = p.groups.max(1);
        let og = o / gr;
        let g = Geom3::new(cg, (d, h, wd), (kd, kh, kw), p)?;
        let (ckk, outs, gv) = (cg * g.taps(), g.outs(), cg * g.vol());
        if T::FAST && self.back_slide(&g.slide([n, gr, og]), x, w, dy, false)? {
            return Ok(());
        }
        let mut cols = self.take_dirty(ckk * outs)?;
        let mut gw = if self.ng(w) {
            Some(self.take(o * ckk)?)
        } else {
            None
        };
        let mut gx = if self.ng(x) {
            Some(self.take(n * c * g.vol())?)
        } else {
            None
        };
        let mut cols_t = if gw.is_some() {
            self.take_dirty(ckk * outs)?
        } else {
            Vec::new()
        };
        let mut w_t = if gx.is_some() {
            self.take_dirty(o * ckk)?
        } else {
            Vec::new()
        };
        if gx.is_some() {
            let wv = self.nodes[w].value.data();
            for gi in 0..gr {
                let r = gi * og * ckk..(gi + 1) * og * ckk;
                k::transpose(&wv[r.clone()], og, ckk, &mut w_t[r]);
            }
        }
        for b in 0..n {
            for gi in 0..gr {
                let dyb = &dy[(b * o + gi * og) * outs..(b * o + (gi + 1) * og) * outs];
                let xi = (b * gr + gi) * gv;
                let wr = gi * og * ckk..(gi + 1) * og * ckk;
                if let Some(gw) = &mut gw {
                    vol2col(&self.nodes[x].value.data()[xi..xi + gv], &g, &mut cols);
                    k::transpose(&cols, ckk, outs, &mut cols_t);
                    k::gemm(dyb, &cols_t, &mut gw[wr.clone()], outs, ckk, true);
                }
                if let Some(gx) = &mut gx {
                    k::gemm(&w_t[wr], dyb, &mut cols, og, outs, false);
                    col2vol(&cols, &g, &mut gx[xi..xi + gv]);
                }
            }
        }
        self.give(cols);
        self.give(cols_t);
        self.give(w_t);
        if let Some(gw) = gw {
            self.acc(w, gw);
        }
        if let Some(gx) = gx {
            self.acc(x, gx);
        }
        Ok(())
    }
}

fn three(s: &Shape) -> Result<[usize; 3]> {
    match *s.dims() {
        [a, b, c] => Ok([a, b, c]),
        _ => Err(bad("expected a 3-D (batch, channels, length) tensor")),
    }
}
