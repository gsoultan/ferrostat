//! A CenterNet-style object detector (Zhou et al. 2019, "objects as
//! points"): on a grid four times smaller than the picture it scores, per
//! class, how likely each cell holds an object's centre, and predicts the
//! object's width and height and where in the cell its centre lies.

use super::{BBox, ConvBn, Detection, ResNet};
use crate::error::{Result, StatError};
use crate::nn::{Activation, BatchNorm, Conv2dLayer, ConvTranspose2dLayer, Module};
use crate::random::Rng;
use crate::tensor::{Conv2d as ConvSpec, Float, Tape, Tensor, Var};

/// How many times smaller than the picture a [`Detector`]'s grid is.
pub const DETECTOR_STRIDE: usize = 4;

/// The feature extractor under a [`Detector`].
pub trait Backbone<T: Float>: Module<T> {
    /// Feature-map channels.
    fn channels(&self) -> usize;
    /// How many times smaller than the picture the feature map is.
    fn stride(&self) -> usize;
}

/// Four convolutions down to a quarter of the size: a backbone that trains
/// in seconds, for small pictures and few classes.
#[derive(Debug, Clone)]
pub struct TinyBackbone {
    layers: [ConvBn; 4],
    width: usize,
}

impl TinyBackbone {
    /// From `inp` channels to `2 · width`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        width: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let r = Some(Activation::Relu);
        Ok(Self {
            layers: [
                ConvBn::new(tape, inp, width, 3, 2, 1, r, rng)?,
                ConvBn::new(tape, width, width, 3, 1, 1, r, rng)?,
                ConvBn::new(tape, width, 2 * width, 3, 2, 1, r, rng)?,
                ConvBn::new(tape, 2 * width, 2 * width, 3, 1, 1, r, rng)?,
            ],
            width: 2 * width,
        })
    }
}

impl<T: Float> Module<T> for TinyBackbone {
    fn forward(&mut self, tape: &mut Tape<T>, mut x: Var) -> Result<Var> {
        for l in &mut self.layers {
            x = l.forward(tape, x)?;
        }
        Ok(x)
    }
    fn params(&self) -> Vec<Var> {
        self.layers
            .iter()
            .flat_map(<ConvBn as Module<T>>::params)
            .collect()
    }
    fn set_training(&mut self, on: bool) {
        for l in &mut self.layers {
            <ConvBn as Module<T>>::set_training(l, on);
        }
    }
}

impl<T: Float> Backbone<T> for TinyBackbone {
    fn channels(&self) -> usize {
        self.width
    }
    fn stride(&self) -> usize {
        4
    }
}

/// [`ResNet`] as a backbone yields its feature map, not its logits.
#[derive(Debug, Clone)]
pub struct ResNetMaps(pub ResNet);

impl<T: Float> Module<T> for ResNetMaps {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.0.feature_map(tape, x)
    }
    fn params(&self) -> Vec<Var> {
        self.0.body_params::<T>()
    }
    fn set_training(&mut self, on: bool) {
        self.0.body_training::<T>(on);
    }
}

impl<T: Float> Backbone<T> for ResNetMaps {
    fn channels(&self) -> usize {
        self.0.width
    }
    fn stride(&self) -> usize {
        self.0.stride()
    }
}

#[derive(Debug, Clone)]
struct Up {
    conv: ConvTranspose2dLayer,
    bn: BatchNorm,
}

#[derive(Debug, Clone)]
struct DetHead {
    a: Conv2dLayer,
    b: Conv2dLayer,
}

impl DetHead {
    fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        mid: usize,
        out: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            a: Conv2dLayer::with_spec(tape, inp, mid, (3, 3), ConvSpec::new(1, 1), true, rng)?,
            b: Conv2dLayer::new(tape, mid, out, 1, rng)?,
        })
    }
    fn forward<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = self.a.forward(tape, x)?;
        let y = tape.relu(y)?;
        self.b.forward(tape, y)
    }
    fn params<T: Float>(&self) -> Vec<Var> {
        let mut p = <Conv2dLayer as Module<T>>::params(&self.a);
        p.extend(<Conv2dLayer as Module<T>>::params(&self.b));
        p
    }
}

/// What a [`Detector`] should output for a batch, on its grid.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectionTargets<T: Float> {
    /// `[n, classes, h, w]`: 1 at each centre, a Gaussian around it.
    pub heat: Tensor<T>,
    /// `[n, 2, h, w]`: width and height in cells at each centre.
    pub size: Tensor<T>,
    /// `[n, 2, h, w]`: where in its cell each centre lies.
    pub offset: Tensor<T>,
    /// `[n, 1, h, w]`: 1 at each centre.
    pub mask: Tensor<T>,
    /// How many objects.
    pub objects: usize,
}

/// A CenterNet-style detector on a [`Backbone`]; its output is `[n,
/// classes + 4, h/4, w/4]`: centre logits, sizes, offsets.
pub struct Detector<T: Float, B: Backbone<T>> {
    /// The feature extractor.
    pub backbone: B,
    up: Vec<Up>,
    heat: DetHead,
    size: DetHead,
    offset: DetHead,
    classes: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T: Float, B: Backbone<T>> std::fmt::Debug for Detector<T, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Detector({} classes)", self.classes)
    }
}

impl<T: Float, B: Backbone<T>> Detector<T, B> {
    /// A detector of `classes` classes on `backbone`, whose stride must be
    /// 4 times a power of 2: coarser feature maps are grown to the grid
    /// by transposed convolutions, as CenterNet's ResNet does.
    pub fn new(tape: &mut Tape<T>, classes: usize, backbone: B, rng: &mut Rng) -> Result<Self> {
        let s = backbone.stride();
        if classes == 0
            || s < DETECTOR_STRIDE
            || s % DETECTOR_STRIDE != 0
            || !(s / DETECTOR_STRIDE).is_power_of_two()
        {
            return Err(StatError::InvalidParameter(
                "backbone stride must be 4 times a power of 2",
            ));
        }
        let mut c = backbone.channels();
        let ups = (s / DETECTOR_STRIDE).trailing_zeros() as usize;
        let widths = [256usize, 128, 64];
        let mut up = Vec::new();
        for i in 0..ups {
            let wi = (widths.len() + i).saturating_sub(ups).min(widths.len() - 1);
            let out = widths[wi].min((c / 2).max(16));
            let mut conv = ConvTranspose2dLayer::new(tape, c, out, 4, 2, rng)?;
            conv.spec = ConvSpec::new(2, 1);
            if let Some(b) = conv.bias.take() {
                tape.set_trainable(b, false)?;
                tape.param_mut(b)?.0.iter_mut().for_each(|v| *v = T::ZERO);
            }
            up.push(Up {
                conv,
                bn: BatchNorm::new_2d(tape, out)?,
            });
            c = out;
        }
        let mid = c.clamp(16, 64);
        let heat = DetHead::new(tape, c, mid, classes, rng)?;
        // Every centre score starts near 0.1, as CenterNet's do.
        if let Some(b) = heat.b.bias {
            tape.param_mut(b)?
                .0
                .iter_mut()
                .for_each(|v| *v = T::from_f64(-2.19));
        }
        Ok(Self {
            backbone,
            up,
            heat,
            size: DetHead::new(tape, c, mid, 2, rng)?,
            offset: DetHead::new(tape, c, mid, 2, rng)?,
            classes,
            _t: std::marker::PhantomData,
        })
    }

    /// The number of classes.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The targets for pictures of `h × w` pixels whose true boxes are
    /// `truth[i]` for picture `i`. Boxes of class `classes` or more are an
    /// error; empty boxes and centres off the picture are skipped.
    pub fn targets(
        &self,
        truth: &[Vec<Detection>],
        h: usize,
        w: usize,
    ) -> Result<DetectionTargets<T>> {
        let (gh, gw) = (h / DETECTOR_STRIDE, w / DETECTOR_STRIDE);
        let (n, k) = (truth.len(), self.classes);
        let plane = gh * gw;
        let mut heat = Tensor::<T>::zeros(&[n, k, gh, gw])?;
        let mut size = Tensor::<T>::zeros(&[n, 2, gh, gw])?;
        let mut offset = Tensor::<T>::zeros(&[n, 2, gh, gw])?;
        let mut mask = Tensor::<T>::zeros(&[n, 1, gh, gw])?;
        let mut objects = 0;
        let st = DETECTOR_STRIDE as f64;
        for (i, boxes) in truth.iter().enumerate() {
            for b in boxes {
                if b.class >= k {
                    return Err(StatError::InvalidParameter("box class out of range"));
                }
                let (bw, bh) = ((b.bbox.x2 - b.bbox.x1) / st, (b.bbox.y2 - b.bbox.y1) / st);
                if !(bw > 0.0 && bh > 0.0) {
                    continue;
                }
                let (cx, cy) = (
                    (b.bbox.x1 + b.bbox.x2) / 2.0 / st,
                    (b.bbox.y1 + b.bbox.y2) / 2.0 / st,
                );
                if !(cx >= 0.0 && cy >= 0.0) || cx >= gw as f64 || cy >= gh as f64 {
                    continue;
                }
                let (x, y) = (cx as usize, cy as usize);
                let r = radius(bh, bw, 0.7).max(0.0) as usize;
                let sigma = (2 * r + 1) as f64 / 6.0;
                let hm =
                    &mut heat.data_mut()[(i * k + b.class) * plane..(i * k + b.class + 1) * plane];
                for yy in y.saturating_sub(r)..=(y + r).min(gh - 1) {
                    for xx in x.saturating_sub(r)..=(x + r).min(gw - 1) {
                        let (dx, dy) = (xx as f64 - x as f64, yy as f64 - y as f64);
                        let g = if xx == x && yy == y {
                            1.0
                        } else {
                            (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
                        };
                        let cell = &mut hm[yy * gw + xx];
                        *cell = cell.max(T::from_f64(g));
                    }
                }
                let at = y * gw + x;
                let sd = size.data_mut();
                sd[2 * i * plane + at] = T::from_f64(bw);
                sd[(2 * i + 1) * plane + at] = T::from_f64(bh);
                let od = offset.data_mut();
                od[2 * i * plane + at] = T::from_f64(cx - x as f64);
                od[(2 * i + 1) * plane + at] = T::from_f64(cy - y as f64);
                let m = &mut mask.data_mut()[i * plane + at];
                if *m == T::ZERO {
                    objects += 1;
                }
                *m = T::ONE;
            }
        }
        Ok(DetectionTargets {
            heat,
            size,
            offset,
            mask,
            objects,
        })
    }

    /// CenterNet's loss of `out` (from `forward`) against `t`: the
    /// penalty-reduced focal loss of the centre scores, plus a tenth of
    /// the L1 error of the sizes and the L1 error of the offsets at the
    /// centres, each divided by the number of objects.
    pub fn loss(&self, tape: &mut Tape<T>, out: Var, t: &DetectionTargets<T>) -> Result<Var> {
        let k = self.classes;
        let s = tape.value(out)?.shape();
        let hd = t.heat.dims();
        match (s.dims(), hd) {
            (&[n, c, h, w], &[hn, _, hh, hw]) if c == k + 4 && n == hn && h == hh && w == hw => {}
            _ => {
                return Err(StatError::InvalidParameter(
                    "detector output does not match the targets",
                ))
            }
        }
        let things = T::from_f64(t.objects.max(1) as f64);
        let logit = tape.narrow(out, 1, 0, k)?;
        let p = tape.sigmoid(logit)?;
        // ln p = −softplus(−x), ln(1 − p) = −softplus(x).
        let nl = tape.neg(logit)?;
        let logp = tape.softplus(nl)?;
        let log1m = tape.softplus(logit)?;
        let heat = t.heat.data();
        let dims = t.heat.dims();
        let pos = tape.input_fn(dims, |i| if heat[i] == T::ONE { T::ONE } else { T::ZERO })?;
        let far = tape.input_fn(dims, |i| {
            if heat[i] == T::ONE {
                T::ZERO
            } else {
                let f = T::ONE - heat[i];
                (f * f) * (f * f)
            }
        })?;
        let q = tape.neg(p)?;
        let q = tape.shift(q, T::ONE)?;
        let q2 = tape.square(q)?;
        let a = tape.mul(logp, q2)?;
        let a = tape.mul(a, pos)?;
        let p2 = tape.square(p)?;
        let b = tape.mul(log1m, p2)?;
        let b = tape.mul(b, far)?;
        let focal = tape.add(a, b)?;
        let focal = tape.sum_all(focal)?;
        let heat_loss = tape.scale(focal, T::ONE / things)?;
        let mask = tape.input(&t.mask)?;
        let mut l1 = |lo: usize, want: &Tensor<T>| -> Result<Var> {
            let pr = tape.narrow(out, 1, lo, 2)?;
            let wv = tape.input(want)?;
            let d = tape.sub(pr, wv)?;
            let d = tape.abs(d)?;
            let d = tape.mul(d, mask)?;
            let s = tape.sum_all(d)?;
            tape.scale(s, T::ONE / things)
        };
        let size = l1(k, &t.size)?;
        let off = l1(k + 2, &t.offset)?;
        let size = tape.scale(size, T::from_f64(0.1))?;
        let l = tape.add(heat_loss, size)?;
        tape.add(l, off)
    }

    /// The objects found in each picture of `out` (from `forward`): peaks
    /// of the centre scores (no higher score in their 3×3 neighbourhood),
    /// up to `top` per picture scoring at least `threshold`, best first,
    /// with boxes in pixels.
    pub fn detect(
        &self,
        out: &Tensor<T>,
        threshold: f64,
        top: usize,
    ) -> Result<Vec<Vec<Detection>>> {
        let k = self.classes;
        let (n, gh, gw) = match *out.dims() {
            [n, c, h, w] if c == k + 4 => (n, h, w),
            _ => {
                return Err(StatError::InvalidParameter(
                    "detector output must be [n, classes + 4, h, w]",
                ))
            }
        };
        let plane = gh * gw;
        let d = out.data();
        let sig = |v: T| 1.0 / (1.0 + (-v.to_f64()).exp());
        let mut res = Vec::with_capacity(n);
        let mut peaks: Vec<(f64, usize)> = Vec::new();
        let st = DETECTOR_STRIDE as f64;
        for i in 0..n {
            peaks.clear();
            for c in 0..k {
                let base = (i * (k + 4) + c) * plane;
                let hm = &d[base..base + plane];
                for y in 0..gh {
                    for x in 0..gw {
                        let v = hm[y * gw + x];
                        let mut is_peak = true;
                        'n: for yy in y.saturating_sub(1)..=(y + 1).min(gh - 1) {
                            for xx in x.saturating_sub(1)..=(x + 1).min(gw - 1) {
                                if hm[yy * gw + xx] > v {
                                    is_peak = false;
                                    break 'n;
                                }
                            }
                        }
                        let score = sig(v);
                        if is_peak && score >= threshold {
                            peaks.push((score, c * plane + y * gw + x));
                        }
                    }
                }
            }
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            peaks.truncate(top);
            let rest = |ch: usize, cell: usize| d[(i * (k + 4) + k + ch) * plane + cell].to_f64();
            res.push(
                peaks
                    .iter()
                    .map(|&(score, at)| {
                        let (c, cell) = (at / plane, at % plane);
                        let (y, x) = (cell / gw, cell % gw);
                        let (w, h) = (rest(0, cell).max(0.0), rest(1, cell).max(0.0));
                        let (cx, cy) = (x as f64 + rest(2, cell), y as f64 + rest(3, cell));
                        Detection {
                            bbox: BBox::new(
                                (cx - w / 2.0) * st,
                                (cy - h / 2.0) * st,
                                (cx + w / 2.0) * st,
                                (cy + h / 2.0) * st,
                            ),
                            class: c,
                            score,
                        }
                    })
                    .collect(),
            );
        }
        Ok(res)
    }
}

impl<T: Float, B: Backbone<T>> Module<T> for Detector<T, B> {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let s = self.backbone.stride();
        match *tape.value(x)?.dims() {
            [_, _, h, w] if h % s == 0 && w % s == 0 && h > 0 && w > 0 => {}
            _ => {
                return Err(StatError::InvalidParameter(
                    "detector input must be [n, c, h, w], h and w multiples of the stride",
                ))
            }
        }
        let mut f = self.backbone.forward(tape, x)?;
        for u in &mut self.up {
            f = u.conv.forward(tape, f)?;
            f = u.bn.forward(tape, f)?;
            f = tape.relu(f)?;
        }
        let h = self.heat.forward(tape, f)?;
        let s = self.size.forward(tape, f)?;
        let o = self.offset.forward(tape, f)?;
        tape.cat(&[h, s, o], 1)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = self.backbone.params();
        for u in &self.up {
            p.extend(<ConvTranspose2dLayer as Module<T>>::params(&u.conv));
            p.extend(<BatchNorm as Module<T>>::params(&u.bn));
        }
        for h in [&self.heat, &self.size, &self.offset] {
            p.extend(h.params::<T>());
        }
        p
    }
    fn set_training(&mut self, on: bool) {
        self.backbone.set_training(on);
        for u in &mut self.up {
            <BatchNorm as Module<T>>::set_training(&mut u.bn, on);
        }
    }
}

/// CenterNet's Gaussian radius: how far a corner may move with the box
/// still overlapping the true one by `min`.
fn radius(h: f64, w: f64, min: f64) -> f64 {
    let (b1, c1) = (h + w, w * h * (1.0 - min) / (1.0 + min));
    let r1 = (b1 + (b1 * b1 - 4.0 * c1).sqrt()) / 2.0;
    let (b2, c2) = (2.0 * (h + w), 4.0 * (1.0 - min) * w * h);
    let r2 = (b2 + (b2 * b2 - 16.0 * c2).sqrt()) / 2.0;
    let (a3, b3, c3) = (4.0 * min, -2.0 * min * (h + w), (min - 1.0) * w * h);
    let r3 = (b3 + (b3 * b3 - 4.0 * a3 * c3).sqrt()) / 2.0;
    r1.min(r2).min(r3)
}
