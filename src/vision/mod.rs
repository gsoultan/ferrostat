//! Computer vision on the [`nn`](crate::nn) layers (mimir's `vision`):
//! ResNet-18/34/50, MobileNetV2, the Vision Transformer and U-Net, with
//! torchvision's shapes and parameter counts; boxes, IoU, non-maximum
//! suppression, GIoU loss and mean average precision; a CenterNet-style
//! object detector; mean IoU for segmentation; and, read from files, CLIP and
//! a vision-language model that answers questions about pictures.
//!
//! Pictures are `[n, channels, height, width]` tensors. Every model is a
//! [`Module`] whose output is `[n, classes]` logits, and a [`Model`] whose
//! [`features`](Model::features) give `[n, width]` vectors for transfer
//! learning.

pub mod boxes;
mod clip;
pub mod detect;
mod image;
mod vlm;

pub use boxes::{average_precision, giou_loss, iou, mean_iou, nms, BBox, Detection};
pub use clip::{Clip, ClipConfig, Tower};
pub use detect::{Backbone, DetectionTargets, Detector, ResNetMaps, TinyBackbone, DETECTOR_STRIDE};
pub use image::{Image, Resizer};
pub use vlm::{
    field_examples, field_question, Example, Lesson, TextCodec, Vlm, VlmConfig, VlmTraining,
};

use crate::error::{Result, StatError};
use crate::nn::{
    Activation, BatchNorm, Conv2dLayer, ConvTranspose2dLayer, Dropout, LayerNorm, Linear, Module,
    TransformerBlock,
};
use crate::random::Rng;
use crate::tensor::{Conv2d as ConvSpec, Float, Pool2d, Tape, Tensor, Var};

/// Settings shared by the vision models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionOptions {
    /// Channels of each picture (3).
    pub channels: usize,
    /// For pictures of 32 to 64 pixels a side: a lighter stem that keeps
    /// more resolution.
    pub small: bool,
    /// Multiplier of every layer's channels (1).
    pub width: f64,
    /// Dropout before the head (0; MobileNetV2 uses 0.2).
    pub dropout: f64,
}

impl Default for VisionOptions {
    fn default() -> Self {
        Self {
            channels: 3,
            small: false,
            width: 1.0,
            dropout: 0.0,
        }
    }
}

impl VisionOptions {
    /// Sets the picture channels.
    pub fn channels(mut self, n: usize) -> Self {
        self.channels = n;
        self
    }
    /// For small pictures.
    pub fn small(mut self) -> Self {
        self.small = true;
        self
    }
    /// Scales the channels.
    pub fn width(mut self, w: f64) -> Self {
        self.width = w;
        self
    }
    /// Sets dropout before the head.
    pub fn dropout(mut self, p: f64) -> Self {
        self.dropout = p;
        self
    }
    fn check(&self) -> Result<()> {
        if self.channels == 0 || !(self.width > 0.0 && self.width.is_finite()) {
            return Err(StatError::InvalidParameter(
                "channels must be >= 1 and width positive",
            ));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(StatError::InvalidParameter("dropout must be in [0, 1)"));
        }
        Ok(())
    }
}

/// An image classifier whose last layer can be replaced.
pub trait Model<T: Float>: Module<T> {
    /// `[n, c, h, w]` pictures to `[n, width]` vectors.
    fn features(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var>;
    /// The size of [`features`](Self::features)' vectors.
    fn width(&self) -> usize;
    /// Replaces the head with a new one for `classes` classes (transfer
    /// learning). Call it on a tape holding only parameters (right after
    /// [`Tape::reset`]); the old head's parameters stay on the tape but
    /// are frozen.
    fn set_head(&mut self, tape: &mut Tape<T>, classes: usize, rng: &mut Rng) -> Result<()>;
    /// The head's parameters, for training only it.
    fn head_params(&self) -> Vec<Var>;
}

/// Dropout (optional) and a linear layer.
#[derive(Debug, Clone)]
pub(crate) struct Head {
    drop: Option<Dropout>,
    pub(crate) linear: Linear,
}

impl Head {
    pub(crate) fn new<T: Float>(
        tape: &mut Tape<T>,
        width: usize,
        classes: usize,
        drop: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        let d = if drop > 0.0 {
            Some(Dropout::new(drop, rng.next_u64())?)
        } else {
            None
        };
        Ok(Self {
            drop: d,
            linear: Linear::new(tape, width, classes, rng)?,
        })
    }

    pub(crate) fn forward<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let x = match &mut self.drop {
            Some(d) => d.forward(tape, x)?,
            None => x,
        };
        self.linear.forward(tape, x)
    }

    pub(crate) fn params<T: Float>(&self) -> Vec<Var> {
        <Linear as Module<T>>::params(&self.linear)
    }

    pub(crate) fn set_training<T: Float>(&mut self, on: bool) {
        if let Some(d) = &mut self.drop {
            <Dropout as Module<T>>::set_training(d, on);
        }
    }

    fn replace<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        width: usize,
        classes: usize,
        rng: &mut Rng,
    ) -> Result<()> {
        let old = self.params::<T>();
        let new = Linear::new(tape, width, classes, rng)?;
        for v in old {
            tape.set_trainable(v, false)?;
        }
        self.linear = new;
        Ok(())
    }
}

/// A convolution without bias, batch normalization and an activation.
#[derive(Debug, Clone)]
pub(crate) struct ConvBn {
    pub(crate) conv: Conv2dLayer,
    pub(crate) bn: BatchNorm,
    act: Option<Activation>,
}

impl ConvBn {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        out: usize,
        k: usize,
        stride: usize,
        groups: usize,
        act: Option<Activation>,
        rng: &mut Rng,
    ) -> Result<Self> {
        let spec = ConvSpec::new(stride, (k - 1) / 2).groups(groups);
        Ok(Self {
            conv: Conv2dLayer::with_spec(tape, inp, out, (k, k), spec, false, rng)?,
            bn: BatchNorm::new_2d(tape, out)?,
            act,
        })
    }
}

impl<T: Float> Module<T> for ConvBn {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = self.conv.forward(tape, x)?;
        let y = self.bn.forward(tape, y)?;
        match &mut self.act {
            Some(a) => a.forward_own(tape, y),
            None => Ok(y),
        }
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <Conv2dLayer as Module<T>>::params(&self.conv);
        p.extend(<BatchNorm as Module<T>>::params(&self.bn));
        p
    }
    fn set_training(&mut self, on: bool) {
        <BatchNorm as Module<T>>::set_training(&mut self.bn, on);
    }
}

// Both variants hold several layers; boxing would only add a hop.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum Block {
    Basic {
        a: ConvBn,
        b: ConvBn,
        down: Option<ConvBn>,
    },
    Bottleneck {
        a: ConvBn,
        b: ConvBn,
        c: ConvBn,
        down: Option<ConvBn>,
    },
}

impl Block {
    fn convs(&mut self) -> Vec<&mut ConvBn> {
        match self {
            Block::Basic { a, b, down } => [Some(a), Some(b), down.as_mut()]
                .into_iter()
                .flatten()
                .collect(),
            Block::Bottleneck { a, b, c, down } => [Some(a), Some(b), Some(c), down.as_mut()]
                .into_iter()
                .flatten()
                .collect(),
        }
    }

    fn convs_ref(&self) -> Vec<&ConvBn> {
        match self {
            Block::Basic { a, b, down } => [Some(a), Some(b), down.as_ref()]
                .into_iter()
                .flatten()
                .collect(),
            Block::Bottleneck { a, b, c, down } => [Some(a), Some(b), Some(c), down.as_ref()]
                .into_iter()
                .flatten()
                .collect(),
        }
    }

    fn forward<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let (y, down) = match self {
            Block::Basic { a, b, down } => {
                let y = a.forward(tape, x)?;
                (b.forward(tape, y)?, down)
            }
            Block::Bottleneck { a, b, c, down } => {
                let y = a.forward(tape, x)?;
                let y = b.forward(tape, y)?;
                (c.forward(tape, y)?, down)
            }
        };
        let short = match down {
            Some(d) => d.forward(tape, x)?,
            None => x,
        };
        let s = tape.add_own(y, short)?;
        tape.relu_own(s)
    }
}

/// A residual network (He et al. 2016), torchvision's layout with the
/// stride on the 3×3 convolution (v1.5).
#[derive(Debug, Clone)]
pub struct ResNet {
    stem: ConvBn,
    pool: bool,
    stages: Vec<Vec<Block>>,
    head: Head,
    width: usize,
}

fn scaled(n: usize, w: f64) -> usize {
    ((n as f64 * w) as usize).max(8)
}

impl ResNet {
    fn build<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        blocks: [usize; 4],
        deep: bool,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        o.check()?;
        if classes == 0 {
            return Err(StatError::InvalidParameter("classes must be at least 1"));
        }
        let relu = Some(Activation::Relu);
        let stem_w = scaled(64, o.width);
        let stem = if o.small {
            ConvBn::new(tape, o.channels, stem_w, 3, 1, 1, relu, rng)?
        } else {
            ConvBn::new(tape, o.channels, stem_w, 7, 2, 1, relu, rng)?
        };
        let mut inp = stem_w;
        let mut stages = Vec::new();
        for (i, &n) in blocks.iter().enumerate() {
            let mid = scaled(64 << i, o.width);
            let out = if deep { mid * 4 } else { mid };
            let mut stage = Vec::new();
            for j in 0..n {
                let stride = if j == 0 && i > 0 { 2 } else { 1 };
                let down = if stride != 1 || inp != out {
                    Some(ConvBn::new(tape, inp, out, 1, stride, 1, None, rng)?)
                } else {
                    None
                };
                stage.push(if deep {
                    Block::Bottleneck {
                        a: ConvBn::new(tape, inp, mid, 1, 1, 1, relu, rng)?,
                        b: ConvBn::new(tape, mid, mid, 3, stride, 1, relu, rng)?,
                        c: ConvBn::new(tape, mid, out, 1, 1, 1, None, rng)?,
                        down,
                    }
                } else {
                    Block::Basic {
                        a: ConvBn::new(tape, inp, out, 3, stride, 1, relu, rng)?,
                        b: ConvBn::new(tape, out, out, 3, 1, 1, None, rng)?,
                        down,
                    }
                });
                inp = out;
            }
            stages.push(stage);
        }
        Ok(Self {
            stem,
            pool: !o.small,
            stages,
            head: Head::new(tape, inp, classes, o.dropout, rng)?,
            width: inp,
        })
    }

    /// ResNet-18: 11.7 million parameters for 1000 classes.
    pub fn resnet18<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::build(tape, classes, [2, 2, 2, 2], false, o, rng)
    }

    /// ResNet-34: 21.8 million parameters.
    pub fn resnet34<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::build(tape, classes, [3, 4, 6, 3], false, o, rng)
    }

    /// ResNet-50, of bottleneck blocks: 25.6 million parameters.
    pub fn resnet50<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::build(tape, classes, [3, 4, 6, 3], true, o, rng)
    }

    /// The last feature map (`[n, width, h/32, w/32]`, or `/8` when
    /// small), before the average and head.
    pub fn feature_map<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let mut x = self.stem.forward(tape, x)?;
        if self.pool {
            x = tape.max_pool2d(
                x,
                Pool2d {
                    kernel: (3, 3),
                    stride: (2, 2),
                    padding: (1, 1),
                },
            )?;
        }
        for stage in &mut self.stages {
            for b in stage {
                x = b.forward(tape, x)?;
            }
        }
        Ok(x)
    }

    /// This network's feature maps as a [`Detector`] backbone.
    pub fn into_backbone(self) -> detect::ResNetMaps {
        detect::ResNetMaps(self)
    }

    /// How many times smaller than the picture the feature map is.
    pub fn stride(&self) -> usize {
        if self.pool {
            32
        } else {
            8
        }
    }

    fn body_params<T: Float>(&self) -> Vec<Var> {
        let mut p = <ConvBn as Module<T>>::params(&self.stem);
        for stage in &self.stages {
            for b in stage {
                for c in b.convs_ref() {
                    p.extend(<ConvBn as Module<T>>::params(c));
                }
            }
        }
        p
    }

    fn body_training<T: Float>(&mut self, on: bool) {
        <ConvBn as Module<T>>::set_training(&mut self.stem, on);
        for stage in &mut self.stages {
            for b in stage {
                for c in b.convs() {
                    <ConvBn as Module<T>>::set_training(c, on);
                }
            }
        }
    }
}

/// The global average over `[n, c, h, w]`: `[n, c]`.
fn global_avg<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    Activation::GlobalAvgPool.forward(tape, x)
}

impl<T: Float> Module<T> for ResNet {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let f = self.features(tape, x)?;
        self.head.forward(tape, f)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = self.body_params::<T>();
        p.extend(self.head.params::<T>());
        p
    }
    fn set_training(&mut self, on: bool) {
        self.body_training::<T>(on);
        self.head.set_training::<T>(on);
    }
}

impl<T: Float> Model<T> for ResNet {
    fn features(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let m = self.feature_map(tape, x)?;
        global_avg(tape, m)
    }
    fn width(&self) -> usize {
        self.width
    }
    fn set_head(&mut self, tape: &mut Tape<T>, classes: usize, rng: &mut Rng) -> Result<()> {
        self.head.replace(tape, self.width, classes, rng)
    }
    fn head_params(&self) -> Vec<Var> {
        self.head.params::<T>()
    }
}

/// MobileNet's channel rounding: a multiple of 8 keeping at least 90%.
fn round8(c: usize, w: f64) -> usize {
    let mut v = (((c as f64 * w + 4.0) as usize) / 8 * 8).max(8);
    if (v as f64) < 0.9 * c as f64 * w {
        v += 8;
    }
    v
}

#[derive(Debug, Clone)]
struct Inverted {
    expand: Option<ConvBn>,
    depth: ConvBn,
    project: ConvBn,
    short: bool,
}

/// MobileNetV2 (Sandler et al. 2018): inverted residual blocks of
/// depthwise convolutions, 3.5 million parameters for 1000 classes.
#[derive(Debug, Clone)]
pub struct MobileNetV2 {
    stem: ConvBn,
    blocks: Vec<Inverted>,
    last: ConvBn,
    head: Head,
    width: usize,
}

impl MobileNetV2 {
    /// A MobileNetV2 for `classes` classes (dropout 0.2 before the head
    /// unless set).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        classes: usize,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        o.check()?;
        if classes == 0 {
            return Err(StatError::InvalidParameter("classes must be at least 1"));
        }
        let act = Some(Activation::Relu6);
        let mut inp = round8(32, o.width);
        let stem = ConvBn::new(
            tape,
            o.channels,
            inp,
            3,
            if o.small { 1 } else { 2 },
            1,
            act,
            rng,
        )?;
        let mut blocks = Vec::new();
        for (t, c, n, s) in [
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ] {
            let out = round8(c, o.width);
            let s = if o.small && out == round8(24, o.width) {
                1
            } else {
                s
            };
            for j in 0..n {
                let st = if j == 0 { s } else { 1 };
                let hidden = inp * t;
                let expand = if t != 1 {
                    Some(ConvBn::new(tape, inp, hidden, 1, 1, 1, act, rng)?)
                } else {
                    None
                };
                blocks.push(Inverted {
                    expand,
                    depth: ConvBn::new(tape, hidden, hidden, 3, st, hidden, act, rng)?,
                    project: ConvBn::new(tape, hidden, out, 1, 1, 1, None, rng)?,
                    short: st == 1 && inp == out,
                });
                inp = out;
            }
        }
        let width = round8(1280, o.width.max(1.0));
        let last = ConvBn::new(tape, inp, width, 1, 1, 1, act, rng)?;
        let drop = if o.dropout == 0.0 { 0.2 } else { o.dropout };
        Ok(Self {
            stem,
            blocks,
            last,
            head: Head::new(tape, width, classes, drop, rng)?,
            width,
        })
    }

    fn convs(&self) -> impl Iterator<Item = &ConvBn> {
        std::iter::once(&self.stem)
            .chain(
                self.blocks
                    .iter()
                    .flat_map(|b| b.expand.iter().chain([&b.depth, &b.project])),
            )
            .chain(std::iter::once(&self.last))
    }
}

impl<T: Float> Module<T> for MobileNetV2 {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let f = self.features(tape, x)?;
        self.head.forward(tape, f)
    }
    fn params(&self) -> Vec<Var> {
        let mut p: Vec<Var> = self
            .convs()
            .flat_map(<ConvBn as Module<T>>::params)
            .collect();
        p.extend(self.head.params::<T>());
        p
    }
    fn set_training(&mut self, on: bool) {
        <ConvBn as Module<T>>::set_training(&mut self.stem, on);
        <ConvBn as Module<T>>::set_training(&mut self.last, on);
        for b in &mut self.blocks {
            for c in b.expand.iter_mut().chain([&mut b.depth, &mut b.project]) {
                <ConvBn as Module<T>>::set_training(c, on);
            }
        }
        self.head.set_training::<T>(on);
    }
}

impl<T: Float> Model<T> for MobileNetV2 {
    fn features(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let mut x = self.stem.forward(tape, x)?;
        for b in &mut self.blocks {
            let mut y = x;
            if let Some(e) = &mut b.expand {
                y = e.forward(tape, y)?;
            }
            y = b.depth.forward(tape, y)?;
            y = b.project.forward(tape, y)?;
            x = if b.short { tape.add_own(y, x)? } else { y };
        }
        let x = self.last.forward(tape, x)?;
        global_avg(tape, x)
    }
    fn width(&self) -> usize {
        self.width
    }
    fn set_head(&mut self, tape: &mut Tape<T>, classes: usize, rng: &mut Rng) -> Result<()> {
        self.head.replace(tape, self.width, classes, rng)
    }
    fn head_params(&self) -> Vec<Var> {
        self.head.params::<T>()
    }
}

/// The shape of a Vision Transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VitConfig {
    /// The side of the square pictures.
    pub size: usize,
    /// The side of each patch (divides `size`).
    pub patch: usize,
    /// Each patch's vector.
    pub dim: usize,
    /// Encoder layers.
    pub depth: usize,
    /// Attention heads (divide `dim`).
    pub heads: usize,
    /// Feed-forward width, usually `4 · dim`.
    pub hidden: usize,
}

impl VitConfig {
    /// ViT-B/16: 224-pixel pictures, 16-pixel patches, 86.6 million
    /// parameters.
    pub const B16: Self = Self {
        size: 224,
        patch: 16,
        dim: 768,
        depth: 12,
        heads: 12,
        hidden: 3072,
    };
    /// A ViT small enough to train from scratch: 64-pixel pictures in
    /// 8-pixel patches, 192 wide, 6 layers of 3 heads.
    pub const TINY: Self = Self {
        size: 64,
        patch: 8,
        dim: 192,
        depth: 6,
        heads: 3,
        hidden: 768,
    };
}

/// The Vision Transformer (Dosovitskiy et al. 2021), torchvision's
/// layout: patch convolution, class token, learned positions, pre-norm
/// GELU encoder layers (eps 1e-6), a final norm.
#[derive(Debug, Clone)]
pub struct Vit {
    patch: Conv2dLayer,
    /// The class token, `[1, 1, dim]`.
    pub class_token: Var,
    /// The positions, `[1, 1 + patches, dim]`.
    pub positions: Var,
    layers: Vec<TransformerBlock>,
    norm: LayerNorm,
    head: Head,
    cfg: VitConfig,
}

impl Vit {
    /// A ViT of shape `cfg` for `classes` classes.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        cfg: VitConfig,
        classes: usize,
        o: VisionOptions,
        rng: &mut Rng,
    ) -> Result<Self> {
        o.check()?;
        let v = cfg;
        if v.size == 0
            || v.patch == 0
            || !v.size.is_multiple_of(v.patch)
            || v.heads == 0
            || !v.dim.is_multiple_of(v.heads)
            || v.depth == 0
            || v.hidden == 0
            || classes == 0
        {
            return Err(StatError::InvalidParameter("invalid ViT configuration"));
        }
        let n = (v.size / v.patch) * (v.size / v.patch);
        let patch = Conv2dLayer::with_spec(
            tape,
            o.channels,
            v.dim,
            (v.patch, v.patch),
            ConvSpec::new(v.patch, 0),
            true,
            rng,
        )?;
        let class_token = tape.param(Tensor::zeros(&[1, 1, v.dim])?)?;
        let mut pos = Tensor::randn(&[1, 1 + n, v.dim], rng)?;
        for p in pos.data_mut() {
            *p *= T::from_f64(0.02);
        }
        let positions = tape.param(pos)?;
        let mut layers = Vec::with_capacity(v.depth);
        for _ in 0..v.depth {
            layers.push(
                TransformerBlock::new(tape, v.dim, v.heads, v.hidden, rng)?
                    .norm_first(true)
                    .activation(Activation::Gelu)
                    .eps(1e-6),
            );
        }
        Ok(Self {
            patch,
            class_token,
            positions,
            layers,
            norm: LayerNorm::new(tape, v.dim)?.eps(1e-6),
            head: Head::new(tape, v.dim, classes, o.dropout, rng)?,
            cfg: v,
        })
    }
}

impl<T: Float> Module<T> for Vit {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let f = self.features(tape, x)?;
        self.head.forward(tape, f)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <Conv2dLayer as Module<T>>::params(&self.patch);
        p.push(self.class_token);
        p.push(self.positions);
        for l in &self.layers {
            p.extend(<TransformerBlock as Module<T>>::params(l));
        }
        p.extend(<LayerNorm as Module<T>>::params(&self.norm));
        p.extend(self.head.params::<T>());
        p
    }
    fn set_training(&mut self, on: bool) {
        self.head.set_training::<T>(on);
    }
}

impl<T: Float> Model<T> for Vit {
    fn features(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let s = tape.value(x)?.shape();
        let n = match *s.dims() {
            [n, _, h, w] if h == self.cfg.size && w == self.cfg.size => n,
            _ => {
                return Err(StatError::InvalidParameter(
                    "ViT input must be [n, c, size, size]",
                ))
            }
        };
        let d = self.cfg.dim;
        let np = (self.cfg.size / self.cfg.patch).pow(2);
        let p = self.patch.forward(tape, x)?;
        let p = tape.reshape(p, &[n, d, np])?;
        let p = tape.transpose(p, 1, 2)?;
        let cls = tape.expand(self.class_token, &[n, 1, d])?;
        let z = tape.cat(&[cls, p], 1)?;
        let mut z = tape.add(z, self.positions)?;
        for l in &mut self.layers {
            z = l.forward(tape, z)?;
        }
        let z = self.norm.forward(tape, z)?;
        let c = tape.narrow(z, 1, 0, 1)?;
        tape.reshape(c, &[n, d])
    }
    fn width(&self) -> usize {
        self.cfg.dim
    }
    fn set_head(&mut self, tape: &mut Tape<T>, classes: usize, rng: &mut Rng) -> Result<()> {
        self.head.replace(tape, self.cfg.dim, classes, rng)
    }
    fn head_params(&self) -> Vec<Var> {
        self.head.params::<T>()
    }
}

#[derive(Debug, Clone)]
struct DoubleConv {
    a: ConvBn,
    b: ConvBn,
}

impl DoubleConv {
    fn new<T: Float>(tape: &mut Tape<T>, inp: usize, out: usize, rng: &mut Rng) -> Result<Self> {
        let r = Some(Activation::Relu);
        Ok(Self {
            a: ConvBn::new(tape, inp, out, 3, 1, 1, r, rng)?,
            b: ConvBn::new(tape, out, out, 3, 1, 1, r, rng)?,
        })
    }
    fn forward<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let y = self.a.forward(tape, x)?;
        self.b.forward(tape, y)
    }
}

/// U-Net (Ronneberger et al. 2015) for segmentation: `depth` levels down
/// by max pooling from `base` channels, doubling each level, and back up
/// by transposed convolutions joined to the skips. The output is `[n,
/// classes, h, w]` logits; `h` and `w` must be multiples of `2^depth`.
#[derive(Debug, Clone)]
pub struct UNet {
    down: Vec<DoubleConv>,
    mid: DoubleConv,
    up: Vec<ConvTranspose2dLayer>,
    join: Vec<DoubleConv>,
    out: Conv2dLayer,
    skips: Vec<Var>,
}

impl UNet {
    /// From `inp` channels to `classes` scores per pixel.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        inp: usize,
        classes: usize,
        base: usize,
        depth: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if inp == 0 || classes == 0 || base == 0 || depth == 0 || depth > 8 {
            return Err(StatError::InvalidParameter("invalid U-Net shape"));
        }
        let mut c = inp;
        let mut down = Vec::new();
        for i in 0..depth {
            down.push(DoubleConv::new(tape, c, base << i, rng)?);
            c = base << i;
        }
        let mid = DoubleConv::new(tape, c, 2 * c, rng)?;
        c *= 2;
        let (mut up, mut join) = (Vec::new(), Vec::new());
        for i in (0..depth).rev() {
            let out = base << i;
            up.push(ConvTranspose2dLayer::new(tape, c, out, 2, 2, rng)?);
            join.push(DoubleConv::new(tape, 2 * out, out, rng)?);
            c = out;
        }
        let out = Conv2dLayer::new(tape, c, classes, 1, rng)?;
        Ok(Self {
            down,
            mid,
            up,
            join,
            out,
            skips: Vec::with_capacity(depth),
        })
    }

    fn all_convs(&self) -> impl Iterator<Item = &ConvBn> {
        self.down
            .iter()
            .chain(std::iter::once(&self.mid))
            .chain(&self.join)
            .flat_map(|d| [&d.a, &d.b])
    }
}

impl<T: Float> Module<T> for UNet {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let f = 1usize << self.down.len();
        match *tape.value(x)?.dims() {
            [_, _, h, w] if h % f == 0 && w % f == 0 && h > 0 && w > 0 => {}
            _ => {
                return Err(StatError::InvalidParameter(
                    "U-Net input must be [n, c, h, w], h and w multiples of 2^depth",
                ))
            }
        }
        self.skips.clear();
        let mut x = x;
        for d in &mut self.down {
            x = d.forward(tape, x)?;
            self.skips.push(x);
            x = tape.max_pool2d(x, Pool2d::new(2))?;
        }
        x = self.mid.forward(tape, x)?;
        let n = self.skips.len();
        for (i, (u, j)) in self.up.iter_mut().zip(&mut self.join).enumerate() {
            x = u.forward(tape, x)?;
            let s = self
                .skips
                .get(n - 1 - i)
                .copied()
                .ok_or(StatError::EmptyInput)?;
            let c = tape.cat(&[s, x], 1)?;
            x = j.forward(tape, c)?;
        }
        self.out.forward(tape, x)
    }
    fn params(&self) -> Vec<Var> {
        let mut p: Vec<Var> = self
            .all_convs()
            .flat_map(<ConvBn as Module<T>>::params)
            .collect();
        for u in &self.up {
            p.extend(<ConvTranspose2dLayer as Module<T>>::params(u));
        }
        p.extend(<Conv2dLayer as Module<T>>::params(&self.out));
        p
    }
    fn set_training(&mut self, on: bool) {
        for d in self
            .down
            .iter_mut()
            .chain(std::iter::once(&mut self.mid))
            .chain(&mut self.join)
        {
            <ConvBn as Module<T>>::set_training(&mut d.a, on);
            <ConvBn as Module<T>>::set_training(&mut d.b, on);
        }
    }
}

/// Per-pixel class predictions: the arg-max over the classes of `[n,
/// classes, h, w]` logits, `n·h·w` labels.
pub fn segment<T: Float>(logits: &Tensor<T>, out: &mut Vec<usize>) -> Result<()> {
    let (n, k, h, w) = match *logits.dims() {
        [n, k, h, w] if k > 0 => (n, k, h, w),
        _ => {
            return Err(StatError::InvalidParameter(
                "logits must be [n, classes, h, w]",
            ))
        }
    };
    let d = logits.data();
    out.clear();
    out.reserve(n * h * w);
    for b in 0..n {
        for p in 0..h * w {
            let mut best = 0;
            let mut bv = T::NEG_INFINITY;
            for c in 0..k {
                let v = d[(b * k + c) * h * w + p];
                if v > bv {
                    bv = v;
                    best = c;
                }
            }
            out.push(best);
        }
    }
    Ok(())
}
