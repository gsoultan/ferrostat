//! Optimizers and learning-rate schedules, with PyTorch's update rules
//! and defaults (mimir's `optim`).
//!
//! An [`Optimizer`] updates every trainable parameter of a [`Tape`] from
//! the gradients [`Tape::backward`] left. Its state is allocated on the
//! first step; later steps allocate nothing.

use looma::prelude::*;

use crate::engine::{simd, Job};
use crate::error::{Result, StatError};
use crate::tensor::{Float, Tape, Var};

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
enum Kind {
    Sgd,
    Adam,
    AdamW,
    RmsProp,
    Adagrad,
    Adadelta,
    Adamax,
    NAdam,
    RAdam,
    Lion,
}

/// A gradient-descent optimizer. Build one with a constructor named after
/// the method, adjust it with the setters, then call
/// [`step`](Self::step) after each backward pass.
#[derive(Debug, Clone)]
pub struct Optimizer<T: Float = f32> {
    kind: Kind,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    momentum: f64,
    dampening: f64,
    nesterov: bool,
    lr_decay: f64,
    momentum_decay: f64,
    clip: Option<f64>,
    grad_scale: f64,
    t: u64,
    mu_product: f64,
    state: Vec<(Vec<T>, Vec<T>)>,
}

impl<T: Float> Optimizer<T> {
    fn make(kind: Kind, lr: f64) -> Self {
        Self {
            kind,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            dampening: 0.0,
            nesterov: false,
            lr_decay: 0.0,
            momentum_decay: 4e-3,
            clip: None,
            grad_scale: 1.0,
            t: 0,
            mu_product: 1.0,
            state: Vec::new(),
        }
    }

    /// Stochastic gradient descent (`torch.optim.SGD`), optionally with
    /// momentum, dampening and Nesterov momentum.
    pub fn sgd(lr: f64) -> Self {
        Self::make(Kind::Sgd, lr)
    }

    /// Adam (`torch.optim.Adam`): betas (0.9, 0.999), eps 1e-8; weight
    /// decay, if set, is added to the gradient.
    pub fn adam(lr: f64) -> Self {
        Self::make(Kind::Adam, lr)
    }

    /// AdamW (`torch.optim.AdamW`): Adam with decoupled weight decay,
    /// 0.01 by default.
    pub fn adamw(lr: f64) -> Self {
        Self {
            weight_decay: 0.01,
            ..Self::make(Kind::AdamW, lr)
        }
    }

    /// RMSprop (`torch.optim.RMSprop`): smoothing 0.99, eps 1e-8, and
    /// optional momentum.
    pub fn rmsprop(lr: f64) -> Self {
        Self {
            beta2: 0.99,
            ..Self::make(Kind::RmsProp, lr)
        }
    }

    /// Adagrad (`torch.optim.Adagrad`): eps 1e-10, no learning-rate decay.
    pub fn adagrad(lr: f64) -> Self {
        Self {
            eps: 1e-10,
            ..Self::make(Kind::Adagrad, lr)
        }
    }

    /// Adadelta (`torch.optim.Adadelta`): rho 0.9, eps 1e-6 (PyTorch's
    /// default `lr` is 1).
    pub fn adadelta(lr: f64) -> Self {
        Self {
            beta2: 0.9,
            eps: 1e-6,
            ..Self::make(Kind::Adadelta, lr)
        }
    }

    /// Adamax (`torch.optim.Adamax`), Adam with the infinity norm.
    pub fn adamax(lr: f64) -> Self {
        Self::make(Kind::Adamax, lr)
    }

    /// NAdam (`torch.optim.NAdam`): Adam with Nesterov momentum and
    /// momentum decay 0.004.
    pub fn nadam(lr: f64) -> Self {
        Self::make(Kind::NAdam, lr)
    }

    /// RAdam (`torch.optim.RAdam`): Adam with the variance rectified.
    pub fn radam(lr: f64) -> Self {
        Self::make(Kind::RAdam, lr)
    }

    /// Lion (Chen et al. 2023): sign updates, betas (0.9, 0.99).
    pub fn lion(lr: f64) -> Self {
        Self {
            beta2: 0.99,
            ..Self::make(Kind::Lion, lr)
        }
    }

    /// Sets the Adam-family betas (for RMSprop and Adadelta, `beta2` is
    /// the smoothing constant alpha or rho).
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Sets epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets weight decay (L2 added to the gradient, or decoupled for
    /// AdamW and Lion).
    pub fn weight_decay(mut self, wd: f64) -> Self {
        self.weight_decay = wd;
        self
    }

    /// Sets momentum (SGD, RMSprop).
    pub fn momentum(mut self, m: f64) -> Self {
        self.momentum = m;
        self
    }

    /// Sets dampening (SGD).
    pub fn dampening(mut self, d: f64) -> Self {
        self.dampening = d;
        self
    }

    /// Turns Nesterov momentum on (SGD).
    pub fn nesterov(mut self, on: bool) -> Self {
        self.nesterov = on;
        self
    }

    /// Sets learning-rate decay (Adagrad).
    pub fn lr_decay(mut self, d: f64) -> Self {
        self.lr_decay = d;
        self
    }

    /// Sets momentum decay (NAdam).
    pub fn momentum_decay(mut self, d: f64) -> Self {
        self.momentum_decay = d;
        self
    }

    /// Scales the gradients so that their global L2 norm is at most
    /// `max_norm` before each step (`clip_grad_norm_`: by
    /// `max_norm / (norm + 1e-6)` when that is below 1).
    pub fn clip_grad_norm(mut self, max_norm: f64) -> Self {
        self.clip = Some(max_norm);
        self
    }

    /// The learning rate.
    pub fn lr(&self) -> f64 {
        self.lr
    }

    /// Sets the learning rate (from a schedule, say).
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    /// The factor that the gradients carry, 1 if not set.
    pub fn grad_scale(&self) -> f64 {
        self.grad_scale
    }

    /// Tells the optimizer that the gradients carry `scale` times those of
    /// the loss, as they do if the loss was multiplied by it to keep small
    /// ones from underflowing. A step divides by it, before clipping.
    pub fn set_grad_scale(&mut self, scale: f64) {
        self.grad_scale = scale;
    }

    /// What a checkpoint keeps of the state: the method, the number of
    /// steps, the product of momenta, and two buffers per parameter.
    #[allow(clippy::type_complexity)]
    pub(crate) fn state(&self) -> (u8, u64, f64, &[(Vec<T>, Vec<T>)]) {
        (self.kind as u8, self.t, self.mu_product, &self.state)
    }

    /// Makes room for a state of `n` parameters, and returns the buffers.
    pub(crate) fn state_mut(&mut self, t: u64, mu: f64, n: usize) -> &mut [(Vec<T>, Vec<T>)] {
        self.t = t;
        self.mu_product = mu;
        self.state.resize_with(n, Default::default);
        &mut self.state
    }

    /// The number of steps taken.
    pub fn steps(&self) -> u64 {
        self.t
    }

    fn validate(&self) -> Result<()> {
        let ok = |v: f64| v.is_finite();
        if !(ok(self.lr) && self.lr >= 0.0) {
            return Err(StatError::InvalidParameter(
                "learning rate must be finite and >= 0",
            ));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(StatError::InvalidParameter("betas must be in [0, 1)"));
        }
        if !(ok(self.eps) && self.eps >= 0.0)
            || !(ok(self.weight_decay) && self.weight_decay >= 0.0)
        {
            return Err(StatError::InvalidParameter(
                "eps and weight decay must be finite and >= 0",
            ));
        }
        if !(ok(self.momentum) && self.momentum >= 0.0) || !ok(self.dampening) || !ok(self.lr_decay)
        {
            return Err(StatError::InvalidParameter(
                "momentum must be finite and >= 0",
            ));
        }
        if self.nesterov && (self.momentum <= 0.0 || self.dampening != 0.0) {
            return Err(StatError::InvalidParameter(
                "nesterov needs momentum and no dampening",
            ));
        }
        if self.clip.is_some_and(|c| !(c > 0.0 && c.is_finite())) {
            return Err(StatError::InvalidParameter("max_norm must be positive"));
        }
        let inv = (1.0 / self.grad_scale) as f32;
        if !(self.grad_scale > 0.0 && inv > 0.0 && inv.is_finite()) {
            return Err(StatError::InvalidParameter(
                "the scale of the gradients must be positive and finite",
            ));
        }
        Ok(())
    }

    /// What to multiply the gradients with, which clips their global norm
    /// and undoes their scale.
    fn clip_coef(&self, tape: &Tape<T>) -> Result<f64> {
        let Some(max) = self.clip else {
            return Ok(1.0 / self.grad_scale);
        };
        let mut sq = 0.0f64;
        for p in tape.params() {
            if !tape.is_trainable(p) {
                continue;
            }
            if let Some(g) = tape.grad(p) {
                sq += g
                    .iter()
                    .map(|&v| {
                        let v = v.to_f64();
                        v * v
                    })
                    .sum::<f64>();
            }
        }
        let norm = sq.sqrt() / self.grad_scale;
        if !norm.is_finite() {
            return Err(StatError::NaNInput);
        }
        Ok((max / (norm + 1e-6)).min(1.0) / self.grad_scale)
    }

    /// Updates every trainable parameter that has a gradient. Frozen
    /// parameters and parameters without a gradient are skipped. Errors
    /// (and changes nothing) on an invalid setting or a non-finite
    /// gradient norm when clipping. Large parameters are updated on all
    /// cores; every element's update is independent, so the result does
    /// not depend on the thread count.
    pub fn step(&mut self, tape: &mut Tape<T>) -> Result<()> {
        self.validate()?;
        let coef = self.clip_coef(tape)?;
        let n = tape.n_params();
        if self.state.len() < n {
            self.state.resize_with(n, Default::default);
        }
        self.t += 1;
        let k = self.constants(coef);
        let need = match self.kind {
            Kind::Sgd if self.momentum == 0.0 => 0,
            Kind::Sgd | Kind::Adagrad | Kind::Lion => 1,
            Kind::RmsProp if self.momentum == 0.0 => 1,
            _ => 2,
        };
        for (i, slot) in self.state.iter_mut().enumerate().take(n) {
            let p = Var::from_index(i);
            if !tape.is_trainable(p) {
                continue;
            }
            let (w, g) = tape.param_mut(p)?;
            let Some(g) = g else { continue };
            let first = slot.0.len() != w.len();
            if need >= 1 && first {
                slot.0.clear();
                slot.0.resize(w.len(), T::ZERO);
            }
            if need >= 2 && slot.1.len() != w.len() {
                slot.1.clear();
                slot.1.resize(w.len(), T::ZERO);
            }
            let (m, v) = (&mut slot.0[..], &mut slot.1[..]);
            let f = |w: &mut [T], g: &[T], m: &mut [T], v: &mut [T]| {
                simd(Apply {
                    step: &k,
                    w,
                    g,
                    m,
                    v,
                    first,
                });
            };
            dispatch(w, g, m, v, need, f);
        }
        Ok(())
    }

    /// Every scalar of this step, computed once in `f64`.
    fn constants(&mut self, coef: f64) -> Step<T> {
        let t = self.t as f64;
        let (b1, b2, lr) = (self.beta1, self.beta2, self.lr);
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        let tf = T::from_f64;
        let (mut a, mut b, mut flag) = (0.0, 0.0, false);
        let mut eps = self.eps;
        match self.kind {
            Kind::Adam | Kind::AdamW => {
                // `lr / bc1 · m / (√(v / bc2) + eps)`, with one division for
                // each weight rather than two.
                b = bc2.sqrt();
                a = lr / bc1 * b;
                eps *= b;
            }
            Kind::Adagrad => a = lr / (1.0 + (t - 1.0) * self.lr_decay),
            Kind::Adamax => a = lr / bc1,
            Kind::NAdam => {
                let psi = self.momentum_decay;
                let mu = b1 * (1.0 - 0.5 * 0.96f64.powf(t * psi));
                let mu_next = b1 * (1.0 - 0.5 * 0.96f64.powf((t + 1.0) * psi));
                self.mu_product *= mu;
                let prod = self.mu_product;
                a = lr * (1.0 - mu) / (1.0 - prod);
                b = lr * mu_next / (1.0 - prod * mu_next);
            }
            Kind::RAdam => {
                let rho_inf = 2.0 / (1.0 - b2) - 1.0;
                let rho_t = rho_inf - 2.0 * t * b2.powf(t) / bc2;
                flag = rho_t > 5.0;
                let rect = if flag {
                    ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf
                        / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                        .sqrt()
                } else {
                    1.0
                };
                a = lr * rect;
                b = bc2.sqrt();
            }
            _ => {}
        }
        Step {
            kind: self.kind,
            lr: tf(lr),
            b1: tf(b1),
            b2: tf(b2),
            one_b1: tf(1.0 - b1),
            one_b2: tf(1.0 - b2),
            eps: tf(eps),
            wd: tf(self.weight_decay),
            coef: tf(coef),
            faint: tf(T::MIN_POSITIVE.to_f64().sqrt() * (1.0 + 1e-6) / (1.0 - b2).sqrt().max(1e-3)),
            momentum: tf(self.momentum),
            damp: tf(1.0 - self.dampening),
            nesterov: self.nesterov,
            decay: tf(1.0 - lr * self.weight_decay),
            inv_bc1: tf(1.0 / bc1),
            bc2: tf(bc2),
            a: tf(a),
            b: tf(b),
            flag,
        }
    }

    /// Forgets the state (moments and step count).
    pub fn reset_state(&mut self) {
        self.t = 0;
        self.mu_product = 1.0;
        for (a, b) in &mut self.state {
            a.clear();
            b.clear();
        }
    }
}

/// Every scalar a step needs, so that the per-element kernels do no
/// powers or divisions by constants.
#[derive(Clone, Copy)]
struct Step<T> {
    kind: Kind,
    lr: T,
    b1: T,
    b2: T,
    one_b1: T,
    one_b2: T,
    /// What keeps the division finite; for Adam, times √bc2.
    eps: T,
    wd: T,
    coef: T,
    /// The least size of a gradient whose square is a normal number.
    faint: T,
    momentum: T,
    damp: T,
    nesterov: bool,
    decay: T,
    inv_bc1: T,
    bc2: T,
    /// Kind-specific: Adam's lr·√bc2/bc1, Adagrad's and Adamax's lr, NAdam's
    /// gradient coefficient, RAdam's rectified lr.
    a: T,
    /// Kind-specific: √bc2 (RAdam), NAdam's momentum coefficient.
    b: T,
    /// RAdam: whether the variance is rectified.
    flag: bool,
}

/// A [`Step`] over one run of elements, for [`simd`] to compile for the
/// vector units of each kind of CPU.
struct Apply<'a, T> {
    step: &'a Step<T>,
    w: &'a mut [T],
    g: &'a [T],
    m: &'a mut [T],
    v: &'a mut [T],
    first: bool,
}

impl<T: Float> Job for Apply<'_, T> {
    type Out = ();
    #[inline(always)]
    fn run(self) {
        self.step.apply(self.w, self.g, self.m, self.v, self.first);
    }
}

impl<T: Float> Step<T> {
    /// `x`, or 0 where it is too small to be a normal number. An average of
    /// gradients that have become 0, as those of a unit that no longer
    /// answers have, shrinks to such a number and stays there, and x86
    /// processors take a hundred times as long to compute with one. A dual
    /// number stays as it is, for its derivative may be large where its value
    /// is 0.
    #[inline(always)]
    fn normal(&self, x: T) -> T {
        if !T::DUAL && x.abs() < T::MIN_POSITIVE {
            T::ZERO
        } else {
            x
        }
    }

    /// A gradient times the clipping coefficient, or 0 where its square is
    /// too small to be a normal number.
    #[inline(always)]
    fn gradient(&self, g: T) -> T {
        let d = g * self.coef;
        if !T::DUAL && d.abs() < self.faint {
            T::ZERO
        } else {
            d
        }
    }

    /// Updates `w` from `g` and the state `m`, `v` (empty when the method
    /// keeps less state).
    #[inline(always)]
    fn apply(&self, w: &mut [T], g: &[T], m: &mut [T], v: &mut [T], first: bool) {
        let c = *self;
        match c.kind {
            Kind::Sgd => {
                if m.is_empty() {
                    for (w, &g) in w.iter_mut().zip(g) {
                        *w -= c.lr * (c.normal(g * c.coef) + c.wd * *w);
                    }
                    return;
                }
                for ((w, &g), b) in w.iter_mut().zip(g).zip(m.iter_mut()) {
                    let d = c.normal(g * c.coef) + c.wd * *w;
                    *b = if first {
                        d
                    } else {
                        c.normal(c.momentum * *b + c.damp * d)
                    };
                    let u = if c.nesterov { d + c.momentum * *b } else { *b };
                    *w -= c.lr * u;
                }
            }
            Kind::Adam | Kind::AdamW => {
                let adamw = c.kind == Kind::AdamW;
                for ((w, &g), (m, v)) in w.iter_mut().zip(g).zip(m.iter_mut().zip(v.iter_mut())) {
                    let mut d = c.gradient(g);
                    if adamw {
                        *w *= c.decay;
                    } else {
                        d += c.wd * *w;
                    }
                    *m = c.normal(c.b1 * *m + c.one_b1 * d);
                    *v = c.normal(c.b2 * *v + c.one_b2 * d * d);
                    *w -= c.a * *m / (v.sqrt() + c.eps);
                }
            }
            Kind::RmsProp => {
                for (j, (w, &g)) in w.iter_mut().zip(g).enumerate() {
                    let d = c.gradient(g) + c.wd * *w;
                    let Some(sq) = m.get_mut(j) else { break };
                    *sq = c.normal(c.b2 * *sq + c.one_b2 * d * d);
                    let u = d / (sq.sqrt() + c.eps);
                    match v.get_mut(j) {
                        Some(b) => {
                            *b = c.normal(c.momentum * *b + u);
                            *w -= c.lr * *b;
                        }
                        None => *w -= c.lr * u,
                    }
                }
            }
            Kind::Adagrad => {
                for ((w, &g), s) in w.iter_mut().zip(g).zip(m.iter_mut()) {
                    let d = c.gradient(g) + c.wd * *w;
                    *s += d * d;
                    *w -= c.a * d / (s.sqrt() + c.eps);
                }
            }
            Kind::Adadelta => {
                for ((w, &g), (sq, acc)) in w.iter_mut().zip(g).zip(m.iter_mut().zip(v.iter_mut()))
                {
                    let d = c.gradient(g) + c.wd * *w;
                    *sq = c.normal(c.b2 * *sq + c.one_b2 * d * d);
                    let delta = (*acc + c.eps).sqrt() / (*sq + c.eps).sqrt() * d;
                    *acc = c.normal(c.b2 * *acc + c.one_b2 * delta * delta);
                    *w -= c.lr * delta;
                }
            }
            Kind::Adamax => {
                for ((w, &g), (m, u)) in w.iter_mut().zip(g).zip(m.iter_mut().zip(v.iter_mut())) {
                    let d = c.gradient(g) + c.wd * *w;
                    *m = c.normal(c.b1 * *m + c.one_b1 * d);
                    *u = (c.b2 * *u).max(d.abs() + c.eps);
                    *w -= c.a * *m / *u;
                }
            }
            Kind::NAdam => {
                for ((w, &g), (m, v)) in w.iter_mut().zip(g).zip(m.iter_mut().zip(v.iter_mut())) {
                    let d = c.gradient(g) + c.wd * *w;
                    *m = c.normal(c.b1 * *m + c.one_b1 * d);
                    *v = c.normal(c.b2 * *v + c.one_b2 * d * d);
                    let den = (*v / c.bc2).sqrt() + c.eps;
                    *w -= c.a * d / den;
                    *w -= c.b * *m / den;
                }
            }
            Kind::RAdam => {
                for ((w, &g), (m, v)) in w.iter_mut().zip(g).zip(m.iter_mut().zip(v.iter_mut())) {
                    let d = c.gradient(g) + c.wd * *w;
                    *m = c.normal(c.b1 * *m + c.one_b1 * d);
                    *v = c.normal(c.b2 * *v + c.one_b2 * d * d);
                    let mhat = *m * c.inv_bc1;
                    if c.flag {
                        *w -= c.a * mhat * (c.b / (v.sqrt() + c.eps));
                    } else {
                        *w -= c.lr * mhat;
                    }
                }
            }
            Kind::Lion => {
                for ((w, &g), m) in w.iter_mut().zip(g).zip(m.iter_mut()) {
                    let d = c.normal(g * c.coef);
                    let u = c.b1 * *m + c.one_b1 * d;
                    *w *= c.decay;
                    *w -= c.lr * sign(u);
                    *m = c.normal(c.b2 * *m + c.one_b2 * d);
                }
            }
        }
    }
}

/// Elements per parallel chunk (whole cache lines; any split gives the
/// same result because elements are independent).
const CHUNK: usize = 1 << 14;

/// Runs `f` over `w`, `g` and the `need` state slices, in parallel chunks
/// when the parameter is large.
fn dispatch<T, F>(w: &mut [T], g: &[T], m: &mut [T], v: &mut [T], need: usize, f: F)
where
    T: Float,
    F: Fn(&mut [T], &[T], &mut [T], &mut [T]) + Sync,
{
    if w.len() < 4 * CHUNK || looma::current_num_threads() <= 1 {
        f(w, g, m, v);
        return;
    }
    match need {
        0 => w
            .par_chunks_mut(CHUNK)
            .zip(g.par_chunks(CHUNK))
            .for_each(|(w, g)| f(w, g, &mut [], &mut [])),
        1 => w
            .par_chunks_mut(CHUNK)
            .zip(g.par_chunks(CHUNK))
            .zip(m.par_chunks_mut(CHUNK))
            .for_each(|((w, g), m)| f(w, g, m, &mut [])),
        _ => w
            .par_chunks_mut(CHUNK)
            .zip(g.par_chunks(CHUNK))
            .zip(m.par_chunks_mut(CHUNK))
            .zip(v.par_chunks_mut(CHUNK))
            .for_each(|(((w, g), m), v)| f(w, g, m, v)),
    }
}

#[inline(always)]
fn sign<T: Float>(v: T) -> T {
    if v > T::ZERO {
        T::ONE
    } else if v < T::ZERO {
        -T::ONE
    } else {
        T::ZERO
    }
}

/// Learning-rate schedules: each maps an epoch (or step), counted from 0,
/// to a learning rate, with mimir's and PyTorch's formulas. Set the
/// result with [`Optimizer::set_lr`].
pub mod schedule {
    /// `lr · gammaᶠˡᵒᵒʳ⁽ᵉᵖᵒᶜʰ/ⁿ⁾` (`StepLR`).
    pub fn step_decay(lr: f64, n: usize, gamma: f64, epoch: usize) -> f64 {
        lr * gamma.powf((epoch / n.max(1)) as f64)
    }

    /// Half a cosine from `lr` down to `floor` over `epochs`, then
    /// `floor` (`CosineAnnealingLR`).
    pub fn cosine(lr: f64, floor: f64, epochs: usize, epoch: usize) -> f64 {
        let epochs = epochs.max(1);
        let e = epoch.min(epochs) as f64;
        floor + (lr - floor) * (1.0 + (std::f64::consts::PI * e / epochs as f64).cos()) / 2.0
    }

    /// A straight rise from `start · lr` to `lr` over `epochs`, then `lr`
    /// (`LinearLR(start, 1, epochs)`).
    pub fn warmup(lr: f64, start: f64, epochs: usize, epoch: usize) -> f64 {
        let epochs = epochs.max(1);
        let f = epoch.min(epochs) as f64 / epochs as f64;
        lr * (start + (1.0 - start) * f)
    }

    /// `lr · gammaᵉᵖᵒᶜʰ` (`ExponentialLR`).
    pub fn exponential(lr: f64, gamma: f64, epoch: usize) -> f64 {
        lr * gamma.powf(epoch as f64)
    }

    /// `lr · (1 − epoch/epochs)ᵖᵒʷᵉʳ`, then 0 (`PolynomialLR`).
    pub fn polynomial(lr: f64, epochs: usize, power: f64, epoch: usize) -> f64 {
        let epochs = epochs.max(1);
        let f = epoch.min(epochs) as f64 / epochs as f64;
        lr * (1.0 - f).powf(power)
    }

    /// Smith's one-cycle policy with cosine annealing (`OneCycleLR`):
    /// from `peak/25` up to `peak` over the first `warm` share of
    /// `epochs`, then down to `peak/25e4` by the last.
    pub fn one_cycle(peak: f64, epochs: usize, warm: f64, epoch: usize) -> f64 {
        let total = epochs.max(2);
        let (start, end) = (peak / 25.0, peak / 25.0 / 1e4);
        let up = (warm * total as f64 - 1.0).max(1.0);
        let cos = |from: f64, to: f64, f: f64| {
            to + (from - to) * (1.0 + (std::f64::consts::PI * f).cos()) / 2.0
        };
        let e = epoch.min(total - 1) as f64;
        if e <= up {
            cos(start, peak, e / up)
        } else {
            cos(peak, end, (e - up) / ((total - 1) as f64 - up))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    /// Some numbers that differ, of every size a gradient has.
    fn numbers(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x
        };
        (0..n)
            .map(|_| {
                let v = next() as f32 / u32::MAX as f32 - 0.5;
                v * 10f32.powi(i32::from((next() >> 24) as u8) % 9 - 6)
            })
            .collect()
    }

    /// Every method.
    fn all() -> [Optimizer<f32>; 13] {
        let sgd = Optimizer::<f32>::sgd(0.1).weight_decay(0.01);
        [
            sgd.clone(),
            sgd.clone().momentum(0.9),
            sgd.momentum(0.9).nesterov(true),
            Optimizer::adam(0.01).weight_decay(0.01),
            Optimizer::adamw(0.01),
            Optimizer::rmsprop(0.01),
            Optimizer::rmsprop(0.01).momentum(0.9),
            Optimizer::adagrad(0.01),
            Optimizer::adadelta(1.0),
            Optimizer::adamax(0.01),
            Optimizer::nadam(0.01),
            Optimizer::radam(0.01),
            Optimizer::lion(0.001),
        ]
    }

    /// The vector units change how fast a step is, not one bit of it.
    #[test]
    fn a_step_is_the_same_on_every_cpu() {
        for mut opt in all() {
            for n in [0, 1, 7, 16, 63, 1000] {
                let start = numbers(n, 1);
                let empty = |two: bool| match (opt.kind, two) {
                    (Kind::Sgd, false) | (Kind::RmsProp, true) if opt.momentum == 0.0 => Vec::new(),
                    _ => vec![0f32; n],
                };
                let one = (start.clone(), empty(false), empty(true));
                let (mut plain, mut fast) = (one.clone(), one);
                for t in 1..=8 {
                    opt.t = t;
                    let k = opt.constants(0.7);
                    let g = numbers(n, 100 + t as u32);
                    let first = t == 1;
                    k.apply(&mut plain.0, &g, &mut plain.1, &mut plain.2, first);
                    simd(Apply {
                        step: &k,
                        w: &mut fast.0,
                        g: &g,
                        m: &mut fast.1,
                        v: &mut fast.2,
                        first,
                    });
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&plain.0), bits(&fast.0), "{:?} of {n}", opt.kind);
                assert_eq!(bits(&plain.1), bits(&fast.1), "{:?} of {n}", opt.kind);
                assert_eq!(bits(&plain.2), bits(&fast.2), "{:?} of {n}", opt.kind);
                assert!(n == 0 || plain.0 != start, "{:?} learned nothing", opt.kind);
            }
        }
    }

    /// Once its gradient stays 0, or next to it, no weight leaves a number
    /// behind that is too small to be a normal one, which a processor may
    /// take a hundred times as long for.
    #[test]
    fn averages_of_nothing_become_nothing() {
        for mut opt in all() {
            let mut tape = Tape::<f32>::new();
            let p = tape.param(Tensor::full(&[40], 0.5).unwrap()).unwrap();
            for t in 0..3000_usize {
                tape.reset();
                tape.zero_grad();
                let l = tape.sum_all(p).unwrap();
                let size = [1.0, 1e-20, 0.0][t.div_ceil(1500)];
                let l = tape.scale(l, size).unwrap();
                tape.backward(l).unwrap();
                opt.step(&mut tape).unwrap();
            }
            let left = opt.state.iter().flat_map(|(m, v)| m.iter().chain(v));
            for x in left {
                assert!(!x.is_subnormal(), "{:?} keeps {x:e}", opt.kind);
            }
        }
    }
}
