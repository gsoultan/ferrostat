//! Kullback–Leibler divergences in closed form.

use super::{
    Bernoulli, Beta, Categorical, Dirichlet, Exponential, Gamma, Laplace, MultivariateNormal,
    Normal, Poisson, Uniform,
};
use crate::error::{Result, StatError};
use crate::ml::{check_len, with_scratch};
use crate::special::{digamma, ln_beta, ln_gamma, log1pmx};

/// The Kullback–Leibler divergence `KL(p ‖ q) = E_p[ln p(X) − ln q(X)]`
/// between two distributions of one family, in nats, in closed form (as
/// `torch.distributions.kl_divergence`). It is `inf` where `p` puts mass
/// that `q` does not.
///
/// Near `p = q` the terms are arranged to avoid cancellation (`r − 1 −
/// ln r` is taken as `−log1pmx(r − 1)`), so tiny divergences keep their
/// relative precision.
///
/// ```
/// use ferrostat::distributions::{KlDivergence, Normal};
///
/// let p = Normal::new(0.0, 1.0).unwrap();
/// let q = Normal::new(1.0, 2.0).unwrap();
/// let kl = p.kl_divergence(&q).unwrap();
/// assert!((kl - (2f64.ln() + 2.0 / 8.0 - 0.5)).abs() < 1e-15);
/// ```
pub trait KlDivergence {
    /// `KL(self ‖ q)`. Fails only when the two have different dimensions.
    fn kl_divergence(&self, q: &Self) -> Result<f64>;
}

/// `r − 1 − ln r` for `r = 1 + u > 0`, without cancellation near 1:
/// callers pass `u = r − 1` computed from a difference of parameters,
/// which is exact when they are close.
fn r_minus_ln(u: f64) -> f64 {
    -log1pmx(u)
}

/// `e^(−x) − 1 + x` for `x >= 0`, by its Taylor series below 1/2.
fn exp_neg_m1_px(x: f64) -> f64 {
    if x > 0.5 {
        return (-x).exp_m1() + x;
    }
    let (mut term, mut sum) = (x * x / 2.0, 0.0);
    let mut k = 2.0;
    while term != 0.0 && k < 30.0 {
        sum += term;
        k += 1.0;
        term *= -x / k;
    }
    sum
}

/// `a/b − 1` as `(a − b)/b`: the subtraction is exact when `a ≈ b`.
fn ratio_m1(a: f64, b: f64) -> f64 {
    (a - b) / b
}

impl KlDivergence for Normal {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        // σp²/σq² − 1 = (σp − σq)(σp + σq)/σq².
        let (sp, sq) = (self.sigma(), q.sigma());
        let u = (sp - sq) * (sp + sq) / (sq * sq);
        let d = (self.mu() - q.mu()) / sq;
        Ok(0.5 * (r_minus_ln(u) + d * d))
    }
}

impl KlDivergence for Exponential {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        Ok(r_minus_ln(ratio_m1(q.rate(), self.rate())))
    }
}

impl KlDivergence for Laplace {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        // −ln r + d/b_q + r e^(−d/b_p) − 1 with r = b_p / b_q.
        // = (r − 1 − ln r) + r (e^(−x) − 1 + x) with x = d/b_p: two
        // non-negative terms, nothing cancels.
        let u = ratio_m1(self.scale(), q.scale());
        let x = (self.loc() - q.loc()).abs() / self.scale();
        Ok(r_minus_ln(u) + (1.0 + u) * exp_neg_m1_px(x))
    }
}

impl KlDivergence for Uniform {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        if q.low() > self.low() || q.high() < self.high() {
            return Ok(f64::INFINITY);
        }
        Ok(((q.high() - q.low()) / (self.high() - self.low())).ln())
    }
}

impl KlDivergence for Gamma {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        // Shapes a, rates b = 1/scale.
        // a_q ln(b_p/b_q) + a_p (b_q/b_p − 1) regrouped as a_p (s − 1 −
        // ln s) + (a_q − a_p) ln(b_p/b_q) with s = θ_p/θ_q, so equal shapes
        // cancel nothing.
        let (ap, aq) = (self.shape(), q.shape());
        let s = self.scale() / q.scale();
        let shapes = if ap == aq {
            0.0
        } else {
            ln_gamma(aq) - ln_gamma(ap) + (ap - aq) * digamma(ap) - (aq - ap) * s.ln()
        };
        Ok(ap * r_minus_ln(ratio_m1(self.scale(), q.scale())) + shapes)
    }
}

impl KlDivergence for Beta {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        let (ap, bp, aq, bq) = (self.a(), self.b(), q.a(), q.b());
        Ok(ln_beta(aq, bq)? - ln_beta(ap, bp)?
            + (ap - aq) * digamma(ap)
            + (bp - bq) * digamma(bp)
            + (aq - ap + bq - bp) * digamma(ap + bp))
    }
}

impl KlDivergence for Poisson {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        // λq ((1 + u) ln(1 + u) − u) with 1 + u = λp/λq.
        let u = ratio_m1(self.lambda(), q.lambda());
        Ok(q.lambda() * ((1.0 + u) * log1pmx(u) + u * u))
    }
}

impl KlDivergence for Bernoulli {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        let (p, pc, r, rc) = (self.p(), self.q(), q.p(), q.q());
        if r == 0.0 || rc == 0.0 {
            // q is certain: infinite unless p is certain of the same.
            let ((lp, lq), (mp, mq)) = (self.ln_pq(), q.ln_pq());
            let term = |w: f64, a: f64, b: f64, other: f64| match (w == 0.0, other == 0.0) {
                (true, _) => 0.0,
                (false, true) => f64::INFINITY,
                (false, false) => w * (a - b),
            };
            return Ok(term(p, lp, mp, r) + term(pc, lq, mq, rc));
        }
        // With δ = p − r: p ln(p/r) + (1−p) ln((1−p)/(1−r)) = δ²/(r(1−r)) +
        // p log1pmx(δ/r) + (1−p) log1pmx(−δ/(1−r)), whose terms barely
        // cancel even when p ≈ r. δ comes from the more precise tail.
        let delta = if p < 0.5 { p - r } else { rc - pc };
        Ok(delta * delta / (r * rc) + p * log1pmx(delta / r) + pc * log1pmx(-delta / rc))
    }
}

impl KlDivergence for Categorical {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        check_len(self.n_categories(), q.n_categories())?;
        let mut s = 0.0;
        for (&a, &b) in self.probs().iter().zip(q.probs()) {
            if a == 0.0 {
                continue;
            }
            if b == 0.0 {
                return Ok(f64::INFINITY);
            }
            s += a * (a / b).ln();
        }
        Ok(s.max(0.0))
    }
}

impl KlDivergence for Dirichlet {
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        check_len(self.dim(), q.dim())?;
        let sp: f64 = self.alpha().iter().sum();
        let psp = digamma(sp);
        let mut s = q.ln_beta() - self.ln_beta();
        for (&a, &b) in self.alpha().iter().zip(q.alpha()) {
            s += (a - b) * (digamma(a) - psp);
        }
        Ok(s)
    }
}

impl KlDivergence for MultivariateNormal {
    /// `½ (tr(Σq⁻¹ Σp) + (μq − μp)ᵀ Σq⁻¹ (μq − μp) − d + ln det Σq −
    /// ln det Σp)`, from the Cholesky factors: `M = Lq⁻¹ Lp` gives the
    /// trace as `‖M‖²`.
    fn kl_divergence(&self, q: &Self) -> Result<f64> {
        let d = self.dim();
        if d != q.dim() {
            return Err(StatError::DimensionMismatch {
                expected: d,
                found: q.dim(),
            });
        }
        let (lp, lq) = (self.scale_tril(), q.scale_tril());
        // Σ_i ((Lq⁻¹ Lp)_ij)² column by column, then the mean term.
        let r = with_scratch(d, 0.0, |z| {
            let mut tr_minus_d = 0.0;
            for j in 0..d {
                for (i, o) in z.iter_mut().enumerate() {
                    *o = if i >= j {
                        lp.row(i).get(j).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                }
                let mut s = 0.0;
                for i in j..d {
                    let row = lq.row(i);
                    let dot: f64 = (j..i)
                        .map(|k| {
                            row.get(k).copied().unwrap_or(0.0) * z.get(k).copied().unwrap_or(0.0)
                        })
                        .sum();
                    let diag = row.get(i).copied().unwrap_or(1.0);
                    if let Some(v) = z.get_mut(i) {
                        *v = (*v - dot) / diag;
                        // The diagonal entries (Lp_jj / Lq_jj)² enter as
                        // r − 1 − ln r below, with their logs.
                        if i != j {
                            s += *v * *v;
                        }
                    }
                }
                let a = lp.row(j).get(j).copied().unwrap_or(1.0);
                let b = lq.row(j).get(j).copied().unwrap_or(1.0);
                tr_minus_d += s + r_minus_ln((a - b) * (a + b) / (b * b));
            }
            let maha = q.mahalanobis(self.mean()).unwrap_or(f64::NAN);
            0.5 * (tr_minus_d + maha)
        })?;
        Ok(r)
    }
}
