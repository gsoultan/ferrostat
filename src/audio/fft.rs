//! Fast Fourier transforms of any length: mixed-radix Stockham
//! (radices 4, 2, 3, 5 and any other small prime) and Bluestein's chirp
//! transform for lengths with a large prime factor, so every length costs
//! O(n log n). Transforms run in place with caller-supplied scratch and
//! allocate nothing.

use crate::error::{Result, StatError};

/// A complex number.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// `re + i·im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// `e^{iθ}`.
    pub fn cis(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: c, im: s }
    }

    /// The conjugate.
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// `|z|²`.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        // Plain products: `mul_add` is a slow library call without FMA.
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Multiplies by −i.
    #[inline(always)]
    fn mul_neg_i(self) -> Self {
        Self::new(self.im, -self.re)
    }
}

/// `e^{-2πi k/n}`, exact at the quarter turns.
fn root(k: usize, n: usize) -> Complex {
    let k = k % n;
    // Quarter turns are exact.
    if (4 * k).is_multiple_of(n) {
        return match 4 * k / n {
            0 => Complex::new(1.0, 0.0),
            1 => Complex::new(0.0, -1.0),
            2 => Complex::new(-1.0, 0.0),
            _ => Complex::new(0.0, 1.0),
        };
    }
    // Angles past a half turn use the symmetric angle for accuracy.
    if 2 * k > n {
        return root(n - k, n).conj();
    }
    Complex::cis(-2.0 * std::f64::consts::PI * (k as f64) / (n as f64))
}

/// Primes above this are handled by Bluestein's transform.
const LARGEST_RADIX: usize = 31;

#[derive(Debug, Clone)]
enum Plan {
    /// Stockham stages: (radix, sub-length before, offset of its
    /// twiddles `ω_L^{jq}` in `twiddles`), and `e^{-2πik/n}` for k < n.
    Mixed {
        stages: Vec<(usize, usize, usize)>,
        twiddles: Vec<Complex>,
        roots: Vec<Complex>,
    },
    /// Bluestein: chirp `e^{-iπk²/n}`, the transformed kernel, and a
    /// power-of-two transform of length `m ≥ 2n − 1`.
    Bluestein {
        chirp: Vec<Complex>,
        kernel: Vec<Complex>,
        inner: Box<Fft>,
    },
}

/// A forward and inverse discrete Fourier transform of one length.
#[derive(Debug, Clone)]
pub struct Fft {
    n: usize,
    plan: Plan,
}

fn factor(mut n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while n.is_multiple_of(4) {
        out.push(4);
        n /= 4;
    }
    if n.is_multiple_of(2) {
        out.push(2);
        n /= 2;
    }
    let mut p = 3;
    while p * p <= n {
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
        p += 2;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

impl Fft {
    /// A transform of length `n` (at least 1).
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(StatError::InvalidParameter("FFT length must be at least 1"));
        }
        if n as u64 > 1 << 40 {
            return Err(StatError::InvalidParameter("FFT length too large"));
        }
        let radices = factor(n);
        if radices.iter().all(|&p| p <= LARGEST_RADIX) {
            let roots: Vec<Complex> = (0..n).map(|k| root(k, n)).collect();
            let mut stages = Vec::with_capacity(radices.len());
            let mut twiddles = Vec::new();
            let mut lstar = 1;
            for &p in &radices {
                stages.push((p, lstar, twiddles.len()));
                let step = n / (lstar * p);
                for j in 0..lstar {
                    for q in 1..p {
                        twiddles.push(roots[(step * j * q) % n]);
                    }
                }
                lstar *= p;
            }
            return Ok(Self {
                n,
                plan: Plan::Mixed {
                    stages,
                    twiddles,
                    roots,
                },
            });
        }
        let m = (2 * n - 1).next_power_of_two();
        let inner = Self::new(m)?;
        // k² mod 2n keeps the chirp's angle small and exact.
        let two_n = 2 * n as u128;
        let chirp: Vec<Complex> = (0..n)
            .map(|k| {
                let q = (k as u128 * k as u128 % two_n) as f64;
                Complex::cis(-std::f64::consts::PI * q / n as f64)
            })
            .collect();
        let mut kernel = vec![Complex::default(); m];
        for k in 0..n {
            kernel[k] = chirp[k].conj();
            if k > 0 {
                kernel[m - k] = chirp[k].conj();
            }
        }
        let mut scratch = vec![Complex::default(); inner.scratch_len()];
        inner.forward(&mut kernel, &mut scratch)?;
        Ok(Self {
            n,
            plan: Plan::Bluestein {
                chirp,
                kernel,
                inner: Box::new(inner),
            },
        })
    }

    /// The length.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the length is zero (never).
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// How much scratch [`forward`](Self::forward) and
    /// [`inverse`](Self::inverse) need.
    pub fn scratch_len(&self) -> usize {
        match &self.plan {
            Plan::Mixed { .. } => self.n,
            Plan::Bluestein { inner, .. } => 2 * inner.n + inner.scratch_len(),
        }
    }

    fn check(&self, data: &[Complex], scratch: &[Complex]) -> Result<()> {
        if data.len() != self.n {
            return Err(StatError::DimensionMismatch {
                expected: self.n,
                found: data.len(),
            });
        }
        if scratch.len() < self.scratch_len() {
            return Err(StatError::DimensionMismatch {
                expected: self.scratch_len(),
                found: scratch.len(),
            });
        }
        Ok(())
    }

    /// `X_k = Σ_j x_j e^{-2πijk/n}`, in place.
    pub fn forward(&self, data: &mut [Complex], scratch: &mut [Complex]) -> Result<()> {
        self.check(data, scratch)?;
        self.run(data, scratch);
        Ok(())
    }

    /// `x_j = (1/n) Σ_k X_k e^{2πijk/n}`, in place.
    pub fn inverse(&self, data: &mut [Complex], scratch: &mut [Complex]) -> Result<()> {
        self.check(data, scratch)?;
        data.iter_mut().for_each(|z| *z = z.conj());
        self.run(data, scratch);
        let s = 1.0 / self.n as f64;
        data.iter_mut().for_each(|z| *z = z.conj().scale(s));
        Ok(())
    }

    fn run(&self, data: &mut [Complex], scratch: &mut [Complex]) {
        match &self.plan {
            Plan::Mixed {
                stages,
                twiddles,
                roots,
            } => {
                let n = self.n;
                let scratch = &mut scratch[..n];
                let mut in_data = true;
                for &(p, lstar, at) in stages {
                    let (src, dst) = if in_data {
                        (&*data, &mut *scratch)
                    } else {
                        (&*scratch, &mut *data)
                    };
                    let tw = &twiddles[at..at + lstar * (p - 1)];
                    stage(dst, src, n, lstar, p, tw, roots);
                    in_data = !in_data;
                }
                if !in_data {
                    data.copy_from_slice(scratch);
                }
            }
            Plan::Bluestein {
                chirp,
                kernel,
                inner,
            } => {
                let m = inner.n;
                let (a, rest) = scratch.split_at_mut(m);
                let (_, rest) = rest.split_at_mut(m);
                for (k, v) in a.iter_mut().enumerate() {
                    *v = match (data.get(k), chirp.get(k)) {
                        (Some(&x), Some(&c)) => x.mul(c),
                        _ => Complex::default(),
                    };
                }
                inner.run(a, rest);
                for (v, &k) in a.iter_mut().zip(kernel) {
                    *v = v.mul(k).conj();
                }
                // Inverse by conjugation; 1/m folded into the chirp below.
                inner.run(a, rest);
                let s = 1.0 / m as f64;
                for ((x, &c), &v) in data.iter_mut().zip(chirp).zip(a.iter()) {
                    *x = v.conj().mul(c).scale(s);
                }
            }
        }
    }
}

/// One Stockham decimation-in-time stage of radix `p`: sub-transforms of
/// length `lstar` become ones of length `lstar · p`. `tw` holds
/// `ω_L^{jq}` for j < lstar, 1 ≤ q < p.
fn stage(
    dst: &mut [Complex],
    src: &[Complex],
    n: usize,
    lstar: usize,
    p: usize,
    tw: &[Complex],
    roots: &[Complex],
) {
    let r = n / (lstar * p);
    let rs = r * p;
    let q = lstar * r; // distance between outputs of one butterfly
                       // One loop per radix, so the match is outside the hot loops.
    macro_rules! groups {
        ($p:expr, |$j:ident, $s:ident, $w:ident| $body:block) => {
            for ($j, ($s, $w)) in src.chunks_exact(rs).zip(tw.chunks_exact($p - 1)).enumerate() $body
        };
    }
    match p {
        2 => groups!(2, |j, s, w| {
            let d0 = j * r;
            let w1 = w[0];
            let (s0, s1) = s.split_at(r);
            for k in 0..r {
                let (a, b) = (s0[k], s1[k].mul(w1));
                dst[d0 + k] = a.add(b);
                dst[d0 + q + k] = a.sub(b);
            }
        }),
        3 => groups!(3, |j, s, w| {
            let d0 = j * r;
            const S: f64 = 0.866_025_403_784_438_6; // sin(2π/3)
            let (w1, w2) = (w[0], w[1]);
            for k in 0..r {
                let a0 = s[k];
                let a1 = s[r + k].mul(w1);
                let a2 = s[2 * r + k].mul(w2);
                let t1 = a1.add(a2);
                let t2 = a0.sub(t1.scale(0.5));
                let t3 = a1.sub(a2).scale(S).mul_neg_i();
                dst[d0 + k] = a0.add(t1);
                dst[d0 + q + k] = t2.add(t3);
                dst[d0 + 2 * q + k] = t2.sub(t3);
            }
        }),
        4 => groups!(4, |j, s, w| {
            let d0 = j * r;
            let (w1, w2, w3) = (w[0], w[1], w[2]);
            for k in 0..r {
                let a0 = s[k];
                let a1 = s[r + k].mul(w1);
                let a2 = s[2 * r + k].mul(w2);
                let a3 = s[3 * r + k].mul(w3);
                let (t0, t1) = (a0.add(a2), a0.sub(a2));
                let (t2, t3) = (a1.add(a3), a1.sub(a3).mul_neg_i());
                dst[d0 + k] = t0.add(t2);
                dst[d0 + q + k] = t1.add(t3);
                dst[d0 + 2 * q + k] = t0.sub(t2);
                dst[d0 + 3 * q + k] = t1.sub(t3);
            }
        }),
        5 => groups!(5, |j, s, w| {
            let d0 = j * r;
            const C1: f64 = 0.309_016_994_374_947_45; // cos(2π/5)
            const C2: f64 = -0.809_016_994_374_947_5; // cos(4π/5)
            const S1: f64 = 0.951_056_516_295_153_5; // sin(2π/5)
            const S2: f64 = 0.587_785_252_292_473_1; // sin(4π/5)
            let (w1, w2, w3, w4) = (w[0], w[1], w[2], w[3]);
            for k in 0..r {
                let a0 = s[k];
                let a1 = s[r + k].mul(w1);
                let a2 = s[2 * r + k].mul(w2);
                let a3 = s[3 * r + k].mul(w3);
                let a4 = s[4 * r + k].mul(w4);
                let (b1, b4) = (a1.add(a4), a1.sub(a4));
                let (b2, b3) = (a2.add(a3), a2.sub(a3));
                let t1 = a0.add(b1.scale(C1)).add(b2.scale(C2));
                let t2 = a0.add(b1.scale(C2)).add(b2.scale(C1));
                let u1 = b4.scale(S1).add(b3.scale(S2)).mul_neg_i();
                let u2 = b4.scale(S2).sub(b3.scale(S1)).mul_neg_i();
                dst[d0 + k] = a0.add(b1).add(b2);
                dst[d0 + q + k] = t1.add(u1);
                dst[d0 + 2 * q + k] = t2.add(u2);
                dst[d0 + 3 * q + k] = t2.sub(u2);
                dst[d0 + 4 * q + k] = t1.sub(u1);
            }
        }),
        _ => groups!(p, |j, s, w| {
            let d0 = j * r;
            let pstep = n / p; // ω_p^m = roots[pstep · m]
            let mut u = [Complex::default(); LARGEST_RADIX];
            for k in 0..r {
                u[0] = s[k];
                for qq in 1..p {
                    u[qq] = s[qq * r + k].mul(w[qq - 1]);
                }
                for qo in 0..p {
                    let mut acc = u[0];
                    let mut m = 0;
                    for &uq in &u[1..p] {
                        m += qo;
                        if m >= p {
                            m -= p;
                        }
                        acc = acc.add(uq.mul(roots[pstep * m]));
                    }
                    dst[d0 + qo * q + k] = acc;
                }
            }
        }),
    }
}

/// The transform of real signals of length `n`: the `n/2 + 1`
/// non-negative frequencies (numpy's `rfft`). Even lengths run a complex
/// transform of half the length.
#[derive(Debug, Clone)]
pub struct RealFft {
    n: usize,
    inner: Fft,
    /// `e^{-2πik/n}` for k ≤ n/2 (even n).
    roots: Vec<Complex>,
}

impl RealFft {
    /// A real transform of length `n` (at least 1).
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(StatError::InvalidParameter("FFT length must be at least 1"));
        }
        let even = n.is_multiple_of(2);
        let inner = Fft::new(if even { n / 2 } else { n })?;
        let roots = if even {
            (0..=n / 2).map(|k| root(k, n)).collect()
        } else {
            Vec::new()
        };
        Ok(Self { n, inner, roots })
    }

    /// The signal length.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the length is zero (never).
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Output bins, `n/2 + 1`.
    pub fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// Scratch [`forward`](Self::forward) needs.
    pub fn scratch_len(&self) -> usize {
        self.inner.n + self.inner.scratch_len()
    }

    /// The spectrum of `input` (length `n`) into `output` (`n/2 + 1`).
    pub fn forward(
        &self,
        input: &[f64],
        output: &mut [Complex],
        scratch: &mut [Complex],
    ) -> Result<()> {
        if input.len() != self.n {
            return Err(StatError::DimensionMismatch {
                expected: self.n,
                found: input.len(),
            });
        }
        if output.len() != self.bins() {
            return Err(StatError::DimensionMismatch {
                expected: self.bins(),
                found: output.len(),
            });
        }
        if scratch.len() < self.scratch_len() {
            return Err(StatError::DimensionMismatch {
                expected: self.scratch_len(),
                found: scratch.len(),
            });
        }
        let m = self.inner.n;
        let (z, rest) = scratch.split_at_mut(m);
        if self.n.is_multiple_of(2) {
            for (k, v) in z.iter_mut().enumerate() {
                *v = Complex::new(input[2 * k], input[2 * k + 1]);
            }
            self.inner.run(z, rest);
            // X_k = E_k + ω^k O_k, E_k = (Z_k + conj Z_{m−k})/2,
            // O_k = (Z_k − conj Z_{m−k})/(2i).
            for k in 0..=m {
                let zk = z[k % m];
                let zc = z[(m - k) % m].conj();
                let e = zk.add(zc).scale(0.5);
                let o = zk.sub(zc).scale(0.5).mul_neg_i();
                output[k] = e.add(self.roots[k].mul(o));
            }
        } else {
            for (v, &x) in z.iter_mut().zip(input) {
                *v = Complex::new(x, 0.0);
            }
            self.inner.run(z, rest);
            output.copy_from_slice(&z[..self.bins()]);
        }
        Ok(())
    }
}
