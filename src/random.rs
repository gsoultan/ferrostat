//! A seedable random number generator, written from scratch.
//!
//! [`Rng`] is xoshiro256** seeded through splitmix64. The same seed always
//! produces the same stream on every platform, so models trained with a seed
//! are reproducible. It is fast and statistically strong, but it is **not**
//! cryptographically secure.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{invalid, Result};

/// splitmix64: used to expand a 64-bit seed into xoshiro's 256-bit state.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator starting from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// The library's random number generator: xoshiro256**.
///
/// ```
/// use ferrostat::random::Rng;
///
/// let mut a = Rng::seed_from_u64(42);
/// let mut b = Rng::seed_from_u64(42);
/// assert_eq!(a.next_u64(), b.next_u64());
/// let u = a.next_f64();
/// assert!((0.0..1.0).contains(&u));
/// ```
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    /// Second value from the last Box–Muller draw, if unused.
    cached_normal: Option<f64>,
}

impl Rng {
    /// All that decides the numbers to come, for checkpoints.
    pub(crate) fn state(&self) -> ([u64; 4], Option<f64>) {
        (self.s, self.cached_normal)
    }

    /// A generator in a given state, unless that is one it cannot be in.
    pub(crate) fn from_state(s: [u64; 4], cached_normal: Option<f64>) -> Option<Self> {
        (s != [0; 4]).then_some(Self { s, cached_normal })
    }

    /// A generator whose whole stream is determined by `seed`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        Self {
            s,
            cached_normal: None,
        }
    }

    /// The generator for stream `index` of the family named by `key`.
    ///
    /// Each `(key, index)` pair gives its own stream, so work split into
    /// numbered tasks (one bootstrap resample each, say) draws the same
    /// numbers whichever thread runs which task, and in any order. Distinct
    /// indices always give distinct seeds: the index goes through a
    /// bijective 64-bit mixer before it is combined with the key.
    ///
    /// ```
    /// use ferrostat::random::Rng;
    ///
    /// let key = Rng::seed_from_u64(42).next_u64();
    /// let a = Rng::stream(key, 7).next_u64();
    /// assert_eq!(a, Rng::stream(key, 7).next_u64());
    /// assert_ne!(a, Rng::stream(key, 8).next_u64());
    /// ```
    #[inline]
    pub fn stream(key: u64, index: u64) -> Self {
        let mut z = index.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self::seed_from_u64(key ^ z ^ (z >> 31))
    }

    /// A generator seeded from the system clock and a stack address.
    ///
    /// Use [`seed_from_u64`](Self::seed_from_u64) whenever results must be
    /// reproducible.
    pub fn from_entropy() -> Self {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let local = 0u8;
        let addr = &local as *const u8 as u64;
        Self::seed_from_u64(t ^ addr.rotate_left(32))
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// The next 32 random bits.
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Advances the state by 2¹²⁸ steps. Calling `jump` on clones gives
    /// non-overlapping streams for parallel work.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180E_C6D3_3CFD_0ABA,
            0xD5A6_1266_F0C9_392C,
            0xA958_2618_E03F_C9AA,
            0x39AB_DC45_29B1_661C,
        ];
        let mut acc = [0u64; 4];
        for word in JUMP {
            for b in 0..64 {
                if word & (1u64 << b) != 0 {
                    for (a, s) in acc.iter_mut().zip(self.s) {
                        *a ^= s;
                    }
                }
                self.next_u64();
            }
        }
        self.s = acc;
        self.cached_normal = None;
    }

    /// A uniform draw from `[0, 1)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform draw from the open interval `(0, 1)`, never exactly 0.
    /// Useful before taking a logarithm.
    pub fn next_f64_open(&mut self) -> f64 {
        ((self.next_u64() >> 12) as f64 + 0.5) * (1.0 / (1u64 << 52) as f64)
    }

    /// A uniform draw from `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        if !(low < high) || !low.is_finite() || !high.is_finite() {
            return Err(invalid("uniform needs finite low < high"));
        }
        Ok(low + (high - low) * self.next_f64())
    }

    /// A uniform integer from `0..n`, without modulo bias (Lemire's method).
    pub fn below(&mut self, n: u64) -> Result<u64> {
        if n == 0 {
            return Err(invalid("below(n) needs n > 0"));
        }
        Ok(self.below_unchecked(n))
    }

    /// [`below`](Self::below) without the `n > 0` check; `n == 0` returns 0.
    #[inline]
    pub(crate) fn below_unchecked(&mut self, n: u64) -> u64 {
        let mut m = (self.next_u64() as u128) * (n as u128);
        let mut low = m as u64;
        if low < n {
            let threshold = n.wrapping_neg() % n;
            while low < threshold {
                m = (self.next_u64() as u128) * (n as u128);
                low = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// A uniform index from `0..n`. Returns `None` when `n == 0`.
    pub fn index(&mut self, n: usize) -> Option<usize> {
        (n > 0).then(|| self.below_unchecked(n as u64) as usize)
    }

    /// `true` with probability `p`.
    pub fn bernoulli(&mut self, p: f64) -> Result<bool> {
        if !(0.0..=1.0).contains(&p) {
            return Err(invalid("bernoulli p must be in [0, 1]"));
        }
        Ok(self.next_f64() < p)
    }

    /// A standard normal draw (mean 0, variance 1) via the Box–Muller
    /// transform. The second value of each pair is cached for the next call.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = self.next_f64_open();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.cached_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// A normal draw with the given mean and standard deviation.
    pub fn normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !(std_dev > 0.0) || !mean.is_finite() || !std_dev.is_finite() {
            return Err(invalid("normal needs finite mean and std_dev > 0"));
        }
        Ok(mean + std_dev * self.standard_normal())
    }

    /// A standard exponential draw (rate 1), by inversion.
    pub fn standard_exponential(&mut self) -> f64 {
        -self.next_f64_open().ln()
    }

    /// A Gamma(shape, 1) draw, using Marsaglia and Tsang's method.
    pub fn standard_gamma(&mut self, shape: f64) -> Result<f64> {
        if !(shape > 0.0) || !shape.is_finite() {
            return Err(invalid("gamma shape must be > 0"));
        }
        if shape < 1.0 {
            // Boost: Gamma(a) = Gamma(a + 1) * U^(1/a).
            let g = self.standard_gamma(shape + 1.0)?;
            return Ok(g * self.next_f64_open().powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let (x, v) = loop {
                let x = self.standard_normal();
                let v = 1.0 + c * x;
                if v > 0.0 {
                    break (x, v * v * v);
                }
            };
            let u = self.next_f64_open();
            if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return Ok(d * v);
            }
        }
    }

    /// A Beta(a, b) draw, as `X / (X + Y)` with gamma-distributed `X`, `Y`.
    pub fn beta(&mut self, a: f64, b: f64) -> Result<f64> {
        let x = self.standard_gamma(a)?;
        let y = self.standard_gamma(b)?;
        Ok(x / (x + y))
    }

    /// Fills `out` with standard normal draws.
    pub fn fill_standard_normal(&mut self, out: &mut [f64]) {
        out.iter_mut().for_each(|x| *x = self.standard_normal());
    }

    /// Shuffles `items` in place (Fisher–Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below_unchecked(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }

    /// A random permutation of `0..n`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        self.shuffle(&mut p);
        p
    }

    /// A uniformly chosen element, or `None` if `items` is empty.
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        self.index(items.len()).map(|i| &items[i])
    }

    /// `k` distinct indices from `0..n`, in random order (partial
    /// Fisher–Yates). Fails with [`StatError::NotEnoughData`](crate::StatError::NotEnoughData)
    /// if `k > n`.
    pub fn sample_indices(&mut self, n: usize, k: usize) -> Result<Vec<usize>> {
        if k > n {
            return Err(crate::StatError::NotEnoughData { needed: k, got: n });
        }
        let mut p: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.below_unchecked((n - i) as u64) as usize;
            p.swap(i, j);
        }
        p.truncate(k);
        Ok(p)
    }

    /// An index drawn with probability proportional to `weights`. Weights must
    /// be non-negative, finite, and not all zero.
    pub fn weighted_index(&mut self, weights: &[f64]) -> Result<usize> {
        if weights.is_empty() {
            return Err(crate::StatError::EmptyInput);
        }
        if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
            return Err(invalid("weights must be finite and non-negative"));
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(invalid("weights must not all be zero"));
        }
        let target = self.next_f64() * total;
        let mut acc = 0.0;
        for (i, w) in weights.iter().enumerate() {
            acc += w;
            if target < acc {
                return Ok(i);
            }
        }
        // Rounding: fall back to the last non-zero weight.
        Ok(weights.iter().rposition(|w| *w > 0.0).unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xoshiro_reference_stream() {
        // Reference output of xoshiro256** from state {1, 2, 3, 4}
        // (the C reference implementation).
        let mut r = Rng {
            s: [1, 2, 3, 4],
            cached_normal: None,
        };
        let expected = [11520u64, 0, 1509978240, 1215971899390074240];
        for e in expected {
            assert_eq!(r.next_u64(), e);
        }
    }

    #[test]
    fn splitmix_reference() {
        let mut s = SplitMix64::new(1234567);
        assert_eq!(s.next_u64(), 6457827717110365317);
        assert_eq!(s.next_u64(), 3203168211198807973);
    }

    #[test]
    fn reproducible() {
        let mut a = Rng::seed_from_u64(7);
        let mut b = Rng::seed_from_u64(7);
        for _ in 0..100 {
            assert_eq!(a.standard_normal(), b.standard_normal());
        }
    }

    #[test]
    fn moments_look_right() {
        let mut r = Rng::seed_from_u64(1);
        let n = 200_000;
        let xs: Vec<f64> = (0..n).map(|_| r.standard_normal()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "var {var}");

        let g: Vec<f64> = (0..n).map(|_| r.standard_gamma(2.5).unwrap()).collect();
        let gm = g.iter().sum::<f64>() / n as f64;
        assert!((gm - 2.5).abs() < 0.03, "gamma mean {gm}");

        let g: Vec<f64> = (0..n).map(|_| r.standard_gamma(0.5).unwrap()).collect();
        let gm = g.iter().sum::<f64>() / n as f64;
        assert!((gm - 0.5).abs() < 0.01, "gamma(0.5) mean {gm}");
    }

    #[test]
    fn below_is_in_range_and_unbiased() {
        let mut r = Rng::seed_from_u64(3);
        let mut counts = [0usize; 6];
        for _ in 0..60_000 {
            counts[r.below(6).unwrap() as usize] += 1;
        }
        for c in counts {
            assert!((9_500..10_500).contains(&c), "{counts:?}");
        }
        assert!(r.below(0).is_err());
    }

    #[test]
    fn sampling_helpers() {
        let mut r = Rng::seed_from_u64(9);
        let mut s = r.sample_indices(10, 10).unwrap();
        s.sort_unstable();
        assert_eq!(s, (0..10).collect::<Vec<_>>());
        assert!(r.sample_indices(3, 4).is_err());
        assert_eq!(r.weighted_index(&[0.0, 0.0, 1.0]).unwrap(), 2);
        assert!(r.weighted_index(&[0.0, 0.0]).is_err());
        assert!(r.choose::<u8>(&[]).is_none());
    }
}
