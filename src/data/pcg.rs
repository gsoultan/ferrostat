/// The generator of Go's `math/rand/v2`, PCG-DXSM, so that the orders are
/// mimir's.
#[derive(Debug, Clone)]
pub(super) struct Pcg(u128);

impl Pcg {
    pub fn new(seed: u64, stream: u64) -> Self {
        Self(u128::from(seed) << 64 | u128::from(stream))
    }

    #[inline]
    fn next(&mut self) -> u64 {
        const MUL: u128 = 2_549_297_995_355_413_924 << 64 | 4_865_540_595_714_422_341;
        const INC: u128 = 6_364_136_223_846_793_005 << 64 | 1_442_695_040_888_963_407;
        self.0 = self.0.wrapping_mul(MUL).wrapping_add(INC);
        let (mut hi, lo) = ((self.0 >> 64) as u64, self.0 as u64);
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(0xda94_2042_e4dd_58b5);
        hi ^= hi >> 48;
        hi.wrapping_mul(lo | 1)
    }

    /// A number below `n`, which is not 0.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        if n.is_power_of_two() {
            return (self.next() & (n - 1)) as usize;
        }
        let mut m = u128::from(self.next()) * u128::from(n);
        if (m as u64) < n {
            let least = n.wrapping_neg() % n;
            while (m as u64) < least {
                m = u128::from(self.next()) * u128::from(n);
            }
        }
        (m >> 64) as usize
    }

    /// The numbers `0..n` in a random order.
    pub fn permutation(&mut self, n: usize, out: &mut Vec<usize>) {
        out.clear();
        out.extend(0..n);
        for i in (1..n).rev() {
            out.swap(i, self.below(i + 1));
        }
    }
}
