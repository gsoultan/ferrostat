//! Products of small matrices that stay in a core's cache, read where they
//! lie and added to where they belong, without packing or threads: the inner
//! loops of [`crate::ml`]'s convolutions, which arrange their matrices so that
//! the columns of the second and of the output come in strips of [`width`].
//!
//! This is one of the few modules allowed `unsafe`: the kernels load and store
//! vectors through pointers. [`times`] checks that all they touch lies in the
//! slices it was given.

#![allow(unsafe_code)]

/// `R` rows of a strip: `c (+)= a · b`, of `runs` times `k` steps. Steps of `a`
/// are `acs` apart, its rows `ars` and its runs `far`, steps of `b` `brs`, one
/// run after the other, and rows of `c` `ldc`.
type Kernel = unsafe fn(
    size: [usize; 3],
    a: *const f32,
    apart: [usize; 2],
    b: *const f32,
    brs: usize,
    c: *mut f32,
    ldc: usize,
    acc: bool,
);

/// The kernels for a CPU: for each number of rows from 1 on, up to the most.
struct Set {
    width: usize,
    rows: &'static [Kernel],
}

macro_rules! kernel {
    ($name:ident, $feat:literal, $regs:literal of $lanes:literal, $zero:expr, $load:path,
     $splat:path, $fma:expr, $add:path, $store:path) => {
        /// # Safety
        ///
        /// The CPU must have the features; `a` must hold `R` rows of all
        /// steps, `b` as many steps of a strip, and `c` `R` rows of one.
        #[target_feature(enable = $feat)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name<const R: usize>(
            [runs, far, k]: [usize; 3],
            a: *const f32,
            [ars, acs]: [usize; 2],
            b: *const f32,
            brs: usize,
            c: *mut f32,
            ldc: usize,
            acc: bool,
        ) {
            // SAFETY: the caller's contract covers every access.
            unsafe {
                let mut r = [[$zero; $regs]; R];
                for run in 0..runs {
                    let (a, b) = (a.add(run * far), b.add(run * k * brs));
                    for p in 0..k {
                        let mut y = [$zero; $regs];
                        for (j, y) in y.iter_mut().enumerate() {
                            *y = $load(b.add(p * brs + j * $lanes));
                        }
                        for (i, r) in r.iter_mut().enumerate() {
                            let x = $splat(*a.add(p * acs + i * ars));
                            for (r, &y) in r.iter_mut().zip(&y) {
                                *r = $fma(*r, x, y);
                            }
                        }
                    }
                }
                for (i, r) in r.iter().enumerate() {
                    for (j, &r) in r.iter().enumerate() {
                        let o = c.add(i * ldc + j * $lanes);
                        $store(o, if acc { $add($load(o), r) } else { r });
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Kernel, Set};
    use std::arch::x86_64::*;

    kernel!(strip_avx512, "avx512f", 2 of 16, _mm512_setzero_ps(), _mm512_loadu_ps, _mm512_set1_ps,
        |r, x, y| _mm512_fmadd_ps(x, y, r), _mm512_add_ps, _mm512_storeu_ps);
    kernel!(strip_avx2, "avx2,fma", 2 of 8, _mm256_setzero_ps(), _mm256_loadu_ps, _mm256_set1_ps,
        |r, x, y| _mm256_fmadd_ps(x, y, r), _mm256_add_ps, _mm256_storeu_ps);

    static WIDE: [Kernel; 14] = [
        strip_avx512::<1>,
        strip_avx512::<2>,
        strip_avx512::<3>,
        strip_avx512::<4>,
        strip_avx512::<5>,
        strip_avx512::<6>,
        strip_avx512::<7>,
        strip_avx512::<8>,
        strip_avx512::<9>,
        strip_avx512::<10>,
        strip_avx512::<11>,
        strip_avx512::<12>,
        strip_avx512::<13>,
        strip_avx512::<14>,
    ];
    static NARROW: [Kernel; 6] = [
        strip_avx2::<1>,
        strip_avx2::<2>,
        strip_avx2::<3>,
        strip_avx2::<4>,
        strip_avx2::<5>,
        strip_avx2::<6>,
    ];
    pub(super) static AVX512: Set = Set {
        width: 32,
        rows: &WIDE,
    };
    pub(super) static AVX2: Set = Set {
        width: 16,
        rows: &NARROW,
    };
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Kernel, Set};
    use std::arch::aarch64::*;

    kernel!(strip_neon, "neon", 4 of 4, vdupq_n_f32(0.0), vld1q_f32, vdupq_n_f32,
        |r, x, y| vfmaq_f32(r, x, y), vaddq_f32, vst1q_f32);

    static ROWS: [Kernel; 6] = [
        strip_neon::<1>,
        strip_neon::<2>,
        strip_neon::<3>,
        strip_neon::<4>,
        strip_neon::<5>,
        strip_neon::<6>,
    ];
    pub(super) static NEON: Set = Set {
        width: 16,
        rows: &ROWS,
    };
}

/// Any CPU's.
mod plain {
    use super::{Kernel, Set};

    fn add(r: [f32; 4], x: f32, y: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|i| r[i] + x * y[i])
    }
    fn sum(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        std::array::from_fn(|i| a[i] + b[i])
    }
    /// # Safety
    ///
    /// `p` must hold four numbers.
    unsafe fn load(p: *const f32) -> [f32; 4] {
        // SAFETY: the caller's contract.
        unsafe { p.cast::<[f32; 4]>().read_unaligned() }
    }
    /// # Safety
    ///
    /// `p` must hold four numbers.
    unsafe fn store(p: *mut f32, v: [f32; 4]) {
        // SAFETY: the caller's contract.
        unsafe { p.cast::<[f32; 4]>().write_unaligned(v) }
    }
    fn same(x: f32) -> f32 {
        x
    }
    #[cfg(target_arch = "x86_64")]
    kernel!(strip, "sse2", 2 of 4, [0.0f32; 4], load, same, add, sum, store);
    #[cfg(target_arch = "aarch64")]
    kernel!(strip, "neon", 2 of 4, [0.0f32; 4], load, same, add, sum, store);

    static ROWS: [Kernel; 4] = [strip::<1>, strip::<2>, strip::<3>, strip::<4>];
    pub(super) static PLAIN: Set = Set {
        width: 8,
        rows: &ROWS,
    };
}

fn set() -> &'static Set {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("avx512f") {
            return &x86::AVX512;
        }
        if has!("avx2") && has!("fma") {
            return &x86::AVX2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    return &arm::NEON;
    #[allow(unreachable_code)]
    &plain::PLAIN
}

/// The columns of a strip on this CPU.
pub(crate) fn width() -> usize {
    set().width
}

/// The most rows that a kernel computes at once on this CPU.
pub(crate) fn height() -> usize {
    set().rows.len()
}

/// A matrix's numbers, and how far apart its rows and columns are.
#[derive(Clone, Copy)]
pub(crate) struct Lie<'a>(pub &'a [f32], pub [usize; 2]);

/// Whether `rows` rows of `cols` numbers, `down` and `across` apart, lie in
/// `len` numbers.
fn lies(len: usize, [rows, cols]: [usize; 2], [down, across]: [usize; 2]) -> bool {
    let end = (rows - 1)
        .checked_mul(down)
        .zip((cols - 1).checked_mul(across));
    end.and_then(|(a, b)| a.checked_add(b))
        .is_some_and(|e| e < len)
}

/// `c (+)= a · b`, where `a` is `m × k`, and `b` and `c` are strips of
/// [`width`] columns whose rows are `brs` and `ldc` apart. Does nothing if a
/// matrix doesn't lie in its slice, which is a bug of the caller's.
pub(crate) fn times(
    [m, k]: [usize; 2],
    a: Lie<'_>,
    b: (&[f32], usize),
    c: (&mut [f32], usize),
    acc: bool,
) {
    sum([m, k], [1, 0], a, b, c, acc);
}

/// As [`times`], for `runs` matrices `a`, each `far` after the last, of which
/// each multiplies the next `k` rows of `b`.
pub(crate) fn sum(
    [m, k]: [usize; 2],
    [runs, far]: [usize; 2],
    a: Lie<'_>,
    (b, brs): (&[f32], usize),
    (c, ldc): (&mut [f32], usize),
    acc: bool,
) {
    let set = set();
    let last = |n: usize, by: usize| (n - 1).checked_mul(by);
    let ok = m > 0
        && k > 0
        && runs > 0
        && ldc >= set.width
        && last(runs, far).is_some_and(|e| e < a.0.len() && lies(a.0.len() - e, [m, k], a.1))
        && runs
            .checked_mul(k)
            .is_some_and(|k| lies(b.len(), [k, set.width], [brs, 1]))
        && lies(c.len(), [m, set.width], [ldc, 1]);
    debug_assert!(ok, "a matrix does not lie in its memory");
    if !ok {
        return;
    }
    let most = set.rows.len();
    let mut i = 0;
    while i < m {
        let r = most.min(m - i);
        // SAFETY: `set` found the CPU's features, and `lies` that all `m`
        // rows, the steps of all runs and the strips' columns are inside the
        // slices.
        unsafe {
            let a_ = a.0.as_ptr().add(i * a.1[0]);
            let c_ = c.as_mut_ptr().add(i * ldc);
            set.rows[r - 1]([runs, far, k], a_, a.1, b.as_ptr(), brs, c_, ldc, acc);
        }
        i += r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    #[test]
    fn every_kernel_multiplies() {
        let mut rng = Rng::seed_from_u64(1);
        let mut all = vec![&plain::PLAIN];
        #[cfg(target_arch = "x86_64")]
        all.push(&x86::AVX2);
        all.push(set());
        for s in all {
            for r in 1..=s.rows.len() {
                for (runs, k, turned) in [(1, 1, false), (1, 7, true), (1, 40, false), (3, 5, true)]
                {
                    let mut some = |n: usize| -> Vec<f32> {
                        (0..n).map(|_| rng.standard_normal() as f32).collect()
                    };
                    let (brs, ldc) = (s.width + 3, s.width + 1);
                    let lie = if turned { [1, r + 2] } else { [k + 1, 1] };
                    let far = (r + 2) * (k + 2);
                    let (a, b, c) = (some(runs * far), some(runs * k * brs), some(r * ldc));
                    for acc in [false, true] {
                        let mut to = c.clone();
                        // SAFETY: the matrices are as large as asked for, and
                        // tests run on CPUs with AVX2.
                        unsafe {
                            s.rows[r - 1](
                                [runs, far, k],
                                a.as_ptr(),
                                lie,
                                b.as_ptr(),
                                brs,
                                to.as_mut_ptr(),
                                ldc,
                                acc,
                            );
                        }
                        for i in 0..r {
                            for j in 0..ldc {
                                let sum: f32 = (0..runs * k)
                                    .map(|p| {
                                        a[p / k * far + i * lie[0] + p % k * lie[1]]
                                            * b[p * brs + j.min(s.width - 1)]
                                    })
                                    .sum();
                                let old = c[i * ldc + j];
                                let want = if j >= s.width {
                                    old
                                } else {
                                    sum + if acc { old } else { 0.0 }
                                };
                                assert!((to[i * ldc + j] - want).abs() < 1e-4);
                            }
                        }
                    }
                }
            }
        }
    }
}
