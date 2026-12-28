//! Products of matrices on the matrix units of x86 processors (AMX), which add
//! up 16×16 products of rows and columns at once, of numbers of 16 bits with an
//! `f32`'s exponent and 8 bits of precision ("halves" here, `bf16` elsewhere).
//! The sums are of whole `f32`s.
//!
//! Halves lie two to the room of an `f32`. The second matrix of a product comes
//! in strips of [`WIDE`] columns, which [`pair`] and [`pairs`] write: first the
//! rows of its first [`SIDE`] columns, then those of the others. In a row of
//! [`SIDE`] numbers' room lie, for each column, two numbers that are below each
//! other in the matrix.
//!
//! This is one of the few modules allowed `unsafe`: Rust has no stable way to
//! the units but assembly. All that is touched is checked to lie in the slices
//! given. Off Linux, where a process needs no leave to use the units or cannot
//! get it, and on other processors [`have`] says no and the rest does nothing.

#![allow(unsafe_code)]

use std::sync::OnceLock;

/// The rows of a tile, and the pairs or whole numbers of each.
pub(crate) const SIDE: usize = 16;
/// Rows and columns of a sum that are computed at once.
pub(crate) const WIDE: usize = 2 * SIDE;

/// Rows of halves: where the first starts, and how far apart they are, both in
/// halves.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub halves: &'a [f32],
    pub at: usize,
    pub apart: usize,
}

impl Rows<'_> {
    /// Whether `rows` rows of `n` halves lie in the slice.
    fn hold(&self, rows: usize, n: usize) -> bool {
        let end = (rows.checked_sub(1))
            .and_then(|r| r.checked_mul(self.apart))
            .and_then(|e| e.checked_add(self.at)?.checked_add(n));
        end.is_some_and(|e| e <= 2 * self.halves.len())
    }
}

/// Stops tests that ask for what doesn't lie in its memory, which is a bug of
/// the caller's; other builds do nothing.
fn check(ok: bool) -> bool {
    #[cfg(test)]
    assert!(ok, "a matrix does not lie in its memory");
    ok && have()
}

/// Whether this processor has the units and this process may use them.
pub(crate) fn have() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(units::have)
}

/// Writes `x` as halves, from the `at`th in `to` on.
pub(crate) fn halve(x: &[f32], to: &mut [f32], at: usize) {
    let end = at.checked_add(x.len());
    if !check(end.is_some_and(|e| e <= 2 * to.len())) {
        return;
    }
    // SAFETY: `have` found the features, and all halves lie in `to`.
    unsafe {
        units::halve(x, to.as_mut_ptr().cast::<u16>().add(at));
    }
}

/// Writes to `x` what its numbers are more than the halves next to them.
#[inline(always)]
pub(crate) fn rest(x: &mut [f32]) {
    for x in x {
        let bits = x.to_bits();
        let up = 0x7fff + ((bits >> 16) & 1);
        *x -= f32::from_bits(bits.wrapping_add(up) & 0xffff_0000);
    }
}

/// Writes two rows of at most [`WIDE`] numbers as row `row` of a strip of `rows`.
pub(crate) fn pair(a: &[f32], b: &[f32], strip: &mut [f32], [row, rows]: [usize; 2]) {
    let ok = a.len() <= WIDE
        && a.len() == b.len()
        && row < rows
        && rows.checked_mul(WIDE).is_some_and(|n| n <= strip.len());
    if !check(ok) {
        return;
    }
    // SAFETY: `have` found the features, and both parts of the row lie in
    // `strip`.
    unsafe {
        units::pair(a, b, strip.as_mut_ptr().add(row * SIDE), rows * SIDE);
    }
}

/// Writes [`WIDE`] columns of twice as many rows as row `row` and the `n - 1`
/// after it of a strip of `rows`.
pub(crate) fn pairs(from: Rows<'_>, n: usize, strip: &mut [f32], [row, rows]: [usize; 2]) {
    let ok = row.checked_add(n).is_some_and(|e| e <= rows)
        && rows.checked_mul(WIDE).is_some_and(|n| n <= strip.len())
        && from.hold(2 * n, WIDE);
    if !check(ok) {
        return;
    }
    for i in 0..n {
        // SAFETY: `have` found the features, and the rows and the strip lie in
        // their slices.
        unsafe {
            let from_ = from.halves.as_ptr().cast::<u16>();
            let from_ = from_.add(from.at + 2 * i * from.apart);
            let to = strip.as_mut_ptr().add((row + i) * SIDE);
            units::zip(from_, from_.add(from.apart), to, rows * SIDE);
        }
    }
}

/// Turns [`SIDE`] columns of `n` rows, a multiple of [`WIDE`], into rows, and
/// writes these as tiles, one after the other.
pub(crate) fn turn(from: Rows<'_>, n: usize, to: &mut [f32]) {
    if !check(n.is_multiple_of(WIDE) && n * SIDE / 2 <= to.len() && from.hold(n, SIDE)) {
        return;
    }
    for i in (0..n).step_by(WIDE) {
        // SAFETY: `have` found the features, and the rows lie in their slices.
        unsafe {
            let from_ = from.halves.as_ptr().cast::<u16>();
            let from_ = from_.add(from.at + i * from.apart);
            units::turn(from_, from.apart, to.as_mut_ptr().add(i * SIDE / 2));
        }
    }
}

/// The first matrix of a product: `runs` parts of `k` columns, a multiple of
/// [`WIDE`], each `far` halves after the last. Its rows are `rows.apart` from
/// each other, but each [`SIDE`]th is `next` after the one that many before.
#[derive(Clone, Copy)]
pub(crate) struct Parts<'a> {
    pub rows: Rows<'a>,
    pub next: usize,
    pub k: usize,
    pub runs: usize,
    pub far: usize,
}

impl Parts<'_> {
    /// Whether `m` rows, some tiles, lie in the slice.
    fn hold(&self, m: usize) -> bool {
        let last = |n: usize, by: usize| n.checked_sub(1).and_then(|n| n.checked_mul(by));
        let end = last(m / SIDE, self.next)
            .zip(last(self.runs, self.far))
            .and_then(|(a, b)| a.checked_add(b)?.checked_add(self.rows.at));
        end.is_some_and(|at| Rows { at, ..self.rows }.hold(SIDE, self.k))
    }
}

/// `c (+)= a · b`, where `a` has `m` rows, a multiple of [`WIDE`], `b` is part
/// of a strip of `rows`, from row `row` on, and `c` has [`WIDE`] columns and
/// rows `ldc` apart.
pub(crate) fn product(
    m: usize,
    a: Parts<'_>,
    (b, [row, rows]): (&[f32], [usize; 2]),
    (c, ldc): (&mut [f32], usize),
    acc: bool,
) {
    let ok = m > 0
        && m.is_multiple_of(WIDE)
        && a.k > 0
        && a.k.is_multiple_of(WIDE)
        && ldc >= WIDE
        && a.hold(m)
        && (a.runs.checked_mul(a.k / 2))
            .and_then(|k| k.checked_add(row))
            .is_some_and(|e| e <= rows)
        && rows.checked_mul(WIDE).is_some_and(|n| n <= b.len())
        && ((m - 1).checked_mul(ldc)).is_some_and(|e| c.len() >= WIDE && e <= c.len() - WIDE);
    if !check(ok) {
        return;
    }
    // SAFETY: `have` found the units and got leave to use them, and all rows of
    // the three matrices lie in their slices.
    unsafe {
        let b_ = b.as_ptr().add(row * SIDE);
        units::product(m, &a, [b_, b_.add(rows * SIDE)], (c.as_mut_ptr(), ldc), acc);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
mod units {
    //! What stands in for the units where there are none: nothing calls it but
    //! for `have`.
    use super::Parts;

    pub(super) fn have() -> bool {
        false
    }
    pub(super) unsafe fn halve(_: &[f32], _: *mut u16) {}
    pub(super) unsafe fn pair(_: &[f32], _: &[f32], _: *mut f32, _: usize) {}
    pub(super) unsafe fn zip(_: *const u16, _: *const u16, _: *mut f32, _: usize) {}
    pub(super) unsafe fn turn(_: *const u16, _: usize, _: *mut f32) {}
    pub(super) unsafe fn product(
        _: usize,
        _: &Parts<'_>,
        _: [*const f32; 2],
        _: (*mut f32, usize),
        _: bool,
    ) {
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod units {
    use super::{Parts, SIDE, WIDE};
    use std::arch::asm;
    use std::arch::x86_64::*;

    pub(super) fn have() -> bool {
        use std::arch::is_x86_feature_detected as has;
        if !(has!("avx512f") && has!("avx512bw") && has!("avx512bf16")) {
            return false;
        }
        // The units with halves' products, and tiles.
        let edx = __cpuid_count(7, 0).edx;
        if edx & (1 << 22) == 0 || edx & (1 << 24) == 0 {
            return false;
        }
        // The kernel gives a process room for the tiles only if it asks:
        // arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA).
        let mut got = 158_i64;
        // SAFETY: a system call that touches no memory of ours; `syscall`
        // itself changes `rcx` and `r11`.
        unsafe {
            asm!("syscall", inout("rax") got, in("rdi") 0x1023_i64, in("rsi") 18_i64,
                 out("rcx") _, out("r11") _, options(nostack));
        }
        got == 0
    }

    /// # Safety
    ///
    /// The CPU must have the features, and `to` room for as many halves as `x`
    /// has numbers.
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    pub(super) unsafe fn halve(x: &[f32], to: *mut u16) {
        // SAFETY: the caller's contract; the last part is masked.
        unsafe {
            let mut i = 0;
            while i + WIDE <= x.len() {
                let (a, b) = (x.as_ptr().add(i), x.as_ptr().add(i + SIDE));
                let v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(b), _mm512_loadu_ps(a));
                _mm512_storeu_si512(
                    to.add(i).cast(),
                    std::mem::transmute::<__m512bh, __m512i>(v),
                );
                i += WIDE;
            }
            let [a, b] = some(&x[i..]);
            let v = std::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(b, a));
            _mm512_mask_storeu_epi16(to.add(i).cast(), (1 << (x.len() - i)) - 1, v);
        }
    }

    /// The numbers of `x`, fewer than [`WIDE`] or as many, then zeros.
    #[target_feature(enable = "avx512f")]
    fn some(x: &[f32]) -> [__m512; 2] {
        let mask = |n: usize| ((1_u32 << n.min(SIDE)) - 1) as __mmask16;
        let n = x.len().min(WIDE);
        // SAFETY: what is masked isn't read.
        unsafe {
            [
                _mm512_maskz_loadu_ps(mask(n), x.as_ptr()),
                _mm512_maskz_loadu_ps(mask(n.saturating_sub(SIDE)), x.as_ptr().wrapping_add(SIDE)),
            ]
        }
    }

    /// # Safety
    ///
    /// The CPU must have the features, and `to` a
    /// row's two parts, `far` apart.
    #[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
    pub(super) unsafe fn pair(a: &[f32], b: &[f32], to: *mut f32, far: usize) {
        let (a, b) = (some(a), some(b));
        for i in 0..2 {
            // SAFETY: the caller's contract.
            unsafe {
                // The lower halves of `a`, then those of `b`.
                let v = _mm512_cvtne2ps_pbh(b[i], a[i]);
                let v = std::mem::transmute::<__m512bh, __m512i>(v);
                let v = _mm512_permutexvar_epi16(_mm512_loadu_si512(EACH.as_ptr().cast()), v);
                _mm512_storeu_si512(to.add(i * far).cast(), v);
            }
        }
    }

    /// Takes one of the first 16 and one of the last 16, and so on.
    static EACH: [u16; 32] = {
        let mut at = [0; 32];
        let mut i = 0;
        while i < 32 {
            at[i] = (i / 2 + i % 2 * 16) as u16;
            i += 1;
        }
        at
    };

    /// # Safety
    ///
    /// The CPU must have the features, `a` and `b` 32 halves each, and `to` a
    /// row's two parts, `far` apart.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn zip(a: *const u16, b: *const u16, to: *mut f32, far: usize) {
        // SAFETY: the caller's contract.
        unsafe {
            let (a, b) = (_mm512_loadu_si512(a.cast()), _mm512_loadu_si512(b.cast()));
            let order = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
            let last = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
            let (low, high) = (_mm512_unpacklo_epi16(a, b), _mm512_unpackhi_epi16(a, b));
            let first = _mm512_permutex2var_epi64(low, order, high);
            _mm512_storeu_si512(to.cast(), first);
            let last = _mm512_permutex2var_epi64(low, last, high);
            _mm512_storeu_si512(to.add(far).cast(), last);
        }
    }

    /// Turns 32 rows of 16 halves into a tile.
    ///
    /// # Safety
    ///
    /// The CPU must have the features; the rows must be there.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn turn(from: *const u16, apart: usize, to: *mut f32) {
        // SAFETY: the caller's contract.
        unsafe {
            // Row `i` and `i + 1` as pairs: a matrix of 16×16 pairs to turn.
            let mut r = [_mm512_setzero_si512(); 16];
            let each = _mm512_loadu_si512(EACH.as_ptr().cast());
            for (i, r) in r.iter_mut().enumerate() {
                let a = _mm256_loadu_si256(from.add(2 * i * apart).cast());
                let b = _mm256_loadu_si256(from.add((2 * i + 1) * apart).cast());
                let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b);
                *r = _mm512_permutexvar_epi16(each, v);
            }
            for i in 0..8 {
                let (a, b) = (r[2 * i], r[2 * i + 1]);
                r[2 * i] = _mm512_unpacklo_epi32(a, b);
                r[2 * i + 1] = _mm512_unpackhi_epi32(a, b);
            }
            for i in 0..4 {
                let [a, b, c, d] = [r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]];
                r[4 * i] = _mm512_unpacklo_epi64(a, c);
                r[4 * i + 1] = _mm512_unpackhi_epi64(a, c);
                r[4 * i + 2] = _mm512_unpacklo_epi64(b, d);
                r[4 * i + 3] = _mm512_unpackhi_epi64(b, d);
            }
            // `r[4 q + i]` holds columns `i`, `4 + i`, `8 + i` and `12 + i` of
            // rows `4 q` to `4 q + 3`.
            for i in 0..4 {
                let [a, b, c, d] = [r[i], r[4 + i], r[8 + i], r[12 + i]];
                let (p, q) = (
                    _mm512_shuffle_i32x4::<0x88>(a, b),
                    _mm512_shuffle_i32x4::<0x88>(c, d),
                );
                let (s, t) = (
                    _mm512_shuffle_i32x4::<0xdd>(a, b),
                    _mm512_shuffle_i32x4::<0xdd>(c, d),
                );
                let put = |row: usize, v| _mm512_storeu_si512(to.add(row * SIDE).cast(), v);
                put(i, _mm512_shuffle_i32x4::<0x88>(p, q));
                put(8 + i, _mm512_shuffle_i32x4::<0xdd>(p, q));
                put(4 + i, _mm512_shuffle_i32x4::<0x88>(s, t));
                put(12 + i, _mm512_shuffle_i32x4::<0xdd>(s, t));
            }
        }
    }

    /// What the eight tiles are: all of 16 rows of 64 bytes.
    #[repr(C, align(64))]
    struct Setup {
        palette: u8,
        start: u8,
        spare: [u8; 14],
        bytes: [u16; 16],
        rows: [u8; 16],
    }
    static SETUP: Setup = {
        let (mut bytes, mut rows) = ([0; 16], [0; 16]);
        let mut i = 0;
        while i < 8 {
            bytes[i] = 64;
            rows[i] = 16;
            i += 1;
        }
        Setup {
            palette: 1,
            start: 0,
            spare: [0; 14],
            bytes,
            rows,
        }
    };

    /// # Safety
    ///
    /// The CPU must have the units and the process leave to use them; all rows
    /// that [`super::product`] describes must be there.
    pub(super) unsafe fn product(
        m: usize,
        a: &Parts<'_>,
        [b0, b1]: [*const f32; 2],
        (c, ldc): (*mut f32, usize),
        acc: bool,
    ) {
        // SAFETY: the caller's contract. No other code of the process uses the
        // tiles between the blocks, which leave them released.
        unsafe {
            asm!("ldtilecfg [{}]", in(reg) &raw const SETUP, options(nostack, readonly));
            let from = a.rows.halves.as_ptr().cast::<u16>().add(a.rows.at);
            for i in (0..m).step_by(WIDE) {
                let a0 = from.add(i / SIDE * a.next);
                asm!(
                    "test {steps:e}, {steps:e}",
                    "jz 2f",
                    "tileloadd tmm0, [{c} + {ldc}]",
                    "tileloadd tmm1, [{c} + {ldc} + 64]",
                    "lea {c}, [{c} + 8 * {ldc}]",
                    "lea {c}, [{c} + 8 * {ldc}]",
                    "tileloadd tmm2, [{c} + {ldc}]",
                    "tileloadd tmm3, [{c} + {ldc} + 64]",
                    "jmp 3f",
                    "2:",
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    "lea {c}, [{c} + 8 * {ldc}]",
                    "lea {c}, [{c} + 8 * {ldc}]",
                    "3:",
                    "mov {steps}, {k}",
                    "4:",
                    "tileloadd tmm4, [{a0} + {ars}]",
                    "tileloadd tmm6, [{b0} + {bs}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{b1} + {bs}]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm5, [{a1} + {ars}]",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    "add {a0}, 64",
                    "add {a1}, 64",
                    "add {b0}, 1024",
                    "add {b1}, 1024",
                    "dec {steps}",
                    "jnz 4b",
                    "add {a0}, {far}",
                    "add {a1}, {far}",
                    "dec {runs}",
                    "jnz 3b",
                    "tilestored [{c} + {ldc}], tmm2",
                    "tilestored [{c} + {ldc} + 64], tmm3",
                    "shl {ldc}, 4",
                    "sub {c}, {ldc}",
                    "shr {ldc}, 4",
                    "tilestored [{c} + {ldc}], tmm0",
                    "tilestored [{c} + {ldc} + 64], tmm1",
                    a0 = inout(reg) a0 => _,
                    a1 = inout(reg) a0.add(a.next) => _,
                    ars = in(reg) 2 * a.rows.apart,
                    b0 = inout(reg) b0 => _,
                    b1 = inout(reg) b1 => _,
                    bs = in(reg) 64_usize,
                    c = inout(reg) c.add(i * ldc) => _,
                    ldc = inout(reg) 4 * ldc => _,
                    k = in(reg) a.k / WIDE,
                    // At first whether to add to what's there.
                    steps = inout(reg) u64::from(acc) => _,
                    // From the end of a run to the next.
                    far = in(reg) (2 * a.far).wrapping_sub(2 * a.k),
                    runs = inout(reg) a.runs => _,
                    out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _,
                    out("tmm4") _, out("tmm5") _, out("tmm6") _, out("tmm7") _,
                    options(nostack),
                );
            }
            asm!("tilerelease", options(nostack, nomem));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    fn some(n: usize, rng: &mut Rng) -> Vec<f32> {
        // As exact as halves can be.
        (0..n)
            .map(|_| (rng.standard_normal() as f32 * 16.0).round() / 16.0)
            .collect()
    }

    #[test]
    fn products_are_right() {
        if !have() {
            return;
        }
        let mut rng = Rng::seed_from_u64(1);
        for (m, k, runs) in [(32, 32, 1), (64, 96, 3), (32, 320, 2)] {
            let (apart, far) = (k + 7, (k + 7) * (m + 1) + 3);
            let a = some(runs * far + 3, &mut rng);
            let b = some(runs * k * WIDE, &mut rng);
            let (mut halves, mut strip) = (vec![0.0; a.len()], vec![0.0; b.len() / 2]);
            halve(&a, &mut halves, 3);
            let rows = runs * k / 2;
            for (i, two) in b.as_chunks::<{ 2 * WIDE }>().0.iter().enumerate() {
                pair(&two[..WIDE], &two[WIDE..], &mut strip, [i, rows]);
            }
            let c = some(m * (WIDE + 5), &mut rng);
            for acc in [false, true] {
                let mut to = c.clone();
                let rows_ = Rows {
                    halves: &halves,
                    at: 3,
                    apart,
                };
                let from = Parts {
                    rows: rows_,
                    next: SIDE * apart,
                    k,
                    runs,
                    far,
                };
                product(m, from, (&strip, [0, rows]), (&mut to, WIDE + 5), acc);
                for (i, (to, old)) in to.iter().zip(&c).enumerate() {
                    let (i, j) = (i / (WIDE + 5), i % (WIDE + 5));
                    let mut want = if acc || j >= WIDE { *old } else { 0.0 };
                    if j < WIDE {
                        for p in 0..runs * k {
                            want += a[p / k * far + i * apart + p % k] * b[p * WIDE + j];
                        }
                    }
                    assert!((to - want).abs() < 1e-3, "{to} {want}");
                }
            }
        }
    }

    #[test]
    fn a_rest_is_what_halves_leave_out() {
        if !have() {
            return;
        }
        let mut rng = Rng::seed_from_u64(3);
        let mut x: Vec<f32> = (0..1000).map(|_| rng.standard_normal() as f32).collect();
        // Halfway between two halves, of which the even one is taken.
        x.extend([0x3f80_8000, 0x3f81_8000, 0xbf80_8000].map(f32::from_bits));
        let (mut whole, mut parts) = (x.clone(), vec![0.0; x.len() / 2 + 1]);
        halve(&x, &mut parts, 0);
        rest(&mut x);
        for (i, x) in x.iter().enumerate() {
            whole[i] -= f32::from_bits((parts[i / 2].to_bits() >> (i % 2 * 16)) << 16);
            assert_eq!(whole[i], *x);
        }
    }

    #[test]
    fn rows_are_paired_and_turned() {
        if !have() {
            return;
        }
        let mut rng = Rng::seed_from_u64(2);
        let (n, apart) = (64, 41);
        let x = some(n * apart, &mut rng);
        let mut halves = vec![0.0; x.len() / 2 + 1];
        halve(&x, &mut halves, 1);
        let from = Rows {
            halves: &halves,
            at: 3,
            apart,
        };
        let half = |v: &[f32], i: usize| f32::from_bits((v[i / 2].to_bits() >> (i % 2 * 16)) << 16);
        let rows = n / 2 + 3;
        let (mut a, mut b) = (vec![0.0; rows * WIDE], vec![0.0; rows * WIDE]);
        pairs(from, n / 2, &mut a, [1, rows]);
        for (i, two) in x.chunks_exact(2 * apart).enumerate() {
            let [p, q] = [2, apart + 2].map(|at| &two[at..][..WIDE]);
            pair(p, q, &mut b, [i + 1, rows]);
            for j in 0..WIDE {
                let at = 2 * ((j / SIDE * rows + i + 1) * SIDE + j % SIDE);
                assert_eq!([half(&a, at), half(&a, at + 1)], [p[j], q[j]]);
            }
        }
        assert_eq!(a, b);
        let mut turned = vec![0.0; n * SIDE / 2];
        turn(from, n, &mut turned);
        for i in 0..SIDE {
            for p in 0..n {
                let at = (p / WIDE * SIDE + i) * WIDE + p % WIDE;
                assert_eq!(half(&turned, at), x[p * apart + 2 + i]);
            }
        }
    }
}
