//! Runs a histogram fill compiled for the widest vector instructions the
//! CPU has. The fill itself is safe, generic code: compiled inside a
//! function with AVX2 or AVX-512 enabled, its per-row adds of a whole
//! statistics block become one or two vector adds instead of four to eight
//! SSE2 ones.
//!
//! This module opts in to `unsafe` for one reason: calling a function with
//! `#[target_feature]` needs it, and each call is made only after the
//! features were detected at run time.
#![allow(unsafe_code)]

/// Calls `f`, compiled for AVX-512 or AVX2 when the CPU has them.
#[inline]
pub(crate) fn wide<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,avx512f,avx512vl")]
        fn avx512<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx2")]
        fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        use std::arch::is_x86_feature_detected as has;
        if has!("avx512f") && has!("avx512vl") {
            // SAFETY: the CPU has the features.
            return unsafe { avx512(f) };
        }
        if has!("avx2") {
            // SAFETY: the CPU has the features.
            return unsafe { avx2(f) };
        }
    }
    f()
}

/// Calls `f` as [`wide`] does, and tells it whether the CPU multiplies and
/// adds in one instruction, which `mul_add` then compiles to.
#[inline]
pub(crate) fn fused<R>(f: impl FnOnce(bool) -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
        fn avx512<R>(f: impl FnOnce(bool) -> R) -> R {
            f(true)
        }
        #[target_feature(enable = "avx2,fma")]
        fn avx2<R>(f: impl FnOnce(bool) -> R) -> R {
            f(true)
        }
        use std::arch::is_x86_feature_detected as has;
        if has!("fma") && has!("avx512f") && has!("avx512vl") {
            // SAFETY: the CPU has the features.
            return unsafe { avx512(f) };
        }
        if has!("fma") && has!("avx2") {
            // SAFETY: the CPU has the features.
            return unsafe { avx2(f) };
        }
    }
    f(cfg!(target_arch = "aarch64"))
}

/// Asks the CPU to start loading the cache line holding `v`, a row about
/// to be read: row indices after a split jump about memory, and a load
/// started a few rows early overlaps its wait with the work on the rows
/// before it. A hint only; it never faults.
#[inline(always)]
pub(super) fn prefetch<T>(v: &T) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: a prefetch is a hint that reads nothing and can't fault;
        // `v` is a valid reference besides.
        unsafe { _mm_prefetch::<_MM_HINT_T0>((v as *const T).cast::<i8>()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = v;
}
