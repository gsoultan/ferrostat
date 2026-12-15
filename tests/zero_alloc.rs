//! Proves the hot paths never touch the heap, with a counting global
//! allocator. Counters are per thread, so tests running in parallel do not
//! disturb each other.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use ferrostat::descriptive::{self as d, QuantileMethod};
use ferrostat::random::Rng;
use ferrostat::special as sp;

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates every call to the system allocator unchanged; it only
// counts allocations on the side.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs `f` and returns how many heap allocations it made.
fn allocations<R>(f: impl FnOnce() -> R) -> usize {
    let before = ALLOCS.with(Cell::get);
    std::hint::black_box(f());
    ALLOCS.with(Cell::get) - before
}

fn data(n: usize) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(42);
    (0..n).map(|_| rng.standard_normal()).collect()
}

macro_rules! assert_no_alloc {
    ($($e:expr),+ $(,)?) => {$(
        assert_eq!(allocations(|| $e), 0, "{} allocated", stringify!($e));
    )+};
}

#[test]
fn reductions_never_allocate() {
    let big = data(100_000);
    let y = data(100_000);
    let w: Vec<f64> = big.iter().map(|v| v.abs()).collect();
    let mut out = vec![0.0; big.len()];
    assert_no_alloc!(
        d::sum(&big),
        d::mean(&big),
        d::variance(&big),
        d::std_dev(&big),
        d::pvariance(&big),
        d::sem(&big),
        d::skewness(&big),
        d::kurtosis(&big),
        d::moment(&big, 3),
        d::raw_moment(&big, 2),
        d::min(&big),
        d::max(&big),
        d::range(&big),
        d::weighted_mean(&big, &w),
        d::geometric_mean(&w),
        d::harmonic_mean(&w),
        d::covariance(&big, &y),
        d::pearson(&big, &y),
        d::percentile_rank(&big, 0.5, d::PercentileKind::Rank),
        d::entropy(&w, None),
        d::zscores_into(&big, &mut out),
        d::OnlineStats::from_slice(&big),
    );
    let mut s = d::OnlineStats::new();
    assert_no_alloc!(s.push(1.0), s.extend_from_slice(&big));
}

#[test]
fn order_statistics_on_small_windows_never_allocate() {
    // Up to 512 values the scratch copy lives on the stack.
    let x = data(512);
    assert_no_alloc!(
        d::median(&x),
        d::quantile(&x, 0.99),
        d::quantile_with(&x, 0.9, QuantileMethod::MedianUnbiased),
        d::iqr(&x),
        d::median_abs_deviation(&x, 1.0),
        d::trimmed_mean(&x, 0.1),
        d::median_low(&x),
        d::median_high(&x),
        d::mode(&x),
        d::describe(&x),
    );
}

#[test]
fn in_place_and_sorted_forms_never_allocate() {
    let mut buf = data(100_000);
    let mut out = [0.0; 3];
    assert_no_alloc!(
        d::median_in_place(&mut buf),
        d::quantile_in_place(&mut buf, 0.999, QuantileMethod::Linear),
        d::quantiles_in_place(
            &mut buf,
            &[0.5, 0.9, 0.99],
            QuantileMethod::Linear,
            &mut out
        ),
        d::describe_in_place(&mut buf),
    );
    buf.sort_by(f64::total_cmp);
    assert_no_alloc!(
        d::median_sorted(&buf),
        d::quantile_sorted(&buf, 0.5, QuantileMethod::Linear),
        d::quantiles_sorted(&buf, &[0.5, 0.9, 0.99], QuantileMethod::Linear, &mut out),
    );
}

#[test]
fn errors_special_functions_and_rng_never_allocate() {
    assert_no_alloc!(
        d::mean(&[]),
        d::variance(&[f64::NAN, 1.0]),
        d::quantile(&[1.0], 2.0),
        sp::ln_gamma(3.5),
        sp::erf(0.3),
        sp::gamma_p(2.0, 1.5),
        sp::beta_inc(2.0, 3.0, 0.4),
        sp::erf_inv(0.5),
    );
    let mut rng = Rng::seed_from_u64(1);
    let mut out = [0.0; 1024];
    assert_no_alloc!(
        rng.fill_standard_normal(&mut out),
        rng.standard_gamma(2.5),
        rng.normal(0.0, 1.0),
    );
}

#[test]
fn distributions_and_kde_evaluation_never_allocate() {
    use ferrostat::density::{Kde, Kernel};
    use ferrostat::distributions::{
        Beta, Binomial, ChiSquared, Continuous, Discrete, Exponential, FisherF, Gamma, LogNormal,
        Normal, Poisson, StudentT, Uniform,
    };
    let normal = Normal::new(1.0, 2.0).unwrap();
    let lognormal = LogNormal::new(0.0, 1.0).unwrap();
    let t = StudentT::new(5.0).unwrap();
    let chi2 = ChiSquared::new(3.0).unwrap();
    let f = FisherF::new(4.0, 7.0).unwrap();
    let g = Gamma::new(2.5, 1.5).unwrap();
    let b = Beta::new(2.0, 5.0).unwrap();
    let e = Exponential::new(0.5).unwrap();
    let u = Uniform::new(-1.0, 3.0).unwrap();
    let pois = Poisson::new(4.5).unwrap();
    let binom = Binomial::new(40, 0.3).unwrap();
    let mut rng = Rng::seed_from_u64(9);
    let mut out = [0.0; 256];
    let mut counts = [0u64; 256];
    assert_no_alloc!(
        normal.pdf(0.3) + normal.cdf(0.3) + normal.ppf(0.9) + normal.isf(0.01),
        lognormal.cdf(2.0) + lognormal.ppf(0.5),
        t.cdf(1.5) + t.ppf(0.975),
        chi2.cdf(2.0) + chi2.ppf(0.95),
        f.sf(2.0) + f.ppf(0.95),
        g.cdf(1.0) + g.ppf(0.3),
        b.cdf(0.2) + b.ppf(0.7),
        e.cdf(1.0) + u.ppf(0.25),
        pois.pmf(3) + pois.cdf(6) + pois.ppf(0.9),
        binom.pmf(12) + binom.cdf(15) + binom.ppf(0.5),
        normal.fill(&mut rng, &mut out),
        g.fill(&mut rng, &mut out),
        pois.fill(&mut rng, &mut counts),
        binom.fill(&mut rng, &mut counts),
    );
    // Building a KDE copies the data once; evaluating and sampling never
    // allocate.
    let kde = Kde::new(&data(1000), 0.3, Kernel::Parabolic).unwrap();
    assert_no_alloc!(kde.pdf(0.1) + kde.cdf(0.1), kde.fill(&mut rng, &mut out));
}
