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

#[test]
fn hypothesis_tests_never_allocate() {
    use ferrostat::distributions::{Continuous, Normal};
    use ferrostat::hypothesis::{self as h, Alternative as A, Method as M, Variances, Workspace};
    use ferrostat::linalg::Matrix;

    // Streaming tests: no scratch at all, any size.
    let a = data(100_000);
    let b: Vec<f64> = data(100_000).iter().map(|v| v + 0.01).collect();
    let groups: Vec<&[f64]> = a.chunks(1000).collect(); // 100 groups (> stack cache)
    let counts = [16.0, 18.0, 16.0, 14.0, 12.0, 12.0];
    assert_no_alloc!(
        h::ttest_1samp(&a, 0.0, A::TwoSided),
        h::ttest_ind(&a, &b, Variances::Equal, A::Less),
        h::ttest_ind(&a, &b, Variances::Unequal, A::Greater),
        h::ttest_rel(&a, &b, A::TwoSided),
        h::ttest_1samp(&a, 0.0, A::TwoSided)
            .unwrap()
            .confidence_interval(0.95),
        h::f_oneway(&groups),
        h::chisquare(&counts, None, 0),
    );

    // Rank and KS tests on inputs whose scratch fits on the stack.
    let x = data(200);
    let y: Vec<f64> = data(250).iter().map(|v| v * 1.1).collect();
    let small = data(8);
    let z = Normal::standard();
    let table = Matrix::from_rows(&[vec![10.0, 10.0, 20.0], vec![20.0, 20.0, 20.0]]).unwrap();
    assert_no_alloc!(
        h::mannwhitneyu(&x, &y, A::TwoSided, M::Auto),
        h::mannwhitneyu(&small, &x, A::Less, M::Auto), // exact
        h::wilcoxon(&small, A::TwoSided, M::Auto),
        h::wilcoxon(&x[..50], A::Greater, M::Auto), // exact, n = 50
        h::wilcoxon_paired(&x, &y[..200], A::TwoSided, M::Auto),
        h::ks_1samp(&x, |v| z.cdf(v), A::TwoSided, M::Auto),
        h::ks_2samp(&x, &y, A::TwoSided, M::Auto),
        h::shapiro(&x[..300.min(x.len())]),
        h::chi2_contingency(&table, true),
        h::kolmogorov_smirnov_sf(100, 0.05),
        h::smirnov_sf(1000, 0.03),
    );

    // Large inputs through a warmed-up workspace.
    let big_x = data(20_000);
    let big_y: Vec<f64> = data(15_000).iter().map(|v| v + 0.02).collect();
    let mut ws = Workspace::new();
    let run = |ws: &mut Workspace| {
        (
            h::mannwhitneyu_with(&big_x, &big_y, A::TwoSided, M::Auto, ws),
            h::mannwhitneyu_with(&small, &big_y[..2000], A::Greater, M::Exact, ws),
            h::wilcoxon_with(&big_x, A::TwoSided, M::Auto, ws),
            h::wilcoxon_paired_with(&big_x[..15_000], &big_y, A::Less, M::Auto, ws),
            h::ks_1samp_with(&big_x, |v| z.cdf(v), A::TwoSided, M::Auto, ws),
            h::ks_2samp_with(&big_x[..9000], &big_y[..7000], A::TwoSided, M::Auto, ws),
            h::shapiro_with(&big_x[..5000], ws),
        )
    };
    let _ = run(&mut ws);
    assert_eq!(allocations(|| run(&mut ws)), 0);
}

#[test]
fn more_hypothesis_tests_never_allocate() {
    use ferrostat::hypothesis::{self as h, Alternative as A, Workspace};

    // Moment tests, Bartlett, Fisher and the binomial test: no scratch.
    let a = data(50_000);
    let g3 = [&a[..20_000], &a[20_000..35_000], &a[35_000..]];
    assert_no_alloc!(
        h::skewtest(&a, A::TwoSided),
        h::kurtosistest(&a, A::Less),
        h::normaltest(&a),
        h::jarque_bera(&a),
        h::bartlett(&g3),
        h::fisher_exact([[8, 2], [1, 5]], A::TwoSided),
        h::fisher_exact([[5230, 1100], [2100, 6110]], A::Less),
        h::odds_ratio([[8, 2], [1, 5]], h::OddsRatioKind::Conditional)
            .unwrap()
            .confidence_interval(0.95, A::TwoSided),
        h::binomtest(682, 925, 0.75, A::TwoSided)
            .unwrap()
            .proportion_ci(0.95, h::ProportionCi::Exact),
    );

    // Small inputs: scratch on the stack.
    let x = data(120);
    let y: Vec<f64> = data(90).iter().map(|v| v * 1.3).collect();
    let fa: Vec<usize> = (0..120).map(|i| i % 3).collect();
    let fb: Vec<usize> = (0..120).map(|i| (i / 3) % 4).collect();
    let mut out = [0.0; 120];
    let ps: Vec<f64> = x.iter().map(|v| v.abs().min(1.0)).collect();
    assert_no_alloc!(
        h::kruskal(&[&x[..], &y[..]]),
        h::friedmanchisquare(&[&x[..30], &y[..30], &x[60..90]]),
        h::levene(&[&x[..], &y[..]], h::Center::Median),
        h::fligner(&[&x[..100], &y[..]], h::Center::Trimmed(0.1)),
        h::anderson(&x, h::AndersonDist::Logistic),
        h::anderson(&y, h::AndersonDist::GumbelL),
        h::anova_twoway(&x, &fa, &fb, true, h::SumSquares::TypeII),
        h::adjust_pvalues(&ps, h::PAdjust::BenjaminiYekutieli, &mut out),
    );

    // Large inputs through a warmed-up workspace.
    let big = data(30_000);
    let bfa: Vec<usize> = (0..30_000).map(|i| i % 7).collect();
    let bfb: Vec<usize> = (0..30_000).map(|i| (i / 7) % 40).collect();
    let bps: Vec<f64> = big.iter().map(|v| v.abs().min(1.0)).collect();
    let mut bout = vec![0.0; 30_000];
    let mut ws = Workspace::new();
    let mut run = |ws: &mut Workspace| {
        let groups = [&big[..10_000], &big[10_000..25_000], &big[25_000..]];
        (
            h::kruskal_with(&groups, ws),
            h::friedmanchisquare_with(
                &[&big[..9000], &big[9000..18_000], &big[18_000..27_000]],
                ws,
            ),
            h::levene_with(&groups, h::Center::Median, ws),
            h::fligner_with(&groups, h::Center::Median, ws),
            h::anderson_with(&big, h::AndersonDist::GumbelR, ws),
            h::anova_twoway_with(&big, &bfa, &bfb, true, h::SumSquares::TypeI, ws),
            h::adjust_pvalues_with(&bps, h::PAdjust::Holm, &mut bout, ws),
        )
    };
    let _ = run(&mut ws);
    assert_eq!(allocations(|| run(&mut ws)), 0);
}

#[test]
fn tukey_mcnemar_fisher_rxc_type3_never_allocate() {
    use ferrostat::distributions::StudentizedRange;
    use ferrostat::hypothesis::{self as h, Workspace};

    let d = StudentizedRange::new(4.0, 12.0).unwrap();
    let inf = StudentizedRange::new(3.0, f64::INFINITY).unwrap();
    assert_no_alloc!(
        d.cdf_sf(3.1),
        d.pdf(2.0),
        d.isf(0.05),
        inf.sf(4.0),
        h::mcnemar([[794, 86], [150, 570]], h::McNemarMethod::Exact),
        h::mcnemar(
            [[794, 86], [150, 570]],
            h::McNemarMethod::ChiSquareCorrected
        ),
        h::fisher_exact_rxc(&[3, 1, 0, 1, 2, 4, 0, 3, 2], 3),
    );

    let blank = h::TukeyPair {
        i: 0,
        j: 0,
        mean_difference: 0.0,
        std_err: 0.0,
        statistic: 0.0,
        df: 0.0,
        p_value: 0.0,
        k: 0,
    };
    let x = data(120);
    let fa: Vec<usize> = (0..120).map(|i| i % 3).collect();
    let fb: Vec<usize> = (0..120).map(|i| (i / 3) % 4).collect();
    let mut pairs = [blank; 6];
    assert_no_alloc!(
        h::tukey_hsd(
            &[&x[..30], &x[30..70], &x[70..100], &x[100..]],
            true,
            &mut pairs
        ),
        h::tukey_hsd(&[&x[..30], &x[30..70], &x[70..]], false, &mut pairs),
        h::anova_twoway(&x, &fa, &fb, true, h::SumSquares::TypeIII),
    );

    // Through a warmed-up workspace; Fisher's factorial table here is past
    // the stack buffer.
    let table = [300u64, 2, 1, 290];
    let mut ws = Workspace::new();
    let mut run = |ws: &mut Workspace| {
        (
            h::tukey_hsd_with(&[&x[..40], &x[40..]], false, &mut pairs, ws),
            h::fisher_exact_rxc_with(&table, 2, ws),
            h::fisher_exact_rxc_with(&[1 << 40, 0, 0, 1], 2, ws),
            h::anova_twoway_with(&x, &fa, &fb, false, h::SumSquares::TypeIII, ws),
        )
    };
    let _ = run(&mut ws);
    assert_eq!(allocations(|| run(&mut ws)), 0);
}
