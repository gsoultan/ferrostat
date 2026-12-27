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
    // Phase 6 distributions and KL divergences, once built.
    use ferrostat::distributions::{
        Bernoulli, Categorical, Dirichlet, KlDivergence, Laplace, MultivariateNormal,
    };
    let lap = Laplace::new(0.5, 2.0).unwrap();
    let bern = Bernoulli::new(0.3).unwrap();
    let cat = Categorical::new(&[1.0, 2.0, 0.0, 3.0]).unwrap();
    let cat2 = Categorical::new(&[1.0, 1.0, 1.0, 1.0]).unwrap();
    let dir = Dirichlet::new(&[0.5, 2.0, 3.0]).unwrap();
    let dir2 = Dirichlet::new(&[1.0, 1.0, 1.0]).unwrap();
    let cov = ferrostat::linalg::Matrix::from_rows(&[vec![2.0, 0.3], vec![0.3, 1.0]]).unwrap();
    let mvn = MultivariateNormal::new(&[0.0, 1.0], &cov).unwrap();
    let mvn2 = MultivariateNormal::new(&[1.0, 0.0], &cov).unwrap();
    let mut x3 = [0.0; 3];
    let mut x2 = [0.0; 2];
    let rows = ferrostat::linalg::Matrix::zeros(10_000, 2);
    let mut dens = vec![0.0; 10_000];
    // The first parallel call starts the thread pool.
    mvn.ln_pdf_rows(&rows, &mut dens).unwrap();
    assert_no_alloc!(
        lap.cdf(1.0) + lap.ppf(0.2) + lap.ln_pdf(3.0),
        lap.fill(&mut rng, &mut out),
        bern.pmf(1) + bern.entropy(),
        cat.cdf(1) + cat.ppf(0.5) + cat.entropy(),
        cat.fill(&mut rng, &mut counts),
        dir.ln_pdf(&[0.2, 0.3, 0.5]).unwrap() + dir.entropy(),
        dir.sample_into(&mut rng, &mut x3).unwrap(),
        mvn.ln_pdf(&[0.1, 0.2]).unwrap(),
        mvn.sample_into(&mut rng, &mut x2).unwrap(),
        mvn.ln_pdf_rows(&rows, &mut dens).unwrap(),
        lap.kl_divergence(&lap).unwrap() + bern.kl_divergence(&bern).unwrap(),
        cat.kl_divergence(&cat2).unwrap() + dir.kl_divergence(&dir2).unwrap(),
        mvn.kl_divergence(&mvn2).unwrap(),
    );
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
fn ml_prediction_never_allocates() {
    use ferrostat::linalg::Matrix;
    use ferrostat::ml::*;
    use ferrostat::preprocessing::StandardScaler;

    // Big enough that prediction runs on several threads, plus a tiny
    // batch that stays on this one.
    for n in [5, 40_000] {
        let x = Matrix::from_vec(n, 4, data(n * 4)).unwrap();
        let mut y: Vec<usize> = (0..n)
            .map(|i| usize::from(x[(i, 0)] + x[(i, 1)] > 0.0) + usize::from(x[(i, 2)] > 1.0))
            .collect();
        y[..3].copy_from_slice(&[0, 1, 2]); // every class present
        let t: Vec<f64> = (0..n).map(|i| x[(i, 0)] * 2.0 - x[(i, 3)]).collect();
        let mut labels = vec![0usize; n];
        let mut values = vec![0.0; n];
        let mut proba = Matrix::zeros(n, 3);
        let mut dist = Matrix::zeros(n, 3);
        let mut scaled = Matrix::zeros(n, 4);

        let lin = LinearRegression::new().l1(0.01).fit(&x, &t).unwrap();
        let log = LogisticRegression::new().l2(0.01).fit(&x, &y).unwrap();
        let gnb = GaussianNb::new().fit(&x, &y).unwrap();
        let bnb = BernoulliNb::new().fit(&x, &y).unwrap();
        let km = KMeans::new(3).fit(&x, &mut Rng::seed_from_u64(1)).unwrap();
        let scaler = StandardScaler::new().fit(&x).unwrap();
        let knn_n = n.min(2_000);
        let small = Matrix::from_vec(knn_n, 4, x.as_slice()[..knn_n * 4].to_vec()).unwrap();
        let knn = KnnClassifier::new().k(5).fit(&small, &y[..knn_n]).unwrap();
        let knr = KnnRegressor::new().k(5).fit(&small, &t[..knn_n]).unwrap();
        let tree_n = n.min(5_000);
        let tx = Matrix::from_vec(tree_n, 4, x.as_slice()[..tree_n * 4].to_vec()).unwrap();
        let mut r = Rng::seed_from_u64(2);
        let dtc = DecisionTreeClassifier::new()
            .max_depth(8)
            .fit(&tx, &y[..tree_n])
            .unwrap();
        let rfr = RandomForestRegressor::new(5)
            .max_depth(6)
            .fit(&tx, &t[..tree_n], &mut r)
            .unwrap();
        let gbc = GradientBoostingClassifier::new(5)
            .fit(&tx, &y[..tree_n], &mut r)
            .unwrap();
        let gbr = GradientBoostingRegressor::new(5)
            .fit(&tx, &t[..tree_n], &mut r)
            .unwrap();
        let iso = IsolationForest::new(10).fit(&tx, &mut r).unwrap();
        let mut flags = vec![false; n];
        let pca = Pca::new(3).fit(&x).unwrap();
        let mut scores = Matrix::zeros(n, 3);
        let mut back = Matrix::zeros(n, 4);
        let gmm = GaussianMixture::new(3).fit(&tx, &mut r).unwrap();
        let lof = LocalOutlierFactor::new(10).fit(&tx).unwrap();
        let svm_n = n.min(500);
        let sx = Matrix::from_vec(svm_n, 4, x.as_slice()[..svm_n * 4].to_vec()).unwrap();
        let svc = Svc::new().fit(&sx, &y[..svm_n]).unwrap();
        let svr = Svr::new().fit(&sx, &t[..svm_n]).unwrap();
        let lsvc = LinearSvc::new().fit(&x, &y, &mut r).unwrap();
        let mlc = MlpClassifier::new().networks(2).max_epochs(1);
        let mlc = mlc.fit(&x, &y, &mut r).unwrap();
        let mlr = MlpRegressor::new().networks(2).max_epochs(1);
        let mlr = mlr.fit(&x, &t, &mut r).unwrap();
        let st: Vec<f64> = (0..tree_n).map(|i| 1.0 + (i % 17) as f64).collect();
        let se: Vec<bool> = (0..tree_n).map(|i| i % 3 != 0).collect();
        let cox = ferrostat::survival::CoxPh::new()
            .fit(&tx, &st, &se)
            .unwrap();
        let rsf = ferrostat::survival::RandomSurvivalForest::new(5)
            .fit(&tx, &st, &se, &mut r)
            .unwrap();
        let mut curves = Matrix::zeros(n, cox.event_times().len());
        let als = ferrostat::recommend::Als::new(8)
            .fit(
                50,
                40,
                &[0, 1, 2, 3, 49],
                &[0, 1, 2, 3, 39],
                &[1.0; 5],
                &mut r,
            )
            .unwrap();
        let mut item_scores = vec![0.0; 40];
        let hist: Vec<f64> = (0..60).map(|t| 10.0 + (t % 7) as f64).collect();
        let hw = ferrostat::forecast::HoltWinters::new()
            .season(7)
            .fit(&hist)
            .unwrap();
        let gf = ferrostat::forecast::GlobalForecaster::new()
            .season(7)
            .booster(GradientBoostingRegressor::new(5))
            .fit(std::slice::from_ref(&hist), None, &mut r)
            .unwrap();
        let mut horizon = [0.0; 14];
        let mut top = [0usize; 5];

        let mut run = || {
            lin.predict_into(&x, &mut values).unwrap();
            log.predict_into(&x, &mut labels).unwrap();
            log.predict_proba_into(&x, &mut proba).unwrap();
            gnb.predict_into(&x, &mut labels).unwrap();
            gnb.predict_proba_into(&x, &mut proba).unwrap();
            bnb.predict_proba_into(&x, &mut proba).unwrap();
            km.predict_into(&x, &mut labels).unwrap();
            km.transform_into(&x, &mut dist).unwrap();
            scaler.transform_into(&x, &mut scaled).unwrap();
            knn.predict_into(&x, &mut labels).unwrap();
            knn.predict_proba_into(&x, &mut proba).unwrap();
            knr.predict_into(&x, &mut values).unwrap();
            dtc.predict_into(&x, &mut labels).unwrap();
            dtc.predict_proba_into(&x, &mut proba).unwrap();
            rfr.predict_into(&x, &mut values).unwrap();
            gbc.predict_into(&x, &mut labels).unwrap();
            gbc.predict_proba_into(&x, &mut proba).unwrap();
            gbr.predict_into(&x, &mut values).unwrap();
            iso.predict_into(&x, &mut flags).unwrap();
            iso.score_samples_into(&x, &mut values).unwrap();
            pca.transform_into(&x, &mut scores).unwrap();
            pca.inverse_transform_into(&scores, &mut back).unwrap();
            gmm.predict_into(&x, &mut labels).unwrap();
            gmm.predict_proba_into(&x, &mut proba).unwrap();
            gmm.score_samples_into(&x, &mut values).unwrap();
            lof.predict_into(&x, &mut flags).unwrap();
            lof.score_samples_into(&x, &mut values).unwrap();
            svc.predict_into(&x, &mut labels).unwrap();
            svr.predict_into(&x, &mut values).unwrap();
            lsvc.predict_into(&x, &mut labels).unwrap();
            mlc.predict_into(&x, &mut labels).unwrap();
            mlc.predict_proba_into(&x, &mut proba).unwrap();
            mlr.predict_into(&x, &mut values).unwrap();
            cox.predict_into(&x, &mut values).unwrap();
            cox.survival_function_into(&x, &mut curves).unwrap();
            rsf.predict_into(&x, &mut values).unwrap();
            rsf.cumulative_hazard_into(&x, &mut curves).unwrap();
            als.recommend_into(3, &[1, 2], &mut item_scores, &mut top)
                .unwrap();
            als.similar_into(3, &mut item_scores, &mut top).unwrap();
            hw.forecast_into(&mut horizon);
            gf.forecast_into(&hist, None, &mut horizon).unwrap();
        };
        run(); // warm up the thread pool
        assert_eq!(allocations(&mut run), 0, "n = {n}");
    }
}

#[test]
fn metrics_never_allocate() {
    use ferrostat::metrics::{self as m, Average};
    let t: Vec<usize> = (0..10_000).map(|i| i % 3).collect();
    let p: Vec<usize> = (0..10_000).map(|i| (i * 7) % 3).collect();
    let b: Vec<usize> = (0..10_000).map(|i| i % 2).collect();
    let s = data(10_000);
    let mut scratch = vec![0usize; 10_000];
    let mut cm = vec![0u64; 9];
    assert_no_alloc!(
        m::accuracy(&t, &p),
        m::precision_recall_f1(&t, &p, Average::Macro),
        m::precision_recall_f1(&t, &p, Average::Weighted),
        m::confusion_matrix_into(&t, &p, 3, &mut cm),
        m::roc_auc_with(&b, &s, &mut scratch),
        m::mae(&s, &s),
        m::r2(&s, &s),
    );
}

#[test]
fn training_steps_on_a_tape_never_allocate() {
    use ferrostat::tensor::{Conv2d, Pool2d, Tape, Tensor};
    let mut rng = Rng::seed_from_u64(4);
    let mut tape = Tape::<f32>::new();
    let w1 = tape
        .param(Tensor::randn(&[32, 64], &mut rng).unwrap())
        .unwrap();
    let b1 = tape.param(Tensor::zeros(&[64]).unwrap()).unwrap();
    let w2 = tape
        .param(Tensor::randn(&[64, 10], &mut rng).unwrap())
        .unwrap();
    let k = tape
        .param(Tensor::randn(&[4, 2, 3, 3], &mut rng).unwrap())
        .unwrap();
    let x = Tensor::<f32>::randn(&[2000, 32], &mut rng).unwrap();
    let img = Tensor::<f32>::randn(&[8, 2, 16, 16], &mut rng).unwrap();
    let y: Vec<usize> = (0..2000).map(|i| i % 10).collect();
    let step = |tape: &mut Tape<f32>| {
        tape.reset();
        let xv = tape.input(&x).unwrap();
        let h = tape.matmul(xv, w1).unwrap();
        let h = tape.add(h, b1).unwrap();
        let h = tape.gelu(h).unwrap();
        let h = tape.layer_norm(h, 1e-5).unwrap();
        let o = tape.matmul(h, w2).unwrap();
        let l1 = tape.cross_entropy(o, &y).unwrap();
        let iv = tape.input(&img).unwrap();
        let c = tape.conv2d(iv, k, Conv2d::default()).unwrap();
        let c = tape.relu(c).unwrap();
        let c = tape.max_pool2d(c, Pool2d::new(2)).unwrap();
        let s = tape.softmax(c, 3).unwrap();
        let l2 = tape.mean_all(s).unwrap();
        let l = tape.add(l1, l2).unwrap();
        tape.zero_grad();
        tape.backward(l).unwrap();
        for p in [w1, b1, w2, k] {
            let (v, g) = tape.param_mut(p).unwrap();
            if let Some(g) = g {
                for (a, b) in v.iter_mut().zip(g) {
                    *a -= 0.01 * b;
                }
            }
        }
    };
    step(&mut tape);
    step(&mut tape);
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn indexing_ordering_and_convolution_steps_never_allocate() {
    use ferrostat::tensor::{Conv1d, Conv3d, Tape, Tensor};
    let mut rng = Rng::seed_from_u64(9);
    let mut tape = Tape::<f32>::new();
    let w = tape
        .param(Tensor::randn(&[8, 16], &mut rng).unwrap())
        .unwrap();
    let k1 = tape
        .param(Tensor::randn(&[4, 2, 3], &mut rng).unwrap())
        .unwrap();
    let k3 = tape
        .param(Tensor::randn(&[2, 1, 2, 2, 2], &mut rng).unwrap())
        .unwrap();
    let step = |tape: &mut Tape<f32>| {
        tape.reset();
        let (s, p) = tape.sort(w, 1, true).unwrap();
        let (t, _) = tape.topk(s, 4, 1, true).unwrap();
        let g = tape.gather(w, 1, p).unwrap();
        let c = tape.cumsum(g, 1).unwrap();
        let l = tape.logcumsumexp(c, 0).unwrap();
        let (m, _) = tape.cummax(l, 1).unwrap();
        let e = tape.exp2(m).unwrap();
        let cond = tape.greater(e, w).unwrap();
        let wh = tape.where_(cond, w, g).unwrap();
        let pd = tape.pad(wh, &[(1, 1), (2, 0)], 0.0).unwrap();
        let fl = tape.flip(pd, &[1]).unwrap();
        let sl = tape.slice(fl, &[(1, 9), (0, 16)]).unwrap();
        let un = tape.unfold(sl, 1, 4, 4).unwrap();
        let v = tape.var(un, 2, false).unwrap();
        let mn = tape.min(v, 1, false).unwrap();
        let x1 = tape.reshape(w, &[4, 2, 16]).unwrap();
        let c1 = tape.conv1d(x1, k1, Conv1d::new(1, 1)).unwrap();
        let x3 = tape.reshape(w, &[1, 1, 2, 4, 16]).unwrap();
        let c3 = tape.conv3d(x3, k3, Conv3d::new(1, 1)).unwrap();
        let st = tape.stack(&[t, t], 0).unwrap();
        let a = tape.sum_all(mn).unwrap();
        let b = tape.mean_all(c1).unwrap();
        let c = tape.mean_all(c3).unwrap();
        let d = tape.mean_all(st).unwrap();
        let ab = tape.add(a, b).unwrap();
        let cd = tape.add(c, d).unwrap();
        let loss = tape.add(ab, cd).unwrap();
        tape.zero_grad();
        tape.backward(loss).unwrap();
    };
    step(&mut tape);
    step(&mut tape);
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn linear_algebra_and_fourier_steps_never_allocate() {
    use ferrostat::tensor::{Tape, Tensor};
    let mut rng = Rng::seed_from_u64(10);
    let mut tape = Tape::<f64>::new();
    let a = tape
        .param(Tensor::randn(&[3, 6, 6], &mut rng).unwrap())
        .unwrap();
    let b = tape
        .param(Tensor::randn(&[6, 2], &mut rng).unwrap())
        .unwrap();
    let step = |tape: &mut Tape<f64>| {
        tape.reset();
        let at = tape.transpose(a, 1, 2).unwrap();
        let spd = tape.matmul(a, at).unwrap();
        let x = tape.solve(a, b).unwrap();
        let tri = tape.triangular_solve(a, b, true).unwrap();
        let l = tape.cholesky(spd).unwrap();
        let inv = tape.inv(a).unwrap();
        let det = tape.det(a).unwrap();
        let (_, logabs) = tape.slogdet(a).unwrap();
        let (q, r) = tape.qr(a).unwrap();
        let (w, v) = tape.eigh(spd).unwrap();
        let (u, sv, vh) = tape.svd(a).unwrap();
        let c = tape.reshape(b, &[6, 2]).unwrap();
        let f = tape.fft(c, 0).unwrap();
        let fi = tape.ifft(f, 0).unwrap();
        let rf = tape.rfft(a, 2).unwrap();
        let ir = tape.irfft(rf, 2, Some(6)).unwrap();
        let rs = tape.reshape(b, &[3, 2, 2]).unwrap();
        let ir5 = tape.irfft(rs, 1, Some(5)).unwrap();
        let parts = [
            x, tri, l, inv, det, logabs, q, r, w, v, u, sv, vh, fi, ir, ir5,
        ];
        let mut loss = tape.mean_all(parts[0]).unwrap();
        for &p in &parts[1..] {
            let m = tape.mean_all(p).unwrap();
            loss = tape.add(loss, m).unwrap();
        }
        tape.zero_grad();
        tape.backward(loss).unwrap();
    };
    step(&mut tape);
    step(&mut tape);
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn checkpoint_vmap_and_scan_steps_never_allocate() {
    use ferrostat::tensor::{Tape, Tensor, Var};
    fn block(t: &mut Tape<f32>, v: &[Var]) -> ferrostat::Result<Var> {
        let h = t.matmul(v[0], v[1])?;
        t.tanh(h)
    }
    let mut rng = Rng::seed_from_u64(14);
    let mut tape = Tape::<f32>::new();
    let w = tape
        .param(Tensor::randn(&[8, 8], &mut rng).unwrap())
        .unwrap();
    let x = tape
        .param(Tensor::randn(&[6, 8], &mut rng).unwrap())
        .unwrap();
    let step = |tape: &mut Tape<f32>| {
        tape.reset();
        let c = tape.checkpoint(block, &[x, w]).unwrap();
        let m = tape
            .vmap(&[c], 0, |t, r| {
                let e = t.exp(r[0])?;
                t.sum_all(e)
            })
            .unwrap();
        let h0 = tape.input_fn(&[8], |_| 0.0).unwrap();
        let (h, _) = tape
            .scan(h0, &[x], 0, true, |t, h, xt| {
                let s = t.add(h, xt[0])?;
                let n = t.tanh(s)?;
                Ok((n, n))
            })
            .unwrap();
        let a = tape.sum_all(m).unwrap();
        let b = tape.sum_all(h).unwrap();
        let loss = tape.add(a, b).unwrap();
        tape.zero_grad();
        tape.backward(loss).unwrap();
    };
    // The buffers take a few steps to settle on their sizes.
    step(&mut tape);
    step(&mut tape);
    step(&mut tape);
    step(&mut tape);
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn graph_layer_and_group_norm_steps_never_allocate() {
    use ferrostat::nn::{GatConv, GcnConv, Graph, GroupNorm, Module, SageConv, Upsample};
    use ferrostat::tensor::{Tape, Tensor};
    let mut rng = Rng::seed_from_u64(15);
    let mut tape = Tape::<f32>::new();
    let n = 64;
    let src: Vec<usize> = (0..4 * n).map(|i| (i * 7 + 3) % n).collect();
    let dst: Vec<usize> = (0..4 * n).map(|i| (i * 13 + 1) % n).collect();
    let g = Graph::new(n, &src, &dst).unwrap();
    let gcn = GcnConv::new(&mut tape, 8, 8, &mut rng).unwrap();
    let mut sage = SageConv::new(&mut tape, 8, 8, &mut rng).unwrap();
    let mut gat = GatConv::new(&mut tape, 8, 4, 2, true, &mut rng).unwrap();
    let mut gn = GroupNorm::new(&mut tape, 2, 4).unwrap();
    let x = tape
        .param(Tensor::randn(&[n, 8], &mut rng).unwrap())
        .unwrap();
    let step =
        |tape: &mut Tape<f32>, sage: &mut SageConv, gat: &mut GatConv, gn: &mut GroupNorm| {
            tape.reset();
            let a = gcn.convolve(tape, &g, x).unwrap();
            let b = sage.convolve(tape, &g, a).unwrap();
            let c = gat.convolve(tape, &g, b).unwrap();
            let im = tape.reshape(c, &[4, 4, 4, 8]).unwrap();
            let im = gn.forward(tape, im).unwrap();
            let up = Upsample { factor: 2 }.forward(tape, im).unwrap();
            let loss = tape.mean_all(up).unwrap();
            tape.zero_grad();
            tape.backward(loss).unwrap();
        };
    step(&mut tape, &mut sage, &mut gat, &mut gn);
    step(&mut tape, &mut sage, &mut gat, &mut gn);
    assert_eq!(
        allocations(|| step(&mut tape, &mut sage, &mut gat, &mut gn)),
        0
    );
}

#[test]
fn neural_network_training_steps_never_allocate() {
    use ferrostat::nn::optim::Optimizer;
    use ferrostat::nn::{
        loss, Activation, BatchNorm, Cell as RnnCell, Dropout, Linear, Module, Recurrent,
        Sequential, TransformerBlock,
    };
    use ferrostat::tensor::{Tape, Tensor};
    let mut rng = Rng::seed_from_u64(6);
    let mut tape = Tape::<f32>::new();
    let mut mlp: Sequential<f32> = Sequential::new()
        .add(Linear::new(&mut tape, 16, 32, &mut rng).unwrap())
        .add(BatchNorm::new_1d(&mut tape, 32).unwrap())
        .add(Activation::Relu)
        .add(Dropout::new(0.1, 3).unwrap())
        .add(Linear::new(&mut tape, 32, 4, &mut rng).unwrap());
    let mut lstm = Recurrent::new(&mut tape, RnnCell::Lstm, 8, 8, 2, &mut rng).unwrap();
    let mut block = TransformerBlock::new(&mut tape, 8, 2, 16, &mut rng)
        .unwrap()
        .causal(true);
    let x = Tensor::<f32>::randn(&[5000, 16], &mut rng).unwrap();
    let seq = Tensor::<f32>::randn(&[64, 6, 8], &mut rng).unwrap();
    let y: Vec<usize> = (0..5000).map(|i| i % 4).collect();
    let rows: Vec<usize> = (0..256).map(|i| (i * 17) % 5000).collect();
    let targets: Vec<usize> = rows.iter().map(|&i| y[i]).collect();
    let mut opt = Optimizer::adamw(1e-3).clip_grad_norm(1.0);
    let mut step = |tape: &mut Tape<f32>| {
        tape.reset();
        let xb = tape.input_rows(&x, &rows).unwrap();
        let z = mlp.forward(tape, xb).unwrap();
        let l1 = loss::cross_entropy(tape, z, &targets, 0.1).unwrap();
        let s = tape.input(&seq).unwrap();
        let h = lstm.forward(tape, s).unwrap();
        let h = block.forward(tape, h).unwrap();
        let t = tape.input(&seq).unwrap();
        let l2 = loss::mse(tape, h, t).unwrap();
        let l = tape.add(l1, l2).unwrap();
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(tape).unwrap();
    };
    step(&mut tape);
    step(&mut tape);
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn text_encoding_and_bert_training_never_allocate() {
    use ferrostat::nn::optim::Optimizer;
    use ferrostat::tensor::Tape;
    use ferrostat::text::{build_vocab, Bert, BertConfig, Tokenizer};
    let texts: Vec<String> = (0..300)
        .map(|i| format!("Café number {i} wasn't GREAT, said 我们 user{}!", i % 7))
        .collect();
    let tok = Tokenizer::new(&build_vocab(&texts, 300).unwrap());
    let mut row = Vec::with_capacity(32);
    let mut rows = vec![0u32; texts.len() * 16];
    for t in &texts {
        row.clear();
        tok.encode_into(t, 32, &mut row);
    }
    tok.encode_batch(&texts, 16, &mut rows).unwrap();
    assert_eq!(
        allocations(|| {
            for t in &texts {
                row.clear();
                tok.encode_into(t, 32, &mut row);
            }
        }),
        0
    );
    assert_eq!(
        allocations(|| tok.encode_batch(&texts, 16, &mut rows).unwrap()),
        0
    );
    let mut rng = Rng::seed_from_u64(8);
    let mut tape = Tape::<f32>::new();
    let cfg = BertConfig {
        dim: 16,
        depth: 2,
        heads: 2,
        hidden: 32,
        max_len: 16,
        ..BertConfig::TINY
    };
    let mut bert = Bert::new(&mut tape, cfg, tok.len(), 2, &mut rng).unwrap();
    let ids = &rows[..8 * 16];
    let y = [0usize, 1, 0, 1, 1, 0, 0, 1];
    let mut opt = Optimizer::adamw(1e-3);
    let mut step = |tape: &mut Tape<f32>| {
        tape.reset();
        let z = bert.logits(tape, ids, 8).unwrap();
        let l = tape.cross_entropy(z, &y).unwrap();
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(tape).unwrap();
    };
    // The buffer pool settles within a few steps.
    for _ in 0..4 {
        step(&mut tape);
    }
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn audio_features_and_classifier_training_never_allocate() {
    use ferrostat::audio::{
        AudioClassifier, Clip, Complex, Fft, Mel, MelSpectrogram, Mfcc, RealFft,
    };
    use ferrostat::nn::optim::Optimizer;
    use ferrostat::tensor::Tape;
    let mut rng = Rng::seed_from_u64(9);
    let waves: Vec<f32> = (0..8 * 4000)
        .map(|_| (rng.standard_normal() * 0.3) as f32)
        .collect();
    for n in [400, 1009, 1024] {
        let f = Fft::new(n).unwrap();
        let mut x = vec![Complex::new(1.0, 0.5); n];
        let mut s = vec![Complex::default(); f.scratch_len()];
        assert_no_alloc!(
            f.forward(&mut x, &mut s).unwrap(),
            f.inverse(&mut x, &mut s).unwrap()
        );
        let r = RealFft::new(n).unwrap();
        let input = vec![0.25; n];
        let mut out = vec![Complex::default(); r.bins()];
        let mut s = vec![Complex::default(); r.scratch_len()];
        assert_no_alloc!(r.forward(&input, &mut out, &mut s).unwrap());
    }
    let cfg = Mel {
        mels: 32,
        fft: 256,
        hop: 128,
        ..Mel::new(8000)
    };
    let mut mel = MelSpectrogram::new(cfg).unwrap();
    let frames = cfg.frames(4000);
    let mut m = vec![0.0f32; 8 * 32 * frames];
    let mut c = vec![0.0f32; 8 * 13 * frames];
    let mfcc = Mfcc::new(32, 13).unwrap();
    mel.forward_into(&waves, 8, &mut m).unwrap();
    assert_no_alloc!(
        mel.forward_into(&waves, 8, &mut m).unwrap(),
        mfcc.forward_into(&m, 8, &mut c).unwrap()
    );
    let clip = Clip::new(waves[..4000].to_vec(), 8000).unwrap();
    let mut out = Vec::new();
    clip.resample_into(16000, &mut out).unwrap();
    let mut fitted = vec![0.0f32; 3000];
    assert_no_alloc!(
        clip.resample_into(16000, &mut out).unwrap(),
        clip.fit_into(&mut fitted)
    );
    let mut tape = Tape::<f32>::new();
    let mut net = AudioClassifier::new(&mut tape, 3, cfg, 0.125, &mut rng).unwrap();
    let y = [0usize, 1, 2, 0, 1, 2, 0, 1];
    let mut opt = Optimizer::adam(1e-3);
    let mut step = |tape: &mut Tape<f32>| {
        tape.reset();
        let z = net.forward(tape, &waves, 8).unwrap();
        let l = tape.cross_entropy(z, &y).unwrap();
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(tape).unwrap();
    };
    for _ in 0..4 {
        step(&mut tape);
    }
    assert_eq!(allocations(|| step(&mut tape)), 0);
}

#[test]
fn reinforcement_learning_agents_act_without_allocating() {
    use ferrostat::rl::{train_dqn, train_ppo, CartPole, Chain, DqnConfig, Env, Policy, PpoConfig};
    let cfg = PpoConfig {
        steps: 2048,
        ..PpoConfig::default()
    };
    let mut ppo = train_ppo(|_| CartPole::new(), &cfg, &mut |_, _| {}).unwrap();
    let mut chain = Chain::new(6);
    let dcfg = DqnConfig {
        steps: 600,
        start_after: 100,
        hidden: vec![16],
        ..DqnConfig::default()
    };
    let mut dqn = train_dqn(&mut chain, &dcfg, &mut |_, _| {}).unwrap();
    let mut env = CartPole::new();
    let mut obs = [0.0f32; 4];
    let mut cobs = [0.0f32; 6];
    env.reset(1, &mut obs);
    chain.reset(1, &mut cobs);
    ppo.act(&obs);
    dqn.act(&cobs);
    assert_eq!(
        allocations(|| {
            for _ in 0..100 {
                let a = ppo.act(&obs);
                if env.step(a, &mut obs).done {
                    env.reset(2, &mut obs);
                }
                let b = dqn.act(&cobs);
                if chain.step(b, &mut cobs).done {
                    chain.reset(2, &mut cobs);
                }
            }
        }),
        0
    );
}

#[test]
fn llm_decoding_sampling_and_lora_training_never_allocate() {
    use ferrostat::llm::{Decoder, Llm, LlmConfig, LoraConfig, Sampler};
    use ferrostat::nn::optim::Optimizer;
    use ferrostat::tensor::Tape;
    let cfg = LlmConfig {
        gemma: true,
        head_norms: true,
        window: 4,
        local_every: 2,
        attn_softcap: 20.0,
        final_softcap: 10.0,
        ..LlmConfig::tiny(100)
    };
    let mut tape = Tape::<f32>::new();
    let mut llm = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(4)).unwrap();
    llm.add_lora(&mut tape, LoraConfig::default()).unwrap();
    let mut dec = Decoder::<f32>::new(&llm, 64).unwrap();
    let mut sampler = Sampler::new(0.9, 20, 0.9, 1).unwrap();
    let mut out = Vec::with_capacity(64);
    let prompt = [3u32, 14, 15, 92, 65];
    let mut run = |dec: &mut Decoder<f32>, out: &mut Vec<u32>, tape: &Tape<f32>| {
        dec.reset();
        out.clear();
        dec.generate(tape, &llm, &prompt, 40, &mut sampler, None, out)
            .unwrap();
    };
    run(&mut dec, &mut out, &tape);
    assert_eq!(allocations(|| run(&mut dec, &mut out, &tape)), 0);
    let toks: Vec<u32> = (0..4 * 24).map(|i| (i * 37 % 100) as u32).collect();
    let learn: Vec<bool> = (0..toks.len()).map(|i| i % 24 > 8).collect();
    let mut opt = Optimizer::adamw(1e-3);
    let mut step = |tape: &mut Tape<f32>| {
        tape.reset();
        let l = llm.loss(tape, &toks, 4, Some(&learn)).unwrap();
        tape.zero_grad();
        tape.backward(l).unwrap();
        opt.step(tape).unwrap();
    };
    for _ in 0..4 {
        step(&mut tape);
    }
    assert_eq!(allocations(|| step(&mut tape)), 0);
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

#[test]
fn half_and_quantized_kernels_never_allocate() {
    use ferrostat::tensor::half::{self, Bf16, F16};
    use ferrostat::tensor::quant::{self, QMatrix, QScratch, QType};
    let (n, k, m) = (64, 1024, 40);
    let w: Vec<f32> = data(n * k).iter().map(|&v| v as f32).collect();
    let x: Vec<f32> = data(m * k).iter().map(|&v| v as f32).collect();
    let mut b16 = vec![Bf16::default(); w.len()];
    let mut f16 = vec![F16::default(); w.len()];
    let mut back = vec![0.0f32; w.len()];
    let mut out = vec![0.0f32; m * n];
    let mut scratch = QScratch::new();
    half::to_bf16(&w, &mut b16).unwrap();
    for qt in [QType::Q8_0, QType::Q4K, QType::Q6K] {
        let q = QMatrix::quantize(qt, &w, n, k).unwrap();
        let mut bytes = vec![0u8; qt.bytes(n * k).unwrap()];
        // Warm up: the scratch grows once per shape.
        quant::qmatmul(&x, m, &q, &mut out, &mut scratch).unwrap();
        quant::qmatmul(&x[..k], 1, &q, &mut out[..n], &mut scratch).unwrap();
        assert_no_alloc!(
            quant::qmatmul(&x, m, &q, &mut out, &mut scratch).unwrap(),
            quant::qmatmul(&x[..k], 1, &q, &mut out[..n], &mut scratch).unwrap(),
            quant::quantize(qt, &w, &mut bytes).unwrap(),
            quant::dequantize(qt, &bytes, &mut back).unwrap(),
            q.row_into(3, &mut back[..k]).unwrap(),
            half::to_bf16(&w, &mut b16).unwrap(),
            half::from_bf16(&b16, &mut back).unwrap(),
            half::to_f16(&w, &mut f16).unwrap(),
            half::from_f16(&f16, &mut back).unwrap()
        );
    }
}

/// One AdamW step on a softmax regression, on the lazy engine.
fn engine_step(
    g: &mut ferrostat::engine::Engine,
    [w, m, v, x, y]: [ferrostat::engine::Lazy; 5],
    step: u16,
    grads: &mut Vec<ferrostat::engine::Lazy>,
) -> ferrostat::Result<f32> {
    let at = g.mark();
    let o = g.matmul(x, w)?;
    let o = g.gelu(o)?;
    let l = g.cross_entropy(o, y)?;
    g.grad_into(l, &[w], grads)?;
    let d = grads[0];
    let m1 = g.mul_scalar(m, 0.9)?;
    let d1 = g.mul_scalar(d, 0.1)?;
    let m1 = g.add(m1, d1)?;
    let v1 = g.mul_scalar(v, 0.999)?;
    let d2 = g.mul(d, d)?;
    let d2 = g.mul_scalar(d2, 0.001)?;
    let v1 = g.add(v1, d2)?;
    let r = g.sqrt(v1)?;
    let r = g.add_scalar(r, 1e-8)?;
    let u = g.div(m1, r)?;
    // A rate that changes each step does not change the plan.
    let u = g.mul_scalar(u, 1e-2 / (1.0 + f32::from(step)))?;
    let w1 = g.sub(w, u)?;
    g.assign(w, w1)?;
    g.assign(m, m1)?;
    g.assign(v, v1)?;
    g.realize(&[l])?;
    let out = g.read(l)?[0];
    g.release(at)?;
    Ok(out)
}

#[test]
fn a_lazy_training_step_never_allocates_after_the_first() {
    let mut g = ferrostat::engine::Engine::new();
    // Small, so that the kernels run on this thread, whose allocations
    // are counted, and large, on the pool.
    for (n, k) in [(16, 8), (512, 256)] {
        let w = g.randn(1, &[k, 10]).unwrap();
        let x = g.randn(2, &[n, k]).unwrap();
        g.realize(&[w, x]).unwrap();
        let m = g.data(&vec![0.0; k * 10], &[k, 10]).unwrap();
        let v = g.data(&vec![0.0; k * 10], &[k, 10]).unwrap();
        let y: Vec<i32> = (0..10).cycle().take(n).collect();
        let y = g.data_i32(&y, &[n]).unwrap();
        let ts = [w, m, v, x, y];
        let mut grads = Vec::new();
        let first = engine_step(&mut g, ts, 0, &mut grads).unwrap();
        for i in 1..5 {
            engine_step(&mut g, ts, i, &mut grads).unwrap();
        }
        let count = allocations(|| {
            for i in 5..50 {
                engine_step(&mut g, ts, i, &mut grads).unwrap();
            }
        });
        assert_eq!(count, 0, "{n}x{k}");
        let last = engine_step(&mut g, ts, 50, &mut grads).unwrap();
        assert!(last < first);
    }
}

/// Every kind of kernel the CPU backend has beyond the elementwise ones, on
/// inputs that change from call to call.
fn engine_kernels(
    g: &mut ferrostat::engine::Engine,
    [x, w, q, seq, spd]: [ferrostat::engine::Lazy; 5],
    seed: u64,
    grads: &mut Vec<ferrostat::engine::Lazy>,
) -> ferrostat::Result<f32> {
    use ferrostat::engine::{Attention, DType, Window};
    let at = g.mark();
    // Convolution, pooling and a loss in half precision, with gradients.
    let c = g.conv(x, w, None, Window::default())?;
    let c = g.relu(c)?;
    let c = g.max_pool(c, &[2, 2], Window::default())?;
    let c = g.avg_pool(c, &[2, 2], Window::default())?;
    let c = g.cast(c, DType::BF16)?;
    let l0 = g.mean(c, &[])?;
    // Attention over products by quantized weights, scans and orders.
    let k = g.matmul_t(seq, q)?;
    let a = g.attention(k, k, k, Attention::default())?;
    let s = g.cumsum(a, 1)?;
    let (s, _) = g.cummax(s, 2)?;
    let e = g.logcumsumexp(s, 0)?;
    let (o, _) = g.sort(e, 1, true)?;
    let (t, _) = g.topk(o, 3, 2, true)?;
    let l1 = g.mean(t, &[])?;
    // Spectra and linear algebra.
    let f = g.rfft(seq, 1)?;
    let f = g.mul(f, f)?;
    let l2 = g.mean(f, &[])?;
    let r = g.cholesky(spd)?;
    let v = g.solve(spd, r)?;
    let (u, _) = g.qr(v)?;
    let d = g.det(spd)?;
    let l3 = g.mean(u, &[])?;
    let l3 = g.add(l3, d)?;
    let n = g.randn(seed, &[8, 8])?;
    let n = g.abs(n)?;
    let n = g.add_scalar(n, 1.0)?;
    let n = g.rand_gamma(seed, n)?;
    let l4 = g.mean(n, &[])?;
    let l0 = g.cast(l0, DType::F32)?;
    let mut l = l0;
    for x in [l1, l2, l3, l4] {
        l = g.add(l, x)?;
    }
    g.grad_into(l, &[x, w, seq, spd], grads)?;
    grads.push(l);
    g.realize(grads)?;
    let out = g.read(l)?[0];
    g.release(at)?;
    Ok(out)
}

#[test]
fn the_engines_kernels_never_allocate_after_the_first_run() {
    use ferrostat::tensor::quant::{QMatrix, QType};
    let mut g = ferrostat::engine::Engine::new();
    // Small, on this thread, and large enough for the pool.
    for (n, size, len, dim) in [(2, 8, 4, 8), (16, 32, 64, 64)] {
        let x = g.randn(1, &[n, 8, size, size]).unwrap();
        let w = g.randn(2, &[16, 8, 3, 3]).unwrap();
        let seq = g.randn(3, &[4, len, 256]).unwrap();
        let a = g.randn(4, &[dim, dim]).unwrap();
        let b = g.transpose(a).unwrap();
        let spd = g.matmul(a, b).unwrap();
        let spd = g.mul_scalar(spd, 1.0 / dim as f32).unwrap();
        let eye = g.eye(dim).unwrap();
        let spd = g.add(spd, eye).unwrap();
        g.realize(&[x, w, seq, spd]).unwrap();
        for qt in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            let v: Vec<f32> = (0..32 * 256).map(|i| (i as f32 * 0.37).sin()).collect();
            let q = QMatrix::quantize(qt, &v, 32, 256).unwrap();
            let q = g.quantized(&q).unwrap();
            let ts = [x, w, q, seq, spd];
            let mut grads = Vec::new();
            for i in 0..20 {
                assert!(engine_kernels(&mut g, ts, i, &mut grads)
                    .unwrap()
                    .is_finite());
            }
            let count = allocations(|| {
                for i in 20..40 {
                    engine_kernels(&mut g, ts, i, &mut grads).unwrap();
                }
            });
            assert_eq!(count, 0, "{n}x{size} {qt:?}");
        }
    }
}
