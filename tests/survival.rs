//! Survival analysis against lifelines 0.30 and brute-force references.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::Predict;
use ferrostat::random::Rng;
use ferrostat::survival::*;

const X: [f64; 240] = [
    0.001, 0.299, 0.0, -0.891, -0.455, 0.0, 0.06, 1.34, 0.0, -0.62, 0.49, 1.0, 0.105, -0.93, 0.0,
    0.695, -1.344, 0.0, -1.901, -1.29, 0.0, -0.235, -1.267, 1.0, 0.157, -0.187, 0.0, -0.539,
    -0.049, 1.0, -1.53, -0.478, 0.0, -0.809, 1.061, 0.0, -0.033, 0.884, 0.0, -0.112, 0.11, 1.0,
    -1.225, 0.076, 1.0, -1.547, 0.859, 1.0, -0.641, 2.0, 1.0, -1.199, 0.075, 1.0, -0.189, 0.683,
    0.0, 0.667, 1.439, 0.0, 0.203, -0.463, 1.0, -1.187, -0.579, 0.0, 0.899, 1.145, 0.0, -0.795,
    0.647, 0.0, -0.463, -0.097, 1.0, 0.689, -0.327, 0.0, -0.25, 1.524, 0.0, -0.304, 0.353, 0.0,
    -0.197, -1.114, 0.0, -0.444, 1.166, 1.0, -0.024, 0.668, 0.0, 1.052, -0.005, 1.0, -1.291, 0.347,
    0.0, -2.035, -0.304, 0.0, 0.164, 2.245, 0.0, -0.624, 0.205, 1.0, -0.176, -0.206, 1.0, 0.52,
    -1.034, 0.0, 0.035, -1.054, 1.0, -0.858, 0.972, 1.0, 0.089, -0.591, 0.0, -1.998, -1.131, 1.0,
    -2.129, 0.847, 0.0, 0.757, -0.845, 1.0, 0.131, -1.537, 1.0, 1.442, -0.066, 0.0, -0.16, -0.975,
    1.0, -0.543, -0.051, 0.0, -0.626, -1.278, 1.0, -0.154, 0.966, 1.0, -0.694, -0.327, 0.0, 0.008,
    -0.375, 0.0, -1.379, -0.807, 1.0, -0.671, -1.054, 1.0, 1.407, -1.454, 0.0, -0.632, -1.761, 1.0,
    -0.023, 0.071, 0.0, 0.455, -0.539, 0.0, -1.108, -1.216, 1.0, -0.507, 0.292, 0.0, -0.441,
    -0.508, 1.0, -0.302, -0.151, 1.0, 1.177, 0.681, 1.0, -0.564, -1.382, 1.0, 0.966, -0.141, 1.0,
    0.781, 0.831, 1.0, -0.456, 1.515, 0.0, 0.862, 0.494, 1.0, 1.879, 1.484, 0.0, -1.689, 0.817,
    0.0, -0.012, 0.84, 0.0, -2.11, 0.259, 1.0, -0.246, 0.039, 0.0, -1.513, -0.167, 0.0, -1.643,
    0.506, 0.0, 0.407, -0.989, 0.0, -0.999, -0.887, 1.0, -0.783, 0.356, 1.0, 2.025, -1.393, 1.0,
    -0.089, -0.014, 0.0,
];
const T: [f64; 80] = [
    10.0, 1.0, 9.0, 2.0, 6.0, 5.0, 14.0, 2.0, 12.0, 3.0, 7.0, 5.0, 7.0, 1.0, 13.0, 36.0, 11.0, 1.0,
    4.0, 3.0, 1.0, 3.0, 1.0, 11.0, 1.0, 2.0, 8.0, 2.0, 3.0, 10.0, 9.0, 1.0, 8.0, 9.0, 6.0, 27.0,
    5.0, 3.0, 8.0, 2.0, 13.0, 4.0, 5.0, 3.0, 5.0, 7.0, 4.0, 1.0, 1.0, 32.0, 13.0, 1.0, 7.0, 7.0,
    1.0, 5.0, 5.0, 4.0, 1.0, 41.0, 5.0, 4.0, 2.0, 1.0, 5.0, 3.0, 2.0, 2.0, 3.0, 13.0, 5.0, 11.0,
    8.0, 7.0, 13.0, 4.0, 4.0, 4.0, 3.0, 3.0,
];
const E: [bool; 80] = [
    false, true, false, true, true, true, true, true, true, false, true, false, false, true, true,
    false, true, true, false, true, true, true, true, false, false, true, false, false, true, true,
    false, true, false, true, false, false, true, true, true, true, true, false, false, true, true,
    true, true, false, true, true, false, false, false, false, true, true, true, true, true, false,
    true, true, true, true, false, true, false, true, false, false, true, false, true, true, false,
    false, true, true, true, false,
];

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} vs {b}");
}

#[test]
fn kaplan_meier_matches_lifelines() {
    let km = KaplanMeier::new().fit(&T, &E).unwrap();
    assert_eq!(&km.times()[..5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
    for (a, b) in km.survival().iter().zip([
        0.8750000000000007,
        0.7966417910447771,
        0.7021249683784475,
        0.6304795634418713,
        0.5228367111469177,
    ]) {
        close(*a, b, 1e-13);
    }
    for (a, b) in km.lower().iter().zip([
        0.7801346807901269,
        0.6895207210254205,
        0.5861815170782652,
        0.5105807651257394,
        0.4010030923965722,
    ]) {
        close(*a, b, 1e-12);
    }
    for (a, b) in km.upper().iter().zip([
        0.9307038870251328,
        0.8701960670449959,
        0.7912454354139149,
        0.728672400407938,
        0.6311506231204005,
    ]) {
        close(*a, b, 1e-12);
    }
    assert_eq!(km.median(), Some(7.0));
    assert_eq!(km.survival_at(0.5), 1.0);
    assert_eq!(km.survival_at(1.5), km.survival()[0]);
}

/// Harrell's C by checking every pair.
fn brute_c(time: &[f64], event: &[bool], risk: &[f64]) -> f64 {
    let (mut good, mut pairs) = (0.0, 0.0);
    for i in 0..time.len() {
        for j in 0..time.len() {
            if !event[i] || i == j {
                continue;
            }
            // i's event comes first: earlier time, or the same time and j censored.
            if time[i] < time[j] || (time[i] == time[j] && !event[j]) {
                pairs += 1.0;
                if risk[i] > risk[j] {
                    good += 1.0;
                } else if risk[i] == risk[j] {
                    good += 0.5;
                }
            }
        }
    }
    good / pairs
}

#[test]
fn concordance_matches_lifelines_and_brute_force() {
    let x = Matrix::from_vec(80, 3, X.to_vec()).unwrap();
    let risk: Vec<f64> = (0..80)
        .map(|i| 0.3 * x[(i, 0)] - 0.2 * x[(i, 1)] + 0.5 * x[(i, 2)])
        .collect();
    close(
        concordance_index(&T, &E, &risk).unwrap(),
        0.7273156899810964,
        1e-14,
    );
    // Heavy ties in times and risks.
    let mut rng = Rng::seed_from_u64(3);
    for _ in 0..20 {
        let n = 300;
        let time: Vec<f64> = (0..n).map(|_| rng.below(15).unwrap() as f64).collect();
        let event: Vec<bool> = (0..n).map(|_| rng.below(3).unwrap() > 0).collect();
        let risk: Vec<f64> = (0..n).map(|_| rng.below(10).unwrap() as f64).collect();
        assert_eq!(
            concordance_index(&time, &event, &risk).unwrap(),
            brute_c(&time, &event, &risk)
        );
    }
}

#[test]
fn cox_matches_lifelines() {
    let x = Matrix::from_vec(80, 3, X.to_vec()).unwrap();
    let m = CoxPh::new().fit(&x, &T, &E).unwrap();
    assert!(m.iterations().1);
    for (a, b) in
        m.coefficients()
            .iter()
            .zip([0.5657854144061506, -0.5077148614602678, 0.6350266540920257])
    {
        close(*a, b, 1e-12);
    }
    for (a, b) in m.standard_errors().iter().zip([
        0.16473799769645395,
        0.17435739640534842,
        0.29514261169686345,
    ]) {
        close(*a, b, 1e-10);
    }
    for (a, b) in m.p_values().iter().zip([
        0.0005937443252240683,
        0.0035921414968798694,
        0.03142945685481207,
    ]) {
        close(*a, b, 1e-9);
    }
    close(m.log_likelihood(), -165.0535079348923, 1e-10);
    close(m.concordance(), 0.7329867674858223, 1e-12);
    assert!(m.null_log_likelihood() < m.log_likelihood());
    // Breslow's baseline in Efron's form (R's survfit after an Efron fit;
    // lifelines reports plain Breslow), checked against a direct
    // computation at lifelines' coefficients.
    let efron = [
        0.09871089930630139,
        0.17046593289168593,
        0.2740831177491848,
        0.37442034077406305,
        0.5713793388671994,
    ];
    for (a, b) in m.baseline_cumulative_hazard().iter().zip(efron) {
        close(*a, b, 1e-12);
    }
    // Survival curves are exp(−H₀·risk), and decrease.
    let mut s = Matrix::zeros(80, m.event_times().len());
    m.survival_function_into(&x, &mut s).unwrap();
    let risk = m.predict(&x).unwrap();
    for i in 0..80 {
        let row = s.row(i);
        assert!(row.windows(2).all(|w| w[1] <= w[0]));
        close(
            row[0],
            (-m.baseline_cumulative_hazard()[0] * risk[i]).exp(),
            1e-14,
        );
        close(m.survival_at(x.row(i), 3.5).unwrap(), row[2], 1e-14);
    }
}

#[test]
fn cox_handles_constant_columns_penalties_and_bad_input() {
    let mut v = X.to_vec();
    for i in 0..80 {
        v[i * 3 + 1] = 2.0; // constant
    }
    let x = Matrix::from_vec(80, 3, v).unwrap();
    let m = CoxPh::new().fit(&x, &T, &E).unwrap();
    assert_eq!(m.coefficients()[1], 0.0);
    assert_eq!(m.p_values()[1], 1.0);
    let ridge = CoxPh::new().l2(5.0).fit(&x, &T, &E).unwrap();
    assert!(ridge.coefficients()[0].abs() < m.coefficients()[0].abs());
    assert!(CoxPh::new().l2(-1.0).fit(&x, &T, &E).is_err());
    assert!(CoxPh::new().fit(&x, &T[..10], &E[..10]).is_err());
    assert!(CoxPh::new().fit(&x, &T, &[false; 80]).is_err());
    let mut bad = T;
    bad[0] = -1.0;
    assert!(CoxPh::new().fit(&x, &bad, &E).is_err());
    bad[0] = f64::NAN;
    assert!(KaplanMeier::new().fit(&bad, &E).is_err());
    assert!(concordance_index(&T, &E, &[0.0; 3]).is_err());
}

fn synthetic(n: usize, seed: u64) -> (Matrix, Vec<f64>, Vec<bool>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, 4);
    rng.fill_standard_normal(x.as_mut_slice());
    let mut time = vec![0.0; n];
    let mut event = vec![false; n];
    for i in 0..n {
        let r = x.row(i);
        // A non-linear hazard: interaction and a threshold.
        let eta = 0.8 * r[0] * r[1] + if r[2] > 0.5 { 1.0 } else { 0.0 };
        let t = -rng.next_f64().max(1e-300).ln() * (-eta).exp();
        let c = -rng.next_f64().max(1e-300).ln() * 2.0;
        time[i] = (t.min(c) * 20.0).ceil();
        event[i] = t <= c;
    }
    (x, time, event)
}

#[test]
fn random_survival_forest_is_consistent_and_deterministic() {
    let (x, time, event) = synthetic(2_000, 4);
    let fit = || {
        RandomSurvivalForest::new(50)
            .fit(&x, &time, &event, &mut Rng::seed_from_u64(9))
            .unwrap()
    };
    let f = fit();
    assert!(f.oob_concordance() > 0.6, "{}", f.oob_concordance());
    let one = looma::with_max_threads(1, fit);
    assert!(f == one);
    let k = f.event_times().len();
    let mut h = Matrix::zeros(2_000, k);
    f.cumulative_hazard_into(&x, &mut h).unwrap();
    let risk = f.predict(&x).unwrap();
    for i in 0..2_000 {
        let row = h.row(i);
        assert!(row.windows(2).all(|w| w[1] >= w[0]));
        close(row.iter().sum::<f64>(), risk[i], 1e-12);
    }
    let mut s = Matrix::zeros(2_000, k);
    f.survival_function_into(&x, &mut s).unwrap();
    close(s[(7, 3)], (-h[(7, 3)]).exp(), 1e-15);
    // The forest finds the interaction a Cox model cannot.
    let cox = CoxPh::new().fit(&x, &time, &event).unwrap();
    assert!(f.oob_concordance() > cox.concordance());
    assert!(RandomSurvivalForest::new(0)
        .fit(&x, &time, &event, &mut Rng::seed_from_u64(1))
        .is_err());
}

#[test]
fn cox_on_many_rows_does_not_depend_on_the_thread_count() {
    let (x, time, event) = synthetic(100_000, 5);
    let fit = || CoxPh::new().fit(&x, &time, &event).unwrap();
    let many = fit();
    let one = looma::with_max_threads(1, fit);
    assert!(many == one);
    assert!(many.iterations().1);
}
