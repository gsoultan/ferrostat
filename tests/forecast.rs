//! Forecasting against mimir (run on the same series) and exact
//! references.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::excessive_precision
)]

use ferrostat::forecast::*;
use ferrostat::linalg::Matrix;
use ferrostat::random::Rng;

/// mimir's float32 series.
const SERIES: [f32; 120] = [
    48.828735, 53.596157, 58.685074, 59.90721, 57.605095, 55.681416, 52.681606, 47.774483,
    46.417336, 43.764507, 47.541782, 50.749172, 52.584927, 58.87833, 61.06206, 61.99821, 62.210804,
    58.723743, 55.043186, 51.28771, 47.65907, 47.06835, 48.83705, 53.027374, 57.667545, 61.540665,
    65.79109, 65.37021, 64.707756, 62.55951, 60.349876, 53.899223, 51.319447, 53.113167, 54.061382,
    55.851128, 60.757298, 64.240814, 67.38131, 68.40704, 69.9521, 65.67377, 61.592293, 57.566753,
    57.168976, 54.97098, 57.92898, 58.633938, 64.45409, 69.38124, 73.18784, 74.07502, 71.6782,
    70.08015, 65.74847, 61.038204, 59.815968, 58.22159, 59.946445, 64.616234, 66.97617, 71.17644,
    76.76696, 77.97642, 76.25955, 74.09325, 69.82981, 66.322586, 62.26628, 63.32187, 65.48613,
    66.17485, 72.68262, 75.257126, 78.83111, 81.079865, 80.930824, 78.05825, 73.75133, 68.729904,
    66.39552, 65.072556, 67.44419, 71.21318, 75.74991, 78.32513, 82.76408, 85.11014, 84.76586,
    81.268005, 78.39942, 74.69044, 69.87282, 71.13824, 72.28015, 73.07857, 79.37858, 82.10198,
    87.19207, 88.49126, 87.28868, 85.04675, 81.21751, 75.839905, 75.10382, 74.06008, 73.89334,
    79.21863, 83.802086, 86.77893, 88.51695, 89.88128, 89.94486, 88.49771, 85.07245, 80.88988,
    77.95842, 76.322044, 77.968666, 80.50014,
];
const DEMAND: [f64; 80] = [
    0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0,
    3.0, 0.0, 4.0, 0.0, 0.0, 4.0, 3.0, 0.0, 5.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 2.0, 0.0, 0.0,
    4.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 5.0, 4.0, 0.0, 0.0, 0.0,
    0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 2.0,
];

fn series() -> Vec<f64> {
    SERIES.iter().map(|&v| f64::from(v)).collect()
}

#[test]
fn holt_winters_does_at_least_as_well_as_mimir() {
    let s = series();
    let ours = HoltWinters::new().season(12).fit(&s).unwrap();
    // mimir's parameters on the same series.
    let mimir = HoltWinters::new()
        .season(12)
        .params(
            0.053086419753086408,
            0.090740740740740747,
            0.51851851851851849,
            1.0,
        )
        .fit(&s)
        .unwrap();
    assert!(
        ours.sse() <= mimir.sse() * (1.0 + 1e-12),
        "{} > {}",
        ours.sse(),
        mimir.sse()
    );
    // Coordinate-wise stationary: no parameter step of 1e-6 lowers the SSE.
    let p = ours.params();
    let (lo, hi) = ([0.01, 0.0, 0.0, 0.8], [0.99, 0.5, 0.99, 1.0]);
    for i in 0..4 {
        for d in [-1e-6, 1e-6] {
            let mut q = p;
            q[i] = (q[i] + d).clamp(lo[i], hi[i]);
            let e = HoltWinters::new()
                .season(12)
                .params(q[0], q[1], q[2], q[3])
                .fit(&s)
                .unwrap()
                .sse();
            assert!(e >= ours.sse() * (1.0 - 1e-12), "param {i} {d}");
        }
    }
    // mimir's forecast from its parameters (float32 there).
    let fc = mimir.forecast(3).unwrap();
    for (a, b) in fc.iter().zip([86.64951, 89.525505, 92.718475]) {
        assert!((a - b).abs() < 1e-3 * b, "{a} vs {b}");
    }
    // mimir's held-out errors at its parameters.
    let (err, naive) = mimir.errors();
    assert!((err - 0.013647597992341646).abs() < 1e-5);
    assert!((naive - 0.045807957649230957).abs() < 1e-6);
}

#[test]
fn holt_winters_recursion_is_exact() {
    // Hand recursion with fixed parameters and no season.
    let s = [3.0, 5.0, 4.0, 6.0, 7.0, 6.5];
    let (a, b, ph) = (0.5, 0.2, 0.9);
    let m = HoltWinters::new().params(a, b, 0.0, ph).fit(&s).unwrap();
    let k = s.iter().map(|v: &f64| v.abs()).sum::<f64>() / 6.0;
    let (mut l, mut t) = (s[0] / k, 0.0);
    for &v in &s {
        let v = v / k;
        let l0 = l;
        l = a * v + (1.0 - a) * (l0 + ph * t);
        t = b * (l - l0) + (1.0 - b) * ph * t;
    }
    let f = m.forecast(2).unwrap();
    assert!((f[0] - (l + ph * t) * k).abs() < 1e-12);
    assert!((f[1] - (l + (ph + ph * ph) * t) * k).abs() < 1e-12);
    assert!(HoltWinters::new().season(1).fit(&s).is_err());
    assert!(HoltWinters::new().season(4).fit(&s).is_err());
    assert!(HoltWinters::new()
        .params(0.0, 0.0, 0.0, 1.0)
        .fit(&s)
        .is_err());
    assert!(HoltWinters::new().fit(&[1.0, f64::NAN, 2.0]).is_err());
}

#[test]
fn croston_matches_mimir() {
    let m = Croston::new().fit(&DEMAND).unwrap();
    assert_eq!(m.method(), CrostonMethod::Sba);
    assert_eq!(m.params(), (0.02, 0.02));
    assert!((m.rate() - 1.04491377).abs() < 1e-6);
    let (err, naive) = m.errors();
    assert!((err - 0.86544079454327105).abs() < 1e-6);
    assert!((naive - 0.81395345226760463).abs() < 1e-6);
    assert!(Croston::is_sparse(&DEMAND));
    let tsb = Croston::new()
        .method(CrostonMethod::Tsb)
        .fit(&DEMAND)
        .unwrap();
    assert_eq!(tsb.method(), CrostonMethod::Tsb);
    assert!(Croston::new().fit(&[0.0, 1.0, 0.0]).is_err());
    assert!(Croston::new().fit(&[0.0, 1.0, -1.0, 2.0]).is_err());
}

#[test]
fn events_and_calendar() {
    assert_eq!(civil_day(1970, 1, 1), 0);
    assert_eq!(civil_day(2000, 3, 1), 11_017);
    assert_eq!(civil_day(1969, 12, 31), -1);
    let leb = civil_day(2024, 4, 10);
    let days = [
        leb - 15,
        leb - 14,
        leb,
        leb + 7,
        leb + 8,
        civil_day(2024, 12, 11),
    ];
    let cols = event_columns(&days, &[Event::lebaran(), Event::harbolnas()]).unwrap();
    assert_eq!(
        cols.as_slice(),
        &[
            NOT_NEAR, NOT_NEAR, -14.0, NOT_NEAR, 0.0, NOT_NEAR, 7.0, NOT_NEAR, NOT_NEAR, NOT_NEAR,
            NOT_NEAR, -1.0
        ]
    );
}

#[test]
fn reconciliation_is_the_weighted_projection() {
    // 0 is the total; 1 and 2 regions; 3, 4 under 1 and 5, 6, 7 under 2.
    let h = Hierarchy::new(&[
        None,
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(2),
        Some(2),
    ])
    .unwrap();
    assert_eq!(h.leaves(), &[3, 4, 5, 6, 7]);
    let mut rng = Rng::seed_from_u64(1);
    let mut f = Matrix::zeros(8, 3);
    rng.fill_standard_normal(f.as_mut_slice());
    // S: nodes × leaves.
    let mut s = Matrix::zeros(8, 5);
    for (l, &leaf) in h.leaves().iter().enumerate() {
        s[(leaf, l)] = 1.0;
    }
    for l in 0..5 {
        s[(0, l)] = 1.0;
    }
    s[(1, 0)] = 1.0;
    s[(1, 1)] = 1.0;
    for l in 2..5 {
        s[(2, l)] = 1.0;
    }
    let var = [4.0, 2.0, 3.0, 1.0, 1.5, 0.5, 0.7, 0.9];
    for (method, w) in [
        (Reconciliation::Ols, [1.0; 8]),
        (
            Reconciliation::Structural,
            [0.2, 0.5, 1.0 / 3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ),
        (Reconciliation::MinT, var.map(|v| 1.0 / v)),
    ] {
        let r = h.reconcile(&f, method, Some(&var)).unwrap();
        // Dense: S (Sᵀ W S)⁻¹ Sᵀ W ŷ.
        let mut a = Matrix::zeros(5, 5);
        for p in 0..5 {
            for q in 0..5 {
                a[(p, q)] = (0..8).map(|i| s[(i, p)] * w[i] * s[(i, q)]).sum();
            }
        }
        for step in 0..3 {
            let rhs: Vec<f64> = (0..5)
                .map(|p| (0..8).map(|i| s[(i, p)] * w[i] * f[(i, step)]).sum())
                .collect();
            let b = a.solve(&rhs).unwrap();
            for i in 0..8 {
                let e: f64 = (0..5).map(|p| s[(i, p)] * b[p]).sum();
                assert!((r[(i, step)] - e).abs() < 1e-12, "{method:?}");
            }
            // Coherent.
            assert!((r[(0, step)] - r[(1, step)] - r[(2, step)]).abs() < 1e-12);
        }
    }
    let bu = h.reconcile(&f, Reconciliation::BottomUp, None).unwrap();
    assert_eq!(bu[(3, 0)], f[(3, 0)]);
    assert!((bu[(0, 1)] - (3..8).map(|i| f[(i, 1)]).sum::<f64>()).abs() < 1e-12);
    let leaves = Matrix::from_vec(5, 2, (0..10).map(f64::from).collect()).unwrap();
    let sums = h.sum(&leaves).unwrap();
    assert_eq!(sums.row(0), &[20.0, 25.0]);
    assert!(h.reconcile(&f, Reconciliation::MinT, None).is_err());
    assert!(Hierarchy::new(&[Some(1), Some(0)]).is_err());
}

#[test]
fn global_forecaster_beats_naive_and_is_deterministic() {
    let mut rng = Rng::seed_from_u64(4);
    let series: Vec<Vec<f64>> = (0..30)
        .map(|i| {
            let level = 10.0 + i as f64;
            (0..200)
                .map(|t| {
                    level * (1.0 + 0.3 * (2.0 * std::f64::consts::PI * t as f64 / 7.0).sin())
                        + 0.3 * rng.standard_normal()
                })
                .collect()
        })
        .collect();
    let fit = || {
        GlobalForecaster::new()
            .season(7)
            .fit(&series, None, &mut Rng::seed_from_u64(1))
            .unwrap()
    };
    let m = fit();
    let (err, naive) = m.errors();
    assert!(err < naive, "{err} vs {naive}");
    assert!(m == looma::with_max_threads(1, fit));
    let f = m.forecast(&series[3], None, 7).unwrap();
    let truth: Vec<f64> = (200..207)
        .map(|t| 13.0 * (1.0 + 0.3 * (2.0 * std::f64::consts::PI * t as f64 / 7.0).sin()))
        .collect();
    for (a, b) in f.iter().zip(&truth) {
        assert!((a - b).abs() < 1.0, "{a} vs {b}");
    }
    assert!(m.variance(&series[3], None, 10).unwrap() < 1.0);
    // Inputs: a random promotion flag that adds 5.
    let on: Vec<Vec<bool>> = (0..10)
        .map(|_| (0..150).map(|_| rng.below(8).unwrap() == 0).collect())
        .collect();
    let flags: Vec<Matrix> = on
        .iter()
        .map(|o| {
            Matrix::from_vec(150, 1, o.iter().map(|&b| f64::from(u8::from(b))).collect()).unwrap()
        })
        .collect();
    let promo: Vec<Vec<f64>> = on
        .iter()
        .map(|o| {
            o.iter()
                .map(|&b| 20.0 + if b { 5.0 } else { 0.0 } + 0.1 * rng.standard_normal())
                .collect()
        })
        .collect();
    let pm = GlobalForecaster::new()
        .lags(14)
        .fit(&promo, Some(&flags), &mut Rng::seed_from_u64(1))
        .unwrap();
    let next = Matrix::from_vec(2, 1, vec![1.0, 0.0]).unwrap();
    let out = pm.forecast(&promo[0], Some(&next), 2).unwrap();
    assert!(out[0] - out[1] > 3.0, "{out:?}");
    assert!(pm.forecast(&promo[0], None, 2).is_err());
    assert!(m.forecast(&series[0][..5], None, 2).is_err());
}

/// Every day from 1890 to 2110 is in the step whose days it is among, and the
/// steps begin where the calendar says.
#[test]
fn periods_follow_the_calendar() {
    let (from, to) = (civil_day(1890, 1, 1), civil_day(2110, 1, 1));
    for day in from..to {
        let (year, month, of_month) = civil_date(day);
        assert_eq!(civil_day(year, month, of_month), day);
        // The first of January 1970 was a Thursday, 3 days after a Monday.
        let monday = (day + 3).rem_euclid(7) == 0;
        let first = of_month == 1;
        let begins = [
            true,
            monday,
            first,
            first && month % 3 == 1,
            first && month % 6 == 1,
            first && month == 1,
        ];
        for (p, begins) in Period::ALL.into_iter().zip(begins) {
            let step = p.step(day);
            let start = p.first_day(step);
            assert!((start..start + p.days(step)).contains(&day), "{p:?} {day}");
            assert_eq!(start == day, begins, "{p:?} {day}");
            assert_eq!(p.step(day - 1), step - i64::from(begins), "{p:?} {day}");
        }
    }
    assert!(Period::ALL.iter().all(|p| p.step(0) == 0));
    for far in [i64::MIN, i64::MAX] {
        for p in Period::ALL {
            assert!(p.days(p.step(far)) >= 0 && p.days(far) >= 0);
        }
    }
}

#[test]
fn periods_are_told_from_the_gaps_between_days() {
    for p in Period::ALL {
        let mut days: Vec<i64> = (600..640).map(|s| p.first_day(s) + 1).collect();
        // A step left out, days given twice, and in any order.
        days.remove(7);
        days.extend_from_within(3..9);
        days.reverse();
        assert_eq!(Period::between(&days).unwrap(), Some(p));
    }
    assert_eq!(Period::between(&[5, 5]).unwrap(), None);
    assert_eq!(Period::between(&[]).unwrap(), None);
}

#[test]
fn totals_leave_out_periods_that_are_not_whole() {
    let day = |m, d| civil_day(2026, m, d);
    let days = [
        day(1, 20),
        day(2, 1),
        day(2, 28),
        day(4, 1),
        day(5, 1),
        day(5, 9),
    ];
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let of = |p: Period, from, to| p.totals(&days, &values, from, to).unwrap();
    // January and May are not whole, and March is empty.
    let february = Period::Month.step(day(2, 1));
    let months = of(Period::Month, day(1, 20), day(5, 10));
    assert_eq!(months, (february, vec![5.0, 0.0, 4.0]));
    let all = of(Period::Month, day(1, 1), day(6, 1));
    assert_eq!(all, (february - 1, vec![1.0, 5.0, 0.0, 4.0, 11.0]));
    let quarter = Period::Quarter.step(day(1, 1));
    assert_eq!(
        of(Period::Quarter, day(1, 1), day(5, 10)),
        (quarter, vec![6.0])
    );
    assert_eq!(of(Period::Year, day(1, 1), day(5, 10)).1, []);
    assert_eq!(of(Period::Year, day(5, 10), day(1, 1)).1, []);
    let short = Period::Day.totals(&days, &values[..3], 0, 9);
    assert!(short.is_err());
    assert!(Period::Day.totals(&[1], &[f64::NAN], 0, 9).is_err());
}

#[test]
fn events_are_shared_among_the_periods_they_fall_in() {
    let events = [Event::lebaran(), Event::harbolnas()];
    // From 7 March to 28 March 2026, and from 24 February to 17 March 2027.
    let first = Period::Month.step(civil_day(2026, 1, 1));
    let s = event_shares(Period::Month, first, 24, &events).unwrap();
    let lebaran: Vec<f64> = (0..24).map(|i| s[(i, 0)]).collect();
    let mut want = vec![0.0; 24];
    (want[2], want[13], want[14]) = (1.0, 5.0 / 22.0, 17.0 / 22.0);
    assert_eq!(lebaran, want);
    assert_eq!((s[(11, 1)], s[(23, 1)]), (1.0, 1.0));
    for p in Period::ALL {
        // Whatever the steps, each date counts once.
        let first = p.step(civil_day(2020, 1, 1));
        let n = (p.step(civil_day(2025, 1, 1)) - first) as usize;
        let s = event_shares(p, first, n, &events).unwrap();
        for j in 0..2 {
            let sum: f64 = (0..n).map(|i| s[(i, j)]).sum();
            assert!((sum - 5.0).abs() < 1e-9, "{p:?}: {sum}");
        }
    }
    let odd = Event {
        before: -1,
        ..Event::lebaran()
    };
    assert!(event_shares(Period::Week, 0, 3, &[odd]).is_err());
}

/// Three years of quarters are enough to learn from: by default the forecaster
/// looks back over fewer of them than it would over days.
#[test]
fn short_series_leave_steps_to_learn_from() {
    let mut rng = Rng::seed_from_u64(3);
    let (n, ahead) = (12, 4);
    let all: Vec<Vec<f64>> = (0..30)
        .map(|_| {
            let size = 50.0 + 100.0 * rng.next_f64();
            let season = [0.8, 1.0, 0.9, 1.3].map(|s| s + 0.1 * rng.standard_normal());
            let at = |t: usize| size * (season[t % 4] + 0.05 * rng.standard_normal());
            (0..n + ahead).map(at).collect()
        })
        .collect();
    let seen: Vec<&[f64]> = all.iter().map(|s| &s[..n]).collect();
    let error = |f: GlobalForecaster| {
        let m = f.season(4).fit(&seen, None, &mut Rng::seed_from_u64(1));
        let m = m.unwrap();
        let mut sum = 0.0;
        for s in &all {
            let p = m.forecast(&s[..n], None, ahead).unwrap();
            let off = |(p, y): (&f64, &f64)| (p - y).abs() / y;
            sum += p.iter().zip(&s[n..]).map(off).sum::<f64>();
        }
        sum / (all.len() * ahead) as f64
    };
    let (own, days) = (
        error(GlobalForecaster::new()),
        error(GlobalForecaster::new().lags(8)),
    );
    assert!(own < 0.8 * days, "{own} {days}");
    assert!(own < 0.1, "{own}");
}
