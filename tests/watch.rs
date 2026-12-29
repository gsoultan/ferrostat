//! Fits that are watched: what they say of their progress, and that they end
//! when told to.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_precision_loss)]

use ferrostat::automl::{AutoMl, Family};
use ferrostat::forecast::GlobalForecaster;
use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use ferrostat::recommend::Als;
use ferrostat::rl::{fitted_q, record, Chain, OfflineConfig};
use ferrostat::survival::RandomSurvivalForest;
use ferrostat::watch::{self, Watcher};
use ferrostat::{Result, StatError};
use std::net::{SocketAddr, TcpListener};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Keeps what it is told, and stops a fit after so many steps.
struct Told {
    all: Mutex<Vec<(usize, usize)>>,
    most: usize,
}

impl Told {
    fn new(most: usize) -> Arc<Self> {
        Arc::new(Self {
            all: Mutex::new(Vec::new()),
            most,
        })
    }

    fn take(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.all.lock().unwrap())
    }
}

impl Watcher for Told {
    fn progress(&self, done: usize, total: usize) {
        self.all.lock().unwrap().push((done, total));
    }
    fn stop(&self) -> bool {
        let all = self.all.lock().unwrap();
        all.last().map_or(0, |v| v.0) >= self.most
    }
}

fn table(n: usize) -> (Matrix, Vec<f64>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(1);
    let x: Vec<f64> = (0..n * 4).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (x.as_chunks::<4>().0.iter())
        .map(|r| r[0] + r[1] * r[2] + 0.1 * rng.standard_normal())
        .collect();
    let c = y.iter().map(|&v| usize::from(v > 0.0)).collect();
    (Matrix::from_vec(n, 4, x).unwrap(), y, c)
}

type Fit<'a> = Box<dyn Fn() -> Result<Vec<f64>> + 'a>;

/// Each fit, what it answers, and how many steps it has.
fn fits<'a>(x: &'a Matrix, y: &'a [f64], c: &'a [usize]) -> Vec<(&'static str, usize, Fit<'a>)> {
    fn floats(p: Vec<usize>) -> Vec<f64> {
        p.into_iter().map(|c| c as f64).collect()
    }
    let rng = || Rng::seed_from_u64(2);
    let three: Vec<usize> = (0..y.len())
        .map(|i| c[i] + usize::from(y[i] > 1.0))
        .collect();
    let three = move || three.clone();
    let pixels: Vec<u8> = (0..60 * 8 * 8 * 3).map(|i| (i * 7 % 251) as u8).collect();
    vec![
        (
            "boosted amounts",
            30,
            Box::new(move || {
                GradientBoostingRegressor::new(30)
                    .fit(x, y, &mut rng())?
                    .predict(x)
            }),
        ),
        (
            "boosted classes, with rows to tell",
            30,
            Box::new(move || {
                let m = GradientBoostingClassifier::new(30).early_stopping(30);
                let m = m.fit_with_validation(x, c, x, c, &mut rng())?;
                m.predict(x).map(floats)
            }),
        ),
        (
            "forest of amounts",
            20,
            Box::new(move || {
                RandomForestRegressor::new(20)
                    .fit(x, y, &mut rng())?
                    .predict(x)
            }),
        ),
        (
            "forest of classes",
            20,
            Box::new(move || {
                let m = RandomForestClassifier::new(20).fit(x, c, &mut rng())?;
                m.predict(x).map(floats)
            }),
        ),
        (
            "forest that doesn't pack its rows",
            20,
            Box::new(move || {
                let m = RandomForestRegressor::new(20).max_leaves(9);
                m.fit(x, y, &mut rng())?.predict(x)
            }),
        ),
        (
            "isolation forest",
            40,
            Box::new(move || {
                let m = IsolationForest::new(40).fit(x, &mut rng())?;
                let mut out = vec![0.0; x.rows()];
                m.score_samples_into(x, &mut out)?;
                Ok(out)
            }),
        ),
        (
            "survival forest",
            20,
            Box::new(move || {
                let time: Vec<f64> = y.iter().map(|v| v.exp()).collect();
                let event = vec![true; time.len()];
                let m = RandomSurvivalForest::new(20).fit(x, &time, &event, &mut rng())?;
                let mut out = Matrix::zeros(x.rows(), m.event_times().len());
                m.survival_function_into(x, &mut out)?;
                Ok(out.as_slice().to_vec())
            }),
        ),
        (
            "networks for tables",
            6,
            Box::new(move || {
                let m = MlpRegressor::new().networks(2).max_epochs(3);
                m.fit(x, y, &mut rng())?.predict(x)
            }),
        ),
        (
            "networks for pictures",
            8,
            Box::new(move || {
                let y: Vec<usize> = (0..60).map(|i| i % 3).collect();
                let pictures = Pictures::new(&pixels, [8, 8, 3])?;
                let m = ConvClassifier::new().widths(&[4, 4]).batch_size(30);
                let m = m.epochs(4.0).fit(&pictures, &y, &mut rng())?;
                m.predict(&pictures).map(floats)
            }),
        ),
        (
            "support vector machine of three classes",
            3,
            Box::new(move || Svc::new().fit(x, &three())?.predict(x).map(floats)),
        ),
        (
            "support vector regression",
            1,
            Box::new(move || Svr::new().fit(x, y)?.predict(x)),
        ),
        (
            "factors",
            5,
            Box::new(move || {
                let n = y.len();
                let users: Vec<usize> = (0..n).map(|i| i % 20).collect();
                let items: Vec<usize> = (0..n).map(|i| i * 7 % 30).collect();
                let m = Als::new(4).iterations(5).ratings(true);
                let m = m.fit(20, 30, &users, &items, y, &mut rng())?;
                Ok((0..20).filter_map(|u| m.score(u, u).ok()).collect())
            }),
        ),
        (
            "model search",
            4,
            Box::new(move || {
                let m = AutoMl::new().trials(3).stack(2);
                let m = m.families(&[Family::Linear, Family::Forest, Family::Knn]);
                let m = m.search_regressor(x, y)?;
                Ok(m.model.predict(x)?.as_slice().to_vec())
            }),
        ),
        (
            "forecaster",
            25,
            Box::new(move || {
                let m = GlobalForecaster::new().lags(4).holdout(0);
                let m = m.booster(GradientBoostingRegressor::new(25));
                m.fit(&[y], None, &mut rng())?.forecast(y, None, 5)
            }),
        ),
    ]
}

#[test]
fn a_watched_fit_tells_each_step_and_answers_the_same() {
    let (x, y, c) = table(600);
    for (name, steps, fit) in fits(&x, &y, &c) {
        let told = Told::new(usize::MAX);
        let watched = watch::with(told.clone(), &fit);
        assert_eq!(watched.unwrap(), fit().unwrap(), "{name}");
        let all = told.take();
        let want: Vec<_> = (1..=steps).map(|i| (i, steps)).collect();
        assert_eq!(all, want, "{name}");
        // And nothing of a fit after it.
        assert!(told.take().is_empty());
    }
}

#[test]
fn a_fit_ends_when_told_to() {
    let (x, y, c) = table(600);
    for (name, steps, fit) in fits(&x, &y, &c) {
        for most in [0, steps / 3] {
            let told = Told::new(most);
            let end = watch::with(told.clone(), &fit);
            assert_eq!(end.unwrap_err(), StatError::Stopped, "{name}, {most}");
            // Those that other threads were at may still end.
            let done = told.take().last().map_or(0, |v| v.0);
            assert!(done >= most && done <= steps, "{name}: {done}");
        }
    }
}

#[test]
fn offline_learning_is_watched() {
    let log = record(&mut Chain::new(5), None, 1.0, 100, 1).unwrap();
    let cfg = OfflineConfig {
        iterations: 6,
        trees: 10,
        ..OfflineConfig::default()
    };
    let told = Told::new(usize::MAX);
    watch::with(told.clone(), || fitted_q(&log, &cfg)).unwrap();
    let all = told.take();
    assert!(!all.is_empty() && all.iter().zip(1..).all(|(a, i)| *a == (i, 6)));
    let told = Told::new(2);
    let end = watch::with(told.clone(), || fitted_q(&log, &cfg));
    assert_eq!(end.unwrap_err(), StatError::Stopped);
    assert_eq!(told.take(), [(1, 6), (2, 6)]);
}

#[test]
fn a_long_step_ends_early() {
    // One tree of many rows, whose watcher says stop after some questions.
    struct Later(Mutex<usize>);
    impl Watcher for Later {
        fn stop(&self) -> bool {
            let mut asked = self.0.lock().unwrap();
            *asked += 1;
            *asked > 5
        }
    }
    let (x, y, _) = table(30_000);
    let fit = || RandomForestRegressor::new(4).fit(&x, &y, &mut Rng::seed_from_u64(1));
    let later = Arc::new(Later(Mutex::new(0)));
    let end = looma::with_max_threads(1, || watch::with(later.clone(), fit));
    assert_eq!(end.unwrap_err(), StatError::Stopped);
    // The first tree, and at most once each for the others.
    assert!(*later.0.lock().unwrap() <= 6 + 3 * 2);
}

#[test]
fn an_inner_watcher_takes_over_for_a_while() {
    let (x, y, _) = table(100);
    let fit = |n| RandomForestRegressor::new(n).fit(&x, &y, &mut Rng::seed_from_u64(1));
    let (outer, inner) = (Told::new(usize::MAX), Told::new(usize::MAX));
    watch::with(outer.clone(), || {
        fit(3).unwrap();
        watch::with(inner.clone(), || fit(2).unwrap());
        // Also when the inner one panics.
        let fallen = std::panic::catch_unwind(|| watch::with(inner.clone(), || panic!("fallen")));
        assert!(fallen.is_err());
        fit(1).unwrap();
    });
    fit(4).unwrap();
    assert_eq!(outer.take(), [(1, 3), (2, 3), (3, 3), (1, 1)]);
    assert_eq!(inner.take(), [(1, 2), (2, 2)]);
}

#[test]
fn a_group_stops_together() {
    let (x, y, _) = table(3000);
    let held: Vec<_> = (0..2)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    let at: Vec<SocketAddr> = held.iter().map(|l| l.local_addr().unwrap()).collect();
    drop(held);
    // Only member 1 is watched.
    let member = |rank: usize| {
        let group = TcpGroup::join(rank, &at, Duration::from_secs(60)).unwrap();
        let mut ends = Vec::new();
        let mut run = |fit: &dyn Fn() -> Option<StatError>| {
            ends.push(match rank {
                0 => fit(),
                _ => watch::with(Told::new(2), fit),
            });
        };
        run(&|| {
            let m = GradientBoostingRegressor::new(40);
            let m = m.fit_shared(&x, &y, None, &group, &mut Rng::seed_from_u64(1));
            m.err()
        });
        run(&|| {
            let m = MlpRegressor::new().networks(2).max_epochs(6);
            m.fit_shared(&x, &y, &group, &mut Rng::seed_from_u64(1))
                .err()
        });
        ends
    };
    let ends: Vec<_> = std::thread::scope(|s| {
        let all = [0, 1].map(|rank| s.spawn(move || member(rank)));
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(ends, vec![vec![Some(StatError::Stopped); 2]; 2]);
}
