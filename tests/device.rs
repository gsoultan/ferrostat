//! Engines and models on a GPU: the one of `tests/fake_gpu/device.cpp`,
//! which compiles kernels for the CPU.
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{default_device, device_clock, set_default_device, Device, Engine};
use ferrostat::linalg::Matrix;
use ferrostat::llm::Pretrained;
use ferrostat::ml::{
    ConvClassifier, GradientBoostingClassifier, GradientBoostingRegressor, Loss, MlpClassifier,
    MlpRegressor, PictureFiles, Pictures, Predict, PredictProba,
};
use ferrostat::random::Rng;
use ferrostat::StatError;
use std::path::Path;

#[path = "fake_gpu/build.rs"]
mod build;

fn logits() -> Vec<f32> {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/llm/qwen3-exact.mim"
    );
    let mut m = Pretrained::open(file).unwrap();
    m.dequantize().unwrap();
    m.start(16).unwrap();
    let mut out = m.feed(&[1, 5, 9, 2]).unwrap().to_vec();
    for t in [3, 8] {
        out.extend(m.feed(&[t]).unwrap());
    }
    out
}

/// Rows of six numbers, one missing here and there, and what they say.
fn table(n: usize, seed: u64) -> (Matrix, Vec<f64>) {
    let mut r = Rng::seed_from_u64(seed);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for _ in 0..n {
        let mut v: [f64; 6] = std::array::from_fn(|_| r.next_f64());
        let hole = v[4] < 0.2;
        let t = (6.0 * v[0]).sin() + 2.0 * v[1] * v[2] + if hole { 1.0 } else { v[4] };
        if hole {
            v[4] = f64::NAN;
        }
        y.push(t + 0.1 * r.standard_normal());
        x.extend(v);
    }
    (Matrix::from_vec(n, 6, x).unwrap(), y)
}

fn error(p: &[f64], y: &[f64]) -> f64 {
    let sum: f64 = p.iter().zip(y).map(|(p, y)| (p - y) * (p - y)).sum();
    (sum / y.len() as f64).sqrt()
}

fn wrong(p: &[usize], y: &[usize]) -> f64 {
    p.iter().zip(y).filter(|(p, y)| p != y).count() as f64 / y.len() as f64
}

/// Boosted trees of the device predict new rows as well as the CPU's.
fn boosters(d: Device) {
    let (x, y) = table(40_000, 1);
    let (xt, yt) = table(10_000, 2);
    let rng = || Rng::seed_from_u64(3);
    let near = |got: f64, want: f64, what: &str| {
        assert!(got < want * 1.05 + 0.002, "{d:?} {what}: {got}, not {want}");
    };

    // Without lines in the leaves.
    let m = GradientBoostingRegressor::new(30).linear_leaves(false);
    let cpu = m.clone().fit(&x, &y, &mut rng()).unwrap();
    let on = m.clone().device(d).fit(&x, &y, &mut rng()).unwrap();
    assert_ne!(on, cpu);
    assert_eq!(on, m.clone().device(d).fit(&x, &y, &mut rng()).unwrap());
    let rmse =
        |m: &ferrostat::ml::FittedGradientBoostingRegressor| error(&m.predict(&xt).unwrap(), &yt);
    near(rmse(&on), rmse(&cpu), "squared");
    for (a, b) in (on.feature_importances().iter()).zip(cpu.feature_importances()) {
        assert!((a - b).abs() < 0.03, "importance {a}, not {b}");
    }

    // As it comes and with `true`, trees have lines.
    for m in [
        GradientBoostingRegressor::new(40),
        GradientBoostingRegressor::new(40).linear_leaves(true),
    ] {
        let lined = m.clone().device(d).fit(&x, &y, &mut rng()).unwrap();
        assert_eq!(lined, m.clone().device(d).fit(&x, &y, &mut rng()).unwrap());
        assert_eq!(lined.n_rounds(), 40);
        assert!(rmse(&lined) < rmse(&on), "{}, {}", rmse(&lined), rmse(&on));
        near(
            rmse(&lined),
            rmse(&m.fit(&x, &y, &mut rng()).unwrap()),
            "lines",
        );
    }

    let up: Vec<f64> = y.iter().map(|v| v.abs() + 0.1).collect();
    let up_t: Vec<f64> = yt.iter().map(|v| v.abs() + 0.1).collect();
    for loss in [Loss::Poisson, Loss::Gamma, Loss::Tweedie(1.4)] {
        // A sample of 8,192 chooses the splits.
        let m = m.clone().loss(loss).max_depth(3).split_rows(8_192);
        let fit = |m: GradientBoostingRegressor| {
            let m = m.fit(&x, &up, &mut rng()).unwrap();
            error(&m.predict(&xt).unwrap(), &up_t)
        };
        near(fit(m.clone().device(d)), fit(m), &format!("{loss:?}"));
    }

    for k in [2, 3] {
        let class = |y: &[f64]| -> Vec<usize> {
            y.iter().map(|v| (v.max(0.0) as usize).min(k - 1)).collect()
        };
        let (c, ct) = (class(&y), class(&yt));
        let m = GradientBoostingClassifier::new(20)
            .linear_leaves(false)
            .max_depth(4)
            .split_rows(16_384);
        let fit = |m: GradientBoostingClassifier| {
            let m = m.fit(&x, &c, &mut rng()).unwrap();
            wrong(&m.predict(&xt).unwrap(), &ct)
        };
        near(
            fit(m.clone().device(d)),
            fit(m.clone()),
            &format!("{k} classes"),
        );
        let m = GradientBoostingClassifier::new(20).split_rows(16_384);
        near(
            fit(m.clone().device(d)),
            fit(m),
            &format!("{k} classes with lines"),
        );
    }

    // A rare class, whose leaves the cap keeps short.
    let rare: Vec<usize> = y.iter().map(|&v| usize::from(v > 4.0)).collect();
    let m2 = GradientBoostingClassifier::new(10).max_depth(4);
    let proba = |m: GradientBoostingClassifier| {
        let m = m.fit(&x, &rare, &mut rng()).unwrap();
        m.predict_proba(&xt).unwrap().as_slice().to_vec()
    };
    let (on, cpu) = (proba(m2.clone().device(d)), proba(m2));
    assert!(error(&on, &cpu) < 0.02, "{}", error(&on, &cpu));

    // Rounds end when the error on other rows no longer falls.
    let m = m.n_rounds(400).learning_rate(0.6).early_stopping(5);
    let stop = |m: GradientBoostingRegressor| {
        let m = m.fit_with_validation(&x, &y, &xt, &yt, &mut rng()).unwrap();
        assert!(m.n_rounds() < 390, "{} rounds", m.n_rounds());
        rmse(&m)
    };
    near(stop(m.clone().device(d)), stop(m.clone()), "early stopping");

    // What the device does not take, the CPU does.
    let m = GradientBoostingRegressor::new(5);
    for m in [
        m.clone().max_leaves(9),
        m.clone().max_depth(9),
        m.clone().subsample(0.5),
        m.clone().colsample_bytree(0.5),
        m.clone().monotone(&[1, 0, 0, 0, 0, 0]),
        m.clone().loss(Loss::AbsoluteError),
    ] {
        let cpu = m.clone().fit(&x, &y, &mut rng()).unwrap();
        assert_eq!(m.device(d).fit(&x, &y, &mut rng()).unwrap(), cpu);
    }
    // One target far from all others is too uneven for whole numbers.
    let mut odd = vec![0.0; y.len()];
    odd[5] = 1e12;
    let cpu = m.clone().fit(&x, &odd, &mut rng()).unwrap();
    let on = m.device(d).fit(&x, &odd, &mut rng()).unwrap();
    assert!(
        (on.predict_one(x.row(5)).unwrap() / cpu.predict_one(x.row(5)).unwrap() - 1.0).abs() < 0.01
    );
}

/// Bright bars, upright or lying, on dark pictures of 12 × 12.
fn bars(n: usize, seed: u64) -> (Vec<u8>, Vec<usize>) {
    let mut r = Rng::seed_from_u64(seed);
    let (mut x, mut y) = (vec![0u8; n * 144], Vec::new());
    for picture in x.as_chunks_mut::<144>().0 {
        picture.fill_with(|| (r.next_f64() * 100.0) as u8);
        let (at, kind) = ((r.next_f64() * 12.0) as usize, r.next_f64() < 0.5);
        for i in 0..12 {
            picture[if kind { i * 12 + at } else { at * 12 + i }] = 200;
        }
        y.push(usize::from(kind));
    }
    (x, y)
}

/// The device's networks for pictures tell them apart, too.
fn pictures(d: Device) {
    let ((bytes, y), (xt, yt)) = (bars(320, 1), bars(200, 2));
    let x = Pictures::new(&bytes, [12, 12, 1]).unwrap();
    let xt = Pictures::new(&xt, [12, 12, 1]).unwrap();
    let all = ConvClassifier::new().widths(&[8, 12]).epochs(10.0);
    let m = all.clone().device(d);
    let fit = || m.clone().fit(&x, &y, &mut Rng::seed_from_u64(3)).unwrap();
    let on = fit();
    assert_eq!(on, fit());
    let share = wrong(&on.predict(&xt).unwrap(), &yt);
    assert!(share < 0.03, "{d:?}: {share}");
    // From files that don't all fit it learns what the CPU does. At the usual rate
    // what is rounded would grow too much to tell.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("device_pictures");
    std::fs::create_dir_all(&dir).unwrap();
    let paths = [dir.join("0"), dir.join("1")];
    let (first, rest) = bytes.split_at(130 * 144);
    std::fs::write(&paths[0], first).unwrap();
    std::fs::write(&paths[1], rest).unwrap();
    let files = PictureFiles::open(&paths, [12, 12, 1]).unwrap().memory(0);
    let [on, cpu] = [d, Device::Cpu].map(|d| {
        let m = all.clone().learning_rate(0.002).epochs(4.0).device(d);
        let m = m.fit_files(&files, &y, &mut Rng::seed_from_u64(3)).unwrap();
        let mut p = vec![0.0; 200 * 2];
        m.predict_proba_into(&xt, &mut p).unwrap();
        p
    });
    let off = |(a, b): (&f32, &f32)| (a - b).abs();
    let most = on.iter().zip(&cpu).map(off).fold(0.0, f32::max);
    assert!(most < 0.01, "{d:?}: {most}");
    let large = PictureFiles::open(&paths[..1], [130, 144, 1]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    // Too large for a device.
    let wide = vec![0u8; 100 * 80 * 4];
    let wide = Pictures::new(&wide, [100, 80, 1]).unwrap();
    let r = m.fit(&wide, &[0, 1, 0, 1], &mut Rng::seed_from_u64(0));
    assert!(matches!(r, Err(StatError::Unsupported(_))));
    // It says so before it looks for the file, which is gone.
    let r = m.fit_files(&large, &[1], &mut Rng::seed_from_u64(0));
    assert!(matches!(r, Err(StatError::Unsupported(_))));
}

/// The device's networks for tables predict new rows as well as the CPU's, of
/// widths that small matrices of its own take and others.
fn networks(d: Device) {
    let full = |n: usize, seed: u64| {
        let (x, y) = table(n, seed);
        let x = x
            .as_slice()
            .iter()
            .map(|v| if v.is_nan() { 1.0 } else { *v });
        (Matrix::from_vec(n, 6, x.collect()).unwrap(), y)
    };
    let ((x, y), (new, truth)) = (full(3000, 5), full(1000, 6));
    let rng = || Rng::seed_from_u64(2);
    // A few hundred steps, for what stands in for a GPU takes its time.
    let (batch, epochs) = (64, 7);
    for width in [32, 24] {
        let m = MlpRegressor::new().hidden_layers(&[width; 2]).networks(4);
        let m = m.batch_size(batch).max_epochs(epochs);
        let on = m.clone().device(d).fit(&x, &y, &mut rng()).unwrap();
        let again = m.clone().device(d).fit(&x, &y, &mut rng()).unwrap();
        let p = on.predict(&new).unwrap();
        assert_eq!(p, again.predict(&new).unwrap());
        let cpu = m.fit(&x, &y, &mut rng()).unwrap().predict(&new).unwrap();
        let (on, cpu) = (error(&p, &truth), error(&cpu, &truth));
        assert!(
            (on - cpu).abs() < 0.01,
            "{d:?}, {width} wide: {on}, not {cpu}"
        );
    }
    let classes = |y: &[f64]| y.iter().map(|v| (v * 1.5) as usize).collect::<Vec<_>>();
    let (y, truth) = (classes(&y), classes(&truth));
    let m = MlpClassifier::new().hidden_layers(&[32; 2]).networks(4);
    let m = m.batch_size(batch).max_epochs(epochs);
    let on = m.clone().device(d).fit(&x, &y, &mut rng()).unwrap();
    let cpu = m.fit(&x, &y, &mut rng()).unwrap();
    let [on, cpu] = [on, cpu].map(|m| wrong(&m.predict(&new).unwrap(), &truth));
    assert!((on - cpu).abs() < 0.02, "{d:?}: {on} are wrong, not {cpu}");
}

/// Tables so large that the device sorts their rows into bins do as well as on the CPU,
/// whatever numbers they have: of 32 bits or 64, far from 0, few, missing, and a few
/// that none of the rows that place the bins has.
fn large(d: Device) {
    let make = |n: usize, seed: u64| {
        let mut r = Rng::seed_from_u64(seed);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for i in 0..n {
            let v: [f64; 5] = std::array::from_fn(|_| r.next_f64());
            let hole = v[4] < 0.2;
            let few = if i % 70_001 == 7 {
                2.5
            } else {
                (v[2] * 6.0).floor()
            };
            y.push((6.0 * v[0]).sin() + v[1] + few * 0.2 + if hole { 1.0 } else { v[3] });
            x.extend([
                f64::from(v[0] as f32),
                v[1] / 3.0,
                few,
                1.7e9 + 1e4 * v[3],
                if hole { f64::NAN } else { v[4] },
            ]);
        }
        (Matrix::from_vec(n, 5, x).unwrap(), y)
    };
    let ((x, y), (xt, yt)) = (make(210_000, 1), make(10_000, 2));
    let fit = |m: GradientBoostingRegressor| {
        let m = m.max_depth(4).learning_rate(0.5);
        let m = m.fit(&x, &y, &mut Rng::seed_from_u64(3)).unwrap();
        error(&m.predict(&xt).unwrap(), &yt)
    };
    for lines in [false, true] {
        let m = GradientBoostingRegressor::new(6)
            .linear_leaves(lines)
            .max_bins(if lines { 256 } else { 64 });
        let (on, cpu) = (fit(m.clone().device(d)), fit(m));
        assert!(on < cpu * 1.05 + 0.002, "{d:?}, {lines}: {on}, not {cpu}");
    }
}

/// One test: the default device is the whole program's.
#[test]
fn a_device_is_chosen() {
    if !Path::new("/dev/nvidiactl").exists() {
        let r = Engine::on(Device::Cuda(0));
        assert!(matches!(r, Err(StatError::Unsupported(_))));
    }
    assert!(Engine::on(Device::Metal).is_err());
    // A device that is not there is an error, whatever the settings.
    let (x, y) = table(100, 1);
    let m = GradientBoostingRegressor::new(1).device(Device::Metal);
    assert!(m.fit(&x, &y, &mut Rng::seed_from_u64(0)).is_err());
    let (x, y) = bars(8, 1);
    let x = Pictures::new(&x, [12, 12, 1]).unwrap();
    let m = ConvClassifier::new().widths(&[8]).device(Device::Metal);
    assert!(m.fit(&x, &y, &mut Rng::seed_from_u64(0)).is_err());
    let want = logits();

    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fake_gpu");
    let Some(lib) = build::build(&dir) else {
        eprintln!("no C++ compiler to make a device");
        return;
    };
    for d in [Device::Cuda(0), Device::Rocm(1)] {
        // One of them measures what its kernels take.
        let timed = d == Device::Cuda(0);
        if timed {
            std::env::set_var("FERROSTAT_CLOCK", "1");
        }
        boosters(d);
        large(d);
        std::env::remove_var("FERROSTAT_CLOCK");
        let times = device_clock(d);
        assert_eq!(times.is_some(), timed);
        if let Some(times) = times {
            // A line for each kernel, and one for each thing the processor did.
            let kernels = |t: &str| {
                let of = |l: &&str| l.contains(" us  ") && !l.contains(" processor: ");
                t.lines().filter(of).count()
            };
            let compiled = times.contains(" processor: compile");
            assert!(kernels(&times) > 10 && compiled, "{times}");
            // The large tables' targets were added up there, by part of a bin.
            assert!(times.contains(", many = uint("), "{times}");
            assert_eq!(kernels(&device_clock(d).unwrap()), 0);
        }
        pictures(d);
        networks(d);
        assert!(matches!(
            Engine::on(Device::Rocm(9)),
            Err(StatError::Unsupported(_))
        ));
        assert_eq!(set_default_device(d).unwrap(), Device::Cpu);
        assert!(set_default_device(Device::Metal).is_err());
        assert_eq!(default_device(), d);
        assert_eq!(Engine::new().device(), d);
        let got = logits();
        assert_eq!(set_default_device(Device::Cpu).unwrap(), d);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 2e-5, "{d:?}: {g}, not {w}");
        }
    }
    std::fs::remove_file(lib).unwrap();
}
