//! The training loop, against mimir's and against itself.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::data::{Dataset, Stream, Synthetic, Targets, Tensors};
use ferrostat::nn::optim::{schedule, Optimizer};
use ferrostat::nn::{Activation, BatchNorm, Dropout, LayerState, Linear, Module, Sequential};
use ferrostat::random::Rng;
use ferrostat::tensor::{Tape, Tensor, Var};
use ferrostat::train::{self, Accuracy, Epoch, Replica, Trainer};
use ferrostat::{Result, StatError};
use std::cell::RefCell;
use std::ops::ControlFlow;
use std::path::PathBuf;

/// Two layers, whose weights are half the sines of 1, 2, ..., with batch
/// normalization or dropout between them if asked for.
fn net(norm: bool, dropout: bool) -> (Tape, Sequential<f32>) {
    let mut t = Tape::new();
    let rng = &mut Rng::seed_from_u64(0);
    let a = Linear::new(&mut t, 4, 8, rng).unwrap();
    let mut s = Sequential::new().add(a.clone());
    if norm {
        s = s.add(BatchNorm::new_1d(&mut t, 8).unwrap());
    }
    s = s.add(Activation::Relu);
    if dropout {
        s = s.add(Dropout::new(0.25, 5).unwrap());
    }
    let b = Linear::new(&mut t, 8, 2, rng).unwrap();
    let mut k = 0;
    let mut next = || {
        k += 1;
        f64::from(k).sin() as f32 * 0.5
    };
    for (l, i, o) in [(&a, 4, 8), (&b, 8, 2)] {
        // mimir's weights are [out, in].
        let w = t.param_mut(l.weight).unwrap().0;
        for r in 0..o {
            for c in 0..i {
                w[c * o + r] = next();
            }
        }
        t.param_mut(l.bias.unwrap()).unwrap().0.fill_with(&mut next);
    }
    (t, s.add(b))
}

fn data() -> Stream<Synthetic> {
    let s = Synthetic::new(500, 4, 2, 9);
    Stream::new(s).batch(32).shuffle(3).classes()
}

fn test() -> Stream<Synthetic> {
    Stream::new(Synthetic::new(256, 4, 1, 9))
        .batch(50)
        .classes()
}

fn values(t: &Tape) -> Vec<f32> {
    let all = t.params().flat_map(|p| t.value(p).unwrap().data().to_vec());
    all.collect()
}

fn check(name: &str, norm: bool, with: impl Fn(Trainer<'_>) -> Trainer<'_>, want: [[f64; 3]; 3]) {
    let (mut t, mut n) = net(norm, false);
    let mut test = test();
    let trainer = Trainer::new(train::cross_entropy)
        .epochs(3)
        .eval(&mut test)
        .metric(Accuracy::new());
    // Of a bias before a batch normalization the gradient is rounding errors
    // alone, which Adam would make large.
    let lr = if norm { 0.1 } else { 0.01 };
    let mut opt = if norm {
        Optimizer::sgd(lr)
    } else {
        Optimizer::adam(lr)
    };
    let got = with(trainer)
        .fit(&mut n, &mut t, &mut opt, &mut data())
        .unwrap();
    assert_eq!(got.len(), 3);
    for (i, (e, w)) in got.iter().zip(want).enumerate() {
        assert_eq!((e.epoch, e.steps, e.lr), (i + 1, 16 * (i as u64 + 1), lr));
        let val = e.get("val_loss").unwrap();
        assert!(
            (e.loss - w[0]).abs() < 2e-6 && (val - w[1]).abs() < 2e-6,
            "{name}: {e:?} {w:?}"
        );
        assert_eq!(e.get("accuracy"), Some(w[2]), "{name}");
    }
}

#[test]
fn epochs_are_those_of_mimir() {
    let plain = [
        [0.572_193_207, 0.469_836_478, 0.847_656_25],
        [0.399_565_19, 0.310_769_777, 0.957_031_25],
        [0.259_565_629, 0.216_697_524, 0.972_656_25],
    ];
    let replicas = |norm| {
        move || {
            let new = move || {
                let (t, n) = net(norm, false);
                Replica::new(t, n)
            };
            [new(), new()]
        }
    };
    check("plain", false, |t| t, plain);
    check("micro", false, |t| t.micro_batch(10), plain);
    check("scale", false, |t| t.dynamic_loss_scale(), plain);
    check("fixed scale", false, |t| t.loss_scale(8.0), plain);
    check("budget", false, |t| t.memory_budget(12_000), plain);
    check("replicas", false, |t| t.replicas(replicas(false)()), plain);
    let norm = [
        [0.530_480_532, 0.461_445_188, 0.847_656_25],
        [0.380_810_393, 0.313_223_427, 0.949_218_75],
        [0.283_445_118, 0.230_917_739, 0.968_75],
    ];
    check("norm", true, |t| t, norm);
    let micro = [
        [0.552_209_331, 0.437_195_296, 0.878_906_25],
        [0.423_881_272, 0.312_968_875, 0.945_312_5],
        [0.374_092_152, 0.279_866_027, 0.894_531_25],
    ];
    check("norm micro", true, |t| t.micro_batch(10), micro);
    let precise = [
        [0.530_480_532, 0.409_137_487, 0.882_812_5],
        [0.380_810_393, 0.298_334_792, 0.953_125],
        [0.283_445_118, 0.220_575_526, 0.964_843_75],
    ];
    check("precise", true, |t| t.precise_batch_norm(5), precise);
    let shared = [
        [0.553_740_3, 0.470_992_575, 0.847_656_25],
        [0.421_687_906, 0.331_513_176, 0.933_593_75],
        [0.340_540_406, 0.237_707_2, 0.972_656_25],
    ];
    check(
        "norm replicas",
        true,
        |t| t.replicas(replicas(true)()),
        shared,
    );
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("ferrostat-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

type Fit<'a> = &'a dyn Fn() -> Optimizer;

fn run(epochs: usize, dir: Option<&Dir>, opt: Fit<'_>) -> Result<(Vec<f32>, Vec<Epoch>)> {
    let (mut t, mut n) = net(true, true);
    let mut test = test();
    let mut tr = Trainer::new(train::cross_entropy)
        .epochs(epochs)
        .eval(&mut test)
        .dynamic_loss_scale()
        .schedule(|e| schedule::cosine(0.02, 0.001, 5, e));
    if let Some(d) = dir {
        tr = tr.checkpoint(&d.0);
    }
    let e = tr.fit(&mut n, &mut t, &mut opt(), &mut data())?;
    let mut v = values(&t);
    n.states(&mut |s| {
        if let LayerState::BatchNorm(b) = s {
            let (m, s) = b.running();
            v.extend(m.iter().chain(s).map(|&v| v as f32));
        }
    });
    Ok((v, e))
}

#[test]
fn checkpoints_resume_exactly() {
    let kinds: [Fit<'_>; 5] = [
        &|| Optimizer::adamw(0.02),
        &|| Optimizer::sgd(0.02).momentum(0.9),
        &|| Optimizer::nadam(0.02).clip_grad_norm(0.5),
        &|| Optimizer::rmsprop(0.02),
        &|| Optimizer::sgd(0.02),
    ];
    for (i, opt) in kinds.into_iter().enumerate() {
        let dir = Dir::new(&format!("resume{i}"));
        let (want, all) = run(5, None, opt).unwrap();
        run(1, Some(&dir), opt).unwrap();
        run(3, Some(&dir), opt).unwrap();
        let (got, rest) = run(5, Some(&dir), opt).unwrap();
        assert_eq!(got, want);
        assert_eq!(rest.len(), 2);
        for (a, b) in rest.iter().zip(&all[3..]) {
            assert_eq!(
                (a.epoch, a.steps, a.loss, a.lr),
                (b.epoch, b.steps, b.loss, b.lr)
            );
            assert_eq!(a.metrics, b.metrics);
        }
        let (again, none) = run(5, Some(&dir), opt).unwrap();
        assert_eq!((again, none), (want, vec![]));
        let files: Vec<_> = std::fs::read_dir(&dir.0).unwrap().collect();
        assert_eq!(files.len(), 1);
        // Of another method.
        assert!(run(5, Some(&dir), &|| Optimizer::lion(0.1)).is_err());
    }
}

#[test]
fn damaged_checkpoints_are_errors() {
    let dir = Dir::new("damaged");
    let opt: Fit<'_> = &|| Optimizer::adam(0.01);
    run(1, Some(&dir), opt).unwrap();
    let path = dir.0.join("checkpoint.fst");
    let good = std::fs::read(&path).unwrap();
    for at in (0..good.len()).step_by(37) {
        let mut b = good.clone();
        b[at] ^= 4;
        std::fs::write(&path, &b).unwrap();
        assert!(run(2, Some(&dir), opt).is_err());
        std::fs::write(&path, &good[..at]).unwrap();
        assert!(run(2, Some(&dir), opt).is_err());
    }
    std::fs::write(&path, &good).unwrap();
    // Another network, which stays as it is.
    let (mut t, mut n) = net(false, true);
    let was = values(&t);
    let e = Trainer::new(train::cross_entropy).checkpoint(&dir.0).fit(
        &mut n,
        &mut t,
        &mut opt(),
        &mut data(),
    );
    assert!(e.is_err());
    assert_eq!(values(&t), was);
    assert!(run(2, Some(&dir), opt).is_ok());
}

#[test]
fn training_stops_early() {
    let fit = |f: &dyn Fn(Trainer<'static>) -> Trainer<'static>, lr| {
        let (mut t, mut n) = net(false, false);
        let tr = Trainer::new(train::cross_entropy).epochs(9);
        f(tr).fit(&mut n, &mut t, &mut Optimizer::sgd(lr), &mut data())
    };
    // Nothing changes, so the loss, of other batches, is about the same.
    let e = fit(&|t| t.early_stopping("loss", 2), 0.0).unwrap();
    assert!(e.len() < 9, "{e:?}");
    assert_eq!(
        fit(&|t| t.early_stopping("loss", 2), 0.05).unwrap().len(),
        9
    );
    let stop = |n| {
        move |e: &Epoch| {
            Ok(if e.epoch == n {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        }
    };
    assert_eq!(fit(&|t| t.on_epoch(stop(4)), 0.1).unwrap().len(), 4);
    let e = fit(
        &|t| {
            t.on_step(|s| {
                Ok(if s.epoch == 2 && s.index == 3 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                })
            })
        },
        0.1,
    );
    assert_eq!(e.unwrap().len(), 1);
    assert_eq!(
        fit(&|t| t.on_step(|_| Err(StatError::EmptyInput)), 0.1),
        Err(StatError::EmptyInput)
    );
    for bad in [
        fit(&|t| t.early_stopping("loss", 0), 0.1),
        fit(&|t| t.early_stopping("val_loss", 1), 0.1),
        fit(&|t| t.micro_batch(0), 0.1),
        fit(&|t| t.memory_budget(0), 0.1),
        fit(&|t| t.memory_budget(100), 0.1),
        fit(&|t| t.precise_batch_norm(0), 0.1),
        fit(&|t| t.loss_scale(0.0), 0.1),
        fit(&|t| t.loss_scale(f64::INFINITY), 0.1),
        fit(
            &|t| t.replicas([Replica::new(Tape::new(), Sequential::new())]),
            0.1,
        ),
        fit(
            &|t| {
                let (a, b) = net(false, false);
                t.replicas([Replica::new(a, b)]).micro_batch(2)
            },
            0.1,
        ),
    ] {
        assert!(bad.is_err());
    }
}

#[test]
fn a_memory_budget_splits_batches_that_do_not_fit() {
    let sizes = RefCell::new(Vec::new());
    let (mut t, mut n) = net(true, true);
    let loss = |t: &mut Tape, o: Var, y: Targets<'_>| train::cross_entropy(t, o, y);
    let used = |t: &mut Tape, n: &mut Sequential<f32>, budget: usize| {
        let mut tr = Trainer::new(loss).memory_budget(budget).on_step(|s| {
            sizes.borrow_mut().push(s.loss);
            Ok(ControlFlow::Continue(()))
        });
        tr.fit(n, t, &mut Optimizer::adam(0.01), &mut data())
    };
    let e = used(&mut t, &mut n, 1 << 20).unwrap();
    let full = t.memory();
    let (mut t, mut n) = net(true, true);
    used(&mut t, &mut n, full / 2).unwrap();
    assert!(t.memory() <= full / 2, "{} of {full}", t.memory());
    assert_eq!(t.memory_budget(), None);
    assert_eq!(sizes.borrow().len(), 32);
    let (mut t, mut n) = net(true, true);
    assert_eq!(
        used(&mut t, &mut n, 800).unwrap_err(),
        StatError::MemoryBudget
    );
    assert_eq!(e.len(), 1);
}

/// A layer that gives something infinite in some passes.
struct Burst(u32);

impl Module<f32> for Burst {
    fn forward(&mut self, tape: &mut Tape, x: Var) -> Result<Var> {
        self.0 += 1;
        let by = if self.0 == 3 { f32::INFINITY } else { 1.0 };
        tape.scale(x, by)
    }
}

#[test]
fn a_dynamic_scale_skips_what_is_not_finite() {
    let (mut t, n) = net(false, false);
    let mut n = n.add(Burst(0));
    let steps = RefCell::new(Vec::new());
    let mut opt = Optimizer::adam(0.01);
    let e = Trainer::new(train::cross_entropy)
        .dynamic_loss_scale()
        .on_step(|s| {
            steps.borrow_mut().push((s.skipped, s.loss_scale));
            Ok(ControlFlow::Continue(()))
        })
        .fit(&mut n, &mut t, &mut opt, &mut data())
        .unwrap();
    let steps = steps.into_inner();
    assert_eq!(steps[1], (false, Some(65_536.0)));
    assert_eq!(steps[2], (true, Some(32_768.0)));
    assert_eq!(steps[3], (false, Some(32_768.0)));
    assert_eq!(steps.iter().filter(|s| s.0).count(), 1);
    assert!(e[0].loss.is_finite());
    assert_eq!((opt.steps(), opt.grad_scale()), (15, 1.0));
    assert!(values(&t).iter().all(|v| v.is_finite()));
}

#[test]
fn regression_and_progress() {
    let mut rng = Rng::seed_from_u64(1);
    let x = Tensor::<f32>::randn(&[200, 3], &mut rng).unwrap();
    let y = x.data().as_chunks::<3>().0;
    let y = y.iter().map(|x| 2.0 * x[0] - x[1] + 0.5).collect();
    let y = Tensor::from_vec(&[200], y).unwrap();
    let mut data = Tensors::new(x, y).unwrap().batch(20).shuffle(4);
    let mut t = Tape::new();
    let mut n = Linear::new(&mut t, 3, 1, &mut rng).unwrap();
    let mut log = Vec::new();
    let e = Trainer::new(train::mse)
        .epochs(30)
        .progress(&mut log)
        .fit(&mut n, &mut t, &mut Optimizer::sgd(0.1), &mut data)
        .unwrap();
    assert!(e[29].loss < 1e-9, "{}", e[29].loss);
    let w = t.value(n.weight).unwrap().data();
    assert!((w[0] - 2.0).abs() < 1e-3 && (w[1] + 1.0).abs() < 1e-3);
    let log = String::from_utf8(log).unwrap();
    assert_eq!(log.lines().count(), 30);
    assert!(log.starts_with("epoch 1: loss "), "{log}");
    // Classes are not numbers, nor the other way round.
    let mut c = Trainer::new(train::cross_entropy);
    assert!(c
        .fit(&mut n, &mut t, &mut Optimizer::sgd(0.1), &mut data)
        .is_err());
    let mut other = Stream::new(Synthetic::new(10, 3, 1, 1)).classes();
    other.start(0).unwrap();
    let mut m = Trainer::new(train::mse);
    assert!(m
        .fit(&mut n, &mut t, &mut Optimizer::sgd(0.1), &mut other)
        .is_err());
    assert!(t.grad(n.weight).is_none());
}
