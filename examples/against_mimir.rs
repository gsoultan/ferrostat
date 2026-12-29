//! Trains the same models as `benches/mimir/main.go` on the same tables, to
//! compare ferrostat with mimir. See `benches/mimir/README.md`.
//!
//! ```text
//! against_mimir make DIR [ROWS] [SEED]
//! against_mimir run DIR [REPEATS] [SPLIT_ROWS]
//! against_mimir gpu DIR [REPEATS] [SPLIT_ROWS]
//! ```
//!
//! `gpu` trains the boosted trees and the networks on the Mac's GPU, or the first
//! NVIDIA one, after a fit of each that isn't counted, as the kernels are compiled for
//! it.
//!
//! Every line is the library, the table, the model, the fastest fit's seconds, the
//! error, a fit's seconds of processor time (`?` but on Linux), and when each fit
//! started and ended, for `benches/mimir/watch.py`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{device_clock, Device};
use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use std::io::{Read, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const FEATURES: usize = 20;
const TEST: usize = 100_000;

/// What a row's target is made from.
#[derive(Clone, Copy)]
enum Target {
    /// The value, with noise from the normal distribution.
    Value(fn(&[f64]) -> f64),
    /// The value, with noise that is sometimes very large.
    Heavy(fn(&[f64]) -> f64),
    /// The logarithm of a count's mean.
    Count(fn(&[f64]) -> f64),
    /// Each class's score.
    Class(usize, fn(&[f64], usize) -> f64),
}

fn squash(z: f64) -> f64 {
    0.5 * (1.0 + (z * 0.8).tanh())
}

fn tables() -> Vec<(&'static str, Target)> {
    use Target::{Class, Count, Heavy, Value};
    vec![
        (
            "friedman",
            Value(|x| {
                10.0 * (std::f64::consts::PI * squash(x[0]) * squash(x[1])).sin()
                    + 20.0 * (squash(x[2]) - 0.5).powi(2)
                    + 10.0 * squash(x[3])
                    + 5.0 * squash(x[4])
            }),
        ),
        (
            "additive",
            Value(|x| x[0] + (2.0 * x[1]).sin() + x[2].abs() + 0.3 * x[5] - 0.1 * x[7]),
        ),
        (
            "interaction",
            Value(|x| x[3] * x[5] + x[0] + if x[1] > 0.0 { x[2] } else { -x[4] }),
        ),
        (
            "steps",
            Value(|x| {
                let far = if x[1] > 1.5 { 5.0 } else { 0.0 };
                let both = if x[2] > 0.0 && x[3] > 1.0 { 3.0 } else { 0.0 };
                (x[0] * 2.0).floor() + far + both
            }),
        ),
        (
            "heavy_noise",
            Heavy(|x| 2.0 * x[0] + x[1] * x[1] + (x[2] + x[3]).sin()),
        ),
        (
            "counts",
            Count(|x| 0.5 * x[0] + 0.3 * x[1].sin() + 0.2 * x[2] * x[3].tanh()),
        ),
        (
            "two_classes",
            Class(2, |x, c| c as f64 * (x[0] + x[1] * x[2] - 0.5 * x[3].abs())),
        ),
        (
            "rare_class",
            Class(2, |x, c| {
                c as f64 * (x[0] + x[1] * x[2] - 0.5 * x[3].abs() - 6.5)
            }),
        ),
        (
            "three_classes",
            Class(3, |x, c| match c {
                0 => 1.5 * x[0] - x[1] * x[4],
                1 => (3.0 * x[2]).sin() + x[3],
                _ => x[1] * x[4] - x[0],
            }),
        ),
    ]
}

/// A table: `kind` is 0 for values, 1 for counts, else the classes.
struct Table {
    kind: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    /// For each test row the mean, or each class's probability.
    truth: Vec<f32>,
}

fn make(rows: usize, target: Target, seed: u64) -> Table {
    let mut rng = Rng::seed_from_u64(seed);
    let all = rows + TEST;
    let kind = match target {
        Target::Value(_) | Target::Heavy(_) => 0,
        Target::Count(_) => 1,
        Target::Class(k, _) => k,
    };
    let mut t = Table {
        kind,
        x: Vec::with_capacity(all * FEATURES),
        y: Vec::with_capacity(all),
        truth: Vec::new(),
    };
    let mut row = [0.0; FEATURES];
    for i in 0..all {
        for v in &mut row {
            *v = f64::from(rng.standard_normal() as f32);
        }
        t.x.extend(row.iter().map(|&v| v as f32));
        let mut truth = Vec::new();
        let y = match target {
            Target::Value(f) => {
                truth.push(f(&row));
                f(&row) + rng.standard_normal()
            }
            Target::Heavy(f) => {
                truth.push(f(&row));
                f(&row) + rng.standard_normal() / rng.next_f64_open().powf(0.4)
            }
            Target::Count(f) => {
                let mean = f(&row).exp();
                truth.push(mean);
                let (stop, mut count, mut p) = ((-mean).exp(), 0.0, rng.next_f64_open());
                while p > stop {
                    p *= rng.next_f64_open();
                    count += 1.0;
                }
                count
            }
            Target::Class(k, f) => {
                truth.extend((0..k).map(|c| f(&row, c).exp()));
                let sum: f64 = truth.iter().sum();
                truth.iter_mut().for_each(|p| *p /= sum);
                let mut left = rng.next_f64();
                let mut class = 0;
                while class + 1 < k && left >= truth[class] {
                    left -= truth[class];
                    class += 1;
                }
                class as f64
            }
        };
        t.y.push(y as f32);
        if i >= rows {
            t.truth.extend(truth.iter().map(|&v| v as f32));
        }
    }
    t
}

fn write(path: &str, t: &Table) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let rows = t.y.len() - TEST;
    for v in [rows, TEST, FEATURES, t.kind] {
        f.write_all(&(v as u32).to_le_bytes()).unwrap();
    }
    for v in t.x.iter().chain(&t.y).chain(&t.truth) {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
}

struct Loaded {
    kind: usize,
    x: Matrix,
    test: Matrix,
    y: Vec<f64>,
    truth: Vec<f64>,
}

fn read(path: &str) -> Loaded {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .expect("run `make` first")
        .read_to_end(&mut bytes)
        .unwrap();
    let (words, _) = bytes.as_chunks::<4>();
    let head: Vec<usize> = words[..4]
        .iter()
        .map(|w| u32::from_le_bytes(*w) as usize)
        .collect();
    let v: Vec<f64> = words[4..]
        .iter()
        .map(|w| f64::from(f32::from_le_bytes(*w)))
        .collect();
    let (rows, test, d, kind) = (head[0], head[1], head[2], head[3]);
    let (x, rest) = v.split_at((rows + test) * d);
    let (y, truth) = rest.split_at(rows + test);
    Loaded {
        kind,
        x: Matrix::from_vec(rows, d, x[..rows * d].to_vec()).unwrap(),
        test: Matrix::from_vec(test, d, x[rows * d..].to_vec()).unwrap(),
        y: y[..rows].to_vec(),
        truth: truth.to_vec(),
    }
}

/// Seconds of processor time of this process so far, where Linux tells.
fn used() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let mut after = stat.rsplit(") ").next()?.split(' ').skip(11);
    let mut ticks = || after.next()?.parse::<f64>().ok();
    Some((ticks()? + ticks()?) / 100.0)
}

/// Seconds since 1970.
fn now() -> f64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.unwrap().as_secs_f64()
}

/// What a fit took: seconds, seconds of processor time, and when it was.
struct Took {
    secs: f64,
    cpu: Option<f64>,
    from: f64,
    to: f64,
}

fn timed<T>(fit: impl FnOnce() -> T) -> (Took, T) {
    let (before, from, start) = (used(), now(), Instant::now());
    let model = fit();
    let secs = start.elapsed().as_secs_f64();
    let cpu = before.zip(used()).map(|(a, b)| b - a);
    let to = now();
    (
        Took {
            secs,
            cpu,
            from,
            to,
        },
        model,
    )
}

/// Trains `repeats` times, once more before on a GPU, and prints the fastest fit
/// with its error: the mean squared distance from the truth, which has no noise in
/// it. `ONLY` may name parts of the tables' and models' names that are wanted, as
/// `friedman/boosted`, with commas between. With `FERROSTAT_CLOCK` it also tells
/// where the GPU's time went.
fn report(
    table: &str,
    model: &str,
    (repeats, device): (usize, Device),
    truth: &[f64],
    mut run: impl FnMut() -> (Took, Vec<f64>),
) {
    let (all, only) = (format!("{table}/{model}/"), std::env::var("ONLY"));
    if only.is_ok_and(|only| !only.split(',').any(|o| all.contains(o))) {
        return;
    }
    if device != Device::Cpu {
        run();
        if let Some(times) = device_clock(device) {
            eprintln!("the first fit and its answers: {times}");
        }
    }
    let mut best = f64::INFINITY;
    let (mut error, mut cpu, mut when) = (0.0, Some(0.0), Vec::new());
    for _ in 0..repeats {
        let (took, p) = run();
        best = best.min(took.secs);
        cpu = cpu.zip(took.cpu).map(|(a, b)| a + b / repeats as f64);
        when.push(format!("{:.3}-{:.3}", took.from, took.to));
        assert_eq!(p.len(), truth.len());
        error = p
            .iter()
            .zip(truth)
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f64>()
            / p.len() as f64;
    }
    let cpu = cpu.map_or("?".into(), |v| format!("{v:.2}"));
    let when = when.join(",");
    println!("ferrostat\t{table}\t{model}\t{best:.3}\t{error:.6}\t{cpu}\t{when}");
    if let Some(times) = device_clock(device) {
        eprintln!("{repeats} fits and their answers: {times}");
    }
}

fn run(dir: &str, repeats: usize, split_rows: Option<usize>, device: Device) {
    let gpu = device != Device::Cpu;
    let nets = if gpu { repeats } else { 1 };
    for (name, _) in tables() {
        let t = read(&format!("{dir}/{name}.bin"));
        let rng = || Rng::seed_from_u64(1);
        if t.kind < 2 {
            let loss = [Loss::SquaredError, Loss::Poisson][t.kind];
            for lines in [false, true] {
                let model = ["boosted_trees", "boosted_trees_lines"][usize::from(lines)];
                report(name, model, (repeats, device), &t.truth, || {
                    let mut m = GradientBoostingRegressor::new(100)
                        .max_depth(6)
                        .learning_rate(0.1)
                        .loss(loss)
                        .device(device);
                    if lines {
                        m = m.linear_leaves(true);
                    }
                    if let Some(rows) = split_rows {
                        m = m.split_rows(rows);
                    }
                    let (took, m) = timed(|| m.fit(&t.x, &t.y, &mut rng()).unwrap());
                    (took, m.predict(&t.test).unwrap())
                });
            }
            if !gpu && split_rows.is_none() && name == "friedman" {
                report(name, "random_forest", (repeats, device), &t.truth, || {
                    let m = RandomForestRegressor::new(50).max_depth(12);
                    let (took, m) = timed(|| m.fit(&t.x, &t.y, &mut rng()).unwrap());
                    (took, m.predict(&t.test).unwrap())
                });
            }
            if split_rows.is_none() {
                report(name, "neural_net", (nets, device), &t.truth, || {
                    let m = MlpRegressor::new().counts(t.kind == 1).device(device);
                    let (took, m) = timed(|| m.fit(&t.x, &t.y, &mut rng()).unwrap());
                    (took, m.predict(&t.test).unwrap())
                });
            }
            continue;
        }
        let y: Vec<usize> = t.y.iter().map(|&v| v as usize).collect();
        for (model, lines, together) in [
            ("boosted_trees", false, false),
            ("boosted_trees_lines", true, false),
            ("boosted_trees_vector", false, true),
        ] {
            // The processor alone grows trees of several outputs.
            if together && (gpu || t.kind == 2) {
                continue;
            }
            report(name, model, (repeats, device), &t.truth, || {
                let mut m = GradientBoostingClassifier::new(100)
                    .max_depth(6)
                    .learning_rate(0.1)
                    .multi_output_tree(together)
                    .device(device);
                if lines {
                    m = m.linear_leaves(true);
                }
                if let Some(rows) = split_rows {
                    m = m.split_rows(rows);
                }
                let (took, m) = timed(|| m.fit(&t.x, &y, &mut rng()).unwrap());
                (took, m.predict_proba(&t.test).unwrap().as_slice().to_vec())
            });
        }
        if split_rows.is_some() {
            continue;
        }
        report(name, "neural_net", (nets, device), &t.truth, || {
            let m = MlpClassifier::new().device(device);
            let (took, m) = timed(|| m.fit(&t.x, &y, &mut rng()).unwrap());
            (took, m.predict_proba(&t.test).unwrap().as_slice().to_vec())
        });
        if gpu || name == "rare_class" {
            continue;
        }
        report(name, "random_forest", (repeats, device), &t.truth, || {
            let m = RandomForestClassifier::new(50).max_depth(12);
            let (took, m) = timed(|| m.fit(&t.x, &y, &mut rng()).unwrap());
            (took, m.predict_proba(&t.test).unwrap().as_slice().to_vec())
        });
        report(name, "logistic", (repeats, device), &t.truth, || {
            let (took, m) = timed(|| LogisticRegression::new().fit(&t.x, &y).unwrap());
            (took, m.predict_proba(&t.test).unwrap().as_slice().to_vec())
        });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args.get(i).map(|v| v.parse::<usize>().expect("a number"));
    match args.first().map(String::as_str) {
        Some("make") if args.len() > 1 => {
            std::fs::create_dir_all(&args[1]).unwrap();
            for (seed, (name, target)) in tables().into_iter().enumerate() {
                let t = make(
                    number(2).unwrap_or(1_000_000),
                    target,
                    (100 * number(3).unwrap_or(0) + seed) as u64,
                );
                write(&format!("{}/{name}.bin", args[1]), &t);
            }
        }
        Some(what @ ("run" | "gpu")) if args.len() > 1 => {
            let device = match what {
                "run" => Device::Cpu,
                _ if cfg!(target_os = "macos") => Device::Metal,
                _ => Device::Cuda(0),
            };
            run(&args[1], number(2).unwrap_or(3), number(3), device);
        }
        _ => eprintln!(
            "against_mimir make DIR [ROWS] [SEED] | run DIR [REPEATS] [SPLIT_ROWS] | \
             gpu DIR [REPEATS] [SPLIT_ROWS]"
        ),
    }
}
