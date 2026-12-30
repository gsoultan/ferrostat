//! Trains networks on one of the tables that `against_mimir make` writes, on
//! the processor or a GPU, with any settings.
//!
//! ```text
//! networks DIR/TABLE.bin [device=metal|cuda|rocm] [hidden=256,256,256]
//!     [networks=1] [batch=2048] [epochs=5] [rate=0.015] [threads=8] [seed=1]
//!     [fits=1]
//! ```
//!
//! It prints for every fit its seconds, the error (the mean squared distance from
//! the truth, on rows that were not trained on), the epochs and the most memory
//! that the program had, in megabytes. With `FERROSTAT_CLOCK=1` it also tells where
//! the time of the last fit went on a GPU.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{device_clock, Device};
use ferrostat::linalg::Matrix;
use ferrostat::ml::{MlpClassifier, MlpRegressor, Predict, PredictProba};
use ferrostat::random::Rng;
use std::time::Instant;

/// The numbers of a file: training and test rows, columns and the kind of
/// target, then the rows, the targets and the truth.
fn read(path: &str) -> ([usize; 4], Vec<f64>) {
    let bytes = std::fs::read(path).unwrap();
    let words = bytes.as_chunks::<4>().0;
    let head: [usize; 4] = std::array::from_fn(|i| u32::from_le_bytes(words[i]) as usize);
    let rest = words[4..].iter().map(|w| f64::from(f32::from_le_bytes(*w)));
    (head, rest.collect())
}

/// The most memory that the program had so far, in megabytes, on Linux.
fn peak() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    line.and_then(|l| l.trim().strip_suffix("kB")?.trim().parse::<usize>().ok())
        .map_or_else(|| "?".into(), |kb| (kb / 1024).to_string())
}

fn device(name: &str) -> Device {
    match name {
        "metal" => Device::Metal,
        "cuda" => Device::Cuda(0),
        "rocm" => Device::Rocm(0),
        _ => Device::Cpu,
    }
}

macro_rules! set {
    ($m:expr, $args:expr) => {{
        let mut m = $m;
        for (key, v) in $args {
            let number = || v.parse::<usize>().expect("a number");
            m = match key {
                "device" => m.device(device(v)),
                "hidden" => {
                    let widths = v.split(',').map(|v| v.parse().expect("a number"));
                    m.hidden_layers(&widths.collect::<Vec<usize>>())
                }
                "networks" => m.networks(number()),
                "batch" => m.batch_size(number()),
                "epochs" => m.max_epochs(number()),
                "rate" => m.learning_rate(v.parse().expect("a number")),
                _ => m,
            };
        }
        m
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        eprintln!("networks DIR/TABLE.bin [KEY=VALUE ...]");
        return;
    };
    let more = || {
        args[1..]
            .iter()
            .map(|a| a.split_once('=').expect("key=value"))
    };
    let of = |key: &str| more().find(|a| a.0 == key).map(|a| a.1);
    let ([rows, test, d, kind], v) = read(path);
    let (x, rest) = v.split_at((rows + test) * d);
    let (y, truth) = rest.split_at(rows + test);
    let (own, y) = (
        Matrix::from_vec(rows, d, x[..rows * d].to_vec()),
        &y[..rows],
    );
    let (own, x) = (
        own.unwrap(),
        Matrix::from_vec(test, d, x[rows * d..].to_vec()),
    );
    let (x, truth) = (x.unwrap(), truth.to_vec());
    let classes: Vec<usize> = y.iter().map(|&y| y as usize).collect();
    let mut rng = Rng::seed_from_u64(of("seed").map_or(1, |s| s.parse().expect("a number")));
    let mut run = || {
        let start = Instant::now();
        if kind < 2 {
            let m = set!(MlpRegressor::new().counts(kind == 1), more());
            let m = m.fit(&own, y, &mut rng).unwrap();
            let took = start.elapsed().as_secs_f64();
            (took, m.predict(&x).unwrap(), m.epochs())
        } else {
            let m = set!(MlpClassifier::new(), more());
            let m = m.fit(&own, &classes, &mut rng).unwrap();
            let took = start.elapsed().as_secs_f64();
            let p = m.predict_proba(&x).unwrap();
            (took, p.as_slice().to_vec(), m.epochs())
        }
    };
    let on = of("device").map_or(Device::Cpu, device);
    let fits: usize = of("fits").map_or(1, |n| n.parse().expect("a number"));
    for left in (0..fits).rev() {
        if left == 0 {
            let _before = device_clock(on);
        }
        let (took, p, (epochs, kept)) = match of("threads") {
            Some(n) => looma::with_max_threads(n.parse().expect("a number"), &mut run),
            None => run(),
        };
        assert_eq!(p.len(), truth.len());
        let off = p.iter().zip(&truth).map(|(p, t)| (p - t).powi(2));
        let error = off.sum::<f64>() / p.len() as f64;
        println!(
            "{took:.3} s\terror {error:.6}\t{} networks, {epochs} epochs\t{} MB",
            kept.len(),
            peak()
        );
    }
    if let Some(times) = device_clock(on) {
        eprintln!("the last fit and its answers: {times}");
    }
}
