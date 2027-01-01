//! Trains a classifier of pictures on CIFAR-10, Fashion-MNIST or MNIST:
//!
//! `cargo run --release --example pictures -- DIR cifar|fashion|mnist [option=value]...`
//!
//! `warm=1` trains once more before the fit that is measured, and `fits=N` measures as
//! many, each from a seed of its own. With `FERROSTAT_CLOCK` in the environment it tells
//! where a GPU's time went.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::data::read_idx;
use ferrostat::engine::{device_clock, Device};
use ferrostat::ml::{ConvClassifier, Pictures};
use ferrostat::random::Rng;
use std::time::Instant;

fn cifar(dir: &str, names: &[&str]) -> (Vec<u8>, Vec<usize>) {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for n in names {
        let b = std::fs::read(format!("{dir}/cifar-10-batches-bin/{n}")).unwrap();
        for r in b.as_chunks::<3073>().0 {
            y.push(r[0].into());
            x.extend_from_slice(&r[1..]);
        }
    }
    (x, y)
}

fn idx(dir: &str, name: &str) -> (Vec<u8>, Vec<usize>) {
    let read = |part: &str| read_idx(format!("{dir}/{name}-{part}-ubyte.gz")).unwrap().1;
    let y = read("labels-idx1").into_iter().map(usize::from).collect();
    (read("images-idx3"), y)
}

/// Processor seconds of this process, and its peak memory in MB (Linux).
fn cost() -> (f64, f64) {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<&str> = stat.rsplit(") ").next().unwrap_or("").split(' ').collect();
    let of = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let peak = (status.lines())
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|l| l.trim().trim_end_matches(" kB").parse::<f64>().ok());
    ((of(11) + of(12)) / 100.0, peak.unwrap_or(0.0) / 1024.0)
}

fn device(name: &str) -> Device {
    match name {
        "metal" => Device::Metal,
        "cuda" => Device::Cuda(0),
        "rocm" => Device::Rocm(0),
        _ => Device::Cpu,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, data) = (&args[0], args[1].as_str());
    let ((x, y), (tx, ty), size) = if data == "cifar" {
        let train = ["1", "2", "3", "4", "5"].map(|i| format!("data_batch_{i}.bin"));
        let train: Vec<&str> = train.iter().map(String::as_str).collect();
        (
            cifar(dir, &train),
            cifar(dir, &["test_batch.bin"]),
            [32, 32, 3],
        )
    } else {
        let dir = format!("{dir}/{data}");
        (idx(&dir, "train"), idx(&dir, "t10k"), [28, 28, 1])
    };
    let x = Pictures::new(&x, size).unwrap().planes();
    let tx = Pictures::new(&tx, size).unwrap().planes();
    let mut m = ConvClassifier::new().flips(data != "mnist");
    let (mut seed, mut fits, mut answers, mut warm) = (1, 1, None, false);
    let mut on = Device::Cpu;
    for a in &args[2..] {
        let (k, v) = a.split_once('=').unwrap();
        m = match k {
            "epochs" => m.epochs(v.parse().unwrap()),
            "batch" => m.batch_size(v.parse().unwrap()),
            "shift" => m.shifts(v.parse().unwrap()),
            "rate" => m.learning_rate(v.parse().unwrap()),
            "smooth" => m.smoothing(v.parse().unwrap()),
            "flips" => m.flips(v == "1"),
            "device" => {
                on = device(v);
                m.device(on)
            }
            "warm" => {
                warm = v == "1";
                m
            }
            "answers" => {
                answers = Some(device(v));
                m
            }
            "widths" => {
                let w: Vec<usize> = v.split(',').map(|v| v.parse().unwrap()).collect();
                m.widths(&w)
            }
            "seed" => {
                seed = v.parse().unwrap();
                m
            }
            "fits" => {
                fits = v.parse().unwrap();
                m
            }
            _ => panic!("no option {k}"),
        };
    }
    if warm {
        m.fit(&x, &y, &mut Rng::seed_from_u64(seed)).unwrap();
        if let Some(times) = device_clock(on) {
            eprintln!("the fit before: {times}");
        }
    }
    let mut all = Vec::new();
    for seed in seed..seed + fits {
        let (t, before) = (Instant::now(), cost().0);
        let mut m = m.fit(&x, &y, &mut Rng::seed_from_u64(seed)).unwrap();
        let (took, used) = (t.elapsed().as_secs_f64(), cost().0 - before);
        if let Some(times) = device_clock(on) {
            eprintln!("the fit: {times}");
        }
        if let Some(d) = answers {
            m = m.to_device(d).unwrap();
        }
        let t = Instant::now();
        let p = m.predict(&tx).unwrap();
        let test = t.elapsed().as_secs_f64();
        let right = p.iter().zip(&ty).filter(|(a, b)| a == b).count();
        all.push(100.0 * right as f64 / ty.len() as f64);
        println!(
            "{data} {:?}: accuracy {:.2} | train {took:.1}s cpu {used:.1}s | test {test:.2}s | {:.0} MB",
            &args[2..],
            all[all.len() - 1],
            cost().1,
        );
    }
    if all.len() > 1 {
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        println!("{} fits: accuracy {mean:.3}", all.len());
    }
}
