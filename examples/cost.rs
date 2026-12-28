//! What a fit costs: `cost TABLE.bin MODEL` trains one model on a table of
//! `against_mimir make` in a fresh process, as `benches/mimir/cost.py` does
//! with other libraries, and prints the library, the table, the model, the
//! seconds, the seconds of processor time over all cores, the MiB that memory
//! rose by above the table, the heap allocations, and the error (squared, or
//! the share answered wrong for support vector machines); then the seconds of processor time and the allocations to answer 100,000 rows.
#![allow(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// A size of `/proc/self/status` in MiB.
fn memory(what: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = s.lines().find(|l| l.starts_with(what)).unwrap();
    let kib: f64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
    kib / 1024.0
}

/// Processor seconds of the process so far, to a hundredth.
fn cpu() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let after = s.rsplit(')').next().unwrap();
    let ticks = |i| -> f64 { after.split_whitespace().nth(i).unwrap().parse().unwrap() };
    (ticks(11) + ticks(12)) / 100.0
}

type Answer = Box<dyn FnMut(&Matrix, &mut Matrix)>;

fn fit(model: &str, k: usize, x: &Matrix, y: &[f64]) -> Answer {
    let rng = &mut Rng::seed_from_u64(1);
    let labels: Vec<usize> = y.iter().map(|&v| v as usize).collect();
    macro_rules! classes {
        ($m:expr) => {{
            let m = $m.unwrap();
            Box::new(move |x: &Matrix, o: &mut Matrix| m.predict_proba_into(x, o).unwrap())
        }};
    }
    macro_rules! values {
        ($m:expr) => {{
            let m = $m.unwrap();
            Box::new(move |x: &Matrix, o: &mut Matrix| m.predict_into(x, o.as_mut_slice()).unwrap())
        }};
    }
    macro_rules! labels {
        ($m:expr) => {{
            let (m, mut own) = ($m.unwrap(), Vec::new());
            Box::new(move |x: &Matrix, o: &mut Matrix| {
                own.resize(x.rows(), 0);
                m.predict_into(x, &mut own).unwrap();
                let o = o.as_mut_slice();
                o.fill(0.0);
                for (p, &c) in o.chunks_exact_mut(k).zip(&own) {
                    p[c] = 1.0;
                }
            })
        }};
    }
    // Lines in the first trees, the default, in all of them, or in none.
    macro_rules! boosted {
        ($m:expr) => {
            match model {
                "boosted_trees_lines" => $m.linear_leaves(true),
                "boosted_trees_plain" => $m.linear_leaves(false),
                _ => $m,
            }
        };
    }
    match model {
        "boosted_trees" | "boosted_trees_lines" | "boosted_trees_plain" if k < 2 => {
            let loss = if k == 1 {
                Loss::Poisson
            } else {
                Loss::SquaredError
            };
            let m = GradientBoostingRegressor::new(100)
                .max_depth(6)
                .learning_rate(0.1);
            values!(boosted!(m.loss(loss)).fit(x, y, rng))
        }
        "boosted_trees" | "boosted_trees_lines" | "boosted_trees_plain" => {
            let m = GradientBoostingClassifier::new(100)
                .max_depth(6)
                .learning_rate(0.1);
            classes!(boosted!(m).fit(x, &labels, rng))
        }
        "neural_net" if k < 2 => values!(MlpRegressor::new().counts(k == 1).fit(x, y, rng)),
        "neural_net" => classes!(MlpClassifier::new().fit(x, &labels, rng)),
        "random_forest" if k < 2 => {
            values!(RandomForestRegressor::new(50).max_depth(12).fit(x, y, rng))
        }
        "random_forest" => {
            classes!(RandomForestClassifier::new(50)
                .max_depth(12)
                .fit(x, &labels, rng))
        }
        "logistic" => classes!(LogisticRegression::new().fit(x, &labels)),
        "naive_bayes" => classes!(GaussianNb::new().fit(x, &labels)),
        "neighbors" => classes!(KnnClassifier::new().k(50).fit(x, &labels)),
        "linear_svm" => labels!(LinearSvc::new().fit(x, &labels, rng)),
        "svm" => labels!(Svc::new().fit(x, &labels)),
        _ => panic!("no model {model}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, model) = (&args[0], args[1].as_str());
    let bytes = std::fs::read(path).expect("run `against_mimir make` first");
    let (words, _) = bytes.as_chunks::<4>();
    let head = |i: usize| u32::from_le_bytes(words[i]) as usize;
    let (n, test, d, k) = (head(0), head(1), head(2), head(3));
    let numbers = |from: usize, to: usize| -> Vec<f64> {
        let w = &words[4 + from..4 + to];
        w.iter()
            .map(|w| f64::from(f32::from_le_bytes(*w)))
            .collect()
    };
    let rows = match model {
        "neighbors" => n.min(100_000),
        "svm" => n.min(20_000),
        _ => n,
    };
    let answered = if matches!(model, "neighbors" | "svm") {
        10_000
    } else {
        test
    };
    let cells = (n + test) * d;
    let x = Matrix::from_vec(rows, d, numbers(0, rows * d)).unwrap();
    let xt = Matrix::from_vec(answered, d, numbers(n * d, (n + answered) * d)).unwrap();
    let y = numbers(cells, cells + rows);
    let truth = numbers(cells + n + test, cells + n + test + answered * k.max(1));
    drop(bytes);

    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let (held, used, made) = (memory("VmRSS"), cpu(), ALLOCS.load(Relaxed));
    let start = Instant::now();
    let mut answer = fit(model, k, &x, &y);
    let secs = start.elapsed().as_secs_f64();
    let made = ALLOCS.load(Relaxed) - made;
    let used = cpu() - used;
    let rose = memory("VmHWM") - held;

    let mut out = Matrix::zeros(answered, k.max(1));
    answer(&xt, &mut out);
    let start = cpu();
    let before = ALLOCS.load(Relaxed);
    // Ten times, for the clock ticks a hundred times a second.
    for _ in 0..10 {
        answer(&xt, &mut out);
    }
    let answers = (ALLOCS.load(Relaxed) - before) / 10;
    let answering = (cpu() - start) / 10.0;
    let error = if model.ends_with("svm") {
        let best = |p: &[f64]| (0..k).max_by(|&a, &b| p[a].total_cmp(&p[b]));
        let rows = out.as_slice().chunks(k).zip(truth.chunks(k));
        rows.filter(|(o, t)| best(o) != best(t)).count() as f64 / answered as f64
    } else {
        let off = out
            .as_slice()
            .iter()
            .zip(&truth)
            .map(|(o, t)| (o - t).powi(2));
        off.sum::<f64>() / truth.len() as f64
    };
    let name = std::path::Path::new(path)
        .file_stem()
        .unwrap()
        .to_str()
        .unwrap();
    println!(
        "ferrostat\t{name}\t{model}\t{secs:.3}\t{used:.2}\t{rose:.0}\t{made}\t{error:.7}\t{answering:.3}\t{answers}"
    );
}
