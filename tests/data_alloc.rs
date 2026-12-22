//! Epochs of streams allocate nothing after the first, on any thread.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::data::{Classes, CsvShards, Dataset, ParquetShards, Source, Stream, Synthetic};
use ferrostat::nn::{optim::Optimizer, Activation, BatchNorm, Dropout, Linear, Sequential};
use ferrostat::random::Rng;
use ferrostat::tensor::Tape;
use ferrostat::train::{self, Replica, Trainer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates every call to the system allocator unchanged; it only
// counts allocations on the side.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations of the last of a few epochs.
fn count(source: impl Source, shuffle: bool) -> usize {
    let mut s = Stream::new(source).batch(100).prefetch(3).classes();
    if shuffle {
        s = s.shuffle(1).shuffle_buffer(700);
    }
    let mut last = 0;
    for epoch in 0..12 {
        let before = ALLOCS.load(Relaxed);
        s.start(epoch).unwrap();
        while s.next().unwrap().is_some() {}
        last = ALLOCS.load(Relaxed) - before;
    }
    last
}

/// The allocations of steps 200 to 300 of training a small network.
fn steps(options: impl Fn(Trainer<'_>) -> Trainer<'_>, replicas: usize) -> usize {
    let new = || {
        let mut t = Tape::new();
        let rng = &mut Rng::seed_from_u64(1);
        let net = Sequential::new()
            .add(Linear::new(&mut t, 4, 16, rng).unwrap())
            .add(BatchNorm::new_1d(&mut t, 16).unwrap())
            .add(Activation::Relu)
            .add(Dropout::new(0.1, 1).unwrap())
            .add(Linear::new(&mut t, 16, 2, rng).unwrap());
        (t, net)
    };
    let mut data = Stream::new(Synthetic::new(30_000, 4, 3, 1))
        .batch(100)
        .classes();
    let (mut t, mut net) = new();
    let at = [const { AtomicUsize::new(0) }; 2];
    let trainer = Trainer::new(train::cross_entropy)
        .on_step(|s| {
            if let Some(at) = at.get((s.index.wrapping_sub(200)) / 98) {
                at.store(ALLOCS.load(Relaxed), Relaxed);
            }
            Ok(ControlFlow::Continue(()))
        })
        .replicas((0..replicas).map(|_| {
            let (t, net) = new();
            Replica::new(t, net)
        }));
    options(trainer)
        .fit(&mut net, &mut t, &mut Optimizer::adam(0.01), &mut data)
        .unwrap();
    let [a, b] = at.map(AtomicUsize::into_inner);
    b - a
}

// One test, for the count is of the whole process.
#[test]
fn epochs_do_not_allocate() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for shuffle in [false, true] {
        assert_eq!(count(Synthetic::new(50_000, 4, 9, 1), shuffle), 0);
        let names = ["cat", "dog", "emu"].map(String::from).to_vec();
        let path = dir.join("table_full.parquet");
        let s = ParquetShards::new([path], "kind", &Classes::Named(names)).unwrap();
        assert_eq!(count(s, shuffle), 0);
        let csv = std::env::temp_dir().join(format!("ferrostat-alloc-{}.csv", std::process::id()));
        std::fs::write(&csv, format!("a,b\n{}", "1.5,2\n3e1,1\n".repeat(3000))).unwrap();
        let gz = dir.join("table.csv.gz");
        for path in [&csv, &gz] {
            let s = CsvShards::new([path; 5], "b", &Classes::Numbers).unwrap();
            assert_eq!(count(s, shuffle), 0);
        }
        std::fs::remove_file(csv).unwrap();
    }
    assert_eq!(steps(|t| t, 0), 0, "plain");
    println!(
        "micro {}",
        steps(|t| t.micro_batch(30).dynamic_loss_scale(), 0)
    );
    assert_eq!(steps(|t| t.memory_budget(60_000), 0), 0, "budget");
    assert_eq!(steps(|t| t, 3), 0, "replicas");
}
