//! Epochs of streams allocate nothing after the first, on any thread.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::data::{Classes, CsvShards, Dataset, ParquetShards, Source, Stream, Synthetic};
use std::alloc::{GlobalAlloc, Layout, System};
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
}
