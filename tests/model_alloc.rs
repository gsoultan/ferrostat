//! A session that has run once with inputs of some shapes runs again with
//! such inputs without an allocation, on any thread.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::model::{Dim, Feed, Model};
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

#[test]
fn repeated_runs_allocate_nothing() {
    for name in [
        "torch-tiny-llama-kv",
        "torch-tiny-llama",
        "torch-tiny-gpt",
        "torch-tiny-cnn",
        "torch-audio",
        "onnx-tiny-cnn",
        "compat-tiny-llama",
        "compat-graph",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/mim")
            .join(format!("{name}.mim"));
        let m = Model::open(path).unwrap();
        let mut s = m.session().unwrap();
        let ins: Vec<_> = m
            .inputs()
            .iter()
            .map(|i| {
                let size = |d: &Dim| if let Dim::Size(n) = d { *n } else { 2 };
                let shape: Vec<usize> = i.shape.iter().map(size).collect();
                let n: usize = shape.iter().product();
                let float = matches!(i.dtype, mim::DType::F32 | mim::DType::F16);
                (i.name.as_str(), float, shape, vec![0.5; n], vec![1; n])
            })
            .collect();
        let feeds: Vec<(&str, Feed<'_>)> = ins
            .iter()
            .map(|(name, float, shape, f, i)| {
                let feed = if *float {
                    Feed::Floats(f, shape)
                } else {
                    Feed::Ints(i, shape)
                };
                (*name, feed)
            })
            .collect();
        // Threads that have not helped yet get their scratch when they do.
        let mut last = 0;
        for _ in 0..200 {
            let before = ALLOCS.load(Relaxed);
            for _ in 0..50 {
                s.run(&feeds).unwrap();
            }
            last = ALLOCS.load(Relaxed) - before;
            if last == 0 {
                break;
            }
        }
        assert_eq!(last, 0, "{name}");
        println!("{name}");
    }
}
