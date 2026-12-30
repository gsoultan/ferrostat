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

/// The count is of the whole process, so the tests take turns.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn repeated_runs_allocate_nothing() {
    let _turn = TURN.lock().unwrap();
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

#[test]
fn feeding_a_language_model_allocates_nothing() {
    use ferrostat::llm::{LoraConfig, Pretrained};
    for name in ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/llm")
            .join(format!("{name}-exact.mim"));
        let mut m = Pretrained::open(path).unwrap();
        for lora in [false, true] {
            if lora {
                m.add_lora(LoraConfig::default()).unwrap();
            }
            m.start(48).unwrap();
            let prompt: Vec<u32> = (3..16).collect();
            let round = |m: &mut Pretrained| {
                m.rewind(0).unwrap();
                m.feed(&prompt).unwrap();
                for t in 0..20 {
                    m.feed(&[t + 5]).unwrap();
                }
            };
            settles(&format!("{name}, adapters {lora}"), || round(&mut m));
        }
    }
}

/// Runs `f` until it allocates nothing: threads that have not helped yet
/// get their scratch when they do.
fn settles(name: &str, mut f: impl FnMut()) {
    let _turn = TURN.lock().unwrap();
    let mut last = 0;
    for _ in 0..200 {
        let before = ALLOCS.load(Relaxed);
        for _ in 0..5 {
            f();
        }
        last = ALLOCS.load(Relaxed) - before;
        if last == 0 {
            break;
        }
    }
    assert_eq!(last, 0, "{name}");
}

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.mim"))
}

#[test]
fn encoders_allocate_nothing_once_warm() {
    use ferrostat::text::Encoder;
    let texts = [
        "Where is my order?",
        "the package",
        "ships in 2 days, naïve café",
    ];
    for name in ["bert", "nomic", "xlmr"] {
        let mut m = Encoder::open(fixture(&format!("embed/{name}"))).unwrap();
        let mut out = Vec::new();
        settles(name, || m.embed_into(&texts, "", &mut out).unwrap());
    }
}

#[test]
fn seeing_and_hearing_allocate_nothing_once_warm() {
    use ferrostat::audio::Whisper;
    use ferrostat::vision::{Clip, Image};
    let mut m = Clip::open(fixture("vision/clip")).unwrap();
    let rgb: Vec<u8> = (0..3 * 90 * 70).map(|i| (i * 7 % 256) as u8).collect();
    let img = Image::new(&rgb, 90, 70).unwrap();
    let (mut a, mut b, mut p) = (Vec::new(), Vec::new(), Vec::new());
    settles("clip", || {
        m.embed_images_into(&[img, img], &mut a).unwrap();
        m.embed_texts_into(&["cat a", "dog"], &mut b).unwrap();
        m.scores_into(&a, &b, &mut p).unwrap();
    });
    let mut m = Whisper::open(fixture("speech/whisper")).unwrap();
    let sound: Vec<f32> = (0..16000).map(|i| ((i * i % 911) as f32).sin()).collect();
    settles("whisper", || {
        m.hear(&sound).unwrap();
        m.feed(&[1, 2, 3]).unwrap();
        for _ in 0..4 {
            m.feed(&[5]).unwrap();
        }
    });
}

#[test]
fn asking_about_a_picture_allocates_nothing_once_warm() {
    use ferrostat::llm::Pretrained;
    use ferrostat::vision::{Clip, Image, TextCodec, Vlm};
    struct Bytes;
    impl TextCodec for Bytes {
        fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
            out.extend(text.bytes().map(|b| u32::from(b) + 1));
        }
        fn decode_into(&self, ids: &[u32], out: &mut String) {
            out.extend(ids.iter().map(|&i| char::from((i % 128) as u8)));
        }
    }
    let clip = Clip::open(fixture("vision/clip")).unwrap();
    let lm = Pretrained::open(fixture("llm/llama-exact")).unwrap();
    let mut m = Vlm::open(fixture("vlm/projector"), clip, lm, Bytes).unwrap();
    let rgb: Vec<u8> = (0..3 * 90 * 70).map(|i| (i * 7 % 256) as u8).collect();
    let img = Image::new(&rgb, 90, 70).unwrap();
    let (mut seen, mut said) = (Vec::new(), String::new());
    settles("vlm", || {
        m.see_into(&img, &mut seen).unwrap();
        said.clear();
        for question in ["What is it?", "Who sent the invoice?"] {
            m.ask_into(&seen, question, &mut said).unwrap();
        }
    });
}

#[test]
fn a_sharded_training_step_allocates_nothing() {
    use ferrostat::engine::{Mesh, Spec};
    for (shape, split) in [([4, 1], false), ([2, 2], true)] {
        let mut m = Mesh::new(&shape, &["data", "model"]).unwrap();
        let data = Spec::over(&["data"]);
        let (up, down) = if split {
            (Spec::over(&["", "model"]), Spec::over(&["model"]))
        } else {
            (data.clone(), data.clone())
        };
        let x = m.shard(&vec![0.5; 16 * 64], &[16, 64], &data).unwrap();
        let w = m.shard(&vec![0.01; 64 * 128], &[64, 128], &up).unwrap();
        let v = m.shard(&vec![0.01; 128 * 8], &[128, 8], &down).unwrap();
        let g = m.graph();
        let h = g.matmul(x, w).unwrap();
        let h = g.tanh(h).unwrap();
        let y = g.matmul(h, v).unwrap();
        let y = g.mul(y, y).unwrap();
        let loss = g.mean(y, &[]).unwrap();
        for (p, d) in [w, v].into_iter().zip(m.grad(loss, &[w, v]).unwrap()) {
            let s = m.graph().mul_scalar(d, 0.01).unwrap();
            let next = m.graph().sub(p, s).unwrap();
            m.assign(p, next).unwrap();
        }
        let mut step = m.record(&[loss]).unwrap();
        let input: Vec<f32> = (0..16 * 64).map(|i| i as f32 * 1e-3).collect();
        let mut out = [0.0];
        settles("a sharded step", || {
            m.set(x, &input).unwrap();
            m.replay(&mut step).unwrap();
            m.read_into(loss, &mut out).unwrap();
        });
        assert!(out[0].is_finite());
        m.forget(step);
    }
}

#[test]
fn any_table_model_answers_without_allocating() {
    use ferrostat::linalg::Matrix;
    use ferrostat::ml::*;
    use ferrostat::random::Rng;
    let mut rng = Rng::seed_from_u64(1);
    let v: Vec<f64> = (0..1200 * 5).map(|_| rng.next_f64()).collect();
    let x = Matrix::from_vec(1200, 5, v).unwrap();
    let y: Vec<f64> = (0..1200)
        .map(|i| x.row(i)[0] + x.row(i)[1] * rng.next_f64())
        .collect();
    let c: Vec<usize> = y.iter().map(|v| (v * 1.4) as usize).collect();
    let forest = RandomForestClassifier::new(10).fit(&x, &c, &mut rng);
    let boosted = GradientBoostingRegressor::new(20).fit(&x, &y, &mut rng);
    let network = MlpClassifier::new().fit(&x, &c, &mut rng).unwrap();
    let files = [
        (
            "line",
            LinearRegression::new().fit(&x, &y).unwrap().to_mim(),
        ),
        (
            "classes",
            LogisticRegression::new().fit(&x, &c).unwrap().to_mim(),
        ),
        ("forest", forest.unwrap().to_mim()),
        ("boosted", boosted.unwrap().to_mim()),
        ("network", network.to_mim()),
        ("bayes", GaussianNb::new().fit(&x, &c).unwrap().to_mim()),
        (
            "neighbours",
            KnnClassifier::new().fit(&x, &c).unwrap().to_mim(),
        ),
        ("machine", Svc::new().fit(&x, &c).unwrap().to_mim()),
        (
            "likely machine",
            Svc::new().probability(true).fit(&x, &c).unwrap().to_mim(),
        ),
        ("values machine", Svr::new().fit(&x, &y).unwrap().to_mim()),
        ("groups", KMeans::new(4).fit(&x, &mut rng).unwrap().to_mim()),
        (
            "mixture",
            GaussianMixture::new(3).fit(&x, &mut rng).unwrap().to_mim(),
        ),
        (
            "unusual",
            IsolationForest::new(20).fit(&x, &mut rng).unwrap().to_mim(),
        ),
        ("axes", Pca::new(2).fit(&x).unwrap().to_mim()),
    ];
    let mut rows: Vec<f32> = x.as_slice().iter().map(|v| *v as f32).collect();
    rows[33] = f32::NAN;
    for (name, file) in files {
        let m = TableModel::from_bytes(&file.unwrap()).unwrap().unwrap();
        let mut out = vec![0.0; 1200 * m.answers().width()];
        settles(name, || m.answer_into(&rows, &mut out).unwrap());
    }
}

#[test]
fn a_network_for_pictures_allocates_nothing_by_the_step_or_answer() {
    use ferrostat::ml::{ConvClassifier, PictureFiles, Pictures};
    use ferrostat::random::Rng;
    let mut r = Rng::seed_from_u64(1);
    let x: Vec<u8> = (0..600 * 12 * 12).map(|_| r.next_u64() as u8).collect();
    let y: Vec<usize> = (0..600)
        .map(|_| (r.next_u64() >> 40) as usize % 3)
        .collect();
    let path = std::env::temp_dir().join(format!("ferrostat-steps-{}", std::process::id()));
    std::fs::write(&path, &x).unwrap();
    // Each half of the memory has about a third.
    let files = PictureFiles::open(&[&path], [12, 12, 1]).unwrap().memory(0);
    let x = Pictures::new(&x, [12, 12, 1]).unwrap();
    let fit = |epochs: f64, from_files: bool| {
        let m = ConvClassifier::new().widths(&[8, 20]).batch_size(200);
        let (m, mut rng) = (m.epochs(epochs), Rng::seed_from_u64(1));
        if from_files {
            m.fit_files(&files, &y, &mut rng).unwrap()
        } else {
            m.fit(&x, &y, &mut rng).unwrap()
        }
    };
    for from_files in [false, true] {
        let count = |epochs: f64| {
            let _turn = TURN.lock().unwrap();
            let before = ALLOCS.load(Relaxed);
            fit(epochs, from_files);
            ALLOCS.load(Relaxed) - before
        };
        // As many for 9 more steps, whatever the pool's threads need at first.
        let more = (0..50).any(|_| count(1.0) == count(4.0));
        assert!(
            more,
            "{} for 3 steps, {} for 12, files: {from_files}",
            count(1.0),
            count(4.0)
        );
    }
    std::fs::remove_file(&path).unwrap();

    let m = fit(1.0, false);
    let mut p = vec![0.0; 600 * 3];
    settles("pictures", || m.predict_proba_into(&x, &mut p).unwrap());
}
