//! Models of other formats as `.mim` files: GGUF against the files that
//! mimir's own tool converted, a Hugging Face checkpoint, ONNX, and files
//! that are damaged.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::llm::Pretrained;
use ferrostat::map::Map;
use ferrostat::model::{import, import_maps, Dim, Feed, ImportOptions, Model};
use ferrostat::vision::Clip;
use ferrostat::StatError;
use mim::export::Format;
use mim::import::{HfFiles, LlamaOptions};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A folder that is removed with its files.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("ferrostat-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes the weights and metadata of a converted model as GGUF, without the
/// constants of its graph.
fn gguf(from: &Path, to: &Path) {
    let b = std::fs::read(from).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let mut w = mim::Writer::new();
    for t in f.tensors().filter(|t| !t.name.starts_with("mim.")) {
        w.add_tensor(t.name, t.dtype, t.shape.dims(), f.tensor_data(&t))
            .unwrap();
    }
    let md = f.section(mim::SectionKind::METADATA).unwrap();
    w.add_section(mim::SectionKind::METADATA, false, f.section_bytes(&md))
        .unwrap();
    let b = w.to_vec().unwrap();
    let f = mim::File::parse(&b).unwrap();
    mim::export::write_file(&f, Format::Gguf, to).unwrap();
}

/// The options the fixtures were converted with.
fn exact() -> ImportOptions {
    ImportOptions {
        graph: Some(LlamaOptions {
            context: 64,
            ..LlamaOptions::default()
        }),
        ..ImportOptions::default()
    }
}

fn logits(path: &Path, ids: &[i32]) -> Vec<u32> {
    let m = Model::open(path).unwrap();
    let mut s = m.session().unwrap();
    let places: Vec<i32> = (0..).take(ids.len()).collect();
    let (tokens, at) = (m.inputs()[0].name.clone(), m.inputs()[1].name.clone());
    s.run(&[
        (&tokens, Feed::Ints(ids, &[1, ids.len()])),
        (&at, Feed::Ints(&places, &[1, ids.len()])),
    ])
    .unwrap();
    let out = m.outputs()[0].name.clone();
    s.floats(&out)
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn gguf_models_compute_what_the_references_do() {
    let dir = Dir::new("gguf");
    for family in ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"] {
        let want = fixture(&format!("llm/{family}-exact.mim"));
        let (from, to) = (dir.at("m.gguf"), dir.at("m.mim"));
        gguf(&want, &from);
        import(&[&from], &to, &exact()).unwrap();
        let ids = [1, 7, 30, 12, 9, 41];
        assert_eq!(logits(&to, &ids), logits(&want, &ids), "{family}");
        let of = |p: &Path| {
            let mut m = Pretrained::open(p).unwrap();
            m.start(8).unwrap();
            let ids = ids.map(|i| i as u32);
            let y = m.feed(&ids).unwrap();
            y.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(of(&to), of(&want), "{family}");
    }
}

#[test]
fn a_hugging_face_model_is_described_by_the_files_beside_it() {
    let dir = Dir::new("clip");
    let (from, to) = (fixture("import/clip/model.safetensors"), dir.at("m.mim"));
    import(&[&from], &to, &ImportOptions::default()).unwrap();
    let clip = Clip::open(&to).unwrap();
    assert!(clip.width() > 0 && !clip.tokens("a cat").is_empty());

    // The same weights alone.
    let map = Map::read(&from).unwrap();
    let none = ImportOptions {
        hashes: false,
        ..ImportOptions::default()
    };
    import_maps(&[map], &HfFiles::default(), &to, &none).unwrap();
    assert!(Clip::open(&to).is_err());
    let (a, b) = (std::fs::read(&from).unwrap(), std::fs::read(&to).unwrap());
    let a = mim::import::parse(&a).unwrap();
    let b = mim::File::parse(&b).unwrap();
    assert_eq!(b.tensors().count(), a.tensors.len());
    for t in &a.tensors {
        assert_eq!(b.tensor_data(&b.tensor(&t.name).unwrap()), &*t.data);
    }
}

#[test]
fn an_onnx_model_runs() {
    let dir = Dir::new("onnx");
    let (from, to) = (fixture("import/tiny-cnn.onnx"), dir.at("m.mim"));
    import(&[&from], &to, &ImportOptions::default()).unwrap();
    let run = |m: Model| {
        let shape: Vec<usize> = m.inputs()[0]
            .shape
            .iter()
            .map(|d| match d {
                Dim::Size(n) => *n,
                Dim::Symbol { .. } => 2,
            })
            .collect();
        let x: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| (i as f32 * 0.7).sin())
            .collect();
        let name = m.inputs()[0].name.clone();
        let mut s = m.session().unwrap();
        s.run(&[(&name, Feed::Floats(&x, &shape))]).unwrap();
        s.floats(&m.outputs()[0].name).unwrap().to_vec()
    };
    let a = run(Model::open(&to).unwrap());
    let b = run(Model::open(fixture("mim/onnx-tiny-cnn.mim")).unwrap());
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(&b) {
        assert!((a - b).abs() < 1e-5, "{a} for {b}");
    }
}

/// Every cut, and changes of single bytes, give an error or a file, and
/// leave no file behind an error.
#[test]
fn damaged_files_are_errors() {
    let dir = Dir::new("damaged");
    let to = dir.at("m.mim");
    // A Llama without its hyperparameters, which a graph needs.
    let options = ImportOptions {
        graph: None,
        ..ImportOptions::default()
    };
    let go = |b: &[u8]| {
        let map = Map::from_bytes(b).unwrap();
        import_maps(&[map], &HfFiles::default(), &to, &options)
    };
    let whole = std::fs::read(fixture("import/tiny.gguf")).unwrap();
    go(&whole).unwrap();
    std::fs::remove_file(&to).unwrap();
    for n in 0..whole.len() - 32 {
        assert!(go(&whole[..n]).is_err(), "the first {n} bytes");
        assert!(!to.exists());
    }
    for at in 0..whole.len() {
        for flip in [1, 0x80, 0xFF] {
            let mut b = whole.clone();
            b[at] ^= flip;
            if go(&b).is_ok() {
                std::fs::remove_file(&to).unwrap();
            }
            assert!(!to.exists());
        }
    }

    let from = fixture("import/tiny.gguf");
    assert!(import(&[&from], &to, &ImportOptions::default()).is_err());
    let none: [&Path; 0] = [];
    assert!(import(&none, &to, &options).is_err());
    let e = import(&[dir.at("no.gguf")], &to, &options).unwrap_err();
    assert!(matches!(e, StatError::InvalidParameter(_)));
    let e = import(&[&from], dir.at("no/m.mim"), &options).unwrap_err();
    assert!(matches!(e, StatError::Io(_)), "{e}");
    // The same tensors twice.
    assert!(import(&[&from, &from], &to, &options).is_err());
    assert!(!to.exists());
}

/// A safetensors file of vectors of floats.
fn safetensors(to: &Path, tensors: &[(&str, &[f32])]) {
    let (mut head, mut data) = (Vec::new(), Vec::new());
    for (name, v) in tensors {
        let at = data.len();
        data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        head.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{at},{}]}}"#,
            v.len(),
            data.len()
        ));
    }
    let head = format!("{{{}}}", head.join(","));
    let mut b = (head.len() as u64).to_le_bytes().to_vec();
    b.extend(head.bytes());
    b.extend(data);
    std::fs::write(to, b).unwrap();
}

#[test]
fn the_parts_of_a_checkpoint_are_one_model() {
    let dir = Dir::new("parts");
    let (a, b, to) = (dir.at("1"), dir.at("2"), dir.at("m.mim"));
    safetensors(&a, &[("x", &[1.0, 2.0]), ("z", &[-0.0])]);
    safetensors(&b, &[("y", &[3.0, 4.0, 5.0])]);
    import(&[&a, &b], &to, &ImportOptions::default()).unwrap();
    let all = std::fs::read(&to).unwrap();
    let f = mim::File::parse(&all).unwrap();
    f.verify_hashes().unwrap();
    let names: Vec<&str> = f.tensors().map(|t| t.name).collect();
    assert_eq!(names, ["x", "y", "z"]);
    let of = |name: &str| f.tensor_data(&f.tensor(name).unwrap()).to_vec();
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    assert_eq!(of("x"), bytes(&[1.0, 2.0]));
    assert_eq!(of("y"), bytes(&[3.0, 4.0, 5.0]));
    assert_eq!(of("z"), bytes(&[-0.0]));

    // A configuration that is damaged is an error, not left out.
    std::fs::write(dir.at("config.json"), "{").unwrap();
    assert!(import(&[&a, &b], &to, &ImportOptions::default()).is_err());
}
