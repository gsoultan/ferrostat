//! The vision-language model against mimir's, whose trained projector and
//! adapter it reads.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::llm::{LoraConfig, Pretrained};
use ferrostat::vision::{
    field_examples, Clip, Example, Image, Lesson, TextCodec, Vlm, VlmConfig, VlmTraining,
};
use ferrostat::StatError;
use std::path::PathBuf;

/// Bytes as tokens, from 1 on.
#[derive(Clone, Copy, Debug)]
struct Bytes;

impl TextCodec for Bytes {
    fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        out.extend(text.bytes().map(|b| u32::from(b) + 1));
    }

    fn decode_into(&self, ids: &[u32], out: &mut String) {
        let b: Vec<u8> = ids
            .iter()
            .filter(|i| (1..=256).contains(*i))
            .map(|&i| u8::try_from(i - 1).unwrap())
            .collect();
        out.push_str(&String::from_utf8_lossy(&b));
    }
}

const CFG: VlmConfig = VlmConfig {
    skip: 0,
    tiles: 0,
    max_rows: 0,
    max_answer: 12,
    eos: 300,
};
const FIELDS: [&str; 2] = ["invoice number", "total"];
const VALUES: [[&str; 2]; 4] = [
    ["A-17", "120.50"],
    ["B-02", "88.00"],
    ["C-33", "9.99"],
    ["D-41", "1500"],
];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.mim"))
}

fn parts() -> (Clip, Pretrained) {
    (
        Clip::open(path("vision/clip")).unwrap(),
        Pretrained::open(path("llm/llama-exact")).unwrap(),
    )
}

/// mimir's trained model.
fn trained() -> Vlm<Bytes> {
    let (clip, mut lm) = parts();
    lm.load_adapter(path("vlm/adapter")).unwrap();
    Vlm::open(path("vlm/projector"), clip, lm, Bytes).unwrap()
}

fn floats(name: &str) -> Vec<f32> {
    let b = std::fs::read(path("vlm/ref")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let (w, _) = f.tensor_data(&f.tensor(name).unwrap()).as_chunks::<4>();
    w.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

/// The largest difference over the largest value.
fn off(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    d.fold(0.0, |m: f32, d| if d > m || d.is_nan() { d } else { m }) / top
}

/// A page of 60 × 90 pixels with a band and blocks of text of two colors,
/// as the invoices of different suppliers look different.
fn invoice(i: usize) -> Vec<u8> {
    let (band, text, blocks) = [
        ([200, 30, 30], [20, 20, 20], 1),
        ([30, 30, 200], [20, 20, 20], 3),
        ([30, 160, 30], [120, 120, 120], 2),
        ([220, 200, 40], [60, 30, 200], 4),
    ][i];
    let mut v = Vec::new();
    for y in 0..90 {
        for x in 0..60 {
            let line = y >= 25 && (y - 25) / 12 < blocks && (y - 25) % 12 < 6;
            v.extend_from_slice(match (y < 15, line && x > 5 && x < 55) {
                (true, _) => &band,
                (_, true) => &text,
                _ => &[255u8; 3],
            });
        }
    }
    v
}

fn seen(m: &mut Vlm<Bytes>, i: usize, tiles: usize) -> Vec<f32> {
    let page = invoice(i);
    let mut out = Vec::new();
    m.set_config(VlmConfig { tiles, ..CFG }).unwrap();
    m.see_into(&Image::new(&page, 60, 90).unwrap(), &mut out)
        .unwrap();
    m.set_config(CFG).unwrap();
    out
}

#[test]
fn it_sees_and_answers_as_mimir_does() {
    let mut m = trained();
    assert_eq!(*m.config(), CFG);
    // The page and six tiles of 30 pixels, of 16 patches each.
    let tiles = seen(&mut m, 0, 2);
    assert_eq!(tiles.len(), 7 * 16 * 16);
    assert!(off(&tiles, &floats("tiles")) < 2e-6);
    assert!(off(&seen(&mut m, 1, 0), &floats("whole")) < 2e-6);
    for (i, want) in VALUES.iter().enumerate() {
        let page = invoice(i);
        let page = Image::new(&page, 60, 90).unwrap();
        assert_eq!(m.fields(&page, &FIELDS).unwrap(), want);
        let one = seen(&mut m, i, 0);
        assert_eq!(m.ask(&one, " What is the total? ").unwrap(), want[1]);
    }
    // What it was not taught, and so says any which way.
    assert_eq!(m.ask(&tiles, "What is the total?").unwrap(), "1212");
    assert_eq!(m.ask(&tiles, "Who sent it").unwrap(), "1-12~.50.12");
}

#[test]
fn its_loss_and_gradients_are_those_of_mimir() {
    for recompute in [false, true] {
        let mut m = trained();
        m.lm_mut().set_recompute(recompute);
        // The two round products of quantized weights differently.
        m.lm_mut().dequantize().unwrap();
        let (a, b) = (seen(&mut m, 0, 2), seen(&mut m, 1, 0));
        let lessons = [
            Lesson {
                seen: &a,
                question: "What is the total?",
                answer: "120.50",
            },
            Lesson {
                seen: &b,
                question: "Who sent it",
                answer: "me",
            },
        ];
        let want = f64::from(floats("loss")[0]);
        let loss = m.loss(&lessons).unwrap();
        assert!((loss - want).abs() < 2e-6 * want, "{loss} {want}");
        assert!((m.backward(&lessons).unwrap() - loss).abs() < 1e-6 * want);
        let t = m.projector();
        for (i, p) in t.params().enumerate() {
            let g = t.grad(p).unwrap();
            let g: Vec<f32> = g.iter().copied().step_by([1, 1, 31, 1][i]).collect();
            let d = off(&g, &floats(&format!("grad{i}")));
            assert!(d < 2e-5, "parameter {i} is off by {d}");
        }
        let t = m.lm().adapters();
        let g = t.grad(t.params().nth(1).unwrap()).unwrap();
        let g: Vec<f32> = g.iter().copied().step_by(5).collect();
        let d = off(&g, &floats("pair"));
        assert!(d < 2e-5, "a pair is off by {d}");
    }
}

#[test]
fn it_learns_the_fields_of_invoices_and_keeps_them() {
    let (clip, lm) = parts();
    let mut m = Vlm::new(clip, lm, Bytes, CFG, 7).unwrap();
    let pages: Vec<Vec<u8>> = (0..4).map(invoice).collect();
    let page = |i: usize| Image::new(&pages[i], 60, 90).unwrap();
    let examples: Vec<Example<'_>> = (0..4)
        .flat_map(|i| {
            let [a, b] = VALUES[i];
            field_examples(page(i), &[(FIELDS[0], a), (FIELDS[1], b)])
        })
        .collect();
    let how = VlmTraining {
        steps: 80,
        lr: 3e-3,
        lora: Some(LoraConfig {
            targets: [true; 7],
            ..LoraConfig::default()
        }),
        ..VlmTraining::default()
    };
    let mut first = 0.0;
    let last = m
        .train(&examples, &how, |i, l| {
            if i == 0 {
                first = l;
            }
            true
        })
        .unwrap();
    assert!(first > 3.0 && last < 0.1, "{first} {last}");
    let dir = std::env::temp_dir().join(format!("ferrostat-vlm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, a) = (dir.join("projector.mim"), dir.join("adapter.mim"));
    m.save(&p).unwrap();
    m.lm().save_adapter(&a, "", "").unwrap();
    let (clip, mut lm) = parts();
    lm.load_adapter(&a).unwrap();
    let back = Vlm::open(&p, clip, lm, Bytes).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let copy = m.fork().unwrap();
    for mut m in [m, back, copy] {
        for (i, want) in VALUES.iter().enumerate() {
            assert_eq!(m.fields(&page(i), &FIELDS).unwrap(), want);
        }
    }
    // The callback ends the training.
    let (clip, lm) = parts();
    let mut m = Vlm::new(clip, lm, Bytes, CFG, 7).unwrap();
    let mut steps = 0;
    m.train(&examples, &VlmTraining::default(), |_, _| {
        steps += 1;
        steps < 2
    })
    .unwrap();
    assert_eq!(steps, 2);
}

#[test]
fn it_refuses_what_does_not_fit() {
    for cfg in [
        VlmConfig { skip: 99, ..CFG },
        VlmConfig {
            eos: 1 << 20,
            ..CFG
        },
    ] {
        let (clip, lm) = parts();
        assert!(Vlm::new(clip, lm, Bytes, cfg, 0).is_err());
    }
    let (clip, lm) = parts();
    let wrong = Vlm::open(path("vlm/adapter"), clip, lm, Bytes);
    assert!(matches!(wrong, Err(StatError::Unsupported(_))));
    let mut m = trained();
    assert_eq!(m.ask(&[], "?"), Err(StatError::EmptyInput));
    assert!(matches!(
        m.ask(&[0.0; 17], "?"),
        Err(StatError::DimensionMismatch { .. })
    ));
    assert_eq!(m.loss(&[]), Err(StatError::EmptyInput));
    let none = m.train(&[], &VlmTraining::default(), |_, _| true);
    assert_eq!(none, Err(StatError::EmptyInput));
    // A line of pixels, wider than it is cut.
    let line = [9u8; 3 * 5];
    let tiles = VlmConfig { tiles: 9, ..CFG };
    m.set_config(tiles).unwrap();
    let mut out = Vec::new();
    m.see_into(&Image::new(&line, 5, 1).unwrap(), &mut out)
        .unwrap();
    assert_eq!(out.len(), 6 * 16 * 16);
}
