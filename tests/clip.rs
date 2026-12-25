//! CLIP against Hugging Face Transformers, and its pictures against Pillow.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::vision::{Clip, Image};
use ferrostat::StatError;
use std::path::PathBuf;

const TEXTS: [&str; 2] = ["cat a", "dog"];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vision")
        .join(format!("{name}.mim"))
}

fn open() -> Clip {
    Clip::open(path("clip")).unwrap()
}

fn bytes(name: &str) -> Vec<u8> {
    let b = std::fs::read(path("ref")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    f.tensor_data(&f.tensor(name).unwrap()).to_vec()
}

fn floats(name: &str) -> Vec<f32> {
    let b = bytes(name);
    let (w, _) = b.as_chunks::<4>();
    w.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

/// The picture that the reference script draws.
fn pattern(w: usize, h: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(3 * w * h);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let n = x * 7 + y * 13 + c * 50 + (x * y) % 31 * 5 + ((x / 5 + y / 3) % 2) * 90;
                v.push(u8::try_from(n % 256).unwrap());
            }
        }
    }
    v
}

#[test]
fn embeddings_are_those_of_transformers() {
    let mut m = open();
    assert_eq!(m.tokens(TEXTS[0]), [516, 513, 97, 517]);
    assert!((m.scale() - 2.659_199_953_079_223_6f64.exp()).abs() < 1e-5);
    let got = m.embed_texts(&TEXTS).unwrap();
    let d = worst(&got, &floats("text"));
    assert!(d < 1e-6, "texts are off by {d}");
    let mut got = Vec::new();
    m.embed_pixels_into(&floats("pixels"), &mut got).unwrap();
    let d = worst(&got, &floats("image"));
    assert!(d < 1e-6, "the picture is off by {d}");
    let mut p = Vec::new();
    m.scores_into(
        &got,
        &m.fork().unwrap().embed_texts(&TEXTS).unwrap(),
        &mut p,
    )
    .unwrap();
    assert_eq!(p.len(), 2);
    assert!((p[0] + p[1] - 1.0).abs() < 1e-12);
}

#[test]
fn pictures_are_seen_as_pillow_resizes_them() {
    let mut m = open();
    let c = *m.config();
    let n = c.image_size * c.image_size;
    let sizes = [
        (32, 32),
        (64, 48),
        (100, 333),
        (501, 77),
        (20, 11),
        (33, 32),
        (9, 200),
        (1, 3),
        (1200, 900),
    ];
    let mut got = Vec::new();
    for (w, h) in sizes {
        let rgb = pattern(w, h);
        m.prepare_into(&[Image::new(&rgb, w, h).unwrap()], &mut got)
            .unwrap();
        let want = bytes(&format!("seen|{w}|{h}"));
        for (i, &x) in want.iter().enumerate() {
            let (px, ch) = (i / 3, i % 3);
            let x = ((f64::from(x) / 255.0 - c.mean[ch]) / c.std[ch]) as f32;
            assert_eq!(got[ch * n + px], x, "{w} by {h}: pixel {px}");
        }
    }
    // A line as long as a picture may be is no more work than another.
    let line = vec![9; 3 * 10_000_000];
    m.prepare_into(&[Image::new(&line, 1, 10_000_000).unwrap()], &mut got)
        .unwrap();
}

#[test]
fn many_at_once_are_as_one_at_a_time() {
    let mut m = open();
    let drawn: Vec<(usize, usize, Vec<u8>)> = (1..20)
        .map(|i| (10 + 7 * i, 90 - 3 * i, pattern(10 + 7 * i, 90 - 3 * i)))
        .collect();
    let images: Vec<Image<'_>> = drawn
        .iter()
        .map(|(w, h, v)| Image::new(v, *w, *h).unwrap())
        .collect();
    let all = m.embed_images(&images).unwrap();
    for (img, v) in images.iter().zip(all.chunks_exact(m.width())) {
        assert!(worst(&m.embed_images(&[*img]).unwrap(), v) < 1e-6);
    }
    let long = "a cat and a dog, 12 cats! ".repeat(20);
    let texts: Vec<&str> = (0..40).map(|i| &long[..i * 13 % 300]).collect();
    let all = m.embed_texts(&texts).unwrap();
    for (t, v) in texts.iter().zip(all.chunks_exact(m.width())) {
        assert!(worst(&m.embed_texts(&[t]).unwrap(), v) < 1e-6, "{t}");
        assert!(m.tokens(t).len() <= m.config().context);
    }
    assert!(m.embed_images(&[]).unwrap().is_empty());
    assert!(m.embed_texts::<&str>(&[]).unwrap().is_empty());
}

#[test]
fn patches_come_from_the_layer_asked_for() {
    let mut m = open();
    let c = *m.config();
    let pixels = floats("pixels");
    let (mut last, mut before) = (Vec::new(), Vec::new());
    m.patches_into(&pixels, 0, &mut last).unwrap();
    m.patches_into(&[&pixels[..], &pixels].concat(), 1, &mut before)
        .unwrap();
    assert_eq!(last.len(), c.patches() * c.vision.dim);
    assert_eq!(before.len(), 2 * last.len());
    assert!(worst(&last, &before[..last.len()]) > 1e-3);
    assert_eq!(before[..last.len()], before[last.len()..]);
    assert!(m.patches_into(&pixels, c.vision.layers, &mut last).is_err());
    let e = m.patches_into(&pixels[1..], 0, &mut last).unwrap_err();
    assert!(matches!(e, StatError::DimensionMismatch { .. }));
}

#[test]
fn damaged_files_give_errors() {
    let b = std::fs::read(path("clip")).unwrap();
    let map = |b: &[u8]| ferrostat::map::Map::from_bytes(b).unwrap();
    for i in 0..60 {
        let _ = Clip::from_map(map(&b[..b.len() * i / 60]));
        let mut c = b.clone();
        let at = i * (b.len() - 1) / 60;
        c[at] ^= 0x55;
        let _ = Clip::from_map(map(&c));
    }
    let llm = b"not a model";
    assert!(Clip::from_map(map(llm)).is_err());
}
