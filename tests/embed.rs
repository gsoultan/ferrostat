//! Text encoders of files against what Hugging Face Transformers answers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::text::{chance, Encoder, Pooling, Unigram};
use ferrostat::StatError;
use std::path::PathBuf;

const TEXTS: [&str; 4] = [
    "Where is my order?",
    "How long does shipping take?",
    "Returns are accepted within 10 days.",
    "Héllo, WORLD",
];
const PAIRS: [(&str, &str); 3] = [
    ("Where is my order?", "Your package ships in 2 days."),
    ("refund", "Returns are accepted within 10 days."),
    ("How long does shipping take?", "Hello world"),
];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/embed")
        .join(format!("{name}.mim"))
}

fn open(name: &str) -> Encoder {
    Encoder::open(path(name)).unwrap()
}

fn words(name: &str) -> Vec<u32> {
    let b = std::fs::read(path("ref")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let t = f.tensor(name).unwrap();
    let (w, _) = f.tensor_data(&t).as_chunks::<4>();
    w.iter().map(|&w| u32::from_le_bytes(w)).collect()
}

fn floats(name: &str) -> Vec<f32> {
    words(name).into_iter().map(f32::from_bits).collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

#[test]
fn embeddings_are_those_of_transformers() {
    for name in ["bert", "xlmr", "nomic"] {
        let mut m = open(name);
        let counts = words(&format!("{name}|counts"));
        for (t, &n) in TEXTS.iter().zip(&counts) {
            assert_eq!(m.tokens(t), n as usize - 2, "{name}: {t}");
        }
        for (pool, key) in [(Pooling::First, "cls"), (Pooling::Mean, "mean")] {
            m.set_pooling(pool).unwrap();
            let want = floats(&format!("{name}|{key}"));
            let got = m.embed(&TEXTS, "").unwrap();
            let d = worst(&got, &want);
            assert!(d < 3e-6, "{name} {key}: off by {d}");
            // One at a time, without the others' padding.
            for (t, want) in TEXTS.iter().zip(want.chunks_exact(m.width())) {
                let d = worst(&m.embed(&[t], "").unwrap(), want);
                assert!(d < 3e-6, "{name} {key}: {t} is off by {d}");
            }
        }
        assert!(m.rank("a", &["b"]).is_err());
        assert!(m.set_pooling(Pooling::Rank).is_err());
    }
}

#[test]
fn scores_are_those_of_transformers() {
    for name in ["bert_rank", "xlmr_rank"] {
        let mut m = open(name);
        assert!(m.reranks());
        let want = floats(&format!("{name}|scores"));
        for (&(q, p), want) in PAIRS.iter().zip(want) {
            let got = m.rank(q, &[p, "days", p]).unwrap();
            assert!((got[0] - want).abs() < 1e-5, "{name}: {} {want}", got[0]);
            assert!((got[2] - want).abs() < 1e-5);
            assert!((0.0..=1.0).contains(&chance(want)));
        }
        let e = m.embed(&TEXTS, "").unwrap_err();
        assert!(matches!(e, StatError::Unsupported(_)));
        assert!(m.set_pooling(Pooling::Mean).is_err());
        // Longer than the context by far.
        let long = "where is my order? ".repeat(100);
        assert!(m.rank(&long, &[&long, "where"]).unwrap()[0].is_finite());
    }
    assert!((chance(0.0) - 0.5).abs() < 1e-7);
}

#[test]
fn prompts_come_before_texts() {
    let mut m = open("xlmr");
    let c = m.config();
    assert_eq!(c.query_prompt, "query: ");
    assert_eq!(c.document_prompt, "passage: ");
    assert_eq!(c.pooling, Pooling::Mean);
    let q = m.embed_queries(&["where is my order?"]).unwrap();
    let same = m.embed(&["query: where is my order?"], "").unwrap();
    assert_eq!(q, same);
    let d = m.embed_documents(&["where is my order?"]).unwrap();
    assert_ne!(q, d);
}

#[test]
fn many_texts_of_all_lengths_keep_their_order() {
    for name in ["bert", "nomic", "xlmr"] {
        let mut m = open(name);
        let long = "where is my order? the package ships in 2 days. ".repeat(40);
        let texts: Vec<&str> = (0..50).map(|i| &long[..(i * 37) % 900]).collect();
        let all = m.embed(&texts, "").unwrap();
        for (i, (t, v)) in texts.iter().zip(all.chunks_exact(m.width())).enumerate() {
            let one = m.embed(&[t], "").unwrap();
            assert!(worst(&one, v) < 1e-5, "{name}: {i}");
            let s: f32 = v.iter().map(|x| x * x).sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
        assert!(m.embed::<&str>(&[], "").unwrap().is_empty());
        // The same on another thread.
        let mut twin = m.fork().unwrap();
        let other = std::thread::scope(|s| s.spawn(|| twin.embed(&texts, "").unwrap()).join());
        assert_eq!(other.unwrap(), m.embed(&texts, "").unwrap());
    }
}

/// mimir's split of a word, by every substring.
fn slow(pieces: &[&str], scores: &[f64], w: &str) -> Vec<u32> {
    let n = w.len();
    let cost = scores.iter().fold(0.0f64, |a, &b| a.min(b)) - 10.0;
    let mut best = vec![(f64::NEG_INFINITY, 0, 0u32); n + 1];
    best[0].0 = 0.0;
    for (start, c) in w.char_indices() {
        let at = best[start].0;
        let end = start + c.len_utf8();
        if at + cost > best[end].0 {
            best[end] = (at + cost, start, 0);
        }
        for end in start + 1..=n {
            let Some(s) = w.get(start..end) else { continue };
            let Some(i) = pieces.iter().skip(1).position(|p| *p == s) else {
                continue;
            };
            if at + scores[i + 1] > best[end].0 {
                best[end] = (at + scores[i + 1], start, i as u32 + 1);
            }
        }
    }
    let (mut out, mut i) = (Vec::new(), n);
    while i > 0 {
        if best[i].2 != 0 || out.last() != Some(&0) {
            out.push(best[i].2);
        }
        i = best[i].1;
    }
    out.reverse();
    out
}

#[test]
fn unigram_finds_the_best_split() {
    // Pieces of a small alphabet, some of several bytes, some twice.
    let letters = ["a", "b", "é", "▁", "日", "ab"];
    let mut state = 7u32;
    let mut next = |n: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as usize % n
    };
    let mut pieces = vec!["<unk>".to_owned(), String::new()];
    for _ in 0..60 {
        let n = 1 + next(4);
        pieces.push((0..n).map(|_| letters[next(6)]).collect());
    }
    let scores: Vec<f64> = (0..pieces.len())
        .map(|_| -(next(100) as f64) / 7.0)
        .collect();
    let tok = Unigram::new(&pieces, &scores, 0, &[]).unwrap();
    let names: Vec<&str> = pieces.iter().map(String::as_str).collect();
    for _ in 0..2000 {
        let n = 1 + next(12);
        let w: String = (0..n)
            .map(|_| ["a", "b", "é", "日", "x"][next(5)])
            .collect();
        let want = slow(&names, &scores, &format!("▁{w}"));
        assert_eq!(tok.encode(&w), want, "{w}");
        let mut some = Vec::new();
        tok.encode_into(&w, 2, &mut some);
        assert_eq!(some, want[..want.len().min(2)]);
    }
    assert!(tok.encode(" \t\n").is_empty());
    assert!(Unigram::new(&["a"], &[0.0, 1.0], 0, &[]).is_err());
    assert!(Unigram::new(&["a"], &[0.0], 1, &[]).is_err());
    assert!(Unigram::new(&["a"], &[f64::NAN], 0, &[]).is_err());
}

#[test]
fn other_files_are_refused() {
    assert!(matches!(
        Encoder::open(path("ref")).unwrap_err(),
        StatError::Unsupported(_)
    ));
    let b = std::fs::read(path("bert")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let md = f.metadata().unwrap().to_owned();
    // The same model with one thing changed.
    let with = |key: &str, v: mim::Value| {
        let mut md = md.clone();
        md.insert(key, v);
        let md = md.encode().unwrap();
        let mut w = mim::Writer::new();
        let all: Vec<_> = f.tensors().collect();
        for t in &all {
            w.add_tensor(t.name, t.dtype, t.shape.dims(), f.tensor_data(t))
                .unwrap();
        }
        w.add_section(mim::SectionKind::METADATA, false, &md)
            .unwrap();
        let b = w.to_vec().unwrap();
        Encoder::from_map(ferrostat::map::Map::from_bytes(&b).unwrap())
    };
    use mim::Value::{Int, String as Text};
    assert!(with("bert.pooling_type", Int(1)).is_ok());
    for (key, v) in [
        ("bert.pooling_type", Int(3)),
        ("bert.attention.head_count", Int(5)),
        ("bert.block_count", Int(0)),
        ("bert.block_count", Int(3)),
        ("bert.embedding_length", Text("wide".into())),
        ("bert.feed_forward_length", Int(65)),
        ("bert.context_length", Int(49)),
        ("tokenizer.ggml.cls_token_id", Int(1000)),
        ("tokenizer.ggml.model", Text("gpt2".into())),
        ("general.architecture", Text("llama".into())),
    ] {
        assert!(with(key, v.clone()).is_err(), "{key} {v:?}");
    }
}
