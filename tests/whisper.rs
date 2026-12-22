//! Whisper against a computation in 64 bits and mimir's transcripts.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::audio::{Speech, Whisper};
use ferrostat::StatError;
use std::path::PathBuf;

const PROMPT: [u32; 4] = [260, 261, 265, 269];

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/speech")
        .join(format!("{name}.mim"))
}

fn open() -> Whisper {
    Whisper::open(path("whisper")).unwrap()
}

fn floats(name: &str) -> Vec<f32> {
    let b = std::fs::read(path("ref")).unwrap();
    let f = mim::File::parse(&b).unwrap();
    let (w, _) = f.tensor_data(&f.tensor(name).unwrap()).as_chunks::<4>();
    w.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

fn worst<'a>(a: impl IntoIterator<Item = &'a f32>, b: &[f32]) -> f32 {
    let a: Vec<f32> = a.into_iter().copied().collect();
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

#[test]
fn every_stage_is_exact() {
    let mut m = open();
    let audio = floats("audio");
    let mut mel = Vec::new();
    m.spectrogram_into(&audio, &mut mel).unwrap();
    let d = worst(mel.iter().step_by(97), &floats("mel"));
    assert!(d < 1e-6, "the spectrogram is off by {d}");
    let d = worst(
        m.hear(&audio).unwrap().iter().step_by(7),
        &floats("features"),
    );
    assert!(d < 1e-5, "the features are off by {d}");
    // One token at a time, all at once, and in two parts.
    let want = floats("logits");
    let vocab = m.config().vocab;
    for (t, want) in PROMPT.iter().zip(want.chunks_exact(vocab)) {
        let d = worst(m.feed(&[*t]).unwrap(), want);
        assert!(d < 1e-5, "the logits are off by {d}");
    }
    let last = &want[3 * vocab..];
    m.hear(&audio).unwrap();
    assert!(worst(m.feed(&PROMPT).unwrap(), last) < 1e-5);
    m.hear(&audio).unwrap();
    m.feed(&PROMPT[..3]).unwrap();
    assert_eq!(m.position(), 3);
    assert!(worst(m.feed(&PROMPT[3..]).unwrap(), last) < 1e-5);
}

/// Go writes one mark for a run of bytes that are no text, Rust and Python
/// one for each part.
fn marks(s: &str) -> String {
    let mut v: Vec<char> = s.chars().collect();
    v.dedup_by(|a, b| *a == '\u{FFFD}' && a == b);
    v.into_iter().collect()
}

#[test]
fn transcripts_are_mimirs() {
    let mut m = open();
    assert!(m.multilingual());
    assert_eq!(m.languages(), ["en", "de", "fr"]);
    let audio = floats("audio");
    // The sound, silence, which is not listened to, and the sound again.
    let mut long = audio.clone();
    long.resize(2 * m.config().samples(), 0.0);
    long.extend_from_slice(&audio);
    let auto = Speech::default();
    let german = Speech {
        language: Some("de"),
        ..auto
    };
    let english = Speech {
        translate: true,
        max_tokens: 3,
        ..auto
    };
    let cases = [
        (auto, "fr", "\u{FFFD}"),
        (german, "de", "\u{FFFD}*\u{FFFD}a\u{FFFD}*6vv"),
        (english, "fr", "6\u{FFFD}"),
    ];
    for (how, language, text) in cases {
        let mut done = Vec::new();
        let said = m
            .transcribe_with(&long, &how, &mut |i, n| {
                done.push((i, n));
                true
            })
            .unwrap();
        assert_eq!(done, [(1, 3), (2, 3), (3, 3)]);
        assert_eq!(said.language, language);
        let times: Vec<(f64, f64)> = said.segments.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(times, [(0.0, 30.0), (60.0, 62.5)]);
        for s in &said.segments {
            assert_eq!(marks(&s.text), text);
        }
        assert_eq!(said.text().matches(' ').count(), 1);
    }
    let first = m.transcribe_with(&long, &auto, &mut |_, _| false).unwrap();
    assert_eq!(first.segments.len(), 1);
    let nothing = m.transcribe(&[], &auto).unwrap();
    assert!(nothing.segments.is_empty() && nothing.language.is_empty());
}

#[test]
fn wrong_calls_give_errors() {
    let mut m = open();
    assert!(m.feed(&[1]).is_err());
    let quiet = vec![0.1; m.config().samples() + 1];
    assert!(m.hear(&quiet).is_err());
    assert!(matches!(m.hear(&[f32::NAN]), Err(StatError::NaNInput)));
    assert!(matches!(
        m.transcribe(&[f32::NAN], &Speech::default()),
        Err(StatError::NaNInput)
    ));
    let how = Speech {
        language: Some("xx"),
        ..Speech::default()
    };
    assert!(m.transcribe(&quiet, &how).is_err());
    m.hear(&quiet[1..]).unwrap();
    assert!(m.feed(&[]).is_err());
    assert!(m.feed(&[272]).is_err());
    assert!(m.feed(&[1; 33]).is_err());
    m.feed(&[1; 32]).unwrap();
    assert!(m.feed(&[1]).is_err());
    let mut twin = m.fork().unwrap();
    twin.hear(&quiet[1..]).unwrap();
    m.hear(&quiet[1..]).unwrap();
    assert_eq!(twin.feed(&[5, 6]).unwrap(), m.feed(&[5, 6]).unwrap());
}

#[test]
fn damaged_files_give_errors() {
    let b = std::fs::read(path("whisper")).unwrap();
    let map = |b: &[u8]| ferrostat::map::Map::from_bytes(b).unwrap();
    for i in 0..60 {
        let _ = Whisper::from_map(map(&b[..b.len() * i / 60]));
        let mut c = b.clone();
        c[i * (b.len() - 1) / 60] ^= 0x55;
        let _ = Whisper::from_map(map(&c));
    }
}
