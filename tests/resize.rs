//! Resized pictures against Pillow 11 (tests/fixtures/vision/resize.py).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::vision::{Image, Resizer};
use ferrostat::StatError;

const RESIZE: [(usize, usize, usize, usize); 6] = [
    (64, 48, 16, 12),
    (100, 333, 48, 48),
    (501, 77, 128, 128),
    (20, 11, 40, 30),
    (9, 200, 3, 50),
    (1200, 900, 128, 96),
];
const SQUARE: [(usize, usize, usize); 7] = [
    (64, 48, 16),
    (100, 333, 48),
    (501, 77, 48),
    (20, 11, 48),
    (33, 32, 32),
    (1200, 900, 48),
    (48, 48, 48),
];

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

fn pillow() -> Vec<u8> {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/vision/resize.bin"
    );
    std::fs::read(p).unwrap()
}

#[test]
fn pictures_are_resized_as_pillow_resizes_them() {
    let want = pillow();
    let (mut at, mut r, mut got) = (0, Resizer::new(), Vec::new());
    for (w, h, nw, nh) in RESIZE {
        let rgb = pattern(w, h);
        r.resize(&Image::new(&rgb, w, h).unwrap(), nw, nh, &mut got)
            .unwrap();
        let n = 3 * nw * nh;
        assert_eq!(got, want[at..at + n], "{w} by {h} to {nw} by {nh}");
        at += n;
    }
    for (w, h, s) in SQUARE {
        let rgb = pattern(w, h);
        r.middle_square(&Image::new(&rgb, w, h).unwrap(), s, &mut got)
            .unwrap();
        let n = 3 * s * s;
        assert_eq!(got, want[at..at + n], "middle {s} of {w} by {h}");
        at += n;
    }
    assert_eq!(at, want.len());
}

#[test]
fn a_resizer_gives_the_same_whatever_it_did_before() {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let big = pattern(300, 200);
    let small = pattern(20, 30);
    let (big, small) = (
        Image::new(&big, 300, 200).unwrap(),
        Image::new(&small, 20, 30).unwrap(),
    );
    let mut used = Resizer::new();
    used.middle_square(&big, 64, &mut a).unwrap();
    used.resize(&small, 7, 9, &mut a).unwrap();
    Resizer::new().resize(&small, 7, 9, &mut b).unwrap();
    assert_eq!(a, b);
}

#[test]
fn sides_out_of_range_are_refused() {
    let rgb = pattern(4, 4);
    let img = Image::new(&rgb, 4, 4).unwrap();
    let mut out = Vec::new();
    let mut r = Resizer::new();
    for (w, h) in [(0, 4), (4, 0), (1 << 17, 4)] {
        assert!(matches!(
            r.resize(&img, w, h, &mut out),
            Err(StatError::InvalidParameter(_))
        ));
    }
    assert!(r.middle_square(&img, 0, &mut out).is_err());
}

#[test]
fn a_flat_picture_stays_flat() {
    let rgb = [200u8, 10, 90].repeat(37 * 23);
    let img = Image::new(&rgb, 37, 23).unwrap();
    let mut out = Vec::new();
    Resizer::new().middle_square(&img, 5, &mut out).unwrap();
    assert!(out.as_chunks::<3>().0.iter().all(|p| *p == [200, 10, 90]));
}
