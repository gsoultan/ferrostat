//! Parquet files written by Apache Arrow, in every encoding and codec that
//! is read.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::parquet::{File, Numbers, Strings, Type};
use ferrostat::random::Rng;
use ferrostat::StatError;

const N: usize = 400;
const FILES: [&[u8]; 4] = [
    include_bytes!("fixtures/plain.parquet"),
    include_bytes!("fixtures/dictionary.parquet"),
    include_bytes!("fixtures/delta.parquet"),
    include_bytes!("fixtures/split.parquet"),
];

fn files() -> impl Iterator<Item = File> {
    FILES.iter().map(|b| File::from_bytes(b.to_vec()).unwrap())
}

fn null(i: usize) -> bool {
    i % 5 == 2
}

/// A column's values, read `step` at a time, with 0 or −1 for nulls.
fn read(f: &File, name: &str, step: usize) -> Vec<f64> {
    let c = f.column(name).unwrap();
    let mut r = Numbers::new();
    let (mut out, mut buf, mut nulls) = (Vec::new(), vec![0.0; step], vec![false; step]);
    for g in 0..f.groups() {
        r.open(f, g, c).unwrap();
        loop {
            let n = r.read_nulls(&mut buf, &mut nulls).unwrap();
            for (&v, &z) in buf[..n].iter().zip(&nulls) {
                assert!(!z || v == 0.0);
                out.push(if z { -1.0 } else { v });
            }
            if n < step {
                break;
            }
        }
    }
    out
}

#[test]
fn numbers_of_every_encoding() {
    for f in files() {
        assert_eq!((f.rows(), f.groups()), (N as u64, 3));
        assert_eq!(f.group(1), Some((150, 150)));
        for step in [1, 7, 150, 1000] {
            let want = |g: &dyn Fn(usize) -> f64| (0..N).map(g).collect::<Vec<_>>();
            assert_eq!(
                read(&f, "flag", step),
                want(&|i| f64::from(u8::from(i % 3 == 0)))
            );
            let small = want(&|i| {
                if null(i) {
                    -1.0
                } else {
                    i as f64 * 7.0 - 100.0
                }
            });
            assert_eq!(read(&f, "small", step), small);
            assert_eq!(read(&f, "big", step), want(&|i| (i as f64).powi(3) - 5e12));
            assert_eq!(read(&f, "single", step), want(&|i| (i % 16) as f64 * 0.5));
            let double = want(&|i| {
                if null(i) {
                    -1.0
                } else {
                    1.0 / (i as f64 + 1.0)
                }
            });
            assert_eq!(read(&f, "double", step), double);
            assert_eq!(read(&f, "price", step), want(&|i| i as f64 * 300.0));
        }
        // A null is a NaN if nothing else tells, or an error.
        let mut x = [0f32; 3];
        let double = f.column("double").unwrap();
        assert_eq!(f.numbers(0, double).unwrap().read(&mut x), Ok(3));
        assert!(x[0] == 1.0 && x[1] == 0.5 && x[2].is_nan());
        let small = f.column("small").unwrap();
        let mut r = f.numbers::<i64>(0, small).unwrap();
        assert!(r.read(&mut [0; 3]).is_err());
        assert!(r.read(&mut [0; 1]).is_err(), "errors stay");
    }
}

#[test]
fn strings_of_every_encoding() {
    for f in files() {
        let (label, code) = (f.column("label").unwrap(), f.column("code").unwrap());
        for step in [1, 9, 1000] {
            let mut s = Strings::new();
            let (mut i, mut j) = (0, 0);
            for g in 0..f.groups() {
                s.open(&f, g, label).unwrap();
                while 0 < s
                    .read(step, |b| {
                        let of = ["cat", "dog", "bird"][i % 3];
                        let want = format!("{of}/{}", i / 50);
                        assert_eq!(b, (!null(i)).then_some(want.as_bytes()));
                        i += 1;
                        Ok(())
                    })
                    .unwrap()
                {}
                s.open(&f, g, code).unwrap();
                while 0 < s
                    .read(step, |b| {
                        assert_eq!(b, Some(format!("{j:05}").as_bytes()));
                        j += 1;
                        Ok(())
                    })
                    .unwrap()
                {}
            }
            assert_eq!((i, j), (N, N));
        }
    }
}

#[test]
fn schemas_are_described_and_misuse_is_an_error() {
    let f = files().next().unwrap();
    let c = &f.columns()[f.column("price").unwrap()];
    assert_eq!((c.kind, c.logical), (Type::Int32, "DECIMAL"));
    assert_eq!((c.precision, c.scale, c.nullable), (9, 2, false));
    let c = &f.columns()[f.column("code").unwrap()];
    assert_eq!((c.kind, c.length), (Type::FixedLenByteArray, 5));
    assert!(f.columns()[1].nullable && !f.columns()[1].nested);
    assert!(f.created_by().contains("parquet-cpp"));
    assert_eq!(f.column("none"), None);
    assert!(f.numbers::<f32>(0, 5).is_err());
    assert!(f.strings(0, 0).is_err());
    assert!(f.numbers::<f32>(3, 0).is_err());
    assert!(f.numbers::<f32>(0, 8).is_err());
    assert!(f.numbers::<i64>(0, 3).is_err(), "f32 read as i64");

    let f = File::from_bytes(include_bytes!("fixtures/nested.parquet").to_vec()).unwrap();
    assert!(f.columns()[0].nested && !f.columns()[1].nested);
    assert!(f.numbers::<f32>(0, 0).is_err());
    assert_eq!(f.numbers::<i64>(0, 1).unwrap().read(&mut [0; 9]), Ok(2));

    assert!(matches!(
        File::open("tests/fixtures/none.parquet"),
        Err(StatError::Io(std::io::ErrorKind::NotFound))
    ));
    assert_eq!(
        File::open("tests/fixtures/split.parquet").unwrap().rows(),
        400
    );
}

#[test]
fn damaged_files_are_errors_or_other_values() {
    let mut rng = Rng::seed_from_u64(8);
    let mut buf = [0f32; 100];
    for src in FILES {
        for _ in 0..if cfg!(debug_assertions) { 100 } else { 2000 } {
            let mut b = src.to_vec();
            for _ in 0..2 {
                let at = (rng.next_u64() % b.len() as u64) as usize;
                b[at] = rng.next_u64() as u8;
            }
            let Ok(f) = File::from_bytes(b) else { continue };
            for g in 0..f.groups().min(4) {
                for c in 0..f.columns().len() {
                    if let Ok(mut r) = f.numbers(g, c) {
                        for _ in 0..10 {
                            let _ = r.read(&mut buf);
                        }
                    }
                    if let Ok(mut r) = f.strings(g, c) {
                        let _ = r.read(1000, |_| Ok(()));
                    }
                }
            }
        }
    }
}
