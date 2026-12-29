//! Convolutional networks for pictures: that they learn, that a seed gives one
//! network however many threads there are, and what they refuse.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::ml::{ConvClassifier, FittedConvClassifier, PictureFiles, Pictures};
use ferrostat::random::Rng;
use ferrostat::StatError;
use std::path::PathBuf;

/// Pictures of 16 × 12 pixels in two colours, noisy, each with a bar 5 long:
/// upright, lying or slanted, wherever it fits.
fn bars(n: usize, seed: u64) -> (Vec<u8>, Vec<usize>) {
    let mut r = Rng::seed_from_u64(seed);
    let mut below = |n: usize| (r.next_f64() * n as f64) as usize;
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let mut picture: Vec<u8> = (0..16 * 12 * 2).map(|_| below(120) as u8).collect();
        let kind = below(3);
        let (down, right) = [(1, 0), (0, 1), (1, 1)][kind];
        let (top, left) = (below(16 - 4 * down), below(12 - 4 * right));
        for i in 0..5 {
            let at = (top + i * down) * 12 + left + i * right;
            picture[at * 2] = 230;
            picture[at * 2 + 1] = 40;
        }
        x.extend(picture);
        y.push(kind);
    }
    (x, y)
}

const SIZE: [usize; 3] = [16, 12, 2];

fn small() -> ConvClassifier {
    ConvClassifier::new().widths(&[12, 24])
}

fn fit(m: &ConvClassifier, x: &Pictures<'_>, y: &[usize]) -> FittedConvClassifier {
    m.fit(x, y, &mut Rng::seed_from_u64(1)).unwrap()
}

#[test]
fn bars_are_told_apart_wherever_they_are() {
    let ((x, y), (xt, yt)) = (bars(3_000, 1), bars(1_000, 2));
    let (x, xt) = (
        Pictures::new(&x, SIZE).unwrap(),
        Pictures::new(&xt, SIZE).unwrap(),
    );
    let m = fit(&small(), &x, &y);
    assert_eq!(m.n_classes(), 3);
    let got = m.predict(&xt).unwrap();
    let right = got.iter().zip(&yt).filter(|(a, b)| a == b).count();
    assert!(right >= 980, "{right} of 1000 right");

    let mut p = vec![0.0; 3_000];
    m.predict_proba_into(&xt, &mut p).unwrap();
    for (p, &best) in p.as_chunks::<3>().0.iter().zip(&got) {
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{p:?}");
        assert!(p.iter().all(|v| (0.0..=p[best]).contains(v)), "{p:?}");
    }
    // Answers don't depend on what else is asked.
    let mut one = [0.0; 3];
    let (first, _) = bars(1, 2);
    m.predict_proba_into(&Pictures::new(&first, SIZE).unwrap(), &mut one)
        .unwrap();
    assert_eq!(one[..], p[..3]);
}

/// Every black pixel pulls a bias the same way, so that a first step without a
/// limit threw the biases so far off that nothing was learned.
#[test]
fn drawings_on_black_are_learned() {
    let mut r = Rng::seed_from_u64(6);
    let mut draw = |n: usize| {
        let (mut x, mut y) = (vec![0u8; n * 28 * 28], Vec::new());
        for picture in x.as_chunks_mut::<{ 28 * 28 }>().0 {
            let mut below = |n: usize| (r.next_f64() * n as f64) as usize;
            let (kind, top, left) = (below(3), 4 + below(8), 4 + below(8));
            for i in 0..12 {
                let (down, right) = [(i, 6), (6, i), (i, i)][kind];
                let at = (top + down) * 28 + left + right;
                picture[at..at + 2].fill(255);
            }
            y.push(kind);
        }
        (x, y)
    };
    let ((x, y), (xt, yt)) = (draw(4_000), draw(1_000));
    let (x, xt) = (
        Pictures::new(&x, [28, 28, 1]).unwrap(),
        Pictures::new(&xt, [28, 28, 1]).unwrap(),
    );
    let m = ConvClassifier::new().widths(&[8, 16, 16]).epochs(2.0);
    let got = fit(&m, &x, &y).predict(&xt).unwrap();
    let right = got.iter().zip(&yt).filter(|(a, b)| a == b).count();
    assert!(right >= 980, "{right} of 1000 right");
}

#[test]
fn a_seed_gives_one_network_on_any_number_of_threads() {
    let (x, y) = bars(700, 3);
    let x = Pictures::new(&x, SIZE).unwrap();
    let m = small().epochs(2.0).batch_size(150).flips(true);
    let a = fit(&m, &x, &y);
    assert!(a == fit(&m, &x, &y));
    assert!(a == looma::with_max_threads(1, || fit(&m, &x, &y)));
    assert!(a != m.fit(&x, &y, &mut Rng::seed_from_u64(2)).unwrap());
    assert_eq!(a.clone().predict(&x), a.predict(&x));
}

#[test]
fn pictures_may_be_floats_or_planes_and_of_any_range() {
    let (x, y) = bars(500, 4);
    let planes: Vec<u8> = (x.as_chunks::<{ 16 * 12 * 2 }>().0.iter())
        .flat_map(|p| {
            let of = |c: usize| p.iter().skip(c).step_by(2).copied();
            of(0).chain(of(1)).collect::<Vec<_>>()
        })
        .collect();
    let floats: Vec<f32> = x.iter().map(|&v| f32::from(v)).collect();
    let far: Vec<f32> = floats.iter().map(|v| v / 255.0 - 0.5).collect();
    let m = small().epochs(3.0);
    let of = |x: Pictures<'_>| fit(&m, &x, &y).predict(&x).unwrap();
    let want = of(Pictures::new(&x, SIZE).unwrap());
    assert_eq!(of(Pictures::new(&planes, SIZE).unwrap().planes()), want);
    assert_eq!(of(Pictures::floats(&floats, SIZE).unwrap()), want);
    let same = (of(Pictures::floats(&far, SIZE).unwrap()).iter().zip(&want))
        .filter(|(a, b)| a == b)
        .count();
    assert!(same > 480, "{same} of 500 alike");
}

#[test]
fn odd_sets_and_sizes_are_learned() {
    // Two pictures, one class, pictures all of one value, and the least size.
    for (n, size) in [
        (2, [2, 2, 1]),
        (7, [3, 9, 1]),
        (65, [2, 5, 3]),
        (130, [8, 8, 1]),
    ] {
        let each: usize = size.iter().product();
        let x = vec![7u8; n * each];
        let x = Pictures::new(&x, size).unwrap();
        let m = fit(
            &ConvClassifier::new().widths(&[5]).epochs(1.0),
            &x,
            &vec![1; n],
        );
        assert_eq!(m.predict(&x).unwrap(), vec![1; n]);
        // A class that no picture has.
        let y: Vec<usize> = (0..n).map(|i| 2 * (i % 2)).collect();
        let m = fit(&ConvClassifier::new().widths(&[17]).epochs(1.5), &x, &y);
        let mut p = vec![0.0; n * m.n_classes()];
        m.predict_proba_into(&x, &mut p).unwrap();
        assert!(p.iter().all(|p| p.is_finite()));
        assert!(m
            .predict(&Pictures::new(&[], size).unwrap())
            .unwrap()
            .is_empty());
    }
}

#[test]
fn settings_and_pictures_are_checked() {
    let bad = |r: Result<FittedConvClassifier, StatError>| {
        matches!(r, Err(StatError::InvalidParameter(_)))
    };
    let (x, y) = bars(20, 5);
    assert!(Pictures::new(&x[1..], SIZE).is_err());
    assert!(Pictures::new(&x, [16, 0, 2]).is_err());
    assert!(Pictures::new(&x, [usize::MAX, usize::MAX, 2]).is_err());
    let x = Pictures::new(&x, SIZE).unwrap();
    let rng = || Rng::seed_from_u64(0);
    for m in [
        small().epochs(0.0),
        small().epochs(f64::NAN),
        small().batch_size(0),
        small().learning_rate(-1.0),
        small().smoothing(1.0),
        small().widths(&[]),
        small().widths(&[4, 0]),
        // 12 pixels halve three times at most.
        small().widths(&[4; 4]),
        small().widths(&[4; 200]),
    ] {
        assert!(bad(m.fit(&x, &y, &mut rng())), "{m:?}");
    }
    assert!(matches!(
        small().fit(&x, &y[1..], &mut rng()),
        Err(StatError::DimensionMismatch { .. })
    ));
    let none = Pictures::new(&[], SIZE).unwrap();
    assert_eq!(
        small().fit(&none, &[], &mut rng()).unwrap_err(),
        StatError::EmptyInput
    );
    let hole = vec![f32::NAN; 16 * 12 * 2];
    let hole = Pictures::floats(&hole, SIZE).unwrap();
    assert!(bad(small().fit(&hole, &[0], &mut rng())));

    let m = fit(&small().epochs(1.0), &x, &y);
    let other = vec![0u8; 12 * 16 * 2];
    let other = Pictures::new(&other, [12, 16, 2]).unwrap();
    assert!(m.predict(&other).is_err());
    assert!(m.predict_proba_into(&x, &mut [0.0; 3]).is_err());
}

/// A folder that is gone after a test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("ferrostat-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }

    /// Files of 700 pictures each, but for the last.
    fn files(&self, pixels: &[u8]) -> PictureFiles {
        let mut paths = Vec::new();
        for (i, own) in pixels.chunks(700 * 384).enumerate() {
            paths.push(self.0.join(i.to_string()));
            std::fs::write(&paths[i], own).unwrap();
        }
        PictureFiles::open(&paths, SIZE).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// From files a network learns the same as from memory if all fit there, and as
/// well if only some do.
#[test]
fn pictures_in_files_are_learned() {
    let folder = Folder::new("photos");
    let (pixels, y) = bars(1500, 3);
    let x = Pictures::new(&pixels, SIZE).unwrap();
    let files = folder.files(&pixels);
    assert_eq!((files.len(), files.is_empty()), (1500, false));
    let say = |m: &FittedConvClassifier| {
        let mut p = vec![0.0; 1500 * m.n_classes()];
        m.predict_proba_into(&x, &mut p).unwrap();
        p
    };
    let of = |files: &PictureFiles| {
        let mut rng = Rng::seed_from_u64(1);
        small().fit_files(files, &y, &mut rng)
    };
    let mut rng = Rng::seed_from_u64(1);
    let want = small().fit(&x, &y, &mut rng).unwrap();
    let got = of(&files).unwrap();
    assert_eq!(say(&got), say(&want));
    // Room for 300 pictures and less.
    for memory in [300 * 384, 0] {
        let some = files.clone().memory(memory);
        let got = of(&some).unwrap();
        let (new, truth) = bars(500, 4);
        let new = Pictures::new(&new, SIZE).unwrap();
        let p = got.predict(&new).unwrap();
        let right = p.iter().zip(&truth).filter(|(p, y)| p == y).count();
        assert!(right > 480, "{right} of 500");
        // The files' own sums say the same as those that are given.
        let sums = [0, 1].map(|c| {
            let own = pixels.iter().skip(c).step_by(2).map(|&v| f64::from(v));
            [own.clone().sum(), own.map(|v| v * v).sum()]
        });
        let told = of(&some.colour_sums(&sums)).unwrap();
        assert_eq!(say(&told), say(&got));
    }
    // Sums that no pictures have are told apart from others even if all fit.
    for memory in [1 << 30, 0] {
        for sums in [&[[1.0, 2.0]; 1][..], &[[1.0, 0.5]; 2], &[[f64::NAN; 2]; 2]] {
            assert!(of(&files.clone().memory(memory).colour_sums(sums)).is_err());
        }
    }
    std::fs::remove_file(folder.0.join("1")).unwrap();
    assert!(of(&files).is_err() && of(&files.clone().memory(0)).is_err());
}

#[test]
fn files_give_one_network_on_any_number_of_threads() {
    let folder = Folder::new("threads");
    let (pixels, y) = bars(900, 7);
    let files = folder.files(&pixels).memory(400 * 384);
    let fit = |seed: u64| {
        let m = small().epochs(2.5).flips(true);
        m.fit_files(&files, &y, &mut Rng::seed_from_u64(seed))
            .unwrap()
    };
    let a = fit(1);
    assert!(a == fit(1));
    assert!(a == looma::with_max_threads(1, || fit(1)));
    assert!(a != fit(2));
}

/// Pictures that lie class by class are mixed well where half of them fit.
#[test]
fn files_of_one_class_after_another_are_learned() {
    let (pixels, y) = bars(1500, 8);
    let mut order: Vec<usize> = (0..1500).collect();
    order.sort_by_key(|&i| y[i]);
    let sorted: Vec<u8> = (order.iter())
        .flat_map(|i| &pixels[i * 384..][..384])
        .copied()
        .collect();
    let classes: Vec<usize> = order.iter().map(|&i| y[i]).collect();
    let (new, truth) = bars(1000, 9);
    let new = Pictures::new(&new, SIZE).unwrap();
    let right = |name: &str, pixels: &[u8], y: &[usize]| {
        let folder = Folder::new(name);
        let files = folder.files(pixels).memory(750 * 384);
        let m = small().fit_files(&files, y, &mut Rng::seed_from_u64(1));
        let p = m.unwrap().predict(&new).unwrap();
        p.iter().zip(&truth).filter(|(p, y)| p == y).count()
    };
    let (mixed, sorted) = (
        right("mixed", &pixels, &y),
        right("sorted", &sorted, &classes),
    );
    assert!(mixed > 960 && sorted + 20 > mixed, "{sorted}, not {mixed}");
}
