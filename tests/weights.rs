//! Files of weights by name for networks on a tape.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::model::{Model, Weights};
use ferrostat::nn::{BatchNorm, Linear};
use ferrostat::random::Rng;
use ferrostat::tensor::{quant, Float, QType, Tape, Tensor, Var};
use ferrostat::StatError;
use std::path::PathBuf;

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ferrostat-{}-{name}.mim", std::process::id()))
}

fn net<T: Float>(seed: u64) -> (Tape<T>, Vec<(&'static str, Var)>, BatchNorm) {
    let mut t = Tape::new();
    let mut rng = Rng::seed_from_u64(seed);
    let a = Linear::new(&mut t, 37, 41, &mut rng).unwrap();
    let n = BatchNorm::new_2d(&mut t, 41).unwrap();
    let names = vec![
        ("0.weight", a.weight),
        ("0.bias", a.bias.unwrap()),
        ("1.weight", n.gamma),
        ("1.bias", n.beta),
    ];
    (t, names, n)
}

fn all<T: Float>(t: &Tape<T>) -> Vec<Vec<f64>> {
    let of = |p| t.value(p).unwrap().data().iter().map(|x| x.to_f64());
    t.params().map(|p| of(p).collect()).collect()
}

fn there_and_back<T: Float>(name: &str) {
    let path = temp(name);
    let (tape, names, mut n) = net::<T>(1);
    for (i, m) in n.running_mut().0.iter_mut().enumerate() {
        *m = 1.0 / (i as f64 + 3.0);
    }
    Weights::new()
        .text("general.name", "a test")
        .hash(true)
        .params("body.", &tape, &names)
        .unwrap()
        .floats("body.1.running_mean", &[41], n.running().0)
        .unwrap()
        .save(&path)
        .unwrap();
    let m = Model::open(&path).unwrap();
    m.file().unwrap().verify_hashes().unwrap();
    assert_eq!(m.names().unwrap().len(), 5);
    assert!(m.names().unwrap().is_sorted());
    let (mut other, names, _) = net::<T>(2);
    assert_ne!(all(&other), all(&tape));
    m.load("body.", &mut other, &names).unwrap();
    assert_eq!(all(&other), all(&tape));
    let mean: Tensor<f64> = m.tensor("body.1.running_mean").unwrap();
    assert_eq!(mean.data(), n.running().0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn weights_come_back_to_the_bit() {
    there_and_back::<f32>("single");
    there_and_back::<f64>("double");
}

#[test]
fn widths_convert() {
    let path = temp("widths");
    let (tape, names, _) = net::<f64>(1);
    let file = Weights::new().half(true);
    file.params("", &tape, &names).unwrap().save(&path).unwrap();
    let (mut single, names, _) = net::<f32>(2);
    Model::open(&path)
        .unwrap()
        .load("", &mut single, &names)
        .unwrap();
    for (a, b) in all(&tape)
        .iter()
        .flatten()
        .zip(all(&single).iter().flatten())
    {
        assert!((a - b).abs() <= a.abs() / 256.0, "{a} {b}");
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn quantized_tensors_decode() {
    let path = temp("blocks");
    let v: Vec<f32> = (0..2560).map(|i| (i as f32 * 0.37).sin()).collect();
    for (of, q) in [
        (mim::DType::Q8_0, QType::Q8_0),
        (mim::DType::Q4_K, QType::Q4K),
        (mim::DType::Q6_K, QType::Q6K),
    ] {
        let mut b = vec![0; q.bytes(2560).unwrap()];
        quant::quantize(q, &v, &mut b).unwrap();
        let mut w = mim::Writer::new();
        w.add_tensor("w", of, &[10, 256], &b).unwrap();
        w.write_file(&path).unwrap();
        let t: Tensor<f64> = Model::open(&path).unwrap().tensor("w").unwrap();
        assert_eq!(t.dims(), &[10, 256]);
        let mut want = vec![0.0; 2560];
        quant::dequantize(q, &b, &mut want).unwrap();
        assert!(want.iter().zip(t.data()).all(|(a, b)| f64::from(*a) == *b));
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_failed_load_changes_nothing() {
    let path = temp("fails");
    let (tape, names, _) = net::<f32>(1);
    let file = Weights::new().params("", &tape, &names[..3]).unwrap();
    let ints = [1u8, 0, 0, 0];
    file.save(&path).unwrap();
    let m = Model::open(&path).unwrap();
    let (mut other, names, _) = net::<f32>(2);
    let before = all(&other);
    // The last one is missing.
    let e = m.load("", &mut other, &names).unwrap_err();
    assert!(matches!(e, StatError::BadModel(_)));
    // Of another shape.
    let wrong = [names[0], ("0.bias", names[0].1)];
    assert!(m.load("", &mut other, &wrong).is_err());
    // Not a parameter.
    let x = other.input_slice(&[41], &[0.0; 41]).unwrap();
    let wrong = [names[0], ("0.bias", x)];
    assert!(m.load("", &mut other, &wrong).is_err());
    assert_eq!(all(&other)[..4], before[..]);
    assert!(m.tensor::<f32>("nothing").is_err());
    // Two of one name, and none.
    let twice = [names[0], names[0]];
    let file = Weights::new().params("", &tape, &twice).unwrap();
    assert!(file.save(&path).is_err());
    let file = Weights::new().floats("", &[1], &[1.0f32]).unwrap();
    assert!(file.save(&path).is_err());
    assert!(Weights::new().floats("x", &[2], &[1.0f32]).is_err());
    let file = Weights::new().floats("x", &[1], &[1.0f32]).unwrap();
    let e = file.save("/nonexistent/x.mim").unwrap_err();
    assert!(matches!(e, StatError::Io(_)));
    // Integers are not weights.
    let mut w = mim::Writer::new();
    w.add_tensor("i", mim::DType::I32, &[1], &ints).unwrap();
    w.write_file(&path).unwrap();
    assert!(Model::open(&path).unwrap().tensor::<f32>("i").is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn matrices_turn() {
    let path = temp("turned");
    let (tape, names, _) = net::<f32>(1);
    let file = Weights::new().turned("", &tape, &names[..1]).unwrap();
    file.save(&path).unwrap();
    let m = Model::open(&path).unwrap();
    let t: Tensor<f32> = m.tensor("0.weight").unwrap();
    assert_eq!(t.dims(), &[41, 37]);
    let w = tape.value(names[0].1).unwrap();
    for i in 0..41 {
        for j in 0..37 {
            assert_eq!(t.data()[i * 37 + j], w.data()[j * 41 + i]);
        }
    }
    let (mut other, names, _) = net::<f32>(2);
    assert!(m.load("", &mut other, &names[..1]).is_err());
    m.load_turned("", &mut other, &names[..1]).unwrap();
    assert_eq!(all(&other)[0], all(&tape)[0]);
    assert!(m.load_turned("", &mut other, &names[1..2]).is_err());
    assert!(Weights::new().turned("", &tape, &names[1..2]).is_err());
    std::fs::remove_file(path).unwrap();
}
