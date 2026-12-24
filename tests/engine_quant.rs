//! Block-quantized weights on the lazy engine.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{DType, Engine, Lazy};
use ferrostat::map::Map;
use ferrostat::tensor::quant::{qmatmul, QMatrix, QScratch, QType};

const TYPES: [QType; 3] = [QType::Q8_0, QType::Q4K, QType::Q6K];

fn numbers(n: usize, seed: u64) -> Vec<f32> {
    let mut r = ferrostat::random::Rng::seed_from_u64(seed);
    #[allow(clippy::cast_possible_truncation)]
    (0..n).map(|_| r.standard_normal() as f32).collect()
}

fn values(g: &mut Engine, t: Lazy) -> Vec<f32> {
    g.realize(&[t]).unwrap();
    g.read(t).unwrap().to_vec()
}

#[test]
fn products_are_those_of_qmatmul() {
    let (m, n, k) = (12, 9, 512);
    for q in TYPES {
        let w = QMatrix::quantize(q, &numbers(n * k, 1), n, k).unwrap();
        let x = numbers(m * k, 2);
        let mut want = vec![0.0; m * n];
        qmatmul(&x, m, &w, &mut want, &mut QScratch::new()).unwrap();

        let mut g = Engine::new();
        let lw = g.quantized(&w).unwrap();
        assert_eq!(g.dtype(lw).unwrap(), DType::Quant(q));
        let lx = g.data(&x, &[3, 4, k]).unwrap();
        let y = g.matmul_t(lx, lw).unwrap();
        assert_eq!(g.shape(y).unwrap().as_slice(), [3, 4, n]);
        assert_eq!(values(&mut g, y), want);

        // The same from a view, and at an odd place of a file.
        let mut b = vec![1, 2, 3];
        b.extend(w.as_bytes());
        let map = Map::from_bytes(&b).unwrap();
        let mw = g.mapped(&map, 3, DType::Quant(q), &[n, k]).unwrap();
        let mut flipped: Vec<f32> = Vec::new();
        x.chunks(k).for_each(|r| flipped.extend(r.iter().rev()));
        let f = g.data(&flipped, &[m, k]).unwrap();
        let f = g.flip(f, &[1]).unwrap();
        let y = g.matmul_t(f, mw).unwrap();
        assert_eq!(values(&mut g, y), want);

        // The gradient is that of the product with the values.
        let c = g.data(&numbers(m * n, 3), &[3, 4, n]).unwrap();
        let grad = |g: &mut Engine, w: Lazy| {
            let y = g.matmul_t(lx, w).unwrap();
            let l = g.mul(y, c).unwrap();
            let l = g.sum(l, &[]).unwrap();
            let d = g.grad(l, &[lx]).unwrap()[0];
            values(g, d)
        };
        let full = g.cast(lw, DType::F32).unwrap();
        assert_eq!(grad(&mut g, lw), grad(&mut g, full));
    }
}

#[test]
fn rows_and_elements_are_decoded() {
    let (n, k) = (7, 256);
    for q in TYPES {
        let w = QMatrix::quantize(q, &numbers(n * k, 4), n, k).unwrap();
        let mut full = vec![0.0; n * k];
        w.dequantize_into(&mut full).unwrap();
        let mut g = Engine::new();
        let lw = g.quantized(&w).unwrap();
        let d = g.cast(lw, DType::F32).unwrap();
        assert_eq!(values(&mut g, d), full);
        let rows = [3usize, 0, 6, 3];
        let ids = g.data_i32(&[3, 0, 6, 3], &[4, 1]).unwrap();
        let ids = g.expand(ids, &[4, k]).unwrap();
        for t in [lw, d] {
            let e = g.gather(t, 0, ids).unwrap();
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|r| full[r * k..(r + 1) * k].to_vec())
                .collect();
            assert_eq!(values(&mut g, e), want);
        }
        let cols: Vec<i32> = (0..7 * 5).map(|i| (i * 37) % 256).collect();
        let ids = g.data_i32(&cols, &[7, 5]).unwrap();
        let e = g.gather(lw, 1, ids).unwrap();
        for (i, x) in values(&mut g, e).into_iter().enumerate() {
            assert_eq!(x, full[i / 5 * k + usize::try_from(cols[i]).unwrap()]);
        }
        let far = g.data_i32(&[7], &[1, 1]).unwrap();
        let far = g.expand(far, &[1, k]).unwrap();
        let e = g.gather(lw, 0, far).unwrap();
        assert!(g.realize(&[e]).is_err());
    }
}

#[test]
fn halves_gather_rows() {
    let v = numbers(35, 5);
    for t in [DType::BF16, DType::F16] {
        let mut g = Engine::new();
        let x = g.data_as(&v, t, &[5, 7]).unwrap();
        let ids = g.data_i32(&[4, 1, 0], &[3, 1]).unwrap();
        let ids = g.expand(ids, &[3, 7]).unwrap();
        let e = g.gather(x, 0, ids).unwrap();
        assert_eq!(g.dtype(e).unwrap(), t);
        let f = g.cast(x, DType::F32).unwrap();
        let w = g.gather(f, 0, ids).unwrap();
        let e = g.cast(e, DType::F32).unwrap();
        assert_eq!(values(&mut g, e), values(&mut g, w));
    }
}

#[test]
fn quantized_weights_are_only_read() {
    let w = QMatrix::quantize(QType::Q8_0, &[1.0; 64], 2, 32).unwrap();
    let mut g = Engine::new();
    let q = g.quantized(&w).unwrap();
    let x = g.data(&[1.0; 32], &[1, 32]).unwrap();
    assert!(g.add(q, q).is_err());
    assert!(g.neg(q).is_err());
    assert!(g.reshape(q, &[64]).is_err());
    assert!(g.sum(q, &[]).is_err());
    assert!(g.matmul(x, q).is_err());
    assert!(g.cat(&[q, q], 0).is_err());
    assert!(g.pad(q, &[0, 0], &[3, 32], 0.0).is_err());
    assert!(g.slice_scatter(q, q, &[0, 0]).is_err());
    assert!(g.assign(q, q).is_err());
    assert!(g.cast(x, DType::Quant(QType::Q8_0)).is_err());
    assert!(g
        .data_as(&[0.0; 32], DType::Quant(QType::Q8_0), &[32])
        .is_err());
    let i = g.data_i32(&[1; 32], &[1, 32]).unwrap();
    assert!(g.matmul_t(i, q).is_err());
    let short = g.data(&[1.0; 31], &[31]).unwrap();
    assert!(g.matmul_t(short, q).is_err());
    let m = Map::from_bytes(w.as_bytes()).unwrap();
    assert!(g
        .mapped(&m, 0, DType::Quant(QType::Q8_0), &[4, 16])
        .is_err());
    assert!(g
        .mapped(&m, 1, DType::Quant(QType::Q8_0), &[2, 32])
        .is_err());
}
