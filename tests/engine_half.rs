//! The half types of the lazy engine: storage, rounding, promotion and
//! gradients. The conversions themselves are tested where they are.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::engine::{Attention, DType, Engine, Lazy, Window};
use ferrostat::Result;

const HALVES: [DType; 2] = [DType::BF16, DType::F16];

fn values(g: &mut Engine, t: Lazy) -> Vec<f32> {
    g.realize(&[t]).unwrap();
    let mut v = vec![0.0; g.shape(t).unwrap().numel()];
    g.read_floats(t, &mut v).unwrap();
    v
}

fn numbers(n: usize, seed: u64) -> Vec<f32> {
    let mut r = ferrostat::random::Rng::seed_from_u64(seed);
    #[allow(clippy::cast_possible_truncation)]
    (0..n).map(|_| r.standard_normal() as f32).collect()
}

/// `v` rounded to `dtype` and back.
fn rounded(v: &[f32], dtype: DType) -> Vec<f32> {
    let mut g = Engine::new();
    let t = g.data_as(v, dtype, &[v.len()]).unwrap();
    let mut o = vec![0.0; v.len()];
    g.read_floats(t, &mut o).unwrap();
    o
}

#[test]
fn halves_take_half_the_memory_and_round_to_even() {
    let mut g = Engine::new();
    let t = g.data_as(&[0.0; 1000], DType::F16, &[1000]).unwrap();
    assert_eq!(g.memory(), 2000);
    assert_eq!(g.dtype(t).unwrap(), DType::F16);
    assert!(g.read(t).is_err());
    let v = [
        1.0 + 1.0 / 2048.0,
        1.0 + 3.0 / 2048.0,
        65519.0,
        65520.0,
        6e-8,
    ];
    assert_eq!(
        rounded(&v, DType::F16),
        [
            1.0,
            1.0 + 2.0 / 1024.0,
            65504.0,
            f32::INFINITY,
            2f32.powi(-24)
        ]
    );
    let bits = g
        .data_bits(&[0x3C00, 0xC000, 0x7C01], DType::F16, &[3])
        .unwrap();
    let v = values(&mut g, bits);
    assert!(v[..2] == [1.0, -2.0] && v[2].is_nan());
    assert!(g.data_bits(&[0], DType::F32, &[1]).is_err());
    assert!(g.data_as(&[0.0], DType::I32, &[1]).is_err());
}

type Op = fn(&mut Engine, &[Lazy]) -> Result<Lazy>;

/// Every operation gives, from halves, the 32-bit result on their values,
/// rounded if it keeps the type.
#[test]
fn operations_round_once() {
    let ops: [(&str, bool, Op); 23] = [
        ("add", true, |g, x| g.add(x[0], x[1])),
        ("sub", true, |g, x| g.sub(x[0], x[1])),
        ("mul", true, |g, x| g.mul(x[0], x[1])),
        ("div", true, |g, x| g.div(x[0], x[1])),
        ("max", true, |g, x| g.maximum(x[0], x[1])),
        ("less", true, |g, x| g.less(x[0], x[1])),
        ("exp", true, |g, x| g.exp(x[0])),
        ("gelu", true, |g, x| g.gelu(x[0])),
        ("silu", true, |g, x| g.silu(x[0])),
        ("erf", true, |g, x| g.erf(x[0])),
        ("scaled", true, |g, x| g.mul_scalar(x[0], 0.5)),
        ("matmul", true, |g, x| {
            let t = g.transpose(x[1])?;
            g.matmul(x[0], t)
        }),
        ("cumsum", true, |g, x| g.cumsum(x[0], 1)),
        ("cat", true, |g, x| g.cat(&[x[0], x[1], x[0]], 1)),
        ("sort", true, |g, x| Ok(g.sort(x[0], 1, false)?.0)),
        ("moved", true, |g, x| {
            let t = g.transpose(x[0])?;
            let t = g.flip(t, &[0])?;
            let t = g.shrink(t, &[3, 1], &[7, 5])?;
            g.reshape(t, &[35])
        }),
        ("conv", true, |g, x| {
            let i = g.reshape(x[0], &[1, 1, 33, 37])?;
            let w = g.shrink(x[1], &[0, 0], &[6, 3])?;
            let w = g.reshape(w, &[2, 1, 3, 3])?;
            g.conv(i, w, None, Window::default())
        }),
        ("sum", false, |g, x| g.sum(x[0], &[1])),
        ("largest", false, |g, x| g.max(x[0], &[0])),
        ("mean", false, |g, x| g.mean(x[0], &[])),
        ("softmax", false, |g, x| g.softmax(x[0], 1)),
        ("attention", false, |g, x| {
            g.attention(x[0], x[1], x[1], Attention::default())
        }),
        ("qr", false, |g, x| Ok(g.qr(x[0])?.1)),
    ];
    for dtype in HALVES {
        for (name, keeps, f) in ops {
            let s = [33, 37];
            let (a, b) = (
                rounded(&numbers(33 * 37, 1), dtype),
                rounded(&numbers(33 * 37, 2), dtype),
            );
            let run = |t: DType| {
                let mut g = Engine::new();
                let x = [g.data_as(&a, t, &s).unwrap(), g.data_as(&b, t, &s).unwrap()];
                let y = f(&mut g, &x).unwrap();
                let out = g.dtype(y).unwrap();
                (values(&mut g, y), out)
            };
            let ((half, out), (full, _)) = (run(dtype), run(DType::F32));
            assert_eq!(out, if keeps { dtype } else { DType::F32 }, "{name}");
            let want = if keeps { rounded(&full, dtype) } else { full };
            assert_eq!(half, want, "{name} {dtype:?}");
        }
    }
}

#[test]
fn padding_and_promotion() {
    let mut g = Engine::new();
    let v = numbers(35, 3);
    let (b, h, f) = (
        g.data_as(&v, DType::BF16, &[5, 7]).unwrap(),
        g.data_as(&v, DType::F16, &[5, 7]).unwrap(),
        g.data(&v, &[5, 7]).unwrap(),
    );
    for (x, y) in [(b, h), (b, f), (f, h)] {
        let z = g.add(x, y).unwrap();
        assert_eq!(g.dtype(z).unwrap(), DType::F32);
    }
    let i = g.data_i32(&[1; 35], &[5, 7]).unwrap();
    assert!(g.add(b, i).is_err());
    let p = g.pad(h, &[1, 2], &[7, 11], 0.1).unwrap();
    let got = values(&mut g, p);
    let (edge, inner) = (rounded(&[0.1], DType::F16)[0], rounded(&v, DType::F16));
    for (k, &x) in got.iter().enumerate() {
        let (r, c) = (k / 11, k % 11);
        let want = if (1..6).contains(&r) && (2..9).contains(&c) {
            inner[(r - 1) * 7 + c - 2]
        } else {
            edge
        };
        assert_eq!(x, want);
    }
    // Integers go through 32 bits, and back toward zero.
    let c = g.cast(i, DType::F16).unwrap();
    assert_eq!(values(&mut g, c), [1.0; 35]);
    let c = g.cast(h, DType::BF16).unwrap();
    assert_eq!(values(&mut g, c), rounded(&inner, DType::BF16));
}

#[test]
fn every_operation_of_a_fused_program_rounds() {
    // 1 + 2⁻¹¹ is lost at once, so adding it twice changes nothing.
    let mut g = Engine::new();
    let n = 70_001;
    let one = g.data_as(&vec![1.0; n], DType::F16, &[n]).unwrap();
    let small = g.data_as(&vec![1.0 / 2048.0; n], DType::F16, &[n]).unwrap();
    let a = g.add(one, small).unwrap();
    let b = g.add(a, small).unwrap();
    assert!(values(&mut g, b).iter().all(|&x| x == 1.0));
    let c = g.add(small, small).unwrap();
    let d = g.add(one, c).unwrap();
    assert!(values(&mut g, d).iter().all(|&x| x == 1.0 + 1.0 / 1024.0));
}

#[test]
fn a_half_model_trains_in_place() {
    for dtype in HALVES {
        let mut g = Engine::new();
        let x = g.data(&numbers(64 * 9, 4), &[64, 9]).unwrap();
        let y = g.data(&numbers(64 * 3, 5), &[64, 3]).unwrap();
        let w = g.data_as(&numbers(27, 6), dtype, &[9, 3]).unwrap();
        let mut last = f32::INFINITY;
        let mut plans = 0;
        for step in 0..60 {
            let m = g.mark();
            let p = g.matmul(x, w).unwrap();
            let d = g.sub(p, y).unwrap();
            let q = g.mul(d, d).unwrap();
            let l = g.mean(q, &[]).unwrap();
            let dw = g.grad(l, &[w]).unwrap()[0];
            assert_eq!(g.dtype(dw).unwrap(), dtype);
            let u = g.mul_scalar(dw, -0.5).unwrap();
            let next = g.add(w, u).unwrap();
            g.assign(w, next).unwrap();
            let l = values(&mut g, l)[0];
            assert!(l <= last * 1.02, "{dtype:?} {step} {l} {last}");
            last = l;
            g.release(m).unwrap();
            if step == 0 {
                plans = g.plans_made();
            }
        }
        assert_eq!(g.plans_made(), plans);
    }
}

#[test]
fn gradients_of_halves_are_close_to_those_of_floats() {
    for dtype in HALVES {
        let v = rounded(&numbers(48, 7), dtype);
        let grad = |t: DType| {
            let mut g = Engine::new();
            let x = g.data_as(&v, t, &[6, 8]).unwrap();
            let idx = g.data_i32(&[0, 3, 5, 5, 1, 2, 7, 0], &[1, 8]).unwrap();
            let a = g.gelu(x).unwrap();
            let b = g.softmax(a, 1).unwrap();
            let c = g.gather(x, 1, idx).unwrap();
            let c = g.flip(c, &[1]).unwrap();
            let d = g.mul(b, c).unwrap();
            let d = g.mul(d, d).unwrap();
            let l = g.sum(d, &[]).unwrap();
            let d = g.grad(l, &[x]).unwrap()[0];
            values(&mut g, d)
        };
        for (h, f) in grad(dtype).iter().zip(grad(DType::F32)) {
            assert!((h - f).abs() < 0.02, "{dtype:?} {h} {f}");
        }
    }
}
