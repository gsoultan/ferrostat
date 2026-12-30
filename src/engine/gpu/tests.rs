//! Every kernel on every kind of device against the CPU.
//!
//! The device is the system's GPU. On Linux without one, those of
//! `tests/fake_gpu/device.cpp` stand in for it, which compiles the kernels with
//! the system's C++ compiler and runs them on the CPU.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use super::{Driver, Gpu};
use crate::engine::{Attention, DType, Device, Engine, Lazy, Mesh, Spec, Window};
use crate::error::Result;
use crate::tensor::quant::{QMatrix, QType};
use std::cell::Cell;
use std::sync::{Arc, OnceLock};

#[cfg(target_os = "linux")]
#[path = "../../../tests/fake_gpu/build.rs"]
mod build;

thread_local! {
    /// The kernels planned without source.
    pub(super) static ON_CPU: Cell<usize> = const { Cell::new(0) };
}

type Devices = Vec<(&'static str, Arc<dyn Driver>)>;

/// The devices to test, opened once.
pub(super) fn devices() -> &'static Devices {
    static ALL: OnceLock<Devices> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut all = Devices::new();
        for (name, d) in [
            ("a real CUDA", Device::Cuda(0)),
            ("a real ROCm", Device::Rocm(0)),
            ("a real Metal", Device::Metal),
        ] {
            if let Ok(d) = super::driver(d) {
                all.push((name, d));
            }
        }
        #[cfg(target_os = "linux")]
        if all.is_empty() {
            fake(&mut all);
        }
        if all.is_empty() {
            eprintln!("no device to test, and no C++ compiler to make one");
        }
        all
    })
}

/// Builds the library that stands in for a GPU's, and opens its devices.
#[cfg(target_os = "linux")]
fn fake(all: &mut Devices) {
    use super::cu::Cu;
    let exe = std::env::current_exe().unwrap();
    let Some(lib) = build::build(&exe.parent().unwrap().join("fake_gpu")) else {
        return;
    };
    all.push(("CUDA", Arc::new(Cu::cuda(0).unwrap())));
    all.push(("ROCm, waves of 64", Arc::new(Cu::rocm(0).unwrap())));
    for l in ["CUBLAS", "HIPBLAS"] {
        std::env::set_var(format!("FERROSTAT_{l}"), "/none");
    }
    all.push(("CUDA without cuBLAS", Arc::new(Cu::cuda(1).unwrap())));
    all.push(("ROCm, waves of 32", Arc::new(Cu::rocm(1).unwrap())));
    all.push(("Metal", Arc::new(Cu::cuda(0).unwrap().in_metal(true))));
    all.push((
        "Metal without tensors",
        Arc::new(Cu::cuda(0).unwrap().in_metal(false)),
    ));
    std::fs::remove_file(lib).unwrap();
}

fn on(d: &Arc<dyn Driver>) -> Engine {
    Engine::over(Gpu::back(Device::Cuda(0), Arc::clone(d)))
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut r = crate::random::Rng::seed_from_u64(seed);
    (0..n).map(|_| r.standard_normal() as f32).collect()
}

fn floats(g: &mut Engine, seed: u64, shape: &[usize]) -> Lazy {
    g.data(&noise(shape.iter().product(), seed), shape).unwrap()
}

/// Integers in `0..below`.
fn places(g: &mut Engine, seed: u64, below: i32, shape: &[usize]) -> Lazy {
    let mut r = crate::random::Rng::seed_from_u64(seed);
    let v: Vec<i32> = (0..shape.iter().product())
        .map(|_| (r.next_u64() >> 33) as i32 % below)
        .collect();
    g.data_i32(&v, shape).unwrap()
}

/// `ys`, and the gradients of their products with fixed weights.
fn with_grads(g: &mut Engine, ys: &[Lazy], xs: &[Lazy]) -> Result<Vec<Lazy>> {
    let mut loss = g.scalar(0.0)?;
    for (i, &y) in ys.iter().enumerate() {
        let s = g.shape(y)?;
        let w = floats(g, 1000 + i as u64, s.as_slice());
        let y = g.mul(y, w)?;
        let y = g.sum(y, &[])?;
        loss = g.add(loss, y)?;
    }
    let mut out = ys.to_vec();
    out.extend(g.grad(loss, xs)?);
    Ok(out)
}

fn values(g: &mut Engine, ts: &[Lazy]) -> Result<Vec<Vec<f64>>> {
    g.realize(ts)?;
    let mut out = Vec::new();
    for &t in ts {
        let n = g.shape(t)?.numel();
        out.push(if g.dtype(t)? == DType::I32 {
            let mut v = vec![0; n];
            g.read_i32(t, &mut v)?;
            v.into_iter().map(f64::from).collect()
        } else {
            let mut v = vec![0.0; n];
            g.read_floats(t, &mut v)?;
            v.into_iter().map(f64::from).collect()
        });
    }
    Ok(out)
}

/// How far a device may be from the CPU: `.0` of the element, and `.1` of
/// the largest of the tensor.
#[derive(Clone, Copy)]
struct Near(f64, f64);

const SAME: Near = Near(0.0, 0.0);
const SUMS: Near = Near(0.0, 1e-6);

/// Runs `f` on the CPU and on every device, with source for every kernel.
fn check(what: &str, near: Near, f: impl Fn(&mut Engine) -> Result<Vec<Lazy>>) {
    check_with(what, near, false, f);
}

/// The same where the CPU computes some of the kernels, if `host`: a line
/// too long for a thread each, or a decomposition.
fn check_with(what: &str, near: Near, host: bool, f: impl Fn(&mut Engine) -> Result<Vec<Lazy>>) {
    let mut g = Engine::new();
    let ts = f(&mut g).unwrap();
    let want = values(&mut g, &ts).unwrap();
    for (name, d) in devices() {
        let mut g = on(d);
        ON_CPU.set(0);
        // Metal's functions may give 0 for a number below the normal ones.
        let tiny = if *name == "a real Metal" {
            f64::from(f32::MIN_POSITIVE)
        } else {
            0.0
        };
        let ts = f(&mut g).unwrap();
        let got = values(&mut g, &ts).unwrap_or_else(|e| panic!("{what} on {name}: {e}"));
        let left = ON_CPU.get();
        assert_eq!(
            left > 0,
            host,
            "{what} on {name}: {left} kernels for the CPU"
        );
        for (o, (a, b)) in got.iter().zip(&want).enumerate() {
            let top = (b.iter().filter(|x| x.is_finite())).fold(0.0f64, |m, x| m.max(x.abs()));
            assert_eq!(a.len(), b.len());
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                let far = (a - b).abs();
                let ok = a == b
                    || a.is_nan() && b.is_nan()
                    || far <= near.0 * b.abs() + near.1 * top
                    || far < tiny;
                assert!(
                    ok,
                    "{what} on {name}: output {o} has {a:e} at {i}, not {b:e}"
                );
            }
        }
    }
}

type Unary = fn(&mut Engine, Lazy) -> Result<Lazy>;

const EDGES: [f32; 24] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    3.0,
    -3.0,
    1e-3,
    -1e-3,
    1e-6,
    -1e-6,
    7.5,
    -7.5,
    20.0,
    -20.0,
    60.0,
    -60.0,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    0.999,
];

#[test]
fn functions_of_one() {
    let all: [(&str, f64, Unary); 24] = [
        ("neg", 0.0, |g, x| g.neg(x)),
        ("abs", 0.0, |g, x| g.abs(x)),
        ("relu", 0.0, |g, x| g.relu(x)),
        ("trunc", 0.0, |g, x| g.trunc(x)),
        ("sqrt", 1.3e-7, |g, x| g.sqrt(x)),
        ("recip", 1.3e-7, |g, x| g.recip(x)),
        ("exp", 1e-5, |g, x| g.exp(x)),
        ("exp2", 1e-6, |g, x| g.exp2(x)),
        ("ln", 1e-6, |g, x| g.ln(x)),
        ("log2", 1e-6, |g, x| g.log2(x)),
        ("log1p", 1e-6, |g, x| g.log1p(x)),
        ("expm1", 1e-5, |g, x| g.expm1(x)),
        ("sin", 1e-6, |g, x| g.sin(x)),
        ("cos", 1e-6, |g, x| g.cos(x)),
        ("tanh", 1e-6, |g, x| g.tanh(x)),
        ("sigmoid", 1e-5, |g, x| g.sigmoid(x)),
        ("gelu", 1e-5, |g, x| g.gelu(x)),
        ("silu", 1e-5, |g, x| g.silu(x)),
        ("erf", 1e-6, |g, x| g.erf(x)),
        ("erf_inv", 1e-5, |g, x| g.erf_inv(x)),
        ("lgamma", 1e-6, |g, x| g.lgamma(x)),
        ("digamma", 2e-6, |g, x| g.digamma(x)),
        ("tan", 1e-5, |g, x| {
            let (s, c) = (g.sin(x)?, g.cos(x)?);
            g.div(s, c)
        }),
        ("scaled", 0.0, |g, x| {
            let x = g.mul_scalar(x, 3.0)?;
            g.add_scalar(x, 1.0)
        }),
    ];
    let mut v = EDGES.to_vec();
    v.extend(noise(400, 1));
    v.extend(noise(200, 2).iter().map(|x| 8.0 * x));
    for (name, tol, f) in all {
        check(name, Near(tol, 1e-6 * tol.min(1e-6) / 1e-6), |g| {
            let x = g.data(&v, &[v.len()])?;
            Ok(vec![f(g, x)?])
        });
        check(name, Near(2e-5, 1e-6), |g| {
            let x = floats(g, 3, &[7, 80]);
            // Where every one of them is smooth.
            let x = g.sigmoid(x)?;
            let x = g.mul_scalar(x, 0.9)?;
            let y = f(g, x)?;
            with_grads(g, &[y], &[x])
        });
    }
}

type Binary = fn(&mut Engine, Lazy, Lazy) -> Result<Lazy>;

#[test]
fn functions_of_two() {
    let all: [(&str, f64, Binary); 12] = [
        ("add", 0.0, |g, a, b| g.add(a, b)),
        ("sub", 0.0, |g, a, b| g.sub(a, b)),
        ("mul", 0.0, |g, a, b| g.mul(a, b)),
        ("div", 2e-7, |g, a, b| g.div(a, b)),
        ("maximum", 0.0, |g, a, b| g.maximum(a, b)),
        ("minimum", 0.0, |g, a, b| g.minimum(a, b)),
        ("less", 0.0, |g, a, b| g.less(a, b)),
        ("equal", 0.0, |g, a, b| g.equal(a, b)),
        ("fmod", 0.0, |g, a, b| g.fmod(a, b)),
        ("pow", 1e-5, |g, a, b| g.pow(a, b)),
        ("select", 0.0, |g, a, b| {
            let c = g.less(b, a)?;
            g.select(c, a, b)
        }),
        ("chain", 1e-6, |g, a, b| {
            let c = g.mul(a, b)?;
            let d = g.sub(a, c)?;
            let d = g.mul(d, d)?;
            g.add(d, b)
        }),
    ];
    for (name, tol, f) in all {
        check(name, Near(tol, 0.0), |g| {
            let (a, b) = (g.data(&EDGES, &[24, 1])?, g.data(&EDGES, &[24])?);
            Ok(vec![f(g, a, b)?])
        });
        check(name, Near(1e-5, 1e-6), |g| {
            let (a, b) = (floats(g, 1, &[5, 1, 33]), floats(g, 2, &[1, 9, 33]));
            let (a, b) = (g.abs(a)?, g.abs(b)?);
            let y = f(g, a, b)?;
            if matches!(g.dtype(y)?, DType::F32) && name != "less" && name != "equal" {
                with_grads(g, &[y], &[a, b])
            } else {
                Ok(vec![y])
            }
        });
    }
}

#[test]
fn integers() {
    let all: [(&str, Binary); 14] = [
        ("add", |g, a, b| g.add(a, b)),
        ("mul", |g, a, b| g.mul(a, b)),
        ("sub", |g, a, b| g.sub(a, b)),
        ("maximum", |g, a, b| g.maximum(a, b)),
        ("minimum", |g, a, b| g.minimum(a, b)),
        ("less", |g, a, b| g.less(a, b)),
        ("equal", |g, a, b| g.equal(a, b)),
        ("idiv", |g, a, b| g.idiv(a, b)),
        ("imod", |g, a, b| g.imod(a, b)),
        ("and", |g, a, b| g.bit_and(a, b)),
        ("or", |g, a, b| g.bit_or(a, b)),
        ("xor", |g, a, b| g.bit_xor(a, b)),
        ("left", |g, a, b| g.shift_left(a, b)),
        ("right", |g, a, b| g.shift_right(a, b)),
    ];
    let v = [
        0,
        1,
        -1,
        2,
        -2,
        5,
        -7,
        31,
        32,
        33,
        1000,
        -1000,
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
        16_777_217,
    ];
    for (name, f) in all {
        check(name, SAME, |g| {
            let (a, b) = (g.data_i32(&v, &[16, 1])?, g.data_i32(&v, &[16])?);
            let y = f(g, a, b)?;
            let s = g.sum(y, &[1])?;
            let m = g.max(y, &[0])?;
            Ok(vec![y, s, m])
        });
    }
}

#[test]
fn casts() {
    let mut v = EDGES.to_vec();
    v.extend([2e9, 3e9, -3e9, 65_504.0, 65_520.0, 1e5, 3e-8, 6e-5, 1e38]);
    v.extend(noise(300, 4).iter().map(|x| x * 100.0));
    let types = [DType::F32, DType::I32, DType::BF16, DType::F16];
    for from in types {
        for to in types {
            check(&format!("{from:?} as {to:?}"), SAME, |g| {
                let x = g.data(&v, &[v.len()])?;
                let x = g.cast(x, from)?;
                let y = g.cast(x, to)?;
                let z = g.add(y, y)?;
                Ok(vec![x, y, z])
            });
        }
    }
    for q in [QType::Q8_0, QType::Q4K, QType::Q6K] {
        let w = QMatrix::quantize(q, &noise(7 * 512, 1), 7, 512).unwrap();
        check("dequantized", SAME, |g| {
            let w = g.quantized(&w)?;
            let ids = g.data_i32(&[6, 0, 3, 3], &[4])?;
            Ok(vec![g.cast(w, DType::F32)?, g.take(w, 0, ids)?])
        });
        // The CPU rounds the left operand to 8 bits too.
        check("a quantized product", Near(0.0, 2e-2), |g| {
            let (x, w) = (floats(g, 2, &[3, 5, 512]), g.quantized(&w)?);
            Ok(vec![g.matmul_t(x, w)?])
        });
        check("a quantized product by its definition", SUMS, |g| {
            let (x, w) = (floats(g, 2, &[3, 5, 512]), g.quantized(&w)?);
            let f = g.cast(w, DType::F32)?;
            let f = g.transpose(f)?;
            Ok(vec![if g.device() == Device::Cpu {
                g.matmul(x, f)?
            } else {
                g.matmul_t(x, w)?
            }])
        });
    }
}

#[test]
fn halves() {
    for t in [DType::BF16, DType::F16] {
        check("a product of halves", Near(0.0, 2e-6), |g| {
            let w = g.data_as(&noise(130 * 70, 2), t, &[130, 70])?;
            let x = floats(g, 1, &[9, 70]);
            let y = g.matmul_t(x, w)?;
            let ids = places(g, 3, 130, &[11]);
            let e = g.take(w, 0, ids)?;
            let e = g.cast(e, DType::F32)?;
            with_grads(g, &[y, e], &[x])
        });
        check("a program of halves", SAME, |g| {
            let a = g.data_as(&noise(301, 1), t, &[301])?;
            let b = g.data_as(&noise(301, 2), t, &[301])?;
            let c = g.mul(a, b)?;
            let c = g.add(c, a)?;
            Ok(vec![c, g.max(c, &[])?])
        });
        check("halves put", SAME, |g| {
            let a = g.data_as(&noise(35, 1), t, &[5, 7])?;
            let b = g.data_as(&noise(21, 2), t, &[3, 7])?;
            let i = g.data_i32(&[4, 0, 4], &[3])?;
            Ok(vec![g.put(a, 0, i, b)?])
        });
    }
}

#[test]
fn shapes_move() {
    check("views", SAME, |g| {
        let x = floats(g, 1, &[4, 5, 6]);
        let p = g.permute(x, &[2, 0, 1])?;
        let r = g.reshape(p, &[8, 15])?;
        let f = g.flip(x, &[0, 2])?;
        let s = g.shrink(f, &[1, 0, 2], &[2, 5, 3])?;
        let d = g.pad(s, &[1, 0, 2], &[4, 6, 7], -1.5)?;
        let c = g.cat(&[p, p], 1)?;
        let z = g.shrink(x, &[0, 1, 1], &[4, 2, 2])?;
        let z = g.slice_scatter(x, z, &[0, 3, 4])?;
        let n = g.neg(f)?;
        Ok(vec![p, r, f, s, d, c, z, n])
    });
    check("many joined", SAME, |g| {
        let xs: Vec<Lazy> = (0..40)
            .map(|i| floats(g, i, &[3, 1 + i as usize % 4]))
            .collect();
        Ok(vec![g.cat(&xs, 1)?])
    });
    check("filled", SAME, |g| {
        Ok(vec![
            g.full(2.5, &[1000])?,
            g.full_i32(-7, &[3, 5])?,
            g.eye(9)?,
            g.rand(42, &[70_001])?,
        ])
    });
    check("normals", Near(1e-6, 1e-6), |g| {
        Ok(vec![g.randn(42, &[70_001])?])
    });
}

#[test]
fn reductions() {
    for s in [
        &[1usize, 1][..],
        &[3, 5],
        &[1, 300],
        &[300, 1],
        &[1000, 7],
        &[7, 70_001],
        &[9, 8, 7, 6],
    ] {
        for axes in [&[0usize][..], &[1], &[0, 1], &[]] {
            check(&format!("sums of {s:?} over {axes:?}"), SUMS, |g| {
                let x = floats(g, 1, s);
                let (a, b, m) = (g.sum(x, axes)?, g.mean(x, axes)?, g.max(x, axes)?);
                if g.shape(x)?.numel() > 100_000 {
                    return Ok(vec![a, b, m]);
                }
                with_grads(g, &[a, b, m], &[x])
            });
        }
    }
    check("softmax", Near(1e-5, 1e-6), |g| {
        let x = floats(g, 1, &[33, 65]);
        let (a, b) = (g.softmax(x, 1)?, g.log_softmax(x, 0)?);
        with_grads(g, &[a, b], &[x])
    });
    check("cross entropy", Near(1e-5, 1e-6), |g| {
        let (x, t) = (floats(g, 1, &[50, 11]), places(g, 2, 11, &[50]));
        let l = g.cross_entropy(x, t)?;
        with_grads(g, &[l], &[x])
    });
}

#[test]
fn products() {
    for (a, b) in [
        (&[1usize, 1][..], &[1usize, 1][..]),
        (&[1, 9], &[9, 1]),
        (&[17, 33], &[33, 65]),
        (&[130, 70], &[70, 129]),
        (&[3, 17, 5], &[3, 5, 40]),
        (&[3, 17, 5], &[5, 40]),
        (&[2, 1, 8, 7], &[1, 3, 7, 9]),
        (&[1, 600], &[600, 700]),
        (&[300, 2], &[2, 300]),
    ] {
        check(&format!("{a:?} by {b:?}"), SUMS, |g| {
            let (x, y) = (floats(g, 1, a), floats(g, 2, b));
            let p = g.matmul(x, y)?;
            with_grads(g, &[p], &[x, y])
        });
        check(&format!("{a:?} by {b:?} from views"), SUMS, |g| {
            let mut out = Vec::new();
            for flip in [false, true] {
                let mut ts = Vec::new();
                for s in [a, b] {
                    // Inside a larger tensor, transposed and backward.
                    let r = s.len();
                    let mut big = s.to_vec();
                    big.swap(r - 1, r - 2);
                    big[r - 1] += 2;
                    big[0] += 1;
                    let t = floats(g, 3, &big);
                    let mut start = vec![0; r];
                    (start[0], start[r - 1]) = (1, 1);
                    if r == 2 {
                        start[0] = 1;
                    }
                    let mut size = s.to_vec();
                    size.swap(r - 1, r - 2);
                    let t = g.shrink(t, &start, &size)?;
                    let t = g.transpose(t)?;
                    ts.push(if flip { g.flip(t, &[r - 1])? } else { t });
                }
                let p = g.matmul(ts[0], ts[1])?;
                out.push(p);
            }
            Ok(out)
        });
    }
}

#[test]
fn convolutions() {
    let w = |stride, padding, dilation, groups| Window {
        stride,
        padding,
        dilation,
        groups,
    };
    for (x, k, o) in [
        (&[2usize, 4, 31][..], &[6usize, 4, 3][..], w(1, 1, 1, 1)),
        (&[2, 4, 31], &[8, 2, 5], w(2, 2, 2, 2)),
        (&[2, 3, 17, 19], &[5, 3, 3, 3], w(1, 1, 1, 1)),
        (&[1, 6, 16, 15], &[6, 1, 3, 3], w(2, 1, 1, 6)),
        (&[2, 4, 12, 13], &[8, 2, 1, 3], w(1, 0, 2, 2)),
        (&[1, 16, 40, 40], &[32, 16, 3, 3], w(1, 1, 1, 1)),
        (&[1, 2, 7, 8, 9], &[3, 2, 2, 3, 3], w(1, 1, 1, 1)),
    ] {
        check(&format!("{x:?} with {k:?} {o:?}"), Near(0.0, 2e-6), |g| {
            let (x, k, b) = (floats(g, 1, x), floats(g, 2, k), floats(g, 3, &k[..1]));
            let y = g.conv(x, k, Some(b), o)?;
            with_grads(g, &[y], &[x, k, b])
        });
    }
    check("a transposed convolution", Near(0.0, 2e-6), |g| {
        let (x, k) = (floats(g, 1, &[2, 4, 9, 8]), floats(g, 2, &[4, 3, 3, 3]));
        let y = g.conv_transpose(x, k, None, w(2, 1, 1, 1), 1)?;
        with_grads(g, &[y], &[x, k])
    });
    check("pools", Near(0.0, 2e-6), |g| {
        let x = floats(g, 1, &[2, 3, 14, 13]);
        let m = g.max_pool(x, &[3, 2], w(2, 1, 1, 1))?;
        let a = g.avg_pool(x, &[2, 2], w(0, 0, 1, 1))?;
        let u = g.unfold(x, &[3, 3], w(2, 1, 2, 1), 0.5)?;
        with_grads(g, &[m, a, u], &[x])
    });
}

#[test]
fn cumulative() {
    for (s, axis) in [
        (&[1usize][..], 0),
        (&[5, 3], 0),
        (&[5, 3], 1),
        (&[4, 1000], 1),
        (&[1000, 3], 0),
        (&[70_001], 0),
        (&[2, 40_000, 2], 1),
    ] {
        // The CPU's own states are floats.
        let what = format!("scans of {s:?} along {axis}");
        check_with(&what, Near(2e-6, 2e-6), s[axis] > 4096, |g| {
            let x = floats(g, 1, s);
            let (m, at) = g.cummax(x, axis)?;
            let (c, l) = (g.cumsum(x, axis)?, g.logcumsumexp(x, axis)?);
            let mut out = with_grads(g, &[c, l, m], &[x])?;
            out.push(at);
            Ok(out)
        });
    }
}

#[test]
fn orders() {
    for (s, axis) in [
        (&[1usize][..], 0),
        (&[2, 3], 1),
        (&[9, 200], 1),
        (&[300, 5], 0),
        (&[3, 257], 1),
        (&[20_000], 0),
        (&[2, 5000], 1),
    ] {
        for down in [false, true] {
            check(&format!("{s:?} in order along {axis}"), SAME, |g| {
                let x = floats(g, 1, s);
                // Few values, so that many are equal.
                let y = g.trunc(x)?;
                let (v, i) = g.sort(x, axis, down)?;
                let j = g.argsort(y, axis, down)?;
                let k = s[axis].min(7);
                let (t, at) = g.topk(y, k, axis, down)?;
                Ok(vec![v, i, j, t, at])
            });
        }
    }
    check("numbers that are none in order", SAME, |g| {
        let x = g.data(&EDGES, &[24])?;
        Ok(vec![g.argsort(x, 0, false)?, g.argsort(x, 0, true)?])
    });
}

#[test]
fn lookups() {
    check("gathers and scatters", Near(0.0, 1e-6), |g| {
        let (x, y) = (floats(g, 1, &[40, 30]), floats(g, 2, &[25, 30]));
        let i = places(g, 3, 40, &[25, 30]);
        let a = g.gather(x, 0, i)?;
        let b = g.scatter_add(x, 0, i, y)?;
        let c = g.scatter(x, 0, i, y)?;
        let k = places(g, 4, 30, &[40, 9]);
        let d = g.gather(x, 1, k)?;
        with_grads(g, &[a, b, c, d], &[x, y])
    });
    check_with("many to one place", Near(0.0, 1e-6), true, |g| {
        let (z, x) = (g.full(0.0, &[3])?, floats(g, 1, &[60_000]));
        let i = places(g, 3, 3, &[60_000]);
        Ok(vec![g.scatter_add(z, 0, i, x)?])
    });
    check("integers added", SAME, |g| {
        let (z, x) = (g.full_i32(0, &[7])?, places(g, 1, 1 << 30, &[600]));
        let i = places(g, 3, 7, &[600]);
        Ok(vec![g.scatter_add(z, 0, i, x)?])
    });
    check("slices", Near(0.0, 1e-6), |g| {
        let (x, y) = (floats(g, 1, &[6, 20, 5]), floats(g, 2, &[6, 4, 5]));
        let i = g.data_i32(&[-3, 7, 7, 99], &[4])?;
        let (a, b) = (g.take(x, 1, i)?, g.put(x, 1, i, y)?);
        with_grads(g, &[a, b], &[x])
    });
    check("patterns", Near(2e-6, 1e-6), |g| {
        let mut r = crate::random::Rng::seed_from_u64(9);
        let at: Vec<(u32, u32)> = (0..3000)
            .map(|_| ((r.next_u64() % 90) as u32, (r.next_u64() % 70) as u32))
            .collect();
        let p = g.pattern(100, 70, &at)?;
        let x = floats(g, 1, &[70, 9]);
        let ys = [
            g.pattern_sum(&p, x)?,
            g.pattern_mean(&p, x)?,
            g.pattern_max(&p, x)?,
        ];
        with_grads(g, &ys, &[x])
    });
}

#[test]
fn transforms() {
    for n in [1, 2, 3, 8, 30, 97, 256, 1000, 1009, 4096, 20_000] {
        check_with(
            &format!("transforms of {n}"),
            Near(0.0, 3e-6),
            n > 4096,
            |g| {
                let x = floats(g, 1, &[3, n]);
                let f = g.rfft(x, 1)?;
                let b = g.irfft(f, 1, n)?;
                let c = floats(g, 2, &[2, n, 2]);
                let (d, e) = (g.fft(c, 1)?, g.ifft(c, 1)?);
                with_grads(g, &[f, b, d, e], &[x, c])
            },
        );
    }
}

#[test]
fn attention() {
    // Batches, heads of queries and keys, queries, keys and features.
    for [b, h, hk, q, k, d] in [
        [1, 1, 1, 1, 1, 1],
        [2, 4, 4, 9, 13, 8],
        [2, 6, 2, 40, 33, 16],
        [1, 2, 2, 130, 300, 32],
        [1, 1, 1, 300, 300, 5],
    ] {
        for how in 0..5 {
            check(
                &format!("attention {how} of {:?}", [b, h, hk, q, k, d]),
                Near(0.0, 4e-6),
                |g| {
                    let mut a = Attention::default();
                    match how {
                        1 => a.causal = Some(0),
                        2 => {
                            let m = places(g, 5, 3, &[q, k]);
                            a.mask = Some(m);
                        }
                        3 => {
                            let m = floats(g, 5, &[b, 1, q, k]);
                            a.mask = Some(m);
                            a.scale = Some(0.3);
                        }
                        4 => a.causal = Some(-1),
                        _ => {}
                    }
                    let q = floats(g, 1, &[b, h, q, d]);
                    let v = floats(g, 3, &[b, hk, k, d + 1]);
                    let k = floats(g, 2, &[b, hk, k, d]);
                    let y = g.attention(q, k, v, a)?;
                    with_grads(g, &[y], &[q, k, v])
                },
            );
        }
    }
}

/// Decompositions have no source, and run on copies.
#[test]
fn what_the_cpu_computes() {
    check_with("a decomposition amid kernels", Near(0.0, 1e-5), true, |g| {
        let x = floats(g, 1, &[6, 6]);
        let t = g.transpose(x)?;
        let s = g.matmul(x, t)?;
        let e = g.eye(6)?;
        let s = g.add(s, e)?;
        let c = g.cholesky(s)?;
        let t = g.transpose(c)?;
        Ok(vec![g.matmul(c, t)?])
    });
}

/// Four devices of a kind train as four processors do.
#[test]
fn a_mesh() {
    let train = |devices: &[Device]| -> Result<Vec<f32>> {
        let mut m = Mesh::on(devices, &[2, 2], &["data", "model"])?;
        let (rows, cols) = (Spec::over(&["data"]), Spec::over(&["", "model"]));
        let mut w = m.shard(&noise(20 * 32, 1), &[20, 32], &cols)?;
        let mut v = m.shard(&noise(32 * 4, 2), &[32, 4], &Spec::over(&["model"]))?;
        let x = m.shard(&noise(64 * 20, 3), &[64, 20], &rows)?;
        let t: Vec<i32> = (0..64).map(|i| i % 4).collect();
        let t = m.shard_i32(&t, &[64], &rows)?;
        let mut out = Vec::new();
        for step in 0..5 {
            m.set(x, &noise(64 * 20, step))?;
            let mark = m.graph().mark();
            let g = m.graph();
            let h = g.matmul(x, w)?;
            let h = g.tanh(h)?;
            let y = g.matmul(h, v)?;
            let l = g.cross_entropy(y, t)?;
            let d = m.grad(l, &[w, v])?;
            for (p, d) in [&mut w, &mut v].into_iter().zip(d) {
                let g = m.graph();
                let d = g.mul_scalar(d, -0.1)?;
                let n = g.add(*p, d)?;
                m.assign(*p, n)?;
            }
            m.realize(&[l])?;
            out.extend(m.read(l)?);
            m.graph().release(mark)?;
        }
        out.extend(m.read(w)?);
        out.extend(m.read(v)?);
        Ok(out)
    };
    let want = train(&[Device::Cpu; 4]).unwrap();
    for (i, (name, d)) in devices().iter().enumerate() {
        let device = Device::Cuda(100 + i);
        super::OPENED.lock().unwrap().push((device, Arc::clone(d)));
        let got = train(&[device; 4]).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{name}: {a} {b}");
        }
    }
}

/// A model that trains in place, whose plan is run again.
#[test]
fn a_step_repeated() {
    let train = |mut g: Engine| -> Result<Vec<Vec<f64>>> {
        let (mut w, mut v) = (floats(&mut g, 1, &[20, 30]), floats(&mut g, 2, &[30, 4]));
        let x = floats(&mut g, 3, &[64, 20]);
        let t = places(&mut g, 4, 4, &[64]);
        let mut losses = Vec::new();
        for step in 0..12 {
            let m = g.mark();
            g.set(x, &noise(64 * 20, step))?;
            let h = g.matmul(x, w)?;
            let h = g.gelu(h)?;
            let y = g.matmul(h, v)?;
            let l = g.cross_entropy(y, t)?;
            let d = g.grad(l, &[w, v])?;
            for (p, d) in [&mut w, &mut v].into_iter().zip(d) {
                let d = g.mul_scalar(d, -0.1 / (1.0 + step as f32))?;
                let n = g.add(*p, d)?;
                g.assign(*p, n)?;
            }
            g.realize(&[l])?;
            losses.push(f64::from(g.read(l)?[0]));
            g.release(m)?;
        }
        let mut out = values(&mut g, &[w, v])?;
        out.push(losses);
        assert!(g.plans_made() <= 3, "{} plans", g.plans_made());
        Ok(out)
    };
    let want = train(Engine::new()).unwrap();
    for (name, d) in devices() {
        let got = train(on(d)).unwrap();
        for (a, b) in got.iter().flatten().zip(want.iter().flatten()) {
            assert!((a - b).abs() < 1e-5, "{name}: {a} {b}");
        }
    }
}

#[test]
fn errors_change_nothing() {
    for (name, d) in devices() {
        let mut g = on(d);
        let x = g.data(&[1.0, 2.0, 3.0], &[3]).unwrap();
        for bad in [3, -1, i32::MAX, i32::MIN] {
            let i = g.data_i32(&[0, bad], &[2]).unwrap();
            let y = g.gather(x, 0, i).unwrap();
            let up = g.add(x, x).unwrap();
            g.assign(x, up).unwrap();
            assert!(g.realize(&[y]).is_err(), "{name}: {bad}");
            assert_eq!(g.read(x).unwrap(), [1.0, 2.0, 3.0], "{name}");
        }
        let (a, b) = (
            g.data_i32(&[7, 8], &[2]).unwrap(),
            g.data_i32(&[2, 0], &[2]).unwrap(),
        );
        let q = g.fmod(a, b).unwrap();
        assert!(g.realize(&[q]).is_err(), "{name}");
        // The next one is not blamed for it.
        let i = g.data_i32(&[2, 0], &[2]).unwrap();
        let y = g.gather(x, 0, i).unwrap();
        assert_eq!(values(&mut g, &[y]).unwrap(), [[3.0, 1.0]], "{name}");
    }
}

/// However many kernels wait for one another, the queue stays short enough that the
/// processor can sleep: the stand-in for a device refuses more.
#[test]
fn a_long_queue() {
    use super::dialect::{Ty, GROUP};
    use super::text::{bytes, source, Text};
    use super::Mem;
    const LAUNCHES: u32 = 3000;
    for (name, d) in devices() {
        let text = Text {
            outs: &[Ty::I],
            ins: &[],
            params: &["by"],
            body: "\to0[gid] += @by;\n",
        };
        let kernel = d.compile(&source(d.dialect(), &[], &text)).unwrap();
        let (mut sums, mut errors) = (Mem::new(d, GROUP).unwrap(), Mem::new(d, 1).unwrap());
        sums.write(bytes(&[0; GROUP])).unwrap();
        errors.write(&[0; 4]).unwrap();
        for _ in 0..LAUNCHES {
            super::mem::launch(&**d, kernel, 1, &[sums.written()], &[2], &errors).unwrap();
        }
        let all = sums.host().unwrap();
        assert!(all.iter().all(|v| v.to_bits() == 2 * LAUNCHES), "{name}");
    }
}

#[test]
fn division_by_multiplying() {
    for d in (1..2000).chain([
        4095,
        4096,
        65_537,
        1 << 20,
        (1 << 30) + 1,
        i32::MAX as usize,
    ]) {
        let (mul, shift) = super::gen::magic(d);
        for n in (0..50).flat_map(|k| [k * d, (k * d).wrapping_sub(1), k * d + d / 2]) {
            if let Ok(n) = i32::try_from(n) {
                let q = ((n as u64 * u64::from(mul)) >> 31) >> shift;
                assert_eq!(q, n as u64 / d as u64, "{n} / {d}");
            }
        }
        let n = i32::MAX as u64;
        assert_eq!(((n * u64::from(mul)) >> 31) >> shift, n / d as u64, "{d}");
    }
}
