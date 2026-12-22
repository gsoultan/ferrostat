//! Tensors sharded over a mesh give the results and gradients of one
//! engine, however they are laid out.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use ferrostat::engine::{Attention, DType, Engine, Lazy, Mesh, Spec, Traffic, Window};
use ferrostat::Result;

/// Numbers that look random, the same ones for a seed.
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}

struct Dice(u64);

impl Dice {
    fn roll(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 33) as usize % n
    }
}

/// A layout of a tensor of this shape that the mesh can hold.
fn random_spec(d: &mut Dice, m: &Mesh, shape: &[usize]) -> Spec {
    let mut axes = vec![""; shape.len()];
    for a in ["data", "model"] {
        let k = d.roll(shape.len() + 1);
        if k < shape.len() && axes[k].is_empty() && shape[k].is_multiple_of(m.size(a)) {
            axes[k] = a;
        }
    }
    let mut s = Spec::over(&axes);
    for (k, &n) in shape.iter().enumerate() {
        let p = m.size(axes[k]).max(1);
        if d.roll(3) == 0 && n >= 4 * p && n % (4 * p) == 0 {
            let q = n / 4;
            s = match d.roll(3) {
                0 => s.sections(k, &[q, 2 * q, q]),
                1 => s.sections(k, &[2 * q, 2 * q]),
                _ => s.sections(k, &[q, q, q, q]),
            };
        }
    }
    s
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let top = want.iter().fold(1.0f32, |m, w| m.max(w.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * top || g == w || g.is_nan() && w.is_nan(),
            "{what}: element {i}: {g}, not {w}"
        );
    }
}

type Op = fn(&mut Engine, &[Lazy]) -> Result<Lazy>;

fn meshes() -> Vec<Mesh> {
    [[2, 2], [4, 1], [1, 4], [2, 4], [1, 1]]
        .iter()
        .map(|s| Mesh::new(s, &["data", "model"]).unwrap())
        .collect()
}

/// Checks the value and the gradients of `f`, twice on the way: with a
/// gradient of `Σ w·f`, whose own computation is sharded too.
fn check(name: &str, f: Op, shapes: &[&[usize]], rounds: usize) {
    let data: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| values(i as u64 + 3, s.iter().product()))
        .collect();
    let loss = |g: &mut Engine, x: &[Lazy]| -> Result<(Lazy, Lazy)> {
        let y = f(g, x)?;
        let s = g.shape(y)?;
        let w = g.randn(9, s.as_slice())?;
        let l = g.mul(y, w)?;
        Ok((y, g.sum(l, &[])?))
    };
    let mut g = Engine::new();
    let x: Vec<Lazy> = (data.iter().zip(shapes))
        .map(|(v, s)| g.data(v, s).unwrap())
        .collect();
    let (y, l) = loss(&mut g, &x).unwrap();
    let d = g.grad(l, &x).unwrap();
    let mut all = vec![y, l];
    all.extend(&d);
    g.realize(&all).unwrap();
    let want: Vec<Vec<f32>> = all.iter().map(|&t| g.read(t).unwrap().to_vec()).collect();
    for mut m in meshes() {
        let mut dice = Dice(77);
        for round in 0..rounds {
            let mark = m.graph().mark();
            let specs: Vec<Spec> = shapes
                .iter()
                .map(|s| random_spec(&mut dice, &m, s))
                .collect();
            let what = format!("{name} on {:?} of {specs:?}", m.shape());
            let x: Vec<Lazy> = (data.iter().zip(shapes).zip(&specs))
                .map(|((v, s), p)| m.shard(v, s, p).unwrap())
                .collect();
            let (y, l) = loss(m.graph(), &x).unwrap();
            let d = m.grad(l, &x).unwrap();
            let mut all = vec![y, l];
            all.extend(&d);
            if round % 3 == 0 {
                // One after another.
                for &t in &all {
                    m.realize(&[t]).unwrap_or_else(|e| panic!("{what}: {e}"));
                }
            } else {
                m.realize(&all).unwrap_or_else(|e| panic!("{what}: {e}"));
            }
            for ((&t, w), k) in all.iter().zip(&want).zip(0..) {
                close(&m.read(t).unwrap(), w, 2e-5, &format!("{what}, result {k}"));
            }
            for (&d, x) in d.iter().zip(&x) {
                assert_eq!(m.spec_of(d).unwrap(), m.spec_of(*x).unwrap(), "{what}");
            }
            m.graph().release(mark).unwrap();
        }
    }
}

const ROUNDS: usize = 12;

#[test]
fn elementwise_operations() {
    let ab: [&[usize]; 2] = [&[4, 8], &[4, 8]];
    check(
        "add",
        |g, x| {
            let y = g.add(x[0], x[1])?;
            g.exp(y)
        },
        &ab,
        ROUNDS,
    );
    check(
        "mul",
        |g, x| {
            let y = g.mul(x[0], x[1])?;
            g.tanh(y)
        },
        &ab,
        ROUNDS,
    );
    check(
        "where",
        |g, x| {
            let c = g.less(x[0], x[1])?;
            g.select(c, x[0], x[1])
        },
        &ab,
        ROUNDS,
    );
    check(
        "broadcast",
        |g, x| g.sub(x[0], x[1]),
        &[&[4, 8], &[8]],
        ROUNDS,
    );
    check(
        "both broadcast",
        |g, x| g.mul(x[0], x[1]),
        &[&[4, 1, 8], &[4, 1]],
        ROUNDS,
    );
}

#[test]
fn products() {
    check(
        "matmul",
        |g, x| g.matmul(x[0], x[1]),
        &[&[4, 8], &[8, 4]],
        3 * ROUNDS,
    );
    check(
        "transposed",
        |g, x| g.matmul_t(x[0], x[1]),
        &[&[4, 8], &[16, 8]],
        2 * ROUNDS,
    );
    check(
        "stack",
        |g, x| g.matmul(x[0], x[1]),
        &[&[4, 4, 8], &[8, 4]],
        2 * ROUNDS,
    );
    check(
        "stacks",
        |g, x| g.matmul(x[0], x[1]),
        &[&[4, 8, 4], &[4, 4, 8]],
        2 * ROUNDS,
    );
    check(
        "vector",
        |g, x| g.matmul(x[0], x[1]),
        &[&[8], &[8, 4]],
        ROUNDS,
    );
    check(
        "mlp",
        |g, x| {
            let h = g.matmul(x[0], x[1])?;
            let h = g.relu(h)?;
            g.matmul(h, x[2])
        },
        &[&[4, 8], &[8, 16], &[16, 4]],
        2 * ROUNDS,
    );
    // A sum of products of parts, which is added up once.
    check(
        "partial",
        |g, x| {
            let a = g.matmul(x[0], x[1])?;
            let b = g.matmul(x[0], x[2])?;
            let y = g.add(a, b)?;
            let y = g.mul_scalar(y, 0.5)?;
            g.neg(y)
        },
        &[&[4, 8], &[8, 4], &[8, 4]],
        2 * ROUNDS,
    );
}

#[test]
fn reductions() {
    let a: [&[usize]; 1] = [&[4, 8]];
    check("sum", |g, x| g.sum(x[0], &[1]), &a, ROUNDS);
    check(
        "sum all",
        |g, x| {
            let y = g.mul(x[0], x[0])?;
            g.sum(y, &[])
        },
        &a,
        ROUNDS,
    );
    check("mean", |g, x| g.mean(x[0], &[0]), &a, ROUNDS);
    check("max", |g, x| g.max(x[0], &[0]), &a, ROUNDS);
    check(
        "max of max",
        |g, x| {
            let y = g.max(x[0], &[0])?;
            g.max(y, &[0])
        },
        &a,
        ROUNDS,
    );
    check("softmax", |g, x| g.softmax(x[0], 1), &a, ROUNDS);
    check("log-softmax", |g, x| g.log_softmax(x[0], 0), &a, ROUNDS);
}

#[test]
fn movements() {
    let a: [&[usize]; 1] = [&[4, 16]];
    check(
        "merge",
        |g, x| {
            let y = g.reshape(x[0], &[64])?;
            g.exp(y)
        },
        &a,
        2 * ROUNDS,
    );
    check(
        "split",
        |g, x| {
            let y = g.reshape(x[0], &[4, 2, 8])?;
            g.permute(y, &[2, 1, 0])
        },
        &a,
        2 * ROUNDS,
    );
    check(
        "split far",
        |g, x| {
            let y = g.reshape(x[0], &[2, 2, 4, 4])?;
            let y = g.permute(y, &[0, 2, 1, 3])?;
            let y = g.sin(y)?;
            g.reshape(y, &[8, 8])
        },
        &a,
        2 * ROUNDS,
    );
    check(
        "transpose",
        |g, x| {
            let y = g.transpose(x[0])?;
            g.sin(y)
        },
        &a,
        ROUNDS,
    );
    check("flip", |g, x| g.flip(x[0], &[1]), &a, ROUNDS);
    check("slice", |g, x| g.shrink(x[0], &[1, 3], &[2, 5]), &a, ROUNDS);
    check(
        "sections",
        |g, x| {
            let p = g.shrink(x[0], &[0, 0], &[4, 4])?;
            let q = g.shrink(x[0], &[0, 4], &[4, 8])?;
            let q = g.shrink(q, &[0, 4], &[4, 4])?;
            let r = g.shrink(x[0], &[0, 12], &[4, 4])?;
            let y = g.add(p, r)?;
            g.mul(y, q)
        },
        &a,
        3 * ROUNDS,
    );
    check(
        "cat",
        |g, x| {
            let y = g.cat(x, 1)?;
            g.exp(y)
        },
        &[&[4, 8], &[4, 4]],
        2 * ROUNDS,
    );
    check(
        "stack",
        |g, x| {
            let y = g.cat(x, 0)?;
            g.exp(y)
        },
        &[&[4, 8], &[8, 8]],
        2 * ROUNDS,
    );
    check(
        "pad",
        |g, x| g.pad(x[0], &[0, 1], &[4, 19], 0.0),
        &a,
        ROUNDS,
    );
    check(
        "fill",
        |g, x| g.pad(x[0], &[4, 0], &[8, 16], 1.5),
        &a,
        ROUNDS,
    );
    check(
        "overwrite",
        |g, x| g.slice_scatter(x[0], x[1], &[0, 4]),
        &[&[4, 16], &[4, 8]],
        2 * ROUNDS,
    );
}

/// Whole numbers in `0..n` out of the values of `t`.
fn places(g: &mut Engine, t: Lazy, n: f32) -> Result<Lazy> {
    let t = g.detach(t)?;
    let t = g.add_scalar(t, 2.0)?;
    let t = g.mul_scalar(t, n / 4.001)?;
    g.cast(t, DType::I32)
}

#[test]
fn indices() {
    check(
        "gather",
        |g, x| {
            let i = places(g, x[1], 4.0)?;
            g.gather(x[0], 0, i)
        },
        &[&[4, 8], &[8, 8]],
        2 * ROUNDS,
    );
    check(
        "gather fewer",
        |g, x| {
            let i = places(g, x[1], 8.0)?;
            g.gather(x[0], 1, i)
        },
        &[&[8, 8], &[4, 8]],
        2 * ROUNDS,
    );
    check(
        "scatter add",
        |g, x| {
            let i = places(g, x[1], 4.0)?;
            g.scatter_add(x[0], 0, i, x[2])
        },
        &[&[4, 8], &[8, 8], &[8, 8]],
        2 * ROUNDS,
    );
    check(
        "take",
        |g, x| {
            let i = places(g, x[1], 8.0)?;
            let y = g.take(x[0], 0, i)?;
            g.sin(y)
        },
        &[&[8, 4], &[4, 8]],
        3 * ROUNDS,
    );
    check(
        "take inside",
        |g, x| {
            let i = places(g, x[1], 8.0)?;
            g.take(x[0], 1, i)
        },
        &[&[4, 8, 4], &[8]],
        2 * ROUNDS,
    );
    check(
        "put",
        |g, x| {
            let i = g.data_i32(&[2, 0], &[2])?;
            g.put(x[0], 1, i, x[1])
        },
        &[&[4, 3, 8], &[4, 2, 8]],
        2 * ROUNDS,
    );
    check(
        "cross-entropy",
        |g, x| {
            let i = places(g, x[1], 8.0)?;
            g.cross_entropy(x[0], i)
        },
        &[&[4, 8], &[4]],
        2 * ROUNDS,
    );
}

#[test]
fn lines_and_matrices() {
    let a: [&[usize]; 1] = [&[4, 8]];
    check("cumsum", |g, x| g.cumsum(x[0], 1), &a, ROUNDS);
    check("logcumsumexp", |g, x| g.logcumsumexp(x[0], 0), &a, ROUNDS);
    check("sort", |g, x| Ok(g.sort(x[0], 1, false)?.0), &a, ROUNDS);
    check("top", |g, x| Ok(g.topk(x[0], 4, 1, true)?.0), &a, ROUNDS);
    check("fourier", |g, x| g.fft(x[0], 1), &[&[4, 8, 2]], ROUNDS);
    check(
        "solve",
        |g, x| {
            let i = g.eye(4)?;
            let i = g.mul_scalar(i, 9.0)?;
            let a = g.add(x[0], i)?;
            g.solve(a, x[1])
        },
        &[&[4, 4, 4], &[4, 4, 8]],
        ROUNDS,
    );
    check(
        "cholesky",
        |g, x| {
            let t = g.transpose(x[0])?;
            let a = g.matmul(x[0], t)?;
            let i = g.eye(4)?;
            let a = g.add(a, i)?;
            g.cholesky(a)
        },
        &[&[4, 4, 4]],
        ROUNDS,
    );
    check(
        "dropout",
        |g, x| {
            let r = g.rand(5, &[4, 8])?;
            g.mul(x[0], r)
        },
        &a,
        ROUNDS,
    );
    check(
        "edges",
        |g, x| {
            let p = g.pattern(4, 4, &[(0, 1), (1, 2), (3, 0), (3, 3)])?;
            g.pattern_mean(&p, x[0])
        },
        &a,
        ROUNDS,
    );
}

#[test]
fn windows() {
    let xw: [&[usize]; 3] = [&[4, 4, 8, 8], &[8, 4, 3, 3], &[8]];
    check(
        "conv",
        |g, x| {
            let w = Window {
                padding: 1,
                ..Window::default()
            };
            g.conv(x[0], x[1], Some(x[2]), w)
        },
        &xw,
        2 * ROUNDS,
    );
    check(
        "conv transpose",
        |g, x| {
            g.conv_transpose(
                x[0],
                x[1],
                None,
                Window {
                    stride: 2,
                    ..Window::default()
                },
                0,
            )
        },
        &[&[4, 4, 3, 3], &[4, 8, 2, 2]],
        ROUNDS,
    );
    check(
        "max pool",
        |g, x| g.max_pool(x[0], &[2, 2], Window::default()),
        &xw[..1],
        ROUNDS,
    );
    check(
        "mean pool",
        |g, x| g.avg_pool(x[0], &[2, 2], Window::default()),
        &xw[..1],
        ROUNDS,
    );
}

#[test]
fn attention() {
    let causal = |g: &mut Engine, x: &[Lazy]| {
        let how = Attention {
            causal: Some(0),
            ..Attention::default()
        };
        g.attention(x[0], x[1], x[2], how)
    };
    let s: &[usize] = &[4, 4, 6, 8];
    check("causal", causal, &[s, s, s], 3 * ROUNDS);
    let q: &[usize] = &[2, 8, 6, 8];
    let k: &[usize] = &[2, 4, 6, 8];
    check(
        "grouped",
        |g, x| g.attention(x[0], x[1], x[2], Attention::default()),
        &[q, k, k],
        3 * ROUNDS,
    );
    check(
        "masked",
        |g, x| {
            let z = g.scalar(0.5)?;
            let m = g.less(x[3], z)?;
            let m = g.cast(m, DType::I32)?;
            let how = Attention {
                mask: Some(m),
                ..Attention::default()
            };
            g.attention(x[0], x[1], x[2], how)
        },
        &[s, s, s, &[4, 1, 1, 6]],
        2 * ROUNDS,
    );
    check(
        "flat",
        |g, x| g.attention(x[0], x[1], x[2], Attention::default()),
        &[&[6, 8], &[6, 8], &[6, 4]],
        ROUNDS,
    );
}

#[test]
fn a_tensor_goes_out_and_comes_back() {
    for mut m in meshes() {
        for spec in [
            Spec::whole(),
            Spec::over(&["data"]),
            Spec::over(&["", "model"]),
            Spec::over(&["model", "data"]),
            Spec::over(&["", "model"]).sections(1, &[4, 8, 4]),
        ] {
            let v = values(1, 64);
            let x = m.shard(&v, &[4, 16], &spec).unwrap();
            assert_eq!(m.read(x).unwrap(), v);
            for dtype in [DType::BF16, DType::F16] {
                let h = m.shard_as(&v, dtype, &[4, 16], &spec).unwrap();
                let two = m.graph().mul_scalar(h, 2.0).unwrap();
                let two = m.constrain(two, &Spec::over(&["model"])).unwrap();
                m.realize(&[two]).unwrap();
                let mut g = Engine::new();
                let e = g.data_as(&v, dtype, &[4, 16]).unwrap();
                let e2 = g.mul_scalar(e, 2.0).unwrap();
                g.realize(&[e2]).unwrap();
                let mut want = vec![0.0; 64];
                g.read_floats(e, &mut want).unwrap();
                assert_eq!(m.read(h).unwrap(), want);
                g.read_floats(e2, &mut want).unwrap();
                assert_eq!(m.read(two).unwrap(), want);
            }
            let i: Vec<i32> = (-32..32).collect();
            let t = m.shard_i32(&i, &[4, 16], &spec).unwrap();
            let s = m.graph().sum(t, &[1]).unwrap();
            m.realize(&[s]).unwrap();
            assert_eq!(m.read_i32(t).unwrap(), i);
            assert_eq!(m.read_i32(s).unwrap(), [-392, -136, 120, 376]);
        }
    }
}

#[test]
fn a_constraint_turns_an_all_reduce_into_a_reduce_scatter() {
    let (xv, wv) = (values(1, 64), values(2, 128));
    for (spec, reduce, scatter) in [(Spec::whole(), 1, 0), (Spec::over(&["data"]), 0, 1)] {
        let mut m = Mesh::new(&[4], &["data"]).unwrap();
        let x = m.shard(&xv, &[4, 16], &Spec::over(&["", "data"])).unwrap();
        let w = m.shard(&wv, &[16, 8], &Spec::over(&["data"])).unwrap();
        let y = m.graph().matmul(x, w).unwrap();
        let y = m.constrain(y, &spec).unwrap();
        assert_eq!(m.spec_of(y).unwrap(), spec);
        assert_eq!(m.traffic(), Traffic::default());
        m.realize(&[y]).unwrap();
        let t = m.traffic();
        assert_eq!(
            (t.all_reduces, t.reduce_scatters, t.all_gathers, t.bytes),
            (reduce, scatter, 0, 4 * 32 * 4)
        );
    }
}

#[test]
fn what_does_not_fit_is_refused() {
    let new = |s: &[usize], a: &[&str]| Mesh::new(s, a).is_err();
    assert!(new(&[], &[]) && new(&[2, 2], &["a"]) && new(&[2, 2], &["a", "a"]));
    assert!(new(&[0], &["a"]) && new(&[2], &[""]) && new(&[1 << 40, 1 << 40], &["a", "b"]));
    let mut m = Mesh::new(&[2, 2], &["data", "model"]).unwrap();
    let v = values(1, 12);
    for spec in [
        Spec::over(&["data"]),
        Spec::over(&["", "pipe"]),
        Spec::over(&["", "", "data"]),
        Spec::over(&["", "model"]).sections(1, &[1, 3]),
        Spec::over(&["", "model"]).sections(1, &[2, 4]),
    ] {
        assert!(m.shard(&v, &[3, 4], &spec).is_err(), "{spec:?}");
    }
    assert!(m
        .shard(&v[..8], &[2, 4], &Spec::over(&["model", "model"]))
        .is_err());
    assert!(m.shard(&v, &[2, 4], &Spec::whole()).is_err());
    let x = m.shard(&v, &[3, 4], &Spec::whole()).unwrap();
    assert!(m.set(x, &v[..3]).is_err() && m.set_i32(x, &[0; 12]).is_err());
    assert!(m.read_i32(x).is_err());
    let y = m.graph().exp(x).unwrap();
    assert!(m.read(y).is_err());
    // The graph alone holds no memory of a sharded tensor.
    assert!(m.graph().realize(&[y]).is_err());
    // An index out of range changes nothing.
    let i = m.shard_i32(&[0, 1, 9], &[3, 1], &Spec::whole()).unwrap();
    let z = m.graph().gather(x, 1, i).unwrap();
    let z = m.graph().expand(z, &[3, 4]).unwrap();
    m.assign(x, z).unwrap();
    assert!(m.realize(&[]).is_err());
    assert_eq!(m.read(x).unwrap(), v);
    // A value computed lazily from memory written over since.
    let y = m.graph().exp(x).unwrap();
    m.set(x, &[1.0; 12]).unwrap();
    assert!(m.realize(&[y]).is_err());
    // Released memory is used again.
    let before = m.memory();
    for _ in 0..5 {
        let mark = m.graph().mark();
        let t = m.shard(&v, &[3, 4], &Spec::whole()).unwrap();
        m.graph().release(mark).unwrap();
        assert!(m.read(t).is_err());
    }
    assert!(m.memory() <= before + 4 * 4 * 64);
}

// --- Training ---

const STEPS: usize = 3;

struct Net {
    shapes: &'static [&'static [usize]],
    input: &'static [usize],
    output: &'static [usize],
    f: Op,
    /// By columns and rows over the axis "model".
    split: fn() -> Vec<Spec>,
}

fn mlp(g: &mut Engine, x: &[Lazy]) -> Result<Lazy> {
    // x, up, bias, down, bias
    let h = g.matmul_t(x[0], x[1])?;
    let h = g.add(h, x[2])?;
    let h = g.gelu(h)?;
    let y = g.matmul_t(h, x[3])?;
    g.add(y, x[4])
}

fn block(g: &mut Engine, x: &[Lazy]) -> Result<Lazy> {
    // x: [4, 6, 16], qkv: [48, 16], bias, out: [16, 16], up, down
    let qkv = g.matmul_t(x[0], x[1])?;
    let qkv = g.add(qkv, x[2])?;
    let mut heads = [qkv; 3];
    for (k, h) in heads.iter_mut().enumerate() {
        let t = g.shrink(qkv, &[0, 0, 16 * k], &[4, 6, 16])?;
        let t = g.reshape(t, &[4, 6, 4, 4])?;
        *h = g.permute(t, &[0, 2, 1, 3])?;
    }
    let how = Attention {
        causal: Some(0),
        ..Attention::default()
    };
    let y = g.attention(heads[0], heads[1], heads[2], how)?;
    let y = g.permute(y, &[0, 2, 1, 3])?;
    let y = g.reshape(y, &[4, 6, 16])?;
    let y = g.matmul_t(y, x[3])?;
    let y = g.add(x[0], y)?;
    let h = g.matmul_t(y, x[4])?;
    let h = g.gelu(h)?;
    let h = g.matmul_t(h, x[5])?;
    g.add(y, h)
}

const NETS: [Net; 2] = [
    Net {
        shapes: &[&[32, 12], &[32], &[4, 32], &[4]],
        input: &[8, 12],
        output: &[8, 4],
        f: mlp,
        split: || {
            vec![
                Spec::over(&["model"]),
                Spec::over(&["model"]),
                Spec::over(&["", "model"]),
                Spec::whole(),
            ]
        },
    },
    Net {
        shapes: &[&[48, 16], &[48], &[16, 16], &[64, 16], &[16, 64]],
        input: &[4, 6, 16],
        output: &[4, 6, 16],
        f: block,
        split: || {
            let qkv = Spec::over(&["model"]).sections(0, &[16, 16, 16]);
            let (col, row) = (Spec::over(&["model"]), Spec::over(&["", "model"]));
            vec![qkv.clone(), qkv, row.clone(), col, row]
        },
    },
];

fn size(s: &[usize]) -> usize {
    s.iter().product()
}

/// One step of SGD with momentum: the loss, and the new values.
fn step(g: &mut Engine, net: &Net, x: Lazy, y: Lazy, w: &[Lazy]) -> Result<Lazy> {
    let mut args = vec![x];
    args.extend(w);
    let out = (net.f)(g, &args)?;
    let d = g.sub(out, y)?;
    let d = g.mul(d, d)?;
    g.mean(d, &[])
}

fn update(g: &mut Engine, w: Lazy, v: Lazy, d: Lazy) -> Result<(Lazy, Lazy)> {
    let v = g.mul_scalar(v, 0.9)?;
    let v = g.add(v, d)?;
    let s = g.mul_scalar(v, 0.05)?;
    Ok((g.sub(w, s)?, v))
}

/// The losses and the weights after training on one engine.
fn alone(net: &Net) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut g = Engine::new();
    let w: Vec<Lazy> = (net.shapes.iter().enumerate())
        .map(|(i, s)| {
            let v: Vec<f32> = values(i as u64 + 50, size(s))
                .iter()
                .map(|v| v * 0.2)
                .collect();
            g.data(&v, s).unwrap()
        })
        .collect();
    let m: Vec<Lazy> = net
        .shapes
        .iter()
        .map(|s| g.data(&vec![0.0; size(s)], s).unwrap())
        .collect();
    let mut losses = Vec::new();
    for k in 0..STEPS as u64 {
        let mark = g.mark();
        let x = g
            .data(&values(100 + k, size(net.input)), net.input)
            .unwrap();
        let y = g
            .data(&values(200 + k, size(net.output)), net.output)
            .unwrap();
        let l = step(&mut g, net, x, y, &w).unwrap();
        let d = g.grad(l, &w).unwrap();
        for ((&w, &m), &d) in w.iter().zip(&m).zip(&d) {
            let (a, b) = update(&mut g, w, m, d).unwrap();
            g.assign(w, a).unwrap();
            g.assign(m, b).unwrap();
        }
        g.realize(&[l]).unwrap();
        losses.push(g.read(l).unwrap()[0]);
        g.release(mark).unwrap();
    }
    (
        losses,
        w.iter().map(|&w| g.read(w).unwrap().to_vec()).collect(),
    )
}

fn sharded(net: &Net, m: &mut Mesh, specs: &[Spec], replay: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut w = Vec::new();
    let mut mom = Vec::new();
    for ((i, s), p) in net.shapes.iter().enumerate().zip(specs) {
        let v: Vec<f32> = values(i as u64 + 50, size(s))
            .iter()
            .map(|v| v * 0.2)
            .collect();
        w.push(m.shard(&v, s, p).unwrap());
        mom.push(m.shard(&vec![0.0; size(s)], s, p).unwrap());
    }
    let data = Spec::over(&["data"]);
    let mut losses = Vec::new();
    let mut kept = None;
    for k in 0..STEPS as u64 {
        let (xv, yv) = (
            values(100 + k, size(net.input)),
            values(200 + k, size(net.output)),
        );
        if let Some((x, y, l, tape)) = &mut kept {
            m.set(*x, &xv).unwrap();
            m.set(*y, &yv).unwrap();
            m.replay(tape).unwrap();
            losses.push(m.read(*l).unwrap()[0]);
            continue;
        }
        let mark = m.graph().mark();
        let x = m.shard(&xv, net.input, &data).unwrap();
        let y = m.shard(&yv, net.output, &data).unwrap();
        let l = step(m.graph(), net, x, y, &w).unwrap();
        let d = m.grad(l, &w).unwrap();
        for ((&w, &v), &d) in w.iter().zip(&mom).zip(&d) {
            let (a, b) = update(m.graph(), w, v, d).unwrap();
            m.assign(w, a).unwrap();
            m.assign(v, b).unwrap();
        }
        if replay {
            kept = Some((x, y, l, m.record(&[l]).unwrap()));
            losses.push(m.read(l).unwrap()[0]);
            continue;
        }
        m.realize(&[l]).unwrap();
        losses.push(m.read(l).unwrap()[0]);
        m.graph().release(mark).unwrap();
    }
    if let Some(k) = kept {
        m.forget(k.3);
    }
    (losses, w.iter().map(|&w| m.read(w).unwrap()).collect())
}

#[test]
fn training_matches_one_device() {
    for (n, net) in NETS.iter().enumerate() {
        let want = alone(net);
        let whole = vec![Spec::whole(); net.shapes.len()];
        for (name, shape) in [
            ("data-parallel", [4, 1]),
            ("tensor-parallel", [1, 4]),
            ("fully sharded", [4, 1]),
            ("data and tensor", [2, 2]),
            ("fully sharded and tensor", [2, 2]),
        ] {
            for replay in [false, true] {
                let mut m = Mesh::new(&shape, &["data", "model"]).unwrap();
                let specs = match name {
                    "data-parallel" => whole.clone(),
                    "tensor-parallel" | "data and tensor" => (net.split)(),
                    "fully sharded" => net
                        .shapes
                        .iter()
                        .map(|s| m.fully_shard("data", s))
                        .collect(),
                    _ => ((net.split)().into_iter().zip(net.shapes))
                        .map(|(s, d)| {
                            if s == Spec::whole() {
                                m.fully_shard("data", d)
                            } else {
                                s
                            }
                        })
                        .collect(),
                };
                let got = sharded(net, &mut m, &specs, replay);
                let what = format!("net {n}, {name}, replay {replay}: {:?}", m.traffic());
                println!("{what}");
                close(&got.0, &want.0, 1e-5, &what);
                for (g, w) in got.1.iter().zip(&want.1) {
                    close(g, w, 1e-5, &what);
                }
            }
        }
    }
}

/// The transfers of a step are those the strategies are known for.
#[test]
fn strategies_move_what_they_should() {
    let run = |shape: [usize; 2], fully: bool, split: bool| {
        let net = &NETS[1];
        let mut m = Mesh::new(&shape, &["data", "model"]).unwrap();
        let specs: Vec<Spec> = if split {
            (net.split)()
        } else if fully {
            net.shapes
                .iter()
                .map(|s| m.fully_shard("data", s))
                .collect()
        } else {
            vec![Spec::whole(); net.shapes.len()]
        };
        sharded(net, &mut m, &specs, false);
        let t = m.traffic();
        let n = STEPS as u64;
        assert_eq!(
            (t.all_reduces % n, t.reduce_scatters % n, t.all_gathers % n),
            (0, 0, 0)
        );
        (t.all_reduces / n, t.reduce_scatters / n, t.all_gathers / n)
    };
    // An all-reduce for each of five gradients and one for the loss.
    assert_eq!(run([4, 1], false, false), (6, 0, 0));
    // Each weight is gathered once and each gradient scattered.
    assert_eq!(run([4, 1], true, false), (1, 5, 5));
    // The sums of the two projections by rows, and of the gradient that flows
    // back through the second by columns; none flows into the input.
    assert_eq!(run([1, 4], false, true), (3, 0, 0));
}
