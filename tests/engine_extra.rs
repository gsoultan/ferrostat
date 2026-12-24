//! Scans, sorts, sparse patterns, Fourier transforms, linear algebra,
//! attention and samplers of the lazy engine: values and first and second
//! derivatives against PyTorch in `f64`, large inputs against their
//! definitions, and refusals.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use ferrostat::engine::{Attention, Engine, Lazy};
use ferrostat::{Result, StatError};

#[path = "reference/engine_extra.rs"]
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::approx_constant)]
mod reference;

type Fun<'a> = &'a dyn Fn(&mut Engine, &[Lazy]) -> Result<Lazy>;

fn input(g: &mut Engine, seed: usize, s: &[usize]) -> Lazy {
    let n: usize = s.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|i| ((i * i * 7 + i * 5 + seed * 11) % 61) as f32 / 32.0 - 0.9375)
        .collect();
    g.data(&v, s).unwrap()
}

fn weights(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i * 5 % 7) as f32 / 4.0 - 0.625).collect()
}

fn check(name: &str, tol: f64, shapes: &[&[usize]], f: Fun<'_>) {
    let want = reference::CASES.iter().find(|c| c.0 == name).unwrap().1;
    let mut g = Engine::new();
    let xs: Vec<Lazy> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| input(&mut g, i, s))
        .collect();
    let y = f(&mut g, &xs).unwrap_or_else(|e| panic!("{name}: {e}"));
    let s = g.shape(y).unwrap();
    let w = g.data(&weights(s.numel()), s.as_slice()).unwrap();
    let l = g.mul(y, w).unwrap();
    let l = g.sum(l, &[]).unwrap();
    let first = g.grad(l, &xs).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut all = g.scalar(0.0).unwrap();
    for &d in &first {
        let d2 = g.mul(d, d).unwrap();
        let d2 = g.sum(d2, &[]).unwrap();
        all = g.add(all, d2).unwrap();
    }
    let second = g.grad(all, &xs).unwrap_or_else(|e| panic!("{name}: {e}"));
    let out = [&[y][..], &first, &second].concat();
    g.realize(&out).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(out.len(), want.len());
    for (i, (&t, want)) in out.iter().zip(want).enumerate() {
        let got = g.read(t).unwrap();
        assert_eq!(got.len(), want.len(), "{name}, output {i}");
        let size = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let off = got
            .iter()
            .zip(*want)
            .map(|(a, b)| (f64::from(*a) - b).abs() / size)
            .fold(0.0f64, |m, v| if v.is_nan() { f64::NAN } else { m.max(v) });
        assert!(
            off <= tol,
            "{name}, output {i}: off by {off:e}\n{got:?}\n{want:?}"
        );
    }
}

fn square(g: &mut Engine, x: Lazy) -> Result<Lazy> {
    g.mul(x, x)
}

/// `x + k·1`.
fn dominant(g: &mut Engine, x: Lazy, k: f32) -> Result<Lazy> {
    let s = g.shape(x)?;
    let e = g.eye(s[s.rank() - 1])?;
    let e = g.mul_scalar(e, k)?;
    g.add(x, e)
}

fn flat(g: &mut Engine, ts: &[Lazy]) -> Result<Lazy> {
    let mut v = Vec::new();
    for &t in ts {
        let n = g.shape(t)?.numel();
        v.push(g.reshape(t, &[n])?);
    }
    g.cat(&v, 0)
}

#[test]
fn scans_and_sorts_match_pytorch() {
    for axis in 0..3 {
        check(&format!("cumsum{axis}"), 1e-6, &[&[5, 3, 4]], &|g, x| {
            let x = square(g, x[0])?;
            g.cumsum(x, axis)
        });
    }
    for (axis, s) in [[7, 3], [3, 7]].iter().enumerate() {
        check(&format!("cummax{axis}"), 1e-6, &[s], &|g, x| {
            let x = g.exp(x[0])?;
            Ok(g.cummax(x, axis)?.0)
        });
        check(&format!("sort{axis}"), 1e-6, &[s], &|g, x| {
            let x = g.exp(x[0])?;
            Ok(g.sort(x, axis, axis == 1)?.0)
        });
    }
    check("lcse0", 2e-6, &[&[6, 3]], &|g, x| g.logcumsumexp(x[0], 0));
    check("lcse1", 2e-6, &[&[3, 9]], &|g, x| g.logcumsumexp(x[0], 1));
    check("topk", 1e-6, &[&[3, 9]], &|g, x| {
        // Without ties, whose order PyTorch leaves open.
        let d: Vec<f32> = (0..27).map(|i| i as f32 / 64.0).collect();
        let d = g.data(&d, &[3, 9])?;
        let x = g.add(x[0], d)?;
        let x = g.exp(x)?;
        Ok(g.topk(x, 2, 1, true)?.0)
    });
}

const ENTRIES: [(u32, u32); 8] = [
    (3, 2),
    (0, 1),
    (1, 0),
    (3, 1),
    (0, 3),
    (3, 3),
    (4, 0),
    (3, 1),
];

#[test]
fn patterns_match_pytorch() {
    check("psum", 1e-6, &[&[4, 3]], &|g, x| {
        let p = g.pattern(6, 4, &ENTRIES)?;
        let y = g.pattern_sum(&p, x[0])?;
        square(g, y)
    });
    check("pmean", 1e-6, &[&[4, 3]], &|g, x| {
        let p = g.pattern(6, 4, &ENTRIES)?;
        let y = g.pattern_mean(&p, x[0])?;
        square(g, y)
    });
    check("pmax", 1e-6, &[&[4, 3]], &|g, x| {
        let p = g.pattern(6, 4, &ENTRIES)?;
        let y = g.pattern_max(&p, x[0])?;
        square(g, y)
    });
}

#[test]
fn fourier_transforms_match_pytorch() {
    type Case<'a> = (&'a str, &'a [usize], Fun<'a>);
    let cases: [Case<'_>; 8] = [
        ("fft0", &[5, 3, 2], &|g, x| g.fft(x[0], 0)),
        ("fft1", &[3, 8, 2], &|g, x| g.fft(x[0], 1)),
        ("ifft", &[3, 6, 2], &|g, x| g.ifft(x[0], 1)),
        ("rfft", &[3, 7], &|g, x| g.rfft(x[0], 1)),
        ("rfft0", &[6, 3], &|g, x| g.rfft(x[0], 0)),
        ("irfft8", &[3, 5, 2], &|g, x| g.irfft(x[0], 1, 8)),
        ("irfft7", &[3, 5, 2], &|g, x| g.irfft(x[0], 1, 7)),
        ("irfft12", &[4, 3, 2], &|g, x| g.irfft(x[0], 0, 12)),
    ];
    for (name, s, f) in cases {
        check(name, 1e-6, &[s], &|g, x| {
            let y = f(g, x)?;
            square(g, y)
        });
    }
}

#[test]
fn solvers_match_pytorch() {
    let solve: Fun<'_> = &|g, x| {
        let a = dominant(g, x[0], 3.0)?;
        g.solve(a, x[1])
    };
    check("cholesky", 1e-5, &[&[2, 4, 4]], &|g, x| {
        let t = g.transpose(x[0])?;
        let a = g.matmul(x[0], t)?;
        let a = dominant(g, a, 1.0)?;
        g.cholesky(a)
    });
    for (name, upper, a, b) in [
        ("tril", false, &[2, 4, 4][..], &[4, 3][..]),
        ("triu", true, &[4, 4], &[2, 4, 3]),
    ] {
        check(name, 1e-5, &[a, b], &|g, x| {
            let a = dominant(g, x[0], 3.0)?;
            g.triangular_solve(a, x[1], upper)
        });
    }
    check("solve", 1e-5, &[&[2, 4, 4], &[2, 4, 3]], solve);
    check("solveb", 1e-5, &[&[4, 4], &[3, 4, 2]], solve);
    check("solvev", 1e-5, &[&[4, 4], &[4]], solve);
    check("solvevb", 1e-5, &[&[3, 4, 4], &[3, 4]], solve);
    check("inv", 1e-5, &[&[3, 3]], &|g, x| {
        let a = dominant(g, x[0], 3.0)?;
        g.inv(a)
    });
    check("det", 1e-5, &[&[3, 5, 5]], &|g, x| {
        let a = dominant(g, x[0], 1.5)?;
        g.det(a)
    });
    check("slogdet", 1e-5, &[&[3, 4, 4]], &|g, x| {
        let a = dominant(g, x[0], 1.5)?;
        Ok(g.slogdet(a)?.1)
    });
}

/// `x` and `k (i + 1)` on the diagonal, from the first.
fn spread(g: &mut Engine, x: Lazy, k: f32, from: f32, step: f32) -> Result<Lazy> {
    let s = g.shape(x)?;
    let (m, n) = (s[s.rank() - 2], s[s.rank() - 1]);
    let mut d = vec![0.0; m * n];
    for i in 0..m.min(n) {
        d[i * n + i] = k * (from + step * i as f32);
    }
    let d = g.data(&d, &[m, n])?;
    g.add(x, d)
}

#[test]
fn factorizations_match_pytorch() {
    let qr: Fun<'_> = &|g, x| {
        let a = spread(g, x[0], 3.0, 1.0, 0.0)?;
        let (q, r) = g.qr(a)?;
        let (q2, r2) = (square(g, q)?, square(g, r)?);
        let d = g.triangle(r, false, false)?;
        let y = g.matmul(q, d)?;
        flat(g, &[q2, r2, y])
    };
    check("qr", 2e-5, &[&[2, 5, 3]], qr);
    check("qrsq", 2e-5, &[&[4, 4]], qr);
    check("qrwide", 2e-5, &[&[2, 3, 5]], qr);
    let svd: Fun<'_> = &|g, x| {
        let a = spread(g, x[0], 3.0, 1.0, 1.0)?;
        let (u, s, v) = g.svd(a)?;
        let (u2, v2) = (square(g, u)?, square(g, v)?);
        let l = g.ln(s)?;
        let y = g.mul(u, l)?;
        let y = g.matmul(y, v)?;
        flat(g, &[u2, s, v2, y])
    };
    check("svd", 2e-5, &[&[5, 3]], svd);
    check("svdsq", 2e-5, &[&[4, 4]], svd);
    check("svdwide", 2e-5, &[&[3, 5]], svd);
    check("eigh", 2e-5, &[&[2, 4, 4]], &|g, x| {
        let t = g.transpose(x[0])?;
        let a = g.add(x[0], t)?;
        let a = spread(g, a, 3.0, 0.0, 1.0)?;
        let (w, v) = g.eigh(a)?;
        let v2 = square(g, v)?;
        let e = g.exp(w)?;
        let e = g.reshape(e, &[2, 1, 4])?;
        let y = g.mul(v, e)?;
        let t = g.transpose(v)?;
        let y = g.matmul(y, t)?;
        flat(g, &[w, v2, y])
    });
}

#[test]
fn special_functions_match_pytorch() {
    check("log1p", 1e-6, &[&[9]], &|g, x| g.log1p(x[0]));
    check("expm1", 1e-6, &[&[9]], &|g, x| g.expm1(x[0]));
    check("erf", 1e-6, &[&[9]], &|g, x| g.erf(x[0]));
    check("erfinv", 2e-6, &[&[9]], &|g, x| g.erf_inv(x[0]));
    check("lgamma", 3e-6, &[&[9]], &|g, x| {
        let x = g.add_scalar(x[0], 0.99)?;
        g.lgamma(x)
    });
}

#[test]
fn attention_matches_pytorch() {
    let how = |causal, scale| Attention {
        causal,
        scale,
        ..Attention::default()
    };
    let run = |name: &str, shapes: &[&[usize]], how: Attention| {
        check(name, 3e-6, shapes, &|g, x| {
            g.attention(x[0], x[1], x[2], how)
        });
    };
    run(
        "att",
        &[&[2, 3, 5, 4], &[2, 3, 7, 4], &[2, 3, 7, 6]],
        how(None, None),
    );
    run(
        "attcausal",
        &[&[2, 6, 4], &[2, 6, 4], &[2, 6, 3]],
        how(Some(0), None),
    );
    run(
        "attgroup",
        &[&[4, 5, 4], &[2, 7, 4], &[2, 7, 3]],
        how(Some(2), Some(0.75)),
    );
    run("attneg", &[&[5, 4], &[7, 4], &[7, 2]], how(Some(-2), None));
    let shapes: [&[usize]; 3] = [&[2, 3, 5, 4], &[1, 3, 7, 4], &[2, 3, 7, 2]];
    check("attmask", 3e-6, &shapes, &|g, x| {
        let m: Vec<f32> = weights(35)
            .iter()
            .map(|&w| if w == 0.875 { f32::NEG_INFINITY } else { w })
            .collect();
        let mask = Some(g.data(&m, &[5, 7])?);
        let how = Attention {
            mask,
            ..Attention::default()
        };
        g.attention(x[0], x[1], x[2], how)
    });
}

/// Runs `f` on a tensor with `v`, and reads its results.
fn run(
    v: &[f32],
    s: &[usize],
    f: impl Fn(&mut Engine, Lazy) -> Result<Vec<Lazy>>,
) -> Vec<Vec<f32>> {
    let mut g = Engine::new();
    let x = g.data(v, s).unwrap();
    let y = f(&mut g, x).unwrap();
    g.realize(&y).unwrap();
    y.iter().map(|&t| read(&g, t)).collect()
}

/// The elements of a tensor of either type.
fn read(g: &Engine, t: Lazy) -> Vec<f32> {
    if let Ok(v) = g.read(t) {
        return v.to_vec();
    }
    ints(g, t).into_iter().map(|v| v as f32).collect()
}

fn ints(g: &Engine, t: Lazy) -> Vec<i32> {
    let mut v = vec![0; g.shape(t).unwrap().numel()];
    g.read_i32(t, &mut v).unwrap();
    v
}

/// Pseudorandom elements of which some are equal.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_769) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x % 100_003) as f32 - 50_000.0) / 8192.0
        })
        .collect()
}

#[test]
fn scans_of_every_shape_follow_their_definitions() {
    let shapes: [&[usize]; 9] = [
        &[150_001],
        &[70_000, 3],
        &[3, 70_001],
        &[13, 40_000],
        &[40_000, 13],
        &[33, 65, 41],
        &[1, 7],
        &[7, 1],
        &[600, 700],
    ];
    for s in shapes {
        let v = noise(s.iter().product(), s[0] as u32);
        for axis in 0..s.len() {
            let got = run(&v, s, |g, x| {
                let (m, at) = g.cummax(x, axis)?;
                Ok(vec![g.cumsum(x, axis)?, m, at, g.logcumsumexp(x, axis)?])
            });
            let (n, step) = (s[axis], s[axis + 1..].iter().product::<usize>());
            for first in 0..v.len() / n {
                let first = first / step * step * n + first % step;
                let (mut sum, mut top, mut place) = (0.0f64, f32::NEG_INFINITY, 0);
                let (mut m, mut e) = (f64::NEG_INFINITY, 0.0f64);
                for i in 0..n {
                    let p = first + i * step;
                    let x = f64::from(v[p]);
                    sum += x;
                    if v[p] >= top {
                        (top, place) = (v[p], i);
                    }
                    if x > m {
                        e = e * (m - x).exp() + 1.0;
                        m = x;
                    } else {
                        e += (x - m).exp();
                    }
                    let off = (got[0][p] - sum as f32).abs();
                    assert!(off <= sum.abs() as f32 * 1e-7 + 1e-7, "{s:?} {axis} {p}");
                    assert_eq!((got[1][p], got[2][p]), (top, place as f32), "{s:?} {axis}");
                    let l = m + e.ln();
                    let off = (f64::from(got[3][p]) - l).abs();
                    assert!(off <= l.abs() * 1.2e-7 + 1e-7, "{s:?} {axis} {p}: {off}");
                }
            }
        }
    }
}

#[test]
fn scans_and_sorts_of_special_values() {
    const INF: f32 = f32::INFINITY;
    let v = [-INF, 1.0, f32::NAN, 2.0, INF, -0.0, 0.0, -1.0];
    let got = run(&v, &[8], |g, x| {
        let (m, at) = g.cummax(x, 0)?;
        let up = g.argsort(x, 0, false)?;
        let down = g.argsort(x, 0, true)?;
        let head = g.shrink(x, &[0], &[2])?;
        let l = g.logcumsumexp(head, 0)?;
        let none = g.full(-INF, &[3])?;
        let none = g.logcumsumexp(none, 0)?;
        let k = g.topk(x, 0, 0, true)?.0;
        Ok(vec![m, at, up, down, l, none, k])
    });
    assert_eq!(got[0][..2], [-INF, 1.0]);
    assert!(got[0][2..].iter().all(|v| v.is_nan()));
    assert_eq!(got[1][..3], [0.0, 1.0, 2.0]);
    assert_eq!(got[2], [0.0, 7.0, 5.0, 6.0, 1.0, 3.0, 4.0, 2.0]);
    assert_eq!(got[3], [2.0, 4.0, 3.0, 1.0, 5.0, 6.0, 7.0, 0.0]);
    assert_eq!(got[4], [-INF, 1.0]);
    assert_eq!(got[5], [-INF; 3]);
    assert!(got[6].is_empty());

    let mut g = Engine::new();
    let x = g
        .data_i32(&[i32::MAX, 1, i32::MIN, 5, 16_777_217, 16_777_216], &[6])
        .unwrap();
    let s = g.cumsum(x, 0).unwrap();
    let (m, at) = g.cummax(x, 0).unwrap();
    let (v, i) = g.sort(x, 0, false).unwrap();
    g.realize(&[s, m, at, v, i]).unwrap();
    assert_eq!(ints(&g, s)[..3], [i32::MAX, i32::MIN, 0]);
    assert_eq!(ints(&g, m), [i32::MAX; 6]);
    assert_eq!(ints(&g, at), [0; 6]);
    assert_eq!(
        ints(&g, v),
        [i32::MIN, 1, 5, 16_777_216, 16_777_217, i32::MAX]
    );
    assert_eq!(ints(&g, i), [2, 1, 3, 5, 4, 0]);
    // Of a scalar and of nothing.
    let x = g.scalar(3.0).unwrap();
    assert!(g.cumsum(x, 0).is_err());
    let e = g.data(&[], &[0, 4]).unwrap();
    let c = g.cumsum(e, 0).unwrap();
    let o = g.argsort(e, 1, false).unwrap();
    g.realize(&[c, o]).unwrap();
}

#[test]
fn sorts_of_every_size_are_stable() {
    let shapes: [([usize; 2], usize); 8] = [
        ([1, 200_003], 1),
        ([1, 200_003], 40_000),
        ([1, 200_003], 150_000),
        ([300, 700], 10),
        ([300, 700], 700),
        ([7, 33_000], 5),
        ([2, 33], 33),
        ([5000, 3], 2),
    ];
    for (s, k) in shapes {
        let v = noise(s[0] * s[1], 3);
        for down in [false, true] {
            let got = run(&v, &s, |g, x| {
                let (v, i) = g.topk(x, k, 1, down)?;
                Ok(vec![v, i])
            });
            for (r, row) in v.chunks(s[1]).enumerate() {
                let mut at: Vec<usize> = (0..s[1]).collect();
                at.sort_by(|&a, &b| {
                    let o = row[a].total_cmp(&row[b]);
                    if down {
                        o.reverse()
                    } else {
                        o
                    }
                });
                for (j, &i) in at[..k].iter().enumerate() {
                    assert_eq!(got[1][r * k + j], i as f32, "{s:?} {k} {down}");
                    assert_eq!(got[0][r * k + j], row[i]);
                }
            }
        }
    }
}

#[test]
fn large_patterns_add_rows() {
    let (rows, cols, width) = (5000, 3000, 24);
    let r = noise(120_000, 1);
    let e: Vec<(u32, u32)> = r
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            let at = |v: f32, n: usize| ((v + 6.2) * 8192.0) as usize % n;
            (at(p[0], rows - 1) as u32, at(p[1], cols) as u32)
        })
        .collect();
    let x: Vec<f32> = noise(cols * width, 2)
        .iter()
        .map(|v| (v * 8192.0) / 64.0)
        .collect();
    let got = run(&x, &[cols, width], |g, x| {
        let p = g.pattern(rows, cols, &e)?;
        assert_eq!((p.shape(), p.entries()), ((rows, cols), e.len()));
        Ok(vec![g.pattern_sum(&p, x)?, g.pattern_max(&p, x)?])
    });
    let mut sum = vec![0.0f64; rows * width];
    let mut top = vec![f32::NEG_INFINITY; rows * width];
    for &(i, j) in &e {
        for c in 0..width {
            let v = x[j as usize * width + c];
            sum[i as usize * width + c] += f64::from(v);
            let t = &mut top[i as usize * width + c];
            *t = t.max(v);
        }
    }
    for i in 0..rows * width {
        assert!((f64::from(got[0][i]) - sum[i]).abs() < 0.01, "{i}");
        let t = if top[i] == f32::NEG_INFINITY {
            0.0
        } else {
            top[i]
        };
        assert_eq!(got[1][i], t);
    }
}

#[test]
fn large_factorizations_reconstruct() {
    let n = 130;
    let v = noise(n * n, 4);
    let got = run(&v, &[n, n], |g, a| {
        let t = g.transpose(a)?;
        let s = g.matmul(a, t)?;
        let e = g.eye(n)?;
        let s = g.add(s, e)?;
        let l = g.cholesky(s)?;
        let lt = g.transpose(l)?;
        let chol = g.matmul(l, lt)?;
        let (q, r) = g.qr(a)?;
        let qr = g.matmul(q, r)?;
        let (u, d, vt) = g.svd(a)?;
        let ud = g.mul(u, d)?;
        let svd = g.matmul(ud, vt)?;
        let (w, z) = g.eigh(s)?;
        let zw = g.mul(z, w)?;
        let zt = g.transpose(z)?;
        let eig = g.matmul(zw, zt)?;
        let i = g.inv(s)?;
        let one = g.matmul(i, s)?;
        Ok(vec![s, chol, eig, a, qr, svd, e, one])
    });
    for (what, tol, a, b) in [
        ("cholesky", 1e-5, 0, 1),
        ("eigh", 1e-5, 0, 2),
        ("qr", 1e-5, 3, 4),
        ("svd", 1e-5, 3, 5),
        ("inv", 3e-2, 6, 7),
    ] {
        let size = got[a].iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (x, y) in got[a].iter().zip(&got[b]) {
            assert!((x - y).abs() <= tol * size, "{what}: {x} {y}");
        }
    }
}

#[test]
fn long_transforms_return() {
    for n in [1, 2, 1000, 1009, 65_536, 100_000] {
        let v = noise(3 * n, 5);
        let got = run(&v, &[3, n], |g, x| {
            let f = g.rfft(x, 1)?;
            Ok(vec![g.irfft(f, 1, n)?])
        });
        for (a, b) in got[0].iter().zip(&v) {
            assert!((a - b).abs() < 2e-6, "{n}: {a} {b}");
        }
    }
}

/// Attention over tiles, against products and a softmax, with gradients.
#[test]
fn large_attention_is_a_softmax_of_products() {
    for (shape, causal) in [
        ([1, 1, 300, 16], None),
        ([2, 3, 270, 8], Some(0)),
        ([1, 2, 5, 32], Some(40)),
        ([1, 2, 150, 8], Some(-20)),
    ] {
        let [b, h, q, d] = shape;
        let k = 333;
        let mut g = Engine::new();
        let x = [
            g.randn(1, &[b, h, q, d]).unwrap(),
            g.randn(2, &[b, h, k, d]).unwrap(),
            g.randn(3, &[b, h, k, 12]).unwrap(),
        ];
        let how = Attention {
            causal,
            ..Attention::default()
        };
        let y = g.attention(x[0], x[1], x[2], how).unwrap();
        let hide: Vec<f32> = (0..q * k)
            .map(|p| {
                let seen = causal.is_none_or(|c| {
                    (p % k).cast_signed() as i64 <= (p / k).cast_signed() as i64 + c
                });
                if seen {
                    0.0
                } else {
                    -1e9
                }
            })
            .collect();
        let m = g.data(&hide, &[q, k]).unwrap();
        let t = g.transpose(x[1]).unwrap();
        let s = g.matmul(x[0], t).unwrap();
        let s = g.mul_scalar(s, 1.0 / (d as f32).sqrt()).unwrap();
        let s = g.add(s, m).unwrap();
        let p = g.softmax(s, 3).unwrap();
        // Rows that see nothing are zero.
        let some: Vec<f32> = (0..q)
            .map(|i| {
                f32::from(u8::from(
                    causal.is_none_or(|c| i.cast_signed() as i64 + c >= 0),
                ))
            })
            .collect();
        let some = g.data(&some, &[q, 1]).unwrap();
        let p = g.mul(p, some).unwrap();
        let z = g.matmul(p, x[2]).unwrap();
        let w = g.randn(4, &[b, h, q, 12]).unwrap();
        let mut outs = vec![(y, z)];
        let mut grads = Vec::new();
        for t in [y, z] {
            let l = g.mul(t, w).unwrap();
            let l = g.sum(l, &[]).unwrap();
            grads.push(g.grad(l, &x).unwrap());
        }
        outs.extend(grads[0].iter().copied().zip(grads[1].iter().copied()));
        let all: Vec<Lazy> = outs.iter().flat_map(|p| [p.0, p.1]).collect();
        g.realize(&all).unwrap();
        for (i, (a, b)) in outs.into_iter().enumerate() {
            let (a, b) = (g.read(a).unwrap(), g.read(b).unwrap());
            let size = b.iter().fold(0.1f32, |m, v| m.max(v.abs()));
            for (a, b) in a.iter().zip(b) {
                assert!(
                    (a - b).abs() <= 3e-6 * size,
                    "{shape:?}, output {i}: {a} {b}"
                );
            }
        }
    }
}

#[test]
fn an_integer_mask_hides_and_a_blind_query_gets_zeros() {
    let mut g = Engine::new();
    let q = g.randn(1, &[1, 2, 4]).unwrap();
    let k = g.randn(2, &[1, 3, 4]).unwrap();
    let i = g.data_i32(&[1, 1, 0, 0, 0, 0], &[2, 3]).unwrap();
    const INF: f32 = f32::NEG_INFINITY;
    let f = g.data(&[0.0, 0.0, INF, INF, INF, INF], &[2, 3]).unwrap();
    let ys = [i, f].map(|m| {
        let how = Attention {
            mask: Some(m),
            ..Attention::default()
        };
        g.attention(q, k, k, how).unwrap()
    });
    let l = g.sum(ys[0], &[]).unwrap();
    let d = g.grad(l, &[q, k]).unwrap();
    g.realize(&[ys[0], ys[1], d[0], d[1]]).unwrap();
    assert_eq!(g.read(ys[0]).unwrap(), g.read(ys[1]).unwrap());
    assert_eq!(g.read(ys[0]).unwrap()[4..], [0.0; 4]);
    assert_eq!(g.read(d[0]).unwrap()[4..], [0.0; 4]);
    assert_eq!(g.read(d[1]).unwrap()[8..], [0.0; 4]);
    assert!(g.read(d[1]).unwrap().iter().all(|v| v.is_finite()));
}

fn hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h: u64, v| {
        let w = if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
        (h ^ u64::from(w)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn samplers_equal_mimirs() {
    let n = 40_000;
    let mut g = Engine::new();
    let a: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.125 + 0.05).collect();
    let r: Vec<f32> = (0..n).map(|i| (i % 211) as f32 * 0.5).collect();
    let (a, r) = (g.data(&a, &[n]).unwrap(), g.data(&r, &[n]).unwrap());
    let y = g.rand_gamma(5, a).unwrap();
    let p = g.rand_poisson(6, r).unwrap();
    let bad = g.data(&[0.0, -1.0, f32::NAN], &[3]).unwrap();
    let bad = g.rand_gamma(5, bad).unwrap();
    g.realize(&[y, p, bad]).unwrap();
    assert_eq!(hash(g.read(y).unwrap()), 0xe4c2_4381_5d9b_02fa);
    assert_eq!(hash(g.read(p).unwrap()), 0x04ff_7cec_b163_3825);
    assert!(g.read(bad).unwrap().iter().all(|v| v.is_nan()));

    // The mean of ∂z/∂α is 1.
    let n = 1 << 16;
    let a = g.data(&[0.4, 3.0], &[2, 1]).unwrap();
    let e = g.expand(a, &[2, n]).unwrap();
    let z = g.rand_gamma(5, e).unwrap();
    let m = g.mean(z, &[1]).unwrap();
    let l = g.sum(m, &[]).unwrap();
    let d = g.grad(l, &[a]).unwrap()[0];
    g.realize(&[m, d]).unwrap();
    for (i, a) in [0.4f32, 3.0].iter().enumerate() {
        let n = n as f32;
        assert!((g.read(m).unwrap()[i] - a).abs() < 5.0 * (a / n).sqrt());
        assert!((g.read(d).unwrap()[i] - 1.0).abs() < 5.0 / (a * n).sqrt() + 1e-3);
    }
}

#[test]
fn special_functions_at_their_edges() {
    const INF: f32 = f32::INFINITY;
    let v = [-INF, -2.0, -1.0, -0.0, 0.0, 1.0, INF, f32::NAN, 1e-30, 40.0];
    let got = run(&v, &[10], |g, x| {
        Ok(vec![
            g.log1p(x)?,
            g.expm1(x)?,
            g.erf(x)?,
            g.erf_inv(x)?,
            g.lgamma(x)?,
            g.digamma(x)?,
        ])
    });
    let nan = f32::NAN;
    let want = [
        [
            nan,
            nan,
            -INF,
            0.0,
            0.0,
            std::f32::consts::LN_2,
            INF,
            nan,
            1e-30,
            3.713_572,
        ],
        [
            -1.0,
            -0.864_664_7,
            -0.632_120_55,
            0.0,
            0.0,
            1.718_281_8,
            INF,
            nan,
            1e-30,
            2.353_852_7e17,
        ],
        [
            -1.0,
            -0.995_322_3,
            -0.842_700_8,
            0.0,
            0.0,
            0.842_700_8,
            1.0,
            nan,
            1.128_379_2e-30,
            1.0,
        ],
        [nan, nan, -INF, 0.0, 0.0, INF, nan, nan, 8.862_269e-31, nan],
        [
            INF, INF, INF, INF, INF, 0.0, INF, nan, 69.077_55, 106.631_76,
        ],
        [
            nan,
            nan,
            nan,
            INF,
            -INF,
            -std::f32::consts::EULER_GAMMA,
            INF,
            nan,
            -1e30,
            3.676_327_4,
        ],
    ];
    for (f, (a, b)) in got.iter().zip(&want).enumerate() {
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            let same = a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= 2e-7 * b.abs();
            assert!(same, "function {f} of {}: {a}, not {b}", v[i]);
        }
    }
}

#[test]
fn malformed_input_is_refused() {
    let mut g = Engine::new();
    let a = g.randn(1, &[3, 4]).unwrap();
    let i = g.data_i32(&[1, 2, 3, 4], &[2, 2]).unwrap();
    let sq = g.randn(1, &[4, 4]).unwrap();
    assert!(g.cumsum(a, 2).is_err() && g.sort(a, 2, false).is_err());
    assert!(g.logcumsumexp(i, 0).is_err() && g.topk(a, 5, 1, true).is_err());
    assert!(matches!(g.cholesky(a), Err(StatError::NotSquare { .. })));
    assert!(g.det(a).is_err() && g.eigh(a).is_err() && g.inv(i).is_err());
    assert!(g.solve(sq, a).is_err() && g.triangular_solve(a, a, true).is_err());
    assert!(g.fft(a, 0).is_err() && g.irfft(a, 1, 4).is_err());
    assert!(g.rand_gamma(1, i).is_err() && g.lgamma(i).is_err());
    assert!(g.pattern(2, 2, &[(2, 0)]).is_err());
    let p = g.pattern(2, 2, &[(1, 0)]).unwrap();
    assert!(g.pattern_sum(&p, a).is_err());
    assert!(g.attention(a, sq, a, Attention::default()).is_err());
    let e = g.data(&[], &[0, 0]).unwrap();
    assert_eq!(g.det(e).unwrap_err(), StatError::EmptyInput);

    // Found when the matrix is known.
    let z = g.full(0.0, &[4, 4]).unwrap();
    let c = g.cholesky(z).unwrap();
    assert_eq!(g.realize(&[c]), Err(StatError::NotPositiveDefinite));
    for t in [
        g.solve(z, sq).unwrap(),
        g.triangular_solve(z, sq, false).unwrap(),
    ] {
        assert_eq!(g.realize(&[t]), Err(StatError::SingularMatrix));
    }
    let nan = g.full(f32::NAN, &[4, 4]).unwrap();
    let ts = [
        g.cholesky(nan).unwrap(),
        g.svd(nan).unwrap().1,
        g.eigh(nan).unwrap().0,
        g.qr(nan).unwrap().1,
        g.solve(nan, sq).unwrap(),
    ];
    for t in ts {
        // An error or NaN, but no hang and no invented number.
        if g.realize(&[t]).is_ok() {
            assert!(g.read(t).unwrap().iter().any(|v| v.is_nan()));
        }
    }
    let (s, l) = g.slogdet(z).unwrap();
    let d = g.det(z).unwrap();
    g.realize(&[s, l, d]).unwrap();
    assert_eq!(g.read(s).unwrap(), [0.0]);
    assert_eq!(g.read(l).unwrap(), [f32::NEG_INFINITY]);
    assert_eq!(g.read(d).unwrap(), [0.0]);
}
