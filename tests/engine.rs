//! The lazy engine against mimir, against itself without fusion, and at
//! its edges.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use ferrostat::engine::{DType, Engine, Lazy};
use ferrostat::Result;

fn hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        let w = if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
        (h ^ u64::from(w)).wrapping_mul(0x100_0000_01b3)
    })
}

type Fun = fn(&mut Engine, Lazy) -> Result<Lazy>;

const FUNS: [(&str, Fun); 15] = [
    ("exp", |g, x| g.exp(x)),
    ("cos", |g, x| g.cos(x)),
    ("abs", |g, x| g.abs(x)),
    ("sigmoid", |g, x| g.sigmoid(x)),
    ("tanh", |g, x| g.tanh(x)),
    ("gelu", |g, x| g.gelu(x)),
    ("silu", |g, x| g.silu(x)),
    ("relu", |g, x| g.relu(x)),
    ("ln", |g, x| {
        let s = g.mul(x, x)?;
        g.ln(s)
    }),
    ("sqrt", |g, x| {
        let s = g.mul(x, x)?;
        g.sqrt(s)
    }),
    ("softmax", |g, x| g.softmax(x, 1)),
    ("log_softmax", |g, x| g.log_softmax(x, 0)),
    ("max", |g, x| g.max(x, &[1])),
    ("mean", |g, x| g.mean(x, &[0])),
    ("fmod", |g, x| {
        let m = g.scalar(0.3)?;
        g.fmod(x, m)
    }),
];

/// Runs `f` on mimir's test input; returns its value and the gradient of
/// its product with fixed weights.
fn both(f: Fun) -> (Vec<f32>, Vec<f32>) {
    let mut g = Engine::new();
    let x = g.randn(7, &[33, 65]).unwrap();
    let y = f(&mut g, x).unwrap();
    let s = g.shape(y).unwrap();
    let w = g.randn(8, s.as_slice()).unwrap();
    let l = g.mul(y, w).unwrap();
    let l = g.sum(l, &[]).unwrap();
    let d = g.grad(l, &[x]).unwrap()[0];
    g.realize(&[y, d]).unwrap();
    (g.read(y).unwrap().to_vec(), g.read(d).unwrap().to_vec())
}

#[test]
fn values_and_gradients_have_the_bits_of_mimirs() {
    let mut wrong = Vec::new();
    for (name, f) in FUNS {
        let (y, d) = both(f);
        for (what, v) in [(name.to_owned(), y), (format!("d{name}"), d)] {
            let want = GOLD.iter().find(|g| g.0 == what).unwrap().1;
            if hash(&v) != want {
                wrong.push(what);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A product rounds once per multiply and add where the CPU can, so its last
/// bits differ from mimir's portable kernel's; it is held to the definition.
#[test]
fn a_product_and_its_gradient_match_the_definition() {
    let f: Fun = |g, x| {
        let t = g.transpose(x)?;
        g.matmul(x, t)
    };
    let (y, d) = both(f);
    let mut g = Engine::new();
    let (x, w) = (
        g.randn(7, &[33, 65]).unwrap(),
        g.randn(8, &[33, 33]).unwrap(),
    );
    g.realize(&[x, w]).unwrap();
    let (x, w) = (g.read(x).unwrap(), g.read(w).unwrap());
    let at = |v: &[f32], n: usize, i: usize, j: usize| f64::from(v[i * n + j]);
    for i in 0..33 {
        for j in 0..33 {
            // Relative to the terms, whose sums round more on CPUs without
            // vectors.
            let terms = (0..65).map(|k| at(x, 65, i, k) * at(x, 65, j, k));
            let (s, all) = terms.fold((0.0, 0.0), |(s, t), v| (s + v, t + v.abs()));
            let off = (at(&y, 33, i, j) - s).abs();
            assert!(off < 5e-7 * all, "{i},{j}: {off} of {all}");
        }
        // d Σ w ∘ x·xᵀ = (w + wᵀ)·x
        for k in 0..65 {
            let s: f64 = (0..33)
                .map(|j| (at(w, 33, i, j) + at(w, 33, j, i)) * at(x, 65, j, k))
                .sum();
            assert!((at(&d, 65, i, k) - s).abs() < 2e-5, "d{i},{k}");
        }
    }
}

/// The MLP of the benchmarks: its parameters and AdamW's state.
struct Mlp {
    p: Vec<Lazy>,
    m: Vec<Lazy>,
    v: Vec<Lazy>,
}

impl Mlp {
    fn new(g: &mut Engine, sizes: [usize; 3]) -> Self {
        let [a, b, c] = sizes;
        let shapes: [&[usize]; 4] = [&[b, a], &[b], &[c, b], &[c]];
        let (mut p, mut m, mut v) = (vec![], vec![], vec![]);
        for (i, s) in shapes.into_iter().enumerate() {
            let r = g.randn(10 + i as u64, s).unwrap();
            let r = g.mul_scalar(r, 0.1).unwrap();
            g.realize(&[r]).unwrap();
            p.push(r);
            let zeros = vec![0.0; s.iter().product()];
            m.push(g.data(&zeros, s).unwrap());
            v.push(g.data(&zeros, s).unwrap());
        }
        Self { p, m, v }
    }

    fn loss(&self, g: &mut Engine, x: Lazy, y: Lazy) -> Result<Lazy> {
        let w = g.transpose(self.p[0])?;
        let h = g.matmul(x, w)?;
        let h = g.add(h, self.p[1])?;
        let h = g.relu(h)?;
        let w = g.transpose(self.p[2])?;
        let o = g.matmul(h, w)?;
        let o = g.add(o, self.p[3])?;
        g.cross_entropy(o, y)
    }

    /// mimir's AdamW, with its constants rounded as it rounds them.
    fn adamw(&self, g: &mut Engine, grads: &[Lazy], step: i32, lr: f64) -> Result<()> {
        let (b1, b2) = (0.9f64, 0.999f64);
        let (c1, c2) = (1.0 - b1.powi(step), 1.0 - b2.powi(step));
        for (i, &d) in grads.iter().enumerate() {
            let p = g.mul_scalar(self.p[i], (1.0 - lr * 0.01) as f32)?;
            let m = g.mul_scalar(self.m[i], b1 as f32)?;
            let dm = g.mul_scalar(d, (1.0 - b1) as f32)?;
            let m = g.add(m, dm)?;
            let v = g.mul_scalar(self.v[i], b2 as f32)?;
            let d2 = g.mul(d, d)?;
            let d2 = g.mul_scalar(d2, (1.0 - b2) as f32)?;
            let v = g.add(v, d2)?;
            let r = g.sqrt(v)?;
            let r = g.mul_scalar(r, (1.0 / c2.sqrt()) as f32)?;
            let r = g.add_scalar(r, 1e-8)?;
            let u = g.div(m, r)?;
            let u = g.mul_scalar(u, (lr / c1) as f32)?;
            let p = g.sub(p, u)?;
            g.assign(self.p[i], p)?;
            g.assign(self.m[i], m)?;
            g.assign(self.v[i], v)?;
        }
        Ok(())
    }
}

#[test]
fn an_mlp_trains_as_mimirs_does() {
    let mut g = Engine::new();
    let net = Mlp::new(&mut g, [20, 32, 5]);
    let x = g.randn(1, &[64, 20]).unwrap();
    let y: Vec<i32> = (0..64).map(|i| i * 7 % 5).collect();
    let y = g.data_i32(&y, &[64]).unwrap();
    g.realize(&[x]).unwrap();
    let want = [
        1.628_247_1,
        1.294_238_3,
        0.925_440_43,
        0.592_153_85,
        0.339_274_94,
        0.174_670_28,
        0.086_017_55,
        0.043_673_385,
    ];
    let (mut k, mut d) = (0, Vec::new());
    let made = g.plans_made();
    for i in 0..50 {
        let at = g.mark();
        let l = net.loss(&mut g, x, y).unwrap();
        g.grad_into(l, &net.p, &mut d).unwrap();
        net.adamw(&mut g, &d, i + 1, 1e-2).unwrap();
        g.realize(&[l]).unwrap();
        if i % 7 == 0 {
            let l = g.read(l).unwrap()[0];
            assert!(
                (l - want[k]).abs() < 2e-6,
                "step {i}: {l} against {}",
                want[k]
            );
            k += 1;
        }
        g.release(at).unwrap();
    }
    assert_eq!(g.plans_made() - made, 1, "a repeated step replays its plan");
}

/// A generator for the fuzz test.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// Builds a random graph. With `eager`, every node is computed on its own
/// as soon as it is made, so nothing fuses and nothing is planned.
fn random_graph(g: &mut Engine, seed: u64, eager: bool) -> Vec<Lazy> {
    let mut r = Rng(seed);
    let mut ts: Vec<Lazy> = Vec::new();
    for i in 0..3u64 {
        let s = [[4, 6, 5], [1, 6, 5], [4, 6, 1]][i as usize];
        ts.push(g.randn(seed * 16 + i, &s).unwrap());
    }
    ts.push(g.scalar(0.75).unwrap());
    for _ in 0..40 {
        let a = ts[r.below(ts.len())];
        let b = ts[r.below(ts.len())];
        let s = g.shape(a).unwrap();
        let n = s.rank();
        let axis = r.below(n.max(1));
        let t = match r.below(19) {
            0 => g.neg(a),
            1 => g.add(a, b),
            2 => g.mul(a, b),
            3 => g.maximum(a, b),
            4 => g.tanh(a),
            5 => g.less(a, b),
            6 if n > 1 => g.transpose(a),
            7 if n > 0 => g.flip(a, &[axis]),
            8 if n > 0 && s[axis] > 1 => {
                let (mut c, mut d) = (vec![0; n], s.as_slice().to_vec());
                c[axis] = 1;
                d[axis] -= 1;
                g.shrink(a, &c, &d)
            }
            9 if n > 0 && s.numel() < 5000 => {
                let (mut c, mut d) = (vec![0; n], s.as_slice().to_vec());
                c[axis] = 1;
                d[axis] += 2;
                g.pad(a, &c, &d, 0.5)
            }
            10 if n > 1 => g.sum(a, &[axis]),
            11 if n > 1 => g.max(a, &[axis]),
            12 if n > 0 && s.numel() < 5000 => g.cat(&[a, a], axis),
            13 => g.reshape(a, &[s.numel()]),
            14 if n == 1 && s[0].is_multiple_of(2) => g.reshape(a, &[2, s[0] / 2]),
            15 => {
                let z = g.scalar(0.0).unwrap();
                let c = g.less(z, a).unwrap();
                g.select(c, a, b)
            }
            16 if n > 1 => {
                // Of zeros and ones, whose sums are exact: the order a
                // product adds in may depend on how its operands lie.
                let z = g.scalar(0.0).unwrap();
                let c = g.less(z, a).unwrap();
                let u = g.transpose(c).unwrap();
                g.matmul(c, u)
            }
            17 if n > 1 => g.softmax(a, axis),
            _ => g.sigmoid(a),
        };
        // Shapes that do not broadcast are refused; go on without them.
        if let Ok(t) = t {
            if g.shape(t).unwrap().numel() <= 20_000 {
                if eager {
                    g.realize(&[t]).unwrap();
                }
                ts.push(t);
            }
        }
    }
    ts
}

#[test]
fn fusing_and_reusing_memory_change_no_bit() {
    for seed in 0..400 {
        let (mut lazy, mut eager) = (Engine::new(), Engine::new());
        let (a, b) = (
            random_graph(&mut lazy, seed, false),
            random_graph(&mut eager, seed, true),
        );
        // Some of the values, so that others stay inside programs.
        let pick: Vec<usize> = (0..a.len())
            .filter(|i| (i * 7 + seed as usize).is_multiple_of(5) || *i == a.len() - 1)
            .collect();
        let t: Vec<Lazy> = pick.iter().map(|&i| a[i]).collect();
        let e: Vec<Lazy> = pick.iter().map(|&i| b[i]).collect();
        lazy.realize(&t).unwrap();
        eager.realize(&e).unwrap();
        for (k, (&t, &e)) in t.iter().zip(&e).enumerate() {
            let (x, y) = (lazy.read(t).unwrap(), eager.read(e).unwrap());
            assert_eq!(hash(x), hash(y), "seed {seed}, value {}", pick[k]);
        }
    }
}

#[test]
fn gradients_agree_with_differences() {
    // Fused gradients of random smooth graphs against central differences
    // in the direction of a fixed vector.
    let f = |g: &mut Engine, x: Lazy| -> Result<Lazy> {
        let a = g.shrink(x, &[1, 0], &[3, 6])?;
        let b = g.flip(a, &[0, 1])?;
        let c = g.cat(&[a, b, a], 0)?;
        let c = g.pad(c, &[0, 1], &[9, 8], 0.3)?;
        let t = g.permute(c, &[1, 0])?;
        let m = g.matmul(t, c)?;
        let s = g.reshape(m, &[4, 16])?;
        let s = g.softmax(s, 1)?;
        let idx = g.data_i32(&[3, 0, 3, 15, 7, 7, 1, 2], &[4, 2])?;
        let h = g.gather(s, 1, idx)?;
        let z = g.full(0.5, &[4, 3])?;
        let one = g.data_i32(&[2, 2, 1, 0, 0, 1, 2, 2], &[4, 2])?;
        let q = g.scatter_add(z, 1, one, h)?;
        let q = g.ln(q)?;
        let u = g.slice_scatter(c, a, &[2, 1])?;
        let u = g.sin(u)?;
        let (q, u) = (g.sum(q, &[])?, g.mean(u, &[])?);
        g.add(q, u)
    };
    let mut g = Engine::new();
    let x0: Vec<f32> = (0..24)
        .map(|i| ((i * 37 % 24) as f32 - 12.0) / 10.0)
        .collect();
    let dir: Vec<f32> = (0..24)
        .map(|i| ((i * 11 % 24) as f32 - 12.0) / 12.0)
        .collect();
    let x = g.data(&x0, &[4, 6]).unwrap();
    let l = f(&mut g, x).unwrap();
    let d = g.grad(l, &[x]).unwrap()[0];
    g.realize(&[d]).unwrap();
    let got: f64 = g
        .read(d)
        .unwrap()
        .iter()
        .zip(&dir)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let mut at = |e: f32| {
        let v: Vec<f32> = x0.iter().zip(&dir).map(|(x, d)| x + e * d).collect();
        let x = g.data(&v, &[4, 6]).unwrap();
        let l = f(&mut g, x).unwrap();
        g.realize(&[l]).unwrap();
        f64::from(g.read(l).unwrap()[0])
    };
    let e = 0.01;
    let want = (8.0 * (at(e) - at(-e)) - (at(2.0 * e) - at(-2.0 * e))) / (12.0 * f64::from(e));
    assert!(
        (got - want).abs() < 2e-3 * want.abs().max(1.0),
        "{got} against {want}"
    );
}

#[test]
fn a_second_derivative() {
    let mut g = Engine::new();
    let x = g.data(&[0.3, -1.2, 2.0], &[3]).unwrap();
    let x2 = g.mul(x, x).unwrap();
    let x3 = g.mul(x2, x).unwrap();
    let l = g.sum(x3, &[]).unwrap();
    let d = g.grad(l, &[x]).unwrap()[0];
    let s = g.sum(d, &[]).unwrap();
    let dd = g.grad(s, &[x]).unwrap()[0];
    g.realize(&[dd]).unwrap();
    for (a, b) in g.read(dd).unwrap().iter().zip([1.8f32, -7.2, 12.0]) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn assigns_see_the_old_values() {
    let mut g = Engine::new();
    let a = g.data(&[1.0, 2.0], &[2]).unwrap();
    let b = g.data(&[10.0, 20.0], &[2]).unwrap();
    // Exchange them, and read the sum of the old ones.
    let s = g.add(a, b).unwrap();
    g.assign(a, b).unwrap();
    g.assign(b, a).unwrap();
    g.realize(&[s]).unwrap();
    assert_eq!(g.read(a).unwrap(), [10.0, 20.0]);
    assert_eq!(g.read(b).unwrap(), [1.0, 2.0]);
    assert_eq!(g.read(s).unwrap(), [11.0, 22.0]);
    // Reversed in place would read what it wrote.
    let r = g.flip(a, &[0]).unwrap();
    let r = g.add(a, r).unwrap();
    let r2 = g.add_scalar(a, 1.0).unwrap();
    let late = g.mul(r2, a).unwrap();
    g.assign(a, r2).unwrap();
    g.assign(b, r).unwrap();
    g.realize(&[late]).unwrap();
    assert_eq!(g.read(a).unwrap(), [11.0, 21.0]);
    assert_eq!(g.read(b).unwrap(), [30.0, 30.0]);
    assert_eq!(g.read(late).unwrap(), [110.0, 420.0]);
}

#[test]
fn a_failed_run_changes_nothing() {
    let mut g = Engine::new();
    let a = g.data(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let next = g.mul_scalar(a, 2.0).unwrap();
    let idx = g.data_i32(&[0, 3], &[2]).unwrap();
    let bad = g.gather(next, 0, idx).unwrap();
    g.assign(a, next).unwrap();
    assert!(g.realize(&[bad]).is_err());
    assert_eq!(g.read(a).unwrap(), [1.0, 2.0, 3.0]);
    // Negative indices and integer division by zero.
    g.set_i32(idx, &[-1, 0]).unwrap();
    let bad = g.gather(a, 0, idx).unwrap();
    assert!(g.realize(&[bad]).is_err());
    let z = g.full_i32(0, &[]).unwrap();
    let bad = g.fmod(idx, z).unwrap();
    assert!(g.realize(&[bad]).is_err());
    // The engine still works.
    let ok = g.mul_scalar(a, 2.0).unwrap();
    g.realize(&[ok]).unwrap();
    assert_eq!(g.read(ok).unwrap(), [2.0, 4.0, 6.0]);
}

#[test]
fn stale_and_foreign_handles_are_refused() {
    let (mut g, mut h) = (Engine::new(), Engine::new());
    let a = g.data(&[1.0], &[1]).unwrap();
    let b = h.data(&[1.0], &[1]).unwrap();
    assert!(g.add(a, b).is_err());
    let m = g.mark();
    let t = g.neg(a).unwrap();
    g.release(m).unwrap();
    let u = g.exp2(a).unwrap();
    assert!(g.neg(t).is_err(), "the place is taken by another tensor");
    assert!(g.realize(&[t]).is_err());
    assert!(g.read(u).is_err(), "not realized");
    // A lazy value of memory that was written over since.
    let old = g.mark();
    g.set(a, &[5.0]).unwrap();
    assert!(g.realize(&[u]).is_err());
    let u = g.exp2(a).unwrap();
    g.realize(&[u]).unwrap();
    assert_eq!(g.read(u).unwrap(), [32.0]);
    g.release(m).unwrap();
    assert!(g.release(old).is_err());
    assert!(h.release(m).is_err());
}

#[test]
fn the_memory_limit_refuses_before_running() {
    let mut g = Engine::new();
    let a = g.data(&vec![1.0; 1000], &[1000]).unwrap();
    g.set_memory_limit(16_000);
    let r = g.reshape(a, &[1000, 1]).unwrap();
    let c = g.reshape(a, &[1, 1000]).unwrap();
    let big = g.add(r, c).unwrap();
    assert!(g.realize(&[big]).is_err());
    let s = g.sum(a, &[]).unwrap();
    g.realize(&[s]).unwrap();
    assert_eq!(g.read(s).unwrap(), [1000.0]);
    assert!(g.memory() <= 16_000);
}

#[test]
fn edges() {
    let mut g = Engine::new();
    // No elements.
    let e = g.data(&[], &[0, 3]).unwrap();
    let s = g.sum(e, &[0]).unwrap();
    let m = g.max(e, &[0]).unwrap();
    let t = g.transpose(e).unwrap();
    let p = g.matmul(t, e).unwrap();
    let k = g.matmul(e, p).unwrap();
    g.realize(&[s, m, p, k]).unwrap();
    assert_eq!(g.read(s).unwrap(), [0.0; 3]);
    assert_eq!(g.read(m).unwrap(), [f32::NEG_INFINITY; 3]);
    assert_eq!(g.read(p).unwrap(), [0.0; 9]);
    assert!(g.read(k).unwrap().is_empty());
    // Constants, aliases and repeated targets.
    let c = g.full(2.5, &[2, 2]).unwrap();
    let d = g.detach(c).unwrap();
    g.realize(&[c, d, c]).unwrap();
    assert_eq!(g.read(d).unwrap(), [2.5; 4]);
    // Integers.
    let i = g.data_i32(&[i32::MAX, -7, 5], &[3]).unwrap();
    let j = g.data_i32(&[1, 3, -3], &[3]).unwrap();
    let (a, r) = (g.add(i, j).unwrap(), g.fmod(i, j).unwrap());
    let f = g.cast(i, DType::F32).unwrap();
    g.realize(&[a, r, f]).unwrap();
    let mut o = [0; 3];
    g.read_i32(a, &mut o).unwrap();
    assert_eq!(o, [i32::MIN, -4, 2]);
    g.read_i32(r, &mut o).unwrap();
    assert_eq!(o, [0, -1, 2]);
    assert_eq!(g.read(f).unwrap(), [2_147_483_648.0, -7.0, 5.0]);
    // Refusals.
    assert!(g.add(i, f).is_err());
    assert!(g.exp2(i).is_err());
    assert!(g.data(&[0.0], &[2]).is_err());
    assert!(g.full(0.0, &[usize::MAX, 4]).is_err());
    assert!(g.full(0.0, &[1; 9]).is_err());
    assert!(g.permute(i, &[1]).is_err());
    assert!(g.shrink(i, &[2], &[2]).is_err());
    assert!(g.sum(i, &[0, 0]).is_err());
}

#[test]
fn a_long_chain_does_not_overflow_the_stack_or_a_program() {
    let mut g = Engine::new();
    let x = g.data(&[1.0; 100], &[100]).unwrap();
    let mut t = x;
    for _ in 0..50_000 {
        t = g.add_scalar(t, 1.0).unwrap();
    }
    let l = g.sum(t, &[]).unwrap();
    let d = g.grad(l, &[x]).unwrap()[0];
    g.realize(&[l, d]).unwrap();
    assert_eq!(g.read(l).unwrap(), [5_000_100.0]);
    assert_eq!(g.read(d).unwrap(), [1.0; 100]);
}

#[test]
fn many_inputs_split_into_programs() {
    let mut g = Engine::new();
    let xs: Vec<Lazy> = (0..100)
        .map(|i| g.data(&[i as f32; 10], &[10]).unwrap())
        .collect();
    let mut t = xs[0];
    for &x in &xs[1..] {
        t = g.add(t, x).unwrap();
    }
    let c = g.cat(&xs, 0).unwrap();
    let c = g.max(c, &[]).unwrap();
    g.realize(&[t, c]).unwrap();
    assert_eq!(g.read(t).unwrap(), [4950.0; 10]);
    assert_eq!(g.read(c).unwrap(), [99.0]);
}

#[test]
fn random_numbers_are_mimirs() {
    let mut g = Engine::new();
    let u = g.rand(0x0123_4567_89ab_cdef, &[1_000_003]).unwrap();
    let n = g.randn(0x0123_4567_89ab_cdef, &[1_000_003]).unwrap();
    g.realize(&[u, n]).unwrap();
    assert_eq!(hash(g.read(u).unwrap()), 0xbe5_787f_64e7_6434);
    assert_eq!(hash(g.read(n).unwrap()), 0xd182_7990_9e2c_3d1c);
}

/// From mimir's CPU backend, its portable kernels.
const GOLD: [(&str, u64); 30] = [
    ("exp", 0xc9c03561360cc1f5),
    ("dexp", 0x661db6125ba28d8d),
    ("cos", 0x95791325ff38360a),
    ("dcos", 0xab09d8bdd500b18b),
    ("abs", 0x4c0dbfed70ad8215),
    ("dabs", 0x3e581a7926e6bcee),
    ("sigmoid", 0xf3b1d22b981ef3bc),
    ("dsigmoid", 0xba9cb5486feec0e3),
    ("tanh", 0x364f5beb0ba9dd7b),
    ("dtanh", 0x22b6f540f46ae88),
    ("gelu", 0xd59a1db2d5daa137),
    ("dgelu", 0x8a5fa7b80bb66100),
    ("silu", 0x5bb7798bb828ba6f),
    ("dsilu", 0x33b6503bc8289b10),
    ("relu", 0x983d5a0027471d2a),
    ("drelu", 0x533f2edbce8773dd),
    ("ln", 0x84e8bcc98f7d7f38),
    ("dln", 0xb7c878c434492e66),
    ("sqrt", 0x4c0dbfed70ad8215),
    ("dsqrt", 0xc611ca4f8ff4f7a6),
    ("softmax", 0x5944f1e92f26e420),
    ("dsoftmax", 0x9447118781c5b892),
    ("log_softmax", 0x21dd5556a6184d66),
    ("dlog_softmax", 0xbb7aa6b00a63cb1c),
    ("max", 0x83466bfb1195f48f),
    ("dmax", 0x472e1d2463c36051),
    ("mean", 0x8681769a888d18e3),
    ("dmean", 0x3306795a0340c50),
    ("fmod", 0xb21bb326f39a3acc),
    ("dfmod", 0x1e059b1ba6e6bcee),
];
