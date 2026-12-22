//! A training step of a GPT-2 block over a mesh, beside one engine: 256
//! features, 8 heads, sequences of 64, AdamW. Eight sequences for each
//! device of the "data" axis, and eight in all over the "model" axis.
#![allow(clippy::cast_precision_loss)]

mod harness;

use ferrostat::engine::{Attention, Engine, Lazy, Mesh, Spec};
use ferrostat::Result;
use harness::Bencher;

const D: usize = 256;
const HEADS: usize = 8;
const SEQ: usize = 64;
/// Both norms, the projection to queries, keys and values, that of the
/// result, up and down, each with its bias.
const SHAPES: [&[usize]; 12] = [
    &[D],
    &[D],
    &[3 * D, D],
    &[3 * D],
    &[D, D],
    &[D],
    &[D],
    &[D],
    &[4 * D, D],
    &[4 * D],
    &[D, 4 * D],
    &[D],
];

fn norm(g: &mut Engine, x: Lazy, w: Lazy, b: Lazy) -> Result<Lazy> {
    let s = g.shape(x)?;
    let (n, k) = (s.rank() - 1, s.as_slice()[s.rank() - 1]);
    let mut one = s.as_slice().to_vec();
    one[n] = 1;
    let m = g.mean(x, &[n])?;
    let m = g.reshape(m, &one)?;
    let c = g.sub(x, m)?;
    let v = g.mul(c, c)?;
    let v = g.sum(v, &[n])?;
    let v = g.reshape(v, &one)?;
    let v = g.mul_scalar(v, 1.0 / k as f32)?;
    let v = g.add_scalar(v, 1e-5)?;
    let v = g.sqrt(v)?;
    let y = g.div(c, v)?;
    let y = g.mul(y, w)?;
    g.add(y, b)
}

fn linear(g: &mut Engine, x: Lazy, w: Lazy, b: Lazy) -> Result<Lazy> {
    let y = g.matmul_t(x, w)?;
    g.add(y, b)
}

fn loss(g: &mut Engine, x: Lazy, y: Lazy, w: &[Lazy], batch: usize) -> Result<Lazy> {
    let h = norm(g, x, w[0], w[1])?;
    let qkv = linear(g, h, w[2], w[3])?;
    let mut t = [qkv; 3];
    for (k, t) in t.iter_mut().enumerate() {
        let s = g.shrink(qkv, &[0, 0, D * k], &[batch, SEQ, D])?;
        let s = g.reshape(s, &[batch, SEQ, HEADS, D / HEADS])?;
        *t = g.permute(s, &[0, 2, 1, 3])?;
    }
    let how = Attention {
        causal: Some(0),
        ..Attention::default()
    };
    let a = g.attention(t[0], t[1], t[2], how)?;
    let a = g.permute(a, &[0, 2, 1, 3])?;
    let a = g.reshape(a, &[batch, SEQ, D])?;
    let a = linear(g, a, w[4], w[5])?;
    let x = g.add(x, a)?;
    let h = norm(g, x, w[6], w[7])?;
    let h = linear(g, h, w[8], w[9])?;
    let h = g.gelu(h)?;
    let h = linear(g, h, w[10], w[11])?;
    let x = g.add(x, h)?;
    let d = g.sub(x, y)?;
    let d = g.mul(d, d)?;
    g.mean(d, &[])
}

/// `AdamW`: the new weight and the new averages.
fn adam(g: &mut Engine, [w, m, v]: [Lazy; 3], d: Lazy) -> Result<[Lazy; 3]> {
    let a = g.mul_scalar(m, 0.9)?;
    let b = g.mul_scalar(d, 0.1)?;
    let m = g.add(a, b)?;
    let a = g.mul_scalar(v, 0.999)?;
    let b = g.mul(d, d)?;
    let b = g.mul_scalar(b, 0.001)?;
    let v = g.add(a, b)?;
    let r = g.sqrt(v)?;
    let r = g.add_scalar(r, 1e-8)?;
    let s = g.div(m, r)?;
    let s = g.mul_scalar(s, 1e-4)?;
    let w = g.mul_scalar(w, 1.0 - 1e-6)?;
    Ok([g.sub(w, s)?, m, v])
}

fn numbers(n: usize, scale: f32) -> Vec<f32> {
    let mut s = 0x9E37_79B9u32;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * scale
        })
        .collect()
}

fn split() -> Vec<Spec> {
    let mut s = vec![Spec::whole(); 12];
    let (col, row) = (Spec::over(&["model"]), Spec::over(&["", "model"]));
    let qkv = col.clone().sections(0, &[D, D, D]);
    (s[2], s[3], s[4]) = (qkv.clone(), qkv, row.clone());
    (s[8], s[9], s[10]) = (col.clone(), col, row);
    s
}

fn size(s: &[usize]) -> usize {
    s.iter().product()
}

fn one(b: &mut Bencher) -> Result<()> {
    let mut g = Engine::new();
    let shape = [8, SEQ, D];
    let x = g.data(&numbers(size(&shape), 1.0), &shape)?;
    let y = g.data(&numbers(size(&shape), 1.0), &shape)?;
    let mut w = Vec::new();
    for s in SHAPES {
        let v = numbers(size(s), 0.1);
        let zero = vec![0.0; size(s)];
        w.push([g.data(&v, s)?, g.data(&zero, s)?, g.data(&zero, s)?]);
    }
    let params: Vec<Lazy> = w.iter().map(|w| w[0]).collect();
    b.run("engine", 8, || -> Result<f32> {
        let mark = g.mark();
        let l = loss(&mut g, x, y, &params, 8)?;
        let d = g.grad(l, &params)?;
        for (w, d) in w.iter().zip(d) {
            for (t, v) in w.iter().zip(adam(&mut g, *w, d)?) {
                g.assign(*t, v)?;
            }
        }
        g.realize(&[l])?;
        let v = g.read(l)?[0];
        g.release(mark)?;
        Ok(v)
    });
    Ok(())
}

fn mesh(b: &mut Bencher, name: &str, shape: [usize; 2], fully: bool) -> Result<()> {
    let mut m = Mesh::new(&shape, &["data", "model"])?;
    let batch = 8 * shape[0];
    let s = [batch, SEQ, D];
    let data = Spec::over(&["data"]);
    let v = numbers(size(&s), 1.0);
    let (x, y) = (m.shard(&v, &s, &data)?, m.shard(&v, &s, &data)?);
    let specs = split();
    let mut w = Vec::new();
    for (s, p) in SHAPES.iter().zip(&specs) {
        let p = if fully {
            m.fully_shard("data", s)
        } else {
            p.clone()
        };
        let v = numbers(size(s), 0.1);
        let zero = vec![0.0; size(s)];
        w.push([
            m.shard(&v, s, &p)?,
            m.shard(&zero, s, &p)?,
            m.shard(&zero, s, &p)?,
        ]);
    }
    let params: Vec<Lazy> = w.iter().map(|w| w[0]).collect();
    let l = loss(m.graph(), x, y, &params, batch)?;
    let d = m.grad(l, &params)?;
    for (w, d) in w.iter().zip(d) {
        for (t, v) in w.iter().zip(adam(m.graph(), *w, d)?) {
            m.assign(*t, v)?;
        }
    }
    let mut step = m.record(&[l])?;
    let mut out = [0.0];
    b.run(name, batch as u64, || -> Result<f32> {
        m.set(x, &v)?;
        m.replay(&mut step)?;
        m.read_into(l, &mut out)?;
        Ok(out[0])
    });
    Ok(())
}

fn main() -> Result<()> {
    let mut b = Bencher::from_args();
    b.group("mesh");
    one(&mut b)?;
    mesh(&mut b, "one device", [1, 1], false)?;
    for (name, shape, fully) in [
        ("data-parallel 2", [2, 1], false),
        ("data-parallel 4", [4, 1], false),
        ("fully sharded 2", [2, 1], true),
        ("fully sharded 4", [4, 1], true),
        ("tensor-parallel 2", [1, 2], false),
        ("tensor-parallel 4", [1, 4], false),
    ] {
        mesh(&mut b, name, shape, fully)?;
    }
    Ok(())
}
