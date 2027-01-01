//! Networks for pictures as `.mim` files, and back.

use super::net::{Layer, Net, Plan, EPS, SIDE, STEEP};
use super::{mirrored, FittedConvClassifier, View};
use crate::engine::Device;
use crate::error::Result;
use crate::ml::saved::{int, Builder, Describe, Restore, Tables, DAMAGED, OTHER, ROWS, V};
use crate::model::Model;
use crate::tensor::aligned::Aligned;
use mim::graph::{AttrBuf, AttrValueBuf};
use mim::Opcode;
use std::sync::Mutex;

/// The table that tells these files from others.
const MIX: &str = "Mix";

/// Moves the numbers of `[tap, in, out]` to `[out, in, tap]`.
fn turned(w: &[f32], inp: usize, out: usize) -> impl Iterator<Item = f64> + '_ {
    let taps = w.len() / (inp * out);
    (0..out).flat_map(move |o| {
        (0..inp).flat_map(move |i| (0..taps).map(move |k| w[(k * inp + i) * out + o].into()))
    })
}

fn wide(v: &[f32]) -> impl Iterator<Item = f64> + '_ {
    v.iter().map(|v| f64::from(*v))
}

impl Builder {
    /// `x` seen through `filters`, with a pixel around it if `border`.
    fn conv(&mut self, x: V, filters: V, shape: [i64; 4], border: bool) -> Result<V> {
        let pads = AttrBuf {
            key: "pads".to_owned(),
            value: AttrValueBuf::Ints(vec![i64::from(border); 4]),
        };
        self.call("conv2d", &[x, filters], &shape, vec![pads])
    }

    /// The activations of `x` plus `bias`.
    fn bent(&mut self, x: V, bias: V, shape: [i64; 4]) -> Result<V> {
        let x = self.two(Opcode::ADD, x, bias)?;
        let by = self.number(STEEP.into(), 4)?;
        let p = self.two(Opcode::MUL, x, by)?;
        let p = self.call("sigmoid", &[p], &shape, Vec::new())?;
        self.two(Opcode::MUL, x, p)
    }
}

impl FittedConvClassifier {
    /// Each way to look at a picture, with its share of the answer.
    pub(super) fn views(&self) -> impl Iterator<Item = (View, f32)> + '_ {
        // As it is, and moved to either side.
        let moved: &[(isize, f32)] = if self.moves {
            &[(0, 0.5), (-1, 0.25), (1, 0.25)]
        } else {
            &[(0, 1.0)]
        };
        let ways = if self.flips { 2 } else { 1 };
        moved.iter().flat_map(move |&(by, share)| {
            let flips = [false, true].into_iter().take(ways);
            flips.map(move |flip| {
                let view = View {
                    flip,
                    down: by,
                    right: by,
                };
                (view, share / ways as f32)
            })
        })
    }
}

impl Describe for FittedConvClassifier {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let Net {
            plan: p,
            mix,
            offset,
            layers,
            head,
        } = &self.net;
        let (h, w, c, k) = (p.h, p.w, p.channels, p.classes);
        let widths: Vec<usize> = p.layers.iter().step_by(2).map(|s| s.out).collect();
        b.own();
        b.shape(format!(
            r#"{{"Height":{h},"Width":{w},"Colours":{c},"Classes":{k},"Widths":{widths:?},"Flips":{},"Moves":{}}}"#,
            u8::from(self.flips),
            u8::from(self.moves),
        ));

        let x = b.pictures([h, w, c])?;
        let x = b.permute(x, &[0, 3, 1, 2])?;
        let of = |i: usize| self.scale.iter().map(move |s| f64::from(s[i]));
        let shift = b.floats("Shift", &[1, c, 1, 1], of(0))?;
        let by = b.floats("Scale", &[1, c, 1, 1], of(1))?;
        let x = b.less(x, shift)?;
        let x = b.two(Opcode::MUL, x, by)?;

        // Every first filter counts twice, once turned around.
        let n = SIDE * SIDE * c;
        let both = turned(mix, c, n).chain(turned(mix, c, n).map(|v| -v));
        let mix = b.floats(MIX, &[2 * n, c, SIDE, SIDE], both)?;
        let offset = b.floats("Offset", &[1, 2 * n, 1, 1], wide(offset))?;
        let mut tables = Vec::new();
        for (i, (s, l)) in p.layers.iter().zip(layers).enumerate() {
            let one = [1, s.out, 1, 1];
            let w = turned(&l.w, s.inp, s.out);
            let w = b.floats(&format!("Filters{i}"), &[s.out, s.inp, 3, 3], w)?;
            let mean = b.floats(&format!("Mean{i}"), &one, wide(&l.mean))?;
            let var = b.floats(&format!("Variance{i}"), &one, wide(&l.var))?;
            let bias = b.floats(&format!("Bias{i}"), &one, wide(&l.bias))?;
            let least = b.number(EPS.into(), 4)?;
            let var = b.two(Opcode::ADD, var, least)?;
            let sd = b.one(Opcode::SQRT, var)?;
            tables.push([w, mean, b.one(Opcode::RECIP, sd)?, bias]);
        }
        let head = b.floats("Head", &[p.width(), k], wide(head))?;

        let mut sum = None;
        for (i, (view, share)) in self.views().enumerate() {
            // The edge goes on beyond it, for the first filters.
            let look = |n: usize, by: isize, flip: bool| {
                (0..=n).map(move |i| {
                    let i = mirrored(i.min(n - 1).cast_signed() + by, n);
                    i32::try_from(if flip { n - 1 - i } else { i }).unwrap_or(i32::MAX)
                })
            };
            let rows = b.ints(&format!("Rows{i}"), &[h + 1], look(h, view.down, false))?;
            let columns = look(w, view.right, view.flip);
            let columns = b.ints(&format!("Columns{i}"), &[w + 1], columns)?;
            let v = b.along(x, rows, 2)?;
            let v = b.along(v, columns, 3)?;
            let mut shape = [ROWS, int(2 * n)?, int(h)?, int(w)?];
            let v = b.conv(v, mix, shape, false)?;
            let mut v = b.bent(v, offset, shape)?;
            for (s, &[filters, mean, by, bias]) in p.layers.iter().zip(&tables) {
                shape[1] = int(s.out)?;
                v = b.conv(v, filters, shape, true)?;
                if s.pool {
                    let (high, wide) = s.after();
                    v = b.pooled(v, [high, wide])?;
                    (shape[2], shape[3]) = (int(high)?, int(wide)?);
                }
                v = b.less(v, mean)?;
                v = b.two(Opcode::MUL, v, by)?;
                v = b.bent(v, bias, shape)?;
            }
            let v = b.reduce(v, true, 2)?;
            let v = b.reduce(v, true, 3)?;
            let v = b.reshape(v, &[ROWS, int(p.width())?])?;
            let v = b.product(v, head)?;
            let share = b.number(f64::from(share) / p.width() as f64, 2)?;
            let v = b.two(Opcode::MUL, v, share)?;
            sum = Some(match sum {
                Some(s) => b.two(Opcode::ADD, s, v)?,
                None => v,
            });
        }
        b.classes(sum.ok_or(OTHER)?)
    }
}

/// `len` numbers of a table.
fn read(t: &Tables<'_>, name: &str, len: usize) -> Result<Vec<f32>> {
    Ok(t.floats(name, len)?.iter().map(|v| *v as f32).collect())
}

/// Those of `[out, in, tap]`, as `[tap, in, out]`.
fn back(v: &[f32], inp: usize, out: usize) -> Vec<f32> {
    let taps = v.len() / (inp * out);
    let mut w = vec![0.0; v.len()];
    for (at, v) in v.iter().enumerate() {
        let (o, i, k) = (at / (inp * taps), at / taps % inp, at % taps);
        w[(k * inp + i) * out + o] = *v;
    }
    w
}

impl Restore for FittedConvClassifier {
    fn restore(model: &Model) -> Result<Self> {
        let t = Tables::of(model, MIX)?;
        if t.len("Rows0").is_none() {
            return Err(OTHER);
        }
        let [h, w, c] = [t.size("Height")?, t.size("Width")?, t.size("Colours")?];
        let (k, widths) = (t.size("Classes")?, t.sizes("Widths")?);
        // Every size is that of a table, so that none can be beyond the file.
        let is = |name: &str, len: usize| len > 0 && t.len(name) == Some(len);
        let mut fit = is("Rows0", h + 1) && is("Columns0", w + 1) && is("Shift", c);
        for (i, &n) in widths.iter().enumerate() {
            fit &= is(&format!("Bias{}", 2 * i), n) && is(&format!("Bias{}", 2 * i + 1), n);
        }
        let n = c.checked_mul(SIDE * SIDE).ok_or(DAMAGED)?;
        fit &= n.checked_mul(2 * n).is_some_and(|n| is(MIX, n));
        let last = *widths.last().ok_or(DAMAGED)?;
        fit &= k > 1 && last.checked_mul(k).is_some_and(|n| is("Head", n));
        let deep = u32::try_from(widths.len()).map_err(|_| DAMAGED)?;
        fit &= h.min(w).checked_shr(deep).is_some_and(|side| side > 0);
        if !fit {
            return Err(DAMAGED);
        }

        let plan = Plan::new([h, w, c], &widths, k);
        let mut mix = read(&t, MIX, 2 * n * n)?;
        mix.truncate(n * n);
        let mut layers = Vec::new();
        for (i, s) in plan.layers.iter().enumerate() {
            let pairs = s.inp.checked_mul(s.out);
            let len = pairs.and_then(|n| n.checked_mul(9)).ok_or(DAMAGED)?;
            let filters = read(&t, &format!("Filters{i}"), len)?;
            let var = read(&t, &format!("Variance{i}"), s.out)?;
            if var.iter().any(|v| *v < 0.0) {
                return Err(DAMAGED);
            }
            layers.push(Layer {
                w: back(&filters, s.inp, s.out),
                ww: Aligned::zeros(0)?,
                bias: read(&t, &format!("Bias{i}"), s.out)?,
                mean: read(&t, &format!("Mean{i}"), s.out)?,
                var,
            });
        }
        let mut net = Net {
            mix: back(&mix, c, n),
            offset: read(&t, "Offset", 2 * n)?,
            layers,
            head: read(&t, "Head", last * k)?,
            plan,
        };
        net.settle()?;
        net.ready()?;
        let (shift, by) = (read(&t, "Shift", c)?, read(&t, "Scale", c)?);
        Ok(Self {
            net,
            scale: shift.into_iter().zip(by).map(|(s, b)| [s, b]).collect(),
            flips: t.is("Flips"),
            moves: t.is("Moves"),
            device: Device::Cpu,
            away: Mutex::default(),
            works: Mutex::new(Vec::new()),
        })
    }
}
