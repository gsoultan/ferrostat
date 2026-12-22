//! Sessions: building the engine's graph from a model's, and running it.

use super::load::{is_float, range, storage, Kind, Mode, Op, Program, Start};
use super::{bad, Model};
use crate::engine::{DType, Dims, EOp, Engine, Lazy, Mark, Tape, MAX_RANK};
use crate::error::{Result, StatError};
use mim::DType as Type;
use std::ops::Range;

/// The most shapes of inputs that a session keeps compiled.
const MOST_STEPS: usize = 32;
/// The most iterations of a loop: a damaged file could ask for no end.
const MOST_TURNS: usize = 1 << 24;
/// The bytes a computed value may take unless told otherwise.
const VALUE_BYTES: usize = 4 << 30;

/// Values for an input, in row-major order, and their shape.
#[derive(Clone, Copy, Debug)]
pub enum Feed<'a> {
    /// Values of a float input, rounded to its type.
    Floats(&'a [f32], &'a [usize]),
    /// Values of an input of integers or bools, which are 0 or 1.
    Ints(&'a [i32], &'a [usize]),
}

impl Feed<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Feed::Floats(_, s) | Feed::Ints(_, s) => s,
        }
    }
}

/// A run compiled for inputs of some shapes.
struct Step {
    ins: Vec<(Lazy, Dims)>,
    outs: Vec<Lazy>,
    tape: Tape,
}

/// Runs a [`Model`] and holds the values of its variables.
///
/// A session runs one thing at a time, on all cores; to answer several
/// callers at once, give each a session.
pub struct Session {
    model: Model,
    g: Engine,
    /// Weights and variables by value.
    fixed: Vec<Option<Lazy>>,
    /// Where the runs' tensors start.
    base: Mark,
    steps: Vec<Step>,
    /// The step that ran last.
    last: Option<usize>,
    /// Whether a run failed while it may have written variables.
    broken: bool,
    /// Variables with a stored first value.
    limit: usize,
    // Scratch of a run.
    syms: Vec<i64>,
    env: Vec<Option<Lazy>>,
    order: Vec<usize>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("engine", &self.g)
            .field("steps", &self.steps.len())
            .finish_non_exhaustive()
    }
}

const NO_GRAPH: StatError = StatError::Unsupported("a graph: the file holds weights alone");
const BROKEN: StatError =
    StatError::InvalidParameter("a run failed while it wrote the variables: reset the session");

fn mismatch(expected: i64, found: usize) -> StatError {
    StatError::DimensionMismatch {
        expected: usize::try_from(expected).unwrap_or(0),
        found,
    }
}

impl Session {
    pub(super) fn new(model: Model) -> Result<Self> {
        let p = model.0.program.as_ref().ok_or(NO_GRAPH)?;
        let mut g = Engine::new();
        let mut fixed = vec![None; p.values.len()];
        for (v, to) in p.values.iter().zip(&mut fixed) {
            let variable = v.kind == mim::ValueKind::Variable;
            *to = match &v.start {
                Start::None => None,
                Start::Zero => {
                    let shape = literal(&v.shape)?;
                    check_size(storage(v.of)?, &shape, VALUE_BYTES)?;
                    Some(g.zeroed(storage(v.of)?, &shape)?)
                }
                Start::Tensor(t) => {
                    let w = g.mapped(&t.map, t.at, t.dtype, &t.shape)?;
                    Some(if variable {
                        // Runs write over it.
                        let c = g.copied(w)?;
                        g.realize(&[c])?;
                        c
                    } else {
                        w
                    })
                }
            };
        }
        let base = g.mark();
        let (syms, values) = (p.bounds.len(), p.values.len());
        Ok(Self {
            g,
            fixed,
            base,
            steps: Vec::new(),
            last: None,
            broken: false,
            limit: VALUE_BYTES,
            syms: vec![-1; syms],
            env: vec![None; values],
            order: Vec::new(),
            model,
        })
    }

    /// The model it runs.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Limits the bytes that a value computed by a run may take, 4 GiB
    /// unless set: a damaged or hostile file may declare values of any
    /// size.
    pub fn set_value_limit(&mut self, bytes: usize) {
        self.limit = bytes;
    }

    /// Limits the memory of the session, weights read in place aside.
    pub fn set_memory_limit(&mut self, bytes: usize) {
        self.g.set_memory_limit(bytes);
    }

    /// The bytes the session holds, weights read in place aside.
    #[must_use]
    pub fn memory(&self) -> usize {
        self.g.memory()
    }

    /// Gives the variables their initial values again.
    ///
    /// # Errors
    ///
    /// Past the memory limit.
    pub fn reset(&mut self) -> Result<()> {
        let model = self.model.clone();
        let p = model.0.program.as_ref().ok_or(NO_GRAPH)?;
        for (v, t) in p.values.iter().zip(&self.fixed) {
            let (mim::ValueKind::Variable, &Some(t)) = (v.kind, t) else {
                continue;
            };
            if let Start::Tensor(s) = &v.start {
                let m = self.g.mark();
                let w = self.g.mapped(&s.map, s.at, s.dtype, &s.shape)?;
                self.g.assign(t, w)?;
                let r = self.g.realize(&[]);
                self.g.release(m)?;
                r?;
            } else {
                self.g.fill_zero(t)?;
            }
        }
        self.broken = false;
        Ok(())
    }

    /// Computes the outputs from the inputs, each given once by its name,
    /// and then the variables' new values.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a missing or unknown input or
    /// one of the wrong type, [`StatError::DimensionMismatch`] if shapes do
    /// not fit, and [`StatError::MemoryBudget`] past the limit of a value:
    /// none of these changes a variable. If the engine fails while it
    /// computes, as past its memory limit, the variables are lost until
    /// [`reset`](Session::reset).
    pub fn run(&mut self, inputs: &[(&str, Feed<'_>)]) -> Result<()> {
        if self.broken {
            return Err(BROKEN);
        }
        let model = self.model.clone();
        let p = model.0.program.as_ref().ok_or(NO_GRAPH)?;
        self.last = None;
        self.accept(p, inputs)?;
        let feed = |i: usize| inputs[i].1;
        let order = &self.order;
        let found = self.steps.iter().position(|s| {
            s.ins
                .iter()
                .zip(order)
                .all(|(x, &i)| x.1.as_slice() == feed(i).shape())
        });
        if let Some(at) = found {
            let s = &self.steps[at];
            for (x, &i) in s.ins.iter().zip(order) {
                match feed(i) {
                    Feed::Floats(v, _) => self.g.set_floats(x.0, v)?,
                    Feed::Ints(v, _) => self.g.set_i32(x.0, v)?,
                }
            }
            let done = self.g.replay(&s.tape);
            self.broken = done.is_err() && !p.updates.is_empty();
            done?;
            self.last = Some(at);
            return Ok(());
        }
        // A step with branches is built anew each time.
        let branches = p.bodies[0].branches;
        if branches || self.steps.len() >= MOST_STEPS {
            self.steps.clear();
            self.g.release(self.base)?;
        }
        let start = self.g.mark();
        match self.build(p, inputs) {
            Ok(s) => {
                self.steps.push(s);
                self.last = Some(self.steps.len() - 1);
                Ok(())
            }
            Err(e) => {
                self.g.release(start)?;
                Err(e)
            }
        }
    }

    /// Checks the inputs, binds the symbolic dimensions, and finds which
    /// of `inputs` each input of the model is.
    fn accept(&mut self, p: &Program, inputs: &[(&str, Feed<'_>)]) -> Result<()> {
        self.syms.fill(-1);
        self.order.clear();
        if inputs.len() != p.inputs.len() {
            return Err(StatError::DimensionMismatch {
                expected: p.inputs.len(),
                found: inputs.len(),
            });
        }
        for (info, &v) in p.inputs.iter().zip(p.values_of(&p.bodies[0].ins)) {
            let i = inputs.iter().position(|x| x.0 == info.name);
            let i = i.ok_or(StatError::InvalidParameter("an input is missing"))?;
            let feed = &inputs[i].1;
            let float = matches!(feed, Feed::Floats(..));
            if float != is_float(info.dtype) {
                return Err(StatError::InvalidParameter("an input has the wrong type"));
            }
            bind(p, &mut self.syms, v, feed.shape())?;
            let n = Dims::new(feed.shape())?.numel();
            let have = match feed {
                Feed::Floats(v, _) => v.len(),
                Feed::Ints(v, _) => v.len(),
            };
            if have != n {
                return Err(StatError::DimensionMismatch {
                    expected: n,
                    found: have,
                });
            }
            if let Feed::Ints(v, _) = feed {
                let (lo, hi) = range(info.dtype);
                if (lo, hi) != (i32::MIN, i32::MAX) && v.iter().any(|x| *x < lo || *x > hi) {
                    return Err(StatError::InvalidParameter(
                        "an input is out of the range of its type",
                    ));
                }
            }
            self.order.push(i);
        }
        Ok(())
    }

    /// Builds and runs the graph for these inputs.
    fn build(&mut self, p: &Program, inputs: &[(&str, Feed<'_>)]) -> Result<Step> {
        self.env.copy_from_slice(&self.fixed);
        let main = &p.bodies[0];
        let mut ins = Vec::with_capacity(self.order.len());
        for (&i, &v) in self.order.iter().zip(p.values_of(&main.ins)) {
            let of = p.values[v as usize].of;
            let (t, shape) = match inputs[i].1 {
                Feed::Floats(x, s) => (self.g.data_as(x, storage(of)?, s)?, s),
                Feed::Ints(x, s) => (self.g.data_i32(x, s)?, s),
            };
            // An 8-bit float is held as the 32-bit one of its value.
            self.env[v as usize] = Some(t);
            ins.push((t, Dims::new(shape)?));
        }
        for (v, t) in p
            .values
            .iter()
            .zip(&self.fixed)
            .enumerate()
            .filter_map(|(i, (_, t))| t.map(|t| (i as u32, t)))
        {
            let s = self.g.shape(t)?;
            bind(p, &mut self.syms, v, s.as_slice())?;
        }
        let none = self.g.scalar(0.0)?;
        let mut b = Build {
            p,
            none,
            g: &mut self.g,
            env: &mut self.env,
            syms: &mut self.syms,
            limit: self.limit,
        };
        b.ops(&main.ops)?;
        let mut outs = Vec::with_capacity(main.outs.len());
        for &v in p.values_of(&main.outs) {
            let t = b.value(v)?;
            // Halves are given as 32-bit floats; what has memory already
            // may be written over by the time it is read.
            let t = match b.g.dtype(t)? {
                DType::I32 => t,
                _ => b.g.cast(t, DType::F32)?,
            };
            let again = outs.iter().any(|&o| b.g.same(o, t));
            let t = if again || b.g.is_real(t)? {
                b.g.copied(t)?
            } else {
                t
            };
            outs.push(t);
        }
        for &(var, new) in &p.updates {
            let (var, new) = (b.value(var)?, b.value(new)?);
            if !b.g.same(var, new) {
                b.g.assign(var, new)?;
            }
        }
        match self.g.record_step(&outs) {
            Ok(tape) => Ok(Step { ins, outs, tape }),
            Err(e) => {
                self.broken = !p.updates.is_empty();
                Err(e)
            }
        }
    }

    fn output(&self, name: &str) -> Result<Lazy> {
        let i = self.model.outputs().iter().position(|o| o.name == name);
        let i = i.ok_or(StatError::InvalidParameter("the model has no such output"))?;
        let s = self.last.and_then(|s| self.steps.get(s));
        let s = s.ok_or(StatError::InvalidParameter("the session has not run"))?;
        s.outs.get(i).copied().ok_or(StatError::EmptyInput)
    }

    /// The shape of an output of the last run.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the model has no such output or
    /// the last run failed.
    pub fn shape(&self, name: &str) -> Result<Dims> {
        self.g.shape(self.output(name)?)
    }

    /// The values of a float output of the last run.
    ///
    /// # Errors
    ///
    /// As [`shape`](Session::shape), and for an output of integers.
    pub fn floats(&self, name: &str) -> Result<&[f32]> {
        self.g.read(self.output(name)?)
    }

    /// Copies the values of an output of integers or bools of the last run
    /// to `out`. Those of `u32` are given as their bits.
    ///
    /// # Errors
    ///
    /// As [`shape`](Session::shape), for an output of floats, and if `out`
    /// has another length.
    pub fn ints(&self, name: &str, out: &mut [i32]) -> Result<()> {
        self.g.read_i32(self.output(name)?, out)
    }
}

fn literal(s: &[i64]) -> Result<Vec<usize>> {
    s.iter()
        .map(|&d| usize::try_from(d))
        .collect::<std::result::Result<_, _>>()
        .or(bad("a variable of zeros has a symbolic size"))
}

fn check_size(t: DType, shape: &[usize], limit: usize) -> Result<()> {
    let size = if matches!(t, DType::F16 | DType::BF16) {
        2
    } else {
        4
    };
    let n = shape.iter().try_fold(size, |n: usize, &d| n.checked_mul(d));
    if n.is_none_or(|n| n > limit) {
        return Err(StatError::MemoryBudget);
    }
    Ok(())
}

/// Checks the shape of value `v` against the declared one, and gives
/// symbolic dimensions met for the first time their sizes.
fn bind(p: &Program, syms: &mut [i64], v: u32, shape: &[usize]) -> Result<()> {
    let want = &p.values[v as usize].shape;
    if want.len() != shape.len() {
        return Err(StatError::DimensionMismatch {
            expected: want.len(),
            found: shape.len(),
        });
    }
    for (&d, &n) in want.iter().zip(shape) {
        let size = i64::try_from(n).map_err(|_| StatError::MemoryBudget)?;
        let want = if d >= 0 {
            d
        } else {
            let k = (-1 - d) as usize;
            let (s, bound) = (syms.get_mut(k), p.bounds.get(k));
            let (Some(s), Some(&bound)) = (s, bound) else {
                return bad("a shape has an unknown symbol");
            };
            if *s < 0 {
                if bound >= 0 && size > bound {
                    return Err(mismatch(bound, n));
                }
                *s = size;
            }
            *s
        };
        if want != size {
            return Err(mismatch(want, n));
        }
    }
    Ok(())
}

/// The engine's graph of a run while it is made.
pub(super) struct Build<'a> {
    pub(super) p: &'a Program,
    pub(super) g: &'a mut Engine,
    env: &'a mut [Option<Lazy>],
    syms: &'a mut [i64],
    limit: usize,
    /// Stands where there is no operand.
    none: Lazy,
}

/// The operands of an operation.
pub(super) struct Args {
    pub(super) at: [Lazy; 5],
    /// Their declared types.
    pub(super) of: [Type; 5],
    pub(super) n: usize,
}

impl<'a> Build<'a> {
    fn value(&self, v: u32) -> Result<Lazy> {
        self.env[v as usize].ok_or(StatError::BadModel("a value is read before it is made"))
    }

    pub(super) fn dims(&self, t: Lazy) -> Result<Dims> {
        self.g.shape(t)
    }

    /// The declared shape of `v`, whose symbols must have sizes.
    fn declared(&self, v: u32) -> Result<Dims> {
        let mut d = [0; MAX_RANK];
        let shape = &self.p.values[v as usize].shape;
        for (d, &s) in d.iter_mut().zip(shape) {
            let s = if s >= 0 {
                s
            } else {
                self.syms.get((-1 - s) as usize).copied().unwrap_or(-1)
            };
            *d = usize::try_from(s)
                .map_err(|_| StatError::BadModel("the size of a symbol is not known"))?;
        }
        Dims::new(&d[..shape.len()])
    }

    fn ops(&mut self, ops: &Range<usize>) -> Result<()> {
        let p = self.p;
        for op in &p.ops[ops.clone()] {
            self.op(op)?;
        }
        Ok(())
    }

    /// Gives output `v` the tensor `t`, of the declared type.
    fn set(&mut self, v: u32, t: Lazy) -> Result<()> {
        let p = self.p;
        let of = p.values[v as usize].of;
        let (want, have) = (storage(of)?, self.g.dtype(t)?);
        let shape = self.g.shape(t)?;
        check_size(want, shape.as_slice(), self.limit)?;
        bind(p, self.syms, v, shape.as_slice())?;
        if want.is_float() != have.is_float() || matches!(want, DType::Quant(_)) {
            return bad("an output has another type than declared");
        }
        // A constant stays in 32 bits: it is rounded already.
        let constant = p.values[v as usize].number.is_some();
        let t = if want == have || constant {
            t
        } else {
            self.g.cast(t, want)?
        };
        self.env[v as usize] = Some(t);
        Ok(())
    }

    fn op(&mut self, op: &'a Op) -> Result<()> {
        let p = self.p;
        let (ins, outs) = (p.values_of(&op.ins), p.values_of(&op.outs));
        match op.kind {
            Kind::While(cond, body) => return self.repeat(ins, outs, cond, body),
            Kind::If(a, b) => {
                let c = self.value(ins[0])?;
                let b = if self.truth(c)? { a } else { b };
                return self.body(b, &ins[1..], outs);
            }
            Kind::Body(b) => return self.body(b, ins, outs),
            _ => {}
        }
        let mut a = Args {
            at: [self.none; 5],
            of: [Type::F32; 5],
            n: ins.len(),
        };
        for (i, &v) in ins.iter().enumerate() {
            let (Some(at), Some(of)) = (a.at.get_mut(i), a.of.get_mut(i)) else {
                return bad("an operation has too many inputs");
            };
            (*at, *of) = (self.value(v)?, p.values[v as usize].of);
        }
        if let Kind::TopK { k, axis, largest } = op.kind {
            let (v, i) = self.top_k(&a, k, axis, largest)?;
            self.set(outs[0], v)?;
            return self.set(outs[1], i);
        }
        let out = outs[0];
        let t = match self.primitive(&op.kind, &a, ins, out)? {
            Some(t) => t,
            None => self.composite(&op.kind, &a)?,
        };
        self.set(out, t)
    }

    /// Runs body `b` on values, giving others its results.
    fn body(&mut self, b: u32, ins: &[u32], outs: &[u32]) -> Result<()> {
        let mut given = Vec::with_capacity(ins.len());
        for &v in ins {
            given.push(self.value(v)?);
        }
        let got = self.apply(b, &given)?;
        for (&v, t) in outs.iter().zip(got) {
            self.set(v, t)?;
        }
        Ok(())
    }

    fn apply(&mut self, b: u32, given: &[Lazy]) -> Result<Vec<Lazy>> {
        let p = self.p;
        let b = &p.bodies[b as usize];
        for (&v, &t) in p.values_of(&b.ins).iter().zip(given) {
            self.set(v, t)?;
        }
        self.ops(&b.ops)?;
        p.values_of(&b.outs)
            .iter()
            .map(|&v| self.value(v))
            .collect()
    }

    /// Computes a condition.
    fn truth(&mut self, c: Lazy) -> Result<bool> {
        self.g.realize(&[c])?;
        let mut v = [0];
        self.g.read_i32(c, &mut v)?;
        Ok(v[0] != 0)
    }

    /// Runs a loop. The values it carries lie in tensors that each turn
    /// writes over; unless its bodies branch themselves, a turn is built
    /// once and then run again.
    fn repeat(&mut self, ins: &[u32], outs: &[u32], cond: u32, body: u32) -> Result<()> {
        let p = self.p;
        let mut carried = Vec::with_capacity(ins.len());
        for &v in ins {
            // A constant may be held in more bits than its type has.
            let t = self.value(v)?;
            let t = self.g.cast(t, storage(p.values[v as usize].of)?)?;
            carried.push(self.g.copied(t)?);
        }
        let mut ready = carried.clone();
        for b in [cond, body] {
            for &v in &p.bodies[b as usize].reads {
                let t = self.value(v)?;
                if !self.g.is_real(t)? {
                    ready.push(t);
                }
            }
        }
        self.g.realize(&ready)?;
        let start = self.g.mark();
        let simple = [cond, body].iter().all(|&b| !p.bodies[b as usize].branches);
        let mut turn: Option<(Tape, Lazy, Tape)> = None;
        let mut turns = 0;
        loop {
            let c = if let Some((test, c, _)) = &turn {
                self.g.replay(test)?;
                *c
            } else {
                *self
                    .apply(cond, &carried)?
                    .first()
                    .ok_or(StatError::EmptyInput)?
            };
            let test = if simple && turn.is_none() {
                Some(self.g.record_step(&[c])?)
            } else {
                None
            };
            if !self.truth(c)? {
                break;
            }
            if turns >= MOST_TURNS {
                return Err(StatError::NoConvergence {
                    algorithm: "a loop of the model",
                    iterations: MOST_TURNS,
                });
            }
            turns += 1;
            if let Some((_, _, next)) = &turn {
                self.g.replay(next)?;
                continue;
            }
            let new = self.apply(body, &carried)?;
            for ((&c, t), &v) in carried.iter().zip(new).zip(outs) {
                let t = self.g.cast(t, storage(p.values[v as usize].of)?)?;
                if !self.g.same(c, t) {
                    self.g.assign(c, t)?;
                }
            }
            if let Some(test) = test {
                turn = Some((test, c, self.g.record_step(&[])?));
            } else {
                self.g.realize_over(&[])?;
                self.g.release(start)?;
            }
        }
        for (&v, t) in outs.iter().zip(carried) {
            self.set(v, t)?;
        }
        Ok(())
    }

    // --- Primitives ---

    /// The bits of `t`, an integer of type `of`, wrapped to its width.
    pub(super) fn fit(&mut self, t: Lazy, of: Type) -> Result<Lazy> {
        let (bits, sign) = match of {
            Type::I8 => (8, true),
            Type::I16 => (16, true),
            Type::U8 => (8, false),
            Type::U16 => (16, false),
            _ => return Ok(t),
        };
        if sign {
            let k = self.g.full_i32(32 - bits, &[])?;
            let t = self.g.shift_left(t, k)?;
            self.g.shift_right(t, k)
        } else {
            let k = self.g.full_i32((1 << bits) - 1, &[])?;
            self.g.bit_and(t, k)
        }
    }

    /// `u32` bits moved so that they compare as `i32` do, and back.
    pub(super) fn order(&mut self, t: Lazy, of: Type) -> Result<Lazy> {
        if of != Type::U32 {
            return Ok(t);
        }
        let k = self.g.full_i32(i32::MIN, &[])?;
        self.g.bit_xor(t, k)
    }

    fn pick(&mut self, of: Type, signed: EOp, unsigned: EOp, a: &Args) -> Result<Lazy> {
        let op = if of == Type::U32 { unsigned } else { signed };
        let t = self.g.both(op, a.at[0], a.at[1])?;
        self.fit(t, of)
    }

    /// The result of a primitive, or `None` for a composite.
    fn primitive(&mut self, k: &Kind, a: &Args, ins: &[u32], out: u32) -> Result<Option<Lazy>> {
        let (x, y, of) = (a.at[0], a.at[1], a.of[0]);
        let float = is_float(of);
        let same = |i: Range<usize>| a.of[i].windows(2).all(|t| t[0] == t[1]);
        let elementwise = matches!(
            k,
            Kind::Add
                | Kind::Mul
                | Kind::Max
                | Kind::Pow
                | Kind::Idiv
                | Kind::Imod
                | Kind::Shl
                | Kind::Shr
                | Kind::And
                | Kind::Or
                | Kind::Xor
                | Kind::Less
                | Kind::Equal
        );
        let ranks = |b: &Self, n: usize| -> Result<()> {
            // Operands never gain dimensions on their own.
            let r = b.dims(x)?.rank();
            for &t in &a.at[1..n] {
                let found = b.dims(t)?.rank();
                if found != r {
                    return Err(StatError::DimensionMismatch { expected: r, found });
                }
            }
            Ok(())
        };
        if elementwise {
            if !same(0..2) {
                return bad("the operands of an operation have different types");
            }
            ranks(self, 2)?;
        }
        let ints_only = matches!(k, Kind::Idiv | Kind::Imod | Kind::Shl | Kind::Shr);
        let bits_only = matches!(k, Kind::And | Kind::Or | Kind::Xor);
        let arith = matches!(
            k,
            Kind::Neg | Kind::Add | Kind::Mul | Kind::Max | Kind::Reduce(..)
        );
        if ints_only && (float || of == Type::BOOL)
            || bits_only && float
            || arith && of == Type::BOOL
            || matches!(k, Kind::Pow) && !float
        {
            return bad("an operation does not take values of the type");
        }
        let g = &mut *self.g;
        let t = match k {
            Kind::Neg => {
                let t = g.neg(x)?;
                self.fit(t, of)?
            }
            Kind::Float(op) => g.fast(*op, x)?,
            Kind::Trunc => {
                if float {
                    g.trunc(x)?
                } else {
                    x
                }
            }
            Kind::Cast(to) => self.cast(x, of, *to)?,
            Kind::Bitcast(to) => self.bitcast(x, of, *to)?,
            Kind::Add => {
                let t = g.add(x, y)?;
                self.fit(t, of)?
            }
            Kind::Mul => {
                let t = g.mul(x, y)?;
                self.fit(t, of)?
            }
            Kind::Max => {
                let (x, y) = (self.order(x, of)?, self.order(y, of)?);
                let t = self.g.maximum(x, y)?;
                self.order(t, of)?
            }
            Kind::Pow => {
                // A repeated exponent is applied by products where they
                // are as exact.
                let e = self.p.values[ins[1] as usize].number;
                let one = self.dims(y)?.numel() == 1;
                match e.filter(|_| one) {
                    Some(1.0) => x,
                    Some(2.0) => self.g.mul(x, x)?,
                    Some(-1.0) => self.g.recip(x)?,
                    _ => self.g.pow(x, y)?,
                }
            }
            Kind::Idiv => self.pick(of, EOp::DivZ, EOp::DivU, a)?,
            Kind::Imod => self.pick(of, EOp::RemZ, EOp::RemU, a)?,
            Kind::Shl => self.pick(of, EOp::Shl, EOp::Shl, a)?,
            Kind::Shr => self.pick(of, EOp::Shr, EOp::ShrU, a)?,
            Kind::And => g.bit_and(x, y)?,
            Kind::Or => g.bit_or(x, y)?,
            Kind::Xor => g.bit_xor(x, y)?,
            Kind::Less => {
                let (x, y) = (self.order(x, of)?, self.order(y, of)?);
                let t = self.g.less(x, y)?;
                self.g.cast(t, DType::I32)?
            }
            Kind::Equal => {
                let t = g.equal(x, y)?;
                g.cast(t, DType::I32)?
            }
            Kind::Where => {
                if of != Type::BOOL || !same(1..3) {
                    return bad("the operands of an operation have different types");
                }
                ranks(self, 3)?;
                self.g.select(x, y, a.at[2])?
            }
            Kind::Reduce(mode, axes) => self.reduce(x, of, *mode, axes)?,
            Kind::Reshape => {
                let s = self.declared(out)?;
                self.g.reshape(x, s.as_slice())?
            }
            Kind::Expand => {
                let s = self.declared(out)?;
                ranks_equal(self.dims(x)?.rank(), s.rank())?;
                self.g.expand(x, s.as_slice())?
            }
            Kind::Permute(p) => g.permute(x, p)?,
            Kind::Pad(pads, v) => self.pad(x, of, pads, *v)?,
            Kind::Shrink(begin, end) => {
                let s = self.dims(x)?;
                if begin.len() != s.rank() || end.len() != s.rank() {
                    return bad("a crop has the wrong number of sides");
                }
                let mut size = [0; MAX_RANK];
                for i in 0..s.rank() {
                    let to = end[i].unwrap_or(s[i]);
                    size[i] = to
                        .checked_sub(begin[i])
                        .filter(|_| to <= s[i])
                        .ok_or(StatError::BadModel("a crop does not lie in its input"))?;
                }
                self.g.shrink(x, begin, &size[..s.rank()])?
            }
            Kind::Gather(axis) => self.take(x, *axis, y)?,
            Kind::Scatter(axis) => {
                let new = a.at[2];
                let t = storage(of)?;
                let (x, new) = (self.g.cast(x, t)?, self.g.cast(new, t)?);
                if self.dims(x)?.numel() == 0 {
                    x
                } else {
                    self.g.put(x, *axis, y, new)?
                }
            }
            Kind::Const(v) => {
                let s = self.declared(out)?;
                let of = self.p.values[out as usize].of;
                check_size(DType::F32, s.as_slice(), self.limit)?;
                self.constant(*v, of, s.as_slice())?
            }
            Kind::Dequantize => g.cast(x, DType::F32)?,
            _ => return Ok(None),
        };
        Ok(Some(t))
    }

    /// The number `v` as a value of type `of`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn constant(&mut self, v: f64, of: Type, shape: &[usize]) -> Result<Lazy> {
        match of {
            Type::U32 => self.g.full_i32((v as u32).cast_signed(), shape),
            Type::F8_E4M3 | Type::F8_E5M2 => {
                let t = self.g.full(v as f32, shape)?;
                self.cast(t, Type::F32, of)
            }
            _ => self.g.rounded(v, storage(of)?, shape),
        }
    }

    fn cast(&mut self, x: Lazy, from: Type, to: Type) -> Result<Lazy> {
        let want = storage(to)?;
        if matches!(want, DType::Quant(_))
            || matches!(to, Type::Q4_0 | Type::MXFP4 | Type::AFFINE4_G64)
        {
            return bad("a cast to a block type");
        }
        let g = &mut *self.g;
        let float = is_float(from);
        if to == Type::BOOL {
            // NaN is not equal to 0 either.
            let zero = if float {
                g.scalar(0.0)?
            } else {
                g.full_i32(0, &[])?
            };
            let t = g.equal(x, zero)?;
            let t = g.cast(t, DType::I32)?;
            let one = g.full_i32(1, &[])?;
            return g.bit_xor(t, one);
        }
        if is_float(to) {
            let x = if float {
                x
            } else {
                let wide = matches!(from, Type::I32 | Type::U32 | Type::I64 | Type::U64);
                let op = match (from == Type::U32, wide && to != Type::F32) {
                    (true, true) => EOp::OddU,
                    (true, false) => EOp::ToFU,
                    (false, true) => EOp::OddI,
                    (false, false) => EOp::ToF,
                };
                g.map_to(op, x, DType::F32)?
            };
            return match to {
                Type::F8_E4M3 | Type::F8_E5M2 if from == to => Ok(x),
                Type::F8_E4M3 | Type::F8_E5M2 => {
                    let x = g.cast(x, DType::F32)?;
                    let op = if to == Type::F8_E4M3 {
                        EOp::RoundE4
                    } else {
                        EOp::RoundE5
                    };
                    g.map_to(op, x, DType::F32)
                }
                _ => g.cast(x, want),
            };
        }
        if !float {
            return self.fit(x, to);
        }
        // Toward zero, saturated, and 0 for NaN.
        let x = g.cast(x, DType::F32)?;
        if to == Type::U32 {
            return g.map_to(EOp::ToU, x, DType::I32);
        }
        let t = g.cast(x, DType::I32)?;
        let (lo, hi) = range(to);
        if (lo, hi) == (i32::MIN, i32::MAX) {
            return Ok(t);
        }
        let (lo, hi) = (g.full_i32(lo, &[])?, g.full_i32(hi, &[])?);
        let t = g.maximum(t, lo)?;
        g.minimum(t, hi)
    }

    fn bitcast(&mut self, x: Lazy, from: Type, to: Type) -> Result<Lazy> {
        let width = |t: Type| match t {
            Type::I8 | Type::U8 | Type::F8_E4M3 | Type::F8_E5M2 => 8,
            Type::I16 | Type::U16 | Type::BF16 | Type::F16 => 16,
            Type::I32 | Type::U32 | Type::F32 => 32,
            Type::I64 | Type::U64 => 64,
            _ => 0,
        };
        if from == to {
            return Ok(x);
        }
        if width(from) == 0 || width(from) != width(to) {
            return bad("a bitcast between types of different sizes");
        }
        let g = &mut *self.g;
        // The bits as an integer, then as the type.
        let bits = if is_float(from) {
            let x = g.cast(x, DType::F32)?;
            let (op, drop) = match from {
                Type::BF16 => (EOp::Widen, 16),
                Type::F16 => (EOp::BitsH, 0),
                Type::F8_E5M2 => (EOp::BitsH, 8),
                Type::F8_E4M3 => (EOp::BitsE4, 0),
                _ => (EOp::Widen, 0),
            };
            let b = g.map_to(op, x, DType::I32)?;
            if drop > 0 {
                let k = g.full_i32(drop, &[])?;
                g.shift_right(b, k)?
            } else {
                b
            }
        } else {
            x
        };
        if !is_float(to) {
            return self.fit(bits, to);
        }
        let (op, up) = match to {
            Type::BF16 => (EOp::Widen, 16),
            Type::F16 => (EOp::OfBitsH, 0),
            Type::F8_E5M2 => (EOp::OfBitsH, 8),
            Type::F8_E4M3 => (EOp::OfBitsE4, 0),
            _ => (EOp::Widen, 0),
        };
        let bits = if up > 0 {
            let k = g.full_i32(up, &[])?;
            g.shift_left(bits, k)?
        } else {
            bits
        };
        let x = g.map_to(op, bits, DType::F32)?;
        g.cast(x, storage(to)?)
    }

    fn reduce(&mut self, x: Lazy, of: Type, mode: Mode, axes: &[usize]) -> Result<Lazy> {
        let s = self.dims(x)?;
        let mut keep = s;
        for (i, &a) in axes.iter().enumerate() {
            if a >= s.rank() || axes[..i].contains(&a) {
                return bad("a reduction over an axis that is not there");
            }
            keep.set(a, 1);
        }
        if axes.is_empty() {
            return Ok(x);
        }
        match mode {
            Mode::Add => {
                let t = self.g.sum(x, axes)?;
                let t = self.g.reshape(t, keep.as_slice())?;
                self.fit(t, of)
            }
            Mode::Max => {
                let least = if of == Type::U32 || !is_float(of) {
                    range(of).0
                } else {
                    0
                };
                let empty = axes.iter().any(|&a| s[a] == 0);
                if empty && !is_float(of) && of != Type::U32 {
                    return self.g.full_i32(least, keep.as_slice());
                }
                let x = self.order(x, of)?;
                let t = self.g.max(x, axes)?;
                let t = self.g.reshape(t, keep.as_slice())?;
                self.order(t, of)
            }
            Mode::Mul => {
                let mut t = if is_float(of) {
                    self.g.cast(x, DType::F32)?
                } else {
                    x
                };
                for &a in axes {
                    t = self.product(t, a)?;
                }
                self.fit(t, of)
            }
        }
    }

    /// The product along axis `a`, which stays with size 1, by halves.
    fn product(&mut self, mut t: Lazy, a: usize) -> Result<Lazy> {
        let mut s = self.dims(t)?;
        let int = self.g.dtype(t)? == DType::I32;
        if s[a] == 0 {
            s.set(a, 1);
            return if int {
                self.g.full_i32(1, s.as_slice())
            } else {
                self.g.full(1.0, s.as_slice())
            };
        }
        while s[a] > 1 {
            let (n, h) = (s[a], s[a] / 2);
            let (mut from, mut size) = ([0; MAX_RANK], [0; MAX_RANK]);
            let r = s.rank();
            size[..r].copy_from_slice(s.as_slice());
            size[a] = h;
            let lo = self.g.shrink(t, &from[..r], &size[..r])?;
            from[a] = h;
            let hi = self.g.shrink(t, &from[..r], &size[..r])?;
            let mut m = self.g.mul(lo, hi)?;
            if n % 2 == 1 {
                (from[a], size[a]) = (n - 1, 1);
                let last = self.g.shrink(t, &from[..r], &size[..r])?;
                m = self.g.cat(&[m, last], a)?;
            }
            t = m;
            s = self.dims(t)?;
        }
        Ok(t)
    }

    pub(super) fn pad(&mut self, x: Lazy, of: Type, pads: &[usize], v: f64) -> Result<Lazy> {
        let s = self.dims(x)?;
        let r = s.rank();
        if pads.len() != 2 * r {
            return bad("a padding has the wrong number of sides");
        }
        let (mut from, mut size) = ([0; MAX_RANK], [0; MAX_RANK]);
        for i in 0..r {
            from[i] = pads[2 * i];
            size[i] = s[i]
                .checked_add(pads[2 * i])
                .and_then(|n| n.checked_add(pads[2 * i + 1]))
                .ok_or(StatError::MemoryBudget)?;
        }
        let t = storage(of)?;
        check_size(t, &size[..r], self.limit)?;
        let back = self.constant(v, of, &size[..r])?;
        if s.numel() == 0 {
            return Ok(back);
        }
        let (back, x) = (self.g.cast(back, t)?, self.g.cast(x, t)?);
        self.g.slice_scatter(back, x, &from[..r])
    }

    /// The slices of `t` at the positions `idx`.
    pub(super) fn take(&mut self, t: Lazy, axis: usize, idx: Lazy) -> Result<Lazy> {
        let s = self.dims(t)?;
        if s.as_slice().get(axis) == Some(&0) {
            // Nothing to read: every position is out of range.
            let i = self.dims(idx)?;
            let mut d = Vec::with_capacity(s.rank() + i.rank());
            d.extend_from_slice(&s.as_slice()[..axis]);
            d.extend_from_slice(i.as_slice());
            d.extend_from_slice(&s.as_slice()[axis + 1..]);
            return match self.g.dtype(t)? {
                DType::I32 => self.g.full_i32(0, &d),
                _ => self.g.full(0.0, &d),
            };
        }
        self.g.take(t, axis, idx)
    }
}

fn ranks_equal(expected: usize, found: usize) -> Result<()> {
    if expected == found {
        Ok(())
    } else {
        Err(StatError::DimensionMismatch { expected, found })
    }
}
