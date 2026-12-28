//! Trained models as `.mim` files, and back.
//!
//! A file holds the graph that computes the model's answers, so that
//! whatever runs `.mim` files runs the model, and its tables under the names
//! and with the shape that mimir gives them, so that the model itself can be
//! read again.

use super::tree::{json, Json};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::map::Map;
use crate::model::{file_error, written, Model};
use mim::graph::{AttrBuf, AttrValueBuf, Dim, GraphBuf, OpBuf, SymDimBuf, ValueBuf};
use mim::{DType, Opcode, SectionKind, ValueKind};
use std::path::Path;

/// The metadata key that holds the shape of a learned model as JSON, as
/// mimir writes it.
const SHAPE: &str = "mimir.shape";
/// The key for the shape of a model that mimir has no such kind of.
const OWN: &str = "ferrostat.shape";

/// The size of the first dimension of rows: as many as a run is given.
pub const ROWS: i64 = -1;

/// The number of a value of the graph.
pub type V = u32;

struct Table {
    name: String,
    of: DType,
    dims: Vec<u64>,
    data: Vec<u8>,
}

/// Builds the graph and the tables of a file.
pub struct Builder {
    graph: GraphBuf,
    tables: Vec<Table>,
    key: &'static str,
    shape: String,
}

const FULL: StatError = StatError::Unsupported("a model too large for a file of its graph");

pub fn int(v: usize) -> Result<i64> {
    i64::try_from(v).map_err(|_| FULL)
}

#[allow(clippy::cast_possible_truncation)]
fn single(v: f64) -> f32 {
    v as f32
}

fn attr(key: &str, value: AttrValueBuf) -> AttrBuf {
    AttrBuf {
        key: key.to_owned(),
        value,
    }
}

impl Builder {
    fn new() -> Self {
        let mut graph = GraphBuf::new();
        graph.sym_dims.push(SymDimBuf {
            name: "rows".to_owned(),
            bound: -1,
        });
        Self {
            graph,
            tables: Vec::new(),
            key: SHAPE,
            shape: String::new(),
        }
    }

    /// Sets the shape by which the model is read again: JSON.
    pub fn shape(&mut self, json: String) {
        self.shape = json;
    }

    /// Marks the model as one that mimir can run but not read again.
    pub fn own(&mut self) {
        self.key = OWN;
    }

    fn value(&mut self, name: &str, of: DType, shape: &[i64], kind: ValueKind) -> Result<V> {
        let id = u32::try_from(self.graph.values.len()).map_err(|_| FULL)?;
        self.graph.values.push(ValueBuf {
            name: name.to_owned(),
            dtype: of,
            shape: shape.iter().map(|&d| Dim(d)).collect(),
            kind,
            tensor: 0,
            zero_init: false,
        });
        Ok(id)
    }

    fn dims(&self, v: V) -> Vec<i64> {
        let v = self.graph.values.get(v as usize);
        v.map_or(Vec::new(), |v| v.shape.iter().map(|d| d.0).collect())
    }

    fn of(&self, v: V) -> DType {
        let v = self.graph.values.get(v as usize);
        v.map_or(DType::F32, |v| v.dtype)
    }

    fn main(&mut self) -> Result<&mut mim::graph::SubgraphBuf> {
        self.graph.subgraphs.first_mut().ok_or(FULL)
    }

    /// The rows given: `[rows, width]`.
    pub fn input(&mut self, width: usize) -> Result<V> {
        let v = self.value("input", DType::F32, &[ROWS, int(width)?], ValueKind::Input)?;
        self.main()?.inputs.push(v);
        Ok(v)
    }

    /// The pictures given: `[rows, height, width, colours]`.
    pub fn pictures(&mut self, [h, w, c]: [usize; 3]) -> Result<V> {
        let shape = [ROWS, int(h)?, int(w)?, int(c)?];
        let v = self.value("input", DType::F32, &shape, ValueKind::Input)?;
        self.main()?.inputs.push(v);
        Ok(v)
    }

    /// Names a computed value as an output. The first is the answer.
    pub fn output(&mut self, name: &str, v: V) -> Result<()> {
        // A value is an output once.
        let v = self.reshape(v, &self.dims(v))?;
        if let Some(o) = self.graph.values.get_mut(v as usize) {
            o.kind = ValueKind::Output;
            name.clone_into(&mut o.name);
        }
        self.main()?.outputs.push(v);
        Ok(())
    }

    /// The outputs of a classifier: logits, whose softmax gives the
    /// probabilities, as mimir's models answer, and the probabilities.
    pub fn classes(&mut self, logits: V) -> Result<()> {
        let axis = attr("axis", AttrValueBuf::Int(1));
        let p = self.call("softmax", &[logits], &self.dims(logits), vec![axis])?;
        self.output("output", logits)?;
        self.output("probabilities", p)
    }

    /// Those of a classifier of two classes, from the log-odds of the
    /// second.
    pub fn odds(&mut self, odds: V) -> Result<()> {
        let logits = self.pad(odds, &[0, 0, 1, 0], &[ROWS, 2])?;
        self.classes(logits)
    }

    /// Those of a classifier that computes the probabilities.
    pub fn shares(&mut self, p: V) -> Result<()> {
        let least = self.number(f64::from(f32::MIN_POSITIVE), 2)?;
        let held = self.two(Opcode::MAX, p, least)?;
        let logits = self.call("log", &[held], &self.dims(p), Vec::new())?;
        self.output("output", logits)?;
        self.output("probabilities", p)
    }

    fn table(&mut self, name: &str, of: DType, dims: &[usize], data: Vec<u8>) -> Result<V> {
        let shape = dims.iter().map(|&d| int(d)).collect::<Result<Vec<_>>>()?;
        let v = self.value(name, of, &shape, ValueKind::Weight)?;
        self.tables.push(Table {
            name: name.to_owned(),
            of,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data,
        });
        Ok(v)
    }

    /// A table of 32-bit floats.
    pub fn floats(
        &mut self,
        name: &str,
        dims: &[usize],
        data: impl IntoIterator<Item = f64>,
    ) -> Result<V> {
        let data = data.into_iter().flat_map(|v| single(v).to_le_bytes());
        self.table(name, DType::F32, dims, data.collect())
    }

    /// A table that the graph has no use for, but the model read again.
    pub fn keep(&mut self, name: &str, dims: &[usize], data: impl IntoIterator<Item = f64>) {
        let data = data.into_iter().flat_map(|v| single(v).to_le_bytes());
        self.tables.push(Table {
            name: name.to_owned(),
            of: DType::F32,
            dims: dims.iter().map(|&d| d as u64).collect(),
            data: data.collect(),
        });
    }

    /// A table of 32-bit integers.
    pub fn ints(
        &mut self,
        name: &str,
        dims: &[usize],
        data: impl IntoIterator<Item = i32>,
    ) -> Result<V> {
        let data = data.into_iter().flat_map(i32::to_le_bytes);
        self.table(name, DType::I32, dims, data.collect())
    }

    /// A table of 0 and 1.
    pub fn flags(&mut self, name: &str, dims: &[usize], data: Vec<u8>) -> Result<V> {
        self.table(name, DType::U8, dims, data)
    }

    /// An operation with one result.
    fn op(
        &mut self,
        opcode: Opcode,
        inputs: &[V],
        of: DType,
        shape: &[i64],
        attrs: Vec<AttrBuf>,
    ) -> Result<V> {
        let v = self.value("", of, shape, ValueKind::Intermediate)?;
        self.main()?.ops.push(OpBuf {
            opcode,
            inputs: inputs.to_vec(),
            outputs: vec![v],
            attrs,
        });
        Ok(v)
    }

    /// A call of version 1 of a composite of the standard library.
    pub fn call(
        &mut self,
        name: &str,
        inputs: &[V],
        shape: &[i64],
        attrs: Vec<AttrBuf>,
    ) -> Result<V> {
        let of = inputs.first().map_or(DType::F32, |&v| self.of(v));
        let mut all = vec![
            attr("name", AttrValueBuf::String(name.to_owned())),
            attr("version", AttrValueBuf::Int(1)),
        ];
        all.extend(attrs);
        self.op(Opcode::CALL, inputs, of, shape, all)
    }

    /// The `k` smallest of each row, smallest first, and where they are. The
    /// first of equal ones comes first.
    pub fn least(&mut self, a: V, k: usize) -> Result<(V, V)> {
        let shape = [ROWS, int(k)?];
        let v = self.value("", self.of(a), &shape, ValueKind::Intermediate)?;
        let at = self.value("", DType::I64, &shape, ValueKind::Intermediate)?;
        self.main()?.ops.push(OpBuf {
            opcode: Opcode::CALL,
            inputs: vec![a],
            outputs: vec![v, at],
            attrs: vec![
                attr("name", AttrValueBuf::String("top_k".to_owned())),
                attr("version", AttrValueBuf::Int(1)),
                attr("k", AttrValueBuf::Int(int(k)?)),
                attr("axis", AttrValueBuf::Int(1)),
                attr("largest", AttrValueBuf::Int(0)),
            ],
        });
        Ok((v, at))
    }

    /// `a` for every element.
    pub fn one(&mut self, opcode: Opcode, a: V) -> Result<V> {
        self.op(opcode, &[a], self.of(a), &self.dims(a), Vec::new())
    }

    fn wide(&self, of: &[V]) -> Vec<i64> {
        let mut out: Vec<i64> = Vec::new();
        for &v in of {
            let d = self.dims(v);
            if out.is_empty() {
                out = d;
            } else {
                for (o, d) in out.iter_mut().zip(d) {
                    if *o == 1 {
                        *o = d;
                    }
                }
            }
        }
        out
    }

    /// Of two values of one rank, dimensions of 1 repeated.
    pub fn two(&mut self, opcode: Opcode, a: V, b: V) -> Result<V> {
        let of = if matches!(opcode, Opcode::CMPLT | Opcode::CMPEQ) {
            DType::BOOL
        } else {
            self.of(a)
        };
        self.op(opcode, &[a, b], of, &self.wide(&[a, b]), Vec::new())
    }

    /// `a - b`.
    pub fn less(&mut self, a: V, b: V) -> Result<V> {
        let b = self.one(Opcode::NEG, b)?;
        self.two(Opcode::ADD, a, b)
    }

    /// `a` where `c`, else `b`.
    pub fn choose(&mut self, c: V, a: V, b: V) -> Result<V> {
        let shape = self.wide(&[c, a, b]);
        self.op(Opcode::WHERE, &[c, a, b], self.of(a), &shape, Vec::new())
    }

    pub fn cast(&mut self, a: V, to: DType) -> Result<V> {
        let attrs = vec![attr("to", AttrValueBuf::DType(to))];
        self.op(Opcode::CAST, &[a], to, &self.dims(a), attrs)
    }

    /// A number, of `rank` dimensions of 1.
    pub fn number(&mut self, v: f64, rank: usize) -> Result<V> {
        let attrs = vec![attr("value", AttrValueBuf::Float(v))];
        self.op(Opcode::CONST, &[], DType::F32, &vec![1; rank], attrs)
    }

    pub fn reshape(&mut self, a: V, shape: &[i64]) -> Result<V> {
        let attrs = vec![attr("shape", AttrValueBuf::Ints(shape.to_vec()))];
        self.op(Opcode::RESHAPE, &[a], self.of(a), shape, attrs)
    }

    /// Zeros around `a`: before and after in each dimension.
    pub fn pad(&mut self, a: V, pads: &[i64], shape: &[i64]) -> Result<V> {
        let attrs = vec![attr("pads", AttrValueBuf::Ints(pads.to_vec()))];
        self.op(Opcode::PAD, &[a], self.of(a), shape, attrs)
    }

    /// `from..to` of the first dimension of a table.
    pub fn part(&mut self, a: V, from: usize, to: usize) -> Result<V> {
        let mut shape = self.dims(a);
        let (from, to) = (int(from)?, int(to)?);
        let mut begin = vec![0; shape.len()];
        let mut end = shape.clone();
        if let (Some(b), Some(e), Some(d)) = (begin.first_mut(), end.first_mut(), shape.first_mut())
        {
            (*b, *e, *d) = (from, to, to - from);
        }
        let attrs = vec![
            attr("begin", AttrValueBuf::Ints(begin)),
            attr("end", AttrValueBuf::Ints(end)),
        ];
        self.op(Opcode::SHRINK, &[a], self.of(a), &shape, attrs)
    }

    /// `a` and then `b`, each `[.., rows]`.
    pub fn after(&mut self, a: V, b: V) -> Result<V> {
        let high = |b: &Self, v| b.dims(v).first().copied().unwrap_or(0);
        let (n, m) = (high(self, a), high(self, b));
        let shape = [n + m, ROWS];
        let a = self.pad(a, &[0, m, 0, 0], &shape)?;
        let b = self.pad(b, &[n, 0, 0, 0], &shape)?;
        self.two(Opcode::ADD, a, b)
    }

    /// All of `parts`, each `[.., rows]`, one after another.
    pub fn stack(&mut self, mut parts: Vec<V>) -> Result<V> {
        while parts.len() > 1 {
            let mut next = Vec::with_capacity(parts.len().div_ceil(2));
            for two in parts.chunks(2) {
                next.push(match *two {
                    [one, other] => self.after(one, other)?,
                    _ => two.first().copied().ok_or(FULL)?,
                });
            }
            parts = next;
        }
        parts.first().copied().ok_or(FULL)
    }

    /// `v` for every row, `[high, rows]`.
    pub fn fill(&mut self, v: f64, high: usize) -> Result<V> {
        let attrs = vec![attr("value", AttrValueBuf::Float(v))];
        let shape = [int(high)?, ROWS];
        self.op(Opcode::CONST, &[], DType::F32, &shape, attrs)
    }

    pub fn permute(&mut self, a: V, perm: &[i64]) -> Result<V> {
        let dims = self.dims(a);
        let shape: Vec<i64> = perm
            .iter()
            .filter_map(|&p| dims.get(usize::try_from(p).ok()?).copied())
            .collect();
        let attrs = vec![attr("perm", AttrValueBuf::Ints(perm.to_vec()))];
        self.op(Opcode::PERMUTE, &[a], self.of(a), &shape, attrs)
    }

    /// The slices of `table` along its first dimension at `at`.
    pub fn take(&mut self, table: V, at: V) -> Result<V> {
        let mut shape = self.dims(at);
        shape.extend(self.dims(table).iter().skip(1));
        let attrs = vec![attr("axis", AttrValueBuf::Int(0))];
        self.op(Opcode::GATHER, &[table, at], self.of(table), &shape, attrs)
    }

    /// The slices of `a` along `axis` at `at`, a list.
    pub fn along(&mut self, a: V, at: V, axis: usize) -> Result<V> {
        let mut shape = self.dims(a);
        if let (Some(d), Some(&n)) = (shape.get_mut(axis), self.dims(at).first()) {
            *d = n;
        }
        let attrs = vec![attr("axis", AttrValueBuf::Int(int(axis)?))];
        self.op(Opcode::GATHER, &[a, at], self.of(a), &shape, attrs)
    }

    /// The largest of every 2 × 2 of `[rows, channels, ..]`: `h` by `w` of
    /// them, from the first on.
    pub fn pooled(&mut self, a: V, [h, w]: [usize; 2]) -> Result<V> {
        let (h, w) = (int(h)?, int(w)?);
        let c = self.dims(a).get(1).copied().unwrap_or(0);
        let shape = [ROWS, c, h * 2, w * 2];
        let attrs = vec![
            attr("begin", AttrValueBuf::Ints(vec![0; 4])),
            attr("end", AttrValueBuf::Ints(shape.to_vec())),
        ];
        let v = self.op(Opcode::SHRINK, &[a], self.of(a), &shape, attrs)?;
        let v = self.reshape(v, &[ROWS, c, h, 2, w, 2])?;
        let v = self.reduce(v, true, 3)?;
        let v = self.reduce(v, true, 5)?;
        self.reshape(v, &[ROWS, c, h, w])
    }

    /// The sum or the largest along `axis`, which stays, with size 1.
    pub fn reduce(&mut self, a: V, max: bool, axis: usize) -> Result<V> {
        let mut shape = self.dims(a);
        if let Some(d) = shape.get_mut(axis) {
            *d = 1;
        }
        let mode = if max { "max" } else { "add" };
        let attrs = vec![
            attr("mode", AttrValueBuf::String(mode.to_owned())),
            attr("axes", AttrValueBuf::Ints(vec![int(axis)?])),
        ];
        self.op(Opcode::REDUCE, &[a], self.of(a), &shape, attrs)
    }

    /// The product of matrices, or of as many matrices each.
    pub fn product(&mut self, a: V, b: V) -> Result<V> {
        let mut shape = self.dims(a);
        if let (Some(o), Some(&k)) = (shape.last_mut(), self.dims(b).last()) {
            *o = k;
        }
        self.call("matmul", &[a, b], &shape, Vec::new())
    }

    fn write<T>(&self, to: impl FnOnce(&mut mim::Writer<'_>) -> Result<T>) -> Result<T> {
        // Tensors go into the file by name.
        let mut order: Vec<&Table> = self.tables.iter().collect();
        order.sort_by(|a, b| a.name.cmp(&b.name));
        let mut graph = self.graph.clone();
        for v in graph.values.iter_mut().filter(|v| v.kind.is_stored()) {
            let at = order.binary_search_by(|t| t.name.as_str().cmp(&v.name));
            v.tensor = u32::try_from(at.map_err(|_| FULL)?).map_err(|_| FULL)?;
        }
        let graph = graph.encode().map_err(file_error)?;
        let mut about = mim::Metadata::new();
        about.insert(self.key, mim::Value::String(self.shape.clone()));
        let about = about.encode().map_err(file_error)?;
        let mut w = mim::Writer::new();
        for t in order {
            w.add_tensor(&t.name, t.of, &t.dims, &t.data)
                .map_err(file_error)?;
        }
        w.add_section(SectionKind::GRAPH, true, &graph)
            .map_err(file_error)?;
        w.add_section(SectionKind::METADATA, false, &about)
            .map_err(file_error)?;
        to(&mut w)
    }
}

/// How a model computes its answers: what [`Export`] is made of.
pub trait Describe {
    fn describe(&self, b: &mut Builder) -> Result<()>;
}

/// Trained models that can be written as `.mim` files, which this crate's
/// [`Model`], mimir and other runtimes of the format run.
///
/// The file's graph takes `input`, rows of features of 32-bit floats, as
/// many as there are. Its first output, `output`, is what mimir's models of
/// the kind answer: the value of each row, `[rows, 1]`, or its logits,
/// `[rows, classes]`, whose softmax gives the probabilities. Classifiers
/// have those as a second output, `probabilities`, but for support vector
/// machines without them. Features that the model can miss may be NaN.
///
/// Files hold 32-bit numbers, so answers agree with the model's own to
/// about five digits.
///
/// The graph of trees asks every split of every tree for each row. A model
/// that [`Restore`] reads again follows each row down instead, and answers
/// far sooner.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Export, LinearRegression, Predict, Restore, FittedLinearRegression};
/// use ferrostat::model::{Feed, Model};
/// use ferrostat::map::Map;
///
/// # fn main() -> ferrostat::Result<()> {
/// let x = Matrix::from_rows(&[vec![0.0], vec![1.0], vec![2.0]])?;
/// let m = LinearRegression::new().fit(&x, &[1.0, 3.0, 5.0])?;
/// let file = Model::from_map(Map::from_bytes(&m.to_mim()?)?)?;
///
/// let mut run = file.session()?;
/// run.run(&[("input", Feed::Floats(&[10.0], &[1, 1]))])?;
/// assert!((run.floats("output")?[0] - 21.0).abs() < 1e-4);
///
/// let again = FittedLinearRegression::restore(&file)?;
/// assert!((again.predict(&x)?[2] - 5.0).abs() < 1e-5);
/// # Ok(())
/// # }
/// ```
pub trait Export: Describe {
    /// The bytes of a file of the model.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] if the format can't hold the model.
    fn to_mim(&self) -> Result<Vec<u8>> {
        let mut b = Builder::new();
        self.describe(&mut b)?;
        b.write(|w| w.to_vec().map_err(file_error))
    }

    /// Writes a file of the model: whole to a temporary one beside `path`,
    /// which then takes its place.
    ///
    /// # Errors
    ///
    /// Those of [`to_mim`](Self::to_mim), and [`StatError::Io`] if the file
    /// can't be written.
    fn save_mim(&self, path: impl AsRef<Path>) -> Result<()>
    where
        Self: Sized,
    {
        let mut b = Builder::new();
        self.describe(&mut b)?;
        b.write(|w| w.write_file(path).map_err(written))
    }
}

impl<T: Describe> Export for T {}

/// Trained models that can be read again from the files that [`Export`] or
/// mimir wrote, to answer faster than their graph does.
pub trait Restore: Sized {
    /// The model of a file.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file holds no such model, or one that
    /// is damaged.
    fn restore(model: &Model) -> Result<Self>;

    /// The model of the file at `path`.
    ///
    /// # Errors
    ///
    /// As [`Model::open`] and [`restore`](Self::restore).
    fn open_mim(path: impl AsRef<Path>) -> Result<Self> {
        Self::restore(&Model::from_map(Map::read(path)?)?)
    }
}

pub const OTHER: StatError = StatError::BadModel("the file holds another kind of model");
pub const DAMAGED: StatError = StatError::BadModel("the tables of the file form no model");

/// The tables of a file and the shape of its model.
pub struct Tables<'a> {
    file: mim::File<'a>,
    shape: Json,
}

impl<'a> Tables<'a> {
    /// Those of a file with a table called `name`.
    pub fn of(model: &'a Model, name: &str) -> Result<Self> {
        let t = Self::any(model)?;
        t.file.tensor(name).ok_or(OTHER)?;
        Ok(t)
    }

    /// Those of a file with the shape of a learned model.
    pub fn any(model: &'a Model) -> Result<Self> {
        let file = model.file()?;
        let shape = {
            let about = file.metadata().map_err(file_error)?;
            let text = about.get_str(SHAPE).or(about.get_str(OWN));
            let text = text.ok_or(OTHER)?;
            json(text.as_bytes()).map_err(|_| DAMAGED)?
        };
        Ok(Self { file, shape })
    }

    /// A number of the shape, at most 2³¹.
    pub fn size(&self, key: &str) -> Result<usize> {
        let v = self.shape.get(key).ok_or(DAMAGED)?.whole();
        v.filter(|&v| v <= 1 << 31).ok_or(DAMAGED)
    }

    /// A number of the shape, if it has it.
    pub fn number(&self, key: &str) -> Option<f64> {
        let v = self.shape.get(key)?.num();
        v.filter(|v| v.is_finite())
    }

    /// Whether the shape says so.
    pub fn is(&self, key: &str) -> bool {
        self.number(key).is_some_and(|v| v != 0.0)
    }

    pub fn text(&self, key: &str) -> &str {
        self.shape.get(key).and_then(Json::text).unwrap_or("")
    }

    /// Numbers of the shape, each at most 2³¹.
    pub fn sizes(&self, key: &str) -> Result<Vec<usize>> {
        let v = self.shape.get(key).ok_or(DAMAGED)?;
        let v = v.floats().map_err(|_| DAMAGED)?;
        if v.iter()
            .all(|&v| v >= 0.0 && v <= f64::from(1u32 << 31) && v.trunc() == v)
        {
            Ok(v.iter().map(|&v| v as usize).collect())
        } else {
            Err(DAMAGED)
        }
    }

    pub fn list(&self, key: &str) -> &[Json] {
        match self.shape.get(key) {
            Some(Json::Arr(a)) => a,
            _ => &[],
        }
    }

    /// How many elements a table has, if the file has it.
    pub fn len(&self, name: &str) -> Option<usize> {
        let t = self.file.tensor(name)?;
        let bytes = usize::try_from(t.dtype.block_bytes()).ok()?;
        self.file.tensor_data(&t).len().checked_div(bytes)
    }

    fn words(&self, name: &str, of: DType, len: usize) -> Result<&'a [[u8; 4]]> {
        let t = self.file.tensor(name).ok_or(DAMAGED)?;
        let (words, _) = self.file.tensor_data(&t).as_chunks::<4>();
        if t.dtype == of && words.len() == len {
            Ok(words)
        } else {
            Err(DAMAGED)
        }
    }

    /// The `len` numbers of a table, all finite.
    pub fn floats(&self, name: &str, len: usize) -> Result<Vec<f64>> {
        let words = self.words(name, DType::F32, len)?;
        let v: Vec<f64> = (words.iter().map(|w| f64::from(f32::from_le_bytes(*w)))).collect();
        if v.iter().all(|v| v.is_finite()) {
            Ok(v)
        } else {
            Err(DAMAGED)
        }
    }

    pub fn ints(&self, name: &str, len: usize) -> Result<Vec<i32>> {
        let words = self.words(name, DType::I32, len)?;
        Ok(words.iter().map(|w| i32::from_le_bytes(*w)).collect())
    }

    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        let len = rows.checked_mul(cols).ok_or(DAMAGED)?;
        Matrix::from_vec(rows, cols, self.floats(name, len)?)
    }
}

/// The largest 32-bit float that is at most `v`: rows of 32-bit floats fall
/// on the same side of both.
pub fn below(v: f64) -> f64 {
    let near = single(v);
    f64::from(if f64::from(near) > v {
        near.next_down()
    } else {
        near
    })
}

/// Rows times `weights`, `[outputs, features]`, plus `bias`, as mimir's
/// linear models are laid out.
pub fn linear(b: &mut Builder, weights: &Matrix, bias: &[f64], link: &str) -> Result<V> {
    let (k, d) = weights.shape();
    let classes = match link {
        "identity" => 0,
        "sigmoid" => 2,
        _ => k,
    };
    b.shape(format!(
        r#"{{"Features":{d},"Outputs":{k},"Classes":{classes},"Link":"{link}"}}"#
    ));
    let x = b.input(d)?;
    let w = b.floats("Weight", &[k, d], weights.as_slice().iter().copied())?;
    let bias = b.floats("Bias", &[1, k], bias.iter().copied())?;
    let fill = b.floats("Fill", &[1, d], (0..d).map(|_| 0.0))?;
    // A missing value counts as `Fill`.
    let there = b.two(Opcode::CMPEQ, x, x)?;
    let x = b.choose(there, x, fill)?;
    let y = b.product_turned(x, w)?;
    b.two(Opcode::ADD, y, bias)
}

/// The weights and biases of a file of [`linear`].
pub fn read_linear(model: &Model) -> Result<(Matrix, Vec<f64>, usize)> {
    let t = Tables::of(model, "Weight")?;
    if t.len("Fill").is_none() {
        return Err(OTHER);
    }
    let (d, k, classes) = (t.size("Features")?, t.size("Outputs")?, t.size("Classes")?);
    if d == 0 || k == 0 {
        return Err(DAMAGED);
    }
    Ok((t.matrix("Weight", k, d)?, t.floats("Bias", k)?, classes))
}

impl Builder {
    /// The product of rows and the transpose of a matrix.
    pub fn product_turned(&mut self, a: V, b: V) -> Result<V> {
        let b = self.permute(b, &[1, 0])?;
        self.product(a, b)
    }
}

/// Stands for the logarithm of 0 in a file, which 0 times is 0.
const NONE: f64 = -1e30;

/// A logarithm as a file holds it.
pub fn log(v: f64) -> f64 {
    v.max(NONE)
}

/// The logarithm that a file holds as `v`.
pub fn unlog(v: f64) -> f64 {
    if v <= f64::from(single(NONE)) {
        f64::NEG_INFINITY
    } else {
        v
    }
}

/// How the columns of rows are shifted and scaled before a model that mimir
/// trained compares them with its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaling {
    shift: Vec<f64>,
    by: Vec<f64>,
}

impl Scaling {
    /// That of the tables `Mean` and `Std`, unless it changes nothing.
    pub fn read(t: &Tables<'_>, d: usize) -> Result<Option<Self>> {
        let shift = t.floats("Mean", d)?;
        let by = t.floats("Std", d)?;
        if by.iter().any(|v| *v <= 0.0) {
            return Err(DAMAGED);
        }
        let plain = shift.iter().all(|v| *v == 0.0) && by.iter().all(|v| *v == 1.0);
        Ok((!plain).then_some(Self { shift, by }))
    }

    pub fn row(&self, row: &[f64]) -> Vec<f64> {
        let mut out = row.to_vec();
        self.fit(&mut out);
        out
    }

    /// What a missing value counts as.
    pub fn shift(&self) -> &[f64] {
        &self.shift
    }

    pub fn fit(&self, row: &mut [f64]) {
        for ((v, s), b) in row.iter_mut().zip(&self.shift).zip(&self.by) {
            *v = (*v - s) / b;
        }
    }

    /// The rows of `x`, or an error if they have other columns.
    pub fn rows(&self, x: &Matrix) -> Result<Matrix> {
        super::check_predict(x, self.by.len())?;
        let mut out = Matrix::try_zeros(x.rows(), x.cols())?;
        out.as_mut_slice().copy_from_slice(x.as_slice());
        for row in out.as_mut_slice().chunks_exact_mut(self.by.len()) {
            self.fit(row);
        }
        Ok(out)
    }

    /// Writes the tables, and scales `x` by them if they change anything.
    pub fn describe(of: Option<&Self>, b: &mut Builder, x: V, d: usize) -> Result<V> {
        let Some(s) = of else {
            b.keep("Mean", &[1, d], (0..d).map(|_| 0.0));
            b.keep("Std", &[1, d], (0..d).map(|_| 1.0));
            return Ok(x);
        };
        let mean = b.floats("Mean", &[1, d], s.shift.iter().copied())?;
        let std = b.floats("Std", &[1, d], s.by.iter().copied())?;
        let x = b.less(x, mean)?;
        let by = b.one(Opcode::RECIP, std)?;
        b.two(Opcode::MUL, x, by)
    }
}

/// The mean of the columns, as near as 32 bits have it: what rows are taken
/// less before they are multiplied, so that large columns lose no digits.
pub fn middle(x: &Matrix) -> Vec<f64> {
    let n = x.rows().max(1) as f64;
    let mut out = vec![0.0; x.cols()];
    for row in x.as_slice().chunks_exact(x.cols().max(1)) {
        for (o, v) in out.iter_mut().zip(row) {
            *o += v / n;
        }
    }
    out.iter_mut().for_each(|v| *v = f64::from(single(*v)));
    out
}

/// The squares of what each row is off the rows of `from`, `[k, d]`, times
/// those of `weights`, and summed: `[rows, k]`. One row of `from` after
/// another, as differences lose no digits and products would.
pub fn squares(b: &mut Builder, x: V, from: V, weights: V, k: usize) -> Result<V> {
    let x = b.permute(x, &[1, 0])?;
    let mut parts = Vec::with_capacity(k);
    for c in 0..k {
        let at = b.part(from, c, c + 1)?;
        let at = b.permute(at, &[1, 0])?;
        let off = b.less(x, at)?;
        let off = b.two(Opcode::MUL, off, off)?;
        let w = b.part(weights, c, c + 1)?;
        parts.push(b.product(w, off)?);
    }
    let all = b.stack(parts)?;
    b.permute(all, &[1, 0])
}
