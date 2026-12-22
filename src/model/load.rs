//! Reading a graph into operations whose attributes are decoded and
//! checked, so that a run meets no malformed one.

use super::{bad, Dim, ValueInfo};
use crate::engine::{DType, EOp, Engine, Lazy, MAX_RANK};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::tensor::quant::QType;
use mim::graph::{Attr, Op as Row, Run};
use mim::{AttrValue, DType as Type, Graph, Opcode, ValueKind};
use std::ops::Range;

/// How deep bodies may run others, and how many operations a run may do but
/// for the iterations of loops: a damaged file could ask for any number.
const DEEPEST: usize = 64;
const MOST: u64 = 1 << 24;

/// The engine's type that holds elements of `t`: 8-bit floats and the
/// block types without a kernel are held decoded, integers and bools in 32
/// bits.
pub(super) fn storage(t: Type) -> Result<DType> {
    Ok(match t {
        Type::F32 | Type::F8_E4M3 | Type::F8_E5M2 => DType::F32,
        Type::Q4_0 | Type::MXFP4 | Type::AFFINE4_G64 => DType::F32,
        Type::F16 => DType::F16,
        Type::BF16 => DType::BF16,
        Type::Q8_0 => DType::Quant(QType::Q8_0),
        Type::Q4_K => DType::Quant(QType::Q4K),
        Type::Q6_K => DType::Quant(QType::Q6K),
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 => DType::I32,
        Type::I64 | Type::U64 | Type::BOOL => DType::I32,
        Type::F64 => return Err(StatError::Unsupported("the type f64")),
        _ => return Err(StatError::Unsupported("an unknown type")),
    })
}

pub(super) fn is_float(t: Type) -> bool {
    storage(t).is_ok_and(|d| d != DType::I32)
}

/// The least and largest values of an integer type that 32 bits hold.
pub(super) fn range(t: Type) -> (i32, i32) {
    match t {
        Type::BOOL => (0, 1),
        Type::I8 => (-128, 127),
        Type::U8 => (0, 255),
        Type::I16 => (-32_768, 32_767),
        Type::U16 => (0, 65_535),
        Type::U64 => (0, i32::MAX),
        _ => (i32::MIN, i32::MAX),
    }
}

/// The integer of position `i`.
pub(super) fn position(i: usize) -> Result<i32> {
    i32::try_from(i).map_err(|_| StatError::MemoryBudget)
}

/// A tensor of the file as the engine reads it.
#[derive(Clone, Debug)]
pub(crate) struct Stored {
    pub(crate) map: Map,
    pub(crate) at: usize,
    pub(crate) dtype: DType,
    pub(crate) shape: Vec<usize>,
}

impl Stored {
    /// The tensor on `g`, which reads it where it is.
    pub(crate) fn leaf(&self, g: &mut Engine) -> Result<Lazy> {
        g.mapped(&self.map, self.at, self.dtype, &self.shape)
    }

    pub(crate) fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The elements as they lie in the file.
    pub(crate) fn bytes(&self) -> Result<&[u8]> {
        let n = self.numel();
        let size = match self.dtype {
            DType::Quant(q) => q.bytes(n),
            DType::F16 | DType::BF16 => n.checked_mul(2),
            _ => n.checked_mul(4),
        };
        size.and_then(|n| self.map.bytes().get(self.at..self.at.checked_add(n)?))
            .ok_or(StatError::BadModel("a tensor does not lie in the file"))
    }

    /// The type as the format names it.
    pub(crate) fn file_type(&self) -> Type {
        match self.dtype {
            DType::F32 => Type::F32,
            DType::F16 => Type::F16,
            DType::BF16 => Type::BF16,
            DType::I32 => Type::I32,
            DType::Quant(QType::Q8_0) => Type::Q8_0,
            DType::Quant(QType::Q4K) => Type::Q4_K,
            DType::Quant(QType::Q6K) => Type::Q6_K,
        }
    }
}

#[derive(Debug)]
pub(super) enum Start {
    /// Computed, or given by the caller.
    None,
    Zero,
    Tensor(Stored),
}

#[derive(Debug)]
pub(super) struct Value {
    pub(super) of: Type,
    pub(super) shape: Vec<i64>,
    pub(super) kind: ValueKind,
    pub(super) start: Start,
    /// The one number that the value repeats, if a constant makes it.
    pub(super) number: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Add,
    Mul,
    Max,
}

/// An axis of a composite, which may count from the end.
pub(super) type Axis = i64;

#[derive(Clone, Copy, Debug)]
pub(super) struct Rope {
    pub(super) v2: bool,
    pub(super) theta: f64,
    pub(super) dims: Option<i64>,
    pub(super) interleaved: bool,
    pub(super) yarn: f64,
    pub(super) original: i64,
    pub(super) fast: f64,
    pub(super) slow: f64,
    pub(super) yarn_scale: Option<f64>,
    pub(super) scale: f64,
    pub(super) attn: f64,
}

/// What an operation computes.
#[derive(Debug)]
pub(super) enum Kind {
    // Primitives.
    Neg,
    Float(EOp),
    Trunc,
    Cast(Type),
    Bitcast(Type),
    Add,
    Mul,
    Max,
    Pow,
    Idiv,
    Imod,
    Shl,
    Shr,
    And,
    Or,
    Xor,
    Less,
    Equal,
    Where,
    Reduce(Mode, Vec<usize>),
    Reshape,
    Expand,
    Permute(Vec<usize>),
    Pad(Vec<usize>, f64),
    Shrink(Vec<usize>, Vec<Option<usize>>),
    Gather(usize),
    Scatter(usize),
    Const(f64),
    Dequantize,
    While(u32, u32),
    If(u32, u32),
    /// A composite of the model's own.
    Body(u32),
    // Composites of the standard library.
    MatMul,
    Linear,
    /// The length of the blocks activations may be rounded in.
    DequantMatMul(Option<usize>),
    Conv2d {
        strides: [usize; 2],
        dilations: [usize; 2],
        pads: [usize; 4],
        groups: usize,
    },
    Unary(EOp),
    Rsqrt,
    Glu(EOp),
    Softmax(bool, Axis),
    LayerNorm(Axis, f64),
    RmsNorm(Axis, f64),
    Mean(Vec<Axis>),
    Variance(Vec<Axis>, i64),
    CumSum {
        axis: Axis,
        reverse: bool,
        exclusive: bool,
    },
    Rope(Rope),
    Attention {
        v2: bool,
        scale: Option<f64>,
        causal: bool,
        heads: Option<i64>,
        softcap: f64,
    },
    Embedding,
    TopK {
        k: usize,
        axis: Axis,
        largest: bool,
    },
    ArgSort(Axis, bool),
}

#[derive(Debug)]
pub(super) struct Op {
    pub(super) kind: Kind,
    /// In `Program::args`.
    pub(super) ins: Range<usize>,
    pub(super) outs: Range<usize>,
}

/// A run of operations with its own inputs and outputs.
#[derive(Debug)]
pub(super) struct Body {
    pub(super) ops: Range<usize>,
    pub(super) ins: Range<usize>,
    pub(super) outs: Range<usize>,
    /// Values it reads that are made outside of it.
    pub(super) reads: Vec<u32>,
    /// Whether it reads values to know what to compute.
    pub(super) branches: bool,
}

#[derive(Debug)]
pub(super) struct Program {
    pub(super) values: Vec<Value>,
    pub(super) args: Vec<u32>,
    pub(super) ops: Vec<Op>,
    pub(super) bodies: Vec<Body>,
    /// Variables and the values they take after a run.
    pub(super) updates: Vec<(u32, u32)>,
    /// The bounds of the symbolic dimensions, or -1.
    pub(super) bounds: Vec<i64>,
    pub(super) inputs: Vec<ValueInfo>,
    pub(super) outputs: Vec<ValueInfo>,
}

/// The attributes of an operation: each is asked for by its name, and none
/// may be left over.
struct Attrs<'a> {
    list: Vec<(Attr<'a>, bool)>,
}

const ATTR: StatError = StatError::BadModel("an attribute has the wrong type or value");

impl<'a> Attrs<'a> {
    fn get(&mut self, key: &str) -> Option<AttrValue<'a>> {
        let a = self.list.iter_mut().find(|a| a.0.key == key)?;
        a.1 = true;
        Some(a.0.value)
    }

    fn int(&mut self, key: &str) -> Result<Option<i64>> {
        match self.get(key) {
            None => Ok(None),
            Some(AttrValue::Int(v)) => Ok(Some(v)),
            Some(_) => Err(ATTR),
        }
    }

    fn int_or(&mut self, key: &str, or: i64) -> Result<i64> {
        Ok(self.int(key)?.unwrap_or(or))
    }

    fn size(&mut self, key: &str) -> Result<usize> {
        let v = self.int(key)?.ok_or(ATTR)?;
        usize::try_from(v).map_err(|_| ATTR)
    }

    fn flag(&mut self, key: &str, or: bool) -> Result<bool> {
        match self.int(key)? {
            None => Ok(or),
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            Some(_) => Err(ATTR),
        }
    }

    /// A float, which may be written as an integer.
    #[allow(clippy::cast_precision_loss)]
    fn float(&mut self, key: &str) -> Result<Option<f64>> {
        match self.get(key) {
            None => Ok(None),
            Some(AttrValue::Float(v)) => Ok(Some(v)),
            Some(AttrValue::Int(v)) => Ok(Some(v as f64)),
            Some(_) => Err(ATTR),
        }
    }

    fn float_or(&mut self, key: &str, or: f64) -> Result<f64> {
        Ok(self.float(key)?.unwrap_or(or))
    }

    fn ints(&mut self, key: &str) -> Result<Option<Vec<i64>>> {
        match self.get(key) {
            None => Ok(None),
            Some(AttrValue::Ints(v)) => Ok(Some(v.iter().collect())),
            Some(_) => Err(ATTR),
        }
    }

    fn sizes(&mut self, key: &str) -> Result<Vec<usize>> {
        let v = self.ints(key)?.ok_or(ATTR)?;
        v.into_iter()
            .map(|v| usize::try_from(v).map_err(|_| ATTR))
            .collect()
    }

    fn sizes_or<const N: usize>(&mut self, key: &str, or: [usize; N]) -> Result<[usize; N]> {
        if self.list.iter().all(|a| a.0.key != key) {
            return Ok(or);
        }
        self.sizes(key)?.try_into().map_err(|_| ATTR)
    }

    fn string(&mut self, key: &str) -> Result<Option<&'a str>> {
        match self.get(key) {
            None => Ok(None),
            Some(AttrValue::String(v)) => Ok(Some(v)),
            Some(_) => Err(ATTR),
        }
    }

    fn dtype(&mut self, key: &str) -> Result<Type> {
        match self.get(key) {
            Some(AttrValue::DType(v)) => Ok(v),
            _ => Err(ATTR),
        }
    }

    fn body(&mut self, key: &str, bodies: usize) -> Result<u32> {
        match self.get(key) {
            Some(AttrValue::Subgraph(v)) if (v as usize) < bodies => Ok(v),
            _ => Err(ATTR),
        }
    }
}

/// How many inputs and outputs a kind takes.
fn arity(k: &Kind) -> (std::ops::RangeInclusive<usize>, usize) {
    match k {
        Kind::Const(_) => (0..=0, 1),
        Kind::Add | Kind::Mul | Kind::Max | Kind::Pow | Kind::Idiv | Kind::Imod => (2..=2, 1),
        Kind::Shl | Kind::Shr | Kind::And | Kind::Or | Kind::Xor => (2..=2, 1),
        Kind::Less | Kind::Equal | Kind::Gather(_) | Kind::Glu(_) => (2..=2, 1),
        Kind::MatMul | Kind::Embedding => (2..=2, 1),
        Kind::Where | Kind::Scatter(_) => (3..=3, 1),
        Kind::Linear | Kind::DequantMatMul(_) | Kind::Conv2d { .. } => (2..=3, 1),
        Kind::LayerNorm(..) => (2..=3, 1),
        Kind::RmsNorm(..) => (1..=2, 1),
        Kind::Rope(r) => (2..=2 + usize::from(r.v2), 1),
        Kind::Attention { .. } => (3..=5, 1),
        Kind::TopK { .. } => (1..=1, 2),
        // Checked against their bodies.
        Kind::While(..) | Kind::If(..) | Kind::Body(_) => (0..=usize::MAX, usize::MAX),
        _ => (1..=1, 1),
    }
}

/// Decodes a `call`: the composite.
fn call(a: &mut Attrs<'_>, g: &Graph<'_>) -> Result<Kind> {
    let name = a.string("name")?.ok_or(ATTR)?;
    let version = a.int("version")?.ok_or(ATTR)?;
    let last = -1;
    match (name, version) {
        ("matmul", 1) => Ok(Kind::MatMul),
        ("linear", 1) => Ok(Kind::Linear),
        ("dequant_matmul", 1) => Ok(Kind::DequantMatMul(None)),
        ("dequant_matmul_a8", 1) => Ok(Kind::DequantMatMul(Some(32))),
        ("dequant_matmul_a8", 2) => {
            let block = a.int_or("block", 32)?;
            if block != 32 && block != 256 {
                return Err(ATTR);
            }
            Ok(Kind::DequantMatMul(Some(block as usize)))
        }
        ("conv2d", 1) => Ok(Kind::Conv2d {
            strides: a.sizes_or("strides", [1; 2])?,
            dilations: a.sizes_or("dilations", [1; 2])?,
            pads: a.sizes_or("pads", [0; 4])?,
            groups: usize::try_from(a.int_or("groups", 1)?).map_err(|_| ATTR)?,
        }),
        ("sigmoid", 1) => Ok(Kind::Unary(EOp::Sigmoid)),
        ("tanh", 1) => Ok(Kind::Unary(EOp::Tanh)),
        ("erf", 1) => Ok(Kind::Unary(EOp::FastErf)),
        ("exp", 1) => Ok(Kind::Unary(EOp::Exp)),
        ("log", 1) => Ok(Kind::Unary(EOp::Ln)),
        ("cos", 1) => Ok(Kind::Unary(EOp::Cos)),
        ("rsqrt", 1) => Ok(Kind::Rsqrt),
        ("silu", 1) => Ok(Kind::Unary(EOp::Silu)),
        ("gelu_erf", 1) => Ok(Kind::Unary(EOp::Gelu)),
        ("gelu_tanh", 1) => Ok(Kind::Unary(EOp::GeluTanh)),
        ("swiglu", 1) => Ok(Kind::Glu(EOp::Silu)),
        ("geglu", 1) => match a.string("approximate")?.unwrap_or("none") {
            "none" => Ok(Kind::Glu(EOp::Gelu)),
            "tanh" => Ok(Kind::Glu(EOp::GeluTanh)),
            _ => Err(ATTR),
        },
        ("softmax", 1) => Ok(Kind::Softmax(false, a.int_or("axis", last)?)),
        ("log_softmax", 1) => Ok(Kind::Softmax(true, a.int_or("axis", last)?)),
        ("layer_norm", 1) => Ok(Kind::LayerNorm(
            a.int_or("axis", last)?,
            a.float_or("epsilon", 1e-5)?,
        )),
        ("rms_norm", 1) => Ok(Kind::RmsNorm(
            a.int_or("axis", last)?,
            a.float_or("epsilon", 1e-6)?,
        )),
        ("mean", 1) => Ok(Kind::Mean(a.ints("axes")?.ok_or(ATTR)?)),
        ("variance", 1) => Ok(Kind::Variance(
            a.ints("axes")?.ok_or(ATTR)?,
            a.int_or("correction", 0)?,
        )),
        ("cumsum", 1) => Ok(Kind::CumSum {
            axis: a.int("axis")?.ok_or(ATTR)?,
            reverse: a.flag("reverse", false)?,
            exclusive: a.flag("exclusive", false)?,
        }),
        ("rope", 1 | 2) => {
            let v2 = version == 2;
            let r = Rope {
                v2,
                theta: a.float_or("theta", 10_000.0)?,
                dims: a.int("rotary_dims")?,
                interleaved: a.flag("interleaved", false)?,
                yarn: a.float_or("yarn_factor", 1.0)?,
                original: a.int_or("yarn_original_context", 0)?,
                fast: a.float_or("yarn_beta_fast", 32.0)?,
                slow: a.float_or("yarn_beta_slow", 1.0)?,
                yarn_scale: a.float("yarn_attn_factor")?,
                scale: if v2 {
                    a.float_or("freq_scale", 1.0)?
                } else {
                    1.0
                },
                attn: if v2 {
                    a.float_or("attn_factor", 1.0)?
                } else {
                    1.0
                },
            };
            let yarn = r.yarn != 1.0;
            if !(r.scale > 0.0 && r.scale.is_finite() && r.attn.is_finite())
                || yarn && (r.original <= 0 || r.scale != 1.0)
            {
                return Err(ATTR);
            }
            Ok(Kind::Rope(r))
        }
        ("attention", 1 | 2) => Ok(Kind::Attention {
            v2: version == 2,
            scale: a.float("scale")?,
            causal: a.flag("causal", false)?,
            heads: a.int("num_kv_heads")?,
            softcap: a.float_or("softcap", 0.0)?,
        }),
        ("embedding", 1) => Ok(Kind::Embedding),
        ("top_k", 1) => Ok(Kind::TopK {
            k: a.size("k")?,
            axis: a.int_or("axis", last)?,
            largest: a.flag("largest", true)?,
        }),
        ("argsort", 1) => Ok(Kind::ArgSort(
            a.int_or("axis", last)?,
            a.flag("descending", false)?,
        )),
        _ => {
            let c = g
                .composites()
                .find(|c| c.name == name && i64::from(c.version) == version);
            let c = c.ok_or(StatError::Unsupported("an unknown composite"))?;
            Ok(Kind::Body(c.subgraph))
        }
    }
}

fn kind(op: &Row<'_>, g: &Graph<'_>, out: Option<Type>) -> Result<Kind> {
    let mut a = Attrs {
        list: op.attrs().map(|a| (a, false)).collect(),
    };
    let code = op.opcode();
    let bodies = g.num_subgraphs();
    let k = match code {
        Opcode::NEG => Kind::Neg,
        Opcode::RECIP => Kind::Float(EOp::Recip),
        Opcode::SQRT => Kind::Float(EOp::Sqrt),
        Opcode::EXP2 => Kind::Float(EOp::Exp2),
        Opcode::LOG2 => Kind::Float(EOp::Log2),
        Opcode::SIN => Kind::Float(EOp::Sin),
        Opcode::TRUNC => Kind::Trunc,
        Opcode::CAST => Kind::Cast(a.dtype("to")?),
        Opcode::BITCAST => Kind::Bitcast(a.dtype("to")?),
        Opcode::ADD => Kind::Add,
        Opcode::MUL => Kind::Mul,
        Opcode::MAX => Kind::Max,
        Opcode::POW => Kind::Pow,
        Opcode::IDIV => Kind::Idiv,
        Opcode::IMOD => Kind::Imod,
        Opcode::SHL => Kind::Shl,
        Opcode::SHR => Kind::Shr,
        Opcode::AND => Kind::And,
        Opcode::OR => Kind::Or,
        Opcode::XOR => Kind::Xor,
        Opcode::CMPLT => Kind::Less,
        Opcode::CMPEQ => Kind::Equal,
        Opcode::WHERE => Kind::Where,
        Opcode::REDUCE => {
            let mode = match a.string("mode")?.ok_or(ATTR)? {
                "add" => Mode::Add,
                "mul" => Mode::Mul,
                "max" => Mode::Max,
                _ => return Err(ATTR),
            };
            Kind::Reduce(mode, a.sizes("axes")?)
        }
        Opcode::RESHAPE => {
            // The declared shape of the output says the same.
            a.ints("shape")?;
            Kind::Reshape
        }
        Opcode::EXPAND => Kind::Expand,
        Opcode::PERMUTE => Kind::Permute(a.sizes("perm")?),
        Opcode::PAD => Kind::Pad(a.sizes("pads")?, a.float_or("value", 0.0)?),
        Opcode::SHRINK => {
            let end = a.ints("end")?.ok_or(ATTR)?;
            let end = end.into_iter().map(|e| match e {
                -1 => Ok(None),
                e => usize::try_from(e).map(Some).map_err(|_| ATTR),
            });
            Kind::Shrink(a.sizes("begin")?, end.collect::<Result<_>>()?)
        }
        Opcode::GATHER => Kind::Gather(a.size("axis")?),
        Opcode::SCATTER => Kind::Scatter(a.size("axis")?),
        Opcode::CONST => {
            let whole = matches!(a.get("value"), Some(AttrValue::Int(_)));
            let v = a.float("value")?.ok_or(ATTR)?;
            let t = out.ok_or(ATTR)?;
            if storage(t)? == DType::I32 {
                let (lo, hi) = range(t);
                let hi = if t == Type::U32 {
                    f64::from(u32::MAX)
                } else {
                    f64::from(hi)
                };
                let lo = if t == Type::U32 { 0.0 } else { f64::from(lo) };
                if v.trunc() != v || t == Type::BOOL && !(0.0..=1.0).contains(&v) {
                    return Err(ATTR);
                }
                if !(lo..=hi).contains(&v) {
                    return Err(match t {
                        Type::I64 | Type::U64 if whole => {
                            StatError::Unsupported("integers of more than 32 bits")
                        }
                        _ => ATTR,
                    });
                }
            }
            Kind::Const(v)
        }
        Opcode::DEQUANTIZE => Kind::Dequantize,
        Opcode::WHILE => Kind::While(a.body("cond", bodies)?, a.body("body", bodies)?),
        Opcode::IF => Kind::If(a.body("then", bodies)?, a.body("else", bodies)?),
        Opcode::CALL => {
            let k = call(&mut a, g)?;
            return done(&a, op, k);
        }
        _ => return Err(StatError::Unsupported("an unknown operation")),
    };
    done(&a, op, k)
}

/// Checks that no attribute is left and that the operation has the inputs
/// and outputs of its kind.
fn done(a: &Attrs<'_>, op: &Row<'_>, k: Kind) -> Result<Kind> {
    if a.list.iter().any(|a| !a.1) {
        return bad("an operation has an attribute it does not take");
    }
    let (ins, outs) = arity(&k);
    let fits =
        ins.contains(&op.inputs().len()) && (outs == usize::MAX || outs == op.outputs().len());
    if fits {
        Ok(k)
    } else {
        bad("an operation has the wrong number of inputs or outputs")
    }
}

/// Reads the tensor `t` of `f`, whose bytes are those of `map`: in place
/// if the engine holds its type, else decoded.
pub(crate) fn stored(map: &Map, f: &mim::File<'_>, t: &mim::TensorInfo<'_>) -> Result<Stored> {
    let dtype = storage(t.dtype)?;
    let shape: Vec<usize> = t.shape.dims().iter().map(|&d| d as usize).collect();
    if shape.len() > MAX_RANK {
        return Err(StatError::Unsupported("tensors of more than 8 dimensions"));
    }
    let data = f.tensor_data(t);
    let n = usize::try_from(t.shape.elems()).map_err(|_| StatError::MemoryBudget)?;
    let same = matches!(
        t.dtype,
        Type::F32 | Type::F16 | Type::BF16 | Type::Q8_0 | Type::Q4_K | Type::Q6_K | Type::I32
    );
    if same || n == 0 {
        // Where the weights lie in the file.
        let at = (data.as_ptr() as usize).checked_sub(map.bytes().as_ptr() as usize);
        let at = at.filter(|_| n > 0).unwrap_or(0);
        let map = map.clone();
        return Ok(Stored {
            map,
            at,
            dtype,
            shape,
        });
    }
    let mut words: Vec<f32> = Vec::new();
    if eighths(t.dtype, data, &mut words)? {
        return Ok(Stored {
            map: Map::from_words(words),
            at: 0,
            dtype: DType::Quant(QType::Q8_0),
            shape,
        });
    }
    words
        .try_reserve_exact(n)
        .map_err(|_| StatError::MemoryBudget)?;
    if dtype == DType::F32 {
        words.resize(n, 0.0);
        let threads = looma::current_num_threads();
        mim::dequantize_par(t.dtype, data, &mut words, threads).map_err(super::file_error)?;
    } else {
        ints(t.dtype, data, &mut words)?;
    }
    let map = Map::from_words(words);
    Ok(Stored {
        map,
        at: 0,
        dtype,
        shape,
    })
}

/// Writes blocks of 4-bit numbers of one scale, which `data` holds as `t`,
/// as the same numbers in 8 bits, for which there is a kernel. Returns
/// whether it could.
fn eighths(t: Type, data: &[u8], words: &mut Vec<f32>) -> Result<bool> {
    // Twice the values of E2M1.
    const HALVES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let scales = |d: &[u8]| {
        let (b, _) = d.as_chunks::<17>();
        b.iter().all(|b| (104..=143).contains(&b[0]))
    };
    let size = match t {
        Type::Q4_0 => 18,
        // Where the scale is one of the 16-bit floats.
        Type::MXFP4 if scales(data) => 17,
        _ => return Ok(false),
    };
    let n = data.len() / size * 34;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| StatError::MemoryBudget)?;
    for b in data.chunks_exact(size) {
        let (head, q) = b.split_at(size - 16);
        if let &[lo, hi] = head {
            out.extend_from_slice(&[lo, hi]);
        } else {
            let d = 2f32.powi(i32::from(b[0]) - 128);
            out.extend_from_slice(&mim::f32_to_f16(d).to_le_bytes());
        }
        let value = |n: u8| match t {
            Type::Q4_0 => n.wrapping_sub(8),
            _ => HALVES[usize::from(n)].cast_unsigned(),
        };
        out.extend(q.iter().map(|&q| value(q & 15)));
        out.extend(q.iter().map(|&q| value(q >> 4)));
    }
    words
        .try_reserve_exact(n.div_ceil(4))
        .map_err(|_| StatError::MemoryBudget)?;
    let word = |c: &[u8]| {
        let mut w = [0; 4];
        w[..c.len()].copy_from_slice(c);
        f32::from_le_bytes(w)
    };
    words.extend(out.chunks(4).map(word));
    Ok(true)
}

/// Appends the integers or bools of `b` as the bits of `i32`s.
fn ints(t: Type, b: &[u8], out: &mut Vec<f32>) -> Result<()> {
    const WIDE: StatError = StatError::Unsupported("integers of more than 32 bits");
    let mut push = |v: i32| out.push(f32::from_bits(v.cast_unsigned()));
    match t {
        Type::I8 => b.iter().for_each(|&b| push(i32::from(b.cast_signed()))),
        Type::U8 => b.iter().for_each(|&b| push(i32::from(b))),
        Type::BOOL => b.iter().for_each(|&b| push(i32::from(b != 0))),
        Type::I16 => {
            let (c, _) = b.as_chunks();
            c.iter()
                .for_each(|&b| push(i32::from(i16::from_le_bytes(b))));
        }
        Type::U16 => {
            let (c, _) = b.as_chunks();
            c.iter()
                .for_each(|&b| push(i32::from(u16::from_le_bytes(b))));
        }
        Type::U32 => {
            let (c, _) = b.as_chunks();
            c.iter().for_each(|&b| push(i32::from_le_bytes(b)));
        }
        Type::I64 | Type::U64 => {
            for &b in b.as_chunks().0 {
                let v = if t == Type::I64 {
                    i32::try_from(i64::from_le_bytes(b))
                } else {
                    i32::try_from(u64::from_le_bytes(b))
                };
                push(v.map_err(|_| WIDE)?);
            }
        }
        _ => return bad("a tensor has an unexpected type"),
    }
    Ok(())
}

impl Program {
    pub(super) fn new(map: &Map, f: &mim::File<'_>, g: &Graph<'_>) -> Result<Self> {
        let bounds: Vec<i64> = g.sym_dims().map(|d| d.bound).collect();
        let mut values = Vec::with_capacity(g.num_values());
        for v in g.values() {
            storage(v.dtype)?;
            if v.shape.len() > MAX_RANK {
                return Err(StatError::Unsupported("values of more than 8 dimensions"));
            }
            let start = if v.zero_init {
                Start::Zero
            } else if v.kind.is_stored() {
                let t = f.tensor_at(v.tensor as usize);
                let t = t.ok_or(StatError::BadModel("a value refers to no tensor"))?;
                Start::Tensor(stored(map, f, &t)?)
            } else {
                Start::None
            };
            values.push(Value {
                of: v.dtype,
                shape: v.shape.iter().collect(),
                kind: v.kind,
                start,
                number: None,
            });
        }
        let mut p = Self {
            values,
            args: Vec::new(),
            ops: Vec::new(),
            bodies: Vec::new(),
            updates: g.updates().map(|u| (u.variable, u.value)).collect(),
            bounds,
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        for b in g.subgraphs() {
            let ins = p.list(b.inputs());
            let outs = p.list(b.outputs());
            let from = p.ops.len();
            for op in b.ops() {
                let first = op.outputs().get(0).and_then(|v| g.value(v as usize));
                let kind = kind(&op, g, first.map(|v| v.dtype))?;
                let (ins, outs) = (p.list(op.inputs()), p.list(op.outputs()));
                p.number(&kind, &ins, &outs);
                p.ops.push(Op { kind, ins, outs });
            }
            p.bodies.push(Body {
                ops: from..p.ops.len(),
                ins,
                outs,
                reads: Vec::new(),
                branches: false,
            });
        }
        p.check_calls()?;
        let main = g.main().ok_or(StatError::BadModel("the graph is empty"))?;
        (p.inputs, p.outputs) = (infos(g, main.inputs()), infos(g, main.outputs()));
        Ok(p)
    }

    fn list(&mut self, r: Run<'_>) -> Range<usize> {
        let at = self.args.len();
        self.args.extend(r.iter());
        at..self.args.len()
    }

    /// Notes the number that the output of an operation repeats.
    fn number(&mut self, k: &Kind, ins: &Range<usize>, outs: &Range<usize>) {
        let v = match k {
            Kind::Const(v) => Some(*v),
            Kind::Reshape | Kind::Expand => {
                let v = self.args[ins.clone()].first();
                v.and_then(|&v| self.values[v as usize].number)
            }
            _ => None,
        };
        if let Some(&o) = self.args[outs.clone()].first() {
            self.values[o as usize].number = v;
        }
    }

    pub(super) fn values_of(&self, r: &Range<usize>) -> &[u32] {
        &self.args[r.clone()]
    }

    /// The bodies an operation runs.
    fn runs(k: &Kind) -> [Option<u32>; 2] {
        match *k {
            Kind::While(a, b) | Kind::If(a, b) => [Some(a), Some(b)],
            Kind::Body(a) => [Some(a), None],
            _ => [None; 2],
        }
    }

    /// Checks the operations that run bodies against them, and finds what
    /// each body reads from outside and whether it branches.
    fn check_calls(&mut self) -> Result<()> {
        const SHAPE: StatError =
            StatError::BadModel("an operation does not fit the body that it runs");
        for op in &self.ops {
            let (i, o) = (op.ins.len(), op.outs.len());
            let body = |b: u32| &self.bodies[b as usize];
            let fits = match op.kind {
                Kind::While(c, b) => {
                    i == o
                        && (body(c).ins.len(), body(c).outs.len()) == (i, 1)
                        && (body(b).ins.len(), body(b).outs.len()) == (i, i)
                }
                Kind::If(a, b) => [a, b]
                    .iter()
                    .all(|&b| i == body(b).ins.len() + 1 && o == body(b).outs.len()),
                Kind::Body(b) => (body(b).ins.len(), body(b).outs.len()) == (i, o),
                _ => true,
            };
            if !fits {
                return Err(SHAPE);
            }
        }
        // Each body after those it runs.
        let n = self.bodies.len();
        let (mut depth, mut work) = (vec![0usize; n], vec![0u64; n]);
        let mut stamp = vec![(0u32, 0u32); self.values.len()];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for root in 0..n {
            if depth[root] > 0 {
                continue;
            }
            stack.push((root, self.bodies[root].ops.start));
            'body: while let Some((b, at)) = stack.pop() {
                if stack.len() > DEEPEST {
                    return Err(StatError::Unsupported("composites nested that deep"));
                }
                for i in at..self.bodies[b].ops.end {
                    let runs = Self::runs(&self.ops[i].kind);
                    let next = runs.into_iter().flatten().find(|&x| depth[x as usize] == 0);
                    if let Some(x) = next {
                        if x as usize == b || stack.iter().any(|s| s.0 == x as usize) {
                            return bad("bodies run each other in a circle");
                        }
                        stack.push((b, i));
                        stack.push((x as usize, self.bodies[x as usize].ops.start));
                        continue 'body;
                    }
                }
                self.settle(b, &mut depth, &mut work, &mut stamp)?;
            }
        }
        Ok(())
    }

    /// Fills in what body `b` reads, whether it branches, how deep it runs
    /// others and how many operations it does, from those that it runs.
    /// `stamp` holds the last body, from 1, that made or read each value.
    fn settle(
        &mut self,
        b: usize,
        depth: &mut [usize],
        work: &mut [u64],
        stamp: &mut [(u32, u32)],
    ) -> Result<()> {
        let id = b as u32 + 1;
        let (mut reads, mut branches) = (Vec::new(), false);
        let (mut deep, mut total) = (1, 0u64);
        for &v in self.values_of(&self.bodies[b].ins) {
            stamp[v as usize].0 = id;
        }
        let mut read = |v: u32, stamp: &mut [(u32, u32)]| {
            let s = &mut stamp[v as usize];
            if s.0 != id && s.1 != id && !self.values[v as usize].kind.is_stored() {
                s.1 = id;
                reads.push(v);
            }
        };
        for op in &self.ops[self.bodies[b].ops.clone()] {
            for &v in self.values_of(&op.ins) {
                read(v, stamp);
            }
            branches |= matches!(op.kind, Kind::While(..) | Kind::If(..));
            total = total.saturating_add(1);
            for x in Self::runs(&op.kind).into_iter().flatten() {
                deep = deep.max(depth[x as usize] + 1);
                total = total.saturating_add(work[x as usize]);
                let x = &self.bodies[x as usize];
                branches |= x.branches;
                for &v in &x.reads {
                    read(v, stamp);
                }
            }
            for &v in self.values_of(&op.outs) {
                stamp[v as usize].0 = id;
            }
        }
        for &v in self.values_of(&self.bodies[b].outs) {
            read(v, stamp);
        }
        if deep > DEEPEST {
            return Err(StatError::Unsupported("composites nested that deep"));
        }
        if total > MOST {
            return Err(StatError::Unsupported("that many operations"));
        }
        (depth[b], work[b]) = (deep, total);
        (self.bodies[b].reads, self.bodies[b].branches) = (reads, branches);
        Ok(())
    }
}

fn infos(g: &Graph<'_>, r: Run<'_>) -> Vec<ValueInfo> {
    r.iter()
        .filter_map(|v| g.value(v as usize))
        .map(|v| ValueInfo {
            name: v.name.to_owned(),
            dtype: v.dtype,
            shape: v
                .shape
                .dims()
                .map(|d| match d.sym_index().and_then(|i| g.sym_dims().nth(i)) {
                    Some(s) => Dim::Symbol {
                        name: s.name.to_owned(),
                        bound: usize::try_from(s.bound).ok(),
                    },
                    None => Dim::Size(d.0 as usize),
                })
                .collect(),
        })
        .collect()
}
