//! Weights by name: files that hold no graph, for networks on a tape.

use super::{file_error, Model};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use crate::tensor::{Float, Tape, Tensor, Var};
use mim::{DType as Type, Metadata, SectionKind, TensorInfo, Value};
use std::any::Any;
use std::borrow::Cow;
use std::path::Path;

/// How many elements are decoded at once, a multiple of all block sizes.
const PART: usize = 1024;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The error of writing a file.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn written(e: mim::Error) -> StatError {
    match e.code() {
        mim::Code::Io => StatError::Io(std::io::ErrorKind::Other),
        _ => file_error(e),
    }
}

const MATRIX: StatError = StatError::InvalidParameter("only matrices can be turned");

/// Writes the transpose of `a`, of `cols` columns, to `out`, a block of
/// both at a time.
fn turn<T: Float>(a: &[T], cols: usize, out: &mut [T]) {
    let rows = a.len() / cols.max(1);
    for r0 in (0..rows).step_by(16) {
        for c0 in (0..cols).step_by(16) {
            for r in r0..rows.min(r0 + 16) {
                for c in c0..cols.min(c0 + 16) {
                    out[c * rows + r] = a[r * cols + c];
                }
            }
        }
    }
}

struct Item<'a> {
    name: String,
    of: Type,
    dims: Vec<u64>,
    data: Cow<'a, [u8]>,
}

/// A `.mim` file of weights alone to be written. mimir reads such files
/// too, and [`Model::load`] reads them back.
///
/// ```
/// use ferrostat::model::{Model, Weights};
/// use ferrostat::nn::Linear;
/// use ferrostat::random::Rng;
/// use ferrostat::tensor::Tape;
///
/// let mut tape: Tape<f32> = Tape::new();
/// let net = Linear::new(&mut tape, 3, 2, &mut Rng::seed_from_u64(1))?;
/// let names = [("weight", net.weight)];
/// let path = std::env::temp_dir().join("ferrostat-doc-weights.mim");
/// Weights::new().params("head.", &tape, &names)?.save(&path)?;
///
/// Model::open(&path)?.load("head.", &mut tape, &names)?;
/// # std::fs::remove_file(path)?;
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Default)]
pub struct Weights<'a> {
    items: Vec<Item<'a>>,
    about: Metadata,
    half: bool,
    hash: bool,
}

impl std::fmt::Debug for Weights<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.items.iter().map(|i| i.name.as_str()).collect();
        f.debug_struct("Weights").field("names", &names).finish()
    }
}

impl<'a> Weights<'a> {
    /// A file without a tensor.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether tensors added from here on are written as `bfloat16`, in
    /// half the space of 32-bit floats and with 8 bits of precision.
    #[must_use]
    pub fn half(mut self, on: bool) -> Self {
        self.half = on;
        self
    }

    /// Whether the file has SHA-256 hashes, by which
    /// [`mim::File::verify_hashes`] finds damage. Every tensor is read
    /// twice then.
    #[must_use]
    pub fn hash(mut self, on: bool) -> Self {
        self.hash = on;
        self
    }

    /// Adds a text to the metadata, such as `general.name`.
    #[must_use]
    pub fn text(mut self, key: &str, value: &str) -> Self {
        self.about.insert(key, Value::String(value.to_owned()));
        self
    }

    /// Adds a tensor of shape `dims`, as the type of its elements.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if `data` is not of that shape.
    pub fn floats<T: Float>(mut self, name: &str, dims: &[usize], data: &[T]) -> Result<Self> {
        let n = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let n = n.ok_or(StatError::MemoryBudget)?;
        if n != data.len() {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: data.len(),
            });
        }
        let (of, data) = self.encode(data)?;
        self.push(name.to_owned(), of, dims, Cow::Owned(data));
        Ok(self)
    }

    /// Adds parameters of `tape` by their names, each after `prefix`.
    /// 32-bit floats are written from where they are, without a copy.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a variable that is not on
    /// `tape`.
    pub fn params<T: Float, S: AsRef<str>>(
        mut self,
        prefix: &str,
        tape: &'a Tape<T>,
        names: &[(S, Var)],
    ) -> Result<Self> {
        for (name, p) in names {
            let t = tape.value(*p)?;
            let single = (t as &dyn Any).downcast_ref::<Tensor<f32>>();
            let (of, data) = match single {
                Some(t) if cfg!(target_endian = "little") && !self.half => {
                    (Type::F32, Cow::Borrowed(bytes_of(t.data())))
                }
                _ => {
                    let (of, data) = self.encode(t.data())?;
                    (of, Cow::Owned(data))
                }
            };
            self.push(format!("{prefix}{}", name.as_ref()), of, t.dims(), data);
        }
        Ok(self)
    }

    /// Adds matrices with their axes swapped, as mimir and PyTorch hold the
    /// weight of a [`Linear`](crate::nn::Linear) layer: `[out, in]`.
    ///
    /// # Errors
    ///
    /// As [`params`](Weights::params), and [`StatError::InvalidParameter`]
    /// for a parameter that is not a matrix.
    pub fn turned<T: Float, S: AsRef<str>>(
        mut self,
        prefix: &str,
        tape: &Tape<T>,
        names: &[(S, Var)],
    ) -> Result<Self> {
        for (name, p) in names {
            let t = tape.value(*p)?;
            let &[r, c] = t.dims() else {
                return Err(MATRIX);
            };
            let mut v = Tensor::<T>::zeros(&[c, r])?;
            turn(t.data(), c, v.data_mut());
            let (of, data) = self.encode(v.data())?;
            let name = format!("{prefix}{}", name.as_ref());
            self.push(name, of, &[c, r], Cow::Owned(data));
        }
        Ok(self)
    }

    fn push(&mut self, name: String, of: Type, dims: &[usize], data: Cow<'a, [u8]>) {
        let dims = dims.iter().map(|&d| d as u64).collect();
        self.items.push(Item {
            name,
            of,
            dims,
            data,
        });
    }

    fn encode<T: Float>(&self, v: &[T]) -> Result<(Type, Vec<u8>)> {
        let double = std::mem::size_of::<T>() == 8;
        if T::DUAL {
            return Err(StatError::Unsupported("files of numbers with a tangent"));
        }
        let (of, size) = match (self.half, double) {
            (true, _) => (Type::BF16, 2),
            (_, true) => (Type::F64, 8),
            _ => (Type::F32, 4),
        };
        let mut out: Vec<u8> = Vec::new();
        let bytes = v.len().checked_mul(size).ok_or(StatError::MemoryBudget)?;
        out.try_reserve_exact(bytes)
            .map_err(|_| StatError::MemoryBudget)?;
        #[allow(clippy::cast_possible_truncation)]
        match of {
            Type::F64 => out.extend(v.iter().flat_map(|x| x.to_f64().to_le_bytes())),
            Type::F32 => out.extend(v.iter().flat_map(|x| (x.to_f64() as f32).to_le_bytes())),
            _ => out.extend(
                v.iter()
                    .flat_map(|x| mim::f32_to_bf16(x.to_f64() as f32).to_le_bytes()),
            ),
        }
        Ok((of, out))
    }

    /// Writes the file: whole to a temporary one beside `path`, which then
    /// takes its place, so that a crash leaves the old file or the new one.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if two tensors have one name, or a name is
    /// empty or too long, and [`StatError::Io`] if it cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let about = self.about.encode().map_err(file_error)?;
        let mut w = mim::Writer::new();
        w.hash(self.hash);
        for i in &self.items {
            w.add_tensor(&i.name, i.of, &i.dims, &i.data)
                .map_err(file_error)?;
        }
        if !self.about.0.is_empty() {
            w.add_section(SectionKind::METADATA, false, &about)
                .map_err(file_error)?;
        }
        w.write_file(path).map_err(written)
    }
}

fn is_float(t: Type) -> bool {
    t == Type::F64 || super::load::is_float(t)
}

fn find<'a>(f: &mim::File<'a>, name: &str) -> Result<TensorInfo<'a>> {
    let t = f.tensor(name);
    let t = t.ok_or(StatError::BadModel("the file has no tensor of a name"))?;
    if is_float(t.dtype) {
        Ok(t)
    } else {
        bad("a tensor to be read is not of floats")
    }
}

/// Decodes the elements of `t` to `out`, which has as many.
fn decode<T: Float>(f: &mim::File<'_>, t: &TensorInfo<'_>, out: &mut [T]) -> Result<()> {
    let data = f.tensor_data(t);
    if t.dtype == Type::F64 {
        for (o, b) in out.iter_mut().zip(data.as_chunks().0) {
            *o = T::from_f64(f64::from_le_bytes(*b));
        }
        return Ok(());
    }
    let (elems, bytes) = (t.dtype.block_elems(), t.dtype.block_bytes());
    #[allow(clippy::cast_possible_truncation)]
    let part = PART / (elems as usize).max(1) * bytes as usize;
    let mut buf = [0f32; PART];
    for (o, d) in out.chunks_mut(PART).zip(data.chunks(part.max(1))) {
        let buf = &mut buf[..o.len()];
        mim::dequantize(t.dtype, d, buf).map_err(file_error)?;
        for (o, &x) in o.iter_mut().zip(&*buf) {
            *o = T::from_f64(f64::from(x));
        }
    }
    Ok(())
}

/// Whether the shapes are the same but for dimensions of 1, so that their
/// elements are, too: `[c, 1, 1]` is how some layers hold `[c]`.
fn alike(file: &[u64], dims: &[usize]) -> bool {
    let a = file.iter().copied().filter(|&d| d != 1);
    a.eq(dims.iter().map(|&d| d as u64).filter(|&d| d != 1))
}

/// The weights of files with or without a graph.
impl Model {
    /// The names of the file's tensors, sorted.
    ///
    /// # Errors
    ///
    /// None in practice, as [`file`](Model::file).
    pub fn names(&self) -> Result<Vec<String>> {
        let f = self.file()?;
        let names = f.tensors().map(|t| t.name.to_owned()).collect();
        Ok(names)
    }

    /// The tensor of a name, decoded from whatever type of floats or
    /// blocks of quantized ones it has.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if there is none, or not one of floats.
    pub fn tensor<T: Float>(&self, name: &str) -> Result<Tensor<T>> {
        let f = self.file()?;
        let t = find(&f, name)?;
        #[allow(clippy::cast_possible_truncation)]
        let dims: Vec<usize> = t.shape.dims().iter().map(|&d| d as usize).collect();
        let mut v = Tensor::zeros(&dims)?;
        decode(&f, &t, v.data_mut())?;
        Ok(v)
    }

    /// Sets parameters of `tape` from the tensors of their names, each
    /// after `prefix`. Floats of another width and quantized ones are
    /// converted. Shapes have to be the same but for dimensions of 1. For
    /// the weights of linear layers in files of mimir or PyTorch there is
    /// [`load_turned`](Model::load_turned).
    ///
    /// Everything is checked before the first parameter changes, so that
    /// all change or none.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if a tensor is missing, not of floats or of
    /// another shape, and [`StatError::InvalidParameter`] if a variable is
    /// not a parameter of `tape`.
    pub fn load<T: Float, S: AsRef<str>>(
        &self,
        prefix: &str,
        tape: &mut Tape<T>,
        names: &[(S, Var)],
    ) -> Result<()> {
        self.fill(prefix, tape, names, false)
    }

    /// As [`load`](Model::load), for matrices that the file holds with
    /// their axes swapped, as files of mimir and PyTorch hold the weight of
    /// a [`Linear`](crate::nn::Linear) layer: `[out, in]`. A square one
    /// would load by either without an error, but only be right by one.
    ///
    /// # Errors
    ///
    /// As [`load`](Model::load), and for a parameter that is not a matrix.
    pub fn load_turned<T: Float, S: AsRef<str>>(
        &self,
        prefix: &str,
        tape: &mut Tape<T>,
        names: &[(S, Var)],
    ) -> Result<()> {
        self.fill(prefix, tape, names, true)
    }

    fn fill<T: Float, S: AsRef<str>>(
        &self,
        prefix: &str,
        tape: &mut Tape<T>,
        names: &[(S, Var)],
        turned: bool,
    ) -> Result<()> {
        let f = self.file()?;
        let mut found = Vec::with_capacity(names.len());
        let mut most = 0;
        for (name, p) in names {
            let t = find(&f, &format!("{prefix}{}", name.as_ref()))?;
            if !tape.is_param(*p) {
                return Err(StatError::InvalidParameter("not a parameter"));
            }
            let dims = tape.value(*p)?.dims();
            let fits = if turned {
                let &[r, c] = dims else {
                    return Err(MATRIX);
                };
                most = most.max(r * c);
                t.shape.dims() == [c as u64, r as u64]
            } else {
                alike(t.shape.dims(), dims)
            };
            if !fits {
                return bad("a tensor is not of the shape of its parameter");
            }
            found.push((t, *p));
        }
        let mut whole: Vec<T> = Vec::new();
        whole
            .try_reserve_exact(most)
            .map_err(|_| StatError::MemoryBudget)?;
        whole.resize(most, T::ZERO);
        for (t, p) in &found {
            let (v, _) = tape.param_mut(*p)?;
            if turned {
                let whole = &mut whole[..v.len()];
                decode(&f, t, whole)?;
                turn(whole, usize::try_from(t.shape.dims()[1]).unwrap_or(0), v);
            } else {
                decode(&f, t, v)?;
            }
        }
        Ok(())
    }
}
