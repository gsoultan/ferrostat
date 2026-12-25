//! Running models of `.mim` files.
//!
//! A [`Model`] is a file's graph and weights, read once and shared; the
//! `mim` crate checks the file. A [`Session`] runs the model on an
//! [`Engine`](crate::engine::Engine) of its own and holds the values of its
//! variables, such as the keys and values that a language model caches from
//! token to token.
//!
//! ```no_run
//! use ferrostat::model::{Feed, Model};
//!
//! # fn main() -> ferrostat::Result<()> {
//! let model = Model::open("model.mim")?;
//! let mut run = model.session()?;
//! run.run(&[("ids", Feed::Ints(&[1, 5, 7], &[1, 3]))])?;
//! let logits = run.floats("logits")?;
//! # Ok(())
//! # }
//! ```
//!
//! The first run with inputs of some shapes compiles the graph for them.
//! Later runs with the same shapes run the kernels alone, and allocate
//! nothing. A variable whose new value is its old one with a few slices
//! replaced is written in place.
//!
//! All primitives and standard composites of the format run, on every type
//! but `f64`. Integers and bools are held in 32 bits: a file whose 64-bit
//! integers do not fit is refused, and arithmetic on them wraps at 32 bits.
//! Results of narrower integers wrap at their own width.

mod import;
mod load;
pub(crate) mod parts;
mod run;
mod stdlib;
mod weights;

pub use import::{import, import_maps, ImportOptions};
pub use run::{Feed, Session};
pub use weights::Weights;

pub(crate) use load::{stored, Stored};
pub(crate) use weights::written;

use crate::error::{Result, StatError};
use crate::map::Map;
use load::Program;
use std::path::Path;
use std::sync::Arc;

pub(super) fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

/// The error of the `mim` crate as one of this crate.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn file_error(e: mim::Error) -> StatError {
    match e.code() {
        mim::Code::UnsupportedVersion => {
            StatError::Unsupported("another version of the file format")
        }
        c => StatError::BadModel(c.as_str()),
    }
}

/// One dimension of a declared shape.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Dim {
    /// A fixed size.
    Size(usize),
    /// A size that the inputs of a run give, the same wherever the name
    /// appears.
    Symbol {
        /// Its name.
        name: String,
        /// The largest size it may have.
        bound: Option<usize>,
    },
}

/// An input or output of a model as the file declares it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ValueInfo {
    /// Its name.
    pub name: String,
    /// The type of its elements.
    pub dtype: mim::DType,
    /// Its shape.
    pub shape: Vec<Dim>,
}

#[derive(Debug)]
struct Inner {
    map: Map,
    program: Option<Program>,
}

/// The graph and weights of a `.mim` file. A clone is the same model.
#[derive(Clone, Debug)]
pub struct Model(Arc<Inner>);

impl Model {
    /// Reads the model at `path` into memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the file cannot be read, and as
    /// [`from_map`](Model::from_map).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_map(Map::read(path)?)
    }

    /// The model of a file in memory. Weights of 32-bit and 16-bit floats
    /// and of the types with a kernel are read in place, so that a file
    /// mapped by [`Map::open`] is only read where it is used, and sessions
    /// share it. Others are decoded once.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged and
    /// [`StatError::Unsupported`] if it needs what is not implemented.
    pub fn from_map(map: Map) -> Result<Self> {
        let f = mim::File::parse(map.bytes()).map_err(file_error)?;
        let program = match f.section(mim::SectionKind::GRAPH) {
            None => None,
            Some(_) => {
                let g = f.graph().map_err(file_error)?;
                Some(Program::new(&map, &f, &g)?)
            }
        };
        Ok(Self(Arc::new(Inner { map, program })))
    }

    /// The inputs a run takes, in the order of the graph.
    #[must_use]
    pub fn inputs(&self) -> &[ValueInfo] {
        self.0.program.as_ref().map_or(&[], |p| &p.inputs)
    }

    /// The outputs a run computes, in the order of the graph.
    #[must_use]
    pub fn outputs(&self) -> &[ValueInfo] {
        self.0.program.as_ref().map_or(&[], |p| &p.outputs)
    }

    /// The checked file, for its tensors and metadata. It is checked again
    /// each time, which takes microseconds.
    ///
    /// # Errors
    ///
    /// None in practice: the file was read before.
    pub fn file(&self) -> Result<mim::File<'_>> {
        mim::File::parse(self.0.map.bytes()).map_err(file_error)
    }

    /// A session whose variables have their initial values. Sessions are
    /// independent and share the weights.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] if the file holds weights alone.
    pub fn session(&self) -> Result<Session> {
        Session::new(self.clone())
    }
}
