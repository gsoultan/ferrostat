//! Apache Parquet files: the subset that data science tools write by
//! default (mimir's `io/parquet`), read a column chunk at a time so that
//! files of any size are read in little memory.
//!
//! Supported are flat schemas of required and optional columns of the
//! physical types BOOLEAN, INT32, INT64, FLOAT, DOUBLE, BYTE_ARRAY and
//! FIXED_LEN_BYTE_ARRAY; data pages V1 and V2; the PLAIN, RLE, dictionary,
//! DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and
//! BYTE_STREAM_SPLIT encodings; and no compression, Snappy, gzip and
//! Zstandard. A column is read by its physical type: what it stands for,
//! such as a date or a decimal, is in [`Column`] but not applied.
//!
//! Nested, INT96 and encrypted columns and other codecs are errors when
//! they are read. A malformed file is an error, whatever its bytes, and
//! memory follows the bytes there are, not the sizes the file declares.
//! There is no writer.
//!
//! ```no_run
//! use ferrostat::parquet::File;
//!
//! let file = File::open("train.parquet")?;
//! let price = file.column("price").ok_or(ferrostat::StatError::EmptyInput)?;
//! let mut buf = [0f32; 4096];
//! let mut sum = 0.0;
//! for g in 0..file.groups() {
//!     let mut r = file.numbers::<f32>(g, price)?;
//!     loop {
//!         let n = r.read(&mut buf)?;
//!         if n == 0 {
//!             break;
//!         }
//!         sum += buf[..n].iter().sum::<f32>();
//!     }
//! }
//! # Ok::<(), ferrostat::StatError>(())
//! ```

mod bits;
mod meta;
mod read;
mod thrift;

pub use read::{Number, Numbers, Strings};

use crate::error::{Result, StatError};
use meta::{Chunk, Footer};
use std::path::Path;
use std::sync::Arc;

pub(crate) const BAD: StatError = StatError::InvalidParameter("malformed Parquet file");

/// The physical type of a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    /// One bit.
    Boolean,
    /// 32-bit integers.
    Int32,
    /// 64-bit integers.
    Int64,
    /// 96-bit integers, an old form of timestamps, which are not read.
    Int96,
    /// `f32`.
    Float,
    /// `f64`.
    Double,
    /// Strings of bytes.
    ByteArray,
    /// Strings of bytes of one length.
    FixedLenByteArray,
}

/// A column: a leaf of the file's schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    /// Its path in the schema, `a.b` for `b` in the group `a`.
    pub name: String,
    /// The physical type.
    pub kind: Type,
    /// Whether values may be null.
    pub nullable: bool,
    /// Whether it is in a group or repeated, as the elements of a list
    /// are. Such a column cannot be read.
    pub nested: bool,
    /// Bytes per value of a [`Type::FixedLenByteArray`], otherwise 0.
    pub length: usize,
    /// What the values stand for: `"DECIMAL"`, `"DATE"`, `"TIME"`,
    /// `"TIMESTAMP"`, `"STRING"`, `"ENUM"`, `"UUID"`, `"JSON"`, `"BSON"`,
    /// `"INTERVAL"`, `"INT"`, `"UINT"`, `"LIST"`, `"MAP"`, `"FLOAT16"`, or
    /// `""`.
    pub logical: &'static str,
    /// The digits of a decimal.
    pub precision: u32,
    /// The digits of a decimal after the point: its value is the integer
    /// divided by `10^scale`.
    pub scale: u32,
}

/// Where a file's bytes are.
enum Bytes {
    Own(Vec<u8>),
    #[cfg(any(unix, windows))]
    Disk(std::fs::File),
    #[cfg(not(any(unix, windows)))]
    Disk(std::sync::Mutex<std::fs::File>),
}

impl Bytes {
    /// Fills `out` with the bytes from `at` on.
    fn read(&self, at: u64, out: &mut [u8]) -> Result<()> {
        match self {
            Bytes::Own(b) => {
                let at = usize::try_from(at).map_err(|_| BAD)?;
                let b = b.get(at..).and_then(|b| b.get(..out.len()));
                out.copy_from_slice(b.ok_or(BAD)?);
                Ok(())
            }
            #[cfg(unix)]
            Bytes::Disk(f) => {
                use std::os::unix::fs::FileExt;
                Ok(f.read_exact_at(out, at)?)
            }
            #[cfg(windows)]
            Bytes::Disk(f) => {
                use std::os::windows::fs::FileExt;
                let (mut at, mut out) = (at, out);
                while !out.is_empty() {
                    match f.seek_read(out, at) {
                        Ok(0) => return Err(StatError::Io(std::io::ErrorKind::UnexpectedEof)),
                        Ok(n) => {
                            out = &mut out[n..];
                            at += n as u64;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(e.into()),
                    }
                }
                Ok(())
            }
            #[cfg(not(any(unix, windows)))]
            Bytes::Disk(f) => {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = f.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                f.seek(SeekFrom::Start(at))?;
                Ok(f.read_exact(out)?)
            }
        }
    }
}

/// An open file. A clone is the same file, and may be read from another
/// thread at the same time.
#[derive(Clone)]
pub struct File(Arc<Inner>);

struct Inner {
    bytes: Bytes,
    footer: Footer,
}

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("File")
            .field("rows", &self.rows())
            .field("groups", &self.groups())
            .field("columns", &self.columns())
            .finish_non_exhaustive()
    }
}

impl File {
    /// Opens the file at `path` and reads its footer.
    ///
    /// # Errors
    ///
    /// [`StatError::Io`] if it cannot be read, and
    /// [`StatError::InvalidParameter`] if it is malformed or encrypted.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        #[cfg(not(any(unix, windows)))]
        let f = std::sync::Mutex::new(f);
        Self::new(Bytes::Disk(f), len)
    }

    /// Reads a file held in memory.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if it is malformed or encrypted.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let len = bytes.len() as u64;
        Self::new(Bytes::Own(bytes), len)
    }

    fn new(bytes: Bytes, len: u64) -> Result<Self> {
        if len < 12 {
            return Err(BAD);
        }
        let (mut head, mut tail) = ([0; 4], [0; 8]);
        bytes.read(0, &mut head)?;
        bytes.read(len - 8, &mut tail)?;
        let [a, b, c, d, magic @ ..] = tail;
        if &magic == b"PARE" {
            return Err(StatError::InvalidParameter("encrypted Parquet file"));
        }
        let n = u64::from(u32::from_le_bytes([a, b, c, d]));
        if &head != b"PAR1" || &magic != b"PAR1" || n > len - 12 {
            return Err(BAD);
        }
        let end = len - 8 - n;
        let mut footer = Vec::new();
        crate::codec::room(&mut footer, n as usize)?;
        footer.resize(n as usize, 0);
        bytes.read(end, &mut footer)?;
        let footer = Footer::read(&footer, end)?;
        Ok(Self(Arc::new(Inner { bytes, footer })))
    }

    /// The number of rows in the file.
    pub fn rows(&self) -> u64 {
        self.0.footer.rows
    }

    /// The number of row groups.
    pub fn groups(&self) -> usize {
        self.0.footer.groups.len()
    }

    /// The rows of a group: the first and how many there are. `None` if
    /// there is no such group.
    pub fn group(&self, group: usize) -> Option<(u64, u64)> {
        let g = self.0.footer.groups.get(group)?;
        Some((g.first, g.rows))
    }

    /// The columns, in the schema's order.
    pub fn columns(&self) -> &[Column] {
        &self.0.footer.columns
    }

    /// Which column has this name.
    pub fn column(&self, name: &str) -> Option<usize> {
        self.columns().iter().position(|c| c.name == name)
    }

    /// Names and values that the writer added, such as pandas' schema.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.0.footer.pairs
    }

    /// What wrote the file, as it says.
    pub fn created_by(&self) -> &str {
        &self.0.footer.writer
    }

    /// A reader of the numbers of a column in a row group.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if there is no such group or column,
    /// or the column does not hold numbers that `T` can, or is stored in a
    /// way that is not supported.
    pub fn numbers<T: Number>(&self, group: usize, column: usize) -> Result<Numbers<T>> {
        let mut r = Numbers::new();
        r.open(self, group, column)?;
        Ok(r)
    }

    /// A reader of the strings of a column in a row group.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if there is no such group or column,
    /// or the column does not hold strings, or is stored in a way that is
    /// not supported.
    pub fn strings(&self, group: usize, column: usize) -> Result<Strings> {
        let mut r = Strings::new();
        r.open(self, group, column)?;
        Ok(r)
    }

    fn chunk(&self, group: usize, column: usize) -> Result<(&Column, Chunk)> {
        const NONE: StatError = StatError::InvalidParameter("no such row group or column");
        let c = self.columns().get(column).ok_or(NONE)?;
        let g = self.0.footer.groups.get(group).ok_or(NONE)?;
        let chunk = *g.chunks.get(column).ok_or(NONE)?;
        match chunk.error {
            Some(e) => Err(e),
            None => Ok((c, chunk)),
        }
    }
}
