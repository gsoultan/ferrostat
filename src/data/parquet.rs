use super::csv::Index;
use super::{Classes, Rows, Source};
use crate::error::{Result, StatError};
use crate::parquet::{Column, File, Numbers, Strings, Type};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

/// How many files that were read stay open.
const OPEN: usize = 8;
/// The bytes of examples that a column at a time is written to, which
/// should stay in a core's cache.
const BLOCK: usize = 256 << 10;

/// A row group of a file.
#[derive(Debug, Clone, Copy)]
struct Shard {
    file: usize,
    group: usize,
    /// Its first row in the file.
    first: u64,
}

/// What tells that a file is still the same.
type Stamp = (u64, Option<SystemTime>);

#[derive(Debug)]
struct Inner {
    files: Vec<(PathBuf, Stamp)>,
    shards: Vec<Shard>,
    columns: Vec<Column>,
    /// What the integers of a decimal are divided by, 0 for other columns.
    divisors: Vec<f64>,
    target: usize,
    classes: Option<Index>,
    /// Files that were read last, the last one at the end.
    open: Mutex<Vec<(usize, File)>>,
}

/// Parquet files, a shard for each of their row groups. They all have the
/// same columns: one is the target, and the others are the features.
///
/// Booleans are read as 0 and 1, decimals as their values and dates and
/// times as their integers. A null is a [`StatError::BadData`] that says
/// where, as is a class that is not known.
#[derive(Debug, Clone)]
pub struct ParquetShards(Arc<Inner>);

fn stamp(path: &PathBuf) -> Result<Stamp> {
    let m = std::fs::metadata(path)?;
    Ok((m.len(), m.modified().ok()))
}

fn number(c: &Column) -> bool {
    use Type::{Boolean, Double, Float, Int32, Int64};
    matches!(c.kind, Boolean | Int32 | Int64 | Float | Double)
}

fn divisor(c: &Column) -> f64 {
    if c.logical == "DECIMAL" && c.scale > 0 && matches!(c.kind, Type::Int32 | Type::Int64) {
        10f64.powi(c.scale.cast_signed())
    } else {
        0.0
    }
}

impl ParquetShards {
    /// The files at `paths` with the column named `target` as target:
    /// numbers, or strings if `classes` are named.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without files or row groups,
    /// [`StatError::Io`] if a file cannot be read,
    /// [`StatError::InvalidParameter`] if one is malformed, has other
    /// columns than the first or some that cannot be used.
    pub fn new<P: Into<PathBuf>>(
        paths: impl IntoIterator<Item = P>,
        target: &str,
        classes: &Classes,
    ) -> Result<Self> {
        let classes = classes.index()?;
        let mut s = Inner {
            files: Vec::new(),
            shards: Vec::new(),
            columns: Vec::new(),
            divisors: Vec::new(),
            target: 0,
            classes,
            open: Mutex::new(Vec::new()),
        };
        for path in paths {
            let path = path.into();
            let stamp = stamp(&path)?;
            let f = File::open(&path)?;
            if s.files.is_empty() {
                s.describe(&f, target)?;
            } else if !s.same(&f) {
                return Err(StatError::InvalidParameter(
                    "a Parquet file has other columns than the first",
                ));
            }
            for group in 0..f.groups() {
                let (first, _) = f.group(group).unwrap_or_default();
                s.shards.push(Shard {
                    file: s.files.len(),
                    group,
                    first,
                });
            }
            s.files.push((path, stamp));
        }
        if s.shards.is_empty() {
            return Err(StatError::EmptyInput);
        }
        Ok(Self(Arc::new(s)))
    }

    /// The names of the features.
    pub fn names(&self) -> Vec<&str> {
        let s = &*self.0;
        let all = s.columns.iter().enumerate();
        all.filter(|(i, _)| *i != s.target)
            .map(|(_, c)| c.name.as_str())
            .collect()
    }
}

impl Inner {
    fn describe(&mut self, f: &File, target: &str) -> Result<()> {
        let bad = |s| Err(StatError::InvalidParameter(s));
        self.columns = f.columns().to_vec();
        let Some(at) = f.column(target) else {
            return bad("there is no column with the name of the target");
        };
        self.target = at;
        if self.columns.len() < 2 {
            return bad("there is no column besides the target");
        }
        for (i, c) in self.columns.iter().enumerate() {
            let named = i == at && self.classes.is_some();
            if c.nested {
                return bad("nested Parquet columns cannot be read");
            }
            if named && !matches!(c.kind, Type::ByteArray | Type::FixedLenByteArray) {
                return bad("classes were named for a target that is not of strings");
            }
            if !named && !number(c) {
                return bad("a Parquet column is not of numbers, or its classes are not named");
            }
        }
        self.divisors = self.columns.iter().map(divisor).collect();
        Ok(())
    }

    /// Whether the columns are read as those of the first file.
    fn same(&self, f: &File) -> bool {
        f.columns().len() == self.columns.len()
            && f.columns().iter().zip(&self.columns).all(|(a, b)| {
                (&a.name, a.kind, a.nested) == (&b.name, b.kind, b.nested)
                    && divisor(a) == divisor(b)
            })
    }

    /// The open file with this number.
    fn file(&self, i: usize) -> Result<File> {
        let lock = || self.open.lock().unwrap_or_else(PoisonError::into_inner);
        let (path, was) = &self.files[i];
        if stamp(path)? != *was {
            return Err(StatError::InvalidParameter(
                "a Parquet file changed while it was in use",
            ));
        }
        {
            let mut open = lock();
            if let Some(at) = open.iter().position(|(n, _)| *n == i) {
                open[at..].rotate_left(1);
                if let Some((_, f)) = open.last() {
                    return Ok(f.clone());
                }
            }
        }
        // Two threads may both open it, which does no harm.
        let f = File::open(path)?;
        if !self.same(&f) {
            return Err(StatError::InvalidParameter(
                "a Parquet file changed while it was in use",
            ));
        }
        let mut open = lock();
        if open.len() == OPEN {
            open.remove(0);
        }
        open.push((i, f.clone()));
        Ok(f)
    }
}

/// Reads a row group of [`ParquetShards`].
#[derive(Debug, Default)]
pub struct ParquetRows {
    source: Option<Arc<Inner>>,
    shard: usize,
    /// The row that is next.
    row: u64,
    single: Vec<Numbers<f32>>,
    /// Decimals.
    double: Vec<Numbers<f64>>,
    label: Strings,
    vals: Vec<f32>,
    wide: Vec<f64>,
    nulls: Vec<bool>,
}

impl ParquetRows {
    /// Reads the next values of a column, but the names of classes, to
    /// `vals`, as many as `n` or as there are.
    fn column(&mut self, s: &Inner, i: usize, n: usize) -> Result<usize> {
        let nulls = &mut self.nulls[..n];
        let vals = &mut self.vals[..n];
        let div = s.divisors[i];
        let got = if div == 0.0 {
            self.single[i].read_nulls(vals, nulls)?
        } else {
            let wide = &mut self.wide[..n];
            let got = self.double[i].read_nulls(wide, nulls)?;
            for (v, w) in vals.iter_mut().zip(&*wide) {
                *v = (w / div) as f32;
            }
            got
        };
        if nulls[..got].iter().fold(false, |a, &b| a | b) {
            let at = nulls.iter().position(|&z| z).unwrap_or(0);
            return Err(self.bad(at, i, "null"));
        }
        Ok(got)
    }

    fn bad(&self, at: usize, column: usize, what: &'static str) -> StatError {
        StatError::BadData {
            shard: self.shard,
            row: self.row + at as u64,
            column,
            what,
        }
    }

    /// The classes of the next rows.
    fn labels(&mut self, index: &Index, column: usize, y: &mut [f32]) -> Result<usize> {
        let mut at = 0;
        let r = self.label.read(y.len(), |b| {
            let what = match b.map(|b| index.get(b)) {
                Some(Some(&c)) => {
                    y[at] = c;
                    at += 1;
                    return Ok(());
                }
                None => "null",
                Some(None) => "a class that is not among those given",
            };
            Err(StatError::BadData {
                shard: 0,
                row: 0,
                column,
                what,
            })
        });
        match r {
            Err(StatError::BadData { what, .. }) => Err(self.bad(at, column, what)),
            r => r,
        }
    }
}

impl Source for ParquetShards {
    type Rows = ParquetRows;

    fn shards(&self) -> usize {
        self.0.shards.len()
    }

    fn features(&self) -> usize {
        self.0.columns.len() - 1
    }

    fn open(&self, shard: usize, rows: &mut ParquetRows) -> Result<()> {
        let s = &self.0;
        let sh = *s.shards.get(shard).ok_or(super::source::NO_SHARD)?;
        let f = s.file(sh.file)?;
        rows.source = None;
        rows.shard = shard;
        rows.row = sh.first;
        rows.single.resize_with(s.columns.len(), Numbers::new);
        rows.double.resize_with(s.columns.len(), Numbers::new);
        for i in 0..s.columns.len() {
            if i == s.target && s.classes.is_some() {
                rows.label.open(&f, sh.group, i)?;
            } else if s.divisors[i] == 0.0 {
                rows.single[i].open(&f, sh.group, i)?;
            } else {
                rows.double[i].open(&f, sh.group, i)?;
            }
        }
        let n = (BLOCK / 4 / self.features()).max(1);
        rows.vals.resize(n, 0.0);
        rows.nulls.resize(n, false);
        if s.divisors.iter().any(|&d| d != 0.0) {
            rows.wide.resize(n, 0.0);
        }
        rows.source = Some(s.clone());
        Ok(())
    }
}

impl Rows for ParquetRows {
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize> {
        let Some(s) = self.source.clone() else {
            return Ok(0);
        };
        let f = s.columns.len() - 1;
        if x.len() / f < y.len() {
            return Err(super::source::ROOM);
        }
        let mut done = 0;
        while done < y.len() {
            let want = self.vals.len().min(y.len() - done);
            let mut rows = None;
            let mut to = 0;
            for i in 0..=f {
                let n = if i == s.target {
                    let y = &mut y[done..done + want];
                    if let Some(index) = &s.classes {
                        self.labels(index, i, y)?
                    } else {
                        let n = self.column(&s, i, want)?;
                        y.copy_from_slice(&self.vals[..want]);
                        n
                    }
                } else {
                    let n = self.column(&s, i, want)?;
                    let x = &mut x[done * f..(done + want) * f];
                    for (x, &v) in x[to..].iter_mut().step_by(f).zip(&self.vals[..n]) {
                        *x = v;
                    }
                    to += 1;
                    n
                };
                if *rows.get_or_insert(n) != n {
                    return Err(crate::parquet::BAD);
                }
            }
            let n = rows.unwrap_or(0);
            done += n;
            self.row += n as u64;
            if n < want {
                break;
            }
        }
        Ok(done)
    }
}
