use super::number::{parse, quick};
use super::{Labels, Rows, Source};
use crate::codec::Gunzip;
use crate::error::{Result, StatError};
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

/// Bytes read at once, and the longest line.
const AHEAD: usize = 1 << 18;
const LONGEST: usize = 1 << 28;

const COLUMNS: &str = "a line with more or fewer fields than the header";
const NUMBER: &str = "not a finite number";
const QUOTE: &str = "a quote where none may be, or a quoted field without an end";
const UNKNOWN: &str = "a class that is not among those given";

/// How the target column is read.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Classes {
    /// As numbers. [`read_csv`] takes a column that has others as classes.
    #[default]
    Numbers,
    /// As classes with these names, each standing for its place in the list.
    Named(Vec<String>),
    /// As classes, whose names are found and sorted. For [`read_csv`]
    /// only.
    Found,
}

/// What each class stands for.
pub(super) type Index = HashMap<Vec<u8>, f32>;

impl Classes {
    /// The place of each name, for shards, if there are names.
    pub(super) fn index(&self) -> Result<Option<Index>> {
        let names = match self {
            Classes::Numbers => return Ok(None),
            Classes::Named(n) => n,
            Classes::Found => {
                return Err(StatError::InvalidParameter(
                    "shards need the names of the classes",
                ))
            }
        };
        let mut index = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            if index.insert(n.clone().into_bytes(), i as f32).is_some() {
                return Err(StatError::InvalidParameter("a class is named twice"));
            }
        }
        Ok(Some(index))
    }
}

/// Where the first `c` is.
#[inline]
fn find(b: &[u8], c: u8) -> Option<usize> {
    let mut at = 0;
    for w in b.as_chunks::<32>().0 {
        // The compiler makes one comparison of these.
        if w.iter().fold(false, |a, &b| a | (b == c)) {
            break;
        }
        at += 32;
    }
    b[at..].iter().position(|&b| b == c).map(|i| at + i)
}

enum Input {
    None,
    Plain(File),
    Gzip(Box<Gunzip<File>>),
    Other(Box<dyn Read + Send>),
}

impl Input {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Input::None => Ok(0),
            Input::Plain(f) => f.read(b),
            Input::Gzip(g) => g.read(b),
            Input::Other(r) => r.read(b),
        }
    }
}

/// The lines of a file.
struct Lines {
    input: Input,
    buf: Vec<u8>,
    /// What of `buf` was read and not given out yet.
    at: usize,
    end: usize,
    over: bool,
    /// The number of the last line, or of the first of them if a quoted
    /// field goes over several, from 1, and how many they were.
    number: u64,
    count: u64,
    /// Whether a quoted field may go over several lines.
    multi: bool,
}

impl Default for Lines {
    fn default() -> Self {
        Self {
            input: Input::None,
            buf: Vec::new(),
            at: 0,
            end: 0,
            over: true,
            number: 0,
            count: 0,
            multi: false,
        }
    }
}

impl Lines {
    fn open(&mut self, input: Input) {
        self.input = input;
        (self.at, self.end) = (0, 0);
        (self.number, self.count) = (0, 1);
        self.over = false;
    }

    /// Reads on; what is not given out yet stays.
    fn more(&mut self) -> Result<()> {
        if self.at > 0 {
            self.buf.copy_within(self.at..self.end, 0);
            self.end -= self.at;
            self.at = 0;
        }
        if self.end == self.buf.len() {
            if self.end >= LONGEST {
                return Err(StatError::InvalidParameter("a line of text is too long"));
            }
            let more = self.buf.len().max(AHEAD);
            crate::codec::room(&mut self.buf, more)?;
            self.buf.resize(self.end + more, 0);
        }
        loop {
            match self.input.read(&mut self.buf[self.end..]) {
                Ok(0) => self.over = true,
                Ok(n) => self.end = self.buf.len().min(self.end + n),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
            return Ok(());
        }
    }

    /// Where the next line is, without its end, or `None` after the last.
    fn next(&mut self) -> Result<Option<Range<usize>>> {
        // Where to look on from, relative to `at`, and the ends of lines
        // that quoted fields hold.
        let (mut seen, mut inner) = (0, 0);
        loop {
            let b = &self.buf[self.at..self.end];
            let n = match find(&b[seen..], b'\n') {
                Some(n) => {
                    let n = seen + n;
                    let quotes = |b: &[u8]| b.iter().filter(|&&c| c == b'"').count();
                    if self.multi && quotes(&b[..n]) % 2 == 1 {
                        (seen, inner) = (n + 1, inner + 1);
                        continue;
                    }
                    n
                }
                None if !self.over => {
                    seen = b.len();
                    self.more()?;
                    continue;
                }
                None if b.is_empty() => return Ok(None),
                None => b.len(),
            };
            let from = self.at;
            self.at = self.end.min(from + n + 1);
            self.number += self.count;
            self.count = 1 + inner;
            let cr = n > 0 && b[n - 1] == b'\r';
            return Ok(Some(from..from + n - usize::from(cr)));
        }
    }
}

/// Cuts a line into its fields. Those that are quoted with quotes inside
/// are written to `text` without the doubled ones, and their ranges begin
/// at the line's length.
fn split(line: &[u8], fields: &mut Vec<Range<usize>>, text: &mut Vec<u8>) -> bool {
    fields.clear();
    text.clear();
    let mut at = 0;
    loop {
        if line.get(at) == Some(&b'"') {
            let from = at + 1;
            let copy = text.len();
            let mut plain = true;
            let mut part = from;
            let end = loop {
                let Some(n) = find(&line[part..], b'"') else {
                    return false;
                };
                let q = part + n;
                if line.get(q + 1) != Some(&b'"') {
                    if !plain {
                        text.extend_from_slice(&line[part..q]);
                    }
                    break q;
                }
                plain = false;
                text.extend_from_slice(&line[part..=q]);
                part = q + 2;
            };
            fields.push(if plain {
                from..end
            } else {
                line.len() + copy..line.len() + text.len()
            });
            at = end + 1;
        } else {
            let end = find(&line[at..], b',').map_or(line.len(), |n| at + n);
            if find(&line[at..end], b'"').is_some() {
                return false;
            }
            fields.push(at..end);
            at = end;
        }
        match line.get(at) {
            None => return true,
            Some(b',') => at += 1,
            Some(_) => return false,
        }
    }
}

/// The bytes of a field that `split` found.
fn field<'a>(line: &'a [u8], text: &'a [u8], r: &Range<usize>) -> &'a [u8] {
    if r.start >= line.len() && r.end > line.len() {
        &text[r.start - line.len()..r.end - line.len()]
    } else {
        &line[r.clone()]
    }
}

/// Opens a file, which may be compressed with gzip. Uses the buffers of
/// `last` if it can.
fn open(path: &PathBuf, last: Input) -> Result<Input> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path)?;
    let mut magic = [0; 2];
    let mut n = 0;
    while n < 2 {
        match f.read(&mut magic[n..]) {
            Ok(0) => break,
            Ok(m) => n += m,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    f.seek(SeekFrom::Start(0))?;
    Ok(if magic == [0x1f, 0x8b] {
        match last {
            Input::Gzip(mut g) => {
                g.reset(f);
                Input::Gzip(g)
            }
            _ => Input::Gzip(Box::new(Gunzip::new(f))),
        }
    } else {
        Input::Plain(f)
    })
}

/// What the files have in common.
#[derive(Debug)]
struct Schema {
    names: Vec<String>,
    target: usize,
    classes: Option<Index>,
}

/// Reads the rows of one file of [`CsvShards`].
#[derive(Default)]
pub struct CsvRows {
    schema: Option<Arc<Schema>>,
    shard: usize,
    lines: Lines,
    fields: Vec<Range<usize>>,
    text: Vec<u8>,
}

impl std::fmt::Debug for CsvRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CsvRows")
            .field("shard", &self.shard)
            .field("line", &self.lines.number)
            .finish_non_exhaustive()
    }
}

impl CsvRows {
    fn bad(&self, column: usize, what: &'static str) -> StatError {
        StatError::BadData {
            shard: self.shard,
            row: self.lines.number,
            column,
            what,
        }
    }

    /// Cuts the next line that is not empty into fields. Returns where it
    /// is.
    fn line(&mut self) -> Result<Option<Range<usize>>> {
        loop {
            let Some(r) = self.lines.next()? else {
                return Ok(None);
            };
            if r.is_empty() {
                continue;
            }
            return Ok(Some(r));
        }
    }

    fn split(&mut self, line: &Range<usize>) -> Result<()> {
        let b = &self.lines.buf[line.clone()];
        if split(b, &mut self.fields, &mut self.text) {
            Ok(())
        } else {
            Err(self.bad(self.fields.len(), QUOTE))
        }
    }

    /// Finds the names of the columns, which the first line has.
    fn names(&mut self) -> Result<Range<usize>> {
        let Some(mut r) = self.line()? else {
            return Err(self.bad(0, "a file without a header"));
        };
        // Some programs put a mark of the byte order first.
        if self.lines.buf[r.clone()].starts_with(b"\xef\xbb\xbf") {
            r.start += 3;
        }
        self.split(&r)?;
        Ok(r)
    }

    /// The names of the columns.
    fn header(&mut self) -> Result<Vec<String>> {
        let r = self.names()?;
        let b = &self.lines.buf[r];
        let name = |r| String::from_utf8_lossy(field(b, &self.text, r)).into_owned();
        Ok(self.fields.iter().map(name).collect())
    }

    /// The numbers of a line that holds nothing else, the usual case.
    /// Returns the target's text, or `None` for another line.
    #[inline]
    fn quick<'a>(mut b: &'a [u8], target: usize, x: &mut [f32], y: &mut f32) -> Option<&'a [u8]> {
        let n = x.len() + 1;
        let mut text = None;
        let (head, tail) = x.split_at_mut(target);
        let all = head.iter_mut().chain(std::iter::once(y)).chain(tail);
        for (i, v) in all.enumerate() {
            let (got, at) = quick(b)?;
            *v = got;
            if i == target {
                text = b.get(..at);
            }
            match b.get(at) {
                Some(b',') if i + 1 < n => b = &b[at + 1..],
                None if i + 1 == n => {}
                _ => return None,
            }
        }
        text
    }

    fn parse(&mut self, s: &Schema, line: Range<usize>, x: &mut [f32], y: &mut f32) -> Result<()> {
        if s.classes.is_none() {
            let line = &self.lines.buf[line.clone()];
            if Self::quick(line, s.target, x, y).is_some() {
                return Ok(());
            }
        }
        self.split(&line)?;
        if self.fields.len() != s.names.len() {
            return Err(self.bad(self.fields.len().min(s.names.len()), COLUMNS));
        }
        let b = &self.lines.buf[line];
        let mut x = x.iter_mut();
        for (i, r) in self.fields.iter().enumerate() {
            let f = field(b, &self.text, r);
            let v = match &s.classes {
                Some(c) if i == s.target => {
                    *y = *c.get(f).ok_or_else(|| self.bad(i, UNKNOWN))?;
                    continue;
                }
                _ => parse(f).filter(|v| v.is_finite()),
            };
            let v = v.ok_or_else(|| self.bad(i, NUMBER))?;
            if i == s.target {
                *y = v;
            } else if let Some(x) = x.next() {
                *x = v;
            }
        }
        Ok(())
    }
}

impl Rows for CsvRows {
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize> {
        let Some(s) = self.schema.clone() else {
            return Ok(0);
        };
        let mut n = 0;
        for (x, y) in x.chunks_exact_mut(s.names.len() - 1).zip(y) {
            let Some(line) = self.line()? else { break };
            self.parse(&s, line, x, y)?;
            n += 1;
        }
        Ok(n)
    }
}

/// CSV files, a shard each, that all have the same header line. One column
/// is the target and the others, which must be numbers, are the features.
///
/// Files compressed with gzip are read as well, a mark of the byte order is
/// skipped, and fields may be quoted, though not go over several lines. A
/// field that is no finite number, a class that is not known and a header
/// unlike the first file's are a [`StatError::BadData`] that says where.
#[derive(Debug, Clone)]
pub struct CsvShards {
    paths: Arc<[PathBuf]>,
    schema: Arc<Schema>,
}

impl CsvShards {
    /// The files at `paths` with the column named `target` as target.
    ///
    /// # Errors
    ///
    /// [`StatError::EmptyInput`] without files, [`StatError::Io`] if one is
    /// not there, [`StatError::InvalidParameter`] if the first has no such
    /// column or no other, or `classes` are named twice or not given.
    pub fn new<P: Into<PathBuf>>(
        paths: impl IntoIterator<Item = P>,
        target: &str,
        classes: &Classes,
    ) -> Result<Self> {
        let paths: Arc<[PathBuf]> = paths.into_iter().map(Into::into).collect();
        for p in &*paths {
            std::fs::metadata(p)?;
        }
        let first = paths.first().ok_or(StatError::EmptyInput)?;
        let mut rows = CsvRows::default();
        rows.lines.open(open(first, Input::None)?);
        let names = rows.header()?;
        let schema = schema(names, target, classes.index()?)?;
        Ok(Self {
            paths,
            schema: Arc::new(schema),
        })
    }

    /// The names of the features.
    pub fn names(&self) -> Vec<&str> {
        features(&self.schema)
    }
}

fn schema(names: Vec<String>, target: &str, classes: Option<Index>) -> Result<Schema> {
    let at = names.iter().position(|n| n == target);
    let target = at.ok_or(StatError::InvalidParameter(
        "there is no column with the name of the target",
    ))?;
    if names.len() < 2 {
        return Err(StatError::InvalidParameter(
            "there is no column besides the target",
        ));
    }
    Ok(Schema {
        names,
        target,
        classes,
    })
}

fn features(s: &Schema) -> Vec<&str> {
    let all = s.names.iter().enumerate();
    all.filter(|(i, _)| *i != s.target)
        .map(|(_, n)| n.as_str())
        .collect()
}

impl Source for CsvShards {
    type Rows = CsvRows;

    fn shards(&self) -> usize {
        self.paths.len()
    }

    fn features(&self) -> usize {
        self.schema.names.len() - 1
    }

    fn open(&self, shard: usize, rows: &mut CsvRows) -> Result<()> {
        let path = self.paths.get(shard).ok_or(super::source::NO_SHARD)?;
        rows.schema = Some(self.schema.clone());
        rows.shard = shard;
        let last = std::mem::replace(&mut rows.lines.input, Input::None);
        rows.lines.open(open(path, last)?);
        let line = rows.names()?;
        let line = &rows.lines.buf[line];
        let want = &self.schema.names;
        let found = rows.fields.iter().map(|r| field(line, &rows.text, r));
        let same = found
            .zip(want)
            .take_while(|(a, b)| String::from_utf8_lossy(a) == **b)
            .count();
        if same < want.len() || same < rows.fields.len() {
            return Err(rows.bad(same, "a header unlike that of the first file"));
        }
        Ok(())
    }
}

/// A table of numbers in memory, from [`read_csv`].
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// The features, `[rows, features]`.
    pub x: Tensor<f32>,
    /// The target: numbers `[rows]`, or classes.
    pub y: Labels,
    /// The names of the features.
    pub features: Vec<String>,
    /// The name of each class, if the target has classes.
    pub classes: Vec<String>,
}

/// Reads a CSV table with a header line into memory: the column named
/// `target` as target, and the others, which must be numbers, as features.
/// Fields may be quoted, and quoted ones go over several lines.
///
/// ```
/// use ferrostat::data::{read_csv, Classes, Labels};
///
/// let csv = "width,height,kind\n1.5,2,cat\n3,4.25,dog\n";
/// let t = read_csv(csv.as_bytes(), "kind", &Classes::Found)?;
/// assert_eq!(t.x.data(), [1.5, 2.0, 3.0, 4.25]);
/// assert_eq!(t.y, Labels::Classes(vec![0, 1]));
/// assert_eq!(t.classes, ["cat", "dog"]);
/// # Ok::<(), ferrostat::StatError>(())
/// ```
///
/// # Errors
///
/// [`StatError::BadData`] with the line and column of a field that is no
/// finite number, a class that is not among those given or a line with too
/// many fields or too few; [`StatError::EmptyInput`] without rows;
/// [`StatError::Io`] if reading fails; [`StatError::InvalidParameter`]
/// without such columns.
pub fn read_csv(
    input: impl Read + Send + 'static,
    target: &str,
    classes: &Classes,
) -> Result<Table> {
    let mut rows = CsvRows::default();
    rows.lines.multi = true;
    rows.lines.open(Input::Other(Box::new(input)));
    let names = rows.header()?;
    let s = schema(names, target, None)?;
    let f = s.names.len() - 1;
    let (mut x, mut labels, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    let mut numbers = lines_of(*classes == Classes::Numbers);
    while let Some(line) = rows.line()? {
        if let Some(v) = &mut numbers {
            let (at, mut y) = (x.len(), 0.0);
            x.resize(at + f, 0.0);
            let line = &rows.lines.buf[line.clone()];
            if let Some(text) = CsvRows::quick(line, s.target, &mut x[at..], &mut y) {
                v.push(y);
                labels.extend_from_slice(text);
                ends.push((labels.len(), rows.lines.number));
                continue;
            }
            x.truncate(at);
        }
        rows.split(&line)?;
        if rows.fields.len() != f + 1 {
            return Err(rows.bad(rows.fields.len().min(f + 1), COLUMNS));
        }
        let b = &rows.lines.buf[line];
        for (i, r) in rows.fields.iter().enumerate() {
            let field = field(b, &rows.text, r);
            if i == s.target {
                labels.extend_from_slice(field);
                ends.push((labels.len(), rows.lines.number));
                if let Some(v) = &mut numbers {
                    match parse(field) {
                        Some(n) => v.push(n),
                        None => numbers = None,
                    }
                }
                continue;
            }
            let v = parse(field).filter(|v| v.is_finite());
            x.push(v.ok_or_else(|| rows.bad(i, NUMBER))?);
        }
    }
    let n = ends.len();
    if n == 0 {
        return Err(StatError::EmptyInput);
    }
    let bad = |row, what| StatError::BadData {
        shard: 0,
        row,
        column: s.target,
        what,
    };
    let label = |i: usize| {
        let from = if i == 0 { 0 } else { ends[i - 1].0 };
        &labels[from..ends[i].0]
    };
    let mut names = Vec::new();
    let y = if let Some(v) = numbers {
        if let Some(i) = v.iter().position(|v| !v.is_finite()) {
            return Err(bad(ends[i].1, NUMBER));
        }
        Labels::Values(Tensor::from_vec(&[n], v)?)
    } else if let Some(index) = match classes {
        Classes::Named(_) => classes.index()?,
        _ => None,
    } {
        if let Classes::Named(n) = classes {
            names.clone_from(n);
        }
        let of = |i| match index.get(label(i)) {
            Some(&c) => Ok(c as usize),
            None => Err(bad(ends[i].1, UNKNOWN)),
        };
        Labels::Classes((0..n).map(of).collect::<Result<_>>()?)
    } else {
        let mut all: Vec<&[u8]> = (0..n).map(label).collect();
        all.sort_unstable();
        all.dedup();
        let of = |i| all.binary_search(&label(i)).unwrap_or(0);
        let y = (0..n).map(of).collect();
        let text = |b: &&[u8]| String::from_utf8_lossy(b).into_owned();
        names = all.iter().map(text).collect();
        Labels::Classes(y)
    };
    Ok(Table {
        x: Tensor::from_vec(&[n, f], x)?,
        y,
        features: features(&s).into_iter().map(String::from).collect(),
        classes: names,
    })
}

/// Room for a target's numbers, if it is read as such.
fn lines_of(numbers: bool) -> Option<Vec<f32>> {
    numbers.then(Vec::new)
}
