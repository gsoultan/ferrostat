//! The footer of a file and the headers of its pages.

use super::thrift::{Thrift, I32, STRUCT, TRUE};
use super::{Column, Type, BAD};
use crate::error::{Result, StatError};

/// The kinds of encoding that are read.
pub(super) const PLAIN: i32 = 0;
pub(super) const PLAIN_DICTIONARY: i32 = 2;
pub(super) const RLE: i32 = 3;
pub(super) const DELTA_BINARY_PACKED: i32 = 5;
pub(super) const DELTA_LENGTH_BYTE_ARRAY: i32 = 6;
pub(super) const DELTA_BYTE_ARRAY: i32 = 7;
pub(super) const RLE_DICTIONARY: i32 = 8;
pub(super) const BYTE_STREAM_SPLIT: i32 = 9;

/// Where a column chunk is, and what stops it from being read.
#[derive(Clone, Copy)]
pub(super) struct Chunk {
    pub codec: i32,
    pub values: u64,
    pub start: u64,
    pub bytes: u64,
    pub error: Option<StatError>,
}

pub(super) struct Group {
    pub rows: u64,
    pub first: u64,
    pub chunks: Vec<Chunk>,
}

pub(super) struct Footer {
    pub rows: u64,
    pub columns: Vec<Column>,
    pub groups: Vec<Group>,
    pub pairs: Vec<(String, String)>,
    pub writer: String,
}

#[derive(Default)]
struct Element {
    kind: Option<Type>,
    length: i32,
    repetition: i32,
    name: String,
    children: i32,
    converted: Option<i32>,
    scale: i32,
    precision: i32,
    logical: &'static str,
    /// The scale and precision of a logical decimal.
    decimal: (i32, i32),
}

/// The logical types that the older converted types stand for.
const CONVERTED: [&str; 22] = [
    "STRING",
    "MAP",
    "MAP",
    "LIST",
    "ENUM",
    "DECIMAL",
    "DATE",
    "TIME",
    "TIME",
    "TIMESTAMP",
    "TIMESTAMP",
    "UINT",
    "UINT",
    "UINT",
    "UINT",
    "INT",
    "INT",
    "INT",
    "INT",
    "JSON",
    "BSON",
    "INTERVAL",
];

/// How deep a schema's groups may nest, and how many bytes the names of
/// its columns may take, which repeat those of the groups they are in.
const DEEPEST: usize = 64;
const NAMES: usize = 16 << 20;

impl Footer {
    /// Reads the footer `b` of a file whose pages end at `end`.
    pub fn read(b: &[u8], end: u64) -> Result<Self> {
        let mut schema = Vec::new();
        let mut out = Self {
            rows: 0,
            columns: Vec::new(),
            groups: Vec::new(),
            pairs: Vec::new(),
            writer: String::new(),
        };
        let mut t = Thrift(b);
        t.fields(|t, id, ty| {
            match id {
                2 => {
                    schema = t.structs(ty, 3, element)?;
                    out.columns = columns(&schema)?;
                }
                3 => out.rows = t.size(ty)?,
                4 => out.groups = t.structs(ty, 7, |t| group(t, &out.columns, end))?,
                5 => {
                    out.pairs = t.structs(ty, 3, |t| {
                        let (mut k, mut v) = Default::default();
                        t.fields(|t, id, ty| {
                            match id {
                                1 => k = t.string(ty)?,
                                2 => v = t.string(ty)?,
                                _ => t.skip(ty)?,
                            }
                            Ok(())
                        })?;
                        Ok((k, v))
                    })?;
                }
                6 => out.writer = t.string(ty)?,
                8 => return Err(StatError::InvalidParameter("encrypted Parquet file")),
                _ => t.skip(ty)?,
            }
            Ok(())
        })?;
        if schema.is_empty() || !t.0.is_empty() {
            return Err(BAD);
        }
        let mut first = 0u64;
        for g in &mut out.groups {
            g.first = first;
            first = first.checked_add(g.rows).ok_or(BAD)?;
            // A field that comes before the schema has not been checked.
            if g.chunks.len() != out.columns.len() {
                return Err(BAD);
            }
        }
        Ok(out)
    }
}

fn kind(t: &mut Thrift<'_>, ty: u8) -> Result<Type> {
    use Type::{Boolean, ByteArray, Double, FixedLenByteArray, Float, Int32, Int64, Int96};
    let of = [
        Boolean,
        Int32,
        Int64,
        Int96,
        Float,
        Double,
        ByteArray,
        FixedLenByteArray,
    ];
    let v = usize::try_from(t.int32(ty)?).map_err(|_| BAD)?;
    of.get(v).copied().ok_or(BAD)
}

fn element(t: &mut Thrift<'_>) -> Result<Element> {
    let mut e = Element::default();
    t.fields(|t, id, ty| {
        match id {
            1 => e.kind = Some(kind(t, ty)?),
            2 => e.length = t.int32(ty)?,
            3 => e.repetition = t.int32(ty)?,
            4 => e.name = t.string(ty)?,
            5 => e.children = t.int32(ty)?,
            6 => e.converted = Some(t.int32(ty)?),
            7 => e.scale = t.int32(ty)?,
            8 => e.precision = t.int32(ty)?,
            10 if ty == STRUCT => t.fields(|t, id, ty| {
                e.logical = match id {
                    1 => "STRING",
                    2 => "MAP",
                    3 => "LIST",
                    4 => "ENUM",
                    5 => "DECIMAL",
                    6 => "DATE",
                    7 => "TIME",
                    8 => "TIMESTAMP",
                    10 => "INT",
                    12 => "JSON",
                    13 => "BSON",
                    14 => "UUID",
                    15 => "FLOAT16",
                    _ => "",
                };
                if ty != STRUCT || !matches!(id, 5 | 10) {
                    return t.skip(ty);
                }
                t.fields(|t, field, ty| {
                    match (id, field) {
                        (5, 1) => e.decimal.0 = t.int32(ty)?,
                        (5, 2) => e.decimal.1 = t.int32(ty)?,
                        (10, 2) => e.logical = if ty == TRUE { "INT" } else { "UINT" },
                        _ => t.skip(ty)?,
                    }
                    Ok(())
                })
            })?,
            _ => t.skip(ty)?,
        }
        Ok(())
    })?;
    if !(0..=2).contains(&e.repetition) || e.children < 0 {
        return Err(BAD);
    }
    Ok(e)
}

/// The leaves of the schema, a list of its elements in depth-first order.
fn columns(schema: &[Element]) -> Result<Vec<Column>> {
    let (root, rest) = schema.split_first().ok_or(BAD)?;
    let mut out = Vec::new();
    // The groups that an element is in: its name, whether it may be null
    // and how many of its children are left.
    let mut path = vec![("", false, root.children)];
    let mut names = 0;
    for e in rest {
        while path.last().is_some_and(|p| p.2 == 0) {
            path.pop();
        }
        let top = path.last_mut().ok_or(BAD)?;
        top.2 -= 1;
        let nullable = top.1 || e.repetition != 0;
        if e.children > 0 {
            if path.len() > DEEPEST {
                return Err(BAD);
            }
            path.push((&e.name, nullable, e.children));
            continue;
        }
        let kind = e.kind.ok_or(BAD)?;
        let mut name = String::new();
        for (p, ..) in &path[1..] {
            name += p;
            name += ".";
        }
        name += &e.name;
        names += name.len();
        if names > NAMES || (kind == Type::FixedLenByteArray && e.length <= 0) {
            return Err(BAD);
        }
        let (logical, (scale, precision)) = match e.converted {
            _ if !e.logical.is_empty() => (e.logical, e.decimal),
            Some(c) => {
                let c = usize::try_from(c).ok().and_then(|c| CONVERTED.get(c));
                (c.copied().unwrap_or(""), (e.scale, e.precision))
            }
            None => ("", (0, 0)),
        };
        if logical == "DECIMAL" && !(precision >= 1 && (0..=precision).contains(&scale)) {
            return Err(BAD);
        }
        out.push(Column {
            name,
            kind,
            nullable,
            nested: path.len() > 1 || e.repetition == 2,
            length: e.length.max(0).unsigned_abs() as usize,
            logical,
            precision: precision.max(0).unsigned_abs(),
            scale: scale.max(0).unsigned_abs(),
        });
    }
    if path.iter().any(|p| p.2 != 0) {
        return Err(BAD);
    }
    Ok(out)
}

fn group(t: &mut Thrift<'_>, columns: &[Column], end: u64) -> Result<Group> {
    let mut g = Group {
        rows: 0,
        first: 0,
        chunks: Vec::new(),
    };
    t.fields(|t, id, ty| {
        match id {
            1 => {
                let mut of = columns.iter();
                g.chunks = t.structs(ty, 3, |t| chunk(t, of.next().ok_or(BAD)?, end))?;
            }
            3 => g.rows = t.size(ty)?,
            _ => t.skip(ty)?,
        }
        Ok(())
    })?;
    Ok(g)
}

fn chunk(t: &mut Thrift<'_>, column: &Column, end: u64) -> Result<Chunk> {
    let mut c = Chunk {
        codec: 0,
        values: 0,
        start: 0,
        bytes: 0,
        error: Some(BAD),
    };
    let (mut data, mut dict) = (0, 0);
    let (mut away, mut locked) = (false, false);
    t.fields(|t, id, ty| {
        match id {
            1 => away = !t.binary(ty)?.is_empty(),
            3 if ty == STRUCT => {
                c.error = None;
                t.fields(|t, id, ty| {
                    match id {
                        1 if kind(t, ty)? != column.kind => return Err(BAD),
                        1 => {}
                        4 => c.codec = t.int32(ty)?,
                        5 => c.values = t.size(ty)?,
                        7 => c.bytes = t.size(ty)?,
                        9 => data = t.size(ty)?,
                        11 => dict = t.size(ty)?,
                        _ => t.skip(ty)?,
                    }
                    Ok(())
                })?;
            }
            8 | 9 => {
                locked = true;
                t.skip(ty)?;
            }
            _ => t.skip(ty)?,
        }
        Ok(())
    })?;
    // The dictionary comes before the data.
    c.start = if dict > 0 && (dict < data || data == 0) {
        dict
    } else {
        data
    };
    let unsupported = |s| Some(StatError::InvalidParameter(s));
    if column.nested {
        c.error = unsupported("nested Parquet columns cannot be read");
    } else if column.kind == Type::Int96 {
        c.error = unsupported("INT96 Parquet columns cannot be read");
    } else if locked {
        c.error = unsupported("encrypted Parquet columns cannot be read");
    } else if away {
        c.error = unsupported("Parquet columns in other files cannot be read");
    } else if !matches!(c.codec, 0 | 1 | 2 | 6) {
        c.error = unsupported("Parquet pages compressed by other than Snappy, gzip or Zstandard");
    } else if c.values > 0 && (c.start < 4 || c.start > end || c.bytes > end - c.start) {
        c.error = Some(BAD);
    }
    Ok(c)
}

/// What a page is.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Data,
    Dictionary,
    /// A data page whose levels are outside of what is compressed.
    Data2,
    Other,
}

/// The header of a page.
pub(super) struct Header {
    pub kind: Kind,
    pub size: usize,
    pub packed: usize,
    pub crc: Option<u32>,
    pub values: usize,
    pub encoding: i32,
    pub levels: i32,
    pub nulls: usize,
    /// The bytes of the definition and repetition levels.
    pub level_bytes: (usize, usize),
    pub compressed: bool,
}

impl Header {
    /// Reads the header at the start of `b`; what follows it is left.
    pub fn read(b: &mut Thrift<'_>) -> Result<Self> {
        let mut h = Self {
            kind: Kind::Other,
            size: 0,
            packed: 0,
            crc: None,
            values: 0,
            encoding: 0,
            levels: RLE,
            nulls: 0,
            level_bytes: (0, 0),
            compressed: true,
        };
        let mut seen = 0;
        let mut ty_of = -1;
        let size = |t: &mut Thrift<'_>, ty| -> Result<usize> {
            if ty != I32 {
                return Err(BAD);
            }
            t.size(ty).map(|v| v as usize)
        };
        b.fields(|t, id, ty| {
            match id {
                1 => ty_of = t.int32(ty)?,
                2 => h.size = size(t, ty)?,
                3 => h.packed = size(t, ty)?,
                4 => h.crc = Some(t.int32(ty)?.cast_unsigned()),
                5 | 7 | 8 if ty == STRUCT => {
                    seen = id;
                    t.fields(|t, field, ty| {
                        match (id, field) {
                            (_, 1) => h.values = size(t, ty)?,
                            (5 | 7, 2) | (8, 4) => h.encoding = t.int32(ty)?,
                            (5, 3) => h.levels = t.int32(ty)?,
                            (8, 2) => h.nulls = size(t, ty)?,
                            (8, 5) => h.level_bytes.0 = size(t, ty)?,
                            (8, 6) => h.level_bytes.1 = size(t, ty)?,
                            (8, 7) => h.compressed = ty == TRUE,
                            _ => t.skip(ty)?,
                        }
                        Ok(())
                    })?;
                }
                _ => t.skip(ty)?,
            }
            Ok(())
        })?;
        h.kind = match (ty_of, seen) {
            (0, 5) => Kind::Data,
            (2, 7) => Kind::Dictionary,
            (3, 8) => Kind::Data2,
            (0 | 2 | 3, _) => return Err(BAD),
            _ => Kind::Other,
        };
        Ok(h)
    }
}
