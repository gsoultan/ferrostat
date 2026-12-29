//! XGBoost interoperability: models XGBoost saved, and XGBoost's training
//! parameters.
//!
//! [`load_xgboost`] reads a model XGBoost wrote with `save_model`, as JSON
//! or as Universal Binary JSON (`.ubj`, XGBoost's default since 2.1), into
//! a fitted booster that predicts as XGBoost's `predict` does, in pure
//! Rust: train in Python, answer in Rust. [`xgboost_params`] turns a
//! params dict, as JSON, into a booster set up the way XGBoost's `hist`
//! method reads it.

use super::boost::{
    Booster, FittedGradientBoostingClassifier, FittedGradientBoostingRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor, Loss,
};
use super::grow::{CatSet, Node, Tree, LEAF, NO_SET};
use crate::error::{Result, StatError};
use crate::random::Rng;

/// The most leaf values (nodes times outputs, over every tree) a model may
/// hold: far above any real model's, below what a crafted file could make
/// the loader allocate.
const MAX_VALUES: usize = 1 << 28;

/// How deep JSON or UBJSON may nest.
const MAX_DEPTH: usize = 128;

fn bad(what: &'static str) -> StatError {
    StatError::InvalidParameter(what)
}

// ---------------------------------------------------------------------------
// Documents.

/// A JSON value. Arrays of numbers are kept as `Nums`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Nums(Vec<f64>),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// A number, or a string of one.
    pub fn num(&self) -> Option<f64> {
        match self {
            Self::Num(v) => Some(*v),
            Self::Bool(b) => Some(f64::from(u8::from(*b))),
            Self::Str(s) => parse_num(s.trim()),
            Self::Nums(v) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }

    /// A whole number in `0..=2^53`.
    pub fn whole(&self) -> Option<usize> {
        self.num()
            .filter(|v| *v >= 0.0 && *v <= 9_007_199_254_740_992.0 && v.trunc() == *v)
            .map(|v| v as usize)
    }

    /// Numbers: a list, one number, or a string such as `"[5E-1,2E0]"`.
    pub fn floats(&self) -> Result<Vec<f64>> {
        match self {
            Self::Nums(v) => Ok(v.clone()),
            Self::Num(v) => Ok(vec![*v]),
            Self::Arr(a) => a
                .iter()
                .map(|v| {
                    v.num()
                        .ok_or(bad("XGBoost model: a list holds a non-number"))
                })
                .collect(),
            Self::Str(s) => {
                let t = s.trim().trim_matches(|c| c == '[' || c == ']').trim();
                if t.is_empty() {
                    return Ok(Vec::new());
                }
                t.split(',')
                    .map(|p| parse_num(p.trim()).ok_or(bad("XGBoost model: a bad number")))
                    .collect()
            }
            Self::Null => Ok(Vec::new()),
            Self::Bool(_) | Self::Obj(_) => Err(bad("XGBoost model: not a list of numbers")),
        }
    }

    /// Whole numbers that fit in an `i64`.
    fn ints(&self) -> Result<Vec<i64>> {
        self.floats()?
            .into_iter()
            .map(|v| {
                if v.trunc() == v && v.abs() <= 9_007_199_254_740_992.0 {
                    Ok(v as i64)
                } else {
                    Err(bad("XGBoost model: a list holds a non-whole number"))
                }
            })
            .collect()
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

fn parse_num(s: &str) -> Option<f64> {
    match s {
        "NaN" | "nan" => Some(f64::NAN),
        "Infinity" | "inf" => Some(f64::INFINITY),
        "-Infinity" | "-inf" => Some(f64::NEG_INFINITY),
        _ => s.parse::<f64>().ok(),
    }
}

/// Reads JSON (with Python's `NaN` and `Infinity`) or UBJSON.
pub(crate) fn parse(bytes: &[u8]) -> Result<Value> {
    let first = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .ok_or(StatError::EmptyInput)?;
    let ubj = bytes[first] == b'{' && bytes.get(first + 1).is_some_and(|b| b"iUIlL$#".contains(b));
    if ubj {
        let mut r = Ubj {
            b: bytes,
            at: first,
            depth: 0,
        };
        r.value()
    } else {
        let mut p = Json {
            b: bytes,
            at: first,
            depth: 0,
        };
        let v = p.value()?;
        p.skip_ws();
        if p.at != bytes.len() {
            return Err(bad("JSON: text after the value"));
        }
        Ok(v)
    }
}

struct Json<'a> {
    b: &'a [u8],
    at: usize,
    depth: usize,
}

impl Json<'_> {
    fn skip_ws(&mut self) {
        while self.b.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn peek(&mut self) -> Result<u8> {
        self.skip_ws();
        self.b
            .get(self.at)
            .copied()
            .ok_or(bad("JSON: unexpected end"))
    }

    fn eat(&mut self, c: u8) -> Result<()> {
        if self.peek()? != c {
            return Err(bad("JSON: unexpected character"));
        }
        self.at += 1;
        Ok(())
    }

    fn word(&mut self, w: &[u8], v: Value) -> Result<Value> {
        if self.b.get(self.at..self.at + w.len()) == Some(w) {
            self.at += w.len();
            Ok(v)
        } else {
            Err(bad("JSON: unknown word"))
        }
    }

    fn value(&mut self) -> Result<Value> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(bad("JSON: nested too deep"));
        }
        let v = match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => self.string().map(Value::Str),
            b't' => self.word(b"true", Value::Bool(true)),
            b'f' => self.word(b"false", Value::Bool(false)),
            b'n' => self.word(b"null", Value::Null),
            b'N' => self.word(b"NaN", Value::Num(f64::NAN)),
            b'I' => self.word(b"Infinity", Value::Num(f64::INFINITY)),
            _ => self.number(),
        };
        self.depth -= 1;
        v
    }

    fn number(&mut self) -> Result<Value> {
        let start = self.at;
        if self.b.get(self.at..self.at + 9) == Some(b"-Infinity") {
            self.at += 9;
            return Ok(Value::Num(f64::NEG_INFINITY));
        }
        while self
            .b
            .get(self.at)
            .is_some_and(|c| c.is_ascii_digit() || b"+-.eE".contains(c))
        {
            self.at += 1;
        }
        std::str::from_utf8(&self.b[start..self.at])
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(Value::Num)
            .ok_or(bad("JSON: bad number"))
    }

    fn hex4(&mut self) -> Result<u32> {
        let s = self
            .b
            .get(self.at..self.at + 4)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .ok_or(bad("JSON: bad \\u escape"))?;
        self.at += 4;
        Ok(s)
    }

    fn string(&mut self) -> Result<String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        loop {
            let c = *self
                .b
                .get(self.at)
                .ok_or(bad("JSON: unterminated string"))?;
            self.at += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.at).ok_or(bad("JSON: bad escape"))?;
                    self.at += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut u = self.hex4()?;
                            if (0xD800..0xDC00).contains(&u)
                                && self.b.get(self.at..self.at + 2) == Some(b"\\u")
                            {
                                self.at += 2;
                                let lo = self.hex4()?;
                                u = 0x10000
                                    + ((u - 0xD800) << 10)
                                    + (lo.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            char::from_u32(u).unwrap_or('\u{FFFD}')
                        }
                        _ => return Err(bad("JSON: bad escape")),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|_| bad("JSON: string is not UTF-8"))
    }

    fn array(&mut self) -> Result<Value> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        if self.peek()? == b']' {
            self.at += 1;
            return Ok(Value::Nums(Vec::new()));
        }
        loop {
            items.push(self.value()?);
            match self.peek()? {
                b',' => self.at += 1,
                b']' => {
                    self.at += 1;
                    break;
                }
                _ => return Err(bad("JSON: expected , or ]")),
            }
        }
        Ok(collapse(items))
    }

    fn object(&mut self) -> Result<Value> {
        self.eat(b'{')?;
        let mut items = Vec::new();
        if self.peek()? == b'}' {
            self.at += 1;
            return Ok(Value::Obj(items));
        }
        loop {
            if self.peek()? != b'"' {
                return Err(bad("JSON: expected a key"));
            }
            let k = self.string()?;
            self.eat(b':')?;
            items.push((k, self.value()?));
            match self.peek()? {
                b',' => self.at += 1,
                b'}' => {
                    self.at += 1;
                    break;
                }
                _ => return Err(bad("JSON: expected , or }")),
            }
        }
        Ok(Value::Obj(items))
    }
}

/// An array of only numbers as `Nums`.
fn collapse(items: Vec<Value>) -> Value {
    if items.iter().all(|v| matches!(v, Value::Num(_))) {
        Value::Nums(
            items
                .into_iter()
                .map(|v| if let Value::Num(x) = v { x } else { 0.0 })
                .collect(),
        )
    } else {
        Value::Arr(items)
    }
}

/// Universal Binary JSON as XGBoost writes it.
struct Ubj<'a> {
    b: &'a [u8],
    at: usize,
    depth: usize,
}

impl Ubj<'_> {
    fn byte(&mut self) -> Result<u8> {
        let c = *self.b.get(self.at).ok_or(bad("UBJSON: unexpected end"))?;
        self.at += 1;
        Ok(c)
    }

    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or(bad("UBJSON: unexpected end"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn num(&mut self, m: u8) -> Result<f64> {
        let size = match m {
            b'i' | b'U' => 1,
            b'I' => 2,
            b'l' | b'd' => 4,
            b'L' | b'D' => 8,
            _ => return Err(bad("UBJSON: unknown type")),
        };
        let s = self.take(size)?;
        let mut a = [0u8; 8];
        a[..size].copy_from_slice(s);
        Ok(match m {
            b'i' => f64::from(a[0].cast_signed()),
            b'U' => f64::from(a[0]),
            b'I' => f64::from(i16::from_be_bytes([a[0], a[1]])),
            b'l' => f64::from(i32::from_be_bytes([a[0], a[1], a[2], a[3]])),
            b'L' => i64::from_be_bytes(a) as f64,
            b'd' => f64::from(f32::from_be_bytes([a[0], a[1], a[2], a[3]])),
            _ => f64::from_be_bytes(a),
        })
    }

    /// A length: a number with its type marker, at most the bytes left.
    fn length(&mut self) -> Result<usize> {
        let m = self.byte()?;
        let v = self.num(m)?;
        if !(v >= 0.0 && v.trunc() == v && v <= (self.b.len() - self.at) as f64) {
            return Err(bad("UBJSON: bad length"));
        }
        Ok(v as usize)
    }

    fn string(&mut self) -> Result<String> {
        let n = self.length()?;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|_| bad("UBJSON: string is not UTF-8"))
    }

    /// An optimized container's element type and count, if given.
    fn header(&mut self) -> Result<(Option<u8>, Option<usize>)> {
        let mut typ = None;
        if self.b.get(self.at) == Some(&b'$') {
            self.at += 1;
            let t = self.byte()?;
            if b"ZTFN".contains(&t) {
                return Err(bad("UBJSON: container of empty values"));
            }
            typ = Some(t);
            if self.b.get(self.at) != Some(&b'#') {
                return Err(bad("UBJSON: typed container without a count"));
            }
        }
        let mut count = None;
        if self.b.get(self.at) == Some(&b'#') {
            self.at += 1;
            count = Some(self.length()?);
        }
        Ok((typ, count))
    }

    fn value(&mut self) -> Result<Value> {
        let m = loop {
            let m = self.byte()?;
            if m != b'N' {
                break m;
            }
        };
        self.typed(m)
    }

    fn typed(&mut self, m: u8) -> Result<Value> {
        Ok(match m {
            b'{' => self.nested(Self::object)?,
            b'[' => self.nested(Self::array)?,
            b'S' | b'H' => Value::Str(self.string()?),
            b'T' => Value::Bool(true),
            b'F' => Value::Bool(false),
            b'Z' => Value::Null,
            b'C' => Value::Str(char::from(self.byte()?).to_string()),
            _ => Value::Num(self.num(m)?),
        })
    }

    fn nested(&mut self, f: fn(&mut Self) -> Result<Value>) -> Result<Value> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(bad("UBJSON: nested too deep"));
        }
        let v = f(self);
        self.depth -= 1;
        v
    }

    fn array(&mut self) -> Result<Value> {
        let (typ, count) = self.header()?;
        if let (Some(t), Some(n)) = (typ, count) {
            if b"iUIlLdD".contains(&t) {
                let mut out = Vec::new();
                out.try_reserve_exact(n)
                    .map_err(|_| bad("allocation too large"))?;
                for _ in 0..n {
                    out.push(self.num(t)?);
                }
                return Ok(Value::Nums(out));
            }
        }
        let mut items = Vec::new();
        let mut i = 0;
        loop {
            if count.is_some_and(|n| i >= n) {
                break;
            }
            let m = match typ {
                Some(t) => t,
                None => {
                    let m = self.byte()?;
                    if count.is_none() && m == b']' {
                        break;
                    }
                    if m == b'N' {
                        continue;
                    }
                    m
                }
            };
            items.push(self.typed(m)?);
            i += 1;
        }
        Ok(collapse(items))
    }

    fn object(&mut self) -> Result<Value> {
        let (typ, count) = self.header()?;
        let mut items = Vec::new();
        let mut i = 0;
        loop {
            if count.is_some_and(|n| i >= n) {
                break;
            }
            if count.is_none() && self.b.get(self.at) == Some(&b'}') {
                self.at += 1;
                break;
            }
            let k = self.string()?;
            let m = match typ {
                Some(t) => t,
                None => self.byte()?,
            };
            items.push((k, self.typed(m)?));
            i += 1;
        }
        Ok(Value::Obj(items))
    }
}

// ---------------------------------------------------------------------------
// Models.

/// A model [`load_xgboost`] read: a regressor or a classifier, by its
/// objective.
#[derive(Debug, Clone, PartialEq)]
pub enum XgboostModel {
    /// `reg:*` and `count:poisson` objectives.
    Regressor(FittedGradientBoostingRegressor),
    /// `binary:logistic`, `multi:softprob` and `multi:softmax`.
    Classifier(FittedGradientBoostingClassifier),
}

/// Reads a model XGBoost saved with `save_model`, as JSON or as Universal
/// Binary JSON, into a fitted booster that predicts as XGBoost's `predict`
/// does.
///
/// It reads `gbtree` and `dart` boosters whose leaves hold one value, and
/// these objectives: `reg:squarederror`, `reg:absoluteerror`,
/// `reg:quantileerror` with one quantile, `reg:pseudohubererror`,
/// `count:poisson`, `reg:tweedie`, `reg:gamma` (predicting the mean, as
/// XGBoost does), `binary:logistic`, and `multi:softprob` and
/// `multi:softmax` (whose probabilities are XGBoost's `softprob`). Splits
/// on categories read each category as its code, the number XGBoost saw.
/// Rows are numbers in XGBoost's feature order, NaN for missing.
///
/// XGBoost compares features as `f32`; the thresholds are set so that
/// every `f64` goes the way its `f32` rounding goes in XGBoost. Answers
/// match XGBoost's to `f32` rounding, since XGBoost adds the trees in
/// `f32`.
pub fn load_xgboost(bytes: &[u8]) -> Result<XgboostModel> {
    let doc = parse(bytes)?;
    let learner = doc.get("learner").ok_or(bad("XGBoost model: no learner"))?;
    let param = learner
        .get("learner_model_param")
        .ok_or(bad("XGBoost model: no learner_model_param"))?;
    let features = param
        .get("num_feature")
        .and_then(Value::whole)
        .filter(|&f| (1..=1 << 24).contains(&f))
        .ok_or(bad("XGBoost model: bad num_feature"))?;
    if param
        .get("num_target")
        .and_then(Value::whole)
        .is_some_and(|t| t > 1)
    {
        return Err(bad("XGBoost model: more than one target"));
    }
    let classes = param.get("num_class").and_then(Value::whole).unwrap_or(0);
    let objective = learner
        .get("objective")
        .and_then(|o| o.get("name"))
        .and_then(Value::text)
        .unwrap_or("");
    #[derive(PartialEq)]
    enum Kind {
        Identity,
        Log,
        Logistic,
        Softmax,
    }
    let kind = match objective {
        "reg:squarederror" | "reg:linear" | "reg:absoluteerror" | "reg:pseudohubererror" => {
            Kind::Identity
        }
        "reg:quantileerror" => {
            let q = learner
                .get("objective")
                .and_then(|o| o.get("quantile_loss_param"))
                .and_then(|p| p.get("quantile_alpha"));
            if q.and_then(|q| q.floats().ok()).is_some_and(|v| v.len() > 1) {
                return Err(bad("XGBoost model: more than one quantile"));
            }
            Kind::Identity
        }
        "count:poisson" | "reg:tweedie" | "reg:gamma" => Kind::Log,
        "binary:logistic" => Kind::Logistic,
        "multi:softprob" | "multi:softmax" => {
            if !(2..=1 << 16).contains(&classes) {
                return Err(bad("XGBoost model: bad num_class"));
            }
            Kind::Softmax
        }
        _ => return Err(bad("XGBoost model: objective not supported")),
    };
    let k = if kind == Kind::Softmax { classes } else { 1 };
    let base_in = param
        .get("base_score")
        .ok_or(bad("XGBoost model: no base_score"))?
        .floats()?;
    if base_in.len() != 1 && base_in.len() != k {
        return Err(bad("XGBoost model: bad base_score"));
    }
    let mut base = vec![0.0; k];
    for (j, b) in base.iter_mut().enumerate() {
        let v = if base_in.len() == k {
            base_in[j]
        } else {
            base_in[0]
        };
        // XGBoost keeps the base as a mean; trees add to its link.
        *b = match kind {
            Kind::Log => v.ln(),
            Kind::Logistic => (v / (1.0 - v)).ln(),
            Kind::Identity | Kind::Softmax => v,
        };
        if !b.is_finite() {
            return Err(bad("XGBoost model: bad base_score"));
        }
    }

    let booster = learner
        .get("gradient_booster")
        .ok_or(bad("XGBoost model: no gradient_booster"))?;
    let (model, mut drop) = match booster.get("name").and_then(Value::text) {
        Some("gbtree") => (booster.get("model"), None),
        Some("dart") => (
            booster.get("gbtree").and_then(|g| g.get("model")),
            Some(booster.get("weight_drop").map(Value::floats).transpose()?),
        ),
        _ => return Err(bad("XGBoost model: booster not supported")),
    };
    let model = model.ok_or(bad("XGBoost model: no trees"))?;
    if drop.is_none() {
        // XGBoost 3.4 keeps dropout's weights in the gbtree model.
        drop = model
            .get("weight_drop")
            .map(|w| w.floats().map(Some))
            .transpose()?;
    }
    let drop = drop.flatten().filter(|d| !d.is_empty());
    let trees_v: &[Value] = match model.get("trees") {
        Some(Value::Arr(a)) => a,
        Some(Value::Nums(a)) if a.is_empty() => &[],
        _ => return Err(bad("XGBoost model: no trees")),
    };
    let info = model
        .get("tree_info")
        .map(Value::ints)
        .transpose()?
        .unwrap_or_default();
    if info.len() != trees_v.len() || drop.as_ref().is_some_and(|d| d.len() != trees_v.len()) {
        return Err(bad("XGBoost model: tree_info does not match the trees"));
    }
    let mut gain = vec![0.0; features];
    let mut trees = Vec::new();
    trees
        .try_reserve_exact(trees_v.len())
        .map_err(|_| bad("allocation too large"))?;
    let mut groups = Vec::with_capacity(trees_v.len());
    let mut budget = MAX_VALUES;
    for (i, tv) in trees_v.iter().enumerate() {
        let g = info[i];
        if g < 0 || g as usize >= k {
            return Err(bad("XGBoost model: a tree of an unknown class"));
        }
        let w = drop.as_ref().map_or(1.0, |d| d[i]);
        trees.push(read_tree(tv, features, w, &mut gain, &mut budget)?);
        groups.push(g as u32);
    }
    let total: f64 = gain.iter().sum();
    if total > 0.0 {
        gain.iter_mut().for_each(|v| *v /= total);
    }
    // Trees in the order boosting makes them need no group list.
    let plain = groups.iter().enumerate().all(|(i, &g)| g as usize == i % k);
    let rounds = trees.len() / k.max(1);
    let b = Booster {
        trees,
        base,
        outputs: k,
        n_features: features,
        importances: gain,
        best_round: rounds.max(1) - 1,
        groups: (!plain).then_some(groups),
        vector: false,
    };
    Ok(match kind {
        Kind::Identity | Kind::Log => XgboostModel::Regressor(FittedGradientBoostingRegressor {
            b,
            log_link: kind == Kind::Log,
        }),
        Kind::Logistic => {
            XgboostModel::Classifier(FittedGradientBoostingClassifier { b, n_classes: 2 })
        }
        Kind::Softmax => {
            XgboostModel::Classifier(FittedGradientBoostingClassifier { b, n_classes: k })
        }
    })
}

/// The largest `f64` whose `f32` rounding is below `c`: a row goes left at
/// a threshold `t` when `v ≤ t`, and in XGBoost when `(v as f32) < c`.
fn below_f32(c: f32) -> f64 {
    let p = f32::from_bits(if c > 0.0 {
        c.to_bits() - 1
    } else if c == 0.0 {
        // The negative subnormal next to zero.
        0x8000_0001
    } else {
        c.to_bits() + 1
    });
    // The values that round to p or below end at the midpoint to c.
    let hi = if c == f32::INFINITY {
        2f64.powi(128)
    } else {
        f64::from(c)
    };
    let m = (f64::from(p) + hi) / 2.0;
    if (m as f32) <= p {
        m
    } else {
        // m rounds up to c: the f64 just below.
        f64::from_bits(if m > 0.0 {
            m.to_bits() - 1
        } else if m == 0.0 {
            0x8000_0000_0000_0001
        } else {
            m.to_bits() + 1
        })
    }
}

/// One XGBoost tree, its leaves times `w`; adds each split's loss change
/// to `gain` by feature.
fn read_tree(
    tv: &Value,
    features: usize,
    w: f64,
    gain: &mut [f64],
    budget: &mut usize,
) -> Result<Tree> {
    if tv
        .get("tree_param")
        .and_then(|p| p.get("size_leaf_vector"))
        .and_then(Value::whole)
        .is_some_and(|n| n > 1)
    {
        return Err(bad("XGBoost model: leaves of several values"));
    }
    let list = |key: &str| -> Result<Vec<i64>> {
        tv.get(key)
            .map(Value::ints)
            .transpose()
            .map(Option::unwrap_or_default)
    };
    let left = list("left_children")?;
    let right = list("right_children")?;
    let feat = list("split_indices")?;
    let default_left = list("default_left")?;
    let cond = tv
        .get("split_conditions")
        .map(Value::floats)
        .transpose()?
        .unwrap_or_default();
    let n = left.len();
    if n == 0 || right.len() != n || feat.len() != n || cond.len() != n || default_left.len() != n {
        return Err(bad("XGBoost model: a tree's node lists differ in length"));
    }
    *budget = budget
        .checked_sub(n)
        .ok_or(bad("XGBoost model: too many nodes"))?;
    let types = list("split_type")?;
    let loss = tv
        .get("loss_changes")
        .map(Value::floats)
        .transpose()?
        .unwrap_or_default();
    let cat_nodes = list("categories_nodes")?;
    let cat_segs = list("categories_segments")?;
    let cat_sizes = list("categories_sizes")?;
    let cats = list("categories")?;
    if cat_segs.len() != cat_nodes.len() || cat_sizes.len() != cat_nodes.len() {
        return Err(bad("XGBoost model: category lists differ in length"));
    }
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(n)
        .map_err(|_| bad("allocation too large"))?;
    let mut values = Vec::new();
    for i in 0..n {
        if left[i] == -1 {
            nodes.push(Node::leaf(values.len() as u32));
            values.push(w * f64::from(cond[i] as f32));
            continue;
        }
        let (l, r, f) = (left[i], right[i], feat[i]);
        // Children after their parent, so walking a tree always ends.
        let (Ok(l), Ok(r)) = (usize::try_from(l), usize::try_from(r)) else {
            return Err(bad("XGBoost model: a node's children are out of order"));
        };
        if l <= i || r <= i || l >= n || r >= n || l == r {
            return Err(bad("XGBoost model: a node's children are out of order"));
        }
        if f < 0 || f as usize >= features {
            return Err(bad("XGBoost model: a split on an unknown feature"));
        }
        let c = cond[i] as f32;
        if c.is_nan() {
            return Err(bad("XGBoost model: a NaN split condition"));
        }
        if let Some(&lc) = loss.get(i) {
            if lc.is_finite() {
                gain[f as usize] += lc;
            }
        }
        nodes.push(Node {
            feature: f as u32,
            bin: 0,
            miss_left: default_left[i] != 0,
            set: NO_SET,
            threshold: below_f32(c),
            left: l as u32,
            right: r as u32,
        });
    }
    let mut sets = Vec::new();
    for (j, &node) in cat_nodes.iter().enumerate() {
        let at = usize::try_from(node)
            .ok()
            .filter(|&a| a < n && nodes[a].feature != LEAF)
            .ok_or(bad("XGBoost model: a category split on a leaf"))?;
        if types.len() == n && types[at] != 1 {
            return Err(bad("XGBoost model: a category split of the wrong type"));
        }
        let (lo, size) = (cat_segs[j], cat_sizes[j]);
        let range = usize::try_from(lo)
            .ok()
            .zip(usize::try_from(size).ok())
            .and_then(|(lo, size)| Some(lo..lo.checked_add(size)?))
            .filter(|r| r.end <= cats.len())
            .ok_or(bad("XGBoost model: bad category segments"))?;
        let mut bits: Vec<u64> = vec![0];
        for &v in &cats[range] {
            let v = usize::try_from(v)
                .ok()
                .filter(|&v| v < 1 << 20)
                .ok_or(bad("XGBoost model: a bad category"))?;
            if bits.len() <= v >> 6 {
                bits.resize((v >> 6) + 1, 0);
            }
            bits[v >> 6] |= 1 << (v & 63);
        }
        // XGBoost sends the set right and the rest, unknown codes too,
        // left; here the set goes left, so the children swap, and with
        // them the missing values' side.
        let nd = &mut nodes[at];
        std::mem::swap(&mut nd.left, &mut nd.right);
        nd.miss_left = !nd.miss_left;
        nd.threshold = f64::NEG_INFINITY;
        nd.set = u16::try_from(sets.len())
            .ok()
            .filter(|&k| k < NO_SET)
            .ok_or(bad("XGBoost model: too many category splits in one tree"))?;
        sets.push(CatSet { bits, width: 0 });
    }
    if types.len() == n {
        for (i, &t) in types.iter().enumerate() {
            if t == 1 && nodes[i].set == NO_SET {
                return Err(bad("XGBoost model: a category split without categories"));
            }
        }
    }
    // Every node reached from the root once.
    let mut seen = vec![false; n];
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            return Err(bad("XGBoost model: a node reached twice"));
        }
        if nodes[i].feature != LEAF {
            stack.push(nodes[i].left as usize);
            stack.push(nodes[i].right as usize);
        }
    }
    Ok(Tree::new(nodes, values, 1, sets))
}

impl FittedGradientBoostingRegressor {
    /// Reads an XGBoost regression model (see [`load_xgboost`]).
    pub fn from_xgboost(bytes: &[u8]) -> Result<Self> {
        match load_xgboost(bytes)? {
            XgboostModel::Regressor(m) => Ok(m),
            XgboostModel::Classifier(_) => Err(bad("the XGBoost model is a classifier")),
        }
    }
}

impl FittedGradientBoostingClassifier {
    /// Reads an XGBoost classification model (see [`load_xgboost`]).
    pub fn from_xgboost(bytes: &[u8]) -> Result<Self> {
        match load_xgboost(bytes)? {
            XgboostModel::Classifier(m) => Ok(m),
            XgboostModel::Regressor(_) => Err(bad("the XGBoost model is a regressor")),
        }
    }
}

// ---------------------------------------------------------------------------
// Parameters.

/// A booster set up from XGBoost parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum XgboostEstimator {
    /// For `reg:*` and `count:poisson` objectives.
    Regressor(GradientBoostingRegressor),
    /// For `binary:logistic`, `multi:softprob` and `multi:softmax`.
    Classifier(GradientBoostingClassifier),
}

/// What [`xgboost_params`] reads: the booster and the seed of its random
/// draws.
#[derive(Debug, Clone, PartialEq)]
pub struct XgboostConfig {
    /// The booster, set as XGBoost's parameters set it.
    pub estimator: XgboostEstimator,
    /// `seed` or `random_state` (0 by default, as XGBoost).
    pub seed: u64,
}

impl XgboostConfig {
    /// A generator seeded with [`seed`](Self::seed), for `fit`.
    pub fn rng(&self) -> Rng {
        Rng::seed_from_u64(self.seed)
    }
}

/// Sets up a booster from XGBoost's parameters, given as a JSON object as
/// Python's `json.dumps(params)` writes it, with XGBoost's own names and
/// defaults, so a params dict carries over as it is:
///
/// ```
/// use ferrostat::ml::{xgboost_params, XgboostEstimator};
///
/// let cfg = xgboost_params(r#"{"objective": "binary:logistic", "eta": 0.1,
///     "max_depth": 4, "subsample": 0.8, "reg_alpha": 0.5, "n_estimators": 300}"#).unwrap();
/// assert!(matches!(cfg.estimator, XgboostEstimator::Classifier(_)));
/// ```
///
/// The objective sets the task: `reg:squarederror` (the default),
/// `reg:absoluteerror`, `reg:quantileerror` with `quantile_alpha`,
/// `count:poisson`, `reg:gamma`, `reg:tweedie` with
/// `tweedie_variance_power`, `binary:logistic`, and `multi:softprob` or
/// `multi:softmax` with `num_class`. Every tree parameter of the `hist`
/// method is read: `eta`, `n_estimators`, `max_depth`, `min_child_weight`,
/// `gamma`, `lambda`, `alpha`, `max_delta_step`, `subsample`,
/// `colsample_bytree`, `colsample_bylevel`, `colsample_bynode`,
/// `scale_pos_weight`, `max_bin`, `monotone_constraints`,
/// `grow_policy` with `max_leaves`, `early_stopping_rounds` and `seed`,
/// and their scikit-learn aliases. A parameter that would make a different
/// model than XGBoost's, such as `booster = "dart"`, is an error rather
/// than ignored; settings that only change what XGBoost prints, and
/// `nthread`, are accepted and change nothing.
///
/// Defaults are XGBoost's: `eta` 0.3, `max_depth` 6, `min_child_weight` 1,
/// `lambda` 1, 256 bins and 100 rounds. Bin edges and the order of random
/// draws differ, and trees may have lines in their leaves or be symmetric, as
/// is this crate's default: `linear_leaves(false).symmetric(false)` on the
/// estimator gives trees of XGBoost's kind. A model trained in XGBoost itself
/// loads with [`load_xgboost`].
pub fn xgboost_params(params: &str) -> Result<XgboostConfig> {
    let doc = parse(params.as_bytes())?;
    let Value::Obj(items) = doc else {
        return Err(bad("XGBoost parameters must be a JSON object"));
    };
    let mut keys: Vec<&(String, Value)> = items.iter().collect();
    keys.sort_by(|a, b| a.0.cmp(&b.0));
    let mut reg = GradientBoostingRegressor::new(100);
    let mut cls = GradientBoostingClassifier::new(100);
    let mut objective = "reg:squarederror".to_string();
    let (mut quantile, mut power, mut classes) = (0.5, 1.5, 0usize);
    let (mut seed, mut lossguide, mut max_leaves, mut depth) = (0u64, false, 0usize, Some(6usize));
    macro_rules! both {
        ($m:ident($v:expr)) => {{
            reg = reg.$m($v);
            cls = cls.$m($v);
        }};
    }
    for (name, v) in keys {
        if *v == Value::Null {
            continue;
        }
        let num = || {
            v.num()
                .filter(|x| !x.is_nan())
                .ok_or(bad("XGBoost parameter: not a number"))
        };
        let whole = || {
            v.whole()
                .ok_or(bad("XGBoost parameter: not a whole number"))
        };
        let text = || match v {
            Value::Str(s) => s.clone(),
            Value::Num(x) => x.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => String::new(),
        };
        match name.as_str() {
            "objective" => objective = text(),
            "num_class" => classes = whole()?,
            "quantile_alpha" => quantile = num()?,
            "tweedie_variance_power" => power = num()?,
            "eta" | "learning_rate" => both!(learning_rate(num()?)),
            "n_estimators" | "num_boost_round" | "num_round" => {
                both!(n_rounds(whole()?));
            }
            "max_depth" => {
                let d = whole()?;
                depth = (d > 0).then_some(d);
            }
            "min_child_weight" => both!(min_child_weight(num()?)),
            "gamma" | "min_split_loss" => both!(gamma(num()?)),
            "lambda" | "reg_lambda" => both!(lambda(num()?)),
            "alpha" | "reg_alpha" => both!(alpha(num()?)),
            "max_delta_step" => both!(max_delta_step(num()?)),
            "subsample" => both!(subsample(num()?)),
            "colsample_bytree" => both!(colsample_bytree(num()?)),
            "colsample_bylevel" => both!(colsample_bylevel(num()?)),
            "colsample_bynode" => both!(colsample_bynode(num()?)),
            "scale_pos_weight" => cls = cls.pos_weight(num()?),
            "max_bin" => {
                let n = whole()?;
                if n < 2 {
                    return Err(bad("XGBoost parameter: max_bin must be >= 2"));
                }
                both!(max_bins(n.min(256)));
            }
            "seed" | "random_state" => seed = whole()? as u64,
            "nthread" | "n_jobs" => {
                // looma's pool sets the threads; the model is the same.
                v.num().ok_or(bad("XGBoost parameter: nthread"))?;
            }
            "monotone_constraints" => {
                let rules = monotone_rules(v)?;
                both!(monotone(&rules));
            }
            "early_stopping_rounds" => both!(early_stopping(whole()?)),
            "booster" if text() != "gbtree" => {
                return Err(bad("XGBoost parameter: only the gbtree booster"))
            }
            "tree_method" if !matches!(text().as_str(), "hist" | "auto" | "approx" | "exact") => {
                return Err(bad("XGBoost parameter: only the hist tree method"))
            }
            "grow_policy" => match text().as_str() {
                "depthwise" => lossguide = false,
                "lossguide" => lossguide = true,
                _ => return Err(bad("XGBoost parameter: unknown grow_policy")),
            },
            "max_leaves" => max_leaves = whole()?,
            "num_parallel_tree" if whole()? != 1 => {
                return Err(bad("XGBoost parameter: one tree a round"))
            }
            "sampling_method" if text() != "uniform" => {
                return Err(bad("XGBoost parameter: only uniform sampling"))
            }
            "device" if text() != "cpu" => {
                return Err(bad("XGBoost parameter: ferrostat trains on the CPU"))
            }
            "missing" if !v.num().is_some_and(f64::is_nan) => {
                return Err(bad("XGBoost parameter: missing values are NaN"))
            }
            "base_score" => {
                return Err(bad(
                    "XGBoost parameter: the base score is the targets' mean, or its log-odds",
                ))
            }
            "booster"
            | "tree_method"
            | "num_parallel_tree"
            | "sampling_method"
            | "device"
            | "missing"
            | "verbosity"
            | "silent"
            | "eval_metric"
            | "validate_parameters"
            | "disable_default_eval_metric"
            | "enable_categorical"
            | "importance_type" => {}
            _ => return Err(bad("XGBoost parameter: unknown name")),
        }
    }
    if max_leaves > 0 && !lossguide {
        return Err(bad(
            "XGBoost parameter: max_leaves needs grow_policy = lossguide",
        ));
    }
    match depth {
        Some(d) => both!(max_depth(d)),
        None if lossguide => both!(max_depth(usize::MAX)),
        None => return Err(bad("XGBoost parameter: depthwise growth needs a max_depth")),
    }
    if max_leaves > 0 {
        both!(max_leaves(max_leaves));
    }
    let estimator = match objective.as_str() {
        "reg:squarederror" | "reg:linear" => XgboostEstimator::Regressor(reg),
        "reg:absoluteerror" => XgboostEstimator::Regressor(reg.loss(Loss::AbsoluteError)),
        "reg:quantileerror" => XgboostEstimator::Regressor(reg.loss(Loss::Quantile(quantile))),
        "count:poisson" => XgboostEstimator::Regressor(reg.loss(Loss::Poisson)),
        "reg:gamma" => XgboostEstimator::Regressor(reg.loss(Loss::Gamma)),
        "reg:tweedie" => XgboostEstimator::Regressor(reg.loss(Loss::Tweedie(power))),
        "binary:logistic" => XgboostEstimator::Classifier(cls.n_classes(2)),
        "multi:softprob" | "multi:softmax" => {
            if classes < 2 {
                return Err(bad("XGBoost parameter: multi-class needs num_class >= 2"));
            }
            XgboostEstimator::Classifier(cls.n_classes(classes))
        }
        _ => return Err(bad("XGBoost parameter: objective not supported")),
    };
    Ok(XgboostConfig { estimator, seed })
}

/// XGBoost's `monotone_constraints`: `"(1,0,-1)"` or a list.
fn monotone_rules(v: &Value) -> Result<Vec<i8>> {
    let nums = match v {
        Value::Str(s) => {
            let t = s.trim().trim_matches(|c| "()[]".contains(c)).trim();
            if t.is_empty() {
                Vec::new()
            } else {
                t.split(',')
                    .map(|p| parse_num(p.trim()).ok_or(bad("XGBoost parameter: monotone")))
                    .collect::<Result<Vec<f64>>>()?
            }
        }
        _ => v.floats()?,
    };
    nums.iter()
        .map(|&r| {
            if r == -1.0 || r == 0.0 || r == 1.0 {
                Ok(r as i8)
            } else {
                Err(bad("XGBoost parameter: monotone rules are -1, 0 or 1"))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds_follow_f32_rounding() {
        let mut rng = Rng::seed_from_u64(7);
        for _ in 0..20_000 {
            let c = (rng.next_f64() - 0.5) * 10f64.powi((rng.next_u64() % 40) as i32 - 20);
            let c = c as f32;
            let t = below_f32(c);
            assert!((t as f32) < c, "{c}");
            let up = f64::from_bits(if t >= 0.0 {
                t.to_bits() + 1
            } else {
                t.to_bits() - 1
            });
            assert!((up as f32) >= c, "{c}");
        }
        for c in [
            0.0f32,
            -0.0,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            1.0,
            -1.0,
        ] {
            let t = below_f32(c);
            assert!((t as f32) < c || (c == 0.0 && (t as f32) <= c), "{c}");
        }
    }

    #[test]
    fn json_and_ubjson_read_alike() {
        let j =
            parse(br#"{"a": [1, 2.5, -3e2], "b": {"c": "x\u00e9"}, "d": [true, null]}"#).unwrap();
        assert_eq!(j.get("a"), Some(&Value::Nums(vec![1.0, 2.5, -300.0])));
        assert_eq!(
            j.get("b").and_then(|b| b.get("c")),
            Some(&Value::Str("xé".into()))
        );
        // {"a": [1, 2] (typed int8), "s": "hi"}
        let u = b"{U\x01a[$i#U\x02\x01\x02U\x01sSU\x02hi}";
        let v = parse(u).unwrap();
        assert_eq!(v.get("a"), Some(&Value::Nums(vec![1.0, 2.0])));
        assert_eq!(v.get("s"), Some(&Value::Str("hi".into())));
        assert!(parse(b"{U\x01a[$i#U\xff").is_err());
        assert!(parse(b"[1, 2").is_err());
        assert!(parse(&[b'['; 1000]).is_err());
    }
}
