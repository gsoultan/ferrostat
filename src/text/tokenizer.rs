//! BERT's WordPiece tokenizer, matching Hugging Face's `BertTokenizer`
//! (basic tokenization then greedy longest-match WordPiece).

use std::collections::HashMap;

use super::unicode::{
    CONTROLS, NONSPACING_MARKS, PUNCTUATION, SPACE_SEPARATORS, STRIPPED, STRIPPED_CHARS,
};
use crate::error::{Result, StatError};

/// Padding.
pub const PAD: &str = "[PAD]";
/// Unknown word.
pub const UNK: &str = "[UNK]";
/// Start of a text (its vector classifies the text).
pub const CLS: &str = "[CLS]";
/// End of a text or separator between two.
pub const SEP: &str = "[SEP]";
/// A masked token (for masked-language-model training).
pub const MASK: &str = "[MASK]";
/// The prefix of a word piece that continues a word.
const PIECE: &str = "##";

pub(super) fn in_ranges(table: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    table
        .binary_search_by(|&(a, b)| {
            if b < c {
                std::cmp::Ordering::Less
            } else if a > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// BERT's whitespace: space, tab, newline, carriage return, category Zs.
fn is_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r') || in_ranges(&SPACE_SEPARATORS, c)
}

/// BERT's control characters: category C except tab, newline, return.
fn is_control(c: char) -> bool {
    in_ranges(&CONTROLS, c)
}

/// BERT's punctuation: ASCII symbols and category P.
fn is_punctuation(c: char) -> bool {
    let u = c as u32;
    (33..=47).contains(&u)
        || (58..=64).contains(&u)
        || (91..=96).contains(&u)
        || (123..=126).contains(&u)
        || in_ranges(&PUNCTUATION, c)
}

/// The CJK ideograph blocks BERT splits character by character.
fn is_cjk(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0x20000..=0x2A6DF).contains(&u)
        || (0x2A700..=0x2B73F).contains(&u)
        || (0x2B740..=0x2B81F).contains(&u)
        || (0x2B820..=0x2CEAF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || (0x2F800..=0x2FA1F).contains(&u)
}

/// Appends `c` decomposed (NFD) without its combining marks.
fn push_stripped(c: char, out: &mut String) {
    if in_ranges(&NONSPACING_MARKS, c) {
        return;
    }
    let u = c as u32;
    // Hangul syllables decompose algorithmically into their jamo.
    if (0xAC00..=0xD7A3).contains(&u) {
        let s = u - 0xAC00;
        let (l, v, t) = (0x1100 + s / 588, 0x1161 + (s % 588) / 28, 0x11A7 + s % 28);
        for j in [l, v] {
            if let Some(ch) = char::from_u32(j) {
                out.push(ch);
            }
        }
        if t != 0x11A7 {
            if let Some(ch) = char::from_u32(t) {
                out.push(ch);
            }
        }
        return;
    }
    match STRIPPED.binary_search_by_key(&u, |e| e.0) {
        Ok(i) => {
            let (_, at, len) = STRIPPED[i];
            let (at, len) = (usize::from(at), usize::from(len));
            for &x in STRIPPED_CHARS.get(at..at + len).unwrap_or(&[]) {
                if let Some(ch) = char::from_u32(x) {
                    out.push(ch);
                }
            }
        }
        Err(_) => out.push(c),
    }
}

/// A fast hasher for the fixed vocabulary (FxHash's multiply-rotate);
/// lookups cannot grow the table, so collisions cannot be forced.
#[derive(Debug, Clone, Copy, Default)]
struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let mut h = self.0;
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(*w)).wrapping_mul(K);
        }
        for &b in rest {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }
}

type Ids = HashMap<String, u32, std::hash::BuildHasherDefault<Fx>>;

/// Reused buffers, one set per thread, so encoding never allocates once
/// warm.
#[derive(Default)]
struct Scratch {
    word: String,
    norm: String,
    piece: String,
    ids: Vec<u32>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// A WordPiece tokenizer. Uncased (the default) lowercases and strips
/// accents as `bert-base-uncased` does; cased keeps both.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    tokens: Vec<String>,
    ids: Ids,
    cased: bool,
    max_word: usize,
    unk: u32,
    cls: u32,
    sep: u32,
    pad: u32,
}

impl Tokenizer {
    /// A tokenizer for `vocab`, each token's id its position; missing
    /// special tokens are appended.
    pub fn new<S: AsRef<str>>(vocab: &[S]) -> Self {
        let mut t = Self {
            tokens: Vec::with_capacity(vocab.len() + 5),
            ids: Ids::with_capacity_and_hasher(
                vocab.len() + 5,
                std::hash::BuildHasherDefault::default(),
            ),
            cased: false,
            max_word: 100,
            unk: 0,
            cls: 0,
            sep: 0,
            pad: 0,
        };
        for v in vocab {
            t.add(v.as_ref());
        }
        for s in [PAD, UNK, CLS, SEP, MASK] {
            t.add(s);
        }
        t.unk = t.ids.get(UNK).copied().unwrap_or(0);
        t.cls = t.id(CLS);
        t.sep = t.id(SEP);
        t.pad = t.id(PAD);
        t
    }

    /// Reads a `vocab.txt` (one token per line, as BERT ships it).
    pub fn from_vocab_text(text: &str) -> Self {
        let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
        Self::new(&lines)
    }

    /// Keeps case and accents (for cased models).
    pub fn cased(mut self, on: bool) -> Self {
        self.cased = on;
        self
    }

    /// Words longer than this many characters become `[UNK]` (100).
    pub fn max_word(mut self, n: usize) -> Self {
        self.max_word = n;
        self
    }

    fn add(&mut self, tok: &str) {
        if !self.ids.contains_key(tok) {
            self.ids.insert(tok.to_owned(), self.tokens.len() as u32);
            self.tokens.push(tok.to_owned());
        }
    }

    /// The number of tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the vocabulary is empty (never: special tokens are added).
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The tokens in id order.
    pub fn vocab(&self) -> &[String] {
        &self.tokens
    }

    /// The id of `tok`, or `[UNK]`'s.
    pub fn id(&self, tok: &str) -> u32 {
        self.ids.get(tok).copied().unwrap_or(self.unk)
    }

    /// The token of `id`, or `[UNK]`.
    pub fn token(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map_or(UNK, String::as_str)
    }

    /// `[PAD]`'s id.
    pub fn pad_id(&self) -> u32 {
        self.pad
    }

    /// Calls `emit` with each basic word of `s` (BERT's basic
    /// tokenization) until it returns false. `word` and `norm` are
    /// scratch.
    fn scan(
        &self,
        s: &str,
        word: &mut String,
        norm: &mut String,
        emit: &mut impl FnMut(&str) -> bool,
    ) {
        word.clear();
        for ch in s.chars() {
            if ch.is_ascii() {
                match ch {
                    ' ' | '\t' | '\n' | '\r' => {
                        if !self.flush(word, norm, emit) {
                            return;
                        }
                    }
                    '\0'..='\x1f' | '\x7f' => {}
                    _ => word.push(ch),
                }
            } else if ch == '\u{FFFD}' || is_control(ch) {
            } else if is_whitespace(ch) {
                if !self.flush(word, norm, emit) {
                    return;
                }
            } else if is_cjk(ch) {
                if !self.flush(word, norm, emit) {
                    return;
                }
                let mut b = [0u8; 4];
                if !emit(ch.encode_utf8(&mut b)) {
                    return;
                }
            } else {
                word.push(ch);
            }
        }
        self.flush(word, norm, emit);
    }

    /// Normalizes the pending word (lowercase and strip accents when
    /// uncased) and emits it split at punctuation; false once `emit` is.
    fn flush(
        &self,
        word: &mut String,
        norm: &mut String,
        emit: &mut impl FnMut(&str) -> bool,
    ) -> bool {
        if word.is_empty() {
            return true;
        }
        let w: &str = if self.cased {
            word
        } else if word.is_ascii() {
            word.make_ascii_lowercase();
            word
        } else {
            norm.clear();
            for ch in word.chars().flat_map(char::to_lowercase) {
                push_stripped(ch, norm);
            }
            norm
        };
        let mut go = true;
        let mut from = 0;
        for (i, ch) in w.char_indices() {
            let p = if ch.is_ascii() {
                ch.is_ascii_punctuation()
            } else {
                is_punctuation(ch)
            };
            if p {
                if i > from {
                    go = emit(&w[from..i]);
                }
                from = i + ch.len_utf8();
                if !go || !emit(&w[i..from]) {
                    go = false;
                    break;
                }
            }
        }
        if go && from < w.len() {
            go = emit(&w[from..]);
        }
        word.clear();
        go
    }

    /// The WordPiece ids of `word` (longest vocabulary piece first, from
    /// the left) into `out`, or `[UNK]` when some part has none.
    fn pieces(&self, word: &str, piece: &mut String, out: &mut Vec<u32>) {
        out.clear();
        if word.chars().nth(self.max_word).is_some() {
            out.push(self.unk);
            return;
        }
        let mut start = 0;
        while start < word.len() {
            let mut end = word.len();
            let found = loop {
                let id = if start == 0 {
                    self.ids.get(&word[..end])
                } else {
                    piece.clear();
                    piece.push_str(PIECE);
                    piece.push_str(&word[start..end]);
                    self.ids.get(piece.as_str())
                };
                if let Some(&id) = id {
                    break Some(id);
                }
                end -= 1;
                while end > start && !word.is_char_boundary(end) {
                    end -= 1;
                }
                if end == start {
                    break None;
                }
            };
            match found {
                Some(id) => out.push(id),
                None => {
                    out.clear();
                    out.push(self.unk);
                    return;
                }
            }
            start = end;
        }
    }

    /// BERT's basic tokenization: words and punctuation, normalized.
    pub fn words(&self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let (mut w, mut n) = (String::new(), String::new());
        self.scan(s, &mut w, &mut n, &mut |x| {
            out.push(x.to_owned());
            true
        });
        out
    }

    /// The WordPiece tokens of `s`.
    pub fn tokens(&self, s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let (mut w, mut n, mut p, mut ids) =
            (String::new(), String::new(), String::new(), Vec::new());
        self.scan(s, &mut w, &mut n, &mut |x| {
            self.pieces(x, &mut p, &mut ids);
            out.extend(ids.iter().map(|&i| self.token(i).to_owned()));
            true
        });
        out
    }

    /// `[CLS]`, the ids of `s`'s tokens and `[SEP]`, cut or padded with
    /// `[PAD]` to `length`: one input row of a BERT.
    pub fn encode(&self, s: &str, length: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(length);
        self.encode_into(s, length, &mut ids);
        ids
    }

    /// [`encode`](Self::encode) appending to `out`; allocates nothing
    /// once `out` and this thread's scratch have grown.
    pub fn encode_into(&self, s: &str, length: usize, out: &mut Vec<u32>) {
        let base = out.len();
        out.resize(base + length, self.pad);
        if let Some(row) = out.get_mut(base..) {
            self.fill(s, row);
        }
    }

    /// Encodes `texts` into `out` (`texts.len()` rows of `length` ids)
    /// in parallel; allocates nothing once each thread is warm.
    pub fn encode_batch<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        length: usize,
        out: &mut [u32],
    ) -> Result<()> {
        if out.len() != texts.len() * length {
            return Err(StatError::DimensionMismatch {
                expected: texts.len() * length,
                found: out.len(),
            });
        }
        crate::ml::par::rows(out, length, 64 * length, |first, block| {
            for (r, row) in block.chunks_mut(length).enumerate() {
                if let Some(t) = texts.get(first + r) {
                    self.fill(t.as_ref(), row);
                }
            }
        });
        Ok(())
    }

    /// Calls `emit` with the first `most` ids of `s`'s tokens.
    pub(crate) fn each_id(&self, s: &str, most: usize, emit: &mut impl FnMut(u32)) {
        if most == 0 {
            return;
        }
        SCRATCH.with(|sc| {
            let mut guard = sc.try_borrow_mut();
            let mut local = Scratch::default();
            let sc: &mut Scratch = match guard.as_deref_mut() {
                Ok(g) => g,
                Err(_) => &mut local,
            };
            let Scratch {
                word,
                norm,
                piece,
                ids,
            } = sc;
            let mut left = most;
            self.scan(s, word, norm, &mut |x| {
                self.pieces(x, piece, ids);
                for &i in ids.iter().take(left) {
                    emit(i);
                }
                left -= ids.len().min(left);
                left > 0
            });
        });
    }

    /// Writes one encoded row (`[CLS]`, ids, `[SEP]`, padding) to `row`.
    fn fill(&self, s: &str, row: &mut [u32]) {
        let length = row.len();
        if length == 0 {
            return;
        }
        row.fill(self.pad);
        row[0] = self.cls;
        let mut n = 1;
        self.each_id(s, length.saturating_sub(2), &mut |i| {
            row[n] = i;
            n += 1;
        });
        if let Some(e) = row.get_mut(n) {
            *e = self.sep;
        }
    }

    /// Joins tokens back into text, gluing `##` pieces to their words.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            let t = self.token(id);
            if [PAD, CLS, SEP].contains(&t) {
                continue;
            }
            match t.strip_prefix(PIECE) {
                Some(rest) => s.push_str(rest),
                None => {
                    if !s.is_empty() {
                        s.push(' ');
                    }
                    s.push_str(t);
                }
            }
        }
        s
    }
}

/// A vocabulary of at most `size` tokens for `texts` (mimir's
/// `BuildVocab`): the special tokens, every character the texts hold,
/// alone and as a word piece (so no word is unreadable), then the most
/// common words and word endings (up to four characters), alternating.
pub fn build_vocab<S: AsRef<str>>(texts: &[S], size: usize) -> Result<Vec<String>> {
    if size < 5 {
        return Err(StatError::InvalidParameter(
            "a vocabulary needs at least 5 tokens",
        ));
    }
    let t = Tokenizer::new::<&str>(&[]);
    let mut words: HashMap<String, usize> = HashMap::new();
    for s in texts {
        for w in t.words(s.as_ref()) {
            *words.entry(w).or_insert(0) += 1;
        }
    }
    let mut vocab: Vec<String> = [PAD, UNK, CLS, SEP, MASK]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let mut seen: std::collections::HashSet<String> = vocab.iter().cloned().collect();
    let mut add = |v: &str, vocab: &mut Vec<String>| {
        if vocab.len() < size && seen.insert(v.to_owned()) {
            vocab.push(v.to_owned());
        }
    };
    let by_count = |m: &HashMap<String, usize>| -> Vec<String> {
        let mut k: Vec<(&String, &usize)> = m.iter().collect();
        k.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        k.into_iter().map(|(s, _)| s.clone()).collect()
    };
    let mut chars: HashMap<String, usize> = HashMap::new();
    let mut endings: HashMap<String, usize> = HashMap::new();
    for (w, &n) in &words {
        let cs: Vec<char> = w.chars().collect();
        for (i, c) in cs.iter().enumerate() {
            let key = if i > 0 {
                format!("{PIECE}{c}")
            } else {
                c.to_string()
            };
            *chars.entry(key).or_insert(0) += n;
        }
        for i in 1..cs.len().min(5) {
            let e: String = cs[cs.len() - i..].iter().collect();
            *endings.entry(format!("{PIECE}{e}")).or_insert(0) += n;
        }
    }
    for c in by_count(&chars) {
        add(&c, &mut vocab);
    }
    let (ws, es) = (by_count(&words), by_count(&endings));
    let mut i = 0;
    while vocab.len() < size && (i < ws.len() || i < es.len()) {
        if let Some(w) = ws.get(i) {
            add(w, &mut vocab);
        }
        if i % 2 == 0 {
            if let Some(e) = es.get(i / 2) {
                add(e, &mut vocab);
            }
        }
        i += 1;
    }
    Ok(vocab)
}
