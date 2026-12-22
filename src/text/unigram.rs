//! SentencePiece's Unigram tokenizer, as XLM-RoBERTa's.

use crate::error::{Result, StatError};
use std::cell::RefCell;

/// A space before a word.
const SPACE: &str = "▁";

/// Splits each word, with ▁ for the space before it, into the pieces whose
/// scores add up to the most, runs of characters in no piece becoming one
/// unknown token.
///
/// ```
/// use ferrostat::text::Unigram;
///
/// let pieces = ["<unk>", "▁", "▁he", "llo", "l", "o", "▁hello"];
/// let scores = [0.0, -3.0, -4.0, -5.0, -6.0, -6.0, -20.0];
/// let tok = Unigram::new(&pieces, &scores, 0, &[])?;
/// assert_eq!(tok.encode("hello  hell"), [2, 3, 2, 4, 4]);
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Unigram {
    /// The pieces end to end, and where each starts, in order of their
    /// bytes.
    bytes: Vec<u8>,
    starts: Vec<u32>,
    ids: Vec<u32>,
    scores: Vec<f64>,
    /// Where the pieces of each first byte start.
    first: Vec<u32>,
    unknown: u32,
    cost: f64,
    prefix: bool,
}

/// The best split of a word up to each byte: its score, where its last
/// piece starts, and that piece.
#[derive(Default)]
struct Scratch {
    word: String,
    best: Vec<(f64, u32, u32)>,
    back: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

impl Unigram {
    /// The tokenizer of `pieces`, whose ids are their positions, with their
    /// `scores`. `special` are those that never stand for text, as the
    /// `unknown` one never does. Of equal pieces the first counts.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] unless there are as many scores,
    /// and [`StatError::InvalidParameter`] if `unknown` is no piece or a
    /// score is NaN.
    #[allow(clippy::cast_possible_truncation)]
    pub fn new<S: AsRef<str>>(
        pieces: &[S],
        scores: &[f64],
        unknown: u32,
        special: &[u32],
    ) -> Result<Self> {
        if pieces.len() != scores.len() {
            return Err(StatError::DimensionMismatch {
                expected: pieces.len(),
                found: scores.len(),
            });
        }
        let size: usize = pieces.iter().map(|p| p.as_ref().len()).sum();
        if unknown as usize >= pieces.len() || u32::try_from(size.max(pieces.len())).is_err() {
            return Err(StatError::InvalidParameter("no such pieces"));
        }
        if scores.iter().any(|s| s.is_nan()) {
            return Err(StatError::NaNInput);
        }
        let of = |i: u32| pieces[i as usize].as_ref().as_bytes();
        let mut ids: Vec<u32> = (0..pieces.len() as u32).collect();
        // Special tokens hide the text that spells them, equal pieces too.
        let mut hidden: Vec<&[u8]> = special
            .iter()
            .filter(|&&i| (i as usize) < pieces.len())
            .map(|&i| of(i))
            .collect();
        hidden.push(of(unknown));
        hidden.sort_unstable();
        ids.retain(|&i| !of(i).is_empty() && hidden.binary_search(&of(i)).is_err());
        ids.sort_unstable_by(|&a, &b| of(a).cmp(of(b)).then(a.cmp(&b)));
        ids.dedup_by(|b, a| of(*a) == of(*b));
        let mut bytes = Vec::with_capacity(size);
        let mut starts = Vec::with_capacity(ids.len() + 1);
        let mut first = vec![0u32; 257];
        for &i in &ids {
            starts.push(bytes.len() as u32);
            bytes.extend_from_slice(of(i));
            first[usize::from(of(i)[0]) + 1] += 1;
        }
        starts.push(bytes.len() as u32);
        for b in 0..256 {
            first[b + 1] += first[b];
        }
        let low = scores.iter().fold(0.0f64, |m, &s| m.min(s));
        Ok(Self {
            scores: ids.iter().map(|&i| scores[i as usize]).collect(),
            bytes,
            starts,
            ids,
            first,
            unknown,
            // An unknown character costs more than any piece, as in
            // SentencePiece.
            cost: low - 10.0,
            prefix: true,
        })
    }

    /// Whether the first word has a space before it too, as it does unless
    /// set.
    #[must_use]
    pub fn space_first(mut self, on: bool) -> Self {
        self.prefix = on;
        self
    }

    /// The ids of the tokens of `s`.
    #[must_use]
    pub fn encode(&self, s: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_into(s, usize::MAX, &mut out);
        out
    }

    /// Appends the first `most` ids of the tokens of `s` to `out`.
    /// Allocates nothing once `out` and this thread's scratch have grown.
    pub fn encode_into(&self, s: &str, most: usize, out: &mut Vec<u32>) {
        let base = out.len();
        SCRATCH.with(|sc| {
            let mut guard = sc.try_borrow_mut();
            let mut local = Scratch::default();
            let sc: &mut Scratch = match guard.as_deref_mut() {
                Ok(g) => g,
                Err(_) => &mut local,
            };
            for w in s.split_whitespace() {
                if out.len() - base >= most {
                    break;
                }
                sc.word.clear();
                if self.prefix || out.len() > base {
                    sc.word.push_str(SPACE);
                }
                sc.word.push_str(w);
                self.word(sc);
                out.extend(sc.back.iter().rev());
            }
        });
        out.truncate(base.saturating_add(most));
    }

    /// The pieces among `[lo, hi)`, which are the same up to byte `depth`,
    /// whose next byte is `b`.
    fn narrow(&self, [lo, hi]: [usize; 2], depth: usize, b: u8) -> [usize; 2] {
        // Pieces that end here come first, as if by a byte below all.
        let next = |i: usize| {
            let (s, e) = (self.starts[i] as usize, self.starts[i + 1] as usize);
            self.bytes[s..e].get(depth).map_or(-1, |&b| i32::from(b))
        };
        let find = |lo: usize, limit: i32| {
            let (mut a, mut z) = (lo, hi);
            while a < z {
                let m = usize::midpoint(a, z);
                if next(m) < limit {
                    a = m + 1;
                } else {
                    z = m;
                }
            }
            a
        };
        let a = find(lo, i32::from(b));
        [a, find(a, i32::from(b) + 1)]
    }

    /// Finds the best split of `sc.word`, and leaves its tokens in
    /// `sc.back`, the last one first.
    #[allow(clippy::cast_possible_truncation)]
    fn word(&self, sc: &mut Scratch) {
        let Scratch { word, best, back } = sc;
        let w = word.as_bytes();
        best.clear();
        best.resize(w.len() + 1, (f64::NEG_INFINITY, 0, self.unknown));
        best[0].0 = 0.0;
        for (start, c) in word.char_indices() {
            let so_far = best[start].0;
            if so_far == f64::NEG_INFINITY {
                continue;
            }
            let mut offer = |end: usize, score: f64, id: u32| {
                if score > best[end].0 {
                    best[end] = (score, start as u32, id);
                }
            };
            // One character on its own may always be unknown.
            offer(start + c.len_utf8(), so_far + self.cost, self.unknown);
            let b = usize::from(w[start]);
            let mut at = [self.first[b] as usize, self.first[b + 1] as usize];
            let mut end = start + 1;
            while at[0] < at[1] {
                let i = at[0];
                // The piece that ends here, if any, is the first.
                if (self.starts[i + 1] - self.starts[i]) as usize == end - start {
                    offer(end, so_far + self.scores[i], self.ids[i]);
                }
                let Some(&b) = w.get(end) else {
                    break;
                };
                at = self.narrow(at, end - start, b);
                end += 1;
            }
        }
        back.clear();
        let mut i = w.len();
        while i > 0 {
            let (_, from, id) = best[i];
            // A run of unknown characters is one token.
            if id != self.unknown || back.last() != Some(&id) {
                back.push(id);
            }
            i = from as usize;
        }
    }
}
