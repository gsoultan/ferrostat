//! How networks of one shape lie in memory, and the sources of their kernels.

use super::super::dialect::{Dialect, Ty};
use super::super::nets::KNOTS;
use super::super::text::{source, Text};
use super::{rows, step, turn};

/// Steps from a knot to the next in the places that the rows of a table have:
/// what 12 of their 16 bits tell apart.
pub(super) const STEPS: f32 = 4096.0;
/// Numbers of a column's lines: where each starts and how much it rises in one
/// of those steps.
pub(super) const LINE: usize = 2 * (KNOTS - 1);
/// One, in what bending is worth everywhere: a whole number, so that any order
/// of adding to it comes to the same.
const WHOLE: f32 = 1_048_576.0;

/// The threads of a group that moves weights, and of the largest that takes
/// networks through a step.
pub(super) const THREADS: usize = 128;

/// How the networks of one shape lie in memory, and how groups share the work.
///
/// Weights lie in blocks of 16 inputs by 16 outputs, by inputs first. Of each
/// half of a block's inputs every thread of a wave has four weights that lie
/// next to one another, from two inputs to two outputs. The pieces of a column
/// that bends lie like 16 inputs.
pub(super) struct Sizes {
    pub columns: usize,
    /// The columns that bend, which are the first.
    pub bend: usize,
    pub hidden: Vec<usize>,
    pub answers: usize,
    pub kind: usize,
    /// Waves of a group, and how many blocks of sixteen rows each takes.
    pub waves: usize,
    pub tall: usize,
    /// Blocks of 16 columns that enter together, and how often such do.
    pub wide: usize,
    pub chunks: usize,
    /// Words of a row of the table.
    pub stride: usize,
    /// Where each layer's weights and biases start among a network's numbers.
    pub at: Vec<usize>,
    pub bias: Vec<usize>,
    /// Where those that AdamW moves start: all biases, then the last weights.
    pub own: usize,
    /// A network's numbers.
    pub size: usize,
    /// Where what a step computes with starts among the words that it has of a
    /// network: each layer's biases and then its weights as they take rows
    /// forward, then the weights as they take slopes back, the last layer's
    /// first. All are halved, and biases stand twice, for both rows of a thread.
    pub start: Vec<usize>,
    pub ahead: Vec<usize>,
    pub back: Vec<usize>,
    pub now: usize,
}

impl Sizes {
    /// The rows that a group takes.
    pub fn rows(&self) -> usize {
        16 * self.waves * self.tall
    }

    /// Where the numbers of a network lie, in the order that the CPU has them
    /// in: weights by their inputs and the biases of each layer, with those of
    /// the pieces after the first weights where columns bend, whose knots start
    /// at `cells`. Those of the pieces count on from the end of the others.
    pub fn places(&self, cells: &[usize]) -> Vec<u32> {
        let at = |from: usize, row: usize, col: usize, outs: usize| {
            let block = row / 16 * outs.div_ceil(16) + col / 16;
            let own = (col % 16 / 2 * 4 + row % 8 / 2) * 4 + col % 2 * 2 + row % 2;
            (from + block * 256 + row % 16 / 8 * 128 + own) as u32
        };
        let mut all = Vec::new();
        for (l, (inputs, out)) in self.layers().enumerate() {
            let place = |row: usize| (0..out).map(move |col| at(self.at[l], row, col, out));
            all.extend((0..inputs).flat_map(place));
            if l == 0 {
                for (c, w) in cells.windows(2).take(self.bend).enumerate() {
                    let from = self.size + c * out * 16;
                    let place = |k: usize| (0..out).map(move |col| at(from, k, col, out));
                    all.extend((0..w[1] - w[0] - 1).flat_map(place));
                }
            }
            let bias = |c: usize| c / 16 * 16 + c % 8 / 2 * 4 + c % 16 / 8 * 2 + c % 2;
            all.extend((0..out).map(|col| (self.bias[l] + bias(col)) as u32));
        }
        all
    }

    /// Where among those of all `networks` the number of one that `places` puts
    /// at `at` is.
    pub fn whole(&self, at: u32, net: usize, networks: usize) -> usize {
        let at = at as usize;
        match at.checked_sub(self.size) {
            Some(at) => networks * self.size + net * self.bend * self.hidden[0] * 16 + at,
            None => net * self.size + at,
        }
    }

    /// The inputs of a layer.
    pub fn inputs(&self, l: usize) -> usize {
        l.checked_sub(1).map_or(self.columns, |l| self.hidden[l])
    }

    /// The blocks of 16 inputs that a layer has weights for.
    pub fn side(&self, l: usize) -> usize {
        (l.checked_sub(1)).map_or(self.wide * self.chunks, |l| self.hidden[l] / 16)
    }

    /// The inputs and outputs of each layer.
    pub fn layers(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let outs = self.hidden.iter().copied().chain([self.answers]);
        outs.enumerate().map(|(l, out)| (self.inputs(l), out))
    }

    pub fn new(columns: usize, bend: usize, outs: &[usize], kind: usize) -> Option<Self> {
        /// The bytes that a group may share.
        const ROOM: usize = 48 << 10;
        let (&answers, hidden) = outs.split_last()?;
        let fits = |h: &usize| h % 16 == 0 && (32..=64).contains(h);
        if columns == 0 || hidden.is_empty() || !hidden.iter().all(fits) || answers > 64 {
            return None;
        }
        let words = step::Room::new(columns, bend, hidden, answers).words;
        let blocks = ROOM / (4 * words);
        let waves = [4, 2, 1].into_iter().find(|&w| w <= blocks)?;
        // A thread's registers have room for what two blocks need.
        let tall = (blocks / waves).min(2);
        let wide = columns.div_ceil(16).min(2);
        let chunks = columns.div_ceil(16 * wide);
        let (mut at, mut bias, mut size) = (Vec::new(), Vec::new(), 0);
        for (p, h) in std::iter::once(16 * wide * chunks)
            .chain(hidden.iter().copied())
            .zip(hidden)
        {
            at.push(size);
            size += p * h;
        }
        let own = size;
        for h in outs {
            bias.push(size);
            size += h.next_multiple_of(16);
        }
        at.push(size);
        size += hidden[hidden.len() - 1] * answers.next_multiple_of(16);
        // Two weights to a word.
        let half = |l: usize| {
            let end = at.get(l + 1).copied().filter(|_| l + 1 < hidden.len());
            (end.unwrap_or(if l < hidden.len() { own } else { size }) - at[l]) / 2
        };
        let mut now = 0;
        let mut take = |n: usize| {
            now += n;
            now - n
        };
        let (mut start, mut ahead) = (Vec::new(), Vec::new());
        for (l, h) in outs.iter().enumerate() {
            start.push(take(2 * h.next_multiple_of(16)));
            ahead.push(take(half(l)));
        }
        let mut back = vec![0; outs.len()];
        (1..outs.len()).rev().for_each(|l| back[l] = take(half(l)));
        Some(Self {
            columns,
            bend,
            hidden: hidden.to_vec(),
            answers,
            kind,
            waves,
            tall,
            wide,
            chunks,
            stride: match columns.div_ceil(8) + 1 {
                n if n % 4 == 3 => 4 * n + 4,
                n => 4 * n,
            },
            at,
            bias,
            own,
            size,
            start,
            ahead,
            back,
            now,
        })
    }
}

/// The kernels of networks of one shape: a step's, that which tells how much
/// they lose, and that which moves their weights. `ways` says how these move.
pub(super) fn sources(d: Dialect, s: &Sizes, ways: &str) -> [String; 3] {
    use Ty::{F, I};
    let consts = format!(
        "#define PIECES {}\n#define THREADS {THREADS}\n#define STEPS {STEPS:?}f\n\
         #define WHOLE {WHOLE:?}f\n{}{ways}",
        KNOTS - 1,
        step::consts(s)
    );
    let one = |helps: &[&str], outs: &[Ty], ins: &[Ty], params: &[&str], body: &str| {
        let mut all = vec![consts.as_str(), step::HELP];
        all.extend(helps);
        let t = Text {
            outs,
            ins,
            params,
            body,
        };
        source(d, &all, &t)
    };
    let ins = &[I, I, F, F, I, I];
    let helps = |learns: &'static str| {
        let mut all = vec![learns];
        all.extend(step::helps(s));
        all
    };
    let own = turn::helps(s);
    [
        one(
            &helps("#define LEARNS true\n"),
            &[F, F],
            ins,
            &["parts", "bent", "rows", "first", "each", "lift"],
            &step::body(s, false),
        ),
        one(
            &helps("#define LEARNS false\n"),
            &[F, F],
            ins,
            &["parts", "bent", "rows", "first"],
            &step::body(s, true),
        ),
        one(
            &[&own[0], &own[1]],
            &[F, F, F, F, I, I],
            &[F, F, F, F],
            &[
                "nets", "bent", "parts", "by", "turned", "stay", "bend", "fall", "rate", "keep",
                "root",
            ],
            &turn::body(s),
        ),
    ]
}

/// The kernel that makes records of rows of numbers.
pub(super) fn placing(d: Dialect) -> String {
    let t = Text {
        outs: &[Ty::I],
        ins: &[Ty::F, Ty::F, Ty::I],
        params: &["first", "rows", "d", "stride"],
        body: rows::PLACE,
    };
    let consts = format!("#define PIECES {}\n#define STEPS {STEPS:?}f\n", KNOTS - 1);
    source(d, &[&consts], &t)
}

/// The kernel that puts rows in an order for each network.
pub(super) fn shuffle(d: Dialect) -> String {
    let t = Text {
        outs: &[Ty::I],
        ins: &[],
        params: &["nets", "rows", "low", "high"],
        body: rows::SHUFFLE,
    };
    source(d, &[rows::MIX], &t)
}
