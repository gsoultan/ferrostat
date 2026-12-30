//! How networks of one shape lie in memory, and the sources of their kernels.

use super::super::dialect::{Dialect, Ty};
use super::super::nets::KNOTS;
use super::super::text::{source, Text};
use super::{rows, step, turn};

/// Steps from a knot to the next in the places that the rows of a table have.
const STEPS: f32 = 4095.0;
/// What the slopes by sums are multiplied by before 16 bits take them.
const LIFT: f32 = 16.0;
/// One, in what bending is worth everywhere: a whole number, so that any order
/// of adding to it comes to the same.
const WHOLE: f32 = 1_048_576.0;

/// The threads of a group that moves weights, and of the largest that takes
/// networks through a step.
pub(super) const THREADS: usize = 128;

/// How the networks of one shape lie in memory, and how groups share the work.
pub(super) struct Sizes {
    pub columns: usize,
    /// The columns that bend, which are the first.
    pub bend: usize,
    pub hidden: Vec<usize>,
    pub answers: usize,
    pub kind: usize,
    /// Waves of a group, and how often each takes sixteen rows.
    pub waves: usize,
    pub rounds: usize,
    /// Words of a row of the table.
    pub stride: usize,
    /// Where each layer's weights and biases start among a network's numbers.
    pub at: Vec<usize>,
    pub bias: Vec<usize>,
    /// Where those that AdamW moves start: all biases, then the last weights.
    pub own: usize,
    /// A network's numbers.
    pub size: usize,
}

impl Sizes {
    /// The rows that a group takes.
    pub fn rows(&self) -> usize {
        16 * self.waves * self.rounds
    }

    /// Where the numbers of a network lie, in the order that the CPU has them
    /// in: weights by their inputs and the biases of each layer, with those of
    /// the pieces after the first weights where columns bend, whose knots start
    /// at `cells`. Those of the pieces count on from the end of the others.
    pub fn places(&self, cells: &[usize]) -> Vec<u32> {
        let at = |from: usize, row: usize, col: usize, outs: usize| {
            let block = row / 16 * outs.div_ceil(8) + col / 8;
            let own = (row % 8 * 4 + col % 4) * 4 + row % 16 / 8 + col % 8 / 4 * 2;
            (from + block * 128 + own) as u32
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
            all.extend((0..out).map(|col| (self.bias[l] + col) as u32));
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

    /// The inputs and outputs of each layer.
    pub fn layers(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let outs = self.hidden.iter().copied().chain([self.answers]);
        std::iter::once(self.columns)
            .chain(self.hidden.iter().copied())
            .zip(outs)
    }

    pub fn new(columns: usize, bend: usize, outs: &[usize], kind: usize) -> Option<Self> {
        /// The bytes that a group may share.
        const ROOM: usize = 48 << 10;
        let (&answers, hidden) = outs.split_last()?;
        let fits = |h: &usize| h % 16 == 0 && (32..=64).contains(h);
        if hidden.is_empty() || !hidden.iter().all(fits) || answers > 64 {
            return None;
        }
        let blocks = columns.div_ceil(8)
            + bend.div_ceil(8)
            + hidden.iter().map(|h| h / 8).sum::<usize>()
            + answers.div_ceil(8);
        let waves = [4, 2, 1].into_iter().find(|w| w * blocks * 512 <= ROOM)?;
        let (mut at, mut bias, mut size) = (Vec::new(), Vec::new(), 0);
        for (p, h) in std::iter::once(columns)
            .chain(hidden.iter().copied())
            .zip(hidden)
        {
            at.push(size);
            size += p.next_multiple_of(16) * h;
        }
        let own = size;
        for h in outs {
            bias.push(size);
            size += h.next_multiple_of(8);
        }
        at.push(size);
        size += hidden[hidden.len() - 1] * answers.next_multiple_of(8);
        Some(Self {
            columns,
            bend,
            hidden: hidden.to_vec(),
            answers,
            kind,
            waves,
            rounds: 1,
            stride: (1 + columns.div_ceil(2)).next_multiple_of(4),
            at,
            bias,
            own,
            size,
        })
    }
}

/// The kernels of networks of one shape: a step's, that which tells how much
/// they lose, and that which moves their weights. `ways` says how these move.
pub(super) fn sources(d: Dialect, s: &Sizes, ways: &str) -> [String; 3] {
    use Ty::{F, I};
    let consts = format!(
        "#define KNOTS {KNOTS}\n#define THREADS {THREADS}\n#define STEPS {STEPS:?}f\n\
         #define WHOLE {WHOLE:?}f\n#define LIFT {LIFT:?}f\n{}{ways}",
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
    let helps = step::helps(s);
    let own = turn::helps(s);
    [
        one(
            &helps,
            &[F, F],
            ins,
            &["parts", "bent", "rows", "first", "each"],
            &step::body(s, false),
        ),
        one(
            &helps,
            &[F, F],
            ins,
            &["parts", "bent", "rows", "first"],
            &step::body(s, true),
        ),
        one(
            &[&own[0], &own[1]],
            &[F, F, F, F, I, I],
            &[F, F, I, F],
            &[
                "blocks", "nets", "bent", "parts", "by", "turned", "stay", "bend", "fall", "rate",
                "keep", "root",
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
