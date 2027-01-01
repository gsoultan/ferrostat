//! Cuts that move to where the targets of all rows jump.
//!
//! Some rows of a large table place its cuts, so a cut may only be about where the
//! targets jump, and the rows between the two are on the wrong side of it in every
//! tree. Once all rows are in bins, with which 256th of its bin each value is in, the
//! targets' sums by those parts tell where between its neighbours each cut does best.
//! The rows then move from bin to bin without a look at their values.

use super::bins::{midpoint, Place, NUDGE, SURE};
use crate::error::Result;
use crate::ml::{par, try_vec};

/// The parts of all bins that a feature may have.
pub(super) const PARTS: usize = 1 << 16;

/// The most rows whose targets are added up: more could make a sum too large.
pub(super) const MOST: usize = 1 << 24;

/// How many standard deviations from the mean a target may be to count as it is.
const WIDTH: f64 = 8.0;

/// How many parts between two cuts tell how much the targets vary there. With fewer,
/// they are taken to vary as all do.
const TELL: usize = 64;

/// How targets become whole numbers from 0 to 255: less the first, times the second.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scale(pub [f64; 2]);

impl Scale {
    /// `None` says that the targets are all the same, or too far apart.
    pub fn of(y: &[f64]) -> Option<Self> {
        let n = y.len() as f64;
        let mean = par::sum(y, |v| v) / n;
        let off = WIDTH * (par::sum(y, |v| (v - mean).powi(2)) / n).sqrt();
        let by = 127.5 / off;
        (by > 0.0 && by.is_finite()).then_some(Self([mean - off, by]))
    }

    /// The variance of such numbers.
    const ALL: f64 = (127.5 / WIDTH) * (127.5 / WIDTH);

    /// For each row 2³² and its target. That is rounded up as often as it is near the
    /// next number, so that sums are about those of what the targets were.
    pub fn marks(&self, y: &[f64]) -> Result<Vec<u64>> {
        let Self([from, by]) = *self;
        let mut out = try_vec(y.len().min(MOST), 0u64)?;
        par::rows(&mut out, 1, 1, |first, out| {
            for (i, (o, y)) in out.iter_mut().zip(&y[first..]).enumerate() {
                // Even for rows that follow each other.
                let up = ((first + i) as u32).wrapping_mul(0x9E37_79B9);
                let up = f64::from(up) * (1.0 / (1u64 << 32) as f64);
                let v = ((y - from) * by + up).clamp(0.0, 255.0) as u32;
                *o = 1 << 32 | u64::from(v);
            }
        });
        Ok(out)
    }
}

/// Adds up the `marks` of a feature's rows by bin and part of that.
pub(super) fn add(codes: &[u8], fine: &[u8], marks: &[u64], sums: &mut [u64; PARTS]) {
    sums.fill(0);
    for ((c, q), mark) in codes.iter().zip(fine).zip(marks) {
        sums[usize::from(u16::from_be_bytes([*c, *q]))] += mark;
    }
}

/// A cut that moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Move {
    pub cut: usize,
    /// The first part after it, all bins' parts in a row.
    pub part: usize,
    pub to: f64,
}

/// Which of a feature's `cuts` move, and where to, by the `sums` of its parts.
///
/// As [`super::bins::to_jump`] has it, a cut stays between the middles of the
/// bins beside it and moves only where it does better beyond chance.
pub(super) fn moves(sums: &[u64; PARTS], cuts: &[f64], place: &Place) -> Vec<Move> {
    // The parts with values, by bin, and up to each how many values there are, the sum
    // of their targets and, by part, of its square by their number.
    let mut parts: Vec<usize> = Vec::with_capacity(PARTS / 4);
    let mut below: Vec<[f64; 3]> = Vec::with_capacity(PARTS / 4);
    let mut all = [0.0; 3];
    below.push(all);
    let mut bins = [0; 257];
    for (c, sums) in sums
        .as_chunks::<256>()
        .0
        .iter()
        .enumerate()
        .take(cuts.len() + 1)
    {
        for (q, s) in sums.iter().enumerate().filter(|s| *s.1 > 0) {
            let n = (s >> 32) as f64;
            let y = (s & u64::from(u32::MAX)) as f64 - 127.5 * n;
            parts.push(c << 8 | q);
            all = [all[0] + n, all[1] + y, all[2] + y * y / n];
            below.push(all);
        }
        bins[c + 1] = parts.len();
    }
    // Rows that were not added up may be in parts that seem to have none.
    let more = sums.iter().map(|s| s >> 32).sum::<u64>() >= MOST as u64;
    let mut out: Vec<Move> = Vec::new();
    for cut in 0..cuts.len() {
        let [a, p, b] = [bins[cut], bins[cut + 1], bins[cut + 2]];
        if a == p || p == b {
            continue;
        }
        let from = below[a];
        let of = |j: usize| [below[j][0] - from[0], below[j][1] - from[1]];
        let [n, y] = of(b);
        // What a cut takes from the squares.
        let gain = |j: usize| {
            let [left, sum] = of(j);
            (sum - left * y / n).powi(2) * n / (left * (n - left))
        };
        let first = of(p)[0];
        let (mut best, mut at) = (gain(p), p);
        let here = best;
        for j in a + 1..b {
            let left = of(j)[0];
            if 2.0 * left > first && 2.0 * left <= first + n {
                let gain = gain(j);
                if gain > best {
                    (best, at) = (gain, j);
                }
            }
        }
        // What is left between the parts is chance.
        let noise = if b - a >= TELL {
            (below[b][2] - from[2] - y * y / n - best) / (b - a - 2) as f64
        } else {
            Scale::ALL
        };
        if best > here + SURE * noise {
            let (before, part) = (parts[at - 1], parts[at]);
            // The end of the last part before, and a little less than where the next
            // one starts: as much as values are moved up before they get their parts.
            let lo = edge(place, before, 1.0);
            let hi = edge(place, part, -NUDGE);
            let to = if lo < hi && !more {
                midpoint(lo, hi)
            } else {
                hi
            };
            out.push(Move { cut, part, to });
        }
    }
    let to = moved(cuts, &out);
    if to.windows(2).any(|w| !(w[0] < w[1])) {
        // Parts too narrow for numbers of 64 bits.
        out.clear();
    }
    out
}

/// The cuts after those moves.
pub(super) fn moved(cuts: &[f64], moves: &[Move]) -> Vec<f64> {
    let mut to = cuts.to_vec();
    moves.iter().for_each(|m| to[m.cut] = m.to);
    to
}

/// The value so many parts after where a part starts.
fn edge(place: &Place, part: usize, after: f64) -> f64 {
    let [from, by] = place.bins[part >> 8];
    if by > 0.0 {
        from + ((part & 255) as f64 + after) / by
    } else {
        from
    }
}

/// For every part of the first `bins` bins the bin where its values go when cuts move,
/// and the part of that: these were laid out as `old` and are now as `new`.
pub(super) fn ways(moves: &[Move], bins: usize, old: &Place, new: &Place) -> Result<Vec<[u8; 2]>> {
    let mut out = try_vec(PARTS, [0u8; 2])?;
    for (part, o) in out.iter_mut().enumerate() {
        *o = (part as u16).to_be_bytes();
    }
    for (i, m) in moves.iter().enumerate() {
        // Both bins beside the cut have other parts now.
        let first = if i > 0 && moves[i - 1].cut + 1 == m.cut {
            m.cut + 1
        } else {
            m.cut
        };
        for c in first..(m.cut + 2).min(bins) {
            for part in c << 8..(c + 1) << 8 {
                // At most one cut moves over a part: no two share a half of a bin.
                let of = |m: &&Move| m.cut + 1 == c || m.cut == c;
                let near = moves[i.saturating_sub(1)..].iter().take(3).filter(of);
                let mut to = c;
                for m in near {
                    if m.cut == c && part >= m.part {
                        to = c + 1;
                    } else if m.cut + 1 == c && part < m.part {
                        to = m.cut;
                    }
                }
                let [from, by] = new.bins[to];
                let at = (edge(old, part, 0.5) - from) * by;
                out[part] = [to as u8, at.clamp(0.0, 255.0) as u8];
            }
        }
    }
    Ok(out)
}

/// Sends the values of a feature where `ways` has it.
pub(super) fn send(codes: &mut [u8], fine: &mut [u8], ways: &[[u8; 2]]) {
    let Some(ways) = ways.first_chunk::<PARTS>() else {
        return;
    };
    for (c, q) in codes.iter_mut().zip(fine) {
        [*c, *q] = ways[usize::from(u16::from_be_bytes([*c, *q]))];
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::cast_precision_loss)]
mod tests {
    use super::super::bins::{Kinds, CUT_SAMPLE};
    use super::super::linear::Liner;
    use super::{moves, Move, Place, Scale, MOST, PARTS};
    use crate::linalg::Matrix;
    use crate::random::Rng;

    #[test]
    fn marks_add_up_to_their_targets() {
        let mut rng = Rng::seed_from_u64(1);
        let y: Vec<f64> = (0..50_000).map(|_| rng.normal(3.0, 2.0).unwrap()).collect();
        let scale = Scale::of(&y).unwrap();
        let marks = scale.marks(&y).unwrap();
        let sum: u64 = marks.iter().sum();
        assert_eq!(sum >> 32, 50_000);
        let mean = (sum & 0xFFFF_FFFF) as f64 / 50_000.0 / scale.0[1] + scale.0[0];
        assert!(
            (mean - y.iter().sum::<f64>() / 50_000.0).abs() < 1e-3,
            "{mean}"
        );
        for y in [vec![2.0; 9], vec![1e200, -1e200], vec![]] {
            assert!(Scale::of(&y).is_none());
        }
    }

    /// A cut moves to the middle of a gap between values, unless there are rows that may
    /// have some in it.
    #[test]
    fn cuts_leave_gaps_to_rows_not_seen() {
        let mut bins = [[0.0, 0.0]; 256];
        (bins[0], bins[1]) = ([0.0, 256.0], [1.0, 256.0]);
        let place = Place {
            bins,
            ends: [0.0, 2.0],
            round: 0.0,
        };
        let most = MOST as u64;
        for (each, to) in [(100, 149.992), (most / 400 + 1, 199.984)] {
            let mut sums = [0u64; PARTS];
            sums[..100].fill((3 * each) << 32);
            for s in &mut sums[200..300] {
                *s = (each << 32) | (each * 255);
            }
            let all = moves(&sums, &[1.0], &place);
            assert_eq!(all.len(), 1);
            let Move { cut, part, to: at } = all[0];
            assert!(
                (cut, part) == (0, 200) && (at * 256.0 - to).abs() < 0.001,
                "{at}"
            );
        }
    }

    /// Cuts end up next to jumps, and every value in the bin that the cuts and its
    /// place tell, whatever the values are like.
    #[test]
    fn cuts_move_to_jumps_and_rows_with_them() {
        let mut rng = Rng::seed_from_u64(3);
        let (n, d) = (4 * CUT_SAMPLE, 6);
        let steps = [0.123_456, 0.37, 0.700_123];
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let v: [f64; 7] = std::array::from_fn(|_| rng.next_f64());
            let up = steps.iter().filter(|s| v[0] >= **s).count();
            let whole = (v[2] * 1000.0).floor();
            let wild = (20.0 * v[3]).exp();
            let hole = if v[6] < 0.1 { f64::NAN } else { v[4] };
            let atom = if v[6] < 0.5 { 0.0 } else { v[5] - 0.5 };
            x.extend([v[0], v[1], whole, wild, hole, atom]);
            let jumps = [
                whole >= 444.0,
                wild > 1e5,
                v[4] > 0.9 && v[6] >= 0.1,
                atom > 0.0,
            ];
            let jumps = jumps.iter().filter(|j| **j).count() as f64;
            y.push([0.0, 1.0, 0.0, 1.0][up] + 0.5 * jumps + 0.5 * v[1]);
        }
        let x = Matrix::from_vec(n, d, x).unwrap();
        let kinds = Kinds::scan(&x, &[]).unwrap();
        let (mut bins, mut liner) = Liner::with_bins(&x, &y, 255, &kinds, false).unwrap();
        let before = bins.cuts.clone();
        liner.move_cuts(&mut bins, &y).unwrap();
        let ends = [
            (0, steps[0]),
            (0, steps[1]),
            (0, steps[2]),
            (2, 443.5),
            (3, 1e5),
            (4, 0.9),
        ];
        for (f, jump) in ends {
            // How many rows are between the jump and the nearest cut.
            let off = |cuts: &[f64]| {
                let rows = |c: &f64| {
                    let (lo, hi) = (c.min(jump), c.max(jump));
                    let column = (0..n).map(|i| x.as_slice()[i * d + f]);
                    column.filter(|v| lo < *v && *v <= hi).count()
                };
                let at = cuts.partition_point(|c| *c < jump);
                cuts[at.saturating_sub(1)..(at + 1).min(cuts.len())]
                    .iter()
                    .map(rows)
                    .min()
            };
            let (old, new) = (off(&before[f]), off(&bins.cuts[f]));
            assert!(new <= Some(40) && new <= old, "{f} {jump}: {old:?} {new:?}");
        }
        for f in 0..d {
            let cuts = &bins.cuts[f];
            assert!(cuts.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(cuts.len(), before[f].len());
            let place = liner.place_of(f).unwrap();
            let fine = liner.fine(f);
            for i in 0..n {
                let v = x.as_slice()[i * d + f];
                let c = usize::from(bins.column(f)[i]);
                if v.is_nan() {
                    assert_eq!(c, cuts.len() + 1);
                    continue;
                }
                assert_eq!(c, cuts.partition_point(|c| *c < v), "{f} {i}: {v}");
                let [from, by] = place.bins[c];
                let part = (v.clamp(place.ends[0], place.ends[1]) - from) * by;
                let off = part - f64::from(fine.get(i).copied().unwrap_or(0)) - 0.5;
                // Parts of two bins don't have the same width.
                assert!(
                    off.abs() < 20.0 && (off.abs() < 2.0 || before[f] != *cuts),
                    "{f} {v} {off}"
                );
            }
        }
    }
}
