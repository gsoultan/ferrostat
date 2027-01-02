//! The codes of a table's bins, which the device works out from its values: a pass
//! over a large table on the CPU only to sort it takes longer than many of the trees
//! that grow from it.

use super::super::mem::{bring, Mem, MANY};
use super::super::Driver;
use super::{int, words, Buf, Forge, Part, Text, B, F, GROUP, HELP, I, SLOTS, SPAN, WIDE};
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use crate::ml::try_vec;
use std::sync::{Arc, Mutex, PoisonError};

const OTHER: StatError = StatError::InvalidParameter("a table of another shape");

/// The parts of all bins that a feature may have: 256 each.
const PARTS: usize = SLOTS * 256;

/// Rows that a thread gives their first scores.
const FEW: usize = 4;

/// The values of a table, and how a device sorts them into bins.
pub(crate) struct Values<'a> {
    /// Writes the values of some rows from a row on, those of a row side by side and
    /// missing ones NaN.
    pub fill: &'a (dyn Fn(usize, &mut [f32]) + Sync),
    /// By feature and code: the largest value that it or a lower one stands for.
    pub cuts: &'a [f32],
    /// By feature and code: where the bin starts and how many of its 256ths are as wide
    /// as 1, or its only value and 0.
    pub bins: &'a [[f32; 2]],
    /// By feature: the least and the largest that values count as, and how far from a
    /// bin's only value others count as it, in all and for each 1 of that value.
    pub ends: &'a [[f32; 4]],
}

/// How much of a 256th of its bin a value is moved up before it gets its part, as on
/// the CPU.
const NUDGE: f32 = 1.0 / 64.0;

/// The codes of a few features over a stretch of rows, and where in their bins values
/// are. Counts threads that find another value in a bin that has but one. Buffers:
/// codes, places in bins, count; values, cuts, bins, ends, features.
const SORT: &str = "
	SHARED float own[WIDE * SLOTS * 3];
	uint n = uint(@n), full = uint(@full), d = uint(@d), stride = uint(@stride);
	uint across = (d + WIDE - 1) / WIDE, f0 = bid % across * WIDE, from = bid / across * SPAN;
	uint m = d - f0 < WIDE ? d - f0 : WIDE;
	for (uint i = tid; i < m * SLOTS; i += GROUP) {
		float cut = i1[f0 * SLOTS + i];
		Two bin = *(const GLOBAL Two*)&i2[(f0 * SLOTS + i) * 2];
		own[i] = cut; own[WIDE * SLOTS + 2 * i] = bin.x; own[WIDE * SLOTS + 2 * i + 1] = bin.y;
	}
	float ends[WIDE * 4];
	int none[WIDE];
	for (uint q = 0; q < m * 4; q++) ends[q] = i3[f0 * 4 + q];
	for (uint q = 0; q < m; q++) none[q] = i4[2 * (f0 + q)] + 1;
	SYNC;
	int odd = 0;
	for (uint turn = 0; turn < RUN; turn++) {
		uint r = from + turn * GROUP + tid;
		if (r >= full) break;
		float v[WIDE];
		for (uint q = 0; q < m; q++) v[q] = r < n ? i0[r * d + f0 + q] : 0.0f;
		for (uint q = 0; q < m; q++) {
			uint at = 0;
			for (uint half_ = SLOTS / 2; half_ > 0; half_ /= 2)
				if (own[q * SLOTS + at + half_ - 1] < v[q]) at += half_;
			bool miss = (ubits(v[q]) & 0x7fffffffu) > 0x7f800000u;
			uint to = (f0 + q) * stride + uint(@first) + r;
			o0[to] = uchar(r >= n ? 0 : miss ? none[q] : int(at));
			float from_ = own[WIDE * SLOTS + 2 * (q * SLOTS + at)];
			float by = own[WIDE * SLOTS + 2 * (q * SLOTS + at) + 1];
			float w = v[q] < ends[q * 4] ? ends[q * 4] : v[q] > ends[q * 4 + 1] ? ends[q * 4 + 1] : v[q];
			float off = w - from_, part = off * by + NUDGE;
			o1[to] = uchar(r >= n || miss || !(part > 0.0f) ? 0 : part < 255.0f ? int(part) : 255);
			float far = ends[q * 4 + 2] + ends[q * 4 + 3] * (from_ < 0.0f ? -from_ : from_);
			if (r < n && !miss && by == 0.0f && (off < 0.0f ? -off : off) > far) odd = 1;
		}
	}
	if (odd != 0) ADDG(o2, 1);
";

/// The scores that rows start from, where values are in their bins. Buffers: scores;
/// codes, places in bins, bins, features, the ones that add to the scores, what their
/// values are taken from and their slopes, what all start from.
const FIRST: &str = "
	uint n = uint(@n), stride = uint(@stride);
	for (uint turn = 0; turn < FEW; turn++) {
		uint r = (bid * FEW + turn) * GROUP + tid;
		if (r >= stride) return;
		float sum[OUTPUTS];
		for (int c = 0; c < OUTPUTS; c++) sum[c] = r < n ? i6[c] : 0.0f;
		for (int e = 0; e < @on && r < n; e++) {
			uint f = uint(i4[e]), code = uint(i0[f * stride + r]);
			if (int(code) == i3[2 * f] + 1) continue;
			float from = i2[2 * (f * SLOTS + code)], by = i2[2 * (f * SLOTS + code) + 1];
			const GLOBAL float* line = &i5[e * (OUTPUTS + 1)];
			float v = from + (by > 0.0f ? (float(i1[f * stride + r]) + 0.5f) / by : 0.0f) - line[0];
			for (int c = 0; c < OUTPUTS; c++) sum[c] += line[1 + c] * v;
		}
		for (int c = 0; c < OUTPUTS; c++) o0[uint(c) * stride + r] = sum[c];
	}
";

/// Zeros. Buffer: words.
const CLEAR: &str = "
	for (uint q = bid * GROUP * RUN + tid; q < (bid + 1) * GROUP * RUN; q += GROUP)
		if (q < uint(@words)) o0[q] = 0;
";

/// The targets of some features' rows, added up by part of their bins: first the sum of
/// whole numbers from 0 to 255, rounded up as often as they are near the next, and
/// then how many. Buffers: sums; codes, places in bins, targets, which features.
const SUMS: &str = "
	uint n = uint(@n), stride = uint(@stride), many = uint(@on), e = bid % many;
	uint at = uint(i3[e]) * stride, row = bid / many * SPAN + tid;
	float from = fbits(uint(@from)), by = fbits(uint(@by));
	for (uint turn = 0; turn < RUN; turn += 4) {
		uint part[4];
		float y[4];
		for (uint q = 0; q < 4; q++) {
			uint r = row + (turn + q) * GROUP;
			if (r >= n) r = n - 1;
			part[q] = (uint(i0[at + r]) << 8) + uint(i1[at + r]);
			y[q] = i2[r];
		}
		for (uint q = 0; q < 4; q++) {
			uint r = row + (turn + q) * GROUP;
			if (r >= n) return;
			float v = (y[q] - from) * by + float(r * 0x9E3779B9u) * 2.3283064e-10f;
			ADDTWO(o0 + 2 * (e * PARTS + part[q]), 1, v > 0.0f ? v < 255.0f ? int(v) : 255 : 0);
		}
	}
";

/// The same for all features by half of the rows and bin, and where there is an output
/// for each class by class too, all of whose targets are 0. Buffers: sums; codes, targets.
const HALVES: &str = "
	uint n = uint(@n), stride = uint(@stride), d = uint(@d), f = bid % d;
	uint at = f * stride, row = bid / d * SPAN + tid;
	float from = fbits(uint(@from)), by = fbits(uint(@by));
	for (uint r = row; r < row + SPAN && r < n; r += GROUP) {
		float y = i1[r];
		float v = (y - from) * by + float(r * 0x9E3779B9u) * 2.3283064e-10f;
		int part = v > 0.0f ? v < 255.0f ? int(v) : 255 : 0, class_ = OUTPUTS > 1 ? int(y) : 0;
		uint to = ((f * 2 + (r / 1024 & 1)) * SLOTS + uint(i0[at + r])) * OUTPUTS + uint(class_);
		ADDTWO(o0 + 2 * to, 1, OUTPUTS > 1 ? 0 : part);
	}
";

/// Where the values of some features go whose cuts have moved. Buffers: codes, places in
/// bins; both by feature and part, which features.
const SEND: &str = "
	uint n = uint(@n), stride = uint(@stride), many = uint(@on), e = bid % many;
	uint at = uint(i1[e]) * stride, from = bid / many * SPAN + tid;
	for (uint r = from; r < from + SPAN && r < n; r += GROUP) {
		uint to = e * PARTS + (uint(o0[at + r]) << 8) + uint(o1[at + r]);
		o0[at + r] = i0[2 * to];
		o1[at + r] = i0[2 * to + 1];
	}
";

struct Kernels {
    sort: u64,
    first: u64,
    clear: u64,
    sums: u64,
    halves: u64,
    send: u64,
}

/// The kernels compiled so far, their device and the outputs, which live as long as the
/// program.
type Kept = (Arc<dyn Driver>, usize, Arc<Kernels>);
static KEPT: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

impl Kernels {
    fn kept(dev: &Arc<dyn Driver>, k: usize) -> Result<Arc<Self>> {
        let mut all = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(own) = (all.iter()).find(|own| Arc::ptr_eq(&own.0, dev) && own.1 == k) {
            return Ok(Arc::clone(&own.2));
        }
        let consts = format!(
            "#define WIDE {WIDE}\n#define OUTPUTS {k}\n#define FEW {FEW}\n#define APART 0u\n\
             #define PARTS {PARTS}u\n#define NUDGE {NUDGE:?}f\n"
        );
        let make = |outs: &[Buf], ins: &[Buf], params: &[&str], body: &str| {
            let t = Text {
                outs,
                ins,
                params,
                body,
            };
            dev.compile(&t.source(dev.dialect(), [true, k > 1], &consts, &[HELP]))
        };
        let rows = ["n", "full", "d", "stride", "first"];
        let own = Arc::new(Self {
            sort: make(&[B, B, I], &[F, F, F, F, I], &rows, SORT)?,
            first: make(&[F], &[B, B, F, I, I, F, F], &["n", "stride", "on"], FIRST)?,
            clear: make(&[I], &[], &["words"], CLEAR)?,
            sums: make(
                &[I],
                &[B, B, F, I],
                &["n", "stride", "on", "from", "by"],
                SUMS,
            )?,
            halves: make(&[I], &[B, F], &["n", "stride", "d", "from", "by"], HALVES)?,
            send: make(&[B, B], &[B, I], &["n", "stride", "on"], SEND)?,
        });
        all.push((Arc::clone(dev), k, Arc::clone(&own)));
        Ok(own)
    }
}

/// What a kernel writes to some memory.
fn to(mem: &mut Mem) -> Result<Part> {
    Ok(Part {
        ptr: mem.written_from()?,
        from: 0,
        each: 0,
    })
}

impl Forge {
    /// Sorts the values of a table that came without codes and scores into its bins and
    /// the 256 parts of these. `false` says that a bin that should have one value has
    /// others, or that there is no room to sort in: then nothing else may be asked for.
    pub fn sort(&mut self, v: &Values<'_>) -> Result<bool> {
        let (n, d, k) = (self.plan.rows, self.plan.features, self.plan.outputs);
        if v.cuts.len() != d * SLOTS || v.bins.len() != d * SLOTS || v.ends.len() != d {
            return Err(OTHER);
        }
        let own = Kernels::kept(&self.dev, k)?;
        let with = |bytes: &[u8]| self.with(bytes);
        let (cuts, bins) = (
            with(bytes_of(v.cuts))?,
            with(bytes_of(v.bins.as_flattened()))?,
        );
        let ends = with(bytes_of(v.ends.as_flattened()))?;
        let mut odd = with(&[0; 4])?;
        let stride = self.plan.stride();
        let (Ok(mut values), Ok(mut fine)) = (
            Mem::new(&self.dev, MANY.min(n) * d),
            Mem::new(&self.dev, words(stride * d)),
        ) else {
            // There may be room without them.
            return Ok(false);
        };
        bring([n, d], v.fill, |from, own_rows| {
            values.write(bytes_of(own_rows))?;
            let rows = own_rows.len() / d;
            // The last ones with what fills their columns.
            let full = if from + rows == n {
                stride - from
            } else {
                rows
            };
            let params = [rows, full, d, stride, from].map(int);
            let bufs = [
                to(&mut self.codes)?,
                to(&mut fine)?,
                to(&mut odd)?,
                Part::all(&values)?,
                Part::all(&cuts)?,
                Part::all(&bins)?,
                Part::all(&ends)?,
                Part::all(&self.feats)?,
            ];
            let groups = full.div_ceil(SPAN) * d.div_ceil(WIDE);
            self.run(own.sort, 1, groups, &bufs, &params)
        })?;
        (self.fine, self.places) = (Some(fine), Some(bins));
        Ok(odd.look()? == 0)
    }

    /// Gives rows that are sorted into bins their first scores: for each output its
    /// `base`, and for each of the features `on` how far its values are from a number,
    /// times a slope by output; `slopes` has that number and those.
    pub fn first(&mut self, base: &[f32], on: &[usize], slopes: &[f32]) -> Result<()> {
        let (n, d, k) = (self.plan.rows, self.plan.features, self.plan.outputs);
        let (Some(fine), Some(bins)) = (&self.fine, &self.places) else {
            return Err(OTHER);
        };
        if base.len() != k || slopes.len() != on.len() * (k + 1) || on.iter().any(|&f| f >= d) {
            return Err(OTHER);
        }
        let own = Kernels::kept(&self.dev, k)?;
        let (base, slopes) = (self.with(bytes_of(base))?, self.with(bytes_of(slopes))?);
        let list = self.list(on)?;
        let bufs = [
            self.score.from(0)?,
            Part::all(&self.codes)?,
            Part::all(fine)?,
            Part::all(bins)?,
            Part::all(&self.feats)?,
            Part::all(&list)?,
            Part::all(&slopes)?,
            Part::all(&base)?,
        ];
        let stride = self.plan.stride();
        let params = [n, stride, on.len()].map(int);
        self.run(own.first, 1, stride.div_ceil(FEW * GROUP), &bufs, &params)
    }

    /// For each feature, half of the first `most` rows and code, and where there is an
    /// output for each class by class: the sum of the targets as [`Self::part_sums`] has
    /// them, or 0 if there are classes, and how many there are.
    pub fn halves(&mut self, [from, by]: [f32; 2], most: usize) -> Result<Vec<[u32; 2]>> {
        let (n, d, k) = (
            self.plan.rows.min(most),
            self.plan.features,
            self.plan.outputs,
        );
        let own = Kernels::kept(&self.dev, k)?;
        let all = d * 2 * SLOTS * k * 2;
        let mut sums = self.zeros(own.clear, all)?;
        let bufs = [to(&mut sums)?, Part::all(&self.codes)?, Part::all(&self.y)?];
        let bits = |v: f32| v.to_bits().cast_signed();
        let params = [
            int(n),
            int(self.plan.stride()),
            int(d),
            bits(from),
            bits(by),
        ];
        self.run(own.halves, 1, n.div_ceil(SPAN) * d, &bufs, &params)?;
        let mut words = try_vec(all, 0.0f32)?;
        sums.peek(&mut words)?;
        let two = words.as_chunks::<2>().0.iter();
        Ok(two.map(|two| two.map(f32::to_bits)).collect())
    }

    /// Memory with these words in it.
    fn with(&self, bytes: &[u8]) -> Result<Mem> {
        let mut mem = Mem::new(&self.dev, bytes.len() / 4)?;
        mem.write(bytes)?;
        Ok(mem)
    }

    /// `all` words of 0, by the kernel `clear`.
    fn zeros(&self, clear: u64, all: usize) -> Result<Mem> {
        let mut mem = Mem::new(&self.dev, all)?;
        self.run(clear, 1, all.div_ceil(SPAN), &[to(&mut mem)?], &[int(all)])?;
        Ok(mem)
    }

    /// Adds up the targets of the first `most` rows by part of the bins of the features
    /// `on`, once the rows are sorted into them: for each row 2³² and its target, less
    /// `from` and `by` times that, as a whole number from 0 to 255.
    pub fn part_sums(
        &mut self,
        on: &[usize],
        [from, by]: [f32; 2],
        most: usize,
    ) -> Result<Vec<u64>> {
        let (n, d, m) = (self.plan.rows.min(most), self.plan.features, on.len());
        let Some(fine) = self
            .fine
            .as_ref()
            .filter(|_| m > 0 && on.iter().all(|&f| f < d))
        else {
            return Err(OTHER);
        };
        let own = Kernels::kept(&self.dev, self.plan.outputs)?;
        let all = m * PARTS * 2;
        let mut sums = self.zeros(own.clear, all)?;
        let list = self.list(on)?;
        let bufs = [
            to(&mut sums)?,
            Part::all(&self.codes)?,
            Part::all(fine)?,
            Part::all(&self.y)?,
            Part::all(&list)?,
        ];
        let bits = |v: f32| v.to_bits().cast_signed();
        let params = [
            int(n),
            int(self.plan.stride()),
            int(m),
            bits(from),
            bits(by),
        ];
        self.run(own.sums, 1, n.div_ceil(SPAN) * m, &bufs, &params)?;
        let mut words = try_vec(all, 0.0f32)?;
        sums.peek(&mut words)?;
        let word = |v: f32| u64::from(v.to_bits());
        let two = words.as_chunks::<2>().0.iter();
        Ok(two
            .map(|&[sum, many]| word(many) << 32 | word(sum))
            .collect())
    }

    /// Sends the values of the features `on` to other bins and parts of these: `ways` has
    /// both by feature and by where they are.
    pub fn send(&mut self, on: &[usize], ways: &[u8]) -> Result<()> {
        let (n, d, m) = (self.plan.rows, self.plan.features, on.len());
        let Some(mut fine) = self.fine.take() else {
            return Err(OTHER);
        };
        if m == 0 || ways.len() != m * PARTS * 2 || on.iter().any(|&f| f >= d) {
            return Err(OTHER);
        }
        let own = Kernels::kept(&self.dev, self.plan.outputs)?;
        let (list, mut all) = (self.list(on)?, Mem::new(&self.dev, words(ways.len()))?);
        all.write(ways)?;
        let bufs = [
            to(&mut self.codes)?,
            to(&mut fine)?,
            Part::all(&all)?,
            Part::all(&list)?,
        ];
        let params = [int(n), int(self.plan.stride()), int(m)];
        self.run(own.send, 1, n.div_ceil(SPAN) * m, &bufs, &params)?;
        self.fine = Some(fine);
        Ok(())
    }

    /// Gives back what only sums by part, first scores and sending take.
    pub fn sorted(&mut self) {
        (self.fine, self.places) = (None, None);
    }

    /// Numbers of features, for the device.
    fn list(&self, on: &[usize]) -> Result<Mem> {
        let on: Vec<u8> = on.iter().flat_map(|&f| int(f).to_ne_bytes()).collect();
        self.with(&on)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
mod tests {
    use super::super::super::tests::devices;
    use super::super::tests::table;
    use super::super::Grad;
    use super::*;

    /// Every value is found in its bin and place, and a row's score is what it
    /// starts from with its part of the line, for tables that end within a group.
    #[test]
    fn values_find_their_bins() {
        for (name, dev) in devices() {
            for (rows, grad, k) in [
                (9_001, Grad::Squared, 1),
                (MANY + 5_000, Grad::Squared, 1),
                (MANY + 64, Grad::Softmax, 3),
            ] {
                let mut t = table(rows, grad, k);
                let d = t.plan.features;
                let (mut cuts, mut bins) = (vec![f32::INFINITY; d * SLOTS], Vec::new());
                let wide = |f: usize| 2.0 / (t.cuts[f].0 + 1) as f32;
                for (f, &(count, _)) in t.cuts.iter().enumerate() {
                    for (c, cut) in cuts[f * SLOTS..][..count].iter_mut().enumerate() {
                        *cut = -1.0 + wide(f) * (c + 1) as f32;
                    }
                    // Of two features the bins have one value each, in their middle or at
                    // the ends.
                    bins.extend((0..SLOTS).map(|c| match f % 4 {
                        0 => [(-1.0 + wide(f) * (c as f32 + 0.5)).clamp(-0.9, 0.95), 0.0],
                        _ => [-1.0 + wide(f) * c as f32, 256.0 / wide(f)],
                    }));
                }
                let fine = |i: usize| (i * 7919 % 251) as u8;
                let value = |f: usize, i: usize| {
                    let c = f32::from(t.codes[f * rows + i]);
                    if usize::from(t.codes[f * rows + i]) > t.cuts[f].0 {
                        return f32::NAN;
                    }
                    let part = match f % 4 {
                        0 => 0.5,
                        _ => (f32::from(fine(i)) + 0.5) / 256.0,
                    };
                    -1.0 + wide(f) * (c + part)
                };
                let ends = vec![[-0.9, 0.95, 1e-6, 1e-6]; d];
                let base: Vec<f32> = (0..k).map(|c| c as f32 * 0.25).collect();
                // Two features' middles, and their slopes by output.
                let slopes: Vec<f32> = [0.1, -0.2]
                    .into_iter()
                    .flat_map(|mid| [mid].into_iter().chain((0..k).map(move |c| mid + c as f32)))
                    .collect();
                let fill = |first: usize, to: &mut [f32]| {
                    for (r, to) in to.chunks_exact_mut(d).enumerate() {
                        for (f, to) in to.iter_mut().enumerate() {
                            *to = value(f, first + r);
                        }
                    }
                };
                let v = Values {
                    fill: &fill,
                    cuts: &cuts,
                    bins: &bins,
                    ends: &ends,
                };
                let mut forge = Forge::over(dev, &t.plan, &[], &t.cuts, &t.y, &[]).unwrap();
                assert!(forge.sort(&v).unwrap(), "{name}");
                let stride = t.plan.stride();
                let bytes = |m: &Mem| bytes_of(m.host().unwrap()).to_vec();
                let codes = bytes(&forge.codes);
                let places = bytes(forge.fine.as_ref().unwrap());
                for f in 0..d {
                    let own = &codes[f * stride..][..stride];
                    assert!(own[..rows] == t.codes[f * rows..][..rows], "{name} {f}");
                    assert!(own[rows..].iter().all(|c| *c == 0));
                    for i in 0..rows {
                        let want = match f % 4 {
                            // Values beyond the ends count as those.
                            1..4 if value(f, i).abs() < 0.9 => fine(i),
                            0 => 0,
                            _ => continue,
                        };
                        assert_eq!(places[f * stride + i], want, "{name} {f} {i}");
                    }
                }
                forge.first(&base, &[1, 4], &slopes).unwrap();
                assert!(forge.first(&base, &[1, d], &slopes).is_err());
                assert!(forge.first(&base, &[1], &slopes).is_err());
                let scores = forge.score.mem.host().unwrap();
                for (c, scores) in scores.chunks_exact(stride).enumerate() {
                    for (i, got) in scores.iter().enumerate() {
                        let part = |f: usize, mid: f32| {
                            let row = f * stride + i;
                            let [from, by] = bins[f * SLOTS + usize::from(codes[row])];
                            let off = match by {
                                _ if value(f, i).is_nan() => 0.0,
                                0.0 => from - mid,
                                _ => from + (f32::from(places[row]) + 0.5) / by - mid,
                            };
                            off * (mid + c as f32)
                        };
                        let want = if i < rows {
                            base[c] + part(1, 0.1) + part(4, -0.2)
                        } else {
                            0.0
                        };
                        assert!((got - want).abs() < 1e-5, "{name} {c} {i}: {got} {want}");
                    }
                }
                // The targets' sums by half of the rows and bin, and by class.
                let got = forge.halves([-5.0, 20.0], rows - 3).unwrap();
                let mut want = vec![[0u32; 2]; d * 2 * SLOTS * k];
                let whole = |i: usize, y: f32| {
                    let up = (i as u32).wrapping_mul(0x9E37_79B9) as f32 * 2.328_306_4e-10;
                    ((y + 5.0) * 20.0 + up).clamp(0.0, 255.0) as u32
                };
                for f in 0..d {
                    for (i, &y) in t.y[..rows - 3].iter().enumerate() {
                        let code = usize::from(codes[f * stride + i]);
                        let cell = (f * 2 + i / 1024 % 2) * SLOTS + code;
                        let (class, y) = match k {
                            1 => (0, whole(i, y)),
                            _ => (y as usize, 0),
                        };
                        let to = &mut want[cell * k + class];
                        *to = [to[0] + y, to[1] + 1];
                    }
                }
                assert!(got == want, "{name}");
                // The targets' sums by part, and the rows sent elsewhere by it.
                let on = [3, 1];
                let sums = forge.part_sums(&on, [-5.0, 20.0], rows - 3).unwrap();
                let mut want = vec![0u64; 2 * PARTS];
                let at = |e: usize, i: usize| {
                    let row = on[e] * stride + i;
                    e * PARTS + usize::from(codes[row]) * 256 + usize::from(places[row])
                };
                for e in 0..2 {
                    for (i, y) in t.y[..rows - 3].iter().enumerate() {
                        want[at(e, i)] += 1 << 32 | u64::from(whole(i, *y));
                    }
                }
                assert!(sums == want, "{name}");
                let to = |part: usize| [(part / 256 % 199) as u8, (part * 7 % 253) as u8];
                let ways: Vec<u8> = (0..2 * PARTS).flat_map(to).collect();
                forge.send(&on, &ways).unwrap();
                let (sent, moved) = (bytes(&forge.codes), bytes(forge.fine.as_ref().unwrap()));
                for f in 0..d {
                    for i in 0..stride {
                        let now = [sent[f * stride + i], moved[f * stride + i]];
                        let was = [codes[f * stride + i], places[f * stride + i]];
                        let want = match on.iter().position(|o| *o == f) {
                            Some(e) if i < rows => to(at(e, i)),
                            _ => was,
                        };
                        assert_eq!(now, want, "{name} {f} {i}");
                    }
                }
                forge.slope(&vec![[0.0; 2]; d * SLOTS], |_| &[]).unwrap();
                let taken = bytes(&forge.slopes.as_ref().unwrap().fine);
                assert!(taken == moved && forge.part_sums(&on, [0.0; 2], rows).is_err());
                // One value off the only one of its bin.
                let fill = |first: usize, to: &mut [f32]| {
                    fill(first, to);
                    if (first..first + to.len() / d).contains(&(rows - 7)) {
                        to[(rows - 7 - first) * d] += 1e-3;
                    }
                };
                let mut forge = Forge::over(dev, &t.plan, &[], &t.cuts, &t.y, &[]).unwrap();
                let v = Values { fill: &fill, ..v };
                assert!(!forge.sort(&v).unwrap(), "{name}");
                assert!(forge.sort(&Values { ends: &[], ..v }).is_err());
                t.codes.clear();
            }
        }
    }
}
