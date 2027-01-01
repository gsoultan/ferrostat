//! Convolutional networks for pictures: [`ConvClassifier`].

mod direct;
mod files;
mod forged;
mod net;
mod saved;
mod tiled;
mod wino;

pub use files::PictureFiles;
use std::sync::Mutex;

use super::tree::simd::wide;
use super::{check_len, par, try_vec};
use crate::engine::{takes_pictures, Device};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::watch::Steps;
use files::{Row, Shelf};
use forged::{Away, Lesson};
use looma::prelude::*;
use net::{with_work, Goal, Net, Plan, Rates, Trainer, Work, SHARD};

/// Pictures of one size.
///
/// Their numbers go picture by picture, then row by row from the top, then
/// column by column, and last colour by colour; [`planes`](Self::planes) is for
/// those that have the colours outside the rows.
#[derive(Debug, Clone, Copy)]
pub struct Pictures<'a> {
    pixels: Pixels<'a>,
    size: [usize; 3],
    planes: bool,
}

#[derive(Debug, Clone, Copy)]
enum Pixels<'a> {
    Bytes(&'a [u8]),
    Floats(&'a [f32]),
}

impl<'a> Pictures<'a> {
    fn of(pixels: Pixels<'a>, len: usize, size: [usize; 3]) -> Result<Self> {
        let each = (size[0].checked_mul(size[1])).and_then(|n| n.checked_mul(size[2]));
        match each {
            Some(n) if n > 0 && len.is_multiple_of(n) => Ok(Self {
                pixels,
                size,
                planes: false,
            }),
            _ => Err(StatError::InvalidParameter(
                "the pixels aren't those of whole pictures",
            )),
        }
    }

    /// Pictures of bytes, each `[height, width, colours]`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if a side is 0 or `pixels` isn't a whole
    /// number of pictures.
    pub fn new(pixels: &'a [u8], size: [usize; 3]) -> Result<Self> {
        Self::of(Pixels::Bytes(pixels), pixels.len(), size)
    }

    /// Pictures of floats, each `[height, width, colours]`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn floats(pixels: &'a [f32], size: [usize; 3]) -> Result<Self> {
        Self::of(Pixels::Floats(pixels), pixels.len(), size)
    }

    /// Reads the pixels as `[picture, colour, row, column]`.
    pub fn planes(mut self) -> Self {
        self.planes = true;
        self
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        let n = match self.pixels {
            Pixels::Bytes(p) => p.len(),
            Pixels::Floats(p) => p.len(),
        };
        n / self.each()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The numbers of a picture.
    fn each(&self) -> usize {
        self.size.iter().product()
    }

    /// The distances between rows, columns and colours.
    fn apart(&self) -> [usize; 3] {
        let [h, w, c] = self.size;
        if self.planes {
            [w, 1, h * w]
        } else {
            [w * c, c, 1]
        }
    }

    /// Writes picture `i`, `[row, column, colour]`, as seen by `view`, its
    /// colours scaled.
    fn draw(&self, i: usize, view: View, scale: &[[f32; 2]], to: &mut [f32]) {
        let [h, w, c] = self.size;
        let base = i * h * w * c;
        let [down, across, deep] = self.apart();
        let rows = to.chunks_exact_mut(w * c).enumerate();
        for (r, to) in rows {
            let r = mirrored(r.cast_signed() + view.down, h);
            for (k, to) in to.chunks_exact_mut(c).enumerate() {
                let k = mirrored(k.cast_signed() + view.right, w);
                let k = if view.flip { w - 1 - k } else { k };
                let at = base + r * down + k * across;
                for (j, (to, [shift, by])) in to.iter_mut().zip(scale).enumerate() {
                    let v = match self.pixels {
                        Pixels::Bytes(p) => f32::from(p[at + j * deep]),
                        Pixels::Floats(p) => p[at + j * deep],
                    };
                    *to = (v - shift) * by;
                }
            }
        }
    }

    /// By colour what its numbers and their squares add up to.
    fn sums(&self) -> Result<Vec<[f64; 2]>> {
        let (n, each, c) = (self.len(), self.each(), self.size[2]);
        let mut parts = try_vec(par::block_count(n, 2 * c), Vec::new())?;
        for p in &mut parts {
            *p = try_vec(c, [0.0f64; 2])?;
        }
        let first = if self.planes { each / c } else { 1 };
        par::blocks(&mut parts, n, each, |own, sums| {
            for i in own {
                for (j, s) in sums.iter_mut().enumerate() {
                    let at = i * each + j * first..(i + 1) * each;
                    let more = match (self.pixels, self.planes) {
                        (Pixels::Bytes(p), true) => of_bytes(&p[at][..first]),
                        (Pixels::Bytes(p), _) => of_all(p[at].iter().step_by(c).copied()),
                        (Pixels::Floats(p), true) => of_all(p[at][..first].iter().copied()),
                        (Pixels::Floats(p), _) => of_all(p[at].iter().step_by(c).copied()),
                    };
                    *s = [s[0] + more[0], s[1] + more[1]];
                }
            }
        });
        let sum = parts.into_iter().reduce(|mut a, b| {
            let all = a.iter_mut().zip(b);
            all.for_each(|(a, b)| *a = [a[0] + b[0], a[1] + b[1]]);
            a
        });
        Ok(sum.unwrap_or_default())
    }

    /// What to take off each colour and multiply it by.
    fn scale(&self) -> Result<Vec<[f32; 2]>> {
        let [h, w, _] = self.size;
        let pixels = self.len() as f64 * h as f64 * w as f64;
        scale(&self.sums()?, pixels)
    }
}

/// What numbers and their squares add up to.
fn of_all<T: Into<f64>>(v: impl Iterator<Item = T>) -> [f64; 2] {
    v.map(T::into)
        .fold([0.0; 2], |s, v| [s[0] + v, s[1] + v * v])
}

/// The same of bytes that are next to each other, which takes less time.
fn of_bytes(v: &[u8]) -> [f64; 2] {
    let mut all = [0.0; 2];
    // As many squares as 32 bits hold the sum of.
    for v in v.chunks(1 << 16) {
        let mut own = [0u32; 2];
        wide(
            #[inline(always)]
            || {
                for &v in v {
                    own[0] += u32::from(v);
                    own[1] += u32::from(v) * u32::from(v);
                }
            },
        );
        all = [all[0] + f64::from(own[0]), all[1] + f64::from(own[1])];
    }
    all
}

/// What to take off each colour and multiply it by, if the numbers of `pixels`
/// pixels and their squares add up to `sums`.
fn scale(sums: &[[f64; 2]], pixels: f64) -> Result<Vec<[f32; 2]>> {
    let of = |s: &[f64; 2]| {
        let mean = s[0] / pixels;
        let sd = (s[1] / pixels - mean * mean).max(0.0).sqrt();
        if !(mean.is_finite() && sd.is_finite()) {
            return Err(StatError::InvalidParameter("a pixel is no number"));
        }
        Ok([mean as f32, if sd > 0.0 { 1.0 / sd } else { 1.0 } as f32])
    };
    sums.iter().map(of).collect()
}

/// How a picture is looked at.
#[derive(Debug, Clone, Copy, Default)]
struct View {
    flip: bool,
    down: isize,
    right: isize,
}

/// `i` of `0..n`, or as far inside as it is outside.
#[inline(always)]
fn mirrored(i: isize, n: usize) -> usize {
    let last = n.cast_signed() - 1;
    let i = i.abs();
    let i = if i > last { 2 * last - i } else { i };
    i.clamp(0, last).cast_unsigned()
}

/// The rates of biases and of the last weights at first, and the most that a
/// step moves one of them. Without that, the first steps can throw them so far
/// off that nothing is learned: where most of a picture is of one colour, all of
/// it pulls a bias the same way.
const BIAS: [f64; 2] = [0.053, 0.1];
const HEAD: [f64; 2] = [0.67, 0.5];
/// What a picture pulls them towards 0.
const DECAY: f64 = 2e-6;

/// A convolutional network that tells what is on a picture.
///
/// Fixed filters of 2×2 pixels first make neighbours' colours independent.
/// Blocks of two convolutions of 3×3 follow (see [`widths`](Self::widths)), each
/// normalized over 64 pictures of the batch, and the largest value of every
/// channel decides. It is the network of Jordan, *94% on CIFAR-10 in 3.29
/// seconds on a single GPU* (2024), whose convolutions move by Muon. Pictures
/// are moved about by up to 2 pixels as it trains, and mirrored if
/// [`flips`](Self::flips) says so.
///
/// Every setting but [`flips`](Self::flips) has a default that suits pictures of
/// 8 to 64 pixels a side. Colours are scaled by the training pictures' means and
/// standard deviations, so bytes and floats of any range do.
///
/// ```
/// use ferrostat::ml::{ConvClassifier, Pictures};
/// use ferrostat::random::Rng;
///
/// // A bright bar, upright or lying, somewhere on 12 × 12 grey pixels.
/// let mut rng = Rng::seed_from_u64(0);
/// let (mut pixels, mut upright) = (vec![0u8; 400 * 144], Vec::new());
/// for picture in pixels.chunks_exact_mut(144) {
///     let (at, kind) = ((rng.next_f64() * 12.0) as usize, rng.next_f64() < 0.5);
///     for i in 0..12 {
///         picture[if kind { i * 12 + at } else { at * 12 + i }] = 200;
///     }
///     upright.push(usize::from(kind));
/// }
/// let x = Pictures::new(&pixels, [12, 12, 1]).unwrap();
/// let m = ConvClassifier::new()
///     .widths(&[8, 16])
///     .fit(&x, &upright, &mut rng)
///     .unwrap();
/// let right = m.predict(&x).unwrap().iter().zip(&upright).filter(|(p, y)| p == y).count();
/// assert!(right > 390);
/// ```
///
/// The same seed gives the same network on any number of threads.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvClassifier {
    widths: Option<Vec<usize>>,
    epochs: Option<f64>,
    batch: Option<usize>,
    flips: bool,
    shift: Option<usize>,
    moves: bool,
    rate: f64,
    smooth: f64,
    device: Device,
    classes: Option<usize>,
}

impl Default for ConvClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvClassifier {
    /// Default settings.
    pub fn new() -> Self {
        Self {
            widths: None,
            epochs: None,
            batch: None,
            flips: false,
            shift: None,
            moves: true,
            rate: 0.17,
            smooth: 0.2,
            device: Device::Cpu,
            classes: None,
        }
    }

    /// The channels of each block of two convolutions, of which the first halves
    /// the sides.
    ///
    /// The default is 64 for the first block and 256 for those after it, with
    /// as many blocks (1 to 5) as leave 3 pixels a side or more. Fewer channels
    /// learn faster and err more: on 32 × 32 pixels `[32, 64, 128]` takes a
    /// quarter of the time.
    pub fn widths(mut self, widths: &[usize]) -> Self {
        self.widths = Some(widths.to_vec());
        self
    }

    /// How often each picture is seen.
    ///
    /// The default is 8 for 50,000 pictures or more, and more for fewer: 12 for
    /// 10,000, 21 for 1,000 and 32 at most. Doubling it takes twice the time and
    /// errs a little less.
    pub fn epochs(mut self, n: f64) -> Self {
        self.epochs = Some(n);
        self
    }

    /// Pictures for each step. Those left over at the end of an epoch sit it
    /// out.
    ///
    /// The default is a sixteenth of the pictures, but not under 64 or over
    /// 1,024.
    pub fn batch_size(mut self, n: usize) -> Self {
        self.batch = Some(n);
        self
    }

    /// Whether a picture means the same in a mirror (default false), as things
    /// do and letters don't. Pictures are then learned both ways, and answers
    /// averaged over the two.
    pub fn flips(mut self, yes: bool) -> Self {
        self.flips = yes;
        self
    }

    /// The most pixels by which pictures are moved about in training, up, down
    /// and to the sides (default 2). What moves in from outside is a mirror of
    /// what is inside.
    pub fn shifts(mut self, pixels: usize) -> Self {
        self.shift = Some(pixels);
        self
    }

    /// Whether answers are averaged over a picture as it is and moved a pixel to
    /// either side, which takes three times as long and errs less (default
    /// true). Networks trained with [`shifts`](Self::shifts) of 0 don't.
    pub fn moved_answers(mut self, yes: bool) -> Self {
        self.moves = yes;
        self
    }

    /// How far the convolutions' weights move at first (default 0.17). It falls
    /// to 0 in a straight line.
    pub fn learning_rate(mut self, rate: f64) -> Self {
        self.rate = rate;
        self
    }

    /// The share of each class that is spread over all, so that the network
    /// doesn't grow too sure of itself (default 0.2).
    pub fn smoothing(mut self, share: f64) -> Self {
        self.smooth = share;
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.classes = Some(k);
        self
    }

    /// Where the network learns (default [`Device::Cpu`]).
    ///
    /// A GPU takes pictures of up to 64 pixels a side. They must fit in its memory,
    /// unless they [come from files](Self::fit_files). The network is not the same
    /// as the processor's, for a GPU rounds differently, and that of a Mac computes
    /// with numbers of 16 bits; it errs about as often. The GPU works out the
    /// trained network's answers too, unless
    /// [told otherwise](FittedConvClassifier::to_device). A GPU that the system does
    /// not have is an error.
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// The widths for pictures whose shorter side is `side`, if the settings
    /// make sense.
    fn check(&self, side: usize) -> Result<Vec<usize>> {
        let bad = |what| Err(StatError::InvalidParameter(what));
        if self.epochs.is_some_and(|e| !(e > 0.0 && e.is_finite())) {
            return bad("epochs must be > 0");
        }
        if self.batch == Some(0) {
            return bad("batch_size must be >= 1");
        }
        if !(self.rate > 0.0 && self.rate.is_finite()) {
            return bad("learning_rate must be > 0");
        }
        if !(0.0..1.0).contains(&self.smooth) {
            return bad("smoothing must be in [0, 1)");
        }
        let widths = match &self.widths {
            Some(v) => v.clone(),
            None => {
                let blocks = ((side as f64 / 3.0).log2().floor() as usize).clamp(1, 5);
                [64, 256, 256, 256, 256][..blocks].to_vec()
            }
        };
        if widths.is_empty() || widths.contains(&0) {
            return bad("widths needs a block or more, of one channel or more");
        }
        if side.checked_shr(widths.len() as u32).unwrap_or(0) == 0 {
            return bad("the pictures are too small for so many blocks");
        }
        Ok(widths)
    }

    /// Trains a network. `y` holds each picture's class, counted from 0.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for settings out of their range, pixels
    /// that are no numbers, or pictures too small for the blocks;
    /// [`StatError::Unsupported`] for a [`device`](Self::device) that isn't there
    /// or doesn't take the pictures;
    /// [`StatError::DimensionMismatch`] if `y` is not as long as `x`;
    /// [`StatError::EmptyInput`] without pictures.
    pub fn fit(
        &self,
        x: &Pictures<'_>,
        y: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedConvClassifier> {
        let part = self.part(x.size, x.len(), y)?;
        let scale = x.scale()?;
        let order = rng.permutation(x.len());
        let course = Course::new(Supply::Memory(*x, order), part.batch)?;
        self.learn(&part, course, scale, y, rng)
    }

    /// Trains a network on pictures in files as [`fit`](Self::fit) does on those in
    /// memory. `y[i]` is the class of picture `i`, counted through the files in the
    /// order in which [`PictureFiles::open`] was given them.
    ///
    /// It keeps no more of them in memory than [`PictureFiles::memory`] says. If
    /// all fit, the network is the one that [`fit`](Self::fit) would make. Else
    /// each epoch goes through the files in a new order, in pieces of up to 64
    /// pictures that are next to each other, mixes as many pieces as half the
    /// memory holds, about 256 or more unless it is small, and learns from those
    /// while a thread reads the next. So the files should hold the pictures in
    /// random order, not class by class.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit), and [`StatError::Io`] if a file can't be read.
    /// [`StatError::InvalidParameter`] also if a file changed since it was opened,
    /// or for [colour sums](PictureFiles::colour_sums) that no pictures have, and
    /// [`StatError::DimensionMismatch`] if those are not as many as the colours.
    pub fn fit_files(
        &self,
        x: &PictureFiles,
        y: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedConvClassifier> {
        let part = self.part(x.size(), x.len(), y)?;
        x.check_sums()?;
        let Some(room) = x.room(part.batch, self.device) else {
            return self.fit(&Pictures::new(&x.all()?, x.size())?, y, rng);
        };
        let scale = scale(&x.sums()?, x.pixels())?;
        let own = Rng::seed_from_u64(rng.next_u64());
        let epoch = part.steps * part.batch;
        let needed = (part.total as u64).saturating_mul(part.batch as u64);
        Shelf::with(x, room, epoch, needed, own, |shelf| {
            let course = Course::new(Supply::Files(shelf, x.size()), part.batch)?;
            self.learn(&part, course, scale, y, rng)
        })
    }

    /// Checks the settings for `n` pictures of a size.
    fn part(&self, size: [usize; 3], n: usize, y: &[usize]) -> Result<Part> {
        check_len(n, y.len())?;
        if n == 0 {
            return Err(StatError::EmptyInput);
        }
        let classes = super::classes_of(y, self.classes)?;
        let side = size[0].min(size[1]);
        let widths = self.check(side)?;
        self.device.check()?;
        if self.device != Device::Cpu {
            takes_pictures(size[0], size[1])?;
        }
        let lots = (n / (16 * SHARD)).clamp(1, 16);
        let batch = self.batch.unwrap_or(lots * SHARD).min(n);
        // As the fourth root of the number of pictures falls.
        let more = (50_000.0 / n as f64).sqrt().sqrt();
        let epochs = self.epochs.unwrap_or(8.0 * more.clamp(1.0, 4.0));
        let steps = n / batch;
        Ok(Part {
            plan: Plan::new(size, &widths, classes),
            shift: self.shift.unwrap_or(2).min(side - 1).cast_signed(),
            batch,
            steps,
            total: (epochs * steps as f64).ceil() as usize,
            early: (epochs.min(3.0) * steps as f64).ceil() as usize,
        })
    }

    /// Trains a network on what `course` supplies.
    fn learn(
        &self,
        part: &Part,
        mut course: Course<'_>,
        scale: Vec<[f32; 2]>,
        y: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedConvClassifier> {
        let Part {
            shift,
            batch,
            steps,
            total,
            early,
            ..
        } = *part;
        let seed = rng.next_u64();
        let some: Vec<Row> = (0..course.len().min(5000))
            .filter_map(|i| course.some(i))
            .collect();
        let pictures = course.pictures();
        let draw = |i: usize, to: &mut [f32]| {
            let r = some[i];
            pictures[r.half].draw(r.at, View::default(), &scale, to);
        };
        let net = Net::new(part.plan.clone(), some.len(), draw, rng)?;
        let decay = DECAY * batch as f64;
        let rates = |step: usize| {
            let left = 1.0 - step as f64 / total as f64;
            let first = (1.0 - step as f64 / early as f64).max(0.0);
            let of = |[rate, most]: [f64; 2], left: f64| {
                [rate * left, decay / rate, most].map(|v| v as f32)
            };
            Rates {
                turn: (self.rate * left) as f32,
                bias: of(BIAS, left),
                head: of(HEAD, left),
                offset: of(BIAS, first),
            }
        };
        let seen = |step: usize, r: usize| {
            let epoch = step / steps;
            let own = Rng::stream(seed, r as u64).next_u64();
            let mut now = Rng::stream(seed ^ (epoch as u64 + 1) << 32, r as u64);
            let mut go = || now.next_u64() as usize % (2 * shift.unsigned_abs() + 1);
            View {
                flip: self.flips && (own & 1 == 1) != (epoch % 2 == 1),
                down: go().cast_signed() - shift,
                right: go().cast_signed() - shift,
            }
        };
        let watched = Steps::new(total);
        let smooth = self.smooth as f32;
        let mut net = if self.device == Device::Cpu {
            let mut t = Trainer::new(net, batch)?;
            let mut goals = try_vec(batch, 0usize)?;
            for step in 0..total {
                course.turn(step, rng)?;
                let rows = &course.rows;
                goals.iter_mut().zip(rows).for_each(|(g, r)| *g = y[r.id]);
                let goal = Goal {
                    classes: &goals,
                    smooth,
                };
                let x = course.pictures();
                let draw = |i: usize, to: &mut [f32]| {
                    let r = rows[i];
                    x[r.half].draw(r.at, seen(step, r.id), &scale, to);
                };
                t.step(goal, rates(step), draw)?;
                watched.add(1)?;
            }
            t.net
        } else {
            // Those of files come later.
            let (all, room) = match &course.supply {
                Supply::Memory(x, _) => ((*x, y), 0),
                Supply::Files(s, size) => ((Pictures::new(&[], *size)?, &[][..]), s.room()),
            };
            let lesson = Lesson {
                x: &all.0,
                scale: &scale,
                y: all.1,
                smooth,
            };
            let mut t = lesson.start(self.device, net, batch, room, (total, &watched))?;
            for step in 0..total {
                // It learns while the next chapter is awaited.
                if course.ends() {
                    t.send()?;
                }
                course.turn(step, rng)?;
                if let Supply::Files(s, _) = &mut course.supply {
                    if let Some((half, c)) = s.fresh() {
                        t.bring(half, c, y)?;
                    }
                }
                let rows = course.rows.iter().map(|r| (*r, seen(step, r.id)));
                t.step(rates(step), rows)?;
            }
            t.end()?
        };
        net.settle()?;
        let mut works = Vec::new();
        if self.device == Device::Cpu {
            net.ready()?;
            for _ in 0..looma::current_num_threads() {
                works.push(Work::new(&net.plan, false)?);
            }
        }
        Ok(FittedConvClassifier {
            net,
            scale,
            flips: self.flips,
            moves: self.moves && shift > 0,
            device: self.device,
            away: Mutex::default(),
            works: Mutex::new(works),
        })
    }
}

/// What supplies pictures.
enum Supply<'a> {
    /// All of them, and an order, which is new for each epoch.
    Memory(Pictures<'a>, Vec<usize>),
    /// Files of pictures of a size.
    Files(Shelf, [usize; 3]),
}

/// The pictures of one step after another.
struct Course<'a> {
    supply: Supply<'a>,
    rows: Vec<Row>,
}

impl<'a> Course<'a> {
    fn new(supply: Supply<'a>, batch: usize) -> Result<Self> {
        let rows = try_vec(batch, Row::default())?;
        Ok(Self { supply, rows })
    }

    /// The pictures at hand that rows are of, by half.
    fn pictures(&self) -> [Pictures<'_>; 2] {
        match &self.supply {
            Supply::Memory(x, _) => [*x; 2],
            Supply::Files(s, size) => s.pixels().map(|p| Pictures {
                pixels: Pixels::Bytes(p),
                size: *size,
                planes: false,
            }),
        }
    }

    /// One of them, drawn at random, for each `i` below [`len`](Self::len).
    fn some(&self, i: usize) -> Option<Row> {
        match &self.supply {
            Supply::Memory(_, order) => order.get(i).map(|&r| Row {
                half: 0,
                at: r,
                id: r,
            }),
            Supply::Files(s, _) => s.row(i),
        }
    }

    fn len(&self) -> usize {
        match &self.supply {
            Supply::Memory(_, order) => order.len(),
            Supply::Files(s, _) => s.len(),
        }
    }

    /// Whether the next step takes pictures that may have to be waited for.
    fn ends(&self) -> bool {
        match &self.supply {
            Supply::Memory(..) => false,
            Supply::Files(s, _) => s.ends(self.rows.len()),
        }
    }

    /// Goes on to a step, which must be the next.
    fn turn(&mut self, step: usize, rng: &mut Rng) -> Result<()> {
        let batch = self.rows.len();
        match &mut self.supply {
            Supply::Memory(_, order) => {
                let at = step % (order.len() / batch);
                if at == 0 {
                    rng.shuffle(order);
                }
                let own = &order[at * batch..(at + 1) * batch];
                for (row, &r) in self.rows.iter_mut().zip(own) {
                    *row = Row {
                        half: 0,
                        at: r,
                        id: r,
                    };
                }
                Ok(())
            }
            Supply::Files(s, _) => s.turn(&mut self.rows),
        }
    }
}

/// What a network is to be and how long it learns.
struct Part {
    plan: Plan,
    /// The most pixels that a picture moves.
    shift: isize,
    batch: usize,
    /// The steps of an epoch, those of all epochs, of which the last may end early,
    /// and those in which the first filters' offsets learn.
    steps: usize,
    total: usize,
    early: usize,
}

/// A trained [`ConvClassifier`].
///
/// It keeps what its answers are worked out in, so that asking again allocates
/// nothing.
pub struct FittedConvClassifier {
    net: Net,
    scale: Vec<[f32; 2]>,
    flips: bool,
    moves: bool,
    device: Device,
    /// The network where `device` is a GPU, once it was asked.
    away: Mutex<Option<Away>>,
    works: Mutex<Vec<Work>>,
}

impl Clone for FittedConvClassifier {
    fn clone(&self) -> Self {
        Self {
            net: self.net.clone(),
            scale: self.scale.clone(),
            away: Mutex::default(),
            works: Mutex::new(Vec::new()),
            ..*self
        }
    }
}

impl PartialEq for FittedConvClassifier {
    fn eq(&self, o: &Self) -> bool {
        self.net == o.net && self.scale == o.scale && (self.flips, self.moves) == (o.flips, o.moves)
    }
}

impl std::fmt::Debug for FittedConvClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let p = &self.net.plan;
        f.debug_struct("FittedConvClassifier")
            .field("size", &[p.h, p.w, p.channels])
            .field("classes", &p.classes)
            .field("weights", &self.n_weights())
            .finish_non_exhaustive()
    }
}

impl FittedConvClassifier {
    /// The number of classes.
    pub fn n_classes(&self) -> usize {
        self.net.plan.classes
    }

    /// The number of weights that were learned.
    pub fn n_weights(&self) -> usize {
        let n = &self.net;
        let layers = n.layers.iter().map(|l| l.w.len() + l.bias.len());
        layers.sum::<usize>() + n.offset.len() + n.head.len()
    }

    /// The same network, but its answers are worked out by `device`: at first
    /// that which trained it, and the processor once it was read from a file.
    ///
    /// A GPU has more to give the more pictures it is asked for at a time; it
    /// keeps the network in its memory from the first answer on, and has one
    /// thread wait for the other. Its answers differ from the processor's by
    /// what is rounded.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] for a GPU that the system doesn't have.
    pub fn to_device(mut self, device: Device) -> Result<Self> {
        device.check()?;
        if device == Device::Cpu {
            self.net.ready()?;
        }
        self.device = device;
        self.away = Mutex::default();
        Ok(self)
    }

    /// Writes the probability of each class for each picture, picture by
    /// picture.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the pictures are of another size than
    /// those it was trained on, and [`StatError::DimensionMismatch`] if `out`
    /// doesn't have a place for each class of each picture. A GPU may also be
    /// out of memory, and takes no pictures of more than 64 pixels a side.
    pub fn predict_proba_into(&self, x: &Pictures<'_>, out: &mut [f32]) -> Result<()> {
        let (p, k) = (&self.net.plan, self.n_classes());
        if x.size != [p.h, p.w, p.channels] {
            return Err(StatError::InvalidParameter("pictures of another size"));
        }
        check_len(x.len() * k, out.len())?;
        if self.device != Device::Cpu {
            self.answer_afar(x, out)?;
            out.par_chunks_exact_mut(k).for_each(softmax);
            return Ok(());
        }
        let done = Mutex::new(Ok(()));
        out.par_chunks_mut(SHARD * k)
            .enumerate()
            .for_each(|(q, out)| {
                let m = out.len() / k;
                let r = with_work(&self.works, p, false, |work| {
                    out.fill(0.0);
                    for (view, share) in self.views() {
                        self.net.run(work, m, |i, to| {
                            x.draw(q * SHARD + i, view, &self.scale, to);
                        })?;
                        (out.iter_mut().zip(&work.out)).for_each(|(o, v)| *o += share * v);
                    }
                    out.chunks_exact_mut(k).for_each(softmax);
                    Ok(())
                });
                if let (Err(e), Ok(mut d)) = (r, done.lock()) {
                    *d = Err(e);
                }
            });
        done.into_inner().unwrap_or(Ok(()))
    }

    /// The likeliest class of each picture.
    ///
    /// # Errors
    ///
    /// As [`predict_proba_into`](Self::predict_proba_into).
    pub fn predict(&self, x: &Pictures<'_>) -> Result<Vec<usize>> {
        let k = self.n_classes();
        let mut p = try_vec(x.len() * k, 0.0)?;
        self.predict_proba_into(x, &mut p)?;
        let best = |p: &[f32]| (1..k).fold(0, |b, i| if p[i] > p[b] { i } else { b });
        Ok(p.chunks_exact(k).map(best).collect())
    }
}

/// Turns the logarithms of odds into probabilities.
fn softmax(v: &mut [f32]) {
    let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    v.iter_mut().for_each(|v| *v = (*v - top).exp());
    let by = 1.0 / v.iter().sum::<f32>();
    v.iter_mut().for_each(|v| *v *= by);
}
