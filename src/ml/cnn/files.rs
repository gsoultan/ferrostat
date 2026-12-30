//! Pictures in files, of which a network learns from more than fit in memory:
//! a thread reads some ahead, mixed from all files, while it learns from others.

use super::super::{check_len, try_vec};
use super::forged::MOST;
use super::Pictures;
use crate::engine::Device;
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::watch::Here;
use std::fs::{File, Metadata};
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::time::SystemTime;

/// The most pictures that are read in one go. Disks read many bytes on end far
/// faster than as many here and there.
const PIECE: usize = 64;
/// The pieces that a chapter mixes, if it has the room.
const MIXED: usize = 256;
/// Bytes that are read before the watcher is asked again.
const SOME: usize = 4 << 20;

const MANY: StatError = StatError::InvalidParameter("too many pictures to count");

/// Pictures in files, from which
/// [`ConvClassifier::fit_files`](super::ConvClassifier::fit_files) learns, also if
/// they don't all fit in memory.
///
/// A file holds the bytes of whole pictures of one size, one after another, and
/// nothing else: row by row from the top, then column by column, and last colour
/// by colour. The files may hold different numbers of pictures, and an empty one
/// holds none.
///
/// Write the pictures in random order, not class by class: up to 64 that are next
/// to each other in a file are learned from together, unless all fit in memory.
///
/// Pictures are counted through the files in the order in which
/// [`open`](Self::open) is given them, and so must their classes be:
///
/// ```no_run
/// use ferrostat::ml::{ConvClassifier, PictureFiles};
/// use ferrostat::random::Rng;
///
/// // Here a byte says what is on a picture.
/// let mut y = Vec::new();
/// for labels in ["labels-0", "labels-1"] {
///     y.extend(std::fs::read(labels)?.into_iter().map(usize::from));
/// }
/// let x = PictureFiles::open(&["photos-0", "photos-1"], [48, 48, 3])?.memory(1 << 29);
/// let m = ConvClassifier::new().fit_files(&x, &y, &mut Rng::seed_from_u64(0))?;
/// println!("{} classes on {} pictures", m.n_classes(), x.len());
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Debug, Clone)]
pub struct PictureFiles {
    files: Vec<Own>,
    size: [usize; 3],
    memory: usize,
    sums: Option<Vec<[f64; 2]>>,
}

/// A file's length and when it was last written.
type Stamp = (u64, Option<SystemTime>);

fn stamp(m: &Metadata) -> Stamp {
    (m.len(), m.modified().ok())
}

/// A file of pictures.
#[derive(Debug, Clone)]
struct Own {
    path: PathBuf,
    /// The number of its first picture among all, and how many it has.
    first: usize,
    n: usize,
    stamp: Stamp,
}

impl Own {
    /// Opens it, if it is still what it was.
    fn open(&self) -> Result<File> {
        let same = |m: &Metadata| m.is_file() && stamp(m) == self.stamp;
        // What is no file any more could keep whoever opens it waiting.
        if same(&std::fs::metadata(&self.path)?) {
            let file = File::open(&self.path)?;
            if same(&file.metadata()?) {
                return Ok(file);
            }
        }
        Err(StatError::InvalidParameter(
            "a file of pictures changed while it was in use",
        ))
    }
}

/// The pictures that a chapter has at most, and those of a piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Room {
    pub pictures: usize,
    pub piece: usize,
}

impl PictureFiles {
    /// The pictures of `files`, one file after another, each
    /// `[height, width, colours]`. They are looked for, but not yet read, and must
    /// stay as they are while a network learns.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if a side is 0, a path is not that of a file
    /// or there are too many pictures to count. [`StatError::BadData`] if a file
    /// isn't a whole number of pictures: its `shard` is the file's number, from 0,
    /// and its `row` that of the picture which is cut short. [`StatError::Io`] if a
    /// file can't be looked at.
    pub fn open<P: AsRef<Path>>(files: &[P], size: [usize; 3]) -> Result<Self> {
        // The size is one that pictures can have.
        let each = Pictures::new(&[], size)?.each() as u64;
        let mut first = 0usize;
        let of = |(shard, path): (usize, &P)| {
            let path = path.as_ref();
            let m = std::fs::metadata(path)?;
            if !m.is_file() {
                return Err(StatError::InvalidParameter("not a file of pictures"));
            }
            if !m.len().is_multiple_of(each) {
                return Err(StatError::BadData {
                    shard,
                    row: m.len() / each,
                    column: 0,
                    what: "a file isn't a whole number of pictures",
                });
            }
            let own = Own {
                path: path.to_owned(),
                first,
                n: usize::try_from(m.len() / each).map_err(|_| MANY)?,
                stamp: stamp(&m),
            };
            first = first.checked_add(own.n).ok_or(MANY)?;
            Ok(own)
        };
        Ok(Self {
            files: files.iter().enumerate().map(of).collect::<Result<_>>()?,
            size,
            memory: 1 << 30,
            sums: None,
        })
    }

    /// The most bytes of pictures in memory while a network learns (default 1
    /// GiB), or a little over two batches if that is more. If all pictures fit they
    /// are read once. Else they are read again for each epoch, and a network learns
    /// from half as many as fit at a time, which are mixed: the more, the better.
    ///
    /// A GPU holds as many in its own memory, and no more than 1 GiB, so that a
    /// larger set is read again for each epoch whatever this says. The GPU of a
    /// Mac shares the processor's memory, so that each gets half of this.
    pub fn memory(mut self, bytes: usize) -> Self {
        self.memory = bytes;
        self
    }

    /// Says what the numbers of each colour add up to over all pictures, and their
    /// squares, as `[sum, squares]`. They are used only if not all pictures fit in
    /// memory, where all files are read once more without them. They are not
    /// compared with the pictures: wrong ones make a worse network.
    pub fn colour_sums(mut self, sums: &[[f64; 2]]) -> Self {
        self.sums = Some(sums.to_vec());
        self
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.files.last().map_or(0, |f| f.first + f.n)
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn size(&self) -> [usize; 3] {
        self.size
    }

    fn each(&self) -> usize {
        self.size.iter().product()
    }

    /// The pixels of all pictures, of which there may be more than a `usize`
    /// counts.
    pub(super) fn pixels(&self) -> f64 {
        let [h, w, _] = self.size;
        self.len() as f64 * h as f64 * w as f64
    }

    /// The room of each half of the memory for batches of `batch`, or none if all
    /// are to be read at once.
    pub(super) fn room(&self, batch: usize, device: Device) -> Option<Room> {
        let each = self.each();
        let memory = match device {
            Device::Cpu => self.memory,
            // What the GPU has lies in the same memory.
            Device::Metal => MOST.min(self.memory / 2),
            _ => MOST.min(self.memory),
        };
        if (self.len().checked_mul(each)).is_some_and(|all| all <= memory) {
            return None;
        }
        let half = memory / 2 / each;
        let piece = (half / MIXED).clamp(1, PIECE);
        // A batch lies in no more than two chapters. Where a chapter starts, a
        // word of a GPU's memory does.
        let least = batch.checked_add(piece)?.checked_next_multiple_of(4)?;
        let pictures = least.max(half / 4 * 4);
        // Two halves that hold as many as there are may as well hold all.
        let fewer = pictures.checked_mul(2)? < self.len();
        fewer.then_some(Room { pictures, piece })
    }

    /// All pictures.
    pub(super) fn all(&self) -> Result<Vec<u8>> {
        let here = Here::now();
        let bytes = self.len().checked_mul(self.each()).ok_or(MANY)?;
        let mut all = try_vec(bytes, 0u8)?;
        let mut rest = all.as_mut_slice();
        for f in &self.files {
            let (own, more) = rest.split_at_mut(f.n * self.each());
            let mut file = f.open()?;
            for some in own.chunks_mut(SOME) {
                here.check()?;
                file.read_exact(some)?;
            }
            rest = more;
        }
        Ok(all)
    }

    /// Checks the sums that were given, if any were, for those of bytes.
    pub(super) fn check_sums(&self) -> Result<()> {
        let Some(sums) = &self.sums else {
            return Ok(());
        };
        check_len(self.size[2], sums.len())?;
        let pixels = self.pixels();
        // Rounding may add a little.
        let up_to = |a: f64, b: f64| a <= b * (1.0 + 1e-9);
        let fits = |s: &[f64; 2]| {
            let [mean, square] = s.map(|v| v / pixels);
            s.iter().all(|v| v.is_finite() && *v >= 0.0)
                && up_to(mean, square)
                && up_to(square, 255.0 * mean)
                && up_to(mean * mean, square)
        };
        if !sums.iter().all(fits) {
            return Err(StatError::InvalidParameter(
                "colour sums that no pictures have",
            ));
        }
        Ok(())
    }

    /// By colour what its numbers and their squares add up to.
    pub(super) fn sums(&self) -> Result<Vec<[f64; 2]>> {
        if let Some(sums) = &self.sums {
            return Ok(sums.clone());
        }
        let (here, colours) = (Here::now(), self.size[2]);
        let mut sums = try_vec(colours, [0u64; 2])?;
        // Whole pixels.
        let mut some = try_vec((SOME / colours).max(1) * colours, 0u8)?;
        for f in &self.files {
            let mut file = f.open()?;
            let mut left = f.stamp.0;
            while left > 0 {
                here.check()?;
                let n = usize::try_from(left).map_or(some.len(), |n| n.min(some.len()));
                let some = &mut some[..n];
                file.read_exact(some)?;
                left -= n as u64;
                for pixel in some.chunks_exact(colours) {
                    for (s, v) in sums.iter_mut().zip(pixel) {
                        s[0] += u64::from(*v);
                        s[1] += u64::from(*v).pow(2);
                    }
                }
            }
        }
        Ok(sums.iter().map(|s| s.map(|v| v as f64)).collect())
    }
}

/// Some pictures of some pieces, in memory.
#[derive(Debug)]
pub(super) struct Chapter {
    pixels: Vec<u8>,
    /// The bytes of a picture.
    each: usize,
    /// Each picture's number among all.
    pub ids: Vec<usize>,
    /// Those that are learned from, in that order.
    order: Vec<usize>,
}

impl Chapter {
    pub fn pixels(&self) -> &[u8] {
        &self.pixels[..self.ids.len() * self.each]
    }

    /// Those of `pixels`.
    #[cfg(test)]
    pub fn of(pixels: &[u8], ids: Vec<usize>) -> Self {
        Self {
            pixels: pixels.to_vec(),
            each: pixels.len() / ids.len(),
            order: (0..ids.len()).collect(),
            ids,
        }
    }

    fn new(room: usize, each: usize) -> Result<Self> {
        let bytes = room.checked_mul(each);
        let bytes = bytes.ok_or(StatError::InvalidParameter("a batch of too many pictures"))?;
        let mut new = Self {
            pixels: try_vec(bytes, 0)?,
            each,
            ids: try_vec(room, 0)?,
            order: try_vec(room, 0)?,
        };
        new.ids.clear();
        new.order.clear();
        Ok(new)
    }
}

/// What reads chapters.
struct Reader<'a> {
    x: &'a PictureFiles,
    room: Room,
    /// How many pictures are learned from in an epoch, and in all from now on.
    epoch: usize,
    needed: u64,
    rng: Rng,
    /// What watches the fit, and whether no one takes chapters any more.
    here: Here,
    gone: Arc<AtomicBool>,
}

impl Reader<'_> {
    /// The first picture of each piece, file by file.
    fn pieces(&self) -> Result<Vec<usize>> {
        let of = |f: &Own| (f.first..f.first + f.n).step_by(self.room.piece);
        let mut all = try_vec(self.x.files.iter().map(|f| of(f).len()).sum(), 0)?;
        let ids = self.x.files.iter().flat_map(of);
        all.iter_mut().zip(ids).for_each(|(to, id)| *to = id);
        Ok(all)
    }

    /// The file of the piece that starts with picture `id`, and how many it has.
    fn piece(&self, id: usize) -> (usize, usize) {
        let files = &self.x.files;
        let i = files.partition_point(|f| f.first <= id).saturating_sub(1);
        let n = files.get(i).map_or(0, |f| f.first + f.n - id);
        (i, n.min(self.room.piece))
    }

    /// Fills one chapter after another until no one takes them or needs more.
    fn run(
        mut self,
        mut pieces: Vec<usize>,
        spare: &Receiver<Chapter>,
        to: &SyncSender<Result<Chapter>>,
    ) {
        while self.needed > 0 {
            self.rng.shuffle(&mut pieces);
            let (mut rest, all) = (pieces.as_mut_slice(), self.epoch as u64);
            // No more than an epoch.
            let mut left = all.min(self.needed) as usize;
            self.needed -= left as u64;
            while left > 0 {
                let Ok(mut c) = spare.recv() else { return };
                let (mut n, mut held) = (0, 0);
                while let Some(&id) = rest.get(n).filter(|_| held < left) {
                    held += self.piece(id).1;
                    if held > self.room.pictures {
                        break;
                    }
                    n += 1;
                }
                let (own, more) = rest.split_at_mut(n);
                rest = more;
                let done = self.fill(own, &mut c);
                c.order.truncate(left);
                left -= c.order.len();
                let more = done.is_ok() && !c.order.is_empty();
                if to.send(done.map(|()| c)).is_err() || !more {
                    return;
                }
            }
        }
    }

    fn fill(&mut self, pieces: &mut [usize], c: &mut Chapter) -> Result<()> {
        // As they lie on the disk, which is faster.
        pieces.sort_unstable();
        let each = self.x.each();
        c.ids.clear();
        c.order.clear();
        // Each chapter opens its files anew, and so sees those that changed.
        let mut open: Option<(usize, File)> = None;
        for &mut id in pieces {
            self.here.check()?;
            if self.gone.load(Ordering::Relaxed) {
                return Err(StatError::Stopped);
            }
            let (i, n) = self.piece(id);
            let own = &self.x.files[i];
            let mut file = match open.take() {
                Some((at, file)) if at == i => file,
                _ => own.open()?,
            };
            let from = c.ids.len() * each;
            c.ids.extend(id..id + n);
            file.seek(SeekFrom::Start((id - own.first) as u64 * each as u64))?;
            file.read_exact(&mut c.pixels[from..from + n * each])?;
            open = Some((i, file));
        }
        c.order.extend(0..c.ids.len());
        self.rng.shuffle(&mut c.order);
        Ok(())
    }
}

/// A picture of a batch: which of the two chapters it is in, where, and its number
/// among all.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Row {
    pub half: usize,
    pub at: usize,
    pub id: usize,
}

/// Two chapters, one of which is learned from, and how others get here.
pub(super) struct Shelf {
    halves: [Option<Chapter>; 2],
    room: usize,
    /// The one that is learned from, and how far.
    now: usize,
    at: usize,
    /// The half that has other pictures than when last asked.
    fresh: Option<usize>,
    from: Receiver<Result<Chapter>>,
    back: SyncSender<Chapter>,
    /// Tells the reader that this is gone.
    gone: Arc<AtomicBool>,
}

impl Drop for Shelf {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::Relaxed);
    }
}

impl Shelf {
    /// Runs `then` with chapters of `x`, whose epochs have `epoch` pictures each,
    /// until it was given `needed`.
    pub fn with<T>(
        x: &PictureFiles,
        room: Room,
        epoch: usize,
        needed: u64,
        rng: Rng,
        then: impl FnOnce(Self) -> Result<T>,
    ) -> Result<T> {
        let (back, spare) = sync_channel(2);
        let (to, from) = sync_channel(2);
        for _ in 0..2 {
            // There is room for both, and someone to take them.
            let _ = back.send(Chapter::new(room.pictures, x.each())?);
        }
        let reader = Reader {
            x,
            room,
            epoch,
            needed,
            rng,
            here: Here::now(),
            gone: Arc::default(),
        };
        let (pieces, gone) = (reader.pieces()?, Arc::clone(&reader.gone));
        std::thread::scope(|s| {
            let builder = std::thread::Builder::new().name("ferrostat-pictures".into());
            builder.spawn_scoped(s, move || reader.run(pieces, &spare, &to))?;
            let mut shelf = Self {
                halves: [None, None],
                room: room.pictures,
                now: 1,
                at: 0,
                fresh: None,
                from,
                back,
                gone,
            };
            shelf.next()?;
            // The reader stops once the shelf is gone.
            then(shelf)
        })
    }

    /// Puts the next chapter in place of the one before this.
    fn next(&mut self) -> Result<()> {
        let half = 1 - self.now;
        let new = self.from.recv();
        let new = new.map_err(|_| StatError::Io(ErrorKind::UnexpectedEof))??;
        self.halves[half] = Some(new);
        (self.now, self.at, self.fresh) = (half, 0, Some(half));
        Ok(())
    }

    /// Picture `i` of the chapter that is learned from.
    pub fn row(&self, i: usize) -> Option<Row> {
        let c = self.halves[self.now].as_ref()?;
        let at = *c.order.get(i)?;
        Some(Row {
            half: self.now,
            at,
            id: *c.ids.get(at)?,
        })
    }

    /// The pictures of a chapter at most.
    pub fn room(&self) -> usize {
        self.room
    }

    /// How many of them are learned from.
    pub fn len(&self) -> usize {
        (self.halves[self.now].as_ref()).map_or(0, |c| c.order.len())
    }

    /// Whether the next `batch` pictures take another chapter.
    pub fn ends(&self, batch: usize) -> bool {
        self.len() - self.at < batch
    }

    /// The bytes of both chapters.
    pub fn pixels(&self) -> [&[u8]; 2] {
        let [a, b] = &self.halves;
        [a, b].map(|c| c.as_ref().map_or(&[][..], Chapter::pixels))
    }

    /// The half that has other pictures than when last asked, and those.
    pub fn fresh(&mut self) -> Option<(usize, &Chapter)> {
        let half = self.fresh.take()?;
        Some((half, self.halves[half].as_ref()?))
    }

    /// Writes the pictures of the next batch.
    pub fn turn(&mut self, rows: &mut [Row]) -> Result<()> {
        // What the batch before ended with is done with.
        if let Some(c) = self.halves[1 - self.now].take() {
            let _ = self.back.send(c);
        }
        for row in rows {
            // Chapters have a batch at least, but for an epoch's last, so that the
            // one before this is not needed any more.
            if self.at == self.len() && self.halves[1 - self.now].is_none() {
                self.next()?;
            }
            *row = self.row(self.at).ok_or(StatError::EmptyInput)?;
            self.at += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::{self, Watcher};
    use std::sync::atomic::AtomicUsize;
    use std::sync::{mpsc::channel, Mutex};
    use std::time::Duration;

    const CHANGED: StatError =
        StatError::InvalidParameter("a file of pictures changed while it was in use");

    /// A folder that is gone after a test.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("ferrostat-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            Self(d)
        }

        /// Files of so many pictures of 2×1 pixels of 3 colours, whose first bytes
        /// say which each is.
        fn files(&self, counts: &[usize]) -> PictureFiles {
            let mut id = 0u32;
            let mut paths = Vec::new();
            for (i, n) in counts.iter().enumerate() {
                let mut all = Vec::new();
                for _ in 0..*n {
                    all.extend(id.to_le_bytes());
                    all.extend([7, 9]);
                    id += 1;
                }
                paths.push(self.0.join(i.to_string()));
                std::fs::write(&paths[i], all).unwrap();
            }
            PictureFiles::open(&paths, [2, 1, 3]).unwrap()
        }

        /// File `i`, to change it.
        fn file(&self, i: usize) -> File {
            let mut file = std::fs::OpenOptions::new();
            file.write(true).open(self.0.join(i.to_string())).unwrap()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Counts how often it is asked, which the reader does before each piece, and
    /// says to stop from some time on.
    struct Asked {
        times: AtomicUsize,
        most: usize,
    }

    impl Asked {
        fn new(most: usize) -> Arc<Self> {
            let times = AtomicUsize::new(0);
            Arc::new(Self { times, most })
        }
    }

    impl Watcher for Asked {
        fn stop(&self) -> bool {
            self.times.fetch_add(1, Ordering::Relaxed) >= self.most
        }
    }

    /// Whoever copies what is fresh has the pictures that rows are said to be of.
    #[test]
    fn an_epoch_has_every_picture_once_in_a_new_order() {
        let folder = Folder::new("epochs");
        let x = folder.files(&[3000, 1, 0, 5000, 640, 1359, 0]);
        assert_eq!(x.len(), 10_000);
        let room = |batch: usize, memory: usize| {
            let x = x.clone().memory(memory * 6);
            (batch, x.room(batch, Device::Cpu).unwrap())
        };
        let large = Room {
            pictures: 1000,
            piece: PIECE,
        };
        for (batch, room) in [
            room(64, 4000),
            room(1000, 0),
            room(7, 9990),
            room(4000, 5000),
            (900, large),
        ] {
            let steps = 10_000 / batch;
            let mut rows = vec![Row::default(); batch];
            let mut orders: Vec<Vec<usize>> = Vec::new();
            let run = |mut shelf: Shelf| {
                let mut copy = [Vec::new(), Vec::new()];
                for _ in 0..3 {
                    let mut order = Vec::new();
                    for _ in 0..steps {
                        let (ends, now) = (shelf.ends(batch), shelf.now);
                        shelf.turn(&mut rows)?;
                        assert_eq!(ends, shelf.now != now);
                        if let Some((half, c)) = shelf.fresh() {
                            assert!(c.ids.len() <= room.pictures);
                            copy[half] = c.pixels().to_vec();
                        }
                        for r in &rows {
                            let p = &shelf.pixels()[r.half][r.at * 6..][..6];
                            assert_eq!(p, &copy[r.half][r.at * 6..][..6]);
                            let id = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                            assert_eq!((id as usize, p[4], p[5]), (r.id, 7, 9));
                            order.push(r.id);
                        }
                    }
                    orders.push(order);
                }
                // No one said that more are needed.
                assert!(shelf.turn(&mut rows).is_err());
                Ok(())
            };
            let (epoch, rng) = (steps * batch, Rng::seed_from_u64(3));
            Shelf::with(&x, room, epoch, 3 * epoch as u64, rng, run).unwrap();
            for order in &orders {
                let mut seen = order.clone();
                seen.sort_unstable();
                seen.dedup();
                assert_eq!(seen.len(), steps * batch);
            }
            assert_ne!(orders[0], orders[1]);
            assert_ne!(orders[1], orders[2]);
        }
    }

    #[test]
    fn the_memory_is_enough() {
        // No one opens it.
        let of = |n: usize, side: usize, memory: usize| PictureFiles {
            files: vec![Own {
                path: PathBuf::new(),
                first: 0,
                n,
                stamp: (0, None),
            }],
            size: [side, side, 1],
            memory,
            sums: None,
        };
        let devices = [Device::Cpu, Device::Cuda(0), Device::Metal];
        for (n, side) in [(1000, 3), (50_000, 32), (10_000_000, 64)] {
            let each = side * side;
            for memory in [0, 1, 5000, 1 << 20, 1 << 28, 3 << 29] {
                for (batch, d) in [1, 7, 64, 500]
                    .into_iter()
                    .flat_map(|b| devices.map(|d| (b, d)))
                {
                    // What the GPU of a Mac has is in the same memory.
                    let own = [memory, memory / 2][usize::from(d == Device::Metal)];
                    let own = [own.min(MOST), own][usize::from(d == Device::Cpu)];
                    let Some(room) = of(n, side, memory).room(batch, d) else {
                        assert!(n * each <= own.max(2 * (batch + PIECE + 4) * each));
                        continue;
                    };
                    let least = (batch + room.piece).next_multiple_of(4);
                    assert!(2 * room.pictures * each <= own.max(2 * least * each));
                    assert!(room.pictures >= least && 2 * room.pictures < n);
                    assert!((1..=PIECE).contains(&room.piece));
                    assert!(room.piece == 1 || room.pictures >= MIXED * room.piece);
                    // Not much more than two batches.
                    assert!(2 * least <= 2 * batch + batch / 64 + 10 || 2 * least * each <= own);
                }
            }
        }
        // Nothing wraps.
        let lots = of(usize::MAX / 2, 64, usize::MAX);
        assert!(lots.room(1000, Device::Cpu).is_some());
        assert_eq!(lots.room(usize::MAX / 2, Device::Cpu), None);
        assert_eq!(lots.room(usize::MAX, Device::Cpu), None);
        assert_eq!(lots.all(), Err(MANY));
    }

    /// Where a file has one class after another, each chapter has some of all, and
    /// so does each batch.
    #[test]
    fn a_chapter_is_of_many_pieces() {
        let folder = Folder::new("pieces");
        let x = folder.files(&[2500, 7500]).memory(5000 * 6);
        let room = x.room(100, Device::Cpu).unwrap();
        assert_eq!((room.pictures, room.piece), (2500, 9));
        let mut rows = vec![Row::default(); 100];
        let run = |mut shelf: Shelf| {
            for _ in 0..200 {
                shelf.turn(&mut rows)?;
                for class in 0..4 {
                    let own = rows.iter().filter(|r| r.id / 2500 == class).count();
                    assert!(own < 60, "{own} of a batch are of class {class}");
                }
                let Some((_, c)) = shelf.fresh() else {
                    continue;
                };
                // An epoch's last chapter may be small.
                if c.ids.len() < 2400 {
                    continue;
                }
                let starts = |&&id: &&usize| (id % 2500).is_multiple_of(9);
                assert!(c.ids.iter().filter(starts).count() > 200);
                for class in 0..4 {
                    let own = c.ids.iter().filter(|&&id| id / 2500 == class).count();
                    let share = own as f64 / c.ids.len() as f64;
                    assert!((0.15..0.35).contains(&share), "{share} of class {class}");
                }
            }
            Ok(())
        };
        Shelf::with(&x, room, 10_000, 20_000, Rng::seed_from_u64(2), run).unwrap();
    }

    #[test]
    fn no_more_is_read_than_is_needed() {
        let folder = Folder::new("needed");
        let x = folder.files(&[400, 600]);
        let room = Room {
            pictures: 250,
            piece: 10,
        };
        let mut rows = vec![Row::default(); 60];
        // An epoch and more than a half.
        let asked = Asked::new(usize::MAX);
        watch::with(asked.clone(), || {
            Shelf::with(&x, room, 960, 1500, Rng::seed_from_u64(1), |mut shelf| {
                (0..25).try_for_each(|_| shelf.turn(&mut rows))
            })
        })
        .unwrap();
        assert_eq!(asked.times.load(Ordering::Relaxed), 96 + 54);

        /// Has whoever starts the second chapter wait.
        struct Wait(Asked, Mutex<Receiver<()>>);
        impl Watcher for Wait {
            fn stop(&self) -> bool {
                if self.0.times.fetch_add(1, Ordering::Relaxed) == 25 {
                    self.1.lock().unwrap().recv().unwrap();
                }
                false
            }
        }
        let (go, wait) = channel();
        let asked = Asked {
            times: AtomicUsize::new(0),
            most: 0,
        };
        let wait = Arc::new(Wait(asked, Mutex::new(wait)));
        watch::with(wait.clone(), || {
            Shelf::with(&x, room, 960, 1500, Rng::seed_from_u64(1), |shelf| {
                drop(shelf);
                go.send(()).unwrap();
                Ok(())
            })
        })
        .unwrap();
        // It read nothing after it was let go.
        assert_eq!(wait.0.times.load(Ordering::Relaxed), 26);
    }

    #[test]
    fn whoever_waits_for_files_can_be_stopped() {
        let folder = Folder::new("stopped");
        let x = folder.files(&[400, 600]);
        let room = Room {
            pictures: 250,
            piece: 10,
        };
        let stop = watch::with(Asked::new(30), || {
            Shelf::with(&x, room, 1000, 9000, Rng::seed_from_u64(1), |mut shelf| {
                let mut rows = vec![Row::default(); 100];
                (0..90).try_for_each(|_| shelf.turn(&mut rows))
            })
        });
        assert_eq!(stop, Err(StatError::Stopped));
        // They ask once for each of the two files.
        for most in [0, 1] {
            let (a, b) = watch::with(Asked::new(most), || (x.all(), x.sums()));
            assert_eq!((a, b), (Err(StatError::Stopped), Err(StatError::Stopped)));
        }
        let (a, b) = watch::with(Asked::new(4), || (x.all(), x.sums()));
        assert!(a.is_ok() && b.is_ok());
    }

    #[test]
    fn all_or_a_few_are_read_as_they_are() {
        let folder = Folder::new("all");
        let x = folder.files(&[70, 3]);
        let all = x.all().unwrap();
        assert_eq!(all.len(), 73 * 6);
        assert_eq!(all[72 * 6..][..6], [72, 0, 0, 0, 7, 9]);
        let plain = Pictures::new(&all, [2, 1, 3]).unwrap();
        assert_eq!(x.sums().unwrap(), plain.sums().unwrap());
        let room = |batch: usize, memory: usize| x.clone().memory(memory).room(batch, Device::Cpu);
        assert!(room(8, 73 * 6).is_none() && room(8, 73 * 6 - 1).is_some());
        // Two halves would hold no fewer.
        assert!(room(35, 0).is_some() && room(36, 0).is_none());
        // One that is larger than what is read at a time.
        let own = vec![3; SOME + 2];
        std::fs::write(folder.0.join("0"), &own).unwrap();
        let x = PictureFiles::open(&[folder.0.join("0")], [1, 2, 3]).unwrap();
        assert!(x.all().unwrap() == own);
        let n = (own.len() / 3) as f64;
        assert_eq!(x.sums().unwrap(), [[3.0 * n, 9.0 * n]; 3]);
        // It takes two reads, and each asks first.
        for most in [1, 2] {
            let stops = |r: Option<StatError>| assert_eq!(r.is_some(), most == 1);
            stops(watch::with(Asked::new(most), || x.all().err()));
            stops(watch::with(Asked::new(most), || x.sums().err()));
        }
        assert_eq!(x.pixels(), n);
    }

    #[test]
    fn sums_that_no_pictures_have_are_errors() {
        let folder = Folder::new("sums");
        // 146 pixels.
        let x = folder.files(&[70, 3]);
        let check = |s: [f64; 2]| {
            x.clone()
                .colour_sums(&[s, [146.0; 2], [0.0; 2]])
                .check_sums()
        };
        x.check_sums().unwrap();
        x.clone()
            .colour_sums(&x.sums().unwrap())
            .check_sums()
            .unwrap();
        let one = x.clone().colour_sums(&[[1.0, 1.0]]);
        assert!(matches!(
            one.check_sums(),
            Err(StatError::DimensionMismatch { .. })
        ));
        // What rounding does is no matter.
        for s in [
            [146.0, 146.0 - 1e-9],
            [146.0 * 255.0 + 1e-9, 146.0 * 255.0 * 255.0],
            [20.0, 400.0],
        ] {
            assert_eq!(check(s), Ok(()), "{s:?}");
        }
        for s in [
            [f64::NAN, 1.0],
            [1.0, f64::NAN],
            [f64::INFINITY; 2],
            [1e300; 2],
            [-1.0, 1.0],
            [2.0, 1.0],
            [1.0, 256.0],
            [146.0 * 9.0, 146.0 * 80.0],
        ] {
            assert!(
                matches!(check(s), Err(StatError::InvalidParameter(_))),
                "{s:?}"
            );
        }
    }

    /// A file that is not what it was, or gone, ends it with an error, wherever
    /// the reader is, and so does who learns.
    #[test]
    fn what_goes_wrong_is_an_error() {
        let folder = Folder::new("wrong");
        let x = folder.files(&[200, 200, 200]);
        let room = Room {
            pictures: 140,
            piece: 20,
        };
        let steps = |x: &PictureFiles, mut then: Box<dyn FnMut()>| {
            Shelf::with(x, room, 600, 3000, Rng::seed_from_u64(1), |mut shelf| {
                let mut rows = vec![Row::default(); 60];
                (0..50).try_for_each(|step| {
                    if step == 10 {
                        then();
                    }
                    shelf.turn(&mut rows)
                })
            })
        };
        let nothing = || Box::new(|| ()) as Box<dyn FnMut()>;
        steps(&x, nothing()).unwrap();
        // Written anew while others learn, though it is as long as before.
        let file = folder.file(1);
        let later = SystemTime::now() + Duration::from_secs(5);
        let write = Box::new(move || file.set_modified(later).unwrap());
        assert_eq!(steps(&x, write), Err(CHANGED));
        let x = folder.files(&[200, 200, 200]);
        folder.file(1).set_len(6 * 199).unwrap();
        assert_eq!(steps(&x, nothing()), Err(CHANGED));
        assert_eq!(x.all(), Err(CHANGED));
        assert_eq!(x.sums(), Err(CHANGED));
        std::fs::remove_file(folder.0.join("1")).unwrap();
        let gone = StatError::Io(ErrorKind::NotFound);
        assert_eq!(steps(&x, nothing()), Err(gone));
        // Whoever opens a pipe waits for one who writes to it.
        #[cfg(unix)]
        {
            let pipe = folder.0.join("1");
            let made = std::process::Command::new("mkfifo").arg(&pipe).status();
            if made.is_ok_and(|s| s.success()) {
                assert_eq!(x.all(), Err(CHANGED));
                std::fs::remove_file(pipe).unwrap();
            }
        }

        let open = |path: PathBuf, size: [usize; 3]| {
            PictureFiles::open(&[folder.0.join("0"), path], size).map(|x| x.len())
        };
        assert_eq!(open(folder.0.join("0"), [2, 1, 3]), Ok(400));
        assert_eq!(open(folder.0.join("1"), [2, 1, 3]), Err(gone));
        assert!(open(folder.0.join("0"), [0, 1, 1]).is_err());
        let not = StatError::InvalidParameter("not a file of pictures");
        assert_eq!(open(folder.0.clone(), [2, 1, 3]), Err(not));
        #[cfg(unix)]
        assert_eq!(open("/dev/null".into(), [2, 1, 3]), Err(not));
        folder.file(2).set_len(6 * 9 + 5).unwrap();
        let short = StatError::BadData {
            shard: 1,
            row: 9,
            column: 0,
            what: "a file isn't a whole number of pictures",
        };
        assert_eq!(open(folder.0.join("2"), [2, 1, 3]), Err(short));
    }
}
