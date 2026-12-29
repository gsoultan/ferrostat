//! Pictures in files, of which a network learns from more than fit in memory:
//! a thread reads some ahead, mixed from all files, while it learns from others.

use super::super::try_vec;
use super::Pictures;
use crate::error::{Result, StatError};
use crate::random::Rng;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

/// Pictures that are read in one go. Disks read many bytes on end far faster
/// than as many here and there.
pub(super) const BLOCK: usize = 64;

/// Pictures in files, from which
/// [`ConvClassifier::fit_files`](super::ConvClassifier::fit_files) learns without
/// ever having all of them in memory.
///
/// A file holds the bytes of whole pictures of one size, one after another, and
/// nothing else: row by row from the top, then column by column, and last colour
/// by colour. The files may hold different numbers of pictures, in any order.
///
/// ```no_run
/// use ferrostat::ml::PictureFiles;
///
/// let x = PictureFiles::open(&["photos-0", "photos-1"], [48, 48, 3])?.memory(1 << 30);
/// println!("{} pictures", x.len());
/// # Ok::<(), ferrostat::StatError>(())
/// ```
#[derive(Debug, Clone)]
pub struct PictureFiles {
    /// Each with its number of pictures.
    files: Vec<(PathBuf, usize)>,
    size: [usize; 3],
    memory: usize,
    sums: Option<Vec<[f64; 2]>>,
}

impl PictureFiles {
    /// The pictures of `files`, one file after another, each
    /// `[height, width, colours]`. They are looked for, but not yet read.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if a side is 0 or a file isn't a whole
    /// number of pictures, and [`StatError::Io`] if one can't be looked at.
    pub fn open<P: AsRef<Path>>(files: &[P], size: [usize; 3]) -> Result<Self> {
        // The size is one that pictures can have.
        let each = Pictures::new(&[], size)?.each();
        let of = |path: &P| {
            let path = path.as_ref();
            match usize::try_from(std::fs::metadata(path)?.len()) {
                Ok(n) if n.is_multiple_of(each) => Ok((path.to_owned(), n / each)),
                _ => Err(StatError::InvalidParameter(
                    "a file isn't a whole number of pictures",
                )),
            }
        };
        Ok(Self {
            files: files.iter().map(of).collect::<Result<_>>()?,
            size,
            memory: 1 << 30,
            sums: None,
        })
    }

    /// The most bytes of pictures in memory while a network learns (default 1
    /// GiB), but never fewer than two batches have. A GPU of its own takes as many
    /// again, up to 1 GiB. If all pictures fit they are read once; else a network
    /// learns from half as many at a time, which are mixed: the more, the better.
    pub fn memory(mut self, bytes: usize) -> Self {
        self.memory = bytes;
        self
    }

    /// Says what the numbers of each colour add up to over all pictures, and their
    /// squares, as `[sum, squares]`. Without that all files are read once more to
    /// learn it.
    pub fn colour_sums(mut self, sums: &[[f64; 2]]) -> Self {
        self.sums = Some(sums.to_vec());
        self
    }

    /// How many there are.
    pub fn len(&self) -> usize {
        self.files.iter().map(|f| f.1).sum()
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

    /// The pictures of each half of the memory for batches of `batch`, `most`
    /// bytes in all, or none if all fit.
    pub(super) fn room(&self, batch: usize, most: usize) -> Option<usize> {
        let (each, memory) = (self.each(), self.memory.min(most));
        if self.len().saturating_mul(each) <= memory {
            return None;
        }
        // A batch lies in no more than two chapters. Where a chapter starts, a
        // word of a GPU's memory does.
        let least = batch.saturating_add(BLOCK).next_multiple_of(4);
        Some((memory / 2 / each / 4 * 4).max(least))
    }

    /// All pictures.
    pub(super) fn all(&self) -> Result<Vec<u8>> {
        let mut all = try_vec(self.len() * self.each(), 0u8)?;
        let mut rest = all.as_mut_slice();
        for (path, n) in &self.files {
            let (own, more) = rest.split_at_mut(n * self.each());
            File::open(path)?.read_exact(own)?;
            rest = more;
        }
        Ok(all)
    }

    /// By colour what its numbers and their squares add up to.
    pub(super) fn sums(&self) -> Result<Vec<[f64; 2]>> {
        let colours = self.size[2];
        if let Some(sums) = &self.sums {
            super::super::check_len(colours, sums.len())?;
            return Ok(sums.clone());
        }
        let mut sums = try_vec(colours, [0u64; 2])?;
        let mut some = try_vec(BLOCK * self.each(), 0u8)?;
        for (path, n) in &self.files {
            let mut file = File::open(path)?;
            for from in (0..*n).step_by(BLOCK) {
                let some = &mut some[..BLOCK.min(n - from) * self.each()];
                file.read_exact(some)?;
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

/// Some pictures of some blocks, in memory.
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

/// Pictures on end in a file: which file, the first in it and among all, and how
/// many.
#[derive(Clone, Copy)]
struct Block {
    file: usize,
    first: usize,
    id: usize,
    n: usize,
}

/// What reads chapters.
struct Reader<'a> {
    x: &'a PictureFiles,
    /// The pictures of a chapter at most.
    room: usize,
    /// How many are learned from in an epoch.
    epoch: usize,
    rng: Rng,
    /// The file read last.
    open: Option<(usize, File)>,
}

impl Reader<'_> {
    /// Fills one chapter after another until no one takes them.
    fn run(mut self, spare: &Receiver<Chapter>, to: &SyncSender<Result<Chapter>>) {
        let mut blocks = Vec::new();
        let mut id = 0;
        for (file, (_, n)) in self.x.files.iter().enumerate() {
            blocks.extend((0..*n).step_by(BLOCK).map(|first| Block {
                file,
                first,
                id: id + first,
                n: BLOCK.min(n - first),
            }));
            id += n;
        }
        loop {
            self.rng.shuffle(&mut blocks);
            let (mut rest, mut left) = (blocks.as_mut_slice(), self.epoch);
            while left > 0 {
                let Ok(mut c) = spare.recv() else { return };
                let (mut n, mut held) = (0, 0);
                while let Some(b) = rest.get(n).filter(|b| held + b.n <= self.room) {
                    held += b.n;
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

    fn fill(&mut self, blocks: &mut [Block], c: &mut Chapter) -> Result<()> {
        // As they lie on the disk, which is faster.
        blocks.sort_unstable_by_key(|b| b.id);
        let each = self.x.each();
        c.ids.clear();
        for b in blocks {
            let from = c.ids.len() * each;
            c.ids.extend(b.id..b.id + b.n);
            let mut file = match self.open.take() {
                Some((i, file)) if i == b.file => file,
                _ => File::open(&self.x.files[b.file].0)?,
            };
            file.seek(SeekFrom::Start((b.first * each) as u64))?;
            file.read_exact(&mut c.pixels[from..from + b.n * each])?;
            self.open = Some((b.file, file));
        }
        c.order.clear();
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
}

impl Shelf {
    /// Runs `then` with chapters of `room` pictures of `x`, whose epochs have
    /// `epoch` pictures each.
    pub fn with<T>(
        x: &PictureFiles,
        room: usize,
        epoch: usize,
        rng: Rng,
        then: impl FnOnce(Self) -> Result<T>,
    ) -> Result<T> {
        let (back, spare) = sync_channel(2);
        let (to, from) = sync_channel(2);
        for _ in 0..2 {
            // There is room for both, and someone to take them.
            let _ = back.send(Chapter::new(room, x.each())?);
        }
        let reader = Reader {
            x,
            room,
            epoch,
            rng,
            open: None,
        };
        std::thread::scope(|s| {
            let builder = std::thread::Builder::new().name("ferrostat-pictures".into());
            builder.spawn_scoped(s, move || reader.run(&spare, &to))?;
            let mut shelf = Self {
                halves: [None, None],
                room,
                now: 1,
                at: 0,
                fresh: None,
                from,
                back,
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
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn an_epoch_has_every_picture_once_in_a_new_order() {
        let folder = Folder::new("epochs");
        let x = folder.files(&[300, 1, 0, 500, 64, 135]);
        assert_eq!(x.len(), 1000);
        for (batch, memory) in [(64, 6 * 400), (100, 0), (7, 6 * 999), (900, 6 * 500)] {
            let x = x.clone().memory(memory);
            let room = x.room(batch, usize::MAX).unwrap();
            assert!(room >= batch + BLOCK && room.is_multiple_of(4));
            let steps = 1000 / batch;
            let mut rows = vec![Row::default(); batch];
            let mut orders: Vec<Vec<usize>> = Vec::new();
            let run = |mut shelf: Shelf| {
                assert_eq!(shelf.fresh().map(|f| f.0), Some(0));
                for _ in 0..3 {
                    let mut order = Vec::new();
                    for _ in 0..steps {
                        shelf.turn(&mut rows)?;
                        for r in &rows {
                            let p = &shelf.pixels()[r.half][r.at * 6..][..6];
                            let id = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                            assert_eq!((id as usize, p[4], p[5]), (r.id, 7, 9));
                            order.push(r.id);
                        }
                    }
                    orders.push(order);
                }
                Ok(())
            };
            Shelf::with(&x, room, steps * batch, Rng::seed_from_u64(3), run).unwrap();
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
    fn all_or_a_few_are_read_as_they_are() {
        let folder = Folder::new("all");
        let x = folder.files(&[70, 3]);
        let all = x.all().unwrap();
        assert_eq!(all.len(), 73 * 6);
        assert_eq!(all[72 * 6..][..6], [72, 0, 0, 0, 7, 9]);
        let plain = Pictures::new(&all, [2, 1, 3]).unwrap();
        assert_eq!(x.sums().unwrap(), plain.sums().unwrap());
        assert!(x.room(8, usize::MAX).is_none() && x.room(8, 73 * 6 - 1).is_some());
        let x = x.colour_sums(&[[1.0, 2.0]]);
        assert!(x.sums().is_err());
    }

    /// A file that is shorter than it was, or gone, ends it with an error, wherever
    /// the reader is, and so does who learns.
    #[test]
    fn what_goes_wrong_is_an_error() {
        let folder = Folder::new("wrong");
        let x = folder.files(&[200, 200, 200]);
        let steps = |x: &PictureFiles| {
            Shelf::with(x, 140, 600, Rng::seed_from_u64(1), |mut shelf| {
                let mut rows = vec![Row::default(); 60];
                (0..40).try_for_each(|_| shelf.turn(&mut rows))
            })
        };
        steps(&x).unwrap();
        let mut file = std::fs::OpenOptions::new();
        let file = file.write(true).open(folder.0.join("1")).unwrap();
        file.set_len(77).unwrap();
        assert_eq!(steps(&x), Err(StatError::Io(ErrorKind::UnexpectedEof)));
        assert!(matches!(x.all(), Err(StatError::Io(_))));
        assert!(matches!(x.sums(), Err(StatError::Io(_))));
        std::fs::remove_file(folder.0.join("1")).unwrap();
        assert_eq!(steps(&x), Err(StatError::Io(ErrorKind::NotFound)));
        let paths = [folder.0.join("0")];
        assert!(PictureFiles::open(&paths, [7, 1, 1]).is_err());
        assert!(PictureFiles::open(&paths, [0, 1, 1]).is_err());
        assert!(PictureFiles::open(&[folder.0.join("1")], [2, 1, 3]).is_err());
        // Whoever learns may stop at any time.
        let x = folder.files(&[200, 200, 200]);
        let stop = Shelf::with(&x, 140, 600, Rng::seed_from_u64(1), |_| {
            Err::<(), _>(StatError::Stopped)
        });
        assert_eq!(stop, Err(StatError::Stopped));
    }
}
