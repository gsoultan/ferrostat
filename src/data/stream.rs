use super::pcg::Pcg;
use super::{Batch, Dataset, Rows, Source, Stats, Targets, BATCH};
use crate::error::{Result, StatError};
use crate::tensor::Shape;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

pub(super) const GONE: StatError = StatError::InvalidParameter("a thread reading data has ended");
pub(super) const ROWS: StatError =
    StatError::InvalidParameter("a source read more examples than there was room for");
const PANIC: StatError = StatError::InvalidParameter("a source of data panicked");
const CLASS: StatError = StatError::InvalidParameter("a target is not a class");

/// The examples of a chunk, which a thread reads at once: up to 4 MiB of
/// them, and up to 8192.
pub(super) fn chunk_rows(features: usize) -> usize {
    ((1 << 20) / features.saturating_add(1)).clamp(1, 8192)
}

/// Calls `f`, whose panic becomes an error.
pub(super) fn guard(f: impl FnOnce() -> Result<()>) -> Result<()> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(Err(PANIC))
}

struct Chunk {
    x: Vec<f32>,
    y: Vec<f32>,
    n: usize,
}

enum Message {
    Rows(Chunk),
    /// The end of a shard.
    End(Result<()>),
}

/// What goes between a reader and the stream. Unlike the channels of the
/// standard library it never allocates when a thread has to wait.
struct Pipe {
    state: Mutex<State>,
    changed: Condvar,
}

struct State {
    /// To the stream, up to `MESSAGES`, each with its run.
    messages: VecDeque<(u64, Message)>,
    /// Chunks that go back.
    free: Vec<Chunk>,
    /// Whether the stream or the thread has ended.
    closed: bool,
}

const MESSAGES: usize = 4;
const CHUNKS: usize = 3;

impl Pipe {
    /// With all the chunks, of which the system gives out the memory only
    /// when they are first filled.
    fn new(features: usize) -> Self {
        let n = chunk_rows(features);
        let mut free = Vec::with_capacity(CHUNKS);
        free.resize_with(CHUNKS, || Chunk {
            x: vec![0.0; n * features],
            y: vec![0.0; n],
            n: 0,
        });
        Self {
            state: Mutex::new(State {
                messages: VecDeque::with_capacity(MESSAGES),
                free,
                closed: false,
            }),
            changed: Condvar::new(),
        }
    }

    /// Calls `f` until it returns something. `None` once the pipe is closed,
    /// unless what is left of its messages is still wanted.
    fn wait<T>(&self, last: bool, mut f: impl FnMut(&mut State) -> Option<T>) -> Option<T> {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if s.closed && !last {
                return None;
            }
            if let Some(v) = f(&mut s) {
                drop(s);
                self.changed.notify_all();
                return Some(v);
            }
            if s.closed {
                return None;
            }
            s = self.changed.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits for room for a message. Returns whether anyone is there for it.
    fn send(&self, run: u64, m: Message) -> bool {
        let mut m = Some((run, m));
        self.wait(false, |s| {
            if s.messages.len() == MESSAGES {
                return None;
            }
            s.messages.extend(m.take());
            Some(())
        })
        .is_some()
    }

    fn receive(&self) -> Result<(u64, Message)> {
        self.wait(true, |s| s.messages.pop_front()).ok_or(GONE)
    }

    /// Waits for a chunk to fill.
    fn chunk(&self) -> Result<Chunk> {
        self.wait(false, |s| s.free.pop()).ok_or(GONE)
    }

    fn give(&self, c: Chunk) {
        let mut c = Some(c);
        self.wait(true, |s| {
            s.free.extend(c.take());
            Some(())
        });
    }

    fn close(&self) {
        let mut s = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        s.closed = true;
        drop(s);
        self.changed.notify_all();
    }
}

/// The epoch that the readers are to read.
struct Plan {
    run: u64,
    order: Vec<usize>,
}

struct Shared {
    plan: Mutex<Plan>,
    changed: Condvar,
    /// The run of the plan, 0 before the first, and `STOP` at the end.
    run: AtomicU64,
}

const STOP: u64 = u64::MAX;

impl Shared {
    fn plan(&self) -> MutexGuard<'_, Plan> {
        self.plan.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, run: u64, change: impl FnOnce(&mut Plan)) {
        let mut p = self.plan();
        change(&mut p);
        p.run = run;
        self.run.store(run, Ordering::Release);
        self.changed.notify_all();
    }

    fn is(&self, run: u64) -> bool {
        self.run.load(Ordering::Acquire) == run
    }
}

/// How a reader changes the examples on their way.
#[derive(Clone, Default)]
struct Prepare {
    /// Means, and what to multiply with.
    normal: Option<Arc<(Vec<f32>, Vec<f32>)>>,
    classes: bool,
}

/// The class that `y` stands for, if one.
fn class(y: f32) -> Option<f32> {
    let y = f64::from(y);
    let r = y.round();
    ((0.0..2_147_483_648.0).contains(&r) && (y - r).abs() <= 1e-3).then_some(r as f32)
}

impl Prepare {
    fn apply(&self, c: &mut Chunk, f: usize) -> Result<()> {
        if let Some(s) = &self.normal {
            for x in c.x[..c.n * f].chunks_exact_mut(f) {
                for ((x, m), s) in x.iter_mut().zip(&s.0).zip(&s.1) {
                    *x = (*x - m) * s;
                }
            }
        }
        if self.classes {
            for y in &mut c.y[..c.n] {
                *y = class(*y).ok_or(CLASS)?;
            }
        }
        Ok(())
    }
}

/// What a thread that reads shards works with.
struct Reader<S: Source> {
    source: Arc<S>,
    shared: Arc<Shared>,
    /// The features of the source.
    f: usize,
    /// It reads every `step`-th shard of the plan from the `first` on.
    first: usize,
    step: usize,
    prepare: Prepare,
    pipe: Arc<Pipe>,
}

impl<S: Source> Drop for Reader<S> {
    fn drop(&mut self) {
        self.pipe.close();
    }
}

impl<S: Source> Reader<S> {
    fn run(self) {
        let mut rows = S::Rows::default();
        let mut spare = None;
        let mut run = 0;
        loop {
            {
                let mut p = self.shared.plan();
                while p.run == run {
                    p = self
                        .shared
                        .changed
                        .wait(p)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                run = p.run;
            }
            let mut at = self.first;
            while run != STOP && self.shared.is(run) {
                let shard = {
                    let p = self.shared.plan();
                    if p.run != run {
                        break;
                    }
                    p.order.get(at).copied()
                };
                let Some(shard) = shard else { break };
                at += self.step;
                let r = guard(|| self.shard(run, shard, &mut rows, &mut spare));
                if !self.pipe.send(run, Message::End(r)) {
                    return;
                }
                if r.is_err() {
                    // The epoch ends when the consumer gets there.
                    break;
                }
            }
            if run == STOP {
                return;
            }
        }
    }

    /// Reads one shard, or until the run is over.
    fn shard(
        &self,
        run: u64,
        shard: usize,
        rows: &mut S::Rows,
        spare: &mut Option<Chunk>,
    ) -> Result<()> {
        let f = self.f;
        self.source.open(shard, rows)?;
        loop {
            let mut c = match spare.take() {
                Some(c) => c,
                None => self.pipe.chunk()?,
            };
            if !self.shared.is(run) {
                *spare = Some(c);
                return Ok(());
            }
            let n = match rows.read(&mut c.x, &mut c.y) {
                Ok(n) if n <= c.y.len() => n,
                r => {
                    *spare = Some(c);
                    return Err(r.err().unwrap_or(ROWS));
                }
            };
            if n == 0 {
                *spare = Some(c);
                return Ok(());
            }
            c.n = n;
            if let Err(e) = self.prepare.apply(&mut c, f) {
                *spare = Some(c);
                return Err(e);
            }
            if !self.pipe.send(run, Message::Rows(c)) {
                return Err(GONE);
            }
        }
    }
}

/// One of the threads, as the stream sees it.
struct Lane {
    pipe: Arc<Pipe>,
    thread: Option<JoinHandle<()>>,
}

/// The shuffle buffer: examples in slots, those in `live` being full.
#[derive(Default)]
struct Mixer {
    size: usize,
    filled: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    /// The slots that are left at the end of the epoch.
    live: Vec<usize>,
}

/// A dataset read from a [`Source`] by a few threads, ahead of the batches.
///
/// Shards are read in order, or in a new random order every epoch, and with
/// [`shuffle`](Self::shuffle) their examples are mixed in a buffer. The
/// order depends on the seed and the number of the epoch only, not on the
/// threads. Memory stays the same however many examples there are: three
/// chunks of at most 4 MiB for each thread, the shuffle buffer and a
/// batch, all kept from epoch to epoch.
pub struct Stream<S: Source> {
    source: Arc<S>,
    batch: usize,
    seed: Option<u64>,
    drop_last: bool,
    threads: usize,
    buffer: usize,
    prepare: Prepare,
    error: Option<StatError>,

    shared: Arc<Shared>,
    lanes: Vec<Lane>,
    run: u64,
    shards: usize,
    f: usize,
    /// The place in the plan of the shard being read.
    at: usize,
    over: bool,
    rng: Pcg,
    mixer: Mixer,
    /// The chunk whose rows from the given one on are next.
    chunk: Option<(Chunk, usize)>,
    x: Vec<f32>,
    y: Vec<f32>,
    c: Vec<usize>,
}

impl<S: Source> std::fmt::Debug for Stream<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stream")
            .field("shards", &self.source.shards())
            .field("features", &self.source.features())
            .field("batch", &self.batch)
            .field("prefetch", &self.threads)
            .finish_non_exhaustive()
    }
}

impl<S: Source> Stream<S> {
    /// Batches of 1 of the examples of `source`, in order, read by up to 4
    /// threads.
    pub fn new(source: S) -> Self {
        Self {
            source: Arc::new(source),
            batch: 1,
            seed: None,
            drop_last: false,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(4)),
            buffer: 10_000,
            prepare: Prepare::default(),
            error: None,
            shared: Arc::new(Shared {
                plan: Mutex::new(Plan {
                    run: 0,
                    order: Vec::new(),
                }),
                changed: Condvar::new(),
                run: AtomicU64::new(0),
            }),
            lanes: Vec::new(),
            run: 0,
            shards: 0,
            f: 0,
            at: 0,
            over: true,
            rng: Pcg::new(0, 0),
            mixer: Mixer::default(),
            chunk: None,
            x: Vec::new(),
            y: Vec::new(),
            c: Vec::new(),
        }
    }

    /// The source.
    pub fn source(&self) -> &S {
        &self.source
    }

    /// Sets the examples per batch, at least 1.
    #[must_use]
    pub fn batch(mut self, n: usize) -> Self {
        self.batch = n;
        self.over = true;
        self
    }

    /// Takes the shards in a new random order every epoch, and mixes their
    /// examples in the [`shuffle_buffer`](Self::shuffle_buffer).
    #[must_use]
    pub fn shuffle(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Leaves out a last batch that is smaller than the others.
    #[must_use]
    pub fn drop_last(mut self) -> Self {
        self.drop_last = true;
        self
    }

    /// Sets how many shards are read at the same time, each by a thread.
    #[must_use]
    pub fn prefetch(mut self, shards: usize) -> Self {
        self.stop();
        self.threads = shards;
        self
    }

    /// Sets how many examples are held to mix them, 10 000 if not set: each
    /// that is given out is drawn from them at random, and the next one read
    /// takes its place. With 0 only the shards are shuffled.
    #[must_use]
    pub fn shuffle_buffer(mut self, rows: usize) -> Self {
        self.buffer = rows;
        self
    }

    /// Gives the targets as classes. One that is not a whole number from 0
    /// on, to a thousandth, is an error then.
    #[must_use]
    pub fn classes(mut self) -> Self {
        self.stop();
        self.prepare.classes = true;
        self
    }

    /// Subtracts the mean of each feature and divides by its deviation, if
    /// that is not 0.
    #[must_use]
    pub fn normalize(mut self, stats: &Stats) -> Self {
        self.stop();
        let f = self.source.features();
        if stats.mean.len() != f || stats.std.len() != f {
            self.error = Some(StatError::DimensionMismatch {
                expected: f,
                found: stats.mean.len(),
            });
            return self;
        }
        let scale = |&s: &f32| if s > 0.0 { 1.0 / s } else { 1.0 };
        let scale = stats.std.iter().map(scale).collect();
        self.prepare.normal = Some(Arc::new((stats.mean.clone(), scale)));
        self
    }

    /// Starts the threads that read.
    fn spawn(&mut self) -> Result<()> {
        let step = self.threads.min(self.shards);
        self.run = 0;
        self.shared.set(0, |_| {});
        for first in 0..step {
            let pipe = Arc::new(Pipe::new(self.f));
            let reader = Reader {
                source: self.source.clone(),
                shared: self.shared.clone(),
                f: self.f,
                first,
                step,
                prepare: self.prepare.clone(),
                pipe: pipe.clone(),
            };
            let thread = std::thread::Builder::new()
                .name("ferrostat-data".into())
                .spawn(|| reader.run());
            let thread = match thread {
                Ok(t) => t,
                Err(e) => {
                    self.stop();
                    return Err(e.into());
                }
            };
            self.lanes.push(Lane {
                pipe,
                thread: Some(thread),
            });
        }
        Ok(())
    }

    /// Ends the threads.
    fn stop(&mut self) {
        self.shared.set(STOP, |_| {});
        self.over = true;
        self.chunk = None;
        for Lane { pipe, thread } in self.lanes.drain(..) {
            // Wakes a thread that waits for room or for a chunk.
            pipe.close();
            if let Some(t) = thread {
                let _ = t.join();
            }
        }
    }

    /// Gets the next chunk with rows if there is none. Returns whether
    /// there is one.
    fn load(&mut self) -> Result<bool> {
        if let Some((c, at)) = self.chunk.take_if(|(c, at)| *at == c.n) {
            debug_assert_eq!(at, c.n);
            let lane = self.at % self.lanes.len();
            self.lanes[lane].pipe.give(c);
        }
        while self.chunk.is_none() {
            if self.at == self.shards {
                return Ok(false);
            }
            let lane = &self.lanes[self.at % self.lanes.len()];
            let (run, m) = lane.pipe.receive()?;
            match m {
                Message::Rows(c) if run == self.run => self.chunk = Some((c, 0)),
                Message::Rows(c) => lane.pipe.give(c),
                Message::End(r) if run == self.run => {
                    r?;
                    self.at += 1;
                }
                Message::End(_) => {}
            }
        }
        Ok(true)
    }

    /// Puts rows into the batch until it is full. Returns how many it has.
    fn gather(&mut self) -> Result<usize> {
        let f = self.f;
        let mut n = 0;
        while n < self.batch && self.load()? {
            let Some((c, at)) = &mut self.chunk else {
                break;
            };
            let (x, y) = (&mut self.x[n * f..], &mut self.y[n..self.batch]);
            if self.mixer.size == 0 {
                let m = y.len().min(c.n - *at);
                x[..m * f].copy_from_slice(&c.x[*at * f..(*at + m) * f]);
                y[..m].copy_from_slice(&c.y[*at..*at + m]);
                *at += m;
                n += m;
                continue;
            }
            let b = &mut self.mixer;
            if b.filled < b.size {
                let m = (b.size - b.filled).min(c.n - *at);
                let to = b.filled;
                b.x[to * f..(to + m) * f].copy_from_slice(&c.x[*at * f..(*at + m) * f]);
                b.y[to..to + m].copy_from_slice(&c.y[*at..*at + m]);
                *at += m;
                b.filled += m;
                continue;
            }
            for (x, y) in x.chunks_exact_mut(f).zip(y) {
                if *at == c.n {
                    break;
                }
                let slot = self.rng.below(b.size);
                let old = &mut b.x[slot * f..(slot + 1) * f];
                x.copy_from_slice(old);
                old.copy_from_slice(&c.x[*at * f..(*at + 1) * f]);
                *y = std::mem::replace(&mut b.y[slot], c.y[*at]);
                *at += 1;
                n += 1;
            }
        }
        if n < self.batch && self.mixer.filled > 0 {
            let b = &mut self.mixer;
            if b.live.is_empty() {
                b.live.extend(0..b.filled);
            }
            while n < self.batch && !b.live.is_empty() {
                let slot = b.live.swap_remove(self.rng.below(b.live.len()));
                self.x[n * f..(n + 1) * f].copy_from_slice(&b.x[slot * f..(slot + 1) * f]);
                self.y[n] = b.y[slot];
                n += 1;
            }
            if b.live.is_empty() {
                b.filled = 0;
            }
        }
        Ok(n)
    }
}

/// Makes `v` hold `n` values.
fn room<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> Result<()> {
    if v.len() < n {
        v.try_reserve_exact(n - v.len())
            .map_err(|_| StatError::InvalidParameter("out of memory"))?;
        v.resize(n, T::default());
    }
    Ok(())
}

impl<S: Source> Dataset for Stream<S> {
    fn start(&mut self, epoch: u64) -> Result<()> {
        self.over = true;
        if let Some(e) = self.error {
            return Err(e);
        }
        if self.batch == 0 {
            return Err(BATCH);
        }
        if self.threads == 0 {
            return Err(StatError::InvalidParameter(
                "at least 1 shard must be read ahead",
            ));
        }
        let (shards, f) = (self.source.shards(), self.source.features());
        if shards == 0 || f == 0 {
            return Err(StatError::EmptyInput);
        }
        let large = StatError::InvalidParameter("batch or shuffle buffer too large");
        room(&mut self.x, self.batch.checked_mul(f).ok_or(large)?)?;
        room(&mut self.y, self.batch)?;
        if self.prepare.classes {
            room(&mut self.c, self.batch)?;
        }
        self.mixer.size = if self.seed.is_some() { self.buffer } else { 0 };
        room(
            &mut self.mixer.x,
            self.mixer.size.checked_mul(f).ok_or(large)?,
        )?;
        room(&mut self.mixer.y, self.mixer.size)?;
        self.mixer.filled = 0;
        self.mixer.live.clear();
        self.mixer.live.reserve(self.mixer.size);
        if let Some((c, _)) = self.chunk.take() {
            let lane = self.at % self.lanes.len();
            self.lanes[lane].pipe.give(c);
        }
        if self.lanes.is_empty() || (self.shards, self.f) != (shards, f) {
            self.stop();
            self.f = f;
            self.shards = shards;
            self.spawn()?;
        }
        self.rng = Pcg::new(self.seed.unwrap_or(0), epoch);
        self.run += 1;
        let (rng, shuffle) = (&mut self.rng, self.seed.is_some());
        self.shared.set(self.run, |p| {
            if shuffle {
                rng.permutation(shards, &mut p.order);
            } else {
                p.order.clear();
                p.order.extend(0..shards);
            }
        });
        self.at = 0;
        self.over = false;
        Ok(())
    }

    fn next(&mut self) -> Result<Option<Batch<'_>>> {
        if self.over {
            return Ok(None);
        }
        let f = self.f;
        let whole = |c: &Option<(Chunk, usize)>, batch| match c {
            Some((c, at)) if c.n - at >= batch => Some(*at),
            _ => None,
        };
        // A batch that lies in a chunk need not be copied.
        let mut inside = None;
        if self.mixer.size == 0 {
            match self.load() {
                Ok(_) => inside = whole(&self.chunk, self.batch),
                Err(e) => {
                    self.over = true;
                    return Err(e);
                }
            }
        }
        let n = if inside.is_some() {
            self.batch
        } else {
            match self.gather() {
                Ok(n) => n,
                Err(e) => {
                    self.over = true;
                    return Err(e);
                }
            }
        };
        if n < self.batch {
            self.over = true;
            if n == 0 || self.drop_last {
                return Ok(None);
            }
        }
        let (x, y) = match (&mut self.chunk, inside) {
            (Some((c, next)), Some(at)) => {
                *next = at + n;
                (&c.x[at * f..*next * f], &c.y[at..*next])
            }
            _ => (&self.x[..n * f], &self.y[..n]),
        };
        let y = if self.prepare.classes {
            for (c, &y) in self.c.iter_mut().zip(y) {
                *c = y as usize;
            }
            Targets::Classes(&self.c[..n])
        } else {
            Targets::Values(Shape::new(&[n])?, y)
        };
        let shape = Shape::new(&[n, f])?;
        Ok(Some(Batch { shape, x, y }))
    }
}

impl<S: Source> Drop for Stream<S> {
    fn drop(&mut self) {
        self.stop();
    }
}
