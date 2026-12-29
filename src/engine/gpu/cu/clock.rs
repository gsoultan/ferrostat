//! Where a device's time goes, for finding out what to make faster.
//!
//! A device writes the time to an event when everything queued before it is
//! done. With a clock every launch has one before and one after it, so what is
//! between them is what the kernel took, without the time that the device had
//! nothing to do.
//!
//! `unsafe` is used to call the driver.
#![allow(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::fmt::Write;
use std::ptr::null_mut;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::{Events, Handle};

/// How often something was done, how long it took, and for how many bytes.
#[derive(Default)]
struct Part {
    times: usize,
    took: Duration,
    bytes: usize,
}

impl Part {
    fn add(&mut self, took: Duration, bytes: usize) {
        self.times += 1;
        self.took += took;
        self.bytes += bytes;
    }
}

/// Launches whose times are not read yet, at most.
pub(super) const MOST: usize = 1 << 13;
/// The last launches that are told one after another.
const LAST: usize = 256;

#[derive(Default)]
struct State {
    /// What each kernel is, by its handle.
    names: HashMap<u64, String>,
    /// Launches whose times are not read yet: which kernel, for how many groups,
    /// and the events.
    open: Vec<(u64, u32, [Handle; 2])>,
    spare: Vec<Handle>,
    /// The last launches one after another, with milliseconds, if asked for.
    each: VecDeque<(u64, u32, f64)>,
    /// Milliseconds and launches by kernel.
    sums: HashMap<u64, (f64, usize)>,
    /// What the processor spent waiting.
    waited: Duration,
    waits: usize,
    /// What it spent on calls of each kind, and between one of a kind and the
    /// next of another; and the last call with its end.
    calls: HashMap<&'static str, Part>,
    between: HashMap<[&'static str; 2], Part>,
    before: Option<(&'static str, Instant)>,
    /// When the first launch was, and the last wait.
    first: Option<Instant>,
    last: Option<Instant>,
}

pub(super) struct Clock {
    events: Events,
    stream: Handle,
    /// Whether it tells of one launch after another as well.
    each: bool,
    state: Mutex<State>,
}

// SAFETY: events and streams may be used from any thread, and the state is behind
// a lock.
unsafe impl Send for Clock {}
// SAFETY: as above.
unsafe impl Sync for Clock {}

impl Clock {
    pub(super) fn new(events: Events, stream: Handle, each: bool) -> Self {
        Self {
            events,
            stream,
            each,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes how long the processor takes for what a program calls `what`, for
    /// that many bytes, and what it took since the last such call.
    pub(super) fn call<T>(&self, what: &'static str, bytes: usize, run: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = run();
        let end = Instant::now();
        let mut s = self.state();
        let last = s.before.replace((what, end));
        s.calls.entry(what).or_default().add(end - start, bytes);
        if let Some((last, at)) = last {
            let gap = start.saturating_duration_since(at);
            s.between.entry([last, what]).or_default().add(gap, 0);
        }
        out
    }

    /// Notes what a kernel is, by the first words of its body.
    pub(super) fn made(&self, kernel: u64, src: &str) {
        let body = src.rfind("bid = blockIdx.x;\n");
        let body = body.map_or(src, |at| &src[at + 18..]);
        let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut s = self.state();
        s.names.insert(kernel, body.chars().take(100).collect());
    }

    fn mark(&self, s: &mut State) -> Handle {
        let mut e = s.spare.pop().unwrap_or(null_mut());
        // SAFETY: `e` lives through the call, and is written before it is used.
        // Without an event nothing is measured.
        unsafe {
            if e.is_null() && (self.events.create)(&raw mut e, 0) != 0
                || (self.events.record)(e, self.stream) != 0
            {
                return null_mut();
            }
        }
        e
    }

    /// Runs `launch`, which launches so many groups of a kernel, or the library's
    /// product of that `name`. The kernels of products have odd numbers of their
    /// own.
    pub(super) fn launch<T>(
        &self,
        (kernel, groups): (u64, u32),
        name: impl FnOnce() -> String,
        launch: impl FnOnce() -> T,
    ) -> T {
        let mut s = self.state();
        s.first.get_or_insert_with(Instant::now);
        s.names.entry(kernel).or_insert_with(name);
        let a = self.mark(&mut s);
        let out = launch();
        let b = self.mark(&mut s);
        s.open.push((kernel, groups, [a, b]));
        out
    }

    /// Whether times have to be read before there are more launches.
    pub(super) fn full(&self) -> bool {
        self.state().open.len() >= MOST
    }

    /// Runs `wait`, after which the device has done everything, and reads the
    /// times.
    pub(super) fn wait<T>(&self, wait: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = wait();
        let mut s = self.state();
        s.waited += start.elapsed();
        s.waits += 1;
        s.last = Some(Instant::now());
        for (kernel, groups, [a, b]) in std::mem::take(&mut s.open) {
            let mut ms = 0.0;
            // SAFETY: `ms` lives through the call, and both events were recorded.
            let ok = !a.is_null()
                && !b.is_null()
                && unsafe { (self.events.elapsed)(&raw mut ms, a, b) } == 0;
            let ms = if ok { f64::from(ms) } else { 0.0 };
            let sum = s.sums.entry(kernel).or_default();
            sum.0 += ms;
            sum.1 += 1;
            if self.each {
                if s.each.len() == LAST {
                    s.each.pop_front();
                }
                s.each.push_back((kernel, groups, ms));
            }
            s.spare.extend([a, b].into_iter().filter(|e| !e.is_null()));
        }
        out
    }

    /// What was measured since the last time.
    pub(super) fn tell(&self) -> String {
        let mut s = self.state();
        let mut all: Vec<_> = s.sums.drain().collect();
        all.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let (busy, count) = (all.iter()).fold((0.0, 0), |t, a| (t.0 + a.1 .0, t.1 + a.1 .1));
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let span = s.first.zip(s.last).map_or(0.0, |(a, b)| ms(b - a));
        // Writing to a string does not fail.
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{busy:.1} ms in {count} launches, from the first of which to the last wait it was \
             {span:.1} ms; the processor waited {:.1} ms in {} waits",
            ms(s.waited),
            s.waits,
        );
        for (kernel, (sum, n)) in all {
            let name = s.names.get(&kernel).map_or("", String::as_str);
            let _ = writeln!(
                out,
                "{sum:9.2} ms {n:7} x {:8.2} us  {name}",
                sum * 1e3 / n as f64
            );
        }
        for (kernel, groups, ms) in std::mem::take(&mut s.each) {
            let name = s.names.get(&kernel).map_or("", String::as_str);
            let _ = writeln!(
                out,
                "then {:8.2} us for {groups:5} groups  {name}",
                ms * 1e3
            );
        }
        // From the end of the last fit to the start of this one's first call is
        // part of it.
        let now = Instant::now();
        if let Some((last, at)) = s.before.replace(("the start", now)) {
            s.between
                .entry([last, "the end"])
                .or_default()
                .add(now - at, 0);
        }
        let calls = s.calls.drain().map(|(what, p)| (what.to_string(), p));
        let mut parts: Vec<_> = calls.collect();
        let between = s.between.drain();
        parts.extend(between.map(|([a, b], p)| (format!("from {a} to {b}"), p)));
        parts.sort_by_key(|p| std::cmp::Reverse(p.1.took));
        for (what, p) in parts.iter().filter(|p| ms(p.1.took) >= 0.05) {
            let (took, n) = (ms(p.took), p.times);
            let _ = write!(
                out,
                "{took:9.2} ms {n:7} x {:8.2} us  processor: {what}",
                took * 1e3 / n as f64
            );
            let _ = match p.bytes {
                0 => writeln!(out),
                b => writeln!(out, ", {:.1} MB", b as f64 / 1e6),
            };
        }
        (s.waited, s.waits, s.first, s.last) = Default::default();
        out
    }
}
