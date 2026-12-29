//! Where a device's time goes, for finding out what to make faster.
//!
//! A device writes the time to an event when everything queued before it is
//! done. With a clock every launch has one before and one after it, so what is
//! between them is what the kernel took, without the time that the device had
//! nothing to do.
//!
//! `unsafe` is used to call the driver.
#![allow(unsafe_code)]

use std::collections::HashMap;
use std::fmt::Write;
use std::ptr::null_mut;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::{Events, Handle};

/// Launches whose times are not read yet, at most.
pub(super) const MOST: usize = 1 << 13;

#[derive(Default)]
struct State {
    /// What each kernel is, by its handle.
    names: HashMap<u64, String>,
    /// Launches whose times are not read yet: which kernel, and the events.
    open: Vec<(u64, [Handle; 2])>,
    spare: Vec<Handle>,
    /// Milliseconds and launches by kernel.
    sums: HashMap<u64, (f64, usize)>,
    /// What the processor spent launching, waiting and compiling.
    launched: Duration,
    waited: Duration,
    compiled: Duration,
    waits: usize,
    /// When the first launch was, and the last wait.
    first: Option<Instant>,
    last: Option<Instant>,
}

pub(super) struct Clock {
    events: Events,
    stream: Handle,
    state: Mutex<State>,
}

// SAFETY: events and streams may be used from any thread, and the state is behind
// a lock.
unsafe impl Send for Clock {}
// SAFETY: as above.
unsafe impl Sync for Clock {}

impl Clock {
    pub(super) fn new(events: Events, stream: Handle) -> Self {
        Self {
            events,
            stream,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes what a kernel is, by the first words of its body, and how long it
    /// took to compile.
    pub(super) fn made(&self, kernel: u64, src: &str, took: Duration) {
        let body = src.rfind("bid = blockIdx.x;\n");
        let body = body.map_or(src, |at| &src[at + 18..]);
        let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut s = self.state();
        s.names.insert(kernel, body.chars().take(100).collect());
        s.compiled += took;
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

    /// Runs `launch`, which launches that kernel, or the library's product of
    /// that `name`. The kernels of products have odd numbers of their own.
    pub(super) fn launch<T>(
        &self,
        kernel: u64,
        name: impl FnOnce() -> String,
        launch: impl FnOnce() -> T,
    ) -> T {
        let mut s = self.state();
        s.first.get_or_insert_with(Instant::now);
        s.names.entry(kernel).or_insert_with(name);
        let a = self.mark(&mut s);
        let start = Instant::now();
        let out = launch();
        s.launched += start.elapsed();
        let b = self.mark(&mut s);
        s.open.push((kernel, [a, b]));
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
        for (kernel, [a, b]) in std::mem::take(&mut s.open) {
            let mut ms = 0.0;
            // SAFETY: `ms` lives through the call, and both events were recorded.
            let ok = !a.is_null()
                && !b.is_null()
                && unsafe { (self.events.elapsed)(&raw mut ms, a, b) } == 0;
            let sum = s.sums.entry(kernel).or_default();
            sum.0 += if ok { f64::from(ms) } else { 0.0 };
            sum.1 += 1;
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
             {span:.1} ms; the processor launched {:.1} ms, waited {:.1} ms in {} waits, compiled \
             {:.1} ms",
            ms(s.launched),
            ms(s.waited),
            s.waits,
            ms(s.compiled),
        );
        for (kernel, (sum, n)) in all {
            let name = s.names.get(&kernel).map_or("", String::as_str);
            let _ = writeln!(
                out,
                "{sum:9.2} ms {n:7} x {:8.2} us  {name}",
                sum * 1e3 / n as f64
            );
        }
        (s.launched, s.waited, s.compiled) = Default::default();
        (s.waits, s.first, s.last) = (0, None, None);
        out
    }
}
