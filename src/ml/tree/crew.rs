//! Steps that the cores take together, one after another.
//!
//! Growing a small tree is some dozen steps of a few microseconds each. To hand each
//! of them to the cores anew takes about as long as the step, and ten times that once a
//! core has gone to sleep. Here the cores are called once: one of them leads, and the
//! others take tasks of whatever step it is at, and look out for the next in between.
//!
//! A core begins each step with the same tasks as the last, and takes others' once its
//! own are done. So what a task wrote is mostly in the cache of the core that reads it.

use crate::error::{Result, StatError};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// Looks for a next step before a core lets others have its turn.
const PATIENCE: u32 = 2048;

/// Looks after which a core takes others' tasks.
const LATE: u32 = 256;

/// The step that ends it all.
const OVER: u8 = u8::MAX;

/// The most cores with tasks of their own.
const CORES: usize = 64;

/// Takes the lock of `m`. What a core that failed left behind is never read: its
/// failure ends the steps.
pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `lead` with a function that takes a step: `step(what, count)` has the cores run
/// `task(what, i, core)` for each `i` below `count`, and returns when all are done. At
/// most 2²⁴ tasks are a step, and `what` is below 255.
///
/// The cores are those of a parallel call, or only this one if it is to be `alone`.
pub(super) fn crew<R: Send>(
    alone: bool,
    task: impl Fn(u8, usize, usize) + Sync,
    lead: impl FnOnce(&dyn Fn(u8, usize)) -> R + Send,
) -> Result<R> {
    if alone || looma::current_num_threads() <= 1 {
        return Ok(lead(&|what, count| {
            (0..count).for_each(|i| task(what, i, 0));
        }));
    }
    let steps = Steps {
        tickets: [const { Ticket(AtomicU64::new(0)) }; CORES],
        cores: looma::current_num_threads().min(CORES),
        done: AtomicUsize::new(0),
    };
    let (lead, out) = (Mutex::new(Some(lead)), Mutex::new(None));
    looma::broadcast(|at| {
        if at.index() > 0 {
            steps.help(at.index(), &task);
            return;
        }
        let Some(lead) = lock(&lead).take() else {
            return;
        };
        let end = End(&steps);
        let answer = lead(&|what, count| steps.take(what, count, &task));
        drop(end);
        *lock(&out) = Some(answer);
    });
    let out = out.into_inner().unwrap_or_else(PoisonError::into_inner);
    out.ok_or(StatError::InvalidParameter("a parallel step failed"))
}

/// The step that the cores are at.
struct Steps {
    tickets: [Ticket; CORES],
    cores: usize,
    done: AtomicUsize,
}

/// A core's own tasks of the step: what this is, in 8 bits, how many tasks there are, in
/// 24, and the next one, in 32. They are one number, so that whoever comes late takes a
/// task of the step that is on. Each ticket has the caches' lines for itself.
#[repr(align(128))]
struct Ticket(AtomicU64);

/// Ends the steps when it goes, whatever the reason.
struct End<'a>(&'a Steps);

impl Drop for End<'_> {
    fn drop(&mut self) {
        for ticket in &self.0.tickets {
            ticket.0.store(u64::from(OVER) << 56, Ordering::Release);
        }
    }
}

/// Counts a task as done when it goes, even if it failed: nobody waits for ever.
struct Done<'a>(&'a AtomicUsize);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

impl Steps {
    /// Has the cores take a step, this one too.
    fn take(&self, what: u8, count: usize, task: &impl Fn(u8, usize, usize)) {
        let count = count.min((1 << 24) - 1);
        self.done.store(0, Ordering::Relaxed);
        for (q, ticket) in self.tickets[..self.cores].iter().enumerate() {
            // Every so manieth task.
            let own = (count + self.cores - 1 - q) / self.cores;
            let new = u64::from(what) << 56 | (own as u64) << 32;
            ticket.0.store(new, Ordering::Release);
        }
        let mut looks = 0;
        while self.done.load(Ordering::Acquire) < count {
            if self.work(0, looks, task) {
                looks = 0;
            } else {
                wait(&mut looks);
            }
        }
    }

    /// Takes tasks until the steps end.
    fn help(&self, core: usize, task: &impl Fn(u8, usize, usize)) {
        let own = &self.tickets[core % self.cores].0;
        let mut looks = 0;
        loop {
            if self.work(core, looks, task) {
                looks = 0;
            } else if (own.load(Ordering::Acquire) >> 56) as u8 == OVER {
                return;
            } else {
                wait(&mut looks);
            }
        }
    }

    /// Does a task if there is one: one of its own, or of another core that seems to be
    /// kept from them. To pass what a task reads between cores mostly takes longer than
    /// to wait for the one that has it.
    fn work(&self, core: usize, looks: u32, task: &impl Fn(u8, usize, usize)) -> bool {
        let next = |ticket: u64| {
            let (count, next) = (ticket >> 32 & 0xff_ffff, ticket & 0xffff_ffff);
            (next < count).then_some(((ticket >> 56) as u8, next as usize))
        };
        let others = match looks >= LATE && looks % 8 == 0 {
            true => self.cores,
            false => 1,
        };
        for q in (core..core + others).map(|q| q % self.cores) {
            let ticket = &self.tickets[q].0;
            if next(ticket.load(Ordering::Acquire)).is_none() {
                continue;
            }
            if let Some((what, i)) = next(ticket.fetch_add(1, Ordering::AcqRel)) {
                let _done = Done(&self.done);
                task(what, q + i * self.cores, core);
                return true;
            }
        }
        false
    }
}

/// Waits a moment: first awake, and after many `looks` letting others run.
fn wait(looks: &mut u32) {
    *looks += 1;
    if *looks < PATIENCE {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps that add up what the last one wrote.
    fn sums(alone: bool) -> u64 {
        let cells: Vec<AtomicU64> = (0..100).map(AtomicU64::new).collect();
        let all = AtomicU64::new(0);
        let task = |what: u8, i: usize, _: usize| match what {
            0 => {
                let sum = all.load(Ordering::Relaxed);
                cells[i].fetch_add(sum + i as u64, Ordering::Relaxed);
            }
            _ => {
                let cells = &cells[10 * i..10 * i + 10];
                let sum: u64 = cells.iter().map(|c| c.load(Ordering::Relaxed)).sum();
                all.fetch_add(sum % 1000, Ordering::Relaxed);
            }
        };
        crew(alone, task, |step| {
            for _ in 0..300 {
                step(0, 100);
                step(1, 10);
                step(1, 0);
            }
            all.load(Ordering::Relaxed)
        })
        .unwrap()
    }

    #[test]
    fn every_step_sees_the_last() {
        let want = sums(true);
        for threads in [1, 2, 4, 9] {
            let pool = looma::ThreadPool::builder().num_threads(threads).build();
            let got = pool.unwrap().install(|| sums(false));
            assert_eq!(got, want, "{threads} threads");
        }
    }

    #[test]
    fn a_failed_task_ends_the_steps() {
        for (what, core) in [("any", None), ("lead", Some(()))] {
            let failed = std::panic::catch_unwind(|| {
                let task = |_: u8, i: usize, _: usize| assert!(i != 7 || core.is_some());
                crew(false, task, |step| {
                    step(0, 50);
                    assert!(core.is_none(), "the lead");
                    step(0, 5);
                })
            });
            assert!(failed.is_err(), "{what}");
        }
    }
}
