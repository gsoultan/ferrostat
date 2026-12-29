//! Watching long fits: how far they are, and stopping them.
//!
//! [`with`] sets a [`Watcher`] for the fits of a closure. It is told how many
//! of a fit's steps are done, and asked whether to stop: then the fit returns
//! [`StatError::Stopped`]. Settings and results stay what they are without
//! one.
//!
//! ```
//! use ferrostat::linalg::Matrix;
//! use ferrostat::ml::RandomForestRegressor;
//! use ferrostat::random::Rng;
//! use ferrostat::watch::{self, Watcher};
//! use ferrostat::StatError;
//! use std::sync::atomic::{AtomicUsize, Ordering};
//! use std::sync::Arc;
//!
//! /// Stops after ten trees.
//! #[derive(Default)]
//! struct Ten(AtomicUsize);
//!
//! impl Watcher for Ten {
//!     fn progress(&self, done: usize, total: usize) {
//!         assert!(done <= total);
//!         self.0.store(done, Ordering::Relaxed);
//!     }
//!     fn stop(&self) -> bool {
//!         self.0.load(Ordering::Relaxed) >= 10
//!     }
//! }
//!
//! let x = Matrix::from_vec(100, 1, (0..100).map(f64::from).collect()).unwrap();
//! let y: Vec<f64> = (0..100).map(|i| f64::from(i % 7)).collect();
//! let ten = Arc::new(Ten::default());
//! let fit = || RandomForestRegressor::new(500).fit(&x, &y, &mut Rng::seed_from_u64(1));
//! assert_eq!(watch::with(ten.clone(), fit).unwrap_err(), StatError::Stopped);
//! assert!(ten.0.load(Ordering::Relaxed) < 100);
//! ```
//!
//! # What a step is
//!
//! | Fit | Steps |
//! |---|---|
//! | boosted trees | rounds |
//! | random forests, isolation forests, random survival forests | trees |
//! | networks for tables | epochs, of all networks together |
//! | networks for pictures | batches |
//! | support vector machines | their classifiers of two classes, or one |
//! | [`Als`](crate::recommend::Als), [`fitted_q`](crate::rl::fitted_q) | iterations |
//! | [`AutoMl`](crate::automl::AutoMl) | candidates, and one for the last fit |
//! | [`GlobalForecaster`](crate::forecast::GlobalForecaster) | those of its model |
//!
//! A fit that ends by itself before its last step, such as by early stopping,
//! says no more after it. Long steps ask in between whether to stop. Other
//! fits ignore the watcher. In a [`Group`](crate::ml::Group) a fit that one
//! member stops ends at all of them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::{Result, StatError};
use crate::ml::Shared;

/// Is told how far a fit is and asked whether to go on; see [`with`].
///
/// Any of the threads that fit may call it, though never two at once for
/// [`progress`](Self::progress), and the fit waits meanwhile: both should be
/// quick.
pub trait Watcher: Send + Sync {
    /// `done` of `total` steps are done, more each time.
    fn progress(&self, done: usize, total: usize) {
        let _ = (done, total);
    }

    /// Whether the fit should end now. Asked often.
    fn stop(&self) -> bool {
        false
    }
}

/// What watches the fits of this thread.
#[derive(Clone, Default)]
pub(crate) struct Here {
    watcher: Option<Arc<dyn Watcher>>,
    /// In a step of another fit, which tells the progress.
    within: bool,
}

thread_local! {
    static HERE: RefCell<Here> = const { RefCell::new(Here { watcher: None, within: false }) };
}

/// Sets this thread's, and what it was back when dropped.
struct Put(Here);

impl Put {
    fn new(here: Here) -> Self {
        Self(HERE.with(|h| h.replace(here)))
    }
}

impl Drop for Put {
    fn drop(&mut self) {
        let was = std::mem::take(&mut self.0);
        // During the thread's end there is nothing left to set.
        let _ = HERE.try_with(|h| h.replace(was));
    }
}

/// Calls `f`, whose fits on this thread `watcher` watches. Inside another
/// call the inner watcher takes the place of the outer.
pub fn with<R>(watcher: Arc<dyn Watcher>, f: impl FnOnce() -> R) -> R {
    let _put = Put::new(Here {
        watcher: Some(watcher),
        within: false,
    });
    f()
}

impl Here {
    /// What watches this thread's fits, to hand to other threads.
    pub fn now() -> Self {
        HERE.with(|h| h.borrow().clone())
    }

    /// Calls `f`, whose fits this watches.
    pub fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        if self.watcher.is_none() {
            return f();
        }
        let _put = Put::new(self.clone());
        f()
    }

    /// Fails when the watcher says to stop.
    #[inline]
    pub fn check(&self) -> Result<()> {
        match &self.watcher {
            Some(w) if w.stop() => Err(StatError::Stopped),
            _ => Ok(()),
        }
    }
}

/// The steps of one fit. While it lives, fits inside this one on the same
/// thread can be stopped but tell no progress of their own.
pub(crate) struct Steps {
    here: Here,
    total: usize,
    done: Mutex<usize>,
    stopped: AtomicBool,
    _put: Option<Put>,
}

impl Steps {
    pub fn new(total: usize) -> Self {
        let here = Here::now();
        let _put = here.watcher.is_some().then(|| {
            Put::new(Here {
                within: true,
                ..here.clone()
            })
        });
        Self {
            here,
            total,
            done: Mutex::new(0),
            stopped: AtomicBool::new(false),
            _put,
        }
    }

    /// What watches fits inside this one on other threads.
    pub fn inside(&self) -> Here {
        Here {
            within: true,
            ..self.here.clone()
        }
    }

    /// Fails when the fit should end, from the first time on that the watcher
    /// said so.
    #[inline]
    pub fn check(&self) -> Result<()> {
        let Some(w) = &self.here.watcher else {
            return Ok(());
        };
        if self.stopped.load(Ordering::Relaxed) || w.stop() {
            self.stopped.store(true, Ordering::Relaxed);
            return Err(StatError::Stopped);
        }
        Ok(())
    }

    /// `many` more steps are done. Fails as [`check`](Self::check) does.
    pub fn add(&self, many: usize) -> Result<()> {
        self.set(|done| done.saturating_add(many));
        self.check()
    }

    /// The first `done` steps are done, if no more were before. Fails as
    /// [`check`](Self::check) does.
    pub fn reach(&self, done: usize) -> Result<()> {
        self.tell(done);
        self.check()
    }

    /// The first `done` steps are done, if no more were before.
    pub fn tell(&self, done: usize) {
        self.set(|_| done);
    }

    fn set(&self, to: impl FnOnce(usize) -> usize) {
        let Some(w) = &self.here.watcher else { return };
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        let to = to(*done).min(self.total);
        if to > *done {
            *done = to;
            if !self.here.within {
                w.progress(to, self.total);
            }
        }
    }

    /// [`check`](Self::check) for all members of a group: all of them fail
    /// when one does.
    pub fn agree(&self, shared: Shared<'_>) -> Result<()> {
        let mine = self.check();
        if shared.on() && shared.max(usize::from(mine.is_err()))? > 0 {
            return Err(StatError::Stopped);
        }
        mine
    }
}
