//! Boosting one model across processes from shared sums, as XGBoost and
//! LightGBM train across machines.

use crate::error::Result;

/// Several processes, usually on different machines, that boost one model
/// together, each from its own share of the rows: every member sums its
/// rows' gradients into histograms, the group adds them up, and every
/// member grows the very same tree from the sums. The model is the one a
/// single process would boost from all the rows, up to the rounding of
/// sums added in another order, whatever the number of members.
///
/// ferrostat carries no network code: implement [`sum`](Self::sum) over
/// whatever links the members (MPI, sockets, a parameter server, threads).
pub trait Group: Sync {
    /// This member's place in the group, from 0.
    fn rank(&self) -> usize;
    /// How many members the group has.
    fn size(&self) -> usize;
    /// Replaces `v` with the element-wise sum of every member's `v`. Every
    /// member calls it the same number of times, in the same order, with
    /// the same length, and gets the same sums back. An error ends the
    /// fit with it; whatever carries the sums should then stop the other
    /// members too, so none waits forever.
    fn sum(&self, v: &mut [f64]) -> Result<()>;
}

/// Sums shared through an optional group: without one, every sum is this
/// process's own.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a>(pub Option<&'a dyn Group>);

impl Shared<'_> {
    pub fn on(self) -> bool {
        self.0.is_some()
    }

    /// Adds `v` up across the group.
    pub fn sum(self, v: &mut [f64]) -> Result<()> {
        match self.0 {
            Some(g) if !v.is_empty() => g.sum(v),
            _ => Ok(()),
        }
    }

    /// Replaces `v` with member 0's.
    pub fn broadcast(self, v: &mut [f64]) -> Result<()> {
        if let Some(g) = self.0 {
            if g.rank() != 0 {
                v.iter_mut().for_each(|x| *x = 0.0);
            }
            g.sum(v)?;
        }
        Ok(())
    }

    /// The largest of the members' `mine`.
    pub fn max(self, mine: usize) -> Result<usize> {
        let Some(g) = self.0 else { return Ok(mine) };
        let mut v = vec![0.0; g.size()];
        if let Some(s) = v.get_mut(g.rank()) {
            *s = mine as f64;
        }
        g.sum(&mut v)?;
        Ok(v.iter()
            .map(|x| x.round().max(0.0) as usize)
            .max()
            .unwrap_or(mine))
    }
}

impl std::fmt::Debug for Shared<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.on() {
            "Shared(group)"
        } else {
            "Shared(none)"
        })
    }
}
