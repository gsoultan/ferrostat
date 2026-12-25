use super::{backward, Loss, States};
use crate::data::Batch;
use crate::error::{Result, StatError};
use crate::nn::Module;
use crate::tensor::Tape;

/// A network like the one that is trained, on a tape of its own, for
/// [`Trainer::replicas`](super::Trainer::replicas). It must have the same
/// layers; its parameters are replaced.
pub struct Replica {
    tape: Tape<f32>,
    net: Box<dyn Module<f32> + Send>,
    /// Of the last step.
    loss: Result<f64>,
}

impl std::fmt::Debug for Replica {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Replica")
            .field("params", &self.tape.n_params())
            .finish_non_exhaustive()
    }
}

impl Replica {
    /// `net`, whose parameters are on `tape`.
    pub fn new(tape: Tape<f32>, net: impl Module<f32> + Send + 'static) -> Self {
        Self {
            tape,
            net: Box::new(net),
            loss: Ok(0.0),
        }
    }

    /// Whether it is like the network with these parameters and states.
    pub(super) fn check(&mut self, like: &Tape<f32>, states: &States) -> Result<()> {
        let mut own = States::default();
        own.take(&mut *self.net);
        let mut same = own.norms == states.norms
            && own.rngs.len() == states.rngs.len()
            && like.n_params() == self.tape.n_params();
        for p in like.params() {
            same = same && self.tape.value(p)?.shape() == like.value(p)?.shape();
        }
        if !same {
            return Err(StatError::InvalidParameter(
                "a replica is not like the network that is trained",
            ));
        }
        for p in like.params() {
            self.tape.set_trainable(p, like.is_trainable(p))?;
        }
        self.net.set_training(true);
        Ok(())
    }

    /// Takes the parameters and states of the network.
    fn follow(&mut self, tape: &Tape<f32>, states: &States, jumps: usize) -> Result<()> {
        self.tape.reset();
        self.tape.clear_grads();
        for p in tape.params() {
            self.tape
                .param_mut(p)?
                .0
                .copy_from_slice(tape.value(p)?.data());
        }
        states.put(&mut *self.net, jumps);
        Ok(())
    }
}

/// Calls `f` for every replica, at the same time.
fn each(replicas: &mut [Replica], first: usize, f: &(impl Fn(usize, &mut Replica) + Sync)) {
    match replicas {
        [] => {}
        [r] => f(first, r),
        _ => {
            let half = replicas.len() / 2;
            let (a, b) = replicas.split_at_mut(half);
            looma::join(|| each(a, first, f), || each(b, first + half, f));
        }
    }
}

/// Runs a network on share `i` of `of` of a batch.
fn share(
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    loss: &Loss<'_>,
    batch: &Batch<'_>,
    (i, of): (usize, usize),
    scale: f64,
) -> Result<f64> {
    let n = batch.len();
    let part = batch.rows(n * i / of..n * (i + 1) / of)?;
    if part.is_empty() {
        return Ok(0.0);
    }
    let share = part.len() as f32 / n as f32;
    let v = backward(net, tape, loss, &part, share * scale as f32)?;
    Ok(f64::from(v * share))
}

/// Adds the gradients of a batch, shared between the network and its
/// replicas, to those of the network. Returns the loss.
pub(super) fn shared<M: Module<f32> + Send + ?Sized>(
    net: &mut M,
    tape: &mut Tape<f32>,
    replicas: &mut [Replica],
    loss: &Loss<'_>,
    batch: &Batch<'_>,
    scale: f64,
    states: &States,
) -> Result<f64> {
    let of = replicas.len() + 1;
    let main = &*tape;
    each(replicas, 1, &|i, r| {
        r.loss = r.follow(main, states, i).map(|()| 0.0);
    });
    let (own, ()) = looma::join(
        || share(net, tape, loss, batch, (0, of), scale),
        || {
            each(replicas, 1, &|i, r| {
                if r.loss.is_ok() {
                    r.loss = share(&mut *r.net, &mut r.tape, loss, batch, (i, of), scale);
                }
            });
        },
    );
    let mut sum = own?;
    for r in &*replicas {
        sum += r.loss?;
    }
    // In order, so that the result does not depend on the threads.
    for r in &*replicas {
        for p in r.tape.params() {
            if let Some(g) = r.tape.grad(p) {
                tape.add_grad(p, g)?;
            }
        }
    }
    Ok(sum)
}
