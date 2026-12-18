//! Deep Q-learning (Mnih et al. 2015) with double-Q targets (van Hasselt
//! et al. 2016).

use super::{argmax, check_env, Env, Mlp, Policy};
use crate::error::{Result, StatError};
use crate::nn::optim::Optimizer;
use crate::nn::{loss, Activation};
use crate::random::Rng;
use crate::tensor::Tape;

/// [`train_dqn`]'s settings (mimir's defaults).
#[derive(Debug, Clone, PartialEq)]
pub struct DqnConfig {
    /// Environment steps (50 000).
    pub steps: usize,
    /// Transitions remembered (50 000).
    pub buffer: usize,
    /// Transitions a learning step reads (64).
    pub batch: usize,
    /// Steps of acting at random before learning (1 000).
    pub start_after: usize,
    /// Environment steps between learning steps (1).
    pub train_every: usize,
    /// Learning steps between copies to the target network (500).
    pub target_every: usize,
    /// Adam's learning rate (1e-3).
    pub lr: f64,
    /// The discount (0.99).
    pub gamma: f64,
    /// The chance of a random action falls from `eps_start` (1) to
    /// `eps_end` (0.05) over the first `explore` (0.3) share of steps.
    pub eps_start: f64,
    /// See `eps_start`.
    pub eps_end: f64,
    /// See `eps_start`.
    pub explore: f64,
    /// The gradients' largest norm (10).
    pub max_norm: f64,
    /// Hidden layers (64, 64).
    pub hidden: Vec<usize>,
    /// The seed.
    pub seed: u64,
}

impl Default for DqnConfig {
    fn default() -> Self {
        Self {
            steps: 50_000,
            buffer: 50_000,
            batch: 64,
            start_after: 1000,
            train_every: 1,
            target_every: 500,
            lr: 1e-3,
            gamma: 0.99,
            eps_start: 1.0,
            eps_end: 0.05,
            explore: 0.3,
            max_norm: 10.0,
            hidden: vec![64, 64],
            seed: 0,
        }
    }
}

impl DqnConfig {
    fn check(&self) -> Result<()> {
        let pos = |v: f64| v > 0.0 && v.is_finite();
        if self.steps == 0
            || self.buffer == 0
            || self.batch == 0
            || self.train_every == 0
            || self.target_every == 0
            || !pos(self.lr)
            || !(0.0..=1.0).contains(&self.gamma)
            || !(0.0..=1.0).contains(&self.eps_start)
            || !(0.0..=1.0).contains(&self.eps_end)
            || !(0.0..=1.0).contains(&self.explore)
            || !pos(self.max_norm)
            || self.hidden.contains(&0)
        {
            return Err(StatError::InvalidParameter("invalid DQN configuration"));
        }
        Ok(())
    }
}

/// A deep Q-learning agent: a network that values each action of an
/// observation, acting on the highest.
#[derive(Debug, Clone)]
pub struct Dqn {
    tape: Tape<f32>,
    net: Mlp,
    obs: usize,
    actions: usize,
    out: Vec<f32>,
}

impl Dqn {
    /// The value of each action of `obs` into `out`.
    pub fn values_into(&mut self, obs: &[f32], out: &mut [f32]) -> Result<()> {
        if obs.len() != self.obs {
            return Err(StatError::DimensionMismatch {
                expected: self.obs,
                found: obs.len(),
            });
        }
        self.net.rows(&mut self.tape, obs, 1, out)
    }

    /// Numbers in an observation.
    pub fn observation(&self) -> usize {
        self.obs
    }

    /// Actions.
    pub fn actions(&self) -> usize {
        self.actions
    }
}

impl Policy for Dqn {
    fn act(&mut self, obs: &[f32]) -> usize {
        let mut out = std::mem::take(&mut self.out);
        out.resize(self.actions, 0.0);
        let a = match self.values_into(obs, &mut out) {
            Ok(()) => argmax(&out),
            Err(_) => 0,
        };
        self.out = out;
        a
    }
}

/// The replay buffer and a batch drawn from it.
struct Replay {
    obs: Vec<f32>,
    next: Vec<f32>,
    act: Vec<usize>,
    rew: Vec<f32>,
    end: Vec<bool>,
    filled: usize,
    at: usize,
    // A batch.
    b_obs: Vec<f32>,
    b_next: Vec<f32>,
    b_mask: Vec<f32>,
    b_y: Vec<f32>,
    b_end: Vec<bool>,
    pick: Vec<f32>,
    value: Vec<f32>,
}

/// Trains a DQN agent on `env`; `progress` is told the steps so far and
/// each episode's total reward as it ends. Allocates nothing per step
/// once its buffers are set up.
pub fn train_dqn<E: Env + ?Sized>(
    env: &mut E,
    c: &DqnConfig,
    progress: &mut dyn FnMut(usize, f64),
) -> Result<Dqn> {
    check_env(env)?;
    c.check()?;
    let (f, k) = (env.observation(), env.actions());
    let mut rng = Rng::seed_from_u64(c.seed ^ 0x0064_716e);
    let mut tape = Tape::<f32>::new();
    let mut net = Mlp::new(&mut tape, f, k, &c.hidden, Activation::Relu, &mut rng)?;
    let mut target = Mlp::new(&mut tape, f, k, &c.hidden, Activation::Relu, &mut rng)?;
    let (online_p, target_p) = (net.params(), target.params());
    for &p in &target_p {
        tape.set_trainable(p, false)?;
    }
    let mut tmp = Vec::new();
    let mut sync = |tape: &mut Tape<f32>| -> Result<()> {
        for (&a, &b) in online_p.iter().zip(&target_p) {
            tmp.clear();
            tmp.extend_from_slice(tape.value(a)?.data());
            tape.param_mut(b)?.0.copy_from_slice(&tmp);
        }
        Ok(())
    };
    sync(&mut tape)?;
    let mut opt = Optimizer::adam(c.lr).clip_grad_norm(c.max_norm);
    let size = c.buffer.min(c.steps);
    let b = c.batch;
    let mut r = Replay {
        obs: vec![0.0; size * f],
        next: vec![0.0; size * f],
        act: vec![0; size],
        rew: vec![0.0; size],
        end: vec![false; size],
        filled: 0,
        at: 0,
        b_obs: vec![0.0; b * f],
        b_next: vec![0.0; b * f],
        b_mask: vec![0.0; b * k],
        b_y: vec![0.0; b],
        b_end: vec![false; b],
        pick: vec![0.0; b * k],
        value: vec![0.0; b * k],
    };
    let mut obs = vec![0.0; f];
    let mut next = vec![0.0; f];
    let mut vals = vec![0.0; k];
    env.reset(c.seed, &mut obs);
    let (mut episode, mut episodes, mut learned) = (0.0, 1u64, 0usize);
    let span = c.explore * c.steps as f64;
    for step in 0..c.steps {
        let eps = if (step as f64) < span {
            c.eps_start + (c.eps_end - c.eps_start) * step as f64 / span
        } else {
            c.eps_end
        };
        let a = if step < c.start_after || rng.next_f64() < eps {
            (rng.next_u64() % k as u64) as usize
        } else {
            net.rows(&mut tape, &obs, 1, &mut vals)?;
            argmax(&vals)
        };
        let st = env.step(a, &mut next);
        let at = r.at;
        r.obs[at * f..(at + 1) * f].copy_from_slice(&obs);
        r.next[at * f..(at + 1) * f].copy_from_slice(&next);
        r.act[at] = a.min(k - 1);
        r.rew[at] = st.reward as f32;
        // A truncated episode had a future: its next value still counts.
        r.end[at] = st.done;
        r.at = (at + 1) % size;
        r.filled = (r.filled + 1).min(size);
        episode += st.reward;
        std::mem::swap(&mut obs, &mut next);
        if st.done || st.truncated {
            progress(step + 1, episode);
            episode = 0.0;
            env.reset(c.seed.wrapping_add(episodes), &mut obs);
            episodes += 1;
        }
        if step < c.start_after || !step.is_multiple_of(c.train_every) || r.filled < b {
            continue;
        }
        learn(
            &mut tape,
            &mut net,
            &mut target,
            &mut opt,
            &mut r,
            &mut rng,
            c,
            f,
            k,
        )?;
        learned += 1;
        if learned.is_multiple_of(c.target_every) {
            sync(&mut tape)?;
        }
    }
    Ok(Dqn {
        tape,
        net,
        obs: f,
        actions: k,
        out: vec![0.0; k],
    })
}

/// One learning step on a batch drawn from the buffer.
#[allow(clippy::too_many_arguments)]
fn learn(
    tape: &mut Tape<f32>,
    net: &mut Mlp,
    target: &mut Mlp,
    opt: &mut Optimizer<f32>,
    r: &mut Replay,
    rng: &mut Rng,
    c: &DqnConfig,
    f: usize,
    k: usize,
) -> Result<()> {
    let b = c.batch;
    r.b_mask.fill(0.0);
    for j in 0..b {
        let i = (rng.next_u64() % r.filled as u64) as usize;
        r.b_obs[j * f..(j + 1) * f].copy_from_slice(&r.obs[i * f..(i + 1) * f]);
        r.b_next[j * f..(j + 1) * f].copy_from_slice(&r.next[i * f..(i + 1) * f]);
        r.b_mask[j * k + r.act[i]] = 1.0;
        r.b_y[j] = r.rew[i];
        r.b_end[j] = r.end[i];
    }
    // Double Q: the online network picks the next action, the target
    // network values it.
    net.rows(tape, &r.b_next, b, &mut r.pick)?;
    target.rows(tape, &r.b_next, b, &mut r.value)?;
    let gamma = c.gamma as f32;
    for j in 0..b {
        if !r.b_end[j] {
            let row = j * k;
            let best = argmax(&r.pick[row..row + k]);
            r.b_y[j] += gamma * r.value[row + best];
        }
    }
    tape.reset();
    let x = tape.input_slice(&[b, f], &r.b_obs)?;
    let q = net.forward(tape, x)?;
    let m = tape.input_slice(&[b, k], &r.b_mask)?;
    let chosen = tape.mul(q, m)?;
    let chosen = tape.sum(chosen, 1, false)?;
    let y = tape.input_slice(&[b], &r.b_y)?;
    let l = loss::huber(tape, chosen, y, 1.0)?;
    tape.zero_grad();
    tape.backward(l)?;
    opt.step(tape)?;
    Ok(())
}
