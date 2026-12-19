//! Reinforcement learning (mimir's `rl`, after Stable Baselines3): agents
//! that learn which actions earn the most over time by acting in an
//! environment, and offline learning and evaluation from a log of what
//! was done.
//!
//! - [`Ppo`]: proximal policy optimization with generalized advantage
//!   estimation, the strong default for discrete actions.
//! - [`Dqn`]: deep Q-learning with a replay buffer, double-Q targets and a
//!   target network; learns more from each step, for slow environments.
//! - [`fitted_q`] and [`Q::estimate`]: fitted Q-iteration with boosted
//!   trees from a [`Log`], and weighted doubly robust off-policy
//!   evaluation of the result on held-out episodes.
//!
//! ```
//! use ferrostat::rl::{evaluate, train_ppo, CartPole, PpoConfig};
//!
//! let cfg = PpoConfig { steps: 4096, ..PpoConfig::default() };
//! let mut agent = train_ppo(|_| CartPole::new(), &cfg, &mut |_, _| {}).unwrap();
//! let score = evaluate(&mut agent, &mut CartPole::new(), 3, 1).unwrap();
//! assert!(score > 0.0);
//! ```

mod dqn;
mod offline;
mod ppo;

pub use dqn::{train_dqn, Dqn, DqnConfig};
pub use offline::{fitted_q, record, Episode, Estimate, Log, OfflineConfig, Q};
pub use ppo::{train_ppo, Ppo, PpoConfig};

use crate::error::{Result, StatError};
use crate::nn::{Activation, Linear, Module};
use crate::random::Rng;
use crate::tensor::{Tape, Var};

/// What an environment returns for an action.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Step {
    /// The reward.
    pub reward: f64,
    /// The episode ended in a terminal state (nothing follows).
    pub done: bool,
    /// The episode was cut off (by a step limit) in a state that had a
    /// future.
    pub truncated: bool,
}

/// An environment of discrete actions. Observations are written into the
/// caller's buffer, so stepping allocates nothing.
pub trait Env {
    /// Numbers in each observation.
    fn observation(&self) -> usize;
    /// Actions, numbered from 0 (at least 2).
    fn actions(&self) -> usize;
    /// Starts an episode, seeded, writing its first observation to `obs`.
    fn reset(&mut self, seed: u64, obs: &mut [f32]);
    /// Takes `action`, writing the next observation to `obs`.
    fn step(&mut self, action: usize, obs: &mut [f32]) -> Step;
}

/// Picks an action for an observation.
pub trait Policy {
    /// The action for `obs`.
    fn act(&mut self, obs: &[f32]) -> usize;
}

fn check_env<E: Env + ?Sized>(env: &E) -> Result<()> {
    if env.observation() == 0 || env.actions() < 2 {
        return Err(StatError::InvalidParameter(
            "an environment needs observations and at least 2 actions",
        ));
    }
    Ok(())
}

/// The mean total reward of `episodes` episodes of `env` under `policy`,
/// seeded from `seed`. Episodes that never end are cut at 10⁶ steps.
pub fn evaluate<P: Policy + ?Sized, E: Env + ?Sized>(
    policy: &mut P,
    env: &mut E,
    episodes: usize,
    seed: u64,
) -> Result<f64> {
    check_env(env)?;
    if episodes == 0 {
        return Err(StatError::EmptyInput);
    }
    let mut obs = vec![0.0; env.observation()];
    let mut total = 0.0;
    for e in 0..episodes {
        env.reset(seed.wrapping_add(e as u64), &mut obs);
        for _ in 0..1_000_000 {
            let a = policy.act(&obs).min(env.actions() - 1);
            let s = env.step(a, &mut obs);
            total += s.reward;
            if s.done || s.truncated {
                break;
            }
        }
    }
    Ok(total / episodes as f64)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Linear layers through `hidden`, each followed by `act`.
#[derive(Debug, Clone)]
pub(crate) struct Mlp {
    layers: Vec<Linear>,
    act: Activation,
}

impl Mlp {
    pub(crate) fn new(
        tape: &mut Tape<f32>,
        inp: usize,
        out: usize,
        hidden: &[usize],
        act: Activation,
        rng: &mut Rng,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(hidden.len() + 1);
        let mut i = inp;
        for &h in hidden.iter().chain(&[out]) {
            layers.push(Linear::new(tape, i, h, rng)?);
            i = h;
        }
        Ok(Self { layers, act })
    }

    pub(crate) fn forward(&mut self, tape: &mut Tape<f32>, x: Var) -> Result<Var> {
        let mut z = x;
        let last = self.layers.len().saturating_sub(1);
        for (i, l) in self.layers.iter_mut().enumerate() {
            z = l.forward(tape, z)?;
            if i < last {
                z = self.act.forward(tape, z)?;
            }
        }
        Ok(z)
    }

    pub(crate) fn params(&self) -> Vec<Var> {
        self.layers
            .iter()
            .flat_map(<Linear as Module<f32>>::params)
            .collect()
    }

    /// Runs the network on `n` rows of `obs` and copies the outputs to
    /// `out`.
    pub(crate) fn rows(
        &mut self,
        tape: &mut Tape<f32>,
        obs: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        tape.reset();
        let f = obs.len() / n.max(1);
        let x = tape.input_slice(&[n, f], obs)?;
        let z = self.forward(tape, x)?;
        let v = tape.value(z)?.data();
        if v.len() != out.len() {
            return Err(StatError::DimensionMismatch {
                expected: v.len(),
                found: out.len(),
            });
        }
        out.copy_from_slice(v);
        Ok(())
    }
}

/// The classic pole on a cart (Barto, Sutton and Anderson; Gymnasium's
/// `CartPole-v1`): push the cart left or right to keep the pole upright.
/// The observation is the cart's position and speed and the pole's angle
/// and spin; each step the pole stays up earns 1; an episode ends when it
/// falls past 12°, the cart leaves the track, or after `max_steps`.
#[derive(Debug, Clone, PartialEq)]
pub struct CartPole {
    /// Steps an episode (500).
    pub max_steps: usize,
    s: [f64; 4],
    steps: usize,
}

impl Default for CartPole {
    fn default() -> Self {
        Self::new()
    }
}

impl CartPole {
    /// Episodes of 500 steps.
    pub fn new() -> Self {
        Self {
            max_steps: 500,
            s: [0.0; 4],
            steps: 0,
        }
    }

    fn write(&self, obs: &mut [f32]) {
        for (o, &v) in obs.iter_mut().zip(&self.s) {
            *o = v as f32;
        }
    }
}

impl Env for CartPole {
    fn observation(&self) -> usize {
        4
    }

    fn actions(&self) -> usize {
        2
    }

    fn reset(&mut self, seed: u64, obs: &mut [f32]) {
        let mut r = Rng::seed_from_u64(seed ^ 0x6361_7274_706f_6c65);
        for v in &mut self.s {
            *v = r.next_f64() * 0.1 - 0.05;
        }
        self.steps = 0;
        self.write(obs);
    }

    fn step(&mut self, action: usize, obs: &mut [f32]) -> Step {
        const G: f64 = 9.8;
        const MC: f64 = 1.0;
        const MP: f64 = 0.1;
        const L: f64 = 0.5;
        const FORCE: f64 = 10.0;
        const TAU: f64 = 0.02;
        const TOTAL: f64 = MC + MP;
        const PML: f64 = MP * L;
        let [x, v, th, w] = self.s;
        let f = if action == 0 { -FORCE } else { FORCE };
        let (sin, cos) = th.sin_cos();
        let temp = (f + PML * w * w * sin) / TOTAL;
        let th_acc = (G * sin - cos * temp) / (L * (4.0 / 3.0 - MP * cos * cos / TOTAL));
        let x_acc = temp - PML * th_acc * cos / TOTAL;
        self.s = [x + TAU * v, v + TAU * x_acc, th + TAU * w, w + TAU * th_acc];
        self.steps += 1;
        let limit = 12.0 * 2.0 * std::f64::consts::PI / 360.0;
        let done = self.s[0].abs() > 2.4 || self.s[2].abs() > limit;
        self.write(obs);
        Step {
            reward: 1.0,
            done,
            truncated: !done && self.steps >= self.max_steps.max(1),
        }
    }
}

/// A corridor of `n` cells: the agent starts in the second and steps left
/// or right. The first cell pays 0.01 and ends the episode; the last pays
/// one. A greedy agent settles for the near reward, while one that
/// explores walks to the far one. The observation is the cell, one-hot.
#[derive(Debug, Clone, PartialEq)]
pub struct Chain {
    /// Cells (at least 3).
    pub n: usize,
    /// Steps an episode (4·n).
    pub max_steps: usize,
    at: usize,
    steps: usize,
}

impl Chain {
    /// A corridor of `n` cells (at least 3).
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(3),
            max_steps: 4 * n.max(3),
            at: 1,
            steps: 0,
        }
    }

    fn write(&self, obs: &mut [f32]) {
        obs.fill(0.0);
        if let Some(o) = obs.get_mut(self.at) {
            *o = 1.0;
        }
    }
}

impl Env for Chain {
    fn observation(&self) -> usize {
        self.n
    }

    fn actions(&self) -> usize {
        2
    }

    fn reset(&mut self, _seed: u64, obs: &mut [f32]) {
        self.at = 1;
        self.steps = 0;
        self.write(obs);
    }

    fn step(&mut self, action: usize, obs: &mut [f32]) -> Step {
        if action == 0 {
            self.at = self.at.saturating_sub(1);
        } else {
            self.at = (self.at + 1).min(self.n - 1);
        }
        self.steps += 1;
        self.write(obs);
        if self.at == 0 {
            return Step {
                reward: 0.01,
                done: true,
                truncated: false,
            };
        }
        if self.at == self.n - 1 {
            return Step {
                reward: 1.0,
                done: true,
                truncated: false,
            };
        }
        Step {
            reward: 0.0,
            done: false,
            truncated: self.steps >= self.max_steps.max(1),
        }
    }
}
