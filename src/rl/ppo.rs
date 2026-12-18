//! Proximal policy optimization (Schulman et al. 2017) with generalized
//! advantage estimation (Schulman et al. 2016), as Stable Baselines3.

use super::{argmax, check_env, Env, Mlp, Policy};
use crate::error::{Result, StatError};
use crate::nn::optim::Optimizer;
use crate::nn::Activation;
use crate::random::Rng;
use crate::tensor::Tape;

/// [`train_ppo`]'s settings (Stable Baselines3's defaults for PPO).
#[derive(Debug, Clone, PartialEq)]
pub struct PpoConfig {
    /// Environment steps in all (100 000).
    pub steps: usize,
    /// Environments run side by side (8).
    pub envs: usize,
    /// Steps of each environment between updates (256).
    pub rollout: usize,
    /// Passes over each rollout (10).
    pub epochs: usize,
    /// Minibatch size (64).
    pub minibatch: usize,
    /// Adam's learning rate (3e-4).
    pub lr: f64,
    /// The discount (0.99).
    pub gamma: f64,
    /// GAE's λ (0.95).
    pub lambda: f64,
    /// How far the policy may move in an update (0.2).
    pub clip: f64,
    /// The value loss's weight (0.5).
    pub value: f64,
    /// The entropy bonus's weight (0).
    pub entropy: f64,
    /// The gradients' largest norm (0.5).
    pub max_norm: f64,
    /// Hidden layers of the actor and the critic (64, 64).
    pub hidden: Vec<usize>,
    /// The seed.
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            steps: 100_000,
            envs: 8,
            rollout: 256,
            epochs: 10,
            minibatch: 64,
            lr: 3e-4,
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            value: 0.5,
            entropy: 0.0,
            max_norm: 0.5,
            hidden: vec![64, 64],
            seed: 0,
        }
    }
}

impl PpoConfig {
    fn check(&self) -> Result<()> {
        let pos = |v: f64| v > 0.0 && v.is_finite();
        if self.steps == 0
            || self.envs == 0
            || self.rollout == 0
            || self.epochs == 0
            || self.minibatch == 0
            || self.minibatch > self.envs * self.rollout
            || !pos(self.lr)
            || !(0.0..=1.0).contains(&self.gamma)
            || !(0.0..=1.0).contains(&self.lambda)
            || !pos(self.clip)
            || !(self.value >= 0.0 && self.value.is_finite())
            || !self.entropy.is_finite()
            || !pos(self.max_norm)
            || self.hidden.contains(&0)
        {
            return Err(StatError::InvalidParameter("invalid PPO configuration"));
        }
        Ok(())
    }
}

/// A PPO agent: an actor that scores each action (tanh layers) and a
/// critic that values each observation; acts on the actor's best.
#[derive(Debug, Clone)]
pub struct Ppo {
    tape: Tape<f32>,
    actor: Mlp,
    critic: Mlp,
    obs: usize,
    actions: usize,
    out: Vec<f32>,
}

/// Buffers of one rollout and its minibatches.
struct Buffers {
    obs: Vec<f32>,
    act: Vec<usize>,
    logp: Vec<f32>,
    val: Vec<f32>,
    rew: Vec<f64>,
    done: Vec<bool>,
    adv: Vec<f32>,
    ret: Vec<f32>,
    idx: Vec<usize>,
    m_obs: Vec<f32>,
    m_mask: Vec<f32>,
    m_logp: Vec<f32>,
    m_adv: Vec<f32>,
    m_ret: Vec<f32>,
}

impl Ppo {
    /// An untrained agent for `env`'s shape.
    pub fn new<E: Env + ?Sized>(env: &E, c: &PpoConfig) -> Result<Self> {
        check_env(env)?;
        c.check()?;
        let (f, k) = (env.observation(), env.actions());
        let mut rng = Rng::seed_from_u64(c.seed ^ 0x0070_706f);
        let mut tape = Tape::<f32>::new();
        let actor = Mlp::new(&mut tape, f, k, &c.hidden, Activation::Tanh, &mut rng)?;
        let critic = Mlp::new(&mut tape, f, 1, &c.hidden, Activation::Tanh, &mut rng)?;
        Ok(Self {
            tape,
            actor,
            critic,
            obs: f,
            actions: k,
            out: vec![0.0; k],
        })
    }

    /// The actor's chance of each action of `obs` into `out`.
    pub fn probabilities_into(&mut self, obs: &[f32], out: &mut [f32]) -> Result<()> {
        if obs.len() != self.obs {
            return Err(StatError::DimensionMismatch {
                expected: self.obs,
                found: obs.len(),
            });
        }
        self.actor.rows(&mut self.tape, obs, 1, out)?;
        let top = out.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mut s = 0.0;
        for v in out.iter_mut() {
            *v = (*v - top).exp();
            s += *v;
        }
        out.iter_mut().for_each(|v| *v /= s);
        Ok(())
    }

    /// The critic's value of `obs`.
    pub fn value(&mut self, obs: &[f32]) -> Result<f32> {
        let mut v = [0.0];
        self.critic.rows(&mut self.tape, obs, 1, &mut v)?;
        Ok(v[0])
    }

    /// Continues training on `envs` (all of this agent's shape);
    /// `progress` is told the steps so far and the mean total reward of
    /// the episodes that ended in each rollout.
    pub fn train<E: Env>(
        &mut self,
        envs: &mut [E],
        c: &PpoConfig,
        progress: &mut dyn FnMut(usize, f64),
    ) -> Result<()> {
        c.check()?;
        if envs.is_empty() {
            return Err(StatError::EmptyInput);
        }
        for e in envs.iter() {
            check_env(e)?;
            if e.observation() != self.obs || e.actions() != self.actions {
                return Err(StatError::InvalidParameter("environments of another shape"));
            }
        }
        let (n, f, t, k) = (envs.len(), self.obs, c.rollout, self.actions);
        let mut rng = Rng::seed_from_u64(c.seed ^ 0x0070_706f_7472);
        let mut opt = Optimizer::adam(c.lr).eps(1e-5).clip_grad_norm(c.max_norm);
        let size = n * t;
        let m = c.minibatch;
        let mut b = Buffers {
            obs: vec![0.0; size * f],
            act: vec![0; size],
            logp: vec![0.0; size],
            val: vec![0.0; size + n],
            rew: vec![0.0; size],
            done: vec![false; size],
            adv: vec![0.0; size],
            ret: vec![0.0; size],
            idx: (0..size).collect(),
            m_obs: vec![0.0; m * f],
            m_mask: vec![0.0; m * k],
            m_logp: vec![0.0; m],
            m_adv: vec![0.0; m],
            m_ret: vec![0.0; m],
        };
        let mut obs = vec![0.0; n * f];
        for (i, e) in envs.iter_mut().enumerate() {
            e.reset(
                c.seed.wrapping_mul(1000).wrapping_add(i as u64),
                &mut obs[i * f..(i + 1) * f],
            );
        }
        let mut logits = vec![0.0; n * k];
        let mut vals = vec![0.0; n];
        let mut one = [0.0f32];
        let mut episode = vec![0.0; n];
        let mut resets = n as u64;
        let mut done = 0;
        while done < c.steps {
            let (mut ended, mut ended_sum) = (0usize, 0.0);
            for s in 0..t {
                self.actor.rows(&mut self.tape, &obs, n, &mut logits)?;
                self.critic.rows(&mut self.tape, &obs, n, &mut vals)?;
                b.obs[s * n * f..(s + 1) * n * f].copy_from_slice(&obs);
                b.val[s * n..(s + 1) * n].copy_from_slice(&vals);
                for (i, e) in envs.iter_mut().enumerate() {
                    let (a, logp) = sample(&logits[i * k..(i + 1) * k], &mut rng);
                    let at = s * n + i;
                    b.act[at] = a;
                    b.logp[at] = logp as f32;
                    let o = &mut obs[i * f..(i + 1) * f];
                    let st = e.step(a, o);
                    let mut rew = st.reward;
                    episode[i] += st.reward;
                    if st.truncated && !st.done {
                        // Cut off with a future: count the value of where
                        // it was.
                        self.critic.rows(&mut self.tape, o, 1, &mut one)?;
                        rew += c.gamma * f64::from(one[0]);
                    }
                    b.rew[at] = rew;
                    b.done[at] = st.done || st.truncated;
                    if st.done || st.truncated {
                        ended += 1;
                        ended_sum += episode[i];
                        episode[i] = 0.0;
                        e.reset(c.seed.wrapping_mul(1000).wrapping_add(resets), o);
                        resets += 1;
                    }
                }
            }
            self.critic.rows(&mut self.tape, &obs, n, &mut vals)?;
            b.val[size..].copy_from_slice(&vals);
            gae(&mut b, n, t, c.gamma, c.lambda);
            self.update(&mut opt, &mut b, f, k, c, &mut rng)?;
            done += size;
            if ended > 0 {
                progress(done, ended_sum / ended as f64);
            }
        }
        Ok(())
    }

    fn update(
        &mut self,
        opt: &mut Optimizer<f32>,
        b: &mut Buffers,
        f: usize,
        k: usize,
        c: &PpoConfig,
        rng: &mut Rng,
    ) -> Result<()> {
        let size = b.act.len();
        let m = c.minibatch;
        let tape = &mut self.tape;
        for _ in 0..c.epochs {
            rng.shuffle(&mut b.idx);
            let mut lo = 0;
            while lo + m <= size {
                b.m_mask.fill(0.0);
                let mut mean = 0.0;
                for (j, &i) in b.idx[lo..lo + m].iter().enumerate() {
                    b.m_obs[j * f..(j + 1) * f].copy_from_slice(&b.obs[i * f..(i + 1) * f]);
                    b.m_mask[j * k + b.act[i]] = 1.0;
                    b.m_logp[j] = b.logp[i];
                    b.m_ret[j] = b.ret[i];
                    b.m_adv[j] = b.adv[i];
                    mean += f64::from(b.adv[i]);
                }
                mean /= m as f64;
                let sq: f64 = b.m_adv.iter().map(|&a| (f64::from(a) - mean).powi(2)).sum();
                let std = (sq / m as f64).sqrt() + 1e-8;
                for a in &mut b.m_adv {
                    *a = ((f64::from(*a) - mean) / std) as f32;
                }
                tape.reset();
                let x = tape.input_slice(&[m, f], &b.m_obs)?;
                let logits = self.actor.forward(tape, x)?;
                let logp = tape.log_softmax(logits, 1)?;
                let mask = tape.input_slice(&[m, k], &b.m_mask)?;
                let chosen = tape.mul(logp, mask)?;
                let chosen = tape.sum(chosen, 1, false)?;
                let old = tape.input_slice(&[m], &b.m_logp)?;
                let ratio = tape.sub(chosen, old)?;
                let ratio = tape.exp(ratio)?;
                let lo_c = tape.input_slice(&[1], &[(1.0 - c.clip) as f32])?;
                let hi_c = tape.input_slice(&[1], &[(1.0 + c.clip) as f32])?;
                let clipped = tape.maximum(ratio, lo_c)?;
                let clipped = tape.minimum(clipped, hi_c)?;
                let a = tape.input_slice(&[m], &b.m_adv)?;
                let s1 = tape.mul(ratio, a)?;
                let s2 = tape.mul(clipped, a)?;
                let surrogate = tape.minimum(s1, s2)?;
                let policy = tape.mean_all(surrogate)?;
                let policy = tape.neg(policy)?;
                let v = self.critic.forward(tape, x)?;
                let v = tape.reshape(v, &[m])?;
                let ret = tape.input_slice(&[m], &b.m_ret)?;
                let d = tape.sub(v, ret)?;
                let d = tape.square(d)?;
                let vl = tape.mean_all(d)?;
                let vl = tape.scale(vl, c.value as f32)?;
                let mut l = tape.add(policy, vl)?;
                if c.entropy != 0.0 {
                    let p = tape.exp(logp)?;
                    let pl = tape.mul(p, logp)?;
                    let neg_ent = tape.sum(pl, 1, false)?;
                    let neg_ent = tape.mean_all(neg_ent)?;
                    let bonus = tape.scale(neg_ent, c.entropy as f32)?;
                    l = tape.add(l, bonus)?;
                }
                tape.zero_grad();
                tape.backward(l)?;
                opt.step(tape)?;
                lo += m;
            }
        }
        Ok(())
    }
}

impl Policy for Ppo {
    fn act(&mut self, obs: &[f32]) -> usize {
        let mut out = std::mem::take(&mut self.out);
        out.resize(self.actions, 0.0);
        let a =
            if obs.len() == self.obs && self.actor.rows(&mut self.tape, obs, 1, &mut out).is_ok() {
                argmax(&out)
            } else {
                0
            };
        self.out = out;
        a
    }
}

/// Trains a PPO agent on `c.envs` environments made by `new_env` (given
/// each one's index).
pub fn train_ppo<E: Env>(
    mut new_env: impl FnMut(u64) -> E,
    c: &PpoConfig,
    progress: &mut dyn FnMut(usize, f64),
) -> Result<Ppo> {
    c.check()?;
    let mut envs: Vec<E> = (0..c.envs as u64)
        .map(|i| new_env(c.seed.wrapping_add(i)))
        .collect();
    let first = envs.first().ok_or(StatError::EmptyInput)?;
    let mut agent = Ppo::new(first, c)?;
    agent.train(&mut envs, c, progress)?;
    Ok(agent)
}

/// An action drawn from `logits`' softmax, with its log probability.
fn sample(logits: &[f32], rng: &mut Rng) -> (usize, f64) {
    let top = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
    let sum: f64 = logits.iter().map(|&v| (f64::from(v) - top).exp()).sum();
    let mut u = rng.next_f64() * sum;
    let mut a = logits.len() - 1;
    for (i, &v) in logits.iter().enumerate() {
        u -= (f64::from(v) - top).exp();
        if u <= 0.0 {
            a = i;
            break;
        }
    }
    (a, f64::from(logits[a]) - top - sum.ln())
}

/// Generalized advantage estimates and returns of a rollout of `t` steps
/// of `n` environments, laid out step by step.
fn gae(b: &mut Buffers, n: usize, t: usize, gamma: f64, lambda: f64) {
    for i in 0..n {
        let mut a = 0.0;
        for s in (0..t).rev() {
            let at = s * n + i;
            let (keep, next) = if b.done[at] {
                (0.0, 0.0)
            } else {
                (1.0, f64::from(b.val[at + n]))
            };
            let delta = b.rew[at] + gamma * next - f64::from(b.val[at]);
            a = delta + gamma * lambda * keep * a;
            b.adv[at] = a as f32;
            b.ret[at] = (a + f64::from(b.val[at])) as f32;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn gae_by_hand() {
        let mut b = Buffers {
            obs: vec![],
            act: vec![0; 3],
            logp: vec![],
            val: vec![0.5; 4],
            rew: vec![1.0; 3],
            done: vec![false, false, false],
            adv: vec![0.0; 3],
            ret: vec![0.0; 3],
            idx: vec![],
            m_obs: vec![],
            m_mask: vec![],
            m_logp: vec![],
            m_adv: vec![],
            m_ret: vec![],
        };
        // δ = 1 + 0.9·0.5 − 0.5 = 0.95 each step; A_t = δ + 0.72·A_{t+1}.
        gae(&mut b, 1, 3, 0.9, 0.8);
        let want = [2.12648, 1.634, 0.95];
        for (a, w) in b.adv.iter().zip(want) {
            assert!((f64::from(*a) - w).abs() < 1e-6);
        }
        assert!((b.ret[0] - (2.12648 + 0.5)).abs() < 1e-6);
        // An episode end cuts the future off.
        b.done[1] = true;
        gae(&mut b, 1, 3, 0.9, 0.8);
        assert!((f64::from(b.adv[1]) - 0.5).abs() < 1e-6);
        assert!((f64::from(b.adv[0]) - (0.95 + 0.72 * 0.5)).abs() < 1e-6);
    }

    #[test]
    fn sampling_follows_the_softmax() {
        let mut rng = Rng::seed_from_u64(1);
        let logits = [0.0f32, 1.0, 2.0];
        let mut counts = [0usize; 3];
        for _ in 0..30_000 {
            let (a, lp) = sample(&logits, &mut rng);
            counts[a] += 1;
            let z: f64 = logits.iter().map(|&v| f64::from(v).exp()).sum();
            assert!((lp - (f64::from(logits[a]) - z.ln())).abs() < 1e-12);
        }
        let z: f64 = logits.iter().map(|&v| f64::from(v).exp()).sum();
        for (c, &l) in counts.iter().zip(&logits) {
            let p = f64::from(l).exp() / z;
            assert!((*c as f64 / 30_000.0 - p).abs() < 0.01);
        }
    }
}
