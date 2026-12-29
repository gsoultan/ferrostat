//! Offline reinforcement learning: fitted Q-iteration with boosted trees
//! from a log of decisions, and weighted doubly robust off-policy
//! evaluation (mimir's `FittedQ` and `Estimate`).

use super::{check_env, Env, Policy};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, Predict, PredictProba,
};
use crate::random::Rng;
use crate::watch::Steps;

/// One run of decisions, in order: one customer's journey, one machine's
/// maintenance history.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Episode {
    /// The situation before each decision, `features` numbers each.
    pub obs: Vec<f32>,
    /// The action taken at each decision.
    pub action: Vec<usize>,
    /// What each decision brought before the next.
    pub reward: Vec<f64>,
    /// The last decision ended the episode for good (nothing follows);
    /// otherwise the log stops while the episode goes on.
    pub ended: bool,
}

impl Episode {
    /// Decisions in the episode.
    pub fn steps(&self) -> usize {
        self.action.len()
    }
}

/// A record of episodes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Log {
    /// Numbers describing a situation.
    pub features: usize,
    /// Actions, numbered from 0 (at least 2).
    pub actions: usize,
    /// The episodes.
    pub episodes: Vec<Episode>,
}

impl Log {
    /// Decisions in the log.
    pub fn steps(&self) -> usize {
        self.episodes.iter().map(Episode::steps).sum()
    }

    fn check(&self) -> Result<()> {
        if self.actions < 2 {
            return Err(StatError::InvalidParameter(
                "a log needs at least 2 actions",
            ));
        }
        for e in &self.episodes {
            let n = e.steps();
            if e.reward.len() != n || e.obs.len() != n * self.features {
                return Err(StatError::InvalidParameter(
                    "each episode needs one reward and one situation a decision",
                ));
            }
            if e.action.iter().any(|&a| a >= self.actions) {
                return Err(StatError::InvalidParameter("an action is out of range"));
            }
            if e.reward.iter().any(|r| !r.is_finite()) || e.obs.iter().any(|v| !v.is_finite()) {
                return Err(StatError::NaNInput);
            }
        }
        if self.steps() == 0 {
            return Err(StatError::EmptyInput);
        }
        Ok(())
    }

    /// Shuffles the episodes, seeded, and keeps about `frac` of them (at
    /// least one, when there are two or more) apart: `(train, held)`.
    /// Whole episodes stay together.
    pub fn split(&self, frac: f64, seed: u64) -> (Log, Log) {
        let mut idx: Vec<usize> = (0..self.episodes.len()).collect();
        Rng::seed_from_u64(seed ^ 0x0073_706c_6974).shuffle(&mut idx);
        let len = idx.len();
        let mut k = (frac.clamp(0.0, 1.0) * len as f64).round() as usize;
        if frac > 0.0 && len > 1 {
            k = k.clamp(1, len - 1);
        }
        let empty = || Log {
            features: self.features,
            actions: self.actions,
            episodes: Vec::new(),
        };
        let (mut train, mut held) = (empty(), empty());
        for (n, &i) in idx.iter().enumerate() {
            let e = self.episodes[i].clone();
            if n < k {
                held.episodes.push(e);
            } else {
                train.episodes.push(e);
            }
        }
        (train, held)
    }
}

/// Runs `policy` in `env` for `episodes` episodes, seeded from `seed`,
/// and logs them; with chance `explore`, or always without a policy, it
/// takes a random action instead. Episodes are cut at 10⁶ steps.
pub fn record<E: Env + ?Sized>(
    env: &mut E,
    mut policy: Option<&mut dyn Policy>,
    explore: f64,
    episodes: usize,
    seed: u64,
) -> Result<Log> {
    check_env(env)?;
    let (f, k) = (env.observation(), env.actions());
    let mut rng = Rng::seed_from_u64(seed ^ 0x7265_636f_7264);
    let mut log = Log {
        features: f,
        actions: k,
        episodes: Vec::with_capacity(episodes),
    };
    let mut obs = vec![0.0; f];
    for e in 0..episodes {
        let mut ep = Episode::default();
        env.reset(seed.wrapping_add(e as u64), &mut obs);
        for _ in 0..1_000_000 {
            let mut a = (rng.next_u64() % k as u64) as usize;
            if let Some(p) = policy.as_deref_mut() {
                if rng.next_f64() >= explore {
                    a = p.act(&obs).min(k - 1);
                }
            }
            ep.obs.extend_from_slice(&obs);
            ep.action.push(a);
            let s = env.step(a, &mut obs);
            ep.reward.push(s.reward);
            if s.done || s.truncated {
                ep.ended = s.done;
                break;
            }
        }
        log.episodes.push(ep);
    }
    Ok(log)
}

/// [`fitted_q`]'s settings (mimir's defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfflineConfig {
    /// How much a result one step later counts (0.9: about ten steps).
    pub gamma: f64,
    /// The most rounds of looking a step further ahead (40); stops once
    /// the values settle.
    pub iterations: usize,
    /// Boosted trees each round (100).
    pub trees: usize,
    /// Their learning rate (0.1).
    pub learning_rate: f64,
    /// Their depth (6).
    pub max_depth: usize,
    /// Their least weight in a leaf (5).
    pub min_leaf: f64,
    /// How often, against the usual action in a situation, an action must
    /// have been taken there to be counted on (0.1); rarer actions are
    /// never valued above the worst common one. Negative counts on all.
    pub support: f64,
    /// The seed.
    pub seed: u64,
}

impl Default for OfflineConfig {
    fn default() -> Self {
        Self {
            gamma: 0.9,
            iterations: 40,
            trees: 100,
            learning_rate: 0.1,
            max_depth: 6,
            min_leaf: 5.0,
            support: 0.1,
            seed: 0,
        }
    }
}

impl OfflineConfig {
    fn check(&self) -> Result<()> {
        if !(self.gamma > 0.0 && self.gamma < 1.0)
            || self.iterations == 0
            || self.trees == 0
            || !(self.learning_rate > 0.0 && self.learning_rate.is_finite())
            || self.max_depth == 0
            || !(self.min_leaf >= 0.0 && self.min_leaf.is_finite())
            || !self.support.is_finite()
        {
            return Err(StatError::InvalidParameter("invalid offline configuration"));
        }
        Ok(())
    }

    fn regressor(&self) -> GradientBoostingRegressor {
        GradientBoostingRegressor::new(self.trees)
            .learning_rate(self.learning_rate)
            .max_depth(self.max_depth)
            .min_child_weight(self.min_leaf)
    }
}

/// What [`fitted_q`] learned: the discounted total each action is
/// expected to lead to from a situation. As a [`Policy`] it takes the
/// action of the most.
#[derive(Debug, Clone)]
pub struct Q {
    values: FittedGradientBoostingRegressor,
    behavior: Option<FittedGradientBoostingClassifier>,
    features: usize,
    actions: usize,
    support: f64,
    gamma: f64,
    /// Each action's share of the log, when there is no behavior model.
    shares: Vec<f64>,
    row: Vec<f64>,
    out: Vec<f64>,
}

/// Every decision of a log in order: situations, actions, rewards, and
/// the row of the next decision of its episode.
struct Flat {
    obs: Vec<f64>,
    acts: Vec<usize>,
    reward: Vec<f64>,
    next: Vec<Option<usize>>,
}

fn flatten(l: &Log) -> Flat {
    let n = l.steps();
    let mut f = Flat {
        obs: Vec::with_capacity(n * l.features),
        acts: Vec::with_capacity(n),
        reward: Vec::with_capacity(n),
        next: Vec::with_capacity(n),
    };
    for e in &l.episodes {
        let base = f.reward.len();
        f.obs.extend(e.obs.iter().map(|&v| f64::from(v)));
        for (t, (&a, &r)) in e.action.iter().zip(&e.reward).enumerate() {
            f.acts.push(a);
            f.reward.push(r);
            f.next.push((t + 1 < e.steps()).then_some(base + t + 1));
        }
    }
    f
}

/// Each situation with a one-hot of the action taken.
fn every_taken(obs: &[f64], acts: &[usize], f: usize, k: usize) -> Result<Matrix> {
    let mut x = Vec::with_capacity(acts.len() * (f + k));
    for (i, &a) in acts.iter().enumerate() {
        x.extend_from_slice(&obs[i * f..(i + 1) * f]);
        x.extend((0..k).map(|b| f64::from(u8::from(b == a))));
    }
    Matrix::from_vec(acts.len(), f + k, x)
}

/// Each of `n` situations with each action in turn, one-hot.
fn every_action(obs: &[f64], n: usize, f: usize, k: usize) -> Result<Matrix> {
    let mut x = Vec::with_capacity(n * k * (f + k));
    for i in 0..n {
        for a in 0..k {
            x.extend_from_slice(&obs[i * f..(i + 1) * f]);
            x.extend((0..k).map(|b| f64::from(u8::from(b == a))));
        }
    }
    Matrix::from_vec(n * k, f + k, x)
}

/// Rounds of fitted evaluation: fit, then set each target to its reward
/// plus `next_value(next row's predictions)`, until the targets settle
/// (move by under a thousandth of their size) or `rounds` pass.
#[allow(clippy::too_many_arguments)]
fn iterate(
    steps: &Steps,
    cfg: &OfflineConfig,
    sa: &Matrix,
    every: &Matrix,
    flat: &Flat,
    k: usize,
    rounds: usize,
    seed: u64,
    mut next_value: impl FnMut(usize, &[f64]) -> f64,
) -> Result<FittedGradientBoostingRegressor> {
    let n = flat.acts.len();
    let mut y = flat.reward.clone();
    let mut v = vec![0.0; n * k];
    let reg = cfg.regressor();
    let mut round = 0;
    loop {
        let m = reg.fit(
            sa,
            &y,
            &mut Rng::seed_from_u64(seed.wrapping_add(round as u64)),
        )?;
        steps.add(1)?;
        if round + 1 >= rounds {
            return Ok(m);
        }
        m.predict_into(every, &mut v)?;
        let (mut moved, mut size) = (0.0, 0.0);
        for i in 0..n {
            let mut t = flat.reward[i];
            if let Some(j) = flat.next[i] {
                t += next_value(j, &v[j * k..(j + 1) * k]);
            }
            moved += (t - y[i]).abs();
            size += t.abs();
            y[i] = t;
        }
        round += 1;
        if round > 1 && moved <= 1e-3 * size.max(1e-9) {
            return reg.fit(
                sa,
                &y,
                &mut Rng::seed_from_u64(seed.wrapping_add(round as u64)),
            );
        }
    }
}

/// Learns from `log` the discounted total each action leads to from each
/// situation, by fitted Q-iteration (Ernst, Geurts and Wehenkel 2005)
/// with gradient-boosted trees; with `support`, the next situation's best
/// counts only actions taken there often enough (batch-constrained
/// Q-learning, Fujimoto et al. 2019).
pub fn fitted_q(log: &Log, cfg: &OfflineConfig) -> Result<Q> {
    log.check()?;
    cfg.check()?;
    let steps = Steps::new(cfg.iterations);
    let (f, k) = (log.features, log.actions);
    let flat = flatten(log);
    let n = flat.acts.len();
    let sa = every_taken(&flat.obs, &flat.acts, f, k)?;
    let every = every_action(&flat.obs, n, f, k)?;
    // How likely each action was in each situation.
    let distinct = flat.acts.iter().any(|&a| a != flat.acts[0]);
    let behavior = if f > 0 && distinct {
        let x = Matrix::from_vec(n, f, flat.obs.clone())?;
        let c = GradientBoostingClassifier::new(cfg.trees)
            .learning_rate(cfg.learning_rate)
            .max_depth(cfg.max_depth.min(4))
            .min_child_weight(1.0);
        Some(c.fit(
            &x,
            &flat.acts,
            &mut Rng::seed_from_u64(cfg.seed ^ 0x6265_6861),
        )?)
    } else {
        None
    };
    let mut allowed = vec![true; n * k];
    if cfg.support > 0.0 {
        if let Some(b) = &behavior {
            let x = Matrix::from_vec(n, f, flat.obs.clone())?;
            let p = proba(b, &x, k)?;
            for (al, row) in allowed.chunks_exact_mut(k).zip(p.chunks_exact(k)) {
                let top = row.iter().fold(0.0f64, |m, &v| m.max(v));
                for (a, &pa) in al.iter_mut().zip(row) {
                    *a = pa >= cfg.support * top;
                }
            }
        }
    }
    let gamma = cfg.gamma;
    let values = iterate(
        &steps,
        cfg,
        &sa,
        &every,
        &flat,
        k,
        cfg.iterations,
        cfg.seed,
        |j, v| {
            let best = v
                .iter()
                .zip(&allowed[j * k..(j + 1) * k])
                .filter(|(_, &ok)| ok)
                .fold(f64::NEG_INFINITY, |m, (&x, _)| m.max(x));
            if best.is_finite() {
                gamma * best
            } else {
                0.0
            }
        },
    )?;
    let mut shares = vec![0.0; k];
    for &a in &flat.acts {
        shares[a] += 1.0 / n as f64;
    }
    Ok(Q {
        values,
        behavior,
        features: f,
        actions: k,
        support: cfg.support.max(0.0),
        gamma,
        shares,
        row: Vec::new(),
        out: Vec::new(),
    })
}

/// Class probabilities padded to `k` columns (actions never taken get 0).
fn proba(b: &FittedGradientBoostingClassifier, x: &Matrix, k: usize) -> Result<Vec<f64>> {
    let c = b.n_classes();
    let mut p = Matrix::zeros(x.rows(), c);
    b.predict_proba_into(x, &mut p)?;
    let mut out = vec![0.0; x.rows() * k];
    for (o, r) in out.chunks_exact_mut(k).zip(p.as_slice().chunks_exact(c)) {
        for (a, &v) in o.iter_mut().zip(r) {
            *a = v;
        }
    }
    Ok(out)
}

/// What following a policy would likely have brought on a log, against
/// what was done, per episode.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Estimate {
    /// Episodes estimated on.
    pub episodes: usize,
    /// The mean total an episode brought, as it was done.
    pub logged: f64,
    /// The mean total an episode would likely bring following the policy.
    pub policy: f64,
    /// The 5th percentile of `policy` over 200 bootstrap resamples.
    pub low: f64,
    /// The 95th percentile.
    pub high: f64,
    /// How many episodes the estimate effectively rests on (Kish).
    pub effective: f64,
    /// The share of decisions where the policy picks the action taken.
    pub agrees: f64,
}

impl Q {
    /// Numbers in a situation.
    pub fn features(&self) -> usize {
        self.features
    }

    /// Actions.
    pub fn actions(&self) -> usize {
        self.actions
    }

    /// The discount it was fitted with.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The value of each action of `n` situations `obs` (row-major) into
    /// `out` (`n × actions`).
    pub fn values_into(&self, obs: &[f64], out: &mut [f64]) -> Result<()> {
        let (f, k) = (self.features, self.actions);
        let n = obs.len().checked_div(f).unwrap_or(out.len() / k.max(1));
        if obs.len() != n * f || out.len() != n * k {
            return Err(StatError::DimensionMismatch {
                expected: n * k,
                found: out.len(),
            });
        }
        let every = every_action(obs, n, f, k)?;
        self.values.predict_into(&every, out)?;
        if let (Some(b), true) = (&self.behavior, self.support > 0.0) {
            let p = proba(b, &Matrix::from_vec(n, f, obs.to_vec())?, k)?;
            for (v, p) in out.chunks_exact_mut(k).zip(p.chunks_exact(k)) {
                let top = p.iter().fold(0.0f64, |m, &x| m.max(x));
                let floor = top * self.support;
                let worst = v
                    .iter()
                    .zip(p)
                    .filter(|(_, &pa)| pa >= floor)
                    .fold(f64::INFINITY, |m, (&x, _)| m.min(x));
                for (x, &pa) in v.iter_mut().zip(p) {
                    if pa < floor {
                        *x = x.min(worst);
                    }
                }
            }
        }
        Ok(())
    }

    /// How likely each action was in each situation as the log was run.
    fn chances(&self, obs: &[f64], n: usize) -> Result<Vec<f64>> {
        match &self.behavior {
            Some(b) => proba(
                b,
                &Matrix::from_vec(n, self.features, obs.to_vec())?,
                self.actions,
            ),
            None => Ok((0..n).flat_map(|_| self.shares.iter().copied()).collect()),
        }
    }

    /// For every decision of `l`: the policy's chances for the estimate
    /// (its best 0.9, the actions it counts on there sharing 0.1), the
    /// log's chances, and its best action.
    fn follow(&self, l: &Log) -> Result<(Vec<f64>, Vec<f64>, Vec<usize>)> {
        const EXPLORE: f64 = 0.1;
        let k = self.actions;
        let flat = flatten(l);
        let n = flat.acts.len();
        let mut v = vec![0.0; n * k];
        self.values_into(&flat.obs, &mut v)?;
        let pb = self.chances(&flat.obs, n)?;
        let mut pi = vec![0.0; n * k];
        let mut best = vec![0; n];
        for i in 0..n {
            let row = &v[i * k..(i + 1) * k];
            let b = row
                .iter()
                .enumerate()
                .fold(0, |bi, (j, &x)| if x > row[bi] { j } else { bi });
            best[i] = b;
            let p = &pb[i * k..(i + 1) * k];
            let top = p.iter().fold(0.0f64, |m, &x| m.max(x));
            let counted = |a: usize| {
                self.behavior.is_none() || self.support <= 0.0 || p[a] >= self.support * top
            };
            let c = (0..k).filter(|&a| counted(a)).count().max(1);
            for a in (0..k).filter(|&a| counted(a)) {
                pi[i * k + a] += EXPLORE / c as f64;
            }
            pi[i * k + b] += 1.0 - EXPLORE;
        }
        Ok((pi, pb, best))
    }

    /// Estimates from `held` what following this Q would likely bring per
    /// episode, by weighted doubly robust off-policy evaluation (Thomas
    /// and Brunskill 2016) with a fitted Q evaluation (Le, Voloshin and
    /// Yue 2019) learned from `train`; totals are undiscounted. The policy
    /// estimated takes its best action, and another it counts on a tenth
    /// of the time.
    pub fn estimate(&self, train: &Log, held: &Log, seed: u64) -> Result<Estimate> {
        let k = self.actions;
        for l in [train, held] {
            l.check()?;
            if l.features != self.features || l.actions != k {
                return Err(StatError::InvalidParameter("a log of another shape"));
            }
        }
        let (pi_train, _, _) = self.follow(train)?;
        let (pi, pb, best) = self.follow(held)?;
        let span = typical_span(train);
        let values = evaluate_policy(train, &pi_train, span, seed)?;
        let flat = flatten(held);
        let n = flat.acts.len();
        let x = with_left(&flat.obs, &steps_left(held, span), self.features);
        let every = every_action(&x, n, self.features + 1, k)?;
        let mut qpi = vec![0.0; n * k];
        values.predict_into(&every, &mut qpi)?;

        struct Ep {
            w: Vec<f64>,
            r: Vec<f64>,
            qa: Vec<f64>,
            vs: Vec<f64>,
        }
        let mut eps = Vec::with_capacity(held.episodes.len());
        let mut est = Estimate::default();
        let (mut agree, mut row) = (0usize, 0usize);
        for e in &held.episodes {
            let mut ep = Ep {
                w: Vec::with_capacity(e.steps()),
                r: Vec::with_capacity(e.steps()),
                qa: Vec::with_capacity(e.steps()),
                vs: Vec::with_capacity(e.steps()),
            };
            let mut w = 1.0;
            for (&a, &r) in e.action.iter().zip(&e.reward) {
                if a == best[row] {
                    agree += 1;
                }
                let vs: f64 = (0..k).map(|b| pi[row * k + b] * qpi[row * k + b]).sum();
                w *= pi[row * k + a] / pb[row * k + a].max(0.01);
                ep.w.push(w);
                ep.r.push(r);
                ep.qa.push(qpi[row * k + a]);
                ep.vs.push(vs);
                est.logged += r;
                row += 1;
            }
            eps.push(ep);
        }
        let ne = eps.len();
        est.episodes = ne;
        est.logged /= ne.max(1) as f64;
        est.agrees = agree as f64 / row.max(1) as f64;
        let weight = |e: &Ep, t: Option<usize>| -> f64 {
            match t {
                None => 1.0,
                Some(t) => e.w.get(t).or(e.w.last()).copied().unwrap_or(1.0),
            }
        };
        let value = |pick: &[usize]| -> f64 {
            let longest = pick.iter().map(|&i| eps[i].w.len()).max().unwrap_or(0);
            let mut total = 0.0;
            for t in 0..longest {
                let prev = t.checked_sub(1);
                let (mut den, mut before) = (0.0, 0.0);
                for &i in pick {
                    den += weight(&eps[i], Some(t));
                    before += weight(&eps[i], prev);
                }
                for &i in pick {
                    let e = &eps[i];
                    if t >= e.w.len() {
                        continue;
                    }
                    // The reward less what was expected of the action
                    // taken, plus what was expected of the situation.
                    if den > 0.0 {
                        total += e.w[t] / den * (e.r[t] - e.qa[t]);
                    }
                    if before > 0.0 {
                        total += weight(e, prev) / before * e.vs[t];
                    }
                }
            }
            total
        };
        let all: Vec<usize> = (0..ne).collect();
        let (mut sw, mut sw2) = (0.0, 0.0);
        for e in &eps {
            let last = e.w.last().copied().unwrap_or(1.0);
            sw += last;
            sw2 += last * last;
        }
        if sw2 > 0.0 {
            est.effective = sw * sw / sw2;
        }
        est.policy = value(&all);
        let mut rng = Rng::seed_from_u64(seed ^ 0x6573_7469);
        const DRAWS: usize = 200;
        let mut vals = Vec::with_capacity(DRAWS);
        let mut pick = vec![0; ne];
        for _ in 0..DRAWS {
            for p in &mut pick {
                *p = (rng.next_u64() % ne as u64) as usize;
            }
            vals.push(value(&pick));
        }
        vals.sort_by(f64::total_cmp);
        est.low = vals[DRAWS / 20];
        est.high = vals[DRAWS - 1 - DRAWS / 20];
        Ok(est)
    }
}

impl Policy for Q {
    fn act(&mut self, obs: &[f32]) -> usize {
        let mut row = std::mem::take(&mut self.row);
        let mut out = std::mem::take(&mut self.out);
        row.clear();
        row.extend(obs.iter().map(|&v| f64::from(v)));
        out.clear();
        out.resize(self.actions, 0.0);
        let a = if self.values_into(&row, &mut out).is_ok() {
            out.iter()
                .enumerate()
                .fold(0, |b, (j, &x)| if x > out[b] { j } else { b })
        } else {
            0
        };
        self.row = row;
        self.out = out;
        a
    }
}

/// Fitted Q evaluation of a policy: the undiscounted total each action
/// leads to from a situation of `l` when the policy (chances `pi` at every
/// decision) is followed after it, for as many steps as the log has left
/// (read after the situation's numbers); up to 60 steps ahead.
fn evaluate_policy(
    l: &Log,
    pi: &[f64],
    span: usize,
    seed: u64,
) -> Result<FittedGradientBoostingRegressor> {
    let (f, k) = (l.features + 1, l.actions);
    let mut flat = flatten(l);
    flat.obs = with_left(&flat.obs, &steps_left(l, span), l.features);
    let n = flat.acts.len();
    let sa = every_taken(&flat.obs, &flat.acts, f, k)?;
    let every = every_action(&flat.obs, n, f, k)?;
    let longest = l.episodes.iter().map(Episode::steps).max().unwrap_or(1);
    let cfg = OfflineConfig::default();
    iterate(
        &Steps::new(longest.min(60)),
        &cfg,
        &sa,
        &every,
        &flat,
        k,
        longest.min(60),
        seed,
        |j, v| {
            v.iter()
                .zip(&pi[j * k..(j + 1) * k])
                .map(|(&x, &p)| x * p)
                .sum()
        },
    )
}

/// The most decisions of an episode that didn't end: how long the log
/// runs (the longest episode if all ended).
fn typical_span(l: &Log) -> usize {
    let (mut span, mut longest) = (0, 0);
    for e in &l.episodes {
        longest = longest.max(e.steps());
        if !e.ended {
            span = span.max(e.steps());
        }
    }
    if span == 0 {
        longest
    } else {
        span
    }
}

/// For every decision, the decisions its episode has left in the log,
/// itself included (for one that ended, as many as `span` would leave).
fn steps_left(l: &Log, span: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(l.steps());
    for e in &l.episodes {
        let n = if e.ended {
            e.steps().max(span)
        } else {
            e.steps()
        };
        out.extend((0..e.steps()).map(|t| (n - t) as f64));
    }
    out
}

/// Situations of `f` numbers, each followed by its steps left.
fn with_left(obs: &[f64], left: &[f64], f: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(left.len() * (f + 1));
    for (i, &h) in left.iter().enumerate() {
        out.extend_from_slice(&obs[i * f..(i + 1) * f]);
        out.push(h);
    }
    out
}
