//! Reinforcement learning: environment physics against Gymnasium's
//! equations, agents that learn (mimir's tests), and offline learning
//! whose estimate is checked against simulating the policy it learned.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_wrap
)]

use ferrostat::random::Rng;
use ferrostat::rl::{
    evaluate, fitted_q, record, train_dqn, train_ppo, CartPole, Chain, DqnConfig, Env, Log,
    OfflineConfig, Policy, Ppo, PpoConfig, Step,
};

#[test]
fn cart_pole_follows_gymnasium() {
    let mut c = CartPole::new();
    let mut obs = [0.0f32; 4];
    c.reset(1, &mut obs);
    assert!(obs.iter().all(|v| v.abs() <= 0.05), "{obs:?}");
    let mut s: [f64; 4] = obs.map(f64::from);
    // Gymnasium's CartPole-v1 step (Euler integration), from the same
    // start (rounded to f32 as observed; we follow our own state).
    let mut c2 = CartPole::new();
    c2.reset(1, &mut obs);
    let mut steps = 0;
    loop {
        steps += 1;
        let a = usize::from(steps % 3 != 0);
        let st = c2.step(a, &mut obs);
        let f = if a == 1 { 10.0 } else { -10.0 };
        let (x, xd, th, thd) = (s[0], s[1], s[2], s[3]);
        let (sin, cos) = (th.sin(), th.cos());
        let temp = (f + 0.05 * thd * thd * sin) / 1.1;
        let thacc = (9.8 * sin - cos * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos * cos / 1.1));
        let xacc = temp - 0.05 * thacc * cos / 1.1;
        s = [
            x + 0.02 * xd,
            xd + 0.02 * xacc,
            th + 0.02 * thd,
            thd + 0.02 * thacc,
        ];
        for (o, v) in obs.iter().zip(&s) {
            assert!(
                (f64::from(*o) - v).abs() < 1e-6 * v.abs().max(1.0) + 1e-7,
                "step {steps}: {obs:?} vs {s:?}"
            );
        }
        let fell = s[0].abs() > 2.4 || s[2].abs() > 12.0 * 2.0 * std::f64::consts::PI / 360.0;
        assert_eq!(st.done, fell);
        assert_eq!(st.reward, 1.0);
        if st.done || st.truncated {
            break;
        }
    }
    // Pushing one way the whole time drops the pole within 100 steps.
    let mut c = CartPole::new();
    c.reset(1, &mut obs);
    for n in 1.. {
        let st = c.step(1, &mut obs);
        if st.done || st.truncated {
            assert!(st.done && n <= 100, "done {} after {n}", st.done);
            break;
        }
    }
    // A step limit truncates.
    let mut c = CartPole::new();
    c.max_steps = 3;
    c.reset(2, &mut obs);
    let s: Vec<Step> = (0..3).map(|i| c.step(i % 2, &mut obs)).collect();
    assert!(s[2].truncated && !s[2].done && !s[1].truncated);
}

struct Always(usize);

impl Policy for Always {
    fn act(&mut self, _: &[f32]) -> usize {
        self.0
    }
}

#[test]
fn chain_rewards() {
    let mut env = Chain::new(6);
    assert_eq!(evaluate(&mut Always(0), &mut env, 3, 1).unwrap(), 0.01);
    assert_eq!(evaluate(&mut Always(1), &mut env, 3, 1).unwrap(), 1.0);
    assert!(evaluate(&mut Always(1), &mut env, 0, 1).is_err());
}

#[test]
fn ppo_balances_the_cart_pole() {
    let mut last = 0.0;
    let cfg = PpoConfig {
        steps: 40_000,
        lr: 1e-3,
        seed: 1,
        ..PpoConfig::default()
    };
    let mut agent = train_ppo(|_| CartPole::new(), &cfg, &mut |_, r| last = r).unwrap();
    let score = evaluate(&mut agent, &mut CartPole::new(), 5, 100).unwrap();
    assert!(
        score >= 300.0,
        "PPO keeps the pole up {score} steps (last rollout {last})"
    );
    let mut p = [0.0f32; 2];
    agent
        .probabilities_into(&[0.0, 0.0, 0.05, 0.0], &mut p)
        .unwrap();
    assert!((p[0] + p[1] - 1.0).abs() < 1e-6);
    assert!(
        p[1] > p[0],
        "a pole leaning right calls for a push right: {p:?}"
    );
    assert!(agent.value(&[0.0; 4]).unwrap().is_finite());
    // Same seed, same agent.
    let small = PpoConfig {
        steps: 2048,
        seed: 3,
        ..PpoConfig::default()
    };
    let mut a = train_ppo(|_| CartPole::new(), &small, &mut |_, _| {}).unwrap();
    let mut b = train_ppo(|_| CartPole::new(), &small, &mut |_, _| {}).unwrap();
    let (mut pa, mut pb) = ([0.0f32; 2], [0.0f32; 2]);
    a.probabilities_into(&[0.1, -0.2, 0.03, 0.4], &mut pa)
        .unwrap();
    b.probabilities_into(&[0.1, -0.2, 0.03, 0.4], &mut pb)
        .unwrap();
    assert_eq!(pa, pb);
    // Errors.
    assert!(train_ppo(
        |_| CartPole::new(),
        &PpoConfig {
            minibatch: 0,
            ..small.clone()
        },
        &mut |_, _| {}
    )
    .is_err());
    assert!(Ppo::new(&Chain::new(5), &small)
        .unwrap()
        .train(&mut [CartPole::new()], &small, &mut |_, _| {})
        .is_err());
}

#[test]
fn dqn_walks_the_chain() {
    let mut env = Chain::new(8);
    let cfg = DqnConfig {
        steps: 4000,
        start_after: 500,
        target_every: 100,
        hidden: vec![32],
        seed: 2,
        ..DqnConfig::default()
    };
    let mut episodes = 0;
    let mut agent = train_dqn(&mut env, &cfg, &mut |_, _| episodes += 1).unwrap();
    assert!(episodes > 10);
    assert_eq!(evaluate(&mut agent, &mut env, 3, 1).unwrap(), 1.0);
    let mut v = [0.0f32; 2];
    agent
        .values_into(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut v)
        .unwrap();
    assert!(v[1] > v[0], "{v:?}");
    assert!(agent.values_into(&[0.0; 3], &mut v).is_err());
    assert!(train_dqn(&mut env, &DqnConfig { batch: 0, ..cfg }, &mut |_, _| {}).is_err());
}

/// A year of months of a customer: a discount sells more now but makes
/// them unhappier, a call costs now but makes them happier, and a happier
/// customer spends more; one unhappier than unhappy leaves (mimir's test).
struct Customers {
    mood: usize,
    month: usize,
    r: Rng,
}

impl Customers {
    fn new() -> Self {
        Self {
            mood: 1,
            month: 0,
            r: Rng::seed_from_u64(0),
        }
    }

    fn write(&self, obs: &mut [f32]) {
        obs.fill(0.0);
        obs[self.mood - 1] = 1.0;
    }
}

impl Env for Customers {
    fn observation(&self) -> usize {
        3
    }
    fn actions(&self) -> usize {
        3
    }
    fn reset(&mut self, seed: u64, obs: &mut [f32]) {
        self.r = Rng::seed_from_u64(seed ^ 5);
        self.mood = 1 + (self.r.next_u64() % 3) as usize;
        self.month = 0;
        self.write(obs);
    }
    fn step(&mut self, a: usize, obs: &mut [f32]) -> Step {
        let mut rev = 10.0 * self.mood as f64;
        let mut next = self.mood as i64;
        match a {
            0 => {
                rev += 6.0;
                if self.r.next_f64() < 0.7 {
                    next -= 1;
                }
            }
            1 => {
                rev -= 3.0;
                if self.r.next_f64() < 0.7 {
                    next += 1;
                }
            }
            _ => {
                if self.r.next_f64() < 0.2 {
                    next -= 1;
                }
            }
        }
        self.month += 1;
        if next <= 0 {
            self.mood = 1;
            self.write(obs);
            return Step {
                reward: rev,
                done: true,
                truncated: false,
            };
        }
        self.mood = next.min(3) as usize;
        self.write(obs);
        Step {
            reward: rev,
            done: false,
            truncated: self.month >= 12,
        }
    }
}

/// The best action 9 times in 10, a random one otherwise.
struct Mixed<'a>(&'a mut ferrostat::rl::Q, Rng);

impl Policy for Mixed<'_> {
    fn act(&mut self, obs: &[f32]) -> usize {
        if self.1.next_f64() < 0.1 {
            (self.1.next_u64() % 3) as usize
        } else {
            self.0.act(obs)
        }
    }
}

struct Random(Rng);

impl Policy for Random {
    fn act(&mut self, _: &[f32]) -> usize {
        (self.0.next_u64() % 3) as usize
    }
}

#[test]
fn offline_estimate_matches_the_truth() {
    let mut env = Customers::new();
    let log = record(&mut env, None, 1.0, 2000, 1).unwrap();
    assert_eq!(log.episodes.len(), 2000);
    assert_eq!((log.features, log.actions), (3, 3));
    let (train, held) = log.split(0.2, 17);
    assert_eq!((train.episodes.len(), held.episodes.len()), (1600, 400));
    let mut q = fitted_q(
        &train,
        &OfflineConfig {
            seed: 1,
            ..OfflineConfig::default()
        },
    )
    .unwrap();
    let truth = evaluate(&mut q, &mut env, 1000, 99).unwrap();
    let random = evaluate(&mut Random(Rng::seed_from_u64(1)), &mut env, 1000, 99).unwrap();
    let est = q.estimate(&train, &held, 1).unwrap();
    // The estimate is of the policy that takes its best action 9 times in
    // 10 and any action it counts on (here every one) otherwise; simulate
    // exactly that for the truth it should find.
    let mut mixed = Mixed(&mut q, Rng::seed_from_u64(4));
    let mixed_truth = evaluate(&mut mixed, &mut env, 4000, 99).unwrap();
    // Learned offline, it keeps customers far better than the log did,
    // and the estimate, from customers it didn't learn from, says about
    // what it really brings, and that it beats what was done.
    assert!(truth >= 1.5 * random, "policy {truth}, random {random}");
    assert!(
        (est.policy - mixed_truth).abs() <= 0.1 * mixed_truth
            && est.low <= mixed_truth * 1.02
            && est.high >= mixed_truth * 0.9,
        "estimate {est:?}, truth {mixed_truth} (greedy {truth})"
    );
    assert!(est.low > est.logged, "{est:?}");
    assert_eq!(est.episodes, 400);
    assert!(est.effective > 1.0 && est.agrees > 0.0 && est.agrees < 1.0);
    // Bad logs.
    let mut bad = train.clone();
    bad.episodes[0].action[0] = 7;
    assert!(fitted_q(&bad, &OfflineConfig::default()).is_err());
    let mut bad = train.clone();
    bad.episodes[0].reward[0] = f64::NAN;
    assert!(fitted_q(&bad, &OfflineConfig::default()).is_err());
    assert!(fitted_q(
        &Log {
            features: 3,
            actions: 3,
            episodes: vec![]
        },
        &OfflineConfig::default()
    )
    .is_err());
    assert!(fitted_q(
        &train,
        &OfflineConfig {
            gamma: 1.0,
            ..OfflineConfig::default()
        }
    )
    .is_err());
    let other = Log {
        features: 2,
        ..held.clone()
    };
    assert!(q.estimate(&train, &other, 1).is_err());
}
