//! Recurrent layers: Elman RNN, LSTM and GRU with PyTorch's equations,
//! batch first (`[batch, time, features]`), any number of stacked
//! layers.

use super::{last_dim, uniform, Module};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Var};

/// The recurrent cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    /// `h = tanh(x W_ih + b_ih + h W_hh + b_hh)`.
    Rnn,
    /// Long short-term memory, gates in PyTorch's order (i, f, g, o).
    Lstm,
    /// Gated recurrent unit, gates (r, z, n).
    Gru,
}

impl Cell {
    fn gates(self) -> usize {
        match self {
            Cell::Rnn => 1,
            Cell::Lstm => 4,
            Cell::Gru => 3,
        }
    }
}

#[derive(Debug, Clone)]
struct Layer {
    w_ih: Var,
    w_hh: Var,
    b_ih: Var,
    b_hh: Var,
    inp: usize,
}

/// A stack of recurrent layers. Weights are stored transposed from
/// PyTorch's (`W_ih` is `[in, gates·hidden]`), each initialized
/// `U(−1/√hidden, 1/√hidden)`; the initial state is zero.
#[derive(Debug, Clone)]
pub struct Recurrent {
    cell: Cell,
    hidden: usize,
    layers: Vec<Layer>,
    steps: Vec<Var>,
    /// Dropout on every layer's output but the last (PyTorch's
    /// `dropout` argument), active in training mode.
    drop: Option<super::Dropout>,
}

/// A recurrent layer of Elman cells.
pub type Rnn = Recurrent;
/// A recurrent layer of LSTM cells.
pub type Lstm = Recurrent;
/// A recurrent layer of GRU cells.
pub type Gru = Recurrent;

impl Recurrent {
    /// `layers` stacked layers of `cell`, from `input` features to
    /// `hidden`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        cell: Cell,
        input: usize,
        hidden: usize,
        layers: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if input == 0 || hidden == 0 || layers == 0 {
            return Err(StatError::InvalidParameter(
                "input, hidden and layers must be at least 1",
            ));
        }
        let g = cell.gates() * hidden;
        let bound = 1.0 / (hidden as f64).sqrt();
        let mut out = Vec::with_capacity(layers);
        for l in 0..layers {
            let inp = if l == 0 { input } else { hidden };
            out.push(Layer {
                w_ih: tape.param(uniform(&[inp, g], bound, rng)?)?,
                w_hh: tape.param(uniform(&[hidden, g], bound, rng)?)?,
                b_ih: tape.param(uniform(&[g], bound, rng)?)?,
                b_hh: tape.param(uniform(&[g], bound, rng)?)?,
                inp,
            });
        }
        Ok(Self {
            cell,
            hidden,
            layers: out,
            steps: Vec::new(),
            drop: None,
        })
    }

    /// Drops each layer's outputs but the last with probability `p` while
    /// training (PyTorch's `dropout`, mimir's `LayerDropout`), masks drawn
    /// from `seed`.
    pub fn with_layer_dropout(mut self, p: f64, seed: u64) -> Result<Self> {
        self.drop = Some(super::Dropout::new(p, seed)?);
        Ok(self)
    }

    /// An Elman RNN.
    pub fn rnn<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Rnn, input, hidden, 1, rng)
    }

    /// An LSTM.
    pub fn lstm<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Lstm, input, hidden, 1, rng)
    }

    /// A GRU.
    pub fn gru<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Gru, input, hidden, 1, rng)
    }

    /// The cell type.
    pub fn cell(&self) -> Cell {
        self.cell
    }

    /// Runs the sequence `x` (`[batch, time, input]`) and returns the top
    /// layer's outputs (`[batch, time, hidden]`), its last hidden state
    /// (`[batch, hidden]`) and, for an LSTM, its last cell state.
    pub fn forward_full<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
    ) -> Result<(Var, Var, Option<Var>)> {
        let dims = tape.value(x)?.shape();
        let (b, t) = match *dims.dims() {
            [b, t, _] => (b, t),
            _ => {
                return Err(StatError::InvalidParameter(
                    "recurrent input must be [batch, time, features]",
                ))
            }
        };
        if b == 0 || t == 0 {
            return Err(StatError::EmptyInput);
        }
        let h = self.hidden;
        let g = self.cell.gates() * h;
        let mut seq = x;
        let mut last = (x, None);
        for li in 0..self.layers.len() {
            let Some(l) = self.layers.get(li).cloned() else {
                break;
            };
            last_dim(tape, seq, l.inp)?;
            // Input projections for every step at once.
            let flat = tape.reshape(seq, &[b * t, l.inp])?;
            let xw = tape.matmul(flat, l.w_ih)?;
            let xw = tape.add(xw, l.b_ih)?;
            let xw = tape.reshape(xw, &[b, t, g])?;
            let mut hs = tape.input_fn(&[b, h], |_| T::ZERO)?;
            let mut cs = if self.cell == Cell::Lstm {
                Some(tape.input_fn(&[b, h], |_| T::ZERO)?)
            } else {
                None
            };
            self.steps.clear();
            for s in 0..t {
                let xt = tape.narrow(xw, 1, s, 1)?;
                let xt = tape.reshape(xt, &[b, g])?;
                let hw = tape.matmul(hs, l.w_hh)?;
                let hw = tape.add(hw, l.b_hh)?;
                hs = match self.cell {
                    Cell::Rnn => {
                        let a = tape.add(xt, hw)?;
                        tape.tanh(a)?
                    }
                    Cell::Lstm => {
                        let a = tape.add(xt, hw)?;
                        let i = tape.narrow(a, 1, 0, h)?;
                        let i = tape.sigmoid(i)?;
                        let f = tape.narrow(a, 1, h, h)?;
                        let f = tape.sigmoid(f)?;
                        let gg = tape.narrow(a, 1, 2 * h, h)?;
                        let gg = tape.tanh(gg)?;
                        let o = tape.narrow(a, 1, 3 * h, h)?;
                        let o = tape.sigmoid(o)?;
                        let c_prev = cs.ok_or(StatError::InvalidParameter("missing cell state"))?;
                        let fc = tape.mul(f, c_prev)?;
                        let ig = tape.mul(i, gg)?;
                        let c = tape.add(fc, ig)?;
                        cs = Some(c);
                        let tc = tape.tanh(c)?;
                        tape.mul(o, tc)?
                    }
                    Cell::Gru => {
                        let xr = tape.narrow(xt, 1, 0, h)?;
                        let hr = tape.narrow(hw, 1, 0, h)?;
                        let r = tape.add(xr, hr)?;
                        let r = tape.sigmoid(r)?;
                        let xz = tape.narrow(xt, 1, h, h)?;
                        let hz = tape.narrow(hw, 1, h, h)?;
                        let z = tape.add(xz, hz)?;
                        let z = tape.sigmoid(z)?;
                        let xn = tape.narrow(xt, 1, 2 * h, h)?;
                        let hn = tape.narrow(hw, 1, 2 * h, h)?;
                        let rh = tape.mul(r, hn)?;
                        let n = tape.add(xn, rh)?;
                        let n = tape.tanh(n)?;
                        // h' = (1 − z)·n + z·h = n + z·(h − n)
                        let d = tape.sub(hs, n)?;
                        let zd = tape.mul(z, d)?;
                        tape.add(n, zd)?
                    }
                };
                let step = tape.reshape(hs, &[b, 1, h])?;
                self.steps.push(step);
            }
            seq = if t == 1 {
                self.steps.first().copied().ok_or(StatError::EmptyInput)?
            } else {
                tape.cat(&self.steps, 1)?
            };
            if li + 1 < self.layers.len() {
                if let Some(d) = &mut self.drop {
                    seq = d.forward(tape, seq)?;
                }
            }
            last = (hs, cs);
        }
        Ok((seq, last.0, last.1))
    }
}

impl<T: Float> Module<T> for Recurrent {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        Ok(self.forward_full(tape, x)?.0)
    }
    fn params(&self) -> Vec<Var> {
        self.layers
            .iter()
            .flat_map(|l| [l.w_ih, l.w_hh, l.b_ih, l.b_hh])
            .collect()
    }
    fn set_training(&mut self, on: bool) {
        if let Some(d) = &mut self.drop {
            <super::Dropout as Module<T>>::set_training(d, on);
        }
    }
}
