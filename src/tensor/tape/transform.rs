//! Function transforms on the tape: checkpointing, `vmap` and `scan`
//! (mimir's `Checkpoint`, `VMap` and `Scan`). The derivative transforms
//! (`vjp`, `jvp`, `jacobian`, `hessian`) are in `tensor::transform`.

use super::{bad, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::Float;

/// A checkpointed function: it reads only its inputs (pass parameters in
/// as inputs), so it can run again for the gradient.
pub type CheckpointFn<T> = fn(&mut Tape<T>, &[Var]) -> Result<Var>;

/// The most inputs a checkpointed or mapped function takes.
const MAX_INPUTS: usize = 8;

impl<T: Float> Tape<T> {
    /// `f(inputs)` without keeping its intermediate values (PyTorch's
    /// `torch.utils.checkpoint`): `f` runs on a scratch tape whose values
    /// are dropped at once, and runs again during `backward` to get the
    /// gradients of `inputs`. Memory falls from all of `f`'s activations
    /// to its output, for one more forward pass. At most 8 inputs.
    pub fn checkpoint(&mut self, f: CheckpointFn<T>, inputs: &[Var]) -> Result<Var> {
        if inputs.len() > MAX_INPUTS {
            return Err(bad("a checkpointed function takes at most 8 inputs"));
        }
        for &v in inputs {
            self.shape_of(v)?;
        }
        let mut sub = self.sub.take().unwrap_or_default();
        let r = self.run_sub(&mut sub, f, inputs, false);
        let out = match r {
            Ok(y) => {
                let s = sub.shape(y.0);
                let buf = self.take_dirty(s.numel());
                buf.map(|mut b| {
                    b.copy_from_slice(sub.data(y.0));
                    (s, b)
                })
            }
            Err(e) => Err(e),
        };
        sub.clear_all();
        self.sub = Some(sub);
        let (s, buf) = out?;
        let at = self.ids.len();
        self.ids.extend(inputs.iter().map(|v| v.0));
        let ng = inputs.iter().any(|v| self.ng(v.0));
        Ok(self.push(
            s,
            buf,
            Op::Checkpoint {
                f,
                at,
                n: inputs.len(),
            },
            ng,
        ))
    }

    /// Copies `inputs` onto `sub` (with gradients if `grads` and they need
    /// one) and runs `f` there.
    fn run_sub(
        &self,
        sub: &mut Tape<T>,
        f: CheckpointFn<T>,
        inputs: &[Var],
        grads: bool,
    ) -> Result<Var> {
        sub.clear_all();
        let mut ins = [Var(0); MAX_INPUTS];
        for (d, &v) in ins.iter_mut().zip(inputs) {
            *d = sub.leaf_slice(self.shape(v.0), self.data(v.0), grads && self.ng(v.0))?;
        }
        f(sub, &ins[..inputs.len()])
    }

    pub(super) fn back_checkpoint(
        &mut self,
        f: CheckpointFn<T>,
        at: usize,
        n: usize,
        dy: &[T],
    ) -> Result<()> {
        let mut inputs = [Var(0); MAX_INPUTS];
        for (d, &i) in inputs.iter_mut().zip(&self.ids[at..at + n]) {
            *d = Var(i);
        }
        let inputs = &inputs[..n];
        let mut sub = self.sub.take().unwrap_or_default();
        let r = (|| {
            let y = self.run_sub(&mut sub, f, inputs, true)?;
            if sub.ng(y.0) {
                sub.backward_with(y, dy)?;
            }
            for (j, &v) in inputs.iter().enumerate() {
                if !self.ng(v.0) {
                    continue;
                }
                let len = self.shape(v.0).numel();
                let mut g = self.take(len)?;
                if let Some(sg) = sub.grad(Var(j)) {
                    g.copy_from_slice(sg);
                }
                self.acc(v.0, g);
            }
            Ok(())
        })();
        sub.clear_all();
        self.sub = Some(sub);
        r
    }

    /// `f` mapped over index `i` of `axis` of every input, the results
    /// stacked along `axis` (mimir's and JAX's `vmap`, by a loop: the
    /// gradients flow through each call). Every input needs the same
    /// length along `axis`; at most 8 inputs.
    pub fn vmap(
        &mut self,
        inputs: &[Var],
        axis: usize,
        mut f: impl FnMut(&mut Self, &[Var]) -> Result<Var>,
    ) -> Result<Var> {
        let len = self.mapped_len(inputs, axis)?;
        let mut outs = std::mem::take(&mut self.batch);
        let start = outs.len();
        let r = (|| {
            for i in 0..len {
                let mut ins = [Var(0); MAX_INPUTS];
                for (d, &v) in ins.iter_mut().zip(inputs) {
                    let s = self.narrow(v, axis, i, 1)?;
                    *d = self.squeeze(s, axis)?;
                }
                outs.push(f(self, &ins[..inputs.len()])?);
            }
            self.stack(&outs[start..], axis)
        })();
        outs.truncate(start);
        self.batch = outs;
        r
    }

    /// The common length of `inputs` along `axis`.
    fn mapped_len(&self, inputs: &[Var], axis: usize) -> Result<usize> {
        if inputs.is_empty() || inputs.len() > MAX_INPUTS {
            return Err(bad("map over 1 to 8 inputs"));
        }
        let mut len = None;
        for &v in inputs {
            let s = self.shape_of(v)?;
            let d = *s.dims().get(axis).ok_or_else(|| bad("axis out of range"))?;
            if len.is_some_and(|l| l != d) {
                return Err(bad("mapped inputs differ in length along the axis"));
            }
            len = Some(d);
        }
        len.ok_or_else(|| bad("map over 1 to 8 inputs"))
    }

    /// A loop over index `t` of `axis` of `xs` (mimir's `Scan`, JAX's
    /// `lax.scan`): `(carry, y_t) = step(carry, x_t)` from `init`, last
    /// index first if `reverse`. Returns the final carry and the `y_t`
    /// stacked along `axis` in index order. Wrap `step`'s work in
    /// [`checkpoint`](Self::checkpoint) to keep only the carries.
    pub fn scan(
        &mut self,
        init: Var,
        xs: &[Var],
        axis: usize,
        reverse: bool,
        mut step: impl FnMut(&mut Self, Var, &[Var]) -> Result<(Var, Var)>,
    ) -> Result<(Var, Var)> {
        self.shape_of(init)?;
        let len = self.mapped_len(xs, axis)?;
        if len == 0 {
            return Err(bad("scan over an empty axis"));
        }
        let mut outs = std::mem::take(&mut self.batch);
        let start = outs.len();
        let r = (|| {
            let mut carry = init;
            for k in 0..len {
                let t = if reverse { len - 1 - k } else { k };
                let mut ins = [Var(0); MAX_INPUTS];
                for (d, &v) in ins.iter_mut().zip(xs) {
                    let s = self.narrow(v, axis, t, 1)?;
                    *d = self.squeeze(s, axis)?;
                }
                let (c, y) = step(self, carry, &ins[..xs.len()])?;
                carry = c;
                outs.push(y);
            }
            if reverse {
                outs[start..].reverse();
            }
            Ok((carry, self.stack(&outs[start..], axis)?))
        })();
        outs.truncate(start);
        self.batch = outs;
        r
    }
}
