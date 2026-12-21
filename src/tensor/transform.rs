//! Derivative transforms (mimir's `VJP`, `JVP`, `Jacobian` and
//! `Hessian`; JAX's `vjp`, `jvp`, `jacrev`, `jacfwd` and `hessian`).
//!
//! Reverse mode records `f` once on a `Tape<F>` and back-propagates;
//! forward mode runs `f` on a `Tape<Dual<F>>`, carrying a tangent with
//! every value; second derivatives run reverse mode on duals (forward
//! over reverse). The functions take `f` on the tape type they need, so
//! a model written generically over [`Float`] serves all of them.

use super::{Dual, Float, Tape, Tensor, Var, MAX_DIMS};
use crate::error::{Result, StatError};

fn bad(msg: &'static str) -> StatError {
    StatError::InvalidParameter(msg)
}

/// `a`'s dimensions followed by `b`'s.
fn joined(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    if a.len() + b.len() > MAX_DIMS {
        return Err(bad("tensors have at most 6 dimensions"));
    }
    let mut d = a.to_vec();
    d.extend_from_slice(b);
    Ok(d)
}

/// `f(x)` and the vector-Jacobian product `gᵀ·∂f/∂xᵢ` for each input,
/// `g` shaped like `f(x)`.
pub fn vjp<F: Float>(
    mut f: impl FnMut(&mut Tape<F>, &[Var]) -> Result<Var>,
    x: &[Tensor<F>],
    g: &Tensor<F>,
) -> Result<(Tensor<F>, Vec<Tensor<F>>)> {
    let mut t = Tape::<F>::new();
    let vars = x
        .iter()
        .map(|xi| t.param(xi.clone()))
        .collect::<Result<Vec<_>>>()?;
    let y = f(&mut t, &vars)?;
    let yv = t.value(y)?.clone();
    if g.dims() != yv.dims() {
        return Err(bad("the cotangent must be shaped like f(x)"));
    }
    let mut grads = Vec::with_capacity(x.len());
    if !t.requires_grad(y) {
        // f(x) does not depend on x: every product is zero.
        for xi in x {
            grads.push(Tensor::from_vec(xi.dims(), vec![F::ZERO; xi.data().len()])?);
        }
        return Ok((yv, grads));
    }
    t.backward_with(y, g.data())?;
    for (xi, &v) in x.iter().zip(&vars) {
        let data = t
            .grad(v)
            .map_or_else(|| vec![F::ZERO; xi.data().len()], <[F]>::to_vec);
        grads.push(Tensor::from_vec(xi.dims(), data)?);
    }
    Ok((yv, grads))
}

/// `f(x)` and the Jacobian-vector product `Σᵢ ∂f/∂xᵢ·tᵢ` (the directional
/// derivative along the tangents `t`, one per input and shaped like it),
/// in forward mode: one run of `f` on dual numbers.
pub fn jvp<F: Float>(
    mut f: impl FnMut(&mut Tape<Dual<F>>, &[Var]) -> Result<Var>,
    x: &[Tensor<F>],
    t: &[Tensor<F>],
) -> Result<(Tensor<F>, Tensor<F>)> {
    if x.len() != t.len() {
        return Err(bad("one tangent per input"));
    }
    let mut tape = Tape::<Dual<F>>::new();
    let mut vars = Vec::with_capacity(x.len());
    for (xi, ti) in x.iter().zip(t) {
        if xi.dims() != ti.dims() {
            return Err(bad("each tangent is shaped like its input"));
        }
        let d: Vec<Dual<F>> = xi
            .data()
            .iter()
            .zip(ti.data())
            .map(|(&r, &u)| Dual::new(r, u))
            .collect();
        vars.push(tape.input_slice(xi.dims(), &d)?);
    }
    let y = f(&mut tape, &vars)?;
    let v = tape.value(y)?;
    let re = v.data().iter().map(|d| d.re).collect();
    let du = v.data().iter().map(|d| d.du).collect();
    Ok((
        Tensor::from_vec(v.dims(), re)?,
        Tensor::from_vec(v.dims(), du)?,
    ))
}

/// The Jacobian of `f` at `x`, shaped like `f(x)` followed by `x`:
/// element `[i…, j…]` is `∂f(x)[i…]/∂x[j…]` (PyTorch's
/// `autograd.functional.jacobian`). Reverse mode: `f` runs once and one
/// backward pass gives each row, so prefer it when `f(x)` has fewer
/// elements than `x` (else see [`jacobian_fwd`]).
pub fn jacobian<F: Float>(
    mut f: impl FnMut(&mut Tape<F>, Var) -> Result<Var>,
    x: &Tensor<F>,
) -> Result<Tensor<F>> {
    let mut t = Tape::<F>::new();
    let xv = t.param(x.clone())?;
    let y = f(&mut t, xv)?;
    let ys = t.value(y)?.dims().to_vec();
    let (m, n) = (ys.iter().product::<usize>(), x.data().len());
    let dims = joined(&ys, x.dims())?;
    let mut out = vec![F::ZERO; m.checked_mul(n).ok_or_else(|| bad("Jacobian too large"))?];
    let mut seed = vec![F::ZERO; m];
    // When f(x) does not depend on x the Jacobian is zero.
    for r in 0..m * usize::from(t.requires_grad(y)) {
        t.clear_grads();
        seed[r] = F::ONE;
        let res = t.backward_with(y, &seed);
        seed[r] = F::ZERO;
        res?;
        if let Some(g) = t.grad(xv) {
            out[r * n..(r + 1) * n].copy_from_slice(g);
        }
    }
    Tensor::from_vec(&dims, out)
}

/// [`jacobian`] in forward mode: one run of `f` on dual numbers per
/// element of `x`, each giving a column; better when `x` has fewer
/// elements than `f(x)`.
pub fn jacobian_fwd<F: Float>(
    mut f: impl FnMut(&mut Tape<Dual<F>>, Var) -> Result<Var>,
    x: &Tensor<F>,
) -> Result<Tensor<F>> {
    let n = x.data().len();
    let mut t = Tape::<Dual<F>>::new();
    let mut d: Vec<Dual<F>> = x.data().iter().map(|&r| Dual::constant(r)).collect();
    let mut out: Vec<F> = Vec::new();
    let mut dims = Vec::new();
    for j in 0..n {
        t.reset();
        d[j].du = F::ONE;
        let xv = t.input_slice(x.dims(), &d)?;
        d[j].du = F::ZERO;
        let y = f(&mut t, xv)?;
        let v = t.value(y)?;
        if j == 0 {
            dims = joined(v.dims(), x.dims())?;
            out = vec![
                F::ZERO;
                v.data()
                    .len()
                    .checked_mul(n)
                    .ok_or_else(|| bad("Jacobian too large"))?
            ];
        }
        if v.data().len() * n != out.len() {
            return Err(bad("f(x) changed shape between runs"));
        }
        for (i, e) in v.data().iter().enumerate() {
            out[i * n + j] = e.du;
        }
    }
    if n == 0 {
        let mut t = Tape::<Dual<F>>::new();
        let xv = t.input_slice(x.dims(), &d)?;
        let y = f(&mut t, xv)?;
        dims = joined(t.value(y)?.dims(), x.dims())?;
    }
    Tensor::from_vec(&dims, out)
}

/// The Hessian-vector product `∇²f(x)·v` of `f` (one element) at `x`,
/// forward over reverse: one run and one backward pass on dual numbers.
pub fn hvp<F: Float>(
    mut f: impl FnMut(&mut Tape<Dual<F>>, Var) -> Result<Var>,
    x: &Tensor<F>,
    v: &Tensor<F>,
) -> Result<Tensor<F>> {
    if x.dims() != v.dims() {
        return Err(bad("v is shaped like x"));
    }
    let mut t = Tape::<Dual<F>>::new();
    let d: Vec<Dual<F>> = x
        .data()
        .iter()
        .zip(v.data())
        .map(|(&r, &u)| Dual::new(r, u))
        .collect();
    let xv = t.param(Tensor::from_vec(x.dims(), d)?)?;
    let y = f(&mut t, xv)?;
    second_order(&mut t, y, xv, x)
}

/// The tangent of `x`'s gradient after back-propagating `y`.
fn second_order<F: Float>(
    t: &mut Tape<Dual<F>>,
    y: Var,
    xv: Var,
    x: &Tensor<F>,
) -> Result<Tensor<F>> {
    if t.value(y)?.data().len() != 1 {
        return Err(bad("f must return one element"));
    }
    let n = x.data().len();
    // When f(x) does not depend on x the Hessian is zero.
    let data = if t.requires_grad(y) {
        t.backward(y)?;
        t.grad(xv)
            .map_or_else(|| vec![F::ZERO; n], |g| g.iter().map(|e| e.du).collect())
    } else {
        vec![F::ZERO; n]
    };
    Tensor::from_vec(x.dims(), data)
}

/// The Hessian of `f` (one element) at `x`, shaped like `x` twice
/// (PyTorch's `autograd.functional.hessian`): column `j` is
/// [`hvp`] along the `j`-th unit vector.
pub fn hessian<F: Float>(
    mut f: impl FnMut(&mut Tape<Dual<F>>, Var) -> Result<Var>,
    x: &Tensor<F>,
) -> Result<Tensor<F>> {
    let n = x.data().len();
    let dims = joined(x.dims(), x.dims())?;
    let mut out = vec![F::ZERO; n.checked_mul(n).ok_or_else(|| bad("Hessian too large"))?];
    let mut t = Tape::<Dual<F>>::new();
    let d: Vec<Dual<F>> = x.data().iter().map(|&r| Dual::constant(r)).collect();
    let xv = t.param(Tensor::from_vec(x.dims(), d)?)?;
    for j in 0..n {
        t.reset();
        t.clear_grads();
        {
            let (vals, _) = t.param_mut(xv)?;
            for (k, e) in vals.iter_mut().enumerate() {
                e.du = if k == j { F::ONE } else { F::ZERO };
            }
        }
        let y = f(&mut t, xv)?;
        let col = second_order(&mut t, y, xv, x)?;
        for (i, &h) in col.data().iter().enumerate() {
            out[i * n + j] = h;
        }
    }
    Tensor::from_vec(&dims, out)
}
