//! Matrix products as the vendors' libraries take them: cuBLAS, hipBLAS
//! and Metal Performance Shaders.

use super::gen::Walk;
use crate::engine::backend::{Kernel, KernelOp};

/// How a library reads an operand: `batch` matrices of `rows × cols`
/// elements in row-major order, rows `ld` elements apart and matrices
/// `stride`, from element `offset` on. With `trans` it is the transpose of
/// what the product multiplies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Matrix {
    pub(super) offset: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) ld: usize,
    pub(super) stride: usize,
    pub(super) trans: bool,
}

/// `batch` products of an `m × k` and a `k × n` matrix, into adjacent
/// results in row-major order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Gemm {
    pub(super) a: Matrix,
    pub(super) b: Matrix,
    /// The element of the result that the first product starts at.
    pub(super) to: usize,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) batch: usize,
    /// Which of the result and the operands are of 16 bits, not 32.
    pub(super) half: [bool; 3],
    /// Whether the products are added to what the result holds.
    pub(super) add: bool,
}

impl Gemm {
    /// The multiplications it takes.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(super) fn work(&self) -> usize {
        [self.batch, self.m, self.n, self.k]
            .iter()
            .fold(1, |a: usize, &b| a.saturating_mul(b))
    }

    /// The words of an operand's buffer that a library may touch.
    pub(super) fn need(&self, m: &Matrix) -> usize {
        m.offset + (self.batch - 1) * m.stride + m.rows * m.ld
    }

    /// How a library reads the product `k`, or `None` if it cannot: with
    /// a reversed operand, more than one dimension of batches that do not
    /// merge, matrices that overlap or rows that are not evenly spaced.
    pub(super) fn plan(k: &Kernel) -> Option<Self> {
        let (KernelOp::MatMul, [va, vb]) = (&k.op, k.views.as_slice()) else {
            return None;
        };
        let r = va.shape.rank();
        let (mut m, kk, n) = (va.shape[r - 2], va.shape[r - 1], vb.shape[r - 1]);
        if m == 0 || n == 0 || kk == 0 {
            return None;
        }
        let lead = Walk::new(
            &va.shape.as_slice()[..r - 2],
            &[(va.offset, &va.strides), (vb.offset, &vb.strides)],
        );
        let (mut rows, mut batch, mut strides) = (va.strides[r - 2], 1, [0; 2]);
        match lead.shape.as_slice() {
            [] => {}
            [b] if lead.views[1].1[0] == 0 => {
                // One right operand for all: the batches of the left one
                // are rows of a single product, if they are spaced alike.
                let v = Walk::new(&[*b, m], &[(0, &[lead.views[0].1[0], rows])]);
                if v.shape.len() > 1 {
                    return None;
                }
                m *= b;
                rows = v.views[0].1.first().copied().unwrap_or(0);
            }
            [b] => {
                batch = *b;
                strides = [lead.views[0].1[0], lead.views[1].1[0]];
            }
            _ => return None,
        }
        let mut a = layout(m, kk, rows, va.strides[r - 1], va.offset)?;
        let mut b = layout(kk, n, vb.strides[r - 2], vb.strides[r - 1], vb.offset)?;
        for (x, s) in [&mut a, &mut b].into_iter().zip(strides) {
            let size = x.rows.checked_mul(x.ld)?;
            x.stride = if batch == 1 {
                size
            } else {
                usize::try_from(s).ok()?
            };
            if x.stride != 0 && x.stride < size {
                return None;
            }
        }
        let fits = [m, n, kk, batch, a.ld, b.ld];
        fits.iter()
            .all(|&v| i32::try_from(v).is_ok())
            .then_some(Self {
                a,
                b,
                to: 0,
                m,
                n,
                k: kk,
                batch,
                half: [false; 3],
                add: false,
            })
    }
}

/// Evenly spaced rows of adjacent elements, or the transpose of such.
fn layout(rows: usize, cols: usize, sr: isize, sc: isize, offset: usize) -> Option<Matrix> {
    let of = |rows: usize, cols: usize, sr: isize, sc: isize, trans| {
        let ld = if rows == 1 {
            cols
        } else {
            usize::try_from(sr).ok()?
        };
        ((cols == 1 || sc == 1) && ld >= cols).then_some(Matrix {
            offset,
            rows,
            cols,
            ld,
            stride: 0,
            trans,
        })
    };
    of(rows, cols, sr, sc, false).or_else(|| of(cols, rows, sc, sr, true))
}
