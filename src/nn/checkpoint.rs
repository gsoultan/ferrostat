//! Saving and loading a tape's parameters.
//!
//! The format is little-endian: the magic `FSTNN\0\0\1`, the value width
//! in bytes (4 or 8, one byte), the parameter count (`u64`), then for
//! each parameter its dimension count (one byte), its dimensions (`u64`
//! each) and its values. Loading checks every header field against the
//! tape before reading values, so a damaged or foreign file is an error
//! and never a large allocation.

use std::io::{Read, Write};

use crate::error::{Result, StatError};
use crate::tensor::{Float, Tape, Var};

const MAGIC: [u8; 8] = *b"FSTNN\0\0\x01";

fn io(_: std::io::Error) -> StatError {
    StatError::InvalidParameter("checkpoint i/o failed")
}

fn corrupt() -> StatError {
    StatError::InvalidParameter("checkpoint does not match this network")
}

fn width<T: Float>() -> usize {
    std::mem::size_of::<T>()
}

/// Writes every parameter of `tape` (trainable or frozen) to `w`.
pub fn save<T: Float, W: Write>(tape: &Tape<T>, w: &mut W) -> Result<()> {
    let all: Vec<Var> = tape.params().collect();
    save_params(tape, &all, w)
}

/// Writes parameters `params` of `tape`, in that order, to `w` (an
/// adapter's, say).
pub fn save_params<T: Float, W: Write>(tape: &Tape<T>, params: &[Var], w: &mut W) -> Result<()> {
    let wd = width::<T>();
    w.write_all(&MAGIC).map_err(io)?;
    w.write_all(&[wd as u8]).map_err(io)?;
    w.write_all(&(params.len() as u64).to_le_bytes())
        .map_err(io)?;
    for &p in params {
        let t = tape.value(p)?;
        let dims = t.dims();
        w.write_all(&[dims.len() as u8]).map_err(io)?;
        for &d in dims {
            w.write_all(&(d as u64).to_le_bytes()).map_err(io)?;
        }
        let mut buf = [0u8; 8 * 64];
        for chunk in t.data().chunks(64) {
            let mut n = 0;
            for &v in chunk {
                if wd == 4 {
                    buf[n..n + 4].copy_from_slice(&(v.to_f64() as f32).to_le_bytes());
                } else {
                    buf[n..n + 8].copy_from_slice(&v.to_f64().to_le_bytes());
                }
                n += wd;
            }
            w.write_all(&buf[..n]).map_err(io)?;
        }
    }
    w.flush().map_err(io)
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io)?;
    Ok(u64::from_le_bytes(b))
}

/// Reads parameters written by [`save`] into `tape`, whose parameters
/// must have the same count, order, shapes and value width. Values are
/// checked to be finite. On error the parameters may be partly loaded.
pub fn load<T: Float, R: Read>(tape: &mut Tape<T>, r: &mut R) -> Result<()> {
    let all: Vec<Var> = (0..tape.n_params()).map(Var::from_index).collect();
    load_params(tape, &all, r)
}

/// Reads parameters written by [`save_params`] into `params` of `tape`,
/// which must match them in count, order, shapes and value width.
pub fn load_params<T: Float, R: Read>(tape: &mut Tape<T>, params: &[Var], r: &mut R) -> Result<()> {
    let wd = width::<T>();
    let mut head = [0u8; 9];
    r.read_exact(&mut head).map_err(io)?;
    if head[..8] != MAGIC || usize::from(head[8]) != wd {
        return Err(corrupt());
    }
    if read_u64(r)? != params.len() as u64 {
        return Err(corrupt());
    }
    for &p in params {
        if !tape.is_param(p) {
            return Err(StatError::InvalidParameter("not a parameter"));
        }
        let mut nd = [0u8; 1];
        r.read_exact(&mut nd).map_err(io)?;
        {
            let dims = tape.value(p)?.dims();
            if usize::from(nd[0]) != dims.len() {
                return Err(corrupt());
            }
            for &d in dims {
                if read_u64(r)? != d as u64 {
                    return Err(corrupt());
                }
            }
        }
        let (vals, _) = tape.param_mut(p)?;
        let mut buf = [0u8; 8 * 64];
        for chunk in vals.chunks_mut(64) {
            let n = chunk.len() * wd;
            r.read_exact(&mut buf[..n]).map_err(io)?;
            for (v, b) in chunk.iter_mut().zip(buf[..n].chunks_exact(wd)) {
                let x = if wd == 4 {
                    f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                } else {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                };
                if !x.is_finite() {
                    return Err(StatError::NaNInput);
                }
                *v = T::from_f64(x);
            }
        }
    }
    Ok(())
}
