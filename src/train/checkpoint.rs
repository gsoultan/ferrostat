//! The file of a [`Trainer`](super::Trainer), all little-endian: `MAGIC`;
//! the epochs and steps done, the learning rate, the optimizer's method and
//! product of momenta, the scale of the loss and the steps that went well,
//! the best value monitored and the epochs since then; the number of
//! parameters and, for each, its dimensions, its values and the two buffers
//! of the optimizer; the statistics of batch normalizations; the
//! generators; and last the CRC-32 of everything before.

use super::{Progress, States};
use crate::codec::crc32;
use crate::error::{Result, StatError};
use crate::nn::optim::Optimizer;
use crate::nn::Module;
use crate::tensor::Tape;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: [u8; 8] = *b"FSTRAIN\x01";
const NAME: &str = "checkpoint.fst";
/// Bytes on their way at once.
const PART: usize = 1 << 16;

const OTHER: StatError =
    StatError::InvalidParameter("the checkpoint is of another network or optimizer");
const DAMAGED: StatError = StatError::InvalidParameter("the checkpoint is damaged");

struct Out {
    to: BufWriter<File>,
    crc: u32,
}

impl Out {
    fn bytes(&mut self, b: &[u8]) -> Result<()> {
        self.crc = crc32(self.crc, b);
        Ok(self.to.write_all(b)?)
    }

    fn int(&mut self, v: usize) -> Result<()> {
        self.bytes(&(v as u64).to_le_bytes())
    }

    fn float(&mut self, v: f64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    fn floats(&mut self, v: &[f32]) -> Result<()> {
        let mut buf = [0u8; 4096];
        for v in v.chunks(buf.len() / 4) {
            for (b, v) in buf.as_chunks_mut::<4>().0.iter_mut().zip(v) {
                *b = v.to_le_bytes();
            }
            self.bytes(&buf[..4 * v.len()])?;
        }
        Ok(())
    }
}

/// Replaces the checkpoint in `dir`.
pub(super) fn save(
    dir: &Path,
    tape: &Tape<f32>,
    opt: &Optimizer<f32>,
    states: &States,
    at: &Progress,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let new = dir.join(".checkpoint.new");
    let r = write(&new, tape, opt, states, at).and_then(|()| {
        std::fs::rename(&new, dir.join(NAME))?;
        // The new name must reach the disk too, where that can be asked.
        if cfg!(unix) {
            File::open(dir)?.sync_all()?;
        }
        Ok(())
    });
    if r.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    r
}

fn write(
    path: &Path,
    tape: &Tape<f32>,
    opt: &Optimizer<f32>,
    states: &States,
    at: &Progress,
) -> Result<()> {
    let mut o = Out {
        to: BufWriter::with_capacity(PART, File::create(path)?),
        crc: 0,
    };
    let (kind, steps, mu, slots) = opt.state();
    o.bytes(&MAGIC)?;
    o.int(at.epochs)?;
    o.bytes(&steps.to_le_bytes())?;
    o.float(opt.lr())?;
    o.bytes(&[kind])?;
    o.float(mu)?;
    o.float(at.scale.unwrap_or(0.0))?;
    o.bytes(&at.fine.to_le_bytes())?;
    o.float(at.best)?;
    o.int(at.since)?;
    o.int(tape.n_params())?;
    for p in tape.params() {
        let t = tape.value(p)?;
        o.int(t.dims().len())?;
        for &d in t.dims() {
            o.int(d)?;
        }
        o.floats(t.data())?;
        let none = (Vec::new(), Vec::new());
        let (a, b) = slots.get(p.index()).unwrap_or(&none);
        for s in [a, b] {
            o.int(s.len())?;
            o.floats(s)?;
        }
    }
    o.int(states.norms.len())?;
    for &c in &states.norms {
        o.int(c)?;
    }
    for &v in &states.stats {
        o.float(v)?;
    }
    o.int(states.rngs.len())?;
    for &(s, n) in &states.rngs {
        for v in s {
            o.bytes(&v.to_le_bytes())?;
        }
        o.bytes(&[u8::from(n.is_some())])?;
        o.float(n.unwrap_or(0.0))?;
    }
    let crc = o.crc;
    o.to.write_all(&crc.to_le_bytes())?;
    let f =
        o.to.into_inner()
            .map_err(|e| StatError::Io(e.error().kind()))?;
    Ok(f.sync_all()?)
}

struct In(BufReader<File>);

impl In {
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.0.read_exact(&mut b)?;
        Ok(b)
    }

    fn word(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn float(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    /// Whether the next number is `want`.
    fn expect(&mut self, want: usize) -> Result<()> {
        if self.word()? == want as u64 {
            Ok(())
        } else {
            Err(OTHER)
        }
    }

    /// Reads values, or passes over them.
    fn floats(&mut self, n: usize, to: Option<&mut [f32]>) -> Result<()> {
        let Some(to) = to else {
            let n = i64::try_from(n * 4).map_err(|_| DAMAGED)?;
            return Ok(self.0.seek_relative(n)?);
        };
        let mut buf = [0u8; 4096];
        for v in to.chunks_mut(buf.len() / 4) {
            let b = &mut buf[..4 * v.len()];
            self.0.read_exact(b)?;
            for (v, b) in v.iter_mut().zip(b.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*b);
            }
        }
        Ok(())
    }
}

/// Reads the checkpoint in `dir`, if there is one. Nothing changes if it
/// is damaged or does not fit.
pub(super) fn load(
    dir: &Path,
    net: &mut (impl Module<f32> + ?Sized),
    tape: &mut Tape<f32>,
    opt: &mut Optimizer<f32>,
    states: &mut States,
) -> Result<Option<Progress>> {
    let mut f = match File::open(dir.join(NAME)) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        f => f?,
    };
    intact(&mut f)?;
    let mut found = states.clone();
    let mut read = |f: &mut File, apply| {
        f.seek(SeekFrom::Start(0))?;
        let mut i = In(BufReader::with_capacity(PART, f.try_clone()?));
        parse(&mut i, tape, opt, &mut found, apply).map_err(|e| match e {
            StatError::Io(ErrorKind::UnexpectedEof) => DAMAGED,
            e => e,
        })
    };
    read(&mut f, false)?;
    let at = read(&mut f, true)?;
    *states = found;
    states.put(net, 0);
    Ok(Some(at))
}

/// Checks the CRC of the file.
fn intact(f: &mut File) -> Result<()> {
    let len = f.metadata()?.len();
    let mut left = len.checked_sub(4).ok_or(DAMAGED)?;
    let mut buf = vec![0; PART];
    let mut crc = 0;
    while left > 0 {
        let n = left.min(PART as u64) as usize;
        f.read_exact(&mut buf[..n])?;
        crc = crc32(crc, &buf[..n]);
        left -= n as u64;
    }
    let mut want = [0; 4];
    f.read_exact(&mut want)?;
    if crc == u32::from_le_bytes(want) {
        Ok(())
    } else {
        Err(DAMAGED)
    }
}

/// Reads a file, and puts what is in it in place if `apply`, or else only
/// checks that it fits.
fn parse(
    i: &mut In,
    tape: &mut Tape<f32>,
    opt: &mut Optimizer<f32>,
    states: &mut States,
    apply: bool,
) -> Result<Progress> {
    if i.array()? != MAGIC {
        return Err(DAMAGED);
    }
    let epochs = usize::try_from(i.word()?).map_err(|_| DAMAGED)?;
    let steps = i.word()?;
    let lr = i.float()?;
    if i.array()? != [opt.state().0] {
        return Err(OTHER);
    }
    let mu = i.float()?;
    let scale = Some(i.float()?).filter(|&s| s > 0.0);
    let fine = i.word()?;
    let best = i.float()?;
    let since = usize::try_from(i.word()?).map_err(|_| DAMAGED)?;
    let n = tape.n_params();
    i.expect(n)?;
    if apply {
        opt.set_lr(lr);
        opt.state_mut(steps, mu, n);
    }
    for k in 0..n {
        let p = crate::tensor::Var::from_index(k);
        let shape = tape.value(p)?.shape();
        i.expect(shape.ndim())?;
        for &d in shape.dims() {
            i.expect(d)?;
        }
        let len = shape.numel();
        let to = if apply {
            Some(tape.param_mut(p)?.0)
        } else {
            None
        };
        i.floats(len, to)?;
        for which in 0..2 {
            let have = i.word()?;
            if have != 0 && have != len as u64 {
                return Err(DAMAGED);
            }
            let have = have as usize;
            if !apply {
                i.floats(have, None)?;
                continue;
            }
            if let Some((a, b)) = opt.state_mut(steps, mu, n).get_mut(k) {
                let s = if which == 0 { a } else { b };
                s.clear();
                s.try_reserve_exact(have)
                    .map_err(|_| crate::codec::MEMORY)?;
                s.resize(have, 0.0);
                i.floats(have, Some(s))?;
            }
        }
    }
    i.expect(states.norms.len())?;
    for &c in &states.norms {
        i.expect(c)?;
    }
    for v in &mut states.stats {
        *v = i.float()?;
    }
    i.expect(states.rngs.len())?;
    for (s, n) in &mut states.rngs {
        for v in s {
            *v = i.word()?;
        }
        let cached = i.array()? == [1];
        let v = i.float()?;
        *n = cached.then_some(v);
    }
    Ok(Progress {
        epochs,
        scale,
        fine,
        best,
        since,
    })
}
