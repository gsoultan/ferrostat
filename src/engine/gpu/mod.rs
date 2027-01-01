//! GPUs: CUDA, ROCm and Metal devices.
//!
//! A kernel of the engine becomes source in the language of the device
//! ([`gen`]), which its driver compiles once, or a product of the vendor's
//! library. What it compiled is found again by the kernel's number, so that
//! the steps after the first only write their constants into it. Kernels
//! without source run on the CPU, on copies.
//!
//! No library is linked: the drivers are loaded when a device is asked
//! for, and a program that uses none runs where there are none.

mod attention;
mod cores;
#[cfg(target_os = "linux")]
mod cu;
mod dialect;
mod gemm;
mod gen;
mod lines;
mod mem;
#[cfg(target_os = "macos")]
mod metal;
mod nets;
mod pictures;
#[cfg(test)]
mod tests;
mod text;
mod tiled;
mod trees;
mod whole;

pub(super) use mem::Mem;
#[cfg(test)]
pub(crate) use nets::{school, school_names, tensor_cores};
pub(crate) use nets::{
    Enter as NetEnter, Goal as NetGoal, Marks as NetMarks, Nets, Plan as NetPlan,
    Rates as NetRates, Ways as NetWays, KNOTS,
};
#[cfg(test)]
pub(crate) use pictures::{pupils, seers, twins};
pub(crate) use pictures::{
    takes_pictures, Layer as PictureLayer, Pixels, Plan as PicturePlan, Pupil,
    Rates as PictureRates, Seer, Take, Weights as PictureWeights, SHARD as PICTURE_SHARD,
};
pub(crate) use trees::{
    Forge, Grad, Grown, LeafSums, Plan as TreePlan, Values, BATCH, MAX_DEPTH, MOST as PAIRED,
};

use super::backend::{Arg, Back, Backend, Buf, Cpu, Kernel, KernelOp};
use super::eval::{EOp, Src, MAX_OUTS};
use super::graph::DType;
use super::half::words;
use super::view::View;
use super::whole::Whole;
use crate::error::{Result, StatError};
use crate::tensor::quant::QType;
use dialect::{Dialect, Ty};
use gemm::Gemm;
use gen::{Slot, ERR_DIVIDE, ERR_INDEX};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

/// Where an [`Engine`](super::Engine) computes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Device {
    /// The processor.
    #[default]
    Cpu,
    /// An NVIDIA GPU, by its number. It takes Linux, a driver, and NVRTC of
    /// CUDA 12; cuBLAS is used if it is there.
    Cuda(usize),
    /// An AMD GPU, by its number. It takes Linux and ROCm 5 or later;
    /// hipBLAS is used if it is there.
    Rocm(usize),
    /// The GPU of a Mac.
    Metal,
}

/// A device and the libraries that drive it. Its work runs in the order it
/// was asked for.
///
/// The methods that take addresses are unsafe: they must come from
/// [`alloc`](Driver::alloc), not be freed, and have room for what is copied
/// or what the kernel touches.
#[allow(unsafe_code)]
trait Driver: Send + Sync {
    fn dialect(&self) -> Dialect;
    fn alloc(&self, bytes: usize) -> Result<u64>;
    unsafe fn free(&self, ptr: u64);
    /// Copies `from` to the bytes of `to` from `at`, once no kernel queued so
    /// far uses `to`; `from` may be gone once this returns.
    unsafe fn upload(&self, to: u64, at: usize, from: &[u8]) -> Result<()>;
    /// Waits for the kernels queued so far that use `from`, and copies it.
    unsafe fn download(&self, to: &mut [f32], from: u64) -> Result<()>;
    /// The kernel of a source, compiled the first time.
    fn compile(&self, src: &str) -> Result<u64>;
    /// Runs a kernel in that many groups of `threads` threads.
    unsafe fn launch(
        &self,
        kernel: u64,
        groups: u32,
        threads: usize,
        bufs: &[u64],
        params: &[i32],
        errors: u64,
    ) -> Result<()>;
    /// How many processors it has that multiply small matrices of 16 bits, as
    /// NVIDIA's have since Ampere.
    fn cores(&self) -> usize {
        0
    }
    /// Whether these also multiply numbers of 8 bits with a point, as NVIDIA's do
    /// since Ada and Hopper.
    fn bytes(&self) -> bool {
        false
    }
    /// Whether the vendor's library does a product faster than a kernel.
    fn library(&self, g: &Gemm) -> bool;
    /// Computes `g` into the first of `bufs`.
    unsafe fn product(&self, g: &Gemm, bufs: [u64; 3]) -> Result<()>;
    /// Where its time went since this was last asked, if it has a clock.
    fn clock(&self) -> Option<String> {
        None
    }
}

const SHORT: StatError = StatError::InvalidParameter("kernel input missing");

type Opened = Vec<(Device, Arc<dyn Driver>)>;
/// The devices in use. Engines on one device share its driver.
static OPENED: Mutex<Opened> = Mutex::new(Vec::new());

/// The device of engines that are not told one, unless it is the CPU.
static DEFAULT: RwLock<Option<(Device, Arc<dyn Driver>)>> = RwLock::new(None);

/// Makes `device` the one of every engine and model made from now on that
/// is not told another. Returns the one it was. Those that exist stay where
/// they are.
///
/// ```no_run
/// use ferrostat::engine::{set_default_device, Device};
/// use ferrostat::llm::Pretrained;
///
/// # fn main() -> ferrostat::Result<()> {
/// set_default_device(Device::Cuda(0))?;
/// let llm = Pretrained::open("model.mim")?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`Engine::on`](super::Engine::on). The default is then as it was.
pub fn set_default_device(device: Device) -> Result<Device> {
    let new = match device {
        Device::Cpu => None,
        d => Some((d, opened(d)?)),
    };
    let mut now = DEFAULT.write().unwrap_or_else(PoisonError::into_inner);
    let old = std::mem::replace(&mut *now, new);
    Ok(old.map_or(Device::Cpu, |d| d.0))
}

/// The device of engines that are not told one: the CPU, unless
/// [`set_default_device`] was called.
#[must_use]
pub fn default_device() -> Device {
    let now = DEFAULT.read().unwrap_or_else(PoisonError::into_inner);
    now.as_ref().map_or(Device::Cpu, |d| d.0)
}

/// Where the time of `device` went since this was last asked, kernel by kernel,
/// to find out what to make faster: how long each took, how often it ran, and the
/// first words of its body. Only CUDA and ROCm devices tell, and only if the
/// environment had the variable `FERROSTAT_CLOCK` when the device was first used,
/// for keeping the times costs some. If it was `each`, the last launches follow one
/// by one.
///
/// ```no_run
/// use ferrostat::engine::{device_clock, Device};
///
/// if let Some(times) = device_clock(Device::Cuda(0)) {
///     eprintln!("{times}");
/// }
/// ```
#[must_use]
pub fn device_clock(device: Device) -> Option<String> {
    let all = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    all.iter().find(|d| d.0 == device)?.1.clock()
}

/// The backend for the default device.
pub(super) fn default() -> Back {
    match &*DEFAULT.read().unwrap_or_else(PoisonError::into_inner) {
        None => Back::Cpu(Cpu),
        Some((d, dev)) => Gpu::back(*d, Arc::clone(dev)),
    }
}

/// The backend for a device.
pub(super) fn open(device: Device) -> Result<Back> {
    match device {
        Device::Cpu => Ok(Back::Cpu(Cpu)),
        d => Ok(Gpu::back(d, opened(d)?)),
    }
}

impl Device {
    /// Whether the system has it.
    pub(crate) fn check(self) -> Result<()> {
        if self != Self::Cpu {
            opened(self)?;
        }
        Ok(())
    }
}

fn opened(device: Device) -> Result<Arc<dyn Driver>> {
    let mut all = OPENED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(d) = all.iter().find(|d| d.0 == device) {
        return Ok(Arc::clone(&d.1));
    }
    let d = driver(device)?;
    all.push((device, Arc::clone(&d)));
    Ok(d)
}

fn driver(device: Device) -> Result<Arc<dyn Driver>> {
    match device {
        #[cfg(target_os = "linux")]
        Device::Cuda(n) => Ok(Arc::new(cu::Cu::cuda(n)?)),
        #[cfg(target_os = "linux")]
        Device::Rocm(n) => Ok(Arc::new(cu::Cu::rocm(n)?)),
        #[cfg(target_os = "macos")]
        Device::Metal => Ok(Arc::new(metal::Metal::new()?)),
        _ => Err(StatError::Unsupported(
            "this system has no such kind of device",
        )),
    }
}

/// A kernel as the device runs it.
enum Run {
    Launch {
        kernel: u64,
        groups: u32,
        params: Vec<i32>,
        args: Vec<(usize, usize)>,
        /// The buffers, and the words of each that it may touch.
        bufs: Vec<(Slot, usize)>,
        fails: bool,
    },
    Product(Box<Gemm>, [usize; 3]),
}

#[derive(Default)]
struct State {
    /// What each kernel runs as, by its number; `None` for the CPU.
    plans: HashMap<u64, Option<Vec<Run>>>,
    /// Whether kernels that can fail have run since the last look.
    pending: bool,
    consts: Vec<u32>,
    ptrs: Vec<u64>,
}

/// The most kernels remembered; more are of plans long gone.
const MAX_KERNELS: usize = 1 << 16;

/// The backend of a GPU.
pub(super) struct Gpu {
    device: Device,
    dev: Arc<dyn Driver>,
    /// The word where kernels report errors, once there are kernels.
    errors: OnceLock<Mem>,
    state: Mutex<State>,
}

impl Gpu {
    fn back(device: Device, dev: Arc<dyn Driver>) -> Back {
        Back::Gpu(Box::new(Self {
            device,
            dev,
            errors: OnceLock::new(),
            state: Mutex::default(),
        }))
    }

    /// The same device, for another engine.
    pub(super) fn beside(&self) -> Back {
        Self::back(self.device, Arc::clone(&self.dev))
    }

    fn errors(&self) -> Result<&Mem> {
        if let Some(e) = self.errors.get() {
            return Ok(e);
        }
        let mut e = Mem::new(&self.dev, 1)?;
        e.write(&[0; 4])?;
        Ok(self.errors.get_or_init(|| e))
    }

    pub(super) fn device(&self) -> Device {
        self.device
    }

    /// Compiles `k`.
    fn plan(&self, k: &Kernel, outs: &[Buf], ins: &[Arg<'_, Buf>]) -> Result<Option<Vec<Run>>> {
        let reach = |slot: Slot, t: Ty| match slot {
            Slot::Out(_) => match (&k.op, t) {
                (KernelOp::Put { of, .. }, _) => words(*of, k.shape.numel()),
                (_, Ty::Bf | Ty::Half) => k.shape.numel().div_ceil(2),
                _ => k.shape.numel(),
            },
            Slot::In(i) => k.views.get(i).map_or(0, |v| extent(kind(k, i), v)),
        };
        if let Some(g) = Gemm::plan(k) {
            let need = [k.shape.numel(), g.need(&g.a), g.need(&g.b)];
            // Whole rows of a slice may pass the end of the buffer.
            let have = |i: usize| matches!(ins.get(i), Some(Ok(b)) if Cpu::len(b) >= need[i + 1]);
            if have(0) && have(1) && self.dev.library(&g) {
                return Ok(Some(vec![Run::Product(Box::new(g), need)]));
            }
        }
        let alias: Vec<Option<u8>> = ins.iter().map(|a| a.err()).collect();
        let Some(launches) = gen::plan(self.dev.dialect(), k, outs.len(), &alias) else {
            #[cfg(test)]
            tests::ON_CPU.set(tests::ON_CPU.get() + 1);
            return Ok(None);
        };
        let mut runs = Vec::with_capacity(launches.len());
        for l in launches {
            runs.push(Run::Launch {
                kernel: self.dev.compile(&l.src)?,
                groups: l.groups,
                bufs: (l.bufs.iter().zip(&l.types))
                    .map(|(&s, &t)| (s, reach(s, t)))
                    .collect(),
                params: l.params,
                args: l.args,
                fails: l.fails,
            });
        }
        Ok(Some(runs))
    }
}

/// What the elements of input `i` are.
fn kind(k: &Kernel, i: usize) -> DType {
    let half = |h: Option<bool>| match h {
        None => DType::F32,
        Some(true) => DType::BF16,
        Some(false) => DType::F16,
    };
    match (&k.op, i) {
        (KernelOp::Fused { code, .. }, _) => (code.iter())
            .find_map(|c| match (c.op, c.a) {
                (EOp::LoadB, Src::In(a)) if usize::from(a) == i => Some(DType::BF16),
                (EOp::LoadH, Src::In(a)) if usize::from(a) == i => Some(DType::F16),
                _ => None,
            })
            .unwrap_or(DType::F32),
        (KernelOp::HMatMul(t), 1)
        | (KernelOp::Gather { from: t, .. } | KernelOp::Take { from: t, .. }, 0)
        | (KernelOp::Put { of: t, .. }, 0 | 2) => *t,
        (KernelOp::QMatMul(q, _), 1) | (KernelOp::Decode(q), 0) => DType::Quant(*q),
        (
            KernelOp::Whole {
                op: Whole::Attention(a),
                ..
            },
            1 | 2,
        ) => half(a.half),
        _ => DType::F32,
    }
}

/// The words of a buffer that a view of elements of `t` reaches.
fn extent(t: DType, v: &View) -> usize {
    if v.shape.numel() == 0 {
        return 0;
    }
    let far: usize = (v.shape.as_slice().iter().zip(&v.strides))
        .map(|(&n, &s)| (n - 1).saturating_mul(usize::try_from(s).unwrap_or(0)))
        .fold(v.offset + 1, usize::saturating_add);
    if let DType::Quant(q) = t {
        let blocks = |q: QType| far.div_ceil(q.block_size()) * q.block_bytes();
        return blocks(q).div_ceil(4);
    }
    words(t, far)
}

impl Run {
    /// Puts the addresses of the buffers in `ptrs`, or returns false if one
    /// is too small.
    fn bind(&self, outs: &mut [Buf], ins: &[Arg<'_, Buf>], ptrs: &mut Vec<u64>) -> Result<bool> {
        ptrs.clear();
        let mut one = |slot: Slot, need: usize| -> Result<bool> {
            let (ptr, have) = match slot {
                Slot::Out(o) => match outs.get_mut(o) {
                    Some(Buf::Gpu(m)) => (m.written(), m.words()),
                    _ => return Err(SHORT),
                },
                Slot::In(i) => match ins.get(i) {
                    Some(Ok(Buf::Gpu(m))) => (m.device()?, m.words()),
                    _ => return Err(SHORT),
                },
            };
            ptrs.push(ptr);
            Ok(have >= need)
        };
        match self {
            Run::Launch { bufs, .. } => {
                for &(s, need) in bufs {
                    if !one(s, need)? {
                        return Ok(false);
                    }
                }
            }
            Run::Product(_, need) => {
                for (s, &n) in [Slot::Out(0), Slot::In(0), Slot::In(1)]
                    .into_iter()
                    .zip(need)
                {
                    if !one(s, n)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

impl Backend for Gpu {
    type Buffer = Buf;

    fn alloc(&self, n: usize) -> Result<Buf> {
        Ok(Buf::Gpu(Box::new(Mem::new(&self.dev, n)?)))
    }

    fn len(b: &Buf) -> usize {
        Cpu::len(b)
    }

    fn run(
        &self,
        k: &Kernel,
        outs: &mut [Buf; MAX_OUTS],
        n_outs: usize,
        ins: &[Arg<'_, Buf>],
    ) -> Result<()> {
        if k.shape.numel() == 0 {
            return Ok(());
        }
        let state = &mut *self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let outs_ = &mut outs[..n_outs];
        // Memory that is read and written must hold what the CPU put there.
        for a in ins {
            if let Err(o) = a {
                if let Some(Buf::Gpu(m)) = outs_.get(usize::from(*o)) {
                    m.device()?;
                }
            }
        }
        if state.plans.len() >= MAX_KERNELS {
            state.plans.clear();
        }
        state.consts.clear();
        gen::constants(k, |c| state.consts.push(c));
        for again in [false, true] {
            if again || !state.plans.contains_key(&k.id) {
                let p = self.plan(k, outs_, ins)?;
                state.plans.insert(k.id, p);
            }
            let Some(Some(runs)) = state.plans.get_mut(&k.id) else {
                break;
            };
            let mut fits = true;
            for r in runs.iter_mut() {
                fits = r.bind(outs_, ins, &mut state.ptrs)?;
                if !fits {
                    break;
                }
                match r {
                    Run::Launch {
                        kernel,
                        groups,
                        params,
                        args,
                        fails,
                        ..
                    } => {
                        for &mut (p, c) in args {
                            if let (Some(p), Some(c)) = (params.get_mut(p), state.consts.get(c)) {
                                *p = c.cast_signed();
                            }
                        }
                        if *groups > 0 {
                            state.pending |= *fails;
                            let (dev, errors) = (&*self.dev, self.errors()?);
                            mem::launch(dev, *kernel, *groups, &state.ptrs, params, errors)?;
                        }
                    }
                    Run::Product(g, _) => {
                        let p = &state.ptrs;
                        mem::product(&*self.dev, g, [p[0], p[1], p[2]])?;
                    }
                }
            }
            if fits {
                return Ok(());
            }
            if again {
                return Err(SHORT);
            }
        }
        // On the CPU: a kernel without source.
        for a in ins {
            match a {
                Ok(Buf::Gpu(m)) => {
                    m.host()?;
                }
                Err(o) => {
                    if let Some(Buf::Gpu(m)) = outs_.get(usize::from(*o)) {
                        m.host()?;
                    }
                }
                Ok(_) => {}
            }
        }
        Cpu.run(k, outs, n_outs, ins)
    }

    fn settle(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !std::mem::take(&mut state.pending) {
            return Ok(());
        }
        let word = self.errors()?.look()?;
        if word & ERR_DIVIDE != 0 {
            return Err(super::backend::DIVIDE);
        }
        if word & ERR_INDEX != 0 {
            return Err(super::backend::INDEX);
        }
        Ok(())
    }
}
