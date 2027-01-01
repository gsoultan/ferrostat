//! CUDA and ROCm devices, through their drivers.
//!
//! HIP has the functions of CUDA under other names, so that one driver
//! runs both. The libraries are loaded with `dlopen` when a device is first
//! asked for, and stay loaded.
//!
//! `unsafe` is used to load and to call them. Their functions have the
//! types that `cuda.h`, `nvrtc.h`, `cublas_v2.h`, `hip_runtime_api.h`,
//! `hiprtc.h` and `hipblas.h` declare.
#![allow(unsafe_code)]

use super::dialect::{Dialect, Lang, GROUP};
use super::gemm::{Gemm, Matrix};
use super::gen::numbered;
use super::Driver;
use crate::error::{Result, StatError};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

mod clock;
use clock::Clock;

type Handle = *mut c_void;

const fn missing(why: &'static str) -> StatError {
    StatError::Unsupported(why)
}

// --- Libraries ---

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(lib: Handle, name: *const c_char) -> *mut c_void;
}

/// A loaded library, which is never closed.
#[derive(Clone, Copy)]
struct Library(Handle);

impl Library {
    /// The first of these that there is. The variable `var` names another.
    fn open(var: &str, names: &[&CStr]) -> Option<Self> {
        const NOW: c_int = 2;
        const GLOBAL: c_int = 0x100;
        // SAFETY: the name is a string that ends in a NUL, and loading a
        // vendor's library runs its constructors, as linking it would.
        let load = |name: &CStr| unsafe { dlopen(name.as_ptr(), NOW | GLOBAL) };
        let lib = match std::env::var(var) {
            Ok(path) => load(&CString::new(path).ok()?),
            _ => (names.iter().map(|n| load(n)).find(|l| !l.is_null())).unwrap_or(null_mut()),
        };
        (!lib.is_null()).then_some(Self(lib))
    }

    /// The function of that name.
    ///
    /// # Safety
    ///
    /// `F` must be a pointer to a function of the type it has.
    unsafe fn get<F: Copy>(self, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
        // SAFETY: the library is loaded, and stays so.
        let f = unsafe { dlsym(self.0, name.as_ptr()) };
        // SAFETY: a pointer to a function is as large as one to data
        // wherever `dlsym` exists, and `F` is one, as the caller promises.
        (!f.is_null()).then(|| unsafe { std::mem::transmute_copy(&f) })
    }
}

/// Declares a table of functions, which have two names.
macro_rules! table {
    ($(#[$doc:meta])* $table:ident: $(
        $f:ident, $cuda:literal, $hip:literal, ($($arg:ty),*);
    )*) => {
        $(#[$doc])*
        #[derive(Clone, Copy)]
        struct $table {
            $($f: unsafe extern "C" fn($($arg),*) -> c_int,)*
        }

        impl $table {
            fn load(lib: Library, hip: bool) -> Option<Self> {
                Some(Self {
                    // SAFETY: the types are those of the headers.
                    $($f: unsafe { lib.get(if hip { $hip } else { $cuda })? },)*
                })
            }
        }
    };
}

table! {
    /// The runtime. Addresses of device memory are integers.
    Runtime:
    init, c"cuInit", c"hipInit", (c_uint);
    count, c"cuDeviceGetCount", c"hipGetDeviceCount", (*mut c_int);
    attribute, c"cuDeviceGetAttribute", c"hipDeviceGetAttribute", (*mut c_int, c_int, c_int);
    wait, c"cuStreamSynchronize", c"hipStreamSynchronize", (Handle);
    load, c"cuModuleLoadData", c"hipModuleLoadData", (*mut Handle, *const c_void);
    function, c"cuModuleGetFunction", c"hipModuleGetFunction", (*mut Handle, Handle, *const c_char);
    ability, c"cuFuncGetAttribute", c"hipFuncGetAttribute", (*mut c_int, c_int, Handle);
    launch, c"cuLaunchKernel", c"hipModuleLaunchKernel",
        (Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *const *const c_void, *const Handle);
    alloc, c"cuMemAlloc_v2", c"hipMalloc", (*mut u64, usize);
    free, c"cuMemFree_v2", c"hipFree", (u64);
    up, c"cuMemcpyHtoDAsync_v2", c"hipMemcpyHtoDAsync", (u64, *const c_void, usize, Handle);
    down, c"cuMemcpyDtoHAsync_v2", c"hipMemcpyDtoHAsync", (*mut c_void, u64, usize, Handle);
}

table! {
    /// The compiler.
    Compiler:
    create, c"nvrtcCreateProgram", c"hiprtcCreateProgram",
        (*mut Handle, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char);
    destroy, c"nvrtcDestroyProgram", c"hiprtcDestroyProgram", (*mut Handle);
    compile, c"nvrtcCompileProgram", c"hiprtcCompileProgram", (Handle, c_int, *const *const c_char);
    log_size, c"nvrtcGetProgramLogSize", c"hiprtcGetProgramLogSize", (Handle, *mut usize);
    log, c"nvrtcGetProgramLog", c"hiprtcGetProgramLog", (Handle, *mut c_char);
    // Of CUDA, PTX: machine code of architectures the compiler does not
    // know yet comes from the driver.
    size, c"nvrtcGetPTXSize", c"hiprtcGetCodeSize", (Handle, *mut usize);
    code, c"nvrtcGetPTX", c"hiprtcGetCode", (Handle, *mut c_char);
}

table! {
    /// Matrix products.
    Blas:
    create, c"cublasCreate_v2", c"hipblasCreate", (*mut Handle);
    stream, c"cublasSetStream_v2", c"hipblasSetStream", (Handle, Handle);
    gemm, c"cublasSgemmStridedBatched", c"hipblasSgemmStridedBatched",
        (Handle, c_int, c_int, c_int, c_int, c_int, *const f32, u64, c_int, i64, u64, c_int, i64,
         *const f32, u64, c_int, i64, c_int);
}

table! {
    /// Events: marks in the queue, which tell that the device got there, and when.
    Events:
    create, c"cuEventCreate", c"hipEventCreateWithFlags", (*mut Handle, c_uint);
    record, c"cuEventRecord", c"hipEventRecord", (Handle, Handle);
    query, c"cuEventQuery", c"hipEventQuery", (Handle);
    wait, c"cuEventSynchronize", c"hipEventSynchronize", (Handle);
    elapsed, c"cuEventElapsedTime", c"hipEventElapsedTime", (*mut f32, Handle, Handle);
}

/// Makes the device the one that the calling thread's calls are for.
#[derive(Clone, Copy)]
enum Enter {
    Cuda(unsafe extern "C" fn(Handle) -> c_int, Handle),
    Hip(unsafe extern "C" fn(c_int) -> c_int, c_int),
}

// --- The device ---

pub(super) struct Cu {
    rt: Runtime,
    rtc: Compiler,
    enter: Enter,
    /// The queue of everything the device does.
    stream: Handle,
    blas: Option<(Blas, Handle)>,
    options: Vec<CString>,
    dialect: Dialect,
    /// Its processors, if they multiply small matrices of 16 bits.
    cores: usize,
    /// Whether they also multiply small matrices of 8 bits.
    bytes: bool,
    /// The compiled kernels by source. Also held while compiling: the
    /// compiler of ROCm 5 does not take two programs at once.
    kernels: Mutex<HashMap<String, u64>>,
    /// Held for products: a handle of the library is one thread's at a time.
    products: Mutex<()>,
    /// What waits, without keeping the processor busy.
    mark: Option<(Events, Handle)>,
    /// What keeps the queue short.
    pace: Option<Pace>,
    /// What measures the kernels' times, if it is asked to.
    clock: Option<Clock>,
}

/// Marks in the queue after every so many launches. Whoever launches sleeps at them:
/// with a full queue the driver has the processor turn in circles until there is room.
struct Pace {
    events: Events,
    marks: [Handle; 2],
    launched: Mutex<usize>,
}

impl Pace {
    /// The launches between two marks, of the thousand that a queue takes. They are
    /// more than the device does while a processor wakes up.
    const EVERY: usize = 256;

    /// Counts a launch, and then sleeps, if it is time to, until all before the last
    /// mark but one are done.
    fn step(&self, stream: Handle) -> c_int {
        let mut n = self.launched.lock().unwrap_or_else(PoisonError::into_inner);
        *n = n.wrapping_add(1);
        if !n.is_multiple_of(Self::EVERY) {
            return 0;
        }
        let mark = self.marks[*n / Self::EVERY % 2];
        // SAFETY: the stream and the event are the device's. An event that was never
        // recorded is over.
        unsafe {
            match (self.events.wait)(mark) {
                0 => (self.events.record)(mark, stream),
                r => r,
            }
        }
    }
}

// SAFETY: the handles are of the driver, whose functions may be called
// from any thread; the library's handle is used under a lock.
unsafe impl Send for Cu {}
// SAFETY: as above.
unsafe impl Sync for Cu {}

const FAILED: StatError = StatError::InvalidParameter("the GPU's driver failed");
const FULL: StatError = StatError::InvalidParameter("out of memory");

fn check(r: c_int) -> Result<()> {
    match r {
        0 => Ok(()),
        2 => Err(FULL),
        _ => Err(FAILED),
    }
}

impl Cu {
    pub(super) fn cuda(n: usize) -> Result<Self> {
        const NONE: StatError = missing("no CUDA device: its driver is not installed");
        const RTC: StatError = missing("no CUDA compiler: NVRTC of CUDA 12 is not installed");
        const { assert!(size_of::<Handle>() == 8) };
        let lib = Library::open("FERROSTAT_CUDA", &[c"libcuda.so.1"]).ok_or(NONE)?;
        let rt = Runtime::load(lib, false).ok_or(NONE)?;
        let dev = device(&rt, n)?;
        let rtc = Library::open("FERROSTAT_NVRTC", &[c"libnvrtc.so.12", c"libnvrtc.so"]);
        let rtc = rtc.and_then(|l| Compiler::load(l, false).map(|c| (l, c)));
        let (rtc_lib, rtc) = rtc.ok_or(RTC)?;
        let (mut handle, mut ctx, mut stream) = (0, null_mut(), null_mut());
        // SAFETY: the types are those of `cuda.h`, and what is written to
        // lives through the calls.
        let enter = unsafe {
            type Get = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
            type Retain = unsafe extern "C" fn(*mut Handle, c_int) -> c_int;
            type Stream = unsafe extern "C" fn(*mut Handle, c_uint) -> c_int;
            let get: Get = lib.get(c"cuDeviceGet").ok_or(NONE)?;
            let retain: Retain = lib.get(c"cuDevicePrimaryCtxRetain").ok_or(NONE)?;
            let current = lib.get(c"cuCtxSetCurrent").ok_or(NONE)?;
            let create: Stream = lib.get(c"cuStreamCreate").ok_or(NONE)?;
            check(get(&raw mut handle, dev))?;
            check(retain(&raw mut ctx, handle))?;
            let enter = Enter::Cuda(current, ctx);
            enter.now()?;
            check(create(&raw mut stream, 0))?;
            enter
        };
        // The newest architecture that the compiler knows and the device
        // is not older than.
        const MAJOR: c_int = 75;
        const MINOR: c_int = 76;
        const PROCESSORS: c_int = 16;
        let cc = attribute(&rt, MAJOR, handle)? * 10 + attribute(&rt, MINOR, handle)?;
        // SAFETY: the types are those of `nvrtc.h`, and there is room for
        // as many numbers as it says there are.
        let known = unsafe {
            type Int = unsafe extern "C" fn(*mut c_int) -> c_int;
            let count: Int = rtc_lib.get(c"nvrtcGetNumSupportedArchs").ok_or(RTC)?;
            let archs: Int = rtc_lib.get(c"nvrtcGetSupportedArchs").ok_or(RTC)?;
            let mut n = 0;
            check(count(&raw mut n))?;
            let mut v = vec![0; usize::try_from(n).unwrap_or(0).max(1)];
            check(archs(v.as_mut_ptr()))?;
            v
        };
        let arch = (known.into_iter().filter(|&a| a > 0 && a <= cc).max()).ok_or(missing(
            "the CUDA device is older than its compiler supports",
        ))?;
        let options = [
            format!("--gpu-architecture=compute_{arch}"),
            "--fmad=false".into(),
        ];
        let dialect = Dialect {
            lang: Lang::Cuda,
            wave: 32,
            half: false,
        };
        let blas = Library::open("FERROSTAT_CUBLAS", &[c"libcublas.so.12", c"libcublas.so"]);
        let mut me = Self::with(rt, rtc, enter, stream, lib, blas, &options, dialect)?;
        if arch >= 80 {
            let n = attribute(&me.rt, PROCESSORS, handle)?;
            me.cores = usize::try_from(n).unwrap_or(0);
            me.bytes = arch >= 89;
        }
        Ok(me)
    }

    pub(super) fn rocm(n: usize) -> Result<Self> {
        const NONE: StatError = missing("no ROCm device: the HIP runtime is not installed");
        const RTC: StatError = missing("no HIP compiler: hiprtc is not installed");
        const WAVE: c_int = 87;
        let runtime = [
            c"libamdhip64.so.7",
            c"libamdhip64.so.6",
            c"libamdhip64.so.5",
            c"libamdhip64.so",
        ];
        let lib = Library::open("FERROSTAT_HIP", &runtime).ok_or(NONE)?;
        let rt = Runtime::load(lib, true).ok_or(NONE)?;
        let dev = device(&rt, n)?;
        // ROCm 5 has the compiler in the runtime.
        let names = [
            c"libhiprtc.so.7",
            c"libhiprtc.so.6",
            c"libhiprtc.so",
            c"libamdhip64.so.5",
            c"libamdhip64.so",
        ];
        let rtc = Library::open("FERROSTAT_HIPRTC", &names);
        let rtc = rtc.and_then(|l| Compiler::load(l, true)).ok_or(RTC)?;
        let mut stream = null_mut();
        // SAFETY: the types are those of `hip_runtime_api.h`.
        let enter = unsafe {
            type Stream = unsafe extern "C" fn(*mut Handle) -> c_int;
            let enter = Enter::Hip(lib.get(c"hipSetDevice").ok_or(NONE)?, dev);
            let create: Stream = lib.get(c"hipStreamCreate").ok_or(NONE)?;
            enter.now()?;
            check(create(&raw mut stream))?;
            enter
        };
        let wave = attribute(&rt, WAVE, dev)?;
        let options = [
            format!("--offload-arch={}", architecture(lib, dev, wave)?),
            "-ffp-contract=off".into(),
        ];
        let dialect = Dialect {
            lang: Lang::Hip,
            wave: usize::try_from(wave).unwrap_or(0),
            half: false,
        };
        if !matches!(dialect.wave, 32 | 64) {
            return Err(missing("the ROCm device has unknown wavefronts"));
        }
        let names = [
            c"libhipblas.so.3",
            c"libhipblas.so.2",
            c"libhipblas.so.1",
            c"libhipblas.so.0",
            c"libhipblas.so",
        ];
        let blas = Library::open("FERROSTAT_HIPBLAS", &names);
        Self::with(rt, rtc, enter, stream, lib, blas, &options, dialect)
    }

    #[allow(clippy::too_many_arguments)]
    fn with(
        rt: Runtime,
        rtc: Compiler,
        enter: Enter,
        stream: Handle,
        lib: Library,
        blas: Option<Library>,
        options: &[String],
        dialect: Dialect,
    ) -> Result<Self> {
        /// Whoever waits for it sleeps, and it has no time.
        const SLEEP: c_uint = 1 | 2;
        let mut library = None;
        if let Some(b) = blas.and_then(|l| Blas::load(l, dialect.lang == Lang::Hip)) {
            let mut h = null_mut();
            // SAFETY: the device is current, and `h` is written before it
            // is used. Without the library, kernels compute the products.
            let ok = unsafe { (b.create)(&raw mut h) == 0 && (b.stream)(h, stream) == 0 };
            library = ok.then_some((b, h));
        }
        let events = Events::load(lib, dialect.lang == Lang::Hip);
        let mut marks = [null_mut(); 3];
        // SAFETY: the device is current, and a mark is written before it is used.
        let make = |e: &Events, m: &mut Handle| unsafe { (e.create)(m, SLEEP) == 0 };
        let asleep = events.filter(|e| marks.iter_mut().all(|m| make(e, m)));
        let [mark, marks @ ..] = marks;
        let launched = Mutex::default();
        let pace = |events| Pace {
            events,
            marks,
            launched,
        };
        // Asked for `each`, it also tells of one launch after another.
        let asked = std::env::var_os("FERROSTAT_CLOCK");
        let each = asked.as_ref().is_some_and(|v| v == "each");
        let timed = events.filter(|_| asked.is_some());
        let options = options.iter().map(|o| CString::new(o.as_str()));
        Ok(Self {
            rt,
            rtc,
            enter,
            stream,
            blas: library,
            options: options
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| FAILED)?,
            dialect,
            cores: 0,
            bytes: false,
            kernels: Mutex::default(),
            products: Mutex::default(),
            mark: asleep.map(|e| (e, mark)),
            pace: asleep.map(pace),
            clock: timed.map(|e| Clock::new(e, stream, each)),
        })
    }

    /// The same device, told that it takes Metal's language, with numbers of
    /// 16 bits or without.
    #[cfg(test)]
    pub(super) fn in_metal(mut self, half: bool) -> Self {
        self.dialect = Dialect {
            lang: Lang::Metal,
            wave: 0,
            half,
        };
        (self.blas, self.cores, self.bytes) = (None, 0, false);
        self
    }

    /// Waits until the device has done everything.
    fn wait(&self) -> Result<()> {
        let wait = || check(self.rest());
        match &self.clock {
            Some(c) => c.wait(wait),
            None => wait(),
        }
    }

    /// Most waits are short, so this looks again and again for a while, and only
    /// then sleeps until the device wakes it, which takes a little longer.
    fn rest(&self) -> c_int {
        const LOOK: Duration = Duration::from_micros(50);
        const NOT_YET: c_int = 600;
        // SAFETY: the stream and the event are the device's.
        unsafe {
            let Some((e, mark)) = self.mark else {
                return (self.rt.wait)(self.stream);
            };
            let r = (e.record)(mark, self.stream);
            if r != 0 {
                return r;
            }
            let start = Instant::now();
            loop {
                match (e.query)(mark) {
                    NOT_YET if start.elapsed() < LOOK => std::hint::spin_loop(),
                    NOT_YET => return (e.wait)(mark),
                    r => return r,
                }
            }
        }
    }

    /// Does what a program calls `what`, for that many bytes, by the clock if there
    /// is one.
    fn timed<T>(&self, what: &'static str, bytes: usize, run: impl FnOnce() -> T) -> T {
        match &self.clock {
            Some(c) => c.call(what, bytes, run),
            None => run(),
        }
    }

    /// Launches so many groups of what is so called, by the clock if there is one.
    fn queue(
        &self,
        kernel: u64,
        groups: u32,
        name: impl FnOnce() -> String,
        launch: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if let Some(p) = &self.pace {
            check(p.step(self.stream))?;
        }
        let Some(c) = &self.clock else {
            return launch();
        };
        if c.full() {
            self.wait()?;
        }
        c.launch((kernel, groups), name, launch)
    }

    /// The code of `src`, or what the compiler says is wrong with it.
    fn code(&self, src: &str) -> std::result::Result<Vec<c_char>, String> {
        let c = &self.rtc;
        let text = CString::new(src).map_err(|e| e.to_string())?;
        let options: Vec<_> = self.options.iter().map(|o| o.as_ptr()).collect();
        let n = c_int::try_from(options.len()).unwrap_or(0);
        let mut prog = null_mut();
        // SAFETY: the strings outlive the program, and what is written to
        // is as large as the compiler says it must be, and not empty.
        unsafe {
            let name = c"k.cu".as_ptr();
            let r = (c.create)(&raw mut prog, text.as_ptr(), name, 0, null(), null());
            if r != 0 {
                return Err(format!("no program: {r}"));
            }
            let r = (c.compile)(prog, n, options.as_ptr());
            let (mut size, mut out) = (0, Err(format!("status {r}")));
            if r != 0 && (c.log_size)(prog, &raw mut size) == 0 && size > 1 {
                let mut log = vec![0; size + 1];
                if (c.log)(prog, log.as_mut_ptr()) == 0 {
                    let log = CStr::from_ptr(log.as_ptr()).to_string_lossy();
                    out = Err(format!("{log}\n{}", numbered(src)));
                }
            }
            if r == 0 && (c.size)(prog, &raw mut size) == 0 && size > 0 {
                let mut code = vec![0; size + 1];
                if (c.code)(prog, code.as_mut_ptr()) == 0 {
                    out = Ok(code);
                }
            }
            (c.destroy)(&raw mut prog);
            out
        }
    }
}

impl Enter {
    fn now(self) -> Result<()> {
        // SAFETY: the context or the number is that of an open device.
        check(unsafe {
            match self {
                Enter::Cuda(f, ctx) => f(ctx),
                Enter::Hip(f, dev) => f(dev),
            }
        })
    }
}

/// Starts the runtime, and gives `n` back if there is such a device.
fn device(rt: &Runtime, n: usize) -> Result<c_int> {
    let mut count = 0;
    // SAFETY: `count` lives through the call.
    let r = unsafe {
        match (rt.init)(0) {
            0 => (rt.count)(&raw mut count),
            r => r,
        }
    };
    let n = c_int::try_from(n).unwrap_or(c_int::MAX);
    if r != 0 || n >= count {
        return Err(missing("the system has no GPU of that number"));
    }
    Ok(n)
}

fn attribute(rt: &Runtime, what: c_int, dev: c_int) -> Result<c_int> {
    let mut v = 0;
    // SAFETY: `v` lives through the call.
    check(unsafe { (rt.attribute)(&raw mut v, what, dev) })?;
    Ok(v)
}

/// The architecture of a ROCm device with its features, such as
/// `gfx90a:sramecc+:xnack-`, which only its properties hold. Where they
/// hold it depends on the version, which the size of a wavefront confirms.
fn architecture(lib: Library, dev: c_int, wave: c_int) -> Result<String> {
    const UNKNOWN: StatError = missing("the ROCm device has unknown properties");
    type Get = unsafe extern "C" fn(*mut u64, c_int) -> c_int;
    let mut props = vec![0u64; 512];
    // SAFETY: the types are those of the header, and the properties take
    // less than half of the 4096 bytes in every version.
    let (at_wave, at_name) = unsafe {
        let new: Option<Get> = lib.get(c"hipGetDevicePropertiesR0600");
        let (get, at) = match new {
            Some(f) => (f, (308, 1160)),
            None => (
                lib.get(c"hipGetDeviceProperties").ok_or(UNKNOWN)?,
                (276, 396),
            ),
        };
        check(get(props.as_mut_ptr(), dev))?;
        at
    };
    let bytes: Vec<u8> = props.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let name: Vec<u8> = (bytes[at_name..at_name + 256].iter().copied())
        .take_while(|&b| b != 0)
        .collect();
    let found = &bytes[at_wave..at_wave + 4];
    match String::from_utf8(name) {
        Ok(name) if found == wave.to_ne_bytes() && name.starts_with("gfx") => Ok(name),
        _ => Err(UNKNOWN),
    }
}

impl Driver for Cu {
    fn dialect(&self) -> Dialect {
        self.dialect
    }

    fn alloc(&self, bytes: usize) -> Result<u64> {
        self.enter.now()?;
        let mut p = 0;
        // SAFETY: `p` lives through the call.
        let take = || check(unsafe { (self.rt.alloc)(&raw mut p, bytes) });
        self.timed("alloc", bytes, take)?;
        Ok(p)
    }

    unsafe fn free(&self, ptr: u64) {
        // Kernels that use the memory may still be queued. Nothing can be
        // done about a failure: the memory stays.
        self.timed("free", 0, || {
            if self.enter.now().is_ok() && self.wait().is_ok() {
                // SAFETY: the caller gives up memory of this device.
                unsafe { (self.rt.free)(ptr) };
            }
        });
    }

    unsafe fn upload(&self, to: u64, at: usize, from: &[u8]) -> Result<()> {
        self.enter.now()?;
        let p = from.as_ptr().cast();
        self.timed("upload", from.len(), || {
            // SAFETY: the memory has room for `from`, which is read before the
            // wait ends.
            check(unsafe { (self.rt.up)(to + at as u64, p, from.len(), self.stream) })?;
            self.wait()
        })
    }

    unsafe fn download(&self, to: &mut [f32], from: u64) -> Result<()> {
        self.enter.now()?;
        let bytes = size_of_val(to);
        self.timed("download", bytes, || {
            // The driver would keep the processor busy until the copy's turn comes.
            self.wait()?;
            let p = to.as_mut_ptr().cast();
            // SAFETY: the memory holds as much as `to`, which is written
            // before the wait ends.
            check(unsafe { (self.rt.down)(p, from, bytes, self.stream) })?;
            self.wait()
        })
    }

    fn compile(&self, src: &str) -> Result<u64> {
        let mut all = self.kernels.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&k) = all.get(src) {
            return Ok(k);
        }
        self.enter.now()?;
        let code = match self.timed("compile", src.len(), || self.code(src)) {
            Ok(c) => c,
            Err(_why) => {
                #[cfg(test)]
                eprintln!("{_why}");
                return Err(missing("the GPU's compiler refused a kernel"));
            }
        };
        let (mut module, mut f, mut threads) = (null_mut(), null_mut(), 0);
        // SAFETY: `code` is what the compiler made, and ends in a NUL as
        // PTX must.
        self.timed("load", code.len(), || unsafe {
            check((self.rt.load)(&raw mut module, code.as_ptr().cast()))?;
            check((self.rt.function)(&raw mut f, module, c"k".as_ptr()))?;
            check((self.rt.ability)(&raw mut threads, 0, f))
        })?;
        if usize::try_from(threads).unwrap_or(0) < GROUP {
            return Err(missing("a kernel is too large for the GPU"));
        }
        all.insert(src.into(), f as u64);
        if let Some(c) = &self.clock {
            c.made(f as u64, src);
        }
        Ok(f as u64)
    }

    unsafe fn launch(
        &self,
        kernel: u64,
        groups: u32,
        threads: usize,
        bufs: &[u64],
        params: &[i32],
        errors: u64,
    ) -> Result<()> {
        const MOST: usize = 32;
        self.enter.now()?;
        let mut args = [null::<c_void>(); MOST + 2];
        let n = bufs.len();
        if n > MOST {
            return Err(FAILED);
        }
        for (a, b) in args.iter_mut().zip(bufs) {
            *a = (&raw const *b).cast();
        }
        args[n] = params.as_ptr().cast();
        args[n + 1] = (&raw const errors).cast();
        let threads = c_uint::try_from(threads).map_err(|_| FAILED)?;
        // SAFETY: the kernel takes the buffers, its parameters, of which it
        // has as many as `params`, and the error word. They are copied
        // before the call returns.
        let run = || {
            check(unsafe {
                (self.rt.launch)(
                    kernel as Handle,
                    groups,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_ptr(),
                    null(),
                )
            })
        };
        self.timed("launch", 0, || self.queue(kernel, groups, String::new, run))
    }

    fn clock(&self) -> Option<String> {
        self.clock.as_ref().map(Clock::tell)
    }

    fn cores(&self) -> usize {
        self.cores
    }

    fn bytes(&self) -> bool {
        self.bytes
    }

    fn library(&self, g: &Gemm) -> bool {
        self.blas.is_some() && g.half == [false; 3]
    }

    unsafe fn product(&self, g: &Gemm, bufs: [u64; 3]) -> Result<()> {
        let (blas, h) = self.blas.as_ref().ok_or(FAILED)?;
        self.enter.now()?;
        let int = |v: usize| c_int::try_from(v).map_err(|_| FAILED);
        let op = |m: &Matrix| {
            let t = c_int::from(m.trans);
            if self.dialect.lang == Lang::Hip {
                111 + t
            } else {
                t
            }
        };
        let place = |b: u64, m: &Matrix| b + 4 * m.offset as u64;
        let stride = |v: usize| i64::try_from(v).map_err(|_| FAILED);
        let (one, keep) = (1.0f32, f32::from(u8::from(g.add)));
        let _one = self.products.lock().unwrap_or_else(PoisonError::into_inner);
        // The library's matrices are column by column, which are ours
        // transposed: cᵀ = bᵀ·aᵀ.
        let (m, n, k, batch) = (int(g.m)?, int(g.n)?, int(g.k)?, int(g.batch)?);
        let (b, a) = (&g.b, &g.a);
        let (lb, la) = (int(b.ld)?, int(a.ld)?);
        let (sb, sa, sc) = (stride(b.stride)?, stride(a.stride)?, stride(g.m * g.n)?);
        let (pb, pa) = (place(bufs[2], b), place(bufs[1], a));
        let to = bufs[0] + 4 * g.to as u64;
        let (alpha, beta) = (&raw const one, &raw const keep);
        // SAFETY: the caller compared the buffers with what `g` reaches.
        let run = || {
            check(unsafe {
                (blas.gemm)(
                    *h,
                    op(b),
                    op(a),
                    n,
                    m,
                    k,
                    alpha,
                    pb,
                    lb,
                    sb,
                    pa,
                    la,
                    sa,
                    beta,
                    to,
                    n,
                    sc,
                    batch,
                )
            })
        };
        // An odd number, which no kernel's address is.
        let of = [g.m, g.n, g.k, g.batch, usize::from(b.trans)];
        let own = of
            .iter()
            .fold(0usize, |h, &v| h.wrapping_mul(0x01_0003) ^ v);
        let name = || format!("product: {m} x {n} by {k}, {batch} of them");
        self.timed("launch", 0, || self.queue(own as u64 | 1, 0, name, run))
    }
}
