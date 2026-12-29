//! The GPU of a Mac, through Metal.
//!
//! Metal is called through the runtime of Objective-C, which is loaded
//! with `dlopen` as the other drivers are. Work goes into an open command
//! buffer, which is committed when it is long enough or its results are
//! waited for; the queue runs it in order.
//!
//! `unsafe` is used to send messages. Each has the type that the headers
//! of Metal give its method.
#![allow(unsafe_code)]

use super::dialect::{Dialect, Lang, GROUP};
use super::gemm::{Gemm, Matrix};
use super::Driver;
use crate::error::{Result, StatError};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fmt::Write as _;
use std::sync::{Mutex, MutexGuard, PoisonError};

const FAILED: StatError = StatError::InvalidParameter("the GPU's driver failed");
const FULL: StatError = StatError::InvalidParameter("out of memory");
const NONE: StatError = StatError::Unsupported("the system has no Metal device");
const REFUSED: StatError = StatError::Unsupported("the GPU's compiler refused a kernel");

/// The kernels after which the open command buffer is committed, so that
/// the GPU starts while the rest are encoded.
const LONG: usize = 64;
/// The multiplications from which a product runs through Metal Performance
/// Shaders: they need an encoder of their own.
const SHADERS: usize = 1 << 18;
/// The same for the tensor operations of Metal 4.
const TENSORS: usize = 1 << 15;
/// The side of the tile of a result that a group computes with those, in
/// how many SIMD groups, of how many threads.
const TILE: usize = 64;
const SIMDS: usize = 4;
const SIMD: usize = 32;

// --- Objective-C ---

/// An object, a class or a selector.
type Id = *mut c_void;
const NIL: Id = std::ptr::null_mut();

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size([usize; 3]);

/// The functions of the runtime.
#[derive(Clone, Copy)]
struct Objc {
    /// `objc_msgSend`, whose type is that of the method it calls.
    send: *const c_void,
    selector: unsafe extern "C" fn(*const c_char) -> Id,
    class: unsafe extern "C" fn(*const c_char) -> Id,
    push: unsafe extern "C" fn() -> *mut c_void,
    pop: unsafe extern "C" fn(*mut c_void),
}

/// Sends a message: `send!(objc, receiver, c"name:" (argument: type) -> type)`.
///
/// It must be used where the types are those of the method, and the
/// receiver is alive or nil, which answers 0.
macro_rules! send {
    ($o:expr, $to:expr, $name:literal $(($v:expr, $t:ty))* => $r:ty) => {{
        let o: &Objc = $o;
        let f: unsafe extern "C" fn(Id, Id $(, $t)*) -> $r = std::mem::transmute(o.send);
        f($to, (o.selector)($name.as_ptr()) $(, $v)*)
    }};
}

/// A pool of the objects that a function was lent, which are let go when it
/// returns.
struct Pool<'a>(&'a Objc, *mut c_void);

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        // SAFETY: the pool was made by `push` on this thread, where every
        // pool made since is gone.
        unsafe { (self.0.pop)(self.1) }
    }
}

/// An object that is released when it goes.
struct Own<'a>(&'a Objc, Id);

impl Drop for Own<'_> {
    fn drop(&mut self) {
        // SAFETY: the object is ours to release, once.
        unsafe { release(self.0, self.1) }
    }
}

/// # Safety
///
/// The caller owns the object, and no longer uses it.
unsafe fn release(o: &Objc, x: Id) {
    // SAFETY: as above.
    unsafe { send!(o, x, c"release" => ()) }
}

/// Loads a library, which is never closed.
fn library(path: &CStr) -> Result<*mut c_void> {
    const NOW: c_int = 2;
    const GLOBAL: c_int = 8;
    // SAFETY: the name ends in a NUL, and these are the system's.
    let l = unsafe { dlopen(path.as_ptr(), NOW | GLOBAL) };
    if l.is_null() {
        return Err(NONE);
    }
    Ok(l)
}

/// A function of a library.
///
/// # Safety
///
/// `F` must be a pointer to a function of the type it has.
unsafe fn function<F: Copy>(lib: *mut c_void, name: &CStr) -> Result<F> {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    // SAFETY: the library stays loaded.
    let f = unsafe { dlsym(lib, name.as_ptr()) };
    if f.is_null() {
        return Err(NONE);
    }
    // SAFETY: pointers to functions are as large as those to data here,
    // and `F` is one, as the caller promises.
    Ok(unsafe { std::mem::transmute_copy(&f) })
}

impl Objc {
    fn load() -> Result<Self> {
        let l = library(c"/usr/lib/libobjc.A.dylib")?;
        library(c"/System/Library/Frameworks/Foundation.framework/Foundation")?;
        // SAFETY: the types are those of the runtime's headers.
        unsafe {
            Ok(Self {
                send: function(l, c"objc_msgSend")?,
                selector: function(l, c"sel_registerName")?,
                class: function(l, c"objc_getClass")?,
                push: function(l, c"objc_autoreleasePoolPush")?,
                pop: function(l, c"objc_autoreleasePoolPop")?,
            })
        }
    }

    fn pool(&self) -> Pool<'_> {
        // SAFETY: a pool may be made at any time.
        Pool(self, unsafe { (self.push)() })
    }

    /// A new object of a class.
    fn alloc(&self, class: &CStr) -> Id {
        // SAFETY: the class is nil if there is none, and then so is this.
        unsafe { send!(self, (self.class)(class.as_ptr()), c"alloc" => Id) }
    }

    fn string(&self, s: &str) -> Own<'_> {
        const UTF8: usize = 4;
        let new = self.alloc(c"NSString");
        // SAFETY: the bytes are copied.
        Own(self, unsafe {
            send!(self, new, c"initWithBytes:length:encoding:"
                (s.as_ptr().cast(), *const c_void) (s.len(), usize) (UTF8, usize) => Id)
        })
    }
}

// --- The device ---

/// What is encoded and not yet waited for.
#[derive(Default)]
struct Queue {
    /// The open command buffer and its encoder, or nil.
    buffer: usize,
    encoder: usize,
    /// The kernels in it.
    len: usize,
    /// The number of the open command buffer, which counts those before it.
    number: usize,
    /// The command buffers that may still run, by number.
    sent: Vec<(usize, usize)>,
    /// The number of the last command buffer that uses each buffer.
    used: HashMap<usize, usize>,
    /// Whether one of those before them failed.
    failed: bool,
}

/// The size of a result, of the matrices between, and how they are read.
type Shape = (bool, bool, usize, usize, usize, bool);

pub(super) struct Metal {
    objc: Objc,
    device: Id,
    queue: Id,
    shaders: bool,
    tensors: bool,
    work: Mutex<Queue>,
    /// The compiled kernels by source; 0 is one that the compiler refused.
    kernels: Mutex<HashMap<String, usize>>,
    /// The products of Metal Performance Shaders.
    products: Mutex<HashMap<Shape, usize>>,
}

// SAFETY: devices, queues, buffers and compiled kernels may be used from
// any thread; command buffers, encoders and products are used under a lock.
unsafe impl Send for Metal {}
// SAFETY: as above.
unsafe impl Sync for Metal {}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An address as a number, for a `Mutex` to hold.
fn word(x: Id) -> usize {
    x as usize
}

impl Metal {
    pub(super) fn new() -> Result<Self> {
        const APPLE10: isize = 1010;
        const METAL4: isize = 5002;
        const { assert!(size_of::<Id>() == 8) };
        let objc = Objc::load()?;
        let _pool = objc.pool();
        let lib = library(c"/System/Library/Frameworks/Metal.framework/Metal")?;
        let shaders =
            c"/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders";
        // SAFETY: the types are those of the headers, and the objects are
        // ours.
        let (device, queue, shaders, new) = unsafe {
            type Create = unsafe extern "C" fn() -> Id;
            type Supports = unsafe extern "C" fn(Id) -> u8;
            let create: Create = function(lib, c"MTLCreateSystemDefaultDevice")?;
            let device = create();
            if device.is_null() {
                return Err(NONE);
            }
            let queue = send!(&objc, device, c"newCommandQueue" => Id);
            if queue.is_null() {
                release(&objc, device);
                return Err(NONE);
            }
            let supports = library(shaders)
                .and_then(|l| function::<Supports>(l, c"MPSSupportsMTLDevice"))
                .is_ok_and(|f| f(device) != 0);
            let has = |family| send!(&objc, device, c"supportsFamily:" (family, isize) => u8) != 0;
            (device, queue, supports, has(APPLE10) && has(METAL4))
        };
        let mut metal = Self {
            objc,
            device,
            queue,
            shaders,
            tensors: false,
            work: Mutex::default(),
            kernels: Mutex::default(),
            products: Mutex::default(),
        };
        // The system must know the operations too, as macOS 26 does.
        let plain = tensors([false; 2], [false; 3], false);
        metal.tensors = new && metal.pipeline(&plain, SIMDS * SIMD).is_ok();
        Ok(metal)
    }

    /// Sends the open command buffer to the GPU.
    fn commit(&self, q: &mut Queue) {
        if q.buffer == 0 {
            return;
        }
        self.close(q);
        let o = &self.objc;
        // SAFETY: the command buffers are ours, and the open one has no
        // encoder now.
        unsafe {
            send!(o, q.buffer as Id, c"commit" => ());
            q.sent.push((q.number, q.buffer));
            q.number += 1;
            (q.buffer, q.len) = (0, 0);
            let mut failed = false;
            q.sent.retain(|&(_, b)| {
                const DONE: usize = 4;
                let s = send!(o, b as Id, c"status" => usize);
                if s >= DONE {
                    failed |= s > DONE;
                    release(o, b as Id);
                }
                s < DONE
            });
            q.failed |= failed;
        }
    }

    /// Waits for the command buffers up to that `number`.
    fn settle(&self, q: &mut Queue, number: usize) {
        const ERROR: usize = 5;
        let o = &self.objc;
        let _pool = o.pool();
        if q.number <= number {
            self.commit(q);
        }
        let mut failed = false;
        q.sent.retain(|&(n, b)| {
            if n > number {
                return true;
            }
            // SAFETY: the command buffer was committed, and is ours.
            unsafe {
                send!(o, b as Id, c"waitUntilCompleted" => ());
                failed |= send!(o, b as Id, c"status" => usize) == ERROR;
                release(o, b as Id);
            }
            false
        });
        q.failed |= failed;
    }

    /// Waits for the kernels encoded so far that use `buf`, or all of them.
    fn wait(&self, buf: Option<u64>) -> Result<()> {
        let q = &mut *lock(&self.work);
        let last = match buf {
            Some(b) => q.used.get(&(b as usize)).copied(),
            None => Some(q.number),
        };
        if let Some(n) = last {
            self.settle(q, n);
        }
        if std::mem::take(&mut q.failed) {
            return Err(FAILED);
        }
        Ok(())
    }

    /// The open command buffer.
    fn buffer(&self, q: &mut Queue) -> Result<Id> {
        if q.buffer == 0 {
            let o = &self.objc;
            // SAFETY: the queue lives as long as `self`; what it lends is
            // retained.
            q.buffer = word(unsafe {
                let b = send!(o, self.queue, c"commandBuffer" => Id);
                send!(o, b, c"retain" => Id)
            });
        }
        if q.buffer == 0 {
            return Err(FAILED);
        }
        Ok(q.buffer as Id)
    }

    /// Its encoder of kernels.
    fn encoder(&self, q: &mut Queue) -> Result<Id> {
        if q.encoder == 0 {
            let b = self.buffer(q)?;
            let o = &self.objc;
            // SAFETY: the command buffer is open, and has no other encoder.
            q.encoder = word(unsafe {
                let e = send!(o, b, c"computeCommandEncoder" => Id);
                send!(o, e, c"retain" => Id)
            });
        }
        if q.encoder == 0 {
            return Err(FAILED);
        }
        Ok(q.encoder as Id)
    }

    /// Ends the encoder, before the command buffer is given other work.
    fn close(&self, q: &mut Queue) {
        if q.encoder != 0 {
            let e = std::mem::take(&mut q.encoder) as Id;
            // SAFETY: the encoder is open, and is ours.
            unsafe {
                send!(&self.objc, e, c"endEncoding" => ());
                release(&self.objc, e);
            }
        }
    }

    /// Counts a kernel that uses `bufs`, and sends those so far if they are
    /// many.
    fn count<'a>(&self, q: &mut Queue, bufs: impl IntoIterator<Item = &'a u64>) {
        q.used
            .extend(bufs.into_iter().map(|&b| (b as usize, q.number)));
        q.len += 1;
        if q.len >= LONG {
            self.commit(q);
        }
    }

    /// The memory of a buffer.
    ///
    /// # Safety
    ///
    /// `buf` must come from `alloc`, and not be freed.
    unsafe fn contents(&self, buf: u64) -> Result<*mut u8> {
        // SAFETY: the buffer is alive, as the caller promises.
        let p = unsafe { send!(&self.objc, buf as Id, c"contents" => *mut c_void) };
        if p.is_null() {
            return Err(FAILED);
        }
        Ok(p.cast())
    }

    /// The compiled kernel of `src` that runs in groups of `threads`.
    fn pipeline(&self, src: &str, threads: usize) -> Result<Id> {
        const V4: usize = 4 << 16;
        let mut all = lock(&self.kernels);
        match all.get(src) {
            Some(0) => return Err(REFUSED),
            Some(&k) => return Ok(k as Id),
            None => {}
        }
        let o = &self.objc;
        let _pool = o.pool();
        let source = o.string(src);
        let name = o.string("k");
        let options = o.alloc(c"MTLCompileOptions");
        // SAFETY: what is made is ours, and is released; errors are not
        // asked for, which nil says.
        unsafe {
            let options = Own(o, send!(o, options, c"init" => Id));
            send!(o, options.1, c"setFastMathEnabled:" (0, u8) => ());
            if threads != GROUP {
                // The groups of the tensor operations, which need Metal 4.
                send!(o, options.1, c"setLanguageVersion:" (V4, usize) => ());
            }
            let mut why = NIL;
            let lib = Own(
                o,
                send!(o, self.device, c"newLibraryWithSource:options:error:"
                    (source.1, Id) (options.1, Id) (&raw mut why, *mut Id) => Id),
            );
            if lib.1.is_null() {
                #[cfg(test)]
                self.explain(why, src);
                all.insert(src.into(), 0);
                return Err(REFUSED);
            }
            let f = Own(
                o,
                send!(o, lib.1, c"newFunctionWithName:" (name.1, Id) => Id),
            );
            if f.1.is_null() {
                return Err(REFUSED);
            }
            let p = send!(o, self.device, c"newComputePipelineStateWithFunction:error:"
                (f.1, Id) (&raw mut why, *mut Id) => Id);
            if p.is_null() {
                #[cfg(test)]
                self.explain(why, src);
                all.insert(src.into(), 0);
                return Err(REFUSED);
            }
            if send!(o, p, c"maxTotalThreadsPerThreadgroup" => usize) < threads {
                release(o, p);
                return Err(StatError::Unsupported("a kernel is too large for the GPU"));
            }
            all.insert(src.into(), word(p));
            Ok(p)
        }
    }

    /// The kernel of a tensor product with its parameters and groups, where the
    /// system takes its kinds of numbers.
    fn tensor(&self, g: &Gemm) -> Option<(Id, [i32; 11], usize)> {
        if !self.tensors {
            return None;
        }
        let (p, groups) = sizes(g)?;
        let k = self.pipeline(&tiled(g), SIMDS * SIMD).ok()?;
        Some((k, p, groups))
    }

    /// Prints what the compiler says.
    #[cfg(test)]
    fn explain(&self, why: Id, src: &str) {
        let o = &self.objc;
        // SAFETY: an error describes itself in a string that ends in a NUL
        // and lives as long as the pool.
        unsafe {
            let s = send!(o, why, c"localizedDescription" => Id);
            let s = send!(o, s, c"UTF8String" => *const c_char);
            if !s.is_null() {
                let s = CStr::from_ptr(s).to_string_lossy();
                eprintln!("{s}\n{}", super::gen::numbered(src));
            }
        }
    }

    /// Encodes a kernel.
    ///
    /// # Safety
    ///
    /// The kernel must take these, and stay within the buffers.
    unsafe fn encode(
        &self,
        kernel: Id,
        [groups, threads]: [usize; 2],
        bufs: &[u64],
        params: &[i32],
        errors: Option<u64>,
    ) -> Result<()> {
        /// The most buffers a kernel takes, and bytes of parameters.
        const BUFS: usize = 31;
        const BYTES: usize = 4096;
        let (n, size) = (bufs.len(), size_of_val(params));
        if n + 2 > BUFS || size > BYTES {
            return Err(FAILED);
        }
        let o = &self.objc;
        let _pool = o.pool();
        let q = &mut *lock(&self.work);
        let e = self.encoder(q)?;
        let line = |n: usize| Size([n, 1, 1]);
        // SAFETY: the encoder is open; it retains the buffers and copies
        // the parameters.
        unsafe {
            send!(o, e, c"setComputePipelineState:" (kernel, Id) => ());
            for (i, &b) in bufs.iter().enumerate() {
                send!(o, e, c"setBuffer:offset:atIndex:"
                    (b as Id, Id) (0, usize) (i, usize) => ());
            }
            if size > 0 {
                send!(o, e, c"setBytes:length:atIndex:"
                    (params.as_ptr().cast(), *const c_void) (size, usize) (n, usize) => ());
            }
            if let Some(w) = errors {
                send!(o, e, c"setBuffer:offset:atIndex:"
                    (w as Id, Id) (0, usize) (n + 1, usize) => ());
            }
            send!(o, e, c"dispatchThreadgroups:threadsPerThreadgroup:"
                (line(groups), Size) (line(threads), Size) => ());
        }
        self.count(q, bufs.iter().chain(&errors));
        Ok(())
    }

    /// Encodes a product of Metal Performance Shaders.
    ///
    /// # Safety
    ///
    /// The buffers must hold what `g` reaches.
    unsafe fn shade(&self, g: &Gemm, bufs: [u64; 3]) -> Result<()> {
        const FLOATS: u32 = 0x1000_0000;
        let o = &self.objc;
        let _pool = o.pool();
        let q = &mut *lock(&self.work);
        let all = &mut *lock(&self.products);
        let result = Matrix {
            offset: g.to,
            rows: g.m,
            cols: g.n,
            ld: g.n,
            stride: g.m * g.n,
            trans: false,
        };
        // SAFETY: the types are those of the headers, what is made is
        // released, and the command buffer retains what it uses. The
        // matrices lie within the buffers, as the caller promises.
        unsafe {
            let shape = (g.a.trans, g.b.trans, g.m, g.n, g.k, g.add);
            let kernel = match all.get(&shape) {
                Some(&k) => k as Id,
                None => {
                    let k = send!(o, o.alloc(c"MPSMatrixMultiplication"),
                        c"initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"
                        (self.device, Id) (g.a.trans.into(), u8) (g.b.trans.into(), u8)
                        (g.m, usize) (g.n, usize) (g.k, usize) (1.0, f64)
                        (f64::from(u8::from(g.add)), f64) => Id);
                    if k.is_null() {
                        return Err(FAILED);
                    }
                    all.insert(shape, word(k));
                    k
                }
            };
            let matrix = |b: u64, m: &Matrix, half: bool| {
                let (size, bits) = if half { (2, 16) } else { (4, 32) };
                let class = (o.class)(c"MPSMatrixDescriptor".as_ptr());
                let d = send!(o, class,
                    c"matrixDescriptorWithRows:columns:matrices:rowBytes:matrixBytes:dataType:"
                    (m.rows, usize) (m.cols, usize) (g.batch, usize)
                    (size * m.ld, usize) (size * m.stride, usize) (FLOATS | bits, u32) => Id);
                Own(
                    o,
                    send!(o, o.alloc(c"MPSMatrix"), c"initWithBuffer:offset:descriptor:"
                        (b as Id, Id) (size * m.offset, usize) (d, Id) => Id),
                )
            };
            let (c, a, b) = (
                matrix(bufs[0], &result, g.half[0]),
                matrix(bufs[1], &g.a, g.half[1]),
                matrix(bufs[2], &g.b, g.half[2]),
            );
            if [&c, &a, &b].iter().any(|m| m.1.is_null()) {
                return Err(FAILED);
            }
            self.close(q);
            let buffer = self.buffer(q)?;
            send!(o, kernel, c"setBatchStart:" (0, usize) => ());
            send!(o, kernel, c"setBatchSize:" (g.batch, usize) => ());
            send!(o, kernel, c"encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"
                (buffer, Id) (a.1, Id) (b.1, Id) (c.1, Id) => ());
        }
        self.count(q, &bufs);
        Ok(())
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        let _ = self.wait(None);
        let all = (lock(&self.kernels).drain().map(|k| k.1))
            .chain(lock(&self.products).drain().map(|k| k.1))
            .filter(|&k| k != 0)
            .collect::<Vec<_>>();
        for x in all
            .into_iter()
            .map(|x| x as Id)
            .chain([self.queue, self.device])
        {
            // SAFETY: they are ours, and no work that uses them is left.
            unsafe { release(&self.objc, x) };
        }
    }
}

/// What compiles a tensor product.
fn tiled(g: &Gemm) -> String {
    tensors([g.a.trans, g.b.trans], g.half, g.add)
}

/// The parameters of a tensor product, or `None` if one is too large.
fn sizes(g: &Gemm) -> Option<([i32; 11], usize)> {
    let all = [
        g.m,
        g.n,
        g.k,
        g.a.offset,
        g.a.ld,
        g.a.stride,
        g.b.offset,
        g.b.ld,
        g.b.stride,
        g.m.checked_mul(g.n)?,
        g.to,
    ];
    let mut p = [0; 11];
    for (p, v) in p.iter_mut().zip(all) {
        *p = i32::try_from(v).ok()?;
    }
    let tiles = g.m.div_ceil(TILE).checked_mul(g.n.div_ceil(TILE))?;
    let groups = tiles.checked_mul(g.batch)?;
    i32::try_from(groups).ok()?;
    Some((p, groups))
}

/// The kernel of a tensor product: each group computes a tile of a result
/// with the `matmul2d` of Metal Performance Primitives.
///
/// The first extent of a tensor is the innermost. An operand stored as the
/// transpose of what it stands for has its extents swapped.
fn tensors([left, right]: [bool; 2], half: [bool; 3], add: bool) -> String {
    let [tc, ta, tb] = half.map(|h| if h { "half" } else { "float" });
    let mode = if add {
        "multiply_accumulate"
    } else {
        "multiply"
    };
    let mut s = String::from(
        "#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
typedef dextents<int32_t, 2> sides;
",
    );
    let (ea, sa) = if left {
        ("m, kk", "row, 0")
    } else {
        ("kk, m", "0, row")
    };
    let (eb, sb) = if right {
        ("kk, n", "0, col")
    } else {
        ("n, kk", "col, 0")
    };
    let up = TILE - 1;
    let _ = write!(
        s,
        "kernel void k(device {tc}* o0 [[buffer(0)]], device {ta}* i0 [[buffer(1)]], device {tb}* i1 [[buffer(2)]], constant int* p [[buffer(3)]], uint bid [[threadgroup_position_in_grid]]) {{
	int m = p[0], n = p[1], kk = p[2];
	int across = (n + {up}) / {TILE}, tiles = across * ((m + {up}) / {TILE});
	int batch = int(bid) / tiles, tile = int(bid) % tiles;
	int row = tile / across * {TILE}, col = tile % across * {TILE};
	tensor<device {ta}, sides, tensor_inline> a(i0 + p[3] + batch * p[5], sides({ea}), array<int32_t, 2>({{1, p[4]}}));
	tensor<device {tb}, sides, tensor_inline> b(i1 + p[6] + batch * p[8], sides({eb}), array<int32_t, 2>({{1, p[7]}}));
	tensor<device {tc}, sides, tensor_inline> c(o0 + p[10] + batch * p[9], sides(n, m), array<int32_t, 2>({{1, n}}));
	auto ta = a.slice({sa});
	auto tb = b.slice({sb});
	auto tc = c.slice(col, row);
	constexpr auto desc = matmul2d_descriptor({TILE}, {TILE}, static_cast<int>(dynamic_extent), {left}, {right}, false, matmul2d_descriptor::mode::{mode});
	matmul2d<desc, execution_simdgroups<{SIMDS}>> op;
	op.run(ta, tb, tc);
}}
"
    );
    s
}

impl Driver for Metal {
    fn dialect(&self) -> Dialect {
        Dialect {
            lang: Lang::Metal,
            wave: 0,
            // The shaders don't take two operands of 16 bits for a result of
            // 32.
            half: self.tensors,
        }
    }

    fn alloc(&self, bytes: usize) -> Result<u64> {
        const SHARED: usize = 0;
        let _pool = self.objc.pool();
        // SAFETY: the device lives as long as `self`.
        let b = unsafe {
            send!(&self.objc, self.device, c"newBufferWithLength:options:"
                (bytes, usize) (SHARED, usize) => Id)
        };
        if b.is_null() {
            return Err(FULL);
        }
        Ok(b as u64)
    }

    unsafe fn free(&self, ptr: u64) {
        lock(&self.work).used.remove(&(ptr as usize));
        // SAFETY: the caller gives the buffer up. Work that uses it has
        // retained it.
        unsafe { release(&self.objc, ptr as Id) }
    }

    unsafe fn upload(&self, to: u64, at: usize, from: &[u8]) -> Result<()> {
        self.wait(Some(to))?;
        // SAFETY: the memory is shared with the CPU, has room for `from`,
        // and no kernel uses it now.
        unsafe {
            let p = self.contents(to)?.add(at);
            p.copy_from_nonoverlapping(from.as_ptr(), from.len());
        }
        Ok(())
    }

    unsafe fn download(&self, to: &mut [f32], from: u64) -> Result<()> {
        self.wait(Some(from))?;
        // SAFETY: the memory is shared with the CPU, holds as much as `to`,
        // and no kernel uses it now.
        unsafe {
            let p = self.contents(from)?;
            (to.as_mut_ptr().cast::<u8>()).copy_from_nonoverlapping(p, size_of_val(to));
        }
        Ok(())
    }

    fn compile(&self, src: &str) -> Result<u64> {
        Ok(self.pipeline(src, GROUP)? as u64)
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
        // SAFETY: as the caller promises.
        unsafe {
            let size = [groups as usize, threads];
            self.encode(kernel as Id, size, bufs, params, Some(errors))
        }
    }

    fn library(&self, g: &Gemm) -> bool {
        // The shaders read the matrices of a batch one right after another,
        // whatever stride they are told, and end the program if they don't
        // take the kinds of numbers together.
        let packed = |m: &Matrix| g.batch == 1 || m.stride == m.rows * m.ld;
        let known = matches!(g.half, [false, false, _] | [true, true, true]);
        let shaders = self.shaders && known && packed(&g.a) && packed(&g.b);
        self.tensors && g.work() >= TENSORS && self.tensor(g).is_some()
            || shaders && g.work() >= SHADERS
    }

    unsafe fn product(&self, g: &Gemm, bufs: [u64; 3]) -> Result<()> {
        if let Some((k, p, groups)) = self.tensor(g) {
            // SAFETY: as the caller promises.
            return unsafe { self.encode(k, [groups, SIMDS * SIMD], &bufs, &p, None) };
        }
        // SAFETY: as the caller promises.
        unsafe { self.shade(g, bufs) }
    }
}
