// A GPU of the CPU, to test the kernels and the driver without one.
//
// This library has the functions of the CUDA driver, NVRTC and cuBLAS, and
// of HIP, hiprtc and hipBLAS, that src/engine/gpu/cu.rs calls. It compiles
// a kernel with the system's C++ compiler, and runs the threads of a group
// in turn, each until it waits for the others. It is strict where a GPU
// would go wrong quietly:
//
// - Every buffer ends at a page that cannot be touched, and starts full of
//   NaN. So does what a group shares.
// - All threads of a group must reach the same barrier, and all of a wave
//   the same shuffle or product.
// - From one barrier to the next each wave runs by itself, now one first and
//   now another, so that a missing barrier changes the results.
// - Work is queued, and runs when the host waits. Freed memory is gone at
//   once.
//
// FAKE_GPU_DIR is where compiled kernels go. If there is a FAKE_GPU_KEEP their sources
// stay there, as they came (.cu) and as they are compiled, with what a debugger needs.
// FAKE_GPU_NVRTC may name NVIDIA's own compiler, libnvrtc.so.12, which needs no GPU:
// then every kernel for CUDA must please it too.
#include <dlfcn.h>
#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const char *why) {
	fprintf(stderr, "fake GPU: %s\n", why);
	abort();
}

// What every kernel sees, whatever its language.
const char *const COMMON = R"(
#define F1(name) inline float name(float x) { return __builtin_##name##f(x); }
F1(exp) F1(exp2) F1(log) F1(log2) F1(sin) F1(cos) F1(sqrt) F1(tanh) F1(trunc)
inline float pow(float x, float y) { return __builtin_powf(x, y); }
inline float fmod(float x, float y) { return __builtin_fmodf(x, y); }
inline float fma(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
template <class T, class F> inline T bits_(F f) { T t; __builtin_memcpy(&t, &f, 4); return t; }
inline float cospi_(float x) {
	double r = __builtin_fmod(x < 0 ? -(double)x : x, 2.0);
	return r == 0.5 || r == 1.5 ? 0.0f : (float)__builtin_cos(3.14159265358979323846 * r);
}
inline float sinpi_(float x) {
	double r = __builtin_fmod(x, 2.0);
	return r == 1.0 || r == -1.0 ? 0.0f : (float)__builtin_sin(3.14159265358979323846 * r);
}
struct Sys_ {
	void (*wait)(int);
	float (*down)(float, unsigned, int, int);
	float (*across)(float, unsigned, int);
	void (*product)(float *, const unsigned *, const unsigned *, int, int);
	unsigned tid, bid, dim;
};
extern "C" { Sys_ *sys_; }
template <int... I> struct Seq_ {};
template <int N, int... I> struct Make_ : Make_<N - 1, N - 1, I...> {};
template <int... I> struct Make_<0, I...> { typedef Seq_<I...> T; };
)";

const char *const CUDA = R"(
#define __device__
#define __global__
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static __attribute__((section("shared_")))
#define __syncthreads() sys_->wait(__LINE__)
#define __syncwarp() (void)sys_->down(0.0f, 0, 32, __LINE__)
struct Idx_ { unsigned x; };
#define threadIdx (Idx_{sys_->tid})
#define blockIdx (Idx_{sys_->bid})
#define blockDim (Idx_{sys_->dim})
inline float __int_as_float(int b) { return bits_<float>(b); }
inline float __uint_as_float(unsigned b) { return bits_<float>(b); }
inline unsigned __float_as_uint(float f) { return bits_<unsigned>(f); }
inline float cospif(float x) { return cospi_(x); }
inline float sinpif(float x) { return sinpi_(x); }
inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned long long)a * b >> 32; }
// The bytes of two words, the first one's lowest, that the digits of `s` tell.
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) {
	unsigned long long both = (unsigned long long)b << 32 | a;
	unsigned r = 0;
	for (int i = 0; i < 4; i++) r |= (unsigned)(both >> 8 * (s >> 4 * i & 7) & 255) << 8 * i;
	return r;
}
inline unsigned __funnelshift_r(unsigned low, unsigned high, unsigned by) {
	return (unsigned)(((unsigned long long)high << 32 | low) >> (by & 31));
}
inline float rintf(float x) { return __builtin_rintf(x); }
inline long long llrintf(float x) { return __builtin_llrintf(x); }
inline void atomicOr(unsigned *p, unsigned b) { *p |= b; }
inline void atomicAdd(unsigned long long *p, unsigned long long v) { *p += v; }
inline int atomicAdd(int *p, int v) { int old = *p; *p = (int)((unsigned)old + (unsigned)v); return old; }
inline int atomicMin(int *p, int v) { int old = *p; *p = old < v ? old : v; return old; }
inline float __shfl_down_sync(unsigned, float v, unsigned d, int w) { return sys_->down(v, d, w, __LINE__); }
inline int __shfl_down_sync(unsigned m, int v, unsigned d, int w) { return bits_<int>(__shfl_down_sync(m, bits_<float>(v), d, w)); }
template <class T> inline T __shfl_sync(unsigned, T v, unsigned from, int w = 32) {
	return bits_<T>(sys_->down(bits_<float>(v), from - sys_->tid % w, w, __LINE__));
}
template <class T> inline T __shfl_xor_sync(unsigned m, T v, unsigned by, int w = 32) { return __shfl_sync(m, v, sys_->tid % w ^ by, w); }
#ifdef HIP_
template <class T> inline T __shfl_down(T v, unsigned d, int w) { return __shfl_down_sync(~0u, v, d, w); }
#endif
inline float fabsf(float x) { return __builtin_fabsf(x); }
inline float fmaxf(float x, float y) { return __builtin_fmaxf(x, y); }
inline float fminf(float x, float y) { return __builtin_fminf(x, y); }
inline float sqrtf(float x) { return __builtin_sqrtf(x); }
inline unsigned half2_(float x, float y) {
	_Float16 v[2] = {(_Float16)x, (_Float16)y};
	unsigned r;
	__builtin_memcpy(&r, v, 4);
	return r;
}
inline void floats2_(unsigned w, float &x, float &y) {
	_Float16 v[2];
	__builtin_memcpy(v, &w, 4);
	x = v[0], y = v[1];
}
// A number of 8 bits with so many digits after the point, whose least full ones are 2
// to the `least`, and the largest `most`: what is further off becomes that.
inline unsigned digits_(float x, int digits, int least, float most) {
	unsigned v = bits_<unsigned>(x), sign = v >> 24 & 128;
	if (x != x) return sign | 127;
	float size = fminf(fabsf(x), most);
	int e = (int)(bits_<unsigned>(size) >> 23) - 127;
	if (e < least) e = least;
	float n = rintf(size * bits_<float>((unsigned)(digits - e + 127) << 23));
	return sign | (unsigned)((e - least << digits) + (int)n);
}
inline unsigned tiny4_(float x, float y, float z, float w) {
	return digits_(x, 3, -6, 448.0f) | digits_(y, 3, -6, 448.0f) << 8 | digits_(z, 3, -6, 448.0f) << 16 |
		digits_(w, 3, -6, 448.0f) << 24;
}
inline unsigned wide4_(float x, float y, float z, float w) {
	return digits_(x, 2, -14, 57344.0f) | digits_(y, 2, -14, 57344.0f) << 8 | digits_(z, 2, -14, 57344.0f) << 16 |
		digits_(w, 2, -14, 57344.0f) << 24;
}
// The first kind of them again.
inline float large_(unsigned v) {
	int e = v >> 3 & 15, m = v & 7;
	float x = (v & 127) == 127 ? __builtin_nanf("") : e ? __builtin_ldexpf(8 + m, e - 10) : m * 0x1p-9f;
	return v & 128 ? -x : x;
}
inline void halves4_(unsigned w, unsigned &r, unsigned &s) {
	r = half2_(large_(w & 255), large_(w >> 8 & 255));
	s = half2_(large_(w >> 16 & 255), large_(w >> 24));
}
// Of two numbers of 16 bits each: their sums, as far as they are from 0 to 1;
// their products, of the first no more than 28,672; the first, no larger than
// such numbers can be; and (1 - x) * y + (1 + x).
inline unsigned share2_(unsigned x, unsigned y) {
	_Float16 a[2], b[2];
	unsigned r;
	__builtin_memcpy(a, &x, 4);
	__builtin_memcpy(b, &y, 4);
	for (int i = 0; i < 2; i++) {
		_Float16 s = (_Float16)((float)a[i] + (float)b[i]);
		a[i] = s > 0 ? s < 1 ? s : (_Float16)1 : (_Float16)0;
	}
	__builtin_memcpy(&r, a, 4);
	return r;
}
inline unsigned times2_(unsigned x, unsigned y) {
	_Float16 a[2], b[2];
	unsigned r;
	__builtin_memcpy(a, &x, 4);
	__builtin_memcpy(b, &y, 4);
	for (int i = 0; i < 2; i++) a[i] = (_Float16)(fmaxf(fminf((float)a[i], 28672.0f), -28672.0f) * (float)b[i]);
	__builtin_memcpy(&r, a, 4);
	return r;
}
inline unsigned least2_(unsigned x) {
	_Float16 a[2];
	unsigned r;
	__builtin_memcpy(a, &x, 4);
	for (int i = 0; i < 2; i++) a[i] = (_Float16)fminf((float)a[i], 65504.0f);
	__builtin_memcpy(&r, a, 4);
	return r;
}
inline unsigned rise2_(unsigned x, unsigned y) {
	_Float16 a[2], b[2];
	unsigned r;
	__builtin_memcpy(a, &x, 4);
	__builtin_memcpy(b, &y, 4);
	for (int i = 0; i < 2; i++) a[i] = (_Float16)((float)(_Float16)(1.0f - (float)a[i]) * (float)b[i] + (float)(_Float16)(1.0f + (float)a[i]));
	__builtin_memcpy(&r, a, 4);
	return r;
}
inline float whole_(unsigned v) {
	_Float16 x;
	__builtin_memcpy(&x, &v, 2);
	return x;
}
inline float __shfl_xor_sync(unsigned, float v, unsigned d) { return sys_->across(v, d, __LINE__); }
template <class... A, int... I> void call_(void (*f)(A...), void **a, Seq_<I...>) { f(*(A *)a[I]...); }
template <class... A> void call_(void (*f)(A...), void **a) { call_(f, a, typename Make_<sizeof...(A)>::T()); }
)";

const char *const METAL = R"(
typedef unsigned uint; typedef unsigned short ushort; typedef unsigned char uchar;
typedef _Float16 half;
#define kernel extern "C"
#define thread
#define device
#define constant const
#define threadgroup static __attribute__((section("shared_")))
struct float4 {
	float v[4];
	float& operator[](int i) { return v[i]; }
	const float& operator[](int i) const { return v[i]; }
};
typedef float4 packed_float4;
#define threadgroup_barrier(x) sys_->wait(__LINE__)
namespace mem_flags { enum { mem_threadgroup, mem_device }; }
struct atomic_uint { unsigned v; };
struct atomic_int { int v; };
enum { memory_order_relaxed };
inline void atomic_fetch_or_explicit(atomic_uint *p, unsigned b, int) { p->v |= b; }
inline int atomic_fetch_add_explicit(atomic_int *p, int b, int) { int old = p->v; p->v = (int)((unsigned)old + (unsigned)b); return old; }
inline int atomic_fetch_min_explicit(atomic_int *p, int b, int) { int old = p->v; p->v = old < b ? old : b; return old; }
template <class T, class F> inline T as_type(F f) { return bits_<T>(f); }
inline float cospi(float x) { return cospi_(x); }
inline float sinpi(float x) { return sinpi_(x); }
inline unsigned mulhi(unsigned a, unsigned b) { return (unsigned long long)a * b >> 32; }
)";

// Metal passes the parameters by address, and a thread's place as
// arguments.
const char *const METAL_CALL = R"(
template <class T, int K> struct Arg_ { static T of(void **a, int i) { return *(T *)a[i]; } };
template <class T> struct Arg_<T, 0> { static T of(void **a, int i) { return (T)a[i]; } };
template <class T> struct Arg_<T, 2> { static T of(void **, int) { return sys_->bid * 256u + sys_->tid; } };
template <class T> struct Arg_<T, 3> { static T of(void **, int) { return sys_->tid; } };
template <class T> struct Arg_<T, 4> { static T of(void **, int) { return sys_->bid; } };
template <class... A, int... I> void call_(void (*f)(A...), void **a, Seq_<I...>) {
	f(Arg_<A, I - (int)sizeof...(A) + 5>::of(a, I)...);
}
template <class... A> void call_(void (*f)(A...), void **a) { call_(f, a, typename Make_<sizeof...(A)>::T()); }
)";

// How a kernel is called, and from where to where what its groups share lies.
const char *const END = R"(
extern "C" void run_(void **a) { call_(k, a); }
extern char __start_shared_[] __attribute__((weak, visibility("hidden")));
extern char __stop_shared_[] __attribute__((weak, visibility("hidden")));
extern "C" { char *ends_[2] = {__start_shared_, __stop_shared_}; }
)";

// --- Compiling ---

struct Program {
	std::string src, about, path, log;
	bool hip;
};

std::string directory() {
	const char *d = getenv("FAKE_GPU_DIR");
	return d ? d : "/tmp";
}

std::string read(const std::string &path) {
	std::string s;
	if (FILE *f = fopen(path.c_str(), "r")) {
		char b[4096];
		for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
		fclose(f);
	}
	return s;
}

void put(const std::string &path, const std::string &s) {
	FILE *f = fopen(path.c_str(), "w");
	if (!f) die("FAKE_GPU_DIR cannot be written");
	fputs(s.c_str(), f);
	fclose(f);
}

// Puts what this machine can do in the place of a statement in a GPU's own
// instructions, which begins like that.
void swap(std::string &src, const std::string &begins, const std::string &with) {
	for (size_t at = 0; (at = src.find(begins, at)) != std::string::npos; at += with.size())
		src.replace(at, src.find(");\n", at) + 2 - at, with);
}

void swap(std::string &src) {
	const std::string mma = "asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},";
	const std::string factors = "unsigned a_[] = {a0, a1, a2, a3}, b_[] = {b0, b1}; ";
	swap(src, mma + "{%0,", factors + "sys_->product(c, a_, b_, 0, __LINE__);");
	swap(src, mma + "{%10,", factors + "__builtin_memcpy(d, c, 16); sys_->product(d, a_, b_, 0, __LINE__);");
	// Of 8 bits.
	const char *const tiny[] = {"e4m3.e4m3", "e5m2.e4m3", "e4m3.e5m2"};
	for (int kind = 1; kind <= 3; kind++)
		swap(src, std::string("asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.") + tiny[kind - 1] + ".f32 ",
			factors + "sys_->product(c, a_, b_, " + std::to_string(kind) + ", __LINE__);");
	swap(src, "asm(\"{ .reg .b16 a, b; cvt.rn.satfinite.e4m3x2.f32 a, %2, %1;", "r = tiny4_(x, y, z, w);");
	swap(src, "asm(\"{ .reg .b16 a, b; cvt.rn.satfinite.e5m2x2.f32 a, %2, %1;", "r = wide4_(x, y, z, w);");
	swap(src, "asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a;", "halves4_(w, r, s);");
	swap(src, "asm(\"{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1;", "r = half2_(x, y);");
	swap(src, "asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %2;", "floats2_(w, x, y);");
	swap(src, "asm(\"ex2.approx.ftz.f32 ", "r = exp2(x);");
	// As far off as NVIDIA says that theirs may be.
	swap(src, "asm(\"tanh.approx.f32 ", "r = tanh(x) * (1.0f + 0x1p-11f * sin(1000.0f * x));");
	swap(src, "asm(\"rcp.approx.ftz.f32 ", "r = 1.0f / x;");
	swap(src, "asm(\"rsqrt.approx.ftz.f32 ", "r = 1.0f / sqrtf(x);");
	swap(src, "asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %1; cvt.f32.f16 %0, a;", "r = whole_(x);");
	swap(src, "asm(\"{ .reg .b16 a, b; mov.b32 {a, b}, %1; cvt.f32.f16 %0, b;", "r = whole_(x >> 16);");
	swap(src, "asm(\"prmt.b32 %0, %1, %2, 0x5410;", "r = (x & 0xffffu) | y << 16;");
	swap(src, "asm(\"prmt.b32 %0, %1, %2, 0x7632;", "r = x >> 16 | (y & 0xffff0000u);");
	swap(src, "asm(\"add.rn.sat.f16x2 ", "r = share2_(x, y);");
	swap(src, "asm(\"{ .reg .b32 a, b; min.f16x2 a,", "r = times2_(x, y);");
	swap(src, "asm(\"min.f16x2 ", "r = least2_(x);");
	swap(src, "asm(\"{ .reg .b32 a, b; sub.rn.f16x2 a,", "r = rise2_(t, y);");
	swap(src, "asm(\"{ .reg .b16 a, b; .reg .b32 c; mov.b32 {a, b}, %1; mov.b32 c, {a, a};",
		"r = share2_((p & 0xffffu) * 0x10001u, from);");
	swap(src, "asm(\"{ .reg .b16 a, b; .reg .b32 c; mov.b32 {a, b}, %1; mov.b32 c, {b, b};",
		"r = share2_((p >> 16) * 0x10001u, from);");
	swap(src, "asm volatile(\"prefetch.global.L1 ", "(void)*(const volatile char *)p;");
	swap(src, "asm(\"ld.global.L1::no_allocate.v4.b32 ", "__builtin_memcpy(r.v, p, 16);");
}

// Dies if NVIDIA's compiler, where there is one, does not take a kernel.
void ask(const std::string &src, int n, const char *const *options) {
	static const char *path = getenv("FAKE_GPU_NVRTC");
	static void *lib = path ? dlopen(path, RTLD_NOW | RTLD_DEEPBIND) : nullptr;
	if (!path) return;
	if (!lib) die(dlerror());
	typedef int (*Create)(void **, const char *, const char *, int, void *, void *);
	typedef int (*Compile)(void *, int, const char *const *);
	typedef int (*Size)(void *, size_t *);
	typedef int (*Log)(void *, char *);
	typedef int (*Destroy)(void **);
	void *p = nullptr;
	((Create)dlsym(lib, "nvrtcCreateProgram"))(&p, src.c_str(), "kernel", 0, nullptr, nullptr);
	if (((Compile)dlsym(lib, "nvrtcCompileProgram"))(p, n, options)) {
		size_t size = 0;
		((Size)dlsym(lib, "nvrtcGetProgramLogSize"))(p, &size);
		std::string log(size, 0);
		((Log)dlsym(lib, "nvrtcGetProgramLog"))(p, &log[0]);
		die(("NVIDIA's compiler refuses a kernel:\n" + log).c_str());
	}
	((Destroy)dlsym(lib, "nvrtcDestroyProgram"))(&p);
}

bool build(Program &p) {
	std::string src = p.src, text = COMMON;
	const std::string include = "#include <metal_stdlib>\nusing namespace metal;\n";
	if (src.compare(0, include.size(), include) == 0) {
		// Pointers to shared memory are plain ones here.
		const std::string shared = "(threadgroup ";
		for (size_t at = 0; (at = src.find(shared, at)) != std::string::npos;) src.erase(at + 1, shared.size() - 1);
		text += std::string(METAL) + "#line 3\n" + src.substr(include.size()) + METAL_CALL + p.about + END;
	} else {
		swap(src);
		text += (p.hip ? "#define HIP_\n" : "") + std::string(CUDA) + "#line 1\n" + src + p.about + END;
	}
	size_t h = std::hash<std::string>()(text);
	char name[64];
	snprintf(name, sizeof name, "/k%016zx", h);
	std::string base = directory() + name;
	p.path = base + ".so";
	if (access(p.path.c_str(), R_OK) == 0) return true;
	std::string own = base + "." + std::to_string(getpid());
	static const bool keep = getenv("FAKE_GPU_KEEP") != nullptr;
	if (keep) put(base + ".cu", p.src);
	put(own + ".cpp", text);
	const char *flags = keep ? " -g" : "";
	const char *rest = " -O1 -march=native -ffp-contract=off -fno-strict-aliasing -shared -fPIC -w -o ";
	const std::string from = own + ".cpp";
	std::string cmd = "c++" + std::string(flags) + rest + own + ".so " + from + " 2> " + own + ".log";
	bool ok = system(cmd.c_str()) == 0;
	p.log = read(own + ".log");
	if (ok) {
		rename((own + ".so").c_str(), p.path.c_str());
		if (!keep) unlink(from.c_str());
	}
	unlink((own + ".log").c_str());
	return ok;
}

// --- Running ---

// The most threads of a group.
const int THREADS = 288;
const size_t STACK = 64 << 10;

struct Sys {
	void (*wait)(int);
	float (*down)(float, unsigned, int, int);
	float (*across)(float, unsigned, int);
	void (*product)(float *, const unsigned *, const unsigned *, int, int);
	unsigned tid, bid, dim;
};

struct Kernel {
	void (*run)(void **);
	Sys **sys;
	char **shared;
	int args, words;
	bool waits;
};

enum State { NEW, READY, BARRIER, SHUFFLE, PRODUCT, DONE };

Sys sys;
jmp_buf home, at[THREADS];
State state[THREADS];
int line[THREADS], wave[THREADS];
unsigned from[THREADS];
float value[THREADS], got[THREADS];
// Each thread's part of a product: the result, which it is added to, the factors, and
// of what kind they are.
struct Part {
	float *c;
	const unsigned *a, *b;
	int kind;
} parts[THREADS];
char *stacks;
const Kernel *running;
void **arguments;
ucontext_t begin[THREADS];

void block(State s, int l) {
	unsigned t = sys.tid;
	state[t] = s;
	line[t] = l;
	if (!_setjmp(at[t])) _longjmp(home, 1);
}

void wait(int l) { block(BARRIER, l); }

float down(float v, unsigned d, int w, int l) {
	unsigned t = sys.tid;
	value[t] = v;
	from[t] = t % w + d < (unsigned)w ? t + d : t;
	wave[t] = w;
	block(SHUFFLE, l);
	return got[t];
}

float across(float v, unsigned d, int l) {
	unsigned t = sys.tid;
	value[t] = v;
	from[t] = t ^ d;
	wave[t] = 32;
	block(SHUFFLE, l);
	return got[t];
}

void product(float *c, const unsigned *a, const unsigned *b, int kind, int l) {
	unsigned t = sys.tid;
	parts[t] = {c, a, b, kind};
	wave[t] = 32;
	block(PRODUCT, l);
}

float small(unsigned h) {
	static float *all;
	if (!all) {
		all = new float[1 << 16];
		for (int i = 0; i < 1 << 16; i++) {
			int e = i >> 10 & 31, m = i & 1023;
			float v = e == 0 ? m * 0x1p-24f : e == 31 ? (m ? NAN : INFINITY) : ldexpf(1024 + m, e - 25);
			all[i] = i >> 15 ? -v : v;
		}
	}
	return all[h];
}

// A number of 8 bits, with four of them for its exponent or five.
float tiny(unsigned v, bool wide) {
	static float *all;
	if (!all) {
		all = new float[512];
		for (int i = 0; i < 128; i++) {
			int e = i >> 3, m = i & 7;
			all[i] = i == 127 ? NAN : e ? ldexpf(8 + m, e - 10) : m * 0x1p-9f;
			e = i >> 2, m = i & 3;
			all[256 + i] = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf(4 + m, e - 17) : m * 0x1p-16f;
			for (int j = 0; j < 512; j += 256) all[j + 128 + i] = -all[j + i];
		}
	}
	return all[wide * 256 + v];
}

// Adds to each result of a product, of which every thread has four, what two factors of
// `N` numbers each make.
template <int N> void add(const Part *p, const float (&a)[16][N], const float (&b)[N][8]) {
	double sums[16][8];
	for (int t = 0; t < 32; t++)
		for (int i = 0; i < 4; i++) sums[t / 4 + i / 2 * 8][t % 4 * 2 + i % 2] = p[t].c[i];
	for (int r = 0; r < 16; r++)
		for (int j = 0; j < N; j++)
			for (int c = 0; c < 8; c++) sums[r][c] += (double)a[r][j] * b[j][c];
	for (int t = 0; t < 32; t++)
		for (int i = 0; i < 4; i++) p[t].c[i] = (float)sums[t / 4 + i / 2 * 8][t % 4 * 2 + i % 2];
}

// Of a wave whose threads are at one product, of 32 numbers of 8 bits for each of its
// results.
void multiply8(const Part *p, bool slopes_first, bool slopes_second) {
	float a[16][32], b[32][8];
	for (int t = 0; t < 32; t++) {
		int g = t / 4, l = t % 4;
		for (int i = 0; i < 4; i++)
			for (int j = 0; j < 4; j++) {
				a[g + i % 2 * 8][4 * l + i / 2 * 16 + j] = tiny(p[t].a[i] >> 8 * j & 255, slopes_first);
				if (i < 2) b[4 * l + i * 16 + j][g] = tiny(p[t].b[i] >> 8 * j & 255, slopes_second);
			}
	}
	add(p, a, b);
}

// Of a wave whose threads are at one product, of 16 numbers of 16 bits for each
// of its results.
void multiply(const Part *p) {
	if (p->kind) return multiply8(p, p->kind == 2, p->kind == 3);
	float a[16][16], b[16][8];
	for (int t = 0; t < 32; t++) {
		int g = t / 4, l = t % 4;
		for (int i = 0; i < 4; i++) {
			unsigned v = p[t].a[i];
			int row = g + i % 2 * 8, col = 2 * l + i / 2 * 8;
			a[row][col] = small(v & 0xffff);
			a[row][col + 1] = small(v >> 16);
		}
		for (int i = 0; i < 2; i++) {
			unsigned v = p[t].b[i];
			b[2 * l + 8 * i][g] = small(v & 0xffff);
			b[2 * l + 8 * i + 1][g] = small(v >> 16);
		}
	}
	add(p, a, b);
}

void fiber() {
	running->run(arguments);
	state[sys.tid] = DONE;
	_longjmp(home, 1);
}

// Runs each of some threads until it waits.
void run(int from, int to) {
	for (int t = from; t < to; t++) {
		if (state[t] != NEW && state[t] != READY) continue;
		const bool fresh = state[t] == NEW;
		sys.tid = t;
		if (_setjmp(home)) continue;
		if (fresh) setcontext(&begin[t]);
		_longjmp(at[t], 1);
	}
}

// Does the shuffles and products that whole waves among some threads wait for.
// Tells whether there were any.
bool settle(int from, int to) {
	bool any = false;
	for (int t = from; t < to; t++) {
		const int w = wave[t];
		if ((state[t] != SHUFFLE && state[t] != PRODUCT) || t % w || t + w > to) continue;
		for (int i = t; i < t + w; i++)
			if (state[i] != state[t] || line[i] != line[t]) die("a wave does not shuffle together");
		if (state[t] == PRODUCT) multiply(parts + t);
		else for (int i = t; i < t + w; i++) got[i] = value[::from[i]];
		for (int i = t; i < t + w; i++) state[i] = READY;
		any = true;
	}
	return any;
}

void group(const Kernel &k, void **args, unsigned bid) {
	const int size = (int)sys.dim;
	sys.bid = bid;
	memset(k.shared[0], 0xff, (size_t)(k.shared[1] - k.shared[0]));
	if (!k.waits) {
		for (sys.tid = 0; sys.tid < sys.dim; sys.tid++) k.run(args);
		return;
	}
	running = &k;
	arguments = args;
	static ucontext_t back;
	if (!stacks) {
		stacks = (char *)mmap(0, STACK * THREADS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (stacks == MAP_FAILED) die("no memory for stacks");
	}
	for (int t = 0; t < size; t++) {
		getcontext(&begin[t]);
		begin[t].uc_stack.ss_sp = stacks + t * STACK;
		begin[t].uc_stack.ss_size = STACK;
		begin[t].uc_link = &back;
		makecontext(&begin[t], fiber, 0);
		state[t] = NEW;
	}
	const unsigned waves = (unsigned)(size + 31) / 32;
	for (unsigned turn = bid;; turn++) {
		for (unsigned i = 0; i < waves; i++) {
			const unsigned w = (turn + (turn / waves % 2 ? waves - i : i)) % waves;
			const int from = (int)w * 32, to = from + 32 < size ? from + 32 : size;
			do run(from, to);
			while (settle(from, to));
		}
		int done = 0, barrier = 0;
		for (int t = 0; t < size; t++) {
			done += state[t] == DONE;
			barrier += state[t] == BARRIER && line[t] == line[0];
		}
		if (done == size) return;
		if (barrier == size) {
			for (int t = 0; t < size; t++) state[t] = READY;
			continue;
		}
		if (!settle(0, size)) die("not all threads of a group reach a barrier");
	}
}

std::mutex lock;
std::vector<std::function<void()>> queue;
// The launches in it. A driver's queue takes about a thousand, and a full one keeps
// the processor busy.
int launched = 0;

void drain() {
	auto q = std::move(queue);
	queue.clear();
	launched = 0;
	for (auto &f : q) f();
}

struct Block {
	char *map;
	size_t size;
};
std::map<uint64_t, Block> blocks;

void segv(int, siginfo_t *i, void *) {
	char b[96];
	int n = snprintf(b, sizeof b, "fake GPU: a bad address, %p\n", i->si_addr);
	if (write(2, b, n)) {}
	signal(SIGSEGV, SIG_DFL);
}

// Whether `n` bytes from `p` on lie in one buffer.
bool inside(uint64_t p, size_t n) {
	auto b = blocks.upper_bound(p);
	if (b == blocks.begin()) return false;
	--b;
	return p + n <= b->first + b->second.size;
}

int allocate(uint64_t *p, size_t n) {
	std::lock_guard<std::mutex> g(lock);
	const size_t page = 4096;
	size_t size = (n + page - 1) / page * page + page;
	char *m = (char *)mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (m == MAP_FAILED) return 2;
	mprotect(m + size - page, page, PROT_NONE);
	char *at = m + size - page - (n + 3) / 4 * 4;
	memset(at, 0xff, n);
	*p = (uint64_t)at;
	blocks[*p] = {m, n};
	static bool once = false;
	if (!once) {
		once = true;
		struct sigaction a = {};
		a.sa_sigaction = segv;
		a.sa_flags = SA_SIGINFO | SA_ONSTACK;
		sigaction(SIGSEGV, &a, 0);
	}
	return 0;
}

int release(uint64_t p) {
	std::lock_guard<std::mutex> g(lock);
	auto b = blocks.find(p);
	if (b == blocks.end()) die("memory freed that is not");
	size_t end = (size_t)((char *)p - b->second.map) + b->second.size;
	munmap(b->second.map, (end + 4095) / 4096 * 4096 + 4096);
	blocks.erase(b);
	return 0;
}

int copy(char *to, const char *from, size_t n, uint64_t dev) {
	std::lock_guard<std::mutex> g(lock);
	if (!inside(dev, n)) die("a copy past the end of a buffer");
	queue.push_back([=] { memcpy(to, from, n); });
	return 0;
}

int launch(void *f, unsigned groups, unsigned threads, void **args) {
	std::lock_guard<std::mutex> g(lock);
	const Kernel k = *(Kernel *)f;
	if (!threads || threads % 32 || threads > THREADS) die("a group of another size");
	if (++launched > 1000) die("a full queue");
	// The addresses come first, then the parameters, and the error word.
	const int n = k.args, words = k.words;
	std::vector<uint64_t> p(n);
	std::vector<int> v((int *)args[n - 2], (int *)args[n - 2] + words);
	for (int i = 0; i < n; i++)
		if (i != n - 2) p[i] = *(uint64_t *)args[i];
	queue.push_back([=]() mutable {
		std::vector<void *> a(n);
		for (int i = 0; i < n; i++) a[i] = i == n - 2 ? (void *)v.data() : (void *)&p[i];
		*k.sys = &sys;
		sys.wait = wait;
		sys.down = down;
		sys.across = across;
		sys.product = product;
		sys.dim = threads;
		for (unsigned b = 0; b < groups; b++) group(k, a.data(), b);
	});
	return 0;
}

int load(void **module, const void *image) {
	void *lib = dlopen((const char *)image, RTLD_NOW | RTLD_LOCAL);
	if (!lib) die(dlerror());
	*module = lib;
	return 0;
}

// What a stream does when it gets there, and when it did.
struct Event {
	unsigned flags;
	int asked, open;
	double at;
};

int record(void *event) {
	std::lock_guard<std::mutex> g(lock);
	Event *e = (Event *)event;
	e->asked = 0;
	e->open++;
	queue.push_back([=] {
		timespec t;
		clock_gettime(CLOCK_MONOTONIC, &t);
		e->at = t.tv_sec * 1e3 + t.tv_nsec / 1e6;
		e->open--;
	});
	return 0;
}

// Whether the stream was there. It gets there while it is asked, or sleeps for.
int query(void *event, bool sleep) {
	std::lock_guard<std::mutex> g(lock);
	Event *e = (Event *)event;
	if (sleep && !(e->flags & 1)) die("an event that keeps the processor busy");
	if (!sleep && e->open && e->asked++ < 2) return 600;
	drain();
	return 0;
}

int elapsed(float *ms, void *a, void *b) {
	std::lock_guard<std::mutex> g(lock);
	Event *x = (Event *)a, *y = (Event *)b;
	if ((x->flags | y->flags) & 2) die("events without times");
	if (x->open || y->open) return 600;
	*ms = (float)(y->at - x->at);
	return 0;
}

int gemm(int m, int n, int k, uint64_t a, int lda, int64_t sa, bool ta, uint64_t b, int ldb, int64_t sb, bool tb,
	float keep, uint64_t c, int ldc, int64_t sc, int batch) {
	std::lock_guard<std::mutex> g(lock);
	if (++launched > 1000) die("a full queue");
	queue.push_back([=] {
		for (int t = 0; t < batch; t++) {
			const float *x = (float *)a + t * sa, *y = (float *)b + t * sb;
			float *z = (float *)c + t * sc;
			for (int j = 0; j < n; j++)
				for (int i = 0; i < m; i++) {
					// A result that is not kept may be of no numbers.
					double s = keep == 0 ? 0 : (double)keep * z[j * (int64_t)ldc + i];
					for (int l = 0; l < k; l++)
						s += (double)x[ta ? i * (int64_t)lda + l : l * (int64_t)lda + i] *
							y[tb ? l * (int64_t)ldb + j : j * (int64_t)ldb + l];
					z[j * (int64_t)ldc + i] = (float)s;
				}
		}
	});
	return 0;
}

} // namespace

extern "C" {

// --- Both runtimes ---

int cuInit(unsigned) { return 0; }
int hipInit(unsigned) { return 0; }
int cuDeviceGetCount(int *n) { return *n = 2, 0; }
int hipGetDeviceCount(int *n) { return *n = 2, 0; }
int cuDeviceGet(int *d, int n) { return *d = n, 0; }
int cuDevicePrimaryCtxRetain(void **c, int) { return *c = (void *)1, 0; }
int cuCtxSetCurrent(void *) { return 0; }
int hipSetDevice(int) { return 0; }
int cuStreamCreate(void **s, unsigned) { return *s = (void *)2, 0; }
int hipStreamCreate(void **s) { return *s = (void *)2, 0; }
// The second device is of a newer kind than the first, 8.9 and 8.6.
int cuDeviceGetAttribute(int *v, int what, int dev) {
	return *v = what == 75 ? 8 : what == 76 && dev == 1 ? 9 : 6, 0;
}

// The waves of the first device have 64 threads, and of the second 32.
static int wave_size(int dev) { return dev == 1 ? 32 : 64; }
int hipDeviceGetAttribute(int *v, int, int dev) { return *v = wave_size(dev), 0; }
int hipGetDevicePropertiesR0600(char *p, int dev) {
	int w = wave_size(dev);
	memcpy(p + 308, &w, 4);
	strcpy(p + 1160, "gfx90a:sramecc+:xnack-");
	return 0;
}

int cuStreamSynchronize(void *) {
	std::lock_guard<std::mutex> g(lock);
	drain();
	return 0;
}
int hipStreamSynchronize(void *s) { return cuStreamSynchronize(s); }

int cuEventCreate(void **e, unsigned flags) { return *e = new Event{flags, 0, 0, 0}, 0; }
int hipEventCreateWithFlags(void **e, unsigned flags) { return cuEventCreate(e, flags); }
int cuEventRecord(void *e, void *) { return record(e); }
int hipEventRecord(void *e, void *) { return record(e); }
int cuEventQuery(void *e) { return query(e, false); }
int hipEventQuery(void *e) { return query(e, false); }
int cuEventSynchronize(void *e) { return query(e, true); }
int hipEventSynchronize(void *e) { return query(e, true); }
int cuEventElapsedTime(float *ms, void *a, void *b) { return elapsed(ms, a, b); }
int hipEventElapsedTime(float *ms, void *a, void *b) { return elapsed(ms, a, b); }

int cuModuleLoadData(void **m, const void *image) { return load(m, image); }
int hipModuleLoadData(void **m, const void *image) { return load(m, image); }

int cuModuleGetFunction(void **f, void *lib, const char *) {
	Kernel *l = new Kernel;
	l->run = (void (*)(void **))dlsym(lib, "run_");
	l->sys = (Sys **)dlsym(lib, "sys_");
	l->shared = (char **)dlsym(lib, "ends_");
	int *about = (int *)dlsym(lib, "about_");
	if (!l->run || !l->sys || !l->shared || !about) die("a kernel lacks its parts");
	l->args = about[0];
	l->words = about[1];
	l->waits = about[2];
	*f = l;
	return 0;
}
int hipModuleGetFunction(void **f, void *lib, const char *n) { return cuModuleGetFunction(f, lib, n); }

int cuFuncGetAttribute(int *v, int, void *) { return *v = 1024, 0; }
int hipFuncGetAttribute(int *v, int, void *) { return *v = 1024, 0; }

int cuLaunchKernel(void *f, unsigned gx, unsigned, unsigned, unsigned bx, unsigned, unsigned, unsigned, void *,
	void **args, void **) {
	return launch(f, gx, bx, args);
}
int hipModuleLaunchKernel(void *f, unsigned gx, unsigned, unsigned, unsigned bx, unsigned, unsigned, unsigned, void *,
	void **args, void **) {
	return launch(f, gx, bx, args);
}

int cuMemAlloc_v2(uint64_t *p, size_t n) { return allocate(p, n); }
int hipMalloc(uint64_t *p, size_t n) { return allocate(p, n); }
int cuMemFree_v2(uint64_t p) { return release(p); }
int hipFree(uint64_t p) { return release(p); }
int cuMemcpyHtoDAsync_v2(uint64_t to, const void *from, size_t n, void *) {
	return copy((char *)to, (const char *)from, n, to);
}
int hipMemcpyHtoDAsync(uint64_t to, const void *from, size_t n, void *) {
	return copy((char *)to, (const char *)from, n, to);
}
int cuMemcpyDtoHAsync_v2(void *to, uint64_t from, size_t n, void *) {
	return copy((char *)to, (const char *)from, n, from);
}
int hipMemcpyDtoHAsync(void *to, uint64_t from, size_t n, void *) {
	return copy((char *)to, (const char *)from, n, from);
}

// --- Both compilers ---

int nvrtcGetNumSupportedArchs(int *n) { return *n = 4, 0; }
int nvrtcGetSupportedArchs(int *a) { return a[0] = 70, a[1] = 80, a[2] = 89, a[3] = 90, 0; }

int nvrtcCreateProgram(void **p, const char *src, const char *, int, const char *const *, const char *const *) {
	Program *q = new Program;
	q->src = src;
	*p = q;
	return 0;
}
int nvrtcDestroyProgram(void **p) { return delete (Program *)*p, *p = 0, 0; }
int nvrtcCompileProgram(void *p, int n, const char *const *options) {
	std::lock_guard<std::mutex> g(lock);
	Program &q = *(Program *)p;
	std::string o;
	for (int i = 0; i < n; i++) o += std::string(options[i]) + " ";
	q.hip = o == "--offload-arch=gfx90a:sramecc+:xnack- -ffp-contract=off ";
	const bool newer = o == "--gpu-architecture=compute_89 --fmad=false ";
	if (!q.hip && !newer && o != "--gpu-architecture=compute_80 --fmad=false ") die(("unknown options " + o).c_str());
	if (!newer && q.src.find("k32.row.col") != std::string::npos) die("products of 8 bits, which this GPU lacks");
	// The number of arguments, of parameters, and whether threads wait.
	size_t sig = q.src.find(" k("), end = q.src.find(") {", sig);
	std::string args = q.src.substr(sig, end - sig);
	int count = 0;
	for (char c : args) count += c == ',';
	bool metal = q.src[0] == '#';
	if (!q.hip && !metal) ask(q.src, n, options);
	count = metal ? count + 1 - 3 : count + 1;
	int words = 0;
	if (metal) {
		for (size_t at = 0; (at = q.src.find("p[", at)) != std::string::npos; at += 2)
			words = std::max(words, atoi(q.src.c_str() + at + 2) + 1);
	} else {
		words = atoi(q.src.c_str() + q.src.find("struct Params { int v[") + 22);
	}
	bool waits = q.src.find(metal ? "threadgroup_barrier(" : "__syncthreads(") != std::string::npos ||
		q.src.find("__shfl_") != std::string::npos || q.src.find("mma.sync.") != std::string::npos ||
		q.src.find("__syncwarp(") != std::string::npos;
	char about[96];
	snprintf(about, sizeof about, "\nextern \"C\" { int about_[3] = {%d, %d, %d}; }\n", count, words, (int)waits);
	q.about = about;
	return build(q) ? 0 : 6;
}
int nvrtcGetProgramLogSize(void *p, size_t *n) { return *n = ((Program *)p)->log.size() + 1, 0; }
int nvrtcGetProgramLog(void *p, char *s) { return strcpy(s, ((Program *)p)->log.c_str()), 0; }
int nvrtcGetPTXSize(void *p, size_t *n) { return *n = ((Program *)p)->path.size() + 1, 0; }
int nvrtcGetPTX(void *p, char *s) { return strcpy(s, ((Program *)p)->path.c_str()), 0; }

int hiprtcCreateProgram(void **p, const char *s, const char *n, int c, const char *const *h, const char *const *i) {
	return nvrtcCreateProgram(p, s, n, c, h, i);
}
int hiprtcDestroyProgram(void **p) { return nvrtcDestroyProgram(p); }
int hiprtcCompileProgram(void *p, int n, const char *const *o) { return nvrtcCompileProgram(p, n, o); }
int hiprtcGetProgramLogSize(void *p, size_t *n) { return nvrtcGetProgramLogSize(p, n); }
int hiprtcGetProgramLog(void *p, char *s) { return nvrtcGetProgramLog(p, s); }
int hiprtcGetCodeSize(void *p, size_t *n) { return nvrtcGetPTXSize(p, n); }
int hiprtcGetCode(void *p, char *s) { return nvrtcGetPTX(p, s); }

// --- Both libraries of products ---

int cublasCreate_v2(void **h) { return *h = (void *)3, 0; }
int hipblasCreate(void **h) { return *h = (void *)3, 0; }
int cublasSetStream_v2(void *, void *) { return 0; }
int hipblasSetStream(void *, void *) { return 0; }
int cublasSgemmStridedBatched(void *, int ta, int tb, int m, int n, int k, const float *, uint64_t a, int lda,
	int64_t sa, uint64_t b, int ldb, int64_t sb, const float *keep, uint64_t c, int ldc, int64_t sc, int batch) {
	if ((ta | tb) & ~1) die("not an operation of cuBLAS");
	return gemm(m, n, k, a, lda, sa, ta, b, ldb, sb, tb, *keep, c, ldc, sc, batch);
}
int hipblasSgemmStridedBatched(void *, int ta, int tb, int m, int n, int k, const float *, uint64_t a, int lda,
	int64_t sa, uint64_t b, int ldb, int64_t sb, const float *keep, uint64_t c, int ldc, int64_t sc, int batch) {
	if (ta < 111 || ta > 112 || tb < 111 || tb > 112) die("not an operation of hipBLAS");
	return gemm(m, n, k, a, lda, sa, ta == 112, b, ldb, sb, tb == 112, *keep, c, ldc, sc, batch);
}
}
