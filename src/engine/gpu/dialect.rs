//! The languages GPUs compile kernels in.
//!
//! The generator writes one body for all of them, in terms of what a
//! dialect's prelude defines:
//!
//! - `fbits(b)`, `ubits(f)`: the float of some bits, and the bits of one.
//! - `cos_pi(x)`, `sin_pi(x)`: `cos πx` and `sin πx`.
//! - `mulhi(a, b)`: the high half of a product of `uint`s.
//! - `report(err, b)`: ORs `b` into the error word.
//! - `mx(a, b)`: the maximum; NaN if either is, and +0 above −0.
//! - `bf2f`, `h2f`, `f2bf`, `f2h`: 16-bit floats, ties to even.
//! - `lse(a, b)`: `ln(eᵃ + eᵇ)`.
//!
//! and of `gid`, `tid` and `bid`: a thread's place in the launch, its place
//! in its group, and its group's.

use std::fmt::Write;

/// The threads of a group.
pub(super) const GROUP: usize = 256;

/// The types of the elements of buffers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ty {
    F,
    I,
    Bf,
    Half,
    Byte,
    /// Numbers of the kernels' own type `real`, which takes no conversion:
    /// of 16 bits or 32, as [`Dialect::half`] says.
    Real,
}

impl Ty {
    /// The type of the elements of a buffer.
    fn elem(self) -> &'static str {
        match self {
            Ty::F => "float",
            Ty::I => "int",
            Ty::Bf | Ty::Half => "ushort",
            Ty::Byte => "uchar",
            Ty::Real => "real",
        }
    }

    /// The type of their values.
    pub(super) fn value(self) -> &'static str {
        if self == Ty::I {
            "int"
        } else {
            "float"
        }
    }

    /// The value of the element `x`.
    pub(super) fn load(self, x: &str) -> String {
        match self {
            Ty::Bf => format!("bf2f({x})"),
            Ty::Half => format!("h2f({x})"),
            _ => x.into(),
        }
    }

    /// The element nearest to the value `x`.
    pub(super) fn store(self, x: &str) -> String {
        match self {
            Ty::Bf => format!("f2bf({x})"),
            Ty::Half => format!("f2h({x})"),
            _ => x.into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Lang {
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Cuda,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Hip,
    #[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
    Metal,
}

/// A language, and what it is told about the device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Dialect {
    pub(super) lang: Lang,
    /// How many threads run in lockstep and pass values by shuffles, or 0
    /// if kernels may not use them.
    pub(super) wave: usize,
    /// Whether [`Ty::Real`] is of 16 bits, not 32: where the products of all
    /// the kinds in use take them.
    pub(super) half: bool,
}

const METAL: &str = "#include <metal_stdlib>
using namespace metal;

DECL float fbits(int b) { return as_type<float>(b); }
DECL float fbits(uint b) { return as_type<float>(b); }
DECL uint ubits(float f) { return as_type<uint>(f); }
DECL float cos_pi(float x) { return cospi(x); }
DECL float sin_pi(float x) { return sinpi(x); }
DECL void report(device atomic_uint* err, uint bits) {
	atomic_fetch_or_explicit(err, bits, memory_order_relaxed);
}
";

const CUDA: &str = "typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;

DECL float fbits(int b) { return __int_as_float(b); }
DECL float fbits(uint b) { return __uint_as_float(b); }
DECL uint ubits(float f) { return __float_as_uint(f); }
DECL float cos_pi(float x) { return cospif(x); }
DECL float sin_pi(float x) { return sinpif(x); }
DECL uint mulhi(uint a, uint b) { return __umulhi(a, b); }
DECL void report(uint* err, uint bits) { atomicOr(err, bits); }
";

const COMMON: &str = "DECL float mx(float a, float b) {
	if (a != a) return a;
	if (b != b) return b;
	if (a == b) return fbits(ubits(a) & ubits(b));
	return a > b ? a : b;
}
DECL int mx(int a, int b) { return a > b ? a : b; }
DECL float bf2f(ushort h) { return fbits(uint(h) << 16); }
DECL ushort f2bf(float f) {
	uint b = ubits(f);
	if ((b & 0x7fffffffu) > 0x7f800000u) return ushort((b >> 16) | 0x40u);
	b += 0x7fffu + ((b >> 16) & 1u);
	return ushort(b >> 16);
}
DECL float h2f(ushort h) {
	uint sign = uint(h & 0x8000u) << 16;
	uint exp_ = (uint(h) >> 10) & 0x1fu;
	uint mant = uint(h & 0x3ffu);
	if (exp_ == 0u) {
		if (mant == 0u) return fbits(sign);
		uint shift = 0u;
		while ((mant & 0x400u) == 0u) { mant <<= 1; shift++; }
		return fbits(sign | ((113u - shift) << 23) | ((mant & 0x3ffu) << 13));
	}
	if (exp_ == 0x1fu) return fbits(sign | 0x7f800000u | (mant << 13));
	return fbits(sign | ((exp_ + 112u) << 23) | (mant << 13));
}
DECL uint rne(uint h, uint m, uint shift) {
	uint rest = m & ((1u << shift) - 1u);
	uint mid = 1u << (shift - 1u);
	if (rest > mid || (rest == mid && (h & 1u) == 1u)) h++;
	return h;
}
DECL ushort f2h(float f) {
	uint b = ubits(f);
	uint sign = (b >> 16) & 0x8000u;
	b &= 0x7fffffffu;
	if (b > 0x7f800000u) return ushort(sign | 0x7e00u | ((b >> 13) & 0x1ffu));
	int e = int(b >> 23) - 127;
	uint mant = b & 0x7fffffu;
	if (e > 15) return ushort(sign | 0x7c00u);
	if (e >= -14) return ushort(sign | rne((uint(e + 15) << 10) | (mant >> 13), mant, 13u));
	if (e >= -25) {
		uint m = mant | 0x800000u;
		uint shift = uint(-e - 1);
		return ushort(sign | rne(m >> shift, m, shift));
	}
	return ushort(sign);
}
DECL float lse(float a, float b) {
	float hi = mx(a, b), lo = -mx(-a, -b);
	if (lo == fbits(0xff800000u) || hi == fbits(0x7f800000u)) return hi;
	return hi + log2(1.0f + exp2((lo - hi) * 1.44269504f)) * 0.693147181f;
}

";

/// Element functions that few programs call. The special functions agree
/// with those of the CPU to a few units in the last place, or about 1e-6
/// where a result is near zero.
pub(super) const MATH: &str = "DECL int f2i(float x) {
	if (x != x) return 0;
	if (x >= 2147483648.0f) return 2147483647;
	if (x <= -2147483648.0f) return -2147483647 - 1;
	return int(x);
}
DECL int f2u(float x) {
	if (!(x > 0.0f)) return 0;
	return x >= 4294967296.0f ? -1 : int(uint(x));
}
DECL float odd(uint sign, uint m) {
	uint s = 0u;
	while ((m >> s) >= 16777216u) s++;
	uint low = (m & ((1u << s) - 1u)) != 0u ? 1u : 0u;
	float r = float((m >> s) | low) * fbits((127u + s) << 23);
	return sign != 0u ? -r : r;
}
DECL float oddi(int x) { return x < 0 ? odd(1u, 0u - uint(x)) : odd(0u, uint(x)); }
DECL int divz(int a, int b) {
	if (b == 0) return 0;
	return b == -1 ? int(0u - uint(a)) : a / b;
}
DECL int remz(int a, int b) { return b == 0 || b == -1 ? 0 : a % b; }
DECL float tiny_(float x, int bits, int low, float most) {
	int e = int((ubits(x) >> 23) & 0xffu) - 127;
	if (e < low) e = low;
	int u = e - bits + 127;
	float unit = fbits(uint(u > 1 ? u : 1) << 23);
	float big = 12582912.0f * unit;
	float a = fbits(ubits(x) & 0x7fffffffu);
	float r = (a + big) - big;
	if (r > most) r = most;
	return fbits(ubits(r) | (ubits(x) & 0x80000000u));
}
DECL float e4m3(float x) {
	if (x != x) return x;
	float c = x > 512.0f ? 512.0f : x < -512.0f ? -512.0f : x;
	return tiny_(c, 3, -6, 448.0f);
}
DECL float e5m2(float x) {
	if (x != x || x == fbits(0x7f800000u) || x == fbits(0xff800000u)) return x;
	float c = x > 65536.0f ? 65536.0f : x < -65536.0f ? -65536.0f : x;
	return tiny_(c, 2, -14, 57344.0f);
}
DECL int e4bits(float x) {
	uint sign = (ubits(x) >> 24) & 0x80u, m = ubits(x) & 0x7fffffffu;
	uint v = m < (121u << 23) ? ubits(fbits(m) + 16384.0f) & 7u : (m >> 20) - (120u << 3);
	return int(sign | (x != x ? 0x7fu : v & 0x7fu));
}
DECL float ofe4(int b) {
	uint m = uint(b) & 0x7fu, sign = (uint(b) & 0x80u) << 24;
	if (m == 0x7fu) return fbits(sign | 0x7fc00000u);
	float v = m < 8u ? float(m) * 1.953125e-3f : fbits((m << 20) + (120u << 23));
	return fbits(ubits(v) | sign);
}
DECL float pow_(float a, float b) { return a != a ? a : b != b ? b : pow(a, b); }
DECL float sigmoid_(float x) { return x < 0.0f ? exp(x) / (1.0f + exp(x)) : 1.0f / (1.0f + exp(-x)); }
DECL float silu_(float x) { return x < -100.0f ? -0.0f : x * sigmoid_(x); }
DECL float gelu_tanh(float x) {
	if (x < -14.0f) return -0.0f;
	if (x > 14.0f) return x;
	return x * sigmoid_(1.59576912f * (x + 0.044715f * x * x * x));
}
DECL bool sp_isint(float x) {
	float a = x < 0.0f ? -x : x;
	return a >= 8388608.0f || x == float(int(x));
}
DECL float sp_log1p(float x) {
	float u = 1.0f + x;
	if (u == 1.0f) return x;
	if (u == fbits(0x7f800000u)) return u;
	return log(u) * (x / (u - 1.0f));
}
DECL float sp_expm1(float x) {
	float u = exp2(x * 1.44269504f);
	if (u == 1.0f) return x;
	float um = u - 1.0f;
	if (um == -1.0f) return -1.0f;
	if (u == fbits(0x7f800000u)) return u;
	return um * (x / log(u));
}
DECL float sp_erfc(float a) {
	float t = 1.0f / (1.0f + 0.5f * a);
	float q = 1.70872770e-1f;
	q = q * t - 8.22152230e-1f;
	q = q * t + 1.48851587f;
	q = q * t - 1.13520398f;
	q = q * t + 2.78868070e-1f;
	q = q * t - 1.86288060e-1f;
	q = q * t + 9.67841800e-2f;
	q = q * t + 3.74091960e-1f;
	q = q * t + 1.00002368f;
	return t * exp2((q * t - 1.26551223f - a * a) * 1.44269504f);
}
DECL float sp_erf(float x) {
	float a = x < 0.0f ? -x : x;
	if (a < 0.5f) {
		float s = x * x;
		float p = -1.32275132e-5f;
		p = p * s + 1.06837607e-4f;
		p = p * s - 7.57575758e-4f;
		p = p * s + 4.62962963e-3f;
		p = p * s - 2.38095238e-2f;
		p = p * s + 1.0e-1f;
		p = p * s - 3.33333333e-1f;
		p = p * s + 1.0f;
		return 1.12837917f * x * p;
	}
	if (a > 5.0f) return x < 0.0f ? -1.0f : 1.0f;
	float r = 1.0f - sp_erfc(a);
	return x < 0.0f ? -r : r;
}
DECL float gelu_(float x) {
	if (x < -14.0f) return -0.0f;
	if (x > 6.0f) return x;
	float a = (x < 0.0f ? -x : x) * 0.707106781f;
	if (a < 0.5f) return 0.5f * x * (1.0f + sp_erf(x * 0.707106781f));
	float c = 0.5f * sp_erfc(a);
	return x < 0.0f ? x * c : x - x * c;
}
DECL float sp_erfinv(float x) {
	float a = x < 0.0f ? -x : x;
	if (a >= 1.0f) return a == 1.0f ? x * fbits(0x7f800000u) : fbits(0x7fc00000u);
	float w = -log((1.0f - x) * (1.0f + x)), p;
	if (w < 5.0f) {
		w = w - 2.5f;
		p = 2.81022636e-08f;
		p = 3.43273939e-07f + p * w;
		p = -3.5233877e-06f + p * w;
		p = -4.39150654e-06f + p * w;
		p = 0.00021858087f + p * w;
		p = -0.00125372503f + p * w;
		p = -0.00417768164f + p * w;
		p = 0.246640727f + p * w;
		p = 1.50140941f + p * w;
	} else {
		w = sqrt(w) - 3.0f;
		p = -0.000200214257f;
		p = 0.000100950558f + p * w;
		p = 0.00134934322f + p * w;
		p = -0.00367342844f + p * w;
		p = 0.00573950773f + p * w;
		p = -0.0076224613f + p * w;
		p = 0.00943887047f + p * w;
		p = 1.00167406f + p * w;
		p = 2.83297682f + p * w;
	}
	return p * x;
}
DECL float sp_lgamma(float x) {
	float a = x < 0.0f ? -x : x;
	if (a == fbits(0x7f800000u)) return a;
	float refl = 0.0f, sign = 1.0f;
	if (x < 0.5f) {
		float s = sin_pi(x);
		s = s < 0.0f ? -s : s;
		if (s == 0.0f) return fbits(0x7f800000u);
		refl = log(3.14159265f / s);
		sign = -1.0f;
		x = 1.0f - x;
	}
	float p = 1.0f;
	while (x < 8.0f) {
		p *= x;
		x += 1.0f;
	}
	float z = 1.0f / x, z2 = z * z;
	float st = (x - 0.5f) * log(x) - x + 0.918938533f + z * (8.33333333e-2f - z2 * (2.77777778e-3f - z2 * 7.93650794e-4f));
	return refl + sign * (st - log(p));
}
DECL float sp_digamma(float x) {
	if (x == 0.0f) return (ubits(x) >> 31) != 0u ? fbits(0x7f800000u) : fbits(0xff800000u);
	if (x == fbits(0x7f800000u)) return x;
	float r = 0.0f;
	if (x < 0.0f) {
		if (sp_isint(x)) return fbits(0x7fc00000u);
		r = -3.14159265f * cos_pi(x) / sin_pi(x);
		x = 1.0f - x;
	}
	while (x < 6.0f) {
		r -= 1.0f / x;
		x += 1.0f;
	}
	float z = 1.0f / x, z2 = z * z;
	return r + log(x) - 0.5f * z - z2 * (8.33333333e-2f - z2 * (8.33333333e-3f - z2 * 3.96825397e-3f));
}
DECL float sp_trigamma(float x) {
	if (x <= 0.0f && sp_isint(x)) return fbits(0x7f800000u);
	if (x == fbits(0x7f800000u)) return 0.0f;
	float r = 0.0f, sign = 1.0f;
	if (x < 0.0f) {
		float s = sin_pi(x);
		r = 9.8696044f / (s * s);
		sign = -1.0f;
		x = 1.0f - x;
	}
	float t = 0.0f;
	while (x < 6.0f) {
		t += 1.0f / (x * x);
		x += 1.0f;
	}
	float z = 1.0f / x, z2 = z * z;
	t += z + 0.5f * z2 + z2 * z * (1.66666667e-1f - z2 * (3.33333333e-2f - z2 * 2.38095238e-2f));
	return r + sign * t;
}

";

/// The values of block-quantized buffers: `dq_T(q, e)` is value `e` of
/// `q`, and `dot32_T(w, s, x, ox, acc)` is `acc` plus the products of the
/// 32 values of sub-block `s` of the row `w` with `x[ox]` and on.
pub(super) const QUANT: &str = "DECL float qh2f(const GLOB uchar* q, int at) { return h2f(ushort(int(q[at]) | int(q[at + 1]) << 8)); }
DECL int qi8(int b) { return (b ^ 0x80) - 0x80; }
DECL float dq_q8(const GLOB uchar* q, int e) {
	const GLOB uchar* b = q + e / 32 * 34;
	return float(qi8(b[2 + e % 32])) * qh2f(b, 0);
}
DECL float dot32_q8(const GLOB uchar* w, int s, const GLOB float* x, int ox, float acc) {
	const GLOB uchar* b = w + s * 34;
	float d = qh2f(b, 0);
	for (int l = 0; l < 32; l++) acc = fma(x[ox + l], float(qi8(b[2 + l])) * d, acc);
	return acc;
}
DECL int k4_scale(int j, const GLOB uchar* q) {
	return j < 4 ? int(q[j]) & 63 : (int(q[j + 4]) & 15) | (int(q[j - 4]) >> 6) << 4;
}
DECL int k4_min(int j, const GLOB uchar* q) {
	return j < 4 ? int(q[j + 4]) & 63 : int(q[j + 4]) >> 4 | (int(q[j]) >> 6) << 4;
}
DECL float dq_q4(const GLOB uchar* q, int e) {
	const GLOB uchar* b = q + e / 256 * 144;
	int r = e % 256, s = r / 32, l = r % 32;
	int qv = int(b[16 + 32 * (s / 2) + l]);
	qv = s % 2 == 0 ? qv & 15 : qv >> 4;
	float d1 = qh2f(b, 0) * float(k4_scale(s, b + 4));
	float m1 = qh2f(b, 2) * float(k4_min(s, b + 4));
	float v = d1 * float(qv);
	return v - m1;
}
DECL float dot32_q4(const GLOB uchar* w, int s, const GLOB float* x, int ox, float acc) {
	const GLOB uchar* b = w + s / 8 * 144;
	int j = s % 8;
	float d1 = qh2f(b, 0) * float(k4_scale(j, b + 4));
	float m1 = qh2f(b, 2) * float(k4_min(j, b + 4));
	const GLOB uchar* qs = b + 16 + 32 * (j / 2);
	int shift = 4 * (j % 2);
	for (int l = 0; l < 32; l++) {
		float v = d1 * float(int(qs[l]) >> shift & 15);
		v = v - m1;
		acc = fma(x[ox + l], v, acc);
	}
	return acc;
}
DECL int q6(const GLOB uchar* b, int n, int k, int l) {
	int lo = int(b[64 * n + 32 * (k % 2) + l]) >> (4 * (k / 2)) & 15;
	int hi = int(b[128 + 32 * n + l]) >> (2 * k) & 3;
	return (lo | hi << 4) - 32;
}
DECL float dq_q6(const GLOB uchar* q, int e) {
	const GLOB uchar* b = q + e / 256 * 210;
	int r = e % 256, n = r / 128, k = r % 128 / 32, l = r % 32;
	float d = qh2f(b, 208) * float(qi8(b[192 + 8 * n + 2 * k + l / 16]));
	return d * float(q6(b, n, k, l));
}
DECL float dot32_q6(const GLOB uchar* w, int s, const GLOB float* x, int ox, float acc) {
	const GLOB uchar* b = w + s / 8 * 210;
	int n = s % 8 / 4, k = s % 4;
	float d0 = qh2f(b, 208) * float(qi8(b[192 + 8 * n + 2 * k]));
	float d1 = qh2f(b, 208) * float(qi8(b[193 + 8 * n + 2 * k]));
	for (int l = 0; l < 32; l++) acc = fma(x[ox + l], (l < 16 ? d0 : d1) * float(q6(b, n, k, l)), acc);
	return acc;
}

";

/// The order of sorting: NaN is the largest, and −0 equals +0.
pub(super) const SORT: &str = "DECL uint sortkey(float f) {
	uint b = ubits(f);
	if ((b & 0x7fffffffu) > 0x7f800000u) b = 0x7fc00000u;
	if ((b & 0x7fffffffu) == 0u) b = 0u;
	return (b >> 31) != 0u ? ~b : b | 0x80000000u;
}
DECL uint sortkey(int x) { return uint(x) ^ 0x80000000u; }

";

/// The order of the maxima of windows: NaN is the largest, and −0 is below
/// +0.
pub(super) const POOL: &str = "DECL uint poolkey(float f) {
	uint b = ubits(f);
	if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
	return (b >> 31) != 0u ? ~b : b | 0x80000000u;
}

";

pub(super) const BITREV: &str = "DECL uint bitrev32(uint x) {
	x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
	x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
	x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
	x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
	return (x >> 16) | (x << 16);
}

";

impl Dialect {
    fn metal(self) -> bool {
        self.lang == Lang::Metal
    }

    /// Parameter `i`.
    pub(super) fn param(self, i: usize) -> String {
        if self.metal() {
            format!("p[{i}]")
        } else {
            format!("p.v[{i}]")
        }
    }

    /// Declares memory that a group shares.
    pub(super) fn shared(self) -> &'static str {
        if self.metal() {
            "threadgroup"
        } else {
            "__shared__"
        }
    }

    /// Waits for the group, and for its writes to shared memory.
    pub(super) fn sync(self) -> &'static str {
        if self.metal() {
            "threadgroup_barrier(mem_flags::mem_threadgroup)"
        } else {
            "__syncthreads()"
        }
    }

    /// The same for its writes to buffers.
    pub(super) fn sync_device(self) -> &'static str {
        if self.metal() {
            "threadgroup_barrier(mem_flags::mem_device)"
        } else {
            "__syncthreads()"
        }
    }

    /// What pointers to buffers point to.
    pub(super) fn global(self) -> &'static str {
        if self.metal() {
            "device"
        } else {
            ""
        }
    }

    /// The value `v` of the thread `by` places on in a wave of `wave`; `v` where
    /// there is none. All threads of the wave ask for it together.
    pub(super) fn down(self, v: &str, by: &str, wave: usize) -> String {
        // CUDA's compiler has given up the form without a mask.
        if self.lang == Lang::Cuda {
            format!("__shfl_down_sync(0xffffffffu, {v}, {by}, {wave})")
        } else {
            format!("__shfl_down({v}, {by}, {wave})")
        }
    }

    /// Floats of shared memory that a kernel uses at most: less than
    /// Metal's 32 KiB.
    pub(super) fn room(self) -> usize {
        7168
    }

    fn put(self, s: &mut String, text: &str) {
        let decl = if self.metal() {
            "static inline "
        } else {
            "static __device__ inline "
        };
        for l in text.split_inclusive('\n') {
            match l.strip_prefix("DECL ") {
                Some(l) => {
                    s.push_str(decl);
                    s.push_str(&l.replace("GLOB", self.global()));
                }
                None => s.push_str(&l.replace("GLOB", self.global())),
            }
        }
    }

    /// The source of a kernel `k` with that body, over buffers of `outs`
    /// and `ins`.
    pub(super) fn source(
        self,
        helpers: &[&str],
        outs: &[Ty],
        ins: &[Ty],
        params: usize,
        body: &str,
    ) -> String {
        let mut s = String::with_capacity(body.len() + 8192);
        self.put(&mut s, if self.metal() { METAL } else { CUDA });
        self.put(&mut s, COMMON);
        for h in helpers {
            self.put(&mut s, h);
        }
        let names = (outs.iter().enumerate().map(|(i, t)| ("o", i, t)))
            .chain(ins.iter().enumerate().map(|(i, t)| ("i", i, t)));
        // Writing to a string does not fail.
        if self.metal() {
            s.push_str("kernel void k(");
            let mut n = 0;
            for (what, i, t) in names {
                let c = if what == "i" { "const " } else { "" };
                let _ = write!(s, "{c}device {}* {what}{i} [[buffer({n})]], ", t.elem());
                n += 1;
            }
            let _ = writeln!(
                s,
                "constant int* p [[buffer({n})]], device atomic_uint* err [[buffer({})]], \
                 uint gid [[thread_position_in_grid]], \
                 uint tid [[thread_position_in_threadgroup]], \
                 uint bid [[threadgroup_position_in_grid]]) {{",
                n + 1
            );
        } else {
            let _ = write!(s, "struct Params {{ int v[{params}]; }};\n\n");
            s.push_str("extern \"C\" __global__ void ");
            if self.lang == Lang::Hip {
                // The compiler otherwise assumes groups of 1024.
                let _ = write!(s, "__launch_bounds__({GROUP}) ");
            }
            s.push_str("k(");
            for (what, i, t) in names {
                let c = if what == "i" { "const " } else { "" };
                let _ = write!(s, "{c}{}* {what}{i}, ", t.elem());
            }
            s.push_str(
                "Params p, uint* err) {\n\tuint gid = blockIdx.x * blockDim.x + threadIdx.x, \
                 tid = threadIdx.x, bid = blockIdx.x;\n",
            );
        }
        s.push_str(body);
        s.push_str("}\n");
        s
    }
}
