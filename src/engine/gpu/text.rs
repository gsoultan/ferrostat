//! Kernels written by hand, and the products of matrices that they lack.

use super::dialect::{Dialect, Lang, Ty, GROUP};
use super::gemm::{Gemm, Matrix};
use super::mem::{launch, product, Mem};
use super::Driver;
use crate::error::Result;
use crate::map::{bytes_of, words_of_i32};

/// Fours of numbers: what Metal and other languages have for them, and what is
/// written with that. Buffers may start them anywhere. `some4` and `keep4` take
/// the first `n` where there are fewer. `ALL` writes a loop out: Metal's compiler
/// else leaves the small arrays that it counts through in memory, which takes
/// three times as long.
const FOUR: [&str; 2] = [
    "typedef float4 V4;
#define LOAD4(b, at) V4(*(const GLOB packed_float4*)((b) + (at)))
#define STORE4(b, at, v) (*(GLOB packed_float4*)((b) + (at)) = packed_float4(v))
#define ALL(i, n) _Pragma(\"clang loop unroll(full)\") EACH(i, n)
",
    "struct V4 {
	float v[4];
	__device__ float& operator[](int i) { return v[i]; }
	__device__ const float& operator[](int i) const { return v[i]; }
};
#define LOAD4(b, at) (*(const V4*)((b) + (at)))
#define STORE4(b, at, v) (*(V4*)((b) + (at)) = (v))
#define ALL(i, n) EACH(i, n)
",
];
const FOURS: &str = "DECL V4 all4(float v) { V4 a; ALL(i, 4) a[i] = v; return a; }
DECL V4 mul4(V4 a, V4 b) { ALL(i, 4) a[i] *= b[i]; return a; }
DECL V4 mad4(V4 a, float x, V4 b) { ALL(i, 4) a[i] = fma(x, b[i], a[i]); return a; }
DECL float dot4(float s, V4 a, V4 b) { ALL(i, 4) s = fma(a[i], b[i], s); return s; }
DECL V4 some4(const GLOB float* b, int at, int n) {
	if (n >= 4) return LOAD4(b, at);
	V4 a = all4(0.0f);
	EACH(i, n) a[i] = b[at + i];
	return a;
}
DECL void keep4(GLOB float* b, int at, int n, V4 a) {
	if (n >= 4) STORE4(b, at, a);
	else EACH(i, n) b[at + i] = a[i];
}
";

/// What a kernel is made of.
pub(super) struct Text<'a> {
    pub outs: &'a [Ty],
    pub ins: &'a [Ty],
    /// The parameters' names, which `@` marks in the body.
    pub params: &'a [&'a str],
    /// `SHARED` declares memory of a group, `SYNC` waits for its writes there
    /// and `SYNC_ALL` also for those to buffers.
    pub body: &'a str,
}

/// The source of a kernel. In what `helps` it, `THREAD` marks pointers to a
/// thread's own memory.
pub(super) fn source(d: Dialect, helps: &[&str], t: &Text<'_>) -> String {
    let all = format!("{}; {}", d.sync_device(), d.sync());
    let body = (t.body.replace("SHARED", d.shared())).replace("SYNC_ALL", &all);
    let mut body = body.replace("SYNC", d.sync());
    // Longer names first, for one may begin another.
    let mut names: Vec<_> = t.params.iter().enumerate().collect();
    names.sort_by_key(|(_, n)| std::cmp::Reverse(n.len()));
    for (i, n) in names {
        body = body.replace(&format!("@{n}"), &d.param(i));
    }
    let numbers = if d.half { "half" } else { "float" };
    let head = format!(
        "typedef {numbers} real;\n#define GROUP {GROUP}\n\
         #define EACH(i, n) for (int i = 0; i < n; i++)\n\
         DECL int least_(int a, int b) {{ return a < b ? a : b; }}\n"
    );
    let own = if d.lang == Lang::Metal { "thread " } else { "" };
    let helps: Vec<String> = helps.iter().map(|h| h.replace("THREAD ", own)).collect();
    let four = FOUR[usize::from(d.lang != Lang::Metal)];
    let mut all = vec![head.as_str(), four, FOURS];
    all.extend(helps.iter().map(String::as_str));
    d.source(&all, t.outs, t.ins, t.params.len(), &body)
}

/// A size's number, which who calls this keeps small.
pub(super) fn int(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

pub(super) fn bits(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

pub(super) fn bytes(v: &[i32]) -> &[u8] {
    bytes_of(words_of_i32(v))
}

/// Matrices one after another whose rows lie one after another, or the
/// transposes of such.
pub(super) fn matrix(rows: usize, cols: usize, trans: bool) -> Matrix {
    Matrix {
        offset: 0,
        rows,
        cols,
        ld: cols,
        stride: rows * cols,
        trans,
    }
}

/// A product where no library has it. Buffers: result; operands. Every thread
/// works out one number.
const TIMES: &str = "
	const int side = 16;
	int across = (@n + side - 1) / side, tiles = across * ((@m + side - 1) / side);
	int t = int(bid) / tiles, q = int(bid) % tiles;
	int i = q / across * side + int(tid) / side, j = q % across * side + int(tid) % side;
	if (i >= @m || j >= @n) return;
	uint a = uint(@af) + uint(t) * uint(@as) + uint(i) * uint(@ar);
	uint b = uint(@bf) + uint(t) * uint(@bs) + uint(j) * uint(@bc);
	float s = 0.0f;
	EACH(l, @k) s += float(i0[a + uint(l) * uint(@ac)]) * float(i1[b + uint(l) * uint(@br)]);
	uint at = uint(@to) + (uint(t) * uint(@m) + uint(i)) * uint(@n) + uint(j);
	o0[at] = OUTPUT(@add != 0 ? s + float(o0[at]) : s);
";

/// Products of matrices, by the device's library where it has them.
pub(super) struct Times {
    /// Kernels by the numbers of a result and its operands.
    kinds: Vec<([Ty; 3], u64)>,
}

impl Times {
    pub fn new(dev: &dyn Driver, kinds: &[[Ty; 3]]) -> Result<Self> {
        let make = |&[out, a, b]: &[Ty; 3]| {
            let output = if out == Ty::Real { "real" } else { "float" };
            let t = Text {
                outs: &[out],
                ins: &[a, b],
                params: &[
                    "m", "n", "k", "af", "as", "ar", "ac", "bf", "bs", "br", "bc", "to", "add",
                ],
                body: TIMES,
            };
            let output = format!("#define OUTPUT {output}\n");
            let k = dev.compile(&source(dev.dialect(), &[&output], &t))?;
            Ok(([out, a, b], k))
        };
        Ok(Self {
            kinds: kinds.iter().map(make).collect::<Result<_>>()?,
        })
    }

    /// `batch` products of `a` and `b` of the `kind`th kind, one after another
    /// from number `to` of the result on. They are added to what is there if
    /// `add`.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        dev: &dyn Driver,
        kind: usize,
        (a, b): (Matrix, Matrix),
        to: usize,
        batch: usize,
        add: bool,
        bufs: [u64; 3],
        errors: &Mem,
    ) -> Result<()> {
        let sides = |m: &Matrix| {
            if m.trans {
                (m.cols, m.rows)
            } else {
                (m.rows, m.cols)
            }
        };
        let ((m, k), (_, n)) = (sides(&a), sides(&b));
        let short = dev.dialect().half;
        let (kinds, kernel) = self.kinds[kind];
        let g = Gemm {
            a,
            b,
            to,
            m,
            n,
            k,
            batch,
            half: kinds.map(|t| short && t == Ty::Real),
            add,
        };
        if dev.library(&g) {
            return product(dev, &g, bufs);
        }
        let steps = |m: &Matrix| if m.trans { [1, m.ld] } else { [m.ld, 1] };
        let ([ar, ac], [br, bc]) = (steps(&g.a), steps(&g.b));
        let params = [
            m,
            n,
            k,
            g.a.offset,
            g.a.stride,
            ar,
            ac,
            g.b.offset,
            g.b.stride,
            br,
            bc,
            to,
            usize::from(add),
        ];
        let groups = batch * m.div_ceil(16) * n.div_ceil(16);
        let groups = u32::try_from(groups).unwrap_or(u32::MAX);
        launch(dev, kernel, groups, &bufs, &params.map(int), errors)
    }
}
