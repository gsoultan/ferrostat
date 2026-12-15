//! `tests/reference/data.rs`: special functions, descriptive statistics,
//! correlation and linear algebra.

use ferrostat::bigfloat::special as sp;

use crate::inputs::*;
use crate::mp::*;

fn special(out: &mut Vec<String>) {
    let xs = [
        0.001, 0.1, 0.5, 0.9, 1.5, 2.5, 3.7, 7.0, 10.3, 25.5, 60.1, 120.7, 170.2, -0.5, -1.3, -2.7,
        -10.25,
    ];
    let rows: Vec<_> = xs
        .iter()
        .map(|&x| vec![x, sp::gamma(f(x)).to_f64()])
        .collect();
    table(out, "GAMMA", &rows);
    let rows: Vec<_> = xs
        .iter()
        .chain(&[1000.5, 1e6])
        .map(|&x| vec![x, sp::ln_gamma(f(x)).to_f64()])
        .collect();
    table(out, "LN_GAMMA", &rows);
    let rows: Vec<_> = xs
        .iter()
        .chain(&[1000.5])
        .map(|&x| vec![x, sp::digamma(f(x)).to_f64()])
        .collect();
    table(out, "DIGAMMA", &rows);

    let ga = [0.1, 0.5, 1.0, 2.5, 7.0, 20.0, 100.0, 1000.0];
    let gx = [0.01, 0.3, 1.0, 2.0, 5.0, 10.0, 30.0, 110.0, 1050.0];
    let mut rows = Vec::new();
    for &a in &ga {
        for &x in &gx {
            let p = sp::gamma_p(f(a), f(x)).unwrap().to_f64();
            let q = sp::gamma_q(f(a), f(x)).unwrap().to_f64();
            rows.push(vec![a, x, p, q]);
        }
    }
    table(out, "GAMMA_PQ", &rows);
    let gp = [1e-10, 1e-4, 0.01, 0.2, 0.5, 0.8, 0.99, 1.0 - 1e-6];
    let mut rows = Vec::new();
    for &a in &ga {
        for &p in &gp {
            rows.push(vec![a, p, sp::gamma_p_inv(f(a), f(p)).unwrap().to_f64()]);
        }
    }
    table(out, "GAMMA_P_INV", &rows);
    let mut rows = Vec::new();
    for &a in &ga {
        for &q in &gp {
            rows.push(vec![a, q, sp::gamma_q_inv(f(a), f(q)).unwrap().to_f64()]);
        }
    }
    table(out, "GAMMA_Q_INV", &rows);

    let ba = [0.2, 0.5, 1.0, 2.0, 5.5, 30.0, 300.0];
    let bx = [0.001, 0.1, 0.35, 0.5, 0.77, 0.95, 0.999];
    let mut rows = Vec::new();
    for &a in &ba {
        for &b in &ba {
            for &x in &bx {
                rows.push(vec![
                    a,
                    b,
                    x,
                    sp::beta_inc(f(a), f(b), f(x)).unwrap().to_f64(),
                ]);
            }
        }
    }
    table(out, "BETA_INC", &rows);
    let bp = [1e-8, 0.01, 0.3, 0.5, 0.75, 0.99, 1.0 - 1e-8];
    let mut rows = Vec::new();
    for &a in &ba {
        for &b in &ba {
            for &p in &bp {
                rows.push(vec![
                    a,
                    b,
                    p,
                    sp::beta_inc_inv(f(a), f(b), f(p)).unwrap().to_f64(),
                ]);
            }
        }
    }
    table(out, "BETA_INC_INV", &rows);
    let mut rows = Vec::new();
    for &a in &ba {
        for &b in &ba {
            rows.push(vec![a, b, sp::ln_beta(f(a), f(b)).unwrap().to_f64()]);
        }
    }
    table(out, "LN_BETA", &rows);

    let ex = [
        -5.0, -2.0, -0.7, -1e-5, 1e-12, 0.01, 0.3, 0.5, 1.0, 1.7, 3.0, 5.5, 10.0, 26.0,
    ];
    let rows: Vec<_> = ex
        .iter()
        .map(|&x| vec![x, sp::erf(f(x)).to_f64(), sp::erfc(f(x)).to_f64()])
        .collect();
    table(out, "ERF", &rows);
    let ey = [
        -0.999999,
        -0.9,
        -0.3,
        1e-9,
        0.01,
        0.4,
        0.5,
        0.7,
        0.95,
        0.9999999999,
    ];
    let rows: Vec<_> = ey
        .iter()
        .map(|&y| vec![y, sp::erf_inv(f(y)).unwrap().to_f64()])
        .collect();
    table(out, "ERF_INV", &rows);
    let ez = [
        1e-300, 1e-100, 1e-20, 1e-5, 0.01, 0.3, 0.9, 1.0, 1.2, 1.7, 1.999,
    ];
    let rows: Vec<_> = ez
        .iter()
        .map(|&z| vec![z, sp::erfc_inv(f(z)).unwrap().to_f64()])
        .collect();
    table(out, "ERFC_INV", &rows);
}

// ---------------------------------------------------------------------------
// NumPy definitions
// ---------------------------------------------------------------------------

const METHODS: [&str; 9] = [
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
];

/// `numpy.quantile(sorted, q, method=…)`: the virtual index and gamma are
/// computed in `f64` exactly as NumPy does (they *define* the method), the
/// interpolation in high precision.
fn np_quantile(s: &[f64], q: f64, method: &str) -> f64 {
    np_quantile_f(s, q, method).to_f64()
}

fn np_quantile_f(s: &[f64], q: f64, method: &str) -> F {
    let n = s.len() as f64;
    let last = s.len() - 1;
    let take = |i: f64| -> F {
        let i = if i < 0.0 { 0 } else { (i as usize).min(last) };
        f(s[i])
    };
    let discrete = |index: f64, cond: &dyn Fn(f64, f64) -> bool| -> F {
        let prev = index.floor();
        let gamma = index - prev;
        take(if cond(gamma, index) { prev } else { prev + 1.0 })
    };
    let virtual_index = |alpha: f64, beta: f64| n * q + (alpha + q * (1.0 - alpha - beta)) - 1.0;
    let (vi, fix): (f64, fn(f64) -> f64) = match method {
        "inverted_cdf" => return discrete(n * q - 1.0, &|g, _| g == 0.0),
        "closest_observation" => {
            return discrete(n * q - 1.0 - 0.5, &|g, i| {
                g == 0.0 && i.floor() % 2.0 == 1.0
            })
        }
        "averaged_inverted_cdf" => (n * q - 1.0, |g| if g == 0.0 { 0.5 } else { 1.0 }),
        "interpolated_inverted_cdf" => (virtual_index(0.0, 1.0), |g| g),
        "hazen" => (virtual_index(0.5, 0.5), |g| g),
        "weibull" => (virtual_index(0.0, 0.0), |g| g),
        "linear" => ((n - 1.0) * q, |g| g),
        "median_unbiased" => (virtual_index(1.0 / 3.0, 1.0 / 3.0), |g| g),
        "normal_unbiased" => (virtual_index(3.0 / 8.0, 3.0 / 8.0), |g| g),
        _ => unreachable!(),
    };
    if vi >= n - 1.0 {
        return f(s[last]);
    }
    if vi < 0.0 {
        return f(s[0]);
    }
    let prev = vi.floor();
    let gamma = fix(vi - prev);
    let (a, b) = (f(s[prev as usize]), f(s[prev as usize + 1]));
    a + (b - a) * f(gamma)
}

/// `numpy.histogram(data, bins=rule)` counts.
fn np_histogram(d: &[f64], rule: &str) -> Vec<f64> {
    let s = sorted(d);
    let (lo, hi) = (s[0], s[s.len() - 1]);
    let n = d.len() as f64;
    let ptp = hi - lo;
    let width = match rule {
        "sturges" => ptp / (n.log2() + 1.0),
        "scott" => {
            let std = (ssd(d) / f(n)).sqrt().to_f64();
            (24.0 * std::f64::consts::PI.powf(0.5) / n).powf(1.0 / 3.0) * std
        }
        "fd" => {
            let iqr = np_quantile(&s, 0.75, "linear") - np_quantile(&s, 0.25, "linear");
            2.0 * iqr * n.powf(-1.0 / 3.0)
        }
        _ => unreachable!(),
    };
    let bins = if width != 0.0 {
        (ptp / width).ceil() as usize
    } else {
        1
    };
    // np.linspace(lo, hi, bins + 1)
    let step = (hi - lo) / bins as f64;
    let mut edges: Vec<f64> = (0..=bins).map(|i| i as f64 * step + lo).collect();
    edges[bins] = hi;
    let mut counts = vec![0.0; bins];
    for &x in d {
        let mut i = ((x - lo) / ptp * bins as f64) as usize;
        if i == bins {
            i -= 1;
        }
        if x < edges[i] {
            i -= 1;
        } else if x >= edges[i + 1] && i != bins - 1 {
            i += 1;
        }
        counts[i] += 1.0;
    }
    counts
}

fn descriptive(out: &mut Vec<String>) {
    let datasets: [(&str, &[f64]); 4] = [
        ("NORMAL", NORMAL),
        ("SKEWED", SKEWED),
        ("TIES", TIES),
        ("SMALL", SMALL),
    ];
    for (name, d) in &datasets {
        out.push(format!("pub const {name}: &[f64] = {};", arr(d)));
    }
    out.push(String::new());
    out.push(
        "pub struct Desc {
    pub mean: f64,
    pub variance: f64,
    pub pvariance: f64,
    pub std_dev: f64,
    pub median: f64,
    pub gmean: f64,
    pub hmean: f64,
    pub trim_mean_10: f64,
    pub skew_biased: f64,
    pub skew_unbiased: f64,
    pub kurt_biased: f64,
    pub kurt_unbiased: f64,
    pub moment3: f64,
    pub moment4: f64,
    pub iqr: f64,
    pub mad: f64,
    pub sem: f64,
    pub entropy: f64,
    pub quantiles: &'static [(f64, [f64; 9])],
    pub hist_sturges: &'static [f64],
    pub hist_scott: &'static [f64],
    pub hist_fd: &'static [f64],
}
"
        .into(),
    );
    let ps = [0.0, 0.01, 0.1, 0.25, 0.3, 0.5, 0.66, 0.75, 0.9, 0.99, 1.0];
    for (name, d) in &datasets {
        let n = d.len();
        let nf = fu(n as u64);
        let s = sorted(d);
        let pos = d.iter().all(|&x| x > 0.0);
        let ss = ssd(d);
        let var = ss / fu(n as u64 - 1);
        let (m2, m3, m4) = (
            central_moment(d, 2),
            central_moment(d, 3),
            central_moment(d, 4),
        );
        let g1 = m3 / m2.powf(f(1.5));
        let g2 = m4 / (m2 * m2) - f(3.0);
        let skew_unbiased = g1 * (nf * (nf - F::ONE)).sqrt() / (nf - f(2.0));
        let kurt_unbiased =
            ((nf + F::ONE) * g2 + f(6.0)) * (nf - F::ONE) / ((nf - f(2.0)) * (nf - f(3.0)));
        let cut = (0.1 * n as f64) as usize;
        let trim = mean(&s[cut..n - cut]);
        let med = median(d);
        let dev: Vec<f64> = d.iter().map(|&x| (f(x) - med).abs().to_f64()).collect();
        // The deviations are formed in high precision and rounded; the
        // median of them is then exact up to that one rounding.
        let mad = median(&dev);
        let abs_sum = sum(d.iter().map(|&x| f(x).abs()));
        let entropy = -sum(d.iter().map(|&x| {
            let p = f(x).abs() / abs_sum;
            if p.is_zero() {
                F::ZERO
            } else {
                p * p.ln()
            }
        }));
        let gmean = if pos {
            (sum(d.iter().map(|&x| f(x).ln())) / nf).exp().to_f64()
        } else {
            f64::NAN
        };
        let hmean = if pos {
            (nf / sum(d.iter().map(|&x| F::ONE / f(x)))).to_f64()
        } else {
            f64::NAN
        };
        let iqr = (np_quantile_f(&s, 0.75, "linear") - np_quantile_f(&s, 0.25, "linear")).to_f64();
        let vals = [
            ("mean", mean(d).to_f64()),
            ("variance", var.to_f64()),
            ("pvariance", (ss / nf).to_f64()),
            ("std_dev", var.sqrt().to_f64()),
            ("median", med.to_f64()),
            ("gmean", gmean),
            ("hmean", hmean),
            ("trim_mean_10", trim.to_f64()),
            ("skew_biased", g1.to_f64()),
            ("skew_unbiased", skew_unbiased.to_f64()),
            ("kurt_biased", g2.to_f64()),
            ("kurt_unbiased", kurt_unbiased.to_f64()),
            ("moment3", m3.to_f64()),
            ("moment4", m4.to_f64()),
            ("iqr", iqr),
            ("mad", mad.to_f64()),
            ("sem", (var.sqrt() / nf.sqrt()).to_f64()),
            ("entropy", entropy.to_f64()),
        ];
        out.push(format!("pub const {name}_DESC: Desc = Desc {{"));
        for (k, v) in vals {
            out.push(format!("    {k}: {},", lit(v)));
        }
        let rows: Vec<String> = ps
            .iter()
            .map(|&p| {
                let qs: Vec<String> = METHODS.iter().map(|m| lit(np_quantile(&s, p, m))).collect();
                format!("({}, [{}])", lit(p), qs.join(", "))
            })
            .collect();
        out.push(format!("    quantiles: &[{}],", rows.join(", ")));
        for (rule, key) in [
            ("sturges", "hist_sturges"),
            ("scott", "hist_scott"),
            ("fd", "hist_fd"),
        ] {
            out.push(format!("    {key}: {},", arr(&np_histogram(d, rule))));
        }
        out.push("};\n".into());
    }
}

// ---------------------------------------------------------------------------
// Correlation
// ---------------------------------------------------------------------------

fn pearson(x: &[f64], y: &[f64]) -> F {
    let (mx, my) = (mean(x), mean(y));
    let sxy = sum(x.iter().zip(y).map(|(&a, &b)| (f(a) - mx) * (f(b) - my)));
    let sxx = sum(x.iter().map(|&a| (f(a) - mx).square()));
    let syy = sum(y.iter().map(|&b| (f(b) - my).square()));
    sxy / (sxx * syy).sqrt()
}

/// Average ranks (1-based), exact halves.
fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

fn spearman(x: &[f64], y: &[f64]) -> F {
    pearson(&ranks(x), &ranks(y))
}

/// Kendall's tau-b by direct pair counting.
fn kendall(x: &[f64], y: &[f64]) -> F {
    let n = x.len();
    let (mut c, mut d, mut tx, mut ty) = (0i64, 0i64, 0i64, 0i64);
    for i in 0..n {
        for j in i + 1..n {
            let sx = (x[i] - x[j]).partial_cmp(&0.0).unwrap() as i64;
            let sy = (y[i] - y[j]).partial_cmp(&0.0).unwrap() as i64;
            if sx == 0 {
                tx += 1;
            }
            if sy == 0 {
                ty += 1;
            }
            match sx * sy {
                1 => c += 1,
                -1 => d += 1,
                _ => {}
            }
        }
    }
    let n0 = (n * (n - 1) / 2) as i64;
    F::from(c - d) / (F::from(n0 - tx) * F::from(n0 - ty)).sqrt()
}

fn correlation(out: &mut Vec<String>) {
    let (x, y) = (&NORMAL[..40], SKEWED);
    let (mx, my) = (mean(x), mean(y));
    let cov = sum(x.iter().zip(y).map(|(&a, &b)| (f(a) - mx) * (f(b) - my))) / fu(39);
    out.push(format!(
        "pub const CORR: (f64, f64, f64, f64) = {};",
        tup(&[
            cov.to_f64(),
            pearson(x, y).to_f64(),
            spearman(x, y).to_f64(),
            kendall(x, y).to_f64()
        ])
    ));
    let t = TIES;
    let rev: Vec<f64> = t.iter().rev().map(|v| v * v).collect();
    out.push(format!(
        "pub const CORR_TIES: (f64, f64) = {};\n",
        tup(&[spearman(t, &rev).to_f64(), kendall(t, &rev).to_f64()])
    ));
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

/// Eigenvalues of a symmetric matrix by cyclic Jacobi rotations, descending.
fn jacobi_eigenvalues(a: &[F], n: usize) -> Vec<F> {
    let mut a = a.to_vec();
    for _sweep in 0..100 {
        let off = sum((0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j].square()));
        let diag = sum((0..n).map(|i| a[i * n + i].square()));
        if off.is_zero() || off < diag * F::exp2i(-1000) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.is_zero() {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / apq.mul_2exp(1);
                let sign = if theta.is_sign_negative() {
                    -F::ONE
                } else {
                    F::ONE
                };
                let t = sign / (theta.abs() + (theta * theta + F::ONE).sqrt());
                let c = F::ONE / (t * t + F::ONE).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut ev: Vec<F> = (0..n).map(|i| a[i * n + i]).collect();
    ev.sort_by(|x, y| y.partial_cmp(x).unwrap());
    ev
}

fn cholesky(a: &[F], n: usize) -> Vec<F> {
    let mut l = vec![F::ZERO; n * n];
    for j in 0..n {
        let s = a[j * n + j] - sum((0..j).map(|k| l[j * n + k].square()));
        l[j * n + j] = s.sqrt();
        for i in j + 1..n {
            let s = a[i * n + j] - sum((0..j).map(|k| l[i * n + k] * l[j * n + k]));
            l[i * n + j] = s / l[j * n + j];
        }
    }
    l
}

fn linalg(out: &mut Vec<String>) {
    let n = 6;
    let a = mat(MAT_A);
    let b = mat(VEC_B);
    let (x, det) = gauss(&a, n, &b, 1);
    let mut id = vec![F::ZERO; n * n];
    for i in 0..n {
        id[i * n + i] = F::ONE;
    }
    let (inv, _) = gauss(&a, n, &id, n);
    // A Aᵀ + 6 I, rounded once; the decompositions below use the rounded
    // matrix, exactly what the tests feed to ferrostat.
    let spd: Vec<f64> = (0..n * n)
        .map(|ij| {
            let (i, j) = (ij / n, ij % n);
            let v = sum((0..n).map(|k| a[i * n + k] * a[j * n + k]))
                + if i == j { f(6.0) } else { F::ZERO };
            v.to_f64()
        })
        .collect();
    let spd_mp = mat(&spd);
    let chol = cholesky(&spd_mp, n);
    let eig = jacobi_eigenvalues(&spd_mp, n);

    let (rows, cols) = (20, 5);
    let t = mat(MAT_TALL);
    let y = mat(VEC_Y);
    let ata: Vec<F> = (0..cols * cols)
        .map(|ij| {
            let (i, j) = (ij / cols, ij % cols);
            sum((0..rows).map(|r| t[r * cols + i] * t[r * cols + j]))
        })
        .collect();
    let aty: Vec<F> = (0..cols)
        .map(|i| sum((0..rows).map(|r| t[r * cols + i] * y[r])))
        .collect();
    let (beta, _) = gauss(&ata, cols, &aty, 1);
    let col = |j: usize| -> Vec<f64> { (0..rows).map(|r| MAT_TALL[r * cols + j]).collect() };
    let mut cov = Vec::new();
    let mut corr = Vec::new();
    for i in 0..cols {
        for j in 0..cols {
            let (ci, cj) = (col(i), col(j));
            let (mi, mj) = (mean(&ci), mean(&cj));
            let c = sum(ci.iter().zip(&cj).map(|(&u, &v)| (f(u) - mi) * (f(v) - mj)))
                / fu(rows as u64 - 1);
            cov.push(c);
            corr.push(pearson(&ci, &cj));
        }
    }
    out.push(format!("pub const MAT_A: &[f64] = {};", arr(MAT_A)));
    out.push(format!("pub const VEC_B: &[f64] = {};", arr(VEC_B)));
    out.push(format!(
        "pub const SOLVE_AB: &[f64] = {};",
        arr(&to_f64s(&x))
    ));
    out.push(format!("pub const DET_A: f64 = {};", litf(det)));
    out.push(format!(
        "pub const INV_A: &[f64] = {};",
        arr(&to_f64s(&inv))
    ));
    out.push(format!("pub const MAT_SPD: &[f64] = {};", arr(&spd)));
    out.push(format!(
        "pub const CHOL_SPD: &[f64] = {};",
        arr(&to_f64s(&chol))
    ));
    out.push(format!(
        "pub const EIG_SPD: &[f64] = {};",
        arr(&to_f64s(&eig))
    ));
    out.push(format!("pub const MAT_TALL: &[f64] = {};", arr(MAT_TALL)));
    out.push(format!("pub const VEC_Y: &[f64] = {};", arr(VEC_Y)));
    out.push(format!(
        "pub const LSTSQ: &[f64] = {};",
        arr(&to_f64s(&beta))
    ));
    out.push(format!(
        "pub const COV_TALL: &[f64] = {};",
        arr(&to_f64s(&cov))
    ));
    out.push(format!(
        "pub const CORR_TALL: &[f64] = {};",
        arr(&to_f64s(&corr))
    ));
}

pub fn run() {
    let mut out = vec![
        "// @generated by `cargo run --release --features bigfloat --example gen_reference -- data`."
            .to_string(),
        "// Every value is computed with ferrostat::bigfloat at 512 bits and rounded once. Do not edit.\n"
            .to_string(),
        "#![allow(clippy::all, clippy::unreadable_literal, dead_code)]\n".to_string(),
    ];
    special(&mut out);
    descriptive(&mut out);
    correlation(&mut out);
    linalg(&mut out);
    println!("{}", out.join("\n"));
}
