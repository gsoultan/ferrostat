# ferrostat

Statistics and machine learning for Rust, written from scratch with zero dependencies.

ferrostat aims to cover what a standard statistics library offers, in the spirit of SciPy's `stats` module and R's base `stats` package, plus core machine learning, as a native Rust crate for Rust applications. The full scope and milestones are in [SPEC.md](SPEC.md).

> **Status:** v0.1 in progress. The numerical foundation and descriptive statistics are implemented and tested. Distributions, hypothesis tests, regression and machine learning come in later milestones.

## Example

```rust
use ferrostat::prelude::*;

let latency = [12.1, 15.3, 11.8, 40.2, 13.0];

let summary = describe(&latency)?;          // count, mean, std, quartiles, shape
println!("{summary:.2}");
let p90 = quantile(&latency, 0.9)?;         // R type 7 / NumPy default
let q = quantile_with(&latency, 0.9, QuantileMethod::MedianUnbiased)?;

// Streaming statistics in constant memory, mergeable across threads.
let mut online = OnlineStats::new();
for x in latency {
    online.push(x)?;
}

// Linear algebra and special functions are public too.
let a = Matrix::from_rows(&[vec![4.0, 1.0], vec![1.0, 3.0]])?;
let x = a.solve(&[1.0, 2.0])?;
let p = ferrostat::special::gamma_p(2.5, 1.0)?; // regularized incomplete gamma
```

## What's in v0.1

| Module | Contents |
|---|---|
| `linalg` | `Matrix` (row-major, cache-friendly matmul), LU with partial pivoting, Cholesky, Householder QR and least squares, symmetric eigendecomposition (Jacobi) |
| `random` | Seedable xoshiro256** (seeded by splitmix64), uniform, normal, exponential, gamma and beta sampling, shuffle, sampling without replacement, weighted choice, `jump` for parallel streams |
| `special` | gamma, ln-gamma, digamma, beta, ln-beta, regularized incomplete gamma and beta and their inverses, erf, erfc and their inverses, factorials, binomial coefficients |
| `numeric` | Root finding (bisection, Brent, Newton), adaptive Gauss–Legendre integration (finite and infinite ranges), minimization (Brent, Nelder–Mead, BFGS, Newton), numerical gradient and Hessian |
| `hypothesis` | t-tests (one-sample, Student, Welch, paired) with confidence intervals, one-way ANOVA, χ² goodness of fit and independence, Mann–Whitney U, Wilcoxon signed-rank, Kolmogorov–Smirnov (one and two sample), Shapiro–Wilk, two-way ANOVA (Type I/II/III), Tukey HSD and Games–Howell, Kruskal–Wallis, Friedman, Fisher's exact test (2×2 with odds-ratio intervals, and r×c), McNemar, the exact binomial test, Anderson–Darling, D'Agostino and Jarque–Bera normality tests, Bartlett, Levene and Fligner–Killeen, and Bonferroni/Holm/BH/BY p-value adjustment, matching `scipy.stats` including its exact p-values; reusable `Workspace` for zero allocation |
| `descriptive` | Arithmetic, geometric, harmonic, weighted and trimmed means; median (low, high, grouped); mode and multimode; variance, standard deviation, range, IQR, MAD, CV, SEM; all 9 quantile definitions and percentile rank; moments, skewness and kurtosis (biased and unbiased); z-scores; covariance, Pearson, Spearman and Kendall τ-b; covariance and correlation matrices; frequency tables, histograms (Sturges, Scott, Freedman–Diaconis), entropy; `describe`; `OnlineStats` |
| `bigfloat` (feature) | `BigFloat<L>`: arbitrary-precision binary floating point with a `64·L`-bit significand (`F128`, `F256`, `F512`, `F1024`), `Copy` and allocation-free. Correctly rounded `+ − × ÷` and conversions; `sqrt`, `exp`, `ln`, `pow`, trigonometric and hyperbolic functions, π and ln 2 to within a few units in the last place; decimal parsing and printing; plus gamma, ln-gamma, digamma, trigamma, beta, erf/erfc, regularized incomplete gamma and beta, and all their inverses |

## Arbitrary precision

When `f64` runs out of digits (far tails, huge parameters, exact test oracles), enable the `bigfloat` feature:

```toml
ferrostat = { version = "0.1", features = ["bigfloat"] }
```

```rust
use ferrostat::bigfloat::{special, F512};

let x = F512::from(30.0);
// erfc(30) ≈ 2.6e-393 underflows f64, but not a 512-bit float.
let tail = special::erfc(x);
println!("{tail:.40}");
```

The feature is pure Rust with no dependencies and is off by default, so it costs nothing unless you turn it on.

## Design rules

- **No panics on bad input.** Fallible functions return `Result<T, StatError>`.
- **NaN is rejected, not propagated.** Data containing NaN gives `StatError::NaNInput`.
- **Plain inputs.** Functions take `&[f64]`, so they work with whatever data the application already has.
- **Reproducible randomness.** Anything random takes an explicit `Rng`, so the same seed gives the same result.
- **Fast and allocation-free on hot paths.** Reductions never allocate; order statistics use `O(n)` selection with stack scratch for small inputs, and `*_in_place` / `*_sorted` forms avoid copies entirely. A counting-allocator test enforces this.
- **Zero dependencies.** No third-party crates, not even for tests or benchmarks. All the math is written from scratch. Parallel training will use `std::thread` behind an opt-in feature, and model save/load will use a format of our own.
- **Checked against exact references.** Every expected value in the test suite is computed at 512 bits with ferrostat's own arbitrary-precision arithmetic and rounded once to `f64`, so the tests hold the correctly rounded answers. The generator is pure Rust; no Python or third-party tool is involved.

## Development

```sh
cargo test                 # unit, reference and doc tests
cargo clippy --all-targets
cargo bench                # std-only benchmarks; `cargo bench -- median` filters

# Regenerate reference values after adding a function (pure Rust, 512-bit):
cargo run --release --features bigfloat --example gen_reference -- data > tests/reference/data.rs
cargo run --release --features bigfloat --example gen_reference -- distributions > tests/reference/distributions.rs
cargo run --release --features bigfloat --example gen_reference -- resampling > tests/reference/resampling.rs
cargo run --release --features bigfloat --example gen_reference -- hypothesis_extra > tests/reference/hypothesis_extra.rs
cargo run --release --features bigfloat --example gen_reference -- hypothesis_more > tests/reference/hypothesis_more.rs
rustfmt --edition 2021 tests/reference/*.rs

# Measure accuracy in ulps against 512-bit references
# (sections: special, distributions, descriptive, linalg):
cargo run --release --features bigfloat --example ulp_report

# Hypothesis-test references still come from SciPy (needs Python):
pip install numpy scipy mpmath
python3 scripts/gen_hypothesis.py > tests/reference/hypothesis.rs
```
