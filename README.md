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
| `hypothesis` | t-tests (one-sample, Student, Welch, paired) with confidence intervals, one-way ANOVA, χ² goodness of fit and independence, Mann–Whitney U, Wilcoxon signed-rank, Kolmogorov–Smirnov (one and two sample) and Shapiro–Wilk, matching `scipy.stats` including its exact p-values; reusable `Workspace` for zero allocation |
| `descriptive` | Arithmetic, geometric, harmonic, weighted and trimmed means; median (low, high, grouped); mode and multimode; variance, standard deviation, range, IQR, MAD, CV, SEM; all 9 quantile definitions and percentile rank; moments, skewness and kurtosis (biased and unbiased); z-scores; covariance, Pearson, Spearman and Kendall τ-b; covariance and correlation matrices; frequency tables, histograms (Sturges, Scott, Freedman–Diaconis), entropy; `describe`; `OnlineStats` |

## Design rules

- **No panics on bad input.** Fallible functions return `Result<T, StatError>`.
- **NaN is rejected, not propagated.** Data containing NaN gives `StatError::NaNInput`.
- **Plain inputs.** Functions take `&[f64]`, so they work with whatever data the application already has.
- **Reproducible randomness.** Anything random takes an explicit `Rng`, so the same seed gives the same result.
- **Fast and allocation-free on hot paths.** Reductions never allocate; order statistics use `O(n)` selection with stack scratch for small inputs, and `*_in_place` / `*_sorted` forms avoid copies entirely. A counting-allocator test enforces this.
- **Zero dependencies.** No third-party crates, not even for tests or benchmarks. All the math is written from scratch. Parallel training will use `std::thread` behind an opt-in feature, and model save/load will use a format of our own.
- **Checked against references.** Tests compare special functions with mpmath at 50 digits, and statistics and linear algebra with SciPy and NumPy. Python is only a test oracle and never ships with the crate.

## Development

```sh
cargo test                 # unit, reference and doc tests
cargo clippy --all-targets
cargo bench                # std-only benchmarks; `cargo bench -- median` filters

# Regenerate reference values after adding a function (needs Python):
pip install numpy scipy mpmath
python3 scripts/gen_reference.py > tests/reference/data.rs
python3 scripts/gen_hypothesis.py > tests/reference/hypothesis.rs
```
