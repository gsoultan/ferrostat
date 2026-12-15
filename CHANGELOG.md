# Changelog

## Unreleased: hypothesis tests

- New `hypothesis` module matching `scipy.stats`: `ttest_1samp`,
  `ttest_ind` (Student and Welch), `ttest_rel` with
  `TTest::confidence_interval`; `f_oneway`; `chisquare`,
  `chi2_contingency`, `expected_freq`; `mannwhitneyu`; `wilcoxon`,
  `wilcoxon_paired`; `ks_1samp`, `ks_2samp`; `shapiro`. Each takes an
  `Alternative` where it has a direction and, for rank and KS tests, a
  `Method` (`Auto` follows SciPy's rules for exact versus asymptotic
  p-values).
- Null distributions `kolmogorov_smirnov_sf` (SciPy's `kstwo`),
  `smirnov_sf` (`ksone`) and `kolmogorov_sf` (`kstwobign`).
- `ferrostat::Alternative` (two-sided, less, greater), shared with
  resampling.
- t-tests, ANOVA and `chisquare` never allocate. Rank, KS, Shapiro–Wilk
  and contingency tests use stack scratch up to 512 values and have
  `*_with` forms taking a reusable `Workspace`, so repeated tests never
  allocate. Exact Mann–Whitney and Wilcoxon p-values build only the tail
  of the null distribution they need.

## Unreleased: resampling

### Added

- `resampling` module, following `scipy.stats.bootstrap` and
  `scipy.stats.permutation_test`:
  - `bootstrap`, `bootstrap_two_sample`, `bootstrap_paired`: percentile,
    basic and BCa intervals, two-sided or one-sided, with the standard
    error and the bootstrap distribution. The statistic is any closure.
  - `permutation_test_two_sample`, `permutation_test_paired` (sign flips),
    `permutation_test_correlation`: exact enumeration when the number of
    rearrangements fits in `n_resamples`, otherwise random, with SciPy's
    p-value rules (`(k + 1)/(n + 1)` and a relative tie tolerance).
  - `jackknife`: bias and standard error.
  - `Workspace`: reusable buffers; once sized, no call allocates.
  - `_par` twins of every bootstrap and random permutation test, run on any
    thread pool through the `Parallel` trait (ferrostat ships only the
    single-threaded `Serial`). Results are bit-identical to the serial
    functions at any thread count, and warmed-up calls never allocate.
- `Rng::stream(key, index)`: an independent generator per numbered task.
  Resample `i` always uses stream `i`, so results are reproducible and
  will stay bit-identical when resamples run in parallel.
- `Alternative` (crate root), shared by resampling and hypothesis tests.

## Unreleased: performance and robustness pass

### Breaking changes

- `StatError` is now `Copy + Eq + Hash` and `#[non_exhaustive]` (match it
  with a wildcard arm). `StatError::InvalidParameter` holds a
  `&'static str` instead of a `String`, so building an error never
  allocates.
- `Qr::new` on a matrix with fewer rows than columns now fails with
  `NotEnoughData { needed: cols, got: rows }` instead of `InvalidParameter`.
- `Rng::sample_indices(n, k)` with `k > n` now fails with
  `NotEnoughData { needed: k, got: n }`.
- `histogram` with an automatic rule (Sturges, Scott, Freedman–Diaconis)
  fails if the rule asks for more than `MAX_AUTO_BINS` (2²⁴) bins, and any
  rule fails cleanly instead of aborting if the bins cannot be allocated.
- Minimum supported Rust version is now 1.88.

### New allocation-free APIs

| Function | What it does |
|---|---|
| `quantile_in_place`, `quantiles_in_place`, `median_in_place`, `describe_in_place` | Work on a caller-owned buffer by reordering it (`O(n)` selection), no copy |
| `quantile_sorted`, `quantiles_sorted`, `median_sorted` | `O(1)` on data already sorted |
| `zscores_into`, `rank_into` | Write into a caller-provided slice |
| `OnlineStats::extend_from_slice` | Adds a whole batch at kernel speed, all-or-nothing on NaN |
| `Matrix::try_zeros` | Fallible allocation for sizes from untrusted input |

### Faster

- Reductions (mean, variance, moments, skewness, kurtosis, covariance,
  Pearson, weighted/geometric means) run fused multi-lane kernels with NaN
  detected inside the pass. None of them allocate any more.
- Median, quantiles, IQR, MAD and trimmed mean use `O(n)` partial selection
  instead of a full sort; copies of up to 512 values use the stack.
- `describe` does four passes plus selection instead of a sort and about a
  dozen passes.
- `kendall_tau` uses Knight's `O(n log n)` algorithm instead of `O(n²)`.
- `histogram` locates equal-width bins arithmetically.
- `dot`, LU, Cholesky and the Gram matrix run on contiguous rows.

### Fixed

- Quantile interpolation no longer overflows to `inf` when the two order
  statistics span more than `f64::MAX` (for example `-1e308` and `1e308`).
- The median and quantiles of equal subnormal values are returned exactly
  (halving each value used to underflow to 0).
- `mean` of data containing `inf` now returns `±inf` (or NaN for
  `inf − inf`) instead of always NaN.
- `Matrix::from_vec` checks `rows * cols` for overflow.
- Distributions and KDE (merged from the Python-parity work), found by the
  new hostile-input tests:
  - `Poisson` sampling no longer loops forever for `λ` above 2⁶⁴; means
    above 10¹⁵ use the normal limit.
  - `Binomial::entropy` no longer sums ~10¹¹ terms for huge `n`; variances
    above 10⁹ use the normal limit.
  - `Binomial` sampling no longer overflows (`n + 1`) for `n = u64::MAX`.
  - `Beta` quantiles for small shapes (e.g. `Beta(0.001, 0.001)`) returned
    NaN because the root lay below the smallest `f64`; they now converge.
  - `ln_gamma` and `beta_inc` keep precision for subnormal arguments.
- `quantile_cuts` works on a scratch copy without unchecked indexing and
  fails cleanly if the requested number of cuts cannot be allocated.
- Distribution parameter errors use static messages (no allocation).

### Safety and tooling

- Clippy denies `unwrap`, `expect`, `panic!` and `unreachable!` in library
  code; the `descriptive` module also denies unchecked indexing. The only
  panics left are the documented ones that mirror `std`: `Matrix` indexing
  and the `+ - *` operators (use `get`, `try_add`, `try_sub`, `matmul`).
- `distributions` and `density` also deny unchecked indexing.
- `tests/robustness.rs` feeds every public function (including all
  distributions and KDE kernels) seeded adversarial input
  (NaN, ±∞, −0.0, subnormals, values near `f64::MAX`, heavy ties, lengths
  around the stack threshold) and checks invariants.
- `tests/zero_alloc.rs` uses a counting allocator to prove the hot paths make
  no heap allocations, including distribution pdf/cdf/ppf, sampling into a
  buffer, and KDE evaluation.
- Benchmarks in `benches/` (`cargo bench`), using a small std-only harness so the crate has no third-party dependencies at all.
