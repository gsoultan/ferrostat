# Changelog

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

### Safety and tooling

- Clippy denies `unwrap`, `expect`, `panic!` and `unreachable!` in library
  code; the `descriptive` module also denies unchecked indexing. The only
  panics left are the documented ones that mirror `std`: `Matrix` indexing
  and the `+ - *` operators (use `get`, `try_add`, `try_sub`, `matmul`).
- `tests/robustness.rs` feeds every public function seeded adversarial input
  (NaN, ±∞, −0.0, subnormals, values near `f64::MAX`, heavy ties, lengths
  around the stack threshold) and checks invariants.
- `tests/zero_alloc.rs` uses a counting allocator to prove the hot paths make
  no heap allocations.
- Criterion benchmarks in `benches/` (`cargo bench`).
