# Python parity: gap analysis and roadmap

ferrostat aims to give Rust applications what Python users get from
`statistics` (the standard library module), `scipy.stats` and
`statsmodels`, implemented natively in Rust with zero dependencies. Python
bindings are out of scope (see `SPEC.md`); Python is used only as a test
oracle.

Status key: ✅ done · 🟡 partial · ⬜ not started. "Phase" is the planned
release.

## 1. Python `statistics` module (standard library, 3.13)

| Python | ferrostat | Status |
|---|---|---|
| `mean`, `fmean(weights=)` | `mean`, `weighted_mean` | ✅ |
| `geometric_mean`, `harmonic_mean` | same names | ✅ |
| `median`, `median_low`, `median_high`, `median_grouped` | same names | ✅ |
| `mode`, `multimode` | same names | ✅ |
| `quantiles(n, method='exclusive'/'inclusive')` | `quantile_cuts(data, n, CutMethod)` | ✅ (this PR) |
| `stdev`, `pstdev`, `variance`, `pvariance` | `std_dev`, `pstd_dev`, `variance`, `pvariance` | ✅ |
| `covariance` | `covariance` | ✅ |
| `correlation(method='linear'/'ranked')` | `pearson` / `spearman` | ✅ |
| `linear_regression(proportional=)` | `linear_regression`, `linear_regression_through_origin` | ✅ (this PR) |
| `NormalDist` (pdf, cdf, inv_cdf, overlap, zscore, quantiles, samples, from_samples, `+ - * /`) | `distributions::Normal` | ✅ (this PR) |
| `kde(data, h, kernel, cumulative=)` (all 9 kernels) | `density::Kde` | ✅ (this PR) |
| `kde_random` | `Kde::sample` | ✅ (this PR) |

After this PR, everything in Python's `statistics` module has a ferrostat
equivalent.

## 2. `scipy.stats`

### Distributions (phase v0.2)

Common API on every distribution: `pdf`/`pmf`, `ln_pdf`/`ln_pmf`, `cdf`,
`sf`, `ppf`, `isf`, `mean`, `variance`, `std_dev`, `median`, `skewness`,
`kurtosis` (excess), `entropy`, `interval`, `sample`, `fill`, and `fit`
where a closed form or a short Newton solve exists.

| Distribution | Status |
|---|---|
| Normal, LogNormal, Uniform, Exponential, Gamma, Beta, χ², Student t, F | ✅ (this PR) |
| Binomial, Poisson | ✅ (this PR) |
| Cauchy, Laplace, Logistic, Weibull, Pareto, Gumbel, Rayleigh, Triangular | ⬜ v0.2 |
| Bernoulli, Geometric, Negative binomial, Hypergeometric, Discrete uniform, Categorical | ⬜ v0.2 |
| Multivariate normal, Multinomial, Dirichlet | ⬜ v0.2 |
| Studentized range (`studentized_range`: cdf, sf, pdf, ppf, isf) | ✅ `distributions::StudentizedRange` (`k ≤ 1000`, `df ≥ 1`) |
| Noncentral t / χ² / F | ⬜ v0.3 |
| Long tail of scipy's ~130 distributions (Burr, Johnson SU, Levy, …) | ⬜ on request |
| Generic `fit` by numerical MLE for any distribution (uses `numeric::minimize`) | ⬜ v0.2 |

### Hypothesis tests (phase v0.3)

| scipy.stats | Status |
|---|---|
| `ttest_1samp`, `ttest_ind` (Student, Welch), `ttest_rel`, with `confidence_interval()` | ✅ `hypothesis::ttest_*` (this PR) |
| `f_oneway` | ✅ `hypothesis::f_oneway` (this PR) |
| Two-way ANOVA (statsmodels `anova_lm`, Type I, II and III, with or without interaction, unbalanced) | ✅ `hypothesis::anova_twoway` (Type III with sum-to-zero contrasts) |
| `mannwhitneyu` (exact / asymptotic, tie and continuity corrections) | ✅ `hypothesis::mannwhitneyu` (this PR) |
| `wilcoxon` (one-sample and paired, exact / enumerated / asymptotic, `zero_method="wilcox"`) | ✅ `hypothesis::wilcoxon`, `wilcoxon_paired` (this PR); `pratt`/`zsplit` ⬜ |
| `kruskal`, `friedmanchisquare`, sign test | ✅ `hypothesis::kruskal`, `friedmanchisquare`; the sign test is `binomtest(k, n, 0.5)` |
| `chisquare` (with `f_exp`, `ddof`), `chi2_contingency` (Pearson, Yates), `contingency.expected_freq` | ✅ `hypothesis::chisquare`, `chi2_contingency`, `expected_freq` (this PR); `lambda_` ⬜ |
| `fisher_exact` (2×2 and r×c), `contingency.odds_ratio` (conditional and sample, with intervals), `binomtest` with `proportion_ci` (exact, Wilson, Wilson-cc), statsmodels `mcnemar` | ✅ `hypothesis::fisher_exact`, `fisher_exact_rxc` (exact enumeration, up to 2²⁵ tables), `odds_ratio`, `binomtest`, `mcnemar` |
| `shapiro` | ✅ `hypothesis::shapiro` (this PR) |
| `ks_1samp` / `kstest`, `ks_2samp` (exact and asymptotic, location and sign) | ✅ `hypothesis::ks_1samp`, `ks_2samp` (this PR) |
| `kstwo`, `ksone`, `kstwobign` survival functions | ✅ `kolmogorov_smirnov_sf`, `smirnov_sf`, `kolmogorov_sf` (this PR) |
| `anderson` (`norm`, `expon`, `logistic`, `gumbel_r`, `gumbel_l`; `method="interpolate"`), `jarque_bera`, `normaltest`, `skewtest`, `kurtosistest` | ✅ `hypothesis::anderson`, `jarque_bera`, `normaltest`, `skewtest`, `kurtosistest`; `weibull_min` and Monte Carlo p-values ⬜ |
| `levene`, `bartlett`, `fligner` (median, mean and trimmed centers) | ✅ `hypothesis::levene`, `bartlett`, `fligner` |
| `false_discovery_control` (BH, BY), Bonferroni/Holm (statsmodels `multipletests`) | ✅ `hypothesis::adjust_pvalues` |
| `tukey_hsd` (with `equal_var=False`: Games–Howell), `confidence_interval` | ✅ `hypothesis::tukey_hsd` |
| `pearsonr`/`spearmanr`/`kendalltau` with p-values | 🟡 coefficients done, p-values need t / normal (now available) |
| Effect sizes and power (statsmodels `stats.power`) | ⬜ |

### Resampling and intervals (phase v0.2)

| scipy.stats | Status |
|---|---|
| `bootstrap` (percentile, basic, BCa; one, two-sample and paired), `permutation_test` (independent, samples, pairings), jackknife | ✅ `resampling` |
| Intervals for mean, proportion (Wilson, Clopper–Pearson), variance | ⬜ |

### Descriptive extras

| scipy.stats | Status |
|---|---|
| `describe`, `moment`, `skew`, `kurtosis`, `zscore`, `iqr`, `sem`, `variation`, `entropy`, `rankdata`, `median_abs_deviation`, `trim_mean`, `mode` | ✅ |
| `gaussian_kde` | 🟡 `density::Kde` with Scott / Silverman bandwidths (this PR); multivariate KDE ⬜ |
| `differential_entropy`, `gmean`/`hmean`/`pmean` (power mean), `tmean`/`tvar` family, `sigmaclip`, `circmean`/`circvar` | ⬜ |
| `linregress` (slope, intercept, r, p, stderr) | 🟡 slope/intercept done; r, p and stderr come with v0.3 tests |

## 3. `statsmodels`

| statsmodels | Phase | Status |
|---|---|---|
| OLS with full summary (coef, se, t, p, CI, R², adj R², F, AIC, BIC) | v0.4 | ⬜ |
| WLS, GLS, polynomial, Ridge / Lasso / Elastic Net | v0.4 | ⬜ |
| Logit, Probit, GLM (Binomial, Poisson, Gamma, …) | v0.4 | ⬜ |
| Diagnostics: residuals, leverage, Cook's distance, VIF, Durbin–Watson, Breusch–Pagan | v0.4 | ⬜ |
| Robust standard errors (HC0–HC3) | v0.4 | ⬜ |
| Time series: ACF/PACF, Ljung–Box, ADF/KPSS, seasonal decompose, AR/ARIMA, Holt–Winters | v0.5 | ⬜ |
| Nonparametric: lowess, univariate KDE | v0.5 | 🟡 KDE done |
| Mixed models, survival (Kaplan–Meier, Cox), formulas (patsy-style) | later | ⬜ |

## Accuracy notes from this work

- Densities, CDFs and survival functions are tested against mpmath at 50
  digits, not SciPy, because SciPy is measurably off in places: the F
  inverse survival function at `q = 1e-12` by up to 4e-5 relative, the
  F(1, 1) survival function near 0 by 1e-9, the binomial `logpmf` for
  `n = 5000` by 2e-12, and the Poisson entropy at `λ = 10⁴` by 4e-4
  (its series does not converge). ferrostat matches mpmath in all of
  these.
- Known gap: the regularized incomplete gamma loses about `√a` ulps for
  very large `a` (Poisson tails at `λ = 10⁴` are good to ~1e-10, not
  1e-12). Temme's uniform asymptotic expansion would close this.

## Suggested order

1. **This PR**: finish Python `statistics` parity, plus the distributions
   that every test and model needs (Normal, t, χ², F, Gamma, Beta, …).
2. **v0.2**: remaining common distributions, generic MLE fit, confidence
   intervals and bootstrap.
3. **v0.3**: hypothesis tests with rich result structs, then p-values for
   correlations and `linregress`.
4. **v0.4**: OLS / GLM with statsmodels-style summaries.
5. **v0.5**: time series and the rest of density estimation.
