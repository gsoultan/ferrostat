# ferrostat specification

This is the plan for ferrostat, agreed in the design conversation that started the project. It is the reference for scope and milestones; tick items off as they land.

## Goal

A **pure Rust** statistics and machine learning library for Rust applications:

- **From scratch.** All the math is implemented in this crate: no `faer`, `nalgebra` or `statrs`.
- **No Python.** The library is for Rust applications, with no Python bindings, and its test references are generated in pure Rust too.
- **Complete.** It should cover everything a standard statistics library offers, the way SciPy's `stats` module and R's base `stats` package do. It uses Rust's full standard library (no `no_std` restriction).
- **Machine learning parity with mimir.** Every algorithm in the mimir Go framework, deep learning included, is in scope (decision of 2026-12-17; roadmap in the project's `mimir-parity/ROADMAP.md`). Plotting stays out of scope.

## Design rules

- **Errors, never panics.** Every fallible function returns `Result<T, StatError>`, with variants such as `EmptyInput`, `NaNInput`, `SingularMatrix` and `InvalidParameter`, so bad input cannot crash an application.
- **NaN policy: reject.** Data containing `NaN` is an error (`StatError::NaNInput`). Scalar special functions behave like `f64` methods and return `NaN` outside their domain.
- **Plain inputs.** Functions take `&[f64]` and a small `Matrix` type of our own, so the library works with whatever data the application already has.
- **Typed models.** Unfitted and fitted models are different types (`LogisticRegression` becomes `FittedLogisticRegression` after `fit`), so predicting with an untrained model does not compile.
- **Builders for configuration**, then `fit`, then `predict`/`transform` (traits `Fit`, `Predict`, `Transform`).
- **Rich results.** Tests and models return result structs (statistic, p-value, degrees of freedom, confidence interval) that implement `Display`, not bare floats.
- **Reproducible randomness.** The crate has its own seedable RNG; anything random takes it explicitly.
- **Only approved dependencies.** No third-party crate unless the maintainer names it. Two are approved, neither with dependencies of its own: [looma](https://crates.io/crates/looma), a zero-allocation data-parallel runtime, which is always on and runs every multi-core loop, and `mim`, the reader and writer of [`.mim` model files](https://github.com/gsoultan/mimir-model) (decision of 2026-12-22). `mim` comes from git, so publishing on crates.io waits for it. Everything else is built on `std`:
  - Saving and loading trained models uses a small versioned format of our own.
- **Performance contract.** Prediction, transforms and metrics have allocation-free `*_into` forms; fits allocate their buffers once and nothing per iteration; parallel sums use a fixed block order, so results are bit-identical on any number of threads; every iterative algorithm has an iteration cap and reports `NoConvergence` instead of hanging.
- **Trustworthy numbers.** Every function is checked against reference values in the test suite.

## Usage sketch

```rust
use ferrostat::prelude::*;

let s = describe(&latency)?;
let p99 = quantile(&latency, 0.99)?;

let n = Normal::new(0.0, 1.0)?;
let p = n.cdf(1.96);

let t = ttest_welch(&group_a, &group_b)?;
if t.p_value < 0.05 { /* ... */ }
println!("{t}");

let model = LogisticRegression::builder()
    .l2(0.1)
    .max_iter(200)
    .build()
    .fit(&x_train, &y_train)?;
let pred = model.predict(&x_test)?;
```

## Module layout

```
ferrostat/
├── linalg         Matrix, LU, Cholesky, QR, eigen, SVD
├── random         seedable RNG, shuffling, sampling
├── special        gamma, beta, erf and friends (power every p-value)
├── numeric        root finding, integration, optimization
├── descriptive    describe, quantile, correlation, OnlineStats
├── distributions  continuous and discrete distributions
├── hypothesis     parametric, non-parametric and categorical tests
├── resampling     confidence intervals, bootstrap, permutation, jackknife
├── regression     OLS, GLMs, regularized models, diagnostics
├── timeseries     moving averages, ACF/PACF, ARIMA
├── density        kernel density estimation
├── ml             supervised and unsupervised estimators
├── survival       Kaplan–Meier, concordance, Cox PH, random survival forests
├── recommend      ALS matrix factorization (implicit and explicit feedback)
├── rules          Apriori frequent itemsets and association rules
├── forecast       Holt–Winters, Croston, global boosted forecaster, events, hierarchical reconciliation
├── tensor         tensors and reverse-mode autograd (tape, broadcasting, matmul, conv)
├── engine         lazy tensor graph with fusion, memory planning and autograd (mimir's engine)
├── model          .mim model files, sessions, weights by name
├── train          training loop, metrics, checkpoints (mimir's nn.Fit)
├── data           batches from memory, CSV, Parquet and IDX files
├── parquet        Parquet reader
├── codec          gzip, Snappy and Zstandard decoders
├── automl         model search over every family, greedy ensemble blends
├── preprocessing  scalers, encoders, splitting
├── model_selection  cross-validation, grid search
└── metrics        classification and regression metrics
```

## Scope

### 1. Descriptive statistics (v0.1)

- [x] Averages: arithmetic, geometric, harmonic, weighted and trimmed mean.
- [x] Median (plus low, high and grouped), mode and multimode.
- [x] Spread: variance and standard deviation (sample and population), range, IQR, median absolute deviation, coefficient of variation, standard error.
- [x] Quantiles with all 9 standard methods (R types 1–9) and percentile rank.
- [x] Skewness, kurtosis, raw and central moments, each biased and unbiased.
- [x] z-scores.
- [x] Covariance; Pearson, Spearman and Kendall τ-b correlation; covariance and correlation matrices.
- [x] Frequency tables, histograms with automatic binning (Sturges, Scott, Freedman–Diaconis), cumulative frequencies, entropy.
- [x] Streaming `OnlineStats` (constant memory, mergeable).
- [x] `describe` summary.

### 2. Probability distributions (v0.2)

Every distribution gets the same API: `pdf`/`pmf`, `ln_pdf`, `cdf`, `sf`, `ppf`, `isf`, `mean`, `variance`, `skewness`, `kurtosis`, `entropy`, `sample`, and `fit` from data (maximum likelihood or method of moments).

- [x] Continuous, first batch: Normal (with Python `NormalDist` parity), LogNormal, Uniform, Exponential, Gamma, Beta, χ², Student-t, F.
- [x] mimir's set: Laplace, Multivariate Normal, Dirichlet, and closed-form KL divergences (Normal, MVN, Bernoulli, categorical, Uniform, Exponential, Laplace, Gamma, Beta, Dirichlet, Poisson).
- [ ] Continuous, rest: Cauchy, Logistic, Weibull, Pareto, Gumbel, Rayleigh, Triangular.
- [x] Discrete, first batch: Binomial, Poisson.
- [x] Discrete, mimir's set: Bernoulli, Categorical.
- [ ] Discrete, rest: Geometric, Negative Binomial, Hypergeometric, Discrete Uniform, Multinomial.

### 3. Hypothesis testing (v0.3)

- [ ] Parametric: z-test; t-tests (one-sample, two-sample, paired, Welch); ANOVA (one-way and two-way); F-test for equal variances.
- [ ] Non-parametric: Mann-Whitney U, Wilcoxon signed-rank, Kruskal-Wallis, Friedman, sign test.
- [ ] Categorical: χ² goodness-of-fit and independence, Fisher's exact, McNemar, exact binomial, proportion z-test.
- [ ] Normality: Shapiro-Wilk, Anderson-Darling, Kolmogorov-Smirnov (one- and two-sample), Jarque-Bera, D'Agostino K².
- [ ] Equal variances: Levene, Bartlett.
- [ ] Multiple comparisons: Bonferroni, Holm, Benjamini-Hochberg, Tukey HSD.
- [ ] Effect sizes and power: Cohen's d, Hedges' g, η², Cramér's V, power and sample-size calculations.

### 4. Confidence intervals and resampling (v0.2)

- [ ] Confidence intervals for a mean, a difference of means, a proportion (Wilson, Clopper-Pearson) and a variance.
- [x] Bootstrap (percentile, basic and BCa), permutation tests, jackknife.

### 5. Regression and statistical models (v0.4)

- [ ] OLS with a full summary: coefficients, standard errors, t, p, confidence intervals, R², adjusted R², F-statistic, AIC, BIC.
- [x] Ridge, Lasso, Elastic Net (`ml::LinearRegression`).
- [ ] Weighted least squares, polynomial regression.
- [x] Logistic regression, binary and multinomial, L1/L2 (`ml::LogisticRegression`).
- [ ] GLMs (Poisson, Gamma, Binomial families).
- [ ] Diagnostics: residuals, leverage, Cook's distance, VIF, Durbin-Watson.

### 6. Time series and density estimation (v0.5)

- [ ] Moving averages, EMA, differencing.
- [ ] ACF, PACF, Ljung-Box test.
- [ ] Seasonal decomposition, AR, ARIMA.
- [x] Kernel density estimation (univariate, nine kernels as in Python's `statistics.kde`) with Scott and Silverman bandwidths.

### 7. Machine learning (v0.6+)

- [x] Supervised: k-NN, Gaussian/Multinomial/Bernoulli Naive Bayes.
- [x] Supervised: decision tree, random forest, gradient boosting (histogram-based).
- [x] Trees: missing values (learned default direction), categorical splits on sets of categories, XGBoost model import (JSON, UBJSON) and parameter mapping.
- [x] Anomaly detection: isolation forest.
- [x] Supervised: support vector machines (kernel SVC and SVR, linear SVC).
- [x] Unsupervised: k-means (greedy k-means++, Hamerly-accelerated Lloyd).
- [x] Unsupervised: DBSCAN, hierarchical clustering (Ward, complete, average, single), Gaussian mixture models, PCA.
- [x] Anomaly detection: local outlier factor.
- [x] Clustering metrics: silhouette, Calinski–Harabasz, Davies–Bouldin.
- [x] Preprocessing: standard and min-max scalers, train/test split.
- [ ] Preprocessing: one-hot encoding.
- [x] Model selection: k-fold and stratified k-fold.
- [ ] Model selection: grid search.
- [x] Metrics: confusion matrix, precision, recall, F1, ROC-AUC, log-loss, MSE, MAE, R².
- [x] Survival analysis: Kaplan–Meier with Greenwood bands, Harrell's concordance, Cox proportional hazards (Efron ties), random survival forests.
- [x] Recommendations: ALS matrix factorization (Hu–Koren–Volinsky implicit feedback; weighted-λ ratings).
- [x] Association rules: Apriori with support, confidence and lift.
- [x] Forecasting: damped Holt–Winters, Croston (SBA, TSB), a global gradient-boosted forecaster with known-ahead inputs and holiday events, hierarchical reconciliation (bottom-up, OLS, structural WLS, MinT).
- [x] Tensors and autograd: f32/f64 tensors up to 6-D, a tape with pooled buffers, broadcasting element-wise ops, batched matmul, reductions, softmax, shape ops, gather/scatter, sort/top-k, cumulative ops, `where`, embedding lookup, fused cross-entropy, layer norm, conv1d/2d/3d, pooling, Gamma and Poisson draws, batched linear algebra (solve, Cholesky, inverse, det, QR, eigh, SVD) and FFTs, all with gradients; dual-number forward mode, VJP/JVP, Jacobian, Hessian, checkpointing, vmap and scan; bf16/f16 storage and Q8_0/Q4_K/Q6_K quantized weights with AVX2 and AVX-512 VNNI products.
- [x] Lazy engine: a graph of f32/i32/bf16/f16 operations, convolutions, attention, scans, sorts, FFTs and linear algebra included, with memory-mapped and quantized weights, elementwise fusion, views, memory planning, in-place updates, plan replay without allocation, and gradients of any order, bit-identical to mimir's portable CPU kernels.
- [x] Neural networks: linear, convolution (1-D/2-D/3-D, transposed 1-D), embedding, layer/RMS/batch/group norm, upsampling, LoRA, graph convolutions (GCN, GraphSAGE, GAT), dropout, RNN/LSTM/GRU, multi-head attention and transformer blocks; 15 losses; 10 optimizers with PyTorch's update rules and gradient clipping; learning-rate schedules; parameter checkpoints.
- [x] Vision: ResNet-18/34/50, MobileNetV2, ViT, U-Net, a CenterNet-style detector, box utilities (IoU, NMS, GIoU loss, mAP), mean IoU.
- [x] Audio: FFT of any length, WAV in and out, resampling, spectrogram, mel filterbank, log mel spectrogram, MFCC, a CNN sound classifier.
- [x] Reinforcement learning: PPO, DQN (double Q, target network), CartPole and Chain environments, fitted Q-iteration and doubly robust off-policy evaluation from logs.
- [x] Large language models: Llama/Qwen/Gemma-style decoders (GQA, RoPE, sliding windows, soft caps), training loss with learn masks, KV-cache decoding, top-k/top-p sampling, LoRA fine-tuning, save and merge.
- [x] Text: BERT's WordPiece tokenizer (matches Hugging Face), vocabulary building, BERT encoder and classifier with padding masks.
- [x] Training loop with checkpoints, replicas and memory budgets, and data streams from memory, CSV, Parquet and IDX files, compressed or not (mimir's `nn.Fit` and `data`).
- [x] Model files: every operation and composite of `.mim`, weights by name, and language models (Llama, Qwen 2/3, Gemma 2/3, Phi 3) that generate, score, fine-tune with LoRA, merge, quantize and save.
- [x] Networks of `.mim` files: encoders for search and re-rankers (BERT, Nomic BERT, XLM-RoBERTa), CLIP, Whisper, and a vision-language model of CLIP and a language model, with training of its projector and of LoRA pairs.
- [x] Sharding of the engine's tensors over a mesh of devices: data-parallel, tensor-parallel and fully sharded training, with results of one device.
- [x] GPUs for the engine and every model on it: CUDA, ROCm and Metal, with kernels generated from the graph, loaded at run time without a crate or a link dependency.
- [ ] Engine, later (mimir engine port): GGUF import.
- [x] AutoML: search over boosted trees, forests, linear models, SVMs, k-NN and naive Bayes by cross-validated log loss or RMSE (held-out fifth past 20 000 rows), with greedy ensemble selection (Caruana et al. 2004).
- [x] Multi-core fitting and prediction on looma.
- [x] Fitting on shares of the rows: gradient boosting across processes from shared histogram sums (a `Group` trait), and merging forests, boosted ensembles and linear models fit apart.
- [ ] Model save/load in our own format.

### 8. Numerical foundation (v0.1, public)

- [x] Linear algebra: matrix type, LU, Cholesky, QR, eigendecomposition (symmetric, Jacobi).
- [ ] SVD (deferred from v0.1).
- [x] Special functions: gamma, log-gamma, digamma, beta, incomplete gamma and beta and their inverses, erf, erfc, inverse erf, log-factorial, binomial coefficients.
- [x] Numerical methods: root finding, numerical integration, optimization (Nelder-Mead, BFGS, Newton) for maximum-likelihood fitting.
- [x] Random numbers: seedable RNG (xoshiro256** seeded by splitmix64) with normal, gamma and beta sampling. Sampling for every distribution arrives with v0.2.

## Algorithm choices

| Area | Choice |
|---|---|
| Matrix multiply | Row-major storage, `i-k-j` loop order |
| General solve | LU with partial pivoting |
| SPD solve (Ridge, IRLS) | Cholesky |
| Least squares | Corrected semi-normal equations (parallel Gram + Cholesky + refinement from the rows); Householder QR when cond(XᵀX) > 1e8 |
| Symmetric eigen (PCA) | Cyclic Jacobi |
| RNG | xoshiro256**, seeded by splitmix64; Box–Muller normals; Marsaglia–Tsang gamma |
| ln Γ | Lanczos (g = 7, n = 9) |
| Incomplete gamma | Series for x < a + 1, Lentz continued fraction otherwise |
| Incomplete beta | Lentz continued fraction with symmetry swap |
| Inverse CDFs | Newton steps safeguarded by bisection |
| Variance | Corrected two-pass in batch; Welford (with higher moments) when streaming |
| Quantiles | Hyndman & Fan types 1–9, default type 7 |
| Logistic regression | Newton (IRLS) / proximal Newton with coordinate descent for L1; FISTA beyond 1 000 parameters; log-sum-exp for stability |
| Lasso | Coordinate descent with soft-thresholding on the Gram matrix |
| Decision trees, forests, boosting | Features binned once into ≤ 256 quantile bins (one byte per value); per-node histograms built in parallel across features, the larger child by subtraction; best-first growth; exact CART midpoint thresholds; XGBoost's second-order gain for boosting; missing values in a code of their own, tried on both sides; categories sorted by their statistics and cut (Fisher 1958) |
| Neighbourhoods (DBSCAN, LOF) | k-d tree with per-node bounding boxes, median splits on the widest dimension, any Minkowski distance |
| Hierarchical clustering | Nearest-neighbour chain: on centroids for Ward (O(n) memory), on the condensed matrix with Lance–Williams updates for complete and average; Prim's MST for single |
| Gaussian mixture | EM from a k-means start; Cholesky factors per component; parallel E- and M-steps summed in fixed blocks |
| Kernel SVM (SVC, SVR) | libsvm's SMO with second-order working-set selection (WSS3), an LRU cache of kernel rows, gradient updates in parallel; one-vs-one for several classes |
| Linear SVM | Primal Newton with the exact generalized Hessian (squared hinge, rows ≥ features) or liblinear's dual coordinate descent with shrinking; one-vs-rest |
| Cox proportional hazards | Newton on the Efron partial likelihood over standardized columns, step halving; risk-set sums in two parallel passes (block totals, then each block from its prefix offset); Breslow baseline in Efron's form |
| Random survival forest | randomForestSRC's rule: log-rank statistic over random cut points of √d random columns, Nelson–Aalen leaves, mortality as risk, out-of-bag concordance |
| Concordance index | One sort and a Fenwick tree over risk ranks, exact integer counts: O(n log n) |
| ALS | Exact per-row Cholesky solves; implicit feedback shares YᵀY (parallel Gram in fixed blocks) and adds only each row's extra confidence; events in CSR built by counting sort, duplicates summed |
| Apriori | Dense renumbering of frequent items; pairs in a triangular count array; larger candidates in a sorted flat array, counted per basket by a prefix-pruned subset walk, in parallel blocks |
| Holt–Winters | Damped additive trend and season; coordinate pattern search on the one-step SSE, mimir's coarse steps continued to 1e-7 |
| Global forecaster | Lag, lag-mean, season sine/cosine and input features per step; ferrostat's gradient boosting with early stopping on each series' last steps; recursive forecasts from a ring buffer |
| AutoML | mimir's schedule: each family's defaults, then random settings from fixed lists; 3-fold CV up to 20 000 rows, else a held-out fifth; boosting stops early on a tenth of each training part; blends kept only when 0.5% better |
| Reconciliation | Solves (SᵀW⁻¹S) b = SᵀW⁻¹ŷ by Cholesky over the leaves |
| Isolation forest | Random subsamples of 256 rows, random feature and threshold per node, height limit ⌈log₂ ψ⌉ |
| k-means | Greedy k-means++ initialization, Lloyd iterations accelerated by Hamerly's bounds |

## Milestones

| Version | Contents |
|---|---|
| v0.1 | Section 8 (except SVD) and section 1 |
| v0.2 | Sections 2 and 4 |
| v0.3 | Section 3 |
| v0.4 | Section 5 |
| v0.5 | Section 6 |
| v0.6+ | Section 7 |

## Testing

`examples/gen_reference` (pure Rust, `--features bigfloat`) generates every table in `tests/reference/` at 512 bits, following SciPy's and NumPy's definitions. Rust tests compare against these with explicit tolerances (typically 1e-12 relative). Unit tests cover edge cases and error paths.
