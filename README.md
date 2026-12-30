# ferrostat

Statistics and machine learning for Rust, written from scratch, with two small dependencies (looma, for multi-core loops, and mim, for model files).

ferrostat aims to cover what a standard statistics library offers, in the spirit of SciPy's `stats` module and R's base `stats` package, plus core machine learning, as a native Rust crate for Rust applications. The full scope and milestones are in [SPEC.md](SPEC.md).

> **Status:** v0.1 in progress. The numerical foundation, descriptive statistics, distributions, hypothesis tests, resampling and the first machine learning estimators are implemented and tested. The rest of mimir's algorithms, deep learning included, follow in later milestones.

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
| `distributions` | Normal, LogNormal, Uniform, Exponential, Gamma, Beta, χ², Student-t, F, Laplace, Binomial, Poisson, Bernoulli and categorical with one SciPy-style API (density, CDF, survival, quantiles, moments, entropy, sampling, fits); Dirichlet and multivariate normal; closed-form KL divergences that keep their precision when the two are close |
| `hypothesis` | t-tests (one-sample, Student, Welch, paired) with confidence intervals, one-way ANOVA, χ² goodness of fit and independence, Mann–Whitney U, Wilcoxon signed-rank, Kolmogorov–Smirnov (one and two sample), Shapiro–Wilk, two-way ANOVA (Type I/II/III), Tukey HSD and Games–Howell, Kruskal–Wallis, Friedman, Fisher's exact test (2×2 with odds-ratio intervals, and r×c), McNemar, the exact binomial test, Anderson–Darling, D'Agostino and Jarque–Bera normality tests, Bartlett, Levene and Fligner–Killeen, and Bonferroni/Holm/BH/BY p-value adjustment, matching `scipy.stats` including its exact p-values; reusable `Workspace` for zero allocation |
| `descriptive` | Arithmetic, geometric, harmonic, weighted and trimmed means; median (low, high, grouped); mode and multimode; variance, standard deviation, range, IQR, MAD, CV, SEM; all 9 quantile definitions and percentile rank; moments, skewness and kurtosis (biased and unbiased); z-scores; covariance, Pearson, Spearman and Kendall τ-b; covariance and correlation matrices; frequency tables, histograms (Sturges, Scott, Freedman–Diaconis), entropy; `describe`; `OnlineStats` |
| `bigfloat` (feature) | `BigFloat<L>`: arbitrary-precision binary floating point with a `64·L`-bit significand (`F128`, `F256`, `F512`, `F1024`), `Copy` and allocation-free. Correctly rounded `+ − × ÷` and conversions; `sqrt`, `exp`, `ln`, `pow`, trigonometric and hyperbolic functions, π and ln 2 to within a few units in the last place; decimal parsing and printing; plus gamma, ln-gamma, digamma, trigamma, beta, erf/erfc, regularized incomplete gamma and beta, and all their inverses |

## Machine learning

```rust
use ferrostat::linalg::Matrix;
use ferrostat::ml::{LogisticRegression, Predict, PredictProba};
use ferrostat::metrics;

let model = LogisticRegression::new().l2(1e-3).fit(&x_train, &y_train)?;
let mut labels = vec![0; x_test.rows()];
model.predict_into(&x_test, &mut labels)?;        // no allocation, all cores
let accuracy = metrics::accuracy(&y_test, &labels)?;
```

| Module | Contents |
|---|---|
| `ml` | `ConvClassifier`, a convolutional network that tells what is on a picture (Muon, ghost batch normalization, convolutions by Winograd's transform or on Intel's matrix units; no allocation by the step; trained on the processor or a GPU, on pictures in memory or on more than fit there in files), `LinearRegression` (OLS, Ridge, Lasso, Elastic Net), `LogisticRegression` (binary and multinomial, L1/L2; Newton, proximal Newton or FISTA), Gaussian, multinomial and Bernoulli naive Bayes, k-NN classifier and regressor, k-means (k-means++, Hamerly-accelerated), CART decision trees (Gini, entropy, squared error), random forests (which choose the features a split looks at and shrink their leaves by the rows left out), gradient-boosted trees (XGBoost-style: squared, absolute, quantile, Poisson, Gamma, Tweedie, logistic and softmax losses; L1/L2, gamma, row and column subsampling by tree, level and node, monotone constraints, early stopping; boosting across processes and machines linked by TCP; linear models in the leaves; symmetric trees as CatBoost's, where a trial on the rows favours them; XGBoost model import and parameters), neural networks for tables (`MlpClassifier` and `MlpRegressor`: a few small networks of two kinds, averaged; also across processes; trained on the processor or a GPU), missing values and categorical splits in every tree model, model merging for forests, boosting and linear models, saving of linear models, trees, networks for tables, naive Bayes, k-NN, k-means, support vector machines, PCA, Gaussian mixtures, isolation forests and networks for pictures as `.mim` files and reading them again (`TableModel` opens any of them but the last, and most of mimir's, with one call and answers without allocation), isolation forest, Gaussian mixtures (full, tied, diagonal, spherical), DBSCAN and local outlier factor on a k-d tree, agglomerative clustering (Ward, complete, average, single), PCA, support vector machines (SVC and SVR with linear, RBF, polynomial and sigmoid kernels; linear SVC) |
| `metrics` | accuracy, confusion matrix, precision/recall/F1 (binary, macro, micro, weighted), log loss, ROC AUC, MAE, MSE, RMSE, R², silhouette, Calinski–Harabasz, Davies–Bouldin |
| `survival` | Kaplan–Meier (Greenwood log-log bands), Harrell's concordance index, Cox proportional hazards (Efron ties, hazard ratios, standard errors, baseline hazard, survival curves), random survival forests |
| `recommend` | ALS matrix factorization for implicit feedback and ratings, top-n recommendations, similar items, hit rate |
| `rules` | Apriori frequent itemsets and association rules (support, confidence, lift) |
| `forecast` | Holt–Winters, Croston (SBA, TSB), a global gradient-boosted forecaster over many series with inputs and holiday events (Lebaran, Harbolnas, any annual date), hierarchical reconciliation (bottom-up, OLS, WLS, MinT) |
| `tensor` | N-dimensional `f32`/`f64` tensors and reverse-mode autograd on a tape: broadcasting element-wise ops (GELU, SiLU, softplus …), batched matmul, reductions, softmax, reshape/permute/narrow/cat/stack/pad/flip/unfold, gather/scatter, sort/top-k, cumulative sums and maxima, `where`, embedding lookup, fused cross-entropy, layer norm, conv1d/2d/3d, max/avg pooling, Gamma and Poisson draws, batched linear algebra (solve, triangular solve, Cholesky, inverse, det, slogdet, QR, eigh, SVD) and Fourier transforms (fft, ifft, rfft, irfft, any length); forward mode with dual numbers, VJP/JVP, Jacobians, Hessians, checkpointing, vmap and scan; half-precision (`Bf16`, `F16`) and ggml block-quantized weights (`Q8_0`, `Q4_K`, `Q6_K`) with SIMD integer products, bit-identical to mimir; every gradient checked against finite differences; training steps allocate nothing after the first few |
| `engine` | a lazy tensor engine, ported from mimir: operations record a graph (convolutions, attention, scans, sorts, FFTs, linear algebra, half precision, quantized weights and memory-mapped files included), elementwise runs fuse into one loop, shape operations are views, memory is planned and updates happen in place; gradients of any order; a repeated training step replays its plan and allocates nothing; same bits as mimir's portable kernels; tensors sharded over a mesh of devices, for data-parallel, tensor-parallel and fully sharded training; NVIDIA, AMD and Apple GPUs through their drivers, loaded when asked for |
| `map` | files mapped into memory, whose parts the engine reads without copying |
| `model` | runs `.mim` model files: every operation and composite of the format, sessions with variables, no allocation in repeated runs; saves and loads the weights of a network by name |
| `train` | a training loop, ported from mimir's `nn.Fit`: metrics, schedules, early stopping, micro-batches, memory budgets, loss scaling, precise batch-norm statistics, replicas on several threads, and checkpoints from which a run continues bit for bit |
| `data` | batches for training from memory, CSV, Parquet and IDX (MNIST) files, plain or compressed, shuffled in mimir's order and read ahead on other threads in constant memory |
| `parquet`, `codec` | Parquet files read a column chunk at a time; gzip, Snappy and Zstandard decoders; no `unsafe`, no panic on damaged input |
| `nn` | neural networks on the tape: `Linear`, `Conv1dLayer`/`Conv2dLayer`/`Conv3dLayer`, `ConvTranspose1dLayer`, `GroupNorm`, `Upsample`, LoRA adapters, graph layers (GCN, GraphSAGE, GAT), `Embedding`, `LayerNorm`, `RmsNorm`, `BatchNorm` (1-D/2-D), `Dropout`, activations and pooling layers, `Sequential`; RNN, LSTM and GRU (stacked, batch first); multi-head attention (causal or cross) and transformer blocks (post- or pre-norm); 15 losses (cross-entropy with label smoothing, NLL, BCE, MSE, L1, Huber, smooth L1, KL, Poisson and Gaussian NLL, hinge, focal, margin ranking, triplet, cosine embedding, dice); SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, Adamax, NAdam, RAdam and Lion with gradient clipping, all with PyTorch's update rules; step, cosine, warm-up, exponential, polynomial and one-cycle schedules; shape-checked checkpoints; zero-allocation mini-batches |
| `vision` | ResNet-18/34/50, MobileNetV2, Vision Transformer (B/16 and a tiny one) and U-Net with torchvision's layouts and parameter counts; a CenterNet-style detector (on a tiny backbone or a ResNet); boxes, IoU, NMS, GIoU loss, mAP, mean IoU; grouped, depthwise and transposed convolutions and a fused batch norm underneath; from `.mim` files, CLIP and a vision-language model that answers questions about pictures, reads the fields of documents and learns from examples |
| `text` | BERT's WordPiece tokenizer (same tokens as Hugging Face's `BertTokenizer`; allocation-free, parallel batches), vocabulary building, and a BERT encoder with a classifier head (base, mini and tiny shapes); from `.mim` files, encoders for search and re-rankers (BERT, Nomic BERT, XLM-RoBERTa) |
| `audio` | FFT of any length, WAV files (fuzz-safe), band-limited resampling, spectrograms, mel filterbanks, log mels and MFCCs matching torchaudio, and a CNN sound classifier; Whisper from `.mim` files, for transcripts and translation |
| `rl` | PPO, DQN, CartPole and Chain environments, and offline learning from logs (fitted Q-iteration on boosted trees, doubly robust off-policy estimates) |
| `llm` | Llama-family decoders (Llama 1–3, Qwen 2/3 and Gemma 2/3 options: GQA, RoPE, sliding windows, soft caps), training with learn masks, KV-cache generation, top-k/top-p sampling, LoRA fine-tuning with adapter save, load and merge; `Pretrained` does the same with Llama, Qwen 2/3, Gemma 2/3 and Phi 3 models of `.mim` files, quantized or not |
| `watch` | how far a long fit is, and a way to stop it |
| `automl` | automatic model search over boosted trees, random forests, linear models, SVMs, k-NN and naive Bayes: cross-validated log loss or RMSE, random settings, greedy ensemble blends |
| `preprocessing` | standard and min-max scalers, train/test split, k-fold and stratified k-fold |

Every estimator is checked against the exact optimum it claims (normal equations, KKT conditions, zero gradients). Prediction has allocation-free `*_into` forms, every loop over rows runs on all cores through [looma](https://crates.io/crates/looma), and parallel sums are combined in a fixed order, so results are bit-identical whatever the thread count. On a 4-core VM with one million rows of 20 features: OLS fits in 0.13 s, Elastic Net in 0.12 s, binary logistic regression in 0.8 s, predictions run at 16 to 20 million rows per second, a depth-12 decision tree fits in 1.2 s, a 50-tree random forest in 1.9 s, 100 rounds of gradient boosting in 1.6 s, and 12 neural networks in 6 s.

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
- **Only approved dependencies.** ferrostat uses [looma](https://crates.io/crates/looma), a zero-allocation data-parallel runtime, for multi-core loops, and `mim`, the reader and writer of [`.mim` model files](https://github.com/gsoultan/mimir-model). Neither has dependencies of its own. All the math is written from scratch.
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
cargo run --release --features bigfloat --example gen_reference -- hypothesis > tests/reference/hypothesis.rs
cargo run --release --features bigfloat --example gen_reference -- hypothesis_extra > tests/reference/hypothesis_extra.rs
cargo run --release --features bigfloat --example gen_reference -- hypothesis_more > tests/reference/hypothesis_more.rs
rustfmt --edition 2021 tests/reference/*.rs

# Measure accuracy in ulps against 512-bit references
# (sections: special, distributions, descriptive, linalg):
cargo run --release --features bigfloat --example ulp_report
```
