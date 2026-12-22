//! Benchmarks for the machine learning estimators on big tables: one
//! million rows of 20 features in release builds (`cargo bench --bench ml`),
//! ten thousand under `cargo test --benches` (debug smoke test).

use std::hint::black_box;

mod harness;

use ferrostat::linalg::Matrix;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use harness::Bencher;

const ROWS: usize = if cfg!(debug_assertions) {
    10_000
} else {
    1_000_000
};
const FEATURES: usize = 20;

fn table(seed: u64) -> (Matrix, Vec<usize>, Vec<f64>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(ROWS, FEATURES);
    rng.fill_standard_normal(x.as_mut_slice());
    let mut labels = vec![0; ROWS];
    let mut target = vec![0.0; ROWS];
    for i in 0..ROWS {
        let row = x.row(i);
        let s = row[0] - 0.5 * row[1] + 0.25 * row[2] + 0.5 * rng.standard_normal();
        labels[i] = if s < -0.5 {
            0
        } else if s < 0.5 {
            1
        } else {
            2
        };
        target[i] = 2.0 * row[0] - row[3] + 0.1 * rng.standard_normal();
    }
    (x, labels, target)
}

fn main() {
    let mut b = Bencher::from_args();
    let (x, y, t) = table(1);
    let binary: Vec<usize> = y.iter().map(|&c| usize::from(c == 2)).collect();
    let rows = ROWS as u64;

    b.group("fit");
    b.run("linear_ols", rows, || {
        LinearRegression::new().fit(black_box(&x), &t)
    });
    b.run("linear_elastic_net", rows, || {
        LinearRegression::new()
            .l1(0.01)
            .l2(0.01)
            .fit(black_box(&x), &t)
    });
    b.run("logistic_binary_l2", rows, || {
        LogisticRegression::new()
            .l2(1e-4)
            .fit(black_box(&x), &binary)
    });
    b.run("logistic_multinomial_l2", rows, || {
        LogisticRegression::new().l2(1e-4).fit(black_box(&x), &y)
    });
    b.run("logistic_binary_l1", rows, || {
        LogisticRegression::new()
            .l1(1e-3)
            .fit(black_box(&x), &binary)
    });
    b.run("gaussian_nb", rows, || {
        GaussianNb::new().fit(black_box(&x), &y)
    });
    b.run("kmeans_8", rows, || {
        KMeans::new(8).fit(black_box(&x), &mut Rng::seed_from_u64(2))
    });
    b.run("decision_tree_depth_12", rows, || {
        DecisionTreeClassifier::new()
            .max_depth(12)
            .fit(black_box(&x), &y)
    });
    b.run("random_forest_50", rows, || {
        RandomForestClassifier::new(50).max_depth(12).fit(
            black_box(&x),
            &y,
            &mut Rng::seed_from_u64(3),
        )
    });
    b.run("gbdt_regressor_100", rows, || {
        GradientBoostingRegressor::new(100).learning_rate(0.1).fit(
            black_box(&x),
            &t,
            &mut Rng::seed_from_u64(4),
        )
    });
    b.run("gbdt_softmax_3x100", rows, || {
        GradientBoostingClassifier::new(100).learning_rate(0.1).fit(
            black_box(&x),
            &y,
            &mut Rng::seed_from_u64(4),
        )
    });
    // Missing values (10% of feature 0) and a column of 20 categories.
    let mut xm = x.clone();
    for i in 0..ROWS {
        if i % 10 == 3 {
            xm[(i, 0)] = f64::NAN;
        }
        xm[(i, 5)] = ((xm[(i, 5)] * 7.0).abs() as usize % 20) as f64;
    }
    b.run("gbdt_missing_categorical_100", rows, || {
        GradientBoostingRegressor::new(100)
            .learning_rate(0.1)
            .categorical(&[Category::codes(5)])
            .fit(black_box(&xm), &t, &mut Rng::seed_from_u64(4))
    });
    b.run("gbdt_colsample_bylevel_100", rows, || {
        GradientBoostingRegressor::new(100)
            .learning_rate(0.1)
            .colsample_bylevel(0.5)
            .fit(black_box(&x), &t, &mut Rng::seed_from_u64(4))
    });
    b.run("isolation_forest_100", rows, || {
        IsolationForest::new(100).fit(black_box(&x), &mut Rng::seed_from_u64(5))
    });
    b.run("pca_5", rows, || Pca::new(5).fit(black_box(&x)));
    b.run("gaussian_mixture_3_full", rows, || {
        GaussianMixture::new(3).fit(black_box(&x), &mut Rng::seed_from_u64(6))
    });
    b.run("gaussian_mixture_3_diag", rows, || {
        GaussianMixture::new(3)
            .covariance_type(CovarianceType::Diag)
            .fit(black_box(&x), &mut Rng::seed_from_u64(6))
    });
    // Neighbourhood methods on 100 000 rows of 3 features (k-d trees suit
    // low dimensions), hierarchical clustering and silhouette on 10 000.
    let small_n = 100_000.min(ROWS);
    let low = Matrix::from_vec(small_n, 3, x.as_slice()[..small_n * 3].to_vec());
    if let Ok(low) = low {
        b.run("dbscan_100k_3d", small_n as u64, || {
            Dbscan::new(0.1, 10).fit(black_box(&low))
        });
        b.run("lof_100k_3d_k20", small_n as u64, || {
            LocalOutlierFactor::new(20).fit(black_box(&low))
        });
    }
    let h_n = 10_000.min(ROWS);
    let h = Matrix::from_vec(h_n, FEATURES, x.as_slice()[..h_n * FEATURES].to_vec());
    if let Ok(h) = h {
        b.run("ward_10k", h_n as u64, || {
            AgglomerativeClustering::new(8).fit(black_box(&h))
        });
        b.run("silhouette_10k", h_n as u64, || {
            ferrostat::metrics::silhouette_score(black_box(&h), &y[..h_n])
        });
    }

    // Kernel SVMs on 10 000 rows (SMO is quadratic in the rows); the
    // linear SVM on every row.
    if let Ok(h) = Matrix::from_vec(h_n, FEATURES, x.as_slice()[..h_n * FEATURES].to_vec()) {
        b.run("svc_rbf_10k", h_n as u64, || {
            Svc::new().fit(black_box(&h), &y[..h_n])
        });
        b.run("svr_rbf_10k", h_n as u64, || {
            Svr::new().fit(black_box(&h), &t[..h_n])
        });
    }
    b.run("linear_svc_3", rows, || {
        LinearSvc::new().fit(black_box(&x), &y, &mut Rng::seed_from_u64(7))
    });

    // Survival: times from the regression target, one row in four censored.
    let s_time: Vec<f64> = t.iter().map(|v| (v.abs() * 10.0).ceil() + 1.0).collect();
    let s_event: Vec<bool> = (0..ROWS).map(|i| i % 4 != 0).collect();
    b.run("kaplan_meier", rows, || {
        ferrostat::survival::KaplanMeier::new().fit(black_box(&s_time), &s_event)
    });
    b.run("concordance_index", rows, || {
        ferrostat::survival::concordance_index(black_box(&s_time), &s_event, &t)
    });
    b.run("cox_ph", rows, || {
        ferrostat::survival::CoxPh::new().fit(black_box(&x), &s_time, &s_event)
    });
    if let Ok(h) = Matrix::from_vec(h_n, FEATURES, x.as_slice()[..h_n * FEATURES].to_vec()) {
        b.run("random_survival_forest_100_10k", h_n as u64, || {
            ferrostat::survival::RandomSurvivalForest::new(100).fit(
                black_box(&h),
                &s_time[..h_n],
                &s_event[..h_n],
                &mut Rng::seed_from_u64(8),
            )
        });
    }

    // Recommendations: 1M implicit events of 100 000 users on 20 000
    // items; association rules on 1M baskets of 1 000 items.
    let mut er = Rng::seed_from_u64(9);
    let events = ROWS;
    let (n_users, n_items) = (100_000.min(ROWS), 20_000.min(ROWS));
    let mut eu = vec![0usize; events];
    let mut ei = vec![0usize; events];
    let ev = vec![1.0; events];
    for e in 0..events {
        eu[e] = er.below(n_users as u64).unwrap_or(0) as usize;
        // Popular items more often.
        let a = er.below(n_items as u64).unwrap_or(0);
        let c = er.below(n_items as u64).unwrap_or(0);
        ei[e] = a.min(c) as usize;
    }
    b.run("als_32_factors_15_iters", events as u64, || {
        ferrostat::recommend::Als::new(32).fit(
            n_users,
            n_items,
            black_box(&eu),
            &ei,
            &ev,
            &mut Rng::seed_from_u64(1),
        )
    });
    let baskets: Vec<Vec<u32>> = (0..ROWS)
        .map(|_| {
            let len = 2 + er.below(12).unwrap_or(0) as usize;
            (0..len)
                .map(|_| {
                    let a = er.below(1_000).unwrap_or(0);
                    let c = er.below(1_000).unwrap_or(0);
                    a.min(c) as u32
                })
                .collect()
        })
        .collect();
    b.run("apriori_1k_items_support_0.001", rows, || {
        ferrostat::rules::Apriori::new()
            .min_support(0.001)
            .min_confidence(0.1)
            .fit(black_box(&baskets))
    });

    // Forecasting: Holt–Winters on one long series; the global model on
    // 1 000 daily series of a year each.
    let long: Vec<f64> = (0..ROWS.min(100_000))
        .map(|i| 100.0 + 0.01 * i as f64 + 10.0 * ((i % 7) as f64) + t[i])
        .collect();
    b.run("holt_winters_weekly_100k", long.len() as u64, || {
        ferrostat::forecast::HoltWinters::new()
            .season(7)
            .fit(black_box(&long))
    });
    let n_series = (ROWS / 365).clamp(2, 1_000);
    let daily: Vec<Vec<f64>> = (0..n_series)
        .map(|s| {
            (0..365)
                .map(|d| 50.0 + s as f64 + 10.0 * ((d % 7) as f64) + t[(s * 365 + d) % ROWS])
                .collect()
        })
        .collect();
    b.run(
        "global_forecaster_1k_series_x_365",
        (n_series * 365) as u64,
        || {
            ferrostat::forecast::GlobalForecaster::new().season(7).fit(
                black_box(&daily),
                None,
                &mut Rng::seed_from_u64(3),
            )
        },
    );
    let auto_rows = ROWS / 10;
    let xa = Matrix::from_vec(
        auto_rows,
        FEATURES,
        x.as_slice()[..auto_rows * FEATURES].to_vec(),
    )
    .ok();
    if let Some(xa) = &xa {
        b.run("automl_classifier_6_trials_100k", auto_rows as u64, || {
            ferrostat::automl::AutoMl::new()
                .trials(6)
                .search_classifier(black_box(xa), &y[..auto_rows])
        });
    }

    b.group("distributions");
    let mut cov = Matrix::zeros(FEATURES, FEATURES);
    for i in 0..FEATURES {
        for j in 0..FEATURES {
            cov[(i, j)] = if i == j { 2.0 } else { 0.1 };
        }
    }
    if let Ok(mvn) = ferrostat::distributions::MultivariateNormal::new(&[0.0; FEATURES], &cov) {
        let mut dens = vec![0.0; ROWS];
        b.run("mvn_ln_pdf_rows_d20", rows, || {
            mvn.ln_pdf_rows(black_box(&x), &mut dens)
        });
        let mut draw = [0.0; FEATURES];
        let mut rng = Rng::seed_from_u64(5);
        b.run("mvn_sample_d20", rows, || {
            for _ in 0..ROWS {
                let _ = mvn.sample_into(&mut rng, &mut draw);
            }
            black_box(draw[0])
        });
    }
    let weights: Vec<f64> = (0..1000).map(|k| (k % 17) as f64 + 0.5).collect();
    if let Ok(cat) = ferrostat::distributions::Categorical::new(&weights) {
        use ferrostat::distributions::Discrete;
        let mut draws = vec![0u64; ROWS];
        let mut rng = Rng::seed_from_u64(6);
        b.run("categorical_sample_k1000", rows, || {
            cat.fill(&mut rng, black_box(&mut draws))
        });
    }
    if let Ok(dir) = ferrostat::distributions::Dirichlet::new(&[0.5; FEATURES]) {
        let mut draw = [0.0; FEATURES];
        let mut rng = Rng::seed_from_u64(7);
        b.run("dirichlet_sample_k20", rows, || {
            for _ in 0..ROWS {
                let _ = dir.sample_into(&mut rng, &mut draw);
            }
            black_box(draw[0])
        });
    }

    b.group("tensor");
    {
        use ferrostat::tensor::{Conv2d, Tape, Tensor};
        let mut rng = Rng::seed_from_u64(11);
        let n = if cfg!(debug_assertions) { 128 } else { 1024 };
        let a = Tensor::<f32>::randn(&[n, n], &mut rng).ok();
        let c = Tensor::<f32>::randn(&[n, n], &mut rng).ok();
        if let (Some(a), Some(c)) = (a, c) {
            let mut tape = Tape::<f32>::new();
            b.run("matmul_f32_1024", (2 * n * n * n) as u64, || {
                tape.reset();
                let va = tape.input(&a)?;
                let vc = tape.input(&c)?;
                tape.matmul(black_box(va), vc)
            });
        }
        // One training step of a 2-layer MLP on ROWS / 10 rows.
        let rows_mlp = ROWS / 10;
        let mut tape = Tape::<f32>::new();
        let w1 = tape.param(
            Tensor::randn(&[FEATURES, 128], &mut rng).unwrap_or_else(|_| Tensor::scalar(0.0)),
        );
        let w2 =
            tape.param(Tensor::randn(&[128, 3], &mut rng).unwrap_or_else(|_| Tensor::scalar(0.0)));
        let xm = Tensor::<f32>::from_vec(
            &[rows_mlp, FEATURES],
            x.as_slice()[..rows_mlp * FEATURES]
                .iter()
                .map(|&v| v as f32)
                .collect(),
        );
        if let (Ok(w1), Ok(w2), Ok(xm)) = (w1, w2, xm) {
            let ym = &y[..rows_mlp];
            b.run("mlp_train_step_100k_x20_128", rows_mlp as u64, || {
                tape.reset();
                let xv = tape.input(&xm)?;
                let h = tape.matmul(xv, w1)?;
                let h = tape.relu(h)?;
                let o = tape.matmul(h, w2)?;
                let l = tape.cross_entropy(o, ym)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
        // A conv layer forward and backward: 32 images 3×64×64, 16 filters.
        let mut tape = Tape::<f32>::new();
        let k = tape
            .param(Tensor::randn(&[16, 3, 3, 3], &mut rng).unwrap_or_else(|_| Tensor::scalar(0.0)));
        let img = Tensor::<f32>::randn(&[32, 3, 64, 64], &mut rng);
        if let (Ok(k), Ok(img)) = (k, img) {
            b.run("conv2d_fwd_bwd_32x3x64x64_16", 32, || {
                tape.reset();
                let iv = tape.input(&img)?;
                let c = tape.conv2d(iv, k, Conv2d::default())?;
                let l = tape.mean_all(c)?;
                tape.backward(l)
            });
        }
        // A 3-D conv forward and backward: 8 volumes 4×16×32×32, 8 filters.
        let mut tape = Tape::<f32>::new();
        let k3 = tape.param(
            Tensor::randn(&[8, 4, 3, 3, 3], &mut rng).unwrap_or_else(|_| Tensor::scalar(0.0)),
        );
        let vol = Tensor::<f32>::randn(&[8, 4, 16, 32, 32], &mut rng);
        if let (Ok(k3), Ok(vol)) = (k3, vol) {
            b.run("conv3d_fwd_bwd_8x4x16x32x32_8", 8, || {
                tape.reset();
                let iv = tape.input(&vol)?;
                let c = tape.conv3d(iv, k3, ferrostat::tensor::Conv3d::new(1, 1))?;
                let l = tape.mean_all(c)?;
                tape.backward(l)
            });
        }
        // Sort and top-k with gradients over 1024 rows of 1024.
        let mut tape = Tape::<f32>::new();
        let rows = Tensor::<f32>::randn(&[1024, 1024], &mut rng).and_then(|t| tape.param(t));
        if let Ok(w) = rows {
            b.run("sort_topk_fwd_bwd_1024x1024", 1 << 20, || {
                tape.reset();
                let (s, _) = tape.sort(w, 1, false)?;
                let (t, _) = tape.topk(w, 32, 1, true)?;
                let a = tape.cumsum(s, 1)?;
                let a = tape.mean_all(a)?;
                let t = tape.mean_all(t)?;
                let l = tape.add(a, t)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
        // Batched solve, eigh and SVD, forward and backward.
        let (nb, n) = if cfg!(debug_assertions) {
            (2, 8)
        } else {
            (16, 128)
        };
        let mut tape = Tape::<f64>::new();
        if let Ok(Ok(a)) = Tensor::<f64>::randn(&[nb, n, n], &mut rng).map(|t| tape.param(t)) {
            b.run(
                "linalg_solve_eigh_svd_fwd_bwd_16x128x128",
                (nb * n * n) as u64,
                || {
                    tape.reset();
                    let x = tape.solve(a, a)?;
                    let at = tape.transpose(a, 1, 2)?;
                    let s = tape.add(a, at)?;
                    let (w, _) = tape.eigh(s)?;
                    let (_, sv, _) = tape.svd(a)?;
                    let x = tape.mean_all(x)?;
                    let w = tape.mean_all(w)?;
                    let sv = tape.mean_all(sv)?;
                    let l = tape.add(x, w)?;
                    let l = tape.add(l, sv)?;
                    tape.zero_grad();
                    tape.backward(l)
                },
            );
        }
    }

    {
        use ferrostat::tensor::{Tape, Tensor};
        let mut rng = Rng::seed_from_u64(13);
        // 256 signals of 4096 (radix 2) and of 4095 (Bluestein) samples.
        let (rows, len) = if cfg!(debug_assertions) {
            (2, 64)
        } else {
            (256, 4096)
        };
        let mut tape = Tape::<f32>::new();
        let x = Tensor::<f32>::randn(&[rows, len], &mut rng).and_then(|t| tape.param(t));
        if let Ok(x) = x {
            b.run("rfft_irfft_fwd_bwd_256x4096", (rows * len) as u64, || {
                tape.reset();
                let f = tape.rfft(x, 1)?;
                let y = tape.irfft(f, 1, Some(len))?;
                let l = tape.mean_all(y)?;
                tape.zero_grad();
                tape.backward(l)
            });
            b.run(
                "rfft_irfft_fwd_bwd_256x4095_bluestein",
                (rows * len) as u64,
                || {
                    tape.reset();
                    let s = tape.slice(x, &[(0, rows), (0, len - 1)])?;
                    let f = tape.rfft(s, 1)?;
                    let y = tape.irfft(f, 1, Some(len - 1))?;
                    let l = tape.mean_all(y)?;
                    tape.zero_grad();
                    tape.backward(l)
                },
            );
        }
    }

    b.group("product");
    {
        // mimir's BenchmarkSGEMM sizes, and a decoding step's row, in
        // the lazy engine.
        let mut g = ferrostat::engine::Engine::new();
        for (m, k, n) in [
            (64, 64, 64),
            (256, 256, 256),
            (512, 512, 512),
            (1024, 1024, 1024),
            (2048, 2048, 2048),
            (1, 2048, 2048),
        ] {
            if cfg!(debug_assertions) && k > 64 {
                break;
            }
            let made = g
                .randn(1, &[m, k])
                .and_then(|x| Ok((x, g.randn(2, &[k, n])?)));
            if let Ok((x, y)) = made {
                b.run(
                    &format!("matmul_{m}x{k}x{n}"),
                    (2 * m * k * n) as u64,
                    || -> ferrostat::Result<()> {
                        let at = g.mark();
                        let z = g.matmul(x, y)?;
                        g.realize(&[x, y, z])?;
                        g.release(at)
                    },
                );
            }
        }
    }

    b.group("quant");
    {
        // Products by block-quantized weights, mimir's BenchmarkQMatMul
        // sizes: a decoding step (one row) and a prompt (64 rows).
        use ferrostat::tensor::quant::{qmatmul, QMatrix, QScratch, QType};
        let mut rng = Rng::seed_from_u64(17);
        let (n, k) = if cfg!(debug_assertions) {
            (64, 256)
        } else {
            (2048, 2048)
        };
        let w: Vec<f32> = (0..n * k).map(|_| rng.next_f64() as f32 - 0.5).collect();
        let x: Vec<f32> = (0..64 * k).map(|_| rng.next_f64() as f32 - 0.5).collect();
        let mut out = vec![0.0f32; 64 * n];
        let mut scratch = QScratch::new();
        for (qt, name) in [
            (QType::Q8_0, "q8_0"),
            (QType::Q4K, "q4_K"),
            (QType::Q6K, "q6_K"),
        ] {
            if let Ok(q) = QMatrix::quantize(qt, &w, n, k) {
                b.run(
                    &format!("qmatmul_{name}_1x2048x2048"),
                    (n * k) as u64,
                    || qmatmul(&x[..k], 1, &q, &mut out[..n], &mut scratch),
                );
                b.run(
                    &format!("qmatmul_{name}_64x2048x2048"),
                    (64 * n * k) as u64,
                    || qmatmul(&x, 64, &q, &mut out, &mut scratch),
                );
            }
        }
        let mut bytes = vec![0u8; QType::Q4K.bytes(n * k).unwrap_or(0)];
        b.run("quantize_q4_K_4m", (n * k) as u64, || {
            ferrostat::tensor::quant::quantize(QType::Q4K, &w, &mut bytes)
        });
    }

    b.group("conv");
    {
        // mimir's BenchmarkConv2d: a layer's forward pass and the gradients
        // of its weights and, but for a network's first layer, its input,
        // at the shapes of a small CNN and of ResNet-18.
        use ferrostat::engine::{Engine, Window};
        let mut g = Engine::new();
        for (name, [n, c, o, size, k], stride, first) in [
            ("cnn_conv1", [128, 1, 32, 28, 3], 1, true),
            ("cnn_conv2", [128, 32, 64, 14, 3], 1, false),
            ("resnet18_stem", [16, 3, 64, 224, 7], 2, true),
            ("resnet18_64", [16, 64, 64, 56, 3], 1, false),
            ("resnet18_128s2", [16, 64, 128, 56, 3], 2, false),
            ("resnet18_128", [16, 128, 128, 28, 3], 1, false),
            ("resnet18_128down", [16, 64, 128, 56, 1], 2, false),
            ("resnet18_256", [16, 256, 256, 14, 3], 1, false),
            ("resnet18_512", [16, 512, 512, 7, 3], 1, false),
        ] {
            if cfg!(debug_assertions) && n * c > 128 {
                continue;
            }
            let opts = Window {
                stride,
                padding: k / 2,
                ..Window::default()
            };
            let out = (size + 2 * opts.padding - k) / stride + 1;
            let passes = if first { 2 } else { 3 };
            let flops = 2 * passes * n * o * c * k * k * out * out;
            let made = g
                .randn(1, &[n, c, size, size])
                .and_then(|x| Ok([x, g.randn(2, &[o, c, k, k])?]))
                .and_then(|t| g.realize(&t).map(|()| t));
            if let Ok([x, w]) = made {
                let mut d = Vec::new();
                b.run(name, flops as u64, || -> ferrostat::Result<()> {
                    let at = g.mark();
                    let y = g.conv(x, w, None, opts)?;
                    let y2 = g.mul(y, y)?;
                    let l = g.sum(y2, &[])?;
                    let by = [w, x];
                    g.grad_into(l, &by[..passes - 1], &mut d)?;
                    g.realize(&d)?;
                    g.release(at)
                });
            }
        }
    }

    b.group("whole");
    {
        // The shapes of mimir's BenchmarkScan, BenchmarkLinalg,
        // BenchmarkArgsort, BenchmarkFFT, BenchmarkSpecialFunctions and
        // BenchmarkAttention.
        use ferrostat::engine::{Attention, Engine, Lazy};
        type Run<'a> = &'a dyn Fn(&mut Engine, &[Lazy]) -> ferrostat::Result<Lazy>;
        let mut g = Engine::new();
        let small = |n: usize| if cfg!(debug_assertions) { n.min(16) } else { n };
        let mut go = |name: &str, shapes: &[&[usize]], spd: bool, uniform: bool, f: Run<'_>| {
            let at = g.mark();
            let mut xs = Vec::new();
            let made = shapes.iter().enumerate().try_for_each(|(i, s)| {
                let s: Vec<usize> = s.iter().map(|&n| small(n)).collect();
                let seed = i as u64 + 1;
                let mut x = if uniform {
                    g.rand(seed, &s)?
                } else {
                    g.randn(seed, &s)?
                };
                if spd && i == 0 {
                    let t = g.transpose(x)?;
                    let p = g.matmul(x, t)?;
                    let e = g.eye(s[0])?;
                    x = g.add(p, e)?;
                }
                g.realize(&[x])?;
                xs.push(x);
                Ok::<_, ferrostat::StatError>(())
            });
            let n: usize = shapes[0].iter().map(|&n| small(n)).product();
            if made.is_ok() {
                b.run(name, n as u64, || -> ferrostat::Result<()> {
                    let at = g.mark();
                    let y = f(&mut g, &xs)?;
                    g.realize(&[y])?;
                    g.release(at)
                });
            }
            let _ = g.release(at);
        };
        for (what, f) in [
            ("sum", Engine::cumsum as fn(&mut Engine, Lazy, usize) -> _),
            ("logsumexp", Engine::logcumsumexp),
            ("max", |g, x, a| Ok(g.cummax(x, a)?.0)),
        ] {
            for (name, s, axis) in [
                ("one line of 4M", &[1, 1 << 22][..], 1),
                ("4096 lines of 1024", &[4096, 1024], 1),
                ("262144 lines of 16", &[1 << 18, 16], 1),
                ("outer 1024 of rows of 4096", &[1024, 4096], 0),
                ("outer 16 of rows of 262144", &[16, 1 << 18], 0),
                ("outer 1M of rows of 4", &[1 << 20, 4], 0),
                ("middle 64 of 4096x16", &[4096, 64, 16], 1),
            ] {
                let shared = name.starts_with("4096") || name.starts_with("outer 1024");
                if what == "sum" || shared {
                    go(&format!("{what}/{name}"), &[s], false, true, &|g, x| {
                        f(g, x[0], axis)
                    });
                }
            }
        }
        for n in [256, 512, 1024] {
            let one: &[&[usize]] = &[&[n, n]];
            go(&format!("cholesky/{n}"), one, true, false, &|g, x| {
                g.cholesky(x[0])
            });
            go(&format!("det/{n}"), one, false, false, &|g, x| g.det(x[0]));
            let two: &[&[usize]] = &[&[n, n], &[n, n]];
            go(&format!("trisolve/{n}"), two, true, false, &|g, x| {
                g.triangular_solve(x[0], x[1], false)
            });
            go(&format!("qr/{n}"), one, false, false, &|g, x| {
                Ok(g.qr(x[0])?.0)
            });
            go(&format!("svd/{n}"), one, false, false, &|g, x| {
                Ok(g.svd(x[0])?.1)
            });
            go(&format!("eigh/{n}"), one, true, false, &|g, x| {
                Ok(g.eigh(x[0])?.0)
            });
        }
        for (rows, n, k) in [
            (1024, 1024, 1024),
            (1, 1 << 20, 1 << 20),
            (1024, 32_000, 10),
            (1024, 32_000, 1024),
        ] {
            let name = format!("argsort/{rows}x{n}/k{k}");
            go(&name, &[&[rows, n]], false, false, &|g, x| {
                if k == n {
                    g.argsort(x[0], 1, false)
                } else {
                    Ok(g.topk(x[0], small(k), 1, true)?.1)
                }
            });
        }
        for (rows, n) in [(256, 1024), (256, 1000), (1, 1 << 20)] {
            let name = format!("fft/{rows}x{n}");
            go(&name, &[&[rows, n, 2]], false, false, &|g, x| {
                g.fft(x[0], 1)
            });
        }
        for (name, f) in [
            ("lgamma", Engine::lgamma as fn(&mut Engine, Lazy) -> _),
            ("digamma", Engine::digamma),
            ("erf", Engine::erf),
            ("log1p", Engine::log1p),
        ] {
            go(name, &[&[1 << 20]], false, true, &|g, x| {
                let v = g.mul_scalar(x[0], 20.0)?;
                let v = g.add_scalar(v, 0.1)?;
                f(g, v)
            });
        }
        let causal = Attention {
            causal: Some(0),
            ..Attention::default()
        };
        for seq in [256, 1024] {
            let s: &[usize] = &[8, 12, seq, 64];
            let name = format!("attention/forward{seq}");
            go(&name, &[s, s, s], false, false, &|g, x| {
                g.attention(x[0], x[1], x[2], causal)
            });
            let name = format!("attention/train{seq}");
            go(&name, &[s, s, s, s], false, false, &|g, x| {
                let y = g.attention(x[0], x[1], x[2], causal)?;
                let y = g.mul(y, x[3])?;
                let l = g.sum(y, &[])?;
                let d = g.grad(l, &x[..3])?;
                // Nothing but the kernel's outputs is computed.
                g.cat(&d, 0)
            });
        }
    }

    b.group("engine");
    {
        // One training step of mimir's BenchmarkStepOverhead/mlp: a
        // 784-256-10 MLP, 128 rows, cross-entropy and AdamW, building the
        // graph, differentiating it and replaying its plan. The tiny
        // model's kernels take next to nothing: its time is the engine's.
        use ferrostat::engine::Engine;
        for (name, [a, h, c], n) in [
            ("mlp_step_784_256_10_batch_128", [784, 256, 10], 128usize),
            ("mlp_step_overhead_4_4_4_batch_4", [4, 4, 4], 4),
        ] {
            let mut g = Engine::new();
            let setup = |g: &mut Engine| -> ferrostat::Result<_> {
                let mut state = Vec::new();
                for (i, s) in [&[a, h][..], &[h], &[h, c], &[c]].into_iter().enumerate() {
                    let r = g.randn(i as u64, s)?;
                    let r = g.mul_scalar(r, 0.05)?;
                    g.realize(&[r])?;
                    let z = vec![0.0; s.iter().product()];
                    state.push([r, g.data(&z, s)?, g.data(&z, s)?]);
                }
                let x = g.rand(9, &[n, a])?;
                g.realize(&[x])?;
                let y: Vec<i32> = [0, 1, 2, 3].into_iter().cycle().take(n).collect();
                let y = g.data_i32(&y, &[n])?;
                Ok((state, x, y))
            };
            if let Ok((state, x, y)) = setup(&mut g) {
                let params: Vec<_> = state.iter().map(|s| s[0]).collect();
                let mut grads = Vec::new();
                b.run(name, n as u64, || -> ferrostat::Result<()> {
                    let at = g.mark();
                    let z = g.matmul(x, params[0])?;
                    let z = g.add(z, params[1])?;
                    let z = g.relu(z)?;
                    let z = g.matmul(z, params[2])?;
                    let z = g.add(z, params[3])?;
                    let l = g.cross_entropy(z, y)?;
                    g.grad_into(l, &params, &mut grads)?;
                    for (&[p, m, v], &d) in state.iter().zip(&grads) {
                        let q = g.mul_scalar(p, 0.999_99)?;
                        let m1 = g.mul_scalar(m, 0.9)?;
                        let d1 = g.mul_scalar(d, 0.1)?;
                        let m1 = g.add(m1, d1)?;
                        let v1 = g.mul_scalar(v, 0.999)?;
                        let d2 = g.mul(d, d)?;
                        let d2 = g.mul_scalar(d2, 0.001)?;
                        let v1 = g.add(v1, d2)?;
                        let r = g.sqrt(v1)?;
                        let r = g.mul_scalar(r, 1.5)?;
                        let r = g.add_scalar(r, 1e-8)?;
                        let u = g.div(m1, r)?;
                        let u = g.mul_scalar(u, 1e-3)?;
                        let q = g.sub(q, u)?;
                        g.assign(p, q)?;
                        g.assign(m, m1)?;
                        g.assign(v, v1)?;
                    }
                    g.realize(&[l])?;
                    g.release(at)
                });
            }
        }
    }

    {
        // The same benchmark's CNN: two convolutions with pooling and two
        // layers, 128 images of 28 × 28.
        use ferrostat::engine::{Engine, Lazy, Window};
        let small = cfg!(debug_assertions);
        let n = if small { 4 } else { 128usize };
        let mut g = Engine::new();
        let same = Window {
            padding: 1,
            ..Window::default()
        };
        let halved = Window {
            stride: 2,
            ..Window::default()
        };
        let setup = |g: &mut Engine| -> ferrostat::Result<_> {
            let mut state: Vec<[Lazy; 3]> = Vec::new();
            for (i, s) in [
                &[32, 1, 3, 3][..],
                &[32],
                &[64, 32, 3, 3],
                &[64],
                &[64 * 49, 128],
                &[128],
                &[128, 10],
                &[10],
            ]
            .into_iter()
            .enumerate()
            {
                let r = g.randn(i as u64, s)?;
                let r = g.mul_scalar(r, 0.02)?;
                g.realize(&[r])?;
                let z = vec![0.0; s.iter().product()];
                state.push([r, g.data(&z, s)?, g.data(&z, s)?]);
            }
            let x = g.rand(9, &[n, 1, 28, 28])?;
            g.realize(&[x])?;
            let y: Vec<i32> = (0..10).cycle().take(n).collect();
            let y = g.data_i32(&y, &[n])?;
            Ok((state, x, y))
        };
        if let Ok((state, x, y)) = setup(&mut g) {
            let p: Vec<_> = state.iter().map(|s| s[0]).collect();
            let mut grads = Vec::new();
            b.run(
                "cnn_step_batch_128",
                n as u64,
                || -> ferrostat::Result<()> {
                    let at = g.mark();
                    let mut z = x;
                    for l in 0..2 {
                        z = g.conv(z, p[2 * l], Some(p[2 * l + 1]), same)?;
                        z = g.relu(z)?;
                        z = g.max_pool(z, &[2, 2], halved)?;
                    }
                    let z = g.reshape(z, &[n, 64 * 49])?;
                    let z = g.matmul(z, p[4])?;
                    let z = g.add(z, p[5])?;
                    let z = g.relu(z)?;
                    let z = g.matmul(z, p[6])?;
                    let z = g.add(z, p[7])?;
                    let l = g.cross_entropy(z, y)?;
                    g.grad_into(l, &p, &mut grads)?;
                    for (&[p, m, v], &d) in state.iter().zip(&grads) {
                        let q = g.mul_scalar(p, 0.999_99)?;
                        let m1 = g.mul_scalar(m, 0.9)?;
                        let d1 = g.mul_scalar(d, 0.1)?;
                        let m1 = g.add(m1, d1)?;
                        let v1 = g.mul_scalar(v, 0.999)?;
                        let d2 = g.mul(d, d)?;
                        let d2 = g.mul_scalar(d2, 0.001)?;
                        let v1 = g.add(v1, d2)?;
                        let r = g.sqrt(v1)?;
                        let r = g.mul_scalar(r, 1.5)?;
                        let r = g.add_scalar(r, 1e-8)?;
                        let u = g.div(m1, r)?;
                        let u = g.mul_scalar(u, 1e-3)?;
                        let q = g.sub(q, u)?;
                        g.assign(p, q)?;
                        g.assign(m, m1)?;
                        g.assign(v, v1)?;
                    }
                    g.realize(&[l])?;
                    g.release(at)
                },
            );
        }
    }

    b.group("nn");
    {
        // GCN and GAT over 100 000 nodes and 1 000 000 edges, 32 features.
        use ferrostat::nn::{GatConv, GcnConv, Graph};
        use ferrostat::tensor::{Tape, Tensor};
        let mut rng = Rng::seed_from_u64(16);
        let (n, e) = if cfg!(debug_assertions) {
            (100, 1000)
        } else {
            (100_000, 1_000_000)
        };
        let src: Vec<usize> = (0..e).map(|_| rng.next_u64() as usize % n).collect();
        let dst: Vec<usize> = (0..e).map(|_| rng.next_u64() as usize % n).collect();
        let mut tape = Tape::<f32>::new();
        let built = Graph::new(n, &src, &dst).and_then(|g| {
            let gcn = GcnConv::new(&mut tape, 32, 32, &mut rng)?;
            let gat = GatConv::new(&mut tape, 32, 8, 4, true, &mut rng)?;
            let x = tape.param(Tensor::randn(&[n, 32], &mut rng)?)?;
            Ok((g, gcn, gat, x))
        });
        if let Ok((g, gcn, mut gat, x)) = built {
            b.run("gcn_gat_fwd_bwd_100k_nodes_1m_edges", e as u64, || {
                tape.reset();
                let h = gcn.convolve(&mut tape, &g, x)?;
                let y = gat.convolve(&mut tape, &g, h)?;
                let l = tape.mean_all(y)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
    }
    {
        use ferrostat::nn::optim::Optimizer;
        use ferrostat::nn::{Cell, Module, Recurrent, TransformerBlock};
        use ferrostat::tensor::{Tape, Tensor};
        let mut rng = Rng::seed_from_u64(12);
        let big = !cfg!(debug_assertions);
        // One AdamW step over a million parameters.
        let np = if big { 1 << 20 } else { 1 << 12 };
        let mut tape = Tape::<f32>::new();
        if let Ok(Ok(w)) = Tensor::randn(&[np], &mut rng).map(|t| tape.param(t)) {
            let mut opt = Optimizer::adamw(1e-3);
            let grads = tape.sum_all(w).and_then(|l| tape.backward(l));
            if grads.is_ok() {
                b.run("adamw_step_1m_params", np as u64, || opt.step(&mut tape));
            }
        }
        // LSTM forward and backward: 64 sequences of 32 steps, 32 → 128.
        let (bs, steps) = if big { (64, 32) } else { (4, 4) };
        let mut tape = Tape::<f32>::new();
        let lstm = Recurrent::new(&mut tape, Cell::Lstm, 32, 128, 1, &mut rng);
        let seq = Tensor::<f32>::randn(&[bs, steps, 32], &mut rng);
        if let (Ok(mut lstm), Ok(seq)) = (lstm, seq) {
            b.run("lstm_fwd_bwd_64x32x32_h128", (bs * steps) as u64, || {
                tape.reset();
                let s = tape.input(&seq)?;
                let h = lstm.forward(&mut tape, s)?;
                let l = tape.mean_all(h)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
        // A transformer block forward and backward: 16 × 128 tokens, 128 wide.
        let (bs, tokens) = if big { (16, 128) } else { (2, 8) };
        let mut tape = Tape::<f32>::new();
        let block = TransformerBlock::new(&mut tape, 128, 4, 512, &mut rng);
        let seq = Tensor::<f32>::randn(&[bs, tokens, 128], &mut rng);
        if let (Ok(block), Ok(seq)) = (block, seq) {
            let mut block = block.causal(true);
            b.run(
                "transformer_fwd_bwd_16x128_e128",
                (bs * tokens) as u64,
                || {
                    tape.reset();
                    let s = tape.input(&seq)?;
                    let h = block.forward(&mut tape, s)?;
                    let l = tape.mean_all(h)?;
                    tape.zero_grad();
                    tape.backward(l)
                },
            );
        }
        // ResNet-18 (small stem) forward and backward on 32 pictures 3×32×32.
        let bs = if big { 32 } else { 2 };
        let mut tape = Tape::<f32>::new();
        let o = ferrostat::vision::VisionOptions::default().small();
        let net = ferrostat::vision::ResNet::resnet18(&mut tape, 10, o, &mut rng);
        let img = Tensor::<f32>::randn(&[bs, 3, 32, 32], &mut rng);
        if let (Ok(mut net), Ok(img)) = (net, img) {
            b.run("resnet18_fwd_bwd_32x3x32x32", bs as u64, || {
                tape.reset();
                let s = tape.input(&img)?;
                let h = net.forward(&mut tape, s)?;
                let l = tape.mean_all(h)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
        // WordPiece over 10 000 reviews, then BERT-mini forward and
        // backward on 16 texts of 128 tokens.
        let words = [
            "the", "movie", "wasn't", "Great", "plot", "café", "acting", "terribly", "boring!",
        ];
        let n = if big { 10_000 } else { 100 };
        let texts: Vec<String> = (0..n)
            .map(|i| {
                (0..24)
                    .map(|j| words[(i * 7 + j * 3) % 9])
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        if let Ok(v) = ferrostat::text::build_vocab(&texts, 200) {
            let tok = ferrostat::text::Tokenizer::new(&v);
            let mut row = Vec::with_capacity(32);
            b.run("wordpiece_encode_10k_texts", n as u64, || {
                for t in &texts {
                    row.clear();
                    tok.encode_into(black_box(t), 32, &mut row);
                }
                row.len()
            });
            let mut rows = vec![0u32; n * 32];
            b.run("wordpiece_encode_batch_10k_texts", n as u64, || {
                tok.encode_batch(black_box(&texts), 32, &mut rows)
            });
        }
        let (bs, len) = if big { (16, 128) } else { (2, 16) };
        let mut tape = Tape::<f32>::new();
        let cfg = ferrostat::text::BertConfig::MINI;
        let ids: Vec<u32> = (0..bs * len).map(|i| (i * 37 % 1000) as u32 + 5).collect();
        if let Ok(mut bert) = ferrostat::text::Bert::new(&mut tape, cfg, 1005, 2, &mut rng) {
            let y = vec![1usize; bs];
            b.run("bert_mini_fwd_bwd_16x128", (bs * len) as u64, || {
                tape.reset();
                let z = bert.logits(&mut tape, &ids, bs)?;
                let l = tape.cross_entropy(z, &y)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
    }

    b.group("audio");
    {
        use ferrostat::audio::{AudioClassifier, Clip, Complex, Fft, Mel, MelSpectrogram};
        use ferrostat::tensor::Tape;
        let mut rng = Rng::seed_from_u64(11);
        let big = !cfg!(debug_assertions);
        for n in [400usize, 1009, 4096] {
            if let Ok(f) = Fft::new(n) {
                let mut x = vec![Complex::new(0.5, -0.25); n];
                let mut s = vec![Complex::default(); f.scratch_len()];
                b.run(&format!("fft_{n}"), n as u64, || {
                    f.forward(black_box(&mut x), &mut s)
                });
            }
        }
        // Log mel spectrograms of 64 one-second clips at 16 kHz.
        let clips = if big { 64 } else { 2 };
        let waves: Vec<f32> = (0..clips * 16_000)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.3)
            .collect();
        let cfg = Mel::new(16_000);
        if let Ok(mut mel) = MelSpectrogram::new(cfg) {
            let mut out = vec![0.0f32; clips * 64 * cfg.frames(16_000)];
            b.run("log_mel_64_clips_1s_16k", (clips * 16_000) as u64, || {
                mel.forward_into(black_box(&waves), clips, &mut out)
            });
        }
        // Ten seconds of 44.1 kHz audio down to 16 kHz.
        let secs = if big { 10 } else { 1 };
        if let Ok(c) = Clip::new(
            (0..secs * 44_100)
                .map(|i| (i as f32 * 0.01).sin())
                .collect(),
            44_100,
        ) {
            let mut out = Vec::new();
            b.run("resample_10s_44k_to_16k", (secs * 44_100) as u64, || {
                c.resample_into(16_000, &mut out)
            });
        }
        // Classifier (width 0.25) forward and backward on 32 one-second clips.
        let bs = if big { 32 } else { 2 };
        let mut tape = Tape::<f32>::new();
        if let Ok(mut net) = AudioClassifier::new(&mut tape, 10, cfg, 0.25, &mut rng) {
            let y = vec![3usize; bs];
            let w = &waves[..bs * 16_000];
            b.run("audio_classifier_fwd_bwd_32x1s", bs as u64, || {
                tape.reset();
                let z = net.forward(&mut tape, w, bs)?;
                let l = tape.cross_entropy(z, &y)?;
                tape.zero_grad();
                tape.backward(l)
            });
        }
    }

    b.group("rl");
    {
        use ferrostat::rl::{
            fitted_q, record, train_dqn, train_ppo, CartPole, DqnConfig, OfflineConfig, PpoConfig,
        };
        let big = !cfg!(debug_assertions);
        let steps = if big { 16_384 } else { 2048 };
        let cfg = PpoConfig {
            steps,
            ..PpoConfig::default()
        };
        b.run("ppo_cartpole_16k_steps", steps as u64, || {
            train_ppo(|_| CartPole::new(), &cfg, &mut |_, _| {})
        });
        let dsteps = if big { 10_000 } else { 500 };
        let dcfg = DqnConfig {
            steps: dsteps,
            start_after: 100,
            ..DqnConfig::default()
        };
        b.run("dqn_cartpole_10k_steps", dsteps as u64, || {
            train_dqn(&mut CartPole::new(), &dcfg, &mut |_, _| {})
        });
        let eps = if big { 300 } else { 20 };
        if let Ok(log) = record(&mut CartPole::new(), None, 1.0, eps, 1) {
            let ocfg = OfflineConfig {
                iterations: 10,
                trees: 50,
                ..OfflineConfig::default()
            };
            b.run("fitted_q_cartpole_300_episodes", log.steps() as u64, || {
                fitted_q(&log, &ocfg)
            });
        }
    }

    b.group("llm");
    {
        use ferrostat::llm::{Decoder, Llm, LlmConfig, Sampler};
        use ferrostat::tensor::Tape;
        let big = !cfg!(debug_assertions);
        // About 40M parameters: 8 blocks of 512 features, 8 query and 4
        // key-value heads, a 32 000-token vocabulary.
        let cfg = if big {
            LlmConfig {
                tied: true,
                ..LlmConfig::llama(32_000, 512, 512, 1376, 8, 8, 4)
            }
        } else {
            LlmConfig::tiny(500)
        };
        let mut tape = Tape::<f32>::new();
        if let Ok(llm) = Llm::new(&mut tape, cfg, &mut Rng::seed_from_u64(1)) {
            if let Ok(mut dec) = Decoder::<f32>::new(&llm, 128) {
                let mut s = Sampler::new(0.8, 40, 0.95, 3).ok();
                let mut out = Vec::with_capacity(128);
                let prompt: Vec<u32> = (1..17).collect();
                b.run("llm_40m_decode_128_tokens", 128, || {
                    dec.reset();
                    out.clear();
                    match &mut s {
                        Some(s) => dec.generate(&tape, &llm, &prompt, 112, s, None, &mut out),
                        None => Ok(()),
                    }
                });
            }
        }
        let logits: Vec<f32> = (0..32_000)
            .map(|i| ((i * 7919) % 1000) as f32 / 100.0)
            .collect();
        if let Ok(mut s) = Sampler::new(0.8, 40, 0.95, 3) {
            b.run("sample_top_k_top_p_32k_vocab", 1, || s.sample(&logits));
        }
        let tcfg = LlmConfig {
            tied: true,
            ..LlmConfig::llama(1000, 64, 128, 344, 4, 4, 2)
        };
        let mut tape = Tape::<f32>::new();
        if let Ok(mut llm) = Llm::new(&mut tape, tcfg, &mut Rng::seed_from_u64(2)) {
            let toks: Vec<u32> = (0..8 * 64).map(|i| (i * 31 % 1000) as u32).collect();
            let mut opt = ferrostat::nn::optim::Optimizer::adamw(1e-3);
            b.run("llm_train_step_8x64_tokens", toks.len() as u64, || {
                tape.reset();
                let l = llm.loss(&mut tape, &toks, 8, None)?;
                tape.zero_grad();
                tape.backward(l)?;
                opt.step(&mut tape)
            });
        }
    }

    b.group("predict");
    let lin = LinearRegression::new().fit(&x, &t).ok();
    let log = LogisticRegression::new().l2(1e-4).fit(&x, &y).ok();
    let gnb = GaussianNb::new().fit(&x, &y).ok();
    let km = KMeans::new(8).fit(&x, &mut Rng::seed_from_u64(2)).ok();
    let mut values = vec![0.0; ROWS];
    let mut labels = vec![0usize; ROWS];
    let mut proba = Matrix::zeros(ROWS, 3);
    if let (Some(lin), Some(log), Some(gnb), Some(km)) = (lin, log, gnb, km) {
        b.run("linear", rows, || {
            lin.predict_into(black_box(&x), &mut values)
        });
        b.run("logistic_proba", rows, || {
            log.predict_proba_into(black_box(&x), &mut proba)
        });
        b.run("gaussian_nb", rows, || {
            gnb.predict_into(black_box(&x), &mut labels)
        });
        b.run("kmeans", rows, || {
            km.predict_into(black_box(&x), &mut labels)
        });
    }
    let rf = RandomForestClassifier::new(50)
        .max_depth(12)
        .fit(&x, &y, &mut Rng::seed_from_u64(3))
        .ok();
    let gb = GradientBoostingRegressor::new(100)
        .learning_rate(0.1)
        .fit(&x, &t, &mut Rng::seed_from_u64(4))
        .ok();
    let iso = IsolationForest::new(100)
        .fit(&x, &mut Rng::seed_from_u64(5))
        .ok();
    if let (Some(rf), Some(gb), Some(iso)) = (rf, gb, iso) {
        b.run("random_forest_50_proba", rows, || {
            rf.predict_proba_into(black_box(&x), &mut proba)
        });
        b.run("gbdt_100", rows, || {
            gb.predict_into(black_box(&x), &mut values)
        });
        b.run("isolation_forest_100", rows, || {
            iso.score_samples_into(black_box(&x), &mut values)
        });
    }
    // An XGBoost model (8 rounds of depth 3, categories and missing
    // values) read from its UBJSON file, then answering a million rows.
    let ubj = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/xgboost/squared.ubj"
    ))
    .unwrap_or_default();
    b.run("xgboost_load_ubj", 1, || load_xgboost(black_box(&ubj)));
    if let Ok(xg) = FittedGradientBoostingRegressor::from_xgboost(&ubj) {
        let mut x5 = Matrix::zeros(ROWS, 5);
        for i in 0..ROWS {
            for j in 0..5 {
                x5[(i, j)] = x[(i, j)];
            }
            x5[(i, 3)] = (i % 7) as f64;
            if i % 9 == 0 {
                x5[(i, 0)] = f64::NAN;
            }
        }
        b.run("xgboost_import_8x3", rows, || {
            xg.predict_into(black_box(&x5), &mut values)
        });
    }
    // k-NN compares every query with every training row: 50 000 × 10 000.
    let train = Matrix::from_vec(
        10_000.min(ROWS),
        FEATURES,
        x.as_slice()[..10_000.min(ROWS) * FEATURES].to_vec(),
    );
    let queries = 50_000.min(ROWS);
    let q = Matrix::from_vec(
        queries,
        FEATURES,
        x.as_slice()[..queries * FEATURES].to_vec(),
    );
    if let (Ok(train), Ok(q)) = (train, q) {
        if let Ok(knn) = KnnClassifier::new().k(10).fit(&train, &y[..train.rows()]) {
            let mut out = vec![0usize; q.rows()];
            b.run("knn_10", q.rows() as u64, || {
                knn.predict_into(black_box(&q), &mut out)
            });
        }
    }
}
