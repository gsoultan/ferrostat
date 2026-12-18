//! Unsupervised models (PCA, Gaussian mixtures, DBSCAN, LOF, hierarchical
//! clustering) and clustering metrics, each checked against a direct
//! brute-force computation written here or the optimality conditions the
//! fit must satisfy.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::linalg::Matrix;
use ferrostat::metrics;
use ferrostat::ml::*;
use ferrostat::random::Rng;
use ferrostat::StatError;

fn data(n: usize, d: usize, seed: u64) -> Matrix {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(n, d);
    rng.fill_standard_normal(x.as_mut_slice());
    x
}

/// `k` blobs of `per` rows around well separated centres.
fn blobs(per: usize, k: usize, d: usize, spread: f64, seed: u64) -> (Matrix, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let mut x = Matrix::zeros(per * k, d);
    let mut y = Vec::new();
    for c in 0..k {
        for i in 0..per {
            for j in 0..d {
                let centre = if j == c % d {
                    8.0 * (1 + c / d) as f64
                } else {
                    0.0
                };
                x[(c * per + i, j)] = centre + spread * rng.standard_normal();
            }
            y.push(c);
        }
    }
    (x, y)
}

fn dist(a: &[f64], b: &[f64], m: Distance) -> f64 {
    let it = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    match m {
        Distance::Euclidean => it.map(|v| v * v).sum::<f64>().sqrt(),
        Distance::Manhattan => it.sum(),
        Distance::Chebyshev => it.fold(0.0, f64::max),
        Distance::Minkowski(p) => it.map(|v| v.powf(p)).sum::<f64>().powf(1.0 / p),
    }
}

#[test]
fn pca_recovers_the_covariance_eigenstructure() {
    let mut x = data(500, 4, 1);
    // Correlate the columns.
    for i in 0..500 {
        let (a, b) = (x[(i, 0)], x[(i, 1)]);
        x[(i, 1)] = a * 2.0 + 0.3 * b;
        x[(i, 2)] += a - b;
        x[(i, 3)] = x[(i, 3)] * 0.01 + 7.0;
    }
    let p = Pca::all().fit(&x).unwrap();
    let c = p.components();
    // Orthonormal rows.
    for a in 0..4 {
        for b in 0..4 {
            let dot: f64 = c.row(a).iter().zip(c.row(b)).map(|(u, v)| u * v).sum();
            assert!(
                (dot - f64::from(u8::from(a == b))).abs() < 1e-12,
                "{a} {b} {dot}"
            );
        }
        // scikit-learn's sign: the largest entry is positive.
        let big = c
            .row(a)
            .iter()
            .copied()
            .fold(0.0f64, |m, v| if v.abs() > m.abs() { v } else { m });
        assert!(big > 0.0);
    }
    // Scores have the explained variances and are uncorrelated.
    let z = p.transform(&x).unwrap();
    for a in 0..4 {
        let var: f64 = (0..500).map(|i| z[(i, a)] * z[(i, a)]).sum::<f64>() / 499.0;
        assert!(
            (var - p.explained_variance()[a]).abs() <= 1e-10 * var.max(1e-300),
            "{var}"
        );
        for b in 0..a {
            let cov: f64 = (0..500).map(|i| z[(i, a)] * z[(i, b)]).sum::<f64>() / 499.0;
            assert!(cov.abs() < 1e-10, "{cov}");
        }
    }
    let ratio: f64 = p.explained_variance_ratio().iter().sum();
    assert!((ratio - 1.0).abs() < 1e-14);
    // Every component kept: the round trip is exact.
    let back = p.inverse_transform(&z).unwrap();
    for (a, b) in back.as_slice().iter().zip(x.as_slice()) {
        assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()), "{a} {b}");
    }
    // Whitened scores have unit variance; variance selection keeps enough.
    let w = Pca::new(2).whiten(true).fit(&x).unwrap();
    let zw = w.transform(&x).unwrap();
    for a in 0..2 {
        let var: f64 = (0..500).map(|i| zw[(i, a)] * zw[(i, a)]).sum::<f64>() / 499.0;
        assert!((var - 1.0).abs() < 1e-10);
    }
    let v = Pca::variance(0.95).fit(&x).unwrap();
    let kept: f64 = v.explained_variance_ratio().iter().sum();
    assert!(kept > 0.95);
    assert!(kept - v.explained_variance_ratio().last().unwrap() <= 0.95);
}

#[test]
fn gaussian_mixture_reaches_an_em_fixed_point() {
    let (x, truth) = blobs(150, 3, 2, 1.0, 2);
    for cov in [
        CovarianceType::Full,
        CovarianceType::Tied,
        CovarianceType::Diag,
        CovarianceType::Spherical,
    ] {
        let m = GaussianMixture::new(3)
            .covariance_type(cov)
            .tol(1e-12)
            .max_iter(2_000)
            .fit(&x, &mut Rng::seed_from_u64(3))
            .unwrap();
        assert!(m.converged(), "{cov:?}");
        // The responsibilities of the final parameters give back the same
        // weights and means (the M-step's fixed point).
        let r = m.predict_proba(&x).unwrap();
        for c in 0..3 {
            let nk: f64 = (0..x.rows()).map(|i| r[(i, c)]).sum();
            assert!(
                (nk / x.rows() as f64 - m.weights()[c]).abs() < 1e-8,
                "{cov:?} weight"
            );
            for j in 0..2 {
                let mean = (0..x.rows()).map(|i| r[(i, c)] * x[(i, j)]).sum::<f64>() / nk;
                assert!(
                    (mean - m.means()[(c, j)]).abs() < 1e-7,
                    "{cov:?} mean {mean}"
                );
            }
        }
        // Clusters match the blobs.
        let labels = m.predict(&x).unwrap();
        for c in 0..3 {
            let first = labels[c * 150];
            assert!(
                labels[c * 150..(c + 1) * 150].iter().all(|&l| l == first),
                "{cov:?}"
            );
            assert!(truth[c * 150] == c);
        }
        assert!(m.bic(&x).unwrap() > m.aic(&x).unwrap());
    }

    // One full component: the density is the normal with the sample mean
    // and the maximum-likelihood covariance plus reg_covar.
    let x = data(300, 3, 4);
    let m = GaussianMixture::new(1)
        .fit(&x, &mut Rng::seed_from_u64(0))
        .unwrap();
    let n = 300.0;
    let mean: Vec<f64> = (0..3)
        .map(|j| (0..300).map(|i| x[(i, j)]).sum::<f64>() / n)
        .collect();
    let mut s = Matrix::zeros(3, 3);
    for i in 0..300 {
        for a in 0..3 {
            for b in 0..3 {
                s[(a, b)] += (x[(i, a)] - mean[a]) * (x[(i, b)] - mean[b]) / n;
            }
        }
    }
    for a in 0..3 {
        s[(a, a)] += 1e-6;
    }
    let cov = m.covariance(0).unwrap();
    assert!(cov.approx_eq(&s, 1e-12), "{cov:?} vs {s:?}");
    let inv = s.inverse().unwrap();
    let det = s.determinant().unwrap();
    let mut got = vec![0.0; 300];
    m.score_samples_into(&x, &mut got).unwrap();
    for i in 0..300 {
        let dv: Vec<f64> = (0..3).map(|j| x[(i, j)] - mean[j]).collect();
        let q: f64 = (0..3)
            .map(|a| (0..3).map(|b| dv[a] * inv[(a, b)] * dv[b]).sum::<f64>())
            .sum();
        let want = -0.5 * (3.0 * (2.0 * std::f64::consts::PI).ln() + det.ln() + q);
        assert!((got[i] - want).abs() < 1e-10, "{} vs {want}", got[i]);
    }
}

/// Plain DBSCAN on the full distance matrix.
fn dbscan_reference(x: &Matrix, eps: f64, min: usize, m: Distance) -> (Vec<bool>, Vec<Vec<usize>>) {
    let n = x.rows();
    let nbrs: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| dist(x.row(i), x.row(j), m) <= eps)
                .collect()
        })
        .collect();
    let core: Vec<bool> = nbrs.iter().map(|v| v.len() >= min).collect();
    (core, nbrs)
}

#[test]
fn dbscan_matches_the_definition() {
    let (mut x, _) = blobs(120, 3, 2, 0.8, 5);
    let noise = data(40, 2, 6);
    let mut rows: Vec<Vec<f64>> = (0..x.rows()).map(|i| x.row(i).to_vec()).collect();
    rows.extend((0..40).map(|i| vec![noise[(i, 0)] * 12.0, noise[(i, 1)] * 12.0]));
    x = Matrix::from_rows(&rows).unwrap();
    for (eps, min, m) in [
        (0.6, 5, Distance::Euclidean),
        (0.8, 4, Distance::Manhattan),
        (0.5, 6, Distance::Chebyshev),
        (0.7, 5, Distance::Minkowski(3.0)),
    ] {
        let fit = Dbscan::new(eps, min).metric(m).fit(&x).unwrap();
        let (core, nbrs) = dbscan_reference(&x, eps, min, m);
        assert_eq!(fit.core(), core, "{m:?}");
        let labels = fit.labels();
        for i in 0..x.rows() {
            let reaching: Vec<usize> = nbrs[i].iter().copied().filter(|&j| core[j]).collect();
            match labels[i] {
                None => assert!(
                    !core[i] && reaching.is_empty(),
                    "{m:?} row {i} should be in a cluster"
                ),
                Some(c) => {
                    if core[i] {
                        // Core neighbours share the cluster.
                        for &j in &reaching {
                            assert_eq!(labels[j], Some(c), "{m:?} core {i} and {j}");
                        }
                    } else {
                        assert!(
                            reaching.iter().any(|&j| labels[j] == Some(c)),
                            "{m:?} border {i}"
                        );
                    }
                }
            }
        }
        // Clusters are numbered by their first core row.
        let mut next = 0;
        for i in 0..x.rows() {
            if core[i] {
                let c = labels[i].unwrap();
                assert!(c <= next);
                if c == next {
                    next += 1;
                }
            }
        }
        assert_eq!(next, fit.n_clusters());
    }
}

/// LOF by brute force, as scikit-learn defines it.
fn lof_reference(x: &Matrix, k: usize, m: Distance) -> Vec<f64> {
    let n = x.rows();
    let knn: Vec<Vec<(f64, usize)>> = (0..n)
        .map(|i| {
            let mut v: Vec<(f64, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (dist(x.row(i), x.row(j), m), j))
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v.truncate(k);
            v
        })
        .collect();
    let kd: Vec<f64> = knn.iter().map(|v| v[k - 1].0).collect();
    let lrd: Vec<f64> = knn
        .iter()
        .map(|v| 1.0 / (v.iter().map(|&(d, o)| d.max(kd[o])).sum::<f64>() / k as f64 + 1e-10))
        .collect();
    (0..n)
        .map(|i| -(knn[i].iter().map(|&(_, o)| lrd[o]).sum::<f64>() / k as f64) / lrd[i])
        .collect()
}

#[test]
fn lof_matches_brute_force() {
    let (x, _) = blobs(100, 2, 3, 1.0, 7);
    for (k, m) in [
        (10, Distance::Euclidean),
        (20, Distance::Manhattan),
        (5, Distance::Chebyshev),
    ] {
        let fit = LocalOutlierFactor::new(k).metric(m).fit(&x).unwrap();
        let want = lof_reference(&x, k, m);
        for (a, b) in fit.negative_outlier_factor().iter().zip(&want) {
            assert!((a - b).abs() < 1e-12 * b.abs(), "{m:?}: {a} vs {b}");
        }
    }
    // Novelty scores of the training rows, against all training rows
    // (themselves included), and the contamination offset.
    let fit = LocalOutlierFactor::new(10)
        .contamination(0.1)
        .fit(&x)
        .unwrap();
    let flagged = fit.is_outlier().iter().filter(|&&f| f).count();
    assert!((19..=21).contains(&flagged), "{flagged}");
    let mut s = vec![0.0; x.rows()];
    fit.score_samples_into(&x, &mut s).unwrap();
    assert!(s.iter().all(|v| v.is_finite() && *v < 0.0));
}

/// Naive agglomerative clustering on the full matrix, with the
/// Lance–Williams updates: the reference for every linkage.
fn linkage_reference(x: &Matrix, l: Linkage) -> Vec<f64> {
    let n = x.rows();
    let mut d = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let e = dist(x.row(i), x.row(j), Distance::Euclidean);
            d[i][j] = if l == Linkage::Ward { e * e } else { e };
        }
    }
    let mut size = vec![1.0; n];
    let mut alive = vec![true; n];
    let mut out = Vec::new();
    for _ in 1..n {
        let mut best = (f64::INFINITY, 0, 0);
        for i in 0..n {
            for j in i + 1..n {
                if alive[i] && alive[j] && d[i][j] < best.0 {
                    best = (d[i][j], i, j);
                }
            }
        }
        let (v, a, b) = best;
        out.push(if l == Linkage::Ward { v.sqrt() } else { v });
        for c in 0..n {
            if !alive[c] || c == a || c == b {
                continue;
            }
            let (na, nb, nc) = (size[a], size[b], size[c]);
            let new = match l {
                Linkage::Single => d[a][c].min(d[b][c]),
                Linkage::Complete => d[a][c].max(d[b][c]),
                Linkage::Average => (na * d[a][c] + nb * d[b][c]) / (na + nb),
                // Lance–Williams for squared Ward distances.
                Linkage::Ward => {
                    ((na + nc) * d[a][c] + (nb + nc) * d[b][c] - nc * d[a][b]) / (na + nb + nc)
                }
            };
            d[a][c] = new;
            d[c][a] = new;
        }
        size[a] += size[b];
        alive[b] = false;
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

#[test]
fn hierarchical_clustering_matches_the_naive_algorithm() {
    let (x, truth) = blobs(15, 4, 2, 0.7, 8);
    for l in [
        Linkage::Ward,
        Linkage::Complete,
        Linkage::Average,
        Linkage::Single,
    ] {
        let fit = AgglomerativeClustering::new(4).linkage(l).fit(&x).unwrap();
        let want = linkage_reference(&x, l);
        assert_eq!(fit.merges().len(), x.rows() - 1);
        for (m, w) in fit.merges().iter().zip(&want) {
            assert!(
                (m.distance - w).abs() < 1e-10 * (1.0 + w),
                "{l:?}: {} vs {w}",
                m.distance
            );
        }
        assert_eq!(fit.merges().last().unwrap().size, x.rows());
        // Four blobs, four clusters, labelled in order of first row.
        for (i, (&a, &t)) in fit.labels().iter().zip(&truth).enumerate() {
            assert_eq!(a, t, "{l:?} row {i}");
        }
    }
    let one = AgglomerativeClustering::new(1).fit(&x).unwrap();
    assert!(one.labels().iter().all(|&l| l == 0));
    let all = AgglomerativeClustering::new(x.rows()).fit(&x).unwrap();
    assert_eq!(all.labels(), (0..x.rows()).collect::<Vec<_>>());
}

#[test]
fn clustering_metrics_match_brute_force() {
    let (x, y) = blobs(30, 3, 2, 1.5, 9);
    let n = x.rows();
    let mut s = vec![0.0; n];
    metrics::silhouette_samples_into(&x, &y, &mut s).unwrap();
    for i in 0..n {
        let mean = |c: usize, skip: bool| {
            let rows: Vec<usize> = (0..n).filter(|&j| y[j] == c && !(skip && j == i)).collect();
            rows.iter()
                .map(|&j| dist(x.row(i), x.row(j), Distance::Euclidean))
                .sum::<f64>()
                / rows.len() as f64
        };
        let a = mean(y[i], true);
        let b = (0..3)
            .filter(|&c| c != y[i])
            .map(|c| mean(c, false))
            .fold(f64::INFINITY, f64::min);
        let want = (b - a) / a.max(b);
        assert!((s[i] - want).abs() < 1e-12, "{} vs {want}", s[i]);
    }
    let score = metrics::silhouette_score(&x, &y).unwrap();
    assert!((score - s.iter().sum::<f64>() / n as f64).abs() < 1e-15);
    assert!(score > 0.6);

    // Calinski–Harabasz and Davies–Bouldin on a tiny case by hand.
    let t = Matrix::from_rows(&[vec![0.0], vec![2.0], vec![10.0], vec![12.0]]).unwrap();
    let ty = [0, 0, 1, 1];
    // Centroids 1 and 11, overall 6: B = 2·25 + 2·25 = 100, W = 4.
    let ch = metrics::calinski_harabasz(&t, &ty).unwrap();
    assert!((ch - 100.0 * 2.0 / (4.0 * 1.0)).abs() < 1e-12);
    // Scatter 1 each, separation 10: DB = (1 + 1)/10.
    let db = metrics::davies_bouldin(&t, &ty).unwrap();
    assert!((db - 0.2).abs() < 1e-15);
    assert!(metrics::silhouette_score(&t, &[0, 0, 0, 0]).is_err());
    assert!(metrics::silhouette_score(&t, &[0, 1, 2, 3]).is_err());
}

#[test]
fn unsupervised_fits_do_not_depend_on_the_thread_count() {
    let (x, _) = blobs(8_000, 4, 5, 1.0, 10);
    let fit = || {
        (
            GaussianMixture::new(4)
                .fit(&x, &mut Rng::seed_from_u64(1))
                .unwrap(),
            Dbscan::new(0.9, 8).fit(&x).unwrap(),
            LocalOutlierFactor::new(15)
                .fit(&x)
                .unwrap()
                .negative_outlier_factor()
                .to_vec(),
            Pca::new(3).fit(&x).unwrap(),
        )
    };
    let many = fit();
    let one = looma::with_max_threads(1, fit);
    assert!(many == one);
}

#[test]
fn unsupervised_inputs_are_checked() {
    let x = data(20, 3, 11);
    let mut nan = x.clone();
    nan[(2, 2)] = f64::NAN;
    let mut rng = Rng::seed_from_u64(0);
    let empty = Matrix::zeros(0, 3);
    assert_eq!(Pca::new(2).fit(&nan), Err(StatError::NaNInput));
    assert!(Pca::new(0).fit(&x).is_err());
    assert!(Pca::new(4).fit(&x).is_err());
    assert!(Pca::variance(1.0).fit(&x).is_err());
    assert!(Pca::new(1)
        .fit(&Matrix::from_rows(&[vec![1.0, 2.0]]).unwrap())
        .is_err());
    assert!(GaussianMixture::new(0).fit(&x, &mut rng).is_err());
    assert!(GaussianMixture::new(30).fit(&x, &mut rng).is_err());
    assert!(GaussianMixture::new(2)
        .reg_covar(-1.0)
        .fit(&x, &mut rng)
        .is_err());
    assert_eq!(
        GaussianMixture::new(2).fit(&nan, &mut rng).err(),
        Some(StatError::NaNInput)
    );
    assert!(Dbscan::new(0.0, 5).fit(&x).is_err());
    assert!(Dbscan::new(0.5, 0).fit(&x).is_err());
    assert!(Dbscan::new(0.5, 5).fit(&empty).is_err());
    assert!(Dbscan::new(0.5, 5)
        .metric(Distance::Minkowski(0.5))
        .fit(&x)
        .is_err());
    assert!(LocalOutlierFactor::new(0).fit(&x).is_err());
    assert!(LocalOutlierFactor::new(5)
        .contamination(0.9)
        .fit(&x)
        .is_err());
    assert!(AgglomerativeClustering::new(0).fit(&x).is_err());
    assert!(AgglomerativeClustering::new(21).fit(&x).is_err());
    assert!(AgglomerativeClustering::new(2)
        .metric(Distance::Manhattan)
        .fit(&x)
        .is_err());
    assert!(metrics::silhouette_score(&x, &[0; 5]).is_err());

    // Degenerate but valid: identical rows.
    let same = Matrix::filled(30, 2, 3.0);
    let d = Dbscan::new(0.1, 5).fit(&same).unwrap();
    assert!(d.labels().iter().all(|&l| l == Some(0)));
    let l = LocalOutlierFactor::new(5).fit(&same).unwrap();
    assert!(l
        .negative_outlier_factor()
        .iter()
        .all(|v| (v + 1.0).abs() < 1e-12));
    let a = AgglomerativeClustering::new(2).fit(&same).unwrap();
    assert_eq!(a.merges().len(), 29);
    let g = GaussianMixture::new(1).fit(&same, &mut rng).unwrap();
    assert!(g.score(&same).unwrap().is_finite());
    let p = Pca::new(1).fit(&same).unwrap();
    assert_eq!(p.explained_variance(), [0.0]);
}
