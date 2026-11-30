//! Ported from SuperKMeans/tests/test_superkmeans.cpp.

use std::collections::HashSet;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

#[allow(unused_imports)]
use rand_distr::Distribution as _;

use superkmeans::adsampling::ADSamplingPruner;
use superkmeans::common::PRUNER_INITIAL_THRESHOLD;
use superkmeans::{Exec, Matrix, Parallelism, SuperKMeans, SuperKMeansConfig, Vectors, make_blobs};

fn default_blobs(n: usize, d: usize, n_clusters: usize) -> Vec<f32> {
    make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42)
}

#[test]
fn basic_training_small_dataset() {
    let n = 1000;
    let d = 32;
    let n_clusters = 10;
    let data = default_blobs(n, d, n_clusters);

    let cfg = SuperKMeansConfig {
        iters: 10,
        verbose: false,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let trained = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap();
    assert_eq!(trained.centroids.len(), n_clusters * d);
    assert_eq!(trained.cluster_sizes.len(), n_clusters);
    assert_eq!(trained.assignments.len(), n);
}

#[test]
fn all_clusters_used() {
    let n = 10_000;
    let d = 128;
    let n_clusters = 50;
    let data = default_blobs(n, d, n_clusters);

    let cfg = SuperKMeansConfig {
        iters: 25,
        verbose: false,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let centroids = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap()
        .centroids;

    let assignments = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&centroids, n_clusters, d),
    );
    let used: HashSet<u32> = assignments.iter().copied().collect();
    assert_eq!(
        used.len(),
        n_clusters,
        "expected all {n_clusters} clusters to be used, only {} were",
        used.len()
    );
}

#[test]
fn perform_assignments_populates_assignments() {
    let n = 1000;
    let d = 32;
    let n_clusters = 10;
    let data = default_blobs(n, d, n_clusters);

    let cfg = SuperKMeansConfig {
        iters: 10,
        verbose: false,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let centroids = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap()
        .centroids;
    let assignments = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&centroids, n_clusters, d),
    );

    assert_eq!(assignments.len(), n);
    for (i, &a) in assignments.iter().enumerate() {
        assert!(
            (a as usize) < n_clusters,
            "assignment {i} has invalid cluster index: {a}"
        );
    }
}

// ----- InvalidInputs: split into one #[should_panic] per case -----

#[test]
#[should_panic(expected = "n must be >= n_clusters")]
fn invalid_n_less_than_n_clusters() {
    let n = 1000;
    let d = 32;
    let data = default_blobs(n, d, 10);
    let kmeans = SuperKMeans::new(d);
    kmeans.train(&mut Matrix::new(&data, n, d), n + 10).unwrap();
}

#[test]
#[should_panic(expected = "n_clusters must be positive")]
fn invalid_zero_n_clusters() {
    let data = default_blobs(100, 32, 10);
    let _ = SuperKMeans::new(32).train(&mut Matrix::new(&data, 100, 32), 0);
}

#[test]
#[should_panic(expected = "dimensionality must be positive")]
fn invalid_zero_dimensionality() {
    let _ = SuperKMeans::new(0);
}

#[test]
#[should_panic(expected = "iters must be positive")]
fn invalid_zero_iters() {
    let cfg = SuperKMeansConfig {
        iters: 0,
        ..Default::default()
    };
    let _ = SuperKMeans::with_config(32, cfg);
}

// ----- One model, many runs -----

/// A run on a reused model is the run a fresh model gives, whatever the model
/// trained before.
#[test]
fn one_model_trains_many_datasets_and_cluster_counts() {
    let d = 32;
    let first = default_blobs(2_000, d, 10);
    let second = make_blobs(3_000, d, 20, false, 1.0, 10.0, 7);
    let kmeans = SuperKMeans::new(d);

    for (data, n, k) in [
        (&first, 2_000, 10),
        (&second, 3_000, 20),
        (&first, 2_000, 25),
        (&first, 2_000, 10),
    ] {
        let reused = kmeans.train(&mut Matrix::new(data, n, d), k).unwrap();
        let fresh = SuperKMeans::new(d)
            .train(&mut Matrix::new(data, n, d), k)
            .unwrap();
        assert_eq!(reused.centroids, fresh.centroids);
        assert_eq!(reused.assignments, fresh.assignments);
        assert_eq!(reused.cluster_sizes, fresh.cluster_sizes);
    }
}

/// Downstream caches one trainer in an `Arc` and trains from worker threads.
#[test]
fn trainers_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SuperKMeans>();
    assert_send_sync::<superkmeans::HierarchicalSuperKMeans>();
}

/// Training takes `&self`, so threads share one model, whether each caller
/// computes on its own thread or all of them on the model's pool.
#[test]
fn one_model_trains_from_several_threads() {
    let (n, d, k) = (2_000, 32, 10);
    let data = default_blobs(n, d, k);
    let expected = SuperKMeans::new(d)
        .train(&mut Matrix::new(&data, n, d), k)
        .unwrap();

    for parallelism in [Parallelism::Sequential, Parallelism::threads(2)] {
        let kmeans = SuperKMeans::with_config(
            d,
            SuperKMeansConfig {
                parallelism,
                ..Default::default()
            },
        );
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let trained = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();
                    assert_eq!(trained.centroids, expected.centroids);
                    assert_eq!(trained.assignments, expected.assignments);
                });
            }
        });
    }
}

// ----- Early termination -----

fn make_well_separated_blobs(n: usize, d: usize, n_clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let noise = Normal::new(0.0_f32, 0.5).unwrap();
    let mut centers = vec![0.0_f32; n_clusters * d];
    for c in 0..n_clusters {
        for j in 0..d {
            centers[c * d + j] = c as f32 * 20.0 + if j % 2 == 0 { 5.0 } else { -5.0 };
        }
    }
    let mut data = vec![0.0_f32; n * d];
    for i in 0..n {
        let cluster = i % n_clusters;
        for j in 0..d {
            data[i * d + j] = centers[cluster * d + j] + noise.sample(&mut rng);
        }
    }
    data
}

#[test]
fn early_termination_shift_below_tol_stops() {
    let n = 10_000;
    let d = 64;
    let n_clusters = 5;
    let max_iters = 100;
    let data = make_well_separated_blobs(n, d, n_clusters, 42);

    let cfg_early = SuperKMeansConfig {
        iters: max_iters,
        early_termination: true,
        tol: 1e-2,
        verbose: false,
        seed: 42,
        ..Default::default()
    };
    let iters_with_early = SuperKMeans::with_config(d, cfg_early)
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap()
        .iteration_stats
        .len();

    let cfg_no_early = SuperKMeansConfig {
        iters: max_iters,
        early_termination: false,
        verbose: false,
        seed: 42,
        ..Default::default()
    };
    let iters_no_early = SuperKMeans::with_config(d, cfg_no_early)
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap()
        .iteration_stats
        .len();

    assert!(
        iters_with_early < max_iters as usize,
        "early termination should stop before max_iters={max_iters}, got {iters_with_early}"
    );
    assert_eq!(
        iters_no_early, max_iters as usize,
        "without early termination should run all {max_iters} iterations"
    );
    assert!(
        iters_with_early < iters_no_early,
        "early termination ({iters_with_early}) should use fewer iterations than no early ({iters_no_early})"
    );
}

#[test]
fn early_termination_disabled_runs_all_iterations() {
    let n = 10_000;
    let d = 32;
    let n_clusters = 5;
    let max_iters = 50;
    let data = default_blobs(n, d, n_clusters);

    let cfg = SuperKMeansConfig {
        iters: max_iters,
        early_termination: false,
        verbose: false,
        ..Default::default()
    };
    let trained = SuperKMeans::with_config(d, cfg)
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap();
    assert_eq!(
        trained.iteration_stats.len(),
        max_iters as usize,
        "with early_termination=false, should run exactly {max_iters} iterations"
    );
}

// ----- Angular mode -----

#[test]
fn angular_mode_normalizes() {
    let n = 5000;
    let d = 64;
    let n_clusters = 50;
    let data = default_blobs(n, d, n_clusters);

    let cfg = SuperKMeansConfig {
        iters: 10,
        angular: true,
        verbose: false,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let centroids = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap()
        .centroids;
    assert_eq!(centroids.len(), n_clusters * d);

    for c in 0..n_clusters {
        let row = &centroids[c * d..(c + 1) * d];
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "centroid {c} should be unit-norm in angular mode (got {norm})"
        );
    }
}

// ----- Pre-rotated data equivalence -----

#[test]
fn pre_rotated_data_produces_identical_results() {
    let n = 10_000;
    let d = 256;
    let k = 100;
    let seed = 42_u64;
    let data = make_blobs(n, d, k, false, 1.0, 10.0, seed);

    // Case 1: SuperKMeans rotates internally, returns rotated centroids.
    let cfg1 = SuperKMeansConfig {
        iters: 10,
        seed,
        verbose: false,
        data_already_rotated: false,
        unrotate_centroids: false,
        ..Default::default()
    };
    let centroids1 = SuperKMeans::with_config(d, cfg1)
        .train(&mut Matrix::new(&data, n, d), k)
        .unwrap()
        .centroids;

    // Case 2: rotate externally with the same pruner config, then run with
    // data_already_rotated=true (which forces unrotate_centroids=false).
    let pruner = ADSamplingPruner::new(d, PRUNER_INITIAL_THRESHOLD, seed);
    let mut rotated_data = vec![0.0_f32; n * d];
    pruner.rotate(&data, &mut rotated_data, n, Exec::Sequential);

    let cfg2 = SuperKMeansConfig {
        iters: 10,
        seed,
        verbose: false,
        data_already_rotated: true,
        unrotate_centroids: true, // should be forced to false by the constructor
        ..Default::default()
    };
    let centroids2 = SuperKMeans::with_config(d, cfg2)
        .train(&mut Matrix::new(&rotated_data, n, d), k)
        .unwrap()
        .centroids;

    assert_eq!(centroids1.len(), centroids2.len());
    assert_eq!(centroids1.len(), k * d);

    let mut mismatches = 0;
    let mut max_abs_error = 0.0_f32;
    let mut sum_abs_error = 0.0_f32;
    for i in 0..k * d {
        let e = (centroids1[i] - centroids2[i]).abs();
        if e > max_abs_error {
            max_abs_error = e;
        }
        sum_abs_error += e;
        if e > 1e-4 {
            mismatches += 1;
        }
    }
    let avg_abs_error = sum_abs_error / (k * d) as f32;

    assert_eq!(
        mismatches,
        0,
        "centroids should match within numerical precision. mismatches={mismatches}/{}, max={max_abs_error}, avg={avg_abs_error}",
        k * d
    );
    assert!(
        max_abs_error < 1e-3,
        "max abs error {max_abs_error} too large"
    );
    assert!(
        avg_abs_error < 1e-5,
        "avg abs error {avg_abs_error} too large"
    );
}

fn assert_centroids_match(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    let mut max_abs_error = 0.0_f32;
    for i in 0..a.len() {
        let e = (a[i] - b[i]).abs();
        if e > max_abs_error {
            max_abs_error = e;
        }
    }
    assert!(
        max_abs_error < tol,
        "max abs error {max_abs_error} exceeds {tol}"
    );
}

#[test]
fn train_owned_matches_train() {
    let n = 5_000;
    let d = 64;
    let k = 50;
    let data = default_blobs(n, d, k);

    let cfg = SuperKMeansConfig {
        iters: 10,
        seed: 42,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let borrowed = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();

    let mut owned_data = Vectors::new(data.clone(), d);
    let owned = kmeans.train(&mut owned_data, k).unwrap();

    assert_centroids_match(&borrowed.centroids, &owned.centroids, 1e-4);
}

/// The owned path rotates the caller's buffer in place rather than allocating a
/// second copy, so it must still land on exactly the same centroids.
#[test]
fn hierarchical_train_owned_matches_train() {
    use superkmeans::{HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig};

    let n = 10_000;
    let d = 64;
    let data = make_blobs(n, d, 200, false, 1.0, 10.0, 42);

    let mut cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: 50,
        ..Default::default()
    };
    cfg.base.seed = 42;
    cfg.base.suppress_warnings = true;

    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
    let borrowed = kmeans.train(&mut Matrix::new(&data, n, d));

    let mut owned_data = Vectors::new(data.clone(), d);
    let owned = kmeans.train(&mut owned_data);

    assert_eq!(
        borrowed.n_clusters(),
        owned.n_clusters(),
        "owned path produced a different cluster count"
    );
    assert_centroids_match(&borrowed.centroids, &owned.centroids, 1e-4);
}

/// Every split of every run goes through the model's one `SuperKMeans`, and
/// none of them leaves state behind for the next.
#[test]
fn one_hierarchical_model_trains_many_datasets() {
    use superkmeans::{HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig};

    let d = 32;
    let first = make_blobs(4_000, d, 40, false, 1.0, 10.0, 42);
    let second = make_blobs(6_000, d, 80, false, 1.0, 10.0, 7);
    let cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: 50,
        ..Default::default()
    };
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg.clone());

    for (data, n) in [(&first, 4_000), (&second, 6_000), (&first, 4_000)] {
        let reused = kmeans.train(&mut Matrix::new(data, n, d));
        let fresh = HierarchicalSuperKMeans::with_config(d, cfg.clone())
            .train(&mut Matrix::new(data, n, d));
        assert_eq!(reused.centroids, fresh.centroids);
        assert_eq!(reused.cluster_sizes, fresh.cluster_sizes);
    }
}
