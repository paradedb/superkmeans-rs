//! Where a model computes does not change what it computes: every mode of
//! [`Parallelism`] returns the sequential result, bit for bit.

mod common;

use std::sync::Arc;

use common::every_model_operation;
use superkmeans::{
    AssignmentMode, HierarchicalAssigner, HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig,
    Matrix, Parallelism, SoarAssigner, SuperKMeans, SuperKMeansConfig, assign,
    assign_soar_replicas, make_blobs,
};

fn models(
    d: usize,
    angular: bool,
    parallelism: Parallelism,
) -> (SuperKMeans, HierarchicalSuperKMeans) {
    let base = SuperKMeansConfig {
        parallelism,
        angular,
        suppress_warnings: true,
        ..Default::default()
    };
    let hier_cfg = HierarchicalSuperKMeansConfig {
        base: SuperKMeansConfig {
            use_aggressive_split: true,
            ..base.clone()
        },
        target_leaf_size: 50,
        ..Default::default()
    };
    (
        SuperKMeans::with_config(d, base),
        HierarchicalSuperKMeans::with_config(d, hier_cfg),
    )
}

/// The parallel modes: pools the model owns, and one the caller shares.
fn pools() -> [(&'static str, Parallelism); 3] {
    let shared = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    [
        ("one thread", Parallelism::threads(1)),
        ("four threads", Parallelism::threads(4)),
        ("a shared pool", Parallelism::Pool(Arc::new(shared))),
    ]
}

fn assert_every_mode_agrees(n: usize, d: usize, k: usize, angular: bool) {
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 42);
    let (flat, hier) = models(d, angular, Parallelism::Sequential);
    let sequential = every_model_operation(&flat, &hier, &data, n, k);

    for (mode, parallelism) in pools() {
        let (flat, hier) = models(d, angular, parallelism);
        let parallel = every_model_operation(&flat, &hier, &data, n, k);
        assert!(
            parallel == sequential,
            "n={n} d={d} k={k}: {mode} computed something else than the calling thread"
        );
    }
}

/// Wide enough for every kernel to fan out on a pool: the pruning search
/// (`d >= 128`, `k > 256`), and the norms, scatter and shift, which stay
/// sequential below a size.
#[test]
fn every_mode_agrees_on_the_pruning_path() {
    assert_every_mode_agrees(3_000, 256, 300, false);
}

/// Too narrow to prune: every pass is the exact GEMM search.
#[test]
fn every_mode_agrees_on_the_gemm_path() {
    assert_every_mode_agrees(4_000, 32, 40, true);
}

/// The model-less functions follow the thread that calls them, and return
/// the same assignments from a thread in a pool as from one outside.
#[test]
fn model_less_functions_agree_inside_and_outside_a_pool() {
    let (n, d, k) = (3_000, 64, 300);
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 7);
    let centroids = make_blobs(k, d, 60, true, 1.0, 10.0, 8);
    let vectors = Matrix::new(&data, n, d);
    let centroids = Matrix::new(&centroids, k, d);
    let hier = HierarchicalSuperKMeans::with_config(
        d,
        HierarchicalSuperKMeansConfig {
            target_leaf_size: 40,
            ..Default::default()
        },
    );
    let trained = hier.train(&mut Matrix::new(&data, n, d));
    let all = || {
        let routed = HierarchicalAssigner::from_result(&trained);
        (
            assign(vectors, centroids),
            assign_soar_replicas(vectors, centroids, 2.0, 3),
            SoarAssigner::with_candidates(centroids, 2.0, 3, 16).assign(vectors),
            routed.assign(vectors, AssignmentMode::Exact),
            routed.assign(
                vectors,
                AssignmentMode::Approximate {
                    meso_probe_fraction: 0.25,
                },
            ),
            routed.assign_soar(vectors, AssignmentMode::Exact, 2.0, 3, 16),
            routed.assign_soar(
                vectors,
                AssignmentMode::Approximate {
                    meso_probe_fraction: 0.25,
                },
                2.0,
                3,
                16,
            ),
            make_blobs(500, 16, 4, true, 1.0, 10.0, 9),
        )
    };

    let outside = all();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    assert!(pool.install(all) == outside);
}

/// Multiple models sharing one caller-owned pool can be driven concurrently
/// from separate threads and still match sequential output bit for bit.
#[test]
fn shared_pool_serves_multiple_models_concurrently() {
    let (n, d, k) = (2_000, 128, 300);
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 42);
    let (seq_flat, seq_hier) = models(d, false, Parallelism::Sequential);
    let expected_flat = seq_flat.train(&mut Matrix::new(&data, n, d), k).unwrap();
    let expected_hier = seq_hier.train(&mut Matrix::new(&data, n, d));
    let centroids = Matrix::new(&expected_flat.centroids, k, d);
    let expected_assign = seq_flat.assign(Matrix::new(&data, n, d), centroids);

    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    let (flat_a, hier_a) = models(d, false, Parallelism::Pool(Arc::clone(&pool)));
    let (flat_b, _) = models(d, false, Parallelism::Pool(Arc::clone(&pool)));

    std::thread::scope(|scope| {
        let h_flat = scope.spawn(|| flat_a.train(&mut Matrix::new(&data, n, d), k).unwrap());
        let h_hier = scope.spawn(|| hier_a.train(&mut Matrix::new(&data, n, d)));
        let h_assign = scope.spawn(|| flat_b.assign(Matrix::new(&data, n, d), centroids));

        let got_flat = h_flat.join().unwrap();
        let got_hier = h_hier.join().unwrap();
        let got_assign = h_assign.join().unwrap();

        assert_eq!(got_flat.centroids, expected_flat.centroids);
        assert_eq!(got_flat.assignments, expected_flat.assignments);
        assert_eq!(got_hier.centroids, expected_hier.centroids);
        assert_eq!(got_hier.cluster_sizes, expected_hier.cluster_sizes);
        assert_eq!(got_assign, expected_assign);
    });
}

/// A config is plain data to copy around, and a model is shared between
/// threads, whichever way it computes.
#[test]
fn configs_and_models_keep_their_traits() {
    fn config<T: Clone + std::fmt::Debug + Default + Send + Sync>() {}
    fn model<T: Send + Sync>() {}
    config::<AssignmentMode>();
    config::<Parallelism>();
    config::<SuperKMeansConfig>();
    config::<HierarchicalSuperKMeansConfig>();
    model::<SuperKMeans>();
    model::<HierarchicalSuperKMeans>();
}
