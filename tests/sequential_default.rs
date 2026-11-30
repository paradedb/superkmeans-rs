//! A default model computes on the thread that calls it. It starts no
//! threads and never enters a Rayon pool, the global one included.
//!
//! The measures are process-wide, so this file holds one test.
#![cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]

mod common;

use common::every_model_operation;
use common::process::{os_threads, pool_cpu_secs, process_cpu_secs, thread_cpu_secs};
use superkmeans::{
    HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix, SoarAssigner, SuperKMeans,
    SuperKMeansConfig, assign, assign_soar, assign_soar_replicas, make_blobs,
};

/// Share of the CPU time a stretch of work may spend off the thread that is
/// supposed to do all of it: the test harness and the clocks' own rounding.
/// One helper thread would take roughly half.
const SLACK: f64 = 0.15;

#[test]
fn default_models_compute_on_the_calling_thread() {
    // d >= 128 and k > 256 put training on the pruning kernels as well.
    let (n, d, k) = (4_000usize, 128usize, 300usize);
    let threads_at_start = os_threads();
    let (cpu_here, cpu_everywhere) = (thread_cpu_secs(), process_cpu_secs());

    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 42);
    assert_eq!(
        os_threads(),
        threads_at_start,
        "make_blobs started a thread"
    );
    let flat = SuperKMeans::new(d);
    let hier = HierarchicalSuperKMeans::new(d);
    let _from_default_configs = (
        SuperKMeans::with_config(d, SuperKMeansConfig::default()),
        HierarchicalSuperKMeans::with_config(d, HierarchicalSuperKMeansConfig::default()),
    );
    assert_eq!(
        os_threads(),
        threads_at_start,
        "building a default model started a thread"
    );

    let outputs = every_model_operation(&flat, &hier, &data, n, k);

    // The model-less functions, called from a thread outside any pool.
    let centroids = Matrix::new(&data[..k * d], k, d);
    let vectors = Matrix::new(&data, n, d);
    assign(vectors, centroids);
    assign_soar(vectors, centroids, 1.0);
    assign_soar_replicas(vectors, centroids, 1.0, 3);
    SoarAssigner::with_candidates(centroids, 1.0, 3, 32).assign(vectors);

    let here = thread_cpu_secs() - cpu_here;
    let everywhere = process_cpu_secs() - cpu_everywhere;
    assert!(
        here >= (1.0 - SLACK) * everywhere,
        "the calling thread did {here:.2}s of the process's {everywhere:.2}s of work"
    );
    assert_eq!(
        os_threads(),
        threads_at_start,
        "a default model started a thread while it ran"
    );

    // A default model stays on its caller even where it could fan out: on a
    // worker of somebody else's pool, the other workers get none of its work.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let before = pool_cpu_secs(&pool);
    let (caller, in_pool) = pool.install(|| {
        let caller = rayon::current_thread_index().unwrap();
        (caller, every_model_operation(&flat, &hier, &data, n, k))
    });
    let spent: Vec<f64> = pool_cpu_secs(&pool)
        .iter()
        .zip(&before)
        .map(|(after, before)| after - before)
        .collect();
    let total: f64 = spent.iter().sum();
    assert!(
        spent[caller] >= (1.0 - SLACK) * total,
        "worker {caller} called the models, but the pool's workers spent {spent:.2?}s"
    );
    assert!(
        in_pool == outputs,
        "a default model computed something else on a pool's thread"
    );

    // Rayon builds its global pool the first time anything uses it, and
    // refuses to build it twice. It can still be built, so nothing above
    // used it.
    assert!(
        rayon::ThreadPoolBuilder::new().build_global().is_ok(),
        "default models or model-less functions started Rayon's global pool"
    );
}
