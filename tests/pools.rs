//! A model given a pool computes on that pool and nowhere else, whether it
//! built the pool from a thread count or shares the caller's.
//!
//! The measures are process-wide, so this file holds one test.
#![cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]

mod common;

use std::sync::Arc;

use common::every_model_operation;
use common::process::{os_threads, pool_cpu_secs, process_cpu_secs, thread_cpu_secs};
use superkmeans::{
    HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Parallelism, SuperKMeans,
    SuperKMeansConfig, make_blobs,
};

/// Share of the CPU time the callers may spend on their own: scanning,
/// copying rows into work batches and waiting for the pool. Work that ran
/// on the calling thread instead of the pool would take nearly all of it.
const SLACK: f64 = 0.25;

fn models(d: usize, parallelism: Parallelism) -> (SuperKMeans, HierarchicalSuperKMeans) {
    let flat = SuperKMeans::with_config(
        d,
        SuperKMeansConfig {
            parallelism: parallelism.clone(),
            ..Default::default()
        },
    );
    let mut hier_cfg = HierarchicalSuperKMeansConfig::default();
    hier_cfg.base.parallelism = parallelism;
    (flat, HierarchicalSuperKMeans::with_config(d, hier_cfg))
}

/// CPU seconds each thread of `pool` used since `before` was taken.
fn pool_cpu_since(pool: &rayon::ThreadPool, before: &[f64]) -> Vec<f64> {
    pool_cpu_secs(pool)
        .iter()
        .zip(before)
        .map(|(after, before)| after - before)
        .collect()
}

#[test]
fn models_with_a_pool_compute_on_it() {
    // d >= 128 and k > 256 put training on the pruning kernels as well.
    let (n, d, k) = (4_000usize, 128usize, 300usize);
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 42);

    // A caller's pool, shared by two models.
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
    );
    let threads_with_the_pool = os_threads();
    let (flat, hier) = models(d, Parallelism::Pool(Arc::clone(&pool)));
    assert_eq!(
        os_threads(),
        threads_with_the_pool,
        "a model on the caller's pool started threads of its own"
    );

    let (before, cpu_everywhere) = (pool_cpu_secs(&pool), process_cpu_secs());
    every_model_operation(&flat, &hier, &data, n, k);
    let on_the_pool = pool_cpu_since(&pool, &before);
    let everywhere = process_cpu_secs() - cpu_everywhere;
    let pool_total: f64 = on_the_pool.iter().sum();
    assert!(
        pool_total >= (1.0 - SLACK) * everywhere,
        "the shared pool did {pool_total:.2}s of the process's {everywhere:.2}s of work"
    );
    let busy_workers = on_the_pool
        .iter()
        .filter(|&&spent| spent >= 0.1 * pool_total)
        .count();
    assert!(
        busy_workers >= 2,
        "the work did not spread over the pool: its workers spent {on_the_pool:.2?}s"
    );
    assert_eq!(os_threads(), threads_with_the_pool);

    // A thread count: each model builds a pool of that many threads.
    let (owned_flat, owned_hier) = models(d, Parallelism::threads(3));
    assert_eq!(
        os_threads(),
        threads_with_the_pool + 2 * 3,
        "two models with three threads each"
    );

    let before = pool_cpu_secs(&pool);
    let (cpu_here, cpu_everywhere) = (thread_cpu_secs(), process_cpu_secs());
    every_model_operation(&owned_flat, &owned_hier, &data, n, k);
    let here = thread_cpu_secs() - cpu_here;
    let everywhere = process_cpu_secs() - cpu_everywhere;
    let on_the_shared_pool: f64 = pool_cpu_since(&pool, &before).iter().sum();
    // What ran on neither the caller nor the other pool ran on the models'
    // own threads: there are no others, and the global pool is checked below.
    assert!(
        here + on_the_shared_pool <= SLACK * everywhere,
        "of {everywhere:.2}s of work, the caller did {here:.2}s and a pool the models \
         were not given did {on_the_shared_pool:.2}s"
    );
    assert_eq!(
        os_threads(),
        threads_with_the_pool + 2 * 3,
        "a model started threads while it ran"
    );

    // Rayon refuses to build its global pool twice, so nothing above used it.
    assert!(
        rayon::ThreadPoolBuilder::new().build_global().is_ok(),
        "a model with a pool of its own started Rayon's global pool"
    );
}
