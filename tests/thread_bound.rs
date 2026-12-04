//! A pool bounds the cores a model keeps busy: one pool thread, one core,
//! whether the model owns the pool or shares the caller's.
//!
//! The measure is process CPU time over wall time, so this file holds one
//! test: a second test running beside it would be counted too.
#![cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::process::cores_busy;
use superkmeans::{
    HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, IterDataset, Matrix, Parallelism,
    SuperKMeans, SuperKMeansConfig, Vectors, make_blobs,
};

#[test]
fn a_one_thread_pool_keeps_one_core_busy() {
    // d >= 128 and k > 256 put training on the pruning kernels as well.
    let (n, d, k) = (5_000usize, 128usize, 300usize);
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 42);
    let matrix = || Matrix::new(&data, n, d);
    let stream = || IterDataset::new(Matrix::new(&data, n, d).chunks(4_096));

    let models = |parallelism: Parallelism| {
        let flat = SuperKMeans::with_config(
            d,
            SuperKMeansConfig {
                parallelism: parallelism.clone(),
                iters: 3,
                early_termination: false,
                suppress_warnings: true,
                ..Default::default()
            },
        );
        let mut hier_cfg = HierarchicalSuperKMeansConfig {
            target_leaf_size: 50,
            ..Default::default()
        };
        hier_cfg.base.parallelism = parallelism;
        (flat, HierarchicalSuperKMeans::with_config(d, hier_cfg))
    };
    let shared = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap(),
    );

    for (mode, (flat, hier)) in [
        ("a pool per model", models(Parallelism::threads(1))),
        ("one shared pool", models(Parallelism::Pool(shared))),
    ] {
        let trained = flat.train(&mut matrix(), k).unwrap();
        let centroids = Matrix::new(&trained.centroids, k, d);
        let meso = hier.train_meso(&mut stream(), n).unwrap();
        let meso_blocks: Vec<Vec<f32>> = (0..meso.n_meso())
            .map(|m| {
                meso.meso_rows(m)
                    .iter()
                    .flat_map(|&r| data[r as usize * d..(r as usize + 1) * d].iter().copied())
                    .collect()
            })
            .collect();

        let methods: [(&str, &dyn Fn()); 11] = [
            ("SuperKMeans::train on a matrix", &|| {
                flat.train(&mut matrix(), k).unwrap();
            }),
            ("SuperKMeans::train on owned vectors", &|| {
                flat.train(&mut Vectors::new(data.clone(), d), k).unwrap();
            }),
            ("SuperKMeans::train on a scan", &|| {
                flat.train(&mut stream(), k).unwrap();
            }),
            ("SuperKMeans::assign", &|| {
                flat.assign(matrix(), centroids);
            }),
            ("SuperKMeans::assign_soar", &|| {
                flat.assign_soar(matrix(), centroids, 1.0);
            }),
            ("SuperKMeans::assign_training_points", &|| {
                flat.assign_training_points(matrix(), &trained);
            }),
            ("HierarchicalSuperKMeans::train", &|| {
                hier.train(&mut matrix());
            }),
            ("HierarchicalSuperKMeans::train_meso", &|| {
                hier.train_meso(&mut stream(), n).unwrap();
            }),
            ("HierarchicalSuperKMeans::assign", &|| {
                hier.assign(matrix(), centroids);
            }),
            ("train_meso_cluster from four threads", &|| {
                let next = AtomicUsize::new(0);
                std::thread::scope(|scope| {
                    for _ in 0..4 {
                        scope.spawn(|| {
                            while let Some(block) =
                                meso_blocks.get(next.fetch_add(1, Ordering::Relaxed))
                            {
                                hier.train_meso_cluster(&mut Matrix::new(
                                    block,
                                    block.len() / d,
                                    d,
                                ));
                            }
                        });
                    }
                });
            }),
            ("flat + hier concurrently from two threads", &|| {
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        flat.train(&mut matrix(), k).unwrap();
                    });
                    scope.spawn(|| {
                        hier.train(&mut matrix());
                    });
                });
            }),
        ];

        for (method, work) in methods {
            let busy = cores_busy(work);
            // One pool thread caps this at 1 (except "a pool per model" for the
            // two-model case, where each model has its own 1-thread pool so two
            // cores are allowed).
            let cap = if mode == "a pool per model"
                && method == "flat + hier concurrently from two threads"
            {
                2.5
            } else {
                1.5
            };
            assert!(busy < cap, "{method} kept {busy:.2} cores busy with {mode}");
        }
    }
}
