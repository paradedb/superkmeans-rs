//! Criterion benches for SuperKMeans / HierarchicalSuperKMeans on Cohere Embed-V3.
//!
//! Dataset: first 10M vectors of `Cohere/msmarco-v2.1-embed-english-v3` (d=1024).
//! Download with: `uv run --script scripts/setup_data.py`
//!
//! Run:
//!   cargo bench --bench cohere -- train
//!   cargo bench --bench cohere -- assign
//!   cargo bench --bench cohere

use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use superkmeans::{
    AssignmentMode, HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix, Parallelism,
    SuperKMeans, SuperKMeansConfig, rayon,
};

const N: usize = 10_000_000;
const D: usize = 1024;
const K: usize = 10_000;
/// Request at least K leaves for the hierarchical bench (`N / target_leaf_size`).
const HIER_TARGET_LEAF_SIZE: usize = N / K;

/// Models compute on the calling thread unless told otherwise. These benches
/// measure the parallel path on one shared pool of one thread per available CPU
/// so pool creation and teardown stay outside the timed loop.
fn shared_pool() -> Arc<rayon::ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .build()
            .expect("build benchmark thread pool"),
    )
}

fn flat(pool: &Arc<rayon::ThreadPool>) -> SuperKMeans {
    let cfg = SuperKMeansConfig {
        parallelism: Parallelism::Pool(Arc::clone(pool)),
        ..Default::default()
    };
    SuperKMeans::with_config(D, cfg)
}

/// [`flat`]'s hierarchical counterpart.
fn hierarchical(pool: &Arc<rayon::ThreadPool>) -> HierarchicalSuperKMeans {
    let mut cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: HIER_TARGET_LEAF_SIZE,
        ..Default::default()
    };
    cfg.base.parallelism = Parallelism::Pool(Arc::clone(pool));
    HierarchicalSuperKMeans::with_config(D, cfg)
}

fn data_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/data_cohere.bin")
}

fn load_cohere() -> &'static [f32] {
    static DATA: OnceLock<Vec<f32>> = OnceLock::new();
    DATA.get_or_init(|| {
        let path = data_path();
        let expected_bytes = N * D * size_of::<f32>();
        let meta = std::fs::metadata(&path).unwrap_or_else(|e| {
            panic!(
                "missing Cohere 10M dataset at {} ({e}). Run: uv run --script scripts/setup_data.py",
                path.display()
            );
        });
        assert_eq!(
            meta.len() as usize,
            expected_bytes,
            "unexpected size for {}: got {} bytes, want {} (n={N}, d={D})",
            path.display(),
            meta.len(),
            expected_bytes
        );

        let mut file = File::open(&path).expect("open cohere dataset");
        let mut floats = vec![0.0f32; N * D];
        // Raw little-endian f32 binary (same layout as scripts/setup_data.py).
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(floats.as_mut_ptr().cast::<u8>(), expected_bytes)
        };
        file.read_exact(bytes).expect("read cohere dataset");
        floats
    })
    .as_slice()
}

fn bench_train(c: &mut Criterion) {
    let data = load_cohere();
    let pool = shared_pool();

    let mut group = c.benchmark_group("train");
    // Criterion's minimum sample size is 10.
    group.sample_size(10);
    group.throughput(Throughput::Elements(N as u64));

    group.bench_function(
        BenchmarkId::new("SuperKMeans", format!("n{N}_k{K}_d{D}")),
        |b| {
            b.iter(|| {
                let kmeans = flat(&pool);
                let trained = kmeans
                    .train(&mut Matrix::new(black_box(data), N, D), K)
                    .unwrap();
                black_box(trained);
            });
        },
    );

    group.bench_function(
        BenchmarkId::new(
            "HierarchicalSuperKMeans",
            format!("n{N}_leaf{HIER_TARGET_LEAF_SIZE}_d{D}"),
        ),
        |b| {
            b.iter(|| {
                let kmeans = hierarchical(&pool);
                let trained = kmeans.train(&mut Matrix::new(black_box(data), N, D));
                black_box(trained);
            });
        },
    );

    group.finish();
}

fn bench_assign(c: &mut Criterion) {
    let data = load_cohere();
    let pool = shared_pool();

    // Train once outside the timed loop; assign is what we measure.
    let flat_centroids = {
        let kmeans = flat(&pool);
        kmeans
            .train(&mut Matrix::new(data, N, D), K)
            .unwrap()
            .centroids
    };
    let hier_trained = {
        let kmeans = hierarchical(&pool);
        kmeans.train(&mut Matrix::new(data, N, D))
    };

    let mut group = c.benchmark_group("assign");
    group.sample_size(10);
    group.throughput(Throughput::Elements(N as u64));

    group.bench_function(
        BenchmarkId::new("SuperKMeans", format!("n{N}_k{K}_d{D}")),
        |b| {
            let kmeans = flat(&pool);
            b.iter(|| {
                let assignments = kmeans.assign(
                    Matrix::new(black_box(data), N, D),
                    Matrix::new(black_box(&flat_centroids), K, D),
                );
                black_box(assignments);
            });
        },
    );

    for (label, mode) in [
        ("Exact", AssignmentMode::Exact),
        (
            "Approximate_10pct",
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.10,
            },
        ),
        (
            "Approximate_25pct",
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.25,
            },
        ),
        (
            "Approximate_50pct",
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.50,
            },
        ),
    ] {
        group.bench_function(
            BenchmarkId::new(
                format!("HierarchicalSuperKMeans/{label}"),
                format!("n{N}_leaf{HIER_TARGET_LEAF_SIZE}_d{D}"),
            ),
            |b| {
                let kmeans = hierarchical(&pool);
                b.iter(|| {
                    let assignments = kmeans.assign_with_mode(
                        Matrix::new(black_box(data), N, D),
                        black_box(&hier_trained),
                        mode,
                    );
                    black_box(assignments);
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_train, bench_assign);
criterion_main!(benches);
