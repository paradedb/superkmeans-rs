//! Hierarchical SuperKMeans example.
//!
//! Splits into ceil(sqrt(K)) meso clusters, then re-clusters any group still
//! larger than `target_leaf_size`.

use std::env;
use std::process::ExitCode;

use superkmeans::{
    HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix, Parallelism, SuperKMeans,
    TicToc, make_blobs,
};

fn print_usage(program: &str) {
    println!(
        "Usage: {} [n] [d] [target_leaf_size]\n  \
         n: Number of vectors (default: 100000)\n  \
         d: Dimensionality (default: 128)\n  \
         target_leaf_size: Target leaf cluster size (default: 256)\n\n\
         Example:\n  {} 50000 64 128",
        program, program
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();

    let mut n: usize = 100_000;
    let mut d: usize = 128;
    let mut target_leaf_size: usize = 256;

    if args.len() > 1 {
        if args[1] == "-h" || args[1] == "--help" {
            print_usage(&args[0]);
            return ExitCode::SUCCESS;
        }
        n = args[1].parse().unwrap_or(n);
    }
    if args.len() > 2 {
        d = args[2].parse().unwrap_or(d);
    }
    if args.len() > 3 {
        target_leaf_size = args[3].parse().unwrap_or(target_leaf_size);
    }

    println!("Parameters: n={n}, d={d}, target_leaf_size={target_leaf_size}");
    println!("Generating {n} vectors with d={d}");
    let data = make_blobs(n, d, 100, true, 1.0, 10.0, 42);

    let mut cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size,
        ..Default::default()
    };
    // A model computes on the calling thread unless told otherwise. This one
    // gets a pool of its own, with a thread per available CPU.
    cfg.base.parallelism = Parallelism::available();
    cfg.base.verbose = env::var("SUPERKMEANS_VERBOSE").is_ok();
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);

    println!("Running HierarchicalSuperKMeans...");
    let mut timer = TicToc::new();
    timer.tic();
    let trained = kmeans.train(&mut Matrix::new(&data, n, d));
    timer.toc();
    println!("Index built in: {} ms", timer.milliseconds());
    let n_clusters = trained.n_clusters();
    println!("Clusters: {n_clusters}");

    let assignments = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&trained.centroids, n_clusters, d),
    );
    println!("Got {} assignments", assignments.len());

    let stats = SuperKMeans::cluster_balance_stats(&assignments, n, n_clusters);
    println!(
        "Cluster balance: mean={:.1} min={} max={} cv={:.3}",
        stats.mean, stats.min, stats.max, stats.cv
    );

    ExitCode::SUCCESS
}
