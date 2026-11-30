//! Rust port of `SuperKMeans/examples/simple_clustering.cpp`.

use std::env;
use std::process::ExitCode;
use std::sync::Arc;

use superkmeans::{Matrix, Parallelism, SuperKMeans, SuperKMeansConfig, TicToc, make_blobs, rayon};

fn print_usage(program: &str) {
    println!(
        "Usage: {} [n] [d] [k]\n  n: Number of vectors (default: 1000000)\n  d: Dimensionality (default: 768)\n  k: Number of clusters (default: 1000)\n\nExample:\n  {} 500000 512 100",
        program, program
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();

    let mut n: usize = 1_000_000;
    let mut d: usize = 768;
    let mut k: usize = 1_000;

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
        k = args[3].parse().unwrap_or(k);
    }

    println!("Parameters: n={}, d={}, k={}", n, d, k);
    // A model computes on the calling thread unless it is given a pool. This
    // one is built here, with a thread per CPU, and shared: `make_blobs` runs
    // on it from inside `install`, and the model through its config.
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().build().unwrap());

    println!("Generating {} vectors with d={}", n, d);
    let data = pool.install(|| make_blobs(n, d, 100, true, 1.0, 10.0, 42));

    let cfg = SuperKMeansConfig {
        parallelism: Parallelism::Pool(pool),
        verbose: env::var("SUPERKMEANS_VERBOSE").is_ok(),
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);

    println!("Running SuperKMeans with {} clusters...", k);
    let mut timer = TicToc::new();
    timer.tic();
    let trained = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();
    timer.toc();
    let construction_time_ms = timer.milliseconds();
    println!("Index built in: {} ms", construction_time_ms);

    timer.reset();
    timer.tic();
    let assignments = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&trained.centroids, k, d),
    );
    timer.toc();
    let assignment_time_ms = timer.milliseconds();
    println!("Assignment time: {} ms", assignment_time_ms);

    // Reference the count to avoid unused-variable warnings.
    println!("Got {} assignments", assignments.len());

    ExitCode::SUCCESS
}
