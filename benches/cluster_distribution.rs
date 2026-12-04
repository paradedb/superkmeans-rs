//! Cluster distribution benchmark on the Cohere Embed-V3 10M dataset.
//!
//! 1. **Full-Dataset Baseline (`sample = 100%`, zero sampling noise):**
//!    Single baseline run at `1.0` sampling ratio (`n_sample = n`,
//!    `leaf_size = full_leaf_size`) to evaluate the split algorithm's
//!    intrinsic cluster size distribution without sampling variance.
//! 2. **Training Sample Sweep:**
//!    Sweeps `train_fraction` from `5%` to `100%` for a fixed `full_leaf_size`.
//! 3. **Iteration Count Sweep:**
//!    Sweeps iteration counts for both flat `SuperKMeans` and
//!    `HierarchicalSuperKMeans` (`iters_meso`, `iters_fine`) at `sample = 100%`
//!    to measure training time vs. cluster balance and MSE distortion.
//!
//! Usage:
//!   cargo bench --bench cluster_distribution -- [baseline|sample|iters|all] [n] [full_leaf_size]

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

use rayon::prelude::*;
use superkmeans::distance::l2_squared;
use superkmeans::{
    ClusterBalanceStats, HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix,
    Parallelism, SuperKMeans, SuperKMeansConfig, TicToc, Vectors,
};

const COHERE_N: usize = 10_000_000;
const COHERE_D: usize = 1024;
const DEFAULT_FULL_LEAF_SIZE: usize = 200;

fn load_cohere(rows: usize) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/data_cohere.bin");
    let expected_bytes = COHERE_N * COHERE_D * size_of::<f32>();
    let meta = std::fs::metadata(&path).unwrap_or_else(|e| {
        panic!(
            "missing Cohere 10M dataset at {} ({e}). Run: uv run --script scripts/setup_data.py",
            path.display()
        );
    });
    assert_eq!(
        meta.len() as usize,
        expected_bytes,
        "unexpected size for {}: got {} bytes, want {}",
        path.display(),
        meta.len(),
        expected_bytes
    );
    assert!(rows <= COHERE_N, "dataset has only {COHERE_N} rows");

    let mut file = File::open(&path).expect("open cohere dataset");
    let mut floats = vec![0.0f32; rows * COHERE_D];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            floats.as_mut_ptr().cast::<u8>(),
            rows * COHERE_D * size_of::<f32>(),
        )
    };
    file.read_exact(bytes).expect("read cohere dataset");
    floats
}

fn strided_sample(base: &[f32], n: usize, d: usize, n_sample: usize) -> Vec<f32> {
    let n_sample = n_sample.clamp(1, n);
    let stride = (n / n_sample).max(1);
    let mut out = Vec::with_capacity(n_sample * d);
    for i in (0..n).step_by(stride).take(n_sample) {
        out.extend_from_slice(&base[i * d..(i + 1) * d]);
    }
    out
}

struct DistributionSummary {
    balance: ClusterBalanceStats,
    empty: usize,
    p01: usize,
    p10: usize,
    p25: usize,
    p50: usize,
    p75: usize,
    p90: usize,
    p99: usize,
}

fn summarize(sizes: &[u32]) -> DistributionSummary {
    let n_clusters = sizes.len();
    let total: usize = sizes.iter().map(|&s| s as usize).sum();
    let mean = total as f32 / n_clusters.max(1) as f32;

    let mut sorted: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
    sorted.sort_unstable();

    let empty = sorted.iter().filter(|&&s| s == 0).count();
    let mut log_sum = 0.0_f32;
    let mut non_zero = 0usize;
    let mut sq_sum = 0.0_f64;
    for &s in &sorted {
        if s > 0 {
            log_sum += (s as f32).ln();
            non_zero += 1;
        }
        sq_sum += (s as f64) * (s as f64);
    }
    let geometric_mean = if non_zero > 0 {
        (log_sum / non_zero as f32).exp()
    } else {
        0.0
    };
    let stdev = ((sq_sum / n_clusters.max(1) as f64) - (mean as f64) * (mean as f64))
        .max(0.0)
        .sqrt() as f32;
    let cv = if mean != 0.0 { stdev / mean } else { 0.0 };

    let pct = |q: f64| -> usize {
        if sorted.is_empty() {
            return 0;
        }
        let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[idx]
    };

    DistributionSummary {
        balance: ClusterBalanceStats {
            mean,
            geometric_mean,
            stdev,
            cv,
            min: *sorted.first().unwrap_or(&0),
            max: *sorted.last().unwrap_or(&0),
        },
        empty,
        p01: pct(0.01),
        p10: pct(0.10),
        p25: pct(0.25),
        p50: pct(0.50),
        p75: pct(0.75),
        p90: pct(0.90),
        p99: pct(0.99),
    }
}

fn summarize_assignments(assignments: &[u32], n_clusters: usize) -> DistributionSummary {
    let mut sizes = vec![0u32; n_clusters];
    for &c in assignments {
        sizes[c as usize] += 1;
    }
    summarize(&sizes)
}

fn bench_full_sample_baseline(base: &[f32], n: usize, full_leaf_size: usize) {
    let target_k = n.div_ceil(full_leaf_size);
    println!(
        "\n=== 1. Full-Sample Baseline (sample = 100%, n = {n}, leaf_size = {full_leaf_size}, target_k = {target_k}) ==="
    );
    println!(
        "{:<14} {:>9} {:>8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>8}",
        "stage",
        "leaf_size",
        "tgt_k",
        "act_k",
        "mean",
        "min",
        "p01",
        "p10",
        "p25",
        "p50",
        "p75",
        "p90",
        "p99",
        "max",
        "p90/p10",
        "cv",
        "empty",
        "train_ms"
    );
    println!("{}", "-".repeat(160));

    let print_baseline_row = |stage: &str, act_k: usize, s: &DistributionSummary, train_ms: f64| {
        let p90_p10 = if s.p10 > 0 {
            format!("{:.2}x", s.p90 as f64 / s.p10 as f64)
        } else {
            "inf".to_string()
        };
        println!(
            "{:<14} {:>9} {:>8} {:>8} {:>8.1} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6.3} {:>6} {:>8.1}",
            stage,
            full_leaf_size,
            target_k,
            act_k,
            s.balance.mean,
            s.balance.min,
            s.p01,
            s.p10,
            s.p25,
            s.p50,
            s.p75,
            s.p90,
            s.p99,
            s.balance.max,
            p90_p10,
            s.balance.cv,
            s.empty,
            train_ms,
        );
    };

    // 1. Flat SuperKMeans with use_aggressive_split = true
    {
        let mut timer = TicToc::new();
        let cfg = SuperKMeansConfig {
            angular: true,
            parallelism: Parallelism::available(),
            suppress_warnings: true,
            use_aggressive_split: true,
            ..Default::default()
        };
        let skm = SuperKMeans::with_config(COHERE_D, cfg);
        timer.tic();
        let trained = skm
            .train(
                &mut Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
                target_k,
            )
            .unwrap();
        timer.toc();
        let train_ms = timer.milliseconds();

        let train_summary = summarize(&trained.cluster_sizes);
        let assignments = skm.assign(
            Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
            Matrix::new(&trained.centroids, target_k, COHERE_D),
        );
        let assign_summary = summarize_assignments(&assignments, target_k);

        print_baseline_row("flat-train", target_k, &train_summary, train_ms);
        print_baseline_row("flat-assigned", target_k, &assign_summary, train_ms);
        let empty_revived: usize = trained
            .iteration_stats
            .iter()
            .map(|s| s.empty_revived)
            .sum();
        let small_revived: usize = trained
            .iteration_stats
            .iter()
            .map(|s| s.small_revived)
            .sum();
        let last_split = trained.iteration_stats.last().map_or(0, |s| s.revived());
        let last_mse = trained.iteration_stats.last().map_or(0.0, |s| s.mse);
        let per_iter: Vec<String> = trained
            .iteration_stats
            .iter()
            .map(|s| format!("i{}:{}+{}", s.iteration, s.empty_revived, s.small_revived))
            .collect();
        println!(
            "  [flat revival] total_revived={} (empty={}, small<0.25x={}), final_iter_splits={}, final_loop_mse={:.4} | per_iter(empty+small): {}",
            empty_revived + small_revived,
            empty_revived,
            small_revived,
            last_split,
            last_mse,
            per_iter.join(" ")
        );
        println!("{}", "-".repeat(160));
    }

    // 2. HierarchicalSuperKMeans
    {
        let mut timer = TicToc::new();
        let mut cfg = HierarchicalSuperKMeansConfig {
            target_leaf_size: full_leaf_size,
            ..Default::default()
        };
        cfg.base.angular = true;
        cfg.base.parallelism = Parallelism::available();
        cfg.base.suppress_warnings = true;
        let hskm = HierarchicalSuperKMeans::with_config(COHERE_D, cfg);
        timer.tic();
        let trained = hskm.train(&mut Matrix::new(&base[..n * COHERE_D], n, COHERE_D));
        timer.toc();
        let train_ms = timer.milliseconds();

        let actual_k = trained.n_clusters();
        let tree_summary = summarize(&trained.cluster_sizes);
        let assignments = hskm.assign(
            Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
            Matrix::new(&trained.centroids, actual_k, COHERE_D),
        );
        let assign_summary = summarize_assignments(&assignments, actual_k);

        print_baseline_row("hier-train", actual_k, &tree_summary, train_ms);
        print_baseline_row("hier-assigned", actual_k, &assign_summary, train_ms);
        let hs = &trained.iteration_stats;
        let empty_revived: usize = hs.local_runs.iter().map(|s| s.empty_revived).sum();
        let small_revived: usize = hs.local_runs.iter().map(|s| s.small_revived).sum();
        println!(
            "  [hier splits]  meso_clusters={}, first_fine_requested={} (stayed_leaf={}, resplit_oversized={}), resplit_nodes={} -> resplit_children={}, bisected_collapsed={}",
            hs.meso_clusters,
            hs.first_fine_clusters_requested,
            hs.first_fine_leaves,
            hs.first_fine_clusters_requested
                .saturating_sub(hs.first_fine_leaves),
            hs.resplit_nodes,
            hs.resplit_children,
            hs.bisected_nodes,
        );
        println!(
            "  [hier revival] local_kmeans_iters={}, total_revived={} (empty={}, small<0.25x={})",
            hs.local_runs.len(),
            empty_revived + small_revived,
            empty_revived,
            small_revived,
        );
        println!("{}", "-".repeat(160));
    }
}

fn bench_sample_sweep(base: &[f32], n: usize, full_leaf_size: usize) {
    let expected_k = n.div_ceil(full_leaf_size);
    println!(
        "\n=== 2. Training Sample Sweep (n = {n}, full_leaf_size = {full_leaf_size}, expected_k = {expected_k}) ==="
    );
    println!(
        "{:<10} {:>8} {:>9} {:>10} {:>8} {:>8} {:>9} {:>8} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>8}",
        "stage",
        "sample%",
        "n_sample",
        "leaf_size",
        "exp_k",
        "act_k",
        "exp_size",
        "mean",
        "min",
        "p10",
        "p50",
        "p90",
        "max",
        "p90/p10",
        "cv",
        "empty",
        "train_ms"
    );
    println!("{}", "-".repeat(144));

    for train_fraction in [0.05_f64, 0.10, 0.25, 0.32, 0.50, 1.00] {
        let sample_leaf_size = ((full_leaf_size as f64) * train_fraction).round().max(1.0) as usize;
        let n_sample = (expected_k * sample_leaf_size).min(n);
        let actual_fraction = n_sample as f64 / n as f64;
        let sample = strided_sample(base, n, COHERE_D, n_sample);

        let mut timer = TicToc::new();
        let mut cfg = HierarchicalSuperKMeansConfig {
            target_leaf_size: sample_leaf_size,
            ..Default::default()
        };
        cfg.base.angular = true;
        cfg.base.parallelism = Parallelism::available();
        cfg.base.suppress_warnings = true;
        let hskm = HierarchicalSuperKMeans::with_config(COHERE_D, cfg);
        timer.tic();
        let mut sample = Vectors::new(sample, COHERE_D);
        let trained = hskm.train(&mut sample);
        timer.toc();

        let actual_k = trained.n_clusters();
        let train_summary = summarize(&trained.cluster_sizes);
        let assignments = hskm.assign(
            Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
            Matrix::new(&trained.centroids, actual_k, COHERE_D),
        );
        let assign_summary = summarize_assignments(&assignments, actual_k);

        for (stage, exp_size, s) in [
            ("train", sample_leaf_size as f64, &train_summary),
            ("assigned", full_leaf_size as f64, &assign_summary),
        ] {
            let p90_p10 = if s.p10 > 0 {
                format!("{:.2}x", s.p90 as f64 / s.p10 as f64)
            } else {
                "inf".to_string()
            };
            println!(
                "{:<10} {:>7.1}% {:>9} {:>10} {:>8} {:>8} {:>9.1} {:>8.1} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6.3} {:>6} {:>8.1}",
                stage,
                actual_fraction * 100.0,
                n_sample,
                sample_leaf_size,
                expected_k,
                actual_k,
                exp_size,
                s.balance.mean,
                s.balance.min,
                s.p10,
                s.p50,
                s.p90,
                s.balance.max,
                p90_p10,
                s.balance.cv,
                s.empty,
                timer.milliseconds(),
            );
        }
        println!("{}", "-".repeat(144));
    }
}

fn mean_squared_error(
    base: &[f32],
    n: usize,
    d: usize,
    centroids: &[f32],
    assignments: &[u32],
) -> f64 {
    let total: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            let c = assignments[i] as usize;
            let row = &base[i * d..(i + 1) * d];
            let centroid = &centroids[c * d..(c + 1) * d];
            l2_squared(row, centroid) as f64
        })
        .sum();
    total / n as f64
}

fn bench_iterations_sweep(base: &[f32], n: usize, full_leaf_size: usize) {
    let target_k = n.div_ceil(full_leaf_size);
    println!(
        "\n=== 3. Iteration Count Sweep (sample = 100%, n = {n}, target_leaf_size = {full_leaf_size}, target_k = {target_k}) ==="
    );
    println!(
        "{:<14} {:>9} {:>8} {:>8} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>8} {:>8} {:>8}",
        "stage",
        "iters",
        "act_k",
        "mean",
        "min",
        "p01",
        "p10",
        "p50",
        "p90",
        "p99",
        "max",
        "p90/p10",
        "cv",
        "mse",
        "revived",
        "train_ms"
    );
    println!("{}", "-".repeat(156));

    let print_iter_row = |stage: &str,
                          iters_label: &str,
                          act_k: usize,
                          s: &DistributionSummary,
                          mse: f64,
                          revived: usize,
                          train_ms: f64| {
        let p90_p10 = if s.p10 > 0 {
            format!("{:.2}x", s.p90 as f64 / s.p10 as f64)
        } else {
            "inf".to_string()
        };
        let mse_str = if mse > 0.0 {
            format!("{mse:.4}")
        } else {
            "   -  ".to_string()
        };
        println!(
            "{:<14} {:>9} {:>8} {:>8.1} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6.3} {:>8} {:>8} {:>8.1}",
            stage,
            iters_label,
            act_k,
            s.balance.mean,
            s.balance.min,
            s.p01,
            s.p10,
            s.p50,
            s.p90,
            s.p99,
            s.balance.max,
            p90_p10,
            s.balance.cv,
            mse_str,
            revived,
            train_ms,
        );
    };

    // 1. HierarchicalSuperKMeans across (iters_meso, iters_fine)
    for (iters_meso, iters_fine) in [(1u32, 2u32), (2, 3), (3, 5), (4, 8), (5, 12), (8, 16)] {
        let mut timer = TicToc::new();
        let mut cfg = HierarchicalSuperKMeansConfig {
            target_leaf_size: full_leaf_size,
            iters_meso,
            iters_fine,
            ..Default::default()
        };
        cfg.base.angular = true;
        cfg.base.parallelism = Parallelism::available();
        cfg.base.early_termination = false;
        cfg.base.suppress_warnings = true;

        let hskm = HierarchicalSuperKMeans::with_config(COHERE_D, cfg);
        timer.tic();
        let trained = hskm.train(&mut Matrix::new(&base[..n * COHERE_D], n, COHERE_D));
        timer.toc();
        let train_ms = timer.milliseconds();

        let actual_k = trained.n_clusters();
        let train_summary = summarize(&trained.cluster_sizes);
        let assignments = hskm.assign(
            Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
            Matrix::new(&trained.centroids, actual_k, COHERE_D),
        );
        let assign_summary = summarize_assignments(&assignments, actual_k);
        let mse = mean_squared_error(
            &base[..n * COHERE_D],
            n,
            COHERE_D,
            &trained.centroids,
            &assignments,
        );
        let revived: usize = trained
            .iteration_stats
            .local_runs
            .iter()
            .map(|s| s.revived())
            .sum();
        let label = format!("{iters_meso}/{iters_fine}");

        print_iter_row(
            "hier-train",
            &label,
            actual_k,
            &train_summary,
            0.0,
            revived,
            train_ms,
        );
        print_iter_row(
            "hier-assigned",
            &label,
            actual_k,
            &assign_summary,
            mse,
            revived,
            train_ms,
        );
        println!("{}", "-".repeat(156));
    }

    // 2. Flat SuperKMeans across iters
    for iters in [3u32, 5, 10, 15, 25] {
        let mut timer = TicToc::new();
        let cfg = SuperKMeansConfig {
            iters,
            angular: true,
            parallelism: Parallelism::available(),
            early_termination: false,
            suppress_warnings: true,
            use_aggressive_split: true,
            ..Default::default()
        };
        let skm = SuperKMeans::with_config(COHERE_D, cfg);
        timer.tic();
        let trained = skm
            .train(
                &mut Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
                target_k,
            )
            .unwrap();
        timer.toc();
        let train_ms = timer.milliseconds();

        let train_summary = summarize(&trained.cluster_sizes);
        let assignments = skm.assign(
            Matrix::new(&base[..n * COHERE_D], n, COHERE_D),
            Matrix::new(&trained.centroids, target_k, COHERE_D),
        );
        let assign_summary = summarize_assignments(&assignments, target_k);
        let train_mse = trained.iteration_stats.last().map_or(0.0, |s| s.mse);
        let assign_mse = mean_squared_error(
            &base[..n * COHERE_D],
            n,
            COHERE_D,
            &trained.centroids,
            &assignments,
        );
        let revived: usize = trained.iteration_stats.iter().map(|s| s.revived()).sum();
        let label = iters.to_string();

        print_iter_row(
            "flat-train",
            &label,
            target_k,
            &train_summary,
            train_mse,
            revived,
            train_ms,
        );
        print_iter_row(
            "flat-assigned",
            &label,
            target_k,
            &assign_summary,
            assign_mse,
            revived,
            train_ms,
        );
        println!("{}", "-".repeat(156));
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).filter(|arg| arg != "--bench").collect();
    let mode = args.first().map(String::as_str).unwrap_or("baseline");
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(COHERE_N);
    let full_leaf_size: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_FULL_LEAF_SIZE);

    println!("Loading Cohere 10M dataset (first {n} rows, d={COHERE_D})...");
    let base = load_cohere(n);

    match mode {
        "baseline" => bench_full_sample_baseline(&base, n, full_leaf_size),
        "sample" => bench_sample_sweep(&base, n, full_leaf_size),
        "iters" => bench_iterations_sweep(&base, n, full_leaf_size),
        "all" => {
            bench_full_sample_baseline(&base, n, full_leaf_size);
            bench_sample_sweep(&base, n, full_leaf_size);
            bench_iterations_sweep(&base, n, full_leaf_size);
        }
        other => {
            panic!("unknown mode '{other}'; expected 'baseline', 'sample', 'iters', or 'all'")
        }
    }
}
