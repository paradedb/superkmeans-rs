//! Ported from SuperKMeans/tests/test_assign.cpp.
//!
//! `#[ignore]`-tagged tests are heavyweight; run with
//! `cargo test --release -- --ignored`.

use std::collections::HashSet;

use superkmeans::batch::{find_nearest_neighbor, find_soar_assignments};
use superkmeans::{
    AssignmentMode, Exec, HierarchicalAssigner, HierarchicalSuperKMeans,
    HierarchicalSuperKMeansConfig, Matrix, SoarAssigner, SuperKMeans, SuperKMeansConfig, assign,
    assign_soar, assign_soar_replicas, generate_random_vectors, make_blobs, squared_norms,
};

/// Run `work` on the calling thread, or inside a Rayon pool of that many
/// threads. The model-less functions follow whichever they are called from.
fn on_threads<R: Send>(threads: Option<usize>, work: impl FnOnce() -> R + Send) -> R {
    match threads {
        None => work(),
        Some(threads) => rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(work),
    }
}

fn find_nearest_centroid_brute_force(
    point: &[f32],
    centroids: &[f32],
    n_clusters: usize,
    d: usize,
) -> u32 {
    let mut best_idx = 0_u32;
    let mut best_dist = f32::MAX;
    for c in 0..n_clusters {
        let row = &centroids[c * d..(c + 1) * d];
        let mut s = 0.0_f32;
        for k in 0..d {
            let diff = point[k] - row[k];
            s += diff * diff;
        }
        if s < best_dist {
            best_dist = s;
            best_idx = c as u32;
        }
    }
    best_idx
}

fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

#[test]
fn each_point_assigned_to_nearest_centroid() {
    let n = 10_000;
    let d = 64;
    let n_clusters = 100;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42);

    let cfg = SuperKMeansConfig {
        iters: 10,
        verbose: false,
        seed: 42,
        unrotate_centroids: true,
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
    assert_eq!(centroids.len(), n_clusters * d);

    let mut incorrect = 0;
    for i in 0..n {
        let point = &data[i * d..(i + 1) * d];
        let assigned = assignments[i] as usize;
        let nearest = find_nearest_centroid_brute_force(point, &centroids, n_clusters, d) as usize;
        if assigned != nearest {
            let a_dist = l2_sq(point, &centroids[assigned * d..(assigned + 1) * d]);
            let n_dist = l2_sq(point, &centroids[nearest * d..(nearest + 1) * d]);
            // Ties or near-ties don't count.
            if (a_dist - n_dist).abs() > 1e-4 * n_dist {
                incorrect += 1;
            }
        }
    }
    assert_eq!(
        incorrect, 0,
        "{incorrect} points not assigned to their nearest centroid"
    );
}

#[test]
#[ignore = "slow: d=512 Householder QR is expensive — run with --release --ignored"]
fn each_point_assigned_to_nearest_centroid_high_dim() {
    let n = 5_000;
    let d = 512;
    let n_clusters = 50;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 123);

    let cfg = SuperKMeansConfig {
        iters: 10,
        verbose: false,
        seed: 123,
        unrotate_centroids: true,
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

    let mut incorrect = 0;
    for i in 0..n {
        let point = &data[i * d..(i + 1) * d];
        let assigned = assignments[i] as usize;
        let nearest = find_nearest_centroid_brute_force(point, &centroids, n_clusters, d) as usize;
        if assigned != nearest {
            let a_dist = l2_sq(point, &centroids[assigned * d..(assigned + 1) * d]);
            let n_dist = l2_sq(point, &centroids[nearest * d..(nearest + 1) * d]);
            if (a_dist - n_dist).abs() > 1e-4 * n_dist {
                incorrect += 1;
            }
        }
    }
    assert_eq!(
        incorrect, 0,
        "{incorrect} points not assigned to their nearest centroid (high-dim)"
    );
}

#[test]
fn use_train_state_matches_brute_force() {
    // k > N_CLUSTERS_THRESHOLD_FOR_PRUNING (256) so the pruning path is exercised.
    let n = 5_000;
    let d = 128;
    let n_clusters = 300;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42);

    let cfg = SuperKMeansConfig {
        iters: 5,
        verbose: false,
        seed: 42,
        unrotate_centroids: true,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let trained = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap();

    let fast = kmeans.assign_training_points(Matrix::new(&data, n, d), &trained);
    let brute = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&trained.centroids, n_clusters, d),
    );
    assert_eq!(fast.len(), n);
    assert_eq!(brute.len(), n);

    let matches = fast.iter().zip(&brute).filter(|(a, b)| a == b).count();
    let pct = 100.0 * matches as f64 / n as f64;
    assert!(
        pct >= 98.0,
        "use_train_state should match brute force >=98%; got {pct:.2}% ({matches}/{n})"
    );
}

/// Sampling is the caller's job, so training on a subset is just training on a
/// smaller slice. The pruned assign path has to hold up there too.
#[test]
fn use_train_state_matches_brute_force_on_a_caller_side_sample() {
    let n = 5_000;
    let d = 128;
    let n_clusters = 300;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42);

    let cfg = SuperKMeansConfig {
        iters: 5,
        verbose: false,
        seed: 42,
        unrotate_centroids: true,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);

    let sampled = n / 2;
    let sample = &data[..sampled * d];
    let trained = kmeans
        .train(&mut Matrix::new(sample, sampled, d), n_clusters)
        .unwrap();

    let fast = kmeans.assign_training_points(Matrix::new(sample, sampled, d), &trained);
    let brute = kmeans.assign(
        Matrix::new(sample, sampled, d),
        Matrix::new(&trained.centroids, n_clusters, d),
    );
    assert_eq!(fast.len(), sampled);
    assert_eq!(brute.len(), sampled);

    let matches = fast.iter().zip(&brute).filter(|(a, b)| a == b).count();
    let pct = 100.0 * matches as f64 / sampled as f64;
    assert!(
        pct >= 98.0,
        "use_train_state should match brute force >=98%; got {pct:.2}% ({matches}/{sampled})"
    );
}

#[test]
#[ignore = "heavy: original C++ scale (n=50k, k=500). Run with --release --ignored."]
fn use_train_state_matches_brute_force_full() {
    let n = 50_000;
    let d = 128;
    let n_clusters = 500;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42);

    let cfg = SuperKMeansConfig {
        iters: 15,
        verbose: false,
        seed: 42,
        unrotate_centroids: true,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let trained = kmeans
        .train(&mut Matrix::new(&data, n, d), n_clusters)
        .unwrap();

    let fast = kmeans.assign_training_points(Matrix::new(&data, n, d), &trained);
    let brute = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&trained.centroids, n_clusters, d),
    );

    let matches = fast.iter().zip(&brute).filter(|(a, b)| a == b).count();
    let pct = 100.0 * matches as f64 / n as f64;
    assert!(
        pct >= 98.0,
        "use_train_state should match brute force >=98%; got {pct:.2}%"
    );
}

#[test]
fn all_clusters_non_empty() {
    let n = 10_000;
    let d = 128;
    let n_clusters = 100;
    let data = make_blobs(n, d, n_clusters, false, 1.0, 10.0, 42);

    let cfg = SuperKMeansConfig {
        iters: 15,
        verbose: false,
        seed: 42,
        unrotate_centroids: true,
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

    let mut counts = vec![0_usize; n_clusters];
    for &a in &assignments {
        assert!((a as usize) < n_clusters, "invalid cluster index {a}");
        counts[a as usize] += 1;
    }
    let empties: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c == 0)
        .map(|(i, _)| i)
        .collect();
    assert!(
        empties.is_empty(),
        "found {} empty clusters out of {n_clusters}",
        empties.len()
    );

    let used: HashSet<u32> = assignments.iter().copied().collect();
    assert_eq!(used.len(), n_clusters);
}

#[test]
fn standalone_assignment_matches_brute_force() {
    for d in [3, 64, 1024] {
        let mut data = generate_random_vectors(1031, d, -1.0, 1.0, 42);
        let mut centroids = generate_random_vectors(19, d, -1.0, 1.0, 17);
        centroids.extend_from_within(..d);
        data[..d].copy_from_slice(&centroids[..d]);
        for n in [0, 1, 1031] {
            let assigned = assign(
                Matrix::new(&data[..n * d], n, d),
                Matrix::new(&centroids, 20, d),
            );
            assert_eq!(assigned.len(), n, "d={d}, n={n}");
            let mut incorrect = 0;
            for (i, &cluster) in assigned.iter().enumerate() {
                let point = &data[i * d..(i + 1) * d];
                let nearest = find_nearest_centroid_brute_force(point, &centroids, 20, d) as usize;
                let got = cluster as usize;
                if got == nearest {
                    continue;
                }
                // Centroid 19 is a copy of centroid 0, and the GEMM expansion of
                // ||x - c||^2 can break that tie the other way by a few ulps.
                let got_dist = l2_sq(point, &centroids[got * d..(got + 1) * d]);
                let nearest_dist = l2_sq(point, &centroids[nearest * d..(nearest + 1) * d]);
                if (got_dist - nearest_dist).abs() > 1e-4 * nearest_dist {
                    incorrect += 1;
                }
            }
            assert_eq!(
                incorrect, 0,
                "{incorrect} points not assigned to their nearest centroid (d={d}, n={n})"
            );
        }
    }
}

#[test]
#[should_panic(expected = "vectors and centroids must share d")]
fn assign_rejects_mismatched_dimensionality() {
    let vectors = Matrix::new(&[0.0, 0.0], 1, 2);
    let centroids = Matrix::new(&[0.0], 1, 1);
    let _ = assign(vectors, centroids);
}

// --- SOAR secondaries ---

/// The SOAR pair by brute force: the nearest centroid, then the argmin of
/// `‖x − c‖² + lambda · ⟨x − c, r̂1⟩²` over the other centroids, `r̂1` the unit residual to
/// the nearest (zero on the centroid itself). `u32::MAX` with one centroid.
fn soar_brute_force(
    point: &[f32],
    centroids: &[f32],
    k: usize,
    d: usize,
    lambda: f32,
) -> (u32, u32) {
    let primary = find_nearest_centroid_brute_force(point, centroids, k, d);
    if k == 1 {
        return (primary, u32::MAX);
    }
    let nearest = &centroids[primary as usize * d..(primary as usize + 1) * d];
    let mut residual: Vec<f32> = point.iter().zip(nearest).map(|(a, b)| a - b).collect();
    let norm = residual.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut residual {
            *v /= norm;
        }
    } else {
        residual.fill(0.0);
    }
    let along: f32 = point.iter().zip(&residual).map(|(a, b)| a * b).sum();
    let mut best = (f32::MAX, u32::MAX);
    for c in 0..k {
        if c as u32 == primary {
            continue;
        }
        let row = &centroids[c * d..(c + 1) * d];
        let projection: f32 = residual.iter().zip(row).map(|(a, b)| a * b).sum();
        let gap = along - projection;
        let cost = l2_sq(point, row) + lambda * gap * gap;
        if cost < best.0 {
            best = (cost, c as u32);
        }
    }
    (primary, best.1)
}

/// The SOAR objective of `c` for `point` whose nearest centroid is `primary`.
fn soar_cost(point: &[f32], centroids: &[f32], d: usize, primary: u32, c: u32, lambda: f32) -> f32 {
    let nearest = &centroids[primary as usize * d..(primary as usize + 1) * d];
    let mut residual: Vec<f32> = point.iter().zip(nearest).map(|(a, b)| a - b).collect();
    let norm = residual.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut residual {
            *v /= norm;
        }
    } else {
        residual.fill(0.0);
    }
    let row = &centroids[c as usize * d..(c as usize + 1) * d];
    let gap: f32 = residual
        .iter()
        .zip(point.iter().zip(row))
        .map(|(r, (a, b))| r * (a - b))
        .sum();
    l2_sq(point, row) + lambda * gap * gap
}

/// Every secondary is off its primary and within rounding of the brute-force optimum, which may
/// differ in index on near ties between the GEMM and the direct distance.
#[allow(clippy::too_many_arguments)]
fn assert_soar_optimal(
    data: &[f32],
    centroids: &[f32],
    n: usize,
    k: usize,
    d: usize,
    lambda: f32,
    primary: &[u32],
    secondary: &[u32],
) {
    assert_eq!(primary.len(), n);
    assert_eq!(secondary.len(), n);
    for i in 0..n {
        let point = &data[i * d..(i + 1) * d];
        let (expected_primary, expected_secondary) =
            soar_brute_force(point, centroids, k, d, lambda);
        assert_eq!(primary[i], expected_primary, "row {i}: primary");
        assert_ne!(
            secondary[i], primary[i],
            "row {i}: secondary equals primary"
        );
        assert!(
            (secondary[i] as usize) < k,
            "row {i}: secondary {} out of range",
            secondary[i]
        );
        let got = soar_cost(point, centroids, d, primary[i], secondary[i], lambda);
        let best = soar_cost(point, centroids, d, primary[i], expected_secondary, lambda);
        assert!(
            got <= best * (1.0 + 1e-4) + 1e-4,
            "row {i}: secondary {} costs {got}, brute force {} costs {best}",
            secondary[i],
            expected_secondary
        );
    }
}

/// SOAR assignments by the exhaustive reference (`None`) or by `SoarAssigner` among `candidates`.
fn soar_with(
    vectors: Matrix<'_>,
    centroids: Matrix<'_>,
    lambda: f32,
    replicas: usize,
    candidates: Option<usize>,
) -> (Vec<u32>, Vec<u32>) {
    match candidates {
        None => assign_soar_replicas(vectors, centroids, lambda, replicas),
        Some(m) => SoarAssigner::with_candidates(centroids, lambda, replicas, m).assign(vectors),
    }
}

#[test]
fn soar_primaries_equal_find_nearest_neighbor() {
    let (n, d, k) = (5_000, 32, 300);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 7);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 11);
    let norms_x = squared_norms(&data, n, d, Exec::Sequential);
    let norms_y = squared_norms(&centroids, k, d, Exec::Sequential);
    let mut nearest = vec![0_u32; n];
    let mut distances = vec![0.0_f32; n];
    let mut buf = Vec::new();
    find_nearest_neighbor(
        &data,
        &centroids,
        n,
        k,
        d,
        &norms_x,
        &norms_y,
        &mut nearest,
        &mut distances,
        &mut buf,
        Exec::Sequential,
    );
    let mut primary = vec![0_u32; n];
    let mut secondary = vec![0_u32; n];
    find_soar_assignments(
        &data,
        &centroids,
        n,
        k,
        d,
        &norms_x,
        &norms_y,
        2.0,
        &mut primary,
        &mut secondary,
        &mut buf,
        Exec::Sequential,
    );
    assert_eq!(primary, nearest);
    for candidates in [1, 8, k] {
        let (primary, secondary) = soar_with(
            Matrix::new(&data, n, d),
            Matrix::new(&centroids, k, d),
            2.0,
            2,
            Some(candidates),
        );
        assert_eq!(primary, nearest, "candidates {candidates}");
        assert!(
            primary
                .iter()
                .zip(&secondary)
                .all(|(p, s)| p != s && *s != u32::MAX),
            "candidates {candidates}"
        );
    }
}

#[test]
fn soar_secondaries_minimize_the_objective() {
    let (n, d, k) = (3_000, 24, 200);
    let data = make_blobs(n, d, k, false, 1.0, 10.0, 5);
    let centroids = generate_random_vectors(k, d, -10.0, 10.0, 9);
    let kmeans = SuperKMeans::new(d);
    for lambda in [0.0_f32, 2.0] {
        let (primary, secondary) = kmeans.assign_soar(
            Matrix::new(&data, n, d),
            Matrix::new(&centroids, k, d),
            lambda,
        );
        assert_soar_optimal(&data, &centroids, n, k, d, lambda, &primary, &secondary);
        let (free_primary, free_secondary) = assign_soar(
            Matrix::new(&data, n, d),
            Matrix::new(&centroids, k, d),
            lambda,
        );
        assert_eq!(free_primary, primary);
        assert_eq!(free_secondary, secondary);
    }
}

#[test]
fn soar_with_lambda_zero_picks_the_second_nearest() {
    let (n, d, k) = (2_000, 16, 150);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 21);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 23);
    let (primary, secondary) =
        assign_soar(Matrix::new(&data, n, d), Matrix::new(&centroids, k, d), 0.0);
    for i in 0..n {
        let point = &data[i * d..(i + 1) * d];
        let mut distances: Vec<(f32, u32)> = (0..k)
            .map(|c| (l2_sq(point, &centroids[c * d..(c + 1) * d]), c as u32))
            .collect();
        distances.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        assert_eq!(primary[i], distances[0].1, "row {i}: primary");
        assert_ne!(secondary[i], primary[i], "row {i}");
        let got = l2_sq(
            point,
            &centroids[secondary[i] as usize * d..(secondary[i] as usize + 1) * d],
        );
        assert!(
            got <= distances[1].0 * (1.0 + 1e-5) + 1e-5,
            "row {i}: secondary {} at {got}, second nearest {} at {}",
            secondary[i],
            distances[1].1,
            distances[1].0
        );
    }
}

#[test]
fn soar_with_one_centroid_has_no_secondary() {
    let (n, d) = (500, 12);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 31);
    let centroid = generate_random_vectors(1, d, -1.0, 1.0, 37);
    let (primary, secondary) =
        assign_soar(Matrix::new(&data, n, d), Matrix::new(&centroid, 1, d), 2.0);
    assert!(primary.iter().all(|&c| c == 0));
    assert!(secondary.iter().all(|&c| c == u32::MAX));
}

#[test]
fn soar_crosses_tile_boundaries() {
    // 2,100 centroids exceed one y-tile on every target, and the kept distances cap the x-tile at
    // 64 MiB / (4 · 2,100) = 7,990 rows, so 9,000 vectors take two x-tiles.
    let (n, d, k) = (9_000, 8, 2_100);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 41);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 43);
    let norms_x = squared_norms(&data, n, d, Exec::Sequential);
    let norms_y = squared_norms(&centroids, k, d, Exec::Sequential);
    let mut nearest = vec![0_u32; n];
    let mut distances = vec![0.0_f32; n];
    let mut buf = Vec::new();
    find_nearest_neighbor(
        &data,
        &centroids,
        n,
        k,
        d,
        &norms_x,
        &norms_y,
        &mut nearest,
        &mut distances,
        &mut buf,
        Exec::Sequential,
    );
    let mut primary = vec![0_u32; n];
    let mut secondary = vec![0_u32; n];
    find_soar_assignments(
        &data,
        &centroids,
        n,
        k,
        d,
        &norms_x,
        &norms_y,
        2.0,
        &mut primary,
        &mut secondary,
        &mut buf,
        Exec::Sequential,
    );
    assert_eq!(primary, nearest);
    assert_soar_optimal(&data, &centroids, n, k, d, 2.0, &primary, &secondary);
}

#[test]
fn soar_large_centroid_set_is_deterministic_across_threads() {
    let (n, d, k) = (521, 8, 39_801);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 59);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 61);
    let vectors = Matrix::new(&data, n, d);
    let centers = Matrix::new(&centroids, k, d);
    // The exhaustive pair, and three replicas among 64 candidates through the bounded heap.
    for (replicas, candidates) in [(2, None), (3, Some(64))] {
        let mut expected = None;
        for threads in [None, Some(1), Some(2), Some(8)] {
            let assignments = on_threads(threads, || {
                soar_with(vectors, centers, 2.0, replicas, candidates)
            });
            if let Some(expected) = &expected {
                assert_eq!(
                    &assignments, expected,
                    "candidates {candidates:?}, threads {threads:?}"
                );
                continue;
            }
            let (primary, secondary) = &assignments;
            match candidates {
                None => assert_soar_optimal(&data, &centroids, n, k, d, 2.0, primary, secondary),
                Some(m) => assert_secondaries_among_the_nearest(
                    &data, &centroids, n, k, d, 2.0, replicas, m, primary, secondary,
                ),
            }
            expected = Some(assignments);
        }
    }
}

#[test]
fn soar_ties_across_centroid_tiles_keep_the_first_centroid() {
    let k = superkmeans::common::Y_BATCH_SIZE + 3;
    let centroids = vec![0.0; k * 4];
    let data = vec![1.0; 257 * 4];
    for candidates in [None, Some(1), Some(64), Some(k)] {
        let (primary, secondary) = soar_with(
            Matrix::new(&data, 257, 4),
            Matrix::new(&centroids, k, 4),
            2.0,
            2,
            candidates,
        );
        assert!(primary.iter().all(|&c| c == 0), "candidates {candidates:?}");
        assert!(
            secondary.iter().all(|&c| c == 1),
            "candidates {candidates:?}"
        );
    }
}

#[test]
fn soar_four_replicas_minimize_cumulative_residual_loss() {
    let (n, d, k) = (257, 16, 79);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 71);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 73);
    let vectors = Matrix::new(&data, n, d);
    let centers = Matrix::new(&centroids, k, d);
    for lambda in [0.0, 2.0, 50.0] {
        let pair = assign_soar(vectors, centers, lambda);
        let (primary, secondary) = assign_soar_replicas(vectors, centers, lambda, 4);
        assert_eq!(primary, pair.0);
        assert_eq!(secondary.len(), n * 3);
        for row in 0..n {
            let point = &data[row * d..(row + 1) * d];
            let mut chosen = vec![primary[row]];
            assert_eq!(secondary[row * 3], pair.1[row]);
            for &actual in &secondary[row * 3..(row + 1) * 3] {
                assert!(!chosen.contains(&actual));
                let cost = |candidate: u32| {
                    let distance = l2_sq(point, &centroids[candidate as usize * d..][..d]);
                    distance
                        + chosen
                            .iter()
                            .map(|&previous| {
                                soar_cost(point, &centroids, d, previous, candidate, lambda)
                                    - distance
                            })
                            .sum::<f32>()
                };
                let best = (0..k as u32)
                    .filter(|c| !chosen.contains(c))
                    .map(cost)
                    .fold(f32::MAX, f32::min);
                assert!(cost(actual) <= best * (1.0 + 1e-4) + 1e-4);
                chosen.push(actual);
            }
        }
    }
}

#[test]
fn soar_replica_counts_handle_missing_centroids_and_zero_residuals() {
    for k in 1..=5 {
        let centroids = vec![0.0; k * 4];
        let data = vec![0.0; 7 * 4];
        for replicas in [1, 2, 4, 8] {
            // The shortlist fills at most `candidates` slots; the rest stay empty.
            for candidates in [None, Some(0), Some(1), Some(2)] {
                let (primary, secondary) = soar_with(
                    Matrix::new(&data, 7, 4),
                    Matrix::new(&centroids, k, 4),
                    2.0,
                    replicas,
                    candidates,
                );
                assert_eq!(primary, vec![0; 7]);
                assert_eq!(secondary.len(), 7 * (replicas - 1));
                if replicas == 1 {
                    continue;
                }
                let filled = candidates.map_or(k - 1, |m| m.min(k - 1));
                for row in secondary.chunks(replicas - 1) {
                    let expected: Vec<_> = (1..replicas)
                        .map(|c| if c <= filled { c as u32 } else { u32::MAX })
                        .collect();
                    assert_eq!(row, expected, "k {k} candidates {candidates:?}");
                }
            }
        }
    }
}

#[test]
fn soar_four_replicas_are_deterministic_across_tiles_and_threads() {
    let (n, d, k) = (521, 8, 39_801);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 79);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 83);
    let mut expected = None;
    for threads in [None, Some(1), Some(2), Some(8)] {
        let assignments = on_threads(threads, || {
            assign_soar_replicas(
                Matrix::new(&data, n, d),
                Matrix::new(&centroids, k, d),
                2.0,
                4,
            )
        });
        if let Some(expected) = &expected {
            assert_eq!(&assignments, expected, "threads {threads:?}");
        } else {
            expected = Some(assignments);
        }
    }
    let centroids = vec![0.0; k * d];
    let (primary, secondary) = assign_soar_replicas(
        Matrix::new(&data, n, d),
        Matrix::new(&centroids, k, d),
        2.0,
        4,
    );
    assert_eq!(primary, vec![0; n]);
    assert!(secondary.chunks(3).all(|row| row == [1, 2, 3]));
}

// --- SOAR secondaries among the nearest candidates ---

/// The cumulative SOAR cost of `candidate` for `point` after the cells in `chosen`, in binary64:
/// `‖x − c‖² + lambda · Σ ⟨x − c, r̂_p⟩²` over `p` in `chosen`, `r̂_p` the unit residual to `p`
/// (zero on the centroid itself).
fn soar_cost_f64(
    point: &[f32],
    centroids: &[f32],
    d: usize,
    chosen: &[u32],
    candidate: u32,
    lambda: f32,
) -> f64 {
    let row = &centroids[candidate as usize * d..][..d];
    let distance: f64 = point
        .iter()
        .zip(row)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum();
    let penalty: f64 = chosen
        .iter()
        .map(|&previous| {
            let prev = &centroids[previous as usize * d..][..d];
            let norm = point
                .iter()
                .zip(prev)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            if norm == 0.0 {
                return 0.0;
            }
            let gap: f64 = point
                .iter()
                .zip(prev.iter().zip(row))
                .map(|(&a, (&p, &c))| (a as f64 - p as f64) / norm * (a as f64 - c as f64))
                .sum();
            gap * gap
        })
        .sum();
    distance + lambda as f64 * penalty
}

/// `SoarAssigner` with every centroid a candidate against the residual GEMM on one fixture:
/// identical primaries, and each secondary identical or, at the first slot where the two differ,
/// a cost tie: the two candidates' binary64 costs agree within 1e-5 relative. Later slots of that
/// row follow different histories and are not compared.
fn assert_exhaustive_matches_the_residual_gemm(
    data: &[f32],
    centroids: &[f32],
    n: usize,
    k: usize,
    d: usize,
    lambda: f32,
    replicas: usize,
) {
    let (vectors, centers) = (Matrix::new(data, n, d), Matrix::new(centroids, k, d));
    let (primary, secondary) = soar_with(vectors, centers, lambda, replicas, Some(k));
    let (gemm_primary, gemm_secondary) = soar_with(vectors, centers, lambda, replicas, None);
    assert_eq!(primary, gemm_primary, "primaries");
    let slots = replicas - 1;
    for row in 0..n {
        let point = &data[row * d..(row + 1) * d];
        let mut chosen = vec![primary[row]];
        for slot in 0..slots {
            let (a, b) = (
                secondary[row * slots + slot],
                gemm_secondary[row * slots + slot],
            );
            if a == b {
                chosen.push(a);
                continue;
            }
            assert!(
                a != u32::MAX && b != u32::MAX,
                "row {row} slot {slot}: {a} vs {b}"
            );
            assert!(
                !chosen.contains(&a),
                "row {row} slot {slot}: {a} already chosen"
            );
            let cost_a = soar_cost_f64(point, centroids, d, &chosen, a, lambda);
            let cost_b = soar_cost_f64(point, centroids, d, &chosen, b, lambda);
            assert!(
                (cost_a - cost_b).abs() <= 1e-5 * cost_a.max(cost_b),
                "row {row} slot {slot}: shortlist picks {a} at {cost_a}, residual GEMM {b} at {cost_b}"
            );
            break;
        }
    }
}

/// With every centroid a candidate, the shortlist is the exhaustive rule: the residual GEMM's
/// assignments up to cost ties, across centroid counts, replica counts, a row on a centroid, and
/// x- and centroid-tile boundaries.
#[test]
fn soar_shortlist_with_every_candidate_matches_the_residual_gemm() {
    // (rows, d, centroids, seed)
    let random = [
        (600, 16, 1, 3),
        (600, 16, 2, 5),
        (600, 16, 5, 7),
        (600, 16, 300, 11),
        // Two x-tiles (64 MiB / (4 · 2,100) = 7,990 rows) and two centroid tiles.
        (9_000, 8, 2_100, 41),
    ];
    for (n, d, k, seed) in random {
        let centroids = generate_random_vectors(k, d, -1.0, 1.0, seed);
        let mut data = generate_random_vectors(n, d, -1.0, 1.0, seed + 100);
        // Row 0 sits exactly on centroid k - 1.
        data[..d].copy_from_slice(&centroids[(k - 1) * d..k * d]);
        for replicas in [2, 3] {
            for lambda in [0.0_f32, 2.0, 50.0] {
                assert_exhaustive_matches_the_residual_gemm(
                    &data, &centroids, n, k, d, lambda, replicas,
                );
            }
        }
    }
    // Clustered data with well separated costs.
    let (n, d, k) = (3_000, 24, 200);
    let data = make_blobs(n, d, k, false, 1.0, 10.0, 5);
    let centroids = generate_random_vectors(k, d, -10.0, 10.0, 9);
    for replicas in [2, 3] {
        for lambda in [0.0_f32, 2.0, 50.0] {
            assert_exhaustive_matches_the_residual_gemm(
                &data, &centroids, n, k, d, lambda, replicas,
            );
        }
    }
}

/// The non-primary centroids of `point` in ascending binary64 distance.
fn by_distance_off_primary(
    point: &[f32],
    centroids: &[f32],
    k: usize,
    d: usize,
    primary: u32,
) -> Vec<(f64, u32)> {
    let mut ranked: Vec<(f64, u32)> = (0..k as u32)
        .filter(|&c| c != primary)
        .map(|c| {
            let row = &centroids[c as usize * d..][..d];
            let distance = point
                .iter()
                .zip(row)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum();
            (distance, c)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    ranked
}

/// Every secondary differs from the primary and the other secondaries, lies among the row's
/// `candidates` nearest non-primary centroids (within rounding of the boundary distance), and
/// minimizes the cumulative cost over them.
#[allow(clippy::too_many_arguments)]
fn assert_secondaries_among_the_nearest(
    data: &[f32],
    centroids: &[f32],
    n: usize,
    k: usize,
    d: usize,
    lambda: f32,
    replicas: usize,
    candidates: usize,
    primary: &[u32],
    secondary: &[u32],
) {
    let slots = replicas - 1;
    for row in 0..n {
        let point = &data[row * d..(row + 1) * d];
        let ranked = by_distance_off_primary(point, centroids, k, d, primary[row]);
        let shortlist = &ranked[..candidates.min(ranked.len())];
        let boundary = shortlist.last().map_or(f64::MAX, |&(distance, _)| distance);
        let mut chosen = vec![primary[row]];
        for slot in 0..slots {
            let actual = secondary[row * slots + slot];
            if slot >= shortlist.len() {
                assert_eq!(actual, u32::MAX, "row {row} slot {slot}");
                continue;
            }
            assert!(
                !chosen.contains(&actual),
                "row {row} slot {slot}: {actual} already chosen"
            );
            let distance = ranked
                .iter()
                .find(|&&(_, c)| c == actual)
                .unwrap_or_else(|| panic!("row {row} slot {slot}: {actual} out of range"))
                .0;
            assert!(
                distance <= boundary * (1.0 + 1e-5) + 1e-9,
                "row {row} slot {slot}: {actual} at {distance} lies past the {candidates} nearest (boundary {boundary})"
            );
            let cost = |c: u32| soar_cost_f64(point, centroids, d, &chosen, c, lambda);
            let best = shortlist
                .iter()
                .map(|&(_, c)| c)
                .filter(|c| !chosen.contains(c))
                .map(cost)
                .fold(f64::MAX, f64::min);
            assert!(
                cost(actual) <= best * (1.0 + 1e-5) + 1e-9,
                "row {row} slot {slot}: {actual} costs {}, best candidate {best}",
                cost(actual)
            );
            chosen.push(actual);
        }
    }
}

/// With fewer candidates than centroids, every secondary comes from the row's nearest candidates
/// and is the cheapest among them; slots past the candidates stay empty.
#[test]
fn soar_shortlist_secondaries_are_among_the_nearest_candidates() {
    let (n, d, k) = (1_000, 16, 300);
    let data = generate_random_vectors(n, d, -1.0, 1.0, 13);
    let centroids = generate_random_vectors(k, d, -1.0, 1.0, 17);
    // (replicas, candidates); the last leaves a slot past the candidates.
    for (replicas, candidates) in [(2, 8), (3, 8), (4, 2)] {
        for lambda in [0.0_f32, 2.0, 50.0] {
            let (primary, secondary) = soar_with(
                Matrix::new(&data, n, d),
                Matrix::new(&centroids, k, d),
                lambda,
                replicas,
                Some(candidates),
            );
            assert_secondaries_among_the_nearest(
                &data, &centroids, n, k, d, lambda, replicas, candidates, &primary, &secondary,
            );
        }
    }
}

fn mean_distortion(data: &[f32], centroids: &[f32], assignments: &[u32], d: usize) -> f64 {
    let total: f64 = data
        .chunks_exact(d)
        .zip(assignments)
        .map(|(x, &c)| {
            let row = &centroids[c as usize * d..(c as usize + 1) * d];
            x.iter()
                .zip(row)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum::<f64>()
        })
        .sum();
    total / assignments.len() as f64
}

fn probed_fine_candidates(
    point: &[f32],
    meso_centroids: &[f32],
    meso_offsets: &[usize],
    n_meso: usize,
    d: usize,
    meso_probes: usize,
) -> Vec<u32> {
    let mut meso_ranked: Vec<(f64, usize)> = (0..n_meso)
        .map(|m| {
            let row = &meso_centroids[m * d..(m + 1) * d];
            let dist: f64 = point
                .iter()
                .zip(row)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum();
            (dist, m)
        })
        .collect();
    meso_ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut fine_ids = Vec::new();
    for &(_, m) in meso_ranked.iter().take(meso_probes.min(n_meso)) {
        for c in meso_offsets[m]..meso_offsets[m + 1] {
            fine_ids.push(c as u32);
        }
    }
    fine_ids
}

#[test]
fn hierarchical_assigner_exact_and_full_probe_match_flat() {
    let (n, d) = (4_000usize, 32usize);
    let data = make_blobs(n, d, 40, true, 1.0, 10.0, 7);
    let cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: 40,
        ..Default::default()
    };
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
    let trained = kmeans.train(&mut Matrix::new(&data, n, d));
    let n_fine = trained.n_clusters();
    let n_meso = trained.n_meso();
    assert!(n_meso >= 4);

    let vectors = Matrix::new(&data, n, d);
    let fine = Matrix::new(&trained.centroids, n_fine, d);
    let assigner = HierarchicalAssigner::from_result(&trained);

    let flat_top1 = assign(vectors, fine);
    assert_eq!(assigner.assign(vectors, AssignmentMode::Exact), flat_top1);
    assert_eq!(
        assigner.assign(
            vectors,
            AssignmentMode::Approximate {
                meso_probe_fraction: 1.0,
            },
        ),
        flat_top1
    );
    assert_eq!(
        kmeans.assign_with_mode(vectors, &trained, AssignmentMode::Exact),
        flat_top1
    );
    assert_eq!(
        kmeans.assign_with_mode(
            vectors,
            &trained,
            AssignmentMode::Approximate {
                meso_probe_fraction: 1.0,
            },
        ),
        flat_top1
    );

    let flat_soar = SoarAssigner::with_candidates(fine, 2.0, 3, 16).assign(vectors);
    assert_eq!(
        assigner.assign_soar(vectors, AssignmentMode::Exact, 2.0, 3, 16),
        flat_soar
    );
    assert_eq!(
        assigner.assign_soar(
            vectors,
            AssignmentMode::Approximate {
                meso_probe_fraction: 1.0,
            },
            2.0,
            3,
            16,
        ),
        flat_soar
    );
    assert_eq!(
        kmeans.assign_soar_with_mode(vectors, &trained, AssignmentMode::Exact, 2.0, 3, 16),
        flat_soar
    );
}

#[test]
fn hierarchical_assigner_multi_probe_improves_quality_and_matches_soar_primary() {
    let (n, d) = (6_000usize, 32usize);
    let data = make_blobs(n, d, 50, true, 1.0, 8.0, 19);
    let cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: 40,
        ..Default::default()
    };
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
    let trained = kmeans.train(&mut Matrix::new(&data, n, d));
    let n_meso = trained.n_meso();
    assert!(n_meso >= 8);

    let assigner = HierarchicalAssigner::from_result(&trained);
    let vectors = Matrix::new(&data, n, d);
    let exact = assigner.assign(vectors, AssignmentMode::Exact);
    let exact_dist = mean_distortion(&data, &trained.centroids, &exact, d);

    let mut prev_dist = f64::MAX;
    let mut prev_match = 0usize;
    for fraction in [0.10_f32, 0.25, 0.50, 0.75, 1.0] {
        let mode = AssignmentMode::Approximate {
            meso_probe_fraction: fraction,
        };
        let got = assigner.assign(vectors, mode);
        let dist = mean_distortion(&data, &trained.centroids, &got, d);
        let matches = got.iter().zip(&exact).filter(|(a, b)| a == b).count();
        assert!(
            dist <= prev_dist * (1.0 + 1e-6),
            "fraction={fraction}: distortion {dist} exceeded previous {prev_dist}"
        );
        assert!(
            matches >= prev_match,
            "fraction={fraction}: exact matches {matches} dropped below {prev_match}"
        );
        prev_dist = dist;
        prev_match = matches;

        let (soar_primary, _) = assigner.assign_soar(vectors, mode, 2.0, 3, 16);
        assert_eq!(
            soar_primary, got,
            "fraction={fraction}: bulk primary mismatch"
        );

        for tiny_n in [1usize, 5] {
            let tiny = Matrix::new(&data[..tiny_n * d], tiny_n, d);
            let tiny_top1 = assigner.assign(tiny, mode);
            let (tiny_primary, _) = assigner.assign_soar(tiny, mode, 2.0, 3, 16);
            assert_eq!(
                tiny_primary, tiny_top1,
                "fraction={fraction}, tiny_n={tiny_n}"
            );
        }
    }
    assert!((prev_dist - exact_dist).abs() < 1e-6);
}

#[test]
fn hierarchical_assigner_soar_is_optimal_within_probed_mesos() {
    let (n, d) = (1_200usize, 16usize);
    let data = make_blobs(n, d, 24, true, 1.0, 6.0, 31);
    let cfg = HierarchicalSuperKMeansConfig {
        target_leaf_size: 25,
        ..Default::default()
    };
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
    let trained = kmeans.train(&mut Matrix::new(&data, n, d));
    let n_meso = trained.n_meso();
    assert!(n_meso >= 4);

    let assigner = HierarchicalAssigner::from_result(&trained);
    for (sample_n, fraction, replicas, candidates) in [
        (n, 0.25_f32, 3usize, 8usize),
        (n, 0.50_f32, 4usize, 2usize),
        (3usize, 0.25_f32, 3usize, 8usize),
    ] {
        let probes = ((n_meso as f32) * fraction)
            .ceil()
            .clamp(1.0, n_meso as f32) as usize;
        let vectors = Matrix::new(&data[..sample_n * d], sample_n, d);
        let mode = AssignmentMode::Approximate {
            meso_probe_fraction: fraction,
        };
        let (primary, secondary) = assigner.assign_soar(vectors, mode, 2.0, replicas, candidates);
        let slots = replicas - 1;
        for row in 0..sample_n {
            let point = &data[row * d..(row + 1) * d];
            let allowed = probed_fine_candidates(
                point,
                &trained.meso_centroids,
                &trained.meso_offsets,
                n_meso,
                d,
                probes,
            );
            let mut ranked: Vec<(f64, u32)> = allowed
                .iter()
                .map(|&c| {
                    let row_c = &trained.centroids[c as usize * d..][..d];
                    let dist: f64 = point
                        .iter()
                        .zip(row_c)
                        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                        .sum();
                    (dist, c)
                })
                .collect();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

            let got_primary = primary[row];
            let primary_dist = ranked
                .iter()
                .find(|&&(_, c)| c == got_primary)
                .expect("primary must come from probed meso clusters")
                .0;
            assert!(
                primary_dist <= ranked[0].0 * (1.0 + 1e-4) + 1e-5,
                "row {row}: primary {got_primary} at {primary_dist}, best {} at {}",
                ranked[0].1,
                ranked[0].0
            );

            let non_primary: Vec<(f64, u32)> = ranked
                .into_iter()
                .filter(|&(_, c)| c != got_primary)
                .collect();
            let shortlist = &non_primary[..candidates.min(non_primary.len())];
            let boundary = shortlist.last().map_or(f64::MAX, |&(dist, _)| dist);
            let mut chosen = vec![got_primary];
            for slot in 0..slots {
                let actual = secondary[row * slots + slot];
                if slot >= shortlist.len() {
                    assert_eq!(actual, u32::MAX, "row {row} slot {slot}");
                    continue;
                }
                assert!(!chosen.contains(&actual), "row {row} slot {slot}");
                let dist = non_primary
                    .iter()
                    .find(|&&(_, c)| c == actual)
                    .expect("secondary must come from probed meso clusters")
                    .0;
                assert!(
                    dist <= boundary * (1.0 + 1e-4) + 1e-5,
                    "row {row} slot {slot}: secondary past shortlist boundary"
                );
                let cost = |c: u32| soar_cost_f64(point, &trained.centroids, d, &chosen, c, 2.0);
                let best = shortlist
                    .iter()
                    .map(|&(_, c)| c)
                    .filter(|c| !chosen.contains(c))
                    .map(cost)
                    .fold(f64::MAX, f64::min);
                assert!(
                    cost(actual) <= best * (1.0 + 1e-4) + 1e-5,
                    "row {row} slot {slot}: secondary cost {} vs best {best}",
                    cost(actual)
                );
                chosen.push(actual);
            }
        }
    }
}

#[test]
fn hierarchical_assigner_fraction_probes_exact_meso_count() {
    let d = 2usize;
    let n_meso = 25usize;
    let mut meso = Vec::with_capacity(n_meso * d);
    let mut fine = Vec::with_capacity(n_meso * d);
    let mut offsets = Vec::with_capacity(n_meso + 1);
    offsets.push(0);
    for m in 0..n_meso {
        meso.extend_from_slice(&[m as f32, 0.0]);
        let fx = if m == 4 {
            0.1_f32
        } else if m == 5 {
            0.0_f32
        } else {
            100.0 + m as f32
        };
        fine.extend_from_slice(&[fx, 0.0]);
        offsets.push(m + 1);
    }

    let assigner = HierarchicalAssigner::new(
        Matrix::new(&meso, n_meso, d),
        Matrix::new(&fine, n_meso, d),
        &offsets,
    );
    let query = [0.0_f32, 0.0];
    let qm = Matrix::new(&query, 1, d);
    assert_eq!(
        assigner.assign(
            qm,
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.20,
            },
        ),
        vec![4]
    );
    assert_eq!(
        assigner.assign(
            qm,
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.24,
            },
        ),
        vec![5]
    );
}

#[test]
fn hierarchical_assigner_edge_cases() {
    let d = 4usize;
    let meso = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0];
    let fine = vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0];
    let offsets = vec![0, 1, 3];
    let assigner =
        HierarchicalAssigner::new(Matrix::new(&meso, 2, d), Matrix::new(&fine, 3, d), &offsets);

    let empty = Matrix::new(&[], 0, d);
    assert!(
        assigner
            .assign(
                empty,
                AssignmentMode::Approximate {
                    meso_probe_fraction: 0.5,
                },
            )
            .is_empty()
    );
    assert_eq!(
        assigner.assign_soar(
            empty,
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.5,
            },
            2.0,
            3,
            4
        ),
        (vec![], vec![])
    );

    let near_meso0 = vec![0.1, 0.0, 0.0, 0.0];
    let (p, s) = assigner.assign_soar(
        Matrix::new(&near_meso0, 1, d),
        AssignmentMode::Approximate {
            meso_probe_fraction: 0.5,
        },
        2.0,
        3,
        4,
    );
    assert_eq!(p, vec![0]);
    assert_eq!(s, vec![u32::MAX, u32::MAX]);

    let (p_zero_cand, s_zero_cand) = assigner.assign_soar(
        Matrix::new(&near_meso0, 1, d),
        AssignmentMode::Approximate {
            meso_probe_fraction: 1.0,
        },
        2.0,
        2,
        0,
    );
    assert_eq!(p_zero_cand, vec![0]);
    assert_eq!(s_zero_cand, vec![u32::MAX]);

    let (p_one_rep, s_one_rep) = assigner.assign_soar(
        Matrix::new(&near_meso0, 1, d),
        AssignmentMode::Approximate {
            meso_probe_fraction: 0.5,
        },
        2.0,
        1,
        4,
    );
    assert_eq!(p_one_rep, vec![0]);
    assert!(s_one_rep.is_empty());
}

#[test]
fn hierarchical_assigner_rejects_invalid_probe_fractions() {
    let meso = vec![0.0_f32; 4];
    let fine = vec![0.0_f32; 4];
    let offsets = vec![0, 1];
    let assigner =
        HierarchicalAssigner::new(Matrix::new(&meso, 1, 4), Matrix::new(&fine, 1, 4), &offsets);
    for bad in [0.0_f32, -0.25, 1.01, f32::NAN, f32::INFINITY] {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assigner.assign(
                Matrix::new(&[0.0; 4], 1, 4),
                AssignmentMode::Approximate {
                    meso_probe_fraction: bad,
                },
            )
        }));
        assert!(result.is_err(), "expected panic for fraction {bad}");
    }
}

#[test]
#[should_panic(expected = "meso_offsets must end at fine_centroids.n()")]
fn hierarchical_assigner_rejects_bad_offsets() {
    let meso = vec![0.0_f32; 4];
    let fine = vec![0.0_f32; 8];
    let offsets = vec![0, 1];
    let _ = HierarchicalAssigner::new(Matrix::new(&meso, 1, 4), Matrix::new(&fine, 2, 4), &offsets);
}
