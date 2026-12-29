//! Streaming training: the data lives in a `Vec`, but training only ever sees
//! it through an iterator (or `Dataset`) of `Matrix` batches.

use std::convert::Infallible;
use std::marker::PhantomData;
use std::sync::Arc;
use std::thread::ThreadId;

use superkmeans::{
    Dataset, FineClusters, HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, IterDataset,
    Matrix, Parallelism, SuperKMeans, SuperKMeansConfig, SuperKMeansIterationStats, make_blobs,
};

/// Mean squared distance from each row to the centroid it is assigned to.
fn distortion(data: &[f32], d: usize, centroids: &[f32], assignments: &[u32]) -> f64 {
    let total: f64 = data
        .chunks_exact(d)
        .zip(assignments)
        .map(|(x, &c)| {
            let c = &centroids[c as usize * d..(c as usize + 1) * d];
            x.iter()
                .zip(c)
                .map(|(a, b)| ((a - b) * (a - b)) as f64)
                .sum::<f64>()
        })
        .sum();
    total / assignments.len() as f64
}

fn leaf_config(target_leaf_size: usize) -> HierarchicalSuperKMeansConfig {
    HierarchicalSuperKMeansConfig {
        target_leaf_size,
        ..Default::default()
    }
}

fn nearest_distortion(kmeans: &SuperKMeans, data: &[f32], n: usize, centroids: &[f32]) -> f64 {
    let d = kmeans.d();
    let assignments = kmeans.assign(
        Matrix::new(data, n, d),
        Matrix::new(centroids, centroids.len() / d, d),
    );
    distortion(data, d, centroids, &assignments)
}

#[test]
fn superkmeans_trains_from_an_iterator() {
    let (n, d, k) = (10_000, 32, 40);
    let data = make_blobs(n, d, k, true, 1.0, 10.0, 42);

    let kmeans = SuperKMeans::new(d);
    let streamed = kmeans
        .train(
            &mut IterDataset::new(Matrix::new(&data, n, d).chunks(1_000)),
            k,
        )
        .unwrap();
    assert_eq!(streamed.centroids.len(), k * d);
    assert_eq!(streamed.assignments.len(), n);

    let reference = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();

    let streamed_distortion = nearest_distortion(&kmeans, &data, n, &streamed.centroids);
    let reference_distortion = nearest_distortion(&kmeans, &data, n, &reference.centroids);
    assert!(
        streamed_distortion <= reference_distortion * 1.1,
        "streamed distortion {streamed_distortion} vs in-memory {reference_distortion}"
    );
}

/// Batch shape is an input-side detail: one vector per item and large chunks
/// are packed into the same work batches, so they train identically.
#[test]
fn batch_shape_does_not_change_the_result() {
    let (n, d, k) = (5_000, 16, 20);
    let data = make_blobs(n, d, k, true, 1.0, 10.0, 3);

    let kmeans = SuperKMeans::new(d);
    let one_at_a_time = kmeans
        .train(
            &mut IterDataset::new(data.chunks_exact(d).map(Matrix::vector)),
            k,
        )
        .unwrap();
    let chunked = kmeans
        .train(
            &mut IterDataset::new(Matrix::new(&data, n, d).chunks(777)),
            k,
        )
        .unwrap();

    assert_eq!(one_at_a_time.centroids, chunked.centroids);
    assert_eq!(one_at_a_time.assignments, chunked.assignments);
}

/// d >= 128 and k > 256 turn on the pruning kernels, which seed each pass
/// with the previous pass's assignments.
#[test]
fn streaming_with_pruning_matches_in_memory_quality() {
    let (n, d, k) = (20_000, 128, 300);
    let data = make_blobs(n, d, 60, true, 1.0, 10.0, 11);
    let cfg = SuperKMeansConfig {
        iters: 8,
        early_termination: false,
        ..Default::default()
    };

    let kmeans = SuperKMeans::with_config(d, cfg);
    let streamed = kmeans
        .train(
            &mut IterDataset::new(Matrix::new(&data, n, d).chunks(4_096)),
            k,
        )
        .unwrap();
    assert!(
        streamed.iteration_stats.iter().any(|s| !s.is_gemm_only()),
        "pruning never engaged"
    );

    let reference = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();

    let streamed_distortion = nearest_distortion(&kmeans, &data, n, &streamed.centroids);
    let reference_distortion = nearest_distortion(&kmeans, &data, n, &reference.centroids);
    assert!(
        streamed_distortion <= reference_distortion * 1.1,
        "streamed distortion {streamed_distortion} vs in-memory {reference_distortion}"
    );
}

/// The full hierarchical flow the way a caller that can't hold the data runs
/// it: stream the meso step, then load and split one meso cluster at a time.
#[test]
fn hierarchical_trains_from_an_iterator() {
    let (n, d, target_leaf_size) = (20_000usize, 32usize, 100usize);
    let data = make_blobs(n, d, 40, true, 1.0, 10.0, 7);
    let kmeans = HierarchicalSuperKMeans::with_config(d, leaf_config(target_leaf_size));

    let meso = kmeans
        .train_meso(
            &mut IterDataset::new(Matrix::new(&data, n, d).chunks(1_000)),
            n,
        )
        .unwrap();
    assert!(meso.n_meso() >= 2);

    let mut centroids = Vec::new();
    let mut assignments = vec![u32::MAX; n];
    let mut sizes = Vec::new();
    for m in 0..meso.n_meso() {
        let rows = meso.meso_rows(m);
        assert!(!rows.is_empty(), "meso cluster {m} is empty");
        assert!(rows.windows(2).all(|w| w[0] < w[1]), "rows not ascending");

        // What a caller does with random access: fetch this cluster's rows.
        let vectors: Vec<f32> = rows
            .iter()
            .flat_map(|&r| data[r as usize * d..(r as usize + 1) * d].iter().copied())
            .collect();
        let fine: FineClusters =
            kmeans.train_meso_cluster(&mut Matrix::new(&vectors, rows.len(), d));

        let first = sizes.len() as u32;
        for c in 0..fine.n_fine() {
            let members = fine.members(c);
            sizes.push(members.len());
            for &pos in members {
                let row = rows[pos as usize] as usize;
                assert_eq!(assignments[row], u32::MAX, "row {row} assigned twice");
                assignments[row] = first + c as u32;
            }
        }
        centroids.extend_from_slice(&fine.centroids);
    }

    assert!(
        assignments.iter().all(|&a| a != u32::MAX),
        "rows left unassigned"
    );
    assert!(sizes.iter().all(|&s| s > 0 && s <= target_leaf_size));
    assert!(sizes.len() >= n.div_ceil(target_leaf_size));

    let reference = kmeans.train(&mut Matrix::new(&data, n, d));
    let reference_assignments = kmeans.assign(
        Matrix::new(&data, n, d),
        Matrix::new(&reference.centroids, reference.n_clusters(), d),
    );

    let streamed_distortion = distortion(&data, d, &centroids, &assignments);
    let reference_distortion = distortion(&data, d, &reference.centroids, &reference_assignments);
    assert!(
        streamed_distortion <= reference_distortion * 1.1,
        "streamed distortion {streamed_distortion} vs in-memory {reference_distortion}"
    );
}

/// A scan wrapper that counts how many passes training makes over it.
struct Counting<'a> {
    data: Matrix<'a>,
    passes: usize,
}

impl Dataset for Counting<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        self.passes += 1;
        for chunk in self.data.chunks(512) {
            f(chunk);
        }
        Ok(())
    }
}

/// A [`Counting`] scan that also knows its size and reads rows by themselves.
struct Picking<'a>(Counting<'a>);

impl Dataset for Picking<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        self.0.for_each_batch(f)
    }

    fn n_rows(&mut self) -> Option<usize> {
        self.0.data.n_rows()
    }

    fn read_rows(&mut self, rows: &[u32], out: &mut [f32]) -> Result<bool, Infallible> {
        self.0.data.read_rows(rows, out)
    }
}

#[test]
fn meso_step_makes_one_pass_per_iteration_plus_one() {
    let (n, d) = (8_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 5);
    let mut cfg = HierarchicalSuperKMeansConfig {
        iters_meso: 4,
        ..leaf_config(50)
    };
    cfg.base.early_termination = false;
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);

    let mut scan = Counting {
        data: Matrix::new(&data, n, d),
        passes: 0,
    };
    let meso = kmeans.train_meso(&mut scan, n).unwrap();
    assert_eq!(scan.passes, 1 + 4);
    assert_eq!(meso.stats.len(), 4);

    let mut seen = vec![false; n];
    for &row in &meso.rows {
        assert!(!std::mem::replace(&mut seen[row as usize], true));
    }
    assert!(seen.iter().all(|&s| s), "partition dropped rows");
}

/// A dataset that reads rows by themselves saves the pass that picks the starting
/// centroids, and starts from the same ones.
#[test]
fn starting_rows_read_by_themselves_save_a_pass_and_change_nothing() {
    let (n, d, iters) = (8_000usize, 16usize, 4usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 5);
    let counting = || Counting {
        data: Matrix::new(&data, n, d),
        passes: 0,
    };
    let sse = |stats: &[SuperKMeansIterationStats]| -> Vec<f64> {
        stats.iter().map(|pass| pass.sse).collect()
    };
    let (mut scan, mut picking) = (counting(), Picking(counting()));

    let mut cfg = HierarchicalSuperKMeansConfig {
        iters_meso: iters as u32,
        ..leaf_config(50)
    };
    cfg.base.early_termination = false;
    let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
    let scanned = kmeans.train_meso(&mut scan, n).unwrap();
    let picked = kmeans.train_meso(&mut picking, n).unwrap();
    assert_eq!((scan.passes, picking.0.passes), (iters + 1, iters));
    assert_eq!(picked.offsets, scanned.offsets);
    assert_eq!(picked.rows, scanned.rows);
    assert_eq!(sse(&picked.stats), sse(&scanned.stats));

    (scan.passes, picking.0.passes) = (0, 0);
    let cfg = SuperKMeansConfig {
        iters: iters as u32,
        early_termination: false,
        ..Default::default()
    };
    let kmeans = SuperKMeans::with_config(d, cfg);
    let scanned = kmeans.train(&mut scan, 10).unwrap();
    let picked = kmeans.train(&mut picking, 10).unwrap();
    assert_eq!((scan.passes, picking.0.passes), (iters + 1, iters));
    assert_eq!(picked.centroids, scanned.centroids);
    assert_eq!(sse(&picked.iteration_stats), sse(&scanned.iteration_stats));
}

/// A source that has another thread run the step over each batch.
struct HandsOver<'a>(Matrix<'a>);

impl Dataset for HandsOver<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        for chunk in self.0.chunks(512) {
            let f = &mut *f;
            std::thread::scope(|threads| {
                threads.spawn(move || f(chunk));
            });
        }
        Ok(())
    }
}

#[test]
fn a_batch_handed_over_from_another_thread_changes_nothing() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 5);
    let kmeans = HierarchicalSuperKMeans::with_config(d, leaf_config(50));
    let here = kmeans.train_meso(&mut Matrix::new(&data, n, d), n).unwrap();
    let handed_over = kmeans
        .train_meso(&mut HandsOver(Matrix::new(&data, n, d)), n)
        .unwrap();
    assert_eq!(handed_over.offsets, here.offsets);
    assert_eq!(handed_over.rows, here.rows);
}

#[test]
fn a_sample_that_fits_one_leaf_needs_no_meso_pass() {
    let (n, d) = (64usize, 8usize);
    let data = make_blobs(n, d, 4, true, 1.0, 10.0, 2);
    let kmeans = HierarchicalSuperKMeans::with_config(d, leaf_config(64));

    let mut scan = Counting {
        data: Matrix::new(&data, n, d),
        passes: 0,
    };
    let meso = kmeans.train_meso(&mut scan, n).unwrap();
    assert_eq!(scan.passes, 0);
    assert_eq!(meso.n_meso(), 1);

    let fine = kmeans.train_meso_cluster(&mut Matrix::new(&data, n, d));
    assert_eq!(fine.n_fine(), 1);
    assert_eq!(fine.members(0).len(), n);
}

/// A scan that cannot leave its thread, and records the thread of each pass.
struct Pinned<'a> {
    data: Matrix<'a>,
    passes: Vec<ThreadId>,
    not_send: PhantomData<*const ()>,
}

impl Dataset for Pinned<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        self.passes.push(std::thread::current().id());
        for chunk in self.data.chunks(512) {
            f(chunk);
        }
        Ok(())
    }
}

/// Wherever a model computes, the scan itself stays with the caller, so a
/// dataset tied to its thread still trains: on a pool, only the work on each
/// batch leaves the calling thread.
#[test]
fn scans_run_on_the_calling_thread() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 9);
    let scan = || Pinned {
        data: Matrix::new(&data, n, d),
        passes: Vec::new(),
        not_send: PhantomData,
    };
    let here = std::thread::current().id();
    let shared = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    );

    for parallelism in [
        Parallelism::Sequential,
        Parallelism::threads(2),
        Parallelism::Pool(shared),
    ] {
        let base = SuperKMeansConfig {
            parallelism,
            ..Default::default()
        };

        let mut flat = scan();
        SuperKMeans::with_config(d, base.clone())
            .train(&mut flat, 10)
            .unwrap();
        assert!(!flat.passes.is_empty());
        assert!(flat.passes.iter().all(|&thread| thread == here));

        let mut meso = scan();
        let cfg = HierarchicalSuperKMeansConfig {
            base,
            ..leaf_config(50)
        };
        HierarchicalSuperKMeans::with_config(d, cfg)
            .train_meso(&mut meso, n)
            .unwrap();
        assert!(!meso.passes.is_empty());
        assert!(meso.passes.iter().all(|&thread| thread == here));
    }
}

/// A scan that fails partway through its second pass.
struct FailsOnSecondPass<'a> {
    data: Matrix<'a>,
    passes: usize,
}

impl Dataset for FailsOnSecondPass<'_> {
    type Error = String;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), String> {
        self.passes += 1;
        for chunk in self.data.chunks(256) {
            if self.passes == 2 {
                return Err("read failed".to_string());
            }
            f(chunk);
        }
        Ok(())
    }
}

#[test]
fn scan_errors_come_back_out_of_training() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 9);

    let mut scan = FailsOnSecondPass {
        data: Matrix::new(&data, n, d),
        passes: 0,
    };
    let kmeans = SuperKMeans::new(d);
    assert_eq!(kmeans.train(&mut scan, 10).unwrap_err(), "read failed");
    // A failed run leaves nothing behind.
    assert!(kmeans.train(&mut Matrix::new(&data, n, d), 10).is_ok());

    let hierarchical = HierarchicalSuperKMeans::with_config(d, leaf_config(50));
    scan.passes = 0;
    assert_eq!(
        hierarchical.train_meso(&mut scan, n).unwrap_err(),
        "read failed"
    );
}

/// A dataset that knows its size is checked before a row is read from it.
#[test]
#[should_panic(expected = "dataset has 4000 rows, expected 5000")]
fn train_meso_rejects_a_row_count_the_dataset_contradicts() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 9);
    let kmeans = HierarchicalSuperKMeans::with_config(d, leaf_config(10));
    let _ = kmeans.train_meso(&mut Matrix::new(&data, n, d), n + 1_000);
}

/// The starting rows are the first ones read, so they are where a wrong width
/// shows up.
#[test]
#[should_panic(expected = "matrix dimensionality 16")]
fn train_meso_rejects_rows_of_another_width() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 9);
    let kmeans = HierarchicalSuperKMeans::with_config(d / 2, leaf_config(10));
    let _ = kmeans.train_meso(&mut Matrix::new(&data, n, d), n);
}

#[test]
#[should_panic(expected = "expected 100")]
fn train_meso_rejects_a_wrong_row_count() {
    let (n, d) = (4_000usize, 16usize);
    let data = make_blobs(n, d, 10, true, 1.0, 10.0, 9);
    let kmeans = HierarchicalSuperKMeans::with_config(d, leaf_config(10));
    let _ = kmeans.train_meso(
        &mut IterDataset::new(Matrix::new(&data, n, d).chunks(500)),
        100,
    );
}
