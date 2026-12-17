//! Hierarchical SuperKMeans.
//!
//! The sample is split into `⌈√K⌉` meso clusters, with
//! `K = ⌈n / target_leaf_size⌉`. Each meso cluster larger than `target_leaf_size`
//! is re-clustered into `⌈n_sub / target_leaf_size⌉` groups, and any group that
//! is still too large is split the same way. Training returns those fine centroids.
//! Balance comes from each split reviving its own undersized clusters
//! (`use_aggressive_split`).
//!
//! Splits permute rows in place, so peak memory is one copy of the training set.
//!
//! Data that doesn't fit in memory trains in two steps: [`HierarchicalSuperKMeans::train_meso`]
//! streams the meso split over a [`Dataset`], and
//! [`HierarchicalSuperKMeans::train_meso_cluster`] splits one meso cluster at a
//! time in memory.

use std::collections::VecDeque;
use std::ops::Range;

use crate::batch;
use crate::common::HIERARCHICAL_PRUNER_INITIAL_THRESHOLD;
use crate::dataset::{Contiguous, Dataset};
use crate::matrix::Matrix;
use crate::parallelism::Exec;
use crate::superkmeans::{SuperKMeans, SuperKMeansConfig, SuperKMeansIterationStats};
use crate::utils::{normalize_rows_l2_sequential, squared_norms};

/// Default fraction of meso clusters probed by [`AssignmentMode::Approximate`].
pub const DEFAULT_MESO_PROBE_FRACTION: f32 = 0.25;

/// How hierarchical assignment searches fine centroids.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AssignmentMode {
    /// Exact nearest-centroid search across all fine centroids.
    #[default]
    Exact,
    /// Two-stage meso-to-fine routing: compute distances to all meso
    /// centroids, order them, and search only the fine centroids owned by the
    /// nearest `ceil(n_meso * meso_probe_fraction)` meso clusters (at least 1).
    Approximate { meso_probe_fraction: f32 },
}

impl AssignmentMode {
    /// Approximate assignment using [`DEFAULT_MESO_PROBE_FRACTION`].
    pub fn approximate() -> Self {
        Self::Approximate {
            meso_probe_fraction: DEFAULT_MESO_PROBE_FRACTION,
        }
    }
}

fn resolve_meso_probes(meso_probe_fraction: f32, n_meso: usize) -> usize {
    assert!(
        meso_probe_fraction.is_finite() && meso_probe_fraction > 0.0 && meso_probe_fraction <= 1.0,
        "meso_probe_fraction must be in (0.0, 1.0], got {meso_probe_fraction}"
    );
    if n_meso == 0 {
        return 1;
    }
    ((n_meso as f32) * meso_probe_fraction)
        .ceil()
        .clamp(1.0, n_meso as f32) as usize
}

/// Config for hierarchical training: [`SuperKMeansConfig`] plus the split knobs.
#[derive(Clone, Debug)]
pub struct HierarchicalSuperKMeansConfig {
    /// Settings for the k-means run performed at each split.
    /// [`SuperKMeansConfig::parallelism`] is where the whole model computes:
    /// the calling thread by default.
    pub base: SuperKMeansConfig,
    /// Target training points per leaf cluster, enforced as a hard cap.
    /// Clusters larger than this size are split recursively.
    pub target_leaf_size: usize,
    /// Iterations for the initial \(\lceil\sqrt{K}\rceil\) meso split.
    pub iters_meso: u32,
    /// Iterations for every later split of a cluster larger than `target_leaf_size`.
    pub iters_fine: u32,
}

impl Default for HierarchicalSuperKMeansConfig {
    fn default() -> Self {
        let mut base = SuperKMeansConfig::default();
        // Rebalancing undersized clusters at every split is what keeps the
        // fine clusters evenly sized.
        base.use_aggressive_split = true;
        Self {
            base,
            target_leaf_size: 256,
            iters_meso: 3,
            iters_fine: 5,
        }
    }
}

/// Statistics from hierarchical training: the per-pass stats of every local
/// k-means run, plus counts describing the shape of the split tree.
///
/// Only [`HierarchicalSuperKMeans::train`] returns this, in
/// [`HierarchicalSuperKMeansResult::iteration_stats`]. The two-step
/// streaming path returns per-pass stats alone, in [`MesoPartition::stats`]
/// and [`FineClusters::stats`].
#[derive(Default, Clone, Debug)]
pub struct HierarchicalSuperKMeansIterationStats {
    /// Flattened stats from every local k-means run during training.
    /// [`SuperKMeansIterationStats::iteration`] restarts at 1 with each run.
    pub local_runs: Vec<SuperKMeansIterationStats>,
    /// Number of meso clusters produced by the root split.
    pub meso_clusters: usize,
    /// Number of initial fine splits (one per oversized meso cluster).
    pub first_fine_splits: usize,
    /// Number of initial fine clusters requested across all meso clusters.
    pub first_fine_clusters_requested: usize,
    /// Number of initial fine clusters that stayed leaves without re-splitting.
    pub first_fine_leaves: usize,
    /// Number of subsequent recursive splits of still-oversized fine clusters.
    pub resplit_nodes: usize,
    /// Number of child clusters produced by those subsequent recursive splits.
    pub resplit_children: usize,
    /// Number of splits whose k-means run put every row in one cluster, so the
    /// node was cut in half instead.
    pub bisected_nodes: usize,
}

/// Result of [`HierarchicalSuperKMeans::train_meso`]: the scanned rows grouped
/// by meso cluster.
#[derive(Clone, Debug)]
pub struct MesoPartition {
    /// `n_meso + 1` boundaries into [`Self::rows`]. Every meso cluster is
    /// non-empty.
    pub offsets: Vec<usize>,
    /// 0-based scan positions grouped by meso cluster, ascending within each.
    pub rows: Vec<u32>,
    /// Per-iteration statistics of the streaming meso run.
    pub stats: Vec<SuperKMeansIterationStats>,
}

impl MesoPartition {
    pub fn n_meso(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Scan positions of meso cluster `m`, ascending.
    pub fn meso_rows(&self, m: usize) -> &[u32] {
        &self.rows[self.offsets[m]..self.offsets[m + 1]]
    }
}

/// Result of [`HierarchicalSuperKMeans::train_meso_cluster`]: the fine
/// clusters of one meso cluster.
#[derive(Clone, Debug)]
pub struct FineClusters {
    /// Centroid of this meso cluster, length `d`; unrotated when
    /// `unrotate_centroids` is set, as for [`Self::centroids`].
    pub meso_centroid: Vec<f32>,
    /// Row-major fine centroids, `n_fine × d`; unrotated when
    /// `unrotate_centroids` is set, as for [`HierarchicalSuperKMeans::train`].
    pub centroids: Vec<f32>,
    /// `n_fine + 1` boundaries into [`Self::order`].
    pub offsets: Vec<usize>,
    /// Positions `0..n` of the input rows, grouped by fine cluster.
    pub order: Vec<u32>,
    /// Per-iteration statistics of every local k-means run.
    pub stats: Vec<SuperKMeansIterationStats>,
}

impl FineClusters {
    pub fn n_fine(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Input positions assigned to fine cluster `c`.
    pub fn members(&self, c: usize) -> &[u32] {
        &self.order[self.offsets[c]..self.offsets[c + 1]]
    }
}

/// A cluster produced by one split: a contiguous row range of the (permuted)
/// training set and its centroid.
struct Child {
    range: Range<usize>,
    centroid: Vec<f32>,
    depth: usize,
}

/// Hierarchical k-means: a `⌈√K⌉` meso split, then repeated
/// splits of any cluster larger than
/// [`HierarchicalSuperKMeansConfig::target_leaf_size`].
///
/// One model trains any number of samples: every method takes `&self`, and
/// every split runs on the same [`SuperKMeans`], which computes where
/// [`SuperKMeansConfig::parallelism`] says.
///
/// ```no_run
/// use superkmeans::{HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix};
///
/// let (n, d) = (10_000, 128);
/// let data = vec![0.0_f32; n * d];
///
/// let mut config = HierarchicalSuperKMeansConfig::default();
/// config.target_leaf_size = 64;
///
/// let kmeans = HierarchicalSuperKMeans::with_config(d, config);
/// let trained = kmeans.train(&mut Matrix::new(&data, n, d));
/// assert_eq!(trained.centroids.len(), trained.n_clusters() * d);
/// ```
pub struct HierarchicalSuperKMeans {
    /// Runs the k-means of every split.
    skm: SuperKMeans,
    target_leaf_size: usize,
    iters_meso: u32,
    iters_fine: u32,
}

/// What one [`HierarchicalSuperKMeans::train`] call produced.
#[derive(Clone, Debug)]
pub struct HierarchicalSuperKMeansResult {
    /// Row-major fine centroids, `n_clusters × d`.
    pub centroids: Vec<f32>,
    /// Training rows per fine cluster.
    pub cluster_sizes: Vec<u32>,
    /// Row-major meso centroids, `n_meso × d`, in the same domain as
    /// [`Self::centroids`].
    pub meso_centroids: Vec<f32>,
    /// `n_meso + 1` boundaries into [`Self::centroids`]: meso cluster `m` owns
    /// fine centroids `meso_offsets[m]..meso_offsets[m + 1]`.
    pub meso_offsets: Vec<usize>,
    pub iteration_stats: HierarchicalSuperKMeansIterationStats,
}

impl HierarchicalSuperKMeansResult {
    pub fn n_clusters(&self) -> usize {
        self.cluster_sizes.len()
    }

    pub fn n_meso(&self) -> usize {
        self.meso_offsets.len() - 1
    }

    /// Fine-centroid index range owned by meso cluster `m`.
    pub fn meso_fine_range(&self, m: usize) -> Range<usize> {
        self.meso_offsets[m]..self.meso_offsets[m + 1]
    }
}

struct ClusterOutput {
    centroids: Vec<f32>,
    sizes: Vec<u32>,
    meso_centroids: Vec<f32>,
    meso_offsets: Vec<usize>,
}

impl HierarchicalSuperKMeans {
    /// Build a trainer with [`HierarchicalSuperKMeansConfig::default`], which
    /// computes on the calling thread.
    pub fn new(dimensionality: usize) -> Self {
        Self::with_config(dimensionality, HierarchicalSuperKMeansConfig::default())
    }

    /// Build a trainer for `dimensionality`-dimensional vectors.
    ///
    /// # Panics
    ///
    /// Panics if `target_leaf_size`, `iters_meso`, or `iters_fine` is zero, or
    /// as [`SuperKMeans::with_config`] does.
    pub fn with_config(dimensionality: usize, config: HierarchicalSuperKMeansConfig) -> Self {
        assert!(
            config.target_leaf_size >= 1,
            "target_leaf_size must be positive"
        );
        assert!(config.iters_meso > 0, "iters_meso must be positive");
        assert!(config.iters_fine > 0, "iters_fine must be positive");

        Self {
            skm: SuperKMeans::with_pruning_threshold(
                dimensionality,
                config.base,
                HIERARCHICAL_PRUNER_INITIAL_THRESHOLD,
            ),
            target_leaf_size: config.target_leaf_size,
            iters_meso: config.iters_meso,
            iters_fine: config.iters_fine,
        }
    }

    /// Cluster one contiguous sample into fine clusters.
    ///
    /// A borrowed [`Matrix`] is left unchanged. An owned [`Vectors`](crate::Vectors)
    /// is rotated in place.
    ///
    /// # Panics
    ///
    /// Panics if `data` is not one contiguous block, or the sample is empty.
    /// A scan uses [`Self::train_meso`] and [`Self::train_meso_cluster`].
    pub fn train<D: Dataset + ?Sized>(&self, data: &mut D) -> HierarchicalSuperKMeansResult {
        let Some(block) = data.contiguous() else {
            panic!(
                "hierarchical train needs one contiguous block; stream with train_meso and train_meso_cluster"
            );
        };
        self.with_rows(block, |rows, scratch, exec| {
            let mut iteration_stats = HierarchicalSuperKMeansIterationStats::default();
            let output = self.cluster(rows, scratch, &mut iteration_stats, exec);

            if self.skm.config().verbose {
                println!(
                    "HierarchicalSuperKMeans: n_clusters={}, target_leaf_size={}",
                    output.sizes.len(),
                    self.target_leaf_size
                );
            }

            HierarchicalSuperKMeansResult {
                centroids: self.skm.output_centroids(output.centroids, exec),
                cluster_sizes: output.sizes,
                meso_centroids: self.skm.output_centroids(output.meso_centroids, exec),
                meso_offsets: output.meso_offsets,
                iteration_stats,
            }
        })
    }

    /// Run `body` where the model computes, over the block's rows in the
    /// pruning domain, with their norms and input positions.
    fn with_rows<R: Send>(
        &self,
        block: Contiguous<'_>,
        body: impl FnOnce(&mut Subset<'_>, &mut PartitionScratch, Exec) -> R + Send,
    ) -> R {
        let d = self.skm.d();
        let n = block.as_matrix().n();
        self.skm.expect_d(block.as_matrix().d());
        assert!(n > 0, "n must be positive");
        assert!(u32::try_from(n).is_ok(), "n must fit in u32");

        self.skm.compute(|exec| {
            self.skm.with_rotated(block, exec, |data| {
                let mut norms = squared_norms(data, n, d, exec);
                let mut ids: Vec<u32> = (0..n as u32).collect();
                let mut rows = Subset {
                    data,
                    norms: &mut norms,
                    ids: &mut ids,
                };
                body(&mut rows, &mut PartitionScratch::new(n, d), exec)
            })
        })
    }

    /// Assign each vector to its nearest centroid, returning one index per vector.
    ///
    /// Pass the centroids returned by [`Self::train`] to get fine-cluster indices.
    pub fn assign(&self, vectors: Matrix<'_>, centroids: Matrix<'_>) -> Vec<u32> {
        self.skm.assign(vectors, centroids)
    }

    /// Assign each vector to its nearest centroid and to a SOAR secondary,
    /// as [`SuperKMeans::assign_soar`].
    pub fn assign_soar(
        &self,
        vectors: Matrix<'_>,
        centroids: Matrix<'_>,
        lambda: f32,
    ) -> (Vec<u32>, Vec<u32>) {
        self.skm.assign_soar(vectors, centroids, lambda)
    }

    /// Assign each vector to a fine centroid from `trained` using `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `vectors.d()` differs from this model, `trained` has invalid
    /// routing metadata, or `mode` is [`AssignmentMode::Approximate`] with
    /// `meso_probe_fraction` outside `(0.0, 1.0]`.
    pub fn assign_with_mode(
        &self,
        vectors: Matrix<'_>,
        trained: &HierarchicalSuperKMeansResult,
        mode: AssignmentMode,
    ) -> Vec<u32> {
        let d = self.skm.d();
        self.skm.expect_d(vectors.d());
        let n_fine = trained.n_clusters();
        let n_meso = trained.n_meso();
        let fine = Matrix::new(&trained.centroids, n_fine, d);
        let meso = Matrix::new(&trained.meso_centroids, n_meso, d);
        validate_routing_tree(meso, fine, &trained.meso_offsets);
        self.skm.compute(|exec| {
            let norms_x = squared_norms(vectors.as_slice(), vectors.n(), d, exec);
            let norms_fine = squared_norms(fine.as_slice(), n_fine, d, exec);
            match mode {
                AssignmentMode::Exact => {
                    let mut out = vec![0_u32; vectors.n()];
                    let mut distances = vec![0.0_f32; vectors.n()];
                    batch::find_nearest_neighbor(
                        vectors.as_slice(),
                        fine.as_slice(),
                        vectors.n(),
                        n_fine,
                        d,
                        &norms_x,
                        &norms_fine,
                        &mut out,
                        &mut distances,
                        &mut Vec::new(),
                        exec,
                    );
                    out
                }
                AssignmentMode::Approximate {
                    meso_probe_fraction,
                } => {
                    let meso_probes = resolve_meso_probes(meso_probe_fraction, n_meso);
                    let norms_meso = squared_norms(meso.as_slice(), n_meso, d, exec);
                    let mut out = vec![0_u32; vectors.n()];
                    batch::find_nearest_neighbor_routed(
                        vectors.as_slice(),
                        meso.as_slice(),
                        fine.as_slice(),
                        &trained.meso_offsets,
                        vectors.n(),
                        n_meso,
                        n_fine,
                        d,
                        &norms_x,
                        &norms_meso,
                        &norms_fine,
                        meso_probes,
                        &mut out,
                        exec,
                    );
                    out
                }
            }
        })
    }

    /// Assign each vector to a primary fine centroid and up to `replicas - 1`
    /// distinct SOAR secondaries from `trained` using `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `vectors.d()` differs from this model, `replicas == 0`,
    /// `trained` has invalid routing metadata, or `mode` is
    /// [`AssignmentMode::Approximate`] with `meso_probe_fraction` outside
    /// `(0.0, 1.0]`.
    pub fn assign_soar_with_mode(
        &self,
        vectors: Matrix<'_>,
        trained: &HierarchicalSuperKMeansResult,
        mode: AssignmentMode,
        lambda: f32,
        replicas: usize,
        candidates: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        assert!(replicas > 0, "replicas must be positive");
        let d = self.skm.d();
        self.skm.expect_d(vectors.d());
        let n_fine = trained.n_clusters();
        let n_meso = trained.n_meso();
        let fine = Matrix::new(&trained.centroids, n_fine, d);
        let meso = Matrix::new(&trained.meso_centroids, n_meso, d);
        validate_routing_tree(meso, fine, &trained.meso_offsets);
        self.skm.compute(|exec| {
            let norms_x = squared_norms(vectors.as_slice(), vectors.n(), d, exec);
            let norms_fine = squared_norms(fine.as_slice(), n_fine, d, exec);
            let mut primary = vec![0_u32; vectors.n()];
            let mut secondary = vec![u32::MAX; vectors.n() * (replicas - 1)];
            match mode {
                AssignmentMode::Exact => {
                    if replicas < 2 || n_fine < 2 {
                        let mut distances = vec![0.0_f32; vectors.n()];
                        batch::find_nearest_neighbor(
                            vectors.as_slice(),
                            fine.as_slice(),
                            vectors.n(),
                            n_fine,
                            d,
                            &norms_x,
                            &norms_fine,
                            &mut primary,
                            &mut distances,
                            &mut Vec::new(),
                            exec,
                        );
                    } else {
                        batch::find_soar_replica_assignments_shortlist(
                            vectors.as_slice(),
                            fine.as_slice(),
                            vectors.n(),
                            n_fine,
                            d,
                            &norms_x,
                            &norms_fine,
                            lambda,
                            replicas,
                            candidates,
                            &mut primary,
                            &mut secondary,
                            exec,
                        );
                    }
                }
                AssignmentMode::Approximate {
                    meso_probe_fraction,
                } => {
                    let meso_probes = resolve_meso_probes(meso_probe_fraction, n_meso);
                    let norms_meso = squared_norms(meso.as_slice(), n_meso, d, exec);
                    batch::find_soar_replica_assignments_routed(
                        vectors.as_slice(),
                        meso.as_slice(),
                        fine.as_slice(),
                        &trained.meso_offsets,
                        vectors.n(),
                        n_meso,
                        n_fine,
                        d,
                        &norms_x,
                        &norms_meso,
                        &norms_fine,
                        meso_probes,
                        lambda,
                        replicas,
                        candidates,
                        &mut primary,
                        &mut secondary,
                        exec,
                    );
                }
            }
            (primary, secondary)
        })
    }

    /// Streaming meso step: cluster the `n` rows `data` scans into
    /// \(\lceil\sqrt{K}\rceil\) meso clusters without holding them in memory,
    /// and group their scan positions by meso cluster.
    ///
    /// Takes one pass to pick the starting centroids and one per meso
    /// iteration ([`HierarchicalSuperKMeansConfig::iters_meso`]); none when
    /// all `n` rows fit in one leaf. Feed each meso cluster's rows to
    /// [`Self::train_meso_cluster`] to finish the clustering.
    ///
    /// # Errors
    ///
    /// Returns the first error [`Dataset::for_each_batch`] fails with.
    ///
    /// # Panics
    ///
    /// Panics if `n` is zero or exceeds `u32::MAX`, or if a pass yields other
    /// than `n` rows.
    pub fn train_meso<D: Dataset + ?Sized>(
        &self,
        data: &mut D,
        n: usize,
    ) -> Result<MesoPartition, D::Error> {
        assert!(n > 0, "n must be positive");
        assert!(u32::try_from(n).is_ok(), "n must fit in u32");

        let k_meso = self.meso_clusters(n);
        if k_meso < 2 {
            return Ok(MesoPartition {
                offsets: vec![0, n],
                rows: (0..n as u32).collect(),
                stats: Vec::new(),
            });
        }

        // Assignments are invariant under the pruner's rotation, and this run
        // only keeps them. Each Lloyd pass otherwise rotates every batch with
        // a d×d GEMM, so skip it unless pruning, the only consumer of the
        // rotated basis, can engage.
        let rotate = self.skm.rotates() && self.skm.can_prune(k_meso);
        let run = self
            .skm
            .train_stream(data, k_meso, self.iters_meso, rotate)?;
        assert_eq!(run.n, n, "dataset yielded {} rows, expected {n}", run.n);

        let (mut offsets, rows) = group_by_assignment(&run.assignments, k_meso);
        // The clustering collapsed onto one cluster; bisect so no meso
        // cluster has to hold every row.
        if offsets.len() < 3 {
            offsets = vec![0, n / 2, n];
        }
        Ok(MesoPartition {
            offsets,
            rows,
            stats: run.stats,
        })
    }

    /// Split one contiguous meso cluster into leaves of at most `target_leaf_size` rows.
    ///
    /// A borrowed block is left unchanged, so the caller can write the original
    /// vectors out in [`FineClusters::order`]. An owned [`Vectors`](crate::Vectors)
    /// is rotated in place. Separate meso clusters can be trained in parallel.
    ///
    /// # Panics
    ///
    /// Panics if `data` is not one contiguous block, or the block is empty.
    pub fn train_meso_cluster<D: Dataset + ?Sized>(&self, data: &mut D) -> FineClusters {
        let Some(block) = data.contiguous() else {
            panic!(
                "train_meso_cluster needs one contiguous block; stream the meso split with train_meso"
            );
        };
        self.with_rows(block, |rows, scratch, exec| {
            let n = rows.len();
            let meso_centroid = self.leaf_centroid(rows.data, n);
            let meso = Child {
                range: 0..n,
                centroid: meso_centroid.clone(),
                depth: 0,
            };

            let mut stats = HierarchicalSuperKMeansIterationStats::default();
            let mut centroids = Vec::new();
            let mut sizes = Vec::new();
            self.split_to_leaves(
                rows,
                meso,
                scratch,
                &mut stats,
                &mut centroids,
                &mut sizes,
                exec,
            );

            let mut offsets = Vec::with_capacity(sizes.len() + 1);
            offsets.push(0);
            for &size in &sizes {
                offsets.push(offsets.last().unwrap() + size as usize);
            }
            FineClusters {
                meso_centroid: self.skm.output_centroids(meso_centroid, exec),
                centroids: self.skm.output_centroids(centroids, exec),
                offsets,
                order: rows.ids.to_vec(),
                stats: stats.local_runs,
            }
        })
    }

    fn cluster(
        &self,
        rows: &mut Subset<'_>,
        scratch: &mut PartitionScratch,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> ClusterOutput {
        assert!(rows.len() > 0, "cluster requires a non-empty sample");
        let mut centroids = Vec::new();
        let mut sizes = Vec::new();
        let meso_children = self.split_meso(rows, scratch, stats, exec);
        stats.meso_clusters = meso_children.len();
        let mut meso_centroids = Vec::with_capacity(meso_children.len() * self.skm.d());
        let mut meso_offsets = Vec::with_capacity(meso_children.len() + 1);
        meso_offsets.push(0);
        for meso in meso_children {
            meso_centroids.extend_from_slice(&meso.centroid);
            self.split_to_leaves(rows, meso, scratch, stats, &mut centroids, &mut sizes, exec);
            meso_offsets.push(sizes.len());
        }
        ClusterOutput {
            centroids,
            sizes,
            meso_centroids,
            meso_offsets,
        }
    }

    /// The \(\lceil\sqrt{K}\rceil\) meso split of every row in `rows`.
    ///
    /// A sample that already fits in one leaf comes back as a single meso
    /// cluster covering all of it.
    fn split_meso(
        &self,
        rows: &mut Subset<'_>,
        scratch: &mut PartitionScratch,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> Vec<Child> {
        let n = rows.len();
        let k_meso = self.meso_clusters(n);
        if k_meso < 2 {
            return vec![Child {
                range: 0..n,
                centroid: self.leaf_centroid(rows.data, n),
                depth: 0,
            }];
        }
        self.split_node(rows, 0..n, k_meso, self.iters_meso, 0, scratch, stats, exec)
    }

    /// Split `meso` until every leaf has at most `target_leaf_size` rows, appending
    /// each leaf's centroid and size in row order, so the sizes' running sum
    /// gives each leaf's row range.
    fn split_to_leaves(
        &self,
        rows: &mut Subset<'_>,
        meso: Child,
        scratch: &mut PartitionScratch,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        centroids: &mut Vec<f32>,
        sizes: &mut Vec<u32>,
        exec: Exec,
    ) {
        let mut leaves = Vec::new();
        let mut queue = VecDeque::from([meso]);
        while let Some(node) = queue.pop_front() {
            let k = self.fine_clusters(node.range.len());
            if k < 2 {
                if node.depth == 1 {
                    stats.first_fine_leaves += 1;
                }
                leaves.push(node);
                continue;
            }
            if node.depth == 0 {
                stats.first_fine_splits += 1;
                stats.first_fine_clusters_requested += k;
            } else {
                stats.resplit_nodes += 1;
            }
            let children = self.split_node(
                rows,
                node.range,
                k,
                self.iters_fine,
                node.depth + 1,
                scratch,
                stats,
                exec,
            );
            if node.depth > 0 {
                stats.resplit_children += children.len();
            }
            queue.extend(children);
        }

        // The queue finishes small children before their larger siblings'
        // descendants, so leaves come off it out of row order.
        leaves.sort_unstable_by_key(|leaf| leaf.range.start);
        for leaf in leaves {
            sizes.push(leaf.range.len() as u32);
            centroids.extend(leaf.centroid);
        }
    }

    /// Cluster `range` into `k` groups and permute its rows so each group is
    /// contiguous. Returns the non-empty groups.
    #[allow(clippy::too_many_arguments)]
    fn split_node(
        &self,
        rows: &mut Subset<'_>,
        range: Range<usize>,
        k: usize,
        iters: u32,
        child_depth: usize,
        scratch: &mut PartitionScratch,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> Vec<Child> {
        let d = self.skm.d();
        let mut node = rows.slice(range.clone());
        let run = self
            .skm
            .train_rotated(node.data, node.norms, k, iters, exec);
        stats.local_runs.extend(run.stats);
        let split_centroids = run.horizontal_centroids;
        let (offsets, repaired) = partition_and_repair(&mut node, &run.assignments, k, scratch);
        if repaired {
            stats.bisected_nodes += 1;
        }

        offsets
            .windows(2)
            .enumerate()
            .filter(|(_, bounds)| bounds[1] > bounds[0])
            .map(|(cluster, bounds)| {
                let (start, end) = (bounds[0], bounds[1]);
                let centroid = if repaired {
                    self.leaf_centroid(&node.data[start * d..end * d], end - start)
                } else {
                    split_centroids[cluster * d..(cluster + 1) * d].to_vec()
                };
                Child {
                    range: range.start + start..range.start + end,
                    centroid,
                    depth: child_depth,
                }
            })
            .collect()
    }

    /// How many meso clusters a sample of `n` points should start with.
    ///
    /// `⌈√K⌉` with `K = ⌈n / target_leaf_size⌉`.
    /// Returns `0` when the sample already fits in one cluster.
    fn meso_clusters(&self, n: usize) -> usize {
        let target = n.div_ceil(self.target_leaf_size);
        if target < 2 {
            return 0;
        }
        let meso = (target as f64).sqrt().ceil() as usize;
        meso.clamp(2, target)
    }

    /// How many clusters a later split of `n_sub` points should request.
    ///
    /// `⌈n_sub / target_leaf_size⌉`. Returns `0` when the subset already fits
    /// in one cluster.
    fn fine_clusters(&self, n_sub: usize) -> usize {
        let k = n_sub.div_ceil(self.target_leaf_size);
        if k < 2 { 0 } else { k }
    }

    /// Mean of `data`, on the unit sphere when angular distance is on.
    ///
    /// A split that actually runs k-means normalizes its centroids itself.
    /// A group that already fits in one leaf, or a bisect after a collapsed
    /// split, never gets there, so the mean has to be normalized here.
    fn leaf_centroid(&self, data: &[f32], n: usize) -> Vec<f32> {
        let d = self.skm.d();
        let mut centroid = mean_rows(data, n, d);
        if self.skm.config().angular {
            normalize_rows_l2_sequential(&mut centroid, 1, d);
        }
        centroid
    }
}

fn validate_routing_tree(meso: Matrix<'_>, fine: Matrix<'_>, meso_offsets: &[usize]) {
    assert_eq!(
        meso.d(),
        fine.d(),
        "meso centroids dimensionality {} does not match fine centroids ({})",
        meso.d(),
        fine.d()
    );
    assert_eq!(
        meso_offsets.len(),
        meso.n() + 1,
        "meso_offsets length {} must equal n_meso + 1 ({})",
        meso_offsets.len(),
        meso.n() + 1
    );
    assert_eq!(meso_offsets[0], 0, "meso_offsets must start at 0");
    assert!(
        meso_offsets.windows(2).all(|w| w[0] <= w[1]),
        "meso_offsets must be non-decreasing"
    );
    assert_eq!(
        *meso_offsets.last().unwrap(),
        fine.n(),
        "meso_offsets must end at fine_centroids.n() ({})",
        fine.n()
    );
}

/// Reusable assigner over a two-level meso-to-fine centroid hierarchy.
///
/// Precomputes meso and fine centroid norms once so any number of vector
/// batches can be assigned with either [`AssignmentMode::Exact`] or
/// [`AssignmentMode::Approximate`].
///
/// Like [`assign`](crate::assign) and [`SoarAssigner`](crate::SoarAssigner), it
/// runs on the calling thread, or across the Rayon pool that thread is in.
pub struct HierarchicalAssigner<'a> {
    meso_centroids: Matrix<'a>,
    fine_centroids: Matrix<'a>,
    meso_offsets: &'a [usize],
    meso_norms: Vec<f32>,
    fine_norms: Vec<f32>,
}

impl<'a> HierarchicalAssigner<'a> {
    /// Build an assigner from explicit meso centroids, fine centroids grouped
    /// by meso cluster, and `n_meso + 1` offsets into `fine_centroids`.
    ///
    /// # Panics
    ///
    /// Panics if the matrices have different dimensionality or `meso_offsets`
    /// is not a valid partition of `0..fine_centroids.n()`.
    pub fn new(
        meso_centroids: Matrix<'a>,
        fine_centroids: Matrix<'a>,
        meso_offsets: &'a [usize],
    ) -> Self {
        validate_routing_tree(meso_centroids, fine_centroids, meso_offsets);
        let d = fine_centroids.d();
        let exec = Exec::current();
        let meso_norms = squared_norms(meso_centroids.as_slice(), meso_centroids.n(), d, exec);
        let fine_norms = squared_norms(fine_centroids.as_slice(), fine_centroids.n(), d, exec);
        Self {
            meso_centroids,
            fine_centroids,
            meso_offsets,
            meso_norms,
            fine_norms,
        }
    }

    /// Build an assigner directly from a [`HierarchicalSuperKMeansResult`].
    ///
    /// # Panics
    ///
    /// Panics if `result` has no fine centroids or invalid routing metadata.
    pub fn from_result(result: &'a HierarchicalSuperKMeansResult) -> Self {
        let n_fine = result.n_clusters();
        assert!(n_fine > 0, "result must contain at least one fine centroid");
        let d = result.centroids.len() / n_fine;
        let n_meso = result.n_meso();
        Self::new(
            Matrix::new(&result.meso_centroids, n_meso, d),
            Matrix::new(&result.centroids, n_fine, d),
            &result.meso_offsets,
        )
    }

    /// Assign each vector to a fine centroid according to `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `vectors.d()` differs from the centroids or `mode` is
    /// [`AssignmentMode::Approximate`] with `meso_probe_fraction` outside
    /// `(0.0, 1.0]`.
    pub fn assign(&self, vectors: Matrix<'_>, mode: AssignmentMode) -> Vec<u32> {
        let d = self.fine_centroids.d();
        assert_eq!(
            vectors.d(),
            d,
            "vectors dimensionality {} does not match the centroids ({d})",
            vectors.d()
        );
        let exec = Exec::current();
        let n_x = vectors.n();
        let n_fine = self.fine_centroids.n();
        let n_meso = self.meso_centroids.n();
        let norms_x = squared_norms(vectors.as_slice(), n_x, d, exec);
        let mut out = vec![0_u32; n_x];
        match mode {
            AssignmentMode::Exact => {
                let mut distances = vec![0.0_f32; n_x];
                batch::find_nearest_neighbor(
                    vectors.as_slice(),
                    self.fine_centroids.as_slice(),
                    n_x,
                    n_fine,
                    d,
                    &norms_x,
                    &self.fine_norms,
                    &mut out,
                    &mut distances,
                    &mut Vec::new(),
                    exec,
                );
            }
            AssignmentMode::Approximate {
                meso_probe_fraction,
            } => {
                let meso_probes = resolve_meso_probes(meso_probe_fraction, n_meso);
                batch::find_nearest_neighbor_routed(
                    vectors.as_slice(),
                    self.meso_centroids.as_slice(),
                    self.fine_centroids.as_slice(),
                    self.meso_offsets,
                    n_x,
                    n_meso,
                    n_fine,
                    d,
                    &norms_x,
                    &self.meso_norms,
                    &self.fine_norms,
                    meso_probes,
                    &mut out,
                    exec,
                );
            }
        }
        out
    }

    /// Assign each vector to a primary fine centroid and up to `replicas - 1`
    /// distinct SOAR secondaries according to `mode`.
    ///
    /// # Panics
    ///
    /// Panics if `vectors.d()` differs from the centroids, `replicas == 0`, or
    /// `mode` is [`AssignmentMode::Approximate`] with `meso_probe_fraction`
    /// outside `(0.0, 1.0]`.
    pub fn assign_soar(
        &self,
        vectors: Matrix<'_>,
        mode: AssignmentMode,
        lambda: f32,
        replicas: usize,
        candidates: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        assert!(replicas > 0, "replicas must be positive");
        let d = self.fine_centroids.d();
        assert_eq!(
            vectors.d(),
            d,
            "vectors dimensionality {} does not match the centroids ({d})",
            vectors.d()
        );
        let exec = Exec::current();
        let n_x = vectors.n();
        let n_fine = self.fine_centroids.n();
        let n_meso = self.meso_centroids.n();
        let norms_x = squared_norms(vectors.as_slice(), n_x, d, exec);
        let mut primary = vec![0_u32; n_x];
        let mut secondary = vec![u32::MAX; n_x * (replicas - 1)];
        match mode {
            AssignmentMode::Exact => {
                if replicas < 2 || n_fine < 2 {
                    let mut distances = vec![0.0_f32; n_x];
                    batch::find_nearest_neighbor(
                        vectors.as_slice(),
                        self.fine_centroids.as_slice(),
                        n_x,
                        n_fine,
                        d,
                        &norms_x,
                        &self.fine_norms,
                        &mut primary,
                        &mut distances,
                        &mut Vec::new(),
                        exec,
                    );
                } else {
                    batch::find_soar_replica_assignments_shortlist(
                        vectors.as_slice(),
                        self.fine_centroids.as_slice(),
                        n_x,
                        n_fine,
                        d,
                        &norms_x,
                        &self.fine_norms,
                        lambda,
                        replicas,
                        candidates,
                        &mut primary,
                        &mut secondary,
                        exec,
                    );
                }
            }
            AssignmentMode::Approximate {
                meso_probe_fraction,
            } => {
                let meso_probes = resolve_meso_probes(meso_probe_fraction, n_meso);
                batch::find_soar_replica_assignments_routed(
                    vectors.as_slice(),
                    self.meso_centroids.as_slice(),
                    self.fine_centroids.as_slice(),
                    self.meso_offsets,
                    n_x,
                    n_meso,
                    n_fine,
                    d,
                    &norms_x,
                    &self.meso_norms,
                    &self.fine_norms,
                    meso_probes,
                    lambda,
                    replicas,
                    candidates,
                    &mut primary,
                    &mut secondary,
                    exec,
                );
            }
        }
        (primary, secondary)
    }
}

/// Mean of `n` contiguous row-major vectors of length `d`.
fn mean_rows(data: &[f32], n: usize, d: usize) -> Vec<f32> {
    debug_assert_eq!(data.len(), n * d);
    let mut centroid = vec![0.0_f32; d];
    for row in data.chunks_exact(d) {
        for (acc, v) in centroid.iter_mut().zip(row) {
            *acc += v;
        }
    }
    let inv = 1.0 / n as f32;
    for v in &mut centroid {
        *v *= inv;
    }
    centroid
}

/// Stable counting sort of the positions `0..assignments.len()` by cluster.
///
/// Returns the boundaries of the non-empty clusters and the grouped
/// positions, ascending within each cluster.
fn group_by_assignment(assignments: &[u32], k: usize) -> (Vec<usize>, Vec<u32>) {
    let mut next = vec![0_usize; k];
    for &c in assignments {
        next[c as usize] += 1;
    }
    let mut offsets = vec![0_usize];
    let mut total = 0;
    for slot in &mut next {
        let count = *slot;
        *slot = total;
        total += count;
        if count > 0 {
            offsets.push(total);
        }
    }
    let mut rows = vec![0_u32; assignments.len()];
    for (row, &c) in assignments.iter().enumerate() {
        rows[next[c as usize]] = row as u32;
        next[c as usize] += 1;
    }
    (offsets, rows)
}

/// Partition `rows` by `assignments`. If the clustering collapsed to fewer
/// than two non-empty groups, bisect instead and report `repaired = true`.
fn partition_and_repair(
    rows: &mut Subset<'_>,
    assignments: &[u32],
    k: usize,
    scratch: &mut PartitionScratch,
) -> (Vec<usize>, bool) {
    let n_sub = rows.len();
    let offsets = rows.partition(assignments, k, scratch);

    // The clustering collapsed onto one cluster; bisect so the
    // target_leaf_size split loop keeps making progress.
    if offsets.windows(2).filter(|b| b[1] > b[0]).count() < 2 {
        return (vec![0, (n_sub / 2).clamp(1, n_sub - 1), n_sub], true);
    }
    (offsets, false)
}

/// The contiguous block of training rows one split owns.
///
/// `data`, `norms` and `ids` are parallel — row `i` of `data` has norm
/// `norms[i]` and started out as input row `ids[i]` — and
/// [`Subset::partition`] permutes them together so a split can hand each
/// child a contiguous sub-range.
struct Subset<'a> {
    /// Row-major vectors, `n * d` floats.
    data: &'a mut [f32],
    /// Squared L2 norm of each row.
    norms: &'a mut [f32],
    /// Input position of each row.
    ids: &'a mut [u32],
}

impl Subset<'_> {
    /// Number of rows. Never zero — a split always owns at least one point.
    fn len(&self) -> usize {
        self.norms.len()
    }

    fn dim(&self) -> usize {
        self.data.len() / self.len()
    }

    /// The rows in `range`, reborrowed as their own subset.
    fn slice(&mut self, range: Range<usize>) -> Subset<'_> {
        let d = self.dim();
        Subset {
            data: &mut self.data[range.start * d..range.end * d],
            norms: &mut self.norms[range.clone()],
            ids: &mut self.ids[range],
        }
    }

    /// Group rows by their entry in `assignments`, in place, returning the
    /// `k + 1` offsets that delimit the clusters.
    ///
    /// Every row moves at most once: the assignment is inverted into a
    /// permutation, which is applied by rotating each of its cycles through a
    /// single held-out row. Rows keep their relative order within a cluster,
    /// which is what makes the clustering reproducible.
    fn partition(
        &mut self,
        assignments: &[u32],
        k: usize,
        scratch: &mut PartitionScratch,
    ) -> Vec<usize> {
        let (n, d) = (self.len(), self.dim());
        debug_assert_eq!(assignments.len(), n);

        let mut offsets = vec![0_usize; k + 1];
        for &c in assignments {
            offsets[c as usize + 1] += 1;
        }
        for c in 0..k {
            offsets[c + 1] += offsets[c];
        }

        let cursor = &mut scratch.cursor;
        cursor.clear();
        cursor.extend(offsets[..k].iter().map(|&o| o as u32));
        let dest = &mut scratch.dest[..n];
        for (row, &c) in assignments.iter().enumerate() {
            dest[row] = cursor[c as usize];
            cursor[c as usize] += 1;
        }

        let visited = &mut scratch.visited[..n];
        visited.fill(false);
        let held = &mut scratch.row[..d];
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            if dest[start] as usize == start {
                continue;
            }

            held.copy_from_slice(&self.data[start * d..(start + 1) * d]);
            let mut held_norm = self.norms[start];
            let mut held_id = self.ids[start];
            // Walk the cycle, leaving each row at its destination and picking up
            // whatever it displaced, until the chain closes back on `start`.
            let mut cur = start;
            loop {
                let next = dest[cur] as usize;
                if next == start {
                    break;
                }
                visited[next] = true;
                held.swap_with_slice(&mut self.data[next * d..(next + 1) * d]);
                std::mem::swap(&mut held_norm, &mut self.norms[next]);
                std::mem::swap(&mut held_id, &mut self.ids[next]);
                cur = next;
            }
            self.data[start * d..(start + 1) * d].copy_from_slice(held);
            self.norms[start] = held_norm;
            self.ids[start] = held_id;
        }

        offsets
    }
}

/// Buffers shared by every in-place partition.
///
/// One set sized for the full sample suffices: only one partition runs at a time.
struct PartitionScratch {
    /// Destination row of each row, i.e. the permutation being applied.
    dest: Vec<u32>,
    /// Next free row of each cluster while inverting the assignment.
    cursor: Vec<u32>,
    /// Cycle bookkeeping for the permutation.
    visited: Vec<bool>,
    /// The row held out while a cycle rotates.
    row: Vec<f32>,
}

impl PartitionScratch {
    fn new(n: usize, d: usize) -> Self {
        Self {
            dest: vec![0_u32; n],
            cursor: Vec::new(),
            visited: vec![false; n],
            row: vec![0.0_f32; d],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::make_blobs;
    use crate::{IterDataset, Parallelism};

    fn assert_close(got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!((g - e).abs() < 1e-4, "index {i}: {g} vs {e}");
        }
    }

    /// Default config with only the target leaf size overridden.
    fn config(target_leaf_size: usize) -> HierarchicalSuperKMeansConfig {
        HierarchicalSuperKMeansConfig {
            target_leaf_size,
            ..Default::default()
        }
    }

    fn train(
        n: usize,
        d: usize,
        cfg: HierarchicalSuperKMeansConfig,
    ) -> HierarchicalSuperKMeansResult {
        let data = make_blobs(n, d, 8, true, 1.0, 5.0, 42);
        HierarchicalSuperKMeans::with_config(d, cfg).train(&mut Matrix::new(&data, n, d))
    }

    #[test]
    fn the_base_config_says_where_the_model_computes() {
        let pool_size = |kmeans: &HierarchicalSuperKMeans| {
            kmeans.skm.compute(|exec| {
                let pool_size = rayon::current_thread_index().map(|_| rayon::current_num_threads());
                (exec, pool_size)
            })
        };
        assert_eq!(
            pool_size(&HierarchicalSuperKMeans::new(8)),
            (Exec::Sequential, None)
        );

        let mut cfg = config(50);
        cfg.base.parallelism = Parallelism::threads(3);
        assert_eq!(
            pool_size(&HierarchicalSuperKMeans::with_config(8, cfg)),
            (Exec::Parallel, Some(3))
        );
    }

    #[test]
    fn meso_split_is_sqrt_of_the_target_leaf_count() {
        let kmeans = HierarchicalSuperKMeans::with_config(4, config(100));
        // K = ceil(10_000 / 100) = 100, sqrt = 10.
        assert_eq!(kmeans.meso_clusters(10_000), 10);
        // A meso of 2_000 points asks for ceil(2_000 / 100) = 20 fine clusters.
        assert_eq!(kmeans.fine_clusters(2_000), 20);
        assert_eq!(kmeans.meso_clusters(100), 0);
        assert_eq!(kmeans.fine_clusters(100), 0);
        assert_eq!(kmeans.meso_clusters(101), 2);
        assert_eq!(kmeans.fine_clusters(101), 2);
        assert_eq!(kmeans.fine_clusters(201), 3);
    }

    /// Below the pruning cutoffs the meso run must match a streaming k-means
    /// that never rotates: same seed, same iterations, assignments identical.
    #[test]
    fn meso_skips_rotation_when_pruning_cannot_engage() {
        let (n, d) = (2_000usize, 64usize);
        let data = make_blobs(n, d, 8, true, 1.0, 10.0, 7);
        let mut cfg = config(100);
        cfg.iters_meso = 3;
        cfg.base.early_termination = false;
        cfg.base.seed = 7;

        let kmeans = HierarchicalSuperKMeans::with_config(d, cfg.clone());
        let k = kmeans.meso_clusters(n);
        assert!(k >= 2);
        assert!(!kmeans.skm.can_prune(k));

        let meso = kmeans
            .train_meso(
                &mut IterDataset::new(Matrix::new(&data, n, d).chunks(256)),
                n,
            )
            .unwrap();
        assert_eq!(meso.n_meso(), k, "meso clustering collapsed");

        let mut skm_cfg = cfg.base.clone();
        skm_cfg.iters = cfg.iters_meso;
        skm_cfg.data_already_rotated = true;
        let unrotated = SuperKMeans::with_config(d, skm_cfg)
            .train(
                &mut IterDataset::new(Matrix::new(&data, n, d).chunks(256)),
                k,
            )
            .unwrap();

        let mut from_meso = vec![0_u32; n];
        for m in 0..meso.n_meso() {
            for &row in meso.meso_rows(m) {
                from_meso[row as usize] = m as u32;
            }
        }
        assert_eq!(from_meso, unrotated.assignments);
    }

    /// A group that never runs k-means still has to land on the unit sphere.
    /// In-memory training normalizes inside `consolidate_centroids`; the
    /// streaming fine step used to emit the raw mean.
    #[test]
    fn angular_leaf_centroids_are_unit_vectors() {
        let d = 2usize;
        let n = 300usize;
        let mut data = vec![0.0_f32; n * d];
        for i in 0..150 {
            data[i * d] = 10.0;
        }
        for i in 150..n {
            data[i * d + 1] = 1.0;
        }

        let mut cfg = config(200);
        cfg.base.angular = true;
        let kmeans = HierarchicalSuperKMeans::with_config(d, cfg.clone());

        let left = kmeans.train_meso_cluster(&mut Matrix::new(&data[..150 * d], 150, d));
        let right = kmeans.train_meso_cluster(&mut Matrix::new(&data[150 * d..], 150, d));
        assert_eq!(left.n_fine(), 1);
        assert_eq!(right.n_fine(), 1);
        assert_close(&left.centroids, &[1.0, 0.0]);
        assert_close(&right.centroids, &[0.0, 1.0]);

        // The whole sample fits in one leaf, so this mean never sees k-means.
        let mut one_leaf = cfg.clone();
        one_leaf.target_leaf_size = n;
        let trained =
            HierarchicalSuperKMeans::with_config(d, one_leaf).train(&mut Matrix::new(&data, n, d));
        assert_eq!(trained.n_clusters(), 1);
        let scale = (5.0_f32 * 5.0 + 0.5 * 0.5).sqrt();
        assert_close(&trained.centroids, &[5.0 / scale, 0.5 / scale]);

        let centroids = kmeans.train(&mut Matrix::new(&data, n, d)).centroids;
        assert_eq!(centroids.len(), 2 * d);
        let mut rows: Vec<[f32; 2]> = centroids.chunks_exact(d).map(|c| [c[0], c[1]]).collect();
        rows.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
        assert_close(&rows[0], &[0.0, 1.0]);
        assert_close(&rows[1], &[1.0, 0.0]);
    }

    #[test]
    fn cluster_sizes_cover_the_sample_and_respect_the_cap() {
        let mut cfg = config(32);
        cfg.iters_meso = 3;
        cfg.iters_fine = 4;
        cfg.base.early_termination = false;

        let n = 500usize;
        let trained = train(n, 16, cfg);
        let limit = 32;

        assert!(trained.n_clusters() >= 2);
        assert_eq!(trained.cluster_sizes.len(), trained.n_clusters());
        let total: u32 = trained.cluster_sizes.iter().sum();
        assert_eq!(total as usize, n);
        assert!(
            trained
                .cluster_sizes
                .iter()
                .all(|&s| s > 0 && s as usize <= limit)
        );
    }

    /// The fine pass has to run: stopping after the meso split would leave
    /// clusters far above the split threshold, and the cluster count well below
    /// `n / target_leaf_size`.
    #[test]
    fn fine_pass_runs_on_oversized_meso_clusters() {
        let (n, target_leaf_size) = (10_000usize, 100usize);
        let trained = train(n, 16, config(target_leaf_size));

        assert!(
            trained.n_clusters() >= n.div_ceil(target_leaf_size),
            "stopping after the meso split cannot cover {n} points with {} clusters",
            trained.n_clusters()
        );
        assert!(
            trained
                .cluster_sizes
                .iter()
                .all(|&s| s as usize <= target_leaf_size)
        );
    }

    /// Evenly sized clusters have to fall out of the split loop rather than an
    /// explicit penalty. Coefficient of variation over cluster sizes measures
    /// it: 0 is perfectly even, 1.0 means the spread is as large as the mean.
    #[test]
    fn cluster_sizes_stay_balanced() {
        let (n, d, target_leaf_size) = (20_000usize, 32usize, 100usize);
        let data = make_blobs(n, d, 40, true, 1.0, 10.0, 7);

        let trained = HierarchicalSuperKMeans::with_config(d, config(target_leaf_size))
            .train(&mut Matrix::new(&data, n, d));

        let sizes: Vec<f64> = trained.cluster_sizes.iter().map(|&s| s as f64).collect();
        let mean = sizes.iter().sum::<f64>() / sizes.len() as f64;
        let var = sizes.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / sizes.len() as f64;
        let cv = var.sqrt() / mean;

        assert!(
            cv < 0.6,
            "cluster sizes too uneven: cv={cv:.3} over {} clusters (mean={mean:.1})",
            sizes.len()
        );
    }

    /// Stats of the last pass of each local k-means run; `iteration` restarts
    /// at 1 with every run.
    fn final_passes(
        runs: &[SuperKMeansIterationStats],
    ) -> impl Iterator<Item = &SuperKMeansIterationStats> {
        runs.iter()
            .enumerate()
            .filter(|&(i, _)| runs.get(i + 1).is_none_or(|next| next.iteration == 1))
            .map(|(_, pass)| pass)
    }

    /// Reviving a small cluster overwrites its centroid with a copy of the
    /// donor's, but its rows only move once the next E-step runs. An early
    /// stop on that pass would emit a leaf whose centroid sits in the donor's
    /// region instead of among its own members.
    #[test]
    fn early_stop_never_ends_a_run_on_a_small_cluster_revival() {
        let (n, d, iters_fine) = (20_000usize, 32usize, 10u32);
        let data = make_blobs(n, d, 400, true, 1.0, 10.0, 3);
        let mut cfg = config(32);
        cfg.iters_fine = iters_fine;
        cfg.base.seed = 3;
        assert!(cfg.base.early_termination && cfg.base.use_aggressive_split);

        let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
        let fine = kmeans.train_meso_cluster(&mut Matrix::new(&data, n, d));

        // The fixture has to reach the case: runs revive small clusters, and
        // runs stop before their last configured pass.
        assert!(fine.stats.iter().any(|pass| pass.small_revived > 0));
        assert!(final_passes(&fine.stats).any(|pass| pass.iteration < iters_fine as usize));
        for pass in final_passes(&fine.stats) {
            assert_eq!(
                pass.small_revived, 0,
                "a run of {} clusters ended on pass {} having just revived small clusters",
                pass.n_clusters, pass.iteration
            );
        }

        // Every leaf centroid is the mean of the rows it was emitted with.
        // Reviving an empty cluster nudges its donor by a factor of 1 ± 1/1024
        // per coordinate, far inside the tolerance on unit-norm data.
        for c in 0..fine.n_fine() {
            let members = fine.members(c);
            let mut mean = vec![0.0_f64; d];
            for &row in members {
                let row = row as usize;
                for (m, &x) in mean.iter_mut().zip(&data[row * d..(row + 1) * d]) {
                    *m += x as f64;
                }
            }
            let dist2: f64 = mean
                .iter()
                .zip(&fine.centroids[c * d..(c + 1) * d])
                .map(|(m, &x)| (m / members.len() as f64 - x as f64).powi(2))
                .sum();
            assert!(
                dist2 < 1e-4,
                "leaf {c} ({} rows): centroid is {dist2:.4} (squared) from its members' mean",
                members.len()
            );
        }
    }

    /// One iteration per split is a valid, if crude, setting.
    #[test]
    fn one_iteration_per_split_is_allowed() {
        let mut cfg = config(32);
        cfg.iters_meso = 1;
        cfg.iters_fine = 1;
        let trained = train(200, 8, cfg);
        assert!(trained.n_clusters() >= 200usize.div_ceil(32));
    }

    /// Centroids have to be informative. Unit-norm points average a squared
    /// distance near 1.0 from an uninformative centroid, so nearest-centroid
    /// distortion near that means the splits are partitioning by something
    /// other than distance — which is exactly what an ill-scaled balance
    /// penalty did.
    #[test]
    fn centroids_carry_information() {
        let (n, d) = (2_000usize, 32usize);
        let data = make_blobs(n, d, 40, true, 1.0, 10.0, 3);

        let kmeans = HierarchicalSuperKMeans::with_config(d, config(25));
        let trained = kmeans.train(&mut Matrix::new(&data, n, d));
        let centroids = &trained.centroids;
        let assignments = kmeans.assign(
            Matrix::new(&data, n, d),
            Matrix::new(centroids, trained.n_clusters(), d),
        );

        let mut total = 0.0f64;
        for (i, &cluster) in assignments.iter().enumerate() {
            let c = &centroids[cluster as usize * d..(cluster as usize + 1) * d];
            let x = &data[i * d..(i + 1) * d];
            let sq: f32 = x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum();
            total += sq as f64;
        }
        let distortion = total / n as f64;

        assert!(
            distortion < 0.5,
            "distortion {distortion} means centroids carry no information"
        );
    }

    #[test]
    fn cluster_count_tracks_the_requested_granularity() {
        let (n, d, target_leaf_size) = (2_000usize, 16usize, 20usize);

        let trained = train(n, d, config(target_leaf_size));
        let ideal = n.div_ceil(target_leaf_size);

        assert!(
            trained.n_clusters() >= ideal,
            "cannot cover {n} points with {} clusters capped at {target_leaf_size}",
            trained.n_clusters()
        );
        assert!(
            trained.n_clusters() <= ideal * 2,
            "cluster count {} overshoots the {ideal} implied by target_leaf_size",
            trained.n_clusters()
        );
    }

    #[test]
    fn sample_splits_only_above_the_cap() {
        let trained = train(64, 8, config(64));
        assert_eq!(trained.n_clusters(), 1);
        assert_eq!(trained.cluster_sizes, vec![64]);

        let trained = train(65, 8, config(64));
        assert!(trained.n_clusters() >= 2);
        assert_eq!(trained.cluster_sizes.iter().sum::<u32>(), 65);
        assert!(trained.cluster_sizes.iter().all(|&size| size <= 64));
    }

    #[test]
    fn assign_maps_vectors_onto_fine_centroids() {
        let (n, d) = (400usize, 16usize);
        let data = make_blobs(n, d, 8, true, 1.0, 5.0, 42);
        let kmeans = HierarchicalSuperKMeans::with_config(d, config(32));
        let trained = kmeans.train(&mut Matrix::new(&data, n, d));

        let assignments = kmeans.assign(
            Matrix::new(&data, n, d),
            Matrix::new(&trained.centroids, trained.n_clusters(), d),
        );
        assert_eq!(assignments.len(), n);
        assert!(
            assignments
                .iter()
                .all(|&a| (a as usize) < trained.n_clusters()),
            "assignment outside the cluster range"
        );
    }

    #[test]
    fn training_is_deterministic_for_a_fixed_seed() {
        let cfg = config(32);
        let (n, d) = (300usize, 16usize);
        let data = make_blobs(n, d, 6, true, 1.0, 5.0, 11);

        let first = HierarchicalSuperKMeans::with_config(d, cfg.clone())
            .train(&mut Matrix::new(&data, n, d));
        let second =
            HierarchicalSuperKMeans::with_config(d, cfg).train(&mut Matrix::new(&data, n, d));

        assert_eq!(first.cluster_sizes, second.cluster_sizes);
        assert_eq!(first.centroids, second.centroids);
    }

    #[test]
    fn partition_groups_rows_and_keeps_the_arrays_in_lockstep() {
        let (n, d, k) = (9usize, 2usize, 3usize);
        // Row i is [i, i] with norm 2i², which ties data and norms together:
        // any row that lands with the wrong norm is visible.
        let mut data: Vec<f32> = (0..n).flat_map(|i| [i as f32, i as f32]).collect();
        let mut norms: Vec<f32> = (0..n).map(|i| 2.0 * (i * i) as f32).collect();
        let assignments: Vec<u32> = vec![2, 0, 1, 2, 0, 1, 2, 0, 1];
        let mut ids: Vec<u32> = (0..n as u32).collect();

        let mut subset = Subset {
            data: &mut data,
            norms: &mut norms,
            ids: &mut ids,
        };
        let mut scratch = PartitionScratch::new(n, d);
        let offsets = subset.partition(&assignments, k, &mut scratch);

        assert_eq!(offsets, vec![0, 3, 6, 9]);
        // Stable within-cluster order: cluster 0 ← rows 1,4,7; 1 ← 2,5,8; 2 ← 0,3,6.
        let expected_src = [1usize, 4, 7, 2, 5, 8, 0, 3, 6];
        for (row, &src) in expected_src.iter().enumerate() {
            assert_eq!(data[row * d..(row + 1) * d], [src as f32, src as f32]);
            assert_eq!(norms[row], 2.0 * (src * src) as f32);
            assert_eq!(ids[row] as usize, src);
        }
    }

    /// Rows move by rotating the permutation's cycles through a single held-out
    /// row, so a slip loses or duplicates training points rather than merely
    /// misordering them. Interleaved clusters make the cycles long, which is
    /// where such a bug shows up.
    #[test]
    fn partition_preserves_every_row_under_long_cycles() {
        let (n, d, k) = (257usize, 3usize, 5usize);
        let value = |row: usize, j: usize| (row * d + j) as f32 * 0.5;

        let mut data: Vec<f32> = (0..n)
            .flat_map(|i| (0..d).map(move |j| value(i, j)))
            .collect();
        let mut norms: Vec<f32> = (0..n)
            .map(|i| (0..d).map(|j| value(i, j) * value(i, j)).sum())
            .collect();
        let assignments: Vec<u32> = (0..n).map(|i| ((i * 7) % k) as u32).collect();
        let mut ids: Vec<u32> = (0..n as u32).collect();

        let mut subset = Subset {
            data: &mut data,
            norms: &mut norms,
            ids: &mut ids,
        };
        let mut scratch = PartitionScratch::new(n, d);
        let offsets = subset.partition(&assignments, k, &mut scratch);

        let mut seen = vec![false; n];
        for row in 0..n {
            // Recover the original row id from the encoded payload.
            let src = (data[row * d] / 0.5) as usize / d;
            assert!(!seen[src], "row {src} survived twice");
            seen[src] = true;

            for j in 0..d {
                assert_eq!(data[row * d + j], value(src, j));
            }
            let expected: f32 = (0..d).map(|j| value(src, j) * value(src, j)).sum();
            assert_eq!(norms[row], expected);
            assert_eq!(ids[row] as usize, src);

            let c = assignments[src] as usize;
            assert!(
                (offsets[c]..offsets[c + 1]).contains(&row),
                "row {src} landed outside cluster {c}"
            );
        }
        assert!(seen.iter().all(|&s| s), "the partition dropped rows");
    }

    /// Leaves come out in row order: the running sum of their sizes delimits
    /// each leaf's rows, and those rows sit close to that leaf's centroid.
    #[test]
    fn leaves_are_emitted_in_row_order() {
        let (n, d) = (3_000usize, 16usize);
        let mut data = make_blobs(n, d, 12, true, 1.0, 5.0, 5);
        let mut cfg = config(40);
        cfg.base.data_already_rotated = true;
        let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);

        let mut norms = squared_norms(&data, n, d, Exec::Sequential);
        let mut ids: Vec<u32> = (0..n as u32).collect();
        let mut rows = Subset {
            data: &mut data,
            norms: &mut norms,
            ids: &mut ids,
        };
        let mut scratch = PartitionScratch::new(n, d);
        let output = kmeans.cluster(
            &mut rows,
            &mut scratch,
            &mut HierarchicalSuperKMeansIterationStats::default(),
            Exec::Sequential,
        );
        let (centroids, sizes) = (output.centroids, output.sizes);

        let mut start = 0usize;
        let mut total = 0.0f64;
        for (leaf, &size) in sizes.iter().enumerate() {
            let c = &centroids[leaf * d..(leaf + 1) * d];
            for x in data[start * d..(start + size as usize) * d].chunks_exact(d) {
                total += x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() as f64;
            }
            start += size as usize;
        }
        let distortion = total / n as f64;
        assert!(
            distortion < 0.5,
            "rows are far from the centroid of the leaf they sit in: {distortion}"
        );
    }

    /// Every split permutes `ids` with the rows, so after clustering each row
    /// must still be the input row its id names, and the ids a permutation.
    #[test]
    fn cluster_keeps_ids_with_their_rows() {
        let (n, d) = (3_000usize, 16usize);
        let input = make_blobs(n, d, 12, true, 1.0, 5.0, 5);
        let mut cfg = config(40);
        cfg.base.data_already_rotated = true;
        let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);

        let mut data = input.clone();
        let mut norms = squared_norms(&data, n, d, Exec::Sequential);
        let mut ids: Vec<u32> = (0..n as u32).collect();
        let mut rows = Subset {
            data: &mut data,
            norms: &mut norms,
            ids: &mut ids,
        };
        let mut scratch = PartitionScratch::new(n, d);
        let output = kmeans.cluster(
            &mut rows,
            &mut scratch,
            &mut HierarchicalSuperKMeansIterationStats::default(),
            Exec::Sequential,
        );
        let sizes = output.sizes;

        assert_eq!(sizes.iter().sum::<u32>() as usize, n);
        let mut seen = vec![false; n];
        for (row, &id) in ids.iter().enumerate() {
            let id = id as usize;
            assert!(!seen[id], "id {id} appears twice");
            seen[id] = true;
            assert_eq!(data[row * d..(row + 1) * d], input[id * d..(id + 1) * d]);
        }
    }

    #[test]
    fn centroids_match_n_clusters() {
        let mut cfg = config(64);
        cfg.iters_meso = 3;
        cfg.iters_fine = 3;
        cfg.base.unrotate_centroids = true;

        let n = 512usize;
        let d = 32usize;
        let data = make_blobs(n, d, 10, true, 1.0, 5.0, 1);
        let trained =
            HierarchicalSuperKMeans::with_config(d, cfg).train(&mut Matrix::new(&data, n, d));
        assert_eq!(trained.centroids.len(), trained.n_clusters() * d);
        assert!(trained.n_clusters() >= n.div_ceil(64));
    }

    #[test]
    fn routing_tree_invariants_across_modes() {
        let d = 16usize;
        let data = make_blobs(1_200, d, 12, true, 1.0, 5.0, 7);
        for angular in [false, true] {
            let mut cfg = config(32);
            cfg.base.angular = angular;
            let kmeans = HierarchicalSuperKMeans::with_config(d, cfg);
            let trained = kmeans.train(&mut Matrix::new(&data, 1_200, d));
            assert!(trained.n_meso() >= 2);
            assert_eq!(trained.meso_centroids.len(), trained.n_meso() * d);
            assert_eq!(trained.meso_offsets.len(), trained.n_meso() + 1);
            assert_eq!(trained.meso_offsets[0], 0);
            assert_eq!(*trained.meso_offsets.last().unwrap(), trained.n_clusters());
            for m in 0..trained.n_meso() {
                assert!(!trained.meso_fine_range(m).is_empty());
                if angular {
                    let row = &trained.meso_centroids[m * d..(m + 1) * d];
                    let norm_sq: f32 = row.iter().map(|v| v * v).sum();
                    assert!((norm_sq - 1.0).abs() < 1e-4, "meso {m} norm_sq={norm_sq}");
                }
            }
        }

        let single = HierarchicalSuperKMeans::with_config(d, config(64)).train(&mut Matrix::new(
            &data[..64 * d],
            64,
            d,
        ));
        assert_eq!(single.n_meso(), 1);
        assert_eq!(single.meso_offsets, vec![0, 1]);
        assert_eq!(single.meso_centroids.len(), d);

        let identical = vec![1.0_f32; 200 * d];
        let collapsed = HierarchicalSuperKMeans::with_config(d, config(32))
            .train(&mut Matrix::new(&identical, 200, d));
        assert!(collapsed.n_meso() >= 2);
        assert_eq!(collapsed.meso_centroids.len(), collapsed.n_meso() * d);
        assert_eq!(
            *collapsed.meso_offsets.last().unwrap(),
            collapsed.n_clusters()
        );

        let mut angular_cfg = config(200);
        angular_cfg.base.angular = true;
        let angular_kmeans = HierarchicalSuperKMeans::with_config(2, angular_cfg);
        let mut two_d = vec![0.0_f32; 100 * 2];
        for i in 0..100 {
            two_d[i * 2] = 3.0;
            two_d[i * 2 + 1] = 4.0;
        }
        let fine = angular_kmeans.train_meso_cluster(&mut Matrix::new(&two_d, 100, 2));
        assert_close(&fine.meso_centroid, &[0.6, 0.8]);
    }

    #[test]
    fn resolve_meso_probes_computes_ceiling_fraction() {
        assert_eq!(resolve_meso_probes(0.20, 25), 5);
        assert_eq!(resolve_meso_probes(0.25, 25), 7);
        assert_eq!(resolve_meso_probes(0.25, 78), 20);
        assert_eq!(resolve_meso_probes(1.0, 25), 25);
        assert_eq!(resolve_meso_probes(0.01, 25), 1);
        assert_eq!(resolve_meso_probes(f32::MIN_POSITIVE, 25), 1);
        assert_eq!(resolve_meso_probes(0.25, 0), 1);
        assert_eq!(
            AssignmentMode::approximate(),
            AssignmentMode::Approximate {
                meso_probe_fraction: DEFAULT_MESO_PROBE_FRACTION,
            }
        );
    }
}
