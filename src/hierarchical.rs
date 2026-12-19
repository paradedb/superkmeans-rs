//! Hierarchical SuperKMeans.
//!
//! The sample is split into `⌈√K⌉` meso clusters, with
//! `K = ⌈n / target_leaf_size⌉`. Each meso cluster larger than `target_leaf_size`
//! is re-clustered into `⌈n_sub / target_leaf_size⌉` groups, and any group that
//! is still too large is split the same way. Training returns those fine centroids.
//! Balance comes from each split reviving its own undersized clusters
//! (`use_aggressive_split`).
//!
//! The meso split permutes rows in place. The first split of a meso cluster
//! leaves its rows where they are, and each child it splits further is worked on
//! in a copy of that child's rows. Peak memory is the training set and the
//! children being split at the time.
//!
//! Data that doesn't fit in memory trains in two steps: [`HierarchicalSuperKMeans::train_meso`]
//! streams the meso split over a [`Dataset`], and
//! [`HierarchicalSuperKMeans::train_meso_cluster`] splits one meso cluster at a
//! time in memory.

use std::collections::VecDeque;
use std::ops::Range;

use crate::common::HIERARCHICAL_PRUNER_INITIAL_THRESHOLD;
use crate::dataset::{Contiguous, Dataset};
use crate::matrix::Matrix;
use crate::parallelism::Exec;
use crate::superkmeans::{SuperKMeans, SuperKMeansConfig, SuperKMeansIterationStats};
use crate::utils::{normalize_rows_l2_sequential, squared_norms};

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

/// A group of rows one split produced.
enum Child {
    Leaf(Leaf),
    /// The rows, as a range of the split's, of a group that has to split again.
    Oversized(Range<usize>),
}

/// A finished cluster of at most `target_leaf_size` rows.
struct Leaf {
    /// Its rows, as a range of the ones it was split from.
    range: Range<usize>,
    centroid: Vec<f32>,
}

/// A child of a meso cluster's first split on its way to leaves.
struct Subtree<'a> {
    /// Its rows, as positions in the meso cluster.
    members: &'a [u32],
    /// Its leaves in row order. Their ranges count from the subtree's first row.
    leaves: Vec<Leaf>,
    /// Input position of each row, in the order of `leaves`.
    ids: Vec<u32>,
    stats: HierarchicalSuperKMeansIterationStats,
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
    pub iteration_stats: HierarchicalSuperKMeansIterationStats,
}

impl HierarchicalSuperKMeansResult {
    pub fn n_clusters(&self) -> usize {
        self.cluster_sizes.len()
    }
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
    /// A [`Matrix`] is left unchanged. A [`MatrixMut`](crate::MatrixMut) or
    /// [`Vectors`](crate::Vectors) is rotated in place, and what it holds
    /// afterwards is unspecified.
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
        self.with_rows(block, |rows, exec| {
            let mut iteration_stats = HierarchicalSuperKMeansIterationStats::default();
            let (centroids, cluster_sizes) = self.cluster(rows, &mut iteration_stats, exec);

            if self.skm.config().verbose {
                println!(
                    "HierarchicalSuperKMeans: n_clusters={}, target_leaf_size={}",
                    cluster_sizes.len(),
                    self.target_leaf_size
                );
            }

            HierarchicalSuperKMeansResult {
                centroids: self.skm.output_centroids(centroids, exec),
                cluster_sizes,
                iteration_stats,
            }
        })
    }

    /// Run `body` where the model computes, over the block's rows in the
    /// pruning domain, with their norms and input positions.
    fn with_rows<R: Send>(
        &self,
        block: Contiguous<'_>,
        body: impl FnOnce(&mut Subset<'_>, Exec) -> R + Send,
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
                body(&mut rows, exec)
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

    /// Streaming meso step: cluster the `n` rows `data` scans into
    /// \(\lceil\sqrt{K}\rceil\) meso clusters without holding them in memory,
    /// and group their scan positions by meso cluster.
    ///
    /// Takes one pass per meso iteration
    /// ([`HierarchicalSuperKMeansConfig::iters_meso`]), and one before them to
    /// pick the starting centroids unless [`Dataset::read_rows`] can; none when
    /// all `n` rows fit in one leaf. Feed each meso cluster's rows to
    /// [`Self::train_meso_cluster`] to finish the clustering.
    ///
    /// # Errors
    ///
    /// Returns the first error [`Dataset::for_each_batch`] fails with.
    ///
    /// # Panics
    ///
    /// Panics if `n` is zero or exceeds `u32::MAX`, or if `data` has other than
    /// `n` rows.
    pub fn train_meso<D: Dataset + ?Sized>(
        &self,
        data: &mut D,
        n: usize,
    ) -> Result<MesoPartition, D::Error> {
        assert!(n > 0, "n must be positive");
        assert!(u32::try_from(n).is_ok(), "n must fit in u32");
        if let Some(n_rows) = data.n_rows() {
            assert_eq!(n_rows, n, "dataset has {n_rows} rows, expected {n}");
        }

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
    /// A [`Matrix`] is left unchanged, so the caller can write the original
    /// vectors out in [`FineClusters::order`]. A [`MatrixMut`](crate::MatrixMut) or
    /// [`Vectors`](crate::Vectors) is rotated in place, and what it holds afterwards
    /// is unspecified. Either way, each child of the first split that splits further
    /// takes a copy of its rows. Separate meso clusters can be trained in parallel,
    /// several in one buffer through a [`MatrixMut`](crate::MatrixMut) each.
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
        self.with_rows(block, |rows, exec| {
            let n = rows.len();
            let meso = self.child(0..n, || {
                self.leaf_centroid(rows.data.chunks_exact(self.skm.d()))
            });

            let mut stats = HierarchicalSuperKMeansIterationStats::default();
            let mut centroids = Vec::new();
            let mut sizes = Vec::new();
            self.split_to_leaves(rows, meso, &mut stats, &mut centroids, &mut sizes, exec);

            let mut offsets = Vec::with_capacity(sizes.len() + 1);
            offsets.push(0);
            for &size in &sizes {
                offsets.push(offsets.last().unwrap() + size as usize);
            }
            FineClusters {
                centroids: self.skm.output_centroids(centroids, exec),
                offsets,
                order: rows.ids.to_vec(),
                stats: stats.local_runs,
            }
        })
    }

    /// Meso split, then split each meso cluster down to leaves.
    ///
    /// Returns the fine centroids (rotated) and one size per cluster. Sizes sum
    /// to the sample length. Fine clusters come out grouped by meso cluster,
    /// and the ids of `rows` end up in the same order.
    fn cluster(
        &self,
        rows: &mut Subset<'_>,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> (Vec<f32>, Vec<u32>) {
        assert!(rows.len() > 0, "cluster requires a non-empty sample");
        let mut centroids = Vec::new();
        let mut sizes = Vec::new();
        let meso_children = self.split_meso(rows, stats, exec);
        stats.meso_clusters = meso_children.len();
        for meso in meso_children {
            self.split_to_leaves(rows, meso, stats, &mut centroids, &mut sizes, exec);
        }
        (centroids, sizes)
    }

    /// The \(\lceil\sqrt{K}\rceil\) meso split of every row in `rows`.
    ///
    /// A sample that already fits in one leaf comes back as a single meso
    /// cluster covering all of it.
    fn split_meso(
        &self,
        rows: &mut Subset<'_>,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> Vec<Child> {
        let n = rows.len();
        let k = self.meso_clusters(n);
        if k < 2 {
            let centroid = self.leaf_centroid(rows.data.chunks_exact(self.skm.d()));
            return vec![Child::Leaf(Leaf {
                range: 0..n,
                centroid,
            })];
        }
        let mut scratch = PartitionScratch::new(n, rows.dim());
        self.split_node(rows, 0..n, k, self.iters_meso, &mut scratch, stats, exec)
    }

    /// Split `meso` until every leaf has at most `target_leaf_size` rows, appending
    /// each leaf's centroid and size in row order, so the sizes' running sum
    /// gives each leaf's row range.
    ///
    /// The children of the first split share no row and no split depends on
    /// another, so each child is taken to its leaves as a task of its own. The
    /// leaves, and the stats of their runs, come out child by child.
    ///
    /// Only `ids` end up in the leaves' order: a child that splits again copies
    /// its rows together, and a leaf's rows stay put.
    fn split_to_leaves(
        &self,
        rows: &mut Subset<'_>,
        meso: Child,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        centroids: &mut Vec<f32>,
        sizes: &mut Vec<u32>,
        exec: Exec,
    ) {
        let range = match meso {
            Child::Leaf(leaf) => {
                sizes.push(leaf.range.len() as u32);
                centroids.extend(leaf.centroid);
                return;
            }
            Child::Oversized(range) => range,
        };
        let (n, d) = (range.len(), self.skm.d());
        let k = self.fine_clusters(n);
        stats.first_fine_splits += 1;
        stats.first_fine_clusters_requested += k;
        let rows = rows.slice(range);
        let run = self
            .skm
            .train_rotated(rows.data, rows.norms, k, self.iters_fine, exec);
        stats.local_runs.extend(run.stats);
        let (split_centroids, assignments) = (run.horizontal_centroids, run.assignments);
        let (mut offsets, order) = group_by_assignment(&assignments, k);
        // The clustering collapsed onto one cluster; bisect so every split makes
        // progress.
        let bisected = offsets.len() < 3;
        if bisected {
            stats.bisected_nodes += 1;
            offsets = vec![0, (n / 2).clamp(1, n - 1), n];
        }

        let mut subtrees: Vec<Subtree<'_>> = offsets
            .windows(2)
            .map(|bounds| Subtree {
                members: &order[bounds[0]..bounds[1]],
                leaves: Vec::new(),
                ids: Vec::new(),
                stats: HierarchicalSuperKMeansIterationStats::default(),
            })
            .collect();
        exec.tasks(&mut subtrees).for_each(|subtree| {
            let members = subtree.members;
            let child = self.child(0..members.len(), || {
                if bisected {
                    self.leaf_centroid(
                        members
                            .iter()
                            .map(|&row| &rows.data[row as usize * d..][..d]),
                    )
                } else {
                    let cluster = assignments[members[0] as usize] as usize;
                    split_centroids[cluster * d..(cluster + 1) * d].to_vec()
                }
            });
            match child {
                Child::Leaf(leaf) => {
                    subtree.stats.first_fine_leaves += 1;
                    subtree.leaves.push(leaf);
                    subtree.ids = members.iter().map(|&row| rows.ids[row as usize]).collect();
                }
                Child::Oversized(_) => {
                    let mut child = OwnedSubset::gather(&rows, members);
                    subtree.leaves = self.split_child(&mut child.rows(), &mut subtree.stats, exec);
                    subtree.ids = child.ids;
                }
            }
        });

        let mut ids = rows.ids.iter_mut();
        for subtree in subtrees {
            for leaf in subtree.leaves {
                sizes.push(leaf.range.len() as u32);
                centroids.extend(leaf.centroid);
            }
            // The subtree's ids lead, so the zip ends before taking a slot of the
            // next one.
            for (subtree_id, id) in subtree.ids.into_iter().zip(ids.by_ref()) {
                *id = subtree_id;
            }
            stats.local_runs.extend(subtree.stats.local_runs);
            stats.first_fine_leaves += subtree.stats.first_fine_leaves;
            stats.resplit_nodes += subtree.stats.resplit_nodes;
            stats.resplit_children += subtree.stats.resplit_children;
            stats.bisected_nodes += subtree.stats.bisected_nodes;
        }
    }

    /// The leaves, in row order, of the first split's oversized child that owns
    /// `rows`.
    ///
    /// Its runs take `exec` too, so that threads out of children help with one
    /// much larger than the rest, as rows that repeat make it: a split that
    /// cannot tell them apart bisects, which leaves two children to share.
    fn split_child(
        &self,
        rows: &mut Subset<'_>,
        stats: &mut HierarchicalSuperKMeansIterationStats,
        exec: Exec,
    ) -> Vec<Leaf> {
        let mut scratch = PartitionScratch::new(rows.len(), rows.dim());
        let mut leaves = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back(0..rows.len());
        while let Some(range) = queue.pop_front() {
            let k = self.fine_clusters(range.len());
            let children =
                self.split_node(rows, range, k, self.iters_fine, &mut scratch, stats, exec);
            stats.resplit_nodes += 1;
            stats.resplit_children += children.len();
            for child in children {
                match child {
                    Child::Leaf(leaf) => leaves.push(leaf),
                    Child::Oversized(range) => queue.push_back(range),
                }
            }
        }

        // Smaller children become leaves before their larger siblings'
        // descendants, so leaves come out of row order.
        leaves.sort_unstable_by_key(|leaf| leaf.range.start);
        leaves
    }

    /// Cluster `range` into `k` groups and permute its rows so each group is
    /// contiguous. Returns the non-empty groups.
    fn split_node(
        &self,
        rows: &mut Subset<'_>,
        range: Range<usize>,
        k: usize,
        iters: u32,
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
                self.child(range.start + start..range.start + end, || {
                    if repaired {
                        self.leaf_centroid(node.data[start * d..end * d].chunks_exact(d))
                    } else {
                        split_centroids[cluster * d..(cluster + 1) * d].to_vec()
                    }
                })
            })
            .collect()
    }

    /// The child that covers `range`. Only a leaf takes its `centroid`.
    fn child(&self, range: Range<usize>, centroid: impl FnOnce() -> Vec<f32>) -> Child {
        if self.fine_clusters(range.len()) < 2 {
            let centroid = centroid();
            Child::Leaf(Leaf { range, centroid })
        } else {
            Child::Oversized(range)
        }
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

    /// Mean of `rows`, on the unit sphere when angular distance is on.
    ///
    /// A split that actually runs k-means normalizes its centroids itself.
    /// A group that already fits in one leaf, or a bisect after a collapsed
    /// split, never gets there, so the mean has to be normalized here.
    fn leaf_centroid<'a>(&self, rows: impl ExactSizeIterator<Item = &'a [f32]>) -> Vec<f32> {
        let d = self.skm.d();
        let mut centroid = mean_rows(rows, d);
        if self.skm.config().angular {
            normalize_rows_l2_sequential(&mut centroid, 1, d);
        }
        centroid
    }
}

/// Mean of some vectors of length `d`.
fn mean_rows<'a>(rows: impl ExactSizeIterator<Item = &'a [f32]>, d: usize) -> Vec<f32> {
    let inv = 1.0 / rows.len() as f32;
    let mut centroid = vec![0.0_f32; d];
    for row in rows {
        for (acc, v) in centroid.iter_mut().zip(row) {
            *acc += v;
        }
    }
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

/// Rows of a [`Subset`] copied into buffers of their own.
struct OwnedSubset {
    data: Vec<f32>,
    norms: Vec<f32>,
    ids: Vec<u32>,
}

impl OwnedSubset {
    /// The rows of `parent` at `positions`, in that order.
    fn gather(parent: &Subset<'_>, positions: &[u32]) -> Self {
        let d = parent.dim();
        let mut owned = Self {
            data: Vec::with_capacity(positions.len() * d),
            norms: Vec::with_capacity(positions.len()),
            ids: Vec::with_capacity(positions.len()),
        };
        for row in positions.iter().map(|&row| row as usize) {
            owned.data.extend_from_slice(&parent.data[row * d..][..d]);
            owned.norms.push(parent.norms[row]);
            owned.ids.push(parent.ids[row]);
        }
        owned
    }

    fn rows(&mut self) -> Subset<'_> {
        Subset {
            data: &mut self.data,
            norms: &mut self.norms,
            ids: &mut self.ids,
        }
    }
}

/// Buffers for the in-place partitions of one set of rows, which run one at a
/// time.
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
    use crate::{IterDataset, MatrixMut, Parallelism, Vectors};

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

    /// Training in the caller's buffer makes the clusters training on a copy does.
    #[test]
    fn a_meso_cluster_trains_the_same_in_place() {
        let (n, d) = (3_000usize, 32usize);
        let data = make_blobs(n, d, 40, true, 1.0, 10.0, 42);
        for rotated in [false, true] {
            let mut config = config(32);
            config.base.data_already_rotated = rotated;
            let model = HierarchicalSuperKMeans::with_config(d, config);
            let copied = model.train_meso_cluster(&mut Matrix::new(&data, n, d));
            let mut lent = data.clone();
            for in_place in [
                model.train_meso_cluster(&mut MatrixMut::new(&mut lent, n, d)),
                model.train_meso_cluster(&mut Vectors::new(data.clone(), d)),
            ] {
                assert_eq!(in_place.centroids, copied.centroids);
                assert_eq!(in_place.offsets, copied.offsets);
                assert_eq!(in_place.order, copied.order);
            }
        }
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
        let (centroids, sizes) = kmeans.cluster(
            &mut rows,
            &mut HierarchicalSuperKMeansIterationStats::default(),
            Exec::Sequential,
        );

        let mut start = 0usize;
        let mut total = 0.0f64;
        for (leaf, &size) in sizes.iter().enumerate() {
            let c = &centroids[leaf * d..(leaf + 1) * d];
            for &id in &ids[start..start + size as usize] {
                let x = &input[id as usize * d..][..d];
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

    /// Every split reorders `ids`: none may be lost or doubled on the way.
    #[test]
    fn cluster_keeps_every_id() {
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
        let (_, sizes) = kmeans.cluster(
            &mut rows,
            &mut HierarchicalSuperKMeansIterationStats::default(),
            Exec::Sequential,
        );

        assert_eq!(sizes.iter().sum::<u32>() as usize, n);
        let mut seen = vec![false; n];
        for id in ids {
            assert!(!seen[id as usize], "id {id} appears twice");
            seen[id as usize] = true;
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
}
