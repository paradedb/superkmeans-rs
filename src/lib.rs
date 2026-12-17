//! Rust port of SuperKMeans — a fast k-means clustering library for
//! high-dimensional vector embeddings using BLAS+ADSampling pruning.
//!
//! The C++ original lives in `SuperKMeans/`; this crate re-implements the
//! C++ public API (no Python surface) in pure Rust with no FFI dependencies.
//!
//! A model computes on the thread that calls it unless its config opts into
//! a thread pool: see [`Parallelism`].

// The numeric kernels favor explicit index arithmetic and wide, positional
// argument lists that mirror the C++ original, so a handful of Clippy style
// lints are relaxed crate-wide rather than obscuring the ports.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_memcpy,
    clippy::field_reassign_with_default,
    clippy::doc_lazy_continuation
)]

// OpenBLAS is linked by `build.rs` (via pkg-config or OPENBLAS_LIB_DIR);
// Accelerate is linked by the framework attribute in `gemm.rs`.
#[cfg(all(
    feature = "blas",
    not(any(feature = "accelerate", feature = "openblas"))
))]
compile_error!(
    "the `blas` feature is a marker — enable a concrete backend instead: \
     `accelerate` (macOS) or `openblas` (Linux/Windows/macOS)"
);

pub mod adsampling;
pub mod batch;
pub mod common;
pub mod dataset;
pub mod distance;
pub mod gemm;
pub mod hierarchical;
pub mod layout;
pub mod matrix;
pub mod parallelism;
pub mod pdxearch;
pub mod superkmeans;
pub mod utils;

pub use common::{DistanceFunction, KnnCandidate};
pub use dataset::{Contiguous, Dataset, IterDataset};
pub use hierarchical::{
    AssignmentMode, DEFAULT_MESO_PROBE_FRACTION, FineClusters, HierarchicalAssigner,
    HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, HierarchicalSuperKMeansIterationStats,
    HierarchicalSuperKMeansResult, MesoPartition,
};
pub use matrix::{Matrix, MatrixChunks, Vectors};
pub use parallelism::{Exec, Parallelism};
/// The Rayon this crate is built against, for the pool behind
/// [`Parallelism::Pool`]. Build it with `superkmeans::rayon::ThreadPoolBuilder`
/// and it is the right type whichever Rayon the rest of the program uses.
pub use rayon;
pub use superkmeans::{
    ClusterBalanceStats, PruningStats, SoarAssigner, SuperKMeans, SuperKMeansConfig,
    SuperKMeansIterationStats, SuperKMeansResult, assign, assign_soar, assign_soar_replicas,
};
pub use utils::{
    TicToc, centroid_shift, compute_l2_squared, find_nearest_neighbor_brute_force,
    generate_random_vectors, make_blobs, squared_norms,
};
