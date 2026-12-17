# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-17

### Added

- Configurable exact vs. approximate hierarchical assignment via `AssignmentMode` (`Exact` and `Approximate { meso_probe_fraction }`, defaulting to `DEFAULT_MESO_PROBE_FRACTION = 0.25` via `AssignmentMode::approximate()`), `HierarchicalAssigner`, `HierarchicalSuperKMeans::assign_with_mode`, and `HierarchicalSuperKMeans::assign_soar_with_mode`, supporting both top-1 and SOAR replica assignment with bit-identical sequential and parallel execution.
- Meso-to-fine routing metadata on `HierarchicalSuperKMeansResult` (`meso_centroids`, `meso_offsets`, `n_meso()`, `meso_fine_range()`) and `FineClusters` (`meso_centroid`) for both in-memory and streaming hierarchical training.
- `Parallelism` configuration (`Sequential`, `Threads(n)`, `Pool(Arc<rayon::ThreadPool>)`) and re-exported `superkmeans::rayon` so models own or share thread pools without touching Rayon's global pool.
- Unified `Dataset` trait with `Matrix`, `Vectors`, `Contiguous`, and `IterDataset` types for both in-memory and streaming training.
- `SoarAssigner` and `assign_soar_replicas` for SOAR secondary centroid assignment.
- `benches/ivf_recall.rs` CLI option `[meso_probe_fraction]` and `benches/cohere.rs` benchmarks comparing exact and approximate assignment.

### Changed

- **Breaking**: `SuperKMeans` and `HierarchicalSuperKMeans` are now reusable engines constructed with dimensionality `d` (`SuperKMeans::new(d)`, `SuperKMeans::with_config(d, cfg)`); `train` takes a `Dataset` and `k` (for flat k-means) and returns `SuperKMeansResult` / `HierarchicalSuperKMeansResult`.
- **Breaking**: Models default to `Parallelism::Sequential` on the calling thread instead of using Rayon's global thread pool.
- **Breaking**: `HierarchicalSuperKMeansResult` and `FineClusters` include new public routing metadata fields (`meso_centroids`, `meso_offsets`, `meso_centroid`).
- Improved SOAR secondary assignment performance via Gram-matrix and nearest-candidate shortlisting while preserving parallelism at large centroid counts.
- Unrolled `squared_norm` for higher FMA throughput.

### Fixed

- Restored ceiling splits while preserving `target_leaf_size` in hierarchical training.
- Pinned Cohere dataset revision in `scripts/setup_data.py`.

## [0.4.0] - 2026-11-10

### Added

- Geometric `target_leaf_size` splitting and iteration sweep benchmark.
- Proportional donor splitting to revive undersized clusters.
- `PruningStats` and cleaned-up `SuperKMeansIterationStats`.

### Changed

- Parallelized SGEMM via Rayon with single-threaded BLAS.
- Deferred ADSampling rotation matrix construction until first use.

## [0.3.0] - 2026-10-20

### Added

- Streaming k-means training from replayable batch iterators.
- Hierarchical balanced clustering (`HierarchicalSuperKMeans`) without requiring a search tree.
- Standalone centroid assignment (`assign`) without trainer construction.
- In-place rotation in `train_owned` to halve peak training memory.

## [0.1.0] - 2026-07-22

### Added

- Initial Rust port of SuperKMeans with BLAS (`matrixmultiply`, `openblas`, `accelerate`) and ADSampling distance pruning.
