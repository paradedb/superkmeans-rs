# superkmeans-rs

[![Crates.io](https://img.shields.io/crates/v/superkmeans-rs.svg)](https://crates.io/crates/superkmeans-rs)
[![codecov](https://codecov.io/gh/paradedb/superkmeans-rs/graph/badge.svg)](https://codecov.io/gh/paradedb/superkmeans-rs)
[![CI](https://github.com/paradedb/superkmeans-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/paradedb/superkmeans-rs/actions/workflows/ci.yml)
[![Documentation](https://docs.rs/superkmeans-rs/badge.svg)](https://docs.rs/superkmeans-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

A Rust port of SuperKMeans for k-means clustering of high-dimensional vector
embeddings, with [ADSampling](https://github.com/gaoj0017/ADSampling)-style
distance pruning. Training and assignment run on the calling thread by default
and on a Rayon thread pool when you ask for one. The default backend is pure
Rust and needs no system BLAS.

[API documentation](https://docs.rs/superkmeans-rs) | [Examples](examples)

## Usage

Add the crate to your `Cargo.toml` (requires Rust 1.89 or later):

```toml
[dependencies]
superkmeans-rs = "0.5"
```

The crate is published as `superkmeans-rs` and imported as `superkmeans`.
Vectors are stored in a flat, row-major slice of `n * d` floats:

```rust
use superkmeans::{Matrix, SuperKMeans, make_blobs};

let (n, d, k) = (10_000, 128, 100);
let data = make_blobs(n, d, k, true, 1.0, 10.0, 42);

let kmeans = SuperKMeans::new(d);
let trained = kmeans.train(&mut Matrix::new(&data, n, d), k).unwrap();
assert_eq!(trained.centroids.len(), k * d);
assert_eq!(trained.assignments.len(), n);
```

Use [`SuperKMeansConfig`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.SuperKMeansConfig.html)
to set iterations, seed, pruning parameters, and where the model computes.

`train` takes a [`Dataset`](https://docs.rs/superkmeans-rs/latest/superkmeans/trait.Dataset.html).
A [`Matrix`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.Matrix.html) or
[`Vectors`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.Vectors.html) trains in memory.
Any other dataset is scanned once per pass.
[`HierarchicalSuperKMeans`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.HierarchicalSuperKMeans.html)
splits clusters until they fit within the target leaf size, supports streaming the
initial partition, and retains its meso-to-fine routing hierarchy for approximate
assignment. See the API docs and [examples](examples) for these workflows.

## Approximate hierarchical assignment

[`HierarchicalSuperKMeans::train`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.HierarchicalSuperKMeans.html#method.train)
returns both the fine centroids and the meso routing hierarchy
(`meso_centroids` and `meso_offsets`). Pass an
[`AssignmentMode`](https://docs.rs/superkmeans-rs/latest/superkmeans/enum.AssignmentMode.html)
to [`HierarchicalAssigner`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.HierarchicalAssigner.html)
(or [`HierarchicalSuperKMeans::assign_with_mode`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.HierarchicalSuperKMeans.html#method.assign_with_mode) /
[`assign_soar_with_mode`](https://docs.rs/superkmeans-rs/latest/superkmeans/struct.HierarchicalSuperKMeans.html#method.assign_soar_with_mode))
to choose between exhaustive search (`AssignmentMode::Exact`, default) and
two-stage meso-to-fine routing (`AssignmentMode::Approximate { meso_probe_fraction }`),
which computes distances against all meso centroids, orders them, and probes the
nearest `ceil(n_meso * meso_probe_fraction)` meso clusters' fine centroids:

```rust
use superkmeans::{
    AssignmentMode, HierarchicalAssigner, HierarchicalSuperKMeans, Matrix, make_blobs,
};

let (n, d) = (10_000, 128);
let data = make_blobs(n, d, 100, true, 1.0, 10.0, 42);
let matrix = Matrix::new(&data, n, d);

let kmeans = HierarchicalSuperKMeans::new(d);
let trained = kmeans.train(&mut Matrix::new(&data, n, d));

let assigner = HierarchicalAssigner::from_result(&trained);
let exact = assigner.assign(matrix, AssignmentMode::Exact);
let approx = assigner.assign(matrix, AssignmentMode::approximate());
assert_eq!(exact.len(), n);
assert_eq!(approx.len(), n);
```

`AssignmentMode::approximate()` probes 25% of the meso clusters by default
(`DEFAULT_MESO_PROBE_FRACTION = 0.25`). When `meso_probe_fraction == 1.0`,
approximate mode delegates directly to the exact search path. Both modes support
nearest-centroid assignment and SOAR replica assignment, and produce identical
results in sequential and parallel execution.

## Parallelism

A model computes on the thread that calls it. It starts no threads and never
touches Rayon's global pool, so a process can hold any number of models and
call them from any number of threads, one core per caller.

To use more cores, set
[`parallelism`](https://docs.rs/superkmeans-rs/latest/superkmeans/enum.Parallelism.html)
in the config. The result is identical in every mode.

```rust
use std::sync::Arc;
use superkmeans::{Parallelism, SuperKMeans, SuperKMeansConfig, rayon};

let model = |parallelism| {
    SuperKMeans::with_config(
        128,
        SuperKMeansConfig {
            parallelism,
            ..Default::default()
        },
    )
};

// A pool of 8 threads, or of one thread per available CPU, that the model owns.
let eight = model(Parallelism::threads(8));
let all_cpus = model(Parallelism::available());

// One pool of yours that any number of models share.
let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap());
let first = model(Parallelism::Pool(Arc::clone(&pool)));
let second = model(Parallelism::Pool(Arc::clone(&pool)));
```

| `parallelism` | Threads the model starts | Where the work runs |
| --- | --- | --- |
| `Parallelism::Sequential` (default) | none | the calling thread |
| `Parallelism::Threads(n)` | `n`, for this model | the model's own pool |
| `Parallelism::Pool(pool)` | none | the pool you passed |

With a pool, the model's methods run all of their parallel work on it, so
concurrent callers of the models that hold it share its threads. A streamed
`Dataset` is still scanned on the calling thread. `superkmeans::rayon` is the
Rayon the crate is built against, re-exported so that the pool you build has
the type `Parallelism::Pool` takes.

The functions and assigners that take no model (`assign`, `assign_soar`,
`SoarAssigner`, `HierarchicalAssigner`, `make_blobs`) follow the thread that
calls them. They run on that thread, or across the Rayon pool it belongs to when
called inside `pool.install(..)`.

## BLAS backends

The default backend uses `matrixmultiply`. To use a system BLAS, enable one of
these mutually exclusive Cargo features:

| Feature | Platform | Requirement |
| --- | --- | --- |
| `openblas` | Linux, Windows, macOS | System OpenBLAS, found via `pkg-config` or `OPENBLAS_LIB_DIR` |
| `accelerate` | macOS | System Accelerate framework |

For example, on macOS:

```toml
superkmeans-rs = { version = "0.5", features = ["accelerate"] }
```

The crate does its own batching on every backend: it splits the large matrix
products into batches, runs one backend call per batch, and spreads the batches
over the model's pool when it has one. With `openblas`, it also sets OpenBLAS to
a single thread for the whole process on first use, which affects any other
OpenBLAS caller in the same process. Accelerate decides its own threading,
which `parallelism` does not control.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and checks.

## License

MIT License. See [LICENSE](LICENSE) for details.
