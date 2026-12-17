//! Helpers shared by the tests of where a model computes.
#![allow(dead_code)]

#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]
pub mod process;

use std::convert::Infallible;
use std::rc::Rc;

use superkmeans::{
    AssignmentMode, Dataset, HierarchicalSuperKMeans, Matrix, PruningStats, SuperKMeans,
    SuperKMeansIterationStats, Vectors,
};

/// A streamed [`Dataset`] that is explicitly `!Send`, proving that every
/// `Parallelism` mode keeps scanning on the calling thread.
struct LocalStream<'a> {
    matrix: Matrix<'a>,
    chunk_rows: usize,
    _not_send: Rc<()>,
}

impl<'a> LocalStream<'a> {
    fn new(data: &'a [f32], n: usize, d: usize, chunk_rows: usize) -> Self {
        Self {
            matrix: Matrix::new(data, n, d),
            chunk_rows,
            _not_send: Rc::new(()),
        }
    }
}

impl Dataset for LocalStream<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut dyn FnMut(Matrix<'_>)) -> Result<(), Self::Error> {
        for chunk in self.matrix.chunks(self.chunk_rows) {
            f(chunk);
        }
        Ok(())
    }
}

/// What [`every_model_operation`] returned, down to the last bit.
#[derive(Debug, Default, PartialEq)]
pub struct Outputs {
    centroids: Vec<Vec<f32>>,
    indices: Vec<Vec<u32>>,
    /// SSE bits, shift bits, revived clusters and pruning of every pass.
    passes: Vec<(u64, u32, usize, Option<PruningStats>)>,
}

impl Outputs {
    fn passes(&mut self, stats: &[SuperKMeansIterationStats]) {
        self.passes.extend(stats.iter().map(|pass| {
            (
                pass.sse.to_bits(),
                pass.shift.to_bits(),
                pass.revived(),
                pass.pruning,
            )
        }));
    }
}

/// Run every operation of a flat and a hierarchical model that computes
/// where the model's `parallelism` says, over `n` rows of `data`: training
/// on a matrix, on owned vectors and on a scan, the three assignments, and
/// the two-step hierarchical training.
pub fn every_model_operation(
    flat: &SuperKMeans,
    hier: &HierarchicalSuperKMeans,
    data: &[f32],
    n: usize,
    k: usize,
) -> Outputs {
    let d = flat.d();
    let matrix = || Matrix::new(data, n, d);
    let owned = || Vectors::new(data.to_vec(), d);
    let stream = || LocalStream::new(data, n, d, 1_000);
    let mut out = Outputs::default();

    let trained = flat.train(&mut matrix(), k).unwrap();
    let centroids = Matrix::new(&trained.centroids, k, d);
    out.indices.push(flat.assign(matrix(), centroids));
    let (primary, secondary) = flat.assign_soar(matrix(), centroids, 1.0);
    out.indices.extend([primary, secondary]);
    out.indices
        .push(flat.assign_training_points(matrix(), &trained));
    for run in [
        trained,
        flat.train(&mut owned(), k).unwrap(),
        flat.train(&mut stream(), k).unwrap(),
    ] {
        out.passes(&run.iteration_stats);
        out.centroids.push(run.centroids);
        out.indices.extend([run.assignments, run.cluster_sizes]);
    }

    for run in [hier.train(&mut matrix()), hier.train(&mut owned())] {
        out.passes(&run.iteration_stats.local_runs);
        out.indices
            .push(hier.assign(matrix(), Matrix::new(&run.centroids, run.n_clusters(), d)));
        for mode in [
            AssignmentMode::Exact,
            AssignmentMode::Approximate {
                meso_probe_fraction: 0.25,
            },
        ] {
            out.indices
                .push(hier.assign_with_mode(matrix(), &run, mode));
            let (p, s) = hier.assign_soar_with_mode(matrix(), &run, mode, 2.0, 3, 16);
            out.indices.extend([p, s]);
        }
        out.centroids.push(run.centroids);
        out.centroids.push(run.meso_centroids);
        out.indices
            .extend([run.cluster_sizes, as_u32(&run.meso_offsets)]);
    }
    let meso = hier.train_meso(&mut stream(), n).unwrap();
    out.passes(&meso.stats);
    for m in 0..meso.n_meso() {
        let rows = meso.meso_rows(m);
        let block: Vec<f32> = rows
            .iter()
            .flat_map(|&r| data[r as usize * d..(r as usize + 1) * d].iter().copied())
            .collect();
        let fine = hier.train_meso_cluster(&mut Matrix::new(&block, rows.len(), d));
        out.passes(&fine.stats);
        out.centroids.push(fine.centroids);
        out.indices.extend([fine.order, as_u32(&fine.offsets)]);
    }
    out.indices.extend([meso.rows, as_u32(&meso.offsets)]);
    out
}

fn as_u32(offsets: &[usize]) -> Vec<u32> {
    offsets.iter().map(|&offset| offset as u32).collect()
}
