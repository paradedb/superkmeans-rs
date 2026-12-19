//! Replayable sources of [`Matrix`] batches for streaming k-means.

use std::convert::Infallible;

use crate::matrix::{Matrix, MatrixMut, Vectors};

/// One contiguous `n × d` sample from [`Dataset::contiguous`].
pub enum Contiguous<'a> {
    /// Training copies it.
    Borrowed(Matrix<'a>),
    /// Training rotates it in place, and what it holds afterwards is unspecified.
    BorrowedMut(MatrixMut<'a>),
}

impl Contiguous<'_> {
    pub fn as_matrix(&self) -> Matrix<'_> {
        match self {
            Self::Borrowed(matrix) => *matrix,
            Self::BorrowedMut(matrix) => matrix.as_matrix(),
        }
    }
}

/// A sequential scan of row-major [`Matrix`] batches that can be replayed.
///
/// Streaming training walks the data once per Lloyd iteration, and once before
/// to pick the starting centroids unless it can read those rows by themselves, so
/// every call to [`Dataset::for_each_batch`] must yield the **same vectors in the
/// same order**. Rows are identified by their 0-based position in that order.
///
/// Each batch is `n × d` (`n` may be 1). Training packs small batches into
/// GEMM-sized work batches, so yielding one vector at a time is correct but
/// slower than yielding larger batches.
pub trait Dataset {
    /// Error a scan can fail with, e.g. an IO error or a cancellation.
    type Error;

    /// Call `f` once per batch, in order. Stops at the first error.
    ///
    /// `f` runs the k-means step over the batch where the model computes. It may
    /// be called from another thread, so a source can read its next batch
    /// meanwhile.
    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send))
    -> Result<(), Self::Error>;

    /// The whole sample when it is one contiguous block.
    ///
    /// The default is [`None`], and training streams. [`Matrix`], [`MatrixMut`]
    /// and [`Vectors`] return themselves.
    fn contiguous(&mut self) -> Option<Contiguous<'_>> {
        None
    }

    /// How many vectors a scan yields, when that is known without scanning.
    ///
    /// The default is the size of the [`Self::contiguous`] block.
    fn n_rows(&mut self) -> Option<usize> {
        self.contiguous().map(|block| block.as_matrix().n())
    }

    /// Copy the vectors at the scan positions `rows` into `out` and return `true`,
    /// or return `false` when the source can only scan.
    ///
    /// `rows` is in no particular order. `out` takes the vectors in the order of
    /// `rows`, and is `rows.len() * d` long.
    ///
    /// Training picks its starting centroids this way when [`Self::n_rows`] is
    /// known, and otherwise takes a pass of its own for them.
    ///
    /// The default copies out of the [`Self::contiguous`] block.
    ///
    /// # Panics
    ///
    /// The default panics if `out` has another length, or a position is past the
    /// last row.
    fn read_rows(&mut self, rows: &[u32], out: &mut [f32]) -> Result<bool, Self::Error> {
        let Some(block) = self.contiguous() else {
            return Ok(false);
        };
        let matrix = block.as_matrix();
        assert_eq!(
            out.len(),
            rows.len() * matrix.d(),
            "{} rows of matrix dimensionality {} do not fill a buffer of {} values",
            rows.len(),
            matrix.d(),
            out.len()
        );
        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(matrix.d())) {
            out.copy_from_slice(matrix.row(row as usize));
        }
        Ok(true)
    }
}

/// A [`Clone`] iterator of [`Matrix`] batches, replayed by cloning it on
/// every pass.
///
/// `clone()` has to produce the same sequence again, which holds for
/// iterators over in-memory data such as [`Matrix::chunks`].
pub struct IterDataset<I> {
    iter: I,
}

impl<I> IterDataset<I> {
    pub fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<'a, I> Dataset for IterDataset<I>
where
    I: Iterator<Item = Matrix<'a>> + Clone,
{
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        for matrix in self.iter.clone() {
            if !matrix.is_empty() {
                f(matrix);
            }
        }
        Ok(())
    }
}

impl Dataset for Matrix<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        if !self.is_empty() {
            f(*self);
        }
        Ok(())
    }

    fn contiguous(&mut self) -> Option<Contiguous<'_>> {
        Some(Contiguous::Borrowed(*self))
    }
}

impl Dataset for Vectors {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        if !self.as_matrix().is_empty() {
            f(self.as_matrix());
        }
        Ok(())
    }

    fn contiguous(&mut self) -> Option<Contiguous<'_>> {
        Some(Contiguous::BorrowedMut(self.as_matrix_mut()))
    }
}

impl Dataset for MatrixMut<'_> {
    type Error = Infallible;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> Result<(), Infallible> {
        if !self.as_matrix().is_empty() {
            f(self.as_matrix());
        }
        Ok(())
    }

    fn contiguous(&mut self) -> Option<Contiguous<'_>> {
        Some(Contiguous::BorrowedMut(self.reborrow()))
    }
}

/// Walk `data`, packing small matrices together so that each call to `f` but the
/// last sees at least `batch_rows` vectors (the GEMM / rayon width).
///
/// A batch that long by itself is handed on as it is; smaller ones are copied
/// into `buf`.
pub(crate) fn visit_work_batches<D, F>(
    data: &mut D,
    d: usize,
    batch_rows: usize,
    buf: &mut Vec<f32>,
    mut f: F,
) -> Result<(), D::Error>
where
    D: Dataset + ?Sized,
    F: FnMut(Matrix<'_>) + Send,
{
    assert!(d > 0, "dimensionality must be positive");
    assert!(batch_rows > 0, "batch_rows must be positive");
    buf.clear();

    data.for_each_batch(&mut |matrix| {
        assert_eq!(
            matrix.d(),
            d,
            "matrix dimensionality {} does not match the model ({d})",
            matrix.d()
        );
        if matrix.is_empty() {
            return;
        }
        if buf.is_empty() && matrix.n() >= batch_rows {
            f(matrix);
            return;
        }

        // Fill up what is held before a batch that stands by itself.
        let missing = (batch_rows - buf.len() / d).min(matrix.n());
        let (packed, rest) = matrix.as_slice().split_at(missing * d);
        buf.reserve(batch_rows * d - buf.len());
        buf.extend_from_slice(packed);
        if buf.len() == batch_rows * d {
            f(Matrix::new(buf, batch_rows, d));
            buf.clear();
        }
        if rest.len() >= batch_rows * d {
            f(Matrix::new(rest, rest.len() / d, d));
        } else {
            buf.extend_from_slice(rest);
        }
    })?;

    if !buf.is_empty() {
        let n = buf.len() / d;
        f(Matrix::new(buf, n, d));
        buf.clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_unit_matrices_and_passes_large_ones() {
        let data: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let d = 2;
        let matrices: Vec<Matrix<'_>> = data.chunks(d).map(Matrix::vector).collect();
        let mut dataset = IterDataset::new(matrices.into_iter());

        let mut buf = Vec::new();
        let mut seen = Vec::new();
        visit_work_batches(&mut dataset, d, 3, &mut buf, |m| {
            seen.push((m.n(), m.as_slice().to_vec()));
        })
        .unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[0].0, 3);
        assert_eq!(seen[3].0, 1);
        assert_eq!(seen[3].1, vec![18.0, 19.0]);

        // A single large matrix is handed on where it is.
        let mut whole = Matrix::new(&data, 10, d);
        let mut seen = Vec::new();
        visit_work_batches(&mut whole, d, 4, &mut buf, |m| {
            seen.push((m.n(), m.as_slice().as_ptr().addr()));
        })
        .unwrap();
        assert_eq!(seen, vec![(10, data.as_ptr().addr())]);
    }

    /// Matrices too small to stand by themselves are packed with whatever comes
    /// next rather than handed on as tiny batches.
    #[test]
    fn short_matrices_are_packed_with_the_next() {
        let data: Vec<f32> = (0..14).map(|i| i as f32).collect();
        let d = 2;
        let (first, second) = data.split_at(3 * d);
        let mut dataset =
            IterDataset::new([Matrix::new(first, 3, d), Matrix::new(second, 4, d)].into_iter());

        let mut buf = Vec::new();
        let mut seen = Vec::new();
        visit_work_batches(&mut dataset, d, 4, &mut buf, |m| {
            seen.push(m.as_slice().to_vec());
        })
        .unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen.concat(), data);
    }

    /// Positions come in the order of reservoir slots, and the vectors go out in it.
    #[test]
    fn rows_are_read_in_the_order_they_are_asked_for() {
        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut matrix = Matrix::new(&data, 4, 3);
        let mut out = [0.0; 6];
        assert_eq!(matrix.read_rows(&[3, 1], &mut out), Ok(true));
        assert_eq!(out, [9.0, 10.0, 11.0, 3.0, 4.0, 5.0]);

        let mut scan = IterDataset::new(matrix.chunks(2));
        assert_eq!((matrix.n_rows(), scan.n_rows()), (Some(4), None));
        assert_eq!(scan.read_rows(&[3, 1], &mut out), Ok(false));
    }

    #[test]
    #[should_panic(expected = "matrix dimensionality 3")]
    fn rows_are_not_read_into_a_buffer_of_another_width() {
        let data = [0.0; 12];
        let _ = Matrix::new(&data, 4, 3).read_rows(&[1, 0], &mut [0.0; 8]);
    }

    #[test]
    fn iter_dataset_replays_in_the_same_order() {
        let data = [1.0, 2.0, 3.0, 4.0];
        let a = Matrix::new(&data[..2], 1, 2);
        let b = Matrix::new(&data[2..], 1, 2);
        let mut dataset = IterDataset::new([a, b].into_iter());

        let mut first = Vec::new();
        dataset
            .for_each_batch(&mut |m| first.push(m.as_slice().to_vec()))
            .unwrap();
        let mut second = Vec::new();
        dataset
            .for_each_batch(&mut |m| second.push(m.as_slice().to_vec()))
            .unwrap();
        assert_eq!(first, second);
    }

    /// A failing scan stops and hands its error back to the caller.
    #[test]
    fn scan_errors_propagate() {
        struct Failing;
        impl Dataset for Failing {
            type Error = &'static str;
            fn for_each_batch(
                &mut self,
                f: &mut (dyn FnMut(Matrix<'_>) + Send),
            ) -> Result<(), &'static str> {
                f(Matrix::vector(&[1.0, 2.0]));
                Err("disk on fire")
            }
        }
        let mut buf = Vec::new();
        let result = visit_work_batches(&mut Failing, 2, 4, &mut buf, |_| {});
        assert_eq!(result, Err("disk on fire"));
    }
}
