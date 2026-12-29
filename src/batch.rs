//! Batched nearest-neighbour search built on top of SGEMM and the pruning kernel.
//!
//! Every kernel takes an [`Exec`] and runs the same loops over the same
//! batches either way, so its output does not depend on the choice.

use std::collections::BinaryHeap;

use crate::adsampling::ADSamplingPruner;
use crate::common::{MINI_BATCH_SIZE, X_BATCH_SIZE, Y_BATCH_SIZE};
use crate::distance::{dot, l2_squared};
use crate::parallelism::Exec;
use crate::pdxearch::top1_partial_search;
use crate::utils::squared_norms_partial_into;

/// Compute `out[i * ldc + j] = dot(x[i, :effective_d], y[j, :effective_d])`; `ldc` is the
/// row stride of `out`, at least `batch_n_y`.
fn blas_dot_products(
    x_batch: &[f32], // batch_n_x × d row-major
    y_batch: &[f32], // batch_n_y × d row-major
    batch_n_x: usize,
    batch_n_y: usize,
    d: usize,
    effective_d: usize,
    out: &mut [f32], // batch_n_x rows of batch_n_y values, ldc apart
    ldc: usize,
    exec: Exec,
) {
    debug_assert!(x_batch.len() >= batch_n_x * d);
    debug_assert!(y_batch.len() >= batch_n_y * d);
    debug_assert!(ldc >= batch_n_y);
    debug_assert!(out.len() >= (batch_n_x - 1) * ldc + batch_n_y);
    // out = x[:, :effective_d] * y[:, :effective_d]^T ; both rows are d-wide.
    let gemm = |rows: usize, x: &[f32], c: &mut [f32]| {
        crate::gemm::sgemm_ld(
            false,
            true,
            rows,
            effective_d,
            batch_n_y,
            x,
            d,
            y_batch,
            d,
            c,
            ldc,
        );
    };

    // One single-threaded `sgemm_ld` call per mini-batch, so BLAS and Rayon
    // never run competing thread pools and both ways of running the loop make
    // the same calls.
    exec.chunks_mut(out, MINI_BATCH_SIZE * ldc)
        .enumerate()
        .for_each(|(mb, chunk)| {
            let r = mb * MINI_BATCH_SIZE;
            let rows = MINI_BATCH_SIZE.min(batch_n_x - r);
            gemm(rows, &x_batch[r * d..(r + rows) * d], chunk);
        });
}

/// Maximum bytes per distance/product matrix in a SOAR x-tile.
const SOAR_TILE_BYTES: usize = 64 << 20;

/// Rows per x-tile of the SOAR assignment: the x batch, capped so the kept distances stay
/// within [`SOAR_TILE_BYTES`].
fn soar_tile_rows(n_x: usize, n_y: usize) -> usize {
    (SOAR_TILE_BYTES / (4 * n_y.max(1)))
        .clamp(1, X_BATCH_SIZE)
        .min(n_x.max(1))
}

/// Primary and SOAR secondary centroid per vector, from two SGEMM passes.
///
/// Pass 1 computes every distance `D[r][c] = ‖x‖² + ‖c‖² − 2⟨x_r, c⟩` of an x-tile and keeps
/// it; the primary `c1` is its argmin, chosen exactly as [`find_nearest_neighbor`] chooses it.
/// With `r̂1 = (x − C[c1]) / ‖x − C[c1]‖` (zero when the vector sits on its centroid, which
/// reduces the choice to the second nearest) and `a = ⟨x, r̂1⟩`, pass 2 computes
/// `P[r][c] = ⟨r̂1, c⟩` and the secondary minimizes `D[r][c] + lambda · (a − P[r][c])²` over
/// `c ≠ c1`. With a single centroid the secondary is `u32::MAX`. `buf` is caller-owned scratch,
/// grown as needed and reused across calls.
pub fn find_soar_assignments(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    lambda: f32,
    out_primary: &mut [u32],
    out_secondary: &mut [u32],
    buf: &mut Vec<f32>,
    exec: Exec,
) {
    find_soar_replica_assignments(
        x,
        y,
        n_x,
        n_y,
        d,
        norms_x,
        norms_y,
        lambda,
        2,
        out_primary,
        out_secondary,
        buf,
        exec,
    );
}

/// SOAR assignments with a cumulative alignment penalty from all preceding residuals.
/// Secondary assignments are row-major, with `replicas - 1` slots per vector;
/// unavailable centroids are `u32::MAX`.
pub fn find_soar_replica_assignments(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    lambda: f32,
    replicas: usize,
    out_primary: &mut [u32],
    out_secondary: &mut [u32],
    buf: &mut Vec<f32>,
    exec: Exec,
) {
    assert!(replicas > 0);
    let secondaries = replicas - 1;
    assert!(out_primary.len() >= n_x);
    assert!(out_secondary.len() >= n_x * secondaries);
    debug_assert!(x.len() >= n_x * d);
    debug_assert!(y.len() >= n_y * d);
    debug_assert!(norms_x.len() >= n_x && norms_y.len() >= n_y);
    for v in out_primary.iter_mut().take(n_x) {
        *v = 0;
    }
    for v in out_secondary.iter_mut().take(n_x * secondaries) {
        *v = u32::MAX;
    }
    if n_x == 0 || n_y == 0 {
        return;
    }

    let tile = soar_tile_rows(n_x, n_y);
    let y_tile = Y_BATCH_SIZE.min(n_y);
    // Centroid-major tiles expose parallel work even when many centroids leave few x rows.
    // The two matrices each stay within SOAR_TILE_BYTES (except a single oversized row).
    let matrix_len = tile * n_y;
    let res_len = tile * d;
    let required = 2 * matrix_len + res_len + tile;
    if buf.len() < required {
        buf.resize(required, 0.0);
    }
    let (dist, rest) = buf.split_at_mut(matrix_len);
    let (prod, rest) = rest.split_at_mut(matrix_len);
    let (residuals, rest) = rest.split_at_mut(res_len);
    let (along, _) = rest.split_at_mut(tile);

    let mut i = 0;
    while i < n_x {
        let t = tile.min(n_x - i);
        let x_tile = &x[i * d..(i + t) * d];
        let primary = &mut out_primary[i..i + t];
        let secondary = &mut out_secondary[i * secondaries..(i + t) * secondaries];
        let block_len = t * y_tile;

        exec.chunks_mut(&mut dist[..t * n_y], block_len)
            .enumerate()
            .for_each(|(block, distances)| {
                let j = block * y_tile;
                let cols = distances.len() / t;
                blas_dot_products(
                    x_tile,
                    &y[j * d..(j + cols) * d],
                    t,
                    cols,
                    d,
                    d,
                    distances,
                    cols,
                    exec,
                );
                for (r, row) in distances.chunks_mut(cols).enumerate() {
                    for (c, value) in row.iter_mut().enumerate() {
                        *value = -2.0 * *value + norms_x[i + r] + norms_y[j + c];
                    }
                }
            });
        exec.iter_mut(primary).enumerate().for_each(|(r, idx)| {
            let mut best = f32::MAX;
            for (block, distances) in dist[..t * n_y].chunks(block_len).enumerate() {
                let cols = distances.len() / t;
                let row = &distances[r * cols..(r + 1) * cols];
                let mut min_v = f32::MAX;
                let mut min_c = 0;
                for (c, &value) in row.iter().enumerate() {
                    if value < min_v {
                        min_v = value;
                        min_c = c;
                    }
                }
                // Preserve nearest-neighbor's ordered tile reduction, including its clamp.
                if min_v < best {
                    best = min_v.max(0.0);
                    *idx = (block * y_tile + min_c) as u32;
                }
            }
        });
        if n_y == 1 || secondaries == 0 {
            i += t;
            continue;
        }

        for replica in 0..secondaries.min(n_y - 1) {
            exec.chunks_mut(&mut residuals[..t * d], d)
                .zip_iter_mut(&mut along[..t])
                .enumerate()
                .for_each(|(r, (residual, a))| {
                    let xr = &x_tile[r * d..(r + 1) * d];
                    let chosen = if replica == 0 {
                        primary[r]
                    } else {
                        secondary[r * secondaries + replica - 1]
                    };
                    let centroid = &y[chosen as usize * d..][..d];
                    let mut norm = 0.0_f32;
                    for k in 0..d {
                        let v = xr[k] - centroid[k];
                        residual[k] = v;
                        norm += v * v;
                    }
                    let norm = norm.sqrt();
                    if norm > 0.0 && norm.is_finite() {
                        let inv = 1.0 / norm;
                        for v in residual.iter_mut() {
                            *v *= inv;
                        }
                    } else {
                        residual.fill(0.0);
                    }
                    *a = xr.iter().zip(residual.iter()).map(|(p, q)| p * q).sum();
                });

            exec.chunks_mut(&mut prod[..t * n_y], block_len)
                .zip_chunks_mut(&mut dist[..t * n_y], block_len)
                .enumerate()
                .for_each(|(block, (costs, distances))| {
                    let j = block * y_tile;
                    let cols = costs.len() / t;
                    blas_dot_products(
                        &residuals[..t * d],
                        &y[j * d..(j + cols) * d],
                        t,
                        cols,
                        d,
                        d,
                        costs,
                        cols,
                        exec,
                    );
                    for (r, (row, distances)) in costs
                        .chunks_mut(cols)
                        .zip(distances.chunks_mut(cols))
                        .enumerate()
                    {
                        for (c, (value, distance)) in row.iter_mut().zip(distances).enumerate() {
                            let gap = along[r] - *value;
                            *distance += lambda * gap * gap;
                            let centroid = (j + c) as u32;
                            *value = if centroid == primary[r]
                                || secondary[r * secondaries..r * secondaries + replica]
                                    .contains(&centroid)
                            {
                                f32::MAX
                            } else {
                                *distance
                            };
                        }
                    }
                });
            exec.chunks_mut(secondary, secondaries)
                .enumerate()
                .for_each(|(r, assignments)| {
                    let mut best = f32::MAX;
                    for (block, costs) in prod[..t * n_y].chunks(block_len).enumerate() {
                        let cols = costs.len() / t;
                        for (c, &value) in costs[r * cols..(r + 1) * cols].iter().enumerate() {
                            if value < best {
                                best = value;
                                assignments[replica] = (block * y_tile + c) as u32;
                            }
                        }
                    }
                });
        }
        i += t;
    }
}

/// `(distance, centroid)` packed so that integer order is [`f32::total_cmp`] order on the distance,
/// then index order: a ranking with no ties between distinct centroids.
fn rank_key(distance: f32, centroid: u32) -> u64 {
    let bits = distance.to_bits();
    // `total_cmp`'s mapping: negatives flip every bit, the rest set the sign bit.
    let ordered = if bits >> 31 == 1 {
        !bits
    } else {
        bits | 1 << 31
    };
    (u64::from(ordered) << 32) | u64::from(centroid)
}

/// A shortlisted centroid: its index, its running SOAR cost and its pass-1 product with the row.
#[derive(Clone, Copy)]
struct Candidate {
    centroid: u32,
    cost: f32,
    dot: f32,
}

/// One row's working set in [`find_soar_replica_assignments_shortlist`], reused across rows.
struct ShortlistScratch {
    /// The row's pass-1 distance to every centroid.
    dist: Vec<f32>,
    /// The nearest non-primary centroids seen so far, largest [`rank_key`] on top.
    nearest: BinaryHeap<u64>,
    /// The unchosen candidates, ascending in centroid index.
    short: Vec<Candidate>,
}

impl ShortlistScratch {
    fn new(n_y: usize, m: usize) -> Self {
        Self {
            dist: vec![0.0; n_y],
            nearest: BinaryHeap::with_capacity(m),
            short: Vec::with_capacity(m),
        }
    }

    /// Fills the shortlist with the `m` centroids other than `primary` with the smallest
    /// [`rank_key`] of `dist`, ascending in centroid index; `dot(c)` is the row's pass-1 product
    /// with `c`.
    fn shortlist(&mut self, primary: usize, m: usize, dot: impl Fn(usize) -> f32) {
        let Self {
            dist,
            nearest,
            short,
        } = self;
        let candidate = |c: usize| Candidate {
            centroid: c as u32,
            cost: dist[c],
            dot: dot(c),
        };
        short.clear();
        if m + 1 == dist.len() {
            short.extend((0..dist.len()).filter(|&c| c != primary).map(candidate));
            return;
        }
        nearest.clear();
        for (c, &value) in dist.iter().enumerate() {
            if c == primary {
                continue;
            }
            let key = rank_key(value, c as u32);
            if nearest.len() < m {
                nearest.push(key);
            } else if let Some(mut top) = nearest.peek_mut()
                && key < *top
            {
                *top = key;
            }
        }
        short.extend(nearest.drain().map(|key| candidate(key as u32 as usize)));
        short.sort_unstable_by_key(|candidate| candidate.centroid);
    }

    /// Fills `slots` in order from the shortlist: each secondary adds its predecessor's alignment
    /// penalty to every unchosen candidate's cost and takes the first strict minimum. Slots past
    /// the shortlist, or past a row of non-finite costs, keep their value.
    fn choose(
        &mut self,
        slots: &mut [u32],
        primary: usize,
        primary_dot: f32,
        norm_x: f32,
        norms_y: &[f32],
        y: &[f32],
        d: usize,
        lambda: f32,
    ) {
        let short = &mut self.short;
        let (mut previous, mut dot_previous) = (primary, primary_dot);
        for slot in slots {
            // With `n = ‖x − y_p‖` and `r̂ = (x − y_p) / n` (zero when `n` is zero or not finite):
            // `⟨x, r̂⟩ = (‖x‖² − ⟨x, y_p⟩) / n` and `⟨r̂, y_c⟩ = (⟨x, y_c⟩ − ⟨y_p, y_c⟩) / n`.
            let squared = norm_x - 2.0 * dot_previous + norms_y[previous];
            let n1 = squared.max(0.0).sqrt();
            let inv = if n1 > 0.0 && n1.is_finite() {
                1.0 / n1
            } else {
                0.0
            };
            let along = (norm_x - dot_previous) * inv;
            let y_previous = &y[previous * d..][..d];
            let mut best = f32::MAX;
            let mut pick = None;
            for (s, candidate) in short.iter_mut().enumerate() {
                let g = dot(y_previous, &y[candidate.centroid as usize * d..][..d]);
                let gap = along - (candidate.dot - g) * inv;
                candidate.cost += lambda * gap * gap;
                if candidate.cost < best {
                    best = candidate.cost;
                    pick = Some(s);
                }
            }
            let Some(pick) = pick else {
                return;
            };
            let chosen = short.remove(pick);
            *slot = chosen.centroid;
            (previous, dot_previous) = (chosen.centroid as usize, chosen.dot);
        }
    }
}

/// SOAR assignments as [`find_soar_replica_assignments`], each secondary chosen among the row's
/// `candidates` nearest non-primary centroids by pass-1 distance (all of them when
/// `candidates ≥ n_y − 1`). Pass 1 and the primary are the reference's, tiles and clamp included;
/// a secondary costs `min(candidates, n_y − 1) · d` multiply-adds per row and no second GEMM.
/// Requires `replicas ≥ 2` and `n_y ≥ 2`.
pub(crate) fn find_soar_replica_assignments_shortlist(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    lambda: f32,
    replicas: usize,
    candidates: usize,
    out_primary: &mut [u32],
    out_secondary: &mut [u32],
    exec: Exec,
) {
    assert!(replicas >= 2 && n_y >= 2);
    let secondaries = replicas - 1;
    assert!(out_primary.len() >= n_x);
    assert!(out_secondary.len() >= n_x * secondaries);
    debug_assert!(x.len() >= n_x * d);
    debug_assert!(y.len() >= n_y * d);
    debug_assert!(norms_x.len() >= n_x && norms_y.len() >= n_y);
    for v in out_primary.iter_mut().take(n_x) {
        *v = 0;
    }
    for v in out_secondary.iter_mut().take(n_x * secondaries) {
        *v = u32::MAX;
    }
    if n_x == 0 {
        return;
    }
    let m = candidates.min(n_y - 1);

    // The tiles of `find_soar_replica_assignments`, so pass 1 runs the same SGEMM calls.
    let tile = soar_tile_rows(n_x, n_y);
    let y_tile = Y_BATCH_SIZE.min(n_y);
    let mut dots = vec![0.0_f32; tile * n_y];

    let mut i = 0;
    while i < n_x {
        let t = tile.min(n_x - i);
        let x_tile = &x[i * d..(i + t) * d];
        let primary = &mut out_primary[i..i + t];
        let secondary = &mut out_secondary[i * secondaries..(i + t) * secondaries];
        let block_len = t * y_tile;
        let dots = &mut dots[..t * n_y];

        // Pass 1: centroid-major blocks of `⟨x, y_c⟩`.
        exec.chunks_mut(dots, block_len)
            .enumerate()
            .for_each(|(block, products)| {
                let j = block * y_tile;
                let cols = products.len() / t;
                blas_dot_products(
                    x_tile,
                    &y[j * d..(j + cols) * d],
                    t,
                    cols,
                    d,
                    d,
                    products,
                    cols,
                    exec,
                );
            });
        let dots = &*dots;
        // Row `r`'s product with centroid `c`.
        let dot_at = |r: usize, c: usize| {
            let block = c / y_tile;
            let cols = y_tile.min(n_y - block * y_tile);
            dots[block * block_len + r * cols + c - block * y_tile]
        };

        exec.iter_mut(primary)
            .zip_chunks_mut(secondary, secondaries)
            .enumerate()
            .for_each_init(
                || ShortlistScratch::new(n_y, m),
                |scratch, (r, (first, slots))| {
                    let norm_x = norms_x[i + r];
                    // Distances and the primary, reduced block by block as pass 1 of
                    // `find_soar_replica_assignments` reduces them, clamp included.
                    let mut best = f32::MAX;
                    for (block, products) in dots.chunks(block_len).enumerate() {
                        let j = block * y_tile;
                        let cols = products.len() / t;
                        let row = &products[r * cols..(r + 1) * cols];
                        let mut min_v = f32::MAX;
                        let mut min_c = 0;
                        let dist = &mut scratch.dist[j..j + cols];
                        for (c, (out, &dot)) in dist.iter_mut().zip(row).enumerate() {
                            let value = -2.0 * dot + norm_x + norms_y[j + c];
                            *out = value;
                            if value < min_v {
                                min_v = value;
                                min_c = c;
                            }
                        }
                        if min_v < best {
                            best = min_v.max(0.0);
                            *first = (j + min_c) as u32;
                        }
                    }
                    if m == 0 {
                        return;
                    }
                    let first = *first as usize;
                    scratch.shortlist(first, m, |c| dot_at(r, c));
                    scratch.choose(
                        slots,
                        first,
                        dot_at(r, first),
                        norm_x,
                        norms_y,
                        y,
                        d,
                        lambda,
                    );
                },
            );
        i += t;
    }
}

/// Brute-force top-1 nearest-centroid search via batched SGEMM.
///
/// A task takes [`MINI_BATCH_SIZE`] rows against every centroid and scans their
/// products while they are in its cache.
pub fn find_nearest_neighbor(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    out_knn: &mut [u32],
    out_distances: &mut [f32],
    exec: Exec,
) {
    nearest_by_mini_batch(
        &x[..n_x * d],
        &y[..n_y * d],
        d,
        Some(&norms_x[..n_x]),
        &norms_y[..n_y],
        &mut out_knn[..n_x],
        &mut out_distances[..n_x],
        exec,
    );
}

/// [`find_nearest_neighbor`] with the counts taken from the slices. Without
/// `norms_x`, each task takes the norms of its rows as it gets to them, which
/// suits rows seen once.
pub(crate) fn nearest_by_mini_batch(
    x: &[f32],
    y: &[f32],
    d: usize,
    norms_x: Option<&[f32]>,
    norms_y: &[f32],
    out_knn: &mut [u32],
    out_distances: &mut [f32],
    exec: Exec,
) {
    exec.chunks_mut(out_knn, MINI_BATCH_SIZE)
        .zip_chunks_mut(out_distances, MINI_BATCH_SIZE)
        .enumerate()
        .for_each_init(Vec::new, |products, (mb, (knn, distances))| {
            let (first, n) = (mb * MINI_BATCH_SIZE, knn.len());
            let x = &x[first * d..(first + n) * d];
            let mut own_norms = [0.0_f32; MINI_BATCH_SIZE];
            let norms_x = match norms_x {
                Some(norms_x) => &norms_x[first..first + n],
                None => {
                    squared_norms_partial_into(x, d, d, &mut own_norms[..n]);
                    &own_norms[..n]
                }
            };
            nearest_of_rows(x, y, d, norms_x, norms_y, knn, distances, products);
        });
}

/// The nearest of the centroids `y` to each row of `x`, on the calling thread.
fn nearest_of_rows(
    x: &[f32],
    y: &[f32],
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    knn: &mut [u32],
    distances: &mut [f32],
    products: &mut Vec<f32>,
) {
    distances.fill(f32::MAX);
    knn.fill(0);
    for (batch, (y, norms_y)) in centroid_batches(y, norms_y, d).enumerate() {
        let rows = row_products(x, y, d, d, products).zip(norms_x);
        for ((row, &norm_x), (best_idx, best_d)) in
            rows.zip(knn.iter_mut().zip(distances.iter_mut()))
        {
            let mut min_v = f32::MAX;
            let mut min_c = 0;
            for (c, (product, &norm_y)) in row.iter().zip(norms_y).enumerate() {
                let v = -2.0 * product + norm_x + norm_y;
                if v < min_v {
                    min_v = v;
                    min_c = c;
                }
            }
            if min_v < *best_d {
                *best_d = min_v.max(0.0);
                *best_idx = (batch * Y_BATCH_SIZE + min_c) as u32;
            }
        }
    }
}

/// The centroids `y` and their norms, [`Y_BATCH_SIZE`] at a time.
fn centroid_batches<'a>(
    y: &'a [f32],
    norms_y: &'a [f32],
    d: usize,
) -> impl Iterator<Item = (&'a [f32], &'a [f32])> {
    y.chunks(Y_BATCH_SIZE * d).zip(norms_y.chunks(Y_BATCH_SIZE))
}

/// The dot products of every row of `x` with every row of `y` over their leading
/// `effective_d` dimensions, a row of `x` at a time. `products` is scratch.
fn row_products<'a>(
    x: &[f32],
    y: &[f32],
    d: usize,
    effective_d: usize,
    products: &'a mut Vec<f32>,
) -> std::slice::ChunksExactMut<'a, f32> {
    let (n_x, n_y) = (x.len() / d, y.len() / d);
    // The product overwrites what it is given, so the scratch only ever grows.
    if products.len() < n_x * n_y {
        products.resize(n_x * n_y, 0.0);
    }
    let products = &mut products[..n_x * n_y];
    crate::gemm::sgemm_ld(
        false,
        true,
        n_x,
        effective_d,
        n_y,
        x,
        d,
        y,
        d,
        products,
        n_y,
    );
    products.chunks_exact_mut(n_y)
}

/// k-nearest neighbours brute-force via batched SGEMM.
pub fn find_k_nearest_neighbors(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    norms_x: &[f32],
    norms_y: &[f32],
    k: usize,
    out_knn: &mut [u32],       // n_x × k
    out_distances: &mut [f32], // n_x × k
    exec: Exec,
) {
    for v in out_distances.iter_mut() {
        *v = f32::MAX;
    }
    for v in out_knn.iter_mut() {
        *v = u32::MAX;
    }

    let mut buf = vec![0.0_f32; X_BATCH_SIZE * Y_BATCH_SIZE];

    let mut i = 0;
    while i < n_x {
        let batch_n_x = X_BATCH_SIZE.min(n_x - i);
        let batch_x_p = &x[i * d..(i + batch_n_x) * d];

        let mut j = 0;
        while j < n_y {
            let batch_n_y = Y_BATCH_SIZE.min(n_y - j);
            let batch_y_p = &y[j * d..(j + batch_n_y) * d];

            blas_dot_products(
                batch_x_p,
                batch_y_p,
                batch_n_x,
                batch_n_y,
                d,
                d,
                &mut buf[..batch_n_x * batch_n_y],
                batch_n_y,
                exec,
            );

            // Per row: convert dot to L2 then merge into the current top-k for that query.
            // We split out_distances/out_knn into row-sized chunks for safe parallelism.
            let i_base = i;
            let j_base = j;
            let bn_y = batch_n_y;
            let nx = norms_x;
            let ny = norms_y;

            let buf_slice = &mut buf[..batch_n_x * bn_y];
            let dist_window = &mut out_distances[i_base * k..(i_base + batch_n_x) * k];
            let knn_window = &mut out_knn[i_base * k..(i_base + batch_n_x) * k];

            exec.chunks_mut(buf_slice, bn_y)
                .zip_chunks_mut(dist_window, k)
                .zip_chunks_mut(knn_window, k)
                .enumerate()
                .for_each(|(r, ((row, dist_row), knn_row))| {
                    let norm_x_i = nx[i_base + r];
                    for c in 0..bn_y {
                        row[c] = -2.0 * row[c] + norm_x_i + ny[j_base + c];
                    }

                    let mut candidates: Vec<(f32, u32)> = Vec::with_capacity(k + bn_y);
                    for ki in 0..k {
                        if dist_row[ki] < f32::MAX {
                            candidates.push((dist_row[ki], knn_row[ki]));
                        }
                    }
                    for c in 0..bn_y {
                        candidates.push((row[c], (j_base + c) as u32));
                    }
                    let actual_k = k.min(candidates.len());
                    candidates
                        .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    for ki in 0..actual_k {
                        dist_row[ki] = candidates[ki].0.max(0.0);
                        knn_row[ki] = candidates[ki].1;
                    }
                    for ki in actual_k..k {
                        dist_row[ki] = f32::MAX;
                        knn_row[ki] = u32::MAX;
                    }
                });

            j += batch_n_y;
        }
        i += batch_n_x;
    }
}

/// GEMM + ADSampling/PDX pruning. `norms_x_partial` and `norms_y_partial` are
/// squared L2 norms restricted to the first `partial_d` dimensions.
/// `out_knn` / `out_distances` come in seeded from the previous iteration and
/// are refined in place; with no centroids they stay as they are. Tasks are as in
/// [`find_nearest_neighbor`].
pub fn find_nearest_neighbor_with_pruning(
    x: &[f32],
    y: &[f32],
    n_x: usize,
    n_y: usize,
    d: usize,
    vertical_d: usize,
    horizontal_d: usize,
    norms_x_partial: &[f32],
    norms_y_partial: &[f32],
    out_knn: &mut [u32],
    out_distances: &mut [f32],
    pruner: &ADSamplingPruner,
    partial_d: usize,
    out_not_pruned_counts: &mut [usize],
    exec: Exec,
) {
    if n_y == 0 {
        return;
    }
    let (y, norms_y_partial) = (&y[..n_y * d], &norms_y_partial[..n_y]);
    exec.chunks_mut(&mut out_knn[..n_x], MINI_BATCH_SIZE)
        .zip_chunks_mut(&mut out_distances[..n_x], MINI_BATCH_SIZE)
        .zip_chunks_mut(&mut out_not_pruned_counts[..n_x], MINI_BATCH_SIZE)
        .enumerate()
        .for_each_init(
            || (Vec::new(), Vec::new()),
            |(products, positions), (mb, ((knn, distances), not_pruned))| {
                let first = mb * MINI_BATCH_SIZE;
                let x = &x[first * d..(first + knn.len()) * d];
                let norms_x = &norms_x_partial[first..first + knn.len()];
                // Distances to the centroids the rows come in assigned to.
                let rows = x.chunks_exact(d);
                for ((row, &centroid), distance) in rows.zip(&*knn).zip(distances.iter_mut()) {
                    *distance = l2_squared(&y[centroid as usize * d..][..d], row);
                }
                let batches = centroid_batches(y, norms_y_partial, d);
                for (batch, (batch_y, norms_y)) in batches.enumerate() {
                    let products = row_products(x, batch_y, d, partial_d, products);
                    for (r, row) in products.enumerate() {
                        // Iterate over zipped slices (no bounds checks, no
                        // aliasing) so that the conversion to partial distances
                        // vectorizes.
                        for (value, &norm_y) in row.iter_mut().zip(norms_y) {
                            *value = norms_x[r] + norm_y - 2.0 * *value;
                        }
                        let (nearest, count) = top1_partial_search(
                            pruner,
                            &x[r * d..][..d],
                            batch_y,
                            norms_y.len(),
                            d,
                            vertical_d,
                            horizontal_d,
                            row,
                            partial_d,
                            knn[r],
                            distances[r],
                            (batch * Y_BATCH_SIZE) as u32,
                            positions,
                        );
                        not_pruned[r] += count;
                        knn[r] = nearest.index;
                        distances[r] = nearest.distance.max(0.0);
                    }
                }
            },
        );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A search over no centroids finds nothing and leaves what it refines as it is.
    #[test]
    fn no_centroids_leave_the_outputs_as_they_are() {
        let (n, d) = (3, 128);
        let x = vec![1.0; n * d];
        let pruner = ADSamplingPruner::new(d, 1.5, 42);
        let (mut knn, mut distances, mut kept) = ([5; 3], [7.0; 3], [0; 3]);
        find_nearest_neighbor_with_pruning(
            &x,
            &[],
            n,
            0,
            d,
            64,
            64,
            &[1.0; 3],
            &[],
            &mut knn,
            &mut distances,
            &pruner,
            16,
            &mut kept,
            Exec::Sequential,
        );
        assert_eq!((knn, distances), ([5; 3], [7.0; 3]));
    }

    /// Rows past the last whole mini-batch included.
    #[test]
    fn norms_taken_on_the_way_find_the_same_neighbors() {
        let (n, d, k) = (2 * MINI_BATCH_SIZE + 17, 12, 30);
        let rows = crate::make_blobs(n + k, d, k, true, 1.0, 10.0, 3);
        let (x, y) = rows.split_at(n * d);
        let norms = |rows: &[f32]| {
            let mut norms = vec![0.0; rows.len() / d];
            squared_norms_partial_into(rows, d, d, &mut norms);
            norms
        };
        let (norms_x, norms_y) = (norms(x), norms(y));
        let nearest = |norms_x: Option<&[f32]>| {
            let (mut knn, mut distances) = (vec![0; n], vec![0.0; n]);
            let exec = Exec::Sequential;
            nearest_by_mini_batch(x, y, d, norms_x, &norms_y, &mut knn, &mut distances, exec);
            (knn, distances)
        };
        assert_eq!(nearest(None), nearest(Some(&norms_x)));
    }
}
