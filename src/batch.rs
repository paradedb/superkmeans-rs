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

/// Grow `buf` so one SGEMM batch (up to `X_BATCH_SIZE × Y_BATCH_SIZE`, clamped
/// to the problem size) fits. The buffer is caller-owned and reused across
/// calls, so this avoids re-allocating (and page-faulting) it every iteration.
/// The GEMM writes the used region with beta=0, so stale contents are fine.
fn ensure_buf(buf: &mut Vec<f32>, n_x: usize, n_y: usize) {
    let required = X_BATCH_SIZE.min(n_x) * Y_BATCH_SIZE.min(n_y);
    if buf.len() < required {
        buf.resize(required, 0.0);
    }
}

/// Brute-force top-1 nearest-centroid search via batched SGEMM.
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
    buf: &mut Vec<f32>,
    exec: Exec,
) {
    for v in out_distances.iter_mut().take(n_x) {
        *v = f32::MAX;
    }
    for v in out_knn.iter_mut().take(n_x) {
        *v = 0;
    }

    ensure_buf(buf, n_x, n_y);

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

            let dist_window = &mut out_distances[i..i + batch_n_x];
            let knn_window = &mut out_knn[i..i + batch_n_x];
            let nx = norms_x;
            let ny = norms_y;
            let j_off = j;

            exec.chunks_mut(&mut buf[..batch_n_x * batch_n_y], batch_n_y)
                .zip_iter_mut(dist_window)
                .zip_iter_mut(knn_window)
                .enumerate()
                .for_each(|(r, ((row, best_d), best_idx))| {
                    let norm_x_i = nx[i + r];
                    let mut min_v = f32::MAX;
                    let mut min_c: u32 = 0;
                    for c in 0..batch_n_y {
                        let v = -2.0 * row[c] + norm_x_i + ny[j_off + c];
                        row[c] = v;
                        if v < min_v {
                            min_v = v;
                            min_c = c as u32;
                        }
                    }
                    if min_v < *best_d {
                        *best_d = min_v.max(0.0);
                        *best_idx = j_off as u32 + min_c;
                    }
                });

            j += batch_n_y;
        }
        i += batch_n_x;
    }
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
/// are refined in place.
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
    buf: &mut Vec<f32>,
    exec: Exec,
) {
    ensure_buf(buf, n_x, n_y);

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
                partial_d,
                &mut buf[..batch_n_x * batch_n_y],
                batch_n_y,
                exec,
            );

            let i_base = i;
            let j_base = j;
            let bn_y = batch_n_y;
            let nx = norms_x_partial;
            let ny = norms_y_partial;

            let buf_slice = &mut buf[..batch_n_x * bn_y];
            let knn_window = &mut out_knn[i_base..i_base + batch_n_x];
            let dist_window = &mut out_distances[i_base..i_base + batch_n_x];
            let npc_window = &mut out_not_pruned_counts[i_base..i_base + batch_n_x];

            exec.chunks_mut(buf_slice, bn_y)
                .zip_iter_mut(knn_window)
                .zip_iter_mut(dist_window)
                .zip_iter_mut(npc_window)
                .enumerate()
                // Reuse one `positions` scratch buffer per worker thread instead
                // of allocating a Vec per row; top1_partial_search clears it.
                .for_each_init(
                    || Vec::<u32>::with_capacity(bn_y),
                    |positions, (r, (((row, knn), dist), npc))| {
                        let i_idx = i_base + r;
                        let norm_x_i = nx[i_idx];
                        // Convert raw dot products to partial L2 distances. Iterate
                        // over zipped slices (no bounds checks, no aliasing) so the
                        // autovectorizer emits a SIMD FMA loop — the Rust equivalent
                        // of the C++ `SKM_VECTORIZE_LOOP` conversion pass.
                        for (rv, &ny_c) in row.iter_mut().zip(&ny[j_base..j_base + bn_y]) {
                            *rv = norm_x_i + ny_c - 2.0 * *rv;
                        }
                        let data_p = &x[i_idx * d..i_idx * d + d];
                        let prev_assignment = *knn;
                        let dist_to_prev = if j_base == 0 {
                            let other_start = prev_assignment as usize * d;
                            l2_squared(&y[other_start..other_start + d], data_p)
                        } else {
                            *dist
                        };

                        let (assignment, local_not_pruned) = top1_partial_search(
                            pruner,
                            data_p,
                            batch_y_p,
                            bn_y,
                            d,
                            vertical_d,
                            horizontal_d,
                            row,
                            partial_d,
                            prev_assignment,
                            dist_to_prev,
                            j_base as u32,
                            positions,
                        );
                        *npc += local_not_pruned;
                        *knn = assignment.index;
                        *dist = assignment.distance.max(0.0);
                    },
                );

            j += batch_n_y;
        }
        i += batch_n_x;
    }
}

const SMALL_BUCKET_THRESHOLD: usize = 8;

struct BucketChunk {
    meso: usize,
    start: usize,
    len: usize,
}

struct MesoBuckets {
    offsets: Vec<usize>,
    bucket_rows: Vec<u32>,
    entry_for_probe: Vec<u32>,
    chunks: Vec<BucketChunk>,
}

#[derive(Clone, Copy, Default)]
struct RoutedCandidate {
    key: u64,
    centroid: u32,
    dist: f32,
    dot: f32,
}

impl PartialEq for RoutedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for RoutedCandidate {}

impl PartialOrd for RoutedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RoutedCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
    }
}

fn push_top_key(heap: &mut BinaryHeap<u64>, cap: usize, key: u64) {
    if heap.len() < cap {
        heap.push(key);
    } else if let Some(mut top) = heap.peek_mut()
        && key < *top
    {
        *top = key;
    }
}

fn push_top_candidate(heap: &mut BinaryHeap<RoutedCandidate>, cap: usize, item: RoutedCandidate) {
    if heap.len() < cap {
        heap.push(item);
    } else if let Some(mut top) = heap.peek_mut()
        && item.key < top.key
    {
        *top = item;
    }
}

fn select_top_meso_tile(
    x_tile: &[f32],
    meso: &[f32],
    t: usize,
    n_meso: usize,
    d: usize,
    norms_x_tile: &[f32],
    norms_meso: &[f32],
    p: usize,
    probed: &mut [u32],
    meso_buf: &mut Vec<f32>,
    exec: Exec,
) {
    if t < SMALL_BUCKET_THRESHOLD {
        exec.chunks_mut(probed, p).enumerate().for_each_init(
            || BinaryHeap::<u64>::with_capacity(p),
            |heap, (r, probed_row)| {
                let xr = &x_tile[r * d..(r + 1) * d];
                let norm_x = norms_x_tile[r];
                if p == 1 {
                    let mut best_key = u64::MAX;
                    for m in 0..n_meso {
                        let d_val =
                            -2.0 * dot(xr, &meso[m * d..(m + 1) * d]) + norm_x + norms_meso[m];
                        let key = rank_key(d_val, m as u32);
                        if key < best_key {
                            best_key = key;
                        }
                    }
                    probed_row[0] = best_key as u32;
                } else {
                    heap.clear();
                    for m in 0..n_meso {
                        let d_val =
                            -2.0 * dot(xr, &meso[m * d..(m + 1) * d]) + norm_x + norms_meso[m];
                        push_top_key(heap, p, rank_key(d_val, m as u32));
                    }
                    for (dst, key) in probed_row.iter_mut().zip(heap.drain()) {
                        *dst = key as u32;
                    }
                    probed_row.sort_unstable();
                }
            },
        );
        return;
    }

    let y_step = Y_BATCH_SIZE.min(n_meso);
    let required = t * y_step;
    if meso_buf.len() < required {
        meso_buf.resize(required, 0.0);
    }

    if p == 1 {
        let mut best_keys = vec![u64::MAX; t];
        let mut j = 0;
        while j < n_meso {
            let cols = Y_BATCH_SIZE.min(n_meso - j);
            blas_dot_products(
                x_tile,
                &meso[j * d..(j + cols) * d],
                t,
                cols,
                d,
                d,
                &mut meso_buf[..t * cols],
                cols,
                exec,
            );
            exec.chunks_mut(&mut meso_buf[..t * cols], cols)
                .zip_iter_mut(&mut best_keys)
                .enumerate()
                .for_each(|(r, (row, best_key))| {
                    let norm_x = norms_x_tile[r];
                    let mut local_best = *best_key;
                    for (c, &dot_val) in row.iter().enumerate() {
                        let dist = -2.0 * dot_val + norm_x + norms_meso[j + c];
                        let key = rank_key(dist, (j + c) as u32);
                        if key < local_best {
                            local_best = key;
                        }
                    }
                    *best_key = local_best;
                });
            j += cols;
        }
        for (dst, &key) in probed.iter_mut().zip(&best_keys) {
            *dst = key as u32;
        }
        return;
    }

    if n_meso <= Y_BATCH_SIZE {
        blas_dot_products(
            x_tile,
            meso,
            t,
            n_meso,
            d,
            d,
            &mut meso_buf[..t * n_meso],
            n_meso,
            exec,
        );
        exec.chunks_mut(&mut meso_buf[..t * n_meso], n_meso)
            .zip_chunks_mut(probed, p)
            .enumerate()
            .for_each_init(
                || BinaryHeap::<u64>::with_capacity(p),
                |heap, (r, (row, probed_row))| {
                    let norm_x = norms_x_tile[r];
                    heap.clear();
                    for (m, &dot_val) in row.iter().enumerate() {
                        let dist = -2.0 * dot_val + norm_x + norms_meso[m];
                        push_top_key(heap, p, rank_key(dist, m as u32));
                    }
                    for (dst, key) in probed_row.iter_mut().zip(heap.drain()) {
                        *dst = key as u32;
                    }
                    probed_row.sort_unstable();
                },
            );
        return;
    }

    let mut top_keys = vec![0_u64; t * p];
    let mut top_lens = vec![0_usize; t];
    let mut j = 0;
    while j < n_meso {
        let cols = Y_BATCH_SIZE.min(n_meso - j);
        let is_last = j + cols == n_meso;
        blas_dot_products(
            x_tile,
            &meso[j * d..(j + cols) * d],
            t,
            cols,
            d,
            d,
            &mut meso_buf[..t * cols],
            cols,
            exec,
        );
        exec.chunks_mut(&mut meso_buf[..t * cols], cols)
            .zip_chunks_mut(&mut top_keys, p)
            .zip_iter_mut(&mut top_lens)
            .zip_chunks_mut(probed, p)
            .enumerate()
            .for_each_init(
                || BinaryHeap::<u64>::with_capacity(p),
                |heap, (r, (((row, keys_slot), len_slot), probed_row))| {
                    let norm_x = norms_x_tile[r];
                    heap.clear();
                    for &k in &keys_slot[..*len_slot] {
                        heap.push(k);
                    }
                    for (c, &dot_val) in row.iter().enumerate() {
                        let dist = -2.0 * dot_val + norm_x + norms_meso[j + c];
                        push_top_key(heap, p, rank_key(dist, (j + c) as u32));
                    }
                    if is_last {
                        for (dst, key) in probed_row.iter_mut().zip(heap.drain()) {
                            *dst = key as u32;
                        }
                        probed_row.sort_unstable();
                    } else {
                        let mut count = 0;
                        for key in heap.drain() {
                            keys_slot[count] = key;
                            count += 1;
                        }
                        *len_slot = count;
                    }
                },
            );
        j += cols;
    }
}

fn build_meso_buckets(probed: &[u32], t: usize, p: usize, n_meso: usize) -> MesoBuckets {
    let total = t * p;
    let mut counts = vec![0_usize; n_meso];
    for &m in &probed[..total] {
        counts[m as usize] += 1;
    }
    let mut offsets = vec![0_usize; n_meso + 1];
    for m in 0..n_meso {
        offsets[m + 1] = offsets[m] + counts[m];
    }
    let mut cursor = offsets[..n_meso].to_vec();
    let mut bucket_rows = vec![0_u32; total];
    let mut entry_for_probe = vec![0_u32; total];
    for r in 0..t {
        let base = r * p;
        for slot in 0..p {
            let m = probed[base + slot] as usize;
            let pos = cursor[m];
            cursor[m] += 1;
            bucket_rows[pos] = r as u32;
            entry_for_probe[base + slot] = pos as u32;
        }
    }
    let mut chunks = Vec::with_capacity(n_meso + total / MINI_BATCH_SIZE);
    for m in 0..n_meso {
        let mut pos = offsets[m];
        let end = offsets[m + 1];
        while pos < end {
            let len = MINI_BATCH_SIZE.min(end - pos);
            chunks.push(BucketChunk {
                meso: m,
                start: pos,
                len,
            });
            pos += len;
        }
    }
    MesoBuckets {
        offsets,
        bucket_rows,
        entry_for_probe,
        chunks,
    }
}

fn gather_rows(x_tile: &[f32], rows: &[u32], d: usize, out: &mut Vec<f32>) {
    let needed = rows.len() * d;
    if out.len() < needed {
        out.resize(needed, 0.0);
    }
    for (dst_r, &src_r) in rows.iter().enumerate() {
        let src = src_r as usize * d;
        out[dst_r * d..(dst_r + 1) * d].copy_from_slice(&x_tile[src..src + d]);
    }
}

fn soar_routed_tile_rows(n_x: usize, p: usize, max_keep: usize) -> usize {
    let bytes_per_row = p
        .saturating_mul(max_keep)
        .saturating_mul(std::mem::size_of::<RoutedCandidate>())
        .max(1);
    (SOAR_TILE_BYTES / bytes_per_row)
        .clamp(1, X_BATCH_SIZE)
        .min(n_x.max(1))
}

/// Two-stage meso-to-fine top-1 nearest-centroid search over the `meso_probes`
/// nearest meso clusters.
pub fn find_nearest_neighbor_routed(
    x: &[f32],
    meso: &[f32],
    fine: &[f32],
    meso_offsets: &[usize],
    n_x: usize,
    n_meso: usize,
    n_fine: usize,
    d: usize,
    norms_x: &[f32],
    norms_meso: &[f32],
    norms_fine: &[f32],
    meso_probes: usize,
    out_knn: &mut [u32],
    exec: Exec,
) {
    assert!(meso_probes > 0, "meso_probes must be positive");
    assert!(out_knn.len() >= n_x);
    debug_assert_eq!(meso_offsets.len(), n_meso + 1);
    for v in out_knn.iter_mut().take(n_x) {
        *v = 0;
    }
    if n_x == 0 || n_meso == 0 || n_fine == 0 {
        return;
    }
    if meso_probes >= n_meso {
        let mut distances = vec![0.0_f32; n_x];
        let mut buf = Vec::new();
        find_nearest_neighbor(
            x,
            fine,
            n_x,
            n_fine,
            d,
            norms_x,
            norms_fine,
            out_knn,
            &mut distances,
            &mut buf,
            exec,
        );
        return;
    }

    let p = meso_probes;
    let mut meso_buf = Vec::new();
    let mut probed = Vec::new();

    let mut i = 0;
    while i < n_x {
        let t = X_BATCH_SIZE.min(n_x - i);
        let x_tile = &x[i * d..(i + t) * d];
        let norms_x_tile = &norms_x[i..i + t];
        probed.resize(t * p, 0);

        select_top_meso_tile(
            x_tile,
            meso,
            t,
            n_meso,
            d,
            norms_x_tile,
            norms_meso,
            p,
            &mut probed[..t * p],
            &mut meso_buf,
            exec,
        );

        let out_tile = &mut out_knn[i..i + t];
        if t * p < n_meso * SMALL_BUCKET_THRESHOLD {
            let probed_slice = &probed[..t * p];
            exec.iter_mut(out_tile).enumerate().for_each(|(r, dst)| {
                let xr = &x_tile[r * d..(r + 1) * d];
                let norm_x = norms_x_tile[r];
                let mut best_key = u64::MAX;
                for &m in &probed_slice[r * p..(r + 1) * p] {
                    let m = m as usize;
                    for c in meso_offsets[m]..meso_offsets[m + 1] {
                        let dist =
                            -2.0 * dot(xr, &fine[c * d..(c + 1) * d]) + norm_x + norms_fine[c];
                        let key = rank_key(dist, c as u32);
                        if key < best_key {
                            best_key = key;
                        }
                    }
                }
                if best_key != u64::MAX {
                    *dst = best_key as u32;
                }
            });
            i += t;
            continue;
        }

        let buckets = build_meso_buckets(&probed[..t * p], t, p, n_meso);
        let mut entry_results = vec![u64::MAX; t * p];
        {
            let mut result_slices: Vec<&mut [u64]> = Vec::with_capacity(buckets.chunks.len());
            let mut rest = &mut entry_results[..];
            for chunk in &buckets.chunks {
                let (head, tail) = rest.split_at_mut(chunk.len);
                result_slices.push(head);
                rest = tail;
            }
            let chunks = &buckets.chunks;
            let bucket_rows = &buckets.bucket_rows;
            exec.iter_mut(&mut result_slices).enumerate().for_each_init(
                || (Vec::<f32>::new(), Vec::<f32>::new()),
                |(x_gather, gemm_buf), (chunk_idx, out_slice)| {
                    let chunk = &chunks[chunk_idx];
                    let fine_start = meso_offsets[chunk.meso];
                    let fine_end = meso_offsets[chunk.meso + 1];
                    let fine_m = fine_end - fine_start;
                    if fine_m == 0 {
                        return;
                    }
                    let rows = &bucket_rows[chunk.start..chunk.start + chunk.len];
                    gather_rows(x_tile, rows, d, x_gather);

                    let y_step = Y_BATCH_SIZE.min(fine_m);
                    let needed = chunk.len * y_step;
                    if gemm_buf.len() < needed {
                        gemm_buf.resize(needed, 0.0);
                    }

                    let mut j = 0;
                    while j < fine_m {
                        let cols = Y_BATCH_SIZE.min(fine_m - j);
                        let y_offset = fine_start + j;
                        crate::gemm::sgemm_ld(
                            false,
                            true,
                            chunk.len,
                            d,
                            cols,
                            &x_gather[..chunk.len * d],
                            d,
                            &fine[y_offset * d..(y_offset + cols) * d],
                            d,
                            &mut gemm_buf[..chunk.len * cols],
                            cols,
                        );
                        for local_r in 0..chunk.len {
                            let norm_x = norms_x_tile[rows[local_r] as usize];
                            let dot_row = &gemm_buf[local_r * cols..(local_r + 1) * cols];
                            let mut best_key = out_slice[local_r];
                            for (c, &dot_val) in dot_row.iter().enumerate() {
                                let global_c = y_offset + c;
                                let dist = -2.0 * dot_val + norm_x + norms_fine[global_c];
                                let key = rank_key(dist, global_c as u32);
                                if key < best_key {
                                    best_key = key;
                                }
                            }
                            out_slice[local_r] = best_key;
                        }
                        j += cols;
                    }
                },
            );
        }

        let entry_for_probe = &buckets.entry_for_probe;
        let entry_results = &entry_results;
        exec.iter_mut(out_tile).enumerate().for_each(|(r, dst)| {
            let mut best_key = u64::MAX;
            for &entry in &entry_for_probe[r * p..(r + 1) * p] {
                let key = entry_results[entry as usize];
                if key < best_key {
                    best_key = key;
                }
            }
            if best_key != u64::MAX {
                *dst = best_key as u32;
            }
        });

        i += t;
    }
}

/// Two-stage meso-to-fine SOAR replica assignment over the `meso_probes`
/// nearest meso clusters.
pub fn find_soar_replica_assignments_routed(
    x: &[f32],
    meso: &[f32],
    fine: &[f32],
    meso_offsets: &[usize],
    n_x: usize,
    n_meso: usize,
    n_fine: usize,
    d: usize,
    norms_x: &[f32],
    norms_meso: &[f32],
    norms_fine: &[f32],
    meso_probes: usize,
    lambda: f32,
    replicas: usize,
    candidates: usize,
    out_primary: &mut [u32],
    out_secondary: &mut [u32],
    exec: Exec,
) {
    assert!(meso_probes > 0, "meso_probes must be positive");
    assert!(replicas > 0, "replicas must be positive");
    let secondaries = replicas - 1;
    assert!(out_primary.len() >= n_x);
    assert!(out_secondary.len() >= n_x * secondaries);
    debug_assert_eq!(meso_offsets.len(), n_meso + 1);
    for v in out_primary.iter_mut().take(n_x) {
        *v = 0;
    }
    for v in out_secondary.iter_mut().take(n_x * secondaries) {
        *v = u32::MAX;
    }
    if n_x == 0 || n_meso == 0 || n_fine == 0 {
        return;
    }
    if replicas < 2 || n_fine < 2 {
        find_nearest_neighbor_routed(
            x,
            meso,
            fine,
            meso_offsets,
            n_x,
            n_meso,
            n_fine,
            d,
            norms_x,
            norms_meso,
            norms_fine,
            meso_probes,
            out_primary,
            exec,
        );
        return;
    }
    if meso_probes >= n_meso {
        find_soar_replica_assignments_shortlist(
            x,
            fine,
            n_x,
            n_fine,
            d,
            norms_x,
            norms_fine,
            lambda,
            replicas,
            candidates,
            out_primary,
            out_secondary,
            exec,
        );
        return;
    }

    let p = meso_probes;
    let keep_cap = candidates.saturating_add(1);
    let max_fine_m = meso_offsets
        .windows(2)
        .map(|w| w[1] - w[0])
        .max()
        .unwrap_or(0);
    let max_keep = keep_cap.min(max_fine_m).max(1);
    let tile_rows = soar_routed_tile_rows(n_x, p, max_keep);

    let mut meso_buf = Vec::new();
    let mut probed = Vec::new();

    let mut i = 0;
    while i < n_x {
        let t = tile_rows.min(n_x - i);
        let x_tile = &x[i * d..(i + t) * d];
        let norms_x_tile = &norms_x[i..i + t];
        probed.resize(t * p, 0);

        select_top_meso_tile(
            x_tile,
            meso,
            t,
            n_meso,
            d,
            norms_x_tile,
            norms_meso,
            p,
            &mut probed[..t * p],
            &mut meso_buf,
            exec,
        );

        let primary_tile = &mut out_primary[i..i + t];
        let secondary_tile = &mut out_secondary[i * secondaries..(i + t) * secondaries];

        if t * p < n_meso * SMALL_BUCKET_THRESHOLD {
            let probed_slice = &probed[..t * p];
            exec.iter_mut(primary_tile)
                .zip_chunks_mut(secondary_tile, secondaries)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            BinaryHeap::<RoutedCandidate>::with_capacity(keep_cap),
                            ShortlistScratch::new(0, candidates.min(n_fine)),
                        )
                    },
                    |(heap, scratch), (r, (first, slots))| {
                        let xr = &x_tile[r * d..(r + 1) * d];
                        let norm_x = norms_x_tile[r];
                        heap.clear();
                        let mut primary_cand: Option<RoutedCandidate> = None;
                        for &m in &probed_slice[r * p..(r + 1) * p] {
                            let m = m as usize;
                            for c in meso_offsets[m]..meso_offsets[m + 1] {
                                let dot_val = dot(xr, &fine[c * d..(c + 1) * d]);
                                let dist = -2.0 * dot_val + norm_x + norms_fine[c];
                                let cand = RoutedCandidate {
                                    key: rank_key(dist, c as u32),
                                    centroid: c as u32,
                                    dist,
                                    dot: dot_val,
                                };
                                if primary_cand.is_none_or(|best| cand.key < best.key) {
                                    primary_cand = Some(cand);
                                }
                                if candidates > 0 {
                                    push_top_candidate(heap, keep_cap, cand);
                                }
                            }
                        }
                        let Some(primary) = primary_cand else {
                            return;
                        };
                        *first = primary.centroid;
                        if candidates == 0 {
                            return;
                        }
                        scratch.short.clear();
                        scratch.short.extend(
                            heap.drain()
                                .filter(|c| c.centroid != primary.centroid)
                                .map(|c| Candidate {
                                    centroid: c.centroid,
                                    cost: c.dist,
                                    dot: c.dot,
                                }),
                        );
                        scratch.short.sort_unstable_by_key(|c| c.centroid);
                        scratch.choose(
                            slots,
                            primary.centroid as usize,
                            primary.dot,
                            norm_x,
                            norms_fine,
                            fine,
                            d,
                            lambda,
                        );
                    },
                );
            i += t;
            continue;
        }

        let buckets = build_meso_buckets(&probed[..t * p], t, p, n_meso);
        let mut keep_per_meso = vec![0_usize; n_meso];
        let mut bucket_cand_base = vec![0_usize; n_meso];
        let mut total_cands = 0_usize;
        for m in 0..n_meso {
            let fine_m = meso_offsets[m + 1] - meso_offsets[m];
            let keep_m = keep_cap.min(fine_m);
            keep_per_meso[m] = keep_m;
            bucket_cand_base[m] = total_cands;
            let count_m = buckets.offsets[m + 1] - buckets.offsets[m];
            total_cands += count_m * keep_m;
        }

        let mut flat_cands = vec![RoutedCandidate::default(); total_cands];
        {
            let mut cand_slices: Vec<&mut [RoutedCandidate]> =
                Vec::with_capacity(buckets.chunks.len());
            let mut rest = &mut flat_cands[..];
            for chunk in &buckets.chunks {
                let slice_len = chunk.len * keep_per_meso[chunk.meso];
                let (head, tail) = rest.split_at_mut(slice_len);
                cand_slices.push(head);
                rest = tail;
            }
            let chunks = &buckets.chunks;
            let bucket_rows = &buckets.bucket_rows;
            let keep_per_meso = &keep_per_meso;
            exec.iter_mut(&mut cand_slices).enumerate().for_each_init(
                || {
                    (
                        Vec::<f32>::new(),
                        Vec::<f32>::new(),
                        BinaryHeap::<u64>::with_capacity(max_keep),
                    )
                },
                |(x_gather, gemm_buf, heap), (chunk_idx, out_slice)| {
                    let chunk = &chunks[chunk_idx];
                    let fine_start = meso_offsets[chunk.meso];
                    let fine_end = meso_offsets[chunk.meso + 1];
                    let fine_m = fine_end - fine_start;
                    let keep_m = keep_per_meso[chunk.meso];
                    if keep_m == 0 {
                        return;
                    }
                    let rows = &bucket_rows[chunk.start..chunk.start + chunk.len];
                    gather_rows(x_tile, rows, d, x_gather);

                    if fine_m <= Y_BATCH_SIZE {
                        let needed = chunk.len * fine_m;
                        if gemm_buf.len() < needed {
                            gemm_buf.resize(needed, 0.0);
                        }
                        crate::gemm::sgemm_ld(
                            false,
                            true,
                            chunk.len,
                            d,
                            fine_m,
                            &x_gather[..chunk.len * d],
                            d,
                            &fine[fine_start * d..fine_end * d],
                            d,
                            &mut gemm_buf[..needed],
                            fine_m,
                        );
                        for local_r in 0..chunk.len {
                            let norm_x = norms_x_tile[rows[local_r] as usize];
                            let dot_row = &gemm_buf[local_r * fine_m..(local_r + 1) * fine_m];
                            let out_row = &mut out_slice[local_r * keep_m..(local_r + 1) * keep_m];
                            if keep_m == fine_m {
                                for (c, &dot_val) in dot_row.iter().enumerate() {
                                    let global_c = fine_start + c;
                                    let dist = -2.0 * dot_val + norm_x + norms_fine[global_c];
                                    out_row[c] = RoutedCandidate {
                                        key: rank_key(dist, global_c as u32),
                                        centroid: global_c as u32,
                                        dist,
                                        dot: dot_val,
                                    };
                                }
                            } else {
                                heap.clear();
                                for (c, &dot_val) in dot_row.iter().enumerate() {
                                    let global_c = fine_start + c;
                                    let dist = -2.0 * dot_val + norm_x + norms_fine[global_c];
                                    push_top_key(heap, keep_m, rank_key(dist, c as u32));
                                }
                                for (dst, local_key) in out_row.iter_mut().zip(heap.drain()) {
                                    let c = local_key as u32 as usize;
                                    let global_c = fine_start + c;
                                    let dot_val = dot_row[c];
                                    let dist = -2.0 * dot_val + norm_x + norms_fine[global_c];
                                    *dst = RoutedCandidate {
                                        key: rank_key(dist, global_c as u32),
                                        centroid: global_c as u32,
                                        dist,
                                        dot: dot_val,
                                    };
                                }
                            }
                        }
                        return;
                    }

                    let needed = chunk.len * Y_BATCH_SIZE;
                    if gemm_buf.len() < needed {
                        gemm_buf.resize(needed, 0.0);
                    }
                    let mut row_heaps: Vec<BinaryHeap<RoutedCandidate>> = (0..chunk.len)
                        .map(|_| BinaryHeap::with_capacity(keep_m))
                        .collect();
                    let mut j = 0;
                    while j < fine_m {
                        let cols = Y_BATCH_SIZE.min(fine_m - j);
                        let y_offset = fine_start + j;
                        crate::gemm::sgemm_ld(
                            false,
                            true,
                            chunk.len,
                            d,
                            cols,
                            &x_gather[..chunk.len * d],
                            d,
                            &fine[y_offset * d..(y_offset + cols) * d],
                            d,
                            &mut gemm_buf[..chunk.len * cols],
                            cols,
                        );
                        for local_r in 0..chunk.len {
                            let norm_x = norms_x_tile[rows[local_r] as usize];
                            let dot_row = &gemm_buf[local_r * cols..(local_r + 1) * cols];
                            let row_heap = &mut row_heaps[local_r];
                            for (c, &dot_val) in dot_row.iter().enumerate() {
                                let global_c = y_offset + c;
                                let dist = -2.0 * dot_val + norm_x + norms_fine[global_c];
                                push_top_candidate(
                                    row_heap,
                                    keep_m,
                                    RoutedCandidate {
                                        key: rank_key(dist, global_c as u32),
                                        centroid: global_c as u32,
                                        dist,
                                        dot: dot_val,
                                    },
                                );
                            }
                        }
                        j += cols;
                    }
                    for (local_r, mut row_heap) in row_heaps.into_iter().enumerate() {
                        let out_row = &mut out_slice[local_r * keep_m..(local_r + 1) * keep_m];
                        for (dst, cand) in out_row.iter_mut().zip(row_heap.drain()) {
                            *dst = cand;
                        }
                    }
                },
            );
        }

        let probed_slice = &probed[..t * p];
        let entry_for_probe = &buckets.entry_for_probe;
        let bucket_offsets = &buckets.offsets;
        let flat_cands = &flat_cands;
        let keep_per_meso = &keep_per_meso;
        let bucket_cand_base = &bucket_cand_base;
        exec.iter_mut(primary_tile)
            .zip_chunks_mut(secondary_tile, secondaries)
            .enumerate()
            .for_each_init(
                || {
                    (
                        BinaryHeap::<RoutedCandidate>::with_capacity(keep_cap),
                        ShortlistScratch::new(0, candidates.min(n_fine)),
                    )
                },
                |(heap, scratch), (r, (first, slots))| {
                    let norm_x = norms_x_tile[r];
                    heap.clear();
                    let mut primary_cand: Option<RoutedCandidate> = None;
                    for slot in 0..p {
                        let m = probed_slice[r * p + slot] as usize;
                        let keep_m = keep_per_meso[m];
                        if keep_m == 0 {
                            continue;
                        }
                        let entry = entry_for_probe[r * p + slot] as usize;
                        let local_idx = entry - bucket_offsets[m];
                        let start = bucket_cand_base[m] + local_idx * keep_m;
                        for &cand in &flat_cands[start..start + keep_m] {
                            if primary_cand.is_none_or(|best| cand.key < best.key) {
                                primary_cand = Some(cand);
                            }
                            if candidates > 0 {
                                push_top_candidate(heap, keep_cap, cand);
                            }
                        }
                    }
                    let Some(primary) = primary_cand else {
                        return;
                    };
                    *first = primary.centroid;
                    if candidates == 0 {
                        return;
                    }
                    scratch.short.clear();
                    scratch.short.extend(
                        heap.drain()
                            .filter(|c| c.centroid != primary.centroid)
                            .map(|c| Candidate {
                                centroid: c.centroid,
                                cost: c.dist,
                                dot: c.dot,
                            }),
                    );
                    scratch.short.sort_unstable_by_key(|c| c.centroid);
                    scratch.choose(
                        slots,
                        primary.centroid as usize,
                        primary.dot,
                        norm_x,
                        norms_fine,
                        fine,
                        d,
                        lambda,
                    );
                },
            );

        i += t;
    }
}
