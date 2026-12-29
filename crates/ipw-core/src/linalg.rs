//! Zero-dependency dense IEEE-754 `f64` linear algebra and compensated summation.
//!
//! Provides a contiguous row-major [`Matrix`] type, sparse [`CsrMatrix`] matvec,
//! compensated Neumaier summation, Welford online mean/variance, Cholesky ($LL^\top$),
//! LU with partial pivoting, Householder QR OLS, column-pivoted QR rank pruning,
//! symmetric Jacobi eigensolver, BFGS / Newton-Raphson nonlinear solvers,
//! and multi-threaded Gram matrix accumulation via `std::thread::scope`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::error::{IpwError, Result};

/// Global maximum worker thread count (`0` means auto-detect via `available_parallelism`).
static GLOBAL_MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Configure the maximum number of worker threads used by data-parallel kernels in `ipw-core`.
///
/// Passing `0` resets thread selection to `std::thread::available_parallelism()`.
pub fn set_num_threads(n_threads: usize) {
    GLOBAL_MAX_THREADS.store(n_threads, Ordering::Relaxed);
}

/// Return the effective maximum worker thread count currently active in `ipw-core`.
pub fn num_threads() -> usize {
    let configured = GLOBAL_MAX_THREADS.load(Ordering::Relaxed);
    if configured > 0 {
        configured
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

/// Streaming Neumaier compensated summation accumulator requiring zero heap allocations.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NeumaierAccumulator {
    sum: f64,
    comp: f64,
}

impl NeumaierAccumulator {
    /// Create a zeroed compensated accumulator.
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Add one value with Neumaier compensation.
    #[inline]
    pub(crate) fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Finalize compensated sum.
    #[inline]
    pub(crate) fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

/// 4x-unrolled inner product $a^\top b$ designed for NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let a_chunks = a.chunks_exact(4);
    let b_chunks = b.chunks_exact(4);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    for (ac, bc) in a_chunks.zip(b_chunks) {
        acc0 += ac[0] * bc[0];
        acc1 += ac[1] * bc[1];
        acc2 += ac[2] * bc[2];
        acc3 += ac[3] * bc[3];
    }
    let mut tail = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        tail += av * bv;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// 4x-unrolled SAXPY/DAXPY update `dst[j] += alpha * x[j]` for SIMD auto-vectorization.
#[inline]
pub(crate) fn axpy_unrolled4(dst: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(dst.len(), x.len());
    let n = dst.len().min(x.len());
    let dst = &mut dst[..n];
    let x = &x[..n];
    let mut d_chunks = dst.chunks_exact_mut(4);
    let x_chunks = x.chunks_exact(4);
    let x_rem = x_chunks.remainder();
    for (dc, xc) in (&mut d_chunks).zip(x_chunks) {
        dc[0] += alpha * xc[0];
        dc[1] += alpha * xc[1];
        dc[2] += alpha * xc[2];
        dc[3] += alpha * xc[3];
    }
    for (dv, &xv) in d_chunks.into_remainder().iter_mut().zip(x_rem.iter()) {
        *dv += alpha * xv;
    }
}

/// 4x-unrolled squared Euclidean distance $\sum_j (a_j - b_j)^2$.
#[inline]
pub(crate) fn sq_dist_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let a_chunks = a.chunks_exact(4);
    let b_chunks = b.chunks_exact(4);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    for (ac, bc) in a_chunks.zip(b_chunks) {
        let d0 = ac[0] - bc[0];
        let d1 = ac[1] - bc[1];
        let d2 = ac[2] - bc[2];
        let d3 = ac[3] - bc[3];
        acc0 += d0 * d0;
        acc1 += d1 * d1;
        acc2 += d2 * d2;
        acc3 += d3 * d3;
    }
    let mut tail = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        let d = av - bv;
        tail += d * d;
    }
    ((acc0 + acc1) + (acc2 + acc3)) + tail
}

/// Contiguous row-major dense `f64` matrix of dimension `nrows x ncols`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Create a zero-initialized `nrows x ncols` matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows.saturating_mul(ncols)],
        }
    }

    /// Create an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Construct a matrix from a flat row-major `Vec<f64>`, validating length.
    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "nrows*ncols".to_string(),
                detail: "matrix size overflow".to_string(),
            })?;
        if data.len() != expected {
            return Err(IpwError::DimensionMismatch {
                expected,
                actual: data.len(),
                context: format!("Matrix::from_vec({nrows}x{ncols})"),
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Underlying flat row-major slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable underlying flat row-major slice.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element accessor `(r, c)`.
    pub fn get(&self, r: usize, c: usize) -> Result<f64> {
        if r >= self.nrows || c >= self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows * self.ncols,
                actual: r.saturating_mul(self.ncols).saturating_add(c),
                context: format!("Matrix::get({r}, {c}) on {}x{}", self.nrows, self.ncols),
            });
        }
        Ok(self.data[r * self.ncols + c])
    }

    /// Checked element mutator `(r, c)`.
    pub fn set(&mut self, r: usize, c: usize, value: f64) -> Result<()> {
        if r >= self.nrows || c >= self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows * self.ncols,
                actual: r.saturating_mul(self.ncols).saturating_add(c),
                context: format!("Matrix::set({r}, {c}) on {}x{}", self.nrows, self.ncols),
            });
        }
        self.data[r * self.ncols + c] = value;
        Ok(())
    }

    /// Checked row slice `r`.
    pub fn row(&self, r: usize) -> Result<&[f64]> {
        if r >= self.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows,
                actual: r,
                context: "Matrix::row".to_string(),
            });
        }
        let start = r * self.ncols;
        Ok(&self.data[start..start + self.ncols])
    }

    /// Checked mutable row slice `r`.
    pub fn row_mut(&mut self, r: usize) -> Result<&mut [f64]> {
        if r >= self.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows,
                actual: r,
                context: "Matrix::row_mut".to_string(),
            });
        }
        let start = r * self.ncols;
        Ok(&mut self.data[start..start + self.ncols])
    }

    /// Extract column `c` as a freshly allocated `Vec<f64>`.
    pub fn col(&self, c: usize) -> Result<Vec<f64>> {
        if c >= self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: c,
                context: "Matrix::col".to_string(),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            out.push(self.data[r * self.ncols + c]);
        }
        Ok(out)
    }

    /// Matrix transpose $A^\top \in \mathbb{R}^{\text{ncols} \times \text{nrows}}$.
    ///
    /// Uses $32 \times 32$ cache-blocked tiling when both dimensions exceed 64.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        if self.nrows > 64 && self.ncols > 64 {
            const TILE: usize = 32;
            for rb in (0..self.nrows).step_by(TILE) {
                let r_end = (rb + TILE).min(self.nrows);
                for cb in (0..self.ncols).step_by(TILE) {
                    let c_end = (cb + TILE).min(self.ncols);
                    for r in rb..r_end {
                        let row_off = r * self.ncols;
                        for c in cb..c_end {
                            out.data[c * self.nrows + r] = self.data[row_off + c];
                        }
                    }
                }
            }
        } else {
            for r in 0..self.nrows {
                let row_off = r * self.ncols;
                for c in 0..self.ncols {
                    out.data[c * self.nrows + r] = self.data[row_off + c];
                }
            }
        }
        out
    }

    /// Matrix-vector product $y = A x$ writing directly into pre-allocated `out` slice.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "Matrix::matvec_into x".to_string(),
            });
        }
        if out.len() != self.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows,
                actual: out.len(),
                context: "Matrix::matvec_into out".to_string(),
            });
        }
        let k = self.ncols;
        let n_threads = if self.nrows.saturating_mul(k) >= 65_536 {
            worker_count(self.nrows, 2048)
        } else {
            1
        };
        if n_threads == 1 {
            for (r, y_slot) in out.iter_mut().enumerate() {
                let row = &self.data[r * k..(r + 1) * k];
                *y_slot = dot_unrolled4(row, x);
            }
        } else {
            let chunk_rows = self.nrows.div_ceil(n_threads);
            let data_slice = &self.data;
            let main_take = chunk_rows.min(self.nrows);
            let (main_out, mut rest_out) = out.split_at_mut(main_take);
            let main_a = &data_slice[..main_take * k];
            thread::scope(|s| {
                let mut start = main_take;
                while start < self.nrows && !rest_out.is_empty() {
                    let take = chunk_rows.min(rest_out.len());
                    let (out_chunk, tail) = rest_out.split_at_mut(take);
                    rest_out = tail;
                    let sub_a = &data_slice[start * k..(start + take) * k];
                    s.spawn(move || {
                        for (r, slot) in out_chunk.iter_mut().enumerate() {
                            *slot = dot_unrolled4(&sub_a[r * k..(r + 1) * k], x);
                        }
                    });
                    start += take;
                }
                for (r, slot) in main_out.iter_mut().enumerate() {
                    *slot = dot_unrolled4(&main_a[r * k..(r + 1) * k], x);
                }
            });
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "Matrix::matvec".to_string(),
            });
        }
        let mut y = vec![0.0_f64; self.nrows];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }

    /// Matrix-matrix product $C = A B$ writing into pre-allocated `out`.
    ///
    /// Uses L1-resident $32 \times 64 \times 64$ cache-blocked GEMM with a $4 \times 4$
    /// register micro-kernel whenever any matrix dimension exceeds 64, and parallelizes
    /// disjoint row slabs across cores when $M \cdot K \cdot N \ge 262{,}144$.
    pub(crate) fn matmul_into(&self, rhs: &Matrix, out: &mut Matrix) -> Result<()> {
        let m = self.nrows;
        let k = self.ncols;
        let n = rhs.ncols;
        if k != rhs.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: k,
                actual: rhs.nrows,
                context: "Matrix::matmul".to_string(),
            });
        }
        if out.nrows != m || out.ncols != n {
            *out = Matrix::zeros(m, n);
        } else {
            out.data.fill(0.0);
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        let flops = m.saturating_mul(k).saturating_mul(n);
        let n_threads = if flops >= 262_144 && (m > 64 || k > 64 || n > 64) {
            worker_count(m, 32)
        } else {
            1
        };

        if n_threads == 1 {
            matmul_slab(&self.data, m, k, &rhs.data, n, &mut out.data);
        } else {
            let chunk_rows = m.div_ceil(n_threads);
            let main_take = chunk_rows.min(m);
            let (main_c, mut rest_c) = out.data.split_at_mut(main_take * n);
            let main_a = &self.data[..main_take * k];
            let a_all = &self.data;
            let b_all = &rhs.data;
            thread::scope(|s| {
                let mut start = main_take;
                while start < m && !rest_c.is_empty() {
                    let take = chunk_rows.min(m - start);
                    let (c_chunk, tail) = rest_c.split_at_mut(take * n);
                    rest_c = tail;
                    let a_chunk = &a_all[start * k..(start + take) * k];
                    s.spawn(move || {
                        matmul_slab(a_chunk, take, k, b_all, n, c_chunk);
                    });
                    start += take;
                }
                matmul_slab(main_a, main_take, k, b_all, n, main_c);
            });
        }
        Ok(())
    }

    /// Matrix-matrix product $C = A B$.
    ///
    /// Automatically dispatches to cache-blocked/tiled GEMM when any dimension exceeds 64.
    pub fn matmul(&self, rhs: &Matrix) -> Result<Matrix> {
        if self.ncols != rhs.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
                context: "Matrix::matmul".to_string(),
            });
        }
        let mut out = Matrix::zeros(self.nrows, rhs.ncols);
        self.matmul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Trace of a square matrix $\operatorname{tr}(A) = \sum_i A_{ii}$.
    pub fn trace(&self) -> Result<f64> {
        if self.nrows != self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows,
                actual: self.ncols,
                context: "Matrix::trace requires square matrix".to_string(),
            });
        }
        let mut acc = NeumaierAccumulator::new();
        for i in 0..self.nrows {
            acc.add(self.data[i * self.ncols + i]);
        }
        Ok(acc.finish())
    }
}

/// 4-row $\times$ 4-col GEMM micro-kernel accumulating `C[rows, j_range] += A[rows, k_range] * B[k_range, j_range]`
/// in exact ascending `p = k_start..k_end` order for IEEE-754 parity with unblocked `i -> k -> j`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn matmul_micro_tile(
    a_slab: &[f64],
    k: usize,
    b_data: &[f64],
    n: usize,
    c_slab: &mut [f64],
    i_start: usize,
    i_end: usize,
    k_start: usize,
    k_end: usize,
    j_start: usize,
    j_end: usize,
) {
    let j_len = j_end - j_start;
    let mut i = i_start;
    while i + 4 <= i_end {
        let a0_row = &a_slab[i * k..(i + 1) * k];
        let a1_row = &a_slab[(i + 1) * k..(i + 2) * k];
        let a2_row = &a_slab[(i + 2) * k..(i + 3) * k];
        let a3_row = &a_slab[(i + 3) * k..(i + 4) * k];

        let c_group = &mut c_slab[i * n..(i + 4) * n];
        let (c0_full, rest1) = c_group.split_at_mut(n);
        let (c1_full, rest2) = rest1.split_at_mut(n);
        let (c2_full, c3_full) = rest2.split_at_mut(n);
        let c0 = &mut c0_full[j_start..j_end];
        let c1 = &mut c1_full[j_start..j_end];
        let c2 = &mut c2_full[j_start..j_end];
        let c3 = &mut c3_full[j_start..j_end];

        for p in k_start..k_end {
            let a0 = a0_row[p];
            let a1 = a1_row[p];
            let a2 = a2_row[p];
            let a3 = a3_row[p];
            if a0 == 0.0 && a1 == 0.0 && a2 == 0.0 && a3 == 0.0 {
                continue;
            }
            let b_seg = &b_data[p * n + j_start..p * n + j_end];
            let n4 = j_len & !3;
            let mut j = 0usize;
            while j < n4 {
                let b0 = b_seg[j];
                let b1 = b_seg[j + 1];
                let b2 = b_seg[j + 2];
                let b3 = b_seg[j + 3];
                c0[j] += a0 * b0;
                c0[j + 1] += a0 * b1;
                c0[j + 2] += a0 * b2;
                c0[j + 3] += a0 * b3;
                c1[j] += a1 * b0;
                c1[j + 1] += a1 * b1;
                c1[j + 2] += a1 * b2;
                c1[j + 3] += a1 * b3;
                c2[j] += a2 * b0;
                c2[j + 1] += a2 * b1;
                c2[j + 2] += a2 * b2;
                c2[j + 3] += a2 * b3;
                c3[j] += a3 * b0;
                c3[j + 1] += a3 * b1;
                c3[j + 2] += a3 * b2;
                c3[j + 3] += a3 * b3;
                j += 4;
            }
            while j < j_len {
                let bv = b_seg[j];
                c0[j] += a0 * bv;
                c1[j] += a1 * bv;
                c2[j] += a2 * bv;
                c3[j] += a3 * bv;
                j += 1;
            }
        }
        i += 4;
    }

    while i < i_end {
        let a_row = &a_slab[i * k..(i + 1) * k];
        let c_row = &mut c_slab[i * n + j_start..i * n + j_end];
        for (p, &aip) in a_row.iter().enumerate().take(k_end).skip(k_start) {
            if aip != 0.0 {
                let b_seg = &b_data[p * n + j_start..p * n + j_end];
                axpy_unrolled4(c_row, aip, b_seg);
            }
        }
        i += 1;
    }
}

/// Compute `c_slab = a_slab * b_data` where `c_slab` (`m_slab x n`) is already zero-filled.
fn matmul_slab(
    a_slab: &[f64],
    m_slab: usize,
    k: usize,
    b_data: &[f64],
    n: usize,
    c_slab: &mut [f64],
) {
    const BLOCK_THRESH: usize = 64;
    const TILE_M: usize = 32;
    const TILE_K: usize = 64;
    const TILE_N: usize = 64;

    if m_slab <= BLOCK_THRESH && k <= BLOCK_THRESH && n <= BLOCK_THRESH {
        matmul_micro_tile(a_slab, k, b_data, n, c_slab, 0, m_slab, 0, k, 0, n);
        return;
    }

    for ii in (0..m_slab).step_by(TILE_M) {
        let i_end = (ii + TILE_M).min(m_slab);
        for jj in (0..n).step_by(TILE_N) {
            let j_end = (jj + TILE_N).min(n);
            for kk in (0..k).step_by(TILE_K) {
                let k_end = (kk + TILE_K).min(k);
                matmul_micro_tile(
                    a_slab, k, b_data, n, c_slab, ii, i_end, kk, k_end, jj, j_end,
                );
            }
        }
    }
}

/// Map any finite IEEE-754 `f64` to a monotonically ordered `u64` sort key
/// (canonicalizing `-0.0` and `+0.0` to `0x8000_0000_0000_0000`).
#[inline]
pub(crate) fn f64_to_sortable_u64(x: f64) -> u64 {
    let xc = if x == 0.0 { 0.0 } else { x };
    let bits = xc.to_bits();
    let sign_mask = ((bits as i64) >> 63) as u64;
    bits ^ (sign_mask | 0x8000_0000_0000_0000)
}

/// Stable $O(N)$ 11-bit LSD radix sort on `(key, payload)` pairs using a reusable `scratch` buffer.
///
/// Uses 6 passes (bits 0..11, 11..22, 22..33, 33..44, 44..55, 55..64) with L1/L2-friendly
/// `u32` histograms, builds all 6 histograms in a single pass, skips constant-digit passes
/// in $O(1)$, and falls back to `slice::sort_by_key` for small slices ($N < 2048$) or when
/// $N > \text{u32::MAX}$.
pub(crate) fn radix_sort_u64_pairs(items: &mut [(u64, u64)], scratch: &mut Vec<(u64, u64)>) {
    let n = items.len();
    if n < 2048 || n > (u32::MAX as usize) {
        items.sort_by_key(|p| p.0);
        return;
    }

    const RADIX_BITS: usize = 11;
    const BUCKETS: usize = 1 << RADIX_BITS;
    const MASK_11: u64 = (BUCKETS as u64) - 1;
    const MASK_9: u64 = (1u64 << 9) - 1;

    let mut counts = vec![0u32; 6 * BUCKETS];
    let (c0, rest) = counts.split_at_mut(BUCKETS);
    let (c1, rest) = rest.split_at_mut(BUCKETS);
    let (c2, rest) = rest.split_at_mut(BUCKETS);
    let (c3, rest) = rest.split_at_mut(BUCKETS);
    let (c4, c5) = rest.split_at_mut(BUCKETS);
    for &(key, _) in items.iter() {
        c0[(key & MASK_11) as usize] += 1;
        c1[((key >> 11) & MASK_11) as usize] += 1;
        c2[((key >> 22) & MASK_11) as usize] += 1;
        c3[((key >> 33) & MASK_11) as usize] += 1;
        c4[((key >> 44) & MASK_11) as usize] += 1;
        c5[((key >> 55) & MASK_9) as usize] += 1;
    }

    if scratch.len() < n {
        scratch.resize(n, (0, 0));
    }
    let buf = &mut scratch[..n];
    let mut in_buf = false;
    let n_u32 = n as u32;
    let first_key = items[0].0;

    for pass in 0..6 {
        let shift = pass * RADIX_BITS;
        let mask = if pass < 5 { MASK_11 } else { MASK_9 };
        let hist_len = if pass < 5 { BUCKETS } else { 512 };
        let hist = &mut counts[pass * BUCKETS..pass * BUCKETS + hist_len];
        let first_bucket = ((first_key >> shift) & mask) as usize;
        if hist[first_bucket] == n_u32 {
            continue;
        }
        let mut offset = 0u32;
        for c in hist.iter_mut() {
            let cnt = *c;
            *c = offset;
            offset += cnt;
        }
        if !in_buf {
            for &pair in items.iter() {
                let bucket = ((pair.0 >> shift) & mask) as usize;
                let dst_idx = hist[bucket] as usize;
                hist[bucket] += 1;
                buf[dst_idx] = pair;
            }
        } else {
            for &pair in buf.iter() {
                let bucket = ((pair.0 >> shift) & mask) as usize;
                let dst_idx = hist[bucket] as usize;
                hist[bucket] += 1;
                items[dst_idx] = pair;
            }
        }
        in_buf = !in_buf;
    }

    if in_buf {
        items.copy_from_slice(buf);
    }
}

/// Compensated Neumaier summation of a slice of `f64` values.
///
/// Reduces catastrophic cancellation relative to naive summation on large $N$.
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Inner product $a^\top b$ using compensated summation.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(IpwError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
            context: "linalg::dot".to_string(),
        });
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    Ok(sum + comp)
}

/// Sample mean and unbiased variance ($1/(n-1)$) via Chan, Golub & LeVeque (1983)
/// compensated two-pass variance formula (vectorized, zero inner-loop divisions).
pub fn welford_mean_var(values: &[f64]) -> Result<(f64, f64)> {
    let n = values.len();
    if n < 2 {
        return Err(IpwError::EmptyInput {
            context: "linalg::welford_mean_var requires at least 2 observations".to_string(),
        });
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (idx, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "linalg::welford_mean_var".to_string(),
                index: Some(idx),
            });
        }
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    let nf = n as f64;
    let mean = (sum + comp) / nf;

    let mut s2_0 = 0.0_f64;
    let mut s2_1 = 0.0_f64;
    let mut s2_2 = 0.0_f64;
    let mut s2_3 = 0.0_f64;
    let mut s1_0 = 0.0_f64;
    let mut s1_1 = 0.0_f64;
    let mut s1_2 = 0.0_f64;
    let mut s1_3 = 0.0_f64;

    let chunks = values.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let d0 = c[0] - mean;
        let d1 = c[1] - mean;
        let d2 = c[2] - mean;
        let d3 = c[3] - mean;
        s2_0 += d0 * d0;
        s2_1 += d1 * d1;
        s2_2 += d2 * d2;
        s2_3 += d3 * d3;
        s1_0 += d0;
        s1_1 += d1;
        s1_2 += d2;
        s1_3 += d3;
    }
    let mut s2_tail = 0.0_f64;
    let mut s1_tail = 0.0_f64;
    for &x in rem {
        let d = x - mean;
        s2_tail += d * d;
        s1_tail += d;
    }
    let s2 = ((s2_0 + s2_1) + (s2_2 + s2_3)) + s2_tail;
    let s1 = ((s1_0 + s1_1) + (s1_2 + s1_3)) + s1_tail;
    let m2 = (s2 - (s1 * s1) / nf).max(0.0);
    Ok((mean, m2 / ((n - 1) as f64)))
}

/// Determine the number of worker threads to use for data-parallel kernels.
pub(crate) fn worker_count(work_items: usize, min_per_thread: usize) -> usize {
    let avail = num_threads();
    if avail <= 1 || work_items < min_per_thread.saturating_mul(2) {
        return 1;
    }
    let max_useful = (work_items / min_per_thread.max(1)).max(1);
    avail.min(max_useful).max(1)
}

/// 4-row micro-kernel accumulating `sq[i * k + j] += (w * row[i]) * row[j]` over `i in i_start..i_end`
/// and `j >= (i / 4) * 4`, eliminating ragged per-row scalar remainder loops.
#[inline]
pub(crate) fn gram_accumulate_row_tile(
    row: &[f64],
    w: f64,
    k: usize,
    sq: &mut [f64],
    i_start: usize,
    i_end: usize,
    j_end: usize,
) {
    let mut i = i_start;
    while i + 4 <= i_end {
        let jb = i.max(i_start);
        if jb < j_end {
            let w0 = w * row[i];
            let w1 = w * row[i + 1];
            let w2 = w * row[i + 2];
            let w3 = w * row[i + 3];
            let x_seg = &row[jb..j_end];
            let len = j_end - jb;
            let group = &mut sq[i * k..(i + 4) * k];
            let (r0_full, rest1) = group.split_at_mut(k);
            let (r1_full, rest2) = rest1.split_at_mut(k);
            let (r2_full, r3_full) = rest2.split_at_mut(k);
            let r0 = &mut r0_full[jb..j_end];
            let r1 = &mut r1_full[jb..j_end];
            let r2 = &mut r2_full[jb..j_end];
            let r3 = &mut r3_full[jb..j_end];
            let n4 = len & !3;
            let mut j = 0usize;
            while j < n4 {
                let x0 = x_seg[j];
                let x1 = x_seg[j + 1];
                let x2 = x_seg[j + 2];
                let x3 = x_seg[j + 3];
                r0[j] += w0 * x0;
                r0[j + 1] += w0 * x1;
                r0[j + 2] += w0 * x2;
                r0[j + 3] += w0 * x3;
                r1[j] += w1 * x0;
                r1[j + 1] += w1 * x1;
                r1[j + 2] += w1 * x2;
                r1[j + 3] += w1 * x3;
                r2[j] += w2 * x0;
                r2[j + 1] += w2 * x1;
                r2[j + 2] += w2 * x2;
                r2[j + 3] += w2 * x3;
                r3[j] += w3 * x0;
                r3[j + 1] += w3 * x1;
                r3[j + 2] += w3 * x2;
                r3[j + 3] += w3 * x3;
                j += 4;
            }
            while j < len {
                let xv = x_seg[j];
                r0[j] += w0 * xv;
                r1[j] += w1 * xv;
                r2[j] += w2 * xv;
                r3[j] += w3 * xv;
                j += 1;
            }
        }
        i += 4;
    }
    while i < i_end {
        if i < j_end {
            let wxi = w * row[i];
            if wxi != 0.0 {
                axpy_unrolled4(&mut sq[i * k + i..i * k + j_end], wxi, &row[i..j_end]);
            }
        }
        i += 1;
    }
}

/// 4-row micro-kernel accumulating centered symmetric covariance
/// `sq[i * k + j] += (w * (row[i] - c_bar[i])) * (row[j] - c_bar[j])` into `sq_scratch` (`k * k`).
pub(crate) fn weighted_cov_chunk_with_sq_into(
    data: &[f64],
    weights: &[f64],
    c_bar: &[f64],
    k: usize,
    diff: &mut [f64],
    sq_scratch: &mut [f64],
    acc: &mut [f64],
) {
    let sq = &mut sq_scratch[..k * k];
    sq.fill(0.0);
    let nrows = weights.len();
    for (r, &w) in weights.iter().enumerate().take(nrows) {
        if w == 0.0 {
            continue;
        }
        let row = &data[r * k..(r + 1) * k];
        for j in 0..k {
            diff[j] = row[j] - c_bar[j];
        }
        gram_accumulate_row_tile(&diff[..k], w, k, sq, 0, k, k);
    }
    let mut idx = 0usize;
    for i in 0..k {
        let len = k - i;
        acc[idx..idx + len].copy_from_slice(&sq[i * k + i..(i + 1) * k]);
        idx += len;
    }
}

/// Accumulate upper-triangle Gram matrix over a contiguous slice of rows into `acc`
/// using pre-allocated `sq_scratch` (`k * k`). Tiles $64 \times 64$ blocks when `k > 64`.
pub(crate) fn gram_chunk_with_sq_into(
    data: &[f64],
    weights: &[f64],
    k: usize,
    sq_scratch: &mut [f64],
    acc: &mut [f64],
) {
    let sq = &mut sq_scratch[..k * k];
    sq.fill(0.0);
    let nrows = weights.len();

    if k <= 64 {
        for (r, &w) in weights.iter().enumerate().take(nrows) {
            if w == 0.0 {
                continue;
            }
            let row = &data[r * k..(r + 1) * k];
            gram_accumulate_row_tile(row, w, k, sq, 0, k, k);
        }
    } else {
        const ROW_TILE: usize = 64;
        const COL_TILE: usize = 64;
        for rb in (0..nrows).step_by(ROW_TILE) {
            let r_end = (rb + ROW_TILE).min(nrows);
            for ib in (0..k).step_by(COL_TILE) {
                let i_end = (ib + COL_TILE).min(k);
                for jb in (ib..k).step_by(COL_TILE) {
                    let j_end = (jb + COL_TILE).min(k);
                    if jb == ib {
                        for (r, &w) in weights.iter().enumerate().take(r_end).skip(rb) {
                            if w != 0.0 {
                                let row = &data[r * k..(r + 1) * k];
                                gram_accumulate_row_tile(row, w, k, sq, ib, i_end, j_end);
                            }
                        }
                    } else {
                        for (r, &w) in weights.iter().enumerate().take(r_end).skip(rb) {
                            if w == 0.0 {
                                continue;
                            }
                            let row = &data[r * k..(r + 1) * k];
                            let x_seg = &row[jb..j_end];
                            for i in ib..i_end {
                                let wxi = w * row[i];
                                if wxi != 0.0 {
                                    axpy_unrolled4(&mut sq[i * k + jb..i * k + j_end], wxi, x_seg);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut idx = 0usize;
    for i in 0..k {
        let len = k - i;
        acc[idx..idx + len].copy_from_slice(&sq[i * k + i..(i + 1) * k]);
        idx += len;
    }
}

/// Accumulate upper-triangle Gram matrix over a contiguous slice of rows into `acc`.
#[allow(dead_code)]
pub(crate) fn gram_chunk_into(data: &[f64], weights: &[f64], k: usize, acc: &mut [f64]) {
    let mut sq = vec![0.0_f64; k * k];
    gram_chunk_with_sq_into(data, weights, k, &mut sq, acc);
}

/// Compute symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X \in \mathbb{R}^{k \times k}$
/// writing into pre-allocated `tri_scratch` (length $k(k+1)/2$), reusable flat per-thread
/// scratch `thread_tri_scratch` (resized only if needed), and `out` ($k \times k$) for zero
/// inner-loop heap allocations across Newton iterations.
pub(crate) fn weighted_gram_into_reusable(
    x: &Matrix,
    weights: &[f64],
    tri_scratch: &mut [f64],
    thread_tri_scratch: &mut Vec<f64>,
    out: &mut Matrix,
) -> Result<()> {
    let n = x.nrows();
    let k = x.ncols();
    if n == 0 || k == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::weighted_gram_into".to_string(),
        });
    }
    if weights.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: weights.len(),
            context: "linalg::weighted_gram_into weights".to_string(),
        });
    }
    let tri_len = k * (k + 1) / 2;
    if tri_scratch.len() != tri_len || out.nrows() != k || out.ncols() != k {
        return Err(IpwError::DimensionMismatch {
            expected: tri_len,
            actual: tri_scratch.len(),
            context: "linalg::weighted_gram_into scratch".to_string(),
        });
    }

    let sq_len = k * k;
    let n_threads = worker_count(n, 2048);
    if n_threads == 1 {
        if thread_tri_scratch.len() < sq_len {
            thread_tri_scratch.resize(sq_len, 0.0);
        }
        gram_chunk_with_sq_into(
            x.as_slice(),
            weights,
            k,
            &mut thread_tri_scratch[..sq_len],
            tri_scratch,
        );
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let per_thread = tri_len + sq_len;
        let needed = active_threads * per_thread;
        if thread_tri_scratch.len() < needed {
            thread_tri_scratch.resize(needed, 0.0);
        }
        let x_slice = x.as_slice();
        {
            let (main_buf, mut rest) = thread_tri_scratch[..needed].split_at_mut(per_thread);
            let main_end = chunk_rows.min(n);
            let main_x = &x_slice[..main_end * k];
            let main_w = &weights[..main_end];
            thread::scope(|s| {
                for t in 1..active_threads {
                    let start = t * chunk_rows;
                    let end = (start + chunk_rows).min(n);
                    let (t_buf, tail) = rest.split_at_mut(per_thread);
                    rest = tail;
                    let sub_x = &x_slice[start * k..end * k];
                    let sub_w = &weights[start..end];
                    s.spawn(move || {
                        let (tri_slot, sq_slot) = t_buf.split_at_mut(tri_len);
                        gram_chunk_with_sq_into(sub_x, sub_w, k, sq_slot, tri_slot);
                    });
                }
                let (m_tri, m_sq) = main_buf.split_at_mut(tri_len);
                gram_chunk_with_sq_into(main_x, main_w, k, m_sq, m_tri);
            });
        }
        tri_scratch.copy_from_slice(&thread_tri_scratch[..tri_len]);
        for t in 1..active_threads {
            let base = t * per_thread;
            axpy_unrolled4(tri_scratch, 1.0, &thread_tri_scratch[base..base + tri_len]);
        }
    }

    let mut idx = 0usize;
    for i in 0..k {
        for j in i..k {
            let v = tri_scratch[idx];
            idx += 1;
            out.data[i * k + j] = v;
            out.data[j * k + i] = v;
        }
    }
    Ok(())
}

/// Compute symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X \in \mathbb{R}^{k \times k}$.
///
/// Parallelizes row-chunk accumulation across available CPU cores via `std::thread::scope`
/// when $N$ exceeds a cache-friendly threshold, merging chunks in deterministic index order.
pub fn weighted_gram(x: &Matrix, weights: &[f64]) -> Result<Matrix> {
    let n = x.nrows();
    let k = x.ncols();
    if n == 0 || k == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::weighted_gram".to_string(),
        });
    }
    if weights.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: weights.len(),
            context: "linalg::weighted_gram weights".to_string(),
        });
    }
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "linalg::weighted_gram weights".to_string(),
                index: Some(idx),
            });
        }
    }
    let tri_len = k * (k + 1) / 2;
    let mut total_tri = vec![0.0_f64; tri_len];
    let mut thread_tri = Vec::new();
    let mut out = Matrix::zeros(k, k);
    weighted_gram_into_reusable(x, weights, &mut total_tri, &mut thread_tri, &mut out)?;
    Ok(out)
}

/// Reusable pre-allocated workspace for zero-allocation SPD linear solves inside Newton loops.
#[derive(Debug, Clone)]
pub(crate) struct SpdSolveScratch {
    pub(crate) l: Matrix,
    pub(crate) y: Vec<f64>,
    pub(crate) inv_sqrt: Vec<f64>,
    pub(crate) a_eq: Matrix,
    pub(crate) b_eq: Vec<f64>,
    pub(crate) sol_eq: Vec<f64>,
    pub(crate) damped: Matrix,
}

impl SpdSolveScratch {
    /// Allocate workspace sized for `k x k` systems.
    pub(crate) fn new(k: usize) -> Self {
        Self {
            l: Matrix::zeros(k, k),
            y: vec![0.0_f64; k],
            inv_sqrt: vec![0.0_f64; k],
            a_eq: Matrix::zeros(k, k),
            b_eq: vec![0.0_f64; k],
            sol_eq: vec![0.0_f64; k],
            damped: Matrix::zeros(k, k),
        }
    }

    fn ensure_size(&mut self, k: usize) {
        if self.l.nrows != k || self.l.ncols != k {
            self.l = Matrix::zeros(k, k);
        }
        if self.y.len() < k {
            self.y.resize(k, 0.0);
        }
        if self.inv_sqrt.len() < k {
            self.inv_sqrt.resize(k, 0.0);
        }
        if self.a_eq.nrows != k || self.a_eq.ncols != k {
            self.a_eq = Matrix::zeros(k, k);
        }
        if self.b_eq.len() < k {
            self.b_eq.resize(k, 0.0);
        }
        if self.sol_eq.len() < k {
            self.sol_eq.resize(k, 0.0);
        }
        if self.damped.nrows != k || self.damped.ncols != k {
            self.damped = Matrix::zeros(k, k);
        }
    }
}

/// 4x4 register-tiled lower-triangular SYRK update on a contiguous slab of rows:
/// `l[i, j] -= dot(l[i, jb..j_end], l[j, jb..j_end])` for `i in row_start..row_end`, `j in col_base..=i`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn cholesky_syrk_slab(
    l_data: &mut [f64],
    n: usize,
    jb: usize,
    j_end: usize,
    col_base: usize,
    row_start: usize,
    row_end: usize,
) {
    let bs = j_end - jb;
    const TILE: usize = 32;
    let mut ib = row_start;
    while ib < row_end {
        let i_end = (ib + TILE).min(row_end);
        let mut kb = col_base;
        while kb < i_end {
            let k_end = (kb + TILE).min(i_end);
            let mut i = ib;
            while i + 4 <= i_end {
                let j_limit_full = k_end.min(i);
                let mut j = kb;
                while j + 4 <= j_limit_full {
                    let mut c00 = 0.0_f64;
                    let mut c01 = 0.0_f64;
                    let mut c02 = 0.0_f64;
                    let mut c03 = 0.0_f64;
                    let mut c10 = 0.0_f64;
                    let mut c11 = 0.0_f64;
                    let mut c12 = 0.0_f64;
                    let mut c13 = 0.0_f64;
                    let mut c20 = 0.0_f64;
                    let mut c21 = 0.0_f64;
                    let mut c22 = 0.0_f64;
                    let mut c23 = 0.0_f64;
                    let mut c30 = 0.0_f64;
                    let mut c31 = 0.0_f64;
                    let mut c32 = 0.0_f64;
                    let mut c33 = 0.0_f64;

                    let r_i0 = i * n + jb;
                    let r_i1 = (i + 1) * n + jb;
                    let r_i2 = (i + 2) * n + jb;
                    let r_i3 = (i + 3) * n + jb;
                    let r_j0 = j * n + jb;
                    let r_j1 = (j + 1) * n + jb;
                    let r_j2 = (j + 2) * n + jb;
                    let r_j3 = (j + 3) * n + jb;

                    for p in 0..bs {
                        let a0 = l_data[r_i0 + p];
                        let a1 = l_data[r_i1 + p];
                        let a2 = l_data[r_i2 + p];
                        let a3 = l_data[r_i3 + p];
                        let b0 = l_data[r_j0 + p];
                        let b1 = l_data[r_j1 + p];
                        let b2 = l_data[r_j2 + p];
                        let b3 = l_data[r_j3 + p];
                        c00 += a0 * b0;
                        c01 += a0 * b1;
                        c02 += a0 * b2;
                        c03 += a0 * b3;
                        c10 += a1 * b0;
                        c11 += a1 * b1;
                        c12 += a1 * b2;
                        c13 += a1 * b3;
                        c20 += a2 * b0;
                        c21 += a2 * b1;
                        c22 += a2 * b2;
                        c23 += a2 * b3;
                        c30 += a3 * b0;
                        c31 += a3 * b1;
                        c32 += a3 * b2;
                        c33 += a3 * b3;
                    }

                    l_data[i * n + j] -= c00;
                    l_data[i * n + j + 1] -= c01;
                    l_data[i * n + j + 2] -= c02;
                    l_data[i * n + j + 3] -= c03;
                    l_data[(i + 1) * n + j] -= c10;
                    l_data[(i + 1) * n + j + 1] -= c11;
                    l_data[(i + 1) * n + j + 2] -= c12;
                    l_data[(i + 1) * n + j + 3] -= c13;
                    l_data[(i + 2) * n + j] -= c20;
                    l_data[(i + 2) * n + j + 1] -= c21;
                    l_data[(i + 2) * n + j + 2] -= c22;
                    l_data[(i + 2) * n + j + 3] -= c23;
                    l_data[(i + 3) * n + j] -= c30;
                    l_data[(i + 3) * n + j + 1] -= c31;
                    l_data[(i + 3) * n + j + 2] -= c32;
                    l_data[(i + 3) * n + j + 3] -= c33;
                    j += 4;
                }
                for r in i..i + 4 {
                    let r_limit = k_end.min(r + 1);
                    for c in j..r_limit {
                        let d = dot_unrolled4(
                            &l_data[r * n + jb..r * n + j_end],
                            &l_data[c * n + jb..c * n + j_end],
                        );
                        l_data[r * n + c] -= d;
                    }
                }
                i += 4;
            }
            while i < i_end {
                let r_limit = k_end.min(i + 1);
                for c in kb..r_limit {
                    let d = dot_unrolled4(
                        &l_data[i * n + jb..i * n + j_end],
                        &l_data[c * n + jb..c * n + j_end],
                    );
                    l_data[i * n + c] -= d;
                }
                i += 1;
            }
            kb += TILE;
        }
        ib += TILE;
    }
}

/// Compute the lower-triangular Cholesky factor $L$ such that $A = L L^\top$ directly
/// into pre-allocated `l_out`, using right-looking cache-blocked factorization ($NB = 64$)
/// whenever $n > 64$.
pub(crate) fn cholesky_decompose_into(a: &Matrix, l_out: &mut Matrix) -> Result<()> {
    let n = a.nrows();
    if n == 0 || a.ncols() == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::cholesky_decompose".to_string(),
        });
    }
    if n != a.ncols() {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::cholesky_decompose requires square matrix".to_string(),
        });
    }
    for (idx, &v) in a.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "linalg::cholesky_decompose".to_string(),
                index: Some(idx),
            });
        }
    }

    if l_out.nrows != n || l_out.ncols != n {
        *l_out = Matrix::zeros(n, n);
    } else {
        l_out.data.fill(0.0);
    }

    if n <= 64 {
        for i in 0..n {
            for j in 0..=i {
                let dot_val =
                    dot_unrolled4(&l_out.data[i * n..i * n + j], &l_out.data[j * n..j * n + j]);
                if i == j {
                    let a_ii = a.data[i * n + i];
                    let diag = a_ii - dot_val;
                    if !diag.is_finite() || diag <= 0.0 || (a_ii > 0.0 && diag <= 1e-15 * a_ii) {
                        return Err(IpwError::NotPositiveDefinite {
                            context: format!(
                                "linalg::cholesky_decompose failed at pivot {i} (val={diag:.3e})"
                            ),
                        });
                    }
                    l_out.data[i * n + i] = diag.sqrt();
                } else {
                    let sym = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                    let piv = l_out.data[j * n + j];
                    if piv <= 0.0 || !piv.is_finite() {
                        return Err(IpwError::NotPositiveDefinite {
                            context: format!("linalg::cholesky_decompose zero pivot at {j}"),
                        });
                    }
                    l_out.data[i * n + j] = (sym - dot_val) / piv;
                }
            }
        }
        return Ok(());
    }

    // Blocked right-looking Cholesky factorization (NB = 64) for dense n > 64 matrices.
    // Step 0: initialize symmetrized lower triangle in l_out.
    for i in 0..n {
        l_out.data[i * n + i] = a.data[i * n + i];
        for j in 0..i {
            l_out.data[i * n + j] = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
        }
    }

    const NB: usize = 64;
    let mut jb = 0usize;
    while jb < n {
        let j_end = (jb + NB).min(n);

        // Panel diagonal block L[jb..j_end, jb..j_end]
        for i in jb..j_end {
            for j in jb..=i {
                let dot_val = dot_unrolled4(
                    &l_out.data[i * n + jb..i * n + j],
                    &l_out.data[j * n + jb..j * n + j],
                );
                if i == j {
                    let orig_ii = a.data[i * n + i];
                    let diag = l_out.data[i * n + i] - dot_val;
                    if !diag.is_finite()
                        || diag <= 0.0
                        || (orig_ii > 0.0 && diag <= 1e-15 * orig_ii)
                    {
                        return Err(IpwError::NotPositiveDefinite {
                            context: format!(
                                "linalg::cholesky_decompose failed at pivot {i} (val={diag:.3e})"
                            ),
                        });
                    }
                    l_out.data[i * n + i] = diag.sqrt();
                } else {
                    let piv = l_out.data[j * n + j];
                    if piv <= 0.0 || !piv.is_finite() {
                        return Err(IpwError::NotPositiveDefinite {
                            context: format!("linalg::cholesky_decompose zero pivot at {j}"),
                        });
                    }
                    l_out.data[i * n + j] = (l_out.data[i * n + j] - dot_val) / piv;
                }
            }
        }

        if j_end < n {
            let rem = n - j_end;
            // Blocked TRSM on sub-diagonal panel L[j_end..n, jb..j_end]
            for i in j_end..n {
                for j in jb..j_end {
                    let dot_val = dot_unrolled4(
                        &l_out.data[i * n + jb..i * n + j],
                        &l_out.data[j * n + jb..j * n + j],
                    );
                    l_out.data[i * n + j] =
                        (l_out.data[i * n + j] - dot_val) / l_out.data[j * n + j];
                }
            }

            // Blocked 4x4 register-tiled SYRK update on trailing lower triangle L[j_end..n, j_end..n]
            let n_threads = if rem >= 128 { worker_count(rem, 64) } else { 1 };
            if n_threads == 1 {
                cholesky_syrk_slab(&mut l_out.data, n, jb, j_end, j_end, j_end, n);
            } else {
                // Copy L[j_end..n, jb..j_end] into a read-only panel buffer so disjoint row
                // slabs of l_out.data[j_end*n..] can be updated in parallel with zero aliasing.
                let bs = j_end - jb;
                let mut panel = vec![0.0_f64; rem * bs];
                for r in 0..rem {
                    panel[r * bs..(r + 1) * bs].copy_from_slice(
                        &l_out.data[(j_end + r) * n + jb..(j_end + r) * n + j_end],
                    );
                }
                let panel_ref = &panel;
                let chunk_rows = rem.div_ceil(n_threads);
                let trailing = &mut l_out.data[j_end * n..n * n];
                thread::scope(|s| {
                    let mut rest = trailing;
                    let mut local_start = 0usize;
                    while local_start < rem && !rest.is_empty() {
                        let take = chunk_rows.min(rem - local_start);
                        let (slab, tail) = rest.split_at_mut(take * n);
                        rest = tail;
                        let r0 = local_start;
                        s.spawn(move || {
                            for dr in 0..take {
                                let gi = r0 + dr;
                                let pi = &panel_ref[gi * bs..(gi + 1) * bs];
                                let dst_row = &mut slab[dr * n + j_end..dr * n + j_end + gi + 1];
                                let mut gj = 0usize;
                                while gj + 4 <= gi + 1 {
                                    let p0 = &panel_ref[gj * bs..(gj + 1) * bs];
                                    let p1 = &panel_ref[(gj + 1) * bs..(gj + 2) * bs];
                                    let p2 = &panel_ref[(gj + 2) * bs..(gj + 3) * bs];
                                    let p3 = &panel_ref[(gj + 3) * bs..(gj + 4) * bs];
                                    let mut s0 = 0.0_f64;
                                    let mut s1 = 0.0_f64;
                                    let mut s2 = 0.0_f64;
                                    let mut s3 = 0.0_f64;
                                    for p in 0..bs {
                                        let a = pi[p];
                                        s0 += a * p0[p];
                                        s1 += a * p1[p];
                                        s2 += a * p2[p];
                                        s3 += a * p3[p];
                                    }
                                    dst_row[gj] -= s0;
                                    dst_row[gj + 1] -= s1;
                                    dst_row[gj + 2] -= s2;
                                    dst_row[gj + 3] -= s3;
                                    gj += 4;
                                }
                                while gj <= gi {
                                    let pj = &panel_ref[gj * bs..(gj + 1) * bs];
                                    dst_row[gj] -= dot_unrolled4(pi, pj);
                                    gj += 1;
                                }
                            }
                        });
                        local_start += take;
                    }
                });
            }
        }

        jb = j_end;
    }
    Ok(())
}

/// Compute the lower-triangular Cholesky factor $L$ such that $A = L L^\top$.
///
/// Uses right-looking cache-blocked Cholesky ($NB = 64$) whenever $n > 64$.
/// Returns [`IpwError::NotPositiveDefinite`] if any pivot is non-positive or non-finite.
pub fn cholesky_decompose(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    let mut l = Matrix::zeros(n, a.ncols());
    cholesky_decompose_into(a, &mut l)?;
    Ok(l)
}

/// Solve $L y = b$ for lower-triangular $L$ via forward substitution into pre-allocated `y`.
pub(crate) fn forward_substitute_into(l: &Matrix, b: &[f64], y: &mut [f64]) -> Result<()> {
    let n = l.nrows();
    if n == 0 || n != l.ncols() {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: l.ncols(),
            context: "linalg::forward_substitute_into".to_string(),
        });
    }
    if b.len() != n || y.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::forward_substitute_into rhs".to_string(),
        });
    }
    for i in 0..n {
        let row_off = i * n;
        let sum = dot_unrolled4(&l.data[row_off..row_off + i], &y[..i]);
        let diag = l.data[row_off + i];
        if diag.abs() <= 0.0 || !diag.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::forward_substitute zero diagonal at {i}"),
            });
        }
        y[i] = (b[i] - sum) / diag;
    }
    Ok(())
}

/// Solve $L y = b$ for lower-triangular $L$ via forward substitution.
pub fn forward_substitute(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.nrows();
    let mut y = vec![0.0_f64; n];
    forward_substitute_into(l, b, &mut y)?;
    Ok(y)
}

/// Solve $L L^\top x = b$ into pre-allocated `y_buf` and `x_out` given lower-triangular $L$.
pub(crate) fn cholesky_solve_factor_into(
    l: &Matrix,
    b: &[f64],
    y_buf: &mut [f64],
    x_out: &mut [f64],
) -> Result<()> {
    let n = l.nrows();
    forward_substitute_into(l, b, &mut y_buf[..n])?;
    if x_out.len() < n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: x_out.len(),
            context: "linalg::cholesky_solve_factor_into x_out".to_string(),
        });
    }
    for i in (0..n).rev() {
        let mut sum = 0.0_f64;
        for (j, &xj) in x_out.iter().enumerate().take(n).skip(i + 1) {
            sum += l.data[j * n + i] * xj;
        }
        let diag = l.data[i * n + i];
        if diag.abs() <= 0.0 || !diag.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::cholesky_solve_factor zero diagonal at {i}"),
            });
        }
        x_out[i] = (y_buf[i] - sum) / diag;
    }
    Ok(())
}

/// Solve $L L^\top x = b$ given the precomputed lower-triangular Cholesky factor $L$.
pub fn cholesky_solve_factor(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.nrows();
    let mut y = vec![0.0_f64; n];
    let mut x = vec![0.0_f64; n];
    cholesky_solve_factor_into(l, b, &mut y, &mut x)?;
    Ok(x)
}

/// Solve symmetric positive-definite system $A x = b$ into `x_out` reusing `scratch`.
pub(crate) fn cholesky_solve_into(
    a: &Matrix,
    b: &[f64],
    x_out: &mut [f64],
    scratch: &mut SpdSolveScratch,
) -> Result<()> {
    let n = a.nrows();
    scratch.ensure_size(n);
    cholesky_decompose_into(a, &mut scratch.l)?;
    cholesky_solve_factor_into(&scratch.l, b, &mut scratch.y, x_out)
}

/// Solve symmetric positive-definite system $A x = b$ via Cholesky factorization.
pub fn cholesky_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky_decompose(a)?;
    cholesky_solve_factor(&l, b)
}

/// Invert a symmetric positive-definite matrix $A$ via direct triangular inversion $L^{-1}$
/// and symmetric product $A^{-1} = L^{-\top} L^{-1}$ (3x fewer flops than $n$ full solves).
pub fn cholesky_inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    let l = cholesky_decompose(a)?;
    // Store inv_l_t = (L^{-1})^T (upper triangular) so column j of L^{-1} is contiguous row j.
    let mut inv_l_t = Matrix::zeros(n, n);
    for j in 0..n {
        let diag_j = l.data[j * n + j];
        if diag_j.abs() <= 0.0 || !diag_j.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::cholesky_inverse zero diagonal at {j}"),
            });
        }
        let row_j = &mut inv_l_t.data[j * n..(j + 1) * n];
        row_j[j] = 1.0 / diag_j;
        for i in (j + 1)..n {
            let sum = dot_unrolled4(&l.data[i * n + j..i * n + i], &row_j[j..i]);
            let diag_i = l.data[i * n + i];
            if diag_i.abs() <= 0.0 || !diag_i.is_finite() {
                return Err(IpwError::SingularMatrix {
                    context: format!("linalg::cholesky_inverse zero diagonal at {i}"),
                });
            }
            row_j[i] = -sum / diag_i;
        }
    }

    // A^{-1} = (L^{-1})^T * L^{-1} = inv_l_t * inv_l_t^T (symmetric).
    let mut inv = Matrix::zeros(n, n);
    for i in 0..n {
        let row_i = &inv_l_t.data[i * n..(i + 1) * n];
        for j in i..n {
            let row_j = &inv_l_t.data[j * n..(j + 1) * n];
            let val = dot_unrolled4(&row_i[j..n], &row_j[j..n]);
            inv.data[i * n + j] = val;
            inv.data[j * n + i] = val;
        }
    }
    Ok(inv)
}

/// Doolittle LU factorization with partial pivoting: $P A = L U$.
///
/// Returns combined `(lu, perm)` where `L` (unit diagonal) occupies the strict lower triangle
/// and `U` occupies the upper triangle (including diagonal).
fn lu_decompose_partial(a: &Matrix) -> Result<(Matrix, Vec<usize>)> {
    let n = a.nrows();
    if n == 0 || a.ncols() == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::lu_decompose".to_string(),
        });
    }
    if n != a.ncols() {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::lu_decompose requires square matrix".to_string(),
        });
    }

    let mut norm_inf = 0.0_f64;
    for r in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..n {
            let v = a.data[r * n + c];
            if !v.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "linalg::lu_decompose".to_string(),
                    index: Some(r * n + c),
                });
            }
            row_sum += v.abs();
        }
        if row_sum > norm_inf {
            norm_inf = row_sum;
        }
    }
    if norm_inf == 0.0 {
        return Err(IpwError::SingularMatrix {
            context: "linalg::lu_decompose zero matrix".to_string(),
        });
    }
    let tol = 1e-14 * norm_inf;

    let mut lu = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        // Find pivot row in k..n.
        let mut piv_row = k;
        let mut piv_val = lu.data[k * n + k].abs();
        for r in (k + 1)..n {
            let val = lu.data[r * n + k].abs();
            if val > piv_val {
                piv_val = val;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val <= tol {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::lu_decompose singular pivot {piv_val:.3e} at col {k}"),
            });
        }
        if piv_row != k {
            perm.swap(k, piv_row);
            for c in 0..n {
                lu.data.swap(k * n + c, piv_row * n + c);
            }
        }
        let diag = lu.data[k * n + k];
        let (top, rest) = lu.data.split_at_mut((k + 1) * n);
        let pivot_tail = &top[k * n + (k + 1)..(k + 1) * n];
        for i_rel in 0..(n - (k + 1)) {
            let row_i = &mut rest[i_rel * n..(i_rel + 1) * n];
            let mult = row_i[k] / diag;
            row_i[k] = mult;
            if mult != 0.0 {
                axpy_unrolled4(&mut row_i[(k + 1)..n], -mult, pivot_tail);
            }
        }
    }
    Ok((lu, perm))
}

/// Solve $A x = b$ using precomputed LU factors and row permutation into pre-allocated `y` and `x`.
fn lu_solve_factor_into(
    lu: &Matrix,
    perm: &[usize],
    b: &[f64],
    y: &mut [f64],
    x: &mut [f64],
) -> Result<()> {
    let n = lu.nrows();
    if b.len() != n || y.len() < n || x.len() < n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::lu_solve_factor rhs".to_string(),
        });
    }
    // Forward substitution: L y = P b (L has unit diagonal).
    for i in 0..n {
        let row_off = i * n;
        y[i] = b[perm[i]] - dot_unrolled4(&lu.data[row_off..row_off + i], &y[..i]);
    }
    // Backward substitution: U x = y.
    for i in (0..n).rev() {
        let row_off = i * n;
        let tail = dot_unrolled4(&lu.data[row_off + i + 1..row_off + n], &x[i + 1..n]);
        let diag = lu.data[row_off + i];
        if diag.abs() == 0.0 || !diag.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::lu_solve_factor zero pivot at {i}"),
            });
        }
        x[i] = (y[i] - tail) / diag;
    }
    Ok(())
}

/// Solve $A x = b$ using precomputed LU factors and row permutation.
fn lu_solve_factor(lu: &Matrix, perm: &[usize], b: &[f64]) -> Result<Vec<f64>> {
    let n = lu.nrows();
    let mut y = vec![0.0_f64; n];
    let mut x = vec![0.0_f64; n];
    lu_solve_factor_into(lu, perm, b, &mut y, &mut x)?;
    Ok(x)
}

/// Solve a general square linear system $A x = b$ via LU factorization with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let (lu, perm) = lu_decompose_partial(a)?;
    lu_solve_factor(&lu, &perm, b)
}

/// Invert a general non-singular square matrix $A$ via LU factorization with partial pivoting,
/// reusing scratch vectors across all $n$ columns.
pub fn lu_inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    let (lu, perm) = lu_decompose_partial(a)?;
    let mut inv = Matrix::zeros(n, n);
    let mut e = vec![0.0_f64; n];
    let mut y = vec![0.0_f64; n];
    let mut col = vec![0.0_f64; n];
    for j in 0..n {
        e[j] = 1.0;
        lu_solve_factor_into(&lu, &perm, &e, &mut y, &mut col)?;
        e[j] = 0.0;
        for (i, &ci) in col.iter().enumerate().take(n) {
            inv.data[i * n + j] = ci;
        }
    }
    Ok(inv)
}

/// Solve a symmetric (expected SPD) Newton search-direction system into `x_out`
/// using pre-allocated `scratch` (zero heap allocations on the fast Cholesky path).
pub(crate) fn solve_spd_robust_into(
    a: &Matrix,
    b: &[f64],
    x_out: &mut [f64],
    scratch: &mut SpdSolveScratch,
) -> Result<()> {
    let k = a.nrows();
    scratch.ensure_size(k);
    if cholesky_solve_into(a, b, x_out, scratch).is_ok() {
        return Ok(());
    }
    if k > 0 && k == a.ncols() && b.len() == k {
        let mut all_pos = true;
        for i in 0..k {
            let d = a.data[i * k + i];
            if !d.is_finite() || d <= 0.0 {
                all_pos = false;
                break;
            }
            scratch.inv_sqrt[i] = 1.0 / d.sqrt();
        }
        if all_pos {
            for (i, &bi) in b.iter().enumerate().take(k) {
                let si = scratch.inv_sqrt[i];
                scratch.b_eq[i] = si * bi;
                for j in 0..k {
                    scratch.a_eq.data[i * k + j] = si * a.data[i * k + j] * scratch.inv_sqrt[j];
                }
            }
            if cholesky_decompose_into(&scratch.a_eq, &mut scratch.l).is_ok()
                && cholesky_solve_factor_into(
                    &scratch.l,
                    &scratch.b_eq[..k],
                    &mut scratch.y,
                    &mut scratch.sol_eq,
                )
                .is_ok()
            {
                let mut all_fin = true;
                for (i, x_slot) in x_out.iter_mut().enumerate().take(k) {
                    let v = scratch.sol_eq[i] * scratch.inv_sqrt[i];
                    if !v.is_finite() {
                        all_fin = false;
                        break;
                    }
                    *x_slot = v;
                }
                if all_fin {
                    return Ok(());
                }
            }
            for &mu_rel in &[1e-10, 1e-8, 1e-6] {
                scratch.damped.data.copy_from_slice(&scratch.a_eq.data);
                for i in 0..k {
                    scratch.damped.data[i * k + i] += mu_rel;
                }
                if cholesky_decompose_into(&scratch.damped, &mut scratch.l).is_ok()
                    && cholesky_solve_factor_into(
                        &scratch.l,
                        &scratch.b_eq[..k],
                        &mut scratch.y,
                        &mut scratch.sol_eq,
                    )
                    .is_ok()
                {
                    let mut all_fin = true;
                    for (i, x_slot) in x_out.iter_mut().enumerate().take(k) {
                        let v = scratch.sol_eq[i] * scratch.inv_sqrt[i];
                        if !v.is_finite() {
                            all_fin = false;
                            break;
                        }
                        *x_slot = v;
                    }
                    if all_fin {
                        return Ok(());
                    }
                }
            }
        }
    }
    let tr_scale = (a.trace().unwrap_or(k as f64) / (k.max(1) as f64))
        .abs()
        .max(1.0);
    for &mu_rel in &[1e-10, 1e-8, 1e-6] {
        scratch.damped.data.copy_from_slice(&a.data);
        let shift = mu_rel * tr_scale;
        for i in 0..k {
            scratch.damped.data[i * k + i] += shift;
        }
        if cholesky_decompose_into(&scratch.damped, &mut scratch.l).is_ok()
            && cholesky_solve_factor_into(&scratch.l, b, &mut scratch.y, x_out).is_ok()
        {
            return Ok(());
        }
    }
    let sol = lu_solve(a, b)?;
    x_out[..k].copy_from_slice(&sol);
    Ok(())
}

/// Solve a symmetric positive-definite system $A x = b$ with zero artificial bias:
/// direct Cholesky $\to$ diagonally equilibrated Cholesky ($D^{-1/2} A D^{-1/2}$)
/// $\to$ LU with partial pivoting.
///
/// Use this for exact variance / influence-function linear systems where diagonal
/// damping would introduce bias.
pub(crate) fn solve_spd_exact(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let k = a.nrows();
    let mut scratch = SpdSolveScratch::new(k);
    let mut out = vec![0.0_f64; k];
    if cholesky_solve_into(a, b, &mut out, &mut scratch).is_ok() {
        return Ok(out);
    }
    if k > 0 && k == a.ncols() && b.len() == k {
        let mut all_pos = true;
        for i in 0..k {
            let d = a.data[i * k + i];
            if !d.is_finite() || d <= 0.0 {
                all_pos = false;
                break;
            }
            scratch.inv_sqrt[i] = 1.0 / d.sqrt();
        }
        if all_pos {
            for (i, &bi) in b.iter().enumerate().take(k) {
                let si = scratch.inv_sqrt[i];
                scratch.b_eq[i] = si * bi;
                for j in 0..k {
                    scratch.a_eq.data[i * k + j] = si * a.data[i * k + j] * scratch.inv_sqrt[j];
                }
            }
            if cholesky_decompose_into(&scratch.a_eq, &mut scratch.l).is_ok()
                && cholesky_solve_factor_into(
                    &scratch.l,
                    &scratch.b_eq[..k],
                    &mut scratch.y,
                    &mut scratch.sol_eq,
                )
                .is_ok()
            {
                let mut all_fin = true;
                for (i, o_slot) in out.iter_mut().enumerate().take(k) {
                    let v = scratch.sol_eq[i] * scratch.inv_sqrt[i];
                    if !v.is_finite() {
                        all_fin = false;
                        break;
                    }
                    *o_slot = v;
                }
                if all_fin {
                    return Ok(out);
                }
            }
        }
    }
    lu_solve(a, b)
}

/// Solve a symmetric (expected SPD) Newton search-direction system via Cholesky,
/// diagonally equilibrated Cholesky, minimal diagonally equilibrated Levenberg-Marquardt
/// damping fallback, and LU fallback.
pub(crate) fn solve_spd_robust(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let k = a.nrows();
    let mut scratch = SpdSolveScratch::new(k);
    let mut out = vec![0.0_f64; k];
    solve_spd_robust_into(a, b, &mut out, &mut scratch)?;
    Ok(out)
}

/// Blocked compact-WY Householder QR reduction ($Q_b = I - V T V^\top$, block size $NB = 32$)
/// for dense matrices exceeding $64 \times 64$ (`nrows > 64 && k > 64`).
///
/// Transforms trailing submatrix updates into L1-tiled BLAS-3 GEMM operations while
/// preserving exact orthogonal Householder backward stability.
fn householder_qr_reduce_blocked_wy(
    a: &mut [f64],
    mut rhs: Option<&mut [f64]>,
    nrows: usize,
    k: usize,
) {
    const NB: usize = 32;
    let cols = nrows.min(k);
    // Reusable WY scratch buffers allocated once for the entire factorization.
    let mut v_panel = vec![0.0_f64; nrows * NB];
    let mut vt_panel = vec![0.0_f64; NB * nrows];
    let mut betas = [0.0_f64; NB];
    let mut t_mat = [0.0_f64; NB * NB];
    let mut z_vec = [0.0_f64; NB];
    let mut panel_dots = [0.0_f64; NB];
    let mut w_work = vec![0.0_f64; NB * k];
    let mut w2_work = vec![0.0_f64; NB * k];
    let mut c_tile = vec![0.0_f64; nrows * k];

    let mut jb = 0usize;
    while jb < cols {
        let bs = (cols - jb).min(NB);
        let m_panel = nrows - jb;

        // Zero V[0..m_panel, 0..bs]
        v_panel[..m_panel * bs].fill(0.0);

        // 1. Panel factorization: factor columns jb..jb+bs in-place with unit-normalized v_p[p] = 1.
        for p in 0..bs {
            let col = jb + p;
            let row_start = jb + p;

            let mut max_abs = 0.0_f64;
            for i in row_start..nrows {
                let val = a[i * k + col].abs();
                if val > max_abs {
                    max_abs = val;
                }
            }
            if max_abs == 0.0 {
                betas[p] = 0.0;
                continue;
            }
            let inv_max = 1.0 / max_abs;
            let mut sum_sq = 0.0_f64;
            for i in row_start..nrows {
                let s = a[i * k + col] * inv_max;
                sum_sq += s * s;
            }
            let norm = max_abs * sum_sq.sqrt();
            let x0 = a[row_start * k + col];
            let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
            let r_jj = -sign * norm;
            let v0 = x0 - r_jj;
            let inv_v0 = 1.0 / v0;

            v_panel[p * bs + p] = 1.0;
            let mut tail_sq = 0.0_f64;
            for r in (p + 1)..m_panel {
                let vr = a[(jb + r) * k + col] * inv_v0;
                v_panel[r * bs + p] = vr;
                tail_sq += vr * vr;
            }
            let beta = 2.0 / (1.0 + tail_sq);
            betas[p] = beta;

            a[row_start * k + col] = r_jj;
            for i in (row_start + 1)..nrows {
                a[i * k + col] = 0.0;
            }

            // Apply reflector I - beta v v^T to remaining columns inside panel (col+1..jb+bs).
            let rem_panel = bs - (p + 1);
            if rem_panel > 0 {
                panel_dots[..rem_panel].fill(0.0);
                for r in p..m_panel {
                    let vr = v_panel[r * bs + p];
                    let row_tail = &a[(jb + r) * k + (col + 1)..(jb + r) * k + (jb + bs)];
                    axpy_unrolled4(&mut panel_dots[..rem_panel], vr, row_tail);
                }
                for d in panel_dots.iter_mut().take(rem_panel) {
                    *d *= beta;
                }
                for r in p..m_panel {
                    let vr = v_panel[r * bs + p];
                    let row_tail = &mut a[(jb + r) * k + (col + 1)..(jb + r) * k + (jb + bs)];
                    axpy_unrolled4(row_tail, -vr, &panel_dots[..rem_panel]);
                }
            }

            // Apply reflector directly to RHS vector if present.
            if let Some(ref mut rhs_slice) = rhs {
                let mut dot_vb = 0.0_f64;
                for r in p..m_panel {
                    dot_vb += v_panel[r * bs + p] * rhs_slice[jb + r];
                }
                let scale_b = beta * dot_vb;
                for r in p..m_panel {
                    rhs_slice[jb + r] -= scale_b * v_panel[r * bs + p];
                }
            }
        }

        // 2. Trailing BLAS-3 update: C <- C - V * (T^T * (V^T * C)) for columns jb+bs..k.
        let rem_cols = k.saturating_sub(jb + bs);
        if rem_cols > 0 {
            // Transpose V (m_panel x bs) -> V^T (bs x m_panel) for contiguous dot products & GEMM.
            for r in 0..m_panel {
                let v_row = &v_panel[r * bs..(r + 1) * bs];
                for p in 0..bs {
                    vt_panel[p * m_panel + r] = v_row[p];
                }
            }

            // Build compact upper-triangular T (bs x bs) such that Q_b = I - V T V^T.
            t_mat[..bs * bs].fill(0.0);
            for p in 0..bs {
                let bp = betas[p];
                if bp == 0.0 {
                    continue;
                }
                let vp = &vt_panel[p * m_panel + p..(p + 1) * m_panel];
                for q in 0..p {
                    let vq = &vt_panel[q * m_panel + p..(q + 1) * m_panel];
                    z_vec[q] = -bp * dot_unrolled4(vq, vp);
                }
                for r_t in 0..p {
                    let sum = dot_unrolled4(&t_mat[r_t * bs + r_t..r_t * bs + p], &z_vec[r_t..p]);
                    t_mat[r_t * bs + p] = sum;
                }
                t_mat[p * bs + p] = bp;
            }

            // Pack trailing C (m_panel x rem_cols) contiguously for L1-tiled GEMM.
            for r in 0..m_panel {
                c_tile[r * rem_cols..(r + 1) * rem_cols]
                    .copy_from_slice(&a[(jb + r) * k + (jb + bs)..(jb + r) * k + k]);
            }

            // W = V^T * C (bs x rem_cols)
            let w_sub = &mut w_work[..bs * rem_cols];
            w_sub.fill(0.0);
            matmul_slab(
                &vt_panel[..bs * m_panel],
                bs,
                m_panel,
                &c_tile[..m_panel * rem_cols],
                rem_cols,
                w_sub,
            );

            // W2 = -T^T * W (bs x rem_cols) where T^T is lower triangular.
            let w2_sub = &mut w2_work[..bs * rem_cols];
            w2_sub.fill(0.0);
            for p in 0..bs {
                let w2_row = &mut w2_sub[p * rem_cols..(p + 1) * rem_cols];
                for q in 0..=p {
                    let t_qp = t_mat[q * bs + p];
                    if t_qp != 0.0 {
                        axpy_unrolled4(w2_row, -t_qp, &w_sub[q * rem_cols..(q + 1) * rem_cols]);
                    }
                }
            }

            // C += V * W2 (m_panel x rem_cols), using L1-tiled 4x4 register GEMM.
            matmul_slab(
                &v_panel[..m_panel * bs],
                m_panel,
                bs,
                w2_sub,
                rem_cols,
                &mut c_tile[..m_panel * rem_cols],
            );

            // Scatter updated trailing block back into a.
            for r in 0..m_panel {
                a[(jb + r) * k + (jb + bs)..(jb + r) * k + k]
                    .copy_from_slice(&c_tile[r * rem_cols..(r + 1) * rem_cols]);
            }
        }

        jb += bs;
    }
}

/// In-place Householder QR reduction of `a` (`nrows x k`) and `rhs` (`nrows`) without
/// failing on zero columns (needed for multi-core Tall-Skinny QR chunks).
///
/// Dispatches to blocked compact-WY Householder QR when `nrows > 64 && k > 64`.
fn householder_qr_reduce_block(
    a: &mut [f64],
    rhs: &mut [f64],
    nrows: usize,
    k: usize,
    v: &mut [f64],
    dots: &mut [f64],
) {
    if nrows > 64 && k > 64 {
        householder_qr_reduce_blocked_wy(a, Some(rhs), nrows, k);
        return;
    }
    let cols = nrows.min(k);
    for j in 0..cols {
        let mut max_abs = 0.0_f64;
        for i in j..nrows {
            let val = a[i * k + j].abs();
            if val > max_abs {
                max_abs = val;
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        let inv_max = 1.0 / max_abs;
        let mut sum_sq = 0.0_f64;
        for i in j..nrows {
            let scaled = a[i * k + j] * inv_max;
            sum_sq += scaled * scaled;
        }
        let norm = max_abs * sum_sq.sqrt();
        let x0 = a[j * k + j];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let r_jj = -sign * norm;

        v[j] = x0 - r_jj;
        for (i, vi) in v.iter_mut().enumerate().take(nrows).skip(j + 1) {
            *vi = a[i * k + j];
        }
        let v_sq = dot_unrolled4(&v[j..nrows], &v[j..nrows]);
        if v_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_sq;

        a[j * k + j] = r_jj;
        for i in (j + 1)..nrows {
            a[i * k + j] = 0.0;
        }

        let rem = k - (j + 1);
        dots[..rem].fill(0.0);
        let mut dot_vb = 0.0_f64;
        for (i, &vi) in v.iter().enumerate().take(nrows).skip(j) {
            if rem > 0 {
                let row_tail = &a[i * k + (j + 1)..(i + 1) * k];
                axpy_unrolled4(&mut dots[..rem], vi, row_tail);
            }
            dot_vb += vi * rhs[i];
        }
        for d in dots.iter_mut().take(rem) {
            *d *= beta;
        }
        let scale_b = beta * dot_vb;

        for (i, &vi) in v.iter().enumerate().take(nrows).skip(j) {
            if rem > 0 {
                let row_tail = &mut a[i * k + (j + 1)..(i + 1) * k];
                axpy_unrolled4(row_tail, -vi, &dots[..rem]);
            }
            rhs[i] -= scale_b * vi;
        }
    }
}

/// L1-resident streaming triangular-dense Householder QR (`DTTQRT`) reducing a tall-skinny
/// chunk `sub_x` (`nr x k`) and optional `sub_y` / `sub_w` directly into an upper-triangular
/// `k x k` factor `r_mat` and length-`k` projected RHS `r_rhs` without cloning `sub_x`.
#[allow(clippy::too_many_arguments)]
fn streaming_tsqr_chunk(
    sub_x: &[f64],
    sub_y: Option<&[f64]>,
    sub_w: Option<&[f64]>,
    row_offset: usize,
    nr: usize,
    k: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let block_rows = if k <= 24 { 128 } else { 64 };
    let mut r_mat = vec![0.0_f64; k * k];
    let mut r_rhs = vec![0.0_f64; k];
    let mut block_a = vec![0.0_f64; block_rows * k];
    let mut block_rhs = vec![0.0_f64; block_rows];
    let mut v_tail = vec![0.0_f64; block_rows];
    let mut dots = vec![0.0_f64; k];

    let mut pos = 0usize;
    while pos < nr {
        let b = (nr - pos).min(block_rows);
        // Copy & validate b rows (applying sqrt(w) if weighted) in one streaming pass.
        if let Some(w_all) = sub_w {
            for local_i in 0..b {
                let gi = pos + local_i;
                let wi = w_all[gi];
                if !wi.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "linalg::qr_ols weights".to_string(),
                        index: Some(row_offset + gi),
                    });
                }
                if wi < 0.0 {
                    return Err(IpwError::InvalidParameter {
                        name: "weights".to_string(),
                        detail: format!(
                            "negative weight {wi} at index {} in qr_ols",
                            row_offset + gi
                        ),
                    });
                }
                let sw = wi.sqrt();
                if let Some(y_all) = sub_y {
                    let yi = y_all[gi];
                    if !yi.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: "linalg::qr_ols y".to_string(),
                            index: Some(row_offset + gi),
                        });
                    }
                    block_rhs[local_i] = yi * sw;
                }
                let src = &sub_x[gi * k..(gi + 1) * k];
                let dst = &mut block_a[local_i * k..(local_i + 1) * k];
                for (c, (&val, d_slot)) in src.iter().zip(dst.iter_mut()).enumerate() {
                    if !val.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: "linalg::qr_ols x".to_string(),
                            index: Some((row_offset + gi) * k + c),
                        });
                    }
                    *d_slot = val * sw;
                }
            }
        } else {
            for local_i in 0..b {
                let gi = pos + local_i;
                if let Some(y_all) = sub_y {
                    let yi = y_all[gi];
                    if !yi.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: "linalg::qr_ols y".to_string(),
                            index: Some(row_offset + gi),
                        });
                    }
                    block_rhs[local_i] = yi;
                }
                let src = &sub_x[gi * k..(gi + 1) * k];
                let dst = &mut block_a[local_i * k..(local_i + 1) * k];
                for (c, (&val, d_slot)) in src.iter().zip(dst.iter_mut()).enumerate() {
                    if !val.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: if sub_y.is_some() {
                                "linalg::qr_ols x".to_string()
                            } else {
                                "linalg::independent_columns_qr".to_string()
                            },
                            index: Some((row_offset + gi) * k + c),
                        });
                    }
                    *d_slot = val;
                }
            }
        }

        // Exact orthogonal Householder merge of [R (upper tri); block_a (b x k)] into R.
        for j in 0..k {
            let x0 = r_mat[j * k + j];
            let mut max_abs = x0.abs();
            for i in 0..b {
                let av = block_a[i * k + j].abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                continue;
            }
            let inv_max = 1.0 / max_abs;
            let s0 = x0 * inv_max;
            let mut sum_sq = s0 * s0;
            for i in 0..b {
                let vi = block_a[i * k + j];
                v_tail[i] = vi;
                let si = vi * inv_max;
                sum_sq += si * si;
            }
            let norm = max_abs * sum_sq.sqrt();
            let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
            let r_jj = -sign * norm;
            let v0 = x0 - r_jj;
            let v_sq = v0 * v0 + dot_unrolled4(&v_tail[..b], &v_tail[..b]);
            if v_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_sq;
            r_mat[j * k + j] = r_jj;

            let rem = k - (j + 1);
            if rem > 0 {
                let r_row = &r_mat[j * k + (j + 1)..(j + 1) * k];
                for (d_slot, &rv) in dots[..rem].iter_mut().zip(r_row.iter()) {
                    *d_slot = v0 * rv;
                }
                for (i, &vi) in v_tail.iter().enumerate().take(b) {
                    if vi != 0.0 {
                        axpy_unrolled4(
                            &mut dots[..rem],
                            vi,
                            &block_a[i * k + (j + 1)..(i + 1) * k],
                        );
                    }
                }
                for d_slot in dots.iter_mut().take(rem) {
                    *d_slot *= beta;
                }
                axpy_unrolled4(&mut r_mat[j * k + (j + 1)..(j + 1) * k], -v0, &dots[..rem]);
                for (i, &vi) in v_tail.iter().enumerate().take(b) {
                    if vi != 0.0 {
                        axpy_unrolled4(
                            &mut block_a[i * k + (j + 1)..(i + 1) * k],
                            -vi,
                            &dots[..rem],
                        );
                    }
                }
            }
            if sub_y.is_some() {
                let dot_vb = v0 * r_rhs[j] + dot_unrolled4(&v_tail[..b], &block_rhs[..b]);
                let scale_b = beta * dot_vb;
                r_rhs[j] -= scale_b * v0;
                axpy_unrolled4(&mut block_rhs[..b], -scale_b, &v_tail[..b]);
            }
        }
        pos += b;
    }

    Ok((r_mat, r_rhs))
}

/// Solve linear least squares $\min_\gamma \|X \gamma - y\|_2^2$ via Householder QR factorization.
///
/// Optionally accepts non-negative observation weights `weights` ($\sqrt{w_i}$-scaled rows).
/// Uses L1-resident streaming multi-core Tall-Skinny QR (TSQR) via `std::thread::scope`
/// for tall-skinny designs and blocked compact-WY Householder QR ($NB = 32$) when dense
/// dimensions exceed $64 \times 64$.
pub fn qr_ols(x: &Matrix, y: &[f64], weights: Option<&[f64]>) -> Result<Vec<f64>> {
    let n = x.nrows();
    let k = x.ncols();
    if n == 0 || k == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::qr_ols".to_string(),
        });
    }
    if y.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: y.len(),
            context: "linalg::qr_ols y".to_string(),
        });
    }
    if n < k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: n,
            context: "linalg::qr_ols requires n >= k".to_string(),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "linalg::qr_ols weights".to_string(),
            });
        }
    }

    let n_threads = if n >= 2048 && n >= k.saturating_mul(4) {
        worker_count(n, 1024.max(k * 2))
    } else {
        1
    };

    let (r_mat, q_rhs) = if n_threads == 1 {
        if k <= 64 && n >= k.saturating_mul(2).max(128) {
            streaming_tsqr_chunk(x.as_slice(), Some(y), weights, 0, n, k)?
        } else {
            let mut a = x.as_slice().to_vec();
            let mut rhs = y.to_vec();

            for (i, &yi) in rhs.iter().enumerate() {
                if !yi.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "linalg::qr_ols y".to_string(),
                        index: Some(i),
                    });
                }
            }
            for (idx, &val) in a.iter().enumerate() {
                if !val.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "linalg::qr_ols x".to_string(),
                        index: Some(idx),
                    });
                }
            }

            if let Some(w) = weights {
                for (i, &wi) in w.iter().enumerate().take(n) {
                    if !wi.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: "linalg::qr_ols weights".to_string(),
                            index: Some(i),
                        });
                    }
                    if wi < 0.0 {
                        return Err(IpwError::InvalidParameter {
                            name: "weights".to_string(),
                            detail: format!("negative weight {wi} at index {i} in qr_ols"),
                        });
                    }
                    let sw = wi.sqrt();
                    rhs[i] *= sw;
                    let row = &mut a[i * k..(i + 1) * k];
                    for c in row.iter_mut() {
                        *c *= sw;
                    }
                }
            }

            let mut v = vec![0.0_f64; n];
            let mut dots = vec![0.0_f64; k];
            householder_qr_reduce_block(&mut a, &mut rhs, n, k, &mut v, &mut dots);
            (a[..k * k].to_vec(), rhs[..k].to_vec())
        }
    } else {
        // Multi-core L1-resident Tall-Skinny QR (TSQR): orthogonal QR on disjoint row chunks,
        // then stack the upper-triangular factors [R_0; ...; R_{T-1}] and reduce once more.
        let chunk_rows = n.div_ceil(n_threads);
        let x_slice = x.as_slice();
        let blocks: Vec<Result<(Vec<f64>, Vec<f64>)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let nr = end - start;
                let sub_x = &x_slice[start * k..end * k];
                let sub_y = &y[start..end];
                let sub_w = weights.map(|w| &w[start..end]);
                handles.push(s.spawn(move || -> Result<(Vec<f64>, Vec<f64>)> {
                    if k <= 64 {
                        streaming_tsqr_chunk(sub_x, Some(sub_y), sub_w, start, nr, k)
                    } else {
                        for (local_i, &yi) in sub_y.iter().enumerate() {
                            if !yi.is_finite() {
                                return Err(IpwError::NonFiniteValue {
                                    context: "linalg::qr_ols y".to_string(),
                                    index: Some(start + local_i),
                                });
                            }
                        }
                        for (local_idx, &val) in sub_x.iter().enumerate() {
                            if !val.is_finite() {
                                return Err(IpwError::NonFiniteValue {
                                    context: "linalg::qr_ols x".to_string(),
                                    index: Some(start * k + local_idx),
                                });
                            }
                        }
                        let mut loc_a = sub_x.to_vec();
                        let mut loc_rhs = sub_y.to_vec();
                        if let Some(w) = sub_w {
                            for (local_i, &wi) in w.iter().enumerate().take(nr) {
                                if !wi.is_finite() {
                                    return Err(IpwError::NonFiniteValue {
                                        context: "linalg::qr_ols weights".to_string(),
                                        index: Some(start + local_i),
                                    });
                                }
                                if wi < 0.0 {
                                    return Err(IpwError::InvalidParameter {
                                        name: "weights".to_string(),
                                        detail: format!(
                                            "negative weight {wi} at index {} in qr_ols",
                                            start + local_i
                                        ),
                                    });
                                }
                                let sw = wi.sqrt();
                                loc_rhs[local_i] *= sw;
                                let row = &mut loc_a[local_i * k..(local_i + 1) * k];
                                for c in row.iter_mut() {
                                    *c *= sw;
                                }
                            }
                        }
                        let mut v = vec![0.0_f64; nr];
                        let mut dots = vec![0.0_f64; k];
                        householder_qr_reduce_block(
                            &mut loc_a,
                            &mut loc_rhs,
                            nr,
                            k,
                            &mut v,
                            &mut dots,
                        );
                        let kept_rows = nr.min(k);
                        Ok((
                            loc_a[..kept_rows * k].to_vec(),
                            loc_rhs[..kept_rows].to_vec(),
                        ))
                    }
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in qr_ols".to_string(),
                    })),
                }
            }
            out
        });

        let mut stacked_a = Vec::with_capacity(n_threads * k * k);
        let mut stacked_rhs = Vec::with_capacity(n_threads * k);
        for res in blocks {
            let (ra, rb) = res?;
            stacked_a.extend_from_slice(&ra);
            stacked_rhs.extend_from_slice(&rb);
        }
        let m_stack = stacked_rhs.len();
        let mut v = vec![0.0_f64; m_stack];
        let mut dots = vec![0.0_f64; k];
        householder_qr_reduce_block(
            &mut stacked_a,
            &mut stacked_rhs,
            m_stack,
            k,
            &mut v,
            &mut dots,
        );
        (stacked_a[..k * k].to_vec(), stacked_rhs[..k].to_vec())
    };

    // Check scale-invariant numerical rank of upper-triangular R:
    // Because Householder QR preserves each column's Euclidean norm (||R[:,j]||_2 = ||A[:,j]||_2),
    // comparing |R_{jj}| against 1e-12 * ||R[:,j]||_2 avoids falsely flagging well-conditioned
    // mixed-unit designs (e.g., covariates at 1e6 alongside 1e-6) as singular.
    for j in 0..k {
        let mut col_max = 0.0_f64;
        for i in 0..=j {
            let av = r_mat[i * k + j].abs();
            if av > col_max {
                col_max = av;
            }
        }
        if col_max == 0.0 || !col_max.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::qr_ols zero column norm at {j}"),
            });
        }
        let inv_m = 1.0 / col_max;
        let mut ssq = 0.0_f64;
        for i in 0..=j {
            let s = r_mat[i * k + j] * inv_m;
            ssq += s * s;
        }
        let col_norm = col_max * ssq.sqrt();
        if r_mat[j * k + j].abs() <= 1e-12 * col_norm {
            return Err(IpwError::SingularMatrix {
                context: format!(
                    "linalg::qr_ols near-singular R diagonal at {j} ({:.3e}, col_norm={col_norm:.3e})",
                    r_mat[j * k + j]
                ),
            });
        }
    }

    // Back-substitution R * gamma = Q^T y.
    let mut gamma = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut sum = q_rhs[i];
        let row_off = i * k;
        for (j, &gj) in gamma.iter().enumerate().take(k).skip(i + 1) {
            sum -= r_mat[row_off + j] * gj;
        }
        gamma[i] = sum / r_mat[row_off + i];
    }
    Ok(gamma)
}

/// Solve weighted/unweighted linear least squares over an indexed row subset `row_indices`
/// of `x` (optionally prepending an intercept column of ones and selecting `col_indices`),
/// streaming rows directly into L1-resident Householder TSQR blocks with zero intermediate
/// `N_sub x k` matrix allocation.
pub(crate) fn qr_ols_indexed(
    x: &Matrix,
    y_all: &[f64],
    row_indices: &[usize],
    col_indices: Option<&[usize]>,
    include_intercept: bool,
    weights: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let n = row_indices.len();
    let p_src = x.ncols();
    let p_sel = col_indices.map_or(p_src, |c| c.len());
    let k = p_sel + usize::from(include_intercept);
    if n == 0 || k == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::qr_ols_indexed".to_string(),
        });
    }
    if n < k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: n,
            context: "linalg::qr_ols_indexed requires n >= k".to_string(),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: w.len(),
                context: "linalg::qr_ols_indexed weights".to_string(),
            });
        }
    }

    // For very wide designs (k > 64), materialize and delegate to blocked compact-WY qr_ols.
    if k > 64 {
        let x_slice = x.as_slice();
        let mut data = Vec::with_capacity(n * k);
        let mut y_sub = Vec::with_capacity(n);
        for &r in row_indices {
            y_sub.push(y_all[r]);
            if include_intercept {
                data.push(1.0);
            }
            let row = &x_slice[r * p_src..(r + 1) * p_src];
            if let Some(cols) = col_indices {
                for &c in cols {
                    data.push(row[c]);
                }
            } else {
                data.extend_from_slice(row);
            }
        }
        let design = Matrix::from_vec(n, k, data)?;
        return qr_ols(&design, &y_sub, weights);
    }

    let x_slice = x.as_slice();
    let reduce_slice = |sub_idx: &[usize],
                        sub_w: Option<&[f64]>,
                        base_off: usize|
     -> Result<(Vec<f64>, Vec<f64>)> {
        let nr = sub_idx.len();
        let block_rows = if k <= 24 { 128 } else { 64 };
        let mut r_mat = vec![0.0_f64; k * k];
        let mut r_rhs = vec![0.0_f64; k];
        let mut block_a = vec![0.0_f64; block_rows * k];
        let mut block_rhs = vec![0.0_f64; block_rows];
        let mut v_tail = vec![0.0_f64; block_rows];
        let mut dots = vec![0.0_f64; k];
        let off = usize::from(include_intercept);

        let mut pos = 0usize;
        while pos < nr {
            let b = (nr - pos).min(block_rows);
            for local_i in 0..b {
                let gi = pos + local_i;
                let row_id = sub_idx[gi];
                let sw = if let Some(w_all) = sub_w {
                    let wi = w_all[gi];
                    if !wi.is_finite() {
                        return Err(IpwError::NonFiniteValue {
                            context: "linalg::qr_ols weights".to_string(),
                            index: Some(base_off + gi),
                        });
                    }
                    if wi < 0.0 {
                        return Err(IpwError::InvalidParameter {
                            name: "weights".to_string(),
                            detail: format!(
                                "negative weight {wi} at index {} in qr_ols",
                                base_off + gi
                            ),
                        });
                    }
                    wi.sqrt()
                } else {
                    1.0
                };
                let yi = y_all[row_id];
                if !yi.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "linalg::qr_ols y".to_string(),
                        index: Some(row_id),
                    });
                }
                block_rhs[local_i] = yi * sw;
                let src = &x_slice[row_id * p_src..(row_id + 1) * p_src];
                let dst = &mut block_a[local_i * k..(local_i + 1) * k];
                if include_intercept {
                    dst[0] = sw;
                }
                if let Some(cols) = col_indices {
                    for (j, &c) in cols.iter().enumerate() {
                        dst[off + j] = src[c] * sw;
                    }
                } else if sub_w.is_some() {
                    for (d_slot, &val) in dst[off..k].iter_mut().zip(src.iter()) {
                        *d_slot = val * sw;
                    }
                } else {
                    dst[off..k].copy_from_slice(src);
                }
            }

            for j in 0..k {
                let x0 = r_mat[j * k + j];
                let mut max_abs = x0.abs();
                for i in 0..b {
                    let av = block_a[i * k + j].abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                if max_abs == 0.0 {
                    continue;
                }
                let inv_max = 1.0 / max_abs;
                let s0 = x0 * inv_max;
                let mut sum_sq = s0 * s0;
                for i in 0..b {
                    let vi = block_a[i * k + j];
                    v_tail[i] = vi;
                    let si = vi * inv_max;
                    sum_sq += si * si;
                }
                let norm = max_abs * sum_sq.sqrt();
                let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
                let r_jj = -sign * norm;
                let v0 = x0 - r_jj;
                let v_sq = v0 * v0 + dot_unrolled4(&v_tail[..b], &v_tail[..b]);
                if v_sq == 0.0 {
                    continue;
                }
                let beta = 2.0 / v_sq;
                r_mat[j * k + j] = r_jj;

                let rem = k - (j + 1);
                if rem > 0 {
                    let r_row = &r_mat[j * k + (j + 1)..(j + 1) * k];
                    for (d_slot, &rv) in dots[..rem].iter_mut().zip(r_row.iter()) {
                        *d_slot = v0 * rv;
                    }
                    for (i, &vi) in v_tail.iter().enumerate().take(b) {
                        if vi != 0.0 {
                            axpy_unrolled4(
                                &mut dots[..rem],
                                vi,
                                &block_a[i * k + (j + 1)..(i + 1) * k],
                            );
                        }
                    }
                    for d_slot in dots.iter_mut().take(rem) {
                        *d_slot *= beta;
                    }
                    axpy_unrolled4(&mut r_mat[j * k + (j + 1)..(j + 1) * k], -v0, &dots[..rem]);
                    for (i, &vi) in v_tail.iter().enumerate().take(b) {
                        if vi != 0.0 {
                            axpy_unrolled4(
                                &mut block_a[i * k + (j + 1)..(i + 1) * k],
                                -vi,
                                &dots[..rem],
                            );
                        }
                    }
                }
                let dot_vb = v0 * r_rhs[j] + dot_unrolled4(&v_tail[..b], &block_rhs[..b]);
                let scale_b = beta * dot_vb;
                r_rhs[j] -= scale_b * v0;
                axpy_unrolled4(&mut block_rhs[..b], -scale_b, &v_tail[..b]);
            }
            pos += b;
        }
        Ok((r_mat, r_rhs))
    };

    let n_threads = if n >= 2048 && n >= k.saturating_mul(4) {
        worker_count(n, 1024.max(k * 2))
    } else {
        1
    };

    let (r_mat, q_rhs) = if n_threads == 1 {
        reduce_slice(row_indices, weights, 0)?
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let f_ref = &reduce_slice;
        let blocks: Vec<Result<(Vec<f64>, Vec<f64>)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let sub_idx = &row_indices[start..end];
                let sub_w = weights.map(|w| &w[start..end]);
                handles.push(s.spawn(move || f_ref(sub_idx, sub_w, start)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in qr_ols_indexed".to_string(),
                    })),
                }
            }
            out
        });
        let mut stacked_a = Vec::with_capacity(n_threads * k * k);
        let mut stacked_rhs = Vec::with_capacity(n_threads * k);
        for res in blocks {
            let (ra, rb) = res?;
            stacked_a.extend_from_slice(&ra);
            stacked_rhs.extend_from_slice(&rb);
        }
        let m_stack = stacked_rhs.len();
        let mut v = vec![0.0_f64; m_stack];
        let mut dots = vec![0.0_f64; k];
        householder_qr_reduce_block(
            &mut stacked_a,
            &mut stacked_rhs,
            m_stack,
            k,
            &mut v,
            &mut dots,
        );
        (stacked_a[..k * k].to_vec(), stacked_rhs[..k].to_vec())
    };

    for j in 0..k {
        let mut col_max = 0.0_f64;
        for i in 0..=j {
            let av = r_mat[i * k + j].abs();
            if av > col_max {
                col_max = av;
            }
        }
        if col_max == 0.0 || !col_max.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::qr_ols zero column norm at {j}"),
            });
        }
        let inv_m = 1.0 / col_max;
        let mut ssq = 0.0_f64;
        for i in 0..=j {
            let s = r_mat[i * k + j] * inv_m;
            ssq += s * s;
        }
        let col_norm = col_max * ssq.sqrt();
        if r_mat[j * k + j].abs() <= 1e-12 * col_norm {
            return Err(IpwError::SingularMatrix {
                context: format!(
                    "linalg::qr_ols near-singular R diagonal at {j} ({:.3e}, col_norm={col_norm:.3e})",
                    r_mat[j * k + j]
                ),
            });
        }
    }

    let mut gamma = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut sum = q_rhs[i];
        let row_off = i * k;
        for (j, &gj) in gamma.iter().enumerate().take(k).skip(i + 1) {
            sum -= r_mat[row_off + j] * gj;
        }
        gamma[i] = sum / r_mat[row_off + i];
    }
    Ok(gamma)
}

/// In-place Householder QR reduction of `a` (`nrows x k`) without RHS (for TSQR rank checks).
fn householder_qr_reduce_a_only(
    a: &mut [f64],
    nrows: usize,
    k: usize,
    v: &mut [f64],
    dots: &mut [f64],
) {
    if nrows > 64 && k > 64 {
        householder_qr_reduce_blocked_wy(a, None, nrows, k);
        return;
    }
    let cols = nrows.min(k);
    for j in 0..cols {
        let mut max_abs = 0.0_f64;
        for i in j..nrows {
            let val = a[i * k + j].abs();
            if val > max_abs {
                max_abs = val;
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        let inv_max = 1.0 / max_abs;
        let mut sum_sq = 0.0_f64;
        for i in j..nrows {
            let scaled = a[i * k + j] * inv_max;
            sum_sq += scaled * scaled;
        }
        let norm = max_abs * sum_sq.sqrt();
        let x0 = a[j * k + j];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let r_jj = -sign * norm;

        v[j] = x0 - r_jj;
        for (i, vi) in v.iter_mut().enumerate().take(nrows).skip(j + 1) {
            *vi = a[i * k + j];
        }
        let v_sq = dot_unrolled4(&v[j..nrows], &v[j..nrows]);
        if v_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_sq;

        a[j * k + j] = r_jj;
        for i in (j + 1)..nrows {
            a[i * k + j] = 0.0;
        }

        let rem = k - (j + 1);
        if rem > 0 {
            dots[..rem].fill(0.0);
            for (i, &vi) in v.iter().enumerate().take(nrows).skip(j) {
                let row_tail = &a[i * k + (j + 1)..(i + 1) * k];
                axpy_unrolled4(&mut dots[..rem], vi, row_tail);
            }
            for d in dots.iter_mut().take(rem) {
                *d *= beta;
            }
            for (i, &vi) in v.iter().enumerate().take(nrows).skip(j) {
                let row_tail = &mut a[i * k + (j + 1)..(i + 1) * k];
                axpy_unrolled4(row_tail, -vi, &dots[..rem]);
            }
        }
    }
}

/// Streaming L1-resident Householder TSQR over an indexed/standardized column subset of `src`
/// (zero intermediate `N x p` matrix allocation).
fn streaming_tsqr_chunk_standardized(
    src_slice: &[f64],
    r_raw: usize,
    row_start: usize,
    nr: usize,
    cols: &[usize],
    means: &[f64],
    inv_sds: &[f64],
) -> Vec<f64> {
    let k = cols.len();
    let block_rows = if k <= 24 { 128 } else { 64 };
    let mut r_mat = vec![0.0_f64; k * k];
    let mut block_a = vec![0.0_f64; block_rows * k];
    let mut v_tail = vec![0.0_f64; block_rows];
    let mut dots = vec![0.0_f64; k];

    let mut pos = 0usize;
    while pos < nr {
        let b = (nr - pos).min(block_rows);
        for local_i in 0..b {
            let src_row = &src_slice
                [(row_start + pos + local_i) * r_raw..(row_start + pos + local_i + 1) * r_raw];
            let dst = &mut block_a[local_i * k..(local_i + 1) * k];
            for (l, &orig_j) in cols.iter().enumerate() {
                dst[l] = (src_row[orig_j] - means[orig_j]) * inv_sds[orig_j];
            }
        }
        for j in 0..k {
            let x0 = r_mat[j * k + j];
            let mut max_abs = x0.abs();
            for i in 0..b {
                let av = block_a[i * k + j].abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                continue;
            }
            let inv_max = 1.0 / max_abs;
            let s0 = x0 * inv_max;
            let mut sum_sq = s0 * s0;
            for i in 0..b {
                let vi = block_a[i * k + j];
                v_tail[i] = vi;
                let si = vi * inv_max;
                sum_sq += si * si;
            }
            let norm = max_abs * sum_sq.sqrt();
            let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
            let r_jj = -sign * norm;
            let v0 = x0 - r_jj;
            let v_sq = v0 * v0 + dot_unrolled4(&v_tail[..b], &v_tail[..b]);
            if v_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_sq;
            r_mat[j * k + j] = r_jj;
            let rem = k - (j + 1);
            if rem > 0 {
                let r_row = &r_mat[j * k + (j + 1)..(j + 1) * k];
                for (d_slot, &rv) in dots[..rem].iter_mut().zip(r_row.iter()) {
                    *d_slot = v0 * rv;
                }
                for (i, &vi) in v_tail.iter().enumerate().take(b) {
                    if vi != 0.0 {
                        axpy_unrolled4(
                            &mut dots[..rem],
                            vi,
                            &block_a[i * k + (j + 1)..(i + 1) * k],
                        );
                    }
                }
                for d_slot in dots.iter_mut().take(rem) {
                    *d_slot *= beta;
                }
                axpy_unrolled4(&mut r_mat[j * k + (j + 1)..(j + 1) * k], -v0, &dots[..rem]);
                for (i, &vi) in v_tail.iter().enumerate().take(b) {
                    if vi != 0.0 {
                        axpy_unrolled4(
                            &mut block_a[i * k + (j + 1)..(i + 1) * k],
                            -vi,
                            &dots[..rem],
                        );
                    }
                }
            }
        }
        pos += b;
    }
    r_mat
}

/// Column-pivoted Householder QR rank selection directly on standardized columns `cols` of `src`
/// without allocating a full centered/scaled `N x p` copy.
pub(crate) fn independent_columns_qr_standardized(
    src: &Matrix,
    means: &[f64],
    sds: &[f64],
    cols: &[usize],
    tol: f64,
) -> Result<Vec<usize>> {
    let n_orig = src.nrows();
    let r_raw = src.ncols();
    let p = cols.len();
    if n_orig == 0 || p == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::independent_columns_qr_standardized".to_string(),
        });
    }
    let inv_sds: Vec<f64> = sds
        .iter()
        .map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 })
        .collect();
    let n_threads = if n_orig >= 2048 && n_orig >= p.saturating_mul(4) {
        worker_count(n_orig, 1024.max(p * 2))
    } else {
        1
    };
    let src_slice = src.as_slice();
    let (a, n) = if n_threads == 1 {
        if p <= 64 {
            let r_mat = streaming_tsqr_chunk_standardized(
                src_slice, r_raw, 0, n_orig, cols, means, &inv_sds,
            );
            (Matrix::from_vec(p, p, r_mat)?, p)
        } else {
            let mut data = Vec::with_capacity(n_orig * p);
            for r in 0..n_orig {
                let row = &src_slice[r * r_raw..(r + 1) * r_raw];
                for &orig_j in cols {
                    data.push((row[orig_j] - means[orig_j]) * inv_sds[orig_j]);
                }
            }
            (Matrix::from_vec(n_orig, p, data)?, n_orig)
        }
    } else {
        let chunk_rows = n_orig.div_ceil(n_threads);
        let inv_ref = &inv_sds;
        let blocks: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n_orig {
                    break;
                }
                let end = (start + chunk_rows).min(n_orig);
                let nr = end - start;
                handles.push(s.spawn(move || {
                    if p <= 64 {
                        streaming_tsqr_chunk_standardized(
                            src_slice, r_raw, start, nr, cols, means, inv_ref,
                        )
                    } else {
                        let mut loc_a = Vec::with_capacity(nr * p);
                        for r in start..end {
                            let row = &src_slice[r * r_raw..(r + 1) * r_raw];
                            for &orig_j in cols {
                                loc_a.push((row[orig_j] - means[orig_j]) * inv_ref[orig_j]);
                            }
                        }
                        let mut v = vec![0.0_f64; nr];
                        let mut dots = vec![0.0_f64; p];
                        householder_qr_reduce_a_only(&mut loc_a, nr, p, &mut v, &mut dots);
                        let kept_rows = nr.min(p);
                        loc_a.truncate(kept_rows * p);
                        loc_a
                    }
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(r) = h.join() {
                    out.push(r);
                }
            }
            out
        });
        let mut stacked = Vec::with_capacity(n_threads * p * p);
        for blk in blocks {
            stacked.extend_from_slice(&blk);
        }
        let m_stack = stacked.len() / p;
        (Matrix::from_vec(m_stack, p, stacked)?, m_stack)
    };
    pivoted_qr_select_columns(a, n, p, tol)
}

/// Column-pivoted Householder QR rank selection directly on standardized rows indexed by
/// `row_indices` (zero intermediate `N_arm x p` allocation for entropy balancing).
pub(crate) fn independent_columns_qr_indexed_standardized(
    src: &Matrix,
    row_indices: &[usize],
    means: &[f64],
    sds: &[f64],
    cols: &[usize],
    tol: f64,
) -> Result<Vec<usize>> {
    let n_orig = row_indices.len();
    let r_raw = src.ncols();
    let p = cols.len();
    if n_orig == 0 || p == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::independent_columns_qr_indexed_standardized".to_string(),
        });
    }
    let inv_sds: Vec<f64> = sds
        .iter()
        .map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 })
        .collect();
    let src_slice = src.as_slice();
    let reduce_idx_chunk = |sub_idx: &[usize]| -> Vec<f64> {
        let nr = sub_idx.len();
        if p <= 64 {
            let block_rows = if p <= 24 { 128 } else { 64 };
            let mut r_mat = vec![0.0_f64; p * p];
            let mut block_a = vec![0.0_f64; block_rows * p];
            let mut v_tail = vec![0.0_f64; block_rows];
            let mut dots = vec![0.0_f64; p];
            let mut pos = 0usize;
            while pos < nr {
                let b = (nr - pos).min(block_rows);
                for local_i in 0..b {
                    let ri = sub_idx[pos + local_i];
                    let src_row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                    let dst = &mut block_a[local_i * p..(local_i + 1) * p];
                    for (l, &orig_j) in cols.iter().enumerate() {
                        dst[l] = (src_row[orig_j] - means[orig_j]) * inv_sds[orig_j];
                    }
                }
                for j in 0..p {
                    let x0 = r_mat[j * p + j];
                    let mut max_abs = x0.abs();
                    for i in 0..b {
                        let av = block_a[i * p + j].abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                    if max_abs == 0.0 {
                        continue;
                    }
                    let inv_max = 1.0 / max_abs;
                    let s0 = x0 * inv_max;
                    let mut sum_sq = s0 * s0;
                    for i in 0..b {
                        let vi = block_a[i * p + j];
                        v_tail[i] = vi;
                        let si = vi * inv_max;
                        sum_sq += si * si;
                    }
                    let norm = max_abs * sum_sq.sqrt();
                    let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
                    let r_jj = -sign * norm;
                    let v0 = x0 - r_jj;
                    let v_sq = v0 * v0 + dot_unrolled4(&v_tail[..b], &v_tail[..b]);
                    if v_sq == 0.0 {
                        continue;
                    }
                    let beta = 2.0 / v_sq;
                    r_mat[j * p + j] = r_jj;
                    let rem = p - (j + 1);
                    if rem > 0 {
                        let r_row = &r_mat[j * p + (j + 1)..(j + 1) * p];
                        for (d_slot, &rv) in dots[..rem].iter_mut().zip(r_row.iter()) {
                            *d_slot = v0 * rv;
                        }
                        for (i, &vi) in v_tail.iter().enumerate().take(b) {
                            if vi != 0.0 {
                                axpy_unrolled4(
                                    &mut dots[..rem],
                                    vi,
                                    &block_a[i * p + (j + 1)..(i + 1) * p],
                                );
                            }
                        }
                        for d_slot in dots.iter_mut().take(rem) {
                            *d_slot *= beta;
                        }
                        axpy_unrolled4(&mut r_mat[j * p + (j + 1)..(j + 1) * p], -v0, &dots[..rem]);
                        for (i, &vi) in v_tail.iter().enumerate().take(b) {
                            if vi != 0.0 {
                                axpy_unrolled4(
                                    &mut block_a[i * p + (j + 1)..(i + 1) * p],
                                    -vi,
                                    &dots[..rem],
                                );
                            }
                        }
                    }
                }
                pos += b;
            }
            r_mat
        } else {
            let mut loc_a = Vec::with_capacity(nr * p);
            for &ri in sub_idx {
                let src_row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                for &orig_j in cols {
                    loc_a.push((src_row[orig_j] - means[orig_j]) * inv_sds[orig_j]);
                }
            }
            let mut v = vec![0.0_f64; nr];
            let mut dots = vec![0.0_f64; p];
            householder_qr_reduce_a_only(&mut loc_a, nr, p, &mut v, &mut dots);
            let kept_rows = nr.min(p);
            loc_a.truncate(kept_rows * p);
            loc_a
        }
    };

    let n_threads = if n_orig >= 2048 && n_orig >= p.saturating_mul(4) {
        worker_count(n_orig, 1024.max(p * 2))
    } else {
        1
    };
    let (a, n) = if n_threads == 1 {
        let blk = reduce_idx_chunk(row_indices);
        let m = blk.len() / p;
        (Matrix::from_vec(m, p, blk)?, m)
    } else {
        let chunk_rows = n_orig.div_ceil(n_threads);
        let f_ref = &reduce_idx_chunk;
        let blocks: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n_orig {
                    break;
                }
                let end = (start + chunk_rows).min(n_orig);
                let sub = &row_indices[start..end];
                handles.push(s.spawn(move || f_ref(sub)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(r) = h.join() {
                    out.push(r);
                }
            }
            out
        });
        let mut stacked = Vec::with_capacity(n_threads * p * p);
        for blk in blocks {
            stacked.extend_from_slice(&blk);
        }
        let m_stack = stacked.len() / p;
        (Matrix::from_vec(m_stack, p, stacked)?, m_stack)
    };
    pivoted_qr_select_columns(a, n, p, tol)
}

/// Shared column-pivoted Householder QR rank selection kernel.
///
/// Fast path: when column-pivoted QR reports full column rank, returns `(0..p)` directly.
/// When collinear columns exist (e.g., binary squares `x_j^2 == x_j` in M2/M3 entropy
/// balancing), runs deterministic left-to-right Modified Gram-Schmidt with reorthogonalization
/// on the already-reduced factor `a` so lower-order moments always precede duplicate
/// higher-order powers regardless of ULP rounding.
fn pivoted_qr_select_columns(a_orig: Matrix, n: usize, p: usize, tol: f64) -> Result<Vec<usize>> {
    let mut a = a_orig.clone();
    let mut perm: Vec<usize> = (0..p).collect();
    let max_rank = n.min(p);
    let mut rank = 0usize;
    let mut r00_abs = 0.0_f64;
    let mut v = vec![0.0_f64; n];
    let mut dots = vec![0.0_f64; p];
    let mut col_max = vec![0.0_f64; p];
    let mut col_ssq = vec![0.0_f64; p];

    for j in 0..max_rank {
        // Compute exact Euclidean norms of remaining columns c in j..p via two row-major sweeps.
        let rem_cols = p - j;
        col_max[..rem_cols].fill(0.0);
        for i in j..n {
            let row = &a.data[i * p + j..(i + 1) * p];
            for (m_slot, &val) in col_max[..rem_cols].iter_mut().zip(row.iter()) {
                let av = val.abs();
                if av > *m_slot {
                    *m_slot = av;
                }
            }
        }
        col_ssq[..rem_cols].fill(0.0);
        for i in j..n {
            let row = &a.data[i * p + j..(i + 1) * p];
            for ((ssq_slot, &m_val), &val) in col_ssq[..rem_cols]
                .iter_mut()
                .zip(col_max[..rem_cols].iter())
                .zip(row.iter())
            {
                if m_val > 0.0 {
                    let s = val / m_val;
                    *ssq_slot += s * s;
                }
            }
        }

        let mut best_c = j;
        let mut best_norm = -1.0_f64;
        for offset in 0..rem_cols {
            let c = j + offset;
            let norm = if col_max[offset] == 0.0 {
                0.0
            } else {
                col_max[offset] * col_ssq[offset].sqrt()
            };
            // Break exact ties in favor of smaller original column index.
            if norm > best_norm + 1e-15 * best_norm.max(1.0)
                || ((norm - best_norm).abs() <= 1e-15 * best_norm.max(1.0)
                    && perm[c] < perm[best_c])
            {
                best_norm = norm;
                best_c = c;
            }
        }

        if j == 0 {
            if best_norm <= 0.0 {
                return Ok(Vec::new());
            }
            r00_abs = best_norm;
        }
        if best_norm <= tol * r00_abs {
            break;
        }

        if best_c != j {
            perm.swap(j, best_c);
            for i in 0..n {
                a.data.swap(i * p + j, i * p + best_c);
            }
        }

        let x0 = a.data[j * p + j];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let r_jj = -sign * best_norm;

        v[j] = x0 - r_jj;
        for (i, vi) in v.iter_mut().enumerate().take(n).skip(j + 1) {
            *vi = a.data[i * p + j];
        }
        let v_sq = dot_unrolled4(&v[j..n], &v[j..n]);
        if v_sq > 0.0 {
            let beta = 2.0 / v_sq;
            a.data[j * p + j] = r_jj;
            for i in (j + 1)..n {
                a.data[i * p + j] = 0.0;
            }
            let rem = p - (j + 1);
            if rem > 0 {
                dots[..rem].fill(0.0);
                for (i, &vi) in v.iter().enumerate().take(n).skip(j) {
                    axpy_unrolled4(&mut dots[..rem], vi, &a.data[i * p + (j + 1)..(i + 1) * p]);
                }
                for d in dots.iter_mut().take(rem) {
                    *d *= beta;
                }
                for (i, &vi) in v.iter().enumerate().take(n).skip(j) {
                    axpy_unrolled4(&mut a.data[i * p + (j + 1)..(i + 1) * p], -vi, &dots[..rem]);
                }
            }
        }
        rank = j + 1;
    }

    if rank == p {
        return Ok((0..p).collect());
    }

    // Collinear case: deterministic left-to-right MGS with reorthogonalization on `a_orig`
    // (preserves exact Gram inner products from orthogonal TSQR pre-reduction).
    let mut max_col_norm = 0.0_f64;
    for j in 0..p {
        let mut ssq = 0.0_f64;
        for i in 0..n {
            let val = a_orig.data[i * p + j];
            ssq += val * val;
        }
        let cn = ssq.sqrt();
        if cn > max_col_norm {
            max_col_norm = cn;
        }
    }
    let thresh = tol * max_col_norm;
    let mut selected = Vec::with_capacity(rank);
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(rank);
    let mut col_vec = vec![0.0_f64; n];

    for j in 0..p {
        for (i, slot) in col_vec.iter_mut().enumerate().take(n) {
            *slot = a_orig.data[i * p + j];
        }
        for _ in 0..2 {
            for q in &q_cols {
                let proj = dot_unrolled4(q, &col_vec);
                axpy_unrolled4(&mut col_vec, -proj, q);
            }
        }
        let norm_v = dot_unrolled4(&col_vec, &col_vec).sqrt();
        if norm_v > thresh && selected.len() < rank {
            let inv_n = 1.0 / norm_v;
            let unit: Vec<f64> = col_vec.iter().map(|&x| x * inv_n).collect();
            q_cols.push(unit);
            selected.push(j);
            if selected.len() == rank {
                break;
            }
        }
    }
    Ok(selected)
}

/// Identify a full-column-rank subset of columns via column-pivoted Householder QR.
///
/// Returns the sorted indices of linearly independent columns whose pivoted diagonal
/// $|R_{jj}| > \text{tol} \cdot \max_m |R_{mm}|$.
/// For tall-skinny matrices ($N \ge 2048$), applies L1-resident orthogonal Tall-Skinny QR
/// (TSQR) pre-reduction via `std::thread::scope`, preserving exact column norms and rank structure.
pub fn independent_columns_qr(x: &Matrix, tol: f64) -> Result<Vec<usize>> {
    let n_orig = x.nrows();
    let p = x.ncols();
    if n_orig == 0 || p == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::independent_columns_qr".to_string(),
        });
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "tol".to_string(),
            detail: format!("must be finite and non-negative, got {tol}"),
        });
    }

    let n_threads = if n_orig >= 2048 && n_orig >= p.saturating_mul(4) {
        worker_count(n_orig, 1024.max(p * 2))
    } else {
        1
    };

    let (a, n) = if n_threads == 1 {
        if p <= 64 && n_orig >= p.saturating_mul(4).max(256) {
            let (r_mat, _) = streaming_tsqr_chunk(x.as_slice(), None, None, 0, n_orig, p)?;
            (Matrix::from_vec(p, p, r_mat)?, p)
        } else {
            for (idx, &v) in x.as_slice().iter().enumerate() {
                if !v.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "linalg::independent_columns_qr".to_string(),
                        index: Some(idx),
                    });
                }
            }
            (x.clone(), n_orig)
        }
    } else {
        let chunk_rows = n_orig.div_ceil(n_threads);
        let x_slice = x.as_slice();
        let blocks: Vec<Result<Vec<f64>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n_orig {
                    break;
                }
                let end = (start + chunk_rows).min(n_orig);
                let nr = end - start;
                let sub_x = &x_slice[start * p..end * p];
                handles.push(s.spawn(move || -> Result<Vec<f64>> {
                    if p <= 64 {
                        let (r_mat, _) = streaming_tsqr_chunk(sub_x, None, None, start, nr, p)?;
                        Ok(r_mat)
                    } else {
                        for (local_idx, &v) in sub_x.iter().enumerate() {
                            if !v.is_finite() {
                                return Err(IpwError::NonFiniteValue {
                                    context: "linalg::independent_columns_qr".to_string(),
                                    index: Some(start * p + local_idx),
                                });
                            }
                        }
                        let mut loc_a = sub_x.to_vec();
                        let mut v = vec![0.0_f64; nr];
                        let mut dots = vec![0.0_f64; p];
                        householder_qr_reduce_a_only(&mut loc_a, nr, p, &mut v, &mut dots);
                        let kept_rows = nr.min(p);
                        Ok(loc_a[..kept_rows * p].to_vec())
                    }
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in independent_columns_qr".to_string(),
                    })),
                }
            }
            out
        });
        let mut stacked = Vec::with_capacity(n_threads * p * p);
        for res in blocks {
            stacked.extend_from_slice(&res?);
        }
        let m_stack = stacked.len() / p;
        (Matrix::from_vec(m_stack, p, stacked)?, m_stack)
    };

    pivoted_qr_select_columns(a, n, p, tol)
}

/// Compute the $p \times p$ sample covariance matrix $S_X = \frac{1}{N-1}\sum_i (x_i - \bar{x})(x_i - \bar{x})^\top$.
pub fn sample_covariance(x: &Matrix) -> Result<Matrix> {
    let n = x.nrows();
    let p = x.ncols();
    if n < 2 || p == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::sample_covariance requires at least 2 rows and 1 column".to_string(),
        });
    }
    for (idx, &v) in x.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "linalg::sample_covariance".to_string(),
                index: Some(idx),
            });
        }
    }

    // Row-major compensated column means.
    let mut mean_accs = vec![NeumaierAccumulator::new(); p];
    let inv_n = 1.0 / (n as f64);
    for r in 0..n {
        let row = &x.data[r * p..(r + 1) * p];
        for (acc, &v) in mean_accs.iter_mut().zip(row.iter()) {
            acc.add(v);
        }
    }
    let means: Vec<f64> = mean_accs.into_iter().map(|a| a.finish() * inv_n).collect();

    // Parallel upper-triangular centered scatter accumulation using a 4-row register-tiled square buffer.
    let tri_len = p * (p + 1) / 2;
    let sq_len = p * p;
    let cov_chunk_into = |sub_x: &[f64], diff: &mut [f64], sq: &mut [f64], tri: &mut [f64]| {
        sq.fill(0.0);
        let nr = sub_x.len() / p;
        for r in 0..nr {
            let row = &sub_x[r * p..(r + 1) * p];
            for c in 0..p {
                diff[c] = row[c] - means[c];
            }
            gram_accumulate_row_tile(&diff[..p], 1.0, p, sq, 0, p, p);
        }
        let mut idx = 0usize;
        for i in 0..p {
            let len = p - i;
            tri[idx..idx + len].copy_from_slice(&sq[i * p + i..(i + 1) * p]);
            idx += len;
        }
    };

    let n_threads = worker_count(n, 2048);
    let mut total_tri = vec![0.0_f64; tri_len];
    if n_threads == 1 {
        let mut diff = vec![0.0_f64; p];
        let mut sq = vec![0.0_f64; sq_len];
        cov_chunk_into(&x.data, &mut diff, &mut sq, &mut total_tri);
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let mut thread_tri = vec![0.0_f64; active_threads * tri_len];
        let mut thread_sq = vec![0.0_f64; active_threads * sq_len];
        let mut thread_diff = vec![0.0_f64; active_threads * p];
        let x_slice = &x.data;
        let f_ref = &cov_chunk_into;
        thread::scope(|s| {
            let mut rest_tri = thread_tri.as_mut_slice();
            let mut rest_sq = thread_sq.as_mut_slice();
            let mut rest_diff = thread_diff.as_mut_slice();
            for t in 0..active_threads {
                let start = t * chunk_rows;
                let end = (start + chunk_rows).min(n);
                let (t_slot, tail_t) = rest_tri.split_at_mut(tri_len);
                let (sq_slot, tail_sq) = rest_sq.split_at_mut(sq_len);
                let (d_slot, tail_d) = rest_diff.split_at_mut(p);
                rest_tri = tail_t;
                rest_sq = tail_sq;
                rest_diff = tail_d;
                let sub = &x_slice[start * p..end * p];
                s.spawn(move || f_ref(sub, d_slot, sq_slot, t_slot));
            }
        });
        for t in 0..active_threads {
            axpy_unrolled4(
                &mut total_tri,
                1.0,
                &thread_tri[t * tri_len..(t + 1) * tri_len],
            );
        }
    }

    let mut cov = Matrix::zeros(p, p);
    let scale = 1.0 / ((n - 1) as f64);
    let mut idx = 0usize;
    for i in 0..p {
        for j in i..p {
            let val = total_tri[idx] * scale;
            idx += 1;
            cov.data[i * p + j] = val;
            cov.data[j * p + i] = val;
        }
    }
    Ok(cov)
}

/// Symmetric Jacobi eigensolver returning `(eigenvalues, eigenvectors)` sorted ascending.
///
/// Each column `j` of `eigenvectors` is the unit eigenvector for `eigenvalues[j]`.
pub fn symmetric_jacobi_eigen(a: &Matrix, max_sweeps: usize) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if n == 0 || n != a.ncols() {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: a.ncols(),
            context: "linalg::symmetric_jacobi_eigen".to_string(),
        });
    }
    let mut d = Matrix::zeros(n, n);
    let mut mat_scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let v = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            if !v.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "linalg::symmetric_jacobi_eigen".to_string(),
                    index: Some(i * n + j),
                });
            }
            if v.abs() > mat_scale {
                mat_scale = v.abs();
            }
            d.data[i * n + j] = v;
        }
    }
    let mut v = Matrix::identity(n);
    let sweeps = max_sweeps.max(50);
    let off_tol = 1e-14 * mat_scale.max(f64::MIN_POSITIVE);
    let mut converged = false;
    let mut final_max_off = 0.0_f64;

    for _ in 0..sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let off = d.data[p * n + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        final_max_off = max_off;
        if max_off <= off_tol {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d.data[p * n + q];
                if apq.abs()
                    <= 1e-15
                        * (d.data[p * n + p].abs() + d.data[q * n + q].abs()).max(f64::MIN_POSITIVE)
                {
                    continue;
                }
                let app = d.data[p * n + p];
                let aqq = d.data[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;

                d.data[p * n + p] = app - h;
                d.data[q * n + q] = aqq + h;
                d.data[p * n + q] = 0.0;
                d.data[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d.data[r * n + p];
                        let arq = d.data[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        d.data[r * n + p] = nrp;
                        d.data[p * n + r] = nrp;
                        d.data[r * n + q] = nrq;
                        d.data[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v.data[r * n + p];
                    let vrq = v.data[r * n + q];
                    v.data[r * n + p] = c * vrp - s * vrq;
                    v.data[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    if !converged {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let off = d.data[p * n + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        if max_off > off_tol * 1e2 {
            return Err(IpwError::ConvergenceFailed {
                algorithm: "symmetric_jacobi_eigen".to_string(),
                iterations: sweeps,
                residual: max_off.max(final_max_off),
            });
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d.data[i * n + i], i)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = Matrix::zeros(n, n);
    for (new_c, &(val, old_c)) in pairs.iter().enumerate() {
        evals.push(val);
        for r in 0..n {
            evecs.data[r * n + new_c] = v.data[r * n + old_c];
        }
    }
    Ok((evals, evecs))
}

/// Compressed Sparse Row (CSR) matrix in IEEE-754 `f64` for sparse design / fixed-effect operators.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_ind: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Construct and validate a CSR matrix from `(nrows, ncols, row_ptr, col_ind, values)`.
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: Vec<usize>,
        col_ind: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        if row_ptr.len() != nrows + 1 {
            return Err(IpwError::DimensionMismatch {
                expected: nrows + 1,
                actual: row_ptr.len(),
                context: "CsrMatrix::new row_ptr".to_string(),
            });
        }
        if col_ind.len() != values.len() {
            return Err(IpwError::DimensionMismatch {
                expected: values.len(),
                actual: col_ind.len(),
                context: "CsrMatrix::new col_ind".to_string(),
            });
        }
        if row_ptr[0] != 0 || row_ptr[nrows] != values.len() {
            return Err(IpwError::InvalidParameter {
                name: "row_ptr".to_string(),
                detail: "CSR row_ptr must start at 0 and end at nnz".to_string(),
            });
        }
        for r in 0..nrows {
            if row_ptr[r] > row_ptr[r + 1] {
                return Err(IpwError::InvalidParameter {
                    name: "row_ptr".to_string(),
                    detail: format!("non-monotonic row_ptr at row {r}"),
                });
            }
        }
        for (idx, &c) in col_ind.iter().enumerate() {
            if c >= ncols {
                return Err(IpwError::DimensionMismatch {
                    expected: ncols,
                    actual: c,
                    context: format!("CsrMatrix::new col_ind[{idx}] out of bounds"),
                });
            }
        }
        for (idx, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "CsrMatrix::new values".to_string(),
                    index: Some(idx),
                });
            }
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_ind,
            values,
        })
    }

    /// Convert a dense [`Matrix`] into CSR format, dropping entries with `|A_{ij}| <= drop_tol`.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> Result<Self> {
        let nr = dense.nrows();
        let nc = dense.ncols();
        let mut row_ptr = Vec::with_capacity(nr + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for r in 0..nr {
            let row = dense.row(r)?;
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "CsrMatrix::from_dense".to_string(),
                        index: Some(r * nc + c),
                    });
                }
                if v.abs() > drop_tol {
                    col_ind.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self::new(nr, nc, row_ptr, col_ind, values)
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored nonzeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ using compensated Neumaier row accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: x.len(),
                context: "CsrMatrix::matvec".to_string(),
            });
        }
        let mut y = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let prod = self.values[idx] * x[self.col_ind[idx]];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            y.push(sum + comp);
        }
        Ok(y)
    }

    /// Sparse transpose matrix-vector product $y = A^\top x$.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.nrows,
                actual: x.len(),
                context: "CsrMatrix::transpose_matvec".to_string(),
            });
        }
        let mut y = vec![0.0_f64; self.ncols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                y[self.col_ind[idx]] += self.values[idx] * xr;
            }
        }
        Ok(y)
    }
}

/// Result of an unconstrained smooth minimization via BFGS.
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Minimizer $x^*$.
    pub x: Vec<f64>,
    /// Minimum objective value $f(x^*)$.
    pub objective: f64,
    /// Infinity-norm of the gradient at termination $\|g(x^*)\|_\infty$.
    pub grad_inf_norm: f64,
    /// Number of quasi-Newton iterations executed.
    pub iterations: usize,
}

/// Unconstrained smooth BFGS quasi-Newton minimizer with Armijo backtracking line search
/// and curvature-guarded inverse-Hessian updates.
pub fn bfgs_minimize<F>(
    x0: &[f64],
    mut eval_fg: F,
    grad_tol: f64,
    max_iter: usize,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let k = x0.len();
    if k == 0 {
        return Err(IpwError::EmptyInput {
            context: "linalg::bfgs_minimize".to_string(),
        });
    }
    if !grad_tol.is_finite() || grad_tol <= 0.0 || max_iter == 0 {
        return Err(IpwError::InvalidParameter {
            name: "bfgs_minimize".to_string(),
            detail: "requires grad_tol > 0 and max_iter >= 1".to_string(),
        });
    }

    let mut x = x0.to_vec();
    let (mut f_val, mut g) = eval_fg(&x)?;
    if g.len() != k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: g.len(),
            context: "linalg::bfgs_minimize gradient".to_string(),
        });
    }
    let inf_norm = |v: &[f64]| -> f64 { v.iter().fold(0.0_f64, |m, &val| m.max(val.abs())) };

    let mut g_inf = inf_norm(&g);
    if g_inf <= grad_tol {
        return Ok(BfgsResult {
            x,
            objective: f_val,
            grad_inf_norm: g_inf,
            iterations: 0,
        });
    }

    let mut h_inv = Matrix::identity(k);
    let mut hg = vec![0.0_f64; k];
    let mut p = vec![0.0_f64; k];
    let mut x_next = vec![0.0_f64; k];
    let mut s = vec![0.0_f64; k];
    let mut y = vec![0.0_f64; k];
    let mut hy = vec![0.0_f64; k];

    for iter in 1..=max_iter {
        // p = -H_inv * g (workspace-reused, zero allocations inside BFGS iteration)
        h_inv.matvec_into(&g, &mut hg)?;
        for (pi, &hgi) in p.iter_mut().zip(hg.iter()) {
            *pi = -hgi;
        }
        let mut dir_deriv = dot_unrolled4(&g, &p);
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            h_inv.as_mut_slice().fill(0.0);
            for d_i in 0..k {
                h_inv.data[d_i * k + d_i] = 1.0;
                p[d_i] = -g[d_i];
            }
            dir_deriv = -dot_unrolled4(&g, &g);
        }

        let mut alpha = 1.0_f64;
        let c1 = 1e-4_f64;
        let mut next_fg: Option<(f64, Vec<f64>)> = None;
        for _ in 0..45 {
            for ((dst, &xi), &pi) in x_next.iter_mut().zip(x.iter()).zip(p.iter()) {
                *dst = xi + alpha * pi;
            }
            if let Ok((f_cand, g_cand)) = eval_fg(&x_next) {
                if f_cand.is_finite() && f_cand <= f_val + c1 * alpha * dir_deriv {
                    next_fg = Some((f_cand, g_cand));
                    break;
                }
            }
            alpha *= 0.5;
        }

        let (f_new, g_new) = match next_fg {
            Some(pair) => pair,
            None => {
                if g_inf <= grad_tol * 100.0 {
                    return Ok(BfgsResult {
                        x,
                        objective: f_val,
                        grad_inf_norm: g_inf,
                        iterations: iter,
                    });
                }
                return Err(IpwError::ConvergenceFailed {
                    algorithm: "bfgs_minimize".to_string(),
                    iterations: iter,
                    residual: g_inf,
                });
            }
        };

        for ((si, &xn), &xo) in s.iter_mut().zip(x_next.iter()).zip(x.iter()) {
            *si = xn - xo;
        }
        for ((yi, &gn), &go) in y.iter_mut().zip(g_new.iter()).zip(g.iter()) {
            *yi = gn - go;
        }
        let sy = dot_unrolled4(&s, &y);
        let s_norm = dot_unrolled4(&s, &s).sqrt();
        let y_norm = dot_unrolled4(&y, &y).sqrt();

        x.copy_from_slice(&x_next);
        f_val = f_new;
        g = g_new;
        g_inf = inf_norm(&g);
        if g_inf <= grad_tol {
            return Ok(BfgsResult {
                x,
                objective: f_val,
                grad_inf_norm: g_inf,
                iterations: iter,
            });
        }

        // Standard BFGS inverse-Hessian update: H_{k+1} = (I - rho s y^T) H_k (I - rho y s^T) + rho s s^T.
        if sy > 1e-14 * s_norm * y_norm && sy.is_finite() {
            let rho = 1.0 / sy;
            h_inv.matvec_into(&y, &mut hy)?;
            let yhy = dot_unrolled4(&y, &hy);
            let scale_ss = rho * (1.0 + rho * yhy);
            for i in 0..k {
                let row = &mut h_inv.data[i * k..(i + 1) * k];
                let si = s[i];
                let hyi = hy[i];
                for j in 0..k {
                    row[j] += scale_ss * si * s[j] - rho * (si * hy[j] + hyi * s[j]);
                }
            }
        }
    }

    Err(IpwError::ConvergenceFailed {
        algorithm: "bfgs_minimize".to_string(),
        iterations: max_iter,
        residual: g_inf,
    })
}
