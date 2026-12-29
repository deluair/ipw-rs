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
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        for r in 0..self.nrows {
            let row_off = r * self.ncols;
            for c in 0..self.ncols {
                out.data[c * self.nrows + r] = self.data[row_off + c];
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
            thread::scope(|s| {
                let mut rest_out = out;
                let mut start = 0usize;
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

    /// Matrix-matrix product $C = A B$.
    pub fn matmul(&self, rhs: &Matrix) -> Result<Matrix> {
        if self.ncols != rhs.nrows {
            return Err(IpwError::DimensionMismatch {
                expected: self.ncols,
                actual: rhs.nrows,
                context: "Matrix::matmul".to_string(),
            });
        }
        let mut out = Matrix::zeros(self.nrows, rhs.ncols);
        for i in 0..self.nrows {
            let a_row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            let c_row = &mut out.data[i * rhs.ncols..(i + 1) * rhs.ncols];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * rhs.ncols..(k + 1) * rhs.ncols];
                axpy_unrolled4(c_row, aik, b_row);
            }
        }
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

/// Welford's one-pass sample mean and unbiased variance ($1/(n-1)$).
pub fn welford_mean_var(values: &[f64]) -> Result<(f64, f64)> {
    let n = values.len();
    if n < 2 {
        return Err(IpwError::EmptyInput {
            context: "linalg::welford_mean_var requires at least 2 observations".to_string(),
        });
    }
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "linalg::welford_mean_var".to_string(),
                index: Some(idx),
            });
        }
        let k = (idx + 1) as f64;
        let delta = x - mean;
        mean += delta / k;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    Ok((mean, m2 / (n - 1) as f64))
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

/// Accumulate upper-triangle Gram matrix over a contiguous slice of rows into `acc`.
pub(crate) fn gram_chunk_into(data: &[f64], weights: &[f64], k: usize, acc: &mut [f64]) {
    acc.fill(0.0);
    let nrows = weights.len();
    for (r, &w) in weights.iter().enumerate().take(nrows) {
        if w == 0.0 {
            continue;
        }
        let row = &data[r * k..(r + 1) * k];
        let mut idx = 0usize;
        for i in 0..k {
            let len = k - i;
            let wxi = w * row[i];
            if wxi != 0.0 {
                axpy_unrolled4(&mut acc[idx..idx + len], wxi, &row[i..k]);
            }
            idx += len;
        }
    }
}

/// Compute symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X \in \mathbb{R}^{k \times k}$
/// writing into pre-allocated `tri_scratch` (length $k(k+1)/2$), optional flat per-thread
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

    let n_threads = worker_count(n, 2048);
    if n_threads == 1 {
        gram_chunk_into(x.as_slice(), weights, k, tri_scratch);
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let needed = active_threads * tri_len;
        if thread_tri_scratch.len() < needed {
            thread_tri_scratch.resize(needed, 0.0);
        }
        let x_slice = x.as_slice();
        thread::scope(|s| {
            let mut rest = &mut thread_tri_scratch[..needed];
            for t in 0..active_threads {
                let start = t * chunk_rows;
                let end = (start + chunk_rows).min(n);
                let (slot, tail) = rest.split_at_mut(tri_len);
                rest = tail;
                let sub_x = &x_slice[start * k..end * k];
                let sub_w = &weights[start..end];
                s.spawn(move || gram_chunk_into(sub_x, sub_w, k, slot));
            }
        });
        tri_scratch.fill(0.0);
        for t in 0..active_threads {
            axpy_unrolled4(
                tri_scratch,
                1.0,
                &thread_tri_scratch[t * tri_len..(t + 1) * tri_len],
            );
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

/// Compute the lower-triangular Cholesky factor $L$ such that $A = L L^\top$.
///
/// Returns [`IpwError::NotPositiveDefinite`] if any pivot is non-positive or non-finite.
pub fn cholesky_decompose(a: &Matrix) -> Result<Matrix> {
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

    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let dot_val = dot_unrolled4(&l.data[i * n..i * n + j], &l.data[j * n..j * n + j]);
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
                l.data[i * n + i] = diag.sqrt();
            } else {
                let sym = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                let piv = l.data[j * n + j];
                if piv <= 0.0 || !piv.is_finite() {
                    return Err(IpwError::NotPositiveDefinite {
                        context: format!("linalg::cholesky_decompose zero pivot at {j}"),
                    });
                }
                l.data[i * n + j] = (sym - dot_val) / piv;
            }
        }
    }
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

/// Solve $L L^\top x = b$ given the precomputed lower-triangular Cholesky factor $L$.
pub fn cholesky_solve_factor(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.nrows();
    let y = forward_substitute(l, b)?;
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = 0.0_f64;
        for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
            sum += l.data[j * n + i] * xj;
        }
        let diag = l.data[i * n + i];
        if diag.abs() <= 0.0 || !diag.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::cholesky_solve_factor zero diagonal at {i}"),
            });
        }
        x[i] = (y[i] - sum) / diag;
    }
    Ok(x)
}

/// Solve symmetric positive-definite system $A x = b$ via Cholesky factorization.
pub fn cholesky_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky_decompose(a)?;
    cholesky_solve_factor(&l, b)
}

/// Invert a symmetric positive-definite matrix $A$ via its Cholesky factor.
pub fn cholesky_inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    let l = cholesky_decompose(a)?;
    let mut inv = Matrix::zeros(n, n);
    let mut e = vec![0.0_f64; n];
    for j in 0..n {
        e[j] = 1.0;
        let col = cholesky_solve_factor(&l, &e)?;
        e[j] = 0.0;
        for (i, &ci) in col.iter().enumerate().take(n) {
            inv.data[i * n + j] = ci;
        }
    }
    // Enforce exact floating-point symmetry.
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (inv.data[i * n + j] + inv.data[j * n + i]);
            inv.data[i * n + j] = sym;
            inv.data[j * n + i] = sym;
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

/// Solve $A x = b$ using precomputed LU factors and row permutation.
fn lu_solve_factor(lu: &Matrix, perm: &[usize], b: &[f64]) -> Result<Vec<f64>> {
    let n = lu.nrows();
    if b.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: b.len(),
            context: "linalg::lu_solve_factor rhs".to_string(),
        });
    }
    // Forward substitution: L y = P b (L has unit diagonal).
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[perm[i]];
        let row_off = i * n;
        for (j, &yj) in y.iter().enumerate().take(i) {
            sum -= lu.data[row_off + j] * yj;
        }
        y[i] = sum;
    }
    // Backward substitution: U x = y.
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        let row_off = i * n;
        for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
            sum -= lu.data[row_off + j] * xj;
        }
        let diag = lu.data[row_off + i];
        if diag.abs() == 0.0 || !diag.is_finite() {
            return Err(IpwError::SingularMatrix {
                context: format!("linalg::lu_solve_factor zero pivot at {i}"),
            });
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solve a general square linear system $A x = b$ via LU factorization with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let (lu, perm) = lu_decompose_partial(a)?;
    lu_solve_factor(&lu, &perm, b)
}

/// Invert a general non-singular square matrix $A$ via LU factorization with partial pivoting.
pub fn lu_inverse(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    let (lu, perm) = lu_decompose_partial(a)?;
    let mut inv = Matrix::zeros(n, n);
    let mut e = vec![0.0_f64; n];
    for j in 0..n {
        e[j] = 1.0;
        let col = lu_solve_factor(&lu, &perm, &e)?;
        e[j] = 0.0;
        for (i, &ci) in col.iter().enumerate().take(n) {
            inv.data[i * n + j] = ci;
        }
    }
    Ok(inv)
}

/// Solve a symmetric positive-definite system $A x = b$ with zero artificial bias:
/// direct Cholesky $\to$ diagonally equilibrated Cholesky ($D^{-1/2} A D^{-1/2}$)
/// $\to$ LU with partial pivoting.
///
/// Use this for exact variance / influence-function linear systems where diagonal
/// damping would introduce bias.
pub(crate) fn solve_spd_exact(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if let Ok(sol) = cholesky_solve(a, b) {
        return Ok(sol);
    }
    let k = a.nrows();
    if k > 0 && k == a.ncols() && b.len() == k {
        let mut all_pos = true;
        let mut inv_sqrt = vec![0.0_f64; k];
        for (i, slot) in inv_sqrt.iter_mut().enumerate().take(k) {
            let d = a.data[i * k + i];
            if !d.is_finite() || d <= 0.0 {
                all_pos = false;
                break;
            }
            *slot = 1.0 / d.sqrt();
        }
        if all_pos {
            let mut a_eq = Matrix::zeros(k, k);
            let mut b_eq = vec![0.0_f64; k];
            for (i, &si) in inv_sqrt.iter().enumerate().take(k) {
                b_eq[i] = si * b[i];
                for (j, &sj) in inv_sqrt.iter().enumerate().take(k) {
                    a_eq.data[i * k + j] = si * a.data[i * k + j] * sj;
                }
            }
            if let Ok(sol_eq) = cholesky_solve(&a_eq, &b_eq) {
                let sol: Vec<f64> = sol_eq
                    .into_iter()
                    .zip(inv_sqrt.iter())
                    .map(|(v, &s)| v * s)
                    .collect();
                if sol.iter().all(|v| v.is_finite()) {
                    return Ok(sol);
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
    if let Ok(sol) = cholesky_solve(a, b) {
        return Ok(sol);
    }
    let k = a.nrows();
    if k > 0 && k == a.ncols() && b.len() == k {
        let mut all_pos = true;
        let mut inv_sqrt = vec![0.0_f64; k];
        for (i, slot) in inv_sqrt.iter_mut().enumerate().take(k) {
            let d = a.data[i * k + i];
            if !d.is_finite() || d <= 0.0 {
                all_pos = false;
                break;
            }
            *slot = 1.0 / d.sqrt();
        }
        if all_pos {
            let mut a_eq = Matrix::zeros(k, k);
            let mut b_eq = vec![0.0_f64; k];
            for (i, &si) in inv_sqrt.iter().enumerate().take(k) {
                b_eq[i] = si * b[i];
                for (j, &sj) in inv_sqrt.iter().enumerate().take(k) {
                    a_eq.data[i * k + j] = si * a.data[i * k + j] * sj;
                }
            }
            if let Ok(sol_eq) = cholesky_solve(&a_eq, &b_eq) {
                let sol: Vec<f64> = sol_eq
                    .into_iter()
                    .zip(inv_sqrt.iter())
                    .map(|(v, &s)| v * s)
                    .collect();
                if sol.iter().all(|v| v.is_finite()) {
                    return Ok(sol);
                }
            }
            for &mu_rel in &[1e-10, 1e-8, 1e-6] {
                let mut damped = a_eq.clone();
                for i in 0..k {
                    damped.data[i * k + i] += mu_rel;
                }
                if let Ok(sol_eq) = cholesky_solve(&damped, &b_eq) {
                    let sol: Vec<f64> = sol_eq
                        .into_iter()
                        .zip(inv_sqrt.iter())
                        .map(|(v, &s)| v * s)
                        .collect();
                    if sol.iter().all(|v| v.is_finite()) {
                        return Ok(sol);
                    }
                }
            }
        }
    }
    let tr_scale = (a.trace().unwrap_or(k as f64) / (k.max(1) as f64))
        .abs()
        .max(1.0);
    for &mu_rel in &[1e-10, 1e-8, 1e-6] {
        let mut damped = a.clone();
        let shift = mu_rel * tr_scale;
        for i in 0..k {
            damped.data[i * k + i] += shift;
        }
        if let Ok(sol) = cholesky_solve(&damped, b) {
            return Ok(sol);
        }
    }
    lu_solve(a, b)
}

/// In-place Householder QR reduction of `a` (`nrows x k`) and `rhs` (`nrows`) without
/// failing on zero columns (needed for multi-core Tall-Skinny QR chunks).
fn householder_qr_reduce_block(
    a: &mut [f64],
    rhs: &mut [f64],
    nrows: usize,
    k: usize,
    v: &mut [f64],
    dots: &mut [f64],
) {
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

/// Solve linear least squares $\min_\gamma \|X \gamma - y\|_2^2$ via Householder QR factorization.
///
/// Optionally accepts non-negative observation weights `weights` ($\sqrt{w_i}$-scaled rows).
/// Uses multi-core Tall-Skinny QR (TSQR) via `std::thread::scope` when $N \ge 4096$ for
/// exact orthogonal numerical stability with near-linear scaling across CPU cores.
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

    let n_threads = if n >= 4096 && n >= k.saturating_mul(4) {
        worker_count(n, 2048.max(k * 2))
    } else {
        1
    };

    let (r_mat, q_rhs) = if n_threads == 1 {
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
    } else {
        // Multi-core Tall-Skinny QR (TSQR): orthogonal QR on disjoint row chunks, then
        // stack the upper-triangular factors [R_0; ...; R_{T-1}] and reduce once more.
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
                    householder_qr_reduce_block(&mut loc_a, &mut loc_rhs, nr, k, &mut v, &mut dots);
                    let kept_rows = nr.min(k);
                    Ok((
                        loc_a[..kept_rows * k].to_vec(),
                        loc_rhs[..kept_rows].to_vec(),
                    ))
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

/// In-place Householder QR reduction of `a` (`nrows x k`) without RHS (for TSQR rank checks).
fn householder_qr_reduce_a_only(
    a: &mut [f64],
    nrows: usize,
    k: usize,
    v: &mut [f64],
    dots: &mut [f64],
) {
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

/// Identify a full-column-rank subset of columns via column-pivoted Householder QR.
///
/// Returns the sorted indices of linearly independent columns whose pivoted diagonal
/// $|R_{jj}| > \text{tol} \cdot \max_m |R_{mm}|$.
/// For tall-skinny matrices ($N \ge 4096$), applies orthogonal Tall-Skinny QR (TSQR)
/// pre-reduction via `std::thread::scope`, preserving exact column norms and rank structure.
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

    let n_threads = if n_orig >= 4096 && n_orig >= p.saturating_mul(4) {
        worker_count(n_orig, 2048.max(p * 2))
    } else {
        1
    };

    let (mut a, n) = if n_threads == 1 {
        for (idx, &v) in x.as_slice().iter().enumerate() {
            if !v.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "linalg::independent_columns_qr".to_string(),
                    index: Some(idx),
                });
            }
        }
        (x.clone(), n_orig)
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

    let mut selected: Vec<usize> = perm[..rank].to_vec();
    selected.sort_unstable();
    Ok(selected)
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

    // Parallel upper-triangular centered scatter accumulation using a single flat scratch buffer.
    let tri_len = p * (p + 1) / 2;
    let cov_chunk_into = |sub_x: &[f64], diff: &mut [f64], tri: &mut [f64]| {
        tri.fill(0.0);
        let nr = sub_x.len() / p;
        for r in 0..nr {
            let row = &sub_x[r * p..(r + 1) * p];
            for c in 0..p {
                diff[c] = row[c] - means[c];
            }
            let mut idx = 0usize;
            for i in 0..p {
                let len = p - i;
                axpy_unrolled4(&mut tri[idx..idx + len], diff[i], &diff[i..p]);
                idx += len;
            }
        }
    };

    let n_threads = worker_count(n, 2048);
    let mut total_tri = vec![0.0_f64; tri_len];
    if n_threads == 1 {
        let mut diff = vec![0.0_f64; p];
        cov_chunk_into(&x.data, &mut diff, &mut total_tri);
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let mut thread_tri = vec![0.0_f64; active_threads * tri_len];
        let mut thread_diff = vec![0.0_f64; active_threads * p];
        let x_slice = &x.data;
        let f_ref = &cov_chunk_into;
        thread::scope(|s| {
            let mut rest_tri = thread_tri.as_mut_slice();
            let mut rest_diff = thread_diff.as_mut_slice();
            for t in 0..active_threads {
                let start = t * chunk_rows;
                let end = (start + chunk_rows).min(n);
                let (t_slot, tail_t) = rest_tri.split_at_mut(tri_len);
                let (d_slot, tail_d) = rest_diff.split_at_mut(p);
                rest_tri = tail_t;
                rest_diff = tail_d;
                let sub = &x_slice[start * p..end * p];
                s.spawn(move || f_ref(sub, d_slot, t_slot));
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
