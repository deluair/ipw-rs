//! Hainmueller (2012, *Political Analysis*) Entropy Balancing via exact unconstrained
//! dual Newton-Raphson optimization, with automatic collinearity pruning, column
//! standardization, log-sum-exp stabilization, convex-hull infeasibility detection,
//! and Zhao & Percival (2017) doubly robust M-estimation variance.

use std::sync::{Condvar, Mutex};
use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, dot, dot_unrolled4, gram_chunk_with_sq_into,
    independent_columns_qr_indexed_standardized, independent_columns_qr_standardized, neumaier_sum,
    qr_ols_indexed, solve_spd_robust, solve_spd_robust_into, weighted_cov_chunk_with_sq_into,
    weighted_gram, worker_count, Matrix, NeumaierAccumulator, SpdSolveScratch,
};
use crate::stats::{kish_ess, InferenceSummary};

/// Moment expansion order for entropy balancing constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MomentOrder {
    /// Balance first moments (means) `E[X_j]`.
    First,
    /// Balance first and second moments ($X_j, X_j^2$; collinear binary squares pruned automatically).
    Second,
    /// Balance first, second, and third moments ($X_j, X_j^2, X_j^3$; collinear columns pruned).
    Third,
}

/// Configuration for the Hainmueller (2012) Entropy Balancing dual solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntropyBalanceConfig {
    /// Target causal estimand (`Att` canonical Hainmueller 2012; `Ate` balances both arms to full sample; `Atc` balances treated to controls).
    pub estimand: Estimand,
    /// Moment expansion order (default `MomentOrder::First`).
    pub moment_order: MomentOrder,
    /// Infinity-norm tolerance on standardized moment balance $\|g(\tilde{Z})\|_\infty$ (default `1e-12`).
    pub tolerance: f64,
    /// Maximum Newton-Raphson iterations (default `200`).
    pub max_iter: usize,
    /// Relative pivoted-QR tolerance for pruning collinear constraint columns (default `1e-11`).
    pub collinearity_tol: f64,
    /// Nominal significance level $\alpha$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for EntropyBalanceConfig {
    fn default() -> Self {
        Self {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            tolerance: 1e-12,
            max_iter: 200,
            collinearity_tol: 1e-11,
            alpha: 0.05,
        }
    }
}

/// Output of a single unconstrained dual Newton-Raphson entropy balancing solve.
#[derive(Debug, Clone)]
pub struct DualSolveResult {
    /// Optimal normalized weights $w^* \in \mathbb{R}_{>0}^{n_s}$ summing to 1.
    pub weights: Vec<f64>,
    /// Unscaled dual Lagrange multipliers $Z^* \in \mathbb{R}^r$ for retained constraints.
    pub dual_multipliers: Vec<f64>,
    /// Optimal Kullback-Leibler divergence $D_{\text{KL}}(w^* \| q) = \sum_i w_i^* \ln(w_i^* / q_i)$.
    pub kl_divergence: f64,
    /// Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Final infinity-norm standardized moment imbalance $\max_j |\sum_i w_i^* c_{ij} - m_j| / s_j$.
    pub max_standardized_imbalance: f64,
    /// Final infinity-norm unscaled moment imbalance $\max_j |\sum_i w_i^* c_{ij} - m_j|$.
    pub max_raw_imbalance: f64,
    /// Number of linearly independent constraints retained after QR pruning.
    pub retained_constraints: usize,
    /// Number of redundant/collinear constraints dropped prior to solving.
    pub dropped_collinear_constraints: usize,
    /// Kish (1965) effective sample size $1 / \sum_i (w_i^*)^2$.
    pub ess: f64,
}

/// Complete Entropy Balancing treatment effect and weight diagnostics.
#[derive(Debug, Clone)]
pub struct EntropyBalanceEstimate {
    /// Target causal estimand (`Att`, `Ate`, or `Atc`).
    pub estimand: Estimand,
    /// Weighted treated outcome mean $\hat{\mu}_1 = \sum_{i \in \mathcal{T}} w_{1,i}^* Y_i$.
    pub mu1: f64,
    /// Weighted control outcome mean $\hat{\mu}_0 = \sum_{i \in \mathcal{C}} w_{0,i}^* Y_i$.
    pub mu0: f64,
    /// Primary inference summary via Zhao & Percival (2017) doubly robust M-estimation SE.
    pub inference_m_est: InferenceSummary,
    /// Fixed-weight inference summary treating entropy weights as fixed.
    pub inference_fixed: InferenceSummary,
    /// Exact M-estimation standard error accounting for dual multiplier estimation.
    pub se_m_est: f64,
    /// Fixed-weight standard error.
    pub se_fixed_weights: f64,
    /// Unit-level M-estimation influence function $\phi_{\text{EB}, i}$, length $N$.
    pub influence_function: Vec<f64>,
    /// Full-length ($N$) treated-arm weights (sum to 1 across treated; 0 on controls).
    pub w_treated: Vec<f64>,
    /// Full-length ($N$) control-arm weights (sum to 1 across controls; 0 on treated).
    pub w_control: Vec<f64>,
    /// Kish effective sample size among treated units.
    pub ess_treated: f64,
    /// Kish effective sample size among control units.
    pub ess_control: f64,
    /// Dual solve diagnostics for reweighted treated arm (`Some` for ATE and ATC).
    pub treated_dual: Option<DualSolveResult>,
    /// Dual solve diagnostics for reweighted control arm (`Some` for ATT and ATE).
    pub control_dual: Option<DualSolveResult>,
}

fn validate_ebal_config(config: &EntropyBalanceConfig) -> Result<()> {
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "tolerance".to_string(),
            detail: format!("must be finite and > 0, got {}", config.tolerance),
        });
    }
    if config.max_iter == 0 {
        return Err(IpwError::InvalidParameter {
            name: "max_iter".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if !config.collinearity_tol.is_finite() || config.collinearity_tol < 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "collinearity_tol".to_string(),
            detail: format!("must be finite and >= 0, got {}", config.collinearity_tol),
        });
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {}", config.alpha),
        });
    }
    Ok(())
}

/// Worker chunk summary produced by online log-sum-exp pass.
#[derive(Clone, Copy)]
struct EbalChunkStats {
    max_u: f64,
    sum_exp: f64,
    had_nan: bool,
}

#[derive(Clone, Copy)]
enum EbalCmd {
    Idle,
    EvalObjAndCbar,
    EvalHessian { centered: bool },
    NormalizeWeights,
    Done,
}

struct EbalPoolShared {
    generation: usize,
    done_count: usize,
    cmd: EbalCmd,
    z: Vec<f64>,
    c_bar: Vec<f64>,
    norm_scales: Vec<f64>,
    chunk_stats: Vec<EbalChunkStats>,
    chunk_cb: Vec<Vec<f64>>,
    chunk_tri: Vec<Vec<f64>>,
}

/// Single-pass online log-sum-exp (`FlashLSE`) over a chunk of `c_tilde`, computing:
/// - `max_u = max_i u_i`
/// - `sum_exp = sum_i exp(u_i - max_u)` (Neumaier-compensated across rescales)
/// - `cb_out = sum_i exp(u_i - max_u) * c_tilde[i]`
/// - unnormalized `w_chunk[i] = exp(u_i - max_u)` using strictly 1 `exp()` per row
///   via backward suffix-product rescaling.
#[allow(clippy::too_many_arguments)]
fn eval_online_lse_chunk(
    sub_c: &[f64],
    sub_lq: &[f64],
    z_tilde: &[f64],
    r: usize,
    w_chunk: &mut [f64],
    cb_out: &mut [f64],
    rescales: &mut Vec<(usize, f64)>,
) -> EbalChunkStats {
    let take = sub_lq.len();
    cb_out.fill(0.0);
    rescales.clear();
    let mut m_t = f64::NEG_INFINITY;
    let mut s_t = 0.0_f64;
    let mut s_comp = 0.0_f64;

    for i in 0..take {
        let row = &sub_c[i * r..(i + 1) * r];
        let ui = sub_lq[i] - dot_unrolled4(row, z_tilde);
        if ui.is_nan() {
            return EbalChunkStats {
                max_u: f64::NAN,
                sum_exp: f64::NAN,
                had_nan: true,
            };
        }
        if ui > m_t {
            let scale = if m_t.is_finite() {
                (m_t - ui).exp()
            } else {
                0.0
            };
            if i > 0 {
                rescales.push((i, scale));
            }
            s_t *= scale;
            s_comp *= scale;
            let t = s_t + 1.0;
            if s_t.abs() >= 1.0 {
                s_comp += (s_t - t) + 1.0;
            } else {
                s_comp += (1.0 - t) + s_t;
            }
            s_t = t;
            if scale == 0.0 {
                cb_out.copy_from_slice(row);
            } else {
                for (cb_v, &xv) in cb_out.iter_mut().zip(row.iter()) {
                    *cb_v = *cb_v * scale + xv;
                }
            }
            w_chunk[i] = 1.0;
            m_t = ui;
        } else if ui == f64::NEG_INFINITY {
            w_chunk[i] = 0.0;
        } else {
            let e = (ui - m_t).exp();
            let t = s_t + e;
            if s_t.abs() >= e.abs() {
                s_comp += (s_t - t) + e;
            } else {
                s_comp += (e - t) + s_t;
            }
            s_t = t;
            w_chunk[i] = e;
            axpy_unrolled4(cb_out, e, row);
        }
    }

    // Apply cumulative suffix rescale factors backwards so w_chunk[i] == exp(u_i - m_t).
    if !rescales.is_empty() {
        let mut mult = 1.0_f64;
        let mut hi = rescales[rescales.len() - 1].0;
        for idx in (0..rescales.len()).rev() {
            let (pos, sc) = rescales[idx];
            mult *= sc;
            let lo = if idx > 0 { rescales[idx - 1].0 } else { 0 };
            hi = pos;
            if mult == 0.0 {
                w_chunk[lo..hi].fill(0.0);
            } else {
                for wv in &mut w_chunk[lo..hi] {
                    *wv *= mult;
                }
            }
        }
        let _ = hi;
    }

    EbalChunkStats {
        max_u: m_t,
        sum_exp: s_t + s_comp,
        had_nan: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_ebal_hessian_chunk(
    sub_c: &[f64],
    w_chunk: &[f64],
    c_bar: &[f64],
    r: usize,
    centered: bool,
    norm_scale: f64,
    diff_buf: &mut [f64],
    sq_buf: &mut [f64],
    tri_buf: &mut [f64],
) {
    if centered {
        weighted_cov_chunk_with_sq_into(sub_c, w_chunk, c_bar, r, diff_buf, sq_buf, tri_buf);
    } else {
        gram_chunk_with_sq_into(sub_c, w_chunk, r, sq_buf, tri_buf);
    }
    if norm_scale != 1.0 {
        for v in tri_buf.iter_mut() {
            *v *= norm_scale;
        }
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > m {
            m = ax;
        }
    }
    m
}

/// Internal dual solver accepting either full matrix or indexed rows without copying
/// the source matrix, reusing a single persistent scoped worker pool across all Newton iterations.
fn solve_entropy_dual_internal(
    source_constraints: &Matrix,
    row_indices: Option<&[usize]>,
    target_moments: &[f64],
    base_weights: Option<&[f64]>,
    config: &EntropyBalanceConfig,
) -> Result<(DualSolveResult, Vec<usize>)> {
    validate_ebal_config(config)?;

    let n_s = row_indices.map_or_else(|| source_constraints.nrows(), |idx| idx.len());
    let r_raw = source_constraints.ncols();
    if n_s < 2 || r_raw == 0 {
        return Err(IpwError::EmptyInput {
            context: "ebal::solve_entropy_dual requires at least 2 source rows and 1 constraint"
                .to_string(),
        });
    }
    if target_moments.len() != r_raw {
        return Err(IpwError::DimensionMismatch {
            expected: r_raw,
            actual: target_moments.len(),
            context: "ebal::solve_entropy_dual target_moments".to_string(),
        });
    }
    let src_slice = source_constraints.as_slice();
    if row_indices.is_none() {
        for (idx, &v) in src_slice.iter().enumerate() {
            if !v.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "ebal::solve_entropy_dual source_constraints".to_string(),
                    index: Some(idx),
                });
            }
        }
    }
    for (idx, &m) in target_moments.iter().enumerate() {
        if !m.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "ebal::solve_entropy_dual target_moments".to_string(),
                index: Some(idx),
            });
        }
    }

    // Normalize base weights q_i > 0 to sum to 1.
    let log_q: Vec<f64> = match base_weights {
        Some(bw) => {
            if bw.len() != n_s {
                return Err(IpwError::DimensionMismatch {
                    expected: n_s,
                    actual: bw.len(),
                    context: "ebal::solve_entropy_dual base_weights".to_string(),
                });
            }
            for (idx, &w) in bw.iter().enumerate() {
                if !w.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "ebal::solve_entropy_dual base_weights".to_string(),
                        index: Some(idx),
                    });
                }
                if w <= 0.0 {
                    return Err(IpwError::InvalidParameter {
                        name: "base_weights".to_string(),
                        detail: format!("weight at index {idx} must be > 0, got {w}"),
                    });
                }
            }
            let sum_bw = neumaier_sum(bw);
            bw.iter().map(|&w| (w / sum_bw).ln()).collect()
        }
        None => vec![-(n_s as f64).ln(); n_s],
    };

    // Step 1: Parallel row-major column means and SDs (zero intermediate matrix copy).
    let nf = n_s as f64;
    let stat_threads = worker_count(n_s, 8192);
    let (raw_means, raw_sds) = if stat_threads == 1 {
        let mut mean_accs = vec![NeumaierAccumulator::new(); r_raw];
        if let Some(idxs) = row_indices {
            for &ri in idxs {
                let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                for (acc, &v) in mean_accs.iter_mut().zip(row.iter()) {
                    acc.add(v);
                }
            }
        } else {
            for i in 0..n_s {
                let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                for (acc, &v) in mean_accs.iter_mut().zip(row.iter()) {
                    acc.add(v);
                }
            }
        }
        let means: Vec<f64> = mean_accs.into_iter().map(|a| a.finish() / nf).collect();
        let mut sq_accs = vec![NeumaierAccumulator::new(); r_raw];
        if let Some(idxs) = row_indices {
            for &ri in idxs {
                let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                for ((acc, &v), &mj) in sq_accs.iter_mut().zip(row.iter()).zip(means.iter()) {
                    let d = v - mj;
                    acc.add(d * d);
                }
            }
        } else {
            for i in 0..n_s {
                let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                for ((acc, &v), &mj) in sq_accs.iter_mut().zip(row.iter()).zip(means.iter()) {
                    let d = v - mj;
                    acc.add(d * d);
                }
            }
        }
        let sds: Vec<f64> = sq_accs
            .into_iter()
            .map(|a| (a.finish() / nf).sqrt())
            .collect();
        (means, sds)
    } else {
        let chunk_rows = n_s.div_ceil(stat_threads);
        let sum_parts: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(stat_threads);
            for t in 0..stat_threads {
                let start = t * chunk_rows;
                if start >= n_s {
                    break;
                }
                let end = (start + chunk_rows).min(n_s);
                handles.push(s.spawn(move || {
                    let mut accs = vec![NeumaierAccumulator::new(); r_raw];
                    if let Some(idxs) = row_indices {
                        for &ri in &idxs[start..end] {
                            let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                            for (acc, &v) in accs.iter_mut().zip(row.iter()) {
                                acc.add(v);
                            }
                        }
                    } else {
                        for i in start..end {
                            let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                            for (acc, &v) in accs.iter_mut().zip(row.iter()) {
                                acc.add(v);
                            }
                        }
                    }
                    accs.into_iter().map(NeumaierAccumulator::finish).collect()
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });
        let mut tot_accs = vec![NeumaierAccumulator::new(); r_raw];
        for part in sum_parts {
            for (acc, v) in tot_accs.iter_mut().zip(part) {
                acc.add(v);
            }
        }
        let means: Vec<f64> = tot_accs.into_iter().map(|a| a.finish() / nf).collect();
        let means_ref = &means;
        let sq_parts: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(stat_threads);
            for t in 0..stat_threads {
                let start = t * chunk_rows;
                if start >= n_s {
                    break;
                }
                let end = (start + chunk_rows).min(n_s);
                handles.push(s.spawn(move || {
                    let mut accs = vec![NeumaierAccumulator::new(); r_raw];
                    if let Some(idxs) = row_indices {
                        for &ri in &idxs[start..end] {
                            let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                            for ((acc, &v), &mj) in
                                accs.iter_mut().zip(row.iter()).zip(means_ref.iter())
                            {
                                let d = v - mj;
                                acc.add(d * d);
                            }
                        }
                    } else {
                        for i in start..end {
                            let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                            for ((acc, &v), &mj) in
                                accs.iter_mut().zip(row.iter()).zip(means_ref.iter())
                            {
                                let d = v - mj;
                                acc.add(d * d);
                            }
                        }
                    }
                    accs.into_iter().map(NeumaierAccumulator::finish).collect()
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });
        let mut tot_sq = vec![NeumaierAccumulator::new(); r_raw];
        for part in sq_parts {
            for (acc, v) in tot_sq.iter_mut().zip(part) {
                acc.add(v);
            }
        }
        let sds: Vec<f64> = tot_sq
            .into_iter()
            .map(|a| (a.finish() / nf).sqrt())
            .collect();
        (means, sds)
    };

    let mut non_const_cols = Vec::with_capacity(r_raw);
    for j in 0..r_raw {
        let mean_j = raw_means[j];
        let sd_j = raw_sds[j];
        if sd_j <= 1e-14 * (1.0 + mean_j.abs()) {
            let diff = (mean_j - target_moments[j]).abs();
            if diff > config.tolerance.max(1e-10) * (1.0 + target_moments[j].abs()) {
                return Err(IpwError::ConvexHullInfeasible {
                    max_imbalance: diff,
                });
            }
        } else {
            non_const_cols.push(j);
        }
    }

    if non_const_cols.is_empty() {
        let q: Vec<f64> = log_q.iter().map(|&lq| lq.exp()).collect();
        let ess = kish_ess(&q)?;
        return Ok((
            DualSolveResult {
                weights: q,
                dual_multipliers: Vec::new(),
                kl_divergence: 0.0,
                iterations: 0,
                max_standardized_imbalance: 0.0,
                max_raw_imbalance: 0.0,
                retained_constraints: 0,
                dropped_collinear_constraints: r_raw,
                ess,
            },
            Vec::new(),
        ));
    }

    // Zero-allocation streaming TSQR rank check on standardized non-constant columns.
    let indep_local = if let Some(idxs) = row_indices {
        independent_columns_qr_indexed_standardized(
            source_constraints,
            idxs,
            &raw_means,
            &raw_sds,
            &non_const_cols,
            config.collinearity_tol,
        )?
    } else {
        independent_columns_qr_standardized(
            source_constraints,
            &raw_means,
            &raw_sds,
            &non_const_cols,
            config.collinearity_tol,
        )?
    };
    let retained_cols: Vec<usize> = indep_local.iter().map(|&pos| non_const_cols[pos]).collect();
    let r = retained_cols.len();
    let dropped_collinear = r_raw - r;

    if r == 0 {
        let q: Vec<f64> = log_q.iter().map(|&lq| lq.exp()).collect();
        let ess = kish_ess(&q)?;
        return Ok((
            DualSolveResult {
                weights: q,
                dual_multipliers: Vec::new(),
                kl_divergence: 0.0,
                iterations: 0,
                max_standardized_imbalance: 0.0,
                max_raw_imbalance: 0.0,
                retained_constraints: 0,
                dropped_collinear_constraints: r_raw,
                ess,
            },
            Vec::new(),
        ));
    }

    // Step 2: Build target-centered standardized matrix C_tilde (n_s x r) in parallel.
    let scales: Vec<f64> = retained_cols.iter().map(|&j| raw_sds[j]).collect();
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    let targets_ret: Vec<f64> = retained_cols.iter().map(|&j| target_moments[j]).collect();
    let mut c_tilde_data = vec![0.0_f64; n_s * r];
    let build_threads = worker_count(n_s, 8192);
    if build_threads == 1 {
        if let Some(idxs) = row_indices {
            for (i, &ri) in idxs.iter().enumerate() {
                let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                let dst = &mut c_tilde_data[i * r..(i + 1) * r];
                for (l, &orig_j) in retained_cols.iter().enumerate() {
                    dst[l] = (row[orig_j] - targets_ret[l]) * inv_scales[l];
                }
            }
        } else {
            for i in 0..n_s {
                let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                let dst = &mut c_tilde_data[i * r..(i + 1) * r];
                for (l, &orig_j) in retained_cols.iter().enumerate() {
                    dst[l] = (row[orig_j] - targets_ret[l]) * inv_scales[l];
                }
            }
        }
    } else {
        let chunk_rows = n_s.div_ceil(build_threads);
        let ret_ref = &retained_cols;
        let tgt_ref = &targets_ret;
        let inv_ref = &inv_scales;
        thread::scope(|s| {
            let mut rest = c_tilde_data.as_mut_slice();
            let mut start = 0usize;
            while start < n_s && !rest.is_empty() {
                let take = chunk_rows.min(n_s - start);
                let (slab, tail) = rest.split_at_mut(take * r);
                rest = tail;
                s.spawn(move || {
                    if let Some(idxs) = row_indices {
                        for local_i in 0..take {
                            let ri = idxs[start + local_i];
                            let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                            let dst = &mut slab[local_i * r..(local_i + 1) * r];
                            for (l, &orig_j) in ret_ref.iter().enumerate() {
                                dst[l] = (row[orig_j] - tgt_ref[l]) * inv_ref[l];
                            }
                        }
                    } else {
                        for local_i in 0..take {
                            let row = &src_slice
                                [(start + local_i) * r_raw..(start + local_i + 1) * r_raw];
                            let dst = &mut slab[local_i * r..(local_i + 1) * r];
                            for (l, &orig_j) in ret_ref.iter().enumerate() {
                                dst[l] = (row[orig_j] - tgt_ref[l]) * inv_ref[l];
                            }
                        }
                    }
                });
                start += take;
            }
        });
    }

    // Step 3: Unconstrained Dual Newton-Raphson with single persistent scoped worker pool,
    // online LSE (1 exp() per row), 4-row register-tiled Hessian, and reusable SpdSolveScratch.
    let tri_len = r * (r + 1) / 2;
    let sq_len = r * r;
    let mut z_tilde = vec![0.0_f64; r];
    let mut z_cand = vec![0.0_f64; r];
    let mut c_bar = vec![0.0_f64; r];
    let mut delta = vec![0.0_f64; r];
    let mut weights = vec![0.0_f64; n_s];
    let mut hess = Matrix::zeros(r, r);
    let mut tri_total = vec![0.0_f64; tri_len];
    let mut spd_scratch = SpdSolveScratch::new(r);

    let n_threads = worker_count(n_s, 4096);
    let mut iterations = 0usize;
    let mut converged = false;
    let mut l_val = 0.0_f64;
    let mut g_inf = 0.0_f64;

    let solve_outcome: Result<()> = if n_threads == 1 {
        let mut rescales = Vec::with_capacity(64);
        let mut diff_buf = vec![0.0_f64; r];
        let mut sq_buf = vec![0.0_f64; sq_len];
        let mut tri_buf = vec![0.0_f64; tri_len];

        let st = eval_online_lse_chunk(
            &c_tilde_data,
            &log_q,
            &z_tilde,
            r,
            &mut weights,
            &mut c_bar,
            &mut rescales,
        );
        if st.had_nan {
            return Err(IpwError::NonFiniteValue {
                context: "ebal::eval_dual u_i".to_string(),
                index: None,
            });
        }
        if !st.sum_exp.is_finite() || st.sum_exp <= 0.0 {
            return Err(IpwError::ConvexHullInfeasible {
                max_imbalance: f64::INFINITY,
            });
        }
        let mut norm_scale = 1.0 / st.sum_exp;
        l_val = st.max_u + st.sum_exp.ln();
        for cbv in c_bar.iter_mut() {
            *cbv *= norm_scale;
        }
        g_inf = inf_norm(&c_bar);
        converged = g_inf <= config.tolerance;

        if !converged {
            for iter in 1..=config.max_iter {
                iterations = iter;
                let centered = g_inf > 1.0;
                eval_ebal_hessian_chunk(
                    &c_tilde_data,
                    &weights,
                    &c_bar,
                    r,
                    centered,
                    norm_scale,
                    &mut diff_buf,
                    &mut sq_buf,
                    &mut tri_buf,
                );
                let h_slice = hess.as_mut_slice();
                let mut idx = 0usize;
                if centered {
                    for a in 0..r {
                        for b in a..r {
                            let val = tri_buf[idx];
                            idx += 1;
                            h_slice[a * r + b] = val;
                            h_slice[b * r + a] = val;
                        }
                    }
                } else {
                    for a in 0..r {
                        for b in a..r {
                            let val = tri_buf[idx] - c_bar[a] * c_bar[b];
                            idx += 1;
                            h_slice[a * r + b] = val;
                            h_slice[b * r + a] = val;
                        }
                    }
                }
                if solve_spd_robust_into(&hess, &c_bar, &mut delta, &mut spd_scratch).is_err() {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: g_inf,
                    });
                }
                let dir_deriv = -dot(&c_bar, &delta)?;
                if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: g_inf,
                    });
                }

                let mut alpha = 1.0_f64;
                let c1 = 1e-4_f64;
                let step_inf = inf_norm(&delta);
                let l_eps = 16.0 * f64::EPSILON * (1.0 + l_val.abs());
                let mut accepted = false;
                let mut next_st = st;
                for ls in 0..45 {
                    z_cand.copy_from_slice(&z_tilde);
                    axpy_unrolled4(&mut z_cand, alpha, &delta);
                    let cst = eval_online_lse_chunk(
                        &c_tilde_data,
                        &log_q,
                        &z_cand,
                        r,
                        &mut weights,
                        &mut c_bar,
                        &mut rescales,
                    );
                    if !cst.had_nan && cst.sum_exp.is_finite() && cst.sum_exp > 0.0 {
                        let l_cand = cst.max_u + cst.sum_exp.ln();
                        if l_cand.is_finite()
                            && (l_cand <= l_val + c1 * alpha * dir_deriv
                                || (ls == 0 && step_inf <= 1e-6 && l_cand <= l_val + l_eps))
                        {
                            l_val = l_cand;
                            next_st = cst;
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    z_cand.copy_from_slice(&z_tilde);
                    axpy_unrolled4(&mut z_cand, 1.0, &delta);
                    let cst = eval_online_lse_chunk(
                        &c_tilde_data,
                        &log_q,
                        &z_cand,
                        r,
                        &mut weights,
                        &mut c_bar,
                        &mut rescales,
                    );
                    if !cst.had_nan && cst.sum_exp.is_finite() && cst.sum_exp > 0.0 {
                        let l_cand = cst.max_u + cst.sum_exp.ln();
                        if l_cand.is_finite() && l_cand <= l_val + l_eps {
                            l_val = l_cand;
                            next_st = cst;
                            accepted = true;
                        }
                    }
                }
                if !accepted {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: g_inf,
                    });
                }

                z_tilde.copy_from_slice(&z_cand);
                norm_scale = 1.0 / next_st.sum_exp;
                for cbv in c_bar.iter_mut() {
                    *cbv *= norm_scale;
                }
                g_inf = inf_norm(&c_bar);
                if g_inf <= config.tolerance {
                    converged = true;
                    break;
                }
                let max_z = inf_norm(&z_tilde);
                let max_w = norm_scale; // Since max(exp(u_i - max_u)) == 1.0.
                if max_z > 500.0 || max_w > 1.0 - 1e-12 {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: g_inf,
                    });
                }
            }
        }

        for wv in weights.iter_mut() {
            *wv *= norm_scale;
        }
        Ok(())
    } else {
        let chunk_rows = n_s.div_ceil(n_threads);
        let active_threads = n_s.div_ceil(chunk_rows);
        let shared = (
            Mutex::new(EbalPoolShared {
                generation: 0,
                done_count: 0,
                cmd: EbalCmd::Idle,
                z: vec![0.0_f64; r],
                c_bar: vec![0.0_f64; r],
                norm_scales: vec![1.0_f64; active_threads],
                chunk_stats: vec![
                    EbalChunkStats {
                        max_u: f64::NEG_INFINITY,
                        sum_exp: 0.0,
                        had_nan: false,
                    };
                    active_threads
                ],
                chunk_cb: vec![vec![0.0_f64; r]; active_threads],
                chunk_tri: vec![vec![0.0_f64; tri_len]; active_threads],
            }),
            Condvar::new(),
        );
        let c_all = c_tilde_data.as_slice();
        let lq_all = log_q.as_slice();

        thread::scope(|s| {
            let main_take = chunk_rows.min(n_s);
            let (main_w, mut rest_w) = weights.split_at_mut(main_take);
            let main_c = &c_all[..main_take * r];
            let main_lq = &lq_all[..main_take];

            let mut workers = Vec::with_capacity(active_threads.saturating_sub(1));
            let mut start = main_take;
            for tid in 1..active_threads {
                let take = chunk_rows.min(n_s - start);
                let (w_chunk, tail_w) = rest_w.split_at_mut(take);
                rest_w = tail_w;
                let sub_c = &c_all[start * r..(start + take) * r];
                let sub_lq = &lq_all[start..start + take];
                let shared_ref = &shared;
                workers.push(s.spawn(move || {
                    let mut my_gen = 0usize;
                    let mut z_loc = vec![0.0_f64; r];
                    let mut cb_loc = vec![0.0_f64; r];
                    let mut cb_in = vec![0.0_f64; r];
                    let mut diff_loc = vec![0.0_f64; r];
                    let mut sq_loc = vec![0.0_f64; sq_len];
                    let mut tri_loc = vec![0.0_f64; tri_len];
                    let mut rescales = Vec::with_capacity(64);
                    loop {
                        let (cmd, norm_sc) = {
                            let (mtx, cvar) = shared_ref;
                            let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            while st.generation == my_gen {
                                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            my_gen = st.generation;
                            let cmd = st.cmd;
                            match cmd {
                                EbalCmd::EvalObjAndCbar => z_loc.copy_from_slice(&st.z),
                                EbalCmd::EvalHessian { .. } => cb_in.copy_from_slice(&st.c_bar),
                                _ => {}
                            }
                            (cmd, st.norm_scales[tid])
                        };
                        match cmd {
                            EbalCmd::Idle => {}
                            EbalCmd::Done => break,
                            EbalCmd::EvalObjAndCbar => {
                                let cs = eval_online_lse_chunk(
                                    sub_c,
                                    sub_lq,
                                    &z_loc,
                                    r,
                                    w_chunk,
                                    &mut cb_loc,
                                    &mut rescales,
                                );
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.chunk_stats[tid] = cs;
                                st.chunk_cb[tid].copy_from_slice(&cb_loc);
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                            EbalCmd::EvalHessian { centered } => {
                                eval_ebal_hessian_chunk(
                                    sub_c,
                                    w_chunk,
                                    &cb_in,
                                    r,
                                    centered,
                                    norm_sc,
                                    &mut diff_loc,
                                    &mut sq_loc,
                                    &mut tri_loc,
                                );
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.chunk_tri[tid].copy_from_slice(&tri_loc);
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                            EbalCmd::NormalizeWeights => {
                                for wv in w_chunk.iter_mut() {
                                    *wv *= norm_sc;
                                }
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                        }
                    }
                }));
                start += take;
            }

            let mut main_cb = vec![0.0_f64; r];
            let mut main_diff = vec![0.0_f64; r];
            let mut main_sq = vec![0.0_f64; sq_len];
            let mut main_tri = vec![0.0_f64; tri_len];
            let mut main_rescales = Vec::with_capacity(64);
            let mut norm_scales = vec![1.0_f64; active_threads];

            let eval_obj_all = |z_vec: &[f64],
                                main_w_ref: &mut [f64],
                                main_cb_ref: &mut [f64],
                                main_res_ref: &mut Vec<(usize, f64)>,
                                cb_out: &mut [f64],
                                ns_out: &mut [f64]|
             -> Result<(f64, f64)> {
                {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    st.z.copy_from_slice(z_vec);
                    st.cmd = EbalCmd::EvalObjAndCbar;
                    st.done_count = 0;
                    st.generation += 1;
                    cvar.notify_all();
                }
                let cs0 = eval_online_lse_chunk(
                    main_c,
                    main_lq,
                    z_vec,
                    r,
                    main_w_ref,
                    main_cb_ref,
                    main_res_ref,
                );
                let (global_max, sum_exp) = {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    while st.done_count < active_threads - 1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.chunk_stats[0] = cs0;
                    st.chunk_cb[0].copy_from_slice(main_cb_ref);
                    if st.chunk_stats.iter().any(|c| c.had_nan) {
                        return Err(IpwError::NonFiniteValue {
                            context: "ebal::eval_dual u_i".to_string(),
                            index: None,
                        });
                    }
                    let gm = st
                        .chunk_stats
                        .iter()
                        .map(|c| c.max_u)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mut s_acc = NeumaierAccumulator::new();
                    cb_out.fill(0.0);
                    for (tid, ns_slot) in ns_out.iter_mut().enumerate().take(active_threads) {
                        let cst = st.chunk_stats[tid];
                        let sc = if cst.max_u.is_finite() {
                            (cst.max_u - gm).exp()
                        } else {
                            0.0
                        };
                        *ns_slot = sc;
                        s_acc.add(cst.sum_exp * sc);
                        axpy_unrolled4(cb_out, sc, &st.chunk_cb[tid]);
                    }
                    (gm, s_acc.finish())
                };
                if !sum_exp.is_finite() || sum_exp <= 0.0 {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: f64::INFINITY,
                    });
                }
                let inv_s = 1.0 / sum_exp;
                for sc in ns_out.iter_mut() {
                    *sc *= inv_s;
                }
                for cbv in cb_out.iter_mut() {
                    *cbv *= inv_s;
                }
                Ok((global_max + sum_exp.ln(), inv_s))
            };

            let mut master_res: Result<()> = (|| {
                let (lv0, inv_s0) = eval_obj_all(
                    &z_tilde,
                    main_w,
                    &mut main_cb,
                    &mut main_rescales,
                    &mut c_bar,
                    &mut norm_scales,
                )?;
                let _ = inv_s0;
                l_val = lv0;
                g_inf = inf_norm(&c_bar);
                converged = g_inf <= config.tolerance;

                if !converged {
                    for iter in 1..=config.max_iter {
                        iterations = iter;
                        let centered = g_inf > 1.0;
                        {
                            let (mtx, cvar) = &shared;
                            let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            st.c_bar.copy_from_slice(&c_bar);
                            st.norm_scales.copy_from_slice(&norm_scales);
                            st.cmd = EbalCmd::EvalHessian { centered };
                            st.done_count = 0;
                            st.generation += 1;
                            cvar.notify_all();
                        }
                        eval_ebal_hessian_chunk(
                            main_c,
                            main_w,
                            &c_bar,
                            r,
                            centered,
                            norm_scales[0],
                            &mut main_diff,
                            &mut main_sq,
                            &mut main_tri,
                        );
                        {
                            let (mtx, cvar) = &shared;
                            let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            while st.done_count < active_threads - 1 {
                                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            tri_total.copy_from_slice(&main_tri);
                            for tid in 1..active_threads {
                                axpy_unrolled4(&mut tri_total, 1.0, &st.chunk_tri[tid]);
                            }
                        }
                        let h_slice = hess.as_mut_slice();
                        let mut idx = 0usize;
                        if centered {
                            for a in 0..r {
                                for b in a..r {
                                    let val = tri_total[idx];
                                    idx += 1;
                                    h_slice[a * r + b] = val;
                                    h_slice[b * r + a] = val;
                                }
                            }
                        } else {
                            for a in 0..r {
                                for b in a..r {
                                    let val = tri_total[idx] - c_bar[a] * c_bar[b];
                                    idx += 1;
                                    h_slice[a * r + b] = val;
                                    h_slice[b * r + a] = val;
                                }
                            }
                        }
                        if solve_spd_robust_into(&hess, &c_bar, &mut delta, &mut spd_scratch)
                            .is_err()
                        {
                            return Err(IpwError::ConvexHullInfeasible {
                                max_imbalance: g_inf,
                            });
                        }
                        let dir_deriv = -dot(&c_bar, &delta)?;
                        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                            return Err(IpwError::ConvexHullInfeasible {
                                max_imbalance: g_inf,
                            });
                        }

                        let mut alpha = 1.0_f64;
                        let c1 = 1e-4_f64;
                        let step_inf = inf_norm(&delta);
                        let l_eps = 16.0 * f64::EPSILON * (1.0 + l_val.abs());
                        let mut accepted = false;
                        let mut next_lv = l_val;
                        let mut next_inv_s = 0.0_f64;
                        for ls in 0..45 {
                            z_cand.copy_from_slice(&z_tilde);
                            axpy_unrolled4(&mut z_cand, alpha, &delta);
                            if let Ok((l_cand, inv_sc)) = eval_obj_all(
                                &z_cand,
                                main_w,
                                &mut main_cb,
                                &mut main_rescales,
                                &mut c_bar,
                                &mut norm_scales,
                            ) {
                                if l_cand.is_finite()
                                    && (l_cand <= l_val + c1 * alpha * dir_deriv
                                        || (ls == 0 && step_inf <= 1e-6 && l_cand <= l_val + l_eps))
                                {
                                    next_lv = l_cand;
                                    next_inv_s = inv_sc;
                                    accepted = true;
                                    break;
                                }
                            }
                            alpha *= 0.5;
                        }
                        if !accepted {
                            z_cand.copy_from_slice(&z_tilde);
                            axpy_unrolled4(&mut z_cand, 1.0, &delta);
                            if let Ok((l_cand, inv_sc)) = eval_obj_all(
                                &z_cand,
                                main_w,
                                &mut main_cb,
                                &mut main_rescales,
                                &mut c_bar,
                                &mut norm_scales,
                            ) {
                                if l_cand.is_finite() && l_cand <= l_val + l_eps {
                                    next_lv = l_cand;
                                    next_inv_s = inv_sc;
                                    accepted = true;
                                }
                            }
                        }
                        if !accepted {
                            return Err(IpwError::ConvexHullInfeasible {
                                max_imbalance: g_inf,
                            });
                        }

                        z_tilde.copy_from_slice(&z_cand);
                        l_val = next_lv;
                        g_inf = inf_norm(&c_bar);
                        if g_inf <= config.tolerance {
                            converged = true;
                            break;
                        }
                        let max_z = inf_norm(&z_tilde);
                        if max_z > 500.0 || next_inv_s > 1.0 - 1e-12 {
                            return Err(IpwError::ConvexHullInfeasible {
                                max_imbalance: g_inf,
                            });
                        }
                    }
                }

                // Finalize normalized weights in-place across all chunks once upon convergence.
                {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    st.norm_scales.copy_from_slice(&norm_scales);
                    st.cmd = EbalCmd::NormalizeWeights;
                    st.done_count = 0;
                    st.generation += 1;
                    cvar.notify_all();
                }
                let ns0 = norm_scales[0];
                for wv in main_w.iter_mut() {
                    *wv *= ns0;
                }
                let (mtx, cvar) = &shared;
                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                while st.done_count < active_threads - 1 {
                    st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                Ok(())
            })();

            // Always shut down workers cleanly even if master exited early with Err.
            {
                let (mtx, cvar) = &shared;
                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                st.cmd = EbalCmd::Done;
                st.generation += 1;
                cvar.notify_all();
            }
            for h in workers {
                if h.join().is_err() && master_res.is_ok() {
                    master_res = Err(IpwError::IoError {
                        message: "worker thread panicked in ebal::solve_entropy_dual".to_string(),
                    });
                }
            }
            master_res
        })
    };
    solve_outcome?;

    if !converged {
        let max_z = inf_norm(&z_tilde);
        let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
        if max_z > 500.0 || max_w > 1.0 - 1e-12 {
            return Err(IpwError::ConvexHullInfeasible {
                max_imbalance: g_inf,
            });
        }
        return Err(IpwError::ConvergenceFailed {
            algorithm: "entropy_balancing".to_string(),
            iterations,
            residual: g_inf,
        });
    }

    // Step 4: Recover unscaled dual multipliers, KL divergence, and raw balance across ALL columns.
    let dual_multipliers: Vec<f64> = z_tilde
        .iter()
        .zip(scales.iter())
        .map(|(&zt, &s)| zt / s)
        .collect();

    let kl_divergence = (-dot(&c_bar, &z_tilde)? - l_val).max(0.0);

    let w_means: Vec<f64> = if stat_threads == 1 {
        let mut wmean_accs = vec![NeumaierAccumulator::new(); r_raw];
        if let Some(idxs) = row_indices {
            for (&ri, &wi) in idxs.iter().zip(weights.iter()) {
                let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                for (acc, &cij) in wmean_accs.iter_mut().zip(row.iter()) {
                    acc.add(wi * cij);
                }
            }
        } else {
            for (i, &wi) in weights.iter().enumerate().take(n_s) {
                let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                for (acc, &cij) in wmean_accs.iter_mut().zip(row.iter()) {
                    acc.add(wi * cij);
                }
            }
        }
        wmean_accs
            .into_iter()
            .map(NeumaierAccumulator::finish)
            .collect()
    } else {
        let chunk_rows = n_s.div_ceil(stat_threads);
        let w_ref = weights.as_slice();
        let parts: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(stat_threads);
            for t in 0..stat_threads {
                let start = t * chunk_rows;
                if start >= n_s {
                    break;
                }
                let end = (start + chunk_rows).min(n_s);
                handles.push(s.spawn(move || {
                    let mut accs = vec![NeumaierAccumulator::new(); r_raw];
                    if let Some(idxs) = row_indices {
                        for (&ri, &wi) in idxs[start..end].iter().zip(w_ref[start..end].iter()) {
                            let row = &src_slice[ri * r_raw..(ri + 1) * r_raw];
                            for (acc, &cij) in accs.iter_mut().zip(row.iter()) {
                                acc.add(wi * cij);
                            }
                        }
                    } else {
                        for i in start..end {
                            let wi = w_ref[i];
                            let row = &src_slice[i * r_raw..(i + 1) * r_raw];
                            for (acc, &cij) in accs.iter_mut().zip(row.iter()) {
                                acc.add(wi * cij);
                            }
                        }
                    }
                    accs.into_iter().map(NeumaierAccumulator::finish).collect()
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });
        let mut tot = vec![NeumaierAccumulator::new(); r_raw];
        for p in parts {
            for (acc, v) in tot.iter_mut().zip(p) {
                acc.add(v);
            }
        }
        tot.into_iter().map(NeumaierAccumulator::finish).collect()
    };

    let mut max_raw_imbalance = 0.0_f64;
    for (j, wmean) in w_means.into_iter().enumerate() {
        let diff = (wmean - target_moments[j]).abs();
        if diff > max_raw_imbalance {
            max_raw_imbalance = diff;
        }
        let check_tol = config.tolerance.max(1e-7) * (1.0 + raw_sds[j] + target_moments[j].abs());
        if diff > check_tol {
            return Err(IpwError::ConvexHullInfeasible {
                max_imbalance: diff,
            });
        }
    }

    let ess = kish_ess(&weights)?;
    let res = DualSolveResult {
        weights,
        dual_multipliers,
        kl_divergence,
        iterations,
        max_standardized_imbalance: g_inf,
        max_raw_imbalance,
        retained_constraints: r,
        dropped_collinear_constraints: dropped_collinear,
        ess,
    };
    Ok((res, retained_cols))
}

/// Solve a single unconstrained entropy balancing dual problem for source constraint matrix
/// $C \in \mathbb{R}^{n_s \times r}$ and target moment vector $m \in \mathbb{R}^r$.
pub fn solve_entropy_dual(
    source_constraints: &Matrix,
    target_moments: &[f64],
    base_weights: Option<&[f64]>,
    config: &EntropyBalanceConfig,
) -> Result<DualSolveResult> {
    let (res, _) = solve_entropy_dual_internal(
        source_constraints,
        None,
        target_moments,
        base_weights,
        config,
    )?;
    Ok(res)
}

fn expand_moments(x: &Matrix, order: MomentOrder) -> Result<Matrix> {
    let n = x.nrows();
    let p = x.ncols();
    let mult = match order {
        MomentOrder::First => 1,
        MomentOrder::Second => 2,
        MomentOrder::Third => 3,
    };
    let r = p * mult;
    let mut data = Vec::with_capacity(n * r);
    for i in 0..n {
        let row = x.row(i)?;
        data.extend_from_slice(row);
        if mult >= 2 {
            for &v in row {
                data.push(v * v);
            }
        }
        if mult >= 3 {
            for &v in row {
                data.push(v * v * v);
            }
        }
    }
    Matrix::from_vec(n, r, data)
}

fn build_intercept_design(mat: &Matrix, rows: &[usize], cols: &[usize]) -> Result<Matrix> {
    let nr = rows.len();
    let k = cols.len() + 1;
    let mut data = Vec::with_capacity(nr * k);
    for &r in rows {
        let row = mat.row(r)?;
        data.push(1.0);
        for &c in cols {
            data.push(row[c]);
        }
    }
    Matrix::from_vec(nr, k, data)
}

fn weighted_column_means(mat: &Matrix, rows: &[usize], norm_weights: &[f64]) -> Result<Vec<f64>> {
    let r = mat.ncols();
    let slice = mat.as_slice();
    let mut accs = vec![NeumaierAccumulator::new(); r];
    for (&row_idx, &w) in rows.iter().zip(norm_weights.iter()) {
        if row_idx >= mat.nrows() {
            return Err(IpwError::DimensionMismatch {
                expected: mat.nrows(),
                actual: row_idx,
                context: "ebal::weighted_column_means row index".to_string(),
            });
        }
        let row = &slice[row_idx * r..(row_idx + 1) * r];
        for (acc, &val) in accs.iter_mut().zip(row.iter()) {
            acc.add(w * val);
        }
    }
    Ok(accs.into_iter().map(NeumaierAccumulator::finish).collect())
}

fn normalize_subset_weights(base_weights: Option<&[f64]>, indices: &[usize]) -> Vec<f64> {
    match base_weights {
        Some(bw) => {
            let sub: Vec<f64> = indices.iter().map(|&i| bw[i]).collect();
            let s = neumaier_sum(&sub);
            sub.into_iter().map(|v| v / s).collect()
        }
        None => vec![1.0 / (indices.len() as f64); indices.len()],
    }
}

/// Fit $w$-weighted OLS of $(Y_i - \hat{\mu}_a)$ on $\bar{c}_i = (1, c_{\text{ret}, i}^\top)^\top$
/// over arm `arm_indices`, and evaluate $\bar{c}_i^\top \hat{\gamma}_a$ for all $i = 1, \dots, N$.
fn fit_zhao_percival_projection(
    moments_all: &Matrix,
    retained_cols: &[usize],
    arm_indices: &[usize],
    arm_weights: &[f64],
    y_all: &[f64],
    mu_arm: f64,
) -> Result<Vec<f64>> {
    let n = moments_all.nrows();
    if retained_cols.is_empty() {
        return Ok(vec![0.0_f64; n]);
    }
    let y_shifted: Vec<f64> = y_all.iter().map(|&yi| yi - mu_arm).collect();
    let is_all_cols = retained_cols.len() == moments_all.ncols()
        && retained_cols.iter().enumerate().all(|(idx, &c)| idx == c);
    let col_opt = if is_all_cols {
        None
    } else {
        Some(retained_cols)
    };
    let gamma = match qr_ols_indexed(
        moments_all,
        &y_shifted,
        arm_indices,
        col_opt,
        true,
        Some(arm_weights),
    ) {
        Ok(g) => g,
        Err(_) => {
            // Ridge-stabilized weighted normal equations fallback when extreme higher-moment
            // weights drive numerical rank below k.
            let design_arm = build_intercept_design(moments_all, arm_indices, retained_cols)?;
            let y_centered: Vec<f64> = arm_indices.iter().map(|&i| y_all[i] - mu_arm).collect();
            let k = design_arm.ncols();
            let mut xtwx = weighted_gram(&design_arm, arm_weights)?;
            let tr = (xtwx.trace().unwrap_or(1.0) / (k.max(1) as f64))
                .abs()
                .max(1e-8);
            for j in 0..k {
                let d = xtwx.get(j, j)?;
                xtwx.set(j, j, d + 1e-10 * tr)?;
            }
            let mut xtwy = vec![0.0_f64; k];
            for (r, (&yc, &w)) in y_centered.iter().zip(arm_weights.iter()).enumerate() {
                let row = design_arm.row(r)?;
                for (dst, &xrc) in xtwy.iter_mut().zip(row.iter()) {
                    *dst += w * xrc * yc;
                }
            }
            solve_spd_robust(&xtwx, &xtwy)?
        }
    };

    // Evaluate intercept + sum_l gamma[l+1] * moments_all[i, retained_cols[l]] directly
    // without allocating a full N x (r+1) design matrix copy.
    let m_cols = moments_all.ncols();
    let m_slice = moments_all.as_slice();
    let g0 = gamma[0];
    let slopes = &gamma[1..];
    let mut proj = vec![0.0_f64; n];
    if is_all_cols {
        for (i, slot) in proj.iter_mut().enumerate().take(n) {
            let row = &m_slice[i * m_cols..(i + 1) * m_cols];
            *slot = g0 + dot_unrolled4(row, slopes);
        }
    } else {
        for (i, slot) in proj.iter_mut().enumerate().take(n) {
            let row = &m_slice[i * m_cols..(i + 1) * m_cols];
            let mut val = g0;
            for (&c, &g) in retained_cols.iter().zip(slopes.iter()) {
                val += row[c] * g;
            }
            *slot = val;
        }
    }
    Ok(proj)
}

/// Estimate treatment effects and exact balancing weights via Hainmueller (2012)
/// Entropy Balancing and Zhao & Percival (2017) M-estimation inference.
///
/// Note: `Estimand::Ato` is not an entropy-balancing target; passing it returns
/// [`IpwError::InvalidParameter`].
pub fn estimate_entropy_balance(
    data: &ObservationalData,
    config: &EntropyBalanceConfig,
) -> Result<EntropyBalanceEstimate> {
    validate_ebal_config(config)?;
    if config.estimand == Estimand::Ato {
        return Err(IpwError::InvalidParameter {
            name: "estimand".to_string(),
            detail: "Estimand::Ato is not supported for entropy balancing; use Att, Ate, or Atc"
                .to_string(),
        });
    }

    let n = data.n_obs();
    let nf = n as f64;
    let y = data.y();
    let d = data.d();
    let bw = data.base_weights();

    let treated_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 1).collect();
    let control_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 0).collect();
    let all_idx: Vec<usize> = (0..n).collect();

    let owned_moments = if config.moment_order == MomentOrder::First {
        None
    } else {
        Some(expand_moments(data.x(), config.moment_order)?)
    };
    let moments_all: &Matrix = owned_moments.as_ref().unwrap_or_else(|| data.x());

    let mut w_treated = vec![0.0_f64; n];
    let mut w_control = vec![0.0_f64; n];

    let (treated_dual, control_dual, ret_t_cols, ret_c_cols, wt_arm, wc_arm) = match config.estimand
    {
        Estimand::Att => {
            let wt_norm = normalize_subset_weights(bw, &treated_idx);
            let target_m = weighted_column_means(moments_all, &treated_idx, &wt_norm)?;
            let ctrl_bw: Option<Vec<f64>> = bw.map(|w| control_idx.iter().map(|&i| w[i]).collect());
            let (dual_c, ret_c) = solve_entropy_dual_internal(
                moments_all,
                Some(&control_idx),
                &target_m,
                ctrl_bw.as_deref(),
                config,
            )?;
            let wc_norm = dual_c.weights.clone();
            (None, Some(dual_c), Vec::new(), ret_c, wt_norm, wc_norm)
        }
        Estimand::Atc => {
            let wc_norm = normalize_subset_weights(bw, &control_idx);
            let target_m = weighted_column_means(moments_all, &control_idx, &wc_norm)?;
            let trt_bw: Option<Vec<f64>> = bw.map(|w| treated_idx.iter().map(|&i| w[i]).collect());
            let (dual_t, ret_t) = solve_entropy_dual_internal(
                moments_all,
                Some(&treated_idx),
                &target_m,
                trt_bw.as_deref(),
                config,
            )?;
            let wt_norm = dual_t.weights.clone();
            (Some(dual_t), None, ret_t, Vec::new(), wt_norm, wc_norm)
        }
        Estimand::Ate => {
            let w_all_norm = normalize_subset_weights(bw, &all_idx);
            let target_m = weighted_column_means(moments_all, &all_idx, &w_all_norm)?;
            let trt_bw: Option<Vec<f64>> = bw.map(|w| treated_idx.iter().map(|&i| w[i]).collect());
            let ctrl_bw: Option<Vec<f64>> = bw.map(|w| control_idx.iter().map(|&i| w[i]).collect());
            let (dual_t, ret_t) = solve_entropy_dual_internal(
                moments_all,
                Some(&treated_idx),
                &target_m,
                trt_bw.as_deref(),
                config,
            )?;
            let (dual_c, ret_c) = solve_entropy_dual_internal(
                moments_all,
                Some(&control_idx),
                &target_m,
                ctrl_bw.as_deref(),
                config,
            )?;
            let wt_norm = dual_t.weights.clone();
            let wc_norm = dual_c.weights.clone();
            (Some(dual_t), Some(dual_c), ret_t, ret_c, wt_norm, wc_norm)
        }
        Estimand::Ato => unreachable!(),
    };

    for (&idx, &w) in treated_idx.iter().zip(wt_arm.iter()) {
        w_treated[idx] = w;
    }
    for (&idx, &w) in control_idx.iter().zip(wc_arm.iter()) {
        w_control[idx] = w;
    }

    let ess_treated = kish_ess(&wt_arm)?;
    let ess_control = kish_ess(&wc_arm)?;

    let mut mu1_acc = NeumaierAccumulator::new();
    for (&i, &w) in treated_idx.iter().zip(wt_arm.iter()) {
        mu1_acc.add(w * y[i]);
    }
    let mut mu0_acc = NeumaierAccumulator::new();
    for (&i, &w) in control_idx.iter().zip(wc_arm.iter()) {
        mu0_acc.add(w * y[i]);
    }
    let mu1 = mu1_acc.finish();
    let mu0 = mu0_acc.finish();
    let tau = mu1 - mu0;

    // Zhao & Percival (2017) exact M-estimation influence function.
    let n1 = treated_idx.len() as f64;
    let n0 = control_idx.len() as f64;
    let p_hat = n1 / nf;
    let q_hat = n0 / nf;

    let influence_function = match config.estimand {
        Estimand::Att => {
            let proj0 = fit_zhao_percival_projection(
                moments_all,
                &ret_c_cols,
                &control_idx,
                &wc_arm,
                y,
                mu0,
            )?;
            let mut phi = Vec::with_capacity(n);
            for i in 0..n {
                if d[i] == 1 {
                    let omega1 = n1 * w_treated[i];
                    phi.push(omega1 * (y[i] - mu1 - proj0[i]) / p_hat);
                } else {
                    let omega0 = n1 * w_control[i];
                    phi.push(-omega0 * (y[i] - mu0 - proj0[i]) / p_hat);
                }
            }
            phi
        }
        Estimand::Atc => {
            let proj1 = fit_zhao_percival_projection(
                moments_all,
                &ret_t_cols,
                &treated_idx,
                &wt_arm,
                y,
                mu1,
            )?;
            let mut phi = Vec::with_capacity(n);
            for i in 0..n {
                if d[i] == 1 {
                    let omega1 = n0 * w_treated[i];
                    phi.push(omega1 * (y[i] - mu1 - proj1[i]) / q_hat);
                } else {
                    let omega0 = n0 * w_control[i];
                    phi.push(-omega0 * (y[i] - mu0 - proj1[i]) / q_hat);
                }
            }
            phi
        }
        Estimand::Ate => {
            let w_all_norm = normalize_subset_weights(bw, &all_idx);
            let proj1 = fit_zhao_percival_projection(
                moments_all,
                &ret_t_cols,
                &treated_idx,
                &wt_arm,
                y,
                mu1,
            )?;
            let proj0 = fit_zhao_percival_projection(
                moments_all,
                &ret_c_cols,
                &control_idx,
                &wc_arm,
                y,
                mu0,
            )?;
            let mut phi = Vec::with_capacity(n);
            for i in 0..n {
                let base = (nf * w_all_norm[i]) * (proj1[i] - proj0[i]);
                let term = if d[i] == 1 {
                    base + (nf * w_treated[i]) * (y[i] - mu1 - proj1[i])
                } else {
                    base - (nf * w_control[i]) * (y[i] - mu0 - proj0[i])
                };
                phi.push(term);
            }
            phi
        }
        Estimand::Ato => unreachable!(),
    };

    let mut phi_sq_acc = NeumaierAccumulator::new();
    for &v in &influence_function {
        phi_sq_acc.add(v * v);
    }
    let se_m_est = (phi_sq_acc.finish() / (nf * nf)).max(0.0).sqrt();

    let mut fixed_sq_acc = NeumaierAccumulator::new();
    for (&i, &w) in treated_idx.iter().zip(wt_arm.iter()) {
        let r = y[i] - mu1;
        fixed_sq_acc.add(w * w * r * r);
    }
    for (&i, &w) in control_idx.iter().zip(wc_arm.iter()) {
        let r = y[i] - mu0;
        fixed_sq_acc.add(w * w * r * r);
    }
    let se_fixed_weights = fixed_sq_acc.finish().max(0.0).sqrt();

    let inference_m_est = InferenceSummary::from_estimate_se(tau, se_m_est, config.alpha)?;
    let inference_fixed = InferenceSummary::from_estimate_se(tau, se_fixed_weights, config.alpha)?;

    Ok(EntropyBalanceEstimate {
        estimand: config.estimand,
        mu1,
        mu0,
        inference_m_est,
        inference_fixed,
        se_m_est,
        se_fixed_weights,
        influence_function,
        w_treated,
        w_control,
        ess_treated,
        ess_control,
        treated_dual,
        control_dual,
    })
}
