//! Hainmueller (2012, *Political Analysis*) Entropy Balancing via exact unconstrained
//! dual Newton-Raphson optimization, with automatic collinearity pruning, column
//! standardization, log-sum-exp stabilization, convex-hull infeasibility detection,
//! and Zhao & Percival (2017) doubly robust M-estimation variance.

use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, dot, dot_unrolled4, independent_columns_qr, neumaier_sum, qr_ols,
    solve_spd_robust, weighted_gram, worker_count, Matrix, NeumaierAccumulator,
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

fn compute_weights_and_cbar_from_u_into(
    c_tilde: &Matrix,
    u_buf: &[f64],
    l_val: f64,
    weights: &mut [f64],
    c_bar: &mut [f64],
    thread_cbar_scratch: &mut Vec<f64>,
) {
    let n = c_tilde.nrows();
    let r = c_tilde.ncols();
    let c_slice = c_tilde.as_slice();
    let n_threads = worker_count(n, 4096);

    if n_threads == 1 {
        c_bar.fill(0.0);
        for i in 0..n {
            let wi = (u_buf[i] - l_val).exp();
            weights[i] = wi;
            let row = &c_slice[i * r..(i + 1) * r];
            axpy_unrolled4(c_bar, wi, row);
        }
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let needed = active_threads * r;
        if thread_cbar_scratch.len() < needed {
            thread_cbar_scratch.resize(needed, 0.0);
        }
        thread::scope(|s| {
            let mut rest_w = &mut weights[..n];
            let mut rest_cb = &mut thread_cbar_scratch[..needed];
            let mut start = 0usize;
            while start < n && !rest_w.is_empty() {
                let take = chunk_rows.min(rest_w.len());
                let (w_chunk, tail_w) = rest_w.split_at_mut(take);
                let (cb_chunk, tail_cb) = rest_cb.split_at_mut(r);
                rest_w = tail_w;
                rest_cb = tail_cb;
                let sub_u = &u_buf[start..start + take];
                let sub_c = &c_slice[start * r..(start + take) * r];
                s.spawn(move || {
                    cb_chunk.fill(0.0);
                    for i in 0..take {
                        let wi = (sub_u[i] - l_val).exp();
                        w_chunk[i] = wi;
                        let row = &sub_c[i * r..(i + 1) * r];
                        axpy_unrolled4(cb_chunk, wi, row);
                    }
                });
                start += take;
            }
        });
        c_bar.fill(0.0);
        for t in 0..active_threads {
            axpy_unrolled4(c_bar, 1.0, &thread_cbar_scratch[t * r..(t + 1) * r]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dual_objective_and_weights_into(
    c_tilde: &Matrix,
    log_q: &[f64],
    z_tilde: &[f64],
    u_buf: &mut [f64],
    weights: &mut [f64],
    c_bar: &mut [f64],
    thread_cbar_scratch: &mut Vec<f64>,
) -> Result<f64> {
    let n = c_tilde.nrows();
    let r = c_tilde.ncols();
    let c_slice = c_tilde.as_slice();
    let n_threads = worker_count(n, 4096);

    let (u_max, sum_exp) = if n_threads == 1 {
        let mut local_max = f64::NEG_INFINITY;
        for i in 0..n {
            let row = &c_slice[i * r..(i + 1) * r];
            let ui = log_q[i] - dot_unrolled4(row, z_tilde);
            if ui.is_nan() {
                return Err(IpwError::NonFiniteValue {
                    context: "ebal::eval_dual u_i".to_string(),
                    index: Some(i),
                });
            }
            if ui > local_max {
                local_max = ui;
            }
            u_buf[i] = ui;
        }
        let mut exp_acc = NeumaierAccumulator::new();
        for &ui in u_buf.iter().take(n) {
            exp_acc.add((ui - local_max).exp());
        }
        (local_max, exp_acc.finish())
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let max_parts: Vec<Result<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rest_u = &mut u_buf[..n];
            let mut start = 0usize;
            while start < n && !rest_u.is_empty() {
                let take = chunk_rows.min(rest_u.len());
                let (u_chunk, tail) = rest_u.split_at_mut(take);
                rest_u = tail;
                let sub_c = &c_slice[start * r..(start + take) * r];
                let sub_lq = &log_q[start..start + take];
                handles.push(s.spawn(move || -> Result<f64> {
                    let mut lm = f64::NEG_INFINITY;
                    for i in 0..take {
                        let row = &sub_c[i * r..(i + 1) * r];
                        let ui = sub_lq[i] - dot_unrolled4(row, z_tilde);
                        if ui.is_nan() {
                            return Err(IpwError::NonFiniteValue {
                                context: "ebal::eval_dual u_i".to_string(),
                                index: Some(start + i),
                            });
                        }
                        if ui > lm {
                            lm = ui;
                        }
                        u_chunk[i] = ui;
                    }
                    Ok(lm)
                }));
                start += take;
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in ebal::eval_dual".to_string(),
                    })),
                }
            }
            out
        });
        let mut global_max = f64::NEG_INFINITY;
        for res in max_parts {
            let lm = res?;
            if lm > global_max {
                global_max = lm;
            }
        }
        let exp_parts: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let sub_u = &u_buf[start..end];
                handles.push(s.spawn(move || {
                    let mut acc = NeumaierAccumulator::new();
                    for &ui in sub_u {
                        acc.add((ui - global_max).exp());
                    }
                    acc.finish()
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
        (global_max, neumaier_sum(&exp_parts))
    };

    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(IpwError::ConvexHullInfeasible {
            max_imbalance: f64::INFINITY,
        });
    }
    let l_val = u_max + sum_exp.ln();
    compute_weights_and_cbar_from_u_into(
        c_tilde,
        u_buf,
        l_val,
        weights,
        c_bar,
        thread_cbar_scratch,
    );
    Ok(l_val)
}

fn eval_dual_objective_only_into(
    c_tilde: &Matrix,
    log_q: &[f64],
    z_tilde: &[f64],
    u_buf: &mut [f64],
) -> f64 {
    let n = c_tilde.nrows();
    let r = c_tilde.ncols();
    let c_slice = c_tilde.as_slice();
    let n_threads = worker_count(n, 4096);

    if n_threads == 1 {
        let mut u_max = f64::NEG_INFINITY;
        for i in 0..n {
            let row = &c_slice[i * r..(i + 1) * r];
            let ui = log_q[i] - dot_unrolled4(row, z_tilde);
            if ui > u_max {
                u_max = ui;
            }
            u_buf[i] = ui;
        }
        if !u_max.is_finite() {
            return f64::INFINITY;
        }
        let mut exp_acc = NeumaierAccumulator::new();
        for &ui in u_buf.iter().take(n) {
            exp_acc.add((ui - u_max).exp());
        }
        let sum_exp = exp_acc.finish();
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            f64::INFINITY
        } else {
            u_max + sum_exp.ln()
        }
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let max_parts: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rest_u = &mut u_buf[..n];
            let mut start = 0usize;
            while start < n && !rest_u.is_empty() {
                let take = chunk_rows.min(rest_u.len());
                let (u_chunk, tail) = rest_u.split_at_mut(take);
                rest_u = tail;
                let sub_c = &c_slice[start * r..(start + take) * r];
                let sub_lq = &log_q[start..start + take];
                handles.push(s.spawn(move || {
                    let mut lm = f64::NEG_INFINITY;
                    for i in 0..take {
                        let row = &sub_c[i * r..(i + 1) * r];
                        let ui = sub_lq[i] - dot_unrolled4(row, z_tilde);
                        if ui > lm {
                            lm = ui;
                        }
                        u_chunk[i] = ui;
                    }
                    lm
                }));
                start += take;
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });
        let u_max = max_parts.into_iter().fold(f64::NEG_INFINITY, f64::max);
        if !u_max.is_finite() {
            return f64::INFINITY;
        }
        let exp_parts: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let sub_u = &u_buf[start..end];
                handles.push(s.spawn(move || {
                    let mut acc = NeumaierAccumulator::new();
                    for &ui in sub_u {
                        acc.add((ui - u_max).exp());
                    }
                    acc.finish()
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
        let sum_exp = neumaier_sum(&exp_parts);
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            f64::INFINITY
        } else {
            u_max + sum_exp.ln()
        }
    }
}

fn weighted_cov_hessian_chunk_into(
    c_slice: &[f64],
    weights: &[f64],
    c_bar: &[f64],
    r: usize,
    diff: &mut [f64],
    acc: &mut [f64],
) {
    acc.fill(0.0);
    for (i, &w) in weights.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let row = &c_slice[i * r..(i + 1) * r];
        for j in 0..r {
            diff[j] = row[j] - c_bar[j];
        }
        let mut idx = 0usize;
        for a in 0..r {
            let len = r - a;
            let wa = w * diff[a];
            if wa != 0.0 {
                axpy_unrolled4(&mut acc[idx..idx + len], wa, &diff[a..r]);
            }
            idx += len;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_dual_hessian_into(
    c_tilde: &Matrix,
    weights: &[f64],
    c_bar: &[f64],
    diff_buf: &mut [f64],
    tri_buf: &mut [f64],
    thread_diff_scratch: &mut Vec<f64>,
    thread_tri_scratch: &mut Vec<f64>,
    hess_out: &mut Matrix,
) {
    let n = c_tilde.nrows();
    let r = c_tilde.ncols();
    let c_slice = c_tilde.as_slice();
    let n_threads = worker_count(n, 2048);
    let tri_len = r * (r + 1) / 2;

    if n_threads == 1 {
        weighted_cov_hessian_chunk_into(c_slice, weights, c_bar, r, diff_buf, tri_buf);
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let need_diff = active_threads * r;
        let need_tri = active_threads * tri_len;
        if thread_diff_scratch.len() < need_diff {
            thread_diff_scratch.resize(need_diff, 0.0);
        }
        if thread_tri_scratch.len() < need_tri {
            thread_tri_scratch.resize(need_tri, 0.0);
        }
        thread::scope(|s| {
            let mut rest_diff = &mut thread_diff_scratch[..need_diff];
            let mut rest_tri = &mut thread_tri_scratch[..need_tri];
            for t in 0..active_threads {
                let start = t * chunk_rows;
                let end = (start + chunk_rows).min(n);
                let (d_slot, tail_d) = rest_diff.split_at_mut(r);
                let (t_slot, tail_t) = rest_tri.split_at_mut(tri_len);
                rest_diff = tail_d;
                rest_tri = tail_t;
                let sub_c = &c_slice[start * r..end * r];
                let sub_w = &weights[start..end];
                s.spawn(move || {
                    weighted_cov_hessian_chunk_into(sub_c, sub_w, c_bar, r, d_slot, t_slot);
                });
            }
        });
        tri_buf.fill(0.0);
        for t in 0..active_threads {
            axpy_unrolled4(
                tri_buf,
                1.0,
                &thread_tri_scratch[t * tri_len..(t + 1) * tri_len],
            );
        }
    }

    let h_slice = hess_out.as_mut_slice();
    let mut idx = 0usize;
    for a in 0..r {
        for b in a..r {
            let val = tri_buf[idx];
            idx += 1;
            h_slice[a * r + b] = val;
            h_slice[b * r + a] = val;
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

/// Internal dual solver returning `(DualSolveResult, retained_original_column_indices)`.
fn solve_entropy_dual_internal(
    source_constraints: &Matrix,
    target_moments: &[f64],
    base_weights: Option<&[f64]>,
    config: &EntropyBalanceConfig,
) -> Result<(DualSolveResult, Vec<usize>)> {
    validate_ebal_config(config)?;

    let n_s = source_constraints.nrows();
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
    for (idx, &v) in source_constraints.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "ebal::solve_entropy_dual source_constraints".to_string(),
                index: Some(idx),
            });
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
    let q: Vec<f64> = match base_weights {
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
            bw.iter().map(|&w| w / sum_bw).collect()
        }
        None => vec![1.0 / (n_s as f64); n_s],
    };
    let log_q: Vec<f64> = q.iter().map(|&qi| qi.ln()).collect();

    // Step 1: Identify non-constant columns & check constant-column feasibility via row-major passes.
    let src_slice = source_constraints.as_slice();
    let mut mean_accs = vec![NeumaierAccumulator::new(); r_raw];
    let nf = n_s as f64;
    for i in 0..n_s {
        let row = &src_slice[i * r_raw..(i + 1) * r_raw];
        for (acc, &v) in mean_accs.iter_mut().zip(row.iter()) {
            acc.add(v);
        }
    }
    let raw_means: Vec<f64> = mean_accs.into_iter().map(|a| a.finish() / nf).collect();

    let mut sq_accs = vec![NeumaierAccumulator::new(); r_raw];
    for i in 0..n_s {
        let row = &src_slice[i * r_raw..(i + 1) * r_raw];
        for ((acc, &v), &mj) in sq_accs.iter_mut().zip(row.iter()).zip(raw_means.iter()) {
            let d = v - mj;
            acc.add(d * d);
        }
    }
    let raw_sds: Vec<f64> = sq_accs
        .into_iter()
        .map(|a| (a.finish() / nf).sqrt())
        .collect();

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

    // Center by source mean & scale by source SD before pivoted QR so affine
    // dependencies with the normalization constraint sum(w) = 1 are pruned cleanly.
    let n_nc = non_const_cols.len();
    let mut centered_nc_data = Vec::with_capacity(n_s * n_nc);
    for i in 0..n_s {
        let row = &src_slice[i * r_raw..(i + 1) * r_raw];
        for &orig_j in &non_const_cols {
            centered_nc_data.push((row[orig_j] - raw_means[orig_j]) / raw_sds[orig_j]);
        }
    }
    let centered_nc = Matrix::from_vec(n_s, n_nc, centered_nc_data)?;
    let indep_local = independent_columns_qr(&centered_nc, config.collinearity_tol)?;
    let retained_cols: Vec<usize> = indep_local.iter().map(|&pos| non_const_cols[pos]).collect();
    let r = retained_cols.len();
    let dropped_collinear = r_raw - r;

    if r == 0 {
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

    // Step 2: Build target-centered standardized matrix C_tilde (n_s x r) in row-major order.
    let scales: Vec<f64> = retained_cols.iter().map(|&j| raw_sds[j]).collect();
    let targets_ret: Vec<f64> = retained_cols.iter().map(|&j| target_moments[j]).collect();
    let mut c_tilde_data = Vec::with_capacity(n_s * r);
    for i in 0..n_s {
        let row = &src_slice[i * r_raw..(i + 1) * r_raw];
        for (l, &orig_j) in retained_cols.iter().enumerate() {
            c_tilde_data.push((row[orig_j] - targets_ret[l]) / scales[l]);
        }
    }
    let c_tilde = Matrix::from_vec(n_s, r, c_tilde_data)?;

    // Step 3: Unconstrained Dual Newton-Raphson on Z_tilde in R^r with zero-allocation workspace reuse.
    let mut z_tilde = vec![0.0_f64; r];
    let mut u_buf = vec![0.0_f64; n_s];
    let mut weights = vec![0.0_f64; n_s];
    let mut c_bar = vec![0.0_f64; r];
    let mut z_cand = vec![0.0_f64; r];
    let mut diff_buf = vec![0.0_f64; r];
    let mut tri_buf = vec![0.0_f64; r * (r + 1) / 2];
    let mut thread_cbar_scratch = Vec::new();
    let mut thread_diff_scratch = Vec::new();
    let mut thread_tri_scratch = Vec::new();
    let mut hess = Matrix::zeros(r, r);

    let mut l_val = eval_dual_objective_and_weights_into(
        &c_tilde,
        &log_q,
        &z_tilde,
        &mut u_buf,
        &mut weights,
        &mut c_bar,
        &mut thread_cbar_scratch,
    )?;
    let mut g_inf = inf_norm(&c_bar);
    let mut iterations = 0usize;
    let mut converged = g_inf <= config.tolerance;

    if !converged {
        for iter in 1..=config.max_iter {
            iterations = iter;
            compute_dual_hessian_into(
                &c_tilde,
                &weights,
                &c_bar,
                &mut diff_buf,
                &mut tri_buf,
                &mut thread_diff_scratch,
                &mut thread_tri_scratch,
                &mut hess,
            );
            // Gradient is g = -c_bar, so Newton step solves H * delta = -g = c_bar.
            let delta = match solve_spd_robust(&hess, &c_bar) {
                Ok(d) => d,
                Err(_) => {
                    return Err(IpwError::ConvexHullInfeasible {
                        max_imbalance: g_inf,
                    });
                }
            };

            // Directional derivative g^T delta = -c_bar^T delta (must be < 0 for descent).
            let dir_deriv = -dot(&c_bar, &delta)?;
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                return Err(IpwError::ConvexHullInfeasible {
                    max_imbalance: g_inf,
                });
            }

            // Armijo backtracking line search reusing `z_cand` and `u_buf`.
            // Upon acceptance, `u_buf` already holds `log_q - C_tilde * z_cand` and `l_accepted`
            // holds `L(z_cand)`, avoiding a second O(n_s * r) pass over `c_tilde`.
            // Allow 16-ULP roundoff tolerance on tiny final Newton steps so floating-point
            // quantization in large log-sum-exp sums never triggers false infeasibility.
            let mut alpha = 1.0_f64;
            let c1 = 1e-4_f64;
            let step_inf = inf_norm(&delta);
            let l_eps = 16.0 * f64::EPSILON * (1.0 + l_val.abs());
            let mut l_accepted = f64::NAN;
            let mut accepted = false;
            for ls in 0..45 {
                z_cand.copy_from_slice(&z_tilde);
                axpy_unrolled4(&mut z_cand, alpha, &delta);
                let l_cand = eval_dual_objective_only_into(&c_tilde, &log_q, &z_cand, &mut u_buf);
                if l_cand.is_finite()
                    && (l_cand <= l_val + c1 * alpha * dir_deriv
                        || (ls == 0 && step_inf <= 1e-6 && l_cand <= l_val + l_eps))
                {
                    l_accepted = l_cand;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                // Retry full Newton step if objective change is within ULP noise and strictly reduces ||g||_inf.
                z_cand.copy_from_slice(&z_tilde);
                axpy_unrolled4(&mut z_cand, 1.0, &delta);
                let l_cand = eval_dual_objective_only_into(&c_tilde, &log_q, &z_cand, &mut u_buf);
                if l_cand.is_finite() && l_cand <= l_val + l_eps {
                    l_accepted = l_cand;
                    accepted = true;
                }
            }
            if !accepted {
                return Err(IpwError::ConvexHullInfeasible {
                    max_imbalance: g_inf,
                });
            }

            z_tilde.copy_from_slice(&z_cand);
            l_val = l_accepted;
            compute_weights_and_cbar_from_u_into(
                &c_tilde,
                &u_buf,
                l_val,
                &mut weights,
                &mut c_bar,
                &mut thread_cbar_scratch,
            );
            g_inf = inf_norm(&c_bar);

            if g_inf <= config.tolerance {
                converged = true;
                break;
            }

            let max_z = inf_norm(&z_tilde);
            let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
            if max_z > 500.0 || max_w > 1.0 - 1e-12 {
                return Err(IpwError::ConvexHullInfeasible {
                    max_imbalance: g_inf,
                });
            }
        }
    }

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

    // KL(w* || q) = sum_i w_i* (-c_tilde_i^T z_tilde - L(z_tilde)) = -c_bar^T z_tilde - L(z_tilde).
    let kl_divergence = (-dot(&c_bar, &z_tilde)? - l_val).max(0.0);

    // Check raw imbalance across every original column in a single row-major compensated pass.
    let mut wmean_accs = vec![NeumaierAccumulator::new(); r_raw];
    for (i, &wi) in weights.iter().enumerate().take(n_s) {
        let row = &src_slice[i * r_raw..(i + 1) * r_raw];
        for (acc, &cij) in wmean_accs.iter_mut().zip(row.iter()) {
            acc.add(wi * cij);
        }
    }
    let mut max_raw_imbalance = 0.0_f64;
    for (j, acc) in wmean_accs.into_iter().enumerate() {
        let wmean = acc.finish();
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
    let (res, _) =
        solve_entropy_dual_internal(source_constraints, target_moments, base_weights, config)?;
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

fn extract_rows_all_cols(mat: &Matrix, rows: &[usize]) -> Result<Matrix> {
    let nr = rows.len();
    let nc = mat.ncols();
    let mut data = Vec::with_capacity(nr * nc);
    for &r in rows {
        data.extend_from_slice(mat.row(r)?);
    }
    Matrix::from_vec(nr, nc, data)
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
    let design_arm = build_intercept_design(moments_all, arm_indices, retained_cols)?;
    let y_centered: Vec<f64> = arm_indices.iter().map(|&i| y_all[i] - mu_arm).collect();
    let gamma = match qr_ols(&design_arm, &y_centered, Some(arm_weights)) {
        Ok(g) => g,
        Err(_) => {
            // Ridge-stabilized weighted normal equations fallback when extreme higher-moment
            // weights drive numerical rank below k.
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
    let is_identity_cols =
        retained_cols.len() == m_cols && retained_cols.iter().enumerate().all(|(idx, &c)| idx == c);
    if is_identity_cols {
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

    let moments_all = expand_moments(data.x(), config.moment_order)?;

    let mut w_treated = vec![0.0_f64; n];
    let mut w_control = vec![0.0_f64; n];

    let (treated_dual, control_dual, ret_t_cols, ret_c_cols, wt_arm, wc_arm) = match config.estimand
    {
        Estimand::Att => {
            let wt_norm = normalize_subset_weights(bw, &treated_idx);
            let target_m = weighted_column_means(&moments_all, &treated_idx, &wt_norm)?;
            let c_ctrl = extract_rows_all_cols(&moments_all, &control_idx)?;
            let ctrl_bw: Option<Vec<f64>> = bw.map(|w| control_idx.iter().map(|&i| w[i]).collect());
            let (dual_c, ret_c) =
                solve_entropy_dual_internal(&c_ctrl, &target_m, ctrl_bw.as_deref(), config)?;
            let wc_norm = dual_c.weights.clone();
            (None, Some(dual_c), Vec::new(), ret_c, wt_norm, wc_norm)
        }
        Estimand::Atc => {
            let wc_norm = normalize_subset_weights(bw, &control_idx);
            let target_m = weighted_column_means(&moments_all, &control_idx, &wc_norm)?;
            let c_trt = extract_rows_all_cols(&moments_all, &treated_idx)?;
            let trt_bw: Option<Vec<f64>> = bw.map(|w| treated_idx.iter().map(|&i| w[i]).collect());
            let (dual_t, ret_t) =
                solve_entropy_dual_internal(&c_trt, &target_m, trt_bw.as_deref(), config)?;
            let wt_norm = dual_t.weights.clone();
            (Some(dual_t), None, ret_t, Vec::new(), wt_norm, wc_norm)
        }
        Estimand::Ate => {
            let w_all_norm = normalize_subset_weights(bw, &all_idx);
            let target_m = weighted_column_means(&moments_all, &all_idx, &w_all_norm)?;
            let c_trt = extract_rows_all_cols(&moments_all, &treated_idx)?;
            let c_ctrl = extract_rows_all_cols(&moments_all, &control_idx)?;
            let trt_bw: Option<Vec<f64>> = bw.map(|w| treated_idx.iter().map(|&i| w[i]).collect());
            let ctrl_bw: Option<Vec<f64>> = bw.map(|w| control_idx.iter().map(|&i| w[i]).collect());
            let (dual_t, ret_t) =
                solve_entropy_dual_internal(&c_trt, &target_m, trt_bw.as_deref(), config)?;
            let (dual_c, ret_c) =
                solve_entropy_dual_internal(&c_ctrl, &target_m, ctrl_bw.as_deref(), config)?;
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
                &moments_all,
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
                &moments_all,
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
                &moments_all,
                &ret_t_cols,
                &treated_idx,
                &wt_arm,
                y,
                mu1,
            )?;
            let proj0 = fit_zhao_percival_projection(
                &moments_all,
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
