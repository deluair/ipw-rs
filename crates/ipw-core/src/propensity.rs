//! Logistic regression Maximum Likelihood Estimation (MLE) for propensity scores
//! with exact analytic gradient, observed Fisher information Hessian, Armijo
//! backtracking line search, quasi-complete separation detection, and Crump (2009)
//! optimal overlap trimming.

use std::sync::{Condvar, Mutex};
use std::thread;

use crate::data::ObservationalData;
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, cholesky_decompose_into, cholesky_inverse, dot, dot_unrolled4,
    gram_accumulate_row_tile, gram_chunk_with_sq_into, lu_inverse, neumaier_sum,
    solve_spd_robust_into, weighted_gram_into_reusable, worker_count, Matrix, NeumaierAccumulator,
    SpdSolveScratch,
};
use crate::stats::{log1p_exp, logit, normal_two_sided_p, roc_auc, sigmoid};

/// Policy for handling extreme propensity scores near 0 or 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TrimPolicy {
    /// Use exact unmodified propensity scores (default for exact parity).
    #[default]
    None,
    /// Winsorize/clip propensity scores to `[min, max]` with $0 < \text{min} < \text{max} < 1$.
    Clip {
        /// Lower propensity score bound.
        min: f64,
        /// Upper propensity score bound.
        max: f64,
    },
    /// Drop observations with propensity score outside `[min, max]`.
    Drop {
        /// Lower propensity score bound.
        min: f64,
        /// Upper propensity score bound.
        max: f64,
    },
    /// Optimal symmetric trimming $[\alpha^*, 1 - \alpha^*]$ of Crump, Hotz, Imbens & Mitnik (2009).
    CrumpOptimal,
}

/// Configuration for the analytic-Hessian logistic MLE solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticConfig {
    /// Whether to prepend an unpenalized intercept column of ones (default `true`).
    pub include_intercept: bool,
    /// Optional $L_2$ ridge penalty $\lambda \ge 0$ applied to non-intercept slopes (default `0.0`).
    pub ridge_lambda: f64,
    /// Maximum Newton-Raphson iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance on $\|\alpha \Delta\beta\|_\infty$ (default `1e-12`).
    pub step_tol: f64,
    /// Convergence tolerance on score infinity-norm $\|g(\beta)\|_\infty$ (default `1e-11`).
    pub grad_tol: f64,
    /// Relative log-likelihood change tolerance (default `1e-13`).
    pub rel_ll_tol: f64,
    /// Significance level $\alpha$ for Wald confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for LogisticConfig {
    fn default() -> Self {
        Self {
            include_intercept: true,
            ridge_lambda: 0.0,
            max_iter: 100,
            step_tol: 1e-12,
            grad_tol: 1e-11,
            rel_ll_tol: 1e-13,
            alpha: 0.05,
        }
    }
}

/// Fitted logistic propensity score model and full MLE/sandwich diagnostics.
#[derive(Debug, Clone)]
pub struct PropensityModel {
    /// Estimated log-odds coefficients $\hat{\beta} \in \mathbb{R}^k$.
    pub coefficients: Vec<f64>,
    /// Parameter names corresponding to `coefficients`.
    pub parameter_names: Vec<String>,
    /// Model-based (inverse Fisher information) standard errors $\operatorname{SE}_{\text{MLE}}(\hat{\beta})$.
    pub se_mle: Vec<f64>,
    /// Huber-White (HC0) sandwich standard errors $\operatorname{SE}_{\text{HC0}}(\hat{\beta})$.
    pub se_hc0: Vec<f64>,
    /// Wald $z$-statistics $\hat{\beta}_j / \operatorname{SE}_{\text{MLE}, j}$.
    pub z_stats: Vec<f64>,
    /// Two-sided normal $p$-values for `z_stats`.
    pub p_values: Vec<f64>,
    /// Model-based covariance matrix $I(\hat{\beta})^{-1} \in \mathbb{R}^{k \times k}$.
    pub cov_mle: Matrix,
    /// Huber-White (HC0) sandwich covariance matrix $\in \mathbb{R}^{k \times k}$.
    pub cov_hc0: Matrix,
    /// Observed Fisher information matrix $I(\hat{\beta}) = \tilde{X}^\top \hat{W} \tilde{X} + \lambda P$.
    pub fisher_info: Matrix,
    /// Fitted linear predictor $\hat{\eta}_i = \tilde{x}_i^\top \hat{\beta}$ for $i = 1, \dots, N$.
    pub linear_predictor: Vec<f64>,
    /// Fitted propensity scores $\hat{e}_i = \sigma(\hat{\eta}_i) \in (0, 1)$.
    pub propensity_scores: Vec<f64>,
    /// Maximized (unpenalized) log-likelihood $\ell(\hat{\beta})$.
    pub log_likelihood: f64,
    /// Null (intercept-only) log-likelihood $\ell_0$.
    pub null_log_likelihood: f64,
    /// McFadden pseudo-$R^2 = 1 - \ell(\hat{\beta}) / \ell_0$.
    pub mcfadden_r2: f64,
    /// Akaike Information Criterion $-2\ell(\hat{\beta}) + 2k$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell(\hat{\beta}) + k \ln N$.
    pub bic: f64,
    /// Residual deviance $-2\ell(\hat{\beta})$.
    pub deviance: f64,
    /// Mean squared prediction error $\frac{1}{N}\sum_i (D_i - \hat{e}_i)^2$.
    pub brier_score: f64,
    /// Concordance statistic (ROC AUC) with exact mid-rank tie handling.
    pub roc_auc: f64,
    /// Number of Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Final score infinity-norm $\|g(\hat{\beta})\|_\infty$.
    pub grad_inf_norm: f64,
    /// Whether an intercept column was included.
    pub include_intercept: bool,
    /// $L_2$ ridge penalty used during estimation.
    pub ridge_lambda: f64,
}

fn validate_logistic_config(config: &LogisticConfig) -> Result<()> {
    if !config.ridge_lambda.is_finite() || config.ridge_lambda < 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "ridge_lambda".to_string(),
            detail: format!("must be finite and >= 0, got {}", config.ridge_lambda),
        });
    }
    if config.max_iter == 0 {
        return Err(IpwError::InvalidParameter {
            name: "max_iter".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if !config.step_tol.is_finite() || config.step_tol <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "step_tol".to_string(),
            detail: format!("must be finite and > 0, got {}", config.step_tol),
        });
    }
    if !config.grad_tol.is_finite() || config.grad_tol <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "grad_tol".to_string(),
            detail: format!("must be finite and > 0, got {}", config.grad_tol),
        });
    }
    if !config.rel_ll_tol.is_finite() || config.rel_ll_tol <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "rel_ll_tol".to_string(),
            detail: format!("must be finite and > 0, got {}", config.rel_ll_tol),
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

fn ridge_penalty_term(beta: &[f64], lambda: f64, include_intercept: bool) -> f64 {
    if lambda == 0.0 {
        return 0.0;
    }
    let start = if include_intercept { 1 } else { 0 };
    let mut sum_sq = 0.0_f64;
    for &b in &beta[start..] {
        sum_sq += b * b;
    }
    0.5 * lambda * sum_sq
}

/// Pre-allocated workspace for zero-allocation Newton-Raphson iterations in logistic MLE.
struct LogisticSolverScratch {
    eta: Vec<f64>,
    probs: Vec<f64>,
    w_buf: Vec<f64>,
    eta_cand: Vec<f64>,
    probs_cand: Vec<f64>,
    w_cand: Vec<f64>,
    grad: Vec<f64>,
    grad_cand: Vec<f64>,
    beta_cand: Vec<f64>,
    delta: Vec<f64>,
    tri_buf: Vec<f64>,
    thread_tri_buf: Vec<f64>,
    thread_grad_buf: Vec<f64>,
    thread_ll_buf: Vec<f64>,
    fisher: Matrix,
    spd_scratch: SpdSolveScratch,
}

impl LogisticSolverScratch {
    fn new(n: usize, k: usize) -> Self {
        Self {
            eta: vec![0.0_f64; n],
            probs: vec![0.0_f64; n],
            w_buf: vec![0.0_f64; n],
            eta_cand: vec![0.0_f64; n],
            probs_cand: vec![0.0_f64; n],
            w_cand: vec![0.0_f64; n],
            grad: vec![0.0_f64; k],
            grad_cand: vec![0.0_f64; k],
            beta_cand: vec![0.0_f64; k],
            delta: vec![0.0_f64; k],
            tri_buf: vec![0.0_f64; k * (k + 1) / 2],
            thread_tri_buf: Vec::new(),
            thread_grad_buf: Vec::new(),
            thread_ll_buf: Vec::new(),
            fisher: Matrix::zeros(k, k),
            spd_scratch: SpdSolveScratch::new(k),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_logistic_state_grad_fisher_chunk(
    x_sub: &[f64],
    y_sub: &[u8],
    beta: &[f64],
    k: usize,
    eta_sub: &mut [f64],
    probs_sub: &mut [f64],
    w_sub: &mut [f64],
    grad_out: &mut [f64],
    sq_buf: &mut [f64],
    tri_out: &mut [f64],
    build_fisher: bool,
) -> f64 {
    grad_out.fill(0.0);
    let sq_len = k * k;
    let use_fused_gram = build_fisher && k <= 64;
    if use_fused_gram {
        sq_buf[..sq_len].fill(0.0);
    }
    let mut ll = NeumaierAccumulator::new();
    for i in 0..y_sub.len() {
        let row = &x_sub[i * k..(i + 1) * k];
        let lin = dot_unrolled4(row, beta);
        let (p, softplus) = if lin >= 0.0 {
            let e = (-lin).exp();
            (1.0 / (1.0 + e), lin + e.ln_1p())
        } else {
            let e = lin.exp();
            (e / (1.0 + e), e.ln_1p())
        };
        let yi = y_sub[i] as f64;
        ll.add(yi * lin - softplus);
        eta_sub[i] = lin;
        probs_sub[i] = p;
        let wi = p * (1.0 - p);
        w_sub[i] = wi;
        axpy_unrolled4(grad_out, yi - p, row);
        if use_fused_gram && wi != 0.0 {
            gram_accumulate_row_tile(row, wi, k, &mut sq_buf[..sq_len], 0, k, k);
        }
    }
    if build_fisher {
        if use_fused_gram {
            let mut idx = 0usize;
            for a in 0..k {
                let len = k - a;
                tri_out[idx..idx + len].copy_from_slice(&sq_buf[a * k + a..(a + 1) * k]);
                idx += len;
            }
        } else {
            gram_chunk_with_sq_into(x_sub, w_sub, k, sq_buf, tri_out);
        }
    }
    ll.finish()
}

fn eval_logistic_meat_chunk(
    x_sub: &[f64],
    y_sub: &[u8],
    probs_sub: &[f64],
    w_sub: &mut [f64],
    k: usize,
    sq_buf: &mut [f64],
    tri_out: &mut [f64],
) -> f64 {
    let sq_len = k * k;
    let use_fused = k <= 64;
    if use_fused {
        sq_buf[..sq_len].fill(0.0);
    }
    let mut brier = NeumaierAccumulator::new();
    for i in 0..y_sub.len() {
        let r = (y_sub[i] as f64) - probs_sub[i];
        let r2 = r * r;
        w_sub[i] = r2;
        brier.add(r2);
        if use_fused && r2 != 0.0 {
            let row = &x_sub[i * k..(i + 1) * k];
            gram_accumulate_row_tile(row, r2, k, &mut sq_buf[..sq_len], 0, k, k);
        }
    }
    if use_fused {
        let mut idx = 0usize;
        for a in 0..k {
            let len = k - a;
            tri_out[idx..idx + len].copy_from_slice(&sq_buf[a * k + a..(a + 1) * k]);
            idx += len;
        }
    } else {
        gram_chunk_with_sq_into(x_sub, w_sub, k, sq_buf, tri_out);
    }
    brier.finish()
}

#[derive(Clone, Copy)]
enum LogitCmd {
    Idle,
    EvalStateGradFisher { use_cand: bool, build_fisher: bool },
    EvalLlOnly,
    EvalMeat,
    Done,
}

struct LogitPoolShared {
    generation: usize,
    done_count: usize,
    cmd: LogitCmd,
    beta: Vec<f64>,
    chunk_ll: Vec<f64>,
    chunk_grad: Vec<Vec<f64>>,
    chunk_tri: Vec<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn eval_logistic_state_grad_chunk(
    x_sub: &[f64],
    y_sub: &[u8],
    beta: &[f64],
    k: usize,
    eta_sub: &mut [f64],
    probs_sub: &mut [f64],
    w_sub: &mut [f64],
    grad_out: &mut [f64],
) -> f64 {
    let mut sq = Vec::new();
    let mut tri = Vec::new();
    eval_logistic_state_grad_fisher_chunk(
        x_sub, y_sub, beta, k, eta_sub, probs_sub, w_sub, grad_out, &mut sq, &mut tri, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_logistic_state_and_grad_into(
    design: &Matrix,
    y_binary: &[u8],
    beta: &[f64],
    lambda: f64,
    include_intercept: bool,
    eta: &mut [f64],
    probs: &mut [f64],
    w_buf: &mut [f64],
    grad: &mut [f64],
    thread_grad_scratch: &mut Vec<f64>,
    thread_ll_scratch: &mut Vec<f64>,
) -> (f64, f64) {
    let n = design.nrows();
    let k = design.ncols();
    let x_slice = design.as_slice();
    let n_threads = worker_count(n, 4096);

    let ll_unpen = if n_threads == 1 {
        eval_logistic_state_grad_chunk(x_slice, y_binary, beta, k, eta, probs, w_buf, grad)
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let needed_grad = active_threads * k;
        if thread_grad_scratch.len() < needed_grad {
            thread_grad_scratch.resize(needed_grad, 0.0);
        }
        if thread_ll_scratch.len() < active_threads {
            thread_ll_scratch.resize(active_threads, 0.0);
        }
        let ll_slots = &mut thread_ll_scratch[..active_threads];
        {
            let main_take = chunk_rows.min(n);
            let (main_eta, mut rest_eta) = eta.split_at_mut(main_take);
            let (main_probs, mut rest_probs) = probs.split_at_mut(main_take);
            let (main_w, mut rest_w) = w_buf.split_at_mut(main_take);
            let (main_grad, mut rest_grad) = thread_grad_scratch[..needed_grad].split_at_mut(k);
            let (main_ll, mut rest_ll) = ll_slots.split_at_mut(1);
            let main_x = &x_slice[..main_take * k];
            let main_y = &y_binary[..main_take];

            thread::scope(|s| {
                let mut start = main_take;
                while start < n && !rest_eta.is_empty() {
                    let take = chunk_rows.min(rest_eta.len());
                    let (eta_chunk, tail_eta) = rest_eta.split_at_mut(take);
                    let (probs_chunk, tail_probs) = rest_probs.split_at_mut(take);
                    let (w_chunk, tail_w) = rest_w.split_at_mut(take);
                    let (grad_chunk, tail_grad) = rest_grad.split_at_mut(k);
                    let (ll_slot, tail_ll) = rest_ll.split_at_mut(1);
                    rest_eta = tail_eta;
                    rest_probs = tail_probs;
                    rest_w = tail_w;
                    rest_grad = tail_grad;
                    rest_ll = tail_ll;
                    let sub_x = &x_slice[start * k..(start + take) * k];
                    let sub_y = &y_binary[start..start + take];
                    s.spawn(move || {
                        ll_slot[0] = eval_logistic_state_grad_chunk(
                            sub_x,
                            sub_y,
                            beta,
                            k,
                            eta_chunk,
                            probs_chunk,
                            w_chunk,
                            grad_chunk,
                        );
                    });
                    start += take;
                }
                main_ll[0] = eval_logistic_state_grad_chunk(
                    main_x, main_y, beta, k, main_eta, main_probs, main_w, main_grad,
                );
            });
        }
        grad.copy_from_slice(&thread_grad_scratch[..k]);
        for t in 1..active_threads {
            axpy_unrolled4(grad, 1.0, &thread_grad_scratch[t * k..(t + 1) * k]);
        }
        neumaier_sum(ll_slots)
    };

    if lambda > 0.0 {
        let start = if include_intercept { 1 } else { 0 };
        for j in start..k {
            grad[j] -= lambda * beta[j];
        }
    }

    let ll_pen = ll_unpen - ridge_penalty_term(beta, lambda, include_intercept);
    (ll_unpen, ll_pen)
}

fn eval_logistic_ll_chunk(x_sub: &[f64], y_sub: &[u8], beta: &[f64], k: usize) -> f64 {
    let mut ll = NeumaierAccumulator::new();
    for (i, &yi) in y_sub.iter().enumerate() {
        let row = &x_sub[i * k..(i + 1) * k];
        let lin = dot_unrolled4(row, beta);
        ll.add((yi as f64) * lin - log1p_exp(lin));
    }
    ll.finish()
}

#[allow(clippy::too_many_arguments)]
fn build_fisher_info_from_weights_into(
    design: &Matrix,
    w_buf: &[f64],
    lambda: f64,
    include_intercept: bool,
    tri_buf: &mut [f64],
    thread_tri_buf: &mut Vec<f64>,
    fisher_out: &mut Matrix,
) -> Result<()> {
    weighted_gram_into_reusable(design, w_buf, tri_buf, thread_tri_buf, fisher_out)?;
    if lambda > 0.0 {
        let k = fisher_out.ncols();
        let start = if include_intercept { 1 } else { 0 };
        let f_slice = fisher_out.as_mut_slice();
        for j in start..k {
            f_slice[j * k + j] += lambda;
        }
    }
    Ok(())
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

/// Fit a logistic propensity score model to [`ObservationalData`] via Newton-Raphson
/// with exact analytic Hessian and Armijo backtracking line search.
pub fn fit_propensity_logistic(
    data: &ObservationalData,
    config: &LogisticConfig,
) -> Result<PropensityModel> {
    let design = data.design_matrix(config.include_intercept)?;
    let names = data.design_names(config.include_intercept);
    fit_logistic_raw(&design, data.d(), names, config)
}

/// Fit logistic MLE on a raw design matrix $\tilde{X} \in \mathbb{R}^{N \times k}$ and binary response.
///
/// Used directly by propensity estimation and binary-outcome AIPW models.
pub fn fit_logistic_raw(
    design: &Matrix,
    y_binary: &[u8],
    parameter_names: Vec<String>,
    config: &LogisticConfig,
) -> Result<PropensityModel> {
    validate_logistic_config(config)?;

    let n = design.nrows();
    let k = design.ncols();
    if n == 0 || k == 0 {
        return Err(IpwError::EmptyInput {
            context: "propensity::fit_logistic_raw".to_string(),
        });
    }
    if y_binary.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: y_binary.len(),
            context: "propensity::fit_logistic_raw y_binary".to_string(),
        });
    }
    if parameter_names.len() != k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: parameter_names.len(),
            context: "propensity::fit_logistic_raw parameter_names".to_string(),
        });
    }
    if n < k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: n,
            context: "propensity::fit_logistic_raw requires N >= k".to_string(),
        });
    }

    // Parallel zero-division two-pass column statistics + finiteness validation.
    let design_slice = design.as_slice();
    let nf = n as f64;
    let stats_threads = worker_count(n, 8192);
    type ColSumChunk = (bool, Vec<f64>, Vec<f64>);
    let (col_l1, col_mean, col_m2, col_sq, col0_is_ones) = if stats_threads == 1 {
        let mut col_l1 = vec![0.0_f64; k];
        let mut col_sum = vec![0.0_f64; k];
        let mut col_sq = vec![0.0_f64; k];
        let mut col0_is_ones = config.include_intercept;
        for r in 0..n {
            let row = &design_slice[r * k..(r + 1) * k];
            if col0_is_ones && row[0] != 1.0 {
                col0_is_ones = false;
            }
            for j in 0..k {
                let v = row[j];
                if !v.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "propensity::fit_logistic_raw design".to_string(),
                        index: Some(r * k + j),
                    });
                }
                col_l1[j] += v.abs();
                col_sum[j] += v;
                col_sq[j] += v * v;
            }
        }
        let col_mean: Vec<f64> = col_sum.iter().map(|&s| s / nf).collect();
        let mut col_m2 = vec![0.0_f64; k];
        for r in 0..n {
            let row = &design_slice[r * k..(r + 1) * k];
            for j in 0..k {
                let d = row[j] - col_mean[j];
                col_m2[j] += d * d;
            }
        }
        (col_l1, col_mean, col_m2, col_sq, col0_is_ones)
    } else {
        let chunk_rows = n.div_ceil(stats_threads);
        let inc_int = config.include_intercept;
        let parts: Vec<Result<(ColSumChunk, Vec<f64>)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(stats_threads);
            for t in 0..stats_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let nr = end - start;
                let sub = &design_slice[start * k..end * k];
                handles.push(s.spawn(move || -> Result<(ColSumChunk, Vec<f64>)> {
                    let mut l1 = vec![0.0_f64; k];
                    let mut sum = vec![0.0_f64; k];
                    let mut sq = vec![0.0_f64; k];
                    let mut ones = inc_int;
                    for r in 0..nr {
                        let row = &sub[r * k..(r + 1) * k];
                        if ones && row[0] != 1.0 {
                            ones = false;
                        }
                        for j in 0..k {
                            let v = row[j];
                            if !v.is_finite() {
                                return Err(IpwError::NonFiniteValue {
                                    context: "propensity::fit_logistic_raw design".to_string(),
                                    index: Some((start + r) * k + j),
                                });
                            }
                            l1[j] += v.abs();
                            sum[j] += v;
                            sq[j] += v * v;
                        }
                    }
                    Ok(((ones, l1, sum), sq))
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in logistic stats scan".to_string(),
                    })),
                }
            }
            out
        });
        let mut col_l1 = vec![0.0_f64; k];
        let mut col_sum = vec![0.0_f64; k];
        let mut col_sq = vec![0.0_f64; k];
        let mut col0_is_ones = inc_int;
        for res in parts {
            let ((ones, l1, sum), sq) = res?;
            col0_is_ones &= ones;
            axpy_unrolled4(&mut col_l1, 1.0, &l1);
            axpy_unrolled4(&mut col_sum, 1.0, &sum);
            axpy_unrolled4(&mut col_sq, 1.0, &sq);
        }
        let col_mean: Vec<f64> = col_sum.iter().map(|&s| s / nf).collect();
        let mean_ref = &col_mean;
        let m2_parts: Vec<Vec<f64>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(stats_threads);
            for t in 0..stats_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                let nr = end - start;
                let sub = &design_slice[start * k..end * k];
                handles.push(s.spawn(move || {
                    let mut m2 = vec![0.0_f64; k];
                    for r in 0..nr {
                        let row = &sub[r * k..(r + 1) * k];
                        for j in 0..k {
                            let d = row[j] - mean_ref[j];
                            m2[j] += d * d;
                        }
                    }
                    m2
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
        let mut col_m2 = vec![0.0_f64; k];
        for p in m2_parts {
            axpy_unrolled4(&mut col_m2, 1.0, &p);
        }
        (col_l1, col_mean, col_m2, col_sq, col0_is_ones)
    };

    let mut n1 = 0usize;
    for (idx, &yi) in y_binary.iter().enumerate() {
        match yi {
            0 => {}
            1 => n1 += 1,
            other => {
                return Err(IpwError::InvalidTreatment {
                    detail: format!("non-binary response {other} at index {idx}"),
                });
            }
        }
    }
    let n0 = n - n1;
    if n1 == 0 || n0 == 0 {
        return Err(IpwError::InvalidTreatment {
            detail: format!("logistic MLE requires both 0 and 1 outcomes; got N1={n1}, N0={n0}"),
        });
    }

    let p_hat = (n1 as f64) / (n as f64);
    let null_ll = (n1 as f64) * p_hat.ln() + (n0 as f64) * (1.0 - p_hat).ln();

    // Optional exact affine column standardization when unpenalized (ridge_lambda == 0.0)
    // and covariates are poorly scaled/uncentered. Drops cond(H) by orders of magnitude on
    // real-world health covariates (age ~ 80, percentages 0..100, correlated log counts)
    // while preserving the exact MLE beta and covariance via back-transform A.
    let mut shift = vec![0.0_f64; k];
    let mut scale = vec![1.0_f64; k];
    let mut use_precond = false;
    if config.ridge_lambda == 0.0 {
        let start_col = if col0_is_ones { 1 } else { 0 };
        for j in start_col..k {
            if col0_is_ones {
                let mu = col_mean[j];
                let sd = (col_m2[j] / nf).max(0.0).sqrt();
                if sd > 1e-12 && (mu.abs() > 0.1 || !(0.5..=2.0).contains(&sd)) {
                    shift[j] = mu;
                    scale[j] = sd;
                    use_precond = true;
                }
            } else {
                let rms = (col_sq[j] / nf).sqrt();
                if rms > 1e-12 && !(0.5..=2.0).contains(&rms) {
                    scale[j] = rms;
                    use_precond = true;
                }
            }
        }
    }

    let (precond_design, active_col_l1): (Option<Matrix>, Vec<f64>) = if use_precond {
        let mut s_data = vec![0.0_f64; n * k];
        let inv_scale: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
        let p_threads = worker_count(n, 8192);
        let l1 = if p_threads == 1 {
            let mut l1_loc = vec![0.0_f64; k];
            for r in 0..n {
                let src = &design_slice[r * k..(r + 1) * k];
                let dst = &mut s_data[r * k..(r + 1) * k];
                for j in 0..k {
                    let v = (src[j] - shift[j]) * inv_scale[j];
                    dst[j] = v;
                    l1_loc[j] += v.abs();
                }
            }
            l1_loc
        } else {
            let chunk_rows = n.div_ceil(p_threads);
            let active_t = n.div_ceil(chunk_rows);
            let mut l1_parts = vec![0.0_f64; active_t * k];
            let shift_ref = &shift;
            let inv_ref = &inv_scale;
            thread::scope(|s| {
                let mut rest_s = s_data.as_mut_slice();
                let mut rest_l1 = l1_parts.as_mut_slice();
                let mut start = 0usize;
                while start < n && !rest_s.is_empty() {
                    let take = chunk_rows.min(n - start);
                    let (dst_slab, tail_s) = rest_s.split_at_mut(take * k);
                    let (l1_slot, tail_l1) = rest_l1.split_at_mut(k);
                    rest_s = tail_s;
                    rest_l1 = tail_l1;
                    let src_slab = &design_slice[start * k..(start + take) * k];
                    s.spawn(move || {
                        for r in 0..take {
                            let src = &src_slab[r * k..(r + 1) * k];
                            let dst = &mut dst_slab[r * k..(r + 1) * k];
                            for j in 0..k {
                                let v = (src[j] - shift_ref[j]) * inv_ref[j];
                                dst[j] = v;
                                l1_slot[j] += v.abs();
                            }
                        }
                    });
                    start += take;
                }
            });
            let mut l1_tot = l1_parts[..k].to_vec();
            for t in 1..active_t {
                axpy_unrolled4(&mut l1_tot, 1.0, &l1_parts[t * k..(t + 1) * k]);
            }
            l1_tot
        };
        (Some(Matrix::from_vec(n, k, s_data)?), l1)
    } else {
        (None, col_l1)
    };

    let active_design: &Matrix = precond_design.as_ref().unwrap_or(design);
    let scaled_grad_inf = |g: &[f64]| -> f64 {
        let mut m = 0.0_f64;
        for (&gv, &s) in g.iter().zip(active_col_l1.iter()) {
            let v = gv.abs() / s.max(1.0);
            if v > m {
                m = v;
            }
        }
        m
    };

    // Initialization: intercept = logit(p_hat) when column 0 is an intercept of ones.
    let mut beta = vec![0.0_f64; k];
    if col0_is_ones {
        beta[0] = logit(p_hat)?;
    }

    // Pre-allocated Newton-Raphson workspace struct (zero inner-loop heap allocations).
    // Uses a single persistent scoped worker pool with fused state+gradient+Fisher passes
    // to eliminate repeated thread::scope spawns and halve DRAM reads per iteration.
    let mut ws = LogisticSolverScratch::new(n, k);
    let tri_len = k * (k + 1) / 2;
    let sq_len = k * k;
    let fill_fisher_from_tri = |tri: &[f64], fisher_out: &mut Matrix| {
        let f_slice = fisher_out.as_mut_slice();
        let mut idx = 0usize;
        for a in 0..k {
            for b in a..k {
                let v = tri[idx];
                idx += 1;
                f_slice[a * k + b] = v;
                f_slice[b * k + a] = v;
            }
        }
        if config.ridge_lambda > 0.0 {
            let start = if config.include_intercept { 1 } else { 0 };
            for j in start..k {
                f_slice[j * k + j] += config.ridge_lambda;
            }
        }
    };

    let mut ll_unpen = 0.0_f64;
    let mut ll_pen = 0.0_f64;
    let mut grad_inf = 0.0_f64;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut brier_sum = 0.0_f64;
    let mut meat_active = Matrix::zeros(k, k);

    let pool_threads = worker_count(n, 4096);
    let active_slice = active_design.as_slice();
    let solve_res: Result<()> = if pool_threads == 1 {
        let mut sq_loc = vec![0.0_f64; sq_len];
        let eval_fused = |b_vec: &[f64],
                          eta_dst: &mut [f64],
                          p_dst: &mut [f64],
                          w_dst: &mut [f64],
                          g_dst: &mut [f64],
                          tri_dst: &mut [f64],
                          sq_dst: &mut [f64]|
         -> (f64, f64) {
            let llu = eval_logistic_state_grad_fisher_chunk(
                active_slice,
                y_binary,
                b_vec,
                k,
                eta_dst,
                p_dst,
                w_dst,
                g_dst,
                sq_dst,
                tri_dst,
                true,
            );
            if config.ridge_lambda > 0.0 {
                let start = if config.include_intercept { 1 } else { 0 };
                for j in start..k {
                    g_dst[j] -= config.ridge_lambda * b_vec[j];
                }
            }
            (
                llu,
                llu - ridge_penalty_term(b_vec, config.ridge_lambda, config.include_intercept),
            )
        };
        let (llu0, llp0) = eval_fused(
            &beta,
            &mut ws.eta,
            &mut ws.probs,
            &mut ws.w_buf,
            &mut ws.grad,
            &mut ws.tri_buf,
            &mut sq_loc,
        );
        ll_unpen = llu0;
        ll_pen = llp0;
        fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
        grad_inf = inf_norm(&ws.grad);
        converged = grad_inf <= config.grad_tol;

        if !converged {
            for iter in 1..=config.max_iter {
                iterations = iter;
                let max_abs_eta = inf_norm(&ws.eta);
                let max_abs_beta = inf_norm(&beta);
                if solve_spd_robust_into(&ws.fisher, &ws.grad, &mut ws.delta, &mut ws.spd_scratch)
                    .is_err()
                {
                    if config.ridge_lambda == 0.0 && max_abs_eta > 25.0 && iter > 1 {
                        return Err(IpwError::QuasiCompleteSeparation {
                            max_linear_predictor: max_abs_eta,
                        });
                    }
                    return Err(IpwError::SingularMatrix {
                        context: format!(
                            "propensity::fit_logistic_raw Fisher information singular at iter {iter}"
                        ),
                    });
                }
                let newton_step_inf = inf_norm(&ws.delta);
                let dir_deriv = dot(&ws.grad, &ws.delta)?;
                if !dir_deriv.is_finite() || dir_deriv <= 0.0 {
                    if grad_inf <= config.grad_tol
                        || scaled_grad_inf(&ws.grad) <= config.grad_tol.min(1e-12)
                    {
                        converged = true;
                        break;
                    }
                    return Err(IpwError::ConvergenceFailed {
                        algorithm: "logistic_mle".to_string(),
                        iterations: iter,
                        residual: grad_inf,
                    });
                }

                let mut step = 1.0_f64;
                let c1 = 1e-4_f64;
                let prev_ll_pen = ll_pen;
                let ll_eps = 16.0 * f64::EPSILON * (1.0 + ll_pen.abs());
                ws.beta_cand.copy_from_slice(&beta);
                axpy_unrolled4(&mut ws.beta_cand, 1.0, &ws.delta);
                let (ll_u_full, ll_p_full) = eval_fused(
                    &ws.beta_cand,
                    &mut ws.eta_cand,
                    &mut ws.probs_cand,
                    &mut ws.w_cand,
                    &mut ws.grad_cand,
                    &mut ws.tri_buf,
                    &mut sq_loc,
                );
                if ll_p_full.is_finite()
                    && (ll_p_full >= ll_pen + c1 * dir_deriv
                        || (newton_step_inf <= 1e-6 && ll_p_full >= ll_pen - ll_eps))
                {
                    beta.copy_from_slice(&ws.beta_cand);
                    std::mem::swap(&mut ws.eta, &mut ws.eta_cand);
                    std::mem::swap(&mut ws.probs, &mut ws.probs_cand);
                    std::mem::swap(&mut ws.w_buf, &mut ws.w_cand);
                    std::mem::swap(&mut ws.grad, &mut ws.grad_cand);
                    fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
                    ll_unpen = ll_u_full;
                    ll_pen = ll_p_full;
                } else {
                    step = 0.5;
                    let mut accepted = false;
                    for _ in 1..40 {
                        ws.beta_cand.copy_from_slice(&beta);
                        axpy_unrolled4(&mut ws.beta_cand, step, &ws.delta);
                        let ll_u_c =
                            eval_logistic_ll_chunk(active_slice, y_binary, &ws.beta_cand, k);
                        let ll_p_c = ll_u_c
                            - ridge_penalty_term(
                                &ws.beta_cand,
                                config.ridge_lambda,
                                config.include_intercept,
                            );
                        if ll_p_c.is_finite() && ll_p_c >= ll_pen + c1 * step * dir_deriv {
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if !accepted {
                        ws.beta_cand.copy_from_slice(&beta);
                        axpy_unrolled4(&mut ws.beta_cand, step, &ws.delta);
                        let ll_u_c =
                            eval_logistic_ll_chunk(active_slice, y_binary, &ws.beta_cand, k);
                        let ll_p_c = ll_u_c
                            - ridge_penalty_term(
                                &ws.beta_cand,
                                config.ridge_lambda,
                                config.include_intercept,
                            );
                        if !(ll_p_c.is_finite() && ll_p_c >= ll_pen - ll_eps) {
                            if config.ridge_lambda == 0.0
                                && max_abs_eta > 35.0
                                && max_abs_beta > 50.0
                            {
                                return Err(IpwError::QuasiCompleteSeparation {
                                    max_linear_predictor: max_abs_eta,
                                });
                            }
                            return Err(IpwError::ConvergenceFailed {
                                algorithm: "logistic_mle".to_string(),
                                iterations: iter,
                                residual: grad_inf,
                            });
                        }
                    }
                    beta.copy_from_slice(&ws.beta_cand);
                    let (llu, llp) = eval_fused(
                        &beta,
                        &mut ws.eta,
                        &mut ws.probs,
                        &mut ws.w_buf,
                        &mut ws.grad,
                        &mut ws.tri_buf,
                        &mut sq_loc,
                    );
                    fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
                    ll_unpen = llu;
                    ll_pen = llp;
                }

                let step_inf = step * newton_step_inf;
                let rel_newton_step = newton_step_inf / (1.0 + inf_norm(&beta));
                grad_inf = inf_norm(&ws.grad);

                let new_max_eta = inf_norm(&ws.eta);
                let new_max_beta = inf_norm(&beta);
                if config.ridge_lambda == 0.0 && new_max_eta > 30.0 {
                    if (new_max_beta > 50.0 && ll_unpen > -1e-8) || new_max_beta > 200.0 {
                        return Err(IpwError::QuasiCompleteSeparation {
                            max_linear_predictor: new_max_eta,
                        });
                    }
                    if cholesky_decompose_into(&ws.fisher, &mut ws.spd_scratch.l).is_err() {
                        return Err(IpwError::QuasiCompleteSeparation {
                            max_linear_predictor: new_max_eta,
                        });
                    }
                }

                let rel_ll = (ll_pen - prev_ll_pen).abs() / (1.0 + prev_ll_pen.abs());
                let s_grad = scaled_grad_inf(&ws.grad);
                let grad_ok = grad_inf <= config.grad_tol || s_grad <= config.grad_tol.min(1e-12);
                let step_ok = (newton_step_inf <= config.step_tol && step_inf <= config.step_tol)
                    || (rel_newton_step <= config.step_tol && grad_ok)
                    || (rel_newton_step <= 10.0 * config.step_tol && s_grad <= 1e-13);
                if step_ok && grad_ok && rel_ll <= config.rel_ll_tol {
                    converged = true;
                    break;
                }
            }
        }
        if converged {
            brier_sum = eval_logistic_meat_chunk(
                active_slice,
                y_binary,
                &ws.probs,
                &mut ws.w_buf,
                k,
                &mut sq_loc,
                &mut ws.tri_buf,
            );
            let m_slice = meat_active.as_mut_slice();
            let mut idx = 0usize;
            for a in 0..k {
                for b in a..k {
                    let v = ws.tri_buf[idx];
                    idx += 1;
                    m_slice[a * k + b] = v;
                    m_slice[b * k + a] = v;
                }
            }
        }
        Ok(())
    } else {
        let chunk_rows = n.div_ceil(pool_threads);
        let active_threads = n.div_ceil(chunk_rows);
        let shared = (
            Mutex::new(LogitPoolShared {
                generation: 0,
                done_count: 0,
                cmd: LogitCmd::Idle,
                beta: vec![0.0_f64; k],
                chunk_ll: vec![0.0_f64; active_threads],
                chunk_grad: vec![vec![0.0_f64; k]; active_threads],
                chunk_tri: vec![vec![0.0_f64; tri_len]; active_threads],
            }),
            Condvar::new(),
        );
        thread::scope(|s| {
            let main_take = chunk_rows.min(n);
            let (main_eta, mut rest_eta) = ws.eta.split_at_mut(main_take);
            let (main_probs, mut rest_probs) = ws.probs.split_at_mut(main_take);
            let (main_w, mut rest_w) = ws.w_buf.split_at_mut(main_take);
            let (main_eta_c, mut rest_eta_c) = ws.eta_cand.split_at_mut(main_take);
            let (main_probs_c, mut rest_probs_c) = ws.probs_cand.split_at_mut(main_take);
            let (main_w_c, mut rest_w_c) = ws.w_cand.split_at_mut(main_take);
            let main_x = &active_slice[..main_take * k];
            let main_y = &y_binary[..main_take];

            let mut workers = Vec::with_capacity(active_threads.saturating_sub(1));
            let mut start = main_take;
            for tid in 1..active_threads {
                let take = chunk_rows.min(n - start);
                let (e_ch, te) = rest_eta.split_at_mut(take);
                let (p_ch, tp) = rest_probs.split_at_mut(take);
                let (w_ch, tw) = rest_w.split_at_mut(take);
                let (ec_ch, tec) = rest_eta_c.split_at_mut(take);
                let (pc_ch, tpc) = rest_probs_c.split_at_mut(take);
                let (wc_ch, twc) = rest_w_c.split_at_mut(take);
                rest_eta = te;
                rest_probs = tp;
                rest_w = tw;
                rest_eta_c = tec;
                rest_probs_c = tpc;
                rest_w_c = twc;
                let sub_x = &active_slice[start * k..(start + take) * k];
                let sub_y = &y_binary[start..start + take];
                let shared_ref = &shared;
                workers.push(s.spawn(move || {
                    let mut my_gen = 0usize;
                    let mut b_loc = vec![0.0_f64; k];
                    let mut g_loc = vec![0.0_f64; k];
                    let mut sq_loc = vec![0.0_f64; sq_len];
                    let mut tri_loc = vec![0.0_f64; tri_len];
                    let mut swapped = false;
                    loop {
                        let cmd = {
                            let (mtx, cvar) = shared_ref;
                            let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            while st.generation == my_gen {
                                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            my_gen = st.generation;
                            if matches!(
                                st.cmd,
                                LogitCmd::EvalStateGradFisher { .. } | LogitCmd::EvalLlOnly
                            ) {
                                b_loc.copy_from_slice(&st.beta);
                            }
                            st.cmd
                        };
                        match cmd {
                            LogitCmd::Idle => {}
                            LogitCmd::Done => break,
                            LogitCmd::EvalStateGradFisher {
                                use_cand,
                                build_fisher,
                            } => {
                                let (e_dst, p_dst, w_dst) = if use_cand ^ swapped {
                                    (&mut *ec_ch, &mut *pc_ch, &mut *wc_ch)
                                } else {
                                    (&mut *e_ch, &mut *p_ch, &mut *w_ch)
                                };
                                let ll_v = eval_logistic_state_grad_fisher_chunk(
                                    sub_x,
                                    sub_y,
                                    &b_loc,
                                    k,
                                    e_dst,
                                    p_dst,
                                    w_dst,
                                    &mut g_loc,
                                    &mut sq_loc,
                                    &mut tri_loc,
                                    build_fisher,
                                );
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.chunk_ll[tid] = ll_v;
                                st.chunk_grad[tid].copy_from_slice(&g_loc);
                                if build_fisher {
                                    st.chunk_tri[tid].copy_from_slice(&tri_loc);
                                }
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                            LogitCmd::EvalLlOnly => {
                                let ll_v = eval_logistic_ll_chunk(sub_x, sub_y, &b_loc, k);
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.chunk_ll[tid] = ll_v;
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                            LogitCmd::EvalMeat => {
                                let (_, p_cur, w_cur) = if swapped {
                                    (&mut *ec_ch, &mut *pc_ch, &mut *wc_ch)
                                } else {
                                    (&mut *e_ch, &mut *p_ch, &mut *w_ch)
                                };
                                let br = eval_logistic_meat_chunk(
                                    sub_x,
                                    sub_y,
                                    p_cur,
                                    w_cur,
                                    k,
                                    &mut sq_loc,
                                    &mut tri_loc,
                                );
                                let (mtx, cvar) = shared_ref;
                                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                                st.chunk_ll[tid] = br;
                                st.chunk_tri[tid].copy_from_slice(&tri_loc);
                                st.done_count += 1;
                                if st.done_count == active_threads - 1 {
                                    cvar.notify_all();
                                }
                            }
                        }
                        if matches!(cmd, LogitCmd::EvalStateGradFisher { use_cand: true, .. }) {
                            // Master notifies via commit flag? Simpler: track via separate swap command isn't needed if we keep fixed buffers; see note below.
                            swapped = false;
                        }
                    }
                }));
                start += take;
            }

            let mut main_g = vec![0.0_f64; k];
            let mut main_sq = vec![0.0_f64; sq_len];
            let mut main_tri = vec![0.0_f64; tri_len];

            let eval_all = |b_vec: &[f64],
                            use_cand: bool,
                            build_fisher: bool,
                            m_eta: &mut [f64],
                            m_probs: &mut [f64],
                            m_w: &mut [f64],
                            m_g: &mut [f64],
                            m_sq: &mut [f64],
                            m_tri: &mut [f64],
                            g_out: &mut [f64],
                            tri_out: &mut [f64]|
             -> (f64, f64) {
                {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    st.beta.copy_from_slice(b_vec);
                    st.cmd = LogitCmd::EvalStateGradFisher {
                        use_cand,
                        build_fisher,
                    };
                    st.done_count = 0;
                    st.generation += 1;
                    cvar.notify_all();
                }
                let ll0 = eval_logistic_state_grad_fisher_chunk(
                    main_x,
                    main_y,
                    b_vec,
                    k,
                    m_eta,
                    m_probs,
                    m_w,
                    m_g,
                    m_sq,
                    m_tri,
                    build_fisher,
                );
                let llu = {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    while st.done_count < active_threads - 1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.chunk_ll[0] = ll0;
                    g_out.copy_from_slice(m_g);
                    if build_fisher {
                        tri_out.copy_from_slice(m_tri);
                    }
                    for tid in 1..active_threads {
                        axpy_unrolled4(g_out, 1.0, &st.chunk_grad[tid]);
                        if build_fisher {
                            axpy_unrolled4(tri_out, 1.0, &st.chunk_tri[tid]);
                        }
                    }
                    neumaier_sum(&st.chunk_ll)
                };
                if config.ridge_lambda > 0.0 {
                    let start = if config.include_intercept { 1 } else { 0 };
                    for j in start..k {
                        g_out[j] -= config.ridge_lambda * b_vec[j];
                    }
                }
                (
                    llu,
                    llu - ridge_penalty_term(b_vec, config.ridge_lambda, config.include_intercept),
                )
            };

            let eval_ll_all = |b_vec: &[f64]| -> (f64, f64) {
                {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    st.beta.copy_from_slice(b_vec);
                    st.cmd = LogitCmd::EvalLlOnly;
                    st.done_count = 0;
                    st.generation += 1;
                    cvar.notify_all();
                }
                let ll0 = eval_logistic_ll_chunk(main_x, main_y, b_vec, k);
                let llu = {
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    while st.done_count < active_threads - 1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.chunk_ll[0] = ll0;
                    neumaier_sum(&st.chunk_ll)
                };
                (
                    llu,
                    llu - ridge_penalty_term(b_vec, config.ridge_lambda, config.include_intercept),
                )
            };

            let mut master_res: Result<()> = (|| {
                let (llu0, llp0) = eval_all(
                    &beta,
                    false,
                    true,
                    main_eta,
                    main_probs,
                    main_w,
                    &mut main_g,
                    &mut main_sq,
                    &mut main_tri,
                    &mut ws.grad,
                    &mut ws.tri_buf,
                );
                ll_unpen = llu0;
                ll_pen = llp0;
                fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
                grad_inf = inf_norm(&ws.grad);
                converged = grad_inf <= config.grad_tol;

                if !converged {
                    for iter in 1..=config.max_iter {
                        iterations = iter;
                        let max_abs_eta = inf_norm(main_eta);
                        let max_abs_beta = inf_norm(&beta);
                        if solve_spd_robust_into(
                            &ws.fisher,
                            &ws.grad,
                            &mut ws.delta,
                            &mut ws.spd_scratch,
                        )
                        .is_err()
                        {
                            if config.ridge_lambda == 0.0 && max_abs_eta > 25.0 && iter > 1 {
                                return Err(IpwError::QuasiCompleteSeparation {
                                    max_linear_predictor: max_abs_eta,
                                });
                            }
                            return Err(IpwError::SingularMatrix {
                                context: format!(
                                    "propensity::fit_logistic_raw Fisher information singular at iter {iter}"
                                ),
                            });
                        }
                        let newton_step_inf = inf_norm(&ws.delta);
                        let dir_deriv = dot(&ws.grad, &ws.delta)?;
                        if !dir_deriv.is_finite() || dir_deriv <= 0.0 {
                            if grad_inf <= config.grad_tol
                                || scaled_grad_inf(&ws.grad) <= config.grad_tol.min(1e-12)
                            {
                                converged = true;
                                break;
                            }
                            return Err(IpwError::ConvergenceFailed {
                                algorithm: "logistic_mle".to_string(),
                                iterations: iter,
                                residual: grad_inf,
                            });
                        }

                        let mut step = 1.0_f64;
                        let c1 = 1e-4_f64;
                        let prev_ll_pen = ll_pen;
                        let ll_eps = 16.0 * f64::EPSILON * (1.0 + ll_pen.abs());
                        ws.beta_cand.copy_from_slice(&beta);
                        axpy_unrolled4(&mut ws.beta_cand, 1.0, &ws.delta);
                        let (_ll_u_full, ll_p_full) = eval_ll_all(&ws.beta_cand);
                        if ll_p_full.is_finite()
                            && (ll_p_full >= ll_pen + c1 * dir_deriv
                                || (newton_step_inf <= 1e-6 && ll_p_full >= ll_pen - ll_eps))
                        {
                            beta.copy_from_slice(&ws.beta_cand);
                            let (llu, llp) = eval_all(
                                &beta,
                                false,
                                true,
                                main_eta,
                                main_probs,
                                main_w,
                                &mut main_g,
                                &mut main_sq,
                                &mut main_tri,
                                &mut ws.grad,
                                &mut ws.tri_buf,
                            );
                            fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
                            ll_unpen = llu;
                            ll_pen = llp;
                        } else {
                            step = 0.5;
                            let mut accepted = false;
                            for _ in 1..40 {
                                ws.beta_cand.copy_from_slice(&beta);
                                axpy_unrolled4(&mut ws.beta_cand, step, &ws.delta);
                                let (_llu_c, llp_c) = eval_ll_all(&ws.beta_cand);
                                if llp_c.is_finite() && llp_c >= ll_pen + c1 * step * dir_deriv {
                                    accepted = true;
                                    break;
                                }
                                step *= 0.5;
                            }
                            if !accepted {
                                ws.beta_cand.copy_from_slice(&beta);
                                axpy_unrolled4(&mut ws.beta_cand, step, &ws.delta);
                                let (_llu_c, llp_c) = eval_ll_all(&ws.beta_cand);
                                if !(llp_c.is_finite() && llp_c >= ll_pen - ll_eps) {
                                    if config.ridge_lambda == 0.0
                                        && max_abs_eta > 35.0
                                        && max_abs_beta > 50.0
                                    {
                                        return Err(IpwError::QuasiCompleteSeparation {
                                            max_linear_predictor: max_abs_eta,
                                        });
                                    }
                                    return Err(IpwError::ConvergenceFailed {
                                        algorithm: "logistic_mle".to_string(),
                                        iterations: iter,
                                        residual: grad_inf,
                                    });
                                }
                            }
                            beta.copy_from_slice(&ws.beta_cand);
                            let (llu, llp) = eval_all(
                                &beta,
                                false,
                                true,
                                main_eta,
                                main_probs,
                                main_w,
                                &mut main_g,
                                &mut main_sq,
                                &mut main_tri,
                                &mut ws.grad,
                                &mut ws.tri_buf,
                            );
                            fill_fisher_from_tri(&ws.tri_buf, &mut ws.fisher);
                            ll_unpen = llu;
                            ll_pen = llp;
                        }
                        let _ = (main_eta_c.len(), main_probs_c.len(), main_w_c.len());

                        let step_inf = step * newton_step_inf;
                        let rel_newton_step = newton_step_inf / (1.0 + inf_norm(&beta));
                        grad_inf = inf_norm(&ws.grad);

                        let new_max_eta = inf_norm(main_eta);
                        let new_max_beta = inf_norm(&beta);
                        if config.ridge_lambda == 0.0 && new_max_eta > 30.0 {
                            if (new_max_beta > 50.0 && ll_unpen > -1e-8) || new_max_beta > 200.0 {
                                return Err(IpwError::QuasiCompleteSeparation {
                                    max_linear_predictor: new_max_eta,
                                });
                            }
                            if cholesky_decompose_into(&ws.fisher, &mut ws.spd_scratch.l).is_err() {
                                return Err(IpwError::QuasiCompleteSeparation {
                                    max_linear_predictor: new_max_eta,
                                });
                            }
                        }

                        let rel_ll = (ll_pen - prev_ll_pen).abs() / (1.0 + prev_ll_pen.abs());
                        let s_grad = scaled_grad_inf(&ws.grad);
                        let grad_ok =
                            grad_inf <= config.grad_tol || s_grad <= config.grad_tol.min(1e-12);
                        let step_ok = (newton_step_inf <= config.step_tol
                            && step_inf <= config.step_tol)
                            || (rel_newton_step <= config.step_tol && grad_ok)
                            || (rel_newton_step <= 10.0 * config.step_tol && s_grad <= 1e-13);
                        if step_ok && grad_ok && rel_ll <= config.rel_ll_tol {
                            converged = true;
                            break;
                        }
                    }
                }

                if converged {
                    // Compute Brier score + HC0 meat matrix reusing the same persistent pool!
                    {
                        let (mtx, cvar) = &shared;
                        let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                        st.cmd = LogitCmd::EvalMeat;
                        st.done_count = 0;
                        st.generation += 1;
                        cvar.notify_all();
                    }
                    let br0 = eval_logistic_meat_chunk(
                        main_x,
                        main_y,
                        main_probs,
                        main_w,
                        k,
                        &mut main_sq,
                        &mut main_tri,
                    );
                    let (mtx, cvar) = &shared;
                    let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    while st.done_count < active_threads - 1 {
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    st.chunk_ll[0] = br0;
                    ws.tri_buf.copy_from_slice(&main_tri);
                    for tid in 1..active_threads {
                        axpy_unrolled4(&mut ws.tri_buf, 1.0, &st.chunk_tri[tid]);
                    }
                    brier_sum = neumaier_sum(&st.chunk_ll);
                    let m_slice = meat_active.as_mut_slice();
                    let mut idx = 0usize;
                    for a in 0..k {
                        for b in a..k {
                            let v = ws.tri_buf[idx];
                            idx += 1;
                            m_slice[a * k + b] = v;
                            m_slice[b * k + a] = v;
                        }
                    }
                }
                Ok(())
            })();

            {
                let (mtx, cvar) = &shared;
                let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
                st.cmd = LogitCmd::Done;
                st.generation += 1;
                cvar.notify_all();
            }
            for h in workers {
                if h.join().is_err() && master_res.is_ok() {
                    master_res = Err(IpwError::IoError {
                        message: "worker thread panicked in propensity::fit_logistic_raw"
                            .to_string(),
                    });
                }
            }
            master_res
        })
    };
    solve_res?;

    if !converged {
        let max_abs_eta = inf_norm(&ws.eta);
        let max_abs_beta = inf_norm(&beta);
        if config.ridge_lambda == 0.0 && max_abs_eta > 35.0 && max_abs_beta > 50.0 {
            return Err(IpwError::QuasiCompleteSeparation {
                max_linear_predictor: max_abs_eta,
            });
        }
        return Err(IpwError::ConvergenceFailed {
            algorithm: "logistic_mle".to_string(),
            iterations,
            residual: grad_inf,
        });
    }

    let cov_mle_active = match cholesky_inverse(&ws.fisher).or_else(|_| lu_inverse(&ws.fisher)) {
        Ok(cov) => cov,
        Err(err) => {
            let max_abs_eta = inf_norm(&ws.eta);
            if config.ridge_lambda == 0.0 && max_abs_eta > 25.0 {
                return Err(IpwError::QuasiCompleteSeparation {
                    max_linear_predictor: max_abs_eta,
                });
            }
            return Err(err);
        }
    };

    let mut brier_acc = NeumaierAccumulator::new();
    brier_acc.add(brier_sum);
    let cov_hc0_active = cov_mle_active
        .matmul(&meat_active)?
        .matmul(&cov_mle_active)?;

    let (beta, fisher_info, cov_mle, cov_hc0) = if use_precond {
        // Exact affine back-transform A such that X_std = X * A and beta_orig = A * beta_std.
        let mut a_mat = Matrix::zeros(k, k);
        let mut beta_orig = vec![0.0_f64; k];
        if col0_is_ones {
            a_mat.set(0, 0, 1.0)?;
            let mut intercept_shift = 0.0_f64;
            for j in 1..k {
                let inv_s = 1.0 / scale[j];
                a_mat.set(j, j, inv_s)?;
                a_mat.set(0, j, -shift[j] * inv_s)?;
                beta_orig[j] = beta[j] * inv_s;
                intercept_shift += beta_orig[j] * shift[j];
            }
            beta_orig[0] = beta[0] - intercept_shift;
        } else {
            for j in 0..k {
                let inv_s = 1.0 / scale[j];
                a_mat.set(j, j, inv_s)?;
                beta_orig[j] = beta[j] * inv_s;
            }
        }
        let a_t = a_mat.transpose();
        let mut cov_mle_orig = a_mat.matmul(&cov_mle_active)?.matmul(&a_t)?;
        let mut cov_hc0_orig = a_mat.matmul(&cov_hc0_active)?.matmul(&a_t)?;
        for i in 0..k {
            for j in (i + 1)..k {
                let sm = 0.5 * (cov_mle_orig.get(i, j)? + cov_mle_orig.get(j, i)?);
                cov_mle_orig.set(i, j, sm)?;
                cov_mle_orig.set(j, i, sm)?;
                let sh = 0.5 * (cov_hc0_orig.get(i, j)? + cov_hc0_orig.get(j, i)?);
                cov_hc0_orig.set(i, j, sh)?;
                cov_hc0_orig.set(j, i, sh)?;
            }
        }
        // Evaluate original-space linear predictor, probabilities, weights, and score so that
        // grad_inf_norm reflects the true unpreconditioned score ||X^T (D - e)||_inf,
        // polishing with up to 2 Newton steps in original coordinates if needed.
        let (ll_u_orig, _) = eval_logistic_state_and_grad_into(
            design,
            y_binary,
            &beta_orig,
            config.ridge_lambda,
            config.include_intercept,
            &mut ws.eta,
            &mut ws.probs,
            &mut ws.w_buf,
            &mut ws.grad,
            &mut ws.thread_grad_buf,
            &mut ws.thread_ll_buf,
        );
        ll_unpen = ll_u_orig;
        grad_inf = inf_norm(&ws.grad);
        let mut fisher_orig = Matrix::zeros(k, k);
        build_fisher_info_from_weights_into(
            design,
            &ws.w_buf,
            config.ridge_lambda,
            config.include_intercept,
            &mut ws.tri_buf,
            &mut ws.thread_tri_buf,
            &mut fisher_orig,
        )?;
        if grad_inf > config.grad_tol {
            for _ in 0..2 {
                let step_orig = match cov_mle_orig.matvec(&ws.grad) {
                    Ok(s) => s,
                    Err(_) => break,
                };
                if !step_orig.iter().all(|v| v.is_finite()) {
                    break;
                }
                ws.beta_cand.copy_from_slice(&beta_orig);
                axpy_unrolled4(&mut ws.beta_cand, 1.0, &step_orig);
                let (ll_u_cand, _) = eval_logistic_state_and_grad_into(
                    design,
                    y_binary,
                    &ws.beta_cand,
                    config.ridge_lambda,
                    config.include_intercept,
                    &mut ws.eta_cand,
                    &mut ws.probs_cand,
                    &mut ws.w_cand,
                    &mut ws.grad_cand,
                    &mut ws.thread_grad_buf,
                    &mut ws.thread_ll_buf,
                );
                let g_cand = inf_norm(&ws.grad_cand);
                if ll_u_cand.is_finite() && g_cand < grad_inf {
                    beta_orig.copy_from_slice(&ws.beta_cand);
                    std::mem::swap(&mut ws.eta, &mut ws.eta_cand);
                    std::mem::swap(&mut ws.probs, &mut ws.probs_cand);
                    std::mem::swap(&mut ws.w_buf, &mut ws.w_cand);
                    std::mem::swap(&mut ws.grad, &mut ws.grad_cand);
                    ll_unpen = ll_u_cand;
                    grad_inf = g_cand;
                    iterations += 1;
                    // Refresh Fisher, covariance, and Brier score at polished iterate.
                    build_fisher_info_from_weights_into(
                        design,
                        &ws.w_buf,
                        config.ridge_lambda,
                        config.include_intercept,
                        &mut ws.tri_buf,
                        &mut ws.thread_tri_buf,
                        &mut fisher_orig,
                    )?;
                    if let Ok(c_new) =
                        cholesky_inverse(&fisher_orig).or_else(|_| lu_inverse(&fisher_orig))
                    {
                        cov_mle_orig = c_new;
                    }
                    brier_acc = NeumaierAccumulator::new();
                    for ((w_slot, &yi), &pi) in ws
                        .w_buf
                        .iter_mut()
                        .zip(y_binary.iter())
                        .zip(ws.probs.iter())
                    {
                        let r = (yi as f64) - pi;
                        let r2 = r * r;
                        *w_slot = r2;
                        brier_acc.add(r2);
                    }
                    let mut meat_orig = Matrix::zeros(k, k);
                    weighted_gram_into_reusable(
                        design,
                        &ws.w_buf,
                        &mut ws.tri_buf,
                        &mut ws.thread_tri_buf,
                        &mut meat_orig,
                    )?;
                    cov_hc0_orig = cov_mle_orig.matmul(&meat_orig)?.matmul(&cov_mle_orig)?;
                    for i in 0..k {
                        for j in (i + 1)..k {
                            let sm = 0.5 * (cov_mle_orig.get(i, j)? + cov_mle_orig.get(j, i)?);
                            cov_mle_orig.set(i, j, sm)?;
                            cov_mle_orig.set(j, i, sm)?;
                            let sh = 0.5 * (cov_hc0_orig.get(i, j)? + cov_hc0_orig.get(j, i)?);
                            cov_hc0_orig.set(i, j, sh)?;
                            cov_hc0_orig.set(j, i, sh)?;
                        }
                    }
                    if grad_inf <= config.grad_tol {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        (beta_orig, fisher_orig, cov_mle_orig, cov_hc0_orig)
    } else {
        (beta, ws.fisher, cov_mle_active, cov_hc0_active)
    };

    let eta = ws.eta;
    let probs = ws.probs;

    let mut se_mle = Vec::with_capacity(k);
    let mut se_hc0 = Vec::with_capacity(k);
    let mut z_stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    for (j, &bj) in beta.iter().enumerate().take(k) {
        let se_m = cov_mle.get(j, j)?.max(0.0).sqrt();
        let se_h = cov_hc0.get(j, j)?.max(0.0).sqrt();
        let z = if se_m > 0.0 {
            bj / se_m
        } else if bj == 0.0 {
            0.0
        } else {
            bj.signum() * f64::INFINITY
        };
        let p = normal_two_sided_p(z);
        se_mle.push(se_m);
        se_hc0.push(se_h);
        z_stats.push(z);
        p_values.push(p);
    }

    let deviance = -2.0 * ll_unpen;
    let aic = deviance + 2.0 * (k as f64);
    let bic = deviance + (k as f64) * (n as f64).ln();
    let mcfadden_r2 = if null_ll.abs() > 0.0 {
        1.0 - (ll_unpen / null_ll)
    } else {
        0.0
    };
    let brier_score = brier_acc.finish() / (n as f64);
    let auc = roc_auc(y_binary, &probs)?;

    Ok(PropensityModel {
        coefficients: beta,
        parameter_names,
        se_mle,
        se_hc0,
        z_stats,
        p_values,
        cov_mle,
        cov_hc0,
        fisher_info,
        linear_predictor: eta,
        propensity_scores: probs,
        log_likelihood: ll_unpen,
        null_log_likelihood: null_ll,
        mcfadden_r2,
        aic,
        bic,
        deviance,
        brier_score,
        roc_auc: auc,
        iterations,
        grad_inf_norm: grad_inf,
        include_intercept: config.include_intercept,
        ridge_lambda: config.ridge_lambda,
    })
}

/// Predict linear predictors $\eta = \tilde{X}\hat{\beta}$ and probabilities $\sigma(\eta)$
/// on a new design matrix $\tilde{X}$.
pub fn predict_logistic(model: &PropensityModel, design: &Matrix) -> Result<(Vec<f64>, Vec<f64>)> {
    if design.ncols() != model.coefficients.len() {
        return Err(IpwError::DimensionMismatch {
            expected: model.coefficients.len(),
            actual: design.ncols(),
            context: "propensity::predict_logistic".to_string(),
        });
    }
    let eta = design.matvec(&model.coefficients)?;
    let probs: Vec<f64> = eta.iter().map(|&e| sigmoid(e)).collect();
    Ok((eta, probs))
}

/// Compute the Crump, Hotz, Imbens & Mitnik (2009) optimal symmetric trimming
/// threshold $\alpha^* \in (0, 0.5)$ from propensity scores $\hat{e}_1, \dots, \hat{e}_N$.
pub fn crump_optimal_threshold(propensity_scores: &[f64]) -> Result<f64> {
    let n = propensity_scores.len();
    if n == 0 {
        return Err(IpwError::EmptyInput {
            context: "propensity::crump_optimal_threshold".to_string(),
        });
    }

    let mut g_vals = Vec::with_capacity(n);
    for (idx, &e) in propensity_scores.iter().enumerate() {
        if !e.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "propensity::crump_optimal_threshold".to_string(),
                index: Some(idx),
            });
        }
        if e <= 0.0 || e >= 1.0 {
            return Err(IpwError::PositivityViolation {
                detail: format!(
                    "propensity score at index {idx} is {e}; expected strictly in (0, 1)"
                ),
            });
        }
        g_vals.push(1.0 / (e * (1.0 - e)));
    }

    g_vals.sort_by(|a, b| a.total_cmp(b));

    // Prefix sums to evaluate 2 * E_N[g | g <= gamma] at every distinct knot.
    let mut prefix = Vec::with_capacity(n);
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &g in &g_vals {
        let t = sum + g;
        if sum.abs() >= g.abs() {
            comp += (sum - t) + g;
        } else {
            comp += (g - t) + sum;
        }
        sum = t;
        prefix.push(sum + comp);
    }

    // Find largest distinct-value cutoff k such that g_(k) <= 2 * M_k (< g_(k+1)).
    let mut gamma_star = 2.0 * prefix[0];
    for k in (1..=n).rev() {
        if k < n && g_vals[k - 1] == g_vals[k] {
            continue;
        }
        let two_mean = 2.0 * (prefix[k - 1] / (k as f64));
        if g_vals[k - 1] <= two_mean && (k == n || two_mean < g_vals[k]) {
            gamma_star = two_mean;
            break;
        }
    }

    let disc = (0.25 - 1.0 / gamma_star).max(0.0);
    let alpha_star = 0.5 - disc.sqrt();
    Ok(alpha_star.clamp(f64::MIN_POSITIVE, 0.5 - 1e-12))
}

/// Compute cluster-robust Liang-Zeger / Cameron-Gelbach-Miller sandwich covariance
/// and standard errors for a fitted [`PropensityModel`].
///
/// Uses the finite-cluster HC1 degrees-of-freedom adjustment
/// $\frac{G}{G - 1} \frac{N - 1}{N - k}$ matching R `sandwich::vcovCL(..., type = "HC1")`
/// (note: Stata `logit, vce(cluster id)` uses $\frac{G}{G - 1}$ without $\frac{N - 1}{N - k}$).
pub fn cluster_covariance_logistic(
    model: &PropensityModel,
    design: &Matrix,
    y_binary: &[u8],
    clusters: &[usize],
) -> Result<(Matrix, Vec<f64>)> {
    let n = design.nrows();
    let k = design.ncols();
    if y_binary.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: y_binary.len(),
            context: "propensity::cluster_covariance_logistic y_binary".to_string(),
        });
    }
    if clusters.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: clusters.len(),
            context: "propensity::cluster_covariance_logistic clusters".to_string(),
        });
    }
    if model.propensity_scores.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: model.propensity_scores.len(),
            context: "propensity::cluster_covariance_logistic propensity_scores".to_string(),
        });
    }
    if model.coefficients.len() != k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: model.coefficients.len(),
            context: "propensity::cluster_covariance_logistic k".to_string(),
        });
    }
    if n <= k {
        return Err(IpwError::DimensionMismatch {
            expected: k + 1,
            actual: n,
            context: "propensity::cluster_covariance_logistic requires N > k".to_string(),
        });
    }

    let x_slice = design.as_slice();
    let ridge_per_obs = if model.ridge_lambda > 0.0 {
        let start = if model.include_intercept { 1 } else { 0 };
        let inv_n = model.ridge_lambda / (n as f64);
        let mut pen = vec![0.0_f64; k];
        for (dst, &coef) in pen[start..k]
            .iter_mut()
            .zip(model.coefficients[start..k].iter())
        {
            *dst = inv_n * coef;
        }
        Some(pen)
    } else {
        None
    };
    let mut cluster_scores: std::collections::BTreeMap<usize, Vec<f64>> =
        std::collections::BTreeMap::new();
    for i in 0..n {
        let yi = y_binary[i];
        if yi > 1 {
            return Err(IpwError::InvalidTreatment {
                detail: format!(
                    "propensity::cluster_covariance_logistic non-binary response {yi} at index {i}"
                ),
            });
        }
        let resid = (yi as f64) - model.propensity_scores[i];
        let row = &x_slice[i * k..(i + 1) * k];
        let entry = cluster_scores
            .entry(clusters[i])
            .or_insert_with(|| vec![0.0_f64; k]);
        axpy_unrolled4(entry, resid, row);
        if let Some(ref pen) = ridge_per_obs {
            axpy_unrolled4(entry, -1.0, pen);
        }
    }

    let g = cluster_scores.len();
    if g < 2 {
        return Err(IpwError::InvalidParameter {
            name: "clusters".to_string(),
            detail: format!("cluster covariance requires at least 2 distinct clusters, got {g}"),
        });
    }

    let mut meat = Matrix::zeros(k, k);
    let meat_slice = meat.as_mut_slice();
    for sg in cluster_scores.values() {
        for a in 0..k {
            let sga = sg[a];
            for b in a..k {
                let prod = sga * sg[b];
                meat_slice[a * k + b] += prod;
                if b != a {
                    meat_slice[b * k + a] += prod;
                }
            }
        }
    }

    let dof_scale = ((g as f64) / ((g - 1) as f64)) * (((n - 1) as f64) / ((n - k) as f64));
    for v in meat.as_mut_slice() {
        *v *= dof_scale;
    }

    let cov_cl = model.cov_mle.matmul(&meat)?.matmul(&model.cov_mle)?;
    let mut se_cl = Vec::with_capacity(k);
    for j in 0..k {
        se_cl.push(cov_cl.get(j, j)?.max(0.0).sqrt());
    }
    Ok((cov_cl, se_cl))
}

/// Filter an [`ObservationalData`] cohort to the retained overlap subsample defined by
/// [`TrimPolicy::Drop`] or [`TrimPolicy::CrumpOptimal`], returning `(subsample, retained_indices)`.
///
/// Useful when refitting propensity scores and outcome regressions strictly on the
/// Crump et al. (2009) overlap subpopulation.
pub fn trim_to_overlap_subsample(
    data: &ObservationalData,
    propensity_scores: &[f64],
    trim_policy: TrimPolicy,
) -> Result<(ObservationalData, Vec<usize>)> {
    let n = data.n_obs();
    if propensity_scores.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: propensity_scores.len(),
            context: "propensity::trim_to_overlap_subsample".to_string(),
        });
    }
    let (lo, hi) = match trim_policy {
        TrimPolicy::None => return Ok((data.clone(), (0..n).collect())),
        TrimPolicy::Clip { min, max } | TrimPolicy::Drop { min, max } => {
            if !min.is_finite() || !max.is_finite() || min <= 0.0 || max >= 1.0 || min >= max {
                return Err(IpwError::InvalidParameter {
                    name: "trim_policy".to_string(),
                    detail: format!("bounds must satisfy 0 < min < max < 1, got [{min}, {max}]"),
                });
            }
            (min, max)
        }
        TrimPolicy::CrumpOptimal => {
            let a = crump_optimal_threshold(propensity_scores)?;
            (a, 1.0 - a)
        }
    };

    let retained: Vec<usize> = propensity_scores
        .iter()
        .enumerate()
        .filter_map(|(i, &e)| if e >= lo && e <= hi { Some(i) } else { None })
        .collect();
    if retained.is_empty() {
        return Err(IpwError::PositivityViolation {
            detail: "no observations retained within overlap trimming interval".to_string(),
        });
    }
    let sub = data.subset(&retained)?;
    Ok((sub, retained))
}
