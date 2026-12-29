//! Horvitz-Thompson and Hajek Inverse Probability Weighting (IPW) estimators for
//! ATE, ATT, ATC, and ATO (Li, Morgan & Zaslavsky, 2018 overlap weights), with
//! exact stacked M-estimation sandwich standard errors accounting for first-stage
//! propensity score estimation.

use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, neumaier_sum, solve_spd_exact, worker_count, NeumaierAccumulator,
};
use crate::propensity::{
    crump_optimal_threshold, fit_propensity_logistic, LogisticConfig, PropensityModel, TrimPolicy,
};
use crate::stats::InferenceSummary;

/// IPW denominator normalization scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpwNormalization {
    /// Horvitz-Thompson (unnormalized / population denominator) IPW.
    HorvitzThompson,
    /// Hajek (self-normalized within each treatment arm; shift-equivariant).
    Hajek,
}

/// Configuration for IPW estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpwConfig {
    /// Target causal estimand (`Ate`, `Att`, `Atc`, or `Ato`).
    pub estimand: Estimand,
    /// Horvitz-Thompson vs. Hajek normalization (default `Hajek`).
    pub normalization: IpwNormalization,
    /// Extreme propensity score handling policy (default `TrimPolicy::None`).
    pub trim_policy: TrimPolicy,
    /// First-stage logistic propensity score configuration.
    pub logistic_config: LogisticConfig,
    /// Nominal significance level $\alpha$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for IpwConfig {
    fn default() -> Self {
        Self {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            trim_policy: TrimPolicy::None,
            logistic_config: LogisticConfig::default(),
            alpha: 0.05,
        }
    }
}

/// Arm-specific IPW weights and effective sample size diagnostics.
#[derive(Debug, Clone)]
pub struct IpwWeights {
    /// Target estimand used to construct weights.
    pub estimand: Estimand,
    /// Treated-arm weights $w_{1,i}$ (zero for controls), length $N$.
    pub w_treated: Vec<f64>,
    /// Control-arm weights $w_{0,i}$ (zero for treated), length $N$.
    pub w_control: Vec<f64>,
    /// Combined per-observation weight $w_i = w_{1,i} + w_{0,i}$, length $N$.
    pub weights: Vec<f64>,
    /// Kish (1965) effective sample size among treated units.
    pub ess_treated: f64,
    /// Kish (1965) effective sample size among control units.
    pub ess_control: f64,
    /// Number of observations clipped or dropped by [`TrimPolicy`].
    pub n_trimmed: usize,
}

/// Complete IPW estimation result with exact M-estimation and fixed-weight inference.
#[derive(Debug, Clone)]
pub struct IpwEstimate {
    /// Target causal estimand.
    pub estimand: Estimand,
    /// Normalization variant (`HorvitzThompson` or `Hajek`).
    pub normalization: IpwNormalization,
    /// Estimated treated potential outcome mean $\hat{\mu}_1$.
    pub mu1: f64,
    /// Estimated control potential outcome mean $\hat{\mu}_0$.
    pub mu0: f64,
    /// Primary inference summary using exact stacked M-estimation SEs (accounts for $\hat{\beta}$).
    pub inference_m_est: InferenceSummary,
    /// Conservative fixed-weight (HC0) inference summary treating $\hat{e}_i$ as known.
    pub inference_fixed: InferenceSummary,
    /// Exact stacked M-estimation standard error $\widehat{\operatorname{SE}}_{\text{M-est}}(\hat{\tau})$.
    pub se_m_est: f64,
    /// Fixed-weight (known-PS) standard error $\widehat{\operatorname{SE}}_{\text{fixed}}(\hat{\tau})$.
    pub se_fixed_weights: f64,
    /// Unit-level M-estimation influence function $\phi_{\tau, i}$ of length $N$.
    pub influence_function: Vec<f64>,
    /// Computed IPW weights and Kish ESS diagnostics.
    pub weights: IpwWeights,
    /// First-stage fitted logistic propensity score model.
    pub propensity: PropensityModel,
}

/// Resolved trimming state used internally by IPW and AIPW.
pub(crate) struct ResolvedTrim {
    pub e_eff: Vec<f64>,
    pub retained: Vec<bool>,
    pub deriv_active: Vec<bool>,
    pub n_trimmed: usize,
}

pub(crate) fn apply_trim_policy(
    propensity_scores: &[f64],
    trim_policy: TrimPolicy,
) -> Result<ResolvedTrim> {
    let n = propensity_scores.len();
    if n == 0 {
        return Err(IpwError::EmptyInput {
            context: "ipw::apply_trim_policy".to_string(),
        });
    }
    for (idx, &e) in propensity_scores.iter().enumerate() {
        if !e.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "ipw::apply_trim_policy propensity_scores".to_string(),
                index: Some(idx),
            });
        }
        if !(0.0..=1.0).contains(&e) {
            return Err(IpwError::PositivityViolation {
                detail: format!("propensity score {e} at index {idx} outside [0, 1]"),
            });
        }
    }

    let mut e_eff = propensity_scores.to_vec();
    let mut retained = vec![true; n];
    let mut deriv_active = vec![true; n];
    let mut n_trimmed = 0usize;

    match trim_policy {
        TrimPolicy::None => {}
        TrimPolicy::Clip { min, max } => {
            if !min.is_finite() || !max.is_finite() || min <= 0.0 || max >= 1.0 || min >= max {
                return Err(IpwError::InvalidParameter {
                    name: "trim_policy".to_string(),
                    detail: format!("Clip requires 0 < min < max < 1, got [{min}, {max}]"),
                });
            }
            for i in 0..n {
                if e_eff[i] < min {
                    e_eff[i] = min;
                    deriv_active[i] = false;
                    n_trimmed += 1;
                } else if e_eff[i] > max {
                    e_eff[i] = max;
                    deriv_active[i] = false;
                    n_trimmed += 1;
                }
            }
        }
        TrimPolicy::Drop { min, max } => {
            if !min.is_finite() || !max.is_finite() || min <= 0.0 || max >= 1.0 || min >= max {
                return Err(IpwError::InvalidParameter {
                    name: "trim_policy".to_string(),
                    detail: format!("Drop requires 0 < min < max < 1, got [{min}, {max}]"),
                });
            }
            for i in 0..n {
                if e_eff[i] < min || e_eff[i] > max {
                    retained[i] = false;
                    deriv_active[i] = false;
                    n_trimmed += 1;
                }
            }
        }
        TrimPolicy::CrumpOptimal => {
            let alpha_star = crump_optimal_threshold(propensity_scores)?;
            let lo = alpha_star;
            let hi = 1.0 - alpha_star;
            for i in 0..n {
                if e_eff[i] < lo || e_eff[i] > hi {
                    retained[i] = false;
                    deriv_active[i] = false;
                    n_trimmed += 1;
                }
            }
        }
    }

    Ok(ResolvedTrim {
        e_eff,
        retained,
        deriv_active,
        n_trimmed,
    })
}

pub(crate) fn build_weights_from_resolved(
    d: &[u8],
    resolved: &ResolvedTrim,
    estimand: Estimand,
) -> Result<IpwWeights> {
    let n = d.len();
    if resolved.e_eff.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: resolved.e_eff.len(),
            context: "ipw::compute_ipw_weights".to_string(),
        });
    }

    let mut w_treated = vec![0.0_f64; n];
    let mut w_control = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let mut n_t = 0usize;
    let mut n_c = 0usize;
    let mut sum_wt = NeumaierAccumulator::new();
    let mut sum_wt_sq = NeumaierAccumulator::new();
    let mut sum_wc = NeumaierAccumulator::new();
    let mut sum_wc_sq = NeumaierAccumulator::new();

    for i in 0..n {
        let di = d[i];
        if di > 1 {
            return Err(IpwError::InvalidTreatment {
                detail: format!("non-binary treatment {di} at index {i}"),
            });
        }
        if di == 1 {
            n_t += 1;
        } else {
            n_c += 1;
        }
        if !resolved.retained[i] {
            continue;
        }
        let e = resolved.e_eff[i];
        match estimand {
            Estimand::Ate => {
                if di == 1 {
                    if e <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("treated unit {i} has propensity score {e} <= 0"),
                        });
                    }
                    let w = 1.0 / e;
                    w_treated[i] = w;
                    weights[i] = w;
                    sum_wt.add(w);
                    sum_wt_sq.add(w * w);
                } else {
                    let om = 1.0 - e;
                    if om <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("control unit {i} has propensity score {e} >= 1"),
                        });
                    }
                    let w = 1.0 / om;
                    w_control[i] = w;
                    weights[i] = w;
                    sum_wc.add(w);
                    sum_wc_sq.add(w * w);
                }
            }
            Estimand::Att => {
                if di == 1 {
                    w_treated[i] = 1.0;
                    weights[i] = 1.0;
                    sum_wt.add(1.0);
                    sum_wt_sq.add(1.0);
                } else {
                    let om = 1.0 - e;
                    if om <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("control unit {i} has propensity score {e} >= 1"),
                        });
                    }
                    let w = e / om;
                    w_control[i] = w;
                    weights[i] = w;
                    sum_wc.add(w);
                    sum_wc_sq.add(w * w);
                }
            }
            Estimand::Atc => {
                if di == 1 {
                    if e <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("treated unit {i} has propensity score {e} <= 0"),
                        });
                    }
                    let w = (1.0 - e) / e;
                    w_treated[i] = w;
                    weights[i] = w;
                    sum_wt.add(w);
                    sum_wt_sq.add(w * w);
                } else {
                    w_control[i] = 1.0;
                    weights[i] = 1.0;
                    sum_wc.add(1.0);
                    sum_wc_sq.add(1.0);
                }
            }
            Estimand::Ato => {
                if di == 1 {
                    let w = 1.0 - e;
                    w_treated[i] = w;
                    weights[i] = w;
                    sum_wt.add(w);
                    sum_wt_sq.add(w * w);
                } else {
                    let w = e;
                    w_control[i] = w;
                    weights[i] = w;
                    sum_wc.add(w);
                    sum_wc_sq.add(w * w);
                }
            }
        }
    }

    if n_t == 0 || n_c == 0 {
        return Err(IpwError::InvalidTreatment {
            detail: "both treated and control arms must be non-empty".to_string(),
        });
    }

    let swt = sum_wt.finish();
    let swt2 = sum_wt_sq.finish();
    let swc = sum_wc.finish();
    let swc2 = sum_wc_sq.finish();
    let ess_treated = if swt2 <= 0.0 { 0.0 } else { (swt * swt) / swt2 };
    let ess_control = if swc2 <= 0.0 { 0.0 } else { (swc * swc) / swc2 };

    Ok(IpwWeights {
        estimand,
        w_treated,
        w_control,
        weights,
        ess_treated,
        ess_control,
        n_trimmed: resolved.n_trimmed,
    })
}

/// Compute IPW weights and Kish ESS for a given estimand and propensity score vector.
pub fn compute_ipw_weights(
    d: &[u8],
    propensity_scores: &[f64],
    estimand: Estimand,
    trim_policy: TrimPolicy,
) -> Result<IpwWeights> {
    if d.is_empty() {
        return Err(IpwError::EmptyInput {
            context: "ipw::compute_ipw_weights".to_string(),
        });
    }
    let resolved = apply_trim_policy(propensity_scores, trim_policy)?;
    build_weights_from_resolved(d, &resolved, estimand)
}

/// Scalar factor `c` such that $\partial w_{a,i} / \partial \beta^\top = c \cdot \tilde{x}_i^\top$.
#[inline]
fn dw_dbeta_scalar(estimand: Estimand, arm: u8, w_ai: f64, e_i: f64) -> f64 {
    if w_ai == 0.0 {
        return 0.0;
    }
    match (estimand, arm) {
        (Estimand::Ate, 1) => -w_ai * (1.0 - e_i),
        (Estimand::Ate, 0) => w_ai * e_i,
        (Estimand::Att, 1) => 0.0,
        (Estimand::Att, 0) => w_ai,
        (Estimand::Atc, 1) => -w_ai,
        (Estimand::Atc, 0) => 0.0,
        (Estimand::Ato, 1) => -w_ai * e_i,
        (Estimand::Ato, 0) => w_ai * (1.0 - e_i),
        _ => 0.0,
    }
}

/// Fit logistic propensity scores and estimate IPW treatment effect with exact
/// stacked M-estimation sandwich standard errors.
pub fn estimate_ipw(data: &ObservationalData, config: &IpwConfig) -> Result<IpwEstimate> {
    let propensity = fit_propensity_logistic(data, &config.logistic_config)?;
    estimate_ipw_from_propensity(data, &propensity, config)
}

/// Estimate IPW treatment effect using an already-fitted [`PropensityModel`].
pub fn estimate_ipw_from_propensity(
    data: &ObservationalData,
    propensity: &PropensityModel,
    config: &IpwConfig,
) -> Result<IpwEstimate> {
    let n = data.n_obs();
    if propensity.propensity_scores.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: propensity.propensity_scores.len(),
            context: "ipw::estimate_ipw_from_propensity propensity_scores".to_string(),
        });
    }

    let design = data.design_matrix(propensity.include_intercept)?;
    let k = design.ncols();
    if propensity.coefficients.len() != k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: propensity.coefficients.len(),
            context: "ipw::estimate_ipw_from_propensity design columns".to_string(),
        });
    }

    let y = data.y();
    let d = data.d();
    let resolved = apply_trim_policy(&propensity.propensity_scores, config.trim_policy)?;
    let ipw_weights = build_weights_from_resolved(d, &resolved, config.estimand)?;

    let w1 = &ipw_weights.w_treated;
    let w0 = &ipw_weights.w_control;
    let e_eff = &resolved.e_eff;
    let nf = n as f64;

    let sum_w1 = neumaier_sum(w1);
    let sum_w0 = neumaier_sum(w0);
    if sum_w1 <= 0.0 || sum_w0 <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "IPW arm weight sum is zero after trimming".to_string(),
        });
    }

    let mut w1_y_acc = NeumaierAccumulator::new();
    let mut w0_y_acc = NeumaierAccumulator::new();
    for i in 0..n {
        w1_y_acc.add(w1[i] * y[i]);
        w0_y_acc.add(w0[i] * y[i]);
    }
    let sum_w1_y = w1_y_acc.finish();
    let sum_w0_y = w0_y_acc.finish();

    let mut n_ret = 0usize;
    let mut n1_ret = 0usize;
    let mut n0_ret = 0usize;
    let mut h_vals = vec![0.0_f64; n];
    let mut sum_h_acc = NeumaierAccumulator::new();
    for i in 0..n {
        if resolved.retained[i] {
            n_ret += 1;
            if d[i] == 1 {
                n1_ret += 1;
            } else {
                n0_ret += 1;
            }
            let hi = e_eff[i] * (1.0 - e_eff[i]);
            h_vals[i] = hi;
            sum_h_acc.add(hi);
        }
    }
    if n_ret == 0 || n1_ret == 0 || n0_ret == 0 {
        return Err(IpwError::PositivityViolation {
            detail: "insufficient retained treated or control observations after trimming"
                .to_string(),
        });
    }
    let sum_h = sum_h_acc.finish();
    let design_slice = design.as_slice();

    // Point estimates and cross-derivative rhs = N * (effective H_tau_beta)^T.
    // Note: J_{beta,beta}^{-1} = N * I(beta)^{-1}, so H_tau_beta * J_{beta,beta}^{-1}
    // = (N * H_tau_beta) * I(beta)^{-1}.
    let (mu1, mu0, phi_no_ps, n_h_tau_beta) = match config.normalization {
        IpwNormalization::Hajek => {
            let mu1 = sum_w1_y / sum_w1;
            let mu0 = sum_w0_y / sum_w0;
            let bar_w1 = sum_w1 / nf;
            let bar_w0 = sum_w0 / nf;

            let mut phi_no_ps = Vec::with_capacity(n);
            let mut n_h = vec![0.0_f64; k];
            for i in 0..n {
                let term = (w1[i] * (y[i] - mu1)) / bar_w1 - (w0[i] * (y[i] - mu0)) / bar_w0;
                phi_no_ps.push(term);
                if resolved.deriv_active[i] {
                    let row = &design_slice[i * k..(i + 1) * k];
                    let c1 = if d[i] == 1 {
                        (y[i] - mu1) * dw_dbeta_scalar(config.estimand, 1, w1[i], e_eff[i]) / bar_w1
                    } else {
                        0.0
                    };
                    let c0 = if d[i] == 0 {
                        (y[i] - mu0) * dw_dbeta_scalar(config.estimand, 0, w0[i], e_eff[i]) / bar_w0
                    } else {
                        0.0
                    };
                    let factor = c1 - c0;
                    if factor != 0.0 {
                        axpy_unrolled4(&mut n_h, factor, row);
                    }
                }
            }
            (mu1, mu0, phi_no_ps, n_h)
        }
        IpwNormalization::HorvitzThompson => match config.estimand {
            Estimand::Ate => {
                let n_ret_f = n_ret as f64;
                let r_bar = n_ret_f / nf;
                let mu1 = sum_w1_y / n_ret_f;
                let mu0 = sum_w0_y / n_ret_f;
                let tau = mu1 - mu0;

                let mut phi_no_ps = Vec::with_capacity(n);
                let mut n_h = vec![0.0_f64; k];
                for i in 0..n {
                    let term = if resolved.retained[i] {
                        ((w1[i] - w0[i]) * y[i] - tau) / r_bar
                    } else {
                        0.0
                    };
                    phi_no_ps.push(term);
                    if resolved.deriv_active[i] {
                        let row = &design_slice[i * k..(i + 1) * k];
                        let factor = if d[i] == 1 {
                            y[i] * dw_dbeta_scalar(Estimand::Ate, 1, w1[i], e_eff[i]) / r_bar
                        } else {
                            -y[i] * dw_dbeta_scalar(Estimand::Ate, 0, w0[i], e_eff[i]) / r_bar
                        };
                        axpy_unrolled4(&mut n_h, factor, row);
                    }
                }
                (mu1, mu0, phi_no_ps, n_h)
            }
            Estimand::Att => {
                let n1_f = n1_ret as f64;
                let p_ret = n1_f / nf;
                let mu1 = sum_w1_y / n1_f;
                let mu0 = sum_w0_y / n1_f;
                let tau = mu1 - mu0;

                let mut phi_no_ps = Vec::with_capacity(n);
                let mut n_h = vec![0.0_f64; k];
                for i in 0..n {
                    let term = if resolved.retained[i] {
                        let di = d[i] as f64;
                        (di * (y[i] - tau) - w0[i] * y[i]) / p_ret
                    } else {
                        0.0
                    };
                    phi_no_ps.push(term);
                    if resolved.deriv_active[i] && d[i] == 0 {
                        let row = &design_slice[i * k..(i + 1) * k];
                        let factor = -(w0[i] * y[i]) / p_ret;
                        axpy_unrolled4(&mut n_h, factor, row);
                    }
                }
                (mu1, mu0, phi_no_ps, n_h)
            }
            Estimand::Atc => {
                let n0_f = n0_ret as f64;
                let q_ret = n0_f / nf;
                let mu1 = sum_w1_y / n0_f;
                let mu0 = sum_w0_y / n0_f;
                let tau = mu1 - mu0;

                let mut phi_no_ps = Vec::with_capacity(n);
                let mut n_h = vec![0.0_f64; k];
                for i in 0..n {
                    let term = if resolved.retained[i] {
                        let ci = (1 - d[i]) as f64;
                        (w1[i] * y[i] - ci * (y[i] + tau)) / q_ret
                    } else {
                        0.0
                    };
                    phi_no_ps.push(term);
                    if resolved.deriv_active[i] && d[i] == 1 {
                        let row = &design_slice[i * k..(i + 1) * k];
                        let factor = -(w1[i] * y[i]) / q_ret;
                        axpy_unrolled4(&mut n_h, factor, row);
                    }
                }
                (mu1, mu0, phi_no_ps, n_h)
            }
            Estimand::Ato => {
                if sum_h <= 0.0 {
                    return Err(IpwError::PositivityViolation {
                        detail: "sum of overlap tilting weights h_i is zero".to_string(),
                    });
                }
                let theta_h = sum_h / nf;
                let mu1 = sum_w1_y / sum_h;
                let mu0 = sum_w0_y / sum_h;
                let tau = mu1 - mu0;

                let mut phi_no_ps = Vec::with_capacity(n);
                let mut n_h = vec![0.0_f64; k];
                for i in 0..n {
                    let term = if resolved.retained[i] {
                        ((w1[i] - w0[i]) * y[i] - h_vals[i] * tau) / theta_h
                    } else {
                        0.0
                    };
                    phi_no_ps.push(term);
                    if resolved.deriv_active[i] {
                        let row = &design_slice[i * k..(i + 1) * k];
                        let ei = e_eff[i];
                        let dh_deta = h_vals[i] * (1.0 - 2.0 * ei);
                        let factor = (if d[i] == 1 {
                            -w1[i] * ei * y[i]
                        } else {
                            -w0[i] * (1.0 - ei) * y[i]
                        } - tau * dh_deta)
                            / theta_h;
                        axpy_unrolled4(&mut n_h, factor, row);
                    }
                }
                (mu1, mu0, phi_no_ps, n_h)
            }
        },
    };

    let tau = mu1 - mu0;

    // Solve I(beta) * u = N * H_{tau,beta}^T exactly (equilibrated Cholesky -> LU,
    // falling back to preconditioned cov_mle * rhs if raw Fisher is extremely scaled).
    let u = solve_spd_exact(&propensity.fisher_info, &n_h_tau_beta)
        .or_else(|_| propensity.cov_mle.matvec(&n_h_tau_beta))?;

    // For ridge-penalized propensity MLE (lambda > 0), the per-observation score is
    // psi_{beta,i} = (D_i - e_i) x_i - (lambda / N) P beta, which sums to zero identically.
    let ridge_shift = if propensity.ridge_lambda > 0.0 {
        let start = if propensity.include_intercept { 1 } else { 0 };
        let mut pen_dot = 0.0_f64;
        for (&c, &uj) in propensity.coefficients[start..k]
            .iter()
            .zip(u[start..k].iter())
        {
            pen_dot += c * uj;
        }
        (propensity.ridge_lambda / nf) * pen_dot
    } else {
        0.0
    };

    let ps_raw = &propensity.propensity_scores;
    let mut influence_function = vec![0.0_f64; n];
    let n_threads = worker_count(n, 8192);
    let (sum_sq_m, sum_sq_f) = if n_threads == 1 {
        let mut sq_m_est = NeumaierAccumulator::new();
        let mut sq_fixed = NeumaierAccumulator::new();
        for i in 0..n {
            let row = &design_slice[i * k..(i + 1) * k];
            let score_proj = ((d[i] as f64) - ps_raw[i]) * dot_unrolled4(row, &u) - ridge_shift;
            let phi_i = phi_no_ps[i] + score_proj;
            influence_function[i] = phi_i;
            sq_m_est.add(phi_i * phi_i);
            sq_fixed.add(phi_no_ps[i] * phi_no_ps[i]);
        }
        (sq_m_est.finish(), sq_fixed.finish())
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let u_ref = &u;
        let phi_no_ref = &phi_no_ps;
        let partials: Vec<(f64, f64)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rest_if = influence_function.as_mut_slice();
            let mut start = 0usize;
            while start < n && !rest_if.is_empty() {
                let take = chunk_rows.min(rest_if.len());
                let (if_chunk, tail) = rest_if.split_at_mut(take);
                rest_if = tail;
                let sub_x = &design_slice[start * k..(start + take) * k];
                let sub_d = &d[start..start + take];
                let sub_ps = &ps_raw[start..start + take];
                let sub_phi0 = &phi_no_ref[start..start + take];
                handles.push(s.spawn(move || {
                    let mut sq_m = NeumaierAccumulator::new();
                    let mut sq_f = NeumaierAccumulator::new();
                    for local_i in 0..take {
                        let row = &sub_x[local_i * k..(local_i + 1) * k];
                        let score_proj = ((sub_d[local_i] as f64) - sub_ps[local_i])
                            * dot_unrolled4(row, u_ref)
                            - ridge_shift;
                        let p0 = sub_phi0[local_i];
                        let phi_i = p0 + score_proj;
                        if_chunk[local_i] = phi_i;
                        sq_m.add(phi_i * phi_i);
                        sq_f.add(p0 * p0);
                    }
                    (sq_m.finish(), sq_f.finish())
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
        let mut sq_m = NeumaierAccumulator::new();
        let mut sq_f = NeumaierAccumulator::new();
        for (m, f) in partials {
            sq_m.add(m);
            sq_f.add(f);
        }
        (sq_m.finish(), sq_f.finish())
    };

    let inv_n2 = 1.0 / (nf * nf);
    let se_m_est = (sum_sq_m * inv_n2).max(0.0).sqrt();
    let se_fixed_weights = (sum_sq_f * inv_n2).max(0.0).sqrt();

    let inference_m_est = InferenceSummary::from_estimate_se(tau, se_m_est, config.alpha)?;
    let inference_fixed = InferenceSummary::from_estimate_se(tau, se_fixed_weights, config.alpha)?;

    Ok(IpwEstimate {
        estimand: config.estimand,
        normalization: config.normalization,
        mu1,
        mu0,
        inference_m_est,
        inference_fixed,
        se_m_est,
        se_fixed_weights,
        influence_function,
        weights: ipw_weights,
        propensity: propensity.clone(),
    })
}
