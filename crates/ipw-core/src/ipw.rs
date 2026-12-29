//! Horvitz-Thompson and Hajek Inverse Probability Weighting (IPW) estimators for
//! ATE, ATT, ATC, and ATO (Li, Morgan & Zaslavsky, 2018 overlap weights), with
//! exact stacked M-estimation sandwich standard errors accounting for first-stage
//! propensity score estimation.

use std::sync::{Barrier, Mutex};
use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, solve_spd_exact, worker_count, NeumaierAccumulator,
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

    let p = data.n_features();
    let inc_int = propensity.include_intercept;
    let k = p + usize::from(inc_int);
    if propensity.coefficients.len() != k {
        return Err(IpwError::DimensionMismatch {
            expected: k,
            actual: propensity.coefficients.len(),
            context: "ipw::estimate_ipw_from_propensity design columns".to_string(),
        });
    }

    let y = data.y();
    let d = data.d();
    let is_trim_none = matches!(config.trim_policy, TrimPolicy::None);
    let owned_trim = if is_trim_none {
        for (idx, &e) in propensity.propensity_scores.iter().enumerate() {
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
        None
    } else {
        Some(apply_trim_policy(
            &propensity.propensity_scores,
            config.trim_policy,
        )?)
    };
    let e_eff: &[f64] = match owned_trim {
        Some(ref rt) => &rt.e_eff,
        None => &propensity.propensity_scores,
    };
    let retained_opt: Option<&[bool]> = owned_trim.as_ref().map(|rt| rt.retained.as_slice());
    let deriv_opt: Option<&[bool]> = owned_trim.as_ref().map(|rt| rt.deriv_active.as_slice());
    let n_trimmed = owned_trim.as_ref().map_or(0, |rt| rt.n_trimmed);

    // Single fused pass building w_treated, w_control, weights, ESS accumulators, and y-weighted sums.
    let mut w_treated = vec![0.0_f64; n];
    let mut w_control = vec![0.0_f64; n];
    let mut weights_all = vec![0.0_f64; n];
    let mut sum_wt = NeumaierAccumulator::new();
    let mut sum_wt_sq = NeumaierAccumulator::new();
    let mut sum_wc = NeumaierAccumulator::new();
    let mut sum_wc_sq = NeumaierAccumulator::new();
    let mut w1_y_acc = NeumaierAccumulator::new();
    let mut w0_y_acc = NeumaierAccumulator::new();
    let mut sum_h_acc = NeumaierAccumulator::new();
    let mut n_ret = 0usize;
    let mut n1_ret = 0usize;
    let mut n0_ret = 0usize;
    let estimand = config.estimand;

    for i in 0..n {
        let di = d[i];
        if di > 1 {
            return Err(IpwError::InvalidTreatment {
                detail: format!("non-binary treatment {di} at index {i}"),
            });
        }
        if let Some(ret) = retained_opt {
            if !ret[i] {
                continue;
            }
        }
        n_ret += 1;
        let e = e_eff[i];
        let yi = y[i];
        sum_h_acc.add(e * (1.0 - e));
        if di == 1 {
            n1_ret += 1;
            let w = match estimand {
                Estimand::Ate => {
                    if e <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("treated unit {i} has propensity score {e} <= 0"),
                        });
                    }
                    1.0 / e
                }
                Estimand::Att => 1.0,
                Estimand::Atc => {
                    if e <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("treated unit {i} has propensity score {e} <= 0"),
                        });
                    }
                    (1.0 - e) / e
                }
                Estimand::Ato => 1.0 - e,
            };
            w_treated[i] = w;
            weights_all[i] = w;
            sum_wt.add(w);
            sum_wt_sq.add(w * w);
            w1_y_acc.add(w * yi);
        } else {
            n0_ret += 1;
            let w = match estimand {
                Estimand::Ate => {
                    let om = 1.0 - e;
                    if om <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("control unit {i} has propensity score {e} >= 1"),
                        });
                    }
                    1.0 / om
                }
                Estimand::Att => {
                    let om = 1.0 - e;
                    if om <= 0.0 {
                        return Err(IpwError::PositivityViolation {
                            detail: format!("control unit {i} has propensity score {e} >= 1"),
                        });
                    }
                    e / om
                }
                Estimand::Atc => 1.0,
                Estimand::Ato => e,
            };
            w_control[i] = w;
            weights_all[i] = w;
            sum_wc.add(w);
            sum_wc_sq.add(w * w);
            w0_y_acc.add(w * yi);
        }
    }

    if n_ret == 0 || n1_ret == 0 || n0_ret == 0 {
        return Err(IpwError::PositivityViolation {
            detail: "insufficient retained treated or control observations after trimming"
                .to_string(),
        });
    }
    let sum_w1 = sum_wt.finish();
    let sum_w1_sq = sum_wt_sq.finish();
    let sum_w0 = sum_wc.finish();
    let sum_w0_sq = sum_wc_sq.finish();
    if sum_w1 <= 0.0 || sum_w0 <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "IPW arm weight sum is zero after trimming".to_string(),
        });
    }
    let ess_treated = if sum_w1_sq <= 0.0 {
        0.0
    } else {
        (sum_w1 * sum_w1) / sum_w1_sq
    };
    let ess_control = if sum_w0_sq <= 0.0 {
        0.0
    } else {
        (sum_w0 * sum_w0) / sum_w0_sq
    };
    let ipw_weights = IpwWeights {
        estimand,
        w_treated,
        w_control,
        weights: weights_all,
        ess_treated,
        ess_control,
        n_trimmed,
    };

    let w1 = &ipw_weights.w_treated;
    let w0 = &ipw_weights.w_control;
    let nf = n as f64;
    let sum_w1_y = w1_y_acc.finish();
    let sum_w0_y = w0_y_acc.finish();
    let sum_h = sum_h_acc.finish();
    let x_slice = data.x().as_slice();

    // Point estimates and cross-derivative rhs = N * (effective H_tau_beta)^T.
    let (mu1, mu0) = match config.normalization {
        IpwNormalization::Hajek => (sum_w1_y / sum_w1, sum_w0_y / sum_w0),
        IpwNormalization::HorvitzThompson => match estimand {
            Estimand::Ate => {
                let n_ret_f = n_ret as f64;
                (sum_w1_y / n_ret_f, sum_w0_y / n_ret_f)
            }
            Estimand::Att => {
                let n1_f = n1_ret as f64;
                (sum_w1_y / n1_f, sum_w0_y / n1_f)
            }
            Estimand::Atc => {
                let n0_f = n0_ret as f64;
                (sum_w1_y / n0_f, sum_w0_y / n0_f)
            }
            Estimand::Ato => {
                if sum_h <= 0.0 {
                    return Err(IpwError::PositivityViolation {
                        detail: "sum of overlap tilting weights h_i is zero".to_string(),
                    });
                }
                (sum_w1_y / sum_h, sum_w0_y / sum_h)
            }
        },
    };
    let tau = mu1 - mu0;
    let bar_w1 = sum_w1 / nf;
    let bar_w0 = sum_w0 / nf;
    let r_bar = (n_ret as f64) / nf;
    let p_ret = (n1_ret as f64) / nf;
    let q_ret = (n0_ret as f64) / nf;
    let theta_h = sum_h / nf;
    let normalization = config.normalization;

    let eval_chunk = |start: usize, phi_out: &mut [f64], n_h_out: &mut [f64]| {
        n_h_out.fill(0.0);
        for (local_i, slot) in phi_out.iter_mut().enumerate() {
            let i = start + local_i;
            let yi = y[i];
            let di = d[i];
            let ei = e_eff[i];
            let is_ret = retained_opt.is_none_or(|r| r[i]);
            let is_deriv = deriv_opt.is_none_or(|da| da[i]);
            let (term, factor) = match normalization {
                IpwNormalization::Hajek => {
                    let t = (w1[i] * (yi - mu1)) / bar_w1 - (w0[i] * (yi - mu0)) / bar_w0;
                    let f = if is_deriv {
                        if di == 1 {
                            (yi - mu1) * dw_dbeta_scalar(estimand, 1, w1[i], ei) / bar_w1
                        } else {
                            -(yi - mu0) * dw_dbeta_scalar(estimand, 0, w0[i], ei) / bar_w0
                        }
                    } else {
                        0.0
                    };
                    (t, f)
                }
                IpwNormalization::HorvitzThompson => match estimand {
                    Estimand::Ate => {
                        let t = if is_ret {
                            ((w1[i] - w0[i]) * yi - tau) / r_bar
                        } else {
                            0.0
                        };
                        let f = if is_deriv {
                            if di == 1 {
                                yi * dw_dbeta_scalar(Estimand::Ate, 1, w1[i], ei) / r_bar
                            } else {
                                -yi * dw_dbeta_scalar(Estimand::Ate, 0, w0[i], ei) / r_bar
                            }
                        } else {
                            0.0
                        };
                        (t, f)
                    }
                    Estimand::Att => {
                        let t = if is_ret {
                            ((di as f64) * (yi - tau) - w0[i] * yi) / p_ret
                        } else {
                            0.0
                        };
                        let f = if is_deriv && di == 0 {
                            -(w0[i] * yi) / p_ret
                        } else {
                            0.0
                        };
                        (t, f)
                    }
                    Estimand::Atc => {
                        let t = if is_ret {
                            let ci = (1 - di) as f64;
                            (w1[i] * yi - ci * (yi + tau)) / q_ret
                        } else {
                            0.0
                        };
                        let f = if is_deriv && di == 1 {
                            -(w1[i] * yi) / q_ret
                        } else {
                            0.0
                        };
                        (t, f)
                    }
                    Estimand::Ato => {
                        let hi = ei * (1.0 - ei);
                        let t = if is_ret {
                            ((w1[i] - w0[i]) * yi - hi * tau) / theta_h
                        } else {
                            0.0
                        };
                        let f = if is_deriv {
                            let dh_deta = hi * (1.0 - 2.0 * ei);
                            (if di == 1 {
                                -w1[i] * ei * yi
                            } else {
                                -w0[i] * (1.0 - ei) * yi
                            } - tau * dh_deta)
                                / theta_h
                        } else {
                            0.0
                        };
                        (t, f)
                    }
                },
            };
            *slot = term;
            if factor != 0.0 {
                let row = &x_slice[i * p..(i + 1) * p];
                if inc_int {
                    n_h_out[0] += factor;
                    axpy_unrolled4(&mut n_h_out[1..k], factor, row);
                } else {
                    axpy_unrolled4(n_h_out, factor, row);
                }
            }
        }
    };

    let mut influence_function = vec![0.0_f64; n];
    let ps_raw = &propensity.propensity_scores;
    let n_threads = worker_count(n, 16384);
    let (sum_sq_m, sum_sq_f) = if n_threads == 1 {
        let mut n_h_tau_beta = vec![0.0_f64; k];
        eval_chunk(0, &mut influence_function, &mut n_h_tau_beta);
        let u = solve_spd_exact(&propensity.fisher_info, &n_h_tau_beta)
            .or_else(|_| propensity.cov_mle.matvec(&n_h_tau_beta))?;
        let ridge_shift = if propensity.ridge_lambda > 0.0 {
            let start = if inc_int { 1 } else { 0 };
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
        let u0 = if inc_int { u[0] } else { 0.0 };
        let u_slopes: &[f64] = if inc_int { &u[1..k] } else { &u[..p] };
        let mut sq_m_est = NeumaierAccumulator::new();
        let mut sq_fixed = NeumaierAccumulator::new();
        for i in 0..n {
            let row = &x_slice[i * p..(i + 1) * p];
            let x_dot_u = u0 + dot_unrolled4(row, u_slopes);
            let score_proj = ((d[i] as f64) - ps_raw[i]) * x_dot_u - ridge_shift;
            let p0 = influence_function[i];
            let phi_i = p0 + score_proj;
            influence_function[i] = phi_i;
            sq_m_est.add(phi_i * phi_i);
            sq_fixed.add(p0 * p0);
        }
        (sq_m_est.finish(), sq_fixed.finish())
    } else {
        // Single thread::scope with 2 Barriers bridging Pass 1 (H_tau_beta) -> Cholesky solve -> Pass 2 (influence_function).
        let chunk_rows = n.div_ceil(n_threads);
        let active_t = n.div_ceil(chunk_rows);
        let barrier1 = Barrier::new(active_t);
        let barrier2 = Barrier::new(active_t);
        let nh_slots = Mutex::new(vec![0.0_f64; active_t * k]);
        let solved_u: Mutex<Result<(Vec<f64>, f64)>> = Mutex::new(Ok((Vec::new(), 0.0)));
        let partials = Mutex::new(vec![(0.0_f64, 0.0_f64); active_t]);
        let eval_ref = &eval_chunk;
        let b1_ref = &barrier1;
        let b2_ref = &barrier2;
        let nh_ref = &nh_slots;
        let u_ref = &solved_u;
        let part_ref = &partials;

        let main_take = chunk_rows.min(n);
        let (main_if, mut rest_if) = influence_function.split_at_mut(main_take);
        thread::scope(|s| {
            let mut start = main_take;
            for tid in 1..active_t {
                let take = chunk_rows.min(rest_if.len());
                let (if_chunk, tail) = rest_if.split_at_mut(take);
                rest_if = tail;
                let sub_x = &x_slice[start * p..(start + take) * p];
                let sub_d = &d[start..start + take];
                let sub_ps = &ps_raw[start..start + take];
                s.spawn(move || {
                    let mut local_nh = vec![0.0_f64; k];
                    eval_ref(start, if_chunk, &mut local_nh);
                    {
                        let mut guard = nh_ref.lock().unwrap_or_else(|e| e.into_inner());
                        guard[tid * k..(tid + 1) * k].copy_from_slice(&local_nh);
                    }
                    b1_ref.wait();
                    b2_ref.wait();
                    let (u_vec, ridge_shift) = {
                        let guard = u_ref.lock().unwrap_or_else(|e| e.into_inner());
                        match guard.as_ref() {
                            Ok((uv, rs)) => (uv.clone(), *rs),
                            Err(_) => return,
                        }
                    };
                    let u0 = if inc_int { u_vec[0] } else { 0.0 };
                    let u_slopes: &[f64] = if inc_int { &u_vec[1..k] } else { &u_vec[..p] };
                    let mut sq_m = NeumaierAccumulator::new();
                    let mut sq_f = NeumaierAccumulator::new();
                    for local_i in 0..take {
                        let row = &sub_x[local_i * p..(local_i + 1) * p];
                        let x_dot_u = u0 + dot_unrolled4(row, u_slopes);
                        let score_proj =
                            ((sub_d[local_i] as f64) - sub_ps[local_i]) * x_dot_u - ridge_shift;
                        let p0 = if_chunk[local_i];
                        let phi_i = p0 + score_proj;
                        if_chunk[local_i] = phi_i;
                        sq_m.add(phi_i * phi_i);
                        sq_f.add(p0 * p0);
                    }
                    let mut pg = part_ref.lock().unwrap_or_else(|e| e.into_inner());
                    pg[tid] = (sq_m.finish(), sq_f.finish());
                });
                start += take;
            }
            let mut local_nh = vec![0.0_f64; k];
            eval_ref(0, main_if, &mut local_nh);
            {
                let mut guard = nh_ref.lock().unwrap_or_else(|e| e.into_inner());
                guard[..k].copy_from_slice(&local_nh);
            }
            b1_ref.wait();
            let mut n_h_tau_beta = vec![0.0_f64; k];
            {
                let guard = nh_ref.lock().unwrap_or_else(|e| e.into_inner());
                n_h_tau_beta.copy_from_slice(&guard[..k]);
                for t in 1..active_t {
                    axpy_unrolled4(&mut n_h_tau_beta, 1.0, &guard[t * k..(t + 1) * k]);
                }
            }
            let res_u = solve_spd_exact(&propensity.fisher_info, &n_h_tau_beta)
                .or_else(|_| propensity.cov_mle.matvec(&n_h_tau_beta))
                .map(|uv| {
                    let rs = if propensity.ridge_lambda > 0.0 {
                        let start_c = if inc_int { 1 } else { 0 };
                        let mut pen_dot = 0.0_f64;
                        for (&c, &uj) in propensity.coefficients[start_c..k]
                            .iter()
                            .zip(uv[start_c..k].iter())
                        {
                            pen_dot += c * uj;
                        }
                        (propensity.ridge_lambda / nf) * pen_dot
                    } else {
                        0.0
                    };
                    (uv, rs)
                });
            let u_pair = match res_u {
                Ok(pair) => {
                    let mut ug = u_ref.lock().unwrap_or_else(|e| e.into_inner());
                    *ug = Ok(pair.clone());
                    Some(pair)
                }
                Err(err) => {
                    let mut ug = u_ref.lock().unwrap_or_else(|e| e.into_inner());
                    *ug = Err(err);
                    None
                }
            };
            b2_ref.wait();
            if let Some((u_vec, ridge_shift)) = u_pair {
                let u0 = if inc_int { u_vec[0] } else { 0.0 };
                let u_slopes: &[f64] = if inc_int { &u_vec[1..k] } else { &u_vec[..p] };
                let mut sq_m = NeumaierAccumulator::new();
                let mut sq_f = NeumaierAccumulator::new();
                for local_i in 0..main_take {
                    let row = &x_slice[local_i * p..(local_i + 1) * p];
                    let x_dot_u = u0 + dot_unrolled4(row, u_slopes);
                    let score_proj =
                        ((d[local_i] as f64) - ps_raw[local_i]) * x_dot_u - ridge_shift;
                    let p0 = main_if[local_i];
                    let phi_i = p0 + score_proj;
                    main_if[local_i] = phi_i;
                    sq_m.add(phi_i * phi_i);
                    sq_f.add(p0 * p0);
                }
                let mut pg = part_ref.lock().unwrap_or_else(|e| e.into_inner());
                pg[0] = (sq_m.finish(), sq_f.finish());
            }
        });
        solved_u.into_inner().unwrap_or_else(|e| e.into_inner())?;
        let mut sq_m = NeumaierAccumulator::new();
        let mut sq_f = NeumaierAccumulator::new();
        for (m, f) in partials.into_inner().unwrap_or_else(|e| e.into_inner()) {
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
