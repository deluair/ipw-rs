//! Robins, Rotnitzky & Zhao (1994, *JASA*) Doubly Robust Augmented Inverse Probability
//! Weighting (AIPW) for ATE, ATT, ATC, and ATO, with exact semiparametric efficient
//! influence function (EIF) SEs, misspecification-robust stacked M-estimation SEs,
//! and optional stratified $K$-fold cross-fitting (Chernozhukov et al., 2018).

use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::ipw::{apply_trim_policy, build_weights_from_resolved};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, gram_accumulate_row_tile, qr_ols, qr_ols_indexed,
    solve_spd_exact, weighted_gram, worker_count, Matrix, NeumaierAccumulator,
};
use crate::propensity::{
    fit_logistic_raw, fit_propensity_logistic, predict_logistic, LogisticConfig, PropensityModel,
    TrimPolicy,
};
use crate::rng::stratified_kfold_indices;
use crate::stats::{sigmoid, InferenceSummary};

/// Parametric outcome regression specification for $\hat{m}_a(x) = \widehat{\mathbb{E}}[Y \mid X = x, D = a]$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutcomeModelSpec {
    /// Linear Ordinary Least Squares (solved via Householder QR).
    LinearOls,
    /// Binary logistic regression MLE (for $Y_i \in \{0, 1\}$, solved via analytic Hessian).
    LogisticMle,
}

/// Configuration for Doubly Robust AIPW estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AipwConfig {
    /// Target causal estimand (`Ate`, `Att`, `Atc`, or `Ato`).
    pub estimand: Estimand,
    /// Outcome model family (`LinearOls` default; `LogisticMle` for binary outcomes).
    pub outcome_model: OutcomeModelSpec,
    /// Whether to include an intercept in outcome regressions (default `true`).
    pub include_intercept: bool,
    /// Use Hajek-normalized augmentation weights instead of canonical $1/N$ RRZ weights (default `false`).
    pub normalize_weights: bool,
    /// Apply small-sample $N/(N-1)$ multiplier to EIF variance (default `false` for $1/N^2$ parity).
    pub dof_correction: bool,
    /// Optional stratified $K$-fold cross-fitting ($K \ge 2$); `None` runs classical full-sample RRZ (1994).
    pub cross_fit_folds: Option<usize>,
    /// Deterministic PRNG seed for stratified cross-fitting folds.
    pub cross_fit_seed: u64,
    /// Propensity score trimming policy.
    pub trim_policy: TrimPolicy,
    /// First-stage logistic propensity score configuration.
    pub logistic_config: LogisticConfig,
    /// Nominal significance level $\alpha$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for AipwConfig {
    fn default() -> Self {
        Self {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LinearOls,
            include_intercept: true,
            normalize_weights: false,
            dof_correction: false,
            cross_fit_folds: None,
            cross_fit_seed: 20_261_228,
            trim_policy: TrimPolicy::None,
            logistic_config: LogisticConfig::default(),
            alpha: 0.05,
        }
    }
}

/// Fitted outcome regression models and counterfactual predictions $\hat{m}_1(x_i), \hat{m}_0(x_i)$.
#[derive(Debug, Clone)]
pub struct OutcomeModelFit {
    /// Model family used.
    pub spec: OutcomeModelSpec,
    /// Treated-arm regression parameters $\hat{\gamma}_1$ (`None` under cross-fitting or ATT).
    pub gamma_treated: Option<Vec<f64>>,
    /// Control-arm regression parameters $\hat{\gamma}_0$ (`None` under cross-fitting or ATC).
    pub gamma_control: Option<Vec<f64>>,
    /// Predicted $\hat{m}_1(x_i)$ for all $i = 1, \dots, N$ (zeros if unused by ATT).
    pub m1_hat: Vec<f64>,
    /// Predicted $\hat{m}_0(x_i)$ for all $i = 1, \dots, N$ (zeros if unused by ATC).
    pub m0_hat: Vec<f64>,
}

/// Complete Doubly Robust AIPW estimation result.
#[derive(Debug, Clone)]
pub struct AipwEstimate {
    /// Target causal estimand.
    pub estimand: Estimand,
    /// Estimated treated potential outcome mean $\hat{\mu}_1$.
    pub mu1: f64,
    /// Estimated control potential outcome mean $\hat{\mu}_0$.
    pub mu0: f64,
    /// Primary Wald inference summary using the exact semiparametric efficient influence function (EIF).
    pub inference_eif: InferenceSummary,
    /// Misspecification-robust stacked M-estimation inference summary (populated in full-sample mode).
    pub inference_m_est: Option<InferenceSummary>,
    /// Exact EIF standard error $\widehat{\operatorname{SE}}_{\text{EIF}}(\hat{\tau})$.
    pub se_eif: f64,
    /// Stacked M-estimation sandwich standard error (`Some` in full-sample parametric mode).
    pub se_m_est: Option<f64>,
    /// Per-observation efficient influence function values $\psi^{\text{EIF}}_i$, length $N$.
    pub eif: Vec<f64>,
    /// Propensity scores $\hat{e}_i$ used in augmentation (out-of-fold if cross-fitted).
    pub propensity_scores: Vec<f64>,
    /// Fitted outcome regressions and counterfactual predictions.
    pub outcome_fit: OutcomeModelFit,
    /// Kish effective sample size of implied IPW weights among treated units.
    pub ess_treated: f64,
    /// Kish effective sample size of implied IPW weights among control units.
    pub ess_control: f64,
    /// Whether stratified $K$-fold cross-fitting was used.
    pub cross_fitted: bool,
    /// Number of folds $K$ if cross-fitted.
    pub n_folds: Option<usize>,
}

fn extract_rows(mat: &Matrix, indices: &[usize]) -> Result<Matrix> {
    let k = mat.ncols();
    let mut data = Vec::with_capacity(indices.len() * k);
    for &idx in indices {
        data.extend_from_slice(mat.row(idx)?);
    }
    Matrix::from_vec(indices.len(), k, data)
}

fn fit_outcome_arm(
    design_all: &Matrix,
    y_all: &[f64],
    train_indices: &[usize],
    eval_indices: &[usize],
    names: &[String],
    config: &AipwConfig,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let x_tr = extract_rows(design_all, train_indices)?;
    let x_ev = extract_rows(design_all, eval_indices)?;
    match config.outcome_model {
        OutcomeModelSpec::LinearOls => {
            let y_tr: Vec<f64> = train_indices.iter().map(|&i| y_all[i]).collect();
            let gamma = qr_ols(&x_tr, &y_tr, None)?;
            let preds = x_ev.matvec(&gamma)?;
            Ok((gamma, preds))
        }
        OutcomeModelSpec::LogisticMle => {
            let mut y_tr_bin = Vec::with_capacity(train_indices.len());
            for &i in train_indices {
                let yi = y_all[i];
                if yi == 0.0 {
                    y_tr_bin.push(0u8);
                } else if yi == 1.0 {
                    y_tr_bin.push(1u8);
                } else {
                    return Err(IpwError::InvalidParameter {
                        name: "outcome_model".to_string(),
                        detail: format!(
                            "OutcomeModelSpec::LogisticMle requires binary outcomes in {{0, 1}}, got {yi} at index {i}"
                        ),
                    });
                }
            }
            let out_cfg = LogisticConfig {
                include_intercept: config.include_intercept,
                ..config.logistic_config
            };
            let fit = fit_logistic_raw(&x_tr, &y_tr_bin, names.to_vec(), &out_cfg)?;
            let (_, preds) = predict_logistic(&fit, &x_ev)?;
            Ok((fit.coefficients, preds))
        }
    }
}

fn fit_outcome_arm_full(
    design_all: &Matrix,
    y_all: &[f64],
    train_indices: &[usize],
    names: &[String],
    config: &AipwConfig,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let x_tr = extract_rows(design_all, train_indices)?;
    match config.outcome_model {
        OutcomeModelSpec::LinearOls => {
            let y_tr: Vec<f64> = train_indices.iter().map(|&i| y_all[i]).collect();
            let gamma = qr_ols(&x_tr, &y_tr, None)?;
            let preds = design_all.matvec(&gamma)?;
            Ok((gamma, preds))
        }
        OutcomeModelSpec::LogisticMle => {
            let mut y_tr_bin = Vec::with_capacity(train_indices.len());
            for &i in train_indices {
                let yi = y_all[i];
                if yi == 0.0 {
                    y_tr_bin.push(0u8);
                } else if yi == 1.0 {
                    y_tr_bin.push(1u8);
                } else {
                    return Err(IpwError::InvalidParameter {
                        name: "outcome_model".to_string(),
                        detail: format!(
                            "OutcomeModelSpec::LogisticMle requires binary outcomes in {{0, 1}}, got {yi} at index {i}"
                        ),
                    });
                }
            }
            let out_cfg = LogisticConfig {
                include_intercept: config.include_intercept,
                ..config.logistic_config
            };
            let fit = fit_logistic_raw(&x_tr, &y_tr_bin, names.to_vec(), &out_cfg)?;
            let lin = design_all.matvec(&fit.coefficients)?;
            let preds: Vec<f64> = lin.into_iter().map(sigmoid).collect();
            Ok((fit.coefficients, preds))
        }
    }
}

/// Build arm outcome negative Jacobian $I_{\gamma_a} = \sum_{D_i=a} \nu_{a,i} \tilde{x}_i \tilde{x}_i^\top + \lambda P$
/// (scaled by $N$, matching $I_\beta = N J_{\beta\beta}$).
fn outcome_information(
    design_out: &Matrix,
    d: &[u8],
    arm: u8,
    m_hat: &[f64],
    config: &AipwConfig,
) -> Result<Matrix> {
    let n = d.len();
    let mut weights = vec![0.0_f64; n];
    for i in 0..n {
        if d[i] == arm {
            weights[i] = match config.outcome_model {
                OutcomeModelSpec::LinearOls => 1.0,
                OutcomeModelSpec::LogisticMle => m_hat[i] * (1.0 - m_hat[i]),
            };
        }
    }
    let mut info = weighted_gram(design_out, &weights)?;
    if config.outcome_model == OutcomeModelSpec::LogisticMle
        && config.logistic_config.ridge_lambda > 0.0
    {
        let ky = info.ncols();
        let start = if config.include_intercept { 1 } else { 0 };
        for j in start..ky {
            let diag = info.get(j, j)?;
            info.set(j, j, diag + config.logistic_config.ridge_lambda)?;
        }
    }
    Ok(info)
}

#[allow(clippy::too_many_arguments)]
fn compute_stacked_m_est_se(
    data: &ObservationalData,
    ps_model: &PropensityModel,
    design_ps: &Matrix,
    design_out: &Matrix,
    e_eff: &[f64],
    retained: &[bool],
    deriv_active: &[bool],
    m1_hat: &[f64],
    m0_hat: &[f64],
    gamma_treated: Option<&[f64]>,
    gamma_control: Option<&[f64]>,
    eif: &[f64],
    tau: f64,
    config: &AipwConfig,
) -> Result<f64> {
    let n = data.n_obs();
    let nf = n as f64;
    let kp = design_ps.ncols();
    let ky = design_out.ncols();
    let y = data.y();
    let d = data.d();

    let mut n_ret = 0usize;
    let mut n1_ret = 0usize;
    let mut n0_ret = 0usize;
    let mut sum_h = 0.0_f64;
    let mut sum_h_mdiff = 0.0_f64;
    let mut sum_w1_ate = 0.0_f64;
    let mut sum_w0_ate = 0.0_f64;
    let mut sum_w0_att = 0.0_f64;
    let mut sum_w1_atc = 0.0_f64;
    let mut sum_w1_ato = 0.0_f64;
    let mut sum_w0_ato = 0.0_f64;
    let mut sum_w1_r1_ate = 0.0_f64;
    let mut sum_w0_r0_ate = 0.0_f64;
    let mut sum_w0_r0_att = 0.0_f64;
    let mut sum_w1_r1_atc = 0.0_f64;
    let mut sum_w1_r1_ato = 0.0_f64;
    let mut sum_w0_r0_ato = 0.0_f64;

    for i in 0..n {
        if !retained[i] {
            continue;
        }
        n_ret += 1;
        let ei = e_eff[i];
        let r1 = y[i] - m1_hat[i];
        let r0 = y[i] - m0_hat[i];
        let hi = ei * (1.0 - ei);
        sum_h += hi;
        sum_h_mdiff += hi * (m1_hat[i] - m0_hat[i]);
        if d[i] == 1 {
            n1_ret += 1;
            let w1a = 1.0 / ei;
            sum_w1_ate += w1a;
            sum_w1_r1_ate += w1a * r1;
            let w1c = (1.0 - ei) / ei;
            sum_w1_atc += w1c;
            sum_w1_r1_atc += w1c * r1;
            let w1o = 1.0 - ei;
            sum_w1_ato += w1o;
            sum_w1_r1_ato += w1o * r1;
        } else {
            n0_ret += 1;
            let w0a = 1.0 / (1.0 - ei);
            sum_w0_ate += w0a;
            sum_w0_r0_ate += w0a * r0;
            let w0t = ei / (1.0 - ei);
            sum_w0_att += w0t;
            sum_w0_r0_att += w0t * r0;
            let w0o = ei;
            sum_w0_ato += w0o;
            sum_w0_r0_ato += w0o * r0;
        }
    }

    let r_bar = (n_ret as f64) / nf;
    let p_ret = (n1_ret as f64) / nf;
    let q_ret = (n0_ret as f64) / nf;
    let theta_h = sum_h / nf;
    let tau_reg_ato = sum_h_mdiff / sum_h;

    let mut n_g_beta = vec![0.0_f64; kp];
    let mut n_g_gamma1 = vec![0.0_f64; ky];
    let mut n_g_gamma0 = vec![0.0_f64; ky];

    let need_g1 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Atc | Estimand::Ato
    );
    let need_g0 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Att | Estimand::Ato
    );

    for i in 0..n {
        if !retained[i] {
            continue;
        }
        let ei = e_eff[i];
        let di = d[i];
        let r1 = y[i] - m1_hat[i];
        let r0 = y[i] - m0_hat[i];
        let nu1 = match config.outcome_model {
            OutcomeModelSpec::LinearOls => 1.0,
            OutcomeModelSpec::LogisticMle => m1_hat[i] * (1.0 - m1_hat[i]),
        };
        let nu0 = match config.outcome_model {
            OutcomeModelSpec::LinearOls => 1.0,
            OutcomeModelSpec::LogisticMle => m0_hat[i] * (1.0 - m0_hat[i]),
        };

        let row_ps = design_ps.row(i)?;
        let row_out = design_out.row(i)?;

        let (f_beta, f_g1, f_g0) = match config.estimand {
            Estimand::Ate => {
                if !config.normalize_weights {
                    let fb = if deriv_active[i] {
                        let t1 = if di == 1 {
                            -((1.0 - ei) / ei) * r1
                        } else {
                            0.0
                        };
                        let t0 = if di == 0 {
                            -(ei / (1.0 - ei)) * r0
                        } else {
                            0.0
                        };
                        (t1 + t0) / r_bar
                    } else {
                        0.0
                    };
                    let fg1 = (1.0 - if di == 1 { 1.0 / ei } else { 0.0 }) * nu1 / r_bar;
                    let fg0 = -(1.0 - if di == 0 { 1.0 / (1.0 - ei) } else { 0.0 }) * nu0 / r_bar;
                    (fb, fg1, fg0)
                } else {
                    let bar_w1 = sum_w1_ate / nf;
                    let bar_w0 = sum_w0_ate / nf;
                    let r1_bar = sum_w1_r1_ate / sum_w1_ate;
                    let r0_bar = sum_w0_r0_ate / sum_w0_ate;
                    let fb = if deriv_active[i] {
                        let t1 = if di == 1 {
                            -((1.0 - ei) / ei) * (r1 - r1_bar) / bar_w1
                        } else {
                            0.0
                        };
                        let t0 = if di == 0 {
                            -(ei / (1.0 - ei)) * (r0 - r0_bar) / bar_w0
                        } else {
                            0.0
                        };
                        t1 + t0
                    } else {
                        0.0
                    };
                    let fg1 = (1.0 / r_bar - if di == 1 { 1.0 / (ei * bar_w1) } else { 0.0 }) * nu1;
                    let fg0 = -(1.0 / r_bar
                        - if di == 0 {
                            1.0 / ((1.0 - ei) * bar_w0)
                        } else {
                            0.0
                        })
                        * nu0;
                    (fb, fg1, fg0)
                }
            }
            Estimand::Att => {
                if !config.normalize_weights {
                    let fb = if deriv_active[i] && di == 0 {
                        -(ei / (1.0 - ei)) * r0 / p_ret
                    } else {
                        0.0
                    };
                    let fg0 = ((if di == 0 { ei / (1.0 - ei) } else { 0.0 })
                        - (if di == 1 { 1.0 } else { 0.0 }))
                        * nu0
                        / p_ret;
                    (fb, 0.0, fg0)
                } else {
                    let bar_w0 = sum_w0_att / nf;
                    let r0_bar = sum_w0_r0_att / sum_w0_att;
                    let fb = if deriv_active[i] && di == 0 {
                        -(ei / (1.0 - ei)) * (r0 - r0_bar) / bar_w0
                    } else {
                        0.0
                    };
                    let fg0 = ((if di == 0 {
                        (ei / (1.0 - ei)) / bar_w0
                    } else {
                        0.0
                    }) - (if di == 1 { 1.0 / p_ret } else { 0.0 }))
                        * nu0;
                    (fb, 0.0, fg0)
                }
            }
            Estimand::Atc => {
                if !config.normalize_weights {
                    let fb = if deriv_active[i] && di == 1 {
                        -((1.0 - ei) / ei) * r1 / q_ret
                    } else {
                        0.0
                    };
                    let fg1 = ((if di == 0 { 1.0 } else { 0.0 })
                        - (if di == 1 { (1.0 - ei) / ei } else { 0.0 }))
                        * nu1
                        / q_ret;
                    (fb, fg1, 0.0)
                } else {
                    let bar_w1 = sum_w1_atc / nf;
                    let r1_bar = sum_w1_r1_atc / sum_w1_atc;
                    let fb = if deriv_active[i] && di == 1 {
                        -((1.0 - ei) / ei) * (r1 - r1_bar) / bar_w1
                    } else {
                        0.0
                    };
                    let fg1 = ((if di == 0 { 1.0 / q_ret } else { 0.0 })
                        - (if di == 1 {
                            ((1.0 - ei) / ei) / bar_w1
                        } else {
                            0.0
                        }))
                        * nu1;
                    (fb, fg1, 0.0)
                }
            }
            Estimand::Ato => {
                let hi = ei * (1.0 - ei);
                let dh_deta = hi * (1.0 - 2.0 * ei);
                if !config.normalize_weights {
                    let fb = if deriv_active[i] {
                        let base = dh_deta * (m1_hat[i] - m0_hat[i] - tau);
                        let res_term = if di == 1 { -hi * r1 } else { -hi * r0 };
                        (base + res_term) / theta_h
                    } else {
                        0.0
                    };
                    let fg1 = (hi - if di == 1 { 1.0 - ei } else { 0.0 }) * nu1 / theta_h;
                    let fg0 = (-hi + if di == 0 { ei } else { 0.0 }) * nu0 / theta_h;
                    (fb, fg1, fg0)
                } else {
                    let bar_w1 = sum_w1_ato / nf;
                    let bar_w0 = sum_w0_ato / nf;
                    let r1_bar = sum_w1_r1_ato / sum_w1_ato;
                    let r0_bar = sum_w0_r0_ato / sum_w0_ato;
                    let fb = if deriv_active[i] {
                        let base = dh_deta * (m1_hat[i] - m0_hat[i] - tau_reg_ato) / theta_h;
                        let res_term = if di == 1 {
                            -hi * (r1 - r1_bar) / bar_w1
                        } else {
                            -hi * (r0 - r0_bar) / bar_w0
                        };
                        base + res_term
                    } else {
                        0.0
                    };
                    let fg1 =
                        (hi / theta_h - if di == 1 { (1.0 - ei) / bar_w1 } else { 0.0 }) * nu1;
                    let fg0 = (-hi / theta_h + if di == 0 { ei / bar_w0 } else { 0.0 }) * nu0;
                    (fb, fg1, fg0)
                }
            }
        };

        if f_beta != 0.0 {
            axpy_unrolled4(&mut n_g_beta, f_beta, row_ps);
        }
        if need_g1 && f_g1 != 0.0 {
            axpy_unrolled4(&mut n_g_gamma1, f_g1, row_out);
        }
        if need_g0 && f_g0 != 0.0 {
            axpy_unrolled4(&mut n_g_gamma0, f_g0, row_out);
        }
    }

    let u_beta = solve_spd_exact(&ps_model.fisher_info, &n_g_beta)
        .or_else(|_| ps_model.cov_mle.matvec(&n_g_beta))?;
    let u_g1 = if need_g1 {
        let info1 = outcome_information(design_out, d, 1, m1_hat, config)?;
        Some(solve_spd_exact(&info1, &n_g_gamma1)?)
    } else {
        None
    };
    let u_g0 = if need_g0 {
        let info0 = outcome_information(design_out, d, 0, m0_hat, config)?;
        Some(solve_spd_exact(&info0, &n_g_gamma0)?)
    } else {
        None
    };

    // Per-observation ridge score shifts ensuring exact zero-mean stacked estimating equations
    // when ridge_lambda > 0 on the propensity model or binary logistic outcome models.
    let ridge_shift_beta = if ps_model.ridge_lambda > 0.0 {
        let start = if ps_model.include_intercept { 1 } else { 0 };
        let mut pen_dot = 0.0_f64;
        for (&c, &u) in ps_model.coefficients[start..kp]
            .iter()
            .zip(u_beta[start..kp].iter())
        {
            pen_dot += c * u;
        }
        (ps_model.ridge_lambda / nf) * pen_dot
    } else {
        0.0
    };
    let ridge_shift_g1 = if config.outcome_model == OutcomeModelSpec::LogisticMle
        && config.logistic_config.ridge_lambda > 0.0
    {
        if let (Some(g1), Some(u1)) = (gamma_treated, u_g1.as_ref()) {
            let start = if config.include_intercept { 1 } else { 0 };
            let mut pen_dot = 0.0_f64;
            for (&c, &u) in g1[start..ky].iter().zip(u1[start..ky].iter()) {
                pen_dot += c * u;
            }
            (config.logistic_config.ridge_lambda / (data.n_treated() as f64)) * pen_dot
        } else {
            0.0
        }
    } else {
        0.0
    };
    let ridge_shift_g0 = if config.outcome_model == OutcomeModelSpec::LogisticMle
        && config.logistic_config.ridge_lambda > 0.0
    {
        if let (Some(g0), Some(u0)) = (gamma_control, u_g0.as_ref()) {
            let start = if config.include_intercept { 1 } else { 0 };
            let mut pen_dot = 0.0_f64;
            for (&c, &u) in g0[start..ky].iter().zip(u0[start..ky].iter()) {
                pen_dot += c * u;
            }
            (config.logistic_config.ridge_lambda / (data.n_control() as f64)) * pen_dot
        } else {
            0.0
        }
    } else {
        0.0
    };

    let ps_raw = &ps_model.propensity_scores;
    let ps_slice = design_ps.as_slice();
    let out_slice = design_out.as_slice();
    let n_threads = worker_count(n, 8192);
    let total_sq = if n_threads == 1 {
        let mut sq_acc = NeumaierAccumulator::new();
        for i in 0..n {
            let row_ps = &ps_slice[i * kp..(i + 1) * kp];
            let row_out = &out_slice[i * ky..(i + 1) * ky];
            let mut phi_i = eif[i] + ((d[i] as f64) - ps_raw[i]) * dot_unrolled4(row_ps, &u_beta)
                - ridge_shift_beta;
            if let Some(ref u1) = u_g1 {
                if d[i] == 1 {
                    phi_i += (y[i] - m1_hat[i]) * dot_unrolled4(row_out, u1) - ridge_shift_g1;
                }
            }
            if let Some(ref u0) = u_g0 {
                if d[i] == 0 {
                    phi_i += (y[i] - m0_hat[i]) * dot_unrolled4(row_out, u0) - ridge_shift_g0;
                }
            }
            sq_acc.add(phi_i * phi_i);
        }
        sq_acc.finish()
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let u_beta_ref = &u_beta;
        let u_g1_ref = u_g1.as_deref();
        let u_g0_ref = u_g0.as_deref();
        let partials: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = (start + chunk_rows).min(n);
                handles.push(s.spawn(move || {
                    let mut sq = NeumaierAccumulator::new();
                    for i in start..end {
                        let row_ps = &ps_slice[i * kp..(i + 1) * kp];
                        let row_out = &out_slice[i * ky..(i + 1) * ky];
                        let mut phi_i = eif[i]
                            + ((d[i] as f64) - ps_raw[i]) * dot_unrolled4(row_ps, u_beta_ref)
                            - ridge_shift_beta;
                        if let Some(u1) = u_g1_ref {
                            if d[i] == 1 {
                                phi_i += (y[i] - m1_hat[i]) * dot_unrolled4(row_out, u1)
                                    - ridge_shift_g1;
                            }
                        }
                        if let Some(u0) = u_g0_ref {
                            if d[i] == 0 {
                                phi_i += (y[i] - m0_hat[i]) * dot_unrolled4(row_out, u0)
                                    - ridge_shift_g0;
                            }
                        }
                        sq.add(phi_i * phi_i);
                    }
                    sq.finish()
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
        let mut sq_acc = NeumaierAccumulator::new();
        for p in partials {
            sq_acc.add(p);
        }
        sq_acc.finish()
    };

    let mut var = total_sq / (nf * nf);
    if config.dof_correction && n > 1 {
        var *= nf / (nf - 1.0);
    }
    Ok(var.max(0.0).sqrt())
}

/// Reusable outcome regression cache across multiple AIPW estimands (ATE/ATT/ATC/ATO)
/// sharing the same dataset, outcome model specification, and intercept setting.
#[derive(Debug, Clone, Default)]
pub struct AipwOutcomeCache {
    /// Cached treated-arm parameters, full-sample predictions, and OLS Gram matrix.
    treated: Option<(Vec<f64>, Vec<f64>, Option<Matrix>)>,
    /// Cached control-arm parameters, full-sample predictions, and OLS Gram matrix.
    control: Option<(Vec<f64>, Vec<f64>, Option<Matrix>)>,
}

impl AipwOutcomeCache {
    /// Create an empty outcome regression cache.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Predict linear regression values `g0 + x * slopes` directly from `data.x()` in parallel.
fn predict_linear_from_x(x: &Matrix, gamma: &[f64], include_intercept: bool) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let x_slice = x.as_slice();
    let g0 = if include_intercept { gamma[0] } else { 0.0 };
    let slopes = if include_intercept {
        &gamma[1..]
    } else {
        gamma
    };
    let mut preds = vec![0.0_f64; n];
    let n_threads = worker_count(n, 16384);
    if n_threads == 1 {
        for (i, slot) in preds.iter_mut().enumerate().take(n) {
            *slot = g0 + dot_unrolled4(&x_slice[i * p..(i + 1) * p], slopes);
        }
    } else {
        let chunk = n.div_ceil(n_threads);
        thread::scope(|s| {
            let mut rest = preds.as_mut_slice();
            let mut start = 0usize;
            while start < n && !rest.is_empty() {
                let take = chunk.min(n - start);
                let (dst, tail) = rest.split_at_mut(take);
                rest = tail;
                let sub_x = &x_slice[start * p..(start + take) * p];
                s.spawn(move || {
                    for (local_i, slot) in dst.iter_mut().enumerate().take(take) {
                        *slot = g0 + dot_unrolled4(&sub_x[local_i * p..(local_i + 1) * p], slopes);
                    }
                });
                start += take;
            }
        });
    }
    preds
}

/// Build OLS arm information matrix `X_arm^T X_arm` directly from `data.x()` with optional
/// implicit intercept column (zero `design_matrix` copy, 4-row register-tiled Gram accumulation).
fn ols_arm_information_from_x(x: &Matrix, d: &[u8], arm: u8, include_intercept: bool) -> Matrix {
    let n = x.nrows();
    let p = x.ncols();
    let k = p + usize::from(include_intercept);
    let sq_len = k * k;
    let x_slice = x.as_slice();
    let n_threads = worker_count(n, 8192);
    let accum_chunk = |start: usize, end: usize, sq: &mut [f64]| {
        sq.fill(0.0);
        if include_intercept {
            let mut cnt = 0.0_f64;
            let mut sum_x = vec![0.0_f64; p];
            let mut sq_x = vec![0.0_f64; p * p];
            for i in start..end {
                if d[i] != arm {
                    continue;
                }
                let row = &x_slice[i * p..(i + 1) * p];
                cnt += 1.0;
                axpy_unrolled4(&mut sum_x, 1.0, row);
                gram_accumulate_row_tile(row, 1.0, p, &mut sq_x, 0, p, p);
            }
            sq[0] = cnt;
            sq[1..(p + 1)].copy_from_slice(&sum_x[..p]);
            for a in 0..p {
                let dst = &mut sq[(a + 1) * k + (a + 1)..(a + 2) * k];
                dst.copy_from_slice(&sq_x[a * p + a..(a + 1) * p]);
            }
        } else {
            for i in start..end {
                if d[i] != arm {
                    continue;
                }
                let row = &x_slice[i * p..(i + 1) * p];
                gram_accumulate_row_tile(row, 1.0, k, sq, 0, k, k);
            }
        }
    };

    let mut total_sq = vec![0.0_f64; sq_len];
    if n_threads == 1 {
        accum_chunk(0, n, &mut total_sq);
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_t = n.div_ceil(chunk);
        let mut t_sq = vec![0.0_f64; active_t * sq_len];
        let f_ref = &accum_chunk;
        thread::scope(|s| {
            let mut rest = t_sq.as_mut_slice();
            for t in 0..active_t {
                let start = t * chunk;
                let end = (start + chunk).min(n);
                let (slot, tail) = rest.split_at_mut(sq_len);
                rest = tail;
                s.spawn(move || f_ref(start, end, slot));
            }
        });
        total_sq.copy_from_slice(&t_sq[..sq_len]);
        for t in 1..active_t {
            axpy_unrolled4(&mut total_sq, 1.0, &t_sq[t * sq_len..(t + 1) * sq_len]);
        }
    }

    let mut mat = Matrix::zeros(k, k);
    let m_slice = mat.as_mut_slice();
    for a in 0..k {
        for b in a..k {
            let v = total_sq[a * k + b];
            m_slice[a * k + b] = v;
            m_slice[b * k + a] = v;
        }
    }
    mat
}

fn fit_outcome_arm_full_fast(
    data: &ObservationalData,
    train_indices: &[usize],
    names: &[String],
    config: &AipwConfig,
    arm: u8,
) -> Result<(Vec<f64>, Vec<f64>, Option<Matrix>)> {
    match config.outcome_model {
        OutcomeModelSpec::LinearOls => {
            let gamma = qr_ols_indexed(
                data.x(),
                data.y(),
                train_indices,
                None,
                config.include_intercept,
                None,
            )?;
            let preds = predict_linear_from_x(data.x(), &gamma, config.include_intercept);
            let info = if data.x().ncols() <= 64 {
                Some(ols_arm_information_from_x(
                    data.x(),
                    data.d(),
                    arm,
                    config.include_intercept,
                ))
            } else {
                None
            };
            Ok((gamma, preds, info))
        }
        OutcomeModelSpec::LogisticMle => {
            let design_all = data.design_matrix(config.include_intercept)?;
            let (gamma, preds) =
                fit_outcome_arm_full(&design_all, data.y(), train_indices, names, config)?;
            Ok((gamma, preds, None))
        }
    }
}

/// Estimate Doubly Robust AIPW treatment effect using an already-fitted [`PropensityModel`]
/// and reusable [`AipwOutcomeCache`] so multi-estimand suites fit arm regressions once.
pub fn estimate_aipw_from_propensity_cached(
    data: &ObservationalData,
    propensity: &PropensityModel,
    config: &AipwConfig,
    cache: &mut AipwOutcomeCache,
) -> Result<AipwEstimate> {
    if config.cross_fit_folds.is_some() {
        return estimate_aipw(data, config);
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {}", config.alpha),
        });
    }
    let n = data.n_obs();
    if propensity.propensity_scores.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: propensity.propensity_scores.len(),
            context: "aipw::estimate_aipw_from_propensity propensity_scores".to_string(),
        });
    }
    let d = data.d();
    let out_names = data.design_names(config.include_intercept);

    let need_m1 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Atc | Estimand::Ato
    );
    let need_m0 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Att | Estimand::Ato
    );

    if (need_m1 && cache.treated.is_none()) || (need_m0 && cache.control.is_none()) {
        let mut treated_idx = Vec::with_capacity(data.n_treated());
        let mut control_idx = Vec::with_capacity(data.n_control());
        for (i, &di) in d.iter().enumerate() {
            if di == 1 {
                treated_idx.push(i);
            } else {
                control_idx.push(i);
            }
        }
        if need_m1 && cache.treated.is_none() {
            let entry = fit_outcome_arm_full_fast(data, &treated_idx, &out_names, config, 1)?;
            cache.treated = Some(entry);
        }
        if need_m0 && cache.control.is_none() {
            let entry = fit_outcome_arm_full_fast(data, &control_idx, &out_names, config, 0)?;
            cache.control = Some(entry);
        }
    }

    let (gamma_treated, m1_hat, info1_cached) = if need_m1 {
        let (g1, p1, i1) = cache.treated.as_ref().unwrap();
        (Some(g1.clone()), p1.clone(), i1.as_ref())
    } else {
        (None, vec![0.0_f64; n], None)
    };
    let (gamma_control, m0_hat, info0_cached) = if need_m0 {
        let (g0, p0, i0) = cache.control.as_ref().unwrap();
        (Some(g0.clone()), p0.clone(), i0.as_ref())
    } else {
        (None, vec![0.0_f64; n], None)
    };

    let outcome_fit = OutcomeModelFit {
        spec: config.outcome_model,
        gamma_treated,
        gamma_control,
        m1_hat,
        m0_hat,
    };

    let owned_design_out;
    let design_out_opt = if config.outcome_model == OutcomeModelSpec::LinearOls
        && propensity.include_intercept == config.include_intercept
    {
        None
    } else {
        owned_design_out = data.design_matrix(config.include_intercept)?;
        Some(&owned_design_out)
    };

    finalize_aipw_estimate_fast(
        data,
        design_out_opt,
        info1_cached,
        info0_cached,
        propensity.propensity_scores.clone(),
        Some(propensity),
        outcome_fit,
        false,
        None,
        config,
    )
}

/// Estimate Doubly Robust AIPW treatment effect using an already-fitted [`PropensityModel`]
/// (full-sample mode; avoids redundant first-stage logistic MLE when running multiple estimands).
pub fn estimate_aipw_from_propensity(
    data: &ObservationalData,
    propensity: &PropensityModel,
    config: &AipwConfig,
) -> Result<AipwEstimate> {
    let mut cache = AipwOutcomeCache::new();
    estimate_aipw_from_propensity_cached(data, propensity, config, &mut cache)
}

/// Estimate Doubly Robust AIPW treatment effect and exact influence-function standard errors.
pub fn estimate_aipw(data: &ObservationalData, config: &AipwConfig) -> Result<AipwEstimate> {
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {}", config.alpha),
        });
    }

    let Some(k_folds) = config.cross_fit_folds else {
        let ps_model = fit_propensity_logistic(data, &config.logistic_config)?;
        return estimate_aipw_from_propensity(data, &ps_model, config);
    };

    if k_folds < 2 {
        return Err(IpwError::InvalidParameter {
            name: "cross_fit_folds".to_string(),
            detail: format!("must be >= 2, got {k_folds}"),
        });
    }

    let n = data.n_obs();
    let y = data.y();
    let d = data.d();
    let design_out = data.design_matrix(config.include_intercept)?;
    let out_names = data.design_names(config.include_intercept);
    let need_m1 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Atc | Estimand::Ato
    );
    let need_m0 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Att | Estimand::Ato
    );

    let folds = stratified_kfold_indices(d, k_folds, config.cross_fit_seed)?;
    let design_ps = data.design_matrix(config.logistic_config.include_intercept)?;

    type FoldOutput = (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>);

    let solve_fold = |fold: usize| -> Result<FoldOutput> {
        let mut train_all = Vec::with_capacity(n);
        let mut train_t = Vec::new();
        let mut train_c = Vec::new();
        let mut val_idx = Vec::new();
        for i in 0..n {
            if folds[i] == fold {
                val_idx.push(i);
            } else {
                train_all.push(i);
                if d[i] == 1 {
                    train_t.push(i);
                } else {
                    train_c.push(i);
                }
            }
        }
        let train_data = data.subset_trusted(&train_all)?;
        let ps_fold = fit_propensity_logistic(&train_data, &config.logistic_config)?;
        let x_ps_val = extract_rows(&design_ps, &val_idx)?;
        let (_, probs_val) = predict_logistic(&ps_fold, &x_ps_val)?;

        let preds1 = if need_m1 {
            fit_outcome_arm(&design_out, y, &train_t, &val_idx, &out_names, config)?.1
        } else {
            Vec::new()
        };
        let preds0 = if need_m0 {
            fit_outcome_arm(&design_out, y, &train_c, &val_idx, &out_names, config)?.1
        } else {
            Vec::new()
        };
        Ok((val_idx, probs_val, preds1, preds0))
    };

    let n_threads = worker_count(k_folds, 1);
    let fold_outputs = if n_threads == 1 {
        let mut out = Vec::with_capacity(k_folds);
        for fold in 0..k_folds {
            out.push(solve_fold(fold)?);
        }
        out
    } else {
        let chunk = k_folds.div_ceil(n_threads);
        let results: Vec<Result<Vec<FoldOutput>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for th in 0..n_threads {
                let start = th * chunk;
                if start >= k_folds {
                    break;
                }
                let end = (start + chunk).min(k_folds);
                let solve_ref = &solve_fold;
                handles.push(s.spawn(move || {
                    let mut part = Vec::with_capacity(end - start);
                    for f in start..end {
                        part.push(solve_ref(f)?);
                    }
                    Ok(part)
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(r) => out.push(r),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in cross-fitted AIPW".to_string(),
                    })),
                }
            }
            out
        });
        let mut merged = Vec::with_capacity(k_folds);
        for res in results {
            merged.append(&mut res?);
        }
        merged
    };

    let mut e_oof = vec![0.0_f64; n];
    let mut m1_oof = vec![0.0_f64; n];
    let mut m0_oof = vec![0.0_f64; n];
    for (val_idx, probs_val, preds1, preds0) in fold_outputs {
        for (&idx, p) in val_idx.iter().zip(probs_val) {
            e_oof[idx] = p;
        }
        if need_m1 {
            for (&idx, m) in val_idx.iter().zip(preds1) {
                m1_oof[idx] = m;
            }
        }
        if need_m0 {
            for (&idx, m) in val_idx.iter().zip(preds0) {
                m0_oof[idx] = m;
            }
        }
    }

    let outcome_fit = OutcomeModelFit {
        spec: config.outcome_model,
        gamma_treated: None,
        gamma_control: None,
        m1_hat: m1_oof,
        m0_hat: m0_oof,
    };

    finalize_aipw_estimate(
        data,
        &design_out,
        e_oof,
        None,
        outcome_fit,
        true,
        Some(k_folds),
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_stacked_m_est_se_fast(
    data: &ObservationalData,
    ps_model: &PropensityModel,
    design_ps_opt: Option<&Matrix>,
    design_out_opt: Option<&Matrix>,
    info1_cached: Option<&Matrix>,
    info0_cached: Option<&Matrix>,
    e_eff: &[f64],
    retained: &[bool],
    deriv_active: &[bool],
    m1_hat: &[f64],
    m0_hat: &[f64],
    gamma_treated: Option<&[f64]>,
    gamma_control: Option<&[f64]>,
    eif: &[f64],
    tau: f64,
    config: &AipwConfig,
) -> Result<f64> {
    if let (Some(d_ps), Some(d_out)) = (design_ps_opt, design_out_opt) {
        return compute_stacked_m_est_se(
            data,
            ps_model,
            d_ps,
            d_out,
            e_eff,
            retained,
            deriv_active,
            m1_hat,
            m0_hat,
            gamma_treated,
            gamma_control,
            eif,
            tau,
            config,
        );
    }

    // Zero-copy fast path operating directly on data.x() (matching intercept config, LinearOls).
    let n = data.n_obs();
    let nf = n as f64;
    let p = data.n_features();
    let inc_int = config.include_intercept;
    let k = p + usize::from(inc_int);
    let y = data.y();
    let d = data.d();
    let x_slice = data.x().as_slice();

    let mut n_ret = 0usize;
    let mut n1_ret = 0usize;
    let mut n0_ret = 0usize;
    let mut sum_h = 0.0_f64;
    let mut sum_h_mdiff = 0.0_f64;
    let mut sum_w1_ate = 0.0_f64;
    let mut sum_w0_ate = 0.0_f64;
    let mut sum_w0_att = 0.0_f64;
    let mut sum_w1_atc = 0.0_f64;
    let mut sum_w1_ato = 0.0_f64;
    let mut sum_w0_ato = 0.0_f64;
    let mut sum_w1_r1_ate = 0.0_f64;
    let mut sum_w0_r0_ate = 0.0_f64;
    let mut sum_w0_r0_att = 0.0_f64;
    let mut sum_w1_r1_atc = 0.0_f64;
    let mut sum_w1_r1_ato = 0.0_f64;
    let mut sum_w0_r0_ato = 0.0_f64;

    for i in 0..n {
        if !retained[i] {
            continue;
        }
        n_ret += 1;
        let ei = e_eff[i];
        let r1 = y[i] - m1_hat[i];
        let r0 = y[i] - m0_hat[i];
        let hi = ei * (1.0 - ei);
        sum_h += hi;
        sum_h_mdiff += hi * (m1_hat[i] - m0_hat[i]);
        if d[i] == 1 {
            n1_ret += 1;
            let w1a = 1.0 / ei;
            sum_w1_ate += w1a;
            sum_w1_r1_ate += w1a * r1;
            let w1c = (1.0 - ei) / ei;
            sum_w1_atc += w1c;
            sum_w1_r1_atc += w1c * r1;
            let w1o = 1.0 - ei;
            sum_w1_ato += w1o;
            sum_w1_r1_ato += w1o * r1;
        } else {
            n0_ret += 1;
            let w0a = 1.0 / (1.0 - ei);
            sum_w0_ate += w0a;
            sum_w0_r0_ate += w0a * r0;
            let w0t = ei / (1.0 - ei);
            sum_w0_att += w0t;
            sum_w0_r0_att += w0t * r0;
            let w0o = ei;
            sum_w0_ato += w0o;
            sum_w0_r0_ato += w0o * r0;
        }
    }

    let r_bar = (n_ret as f64) / nf;
    let p_ret = (n1_ret as f64) / nf;
    let q_ret = (n0_ret as f64) / nf;
    let theta_h = sum_h / nf;
    let tau_reg_ato = sum_h_mdiff / sum_h;

    let need_g1 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Atc | Estimand::Ato
    );
    let need_g0 = matches!(
        config.estimand,
        Estimand::Ate | Estimand::Att | Estimand::Ato
    );

    let accum_grads =
        |start: usize, end: usize, g_b: &mut [f64], g_1: &mut [f64], g_0: &mut [f64]| {
            g_b.fill(0.0);
            g_1.fill(0.0);
            g_0.fill(0.0);
            for i in start..end {
                if !retained[i] {
                    continue;
                }
                let ei = e_eff[i];
                let di = d[i];
                let r1 = y[i] - m1_hat[i];
                let r0 = y[i] - m0_hat[i];
                let (f_beta, f_g1, f_g0) = match config.estimand {
                    Estimand::Ate => {
                        if !config.normalize_weights {
                            let fb = if deriv_active[i] {
                                let t1 = if di == 1 {
                                    -((1.0 - ei) / ei) * r1
                                } else {
                                    0.0
                                };
                                let t0 = if di == 0 {
                                    -(ei / (1.0 - ei)) * r0
                                } else {
                                    0.0
                                };
                                (t1 + t0) / r_bar
                            } else {
                                0.0
                            };
                            let fg1 = (1.0 - if di == 1 { 1.0 / ei } else { 0.0 }) / r_bar;
                            let fg0 = -(1.0 - if di == 0 { 1.0 / (1.0 - ei) } else { 0.0 }) / r_bar;
                            (fb, fg1, fg0)
                        } else {
                            let bar_w1 = sum_w1_ate / nf;
                            let bar_w0 = sum_w0_ate / nf;
                            let r1_bar = sum_w1_r1_ate / sum_w1_ate;
                            let r0_bar = sum_w0_r0_ate / sum_w0_ate;
                            let fb = if deriv_active[i] {
                                let t1 = if di == 1 {
                                    -((1.0 - ei) / ei) * (r1 - r1_bar) / bar_w1
                                } else {
                                    0.0
                                };
                                let t0 = if di == 0 {
                                    -(ei / (1.0 - ei)) * (r0 - r0_bar) / bar_w0
                                } else {
                                    0.0
                                };
                                t1 + t0
                            } else {
                                0.0
                            };
                            let fg1 = 1.0 / r_bar - if di == 1 { 1.0 / (ei * bar_w1) } else { 0.0 };
                            let fg0 = -(1.0 / r_bar
                                - if di == 0 {
                                    1.0 / ((1.0 - ei) * bar_w0)
                                } else {
                                    0.0
                                });
                            (fb, fg1, fg0)
                        }
                    }
                    Estimand::Att => {
                        if !config.normalize_weights {
                            let fb = if deriv_active[i] && di == 0 {
                                -(ei / (1.0 - ei)) * r0 / p_ret
                            } else {
                                0.0
                            };
                            let fg0 = ((if di == 0 { ei / (1.0 - ei) } else { 0.0 })
                                - (if di == 1 { 1.0 } else { 0.0 }))
                                / p_ret;
                            (fb, 0.0, fg0)
                        } else {
                            let bar_w0 = sum_w0_att / nf;
                            let r0_bar = sum_w0_r0_att / sum_w0_att;
                            let fb = if deriv_active[i] && di == 0 {
                                -(ei / (1.0 - ei)) * (r0 - r0_bar) / bar_w0
                            } else {
                                0.0
                            };
                            let fg0 = (if di == 0 {
                                (ei / (1.0 - ei)) / bar_w0
                            } else {
                                0.0
                            }) - (if di == 1 { 1.0 / p_ret } else { 0.0 });
                            (fb, 0.0, fg0)
                        }
                    }
                    Estimand::Atc => {
                        if !config.normalize_weights {
                            let fb = if deriv_active[i] && di == 1 {
                                -((1.0 - ei) / ei) * r1 / q_ret
                            } else {
                                0.0
                            };
                            let fg1 = ((if di == 0 { 1.0 } else { 0.0 })
                                - (if di == 1 { (1.0 - ei) / ei } else { 0.0 }))
                                / q_ret;
                            (fb, fg1, 0.0)
                        } else {
                            let bar_w1 = sum_w1_atc / nf;
                            let r1_bar = sum_w1_r1_atc / sum_w1_atc;
                            let fb = if deriv_active[i] && di == 1 {
                                -((1.0 - ei) / ei) * (r1 - r1_bar) / bar_w1
                            } else {
                                0.0
                            };
                            let fg1 = (if di == 0 { 1.0 / q_ret } else { 0.0 })
                                - (if di == 1 {
                                    ((1.0 - ei) / ei) / bar_w1
                                } else {
                                    0.0
                                });
                            (fb, fg1, 0.0)
                        }
                    }
                    Estimand::Ato => {
                        let hi = ei * (1.0 - ei);
                        let dh_deta = hi * (1.0 - 2.0 * ei);
                        if !config.normalize_weights {
                            let fb = if deriv_active[i] {
                                let base = dh_deta * (m1_hat[i] - m0_hat[i] - tau);
                                let res_term = if di == 1 { -hi * r1 } else { -hi * r0 };
                                (base + res_term) / theta_h
                            } else {
                                0.0
                            };
                            let fg1 = (hi - if di == 1 { 1.0 - ei } else { 0.0 }) / theta_h;
                            let fg0 = (-hi + if di == 0 { ei } else { 0.0 }) / theta_h;
                            (fb, fg1, fg0)
                        } else {
                            let bar_w1 = sum_w1_ato / nf;
                            let bar_w0 = sum_w0_ato / nf;
                            let r1_bar = sum_w1_r1_ato / sum_w1_ato;
                            let r0_bar = sum_w0_r0_ato / sum_w0_ato;
                            let fb = if deriv_active[i] {
                                let base =
                                    dh_deta * (m1_hat[i] - m0_hat[i] - tau_reg_ato) / theta_h;
                                let res_term = if di == 1 {
                                    -hi * (r1 - r1_bar) / bar_w1
                                } else {
                                    -hi * (r0 - r0_bar) / bar_w0
                                };
                                base + res_term
                            } else {
                                0.0
                            };
                            let fg1 =
                                hi / theta_h - if di == 1 { (1.0 - ei) / bar_w1 } else { 0.0 };
                            let fg0 = -hi / theta_h + if di == 0 { ei / bar_w0 } else { 0.0 };
                            (fb, fg1, fg0)
                        }
                    }
                };
                let row = &x_slice[i * p..(i + 1) * p];
                if f_beta != 0.0 {
                    if inc_int {
                        g_b[0] += f_beta;
                        axpy_unrolled4(&mut g_b[1..k], f_beta, row);
                    } else {
                        axpy_unrolled4(g_b, f_beta, row);
                    }
                }
                if need_g1 && f_g1 != 0.0 {
                    if inc_int {
                        g_1[0] += f_g1;
                        axpy_unrolled4(&mut g_1[1..k], f_g1, row);
                    } else {
                        axpy_unrolled4(g_1, f_g1, row);
                    }
                }
                if need_g0 && f_g0 != 0.0 {
                    if inc_int {
                        g_0[0] += f_g0;
                        axpy_unrolled4(&mut g_0[1..k], f_g0, row);
                    } else {
                        axpy_unrolled4(g_0, f_g0, row);
                    }
                }
            }
        };

    let n_threads = worker_count(n, 8192);
    let mut n_g_beta = vec![0.0_f64; k];
    let mut n_g_gamma1 = vec![0.0_f64; k];
    let mut n_g_gamma0 = vec![0.0_f64; k];
    if n_threads == 1 {
        accum_grads(0, n, &mut n_g_beta, &mut n_g_gamma1, &mut n_g_gamma0);
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_t = n.div_ceil(chunk);
        let mut t_b = vec![0.0_f64; active_t * k];
        let mut t_1 = vec![0.0_f64; active_t * k];
        let mut t_0 = vec![0.0_f64; active_t * k];
        let f_ref = &accum_grads;
        thread::scope(|s| {
            let mut rb = t_b.as_mut_slice();
            let mut r1 = t_1.as_mut_slice();
            let mut r0 = t_0.as_mut_slice();
            for t in 0..active_t {
                let start = t * chunk;
                let end = (start + chunk).min(n);
                let (sb, tb) = rb.split_at_mut(k);
                let (s1, t1) = r1.split_at_mut(k);
                let (s0, t0) = r0.split_at_mut(k);
                rb = tb;
                r1 = t1;
                r0 = t0;
                s.spawn(move || f_ref(start, end, sb, s1, s0));
            }
        });
        n_g_beta.copy_from_slice(&t_b[..k]);
        n_g_gamma1.copy_from_slice(&t_1[..k]);
        n_g_gamma0.copy_from_slice(&t_0[..k]);
        for t in 1..active_t {
            axpy_unrolled4(&mut n_g_beta, 1.0, &t_b[t * k..(t + 1) * k]);
            axpy_unrolled4(&mut n_g_gamma1, 1.0, &t_1[t * k..(t + 1) * k]);
            axpy_unrolled4(&mut n_g_gamma0, 1.0, &t_0[t * k..(t + 1) * k]);
        }
    }

    let u_beta = solve_spd_exact(&ps_model.fisher_info, &n_g_beta)
        .or_else(|_| ps_model.cov_mle.matvec(&n_g_beta))?;
    let u_g1 = if need_g1 {
        let info_owned;
        let info1 = match info1_cached {
            Some(m) => m,
            None => {
                info_owned = ols_arm_information_from_x(data.x(), d, 1, inc_int);
                &info_owned
            }
        };
        Some(solve_spd_exact(info1, &n_g_gamma1)?)
    } else {
        None
    };
    let u_g0 = if need_g0 {
        let info_owned;
        let info0 = match info0_cached {
            Some(m) => m,
            None => {
                info_owned = ols_arm_information_from_x(data.x(), d, 0, inc_int);
                &info_owned
            }
        };
        Some(solve_spd_exact(info0, &n_g_gamma0)?)
    } else {
        None
    };

    let ridge_shift_beta = if ps_model.ridge_lambda > 0.0 {
        let start = if ps_model.include_intercept { 1 } else { 0 };
        let mut pen_dot = 0.0_f64;
        for (&c, &u) in ps_model.coefficients[start..k]
            .iter()
            .zip(u_beta[start..k].iter())
        {
            pen_dot += c * u;
        }
        (ps_model.ridge_lambda / nf) * pen_dot
    } else {
        0.0
    };

    let ps_raw = &ps_model.propensity_scores;
    let ub0 = if inc_int { u_beta[0] } else { 0.0 };
    let ub_s = if inc_int { &u_beta[1..k] } else { &u_beta[..p] };
    let u1_opt = u_g1.as_deref();
    let u0_opt = u_g0.as_deref();
    let sum_sq_chunk = |start: usize, end: usize| -> f64 {
        let mut sq = NeumaierAccumulator::new();
        for i in start..end {
            let row = &x_slice[i * p..(i + 1) * p];
            let mut phi_i = eif[i] + ((d[i] as f64) - ps_raw[i]) * (ub0 + dot_unrolled4(row, ub_s))
                - ridge_shift_beta;
            if let Some(u1) = u1_opt {
                if d[i] == 1 {
                    let u10 = if inc_int { u1[0] } else { 0.0 };
                    let u1s = if inc_int { &u1[1..k] } else { &u1[..p] };
                    phi_i += (y[i] - m1_hat[i]) * (u10 + dot_unrolled4(row, u1s));
                }
            }
            if let Some(u0) = u0_opt {
                if d[i] == 0 {
                    let u00 = if inc_int { u0[0] } else { 0.0 };
                    let u0s = if inc_int { &u0[1..k] } else { &u0[..p] };
                    phi_i += (y[i] - m0_hat[i]) * (u00 + dot_unrolled4(row, u0s));
                }
            }
            sq.add(phi_i * phi_i);
        }
        sq.finish()
    };

    let total_sq = if n_threads == 1 {
        sum_sq_chunk(0, n)
    } else {
        let chunk = n.div_ceil(n_threads);
        let parts: Vec<f64> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk;
                if start >= n {
                    break;
                }
                let end = (start + chunk).min(n);
                let f_ref = &sum_sq_chunk;
                handles.push(s.spawn(move || f_ref(start, end)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });
        let mut acc = NeumaierAccumulator::new();
        for v in parts {
            acc.add(v);
        }
        acc.finish()
    };

    let mut var = total_sq / (nf * nf);
    if config.dof_correction && n > 1 {
        var *= nf / (nf - 1.0);
    }
    Ok(var.max(0.0).sqrt())
}

#[allow(clippy::too_many_arguments)]
fn finalize_aipw_estimate_fast(
    data: &ObservationalData,
    design_out_opt: Option<&Matrix>,
    info1_cached: Option<&Matrix>,
    info0_cached: Option<&Matrix>,
    propensity_scores: Vec<f64>,
    ps_model_full: Option<&PropensityModel>,
    outcome_fit: OutcomeModelFit,
    cross_fitted: bool,
    n_folds: Option<usize>,
    config: &AipwConfig,
) -> Result<AipwEstimate> {
    let n = data.n_obs();
    let y = data.y();
    let d = data.d();

    let resolved = apply_trim_policy(&propensity_scores, config.trim_policy)?;
    let ipw_weights = build_weights_from_resolved(d, &resolved, config.estimand)?;
    let e_eff = &resolved.e_eff;
    let retained = &resolved.retained;
    let m1 = &outcome_fit.m1_hat;
    let m0 = &outcome_fit.m0_hat;
    let nf = n as f64;

    let mut n_ret = 0usize;
    let mut n1_ret = 0usize;
    let mut n0_ret = 0usize;
    for i in 0..n {
        if retained[i] {
            n_ret += 1;
            if d[i] == 1 {
                n1_ret += 1;
            } else {
                n0_ret += 1;
            }
        }
    }
    if n_ret == 0 || n1_ret == 0 || n0_ret == 0 {
        return Err(IpwError::PositivityViolation {
            detail: "AIPW has empty arm after trimming".to_string(),
        });
    }

    let w1_ref = &ipw_weights.w_treated;
    let w0_ref = &ipw_weights.w_control;

    let (mu1, mu0, eif) = match config.estimand {
        Estimand::Ate => {
            let n_ret_f = n_ret as f64;
            let r_bar = n_ret_f / nf;
            if !config.normalize_weights {
                let mut g1_acc = NeumaierAccumulator::new();
                let mut g0_acc = NeumaierAccumulator::new();
                for i in 0..n {
                    if retained[i] {
                        g1_acc.add(m1[i] + w1_ref[i] * (y[i] - m1[i]));
                        g0_acc.add(m0[i] + w0_ref[i] * (y[i] - m0[i]));
                    }
                }
                let mu1 = g1_acc.finish() / n_ret_f;
                let mu0 = g0_acc.finish() / n_ret_f;
                let tau = mu1 - mu0;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if retained[i] {
                        let g1 = m1[i] + w1_ref[i] * (y[i] - m1[i]);
                        let g0 = m0[i] + w0_ref[i] * (y[i] - m0[i]);
                        eif.push((g1 - g0 - tau) / r_bar);
                    } else {
                        eif.push(0.0);
                    }
                }
                (mu1, mu0, eif)
            } else {
                let mut sum_w1_acc = NeumaierAccumulator::new();
                let mut sum_w0_acc = NeumaierAccumulator::new();
                let mut m1_acc = NeumaierAccumulator::new();
                let mut m0_acc = NeumaierAccumulator::new();
                let mut aug1_acc = NeumaierAccumulator::new();
                let mut aug0_acc = NeumaierAccumulator::new();
                for i in 0..n {
                    if retained[i] {
                        sum_w1_acc.add(w1_ref[i]);
                        sum_w0_acc.add(w0_ref[i]);
                        m1_acc.add(m1[i]);
                        m0_acc.add(m0[i]);
                        aug1_acc.add(w1_ref[i] * (y[i] - m1[i]));
                        aug0_acc.add(w0_ref[i] * (y[i] - m0[i]));
                    }
                }
                let sum_w1 = sum_w1_acc.finish();
                let sum_w0 = sum_w0_acc.finish();
                let m1_bar = m1_acc.finish() / n_ret_f;
                let m0_bar = m0_acc.finish() / n_ret_f;
                let r1_bar = aug1_acc.finish() / sum_w1;
                let r0_bar = aug0_acc.finish() / sum_w0;
                let mu1 = m1_bar + r1_bar;
                let mu0 = m0_bar + r0_bar;
                let tau_reg = m1_bar - m0_bar;
                let bar_w1 = sum_w1 / nf;
                let bar_w0 = sum_w0 / nf;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if retained[i] {
                        let val = (m1[i] - m0[i] - tau_reg) / r_bar
                            + (w1_ref[i] * ((y[i] - m1[i]) - r1_bar)) / bar_w1
                            - (w0_ref[i] * ((y[i] - m0[i]) - r0_bar)) / bar_w0;
                        eif.push(val);
                    } else {
                        eif.push(0.0);
                    }
                }
                (mu1, mu0, eif)
            }
        }
        Estimand::Att => {
            let n1_f = n1_ret as f64;
            let p_ret = n1_f / nf;
            let mut y1_acc = NeumaierAccumulator::new();
            let mut m0_t_acc = NeumaierAccumulator::new();
            let mut aug0_acc = NeumaierAccumulator::new();
            let mut sum_w0_acc = NeumaierAccumulator::new();

            for i in 0..n {
                if !retained[i] {
                    continue;
                }
                if d[i] == 1 {
                    y1_acc.add(y[i]);
                    m0_t_acc.add(m0[i]);
                } else {
                    let w0 = w0_ref[i];
                    sum_w0_acc.add(w0);
                    aug0_acc.add(w0 * (y[i] - m0[i]));
                }
            }

            let mu1 = y1_acc.finish() / n1_f;
            if !config.normalize_weights {
                let mu0 = (m0_t_acc.finish() + aug0_acc.finish()) / n1_f;
                let tau = mu1 - mu0;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else if d[i] == 1 {
                        eif.push((y[i] - m0[i] - tau) / p_ret);
                    } else {
                        eif.push(-(w0_ref[i] * (y[i] - m0[i])) / p_ret);
                    }
                }
                (mu1, mu0, eif)
            } else {
                let sum_w0 = sum_w0_acc.finish();
                let bar_w0 = sum_w0 / nf;
                let m0_t_bar = m0_t_acc.finish() / n1_f;
                let r0_bar = aug0_acc.finish() / sum_w0;
                let mu0 = m0_t_bar + r0_bar;
                let d10_bar = mu1 - m0_t_bar;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else if d[i] == 1 {
                        eif.push((y[i] - m0[i] - d10_bar) / p_ret);
                    } else {
                        eif.push(-(w0_ref[i] * ((y[i] - m0[i]) - r0_bar)) / bar_w0);
                    }
                }
                (mu1, mu0, eif)
            }
        }
        Estimand::Atc => {
            let n0_f = n0_ret as f64;
            let q_ret = n0_f / nf;
            let mut y0_acc = NeumaierAccumulator::new();
            let mut m1_c_acc = NeumaierAccumulator::new();
            let mut aug1_acc = NeumaierAccumulator::new();
            let mut sum_w1_acc = NeumaierAccumulator::new();

            for i in 0..n {
                if !retained[i] {
                    continue;
                }
                if d[i] == 0 {
                    y0_acc.add(y[i]);
                    m1_c_acc.add(m1[i]);
                } else {
                    let w1 = w1_ref[i];
                    sum_w1_acc.add(w1);
                    aug1_acc.add(w1 * (y[i] - m1[i]));
                }
            }

            let mu0 = y0_acc.finish() / n0_f;
            if !config.normalize_weights {
                let mu1 = (m1_c_acc.finish() + aug1_acc.finish()) / n0_f;
                let tau = mu1 - mu0;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else if d[i] == 1 {
                        eif.push((w1_ref[i] * (y[i] - m1[i])) / q_ret);
                    } else {
                        eif.push(-(y[i] - m1[i] + tau) / q_ret);
                    }
                }
                (mu1, mu0, eif)
            } else {
                let sum_w1 = sum_w1_acc.finish();
                let bar_w1 = sum_w1 / nf;
                let m1_c_bar = m1_c_acc.finish() / n0_f;
                let r1_bar = aug1_acc.finish() / sum_w1;
                let mu1 = m1_c_bar + r1_bar;
                let d01_bar = m1_c_bar - mu0;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else if d[i] == 1 {
                        eif.push((w1_ref[i] * ((y[i] - m1[i]) - r1_bar)) / bar_w1);
                    } else {
                        eif.push(-(y[i] - m1[i] + d01_bar) / q_ret);
                    }
                }
                (mu1, mu0, eif)
            }
        }
        Estimand::Ato => {
            let mut sum_h_acc = NeumaierAccumulator::new();
            let mut sum_w1_acc = NeumaierAccumulator::new();
            let mut sum_w0_acc = NeumaierAccumulator::new();
            let mut hm1_acc = NeumaierAccumulator::new();
            let mut hm0_acc = NeumaierAccumulator::new();
            let mut aug1_acc = NeumaierAccumulator::new();
            let mut aug0_acc = NeumaierAccumulator::new();

            for i in 0..n {
                if !retained[i] {
                    continue;
                }
                let ei = e_eff[i];
                let hi = ei * (1.0 - ei);
                sum_h_acc.add(hi);
                hm1_acc.add(hi * m1[i]);
                hm0_acc.add(hi * m0[i]);
                if d[i] == 1 {
                    let w1 = w1_ref[i];
                    sum_w1_acc.add(w1);
                    aug1_acc.add(w1 * (y[i] - m1[i]));
                } else {
                    let w0 = w0_ref[i];
                    sum_w0_acc.add(w0);
                    aug0_acc.add(w0 * (y[i] - m0[i]));
                }
            }

            let sum_h = sum_h_acc.finish();
            if sum_h <= 0.0 {
                return Err(IpwError::PositivityViolation {
                    detail: "ATO sum of overlap tilting weights h_i is zero".to_string(),
                });
            }
            let theta_h = sum_h / nf;

            if !config.normalize_weights {
                let mu1 = (hm1_acc.finish() + aug1_acc.finish()) / sum_h;
                let mu0 = (hm0_acc.finish() + aug0_acc.finish()) / sum_h;
                let tau = mu1 - mu0;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else {
                        let ei = e_eff[i];
                        let hi = ei * (1.0 - ei);
                        let base = hi * (m1[i] - m0[i] - tau);
                        let aug = w1_ref[i] * (y[i] - m1[i]) - w0_ref[i] * (y[i] - m0[i]);
                        eif.push((base + aug) / theta_h);
                    }
                }
                (mu1, mu0, eif)
            } else {
                let sum_w1 = sum_w1_acc.finish();
                let sum_w0 = sum_w0_acc.finish();
                let bar_w1 = sum_w1 / nf;
                let bar_w0 = sum_w0 / nf;
                let m1_h_bar = hm1_acc.finish() / sum_h;
                let m0_h_bar = hm0_acc.finish() / sum_h;
                let r1_bar = aug1_acc.finish() / sum_w1;
                let r0_bar = aug0_acc.finish() / sum_w0;
                let mu1 = m1_h_bar + r1_bar;
                let mu0 = m0_h_bar + r0_bar;
                let tau_reg = m1_h_bar - m0_h_bar;
                let mut eif = Vec::with_capacity(n);
                for i in 0..n {
                    if !retained[i] {
                        eif.push(0.0);
                    } else {
                        let ei = e_eff[i];
                        let hi = ei * (1.0 - ei);
                        let base = hi * (m1[i] - m0[i] - tau_reg) / theta_h;
                        let aug = (w1_ref[i] * ((y[i] - m1[i]) - r1_bar)) / bar_w1
                            - (w0_ref[i] * ((y[i] - m0[i]) - r0_bar)) / bar_w0;
                        eif.push(base + aug);
                    }
                }
                (mu1, mu0, eif)
            }
        }
    };

    let tau = mu1 - mu0;
    let mut eif_sq_acc = NeumaierAccumulator::new();
    for &v in &eif {
        eif_sq_acc.add(v * v);
    }
    let mut var_eif = eif_sq_acc.finish() / (nf * nf);
    if config.dof_correction && n > 1 {
        var_eif *= nf / (nf - 1.0);
    }
    let se_eif = var_eif.max(0.0).sqrt();
    let inference_eif = InferenceSummary::from_estimate_se(tau, se_eif, config.alpha)?;

    let (se_m_est, inference_m_est) = if let Some(ps_model) = ps_model_full {
        let se_m = if let Some(design_out) = design_out_opt {
            let owned_design_ps;
            let design_ps = if ps_model.include_intercept == config.include_intercept {
                design_out
            } else {
                owned_design_ps = data.design_matrix(ps_model.include_intercept)?;
                &owned_design_ps
            };
            compute_stacked_m_est_se(
                data,
                ps_model,
                design_ps,
                design_out,
                e_eff,
                retained,
                &resolved.deriv_active,
                m1,
                m0,
                outcome_fit.gamma_treated.as_deref(),
                outcome_fit.gamma_control.as_deref(),
                &eif,
                tau,
                config,
            )?
        } else {
            compute_stacked_m_est_se_fast(
                data,
                ps_model,
                None,
                None,
                info1_cached,
                info0_cached,
                e_eff,
                retained,
                &resolved.deriv_active,
                m1,
                m0,
                outcome_fit.gamma_treated.as_deref(),
                outcome_fit.gamma_control.as_deref(),
                &eif,
                tau,
                config,
            )?
        };
        let inf_m = InferenceSummary::from_estimate_se(tau, se_m, config.alpha)?;
        (Some(se_m), Some(inf_m))
    } else {
        (None, None)
    };

    Ok(AipwEstimate {
        estimand: config.estimand,
        mu1,
        mu0,
        inference_eif,
        inference_m_est,
        se_eif,
        se_m_est,
        eif,
        propensity_scores,
        outcome_fit,
        ess_treated: ipw_weights.ess_treated,
        ess_control: ipw_weights.ess_control,
        cross_fitted,
        n_folds,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_aipw_estimate(
    data: &ObservationalData,
    design_out: &Matrix,
    propensity_scores: Vec<f64>,
    ps_model_full: Option<&PropensityModel>,
    outcome_fit: OutcomeModelFit,
    cross_fitted: bool,
    n_folds: Option<usize>,
    config: &AipwConfig,
) -> Result<AipwEstimate> {
    finalize_aipw_estimate_fast(
        data,
        Some(design_out),
        None,
        None,
        propensity_scores,
        ps_model_full,
        outcome_fit,
        cross_fitted,
        n_folds,
        config,
    )
}
