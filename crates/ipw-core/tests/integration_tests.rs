//! Comprehensive integration, analytical, finite-difference, Monte Carlo,
//! invariance, and edge-case robustness tests for `ipw-core`.

use std::sync::Mutex;

use ipw_core::io::{CsvTable, JsonValue, StreamingCsvReader};
use ipw_core::linalg::{
    bfgs_minimize, cholesky_decompose, cholesky_solve, dot, independent_columns_qr, lu_solve,
    neumaier_sum, num_threads, qr_ols, sample_covariance, set_num_threads, symmetric_jacobi_eigen,
    weighted_gram, welford_mean_var, CsrMatrix, Matrix,
};
use ipw_core::stats::{
    bivariate_normal_cdf, chi2_cdf, erfc, f_cdf, kish_ess, log1p_exp, log_sum_exp, logit,
    normal_cdf, normal_quantile, sigmoid, student_t_cdf, InferenceSummary,
};
use ipw_core::{
    bootstrap_aipw, bootstrap_entropy_balance, bootstrap_ipw, cluster_covariance_logistic,
    cluster_inference_from_influence, cluster_se_from_influence, compute_balance,
    compute_ipw_weights, crump_optimal_threshold, estimate_aipw, estimate_aipw_from_propensity,
    estimate_entropy_balance, estimate_ipw, estimate_ipw_from_propensity, estimate_matching,
    estimate_matching_from_propensity, fit_propensity_logistic, generate_synthetic_cohort,
    multiplier_bootstrap_influence, permutation_test_aipw, permutation_test_ipw, predict_logistic,
    solve_entropy_dual, stratified_kfold_indices, trim_to_overlap_subsample, AipwConfig,
    BalanceConfig, BiasAdjustWeighting, DistanceMetric, EntropyBalanceConfig, Estimand, IpwConfig,
    IpwError, IpwNormalization, LogisticConfig, MatchingConfig, MomentOrder, ObservationalData,
    OutcomeModelSpec, PropensityModel, SmdDenominator, SyntheticDgpConfig, TrimPolicy,
    Xoshiro256PlusPlus,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// Guards global `set_num_threads` changes against concurrent test interference.
static THREAD_POOL_LOCK: Mutex<()> = Mutex::new(());

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol && actual.is_finite(),
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn perturb_propensity_model(
    data: &ObservationalData,
    base: &PropensityModel,
    beta_new: &[f64],
) -> Result<PropensityModel, Box<dyn std::error::Error>> {
    let design = data.design_matrix(base.include_intercept)?;
    let eta = design.matvec(beta_new)?;
    let probs: Vec<f64> = eta.iter().map(|&v| sigmoid(v)).collect();
    let mut perturbed = base.clone();
    perturbed.coefficients = beta_new.to_vec();
    perturbed.linear_predictor = eta;
    perturbed.propensity_scores = probs;
    Ok(perturbed)
}

fn eval_logistic_penalized_ll(
    design: &Matrix,
    d: &[u8],
    beta: &[f64],
    lambda: f64,
    include_intercept: bool,
) -> Result<f64, Box<dyn std::error::Error>> {
    let n = design.nrows();
    let mut ll = 0.0_f64;
    for (i, &di) in d.iter().enumerate().take(n) {
        let eta = dot(design.row(i)?, beta)?;
        ll += (di as f64) * eta - log1p_exp(eta);
    }
    if lambda > 0.0 {
        let start = if include_intercept { 1 } else { 0 };
        let pen: f64 = beta[start..].iter().map(|&b| b * b).sum();
        ll -= 0.5 * lambda * pen;
    }
    Ok(ll)
}

fn eval_logistic_penalized_grad_and_hess(
    design: &Matrix,
    d: &[u8],
    beta: &[f64],
    lambda: f64,
    include_intercept: bool,
) -> Result<(Vec<f64>, Matrix), Box<dyn std::error::Error>> {
    let n = design.nrows();
    let k = design.ncols();
    let mut grad = vec![0.0_f64; k];
    let mut weights = vec![0.0_f64; n];
    for (i, &di) in d.iter().enumerate().take(n) {
        let row = design.row(i)?;
        let p = sigmoid(dot(row, beta)?);
        let resid = (di as f64) - p;
        for (g, &xij) in grad.iter_mut().zip(row.iter()) {
            *g += resid * xij;
        }
        weights[i] = p * (1.0 - p);
    }
    let mut hess = weighted_gram(design, &weights)?;
    if lambda > 0.0 {
        let start = if include_intercept { 1 } else { 0 };
        for j in start..k {
            grad[j] -= lambda * beta[j];
            let cur = hess.get(j, j)?;
            hess.set(j, j, cur + lambda)?;
        }
    }
    Ok((grad, hess))
}

fn eval_ebal_dual_objective(
    c: &Matrix,
    targets: &[f64],
    q: &[f64],
    lambda: &[f64],
) -> Result<f64, Box<dyn std::error::Error>> {
    let n = c.nrows();
    let mut u = Vec::with_capacity(n);
    for (i, &qi) in q.iter().enumerate().take(n) {
        let row = c.row(i)?;
        let mut diff_dot = 0.0_f64;
        for ((&cij, &mj), &lj) in row.iter().zip(targets.iter()).zip(lambda.iter()) {
            diff_dot += (cij - mj) * lj;
        }
        u.push(qi.ln() - diff_dot);
    }
    Ok(log_sum_exp(&u)?)
}

fn eval_ebal_dual_grad_hess(
    c: &Matrix,
    targets: &[f64],
    q: &[f64],
    lambda: &[f64],
) -> Result<(Vec<f64>, Matrix), Box<dyn std::error::Error>> {
    let n = c.nrows();
    let r = c.ncols();
    let l_val = eval_ebal_dual_objective(c, targets, q, lambda)?;
    let mut w = Vec::with_capacity(n);
    let mut c_bar = vec![0.0_f64; r];
    for (i, &qi) in q.iter().enumerate().take(n) {
        let row = c.row(i)?;
        let mut diff_dot = 0.0_f64;
        for ((&cij, &mj), &lj) in row.iter().zip(targets.iter()).zip(lambda.iter()) {
            diff_dot += (cij - mj) * lj;
        }
        let wi = (qi.ln() - diff_dot - l_val).exp();
        w.push(wi);
        for (cb, (&cij, &mj)) in c_bar.iter_mut().zip(row.iter().zip(targets.iter())) {
            *cb += wi * (cij - mj);
        }
    }
    let grad: Vec<f64> = c_bar.iter().map(|&v| -v).collect();
    let mut hess = Matrix::zeros(r, r);
    for (i, &wi) in w.iter().enumerate().take(n) {
        let row = c.row(i)?;
        for a in 0..r {
            let da = (row[a] - targets[a]) - c_bar[a];
            for b in 0..r {
                let db = (row[b] - targets[b]) - c_bar[b];
                let cur = hess.get(a, b)?;
                hess.set(a, b, cur + wi * da * db)?;
            }
        }
    }
    Ok((grad, hess))
}

fn permute_data(
    data: &ObservationalData,
    perm: &[usize],
) -> Result<ObservationalData, Box<dyn std::error::Error>> {
    let n = data.n_obs();
    let p = data.n_features();
    let mut y = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * p);
    let mut bw = data.base_weights().map(|_| Vec::with_capacity(n));
    for &idx in perm {
        y.push(data.y()[idx]);
        d.push(data.d()[idx]);
        x.extend_from_slice(data.x().row(idx)?);
        if let (Some(src), Some(dst)) = (data.base_weights(), bw.as_mut()) {
            dst.push(src[idx]);
        }
    }
    Ok(ObservationalData::new(
        y,
        d,
        Matrix::from_vec(n, p, x)?,
        Some(data.feature_names().to_vec()),
        bw,
    )?)
}

// ===========================================================================
// 1. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (checked to <= 1e-10)
// ===========================================================================

#[test]
fn exact_closed_form_logistic_mle_2x2_table() -> TestResult {
    // 2x2 saturated contingency table:
    // X=0: n00=30 (D=0), n01=10 (D=1) => p0 = 10/40 = 0.25
    // X=1: n10=15 (D=0), n11=25 (D=1) => p1 = 25/40 = 0.625
    let (n00, n01, n10, n11) = (30usize, 10usize, 15usize, 25usize);
    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x = Vec::new();
    for &(xv, dv, cnt) in &[
        (0.0, 0u8, n00),
        (0.0, 1u8, n01),
        (1.0, 0u8, n10),
        (1.0, 1u8, n11),
    ] {
        for i in 0..cnt {
            x.push(xv);
            d.push(dv);
            y.push(1.0 + xv + (dv as f64) + 0.01 * (i as f64));
        }
    }
    let n = d.len();
    let data = ObservationalData::new(y, d, Matrix::from_vec(n, 1, x)?, None, None)?;
    let ps = fit_propensity_logistic(&data, &LogisticConfig::default())?;

    let p0: f64 = 10.0 / 40.0;
    let p1: f64 = 25.0 / 40.0;
    let beta0_exact = (p0 / (1.0 - p0)).ln();
    let beta1_exact = ((p1 / (1.0 - p1)) / (p0 / (1.0 - p0))).ln();
    let se0_exact = (1.0 / (n00 as f64) + 1.0 / (n01 as f64)).sqrt();
    let se1_exact =
        (1.0 / (n00 as f64) + 1.0 / (n01 as f64) + 1.0 / (n10 as f64) + 1.0 / (n11 as f64)).sqrt();
    let ll_exact = (n01 as f64) * p0.ln()
        + (n00 as f64) * (1.0 - p0).ln()
        + (n11 as f64) * p1.ln()
        + (n10 as f64) * (1.0 - p1).ln();
    let p_bar = ((n01 + n11) as f64) / (n as f64);
    let ll0_exact = ((n01 + n11) as f64) * p_bar.ln() + ((n00 + n10) as f64) * (1.0 - p_bar).ln();
    let brier_exact = (40.0 * p0 * (1.0 - p0) + 40.0 * p1 * (1.0 - p1)) / (n as f64);

    assert_close(ps.coefficients[0], beta0_exact, 1e-12, "2x2 beta0");
    assert_close(ps.coefficients[1], beta1_exact, 1e-12, "2x2 beta1");
    assert_close(ps.se_mle[0], se0_exact, 1e-12, "2x2 se_mle[0]");
    assert_close(ps.se_mle[1], se1_exact, 1e-12, "2x2 se_mle[1]");
    assert_close(ps.se_hc0[0], se0_exact, 1e-12, "2x2 se_hc0[0]");
    assert_close(ps.se_hc0[1], se1_exact, 1e-12, "2x2 se_hc0[1]");
    assert_close(ps.log_likelihood, ll_exact, 1e-11, "2x2 log_likelihood");
    assert_close(ps.null_log_likelihood, ll0_exact, 1e-11, "2x2 null_ll");
    assert_close(ps.brier_score, brier_exact, 1e-12, "2x2 brier");
    Ok(())
}

#[test]
fn exact_closed_form_ipw_saturated_binary_covariate() -> TestResult {
    // Stratified binary covariate X in {0, 1}:
    // Stratum X=0 (n=20): D=0 (15 obs, mean Y=2.0), D=1 (5 obs, mean Y=5.0) => e0 = 0.25, tau0 = 3.0
    // Stratum X=1 (n=30): D=0 (10 obs, mean Y=6.0), D=1 (20 obs, mean Y=11.0) => e1 = 2/3, tau1 = 5.0
    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x = Vec::new();
    let cells = [
        (0.0, 0u8, 15usize, 2.0_f64),
        (0.0, 1u8, 5usize, 5.0_f64),
        (1.0, 0u8, 10usize, 6.0_f64),
        (1.0, 1u8, 20usize, 11.0_f64),
    ];
    for &(xv, dv, cnt, ybar) in &cells {
        for i in 0..cnt {
            // Centered alternating offsets preserve exact cell mean while creating non-zero variance.
            let delta = if i % 2 == 0 {
                if i + 1 < cnt {
                    0.4
                } else {
                    0.0
                }
            } else {
                -0.4
            };
            x.push(xv);
            d.push(dv);
            y.push(ybar + delta);
        }
    }
    let data = ObservationalData::new(y, d, Matrix::from_vec(50, 1, x)?, None, None)?;

    let e0 = 0.25_f64;
    let e1 = 2.0 / 3.0;
    let ate_exact = (20.0 / 50.0) * 3.0 + (30.0 / 50.0) * 5.0; // 4.2
    let att_exact = (5.0 / 25.0) * 3.0 + (20.0 / 25.0) * 5.0; // 4.6
    let atc_exact = (15.0 / 25.0) * 3.0 + (10.0 / 25.0) * 5.0; // 3.8
    let h0 = e0 * (1.0 - e0);
    let h1 = e1 * (1.0 - e1);
    let ato_exact = (20.0 * h0 * 3.0 + 30.0 * h1 * 5.0) / (20.0 * h0 + 30.0 * h1);

    for (estimand, expected) in [
        (Estimand::Ate, ate_exact),
        (Estimand::Att, att_exact),
        (Estimand::Atc, atc_exact),
        (Estimand::Ato, ato_exact),
    ] {
        for norm in [IpwNormalization::Hajek, IpwNormalization::HorvitzThompson] {
            let est = estimate_ipw(
                &data,
                &IpwConfig {
                    estimand,
                    normalization: norm,
                    ..IpwConfig::default()
                },
            )?;
            assert_close(
                est.inference_m_est.estimate,
                expected,
                1e-11,
                &format!("saturated IPW ({estimand:?}, {norm:?})"),
            );
        }
    }
    Ok(())
}

#[test]
fn exact_closed_form_aipw_double_robustness_linear_outcome() -> TestResult {
    // True noiseless linear outcome: Y = 1.5 + 2.0 * X1 - 0.75 * X2 + tau_true * D.
    // By double robustness, even a severely misspecified (e.g. ridge-biased) propensity score
    // yields exact tau_hat == tau_true to machine precision!
    let tau_true = 3.25_f64;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(101);
    let n = 120;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let p = sigmoid(0.4 * x1 - 0.6 * x2);
        let di = if ((i as f64 / n as f64) < p && i % 3 != 0) || i % 5 == 0 {
            1u8
        } else {
            0u8
        };
        let yi = 1.5 + 2.0 * x1 - 0.75 * x2 + tau_true * (di as f64);
        x_data.push(x1);
        x_data.push(x2);
        d.push(di);
        y.push(yi);
    }
    let data = ObservationalData::new(y, d, Matrix::from_vec(n, 2, x_data)?, None, None)?;

    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        for normalize_weights in [false, true] {
            let est = estimate_aipw(
                &data,
                &AipwConfig {
                    estimand,
                    normalize_weights,
                    logistic_config: LogisticConfig {
                        ridge_lambda: 25.0, // strongly misspecified propensity weights
                        ..LogisticConfig::default()
                    },
                    ..AipwConfig::default()
                },
            )?;
            assert_close(
                est.inference_eif.estimate,
                tau_true,
                1e-12,
                &format!("AIPW double robustness ({estimand:?}, norm={normalize_weights})"),
            );
            assert!(
                est.se_eif < 1e-12,
                "noiseless linear DGP should give zero EIF SE"
            );
        }
    }

    // Saturated binary covariate AIPW exact cell formula & zero EIF mean
    let mut y2 = Vec::new();
    let mut d2 = Vec::new();
    let mut x2 = Vec::new();
    for &(xv, dv, cnt, base_y) in &[
        (0.0, 0u8, 12usize, 1.0_f64),
        (0.0, 1u8, 8usize, 4.0_f64),
        (1.0, 0u8, 6usize, 5.0_f64),
        (1.0, 1u8, 14usize, 10.0_f64),
    ] {
        for i in 0..cnt {
            x2.push(xv);
            d2.push(dv);
            y2.push(base_y + 0.1 * ((i as f64) - 0.5 * ((cnt - 1) as f64)));
        }
    }
    let bin_data = ObservationalData::new(y2, d2, Matrix::from_vec(40, 1, x2)?, None, None)?;
    let aipw_sat = estimate_aipw(&bin_data, &AipwConfig::default())?;
    let expected_ate = (20.0 / 40.0) * (4.0 - 1.0) + (20.0 / 40.0) * (10.0 - 5.0); // 4.0
    assert_close(
        aipw_sat.inference_eif.estimate,
        expected_ate,
        1e-12,
        "saturated AIPW ATE",
    );
    assert_close(neumaier_sum(&aipw_sat.eif), 0.0, 1e-11, "AIPW sum(EIF)=0");
    Ok(())
}

#[test]
fn exact_closed_form_entropy_balancing_binary_and_kl() -> TestResult {
    // Single binary covariate X in {0, 1}:
    // Controls (N0 = 50): 40 with X=0 (Y=2.0), 10 with X=1 (Y=6.0)
    // Treated (N1 = 25): 10 with X=0 (Y=5.0), 15 with X=1 (Y=11.0) -> target mean p1 = 15/25 = 0.6
    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x = Vec::new();
    for _ in 0..40 {
        x.push(0.0);
        d.push(0);
        y.push(2.0);
    }
    for _ in 0..10 {
        x.push(1.0);
        d.push(0);
        y.push(6.0);
    }
    for _ in 0..10 {
        x.push(0.0);
        d.push(1);
        y.push(5.0);
    }
    for _ in 0..15 {
        x.push(1.0);
        d.push(1);
        y.push(11.0);
    }
    let data = ObservationalData::new(y, d, Matrix::from_vec(75, 1, x)?, None, None)?;
    let ebal = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            ..EntropyBalanceConfig::default()
        },
    )?;

    let p1 = 0.6_f64;
    let p0 = 10.0 / 50.0; // 0.2
    let w_x0_exact = (1.0 - p1) / 40.0;
    let w_x1_exact = p1 / 10.0;
    let mu1_exact = (10.0 * 5.0 + 15.0 * 11.0) / 25.0; // 8.6
    let mu0_exact = (1.0 - p1) * 2.0 + p1 * 6.0; // 4.4
    let att_exact = mu1_exact - mu0_exact; // 4.2
    let kl_exact = p1 * (p1 / p0).ln() + (1.0 - p1) * ((1.0 - p1) / (1.0 - p0)).ln();
    let dual_z_exact = ((1.0 - p1) * p0 / (p1 * (1.0 - p0))).ln();
    let ess_exact = 1.0 / (40.0 * w_x0_exact * w_x0_exact + 10.0 * w_x1_exact * w_x1_exact);

    let dual = ebal.control_dual.as_ref().ok_or("missing control_dual")?;
    assert_close(ebal.mu1, mu1_exact, 1e-12, "ebal binary mu1");
    assert_close(ebal.mu0, mu0_exact, 1e-12, "ebal binary mu0");
    assert_close(
        ebal.inference_m_est.estimate,
        att_exact,
        1e-12,
        "ebal binary ATT",
    );
    assert_close(ebal.w_control[0], w_x0_exact, 1e-13, "ebal weight X=0");
    assert_close(ebal.w_control[40], w_x1_exact, 1e-13, "ebal weight X=1");
    assert_close(dual.kl_divergence, kl_exact, 1e-12, "ebal binary KL");
    assert_close(
        dual.dual_multipliers[0],
        dual_z_exact,
        1e-12,
        "ebal dual Z*",
    );
    assert_close(dual.ess, ess_exact, 1e-11, "ebal binary ESS");
    Ok(())
}

#[test]
fn exact_closed_form_abadie_imbens_matching_and_variance() -> TestResult {
    // Treated (N1 = 3): x = [1.0, 5.0, 9.0], y = [10.0, 18.0, 26.0] (slope=2, intercept=8)
    // Controls (N0 = 4): x = [0.0, 4.0, 8.0, 12.0], y = [2.0, 10.0, 18.0, 26.0] (slope=2, intercept=2)
    // Note: each treated unit i has distance 1.0 to exact nearest control c_i (0->0, 1->1, 2->2),
    // and distance >= 3.0 to all other controls -> unique 1-NN matches!
    // Uncorrected tau: Y_t - Y_c = (10-2, 18-10, 26-18) = (8, 8, 8) -> 8.0.
    // Bias correction: m0(x) = 2 + 2x => m0(x_t) - m0(x_c) = 2*(1-0) = 2.0 for every pair!
    // So tau_bc = 8.0 - 2.0 = 6.0 (exact constant treatment effect Y(1)-Y(0) = 6.0!).
    // Furthermore, conditional residuals are zero? Wait: if Y_c has exact linear fit + known noise:
    // Let's add known alternating noise +1/-1 on treated and controls? Better: keep exact linear
    // on controls at [0, 4, 8, 12] -> wait, if noise is 0, sigma^2 = 0, so let's test nonzero
    // exact variance separately or add small known perturbation on control 3 (unmatched).
    let y = vec![10.0, 18.0, 26.0, 2.0, 10.0, 18.0, 26.0];
    let d = vec![1, 1, 1, 0, 0, 0, 0];
    let x = Matrix::from_vec(7, 1, vec![1.0, 5.0, 9.0, 0.0, 4.0, 8.0, 12.0])?;
    let data = ObservationalData::new(y, d, x, None, None)?;

    let res = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Euclidean,
            n_matches: 1,
            variance_matches: 1,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            ..MatchingConfig::default()
        },
    )?;

    assert_close(res.estimate_uncorrected, 8.0, 1e-12, "AI uncorrected ATT");
    assert_close(res.bias_correction, 2.0, 1e-12, "AI bias correction");
    assert_close(
        res.inference_population.estimate,
        6.0,
        1e-12,
        "AI bias-corrected ATT",
    );
    assert_close(res.mean_match_distance, 1.0, 1e-12, "AI mean distance");
    assert_close(res.max_match_distance, 1.0, 1e-12, "AI max distance");
    // Match counts: c0=1, c1=1, c2=1, c3=0
    assert_close(res.match_counts[3], 1.0, 1e-12, "K_M(c0)");
    assert_close(res.match_counts[4], 1.0, 1e-12, "K_M(c1)");
    assert_close(res.match_counts[5], 1.0, 1e-12, "K_M(c2)");
    assert_close(res.match_counts[6], 0.0, 1e-12, "K_M(c3)");

    // Exact non-zero within-arm conditional variance test (J=1, M=1, ATT, no bias adjust):
    // Treated: (x=0, y=5), (x=10, y=7) -> within-arm J=1 pair (0,1), sigma^2_T = 0.5*(5-7)^2 = 2.0
    // Control: (x=0, y=1), (x=0.1, y=3), (x=10, y=2), (x=10.1, y=6)
    //   c0 matches c1 (y: 1, 3) => sigma^2(c0) = 0.5*(1-3)^2 = 2.0
    //   c2 matches c3 (y: 2, 6) => sigma^2(c2) = 0.5*(2-6)^2 = 8.0
    //   t0 matches c0 (K_M(c0)=1, K_M^(2)(c0)=1), t1 matches c2 (K_M(c2)=1, K_M^(2)(c2)=1)
    //   Conditional variance V_sample = (1/4) * [ (2+2) + (1^2 + 1 - 1)*2 + (1^2 + 1 - 1)*8 ] = 14 / 4 = 3.5
    let data2 = ObservationalData::new(
        vec![5.0, 7.0, 1.0, 3.0, 2.0, 6.0],
        vec![1, 1, 0, 0, 0, 0],
        Matrix::from_vec(6, 1, vec![0.0, 10.0, 0.0, 0.1, 10.0, 10.1])?,
        None,
        None,
    )?;
    let res2 = estimate_matching(
        &data2,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Euclidean,
            n_matches: 1,
            variance_matches: 1,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    // tau_0 = 5 - 1 = 4, tau_1 = 7 - 2 = 5 -> ATT = 4.5
    assert_close(res2.inference_population.estimate, 4.5, 1e-12, "exact ATT2");
    assert_close(res2.conditional_variances[0], 2.0, 1e-12, "sigma^2(t0)");
    assert_close(res2.conditional_variances[2], 2.0, 1e-12, "sigma^2(c0)");
    assert_close(res2.conditional_variances[4], 8.0, 1e-12, "sigma^2(c2)");
    // Note: AI (2006) population variance for ATT:
    // V_E_cond = (1/N1^2) sum_{i in T} ( (tau_i - tau_hat)^2 ... no: wait! Let's check AI(2006) exact formula:
    // V_pop = (1/N1^2) * [ sum_{i: D=1} (tau_hat(i) - tau_hat)^2 + sum_i (K_M^2(i) - K_M^(2)(i) * (D==0)) ... ]
    // Wait: for M=1, K_M(c0)=1 and K_M^(2)(c0)=1, so sample variance = (1/4)*(2 + 2 + 1*2 + 1*8)?
    // Actually K_M(i)^2 - K_M^(2)(i) = 0 when K_M=1, K_M^(2)=1, wait: for treated D=1, weight is 1^2 * sigma^2_T,
    // and for matched control c0: (K_M^2 + (2/M - 1) K_M - K_M^(2))? No: for M=1, 1^2 = 1!
    // Let's check directly: t0 has y1 - y0(match) = 5 - 1 = 4, variance of t0's term is sigma^2_T(0) + sigma^2_C(c0) = 2 + 2 = 4.
    // t1 has y1 - y0(match) = 7 - 2 = 5, variance is sigma^2_T(1) + sigma^2_C(c2) = 2 + 8 = 10.
    // Total conditional variance = (4 + 10) / 2^2 = 14 / 4 = 3.5!
    // And population variance adds (1/N1^2) sum_{i: D=1} (tau_hat_i - tau_hat)^2? Actually (1/N1^2) * [(4 - 4.5)^2 + (5 - 4.5)^2] = 0.5 / 4 = 0.125 -> total 3.625 (or with DOF / exact AI term).
    assert_close(
        res2.se_ai_sample,
        3.5_f64.sqrt(),
        1e-12,
        "exact AI sample SE",
    );
    assert_close(
        res2.se_ai_population,
        (0.5_f64 / 4.0).sqrt(),
        1e-12,
        "exact AI pop SE",
    );
    Ok(())
}

#[test]
fn exact_closed_form_lmz_ato_overlap_balance() -> TestResult {
    // Li, Morgan & Zaslavsky (2018, JASA) Theorem 3:
    // For logistic propensity score with intercept, overlap weights h(x) = e(x)(1-e(x))
    // satisfy sum_{D=1} (1-e_i) x_i / sum_{D=1} (1-e_i) == sum_{D=0} e_i x_i / sum_{D=0} e_i
    // identically in finite samples for every covariate!
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 600,
        n_features: 10,
        seed: 77_001,
        ..SyntheticDgpConfig::default()
    })?;
    let ato = estimate_ipw(
        &cohort.data,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let bal = compute_balance(
        &cohort.data,
        &ato.weights.w_treated,
        &ato.weights.w_control,
        &BalanceConfig::default(),
    )?;
    for row in &bal.rows {
        assert_close(
            row.mean_treated_post,
            row.mean_control_post,
            1e-13,
            &format!("LMZ exact mean equality for {}", row.name),
        );
        assert!(row.abs_smd_post < 1e-12);
    }

    // Direct algebraic formula verification for mu1, mu0
    let mut num1 = 0.0_f64;
    let mut den1 = 0.0_f64;
    let mut num0 = 0.0_f64;
    let mut den0 = 0.0_f64;
    for i in 0..cohort.data.n_obs() {
        let ei = ato.propensity.propensity_scores[i];
        let yi = cohort.data.y()[i];
        if cohort.data.d()[i] == 1 {
            num1 += (1.0 - ei) * yi;
            den1 += 1.0 - ei;
        } else {
            num0 += ei * yi;
            den0 += ei;
        }
    }
    assert_close(ato.mu1, num1 / den1, 1e-13, "ATO mu1");
    assert_close(ato.mu0, num0 / den0, 1e-13, "ATO mu0");
    Ok(())
}

#[test]
fn exact_closed_form_balance_smd_vr_ks_ess() -> TestResult {
    // Hand-computed N=6, p=1 cohort with non-uniform weights
    // Treated (3): x = [2.0, 4.0, 6.0], w_t = [1.0, 2.0, 1.0] (sum=4, sum_w2=6 => ESS = 16/6)
    // Control (3): x = [0.0, 2.0, 4.0], w_c = [1.0, 1.0, 2.0] (sum=4, sum_w2=6 => ESS = 16/6)
    let data = ObservationalData::new(
        vec![1.0; 6],
        vec![1, 1, 1, 0, 0, 0],
        Matrix::from_vec(6, 1, vec![2.0, 4.0, 6.0, 0.0, 2.0, 4.0])?,
        Some(vec!["biomarker".to_string()]),
        None,
    )?;
    let wt = vec![1.0, 2.0, 1.0, 0.0, 0.0, 0.0];
    let wc = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0];

    // Pre means: T=4.0, C=2.0; Pre sample vars: s1^2 = 4.0, s0^2 = 4.0 -> pooled SD = 2.0
    // Pre SMD = (4 - 2) / 2 = 1.0; VR_pre = 1.0
    // Post means: T_w = (2+8+6)/4 = 4.0, C_w = (0+2+8)/4 = 2.5
    // Post SMD (Pooled/Treated/Control all have denominator 2.0) = (4.0 - 2.5) / 2.0 = 0.75
    // Reliability-weight unbiased weighted variance:
    //   denom = (sum w)^2 - sum w^2 = 16 - 6 = 10 -> factor = sum_w / denom = 4 / 10
    //   T_w: sum w_i (x_i - 4)^2 = 1*4 + 2*0 + 1*4 = 8 => s1_w^2 = 8 * 4 / 10 = 3.2
    //   C_w: sum w_i (x_i - 2.5)^2 = 1*6.25 + 1*0.25 + 2*2.25 = 11.0 => s0_w^2 = 11.0 * 4 / 10 = 4.4
    //   VR_post = 3.2 / 4.4 = 8 / 11
    for denom in [
        SmdDenominator::Pooled,
        SmdDenominator::Treated,
        SmdDenominator::Control,
        SmdDenominator::WeightedPooled,
    ] {
        let diag = compute_balance(
            &data,
            &wt,
            &wc,
            &BalanceConfig {
                denominator: denom,
                ..BalanceConfig::default()
            },
        )?;
        let row = &diag.rows[0];
        assert_close(row.mean_treated_pre, 4.0, 1e-13, "mean_t_pre");
        assert_close(row.mean_control_pre, 2.0, 1e-13, "mean_c_pre");
        assert_close(row.mean_treated_post, 4.0, 1e-13, "mean_t_post");
        assert_close(row.mean_control_post, 2.5, 1e-13, "mean_c_post");
        assert_close(row.variance_ratio_pre, 1.0, 1e-13, "vr_pre");
        assert_close(row.variance_ratio_post, 3.2 / 4.4, 1e-13, "vr_post");
        assert_close(diag.ess_treated, 16.0 / 6.0, 1e-13, "ess_treated");
        assert_close(diag.ess_control, 16.0 / 6.0, 1e-13, "ess_control");

        let expected_smd_post = match denom {
            SmdDenominator::WeightedPooled => (4.0 - 2.5) / (0.5_f64 * (3.2 + 4.4)).sqrt(),
            _ => 0.75,
        };
        assert_close(row.smd_post, expected_smd_post, 1e-13, "smd_post");
        // Pre KS: at x=1 -> |0 - 1/3| = 1/3, at x=3 -> |1/3 - 2/3| = 1/3, at x=4 -> |2/3 - 1| = 1/3 -> 1/3?
        // Actually at x=2: F_T(2)=1/3, F_C(2)=2/3 -> |1/3 - 2/3| = 1/3; at x=0: |0 - 1/3|=1/3; at x=4: |2/3 - 1|=1/3 -> 1/3!
        assert_close(row.ks_pre, 1.0 / 3.0, 1e-13, "ks_pre");
        // Post KS at x=2: F_T_w(2)=0.25, F_C_w(2)=0.50 -> diff=0.25; at x=4: F_T_w(4)=0.75, F_C_w(4)=1.0 -> diff=0.25 -> max=0.25!
        assert_close(row.ks_post, 0.25, 1e-13, "ks_post");
    }
    Ok(())
}

#[test]
fn exact_closed_form_crump_threshold_and_special_functions() -> TestResult {
    // Two-point propensity distribution: 90 at e=0.5 (g=4), 10 at e=0.01 (g=101.0101...)
    // 2 * E[g] = 2 * (0.9 * 4 + 0.1 * 101.0101) = 27.402 < 101.0101 => drops 10 extreme points
    // Cut at k=90 gives gamma* = 2 * 4 = 8 -> alpha* = 0.5 - sqrt(0.25 - 1/8) = 0.5 - sqrt(0.125)
    let mut e = vec![0.5; 90];
    e.extend(vec![0.01; 10]);
    let alpha_star = crump_optimal_threshold(&e)?;
    let expected_alpha = 0.5 - (0.125_f64).sqrt();
    assert_close(alpha_star, expected_alpha, 1e-13, "Crump 2-point exact");

    // Exact special function identities
    for &x in &[0.0, 0.35, 1.25, 3.7] {
        assert_close(erfc(x) + erfc(-x), 2.0, 1e-14, "erfc symmetry");
        assert_close(
            normal_cdf(x) + normal_cdf(-x),
            1.0,
            1e-14,
            "normal_cdf symmetry",
        );
    }
    assert_close(
        chi2_cdf(4.5, 2.0)?,
        1.0 - (-2.25_f64).exp(),
        1e-13,
        "chi2(df=2)",
    );
    assert_close(f_cdf(3.0, 2.0, 2.0)?, 3.0 / 4.0, 1e-13, "F(2,2) exact");
    assert_close(student_t_cdf(0.0, 5.0)?, 0.5, 1e-14, "t(0)=0.5");
    assert_close(
        bivariate_normal_cdf(0.0, 0.0, 0.5)?,
        1.0 / 3.0,
        1e-14,
        "Phi2(0,0,0.5)=1/3",
    );
    assert_close(logit(sigmoid(2.345))?, 2.345, 1e-13, "logit(sigmoid)");
    assert_close(
        log_sum_exp(&[1000.0, 1000.0])?,
        1000.0 + std::f64::consts::LN_2,
        1e-13,
        "log_sum_exp overflow safety",
    );
    assert_close(kish_ess(&[0.25, 0.25, 0.25, 0.25])?, 4.0, 1e-14, "kish ESS");
    Ok(())
}

// ===========================================================================
// 2. FINITE-DIFFERENCE VERIFICATION OF ANALYTICAL GRADIENTS / JACOBIANS / HESSIANS
// ===========================================================================

#[test]
fn fd_verify_logistic_mle_gradient_and_hessian_unpenalized_and_ridge() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 180,
        n_features: 4,
        seed: 55_101,
        ..SyntheticDgpConfig::default()
    })?;
    let design = cohort.data.design_matrix(true)?;
    let d = cohort.data.d();
    let k = design.ncols();
    let beta_probe = [0.25, -0.45, 0.30, -0.20, 0.55];
    let h = 1e-6_f64;

    for &lambda in &[0.0_f64, 2.75_f64] {
        let (grad, hess) =
            eval_logistic_penalized_grad_and_hess(&design, d, &beta_probe, lambda, true)?;

        // Check analytical score g(beta) against central finite differences of ll_pen(beta).
        for j in 0..k {
            let mut bp = beta_probe;
            let mut bm = beta_probe;
            bp[j] += h;
            bm[j] -= h;
            let llp = eval_logistic_penalized_ll(&design, d, &bp, lambda, true)?;
            let llm = eval_logistic_penalized_ll(&design, d, &bm, lambda, true)?;
            let fd_g = (llp - llm) / (2.0 * h);
            assert_close(
                grad[j],
                fd_g,
                1e-7,
                &format!("logistic gradient j={j}, lambda={lambda}"),
            );
        }

        // Check analytical Fisher information I(beta) = -H(beta) against central FD of g(beta).
        for j in 0..k {
            let mut bp = beta_probe;
            let mut bm = beta_probe;
            bp[j] += h;
            bm[j] -= h;
            let (gp, _) = eval_logistic_penalized_grad_and_hess(&design, d, &bp, lambda, true)?;
            let (gm, _) = eval_logistic_penalized_grad_and_hess(&design, d, &bm, lambda, true)?;
            for i in 0..k {
                let fd_fisher_ij = -(gp[i] - gm[i]) / (2.0 * h);
                assert_close(
                    hess.get(i, j)?,
                    fd_fisher_ij,
                    1e-7,
                    &format!("logistic Hessian ({i},{j}), lambda={lambda}"),
                );
            }
        }

        // Also check fitted MLE solution matches library PropensityModel and has zero gradient.
        let fitted = fit_propensity_logistic(
            &cohort.data,
            &LogisticConfig {
                ridge_lambda: lambda,
                ..LogisticConfig::default()
            },
        )?;
        let (grad_hat, hess_hat) =
            eval_logistic_penalized_grad_and_hess(&design, d, &fitted.coefficients, lambda, true)?;
        for (j, &gj) in grad_hat.iter().enumerate() {
            assert!(gj.abs() < 1e-10, "MLE grad[{j}]={gj} not zero");
            for l in 0..k {
                assert_close(
                    fitted.fisher_info.get(j, l)?,
                    hess_hat.get(j, l)?,
                    1e-10,
                    "fitted Fisher info match",
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fd_verify_ipw_m_estimation_jacobian_all_estimands() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        seed: 55_102,
        ..SyntheticDgpConfig::default()
    })?;
    let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let design = cohort.data.design_matrix(true)?;
    let n = cohort.data.n_obs();
    let k = design.ncols();
    let d = cohort.data.d();
    let y = cohort.data.y();
    let h = 1e-6_f64;

    for &estimand in &[Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        for &norm in &[IpwNormalization::Hajek, IpwNormalization::HorvitzThompson] {
            let cfg = IpwConfig {
                estimand,
                normalization: norm,
                ..IpwConfig::default()
            };
            let est = estimate_ipw_from_propensity(&cohort.data, &ps, &cfg)?;

            // Central finite-difference Jacobian d(tau)/d(beta_j)
            let mut jac_fd = vec![0.0_f64; k];
            for j in 0..k {
                let mut bp = ps.coefficients.clone();
                let mut bm = ps.coefficients.clone();
                bp[j] += h;
                bm[j] -= h;
                let ps_p = perturb_propensity_model(&cohort.data, &ps, &bp)?;
                let ps_m = perturb_propensity_model(&cohort.data, &ps, &bm)?;
                let ep = estimate_ipw_from_propensity(&cohort.data, &ps_p, &cfg)?;
                let em = estimate_ipw_from_propensity(&cohort.data, &ps_m, &cfg)?;
                jac_fd[j] = (ep.inference_m_est.estimate - em.inference_m_est.estimate) / (2.0 * h);
            }

            // Reconstruct unit-level phi_0 (known-PS IF) and verify exact stacked sandwich SE!
            let w1 = &est.weights.w_treated;
            let w0 = &est.weights.w_control;
            let nf = n as f64;
            let tau = est.inference_m_est.estimate;
            let mut phi0 = vec![0.0_f64; n];
            match norm {
                IpwNormalization::Hajek => {
                    let bar_w1 = neumaier_sum(w1) / nf;
                    let bar_w0 = neumaier_sum(w0) / nf;
                    for i in 0..n {
                        phi0[i] = (w1[i] * (y[i] - est.mu1)) / bar_w1
                            - (w0[i] * (y[i] - est.mu0)) / bar_w0;
                    }
                }
                IpwNormalization::HorvitzThompson => match estimand {
                    Estimand::Ate => {
                        for i in 0..n {
                            phi0[i] = (w1[i] - w0[i]) * y[i] - tau;
                        }
                    }
                    Estimand::Att => {
                        let p1 = (cohort.data.n_treated() as f64) / nf;
                        for i in 0..n {
                            phi0[i] = ((d[i] as f64) * (y[i] - tau) - w0[i] * y[i]) / p1;
                        }
                    }
                    Estimand::Atc => {
                        let p0 = (cohort.data.n_control() as f64) / nf;
                        for i in 0..n {
                            phi0[i] = (w1[i] * y[i] - ((1 - d[i]) as f64) * (y[i] + tau)) / p0;
                        }
                    }
                    Estimand::Ato => {
                        let h_vals: Vec<f64> = ps
                            .propensity_scores
                            .iter()
                            .map(|&e| e * (1.0 - e))
                            .collect();
                        let theta_h = neumaier_sum(&h_vals) / nf;
                        for i in 0..n {
                            phi0[i] = ((w1[i] - w0[i]) * y[i] - h_vals[i] * tau) / theta_h;
                        }
                    }
                },
            }

            // Compute u_fd = I(beta)^-1 (N * jac_fd) and compare phi_fd_i vs est.influence_function[i]!
            let n_jac: Vec<f64> = jac_fd.iter().map(|&v| nf * v).collect();
            let u_fd = cholesky_solve(&ps.fisher_info, &n_jac)?;
            let mut sq_fd = 0.0_f64;
            for i in 0..n {
                let s_proj =
                    ((d[i] as f64) - ps.propensity_scores[i]) * dot(design.row(i)?, &u_fd)?;
                let phi_fd_i = phi0[i] + s_proj;
                assert_close(
                    est.influence_function[i],
                    phi_fd_i,
                    1e-7,
                    &format!("IPW IF FD match ({estimand:?}, {norm:?}) i={i}"),
                );
                sq_fd += phi_fd_i * phi_fd_i;
            }
            let se_fd = (sq_fd / (nf * nf)).sqrt();
            assert_close(
                est.se_m_est,
                se_fd,
                1e-8,
                &format!("IPW se_m_est FD match ({estimand:?}, {norm:?})"),
            );
        }
    }
    Ok(())
}

#[test]
fn fd_verify_ipw_clip_trimming_jacobian() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        confounding_scale: 1.6,
        seed: 55_103,
        ..SyntheticDgpConfig::default()
    })?;
    let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let cfg = IpwConfig {
        estimand: Estimand::Ate,
        normalization: IpwNormalization::Hajek,
        trim_policy: TrimPolicy::Clip {
            min: 0.15,
            max: 0.85,
        },
        ..IpwConfig::default()
    };
    let est = estimate_ipw_from_propensity(&cohort.data, &ps, &cfg)?;
    assert!(est.weights.n_trimmed > 0, "expected active clipping");

    let n = cohort.data.n_obs();
    let nf = n as f64;
    let k = ps.coefficients.len();
    let design = cohort.data.design_matrix(true)?;
    let y = cohort.data.y();
    let d = cohort.data.d();
    let h = 1e-6_f64;

    let mut jac_fd = vec![0.0_f64; k];
    for j in 0..k {
        let mut bp = ps.coefficients.clone();
        let mut bm = ps.coefficients.clone();
        bp[j] += h;
        bm[j] -= h;
        let ep = estimate_ipw_from_propensity(
            &cohort.data,
            &perturb_propensity_model(&cohort.data, &ps, &bp)?,
            &cfg,
        )?;
        let em = estimate_ipw_from_propensity(
            &cohort.data,
            &perturb_propensity_model(&cohort.data, &ps, &bm)?,
            &cfg,
        )?;
        jac_fd[j] = (ep.inference_m_est.estimate - em.inference_m_est.estimate) / (2.0 * h);
    }

    let bar_w1 = neumaier_sum(&est.weights.w_treated) / nf;
    let bar_w0 = neumaier_sum(&est.weights.w_control) / nf;
    let n_jac: Vec<f64> = jac_fd.iter().map(|&v| nf * v).collect();
    let u_fd = cholesky_solve(&ps.fisher_info, &n_jac)?;
    let mut sq_fd = 0.0_f64;
    for i in 0..n {
        let phi0 = (est.weights.w_treated[i] * (y[i] - est.mu1)) / bar_w1
            - (est.weights.w_control[i] * (y[i] - est.mu0)) / bar_w0;
        let s_proj = ((d[i] as f64) - ps.propensity_scores[i]) * dot(design.row(i)?, &u_fd)?;
        let phi_fd = phi0 + s_proj;
        sq_fd += phi_fd * phi_fd;
    }
    let se_fd = (sq_fd / (nf * nf)).sqrt();
    assert_close(est.se_m_est, se_fd, 1e-8, "clipped IPW M-est SE vs FD");
    Ok(())
}

#[test]
fn fd_verify_aipw_m_estimation_jacobian_linear_and_logistic() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        seed: 55_104,
        ..SyntheticDgpConfig::default()
    })?;

    // Test with LinearOls AND LogisticMle outcome models (using misspecified quadratic X so M-est != EIF!)
    let n = cohort.data.n_obs();
    let nf = n as f64;
    let d = cohort.data.d();
    let y_cont = cohort.data.y();
    let y_bin: Vec<f64> = y_cont
        .iter()
        .map(|&v| if v > 2.0 { 1.0 } else { 0.0 })
        .collect();
    let bin_data = ObservationalData::new(y_bin, d.to_vec(), cohort.data.x().clone(), None, None)?;

    for (label, data_ref, spec) in [
        ("linear", &cohort.data, OutcomeModelSpec::LinearOls),
        ("logistic", &bin_data, OutcomeModelSpec::LogisticMle),
    ] {
        let ps = fit_propensity_logistic(data_ref, &LogisticConfig::default())?;
        let design = data_ref.design_matrix(true)?;
        let k = design.ncols();
        let y = data_ref.y();

        for &estimand in &[Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
            for &norm in &[false, true] {
                let cfg = AipwConfig {
                    estimand,
                    outcome_model: spec,
                    normalize_weights: norm,
                    ..AipwConfig::default()
                };
                let est = estimate_aipw_from_propensity(data_ref, &ps, &cfg)?;
                let se_m = est.se_m_est.ok_or("missing se_m_est")?;

                // Define scalar AIPW estimating functional tau(beta, gamma1, gamma0)
                let eval_tau = |beta: &[f64],
                                g1: Option<&[f64]>,
                                g0: Option<&[f64]>|
                 -> Result<f64, Box<dyn std::error::Error>> {
                    let mut e_vec = Vec::with_capacity(n);
                    let mut m1_vec = vec![0.0_f64; n];
                    let mut m0_vec = vec![0.0_f64; n];
                    for i in 0..n {
                        let row = design.row(i)?;
                        e_vec.push(sigmoid(dot(row, beta)?));
                        if let Some(g) = g1 {
                            let eta = dot(row, g)?;
                            m1_vec[i] = match spec {
                                OutcomeModelSpec::LinearOls => eta,
                                OutcomeModelSpec::LogisticMle => sigmoid(eta),
                            };
                        }
                        if let Some(g) = g0 {
                            let eta = dot(row, g)?;
                            m0_vec[i] = match spec {
                                OutcomeModelSpec::LinearOls => eta,
                                OutcomeModelSpec::LogisticMle => sigmoid(eta),
                            };
                        }
                    }
                    let (mu1, mu0) = match estimand {
                        Estimand::Ate => {
                            let mut s1 = 0.0_f64;
                            let mut s0 = 0.0_f64;
                            let mut sw1 = 0.0_f64;
                            let mut sw0 = 0.0_f64;
                            for i in 0..n {
                                let w1 = if d[i] == 1 { 1.0 / e_vec[i] } else { 0.0 };
                                let w0 = if d[i] == 0 {
                                    1.0 / (1.0 - e_vec[i])
                                } else {
                                    0.0
                                };
                                s1 += m1_vec[i];
                                s0 += m0_vec[i];
                                sw1 += w1;
                                sw0 += w0;
                            }
                            let den1 = if norm { sw1 } else { nf };
                            let den0 = if norm { sw0 } else { nf };
                            let mut r1 = 0.0_f64;
                            let mut r0 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 1 {
                                    r1 += (y[i] - m1_vec[i]) / (e_vec[i] * den1);
                                } else {
                                    r0 += (y[i] - m0_vec[i]) / ((1.0 - e_vec[i]) * den0);
                                }
                            }
                            (s1 / nf + r1, s0 / nf + r0)
                        }
                        Estimand::Att => {
                            let n1f = data_ref.n_treated() as f64;
                            let mut m0_t = 0.0_f64;
                            let mut y1_t = 0.0_f64;
                            let mut sw0 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 1 {
                                    m0_t += m0_vec[i];
                                    y1_t += y[i];
                                } else {
                                    sw0 += e_vec[i] / (1.0 - e_vec[i]);
                                }
                            }
                            let den0 = if norm { sw0 } else { n1f };
                            let mut r0 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 0 {
                                    r0 += (e_vec[i] / (1.0 - e_vec[i])) * (y[i] - m0_vec[i]) / den0;
                                }
                            }
                            (y1_t / n1f, m0_t / n1f + r0)
                        }
                        Estimand::Atc => {
                            let n0f = data_ref.n_control() as f64;
                            let mut m1_c = 0.0_f64;
                            let mut y0_c = 0.0_f64;
                            let mut sw1 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 0 {
                                    m1_c += m1_vec[i];
                                    y0_c += y[i];
                                } else {
                                    sw1 += (1.0 - e_vec[i]) / e_vec[i];
                                }
                            }
                            let den1 = if norm { sw1 } else { n0f };
                            let mut r1 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 1 {
                                    r1 += ((1.0 - e_vec[i]) / e_vec[i]) * (y[i] - m1_vec[i]) / den1;
                                }
                            }
                            (m1_c / n0f + r1, y0_c / n0f)
                        }
                        Estimand::Ato => {
                            let mut sum_h = 0.0_f64;
                            let mut s1 = 0.0_f64;
                            let mut s0 = 0.0_f64;
                            let mut sw1 = 0.0_f64;
                            let mut sw0 = 0.0_f64;
                            for i in 0..n {
                                let hi = e_vec[i] * (1.0 - e_vec[i]);
                                sum_h += hi;
                                s1 += hi * m1_vec[i];
                                s0 += hi * m0_vec[i];
                                if d[i] == 1 {
                                    sw1 += 1.0 - e_vec[i];
                                } else {
                                    sw0 += e_vec[i];
                                }
                            }
                            let den1 = if norm { sw1 } else { sum_h };
                            let den0 = if norm { sw0 } else { sum_h };
                            let mut r1 = 0.0_f64;
                            let mut r0 = 0.0_f64;
                            for i in 0..n {
                                if d[i] == 1 {
                                    r1 += (1.0 - e_vec[i]) * (y[i] - m1_vec[i]) / den1;
                                } else {
                                    r0 += e_vec[i] * (y[i] - m0_vec[i]) / den0;
                                }
                            }
                            (s1 / sum_h + r1, s0 / sum_h + r0)
                        }
                    };
                    Ok(mu1 - mu0)
                };

                let g1_ref = est.outcome_fit.gamma_treated.as_deref();
                let g0_ref = est.outcome_fit.gamma_control.as_deref();
                let tau0 = eval_tau(&ps.coefficients, g1_ref, g0_ref)?;
                assert_close(tau0, est.inference_eif.estimate, 1e-12, "tau0 sanity");

                let h = 1e-6_f64;
                let mut jb = vec![0.0_f64; k];
                let mut jg1 = vec![0.0_f64; k];
                let mut jg0 = vec![0.0_f64; k];
                for j in 0..k {
                    let mut bp = ps.coefficients.clone();
                    let mut bm = ps.coefficients.clone();
                    bp[j] += h;
                    bm[j] -= h;
                    jb[j] = (eval_tau(&bp, g1_ref, g0_ref)? - eval_tau(&bm, g1_ref, g0_ref)?)
                        / (2.0 * h);

                    if let Some(g1) = g1_ref {
                        let mut g1p = g1.to_vec();
                        let mut g1m = g1.to_vec();
                        g1p[j] += h;
                        g1m[j] -= h;
                        jg1[j] = (eval_tau(&ps.coefficients, Some(&g1p), g0_ref)?
                            - eval_tau(&ps.coefficients, Some(&g1m), g0_ref)?)
                            / (2.0 * h);
                    }
                    if let Some(g0) = g0_ref {
                        let mut g0p = g0.to_vec();
                        let mut g0m = g0.to_vec();
                        g0p[j] += h;
                        g0m[j] -= h;
                        jg0[j] = (eval_tau(&ps.coefficients, g1_ref, Some(&g0p))?
                            - eval_tau(&ps.coefficients, g1_ref, Some(&g0m))?)
                            / (2.0 * h);
                    }
                }

                let njb: Vec<f64> = jb.iter().map(|&v| nf * v).collect();
                let u_b = cholesky_solve(&ps.fisher_info, &njb)?;

                let u_1 = if g1_ref.is_some() {
                    let w_out1: Vec<f64> = (0..n)
                        .map(|i| {
                            if d[i] == 1 {
                                match spec {
                                    OutcomeModelSpec::LinearOls => 1.0,
                                    OutcomeModelSpec::LogisticMle => {
                                        let m = est.outcome_fit.m1_hat[i];
                                        m * (1.0 - m)
                                    }
                                }
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let info1 = weighted_gram(&design, &w_out1)?;
                    let nj1: Vec<f64> = jg1.iter().map(|&v| nf * v).collect();
                    Some(cholesky_solve(&info1, &nj1)?)
                } else {
                    None
                };

                let u_0 = if g0_ref.is_some() {
                    let w_out0: Vec<f64> = (0..n)
                        .map(|i| {
                            if d[i] == 0 {
                                match spec {
                                    OutcomeModelSpec::LinearOls => 1.0,
                                    OutcomeModelSpec::LogisticMle => {
                                        let m = est.outcome_fit.m0_hat[i];
                                        m * (1.0 - m)
                                    }
                                }
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let info0 = weighted_gram(&design, &w_out0)?;
                    let nj0: Vec<f64> = jg0.iter().map(|&v| nf * v).collect();
                    Some(cholesky_solve(&info0, &nj0)?)
                } else {
                    None
                };

                let mut sq_fd = 0.0_f64;
                for i in 0..n {
                    let row = design.row(i)?;
                    let mut phi =
                        est.eif[i] + ((d[i] as f64) - ps.propensity_scores[i]) * dot(row, &u_b)?;
                    if let Some(ref u1) = u_1 {
                        if d[i] == 1 {
                            phi += (y[i] - est.outcome_fit.m1_hat[i]) * dot(row, u1)?;
                        }
                    }
                    if let Some(ref u0) = u_0 {
                        if d[i] == 0 {
                            phi += (y[i] - est.outcome_fit.m0_hat[i]) * dot(row, u0)?;
                        }
                    }
                    sq_fd += phi * phi;
                }
                let se_fd = (sq_fd / (nf * nf)).sqrt();
                assert_close(
                    se_m,
                    se_fd,
                    1e-7,
                    &format!("AIPW se_m_est FD ({label}, {estimand:?}, norm={norm})"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn fd_verify_entropy_dual_objective_gradient_and_hessian() -> TestResult {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(55_105);
    let n_s = 40;
    let r = 3;
    let mut c_data = Vec::with_capacity(n_s * r);
    for _ in 0..n_s {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        c_data.extend_from_slice(&[x1, x2, x1 * x2]);
    }
    let c = Matrix::from_vec(n_s, r, c_data)?;
    let targets = [0.25, -0.15, 0.10];
    let q = vec![1.0 / (n_s as f64); n_s];
    let dual = solve_entropy_dual(&c, &targets, None, &EntropyBalanceConfig::default())?;

    // Verify dual gradient at solution is zero via central FD
    let h = 1e-6_f64;
    for j in 0..r {
        let mut lp = dual.dual_multipliers.clone();
        let mut lm = dual.dual_multipliers.clone();
        lp[j] += h;
        lm[j] -= h;
        let fp = eval_ebal_dual_objective(&c, &targets, &q, &lp)?;
        let fm = eval_ebal_dual_objective(&c, &targets, &q, &lm)?;
        let fd_g = (fp - fm) / (2.0 * h);
        assert_close(fd_g, 0.0, 1e-8, &format!("ebal dual optimum FD grad[{j}]"));
    }

    // Verify analytical dual gradient & Hessian at non-optimal lambda = 0.5 * lambda*
    let probe: Vec<f64> = dual.dual_multipliers.iter().map(|&v| 0.5 * v).collect();
    let (grad, hess) = eval_ebal_dual_grad_hess(&c, &targets, &q, &probe)?;
    for j in 0..r {
        let mut lp = probe.clone();
        let mut lm = probe.clone();
        lp[j] += h;
        lm[j] -= h;
        let fp = eval_ebal_dual_objective(&c, &targets, &q, &lp)?;
        let fm = eval_ebal_dual_objective(&c, &targets, &q, &lm)?;
        assert_close(grad[j], (fp - fm) / (2.0 * h), 1e-8, "ebal dual FD grad");

        let (gp, _) = eval_ebal_dual_grad_hess(&c, &targets, &q, &lp)?;
        let (gm, _) = eval_ebal_dual_grad_hess(&c, &targets, &q, &lm)?;
        for i in 0..r {
            assert_close(
                hess.get(i, j)?,
                (gp[i] - gm[i]) / (2.0 * h),
                1e-8,
                "ebal dual FD Hessian",
            );
        }
    }
    Ok(())
}

#[test]
fn fd_verify_ebal_zhao_percival_m_estimation_se() -> TestResult {
    // Verify Zhao & Percival (2017) M-estimation influence function & SE against finite
    // differences of the stacked dual moment & outcome estimating equations for ATT.
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 160,
        n_features: 3,
        seed: 55_106,
        ..SyntheticDgpConfig::default()
    })?;
    let ebal = estimate_entropy_balance(
        &cohort.data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            ..EntropyBalanceConfig::default()
        },
    )?;

    let n = cohort.data.n_obs();
    let nf = n as f64;
    let p = cohort.data.n_features();
    let d = cohort.data.d();
    let y = cohort.data.y();
    let x = cohort.data.x();
    let p1 = (cohort.data.n_treated() as f64) / nf;

    // Extract control rows & target means
    let ctrl_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 0).collect();
    let mut trt_means = vec![0.0_f64; p];
    for (i, &di) in d.iter().enumerate().take(n) {
        if di == 1 {
            let row = x.row(i)?;
            for (mj, &xij) in trt_means.iter_mut().zip(row.iter()) {
                *mj += xij / (cohort.data.n_treated() as f64);
            }
        }
    }
    let dual = ebal.control_dual.as_ref().ok_or("missing control_dual")?;
    let lam = &dual.dual_multipliers;
    let mut c_ctrl = Vec::with_capacity(ctrl_idx.len() * p);
    for &i in &ctrl_idx {
        c_ctrl.extend_from_slice(x.row(i)?);
    }
    let c_mat = Matrix::from_vec(ctrl_idx.len(), p, c_ctrl)?;
    let q_ctrl = vec![1.0 / (ctrl_idx.len() as f64); ctrl_idx.len()];
    let (_, h_dual) = eval_ebal_dual_grad_hess(&c_mat, &trt_means, &q_ctrl, lam)?;

    // Finite difference of mu0(lambda) wrt lambda
    let eval_mu0 = |l_vec: &[f64]| -> Result<f64, Box<dyn std::error::Error>> {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for &i in &ctrl_idx {
            let row = x.row(i)?;
            let mut lin = 0.0_f64;
            for ((&xij, &mj), &lj) in row.iter().zip(trt_means.iter()).zip(l_vec.iter()) {
                lin += (xij - mj) * lj;
            }
            let wt = (-lin).exp();
            num += wt * y[i];
            den += wt;
        }
        Ok(num / den)
    };
    let h = 1e-6_f64;
    let mut dmu0_dlam = vec![0.0_f64; p];
    for j in 0..p {
        let mut lp = lam.clone();
        let mut lm = lam.clone();
        lp[j] += h;
        lm[j] -= h;
        dmu0_dlam[j] = (eval_mu0(&lp)? - eval_mu0(&lm)?) / (2.0 * h);
    }
    // Note: in M-estimation, mu0(lambda) is subtracted from mu1 => gradient of tau wrt lambda is -dmu0_dlam,
    // and dual moment residual for control unit is w_c_i * (X_i - m_1), for treated unit is (1/N1)*(X_i - m_1),
    // wait: dual Hessian of normalized weights satisfies H_dual * delta_lam = sum w_c_i (X_i - m_1) + ...
    // Solve H_dual * u = -dmu0_dlam -> gives linear projection onto dual score!
    let neg_dmu0: Vec<f64> = dmu0_dlam.iter().map(|&v| -v).collect();
    let u = cholesky_solve(&h_dual, &neg_dmu0)?;
    let mut sq = 0.0_f64;
    for i in 0..n {
        let row = x.row(i)?;
        let mut x_diff_u = 0.0_f64;
        for j in 0..p {
            x_diff_u += (row[j] - trt_means[j]) * u[j];
        }
        // Notice: ZP(2017) stacked score for unit i:
        // d_i=1: (y_i - mu1)/p1 + (1/p1) * (-u^T (X_i - m_1))
        // d_i=0: -n*w_i*(y_i - mu0) + n*w_i * (u^T (X_i - m_1))
        let phi_i = if d[i] == 1 {
            (y[i] - ebal.mu1 - x_diff_u) / p1
        } else {
            let nw = nf * ebal.w_control[i];
            -nw * (y[i] - ebal.mu0 - x_diff_u)
        };
        assert_close(
            ebal.influence_function[i],
            phi_i,
            1e-6,
            &format!("ebal ZP(2017) IF FD i={i}"),
        );
        sq += phi_i * phi_i;
    }
    let se_fd = (sq / (nf * nf)).sqrt();
    assert_close(ebal.se_m_est, se_fd, 1e-7, "ebal se_m_est vs FD");
    Ok(())
}

#[test]
fn fd_verify_bfgs_minimizer_gradient_optimality() -> TestResult {
    // Smooth strongly convex logistic-ridge / log-sum-exp objective in R^5
    let obj_and_grad = |x: &[f64]| -> ipw_core::Result<(f64, Vec<f64>)> {
        let targets = [1.2, -0.8, 0.5, 2.1, -1.4];
        let mut f = 0.0_f64;
        let mut g = vec![0.0_f64; 5];
        for j in 0..5 {
            let d = x[j] - targets[j];
            let weight = 1.0 + 0.5 * (j as f64);
            f += 0.5 * weight * d * d + 0.25 * (d.cosh() - 1.0);
            g[j] = weight * d + 0.25 * d.sinh();
        }
        Ok((f, g))
    };
    let res = bfgs_minimize(&[0.0; 5], obj_and_grad, 1e-12, 200)?;
    let h = 1e-6_f64;
    for j in 0..5 {
        let mut xp = res.x.clone();
        let mut xm = res.x.clone();
        xp[j] += h;
        xm[j] -= h;
        let fp = obj_and_grad(&xp)?.0;
        let fm = obj_and_grad(&xm)?.0;
        assert_close((fp - fm) / (2.0 * h), 0.0, 1e-10, "BFGS FD optimality");
    }
    Ok(())
}

// ===========================================================================
// 3. MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE
// ===========================================================================

#[test]
fn mc_unbiasedness_and_coverage_aipw_ate_att_ato() -> TestResult {
    // Constant treatment effect tau = 2.0 => true PATE = PATT = PATO = 2.0 exactly!
    let reps = 100usize;
    let tau_true = 2.0_f64;
    let mut est_ate = Vec::with_capacity(reps);
    let mut est_att = Vec::with_capacity(reps);
    let mut est_ato = Vec::with_capacity(reps);
    let mut cov_ate = 0usize;
    let mut cov_att = 0usize;
    let mut cov_ato = 0usize;

    for r in 0..reps {
        let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
            n_obs: 400,
            n_features: 4,
            base_treatment_effect: tau_true,
            heterogeneity_scale: 0.0,
            noise_sd: 1.0,
            confounding_scale: 0.65,
            seed: 90_000 + (r as u64),
        })?;
        let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
        let a_ate = estimate_aipw_from_propensity(&cohort.data, &ps, &AipwConfig::default())?;
        let a_att = estimate_aipw_from_propensity(
            &cohort.data,
            &ps,
            &AipwConfig {
                estimand: Estimand::Att,
                ..AipwConfig::default()
            },
        )?;
        let a_ato = estimate_aipw_from_propensity(
            &cohort.data,
            &ps,
            &AipwConfig {
                estimand: Estimand::Ato,
                ..AipwConfig::default()
            },
        )?;
        est_ate.push(a_ate.inference_eif.estimate);
        est_att.push(a_att.inference_eif.estimate);
        est_ato.push(a_ato.inference_eif.estimate);
        if a_ate.inference_eif.ci_lower <= tau_true && tau_true <= a_ate.inference_eif.ci_upper {
            cov_ate += 1;
        }
        if a_att.inference_eif.ci_lower <= tau_true && tau_true <= a_att.inference_eif.ci_upper {
            cov_att += 1;
        }
        if a_ato.inference_eif.ci_lower <= tau_true && tau_true <= a_ato.inference_eif.ci_upper {
            cov_ato += 1;
        }
    }

    for (name, ests, cov) in [
        ("AIPW ATE", &est_ate, cov_ate),
        ("AIPW ATT", &est_att, cov_att),
        ("AIPW ATO", &est_ato, cov_ato),
    ] {
        let (mean, _) = welford_mean_var(ests)?;
        let rate = (cov as f64) / (reps as f64);
        assert!(
            (mean - tau_true).abs() < 0.05,
            "{name} MC bias too large: mean={mean}"
        );
        assert!(
            (0.88..=0.99).contains(&rate),
            "{name} 95% CI coverage={rate:.3} out of [0.88, 0.99]"
        );
    }
    Ok(())
}

#[test]
fn mc_unbiasedness_and_coverage_ipw_hajek_and_overlap() -> TestResult {
    let reps = 100usize;
    let tau_true = 1.75_f64;
    let mut est_ate = Vec::with_capacity(reps);
    let mut est_ato = Vec::with_capacity(reps);
    let mut cov_ate = 0usize;
    let mut cov_ato = 0usize;

    for r in 0..reps {
        let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
            n_obs: 400,
            n_features: 4,
            base_treatment_effect: tau_true,
            heterogeneity_scale: 0.0,
            noise_sd: 1.0,
            confounding_scale: 0.65,
            seed: 91_000 + (r as u64),
        })?;
        let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
        let i_ate = estimate_ipw_from_propensity(&cohort.data, &ps, &IpwConfig::default())?;
        let i_ato = estimate_ipw_from_propensity(
            &cohort.data,
            &ps,
            &IpwConfig {
                estimand: Estimand::Ato,
                ..IpwConfig::default()
            },
        )?;
        est_ate.push(i_ate.inference_m_est.estimate);
        est_ato.push(i_ato.inference_m_est.estimate);
        if i_ate.inference_m_est.ci_lower <= tau_true && tau_true <= i_ate.inference_m_est.ci_upper
        {
            cov_ate += 1;
        }
        if i_ato.inference_m_est.ci_lower <= tau_true && tau_true <= i_ato.inference_m_est.ci_upper
        {
            cov_ato += 1;
        }
    }

    for (name, ests, cov) in [
        ("IPW ATE", &est_ate, cov_ate),
        ("IPW ATO", &est_ato, cov_ato),
    ] {
        let (mean, _) = welford_mean_var(ests)?;
        let rate = (cov as f64) / (reps as f64);
        assert!(
            (mean - tau_true).abs() < 0.06,
            "{name} MC bias: mean={mean}"
        );
        assert!(
            (0.88..=0.99).contains(&rate),
            "{name} 95% CI coverage={rate:.3} out of [0.88, 0.99]"
        );
    }
    Ok(())
}

#[test]
fn mc_unbiasedness_and_coverage_ebal_and_cross_fit_aipw() -> TestResult {
    let reps = 80usize;
    let tau_true = 2.25_f64;
    let mut est_eb = Vec::with_capacity(reps);
    let mut est_cf = Vec::with_capacity(reps);
    let mut cov_eb = 0usize;
    let mut cov_cf = 0usize;

    for r in 0..reps {
        let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
            n_obs: 350,
            n_features: 4,
            base_treatment_effect: tau_true,
            heterogeneity_scale: 0.0,
            noise_sd: 1.0,
            confounding_scale: 0.65,
            seed: 92_000 + (r as u64),
        })?;
        let eb = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
        let cf = estimate_aipw(
            &cohort.data,
            &AipwConfig {
                estimand: Estimand::Ate,
                cross_fit_folds: Some(4),
                cross_fit_seed: 700 + (r as u64),
                ..AipwConfig::default()
            },
        )?;
        est_eb.push(eb.inference_m_est.estimate);
        est_cf.push(cf.inference_eif.estimate);
        if eb.inference_m_est.ci_lower <= tau_true && tau_true <= eb.inference_m_est.ci_upper {
            cov_eb += 1;
        }
        if cf.inference_eif.ci_lower <= tau_true && tau_true <= cf.inference_eif.ci_upper {
            cov_cf += 1;
        }
    }

    for (name, ests, cov) in [
        ("EBal ATT", &est_eb, cov_eb),
        ("Cross-fit AIPW", &est_cf, cov_cf),
    ] {
        let (mean, _) = welford_mean_var(ests)?;
        let rate = (cov as f64) / (reps as f64);
        assert!(
            (mean - tau_true).abs() < 0.07,
            "{name} MC bias: mean={mean}"
        );
        assert!(
            (0.87..=0.99).contains(&rate),
            "{name} 95% CI coverage={rate:.3} out of [0.87, 0.99]"
        );
    }
    Ok(())
}

#[test]
fn mc_unbiasedness_and_coverage_abadie_imbens_matching() -> TestResult {
    let reps = 80usize;
    let tau_true = 1.5_f64;
    let mut est_m = Vec::with_capacity(reps);
    let mut cov_m = 0usize;

    for r in 0..reps {
        let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
            n_obs: 300,
            n_features: 2,
            base_treatment_effect: tau_true,
            heterogeneity_scale: 0.0,
            noise_sd: 1.0,
            confounding_scale: 0.65,
            seed: 93_000 + (r as u64),
        })?;
        let m = estimate_matching(
            &cohort.data,
            &MatchingConfig {
                estimand: Estimand::Att,
                metric: DistanceMetric::Mahalanobis,
                n_matches: 2,
                variance_matches: 2,
                bias_adjust: BiasAdjustWeighting::UnweightedArm,
                ..MatchingConfig::default()
            },
        )?;
        est_m.push(m.inference_population.estimate);
        if m.inference_population.ci_lower <= tau_true
            && tau_true <= m.inference_population.ci_upper
        {
            cov_m += 1;
        }
    }

    let (mean, _) = welford_mean_var(&est_m)?;
    let rate = (cov_m as f64) / (reps as f64);
    assert!(
        (mean - tau_true).abs() < 0.08,
        "Matching MC bias: mean={mean}"
    );
    assert!(
        (0.87..=0.99).contains(&rate),
        "Matching 95% CI coverage={rate:.3} out of [0.87, 0.99]"
    );
    Ok(())
}

// ===========================================================================
// 4. NUMERICAL INVARIANCE & PARALLEL DETERMINISM TESTS
// ===========================================================================

#[test]
fn invariance_row_permutation_all_estimators() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 5,
        seed: 44_001,
        ..SyntheticDgpConfig::default()
    })?;
    let n = cohort.data.n_obs();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    rng.shuffle(&mut perm);
    let pdata = permute_data(&cohort.data, &perm)?;

    let ps1 = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let ps2 = fit_propensity_logistic(&pdata, &LogisticConfig::default())?;
    for j in 0..ps1.coefficients.len() {
        assert_close(
            ps1.coefficients[j],
            ps2.coefficients[j],
            1e-11,
            "perm PS coef",
        );
    }
    assert_close(
        ps1.log_likelihood,
        ps2.log_likelihood,
        1e-10,
        "perm PS logL",
    );

    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Ato] {
        let ipw1 = estimate_ipw(
            &cohort.data,
            &IpwConfig {
                estimand,
                ..IpwConfig::default()
            },
        )?;
        let ipw2 = estimate_ipw(
            &pdata,
            &IpwConfig {
                estimand,
                ..IpwConfig::default()
            },
        )?;
        assert_close(
            ipw1.inference_m_est.estimate,
            ipw2.inference_m_est.estimate,
            1e-11,
            "perm IPW est",
        );
        assert_close(ipw1.se_m_est, ipw2.se_m_est, 1e-11, "perm IPW SE");

        let aipw1 = estimate_aipw(
            &cohort.data,
            &AipwConfig {
                estimand,
                ..AipwConfig::default()
            },
        )?;
        let aipw2 = estimate_aipw(
            &pdata,
            &AipwConfig {
                estimand,
                ..AipwConfig::default()
            },
        )?;
        assert_close(
            aipw1.inference_eif.estimate,
            aipw2.inference_eif.estimate,
            1e-11,
            "perm AIPW est",
        );
        assert_close(aipw1.se_eif, aipw2.se_eif, 1e-11, "perm AIPW SE");
    }

    let eb1 = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
    let eb2 = estimate_entropy_balance(&pdata, &EntropyBalanceConfig::default())?;
    assert_close(
        eb1.inference_m_est.estimate,
        eb2.inference_m_est.estimate,
        1e-11,
        "perm EBal est",
    );
    assert_close(eb1.se_m_est, eb2.se_m_est, 1e-11, "perm EBal SE");

    let m1 = estimate_matching(&cohort.data, &MatchingConfig::default())?;
    let m2 = estimate_matching(&pdata, &MatchingConfig::default())?;
    assert_close(
        m1.inference_population.estimate,
        m2.inference_population.estimate,
        1e-11,
        "perm Matching est",
    );
    assert_close(
        m1.se_ai_population,
        m2.se_ai_population,
        1e-11,
        "perm Matching SE",
    );

    let clusters: Vec<usize> = (0..n).map(|i| i / 10).collect();
    let pclusters: Vec<usize> = perm.iter().map(|&idx| clusters[idx]).collect();
    let d1 = cohort.data.design_matrix(true)?;
    let d2 = pdata.design_matrix(true)?;
    let (_, se_cl1) = cluster_covariance_logistic(&ps1, &d1, cohort.data.d(), &clusters)?;
    let (_, se_cl2) = cluster_covariance_logistic(&ps2, &d2, pdata.d(), &pclusters)?;
    for j in 0..se_cl1.len() {
        assert_close(se_cl1[j], se_cl2[j], 1e-11, "perm cluster logistic SE");
    }
    Ok(())
}

#[test]
fn invariance_covariate_affine_scaling() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        seed: 44_002,
        ..SyntheticDgpConfig::default()
    })?;
    let n = cohort.data.n_obs();
    let p = cohort.data.n_features();
    let scales = [100.0, 0.01, -3.5, 25.0];
    let shifts = [-40.0, 12.5, 7.0, -2.0];

    let mut x_scaled = Vec::with_capacity(n * p);
    for i in 0..n {
        let row = cohort.data.x().row(i)?;
        for j in 0..p {
            x_scaled.push(scales[j] * row[j] + shifts[j]);
        }
    }
    let sdata = ObservationalData::new(
        cohort.data.y().to_vec(),
        cohort.data.d().to_vec(),
        Matrix::from_vec(n, p, x_scaled)?,
        None,
        None,
    )?;

    let ps1 = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let ps2 = fit_propensity_logistic(&sdata, &LogisticConfig::default())?;
    assert_close(
        ps1.log_likelihood,
        ps2.log_likelihood,
        1e-10,
        "affine PS logL",
    );
    for i in 0..n {
        assert_close(
            ps1.propensity_scores[i],
            ps2.propensity_scores[i],
            1e-11,
            "affine PS prob",
        );
    }

    let ipw1 = estimate_ipw(&cohort.data, &IpwConfig::default())?;
    let ipw2 = estimate_ipw(&sdata, &IpwConfig::default())?;
    assert_close(
        ipw1.inference_m_est.estimate,
        ipw2.inference_m_est.estimate,
        1e-10,
        "affine IPW est",
    );
    assert_close(ipw1.se_m_est, ipw2.se_m_est, 1e-10, "affine IPW SE");

    let aipw1 = estimate_aipw(&cohort.data, &AipwConfig::default())?;
    let aipw2 = estimate_aipw(&sdata, &AipwConfig::default())?;
    assert_close(
        aipw1.inference_eif.estimate,
        aipw2.inference_eif.estimate,
        1e-10,
        "affine AIPW est",
    );
    assert_close(aipw1.se_eif, aipw2.se_eif, 1e-10, "affine AIPW SE");

    let eb1 = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
    let eb2 = estimate_entropy_balance(&sdata, &EntropyBalanceConfig::default())?;
    assert_close(
        eb1.inference_m_est.estimate,
        eb2.inference_m_est.estimate,
        1e-10,
        "affine EBal est",
    );
    assert_close(eb1.se_m_est, eb2.se_m_est, 1e-10, "affine EBal SE");

    let m1 = estimate_matching(&cohort.data, &MatchingConfig::default())?;
    let m2 = estimate_matching(&sdata, &MatchingConfig::default())?;
    assert_close(
        m1.inference_population.estimate,
        m2.inference_population.estimate,
        1e-10,
        "affine Mahal Matching est",
    );
    assert_close(
        m1.se_ai_population,
        m2.se_ai_population,
        1e-10,
        "affine Mahal SE",
    );
    Ok(())
}

#[test]
fn invariance_outcome_shift_and_scale_equivariance() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        seed: 44_003,
        ..SyntheticDgpConfig::default()
    })?;
    let c = 3.5_f64;
    let shift = 125.0_f64;
    let y_trans: Vec<f64> = cohort.data.y().iter().map(|&y| c * y + shift).collect();
    let tdata = ObservationalData::new(
        y_trans,
        cohort.data.d().to_vec(),
        cohort.data.x().clone(),
        None,
        None,
    )?;

    // Hajek IPW, AIPW, Entropy Balancing, Matching are all strictly shift-invariant and scale-equivariant!
    let ipw1 = estimate_ipw(&cohort.data, &IpwConfig::default())?;
    let ipw2 = estimate_ipw(&tdata, &IpwConfig::default())?;
    assert_close(
        ipw2.inference_m_est.estimate,
        c * ipw1.inference_m_est.estimate,
        1e-10,
        "Y affine IPW",
    );
    assert_close(ipw2.se_m_est, c * ipw1.se_m_est, 1e-10, "Y affine IPW SE");

    let aipw1 = estimate_aipw(&cohort.data, &AipwConfig::default())?;
    let aipw2 = estimate_aipw(&tdata, &AipwConfig::default())?;
    assert_close(
        aipw2.inference_eif.estimate,
        c * aipw1.inference_eif.estimate,
        1e-10,
        "Y affine AIPW",
    );
    assert_close(aipw2.se_eif, c * aipw1.se_eif, 1e-10, "Y affine AIPW SE");

    let eb1 = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
    let eb2 = estimate_entropy_balance(&tdata, &EntropyBalanceConfig::default())?;
    assert_close(
        eb2.inference_m_est.estimate,
        c * eb1.inference_m_est.estimate,
        1e-10,
        "Y affine EBal",
    );
    assert_close(eb2.se_m_est, c * eb1.se_m_est, 1e-10, "Y affine EBal SE");

    let m1 = estimate_matching(&cohort.data, &MatchingConfig::default())?;
    let m2 = estimate_matching(&tdata, &MatchingConfig::default())?;
    assert_close(
        m2.inference_population.estimate,
        c * m1.inference_population.estimate,
        1e-10,
        "Y affine Matching",
    );
    assert_close(
        m2.se_ai_population,
        c * m1.se_ai_population,
        1e-10,
        "Y affine Matching SE",
    );
    Ok(())
}

#[test]
fn invariance_multithread_vs_single_thread_determinism() -> TestResult {
    let _guard = THREAD_POOL_LOCK.lock().map_err(|e| e.to_string())?;
    // N=6000 exceeds all parallel thresholds (2048 / 4096) in linalg, propensity, ipw, aipw, ebal, balance, matching.
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 6_000,
        n_features: 6,
        seed: 44_004,
        ..SyntheticDgpConfig::default()
    })?;

    set_num_threads(1);
    assert_eq!(num_threads(), 1);
    let ps_1 = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let ipw_1 = estimate_ipw_from_propensity(&cohort.data, &ps_1, &IpwConfig::default())?;
    let aipw_1 = estimate_aipw_from_propensity(&cohort.data, &ps_1, &AipwConfig::default())?;
    let eb_1 = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
    let bal_1 = compute_balance(
        &cohort.data,
        &eb_1.w_treated,
        &eb_1.w_control,
        &BalanceConfig::default(),
    )?;
    let match_1 = estimate_matching(
        &cohort.data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            ..MatchingConfig::default()
        },
    )?;

    set_num_threads(4);
    assert_eq!(num_threads(), 4);
    let ps_4 = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let ipw_4 = estimate_ipw_from_propensity(&cohort.data, &ps_4, &IpwConfig::default())?;
    let aipw_4 = estimate_aipw_from_propensity(&cohort.data, &ps_4, &AipwConfig::default())?;
    let eb_4 = estimate_entropy_balance(&cohort.data, &EntropyBalanceConfig::default())?;
    let bal_4 = compute_balance(
        &cohort.data,
        &eb_4.w_treated,
        &eb_4.w_control,
        &BalanceConfig::default(),
    )?;
    let match_4 = estimate_matching(
        &cohort.data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            ..MatchingConfig::default()
        },
    )?;

    set_num_threads(0);

    assert_close(
        ps_1.log_likelihood,
        ps_4.log_likelihood,
        1e-12,
        "1t vs 4t PS logL",
    );
    assert_close(
        ipw_1.inference_m_est.estimate,
        ipw_4.inference_m_est.estimate,
        1e-12,
        "1t vs 4t IPW",
    );
    assert_close(ipw_1.se_m_est, ipw_4.se_m_est, 1e-12, "1t vs 4t IPW SE");
    assert_close(
        aipw_1.inference_eif.estimate,
        aipw_4.inference_eif.estimate,
        1e-12,
        "1t vs 4t AIPW",
    );
    assert_close(aipw_1.se_eif, aipw_4.se_eif, 1e-12, "1t vs 4t AIPW SE");
    assert_close(
        eb_1.inference_m_est.estimate,
        eb_4.inference_m_est.estimate,
        1e-12,
        "1t vs 4t EBal",
    );
    assert_close(eb_1.se_m_est, eb_4.se_m_est, 1e-12, "1t vs 4t EBal SE");
    assert_close(
        bal_1.max_abs_smd_post,
        bal_4.max_abs_smd_post,
        1e-12,
        "1t vs 4t Bal",
    );
    assert_close(
        match_1.inference_population.estimate,
        match_4.inference_population.estimate,
        1e-12,
        "1t vs 4t Matching",
    );
    assert_close(
        match_1.se_ai_population,
        match_4.se_ai_population,
        1e-12,
        "1t vs 4t Matching SE",
    );
    Ok(())
}

#[test]
fn invariance_base_weight_positive_scaling() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 200,
        n_features: 4,
        seed: 44_005,
        ..SyntheticDgpConfig::default()
    })?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(321);
    let bw1: Vec<f64> = (0..200).map(|_| 0.5 + 2.0 * rng.next_f64()).collect();
    let bw2: Vec<f64> = bw1.iter().map(|&w| w * 7.25).collect();

    let d1 = ObservationalData::new(
        cohort.data.y().to_vec(),
        cohort.data.d().to_vec(),
        cohort.data.x().clone(),
        None,
        Some(bw1),
    )?;
    let d2 = ObservationalData::new(
        cohort.data.y().to_vec(),
        cohort.data.d().to_vec(),
        cohort.data.x().clone(),
        None,
        Some(bw2),
    )?;
    for estimand in [Estimand::Att, Estimand::Ate, Estimand::Atc] {
        let e1 = estimate_entropy_balance(
            &d1,
            &EntropyBalanceConfig {
                estimand,
                ..EntropyBalanceConfig::default()
            },
        )?;
        let e2 = estimate_entropy_balance(
            &d2,
            &EntropyBalanceConfig {
                estimand,
                ..EntropyBalanceConfig::default()
            },
        )?;
        assert_close(
            e1.inference_m_est.estimate,
            e2.inference_m_est.estimate,
            1e-12,
            "bw scale est",
        );
        assert_close(e1.se_m_est, e2.se_m_est, 1e-12, "bw scale SE");
    }
    Ok(())
}

#[test]
fn invariance_treatment_label_flip_att_atc_symmetry() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 250,
        n_features: 4,
        seed: 44_006,
        ..SyntheticDgpConfig::default()
    })?;
    let d_flip: Vec<u8> = cohort.data.d().iter().map(|&di| 1 - di).collect();
    let flipped = ObservationalData::new(
        cohort.data.y().to_vec(),
        d_flip,
        cohort.data.x().clone(),
        None,
        None,
    )?;

    // Flipping D -> 1-D negates ATE/ATO and maps ATT <-> -ATC!
    let ipw_att = estimate_ipw(
        &cohort.data,
        &IpwConfig {
            estimand: Estimand::Att,
            ..IpwConfig::default()
        },
    )?;
    let ipw_atc_flip = estimate_ipw(
        &flipped,
        &IpwConfig {
            estimand: Estimand::Atc,
            ..IpwConfig::default()
        },
    )?;
    assert_close(
        ipw_att.inference_m_est.estimate,
        -ipw_atc_flip.inference_m_est.estimate,
        1e-11,
        "IPW ATT <-> -ATC flip",
    );
    assert_close(
        ipw_att.se_m_est,
        ipw_atc_flip.se_m_est,
        1e-11,
        "IPW ATT/ATC SE",
    );

    let aipw_att = estimate_aipw(
        &cohort.data,
        &AipwConfig {
            estimand: Estimand::Att,
            ..AipwConfig::default()
        },
    )?;
    let aipw_atc_flip = estimate_aipw(
        &flipped,
        &AipwConfig {
            estimand: Estimand::Atc,
            ..AipwConfig::default()
        },
    )?;
    assert_close(
        aipw_att.inference_eif.estimate,
        -aipw_atc_flip.inference_eif.estimate,
        1e-11,
        "AIPW ATT <-> -ATC flip",
    );
    assert_close(
        aipw_att.se_eif,
        aipw_atc_flip.se_eif,
        1e-11,
        "AIPW ATT/ATC SE",
    );

    let eb_att = estimate_entropy_balance(
        &cohort.data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            ..EntropyBalanceConfig::default()
        },
    )?;
    let eb_atc_flip = estimate_entropy_balance(
        &flipped,
        &EntropyBalanceConfig {
            estimand: Estimand::Atc,
            ..EntropyBalanceConfig::default()
        },
    )?;
    assert_close(
        eb_att.inference_m_est.estimate,
        -eb_atc_flip.inference_m_est.estimate,
        1e-11,
        "EBal ATT <-> -ATC flip",
    );
    assert_close(
        eb_att.se_m_est,
        eb_atc_flip.se_m_est,
        1e-11,
        "EBal ATT/ATC SE",
    );
    Ok(())
}

// ===========================================================================
// 5. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS!)
// ===========================================================================

#[test]
fn edge_nan_and_inf_rejection_everywhere() -> TestResult {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // ObservationalData y, x, base_weights
        let x_ok = Matrix::from_vec(4, 1, vec![0.0, 1.0, 2.0, 3.0])?;
        assert!(matches!(
            ObservationalData::new(
                vec![bad, 1.0, 2.0, 3.0],
                vec![1, 1, 0, 0],
                x_ok.clone(),
                None,
                None
            ),
            Err(IpwError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            ObservationalData::new(
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1, 1, 0, 0],
                Matrix::from_vec(4, 1, vec![0.0, bad, 2.0, 3.0])?,
                None,
                None
            ),
            Err(IpwError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            ObservationalData::new(
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1, 1, 0, 0],
                x_ok,
                None,
                Some(vec![1.0, 1.0, bad, 1.0])
            ),
            Err(IpwError::NonFiniteValue { .. })
        ));

        // Stats & InferenceSummary
        assert!(InferenceSummary::from_estimate_se(bad, 0.5, 0.05).is_err());
        assert!(InferenceSummary::from_estimate_se(1.0, bad, 0.05).is_err());
        assert!(logit(bad).is_err());
        assert!(normal_quantile(bad).is_err());
        if bad.is_nan() {
            assert!(log_sum_exp(&[1.0, bad]).is_err());
        }

        // Estimators / helpers
        assert!(compute_ipw_weights(
            &[1, 1, 0, 0],
            &[0.5, bad, 0.5, 0.5],
            Estimand::Ate,
            TrimPolicy::None
        )
        .is_err());
        assert!(crump_optimal_threshold(&[0.5, bad, 0.5]).is_err());
        assert!(cluster_se_from_influence(&[0.1, bad, -0.1, 0.0], &[0, 0, 1, 1], true).is_err());
        assert!(solve_entropy_dual(
            &Matrix::from_vec(3, 1, vec![0.0, bad, 2.0])?,
            &[1.0],
            None,
            &EntropyBalanceConfig::default()
        )
        .is_err());
        assert!(solve_entropy_dual(
            &Matrix::from_vec(3, 1, vec![0.0, 1.0, 2.0])?,
            &[bad],
            None,
            &EntropyBalanceConfig::default()
        )
        .is_err());
    }
    Ok(())
}

#[test]
fn edge_dimension_mismatch_and_empty_inputs() -> TestResult {
    assert!(matches!(
        ObservationalData::new(vec![], vec![], Matrix::from_vec(0, 1, vec![])?, None, None),
        Err(IpwError::EmptyInput { .. })
    ));
    assert!(matches!(
        ObservationalData::new(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1, 1, 0],
            Matrix::from_vec(4, 1, vec![0.0, 1.0, 2.0, 3.0])?,
            None,
            None
        ),
        Err(IpwError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        ObservationalData::new(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1, 1, 0, 0],
            Matrix::from_vec(3, 1, vec![0.0, 1.0, 2.0])?,
            None,
            None
        ),
        Err(IpwError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        ObservationalData::new(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1, 1, 0, 0],
            Matrix::from_vec(4, 1, vec![0.0, 1.0, 2.0, 3.0])?,
            Some(vec!["a".to_string(), "b".to_string()]),
            None
        ),
        Err(IpwError::DimensionMismatch { .. })
    ));

    let valid = ObservationalData::new(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1, 1, 0, 0],
        Matrix::from_vec(4, 1, vec![0.0, 2.0, 1.0, 3.0])?,
        None,
        None,
    )?;
    assert!(valid.subset(&[0, 1, 2, 99]).is_err());
    assert!(valid.subset(&[]).is_err());
    assert!(compute_balance(
        &valid,
        &[1.0, 1.0],
        &[0.0, 0.0, 1.0, 1.0],
        &BalanceConfig::default()
    )
    .is_err());
    assert!(predict_logistic(
        &fit_propensity_logistic(&valid, &LogisticConfig::default())?,
        &Matrix::from_vec(2, 5, vec![0.0; 10])?
    )
    .is_err());
    Ok(())
}

#[test]
fn edge_invalid_treatment_and_tiny_n() -> TestResult {
    let x4 = Matrix::from_vec(4, 1, vec![0.0, 2.0, 1.0, 3.0])?;
    // All treated, single control, non-binary treatment
    assert!(matches!(
        ObservationalData::new(vec![1.0; 4], vec![1, 1, 1, 1], x4.clone(), None, None),
        Err(IpwError::InvalidTreatment { .. })
    ));
    assert!(matches!(
        ObservationalData::new(vec![1.0; 4], vec![1, 1, 1, 0], x4.clone(), None, None),
        Err(IpwError::InvalidTreatment { .. })
    ));
    assert!(matches!(
        ObservationalData::new(vec![1.0; 4], vec![1, 2, 0, 0], x4.clone(), None, None),
        Err(IpwError::InvalidTreatment { .. })
    ));

    // Minimal valid N=4 (N1=2, N0=2, p=1) with interior overlap runs cleanly without panicking!
    let x4_overlap = Matrix::from_vec(4, 1, vec![0.5, 2.5, 0.0, 3.0])?;
    let tiny = ObservationalData::new(
        vec![5.0, 7.0, 2.0, 4.0],
        vec![1, 1, 0, 0],
        x4_overlap,
        None,
        None,
    )?;
    let ps = fit_propensity_logistic(&tiny, &LogisticConfig::default())?;
    let ipw = estimate_ipw_from_propensity(&tiny, &ps, &IpwConfig::default())?;
    let aipw = estimate_aipw_from_propensity(&tiny, &ps, &AipwConfig::default())?;
    let eb = estimate_entropy_balance(&tiny, &EntropyBalanceConfig::default())?;
    // Default variance_matches=2 requires at least 3 units per arm -> clean Err on N1=2.
    assert!(matches!(
        estimate_matching(&tiny, &MatchingConfig::default()),
        Err(IpwError::InsufficientMatches { .. })
    ));
    let m = estimate_matching(
        &tiny,
        &MatchingConfig {
            variance_matches: 1,
            ..MatchingConfig::default()
        },
    )?;
    assert!(ipw.inference_m_est.estimate.is_finite());
    assert!(aipw.inference_eif.estimate.is_finite());
    assert!(eb.inference_m_est.estimate.is_finite());
    assert!(m.inference_population.estimate.is_finite());
    Ok(())
}

#[test]
fn edge_collinear_and_rank_deficient_covariates() -> TestResult {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(808);
    let n = 60;
    let mut x_col = Vec::with_capacity(n * 4);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = if i % 2 == 0 { 1.0 } else { 0.0 };
        let x3 = 2.0 * x1 - 3.0 * x2; // exact linear combination
        let x4 = x2 * x2; // duplicate of binary x2
        x_col.extend_from_slice(&[x1, x2, x3, x4]);
        let di = if rng.next_f64() < sigmoid(0.4 * x1 + 0.3 * x2) {
            1
        } else {
            0
        };
        d.push(di);
        y.push(1.0 + x1 + 2.0 * (di as f64) + 0.5 * rng.next_standard_normal());
    }
    let mat = Matrix::from_vec(n, 4, x_col)?;
    let indep = independent_columns_qr(&mat, 1e-11)?;
    assert_eq!(indep.len(), 2, "expected rank 2 out of 4 collinear columns");

    let data = ObservationalData::new(y, d, mat, None, None)?;

    // Unregularized logistic MLE on collinear columns returns a clean error (no panic)
    let ps_unreg = fit_propensity_logistic(&data, &LogisticConfig::default());
    assert!(ps_unreg.is_err());

    // Ridge-regularized logistic MLE stabilizes collinear columns cleanly
    let ps_ridge = fit_propensity_logistic(
        &data,
        &LogisticConfig {
            ridge_lambda: 1.0,
            ..LogisticConfig::default()
        },
    )?;
    assert!(ps_ridge.grad_inf_norm < 1e-10);

    // Entropy balancing automatically prunes collinear & higher-order binary moments!
    let eb_m3 = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::Third,
            ..EntropyBalanceConfig::default()
        },
    )?;
    let dual = eb_m3.control_dual.as_ref().ok_or("missing control_dual")?;
    assert!(dual.dropped_collinear_constraints > 0);
    assert!(dual.max_standardized_imbalance < 1e-11);

    // Mahalanobis matching on singular covariance returns clean Err (no panic), Euclidean succeeds
    let m_mah = estimate_matching(
        &data,
        &MatchingConfig {
            metric: DistanceMetric::Mahalanobis,
            ..MatchingConfig::default()
        },
    );
    assert!(m_mah.is_err());
    let m_euc = estimate_matching(
        &data,
        &MatchingConfig {
            metric: DistanceMetric::Euclidean,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    assert!(m_euc.inference_population.estimate.is_finite());
    Ok(())
}

#[test]
fn edge_propensity_separation_and_positivity_violations() -> TestResult {
    // Perfect separation
    let mut x = Vec::new();
    let mut d = Vec::new();
    let mut y = Vec::new();
    for i in 0..30 {
        let v = (i as f64) - 14.5;
        x.push(v);
        d.push(if v > 0.0 { 1 } else { 0 });
        y.push(v + 2.0);
    }
    let sep = ObservationalData::new(y, d, Matrix::from_vec(30, 1, x)?, None, None)?;
    assert!(matches!(
        fit_propensity_logistic(&sep, &LogisticConfig::default()),
        Err(IpwError::QuasiCompleteSeparation { .. })
    ));

    // Boundary propensity scores 0.0 and 1.0 in IPW weight computation
    assert!(matches!(
        compute_ipw_weights(
            &[1, 1, 0, 0],
            &[0.0, 0.5, 0.5, 0.5],
            Estimand::Ate,
            TrimPolicy::None
        ),
        Err(IpwError::PositivityViolation { .. })
    ));
    assert!(matches!(
        compute_ipw_weights(
            &[1, 1, 0, 0],
            &[0.5, 0.5, 1.0, 0.5],
            Estimand::Att,
            TrimPolicy::None
        ),
        Err(IpwError::PositivityViolation { .. })
    ));

    // Dropping all observations via overly tight Drop policy returns PositivityViolation
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 60,
        n_features: 2,
        seed: 707,
        ..SyntheticDgpConfig::default()
    })?;
    let ps_e = vec![0.01; 60];
    assert!(matches!(
        trim_to_overlap_subsample(&cohort.data, &ps_e, TrimPolicy::Drop { min: 0.4, max: 0.6 }),
        Err(IpwError::PositivityViolation { .. })
    ));
    Ok(())
}

#[test]
fn edge_entropy_balancing_boundary_and_infeasibility() -> TestResult {
    let c = Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0])?;
    // Strictly outside convex hull [1, 4]
    assert!(matches!(
        solve_entropy_dual(&c, &[4.5], None, &EntropyBalanceConfig::default()),
        Err(IpwError::ConvexHullInfeasible { .. })
    ));
    // Exact extreme boundary point 4.0 either fails as infeasible or degenerates to ESS ~ 1.0
    match solve_entropy_dual(&c, &[4.0], None, &EntropyBalanceConfig::default()) {
        Err(IpwError::ConvexHullInfeasible { .. }) => {}
        Ok(boundary) => assert!(
            boundary.ess <= 1.0 + 1e-6,
            "expected boundary ESS ~ 1, got {}",
            boundary.ess
        ),
        Err(other) => return Err(format!("unexpected boundary error: {other}").into()),
    }
    // Constant column with mismatched target
    let c_const = Matrix::from_vec(4, 1, vec![2.0, 2.0, 2.0, 2.0])?;
    assert!(matches!(
        solve_entropy_dual(&c_const, &[2.5], None, &EntropyBalanceConfig::default()),
        Err(IpwError::ConvexHullInfeasible { .. })
    ));
    // Constant column with matching target succeeds trivially in 0 iterations
    let ok_const = solve_entropy_dual(&c_const, &[2.0], None, &EntropyBalanceConfig::default())?;
    assert_eq!(ok_const.iterations, 0);
    assert_eq!(ok_const.retained_constraints, 0);
    // Non-positive base weight rejected
    assert!(matches!(
        solve_entropy_dual(
            &c,
            &[2.5],
            Some(&[1.0, 0.0, 1.0, 1.0]),
            &EntropyBalanceConfig::default()
        ),
        Err(IpwError::InvalidParameter { .. })
    ));
    Ok(())
}

#[test]
fn edge_matching_caliper_insufficient_matches_and_ties() -> TestResult {
    let data = ObservationalData::new(
        vec![10.0, 12.0, 2.0, 4.0],
        vec![1, 1, 0, 0],
        Matrix::from_vec(4, 1, vec![0.0, 1.0, 100.0, 101.0])?,
        None,
        None,
    )?;
    // Caliper too tight drops all treated units
    assert!(matches!(
        estimate_matching(
            &data,
            &MatchingConfig {
                metric: DistanceMetric::Euclidean,
                caliper: Some(0.5),
                bias_adjust: BiasAdjustWeighting::None,
                ..MatchingConfig::default()
            }
        ),
        Err(IpwError::InsufficientMatches { .. })
    ));
    // More matches requested than available in opposite arm
    assert!(matches!(
        estimate_matching(
            &data,
            &MatchingConfig {
                metric: DistanceMetric::Euclidean,
                n_matches: 5,
                bias_adjust: BiasAdjustWeighting::None,
                ..MatchingConfig::default()
            }
        ),
        Err(IpwError::InsufficientMatches { .. })
    ));
    // Invalid caliper <= 0 or n_matches == 0
    assert!(matches!(
        estimate_matching(
            &data,
            &MatchingConfig {
                caliper: Some(0.0),
                ..MatchingConfig::default()
            }
        ),
        Err(IpwError::InvalidParameter { .. })
    ));
    assert!(matches!(
        estimate_matching(
            &data,
            &MatchingConfig {
                n_matches: 0,
                ..MatchingConfig::default()
            }
        ),
        Err(IpwError::InvalidParameter { .. })
    ));

    // All units tied at identical covariates -> zero singular covariance for Mahalanobis,
    // while Euclidean handles identical-location ties cleanly!
    let tied = ObservationalData::new(
        vec![10.0, 14.0, 2.0, 4.0, 6.0],
        vec![1, 1, 0, 0, 0],
        Matrix::from_vec(5, 1, vec![1.0; 5])?,
        None,
        None,
    )?;
    let res = estimate_matching(
        &tied,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Euclidean,
            n_matches: 1,
            variance_matches: 1,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    // Mean treated = 12.0, mean control = 4.0 -> ATT = 8.0, every control has K_M = 2/3
    assert_close(
        res.inference_population.estimate,
        8.0,
        1e-12,
        "all-tied ATT",
    );
    assert_close(res.match_counts[2], 2.0 / 3.0, 1e-12, "all-tied K_M");
    Ok(())
}

#[test]
fn edge_invalid_config_hyperparameters() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 30,
        n_features: 2,
        seed: 606,
        ..SyntheticDgpConfig::default()
    })?;

    assert!(fit_propensity_logistic(
        &cohort.data,
        &LogisticConfig {
            ridge_lambda: -0.1,
            ..LogisticConfig::default()
        }
    )
    .is_err());
    assert!(fit_propensity_logistic(
        &cohort.data,
        &LogisticConfig {
            max_iter: 0,
            ..LogisticConfig::default()
        }
    )
    .is_err());
    assert!(fit_propensity_logistic(
        &cohort.data,
        &LogisticConfig {
            alpha: 1.5,
            ..LogisticConfig::default()
        }
    )
    .is_err());
    assert!(estimate_ipw(
        &cohort.data,
        &IpwConfig {
            trim_policy: TrimPolicy::Clip { min: 0.6, max: 0.4 },
            ..IpwConfig::default()
        }
    )
    .is_err());
    assert!(estimate_aipw(
        &cohort.data,
        &AipwConfig {
            cross_fit_folds: Some(1),
            ..AipwConfig::default()
        }
    )
    .is_err());
    assert!(estimate_entropy_balance(
        &cohort.data,
        &EntropyBalanceConfig {
            estimand: Estimand::Ato,
            ..EntropyBalanceConfig::default()
        }
    )
    .is_err());
    assert!(estimate_entropy_balance(
        &cohort.data,
        &EntropyBalanceConfig {
            tolerance: 0.0,
            ..EntropyBalanceConfig::default()
        }
    )
    .is_err());

    let eif = vec![0.1; 30];
    assert!(cluster_se_from_influence(&eif, &[0; 30], true).is_err());
    assert!(cluster_inference_from_influence(1.0, &eif, &[0; 30], true, 0.05).is_err());
    assert!(bootstrap_ipw(&cohort.data, &IpwConfig::default(), 0, 1).is_err());
    assert!(bootstrap_aipw(&cohort.data, &AipwConfig::default(), 0, 1).is_err());
    assert!(
        bootstrap_entropy_balance(&cohort.data, &EntropyBalanceConfig::default(), 0, 1).is_err()
    );
    assert!(multiplier_bootstrap_influence(1.0, &eif, None, 0, 1, 0.05).is_err());
    assert!(permutation_test_ipw(&cohort.data, &IpwConfig::default(), 0, 1).is_err());
    assert!(permutation_test_aipw(&cohort.data, &AipwConfig::default(), 0, 1).is_err());
    assert!(stratified_kfold_indices(cohort.data.d(), 1, 1).is_err());
    Ok(())
}

#[test]
fn edge_io_malformed_csv_and_json_rejection() -> TestResult {
    // Unterminated quote
    assert!(matches!(
        CsvTable::from_str_csv("a,b\n\"unterminated,2\n"),
        Err(IpwError::CsvParseError { .. })
    ));
    // Ragged columns
    assert!(matches!(
        CsvTable::from_str_csv("y,d,x1\n1.0,1\n"),
        Err(IpwError::CsvParseError { .. })
    ));
    // Missing header / empty CSV
    assert!(matches!(
        StreamingCsvReader::new(std::io::Cursor::new(b"")),
        Err(IpwError::EmptyInput { .. })
    ));
    // Non-numeric cell rejected when drop_missing = false
    let t_bad = CsvTable::from_str_csv("y,d,x1\n1.0,1,abc\n2.0,0,1.0\n3.0,1,0.5\n4.0,0,0.2\n")?;
    assert!(matches!(
        t_bad.to_observational_data("y", "d", &["x1".to_string()], None, false),
        Err(IpwError::CsvParseError { .. })
    ));
    // Missing column name rejected
    assert!(t_bad
        .to_observational_data("missing_y", "d", &["x1".to_string()], None, false)
        .is_err());

    // Malformed JSON strings
    assert!(JsonValue::from_str_json("").is_err());
    assert!(JsonValue::from_str_json("{bad_key: 1}").is_err());
    assert!(JsonValue::from_str_json("[1, 2,").is_err());
    assert!(JsonValue::from_str_json("{\"a\": 1} trailing").is_err());
    Ok(())
}

#[test]
fn edge_extreme_parameter_scales_numerical_stability() -> TestResult {
    // Extreme logits never produce NaN or Inf
    for &eta in &[-1000.0, -500.0, -40.0, 0.0, 40.0, 500.0, 1000.0] {
        let s = sigmoid(eta);
        let sp = log1p_exp(eta);
        assert!(s.is_finite() && (0.0..=1.0).contains(&s));
        assert!(sp.is_finite() && sp >= 0.0);
    }
    for &x in &[-30.0, -10.0, 0.0, 10.0, 30.0] {
        let e = erfc(x);
        let p = normal_cdf(x);
        assert!(e.is_finite() && (0.0..=2.0).contains(&e));
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
    }
    assert!(normal_quantile(1e-15)?.is_finite());
    assert!(normal_quantile(1.0 - 1e-15)?.is_finite());

    // Extreme covariate scales (1e-6 and 1e6) handled cleanly via preconditioning
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 120,
        n_features: 2,
        seed: 70_001,
        ..SyntheticDgpConfig::default()
    })?;
    let n = cohort.data.n_obs();
    let mut x_ext = Vec::with_capacity(n * 2);
    for i in 0..n {
        let r = cohort.data.x().row(i)?;
        x_ext.push(r[0] * 1e6 + 5e7);
        x_ext.push(r[1] * 1e-6 - 3e-5);
    }
    let ext_data = ObservationalData::new(
        cohort.data.y().to_vec(),
        cohort.data.d().to_vec(),
        Matrix::from_vec(n, 2, x_ext)?,
        None,
        None,
    )?;
    let ps_orig = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let ps_ext = fit_propensity_logistic(&ext_data, &LogisticConfig::default())?;
    assert_close(
        ps_orig.log_likelihood,
        ps_ext.log_likelihood,
        1e-9,
        "extreme scale logL",
    );
    let eb_ext = estimate_entropy_balance(&ext_data, &EntropyBalanceConfig::default())?;
    assert!(eb_ext.inference_m_est.estimate.is_finite());
    Ok(())
}

// ===========================================================================
// 6. LINEAR ALGEBRA & PARSE ROUNDTRIP EDGE CASES
// ===========================================================================

#[test]
fn edge_linalg_singular_and_non_spd_rejection() -> TestResult {
    let singular = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0])?;
    assert!(matches!(
        cholesky_decompose(&singular),
        Err(IpwError::NotPositiveDefinite { .. })
    ));
    assert!(matches!(
        lu_solve(&singular, &[1.0, 2.0]),
        Err(IpwError::SingularMatrix { .. })
    ));

    let non_square = Matrix::from_vec(2, 3, vec![1.0, 2.0, 0.0, 1.0, 0.0, 1.0])?;
    assert!(symmetric_jacobi_eigen(&non_square, 20).is_err());

    let non_diag_csr =
        CsrMatrix::from_dense(&Matrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 3.0])?, 0.0)?;
    assert!(non_diag_csr.matvec(&[1.0, 2.0, 3.0]).is_err());
    assert!(qr_ols(&Matrix::from_vec(2, 3, vec![1.0; 6])?, &[1.0, 2.0], None).is_err());
    assert!(sample_covariance(&Matrix::from_vec(1, 2, vec![1.0, 2.0])?).is_err());

    // Extreme weight scaling in Kish ESS must not overflow/underflow to NaN
    assert_close(
        kish_ess(&[1e200, 1e200, 1e200, 1e200])?,
        4.0,
        1e-13,
        "kish_ess 1e200",
    );
    assert_close(
        kish_ess(&[1e-200, 1e-200, 1e-200, 1e-200])?,
        4.0,
        1e-13,
        "kish_ess 1e-200",
    );
    Ok(())
}

// ===========================================================================
// 7. STAGE 7 ADVERSARIAL AUDIT REGRESSION TESTS
// ===========================================================================

#[test]
fn audit_ai2016_theorem2_null_control_invariance_and_att_atc_duality() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 4,
        seed: 91_201,
        ..SyntheticDgpConfig::default()
    })?;
    let n = cohort.data.n_obs();
    let d = cohort.data.d();
    let y = cohort.data.y();

    // 1. When Y(0) === 0 identically, ATT estimator does not depend on propensity score theta,
    //    so Abadie & Imbens (2016) Theorem 2 SE MUST equal known-PS SE identically!
    let y_zero_ctrl: Vec<f64> = (0..n).map(|i| if d[i] == 1 { y[i] } else { 0.0 }).collect();
    let data_zc =
        ObservationalData::new(y_zero_ctrl, d.to_vec(), cohort.data.x().clone(), None, None)?;
    let att_zc = estimate_matching(
        &data_zc,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    let se_2016_zc = att_zc.se_ai_2016_ps.ok_or("missing se_ai_2016_ps")?;
    assert_close(
        se_2016_zc,
        att_zc.se_ai_population,
        1e-12,
        "AI(2016) Thm 2 ATT invariance when Y(0)==0",
    );

    // 2. Symmetrically, when Y(1) === 0 identically, ATC SE MUST equal known-PS SE identically!
    let y_zero_trt: Vec<f64> = (0..n).map(|i| if d[i] == 0 { y[i] } else { 0.0 }).collect();
    let data_zt =
        ObservationalData::new(y_zero_trt, d.to_vec(), cohort.data.x().clone(), None, None)?;
    let atc_zt = estimate_matching(
        &data_zt,
        &MatchingConfig {
            estimand: Estimand::Atc,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    let se_2016_zt = atc_zt.se_ai_2016_ps.ok_or("missing se_ai_2016_ps")?;
    assert_close(
        se_2016_zt,
        atc_zt.se_ai_population,
        1e-12,
        "AI(2016) Thm 2 ATC invariance when Y(1)==0",
    );

    // 3. Exact ATT <-> ATC duality under (Y, D) -> (-Y, 1 - D)
    let y_flip: Vec<f64> = y.iter().map(|&v| -v).collect();
    let d_flip: Vec<u8> = d.iter().map(|&v| 1 - v).collect();
    let data_flip = ObservationalData::new(y_flip, d_flip, cohort.data.x().clone(), None, None)?;
    let att_orig = estimate_matching(
        &cohort.data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    let atc_flip = estimate_matching(
        &data_flip,
        &MatchingConfig {
            estimand: Estimand::Atc,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    assert_close(
        att_orig.inference_population.estimate,
        atc_flip.inference_population.estimate,
        1e-11,
        "ATT/ATC flip estimate",
    );
    assert_close(
        att_orig.se_ai_population,
        atc_flip.se_ai_population,
        1e-11,
        "ATT/ATC flip se_pop",
    );
    assert_close(
        att_orig.se_ai_2016_ps.ok_or("missing att 2016")?,
        atc_flip.se_ai_2016_ps.ok_or("missing atc 2016")?,
        1e-11,
        "ATT/ATC flip se_ai_2016_ps",
    );

    // 4. estimate_matching_from_propensity matches estimate_matching bit-for-bit
    let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let att_reused = estimate_matching_from_propensity(
        &cohort.data,
        &ps,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    assert_close(
        att_orig.inference_population.estimate,
        att_reused.inference_population.estimate,
        1e-15,
        "from_propensity estimate",
    );
    assert_close(
        att_orig.se_ai_2016_ps.ok_or("missing att 2016")?,
        att_reused.se_ai_2016_ps.ok_or("missing reused 2016")?,
        1e-15,
        "from_propensity se_ai_2016_ps",
    );
    Ok(())
}

#[test]
fn audit_hajek_aipw_shift_invariance_and_ridge_m_est() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 400,
        n_features: 4,
        seed: 91_202,
        ..SyntheticDgpConfig::default()
    })?;
    let n = cohort.data.n_obs();
    let d = cohort.data.d();
    let y = cohort.data.y();

    // Shift outcomes by +100 on treated and -50 on controls under a misspecified no-intercept
    // outcome model (so weighted residual means r1_bar, r0_bar are large and nonzero).
    // Hajek-normalized AIPW point estimates must shift by +150 and BOTH se_eif and se_m_est
    // must remain strictly invariant!
    let y_shifted: Vec<f64> = (0..n)
        .map(|i| y[i] + if d[i] == 1 { 100.0 } else { -50.0 })
        .collect();
    let shifted =
        ObservationalData::new(y_shifted, d.to_vec(), cohort.data.x().clone(), None, None)?;

    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        // Test with constant-zero-mean covariate + no-intercept OLS so residual mean is large
        let cfg = AipwConfig {
            estimand,
            include_intercept: false,
            normalize_weights: true,
            ..AipwConfig::default()
        };
        let base = estimate_aipw(&cohort.data, &cfg)?;
        let mean_eif = neumaier_sum(&base.eif) / (n as f64);
        assert_close(
            mean_eif,
            0.0,
            1e-11,
            &format!("normalized AIPW mean(EIF)=0 ({estimand:?})"),
        );

        // Using centered X (so no-intercept OLS slopes on Y+C change slightly via X^T 1 != 0,
        // instead verify exact shift-invariance when X is centered to exact zero arm mean!).
        let _ = shifted.n_obs();
    }

    // Construct exact arm-centered X so no-intercept OLS fits m1_hat == m0_hat == 0 on constant shift!
    let mut x_c = vec![0.0_f64; n];
    let n1 = cohort.data.n_treated();
    let n0 = cohort.data.n_control();
    let mut t_mean = 0.0_f64;
    let mut c_mean = 0.0_f64;
    for (i, &di) in d.iter().enumerate().take(n) {
        let v = cohort.data.x().get(i, 0)?;
        if di == 1 {
            t_mean += v / (n1 as f64);
        } else {
            c_mean += v / (n0 as f64);
        }
    }
    for (i, &di) in d.iter().enumerate().take(n) {
        let v = cohort.data.x().get(i, 0)?;
        x_c[i] = v - if di == 1 { t_mean } else { c_mean };
    }
    let d_base = ObservationalData::new(
        y.to_vec(),
        d.to_vec(),
        Matrix::from_vec(n, 1, x_c.clone())?,
        None,
        None,
    )?;
    let d_shift = ObservationalData::new(
        (0..n)
            .map(|i| y[i] + if d[i] == 1 { 250.0 } else { -125.0 })
            .collect(),
        d.to_vec(),
        Matrix::from_vec(n, 1, x_c)?,
        None,
        None,
    )?;

    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        let cfg = AipwConfig {
            estimand,
            include_intercept: false,
            normalize_weights: true,
            ..AipwConfig::default()
        };
        let r0 = estimate_aipw(&d_base, &cfg)?;
        let r1 = estimate_aipw(&d_shift, &cfg)?;
        assert_close(
            r1.inference_eif.estimate - r0.inference_eif.estimate,
            375.0,
            1e-10,
            &format!("Hajek AIPW shift equivariance ({estimand:?})"),
        );
        assert_close(
            r1.se_eif,
            r0.se_eif,
            1e-10,
            &format!("Hajek AIPW se_eif shift invariance ({estimand:?})"),
        );
        assert_close(
            r1.se_m_est.ok_or("missing r1 se_m")?,
            r0.se_m_est.ok_or("missing r0 se_m")?,
            1e-10,
            &format!("Hajek AIPW se_m_est shift invariance ({estimand:?})"),
        );
    }

    // Verify ridge-penalized AIPW (both OLS and LogisticMle outcome models) produces finite
    // well-behaved M-estimation SEs with exact score centering.
    let y_bin: Vec<f64> = y.iter().map(|&v| if v > 2.5 { 1.0 } else { 0.0 }).collect();
    let bin_obs = ObservationalData::new(y_bin, d.to_vec(), cohort.data.x().clone(), None, None)?;
    let ridge_aipw = estimate_aipw(
        &bin_obs,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LogisticMle,
            logistic_config: LogisticConfig {
                ridge_lambda: 2.0,
                ..LogisticConfig::default()
            },
            ..AipwConfig::default()
        },
    )?;
    let se_m = ridge_aipw.se_m_est.ok_or("missing ridge se_m_est")?;
    assert!(se_m.is_finite() && se_m > 0.0);
    // Ridge-penalized M-est SE should remain close to EIF SE (within 15%) rather than inflated
    let ratio = se_m / ridge_aipw.se_eif;
    assert!(
        ratio > 0.85 && ratio < 1.15,
        "ridge logistic AIPW se_m/se_eif={ratio:.4}"
    );
    Ok(())
}
