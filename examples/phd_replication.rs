//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Power Study.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Sections:
//! - Part I-A: Monte Carlo size, coverage, bias, RMSE, and power across
//!   $N \in \{250, 500, 1000\}$ and $\tau_0 \in \{0.00, 0.25, 0.50\}$ ($R = 500$).
//! - Part I-B: Double-robustness and single-misspecification stress test
//!   ($N = 1000$, $\tau_0 = 0.50$, $R = 300$).
//! - Part II-A: Worked empirical-style health-policy evaluation ($N = 4000$,
//!   $p = 8$ confounders, $G = 40$ HRR clusters) with overlap audit, 8 causal
//!   specifications, balance diagnostics, ASCII Love plots, cluster SEs, wild
//!   multiplier bootstrap, stratified pairs bootstrap, and Fisher permutation test.
//! - Part II-B: Optional real-data check on FY 2024 CMS Medicare SNF cohort
//!   (`benchmarks/data/real_cms_hrrp.csv`) if present locally.
//! - Part III: Three publication-ready LaTeX (`booktabs` / `threeparttable`) tables.

#![forbid(unsafe_code)]

use std::error::Error;
use std::path::Path;
use std::thread;
use std::time::Instant;

use ipw_core::linalg::{cholesky_solve, neumaier_sum};
use ipw_core::stats::{sigmoid, InferenceSummary};
use ipw_core::{
    bootstrap_aipw, cluster_inference_from_influence, compute_balance, crump_optimal_threshold,
    estimate_aipw, estimate_aipw_from_propensity, estimate_entropy_balance, estimate_ipw,
    estimate_ipw_from_propensity, estimate_matching, fit_propensity_logistic,
    format_love_plot_ascii, multiplier_bootstrap_influence, num_threads, permutation_test_aipw,
    set_num_threads, stream_observational_csv, trim_to_overlap_subsample, AipwConfig,
    BalanceConfig, BalanceDiagnostics, BiasAdjustWeighting, DistanceMetric, EntropyBalanceConfig,
    Estimand, IpwConfig, IpwNormalization, LogisticConfig, MatchingConfig, Matrix, MomentOrder,
    ObservationalData, OutcomeModelSpec, SmdDenominator, TrimPolicy, Xoshiro256PlusPlus,
};

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const MC_SEED: u64 = 20_261_229;
const DR_SEED: u64 = 20_261_230;
const EMP_SEED: u64 = 20_261_231;

#[derive(Debug, Clone, Copy)]
struct EstDraw {
    estimate: f64,
    se: f64,
    ci_lower: f64,
    ci_upper: f64,
    p_value: f64,
}

impl From<InferenceSummary> for EstDraw {
    fn from(s: InferenceSummary) -> Self {
        Self {
            estimate: s.estimate,
            se: s.std_error,
            ci_lower: s.ci_lower,
            ci_upper: s.ci_upper,
            p_value: s.p_value,
        }
    }
}

#[derive(Debug, Clone)]
struct McSummary {
    name: &'static str,
    n_ok: usize,
    bias: f64,
    mc_sd: f64,
    mean_se: f64,
    se_sd_ratio: f64,
    rmse: f64,
    cov95: f64,
    rej5: f64,
}

fn summarize_draws(name: &'static str, tau_true: f64, draws: &[EstDraw]) -> McSummary {
    let n_ok = draws.len();
    if n_ok == 0 {
        return McSummary {
            name,
            n_ok: 0,
            bias: f64::NAN,
            mc_sd: f64::NAN,
            mean_se: f64::NAN,
            se_sd_ratio: f64::NAN,
            rmse: f64::NAN,
            cov95: f64::NAN,
            rej5: f64::NAN,
        };
    }
    let nf = n_ok as f64;
    let ests: Vec<f64> = draws.iter().map(|d| d.estimate).collect();
    let ses: Vec<f64> = draws.iter().map(|d| d.se).collect();
    let mean_est = neumaier_sum(&ests) / nf;
    let bias = mean_est - tau_true;
    let mean_se = neumaier_sum(&ses) / nf;

    let var_terms: Vec<f64> = ests.iter().map(|&e| (e - mean_est).powi(2)).collect();
    let mc_sd = if n_ok > 1 {
        (neumaier_sum(&var_terms) / ((n_ok - 1) as f64)).sqrt()
    } else {
        0.0
    };
    let sq_err: Vec<f64> = ests.iter().map(|&e| (e - tau_true).powi(2)).collect();
    let rmse = (neumaier_sum(&sq_err) / nf).sqrt();
    let se_sd_ratio = if mc_sd > 0.0 {
        mean_se / mc_sd
    } else {
        f64::NAN
    };

    let covered = draws
        .iter()
        .filter(|d| tau_true >= d.ci_lower && tau_true <= d.ci_upper)
        .count();
    let rejected = draws.iter().filter(|d| d.p_value < 0.05).count();

    McSummary {
        name,
        n_ok,
        bias,
        mc_sd,
        mean_se,
        se_sd_ratio,
        rmse,
        cov95: (covered as f64) / nf,
        rej5: (rejected as f64) / nf,
    }
}

/// Unadjusted Welch two-sample difference in means with asymptotic Wald 95% CI.
fn naive_diff_in_means(data: &ObservationalData) -> Result<EstDraw, Box<dyn Error>> {
    let y = data.y();
    let d = data.d();
    let mut y1 = Vec::with_capacity(data.n_treated());
    let mut y0 = Vec::with_capacity(data.n_control());
    for (&yi, &di) in y.iter().zip(d.iter()) {
        if di == 1 {
            y1.push(yi);
        } else {
            y0.push(yi);
        }
    }
    let n1 = y1.len() as f64;
    let n0 = y0.len() as f64;
    let m1 = neumaier_sum(&y1) / n1;
    let m0 = neumaier_sum(&y0) / n0;
    let v1_terms: Vec<f64> = y1.iter().map(|&v| (v - m1).powi(2)).collect();
    let v0_terms: Vec<f64> = y0.iter().map(|&v| (v - m0).powi(2)).collect();
    let v1 = neumaier_sum(&v1_terms) / (n1 - 1.0);
    let v0 = neumaier_sum(&v0_terms) / (n0 - 1.0);
    let se = (v1 / n1 + v0 / n0).sqrt();
    let inf = InferenceSummary::from_estimate_se(m1 - m0, se, 0.05)?;
    Ok(EstDraw::from(inf))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MisspecRegime {
    BothCorrect,
    OutcomeMisspecified,
    PsMisspecified,
}

impl MisspecRegime {
    fn label(self) -> &'static str {
        match self {
            Self::BothCorrect => "Both Models Correct",
            Self::OutcomeMisspecified => "Outcome Misspecified / PS Correct",
            Self::PsMisspecified => "PS Misspecified / Outcome Correct",
        }
    }
}

/// Generate a Monte Carlo dataset ($p = 4$, AR(1) Gaussian $X_1..X_3$ + binary $X_4$)
/// with constant treatment effect $\tau_0$, so population ATE = ATT = ATO = $\tau_0$.
fn generate_mc_dataset(
    n: usize,
    tau_true: f64,
    regime: MisspecRegime,
    seed: u64,
) -> Result<ObservationalData, Box<dyn Error>> {
    let p = 4usize;
    let rho = 0.35_f64;
    let innov_sd = (1.0 - rho * rho).sqrt();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

    let mut x_data = Vec::with_capacity(n * p);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for _ in 0..n {
        let z1 = rng.next_standard_normal();
        let z2 = rho * z1 + innov_sd * rng.next_standard_normal();
        let z3 = rho * z2 + innov_sd * rng.next_standard_normal();
        let z4 = rho * z3 + innov_sd * rng.next_standard_normal();
        let x1 = z1;
        let x2 = z2;
        let x3 = z3;
        let x4 = if z4 > 0.0 { 1.0 } else { 0.0 };
        x_data.extend_from_slice(&[x1, x2, x3, x4]);

        let mut eta = -0.20 + 0.55 * x1 - 0.50 * x2 + 0.35 * x3 - 0.40 * x4;
        if regime == MisspecRegime::PsMisspecified {
            eta += 0.65 * (x1 * x1 - 1.0) - 0.60 * x1 * x2;
        }
        let e_star = sigmoid(eta);
        let treated = if rng.next_f64() < e_star { 1u8 } else { 0u8 };
        d.push(treated);

        let mut mu0 = 1.0 + 0.90 * x1 - 0.70 * x2 + 0.50 * x3 + 0.60 * x4;
        if regime == MisspecRegime::OutcomeMisspecified {
            mu0 += 0.85 * (x1 * x1 - 1.0) + 0.75 * x1 * x2;
        }
        let eps0 = 0.90 * rng.next_standard_normal();
        let eps1 = 1.20 * rng.next_standard_normal();
        let yi = if treated == 1 {
            mu0 + tau_true + eps1
        } else {
            mu0 + eps0
        };
        y.push(yi);
    }

    let x = Matrix::from_vec(n, p, x_data)?;
    let names = vec![
        "x1".to_string(),
        "x2".to_string(),
        "x3".to_string(),
        "x4_bin".to_string(),
    ];
    Ok(ObservationalData::new(y, d, x, Some(names), None)?)
}

#[derive(Debug, Clone)]
struct McCellResult {
    n_obs: usize,
    tau_true: f64,
    summaries: Vec<McSummary>,
    mean_hir_ratio: f64,
    n_skipped: usize,
}

#[derive(Debug, Clone, Copy)]
struct McRepOutput {
    naive: EstDraw,
    ipw_ate: EstDraw,
    ipw_ato: EstDraw,
    aipw_ate: EstDraw,
    ebal_att: EstDraw,
    match_att: EstDraw,
    hir_ratio: f64,
}

fn run_mc_cell(
    n_obs: usize,
    tau_true: f64,
    n_reps: usize,
    base_seed: u64,
    workers: usize,
) -> McCellResult {
    let ps_cfg = LogisticConfig::default();
    let ipw_ate_cfg = IpwConfig {
        estimand: Estimand::Ate,
        normalization: IpwNormalization::Hajek,
        ..IpwConfig::default()
    };
    let ipw_ato_cfg = IpwConfig {
        estimand: Estimand::Ato,
        normalization: IpwNormalization::Hajek,
        ..IpwConfig::default()
    };
    let aipw_ate_cfg = AipwConfig {
        estimand: Estimand::Ate,
        outcome_model: OutcomeModelSpec::LinearOls,
        ..AipwConfig::default()
    };
    let ebal_att_cfg = EntropyBalanceConfig {
        estimand: Estimand::Att,
        moment_order: MomentOrder::First,
        ..EntropyBalanceConfig::default()
    };
    let match_att_cfg = MatchingConfig {
        estimand: Estimand::Att,
        metric: DistanceMetric::Mahalanobis,
        n_matches: 1,
        variance_matches: 2,
        bias_adjust: BiasAdjustWeighting::UnweightedArm,
        ..MatchingConfig::default()
    };

    let n_threads = workers.max(1).min(n_reps);
    let chunk = n_reps.div_ceil(n_threads);
    let results: Vec<Option<McRepOutput>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for th in 0..n_threads {
            let start = th * chunk;
            if start >= n_reps {
                break;
            }
            let end = (start + chunk).min(n_reps);
            handles.push(s.spawn(move || {
                let mut part = Vec::with_capacity(end - start);
                for r in start..end {
                    let seed = base_seed.wrapping_add((r as u64).wrapping_mul(GOLDEN_GAMMA));
                    let rep = (|| -> Result<McRepOutput, Box<dyn Error>> {
                        let data =
                            generate_mc_dataset(n_obs, tau_true, MisspecRegime::BothCorrect, seed)?;
                        let naive = naive_diff_in_means(&data)?;
                        let ps = fit_propensity_logistic(&data, &ps_cfg)?;
                        let ipw_ate = estimate_ipw_from_propensity(&data, &ps, &ipw_ate_cfg)?;
                        let ipw_ato = estimate_ipw_from_propensity(&data, &ps, &ipw_ato_cfg)?;
                        let aipw_ate = estimate_aipw_from_propensity(&data, &ps, &aipw_ate_cfg)?;
                        let ebal_att = estimate_entropy_balance(&data, &ebal_att_cfg)?;
                        let matched = estimate_matching(&data, &match_att_cfg)?;
                        let hir_ratio = ipw_ate.se_fixed_weights / ipw_ate.se_m_est;
                        Ok(McRepOutput {
                            naive,
                            ipw_ate: EstDraw::from(ipw_ate.inference_m_est),
                            ipw_ato: EstDraw::from(ipw_ato.inference_m_est),
                            aipw_ate: EstDraw::from(aipw_ate.inference_eif),
                            ebal_att: EstDraw::from(ebal_att.inference_m_est),
                            match_att: EstDraw::from(matched.inference_population),
                            hir_ratio,
                        })
                    })()
                    .ok();
                    part.push(rep);
                }
                part
            }));
        }
        let mut all = Vec::with_capacity(n_reps);
        for h in handles {
            if let Ok(mut p) = h.join() {
                all.append(&mut p);
            }
        }
        all
    });

    let mut d_naive = Vec::with_capacity(n_reps);
    let mut d_ipw_ate = Vec::with_capacity(n_reps);
    let mut d_ipw_ato = Vec::with_capacity(n_reps);
    let mut d_aipw_ate = Vec::with_capacity(n_reps);
    let mut d_ebal_att = Vec::with_capacity(n_reps);
    let mut d_match_att = Vec::with_capacity(n_reps);
    let mut hir_ratios = Vec::with_capacity(n_reps);
    let mut n_skipped = 0usize;

    for item in results {
        match item {
            Some(rep) => {
                d_naive.push(rep.naive);
                d_ipw_ate.push(rep.ipw_ate);
                d_ipw_ato.push(rep.ipw_ato);
                d_aipw_ate.push(rep.aipw_ate);
                d_ebal_att.push(rep.ebal_att);
                d_match_att.push(rep.match_att);
                if rep.hir_ratio.is_finite() {
                    hir_ratios.push(rep.hir_ratio);
                }
            }
            None => n_skipped += 1,
        }
    }

    let mean_hir_ratio = if hir_ratios.is_empty() {
        f64::NAN
    } else {
        neumaier_sum(&hir_ratios) / (hir_ratios.len() as f64)
    };

    let summaries = vec![
        summarize_draws("Naive Diff-in-Means", tau_true, &d_naive),
        summarize_draws("IPW ATE (Hajek, M-est)", tau_true, &d_ipw_ate),
        summarize_draws("IPW ATO (Overlap, M-est)", tau_true, &d_ipw_ato),
        summarize_draws("AIPW ATE (RRZ, EIF)", tau_true, &d_aipw_ate),
        summarize_draws("EBal ATT (M1, M-est)", tau_true, &d_ebal_att),
        summarize_draws("Match ATT (Mahal 1-NN)", tau_true, &d_match_att),
    ];

    McCellResult {
        n_obs,
        tau_true,
        summaries,
        mean_hir_ratio,
        n_skipped,
    }
}

#[derive(Debug, Clone, Copy)]
struct DrRepOutput {
    ols_ra: EstDraw,
    ipw_ate: EstDraw,
    aipw_eif: EstDraw,
    aipw_mest: EstDraw,
}

/// Regression-adjustment (G-formula) ATE with exact stacked M-estimation (HC0) SE
/// accounting for estimation of arm-specific linear OLS regressions $\hat{\gamma}_1, \hat{\gamma}_0$.
fn ols_ra_draw(
    data: &ObservationalData,
    m1_hat: &[f64],
    m0_hat: &[f64],
) -> Result<EstDraw, Box<dyn Error>> {
    let n = data.n_obs();
    let nf = n as f64;
    let p = data.n_features();
    let k = p + 1;
    let y = data.y();
    let d = data.d();
    let x = data.x();

    let diffs: Vec<f64> = m1_hat
        .iter()
        .zip(m0_hat.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let est = neumaier_sum(&diffs) / nf;

    let mut xbar = vec![0.0_f64; k];
    xbar[0] = 1.0;
    let mut g1 = vec![0.0_f64; k * k];
    let mut g0 = vec![0.0_f64; k * k];
    let mut x_aug = vec![0.0_f64; k];
    x_aug[0] = 1.0;

    for (i, &di) in d.iter().enumerate() {
        let row = x.row(i)?;
        x_aug[1..=p].copy_from_slice(&row[..p]);
        for (xb, &xj) in xbar[1..=p].iter_mut().zip(row[..p].iter()) {
            *xb += xj;
        }
        let gram = if di == 1 { &mut g1 } else { &mut g0 };
        for a in 0..k {
            let xa = x_aug[a];
            for b in 0..k {
                gram[a * k + b] += xa * x_aug[b];
            }
        }
    }
    for v in &mut xbar[1..] {
        *v /= nf;
    }
    for v in &mut g1 {
        *v /= nf;
    }
    for v in &mut g0 {
        *v /= nf;
    }

    let j1 = Matrix::from_vec(k, k, g1)?;
    let j0 = Matrix::from_vec(k, k, g0)?;
    let v1 = cholesky_solve(&j1, &xbar)?;
    let v0 = cholesky_solve(&j0, &xbar)?;

    let mut phi_sq = Vec::with_capacity(n);
    for (i, &di) in d.iter().enumerate() {
        let row = x.row(i)?;
        let aug_term = if di == 1 {
            let mut dot = v1[0];
            for j in 0..p {
                dot += v1[j + 1] * row[j];
            }
            dot * (y[i] - m1_hat[i])
        } else {
            let mut dot = v0[0];
            for j in 0..p {
                dot += v0[j + 1] * row[j];
            }
            -dot * (y[i] - m0_hat[i])
        };
        let phi_i = (diffs[i] - est) + aug_term;
        phi_sq.push(phi_i * phi_i);
    }

    let se = (neumaier_sum(&phi_sq) / (nf * nf)).sqrt();
    Ok(EstDraw::from(InferenceSummary::from_estimate_se(
        est, se, 0.05,
    )?))
}

fn run_dr_regime(
    regime: MisspecRegime,
    n_obs: usize,
    tau_true: f64,
    n_reps: usize,
    base_seed: u64,
    workers: usize,
) -> Vec<McSummary> {
    let ps_cfg = LogisticConfig::default();
    let ipw_ate_cfg = IpwConfig {
        estimand: Estimand::Ate,
        normalization: IpwNormalization::Hajek,
        ..IpwConfig::default()
    };
    let aipw_ate_cfg = AipwConfig {
        estimand: Estimand::Ate,
        outcome_model: OutcomeModelSpec::LinearOls,
        ..AipwConfig::default()
    };

    let n_threads = workers.max(1).min(n_reps);
    let chunk = n_reps.div_ceil(n_threads);
    let results: Vec<Option<DrRepOutput>> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for th in 0..n_threads {
            let start = th * chunk;
            if start >= n_reps {
                break;
            }
            let end = (start + chunk).min(n_reps);
            handles.push(s.spawn(move || {
                let mut part = Vec::with_capacity(end - start);
                for r in start..end {
                    let seed = base_seed.wrapping_add((r as u64).wrapping_mul(GOLDEN_GAMMA));
                    let rep = (|| -> Result<DrRepOutput, Box<dyn Error>> {
                        let data = generate_mc_dataset(n_obs, tau_true, regime, seed)?;
                        let ps = fit_propensity_logistic(&data, &ps_cfg)?;
                        let ipw_ate = estimate_ipw_from_propensity(&data, &ps, &ipw_ate_cfg)?;
                        let aipw_ate = estimate_aipw_from_propensity(&data, &ps, &aipw_ate_cfg)?;
                        let ols_ra = ols_ra_draw(
                            &data,
                            &aipw_ate.outcome_fit.m1_hat,
                            &aipw_ate.outcome_fit.m0_hat,
                        )?;
                        let aipw_mest = aipw_ate.inference_m_est.unwrap_or(aipw_ate.inference_eif);
                        Ok(DrRepOutput {
                            ols_ra,
                            ipw_ate: EstDraw::from(ipw_ate.inference_m_est),
                            aipw_eif: EstDraw::from(aipw_ate.inference_eif),
                            aipw_mest: EstDraw::from(aipw_mest),
                        })
                    })()
                    .ok();
                    part.push(rep);
                }
                part
            }));
        }
        let mut all = Vec::with_capacity(n_reps);
        for h in handles {
            if let Ok(mut p) = h.join() {
                all.append(&mut p);
            }
        }
        all
    });

    let mut d_ols = Vec::with_capacity(n_reps);
    let mut d_ipw = Vec::with_capacity(n_reps);
    let mut d_eif = Vec::with_capacity(n_reps);
    let mut d_mest = Vec::with_capacity(n_reps);
    for item in results.into_iter().flatten() {
        d_ols.push(item.ols_ra);
        d_ipw.push(item.ipw_ate);
        d_eif.push(item.aipw_eif);
        d_mest.push(item.aipw_mest);
    }

    vec![
        summarize_draws("OLS Reg-Adj (M-est)", tau_true, &d_ols),
        summarize_draws("IPW ATE (Hajek, M-est)", tau_true, &d_ipw),
        summarize_draws("AIPW ATE (EIF SE)", tau_true, &d_eif),
        summarize_draws("AIPW ATE (M-est SE)", tau_true, &d_mest),
    ]
}

struct EmpiricalCohort {
    data: ObservationalData,
    clusters: Vec<usize>,
    oracle_sate: f64,
    oracle_satt: f64,
    oracle_sato: f64,
}

/// Generate a realistic clustered health-policy evaluation cohort:
/// $N = 4{,}000$ episodes, $p = 8$ confounders, $G = 40$ Hospital Referral Regions (HRRs).
/// Treatment = `care_coord_program`, Outcome = `log_90d_spending`.
fn generate_policy_cohort(
    n: usize,
    n_clusters: usize,
    seed: u64,
) -> Result<EmpiricalCohort, Box<dyn Error>> {
    let p = 8usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut hrr_u_y = Vec::with_capacity(n_clusters);
    let mut hrr_u_d = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        hrr_u_y.push(0.08 * rng.next_standard_normal());
        hrr_u_d.push(0.30 * rng.next_standard_normal());
    }

    let mut x_data = Vec::with_capacity(n * p);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    let mut ite_all = Vec::with_capacity(n);
    let mut ite_treated = Vec::new();
    let mut h_vals = Vec::with_capacity(n);
    let mut h_ite = Vec::with_capacity(n);

    for i in 0..n {
        let g = i % n_clusters;
        clusters.push(g);

        let age_std = rng.next_standard_normal();
        let charlson_risk = 0.40 * age_std + 0.9165 * rng.next_standard_normal();
        let log_bed_volume = 5.2 + 0.75 * rng.next_standard_normal();
        let bed_centered = log_bed_volume - 5.2;
        let prior_admits = 0.35 * charlson_risk + 0.85 * rng.next_standard_normal();
        let dual_eligible = if rng.next_standard_normal() + 0.25 * charlson_risk > 0.35 {
            1.0
        } else {
            0.0
        };
        let rural_hospital = if rng.next_standard_normal() - 0.50 * bed_centered > 0.55 {
            1.0
        } else {
            0.0
        };
        let teaching_status = if rng.next_standard_normal() + 0.45 * bed_centered > 0.65 {
            1.0
        } else {
            0.0
        };
        let median_income_std =
            -0.55 * dual_eligible - 0.35 * rural_hospital + 0.85 * rng.next_standard_normal();

        x_data.extend_from_slice(&[
            age_std,
            charlson_risk,
            log_bed_volume,
            prior_admits,
            dual_eligible,
            rural_hospital,
            teaching_status,
            median_income_std,
        ]);

        // Strong observational selection yielding ROC AUC ~ 0.82-0.85 with realistic tail overlap.
        let eta = -0.35
            + 0.30 * age_std
            + 0.68 * charlson_risk
            + 0.42 * bed_centered
            + 0.36 * prior_admits
            + 0.82 * dual_eligible
            - 0.75 * rural_hospital
            + 0.65 * teaching_status
            - 0.28 * median_income_std
            + hrr_u_d[g];
        let e_star = sigmoid(eta);
        let treated = if rng.next_f64() < e_star { 1u8 } else { 0u8 };
        d.push(treated);

        // Heterogeneous treatment effect: larger spending reduction for sicker / dual-eligible patients.
        let tau_i = -0.085 - 0.025 * charlson_risk - 0.015 * dual_eligible;
        let mu0 = 9.45
            + 0.065 * age_std
            + 0.140 * charlson_risk
            + 0.030 * bed_centered
            + 0.075 * prior_admits
            + 0.095 * dual_eligible
            - 0.045 * rural_hospital
            + 0.060 * teaching_status
            + 0.025 * median_income_std
            + hrr_u_y[g];
        let eps = 0.22 * rng.next_standard_normal();
        let yi = mu0 + (treated as f64) * tau_i + eps;
        y.push(yi);

        ite_all.push(tau_i);
        if treated == 1 {
            ite_treated.push(tau_i);
        }
        let h_i = e_star * (1.0 - e_star);
        h_vals.push(h_i);
        h_ite.push(h_i * tau_i);
    }

    let names = vec![
        "age_std".to_string(),
        "charlson_risk".to_string(),
        "log_bed_volume".to_string(),
        "prior_admits".to_string(),
        "dual_eligible".to_string(),
        "rural_hospital".to_string(),
        "teaching_status".to_string(),
        "median_income_std".to_string(),
    ];
    let x = Matrix::from_vec(n, p, x_data)?;
    let data = ObservationalData::new(y, d, x, Some(names), None)?;

    Ok(EmpiricalCohort {
        data,
        clusters,
        oracle_sate: neumaier_sum(&ite_all) / (n as f64),
        oracle_satt: neumaier_sum(&ite_treated) / (ite_treated.len() as f64),
        oracle_sato: neumaier_sum(&h_ite) / neumaier_sum(&h_vals),
    })
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let idx = (p.clamp(0.0, 1.0) * ((n - 1) as f64)).round() as usize;
    sorted[idx]
}

fn sig_stars(p: f64) -> &'static str {
    if p < 0.01 {
        "***"
    } else if p < 0.05 {
        "**"
    } else if p < 0.10 {
        "*"
    } else {
        ""
    }
}

fn tex_escape(s: &str) -> String {
    s.replace('_', r"\_").replace('%', r"\%")
}

struct PolicySpecRow {
    label: &'static str,
    estimand: &'static str,
    estimate: f64,
    se_iid: f64,
    se_cluster: Option<f64>,
    ci_lower: f64,
    ci_upper: f64,
    p_value: f64,
    max_abs_smd: Option<f64>,
    ess_treated: Option<f64>,
    ess_control: Option<f64>,
}

fn print_latex_table1(cells: &[McCellResult]) {
    println!(r"% --- Table 1: Monte Carlo Finite-Sample Size, Coverage, Bias, RMSE & Power ---");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance: Bias, RMSE, 95\% CI Coverage, and Size/Power ($R = 500$)}}"
    );
    println!(r"\label{{tab:mc_power}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{llrrrrrr}}");
    println!(r"\toprule");
    println!(r"$N$ & Estimator & Bias & MC SD & Mean SE & RMSE & Cov.\ 95\% & Rej.\ 5\% \\");
    println!(r"\midrule");

    for (ci, cell) in cells.iter().enumerate() {
        let regime_note = if cell.tau_true == 0.0 {
            "Size"
        } else {
            "Power"
        };
        println!(
            r"\multicolumn{{8}}{{l}}{{\textit{{Panel {}: $N = {}$, $\tau_0 = {:.2}$ ({})}}}} \\",
            (b'A' + (ci as u8)) as char,
            cell.n_obs,
            cell.tau_true,
            regime_note
        );
        for s in &cell.summaries {
            let bias_clean = if s.bias.abs() < 5e-5 { 0.0 } else { s.bias };
            println!(
                r" & {} & {:.4} & {:.4} & {:.4} & {:.4} & {:.3} & {:.3} \\",
                tex_escape(s.name),
                bias_clean,
                s.mc_sd,
                s.mean_se,
                s.rmse,
                s.cov95,
                s.rej5
            );
        }
        if ci + 1 < cells.len() {
            println!(r"\midrule");
        }
    }

    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} DGP has $p = 4$ AR(1) covariates ($\rho = 0.35$, $X_4$ binary), logistic treatment assignment, and heteroskedastic potential outcomes ($\sigma_0 = 0.9$, $\sigma_1 = 1.2$) with constant treatment effect $\tau_0$ ($\text{{ATE}}=\text{{ATT}}=\text{{ATO}}=\tau_0$). Rej.\ 5\% reports empirical size when $\tau_0 = 0$ and empirical power when $\tau_0 > 0$."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();
}

fn print_latex_table2(rows: &[PolicySpecRow], cohort: &EmpiricalCohort) {
    println!(r"% --- Table 2: Worked Empirical-Style Health Policy Evaluation ---");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Estimated Effect of Care Coordination on Log 90-Day Medicare Spending ($N = {}$, $G = 40$ HRRs)}}",
        cohort.data.n_obs()
    );
    println!(r"\label{{tab:policy_eval}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{llrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"Specification & Est. & $\hat{{\tau}}$ & SE (i.i.d.) & SE (HRR) & 95\% CI & $\max|\text{{SMD}}|$ & ESS ($N_1 / N_0$) \\"
    );
    println!(r"\midrule");

    for r in rows {
        let se_cl_str = match r.se_cluster {
            Some(v) => format!("{v:.4}"),
            None => "--".to_string(),
        };
        let smd_str = match r.max_abs_smd {
            Some(v) if v < 1e-10 => format!("{v:.1e}"),
            Some(v) => format!("{v:.4}"),
            None => "--".to_string(),
        };
        let ess_str = match (r.ess_treated, r.ess_control) {
            (Some(e1), Some(e0)) => format!("{e1:.0} / {e0:.0}"),
            _ => "--".to_string(),
        };
        println!(
            r"{} & {} & {:.4}{} & ({:.4}) & {} & [{:.4}, {:.4}] & {} & {} \\",
            tex_escape(r.label),
            r.estimand,
            r.estimate,
            sig_stars(r.p_value),
            r.se_iid,
            se_cl_str,
            r.ci_lower,
            r.ci_upper,
            smd_str,
            ess_str
        );
    }

    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Oracle finite-sample targets: $\text{{SATE}} = {:.4}$, $\text{{SATT}} = {:.4}$, $\text{{SATO}} = {:.4}$. Stars reflect two-sided Wald $p$-values from the primary SE (cluster-robust where shown, i.i.d.\ otherwise): $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$. ESS reports Kish (1965) effective sample sizes.",
        cohort.oracle_sate, cohort.oracle_satt, cohort.oracle_sato
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();
}

fn find_smd_row<'a>(
    diag: &'a BalanceDiagnostics,
    name: &str,
) -> Option<&'a ipw_core::CovariateBalanceRow> {
    diag.rows.iter().find(|r| r.name == name)
}

fn print_latex_table3(
    bal_ate: &BalanceDiagnostics,
    bal_ato: &BalanceDiagnostics,
    bal_ebal: &BalanceDiagnostics,
    bal_match: &BalanceDiagnostics,
) {
    println!(r"% --- Table 3: Pre- and Post-Adjustment Covariate Balance Table ---");
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(r"\begin{{threeparttable}}");
    println!(
        r"\caption{{Pre- and Post-Adjustment Covariate Balance Diagnostics (Austin 2009 / \texttt{{cobalt}} Conventions)}}"
    );
    println!(r"\label{{tab:balance}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"Covariate & Raw SMD & IPW ATE & IPW ATO & EBal ATT & Match ATT & ATO VR & ATO KS \\"
    );
    println!(r"\midrule");

    for row_ato in &bal_ato.rows {
        let name = &row_ato.name;
        let smd_ate = find_smd_row(bal_ate, name).map_or(f64::NAN, |r| r.smd_post);
        let smd_ebal = find_smd_row(bal_ebal, name).map_or(f64::NAN, |r| r.smd_post);
        let smd_match = find_smd_row(bal_match, name).map_or(f64::NAN, |r| r.smd_post);
        let fmt_exact = |v: f64| -> String {
            if v.abs() < 1e-11 {
                "0.0000".to_string()
            } else {
                format!("{v:+.4}")
            }
        };
        println!(
            r"\texttt{{{}}} & {:+.4} & {} & {} & {} & {} & {:.3} & {:.3} \\",
            tex_escape(name),
            row_ato.smd_pre,
            fmt_exact(smd_ate),
            fmt_exact(row_ato.smd_post),
            fmt_exact(smd_ebal),
            fmt_exact(smd_match),
            row_ato.variance_ratio_post,
            row_ato.ks_post
        );
    }

    println!(r"\midrule");
    println!(
        r"Max $|\text{{SMD}}|$ & {:.4} & {:.4} & {:.1e} & {:.1e} & {:.4} & -- & -- \\",
        bal_ato.max_abs_smd_pre,
        bal_ate.max_abs_smd_post,
        bal_ato.max_abs_smd_post,
        bal_ebal.max_abs_smd_post,
        bal_match.max_abs_smd_post
    );
    println!(
        r"Kish ESS ($N_1 / N_0$) & {} / {} & {:.0} / {:.0} & {:.0} / {:.0} & {:.0} / {:.0} & {:.0} / {:.0} & -- & -- \\",
        bal_ato.n_treated,
        bal_ato.n_control,
        bal_ate.ess_treated,
        bal_ate.ess_control,
        bal_ato.ess_treated,
        bal_ato.ess_control,
        bal_ebal.ess_treated,
        bal_ebal.ess_control,
        bal_match.ess_treated,
        bal_match.ess_control
    );
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(r"\begin{{tablenotes}}[flushleft]");
    println!(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} All post-adjustment SMDs use the fixed unweighted pre-adjustment denominator (pooled SD for ATE/ATO, treated SD for ATT). Values reported as \texttt{{0.0000}} have $|\text{{SMD}}| < 10^{{-11}}$ by exact finite-sample balance (Li, Morgan \& Zaslavsky, 2018, Theorem 3; Hainmueller, 2012). ATO VR and ATO KS report post-weighting variance ratio and tie-exact two-sample Kolmogorov-Smirnov statistic."
    );
    println!(r"\end{{tablenotes}}");
    println!(r"\end{{threeparttable}}");
    println!(r"\end{{table}}");
    println!();
}

fn run_optional_real_cms_check() -> Result<(), Box<dyn Error>> {
    let path = Path::new("benchmarks/data/real_cms_hrrp.csv");
    if !path.exists() {
        println!("[Part II-B] Optional real-data check skipped: benchmarks/data/real_cms_hrrp.csv not found.");
        return Ok(());
    }
    let covs = vec![
        "bene_avg_age".to_string(),
        "bene_avg_risk_scre".to_string(),
        "ln_bene_cnt".to_string(),
        "stays_per_bene".to_string(),
        "charge_allowed_ratio".to_string(),
        "ln_avg_los".to_string(),
    ];
    let data = stream_observational_csv(path, "y", "d", &covs, None, true)?;
    let ps = fit_propensity_logistic(&data, &LogisticConfig::default())?;
    let crump_a = crump_optimal_threshold(&ps.propensity_scores)?;

    let ipw_ate = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let ipw_ato = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let aipw_ate = estimate_aipw_from_propensity(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ate,
            ..AipwConfig::default()
        },
    )?;
    let aipw_ato = estimate_aipw_from_propensity(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ato,
            ..AipwConfig::default()
        },
    )?;
    let ebal_att = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            ..EntropyBalanceConfig::default()
        },
    )?;

    let bal_ate = compute_balance(
        &data,
        &ipw_ate.weights.w_treated,
        &ipw_ate.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ate),
            ..BalanceConfig::default()
        },
    )?;
    let bal_ato = compute_balance(
        &data,
        &ipw_ato.weights.w_treated,
        &ipw_ato.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ato),
            ..BalanceConfig::default()
        },
    )?;
    let bal_ebal = compute_balance(
        &data,
        &ebal_att.w_treated,
        &ebal_att.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Att),
            ..BalanceConfig::default()
        },
    )?;

    println!("================================================================================");
    println!("PART II-B: OPTIONAL REAL-DATA CHECK (FY 2024 CMS Medicare SNF Cohort)");
    println!("================================================================================");
    println!(
        "Cohort: N={} (N1={}, N0={}), p={} | PS ROC AUC={:.4}, McFadden R2={:.4}, Crump alpha*={:.4}",
        data.n_obs(),
        data.n_treated(),
        data.n_control(),
        data.n_features(),
        ps.roc_auc,
        ps.mcfadden_r2,
        crump_a
    );
    println!("Pre-adjustment max|SMD| = {:.4}", bal_ate.max_abs_smd_pre);
    println!(
        "{:<18} {:>10} {:>10} {:>12} {:>16}",
        "Estimator", "Estimate", "SE", "Post max|SMD|", "ESS (N1 / N0)"
    );
    println!(
        "{:<18} {:>+10.6} {:>10.6} {:>12.4} {:>7.1} / {:>6.1}",
        "IPW ATE (Hajek)",
        ipw_ate.inference_m_est.estimate,
        ipw_ate.se_m_est,
        bal_ate.max_abs_smd_post,
        bal_ate.ess_treated,
        bal_ate.ess_control
    );
    println!(
        "{:<18} {:>+10.6} {:>10.6} {:>12.2e} {:>7.1} / {:>6.1}",
        "IPW ATO (Overlap)",
        ipw_ato.inference_m_est.estimate,
        ipw_ato.se_m_est,
        bal_ato.max_abs_smd_post,
        bal_ato.ess_treated,
        bal_ato.ess_control
    );
    println!(
        "{:<18} {:>+10.6} {:>10.6} {:>12} {:>7.1} / {:>6.1}",
        "AIPW ATE (EIF)",
        aipw_ate.inference_eif.estimate,
        aipw_ate.se_eif,
        "--",
        aipw_ate.ess_treated,
        aipw_ate.ess_control
    );
    println!(
        "{:<18} {:>+10.6} {:>10.6} {:>12} {:>7.1} / {:>6.1}",
        "AIPW ATO (EIF)",
        aipw_ato.inference_eif.estimate,
        aipw_ato.se_eif,
        "--",
        aipw_ato.ess_treated,
        aipw_ato.ess_control
    );
    println!(
        "{:<18} {:>+10.6} {:>10.6} {:>12.2e} {:>7.1} / {:>6.1}",
        "EBal ATT (M1)",
        ebal_att.inference_m_est.estimate,
        ebal_att.se_m_est,
        bal_ebal.max_abs_smd_post,
        bal_ebal.ess_treated,
        bal_ebal.ess_control
    );
    println!();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let t_total = Instant::now();
    let orig_threads = num_threads();

    println!("================================================================================");
    println!("ipw-rs PhD Empirical Replication & Monte Carlo Finite-Sample Power Study");
    println!(
        "Threads available: {} | Zero external crates | #![forbid(unsafe_code)]",
        orig_threads
    );
    println!("================================================================================\n");

    // -------------------------------------------------------------------------
    // PART I-A: Monte Carlo Finite-Sample Size, Coverage, Bias, RMSE & Power
    // -------------------------------------------------------------------------
    let t_mc = Instant::now();
    set_num_threads(1); // Avoid nested thread oversubscription across replications.

    let sample_sizes = [250usize, 500usize, 1000usize];
    let taus = [0.00_f64, 0.25_f64, 0.50_f64];
    let mc_reps = 500usize;
    let mut mc_cells = Vec::with_capacity(sample_sizes.len() * taus.len());

    println!("================================================================================");
    println!("PART I-A: MONTE CARLO SIZE, COVERAGE, BIAS, RMSE & POWER (R = {mc_reps} / cell)");
    println!("================================================================================");

    for (ni, &n_obs) in sample_sizes.iter().enumerate() {
        for (ti, &tau_true) in taus.iter().enumerate() {
            let cell_seed = MC_SEED.wrapping_add(((ni * 10 + ti) as u64).wrapping_mul(1_000_003));
            let cell = run_mc_cell(n_obs, tau_true, mc_reps, cell_seed, orig_threads);
            let mode = if tau_true == 0.0 { "SIZE" } else { "POWER" };
            println!(
                "\n--- N = {}, tau_0 = {:.2} ({}) | skipped = {} | avg IPW SE_fixed / SE_m_est = {:.4} ---",
                cell.n_obs, cell.tau_true, mode, cell.n_skipped, cell.mean_hir_ratio
            );
            println!(
                "{:<26} {:>8} {:>8} {:>8} {:>7} {:>8} {:>7} {:>7}",
                "Estimator", "Bias", "MC SD", "Mean SE", "SE/SD", "RMSE", "Cov95", "Rej5"
            );
            for s in &cell.summaries {
                let bias_clean = if s.bias.abs() < 5e-5 { 0.0 } else { s.bias };
                println!(
                    "{:<26} {:>+8.4} {:>8.4} {:>8.4} {:>7.3} {:>8.4} {:>7.3} {:>7.3}",
                    s.name, bias_clean, s.mc_sd, s.mean_se, s.se_sd_ratio, s.rmse, s.cov95, s.rej5
                );
            }
            mc_cells.push(cell);
        }
    }
    let mc_elapsed_s = t_mc.elapsed().as_secs_f64();
    println!("\n[Part I-A wall-clock: {mc_elapsed_s:.2}s]\n");

    // -------------------------------------------------------------------------
    // PART I-B: Double Robustness & Misspecification Stress Test
    // -------------------------------------------------------------------------
    let t_dr = Instant::now();
    let dr_n = 1000usize;
    let dr_tau = 0.50_f64;
    let dr_reps = 300usize;

    println!("================================================================================");
    println!(
        "PART I-B: DOUBLE ROBUSTNESS STRESS TEST (N = {dr_n}, tau_0 = {dr_tau:.2}, R = {dr_reps})"
    );
    println!("================================================================================");
    for (ri, regime) in [
        MisspecRegime::BothCorrect,
        MisspecRegime::OutcomeMisspecified,
        MisspecRegime::PsMisspecified,
    ]
    .iter()
    .enumerate()
    {
        let seed = DR_SEED.wrapping_add((ri as u64).wrapping_mul(1_000_003));
        let rows = run_dr_regime(*regime, dr_n, dr_tau, dr_reps, seed, orig_threads);
        println!("\n--- Regime: {} ---", regime.label());
        println!(
            "{:<26} {:>8} {:>8} {:>8} {:>7} {:>8} {:>7} {:>7}",
            "Estimator", "Bias", "MC SD", "Mean SE", "SE/SD", "RMSE", "Cov95", "N_ok"
        );
        for s in &rows {
            println!(
                "{:<26} {:>+8.4} {:>8.4} {:>8.4} {:>7.3} {:>8.4} {:>7.3} {:>7}",
                s.name, s.bias, s.mc_sd, s.mean_se, s.se_sd_ratio, s.rmse, s.cov95, s.n_ok
            );
        }
    }
    let dr_elapsed_s = t_dr.elapsed().as_secs_f64();
    println!("\n[Part I-B wall-clock: {dr_elapsed_s:.2}s]\n");

    // Restore multi-core parallelism for the empirical evaluation & resampling steps.
    set_num_threads(orig_threads);

    // -------------------------------------------------------------------------
    // PART II-A: Worked Empirical-Style Health-Policy Evaluation
    // -------------------------------------------------------------------------
    let t_emp = Instant::now();
    let cohort = generate_policy_cohort(4_000, 40, EMP_SEED)?;
    let data = &cohort.data;

    println!("================================================================================");
    println!("PART II-A: WORKED HEALTH-POLICY EVALUATION (N = 4,000, p = 8, G = 40 HRRs)");
    println!("================================================================================");
    println!(
        "Oracle targets: SATE = {:+.4} | SATT = {:+.4} | SATO = {:+.4}",
        cohort.oracle_sate, cohort.oracle_satt, cohort.oracle_sato
    );
    println!(
        "Sample counts:  N = {} | N1 = {} ({:.1}%) | N0 = {} ({:.1}%)",
        data.n_obs(),
        data.n_treated(),
        100.0 * (data.n_treated() as f64) / (data.n_obs() as f64),
        data.n_control(),
        100.0 * (data.n_control() as f64) / (data.n_obs() as f64)
    );

    // Step 1: Propensity Score & Overlap Audit
    let ps = fit_propensity_logistic(data, &LogisticConfig::default())?;
    let mut ps_sorted = ps.propensity_scores.clone();
    ps_sorted.sort_by(|a, b| a.total_cmp(b));
    let crump_alpha = crump_optimal_threshold(&ps.propensity_scores)?;
    let (_trimmed_sub, retained_idx) =
        trim_to_overlap_subsample(data, &ps.propensity_scores, TrimPolicy::CrumpOptimal)?;
    let retained_pct = 100.0 * (retained_idx.len() as f64) / (data.n_obs() as f64);

    println!("\n[Step 1] Propensity Score & Overlap Audit");
    println!(
        "  ROC AUC = {:.4} | McFadden R2 = {:.4} | Brier = {:.4} | Newton iters = {}",
        ps.roc_auc, ps.mcfadden_r2, ps.brier_score, ps.iterations
    );
    println!(
        "  PS quantiles: min = {:.4} | p01 = {:.4} | p50 = {:.4} | p99 = {:.4} | max = {:.4}",
        ps_sorted[0],
        percentile_sorted(&ps_sorted, 0.01),
        percentile_sorted(&ps_sorted, 0.50),
        percentile_sorted(&ps_sorted, 0.99),
        ps_sorted[ps_sorted.len() - 1]
    );
    println!(
        "  Crump (2009) optimal threshold: alpha* = {:.4} (interval [{:.4}, {:.4}]) | retained = {} / {} ({:.1}%)",
        crump_alpha,
        crump_alpha,
        1.0 - crump_alpha,
        retained_idx.len(),
        data.n_obs(),
        retained_pct
    );

    // Step 2: 8-Specification Causal Suite
    let naive = naive_diff_in_means(data)?;
    let ipw_ate = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let ipw_ate_crump = estimate_ipw(
        data,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            trim_policy: TrimPolicy::CrumpOptimal,
            ..IpwConfig::default()
        },
    )?;
    let ipw_ato = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let aipw_ate = estimate_aipw_from_propensity(
        data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LinearOls,
            ..AipwConfig::default()
        },
    )?;
    let aipw_cf = estimate_aipw(
        data,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LinearOls,
            cross_fit_folds: Some(5),
            cross_fit_seed: EMP_SEED,
            ..AipwConfig::default()
        },
    )?;
    let ebal_att = estimate_entropy_balance(
        data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            ..EntropyBalanceConfig::default()
        },
    )?;
    let match_att = estimate_matching(
        data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            ..MatchingConfig::default()
        },
    )?;

    // Step 3: Balance Diagnostics & Love Plots
    let bal_ate = compute_balance(
        data,
        &ipw_ate.weights.w_treated,
        &ipw_ate.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ate),
            ..BalanceConfig::default()
        },
    )?;
    let bal_ate_crump = compute_balance(
        data,
        &ipw_ate_crump.weights.w_treated,
        &ipw_ate_crump.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ate),
            ..BalanceConfig::default()
        },
    )?;
    let bal_ato = compute_balance(
        data,
        &ipw_ato.weights.w_treated,
        &ipw_ato.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ato),
            ..BalanceConfig::default()
        },
    )?;
    let bal_ebal = compute_balance(
        data,
        &ebal_att.w_treated,
        &ebal_att.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Att),
            ..BalanceConfig::default()
        },
    )?;
    let bal_match = compute_balance(
        data,
        &match_att.implied_w_treated,
        &match_att.implied_w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Att),
            ..BalanceConfig::default()
        },
    )?;

    // Step 4: Cluster-Robust IF, Wild Multiplier Bootstrap, Pairs Bootstrap & Permutation Test
    let cl_ipw_ato = cluster_inference_from_influence(
        ipw_ato.inference_m_est.estimate,
        &ipw_ato.influence_function,
        &cohort.clusters,
        true,
        0.05,
    )?;
    let cl_aipw_ate = cluster_inference_from_influence(
        aipw_ate.inference_eif.estimate,
        &aipw_ate.eif,
        &cohort.clusters,
        true,
        0.05,
    )?;
    let cl_ebal_att = cluster_inference_from_influence(
        ebal_att.inference_m_est.estimate,
        &ebal_att.influence_function,
        &cohort.clusters,
        true,
        0.05,
    )?;
    let cl_ipw_ate = cluster_inference_from_influence(
        ipw_ate.inference_m_est.estimate,
        &ipw_ate.influence_function,
        &cohort.clusters,
        true,
        0.05,
    )?;
    let cl_aipw_cf = cluster_inference_from_influence(
        aipw_cf.inference_eif.estimate,
        &aipw_cf.eif,
        &cohort.clusters,
        true,
        0.05,
    )?;

    let wild_boot = multiplier_bootstrap_influence(
        aipw_ate.inference_eif.estimate,
        &aipw_ate.eif,
        Some(&cohort.clusters),
        1_000,
        EMP_SEED + 101,
        0.05,
    )?;
    let pairs_boot = bootstrap_aipw(
        data,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LinearOls,
            ..AipwConfig::default()
        },
        200,
        EMP_SEED + 202,
    )?;
    let perm_test = permutation_test_aipw(
        data,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LinearOls,
            ..AipwConfig::default()
        },
        200,
        EMP_SEED + 303,
    )?;

    let policy_rows = vec![
        PolicySpecRow {
            label: "1. Unadjusted Diff-in-Means",
            estimand: "Raw",
            estimate: naive.estimate,
            se_iid: naive.se,
            se_cluster: None,
            ci_lower: naive.ci_lower,
            ci_upper: naive.ci_upper,
            p_value: naive.p_value,
            max_abs_smd: Some(bal_ato.max_abs_smd_pre),
            ess_treated: Some(data.n_treated() as f64),
            ess_control: Some(data.n_control() as f64),
        },
        PolicySpecRow {
            label: "2. IPW ATE (Hajek)",
            estimand: "ATE",
            estimate: ipw_ate.inference_m_est.estimate,
            se_iid: ipw_ate.se_m_est,
            se_cluster: Some(cl_ipw_ate.std_error),
            ci_lower: cl_ipw_ate.ci_lower,
            ci_upper: cl_ipw_ate.ci_upper,
            p_value: cl_ipw_ate.p_value,
            max_abs_smd: Some(bal_ate.max_abs_smd_post),
            ess_treated: Some(bal_ate.ess_treated),
            ess_control: Some(bal_ate.ess_control),
        },
        PolicySpecRow {
            label: "3. IPW ATE (Crump Optimal)",
            estimand: "ATE*",
            estimate: ipw_ate_crump.inference_m_est.estimate,
            se_iid: ipw_ate_crump.se_m_est,
            se_cluster: None,
            ci_lower: ipw_ate_crump.inference_m_est.ci_lower,
            ci_upper: ipw_ate_crump.inference_m_est.ci_upper,
            p_value: ipw_ate_crump.inference_m_est.p_value,
            max_abs_smd: Some(bal_ate_crump.max_abs_smd_post),
            ess_treated: Some(bal_ate_crump.ess_treated),
            ess_control: Some(bal_ate_crump.ess_control),
        },
        PolicySpecRow {
            label: "4. IPW ATO (Overlap)",
            estimand: "ATO",
            estimate: ipw_ato.inference_m_est.estimate,
            se_iid: ipw_ato.se_m_est,
            se_cluster: Some(cl_ipw_ato.std_error),
            ci_lower: cl_ipw_ato.ci_lower,
            ci_upper: cl_ipw_ato.ci_upper,
            p_value: cl_ipw_ato.p_value,
            max_abs_smd: Some(bal_ato.max_abs_smd_post),
            ess_treated: Some(bal_ato.ess_treated),
            ess_control: Some(bal_ato.ess_control),
        },
        PolicySpecRow {
            label: "5. AIPW ATE (RRZ 1994)",
            estimand: "ATE",
            estimate: aipw_ate.inference_eif.estimate,
            se_iid: aipw_ate.se_eif,
            se_cluster: Some(cl_aipw_ate.std_error),
            ci_lower: cl_aipw_ate.ci_lower,
            ci_upper: cl_aipw_ate.ci_upper,
            p_value: cl_aipw_ate.p_value,
            max_abs_smd: None,
            ess_treated: Some(aipw_ate.ess_treated),
            ess_control: Some(aipw_ate.ess_control),
        },
        PolicySpecRow {
            label: "6. AIPW ATE (5-Fold CF)",
            estimand: "ATE",
            estimate: aipw_cf.inference_eif.estimate,
            se_iid: aipw_cf.se_eif,
            se_cluster: Some(cl_aipw_cf.std_error),
            ci_lower: cl_aipw_cf.ci_lower,
            ci_upper: cl_aipw_cf.ci_upper,
            p_value: cl_aipw_cf.p_value,
            max_abs_smd: None,
            ess_treated: Some(aipw_cf.ess_treated),
            ess_control: Some(aipw_cf.ess_control),
        },
        PolicySpecRow {
            label: "7. Entropy Balance (M1)",
            estimand: "ATT",
            estimate: ebal_att.inference_m_est.estimate,
            se_iid: ebal_att.se_m_est,
            se_cluster: Some(cl_ebal_att.std_error),
            ci_lower: cl_ebal_att.ci_lower,
            ci_upper: cl_ebal_att.ci_upper,
            p_value: cl_ebal_att.p_value,
            max_abs_smd: Some(bal_ebal.max_abs_smd_post),
            ess_treated: Some(bal_ebal.ess_treated),
            ess_control: Some(bal_ebal.ess_control),
        },
        PolicySpecRow {
            label: "8. Mahal. 1-NN Match (BC)",
            estimand: "ATT",
            estimate: match_att.inference_population.estimate,
            se_iid: match_att.se_ai_population,
            se_cluster: None,
            ci_lower: match_att.inference_population.ci_lower,
            ci_upper: match_att.inference_population.ci_upper,
            p_value: match_att.inference_population.p_value,
            max_abs_smd: Some(bal_match.max_abs_smd_post),
            ess_treated: Some(bal_match.ess_treated),
            ess_control: Some(bal_match.ess_control),
        },
    ];

    println!("\n[Step 2] 8-Specification Causal Suite");
    println!(
        "{:<29} {:>5} {:>9} {:>9} {:>9} {:>10} {:>14}",
        "Specification", "Est.", "Estimate", "SE(iid)", "SE(HRR)", "max|SMD|", "ESS (N1/N0)"
    );
    for r in &policy_rows {
        let se_cl = r
            .se_cluster
            .map_or_else(|| "     --".to_string(), |v| format!("{v:>9.4}"));
        let smd = match r.max_abs_smd {
            Some(v) if v < 1e-10 => format!("{v:>10.2e}"),
            Some(v) => format!("{v:>10.4}"),
            None => "        --".to_string(),
        };
        let ess = match (r.ess_treated, r.ess_control) {
            (Some(e1), Some(e0)) => format!("{e1:>6.0} / {e0:>5.0}"),
            _ => "       --".to_string(),
        };
        println!(
            "{:<29} {:>5} {:>+9.4} {:>9.4} {:>9} {:>10} {:>14}",
            r.label, r.estimand, r.estimate, r.se_iid, se_cl, smd, ess
        );
    }
    println!(
        "  IPW ATE SE_fixed = {:.4} vs SE_m_est = {:.4} | AIPW ATE SE_m_est = {:.4} vs SE_eif = {:.4}",
        ipw_ate.se_fixed_weights,
        ipw_ate.se_m_est,
        aipw_ate.se_m_est.unwrap_or(f64::NAN),
        aipw_ate.se_eif
    );
    println!(
        "  Match ATT uncorr = {:+.4}, bias_corr = {:+.4}, SE_PATT = {:.4}, SE_SATT = {:.4}",
        match_att.estimate_uncorrected,
        match_att.bias_correction,
        match_att.se_ai_population,
        match_att.se_ai_sample
    );

    println!("\n[Step 3] Balance Diagnostics & Love Plots");
    println!(
        "  IPW ATE:   max|SMD| = {:.4}, share<0.10 = {:.1}%, ESS = {:.1} / {:.1}",
        bal_ate.max_abs_smd_post,
        100.0 * bal_ate.share_below_threshold_post,
        bal_ate.ess_treated,
        bal_ate.ess_control
    );
    println!(
        "  IPW ATO:   max|SMD| = {:.2e}, share<0.10 = {:.1}%, ESS = {:.1} / {:.1}",
        bal_ato.max_abs_smd_post,
        100.0 * bal_ato.share_below_threshold_post,
        bal_ato.ess_treated,
        bal_ato.ess_control
    );
    println!(
        "  EBal ATT:  max|SMD| = {:.2e}, share<0.10 = {:.1}%, ESS = {:.1} / {:.1}",
        bal_ebal.max_abs_smd_post,
        100.0 * bal_ebal.share_below_threshold_post,
        bal_ebal.ess_treated,
        bal_ebal.ess_control
    );
    println!(
        "  Match ATT: max|SMD| = {:.4}, share<0.10 = {:.1}%, ESS = {:.1} / {:.1}",
        bal_match.max_abs_smd_post,
        100.0 * bal_match.share_below_threshold_post,
        bal_match.ess_treated,
        bal_match.ess_control
    );
    println!("\nLove Plot — IPW ATO (Overlap Weights):");
    println!("{}", format_love_plot_ascii(&bal_ato, 40));
    println!("\nLove Plot — Bias-Corrected 1-NN Mahalanobis Matching (ATT):");
    println!("{}", format_love_plot_ascii(&bal_match, 40));

    println!(
        "\n[Step 4] Cluster, Wild Bootstrap, Pairs Bootstrap & Randomization Inference (AIPW ATE)"
    );
    println!(
        "  i.i.d. EIF SE              = {:.4} | 95% CI [{:.4}, {:.4}]",
        aipw_ate.se_eif, aipw_ate.inference_eif.ci_lower, aipw_ate.inference_eif.ci_upper
    );
    println!(
        "  Cluster IF SE (G = 40 HRR) = {:.4} | 95% CI [{:.4}, {:.4}] | ratio CL/iid = {:.2}x",
        cl_aipw_ate.std_error,
        cl_aipw_ate.ci_lower,
        cl_aipw_ate.ci_upper,
        cl_aipw_ate.std_error / aipw_ate.se_eif
    );
    println!(
        "  Cluster Wild Boot (B=1000) = {:.4} | pct CI [{:.4}, {:.4}] | p = {:.4}",
        wild_boot.bootstrap_se,
        wild_boot.percentile_ci_lower,
        wild_boot.percentile_ci_upper,
        wild_boot.empirical_p_value
    );
    println!(
        "  Strat. Pairs Boot (B=200)  = {:.4} | pct CI [{:.4}, {:.4}] | p = {:.4}",
        pairs_boot.bootstrap_se,
        pairs_boot.percentile_ci_lower,
        pairs_boot.percentile_ci_upper,
        pairs_boot.empirical_p_value
    );
    println!(
        "  Fisher Perm. Test (B=200)  = null SD {:.4} | z = {:.2} | p = {:.4}",
        perm_test.null_sd, perm_test.randomization_z, perm_test.two_sided_p_value
    );
    let emp_elapsed_s = t_emp.elapsed().as_secs_f64();
    println!("\n[Part II-A wall-clock: {emp_elapsed_s:.2}s]\n");

    // -------------------------------------------------------------------------
    // PART II-B: Optional Real-Data Empirical Check
    // -------------------------------------------------------------------------
    run_optional_real_cms_check()?;

    // -------------------------------------------------------------------------
    // PART III: Publication-Ready LaTeX Tables
    // -------------------------------------------------------------------------
    println!("================================================================================");
    println!("PART III: PUBLICATION-READY LATEX TABLES (booktabs + threeparttable)");
    println!("================================================================================\n");
    print_latex_table1(&mc_cells);
    print_latex_table2(&policy_rows, &cohort);
    print_latex_table3(&bal_ate, &bal_ato, &bal_ebal, &bal_match);

    println!(
        "Done in {:.2}s total (Part I-A {:.2}s, Part I-B {:.2}s, Part II-A {:.2}s).",
        t_total.elapsed().as_secs_f64(),
        mc_elapsed_s,
        dr_elapsed_s,
        emp_elapsed_s
    );
    Ok(())
}
