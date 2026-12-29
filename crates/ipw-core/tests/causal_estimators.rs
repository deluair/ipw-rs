//! Comprehensive mathematical verification and end-to-end integration tests for `ipw-core`.

use std::path::PathBuf;

use ipw_core::io::{stream_observational_csv, CsvTable, JsonValue, StreamingCsvReader};
use ipw_core::linalg::{
    bfgs_minimize, cholesky_decompose, cholesky_inverse, cholesky_solve, independent_columns_qr,
    lu_inverse, lu_solve, neumaier_sum, qr_ols, sample_covariance, symmetric_jacobi_eigen,
    weighted_gram, CsrMatrix, Matrix,
};
use ipw_core::stats::{
    bivariate_normal_cdf, chi2_cdf, chi2_quantile, erfc, f_cdf, f_quantile, kish_ess, ln_gamma,
    normal_cdf, normal_quantile, roc_auc, student_t_cdf, student_t_quantile,
};
use ipw_core::{
    bootstrap_aipw, bootstrap_entropy_balance, bootstrap_ipw, cluster_covariance_logistic,
    cluster_se_from_influence, compute_balance, crump_optimal_threshold, estimate_aipw,
    estimate_entropy_balance, estimate_ipw, estimate_matching, fit_propensity_logistic,
    format_love_plot_ascii, generate_synthetic_cohort, multiplier_bootstrap_influence,
    permutation_test_aipw, permutation_test_ipw, solve_entropy_dual, stratified_kfold_indices,
    trim_to_overlap_subsample, AipwConfig, BalanceConfig, BiasAdjustWeighting, DistanceMetric,
    EntropyBalanceConfig, Estimand, IpwConfig, IpwError, IpwNormalization, LogisticConfig,
    MatchingConfig, MomentOrder, ObservationalData, OutcomeModelSpec, SmdDenominator,
    SyntheticDgpConfig, TrimPolicy, Xoshiro256PlusPlus, Xoshiro256StarStar,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn test_linalg_factorizations_and_parallel_gram() -> TestResult {
    // SPD 4x4 matrix
    let a = Matrix::from_vec(
        4,
        4,
        vec![
            10.0, 2.0, -1.0, 0.5, //
            2.0, 8.0, 1.5, -0.5, //
            -1.0, 1.5, 6.0, 1.0, //
            0.5, -0.5, 1.0, 5.0,
        ],
    )?;
    let l = cholesky_decompose(&a)?;
    let recon = l.matmul(&l.transpose())?;
    for i in 0..4 {
        for j in 0..4 {
            assert_close(recon.get(i, j)?, a.get(i, j)?, 1e-13, "Cholesky L L^T");
        }
    }

    let b = vec![1.0, -2.0, 3.5, 0.25];
    let x_chol = cholesky_solve(&a, &b)?;
    let x_lu = lu_solve(&a, &b)?;
    let ax = a.matvec(&x_chol)?;
    for i in 0..4 {
        assert_close(ax[i], b[i], 1e-13, "Cholesky Ax=b");
        assert_close(x_chol[i], x_lu[i], 1e-13, "Cholesky vs LU");
    }

    let inv_chol = cholesky_inverse(&a)?;
    let inv_lu = lu_inverse(&a)?;
    let prod = a.matmul(&inv_chol)?;
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j)?, expected, 1e-13, "A * A^-1");
            assert_close(
                inv_chol.get(i, j)?,
                inv_lu.get(i, j)?,
                1e-13,
                "inv_chol vs inv_lu",
            );
        }
    }

    // Jacobi eigensolver: A V = V diag(lambda) and V^T V = I
    let (evals, evecs) = symmetric_jacobi_eigen(&a, 100)?;
    let av = a.matmul(&evecs)?;
    let vtv = evecs.transpose().matmul(&evecs)?;
    for (j, &ev) in evals.iter().enumerate().take(4) {
        for i in 0..4 {
            assert_close(
                av.get(i, j)?,
                ev * evecs.get(i, j)?,
                1e-12,
                "Jacobi A v = lambda v",
            );
            let expected_orth = if i == j { 1.0 } else { 0.0 };
            assert_close(vtv.get(i, j)?, expected_orth, 1e-12, "Jacobi orthogonality");
        }
    }

    // QR OLS exact recovery (unweighted and weighted)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let n = 500;
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let true_beta = [1.5, -2.25, 0.75];
    for _ in 0..n {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        x_data.push(1.0);
        x_data.push(x1);
        x_data.push(x2);
        y.push(true_beta[0] + true_beta[1] * x1 + true_beta[2] * x2);
        w.push(0.5 + rng.next_f64() * 2.0);
    }
    let xm = Matrix::from_vec(n, 3, x_data)?;
    let b_ols = qr_ols(&xm, &y, None)?;
    let b_wls = qr_ols(&xm, &y, Some(&w))?;
    for j in 0..3 {
        assert_close(b_ols[j], true_beta[j], 1e-12, "QR OLS exact");
        assert_close(b_wls[j], true_beta[j], 1e-12, "QR WLS exact");
    }

    // Pivoted QR collinearity pruning: [x1, x2, 2*x1 - 3*x2, bin, bin^2] -> rank 3
    let mut col_data = Vec::with_capacity(100 * 5);
    for i in 0..100 {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let bin = if i % 2 == 0 { 1.0 } else { 0.0 };
        col_data.extend_from_slice(&[x1, x2, 2.0 * x1 - 3.0 * x2, bin, bin * bin]);
    }
    let cm = Matrix::from_vec(100, 5, col_data)?;
    let indep = independent_columns_qr(&cm, 1e-11)?;
    assert_eq!(indep.len(), 3, "expected 3 linearly independent columns");

    // Multi-threaded weighted_gram (N=6000 > 4096 threshold) vs direct loop
    let n_big = 6000;
    let k = 5;
    let mut big_data = Vec::with_capacity(n_big * k);
    let mut big_w = Vec::with_capacity(n_big);
    for _ in 0..n_big {
        for _ in 0..k {
            big_data.push(rng.next_standard_normal());
        }
        big_w.push(0.1 + rng.next_f64());
    }
    let big_m = Matrix::from_vec(n_big, k, big_data)?;
    let gram = weighted_gram(&big_m, &big_w)?;
    for a_i in 0..k {
        for b_i in 0..k {
            let mut exact = 0.0;
            for (r, &wr) in big_w.iter().enumerate().take(n_big) {
                exact += wr * big_m.get(r, a_i)? * big_m.get(r, b_i)?;
            }
            assert_close(gram.get(a_i, b_i)?, exact, 1e-10, "parallel weighted_gram");
        }
    }

    // Sparse CSR matrix matvec & transpose_matvec parity with dense Matrix
    let dense_sp = Matrix::from_vec(
        3,
        4,
        vec![
            2.5, 0.0, -1.0, 0.0, //
            0.0, 0.0, 3.25, 4.0, //
            -0.5, 1.75, 0.0, 2.0,
        ],
    )?;
    let csr = CsrMatrix::from_dense(&dense_sp, 0.0)?;
    assert_eq!(csr.nnz(), 7);
    let vx = [1.2, -0.8, 2.0, 0.5];
    let vy = [-1.5, 2.25, 0.75];
    let sp_mv = csr.matvec(&vx)?;
    let dn_mv = dense_sp.matvec(&vx)?;
    for i in 0..3 {
        assert_close(sp_mv[i], dn_mv[i], 1e-15, "CsrMatrix::matvec");
    }
    let sp_tmv = csr.transpose_matvec(&vy)?;
    let dn_tmv = dense_sp.transpose().matvec(&vy)?;
    for j in 0..4 {
        assert_close(sp_tmv[j], dn_tmv[j], 1e-15, "CsrMatrix::transpose_matvec");
    }

    // BFGS smooth optimization on Rosenbrock + quadratic bowl to < 1e-12
    let bfgs = bfgs_minimize(
        &[-1.2, 1.0],
        |x| {
            let u = 1.0 - x[0];
            let v = x[1] - x[0] * x[0];
            let f = u * u + 100.0 * v * v;
            let g0 = -2.0 * u - 400.0 * x[0] * v;
            let g1 = 200.0 * v;
            Ok((f, vec![g0, g1]))
        },
        1e-12,
        300,
    )?;
    assert_close(bfgs.x[0], 1.0, 1e-11, "BFGS Rosenbrock x0");
    assert_close(bfgs.x[1], 1.0, 1e-11, "BFGS Rosenbrock x1");

    // Sample covariance
    let cov = sample_covariance(&big_m)?;
    assert_eq!(cov.nrows(), k);
    assert_eq!(cov.ncols(), k);
    for j in 0..k {
        assert!(cov.get(j, j)? > 0.8 && cov.get(j, j)? < 1.2);
    }
    Ok(())
}

#[test]
fn test_special_functions_and_rng_precision() -> TestResult {
    // High-precision Cody (1969) erfc reference checks (verified against math.erfc)
    let erfc_cases = [
        (0.0_f64, 1.0_f64),
        (0.1, 8.875_370_839_817_15e-1),
        (0.25, 7.236_736_098_317_631e-1),
        (0.46875, 5.073_865_267_820_62e-1),
        (0.5, 4.795_001_221_869_535e-1),
        (1.0, 1.572_992_070_502_851_3e-1),
        (2.0, 4.677_734_981_047_265e-3),
        (3.5, 7.430_983_723_414_128e-7),
        (4.0, 1.541_725_790_028_002e-8),
        (4.5, 1.966_160_441_542_887_3e-10),
        (-1.0, 1.842_700_792_949_715),
    ];
    for &(x, ref_val) in &erfc_cases {
        let got = erfc(x);
        let rel = (got - ref_val).abs() / ref_val.abs().max(1e-30);
        assert!(
            rel < 1e-14,
            "erfc({x}): got={got:.16e}, ref={ref_val:.16e}, rel={rel:.3e}"
        );
    }

    // Normal quantile round-trip across wide probability range
    for &p in &[
        1e-10,
        1e-6,
        0.001,
        0.025,
        0.5,
        0.975,
        0.999,
        1.0 - 1e-6,
        1.0 - 1e-10,
    ] {
        let z = normal_quantile(p)?;
        let p_back = normal_cdf(z);
        assert_close(p_back, p, 1e-13, "normal_cdf(normal_quantile(p))");
    }
    assert_close(
        normal_quantile(0.975)?,
        1.959_963_984_540_054,
        1e-13,
        "z_0.975",
    );

    // Gamma, chi2, Student-t checks
    assert_close(ln_gamma(5.0)?, (24.0_f64).ln(), 1e-13, "ln_gamma(5)=ln(24)");
    assert_close(
        ln_gamma(0.5)?,
        0.5 * std::f64::consts::PI.ln(),
        1e-13,
        "ln_gamma(0.5)",
    );
    // chi2(df=2) CDF is 1 - exp(-x/2)
    assert_close(
        chi2_cdf(3.0, 2.0)?,
        1.0 - (-1.5_f64).exp(),
        1e-13,
        "chi2(2) exact",
    );
    // Student-t(df=1) is Cauchy: CDF(1) = 0.75
    assert_close(student_t_cdf(1.0, 1.0)?, 0.75, 1e-13, "Cauchy CDF(1)=0.75");

    // Chi2, Student-t, F quantiles round-trip to < 1e-13
    for &p in &[0.01, 0.05, 0.25, 0.50, 0.90, 0.95, 0.99] {
        let q_chi = chi2_quantile(p, 7.0)?;
        assert_close(chi2_cdf(q_chi, 7.0)?, p, 1e-13, "chi2_quantile roundtrip");
        let q_t = student_t_quantile(p, 12.0)?;
        assert_close(
            student_t_cdf(q_t, 12.0)?,
            p,
            1e-13,
            "student_t_quantile roundtrip",
        );
        let q_f = f_quantile(p, 5.0, 18.0)?;
        assert_close(f_cdf(q_f, 5.0, 18.0)?, p, 1e-13, "f_quantile roundtrip");
    }

    // Bivariate normal CDF exact identities:
    // Phi_2(0, 0; rho) = 1/4 + asin(rho) / (2 * pi) (Sheppard's theorem)
    for &rho in &[-0.8_f64, -0.35, 0.0, 0.5, 0.9] {
        let exact = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        assert_close(
            bivariate_normal_cdf(0.0, 0.0, rho)?,
            exact,
            1e-14,
            "Sheppard bivariate normal identity",
        );
    }

    // Xoshiro256StarStar & Dirichlet simplex sampler
    let mut rng_ss = Xoshiro256StarStar::seed_from_u64(20_261_229);
    let mut rng_ss2 = Xoshiro256StarStar::seed_from_u64(20_261_229);
    for _ in 0..16 {
        assert_eq!(rng_ss.next_u64(), rng_ss2.next_u64());
    }
    let dir = rng_ss.next_dirichlet(&[2.0, 3.0, 5.0])?;
    assert_eq!(dir.len(), 3);
    assert_close(neumaier_sum(&dir), 1.0, 1e-15, "Dirichlet simplex sum=1");

    // ROC AUC with ties: d=[0,0,1,1], scores=[0.1, 0.5, 0.5, 0.9] -> 3.5/4 = 0.875
    let auc = roc_auc(&[0, 0, 1, 1], &[0.1, 0.5, 0.5, 0.9])?;
    assert_close(auc, 0.875, 1e-15, "ROC AUC with ties");

    // Stratified k-fold balance
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 300,
        n_features: 6,
        seed: 7,
        ..SyntheticDgpConfig::default()
    })?;
    let folds = stratified_kfold_indices(cohort.data.d(), 5, 99)?;
    let mut t_per_fold = [0usize; 5];
    let mut c_per_fold = [0usize; 5];
    for (i, &f) in folds.iter().enumerate() {
        if cohort.data.d()[i] == 1 {
            t_per_fold[f] += 1;
        } else {
            c_per_fold[f] += 1;
        }
    }
    let t_min = t_per_fold.iter().copied().min().unwrap_or(0);
    let t_max = t_per_fold.iter().copied().max().unwrap_or(0);
    let c_min = c_per_fold.iter().copied().min().unwrap_or(0);
    let c_max = c_per_fold.iter().copied().max().unwrap_or(0);
    assert!(t_max - t_min <= 1 && c_max - c_min <= 1);

    // RNG distribution moments (Gamma, Beta, Student-t)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
    let mut g_sum = 0.0;
    let mut b_sum = 0.0;
    let mut t_sum = 0.0;
    for _ in 0..10_000 {
        g_sum += rng.next_gamma(2.5, 2.0)?; // mean = 5.0
        b_sum += rng.next_beta(2.0, 6.0)?; // mean = 0.25
        t_sum += rng.next_student_t(10.0)?; // mean = 0.0
    }
    assert!((g_sum / 10_000.0 - 5.0).abs() < 0.15);
    assert!((b_sum / 10_000.0 - 0.25).abs() < 0.02);
    assert!((t_sum / 10_000.0).abs() < 0.05);
    Ok(())
}

#[test]
fn test_propensity_mle_separation_and_crump() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 2_000,
        n_features: 8,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    assert!(ps.grad_inf_norm < 1e-11, "score norm={}", ps.grad_inf_norm);
    assert!(ps.log_likelihood > ps.null_log_likelihood);
    assert!(ps.roc_auc > 0.60 && ps.roc_auc < 0.99);
    assert!(ps.mcfadden_r2 > 0.0 && ps.mcfadden_r2 < 1.0);

    // Verify Crump (2009) exact fixed-point identity: gamma* = 2 * E_N[g | g <= gamma*]
    let mut e_skew = ps.propensity_scores.clone();
    // Inject a few extreme scores to trigger nontrivial trimming
    e_skew[0] = 0.002;
    e_skew[1] = 0.998;
    e_skew[2] = 0.005;
    let alpha_star = crump_optimal_threshold(&e_skew)?;
    assert!(alpha_star > 0.01 && alpha_star < 0.25);
    let gamma_star = 1.0 / (alpha_star * (1.0 - alpha_star));
    let retained_g: Vec<f64> = e_skew
        .iter()
        .map(|&e| 1.0 / (e * (1.0 - e)))
        .filter(|&g| g <= gamma_star + 1e-12)
        .collect();
    let mean_g = neumaier_sum(&retained_g) / (retained_g.len() as f64);
    assert_close(
        gamma_star,
        2.0 * mean_g,
        1e-10,
        "Crump fixed-point identity",
    );

    // Verify quasi-complete separation detection when unregularized
    let mut x_sep = Vec::new();
    let mut d_sep = Vec::new();
    let mut y_sep = Vec::new();
    for i in 0..40 {
        let v = (i as f64) - 19.5;
        x_sep.push(v);
        d_sep.push(if v > 0.0 { 1 } else { 0 });
        y_sep.push(v);
    }
    let sep_data =
        ObservationalData::new(y_sep, d_sep, Matrix::from_vec(40, 1, x_sep)?, None, None)?;
    let sep_res = fit_propensity_logistic(&sep_data, &LogisticConfig::default());
    assert!(
        matches!(sep_res, Err(IpwError::QuasiCompleteSeparation { .. })),
        "expected QuasiCompleteSeparation, got {sep_res:?}"
    );
    // Ridge penalty stabilizes separated data cleanly
    let ridge_res = fit_propensity_logistic(
        &sep_data,
        &LogisticConfig {
            ridge_lambda: 1.0,
            ..LogisticConfig::default()
        },
    )?;
    assert!(ridge_res.grad_inf_norm < 1e-11);

    // Dummy-variable quasi-complete separation (all X=1 have D=1, while X=0 has mixed D=0 and D=1,
    // so log-likelihood converges to a strictly negative finite limit < -1.0 while beta_1 -> +inf)
    let mut x_qsep = Vec::new();
    let mut d_qsep = Vec::new();
    let mut y_qsep = Vec::new();
    for i in 0..30 {
        if i < 10 {
            x_qsep.push(1.0);
            d_qsep.push(1);
        } else {
            x_qsep.push(0.0);
            d_qsep.push(if i % 2 == 0 { 1 } else { 0 });
        }
        y_qsep.push(i as f64);
    }
    let qsep_data =
        ObservationalData::new(y_qsep, d_qsep, Matrix::from_vec(30, 1, x_qsep)?, None, None)?;
    let qsep_res = fit_propensity_logistic(&qsep_data, &LogisticConfig::default());
    assert!(
        matches!(qsep_res, Err(IpwError::QuasiCompleteSeparation { .. })),
        "expected dummy QuasiCompleteSeparation, got {qsep_res:?}"
    );

    // Overlap subsample extraction via CrumpOptimal
    let (sub_obs, sub_idx) =
        trim_to_overlap_subsample(&cohort.data, &e_skew, TrimPolicy::CrumpOptimal)?;
    assert_eq!(sub_obs.n_obs(), sub_idx.len());
    assert!(sub_obs.n_obs() < cohort.data.n_obs());
    Ok(())
}

#[test]
fn test_ipw_all_estimands_ato_exact_balance_and_m_estimation() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 2_000,
        n_features: 8,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    for &estimand in &[Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        for &norm in &[IpwNormalization::Hajek, IpwNormalization::HorvitzThompson] {
            let cfg = IpwConfig {
                estimand,
                normalization: norm,
                ..IpwConfig::default()
            };
            let est = estimate_ipw(&cohort.data, &cfg)?;
            let mean_if = neumaier_sum(&est.influence_function) / (cohort.data.n_obs() as f64);
            assert_close(
                mean_if,
                0.0,
                1e-11,
                &format!("IPW mean(phi)=0 ({estimand:?}, {norm:?})"),
            );
            assert!(est.se_m_est > 0.0 && est.se_fixed_weights > 0.0);

            // Hirano-Imbens-Ridder (2003): estimating PS does not increase asymptotic variance
            // on well-specified ATE/ATO
            if matches!(estimand, Estimand::Ate | Estimand::Ato) {
                assert!(
                    est.se_m_est <= est.se_fixed_weights * 1.01,
                    "expected SE_m_est ({}) <= SE_fixed ({}) for {estimand:?} {norm:?}",
                    est.se_m_est,
                    est.se_fixed_weights
                );
            }
        }
    }

    // Li, Morgan & Zaslavsky (2018) Theorem 3: exact finite-sample covariate balance for logistic ATO!
    let ato = estimate_ipw(
        &cohort.data,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;
    let bal_ato = compute_balance(
        &cohort.data,
        &ato.weights.w_treated,
        &ato.weights.w_control,
        &BalanceConfig::default(),
    )?;
    assert!(
        bal_ato.max_abs_smd_post < 1e-12,
        "LMZ (2018) Theorem 3 exact ATO balance violated: max |SMD| = {:.3e}",
        bal_ato.max_abs_smd_post
    );
    assert!(
        (ato.inference_m_est.estimate - cohort.oracle_sato).abs() < 0.25,
        "ATO estimate {} far from oracle {}",
        ato.inference_m_est.estimate,
        cohort.oracle_sato
    );

    // Trimming policies work cleanly
    for &trim in &[
        TrimPolicy::Clip {
            min: 0.05,
            max: 0.95,
        },
        TrimPolicy::Drop {
            min: 0.05,
            max: 0.95,
        },
        TrimPolicy::CrumpOptimal,
    ] {
        let est = estimate_ipw(
            &cohort.data,
            &IpwConfig {
                estimand: Estimand::Ate,
                trim_policy: trim,
                ..IpwConfig::default()
            },
        )?;
        assert!(est.inference_m_est.estimate.is_finite());
        assert!(est.se_m_est > 0.0);
    }
    Ok(())
}

#[test]
fn test_aipw_all_estimands_cross_fitting_and_binary_outcome() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 2_000,
        n_features: 8,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    for &estimand in &[Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        for &normalize_weights in &[false, true] {
            let cfg = AipwConfig {
                estimand,
                normalize_weights,
                ..AipwConfig::default()
            };
            let est = estimate_aipw(&cohort.data, &cfg)?;
            let mean_eif = neumaier_sum(&est.eif) / (cohort.data.n_obs() as f64);
            assert_close(
                mean_eif,
                0.0,
                1e-11,
                &format!("AIPW mean(EIF)=0 ({estimand:?}, norm={normalize_weights})"),
            );
            let se_m = est.se_m_est.ok_or("missing full-sample se_m_est")?;
            // Under correct specification, EIF SE and stacked M-est SE agree closely
            let ratio = se_m / est.se_eif;
            assert!(
                ratio > 0.90 && ratio < 1.10,
                "AIPW SE ratio se_m/se_eif={ratio:.4} for {estimand:?}"
            );
        }
    }

    // Check close recovery of oracle SATE, SATT, SATO
    let aipw_ate = estimate_aipw(&cohort.data, &AipwConfig::default())?;
    assert!((aipw_ate.inference_eif.estimate - cohort.oracle_sate).abs() < 0.2);

    let aipw_att = estimate_aipw(
        &cohort.data,
        &AipwConfig {
            estimand: Estimand::Att,
            ..AipwConfig::default()
        },
    )?;
    assert!((aipw_att.inference_eif.estimate - cohort.oracle_satt).abs() < 0.25);

    // Cross-fitted 5-fold AIPW
    let aipw_cf = estimate_aipw(
        &cohort.data,
        &AipwConfig {
            estimand: Estimand::Ate,
            cross_fit_folds: Some(5),
            ..AipwConfig::default()
        },
    )?;
    assert!(aipw_cf.cross_fitted);
    assert_eq!(aipw_cf.n_folds, Some(5));
    assert!(aipw_cf.se_m_est.is_none());
    assert!((aipw_cf.inference_eif.estimate - cohort.oracle_sate).abs() < 0.25);

    // Binary outcome logistic AIPW
    let y_bin: Vec<f64> = cohort
        .data
        .y()
        .iter()
        .map(|&v| if v > 2.5 { 1.0 } else { 0.0 })
        .collect();
    let bin_data = ObservationalData::new(
        y_bin,
        cohort.data.d().to_vec(),
        cohort.data.x().clone(),
        None,
        None,
    )?;
    let bin_est = estimate_aipw(
        &bin_data,
        &AipwConfig {
            estimand: Estimand::Ate,
            outcome_model: OutcomeModelSpec::LogisticMle,
            ..AipwConfig::default()
        },
    )?;
    assert!(bin_est.mu1 > 0.0 && bin_est.mu1 < 1.0);
    assert!(bin_est.mu0 > 0.0 && bin_est.mu0 < 1.0);
    assert!(bin_est.se_eif > 0.0 && bin_est.se_m_est.is_some());
    Ok(())
}

#[test]
fn test_entropy_balancing_exact_moments_and_infeasibility() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 1_500,
        n_features: 8,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    // ATT, ATE, ATC with First and Second moments (cohort has binary covariates -> auto-pruned!)
    for &estimand in &[Estimand::Att, Estimand::Ate, Estimand::Atc] {
        for &moment_order in &[MomentOrder::First, MomentOrder::Second] {
            let cfg = EntropyBalanceConfig {
                estimand,
                moment_order,
                ..EntropyBalanceConfig::default()
            };
            let est = estimate_entropy_balance(&cohort.data, &cfg)?;

            // Balance diagnostics: post |SMD| must be < 1e-11
            let bal = compute_balance(
                &cohort.data,
                &est.w_treated,
                &est.w_control,
                &BalanceConfig {
                    denominator: SmdDenominator::for_estimand(estimand),
                    ..BalanceConfig::default()
                },
            )?;
            assert!(
                bal.max_abs_smd_post < 1e-11,
                "ebal ({estimand:?}, {moment_order:?}) post |SMD| = {:.3e}",
                bal.max_abs_smd_post
            );

            // Second-moment variance ratio must be ~1.0 (modulo tiny 1/(1-sum w^2) finite-sample factor)
            if moment_order == MomentOrder::Second {
                for row in &bal.rows {
                    assert!(
                        (row.variance_ratio_post - 1.0).abs() < 0.02,
                        "ebal 2nd moment VR for {} = {}",
                        row.name,
                        row.variance_ratio_post
                    );
                }
            }

            // Zhao & Percival (2017) influence function must have zero mean
            let mean_phi = neumaier_sum(&est.influence_function) / (cohort.data.n_obs() as f64);
            assert_close(
                mean_phi,
                0.0,
                1e-11,
                &format!("ebal ZP(2017) mean(phi)=0 ({estimand:?}, {moment_order:?})"),
            );
            assert!(est.se_m_est > 0.0 && est.se_fixed_weights > 0.0);
        }
    }

    // Verify KL divergence identity directly on dual solve
    let ctrl_c = Matrix::from_vec(6, 1, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    let dual = solve_entropy_dual(&ctrl_c, &[3.5], None, &EntropyBalanceConfig::default())?;
    let mut kl_direct = 0.0;
    let q = 1.0 / 6.0;
    for &w in &dual.weights {
        kl_direct += w * (w / q).ln();
    }
    assert_close(dual.kl_divergence, kl_direct, 1e-13, "KL divergence exact");
    assert_close(kish_ess(&dual.weights)?, dual.ess, 1e-13, "dual ESS");

    // Out-of-convex-hull target must return ConvexHullInfeasible
    let infeas = solve_entropy_dual(&ctrl_c, &[6.0], None, &EntropyBalanceConfig::default());
    assert!(
        matches!(infeas, Err(IpwError::ConvexHullInfeasible { .. })),
        "expected ConvexHullInfeasible, got {infeas:?}"
    );

    // Non-uniform survey base_weights across ATT, ATC, and ATE must satisfy exact zero-mean IF
    let mut bw_rng = Xoshiro256StarStar::seed_from_u64(777);
    let base_w: Vec<f64> = (0..cohort.data.n_obs())
        .map(|_| 0.5 + 2.5 * bw_rng.next_f64())
        .collect();
    let weighted_obs = ObservationalData::new(
        cohort.data.y().to_vec(),
        cohort.data.d().to_vec(),
        cohort.data.x().clone(),
        Some(cohort.data.feature_names().to_vec()),
        Some(base_w),
    )?;
    for &estimand in &[Estimand::Att, Estimand::Atc, Estimand::Ate] {
        let est_bw = estimate_entropy_balance(
            &weighted_obs,
            &EntropyBalanceConfig {
                estimand,
                ..EntropyBalanceConfig::default()
            },
        )?;
        let mean_phi_bw = neumaier_sum(&est_bw.influence_function) / (weighted_obs.n_obs() as f64);
        assert_close(
            mean_phi_bw,
            0.0,
            1e-11,
            &format!("weighted base_weights ebal mean(phi)=0 ({estimand:?})"),
        );
    }
    Ok(())
}

#[test]
fn test_abadie_imbens_matching_exact_ties_and_bias_correction() -> TestResult {
    // Small hand-verifiable dataset with exact distance ties!
    // Treated: x = [1.0, 3.0], y = [10.0, 14.0]
    // Control: x = [0.0, 2.0, 2.0, 4.0], y = [2.0, 4.0, 6.0, 8.0]
    // For ATT, M=1, Euclidean:
    //   Treated 0 (x=1) has exact distance-1 ties with controls 0 (x=0), 1 (x=2), 2 (x=2) -> |J|=3, mean_y = (2+4+6)/3 = 4.0, tau_0 = 6.0
    //   Treated 1 (x=3) has exact distance-1 ties with controls 1 (x=2), 2 (x=2), 3 (x=4) -> |J|=3, mean_y = (4+6+8)/3 = 6.0, tau_1 = 8.0
    //   ATT_uncorrected = (6 + 8)/2 = 7.0
    //   Match counts K_M on controls: c0 = 1/3, c1 = 2/3, c2 = 2/3, c3 = 1/3 (sum = 2 = N1)
    //   K_M^(2) on controls: c0 = 1/9, c1 = 2/9, c2 = 2/9, c3 = 1/9
    let data = ObservationalData::new(
        vec![10.0, 14.0, 2.0, 4.0, 6.0, 8.0],
        vec![1, 1, 0, 0, 0, 0],
        Matrix::from_vec(6, 1, vec![1.0, 3.0, 0.0, 2.0, 2.0, 4.0])?,
        None,
        None,
    )?;
    let res = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Euclidean,
            n_matches: 1,
            variance_matches: 1,
            bias_adjust: BiasAdjustWeighting::None,
            ..MatchingConfig::default()
        },
    )?;
    assert_close(res.estimate_uncorrected, 7.0, 1e-13, "exact tie ATT");
    assert_close(res.match_counts[2], 1.0 / 3.0, 1e-13, "K_M(c0)");
    assert_close(res.match_counts[3], 2.0 / 3.0, 1e-13, "K_M(c1)");
    assert_close(res.match_counts[4], 2.0 / 3.0, 1e-13, "K_M(c2)");
    assert_close(res.match_counts[5], 1.0 / 3.0, 1e-13, "K_M(c3)");
    assert_close(res.match_counts_sq[3], 2.0 / 9.0, 1e-13, "K_M^(2)(c1)");

    // Larger synthetic cohort across metrics, estimands, and bias adjustments
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 800,
        n_features: 6,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    for &metric in &[
        DistanceMetric::Mahalanobis,
        DistanceMetric::InverseVariance,
        DistanceMetric::Euclidean,
        DistanceMetric::PropensityScore,
        DistanceMetric::PropensityLogit,
    ] {
        for &estimand in &[Estimand::Att, Estimand::Ate, Estimand::Atc] {
            let est = estimate_matching(
                &cohort.data,
                &MatchingConfig {
                    estimand,
                    metric,
                    n_matches: 3,
                    variance_matches: 2,
                    bias_adjust: BiasAdjustWeighting::UnweightedArm,
                    ..MatchingConfig::default()
                },
            )?;
            assert!(est.se_ai_population > 0.0 && est.se_ai_sample > 0.0);
            if matches!(
                metric,
                DistanceMetric::PropensityScore | DistanceMetric::PropensityLogit
            ) {
                let se16 = est.se_ai_2016_ps.ok_or("expected se_ai_2016_ps")?;
                assert!(se16.is_finite() && se16 >= 0.0);
                if estimand == Estimand::Ate {
                    assert!(
                        se16 <= est.se_ai_population + 1e-12,
                        "AI(2016) ATE PS SE must not exceed known-PS PATE SE"
                    );
                }
            }
            // Exact match-count accounting identities
            let sum_c: f64 = cohort
                .data
                .d()
                .iter()
                .enumerate()
                .filter(|&(_, &di)| di == 0)
                .map(|(i, _)| est.match_counts[i])
                .sum();
            let sum_t: f64 = cohort
                .data
                .d()
                .iter()
                .enumerate()
                .filter(|&(_, &di)| di == 1)
                .map(|(i, _)| est.match_counts[i])
                .sum();
            match estimand {
                Estimand::Att => {
                    assert_close(sum_c, cohort.data.n_treated() as f64, 1e-10, "ATT sum K_M")
                }
                Estimand::Atc => {
                    assert_close(sum_t, cohort.data.n_control() as f64, 1e-10, "ATC sum K_M")
                }
                Estimand::Ate => {
                    assert_close(
                        sum_c,
                        cohort.data.n_treated() as f64,
                        1e-10,
                        "ATE sum K_M ctrl",
                    );
                    assert_close(
                        sum_t,
                        cohort.data.n_control() as f64,
                        1e-10,
                        "ATE sum K_M trt",
                    );
                }
                Estimand::Ato => {}
            }
        }
    }

    // MatchCountWeighted bias adjustment + balance diagnostics integration
    let mcw = estimate_matching(
        &cohort.data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 2,
            bias_adjust: BiasAdjustWeighting::MatchCountWeighted,
            ..MatchingConfig::default()
        },
    )?;
    let bal = compute_balance(
        &cohort.data,
        &mcw.implied_w_treated,
        &mcw.implied_w_control,
        &BalanceConfig {
            denominator: SmdDenominator::Treated,
            ..BalanceConfig::default()
        },
    )?;
    assert!(bal.max_abs_smd_post < bal.max_abs_smd_pre);
    let ascii = format_love_plot_ascii(&bal, 36);
    assert!(ascii.contains("Love Plot"));
    Ok(())
}

#[test]
fn test_csv_io_and_json_serialization() -> TestResult {
    let csv_raw = "id,y,d,x1,x2,note\n\
                   1,10.5,1,1.2,-0.5,\"hospital, \"\"alpha\"\"\"\n\
                   2,8.0,0,0.4,0.8,beta\n\
                   3,12.1,1,2.1,-1.2,gamma\n\
                   4,7.3,0,-0.3,1.5,delta\n\
                   5,NA,1,0.0,0.0,missing_row\n";
    let table = CsvTable::from_str_csv(csv_raw)?;
    assert_eq!(table.headers.len(), 6);
    assert_eq!(table.rows.len(), 5);
    assert_eq!(table.rows[0][5], "hospital, \"alpha\"");

    let obs =
        table.to_observational_data("y", "d", &["x1".to_string(), "x2".to_string()], None, true)?;
    assert_eq!(obs.n_obs(), 4);
    assert_eq!(obs.n_treated(), 2);
    assert_eq!(obs.n_control(), 2);

    // Round-trip write/read via std::env::temp_dir + streaming CSV & typed column extractors
    let tmp_path = std::env::temp_dir().join("ipw_rs_csv_roundtrip_test.csv");
    table.to_path(&tmp_path)?;
    let reloaded = CsvTable::from_path(&tmp_path)?;
    let streamed_obs = stream_observational_csv(
        &tmp_path,
        "y",
        "d",
        &["x1".to_string(), "x2".to_string()],
        None,
        true,
    )?;
    assert_eq!(streamed_obs.n_obs(), 4);
    let mut stream_reader = StreamingCsvReader::from_path(&tmp_path)?;
    let mut count_rows = 0usize;
    while stream_reader.next_record()?.is_some() {
        count_rows += 1;
    }
    assert_eq!(count_rows, 5);
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(table, reloaded);
    assert_eq!(table.col_i64("id")?, vec![1, 2, 3, 4, 5]);
    assert_close(table.col_f64("x1")?[0], 1.2, 1e-15, "col_f64");
    assert_eq!(table.col_str("note")?[1], "beta");

    // JSON formatting and parser round-trip sanity
    let mut map = std::collections::BTreeMap::new();
    map.insert("ok".to_string(), JsonValue::Bool(true));
    map.insert("n".to_string(), JsonValue::Integer(4));
    map.insert("x".to_string(), JsonValue::Number(1.25));
    map.insert(
        "label".to_string(),
        JsonValue::String("cms \"snf\"\ncohort".to_string()),
    );
    let orig_json = JsonValue::Object(map);
    let pretty = orig_json.to_json_pretty();
    let parsed = JsonValue::from_str_json(&pretty)?;
    assert_eq!(orig_json, parsed);
    Ok(())
}

#[test]
fn test_cluster_bootstrap_and_permutation_inference() -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs: 400,
        n_features: 5,
        seed: 20_261_228,
        ..SyntheticDgpConfig::default()
    })?;

    // Assign 40 clusters of 10 observations each
    let clusters: Vec<usize> = (0..cohort.data.n_obs()).map(|i| i / 10).collect();

    let ps = fit_propensity_logistic(&cohort.data, &LogisticConfig::default())?;
    let design = cohort.data.design_matrix(true)?;
    let (cov_cl, se_cl) = cluster_covariance_logistic(&ps, &design, cohort.data.d(), &clusters)?;
    assert_eq!(cov_cl.nrows(), 6);
    assert!(se_cl.iter().all(|&s| s > 0.0 && s.is_finite()));

    let aipw = estimate_aipw(&cohort.data, &AipwConfig::default())?;
    let se_cl_aipw = cluster_se_from_influence(&aipw.eif, &clusters, true)?;
    assert!(se_cl_aipw > 0.0 && se_cl_aipw.is_finite());

    // Multiplier bootstrap (i.i.d. and clustered) — deterministic reproducibility across runs
    let mb1 = multiplier_bootstrap_influence(
        aipw.inference_eif.estimate,
        &aipw.eif,
        None,
        400,
        42,
        0.05,
    )?;
    let mb2 = multiplier_bootstrap_influence(
        aipw.inference_eif.estimate,
        &aipw.eif,
        None,
        400,
        42,
        0.05,
    )?;
    assert_eq!(mb1.bootstrap_se, mb2.bootstrap_se);
    assert!((mb1.bootstrap_se - aipw.se_eif).abs() / aipw.se_eif < 0.12);

    let mb_cl = multiplier_bootstrap_influence(
        aipw.inference_eif.estimate,
        &aipw.eif,
        Some(&clusters),
        400,
        42,
        0.05,
    )?;
    assert!((mb_cl.bootstrap_se - se_cl_aipw).abs() / se_cl_aipw < 0.15);

    // Nonparametric stratified pairs bootstrap for IPW, AIPW, and Entropy Balancing
    let boot_ipw = bootstrap_ipw(&cohort.data, &IpwConfig::default(), 60, 101)?;
    let boot_aipw = bootstrap_aipw(&cohort.data, &AipwConfig::default(), 60, 102)?;
    let boot_ebal =
        bootstrap_entropy_balance(&cohort.data, &EntropyBalanceConfig::default(), 60, 103)?;
    assert_eq!(boot_ipw.n_completed, 60);
    assert_eq!(boot_aipw.n_completed, 60);
    assert_eq!(boot_ebal.n_completed, 60);
    assert!(boot_ipw.percentile_ci_lower < boot_ipw.percentile_ci_upper);
    assert!(boot_aipw.bootstrap_se > 0.05 && boot_aipw.bootstrap_se < 0.35);
    assert!(boot_ebal.bootstrap_se > 0.05 && boot_ebal.bootstrap_se < 0.35);

    // Fisher randomization / permutation tests: true effect is ~2.5 != 0 -> p-value hits 1/(B+1)
    let perm_ipw = permutation_test_ipw(&cohort.data, &IpwConfig::default(), 80, 202)?;
    let perm_aipw = permutation_test_aipw(&cohort.data, &AipwConfig::default(), 80, 203)?;
    assert!(perm_ipw.two_sided_p_value <= 0.05);
    assert!(perm_aipw.two_sided_p_value <= 0.05);
    assert!(perm_aipw.null_sd > 0.0);
    Ok(())
}

#[test]
fn test_real_cdc_places_acs_empirical_cohort_if_available() -> TestResult {
    let real_dir = match std::env::var("REAL_DATA_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from("/tmp/rust-econ-fleet/real_data"),
    };
    let cdc_path = real_dir.join("cdc_places_acs_real.csv");
    if !cdc_path.exists() {
        return Ok(());
    }
    let table = CsvTable::from_path(&cdc_path)?;
    let tract_idx = table.col_index("tract_fips").ok_or("missing tract_fips")?;
    let meas_idx = table.col_index("measure_id").ok_or("missing measure_id")?;
    let val_idx = table.col_index("data_value").ok_or("missing data_value")?;
    let pop_idx = table
        .col_index("total_population")
        .ok_or("missing total_population")?;

    // Pivot long SDOH measures to wide tract records:
    // Outcome Y = HCOST (housing cost burden %), Treatment D = 1{POV150 >= 25.0},
    // Covariates X = [UNEMP, NOHSDP, CROWD, SNGPNT, AGE65, BROAD, REMNRTY, ln_pop]
    let measures = [
        "POV150", "HCOST", "UNEMP", "NOHSDP", "CROWD", "SNGPNT", "AGE65", "BROAD", "REMNRTY",
    ];
    let mut tracts: std::collections::BTreeMap<String, ([Option<f64>; 9], f64)> =
        std::collections::BTreeMap::new();
    for row in &table.rows {
        let m_name = row[meas_idx].trim();
        let Some(m_pos) = measures.iter().position(|&m| m == m_name) else {
            continue;
        };
        let Ok(val) = row[val_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(pop) = row[pop_idx].trim().parse::<f64>() else {
            continue;
        };
        if pop <= 0.0 || !val.is_finite() {
            continue;
        }
        let entry = tracts
            .entry(row[tract_idx].trim().to_string())
            .or_insert(([None; 9], pop));
        entry.0[m_pos] = Some(val);
    }

    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x_data = Vec::new();
    for (_fips, (vals, pop)) in tracts {
        if vals.iter().all(Option::is_some) {
            let pov = vals[0].unwrap_or(0.0);
            let hcost = vals[1].unwrap_or(0.0);
            y.push(hcost);
            d.push(if pov >= 25.0 { 1 } else { 0 });
            for v in vals.iter().skip(2) {
                x_data.push(v.unwrap_or(0.0));
            }
            x_data.push(pop.ln());
        }
    }

    let n = y.len();
    assert!(
        n > 1_500,
        "expected > 1,500 complete CDC PLACES census tracts, got {n}"
    );
    let obs = ObservationalData::new(
        y,
        d,
        Matrix::from_vec(n, 8, x_data)?,
        Some(vec![
            "UNEMP".to_string(),
            "NOHSDP".to_string(),
            "CROWD".to_string(),
            "SNGPNT".to_string(),
            "AGE65".to_string(),
            "BROAD".to_string(),
            "REMNRTY".to_string(),
            "ln_pop".to_string(),
        ]),
        None,
    )?;

    let ipw = estimate_ipw(&obs, &IpwConfig::default())?;
    let aipw = estimate_aipw(&obs, &AipwConfig::default())?;
    let ebal = estimate_entropy_balance(&obs, &EntropyBalanceConfig::default())?;
    let matching = estimate_matching(&obs, &MatchingConfig::default())?;
    let bal = compute_balance(
        &obs,
        &ebal.w_treated,
        &ebal.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::Treated,
            ..BalanceConfig::default()
        },
    )?;
    assert!(bal.max_abs_smd_post < 1e-11);
    assert!(ipw.inference_m_est.estimate.is_finite() && ipw.se_m_est > 0.0);
    assert!(aipw.inference_eif.estimate.is_finite() && aipw.se_eif > 0.0);
    assert!(matching.inference_population.estimate.is_finite() && matching.se_ai_population > 0.0);
    Ok(())
}

#[test]
fn test_real_cms_hrrp_empirical_cohort_if_available() -> TestResult {
    let real_dir = match std::env::var("REAL_DATA_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from("/tmp/rust-econ-fleet/real_data"),
    };
    let cms_path = real_dir.join("cms_hrrp_real.csv");
    if !cms_path.exists() {
        return Ok(());
    }
    let table = CsvTable::from_path(&cms_path)?;
    let cat_idx = table.col_index("smry_ctgry").ok_or("missing smry_ctgry")?;
    let dual_idx = table
        .col_index("bene_dual_pct")
        .ok_or("missing bene_dual_pct")?;
    let std_pay_idx = table
        .col_index("tot_mdcr_stdzd_pymt_amt")
        .ok_or("missing tot_mdcr_stdzd_pymt_amt")?;
    let stays_idx = table
        .col_index("tot_epsd_stay_cnt")
        .ok_or("missing tot_epsd_stay_cnt")?;
    let age_idx = table
        .col_index("bene_avg_age")
        .ok_or("missing bene_avg_age")?;
    let risk_idx = table
        .col_index("bene_avg_risk_scre")
        .ok_or("missing bene_avg_risk_scre")?;
    let bene_idx = table
        .col_index("bene_dstnct_cnt")
        .ok_or("missing bene_dstnct_cnt")?;
    let rrl_idx = table
        .col_index("bene_rrl_pct")
        .ok_or("missing bene_rrl_pct")?;

    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x_data = Vec::new();
    for row in &table.rows {
        if row[cat_idx].trim() != "PROVIDER" {
            continue;
        }
        let Ok(dual) = row[dual_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(std_pay) = row[std_pay_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(stays) = row[stays_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(age) = row[age_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(risk) = row[risk_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(bene) = row[bene_idx].trim().parse::<f64>() else {
            continue;
        };
        let Ok(rrl) = row[rrl_idx].trim().parse::<f64>() else {
            continue;
        };
        if std_pay <= 0.0 || stays <= 0.0 || bene <= 0.0 {
            continue;
        }
        y.push((std_pay / stays).ln());
        d.push(if dual >= 40.0 { 1 } else { 0 });
        x_data.extend_from_slice(&[age, risk, bene.ln(), (stays / bene), rrl]);
    }

    let n = y.len();
    assert!(
        n > 4_000,
        "expected > 4,000 complete real CMS SNF providers, got {n}"
    );
    let data = ObservationalData::new(
        y,
        d,
        Matrix::from_vec(n, 5, x_data)?,
        Some(vec![
            "bene_avg_age".to_string(),
            "bene_avg_risk_scre".to_string(),
            "ln_bene_cnt".to_string(),
            "stays_per_bene".to_string(),
            "bene_rrl_pct".to_string(),
        ]),
        None,
    )?;

    let ipw_ato = estimate_ipw(
        &data,
        &IpwConfig {
            estimand: Estimand::Ato,
            ..IpwConfig::default()
        },
    )?;
    let aipw_ate = estimate_aipw(&data, &AipwConfig::default())?;
    let ebal_att = estimate_entropy_balance(&data, &EntropyBalanceConfig::default())?;
    let ps_match = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            ..MatchingConfig::default()
        },
    )?;

    let bal_ebal = compute_balance(
        &data,
        &ebal_att.w_treated,
        &ebal_att.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::Treated,
            ..BalanceConfig::default()
        },
    )?;
    assert!(bal_ebal.max_abs_smd_post < 1e-11);
    assert!(ipw_ato.inference_m_est.estimate.is_finite());
    assert!(aipw_ate.inference_eif.estimate.is_finite());
    assert!(ps_match.inference_population.estimate.is_finite());
    Ok(())
}
