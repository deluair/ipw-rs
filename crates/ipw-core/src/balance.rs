//! Pre- and post-adjustment covariate balance diagnostics: Standardized Mean
//! Differences (SMD), variance ratios, weighted two-sample Kolmogorov-Smirnov (KS)
//! statistics, Kish effective sample sizes, and Love-plot data/rendering.
//!
//! Follows Austin (2009, *Statistics in Medicine*), Stuart (2010, *Statistical Science*),
//! and R `cobalt::bal.tab` fixed-denominator conventions.

use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    f64_to_sortable_u64, neumaier_sum, radix_sort_u64_pairs, welford_mean_var, worker_count,
    NeumaierAccumulator,
};
use crate::stats::kish_ess;

/// Standardization denominator convention for Standardized Mean Differences (SMD).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SmdDenominator {
    /// Unweighted pooled SD $\sqrt{(s_1^2 + s_0^2)/2}$ (Austin 2009 & `cobalt` default for ATE/ATO).
    Pooled,
    /// Unweighted treated SD $s_1$ (`cobalt` default for ATT).
    Treated,
    /// Unweighted control SD $s_0$ (`cobalt` default for ATC).
    Control,
    /// Post-adjustment weighted pooled SD $\sqrt{(s_1^{2,(w)} + s_0^{2,(w)})/2}$ (`tableone` convention).
    WeightedPooled,
}

impl SmdDenominator {
    /// Recommended `cobalt` / Austin (2009) denominator for a target causal estimand.
    pub fn for_estimand(estimand: Estimand) -> Self {
        match estimand {
            Estimand::Ate | Estimand::Ato => Self::Pooled,
            Estimand::Att => Self::Treated,
            Estimand::Atc => Self::Control,
        }
    }
}

/// Configuration for pre/post covariate balance diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BalanceConfig {
    /// Standardization denominator convention (default `SmdDenominator::Pooled`).
    pub denominator: SmdDenominator,
    /// Standard $|\operatorname{SMD}|$ balance threshold (default `0.10`).
    pub smd_threshold: f64,
    /// Strict $|\operatorname{SMD}|$ balance threshold (default `0.05`).
    pub strict_smd_threshold: f64,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            denominator: SmdDenominator::Pooled,
            smd_threshold: 0.10,
            strict_smd_threshold: 0.05,
        }
    }
}

/// Per-covariate pre- and post-adjustment balance record for Love-plot diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct CovariateBalanceRow {
    /// Covariate name.
    pub name: String,
    /// Unweighted treated mean $\bar{x}_{1,j}$.
    pub mean_treated_pre: f64,
    /// Unweighted control mean $\bar{x}_{0,j}$.
    pub mean_control_pre: f64,
    /// Weighted treated mean $\bar{x}_{1,j}^{(w)}$.
    pub mean_treated_post: f64,
    /// Weighted control mean $\bar{x}_{0,j}^{(w)}$.
    pub mean_control_post: f64,
    /// Unweighted treated SD $s_{1,j}$.
    pub sd_treated_pre: f64,
    /// Unweighted control SD $s_{0,j}$.
    pub sd_control_pre: f64,
    /// Weighted treated SD $s_{1,j}^{(w)}$ (reliability-weight unbiased denominator).
    pub sd_treated_post: f64,
    /// Weighted control SD $s_{0,j}^{(w)}$ (reliability-weight unbiased denominator).
    pub sd_control_post: f64,
    /// Signed pre-adjustment Standardized Mean Difference.
    pub smd_pre: f64,
    /// Signed post-adjustment Standardized Mean Difference.
    pub smd_post: f64,
    /// Absolute pre-adjustment SMD $|\operatorname{SMD}_j^{\text{pre}}|$.
    pub abs_smd_pre: f64,
    /// Absolute post-adjustment SMD $|\operatorname{SMD}_j^{\text{post}}|$.
    pub abs_smd_post: f64,
    /// Pre-adjustment variance ratio $s_{1,j}^2 / s_{0,j}^2$.
    pub variance_ratio_pre: f64,
    /// Post-adjustment variance ratio $s_{1,j}^{2,(w)} / s_{0,j}^{2,(w)}$.
    pub variance_ratio_post: f64,
    /// Unweighted two-sample Kolmogorov-Smirnov statistic.
    pub ks_pre: f64,
    /// Weighted two-sample Kolmogorov-Smirnov statistic.
    pub ks_post: f64,
}

/// Complete Love-plot covariate balance diagnostic table and summary statistics.
#[derive(Debug, Clone)]
pub struct BalanceDiagnostics {
    /// Standardization denominator convention used.
    pub denominator: SmdDenominator,
    /// Covariate balance rows sorted descending by `abs_smd_pre` (Love-plot order).
    pub rows: Vec<CovariateBalanceRow>,
    /// Maximum pre-adjustment $|\operatorname{SMD}_j|$ across covariates.
    pub max_abs_smd_pre: f64,
    /// Maximum post-adjustment $|\operatorname{SMD}_j|$ across covariates.
    pub max_abs_smd_post: f64,
    /// Mean pre-adjustment $|\operatorname{SMD}_j|$ across covariates.
    pub mean_abs_smd_pre: f64,
    /// Mean post-adjustment $|\operatorname{SMD}_j|$ across covariates.
    pub mean_abs_smd_post: f64,
    /// Fraction of covariates with $|\operatorname{SMD}_j^{\text{pre}}| < \text{smd\_threshold}$.
    pub share_below_threshold_pre: f64,
    /// Fraction of covariates with $|\operatorname{SMD}_j^{\text{post}}| < \text{smd\_threshold}$.
    pub share_below_threshold_post: f64,
    /// Fraction of covariates with $|\operatorname{SMD}_j^{\text{post}}| < \text{strict\_smd\_threshold}$.
    pub share_below_strict_post: f64,
    /// Post-adjustment Kish effective sample size among treated units.
    pub ess_treated: f64,
    /// Post-adjustment Kish effective sample size among control units.
    pub ess_control: f64,
    /// Raw unweighted treated unit count $N_1$.
    pub n_treated: usize,
    /// Raw unweighted control unit count $N_0$.
    pub n_control: usize,
}

/// Weighted mean and reliability-weight unbiased variance matching `cobalt::bal.tab`
/// and `Hmisc::wtd.var(..., normwt = TRUE)` with zero heap allocations.
fn weighted_mean_var_norm(values: &[f64], norm_weights: &[f64], sum_w_sq: f64) -> (f64, f64) {
    let mut mean_acc = NeumaierAccumulator::new();
    for (&x, &w) in values.iter().zip(norm_weights.iter()) {
        mean_acc.add(w * x);
    }
    let mean = mean_acc.finish();
    let denom = 1.0 - sum_w_sq;
    if denom <= 1e-15 {
        return (mean, 0.0);
    }
    let mut var_acc = NeumaierAccumulator::new();
    for (&x, &w) in values.iter().zip(norm_weights.iter()) {
        let diff = x - mean;
        var_acc.add(w * diff * diff);
    }
    let var = (var_acc.finish() / denom).max(0.0);
    (mean, var)
}

/// Pre-allocated per-thread scratch workspace for balance diagnostics (zero per-covariate allocations).
struct BalanceColumnScratch {
    xt_col: Vec<f64>,
    xc_col: Vec<f64>,
    ks_pairs: Vec<(u64, u64)>,
    radix_scratch: Vec<(u64, u64)>,
}

impl BalanceColumnScratch {
    fn new(n_treated: usize, n_control: usize) -> Self {
        let total = n_treated + n_control;
        Self {
            xt_col: Vec::with_capacity(n_treated),
            xc_col: Vec::with_capacity(n_control),
            ks_pairs: Vec::with_capacity(total),
            radix_scratch: Vec::with_capacity(if total >= 512 { total } else { 0 }),
        }
    }
}

/// Compute BOTH unweighted (`ks_pre`) and weighted (`ks_post`) two-sample Kolmogorov-Smirnov
/// statistics in a single $O(N)$ LSD radix sort per covariate with exact tie grouping.
///
/// Packs the arm indicator into bit 63 of the non-negative IEEE-754 weight payload so
/// each pair occupies 16 bytes with zero random accesses during the CDF scan.
fn pre_and_post_two_sample_ks_slices(
    x_treated: &[f64],
    w_treated_norm: &[f64],
    x_control: &[f64],
    w_control_norm: &[f64],
    ks_pairs: &mut Vec<(u64, u64)>,
    radix_scratch: &mut Vec<(u64, u64)>,
) -> (f64, f64) {
    const ARM_BIT: u64 = 1u64 << 63;
    const WEIGHT_MASK: u64 = !ARM_BIT;

    let n1 = x_treated.len();
    let n0 = x_control.len();
    let total = n1 + n0;
    let inv_n1 = 1.0 / (n1 as f64);
    let inv_n0 = 1.0 / (n0 as f64);

    ks_pairs.clear();
    for (&x, &w) in x_treated.iter().zip(w_treated_norm.iter()) {
        let wc = if w == 0.0 { 0.0 } else { w };
        ks_pairs.push((f64_to_sortable_u64(x), ARM_BIT | wc.to_bits()));
    }
    for (&x, &w) in x_control.iter().zip(w_control_norm.iter()) {
        let wc = if w == 0.0 { 0.0 } else { w };
        ks_pairs.push((f64_to_sortable_u64(x), wc.to_bits()));
    }
    radix_sort_u64_pairs(ks_pairs, radix_scratch);

    let pairs = ks_pairs.as_slice();
    let mut cnt1_pre = 0usize;
    let mut cnt0_pre = 0usize;
    let mut cdf1_post = NeumaierAccumulator::new();
    let mut cdf0_post = NeumaierAccumulator::new();
    let mut max_pre = 0.0_f64;
    let mut max_post = 0.0_f64;
    let mut i = 0usize;
    while i < total {
        let knot = pairs[i].0;
        while i < total && pairs[i].0 == knot {
            let payload = pairs[i].1;
            let w = f64::from_bits(payload & WEIGHT_MASK);
            if (payload & ARM_BIT) != 0 {
                cnt1_pre += 1;
                cdf1_post.add(w);
            } else {
                cnt0_pre += 1;
                cdf0_post.add(w);
            }
            i += 1;
        }
        let d_pre = ((cnt1_pre as f64) * inv_n1 - (cnt0_pre as f64) * inv_n0).abs();
        if d_pre > max_pre {
            max_pre = d_pre;
        }
        let d_post = (cdf1_post.finish() - cdf0_post.finish()).abs();
        if d_post > max_post {
            max_post = d_post;
        }
    }
    (max_pre.clamp(0.0, 1.0), max_post.clamp(0.0, 1.0))
}

/// Compute pre- and post-adjustment SMD, variance ratios, weighted KS statistics,
/// and Kish ESS from arm-specific weights `w_treated` and `w_control` (each length $N$).
pub fn compute_balance(
    data: &ObservationalData,
    w_treated: &[f64],
    w_control: &[f64],
    config: &BalanceConfig,
) -> Result<BalanceDiagnostics> {
    let n = data.n_obs();
    let p = data.n_features();
    if w_treated.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: w_treated.len(),
            context: "balance::compute_balance w_treated".to_string(),
        });
    }
    if w_control.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: w_control.len(),
            context: "balance::compute_balance w_control".to_string(),
        });
    }
    if !config.smd_threshold.is_finite() || config.smd_threshold <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "smd_threshold".to_string(),
            detail: format!("must be finite and > 0, got {}", config.smd_threshold),
        });
    }
    if !config.strict_smd_threshold.is_finite() || config.strict_smd_threshold <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "strict_smd_threshold".to_string(),
            detail: format!(
                "must be finite and > 0, got {}",
                config.strict_smd_threshold
            ),
        });
    }

    let d = data.d();
    let mut treated_idx = Vec::with_capacity(data.n_treated());
    let mut control_idx = Vec::with_capacity(data.n_control());
    let mut wt_raw = Vec::with_capacity(data.n_treated());
    let mut wc_raw = Vec::with_capacity(data.n_control());

    for i in 0..n {
        let w1 = w_treated[i];
        let w0 = w_control[i];
        if !w1.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "balance::compute_balance w_treated".to_string(),
                index: Some(i),
            });
        }
        if !w0.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "balance::compute_balance w_control".to_string(),
                index: Some(i),
            });
        }
        if w1 < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "w_treated".to_string(),
                detail: format!("negative weight {w1} at index {i}"),
            });
        }
        if w0 < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "w_control".to_string(),
                detail: format!("negative weight {w0} at index {i}"),
            });
        }
        if d[i] == 1 {
            treated_idx.push(i);
            wt_raw.push(w1);
        } else {
            control_idx.push(i);
            wc_raw.push(w0);
        }
    }

    let sum_w1 = neumaier_sum(&wt_raw);
    let sum_w0 = neumaier_sum(&wc_raw);
    if sum_w1 <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "balance::compute_balance treated weight sum is zero".to_string(),
        });
    }
    if sum_w0 <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "balance::compute_balance control weight sum is zero".to_string(),
        });
    }

    let wt_norm: Vec<f64> = wt_raw.iter().map(|&w| w / sum_w1).collect();
    let wc_norm: Vec<f64> = wc_raw.iter().map(|&w| w / sum_w0).collect();

    let mut wt_sq_acc = NeumaierAccumulator::new();
    for &w in &wt_norm {
        wt_sq_acc.add(w * w);
    }
    let mut wc_sq_acc = NeumaierAccumulator::new();
    for &w in &wc_norm {
        wc_sq_acc.add(w * w);
    }
    let sum_wt_sq = wt_sq_acc.finish();
    let sum_wc_sq = wc_sq_acc.finish();

    let ess_treated = kish_ess(&wt_raw)?;
    let ess_control = kish_ess(&wc_raw)?;

    let x_slice = data.x().as_slice();
    let feature_names = data.feature_names();
    let compute_cov_chunk = |cols: std::ops::Range<usize>| -> Result<Vec<CovariateBalanceRow>> {
        let mut out = Vec::with_capacity(cols.len());
        let mut scratch = BalanceColumnScratch::new(treated_idx.len(), control_idx.len());

        for j in cols {
            scratch.xt_col.clear();
            scratch.xc_col.clear();
            for &i in &treated_idx {
                scratch.xt_col.push(x_slice[i * p + j]);
            }
            for &i in &control_idx {
                scratch.xc_col.push(x_slice[i * p + j]);
            }

            let (mean1_pre, var1_pre) = welford_mean_var(&scratch.xt_col)?;
            let (mean0_pre, var0_pre) = welford_mean_var(&scratch.xc_col)?;
            let sd1_pre = var1_pre.max(0.0).sqrt();
            let sd0_pre = var0_pre.max(0.0).sqrt();

            let (mean1_post, var1_post) =
                weighted_mean_var_norm(&scratch.xt_col, &wt_norm, sum_wt_sq);
            let (mean0_post, var0_post) =
                weighted_mean_var_norm(&scratch.xc_col, &wc_norm, sum_wc_sq);
            let sd1_post = var1_post.sqrt();
            let sd0_post = var0_post.sqrt();

            let pre_denom = match config.denominator {
                SmdDenominator::Pooled | SmdDenominator::WeightedPooled => {
                    (0.5 * (var1_pre + var0_pre)).max(0.0).sqrt()
                }
                SmdDenominator::Treated => sd1_pre,
                SmdDenominator::Control => sd0_pre,
            };
            let post_denom = match config.denominator {
                SmdDenominator::WeightedPooled => (0.5 * (var1_post + var0_post)).max(0.0).sqrt(),
                _ => pre_denom,
            };

            let smd_pre = if pre_denom > 0.0 {
                (mean1_pre - mean0_pre) / pre_denom
            } else if mean1_pre == mean0_pre {
                0.0
            } else {
                f64::NAN
            };
            let smd_post = if post_denom > 0.0 {
                (mean1_post - mean0_post) / post_denom
            } else if mean1_post == mean0_post {
                0.0
            } else {
                f64::NAN
            };

            let variance_ratio_pre = if var0_pre > 0.0 {
                var1_pre / var0_pre
            } else if var1_pre == 0.0 {
                1.0
            } else {
                f64::INFINITY
            };
            let variance_ratio_post = if var0_post > 0.0 {
                var1_post / var0_post
            } else if var1_post == 0.0 {
                1.0
            } else {
                f64::INFINITY
            };

            let (ks_pre, ks_post) = {
                // Split borrow: read xt_col/xc_col while mutating ks_pairs/radix_scratch.
                let BalanceColumnScratch {
                    ref xt_col,
                    ref xc_col,
                    ref mut ks_pairs,
                    ref mut radix_scratch,
                } = scratch;
                pre_and_post_two_sample_ks_slices(
                    xt_col,
                    &wt_norm,
                    xc_col,
                    &wc_norm,
                    ks_pairs,
                    radix_scratch,
                )
            };

            out.push(CovariateBalanceRow {
                name: feature_names[j].clone(),
                mean_treated_pre: mean1_pre,
                mean_control_pre: mean0_pre,
                mean_treated_post: mean1_post,
                mean_control_post: mean0_post,
                sd_treated_pre: sd1_pre,
                sd_control_pre: sd0_pre,
                sd_treated_post: sd1_post,
                sd_control_post: sd0_post,
                smd_pre,
                smd_post,
                abs_smd_pre: smd_pre.abs(),
                abs_smd_post: smd_post.abs(),
                variance_ratio_pre,
                variance_ratio_post,
                ks_pre,
                ks_post,
            });
        }
        Ok(out)
    };

    let n_threads = if n >= 512 {
        worker_count(p, 1).min(8)
    } else {
        1
    };
    let mut rows = if n_threads == 1 {
        compute_cov_chunk(0..p)?
    } else {
        let chunk_cols = p.div_ceil(n_threads);
        let parts: Vec<Result<Vec<CovariateBalanceRow>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let f_ref = &compute_cov_chunk;
            for t in 0..n_threads {
                let start = t * chunk_cols;
                if start >= p {
                    break;
                }
                let end = (start + chunk_cols).min(p);
                handles.push(s.spawn(move || f_ref(start..end)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in balance::compute_balance".to_string(),
                    })),
                }
            }
            out
        });
        let mut merged = Vec::with_capacity(p);
        for res in parts {
            merged.append(&mut res?);
        }
        merged
    };

    // Love-plot ordering: descending by pre-adjustment |SMD|.
    rows.sort_by(|a, b| b.abs_smd_pre.total_cmp(&a.abs_smd_pre));

    let mut max_abs_smd_pre = 0.0_f64;
    let mut max_abs_smd_post = 0.0_f64;
    let mut sum_pre = 0.0_f64;
    let mut sum_post = 0.0_f64;
    let mut below_pre = 0usize;
    let mut below_post = 0usize;
    let mut below_strict_post = 0usize;

    for row in &rows {
        if row.abs_smd_pre.is_nan() || row.abs_smd_pre > max_abs_smd_pre {
            max_abs_smd_pre = row.abs_smd_pre;
        }
        if row.abs_smd_post.is_nan() || row.abs_smd_post > max_abs_smd_post {
            max_abs_smd_post = row.abs_smd_post;
        }
        sum_pre += row.abs_smd_pre;
        sum_post += row.abs_smd_post;
        if row.abs_smd_pre < config.smd_threshold {
            below_pre += 1;
        }
        if row.abs_smd_post < config.smd_threshold {
            below_post += 1;
        }
        if row.abs_smd_post < config.strict_smd_threshold {
            below_strict_post += 1;
        }
    }

    let pf = p as f64;
    Ok(BalanceDiagnostics {
        denominator: config.denominator,
        rows,
        max_abs_smd_pre,
        max_abs_smd_post,
        mean_abs_smd_pre: sum_pre / pf,
        mean_abs_smd_post: sum_post / pf,
        share_below_threshold_pre: (below_pre as f64) / pf,
        share_below_threshold_post: (below_post as f64) / pf,
        share_below_strict_post: (below_strict_post as f64) / pf,
        ess_treated,
        ess_control,
        n_treated: data.n_treated(),
        n_control: data.n_control(),
    })
}

/// Compute multiple balance diagnostic tables on the same [`ObservationalData`] cohort
/// while sorting each covariate column exactly once (amortizing radix sort and strided
/// column gather across IPW ATE, ATO, Entropy Balancing, and Matching weight vectors).
pub fn compute_balance_batch(
    data: &ObservationalData,
    specs: &[(&[f64], &[f64], BalanceConfig)],
) -> Result<Vec<BalanceDiagnostics>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    if specs.len() == 1 {
        let (wt, wc, cfg) = specs[0];
        return Ok(vec![compute_balance(data, wt, wc, &cfg)?]);
    }
    const ARM_BIT: u64 = 1u64 << 63;
    const IDX_MASK: u64 = !ARM_BIT;

    let n = data.n_obs();
    let p = data.n_features();
    let d = data.d();
    let mut treated_idx = Vec::with_capacity(data.n_treated());
    let mut control_idx = Vec::with_capacity(data.n_control());
    for (i, &di) in d.iter().enumerate() {
        if di == 1 {
            treated_idx.push(i);
        } else {
            control_idx.push(i);
        }
    }
    let n1 = treated_idx.len();
    let n0 = control_idx.len();
    let inv_n1 = 1.0 / (n1 as f64);
    let inv_n0 = 1.0 / (n0 as f64);
    let n_specs = specs.len();

    struct PrepWeights {
        wt_norm: Vec<f64>,
        wc_norm: Vec<f64>,
        sum_wt_sq: f64,
        sum_wc_sq: f64,
        ess_treated: f64,
        ess_control: f64,
        cfg: BalanceConfig,
    }

    let mut preps = Vec::with_capacity(n_specs);
    for &(w_treated, w_control, cfg) in specs {
        if w_treated.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: w_treated.len(),
                context: "balance::compute_balance_batch w_treated".to_string(),
            });
        }
        if w_control.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: w_control.len(),
                context: "balance::compute_balance_batch w_control".to_string(),
            });
        }
        if !cfg.smd_threshold.is_finite() || cfg.smd_threshold <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "smd_threshold".to_string(),
                detail: format!("must be finite and > 0, got {}", cfg.smd_threshold),
            });
        }
        if !cfg.strict_smd_threshold.is_finite() || cfg.strict_smd_threshold <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "strict_smd_threshold".to_string(),
                detail: format!("must be finite and > 0, got {}", cfg.strict_smd_threshold),
            });
        }
        let mut wt_raw = Vec::with_capacity(n1);
        let mut wc_raw = Vec::with_capacity(n0);
        for &i in &treated_idx {
            let w1 = w_treated[i];
            if !w1.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "balance::compute_balance_batch w_treated".to_string(),
                    index: Some(i),
                });
            }
            if w1 < 0.0 {
                return Err(IpwError::InvalidParameter {
                    name: "w_treated".to_string(),
                    detail: format!("negative weight {w1} at index {i}"),
                });
            }
            wt_raw.push(w1);
        }
        for &i in &control_idx {
            let w0 = w_control[i];
            if !w0.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "balance::compute_balance_batch w_control".to_string(),
                    index: Some(i),
                });
            }
            if w0 < 0.0 {
                return Err(IpwError::InvalidParameter {
                    name: "w_control".to_string(),
                    detail: format!("negative weight {w0} at index {i}"),
                });
            }
            wc_raw.push(w0);
        }
        let sum_w1 = neumaier_sum(&wt_raw);
        let sum_w0 = neumaier_sum(&wc_raw);
        if sum_w1 <= 0.0 {
            return Err(IpwError::PositivityViolation {
                detail: "balance::compute_balance_batch treated weight sum is zero".to_string(),
            });
        }
        if sum_w0 <= 0.0 {
            return Err(IpwError::PositivityViolation {
                detail: "balance::compute_balance_batch control weight sum is zero".to_string(),
            });
        }
        let wt_norm: Vec<f64> = wt_raw.iter().map(|&w| w / sum_w1).collect();
        let wc_norm: Vec<f64> = wc_raw.iter().map(|&w| w / sum_w0).collect();
        let mut wt_sq_acc = NeumaierAccumulator::new();
        for &w in &wt_norm {
            wt_sq_acc.add(w * w);
        }
        let mut wc_sq_acc = NeumaierAccumulator::new();
        for &w in &wc_norm {
            wc_sq_acc.add(w * w);
        }
        preps.push(PrepWeights {
            wt_norm,
            wc_norm,
            sum_wt_sq: wt_sq_acc.finish(),
            sum_wc_sq: wc_sq_acc.finish(),
            ess_treated: kish_ess(&wt_raw)?,
            ess_control: kish_ess(&wc_raw)?,
            cfg,
        });
    }

    let x_slice = data.x().as_slice();
    let feature_names = data.feature_names();
    let preps_ref = &preps;
    let total = n1 + n0;

    let compute_cov_chunk =
        |cols: std::ops::Range<usize>| -> Result<Vec<Vec<CovariateBalanceRow>>> {
            let mut per_spec: Vec<Vec<CovariateBalanceRow>> = (0..n_specs)
                .map(|_| Vec::with_capacity(cols.len()))
                .collect();
            let mut xt_col = Vec::with_capacity(n1);
            let mut xc_col = Vec::with_capacity(n0);
            let mut sort_pairs: Vec<(u64, u64)> = Vec::with_capacity(total);
            let mut radix_scratch: Vec<(u64, u64)> =
                Vec::with_capacity(if total >= 2048 { total } else { 0 });

            for j in cols {
                xt_col.clear();
                xc_col.clear();
                sort_pairs.clear();
                for (pos, &i) in treated_idx.iter().enumerate() {
                    let xv = x_slice[i * p + j];
                    xt_col.push(xv);
                    sort_pairs.push((f64_to_sortable_u64(xv), ARM_BIT | (pos as u64)));
                }
                for (pos, &i) in control_idx.iter().enumerate() {
                    let xv = x_slice[i * p + j];
                    xc_col.push(xv);
                    sort_pairs.push((f64_to_sortable_u64(xv), pos as u64));
                }

                let (mean1_pre, var1_pre) = welford_mean_var(&xt_col)?;
                let (mean0_pre, var0_pre) = welford_mean_var(&xc_col)?;
                let sd1_pre = var1_pre.max(0.0).sqrt();
                let sd0_pre = var0_pre.max(0.0).sqrt();
                let variance_ratio_pre = if var0_pre > 0.0 {
                    var1_pre / var0_pre
                } else if var1_pre == 0.0 {
                    1.0
                } else {
                    f64::INFINITY
                };

                // Single sort per covariate shared across ALL specs in the batch.
                radix_sort_u64_pairs(&mut sort_pairs, &mut radix_scratch);

                // Compute ks_pre once.
                let mut cnt1_pre = 0usize;
                let mut cnt0_pre = 0usize;
                let mut max_pre = 0.0_f64;
                let mut ii = 0usize;
                while ii < total {
                    let knot = sort_pairs[ii].0;
                    while ii < total && sort_pairs[ii].0 == knot {
                        if (sort_pairs[ii].1 & ARM_BIT) != 0 {
                            cnt1_pre += 1;
                        } else {
                            cnt0_pre += 1;
                        }
                        ii += 1;
                    }
                    let d_pre = ((cnt1_pre as f64) * inv_n1 - (cnt0_pre as f64) * inv_n0).abs();
                    if d_pre > max_pre {
                        max_pre = d_pre;
                    }
                }
                let ks_pre = max_pre.clamp(0.0, 1.0);

                // Compute ks_post for all specs in one simultaneous cache-hot scan over `sort_pairs`.
                let mut cdf1_post = vec![NeumaierAccumulator::new(); n_specs];
                let mut cdf0_post = vec![NeumaierAccumulator::new(); n_specs];
                let mut max_post = vec![0.0_f64; n_specs];
                let mut ii = 0usize;
                while ii < total {
                    let knot = sort_pairs[ii].0;
                    while ii < total && sort_pairs[ii].0 == knot {
                        let payload = sort_pairs[ii].1;
                        let pos = (payload & IDX_MASK) as usize;
                        if (payload & ARM_BIT) != 0 {
                            for (s_idx, pr) in preps_ref.iter().enumerate() {
                                cdf1_post[s_idx].add(pr.wt_norm[pos]);
                            }
                        } else {
                            for (s_idx, pr) in preps_ref.iter().enumerate() {
                                cdf0_post[s_idx].add(pr.wc_norm[pos]);
                            }
                        }
                        ii += 1;
                    }
                    for s_idx in 0..n_specs {
                        let d_post = (cdf1_post[s_idx].finish() - cdf0_post[s_idx].finish()).abs();
                        if d_post > max_post[s_idx] {
                            max_post[s_idx] = d_post;
                        }
                    }
                }

                for (s_idx, pr) in preps_ref.iter().enumerate() {
                    let (mean1_post, var1_post) =
                        weighted_mean_var_norm(&xt_col, &pr.wt_norm, pr.sum_wt_sq);
                    let (mean0_post, var0_post) =
                        weighted_mean_var_norm(&xc_col, &pr.wc_norm, pr.sum_wc_sq);
                    let sd1_post = var1_post.sqrt();
                    let sd0_post = var0_post.sqrt();

                    let pre_denom = match pr.cfg.denominator {
                        SmdDenominator::Pooled | SmdDenominator::WeightedPooled => {
                            (0.5 * (var1_pre + var0_pre)).max(0.0).sqrt()
                        }
                        SmdDenominator::Treated => sd1_pre,
                        SmdDenominator::Control => sd0_pre,
                    };
                    let post_denom = match pr.cfg.denominator {
                        SmdDenominator::WeightedPooled => {
                            (0.5 * (var1_post + var0_post)).max(0.0).sqrt()
                        }
                        _ => pre_denom,
                    };
                    let smd_pre = if pre_denom > 0.0 {
                        (mean1_pre - mean0_pre) / pre_denom
                    } else if mean1_pre == mean0_pre {
                        0.0
                    } else {
                        f64::NAN
                    };
                    let smd_post = if post_denom > 0.0 {
                        (mean1_post - mean0_post) / post_denom
                    } else if mean1_post == mean0_post {
                        0.0
                    } else {
                        f64::NAN
                    };
                    let variance_ratio_post = if var0_post > 0.0 {
                        var1_post / var0_post
                    } else if var1_post == 0.0 {
                        1.0
                    } else {
                        f64::INFINITY
                    };

                    per_spec[s_idx].push(CovariateBalanceRow {
                        name: feature_names[j].clone(),
                        mean_treated_pre: mean1_pre,
                        mean_control_pre: mean0_pre,
                        mean_treated_post: mean1_post,
                        mean_control_post: mean0_post,
                        sd_treated_pre: sd1_pre,
                        sd_control_pre: sd0_pre,
                        sd_treated_post: sd1_post,
                        sd_control_post: sd0_post,
                        smd_pre,
                        smd_post,
                        abs_smd_pre: smd_pre.abs(),
                        abs_smd_post: smd_post.abs(),
                        variance_ratio_pre,
                        variance_ratio_post,
                        ks_pre,
                        ks_post: max_post[s_idx].clamp(0.0, 1.0),
                    });
                }
            }
            Ok(per_spec)
        };

    let n_threads = if n >= 512 {
        worker_count(p, 1).min(8)
    } else {
        1
    };
    let mut merged_specs: Vec<Vec<CovariateBalanceRow>> =
        (0..n_specs).map(|_| Vec::with_capacity(p)).collect();
    if n_threads == 1 {
        let mut chunk = compute_cov_chunk(0..p)?;
        for s_idx in 0..n_specs {
            merged_specs[s_idx].append(&mut chunk[s_idx]);
        }
    } else {
        let chunk_cols = p.div_ceil(n_threads);
        let parts: Vec<Result<Vec<Vec<CovariateBalanceRow>>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let f_ref = &compute_cov_chunk;
            for t in 0..n_threads {
                let start = t * chunk_cols;
                if start >= p {
                    break;
                }
                let end = (start + chunk_cols).min(p);
                handles.push(s.spawn(move || f_ref(start..end)));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                match h.join() {
                    Ok(res) => out.push(res),
                    Err(_) => out.push(Err(IpwError::IoError {
                        message: "worker thread panicked in balance::compute_balance_batch"
                            .to_string(),
                    })),
                }
            }
            out
        });
        for res in parts {
            let mut chunk = res?;
            for s_idx in 0..n_specs {
                merged_specs[s_idx].append(&mut chunk[s_idx]);
            }
        }
    }

    let pf = p as f64;
    let mut out = Vec::with_capacity(n_specs);
    for (s_idx, mut rows) in merged_specs.into_iter().enumerate() {
        let pr = &preps[s_idx];
        rows.sort_by(|a, b| b.abs_smd_pre.total_cmp(&a.abs_smd_pre));
        let mut max_abs_smd_pre = 0.0_f64;
        let mut max_abs_smd_post = 0.0_f64;
        let mut sum_pre = 0.0_f64;
        let mut sum_post = 0.0_f64;
        let mut below_pre = 0usize;
        let mut below_post = 0usize;
        let mut below_strict_post = 0usize;
        for row in &rows {
            if row.abs_smd_pre.is_nan() || row.abs_smd_pre > max_abs_smd_pre {
                max_abs_smd_pre = row.abs_smd_pre;
            }
            if row.abs_smd_post.is_nan() || row.abs_smd_post > max_abs_smd_post {
                max_abs_smd_post = row.abs_smd_post;
            }
            sum_pre += row.abs_smd_pre;
            sum_post += row.abs_smd_post;
            if row.abs_smd_pre < pr.cfg.smd_threshold {
                below_pre += 1;
            }
            if row.abs_smd_post < pr.cfg.smd_threshold {
                below_post += 1;
            }
            if row.abs_smd_post < pr.cfg.strict_smd_threshold {
                below_strict_post += 1;
            }
        }
        out.push(BalanceDiagnostics {
            denominator: pr.cfg.denominator,
            rows,
            max_abs_smd_pre,
            max_abs_smd_post,
            mean_abs_smd_pre: sum_pre / pf,
            mean_abs_smd_post: sum_post / pf,
            share_below_threshold_pre: (below_pre as f64) / pf,
            share_below_threshold_post: (below_post as f64) / pf,
            share_below_strict_post: (below_strict_post as f64) / pf,
            ess_treated: pr.ess_treated,
            ess_control: pr.ess_control,
            n_treated: n1,
            n_control: n0,
        });
    }
    Ok(out)
}

/// Render an ASCII Love plot comparing pre-adjustment (`o`) and post-adjustment (`*`)
/// absolute SMDs across covariates, with a vertical reference line at `0.10`.
pub fn format_love_plot_ascii(diag: &BalanceDiagnostics, width: usize) -> String {
    let plot_w = width.max(20);
    let max_x = diag.max_abs_smd_pre.max(diag.max_abs_smd_post).max(0.20) * 1.05;
    let mut out = String::new();
    out.push_str(&format!(
        "Love Plot (o = Pre |SMD|, * = Post |SMD|, | = 0.10; Max Pre={:.4}, Max Post={:.4})\n",
        diag.max_abs_smd_pre, diag.max_abs_smd_post
    ));
    let thresh_pos = ((0.10 / max_x) * (plot_w.saturating_sub(1) as f64)).round() as usize;
    for row in &diag.rows {
        let mut line = vec![' '; plot_w];
        if thresh_pos < plot_w {
            line[thresh_pos] = '|';
        }
        let pre_pos =
            ((row.abs_smd_pre / max_x) * (plot_w.saturating_sub(1) as f64)).round() as usize;
        let post_pos =
            ((row.abs_smd_post / max_x) * (plot_w.saturating_sub(1) as f64)).round() as usize;
        if pre_pos < plot_w {
            line[pre_pos] = 'o';
        }
        if post_pos < plot_w {
            line[post_pos] = '*';
        }
        let bar: String = line.into_iter().collect();
        out.push_str(&format!(
            "{:<18} [{bar}] pre={:.4} post={:.4}\n",
            row.name, row.abs_smd_pre, row.abs_smd_post
        ));
    }
    out
}
