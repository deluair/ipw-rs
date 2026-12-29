//! Cluster-robust M-estimation variance, nonparametric & wild multiplier bootstrap,
//! and Fisher randomization / permutation inference for causal estimators.
//!
//! All resampling kernels use deterministic per-replicate seeding over [`Xoshiro256StarStar`]
//! so multi-core execution via `std::thread::scope` produces bit-identical results
//! regardless of CPU thread count.

use std::collections::BTreeMap;
use std::thread;

use crate::aipw::{estimate_aipw, AipwConfig};
use crate::data::ObservationalData;
use crate::ebal::{estimate_entropy_balance, EntropyBalanceConfig};
use crate::error::{IpwError, Result};
use crate::ipw::{estimate_ipw, IpwConfig};
use crate::linalg::{welford_mean_var, worker_count, NeumaierAccumulator};
use crate::rng::Xoshiro256StarStar;
use crate::stats::InferenceSummary;

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Summary of bootstrap inference (nonparametric pairs or wild multiplier bootstrap).
#[derive(Debug, Clone)]
pub struct BootstrapSummary {
    /// Full-sample point estimate $\hat{\tau}$.
    pub estimate: f64,
    /// Bootstrap standard error (sample SD across successful bootstrap replicates).
    pub bootstrap_se: f64,
    /// Mean of bootstrap replicate estimates.
    pub bootstrap_mean: f64,
    /// Lower $(1 - \alpha)$ percentile confidence bound.
    pub percentile_ci_lower: f64,
    /// Upper $(1 - \alpha)$ percentile confidence bound.
    pub percentile_ci_upper: f64,
    /// Normal-approximation Wald inference summary using `bootstrap_se`.
    pub normal_inference: InferenceSummary,
    /// Empirical two-sided bootstrap $p$-value centered at the null $H_0: \tau = 0$.
    pub empirical_p_value: f64,
    /// Number of requested bootstrap replicates $B$.
    pub n_requested: usize,
    /// Number of converged / valid bootstrap replicates retained.
    pub n_completed: usize,
}

/// Summary of Fisher randomization / permutation inference under the sharp null
/// $H_0: Y_i(1) = Y_i(0)$ for all $i = 1, \dots, N$.
#[derive(Debug, Clone)]
pub struct PermutationSummary {
    /// Observed full-sample treatment effect $\hat{\tau}_{\text{obs}}$.
    pub observed_estimate: f64,
    /// Standard deviation of the randomization null distribution.
    pub null_sd: f64,
    /// Asymptotic randomization $z$-score $\hat{\tau}_{\text{obs}} / \text{null\_sd}$.
    pub randomization_z: f64,
    /// Exact-valid two-sided Monte Carlo permutation $p$-value
    /// $(1 + \sum_{b=1}^B \mathbf{1}\{|\hat{\tau}^{(b)}| \ge |\hat{\tau}_{\text{obs}}|\}) / (B + 1)$.
    pub two_sided_p_value: f64,
    /// Number of completed random treatment permutations $B$.
    pub n_permutations: usize,
}

/// Compute cluster-robust standard error from a unit-level influence function $\phi \in \mathbb{R}^N$
/// satisfying $\hat{\tau} - \tau = \frac{1}{N}\sum_{i=1}^N \phi_i + o_p(N^{-1/2})$.
///
/// Aggregates cluster scores $\Phi_g = \sum_{i \in \mathcal{C}_g} \phi_i$ across $G \ge 2$ clusters:
/// $$\widehat{\operatorname{Var}}_{\text{CL}}(\hat{\tau}) = c_G \frac{1}{N^2}\sum_{g=1}^G \Phi_g^2,$$
/// where $c_G = \frac{G}{G - 1}$ when `small_sample_correction = true` (Cameron, Gelbach & Miller, 2011)
/// and $c_G = 1$ otherwise.
pub fn cluster_se_from_influence(
    influence: &[f64],
    clusters: &[usize],
    small_sample_correction: bool,
) -> Result<f64> {
    let n = influence.len();
    if n == 0 {
        return Err(IpwError::EmptyInput {
            context: "inference::cluster_se_from_influence".to_string(),
        });
    }
    if clusters.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: clusters.len(),
            context: "inference::cluster_se_from_influence clusters".to_string(),
        });
    }

    let mut cluster_sums: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for (idx, (&phi_i, &cid)) in influence.iter().zip(clusters.iter()).enumerate() {
        if !phi_i.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "inference::cluster_se_from_influence".to_string(),
                index: Some(idx),
            });
        }
        let entry = cluster_sums.entry(cid).or_insert((0.0, 0.0));
        let t = entry.0 + phi_i;
        if entry.0.abs() >= phi_i.abs() {
            entry.1 += (entry.0 - t) + phi_i;
        } else {
            entry.1 += (phi_i - t) + entry.0;
        }
        entry.0 = t;
    }

    let g = cluster_sums.len();
    if g < 2 {
        return Err(IpwError::InvalidParameter {
            name: "clusters".to_string(),
            detail: format!("cluster-robust SE requires at least 2 clusters, got {g}"),
        });
    }

    let mut sq_acc = NeumaierAccumulator::new();
    for &(s, c) in cluster_sums.values() {
        let v = s + c;
        sq_acc.add(v * v);
    }
    let nf = n as f64;
    let mut var = sq_acc.finish() / (nf * nf);
    if small_sample_correction {
        var *= (g as f64) / ((g - 1) as f64);
    }
    Ok(var.max(0.0).sqrt())
}

/// Build a full [`InferenceSummary`] using cluster-robust influence-function standard errors.
pub fn cluster_inference_from_influence(
    estimate: f64,
    influence: &[f64],
    clusters: &[usize],
    small_sample_correction: bool,
    alpha: f64,
) -> Result<InferenceSummary> {
    let se = cluster_se_from_influence(influence, clusters, small_sample_correction)?;
    InferenceSummary::from_estimate_se(estimate, se, alpha)
}

fn linear_quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let m = sorted.len();
    if m == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((m - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_bootstrap_draws(
    estimate: f64,
    mut draws: Vec<f64>,
    n_requested: usize,
    alpha: f64,
) -> Result<BootstrapSummary> {
    if draws.len() < 2 {
        return Err(IpwError::ConvergenceFailed {
            algorithm: "bootstrap".to_string(),
            iterations: n_requested,
            residual: f64::NAN,
        });
    }
    let (mean, var) = welford_mean_var(&draws)?;
    let boot_se = var.max(0.0).sqrt();
    let normal_inference = InferenceSummary::from_estimate_se(estimate, boot_se, alpha)?;

    // Center draws at 0 via (tau^* - mean_boot) to test H0: tau = 0.
    let abs_est = estimate.abs();
    let extreme = draws
        .iter()
        .filter(|&&d| (d - mean).abs() >= abs_est)
        .count();
    let empirical_p_value = ((extreme + 1) as f64) / ((draws.len() + 1) as f64);

    draws.sort_by(|a, b| a.total_cmp(b));
    let ci_lo = linear_quantile_sorted(&draws, 0.5 * alpha);
    let ci_hi = linear_quantile_sorted(&draws, 1.0 - 0.5 * alpha);

    Ok(BootstrapSummary {
        estimate,
        bootstrap_se: boot_se,
        bootstrap_mean: mean,
        percentile_ci_lower: ci_lo,
        percentile_ci_upper: ci_hi,
        normal_inference,
        empirical_p_value,
        n_requested,
        n_completed: draws.len(),
    })
}

/// Fast Rademacher wild multiplier bootstrap over an estimator's influence function
/// (supports both i.i.d. unit-level multipliers when `clusters = None` and cluster-level
/// wild multipliers when `clusters = Some(cluster_ids)`).
pub fn multiplier_bootstrap_influence(
    estimate: f64,
    influence: &[f64],
    clusters: Option<&[usize]>,
    n_boot: usize,
    seed: u64,
    alpha: f64,
) -> Result<BootstrapSummary> {
    let n = influence.len();
    if n < 2 {
        return Err(IpwError::EmptyInput {
            context: "inference::multiplier_bootstrap_influence requires N >= 2".to_string(),
        });
    }
    if n_boot < 2 {
        return Err(IpwError::InvalidParameter {
            name: "n_boot".to_string(),
            detail: format!("must be >= 2, got {n_boot}"),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {alpha}"),
        });
    }
    for (idx, &v) in influence.iter().enumerate() {
        if !v.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "inference::multiplier_bootstrap_influence".to_string(),
                index: Some(idx),
            });
        }
    }

    // Group into cluster sums if cluster IDs are supplied, otherwise unit-level terms.
    let terms: Vec<f64> = if let Some(cids) = clusters {
        if cids.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: cids.len(),
                context: "inference::multiplier_bootstrap_influence clusters".to_string(),
            });
        }
        let mut map: BTreeMap<usize, f64> = BTreeMap::new();
        for (&phi_i, &cid) in influence.iter().zip(cids.iter()) {
            *map.entry(cid).or_insert(0.0) += phi_i;
        }
        if map.len() < 2 {
            return Err(IpwError::InvalidParameter {
                name: "clusters".to_string(),
                detail: "cluster multiplier bootstrap requires at least 2 clusters".to_string(),
            });
        }
        map.into_values().collect()
    } else {
        influence.to_vec()
    };

    let rademacher_sum = |terms_slice: &[f64], rng: &mut Xoshiro256StarStar| -> f64 {
        let mut acc0 = 0.0_f64;
        let mut acc1 = 0.0_f64;
        let mut acc2 = 0.0_f64;
        let mut acc3 = 0.0_f64;
        let mut chunks64 = terms_slice.chunks_exact(64);
        for block in &mut chunks64 {
            let mut bits = rng.next_u64();
            let mut c4 = block.chunks_exact(4);
            for quad in &mut c4 {
                acc0 += if (bits & 1) == 0 { quad[0] } else { -quad[0] };
                acc1 += if (bits & 2) == 0 { quad[1] } else { -quad[1] };
                acc2 += if (bits & 4) == 0 { quad[2] } else { -quad[2] };
                acc3 += if (bits & 8) == 0 { quad[3] } else { -quad[3] };
                bits >>= 4;
            }
        }
        let rem = chunks64.remainder();
        if !rem.is_empty() {
            let mut bits = rng.next_u64();
            for &t in rem {
                acc0 += if (bits & 1) == 0 { t } else { -t };
                bits >>= 1;
            }
        }
        (acc0 + acc1) + (acc2 + acc3)
    };

    let nf = n as f64;
    let n_threads = worker_count(n_boot, 64);
    let draws: Vec<f64> = if n_threads == 1 {
        let mut out = Vec::with_capacity(n_boot);
        for b in 0..n_boot {
            let mut rng = Xoshiro256StarStar::seed_from_u64(
                seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
            );
            let acc = rademacher_sum(&terms, &mut rng);
            out.push(estimate + acc / nf);
        }
        out
    } else {
        let chunk = n_boot.div_ceil(n_threads);
        let rad_ref = &rademacher_sum;
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for th in 0..n_threads {
                let start = th * chunk;
                if start >= n_boot {
                    break;
                }
                let end = (start + chunk).min(n_boot);
                let terms_ref = &terms;
                handles.push(s.spawn(move || {
                    let mut part = Vec::with_capacity(end - start);
                    for b in start..end {
                        let mut rng = Xoshiro256StarStar::seed_from_u64(
                            seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
                        );
                        let acc = rad_ref(terms_ref, &mut rng);
                        part.push(estimate + acc / nf);
                    }
                    part
                }));
            }
            let mut all = Vec::with_capacity(n_boot);
            for h in handles {
                if let Ok(mut p) = h.join() {
                    all.append(&mut p);
                }
            }
            all
        })
    };

    summarize_bootstrap_draws(estimate, draws, n_boot, alpha)
}

/// Pre-allocated per-thread scratch workspace eliminating per-replicate `ObservationalData`
/// heap allocations inside stratified bootstrap loops.
struct BootstrapScratch {
    idx_buf: Vec<usize>,
    sub_data: Option<ObservationalData>,
}

impl BootstrapScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            idx_buf: Vec::with_capacity(n),
            sub_data: None,
        }
    }

    fn resample<'a>(&'a mut self, data: &ObservationalData) -> Result<&'a ObservationalData> {
        match self.sub_data.as_mut() {
            Some(sub) => {
                data.fill_subset_into(&self.idx_buf, sub)?;
            }
            None => {
                self.sub_data = Some(data.subset_trusted(&self.idx_buf)?);
            }
        }
        // Guaranteed `Some` immediately above.
        self.sub_data.as_ref().ok_or_else(|| IpwError::EmptyInput {
            context: "inference::BootstrapScratch".to_string(),
        })
    }
}

/// Pre-allocated per-thread scratch workspace eliminating per-replicate data clones
/// inside Fisher randomization / permutation Monte Carlo loops.
struct PermutationScratch {
    perm_data: ObservationalData,
}

impl PermutationScratch {
    fn from_data(data: &ObservationalData) -> Self {
        Self {
            perm_data: data.clone(),
        }
    }
}

fn fill_stratified_resample_indices(
    treated_idx: &[usize],
    control_idx: &[usize],
    rng: &mut Xoshiro256StarStar,
    out: &mut Vec<usize>,
) {
    out.clear();
    let n1 = treated_idx.len();
    let n0 = control_idx.len();
    for _ in 0..n1 {
        out.push(treated_idx[(rng.next_u64() as usize) % n1]);
    }
    for _ in 0..n0 {
        out.push(control_idx[(rng.next_u64() as usize) % n0]);
    }
}

fn run_parallel_stratified_bootstrap<F>(
    data: &ObservationalData,
    full_estimate: f64,
    n_boot: usize,
    seed: u64,
    alpha: f64,
    eval_fn: F,
) -> Result<BootstrapSummary>
where
    F: Fn(&ObservationalData) -> Result<f64> + Sync,
{
    if n_boot < 2 {
        return Err(IpwError::InvalidParameter {
            name: "n_boot".to_string(),
            detail: format!("must be >= 2, got {n_boot}"),
        });
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {alpha}"),
        });
    }

    let n = data.n_obs();
    let d = data.d();
    let treated_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 1).collect();
    let control_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 0).collect();

    let n_threads = worker_count(n_boot, 4);
    let draws: Vec<f64> = if n_threads == 1 {
        let mut out = Vec::with_capacity(n_boot);
        let mut scratch = BootstrapScratch::with_capacity(n);
        for b in 0..n_boot {
            let mut rng = Xoshiro256StarStar::seed_from_u64(
                seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
            );
            fill_stratified_resample_indices(
                &treated_idx,
                &control_idx,
                &mut rng,
                &mut scratch.idx_buf,
            );
            if let Ok(sub) = scratch.resample(data) {
                if let Ok(val) = eval_fn(sub) {
                    if val.is_finite() {
                        out.push(val);
                    }
                }
            }
        }
        out
    } else {
        let chunk = n_boot.div_ceil(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for th in 0..n_threads {
                let start = th * chunk;
                if start >= n_boot {
                    break;
                }
                let end = (start + chunk).min(n_boot);
                let t_ref = &treated_idx;
                let c_ref = &control_idx;
                let eval_ref = &eval_fn;
                handles.push(s.spawn(move || {
                    let mut part = Vec::with_capacity(end - start);
                    let mut scratch = BootstrapScratch::with_capacity(n);
                    for b in start..end {
                        let mut rng = Xoshiro256StarStar::seed_from_u64(
                            seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
                        );
                        fill_stratified_resample_indices(
                            t_ref,
                            c_ref,
                            &mut rng,
                            &mut scratch.idx_buf,
                        );
                        if let Ok(sub) = scratch.resample(data) {
                            if let Ok(val) = eval_ref(sub) {
                                if val.is_finite() {
                                    part.push(val);
                                }
                            }
                        }
                    }
                    part
                }));
            }
            let mut all = Vec::with_capacity(n_boot);
            for h in handles {
                if let Ok(mut p) = h.join() {
                    all.append(&mut p);
                }
            }
            all
        })
    };

    summarize_bootstrap_draws(full_estimate, draws, n_boot, alpha)
}

/// Stratified nonparametric pairs bootstrap for [`estimate_ipw`], refitting the
/// first-stage logistic propensity model on each resample across CPU threads.
pub fn bootstrap_ipw(
    data: &ObservationalData,
    config: &IpwConfig,
    n_boot: usize,
    seed: u64,
) -> Result<BootstrapSummary> {
    let full = estimate_ipw(data, config)?;
    run_parallel_stratified_bootstrap(
        data,
        full.inference_m_est.estimate,
        n_boot,
        seed,
        config.alpha,
        |sub| Ok(estimate_ipw(sub, config)?.inference_m_est.estimate),
    )
}

/// Stratified nonparametric pairs bootstrap for [`estimate_aipw`], refitting both
/// propensity and outcome nuisance models on each resample across CPU threads.
pub fn bootstrap_aipw(
    data: &ObservationalData,
    config: &AipwConfig,
    n_boot: usize,
    seed: u64,
) -> Result<BootstrapSummary> {
    let full = estimate_aipw(data, config)?;
    run_parallel_stratified_bootstrap(
        data,
        full.inference_eif.estimate,
        n_boot,
        seed,
        config.alpha,
        |sub| Ok(estimate_aipw(sub, config)?.inference_eif.estimate),
    )
}

/// Stratified nonparametric pairs bootstrap for [`estimate_entropy_balance`], re-solving
/// the unconstrained dual Newton-Raphson problem on each resample across CPU threads.
pub fn bootstrap_entropy_balance(
    data: &ObservationalData,
    config: &EntropyBalanceConfig,
    n_boot: usize,
    seed: u64,
) -> Result<BootstrapSummary> {
    let full = estimate_entropy_balance(data, config)?;
    run_parallel_stratified_bootstrap(
        data,
        full.inference_m_est.estimate,
        n_boot,
        seed,
        config.alpha,
        |sub| {
            Ok(estimate_entropy_balance(sub, config)?
                .inference_m_est
                .estimate)
        },
    )
}

/// Fisher randomization / permutation test permuting treatment assignments $D$
/// (preserving marginal counts $N_1, N_0$) for [`estimate_ipw`].
pub fn permutation_test_ipw(
    data: &ObservationalData,
    config: &IpwConfig,
    n_permutations: usize,
    seed: u64,
) -> Result<PermutationSummary> {
    let obs = estimate_ipw(data, config)?.inference_m_est.estimate;
    run_parallel_permutation(data, obs, n_permutations, seed, |perm_data| {
        Ok(estimate_ipw(perm_data, config)?.inference_m_est.estimate)
    })
}

/// Fisher randomization / permutation test permuting treatment assignments $D$
/// (preserving marginal counts $N_1, N_0$) for [`estimate_aipw`].
pub fn permutation_test_aipw(
    data: &ObservationalData,
    config: &AipwConfig,
    n_permutations: usize,
    seed: u64,
) -> Result<PermutationSummary> {
    let obs = estimate_aipw(data, config)?.inference_eif.estimate;
    run_parallel_permutation(data, obs, n_permutations, seed, |perm_data| {
        Ok(estimate_aipw(perm_data, config)?.inference_eif.estimate)
    })
}

fn run_parallel_permutation<F>(
    data: &ObservationalData,
    observed_estimate: f64,
    n_permutations: usize,
    seed: u64,
    eval_fn: F,
) -> Result<PermutationSummary>
where
    F: Fn(&ObservationalData) -> Result<f64> + Sync,
{
    if n_permutations < 2 {
        return Err(IpwError::InvalidParameter {
            name: "n_permutations".to_string(),
            detail: format!("must be >= 2, got {n_permutations}"),
        });
    }

    let d_orig = data.d();
    let n_threads = worker_count(n_permutations, 4);
    let null_draws: Vec<f64> = if n_threads == 1 {
        let mut out = Vec::with_capacity(n_permutations);
        let mut scratch = PermutationScratch::from_data(data);
        for b in 0..n_permutations {
            let mut rng = Xoshiro256StarStar::seed_from_u64(
                seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
            );
            let d_buf = scratch.perm_data.reset_treatment_for_permutation(d_orig);
            rng.shuffle(d_buf);
            if let Ok(val) = eval_fn(&scratch.perm_data) {
                if val.is_finite() {
                    out.push(val);
                }
            }
        }
        out
    } else {
        let chunk = n_permutations.div_ceil(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for th in 0..n_threads {
                let start = th * chunk;
                if start >= n_permutations {
                    break;
                }
                let end = (start + chunk).min(n_permutations);
                let eval_ref = &eval_fn;
                handles.push(s.spawn(move || {
                    let mut part = Vec::with_capacity(end - start);
                    let mut scratch = PermutationScratch::from_data(data);
                    for b in start..end {
                        let mut rng = Xoshiro256StarStar::seed_from_u64(
                            seed.wrapping_add((b as u64).wrapping_mul(GOLDEN_GAMMA)),
                        );
                        let d_buf = scratch.perm_data.reset_treatment_for_permutation(d_orig);
                        rng.shuffle(d_buf);
                        if let Ok(val) = eval_ref(&scratch.perm_data) {
                            if val.is_finite() {
                                part.push(val);
                            }
                        }
                    }
                    part
                }));
            }
            let mut all = Vec::with_capacity(n_permutations);
            for h in handles {
                if let Ok(mut p) = h.join() {
                    all.append(&mut p);
                }
            }
            all
        })
    };

    if null_draws.len() < 2 {
        return Err(IpwError::ConvergenceFailed {
            algorithm: "permutation_test".to_string(),
            iterations: n_permutations,
            residual: f64::NAN,
        });
    }

    let (_, null_var) = welford_mean_var(&null_draws)?;
    let null_sd = null_var.max(0.0).sqrt();
    let randomization_z = if null_sd > 0.0 {
        observed_estimate / null_sd
    } else if observed_estimate == 0.0 {
        0.0
    } else {
        observed_estimate.signum() * f64::INFINITY
    };
    let abs_obs = observed_estimate.abs();
    let extreme = null_draws.iter().filter(|&&v| v.abs() >= abs_obs).count();
    let two_sided_p_value = ((extreme + 1) as f64) / ((null_draws.len() + 1) as f64);

    Ok(PermutationSummary {
        observed_estimate,
        null_sd,
        randomization_z,
        two_sided_p_value,
        n_permutations: null_draws.len(),
    })
}
