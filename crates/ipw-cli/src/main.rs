//! Zero-dependency production CLI front-end for `ipw-core`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ipw_core::io::{stream_observational_csv, JsonValue, StreamingCsvReader};
use ipw_core::linalg::neumaier_sum;
use ipw_core::{
    compute_balance, compute_balance_batch, estimate_aipw, estimate_aipw_from_propensity_cached,
    estimate_entropy_balance, estimate_ipw, estimate_ipw_from_propensity, estimate_matching,
    estimate_matching_from_propensity, fit_propensity_logistic, format_love_plot_ascii,
    generate_synthetic_cohort, num_threads, set_num_threads, AipwConfig, AipwEstimate,
    AipwOutcomeCache, BalanceConfig, BalanceDiagnostics, BiasAdjustWeighting, DistanceMetric,
    DualSolveResult, EntropyBalanceConfig, EntropyBalanceEstimate, Estimand, InferenceSummary,
    IpwConfig, IpwEstimate, IpwNormalization, LogisticConfig, MatchingConfig, MatchingEstimate,
    MomentOrder, ObservationalData, OutcomeModelSpec, PropensityModel, SmdDenominator,
    SyntheticDgpConfig, TrimPolicy,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "ipw {VERSION} — Causal Health Econometrics in Pure Base Rust (zero external crates)\n\
         \n\
         USAGE:\n\
         \tipw <COMMAND> [OPTIONS]\n\
         \n\
         PRODUCTION COMMANDS:\n\
         \testimate   Run full causal suite (PS MLE, IPW, AIPW, EBal, Matching, Balance) on CSV\n\
         \tparity     Run complete 1e-9 parity verification suite on CSV -> machine-readable JSON\n\
         \tbench      Run cold + warm multi-run timing benchmark on CSV -> JSON summary\n\
         \tdemo       Run self-contained synthetic health-econometrics demo with Love plot\n\
         \n\
         ESTIMATOR SUBCOMMANDS:\n\
         \tinfo       Print library metadata and supported estimators (JSON)\n\
         \tps         Fit logistic propensity score MLE\n\
         \tipw        Estimate Horvitz-Thompson / Hajek IPW (ATE, ATT, ATC, ATO)\n\
         \taipw       Estimate Robins-Rotnitzky-Zhao (1994) Doubly Robust AIPW\n\
         \tebal       Estimate Hainmueller (2012) Entropy Balancing weights & effects\n\
         \tmatch      Estimate Abadie-Imbens (2006/2011) bias-corrected k-NN matching\n\
         \tbalance    Compute pre/post SMD, VR, KS, and Love-plot diagnostics\n\
         \tversion    Print version string\n\
         \thelp       Show this help message\n\
         \n\
         COMMON OPTIONS:\n\
         \t--input <PATH>               Input CSV path\n\
         \t--output <PATH>              Optional output JSON file path\n\
         \t--threads <N>                Worker threads (default: available CPU cores)\n\
         \t--runs <N>                   Warm benchmark iterations for `bench` (default: 3)\n\
         \t--outcome <COL>              Outcome column name (auto-detected if omitted)\n\
         \t--treatment <COL>            Binary treatment column name (auto-detected if omitted)\n\
         \t--covariates <C1,C2,...>     Covariate columns (auto-detected if omitted)\n\
         \t--weight <COL>               Optional base/sampling weight column\n\
         \t--drop-missing               Drop rows with missing/non-numeric entries\n\
         \t--estimand <ate|att|atc|ato> Target causal estimand\n\
         \t--alpha <FLOAT>              Significance level for Wald CIs (default 0.05)\n\
         \t--ridge <FLOAT>              Optional L2 penalty on logistic slopes (default 0.0)"
    );
}

struct ArgMap {
    values: BTreeMap<String, String>,
    flags: BTreeMap<String, bool>,
}

impl ArgMap {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut values = BTreeMap::new();
        let mut flags = BTreeMap::new();
        let mut i = 0usize;
        while i < args.len() {
            let arg = &args[i];
            if !arg.starts_with("--") {
                return Err(format!("unexpected positional argument `{arg}`"));
            }
            if let Some((k, v)) = arg.split_once('=') {
                values.insert(k.to_string(), v.to_string());
                i += 1;
                continue;
            }
            match arg.as_str() {
                "--no-intercept"
                | "--drop-missing"
                | "--normalize-weights"
                | "--dof-correction"
                | "--love-plot"
                | "--include-matching"
                | "--no-matching"
                | "--mahalanobis"
                | "--quiet" => {
                    flags.insert(arg.clone(), true);
                    i += 1;
                }
                _ => {
                    let next = args
                        .get(i + 1)
                        .ok_or_else(|| format!("missing value for option `{arg}`"))?;
                    values.insert(arg.clone(), next.clone());
                    i += 2;
                }
            }
        }
        Ok(Self { values, flags })
    }

    fn require(&self, key: &str) -> Result<&str, String> {
        self.values
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| format!("missing required option `{key}`"))
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    fn flag(&self, key: &str) -> bool {
        self.flags.get(key).copied().unwrap_or(false)
    }

    fn get_f64(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.get(key) {
            Some(raw) => raw
                .parse::<f64>()
                .map_err(|_| format!("invalid float for `{key}`: `{raw}`")),
            None => Ok(default),
        }
    }

    fn get_usize(&self, key: &str, default: usize) -> Result<usize, String> {
        match self.get(key) {
            Some(raw) => raw
                .parse::<usize>()
                .map_err(|_| format!("invalid integer for `{key}`: `{raw}`")),
            None => Ok(default),
        }
    }

    fn get_u64(&self, key: &str, default: u64) -> Result<u64, String> {
        match self.get(key) {
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|_| format!("invalid integer for `{key}`: `{raw}`")),
            None => Ok(default),
        }
    }
}

fn configure_threads(args: &ArgMap) -> Result<usize, String> {
    if let Some(raw) = args.get("--threads") {
        let n = raw
            .parse::<usize>()
            .map_err(|_| format!("invalid integer for `--threads`: `{raw}`"))?;
        if n == 0 {
            return Err("`--threads` must be >= 1".to_string());
        }
        set_num_threads(n);
    } else {
        set_num_threads(0);
    }
    Ok(num_threads())
}

fn parse_estimand(raw: &str) -> Result<Estimand, String> {
    match raw.to_ascii_lowercase().as_str() {
        "ate" => Ok(Estimand::Ate),
        "att" => Ok(Estimand::Att),
        "atc" => Ok(Estimand::Atc),
        "ato" => Ok(Estimand::Ato),
        _ => Err(format!(
            "invalid estimand `{raw}`; expected one of ate, att, atc, ato"
        )),
    }
}

fn parse_trim_policy(raw: &str) -> Result<TrimPolicy, String> {
    let lower = raw.to_ascii_lowercase();
    if lower == "none" {
        return Ok(TrimPolicy::None);
    }
    if lower == "crump" || lower == "crump-optimal" {
        return Ok(TrimPolicy::CrumpOptimal);
    }
    if let Some(rest) = lower.strip_prefix("clip:") {
        let (a, b) = rest
            .split_once(',')
            .ok_or_else(|| format!("invalid clip policy `{raw}`; expected clip:min,max"))?;
        let min = a
            .parse::<f64>()
            .map_err(|_| format!("invalid clip min `{a}`"))?;
        let max = b
            .parse::<f64>()
            .map_err(|_| format!("invalid clip max `{b}`"))?;
        return Ok(TrimPolicy::Clip { min, max });
    }
    if let Some(rest) = lower.strip_prefix("drop:") {
        let (a, b) = rest
            .split_once(',')
            .ok_or_else(|| format!("invalid drop policy `{raw}`; expected drop:min,max"))?;
        let min = a
            .parse::<f64>()
            .map_err(|_| format!("invalid drop min `{a}`"))?;
        let max = b
            .parse::<f64>()
            .map_err(|_| format!("invalid drop max `{b}`"))?;
        return Ok(TrimPolicy::Drop { min, max });
    }
    Err(format!(
        "invalid trim policy `{raw}`; expected none, crump, clip:min,max, or drop:min,max"
    ))
}

fn is_reserved_non_covariate(col_lower: &str) -> bool {
    matches!(
        col_lower,
        "id" | "unit_id"
            | "obs_id"
            | "row_id"
            | "tract_fips"
            | "county_fips"
            | "state_fips"
            | "prvdr_id"
            | "hospital_id"
            | "cluster"
            | "cluster_id"
            | "weight"
            | "base_weight"
            | "sampling_weight"
            | "e_true"
            | "true_ps"
            | "ps_true"
            | "true_propensity"
            | "y0"
            | "y1"
            | "tau_true"
            | "ite"
            | "ite_true"
    )
}

fn detect_csv_columns(
    path: &Path,
    outcome_opt: Option<&str>,
    treatment_opt: Option<&str>,
    covs_opt: Option<&str>,
    weight_opt: Option<&str>,
) -> Result<(String, String, Vec<String>), String> {
    let reader = StreamingCsvReader::from_path(path).map_err(|e| e.to_string())?;
    let headers = reader.headers();

    let find_ci = |candidates: &[&str]| -> Option<String> {
        for cand in candidates {
            if let Some(h) = headers.iter().find(|h| h.eq_ignore_ascii_case(cand)) {
                return Some(h.clone());
            }
        }
        None
    };

    let outcome = match outcome_opt {
        Some(col) => col.to_string(),
        None => find_ci(&["y", "outcome", "target", "hcost", "log_std_pay_per_stay"]).ok_or_else(
            || "could not auto-detect outcome column; pass `--outcome <COL>`".to_string(),
        )?,
    };

    let treatment = match treatment_opt {
        Some(col) => col.to_string(),
        None => find_ci(&[
            "d",
            "treatment",
            "treat",
            "t",
            "w",
            "a",
            "high_dual",
            "high_pov",
        ])
        .ok_or_else(|| {
            "could not auto-detect treatment column; pass `--treatment <COL>`".to_string()
        })?,
    };

    let covs: Vec<String> = match covs_opt {
        Some(raw) => raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        None => {
            let mut candidates: Vec<String> = headers
                .iter()
                .filter(|h| {
                    let hs = h.as_str();
                    if hs == outcome || hs == treatment {
                        return false;
                    }
                    if let Some(w) = weight_opt {
                        if hs == w {
                            return false;
                        }
                    }
                    !is_reserved_non_covariate(&hs.to_ascii_lowercase())
                })
                .cloned()
                .collect();
            // If canonical x1, x2, ... columns are present alongside other columns, keep all non-reserved.
            if candidates.is_empty() {
                candidates = headers
                    .iter()
                    .filter(|h| h.as_str() != outcome && h.as_str() != treatment)
                    .cloned()
                    .collect();
            }
            candidates
        }
    };

    if covs.is_empty() {
        return Err("no covariate columns found; pass `--covariates <C1,C2,...>`".to_string());
    }
    Ok((outcome, treatment, covs))
}

fn load_dataset(args: &ArgMap) -> Result<ObservationalData, String> {
    let input = args.require("--input")?;
    let path = Path::new(input);
    let weight = args.get("--weight");
    let drop_missing = args.flag("--drop-missing");
    let (outcome, treatment, covs) = detect_csv_columns(
        path,
        args.get("--outcome"),
        args.get("--treatment"),
        args.get("--covariates"),
        weight,
    )?;
    stream_observational_csv(path, &outcome, &treatment, &covs, weight, drop_missing)
        .map_err(|e| e.to_string())
}

fn emit_json(val: &JsonValue, output_path: Option<&str>, quiet: bool) -> Result<(), String> {
    let pretty = val.to_json_pretty();
    if let Some(path_str) = output_path {
        let p = Path::new(path_str);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create output directory: {e}"))?;
            }
        }
        fs::write(p, format!("{pretty}\n"))
            .map_err(|e| format!("failed to write `{path_str}`: {e}"))?;
    }
    if !quiet {
        println!("{pretty}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// JSON serialization helpers
// ---------------------------------------------------------------------------

fn f64_vec_to_json(v: &[f64]) -> JsonValue {
    JsonValue::Array(v.iter().map(|&x| JsonValue::Number(x)).collect())
}

fn str_vec_to_json(v: &[String]) -> JsonValue {
    JsonValue::Array(v.iter().map(|s| JsonValue::String(s.clone())).collect())
}

fn inference_to_json(inf: &InferenceSummary) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert("estimate".to_string(), JsonValue::Number(inf.estimate));
    obj.insert("std_error".to_string(), JsonValue::Number(inf.std_error));
    obj.insert("z_stat".to_string(), JsonValue::Number(inf.z_stat));
    obj.insert("p_value".to_string(), JsonValue::Number(inf.p_value));
    obj.insert("ci_lower".to_string(), JsonValue::Number(inf.ci_lower));
    obj.insert("ci_upper".to_string(), JsonValue::Number(inf.ci_upper));
    obj.insert("alpha".to_string(), JsonValue::Number(inf.alpha));
    JsonValue::Object(obj)
}

fn propensity_to_json(model: &PropensityModel) -> JsonValue {
    let mut params = Vec::with_capacity(model.coefficients.len());
    for i in 0..model.coefficients.len() {
        let mut p = BTreeMap::new();
        p.insert(
            "name".to_string(),
            JsonValue::String(model.parameter_names[i].clone()),
        );
        p.insert("coef".to_string(), JsonValue::Number(model.coefficients[i]));
        p.insert("se_mle".to_string(), JsonValue::Number(model.se_mle[i]));
        p.insert("se_hc0".to_string(), JsonValue::Number(model.se_hc0[i]));
        p.insert("z_stat".to_string(), JsonValue::Number(model.z_stats[i]));
        p.insert("p_value".to_string(), JsonValue::Number(model.p_values[i]));
        params.push(JsonValue::Object(p));
    }

    let mut obj = BTreeMap::new();
    obj.insert(
        "parameter_names".to_string(),
        str_vec_to_json(&model.parameter_names),
    );
    obj.insert(
        "coefficients".to_string(),
        f64_vec_to_json(&model.coefficients),
    );
    obj.insert("se_mle".to_string(), f64_vec_to_json(&model.se_mle));
    obj.insert("se_hc0".to_string(), f64_vec_to_json(&model.se_hc0));
    obj.insert("z_stats".to_string(), f64_vec_to_json(&model.z_stats));
    obj.insert("p_values".to_string(), f64_vec_to_json(&model.p_values));
    obj.insert("parameters".to_string(), JsonValue::Array(params));
    obj.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(model.log_likelihood),
    );
    obj.insert(
        "null_log_likelihood".to_string(),
        JsonValue::Number(model.null_log_likelihood),
    );
    obj.insert("deviance".to_string(), JsonValue::Number(model.deviance));
    obj.insert(
        "mcfadden_r2".to_string(),
        JsonValue::Number(model.mcfadden_r2),
    );
    obj.insert("aic".to_string(), JsonValue::Number(model.aic));
    obj.insert("bic".to_string(), JsonValue::Number(model.bic));
    obj.insert(
        "brier_score".to_string(),
        JsonValue::Number(model.brier_score),
    );
    obj.insert("roc_auc".to_string(), JsonValue::Number(model.roc_auc));
    obj.insert(
        "iterations".to_string(),
        JsonValue::Integer(model.iterations as i64),
    );
    obj.insert(
        "grad_inf_norm".to_string(),
        JsonValue::Number(model.grad_inf_norm),
    );
    JsonValue::Object(obj)
}

fn ipw_to_json(res: &IpwEstimate) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "estimand".to_string(),
        JsonValue::String(res.estimand.as_str().to_string()),
    );
    obj.insert(
        "normalization".to_string(),
        JsonValue::String(match res.normalization {
            IpwNormalization::Hajek => "hajek".to_string(),
            IpwNormalization::HorvitzThompson => "horvitz_thompson".to_string(),
        }),
    );
    obj.insert("mu1".to_string(), JsonValue::Number(res.mu1));
    obj.insert("mu0".to_string(), JsonValue::Number(res.mu0));
    obj.insert(
        "estimate".to_string(),
        JsonValue::Number(res.inference_m_est.estimate),
    );
    obj.insert("se_m_est".to_string(), JsonValue::Number(res.se_m_est));
    obj.insert(
        "se_fixed_weights".to_string(),
        JsonValue::Number(res.se_fixed_weights),
    );
    obj.insert(
        "ci_lower".to_string(),
        JsonValue::Number(res.inference_m_est.ci_lower),
    );
    obj.insert(
        "ci_upper".to_string(),
        JsonValue::Number(res.inference_m_est.ci_upper),
    );
    obj.insert(
        "p_value".to_string(),
        JsonValue::Number(res.inference_m_est.p_value),
    );
    obj.insert(
        "inference_m_est".to_string(),
        inference_to_json(&res.inference_m_est),
    );
    obj.insert(
        "inference_fixed".to_string(),
        inference_to_json(&res.inference_fixed),
    );
    obj.insert(
        "ess_treated".to_string(),
        JsonValue::Number(res.weights.ess_treated),
    );
    obj.insert(
        "ess_control".to_string(),
        JsonValue::Number(res.weights.ess_control),
    );
    obj.insert(
        "n_trimmed".to_string(),
        JsonValue::Integer(res.weights.n_trimmed as i64),
    );
    JsonValue::Object(obj)
}

fn aipw_to_json(res: &AipwEstimate) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "estimand".to_string(),
        JsonValue::String(res.estimand.as_str().to_string()),
    );
    obj.insert("mu1".to_string(), JsonValue::Number(res.mu1));
    obj.insert("mu0".to_string(), JsonValue::Number(res.mu0));
    obj.insert(
        "estimate".to_string(),
        JsonValue::Number(res.inference_eif.estimate),
    );
    obj.insert("se_eif".to_string(), JsonValue::Number(res.se_eif));
    obj.insert(
        "se_m_est".to_string(),
        match res.se_m_est {
            Some(v) => JsonValue::Number(v),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "ci_lower".to_string(),
        JsonValue::Number(res.inference_eif.ci_lower),
    );
    obj.insert(
        "ci_upper".to_string(),
        JsonValue::Number(res.inference_eif.ci_upper),
    );
    obj.insert(
        "p_value".to_string(),
        JsonValue::Number(res.inference_eif.p_value),
    );
    obj.insert(
        "inference_eif".to_string(),
        inference_to_json(&res.inference_eif),
    );
    obj.insert(
        "inference_m_est".to_string(),
        match &res.inference_m_est {
            Some(inf) => inference_to_json(inf),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "gamma_treated".to_string(),
        match &res.outcome_fit.gamma_treated {
            Some(g) => f64_vec_to_json(g),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "gamma_control".to_string(),
        match &res.outcome_fit.gamma_control {
            Some(g) => f64_vec_to_json(g),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "cross_fitted".to_string(),
        JsonValue::Bool(res.cross_fitted),
    );
    obj.insert(
        "ess_treated".to_string(),
        JsonValue::Number(res.ess_treated),
    );
    obj.insert(
        "ess_control".to_string(),
        JsonValue::Number(res.ess_control),
    );
    JsonValue::Object(obj)
}

fn dual_to_json(dual: &DualSolveResult, include_weights_head: bool) -> JsonValue {
    let mut obj = BTreeMap::new();
    let w_sum = neumaier_sum(&dual.weights);
    let w_min = dual.weights.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = dual
        .weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let w_sq: Vec<f64> = dual.weights.iter().map(|&w| w * w).collect();
    let w_l2 = neumaier_sum(&w_sq).sqrt();

    obj.insert(
        "dual_multipliers".to_string(),
        f64_vec_to_json(&dual.dual_multipliers),
    );
    obj.insert(
        "kl_divergence".to_string(),
        JsonValue::Number(dual.kl_divergence),
    );
    obj.insert(
        "iterations".to_string(),
        JsonValue::Integer(dual.iterations as i64),
    );
    obj.insert(
        "max_standardized_imbalance".to_string(),
        JsonValue::Number(dual.max_standardized_imbalance),
    );
    obj.insert(
        "max_raw_imbalance".to_string(),
        JsonValue::Number(dual.max_raw_imbalance),
    );
    obj.insert(
        "retained_constraints".to_string(),
        JsonValue::Integer(dual.retained_constraints as i64),
    );
    obj.insert(
        "dropped_collinear_constraints".to_string(),
        JsonValue::Integer(dual.dropped_collinear_constraints as i64),
    );
    obj.insert("ess".to_string(), JsonValue::Number(dual.ess));
    obj.insert("weight_sum".to_string(), JsonValue::Number(w_sum));
    obj.insert("weight_min".to_string(), JsonValue::Number(w_min));
    obj.insert("weight_max".to_string(), JsonValue::Number(w_max));
    obj.insert("weight_l2_norm".to_string(), JsonValue::Number(w_l2));
    if include_weights_head {
        let head_len = dual.weights.len().min(20);
        obj.insert(
            "weights_head".to_string(),
            f64_vec_to_json(&dual.weights[..head_len]),
        );
    }
    JsonValue::Object(obj)
}

fn ebal_to_json(res: &EntropyBalanceEstimate, include_weights_head: bool) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "estimand".to_string(),
        JsonValue::String(res.estimand.as_str().to_string()),
    );
    obj.insert("mu1".to_string(), JsonValue::Number(res.mu1));
    obj.insert("mu0".to_string(), JsonValue::Number(res.mu0));
    obj.insert(
        "estimate".to_string(),
        JsonValue::Number(res.inference_m_est.estimate),
    );
    obj.insert("se_m_est".to_string(), JsonValue::Number(res.se_m_est));
    obj.insert(
        "se_fixed_weights".to_string(),
        JsonValue::Number(res.se_fixed_weights),
    );
    obj.insert(
        "ci_lower".to_string(),
        JsonValue::Number(res.inference_m_est.ci_lower),
    );
    obj.insert(
        "ci_upper".to_string(),
        JsonValue::Number(res.inference_m_est.ci_upper),
    );
    obj.insert(
        "p_value".to_string(),
        JsonValue::Number(res.inference_m_est.p_value),
    );
    obj.insert(
        "inference_m_est".to_string(),
        inference_to_json(&res.inference_m_est),
    );
    obj.insert(
        "inference_fixed".to_string(),
        inference_to_json(&res.inference_fixed),
    );
    obj.insert(
        "ess_treated".to_string(),
        JsonValue::Number(res.ess_treated),
    );
    obj.insert(
        "ess_control".to_string(),
        JsonValue::Number(res.ess_control),
    );
    obj.insert(
        "control_dual".to_string(),
        match &res.control_dual {
            Some(d) => dual_to_json(d, include_weights_head),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "treated_dual".to_string(),
        match &res.treated_dual {
            Some(d) => dual_to_json(d, include_weights_head),
            None => JsonValue::Null,
        },
    );
    JsonValue::Object(obj)
}

fn matching_to_json(res: &MatchingEstimate) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "estimand".to_string(),
        JsonValue::String(res.estimand.as_str().to_string()),
    );
    obj.insert(
        "estimate".to_string(),
        JsonValue::Number(res.inference_population.estimate),
    );
    obj.insert(
        "estimate_uncorrected".to_string(),
        JsonValue::Number(res.estimate_uncorrected),
    );
    obj.insert(
        "bias_correction".to_string(),
        JsonValue::Number(res.bias_correction),
    );
    obj.insert(
        "se_ai_population".to_string(),
        JsonValue::Number(res.se_ai_population),
    );
    obj.insert(
        "se_ai_sample".to_string(),
        JsonValue::Number(res.se_ai_sample),
    );
    obj.insert(
        "se_ai_2016_ps".to_string(),
        match res.se_ai_2016_ps {
            Some(v) => JsonValue::Number(v),
            None => JsonValue::Null,
        },
    );
    obj.insert(
        "inference_population".to_string(),
        inference_to_json(&res.inference_population),
    );
    obj.insert(
        "inference_sample".to_string(),
        inference_to_json(&res.inference_sample),
    );
    obj.insert(
        "n_matched_treated".to_string(),
        JsonValue::Integer(res.n_matched_treated as i64),
    );
    obj.insert(
        "n_matched_control".to_string(),
        JsonValue::Integer(res.n_matched_control as i64),
    );
    obj.insert(
        "dropped_units".to_string(),
        JsonValue::Integer(res.dropped_units as i64),
    );
    obj.insert(
        "mean_match_distance".to_string(),
        JsonValue::Number(res.mean_match_distance),
    );
    obj.insert(
        "max_match_distance".to_string(),
        JsonValue::Number(res.max_match_distance),
    );
    JsonValue::Object(obj)
}

fn balance_to_json(diag: &BalanceDiagnostics, include_rows: bool) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        "max_abs_smd_pre".to_string(),
        JsonValue::Number(diag.max_abs_smd_pre),
    );
    obj.insert(
        "max_abs_smd_post".to_string(),
        JsonValue::Number(diag.max_abs_smd_post),
    );
    obj.insert(
        "mean_abs_smd_pre".to_string(),
        JsonValue::Number(diag.mean_abs_smd_pre),
    );
    obj.insert(
        "mean_abs_smd_post".to_string(),
        JsonValue::Number(diag.mean_abs_smd_post),
    );
    obj.insert(
        "share_below_0_10_pre".to_string(),
        JsonValue::Number(diag.share_below_threshold_pre),
    );
    obj.insert(
        "share_below_0_10_post".to_string(),
        JsonValue::Number(diag.share_below_threshold_post),
    );
    obj.insert(
        "ess_treated".to_string(),
        JsonValue::Number(diag.ess_treated),
    );
    obj.insert(
        "ess_control".to_string(),
        JsonValue::Number(diag.ess_control),
    );
    if include_rows {
        let mut rows_json = Vec::with_capacity(diag.rows.len());
        for r in &diag.rows {
            let mut o = BTreeMap::new();
            o.insert("name".to_string(), JsonValue::String(r.name.clone()));
            o.insert(
                "mean_treated_pre".to_string(),
                JsonValue::Number(r.mean_treated_pre),
            );
            o.insert(
                "mean_control_pre".to_string(),
                JsonValue::Number(r.mean_control_pre),
            );
            o.insert(
                "mean_treated_post".to_string(),
                JsonValue::Number(r.mean_treated_post),
            );
            o.insert(
                "mean_control_post".to_string(),
                JsonValue::Number(r.mean_control_post),
            );
            o.insert("smd_pre".to_string(), JsonValue::Number(r.smd_pre));
            o.insert("smd_post".to_string(), JsonValue::Number(r.smd_post));
            o.insert("abs_smd_pre".to_string(), JsonValue::Number(r.abs_smd_pre));
            o.insert(
                "abs_smd_post".to_string(),
                JsonValue::Number(r.abs_smd_post),
            );
            o.insert(
                "variance_ratio_pre".to_string(),
                JsonValue::Number(r.variance_ratio_pre),
            );
            o.insert(
                "variance_ratio_post".to_string(),
                JsonValue::Number(r.variance_ratio_post),
            );
            o.insert("ks_pre".to_string(), JsonValue::Number(r.ks_pre));
            o.insert("ks_post".to_string(), JsonValue::Number(r.ks_post));
            rows_json.push(JsonValue::Object(o));
        }
        obj.insert("covariates".to_string(), JsonValue::Array(rows_json));
    }
    JsonValue::Object(obj)
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let m = sorted.len();
    if m % 2 == 1 {
        sorted[m / 2]
    } else {
        0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
    }
}

// ---------------------------------------------------------------------------
// Core production pipeline (reused by `estimate` and `bench`)
// ---------------------------------------------------------------------------

struct FullSuiteOutput {
    ps: PropensityModel,
    ipw_ate_hajek: IpwEstimate,
    ipw_ate_ht: IpwEstimate,
    ipw_att_hajek: IpwEstimate,
    ipw_ato_hajek: IpwEstimate,
    aipw_ate: AipwEstimate,
    aipw_att: AipwEstimate,
    aipw_ato: AipwEstimate,
    ebal_att: EntropyBalanceEstimate,
    ebal_ate: EntropyBalanceEstimate,
    match_ps_att: Option<MatchingEstimate>,
    match_mahal_att: Option<MatchingEstimate>,
    bal_ipw_ate: BalanceDiagnostics,
    bal_ato: BalanceDiagnostics,
    bal_ebal_att: BalanceDiagnostics,
    ps_mle_ms: f64,
    ipw_ms: f64,
    aipw_ms: f64,
    ebal_ms: f64,
    matching_ms: f64,
    balance_ms: f64,
}

fn run_core_pipeline(
    data: &ObservationalData,
    logistic_cfg: LogisticConfig,
    alpha: f64,
    run_ps_matching: bool,
    run_mahal_matching: bool,
) -> Result<FullSuiteOutput, String> {
    let t_ps = Instant::now();
    let ps = fit_propensity_logistic(data, &logistic_cfg).map_err(|e| e.to_string())?;
    let ps_mle_ms = t_ps.elapsed().as_secs_f64() * 1_000.0;

    let t_ipw = Instant::now();
    let ipw_ate_hajek = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_ate_ht = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::HorvitzThompson,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_att_hajek = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Att,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_ato_hajek = estimate_ipw_from_propensity(
        data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_ms = t_ipw.elapsed().as_secs_f64() * 1_000.0;

    let t_aipw = Instant::now();
    let mut aipw_cache = AipwOutcomeCache::new();
    let aipw_ate = estimate_aipw_from_propensity_cached(
        data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ate,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_att = estimate_aipw_from_propensity_cached(
        data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Att,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_ato = estimate_aipw_from_propensity_cached(
        data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ato,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_ms = t_aipw.elapsed().as_secs_f64() * 1_000.0;

    let t_ebal = Instant::now();
    let ebal_att = estimate_entropy_balance(
        data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            alpha,
            ..EntropyBalanceConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ebal_ate = estimate_entropy_balance(
        data,
        &EntropyBalanceConfig {
            estimand: Estimand::Ate,
            moment_order: MomentOrder::First,
            alpha,
            ..EntropyBalanceConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ebal_ms = t_ebal.elapsed().as_secs_f64() * 1_000.0;

    let t_match = Instant::now();
    let match_ps_att = if run_ps_matching {
        Some(
            estimate_matching_from_propensity(
                data,
                &ps,
                &MatchingConfig {
                    estimand: Estimand::Att,
                    metric: DistanceMetric::PropensityScore,
                    n_matches: 1,
                    variance_matches: 2,
                    bias_adjust: BiasAdjustWeighting::UnweightedArm,
                    logistic_config: logistic_cfg,
                    alpha,
                    ..MatchingConfig::default()
                },
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let match_mahal_att = if run_mahal_matching {
        Some(
            estimate_matching(
                data,
                &MatchingConfig {
                    estimand: Estimand::Att,
                    metric: DistanceMetric::Mahalanobis,
                    n_matches: 1,
                    variance_matches: 2,
                    bias_adjust: BiasAdjustWeighting::UnweightedArm,
                    logistic_config: logistic_cfg,
                    alpha,
                    ..MatchingConfig::default()
                },
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let matching_ms = t_match.elapsed().as_secs_f64() * 1_000.0;

    let t_bal = Instant::now();
    let mut bal_batch = compute_balance_batch(
        data,
        &[
            (
                ipw_ate_hajek.weights.w_treated.as_slice(),
                ipw_ate_hajek.weights.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Pooled,
                    ..BalanceConfig::default()
                },
            ),
            (
                ipw_ato_hajek.weights.w_treated.as_slice(),
                ipw_ato_hajek.weights.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Pooled,
                    ..BalanceConfig::default()
                },
            ),
            (
                ebal_att.w_treated.as_slice(),
                ebal_att.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Treated,
                    ..BalanceConfig::default()
                },
            ),
        ],
    )
    .map_err(|e| e.to_string())?;
    let bal_ebal_att = bal_batch.pop().ok_or("missing bal_ebal_att")?;
    let bal_ato = bal_batch.pop().ok_or("missing bal_ato")?;
    let bal_ipw_ate = bal_batch.pop().ok_or("missing bal_ipw_ate")?;
    let balance_ms = t_bal.elapsed().as_secs_f64() * 1_000.0;

    Ok(FullSuiteOutput {
        ps,
        ipw_ate_hajek,
        ipw_ate_ht,
        ipw_att_hajek,
        ipw_ato_hajek,
        aipw_ate,
        aipw_att,
        aipw_ato,
        ebal_att,
        ebal_ate,
        match_ps_att,
        match_mahal_att,
        bal_ipw_ate,
        bal_ato,
        bal_ebal_att,
        ps_mle_ms,
        ipw_ms,
        aipw_ms,
        ebal_ms,
        matching_ms,
        balance_ms,
    })
}

// ---------------------------------------------------------------------------
// Production CLI commands: `estimate`, `parity`, `bench`, `demo`
// ---------------------------------------------------------------------------

fn cmd_estimate(args: &ArgMap) -> Result<(), String> {
    let threads = configure_threads(args)?;
    let alpha = args.get_f64("--alpha", 0.05)?;
    let logistic_cfg = LogisticConfig {
        include_intercept: !args.flag("--no-intercept"),
        ridge_lambda: args.get_f64("--ridge", 0.0)?,
        alpha,
        ..LogisticConfig::default()
    };

    let t_total = Instant::now();
    let t_load = Instant::now();
    let data = load_dataset(args)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let run_ps_match = !args.flag("--no-matching");
    let run_mahal = if args.flag("--no-matching") {
        false
    } else if args.flag("--include-matching") || args.flag("--mahalanobis") {
        true
    } else {
        data.n_obs() <= 10_000
    };

    let t_comp = Instant::now();
    let suite = run_core_pipeline(&data, logistic_cfg, alpha, run_ps_match, run_mahal)?;
    let compute_ms = t_comp.elapsed().as_secs_f64() * 1_000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    let mut ipw_map = BTreeMap::new();
    ipw_map.insert("ate_hajek".to_string(), ipw_to_json(&suite.ipw_ate_hajek));
    ipw_map.insert("ate_ht".to_string(), ipw_to_json(&suite.ipw_ate_ht));
    ipw_map.insert("att_hajek".to_string(), ipw_to_json(&suite.ipw_att_hajek));
    ipw_map.insert("ato_hajek".to_string(), ipw_to_json(&suite.ipw_ato_hajek));

    let mut aipw_map = BTreeMap::new();
    aipw_map.insert("ate".to_string(), aipw_to_json(&suite.aipw_ate));
    aipw_map.insert("att".to_string(), aipw_to_json(&suite.aipw_att));
    aipw_map.insert("ato".to_string(), aipw_to_json(&suite.aipw_ato));

    let mut ebal_map = BTreeMap::new();
    ebal_map.insert("att".to_string(), ebal_to_json(&suite.ebal_att, false));
    ebal_map.insert("ate".to_string(), ebal_to_json(&suite.ebal_ate, false));

    let mut match_map = BTreeMap::new();
    if let Some(ref m_ps) = suite.match_ps_att {
        match_map.insert("att_ps_m1_bc".to_string(), matching_to_json(m_ps));
    }
    if let Some(ref m_mah) = suite.match_mahal_att {
        match_map.insert("att_mahalanobis_m1_bc".to_string(), matching_to_json(m_mah));
    }

    let mut bal_map = BTreeMap::new();
    bal_map.insert(
        "ipw_ate_hajek".to_string(),
        balance_to_json(&suite.bal_ipw_ate, true),
    );
    bal_map.insert(
        "ipw_ato_hajek".to_string(),
        balance_to_json(&suite.bal_ato, true),
    );
    bal_map.insert(
        "ebal_att".to_string(),
        balance_to_json(&suite.bal_ebal_att, true),
    );

    let mut timings = BTreeMap::new();
    timings.insert("load_ms".to_string(), JsonValue::Number(load_ms));
    timings.insert("compute_ms".to_string(), JsonValue::Number(compute_ms));
    timings.insert("ps_mle_ms".to_string(), JsonValue::Number(suite.ps_mle_ms));
    timings.insert("ipw_ms".to_string(), JsonValue::Number(suite.ipw_ms));
    timings.insert("aipw_ms".to_string(), JsonValue::Number(suite.aipw_ms));
    timings.insert("ebal_ms".to_string(), JsonValue::Number(suite.ebal_ms));
    timings.insert(
        "matching_ms".to_string(),
        JsonValue::Number(suite.matching_ms),
    );
    timings.insert(
        "balance_ms".to_string(),
        JsonValue::Number(suite.balance_ms),
    );

    let mut root = BTreeMap::new();
    root.insert(
        "command".to_string(),
        JsonValue::String("estimate".to_string()),
    );
    root.insert(
        "version".to_string(),
        JsonValue::String(VERSION.to_string()),
    );
    root.insert("threads".to_string(), JsonValue::Integer(threads as i64));
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    root.insert("n_obs".to_string(), JsonValue::Integer(data.n_obs() as i64));
    root.insert(
        "n_treated".to_string(),
        JsonValue::Integer(data.n_treated() as i64),
    );
    root.insert(
        "n_control".to_string(),
        JsonValue::Integer(data.n_control() as i64),
    );
    root.insert(
        "n_features".to_string(),
        JsonValue::Integer(data.n_features() as i64),
    );
    root.insert(
        "feature_names".to_string(),
        str_vec_to_json(data.feature_names()),
    );
    root.insert("timings_ms".to_string(), JsonValue::Object(timings));
    root.insert("propensity_mle".to_string(), propensity_to_json(&suite.ps));
    root.insert("ipw".to_string(), JsonValue::Object(ipw_map));
    root.insert("aipw".to_string(), JsonValue::Object(aipw_map));
    root.insert("entropy_balancing".to_string(), JsonValue::Object(ebal_map));
    root.insert("matching".to_string(), JsonValue::Object(match_map));
    root.insert("balance".to_string(), JsonValue::Object(bal_map));

    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_parity(args: &ArgMap) -> Result<(), String> {
    let threads = configure_threads(args)?;
    let alpha = args.get_f64("--alpha", 0.05)?;
    let logistic_cfg = LogisticConfig {
        include_intercept: !args.flag("--no-intercept"),
        ridge_lambda: args.get_f64("--ridge", 0.0)?,
        alpha,
        ..LogisticConfig::default()
    };

    let t_start = Instant::now();
    let data = load_dataset(args)?;

    // 1. Propensity Score Logistic MLE
    let ps = fit_propensity_logistic(&data, &logistic_cfg).map_err(|e| e.to_string())?;

    // 2. IPW Suite (HT & Hajek across ATE, ATT, ATC, ATO)
    let ipw_ate_ht = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::HorvitzThompson,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_ate_hajek = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ate,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_att_ht = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Att,
            normalization: IpwNormalization::HorvitzThompson,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_att_hajek = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Att,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_atc_hajek = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Atc,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ipw_ato_hajek = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            logistic_config: logistic_cfg,
            alpha,
            ..IpwConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    // 3. Doubly Robust AIPW Suite (RRZ 1994 canonical + Hajek-normalized, ATE/ATT/ATC/ATO)
    let mut aipw_cache = AipwOutcomeCache::new();
    let aipw_ate = estimate_aipw_from_propensity_cached(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ate,
            normalize_weights: false,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_ate_norm = estimate_aipw_from_propensity_cached(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ate,
            normalize_weights: true,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_att = estimate_aipw_from_propensity_cached(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Att,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_atc = estimate_aipw_from_propensity_cached(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Atc,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;
    let aipw_ato = estimate_aipw_from_propensity_cached(
        &data,
        &ps,
        &AipwConfig {
            estimand: Estimand::Ato,
            include_intercept: logistic_cfg.include_intercept,
            logistic_config: logistic_cfg,
            alpha,
            ..AipwConfig::default()
        },
        &mut aipw_cache,
    )
    .map_err(|e| e.to_string())?;

    // 4. Hainmueller (2012) Entropy Balancing (ATT M1, ATT M2, ATE M1)
    let ebal_att_m1 = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            alpha,
            ..EntropyBalanceConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let ebal_att_m2 = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::Second,
            alpha,
            ..EntropyBalanceConfig::default()
        },
    );
    let ebal_ate_m1 = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Ate,
            moment_order: MomentOrder::First,
            alpha,
            ..EntropyBalanceConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    // 5. Abadie & Imbens (2006/2011/2016) Matching Suite
    let m_att_mahal_uncorr = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            alpha,
            ..MatchingConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let m_att_mahal_bc = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            alpha,
            ..MatchingConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let m_ate_mahal_bc = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Ate,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            alpha,
            ..MatchingConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let m_att_ivar_bc = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::InverseVariance,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            alpha,
            ..MatchingConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let m_att_ps_uncorr = estimate_matching_from_propensity(
        &data,
        &ps,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::PropensityScore,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::None,
            logistic_config: logistic_cfg,
            alpha,
            ..MatchingConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;

    // 6. Love-Plot Balance Diagnostics (SMD, VR, KS, ESS)
    let mut bal_batch = compute_balance_batch(
        &data,
        &[
            (
                ipw_ate_hajek.weights.w_treated.as_slice(),
                ipw_ate_hajek.weights.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Pooled,
                    ..BalanceConfig::default()
                },
            ),
            (
                ipw_ato_hajek.weights.w_treated.as_slice(),
                ipw_ato_hajek.weights.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Pooled,
                    ..BalanceConfig::default()
                },
            ),
            (
                ebal_att_m1.w_treated.as_slice(),
                ebal_att_m1.w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Treated,
                    ..BalanceConfig::default()
                },
            ),
            (
                m_att_mahal_bc.implied_w_treated.as_slice(),
                m_att_mahal_bc.implied_w_control.as_slice(),
                BalanceConfig {
                    denominator: SmdDenominator::Treated,
                    ..BalanceConfig::default()
                },
            ),
        ],
    )
    .map_err(|e| e.to_string())?;
    let bal_match_att = bal_batch.pop().ok_or("missing bal_match_att")?;
    let bal_ebal_att = bal_batch.pop().ok_or("missing bal_ebal_att")?;
    let bal_ato = bal_batch.pop().ok_or("missing bal_ato")?;
    let bal_ipw_ate = bal_batch.pop().ok_or("missing bal_ipw_ate")?;

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    let mut ipw_map = BTreeMap::new();
    ipw_map.insert("ate_ht".to_string(), ipw_to_json(&ipw_ate_ht));
    ipw_map.insert("ate_hajek".to_string(), ipw_to_json(&ipw_ate_hajek));
    ipw_map.insert("att_ht".to_string(), ipw_to_json(&ipw_att_ht));
    ipw_map.insert("att_hajek".to_string(), ipw_to_json(&ipw_att_hajek));
    ipw_map.insert("atc_hajek".to_string(), ipw_to_json(&ipw_atc_hajek));
    ipw_map.insert("ato_hajek".to_string(), ipw_to_json(&ipw_ato_hajek));

    let mut aipw_map = BTreeMap::new();
    aipw_map.insert("ate".to_string(), aipw_to_json(&aipw_ate));
    aipw_map.insert("ate_normalized".to_string(), aipw_to_json(&aipw_ate_norm));
    aipw_map.insert("att".to_string(), aipw_to_json(&aipw_att));
    aipw_map.insert("atc".to_string(), aipw_to_json(&aipw_atc));
    aipw_map.insert("ato".to_string(), aipw_to_json(&aipw_ato));

    let mut ebal_map = BTreeMap::new();
    ebal_map.insert("att_m1".to_string(), ebal_to_json(&ebal_att_m1, true));
    ebal_map.insert(
        "att_m2".to_string(),
        match &ebal_att_m2 {
            Ok(est) => ebal_to_json(est, true),
            Err(err) => JsonValue::String(format!("infeasible: {err}")),
        },
    );
    ebal_map.insert("ate_m1".to_string(), ebal_to_json(&ebal_ate_m1, true));

    let mut match_map = BTreeMap::new();
    match_map.insert(
        "att_mahalanobis_m1_uncorr".to_string(),
        matching_to_json(&m_att_mahal_uncorr),
    );
    match_map.insert(
        "att_mahalanobis_m1_bc".to_string(),
        matching_to_json(&m_att_mahal_bc),
    );
    match_map.insert(
        "ate_mahalanobis_m1_bc".to_string(),
        matching_to_json(&m_ate_mahal_bc),
    );
    match_map.insert(
        "att_ivariance_m1_bc".to_string(),
        matching_to_json(&m_att_ivar_bc),
    );
    match_map.insert(
        "att_ps_m1_uncorr".to_string(),
        matching_to_json(&m_att_ps_uncorr),
    );

    let mut bal_map = BTreeMap::new();
    bal_map.insert(
        "ipw_ate_hajek".to_string(),
        balance_to_json(&bal_ipw_ate, true),
    );
    bal_map.insert("ipw_ato_hajek".to_string(), balance_to_json(&bal_ato, true));
    bal_map.insert(
        "ebal_att_m1".to_string(),
        balance_to_json(&bal_ebal_att, true),
    );
    bal_map.insert(
        "matching_att_mahalanobis".to_string(),
        balance_to_json(&bal_match_att, true),
    );

    let mut root = BTreeMap::new();
    root.insert(
        "command".to_string(),
        JsonValue::String("parity".to_string()),
    );
    root.insert(
        "version".to_string(),
        JsonValue::String(VERSION.to_string()),
    );
    root.insert("threads".to_string(), JsonValue::Integer(threads as i64));
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    root.insert("n_obs".to_string(), JsonValue::Integer(data.n_obs() as i64));
    root.insert(
        "n_treated".to_string(),
        JsonValue::Integer(data.n_treated() as i64),
    );
    root.insert(
        "n_control".to_string(),
        JsonValue::Integer(data.n_control() as i64),
    );
    root.insert(
        "n_features".to_string(),
        JsonValue::Integer(data.n_features() as i64),
    );
    root.insert(
        "feature_names".to_string(),
        str_vec_to_json(data.feature_names()),
    );
    root.insert("propensity_mle".to_string(), propensity_to_json(&ps));
    root.insert("ipw".to_string(), JsonValue::Object(ipw_map));
    root.insert("aipw".to_string(), JsonValue::Object(aipw_map));
    root.insert("entropy_balancing".to_string(), JsonValue::Object(ebal_map));
    root.insert("matching".to_string(), JsonValue::Object(match_map));
    root.insert("balance".to_string(), JsonValue::Object(bal_map));

    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_bench(args: &ArgMap) -> Result<(), String> {
    let threads = configure_threads(args)?;
    let runs = args.get_usize("--runs", 3)?;
    if runs == 0 {
        return Err("`--runs` must be >= 1".to_string());
    }
    let alpha = args.get_f64("--alpha", 0.05)?;
    let logistic_cfg = LogisticConfig {
        include_intercept: !args.flag("--no-intercept"),
        ridge_lambda: args.get_f64("--ridge", 0.0)?,
        alpha,
        ..LogisticConfig::default()
    };
    let run_ps_match = !args.flag("--no-matching");

    // Cold end-to-end pass (CSV streaming load + full estimation pipeline)
    let t_cold = Instant::now();
    let t_cold_load = Instant::now();
    let data = load_dataset(args)?;
    let cold_load_ms = t_cold_load.elapsed().as_secs_f64() * 1_000.0;

    let run_mahal = if args.flag("--no-matching") {
        false
    } else if args.flag("--mahalanobis") || args.flag("--include-matching") {
        true
    } else {
        data.n_obs() <= 10_000
    };

    let t_cold_comp = Instant::now();
    let mut last_suite = run_core_pipeline(&data, logistic_cfg, alpha, run_ps_match, run_mahal)?;
    let cold_compute_ms = t_cold_comp.elapsed().as_secs_f64() * 1_000.0;
    let cold_end_to_end_ms = t_cold.elapsed().as_secs_f64() * 1_000.0;

    // Warm passes (timed end-to-end reload + pure in-memory compute)
    let mut warm_e2e_ms = Vec::with_capacity(runs);
    let mut warm_load_ms = Vec::with_capacity(runs);
    let mut warm_compute_ms = Vec::with_capacity(runs);
    let mut stage_ps = Vec::with_capacity(runs);
    let mut stage_ipw = Vec::with_capacity(runs);
    let mut stage_aipw = Vec::with_capacity(runs);
    let mut stage_ebal = Vec::with_capacity(runs);
    let mut stage_match = Vec::with_capacity(runs);
    let mut stage_bal = Vec::with_capacity(runs);

    for _ in 0..runs {
        let t_e2e = Instant::now();
        let t_l = Instant::now();
        let d_run = load_dataset(args)?;
        let l_ms = t_l.elapsed().as_secs_f64() * 1_000.0;
        let t_c = Instant::now();
        let suite = run_core_pipeline(&d_run, logistic_cfg, alpha, run_ps_match, run_mahal)?;
        let c_ms = t_c.elapsed().as_secs_f64() * 1_000.0;
        let e_ms = t_e2e.elapsed().as_secs_f64() * 1_000.0;

        warm_load_ms.push(l_ms);
        warm_compute_ms.push(c_ms);
        warm_e2e_ms.push(e_ms);
        stage_ps.push(suite.ps_mle_ms);
        stage_ipw.push(suite.ipw_ms);
        stage_aipw.push(suite.aipw_ms);
        stage_ebal.push(suite.ebal_ms);
        stage_match.push(suite.matching_ms);
        stage_bal.push(suite.balance_ms);
        last_suite = suite;
    }

    let median_e2e = median_f64(&warm_e2e_ms);
    let median_comp = median_f64(&warm_compute_ms);
    let median_load = median_f64(&warm_load_ms);

    // Measure 1-thread vs N-thread scaling on the same loaded dataset without redundant CSV I/O.
    let threads_1_ms = if threads == 1 {
        median_comp
    } else {
        set_num_threads(1);
        let mut t1_runs = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t1 = Instant::now();
            let _ = run_core_pipeline(&data, logistic_cfg, alpha, run_ps_match, run_mahal)?;
            t1_runs.push(t1.elapsed().as_secs_f64() * 1_000.0);
        }
        set_num_threads(threads);
        median_f64(&t1_runs)
    };
    let scaling_speedup = if median_comp > 0.0 {
        threads_1_ms / median_comp
    } else {
        1.0
    };
    let mut threads_scaling = BTreeMap::new();
    threads_scaling.insert("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms));
    threads_scaling.insert("threads_n".to_string(), JsonValue::Integer(threads as i64));
    threads_scaling.insert("threads_n_ms".to_string(), JsonValue::Number(median_comp));
    threads_scaling.insert("speedup".to_string(), JsonValue::Number(scaling_speedup));

    let mut stage_medians = BTreeMap::new();
    stage_medians.insert("load_ms".to_string(), JsonValue::Number(median_load));
    stage_medians.insert(
        "ps_mle_ms".to_string(),
        JsonValue::Number(median_f64(&stage_ps)),
    );
    stage_medians.insert(
        "ipw_ms".to_string(),
        JsonValue::Number(median_f64(&stage_ipw)),
    );
    stage_medians.insert(
        "aipw_ms".to_string(),
        JsonValue::Number(median_f64(&stage_aipw)),
    );
    stage_medians.insert(
        "ebal_ms".to_string(),
        JsonValue::Number(median_f64(&stage_ebal)),
    );
    stage_medians.insert(
        "matching_ms".to_string(),
        JsonValue::Number(median_f64(&stage_match)),
    );
    stage_medians.insert(
        "balance_ms".to_string(),
        JsonValue::Number(median_f64(&stage_bal)),
    );

    let mut key_est = BTreeMap::new();
    key_est.insert(
        "ps_log_likelihood".to_string(),
        JsonValue::Number(last_suite.ps.log_likelihood),
    );
    key_est.insert(
        "ps_roc_auc".to_string(),
        JsonValue::Number(last_suite.ps.roc_auc),
    );
    key_est.insert(
        "ipw_ate_hajek".to_string(),
        JsonValue::Number(last_suite.ipw_ate_hajek.inference_m_est.estimate),
    );
    key_est.insert(
        "ipw_ate_hajek_se".to_string(),
        JsonValue::Number(last_suite.ipw_ate_hajek.se_m_est),
    );
    key_est.insert(
        "ipw_ato_hajek".to_string(),
        JsonValue::Number(last_suite.ipw_ato_hajek.inference_m_est.estimate),
    );
    key_est.insert(
        "ipw_ato_max_smd_post".to_string(),
        JsonValue::Number(last_suite.bal_ato.max_abs_smd_post),
    );
    key_est.insert(
        "aipw_ate".to_string(),
        JsonValue::Number(last_suite.aipw_ate.inference_eif.estimate),
    );
    key_est.insert(
        "aipw_ate_se_eif".to_string(),
        JsonValue::Number(last_suite.aipw_ate.se_eif),
    );
    key_est.insert(
        "aipw_att".to_string(),
        JsonValue::Number(last_suite.aipw_att.inference_eif.estimate),
    );
    key_est.insert(
        "ebal_att".to_string(),
        JsonValue::Number(last_suite.ebal_att.inference_m_est.estimate),
    );
    key_est.insert(
        "ebal_att_se".to_string(),
        JsonValue::Number(last_suite.ebal_att.se_m_est),
    );
    key_est.insert(
        "ebal_att_max_smd_post".to_string(),
        JsonValue::Number(last_suite.bal_ebal_att.max_abs_smd_post),
    );
    key_est.insert(
        "ebal_ate".to_string(),
        JsonValue::Number(last_suite.ebal_ate.inference_m_est.estimate),
    );
    if let Some(ref m_ps) = last_suite.match_ps_att {
        key_est.insert(
            "match_ps_att".to_string(),
            JsonValue::Number(m_ps.inference_population.estimate),
        );
        key_est.insert(
            "match_ps_att_se".to_string(),
            JsonValue::Number(m_ps.se_ai_population),
        );
    }
    if let Some(ref m_mah) = last_suite.match_mahal_att {
        key_est.insert(
            "match_mahalanobis_att".to_string(),
            JsonValue::Number(m_mah.inference_population.estimate),
        );
        key_est.insert(
            "match_mahalanobis_att_se".to_string(),
            JsonValue::Number(m_mah.se_ai_population),
        );
    }

    let mut root = BTreeMap::new();
    root.insert(
        "command".to_string(),
        JsonValue::String("bench".to_string()),
    );
    root.insert(
        "version".to_string(),
        JsonValue::String(VERSION.to_string()),
    );
    root.insert("threads".to_string(), JsonValue::Integer(threads as i64));
    root.insert("runs".to_string(), JsonValue::Integer(runs as i64));
    root.insert("n_obs".to_string(), JsonValue::Integer(data.n_obs() as i64));
    root.insert(
        "n_treated".to_string(),
        JsonValue::Integer(data.n_treated() as i64),
    );
    root.insert(
        "n_control".to_string(),
        JsonValue::Integer(data.n_control() as i64),
    );
    root.insert(
        "n_features".to_string(),
        JsonValue::Integer(data.n_features() as i64),
    );
    root.insert(
        "cold_end_to_end_ms".to_string(),
        JsonValue::Number(cold_end_to_end_ms),
    );
    root.insert("cold_load_ms".to_string(), JsonValue::Number(cold_load_ms));
    root.insert(
        "cold_compute_ms".to_string(),
        JsonValue::Number(cold_compute_ms),
    );
    root.insert(
        "warm_end_to_end_runs_ms".to_string(),
        f64_vec_to_json(&warm_e2e_ms),
    );
    root.insert(
        "warm_compute_runs_ms".to_string(),
        f64_vec_to_json(&warm_compute_ms),
    );
    root.insert(
        "median_end_to_end_ms".to_string(),
        JsonValue::Number(median_e2e),
    );
    root.insert(
        "median_compute_ms".to_string(),
        JsonValue::Number(median_comp),
    );
    root.insert("median_ms".to_string(), JsonValue::Number(median_comp));
    root.insert(
        "scale_ms_median".to_string(),
        JsonValue::Number(median_comp),
    );
    root.insert(
        "threads_scaling".to_string(),
        JsonValue::Object(threads_scaling),
    );
    root.insert(
        "stage_medians_ms".to_string(),
        JsonValue::Object(stage_medians),
    );
    root.insert("key_estimates".to_string(), JsonValue::Object(key_est));

    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_demo(args: &ArgMap) -> Result<(), String> {
    let threads = configure_threads(args)?;
    let n_obs = args.get_usize("--n", 2_000)?;
    let n_features = args.get_usize("--p", 10)?;
    let seed = args.get_u64("--seed", 20_261_228)?;

    let t_total = Instant::now();
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs,
        n_features,
        seed,
        ..SyntheticDgpConfig::default()
    })
    .map_err(|e| e.to_string())?;

    let logistic_cfg = LogisticConfig::default();
    let suite = run_core_pipeline(&cohort.data, logistic_cfg, 0.05, true, n_obs <= 10_000)?;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    println!(
        "ipw-rs v{VERSION} — Causal Health Econometrics Demo (Pure Base Rust, {threads} threads)"
    );
    println!("==========================================================================================");
    println!(
        "Cohort: N = {} (Treated = {}, Control = {}), p = {} covariates, seed = {}",
        cohort.data.n_obs(),
        cohort.data.n_treated(),
        cohort.data.n_control(),
        cohort.data.n_features(),
        seed
    );
    println!(
        "Oracle Truth: SATE = {:.4} | SATT = {:.4} | SATO = {:.4}",
        cohort.oracle_sate, cohort.oracle_satt, cohort.oracle_sato
    );
    println!(
        "Propensity Score MLE: logL = {:.2}, McFadden R2 = {:.4}, ROC AUC = {:.4}, iters = {}, ||g||_inf = {:.2e}",
        suite.ps.log_likelihood,
        suite.ps.mcfadden_r2,
        suite.ps.roc_auc,
        suite.ps.iterations,
        suite.ps.grad_inf_norm
    );
    println!("------------------------------------------------------------------------------------------");
    println!(
        "{:<34} {:>10} {:>10} {:>22} {:>10}",
        "Estimator", "Estimate", "Std.Err", "95% CI", "Oracle"
    );
    println!("------------------------------------------------------------------------------------------");

    let print_row = |label: &str, inf: &InferenceSummary, oracle: f64| {
        println!(
            "{:<34} {:>10.4} {:>10.4} [{:>9.4}, {:>9.4}] {:>10.4}",
            label, inf.estimate, inf.std_error, inf.ci_lower, inf.ci_upper, oracle
        );
    };

    print_row(
        "IPW Hajek (ATE, M-est SE)",
        &suite.ipw_ate_hajek.inference_m_est,
        cohort.oracle_sate,
    );
    print_row(
        "IPW Horvitz-Thompson (ATE)",
        &suite.ipw_ate_ht.inference_m_est,
        cohort.oracle_sate,
    );
    print_row(
        "IPW Hajek (ATT, M-est SE)",
        &suite.ipw_att_hajek.inference_m_est,
        cohort.oracle_satt,
    );
    print_row(
        "IPW Overlap Weights (ATO)",
        &suite.ipw_ato_hajek.inference_m_est,
        cohort.oracle_sato,
    );
    print_row(
        "Doubly Robust AIPW (ATE, EIF)",
        &suite.aipw_ate.inference_eif,
        cohort.oracle_sate,
    );
    print_row(
        "Doubly Robust AIPW (ATT, EIF)",
        &suite.aipw_att.inference_eif,
        cohort.oracle_satt,
    );
    print_row(
        "Doubly Robust AIPW (ATO, EIF)",
        &suite.aipw_ato.inference_eif,
        cohort.oracle_sato,
    );
    print_row(
        "Entropy Balancing (ATT, ZP SE)",
        &suite.ebal_att.inference_m_est,
        cohort.oracle_satt,
    );
    print_row(
        "Entropy Balancing (ATE, ZP SE)",
        &suite.ebal_ate.inference_m_est,
        cohort.oracle_sate,
    );
    if let Some(ref m_ps) = suite.match_ps_att {
        print_row(
            "Abadie-Imbens PS Match (ATT, BC)",
            &m_ps.inference_population,
            cohort.oracle_satt,
        );
    }
    if let Some(ref m_mah) = suite.match_mahal_att {
        print_row(
            "Abadie-Imbens Mahal Match (ATT)",
            &m_mah.inference_population,
            cohort.oracle_satt,
        );
    }

    println!("------------------------------------------------------------------------------------------");
    println!(
        "Covariate Balance Summary (Max |SMD| Pre = {:.4}):",
        suite.bal_ipw_ate.max_abs_smd_pre
    );
    println!(
        "  IPW Hajek ATE:     Max |SMD| Post = {:.4}  (ESS_T = {:.1}, ESS_C = {:.1})",
        suite.bal_ipw_ate.max_abs_smd_post,
        suite.bal_ipw_ate.ess_treated,
        suite.bal_ipw_ate.ess_control
    );
    println!(
        "  IPW Overlap ATO:   Max |SMD| Post = {:.2e} (LMZ 2018 exact balance; ESS_T = {:.1}, ESS_C = {:.1})",
        suite.bal_ato.max_abs_smd_post,
        suite.bal_ato.ess_treated,
        suite.bal_ato.ess_control
    );
    println!(
        "  Entropy Bal ATT:   Max |SMD| Post = {:.2e} (Hainmueller 2012 exact balance; ESS_C = {:.1})",
        suite.bal_ebal_att.max_abs_smd_post, suite.bal_ebal_att.ess_control
    );
    println!();
    print!("{}", format_love_plot_ascii(&suite.bal_ipw_ate, 40));
    println!("------------------------------------------------------------------------------------------");
    println!(
        "Total elapsed: {:.2} ms (PS: {:.2} ms | IPW: {:.2} ms | AIPW: {:.2} ms | EBal: {:.2} ms | Match: {:.2} ms | Balance: {:.2} ms)",
        elapsed_ms,
        suite.ps_mle_ms,
        suite.ipw_ms,
        suite.aipw_ms,
        suite.ebal_ms,
        suite.matching_ms,
        suite.balance_ms
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-estimator subcommands (`info`, `ps`, `ipw`, `aipw`, `ebal`, `match`, `balance`)
// ---------------------------------------------------------------------------

fn print_info_json() {
    let mut root = BTreeMap::new();
    root.insert("crate".to_string(), JsonValue::String("ipw-rs".to_string()));
    root.insert(
        "version".to_string(),
        JsonValue::String(VERSION.to_string()),
    );
    root.insert(
        "dependencies".to_string(),
        JsonValue::String("std-only (0 external crates)".to_string()),
    );
    root.insert(
        "default_threads".to_string(),
        JsonValue::Integer(num_threads() as i64),
    );
    root.insert(
        "commands".to_string(),
        JsonValue::Array(vec![
            JsonValue::String("estimate".to_string()),
            JsonValue::String("parity".to_string()),
            JsonValue::String("bench".to_string()),
            JsonValue::String("demo".to_string()),
            JsonValue::String("ps".to_string()),
            JsonValue::String("ipw".to_string()),
            JsonValue::String("aipw".to_string()),
            JsonValue::String("ebal".to_string()),
            JsonValue::String("match".to_string()),
            JsonValue::String("balance".to_string()),
        ]),
    );
    root.insert(
        "estimands".to_string(),
        JsonValue::Array(vec![
            JsonValue::String(Estimand::Ate.as_str().to_string()),
            JsonValue::String(Estimand::Att.as_str().to_string()),
            JsonValue::String(Estimand::Atc.as_str().to_string()),
            JsonValue::String(Estimand::Ato.as_str().to_string()),
        ]),
    );
    root.insert(
        "estimators".to_string(),
        JsonValue::Array(vec![
            JsonValue::String("logistic_propensity_mle".to_string()),
            JsonValue::String("ipw_ht_hajek_ato".to_string()),
            JsonValue::String("aipw_rrz_1994".to_string()),
            JsonValue::String("entropy_balancing_hainmueller_2012".to_string()),
            JsonValue::String("matching_abadie_imbens_2006_2011".to_string()),
            JsonValue::String("balance_smd_love_plot".to_string()),
        ]),
    );
    println!("{}", JsonValue::Object(root).to_json_pretty());
}

fn cmd_ps(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let cfg = LogisticConfig {
        include_intercept: !args.flag("--no-intercept"),
        ridge_lambda: args.get_f64("--ridge", 0.0)?,
        alpha: args.get_f64("--alpha", 0.05)?,
        ..LogisticConfig::default()
    };
    let model = fit_propensity_logistic(&data, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let mut root = BTreeMap::new();
    root.insert("n_obs".to_string(), JsonValue::Integer(data.n_obs() as i64));
    root.insert(
        "n_treated".to_string(),
        JsonValue::Integer(data.n_treated() as i64),
    );
    root.insert(
        "n_control".to_string(),
        JsonValue::Integer(data.n_control() as i64),
    );
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    if let JsonValue::Object(ps_fields) = propensity_to_json(&model) {
        for (k, v) in ps_fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_ipw(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let estimand = parse_estimand(args.get("--estimand").unwrap_or("ate"))?;
    let norm = match args
        .get("--norm")
        .unwrap_or("hajek")
        .to_ascii_lowercase()
        .as_str()
    {
        "hajek" => IpwNormalization::Hajek,
        "ht" | "horvitz-thompson" => IpwNormalization::HorvitzThompson,
        other => return Err(format!("invalid --norm `{other}`; expected hajek or ht")),
    };
    let trim_policy = parse_trim_policy(args.get("--trim").unwrap_or("none"))?;
    let alpha = args.get_f64("--alpha", 0.05)?;
    let cfg = IpwConfig {
        estimand,
        normalization: norm,
        trim_policy,
        logistic_config: LogisticConfig {
            include_intercept: !args.flag("--no-intercept"),
            ridge_lambda: args.get_f64("--ridge", 0.0)?,
            alpha,
            ..LogisticConfig::default()
        },
        alpha,
    };

    let res = estimate_ipw(&data, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    root.insert(
        "ps_roc_auc".to_string(),
        JsonValue::Number(res.propensity.roc_auc),
    );
    if let JsonValue::Object(fields) = ipw_to_json(&res) {
        for (k, v) in fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_aipw(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let estimand = parse_estimand(args.get("--estimand").unwrap_or("ate"))?;
    let outcome_model = match args
        .get("--outcome-model")
        .unwrap_or("ols")
        .to_ascii_lowercase()
        .as_str()
    {
        "ols" | "linear" => OutcomeModelSpec::LinearOls,
        "logit" | "logistic" => OutcomeModelSpec::LogisticMle,
        other => {
            return Err(format!(
                "invalid --outcome-model `{other}`; expected ols or logit"
            ));
        }
    };
    let cross_fit_folds = match args.get("--cross-fit") {
        Some(raw) => Some(
            raw.parse::<usize>()
                .map_err(|_| format!("invalid --cross-fit `{raw}`"))?,
        ),
        None => None,
    };
    let trim_policy = parse_trim_policy(args.get("--trim").unwrap_or("none"))?;
    let alpha = args.get_f64("--alpha", 0.05)?;

    let cfg = AipwConfig {
        estimand,
        outcome_model,
        include_intercept: !args.flag("--no-intercept"),
        normalize_weights: args.flag("--normalize-weights"),
        dof_correction: args.flag("--dof-correction"),
        cross_fit_folds,
        trim_policy,
        logistic_config: LogisticConfig {
            include_intercept: !args.flag("--no-intercept"),
            ridge_lambda: args.get_f64("--ridge", 0.0)?,
            alpha,
            ..LogisticConfig::default()
        },
        alpha,
        ..AipwConfig::default()
    };

    let res = estimate_aipw(&data, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    if let JsonValue::Object(fields) = aipw_to_json(&res) {
        for (k, v) in fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_ebal(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let estimand = parse_estimand(args.get("--estimand").unwrap_or("att"))?;
    let moment_order = match args.get("--moments").unwrap_or("1") {
        "1" | "first" => MomentOrder::First,
        "2" | "second" => MomentOrder::Second,
        "3" | "third" => MomentOrder::Third,
        other => return Err(format!("invalid --moments `{other}`; expected 1, 2, or 3")),
    };
    let cfg = EntropyBalanceConfig {
        estimand,
        moment_order,
        tolerance: args.get_f64("--tol", 1e-12)?,
        max_iter: args.get_usize("--max-iter", 200)?,
        alpha: args.get_f64("--alpha", 0.05)?,
        ..EntropyBalanceConfig::default()
    };

    let res = estimate_entropy_balance(&data, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    if let JsonValue::Object(fields) = ebal_to_json(&res, false) {
        for (k, v) in fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_match(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let estimand = parse_estimand(args.get("--estimand").unwrap_or("att"))?;
    let metric = match args
        .get("--metric")
        .unwrap_or("mahalanobis")
        .to_ascii_lowercase()
        .as_str()
    {
        "mahalanobis" => DistanceMetric::Mahalanobis,
        "ivariance" | "inverse-variance" => DistanceMetric::InverseVariance,
        "euclidean" => DistanceMetric::Euclidean,
        "ps" | "propensity" => DistanceMetric::PropensityScore,
        "ps-logit" | "logit" => DistanceMetric::PropensityLogit,
        other => {
            return Err(format!(
                "invalid --metric `{other}`; expected mahalanobis, ivariance, euclidean, ps, or ps-logit"
            ));
        }
    };
    let bias_adjust = match args
        .get("--bias-adjust")
        .unwrap_or("unweighted")
        .to_ascii_lowercase()
        .as_str()
    {
        "none" => BiasAdjustWeighting::None,
        "unweighted" => BiasAdjustWeighting::UnweightedArm,
        "weighted" => BiasAdjustWeighting::MatchCountWeighted,
        other => {
            return Err(format!(
                "invalid --bias-adjust `{other}`; expected none, unweighted, or weighted"
            ));
        }
    };
    let caliper = match args.get("--caliper") {
        Some(raw) => Some(
            raw.parse::<f64>()
                .map_err(|_| format!("invalid --caliper `{raw}`"))?,
        ),
        None => None,
    };
    let alpha = args.get_f64("--alpha", 0.05)?;
    let cfg = MatchingConfig {
        estimand,
        metric,
        n_matches: args.get_usize("--matches", 1)?,
        variance_matches: args.get_usize("--variance-matches", 2)?,
        bias_adjust,
        caliper,
        alpha,
        logistic_config: LogisticConfig {
            include_intercept: !args.flag("--no-intercept"),
            ridge_lambda: args.get_f64("--ridge", 0.0)?,
            alpha,
            ..LogisticConfig::default()
        },
        ..MatchingConfig::default()
    };

    let res = estimate_matching(&data, &cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let mut root = BTreeMap::new();
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    if let JsonValue::Object(fields) = matching_to_json(&res) {
        for (k, v) in fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn cmd_balance(args: &ArgMap) -> Result<(), String> {
    configure_threads(args)?;
    let t0 = Instant::now();
    let data = load_dataset(args)?;
    let method = args.get("--method").unwrap_or("ipw").to_ascii_lowercase();
    let estimand = parse_estimand(args.get("--estimand").unwrap_or("ate"))?;

    let (w_t, w_c) = match method.as_str() {
        "ipw" => {
            let cfg = IpwConfig {
                estimand,
                trim_policy: parse_trim_policy(args.get("--trim").unwrap_or("none"))?,
                ..IpwConfig::default()
            };
            let est = estimate_ipw(&data, &cfg).map_err(|e| e.to_string())?;
            (est.weights.w_treated, est.weights.w_control)
        }
        "ebal" => {
            let cfg = EntropyBalanceConfig {
                estimand,
                ..EntropyBalanceConfig::default()
            };
            let est = estimate_entropy_balance(&data, &cfg).map_err(|e| e.to_string())?;
            (est.w_treated, est.w_control)
        }
        "match" => {
            let cfg = MatchingConfig {
                estimand,
                ..MatchingConfig::default()
            };
            let est = estimate_matching(&data, &cfg).map_err(|e| e.to_string())?;
            (est.implied_w_treated, est.implied_w_control)
        }
        other => {
            return Err(format!(
                "invalid --method `{other}`; expected ipw, ebal, or match"
            ));
        }
    };

    let bal_cfg = BalanceConfig {
        denominator: SmdDenominator::for_estimand(estimand),
        ..BalanceConfig::default()
    };
    let diag = compute_balance(&data, &w_t, &w_c, &bal_cfg).map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if args.flag("--love-plot") {
        print!("{}", format_love_plot_ascii(&diag, 44));
        return Ok(());
    }

    let mut root = BTreeMap::new();
    root.insert("method".to_string(), JsonValue::String(method));
    root.insert(
        "estimand".to_string(),
        JsonValue::String(estimand.as_str().to_string()),
    );
    root.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    if let JsonValue::Object(fields) = balance_to_json(&diag, true) {
        for (k, v) in fields {
            root.insert(k, v);
        }
    }
    emit_json(
        &JsonValue::Object(root),
        args.get("--output"),
        args.flag("--quiet"),
    )
}

fn run(args: &[String]) -> Result<(), String> {
    let cmd = args.get(1).map(String::as_str).unwrap_or("help");
    match cmd {
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("ipw {VERSION}");
            Ok(())
        }
        "info" => {
            print_info_json();
            Ok(())
        }
        "estimate" => cmd_estimate(&ArgMap::parse(&args[2..])?),
        "parity" => cmd_parity(&ArgMap::parse(&args[2..])?),
        "bench" => cmd_bench(&ArgMap::parse(&args[2..])?),
        "demo" => cmd_demo(&ArgMap::parse(&args[2..])?),
        "ps" => cmd_ps(&ArgMap::parse(&args[2..])?),
        "ipw" => cmd_ipw(&ArgMap::parse(&args[2..])?),
        "aipw" => cmd_aipw(&ArgMap::parse(&args[2..])?),
        "ebal" => cmd_ebal(&ArgMap::parse(&args[2..])?),
        "match" => cmd_match(&ArgMap::parse(&args[2..])?),
        "balance" => cmd_balance(&ArgMap::parse(&args[2..])?),
        other => Err(format!(
            "unknown command `{other}`; run `ipw help` for usage"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
