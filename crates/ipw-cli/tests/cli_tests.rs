//! End-to-end integration tests for the zero-dependency `ipw` CLI binary.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use ipw_core::io::JsonValue;
use ipw_core::{generate_synthetic_cohort, SyntheticDgpConfig};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(prefix: &str, ext: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ipw_cli_test_{prefix}_{pid}_{seq}.{ext}"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn ipw_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ipw")
}

fn write_synthetic_csv(path: &Path, n_obs: usize, n_features: usize, seed: u64) -> TestResult {
    let cohort = generate_synthetic_cohort(&SyntheticDgpConfig {
        n_obs,
        n_features,
        seed,
        ..SyntheticDgpConfig::default()
    })?;
    let mut csv = String::with_capacity(n_obs * n_features * 16);
    csv.push_str("y,d");
    for name in cohort.data.feature_names() {
        csv.push(',');
        csv.push_str(name);
    }
    csv.push('\n');

    for i in 0..cohort.data.n_obs() {
        csv.push_str(&format!(
            "{:.15},{}",
            cohort.data.y()[i],
            cohort.data.d()[i]
        ));
        let row = cohort.data.x().row(i)?;
        for &val in row {
            csv.push_str(&format!(",{val:.15}"));
        }
        csv.push('\n');
    }
    fs::write(path, csv)?;
    Ok(())
}

fn json_obj<'a>(
    val: &'a JsonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, Box<dyn std::error::Error>> {
    match val {
        JsonValue::Object(map) => Ok(map),
        _ => Err(format!("{context}: expected JSON object").into()),
    }
}

fn json_get_f64(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<f64, Box<dyn std::error::Error>> {
    match map.get(key) {
        Some(JsonValue::Number(v)) => Ok(*v),
        Some(JsonValue::Integer(v)) => Ok(*v as f64),
        _ => Err(format!("missing numeric key `{key}`").into()),
    }
}

fn json_get_str<'a>(
    map: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a str, Box<dyn std::error::Error>> {
    match map.get(key) {
        Some(JsonValue::String(s)) => Ok(s.as_str()),
        _ => Err(format!("missing string key `{key}`").into()),
    }
}

#[test]
fn cli_demo_prints_full_suite_and_love_plot() -> TestResult {
    let out = Command::new(ipw_bin())
        .args([
            "demo",
            "--n",
            "240",
            "--p",
            "5",
            "--seed",
            "1234",
            "--threads",
            "2",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout)?;
    for expected in [
        "ipw-rs",
        "Oracle Truth:",
        "Propensity Score MLE:",
        "IPW Hajek (ATE, M-est SE)",
        "IPW Overlap Weights (ATO)",
        "Doubly Robust AIPW (ATE, EIF)",
        "Entropy Balancing (ATT, ZP SE)",
        "Abadie-Imbens PS Match (ATT, BC)",
        "Love Plot",
    ] {
        assert!(
            stdout.contains(expected),
            "demo stdout missing `{expected}`"
        );
    }
    Ok(())
}

#[test]
fn cli_estimate_writes_valid_json_and_exact_balance() -> TestResult {
    let csv_file = TempFile::new("estimate_in", "csv");
    let json_file = TempFile::new("estimate_out", "json");
    write_synthetic_csv(csv_file.path(), 250, 5, 20_261_229)?;

    let out = Command::new(ipw_bin())
        .args([
            "estimate",
            "--input",
            csv_file.path().to_str().ok_or("non-utf8 path")?,
            "--output",
            json_file.path().to_str().ok_or("non-utf8 path")?,
            "--threads",
            "2",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "estimate failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8(out.stdout)?;
    let parsed_stdout = JsonValue::from_str_json(&stdout)?;
    let file_text = fs::read_to_string(json_file.path())?;
    let parsed_file = JsonValue::from_str_json(&file_text)?;
    assert_eq!(parsed_stdout, parsed_file);

    let root = json_obj(&parsed_file, "estimate root")?;
    assert_eq!(json_get_str(root, "command")?, "estimate");
    assert_eq!(json_get_f64(root, "n_obs")?, 250.0);
    assert_eq!(json_get_f64(root, "n_features")?, 5.0);

    let ps = json_obj(
        root.get("propensity_mle").ok_or("missing propensity_mle")?,
        "ps",
    )?;
    assert!(json_get_f64(ps, "grad_inf_norm")? < 1e-10);
    assert!(json_get_f64(ps, "roc_auc")? > 0.5);

    let aipw = json_obj(root.get("aipw").ok_or("missing aipw")?, "aipw")?;
    let aipw_ate = json_obj(aipw.get("ate").ok_or("missing aipw.ate")?, "aipw.ate")?;
    assert!(json_get_f64(aipw_ate, "estimate")?.is_finite());
    assert!(json_get_f64(aipw_ate, "se_eif")? > 0.0);

    let bal = json_obj(root.get("balance").ok_or("missing balance")?, "balance")?;
    let bal_ato = json_obj(
        bal.get("ipw_ato_hajek").ok_or("missing ipw_ato_hajek")?,
        "bal_ato",
    )?;
    assert!(json_get_f64(bal_ato, "max_abs_smd_post")? < 1e-11);
    let bal_eb = json_obj(bal.get("ebal_att").ok_or("missing ebal_att")?, "bal_ebal")?;
    assert!(json_get_f64(bal_eb, "max_abs_smd_post")? < 1e-11);
    Ok(())
}

#[test]
fn cli_parity_quiet_writes_complete_parity_suite() -> TestResult {
    let csv_file = TempFile::new("parity_in", "csv");
    let json_file = TempFile::new("parity_out", "json");
    write_synthetic_csv(csv_file.path(), 220, 4, 77_123)?;

    let out = Command::new(ipw_bin())
        .args([
            "parity",
            "--input",
            csv_file.path().to_str().ok_or("non-utf8 path")?,
            "--output",
            json_file.path().to_str().ok_or("non-utf8 path")?,
            "--quiet",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty(), "expected empty stdout under --quiet");

    let file_text = fs::read_to_string(json_file.path())?;
    let parsed = JsonValue::from_str_json(&file_text)?;
    let root = json_obj(&parsed, "parity root")?;
    assert_eq!(json_get_str(root, "command")?, "parity");

    let ipw = json_obj(root.get("ipw").ok_or("missing ipw")?, "ipw")?;
    for key in [
        "ate_ht",
        "ate_hajek",
        "att_ht",
        "att_hajek",
        "atc_hajek",
        "ato_hajek",
    ] {
        assert!(ipw.contains_key(key), "parity ipw missing `{key}`");
    }

    let aipw = json_obj(root.get("aipw").ok_or("missing aipw")?, "aipw")?;
    for key in ["ate", "ate_normalized", "att", "atc", "ato"] {
        assert!(aipw.contains_key(key), "parity aipw missing `{key}`");
    }

    let ebal = json_obj(
        root.get("entropy_balancing")
            .ok_or("missing entropy_balancing")?,
        "ebal",
    )?;
    for key in ["att_m1", "att_m2", "ate_m1"] {
        assert!(ebal.contains_key(key), "parity ebal missing `{key}`");
    }

    let matching = json_obj(root.get("matching").ok_or("missing matching")?, "matching")?;
    for key in [
        "att_mahalanobis_m1_uncorr",
        "att_mahalanobis_m1_bc",
        "ate_mahalanobis_m1_bc",
        "att_ivariance_m1_bc",
        "att_ps_m1_uncorr",
    ] {
        assert!(
            matching.contains_key(key),
            "parity matching missing `{key}`"
        );
    }
    Ok(())
}

#[test]
fn cli_bench_reports_cold_and_warm_timings() -> TestResult {
    let csv_file = TempFile::new("bench_in", "csv");
    write_synthetic_csv(csv_file.path(), 200, 4, 88_456)?;

    let out = Command::new(ipw_bin())
        .args([
            "bench",
            "--input",
            csv_file.path().to_str().ok_or("non-utf8 path")?,
            "--runs",
            "2",
            "--threads",
            "1",
            "--no-matching",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "bench failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let parsed = JsonValue::from_str_json(&String::from_utf8(out.stdout)?)?;
    let root = json_obj(&parsed, "bench root")?;
    assert_eq!(json_get_str(root, "command")?, "bench");
    assert_eq!(json_get_f64(root, "runs")?, 2.0);
    assert_eq!(json_get_f64(root, "threads")?, 1.0);
    assert!(json_get_f64(root, "cold_end_to_end_ms")? > 0.0);
    assert!(json_get_f64(root, "median_compute_ms")? > 0.0);

    match root.get("warm_compute_runs_ms") {
        Some(JsonValue::Array(arr)) => assert_eq!(arr.len(), 2),
        _ => return Err("expected array for warm_compute_runs_ms".into()),
    }
    let key_est = json_obj(
        root.get("key_estimates").ok_or("missing key_estimates")?,
        "key_estimates",
    )?;
    assert!(json_get_f64(key_est, "aipw_ate")?.is_finite());
    assert!(json_get_f64(key_est, "ebal_att_max_smd_post")? < 1e-11);
    Ok(())
}

#[test]
fn cli_single_estimator_and_metadata_subcommands() -> TestResult {
    let csv_file = TempFile::new("subcmd_in", "csv");
    write_synthetic_csv(csv_file.path(), 180, 4, 99_321)?;
    let csv_arg = csv_file.path().to_str().ok_or("non-utf8 path")?;

    // info, version, help
    let info_out = Command::new(ipw_bin()).arg("info").output()?;
    assert!(info_out.status.success());
    let info_json = JsonValue::from_str_json(&String::from_utf8(info_out.stdout)?)?;
    assert_eq!(
        json_get_str(json_obj(&info_json, "info")?, "crate")?,
        "ipw-rs"
    );

    let ver_out = Command::new(ipw_bin()).arg("--version").output()?;
    assert!(ver_out.status.success());
    assert!(String::from_utf8(ver_out.stdout)?.starts_with("ipw "));

    let help_out = Command::new(ipw_bin()).arg("help").output()?;
    assert!(help_out.status.success());
    assert!(String::from_utf8(help_out.stdout)?.contains("USAGE:"));

    // Single estimator subcommands returning JSON
    for args in [
        vec!["ps", "--input", csv_arg],
        vec![
            "ipw",
            "--input",
            csv_arg,
            "--estimand=ato",
            "--norm",
            "hajek",
        ],
        vec![
            "aipw",
            "--input",
            csv_arg,
            "--estimand",
            "ate",
            "--cross-fit",
            "3",
        ],
        vec![
            "ebal",
            "--input",
            csv_arg,
            "--estimand",
            "att",
            "--moments",
            "1",
        ],
        vec![
            "match",
            "--input",
            csv_arg,
            "--estimand",
            "att",
            "--metric",
            "mahalanobis",
        ],
        vec![
            "balance",
            "--input",
            csv_arg,
            "--method",
            "ebal",
            "--estimand",
            "att",
        ],
    ] {
        let out = Command::new(ipw_bin()).args(&args).output()?;
        assert!(
            out.status.success(),
            "subcommand {:?} failed: stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed = JsonValue::from_str_json(&String::from_utf8(out.stdout)?)?;
        assert!(matches!(parsed, JsonValue::Object(_)));
    }

    // Love-plot ASCII mode
    let lp_out = Command::new(ipw_bin())
        .args([
            "balance",
            "--input",
            csv_arg,
            "--method",
            "ipw",
            "--love-plot",
        ])
        .output()?;
    assert!(lp_out.status.success());
    assert!(String::from_utf8(lp_out.stdout)?.contains("Love Plot"));
    Ok(())
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() -> TestResult {
    let csv_file = TempFile::new("invalid_in", "csv");
    write_synthetic_csv(csv_file.path(), 50, 3, 17)?;
    let csv_arg = csv_file.path().to_str().ok_or("non-utf8 path")?;

    let bad_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_subcommand"],
        vec!["estimate"], // missing --input
        vec![
            "estimate",
            "--input",
            "/tmp/definitely_missing_ipw_rs_input_99999.csv",
        ],
        vec!["demo", "unexpected_positional"],
        vec!["demo", "--n"], // missing option value
        vec!["demo", "--threads", "0"],
        vec!["bench", "--input", csv_arg, "--runs", "0"],
        vec!["ipw", "--input", csv_arg, "--estimand", "bogus"],
        vec!["ipw", "--input", csv_arg, "--norm", "bogus"],
        vec!["ipw", "--input", csv_arg, "--trim", "clip:0.9,0.1"],
        vec!["aipw", "--input", csv_arg, "--outcome-model", "bogus"],
        vec!["ebal", "--input", csv_arg, "--moments", "4"],
        vec!["match", "--input", csv_arg, "--metric", "bogus"],
        vec!["balance", "--input", csv_arg, "--method", "bogus"],
        vec![
            "estimate",
            "--input",
            csv_arg,
            "--outcome",
            "nonexistent_col",
        ],
    ];

    for args in bad_invocations {
        let out = Command::new(ipw_bin()).args(&args).output()?;
        assert!(
            !out.status.success(),
            "expected non-zero exit code for `{}`",
            args.join(" ")
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected `error:` on stderr for `{}` (got `{stderr}`)",
            args.join(" ")
        );
    }
    Ok(())
}
