#!/usr/bin/env python3
"""Cross-language parity & performance comparator: Rust `ipw` (--release) vs Python oracle.

Runs both engines in clean subprocesses on:
  - benchmarks/data/parity.csv  (full suite: PS, 6 IPW, 5 AIPW, EBal M1/M2/ATE, 5 Matching, 4 Balance)
  - benchmarks/data/scale.csv   (N=100,000 benchmark suite, median of 3 warm runs + peak RSS MB)
and, when present, on real empirical CMS/CDC cohorts in benchmarks/data/.

Checks every shared numeric output against tolerance 1e-9.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
BENCH_PY_SCRIPT = REPO_ROOT / "benchmarks" / "bench_python.py"
DEFAULT_SUMMARY_OUT = REPO_ROOT / "benchmarks" / "parity_summary.json"
DEFAULT_TOL = 1e-9

# Metadata / timing / iteration-count fields excluded from numerical parity checks.
IGNORED_KEYS = {
    "command",
    "version",
    "threads",
    "runs",
    "elapsed_ms",
    "cold_end_to_end_ms",
    "cold_load_ms",
    "cold_compute_ms",
    "warm_end_to_end_runs_ms",
    "warm_compute_runs_ms",
    "median_end_to_end_ms",
    "median_compute_ms",
    "median_ms",
    "scale_ms_median",
    "threads_scaling",
    "stage_medians_ms",
    "timings_ms",
    "peak_rss_mb",
    "iterations",
    "grad_inf_norm",
    "max_standardized_imbalance",
    "max_raw_imbalance",
}


def find_rust_bin() -> Path:
    candidates = []
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "ipw")
        candidates.append(Path(target_dir) / "release" / "ipw-cli")
    candidates.append(REPO_ROOT / "target" / "release" / "ipw")
    candidates.append(REPO_ROOT / "target" / "release" / "ipw-cli")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "ipw"],
        cwd=REPO_ROOT,
        check=True,
    )
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError("Could not locate compiled Rust release binary `ipw`")


def run_with_rusage(cmd: list[str]) -> tuple[int, float, float, str, str]:
    """Run subprocess and measure wall-clock ms and child peak RSS MB via os.wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, status, ru = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - t0) * 1_000.0
    stdout = proc.stdout.read() if proc.stdout else ""
    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    rc = os.waitstatus_to_exitcode(status)
    if sys.platform == "darwin":
        rss_mb = float(ru.ru_maxrss) / (1024.0 * 1024.0)
    else:
        rss_mb = float(ru.ru_maxrss) / 1024.0
    return rc, wall_ms, rss_mb, stdout, stderr


def compare_recursive(
    rust_obj: Any,
    py_obj: Any,
    path: str,
    tol: float,
    stats: dict[str, Any],
) -> None:
    if isinstance(rust_obj, dict) and isinstance(py_obj, dict):
        # Special case: Love-plot covariate rows matched by name (in case tied pre-SMD orders differ).
        if "covariates" in rust_obj and "covariates" in py_obj:
            for k in sorted(set(rust_obj.keys()) & set(py_obj.keys())):
                if k in IGNORED_KEYS:
                    continue
                if k == "covariates":
                    r_map = {row["name"]: row for row in rust_obj["covariates"]}
                    p_map = {row["name"]: row for row in py_obj["covariates"]}
                    for cname in sorted(set(r_map.keys()) & set(p_map.keys())):
                        compare_recursive(
                            r_map[cname], p_map[cname], f"{path}.covariates[{cname}]", tol, stats
                        )
                else:
                    compare_recursive(rust_obj[k], py_obj[k], f"{path}.{k}", tol, stats)
            return

        for k in sorted(set(rust_obj.keys()) & set(py_obj.keys())):
            if k in IGNORED_KEYS:
                continue
            compare_recursive(rust_obj[k], py_obj[k], f"{path}.{k}" if path else k, tol, stats)
        return

    if isinstance(rust_obj, list) and isinstance(py_obj, list):
        if len(rust_obj) != len(py_obj):
            stats["failures"].append(
                {"field": path, "error": f"length mismatch rust={len(rust_obj)} py={len(py_obj)}"}
            )
            stats["checked"] += 1
            return
        for idx, (rv, pv) in enumerate(zip(rust_obj, py_obj)):
            compare_recursive(rv, pv, f"{path}[{idx}]", tol, stats)
        return

    if isinstance(rust_obj, bool) or isinstance(py_obj, bool):
        stats["checked"] += 1
        if rust_obj != py_obj:
            stats["failures"].append({"field": path, "rust": rust_obj, "python": py_obj})
        return

    if isinstance(rust_obj, (int, float)) and isinstance(py_obj, (int, float)):
        rv = float(rust_obj)
        pv = float(py_obj)
        stats["checked"] += 1
        if math.isnan(rv) or math.isnan(pv):
            if not (math.isnan(rv) and math.isnan(pv)):
                stats["failures"].append({"field": path, "rust": rv, "python": pv, "abs_diff": "nan"})
            return
        if math.isinf(rv) or math.isinf(pv):
            if rv != pv:
                stats["failures"].append({"field": path, "rust": rv, "python": pv, "abs_diff": "inf"})
            return
        abs_diff = abs(rv - pv)
        denom = max(1.0, abs(rv), abs(pv))
        rel_diff = abs_diff / denom
        if abs_diff > stats["max_abs_diff"]:
            stats["max_abs_diff"] = abs_diff
            stats["worst_abs_field"] = path
            stats["worst_abs_rust"] = rv
            stats["worst_abs_python"] = pv
        if rel_diff > stats["max_rel_diff"]:
            stats["max_rel_diff"] = rel_diff
            stats["worst_rel_field"] = path

        group = path.split(".")[0] if path else "root"
        g_cur = stats["group_max_abs"].get(group, 0.0)
        if abs_diff > g_cur:
            stats["group_max_abs"][group] = abs_diff
        g_rel = stats["group_max_rel"].get(group, 0.0)
        if rel_diff > g_rel:
            stats["group_max_rel"][group] = rel_diff

        if abs_diff > tol:
            stats["failures"].append(
                {
                    "field": path,
                    "rust": rv,
                    "python": pv,
                    "abs_diff": abs_diff,
                    "rel_diff": rel_diff,
                }
            )
        return

    if isinstance(rust_obj, str) and isinstance(py_obj, str):
        if rust_obj.startswith("infeasible:") and py_obj.startswith("infeasible:"):
            stats["checked"] += 1
            return
        if rust_obj != py_obj:
            stats["checked"] += 1
            stats["failures"].append({"field": path, "rust": rust_obj, "python": py_obj})
        return

    if rust_obj is None and py_obj is None:
        return
    if rust_obj != py_obj:
        stats["checked"] += 1
        stats["failures"].append({"field": path, "rust": rust_obj, "python": py_obj})


def compare_dicts(rust_data: dict[str, Any], py_data: dict[str, Any], tol: float) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "checked": 0,
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "worst_abs_field": "",
        "worst_abs_rust": None,
        "worst_abs_python": None,
        "worst_rel_field": "",
        "group_max_abs": {},
        "group_max_rel": {},
        "failures": [],
    }
    compare_recursive(rust_data, py_data, "", tol, stats)
    passed = len(stats["failures"]) == 0
    return {
        "pass": passed,
        "tolerance": tol,
        "fields_checked": stats["checked"],
        "n_failures": len(stats["failures"]),
        "max_abs_diff": stats["max_abs_diff"],
        "max_rel_diff": stats["max_rel_diff"],
        "worst_abs_field": stats["worst_abs_field"],
        "worst_abs_rust": stats["worst_abs_rust"],
        "worst_abs_python": stats["worst_abs_python"],
        "worst_rel_field": stats["worst_rel_field"],
        "group_max_abs": stats["group_max_abs"],
        "group_max_rel": stats["group_max_rel"],
        "failures": stats["failures"][:25],
    }


def run_pair(
    name: str,
    csv_path: Path,
    mode: str,
    rust_bin: Path,
    bench_py: str,
    runs: int,
    tol: float,
    tmp_dir: Path,
) -> dict[str, Any]:
    rust_out = tmp_dir / f"{name}_rust.json"
    py_out = tmp_dir / f"{name}_py.json"

    rust_cmd = [str(rust_bin), mode, "--input", str(csv_path), "--output", str(rust_out), "--quiet"]
    if mode == "bench":
        rust_cmd.extend(["--runs", str(runs)])
    rc_r, wall_r_ms, rss_r_mb, out_r, err_r = run_with_rusage(rust_cmd)
    if rc_r != 0:
        raise RuntimeError(f"Rust `{name}` failed (rc={rc_r}): {err_r or out_r}")

    py_cmd = [
        bench_py,
        str(BENCH_PY_SCRIPT),
        "--input",
        str(csv_path),
        "--mode",
        mode,
        "--runs",
        str(runs),
        "--output",
        str(py_out),
    ]
    rc_p, wall_p_ms, rss_p_mb, out_p, err_p = run_with_rusage(py_cmd)
    if rc_p != 0:
        raise RuntimeError(f"Python `{name}` failed (rc={rc_p}): {err_p or out_p}")

    rust_json = json.loads(rust_out.read_text(encoding="utf-8"))
    py_json = json.loads(py_out.read_text(encoding="utf-8"))

    # In bench mode, Rust JSON stores summary `key_estimates` while Python stores full detail + `key_estimates`.
    cmp_rust = rust_json
    cmp_py = py_json
    if mode == "bench":
        cmp_rust = {"key_estimates": rust_json.get("key_estimates", {})}
        cmp_py = {"key_estimates": py_json.get("key_estimates", {})}

    parity = compare_dicts(cmp_rust, cmp_py, tol)
    res: dict[str, Any] = {
        "dataset": name,
        "mode": mode,
        "n_obs": rust_json.get("n_obs"),
        "n_features": rust_json.get("n_features"),
        "parity": parity,
        "rust_wall_ms": wall_r_ms,
        "python_wall_ms": wall_p_ms,
        "rust_peak_rss_mb": rss_r_mb,
        "python_peak_rss_mb": rss_p_mb,
    }
    if mode == "bench":
        r_comp = float(rust_json["median_compute_ms"])
        p_comp = float(py_json["median_compute_ms"])
        r_e2e = float(rust_json["median_end_to_end_ms"])
        p_e2e = float(py_json["median_end_to_end_ms"])
        res["rust_median_compute_ms"] = r_comp
        res["python_median_compute_ms"] = p_comp
        res["speedup_compute"] = p_comp / r_comp if r_comp > 0 else math.inf
        res["rust_median_e2e_ms"] = r_e2e
        res["python_median_e2e_ms"] = p_e2e
        res["speedup_e2e"] = p_e2e / r_e2e if r_e2e > 0 else math.inf
        res["rust_stage_medians_ms"] = rust_json.get("stage_medians_ms", {})
        res["python_stage_medians_ms"] = py_json.get("stage_medians_ms", {})
        res["rust_cold_end_to_end_ms"] = rust_json.get("cold_end_to_end_ms")
        res["python_cold_end_to_end_ms"] = py_json.get("cold_end_to_end_ms")
    else:
        r_el = float(rust_json["elapsed_ms"])
        p_el = float(py_json["elapsed_ms"])
        res["rust_elapsed_ms"] = r_el
        res["python_elapsed_ms"] = p_el
        res["speedup_compute"] = p_el / r_el if r_el > 0 else math.inf
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust ipw vs Python oracle parity & speed")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUMMARY_OUT)
    args = parser.parse_args()

    rust_bin = find_rust_bin()
    bench_py = os.environ.get("BENCH_PY", sys.executable)

    parity_csv = DATA_DIR / "parity.csv"
    scale_csv = DATA_DIR / "scale.csv"
    if not parity_csv.is_file() or not scale_csv.is_file():
        raise FileNotFoundError(
            "Missing benchmarks/data/parity.csv or scale.csv; run benchmarks/generate_data.py first"
        )

    all_results: dict[str, Any] = {
        "rust_bin": str(rust_bin),
        "bench_py": bench_py,
        "tolerance": args.tol,
        "datasets": {},
    }

    with tempfile.TemporaryDirectory(prefix="ipw_parity_") as tmp:
        tmp_dir = Path(tmp)
        all_results["datasets"]["parity"] = run_pair(
            "parity", parity_csv, "parity", rust_bin, bench_py, args.runs, args.tol, tmp_dir
        )
        all_results["datasets"]["scale"] = run_pair(
            "scale", scale_csv, "bench", rust_bin, bench_py, args.runs, args.tol, tmp_dir
        )
        # Also verify exact parity on scale.csv across full JSON outputs (using Rust `estimate --no-matching`? No, compare `key_estimates` + run `estimate`!).
        for real_name in ("real_cms_hrrp", "real_cdc_places_usaleep"):
            rp = DATA_DIR / f"{real_name}.csv"
            if rp.is_file():
                all_results["datasets"][real_name] = run_pair(
                    real_name, rp, "parity", rust_bin, bench_py, args.runs, args.tol, tmp_dir
                )

    all_pass = all(entry["parity"]["pass"] for entry in all_results["datasets"].values())
    all_results["all_pass"] = all_pass

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(all_results, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
