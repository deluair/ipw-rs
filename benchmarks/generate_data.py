#!/usr/bin/env python3
"""Deterministic data generator for ipw-rs parity, scale, and real-data benchmarks.

Generates (fixed seed = 42):
  - benchmarks/data/parity.csv       (N = 2,000,   p = 15 covariates)
  - benchmarks/data/scale.csv        (N = 100,000, p = 15 covariates)

And, when $REAL_DATA_DIR is set and contains the verified public CMS/CDC files,
builds clean complete-case numeric empirical slices (no imputation, no mock rows):
  - benchmarks/data/real_cms_hrrp.csv            (N = 9,573 SNF providers, FY 2024)
  - benchmarks/data/real_cdc_places_usaleep.csv  (N = 1,380 census tracts, ACS + USALEEP)

Output CSV schema for parity/scale strictly matches ipw CLI auto-detection:
  y,d,x1,x2,...,x15
formatted at full IEEE-754 f64 round-trip precision (%.17g).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PARITY_N = 2_000
SCALE_N = 100_000
N_FEATURES = 15

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_neg = np.exp(eta[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def generate_cohort(
    n_obs: int,
    n_features: int,
    seed: int,
    rho: float = 0.35,
    base_tau: float = 2.5,
    het_scale: float = 0.4,
    noise_sd: float = 1.0,
    confounding_scale: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Generate a realistic AR(1)-correlated health-econometrics cohort.

    Includes 12 continuous standardized covariates (analogous to tract SDOH /
    provider case-mix indices) and 3 binary indicator covariates (x4, x8, x12;
    analogous to rural/safety-net/teaching flags) so entropy balancing collinearity
    pruning of binary squares (x_j^2 == x_j) is exercised in second-moment mode.
    Mild outcome curvature (0.15 * x1^2 - 0.10 * x2 * x3) ensures AIPW augmentation,
    IPW derivatives, Zhao-Percival projections, and Abadie-Imbens bias correction
    are all strictly nonzero.
    """
    rng = np.random.default_rng(seed)

    innov_sd = np.sqrt(1.0 - rho * rho)
    eps = rng.standard_normal((n_obs, n_features))
    z = np.empty((n_obs, n_features), dtype=np.float64)
    z[:, 0] = eps[:, 0]
    for j in range(1, n_features):
        z[:, j] = rho * z[:, j - 1] + innov_sd * eps[:, j]

    x = z.copy()
    binary_cols = [j for j in range(n_features) if j >= 3 and (j + 1) % 4 == 0]
    for j in binary_cols:
        x[:, j] = (z[:, j] > 0.0).astype(np.float64)

    j_idx = np.arange(n_features, dtype=np.float64)
    signs = np.where((np.arange(n_features) % 2) == 0, 1.0, -1.0)
    ps_slopes = confounding_scale * signs * (1.2 / np.sqrt(j_idx + 1.0)) * (2.0 / np.sqrt(n_features))
    out_slopes = 0.8 * signs / (1.0 + 0.25 * j_idx)

    eta = -0.15 + x @ ps_slopes
    e_true = _sigmoid(eta)
    d = (rng.random(n_obs) < e_true).astype(np.int64)

    mu0 = 1.5 + x @ out_slopes + 0.15 * (x[:, 0] ** 2) - 0.10 * x[:, 1] * x[:, 2]
    tau_i = base_tau + het_scale * (x[:, 0] - 0.5 * x[:, 1])
    y0 = mu0 + noise_sd * rng.standard_normal(n_obs)
    y1 = mu0 + tau_i + noise_sd * rng.standard_normal(n_obs)
    y = np.where(d == 1, y1, y0)

    ite = y1 - y0
    h = e_true * (1.0 - e_true)
    meta = {
        "n_obs": int(n_obs),
        "n_treated": int(d.sum()),
        "n_control": int(n_obs - d.sum()),
        "n_features": int(n_features),
        "treatment_rate": float(d.mean()),
        "ps_min": float(e_true.min()),
        "ps_max": float(e_true.max()),
        "oracle_sate": float(ite.mean()),
        "oracle_satt": float(ite[d == 1].mean()),
        "oracle_sato": float(np.sum(h * ite) / np.sum(h)),
        "binary_feature_indices_1based": [j + 1 for j in binary_cols],
    }

    data = {"y": y, "d": d}
    for j in range(n_features):
        data[f"x{j + 1}"] = x[:, j]
    df = pd.DataFrame(data)
    return df, meta


def write_csv_ieee(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep treatment column `d` strictly as integer 0/1 while preserving full IEEE-754 f64 digits.
    df.to_csv(path, index=False, float_format="%.17g")


def build_real_cohorts(real_dir: Path) -> dict[str, dict[str, object]]:
    summaries: dict[str, dict[str, object]] = {}

    hrrp_path = real_dir / "cms_hrrp_real.csv"
    if hrrp_path.is_file():
        hrrp = pd.read_csv(hrrp_path)
        prov = hrrp[hrrp["smry_ctgry"] == "PROVIDER"].copy()
        req = [
            "tot_mdcr_stdzd_pymt_amt",
            "tot_epsd_stay_cnt",
            "bene_dstnct_cnt",
            "tot_srvc_days",
            "tot_chrg_amt",
            "tot_alowd_amt",
            "bene_dual_pct",
            "bene_avg_age",
            "bene_avg_risk_scre",
        ]
        sub = prov.dropna(subset=req).copy()
        pos_mask = (
            (sub["tot_mdcr_stdzd_pymt_amt"] > 0.0)
            & (sub["tot_epsd_stay_cnt"] > 0.0)
            & (sub["bene_dstnct_cnt"] > 0.0)
            & (sub["tot_srvc_days"] > 0.0)
            & (sub["tot_alowd_amt"] > 0.0)
            & (sub["tot_chrg_amt"] > 0.0)
        )
        sub = sub[pos_mask].copy()
        med_dual = float(sub["bene_dual_pct"].median())
        out_df = pd.DataFrame(
            {
                "y": np.log(sub["tot_mdcr_stdzd_pymt_amt"] / sub["tot_epsd_stay_cnt"]),
                "d": (sub["bene_dual_pct"] >= med_dual).astype(np.int64),
                "bene_avg_age": sub["bene_avg_age"].astype(np.float64),
                "bene_avg_risk_scre": sub["bene_avg_risk_scre"].astype(np.float64),
                "ln_bene_cnt": np.log(sub["bene_dstnct_cnt"].astype(np.float64)),
                "stays_per_bene": (
                    sub["tot_epsd_stay_cnt"].astype(np.float64)
                    / sub["bene_dstnct_cnt"].astype(np.float64)
                ),
                "charge_allowed_ratio": (
                    sub["tot_chrg_amt"].astype(np.float64)
                    / sub["tot_alowd_amt"].astype(np.float64)
                ),
                "ln_avg_los": np.log(
                    sub["tot_srvc_days"].astype(np.float64)
                    / sub["tot_epsd_stay_cnt"].astype(np.float64)
                ),
            }
        )
        out_path = DATA_DIR / "real_cms_hrrp.csv"
        write_csv_ieee(out_df, out_path)
        summaries["real_cms_hrrp"] = {
            "source_file": str(hrrp_path),
            "output_file": str(out_path),
            "n_obs": len(out_df),
            "n_treated": int(out_df["d"].sum()),
            "n_control": int(len(out_df) - out_df["d"].sum()),
            "n_features": 6,
            "treatment_rule": f"bene_dual_pct >= {med_dual:.17g} (median)",
        }

    places_path = real_dir / "cdc_places_acs_real.csv"
    usaleep_path = real_dir / "cdc_usaleep_real.csv"
    if places_path.is_file() and usaleep_path.is_file():
        places = pd.read_csv(places_path, dtype={"tract_fips": str})
        usaleep = pd.read_csv(usaleep_path, dtype={"tract_fips_10": str})
        wide = (
            places.pivot_table(
                index=["tract_fips", "total_population"],
                columns="measure_id",
                values="data_value",
                aggfunc="first",
            )
            .reset_index()
        )
        merged = (
            wide.merge(
                usaleep[["tract_fips_10", "le_birth_yr"]],
                left_on="tract_fips",
                right_on="tract_fips_10",
                how="inner",
            )
            .dropna()
            .copy()
        )
        merged = merged[merged["total_population"] > 0].copy()
        med_pov = float(merged["POV150"].median())
        out_df = pd.DataFrame(
            {
                "y": merged["le_birth_yr"].astype(np.float64),
                "d": (merged["POV150"] >= med_pov).astype(np.int64),
                "UNEMP": merged["UNEMP"].astype(np.float64),
                "NOHSDP": merged["NOHSDP"].astype(np.float64),
                "CROWD": merged["CROWD"].astype(np.float64),
                "HCOST": merged["HCOST"].astype(np.float64),
                "SNGPNT": merged["SNGPNT"].astype(np.float64),
                "AGE65": merged["AGE65"].astype(np.float64),
                "BROAD": merged["BROAD"].astype(np.float64),
                "REMNRTY": merged["REMNRTY"].astype(np.float64),
                "ln_total_population": np.log(merged["total_population"].astype(np.float64)),
            }
        )
        out_path = DATA_DIR / "real_cdc_places_usaleep.csv"
        write_csv_ieee(out_df, out_path)
        summaries["real_cdc_places_usaleep"] = {
            "source_files": [str(places_path), str(usaleep_path)],
            "output_file": str(out_path),
            "n_obs": len(out_df),
            "n_treated": int(out_df["d"].sum()),
            "n_control": int(len(out_df) - out_df["d"].sum()),
            "n_features": 9,
            "treatment_rule": f"POV150 >= {med_pov:.17g} (median)",
        }

    return summaries


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    parity_df, parity_meta = generate_cohort(PARITY_N, N_FEATURES, seed=SEED)
    parity_path = DATA_DIR / "parity.csv"
    write_csv_ieee(parity_df, parity_path)
    parity_meta["output_file"] = str(parity_path)
    parity_meta["bytes"] = int(parity_path.stat().st_size)

    # Distinct deterministic seed derived from SEED so parity and scale are independent draws.
    scale_df, scale_meta = generate_cohort(SCALE_N, N_FEATURES, seed=SEED + 1)
    scale_path = DATA_DIR / "scale.csv"
    write_csv_ieee(scale_df, scale_path)
    scale_meta["output_file"] = str(scale_path)
    scale_meta["bytes"] = int(scale_path.stat().st_size)

    summary: dict[str, object] = {
        "seed": SEED,
        "parity": parity_meta,
        "scale": scale_meta,
    }

    real_dir_env = os.environ.get("REAL_DATA_DIR")
    if real_dir_env:
        real_dir = Path(real_dir_env)
        if real_dir.is_dir():
            summary["real_cohorts"] = build_real_cohorts(real_dir)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
