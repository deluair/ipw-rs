#!/usr/bin/env python3
"""Independent, vectorized Python benchmark & parity oracle for ipw-rs.

Uses standard scientific Python libraries:
  - statsmodels.api.Logit (analytic Newton-Raphson MLE)
  - numpy / scipy.linalg (QR OLS, Cholesky/LU solves, exact M-estimation SEs)
  - scipy.special (logsumexp, erfc, norm.ppf)
  - scipy.spatial.distance.cdist (exact multivariate k-NN matching)
  - sklearn.metrics.roc_auc_score (exact tie-averaged Mann-Whitney AUC)

Zero artificial Python loops where vectorized NumPy/SciPy operations apply.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg as sla
import statsmodels.api as sm
from scipy.spatial.distance import cdist
from scipy.special import erfc, logsumexp
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "python_results.json"

RESERVED_NON_COVARIATE = {
    "id",
    "unit_id",
    "obs_id",
    "row_id",
    "tract_fips",
    "county_fips",
    "state_fips",
    "prvdr_id",
    "hospital_id",
    "cluster",
    "cluster_id",
    "weight",
    "base_weight",
    "sampling_weight",
    "e_true",
    "true_ps",
    "ps_true",
    "true_propensity",
    "y0",
    "y1",
    "tau_true",
    "ite",
    "ite_true",
}


def peak_rss_mb() -> float:
    """Peak resident set size of the current process in MiB (Linux ru_maxrss is KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def sigmoid(eta: np.ndarray) -> np.ndarray:
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    en = np.exp(eta[~pos])
    out[~pos] = en / (1.0 + en)
    return out


def log1p_exp(eta: np.ndarray) -> np.ndarray:
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0.0
    out[pos] = eta[pos] + np.log1p(np.exp(-eta[pos]))
    out[~pos] = np.log1p(np.exp(eta[~pos]))
    return out


def inference_summary(estimate: float, std_error: float, alpha: float = 0.05) -> dict[str, float]:
    z_crit = float(norm.ppf(1.0 - 0.5 * alpha))
    if std_error > 0.0:
        z_stat = float(estimate / std_error)
        p_val = float(erfc(abs(z_stat) / math.sqrt(2.0)))
    elif estimate == 0.0:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = math.copysign(math.inf, estimate)
        p_val = 0.0
    return {
        "estimate": float(estimate),
        "std_error": float(std_error),
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_lower": float(estimate - z_crit * std_error),
        "ci_upper": float(estimate + z_crit * std_error),
        "alpha": float(alpha),
    }


def kish_ess(w: np.ndarray) -> float:
    s = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return 0.0 if s2 <= 0.0 else (s * s) / s2


def load_csv(
    path: Path,
    outcome_col: str | None = None,
    treatment_col: str | None = None,
    cov_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(path)
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    if outcome_col is None:
        for cand in ("y", "outcome", "target", "hcost", "log_std_pay_per_stay"):
            if cand in lower_map:
                outcome_col = lower_map[cand]
                break
    if treatment_col is None:
        for cand in ("d", "treatment", "treat", "t", "w", "a", "high_dual", "high_pov"):
            if cand in lower_map:
                treatment_col = lower_map[cand]
                break
    if outcome_col is None or treatment_col is None:
        raise ValueError(f"Could not detect outcome/treatment columns in {cols}")

    if cov_cols is None:
        cov_cols = [
            c
            for c in cols
            if c != outcome_col and c != treatment_col and c.lower() not in RESERVED_NON_COVARIATE
        ]

    y = df[outcome_col].to_numpy(dtype=np.float64, copy=True)
    d_raw = df[treatment_col].to_numpy(dtype=np.float64, copy=True)
    if not np.all((d_raw == 0.0) | (d_raw == 1.0)):
        raise ValueError("Treatment column must be binary {0, 1}")
    d = d_raw.astype(np.float64)
    x = df[cov_cols].to_numpy(dtype=np.float64, copy=True)
    return y, d, x, cov_cols


# ---------------------------------------------------------------------------
# 1. Logistic Propensity Score MLE (statsmodels analytic Newton-Raphson)
# ---------------------------------------------------------------------------

def fit_propensity_logit(
    x: np.ndarray,
    d: np.ndarray,
    feature_names: list[str],
    include_intercept: bool = True,
    alpha: float = 0.05,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n, _p = x.shape
    design = np.column_stack([np.ones(n, dtype=np.float64), x]) if include_intercept else x
    k = design.shape[1]
    names = (["(Intercept)"] + list(feature_names)) if include_intercept else list(feature_names)

    # Precondition uncentered/poorly scaled columns identically without changing MLE solution.
    if include_intercept:
        mu = np.mean(x, axis=0)
        sd = np.std(x, axis=0, ddof=0)
        need = np.any((np.abs(mu) > 0.1) | (sd < 0.5) | (sd > 2.0))
        if need:
            sd_safe = np.where(sd > 1e-12, sd, 1.0)
            xs = (x - mu) / sd_safe
            design_s = np.column_stack([np.ones(n, dtype=np.float64), xs])
            res_s = sm.Logit(d, design_s).fit(method="newton", tol=1e-15, maxiter=100, disp=False)
            bs = np.asarray(res_s.params, dtype=np.float64)
            # Back-transform beta to original design scale
            beta = np.empty(k, dtype=np.float64)
            beta[1:] = bs[1:] / sd_safe
            beta[0] = bs[0] - float(np.dot(mu, beta[1:]))
            n_iter = int(res_s.mle_retvals.get("iterations", 0))
        else:
            res = sm.Logit(d, design).fit(method="newton", tol=1e-15, maxiter=100, disp=False)
            beta = np.asarray(res.params, dtype=np.float64)
            n_iter = int(res.mle_retvals.get("iterations", 0))
    else:
        res = sm.Logit(d, design).fit(method="newton", tol=1e-15, maxiter=100, disp=False)
        beta = np.asarray(res.params, dtype=np.float64)
        n_iter = int(res.mle_retvals.get("iterations", 0))

    eta = design @ beta
    probs = sigmoid(eta)
    resid = d - probs
    grad = design.T @ resid

    # One polishing Newton step if statsmodels stopped at per-obs tol before unscaled grad < 1e-11.
    w_var = probs * (1.0 - probs)
    fisher = design.T @ (w_var[:, None] * design)
    if float(np.max(np.abs(grad))) > 1e-11:
        for _ in range(3):
            c, low = sla.cho_factor(fisher, lower=True)
            step = sla.cho_solve((c, low), grad)
            beta = beta + step
            eta = design @ beta
            probs = sigmoid(eta)
            resid = d - probs
            grad = design.T @ resid
            w_var = probs * (1.0 - probs)
            fisher = design.T @ (w_var[:, None] * design)
            n_iter += 1
            if float(np.max(np.abs(grad))) <= 1e-11 and float(np.max(np.abs(step))) <= 1e-12:
                break

    c, low = sla.cho_factor(fisher, lower=True)
    cov_mle = sla.cho_solve((c, low), np.eye(k, dtype=np.float64))
    cov_mle = 0.5 * (cov_mle + cov_mle.T)
    meat = design.T @ ((resid * resid)[:, None] * design)
    cov_hc0 = cov_mle @ meat @ cov_mle
    cov_hc0 = 0.5 * (cov_hc0 + cov_hc0.T)

    se_mle = np.sqrt(np.maximum(np.diag(cov_mle), 0.0))
    se_hc0 = np.sqrt(np.maximum(np.diag(cov_hc0), 0.0))
    z_stats = beta / se_mle
    p_values = erfc(np.abs(z_stats) / math.sqrt(2.0))

    ll = float(np.sum(d * eta - log1p_exp(eta)))
    n1 = float(np.sum(d))
    n0 = float(n) - n1
    p_bar = n1 / float(n)
    null_ll = float(n1 * math.log(p_bar) + n0 * math.log(1.0 - p_bar))
    deviance = -2.0 * ll
    mcfadden_r2 = 1.0 - ll / null_ll
    aic = deviance + 2.0 * k
    bic = deviance + k * math.log(n)
    brier = float(np.mean(resid * resid))
    auc = float(roc_auc_score(d.astype(np.int64), probs))

    params_list = []
    for i in range(k):
        params_list.append(
            {
                "name": names[i],
                "coef": float(beta[i]),
                "se_mle": float(se_mle[i]),
                "se_hc0": float(se_hc0[i]),
                "z_stat": float(z_stats[i]),
                "p_value": float(p_values[i]),
            }
        )

    out_json = {
        "parameter_names": names,
        "coefficients": beta.tolist(),
        "se_mle": se_mle.tolist(),
        "se_hc0": se_hc0.tolist(),
        "z_stats": z_stats.tolist(),
        "p_values": p_values.tolist(),
        "parameters": params_list,
        "log_likelihood": ll,
        "null_log_likelihood": null_ll,
        "deviance": deviance,
        "mcfadden_r2": mcfadden_r2,
        "aic": aic,
        "bic": bic,
        "brier_score": brier,
        "roc_auc": auc,
        "iterations": n_iter,
        "grad_inf_norm": float(np.max(np.abs(grad))),
    }
    internal = {
        "design": design,
        "beta": beta,
        "eta": eta,
        "probs": probs,
        "fisher": fisher,
        "cov_mle": cov_mle,
    }
    return out_json, internal


# ---------------------------------------------------------------------------
# 2. Horvitz-Thompson & Hajek IPW (ATE, ATT, ATC, ATO)
# ---------------------------------------------------------------------------

def _ipw_weights(d: np.ndarray, e: np.ndarray, estimand: str) -> tuple[np.ndarray, np.ndarray]:
    if estimand == "ate":
        w1 = np.where(d == 1.0, 1.0 / e, 0.0)
        w0 = np.where(d == 0.0, 1.0 / (1.0 - e), 0.0)
    elif estimand == "att":
        w1 = np.where(d == 1.0, 1.0, 0.0)
        w0 = np.where(d == 0.0, e / (1.0 - e), 0.0)
    elif estimand == "atc":
        w1 = np.where(d == 1.0, (1.0 - e) / e, 0.0)
        w0 = np.where(d == 0.0, 1.0, 0.0)
    elif estimand == "ato":
        w1 = np.where(d == 1.0, 1.0 - e, 0.0)
        w0 = np.where(d == 0.0, e, 0.0)
    else:
        raise ValueError(f"Unknown estimand: {estimand}")
    return w1, w0


def _dw_deta_scalar(estimand: str, arm: int, w: np.ndarray, e: np.ndarray) -> np.ndarray:
    if estimand == "ate":
        return -w * (1.0 - e) if arm == 1 else w * e
    if estimand == "att":
        return np.zeros_like(w) if arm == 1 else w
    if estimand == "atc":
        return -w if arm == 1 else np.zeros_like(w)
    if estimand == "ato":
        return -w * e if arm == 1 else w * (1.0 - e)
    raise ValueError(f"Unknown estimand: {estimand}")


def estimate_ipw(
    y: np.ndarray,
    d: np.ndarray,
    ps: dict[str, Any],
    estimand: str,
    normalization: str = "hajek",
    alpha: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n = y.shape[0]
    nf = float(n)
    design = ps["design"]
    e = ps["probs"]
    fisher = ps["fisher"]

    w1, w0 = _ipw_weights(d, e, estimand)
    sum_w1 = float(np.sum(w1))
    sum_w0 = float(np.sum(w0))
    sum_w1_y = float(np.sum(w1 * y))
    sum_w0_y = float(np.sum(w0 * y))

    if normalization == "hajek":
        mu1 = sum_w1_y / sum_w1
        mu0 = sum_w0_y / sum_w0
        bar_w1 = sum_w1 / nf
        bar_w0 = sum_w0 / nf
        phi_no_ps = w1 * (y - mu1) / bar_w1 - w0 * (y - mu0) / bar_w0
        c1 = np.where(d == 1.0, (y - mu1) * _dw_deta_scalar(estimand, 1, w1, e) / bar_w1, 0.0)
        c0 = np.where(d == 0.0, (y - mu0) * _dw_deta_scalar(estimand, 0, w0, e) / bar_w0, 0.0)
        n_h_tau_beta = design.T @ (c1 - c0)
    elif normalization == "horvitz_thompson":
        if estimand == "ate":
            mu1 = sum_w1_y / nf
            mu0 = sum_w0_y / nf
            tau = mu1 - mu0
            phi_no_ps = (w1 - w0) * y - tau
            factor = np.where(
                d == 1.0,
                y * _dw_deta_scalar("ate", 1, w1, e),
                -y * _dw_deta_scalar("ate", 0, w0, e),
            )
            n_h_tau_beta = design.T @ factor
        elif estimand == "att":
            n1 = float(np.sum(d == 1.0))
            p_ret = n1 / nf
            mu1 = sum_w1_y / n1
            mu0 = sum_w0_y / n1
            tau = mu1 - mu0
            phi_no_ps = (d * (y - tau) - w0 * y) / p_ret
            factor = np.where(d == 0.0, -(w0 * y) / p_ret, 0.0)
            n_h_tau_beta = design.T @ factor
        elif estimand == "atc":
            n0 = float(np.sum(d == 0.0))
            q_ret = n0 / nf
            mu1 = sum_w1_y / n0
            mu0 = sum_w0_y / n0
            tau = mu1 - mu0
            phi_no_ps = (w1 * y - (1.0 - d) * (y + tau)) / q_ret
            factor = np.where(d == 1.0, -(w1 * y) / q_ret, 0.0)
            n_h_tau_beta = design.T @ factor
        elif estimand == "ato":
            h = e * (1.0 - e)
            sum_h = float(np.sum(h))
            theta_h = sum_h / nf
            mu1 = sum_w1_y / sum_h
            mu0 = sum_w0_y / sum_h
            tau = mu1 - mu0
            phi_no_ps = ((w1 - w0) * y - h * tau) / theta_h
            dh_deta = h * (1.0 - 2.0 * e)
            factor = (
                np.where(d == 1.0, -w1 * e * y, -w0 * (1.0 - e) * y) - tau * dh_deta
            ) / theta_h
            n_h_tau_beta = design.T @ factor
        else:
            raise ValueError(f"Unknown estimand: {estimand}")
    else:
        raise ValueError(f"Unknown normalization: {normalization}")

    tau = mu1 - mu0
    c_f, low = sla.cho_factor(fisher, lower=True)
    u = sla.cho_solve((c_f, low), n_h_tau_beta)
    phi_m_est = phi_no_ps + (d - e) * (design @ u)

    se_m_est = math.sqrt(float(np.sum(phi_m_est * phi_m_est)) / (nf * nf))
    se_fixed = math.sqrt(float(np.sum(phi_no_ps * phi_no_ps)) / (nf * nf))
    inf_m = inference_summary(tau, se_m_est, alpha)
    inf_f = inference_summary(tau, se_fixed, alpha)

    ess_t = kish_ess(w1[d == 1.0])
    ess_c = kish_ess(w0[d == 0.0])

    out = {
        "estimand": estimand,
        "normalization": normalization,
        "mu1": float(mu1),
        "mu0": float(mu0),
        "estimate": float(tau),
        "se_m_est": se_m_est,
        "se_fixed_weights": se_fixed,
        "ci_lower": inf_m["ci_lower"],
        "ci_upper": inf_m["ci_upper"],
        "p_value": inf_m["p_value"],
        "inference_m_est": inf_m,
        "inference_fixed": inf_f,
        "ess_treated": ess_t,
        "ess_control": ess_c,
        "n_trimmed": 0,
    }
    return out, w1, w0


# ---------------------------------------------------------------------------
# 3. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW
# ---------------------------------------------------------------------------

def _fit_ols_qr(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    gamma, *_ = sla.lstsq(design, y, lapack_driver="gelsy")
    return np.asarray(gamma, dtype=np.float64)


def estimate_aipw(
    y: np.ndarray,
    d: np.ndarray,
    ps: dict[str, Any],
    estimand: str,
    normalize_weights: bool = False,
    alpha: float = 0.05,
    cached_gammas: dict[int, np.ndarray] | None = None,
    cached_preds: dict[int, np.ndarray] | None = None,
) -> dict[str, Any]:
    n = y.shape[0]
    nf = float(n)
    design = ps["design"]
    e = ps["probs"]
    fisher = ps["fisher"]

    w1, w0 = _ipw_weights(d, e, estimand)
    need_m1 = estimand in ("ate", "atc", "ato")
    need_m0 = estimand in ("ate", "att", "ato")

    t_mask = d == 1.0
    c_mask = d == 0.0

    gamma1 = None
    gamma0 = None
    m1 = np.zeros(n, dtype=np.float64)
    m0 = np.zeros(n, dtype=np.float64)

    if need_m1:
        if cached_gammas is not None and 1 in cached_gammas:
            gamma1 = cached_gammas[1]
            m1 = cached_preds[1]
        else:
            gamma1 = _fit_ols_qr(design[t_mask], y[t_mask])
            m1 = design @ gamma1
            if cached_gammas is not None:
                cached_gammas[1] = gamma1
                cached_preds[1] = m1
    if need_m0:
        if cached_gammas is not None and 0 in cached_gammas:
            gamma0 = cached_gammas[0]
            m0 = cached_preds[0]
        else:
            gamma0 = _fit_ols_qr(design[c_mask], y[c_mask])
            m0 = design @ gamma0
            if cached_gammas is not None:
                cached_gammas[0] = gamma0
                cached_preds[0] = m0

    r1 = y - m1
    r0 = y - m0
    p_ret = float(np.sum(t_mask)) / nf
    q_ret = float(np.sum(c_mask)) / nf
    h = e * (1.0 - e)
    sum_h = float(np.sum(h))
    theta_h = sum_h / nf

    if estimand == "ate":
        if not normalize_weights:
            g1 = m1 + w1 * r1
            g0 = m0 + w0 * r0
            mu1 = float(np.mean(g1))
            mu0 = float(np.mean(g0))
            tau = mu1 - mu0
            eif = g1 - g0 - tau
            f_beta = np.where(t_mask, -((1.0 - e) / e) * r1, -(e / (1.0 - e)) * r0)
            f_g1 = 1.0 - w1
            f_g0 = -(1.0 - w0)
        else:
            sw1 = float(np.sum(w1))
            sw0 = float(np.sum(w0))
            bw1 = sw1 / nf
            bw0 = sw0 / nf
            m1_bar = float(np.mean(m1))
            m0_bar = float(np.mean(m0))
            r1_bar = float(np.sum(w1 * r1)) / sw1
            r0_bar = float(np.sum(w0 * r0)) / sw0
            mu1 = m1_bar + r1_bar
            mu0 = m0_bar + r0_bar
            tau = mu1 - mu0
            tau_reg = m1_bar - m0_bar
            eif = (m1 - m0 - tau_reg) + (w1 * (r1 - r1_bar)) / bw1 - (w0 * (r0 - r0_bar)) / bw0
            f_beta = np.where(
                t_mask,
                -((1.0 - e) / e) * (r1 - r1_bar) / bw1,
                -(e / (1.0 - e)) * (r0 - r0_bar) / bw0,
            )
            f_g1 = 1.0 - w1 / bw1
            f_g0 = -(1.0 - w0 / bw0)
    elif estimand == "att":
        n1 = float(np.sum(t_mask))
        mu1 = float(np.sum(y[t_mask])) / n1
        if not normalize_weights:
            mu0 = (float(np.sum(m0[t_mask])) + float(np.sum(w0 * r0))) / n1
            tau = mu1 - mu0
            eif = np.where(t_mask, (y - m0 - tau) / p_ret, -(w0 * r0) / p_ret)
            f_beta = np.where(c_mask, -(e / (1.0 - e)) * r0 / p_ret, 0.0)
            f_g1 = np.zeros(n, dtype=np.float64)
            f_g0 = (w0 - d) / p_ret
        else:
            sw0 = float(np.sum(w0))
            bw0 = sw0 / nf
            m0_t_bar = float(np.sum(m0[t_mask])) / n1
            r0_bar = float(np.sum(w0 * r0)) / sw0
            mu0 = m0_t_bar + r0_bar
            tau = mu1 - mu0
            d10_bar = mu1 - m0_t_bar
            eif = np.where(t_mask, (y - m0 - d10_bar) / p_ret, -(w0 * (r0 - r0_bar)) / bw0)
            f_beta = np.where(c_mask, -(e / (1.0 - e)) * (r0 - r0_bar) / bw0, 0.0)
            f_g1 = np.zeros(n, dtype=np.float64)
            f_g0 = w0 / bw0 - d / p_ret
    elif estimand == "atc":
        n0 = float(np.sum(c_mask))
        mu0 = float(np.sum(y[c_mask])) / n0
        if not normalize_weights:
            mu1 = (float(np.sum(m1[c_mask])) + float(np.sum(w1 * r1))) / n0
            tau = mu1 - mu0
            eif = np.where(t_mask, (w1 * r1) / q_ret, -(y - m1 + tau) / q_ret)
            f_beta = np.where(t_mask, -((1.0 - e) / e) * r1 / q_ret, 0.0)
            f_g1 = ((1.0 - d) - w1) / q_ret
            f_g0 = np.zeros(n, dtype=np.float64)
        else:
            sw1 = float(np.sum(w1))
            bw1 = sw1 / nf
            m1_c_bar = float(np.sum(m1[c_mask])) / n0
            r1_bar = float(np.sum(w1 * r1)) / sw1
            mu1 = m1_c_bar + r1_bar
            tau = mu1 - mu0
            d01_bar = m1_c_bar - mu0
            eif = np.where(t_mask, (w1 * (r1 - r1_bar)) / bw1, -(y - m1 + d01_bar) / q_ret)
            f_beta = np.where(t_mask, -((1.0 - e) / e) * (r1 - r1_bar) / bw1, 0.0)
            f_g1 = (1.0 - d) / q_ret - w1 / bw1
            f_g0 = np.zeros(n, dtype=np.float64)
    elif estimand == "ato":
        dh_deta = h * (1.0 - 2.0 * e)
        if not normalize_weights:
            mu1 = (float(np.sum(h * m1)) + float(np.sum(w1 * r1))) / sum_h
            mu0 = (float(np.sum(h * m0)) + float(np.sum(w0 * r0))) / sum_h
            tau = mu1 - mu0
            eif = (h * (m1 - m0 - tau) + w1 * r1 - w0 * r0) / theta_h
            f_beta = (dh_deta * (m1 - m0 - tau) + np.where(t_mask, -h * r1, -h * r0)) / theta_h
            f_g1 = (h - w1) / theta_h
            f_g0 = (-h + w0) / theta_h
        else:
            sw1 = float(np.sum(w1))
            sw0 = float(np.sum(w0))
            bw1 = sw1 / nf
            bw0 = sw0 / nf
            m1_h_bar = float(np.sum(h * m1)) / sum_h
            m0_h_bar = float(np.sum(h * m0)) / sum_h
            r1_bar = float(np.sum(w1 * r1)) / sw1
            r0_bar = float(np.sum(w0 * r0)) / sw0
            mu1 = m1_h_bar + r1_bar
            mu0 = m0_h_bar + r0_bar
            tau = mu1 - mu0
            tau_reg_ato = m1_h_bar - m0_h_bar
            eif = (
                h * (m1 - m0 - tau_reg_ato) / theta_h
                + (w1 * (r1 - r1_bar)) / bw1
                - (w0 * (r0 - r0_bar)) / bw0
            )
            f_beta = dh_deta * (m1 - m0 - tau_reg_ato) / theta_h + np.where(
                t_mask, -h * (r1 - r1_bar) / bw1, -h * (r0 - r0_bar) / bw0
            )
            f_g1 = h / theta_h - w1 / bw1
            f_g0 = -h / theta_h + w0 / bw0
    else:
        raise ValueError(f"Unknown estimand: {estimand}")

    se_eif = math.sqrt(float(np.sum(eif * eif)) / (nf * nf))
    inf_eif = inference_summary(tau, se_eif, alpha)

    # Exact stacked M-estimation sandwich SE.
    c_f, low = sla.cho_factor(fisher, lower=True)
    u_beta = sla.cho_solve((c_f, low), design.T @ f_beta)
    phi_m = eif + (d - e) * (design @ u_beta)

    if need_m1:
        info1 = design[t_mask].T @ design[t_mask]
        c1, l1 = sla.cho_factor(info1, lower=True)
        u1 = sla.cho_solve((c1, l1), design.T @ f_g1)
        phi_m = phi_m + np.where(t_mask, r1 * (design @ u1), 0.0)
    if need_m0:
        info0 = design[c_mask].T @ design[c_mask]
        c0, l0 = sla.cho_factor(info0, lower=True)
        u0 = sla.cho_solve((c0, l0), design.T @ f_g0)
        phi_m = phi_m + np.where(c_mask, r0 * (design @ u0), 0.0)

    se_m_est = math.sqrt(float(np.sum(phi_m * phi_m)) / (nf * nf))
    inf_m = inference_summary(tau, se_m_est, alpha)

    return {
        "estimand": estimand,
        "mu1": float(mu1),
        "mu0": float(mu0),
        "estimate": float(tau),
        "se_eif": se_eif,
        "se_m_est": se_m_est,
        "ci_lower": inf_eif["ci_lower"],
        "ci_upper": inf_eif["ci_upper"],
        "p_value": inf_eif["p_value"],
        "inference_eif": inf_eif,
        "inference_m_est": inf_m,
        "gamma_treated": None if gamma1 is None else gamma1.tolist(),
        "gamma_control": None if gamma0 is None else gamma0.tolist(),
        "cross_fitted": False,
        "ess_treated": kish_ess(w1[t_mask]),
        "ess_control": kish_ess(w0[c_mask]),
    }


# ---------------------------------------------------------------------------
# 4. Hainmueller (2012) Entropy Balancing — Exact Dual Newton-Raphson
# ---------------------------------------------------------------------------

def _expand_moments(x: np.ndarray, order: int) -> np.ndarray:
    parts = [x]
    if order >= 2:
        parts.append(x * x)
    if order >= 3:
        parts.append(x * x * x)
    return np.hstack(parts)


def _independent_columns_qr(a: np.ndarray, tol: float = 1e-11) -> list[int]:
    """Fast LAPACK pivoted-QR rank detection with deterministic left-to-right tie-breaking.

    Fast path: when LAPACK `dgeqp3` reports full column rank, return all columns directly
    in O(1) extra work. When collinear columns exist (e.g., binary squares x_j^2 == x_j
    in second-moment entropy balancing), greedily retain columns left-to-right using
    vectorized orthogonal projection so lower-order moments deterministically precede
    duplicate higher-order powers.
    """
    n, p = a.shape
    if p == 0:
        return []
    (r_mat, _piv) = sla.qr(a, mode="r", pivoting=True)
    diag = np.abs(np.diag(r_mat))
    if diag.size == 0 or diag[0] <= 0.0:
        return []
    rank = int(np.sum(diag > tol * float(diag[0])))
    if rank == p:
        return list(range(p))

    col_norms = np.linalg.norm(a, axis=0)
    max_norm = float(np.max(col_norms))
    thresh = tol * max_norm
    selected: list[int] = []
    q_mat = np.empty((n, rank), dtype=np.float64)
    k = 0
    for j in range(p):
        v = a[:, j].astype(np.float64, copy=True)
        if k > 0:
            qk = q_mat[:, :k]
            v -= qk @ (qk.T @ v)
            v -= qk @ (qk.T @ v)
        norm_v = float(np.linalg.norm(v))
        if norm_v > thresh and k < rank:
            q_mat[:, k] = v / norm_v
            selected.append(j)
            k += 1
            if k == rank:
                break
    return selected


def _solve_entropy_dual(
    c_src: np.ndarray,
    target_m: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 200,
    collinearity_tol: float = 1e-11,
) -> tuple[dict[str, Any], list[int]]:
    n_s, r_raw = c_src.shape
    raw_means = np.mean(c_src, axis=0)
    raw_sds = np.std(c_src, axis=0, ddof=0)

    non_const: list[int] = []
    for j in range(r_raw):
        if raw_sds[j] <= 1e-14 * (1.0 + abs(raw_means[j])):
            diff = abs(raw_means[j] - target_m[j])
            if diff > max(tol, 1e-10) * (1.0 + abs(target_m[j])):
                raise ValueError(f"Convex hull infeasible on constant column {j}: diff={diff}")
        else:
            non_const.append(j)

    centered_nc = (c_src[:, non_const] - raw_means[non_const]) / raw_sds[non_const]
    indep_local = _independent_columns_qr(centered_nc, collinearity_tol)
    retained = [non_const[pos] for pos in indep_local]
    dropped = r_raw - len(retained)

    scales = raw_sds[retained]
    targets_ret = target_m[retained]
    c_tilde = (c_src[:, retained] - targets_ret) / scales
    r = c_tilde.shape[1]

    log_q = np.full(n_s, -math.log(n_s), dtype=np.float64)
    z_tilde = np.zeros(r, dtype=np.float64)

    u = log_q - c_tilde @ z_tilde
    l_val = float(logsumexp(u))
    w = np.exp(u - l_val)
    c_bar = w @ c_tilde
    g_inf = float(np.max(np.abs(c_bar)))

    iters = 0
    if g_inf > tol:
        for it in range(1, max_iter + 1):
            iters = it
            c_diff = c_tilde - c_bar
            hess = c_diff.T @ (w[:, None] * c_diff)
            hess = 0.5 * (hess + hess.T)
            c_f, low = sla.cho_factor(hess, lower=True)
            delta = sla.cho_solve((c_f, low), c_bar)
            dir_deriv = -float(np.dot(c_bar, delta))
            if not math.isfinite(dir_deriv) or dir_deriv >= 0.0:
                raise ValueError("Entropy balancing non-descent direction")

            alpha = 1.0
            c1 = 1e-4
            accepted = False
            for _ in range(45):
                z_cand = z_tilde + alpha * delta
                u_cand = log_q - c_tilde @ z_cand
                l_cand = float(logsumexp(u_cand))
                if math.isfinite(l_cand) and l_cand <= l_val + c1 * alpha * dir_deriv:
                    z_tilde = z_cand
                    u = u_cand
                    l_val = l_cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                raise ValueError("Entropy balancing line search failed")

            w = np.exp(u - l_val)
            c_bar = w @ c_tilde
            g_inf = float(np.max(np.abs(c_bar)))
            if g_inf <= tol:
                break
            if float(np.max(np.abs(z_tilde))) > 500.0 or (
                float(np.max(w)) > 1.0 - 1e-12 and g_inf > tol
            ):
                raise ValueError("Entropy balancing convex hull infeasible")

    dual_mult = z_tilde / scales
    kl_div = max(0.0, -float(np.dot(c_bar, z_tilde)) - l_val)
    raw_imbal = np.abs((w @ c_src) - target_m)
    max_raw = float(np.max(raw_imbal))
    w_l2 = float(np.sqrt(np.sum(w * w)))

    dual_json = {
        "dual_multipliers": dual_mult.tolist(),
        "kl_divergence": kl_div,
        "iterations": iters,
        "max_standardized_imbalance": g_inf,
        "max_raw_imbalance": max_raw,
        "retained_constraints": r,
        "dropped_collinear_constraints": dropped,
        "ess": kish_ess(w),
        "weight_sum": float(np.sum(w)),
        "weight_min": float(np.min(w)),
        "weight_max": float(np.max(w)),
        "weight_l2_norm": w_l2,
        "weights_head": w[: min(20, n_s)].tolist(),
    }
    dual_json["_weights"] = w
    return dual_json, retained


def _zhao_percival_projection(
    moments_all: np.ndarray,
    retained_cols: list[int],
    arm_mask: np.ndarray,
    arm_weights: np.ndarray,
    y: np.ndarray,
    mu_arm: float,
) -> np.ndarray:
    c_ret_arm = moments_all[arm_mask][:, retained_cols]
    design_arm = np.column_stack([np.ones(c_ret_arm.shape[0], dtype=np.float64), c_ret_arm])
    y_c = y[arm_mask] - mu_arm
    sw = np.sqrt(arm_weights)
    gamma, *_ = sla.lstsq(design_arm * sw[:, None], y_c * sw, lapack_driver="gelsy")
    return gamma[0] + moments_all[:, retained_cols] @ gamma[1:]


def _strip_private(d: dict[str, Any] | None, include_weights_head: bool) -> dict[str, Any] | None:
    if d is None:
        return None
    out = {k: v for k, v in d.items() if not k.startswith("_")}
    if not include_weights_head:
        out.pop("weights_head", None)
    return out


def estimate_ebal(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    estimand: str,
    moment_order: int = 1,
    alpha: float = 0.05,
    include_weights_head: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n = y.shape[0]
    nf = float(n)
    t_mask = d == 1.0
    c_mask = d == 0.0
    n1 = float(np.sum(t_mask))
    n0 = float(np.sum(c_mask))
    p_hat = n1 / nf
    q_hat = n0 / nf

    moments_all = _expand_moments(x, moment_order)
    w_treated = np.zeros(n, dtype=np.float64)
    w_control = np.zeros(n, dtype=np.float64)
    treated_dual = None
    control_dual = None

    if estimand == "att":
        wt_arm = np.full(int(n1), 1.0 / n1, dtype=np.float64)
        target_m = np.mean(moments_all[t_mask], axis=0)
        control_dual, ret_c = _solve_entropy_dual(moments_all[c_mask], target_m)
        wc_arm = control_dual["_weights"]
        w_treated[t_mask] = wt_arm
        w_control[c_mask] = wc_arm
        mu1 = float(np.dot(wt_arm, y[t_mask]))
        mu0 = float(np.dot(wc_arm, y[c_mask]))
        proj0 = _zhao_percival_projection(moments_all, ret_c, c_mask, wc_arm, y, mu0)
        phi = np.where(
            t_mask,
            (n1 * w_treated) * (y - mu1 - proj0) / p_hat,
            -(n1 * w_control) * (y - mu0 - proj0) / p_hat,
        )
    elif estimand == "ate":
        target_m = np.mean(moments_all, axis=0)
        treated_dual, ret_t = _solve_entropy_dual(moments_all[t_mask], target_m)
        control_dual, ret_c = _solve_entropy_dual(moments_all[c_mask], target_m)
        wt_arm = treated_dual["_weights"]
        wc_arm = control_dual["_weights"]
        w_treated[t_mask] = wt_arm
        w_control[c_mask] = wc_arm
        mu1 = float(np.dot(wt_arm, y[t_mask]))
        mu0 = float(np.dot(wc_arm, y[c_mask]))
        proj1 = _zhao_percival_projection(moments_all, ret_t, t_mask, wt_arm, y, mu1)
        proj0 = _zhao_percival_projection(moments_all, ret_c, c_mask, wc_arm, y, mu0)
        phi = (proj1 - proj0) + np.where(
            t_mask,
            (nf * w_treated) * (y - mu1 - proj1),
            -(nf * w_control) * (y - mu0 - proj0),
        )
    elif estimand == "atc":
        wc_arm = np.full(int(n0), 1.0 / n0, dtype=np.float64)
        target_m = np.mean(moments_all[c_mask], axis=0)
        treated_dual, ret_t = _solve_entropy_dual(moments_all[t_mask], target_m)
        wt_arm = treated_dual["_weights"]
        w_treated[t_mask] = wt_arm
        w_control[c_mask] = wc_arm
        mu1 = float(np.dot(wt_arm, y[t_mask]))
        mu0 = float(np.dot(wc_arm, y[c_mask]))
        proj1 = _zhao_percival_projection(moments_all, ret_t, t_mask, wt_arm, y, mu1)
        phi = np.where(
            t_mask,
            (n0 * w_treated) * (y - mu1 - proj1) / q_hat,
            -(n0 * w_control) * (y - mu0 - proj1) / q_hat,
        )
    else:
        raise ValueError(f"Unsupported ebal estimand: {estimand}")

    tau = mu1 - mu0
    se_m_est = math.sqrt(float(np.sum(phi * phi)) / (nf * nf))
    se_fixed = math.sqrt(
        float(np.sum((wt_arm * (y[t_mask] - mu1)) ** 2))
        + float(np.sum((wc_arm * (y[c_mask] - mu0)) ** 2))
    )
    inf_m = inference_summary(tau, se_m_est, alpha)
    inf_f = inference_summary(tau, se_fixed, alpha)

    out = {
        "estimand": estimand,
        "mu1": mu1,
        "mu0": mu0,
        "estimate": tau,
        "se_m_est": se_m_est,
        "se_fixed_weights": se_fixed,
        "ci_lower": inf_m["ci_lower"],
        "ci_upper": inf_m["ci_upper"],
        "p_value": inf_m["p_value"],
        "inference_m_est": inf_m,
        "inference_fixed": inf_f,
        "ess_treated": kish_ess(wt_arm),
        "ess_control": kish_ess(wc_arm),
        "control_dual": _strip_private(control_dual, include_weights_head),
        "treated_dual": _strip_private(treated_dual, include_weights_head),
    }
    return out, w_treated, w_control


# ---------------------------------------------------------------------------
# 5. Abadie & Imbens (2006 / 2011 / 2016) k-NN Matching
# ---------------------------------------------------------------------------

def _knn_1d_tie_exact(
    query_vals: np.ndarray,
    cand_vals: np.ndarray,
    cand_indices: np.ndarray,
    k: int,
    exclude_indices: np.ndarray | None = None,
    tie_tol: float = 1e-12,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Vectorized 1D sorted k-NN matching with exact tie inclusion.

    O(N log N) fast path handles all interior queries cleanly; boundary/tie cases
    expand symmetrically via sorted pointers.
    """
    order = np.argsort(cand_vals, kind="mergesort")
    sv = cand_vals[order]
    si = cand_indices[order]
    m = sv.shape[0]
    n_q = query_vals.shape[0]
    pos_arr = np.searchsorted(sv, query_vals, side="left")

    # Fast vectorized path when no self-exclusion and k=1 with no ties near d_1.
    if exclude_indices is None and k == 1:
        r_idx = np.clip(pos_arr, 0, m - 1)
        l_idx = np.clip(pos_arr - 1, 0, m - 1)
        dr = np.abs(sv[r_idx] - query_vals)
        dl = np.abs(query_vals - sv[l_idx])
        use_left = (pos_arr > 0) & ((pos_arr >= m) | (dl <= dr))
        best_pos = np.where(use_left, l_idx, r_idx)
        best_d = np.where(use_left, dl, dr)
        thresh = best_d + tie_tol * np.maximum(best_d, 1.0)
        # Check whether the adjacent positions on either side could tie.
        next_r = np.minimum(best_pos + 1, m - 1)
        prev_l = np.maximum(best_pos - 1, 0)
        has_tie = (
            ((best_pos + 1 < m) & (np.abs(sv[next_r] - query_vals) <= thresh))
            | ((best_pos - 1 >= 0) & (np.abs(sv[prev_l] - query_vals) <= thresh))
        )
        if not np.any(has_tie):
            return [si[best_pos]], [best_d]
        # Rare fallback for tied queries only: preserve exact multi-match sets.
        tie_ids = np.flatnonzero(has_tie)
        idx_out: list[np.ndarray] = [si[best_pos].copy()]
        dist_out: list[np.ndarray] = [best_d.copy()]
        extra_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for q_i in tie_ids:
            t = query_vals[q_i]
            th = thresh[q_i]
            lo = int(np.searchsorted(sv, t - th, side="left"))
            hi = int(np.searchsorted(sv, t + th, side="right"))
            d_slice = np.abs(sv[lo:hi] - t)
            keep = d_slice <= th
            extra_map[int(q_i)] = (si[lo:hi][keep], d_slice[keep])
        return (idx_out, dist_out) if not extra_map else ([(si[best_pos], extra_map)], [best_d])

    # General 1D sorted k-NN (e.g., within-arm J=2 with self-exclusion): vectorized window extraction.
    # For sorted candidates, the k nearest (plus any exact ties) around pos_arr always lie in
    # [pos - k - 2, pos + k + 2] unless a large exact-value tie plateau occurs.
    half = k + 2
    idx_res: list[np.ndarray] = []
    dist_res: list[np.ndarray] = []
    if exclude_indices is not None:
        # Vectorized fast check for self-exclusion + J=2 within-arm variance matching:
        # For each query unit u, its sorted position in `si` is matched via inverse perm.
        offsets = np.arange(-half, half + 1, dtype=np.int64)
        cand_pos = np.clip(pos_arr[:, None] + offsets[None, :], 0, m - 1)
        win_valid = (pos_arr[:, None] + offsets[None, :] >= 0) & (
            pos_arr[:, None] + offsets[None, :] < m
        )
        win_vals = sv[cand_pos]
        win_idxs = si[cand_pos]
        win_dists = np.abs(win_vals - query_vals[:, None])
        win_dists = np.where(win_valid & (win_idxs != exclude_indices[:, None]), win_dists, np.inf)
        # Sort along window axis.
        w_ord = np.argsort(win_dists, axis=1, kind="mergesort")
        sorted_d = np.take_along_axis(win_dists, w_ord, axis=1)
        sorted_i = np.take_along_axis(win_idxs, w_ord, axis=1)
        d_k = sorted_d[:, k - 1]
        thresh = d_k + tie_tol * np.maximum(d_k, 1.0)
        # Check whether the outermost window candidate could possibly tie (rare exact duplicates).
        at_left_edge = (pos_arr - half > 0) & (np.abs(query_vals - sv[np.maximum(pos_arr - half, 0)]) <= thresh)
        at_right_edge = (pos_arr + half < m - 1) & (
            np.abs(sv[np.minimum(pos_arr + half, m - 1)] - query_vals) <= thresh
        )
        no_ties_beyond_k = (sorted_d[:, k] > thresh) & (~at_left_edge) & (~at_right_edge)
        if np.all(no_ties_beyond_k):
            return [sorted_i[:, :k]], [sorted_d[:, :k]]

        # Handle the rare tied rows directly.
        base_i = sorted_i[:, :k]
        base_d = sorted_d[:, :k]
        extra_map2: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for q_i in np.flatnonzero(~no_ties_beyond_k):
            t = query_vals[q_i]
            excl = int(exclude_indices[q_i])
            th = float(thresh[q_i])
            lo = int(np.searchsorted(sv, t - th, side="left"))
            hi = int(np.searchsorted(sv, t + th, side="right"))
            ids = si[lo:hi]
            ds = np.abs(sv[lo:hi] - t)
            keep = (ids != excl) & (ds <= th)
            if int(np.sum(keep)) < k:
                # Expand until k non-self items found.
                lo2 = max(0, int(pos_arr[q_i]) - k - 16)
                hi2 = min(m, int(pos_arr[q_i]) + k + 17)
                ids2 = si[lo2:hi2]
                ds2 = np.abs(sv[lo2:hi2] - t)
                valid2 = ids2 != excl
                ids2 = ids2[valid2]
                ds2 = ds2[valid2]
                o2 = np.argsort(ds2, kind="mergesort")
                dk2 = float(ds2[o2[k - 1]])
                th2 = dk2 + tie_tol * max(dk2, 1.0)
                keep2 = ds2 <= th2
                extra_map2[int(q_i)] = (ids2[keep2], ds2[keep2])
            else:
                extra_map2[int(q_i)] = (ids[keep], ds[keep])
        return [(base_i, extra_map2)], [base_d]

    for q_i in range(n_q):
        t = float(query_vals[q_i])
        p_i = int(pos_arr[q_i])
        lo = max(0, p_i - half)
        hi = min(m, p_i + half)
        ids = si[lo:hi]
        ds = np.abs(sv[lo:hi] - t)
        o = np.argsort(ds, kind="mergesort")
        dk = float(ds[o[k - 1]])
        th = dk + tie_tol * max(dk, 1.0)
        lo2 = int(np.searchsorted(sv, t - th, side="left"))
        hi2 = int(np.searchsorted(sv, t + th, side="right"))
        ids2 = si[lo2:hi2]
        ds2 = np.abs(sv[lo2:hi2] - t)
        keep = ds2 <= th
        idx_res.append(ids2[keep])
        dist_res.append(ds2[keep])
    return idx_res, dist_res


def _knn_multivar_tie_exact(
    z_q: np.ndarray,
    z_c: np.ndarray,
    cand_indices: np.ndarray,
    k: int,
    exclude_indices: np.ndarray | None = None,
    tie_tol: float = 1e-12,
) -> list[list[tuple[float, int]]]:
    dists = cdist(z_q, z_c, metric="euclidean")
    if exclude_indices is not None:
        # Map self position per row when query and candidate sets coincide.
        for r_i in range(dists.shape[0]):
            dists[r_i, r_i] = np.inf
    kth = np.partition(dists, k - 1, axis=1)[:, k - 1]
    thresh = kth + tie_tol * np.maximum(kth, 1.0)
    out: list[list[tuple[float, int]]] = []
    for r_i in range(dists.shape[0]):
        row = dists[r_i]
        cols = np.flatnonzero(row <= thresh[r_i])
        pairs = [(float(row[c]), int(cand_indices[c])) for c in cols]
        pairs.sort(key=lambda t: (t[0], t[1]))
        out.append(pairs)
    return out


def _estimate_matching_1d_ps(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    ps: dict[str, Any],
    estimand: str,
    n_matches: int = 1,
    variance_matches: int = 2,
    bias_adjust: str = "unweighted",
    tie_tol: float = 1e-12,
    alpha: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Fast vectorized exact 1D propensity score k-NN matching (O(N log N))."""
    if estimand != "att" or n_matches != 1:
        # Fall back to general multivariate path for non-ATT or M>1.
        return _estimate_matching_general(
            y, d, x, ps, estimand, "ps", n_matches, variance_matches, bias_adjust, tie_tol, alpha
        )

    n = y.shape[0]
    nf = float(n)
    e = ps["probs"]
    design = ps["design"]
    t_idx = np.flatnonzero(d == 1.0)
    c_idx = np.flatnonzero(d == 0.0)
    n1 = t_idx.shape[0]
    n0 = c_idx.shape[0]

    opp_i_wrap, opp_d_wrap = _knn_1d_tie_exact(e[t_idx], e[c_idx], c_idx, k=1, tie_tol=tie_tol)
    if isinstance(opp_i_wrap[0], tuple):
        opp_base, opp_extra = opp_i_wrap[0]
    else:
        opp_base, opp_extra = opp_i_wrap[0], {}
    opp_d_base = opp_d_wrap[0]

    match_counts = np.zeros(n, dtype=np.float64)
    match_counts_sq = np.zeros(n, dtype=np.float64)
    y0_hat = np.empty(n1, dtype=np.float64)
    dist_sum = float(np.sum(opp_d_base))
    max_dist = float(np.max(opp_d_base))
    pair_count = n1

    if not opp_extra:
        np.add.at(match_counts, opp_base, 1.0)
        np.add.at(match_counts_sq, opp_base, 1.0)
        y0_hat = y[opp_base]
    else:
        mask_no = np.ones(n1, dtype=bool)
        for q_i in opp_extra:
            mask_no[q_i] = False
        np.add.at(match_counts, opp_base[mask_no], 1.0)
        np.add.at(match_counts_sq, opp_base[mask_no], 1.0)
        y0_hat[mask_no] = y[opp_base[mask_no]]
        dist_sum = float(np.sum(opp_d_base[mask_no]))
        max_dist = float(np.max(opp_d_base[mask_no])) if np.any(mask_no) else 0.0
        pair_count = int(np.sum(mask_no))
        for q_i, (ids, ds) in opp_extra.items():
            mf = float(ids.shape[0])
            np.add.at(match_counts, ids, 1.0 / mf)
            np.add.at(match_counts_sq, ids, 1.0 / (mf * mf))
            y0_hat[q_i] = float(np.mean(y[ids]))
            dist_sum += float(np.sum(ds))
            max_dist = max(max_dist, float(np.max(ds)))
            pair_count += ids.shape[0]

    tau_uncorr = y[t_idx] - y0_hat
    est_uncorr = float(np.mean(tau_uncorr))

    if bias_adjust == "none":
        tau_i = tau_uncorr
        est_final = est_uncorr
        bias_corr = 0.0
    else:
        design_c = np.column_stack([np.ones(n0, dtype=np.float64), x[c_mask := (d == 0.0)]])
        if bias_adjust == "weighted":
            sw = np.sqrt(match_counts[c_mask])
            gamma0, *_ = sla.lstsq(design_c * sw[:, None], y[c_mask] * sw, lapack_driver="gelsy")
        else:
            gamma0 = _fit_ols_qr(design_c, y[c_mask])
        g0 = gamma0[1:]
        xg = x @ g0
        if not opp_extra:
            y0_tilde = y0_hat + (xg[t_idx] - xg[opp_base])
        else:
            y0_tilde = y0_hat.copy()
            y0_tilde[mask_no] = y0_hat[mask_no] + (xg[t_idx[mask_no]] - xg[opp_base[mask_no]])
            for q_i, (ids, _) in opp_extra.items():
                y0_tilde[q_i] = float(np.mean(y[ids] + (xg[t_idx[q_i]] - xg[ids])))
        tau_i = y[t_idx] - y0_tilde
        est_final = float(np.mean(tau_i))
        bias_corr = est_uncorr - est_final

    # Within-arm conditional outcome variances with J = variance_matches.
    cond_var = np.zeros(n, dtype=np.float64)
    j_var = variance_matches
    for arm_idx in (t_idx, c_idx):
        wi_wrap, _ = _knn_1d_tie_exact(
            e[arm_idx], e[arm_idx], arm_idx, k=j_var, exclude_indices=arm_idx, tie_tol=tie_tol
        )
        if isinstance(wi_wrap[0], tuple):
            base_i, extra_m = wi_wrap[0]
        else:
            base_i, extra_m = wi_wrap[0], {}
        mean_y = np.mean(y[base_i], axis=1)
        lj = np.full(arm_idx.shape[0], float(j_var), dtype=np.float64)
        for q_i, (ids, _) in extra_m.items():
            mean_y[q_i] = float(np.mean(y[ids]))
            lj[q_i] = float(ids.shape[0])
        diff = y[arm_idx] - mean_y
        cond_var[arm_idx] = (lj / (lj + 1.0)) * diff * diff

    n1f = float(n1)
    km_c = match_counts[c_idx]
    km2_c = match_counts_sq[c_idx]
    var_pop = (
        float(np.sum((tau_i - est_final) ** 2)) + float(np.sum((km_c * km_c - km2_c) * cond_var[c_idx]))
    ) / (n1f * n1f)
    var_samp = (
        float(np.sum(cond_var[t_idx])) + float(np.sum((km_c * km_c) * cond_var[c_idx]))
    ) / (n1f * n1f)
    se_pop = math.sqrt(max(0.0, var_pop))
    se_samp = math.sqrt(max(0.0, var_samp))

    # Abadie & Imbens (2016) estimated-PS SE adjustment for ATT.
    j_cov = max(variance_matches, 2)
    c_nbr_wrap, _ = _knn_1d_tie_exact(
        e[c_idx], e[c_idx], c_idx, k=min(j_cov, n0 - 1), exclude_indices=c_idx, tie_tol=tie_tol
    )
    if isinstance(c_nbr_wrap[0], tuple):
        cb_i, c_extra = c_nbr_wrap[0]
    else:
        cb_i, c_extra = c_nbr_wrap[0], {}
    # Vectorized local Cov(X_tilde, Y | e_i, D = 0) for cluster size m = 1 + j_cov.
    cluster_ids = np.column_stack([c_idx, cb_i])
    m_sz = cluster_ids.shape[1]
    yc = y[cluster_ids]
    yc_d = yc - np.mean(yc, axis=1, keepdims=True)
    xc = design[cluster_ids]  # (n0, m_sz, k_des)
    xc_d = xc - np.mean(xc, axis=1, keepdims=True)
    # Sum over cluster members -> (n0, k_des)
    local_cov_c = np.einsum("nm,nmk->nk", yc_d, xc_d) / float(m_sz - 1)
    for q_i, (ids, _) in c_extra.items():
        all_ids = np.concatenate([[c_idx[q_i]], ids])
        yy = y[all_ids] - np.mean(y[all_ids])
        xx = design[all_ids] - np.mean(design[all_ids], axis=0, keepdims=True)
        local_cov_c[q_i] = (yy @ xx) / float(all_ids.shape[0] - 1)

    p_ret = n1f / nf
    ec = e[c_idx]
    c2_raw = (((tau_i - est_final) * (1.0 - e[t_idx])) @ design[t_idx]) / nf
    c_e1me = (ec @ local_cov_c) / nf
    c_e2 = (((ec * ec) / (1.0 - ec)) @ local_cov_c) / nf
    c_tot = c2_raw + c_e2
    c_tau = c2_raw - c_e1me
    cf, low = sla.cho_factor(ps["fisher"], lower=True)
    q_tot = float(np.dot(c_tot, sla.cho_solve((cf, low), c_tot)))
    q_tau = float(np.dot(c_tau, sla.cho_solve((cf, low), c_tau)))
    se_ai_2016 = math.sqrt(max(0.0, var_pop - q_tot / (p_ret * p_ret) + q_tau / (p_ret * p_ret)))

    inf_pop = inference_summary(est_final, se_pop, alpha)
    inf_samp = inference_summary(est_final, se_samp, alpha)

    wt = np.zeros(n, dtype=np.float64)
    wc = np.zeros(n, dtype=np.float64)
    wt[t_idx] = 1.0
    wc[c_idx] = km_c

    out = {
        "estimand": estimand,
        "estimate": est_final,
        "estimate_uncorrected": est_uncorr,
        "bias_correction": bias_corr,
        "se_ai_population": se_pop,
        "se_ai_sample": se_samp,
        "se_ai_2016_ps": se_ai_2016,
        "inference_population": inf_pop,
        "inference_sample": inf_samp,
        "n_matched_treated": int(n1),
        "n_matched_control": int(np.sum(km_c > 0.0)),
        "dropped_units": 0,
        "mean_match_distance": dist_sum / float(pair_count),
        "max_match_distance": max_dist,
    }
    return out, wt, wc


def _estimate_matching_general(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    ps: dict[str, Any] | None,
    estimand: str,
    metric: str,
    n_matches: int = 1,
    variance_matches: int = 2,
    bias_adjust: str = "unweighted",
    tie_tol: float = 1e-12,
    alpha: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    n = y.shape[0]
    nf = float(n)
    t_idx = np.flatnonzero(d == 1.0)
    c_idx = np.flatnonzero(d == 0.0)
    n1 = t_idx.shape[0]
    n0 = c_idx.shape[0]

    if metric == "mahalanobis":
        cov = np.cov(x, rowvar=False, ddof=1)
        l_mat = sla.cholesky(cov, lower=True)
        z = sla.solve_triangular(l_mat, x.T, lower=True).T
        is_1d = False
    elif metric == "ivariance":
        sd = np.std(x, axis=0, ddof=1)
        z = x / sd
        is_1d = False
    elif metric == "euclidean":
        z = x
        is_1d = False
    elif metric == "ps":
        assert ps is not None
        z = ps["probs"][:, None]
        is_1d = True
    else:
        raise ValueError(f"Unknown metric: {metric}")

    matches: dict[int, list[tuple[float, int]]] = {}
    if estimand in ("ate", "att"):
        raw_t = _knn_multivar_tie_exact(z[t_idx], z[c_idx], c_idx, n_matches, None, tie_tol)
        for pos, u in enumerate(t_idx):
            matches[int(u)] = raw_t[pos]
    if estimand in ("ate", "atc"):
        raw_c = _knn_multivar_tie_exact(z[c_idx], z[t_idx], t_idx, n_matches, None, tie_tol)
        for pos, u in enumerate(c_idx):
            matches[int(u)] = raw_c[pos]

    target_units = (
        np.arange(n, dtype=np.int64)
        if estimand == "ate"
        else (t_idx if estimand == "att" else c_idx)
    )

    match_counts = np.zeros(n, dtype=np.float64)
    match_counts_sq = np.zeros(n, dtype=np.float64)
    tau_uncorr = np.zeros(n, dtype=np.float64)
    dist_sum = 0.0
    pair_count = 0
    max_dist = 0.0

    for u in target_units:
        jm = matches[int(u)]
        mf = float(len(jm))
        inv_m = 1.0 / mf
        inv_m2 = inv_m * inv_m
        s_y = 0.0
        for dist, j in jm:
            match_counts[j] += inv_m
            match_counts_sq[j] += inv_m2
            dist_sum += dist
            pair_count += 1
            max_dist = max(max_dist, dist)
            s_y += float(y[j])
        mean_yj = s_y * inv_m
        tau_uncorr[u] = (float(y[u]) - mean_yj) if d[u] == 1.0 else (mean_yj - float(y[u]))

    est_uncorr = float(np.mean(tau_uncorr[target_units]))

    tau_i = tau_uncorr.copy()
    if bias_adjust == "none":
        est_final = est_uncorr
        bias_corr = 0.0
    else:
        g0 = None
        g1 = None
        if estimand in ("ate", "att"):
            dc = np.column_stack([np.ones(n0, dtype=np.float64), x[c_idx]])
            if bias_adjust == "weighted":
                sw = np.sqrt(match_counts[c_idx])
                gamma0, *_ = sla.lstsq(dc * sw[:, None], y[c_idx] * sw, lapack_driver="gelsy")
            else:
                gamma0 = _fit_ols_qr(dc, y[c_idx])
            g0 = gamma0[1:]
        if estimand in ("ate", "atc"):
            dt = np.column_stack([np.ones(n1, dtype=np.float64), x[t_idx]])
            if bias_adjust == "weighted":
                sw = np.sqrt(match_counts[t_idx])
                gamma1, *_ = sla.lstsq(dt * sw[:, None], y[t_idx] * sw, lapack_driver="gelsy")
            else:
                gamma1 = _fit_ols_qr(dt, y[t_idx])
            g1 = gamma1[1:]

        for u in target_units:
            jm = matches[int(u)]
            xu = x[u]
            if d[u] == 1.0:
                assert g0 is not None
                y0_t = float(np.mean([y[j] + np.dot(xu - x[j], g0) for _, j in jm]))
                tau_i[u] = float(y[u]) - y0_t
            else:
                assert g1 is not None
                y1_t = float(np.mean([y[j] + np.dot(xu - x[j], g1) for _, j in jm]))
                tau_i[u] = y1_t - float(y[u])
        est_final = float(np.mean(tau_i[target_units]))
        bias_corr = est_uncorr - est_final

    # Within-arm variance matches.
    cond_var = np.zeros(n, dtype=np.float64)
    w_t = _knn_multivar_tie_exact(z[t_idx], z[t_idx], t_idx, variance_matches, t_idx, tie_tol)
    w_c = _knn_multivar_tie_exact(z[c_idx], z[c_idx], c_idx, variance_matches, c_idx, tie_tol)
    for pos, u in enumerate(t_idx):
        nbrs = w_t[pos]
        lj = float(len(nbrs))
        my = float(np.mean([y[j] for _, j in nbrs]))
        cond_var[u] = (lj / (lj + 1.0)) * ((float(y[u]) - my) ** 2)
    for pos, u in enumerate(c_idx):
        nbrs = w_c[pos]
        lj = float(len(nbrs))
        my = float(np.mean([y[j] for _, j in nbrs]))
        cond_var[u] = (lj / (lj + 1.0)) * ((float(y[u]) - my) ** 2)

    wt = np.zeros(n, dtype=np.float64)
    wc = np.zeros(n, dtype=np.float64)
    if estimand == "ate":
        km = match_counts
        km2 = match_counts_sq
        var_pop = float(
            np.sum((tau_i - est_final) ** 2 + (km * km + 2.0 * km - km2) * cond_var)
        ) / (nf * nf)
        var_samp = float(np.sum((1.0 + km) ** 2 * cond_var)) / (nf * nf)
        wt[t_idx] = 1.0 + km[t_idx]
        wc[c_idx] = 1.0 + km[c_idx]
        n_mt = n1
        n_mc = n0
    elif estimand == "att":
        n1f = float(n1)
        km_c = match_counts[c_idx]
        km2_c = match_counts_sq[c_idx]
        var_pop = (
            float(np.sum((tau_i[t_idx] - est_final) ** 2))
            + float(np.sum((km_c * km_c - km2_c) * cond_var[c_idx]))
        ) / (n1f * n1f)
        var_samp = (
            float(np.sum(cond_var[t_idx])) + float(np.sum(km_c * km_c * cond_var[c_idx]))
        ) / (n1f * n1f)
        wt[t_idx] = 1.0
        wc[c_idx] = km_c
        n_mt = n1
        n_mc = int(np.sum(km_c > 0.0))
    else:
        n0f = float(n0)
        km_t = match_counts[t_idx]
        km2_t = match_counts_sq[t_idx]
        var_pop = (
            float(np.sum((tau_i[c_idx] - est_final) ** 2))
            + float(np.sum((km_t * km_t - km2_t) * cond_var[t_idx]))
        ) / (n0f * n0f)
        var_samp = (
            float(np.sum(cond_var[c_idx])) + float(np.sum(km_t * km_t * cond_var[t_idx]))
        ) / (n0f * n0f)
        wt[t_idx] = km_t
        wc[c_idx] = 1.0
        n_mt = int(np.sum(km_t > 0.0))
        n_mc = n0

    se_pop = math.sqrt(max(0.0, var_pop))
    se_samp = math.sqrt(max(0.0, var_samp))

    se_ai_2016: float | None = None
    if is_1d and ps is not None:
        design = ps["design"]
        k_des = design.shape[1]
        e = ps["probs"]
        j_cov_t = min(max(variance_matches, 2), n1 - 1)
        j_cov_c = min(max(variance_matches, 2), n0 - 1)
        t_nbrs = _knn_multivar_tie_exact(z[t_idx], z[t_idx], t_idx, j_cov_t, t_idx, tie_tol)
        c_nbrs = _knn_multivar_tie_exact(z[c_idx], z[c_idx], c_idx, j_cov_c, c_idx, tie_tol)
        local_cov = np.zeros((n, k_des), dtype=np.float64)
        for arm_idx, nbr_list in ((t_idx, t_nbrs), (c_idx, c_nbrs)):
            for pos, u in enumerate(arm_idx):
                ids = np.array([int(u)] + [j for _, j in nbr_list[pos]], dtype=np.int64)
                yy = y[ids] - np.mean(y[ids])
                xx = design[ids] - np.mean(design[ids], axis=0, keepdims=True)
                local_cov[u] = (yy @ xx) / float(ids.shape[0] - 1)
        cf, low = sla.cho_factor(ps["fisher"], lower=True)
        if estimand == "ate":
            wts = np.where(d == 1.0, (1.0 - e) / e, e / (1.0 - e))
            c_vec = (wts @ local_cov) / nf
            quad = float(np.dot(c_vec, sla.cho_solve((cf, low), c_vec)))
            se_ai_2016 = math.sqrt(max(0.0, var_pop - quad))
        elif estimand == "att":
            p_ret = float(n1) / nf
            ec = e[c_idx]
            c2_raw = (((tau_i[t_idx] - est_final) * (1.0 - e[t_idx])) @ design[t_idx]) / nf
            c_e1me = (ec @ local_cov[c_idx]) / nf
            c_e2 = (((ec * ec) / (1.0 - ec)) @ local_cov[c_idx]) / nf
            c_tot = c2_raw + c_e2
            c_tau = c2_raw - c_e1me
            q_tot = float(np.dot(c_tot, sla.cho_solve((cf, low), c_tot)))
            q_tau = float(np.dot(c_tau, sla.cho_solve((cf, low), c_tau)))
            se_ai_2016 = math.sqrt(
                max(0.0, var_pop - q_tot / (p_ret * p_ret) + q_tau / (p_ret * p_ret))
            )
        else:
            q_ret = float(n0) / nf
            et = e[t_idx]
            om = 1.0 - et
            c2_raw = (((tau_i[c_idx] - est_final) * e[c_idx]) @ design[c_idx]) / nf
            c_e1me = (om @ local_cov[t_idx]) / nf
            c_1me2 = (((om * om) / et) @ local_cov[t_idx]) / nf
            c_tot = c2_raw - c_1me2
            c_tau = c2_raw + c_e1me
            q_tot = float(np.dot(c_tot, sla.cho_solve((cf, low), c_tot)))
            q_tau = float(np.dot(c_tau, sla.cho_solve((cf, low), c_tau)))
            se_ai_2016 = math.sqrt(
                max(0.0, var_pop - q_tot / (q_ret * q_ret) + q_tau / (q_ret * q_ret))
            )

    inf_pop = inference_summary(est_final, se_pop, alpha)
    inf_samp = inference_summary(est_final, se_samp, alpha)

    out = {
        "estimand": estimand,
        "estimate": est_final,
        "estimate_uncorrected": est_uncorr,
        "bias_correction": bias_corr,
        "se_ai_population": se_pop,
        "se_ai_sample": se_samp,
        "se_ai_2016_ps": se_ai_2016,
        "inference_population": inf_pop,
        "inference_sample": inf_samp,
        "n_matched_treated": int(n_mt),
        "n_matched_control": int(n_mc),
        "dropped_units": 0,
        "mean_match_distance": dist_sum / float(pair_count),
        "max_match_distance": max_dist,
    }
    return out, wt, wc


# ---------------------------------------------------------------------------
# 6. Pre/Post Balance Diagnostics (SMD, VR, Two-Sample Weighted KS, ESS)
# ---------------------------------------------------------------------------

def _weighted_mean_var(values: np.ndarray, w_norm: np.ndarray, sum_w_sq: float) -> tuple[float, float]:
    mu = float(np.dot(w_norm, values))
    denom = 1.0 - sum_w_sq
    if denom <= 1e-15:
        return mu, 0.0
    var = float(np.dot(w_norm, (values - mu) ** 2)) / denom
    return mu, max(0.0, var)


def _ks_pre_post(
    xt: np.ndarray,
    wt_norm: np.ndarray,
    xc: np.ndarray,
    wc_norm: np.ndarray,
) -> tuple[float, float]:
    n1 = xt.shape[0]
    n0 = xc.shape[0]
    x_all = np.concatenate([xt, xc])
    g_t = np.concatenate([np.ones(n1, dtype=np.float64), np.zeros(n0, dtype=np.float64)])
    g_c = 1.0 - g_t
    wt_all = np.concatenate([wt_norm, np.zeros(n0, dtype=np.float64)])
    wc_all = np.concatenate([np.zeros(n1, dtype=np.float64), wc_norm])

    order = np.argsort(x_all, kind="quicksort")
    xs = x_all[order]
    cdf1_pre = np.cumsum(g_t[order]) / float(n1)
    cdf0_pre = np.cumsum(g_c[order]) / float(n0)
    cdf1_post = np.cumsum(wt_all[order])
    cdf0_post = np.cumsum(wc_all[order])

    # Evaluate differences strictly at the end of each unique knot group (exact tie handling).
    knot_end = np.empty(xs.shape[0], dtype=bool)
    knot_end[:-1] = xs[:-1] != xs[1:]
    knot_end[-1] = True

    ks_pre = float(np.max(np.abs(cdf1_pre[knot_end] - cdf0_pre[knot_end])))
    ks_post = float(np.max(np.abs(cdf1_post[knot_end] - cdf0_post[knot_end])))
    return min(max(ks_pre, 0.0), 1.0), min(max(ks_post, 0.0), 1.0)


def compute_balance(
    x: np.ndarray,
    d: np.ndarray,
    feature_names: list[str],
    w_treated: np.ndarray,
    w_control: np.ndarray,
    denominator: str = "pooled",
    smd_threshold: float = 0.10,
) -> dict[str, Any]:
    t_mask = d == 1.0
    c_mask = d == 0.0
    wt_raw = w_treated[t_mask]
    wc_raw = w_control[c_mask]
    wt_norm = wt_raw / float(np.sum(wt_raw))
    wc_norm = wc_raw / float(np.sum(wc_raw))
    sum_wt_sq = float(np.sum(wt_norm * wt_norm))
    sum_wc_sq = float(np.sum(wc_norm * wc_norm))

    x_t = np.asfortranarray(x[t_mask])
    x_c = np.asfortranarray(x[c_mask])

    p = x.shape[1]
    rows = []
    for j in range(p):
        xt = x_t[:, j]
        xc = x_c[:, j]
        m1_pre = float(np.mean(xt))
        m0_pre = float(np.mean(xc))
        v1_pre = float(np.var(xt, ddof=1))
        v0_pre = float(np.var(xc, ddof=1))
        sd1_pre = math.sqrt(max(0.0, v1_pre))
        sd0_pre = math.sqrt(max(0.0, v0_pre))

        m1_post, v1_post = _weighted_mean_var(xt, wt_norm, sum_wt_sq)
        m0_post, v0_post = _weighted_mean_var(xc, wc_norm, sum_wc_sq)

        if denominator == "pooled":
            denom = math.sqrt(max(0.0, 0.5 * (v1_pre + v0_pre)))
        elif denominator == "treated":
            denom = sd1_pre
        elif denominator == "control":
            denom = sd0_pre
        else:
            raise ValueError(f"Unknown denominator: {denominator}")

        smd_pre = (m1_pre - m0_pre) / denom if denom > 0.0 else (0.0 if m1_pre == m0_pre else float("nan"))
        smd_post = (m1_post - m0_post) / denom if denom > 0.0 else (0.0 if m1_post == m0_post else float("nan"))
        vr_pre = v1_pre / v0_pre if v0_pre > 0.0 else (1.0 if v1_pre == 0.0 else math.inf)
        vr_post = v1_post / v0_post if v0_post > 0.0 else (1.0 if v1_post == 0.0 else math.inf)
        ks_pre, ks_post = _ks_pre_post(xt, wt_norm, xc, wc_norm)

        rows.append(
            {
                "name": feature_names[j],
                "mean_treated_pre": m1_pre,
                "mean_control_pre": m0_pre,
                "mean_treated_post": m1_post,
                "mean_control_post": m0_post,
                "smd_pre": smd_pre,
                "smd_post": smd_post,
                "abs_smd_pre": abs(smd_pre),
                "abs_smd_post": abs(smd_post),
                "variance_ratio_pre": vr_pre,
                "variance_ratio_post": vr_post,
                "ks_pre": ks_pre,
                "ks_post": ks_post,
            }
        )

    rows.sort(key=lambda r: r["abs_smd_pre"], reverse=True)
    abs_pre = [r["abs_smd_pre"] for r in rows]
    abs_post = [r["abs_smd_post"] for r in rows]
    pf = float(p)
    return {
        "max_abs_smd_pre": max(abs_pre),
        "max_abs_smd_post": max(abs_post),
        "mean_abs_smd_pre": sum(abs_pre) / pf,
        "mean_abs_smd_post": sum(abs_post) / pf,
        "share_below_0_10_pre": sum(1 for v in abs_pre if v < smd_threshold) / pf,
        "share_below_0_10_post": sum(1 for v in abs_post if v < smd_threshold) / pf,
        "ess_treated": kish_ess(wt_raw),
        "ess_control": kish_ess(wc_raw),
        "covariates": rows,
    }


# ---------------------------------------------------------------------------
# Pipelines: `parity` (full suite) and `bench` (matches Rust `ipw bench`)
# ---------------------------------------------------------------------------

def run_parity_suite(y: np.ndarray, d: np.ndarray, x: np.ndarray, names: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ps_json, ps = fit_propensity_logit(x, d, names)

    ipw_ate_ht, _, _ = estimate_ipw(y, d, ps, "ate", "horvitz_thompson")
    ipw_ate_hajek, wt_ate, wc_ate = estimate_ipw(y, d, ps, "ate", "hajek")
    ipw_att_ht, _, _ = estimate_ipw(y, d, ps, "att", "horvitz_thompson")
    ipw_att_hajek, _, _ = estimate_ipw(y, d, ps, "att", "hajek")
    ipw_atc_hajek, _, _ = estimate_ipw(y, d, ps, "atc", "hajek")
    ipw_ato_hajek, wt_ato, wc_ato = estimate_ipw(y, d, ps, "ato", "hajek")

    c_g: dict[int, np.ndarray] = {}
    c_p: dict[int, np.ndarray] = {}
    aipw_ate = estimate_aipw(y, d, ps, "ate", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_ate_norm = estimate_aipw(y, d, ps, "ate", True, cached_gammas=c_g, cached_preds=c_p)
    aipw_att = estimate_aipw(y, d, ps, "att", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_atc = estimate_aipw(y, d, ps, "atc", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_ato = estimate_aipw(y, d, ps, "ato", False, cached_gammas=c_g, cached_preds=c_p)

    ebal_att_m1, wt_eb, wc_eb = estimate_ebal(y, d, x, "att", 1, include_weights_head=True)
    try:
        ebal_att_m2, _, _ = estimate_ebal(y, d, x, "att", 2, include_weights_head=True)
        ebal_att_m2_out: Any = ebal_att_m2
    except (ValueError, sla.LinAlgError) as exc:
        ebal_att_m2_out = f"infeasible: {exc}"
    ebal_ate_m1, _, _ = estimate_ebal(y, d, x, "ate", 1, include_weights_head=True)

    m_att_mah_u, _, _ = _estimate_matching_general(y, d, x, None, "att", "mahalanobis", 1, 2, "none")
    m_att_mah_bc, wt_m, wc_m = _estimate_matching_general(
        y, d, x, None, "att", "mahalanobis", 1, 2, "unweighted"
    )
    m_ate_mah_bc, _, _ = _estimate_matching_general(
        y, d, x, None, "ate", "mahalanobis", 1, 2, "unweighted"
    )
    m_att_iv_bc, _, _ = _estimate_matching_general(
        y, d, x, None, "att", "ivariance", 1, 2, "unweighted"
    )
    m_att_ps_u, _, _ = _estimate_matching_general(y, d, x, ps, "att", "ps", 1, 2, "none")

    bal_ipw_ate = compute_balance(x, d, names, wt_ate, wc_ate, "pooled")
    bal_ato = compute_balance(x, d, names, wt_ato, wc_ato, "pooled")
    bal_ebal_att = compute_balance(x, d, names, wt_eb, wc_eb, "treated")
    bal_match_att = compute_balance(x, d, names, wt_m, wc_m, "treated")

    elapsed_ms = (time.perf_counter() - t0) * 1_000.0
    return {
        "command": "parity",
        "elapsed_ms": elapsed_ms,
        "n_obs": int(y.shape[0]),
        "n_treated": int(np.sum(d == 1.0)),
        "n_control": int(np.sum(d == 0.0)),
        "n_features": int(x.shape[1]),
        "feature_names": names,
        "propensity_mle": ps_json,
        "ipw": {
            "ate_ht": ipw_ate_ht,
            "ate_hajek": ipw_ate_hajek,
            "att_ht": ipw_att_ht,
            "att_hajek": ipw_att_hajek,
            "atc_hajek": ipw_atc_hajek,
            "ato_hajek": ipw_ato_hajek,
        },
        "aipw": {
            "ate": aipw_ate,
            "ate_normalized": aipw_ate_norm,
            "att": aipw_att,
            "atc": aipw_atc,
            "ato": aipw_ato,
        },
        "entropy_balancing": {
            "att_m1": ebal_att_m1,
            "att_m2": ebal_att_m2_out,
            "ate_m1": ebal_ate_m1,
        },
        "matching": {
            "att_mahalanobis_m1_uncorr": m_att_mah_u,
            "att_mahalanobis_m1_bc": m_att_mah_bc,
            "ate_mahalanobis_m1_bc": m_ate_mah_bc,
            "att_ivariance_m1_bc": m_att_iv_bc,
            "att_ps_m1_uncorr": m_att_ps_u,
        },
        "balance": {
            "ipw_ate_hajek": bal_ipw_ate,
            "ipw_ato_hajek": bal_ato,
            "ebal_att_m1": bal_ebal_att,
            "matching_att_mahalanobis": bal_match_att,
        },
    }


def run_core_pipeline_py(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    names: list[str],
    run_mahal: bool,
) -> tuple[dict[str, Any], dict[str, float]]:
    t_ps = time.perf_counter()
    ps_json, ps = fit_propensity_logit(x, d, names)
    ps_ms = (time.perf_counter() - t_ps) * 1_000.0

    t_ipw = time.perf_counter()
    ipw_ate_hajek, wt_ate, wc_ate = estimate_ipw(y, d, ps, "ate", "hajek")
    ipw_ate_ht, _, _ = estimate_ipw(y, d, ps, "ate", "horvitz_thompson")
    ipw_att_hajek, _, _ = estimate_ipw(y, d, ps, "att", "hajek")
    ipw_ato_hajek, wt_ato, wc_ato = estimate_ipw(y, d, ps, "ato", "hajek")
    ipw_ms = (time.perf_counter() - t_ipw) * 1_000.0

    t_aipw = time.perf_counter()
    c_g: dict[int, np.ndarray] = {}
    c_p: dict[int, np.ndarray] = {}
    aipw_ate = estimate_aipw(y, d, ps, "ate", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_att = estimate_aipw(y, d, ps, "att", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_ato = estimate_aipw(y, d, ps, "ato", False, cached_gammas=c_g, cached_preds=c_p)
    aipw_ms = (time.perf_counter() - t_aipw) * 1_000.0

    t_ebal = time.perf_counter()
    ebal_att, wt_eb, wc_eb = estimate_ebal(y, d, x, "att", 1, include_weights_head=False)
    ebal_ate, _, _ = estimate_ebal(y, d, x, "ate", 1, include_weights_head=False)
    ebal_ms = (time.perf_counter() - t_ebal) * 1_000.0

    t_match = time.perf_counter()
    match_ps_att, _, _ = _estimate_matching_1d_ps(y, d, x, ps, "att", 1, 2, "unweighted")
    match_map: dict[str, Any] = {"att_ps_m1_bc": match_ps_att}
    if run_mahal:
        m_mah, _, _ = _estimate_matching_general(y, d, x, None, "att", "mahalanobis", 1, 2, "unweighted")
        match_map["att_mahalanobis_m1_bc"] = m_mah
    match_ms = (time.perf_counter() - t_match) * 1_000.0

    t_bal = time.perf_counter()
    bal_ipw_ate = compute_balance(x, d, names, wt_ate, wc_ate, "pooled")
    bal_ato = compute_balance(x, d, names, wt_ato, wc_ato, "pooled")
    bal_ebal_att = compute_balance(x, d, names, wt_eb, wc_eb, "treated")
    bal_ms = (time.perf_counter() - t_bal) * 1_000.0

    timings = {
        "ps_mle_ms": ps_ms,
        "ipw_ms": ipw_ms,
        "aipw_ms": aipw_ms,
        "ebal_ms": ebal_ms,
        "matching_ms": match_ms,
        "balance_ms": bal_ms,
    }
    key_est: dict[str, float] = {
        "ps_log_likelihood": ps_json["log_likelihood"],
        "ps_roc_auc": ps_json["roc_auc"],
        "ipw_ate_hajek": ipw_ate_hajek["estimate"],
        "ipw_ate_hajek_se": ipw_ate_hajek["se_m_est"],
        "ipw_ato_hajek": ipw_ato_hajek["estimate"],
        "ipw_ato_max_smd_post": bal_ato["max_abs_smd_post"],
        "aipw_ate": aipw_ate["estimate"],
        "aipw_ate_se_eif": aipw_ate["se_eif"],
        "aipw_att": aipw_att["estimate"],
        "ebal_att": ebal_att["estimate"],
        "ebal_att_se": ebal_att["se_m_est"],
        "ebal_att_max_smd_post": bal_ebal_att["max_abs_smd_post"],
        "ebal_ate": ebal_ate["estimate"],
        "match_ps_att": match_ps_att["estimate"],
        "match_ps_att_se": match_ps_att["se_ai_population"],
    }
    if "att_mahalanobis_m1_bc" in match_map:
        key_est["match_mahalanobis_att"] = match_map["att_mahalanobis_m1_bc"]["estimate"]
        key_est["match_mahalanobis_att_se"] = match_map["att_mahalanobis_m1_bc"]["se_ai_population"]

    detail = {
        "propensity_mle": ps_json,
        "ipw": {
            "ate_hajek": ipw_ate_hajek,
            "ate_ht": ipw_ate_ht,
            "att_hajek": ipw_att_hajek,
            "ato_hajek": ipw_ato_hajek,
        },
        "aipw": {
            "ate": aipw_ate,
            "att": aipw_att,
            "ato": aipw_ato,
        },
        "entropy_balancing": {
            "att": ebal_att,
            "ate": ebal_ate,
        },
        "matching": match_map,
        "balance": {
            "ipw_ate_hajek": bal_ipw_ate,
            "ipw_ato_hajek": bal_ato,
            "ebal_att": bal_ebal_att,
        },
        "key_estimates": key_est,
    }
    return detail, timings


def run_bench_suite(path: Path, runs: int = 3) -> dict[str, Any]:
    t_cold = time.perf_counter()
    t_l0 = time.perf_counter()
    y, d, x, names = load_csv(path)
    cold_load_ms = (time.perf_counter() - t_l0) * 1_000.0
    run_mahal = y.shape[0] <= 10_000
    t_c0 = time.perf_counter()
    detail, _ = run_core_pipeline_py(y, d, x, names, run_mahal)
    cold_compute_ms = (time.perf_counter() - t_c0) * 1_000.0
    cold_e2e_ms = (time.perf_counter() - t_cold) * 1_000.0

    warm_e2e: list[float] = []
    warm_load: list[float] = []
    warm_comp: list[float] = []
    stage_lists: dict[str, list[float]] = {
        "ps_mle_ms": [],
        "ipw_ms": [],
        "aipw_ms": [],
        "ebal_ms": [],
        "matching_ms": [],
        "balance_ms": [],
    }
    for _ in range(runs):
        t_e = time.perf_counter()
        t_l = time.perf_counter()
        y_r, d_r, x_r, n_r = load_csv(path)
        l_ms = (time.perf_counter() - t_l) * 1_000.0
        t_c = time.perf_counter()
        detail, tm = run_core_pipeline_py(y_r, d_r, x_r, n_r, run_mahal)
        c_ms = (time.perf_counter() - t_c) * 1_000.0
        e_ms = (time.perf_counter() - t_e) * 1_000.0
        warm_load.append(l_ms)
        warm_comp.append(c_ms)
        warm_e2e.append(e_ms)
        for k, v in tm.items():
            stage_lists[k].append(v)

    stage_medians = {"load_ms": float(np.median(warm_load))}
    for k, vs in stage_lists.items():
        stage_medians[k] = float(np.median(vs))

    out = {
        "command": "bench",
        "runs": runs,
        "n_obs": int(y.shape[0]),
        "n_treated": int(np.sum(d == 1.0)),
        "n_control": int(np.sum(d == 0.0)),
        "n_features": int(x.shape[1]),
        "cold_end_to_end_ms": cold_e2e_ms,
        "cold_load_ms": cold_load_ms,
        "cold_compute_ms": cold_compute_ms,
        "warm_end_to_end_runs_ms": warm_e2e,
        "warm_compute_runs_ms": warm_comp,
        "median_end_to_end_ms": float(np.median(warm_e2e)),
        "median_compute_ms": float(np.median(warm_comp)),
        "median_ms": float(np.median(warm_comp)),
        "scale_ms_median": float(np.median(warm_comp)),
        "peak_rss_mb": peak_rss_mb(),
        "stage_medians_ms": stage_medians,
        **detail,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python parity/benchmark oracle for ipw-rs")
    parser.add_argument("--input", type=Path, default=None, help="Single CSV path to run")
    parser.add_argument("--mode", choices=("parity", "bench"), default="bench")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.input is not None:
        if args.mode == "parity":
            y, d, x, names = load_csv(args.input)
            res = run_parity_suite(y, d, x, names)
            res["peak_rss_mb"] = peak_rss_mb()
        else:
            res = run_bench_suite(args.input, runs=args.runs)
        text = json.dumps(res, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return

    # Default standalone mode: run parity.csv + scale.csv (+ real cohorts if present).
    parity_path = DATA_DIR / "parity.csv"
    scale_path = DATA_DIR / "scale.csv"
    if not parity_path.is_file() or not scale_path.is_file():
        raise FileNotFoundError(
            "Missing benchmarks/data/parity.csv or scale.csv; run benchmarks/generate_data.py first"
        )

    y_p, d_p, x_p, n_p = load_csv(parity_path)
    parity_res = run_parity_suite(y_p, d_p, x_p, n_p)
    scale_res = run_bench_suite(scale_path, runs=args.runs)

    combined: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "statsmodels_version": sm.__version__,
        "peak_rss_mb": peak_rss_mb(),
        "scale_ms_median": float(scale_res["median_compute_ms"]),
        "parity": parity_res,
        "scale": scale_res,
    }

    for real_name in ("real_cms_hrrp", "real_cdc_places_usaleep"):
        rp = DATA_DIR / f"{real_name}.csv"
        if rp.is_file():
            yr, dr, xr, nr = load_csv(rp)
            combined[real_name] = run_parity_suite(yr, dr, xr, nr)

    out_path = args.output or DEFAULT_OUTPUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(out_path),
                "parity_elapsed_ms": parity_res["elapsed_ms"],
                "scale_median_compute_ms": scale_res["median_compute_ms"],
                "scale_median_e2e_ms": scale_res["median_end_to_end_ms"],
                "peak_rss_mb": combined["peak_rss_mb"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
