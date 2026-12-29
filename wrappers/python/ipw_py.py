"""Zero-dependency Python wrapper for the pure-Rust ``ipw`` CLI binary (``ipw-rs``).

Bridges NumPy arrays, pandas/dict tables, or CSV files directly to the compiled
``ipw`` binary (built from ``crates/ipw-cli``) via temporary RFC-4180 CSV and
JSON marshaling, returning structured result objects with ``numpy.ndarray``
fields. Requires only the Python standard library and ``numpy``.

Quickstart doctest
------------------
>>> import numpy as np
>>> rng = np.random.default_rng(2026)
>>> n = 300
>>> X = rng.normal(size=(n, 3))
>>> logits = -0.2 + 0.6 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2]
>>> p = 1.0 / (1.0 + np.exp(-logits))
>>> d = (rng.uniform(size=n) < p).astype(np.int64)
>>> y = 1.0 + 2.5 * d + 0.8 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(scale=0.5, size=n)
>>> ps = fit_propensity(y, d, X)
>>> isinstance(ps.coefficients, np.ndarray) and ps.coefficients.shape == (4,)
True
>>> aipw = estimate_aipw(y, d, X, estimand="ate")
>>> abs(aipw.estimate - 2.5) < 0.3 and aipw.se_eif > 0.0
True
>>> isinstance(aipw.gamma_treated, np.ndarray) and aipw.gamma_treated.shape == (4,)
True
>>> ato = estimate_ipw(y, d, X, estimand="ato")
>>> isinstance(ato.ci, np.ndarray) and ato.ci[0] < ato.estimate < ato.ci[1]
True
>>> bal = compute_balance(y, d, X, method="ipw", estimand="ato")
>>> isinstance(bal.smd_post, np.ndarray) and float(bal.max_abs_smd_post) < 1e-12
True
>>> ebal = estimate_ebal(y, d, X, estimand="att", moments=1)
>>> isinstance(ebal.control_dual_multipliers, np.ndarray)
True
>>> abs(ebal.estimate - 2.5) < 0.3
True
>>> match = estimate_matching(y, d, X, estimand="att", metric="mahalanobis")
>>> abs(match.estimate - 2.5) < 0.4 and match.se_ai_population > 0.0
True
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "AipwResult",
    "BalanceResult",
    "EbalResult",
    "IpwCliError",
    "IpwEngine",
    "IpwResult",
    "MatchingResult",
    "PropensityResult",
    "SuiteResult",
    "compute_balance",
    "estimate_aipw",
    "estimate_ebal",
    "estimate_ipw",
    "estimate_matching",
    "estimate_suite",
    "find_ipw_binary",
    "fit_propensity",
]


class IpwCliError(RuntimeError):
    """Raised when the underlying ``ipw`` CLI binary exits with a non-zero status."""

    def __init__(
        self,
        cmd: Sequence[str],
        returncode: int,
        stderr: str,
        stdout: str = "",
    ) -> None:
        self.cmd = tuple(cmd)
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout
        detail = stderr.strip() or stdout.strip() or f"exit code {returncode}"
        super().__init__(f"ipw CLI failed (exit {returncode}): {detail}")


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_ipw_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``ipw`` / ``ipw-cli`` executable.

    Search order:
    1. Explicit ``binary`` argument.
    2. ``IPW_BIN`` or ``IPW_CLI_BIN`` environment variables.
    3. ``$CARGO_TARGET_DIR/{release,debug}/{ipw,ipw-cli}``.
    4. Workspace-relative ``<repo_root>/target/{release,debug}/{ipw,ipw-cli}``
       and ``<cwd>/target/{release,debug}/{ipw,ipw-cli}``.
    5. ``PATH`` lookup for ``ipw`` and ``ipw-cli``.
    """
    exe_names = ("ipw.exe", "ipw-cli.exe", "ipw", "ipw-cli") if os.name == "nt" else ("ipw", "ipw-cli")

    if binary is not None:
        p = Path(binary).expanduser().resolve()
        if _is_executable_file(p):
            return p
        raise FileNotFoundError(f"Specified ipw binary is not executable: {p}")

    for env_key in ("IPW_BIN", "IPW_CLI_BIN"):
        env_val = os.environ.get(env_key)
        if env_val:
            p = Path(env_val).expanduser().resolve()
            if _is_executable_file(p):
                return p

    target_roots: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_roots.append(Path(cargo_target).expanduser())

    module_dir = Path(__file__).resolve().parent
    # wrappers/python/ipw_py.py -> repo root is two levels up
    if len(module_dir.parents) >= 2:
        target_roots.append(module_dir.parents[1] / "target")
    target_roots.append(Path.cwd() / "target")

    for root in target_roots:
        for profile in ("release", "debug"):
            for name in exe_names:
                cand = root / profile / name
                if _is_executable_file(cand):
                    return cand.resolve()

    for name in ("ipw", "ipw-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate compiled `ipw` binary. Build it with `cargo build --release` "
        "in the ipw-rs repository or set the IPW_BIN environment variable."
    )


def _to_f64_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _optional_f64_array(values: Any) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values, dtype=np.float64)


def _convert_numeric_lists(obj: Any) -> Any:
    """Recursively convert homogeneous numeric lists in JSON dicts into ``np.ndarray``."""
    if isinstance(obj, dict):
        return {k: _convert_numeric_lists(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if obj and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj):
            return np.asarray(obj, dtype=np.float64)
        return [_convert_numeric_lists(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Typed Result Dataclasses (with NumPy array fields)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropensityResult:
    """Logistic propensity score MLE result from ``ipw ps``."""

    n_obs: int
    n_treated: int
    n_control: int
    parameter_names: tuple[str, ...]
    coefficients: np.ndarray
    se_mle: np.ndarray
    se_hc0: np.ndarray
    z_stats: np.ndarray
    p_values: np.ndarray
    log_likelihood: float
    null_log_likelihood: float
    deviance: float
    mcfadden_r2: float
    aic: float
    bic: float
    brier_score: float
    roc_auc: float
    iterations: int
    grad_inf_norm: float
    elapsed_ms: float
    raw: dict[str, Any]

    @property
    def summary_matrix(self) -> np.ndarray:
        """Return ``(k, 5)`` float64 matrix: ``[coef, se_mle, se_hc0, z_stat, p_value]``."""
        return np.column_stack(
            (self.coefficients, self.se_mle, self.se_hc0, self.z_stats, self.p_values)
        )

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> PropensityResult:
        return cls(
            n_obs=int(payload.get("n_obs", 0)),
            n_treated=int(payload.get("n_treated", 0)),
            n_control=int(payload.get("n_control", 0)),
            parameter_names=tuple(payload["parameter_names"]),
            coefficients=_to_f64_array(payload["coefficients"]),
            se_mle=_to_f64_array(payload["se_mle"]),
            se_hc0=_to_f64_array(payload["se_hc0"]),
            z_stats=_to_f64_array(payload["z_stats"]),
            p_values=_to_f64_array(payload["p_values"]),
            log_likelihood=float(payload["log_likelihood"]),
            null_log_likelihood=float(payload["null_log_likelihood"]),
            deviance=float(payload["deviance"]),
            mcfadden_r2=float(payload["mcfadden_r2"]),
            aic=float(payload["aic"]),
            bic=float(payload["bic"]),
            brier_score=float(payload["brier_score"]),
            roc_auc=float(payload["roc_auc"]),
            iterations=int(payload["iterations"]),
            grad_inf_norm=float(payload["grad_inf_norm"]),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            raw=payload,
        )


@dataclass(frozen=True)
class IpwResult:
    """Inverse-probability / overlap-weighting result from ``ipw ipw``."""

    estimand: str
    normalization: str
    estimate: float
    se_m_est: float
    se_fixed_weights: float
    z_stat: float
    p_value: float
    ci: np.ndarray
    potential_outcomes: np.ndarray
    ess_treated: float
    ess_control: float
    n_trimmed: int
    ps_roc_auc: float | None
    elapsed_ms: float
    inference_m_est: dict[str, float]
    inference_fixed: dict[str, float]
    raw: dict[str, Any]

    @property
    def mu0(self) -> float:
        return float(self.potential_outcomes[0])

    @property
    def mu1(self) -> float:
        return float(self.potential_outcomes[1])

    @property
    def ci_lower(self) -> float:
        return float(self.ci[0])

    @property
    def ci_upper(self) -> float:
        return float(self.ci[1])

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> IpwResult:
        inf_m = payload["inference_m_est"]
        return cls(
            estimand=str(payload["estimand"]),
            normalization=str(payload["normalization"]),
            estimate=float(payload["estimate"]),
            se_m_est=float(payload["se_m_est"]),
            se_fixed_weights=float(payload["se_fixed_weights"]),
            z_stat=float(inf_m["z_stat"]),
            p_value=float(payload["p_value"]),
            ci=np.array([float(payload["ci_lower"]), float(payload["ci_upper"])], dtype=np.float64),
            potential_outcomes=np.array([float(payload["mu0"]), float(payload["mu1"])], dtype=np.float64),
            ess_treated=float(payload["ess_treated"]),
            ess_control=float(payload["ess_control"]),
            n_trimmed=int(payload["n_trimmed"]),
            ps_roc_auc=None if payload.get("ps_roc_auc") is None else float(payload["ps_roc_auc"]),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            inference_m_est={k: float(v) for k, v in inf_m.items()},
            inference_fixed={k: float(v) for k, v in payload["inference_fixed"].items()},
            raw=payload,
        )


@dataclass(frozen=True)
class AipwResult:
    """Doubly robust AIPW result from ``ipw aipw``."""

    estimand: str
    estimate: float
    se_eif: float
    se_m_est: float | None
    z_stat: float
    p_value: float
    ci: np.ndarray
    potential_outcomes: np.ndarray
    gamma_treated: np.ndarray | None
    gamma_control: np.ndarray | None
    cross_fitted: bool
    ess_treated: float
    ess_control: float
    elapsed_ms: float
    inference_eif: dict[str, float]
    inference_m_est: dict[str, float] | None
    raw: dict[str, Any]

    @property
    def mu0(self) -> float:
        return float(self.potential_outcomes[0])

    @property
    def mu1(self) -> float:
        return float(self.potential_outcomes[1])

    @property
    def ci_lower(self) -> float:
        return float(self.ci[0])

    @property
    def ci_upper(self) -> float:
        return float(self.ci[1])

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> AipwResult:
        inf_eif = payload["inference_eif"]
        inf_m = payload.get("inference_m_est")
        return cls(
            estimand=str(payload["estimand"]),
            estimate=float(payload["estimate"]),
            se_eif=float(payload["se_eif"]),
            se_m_est=None if payload.get("se_m_est") is None else float(payload["se_m_est"]),
            z_stat=float(inf_eif["z_stat"]),
            p_value=float(payload["p_value"]),
            ci=np.array([float(payload["ci_lower"]), float(payload["ci_upper"])], dtype=np.float64),
            potential_outcomes=np.array([float(payload["mu0"]), float(payload["mu1"])], dtype=np.float64),
            gamma_treated=_optional_f64_array(payload.get("gamma_treated")),
            gamma_control=_optional_f64_array(payload.get("gamma_control")),
            cross_fitted=bool(payload["cross_fitted"]),
            ess_treated=float(payload["ess_treated"]),
            ess_control=float(payload["ess_control"]),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            inference_eif={k: float(v) for k, v in inf_eif.items()},
            inference_m_est=None if inf_m is None else {k: float(v) for k, v in inf_m.items()},
            raw=payload,
        )


@dataclass(frozen=True)
class EbalResult:
    """Hainmueller (2012) Entropy Balancing result from ``ipw ebal``."""

    estimand: str
    estimate: float
    se_m_est: float
    se_fixed_weights: float
    z_stat: float
    p_value: float
    ci: np.ndarray
    potential_outcomes: np.ndarray
    ess_treated: float
    ess_control: float
    control_dual_multipliers: np.ndarray | None
    treated_dual_multipliers: np.ndarray | None
    control_dual: dict[str, Any] | None
    treated_dual: dict[str, Any] | None
    elapsed_ms: float
    inference_m_est: dict[str, float]
    inference_fixed: dict[str, float]
    raw: dict[str, Any]

    @property
    def mu0(self) -> float:
        return float(self.potential_outcomes[0])

    @property
    def mu1(self) -> float:
        return float(self.potential_outcomes[1])

    @property
    def ci_lower(self) -> float:
        return float(self.ci[0])

    @property
    def ci_upper(self) -> float:
        return float(self.ci[1])

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> EbalResult:
        inf_m = payload["inference_m_est"]
        c_dual = _convert_numeric_lists(payload.get("control_dual"))
        t_dual = _convert_numeric_lists(payload.get("treated_dual"))
        return cls(
            estimand=str(payload["estimand"]),
            estimate=float(payload["estimate"]),
            se_m_est=float(payload["se_m_est"]),
            se_fixed_weights=float(payload["se_fixed_weights"]),
            z_stat=float(inf_m["z_stat"]),
            p_value=float(payload["p_value"]),
            ci=np.array([float(payload["ci_lower"]), float(payload["ci_upper"])], dtype=np.float64),
            potential_outcomes=np.array([float(payload["mu0"]), float(payload["mu1"])], dtype=np.float64),
            ess_treated=float(payload["ess_treated"]),
            ess_control=float(payload["ess_control"]),
            control_dual_multipliers=None if c_dual is None else c_dual["dual_multipliers"],
            treated_dual_multipliers=None if t_dual is None else t_dual["dual_multipliers"],
            control_dual=c_dual,
            treated_dual=t_dual,
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            inference_m_est={k: float(v) for k, v in inf_m.items()},
            inference_fixed={k: float(v) for k, v in payload["inference_fixed"].items()},
            raw=payload,
        )


@dataclass(frozen=True)
class MatchingResult:
    """Abadie & Imbens (2006/2011/2016) k-NN matching result from ``ipw match``."""

    estimand: str
    estimate: float
    estimate_uncorrected: float
    bias_correction: float
    se_ai_population: float
    se_ai_sample: float
    se_ai_2016_ps: float | None
    z_stat: float
    p_value: float
    ci: np.ndarray
    n_matched_treated: int
    n_matched_control: int
    dropped_units: int
    mean_match_distance: float
    max_match_distance: float
    elapsed_ms: float
    inference_population: dict[str, float]
    inference_sample: dict[str, float]
    raw: dict[str, Any]

    @property
    def ci_lower(self) -> float:
        return float(self.ci[0])

    @property
    def ci_upper(self) -> float:
        return float(self.ci[1])

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> MatchingResult:
        inf_pop = payload["inference_population"]
        return cls(
            estimand=str(payload["estimand"]),
            estimate=float(payload["estimate"]),
            estimate_uncorrected=float(payload["estimate_uncorrected"]),
            bias_correction=float(payload["bias_correction"]),
            se_ai_population=float(payload["se_ai_population"]),
            se_ai_sample=float(payload["se_ai_sample"]),
            se_ai_2016_ps=(
                None if payload.get("se_ai_2016_ps") is None else float(payload["se_ai_2016_ps"])
            ),
            z_stat=float(inf_pop["z_stat"]),
            p_value=float(inf_pop["p_value"]),
            ci=np.array([float(inf_pop["ci_lower"]), float(inf_pop["ci_upper"])], dtype=np.float64),
            n_matched_treated=int(payload["n_matched_treated"]),
            n_matched_control=int(payload["n_matched_control"]),
            dropped_units=int(payload["dropped_units"]),
            mean_match_distance=float(payload["mean_match_distance"]),
            max_match_distance=float(payload["max_match_distance"]),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            inference_population={k: float(v) for k, v in inf_pop.items()},
            inference_sample={k: float(v) for k, v in payload["inference_sample"].items()},
            raw=payload,
        )


@dataclass(frozen=True)
class BalanceResult:
    """Pre/post covariate balance diagnostics from ``ipw balance``."""

    method: str
    estimand: str
    max_abs_smd_pre: float
    max_abs_smd_post: float
    mean_abs_smd_pre: float
    mean_abs_smd_post: float
    share_below_0_10_pre: float
    share_below_0_10_post: float
    ess_treated: float
    ess_control: float
    covariate_names: tuple[str, ...]
    mean_treated_pre: np.ndarray
    mean_control_pre: np.ndarray
    mean_treated_post: np.ndarray
    mean_control_post: np.ndarray
    smd_pre: np.ndarray
    smd_post: np.ndarray
    abs_smd_pre: np.ndarray
    abs_smd_post: np.ndarray
    variance_ratio_pre: np.ndarray
    variance_ratio_post: np.ndarray
    ks_pre: np.ndarray
    ks_post: np.ndarray
    elapsed_ms: float
    raw: dict[str, Any]

    @property
    def diagnostics_matrix(self) -> np.ndarray:
        """Return ``(p, 6)`` matrix: ``[smd_pre, smd_post, vr_pre, vr_post, ks_pre, ks_post]``."""
        return np.column_stack(
            (
                self.smd_pre,
                self.smd_post,
                self.variance_ratio_pre,
                self.variance_ratio_post,
                self.ks_pre,
                self.ks_post,
            )
        )

    @classmethod
    def from_json(
        cls,
        payload: dict[str, Any],
        *,
        method: str | None = None,
        estimand: str | None = None,
    ) -> BalanceResult:
        rows = payload.get("covariates", [])

        def _col(key: str) -> np.ndarray:
            return np.asarray([float(r[key]) for r in rows], dtype=np.float64)

        return cls(
            method=str(payload.get("method", method or "")),
            estimand=str(payload.get("estimand", estimand or "")),
            max_abs_smd_pre=float(payload["max_abs_smd_pre"]),
            max_abs_smd_post=float(payload["max_abs_smd_post"]),
            mean_abs_smd_pre=float(payload["mean_abs_smd_pre"]),
            mean_abs_smd_post=float(payload["mean_abs_smd_post"]),
            share_below_0_10_pre=float(payload["share_below_0_10_pre"]),
            share_below_0_10_post=float(payload["share_below_0_10_post"]),
            ess_treated=float(payload["ess_treated"]),
            ess_control=float(payload["ess_control"]),
            covariate_names=tuple(str(r["name"]) for r in rows),
            mean_treated_pre=_col("mean_treated_pre"),
            mean_control_pre=_col("mean_control_pre"),
            mean_treated_post=_col("mean_treated_post"),
            mean_control_post=_col("mean_control_post"),
            smd_pre=_col("smd_pre"),
            smd_post=_col("smd_post"),
            abs_smd_pre=_col("abs_smd_pre"),
            abs_smd_post=_col("abs_smd_post"),
            variance_ratio_pre=_col("variance_ratio_pre"),
            variance_ratio_post=_col("variance_ratio_post"),
            ks_pre=_col("ks_pre"),
            ks_post=_col("ks_post"),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            raw=payload,
        )


@dataclass(frozen=True)
class SuiteResult:
    """Full observational causal suite result from ``ipw estimate``."""

    version: str
    threads: int
    n_obs: int
    n_treated: int
    n_control: int
    n_features: int
    feature_names: tuple[str, ...]
    elapsed_ms: float
    timings_ms: dict[str, float]
    propensity_mle: PropensityResult
    ipw: dict[str, IpwResult]
    aipw: dict[str, AipwResult]
    entropy_balancing: dict[str, EbalResult]
    matching: dict[str, MatchingResult]
    balance: dict[str, BalanceResult]
    raw: dict[str, Any]

    def summary_arrays(self) -> tuple[tuple[str, ...], np.ndarray]:
        """Return ``(labels, matrix)`` with shape ``(m, 5)``: ``[est, se, ci_lo, ci_hi, p]``."""
        labels: list[str] = []
        rows: list[list[float]] = []
        for key, res in self.ipw.items():
            labels.append(f"ipw.{key}")
            rows.append([res.estimate, res.se_m_est, res.ci_lower, res.ci_upper, res.p_value])
        for key, res in self.aipw.items():
            labels.append(f"aipw.{key}")
            rows.append([res.estimate, res.se_eif, res.ci_lower, res.ci_upper, res.p_value])
        for key, res in self.entropy_balancing.items():
            labels.append(f"ebal.{key}")
            rows.append([res.estimate, res.se_m_est, res.ci_lower, res.ci_upper, res.p_value])
        for key, res in self.matching.items():
            labels.append(f"match.{key}")
            rows.append(
                [res.estimate, res.se_ai_population, res.ci_lower, res.ci_upper, res.p_value]
            )
        return tuple(labels), np.asarray(rows, dtype=np.float64)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> SuiteResult:
        ps_raw = dict(payload["propensity_mle"])
        ps_raw.setdefault("n_obs", payload["n_obs"])
        ps_raw.setdefault("n_treated", payload["n_treated"])
        ps_raw.setdefault("n_control", payload["n_control"])
        return cls(
            version=str(payload["version"]),
            threads=int(payload["threads"]),
            n_obs=int(payload["n_obs"]),
            n_treated=int(payload["n_treated"]),
            n_control=int(payload["n_control"]),
            n_features=int(payload["n_features"]),
            feature_names=tuple(str(c) for c in payload["feature_names"]),
            elapsed_ms=float(payload["elapsed_ms"]),
            timings_ms={k: float(v) for k, v in payload["timings_ms"].items()},
            propensity_mle=PropensityResult.from_json(ps_raw),
            ipw={k: IpwResult.from_json(v) for k, v in payload["ipw"].items()},
            aipw={k: AipwResult.from_json(v) for k, v in payload["aipw"].items()},
            entropy_balancing={
                k: EbalResult.from_json(v) for k, v in payload["entropy_balancing"].items()
            },
            matching={k: MatchingResult.from_json(v) for k, v in payload["matching"].items()},
            balance={
                k: BalanceResult.from_json(v, method=k) for k, v in payload["balance"].items()
            },
            raw=payload,
        )


# ---------------------------------------------------------------------------
# CSV Marshaling Helpers
# ---------------------------------------------------------------------------

_RESERVED_NON_COVARIATE = frozenset(
    {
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
)

_OUTCOME_CANDIDATES = ("y", "outcome", "target", "hcost", "log_std_pay_per_stay")
_TREATMENT_CANDIDATES = ("d", "treatment", "treat", "t", "w", "a", "high_dual", "high_pov")


def _detect_col_ci(cols: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_table_columns(
    table: Any,
    outcome: str | None,
    treatment: str | None,
    covariates: Sequence[str] | None,
    weight: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray | None]:
    """Extract ``(y, d, X, cov_names, w)`` from a pandas DataFrame or column Mapping."""
    if hasattr(table, "columns") and hasattr(table, "__getitem__"):
        cols = [str(c) for c in table.columns]
    elif isinstance(table, Mapping):
        cols = [str(c) for c in table]
    else:
        raise TypeError("`data` must be a CSV path, pandas DataFrame, or column Mapping")

    y_col = outcome or _detect_col_ci(cols, _OUTCOME_CANDIDATES)
    d_col = treatment or _detect_col_ci(cols, _TREATMENT_CANDIDATES)
    if y_col is None or y_col not in cols:
        raise ValueError("Specify a valid `outcome` column name when passing tabular `data`")
    if d_col is None or d_col not in cols:
        raise ValueError("Specify a valid `treatment` column name when passing tabular `data`")

    if covariates is None:
        skip = {y_col, d_col}
        if weight is not None:
            skip.add(weight)
        cov_names = tuple(
            c for c in cols if c not in skip and c.lower() not in _RESERVED_NON_COVARIATE
        )
        if not cov_names:
            cov_names = tuple(c for c in cols if c not in skip)
    else:
        cov_names = tuple(str(c) for c in covariates)
    if not cov_names:
        raise ValueError("At least one covariate column is required")

    y = np.asarray(table[y_col], dtype=np.float64).reshape(-1)
    d = np.asarray(table[d_col], dtype=np.float64).reshape(-1)
    x_cols = [np.asarray(table[c], dtype=np.float64).reshape(-1) for c in cov_names]
    X = np.column_stack(x_cols)
    w = None if weight is None else np.asarray(table[weight], dtype=np.float64).reshape(-1)
    return y, d, X, cov_names, w


def _write_temp_csv(
    csv_path: Path,
    y: Any,
    d: Any,
    X: Any,
    *,
    feature_names: Sequence[str] | None = None,
    weight: Any = None,
) -> tuple[str, str, tuple[str, ...], str | None]:
    inferred_x_names: tuple[str, ...] | None = None
    if feature_names is None and hasattr(X, "columns"):
        inferred_x_names = tuple(str(c) for c in X.columns)

    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    d_arr = np.asarray(d, dtype=np.float64).reshape(-1)
    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, np.newaxis]
    if x_arr.ndim != 2:
        raise ValueError(f"X must be 1D or 2D, got shape {x_arr.shape}")

    n, p = x_arr.shape
    if y_arr.shape[0] != n or d_arr.shape[0] != n:
        raise ValueError(
            f"Length mismatch: len(y)={y_arr.shape[0]}, len(d)={d_arr.shape[0]}, X.shape={x_arr.shape}"
        )
    if p < 1:
        raise ValueError("X must have at least one covariate column")

    if feature_names is not None:
        cov_names = tuple(str(name) for name in feature_names)
    elif inferred_x_names is not None:
        cov_names = inferred_x_names
    else:
        cov_names = tuple(f"x{j + 1}" for j in range(p))

    if len(cov_names) != p:
        raise ValueError(f"Expected {p} feature_names, got {len(cov_names)}")
    if len(set(cov_names)) != len(cov_names):
        raise ValueError(f"Duplicate feature names are not allowed: {cov_names!r}")

    for name in cov_names:
        if any(ch in name for ch in (",", "\n", "\r", '"')):
            raise ValueError(f"Invalid character in feature name: {name!r}")

    cov_set = set(cov_names)
    y_header = "y" if "y" not in cov_set else "__ipw_y__"
    while y_header in cov_set:
        y_header = f"_{y_header}_"
    d_header = "d" if "d" not in cov_set and "d" != y_header else "__ipw_d__"
    while d_header in cov_set or d_header == y_header:
        d_header = f"_{d_header}_"

    cols = [y_arr[:, np.newaxis], d_arr[:, np.newaxis], x_arr]
    headers = [y_header, d_header, *cov_names]
    weight_col: str | None = None
    if weight is not None:
        w_arr = np.asarray(weight, dtype=np.float64).reshape(-1)
        if w_arr.shape[0] != n:
            raise ValueError(f"Length mismatch: len(weight)={w_arr.shape[0]} != {n}")
        cols.append(w_arr[:, np.newaxis])
        weight_col = "__ipw_weight__"
        while weight_col in cov_set or weight_col in (y_header, d_header):
            weight_col = f"_{weight_col}_"
        headers.append(weight_col)

    mat = np.hstack(cols)
    np.savetxt(
        csv_path,
        mat,
        delimiter=",",
        header=",".join(headers),
        comments="",
        fmt="%.17g",
    )
    return y_header, d_header, cov_names, weight_col


# ---------------------------------------------------------------------------
# Engine & Public Functional API
# ---------------------------------------------------------------------------


class IpwEngine:
    """Reusable handle bound to a compiled ``ipw`` CLI binary."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.binary = find_ipw_binary(binary)
        self.threads = threads

    def _run_subcommand(
        self,
        subcommand: str,
        *,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        data: str | os.PathLike[str] | Mapping[str, Any] | Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        drop_missing: bool = False,
        threads: int | None = None,
        extra_args: Sequence[str] = (),
        expect_text: bool = False,
    ) -> Any:
        with tempfile.TemporaryDirectory(prefix="ipw_py_") as tmpdir:
            tmp_root = Path(tmpdir)
            csv_path: Path
            y_col = outcome
            d_col = treatment
            cov_cols = tuple(covariates) if covariates is not None else None
            w_col: str | None = weight if isinstance(weight, str) else None

            if data is not None:
                if y is not None or d is not None or X is not None:
                    raise ValueError("Provide either `(y, d, X)` arrays or `data=...`, not both")
                if isinstance(data, (str, os.PathLike)):
                    csv_path = Path(data).expanduser().resolve()
                    if not csv_path.is_file():
                        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
                else:
                    y_arr, d_arr, x_arr, inferred_covs, w_arr = _extract_table_columns(
                        data, outcome, treatment, covariates, w_col
                    )
                    csv_path = tmp_root / "input.csv"
                    y_col, d_col, cov_cols, w_col = _write_temp_csv(
                        csv_path,
                        y_arr,
                        d_arr,
                        x_arr,
                        feature_names=feature_names or inferred_covs,
                        weight=w_arr if w_arr is not None else (None if isinstance(weight, str) else weight),
                    )
            else:
                if y is None or d is None or X is None:
                    raise ValueError("Provide `(y, d, X)` arrays or `data=<csv_path|DataFrame>`")
                csv_path = tmp_root / "input.csv"
                y_col, d_col, cov_cols, w_col = _write_temp_csv(
                    csv_path,
                    y,
                    d,
                    X,
                    feature_names=feature_names,
                    weight=weight,
                )

            cmd = [str(self.binary), subcommand, "--input", str(csv_path)]
            if y_col is not None:
                cmd.extend(["--outcome", y_col])
            if d_col is not None:
                cmd.extend(["--treatment", d_col])
            if cov_cols is not None:
                cmd.extend(["--covariates", ",".join(cov_cols)])
            if w_col is not None:
                cmd.extend(["--weight", w_col])
            if drop_missing:
                cmd.append("--drop-missing")

            n_threads = self.threads if threads is None else threads
            if n_threads is not None:
                cmd.extend(["--threads", str(int(n_threads))])

            cmd.extend(extra_args)

            json_path = tmp_root / "output.json"
            if not expect_text:
                cmd.extend(["--output", str(json_path), "--quiet"])

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise IpwCliError(cmd, proc.returncode, proc.stderr, proc.stdout)

            if expect_text:
                return proc.stdout

            return json.loads(json_path.read_text(encoding="utf-8"))

    def fit_propensity(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        ridge: float = 0.0,
        alpha: float = 0.05,
        no_intercept: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> PropensityResult:
        """Fit logistic propensity score MLE via ``ipw ps``."""
        extra = ["--ridge", repr(float(ridge)), "--alpha", repr(float(alpha))]
        if no_intercept:
            extra.append("--no-intercept")
        payload = self._run_subcommand(
            "ps",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return PropensityResult.from_json(payload)

    def estimate_ipw(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        estimand: str = "ate",
        norm: str = "hajek",
        trim: str = "none",
        ridge: float = 0.0,
        alpha: float = 0.05,
        no_intercept: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> IpwResult:
        """Estimate Horvitz-Thompson or Hajek IPW / ATO overlap weights via ``ipw ipw``."""
        extra = [
            "--estimand",
            estimand,
            "--norm",
            norm,
            "--trim",
            trim,
            "--ridge",
            repr(float(ridge)),
            "--alpha",
            repr(float(alpha)),
        ]
        if no_intercept:
            extra.append("--no-intercept")
        payload = self._run_subcommand(
            "ipw",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return IpwResult.from_json(payload)

    def estimate_aipw(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        estimand: str = "ate",
        outcome_model: str = "ols",
        cross_fit: int | None = None,
        normalize_weights: bool = False,
        dof_correction: bool = False,
        trim: str = "none",
        ridge: float = 0.0,
        alpha: float = 0.05,
        no_intercept: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> AipwResult:
        """Estimate Robins-Rotnitzky-Zhao (1994) Doubly Robust AIPW via ``ipw aipw``."""
        extra = [
            "--estimand",
            estimand,
            "--outcome-model",
            outcome_model,
            "--trim",
            trim,
            "--ridge",
            repr(float(ridge)),
            "--alpha",
            repr(float(alpha)),
        ]
        if cross_fit is not None:
            extra.extend(["--cross-fit", str(int(cross_fit))])
        if normalize_weights:
            extra.append("--normalize-weights")
        if dof_correction:
            extra.append("--dof-correction")
        if no_intercept:
            extra.append("--no-intercept")
        payload = self._run_subcommand(
            "aipw",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return AipwResult.from_json(payload)

    def estimate_ebal(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        estimand: str = "att",
        moments: int = 1,
        tol: float = 1e-12,
        max_iter: int = 200,
        alpha: float = 0.05,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> EbalResult:
        """Estimate Hainmueller (2012) Entropy Balancing via ``ipw ebal``."""
        extra = [
            "--estimand",
            estimand,
            "--moments",
            str(int(moments)),
            "--tol",
            repr(float(tol)),
            "--max-iter",
            str(int(max_iter)),
            "--alpha",
            repr(float(alpha)),
        ]
        payload = self._run_subcommand(
            "ebal",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return EbalResult.from_json(payload)

    def estimate_matching(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        estimand: str = "att",
        metric: str = "mahalanobis",
        matches: int = 1,
        variance_matches: int = 2,
        bias_adjust: str = "unweighted",
        caliper: float | None = None,
        ridge: float = 0.0,
        alpha: float = 0.05,
        no_intercept: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> MatchingResult:
        """Estimate Abadie-Imbens (2006/2011/2016) k-NN matching via ``ipw match``."""
        extra = [
            "--estimand",
            estimand,
            "--metric",
            metric,
            "--matches",
            str(int(matches)),
            "--variance-matches",
            str(int(variance_matches)),
            "--bias-adjust",
            bias_adjust,
            "--ridge",
            repr(float(ridge)),
            "--alpha",
            repr(float(alpha)),
        ]
        if caliper is not None:
            extra.extend(["--caliper", repr(float(caliper))])
        if no_intercept:
            extra.append("--no-intercept")
        payload = self._run_subcommand(
            "match",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return MatchingResult.from_json(payload)

    def compute_balance(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        method: str = "ipw",
        estimand: str = "ate",
        trim: str = "none",
        love_plot: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> BalanceResult | str:
        """Compute covariate balance diagnostics (or ASCII Love plot) via ``ipw balance``."""
        extra = ["--method", method, "--estimand", estimand]
        if method.lower() == "ipw":
            extra.extend(["--trim", trim])
        if love_plot:
            extra.append("--love-plot")
        out = self._run_subcommand(
            "balance",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
            expect_text=love_plot,
        )
        if love_plot:
            return str(out)
        return BalanceResult.from_json(out, method=method, estimand=estimand)

    def estimate_suite(
        self,
        y: Any = None,
        d: Any = None,
        X: Any = None,
        *,
        data: Any = None,
        outcome: str | None = None,
        treatment: str | None = None,
        covariates: Sequence[str] | None = None,
        weight: Any = None,
        feature_names: Sequence[str] | None = None,
        ridge: float = 0.0,
        alpha: float = 0.05,
        no_intercept: bool = False,
        no_matching: bool = False,
        mahalanobis: bool = False,
        drop_missing: bool = False,
        threads: int | None = None,
    ) -> SuiteResult:
        """Run the full causal suite (PS, IPW, AIPW, EBal, Matching, Balance) via ``ipw estimate``."""
        extra = ["--ridge", repr(float(ridge)), "--alpha", repr(float(alpha))]
        if no_intercept:
            extra.append("--no-intercept")
        if no_matching:
            extra.append("--no-matching")
        if mahalanobis:
            extra.append("--mahalanobis")
        payload = self._run_subcommand(
            "estimate",
            y=y,
            d=d,
            X=X,
            data=data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            weight=weight,
            feature_names=feature_names,
            drop_missing=drop_missing,
            threads=threads,
            extra_args=extra,
        )
        return SuiteResult.from_json(payload)


def fit_propensity(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> PropensityResult:
    """Fit logistic propensity score MLE using the compiled Rust ``ipw`` binary."""
    return IpwEngine(binary=binary).fit_propensity(y, d, X, **kwargs)


def estimate_ipw(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> IpwResult:
    """Estimate Horvitz-Thompson or Hajek IPW (ATE/ATT/ATC/ATO)."""
    return IpwEngine(binary=binary).estimate_ipw(y, d, X, **kwargs)


def estimate_aipw(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> AipwResult:
    """Estimate Robins-Rotnitzky-Zhao (1994) Doubly Robust AIPW."""
    return IpwEngine(binary=binary).estimate_aipw(y, d, X, **kwargs)


def estimate_ebal(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> EbalResult:
    """Estimate Hainmueller (2012) Entropy Balancing treatment effect."""
    return IpwEngine(binary=binary).estimate_ebal(y, d, X, **kwargs)


def estimate_matching(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> MatchingResult:
    """Estimate Abadie-Imbens (2006/2011/2016) bias-corrected k-NN matching."""
    return IpwEngine(binary=binary).estimate_matching(y, d, X, **kwargs)


def compute_balance(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> BalanceResult | str:
    """Compute pre/post covariate balance diagnostics or ASCII Love plot."""
    return IpwEngine(binary=binary).compute_balance(y, d, X, **kwargs)


def estimate_suite(
    y: Any = None,
    d: Any = None,
    X: Any = None,
    *,
    binary: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> SuiteResult:
    """Run the full observational causal suite via ``ipw estimate``."""
    return IpwEngine(binary=binary).estimate_suite(y, d, X, **kwargs)


def _run_example() -> None:
    rng = np.random.default_rng(42)
    n, p = 1_500, 6
    X = rng.normal(size=(n, p))
    beta = np.array([0.5, -0.4, 0.35, -0.25, 0.2, -0.15])
    ps_true = 1.0 / (1.0 + np.exp(-(-0.15 + X @ beta)))
    d = (rng.uniform(size=n) < ps_true).astype(np.int64)
    y = 2.0 + 3.0 * d + X @ np.array([0.9, -0.7, 0.5, -0.4, 0.3, -0.2]) + rng.normal(size=n)

    engine = IpwEngine()
    suite = engine.estimate_suite(
        y, d, X, feature_names=[f"age_bin_{j + 1}" for j in range(p)]
    )
    labels, mat = suite.summary_arrays()

    print(f"ipw-rs v{suite.version} Python wrapper demo (N={suite.n_obs}, p={suite.n_features})")
    print(f"Binary: {engine.binary}")
    print(f"Propensity ROC AUC = {suite.propensity_mle.roc_auc:.4f}, logL = {suite.propensity_mle.log_likelihood:.2f}")
    print(f"{'Estimator':<28} {'Estimate':>10} {'Std.Err':>10} {'95% CI':>23}")
    print("-" * 75)
    for label, row in zip(labels, mat):
        print(f"{label:<28} {row[0]:>10.4f} {row[1]:>10.4f} [{row[2]:>9.4f}, {row[3]:>9.4f}]")
    print(
        f"\nATO max |SMD| post = {suite.balance['ipw_ato_hajek'].max_abs_smd_post:.2e} | "
        f"EBal ATT max |SMD| post = {suite.balance['ebal_att'].max_abs_smd_post:.2e}"
    )


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose="-v" in sys.argv)
        if failures:
            raise SystemExit(1)
        print(f"Doctests passed: {attempted} checks, 0 failures.")
    else:
        _run_example()
