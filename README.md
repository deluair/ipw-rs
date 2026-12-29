# ipw-rs

**Causal health econometrics in pure base Rust — zero external dependencies, `#![forbid(unsafe_code)]`, strict IEEE-754 `f64` parity with Python (`statsmodels`/NumPy), R 4.6.2, and StataNow 19.5 SE.**

`ipw-rs` implements the core observational causal-inference workflow on a single self-contained binary (`ipw`) and library crate (`ipw-core`):

- **Propensity score logistic MLE** with exact analytic Hessian, Armijo backtracking, Huber-White (HC0) sandwich SEs, ROC AUC (exact mid-rank Mann-Whitney $U$), Crump et al. (2009) optimal trimming, and quasi-complete separation guards.
- **Horvitz-Thompson & Hajek IPW** for **ATE**, **ATT**, **ATC**, and **ATO** overlap weights (Li, Morgan & Zaslavsky, 2018) with exact stacked M-estimation sandwich standard errors.
- **Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW** with exact semiparametric efficient influence function (EIF) SEs, misspecification-robust M-estimation SEs, linear OLS / logistic outcome models, and optional stratified $K$-fold cross-fitting (Chernozhukov et al., 2018).
- **Hainmueller (2012) Entropy Balancing** via an exact unconstrained standardized log-sum-exp dual Newton-Raphson solver, pivoted-QR collinearity pruning, convex-hull infeasibility detection, and Zhao & Percival (2017) doubly robust M-estimation SEs.
- **Abadie & Imbens (2006, 2011, 2016) $k$-NN matching** (Mahalanobis, inverse-variance, Euclidean, propensity-score, and logit-PS metrics) with exact tie handling, linear bias correction, and analytic PATE/SATE/PATT/SATT/PATC/SATC and estimated-PS variance estimators.
- **Pre/post balance diagnostics** following Austin (2009) and `cobalt::bal.tab`: fixed pre-adjustment Standardized Mean Differences (SMD), variance ratios, weighted two-sample Kolmogorov-Smirnov (KS) statistics, Kish effective sample sizes (ESS), and ASCII Love plots.
- **Additional inference** (`ipw_core::inference`): cluster-robust influence-function SEs, wild multiplier and stratified pairs bootstrap, and Fisher permutation tests.

On the live fleet benchmark ($N = 100{,}000$, $p = 15$, 3 warm runs, measured `2026-12-29T10:16:33Z`), `ipw` ran the full causal suite in **135.95 ms** on `m5` (**4.97x** faster than R 4.6.2 on the same host), **142.56 ms** on `m4` (**3.43x** faster than Python/NumPy/`statsmodels` on the same host), and **210.84 ms** on `mm4` (**10.70x** faster than StataNow 19.5 SE on the same host). Across `parity.csv` ($N = 2{,}000$, 1,704–1,707 fields), `scale.csv` ($N = 100{,}000$, 15 key estimates), and real FY 2024 CMS/CDC cohorts, every numerical comparison passes the $10^{-9}$ parity gate — see [Live Measured Fleet Benchmarks](#live-measured-fleet-benchmarks) and [Numerical Parity & Verification](#numerical-parity--verification) for exact figures and provenance.

---

## Why Pure Base Rust Matters

Observational causal inference at census-tract or hospital-cohort scale ($N = 70{,}000\text{--}100{,}000+$, $p = 6\text{--}15$) spends its runtime in four places where interpreted stacks pay heavy overhead or silently lose numerical precision:

1. **Iterative Newton-Raphson Hessians** ($\tilde{X}^\top W \tilde{X}$ for logistic MLE and weighted-covariance Hessians for entropy balancing duals).
2. **Exact stacked M-estimation influence functions** requiring row-wise Jacobian projections, Householder QR outcome regressions, and compensated summation to avoid catastrophic cancellation at large $N$.
3. **Nearest-neighbor matching and analytic Abadie-Imbens variance**, where naive bootstraps are inconsistent (Abadie & Imbens, 2008) and row-by-row sorting hits $O(N_1 N_0 p)$ bottlenecks.
4. **Distribution-wide balance diagnostics**, especially weighted two-sample Kolmogorov-Smirnov statistics requiring tie-exact sorting across all $p$ covariates.

`crates/ipw-core/Cargo.toml` leaves `[dependencies]` **completely empty**; `crates/ipw-cli/Cargo.toml` depends **only** on `ipw-core`. No `clap`, `serde`, `rand`, `rayon`, or native BLAS/LAPACK bindings are linked. All linear algebra (Cholesky, partial-pivoted LU, Householder and column-pivoted QR, Neumaier-Kahan compensated summation, Welford variance), special functions (Cody rational `erfc`, Acklam + Halley normal quantiles), CSV/JSON I/O, and deterministic PRNG (`Xoshiro256PlusPlus`) are written in safe Rust `std`:

- **Reproducibility & auditability:** Fixed thread-index merge order across `std::thread::scope` workers guarantees deterministic floating-point reductions regardless of core count.
- **Zero supply-chain or build friction:** Compiles cleanly on any host with `rustc` (`edition = "2021"`), no C toolchain, no Fortran/OpenBLAS version drift, and no Python virtual environment at runtime.
- **Memory safety & explicit errors:** `#![forbid(unsafe_code)]` across both crates, `#![warn(missing_docs)]` in `ipw-core`, and zero `unwrap()`/`expect()` calls in library code — every numerical singularity, separation, or convex-hull infeasibility returns a typed `Result<T, IpwError>`.

---

## Implemented Estimators & Mathematical Formulation

Complete derivations, Jacobian blocks, tie rules, and numerical algorithms are documented in [docs/MATH_SPEC.md](docs/MATH_SPEC.md).

Let $\{(Y_i, D_i, X_i)\}_{i=1}^N$ be i.i.d. observations with $Y_i \in \mathbb{R}$, $D_i \in \{0, 1\}$, $X_i \in \mathbb{R}^p$, augmented design $\tilde{x}_i^\top = (1, x_i^\top) \in \mathbb{R}^{k}$ ($k = p + 1$ with intercept), $\mathcal{T} = \{i : D_i = 1\}$ ($N_1 = |\mathcal{T}|$), $\mathcal{C} = \{i : D_i = 0\}$ ($N_0 = |\mathcal{C}|$), and propensity score $e(x) = \Pr(D = 1 \mid X = x)$.

### 1. Weighted Average Treatment Effect (WATE) Framework

Following Li, Morgan & Zaslavsky (2018), all weighting estimands share a tilting function $h(x)$:

$$\tau_h = \frac{\mathbb{E}\big[h(X)\big(Y(1) - Y(0)\big)\big]}{\mathbb{E}[h(X)]}$$

| Estimand | `Estimand` | $h(x)$ | Treated Weight $w_1(x)$ | Control Weight $w_0(x)$ |
| :--- | :--- | :--- | :--- | :--- |
| **ATE** | `Ate` | $1$ | $1/e(x)$ | $1/(1-e(x))$ |
| **ATT** | `Att` | $e(x)$ | $1$ | $e(x)/(1-e(x))$ |
| **ATC** | `Atc` | $1-e(x)$ | $(1-e(x))/e(x)$ | $1$ |
| **ATO** | `Ato` | $e(x)(1-e(x))$ | $1-e(x)$ | $e(x)$ |

### 2. Propensity Score Logistic MLE (`propensity.rs`)

With $\eta_i(\beta) = \tilde{x}_i^\top \beta$, $e_i(\beta) = \sigma(\eta_i)$, and $P = \operatorname{diag}(0, 1, \dots, 1)$ (unpenalized intercept):

$$\ell(\beta) = \sum_{i=1}^N \Big[D_i \eta_i - \log(1 + e^{\eta_i})\Big] - \frac{\lambda}{2}\beta^\top P \beta, \qquad g(\beta) = \tilde{X}^\top(D - e) - \lambda P\beta, \qquad I(\beta) = -H(\beta) = \tilde{X}^\top W \tilde{X} + \lambda P$$

where $W = \operatorname{diag}(e_i(1-e_i))$. Both $\sigma(\eta)$ and softplus $\log(1+e^\eta)$ are evaluated branch-wise to prevent overflow. Newton-Raphson solves $I(\beta)\Delta\beta = g(\beta)$ via Cholesky (with Levenberg-Marquardt damping / LU fallback) and Armijo backtracking until $\|\alpha\Delta\beta\|_\infty \le 10^{-12}$, $\|g\|_\infty \le 10^{-11}$, and relative log-likelihood change $\le 10^{-13}$. Reports model-based SEs ($\sqrt{[I(\hat{\beta})^{-1}]_{jj}}$, exact parity with R `glm` and `statsmodels.Logit`), Huber-White HC0 SEs, McFadden $R^2$, AIC/BIC, Brier score, and exact mid-rank ROC AUC. Supports `TrimPolicy::{None, Clip, Drop, CrumpOptimal}` and detects quasi-complete separation.

### 3. Horvitz-Thompson & Hajek IPW (`ipw.rs`)

Hajek (self-normalized) and Horvitz-Thompson estimators are supported across ATE, ATT, ATC, and ATO:

$$\hat{\tau}_{\text{Hajek}} = \frac{\sum_i w_{1,i} Y_i}{\sum_i w_{1,i}} - \frac{\sum_i w_{0,i} Y_i}{\sum_i w_{0,i}}$$

Primary standard errors use the exact stacked M-estimation sandwich influence function (Stefanski & Boos, 2002; Lunceford & Davidian, 2004; Li, Morgan & Zaslavsky, 2018), propagating first-stage $\hat{\beta}$ uncertainty with $J_{\beta\beta} = \frac{1}{N} I(\hat{\beta})$ and $H_{a\beta} = \frac{1}{N}\sum_i (Y_i - \hat{\mu}_a)\frac{\partial w_{a,i}}{\partial \beta^\top}$:

$$\phi_{\tau, i}^{\text{Hajek}} = \frac{w_{1,i}(Y_i - \hat{\mu}_1)}{\bar{w}_1} - \frac{w_{0,i}(Y_i - \hat{\mu}_0)}{\bar{w}_0} + \left(\frac{H_{1\beta}}{\bar{w}_1} - \frac{H_{0\beta}}{\bar{w}_0}\right) J_{\beta\beta}^{-1} (D_i - \hat{e}_i)\tilde{x}_i, \qquad \widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \phi_{\tau, i}^2$$

Conservative fixed-weight (known-PS) SEs are reported alongside M-estimation SEs. For unpenalized logistic MLE with an intercept, **Theorem 3 of Li, Morgan & Zaslavsky (2018)** implies $\sum_i D_i(1-\hat{e}_i)\tilde{x}_i - \sum_i (1-D_i)\hat{e}_i\tilde{x}_i = \mathbf{0}$, so ATO achieves exact finite-sample mean balance ($\sim 10^{-16}$) on every covariate in $\tilde{X}$.

### 4. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW (`aipw.rs`)

Given nuisance models $\hat{e}(x_i)$ and arm-specific outcome regressions $\hat{m}_a(x_i)$ (linear OLS via Householder QR or logistic MLE for binary outcomes), the canonical ATE pseudo-outcomes and semiparametric efficient influence function (EIF) are:

$$\Gamma_{1,i} = \hat{m}_1(x_i) + \frac{D_i(Y_i - \hat{m}_1(x_i))}{\hat{e}_i}, \qquad \Gamma_{0,i} = \hat{m}_0(x_i) + \frac{(1-D_i)(Y_i - \hat{m}_0(x_i))}{1-\hat{e}_i}$$

$$\hat{\tau}_{\text{AIPW,ATE}} = \frac{1}{N}\sum_{i=1}^N (\Gamma_{1,i} - \Gamma_{0,i}), \qquad \psi_{\text{ATE}, i}^{\text{EIF}} = \Gamma_{1,i} - \Gamma_{0,i} - \hat{\tau}_{\text{AIPW,ATE}}, \qquad \widehat{\operatorname{Var}}_{\text{EIF}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \big(\psi_i^{\text{EIF}}\big)^2$$

Analogous doubly robust estimators and EIFs are implemented for **ATT**, **ATC**, and **ATO** (plus Hajek-normalized augmentation variants). Full-sample parametric runs also compute misspecification-robust stacked M-estimation SEs ($\theta = (\beta^\top, \gamma_1^\top, \gamma_0^\top, \tau)^\top$), and setting `cross_fit_folds: Some(K)` enables deterministic stratified $K$-fold cross-fitting (Chernozhukov et al., 2018).

### 5. Hainmueller (2012) Entropy Balancing (`ebal.rs`)

For source arm $\mathcal{S}$ ($n_s = |\mathcal{S}|$), base weights $q_i > 0$ ($\sum_{i \in \mathcal{S}} q_i = 1$), target moment vector $m \in \mathbb{R}^r$, and standardized centered constraints $\tilde{c}_{ij} = (c_{ij} - m_j)/s_j$, the primal KL-divergence problem reduces via Fenchel duality to an unconstrained strictly convex dual solved by Newton-Raphson with overflow-free log-sum-exp:

$$L(\tilde{Z}) = \log\!\left(\sum_{i \in \mathcal{S}} q_i \exp(-\tilde{c}_i^\top \tilde{Z})\right), \qquad w_i(\tilde{Z}) = \exp\!\big(\log q_i - \tilde{c}_i^\top \tilde{Z} - L(\tilde{Z})\big)$$

$$g(\tilde{Z}) = -\sum_{i \in \mathcal{S}} w_i \tilde{c}_i, \qquad H(\tilde{Z}) = \sum_{i \in \mathcal{S}} w_i (\tilde{c}_i - \bar{c})(\tilde{c}_i - \bar{c})^\top$$

Supports `MomentOrder::{First, Second, Third}` with automatic pivoted-QR pruning of collinear columns (e.g., $x_j^2 = x_j$ for binary covariates) and convex-hull infeasibility detection (`IpwError::ConvexHullInfeasible`). Treatment-effect variance uses the exact Zhao & Percival (2017) doubly robust M-estimation influence function alongside fixed-weight SEs.

### 6. Abadie & Imbens (2006, 2011, 2016) $k$-NN Matching (`matching.rs`)

Supports matching with replacement using `Mahalanobis` (Cholesky pre-whitened full sample covariance $S_X$), `InverseVariance`, `Euclidean`, `PropensityScore`, and `PropensityLogit` metrics, optional calipers, and tie-inclusive match sets $\mathcal{J}_M(i)$ with multiplicities $K_M(i)$ and $K_M^{(2)}(i)$. When `bias_adjust` is enabled (`UnweightedArm` or `MatchCountWeighted`), opposite-arm imputations add the linear regression correction $(x_i - x_j)^\top \hat{\gamma}_{a,1}$ (Abadie & Imbens, 2011).

With within-arm conditional variance $\hat{\sigma}^2(x_i, D_i) = \frac{|\mathcal{L}_J(i)|}{|\mathcal{L}_J(i)| + 1}\big(Y_i - \bar{Y}_{\mathcal{L}_J(i)}\big)^2$, the tie-exact analytic population variances are:

$$\widehat{\operatorname{Var}}_{\text{PATE}} = \frac{1}{N_{\text{eff}}^2}\sum_{i \in \mathcal{I}} \Big[(\hat{\tau}_i - \hat{\tau}_{\text{ATE}})^2 + \big(K_M(i)^2 + 2K_M(i) - K_M^{(2)}(i)\big)\hat{\sigma}^2(x_i, D_i)\Big]$$

$$\widehat{\operatorname{Var}}_{\text{PATT}} = \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{T}\cap\mathcal{I}} (\hat{\tau}_i - \hat{\tau}_{\text{ATT}})^2 + \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{C}} \big(K_M(i)^2 - K_M^{(2)}(i)\big)\hat{\sigma}^2(x_i, 0)$$

Sample variances (`SATE`/`SATT`/`SATC`) and the Abadie & Imbens (2016) estimated-propensity-score variance adjustment (`se_ai_2016_ps`) are also reported.

### 7. Balance Diagnostics (`balance.rs`)

Standardizes both pre- and post-adjustment mean differences by the **fixed unweighted** denominator $s_{\text{denom}, j}$ (`Pooled` for ATE/ATO, `Treated` for ATT, `Control` for ATC, or optional `WeightedPooled`) per Austin (2009) and R `cobalt::bal.tab`:

$$\operatorname{SMD}_j^{\text{post}} = \frac{\bar{x}_{1,j}^{(w)} - \bar{x}_{0,j}^{(w)}}{s_{\text{denom}, j}}, \qquad s_{a,j}^{2,(w)} = \frac{\sum_i \tilde{w}_{a,i}(x_{ij} - \bar{x}_{a,j}^{(w)})^2}{1 - \sum_i \tilde{w}_{a,i}^2}, \qquad \operatorname{ESS}_a = \frac{(\sum_i w_{a,i})^2}{\sum_i w_{a,i}^2}$$

Computes variance ratios, tie-exact weighted two-sample KS statistics ($O(N\log N)$), share balanced below `0.10` and `0.05`, and sorted ASCII Love plots.

---

## Live Measured Fleet Benchmarks

All numbers in the two tables immediately below come verbatim from [benchmarks/results.json](benchmarks/results.json) (`measured_at_utc: 2026-12-29T10:16:33Z`, deterministic cohort `scale.csv`: $N = 100{,}000$, $N_1 = 42{,}026$, $N_0 = 57{,}974$, $p = 15$, 3 warm iterations).

> **Honest provenance note:** In `benchmarks/results.json`, `engines.rust_b1` and `engines.rust_parity` are `null`, and the top-level `cross_arch`, `parity`, and `speedups` maps are `{}`. Same-host `b1` Rust vs. Python timings and peak RSS are therefore reported separately from [benchmarks/parity_summary.json](benchmarks/parity_summary.json) below; no missing entry in `results.json` has been extrapolated or backfilled.

### Scale Benchmark ($N = 100{,}000$, $p = 15$, 3 warm runs — `benchmarks/results.json`)

| Engine | Host | Threads / Version | Median Compute (ms) | Median End-to-End (ms) | Warm Compute Runs (ms) | Same-Host Speedup vs Rust |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| **Rust (`ipw` 0.1.0)** | `m5` (Apple M5) | 10 threads | **135.95** | 182.54 | `[151.19, 135.95, 135.39]` | baseline (`m5`) |
| **Rust (`ipw` 0.1.0)** | `m4` (Apple M4) | 10 threads | **142.56** | 189.59 | `[140.95, 142.56, 145.32]` | baseline (`m4`) |
| **Rust (`ipw` 0.1.0)** | `ms5` (Apple Silicon) | 18 threads | **148.40** | 190.69 | `[122.60, 148.40, 155.25]` | — |
| **Rust (`ipw` 0.1.0)** | `mm4` (Mac Mini M4) | 10 threads | **210.84** | 258.89 | `[210.84, 262.54, 151.80]` | baseline (`mm4`) |
| **Python / NumPy / statsmodels** | `m4` (Apple M4) | Py 3.12.13, NumPy 2.6.0, sm 0.15.0 (RSS 565.56 MB) | **488.70** | 499.08 | `[489.34, 488.70, 483.30]` | **3.43x** compute (2.63x e2e) |
| **R** | `m5` (Apple M5) | R 4.6.2 (2026-10-29) | **675.00** | — | `[668.00, 681.00, 675.00]` | **4.97x** compute |
| **StataNow 19.5 SE** | `mm4` (Mac Mini M4) | StataNow 19.5 SE (load 486.00 ms) | **2,257.00** | 2,743.00 | `[2258.00, 2257.00, 2246.00]` | **10.70x** compute (10.60x e2e) |
| **Python / NumPy / statsmodels** | `b1` (AMD Ryzen 7 6800H) | Py 3.12.3, NumPy 2.6.0, sm 0.15.0 (RSS 405.01 MB) | **4,170.15** | 4,243.94 | `[3706.02, 4410.37, 4170.15]` | `rust_b1` is `null` in `results.json` |

### Stage-by-Stage Median Timing Breakdown ($N = 100{,}000$, $p = 15$, ms — `benchmarks/results.json`)

| Stage | `rust_m5` (10T) | `rust_m4` (10T) | `rust_mm4` (10T) | `rust_ms5` (18T) | `python_m4` | `python_b1` | `stata_mm4` | `py_m4 / rust_m4` | `stata_mm4 / rust_mm4` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CSV Load (`load_ms`) | 44.79 | 47.03 | 50.37 | 46.42 | 10.38 | 76.16 | 486.00 | 0.22x | 9.65x |
| Propensity MLE (`ps_mle_ms`) | 15.47 | 14.75 | 15.91 | 12.25 | 41.02 | 520.92 | 215.00 | 2.78x | 13.51x |
| IPW Suite (`ipw_ms`) | 8.09 | 8.89 | 8.69 | 9.74 | 6.70 | 78.50 | 63.00 | 0.75x | 7.25x |
| AIPW Suite (`aipw_ms`) | 24.08 | 25.67 | 27.92 | 31.74 | 25.00 | 542.25 | 159.00 | 0.97x | 5.69x |
| Entropy Balancing (`ebal_ms`) | 37.36 | 39.12 | 43.84 | 38.91 | 52.16 | 975.69 | 277.00 | 1.33x | 6.32x |
| Matching (`matching_ms`, 1D PS) | 20.41 | 21.61 | 29.77 | 22.52 | 67.72 | 325.74 | 629.00 | 3.13x | 21.13x |
| Balance Diagnostics (`balance_ms`) | 30.58 | 32.74 | 55.39 | 16.83 | 293.65 | 1,807.92 | 905.00 | **8.97x** | **16.34x** |

*Note: R 4.6.2 reports total median compute (`675.00 ms`) without per-stage medians in `results.json`. At $N > 10{,}000$, `ipw bench` uses 1D propensity-score matching by default unless `--mahalanobis` is passed.*

### Same-Host `b1` Multi-Dataset Benchmark & Memory (`benchmarks/parity_summary.json`)

Measured by `benchmarks/compare_parity.py` on `b1` (AMD Ryzen 7 6800H, 8C/16T, Linux x86_64):

| Dataset | Size ($N \times p$) | Rust Compute (ms) | Python Compute (ms) | Compute Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Parity Fields | `max_abs_diff` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `parity.csv` (full suite + Mahalanobis) | $2{,}000 \times 15$ | 131.36 | 507.32 | **3.86x** | 14.88 | 236.89 | 1,704 / 1,704 PASS | `4.55e-13` |
| `scale.csv` (median 3 warm runs) | $100{,}000 \times 15$ | 299.65 | 1,651.92 | **5.51x** | 214.38 | 379.23 | 15 / 15 PASS | `8.88e-16` |
| `real_cms_hrrp.csv` (FY 2024 CMS SNF) | $9{,}573 \times 6$ | 99.87 | 3,724.00 | **37.29x** | 17.11 | 586.87 | 1,068 / 1,068 PASS | `6.16e-11` |
| `real_cdc_places_usaleep.csv` (CDC Tracts) | $1{,}380 \times 9$ | 22.71 | 399.24 | **17.58x** | 15.12 | 222.17 | 1,212 / 1,212 PASS | `5.12e-13` |

Additional single-run timings from `benchmarks/results.json`:
- `parity.csv` ($2{,}000 \times 15$): `164.64 ms` (`python_m4`), `739.92 ms` (`python_b1`), `860.00 ms` (`r_m5`), `288.00 ms` compute / `1,335.00 ms` built-in `teffects` (`stata_mm4`).
- `real_cms_hrrp.csv` ($9{,}573 \times 6$): `1,368.50 ms` (`python_m4`), `5,823.83 ms` (`python_b1`), `4,560.00 ms` (`stata_mm4`).
- `real_cdc_places_usaleep.csv` ($1{,}380 \times 9$): `241.55 ms` (`python_m4`), `438.78 ms` (`python_b1`), `135.00 ms` (`stata_mm4`).

### Real Empirical Health-Economics Cohorts

Exact agency provenance and schemas are documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md). Raw CSVs $> 500\text{ KB}$ are gitignored (`benchmarks/data/*.csv`). Results below are from `benchmarks/results.json` (verified to match Rust within $6.16 \times 10^{-11}$ on CMS and $5.12 \times 10^{-13}$ on CDC):

- **CMS Medicare Post-Acute Care SNF Cohort (`real_cms_hrrp.csv`, FY 2024):** $N = 9{,}573$ providers ($N_1 = 4{,}875$, $N_0 = 4{,}698$), $p = 6$ case-mix/volume/markup covariates; treatment = high dual-eligible share ($\ge$ median), outcome = log standardized Medicare payment per stay. Strong selection yields PS ROC AUC `0.8890` (McFadden $R^2 = 0.3960$) and pre-weighting $\max |\text{SMD}| = 1.1958$. Under IPW ATE, $\max |\text{SMD}|$ remains `0.1531` and treated ESS drops to `438.0` (`-0.011687`, SE `0.015976`); IPW ATT control ESS drops to `365.0` (`+0.031063`, SE `0.008552`). By contrast, **ATO overlap weighting** achieves $\max |\text{SMD}| = 4.41 \times 10^{-15}$ with ESS `2,573.7 / 2,601.9` (`+0.000413`, SE `0.001835`), matching **AIPW ATO** (`+0.000389`, EIF SE `0.001841`), while **AIPW ATE** estimates `+0.003405` (EIF SE `0.004491`) and **first-moment EBal ATT** estimates `-0.009803` (M-est SE `0.004330`, control ESS `239.8`, $\max |\text{SMD}| = 5.32 \times 10^{-14}$).
- **CDC PLACES + ACS + USALEEP Census-Tract Cohort (`real_cdc_places_usaleep.csv`):** $N = 1{,}380$ census tracts ($N_1 = 691$, $N_0 = 689$), $p = 9$ SDOH covariates; treatment = high poverty (`POV150` $\ge$ median), outcome = life expectancy at birth (`le_birth_yr`). Extreme positivity pressure yields PS ROC AUC `0.9266` (McFadden $R^2 = 0.5050$) and pre-weighting $\max |\text{SMD}| = 1.2740$. IPW ATE retains $\max |\text{SMD}| = 0.4126$ (`-1.919670` yrs, SE `0.320461`), IPW ATT control ESS drops to `43.7` (`-1.061885` yrs, SE `0.468243`), first-moment EBal ATT control ESS drops to `15.4` (`-0.391002` yrs, SE `0.350609`, $\max |\text{SMD}| = 7.33 \times 10^{-15}$), and **second-moment EBal ATT** cleanly reports `Entropy balancing convex hull infeasible`. **ATO** retains balanced ESS `294.9 / 305.5` with $\max |\text{SMD}| = 6.79 \times 10^{-16}$ (`-1.265090` yrs, SE `0.242835`; **AIPW ATO** `-1.324959` yrs, EIF SE `0.251343`).

---

## Numerical Parity & Verification

Target tolerance across every estimator, standard error, weight summary, dual multiplier, and balance diagnostic is **$10^{-9}$** (checked field-by-field against Python, R 4.6.2, and StataNow 19.5 SE).

### Cross-Engine Parity Summary

| Comparison | Dataset | Fields Checked | Result | `max_abs_diff` | `max_rel_diff` |
| :--- | :--- | ---: | :--- | ---: | ---: |
| Rust vs. Python (`parity_summary.json`) | `parity.csv` | 1,704 | **PASS (0 fail)** | `4.55e-13` | `2.19e-14` |
| Rust vs. Python (`parity_summary.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `8.50e-16` |
| Rust vs. Python (`parity_summary.json`) | `real_cms_hrrp.csv` | 1,068 | **PASS (0 fail)** | `6.16e-11` | `3.92e-12` |
| Rust vs. Python (`parity_summary.json`) | `real_cdc_places_usaleep.csv` | 1,212 | **PASS (0 fail)** | `5.12e-13` | `2.13e-13` |
| `rust_m5` / `m4` / `mm4` vs. `python_b1` (`results.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `1.46e-11` | `8.36e-16` |
| `rust_ms5` vs. `python_b1` (`results.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `8.54e-16` |
| `rust_m5` / `m4` / `mm4` vs. `r_m5` R 4.6.2 (`results.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `1.31e-10` | `5.63e-13` |
| `rust_m5` / `m4` / `mm4` vs. `stata_mm4` (`results.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `1.46e-11` | `3.55e-16` |
| `rust_ms5` vs. `stata_mm4` (`results.json`) | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `3.55e-16` |
| `python_b1` vs. `r_m5` R 4.6.2 (`results.json`) | `parity.csv` | 1,707 | **PASS (0 fail)** | `2.17e-11` | `3.33e-14` |
| `python_b1` vs. `stata_mm4` (`results.json`) | `parity.csv` | 1,707 | **PASS (0 fail)** | `2.27e-13` | `1.77e-15` |
| `r_m5` vs. `stata_mm4` (`results.json`) | `parity.csv` | 1,707 | **PASS (0 fail)** | `2.17e-11` | `3.26e-14` |

Per-family `max_abs_diff` on `parity.csv` (Rust vs. Python, `benchmarks/parity_summary.json`):

- `propensity_mle`: `4.00e-15`
- `matching`: `1.42e-14`
- `ipw`: `2.27e-13`
- `aipw`: `2.27e-13`
- `entropy_balancing`: `2.27e-13`
- `balance`: `4.55e-13`

**StataNow 19.5 SE Official Built-in Verification (`stata_builtin_checks` in `results.json`):** `max_diff_mata_vs_stata_builtin = 2.22e-15` across official `logit`, `roctab`, `ksmirnov`, `teffects ipw` (ATE & ATT), `teffects aipw` (ATE & ATT M-est), `teffects nnmatch` (Mahalanobis & inverse-variance, uncorrected & bias-corrected), and `teffects psmatch`.

**Algebraic Exact-Balance Verification (`scale.csv`, `results.json`):**
- Logistic ATO post-weighting $\max_j |\text{SMD}_j|$: `1.11e-16` (`rust_m5`/`m4`/`mm4`), `2.22e-16` (`rust_ms5`), `2.22e-16` (`python_b1`), `1.34e-14` (`r_m5`), `2.43e-17` (`stata_mm4`).
- First-moment Entropy Balancing ATT post-weighting $\max_j |\text{SMD}_j|$: `1.63e-16` (`rust_m5`/`m4`/`mm4`), `1.46e-16` (`rust_ms5`), `9.99e-16` (`python_b1`), `5.63e-13` (`r_m5`), `1.39e-16` (`stata_mm4`).

### Running Local CI & Cross-Language Parity

CI is 100% local (zero `.github/workflows/` files). Run all gates via:

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` enforces:
1. No `.github` or `.github/workflows` directory exists.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release`

To regenerate datasets and re-run the Python parity comparator:

```bash
python3 benchmarks/generate_data.py
python3 benchmarks/compare_parity.py
```

*(Set `REAL_DATA_DIR` before running `generate_data.py` if you have the public CMS/CDC CSVs documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).)*

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

This builds `target/release/ipw` with `opt-level = 3`, `lto = "fat"`, and `codegen-units = 1`, requiring only the Rust standard library.

### CLI Commands

```bash
# Self-contained synthetic health-econometrics demo with Love plot
./target/release/ipw demo --n 2000 --p 10

# Full causal suite on a CSV dataset (auto-detects y, d, and covariates)
./target/release/ipw estimate --input benchmarks/data/parity.csv --output est.json

# Machine-readable parity suite (PS MLE, 6 IPW, 5 AIPW, EBal, 5 Matching, 4 Balance)
./target/release/ipw parity --input benchmarks/data/parity.csv --output parity.json

# Cold + warm multi-run timing benchmark (N=100,000 scale suite)
./target/release/ipw bench --input benchmarks/data/scale.csv --runs 3 --threads 10 --output bench.json

# Individual estimators & ASCII Love plot
./target/release/ipw ps      --input benchmarks/data/parity.csv
./target/release/ipw ipw     --input benchmarks/data/parity.csv --estimand ato
./target/release/ipw aipw    --input benchmarks/data/parity.csv --estimand ate
./target/release/ipw ebal    --input benchmarks/data/parity.csv --estimand att
./target/release/ipw match   --input benchmarks/data/parity.csv --estimand att --mahalanobis
./target/release/ipw balance --input benchmarks/data/parity.csv --method ipw --estimand ato --love-plot
```

Pass `--outcome <COL> --treatment <COL> --covariates <C1,C2,...>` for non-default column names, `--drop-missing` to drop incomplete rows, and `--ridge <LAMBDA>` to apply L2 regularization to logistic propensity slopes.

### Rust Library API Example

```rust
use ipw_core::{
    compute_balance, estimate_aipw_from_propensity, estimate_entropy_balance,
    estimate_ipw_from_propensity, estimate_matching, fit_propensity_logistic,
    format_love_plot_ascii, AipwConfig, BalanceConfig, BiasAdjustWeighting, DistanceMetric,
    EntropyBalanceConfig, Estimand, IpwConfig, IpwNormalization, LogisticConfig, MatchingConfig,
    Matrix, MomentOrder, ObservationalData, Result, SmdDenominator,
};

fn run_pipeline(y: Vec<f64>, d: Vec<u8>, x_flat: Vec<f64>, p: usize) -> Result<()> {
    let n = y.len();
    let x = Matrix::from_vec(n, p, x_flat)?;
    let data = ObservationalData::new(y, d, x, None, None)?;

    // 1. Propensity score logistic MLE (analytic Hessian + Armijo line search)
    let ps = fit_propensity_logistic(&data, &LogisticConfig::default())?;

    // 2. Overlap-weighted IPW (Li, Morgan & Zaslavsky, 2018) with M-est SEs
    let ipw_ato = estimate_ipw_from_propensity(
        &data,
        &ps,
        &IpwConfig {
            estimand: Estimand::Ato,
            normalization: IpwNormalization::Hajek,
            ..IpwConfig::default()
        },
    )?;

    // 3. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW (ATE)
    let aipw_ate = estimate_aipw_from_propensity(&data, &ps, &AipwConfig::default())?;

    // 4. Hainmueller (2012) Entropy Balancing (ATT, first moments)
    let ebal_att = estimate_entropy_balance(
        &data,
        &EntropyBalanceConfig {
            estimand: Estimand::Att,
            moment_order: MomentOrder::First,
            ..EntropyBalanceConfig::default()
        },
    )?;

    // 5. Abadie & Imbens (2006/2011) bias-corrected Mahalanobis 1-NN matching (ATT)
    let matched = estimate_matching(
        &data,
        &MatchingConfig {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            ..MatchingConfig::default()
        },
    )?;

    // 6. Love-plot covariate balance diagnostics (Austin 2009 / cobalt conventions)
    let bal = compute_balance(
        &data,
        &ipw_ato.weights.w_treated,
        &ipw_ato.weights.w_control,
        &BalanceConfig {
            denominator: SmdDenominator::for_estimand(Estimand::Ato),
            ..BalanceConfig::default()
        },
    )?;

    println!("PS ROC AUC   = {:.4}", ps.roc_auc);
    println!("IPW ATO      = {:.4} (SE {:.4})", ipw_ato.inference_m_est.estimate, ipw_ato.se_m_est);
    println!("AIPW ATE     = {:.4} (EIF SE {:.4})", aipw_ate.inference_eif.estimate, aipw_ate.se_eif);
    println!("EBal ATT     = {:.4} (M-est SE {:.4})", ebal_att.inference_m_est.estimate, ebal_att.se_m_est);
    println!("Match ATT    = {:.4} (AI-2006 SE {:.4})", matched.inference_population.estimate, matched.se_ai_population);
    println!("{}", format_love_plot_ascii(&bal, 44));
    Ok(())
}
```

---

## Python, R & Stata Wrappers (Zero Extra Crates)

PhD researchers in Python, R, and Stata can call the compiled pure-Rust `ipw` binary (`crates/ipw-cli`, built via `cargo build --release`) directly without PyO3, extendr, or any extra Rust crate. Each wrapper auto-discovers the compiled binary via `IPW_BIN`, `$CARGO_TARGET_DIR/release/ipw`, `target/release/ipw`, or `PATH`, marshals inputs via temporary CSV/JSON at full 17-digit IEEE-754 precision, and cleans up temporary files automatically.

### Python (`wrappers/python/ipw_py.py`)

Requires only the Python standard library and `numpy`. Accepts `(y, d, X)` NumPy arrays, pandas DataFrames / column dicts, or CSV paths, and returns typed dataclasses with `numpy.ndarray` fields (`coefficients`, `se_mle`, `se_hc0`, `ci`, `potential_outcomes`, `gamma_treated`, `control_dual_multipliers`, `smd_pre`, `smd_post`, etc.).

```python
import numpy as np
from wrappers.python import ipw_py as ipw

# Pass NumPy arrays (y, d, X) or data="benchmarks/data/parity.csv"
aipw = ipw.estimate_aipw(y, d, X, estimand="ate")
ato  = ipw.estimate_ipw(y, d, X, estimand="ato")
ebal = ipw.estimate_ebal(y, d, X, estimand="att", moments=1)
bal  = ipw.compute_balance(y, d, X, method="ipw", estimand="ato")
print(aipw.estimate, aipw.se_eif, aipw.ci, bal.max_abs_smd_post)
```

Run the built-in example or doctests:

```bash
python3 wrappers/python/ipw_py.py
python3 -m doctest -v wrappers/python/ipw_py.py
```

### R (`wrappers/r/ipw.R`)

Uses `data.table::fwrite` (with base-R `write.csv` fallback) and `jsonlite::fromJSON` (with a built-in pure base-R RFC-8259 JSON parser fallback), returning tidy S3 lists and `data.frame`s (`$summary`, `$estimates`, `$coefficients`, `$covariates`).

```r
source("wrappers/r/ipw.R")

suite <- ipw_estimate(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"))
suite$estimates            # tidy data.frame across IPW, AIPW, EBal, Matching
aipw  <- ipw_aipw(df, outcome = "y", treatment = "d", estimand = "ate")
bal   <- ipw_balance(df, outcome = "y", treatment = "d", method = "ipw", estimand = "ato")
bal$covariates             # tidy pre/post SMD, VR, and KS data.frame
```

### Stata (`wrappers/stata/ipw.ado`)

Exports the estimation sample via `export delimited` at `%24.17g` precision, invokes `ipw` through `shell`, parses JSON in pure Mata, and posts results to both `e()` (including `e(b)`, `e(V)`, `e(sample)` for `ereturn display`, `_b[]`, `_se[]`, and `esttab`) and `r()` scalars.

```stata
adopath ++ "wrappers/stata"

ipw y d x1 x2 x3, method(aipw) estimand(ate)
display e(estimate) " (SE = " e(se) "), r(tau) = " r(tau)

ipw y d x1 x2 x3, method(ipw) estimand(ato)
ipw y d x1 x2 x3, method(ebal) estimand(att) moments(1)
ipw y d x1 x2 x3, method(match) estimand(att) metric(mahalanobis)
ipw y d x1 x2 x3, method(balance) balmethod(ipw) estimand(ato) loveplot
ipw y d x1 x2 x3, method(estimate)
```

---

## Honest Limitations & Engineering Notes

1. **Where pure Rust wins most vs. where BLAS / C parsers remain competitive:** On `m4` ($N = 100{,}000$, $p = 15$), pure Rust leads sharply in sorting- and loop-bound stages — **8.97x** in `balance_ms` (`32.74` vs. `293.65 ms`), **3.13x** in 1D PS `matching_ms` (`21.61` vs. `67.72 ms`), and **2.78x** in `ps_mle_ms` (`14.75` vs. `41.02 ms`). Against `pandas`' C CSV parser and Apple Accelerate BLAS on `m4`, pure-`std` `load_ms` (`47.03` vs. `10.38 ms`, **0.22x**), `ipw_ms` (`8.89` vs. `6.70 ms`, **0.75x**), and `aipw_ms` (`25.67` vs. `25.00 ms`, **0.97x**) are slower or roughly tied. Against StataNow 19.5 SE on `mm4`, Rust leads every stage by **5.69x** to **21.13x**. On `b1` (`benchmarks/parity_summary.json`), the largest speedup (**37.29x**, `99.87` vs. `3,724.00 ms`) occurs on `real_cms_hrrp.csv` ($N = 9{,}573$) where full multivariate Mahalanobis matching dominates.
2. **Thread scaling has diminishing returns for small $p$:** On $N = 100{,}000$, $p = 15$, `rust_m5` (10 threads) finished at `135.95 ms` median compute vs. `148.40 ms` on `rust_ms5` (18 threads). `balance_ms` scaled down (`30.58` $\to$ `16.83 ms`), while smaller reductions such as `aipw_ms` (`24.08` $\to$ `31.74 ms`) paid thread-dispatch and cache-coherence overhead.
3. **Estimator scope:** Treatments must be binary ($D_i \in \{0, 1\}$), designs are cross-sectional (with cluster-robust influence-function SEs available in `ipw_core::inference`), and AIPW outcome nuisances are parametric linear OLS or logistic MLE (no built-in tree/forest learners).
4. **Known numerical edge cases (explicitly guarded):**
   - Higher-order entropy balancing (`MomentOrder::Second` / `Third`) returns `IpwError::ConvexHullInfeasible` when target moments lie outside the relative interior of the source-arm convex hull (as observed empirically on `real_cdc_places_usaleep.csv` `att_m2`).
   - Unregularized logistic MLE returns `IpwError::QuasiCompleteSeparation` when $|\eta_i| > 35$ and $\|\beta\|_\infty > 50$ with a rank-deficient Hessian; supply `--ridge <lambda>` if penalized propensity scores are intended.
   - `ipw bench` defaults to 1D propensity-score matching when $N > 10{,}000$ to avoid quadratic multivariate runtime unless `--mahalanobis` or `--include-matching` is explicitly passed.

---

## Repository Layout

```text
ipw-rs/
├── Cargo.toml                  # Workspace config (opt-level=3, lto=fat, codegen-units=1)
├── crates/
│   ├── ipw-core/               # Zero-dependency library crate (14 std-only modules)
│   │   ├── src/                # propensity, ipw, aipw, ebal, matching, balance, inference, linalg, stats, io, rng, data, error, lib
│   │   └── tests/              # Unit & integration test suites
│   └── ipw-cli/                # Zero-dependency CLI binary `ipw` (depends only on ipw-core)
├── wrappers/
│   ├── python/ipw_py.py        # Zero-extra-crate Python wrapper (NumPy arrays + doctests)
│   ├── r/ipw.R                 # Zero-extra-crate R wrapper (data.table::fwrite + tidy lists/data.frames)
│   └── stata/ipw.ado           # Zero-extra-crate Stata .ado wrapper (shell + Mata JSON -> e()/r())
├── benchmarks/
│   ├── results.json            # Live fleet benchmark output (Rust, Python, R 4.6.2, StataNow 19.5 SE)
│   ├── parity_summary.json     # Same-host b1 parity & peak RSS summary
│   ├── generate_data.py        # Deterministic parity/scale DGP & real CMS/CDC slice builder
│   ├── compare_parity.py       # Rust vs. Python 1e-9 field-by-field comparator
│   ├── bench_python.py         # Python / NumPy / statsmodels reference suite
│   ├── bench_r.R               # R 4.6.2 reference suite
│   └── bench_stata.do          # StataNow 19.5 SE / Mata + official teffects reference suite
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical & algorithmic specification
│   └── DATA_PROVENANCE.md      # Agency provenance & schemas for CMS/CDC public cohorts
└── scripts/
    └── verify.sh               # Local CI gate (no .github/workflows, fmt, clippy -D warnings, release tests)
```

---

## Academic References

1. **Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994).** Estimation of regression coefficients when some regressors are not always observed. *Journal of the American Statistical Association*, 89(427), 846–866.
2. **Hainmueller, J. (2012).** Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in observational studies. *Political Analysis*, 20(1), 25–46.
3. **Abadie, A., & Imbens, G. W. (2006).** Large sample properties of matching estimators for average treatment effects. *Econometrica*, 74(1), 235–267.
4. **Abadie, A., & Imbens, G. W. (2008).** On the failure of the bootstrap for matching estimators. *Econometrica*, 76(6), 1537–1557.
5. **Abadie, A., & Imbens, G. W. (2011).** Bias-corrected matching estimators for average treatment effects. *Journal of Business & Economic Statistics*, 29(1), 1–11.
6. **Abadie, A., & Imbens, G. W. (2016).** Matching on the estimated propensity score. *Econometrica*, 84(2), 781–807.
7. **Li, F., Morgan, K. L., & Zaslavsky, A. M. (2018).** Balancing covariates via propensity score weighting. *Journal of the American Statistical Association*, 113(521), 390–400.
8. **Zhao, Q., & Percival, D. (2017).** Entropy balancing is doubly robust. *Journal of Causal Inference*, 5(1), 20160010.
9. **Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009).** Dealing with limited overlap in estimation of average treatment effects. *Biometrika*, 96(1), 187–199.
10. **Hirano, K., Imbens, G. W., & Ridder, G. (2003).** Efficient estimation of average treatment effects using the estimated propensity score. *Econometrica*, 71(4), 1161–1189.
11. **Lunceford, J. K., & Davidian, M. (2004).** Stratification and weighting via the propensity score in estimation of causal treatment effects: A comparative study. *Statistics in Medicine*, 23(19), 2937–2960.
12. **Stefanski, L. A., & Boos, D. D. (2002).** The calculus of M-estimation. *The American Statistician*, 56(1), 29–38.
13. **Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018).** Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
14. **Austin, P. C. (2009).** Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. *Statistics in Medicine*, 28(25), 3083–3107.
15. **Kish, L. (1965).** *Survey Sampling*. New York: John Wiley & Sons.

---

## License

MIT — see [LICENSE](LICENSE).
