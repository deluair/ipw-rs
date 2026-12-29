# ipw-rs

**Causal health econometrics in pure base Rust — zero external dependencies, `#![forbid(unsafe_code)]`, strict IEEE-754 `f64` parity with Python (`statsmodels`/NumPy) and StataNow 19.5 SE.**

`ipw-rs` implements the full observational causal-inference workflow in a single self-contained binary (`ipw`) and zero-dependency library crate (`ipw-core`):

- **Propensity score logistic MLE** with exact analytic Hessian, Armijo backtracking line search, Huber-White (HC0) sandwich SEs, exact mid-rank ROC AUC, Crump et al. (2009) optimal overlap trimming, and quasi-complete separation guards.
- **Horvitz-Thompson & Hajek IPW** for **ATE**, **ATT**, **ATC**, and **ATO** overlap weights (Li, Morgan & Zaslavsky, 2018) with exact stacked M-estimation sandwich standard errors.
- **Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW** with exact semiparametric efficient influence function (EIF) SEs, misspecification-robust stacked M-estimation SEs, linear OLS / logistic outcome models, and optional stratified $K$-fold cross-fitting (Chernozhukov et al., 2018).
- **Hainmueller (2012) Entropy Balancing** via an exact unconstrained standardized log-sum-exp dual Newton-Raphson solver, pivoted-QR collinearity pruning, convex-hull infeasibility detection, and Zhao & Percival (2017) doubly robust M-estimation SEs.
- **Abadie & Imbens (2006, 2011, 2016) $k$-NN matching** (`Mahalanobis`, `InverseVariance`, `Euclidean`, `PropensityScore`, and `PropensityLogit` metrics) with exact tie handling, linear bias correction, and analytic PATE/SATE/PATT/SATT/PATC/SATC and estimated-PS variance estimators.
- **Pre/post balance diagnostics** following Austin (2009) and `cobalt::bal.tab`: fixed pre-adjustment Standardized Mean Differences (SMD), variance ratios, weighted two-sample Kolmogorov-Smirnov (KS) statistics, Kish effective sample sizes (ESS), and ASCII Love plots.
- **Cluster, bootstrap & randomization inference** (`ipw_core::inference`): cluster-robust influence-function SEs, wild multiplier and stratified pairs bootstrap, and Fisher permutation tests.

On the live fleet benchmark in [benchmarks/results.json](benchmarks/results.json) (`scale.csv`: $N = 100{,}000$, $p = 15$, 3 warm iterations, measured `2026-12-29T17:19:49Z`), `ipw` ran the full causal suite in **46.15 ms** median compute on `ms5` (18 threads, **3.41x** multi-core speedup), **77.77 ms** on `m4` (10 threads, **6.86x** faster compute than Python/NumPy/`statsmodels` on the same host), and **96.73 ms** on `mm4` (10 threads, **24.00x** faster compute than StataNow 19.5 SE on the same host). On `b1` ([benchmarks/parity_summary.json](benchmarks/parity_summary.json)), every field across `parity.csv` (1,704 fields), `scale.csv` (15 key estimates), and real FY 2024 CMS/CDC health cohorts (1,068 and 1,212 fields) passes the $10^{-9}$ parity gate.

---

## Why Pure Base Rust Matters for Applied Researchers

Observational health-econometrics pipelines at U.S. census-tract ($N = 70{,}000\text{--}100{,}000+$) or hospital-cohort scale spend their wall-clock budget in four operations where interpreted statistical stacks incur heavy overhead or silently diverge in floating-point details:

1. **Iterative Newton-Raphson Hessians** ($\tilde{X}^\top W \tilde{X}$ in logistic MLE and weighted-covariance Hessians in entropy-balancing duals).
2. **Stacked M-estimation influence functions**, which combine row-wise Jacobian projections, Householder QR outcome regressions, and compensated summation to avoid catastrophic cancellation at large $N$.
3. **Nearest-neighbor matching and analytic Abadie-Imbens variance**, where the naive bootstrap is inconsistent for fixed-$M$ matching (Abadie & Imbens, 2008) and pairwise/sorted distance passes dominate runtime.
4. **Distribution-wide balance diagnostics**, especially tie-exact weighted two-sample Kolmogorov-Smirnov statistics across all $p$ covariates.

`crates/ipw-core/Cargo.toml` leaves `[dependencies]` **completely empty**; `crates/ipw-cli/Cargo.toml` depends **only** on `ipw-core`. No `clap`, `serde`, `rand`, `rayon`, or external BLAS/LAPACK bindings are linked. All linear algebra (Cholesky, partial-pivoted LU, Householder and column-pivoted QR, Neumaier-Kahan compensated summation, Welford variance), special functions (Cody rational `erfc`, Acklam + Halley normal quantiles), streaming CSV/JSON I/O, and deterministic PRNG (`Xoshiro256PlusPlus`) live in safe Rust `std`:

- **Bit-reproducible parallelism:** Fixed thread-index reduction order across `std::thread::scope` workers guarantees deterministic outputs regardless of core count.
- **Zero supply-chain or runtime drift:** Builds on any machine with `rustc` (`edition = "2021"`), with no C/Fortran toolchain, no OpenBLAS thread contention, and no Conda/virtualenv dependency at deployment time.
- **Memory safety & explicit error handling:** `#![forbid(unsafe_code)]` across both crates, `#![warn(missing_docs)]` in `ipw-core`, and zero `unwrap()`/`expect()` calls in library code — singularities, quasi-complete separation, and convex-hull infeasibilities return typed `Result<T, IpwError>`.

---

## Live Measured Fleet Benchmarks

Every figure in the two tables immediately below is taken verbatim from [benchmarks/results.json](benchmarks/results.json) (`measured_at_utc: "2026-12-29T17:19:49Z"`, deterministic cohort `scale.csv`: $N = 100{,}000$, $N_1 = 42{,}026$, $N_0 = 57{,}974$, $p = 15$, 3 warm iterations).

> **Honest completeness note on `benchmarks/results.json`:** In the `2026-12-29T17:19:49Z` sweep, `engines.rust_b1`, `engines.rust_parity`, `engines.r_m5`, and `engines.rust_m5` are `null`, and the top-level `cross_arch`, `parity`, and `speedups` maps are `{}`. Per `diagnostics.r_rc = -1` (`diagnostics.r_err`), syncing the staging tree to `m5` failed during `rsync` (`open (2) in /Users/ratna: No such file or directory` on `.linalg.rs.*`), so neither R 4.6.2 nor Rust on `m5` ran in that sweep. Same-host `b1` Rust vs. Python timings and peak RSS are therefore reported separately from [benchmarks/parity_summary.json](benchmarks/parity_summary.json); no missing field in `results.json` has been invented or backfilled.

### Scale Benchmark ($N = 100{,}000$, $p = 15$, 3 warm runs — `benchmarks/results.json`)

| Engine | Host | Threads / Version | Median Compute (ms) | Median End-to-End (ms) | Cold Compute / E2E (ms) | Warm Compute Runs (ms) | Same-Host Speedup vs Rust |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| **Rust (`ipw` 0.1.0)** | `ms5` | 18 threads (1T: `157.27 ms`, **3.41x**) | **46.15** | 86.95 | `51.78` / `90.91` | `[49.42, 46.15, 46.06]` | — |
| **Rust (`ipw` 0.1.0)** | `m4` | 10 threads (1T: `196.10 ms`, **2.52x**) | **77.77** | 133.09 | `74.50` / `122.16` | `[80.09, 77.77, 77.04]` | baseline (`m4`) |
| **Rust (`ipw` 0.1.0)** | `mm4` | 10 threads (1T: `199.74 ms`, **2.06x**) | **96.73** | 144.71 | `97.69` / `148.15` | `[98.16, 96.73, 96.66]` | baseline (`mm4`) |
| **Python / NumPy / statsmodels** | `m4` | Py 3.12.13, NumPy 2.6.0, sm 0.15.0 (RSS `567.36 MB`) | **533.61** | 545.92 | `527.82` / `551.21` | `[533.61, 546.80, 511.02]` | **6.86x** compute (**4.10x** e2e) |
| **StataNow 19.5 SE** | `mm4` | StataNow 19.5 SE (`scale_load_ms: 497.00`) | **2,322.00** | 2,819.00 | — | `[2319.00, 2322.00, 2392.00]` | **24.00x** compute (**19.48x** e2e) |
| **Python / NumPy / statsmodels** | `b1` | Py 3.12.3, NumPy 2.6.0, sm 0.15.0 (RSS `415.22 MB`) | **5,041.35** | 5,155.67 | `4812.21` / `4865.46` | `[5041.35, 4720.98, 5589.19]` | `rust_b1` is `null` in `results.json` |
| **Rust / R 4.6.2** | `m5` | `null` (`r_rc = -1` rsync staging error) | — | — | — | — | skipped in `results.json` |

### Stage-by-Stage Median Timing Breakdown ($N = 100{,}000$, $p = 15$, ms — `benchmarks/results.json`)

| Stage | `rust_ms5` (18T) | `rust_m4` (10T) | `rust_mm4` (10T) | `python_m4` | `python_b1` | `py_m4 / rust_m4` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CSV Load (`load_ms`) | 39.29 | 56.05 | 47.92 | 12.30 | 97.32 | **0.22x** |
| Propensity MLE (`ps_mle_ms`) | 7.64 | 13.78 | 20.36 | 43.06 | 568.09 | **3.12x** |
| IPW Suite (`ipw_ms`) | 2.91 | 4.23 | 4.33 | 7.04 | 102.49 | **1.67x** |
| AIPW Suite (`aipw_ms`) | 7.73 | 12.01 | 14.33 | 25.82 | 418.26 | **2.15x** |
| Entropy Balancing (`ebal_ms`) | 14.96 | 23.95 | 31.76 | 53.87 | 1,211.96 | **2.25x** |
| Matching (`matching_ms`, 1D PS) | 5.91 | 9.42 | 10.56 | 76.11 | 369.28 | **8.08x** |
| Balance Diagnostics (`balance_ms`) | 7.15 | 14.38 | 15.32 | 311.41 | 2,539.52 | **21.66x** |

*Note: `stata_mm4` reports aggregate `scale_load_ms = 497.00 ms` and `scale_ms_median = 2,322.00 ms` without per-stage medians in `results.json`. At $N > 10{,}000$, `ipw bench` uses 1D propensity-score matching by default unless `--mahalanobis` is passed.*

### Single-Run Dataset Timings (`benchmarks/results.json`)

For the smaller parity and empirical datasets, `benchmarks/results.json` records compute elapsed times for `python_b1`, `python_m4`, and `stata_mm4` (`rust_parity` and `rust_b1` are `null`):

- `parity.csv` ($2{,}000 \times 15$, full suite with Mahalanobis matching): `python_m4` `191.83 ms`, `stata_mm4` `294.00 ms` (`184.00 ms` load; official built-in `teffects` suite `1,421.00 ms`), `python_b1` `1,168.89 ms`.
- `real_cms_hrrp.csv` ($9{,}573 \times 6$, full suite with Mahalanobis matching): `python_m4` `1,443.71 ms`, `stata_mm4` `4,724.00 ms`, `python_b1` `6,113.27 ms`.
- `real_cdc_places_usaleep.csv` ($1{,}380 \times 9$, full suite with Mahalanobis matching): `stata_mm4` `142.00 ms`, `python_m4` `252.92 ms`, `python_b1` `592.07 ms`.

### Same-Host `b1` Rust vs. Python Comparison & Peak RSS (`benchmarks/parity_summary.json`)

Measured separately on `b1` by `benchmarks/compare_parity.py` (Rust `target/release/ipw` vs. Python `3.12.3` / NumPy `2.6.0` / statsmodels `0.15.0`):

| Dataset | Size ($N \times p$) | Rust Compute (ms) | Python Compute (ms) | Compute Speedup | Rust Peak RSS (MB) | Python Peak RSS (MB) | Parity Fields | `max_abs_diff` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `parity.csv` (full suite + Mahalanobis) | $2{,}000 \times 15$ | 93.26 | 720.45 | **7.72x** | 14.88 | 236.31 | 1,704 / 1,704 PASS | `4.55e-13` |
| `scale.csv` (median 3 warm runs) | $100{,}000 \times 15$ | 448.74 | 5,275.65 | **11.76x** | 198.13 | 410.59 | 15 / 15 PASS | `8.88e-16` |
| `real_cms_hrrp.csv` (FY 2024 CMS SNF) | $9{,}573 \times 6$ | 149.85 | 3,915.46 | **26.13x** | 15.25 | 586.90 | 1,068 / 1,068 PASS | `6.17e-11` |
| `real_cdc_places_usaleep.csv` (CDC Tracts) | $1{,}380 \times 9$ | 16.38 | 390.56 | **23.84x** | 15.25 | 221.49 | 1,212 / 1,212 PASS | `1.49e-12` |

### Real Empirical Health-Economics Cohorts (`benchmarks/results.json`)

Exact agency provenance and schemas are documented in [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md). Raw CSVs $> 500\text{ KB}$ are gitignored (`benchmarks/data/*.csv`). Estimates below are recorded verbatim in `benchmarks/results.json` (and verified within $6.17 \times 10^{-11}$ on CMS and $1.49 \times 10^{-12}$ on CDC against Rust in `benchmarks/parity_summary.json`):

- **CMS Medicare Post-Acute Care SNF Cohort (`real_cms_hrrp.csv`, FY 2024):** $N = 9{,}573$ providers ($N_1 = 4{,}875$, $N_0 = 4{,}698$), $p = 6$ case-mix/volume/markup covariates; treatment = high dual-eligible share ($\ge$ median), outcome = log standardized Medicare payment per stay. Strong selection yields PS ROC AUC `0.8890` (McFadden $R^2 = 0.3960$) and pre-weighting $\max |\text{SMD}| = 1.1958$. Under IPW ATE (`-0.011687`, SE `0.015976`), $\max |\text{SMD}|$ remains `0.1531` and treated ESS drops to `438.0`; under IPW ATT (`+0.031063`, SE `0.008552`), control ESS drops to `365.0`. By contrast, **ATO overlap weighting** achieves $\max |\text{SMD}| = 4.41 \times 10^{-15}$ with ESS `2,573.7 / 2,601.9` (`+0.000413`, SE `0.001835`), matching **AIPW ATO** (`+0.000389`, EIF SE `0.001841`), while **AIPW ATE** estimates `+0.003405` (EIF SE `0.004491`) and **first-moment EBal ATT** estimates `-0.009803` (M-est SE `0.004330`, control ESS `239.8`, $\max |\text{SMD}| = 5.32 \times 10^{-14}$).
- **CDC PLACES + ACS + USALEEP Census-Tract Cohort (`real_cdc_places_usaleep.csv`):** $N = 1{,}380$ census tracts ($N_1 = 691$, $N_0 = 689$), $p = 9$ SDOH covariates; treatment = high poverty (`POV150` $\ge$ median), outcome = life expectancy at birth (`le_birth_yr`). Severe positivity pressure yields PS ROC AUC `0.9266` (McFadden $R^2 = 0.5050$) and pre-weighting $\max |\text{SMD}| = 1.2740$. IPW ATE retains $\max |\text{SMD}| = 0.4126$ (`-1.919670` yrs, SE `0.320461`), IPW ATT control ESS collapses to `43.7` (`-1.061885` yrs, SE `0.468243`), first-moment EBal ATT control ESS drops to `15.4` (`-0.391002` yrs, SE `0.350609`, $\max |\text{SMD}| = 7.33 \times 10^{-15}$), and **second-moment EBal ATT** cleanly reports `Entropy balancing convex hull infeasible`. **ATO** preserves balanced ESS `294.9 / 305.5` with $\max |\text{SMD}| = 6.79 \times 10^{-16}$ (`-1.265090` yrs, SE `0.242835`; **AIPW ATO** `-1.324959` yrs, EIF SE `0.251343`).

---

## Mathematical Formulation & Implemented Estimators

Complete finite-sample derivations, Jacobian blocks, tie rules, and numerical algorithms are given in [docs/MATH_SPEC.md](docs/MATH_SPEC.md) (and an applied user guide in [docs/PHD_GUIDE.md](docs/PHD_GUIDE.md)).

Let $\{(Y_i, D_i, X_i)\}_{i=1}^N$ be an observational sample with $Y_i \in \mathbb{R}$, $D_i \in \{0, 1\}$, $X_i \in \mathbb{R}^p$, augmented design $\tilde{x}_i^\top = (1, x_i^\top) \in \mathbb{R}^{k}$ ($k = p + 1$ with intercept), $\mathcal{T} = \{i : D_i = 1\}$ ($N_1 = |\mathcal{T}|$), $\mathcal{C} = \{i : D_i = 0\}$ ($N_0 = |\mathcal{C}|$), and propensity score $e(x) = \Pr(D = 1 \mid X = x)$.

### 1. Weighted Average Treatment Effect (WATE) Class

Following **Li, Morgan & Zaslavsky (2018, JASA)**, all propensity-weighting estimands share a tilting function $h(x)$:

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

where $W = \operatorname{diag}(e_i(1-e_i))$. Both $\sigma(\eta)$ and softplus $\log(1+e^\eta)$ are evaluated branch-wise to prevent overflow. Newton-Raphson solves $I(\beta)\Delta\beta = g(\beta)$ via Cholesky (with Levenberg-Marquardt damping / LU fallback) and Armijo backtracking until $\|\alpha\Delta\beta\|_\infty \le 10^{-12}$, $\|g\|_\infty \le 10^{-11}$, and relative log-likelihood change $\le 10^{-13}$. Reports model-based SEs ($\sqrt{[I(\hat{\beta})^{-1}]_{jj}}$, matching R `glm` and `statsmodels.Logit`), Huber-White HC0 SEs, McFadden $R^2$, AIC/BIC, Brier score, and exact mid-rank ROC AUC. Supports `TrimPolicy::{None, Clip, Drop, CrumpOptimal}` and detects quasi-complete separation.

### 3. Horvitz-Thompson & Hajek IPW (`ipw.rs`)

Both Hajek (self-normalized) and Horvitz-Thompson estimators are implemented for ATE, ATT, ATC, and ATO:

$$\hat{\tau}_{\text{Hajek}} = \frac{\sum_i w_{1,i} Y_i}{\sum_i w_{1,i}} - \frac{\sum_i w_{0,i} Y_i}{\sum_i w_{0,i}}$$

Primary standard errors use the exact stacked M-estimation sandwich influence function (Stefanski & Boos, 2002; Lunceford & Davidian, 2004; Li, Morgan & Zaslavsky, 2018), propagating first-stage $\hat{\beta}$ uncertainty with $J_{\beta\beta} = \frac{1}{N} I(\hat{\beta})$ and $H_{a\beta} = \frac{1}{N}\sum_i (Y_i - \hat{\mu}_a)\frac{\partial w_{a,i}}{\partial \beta^\top}$:

$$\phi_{\tau, i}^{\text{Hajek}} = \frac{w_{1,i}(Y_i - \hat{\mu}_1)}{\bar{w}_1} - \frac{w_{0,i}(Y_i - \hat{\mu}_0)}{\bar{w}_0} + \left(\frac{H_{1\beta}}{\bar{w}_1} - \frac{H_{0\beta}}{\bar{w}_0}\right) J_{\beta\beta}^{-1} (D_i - \hat{e}_i)\tilde{x}_i, \qquad \widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \phi_{\tau, i}^2$$

Conservative fixed-weight SEs are reported alongside M-estimation SEs. Under unpenalized logistic MLE with an intercept, **Theorem 3 of Li, Morgan & Zaslavsky (2018)** implies $\sum_i D_i(1-\hat{e}_i)\tilde{x}_i - \sum_i (1-D_i)\hat{e}_i\tilde{x}_i = \mathbf{0}$, so ATO achieves exact finite-sample mean balance ($\sim 10^{-16}$) on every covariate in $\tilde{X}$.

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

Supports matching with replacement using `Mahalanobis` (Cholesky pre-whitened full sample covariance $S_X$), `InverseVariance`, `Euclidean`, `PropensityScore`, and `PropensityLogit` metrics, optional calipers, and tie-inclusive match sets $\mathcal{J}_M(i)$ with multiplicities $K_M(i)$ and $K_M^{(2)}(i)$. When `bias_adjust` is enabled (`UnweightedArm` or `MatchCountWeighted`), opposite-arm imputations add the linear regression correction $(x_i - x_j)^\top \hat{\gamma}_{a,1}$ (**Abadie & Imbens, 2011, JBES**).

With within-arm conditional variance $\hat{\sigma}^2(x_i, D_i) = \frac{|\mathcal{L}_J(i)|}{|\mathcal{L}_J(i)| + 1}\big(Y_i - \bar{Y}_{\mathcal{L}_J(i)}\big)^2$, the tie-exact analytic population variances (**Abadie & Imbens, 2006, Econometrica**) are:

$$\widehat{\operatorname{Var}}_{\text{PATE}} = \frac{1}{N_{\text{eff}}^2}\sum_{i \in \mathcal{I}} \Big[(\hat{\tau}_i - \hat{\tau}_{\text{ATE}})^2 + \big(K_M(i)^2 + 2K_M(i) - K_M^{(2)}(i)\big)\hat{\sigma}^2(x_i, D_i)\Big]$$

$$\widehat{\operatorname{Var}}_{\text{PATT}} = \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{T}\cap\mathcal{I}} (\hat{\tau}_i - \hat{\tau}_{\text{ATT}})^2 + \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{C}} \big(K_M(i)^2 - K_M^{(2)}(i)\big)\hat{\sigma}^2(x_i, 0)$$

Sample variances (`SATE`/`SATT`/`SATC`) and the **Abadie & Imbens (2016, Econometrica)** estimated-propensity-score variance adjustment (`se_ai_2016_ps`) are also reported.

### 7. Balance Diagnostics (`balance.rs`)

Standardizes both pre- and post-adjustment mean differences by the **fixed unweighted** denominator $s_{\text{denom}, j}$ (`Pooled` for ATE/ATO, `Treated` for ATT, `Control` for ATC, or optional `WeightedPooled`) per Austin (2009) and `cobalt::bal.tab`:

$$\operatorname{SMD}_j^{\text{post}} = \frac{\bar{x}_{1,j}^{(w)} - \bar{x}_{0,j}^{(w)}}{s_{\text{denom}, j}}, \qquad s_{a,j}^{2,(w)} = \frac{\sum_i \tilde{w}_{a,i}(x_{ij} - \bar{x}_{a,j}^{(w)})^2}{1 - \sum_i \tilde{w}_{a,i}^2}, \qquad \operatorname{ESS}_a = \frac{(\sum_i w_{a,i})^2}{\sum_i w_{a,i}^2}$$

Computes variance ratios, tie-exact weighted two-sample KS statistics ($O(N\log N)$), share balanced below `0.10` and `0.05`, and sorted ASCII Love plots.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Builds `target/release/ipw` with `opt-level = 3`, `lto = "fat"`, and `codegen-units = 1`, requiring only the Rust standard library.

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

Run the worked Monte Carlo + empirical health-policy replication example (with LaTeX table generation):

```bash
cargo run --release --example phd_replication
```

### Python, R & Stata Wrappers (Zero Extra Crates)

Applied researchers in Python, R, and Stata can invoke the compiled `ipw` binary directly via thin zero-extra-crate wrappers (`IPW_BIN` or auto-discovered `target/release/ipw`):

- **Python ([wrappers/python/ipw_py.py](wrappers/python/ipw_py.py)):** NumPy + stdlib; accepts `(y, d, X)` arrays, pandas DataFrames, or CSV paths; returns typed dataclasses (`python3 -m doctest -v wrappers/python/ipw_py.py`).
- **R ([wrappers/r/ipw.R](wrappers/r/ipw.R)):** Uses `data.table::fwrite` / `write.csv` and `jsonlite::fromJSON` (with a built-in pure base-R JSON parser fallback), returning tidy S3 lists and `data.frame`s.
- **Stata ([wrappers/stata/ipw.ado](wrappers/stata/ipw.ado)):** Exports at `%24.17g` precision, parses JSON in pure Mata, and posts `e(b)`, `e(V)`, `e(sample)`, and `r()` scalars.

---

## Numerical Parity & Verification

Target tolerance across every propensity score coefficient, standard error, IPW/AIPW/EBal/matching estimate, dual multiplier, and balance diagnostic is **$10^{-9}$**.

### Cross-Engine Parity Summary (`benchmarks/results.json` & `benchmarks/parity_summary.json`)

| Comparison | Source File | Dataset | Fields Checked | Result | `max_abs_diff` | `max_rel_diff` |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `rust_ms5` vs. `python_m4` | `results.json` | `scale.csv` | 15 | **PASS (0 fail)** | `6.66e-16` | `6.66e-16` |
| `rust_ms5` vs. `python_b1` | `results.json` | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `7.77e-16` |
| `rust_ms5` vs. `stata_mm4` | `results.json` | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `3.55e-16` |
| `rust_m4` / `rust_mm4` vs. `python_m4` / `python_b1` / `stata_mm4` | `results.json` | `scale.csv` | 15 | **PASS (0 fail)** | `1.46e-11` | `8.85e-16` |
| `python_b1` vs. `stata_mm4` | `results.json` | `parity.csv` | 1,587 | **PASS (0 fail)** | `2.27e-13` | `4.35e-14` |
| `python_b1` vs. `stata_mm4` | `results.json` | `real_cms_hrrp.csv` | 960 | **PASS (0 fail)** | `9.12e-11` | `9.12e-11` |
| `python_b1` vs. `stata_mm4` | `results.json` | `real_cdc_places_usaleep.csv` | 1,103 | **PASS (0 fail)** | `3.78e-12` | `3.78e-12` |
| Rust vs. Python (`b1` comparator) | `parity_summary.json` | `parity.csv` | 1,704 | **PASS (0 fail)** | `4.55e-13` | `2.19e-14` |
| Rust vs. Python (`b1` comparator) | `parity_summary.json` | `scale.csv` | 15 | **PASS (0 fail)** | `8.88e-16` | `7.77e-16` |
| Rust vs. Python (`b1` comparator) | `parity_summary.json` | `real_cms_hrrp.csv` | 1,068 | **PASS (0 fail)** | `6.17e-11` | `1.73e-12` |
| Rust vs. Python (`b1` comparator) | `parity_summary.json` | `real_cdc_places_usaleep.csv` | 1,212 | **PASS (0 fail)** | `1.49e-12` | `2.14e-13` |

Per-family `max_abs_diff` on `parity.csv` (Rust vs. Python in [benchmarks/parity_summary.json](benchmarks/parity_summary.json)):
- `propensity_mle`: `5.33e-15`
- `matching`: `1.42e-14`
- `entropy_balancing`: `1.14e-13`
- `ipw`: `2.27e-13`
- `aipw`: `2.27e-13`
- `balance`: `4.55e-13`

**StataNow 19.5 SE Official Built-in Verification (`stata_builtin_checks` in `benchmarks/results.json`):** `max_diff_mata_vs_stata_builtin = 2.22e-15` across official `logit`, `roctab`, `ksmirnov`, `teffects ipw` (ATE & ATT), `teffects aipw` (ATE & ATT M-est), `teffects nnmatch` (Mahalanobis & inverse-variance, uncorrected & bias-corrected), and `teffects psmatch`. *(R 4.6.2 parity was skipped in the `2026-12-29T17:19:49Z` `results.json` run due to the `m5` rsync staging failure noted above.)*

**Algebraic Exact-Balance Verification (`scale.csv`, `benchmarks/results.json`):**
- Logistic ATO post-weighting $\max_j |\text{SMD}_j|$: `1.11e-16` (`rust_ms5`), `2.95e-17` (`rust_m4`, `rust_mm4`), `1.11e-16` (`python_m4`), `2.22e-16` (`python_b1`), `2.43e-17` (`stata_mm4`).
- First-moment Entropy Balancing ATT post-weighting $\max_j |\text{SMD}_j|$: `2.22e-16` (`rust_ms5`), `1.14e-16` (`rust_m4`, `rust_mm4`), `8.88e-16` (`python_m4`), `9.99e-16` (`python_b1`), `1.39e-16` (`stata_mm4`).

### Running Local CI & Parity Checks

CI is 100% local (zero `.github/workflows/` files). Verify formatting, strict Clippy lints, and all release tests via:

```bash
bash scripts/verify.sh
```

[scripts/verify.sh](scripts/verify.sh) enforces:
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

## Honest Limitations & Engineering Notes

1. **Where pure Rust wins most vs. where C parsers remain faster:** On `m4` ($N = 100{,}000$, $p = 15$, `benchmarks/results.json`), Rust beats Python/NumPy/`statsmodels` across every compute stage — **21.66x** in `balance_ms` (`14.38` vs. `311.41 ms`), **8.08x** in 1D PS `matching_ms` (`9.42` vs. `76.11 ms`), **3.12x** in `ps_mle_ms` (`13.78` vs. `43.06 ms`), **2.25x** in `ebal_ms` (`23.95` vs. `53.87 ms`), **2.15x** in `aipw_ms` (`12.01` vs. `25.82 ms`), and **1.67x** in `ipw_ms` (`4.23` vs. `7.04 ms`). The sole stage where Python is faster is `load_ms` (`12.30` vs. `56.05 ms`, **0.22x**), because `pandas` uses a specialized multi-threaded C CSV tokenizer whereas `ipw-core` parses UTF-8 floats in pure `std`.
2. **Single-core vs. multi-core scaling:** On `scale.csv` ($N = 100{,}000$, $p = 15$, `benchmarks/results.json`), multi-threading yields **2.06x** speedup on `rust_mm4` (1T `199.74 ms` $\to$ 10T `96.73 ms`), **2.52x** on `rust_m4` (1T `196.10 ms` $\to$ 10T `77.77 ms`), and **3.41x** on `rust_ms5` (1T `157.27 ms` $\to$ 18T `46.15 ms`). Scaling is sub-linear at $p = 15$ because each Newton iteration on $k = 16$ columns is memory-bandwidth and synchronization bound, and `load_ms` (`39.29`–`56.05 ms`) is single-threaded and accounts for ~39–45% of end-to-end runtime.
3. **Estimator scope:** Treatments must be binary ($D_i \in \{0, 1\}$), designs are cross-sectional (with cluster-robust influence-function SEs available in `ipw_core::inference`), and AIPW outcome nuisances are parametric linear OLS or logistic MLE (no built-in tree/forest learners).
4. **Known numerical edge cases (explicitly guarded):**
   - Higher-order entropy balancing (`MomentOrder::Second` / `Third`) returns `IpwError::ConvexHullInfeasible` when target moments lie outside the relative interior of the source-arm convex hull (observed empirically on `real_cdc_places_usaleep.csv` `att_m2`).
   - Unregularized logistic MLE returns `IpwError::QuasiCompleteSeparation` when $|\eta_i| > 35$ and $\|\beta\|_\infty > 50$ with a rank-deficient Hessian; pass `--ridge <lambda>` if penalized propensity scores are intended.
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
├── examples/
│   └── phd_replication.rs      # Worked Monte Carlo + empirical health-policy replication & LaTeX tables
├── wrappers/
│   ├── python/ipw_py.py        # Zero-extra-crate Python wrapper (NumPy arrays + doctests)
│   ├── r/ipw.R                 # Zero-extra-crate R wrapper (data.table::fwrite + tidy lists/data.frames)
│   └── stata/ipw.ado           # Zero-extra-crate Stata .ado wrapper (shell + Mata JSON -> e()/r())
├── benchmarks/
│   ├── results.json            # Live fleet benchmark output (ms5, m4, mm4, b1; measured 2026-12-29T17:19:49Z)
│   ├── parity_summary.json     # Same-host b1 parity & peak RSS summary
│   ├── generate_data.py        # Deterministic parity/scale DGP & real CMS/CDC slice builder
│   ├── compare_parity.py       # Rust vs. Python 1e-9 field-by-field comparator
│   ├── bench_python.py         # Python / NumPy / statsmodels reference suite
│   ├── bench_r.R               # R 4.6.2 reference suite
│   └── bench_stata.do          # StataNow 19.5 SE / Mata + official teffects reference suite
├── docs/
│   ├── MATH_SPEC.md            # Complete mathematical & algorithmic specification
│   ├── PHD_GUIDE.md            # Applied PhD econometrics guide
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
