# PhD Econometrics & Empirical Finance Guide — `ipw-rs`

A rigorous, zero-fluff reference for PhD students and applied researchers running observational causal inference in `ipw-rs` (pure base Rust, zero external dependencies, `#![forbid(unsafe_code)]`, IEEE-754 `f64` parity within $10^{-9}$ against Python, R 4.6.2, and StataNow 19.5 SE).

For full solver derivations, Jacobian blocks, and tie-handling algorithms, see [MATH_SPEC.md](MATH_SPEC.md). For public health cohort schemas and provenance, see [DATA_PROVENANCE.md](DATA_PROVENANCE.md).

---

## 1. Identification Assumptions & Target Estimands

Let $\{(Y_i, D_i, X_i)\}_{i=1}^N$ be an observational sample with outcome $Y_i \in \mathbb{R}$, binary treatment $D_i \in \{0, 1\}$, and pre-treatment confounders $X_i \in \mathbb{R}^p$. Define potential outcomes $(Y_i(0), Y_i(1))$, augmented design $\tilde{x}_i^\top = (1, x_i^\top) \in \mathbb{R}^k$ ($k = p + 1$ with intercept), and the propensity score $e(x) = \Pr(D_i = 1 \mid X_i = x)$ (Rosenbaum & Rubin, 1983).

### Core Identification Assumptions

1. **SUTVA (Consistency & No Interference):**
   $$Y_i = D_i Y_i(1) + (1 - D_i) Y_i(0).$$
   No spillovers across units (e.g., hospital referral networks or firm competitors) and no hidden treatment versions.
2. **Unconfoundedness (Conditional Independence / Selection on Observables):**
   $$\big(Y_i(0), Y_i(1)\big) \perp D_i \mid X_i.$$
   Testable only indirectly (pre-treatment placebo outcomes, Rosenbaum bounds, covariate balance); fundamentally an institutional/economic argument. *Always exclude post-treatment variables ("bad controls").*
3. **Positivity (Common Support / Overlap):**
   $$0 < c \le e(x) \le 1 - c < 1 \qquad \forall\, x \in \operatorname{supp}(X).$$
   Violations cause explosive IPW variance, low effective sample sizes (ESS), and extrapolation bias under parametric outcome models. Notice that the **ATO** tilting function $h(x) = e(x)(1 - e(x))$ remains bounded even as $e(x) \to 0$ or $1$.

### The WATE Tilting Class (Li, Morgan & Zaslavsky, 2018)

All weighting estimators in `ipw-rs` target a Weighted Average Treatment Effect indexed by tilting function $h(x)$:

$$\tau_h = \frac{\mathbb{E}\big[h(X)\big(Y(1) - Y(0)\big)\big]}{\mathbb{E}[h(X)]}.$$

| Estimand | `Estimand` | $h(x)$ | Treated Weight $w_1(x)$ | Control Weight $w_0(x)$ | Economic Interpretation Under Heterogeneous $\tau(X)$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ATE** | `Ate` | $1$ | $1/e(x)$ | $1/(1-e(x))$ | Policy mandate applied to the entire eligible population. |
| **ATT** | `Att` | $e(x)$ | $1$ | $e(x)/(1-e(x))$ | Retrospective evaluation of an existing program on adopters. |
| **ATC** | `Atc` | $1-e(x)$ | $(1-e(x))/e(x)$ | $1$ | Marginal expansion to currently untreated units. |
| **ATO** | `Ato` | $e(x)(1-e(x))$ | $1-e(x)$ | $e(x)$ | Equipoise / borderline units facing real treatment uncertainty. |

> **Rule of thumb:** Under treatment-effect heterogeneity $\tau(X)$, **ATE $\neq$ ATT $\neq$ ATC $\neq$ ATO**. Do not treat ATO as a "robust estimate of ATE" unless you can defend homogeneous effects or explicitly redefine the target population to the overlap region.

---

## 2. Exact Equations, Asymptotic Theory & Estimator Choice

### 2.1 Propensity Score Logistic MLE (`ipw_core::propensity`)

$$\ell(\beta) = \sum_{i=1}^N \Big[D_i \eta_i - \log(1 + e^{\eta_i})\Big] - \frac{\lambda}{2}\beta^\top P\beta, \qquad \eta_i = \tilde{x}_i^\top \beta, \qquad e_i = \sigma(\eta_i),$$

with unpenalized intercept $P = \operatorname{diag}(0, 1, \dots, 1)$, exact gradient $g(\beta) = \tilde{X}^\top(D - e) - \lambda P\beta$, and observed Fisher information $I(\beta) = \tilde{X}^\top W \tilde{X} + \lambda P$ ($W = \operatorname{diag}(e_i(1-e_i))$). Model-based covariance is $\widehat{\Sigma}_{\text{MLE}} = I(\hat{\beta})^{-1}$; Huber-White sandwich covariance is $\widehat{\Sigma}_{\text{HC0}} = I(\hat{\beta})^{-1}\big(\sum_i (D_i - \hat{e}_i)^2 \tilde{x}_i \tilde{x}_i^\top\big)I(\hat{\beta})^{-1}$.

For limited overlap, Crump, Hotz, Imbens & Mitnik (2009) optimal symmetric trimming $[\alpha^*, 1 - \alpha^*]$ solves:

$$\gamma^* = 2\,\mathbb{E}\!\left[\frac{1}{e(X)(1-e(X))} \;\Big|\; \frac{1}{e(X)(1-e(X))} \le \gamma^*\right], \qquad \alpha^* = \frac{1}{2} - \sqrt{\frac{1}{4} - \frac{1}{\gamma^*}}.$$

Compute via `crump_optimal_threshold(&ps.propensity_scores)` or pass `TrimPolicy::CrumpOptimal`.

### 2.2 Horvitz-Thompson & Hajek IPW (`ipw_core::ipw`)

The self-normalized (Hajek) estimator is shift-equivariant and bounded inside $[\min Y, \max Y]$:

$$\hat{\tau}_{\text{Hajek}} = \frac{\sum_i w_{1,i} Y_i}{\sum_i w_{1,i}} - \frac{\sum_i w_{0,i} Y_i}{\sum_i w_{0,i}}.$$

**Why naive WLS/fixed-weight SEs are wrong:** Treating $\hat{e}_i$ as fixed omits first-stage estimation uncertainty in $\hat{\beta}$. `ipw-rs` computes the exact stacked M-estimation sandwich influence function (Stefanski & Boos, 2002; Lunceford & Davidian, 2004; Li et al., 2018):

$$\phi_{\tau, i}^{\text{Hajek}} = \frac{w_{1,i}(Y_i - \hat{\mu}_1)}{\bar{w}_1} - \frac{w_{0,i}(Y_i - \hat{\mu}_0)}{\bar{w}_0} + \left(\frac{H_{1\beta}}{\bar{w}_1} - \frac{H_{0\beta}}{\bar{w}_0}\right) J_{\beta\beta}^{-1} (D_i - \hat{e}_i)\tilde{x}_i, \qquad \widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \phi_{\tau, i}^2,$$

where $J_{\beta\beta} = \frac{1}{N} I(\hat{\beta})$ and $H_{a\beta} = \frac{1}{N}\sum_i (Y_i - \hat{\mu}_a)\frac{\partial w_{a,i}}{\partial \beta^\top}$. By **Hirano, Imbens & Ridder (2003)**, estimating a correctly specified propensity score strictly *reduces* asymptotic variance relative to known weights ($\operatorname{SE}_{\text{M-est}} \le \operatorname{SE}_{\text{fixed}}$). In our Monte Carlo study below, $\operatorname{SE}_{\text{fixed}} / \operatorname{SE}_{\text{M-est}} \approx 1.41$ across every cell.

**Exact Finite-Sample ATO Balance (Li, Morgan & Zaslavsky, 2018, Theorem 3):** Because unpenalized logistic MLE with an intercept satisfies $\sum_i (D_i - \hat{e}_i)\tilde{x}_i = \mathbf{0}_k$,

$$\sum_i D_i(1 - \hat{e}_i)\tilde{x}_i - \sum_i (1 - D_i)\hat{e}_i\tilde{x}_i = \sum_i (D_i - \hat{e}_i)\tilde{x}_i = \mathbf{0}_k.$$

Thus logistic ATO balances every covariate mean in $\tilde{X}$ to IEEE-754 machine precision ($\sim 10^{-15}$).

### 2.3 Doubly Robust AIPW (`ipw_core::aipw`)

With propensity score $\hat{e}(x_i)$ and arm-specific outcome regressions $\hat{m}_a(x_i)$ (`LinearOls` via Householder QR or `LogisticMle` for binary outcomes), the canonical ATE pseudo-outcomes (Robins, Rotnitzky & Zhao, 1994) are:

$$\Gamma_{1,i} = \hat{m}_1(x_i) + \frac{D_i(Y_i - \hat{m}_1(x_i))}{\hat{e}_i}, \qquad \Gamma_{0,i} = \hat{m}_0(x_i) + \frac{(1 - D_i)(Y_i - \hat{m}_0(x_i))}{1 - \hat{e}_i},$$

$$\hat{\tau}_{\text{AIPW,ATE}} = \frac{1}{N}\sum_{i=1}^N (\Gamma_{1,i} - \Gamma_{0,i}), \qquad \psi_{\text{ATE}, i}^{\text{EIF}} = \Gamma_{1,i} - \Gamma_{0,i} - \hat{\tau}_{\text{AIPW,ATE}}.$$

**Double robustness sketch:** For $a = 1$,
$$\mathbb{E}[\Gamma_1 - Y(1)] = \mathbb{E}\!\left[\left(1 - \frac{D}{e^*(X)}\right)\big(\hat{m}_1(X) - m_1^*(X)\big) + \left(\frac{1}{\hat{e}(X)} - \frac{1}{e^*(X)}\right) D\big(Y(1) - \hat{m}_1(X)\big)\right].$$
The product bias is $O\!\big(\|\hat{e} - e^*\|\cdot \|\hat{m}_1 - m_1^*\|\big)$: it vanishes whenever *either* $\hat{e} \to e^*$ *or* $\hat{m}_1 \to m_1^*$.

**EIF vs. M-estimation SE:**
- `se_eif`: $\sqrt{\frac{1}{N^2}\sum_i (\psi_i^{\text{EIF}})^2}$ attains the Hahn (1998) semiparametric efficiency bound when *both* nuisances are correctly specified.
- `se_m_est`: stacks $\theta = (\beta^\top, \gamma_1^\top, \gamma_0^\top, \tau)^\top$ to include cross-derivative terms $G_\beta J_{\beta\beta}^{-1}\psi_{\beta,i} + G_{\gamma_1} J_{\gamma_1\gamma_1}^{-1}\psi_{\gamma_1,i} + G_{\gamma_0} J_{\gamma_0\gamma_0}^{-1}\psi_{\gamma_0,i}$. Prefer `se_m_est` under potential single misspecification or for **ATO** with heterogeneous effects (where $h(x)$ depends on $\beta$; Li & Li, 2019).
- **Cross-fitting (`cross_fit_folds: Some(K)`):** partitions $\mathcal{T}$ and $\mathcal{C}$ independently into $K$ stratified folds (Chernozhukov et al., 2018), eliminating own-observation overfitting bias in nuisance estimation.

### 2.4 Entropy Balancing (`ipw_core::ebal`)

For source arm $\mathcal{S}$ with base weights $q_i > 0$ ($\sum_{i \in \mathcal{S}} q_i = 1$) and target moments $m \in \mathbb{R}^r$, Hainmueller (2012) minimizes KL divergence:

$$\min_{w \in \mathbb{R}^{n_s}} \sum_{i \in \mathcal{S}} w_i \log\!\left(\frac{w_i}{q_i}\right) \quad \text{s.t.} \quad \sum_{i \in \mathcal{S}} w_i c_i = m, \quad \sum_{i \in \mathcal{S}} w_i = 1, \quad w_i > 0.$$

By Fenchel duality, a strictly positive solution exists **if and only if** $m \in \operatorname{relint}(\operatorname{conv}\{c_i : i \in \mathcal{S}\})$. Otherwise, `ipw-rs` explicitly returns `IpwError::ConvexHullInfeasible` instead of diverging silently. Binary covariate squares/cubes are pruned automatically via pivoted QR.

**Double robustness & variance (Zhao & Percival, 2017):** First-moment EBal is doubly robust for linear outcome models and log-linear propensity scores. `ipw-rs` reports the exact Zhao–Percival M-estimation SE (`se_m_est`), which fits weighted OLS of residuals on $\bar{c}_i = (1, c_i^\top)^\top$ to account for dual multiplier estimation.

### 2.5 Abadie & Imbens $k$-NN Matching (`ipw_core::matching`)

Supports matching with replacement under `Mahalanobis`, `InverseVariance`, `Euclidean`, `PropensityScore`, and `PropensityLogit` metrics with tie-inclusive sets $\mathcal{J}_M(i)$ and multiplicities $K_M(i), K_M^{(2)}(i)$.

- **Bias correction (Abadie & Imbens, 2011):** Simple $k$-NN matching in $p \ge 2$ continuous covariates suffers $O_p(N^{-1/p})$ conditional bias. Enabling `BiasAdjustWeighting::UnweightedArm` (or `MatchCountWeighted`) adds $(x_i - x_j)^\top \hat{\gamma}_{a,1}$ to opposite-arm imputations.
- **No naive bootstrap (Abadie & Imbens, 2008):** Because the bootstrap fails for fixed-$M$ nearest-neighbor matching, `ipw-rs` computes exact analytic variance estimators using within-arm conditional variance $\hat{\sigma}^2(x_i, D_i) = \frac{|\mathcal{L}_J(i)|}{|\mathcal{L}_J(i)|+1}(Y_i - \bar{Y}_{\mathcal{L}_J(i)})^2$:
  - `se_ai_population` (`PATE`/`PATT`/`PATC`): includes treatment-effect heterogeneity $(\hat{\tau}_i - \hat{\tau})^2$ plus $(K_M^2 + 2K_M - K_M^{(2)})\hat{\sigma}^2$ (ATE) or $(K_M^2 - K_M^{(2)})\hat{\sigma}^2$ (ATT).
  - `se_ai_sample` (`SATE`/`SATT`/`SATC`): conditions on $(X, D)$.
  - `se_ai_2016_ps`: Abadie & Imbens (2016) adjustment when matching on an estimated logistic propensity score.

### 2.6 Estimator Decision Matrix

| Scenario | Primary Choice | Secondary Check | Why |
| :--- | :--- | :--- | :--- |
| Moderate/good overlap, target **ATE** | **AIPW ATE** (`se_eif` / `se_m_est`, optional 5-fold CF) | Hajek IPW ATE (`se_m_est`) | Doubly robust & semiparametrically efficient; lowest MSE under single misspecification. |
| Severe overlap / extreme PS tails | **IPW ATO** + **AIPW ATO** | Crump-trimmed IPW ATE | Avoids $1/e$ explosions; exact mean balance ($\sim 10^{-15}$) and high ESS. |
| Policy evaluation of adopters (**ATT**) | **EBal ATT** (`MomentOrder::First`, `se_m_est`) | Bias-corrected 1-NN Mahal. Matching | Exact moment balance without iterative PS specification hunting; doubly robust for linear $Y$. |
| Low-$p$ ($p \le 6$) exact covariate pairing | **Mahal. 1-NN Matching** (bias-corrected) | EBal ATT | Transparent matched pairs; analytic Abadie–Imbens SE avoids bootstrap failure. |
| Clustered data (hospitals, HRRs, states, firms) | Influence-function cluster SE (`cluster_inference_from_influence`) | Cluster wild multiplier bootstrap | Preserves exact within-cluster correlation structure ($G \ge 20\text{--}40+$ clusters). |

---

## 3. Six-Step Empirical Workflow & Diagnostic Interpretation

1. **Pre-specify estimand, unit, and clustering structure.** Define `Estimand` (`Ate`, `Att`, `Atc`, or `Ato`), outcome scale, pre-treatment confounder set $X$, and cluster identifier (e.g., HRR, hospital, state, or firm) *before* fitting models.
2. **Audit propensity scores and overlap.**
   - *Warning on ROC AUC:* High PS discrimination (e.g., AUC $> 0.85\text{--}0.90$) is a **positivity warning**, not a badge of quality.
   - Check $\hat{e}_i$ tails, Kish effective sample size $\operatorname{ESS}_a = (\sum w_{a,i})^2 / \sum w_{a,i}^2$, and Crump $\alpha^*$.
   - *Real-world examples from [README.md](../README.md):*
     - **CMS Medicare SNF (`real_cms_hrrp.csv`, $N = 9{,}573$):** PS ROC AUC `0.8890`, pre-adjustment $\max|\text{SMD}| = 1.1958$. IPW ATE leaves $\max|\text{SMD}| = 0.1531$ with treated ESS collapsing to `438.0` (from `4,875`); ATO restores $\max|\text{SMD}| = 4.41\times 10^{-15}$ with ESS `2,573.7 / 2,601.9` (`+0.000413`, SE `0.001835`).
     - **CDC PLACES + USALEEP (`real_cdc_places_usaleep.csv`, $N = 1{,}380$):** PS ROC AUC `0.9266`, pre-adjustment $\max|\text{SMD}| = 1.2740$. IPW ATT control ESS collapses to `43.7`, first-moment EBal ATT control ESS drops to `15.4`, and second-moment EBal ATT triggers `IpwError::ConvexHullInfeasible`. ATO keeps ESS `294.9 / 305.5` at $\max|\text{SMD}| = 6.79\times 10^{-16}$.
3. **Evaluate balance diagnostics with fixed unweighted denominators (`balance.rs`).**
   - $|\operatorname{SMD}_j^{\text{post}}| < 0.10$ standard threshold (`< 0.05` strict).
   - Variance ratio $\operatorname{VR}_j^{\text{post}} \in [0.5, 2.0]$ (Rubin, 2001).
   - Weighted two-sample KS statistic $< 0.10$ to catch higher-moment / tail imbalances missed by mean SMDs.
   - Always inspect the Love plot (`format_love_plot_ascii`) sorted descending by $|\operatorname{SMD}_j^{\text{pre}}|$.
4. **Triangulate across 3–5 estimators.** Compare unadjusted diff-in-means, IPW (ATE & ATO), AIPW (full-sample & cross-fitted), EBal (ATT), and bias-corrected Matching (ATT). Large divergence between IPW ATE and AIPW ATE signals either PS misspecification or tail-weight instability.
5. **Run appropriate inference.** Use `se_m_est` for IPW/EBal, `se_eif` / `se_m_est` for AIPW, `se_ai_population` for matching, and `cluster_inference_from_influence` / `multiplier_bootstrap_influence` whenever observations share group shocks. Optionally cross-check with `bootstrap_aipw` and `permutation_test_aipw`.
6. **Report full specification table + balance table + LaTeX notes.** State the target estimand, trimming rule, Kish ESS, post-adjustment $\max|\text{SMD}|$, and SE estimator in every paper table.

---

## 4. Nine Common PhD Pitfalls & How `ipw-rs` Guards Against Them

1. **Maximizing PS ROC AUC / including instrumental variables.** Instruments predict $D$ strongly without affecting $Y$, inflating variance and positivity violations while leaving bias unchanged.
2. **Using fixed-weight WLS/HC0 SEs for IPW.** Omits first-stage $\hat{\beta}$ uncertainty and typically overstates SEs (by ~1.41x in our MC study). Always report `se_m_est`, not `se_fixed_weights`.
3. **Bootstrapping fixed-$M$ nearest-neighbor matching.** Inconsistent by Abadie & Imbens (2008). Use `matching.se_ai_population` / `se_ai_sample` / `se_ai_2016_ps` instead.
4. **Standardizing post-weighting SMDs by weighted SDs.** Inflating denominators can mask poor mean balance. `SmdDenominator::for_estimand` holds denominators fixed at unweighted pre-adjustment scales (Austin, 2009 / `cobalt`).
5. **Forcing infeasible higher-order entropy balancing.** When $m \notin \operatorname{relint}(\operatorname{conv}(C_{\mathcal{S}}))$, naive dual solvers blow up. `ipw-rs` returns `IpwError::ConvexHullInfeasible` (drop higher moments, relax target, or switch to ATO).
6. **Ignoring quasi-complete separation in logistic PS MLE.** Unregularized $\hat{\beta}$ diverges to $\pm\infty$. `ipw-rs` throws `IpwError::QuasiCompleteSeparation`; inspect collinear/deterministic predictors or supply `--ridge <lambda>`.
7. **Conflating ATO with ATE under heterogeneous effects.** In the worked policy cohort below, oracle $\text{SATE} = -0.0909$, $\text{SATT} = -0.1021$, and $\text{SATO} = -0.0903$ — distinct population parameters.
8. **Ignoring within-cluster correlation.** In our $G = 40$ HRR policy cohort, cluster-robust AIPW SE (`0.0105`) is **1.14x** larger than the i.i.d. EIF SE (`0.0091`). Use `cluster_inference_from_influence` on `.influence_function` or `.eif`.
9. **Conditioning on post-treatment variables ("bad controls").** Controlling for mediators or post-policy outcomes induces collider/selection bias that no estimator (IPW, AIPW, EBal, or Matching) can repair.

---

## 5. Worked Replication Output (`examples/phd_replication.rs`)

Reproduce every number and generate three copy-paste-ready LaTeX `booktabs` tables in **0.80 seconds** (16 threads, zero external crates):

```bash
cargo run --release --example phd_replication
```

### Excerpt 1: Monte Carlo Finite-Sample Performance ($R = 500$ / cell, $p = 4$, constant $\tau_0$)

| $N$ | $\tau_0$ | Estimator | Bias | MC SD | Mean SE | SE/SD | RMSE | Cov95 | Rej5 |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.00 | Naive Diff-in-Means | +0.5197 | 0.1969 | 0.1928 | 0.979 | 0.5557 | 0.234 | 0.766 |
| 250 | 0.00 | IPW ATE (Hajek, M-est) | +0.0060 | 0.1589 | 0.1545 | 0.972 | 0.1588 | 0.946 | 0.054 |
| 250 | 0.00 | IPW ATO (Overlap, M-est) | +0.0016 | 0.1486 | 0.1455 | 0.979 | 0.1485 | 0.948 | 0.052 |
| 250 | 0.00 | AIPW ATE (RRZ, EIF) | +0.0000 | 0.1528 | 0.1491 | 0.975 | 0.1527 | 0.940 | 0.060 |
| 250 | 0.00 | EBal ATT (M1, M-est) | +0.0017 | 0.1532 | 0.1489 | 0.972 | 0.1530 | 0.948 | 0.052 |
| 250 | 0.00 | Match ATT (Mahal 1-NN) | -0.0006 | 0.1777 | 0.1770 | 0.996 | 0.1775 | 0.956 | 0.044 |
| 500 | 0.25 | IPW ATE (Hajek, M-est) | +0.0031 | 0.1077 | 0.1086 | 1.008 | 0.1076 | 0.954 | 0.616 |
| 500 | 0.25 | IPW ATO (Overlap, M-est) | +0.0030 | 0.1021 | 0.1026 | 1.005 | 0.1021 | 0.956 | 0.698 |
| 500 | 0.25 | AIPW ATE (RRZ, EIF) | +0.0036 | 0.1052 | 0.1054 | 1.002 | 0.1051 | 0.948 | 0.652 |
| 1000 | 0.00 | Naive Diff-in-Means | +0.5199 | 0.1016 | 0.0964 | 0.948 | 0.5297 | 0.000 | 1.000 |
| 1000 | 0.00 | IPW ATO (Overlap, M-est) | +0.0048 | 0.0739 | 0.0727 | 0.984 | 0.0740 | 0.944 | 0.056 |
| 1000 | 0.00 | AIPW ATE (RRZ, EIF) | +0.0057 | 0.0767 | 0.0744 | 0.970 | 0.0769 | 0.936 | 0.064 |
| 1000 | 0.25 | IPW ATO (Overlap, M-est) | -0.0029 | 0.0747 | 0.0727 | 0.974 | 0.0747 | 0.944 | 0.926 |
| 1000 | 0.25 | Match ATT (Mahal 1-NN) | -0.0012 | 0.0948 | 0.0888 | 0.937 | 0.0947 | 0.936 | 0.786 |
| 1000 | 0.50 | All 5 causal estimators | $\le 0.0018$ | 0.0715–0.0847 | 0.0726–0.0887 | 0.998–1.047 | 0.0714–0.0847 | 0.942–0.966 | 1.000 |

*Zero skipped replications across all 4,500 draws. Average Hirano–Imbens–Ridder ratio `SE_fixed / SE_m_est` = `1.4013–1.4186` across all 9 cells.*

### Excerpt 2: Double Robustness Stress Test ($N = 1{,}000$, $\tau_0 = 0.50$, $R = 300$)

| Regime | Estimator | Bias | MC SD | Mean SE | SE/SD | RMSE | Cov95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both Correct | OLS Reg-Adj (M-est) | -0.0076 | 0.0711 | 0.0736 | 1.035 | 0.0714 | 0.967 |
| Both Correct | IPW ATE (Hajek, M-est) | -0.0065 | 0.0742 | 0.0771 | 1.038 | 0.0744 | 0.957 |
| Both Correct | AIPW ATE (EIF / M-est) | -0.0076 | 0.0722 | 0.0746 / 0.0745 | 1.033 / 1.031 | 0.0725 | 0.957 / 0.953 |
| Outcome Misspec. / PS Correct | OLS Reg-Adj (M-est) | -0.0037 | 0.1378 | 0.1375 | 0.998 | 0.1376 | 0.947 |
| Outcome Misspec. / PS Correct | IPW ATE (Hajek, M-est) | +0.0062 | 0.1441 | 0.1421 | 0.986 | 0.1439 | 0.953 |
| Outcome Misspec. / PS Correct | AIPW ATE (EIF / M-est) | +0.0079 | 0.1521 | 0.1486 / 0.1475 | 0.977 / 0.970 | 0.1521 | 0.950 / 0.947 |
| PS Misspec. / Outcome Correct | OLS Reg-Adj (M-est) | -0.0008 | 0.0757 | 0.0758 | 1.000 | 0.0756 | 0.957 |
| PS Misspec. / Outcome Correct | **IPW ATE (Hajek, M-est)** | **-0.1329** | 0.0925 | 0.0907 | 0.981 | **0.1618** | **0.713** |
| PS Misspec. / Outcome Correct | **AIPW ATE (EIF / M-est)** | **-0.0022** | 0.0782 | 0.0823 / 0.0771 | 1.053 / **0.987** | **0.0781** | **0.953 / 0.947** |

*Note: In the outcome-misspecified regime, the added quadratic/interaction shift enters both potential outcomes symmetrically with constant $\tau_0$, so OLS RA's variance nearly doubles (`0.0711` $\to$ `0.1378`) without biasing the difference; in the PS-misspecified regime, IPW fails sharply (bias `-0.1329`, coverage `0.713`) while AIPW remains unbiased (`-0.0022`, coverage `0.947–0.953`), with M-estimation SE tracking true MC SD (`0.987`) closer than EIF SE (`1.053`).*

### Excerpt 3: Worked Health-Policy Cohort ($N = 4{,}000$, $p = 8$, $G = 40$ HRRs)

- **Oracle targets:** `SATE = -0.0909`, `SATT = -0.1021`, `SATO = -0.0903`.
- **PS & overlap audit:** `ROC AUC = 0.7908`, `McFadden R2 = 0.2061`, `Brier = 0.1863`, Crump $\alpha^* = 0.1045$ (`89.4%` retained).
- **Selected results:**
  - Unadjusted Diff-in-Means: `+0.0993` (wrong sign due to sicker-patient selection, $\max|\text{SMD}| = 0.8286$).
  - IPW ATE (Hajek): `-0.0862` (i.i.d. SE `0.0101`, HRR cluster SE `0.0113`, `SE_fixed = 0.0136`, $\max|\text{SMD}| = 0.0517$).
  - IPW ATO (Overlap): `-0.0938` (i.i.d. SE `0.0086`, HRR cluster SE `0.0103`, $\max|\text{SMD}| = 1.19\times 10^{-15}$, ESS `1,506 / 1,466`).
  - AIPW ATE (RRZ 1994 / 5-Fold CF): `-0.0972` / `-0.0967` (HRR cluster SE `0.0105` for both; i.i.d. EIF SE `0.0091` / `0.0093`).
  - EBal ATT (M1): `-0.1115` (i.i.d. SE `0.0113`, HRR cluster SE `0.0118`, $\max|\text{SMD}| = 1.00\times 10^{-12}$, ESS `2,056 / 543`).
  - Mahal. 1-NN Matching ATT (bias-corrected): `-0.1170` (uncorrected `-0.0803`, bias corr `+0.0366`, PATT SE `0.0103`, $\max|\text{SMD}| = 0.1709$).
- **Inference triangulation (AIPW ATE):** i.i.d. EIF SE `0.0091`, HRR cluster IF SE `0.0105` (`1.14x`), cluster wild multiplier bootstrap ($B=1{,}000$) `0.0106` (`p = 0.0010`), stratified pairs bootstrap ($B=200$) `0.0102` (`p = 0.0050`), Fisher permutation test ($B=200$) null SD `0.0075`, `z = -13.02` (`p = 0.0050`).

---

## 6. Migrating Existing Stata, R & Python Replication Code to `ipw-rs`

Build the binary once with `cargo build --release` (produces `target/release/ipw`). All three wrappers auto-discover it via `IPW_BIN`, `$CARGO_TARGET_DIR/release/ipw`, `target/release/ipw`, or `PATH`, marshal data at full IEEE-754 precision, and require zero extra Rust crates.

### 6.1 Stata (`wrappers/stata/ipw.ado`)

`ipw.ado` posts standard `e(b)`, `e(V)`, `e(sample)`, and `r()` scalars for direct use with `ereturn display`, `_b[]`, `_se[]`, and `esttab`.

| Legacy Stata Command | `ipw-rs` Stata Wrapper (`adopath ++ "wrappers/stata"`) |
| :--- | :--- |
| `logit d x1 x2 x3` | `ipw y d x1 x2 x3, method(ps)` |
| `teffects ipw (y) (d x1 x2 x3), ate` | `ipw y d x1 x2 x3, method(ipw) estimand(ate) norm(hajek)` |
| `teffects ipw (y) (d x1 x2 x3), atet` | `ipw y d x1 x2 x3, method(ipw) estimand(att) norm(hajek)` |
| *(no built-in overlap weights)* | `ipw y d x1 x2 x3, method(ipw) estimand(ato)` |
| `teffects aipw (y x1 x2 x3) (d x1 x2 x3), ate` | `ipw y d x1 x2 x3, method(aipw) estimand(ate) outcomemodel(ols)` |
| `ebalance d x1 x2 x3, targets(1)` | `ipw y d x1 x2 x3, method(ebal) estimand(att) moments(1)` |
| `teffects nnmatch (y x1 x2 x3) (d), atet metric(mahalanobis) biasadj(x1 x2 x3)` | `ipw y d x1 x2 x3, method(match) estimand(att) metric(mahalanobis) biasadjust(unweighted)` |
| `teffects psmatch (y) (d x1 x2 x3), atet` | `ipw y d x1 x2 x3, method(match) estimand(att) metric(ps)` |
| `tebalance summarize` | `ipw y d x1 x2 x3, method(balance) balmethod(ipw) estimand(ato) loveplot` |
| Full multi-estimator table | `ipw y d x1 x2 x3, method(estimate)` |

### 6.2 R (`wrappers/r/ipw.R`)

Uses `data.table::fwrite` (base `write.csv` fallback) and `jsonlite::fromJSON` (pure base-R parser fallback), returning tidy S3 lists and `data.frame`s (`$summary`, `$estimates`, `$coefficients`, `$covariates`).

| Legacy R Call | `ipw-rs` R Wrapper (`source("wrappers/r/ipw.R")`) |
| :--- | :--- |
| `glm(d ~ x1 + x2 + x3, family = binomial(), data = df)` | `ipw_ps(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"))` |
| `WeightIt::weightit(d ~ x1 + x2 + x3, data = df, estimand = "ATE")` | `ipw_ipw(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), estimand = "ate")` |
| `PSweight::PSweight(..., weight = "overlap")` | `ipw_ipw(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), estimand = "ato")` |
| `AIPW::AIPW$new(...)$fit()` | `ipw_aipw(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), estimand = "ate", cross_fit = 5)` |
| `ebal::ebalance(Treatment = d, X = X)` | `ipw_ebal(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), estimand = "att", moments = 1L)` |
| `Matching::Match(Y = y, Tr = d, X = X, Weight = 2, BiasAdjust = TRUE)` | `ipw_match(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), estimand = "att", metric = "mahalanobis", bias_adjust = "weighted")` |
| `cobalt::bal.tab(w, un = TRUE, disp.v.ratio = TRUE, disp.ks = TRUE)` | `ipw_balance(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"), method = "ipw", estimand = "ato")` |
| Full pipeline | `ipw_estimate(df, outcome = "y", treatment = "d", covariates = c("x1", "x2", "x3"))` |

### 6.3 Python (`wrappers/python/ipw_py.py`)

Requires only stdlib + `numpy`; accepts `(y, d, X)` arrays, pandas DataFrames/dicts, or CSV paths, and returns typed dataclasses with `numpy.ndarray` fields.

| Legacy Python Call | `ipw-rs` Python Wrapper (`from wrappers.python import ipw_py as ipw`) |
| :--- | :--- |
| `statsmodels.api.Logit(d, sm.add_constant(X)).fit()` | `ipw.fit_propensity(y, d, X)` |
| Manual Horvitz-Thompson / Hajek IPW + sandwich | `ipw.estimate_ipw(y, d, X, estimand="ate", norm="hajek")` |
| Overlap weights (Li et al., 2018) | `ipw.estimate_ipw(y, d, X, estimand="ato")` |
| `doubleml` / manual AIPW + cross-fitting | `ipw.estimate_aipw(y, d, X, estimand="ate", cross_fit=5)` |
| `scipy.optimize` entropy balancing dual | `ipw.estimate_ebal(y, d, X, estimand="att", moments=1)` |
| Manual Mahalanobis / PS 1-NN matching + AI SE | `ipw.estimate_matching(y, d, X, estimand="att", metric="mahalanobis")` |
| Manual SMD / VR / weighted KS diagnostics | `ipw.compute_balance(y, d, X, method="ipw", estimand="ato")` |
| Full suite (`estimate`) | `ipw.estimate_suite(y, d, X)` |

### 6.4 Direct CLI & Native Rust Library

- **One-line CLI batch run:** `./target/release/ipw estimate --input cohort.csv --outcome y --treatment d --covariates x1,x2,x3 --output est.json`
- **Monte Carlo simulations or large custom loops:** depend on `ipw-core` directly (as in [examples/phd_replication.rs](../examples/phd_replication.rs)) to avoid CSV/process-spawn overhead — 4,500 Monte Carlo replications + 900 misspecification draws + a clustered $N = 4{,}000$ empirical study finish in under 1 second.

---

## 7. Key References

- Abadie, A., & Imbens, G. W. (2006). *Econometrica*, 74(1), 235–267.
- Abadie, A., & Imbens, G. W. (2008). *Econometrica*, 76(6), 1537–1557.
- Abadie, A., & Imbens, G. W. (2011). *JBES*, 29(1), 1–11.
- Abadie, A., & Imbens, G. W. (2016). *Econometrica*, 84(2), 781–807.
- Austin, P. C. (2009). *Statistics in Medicine*, 28(25), 3083–3107.
- Chernozhukov, V., et al. (2018). *The Econometrics Journal*, 21(1), C1–C68.
- Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009). *Biometrika*, 96(1), 187–199.
- Hainmueller, J. (2012). *Political Analysis*, 20(1), 25–46.
- Hahn, J. (1998). *Econometrica*, 66(2), 315–331.
- Hirano, K., Imbens, G. W., & Ridder, G. (2003). *Econometrica*, 71(4), 1161–1189.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Li, F., Morgan, K. L., & Zaslavsky, A. M. (2018). *JASA*, 113(521), 390–400.
- Li, F., & Li, F. (2019). *Annals of Applied Statistics*, 13(4), 2389–2415.
- Lunceford, J. K., & Davidian, M. (2004). *Statistics in Medicine*, 23(19), 2937–2960.
- Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994). *JASA*, 89(427), 846–866.
- Rosenbaum, P. R., & Rubin, D. B. (1983). *Biometrika*, 70(1), 41–55.
- Rubin, D. B. (2001). *Health Services and Outcomes Research Methodology*, 2, 169–188.
- Stefanski, L. A., & Boos, D. D. (2002). *The American Statistician*, 56(1), 29–38.
- Zhao, Q., & Percival, D. (2017). *Journal of Causal Inference*, 5(1), 20160010.
