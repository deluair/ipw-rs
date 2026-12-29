# Mathematical Specification — `ipw-rs`

**Version:** 0.1.0  
**Scope:** Exact finite-sample and asymptotic mathematical specification for every estimator, variance formula, solver, numerical routine, and balance diagnostic implemented in `ipw-core` (pure base Rust, IEEE-754 `f64`, zero external crates).  
**Parity Target:** Absolute/relative agreement within $10^{-9}$ against R (`stats::glm`, `WeightIt`, `PSweight`, `ebal`, `Matching`, `cobalt`) and Python (`statsmodels`, `scipy`) reference implementations on well-conditioned problems.

---

## 1. Causal Framework, Notation & Matrix Dimensions

Let $\{(Y_i, D_i, X_i)\}_{i=1}^N$ be an i.i.d. observational sample of $N$ units (e.g., Medicare SNF providers or U.S. census tracts):

- **Outcome vector:** $Y = (Y_1, \dots, Y_N)^\top \in \mathbb{R}^N$, all entries finite.
- **Binary treatment vector:** $D = (D_1, \dots, D_N)^\top \in \{0, 1\}^N$. Define index sets $\mathcal{T} = \{i : D_i = 1\}$ and $\mathcal{C} = \{i : D_i = 0\}$, with $N_1 = |\mathcal{T}| \ge 2$, $N_0 = |\mathcal{C}| \ge 2$, $N = N_1 + N_0$, and sample treatment prevalence $\hat{p} = \bar{d} = N_1 / N \in (0, 1)$.
- **Covariate matrix:** $X \in \mathbb{R}^{N \times p}$ ($p \ge 1$), stored row-major as a contiguous `Vec<f64>` of length $N p$, with row $i$ denoted $x_i^\top \in \mathbb{R}^{1 \times p}$.
- **Augmented design matrix (with intercept):** $\tilde{X} = [\mathbf{1}_N,\; X] \in \mathbb{R}^{N \times k}$, where $k = p + 1$ when `include_intercept = true` (default) and $k = p$ otherwise; row $i$ is $\tilde{x}_i^\top = (1, x_i^\top) \in \mathbb{R}^{1 \times k}$.
- **Optional base / sampling weights:** $q = (q_1, \dots, q_N)^\top \in \mathbb{R}_{>0}^N$ (uniform $q_i = 1$ unless specified).

Under the Rubin Causal Model, each unit possesses potential outcomes $(Y_i(0), Y_i(1))$ satisfying:
1. **SUTVA (Consistency & No Interference):** $Y_i = D_i Y_i(1) + (1 - D_i) Y_i(0)$.
2. **Unconfoundedness (Strong Ignorability):** $(Y_i(0), Y_i(1)) \perp D_i \mid X_i$.
3. **Positivity (Overlap):** $0 < e(x) < 1$ for all $x \in \operatorname{supp}(X)$, where $e(x) = \Pr(D_i = 1 \mid X_i = x)$ is the propensity score (Rosenbaum & Rubin, 1983).

### Target Causal Estimands

Every weighting estimator fits within the general weighted average treatment effect (WATE) class of Li, Morgan & Zaslavsky (2018) indexed by tilting function $h(x)$:

$$\tau_h = \frac{\mathbb{E}\big[h(X)\,\big(Y(1) - Y(0)\big)\big]}{\mathbb{E}[h(X)]}.$$

| Estimand | Code Variant | Tilting Function $h(x)$ | Target Population | Treated Weight $w_1(x)$ | Control Weight $w_0(x)$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ATE** | `Estimand::Ate` | $1$ | Combined population | $1 / e(x)$ | $1 / (1 - e(x))$ |
| **ATT** | `Estimand::Att` | $e(x)$ | Treated subpopulation ($D=1$) | $1$ | $e(x) / (1 - e(x))$ |
| **ATC** | `Estimand::Atc` | $1 - e(x)$ | Control subpopulation ($D=0$) | $(1 - e(x)) / e(x)$ | $1$ |
| **ATO** | `Estimand::Ato` | $e(x)(1 - e(x))$ | Overlap / clinical equipoise population | $1 - e(x)$ | $e(x)$ |

---

## 2. Propensity Score Logistic Regression MLE (`propensity.rs`)

### 2.1 Model & Numerically Stable Log-Likelihood

The parametric logistic propensity score model is:

$$\eta_i(\beta) = \tilde{x}_i^\top \beta, \qquad e_i(\beta) = \sigma(\eta_i) = \frac{1}{1 + \exp(-\eta_i)}, \qquad \beta \in \mathbb{R}^k.$$

To avoid floating-point overflow for $|\eta_i| \gg 1$, both $\sigma(\eta)$ and the softplus $\log(1 + e^\eta)$ are evaluated branch-wise:

$$\sigma(\eta) = \begin{cases} \dfrac{1}{1 + e^{-\eta}}, & \eta \ge 0, \\[6pt] \dfrac{e^{\eta}}{1 + e^{\eta}}, & \eta < 0, \end{cases} \qquad \log(1 + e^\eta) = \begin{cases} \eta + \operatorname{ln\_1p}(e^{-\eta}), & \eta \ge 0, \\[4pt] \operatorname{ln\_1p}(e^{\eta}), & \eta < 0. \end{cases}$$

The (optionally $L_2$-penalized) log-likelihood is:

$$\ell(\beta) = \sum_{i=1}^N \Big[ D_i \eta_i(\beta) - \log\big(1 + e^{\eta_i(\beta)}\big) \Big] - \frac{\lambda}{2} \beta^\top P \beta,$$

where $\lambda \ge 0$ (`ridge_lambda`, default `0.0` for exact unregularized MLE) and $P = \operatorname{diag}(0, 1, \dots, 1) \in \mathbb{R}^{k \times k}$ when an intercept is included (else $P = I_k$), ensuring the intercept is never penalized.

### 2.2 Exact Analytic Gradient & Hessian

Define the Bernoulli variance vector $v_i(\beta) = e_i(\beta)(1 - e_i(\beta))$ and diagonal weight matrix $W(\beta) = \operatorname{diag}(v_1, \dots, v_N) \in \mathbb{R}^{N \times N}$:

- **Score vector (gradient):**
  $$g(\beta) = \nabla_\beta \ell(\beta) = \tilde{X}^\top \big(D - e(\beta)\big) - \lambda P \beta \in \mathbb{R}^k.$$
- **Analytic Hessian:**
  $$H(\beta) = \nabla^2_\beta \ell(\beta) = -\tilde{X}^\top W(\beta) \tilde{X} - \lambda P \in \mathbb{R}^{k \times k}.$$
- **Observed Fisher Information:**
  $$I(\beta) = -H(\beta) = \tilde{X}^\top W(\beta) \tilde{X} + \lambda P \in \mathbb{R}^{k \times k}.$$

Because $v_i(\beta) > 0$ for all finite $\eta_i$, $I(\beta)$ is symmetric positive semi-definite globally, and strictly positive definite whenever $\operatorname{rank}(\tilde{X}) = k$ (or $\lambda > 0$). Thus $\ell(\beta)$ is strictly concave and has a unique global maximizer when no complete or quasi-complete separation occurs.

### 2.3 Newton-Raphson / IRLS Solver with Armijo Line Search

1. **Initialization:** If `include_intercept = true`, set $\beta^{(0)} = \big(\ln(\hat{p}/(1-\hat{p})),\, 0, \dots, 0\big)^\top$, so $\ell(\beta^{(0)}) = \ell_0$ (exact null log-likelihood); otherwise $\beta^{(0)} = \mathbf{0}_k$.
2. **Newton Direction:** At iteration $t$, form $g^{(t)} = g(\beta^{(t)})$ and $I^{(t)} = I(\beta^{(t)})$ (computing the upper triangle of $\tilde{X}^\top W \tilde{X}$ in parallel over row chunks via `std::thread::scope`). Solve:
   $$I^{(t)} \Delta\beta^{(t)} = g^{(t)}$$
   via Cholesky factorization ($L L^\top$). If $I^{(t)}$ fails Cholesky due to extreme probabilities during a transient step, apply minimal Levenberg-Marquardt damping $(I^{(t)} + \mu I_k)$ with escalating $\mu \in \{10^{-10}, 10^{-8}, 10^{-6}\} \cdot \operatorname{tr}(I^{(t)})/k$, falling back to LU with partial pivoting if needed.
3. **Armijo Backtracking Line Search:** Since $\Delta\beta^{(t)}$ is a strict ascent direction ($g^{(t)\top}\Delta\beta^{(t)} > 0$), start at $\alpha = 1.0$ and halve $\alpha \leftarrow \alpha / 2$ (up to 40 halvings) until:
   $$\ell\big(\beta^{(t)} + \alpha \Delta\beta^{(t)}\big) \ge \ell(\beta^{(t)}) + c_1 \alpha\, g^{(t)\top}\Delta\beta^{(t)}, \qquad c_1 = 10^{-4}.$$
4. **Convergence Criteria:** Stop when ALL three hold:
   $$\|\alpha \Delta\beta^{(t)}\|_\infty \le \varepsilon_{\text{step}}, \qquad \|g(\beta^{(t+1)})\|_\infty \le \varepsilon_{\text{grad}}, \qquad \frac{|\ell(\beta^{(t+1)}) - \ell(\beta^{(t)})|}{1 + |\ell(\beta^{(t)})|} \le \varepsilon_{\text{rel}},$$
   with defaults $\varepsilon_{\text{step}} = 10^{-12}$, $\varepsilon_{\text{grad}} = 10^{-11}$, $\varepsilon_{\text{rel}} = 10^{-13}$, `max_iter = 100`.
5. **Separation Detection:** If $\max_i |\eta_i| > 35.0$ and $\|\beta\|_\infty > 50.0$ while $\lambda = 0$ and the Hessian becomes rank-deficient with $\ell(\beta) > -10^{-8}$, return `IpwError::QuasiCompleteSeparation` instead of emitting unstable scores.

### 2.4 Covariance, Diagnostics & Trimming Policies

- **Model-Based Covariance (Inverse Fisher Information, exact parity with R `glm` & `statsmodels.Logit`):**
  $$\widehat{\Sigma}_{\text{MLE}}(\hat{\beta}) = I(\hat{\beta})^{-1} \in \mathbb{R}^{k \times k}.$$
  No $(N / (N - k))$ rescaling is applied in binomial GLM MLE. Standard errors are $\operatorname{SE}_j = \sqrt{[\widehat{\Sigma}_{\text{MLE}}]_{jj}}$, Wald statistics $z_j = \hat{\beta}_j / \operatorname{SE}_j$, and two-sided $p$-values $p_j = \operatorname{erfc}(|z_j| / \sqrt{2})$.
- **Huber-White Sandwich Covariance (HC0):**
  $$\widehat{\Sigma}_{\text{HC0}}(\hat{\beta}) = I(\hat{\beta})^{-1} \left( \sum_{i=1}^N (D_i - \hat{e}_i)^2 \tilde{x}_i \tilde{x}_i^\top \right) I(\hat{\beta})^{-1}.$$
- **Goodness-of-Fit & Discrimination:**
  - Null log-likelihood $\ell_0 = N_1 \ln \hat{p} + N_0 \ln(1 - \hat{p})$.
  - McFadden pseudo-$R^2 = 1 - \ell(\hat{\beta}) / \ell_0$.
  - Residual deviance $= -2\ell(\hat{\beta})$, $\text{AIC} = -2\ell(\hat{\beta}) + 2k$, $\text{BIC} = -2\ell(\hat{\beta}) + k \ln N$.
  - Brier score $= \frac{1}{N}\sum_{i=1}^N (D_i - \hat{e}_i)^2$.
  - Concordance statistic (AUC / Mann-Whitney $U$):
    $$\operatorname{AUC} = \frac{1}{N_1 N_0} \sum_{i \in \mathcal{T}} \sum_{j \in \mathcal{C}} \left[ \mathbf{1}\{\hat{e}_i > \hat{e}_j\} + \tfrac{1}{2}\mathbf{1}\{\hat{e}_i = \hat{e}_j\} \right],$$
    computed exactly in $O(N \log N)$ via sorting and mid-rank averaging of ties:
    $$\operatorname{AUC} = \frac{\sum_{i \in \mathcal{T}} \bar{r}_i - N_1(N_1 + 1)/2}{N_1 N_0},$$
    where $\bar{r}_i \in [1, N]$ are 1-based mid-ranks of $\hat{e}_i$.
- **Positivity / Trimming Policy (`TrimPolicy`):**
  - `TrimPolicy::None`: Use exact $\hat{e}_i$ (default for exact parity; error if any $\hat{e}_i \in \{0, 1\}$ causes division by zero).
  - `TrimPolicy::Clip { min, max }`: Clamp $\hat{e}_i \leftarrow \min(\max(\hat{e}_i, \text{min}), \text{max})$ with $0 < \text{min} < \text{max} < 1$.
  - `TrimPolicy::Drop { min, max }`: Drop observations with $\hat{e}_i \notin [\text{min}, \text{max}]$ and optionally refit PS on the retained overlap subsample.
  - `TrimPolicy::CrumpOptimal`: Optimal symmetric trimming $[\alpha^*, 1 - \alpha^*]$ of Crump, Hotz, Imbens & Mitnik (2009, *Biometrika*), solving the fixed-point equation:
    $$\gamma^* = 2\,\mathbb{E}\!\left[\frac{1}{e(X)(1 - e(X))} \;\Big|\; \frac{1}{e(X)(1 - e(X))} \le \gamma^*\right], \qquad \alpha^* = \frac{1}{2} - \sqrt{\frac{1}{4} - \frac{1}{\gamma^*}}.$$

### 2.5 Complexity
$O(T (N k^2 + k^3))$ where typically $T \in [5, 12]$. Parallelized across rows for $\tilde{X}^\top W \tilde{X}$ and $\tilde{X}^\top (D - e)$.

---

## 3. Horvitz-Thompson & Hajek IPW Estimators (`ipw.rs`)

Given estimated propensity scores $\hat{e}_i = e_i(\hat{\beta}) \in (0, 1)$, define arm-specific unnormalized weights $w_{1,i}(\hat{\beta})$ and $w_{0,i}(\hat{\beta})$:

| Estimand | $w_{1,i}(\beta)$ | $w_{0,i}(\beta)$ | $\partial w_{1,i} / \partial \beta^\top$ | $\partial w_{0,i} / \partial \beta^\top$ |
| :--- | :--- | :--- | :--- | :--- |
| **ATE** | $D_i / e_i$ | $(1 - D_i) / (1 - e_i)$ | $-w_{1,i}(1 - e_i)\tilde{x}_i^\top$ | $+w_{0,i} e_i \tilde{x}_i^\top$ |
| **ATT** | $D_i$ | $(1 - D_i) e_i / (1 - e_i)$ | $\mathbf{0}^\top$ | $+w_{0,i} \tilde{x}_i^\top$ |
| **ATC** | $D_i (1 - e_i) / e_i$ | $1 - D_i$ | $-w_{1,i} \tilde{x}_i^\top$ | $\mathbf{0}^\top$ |
| **ATO** | $D_i (1 - e_i)$ | $(1 - D_i) e_i$ | $-w_{1,i} e_i \tilde{x}_i^\top$ | $+w_{0,i}(1 - e_i)\tilde{x}_i^\top$ |

*(Note for ATT and ATC: $\frac{d}{d\eta}\frac{e}{1-e} = \frac{d}{d\eta}e^\eta = \frac{e}{1-e}$ and $\frac{d}{d\eta}\frac{1-e}{e} = \frac{d}{d\eta}e^{-\eta} = -\frac{1-e}{e}$.)*

### 3.1 Point Estimators

1. **Hajek (Self-Normalized) IPW** (location-equivariant, bounded in $[\min Y, \max Y]$, identical to weighted OLS `Y ~ 1 + D` with weights $w_i = w_{1,i} + w_{0,i}$):
   $$\hat{\mu}_{1,\text{Hajek}} = \frac{\sum_{i=1}^N w_{1,i} Y_i}{\sum_{i=1}^N w_{1,i}}, \qquad \hat{\mu}_{0,\text{Hajek}} = \frac{\sum_{i=1}^N w_{0,i} Y_i}{\sum_{i=1}^N w_{0,i}}, \qquad \hat{\tau}_{\text{Hajek}} = \hat{\mu}_{1,\text{Hajek}} - \hat{\mu}_{0,\text{Hajek}}.$$
2. **Horvitz-Thompson (Unnormalized / Population-Denominator) IPW:**
   - **ATE:** $\hat{\mu}_{1,\text{HT}} = \frac{1}{N}\sum_i w_{1,i} Y_i$, $\hat{\mu}_{0,\text{HT}} = \frac{1}{N}\sum_i w_{0,i} Y_i$, $\hat{\tau}_{\text{HT,ATE}} = \hat{\mu}_{1,\text{HT}} - \hat{\mu}_{0,\text{HT}}$.
   - **ATT:** $\hat{\mu}_{1,\text{HT}} = \frac{1}{N_1}\sum_i D_i Y_i$, $\hat{\mu}_{0,\text{HT}} = \frac{1}{N_1}\sum_i w_{0,i} Y_i$, $\hat{\tau}_{\text{HT,ATT}} = \hat{\mu}_{1,\text{HT}} - \hat{\mu}_{0,\text{HT}}$.
   - **ATC:** $\hat{\mu}_{1,\text{HT}} = \frac{1}{N_0}\sum_i w_{1,i} Y_i$, $\hat{\mu}_{0,\text{HT}} = \frac{1}{N_0}\sum_i (1-D_i) Y_i$, $\hat{\tau}_{\text{HT,ATC}} = \hat{\mu}_{1,\text{HT}} - \hat{\mu}_{0,\text{HT}}$.
   - **ATO:** With $S_h = \sum_{i=1}^N \hat{e}_i(1 - \hat{e}_i)$: $\hat{\mu}_{1,\text{HT}} = \frac{1}{S_h}\sum_i w_{1,i} Y_i$, $\hat{\mu}_{0,\text{HT}} = \frac{1}{S_h}\sum_i w_{0,i} Y_i$. (The canonical Li, Morgan & Zaslavsky 2018 overlap estimator uses the Hajek form.)

### 3.2 Exact Finite-Sample Balance Identity for Logistic ATO (Li, Morgan & Zaslavsky, 2018, Theorem 3)

Because the unpenalized logistic MLE with intercept satisfies $\sum_{i=1}^N (D_i - \hat{e}_i)\tilde{x}_i = \mathbf{0}_k$:

$$\sum_{i=1}^N D_i (1 - \hat{e}_i) \tilde{x}_i - \sum_{i=1}^N (1 - D_i) \hat{e}_i \tilde{x}_i = \sum_{i=1}^N (D_i - \hat{e}_i) \tilde{x}_i = \mathbf{0}_k.$$

Consequently: (i) $\sum_i w_{1,i} = \sum_i w_{0,i}$ identically, and (ii) the ATO-weighted mean difference of every covariate in $\tilde{X}$ between treated and control arms is **identically zero** up to IEEE-754 rounding ($\sim 10^{-15}$).

### 3.3 Exact Stacked M-Estimation Sandwich Variance (Stefanski & Boos, 2002; Lunceford & Davidian, 2004; Li et al., 2018)

Let $\theta = (\beta^\top, \mu_1, \mu_0)^\top \in \mathbb{R}^{k+2}$ solve $\frac{1}{N} \sum_{i=1}^N \psi_i(\theta) = 0$ with propensity score equation $\psi_{\beta, i}(\beta) = (D_i - e_i(\beta))\tilde{x}_i \in \mathbb{R}^k$ and negative score Jacobian:

$$J_{\beta\beta} = -\frac{1}{N}\sum_{i=1}^N \frac{\partial \psi_{\beta,i}}{\partial \beta^\top} = \frac{1}{N}\tilde{X}^\top W(\hat{\beta})\tilde{X} = \frac{1}{N} I(\hat{\beta}) \in \mathbb{R}^{k \times k}.$$

#### Hajek Estimating Equations (Unified Across ATE, ATT, ATC, ATO)
$$\psi_{\mu_1, i}(\beta, \mu_1) = w_{1,i}(\beta)(Y_i - \mu_1), \qquad \psi_{\mu_0, i}(\beta, \mu_0) = w_{0,i}(\beta)(Y_i - \mu_0).$$

Define $\bar{w}_a = \frac{1}{N}\sum_{i=1}^N w_{a,i}(\hat{\beta})$ and cross-derivative row vectors:

$$H_{a\beta} = \frac{1}{N}\sum_{i=1}^N (Y_i - \hat{\mu}_a)\,\frac{\partial w_{a,i}}{\partial \beta^\top} \in \mathbb{R}^{1 \times k}, \qquad a \in \{0, 1\}.$$

By block-triangular inversion of $J = -\frac{1}{N}\sum_i \frac{\partial \psi_i}{\partial \theta^\top}$:

$$\hat{\mu}_a - \mu_a = \frac{1}{N}\sum_{i=1}^N \frac{1}{\bar{w}_a}\Big[ w_{a,i}(Y_i - \hat{\mu}_a) + H_{a\beta} J_{\beta\beta}^{-1} (D_i - \hat{e}_i)\tilde{x}_i \Big] + o_p(N^{-1/2}).$$

Thus the exact M-estimation influence function for $\hat{\tau}_{\text{Hajek}} = \hat{\mu}_1 - \hat{\mu}_0$ is:

$$\phi_{\tau, i}^{\text{Hajek}} = \frac{w_{1,i}(Y_i - \hat{\mu}_1)}{\bar{w}_1} - \frac{w_{0,i}(Y_i - \hat{\mu}_0)}{\bar{w}_0} + \left(\frac{H_{1\beta}}{\bar{w}_1} - \frac{H_{0\beta}}{\bar{w}_0}\right) J_{\beta\beta}^{-1} (D_i - \hat{e}_i)\tilde{x}_i.$$

#### Horvitz-Thompson Estimating Equations
- **ATE:** $\psi_{\mu_1, i} = w_{1,i} Y_i - \mu_1$, $\psi_{\mu_0, i} = w_{0,i} Y_i - \mu_0$; $\bar{d}_1 = \bar{d}_0 = 1$; $H_{a\beta}^{\text{HT}} = \frac{1}{N}\sum_i Y_i \frac{\partial w_{a,i}}{\partial \beta^\top}$:
  $$\phi_{\tau, i}^{\text{HT,ATE}} = \big(w_{1,i} Y_i - \hat{\mu}_1\big) - \big(w_{0,i} Y_i - \hat{\mu}_0\big) + \big(H_{1\beta}^{\text{HT}} - H_{0\beta}^{\text{HT}}\big) J_{\beta\beta}^{-1}(D_i - \hat{e}_i)\tilde{x}_i.$$
- **ATT:** $\psi_{\mu_1, i} = D_i(Y_i - \mu_1)$, $\psi_{\mu_0, i} = w_{0,i} Y_i - D_i \mu_0$; denominator $\hat{p} = N_1/N$; $H_{1\beta}^{\text{HT}} = \mathbf{0}^\top$, $H_{0\beta}^{\text{HT}} = \frac{1}{N}\sum_i w_{0,i} Y_i \tilde{x}_i^\top$:
  $$\phi_{\tau, i}^{\text{HT,ATT}} = \frac{1}{\hat{p}}\left[ D_i(Y_i - \hat{\tau}_{\text{HT,ATT}}) - w_{0,i} Y_i - H_{0\beta}^{\text{HT}} J_{\beta\beta}^{-1}(D_i - \hat{e}_i)\tilde{x}_i \right].$$
- **ATC:** $\psi_{\mu_1, i} = w_{1,i} Y_i - (1-D_i)\mu_1$, $\psi_{\mu_0, i} = (1-D_i)(Y_i - \mu_0)$; denominator $1 - \hat{p} = N_0/N$; $H_{1\beta}^{\text{HT}} = -\frac{1}{N}\sum_i w_{1,i} Y_i \tilde{x}_i^\top$:
  $$\phi_{\tau, i}^{\text{HT,ATC}} = \frac{1}{1-\hat{p}}\left[ w_{1,i} Y_i - (1-D_i)(Y_i + \hat{\tau}_{\text{HT,ATC}}) + H_{1\beta}^{\text{HT}} J_{\beta\beta}^{-1}(D_i - \hat{e}_i)\tilde{x}_i \right].$$
- **ATO (HT $h$-normalized):** $\psi_{\mu_1, i} = w_{1,i} Y_i - \hat{h}_i \mu_1$, $\psi_{\mu_0, i} = w_{0,i} Y_i - \hat{h}_i \mu_0$, denominator $\hat{\theta}_h = \frac{1}{N}\sum_i \hat{h}_i$ where $\hat{h}_i = \hat{e}_i(1-\hat{e}_i)$ and $\frac{\partial \hat{h}_i}{\partial \beta^\top} = \hat{h}_i(1-2\hat{e}_i)\tilde{x}_i^\top$:
  $$H_{1\beta}^{\text{HT,ATO}} = \frac{1}{N}\sum_i \Big[-w_{1,i}\hat{e}_i Y_i - \hat{\mu}_1 \hat{h}_i(1-2\hat{e}_i)\Big]\tilde{x}_i^\top, \quad H_{0\beta}^{\text{HT,ATO}} = \frac{1}{N}\sum_i \Big[w_{0,i}(1-\hat{e}_i) Y_i - \hat{\mu}_0 \hat{h}_i(1-2\hat{e}_i)\Big]\tilde{x}_i^\top.$$

#### Variance & Fixed-Weight Comparison
- **Exact M-Estimation Variance (accounts for $\hat{\beta}$ estimation — primary SE):**
  $$\widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}) = \frac{1}{N^2} \sum_{i=1}^N \phi_{\tau, i}^2, \qquad \widehat{\operatorname{SE}}_{\text{M-est}}(\hat{\tau}) = \sqrt{\widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau})}.$$
- **Fixed-Weight (Conservative HC0) Variance (treats $\hat{e}_i$ as known; omits the $H_\beta J_{\beta\beta}^{-1} \psi_\beta$ projection term):**
  $$\widehat{\operatorname{Var}}_{\text{fixed}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \left(\phi_{\tau, i}^{\text{no-PS}}\right)^2.$$
  By Hirano, Imbens & Ridder (2003), estimating the propensity score strictly reduces (or leaves unchanged) asymptotic variance for correctly specified ATE/ATT/ATO: $\widehat{\operatorname{SE}}_{\text{M-est}} \le \widehat{\operatorname{SE}}_{\text{fixed}}$ asymptotically.
- **Kish (1965) Effective Sample Size per Arm:**
  $$\operatorname{ESS}_a = \frac{\left(\sum_{i: D_i=a} w_{a,i}\right)^2}{\sum_{i: D_i=a} w_{a,i}^2}, \qquad a \in \{0, 1\}.$$

*(Note: When `ridge_lambda > 0`, $J_{\beta\beta} = \frac{1}{N}(\tilde{X}^\top W \tilde{X} + \lambda P)$ is used consistently.)*

---

## 4. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW (`aipw.rs`)

### 4.1 Nuisance Models

In addition to the logistic propensity score $\hat{e}(x_i)$, fit separate outcome regression models $\hat{m}_1(x)$ on $\mathcal{T}$ and $\hat{m}_0(x)$ on $\mathcal{C}$ with design matrix $\tilde{X}_{\text{out}} \in \mathbb{R}^{N \times k_y}$ (default $\tilde{X}_{\text{out}} = \tilde{X}$):

1. **Linear OLS (`OutcomeModelSpec::LinearOls`):**
   $$\hat{\gamma}_a = \arg\min_{\gamma \in \mathbb{R}^{k_y}} \sum_{i: D_i = a} (Y_i - \tilde{x}_{\text{out}, i}^\top \gamma)^2, \qquad \hat{m}_a(x_i) = \tilde{x}_{\text{out}, i}^\top \hat{\gamma}_a,$$
   solved via Householder QR factorization for full numerical stability.
2. **Logistic MLE (`OutcomeModelSpec::LogisticMle`, for $Y_i \in \{0, 1\}$):**
   $$\hat{m}_a(x_i) = \sigma(\tilde{x}_{\text{out}, i}^\top \hat{\gamma}_a),$$
   fitted with the Section 2 analytic-Hessian Newton-Raphson solver on arm $a$.

**Optional Stratified $K$-Fold Cross-Fitting (`cross_fit_folds: Option<usize>`):** When `Some(K)` ($K \ge 2$), partition $\mathcal{T}$ and $\mathcal{C}$ independently into $K$ stratified folds $\{I_1, \dots, I_K\}$ using deterministic `Xoshiro256PlusPlus`. For every $i \in I_k$, nuisance predictions $\hat{e}^{(-k)}(x_i)$ and $\hat{m}_a^{(-k)}(x_i)$ are evaluated using models fit strictly on $I_{-k} = \{1,\dots,N\} \setminus I_k$ (Chernozhukov et al., 2018). Default is `None` for classical full-sample RRZ (1994) parity.

### 4.2 Doubly Robust Estimators & Efficient Influence Functions

1. **ATE (Robins, Rotnitzky & Zhao, 1994, JASA; Hahn, 1998, *Econometrica*):**
   Define individual doubly robust pseudo-outcomes:
   $$\Gamma_{1,i} = \hat{m}_1(x_i) + \frac{D_i\big(Y_i - \hat{m}_1(x_i)\big)}{\hat{e}_i}, \qquad \Gamma_{0,i} = \hat{m}_0(x_i) + \frac{(1 - D_i)\big(Y_i - \hat{m}_0(x_i)\big)}{1 - \hat{e}_i}.$$
   $$\hat{\mu}_1 = \frac{1}{N}\sum_{i=1}^N \Gamma_{1,i}, \qquad \hat{\mu}_0 = \frac{1}{N}\sum_{i=1}^N \Gamma_{0,i}, \qquad \hat{\tau}_{\text{AIPW,ATE}} = \frac{1}{N}\sum_{i=1}^N (\Gamma_{1,i} - \Gamma_{0,i}).$$
   *(Optional Hajek-normalized variant replaces $\frac{1}{N}$ on the residual augmentation term with $1/\sum_i w_{a,i}$, and linearizes the ratio via $\psi_i = (\hat{m}_1(x_i) - \hat{m}_0(x_i) - \hat{\tau}_{\text{reg}}) + w_{1,i}(r_{1,i} - \bar{r}_1)/\bar{w}_1 - w_{0,i}(r_{0,i} - \bar{r}_0)/\bar{w}_0$ so it remains shift-equivariant under outcome misspecification and reduces identically to Hajek IPW when $\hat{m}_a \equiv 0$; analogous ratio linearization applies to normalized ATT, ATC, and ATO.)*
   - **Semiparametric Efficient Influence Function (EIF):**
     $$\psi^{\text{EIF}}_{\text{ATE}, i} = \Gamma_{1,i} - \Gamma_{0,i} - \hat{\tau}_{\text{AIPW,ATE}}.$$

2. **ATT (Hahn, 1998; Farrell, 2015; Sant'Anna & Zhao, 2020):**
   Requires only $\hat{e}_i$ and control outcome model $\hat{m}_0(x_i)$:
   $$\hat{\tau}_{\text{AIPW,ATT}} = \frac{1}{N_1}\sum_{i=1}^N \left[ D_i\big(Y_i - \hat{m}_0(x_i)\big) - \frac{(1 - D_i)\hat{e}_i}{1 - \hat{e}_i}\big(Y_i - \hat{m}_0(x_i)\big) \right].$$
   - **EIF:**
     $$\psi^{\text{EIF}}_{\text{ATT}, i} = \frac{1}{\hat{p}} \left[ D_i\big(Y_i - \hat{m}_0(x_i) - \hat{\tau}_{\text{AIPW,ATT}}\big) - \frac{(1 - D_i)\hat{e}_i}{1 - \hat{e}_i}\big(Y_i - \hat{m}_0(x_i)\big) \right].$$

3. **ATC (Symmetric Doubly Robust):**
   Requires only $\hat{e}_i$ and treated outcome model $\hat{m}_1(x_i)$:
   $$\hat{\tau}_{\text{AIPW,ATC}} = \frac{1}{N_0}\sum_{i=1}^N \left[ \frac{D_i(1 - \hat{e}_i)}{\hat{e}_i}\big(Y_i - \hat{m}_1(x_i)\big) - (1 - D_i)\big(Y_i - \hat{m}_1(x_i)\big) \right].$$
   - **EIF:**
     $$\psi^{\text{EIF}}_{\text{ATC}, i} = \frac{1}{1 - \hat{p}} \left[ \frac{D_i(1 - \hat{e}_i)}{\hat{e}_i}\big(Y_i - \hat{m}_1(x_i)\big) - (1 - D_i)\big(Y_i - \hat{m}_1(x_i) + \hat{\tau}_{\text{AIPW,ATC}}\big) \right].$$

4. **ATO (Augmented Overlap Weighting, Li, Morgan & Zaslavsky, 2018; Li & Li, 2019):**
   With $\hat{h}_i = \hat{e}_i(1 - \hat{e}_i)$ and $\hat{\theta}_h = \frac{1}{N}\sum_{i=1}^N \hat{h}_i$:
   $$\hat{\tau}_{\text{AIPW,ATO}} = \frac{1}{\hat{\theta}_h}\cdot\frac{1}{N}\sum_{i=1}^N \Big[ \hat{h}_i\big(\hat{m}_1(x_i) - \hat{m}_0(x_i)\big) + D_i(1-\hat{e}_i)\big(Y_i - \hat{m}_1(x_i)\big) - (1-D_i)\hat{e}_i\big(Y_i - \hat{m}_0(x_i)\big) \Big].$$
   - **EIF (fixed-$h$ component):**
     $$\psi^{\text{EIF}}_{\text{ATO}, i} = \frac{1}{\hat{\theta}_h} \Big[ \hat{h}_i\big(\hat{m}_1(x_i) - \hat{m}_0(x_i) - \hat{\tau}_{\text{AIPW,ATO}}\big) + D_i(1-\hat{e}_i)\big(Y_i - \hat{m}_1(x_i)\big) - (1-D_i)\hat{e}_i\big(Y_i - \hat{m}_0(x_i)\big) \Big].$$

### 4.3 EIF vs. Misspecification-Robust Stacked M-Estimation Variance

1. **Exact EIF Variance (`se_eif`):**
   $$\widehat{\operatorname{Var}}_{\text{EIF}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \big(\psi^{\text{EIF}}_i\big)^2$$
   (with optional small-sample $N/(N-1)$ multiplier `dof_correction: bool`, default `false` for standard asymptotic $1/N^2$ parity with `DoubleML`, `AIPW`, and Lunceford & Davidian 2004).
2. **Stacked M-Estimation Sandwich Variance (`se_m_est`, full-sample parametric mode):**
   Under **single** misspecification (either PS or outcome model misspecified), Neyman orthogonality fails for the misspecified nuisance parameter, so $\mathbb{E}[\partial \psi_\tau / \partial \beta^\top] \neq 0$ or $\mathbb{E}[\partial \psi_\tau / \partial \gamma_a^\top] \neq 0$. Moreover, for **ATO**, because $h(x) = e(x)(1-e(x))$ depends on $\beta$, $\partial \psi_\tau / \partial \beta^\top$ has nonzero expectation under heterogeneous treatment effects even when both models are correct (Li & Li, 2019).
   Stacking $\theta = (\beta^\top, \gamma_1^\top, \gamma_0^\top, \tau)^\top$:
   - Outcome score equations: $\psi_{\gamma_a, i} = \mathbf{1}\{D_i = a\}(Y_i - m_a(x_i))\tilde{x}_{\text{out}, i}$, negative Jacobian $J_{\gamma_a\gamma_a} = \frac{1}{N}\sum_{i: D_i=a} \nu_{a,i} \tilde{x}_{\text{out},i}\tilde{x}_{\text{out},i}^\top$ where $\nu_{a,i} = 1$ for linear OLS and $\nu_{a,i} = \hat{m}_a(x_i)(1-\hat{m}_a(x_i))$ for logistic MLE.
   - For ATE, the cross-derivatives of $\psi_{\tau, i} = \Gamma_{1,i} - \Gamma_{0,i} - \tau$ are:
     $$G_\beta = \frac{1}{N}\sum_{i=1}^N \left[ -\frac{D_i(1-\hat{e}_i)}{\hat{e}_i}(Y_i - \hat{m}_1(x_i)) - \frac{(1-D_i)\hat{e}_i}{1-\hat{e}_i}(Y_i - \hat{m}_0(x_i)) \right] \tilde{x}_i^\top,$$
     $$G_{\gamma_1} = \frac{1}{N}\sum_{i=1}^N \left(1 - \frac{D_i}{\hat{e}_i}\right)\nu_{1,i} \tilde{x}_{\text{out}, i}^\top, \qquad G_{\gamma_0} = -\frac{1}{N}\sum_{i=1}^N \left(1 - \frac{1 - D_i}{1 - \hat{e}_i}\right)\nu_{0,i} \tilde{x}_{\text{out}, i}^\top.$$
   - Full M-estimation influence function:
     $$\phi_{\text{M-est}, i} = \psi^{\text{EIF}}_i + G_\beta J_{\beta\beta}^{-1}\psi_{\beta, i} + G_{\gamma_1} J_{\gamma_1\gamma_1}^{-1}\psi_{\gamma_1, i} + G_{\gamma_0} J_{\gamma_0\gamma_0}^{-1}\psi_{\gamma_0, i},$$
     $$\widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}) = \frac{1}{N^2}\sum_{i=1}^N \phi_{\text{M-est}, i}^2.$$
   Analogous exact $G_\beta, G_{\gamma_a}$ vectors are formed for ATT, ATC, and ATO (including $\partial \hat{h}_i / \partial \beta^\top = \hat{h}_i(1-2\hat{e}_i)\tilde{x}_i^\top$ for ATO). When both nuisance models are correctly specified for ATE/ATT/ATC, $G_\beta, G_{\gamma_a} = O_p(N^{-1/2})$ and $\widehat{\operatorname{SE}}_{\text{M-est}} / \widehat{\operatorname{SE}}_{\text{EIF}} \xrightarrow{p} 1$.

---

## 5. Hainmueller (2012) Entropy Balancing — Exact Dual Newton-Raphson Solver (`ebal.rs`)

### 5.1 Primal KL-Divergence Minimization Problem

Consider reweighting a source arm $\mathcal{S}$ of size $n_s = |\mathcal{S}|$ (for **ATT**, $\mathcal{S} = \mathcal{C}$ with $n_s = N_0$; for **ATC**, $\mathcal{S} = \mathcal{T}$ with $n_s = N_1$; for **ATE**, solve two independent subproblems on $\mathcal{S} = \mathcal{T}$ and $\mathcal{S} = \mathcal{C}$) to match a target moment vector $m \in \mathbb{R}^r$ constructed from feature expansion $c(x_i) \in \mathbb{R}^r$:

- `MomentOrder::First` ($r \le p$): $c(x_i) = (x_{i1}, \dots, x_{ip})^\top$.
- `MomentOrder::Second` ($r \le 2p$): $(x_{i1}, \dots, x_{ip},\; x_{i1}^2, \dots, x_{ip}^2)^\top$.
- `MomentOrder::Third` ($r \le 3p$): first, second, and third powers.

**Automatic Collinearity Pruning:** For binary covariates ($x_{ij} \in \{0, 1\}$), $x_{ij}^2 = x_{ij} = x_{ij}^3$, and general datasets may contain linear dependencies among expanded moments. Before solving, columns of $C_{\mathcal{S}} \in \mathbb{R}^{n_s \times r_{\text{raw}}}$ are checked for zero variance and pivoted QR-pruned (tolerance $10^{-11}$) to retain a full-column-rank constraint matrix $C \in \mathbb{R}^{n_s \times r}$. If any pruned column is constant on $\mathcal{S}$ yet differs from its target moment $m_j$ beyond tolerance, return `IpwError::ConvexHullInfeasible` immediately.

Given strictly positive base weights $q_i > 0$ on $i \in \mathcal{S}$ normalized so $\sum_{i \in \mathcal{S}} q_i = 1$ (default $q_i = 1 / n_s$), the primal problem (Hainmueller, 2012, Eq. 2–5) is:

$$\min_{w \in \mathbb{R}^{n_s}} \sum_{i \in \mathcal{S}} w_i \log\!\left(\frac{w_i}{q_i}\right) \qquad \text{s.t.} \quad \sum_{i \in \mathcal{S}} w_i c_i = m, \quad \sum_{i \in \mathcal{S}} w_i = 1, \quad w_i > 0.$$

### 5.2 Standardized Zero-Centered Unconstrained Dual

For numerical conditioning across covariates spanning orders of magnitude, define per-column scales $s_j = \sqrt{\frac{1}{n_s}\sum_{i \in \mathcal{S}} (c_{ij} - \bar{c}_j)^2} > 0$ and scaled centered residuals:

$$\tilde{c}_{ij} = \frac{c_{ij} - m_j}{s_j}, \qquad \tilde{C} \in \mathbb{R}^{n_s \times r}.$$

The moment constraint $\sum_{i \in \mathcal{S}} w_i c_i = m$ with $\sum_{i \in \mathcal{S}} w_i = 1$ is algebraically equivalent to $\sum_{i \in \mathcal{S}} w_i \tilde{c}_i = \mathbf{0}_r$.

Eliminating the normalization multiplier via exact log-sum-exp yields the unconstrained strictly convex dual problem over $\tilde{Z} \in \mathbb{R}^r$ (Hainmueller, 2012, Eq. 8):

$$\min_{\tilde{Z} \in \mathbb{R}^r} L(\tilde{Z}) = \log\!\left( \sum_{i \in \mathcal{S}} q_i \exp(-\tilde{c}_i^\top \tilde{Z}) \right),$$

evaluated overflow-free with $u_i = \log q_i - \tilde{c}_i^\top \tilde{Z}$, $u_{\max} = \max_{i \in \mathcal{S}} u_i$:

$$L(\tilde{Z}) = u_{\max} + \log\!\left(\sum_{i \in \mathcal{S}} \exp(u_i - u_{\max})\right), \qquad w_i(\tilde{Z}) = \exp\big(u_i - L(\tilde{Z})\big).$$

### 5.3 Exact Dual Gradient, Weighted-Covariance Hessian & Newton-Raphson

Let $\bar{c}(\tilde{Z}) = \sum_{i \in \mathcal{S}} w_i(\tilde{Z}) \tilde{c}_i \in \mathbb{R}^r$:

- **Exact Dual Gradient:**
  $$g(\tilde{Z}) = \nabla_{\tilde{Z}} L(\tilde{Z}) = -\sum_{i \in \mathcal{S}} w_i(\tilde{Z})\tilde{c}_i = -\bar{c}(\tilde{Z}) \in \mathbb{R}^r.$$
- **Exact Dual Hessian (Weighted Covariance Matrix):**
  $$H(\tilde{Z}) = \nabla^2_{\tilde{Z}} L(\tilde{Z}) = \sum_{i \in \mathcal{S}} w_i(\tilde{Z})\big(\tilde{c}_i - \bar{c}(\tilde{Z})\big)\big(\tilde{c}_i - \bar{c}(\tilde{Z})\big)^\top \in \mathbb{R}^{r \times r}.$$
  $H(\tilde{Z})$ is symmetric positive definite at every finite $\tilde{Z}$ whenever $\operatorname{rank}(\tilde{C}) = r$.

**Algorithm:**
1. Initialize $\tilde{Z}^{(0)} = \mathbf{0}_r$ (so $w^{(0)} = q$).
2. At iteration $t$: compute $L(\tilde{Z}^{(t)})$, $w(\tilde{Z}^{(t)})$, $g^{(t)}$, and $H^{(t)}$.
3. Check convergence: if $\|g^{(t)}\|_\infty \le \varepsilon_{\text{bal}}$ (default $10^{-12}$), terminate.
4. Solve $H^{(t)} \Delta\tilde{Z}^{(t)} = -g^{(t)}$ via Cholesky (with minimal Levenberg-Marquardt damping if near-singular during a boundary excursion).
5. Armijo backtracking line search: start $\alpha = 1.0$, halve until $L(\tilde{Z}^{(t)} + \alpha \Delta\tilde{Z}^{(t)}) \le L(\tilde{Z}^{(t)}) + 10^{-4} \alpha\, g^{(t)\top}\Delta\tilde{Z}^{(t)}$.
6. **Convex-Hull Infeasibility Detection:** By Fenchel duality, a strictly positive solution $w > 0$ exists iff $m \in \operatorname{relint}\big(\operatorname{conv}\{c_i : i \in \mathcal{S}\}\big)$. If $\|\tilde{Z}\|_\infty > 500$, or $\max_i w_i > 1 - 10^{-12}$ while $\|g(\tilde{Z})\|_\infty > \varepsilon_{\text{bal}}$, or line search fails with $\alpha < 2^{-45}$, return `IpwError::ConvexHullInfeasible`.
7. Recover unscaled dual multipliers $Z^*_j = \tilde{Z}^*_j / s_j$ and optimal KL divergence $D_{\text{KL}}(w^* \| q) = \sum_{i \in \mathcal{S}} w_i^* \log(w_i^* / q_i) = -L(\tilde{Z}^*)$ (verify: since $\sum w_i^* \tilde{c}_i = 0$, $\sum w_i^* \log(w_i^*/q_i) = \sum w_i^*(-\tilde{c}_i^\top \tilde{Z}^* - L(\tilde{Z}^*)) = -L(\tilde{Z}^*)$!).

### 5.4 Treatment Effect & Doubly Robust M-Estimation Variance (Zhao & Percival, 2017, *Journal of Causal Inference*)

Let $w_{1,i}^*$ ($\sum_{i \in \mathcal{T}} w_{1,i}^* = 1$) and $w_{0,i}^*$ ($\sum_{i \in \mathcal{C}} w_{0,i}^* = 1$) be the final arm-normalized entropy balancing weights (uniform on the untargeted arm for ATT/ATC; both entropy-balanced to full-sample target $m_{\text{all}} = \frac{1}{N}\sum_{i=1}^N c_i$ for ATE).

- **Point Estimate:** $\hat{\mu}_1 = \sum_{i \in \mathcal{T}} w_{1,i}^* Y_i$, $\hat{\mu}_0 = \sum_{i \in \mathcal{C}} w_{0,i}^* Y_i$, $\hat{\tau}_{\text{EB}} = \hat{\mu}_1 - \hat{\mu}_0$.
- **Exact M-Estimation Influence Function (Zhao & Percival, 2017, Theorem 2):**
  Let $\bar{c}_i = (1, c_i^\top)^\top \in \mathbb{R}^{r+1}$.
  - **ATT:** Fit $w_0^*$-weighted OLS of $(Y_i - \hat{\mu}_0)$ on $\bar{c}_i$ over controls $\mathcal{C}$ to obtain $\hat{\gamma}_0 = \left(\sum_{i \in \mathcal{C}} w_{0,i}^* \bar{c}_i \bar{c}_i^\top\right)^{-1} \left(\sum_{i \in \mathcal{C}} w_{0,i}^* \bar{c}_i (Y_i - \hat{\mu}_0)\right)$. With $\omega_{0,i} = N_1 w_{0,i}^*$ and $\hat{p} = N_1/N$:
    $$\phi_{\text{EB,ATT}, i} = \frac{1}{\hat{p}} \Big[ D_i\big(Y_i - \hat{\mu}_1 - \bar{c}_i^\top \hat{\gamma}_0\big) - (1 - D_i)\omega_{0,i}\big(Y_i - \hat{\mu}_0 - \bar{c}_i^\top \hat{\gamma}_0\big) \Big].$$
  - **ATC:** Symmetrically fit $w_1^*$-weighted OLS of $(Y_i - \hat{\mu}_1)$ on $\bar{c}_i$ over treated $\mathcal{T}$ to obtain $\hat{\gamma}_1$; with $\omega_{1,i} = N_0 w_{1,i}^*$:
    $$\phi_{\text{EB,ATC}, i} = \frac{1}{1-\hat{p}} \Big[ D_i \omega_{1,i}\big(Y_i - \hat{\mu}_1 - \bar{c}_i^\top \hat{\gamma}_1\big) - (1 - D_i)\big(Y_i - \hat{\mu}_0 - \bar{c}_i^\top \hat{\gamma}_1\big) \Big].$$
  - **ATE:** Fit $w_1^*$-weighted OLS of $(Y_i - \hat{\mu}_1)$ on $\bar{c}_i$ over $\mathcal{T}$ ($\hat{\gamma}_1$) and $w_0^*$-weighted OLS of $(Y_i - \hat{\mu}_0)$ on $\bar{c}_i$ over $\mathcal{C}$ ($\hat{\gamma}_0$). With $\omega_{a,i} = N w_{a,i}^*$:
    $$\phi_{\text{EB,ATE}, i} = \bar{c}_i^\top (\hat{\gamma}_1 - \hat{\gamma}_0) + D_i \omega_{1,i}\big(Y_i - \hat{\mu}_1 - \bar{c}_i^\top \hat{\gamma}_1\big) - (1 - D_i)\omega_{0,i}\big(Y_i - \hat{\mu}_0 - \bar{c}_i^\top \hat{\gamma}_0\big).$$
  - **Exact M-Estimation Variance:** $\widehat{\operatorname{Var}}_{\text{M-est}}(\hat{\tau}_{\text{EB}}) = \frac{1}{N^2}\sum_{i=1}^N \phi_{\text{EB}, i}^2$.
  - **Fixed-Weight Variance (for comparison):** $\widehat{\operatorname{Var}}_{\text{fixed}}(\hat{\tau}_{\text{EB}}) = \sum_{i \in \mathcal{T}} (w_{1,i}^*)^2 (Y_i - \hat{\mu}_1)^2 + \sum_{i \in \mathcal{C}} (w_{0,i}^*)^2 (Y_i - \hat{\mu}_0)^2$.

### 5.5 Complexity
$O(T (n_s r^2 + r^3))$ per dual solve, typically $T \in [5, 15]$ Newton iterations.

---

## 6. Abadie & Imbens (2006 / 2011) Bias-Corrected $k$-NN Matching (`matching.rs`)

### 6.1 Distance Metrics & Whitening Transformation

Given matching covariates $X \in \mathbb{R}^{N \times p}$ (or estimated propensity scores $\hat{e} \in \mathbb{R}^N$), pairwise distances $d(i, j)$ are defined by `DistanceMetric`:

1. **`DistanceMetric::Mahalanobis`:** $d_V(x_i, x_j) = \sqrt{(x_i - x_j)^\top V^{-1} (x_i - x_j)}$, where $V = S_X = \frac{1}{N-1}\sum_{i=1}^N (x_i - \bar{x})(x_i - \bar{x})^\top \in \mathbb{R}^{p \times p}$ (full sample covariance; matches R `Matching::Match(Weight = 2)` and Stata `teffects nnmatch(..., metric(mahalanobis))`). Factor $V = L L^\top$ via Cholesky and pre-whiten $z_i = L^{-1} x_i$ in $O(N p^2)$, reducing all pairwise Mahalanobis distances to exact Euclidean norms $\|z_i - z_j\|_2$.
2. **`DistanceMetric::InverseVariance`:** Diagonal $V = \operatorname{diag}(s_1^2, \dots, s_p^2)$ (`Matching::Match(Weight = 1)` and Stata `teffects nnmatch` default `metric(ivariance)`). Pre-scale $z_{ij} = x_{ij} / s_j$.
3. **`DistanceMetric::Euclidean`:** $V = I_p$, $z_i = x_i$.
4. **`DistanceMetric::PropensityScore`:** 1D distance $|\hat{e}_i - \hat{e}_j|$, resolved in $O(N \log N)$ via sorted binary search + two-pointer expansion.
5. **`DistanceMetric::PropensityLogit`:** 1D distance $|\hat{\eta}_i - \hat{\eta}_j|$ where $\hat{\eta}_i = \tilde{x}_i^\top \hat{\beta}$, resolved in $O(N \log N)$.

### 6.2 Matching Sets with Exact Tie Handling & Match Counts

Matching is performed **with replacement** using $M \ge 1$ nearest neighbors (`n_matches: usize`, default `1`).

For each unit $i$ requiring matches (all $i \in \{1,\dots,N\}$ for ATE; $i \in \mathcal{T}$ for ATT; $i \in \mathcal{C}$ for ATC), let $d_M(i)$ be the $M$-th smallest distance among opposite-arm units $\{l : D_l = 1 - D_i\}$. Define the tie-inclusive matched set:

$$\mathcal{J}_M(i) = \left\{ l : D_l = 1 - D_i,\; d(i, l) \le d_M(i) + \varepsilon_{\text{tie}} \right\}, \qquad |\mathcal{J}_M(i)| \ge M,$$

where $\varepsilon_{\text{tie}}$ is a configurable relative/absolute tie tolerance (default $10^{-12} \cdot \max(1, d_M(i))$ for floating-point tie parity with R `Matching::Match(ties = TRUE)`). If an optional caliper $\delta > 0$ (`caliper: Option<f64>`) is specified, units whose closest opposite-arm distance exceeds $\delta$ are excluded from estimation and tallied in `dropped_units`.

Let $\mathcal{I}$ be the retained set of matched target units ($N_{\text{eff}} = |\mathcal{I}|$, $N_{1,\text{eff}}$, $N_{0,\text{eff}}$). Define the weighted match multiplicity $K_M(i)$ and squared-inverse-tie multiplicity $K_M^{(2)}(i)$ (denoted $K_M'(i)$ in Abadie & Imbens, 2006):

- **ATE:**
  $$K_M(i) = \sum_{\substack{l \in \mathcal{I} \\ D_l = 1 - D_i}} \frac{\mathbf{1}\{i \in \mathcal{J}_M(l)\}}{|\mathcal{J}_M(l)|}, \qquad K_M^{(2)}(i) = \sum_{\substack{l \in \mathcal{I} \\ D_l = 1 - D_i}} \frac{\mathbf{1}\{i \in \mathcal{J}_M(l)\}}{|\mathcal{J}_M(l)|^2}.$$
- **ATT:** For $D_i = 0$, sum over $l \in \mathcal{T} \cap \mathcal{I}$; for $D_i = 1$, $K_M(i) = K_M^{(2)}(i) = 0$.
- **ATC:** For $D_i = 1$, sum over $l \in \mathcal{C} \cap \mathcal{I}$; for $D_i = 0$, $K_M(i) = K_M^{(2)}(i) = 0$.

Exact accounting identities: $\sum_{i \in \mathcal{C}} K_M(i) = N_{1,\text{eff}}$ (ATT/ATE), and $\sum_{i \in \mathcal{T}} K_M(i) = N_{0,\text{eff}}$ (ATC/ATE).

### 6.3 Simple & Bias-Corrected Matching Estimators (Abadie & Imbens, 2011, *JBES*)

- **Simple Matching Imputations:**
  $$\hat{Y}_i(0) = \begin{cases} Y_i, & D_i = 0, \\ \frac{1}{|\mathcal{J}_M(i)|}\sum_{j \in \mathcal{J}_M(i)} Y_j, & D_i = 1, \end{cases} \qquad \hat{Y}_i(1) = \begin{cases} \frac{1}{|\mathcal{J}_M(i)|}\sum_{j \in \mathcal{J}_M(i)} Y_j, & D_i = 0, \\ Y_i, & D_i = 1. \end{cases}$$
- **Bias-Correction Regressions (Abadie & Imbens, 2011):**
  When matching on $p \ge 2$ continuous covariates, the simple matching estimator suffers an $O_p(N^{-1/p})$ conditional bias. Fit linear outcome regressions $\hat{\mu}_a(x) = \hat{\gamma}_{a,0} + x^\top \hat{\gamma}_{a,1}$ on arm $a \in \{0, 1\}$ using `BiasAdjustWeighting`:
  - `BiasAdjustWeighting::UnweightedArm` (Abadie & Imbens 2011): OLS over all units in arm $a$.
  - `BiasAdjustWeighting::MatchCountWeighted` (R `Matching::Match(BiasAdjust = TRUE)` and Stata `teffects nnmatch(..., biasadj())`): weighted OLS over arm $a$ with weights $K_M(i)$.
  - `BiasAdjustWeighting::None`: simple (uncorrected) matching.

  Bias-corrected imputations:
  $$\tilde{Y}_i(0) = \begin{cases} Y_i, & D_i = 0, \\ \frac{1}{|\mathcal{J}_M(i)|}\sum_{j \in \mathcal{J}_M(i)} \big(Y_j + (x_i - x_j)^\top \hat{\gamma}_{0,1}\big), & D_i = 1, \end{cases}$$
  $$\tilde{Y}_i(1) = \begin{cases} \frac{1}{|\mathcal{J}_M(i)|}\sum_{j \in \mathcal{J}_M(i)} \big(Y_j + (x_i - x_j)^\top \hat{\gamma}_{1,1}\big), & D_i = 0, \\ Y_i, & D_i = 1. \end{cases}$$
- **Point Estimators** (with $\hat{\tau}_i = \tilde{Y}_i(1) - \tilde{Y}_i(0)$ for bias-corrected, or $\hat{Y}_i(1) - \hat{Y}_i(0)$ for simple):
  $$\hat{\tau}_{\text{ATE}} = \frac{1}{N_{\text{eff}}}\sum_{i \in \mathcal{I}} \hat{\tau}_i, \qquad \hat{\tau}_{\text{ATT}} = \frac{1}{N_{1,\text{eff}}}\sum_{i \in \mathcal{T} \cap \mathcal{I}} \hat{\tau}_i, \qquad \hat{\tau}_{\text{ATC}} = \frac{1}{N_{0,\text{eff}}}\sum_{i \in \mathcal{C} \cap \mathcal{I}} \hat{\tau}_i.$$

### 6.4 Exact Analytic Variance Estimator (Abadie & Imbens, 2006, *Econometrica*, Theorems 6–7)

Because the naive bootstrap is inconsistent for fixed-$M$ nearest-neighbor matching (Abadie & Imbens, 2008, *Econometrica*), variance is estimated analytically.

#### Step 1: Within-Arm Conditional Outcome Variance $\hat{\sigma}^2(x_i, D_i)$
For each unit $i$, find its $J$ nearest neighbors ($J \ge 1$, `variance_matches`, default `2`) **strictly within the same treatment arm** $\{l \neq i : D_l = D_i\}$ using the same metric $d(\cdot, \cdot)$, including ties, forming $\mathcal{L}_J(i)$ ($|\mathcal{L}_J(i)| \ge J$). The unbiased conditional variance estimator (Abadie & Imbens, 2006, Eq. 14) is:

$$\hat{\sigma}^2(x_i, D_i) = \frac{|\mathcal{L}_J(i)|}{|\mathcal{L}_J(i)| + 1} \left( Y_i - \frac{1}{|\mathcal{L}_J(i)|}\sum_{l \in \mathcal{L}_J(i)} Y_l \right)^2.$$

*(Exact unbiasedness verification: under constant local mean and variance $\sigma^2$, $\operatorname{Var}(Y_i - \bar{Y}_{\mathcal{L}_J}) = \sigma^2(1 + 1/|\mathcal{L}_J|) = \sigma^2 (|\mathcal{L}_J| + 1)/|\mathcal{L}_J|$. Note: Stata `teffects nnmatch` uses the $(J+1)$-point sample variance $\frac{1}{|\mathcal{L}_J|}\sum_{l \in \{i\} \cup \mathcal{L}_J} (Y_l - \bar{Y}_{\{i\}\cup\mathcal{L}_J})^2$, which is identical for $J=1$ and also unbiased for $J \ge 2$.)*

#### Step 2: Population & Sample Variance Formulas (Tie-Exact & Guaranteed Non-Negative)

1. **Population ATE (PATE — primary ATE variance, Abadie & Imbens 2006, Eq. 16):**
   $$\widehat{\operatorname{Var}}_{\text{PATE}}(\hat{\tau}_{\text{ATE}}) = \frac{1}{N_{\text{eff}}^2}\sum_{i \in \mathcal{I}} \left[ (\hat{\tau}_i - \hat{\tau}_{\text{ATE}})^2 + \Big( K_M(i)^2 + 2K_M(i) - K_M^{(2)}(i) \Big)\,\hat{\sigma}^2(x_i, D_i) \right].$$
   *No-tie special case ($|\mathcal{J}_M(l)| = M \implies K_M^{(2)}(i) = K_M(i)/M$):* coefficient reduces identically to $K_M(i)^2 + \frac{2M-1}{M} K_M(i)$.
   *Guaranteed non-negativity:* Since $K_M(i)^2 - K_M^{(2)}(i) = \sum_{l \neq l'} \frac{\mathbf{1}\{i \in \mathcal{J}_M(l)\}\mathbf{1}\{i \in \mathcal{J}_M(l')\}}{|\mathcal{J}_M(l)|\,|\mathcal{J}_M(l')|} \ge 0$, every term is strictly non-negative.

2. **Sample ATE (SATE — conditional on $(X, D)$, Abadie & Imbens 2006, Eq. 15):**
   $$\widehat{\operatorname{Var}}_{\text{SATE}}(\hat{\tau}_{\text{ATE}}) = \frac{1}{N_{\text{eff}}^2}\sum_{i \in \mathcal{I}} \big(1 + K_M(i)\big)^2\,\hat{\sigma}^2(x_i, D_i).$$

3. **Population ATT (PATT — primary ATT variance, Abadie & Imbens 2006, Theorem 7):**
   $$\widehat{\operatorname{Var}}_{\text{PATT}}(\hat{\tau}_{\text{ATT}}) = \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{T}\cap\mathcal{I}} (\hat{\tau}_i - \hat{\tau}_{\text{ATT}})^2 + \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{C}} \Big( K_M(i)^2 - K_M^{(2)}(i) \Big)\,\hat{\sigma}^2(x_i, 0).$$
   *No-tie special case:* control coefficient reduces identically to $K_M(i)\big(K_M(i) - 1/M\big) \ge 0$.

4. **Sample ATT (SATT — conditional on $(X, D)$):**
   $$\widehat{\operatorname{Var}}_{\text{SATT}}(\hat{\tau}_{\text{ATT}}) = \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{T}\cap\mathcal{I}} \hat{\sigma}^2(x_i, 1) + \frac{1}{N_{1,\text{eff}}^2}\sum_{i \in \mathcal{C}} K_M(i)^2\,\hat{\sigma}^2(x_i, 0).$$

5. **Population ATC (PATC) & Sample ATC (SATC):**
   $$\widehat{\operatorname{Var}}_{\text{PATC}}(\hat{\tau}_{\text{ATC}}) = \frac{1}{N_{0,\text{eff}}^2}\sum_{i \in \mathcal{C}\cap\mathcal{I}} (\hat{\tau}_i - \hat{\tau}_{\text{ATC}})^2 + \frac{1}{N_{0,\text{eff}}^2}\sum_{i \in \mathcal{T}} \Big( K_M(i)^2 - K_M^{(2)}(i) \Big)\,\hat{\sigma}^2(x_i, 1),$$
   $$\widehat{\operatorname{Var}}_{\text{SATC}}(\hat{\tau}_{\text{ATC}}) = \frac{1}{N_{0,\text{eff}}^2}\sum_{i \in \mathcal{C}\cap\mathcal{I}} \hat{\sigma}^2(x_i, 0) + \frac{1}{N_{0,\text{eff}}^2}\sum_{i \in \mathcal{T}} K_M(i)^2\,\hat{\sigma}^2(x_i, 1).$$

6. **Estimated Propensity Score Adjustment (Abadie & Imbens, 2016, *Econometrica*, 84(2): 781–807):**
   When matching on an estimated logistic propensity score $\hat{e}_i = \sigma(\tilde{x}_i^\top \hat{\beta})$, matching variance treating $\hat{e}_i$ as known ignores the first-stage estimation of $\hat{\beta}$. Abadie & Imbens (2016) prove:
   - For **ATE**: $V_{\text{est,ATE}} = V_{\text{PATE}} - \frac{1}{N} \hat{c}^\top \hat{J}_{\beta\beta}^{-1} \hat{c}$, where $\hat{c} \in \mathbb{R}^k$ estimates $\mathbb{E}\!\left[\left(\frac{\operatorname{Cov}(X, Y(1) \mid e)}{e} + \frac{\operatorname{Cov}(X, Y(0) \mid e)}{1 - e}\right) e(1-e)\right]$ via within-arm nearest-neighbor local covariances on $\hat{e}_i$. Thus estimating the propensity score **reduces** asymptotic variance for ATE.
   - For **ATT** (Theorem 2, p. 792): $V_{\text{est,ATT}} = V_{\text{PATT}} - \frac{1}{N\hat{p}^2}\hat{c}_{\text{tot}}^\top \hat{J}_{\beta\beta}^{-1}\hat{c}_{\text{tot}} + \frac{1}{N\hat{p}^2}\hat{c}_\tau^\top \hat{J}_{\beta\beta}^{-1}\hat{c}_\tau$, where $\hat{c}_\tau$ estimates $\mathbb{E}[e(1-e)(\tau(X) - \tau_{\text{ATT}})\tilde{X}]$ and $\hat{c}_{\text{tot}} = \hat{c}_\tau + \mathbb{E}[e \operatorname{Cov}(\tilde{X}, Y(0)\mid e)]$. In sample form using $c_2^{\text{raw}} = \frac{1}{N}\sum_{D_i=1}(\hat{\tau}_i - \hat{\tau}_{\text{ATT}})(1-\hat{e}_i)\tilde{x}_i$:
     $$\hat{c}_\tau = c_2^{\text{raw}} - \frac{1}{N}\sum_{D_i=0}\hat{e}_i\,\widehat{\operatorname{Cov}}(\tilde{X}, Y \mid \hat{e}_i, D=0), \qquad \hat{c}_{\text{tot}} = c_2^{\text{raw}} + \frac{1}{N}\sum_{D_i=0}\frac{\hat{e}_i^2}{1-\hat{e}_i}\,\widehat{\operatorname{Cov}}(\tilde{X}, Y \mid \hat{e}_i, D=0).$$
     Notice that when $Y(0) \equiv 0$, $\hat{c}_{\text{tot}} = \hat{c}_\tau$ so $V_{\text{est,ATT}} = V_{\text{PATT}}$ identically; under heterogeneous treatment effects, $-(\hat{c}_{\text{tot}}^\top I^{-1}\hat{c}_{\text{tot}} - \hat{c}_\tau^\top I^{-1}\hat{c}_\tau)$ can have either sign. **ATC** is the exact symmetric dual under $(Y, D) \mapsto (-Y, 1 - D)$.
   `MatchingEstimate` reports both the canonical Abadie & Imbens (2006) `se_ai_population` / `se_ai_sample` and optional `se_ai_2016_ps` when matching on an estimated logistic propensity score.

### 6.5 Complexity
- **1D Propensity Score / Logit-PS Matching:** $O(N \log N + N (M + J))$.
- **Multivariate Mahalanobis / Inverse-Variance / Euclidean ($p$-dimensional):** Exact KD-tree search ($O(N \log N)$ average for moderate $p \le 10$) or cache-blocked parallel brute-force search across threads via `std::thread::scope` ($O(N_1 N_0 p / T_{\text{cores}})$), switching automatically based on $(N, p)$ to guarantee exactness and high throughput.

---

## 7. Pre/Post Standardized Mean Difference (SMD) & Love-Plot Diagnostics (`balance.rs`)

For each covariate $j = 1, \dots, p$, given treated weights $w_{1,i} \ge 0$ ($i \in \mathcal{T}$, $W_1 = \sum_{i \in \mathcal{T}} w_{1,i} > 0$) and control weights $w_{0,i} \ge 0$ ($i \in \mathcal{C}$, $W_0 = \sum_{i \in \mathcal{C}} w_{0,i} > 0$), normalize $\tilde{w}_{a,i} = w_{a,i} / W_a$.

*(For $k$-NN matching, implied post-matching arm weights are: ATT uses $w_{1,i} = 1$ on matched treated and $w_{0,i} = K_M(i)$ on controls; ATE uses $w_{1,i} = 1 + K_M(i)$ on treated and $w_{0,i} = 1 + K_M(i)$ on controls; ATC uses $w_{1,i} = K_M(i)$ on treated and $w_{0,i} = 1$ on controls.)*

### 7.1 Means & Unbiased Reliability-Weight Variances

- **Unweighted (Pre-Adjustment):**
  $$\bar{x}_{a,j} = \frac{1}{N_a}\sum_{i: D_i = a} x_{ij}, \qquad s_{a,j}^2 = \frac{1}{N_a - 1}\sum_{i: D_i = a} (x_{ij} - \bar{x}_{a,j})^2,$$
  computed with Welford's single-pass / two-pass compensated algorithm.
- **Weighted (Post-Adjustment):**
  $$\bar{x}_{a,j}^{(w)} = \sum_{i: D_i = a} \tilde{w}_{a,i} x_{ij}, \qquad s_{a,j}^{2,(w)} = \frac{\sum_{i: D_i = a} \tilde{w}_{a,i} \big(x_{ij} - \bar{x}_{a,j}^{(w)}\big)^2}{1 - \sum_{i: D_i = a} \tilde{w}_{a,i}^2},$$
  matching R `cobalt::bal.tab` and `Hmisc::wtd.var(..., normwt = TRUE)` (if $\sum \tilde{w}_{a,i}^2 \ge 1 - 10^{-15}$, variance is set to $0.0$).

### 7.2 Standardized Mean Difference (SMD) Conventions (Austin, 2009; Stuart, 2010; `cobalt`)

Following Austin (2009) and `cobalt`, the standardization denominator $s_{\text{denom}, j}$ is **held fixed at the unweighted pre-adjustment scale** for both pre- and post-adjustment SMD (preventing denominator inflation from artificially shrinking post-adjustment SMD):

- **`SmdDenominator::Pooled` (default for ATE / ATO):** $s_{\text{denom}, j} = \sqrt{(s_{1,j}^2 + s_{0,j}^2) / 2}$.
- **`SmdDenominator::Treated` (default for ATT):** $s_{\text{denom}, j} = \sqrt{s_{1,j}^2}$.
- **`SmdDenominator::Control` (default for ATC):** $s_{\text{denom}, j} = \sqrt{s_{0,j}^2}$.
- **`SmdDenominator::WeightedPooled` (optional, `tableone` convention):** uses post-adjustment $\sqrt{(s_{1,j}^{2,(w)} + s_{0,j}^{2,(w)})/2}$ for post-SMD.

$$\operatorname{SMD}_j^{\text{pre}} = \frac{\bar{x}_{1,j} - \bar{x}_{0,j}}{s_{\text{denom}, j}}, \qquad \operatorname{SMD}_j^{\text{post}} = \frac{\bar{x}_{1,j}^{(w)} - \bar{x}_{0,j}^{(w)}}{s_{\text{denom}, j}}.$$

If $s_{\text{denom}, j} = 0$, $\operatorname{SMD}_j = 0$ when numerator $= 0$, else `NaN`/error depending on validation mode.

### 7.3 Variance Ratios, Weighted Two-Sample KS & Love-Plot Summary

- **Variance Ratio (Rubin, 2001 target $[0.5, 2.0]$):**
  $$\operatorname{VR}_j^{\text{pre}} = \frac{s_{1,j}^2}{s_{0,j}^2}, \qquad \operatorname{VR}_j^{\text{post}} = \frac{s_{1,j}^{2,(w)}}{s_{0,j}^{2,(w)}}.$$
- **Weighted Two-Sample Kolmogorov-Smirnov Statistic ($O(N \log N)$):**
  Sort all $(x_{ij}, D_i, \tilde{w}_{D_i, i})$ jointly by $x_{ij}$ ascending; at each distinct knot $t$ (processing all ties at $t$ before evaluating the jump!), update empirical CDFs $\hat{F}_{1,j}^{(w)}(t) = \sum_{x_{ij} \le t, D_i=1} \tilde{w}_{1,i}$ and $\hat{F}_{0,j}^{(w)}(t) = \sum_{x_{ij} \le t, D_i=0} \tilde{w}_{0,i}$:
  $$\operatorname{KS}_j = \max_t \left| \hat{F}_{1,j}^{(w)}(t) - \hat{F}_{0,j}^{(w)}(t) \right| \in [0, 1].$$
- **Love-Plot Data Structure:** Covariates sorted descending by $|\operatorname{SMD}_j^{\text{pre}}|$, carrying `(name, smd_pre, smd_post, abs_smd_pre, abs_smd_post, vr_pre, vr_post, ks_pre, ks_post)`, alongside global summary statistics: $\max_j |\operatorname{SMD}_j|$, mean $|\operatorname{SMD}_j|$, share balanced below `0.10` and `0.05`, and arm-specific Kish $\operatorname{ESS}_1, \operatorname{ESS}_0$.

---

## 8. Numerical Linear Algebra, Special Functions & Parallelism

All numerical primitives live in pure base Rust (`std` only, `#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`):

1. **Dense Matrix (`linalg::Matrix`):** Flat row-major `Vec<f64>` (`nrows * ncols`) with checked arithmetic.
2. **Factorizations:**
   - **Cholesky ($L L^\top$):** For symmetric positive-definite Fisher information $I(\beta)$, entropy balancing Hessian $H(\tilde{Z})$, Mahalanobis covariance $V$, and normal-equation solves. Complexity $O(k^3 / 3)$.
   - **LU with Partial Pivoting:** General linear solver & matrix inversion fallback when matrices are non-SPD or near-singular, with singularity pivot threshold $10^{-14} \cdot \|A\|_\infty$. Complexity $O(2k^3 / 3)$.
   - **Householder QR (and Column-Pivoted QR):** Numerically stable OLS solver for AIPW outcome regressions and Abadie-Imbens bias correction (avoids squaring the condition number $\kappa(X)$), plus rank-revealing collinearity pruning for higher-order entropy balancing constraints. Complexity $O(2 N k^2 - \frac{2}{3} k^3)$.
3. **Compensated Summation & Online Moments:** Neumaier-Kahan summation for dot products, log-likelihoods, and influence-function squares at $N = 100{,}000+$; Welford's algorithm for unweighted and weighted variances.
4. **High-Precision Normal Distribution (`stats.rs`):**
   - `erfc(x)` via Cody (1969) rational Chebyshev approximation (max relative error $< 10^{-15}$ across all IEEE-754 `f64`), yielding $\Phi(z) = \tfrac{1}{2}\operatorname{erfc}(-z/\sqrt{2})$ and two-sided $p = \operatorname{erfc}(|z|/\sqrt{2})$.
   - `normal_quantile(p)` via Acklam's rational approximation + 1 Halley refinement step (accuracy $< 10^{-15}$ across $p \in (10^{-300}, 1 - 10^{-16})$) for exact $(1 - \alpha)$ Wald confidence intervals $\hat{\tau} \pm z_{1-\alpha/2}\widehat{\operatorname{SE}}(\hat{\tau})$.
5. **Multi-Core Parallelism:** `std::thread::scope` partitions row-independent reductions ($\tilde{X}^\top W \tilde{X}$, dual entropy Hessian $\tilde{C}^\top W \tilde{C}$, and Mahalanobis/within-arm $k$-NN searches) across `std::thread::available_parallelism()` worker threads with deterministic thread-index merge order so floating-point summation is 100% reproducible across runs.

---

## 9. Parity Tolerance & Verification Contract

| Quantity | Reference Implementation | Parity Target |
| :--- | :--- | :--- |
| Logistic MLE $\hat{\beta}$, model-based $\operatorname{SE}(\hat{\beta})$, $\ell(\hat{\beta})$, $\hat{e}_i$ | R `stats::glm(..., family=binomial())` & Python `statsmodels.Logit` | $< 10^{-9}$ |
| HT & Hajek IPW (ATE, ATT, ATC, ATO) point estimates & M-est / fixed SEs | R `PSweight::PSweight` & `WeightIt` / analytical Python | $< 10^{-9}$ |
| RRZ (1994) AIPW (ATE, ATT, ATC, ATO) point estimates, EIF SEs & M-est SEs | R `AIPW` / analytical `statsmodels` + exact influence functions | $< 10^{-9}$ |
| Hainmueller (2012) Entropy Balancing weights $w^*$, dual $Z^*$, ATT/ATE & SEs | R `ebal::ebalance` (tight tol $10^{-12}$) & `scipy.optimize` dual | $< 10^{-9}$ |
| Abadie & Imbens (2006/2011) $k$-NN matching (simple & bias-corrected) & analytic SEs | R `Matching::Match` & independent Python exact reference | $< 10^{-9}$ |
| Pre/post SMD, variance ratios, weighted KS, Kish ESS | R `cobalt::bal.tab` & independent Python reference | $< 10^{-9}$ |
| Logistic ATO exact covariate balance identity | Algebraic identity $\max_j |\operatorname{SMD}_j^{\text{post,ATO}}|$ | $< 10^{-13}$ |

---

## 10. Academic References

1. **Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994).** Estimation of regression coefficients when some regressors are not always observed. *Journal of the American Statistical Association*, 89(427), 846–866.
2. **Hainmueller, J. (2012).** Entropy balancing for causal effects: A multivariate reweighting method to produce balanced samples in observational studies. *Political Analysis*, 20(1), 25–46.
3. **Abadie, A., & Imbens, G. W. (2006).** Large sample properties of matching estimators for average treatment effects. *Econometrica*, 74(1), 235–267.
4. **Abadie, A., & Imbens, G. W. (2008).** On the failure of the bootstrap for matching estimators. *Econometrica*, 76(6), 1537–1557.
5. **Abadie, A., & Imbens, G. W. (2011).** Bias-corrected matching estimators for average treatment effects. *Journal of Business & Economic Statistics*, 29(1), 1–11.
6. **Abadie, A., & Imbens, G. W. (2016).** Matching on the estimated propensity score. *Econometrica*, 84(2), 781–807.
7. **Li, F., Morgan, K. L., & Zaslavsky, A. M. (2018).** Balancing covariates via propensity score weighting. *Journal of the American Statistical Association*, 113(521), 390–400.
8. **Li, F., & Li, F. (2019).** Propensity score weighting for causal inference with multiple treatments. *Annals of Applied Statistics*, 13(4), 2389–2415; and **Li, F., Thomas, L. E., & Li, F. (2019).** Addressing extreme propensity scores via the overlap weights. *American Journal of Epidemiology*, 188(1), 250–257.
9. **Rosenbaum, P. R., & Rubin, D. B. (1983).** The central role of the propensity score in observational studies for causal effects. *Biometrika*, 70(1), 41–55.
10. **Hirano, K., Imbens, G. W., & Ridder, G. (2003).** Efficient estimation of average treatment effects using the estimated propensity score. *Econometrica*, 71(4), 1161–1189.
11. **Hahn, J. (1998).** On the role of the propensity score in efficient semiparametric estimation of average treatment effects. *Econometrica*, 66(2), 315–331.
12. **Lunceford, J. K., & Davidian, M. (2004).** Stratification and weighting via the propensity score in estimation of causal treatment effects: A comparative study. *Statistics in Medicine*, 23(19), 2937–2960.
13. **Stefanski, L. A., & Boos, D. D. (2002).** The calculus of M-estimation. *The American Statistician*, 56(1), 29–38.
14. **Zhao, Q., & Percival, D. (2017).** Entropy balancing is doubly robust. *Journal of Causal Inference*, 5(1), 20160010.
15. **Crump, R. K., Hotz, V. J., Imbens, G. W., & Mitnik, O. A. (2009).** Dealing with limited overlap in estimation of average treatment effects. *Biometrika*, 96(1), 187–199.
16. **Sant'Anna, P. H. C., & Zhao, J. (2020).** Doubly robust difference-in-differences estimators. *Journal of Econometrics*, 219(1), 101–122.
17. **Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018).** Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
18. **Austin, P. C. (2009).** Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. *Statistics in Medicine*, 28(25), 3083–3107.
19. **Stuart, E. A. (2010).** Matching methods for causal inference: A review and a look forward. *Statistical Science*, 25(1), 1–21.
20. **Kish, L. (1965).** *Survey Sampling*. New York: John Wiley & Sons.
21. **Cody, W. J. (1969).** Rational Chebyshev approximations for the error function. *Mathematics of Computation*, 23(107), 631–637.
