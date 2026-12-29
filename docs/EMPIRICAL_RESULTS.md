# Real Empirical Public-Data Replication Results (`ipw-rs`)

Generated automatically on **2026-12-29 17:28:45Z** by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) invoking the compiled pure-Rust `ipw` CLI binary (`v0.1.0`, `std-only (0 external crates)`, `16` worker threads).

Every number below is computed live from real U.S. federal public-use microdata in `$REAL_DATA_DIR` (zero synthetic substitution, zero imputation, zero hardcoded estimates). Raw public CSVs remain gitignored (`benchmarks/data/*.csv`).

---

## 1. Exact Agency Provenance & Analytic Cohort Inventory

| Cohort | Source Agency | Dataset & Vintage | Raw File & SHA-256 (16-hex) | Raw Rows | Analytic Sample ($N$) | Treated / Control ($N_1$ / $N_0$) | Covariates ($p$) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Study 1A & 1B: Medicare SNF Safety-Net Utilization** | Centers for Medicare & Medicaid Services (CMS) | Medicare Post-Acute Care and Hospice Utilization & Payment Public Use File — Skilled Nursing Facility (SNF) Provider Table (FY 2024) | `cms_hrrp_real.csv` (2,080,213 B, `7f5a905abbe8998c`) | 13,837 (13,784 providers, 52 state, 1 nation) | **9,573** SNFs (51 states/terr.) | 4,875 / 4,698 | 6 (1A), 5 (1B) |
| **Study 2: Census-Tract Poverty & Life Expectancy** | Centers for Disease Control and Prevention (CDC) PLACES & U.S. Census Bureau American Community Survey (ACS 5-Year); CDC National Center for Health Statistics (NCHS), U.S. Small-Area Life Expectancy Estimates Project (USALEEP) | ACS 5-Year (2017-2021) linked to USALEEP (2010-2015, 2010 tracts) | `cdc_places_acs_real.csv` (2,737,007 B, `9cc874311760e74c`) + `cdc_usaleep_real.csv` (1,137,880 B, `9d7b9f308a92b0de`) | 20,000 long (2,693 tracts) + 20,000 tracts | **1,380** tracts (99 counties: AL: 866, AZ: 380, AK: 134) | 691 / 689 | 9 |

---

## 2. Study 1A: High Dual-Eligible Exposure & Standardized Medicare Payment per SNF Stay (CMS FY 2024)

### Empirical Design

- **Population:** Individual Medicare Skilled Nursing Facility (`SNF`) providers (`smry_ctgry == 'PROVIDER'`) with complete positive utilization and payment records ($N = 9,573$ across 51 states/territories; 4,211 providers with CMS cell-suppression missingness excluded without imputation).
- **Treatment ($D_i$):** Safety-net / high dual-eligible exposure indicator $\mathbf{1}\{\text{bene\_dual\_pct} \ge 39.0\%\}$ (exact sample median; IQR `[25.0%, 54.0%]`).
- **Outcome ($Y_i$):** Log geographically standardized Medicare payment per stay, $\ln(\text{tot\_mdcr\_stdzd\_pymt\_amt} / \text{tot\_epsd\_stay\_cnt})$ (raw median `$15,059.08`, IQR `[$13,015.07, $17,626.78]`).
- **Confounders ($X_i$, $p = 6$):** Beneficiary age (`bene_avg_age`), CMS HCC risk score (`bene_avg_risk_scre`), log beneficiary volume (`ln_bene_cnt`), stays per beneficiary (`stays_per_bene`), charge-to-allowed markup ratio (`charge_allowed_ratio`), and log mean length of stay (`ln_avg_los`).
- **Pure-Rust Runtime:** Full 20-estimator `ipw parity` suite (including Mahalanobis 1-NN matching and 4 full balance tables) completed in **`84.00 ms`**.

### Propensity Score Model Diagnostics (`ipw ps` / `ipw parity`)

- Log-likelihood: `-4006.7452` (null: `-6633.8615`) | McFadden $R^2$: **`0.3960`** | ROC AUC: **`0.8890`** | Brier score: `0.1353` | AIC: `8027.49` | BIC: `8077.66` | Newton iterations: `7` ($\|g\|_\infty = 2.04e-10$).

| Parameter | Log-Odds Coef | MLE SE | HC0 SE | z-stat | p-value |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `(Intercept)` | `+12.184099` | `1.031128` | `1.054528` | `+11.816` | `<0.0001` |
| `bene_avg_age` | `-0.331386` | `0.011485` | `0.011519` | `-28.854` | `<0.0001` |
| `bene_avg_risk_scre` | `+0.627775` | `0.063501` | `0.072469` | `+9.886` | `<0.0001` |
| `ln_bene_cnt` | `-1.052087` | `0.043989` | `0.044306` | `-23.917` | `<0.0001` |
| `stays_per_bene` | `+4.794223` | `0.315156` | `0.315626` | `+15.212` | `<0.0001` |
| `charge_allowed_ratio` | `-0.146083` | `0.067779` | `0.087006` | `-2.155` | `0.0311` |
| `ln_avg_los` | `+3.423382` | `0.131803` | `0.134383` | `+25.973` | `<0.0001` |

### Causal Treatment Effect Estimates (Log Standardized Payment per Stay)

| Estimator | Estimand | Estimate | SE (Type) | 95% Wald CI | p-value | ESS (T / C) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| Unadjusted Diff-in-Means (Welch) | Naive | `+0.155403` | `0.004409` (Welch) | `[+0.146760, +0.164045]` | `<0.0001`*** | 4,875.0 / 4,698.0 |
| IPW Hajek (Full Sample) | ATE | `-0.011687` | `0.015976` (M-est) | `[-0.042999, +0.019625]` | `0.4644` | 438.0 / 1,177.0 |
| IPW Horvitz-Thompson (Full Sample) | ATE | `+0.388220` | `0.457651` (M-est) | `[-0.508760, +1.285200]` | `0.3963` | 438.0 / 1,177.0 |
| IPW Hajek (Crump Trim, -3,176) | ATE (Trim) | `+0.001286` | `0.003783` (M-est) | `[-0.006130, +0.008702]` | `0.7339` | 2,075.2 / 2,119.1 |
| IPW Hajek | ATT | `+0.031063` | `0.008552` (M-est) | `[+0.014302, +0.047825]` | `0.0003`*** | 4,875.0 / 365.0 |
| IPW Hajek | ATC | `-0.052190` | `0.023503` (M-est) | `[-0.098256, -0.006125]` | `0.0264`** | 119.4 / 4,698.0 |
| Overlap Weighting (LMZ 2018) | ATO | `+0.000413` | `0.001835` (M-est) | `[-0.003184, +0.004010]` | `0.8220` | 2,573.7 / 2,601.9 |
| Doubly Robust AIPW (RRZ 1994) | ATE | `+0.003405` | `0.004491` (EIF) | `[-0.005397, +0.012207]` | `0.4483` | 438.0 / 1,177.0 |
| Doubly Robust AIPW (5-Fold Cross-Fit) | ATE | `+0.004200` | `0.004779` (EIF-CF) | `[-0.005166, +0.013566]` | `0.3794` | 402.3 / 1,145.9 |
| Doubly Robust AIPW (Crump Trim) | ATE (Trim) | `-0.000632` | `0.002031` (EIF) | `[-0.004613, +0.003350]` | `0.7558` | 2,075.2 / 2,119.1 |
| Doubly Robust AIPW (RRZ 1994) | ATT | `-0.003388` | `0.003582` (EIF) | `[-0.010409, +0.003633]` | `0.3443` | 4,875.0 / 365.0 |
| Doubly Robust AIPW (RRZ 1994) | ATO | `+0.000389` | `0.001841` (EIF) | `[-0.003220, +0.003997]` | `0.8328` | 2,573.7 / 2,601.9 |
| Entropy Balancing (Hainmueller M1) | ATT | `-0.009803` | `0.004330` (ZP M-est) | `[-0.018290, -0.001317]` | `0.0236`** | 4,875.0 / 239.8 |
| Entropy Balancing (Hainmueller M1) | ATE | `-0.000054` | `0.002055` (ZP M-est) | `[-0.004081, +0.003974]` | `0.9792` | 2,443.0 / 1,926.3 |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATT | `-0.006964` | `0.003840` (AI Pop) | `[-0.014490, +0.000562]` | `0.0698`* | — |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATE | `-0.004127` | `0.002871` (AI Pop) | `[-0.009753, +0.001500]` | `0.1506` | — |
| Abadie-Imbens PS 1-NN (Uncorr, AI16) | ATT | `+0.034956` | `0.009328` (AI-2016) | `[+0.016673, +0.053239]` | `0.0002`*** | — |

- **Second-Moment Entropy Balancing (`ATT M2`):** estimate = `-0.014211` (ZP M-est SE `0.004779`, `p = 0.0029`, control ESS `129.0`, KL divergence `1.9984`).
- **Crump et al. (2009) Optimal Overlap Trimming:** Trimmed `3,176` of `9,573` extreme-propensity SNFs (`33.2%`), raising IPW ATE treated/control ESS from `438.0 / 1,177.0` to **`2,075.2 / 2,119.1`** and cutting SE by `76.3%`.

### Covariate Balance Diagnostics & ASCII Love Plot

| Weighting / Matching Method | Pre Max `|SMD|` | Post Max `|SMD|` | Post Mean `|SMD|` | Share `|SMD| < 0.10` | ESS Treated | ESS Control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPW Hajek (ATE) | `1.1958` | `0.1531` | `0.0838` | `83.3%` | `438.0` | `1,177.0` |
| Overlap Weighting (ATO, LMZ 2018) | `1.1958` | `2.17e-15` | `4.83e-16` | `100.0%` | `2,573.7` | `2,601.9` |
| Entropy Balancing (ATT, Moment 1) | `1.0570` | `2.59e-15` | `4.32e-16` | `100.0%` | `4,875.0` | `239.8` |
| Abadie-Imbens Mahalanobis 1-NN (ATT) | `1.0570` | `0.2561` | `0.1471` | `16.7%` | `4,875.0` | `611.0` |

| Covariate | Pre Mean (T / C) | Pre SMD | IPW ATE SMD | ATO SMD | EBal ATT SMD | Mahal 1-NN SMD | Pre KS | ATO KS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bene_avg_age` | `76.967` / `80.822` | `-1.1958` | `-0.0643` | `0.0000` | `0.0000` | `-0.2561` | `0.4722` | `0.0278` |
| `bene_avg_risk_scre` | `3.072` / `2.580` | `+0.8114` | `-0.0761` | `7.33e-16` | `0.0000` | `+0.1651` | `0.3766` | `0.0549` |
| `ln_avg_los` | `3.385` / `3.204` | `+0.7726` | `-0.0883` | `0.0000` | `0.0000` | `+0.1658` | `0.3132` | `0.0610` |
| `ln_bene_cnt` | `4.245` / `4.749` | `-0.7326` | `+0.0661` | `0.0000` | `0.0000` | `-0.1166` | `0.3010` | `0.0574` |
| `stays_per_bene` | `1.269` / `1.205` | `+0.6272` | `+0.0547` | `2.17e-15` | `0.0000` | `+0.1364` | `0.2570` | `0.0125` |
| `charge_allowed_ratio` | `1.080` / `1.241` | `-0.2421` | `+0.1531` | `0.0000` | `-2.59e-15` | `-0.0425` | `0.1496` | `0.0568` |

```text
# ipw balance --method ipw --estimand ate --love-plot
Love Plot (o = Pre |SMD|, * = Post |SMD|, | = 0.10; Max Pre=1.1958, Max Post=0.1531)
bene_avg_age       [  *|                                     o  ] pre=1.1958 post=0.0643
bene_avg_risk_scre [   *                        o               ] pre=0.8114 post=0.0761
ln_avg_los         [   *                      o                 ] pre=0.7726 post=0.0883
ln_bene_cnt        [  *|                     o                  ] pre=0.7326 post=0.0661
stays_per_bene     [  *|                 o                      ] pre=0.6272 post=0.0547
charge_allowed_ratio [   | *  o                                   ] pre=0.2421 post=0.1531

# ipw balance --method ipw --estimand ato --love-plot  (Li, Morgan & Zaslavsky 2018 exact balance)
Love Plot (o = Pre |SMD|, * = Post |SMD|, | = 0.10; Max Pre=1.1958, Max Post=0.0000)
bene_avg_age       [*  |                                     o  ] pre=1.1958 post=0.0000
bene_avg_risk_scre [*  |                        o               ] pre=0.8114 post=0.0000
ln_avg_los         [*  |                      o                 ] pre=0.7726 post=0.0000
ln_bene_cnt        [*  |                     o                  ] pre=0.7326 post=0.0000
stays_per_bene     [*  |                 o                      ] pre=0.6272 post=0.0000
charge_allowed_ratio [*  |    o                                   ] pre=0.2421 post=0.0000
```

**Economic interpretation (Study 1A):** Unadjusted high-dual SNFs appear to receive `+16.81%` higher standardized payment per stay (`+0.1554` log points, $p <0.0001$). However, propensity selection is severe (`ROC AUC = 0.8890`, pre-weighting $\max|\text{SMD}| = 1.1958$): high-dual facilities treat younger, sicker (`bene_avg_risk_scre`), longer-stay patients with higher repeat-stay rates. Once case-mix and length of stay are balanced in the clinical-equipoise overlap population (`ATO`), the standardized payment differential collapses to `+0.000413` (`SE = 0.001835`, $p = 0.8220$) — corroborated by doubly robust `AIPW ATO` (`+0.000389`), `AIPW ATE` (`+0.003405`), 5-fold cross-fitted `AIPW ATE` (`+0.004200`), and Crump-trimmed `AIPW ATE` (`-0.000632`). This confirms that Medicare's prospective SNF payment standardization largely neutralizes raw payment disparities conditional on acuity and stay duration.

---

## 3. Study 1B: Secondary CMS SNF Outcome — Mean Length of Stay (Days per Stay)

Removing `ln_avg_los` from $X_i$ ($p = 5$ pre-LOS confounders) and setting $Y_i = \text{tot\_srvc\_days} / \text{tot\_epsd\_stay\_cnt}$ (raw median `26.99` days, IQR `[22.91, 31.89]`) tests whether high dual-eligible SNFs exhibit systematically longer post-acute stays after controlling for age, HCC risk score, facility volume, repeat stays, and markup (PS ROC AUC `0.8645`, `ipw parity` elapsed `66.68 ms`).

| Estimator | Estimand | Estimate | SE (Type) | 95% Wald CI | p-value | ESS (T / C) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| Unadjusted Diff-in-Means (Welch) | Naive | `+5.109927` | `0.131220` (Welch) | `[+4.852741, +5.367114]` | `<0.0001`*** | 4,875.0 / 4,698.0 |
| IPW Hajek (Full Sample) | ATE | `+4.989901` | `0.403873` (M-est) | `[+4.198325, +5.781478]` | `<0.0001`*** | 739.4 / 909.8 |
| IPW Horvitz-Thompson (Full Sample) | ATE | `+3.992640` | `0.901111` (M-est) | `[+2.226494, +5.758786]` | `<0.0001`*** | 739.4 / 909.8 |
| IPW Hajek (Crump Trim, -2,478) | ATE (Trim) | `+4.947488` | `0.181203` (M-est) | `[+4.592337, +5.302640]` | `<0.0001`*** | 2,389.8 / 2,506.3 |
| IPW Hajek | ATT | `+4.962308` | `0.248560` (M-est) | `[+4.475139, +5.449477]` | `<0.0001`*** | 4,875.0 / 296.6 |
| IPW Hajek | ATC | `+5.025017` | `0.753033` (M-est) | `[+3.549100, +6.500933]` | `<0.0001`*** | 202.7 / 4,698.0 |
| Overlap Weighting (LMZ 2018) | ATO | `+4.958624` | `0.169083` (M-est) | `[+4.627228, +5.290020]` | `<0.0001`*** | 2,821.7 / 2,940.7 |
| Doubly Robust AIPW (RRZ 1994) | ATE | `+5.357098` | `0.248921` (EIF) | `[+4.869221, +5.844974]` | `<0.0001`*** | 739.4 / 909.8 |
| Doubly Robust AIPW (5-Fold Cross-Fit) | ATE | `+5.381224` | `0.269893` (EIF-CF) | `[+4.852244, +5.910205]` | `<0.0001`*** | 406.4 / 825.6 |
| Doubly Robust AIPW (Crump Trim) | ATE (Trim) | `+4.962748` | `0.178262` (EIF) | `[+4.613361, +5.312134]` | `<0.0001`*** | 2,389.8 / 2,506.3 |
| Doubly Robust AIPW (RRZ 1994) | ATT | `+5.041733` | `0.323139` (EIF) | `[+4.408393, +5.675073]` | `<0.0001`*** | 4,875.0 / 296.6 |
| Doubly Robust AIPW (RRZ 1994) | ATO | `+4.987842` | `0.168581` (EIF) | `[+4.657429, +5.318254]` | `<0.0001`*** | 2,821.7 / 2,940.7 |
| Entropy Balancing (Hainmueller M1) | ATT | `+4.804675` | `0.269976` (ZP M-est) | `[+4.275531, +5.333818]` | `<0.0001`*** | 4,875.0 / 386.1 |
| Entropy Balancing (Hainmueller M1) | ATE | `+5.091649` | `0.172036` (ZP M-est) | `[+4.754464, +5.428833]` | `<0.0001`*** | 3,001.5 / 2,114.8 |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATT | `+4.122025` | `0.243124` (AI Pop) | `[+3.645512, +4.598538]` | `<0.0001`*** | — |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATE | `+4.820181` | `0.211229` (AI Pop) | `[+4.406179, +5.234182]` | `<0.0001`*** | — |
| Abadie-Imbens PS 1-NN (Uncorr, AI16) | ATT | `+4.636164` | `0.325513` (AI-2016) | `[+3.998171, +5.274157]` | `<0.0001`*** | — |

**Economic interpretation (Study 1B):** Even after adjusting for observed patient age, risk score, and facility scale, high-dual SNFs exhibit significantly longer stays across every well-balanced estimator: `ATO` estimates **`+4.959` days/stay** (`SE = 0.169`, $p <0.0001$), matching `AIPW ATO` (`+4.988` days), `AIPW ATE` (`+5.357` days), 5-fold cross-fitted `AIPW ATE` (`+5.381` days), `EBal ATT` (`+4.805` days), and Mahalanobis 1-NN `ATT` (`+4.122` days). Together, Studies 1A and 1B show that raw Medicare SNF spending differences in safety-net facilities are driven primarily by longer episode duration rather than higher per-day reimbursement.

---

## 4. Study 2: Neighborhood Poverty & Life Expectancy at Birth (CDC PLACES + ACS + USALEEP)

### Empirical Design

- **Population:** Linked U.S. census tracts with complete 9-measure CDC PLACES / ACS 5-Year (2017–2021) SDOH covariates and CDC NCHS USALEEP (2010–2015) life expectancy at birth ($N = 1,380$ tracts across 99 counties in 3 states: AL: 866, AZ: 380, AK: 134).
- **Treatment ($D_i$):** High-poverty tract indicator $\mathbf{1}\{\text{POV150} \ge 26.3\%\}$ (exact sample median share living below 150% of the federal poverty level; IQR `[16.7%, 37.7%]`).
- **Outcome ($Y_i$):** Census-tract life expectancy at birth in years (`le_birth_yr`; range `[63.6, 89.3]`, median `75.8` years).
- **Confounders ($X_i$, $p = 9$):** Unemployment (`UNEMP`), lack of high school diploma (`NOHSDP`), housing crowding (`CROWD`), housing cost burden (`HCOST`), single-parent households (`SNGPNT`), seniors 65+ (`AGE65`), no broadband (`BROAD`), racial/ethnic minority share (`REMNRTY`), and log tract population (`ln_total_population`).
- **Pure-Rust Runtime:** Full 20-estimator `ipw parity` suite completed in **`16.96 ms`**.

### Propensity Score Model Diagnostics (`ipw ps` / `ipw parity`)

- Log-likelihood: `-473.4860` (null: `-956.5417`) | McFadden $R^2$: **`0.5050`** | ROC AUC: **`0.9266`** | Brier score: `0.1105` | AIC: `966.97` | BIC: `1019.27` | Newton iterations: `8` ($\|g\|_\infty = 7.72e-12$).

| Parameter | Log-Odds Coef | MLE SE | HC0 SE | z-stat | p-value |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `(Intercept)` | `-1.449983` | `1.804963` | `1.849946` | `-0.803` | `0.4218` |
| `UNEMP` | `+0.079383` | `0.021202` | `0.022166` | `+3.744` | `0.0002` |
| `NOHSDP` | `+0.120258` | `0.013837` | `0.014748` | `+8.691` | `<0.0001` |
| `CROWD` | `-0.030622` | `0.021242` | `0.021365` | `-1.442` | `0.1494` |
| `HCOST` | `+0.090291` | `0.010481` | `0.010394` | `+8.615` | `<0.0001` |
| `SNGPNT` | `+0.122792` | `0.022634` | `0.022762` | `+5.425` | `<0.0001` |
| `AGE65` | `-0.012858` | `0.013832` | `0.014107` | `-0.930` | `0.3526` |
| `BROAD` | `+0.110265` | `0.010852` | `0.010982` | `+10.160` | `<0.0001` |
| `REMNRTY` | `+0.002127` | `0.004194` | `0.004215` | `+0.507` | `0.6121` |
| `ln_total_population` | `-0.700463` | `0.207765` | `0.213406` | `-3.371` | `0.0007` |

### Causal Treatment Effect Estimates (Years of Life Expectancy at Birth)

| Estimator | Estimand | Estimate | SE (Type) | 95% Wald CI | p-value | ESS (T / C) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: |
| Unadjusted Diff-in-Means (Welch) | Naive | `-3.786678` | `0.178053` (Welch) | `[-4.135654, -3.437701]` | `<0.0001`*** | 691.0 / 689.0 |
| IPW Hajek (Full Sample) | ATE | `-1.919670` | `0.320461` (M-est) | `[-2.547761, -1.291578]` | `<0.0001`*** | 371.8 / 156.6 |
| IPW Horvitz-Thompson (Full Sample) | ATE | `-10.797614` | `3.957579` (M-est) | `[-18.554326, -3.040902]` | `0.0064`*** | 371.8 / 156.6 |
| IPW Hajek (Crump Trim, -612) | ATE (Trim) | `-1.328420` | `0.313902` (M-est) | `[-1.943656, -0.713183]` | `<0.0001`*** | 235.3 / 236.9 |
| IPW Hajek | ATT | `-1.061885` | `0.468243` (M-est) | `[-1.979625, -0.144145]` | `0.0233`** | 691.0 / 43.7 |
| IPW Hajek | ATC | `-2.400226` | `0.342896` (M-est) | `[-3.072289, -1.728162]` | `<0.0001`*** | 110.2 / 689.0 |
| Overlap Weighting (LMZ 2018) | ATO | `-1.265090` | `0.242835` (M-est) | `[-1.741038, -0.789143]` | `<0.0001`*** | 294.9 / 305.5 |
| Doubly Robust AIPW (RRZ 1994) | ATE | `-1.193805` | `0.256484` (EIF) | `[-1.696504, -0.691107]` | `<0.0001`*** | 371.8 / 156.6 |
| Doubly Robust AIPW (5-Fold Cross-Fit) | ATE | `-1.203594` | `0.322465` (EIF-CF) | `[-1.835614, -0.571573]` | `0.0002`*** | 346.0 / 130.2 |
| Doubly Robust AIPW (Crump Trim) | ATE (Trim) | `-1.437267` | `0.338452` (EIF) | `[-2.100621, -0.773913]` | `<0.0001`*** | 235.3 / 236.9 |
| Doubly Robust AIPW (RRZ 1994) | ATT | `-0.259140` | `0.399989` (EIF) | `[-1.043104, +0.524825]` | `0.5171` | 691.0 / 43.7 |
| Doubly Robust AIPW (RRZ 1994) | ATO | `-1.324959` | `0.251343` (EIF) | `[-1.817582, -0.832337]` | `<0.0001`*** | 294.9 / 305.5 |
| Entropy Balancing (Hainmueller M1) | ATT | `-0.391002` | `0.350609` (ZP M-est) | `[-1.078184, +0.296180]` | `0.2648` | 691.0 / 15.4 |
| Entropy Balancing (Hainmueller M1) | ATE | `-1.206773` | `0.270769` (ZP M-est) | `[-1.737471, -0.676075]` | `<0.0001`*** | 330.7 / 189.3 |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATT | `-0.023157` | `0.279430` (AI Pop) | `[-0.570830, +0.524516]` | `0.9340` | — |
| Abadie-Imbens Mahalanobis 1-NN (BC) | ATE | `-0.925126` | `0.256198` (AI Pop) | `[-1.427265, -0.422988]` | `0.0003`*** | — |
| Abadie-Imbens PS 1-NN (Uncorr, AI16) | ATT | `-1.049783` | `1.020320` (AI-2016) | `[-3.049574, +0.950008]` | `0.3035` | — |

- **Second-Moment Entropy Balancing (`ATT M2`):** `infeasible: entropy balancing infeasible: target moments lie outside source convex hull (max standardized imbalance = 2.805e0)` — demonstrating `ipw-core`'s automatic convex-hull infeasibility guard under extreme positivity pressure.
- **Crump et al. (2009) Optimal Overlap Trimming:** Trimmed `612` of `1,380` poorly-overlapped tracts (`44.3%`), rebalancing IPW ATE ESS from `371.8 / 156.6` to **`235.3 / 236.9`** (lifting control ESS by `+51.2%`) and bringing Crump-trimmed IPW (`-1.3284` yrs) and Crump-trimmed AIPW (`-1.4373` yrs) directly into alignment with Overlap Weighting (`ATO`: `-1.2651` yrs).

### Covariate Balance Diagnostics & ASCII Love Plot

| Weighting / Matching Method | Pre Max `|SMD|` | Post Max `|SMD|` | Post Mean `|SMD|` | Share `|SMD| < 0.10` | ESS Treated | ESS Control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| IPW Hajek (ATE) | `1.2740` | `0.4126` | `0.2659` | `0.0%` | `371.8` | `156.6` |
| Overlap Weighting (ATO, LMZ 2018) | `1.2740` | `1.93e-16` | `3.10e-17` | `100.0%` | `294.9` | `305.5` |
| Entropy Balancing (ATT, Moment 1) | `1.1001` | `3.67e-15` | `6.05e-16` | `100.0%` | `691.0` | `15.4` |
| Abadie-Imbens Mahalanobis 1-NN (ATT) | `1.1001` | `0.5510` | `0.3521` | `11.1%` | `691.0` | `142.8` |

| Covariate | Pre Mean (T / C) | Pre SMD | IPW ATE SMD | ATO SMD | EBal ATT SMD | Mahal 1-NN SMD | Pre KS | ATO KS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BROAD` | `26.992` / `12.807` | `+1.2740` | `+0.4126` | `0.0000` | `5.29e-16` | `+0.5510` | `0.5188` | `0.0671` |
| `NOHSDP` | `19.210` / `9.294` | `+1.2641` | `+0.3943` | `0.0000` | `0.0000` | `+0.5306` | `0.5071` | `0.0682` |
| `REMNRTY` | `59.780` / `31.875` | `+1.0991` | `+0.2979` | `0.0000` | `0.0000` | `+0.4826` | `0.4553` | `0.0459` |
| `HCOST` | `30.195` / `21.365` | `+0.8629` | `+0.2344` | `0.0000` | `2.99e-16` | `+0.3851` | `0.3537` | `0.0454` |
| `SNGPNT` | `9.845` / `5.359` | `+0.8567` | `+0.2996` | `0.0000` | `2.76e-16` | `+0.3952` | `0.3799` | `0.0736` |
| `UNEMP` | `8.395` / `4.763` | `+0.7898` | `+0.1961` | `1.93e-16` | `0.0000` | `+0.3670` | `0.3349` | `0.0523` |
| `ln_total_population` | `8.035` / `8.266` | `-0.5124` | `-0.1354` | `0.0000` | `3.67e-15` | `-0.2059` | `0.2258` | `0.0585` |
| `CROWD` | `4.803` / `2.562` | `+0.4318` | `+0.2260` | `-8.56e-17` | `-1.37e-16` | `+0.1670` | `0.1682` | `0.1106` |
| `AGE65` | `16.019` / `17.884` | `-0.2471` | `-0.1964` | `0.0000` | `5.40e-16` | `-0.0848` | `0.0870` | `0.0636` |

```text
# ipw balance --method ipw --estimand ate --love-plot
Love Plot (o = Pre |SMD|, * = Post |SMD|, | = 0.10; Max Pre=1.2740, Max Post=0.4126)
BROAD              [   |         *                           o  ] pre=1.2740 post=0.4126
NOHSDP             [   |         *                           o  ] pre=1.2641 post=0.3943
REMNRTY            [   |      *                        o        ] pre=1.0991 post=0.2979
HCOST              [   |    *                   o               ] pre=0.8629 post=0.2344
SNGPNT             [   |      *                 o               ] pre=0.8567 post=0.2996
UNEMP              [   |  *                  o                  ] pre=0.7898 post=0.1961
ln_total_population [   |*           o                           ] pre=0.5124 post=0.1354
CROWD              [   |   *      o                             ] pre=0.4318 post=0.2260
AGE65              [   |  * o                                   ] pre=0.2471 post=0.1964

# ipw balance --method ipw --estimand ato --love-plot  (Li, Morgan & Zaslavsky 2018 exact balance)
Love Plot (o = Pre |SMD|, * = Post |SMD|, | = 0.10; Max Pre=1.2740, Max Post=0.0000)
BROAD              [*  |                                     o  ] pre=1.2740 post=0.0000
NOHSDP             [*  |                                     o  ] pre=1.2641 post=0.0000
REMNRTY            [*  |                               o        ] pre=1.0991 post=0.0000
HCOST              [*  |                        o               ] pre=0.8629 post=0.0000
SNGPNT             [*  |                        o               ] pre=0.8567 post=0.0000
UNEMP              [*  |                     o                  ] pre=0.7898 post=0.0000
ln_total_population [*  |            o                           ] pre=0.5124 post=0.0000
CROWD              [*  |          o                             ] pre=0.4318 post=0.0000
AGE65              [*  |    o                                   ] pre=0.2471 post=0.0000
```

**Economic interpretation (Study 2):** Unadjusted high-poverty tracts experience **`-3.79` years** lower life expectancy at birth (`SE = 0.18` yrs). Because socioeconomic deprivation clusters spatially (`ROC AUC = 0.9266`, pre-weighting $\max|\text{SMD}| = 1.2740$), untrimmed IPW suffers severe positivity stress (IPW ATE leaves $\max|\text{SMD}| = 0.4126$; IPW ATT control ESS collapses to `43.7`, and first-moment EBal ATT control ESS collapses to `15.4`, with second-moment EBal strictly infeasible). In contrast, **Overlap Weighting (`ATO`)** and **Crump-trimmed AIPW** preserve strong effective sample sizes (`ATO ESS = 294.9 / 305.5`, $\max|\text{SMD}| = 1.93e-16$) and converge tightly on a **`-1.27` to `-1.32` year** life-expectancy penalty associated with high tract poverty conditional on the remaining eight SDOH confounders.

---

## 5. Reproducibility Command

```bash
# Build pure-Rust release binary and regenerate all tables + this document from $REAL_DATA_DIR:
cargo build --release --bin ipw
python3 examples/real_data_analysis.py
```
