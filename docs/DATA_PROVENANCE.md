# Empirical Data Provenance

This document records the exact agency provenance, schemas, row counts, and empirical cohort definitions for the public health datasets available in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`), verified directly against the local files on 2026-12-28.

Raw CSV files exceeding 500 KB are never committed to Git (`benchmarks/data/*.csv` is gitignored). Reproducible benchmark pipelines read directly from `$REAL_DATA_DIR` or generate deterministic synthetic cohorts via `ipw_core::rng`.

## 1. CMS Medicare Post-Acute Care & Provider Utilization Cohort (`cms_hrrp_real.csv`)

- **Source Agency:** Centers for Medicare & Medicaid Services (CMS), Medicare Post-Acute Care and Hospice Utilization & Payment Public Use File (FY 2024).
- **Local File:** `$REAL_DATA_DIR/cms_hrrp_real.csv` (2,080,213 bytes).
- **Verified Row Count:** 13,837 data rows (13,838 lines including header):
  - `smry_ctgry = PROVIDER`: 13,784 Skilled Nursing Facility (`SNF`) providers.
  - `smry_ctgry = STATE`: 52 state/territory aggregates (excluded from provider-level causal analysis).
  - `smry_ctgry = NATION`: 1 national aggregate (excluded from provider-level causal analysis).
- **Schema (20 columns):**
  `data_year`, `year_type`, `smry_ctgry`, `srvc_ctgry`, `prvdr_id`, `prvdr_name`, `prvdr_city`, `state`, `prvdr_zip`, `bene_dstnct_cnt`, `tot_epsd_stay_cnt`, `tot_srvc_days`, `tot_chrg_amt`, `tot_alowd_amt`, `tot_mdcr_pymt_amt`, `tot_mdcr_stdzd_pymt_amt`, `bene_dual_pct`, `bene_rrl_pct`, `bene_avg_age`, `bene_avg_risk_scre`.
- **Empirical Causal Design (Observational Health Cohort):**
  - **Unit of Analysis:** Individual Medicare SNF providers (`smry_ctgry == "PROVIDER"`) with complete numeric records.
  - **Treatment ($D_i \in \{0, 1\}$):** Safety-net / high dual-eligible exposure indicator (e.g., $\mathbf{1}\{\text{bene\_dual\_pct} \ge \text{median}\}$ or $\mathbf{1}\{\text{bene\_dual\_pct} \ge 40\}$).
  - **Outcome ($Y_i$):** Log standardized Medicare payment per stay $\ln(\text{tot\_mdcr\_stdzd\_pymt\_amt} / \text{tot\_epsd\_stay\_cnt})$ or mean length of stay ($\text{tot\_srvc\_days} / \text{tot\_epsd\_stay\_cnt}$).
  - **Confounders ($X_i$):** Patient case-mix (`bene_avg_age`, `bene_avg_risk_scre`), facility volume (`ln(bene_dstnct_cnt)`, `ln(tot_epsd_stay_cnt)`), stays per beneficiary (`tot_epsd_stay_cnt / bene_dstnct_cnt`), charge-to-allowed markup ratio (`tot_chrg_amt / tot_alowd_amt`), and rural share indicator (`bene_rrl_pct`).

## 2. CDC PLACES / ACS Census-Tract SDOH Cohort (`cdc_places_acs_real.csv`)

- **Source Agency:** Centers for Disease Control and Prevention (CDC) PLACES & U.S. Census Bureau American Community Survey (ACS 5-Year Estimates, 2017–2021).
- **Local File:** `$REAL_DATA_DIR/cdc_places_acs_real.csv` (2,737,007 bytes).
- **Verified Row Count:** 20,000 long-format rows covering **2,693 unique U.S. census tracts** across 9 Social Determinants of Health (SDOH) measures:
  - `CROWD` (2,366 rows): Crowding among housing units.
  - `HCOST` (2,211 rows): Housing cost burden.
  - `SNGPNT` (2,210 rows): Single-parent households.
  - `AGE65` (2,208 rows): Persons aged 65 years and older.
  - `BROAD` (2,206 rows): No broadband internet subscription.
  - `REMNRTY` (2,206 rows): Racial or ethnic minority status.
  - `UNEMP` (2,200 rows): Unemployment among persons aged 16+.
  - `POV150` (2,197 rows): Persons living below 150% of the federal poverty level.
  - `NOHSDP` (2,196 rows): No high school diploma among adults aged 25+.
- **Schema (12 columns):**
  `acs_period`, `state_abbr`, `state_desc`, `county_name`, `county_fips`, `tract_fips`, `measure_id`, `measure_name`, `short_question_text`, `data_value`, `moe`, `total_population`.
- **Empirical Pivot & Linkage:** Pivoting `measure_id` to wide tract-level covariates yields a complete multi-covariate tract panel (`POV150`, `UNEMP`, `NOHSDP`, `CROWD`, `HCOST`, `SNGPNT`, `AGE65`, `BROAD`, `REMNRTY`, `ln(total_population)`), which can also be joined on 11-digit `tract_fips` to CDC USALEEP tract-level life expectancy (`cdc_usaleep_real.csv`, 20,000 tracts, `le_birth_yr` and `se_le_birth_yr`, 2010–2015 vintage) where tract FIPS overlap exists.

## 3. CDC USALEEP Census-Tract Life Expectancy (`cdc_usaleep_real.csv`)

- **Source Agency:** CDC National Center for Health Statistics (NCHS), U.S. Small-Area Life Expectancy Estimates Project (USALEEP, 2010–2015).
- **Local File:** `$REAL_DATA_DIR/cdc_usaleep_real.csv` (1,137,880 bytes).
- **Verified Row Count:** 20,000 census-tract records.
- **Schema (9 columns):**
  `tract_fips_10`, `state_fips`, `county_fips_10`, `tract_code_10`, `le_birth_yr`, `se_le_birth_yr`, `abridged_lt_flag`, `usaleep_period`, `tract_vintage`.

## 4. Deterministic Parity & Scale Benchmark Datasets

Alongside the empirical CMS/CDC cohorts above, `ipw-core` includes a deterministic pure-Rust data-generating process (DGP) seeded via `Xoshiro256PlusPlus` for:
1. **Cross-Language Parity Benchmark ($N = 2{,}000$, $p = 8\text{--}15$):** Used for exact `1e-9` numerical parity verification against R (`stats::glm`, `WeightIt`, `PSweight`, `ebal`, `Matching`, `cobalt`) and Python (`statsmodels`, `scipy`).
2. **High-Scale Performance Benchmark ($N = 100{,}000$, $p = 15$):** Mimics national census-tract (~70,000–100,000 U.S. tracts) and hospital-cohort observational panels with realistic nonlinear confounding, heterogeneous treatment effects, and moderate propensity-score overlap.
