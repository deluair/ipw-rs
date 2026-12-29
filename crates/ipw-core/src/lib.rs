//! # `ipw-core`: Causal Health Econometrics in Pure Base Rust
//!
//! Zero-dependency (`std`-only), strict IEEE-754 `f64` library implementing core
//! observational causal inference estimators and diagnostics:
//!
//! - [`propensity`]: Logistic propensity score MLE with exact analytic Hessian,
//!   Armijo line search, Huber-White & model-based inference, ROC AUC, and Crump (2009) trimming.
//! - [`ipw`]: Horvitz-Thompson and Hajek IPW for ATE, ATT, ATC, and ATO overlap weights
//!   (Li, Morgan & Zaslavsky, 2018) with exact stacked M-estimation sandwich standard errors.
//! - [`aipw`]: Robins, Rotnitzky & Zhao (1994) Doubly Robust Augmented IPW with exact
//!   semiparametric efficient influence function (EIF) SEs, misspecification-robust
//!   M-estimation SEs, and optional stratified $K$-fold cross-fitting.
//! - [`ebal`]: Hainmueller (2012) Entropy Balancing exact unconstrained dual Newton-Raphson
//!   solver with column standardization, collinearity pruning, and Zhao & Percival (2017) SEs.
//! - [`matching`]: Abadie & Imbens (2006, 2011, 2016) bias-corrected Mahalanobis and
//!   propensity-score $k$-NN matching with exact tie handling and analytic variance.
//! - [`balance`]: Pre/post Standardized Mean Difference (SMD), variance ratio,
//!   weighted two-sample Kolmogorov-Smirnov, Kish ESS, and Love-plot diagnostics.
//! - [`inference`]: Cluster-robust influence-function SEs, wild multiplier & stratified
//!   pairs bootstrap, and Fisher randomization / permutation tests.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod aipw;
pub mod balance;
pub mod data;
pub mod ebal;
pub mod error;
pub mod inference;
pub mod io;
pub mod ipw;
pub mod linalg;
pub mod matching;
pub mod propensity;
pub mod rng;
pub mod stats;

pub use aipw::{
    estimate_aipw, estimate_aipw_from_propensity, estimate_aipw_from_propensity_cached, AipwConfig,
    AipwEstimate, AipwOutcomeCache, OutcomeModelFit, OutcomeModelSpec,
};
pub use balance::{
    compute_balance, compute_balance_batch, format_love_plot_ascii, BalanceConfig,
    BalanceDiagnostics, CovariateBalanceRow, SmdDenominator,
};
pub use data::{Estimand, ObservationalData};
pub use ebal::{
    estimate_entropy_balance, solve_entropy_dual, DualSolveResult, EntropyBalanceConfig,
    EntropyBalanceEstimate, MomentOrder,
};
pub use error::{IpwError, Result};
pub use inference::{
    bootstrap_aipw, bootstrap_entropy_balance, bootstrap_ipw, cluster_inference_from_influence,
    cluster_se_from_influence, multiplier_bootstrap_influence, permutation_test_aipw,
    permutation_test_ipw, BootstrapSummary, PermutationSummary,
};
pub use io::{stream_observational_csv, CsvTable, JsonValue, StreamingCsvReader};
pub use ipw::{
    compute_ipw_weights, estimate_ipw, estimate_ipw_from_propensity, IpwConfig, IpwEstimate,
    IpwNormalization, IpwWeights,
};
pub use linalg::{num_threads, set_num_threads, BfgsResult, CsrMatrix, Matrix};
pub use matching::{
    estimate_matching, estimate_matching_from_propensity, BiasAdjustWeighting, DistanceMetric,
    MatchingConfig, MatchingEstimate,
};
pub use propensity::{
    cluster_covariance_logistic, crump_optimal_threshold, fit_logistic_raw,
    fit_propensity_logistic, predict_logistic, trim_to_overlap_subsample, LogisticConfig,
    PropensityModel, TrimPolicy,
};
pub use rng::{
    generate_synthetic_cohort, stratified_kfold_indices, SyntheticCohort, SyntheticDgpConfig,
    Xoshiro256PlusPlus, Xoshiro256StarStar,
};
pub use stats::InferenceSummary;
