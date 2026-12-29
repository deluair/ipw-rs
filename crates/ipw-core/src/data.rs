//! Core observational data structures and target causal estimand definitions.

use std::thread;

use crate::error::{IpwError, Result};
use crate::linalg::{worker_count, Matrix};

/// Target causal estimand in the weighted average treatment effect (WATE) class.
///
/// See Li, Morgan & Zaslavsky (2018, *JASA*) for the unified tilting-function
/// representation $h(x)$ across ATE, ATT, ATC, and ATO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Estimand {
    /// Average Treatment Effect: $\mathbb{E}[Y(1) - Y(0)]$ ($h(x) = 1$).
    Ate,
    /// Average Treatment Effect on the Treated: $\mathbb{E}[Y(1) - Y(0) \mid D = 1]$ ($h(x) = e(x)$).
    Att,
    /// Average Treatment Effect on the Controls: $\mathbb{E}[Y(1) - Y(0) \mid D = 0]$ ($h(x) = 1 - e(x)$).
    Atc,
    /// Average Treatment Effect for the Overlap Population:
    /// $\mathbb{E}[e(X)(1 - e(X))(Y(1) - Y(0))] / \mathbb{E}[e(X)(1 - e(X))]$.
    Ato,
}

impl Estimand {
    /// Canonical lowercase label for CLI flags and JSON output.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ate => "ate",
            Self::Att => "att",
            Self::Atc => "atc",
            Self::Ato => "ato",
        }
    }
}

/// Validated cross-sectional observational dataset $(Y, D, X)$ with optional base weights.
///
/// Guarantees upon construction:
/// - $N \ge 4$, $N_1 \ge 2$, $N_0 \ge 2$, and $p \ge 1$.
/// - All outcome values $Y_i$, covariate values $X_{ij}$, and optional base weights $q_i$ are finite.
/// - All treatment values $D_i \in \{0, 1\}$.
/// - Optional base weights satisfy $q_i > 0$.
#[derive(Debug, Clone)]
pub struct ObservationalData {
    /// Outcome vector $Y \in \mathbb{R}^N$.
    y: Vec<f64>,
    /// Binary treatment vector $D \in \{0, 1\}^N$.
    d: Vec<u8>,
    /// Covariate matrix $X \in \mathbb{R}^{N \times p}$ (row-major).
    x: Matrix,
    /// Human-readable names for the $p$ columns of $X$.
    feature_names: Vec<String>,
    /// Optional strictly positive base / sampling weights $q \in \mathbb{R}_{>0}^N$.
    base_weights: Option<Vec<f64>>,
    /// Count of treated units $N_1 = \sum_i D_i$.
    n_treated: usize,
    /// Count of control units $N_0 = \sum_i (1 - D_i)$.
    n_control: usize,
}

impl ObservationalData {
    /// Construct and validate an observational dataset.
    pub fn new(
        y: Vec<f64>,
        d: Vec<u8>,
        x: Matrix,
        feature_names: Option<Vec<String>>,
        base_weights: Option<Vec<f64>>,
    ) -> Result<Self> {
        let n = y.len();
        if n == 0 {
            return Err(IpwError::EmptyInput {
                context: "ObservationalData::y".to_string(),
            });
        }
        if d.len() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: d.len(),
                context: "ObservationalData::d".to_string(),
            });
        }
        if x.nrows() != n {
            return Err(IpwError::DimensionMismatch {
                expected: n,
                actual: x.nrows(),
                context: "ObservationalData::x.nrows".to_string(),
            });
        }
        let p = x.ncols();
        if p == 0 {
            return Err(IpwError::EmptyInput {
                context: "ObservationalData::x.ncols".to_string(),
            });
        }

        for (i, &val) in y.iter().enumerate() {
            if !val.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "ObservationalData::y".to_string(),
                    index: Some(i),
                });
            }
        }
        for (i, &val) in x.as_slice().iter().enumerate() {
            if !val.is_finite() {
                return Err(IpwError::NonFiniteValue {
                    context: "ObservationalData::x".to_string(),
                    index: Some(i),
                });
            }
        }

        let mut n_treated = 0usize;
        for (i, &di) in d.iter().enumerate() {
            match di {
                0 => {}
                1 => n_treated += 1,
                other => {
                    return Err(IpwError::InvalidTreatment {
                        detail: format!("entry {i} has non-binary value {other}; expected 0 or 1"),
                    });
                }
            }
        }
        let n_control = n - n_treated;
        if n_treated < 2 || n_control < 2 {
            return Err(IpwError::InvalidTreatment {
                detail: format!(
                    "need at least 2 treated and 2 control units; got N1={n_treated}, N0={n_control}"
                ),
            });
        }

        let names = match feature_names {
            Some(v) => {
                if v.len() != p {
                    return Err(IpwError::DimensionMismatch {
                        expected: p,
                        actual: v.len(),
                        context: "ObservationalData::feature_names".to_string(),
                    });
                }
                v
            }
            None => (0..p).map(|j| format!("x{}", j + 1)).collect(),
        };

        if let Some(ref w) = base_weights {
            if w.len() != n {
                return Err(IpwError::DimensionMismatch {
                    expected: n,
                    actual: w.len(),
                    context: "ObservationalData::base_weights".to_string(),
                });
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(IpwError::NonFiniteValue {
                        context: "ObservationalData::base_weights".to_string(),
                        index: Some(i),
                    });
                }
                if wi <= 0.0 {
                    return Err(IpwError::InvalidParameter {
                        name: "base_weights".to_string(),
                        detail: format!("weight at index {i} must be strictly positive, got {wi}"),
                    });
                }
            }
        }

        Ok(Self {
            y,
            d,
            x,
            feature_names: names,
            base_weights,
            n_treated,
            n_control,
        })
    }

    /// Number of observations $N$.
    pub fn n_obs(&self) -> usize {
        self.y.len()
    }

    /// Number of covariates $p$.
    pub fn n_features(&self) -> usize {
        self.x.ncols()
    }

    /// Number of treated units $N_1$.
    pub fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// Number of control units $N_0$.
    pub fn n_control(&self) -> usize {
        self.n_control
    }

    /// Sample treatment prevalence $\hat{p} = N_1 / N$.
    pub fn treatment_rate(&self) -> f64 {
        self.n_treated as f64 / self.y.len() as f64
    }

    /// Outcome slice $Y$.
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// Binary treatment slice $D \in \{0, 1\}^N$.
    pub fn d(&self) -> &[u8] {
        &self.d
    }

    /// Covariate matrix $X \in \mathbb{R}^{N \times p}$.
    pub fn x(&self) -> &Matrix {
        &self.x
    }

    /// Covariate names of length $p$.
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }

    /// Optional strictly positive base weights.
    pub fn base_weights(&self) -> Option<&[f64]> {
        self.base_weights.as_deref()
    }

    /// Build design matrix $\tilde{X} \in \mathbb{R}^{N \times k}$, prepending a leading
    /// intercept column of ones when `include_intercept` is `true`.
    pub fn design_matrix(&self, include_intercept: bool) -> Result<Matrix> {
        if !include_intercept {
            return Ok(self.x.clone());
        }
        let n = self.n_obs();
        let p = self.n_features();
        let k = p + 1;
        let x_src = self.x.as_slice();
        let mut data = vec![0.0_f64; n * k];
        let n_threads = worker_count(n, 8192);
        if n_threads == 1 {
            for i in 0..n {
                let dst = &mut data[i * k..(i + 1) * k];
                dst[0] = 1.0;
                dst[1..k].copy_from_slice(&x_src[i * p..(i + 1) * p]);
            }
        } else {
            let chunk = n.div_ceil(n_threads);
            thread::scope(|s| {
                let mut rest = data.as_mut_slice();
                let mut start = 0usize;
                while start < n && !rest.is_empty() {
                    let take = chunk.min(n - start);
                    let (dst_slab, tail) = rest.split_at_mut(take * k);
                    rest = tail;
                    let src_slab = &x_src[start * p..(start + take) * p];
                    s.spawn(move || {
                        for r in 0..take {
                            let dst = &mut dst_slab[r * k..(r + 1) * k];
                            dst[0] = 1.0;
                            dst[1..k].copy_from_slice(&src_slab[r * p..(r + 1) * p]);
                        }
                    });
                    start += take;
                }
            });
        }
        Matrix::from_vec(n, k, data)
    }

    /// Parameter names corresponding to [`Self::design_matrix`].
    pub fn design_names(&self, include_intercept: bool) -> Vec<String> {
        if !include_intercept {
            return self.feature_names.clone();
        }
        let mut names = Vec::with_capacity(self.feature_names.len() + 1);
        names.push("(Intercept)".to_string());
        names.extend(self.feature_names.iter().cloned());
        names
    }

    /// Extract a validated subset of observations by row indices.
    pub fn subset(&self, indices: &[usize]) -> Result<Self> {
        let n_obs = self.n_obs();
        for &idx in indices {
            if idx >= n_obs {
                return Err(IpwError::DimensionMismatch {
                    expected: n_obs,
                    actual: idx,
                    context: "ObservationalData::subset index out of bounds".to_string(),
                });
            }
        }
        self.subset_trusted(indices)
    }

    /// Fast internal subset skipping redundant `is_finite` scans on already-validated data.
    pub(crate) fn subset_trusted(&self, indices: &[usize]) -> Result<Self> {
        let n_sub = indices.len();
        if n_sub == 0 {
            return Err(IpwError::EmptyInput {
                context: "ObservationalData::subset".to_string(),
            });
        }
        let p = self.n_features();
        let x_src = self.x.as_slice();
        let mut y_sub = Vec::with_capacity(n_sub);
        let mut d_sub = Vec::with_capacity(n_sub);
        let mut x_data = Vec::with_capacity(n_sub * p);
        let mut w_sub = self
            .base_weights
            .as_ref()
            .map(|_| Vec::with_capacity(n_sub));
        let mut n_treated = 0usize;

        for &idx in indices {
            y_sub.push(self.y[idx]);
            let di = self.d[idx];
            if di == 1 {
                n_treated += 1;
            }
            d_sub.push(di);
            x_data.extend_from_slice(&x_src[idx * p..(idx + 1) * p]);
            if let (Some(src), Some(dst)) = (self.base_weights.as_ref(), w_sub.as_mut()) {
                dst.push(src[idx]);
            }
        }
        let n_control = n_sub - n_treated;
        if n_treated < 2 || n_control < 2 {
            return Err(IpwError::InvalidTreatment {
                detail: format!(
                    "need at least 2 treated and 2 control units; got N1={n_treated}, N0={n_control}"
                ),
            });
        }
        let x_sub = Matrix::from_vec(n_sub, p, x_data)?;
        Ok(Self {
            y: y_sub,
            d: d_sub,
            x: x_sub,
            feature_names: self.feature_names.clone(),
            base_weights: w_sub,
            n_treated,
            n_control,
        })
    }

    /// Refill a pre-allocated `dst` [`ObservationalData`] of identical `(n_obs, n_features)`
    /// shape in-place from `indices` with zero heap allocations (used inside bootstrap loops).
    pub(crate) fn fill_subset_into(&self, indices: &[usize], dst: &mut Self) -> Result<()> {
        let n_sub = indices.len();
        let p = self.n_features();
        if dst.y.len() != n_sub || dst.x.nrows() != n_sub || dst.x.ncols() != p {
            *dst = self.subset_trusted(indices)?;
            return Ok(());
        }
        let x_src = self.x.as_slice();
        let x_dst = dst.x.as_mut_slice();
        let mut n_treated = 0usize;
        for (pos, &idx) in indices.iter().enumerate() {
            dst.y[pos] = self.y[idx];
            let di = self.d[idx];
            if di == 1 {
                n_treated += 1;
            }
            dst.d[pos] = di;
            x_dst[pos * p..(pos + 1) * p].copy_from_slice(&x_src[idx * p..(idx + 1) * p]);
        }
        if let (Some(src_w), Some(dst_w)) = (self.base_weights.as_ref(), dst.base_weights.as_mut())
        {
            for (pos, &idx) in indices.iter().enumerate() {
                dst_w[pos] = src_w[idx];
            }
        }
        let n_control = n_sub - n_treated;
        if n_treated < 2 || n_control < 2 {
            return Err(IpwError::InvalidTreatment {
                detail: format!(
                    "need at least 2 treated and 2 control units; got N1={n_treated}, N0={n_control}"
                ),
            });
        }
        dst.n_treated = n_treated;
        dst.n_control = n_control;
        Ok(())
    }

    /// Copy `src_d` into this dataset's treatment buffer and return `&mut [u8]` for in-place
    /// Fisher-Yates permutation with zero heap allocations (preserves `n_treated` and `n_control`).
    pub(crate) fn reset_treatment_for_permutation(&mut self, src_d: &[u8]) -> &mut [u8] {
        self.d.copy_from_slice(src_d);
        &mut self.d
    }
}
