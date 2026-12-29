//! Pure-std deterministic PRNGs (`Xoshiro256StarStar` and `Xoshiro256PlusPlus`),
//! distribution samplers (Normal, Gamma, Beta, Dirichlet, Student-$t$, Bernoulli),
//! bootstrap index samplers, stratified cross-fitting fold splitting, and synthetic
//! health-econometrics DGP generation.

use crate::data::ObservationalData;
use crate::error::{IpwError, Result};
use crate::linalg::{neumaier_sum, Matrix};
use crate::stats::sigmoid;

/// Deterministic 256-bit `Xoshiro256++` pseudo-random number generator (Blackman & Vigna, 2021).
///
/// Seeded via `SplitMix64` to guarantee full entropy from any 64-bit integer seed.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    state: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Initialize from a 64-bit seed expanded via `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut s = seed;
        let mut next_splitmix = || -> u64 {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let state = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        Self { state }
    }

    /// Generate the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Draw a uniform floating-point value in $[0, 1)$ with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Draw an independent standard normal $N(0, 1)$ variate via Box-Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        while u1 <= f64::MIN_POSITIVE {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Draw a $\operatorname{Gamma}(\alpha, \theta)$ variate (shape $\alpha > 0$, scale $\theta > 0$)
    /// via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "gamma".to_string(),
                detail: format!("requires shape > 0 and scale > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g1 = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= f64::MIN_POSITIVE {
                u = self.next_f64();
            }
            return Ok(scale * g1 * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u > 0.0 && u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Draw a $\operatorname{Beta}(\alpha, \beta)$ variate ($\alpha > 0, \beta > 0$).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let sum = x + y;
        if sum == 0.0 {
            return Ok(alpha / (alpha + beta));
        }
        Ok(x / sum)
    }

    /// Draw a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "df".to_string(),
                detail: format!("Student-t requires df > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    /// Draw an independent $N(\mu, \sigma^2)$ variate ($\sigma \ge 0$).
    pub fn next_normal(&mut self, mean: f64, sd: f64) -> Result<f64> {
        if !mean.is_finite() || !sd.is_finite() || sd < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "normal".to_string(),
                detail: format!("requires finite mean and sd >= 0, got ({mean}, {sd})"),
            });
        }
        Ok(mean + sd * self.next_standard_normal())
    }

    /// Draw a Bernoulli variate in `{0, 1}` with success probability $p \in [0, 1]$.
    pub fn next_bernoulli(&mut self, p: f64) -> Result<u8> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(IpwError::InvalidParameter {
                name: "p".to_string(),
                detail: format!("Bernoulli requires p in [0, 1], got {p}"),
            });
        }
        Ok(if self.next_f64() < p { 1 } else { 0 })
    }

    /// Draw a $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_m)$ probability simplex vector ($\alpha_j > 0$).
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(IpwError::EmptyInput {
                context: "rng::next_dirichlet".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        for &a in alphas {
            draws.push(self.next_gamma(a, 1.0)?);
        }
        let total = neumaier_sum(&draws);
        if total <= 0.0 || !total.is_finite() {
            let unif = 1.0 / (alphas.len() as f64);
            return Ok(vec![unif; alphas.len()]);
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }

    /// Sample `n` indices uniformly with replacement from `0..n` for nonparametric bootstrap.
    pub fn bootstrap_indices(&mut self, n: usize) -> Vec<usize> {
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push((self.next_u64() as usize) % n);
        }
        out
    }
}

/// Deterministic 256-bit `Xoshiro256**` pseudo-random number generator (Blackman & Vigna, 2021).
///
/// All-purpose 64-bit PRNG seeded via `SplitMix64` for reproducible Monte Carlo,
/// nonparametric/multiplier bootstrap, randomization inference, and PSA.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    state: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Initialize from a 64-bit seed expanded via `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut s = seed;
        let mut next_splitmix = || -> u64 {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let state = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        Self { state }
    }

    /// Generate the next 64-bit unsigned integer via the `**` scrambler.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Draw a uniform floating-point value in $[0, 1)$ with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Draw an independent standard normal $N(0, 1)$ variate via Box-Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        while u1 <= f64::MIN_POSITIVE {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Draw an independent $N(\mu, \sigma^2)$ variate ($\sigma \ge 0$).
    pub fn next_normal(&mut self, mean: f64, sd: f64) -> Result<f64> {
        if !mean.is_finite() || !sd.is_finite() || sd < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "normal".to_string(),
                detail: format!("requires finite mean and sd >= 0, got ({mean}, {sd})"),
            });
        }
        Ok(mean + sd * self.next_standard_normal())
    }

    /// Draw a $\operatorname{Gamma}(\alpha, \theta)$ variate (shape $\alpha > 0$, scale $\theta > 0$)
    /// via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "gamma".to_string(),
                detail: format!("requires shape > 0 and scale > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g1 = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= f64::MIN_POSITIVE {
                u = self.next_f64();
            }
            return Ok(scale * g1 * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u > 0.0 && u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Draw a $\operatorname{Beta}(\alpha, \beta)$ variate ($\alpha > 0, \beta > 0$).
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let sum = x + y;
        if sum == 0.0 {
            return Ok(alpha / (alpha + beta));
        }
        Ok(x / sum)
    }

    /// Draw a $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_m)$ probability simplex vector ($\alpha_j > 0$).
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(IpwError::EmptyInput {
                context: "rng::Xoshiro256StarStar::next_dirichlet".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        for &a in alphas {
            draws.push(self.next_gamma(a, 1.0)?);
        }
        let total = neumaier_sum(&draws);
        if total <= 0.0 || !total.is_finite() {
            let unif = 1.0 / (alphas.len() as f64);
            return Ok(vec![unif; alphas.len()]);
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }

    /// Draw a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "df".to_string(),
                detail: format!("Student-t requires df > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Draw a Bernoulli variate in `{0, 1}` with success probability $p \in [0, 1]$.
    pub fn next_bernoulli(&mut self, p: f64) -> Result<u8> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(IpwError::InvalidParameter {
                name: "p".to_string(),
                detail: format!("Bernoulli requires p in [0, 1], got {p}"),
            });
        }
        Ok(if self.next_f64() < p { 1 } else { 0 })
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    /// Sample `n` indices uniformly with replacement from `0..n`.
    pub fn bootstrap_indices(&mut self, n: usize) -> Vec<usize> {
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push((self.next_u64() as usize) % n);
        }
        out
    }
}

/// Configuration for the deterministic observational causal DGP used in parity
/// ($N = 2{,}000$) and high-scale ($N = 100{,}000$) benchmarks.
#[derive(Debug, Clone)]
pub struct SyntheticDgpConfig {
    /// Sample size $N$.
    pub n_obs: usize,
    /// Number of covariates $p$.
    pub n_features: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Baseline constant treatment effect component.
    pub base_treatment_effect: f64,
    /// Strength of treatment-effect heterogeneity across covariates.
    pub heterogeneity_scale: f64,
    /// Outcome noise standard deviation $\sigma_\varepsilon$.
    pub noise_sd: f64,
    /// Propensity score log-odds slope magnitude (controls overlap sharpness).
    pub confounding_scale: f64,
}

impl Default for SyntheticDgpConfig {
    fn default() -> Self {
        Self {
            n_obs: 2_000,
            n_features: 10,
            seed: 20_261_228,
            base_treatment_effect: 2.5,
            heterogeneity_scale: 0.4,
            noise_sd: 1.0,
            confounding_scale: 0.5,
        }
    }
}

/// Generated synthetic observational cohort paired with oracle truth values.
#[derive(Debug, Clone)]
pub struct SyntheticCohort {
    /// Validated observational dataset $(Y, D, X)$.
    pub data: ObservationalData,
    /// Oracle propensity scores $e^*(x_i) \in (0, 1)$.
    pub true_propensity: Vec<f64>,
    /// Oracle sample ATE $\frac{1}{N}\sum_i (Y_i(1) - Y_i(0))$.
    pub oracle_sate: f64,
    /// Oracle sample ATT $\frac{1}{N_1}\sum_{i: D_i=1} (Y_i(1) - Y_i(0))$.
    pub oracle_satt: f64,
    /// Oracle sample ATO $\frac{\sum_i e_i^*(1-e_i^*)(Y_i(1) - Y_i(0))}{\sum_i e_i^*(1-e_i^*)}$.
    pub oracle_sato: f64,
}

/// Generate a deterministic synthetic health-econometrics observational cohort.
///
/// Produces AR(1)-correlated continuous and binary confounders, a well-overlapping
/// logistic treatment assignment mechanism, and linear + heterogeneous potential
/// outcomes with exact oracle SATE, SATT, and SATO truth values.
pub fn generate_synthetic_cohort(config: &SyntheticDgpConfig) -> Result<SyntheticCohort> {
    if config.n_obs < 10 {
        return Err(IpwError::InvalidParameter {
            name: "n_obs".to_string(),
            detail: format!("must be at least 10, got {}", config.n_obs),
        });
    }
    if config.n_features == 0 {
        return Err(IpwError::InvalidParameter {
            name: "n_features".to_string(),
            detail: "must be at least 1".to_string(),
        });
    }
    if !config.base_treatment_effect.is_finite()
        || !config.heterogeneity_scale.is_finite()
        || !config.noise_sd.is_finite()
        || config.noise_sd < 0.0
        || !config.confounding_scale.is_finite()
    {
        return Err(IpwError::InvalidParameter {
            name: "SyntheticDgpConfig".to_string(),
            detail: "all numeric parameters must be finite and noise_sd >= 0".to_string(),
        });
    }

    let n = config.n_obs;
    let p = config.n_features;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);

    let rho = 0.35_f64;
    let innov_sd = (1.0 - rho * rho).sqrt();
    let inv_sqrt_p = 1.0 / (p as f64).sqrt();

    let mut ps_slopes = Vec::with_capacity(p);
    let mut out_slopes = Vec::with_capacity(p);
    for j in 0..p {
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        ps_slopes.push(
            config.confounding_scale * sign * (1.2 / ((j + 1) as f64).sqrt()) * inv_sqrt_p * 2.0,
        );
        out_slopes.push(0.8 * sign / (1.0 + 0.25 * (j as f64)));
    }

    let mut x_data = Vec::with_capacity(n * p);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut true_propensity = Vec::with_capacity(n);
    let mut ite_all = Vec::with_capacity(n);
    let mut ite_treated = Vec::new();
    let mut h_ite = Vec::with_capacity(n);
    let mut h_vals = Vec::with_capacity(n);
    let mut z_row = vec![0.0_f64; p];

    for _ in 0..n {
        let mut prev = 0.0_f64;
        for (j, z_slot) in z_row.iter_mut().enumerate().take(p) {
            let eps = rng.next_standard_normal();
            let z = if j == 0 {
                eps
            } else {
                rho * prev + innov_sd * eps
            };
            prev = z;
            // Include binary indicator covariates on every 4th column starting at index 3.
            let xval = if j >= 3 && j % 4 == 3 {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                z
            };
            *z_slot = xval;
            x_data.push(xval);
        }

        let mut eta = -0.15_f64;
        let mut mu0 = 1.5_f64;
        for j in 0..p {
            eta += ps_slopes[j] * z_row[j];
            mu0 += out_slopes[j] * z_row[j];
        }
        let e_star = sigmoid(eta);
        true_propensity.push(e_star);

        let treated = if rng.next_f64() < e_star { 1u8 } else { 0u8 };
        d.push(treated);

        let het = if p >= 2 {
            z_row[0] - 0.5 * z_row[1]
        } else {
            z_row[0]
        };
        let tau_i = config.base_treatment_effect + config.heterogeneity_scale * het;
        let eps0 = config.noise_sd * rng.next_standard_normal();
        let eps1 = config.noise_sd * rng.next_standard_normal();
        let y0 = mu0 + eps0;
        let y1 = mu0 + tau_i + eps1;
        let yi = if treated == 1 { y1 } else { y0 };
        y.push(yi);

        let diff = y1 - y0;
        ite_all.push(diff);
        if treated == 1 {
            ite_treated.push(diff);
        }
        let h_i = e_star * (1.0 - e_star);
        h_vals.push(h_i);
        h_ite.push(h_i * diff);
    }

    let x = Matrix::from_vec(n, p, x_data)?;
    let data = ObservationalData::new(y, d, x, None, None)?;
    let oracle_sate = neumaier_sum(&ite_all) / (n as f64);
    let oracle_satt = neumaier_sum(&ite_treated) / (ite_treated.len() as f64);
    let oracle_sato = neumaier_sum(&h_ite) / neumaier_sum(&h_vals);

    Ok(SyntheticCohort {
        data,
        true_propensity,
        oracle_sate,
        oracle_satt,
        oracle_sato,
    })
}

/// Partition observations into `n_folds` deterministic treatment-stratified cross-fitting folds.
///
/// Returns a vector of length $N$ containing fold assignments in `0..n_folds`.
pub fn stratified_kfold_indices(d: &[u8], n_folds: usize, seed: u64) -> Result<Vec<usize>> {
    let n = d.len();
    if n == 0 {
        return Err(IpwError::EmptyInput {
            context: "rng::stratified_kfold_indices".to_string(),
        });
    }
    if n_folds < 2 {
        return Err(IpwError::InvalidParameter {
            name: "n_folds".to_string(),
            detail: format!("must be at least 2, got {n_folds}"),
        });
    }

    let mut treated = Vec::new();
    let mut control = Vec::new();
    for (idx, &di) in d.iter().enumerate() {
        match di {
            0 => control.push(idx),
            1 => treated.push(idx),
            other => {
                return Err(IpwError::InvalidTreatment {
                    detail: format!("non-binary treatment {other} at index {idx}"),
                });
            }
        }
    }
    if treated.len() < n_folds || control.len() < n_folds {
        return Err(IpwError::InvalidParameter {
            name: "n_folds".to_string(),
            detail: format!(
                "n_folds={n_folds} exceeds arm count (N1={}, N0={})",
                treated.len(),
                control.len()
            ),
        });
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    rng.shuffle(&mut treated);
    rng.shuffle(&mut control);

    let mut folds = vec![0usize; n];
    for (pos, &idx) in treated.iter().enumerate() {
        folds[idx] = pos % n_folds;
    }
    for (pos, &idx) in control.iter().enumerate() {
        folds[idx] = pos % n_folds;
    }
    Ok(folds)
}
