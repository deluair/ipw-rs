//! Pure-std special functions, numerically stable transforms, and Wald inference summaries.
//!
//! Includes branch-stable logistic sigmoid/softplus, log-sum-exp, high-precision
//! complementary error function `erfc` (Cody 1969, max rel error < 1e-15), standard
//! normal CDF/PDF and inverse quantile (Acklam + Halley refinement), bivariate normal CDF,
//! Lanczos log-gamma, regularized incomplete gamma/beta ($\chi^2$, Student-$t$, $F$ CDFs
//! and inverse quantiles), tie-exact ROC AUC, and Kish ESS.

use crate::error::{IpwError, Result};
use crate::linalg::{f64_to_sortable_u64, radix_sort_u64_pairs, NeumaierAccumulator};

/// Standard Wald inference summary for a scalar causal parameter or regression coefficient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceSummary {
    /// Point estimate $\hat{\theta}$.
    pub estimate: f64,
    /// Standard error $\widehat{\operatorname{SE}}(\hat{\theta})$.
    pub std_error: f64,
    /// Asymptotic Wald $z$-statistic $\hat{\theta} / \widehat{\operatorname{SE}}(\hat{\theta})$.
    pub z_stat: f64,
    /// Two-sided normal $p$-value $2(1 - \Phi(|z|))$.
    pub p_value: f64,
    /// Lower endpoint of $(1 - \alpha)$ Wald confidence interval.
    pub ci_lower: f64,
    /// Upper endpoint of $(1 - \alpha)$ Wald confidence interval.
    pub ci_upper: f64,
    /// Nominal two-sided significance level $\alpha$ (e.g., `0.05` for 95% CI).
    pub alpha: f64,
}

impl InferenceSummary {
    /// Construct a Wald inference summary from a point estimate, standard error, and level `alpha`.
    pub fn from_estimate_se(estimate: f64, std_error: f64, alpha: f64) -> Result<Self> {
        if !estimate.is_finite() || !std_error.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "InferenceSummary::from_estimate_se".to_string(),
                index: None,
            });
        }
        if std_error < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "std_error".to_string(),
                detail: format!("must be non-negative, got {std_error}"),
            });
        }
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(IpwError::InvalidParameter {
                name: "alpha".to_string(),
                detail: format!("must lie strictly in (0, 1), got {alpha}"),
            });
        }
        let z_crit = normal_quantile(1.0 - 0.5 * alpha)?;
        let (z_stat, p_value) = if std_error > 0.0 {
            let z = estimate / std_error;
            (z, normal_two_sided_p(z))
        } else if estimate == 0.0 {
            (0.0, 1.0)
        } else {
            (estimate.signum() * f64::INFINITY, 0.0)
        };
        Ok(Self {
            estimate,
            std_error,
            z_stat,
            p_value,
            ci_lower: estimate - z_crit * std_error,
            ci_upper: estimate + z_crit * std_error,
            alpha,
        })
    }
}

/// Overflow-free logistic sigmoid $\sigma(\eta) = 1 / (1 + e^{-\eta})$.
pub fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Overflow-free softplus $\log(1 + e^\eta)$.
pub fn log1p_exp(eta: f64) -> f64 {
    if eta >= 0.0 {
        eta + (-eta).exp().ln_1p()
    } else {
        eta.exp().ln_1p()
    }
}

/// Logit transform $\ln(p / (1 - p))$ for $p \in (0, 1)$.
pub fn logit(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "p".to_string(),
            detail: format!("logit requires p strictly in (0, 1), got {p}"),
        });
    }
    Ok((p / (1.0 - p)).ln())
}

/// Numerically stable $\log \sum_i \exp(u_i)$.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(IpwError::EmptyInput {
            context: "stats::log_sum_exp".to_string(),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_nan() {
            return Err(IpwError::NonFiniteValue {
                context: "stats::log_sum_exp".to_string(),
                index: Some(idx),
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Ok(max_val);
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &v in values {
        let e = (v - max_val).exp();
        let t = sum + e;
        if sum.abs() >= e.abs() {
            comp += (sum - t) + e;
        } else {
            comp += (e - t) + sum;
        }
        sum = t;
    }
    Ok(max_val + (sum + comp).ln())
}

/// Complementary error function $\operatorname{erfc}(x)$ to IEEE-754 `f64` precision
/// via Cody (1969, *Mathematics of Computation* 23(107): 631–637) rational Chebyshev
/// approximation (max relative error $< 10^{-15}$ across all IEEE-754 `f64`).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    const THRESH: f64 = 0.46875;
    const SQRPI: f64 = 0.564_189_583_547_756_3; // 1 / sqrt(pi)

    // Rational Chebyshev coefficients for |x| <= 0.46875 (erf(x)).
    const A: [f64; 5] = [
        3.161_123_743_870_565_6,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_02e2,
        3.209_377_589_138_469_5e3,
        1.857_777_061_846_031_5e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_171e3,
    ];

    // Rational Chebyshev coefficients for 0.46875 < |x| <= 4.0 (erfc(|x|)).
    const C: [f64; 9] = [
        5.641_884_969_886_701e-1,
        8.883_149_794_388_375,
        6.611_919_063_714_163e1,
        2.986_351_381_974_001e2,
        8.819_522_212_417_69e2,
        1.712_047_612_634_070_6e3,
        2.051_078_377_826_071_5e3,
        1.230_339_354_797_997_3e3,
        2.153_115_354_744_038_5e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_125e2,
        5.371_811_018_620_099e2,
        1.621_389_574_566_690_2e3,
        3.290_799_235_733_459_6e3,
        4.362_619_090_143_247e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_4e3,
    ];

    // Rational Chebyshev coefficients for |x| > 4.0 (erfc(|x|)).
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5,
        5.279_051_029_514_285e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_692e-3,
    ];

    let y = x.abs();
    if y <= THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_x = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_x;
    }

    let result = if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else if y > 27.3 {
        0.0
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (SQRPI - res) / y;
        let y_trunc = (y * 16.0).trunc() / 16.0;
        let del = (y - y_trunc) * (y + y_trunc);
        (-y_trunc * y_trunc).exp() * (-del).exp() * res
    };

    if x < 0.0 {
        2.0 - result
    } else {
        result
    }
}

/// Standard normal probability density function $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$.
pub fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function $\Phi(z) = \frac{1}{2}\operatorname{erfc}(-z/\sqrt{2})$.
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// Two-sided standard normal $p$-value $2(1 - \Phi(|z|)) = \operatorname{erfc}(|z| / \sqrt{2})$.
pub fn normal_two_sided_p(z: f64) -> f64 {
    erfc(z.abs() * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Inverse standard normal CDF $\Phi^{-1}(p)$ for $p \in (0, 1)$.
///
/// Combines Acklam's rational approximation with one full-precision Halley
/// refinement step, achieving relative accuracy $< 10^{-15}$.
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "p".to_string(),
            detail: format!("normal_quantile requires p in (0, 1), got {p}"),
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step using cancellation-free tail error.
    let err = if p <= 0.5 {
        0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2) - p
    } else {
        (1.0 - p) - 0.5 * erfc(x * std::f64::consts::FRAC_1_SQRT_2)
    };
    let pdf = normal_pdf(x);
    if pdf > 0.0 {
        let u = err / pdf;
        let denom = 1.0 + 0.5 * x * u;
        if denom.abs() > 0.0 && denom.is_finite() {
            x -= u / denom;
        }
    }
    Ok(x)
}

/// Natural logarithm of the Gamma function $\ln \Gamma(z)$ for $z > 0$ via Lanczos
/// approximation ($g = 7$, 9 terms; accuracy $< 10^{-14}$).
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "z".to_string(),
            detail: format!("ln_gamma requires z > 0, got {z}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = z - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (x + i as f64);
    }
    let t = x + 7.5;
    Ok(0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln())
}

/// Lower regularized incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt$.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "regularized_gamma_p".to_string(),
            detail: format!("requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lga = ln_gamma(a)?;
    if x < a + 1.0 {
        // Series representation.
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..500 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        Ok((sum * (-x + a * x.ln() - lga).exp()).clamp(0.0, 1.0))
    } else {
        // Modified Lentz continued fraction for Q(a, x) = 1 - P(a, x).
        let fpmin = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = ((-x + a * x.ln() - lga).exp() * h).clamp(0.0, 1.0);
        Ok((1.0 - q).clamp(0.0, 1.0))
    }
}

/// Chi-squared CDF $F_{\chi^2_k}(x) = P(k/2, x/2)$ for $k > 0$, $x \ge 0$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 || !x.is_finite() {
        return Err(IpwError::InvalidParameter {
            name: "chi2_cdf".to_string(),
            detail: format!("invalid df={df} or x={x}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Regularized incomplete beta function $I_x(a, b)$ via Lentz continued fraction.
pub fn regularized_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 || !x.is_finite() {
        return Err(IpwError::InvalidParameter {
            name: "regularized_beta".to_string(),
            detail: format!("invalid parameters x={x}, a={a}, b={b}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();

    let cf = |xx: f64, aa: f64, bb: f64| -> f64 {
        let fpmin = 1e-300;
        let qab = aa + bb;
        let qap = aa + 1.0;
        let qam = aa - 1.0;
        let mut c = 1.0;
        let mut d = 1.0 - qab * xx / qap;
        if d.abs() < fpmin {
            d = fpmin;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=500 {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let aa_even = mf * (bb - mf) * xx / ((qam + m2) * (aa + m2));
            d = 1.0 + aa_even * d;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = 1.0 + aa_even / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            h *= d * c;

            let aa_odd = -(aa + mf) * (qab + mf) * xx / ((aa + m2) * (qap + m2));
            d = 1.0 + aa_odd * d;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = 1.0 + aa_odd / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        h
    };

    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * cf(x, a, b) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * cf(1.0 - x, b, a) / b).clamp(0.0, 1.0))
    }
}

/// Student-$t$ CDF with `df > 0` degrees of freedom.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "student_t_cdf".to_string(),
            detail: format!("invalid t={t}, df={df}"),
        });
    }
    let x = df / (df + t * t);
    let ib = regularized_beta(x, 0.5 * df, 0.5)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Snedecor-$F$ cumulative distribution function $F_{d_1, d_2}(x)$ for $x \ge 0$, $d_1, d_2 > 0$.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "f_cdf".to_string(),
            detail: format!("invalid x={x}, df1={df1}, df2={df2}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let u = (df1 * x) / (df1 * x + df2);
    regularized_beta(u, 0.5 * df1, 0.5 * df2)
}

/// Bracketed Newton-bisection solver for monotone continuous CDF inversion to $< 10^{-13}$ precision.
fn invert_monotone_cdf<C, D>(
    p: f64,
    mut lo: f64,
    mut hi: f64,
    mut x: f64,
    cdf_fn: C,
    pdf_fn: D,
) -> Result<f64>
where
    C: Fn(f64) -> Result<f64>,
    D: Fn(f64) -> f64,
{
    x = x.clamp(lo, hi);
    for _ in 0..80 {
        let fx = cdf_fn(x)? - p;
        if fx.abs() <= 1e-14 {
            break;
        }
        if fx < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let pdf = pdf_fn(x);
        let cand = if pdf > 0.0 && pdf.is_finite() {
            x - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-14 * (1.0 + x.abs()) {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Inverse $\chi^2$ quantile $F_{\chi^2_k}^{-1}(p)$ for $p \in (0, 1)$, $k > 0$.
pub fn chi2_quantile(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "chi2_quantile".to_string(),
            detail: format!("requires p in (0, 1) and df > 0, got p={p}, df={df}"),
        });
    }
    let z = normal_quantile(p)?;
    // Wilson-Hilferty initializer.
    let h = 2.0 / (9.0 * df);
    let wh_base = 1.0 - h + z * h.sqrt();
    let x0 = if wh_base > 0.05 {
        df * wh_base * wh_base * wh_base
    } else {
        (df * p).max(1e-12)
    };
    let lg_half = ln_gamma(0.5 * df)?;
    let mut hi = (x0 * 4.0 + df + 40.0).max(10.0);
    for _ in 0..100 {
        if chi2_cdf(hi, df)? >= p || hi > 1e100 {
            break;
        }
        hi *= 2.0;
    }
    invert_monotone_cdf(
        p,
        0.0,
        hi,
        x0,
        |val| chi2_cdf(val, df),
        |val| {
            if val <= 0.0 {
                0.0
            } else {
                ((0.5 * df - 1.0) * val.ln()
                    - 0.5 * val
                    - 0.5 * df * std::f64::consts::LN_2
                    - lg_half)
                    .exp()
            }
        },
    )
}

/// Inverse Student-$t$ quantile $F_{t_\nu}^{-1}(p)$ for $p \in (0, 1)$, $\nu > 0$.
pub fn student_t_quantile(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "student_t_quantile".to_string(),
            detail: format!("requires p in (0, 1) and df > 0, got p={p}, df={df}"),
        });
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    if (df - 1.0).abs() <= 1e-15 {
        return Ok((std::f64::consts::PI * (p - 0.5)).tan());
    }
    let tail_p = if p > 0.5 { p } else { 1.0 - p };
    let z = normal_quantile(tail_p)?;
    let x0 = z + (z * z * z + z) / (4.0 * df);
    let log_norm =
        ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * std::f64::consts::PI).ln();
    let mut hi = (x0 * 2.0 + 10.0).max(4.0);
    for _ in 0..100 {
        if student_t_cdf(hi, df)? >= tail_p || hi > 1e100 {
            break;
        }
        hi *= 2.0;
    }
    let pos_q = invert_monotone_cdf(
        tail_p,
        0.0,
        hi,
        x0,
        |val| student_t_cdf(val, df),
        |val| (log_norm - 0.5 * (df + 1.0) * (1.0 + val * val / df).ln()).exp(),
    )?;
    Ok(if p > 0.5 { pos_q } else { -pos_q })
}

/// Inverse Snedecor-$F$ quantile $F_{d_1, d_2}^{-1}(p)$ for $p \in (0, 1)$, $d_1, d_2 > 0$.
pub fn f_quantile(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite()
        || p <= 0.0
        || p >= 1.0
        || !df1.is_finite()
        || df1 <= 0.0
        || !df2.is_finite()
        || df2 <= 0.0
    {
        return Err(IpwError::InvalidParameter {
            name: "f_quantile".to_string(),
            detail: format!(
                "requires p in (0, 1) and df1, df2 > 0, got p={p}, df1={df1}, df2={df2}"
            ),
        });
    }
    // Invert regularized_beta(u, df1/2, df2/2) = p for u in (0, 1), then x = (df2 * u) / (df1 * (1 - u)).
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let u0 = (a / (a + b)).clamp(1e-8, 1.0 - 1e-8);
    let log_beta_ab = ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?;
    let u = invert_monotone_cdf(
        p,
        0.0,
        1.0,
        u0,
        |val| regularized_beta(val, a, b),
        |val| {
            if val <= 0.0 || val >= 1.0 {
                0.0
            } else {
                ((a - 1.0) * val.ln() + (b - 1.0) * (1.0 - val).ln() - log_beta_ab).exp()
            }
        },
    )?;
    Ok((df2 * u) / (df1 * (1.0 - u).max(f64::MIN_POSITIVE)))
}

/// Standard bivariate normal CDF $\Phi_2(h, k; \rho) = \Pr(Z_1 \le h, Z_2 \le k)$
/// via 20-point Gauss-Legendre integration of Genz (2004, *Statistics and Computing*)
/// transformed representation (accuracy $< 10^{-14}$ across all $\rho \in [-1, 1]$).
pub fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> Result<f64> {
    if !h.is_finite() || !k.is_finite() || !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(IpwError::InvalidParameter {
            name: "bivariate_normal_cdf".to_string(),
            detail: format!("requires finite h, k and rho in [-1, 1], got ({h}, {k}, {rho})"),
        });
    }
    if rho == 0.0 {
        return Ok(normal_cdf(h) * normal_cdf(k));
    }
    if (rho - 1.0).abs() <= 1e-15 {
        return Ok(normal_cdf(h.min(k)));
    }
    if (rho + 1.0).abs() <= 1e-15 {
        return Ok((normal_cdf(h) + normal_cdf(k) - 1.0).max(0.0));
    }

    // 10 positive abscissae and weights for 20-point Gauss-Legendre quadrature on [-1, 1].
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_34,
        0.227_785_851_141_645_07,
        0.373_706_088_715_419_55,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_75,
        0.142_096_109_318_382_04,
        0.131_688_638_449_176_65,
        0.118_194_531_961_518_41,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_06,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_118,
    ];

    if rho.abs() <= 0.925 {
        // Sheppard-Genz identity: Phi_2(h, k; rho) = Phi(h) Phi(k) + (1 / (2*pi)) int_0^{asin(rho)} exp(-(h^2 + k^2 - 2 h k sin theta)/(2 cos^2 theta)) d theta.
        let theta_max = rho.asin();
        let half = 0.5 * theta_max;
        let hk = h * k;
        let h2_plus_k2 = h * h + k * k;
        let mut integral = 0.0_f64;
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let theta = half * (1.0 + sign * xi);
                let s = theta.sin();
                let c2 = (1.0 - s * s).max(1e-30);
                let arg = -(h2_plus_k2 - 2.0 * hk * s) / (2.0 * c2);
                integral += wi * arg.exp();
            }
        }
        let val = normal_cdf(h) * normal_cdf(k) + (half * integral) / (2.0 * std::f64::consts::PI);
        return Ok(val.clamp(0.0, 1.0));
    }

    // High |rho| > 0.925: Genz (2004, Section 2.4) boundary-layer transformation.
    if rho < 0.0 {
        let flipped = bivariate_normal_cdf(h, -k, -rho)?;
        return Ok((normal_cdf(h) - flipped).clamp(0.0, 1.0));
    }

    // rho > 0.925: integrate over s = cos(theta) in [0, a_s] where a_s = sqrt((1 - rho)(1 + rho)).
    let a_s = ((1.0 - rho) * (1.0 + rho)).sqrt();
    let d = (h - k).abs();
    let d2 = d * d;
    let hk = h * k;

    // Leading analytic integral:
    //   int_0^{a_s} exp(-d^2/(2 s^2) - hk/2) ds
    //   = a_s * exp(-0.5*(d^2/a_s^2 + hk)) - d * sqrt(pi/2) * exp(-hk/2) * erfc(d / (sqrt(2)*a_s)).
    // Note that d^2/(2 a_s^2) + hk/2 >= (h^2 + k^2)/4 >= 0 always, preventing overflow.
    let lead_term = if d == 0.0 {
        a_s * (-0.5 * hk).exp()
    } else {
        let arg = -0.5 * (d2 / (a_s * a_s) + hk);
        let t1 = if arg > -745.0 { a_s * arg.exp() } else { 0.0 };
        let u = d * std::f64::consts::FRAC_1_SQRT_2 / a_s;
        // Evaluate exp(-hk/2) * erfc(u) stably even when -hk/2 is large positive.
        let t2 = if -0.5 * hk < 500.0 {
            d * (0.5 * std::f64::consts::PI).sqrt() * (-0.5 * hk).exp() * erfc(u)
        } else if u > 20.0 {
            // Asymptotic expansion: exp(-hk/2) * erfc(u) = exp(-hk/2 - u^2) / (sqrt(pi)*u) * (1 - 1/(2 u^2) + 3/(4 u^4))
            if arg > -745.0 {
                let u2 = u * u;
                let asym = 1.0 - 0.5 / u2 + 0.75 / (u2 * u2);
                d * std::f64::consts::FRAC_1_SQRT_2 * arg.exp() * asym / u
            } else {
                0.0
            }
        } else {
            0.0
        };
        t1 - t2
    };

    // Smooth residual integral over 2 Gauss-Legendre subintervals [0, split] and [split, a_s]
    // for < 1e-14 accuracy near the essential singularity s -> 0+.
    let split = 0.25 * a_s;
    let panels = [(0.0_f64, split), (split, a_s)];
    let mut residual_int = 0.0_f64;
    for &(lo, hi) in &panels {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        let mut p_sum = 0.0_f64;
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for &sign in &[-1.0_f64, 1.0_f64] {
                let s = mid + half * sign * xi;
                let s2 = s * s;
                let rt = (1.0 - s2).sqrt();
                let base_exp = -0.5 * d2 / s2;
                let e1 = base_exp - hk / (1.0 + rt);
                let e2 = base_exp - 0.5 * hk;
                let v1 = if e1 > -745.0 { e1.exp() / rt } else { 0.0 };
                let v2 = if e2 > -745.0 { e2.exp() } else { 0.0 };
                p_sum += wi * (v1 - v2);
            }
        }
        residual_int += half * p_sum;
    }

    let tail = (lead_term + residual_int) / (2.0 * std::f64::consts::PI);
    Ok((normal_cdf(h.min(k)) - tail).clamp(0.0, 1.0))
}

/// Compute exact Mann-Whitney / ROC AUC concordance statistic with mid-rank tie handling.
pub fn roc_auc(d: &[u8], scores: &[f64]) -> Result<f64> {
    let n = d.len();
    if n == 0 {
        return Err(IpwError::EmptyInput {
            context: "stats::roc_auc".to_string(),
        });
    }
    if scores.len() != n {
        return Err(IpwError::DimensionMismatch {
            expected: n,
            actual: scores.len(),
            context: "stats::roc_auc".to_string(),
        });
    }
    let mut pairs: Vec<(u64, u64)> = Vec::with_capacity(n);
    let mut n1 = 0usize;
    for i in 0..n {
        let di = d[i];
        if di > 1 {
            return Err(IpwError::InvalidTreatment {
                detail: format!("stats::roc_auc non-binary treatment {di} at index {i}"),
            });
        }
        let s = scores[i];
        if !s.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "stats::roc_auc scores".to_string(),
                index: Some(i),
            });
        }
        if di == 1 {
            n1 += 1;
        }
        pairs.push((f64_to_sortable_u64(s), di as u64));
    }
    let n0 = n - n1;
    if n1 == 0 || n0 == 0 {
        return Err(IpwError::InvalidTreatment {
            detail: format!("stats::roc_auc needs both arms populated; got N1={n1}, N0={n0}"),
        });
    }

    let mut radix_scratch = Vec::new();
    radix_sort_u64_pairs(&mut pairs, &mut radix_scratch);

    let mut rank_acc = NeumaierAccumulator::new();
    let mut i = 0usize;
    while i < n {
        let val = pairs[i].0;
        let mut j = i + 1;
        while j < n && pairs[j].0 == val {
            j += 1;
        }
        // 1-based mid-rank for tie group [i, j).
        let mid_rank = 0.5 * ((i + 1) as f64 + j as f64);
        let mut n1_group = 0usize;
        for &(_, di) in &pairs[i..j] {
            if di == 1 {
                n1_group += 1;
            }
        }
        if n1_group > 0 {
            rank_acc.add((n1_group as f64) * mid_rank);
        }
        i = j;
    }

    let sum_ranks = rank_acc.finish();
    let n1f = n1 as f64;
    let n0f = n0 as f64;
    let auc = (sum_ranks - 0.5 * n1f * (n1f + 1.0)) / (n1f * n0f);
    Ok(auc.clamp(0.0, 1.0))
}

/// Kish (1965) effective sample size $\left(\sum_i w_i\right)^2 / \sum_i w_i^2$.
///
/// Scales weights internally by $\max_i w_i$ to prevent IEEE-754 overflow/underflow
/// on extreme weight magnitudes.
pub fn kish_ess(weights: &[f64]) -> Result<f64> {
    if weights.is_empty() {
        return Err(IpwError::EmptyInput {
            context: "stats::kish_ess".to_string(),
        });
    }
    let mut w_max = 0.0_f64;
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(IpwError::NonFiniteValue {
                context: "stats::kish_ess".to_string(),
                index: Some(idx),
            });
        }
        if w < 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "weights".to_string(),
                detail: format!("negative weight {w} at index {idx}"),
            });
        }
        if w > w_max {
            w_max = w;
        }
    }
    if w_max <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "weight sum is zero in Kish ESS".to_string(),
        });
    }
    let inv_max = 1.0 / w_max;
    let mut sum_w = 0.0_f64;
    let mut comp_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    let mut comp_w2 = 0.0_f64;
    for &w_raw in weights {
        let w = w_raw * inv_max;
        let tw = sum_w + w;
        if sum_w.abs() >= w.abs() {
            comp_w += (sum_w - tw) + w;
        } else {
            comp_w += (w - tw) + sum_w;
        }
        sum_w = tw;

        let w2 = w * w;
        let tw2 = sum_w2 + w2;
        if sum_w2.abs() >= w2.abs() {
            comp_w2 += (sum_w2 - tw2) + w2;
        } else {
            comp_w2 += (w2 - tw2) + sum_w2;
        }
        sum_w2 = tw2;
    }
    let sw = sum_w + comp_w;
    let sw2 = sum_w2 + comp_w2;
    if sw <= 0.0 || sw2 <= 0.0 {
        return Err(IpwError::PositivityViolation {
            detail: "weight sum is zero in Kish ESS".to_string(),
        });
    }
    Ok((sw * sw) / sw2)
}
