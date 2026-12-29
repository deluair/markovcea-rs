//! Zero-dependency deterministic PRNGs (`SplitMix64`, `Xoshiro256PlusPlus`, `Xoshiro256StarStar`),
//! special functions (`erfc`, `ln_gamma`, `ln_beta`, incomplete gamma/beta, bivariate normal CDF),
//! statistical CDF/quantiles (`Normal`, `Gamma`, `Beta`, `Chi2`, `Student-t`, `Snedecor-F`),
//! and parametric health-economic probability distributions with exact inverse CDFs
//! for Cholesky-correlated Gaussian-copula PSA sampling.

use std::f64::consts::{PI, SQRT_2};

use crate::error::{MarkovceaError, Result};

/// SplitMix64 generator used for deterministic seed expansion and per-draw substreams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` generator initialized with `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Deterministically derives an independent 64-bit seed for a given `(base_seed, index)` pair.
///
/// Guarantees bit-for-bit reproducibility across arbitrary thread counts in parallel
/// PSA and microsimulation execution.
pub fn seed_for_index(base_seed: u64, index: u64) -> u64 {
    let mixed = base_seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sm = SplitMix64::new(mixed);
    sm.next_u64()
}

/// Common zero-dependency PRNG and parametric distribution sampler interface
/// shared by [`Xoshiro256PlusPlus`] and [`Xoshiro256StarStar`].
pub trait Prng {
    /// Generates the next 64-bit unsigned integer.
    fn next_u64(&mut self) -> u64;

    /// Generates a standard normal `N(0, 1)` variate via Box–Muller transform.
    fn next_standard_normal(&mut self) -> f64;

    /// Generates a uniform `f64` strictly inside `(0.0, 1.0)` using 53 bits of precision.
    fn next_open_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Generates a uniform integer in `0..upper` (`upper >= 1`) via Lemire's unbiased rejection.
    fn next_usize_below(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let m = upper as u64;
        let threshold = m.wrapping_neg() % m;
        loop {
            let x = self.next_u64();
            let prod = (x as u128) * (m as u128);
            if (prod as u64) >= threshold {
                return (prod >> 64) as usize;
            }
        }
    }

    /// Generates an independent `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    fn sample_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Prng::sample_gamma"),
                detail: format!("shape and scale must be > 0, got ({shape}, {scale})"),
            });
        }
        if shape < 1.0 {
            let g1 = self.sample_gamma(shape + 1.0, 1.0)?;
            let u = self.next_open_unit_f64();
            return Ok(g1 * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_open_unit_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v3 * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return Ok(d * v3 * scale);
            }
        }
    }

    /// Generates an independent `Beta(alpha, beta)` variate via ratio of Gamma variates.
    fn sample_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.sample_gamma(alpha, 1.0)?;
        let g2 = self.sample_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum == 0.0 || !sum.is_finite() {
            Ok(alpha / (alpha + beta))
        } else {
            Ok((g1 / sum).clamp(0.0, 1.0))
        }
    }

    /// Generates an independent `LogNormal(mean_log, sd_log)` variate.
    fn sample_lognormal(&mut self, mean_log: f64, sd_log: f64) -> Result<f64> {
        if !mean_log.is_finite() || !sd_log.is_finite() || sd_log <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Prng::sample_lognormal"),
                detail: format!(
                    "mean_log must be finite and sd_log > 0, got ({mean_log}, {sd_log})"
                ),
            });
        }
        Ok((mean_log + sd_log * self.next_standard_normal()).exp())
    }

    /// Generates an independent `ChiSquared(df)` variate.
    fn sample_chi2(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Prng::sample_chi2"),
                detail: format!("df must be finite and > 0, got {df}"),
            });
        }
        self.sample_gamma(0.5 * df, 2.0)
    }

    /// Generates an independent `Student-t(df)` variate.
    fn sample_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Prng::sample_student_t"),
                detail: format!("df must be finite and > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.sample_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Generates an independent `Dirichlet(alphas)` simplex vector into a pre-allocated buffer `draws`.
    fn sample_dirichlet_into(&mut self, alphas: &[f64], draws: &mut [f64]) -> Result<()> {
        if alphas.len() < 2 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Prng::sample_dirichlet_into"),
                detail: format!("require >= 2 alphas, got {}", alphas.len()),
            });
        }
        if draws.len() != alphas.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("Prng::sample_dirichlet_into"),
                expected: format!("{}", alphas.len()),
                actual: format!("{}", draws.len()),
            });
        }
        let mut total = 0.0;
        for (&a, dst) in alphas.iter().zip(draws.iter_mut()) {
            let g = self.sample_gamma(a, 1.0)?;
            *dst = g;
            total += g;
        }
        if total <= 0.0 || !total.is_finite() {
            let a_sum: f64 = alphas.iter().sum();
            for (&a, dst) in alphas.iter().zip(draws.iter_mut()) {
                *dst = a / a_sum;
            }
            return Ok(());
        }
        let inv_tot = 1.0 / total;
        for v in draws {
            *v *= inv_tot;
        }
        Ok(())
    }

    /// Generates an independent `Dirichlet(alphas)` simplex vector.
    fn sample_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        let mut draws = vec![0.0; alphas.len()];
        self.sample_dirichlet_into(alphas, &mut draws)?;
        Ok(draws)
    }
}

/// Xoshiro256++ fast, statistically robust 256-bit PRNG implemented in pure `std`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Initializes a `Xoshiro256PlusPlus` generator from a single 64-bit seed via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = sm.next_u64();
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` strictly inside `(0.0, 1.0)` using 53 bits of precision.
    pub fn next_open_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Generates a standard normal `N(0, 1)` variate via Box–Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open_unit_f64();
        let u2 = self.next_open_unit_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Generates an independent `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        self.sample_gamma(shape, scale)
    }

    /// Generates an independent `Beta(alpha, beta)` variate via ratio of Gamma variates.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        self.sample_beta(alpha, beta)
    }

    /// Generates an independent `LogNormal(mean_log, sd_log)` variate.
    pub fn next_lognormal(&mut self, mean_log: f64, sd_log: f64) -> Result<f64> {
        self.sample_lognormal(mean_log, sd_log)
    }

    /// Generates an independent `Student-t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        self.sample_student_t(df)
    }

    /// Generates an independent `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        self.sample_dirichlet(alphas)
    }

    /// Generates an independent `Dirichlet(alphas)` simplex vector into `draws` without heap allocation.
    pub fn next_dirichlet_into(&mut self, alphas: &[f64], draws: &mut [f64]) -> Result<()> {
        self.sample_dirichlet_into(alphas, draws)
    }
}

impl Prng for Xoshiro256PlusPlus {
    fn next_u64(&mut self) -> u64 {
        Self::next_u64(self)
    }

    fn next_standard_normal(&mut self) -> f64 {
        Self::next_standard_normal(self)
    }
}

/// Xoshiro256** 256-bit PRNG (Blackman & Vigna 2018), implemented in pure `std`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Initializes a `Xoshiro256StarStar` generator from a single 64-bit seed via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = sm.next_u64();
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` strictly inside `(0.0, 1.0)` using 53 bits of precision.
    pub fn next_open_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Generates a standard normal `N(0, 1)` variate via Box–Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_open_unit_f64();
        let u2 = self.next_open_unit_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Generates an independent `Gamma(shape, scale)` variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        self.sample_gamma(shape, scale)
    }

    /// Generates an independent `Beta(alpha, beta)` variate via ratio of Gamma variates.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        self.sample_beta(alpha, beta)
    }

    /// Generates an independent `LogNormal(mean_log, sd_log)` variate.
    pub fn next_lognormal(&mut self, mean_log: f64, sd_log: f64) -> Result<f64> {
        self.sample_lognormal(mean_log, sd_log)
    }

    /// Generates an independent `Student-t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        self.sample_student_t(df)
    }

    /// Generates an independent `Dirichlet(alphas)` simplex vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        self.sample_dirichlet(alphas)
    }
}

impl Prng for Xoshiro256StarStar {
    fn next_u64(&mut self) -> u64 {
        Self::next_u64(self)
    }

    fn next_standard_normal(&mut self) -> f64 {
        Self::next_standard_normal(self)
    }
}

/// Parametric univariate probability distribution for PSA inputs (Briggs et al. 2006, Ch. 4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distribution {
    /// Deterministic point mass at `value`.
    Fixed {
        /// Fixed parameter value.
        value: f64,
    },
    /// Beta distribution on `(0, 1)` for transition probabilities and health utilities.
    Beta {
        /// First shape parameter `alpha > 0`.
        alpha: f64,
        /// Second shape parameter `beta > 0`.
        beta: f64,
    },
    /// Gamma distribution on `(0, +inf)` parameterized by `shape` (`k`) and `scale` (`theta`).
    Gamma {
        /// Shape parameter `k > 0`.
        shape: f64,
        /// Scale parameter `theta > 0` (mean = `shape * scale`).
        scale: f64,
    },
    /// Log-normal distribution on `(0, +inf)` for hazard ratios, odds ratios, and skewed costs.
    LogNormal {
        /// Mean on the natural-log scale.
        mean_log: f64,
        /// Standard deviation on the natural-log scale (`> 0`).
        sd_log: f64,
    },
    /// Normal distribution on `(-inf, +inf)` for log-ratios and regression coefficients.
    Normal {
        /// Location parameter `mu`.
        mean: f64,
        /// Standard deviation `sigma > 0`.
        sd: f64,
    },
    /// Continuous uniform distribution on `[low, high]`.
    Uniform {
        /// Lower bound.
        low: f64,
        /// Upper bound (`high > low`).
        high: f64,
    },
    /// Continuous triangular distribution on `[low, high]` with peak at `mode`.
    Triangular {
        /// Lower bound.
        low: f64,
        /// Mode (`low <= mode <= high`).
        mode: f64,
        /// Upper bound (`high > low`).
        high: f64,
    },
}

impl Distribution {
    /// Constructs a [`Distribution::Beta`] from sample mean and standard error via method of moments.
    pub fn beta_from_mean_se(mean: f64, se: f64) -> Result<Self> {
        if !mean.is_finite() || !se.is_finite() || mean <= 0.0 || mean >= 1.0 || se <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Distribution::beta_from_mean_se"),
                detail: format!("require 0 < mean < 1 and se > 0, got mean={mean}, se={se}"),
            });
        }
        let var = se * se;
        let max_var = mean * (1.0 - mean);
        if var >= max_var {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Distribution::beta_from_mean_se"),
                detail: format!(
                    "variance {var} must be strictly less than mean*(1-mean) = {max_var}"
                ),
            });
        }
        let nu = max_var / var - 1.0;
        Ok(Self::Beta {
            alpha: mean * nu,
            beta: (1.0 - mean) * nu,
        })
    }

    /// Constructs a [`Distribution::Gamma`] from mean and standard error via method of moments.
    pub fn gamma_from_mean_se(mean: f64, se: f64) -> Result<Self> {
        if !mean.is_finite() || !se.is_finite() || mean <= 0.0 || se <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Distribution::gamma_from_mean_se"),
                detail: format!("require mean > 0 and se > 0, got mean={mean}, se={se}"),
            });
        }
        let var = se * se;
        Ok(Self::Gamma {
            shape: (mean * mean) / var,
            scale: var / mean,
        })
    }

    /// Constructs a [`Distribution::LogNormal`] from natural-scale mean and standard error.
    pub fn lognormal_from_mean_se(mean: f64, se: f64) -> Result<Self> {
        if !mean.is_finite() || !se.is_finite() || mean <= 0.0 || se <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("Distribution::lognormal_from_mean_se"),
                detail: format!("require mean > 0 and se > 0, got mean={mean}, se={se}"),
            });
        }
        let cv2 = (se / mean) * (se / mean);
        let var_log = (1.0 + cv2).ln();
        Ok(Self::LogNormal {
            mean_log: mean.ln() - 0.5 * var_log,
            sd_log: var_log.sqrt(),
        })
    }

    /// Validates domain constraints and finiteness of all parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fixed { value } => {
                if !value.is_finite() {
                    return Err(MarkovceaError::NonFiniteValue {
                        context: String::from("Distribution::Fixed"),
                        value,
                    });
                }
            }
            Self::Beta { alpha, beta } => {
                if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::Beta"),
                        detail: format!(
                            "alpha and beta must be finite and > 0, got ({alpha}, {beta})"
                        ),
                    });
                }
            }
            Self::Gamma { shape, scale } => {
                if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::Gamma"),
                        detail: format!(
                            "shape and scale must be finite and > 0, got ({shape}, {scale})"
                        ),
                    });
                }
            }
            Self::LogNormal { mean_log, sd_log } => {
                if !mean_log.is_finite() || !sd_log.is_finite() || sd_log <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::LogNormal"),
                        detail: format!(
                            "mean_log must be finite and sd_log > 0, got ({mean_log}, {sd_log})"
                        ),
                    });
                }
            }
            Self::Normal { mean, sd } => {
                if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::Normal"),
                        detail: format!("mean must be finite and sd > 0, got ({mean}, {sd})"),
                    });
                }
            }
            Self::Uniform { low, high } => {
                if !low.is_finite() || !high.is_finite() || low >= high {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::Uniform"),
                        detail: format!("require finite low < high, got [{low}, {high}]"),
                    });
                }
            }
            Self::Triangular { low, mode, high } => {
                if !low.is_finite()
                    || !mode.is_finite()
                    || !high.is_finite()
                    || low >= high
                    || mode < low
                    || mode > high
                {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("Distribution::Triangular"),
                        detail: format!(
                            "require finite low <= mode <= high with low < high, got ({low}, {mode}, {high})"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns the theoretical expectation of the distribution.
    pub fn mean(&self) -> Result<f64> {
        self.validate()?;
        Ok(match *self {
            Self::Fixed { value } => value,
            Self::Beta { alpha, beta } => alpha / (alpha + beta),
            Self::Gamma { shape, scale } => shape * scale,
            Self::LogNormal { mean_log, sd_log } => (mean_log + 0.5 * sd_log * sd_log).exp(),
            Self::Normal { mean, .. } => mean,
            Self::Uniform { low, high } => 0.5 * (low + high),
            Self::Triangular { low, mode, high } => (low + mode + high) / 3.0,
        })
    }

    /// Evaluates the cumulative distribution function `F(x)` at finite `x`.
    pub fn cdf(&self, x: f64) -> Result<f64> {
        self.validate()?;
        if !x.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: String::from("Distribution::cdf"),
                value: x,
            });
        }
        match *self {
            Self::Fixed { value } => Ok(if x >= value { 1.0 } else { 0.0 }),
            Self::Beta { alpha, beta } => beta_cdf(alpha, beta, x),
            Self::Gamma { shape, scale } => gamma_cdf(shape, scale, x),
            Self::LogNormal { mean_log, sd_log } => {
                if x <= 0.0 {
                    Ok(0.0)
                } else {
                    normal_cdf((x.ln() - mean_log) / sd_log)
                }
            }
            Self::Normal { mean, sd } => normal_cdf((x - mean) / sd),
            Self::Uniform { low, high } => {
                if x <= low {
                    Ok(0.0)
                } else if x >= high {
                    Ok(1.0)
                } else {
                    Ok((x - low) / (high - low))
                }
            }
            Self::Triangular { low, mode, high } => {
                if x <= low {
                    Ok(0.0)
                } else if x >= high {
                    Ok(1.0)
                } else if x <= mode {
                    let denom = (high - low) * (mode - low);
                    if denom == 0.0 {
                        Ok(0.0)
                    } else {
                        Ok((x - low) * (x - low) / denom)
                    }
                } else {
                    let denom = (high - low) * (high - mode);
                    if denom == 0.0 {
                        Ok(1.0)
                    } else {
                        Ok(1.0 - (high - x) * (high - x) / denom)
                    }
                }
            }
        }
    }

    /// Evaluates the inverse cumulative distribution function `F^{-1}(u)` for `u in (0, 1)`.
    pub fn inv_cdf(&self, u: f64) -> Result<f64> {
        self.validate()?;
        if !u.is_finite() || u <= 0.0 || u >= 1.0 {
            return Err(MarkovceaError::InvalidProbability {
                context: String::from("Distribution::inv_cdf"),
                value: u,
            });
        }
        match *self {
            Self::Fixed { value } => Ok(value),
            Self::Beta { alpha, beta } => beta_inv_cdf(alpha, beta, u),
            Self::Gamma { shape, scale } => gamma_inv_cdf(shape, scale, u),
            Self::LogNormal { mean_log, sd_log } => {
                let z = normal_inv_cdf(u)?;
                Ok((mean_log + sd_log * z).exp())
            }
            Self::Normal { mean, sd } => {
                let z = normal_inv_cdf(u)?;
                Ok(mean + sd * z)
            }
            Self::Uniform { low, high } => Ok(low + u * (high - low)),
            Self::Triangular { low, mode, high } => {
                let fc = (mode - low) / (high - low);
                if u < fc {
                    Ok(low + (u * (high - low) * (mode - low)).sqrt())
                } else {
                    Ok(high - ((1.0 - u) * (high - low) * (high - mode)).sqrt())
                }
            }
        }
    }

    /// Draws an independent variate from this distribution using any [`Prng`]
    /// ([`Xoshiro256PlusPlus`] or [`Xoshiro256StarStar`]).
    pub fn sample<R: Prng>(&self, rng: &mut R) -> Result<f64> {
        self.validate()?;
        match *self {
            Self::Fixed { value } => Ok(value),
            Self::Beta { alpha, beta } => rng.sample_beta(alpha, beta),
            Self::Gamma { shape, scale } => rng.sample_gamma(shape, scale),
            Self::LogNormal { mean_log, sd_log } => rng.sample_lognormal(mean_log, sd_log),
            Self::Normal { mean, sd } => Ok(mean + sd * rng.next_standard_normal()),
            Self::Uniform { low, high } => Ok(low + rng.next_open_unit_f64() * (high - low)),
            Self::Triangular { .. } => self.inv_cdf(rng.next_open_unit_f64()),
        }
    }
}

/// Dirichlet simplex block for multinomial transition rows in PSA.
///
/// Maps `K >= 2` underlying Gamma(alpha_k, 1) copula coordinates onto the probability simplex
/// `Delta^{K-1}`.
#[derive(Debug, Clone, PartialEq)]
pub struct DirichletBlock {
    /// Positive Dirichlet concentration parameters `alpha_k > 0`.
    pub alphas: Vec<f64>,
    /// Indices into the global PSA parameter vector `theta` occupied by this simplex block.
    pub param_indices: Vec<usize>,
}

impl DirichletBlock {
    /// Validates concentration parameters and index alignment.
    pub fn validate(&self, total_params: usize) -> Result<()> {
        if self.alphas.len() < 2 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("DirichletBlock::validate"),
                detail: format!(
                    "Dirichlet block requires >= 2 components, got {}",
                    self.alphas.len()
                ),
            });
        }
        if self.alphas.len() != self.param_indices.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("DirichletBlock::validate"),
                expected: format!("{} param_indices", self.alphas.len()),
                actual: format!("{} param_indices", self.param_indices.len()),
            });
        }
        for (k, &a) in self.alphas.iter().enumerate() {
            if !a.is_finite() || a <= 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("DirichletBlock::alphas[{k}]"),
                    detail: format!("alpha must be finite and > 0, got {a}"),
                });
            }
        }
        for &idx in &self.param_indices {
            if idx >= total_params {
                return Err(MarkovceaError::IndexOutOfBounds {
                    context: String::from("DirichletBlock::param_indices"),
                    index: idx,
                    len: total_params,
                });
            }
        }
        Ok(())
    }

    /// Transforms correlated uniforms `u in (0, 1)^K` into a Dirichlet simplex draw written into `simplex_out` (zero allocations).
    pub fn from_uniforms_into(&self, uniforms: &[f64], simplex_out: &mut [f64]) -> Result<()> {
        if uniforms.len() != self.alphas.len() || simplex_out.len() != self.alphas.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("DirichletBlock::from_uniforms_into"),
                expected: format!("{}", self.alphas.len()),
                actual: format!("u={}, out={}", uniforms.len(), simplex_out.len()),
            });
        }
        let mut total = 0.0;
        for ((&a, &u), dst) in self
            .alphas
            .iter()
            .zip(uniforms.iter())
            .zip(simplex_out.iter_mut())
        {
            let g = gamma_inv_cdf(a, 1.0, u)?;
            *dst = g;
            total += g;
        }
        if total <= 0.0 || !total.is_finite() {
            let a_sum: f64 = self.alphas.iter().sum();
            for (&a, dst) in self.alphas.iter().zip(simplex_out.iter_mut()) {
                *dst = a / a_sum;
            }
            return Ok(());
        }
        for g in simplex_out {
            *g /= total;
        }
        Ok(())
    }

    /// Transforms a slice of correlated uniforms `u in (0, 1)^K` into a Dirichlet simplex draw.
    pub fn from_uniforms(&self, uniforms: &[f64]) -> Result<Vec<f64>> {
        let mut gammas = vec![0.0; self.alphas.len()];
        self.from_uniforms_into(uniforms, &mut gammas)?;
        Ok(gammas)
    }

    /// Precompiles `ln_gamma(alpha_k)` constants once before a large PSA loop.
    pub(crate) fn compile(&self, total_params: usize) -> Result<CompiledDirichletBlock> {
        self.validate(total_params)?;
        let mut ln_gamma_alphas = Vec::with_capacity(self.alphas.len());
        for &a in &self.alphas {
            ln_gamma_alphas.push(ln_gamma(a)?);
        }
        Ok(CompiledDirichletBlock {
            alphas: self.alphas.clone(),
            ln_gamma_alphas,
            param_indices: self.param_indices.clone(),
            alpha_sum: self.alphas.iter().sum(),
        })
    }
}

/// Precompiled univariate distribution caching `ln_gamma` and Marsaglia–Tsang constants
/// for zero-overhead 100,000-draw PSA loops while preserving bit-exact IEEE-754 output.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CompiledDistribution {
    Fixed {
        value: f64,
    },
    Beta {
        alpha: f64,
        beta: f64,
        neg_ln_beta: f64,
    },
    Gamma {
        shape: f64,
        scale: f64,
        ln_gamma_shape: f64,
        mt_d: f64,
        mt_c: f64,
    },
    LogNormal {
        mean_log: f64,
        sd_log: f64,
    },
    Normal {
        mean: f64,
        sd: f64,
    },
    Uniform {
        low: f64,
        span: f64,
    },
    Triangular {
        low: f64,
        mode: f64,
        high: f64,
        fc: f64,
    },
}

impl CompiledDistribution {
    pub(crate) fn from_distribution(dist: &Distribution) -> Result<Self> {
        dist.validate()?;
        Ok(match *dist {
            Distribution::Fixed { value } => Self::Fixed { value },
            Distribution::Beta { alpha, beta } => {
                let neg_ln_beta = ln_gamma(alpha + beta)? - ln_gamma(alpha)? - ln_gamma(beta)?;
                Self::Beta {
                    alpha,
                    beta,
                    neg_ln_beta,
                }
            }
            Distribution::Gamma { shape, scale } => {
                let ln_gamma_shape = ln_gamma(shape)?;
                let eff_shape = if shape < 1.0 { shape + 1.0 } else { shape };
                let mt_d = eff_shape - 1.0 / 3.0;
                let mt_c = 1.0 / (9.0 * mt_d).sqrt();
                Self::Gamma {
                    shape,
                    scale,
                    ln_gamma_shape,
                    mt_d,
                    mt_c,
                }
            }
            Distribution::LogNormal { mean_log, sd_log } => Self::LogNormal { mean_log, sd_log },
            Distribution::Normal { mean, sd } => Self::Normal { mean, sd },
            Distribution::Uniform { low, high } => Self::Uniform {
                low,
                span: high - low,
            },
            Distribution::Triangular { low, mode, high } => Self::Triangular {
                low,
                mode,
                high,
                fc: (mode - low) / (high - low),
            },
        })
    }

    #[inline]
    pub(crate) fn inv_cdf_fast(&self, u: f64) -> Result<f64> {
        self.inv_cdf_fast_with_z(u, None)
    }

    #[inline]
    pub(crate) fn inv_cdf_fast_with_z(&self, u: f64, z_hint: Option<f64>) -> Result<f64> {
        match *self {
            Self::Fixed { value } => Ok(value),
            Self::Beta {
                alpha,
                beta,
                neg_ln_beta,
            } => beta_inv_cdf_with_neg_ln_b(alpha, beta, neg_ln_beta, u, z_hint),
            Self::Gamma {
                shape,
                scale,
                ln_gamma_shape,
                ..
            } => gamma_inv_cdf_with_lg(shape, scale, ln_gamma_shape, u, z_hint),
            Self::LogNormal { mean_log, sd_log } => {
                let z = match z_hint {
                    Some(zv) => zv,
                    None => normal_inv_cdf(u)?,
                };
                Ok((mean_log + sd_log * z).exp())
            }
            Self::Normal { mean, sd } => {
                let z = match z_hint {
                    Some(zv) => zv,
                    None => normal_inv_cdf(u)?,
                };
                Ok(mean + sd * z)
            }
            Self::Uniform { low, span } => Ok(low + u * span),
            Self::Triangular {
                low,
                mode,
                high,
                fc,
            } => {
                if u < fc {
                    Ok(low + (u * (high - low) * (mode - low)).sqrt())
                } else {
                    Ok(high - ((1.0 - u) * (high - low) * (high - mode)).sqrt())
                }
            }
        }
    }

    #[inline]
    pub(crate) fn sample_fast<R: Prng>(&self, rng: &mut R) -> Result<f64> {
        match *self {
            Self::Fixed { value } => Ok(value),
            Self::Beta { alpha, beta, .. } => rng.sample_beta(alpha, beta),
            Self::Gamma {
                shape,
                scale,
                mt_d,
                mt_c,
                ..
            } => {
                let g = loop {
                    let x = rng.next_standard_normal();
                    let v = 1.0 + mt_c * x;
                    if v <= 0.0 {
                        continue;
                    }
                    let v3 = v * v * v;
                    let u = rng.next_open_unit_f64();
                    let x2 = x * x;
                    if u < 1.0 - 0.0331 * x2 * x2 {
                        break mt_d * v3;
                    }
                    if u.ln() < 0.5 * x2 + mt_d * (1.0 - v3 + v3.ln()) {
                        break mt_d * v3;
                    }
                };
                if shape < 1.0 {
                    let u = rng.next_open_unit_f64();
                    Ok(g * u.powf(1.0 / shape) * scale)
                } else {
                    Ok(g * scale)
                }
            }
            Self::LogNormal { mean_log, sd_log } => {
                Ok((mean_log + sd_log * rng.next_standard_normal()).exp())
            }
            Self::Normal { mean, sd } => Ok(mean + sd * rng.next_standard_normal()),
            Self::Uniform { low, span } => Ok(low + rng.next_open_unit_f64() * span),
            Self::Triangular { .. } => self.inv_cdf_fast(rng.next_open_unit_f64()),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledDirichletBlock {
    pub(crate) alphas: Vec<f64>,
    pub(crate) ln_gamma_alphas: Vec<f64>,
    pub(crate) param_indices: Vec<usize>,
    alpha_sum: f64,
}

impl CompiledDirichletBlock {
    #[inline]
    pub(crate) fn transform_uniforms_with_z_into(
        &self,
        uniforms: &[f64],
        z_hints: &[f64],
        simplex_out: &mut [f64],
    ) -> Result<()> {
        let mut total = 0.0;
        for ((((&a, &lg), &u), &z), dst) in self
            .alphas
            .iter()
            .zip(self.ln_gamma_alphas.iter())
            .zip(uniforms.iter())
            .zip(z_hints.iter())
            .zip(simplex_out.iter_mut())
        {
            let zh = if z.abs() < 7.8 { Some(z) } else { None };
            let g = gamma_inv_cdf_with_lg(a, 1.0, lg, u, zh)?;
            *dst = g;
            total += g;
        }
        if total <= 0.0 || !total.is_finite() {
            for (&a, dst) in self.alphas.iter().zip(simplex_out.iter_mut()) {
                *dst = a / self.alpha_sum;
            }
            return Ok(());
        }
        let inv_total = 1.0 / total;
        for g in simplex_out {
            *g *= inv_total;
        }
        Ok(())
    }
}

/// Complementary error function `erfc(x)` via Cody's (1969) rational Chebyshev approximation
/// (accuracy `< 2e-16` across the IEEE-754 `f64` domain).
pub fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= 0.46875 {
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
        let ysq = y * y;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        let erf_x = x * (xnum / xden);
        1.0 - erf_x
    } else if y <= 4.0 {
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
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        let erfc_y = (-ysq * ysq).exp() * (-del).exp() * res;
        if x < 0.0 {
            2.0 - erfc_y
        } else {
            erfc_y
        }
    } else if y < 27.3 {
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
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = ysq * (xnum + P[4]) / (xden + Q[4]);
        let inv_sqrt_pi = 0.564_189_583_547_756_3;
        let res2 = (inv_sqrt_pi - res) / y;
        let ysq_hi = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_hi) * (y + ysq_hi);
        let erfc_y = (-ysq_hi * ysq_hi).exp() * (-del).exp() * res2;
        if x < 0.0 {
            2.0 - erfc_y
        } else {
            erfc_y
        }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// Standard normal probability density function `phi(x)`.
pub fn normal_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal cumulative distribution function `Phi(x)`.
pub fn normal_cdf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("normal_cdf"),
            value: x,
        });
    }
    Ok((0.5 * erfc_approx(-x / SQRT_2)).clamp(0.0, 1.0))
}

/// Standard normal quantile function `Phi^{-1}(u)` for `u in (0, 1)`
/// via Acklam's rational approximation refined by Halley's method to `~1e-16`.
pub fn normal_inv_cdf(u: f64) -> Result<f64> {
    if !u.is_finite() || u <= 0.0 || u >= 1.0 {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("normal_inv_cdf"),
            value: u,
        });
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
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
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if u < P_LOW {
        let q = (-2.0 * u.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if u <= P_HIGH {
        let q = u - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - u).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    let err = 0.5 * erfc_approx(-x / SQRT_2) - u;
    let pdf = normal_pdf(x);
    if pdf > 0.0 {
        let w = err / pdf;
        let denom = 1.0 - 0.5 * x * w;
        if denom.abs() > 0.1 {
            x -= w / denom;
        }
    }
    Ok(x)
}

/// Standard bivariate normal cumulative distribution function `Phi_2(x, y; rho)`
/// for `rho in [-1, 1]` via Genz (2004) / Drezner–Wesolowsky Gauss–Legendre quadrature
/// (accuracy `< 1e-14` across the entire correlation domain).
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !x.is_finite() || !y.is_finite() || !rho.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("bivariate_normal_cdf"),
            value: if !x.is_finite() {
                x
            } else if !y.is_finite() {
                y
            } else {
                rho
            },
        });
    }
    if !(-1.0..=1.0).contains(&rho) {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("bivariate_normal_cdf::rho"),
            detail: format!("correlation rho must be in [-1, 1], got {rho}"),
        });
    }
    let px = normal_cdf(x)?;
    let py = normal_cdf(y)?;
    if rho == 0.0 {
        return Ok((px * py).clamp(0.0, 1.0));
    }
    if (rho - 1.0).abs() <= 1.0e-15 {
        return Ok(px.min(py));
    }
    if (rho + 1.0).abs() <= 1.0e-15 {
        return Ok((px + py - 1.0).max(0.0));
    }

    // 10-point Gauss-Legendre positive half-nodes/weights on [-1, 1] (20 points total, Genz 2004)
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_33,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_56,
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
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_06,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_118,
    ];

    let hk = x * y;
    let hs = 0.5 * (x * x + y * y);

    let bvn = if rho.abs() < 0.925 {
        let asr = rho.asin();
        let mut sum = 0.0;
        for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
            for sign in [-1.0, 1.0] {
                let sn = (0.5 * asr * (1.0 + sign * gx)).sin();
                let one_minus_sn2 = (1.0 - sn * sn).max(1.0e-30);
                sum += gw * ((sn * hk - hs) / one_minus_sn2).exp();
            }
        }
        px * py + sum * asr / (4.0 * PI)
    } else {
        // Genz (2004) high-correlation transformation for |rho| >= 0.925
        let (y_adj, hk_adj) = if rho < 0.0 { (-y, -hk) } else { (y, hk) };
        let ass = (1.0 - rho) * (1.0 + rho);
        let a = ass.sqrt();
        let bs = (x - y_adj) * (x - y_adj);
        let c = (4.0 - hk_adj) / 8.0;
        let d = (12.0 - hk_adj) / 16.0;
        let asr = -(bs / ass + hk_adj) * 0.5;
        let mut bvn_hi = if asr > -100.0 {
            a * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0)
        } else {
            0.0
        };
        if -hk_adj < 100.0 {
            let b = bs.sqrt();
            bvn_hi -= (-0.5 * hk_adj).exp()
                * (2.0 * PI).sqrt()
                * normal_cdf(-b / a)?
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let half_a = 0.5 * a;
        for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
            for sign in [-1.0, 1.0] {
                let xs = half_a * (1.0 + sign * gx);
                let xs2 = xs * xs;
                let rs = (1.0 - xs2).sqrt();
                let asr_t = -(bs / xs2 + hk_adj) * 0.5;
                if asr_t > -100.0 {
                    let sp = 1.0 + c * xs2 * (1.0 + d * xs2);
                    let ep = (-hk_adj * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs;
                    bvn_hi += half_a * gw * asr_t.exp() * (ep - sp);
                }
            }
        }
        let tail = -bvn_hi / (2.0 * PI);
        if rho > 0.0 {
            tail + normal_cdf(x.min(y_adj))?
        } else {
            (-tail + (px - normal_cdf(y_adj)?).max(0.0)).max(0.0)
        }
    };

    Ok(bvn.clamp(0.0, 1.0))
}

/// Natural logarithm of the Gamma function `ln Gamma(z)` for `z > 0` via Lanczos approximation (`g = 7`, 9 terms).
pub fn ln_gamma(z: f64) -> Result<f64> {
    if !z.is_finite() || z <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("ln_gamma"),
            detail: format!("z must be finite and > 0, got {z}"),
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
    if z < 0.5 {
        let sin_val = (PI * z).sin();
        return Ok(PI.ln() - sin_val.ln() - ln_gamma(1.0 - z)?);
    }
    let zm1 = z - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    Ok(half_ln_2pi + (zm1 + 0.5) * t.ln() - t + sum.ln())
}

/// Natural logarithm of Euler's Beta function `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

fn regularized_gamma_p_with_lg_lnx(shape: f64, x: f64, lg: f64, ln_x: f64) -> Result<f64> {
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < shape + 1.0 {
        let mut ap = shape;
        let mut term = 1.0 / shape;
        let mut sum = term;
        for _ in 0..2000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1.0e-15 {
                let p = sum * (-x + shape * ln_x - lg).exp();
                return Ok(p.clamp(0.0, 1.0));
            }
        }
        Err(MarkovceaError::ConvergenceFailed {
            algorithm: String::from("regularized_gamma_p series"),
            iterations: 2000,
            residual: term.abs(),
        })
    } else {
        const FPMIN: f64 = 1.0e-300;
        let mut b = x + 1.0 - shape;
        let mut c = 1.0 / FPMIN;
        let mut d = if b.abs() < FPMIN {
            1.0 / FPMIN
        } else {
            1.0 / b
        };
        let mut h = d;
        let mut last_del = 0.0;
        for i in 1..=2000 {
            let fi = i as f64;
            let an = -fi * (fi - shape);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            last_del = (del - 1.0).abs();
            if last_del <= 1.0e-15 {
                let q = ((-x + shape * ln_x - lg).exp() * h).clamp(0.0, 1.0);
                return Ok((1.0 - q).clamp(0.0, 1.0));
            }
        }
        Err(MarkovceaError::ConvergenceFailed {
            algorithm: String::from("regularized_gamma_p cf"),
            iterations: 2000,
            residual: last_del,
        })
    }
}

fn regularized_gamma_p_with_lg(shape: f64, x: f64, lg: f64) -> Result<f64> {
    if x == 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p_with_lg_lnx(shape, x, lg, x.ln())
}

/// Regularized lower incomplete gamma function `P(shape, x)`.
pub fn regularized_gamma_p(shape: f64, x: f64) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("regularized_gamma_p"),
            detail: format!("shape must be finite and > 0, got {shape}"),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("regularized_gamma_p"),
            detail: format!("x must be finite and >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lg = ln_gamma(shape)?;
    regularized_gamma_p_with_lg(shape, x, lg)
}

/// Cumulative distribution function of `Gamma(shape, scale)` at `x`.
pub fn gamma_cdf(shape: f64, scale: f64, x: f64) -> Result<f64> {
    if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("gamma_cdf"),
            detail: format!("shape and scale must be finite and > 0, got ({shape}, {scale})"),
        });
    }
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("gamma_cdf"),
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(shape, x / scale)
}

/// Inverse CDF of `Gamma(shape, scale)` at quantile `u in (0, 1)`.
pub fn gamma_inv_cdf(shape: f64, scale: f64, u: f64) -> Result<f64> {
    if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("gamma_inv_cdf"),
            detail: format!("shape and scale must be finite and > 0, got ({shape}, {scale})"),
        });
    }
    if !u.is_finite() || u <= 0.0 || u >= 1.0 {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("gamma_inv_cdf"),
            value: u,
        });
    }
    if (shape - 1.0).abs() <= 1.0e-15 {
        return Ok(-(-u).ln_1p() * scale);
    }

    let lg = ln_gamma(shape)?;
    gamma_inv_cdf_with_lg(shape, scale, lg, u, None)
}

pub(crate) fn gamma_inv_cdf_with_lg(
    shape: f64,
    scale: f64,
    lg: f64,
    u: f64,
    z_hint: Option<f64>,
) -> Result<f64> {
    if (shape - 1.0).abs() <= 1.0e-15 {
        return Ok(-(-u).ln_1p() * scale);
    }
    let mut x = if shape > 1.0 {
        let z = match z_hint {
            Some(zv) => zv,
            None => normal_inv_cdf(u)?,
        };
        let a9 = 1.0 / (9.0 * shape);
        let t = 1.0 - a9 + z * a9.sqrt();
        if t > 0.05 {
            shape * t * t * t
        } else {
            let lg1 = lg + shape.ln();
            ((u.ln() + lg1) / shape).exp().max(1.0e-300)
        }
    } else {
        let t = 1.0 - shape * (0.253 + shape * 0.12);
        if u < t {
            let lg1 = lg + shape.ln();
            let log_x = (u.ln() + lg1) / shape;
            if log_x < -690.0 {
                1.0e-300
            } else {
                log_x.exp().max(1.0e-300)
            }
        } else {
            let rem = (1.0 - u) / (1.0 - t);
            (1.0 - rem.ln()).max(1.0e-12)
        }
    };
    if !x.is_finite() || x <= 0.0 {
        x = shape.max(1.0e-12);
    }

    let p_tol = (1.0e-15 * u.min(1.0 - u)).max(1.0e-300);
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let mut last_err = f64::INFINITY;

    for _ in 0..120 {
        let ln_x = x.ln();
        let p = regularized_gamma_p_with_lg_lnx(shape, x, lg, ln_x)?;
        let err = p - u;
        last_err = err.abs();
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if last_err <= p_tol {
            return Ok(x * scale);
        }

        let bisect_fallback = |lo_v: f64, hi_v: f64, cur_x: f64, err_v: f64| -> f64 {
            if hi_v.is_finite() {
                if lo_v > 0.0 && hi_v / lo_v > 1.0e4 {
                    (lo_v * hi_v).sqrt()
                } else {
                    0.5 * (lo_v + hi_v)
                }
            } else if err_v < 0.0 {
                (cur_x * 2.0).max(1.0)
            } else {
                0.5 * cur_x
            }
        };

        let log_pdf = (shape - 1.0) * ln_x - x - lg;
        let x_new = if log_pdf > -700.0 && log_pdf < 700.0 {
            let pdf = log_pdf.exp();
            let newton = err / pdf;
            let dlog = (shape - 1.0) / x - 1.0;
            let denom = 1.0 - 0.5 * newton * dlog;
            let step = if denom > 0.25 && denom < 4.0 {
                newton / denom
            } else {
                newton
            };
            let cand = x - step;
            if cand > lo && cand < hi && cand.is_finite() {
                cand
            } else {
                bisect_fallback(lo, hi, x, err)
            }
        } else {
            bisect_fallback(lo, hi, x, err)
        };

        let rel_step = (x_new - x).abs() / x_new.abs().max(1.0e-300);
        x = x_new;
        if rel_step <= 1.0e-14 || (hi.is_finite() && (hi - lo) <= 1.0e-14 * x.max(1.0e-300)) {
            return Ok(x * scale);
        }
    }

    if last_err <= (1.0e-11 * u.min(1.0 - u)).max(1.0e-15) {
        return Ok(x * scale);
    }
    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("gamma_inv_cdf"),
        iterations: 120,
        residual: last_err,
    })
}

fn betacf(a: f64, b: f64, x: f64) -> Result<f64> {
    const FPMIN: f64 = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut last_del = 0.0;

    for m in 1..=1000 {
        let fm = m as f64;
        let m2 = 2.0 * fm;
        let aa = fm * (b - fm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_del = (del - 1.0).abs();
        if last_del <= 1.0e-15 {
            return Ok(h);
        }
    }

    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("betacf"),
        iterations: 1000,
        residual: last_del,
    })
}

fn regularized_beta_i_with_logs(
    alpha: f64,
    beta: f64,
    x: f64,
    neg_ln_b: f64,
    ln_x: f64,
    ln_1mx: f64,
) -> Result<f64> {
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = neg_ln_b + alpha * ln_x + beta * ln_1mx;
    let bt = ln_bt.exp();

    if x < (alpha + 1.0) / (alpha + beta + 2.0) {
        Ok((bt * betacf(alpha, beta, x)? / alpha).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(beta, alpha, 1.0 - x)? / beta).clamp(0.0, 1.0))
    }
}

fn regularized_beta_i_with_neg_ln_beta(
    alpha: f64,
    beta: f64,
    x: f64,
    neg_ln_b: f64,
) -> Result<f64> {
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    regularized_beta_i_with_logs(alpha, beta, x, neg_ln_b, x.ln(), (-x).ln_1p())
}

/// Regularized incomplete beta function `I_x(alpha, beta)`.
pub fn regularized_beta_i(alpha: f64, beta: f64, x: f64) -> Result<f64> {
    if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("regularized_beta_i"),
            detail: format!("alpha and beta must be finite and > 0, got ({alpha}, {beta})"),
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("regularized_beta_i"),
            value: x,
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let neg_ln_b = ln_gamma(alpha + beta)? - ln_gamma(alpha)? - ln_gamma(beta)?;
    regularized_beta_i_with_neg_ln_beta(alpha, beta, x, neg_ln_b)
}

/// Cumulative distribution function of `Beta(alpha, beta)` at `x`.
pub fn beta_cdf(alpha: f64, beta: f64, x: f64) -> Result<f64> {
    if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("beta_cdf"),
            detail: format!("alpha and beta must be finite and > 0, got ({alpha}, {beta})"),
        });
    }
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("beta_cdf"),
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    regularized_beta_i(alpha, beta, x)
}

/// Inverse CDF of `Beta(alpha, beta)` at quantile `u in (0, 1)`.
pub fn beta_inv_cdf(alpha: f64, beta: f64, u: f64) -> Result<f64> {
    if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("beta_inv_cdf"),
            detail: format!("alpha and beta must be finite and > 0, got ({alpha}, {beta})"),
        });
    }
    if !u.is_finite() || u <= 0.0 || u >= 1.0 {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("beta_inv_cdf"),
            value: u,
        });
    }
    let neg_ln_b = ln_gamma(alpha + beta)? - ln_gamma(alpha)? - ln_gamma(beta)?;
    beta_inv_cdf_with_neg_ln_b(alpha, beta, neg_ln_b, u, None)
}

pub(crate) fn beta_inv_cdf_with_neg_ln_b(
    alpha: f64,
    beta: f64,
    neg_ln_b: f64,
    u: f64,
    z_hint: Option<f64>,
) -> Result<f64> {
    // Use symmetry I_x(a,b) = 1 - I_{1-x}(b,a) when u > 0.5 for numerical balance
    let (a, b, p, flipped) = if u > 0.5 {
        (beta, alpha, 1.0 - u, true)
    } else {
        (alpha, beta, u, false)
    };

    let ln_b = -neg_ln_b;

    // Exact normal-quantile asymptotic initial guess for a >= 1, b >= 1 (Abramowitz & Stegun 26.5.22).
    // Note: since p <= 0.5, y_p = -Phi^{-1}(p) >= 0 so w > 0 places x = a / (a + b * exp(2w))
    // cleanly in the lower tail x <= a / (a + b).
    let mut x = if a >= 1.0 && b >= 1.0 {
        let y_p = match z_hint {
            Some(zv) => {
                if flipped {
                    zv
                } else {
                    -zv
                }
            }
            None => -normal_inv_cdf(p)?,
        };
        let al = (y_p * y_p - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (y_p * (al + h).sqrt() / h)
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb = (b / (a + b)).ln();
        let t = (a * lna).exp() / a;
        let u_cut = (b * lnb).exp() / b;
        let w = t + u_cut;
        if p < t / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    };
    if !x.is_finite() || x <= 0.0 || x >= 1.0 {
        x = (a / (a + b)).clamp(1.0e-12, 1.0 - 1.0e-12);
    }

    let p_tol = (1.0e-15 * p.min(1.0 - p)).max(1.0e-300);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut last_err = f64::INFINITY;

    for _ in 0..120 {
        let ln_x = x.ln();
        let ln_1mx = (-x).ln_1p();
        let cdf = regularized_beta_i_with_logs(a, b, x, neg_ln_b, ln_x, ln_1mx)?;
        let err = cdf - p;
        last_err = err.abs();
        if err < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if last_err <= p_tol || (hi - lo) <= 1.0e-14 * x.max(1.0e-300) {
            return Ok(if flipped { 1.0 - x } else { x });
        }

        let bisect_mid = if lo > 0.0 && hi / lo > 1.0e4 {
            (lo * hi).sqrt()
        } else {
            0.5 * (lo + hi)
        };

        let log_pdf = (a - 1.0) * ln_x + (b - 1.0) * ln_1mx - ln_b;
        let x_new = if log_pdf > -700.0 && log_pdf < 700.0 {
            let pdf = log_pdf.exp();
            let newton = err / pdf;
            let dlog = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
            let denom = 1.0 - 0.5 * newton * dlog;
            let step = if denom > 0.25 && denom < 4.0 {
                newton / denom
            } else {
                newton
            };
            let cand = x - step;
            if cand > lo && cand < hi && cand.is_finite() {
                cand
            } else {
                bisect_mid
            }
        } else {
            bisect_mid
        };

        let rel_step = (x_new - x).abs() / x_new.max(1.0e-300);
        x = x_new;
        if rel_step <= 1.0e-14 {
            return Ok(if flipped { 1.0 - x } else { x });
        }
    }

    if last_err <= (1.0e-11 * p.min(1.0 - p)).max(1.0e-15) {
        return Ok(if flipped { 1.0 - x } else { x });
    }
    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("beta_inv_cdf"),
        iterations: 120,
        residual: last_err,
    })
}

/// Chi-squared cumulative distribution function `P(X <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("chi2_cdf"),
            detail: format!("df must be finite and > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("chi2_cdf"),
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Chi-squared quantile function `F^{-1}(u)` for `df > 0` and `u in (0, 1)`.
pub fn chi2_inv_cdf(u: f64, df: f64) -> Result<f64> {
    gamma_inv_cdf(0.5 * df, 2.0, u)
}

/// Student-t cumulative distribution function `P(T <= t)` for `df > 0`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("student_t_cdf"),
            detail: format!("df must be finite and > 0, got {df}"),
        });
    }
    if !t.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("student_t_cdf"),
            value: t,
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    if t * t < df {
        let y = (t * t) / (df + t * t);
        let ib = regularized_beta_i(0.5, 0.5 * df, y)?;
        if t > 0.0 {
            Ok((0.5 + 0.5 * ib).clamp(0.0, 1.0))
        } else {
            Ok((0.5 - 0.5 * ib).clamp(0.0, 1.0))
        }
    } else {
        let x = df / (df + t * t);
        let ib = regularized_beta_i(0.5 * df, 0.5, x)?;
        if t > 0.0 {
            Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
        } else {
            Ok((0.5 * ib).clamp(0.0, 1.0))
        }
    }
}

/// Student-t quantile function `F^{-1}(u)` for `df > 0` and `u in (0, 1)`.
///
/// Uses complementary beta inversion near `u = 0.5` to prevent catastrophic cancellation in `1 - x`.
pub fn student_t_inv_cdf(u: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("student_t_inv_cdf"),
            detail: format!("df must be finite and > 0, got {df}"),
        });
    }
    if !u.is_finite() || u <= 0.0 || u >= 1.0 {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("student_t_inv_cdf"),
            value: u,
        });
    }
    let diff = u - 0.5;
    if diff == 0.0 {
        return Ok(0.0);
    }
    let t_abs = if diff.abs() < 0.25 {
        let central = (2.0 * diff).abs();
        let y = beta_inv_cdf(0.5, 0.5 * df, central)?;
        (df * y / (1.0 - y)).sqrt()
    } else {
        let two_tail = if u > 0.5 { 2.0 * (1.0 - u) } else { 2.0 * u };
        let x = beta_inv_cdf(0.5 * df, 0.5, two_tail)?;
        (df * (1.0 - x) / x).sqrt()
    };
    Ok(if diff > 0.0 { t_abs } else { -t_abs })
}

/// Exact cancellation-free two-sided Student-t p-value `P(|T| >= |t|)` for `df > 0`.
///
/// Evaluates `I_{df / (df + t^2)}(df/2, 1/2)` directly in the tail (`t^2 >= df`),
/// preserving full IEEE-754 accuracy down to `~1e-300` without `1 - cdf` cancellation.
pub fn student_t_two_sided_p(t: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("student_t_two_sided_p"),
            detail: format!("df must be finite and > 0, got {df}"),
        });
    }
    if !t.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("student_t_two_sided_p"),
            value: t,
        });
    }
    let t2 = t * t;
    if t2 == 0.0 {
        return Ok(1.0);
    }
    if t2 >= df {
        let x = df / (df + t2);
        Ok(regularized_beta_i(0.5 * df, 0.5, x)?.clamp(0.0, 1.0))
    } else {
        let y = t2 / (df + t2);
        Ok((1.0 - regularized_beta_i(0.5, 0.5 * df, y)?).clamp(0.0, 1.0))
    }
}

/// Snedecor's F cumulative distribution function `P(F <= x)` for `df1 > 0, df2 > 0`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("f_cdf"),
            detail: format!("df1 and df2 must be finite and > 0, got ({df1}, {df2})"),
        });
    }
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("f_cdf"),
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let z = (df1 * x) / (df1 * x + df2);
    regularized_beta_i(0.5 * df1, 0.5 * df2, z)
}

/// Exact cancellation-free upper-tail F survival probability `P(F >= x)` for `df1 > 0, df2 > 0`.
///
/// Uses the complementary incomplete beta identity `1 - I_z(a, b) = I_{1-z}(b, a)` directly
/// with `1 - z = df2 / (df1 * x + df2)`, accurate down to `~1e-300`.
pub fn f_upper_tail(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("f_upper_tail"),
            detail: format!("df1 and df2 must be finite and > 0, got ({df1}, {df2})"),
        });
    }
    if !x.is_finite() {
        return Err(MarkovceaError::NonFiniteValue {
            context: String::from("f_upper_tail"),
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let u = df2 / (df1 * x + df2);
    Ok(regularized_beta_i(0.5 * df2, 0.5 * df1, u)?.clamp(0.0, 1.0))
}

/// Snedecor's F quantile function `F^{-1}(u)` for `df1 > 0, df2 > 0` and `u in (0, 1)`.
pub fn f_inv_cdf(u: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("f_inv_cdf"),
            detail: format!("df1 and df2 must be finite and > 0, got ({df1}, {df2})"),
        });
    }
    if !u.is_finite() || u <= 0.0 || u >= 1.0 {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("f_inv_cdf"),
            value: u,
        });
    }
    let z = beta_inv_cdf(0.5 * df1, 0.5 * df2, u)?;
    Ok((df2 * z) / (df1 * (1.0 - z)))
}
