//! Age-varying background mortality models, CDC USALEEP Gompertz–Makeham calibration,
//! and competing-risk rate-to-probability conversions.

use crate::error::{MarkovceaError, Result};
use crate::linalg::{expm1_div, matrix_exp, Matrix};

/// Positive half of 16-point Gauss–Legendre nodes and weights on `[-1, 1]`.
const GL16_NODES: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_37,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

const GL16_WEIGHTS: [f64; 8] = [
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_74,
    0.124_628_971_255_533_88,
    0.095_158_511_682_492_79,
    0.062_253_523_938_647_894,
    0.027_152_459_411_754_096,
];

fn integrate_gl16<F>(a: f64, b: f64, n_panels: usize, mut f: F) -> f64
where
    F: FnMut(f64) -> f64,
{
    if b <= a || n_panels == 0 {
        return 0.0;
    }
    let h = (b - a) / (n_panels as f64);
    let half_h = 0.5 * h;
    let mut sum = 0.0;
    let mut comp = 0.0;
    for p in 0..n_panels {
        let mid = a + ((p as f64) + 0.5) * h;
        let s0 = GL16_WEIGHTS[0]
            * (f(mid - half_h * GL16_NODES[0]) + f(mid + half_h * GL16_NODES[0]))
            + GL16_WEIGHTS[4] * (f(mid - half_h * GL16_NODES[4]) + f(mid + half_h * GL16_NODES[4]));
        let s1 = GL16_WEIGHTS[1]
            * (f(mid - half_h * GL16_NODES[1]) + f(mid + half_h * GL16_NODES[1]))
            + GL16_WEIGHTS[5] * (f(mid - half_h * GL16_NODES[5]) + f(mid + half_h * GL16_NODES[5]));
        let s2 = GL16_WEIGHTS[2]
            * (f(mid - half_h * GL16_NODES[2]) + f(mid + half_h * GL16_NODES[2]))
            + GL16_WEIGHTS[6] * (f(mid - half_h * GL16_NODES[6]) + f(mid + half_h * GL16_NODES[6]));
        let s3 = GL16_WEIGHTS[3]
            * (f(mid - half_h * GL16_NODES[3]) + f(mid + half_h * GL16_NODES[3]))
            + GL16_WEIGHTS[7] * (f(mid - half_h * GL16_NODES[7]) + f(mid + half_h * GL16_NODES[7]));
        let panel = half_h * ((s0 + s1) + (s2 + s3));
        let t = sum + panel;
        if sum.abs() >= panel.abs() {
            comp += (sum - t) + panel;
        } else {
            comp += (panel - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Empirical actuarial life table parameterized by discrete ages and annual mortality probabilities `q_x`.
#[derive(Debug, Clone, PartialEq)]
pub struct MortalityTable {
    /// Strictly increasing age grid (in years).
    pub ages: Vec<f64>,
    /// Annual probability of death `q_x in [0, 1)` at each grid age.
    pub annual_qx: Vec<f64>,
}

impl MortalityTable {
    /// Constructs and validates an actuarial life table.
    pub fn new(ages: Vec<f64>, annual_qx: Vec<f64>) -> Result<Self> {
        if ages.is_empty() {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("MortalityTable::new"),
            });
        }
        if ages.len() != annual_qx.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("MortalityTable::new"),
                expected: format!("{} annual_qx values", ages.len()),
                actual: format!("{} annual_qx values", annual_qx.len()),
            });
        }
        for i in 0..ages.len() {
            if !ages[i].is_finite() || ages[i] < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("MortalityTable::ages[{i}]"),
                    detail: format!("age must be finite and >= 0, got {}", ages[i]),
                });
            }
            if i > 0 && ages[i] <= ages[i - 1] {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("MortalityTable::ages[{i}]"),
                    detail: format!(
                        "ages must be strictly increasing ({} <= {})",
                        ages[i],
                        ages[i - 1]
                    ),
                });
            }
            let q = annual_qx[i];
            if !q.is_finite() || !(0.0..1.0).contains(&q) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("MortalityTable::annual_qx[{i}]"),
                    value: q,
                });
            }
        }
        Ok(Self { ages, annual_qx })
    }

    /// Evaluates the instantaneous background mortality hazard `mu_bg(age)` via log-linear interpolation.
    pub fn hazard_at_age(&self, age: f64) -> Result<f64> {
        if !age.is_finite() || age < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MortalityTable::hazard_at_age"),
                detail: format!("age must be finite and >= 0, got {age}"),
            });
        }
        let n = self.ages.len();
        if n == 0 {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("MortalityTable::hazard_at_age"),
            });
        }
        if age <= self.ages[0] {
            return Ok(-(-self.annual_qx[0]).ln_1p());
        }
        if age >= self.ages[n - 1] {
            return Ok(-(-self.annual_qx[n - 1]).ln_1p());
        }

        let pos = self.ages.partition_point(|&a| a <= age);
        let idx = pos.saturating_sub(1).min(n - 2);
        let a0 = self.ages[idx];
        let a1 = self.ages[idx + 1];
        let w = (age - a0) / (a1 - a0);

        let mu0 = -(-self.annual_qx[idx]).ln_1p();
        let mu1 = -(-self.annual_qx[idx + 1]).ln_1p();

        if mu0 > 0.0 && mu1 > 0.0 {
            let ln_mu = (1.0 - w) * mu0.ln() + w * mu1.ln();
            Ok(ln_mu.exp())
        } else {
            Ok((1.0 - w) * mu0 + w * mu1)
        }
    }
}

/// Parametric Gompertz–Makeham mortality hazard `mu(a) = alpha + beta * exp(gamma * a)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GompertzMakeham {
    /// Age-independent Makeham baseline hazard `alpha >= 0` (per year).
    pub alpha: f64,
    /// Gompertz scale parameter `beta > 0` (per year).
    pub beta: f64,
    /// Gompertz exponential aging rate `gamma > 0` (per year).
    pub gamma: f64,
}

impl GompertzMakeham {
    /// Constructs and validates a Gompertz–Makeham mortality model.
    pub fn new(alpha: f64, beta: f64, gamma: f64) -> Result<Self> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::alpha"),
                detail: format!("alpha must be finite and >= 0, got {alpha}"),
            });
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::beta"),
                detail: format!("beta must be finite and > 0, got {beta}"),
            });
        }
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::gamma"),
                detail: format!("gamma must be finite and > 0, got {gamma}"),
            });
        }
        Ok(Self { alpha, beta, gamma })
    }

    /// Instantaneous mortality hazard `mu(age)` at age `age >= 0`.
    pub fn hazard_at_age(&self, age: f64) -> Result<f64> {
        if !age.is_finite() || age < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::hazard_at_age"),
                detail: format!("age must be finite and >= 0, got {age}"),
            });
        }
        Ok(self.alpha + self.beta * (self.gamma * age).exp())
    }

    /// Exact cumulative hazard `H(age_from, age_to) = integral_{age_from}^{age_to} mu(u) du`.
    pub fn cumulative_hazard(&self, age_from: f64, age_to: f64) -> Result<f64> {
        if !age_from.is_finite() || !age_to.is_finite() || age_from < 0.0 || age_to < age_from {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::cumulative_hazard"),
                detail: format!("require 0 <= age_from <= age_to, got [{age_from}, {age_to}]"),
            });
        }
        let dt = age_to - age_from;
        if dt == 0.0 {
            return Ok(0.0);
        }
        let exp_from = (self.gamma * age_from).exp();
        let gompertz_part = (self.beta / self.gamma) * exp_from * (self.gamma * dt).exp_m1();
        Ok(self.alpha * dt + gompertz_part)
    }

    /// Exact survival probability `S(age_from, age_to)` over `[age_from, age_to]`.
    pub fn survival_prob(&self, age_from: f64, age_to: f64) -> Result<f64> {
        let cum_haz = self.cumulative_hazard(age_from, age_to)?;
        Ok((-cum_haz).exp())
    }

    /// Computes implied life expectancy at birth `e_0` integrated to `max_age`.
    pub fn life_expectancy_at_birth(&self, max_age: f64) -> Result<f64> {
        if !max_age.is_finite() || max_age <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("GompertzMakeham::life_expectancy_at_birth"),
                detail: format!("max_age must be finite and > 0, got {max_age}"),
            });
        }
        let n_panels = ((max_age / 2.0).ceil() as usize).max(16);
        let alpha = self.alpha;
        let beta = self.beta;
        let gamma = self.gamma;
        let e0 = integrate_gl16(0.0, max_age, n_panels, |x| {
            let gx = gamma * x;
            if gx > 700.0 {
                return 0.0;
            }
            let cum_haz = alpha * x + (beta / gamma) * gx.exp_m1();
            if cum_haz > 745.0 {
                0.0
            } else {
                (-cum_haz).exp()
            }
        });
        Ok(e0)
    }
}

/// Unified age-varying background mortality specification.
#[derive(Debug, Clone, PartialEq)]
pub enum MortalityModel {
    /// No external age-varying background mortality adjustment.
    None,
    /// Empirical actuarial life table with log-linear hazard interpolation.
    Table(MortalityTable),
    /// Parametric Gompertz–Makeham mortality curve (e.g., calibrated to CDC USALEEP).
    GompertzMakeham(GompertzMakeham),
}

impl MortalityModel {
    /// Evaluates instantaneous background mortality hazard `mu_bg(age)` at exact age `age >= 0`.
    pub fn hazard_at_age(&self, age: f64) -> Result<f64> {
        match self {
            Self::None => {
                if !age.is_finite() || age < 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("MortalityModel::hazard_at_age"),
                        detail: format!("age must be finite and >= 0, got {age}"),
                    });
                }
                Ok(0.0)
            }
            Self::Table(table) => table.hazard_at_age(age),
            Self::GompertzMakeham(gm) => gm.hazard_at_age(age),
        }
    }

    /// Evaluates the cycle death probability `q_bg = 1 - exp(-integral mu_bg)` over `[age, age + dt]`.
    pub fn cycle_death_prob(&self, age: f64, cycle_length: f64) -> Result<f64> {
        if !age.is_finite() || age < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MortalityModel::cycle_death_prob age"),
                detail: format!("age must be finite and >= 0, got {age}"),
            });
        }
        if !cycle_length.is_finite() || cycle_length <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MortalityModel::cycle_death_prob cycle_length"),
                detail: format!("cycle_length must be finite and > 0, got {cycle_length}"),
            });
        }
        match self {
            Self::None => Ok(0.0),
            Self::GompertzMakeham(gm) => {
                let cum_haz = gm.cumulative_hazard(age, age + cycle_length)?;
                Ok((-(-cum_haz).exp_m1()).clamp(0.0, 1.0))
            }
            Self::Table(table) => {
                let n_panels = ((cycle_length / 0.5).ceil() as usize).max(2);
                let mut err_flag: Option<MarkovceaError> = None;
                let cum_haz = integrate_gl16(age, age + cycle_length, n_panels, |u| {
                    match table.hazard_at_age(u) {
                        Ok(h) => h,
                        Err(e) => {
                            if err_flag.is_none() {
                                err_flag = Some(e);
                            }
                            0.0
                        }
                    }
                });
                if let Some(e) = err_flag {
                    return Err(e);
                }
                Ok((-(-cum_haz).exp_m1()).clamp(0.0, 1.0))
            }
        }
    }

    /// Evaluates the exact cycle-average background mortality hazard `mu_bg = -ln(1 - q_bg) / dt`
    /// over `[age, age + dt]`.
    pub fn cycle_average_hazard(&self, age: f64, cycle_length: f64) -> Result<f64> {
        match self {
            Self::None => Ok(0.0),
            Self::GompertzMakeham(gm) => {
                let cum_haz = gm.cumulative_hazard(age, age + cycle_length)?;
                if !cum_haz.is_finite() || cum_haz > 700.0 {
                    Ok(700.0 / cycle_length)
                } else {
                    Ok(cum_haz / cycle_length)
                }
            }
            Self::Table(_) => {
                let q = self.cycle_death_prob(age, cycle_length)?;
                if q >= 1.0 {
                    Ok(700.0 / cycle_length)
                } else {
                    Ok(-(-q).ln_1p() / cycle_length)
                }
            }
        }
    }
}

/// Rule for combining background mortality hazard with disease-specific state mortality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MortalityCombination {
    /// Additive excess mortality on the hazard scale: `mu_tot = mu_bg + mu_disease`.
    AdditiveHazard,
    /// Multiplicative standardized mortality ratio per state: `mu_tot = smr * mu_bg`.
    StandardizedMortalityRatio,
}

/// Configuration for calibrating a [`GompertzMakeham`] curve to an empirical life expectancy `e_0`
/// (such as CDC NCHS USALEEP census-tract estimates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsaleepCalibrationConfig {
    /// Target life expectancy at birth `e_0` (in years).
    pub target_life_expectancy: f64,
    /// Fixed Makeham baseline hazard `alpha >= 0`.
    pub alpha: f64,
    /// Fixed Gompertz exponential aging rate `gamma > 0`.
    pub gamma: f64,
    /// Upper age integration limit (default `120.0`).
    pub max_age: f64,
    /// Relative convergence tolerance on `beta` (default `1e-13`).
    pub tol: f64,
}

/// Calibrates the Gompertz scale parameter `beta` to match a target life expectancy `e_0`.
pub fn calibrate_gompertz_to_life_expectancy(
    config: &UsaleepCalibrationConfig,
) -> Result<GompertzMakeham> {
    if !config.target_life_expectancy.is_finite() || config.target_life_expectancy <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy::target_life_expectancy"),
            detail: format!(
                "target_life_expectancy must be finite and > 0, got {}",
                config.target_life_expectancy
            ),
        });
    }
    if !config.alpha.is_finite() || config.alpha < 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy::alpha"),
            detail: format!("alpha must be finite and >= 0, got {}", config.alpha),
        });
    }
    if !config.gamma.is_finite() || config.gamma <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy::gamma"),
            detail: format!("gamma must be finite and > 0, got {}", config.gamma),
        });
    }
    if !config.max_age.is_finite() || config.max_age <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy::max_age"),
            detail: format!("max_age must be finite and > 0, got {}", config.max_age),
        });
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy::tol"),
            detail: format!("tol must be finite and > 0, got {}", config.tol),
        });
    }

    let max_possible = if config.alpha > 0.0 {
        -(-config.alpha * config.max_age).exp_m1() / config.alpha
    } else {
        config.max_age
    };
    if config.target_life_expectancy >= max_possible {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_gompertz_to_life_expectancy"),
            detail: format!(
                "target life expectancy {} exceeds upper bound {:.6} implied by alpha={} and max_age={}",
                config.target_life_expectancy, max_possible, config.alpha, config.max_age
            ),
        });
    }

    let alpha = config.alpha;
    let gamma = config.gamma;
    let max_age = config.max_age;
    let target = config.target_life_expectancy;
    let n_panels = ((max_age / 2.0).ceil() as usize).max(16);

    let eval_f_df = |u: f64| -> (f64, f64) {
        let beta = u.exp();
        let e0 = integrate_gl16(0.0, max_age, n_panels, |x| {
            let gx = gamma * x;
            if gx > 700.0 {
                return 0.0;
            }
            let cum_haz = alpha * x + (beta / gamma) * gx.exp_m1();
            if cum_haz > 745.0 {
                0.0
            } else {
                (-cum_haz).exp()
            }
        });
        let de0_du = -integrate_gl16(0.0, max_age, n_panels, |x| {
            let gx = gamma * x;
            if gx > 700.0 {
                return 0.0;
            }
            let g_term = (beta / gamma) * gx.exp_m1();
            let cum_haz = alpha * x + g_term;
            if cum_haz > 745.0 {
                0.0
            } else {
                g_term * (-cum_haz).exp()
            }
        });
        (e0 - target, de0_du)
    };

    let mut u = (gamma.ln() - gamma * target).clamp(-40.0, 10.0);
    let mut u_lo = u;
    let mut u_hi = u;

    let (mut f_lo, _) = eval_f_df(u_lo);
    let mut expand = 0;
    while f_lo <= 0.0 && expand < 40 {
        u_lo -= 2.0;
        f_lo = eval_f_df(u_lo).0;
        expand += 1;
    }
    let (mut f_hi, _) = eval_f_df(u_hi);
    expand = 0;
    while f_hi >= 0.0 && expand < 40 {
        u_hi += 2.0;
        f_hi = eval_f_df(u_hi).0;
        expand += 1;
    }
    if f_lo <= 0.0 || f_hi >= 0.0 {
        return Err(MarkovceaError::ConvergenceFailed {
            algorithm: String::from("calibrate_gompertz_to_life_expectancy bracket"),
            iterations: 40,
            residual: f_lo.abs().min(f_hi.abs()),
        });
    }

    u = 0.5 * (u_lo + u_hi);
    let mut last_res = f64::INFINITY;
    for _ in 0..100 {
        let (f, df) = eval_f_df(u);
        last_res = f.abs();
        if f > 0.0 {
            u_lo = u;
        } else {
            u_hi = u;
        }
        if last_res <= 1.0e-14 * target || (u_hi - u_lo) <= config.tol {
            return GompertzMakeham::new(alpha, u.exp(), gamma);
        }
        let u_new = if df < -1.0e-30 && df.is_finite() {
            let cand = u - f / df;
            if cand > u_lo && cand < u_hi {
                cand
            } else {
                0.5 * (u_lo + u_hi)
            }
        } else {
            0.5 * (u_lo + u_hi)
        };
        let step = (u_new - u).abs();
        u = u_new;
        if step <= config.tol {
            return GompertzMakeham::new(alpha, u.exp(), gamma);
        }
    }

    Err(MarkovceaError::ConvergenceFailed {
        algorithm: String::from("calibrate_gompertz_to_life_expectancy"),
        iterations: 100,
        residual: last_res,
    })
}

/// Converts a matrix of instantaneous cause-specific hazards `H` (`H_ij >= 0` for `i != j`)
/// over cycle length `dt` into a row-stochastic transition probability matrix via the
/// exact single-jump competing-risk formula (Welton & Ades 2005).
pub fn competing_risks_to_probs(hazards: &Matrix, cycle_length: f64) -> Result<Matrix> {
    let s = hazards.nrows();
    if s < 2 || hazards.ncols() != s {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("competing_risks_to_probs"),
            expected: String::from("square SxS matrix with S >= 2"),
            actual: format!("{}x{}", hazards.nrows(), hazards.ncols()),
        });
    }
    if !cycle_length.is_finite() || cycle_length <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("competing_risks_to_probs::cycle_length"),
            detail: format!("cycle_length must be finite and > 0, got {cycle_length}"),
        });
    }

    let mut probs = Matrix::zeros(s, s);
    for i in 0..s {
        let mut h_tot = 0.0;
        for j in 0..s {
            if i == j {
                continue;
            }
            let hij = hazards.get(i, j)?;
            if !hij.is_finite() || hij < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("competing_risks_to_probs H[{i},{j}]"),
                    detail: format!("off-diagonal hazard must be finite and >= 0, got {hij}"),
                });
            }
            h_tot += hij;
        }
        let x = h_tot * cycle_length;
        let (stay, scale) = competing_risk_stay_and_scale(x);
        probs.set(i, i, stay)?;
        for j in 0..s {
            if i == j {
                continue;
            }
            let pij = (hazards.get(i, j)? * cycle_length) * scale;
            probs.set(i, j, pij)?;
        }
    }
    Ok(probs)
}

/// Converts a continuous-time generator matrix `Q` over cycle length `dt` into the exact
/// multi-jump transition matrix `P = exp(Q * dt)` (Higham 2005).
pub fn generator_to_probs(generator: &Matrix, cycle_length: f64) -> Result<Matrix> {
    let s = generator.nrows();
    if s < 2 || generator.ncols() != s {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("generator_to_probs"),
            expected: String::from("square SxS matrix with S >= 2"),
            actual: format!("{}x{}", generator.nrows(), generator.ncols()),
        });
    }
    if !cycle_length.is_finite() || cycle_length <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("generator_to_probs::cycle_length"),
            detail: format!("cycle_length must be finite and > 0, got {cycle_length}"),
        });
    }

    for i in 0..s {
        let mut row_sum = 0.0;
        for j in 0..s {
            let qij = generator.get(i, j)?;
            if i != j && qij < -1.0e-15 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("generator_to_probs Q[{i},{j}]"),
                    detail: format!("off-diagonal generator rate must be >= 0, got {qij}"),
                });
            }
            row_sum += qij;
        }
        if row_sum.abs() > 1.0e-10 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("generator_to_probs row {i}"),
                detail: format!("generator row sum must be 0, got {row_sum:.3e}"),
            });
        }
    }

    let scaled = generator.scale(cycle_length)?;
    let mut probs = matrix_exp(&scaled)?;

    for i in 0..s {
        let mut row_sum = 0.0;
        for j in 0..s {
            let mut val = probs.get(i, j)?;
            if val < -1.0e-12 {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("generator_to_probs exp(Q*dt)[{i},{j}]"),
                    value: val,
                });
            }
            if val < 0.0 {
                val = 0.0;
            }
            probs.set(i, j, val)?;
            row_sum += val;
        }
        if (row_sum - 1.0).abs() > 1.0e-10 {
            return Err(MarkovceaError::NonStochasticRow {
                row: i,
                sum: row_sum,
                tolerance: 1.0e-10,
            });
        }
        if (row_sum - 1.0).abs() > 1.0e-15 {
            for j in 0..s {
                let val = probs.get(i, j)? / row_sum;
                probs.set(i, j, val)?;
            }
        }
    }
    Ok(probs)
}

/// Single-transcendental competing-risk kernel returning `(stay_prob, (1 - exp(-x)) / x)`
/// with full IEEE-754 accuracy across all `x >= 0`.
#[inline]
pub(crate) fn competing_risk_stay_and_scale(x: f64) -> (f64, f64) {
    if x == 0.0 {
        (1.0, 1.0)
    } else if x >= 0.5 {
        let stay = (-x).exp();
        (stay, (1.0 - stay) / x)
    } else if x > 1.0e-8 {
        let em1 = (-x).exp_m1();
        (1.0 + em1, -em1 / x)
    } else {
        let stay = 1.0 + (-x).exp_m1();
        (stay, expm1_div(x))
    }
}

/// Zero-allocation flat-buffer version of [`competing_risks_to_probs`].
pub(crate) fn competing_risks_to_probs_flat(
    hazards_flat: &[f64],
    s: usize,
    cycle_length: f64,
    probs_flat: &mut [f64],
) -> Result<()> {
    for i in 0..s {
        let row_base = i * s;
        let mut h_tot = 0.0;
        for j in 0..s {
            if i == j {
                continue;
            }
            let hij = hazards_flat[row_base + j];
            if !hij.is_finite() || hij < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("competing_risks_to_probs H[{i},{j}]"),
                    detail: format!("off-diagonal hazard must be finite and >= 0, got {hij}"),
                });
            }
            h_tot += hij;
        }
        let x = h_tot * cycle_length;
        if x == 0.0 {
            probs_flat[row_base..row_base + s].fill(0.0);
            probs_flat[row_base + i] = 1.0;
            continue;
        }
        let (stay, scale) = competing_risk_stay_and_scale(x);
        for j in 0..s {
            probs_flat[row_base + j] = (hazards_flat[row_base + j] * cycle_length) * scale;
        }
        probs_flat[row_base + i] = stay;
    }
    Ok(())
}

/// Zero-allocation flat-buffer version of [`apply_background_mortality_to_matrix`].
pub(crate) fn apply_background_mortality_flat(
    base_flat: &[f64],
    s: usize,
    dead_state: usize,
    q_bg: f64,
    out_flat: &mut [f64],
) -> Result<()> {
    if !q_bg.is_finite() || !(0.0..=1.0).contains(&q_bg) {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("apply_background_mortality_flat::q_bg"),
            value: q_bg,
        });
    }
    let surv = 1.0 - q_bg;
    for i in 0..s {
        let row_base = i * s;
        let mut row_sum = 0.0;
        for j in 0..s {
            let pij = base_flat[row_base + j];
            if !pij.is_finite() || !(0.0..=1.0).contains(&pij) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("apply_background_mortality_flat base[{i},{j}]"),
                    value: pij,
                });
            }
            row_sum += pij;
        }
        if (row_sum - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::NonStochasticRow {
                row: i,
                sum: row_sum,
                tolerance: 1.0e-12,
            });
        }
        let p_dead = base_flat[row_base + dead_state];
        for j in 0..s {
            if j == dead_state {
                out_flat[row_base + j] = p_dead + (1.0 - p_dead) * q_bg;
            } else {
                out_flat[row_base + j] = base_flat[row_base + j] * surv;
            }
        }
    }
    Ok(())
}

/// Folds age-specific background mortality probability `q_bg` into absorbing state `dead_state`
/// of a baseline transition matrix while proportionally scaling non-death transitions.
pub fn apply_background_mortality_to_matrix(
    base_matrix: &Matrix,
    dead_state: usize,
    q_bg: f64,
) -> Result<Matrix> {
    let s = base_matrix.nrows();
    if s < 2 || base_matrix.ncols() != s {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("apply_background_mortality_to_matrix"),
            expected: String::from("square SxS matrix with S >= 2"),
            actual: format!("{}x{}", base_matrix.nrows(), base_matrix.ncols()),
        });
    }
    if dead_state >= s {
        return Err(MarkovceaError::IndexOutOfBounds {
            context: String::from("apply_background_mortality_to_matrix::dead_state"),
            index: dead_state,
            len: s,
        });
    }
    if !q_bg.is_finite() || !(0.0..=1.0).contains(&q_bg) {
        return Err(MarkovceaError::InvalidProbability {
            context: String::from("apply_background_mortality_to_matrix::q_bg"),
            value: q_bg,
        });
    }

    let surv = 1.0 - q_bg;
    let mut adj = Matrix::zeros(s, s);
    for i in 0..s {
        let mut row_sum = 0.0;
        for j in 0..s {
            let pij = base_matrix.get(i, j)?;
            if !pij.is_finite() || !(0.0..=1.0).contains(&pij) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("apply_background_mortality_to_matrix base[{i},{j}]"),
                    value: pij,
                });
            }
            row_sum += pij;
        }
        if (row_sum - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::NonStochasticRow {
                row: i,
                sum: row_sum,
                tolerance: 1.0e-12,
            });
        }
        let p_dead = base_matrix.get(i, dead_state)?;
        for j in 0..s {
            if j == dead_state {
                adj.set(i, j, p_dead + (1.0 - p_dead) * q_bg)?;
            } else {
                adj.set(i, j, base_matrix.get(i, j)? * surv)?;
            }
        }
    }
    Ok(adj)
}
