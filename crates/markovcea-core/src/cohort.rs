//! Time-varying discrete-time and continuous-time Markov cohort state-transition models
//! with half-cycle, life-table, and Simpson cycle corrections, discrete/continuous discounting,
//! and age-varying background mortality.

use crate::error::{MarkovceaError, Result};
use crate::linalg::{
    axpy_unrolled4, dormand_prince_rk45, dot_unrolled4, expm1_div, kahan_sum, Matrix,
};
use crate::mortality::{
    apply_background_mortality_flat, apply_background_mortality_to_matrix,
    competing_risk_stay_and_scale, competing_risks_to_probs, competing_risks_to_probs_flat,
    generator_to_probs, MortalityCombination, MortalityModel,
};

/// Within-cycle quadrature correction method for integrating continuous state occupancy
/// over discrete cycles (Sonnenberg & Beck 1993; Elbasha & Chhatwal 2016).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycleCorrection {
    /// No cycle correction (left-Riemann start-of-cycle approximation, `O(dt)`).
    None,
    /// Sonnenberg & Beck (1993) half-cycle / composite trapezoidal correction (`O(dt^2)`).
    HalfCycle,
    /// Life-table midpoint average `(s_t + s_{t+1}) / 2` per cycle (`O(dt^2)`).
    LifeTable,
    /// Composite Simpson's 1/3 (even `T`) and 1/3 + 3/8 (odd `T >= 3`) correction (`O(dt^4)`).
    Simpson,
}

/// Discounting convention for costs and health outcomes (QALYs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscountMethod {
    /// Discrete start-of-cycle discounting: `(1 + r)^(-t * dt)`.
    DiscreteStart,
    /// Discrete mid-cycle discounting: `(1 + r)^(-(t + 0.5) * dt)`.
    DiscreteMid,
    /// Discrete end-of-cycle discounting: `(1 + r)^(-(t + 1) * dt)`.
    DiscreteEnd,
    /// Exact continuous discounting with force of interest `delta = ln(1 + r)`.
    Continuous,
}

/// Relative treatment effect parameterization applied to baseline transition risks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TreatmentEffect {
    /// Multiplicative hazard ratio (`h_trt = hr * h_base`, `hr > 0`).
    HazardRatio(f64),
    /// Odds ratio (`logit(p_trt) = logit(p_base) + ln(or)`, `or > 0`).
    OddsRatio(f64),
    /// Relative risk (`p_trt = rr * p_base`, validated in `[0, 1]`).
    RelativeRisk(f64),
}

impl TreatmentEffect {
    /// Applies a relative treatment effect to a baseline probability `p0 in [0, 1]`.
    pub fn apply_to_prob(&self, p0: f64) -> Result<f64> {
        if !p0.is_finite() || !(0.0..=1.0).contains(&p0) {
            return Err(MarkovceaError::InvalidProbability {
                context: String::from("TreatmentEffect::apply_to_prob"),
                value: p0,
            });
        }
        match *self {
            Self::HazardRatio(hr) => {
                if !hr.is_finite() || hr <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("TreatmentEffect::HazardRatio"),
                        detail: format!("hr must be finite and > 0, got {hr}"),
                    });
                }
                if p0 == 0.0 {
                    return Ok(0.0);
                }
                if p0 == 1.0 {
                    return Ok(1.0);
                }
                Ok((-((hr * (-p0).ln_1p()).exp_m1())).clamp(0.0, 1.0))
            }
            Self::OddsRatio(or) => {
                if !or.is_finite() || or <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("TreatmentEffect::OddsRatio"),
                        detail: format!("or must be finite and > 0, got {or}"),
                    });
                }
                if p0 == 0.0 {
                    return Ok(0.0);
                }
                if p0 == 1.0 {
                    return Ok(1.0);
                }
                let num = or * p0;
                Ok((num / (1.0 - p0 + num)).clamp(0.0, 1.0))
            }
            Self::RelativeRisk(rr) => {
                if !rr.is_finite() || rr <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("TreatmentEffect::RelativeRisk"),
                        detail: format!("rr must be finite and > 0, got {rr}"),
                    });
                }
                let p1 = rr * p0;
                if !(0.0..=1.0).contains(&p1) {
                    return Err(MarkovceaError::InvalidProbability {
                        context: String::from("TreatmentEffect::RelativeRisk result"),
                        value: p1,
                    });
                }
                Ok(p1)
            }
        }
    }

    /// Applies a hazard ratio directly to an instantaneous baseline hazard `h0 >= 0`.
    pub fn apply_to_hazard(&self, h0: f64) -> Result<f64> {
        if !h0.is_finite() || h0 < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("TreatmentEffect::apply_to_hazard"),
                detail: format!("hazard must be finite and >= 0, got {h0}"),
            });
        }
        match *self {
            Self::HazardRatio(hr) => {
                if !hr.is_finite() || hr <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("TreatmentEffect::HazardRatio"),
                        detail: format!("hr must be finite and > 0, got {hr}"),
                    });
                }
                Ok(hr * h0)
            }
            Self::OddsRatio(_) | Self::RelativeRisk(_) => {
                let p0 = -(-h0).exp_m1();
                let p1 = self.apply_to_prob(p0)?;
                if p1 >= 1.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("TreatmentEffect::apply_to_hazard"),
                        detail: String::from(
                            "transformed probability reached 1.0 (infinite hazard)",
                        ),
                    });
                }
                Ok(-(-p1).ln_1p())
            }
        }
    }
}

/// Specification of transition dynamics across cycles `t = 0..T`.
#[derive(Debug, Clone, PartialEq)]
pub enum TransitionSource {
    /// Time-homogeneous row-stochastic probability matrix `P` (`S x S`).
    StaticMatrix(Matrix),
    /// Explicit sequence of `T` cycle-specific row-stochastic matrices `P(0), ..., P(T-1)`.
    TimeVaryingMatrices(Vec<Matrix>),
    /// Baseline cause-specific hazard matrix `H(t)` converted via exact competing risks.
    CompetingRiskHazards {
        /// Cycle-specific (length `T`) or static (length `1`) off-diagonal hazard matrices.
        hazards: Vec<Matrix>,
        /// Optional per-state SMRs when [`MortalityCombination::StandardizedMortalityRatio`] is active.
        state_smrs: Option<Vec<f64>>,
        /// Rule combining background mortality with disease hazards.
        mortality_combination: MortalityCombination,
    },
    /// Continuous-time generator matrix `Q(t)` converted via exact matrix exponential `exp(Q * dt)`.
    ContinuousGenerator {
        /// Cycle-specific (length `T`) or static (length `1`) generator matrices.
        generators: Vec<Matrix>,
    },
}

/// State occupancy rewards and optional one-time transition tolls for a single strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct StatePayoffs {
    /// Annualized cost rate per state (length `1`, `T`, or `T+1` vectors, each of length `S`).
    pub state_costs: Vec<Vec<f64>>,
    /// Annualized health utility (QALY/yr) per state (length `1`, `T`, or `T+1` vectors, each of length `S`).
    pub state_utilities: Vec<Vec<f64>>,
    /// Optional lump-sum entry cost at `t = 0` per state (length `S`).
    pub initial_costs: Option<Vec<f64>>,
    /// Optional one-time transition cost toll matrix (`S x S`) applied on `i -> j` transitions.
    pub transition_costs: Option<Matrix>,
    /// Optional one-time transition disutility/payoff toll matrix (`S x S`).
    pub transition_utilities: Option<Matrix>,
}

/// Complete specification of one competing healthcare decision strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategySpec {
    /// Human-readable strategy identifier (e.g., `"Standard of Care"`).
    pub name: String,
    /// Transition dynamics across the model time horizon.
    pub transitions: TransitionSource,
    /// Costs, utilities, and transition tolls associated with this strategy.
    pub payoffs: StatePayoffs,
}

/// Top-level time-varying Markov cohort health-economic evaluation model.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkovModel {
    /// Human-readable health state names (length `S >= 2`).
    pub state_names: Vec<String>,
    /// Optional index of the absorbing death state (`< S`).
    pub dead_state: Option<usize>,
    /// Initial state distribution `s_0` (length `S`, sums to `1.0`).
    pub initial_state: Vec<f64>,
    /// Number of discrete cycles `T >= 1`.
    pub n_cycles: usize,
    /// Cycle length `dt > 0` in years.
    pub cycle_length: f64,
    /// Baseline cohort age `a_0 >= 0` in years.
    pub start_age: f64,
    /// Annual effective discount rate for costs (`>= 0`).
    pub discount_rate_cost: f64,
    /// Annual effective discount rate for health outcomes (`>= 0`).
    pub discount_rate_qaly: f64,
    /// Within-cycle quadrature rule.
    pub cycle_correction: CycleCorrection,
    /// Discounting convention.
    pub discount_method: DiscountMethod,
    /// Age-varying background mortality model.
    pub background_mortality: MortalityModel,
    /// Competing decision strategies (`D >= 1`).
    pub strategies: Vec<StrategySpec>,
}

impl MarkovModel {
    /// Validates all structural, dimensional, and numerical invariants of the Markov model.
    pub fn validate(&self) -> Result<()> {
        let s = self.state_names.len();
        if s < 2 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::state_names"),
                detail: format!("require at least 2 health states, got {s}"),
            });
        }
        if let Some(dead) = self.dead_state {
            if dead >= s {
                return Err(MarkovceaError::IndexOutOfBounds {
                    context: String::from("MarkovModel::dead_state"),
                    index: dead,
                    len: s,
                });
            }
        }
        if self.initial_state.len() != s {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("MarkovModel::initial_state"),
                expected: format!("{s} state probabilities"),
                actual: format!("{}", self.initial_state.len()),
            });
        }
        let mut init_sum = 0.0;
        for (i, &p) in self.initial_state.iter().enumerate() {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("MarkovModel::initial_state[{i}]"),
                    value: p,
                });
            }
            init_sum += p;
        }
        if (init_sum - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::NonStochasticRow {
                row: 0,
                sum: init_sum,
                tolerance: 1.0e-12,
            });
        }
        if self.n_cycles == 0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::n_cycles"),
                detail: String::from("n_cycles must be >= 1"),
            });
        }
        if !self.cycle_length.is_finite() || self.cycle_length <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::cycle_length"),
                detail: format!(
                    "cycle_length must be finite and > 0, got {}",
                    self.cycle_length
                ),
            });
        }
        if !self.start_age.is_finite() || self.start_age < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::start_age"),
                detail: format!("start_age must be finite and >= 0, got {}", self.start_age),
            });
        }
        if !self.discount_rate_cost.is_finite() || self.discount_rate_cost < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::discount_rate_cost"),
                detail: format!(
                    "discount_rate_cost must be >= 0, got {}",
                    self.discount_rate_cost
                ),
            });
        }
        if !self.discount_rate_qaly.is_finite() || self.discount_rate_qaly < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MarkovModel::discount_rate_qaly"),
                detail: format!(
                    "discount_rate_qaly must be >= 0, got {}",
                    self.discount_rate_qaly
                ),
            });
        }
        if self.strategies.is_empty() {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("MarkovModel::strategies"),
            });
        }
        Ok(())
    }
}

/// Complete cycle-by-cycle Markov cohort occupancy trace for a single strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct CohortTrace {
    /// Strategy name.
    pub strategy_name: String,
    /// State-occupancy matrix of dimensions `(T + 1) x S`.
    pub occupancy: Matrix,
    /// Cycle-by-cycle undiscounted state cost flows (length `T + 1`).
    pub undiscounted_cost_flow: Vec<f64>,
    /// Cycle-by-cycle undiscounted utility flows (length `T + 1`).
    pub undiscounted_qaly_flow: Vec<f64>,
    /// Cycle-by-cycle discounted cost contributions.
    pub discounted_cost_series: Vec<f64>,
    /// Cycle-by-cycle discounted QALY contributions.
    pub discounted_qaly_series: Vec<f64>,
}

/// Deterministic expected cost, QALY, life-year, and trace output for one strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct CohortResult {
    /// Zero-based strategy index in [`MarkovModel::strategies`].
    pub strategy_index: usize,
    /// Strategy name.
    pub strategy_name: String,
    /// Total discounted expected cost per patient.
    pub total_cost: f64,
    /// Total discounted expected effectiveness (QALYs) per patient.
    pub total_qaly: f64,
    /// Total undiscounted expected cost per patient.
    pub undiscounted_cost: f64,
    /// Total undiscounted expected effectiveness (QALYs) per patient.
    pub undiscounted_qaly: f64,
    /// Total undiscounted expected life-years (time spent in non-dead states).
    pub life_years: f64,
    /// Full state-occupancy trace and reward flows.
    pub trace: CohortTrace,
}

/// Validates that `m` is an `s x s` row-stochastic transition matrix within `1e-12`,
/// and enforces absorbing behavior on `dead_state` if specified.
pub(crate) fn validate_stochastic_matrix(
    m: &Matrix,
    s: usize,
    dead_state: Option<usize>,
    context: &str,
) -> Result<()> {
    if m.nrows() != s || m.ncols() != s {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from(context),
            expected: format!("{s}x{s}"),
            actual: format!("{}x{}", m.nrows(), m.ncols()),
        });
    }
    for i in 0..s {
        let mut row_sum = 0.0;
        for j in 0..s {
            let p = m.get(i, j)?;
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("{context}[{i},{j}]"),
                    value: p,
                });
            }
            row_sum += p;
        }
        if (row_sum - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::NonStochasticRow {
                row: i,
                sum: row_sum,
                tolerance: 1.0e-12,
            });
        }
    }
    if let Some(dead) = dead_state {
        let p_stay = m.get(dead, dead)?;
        if (p_stay - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("{context} absorbing dead_state={dead}"),
                detail: format!("dead state must satisfy P[{dead},{dead}] == 1.0, got {p_stay}"),
            });
        }
    }
    Ok(())
}

/// Builds the cycle-by-cycle row-stochastic transition matrix for a single cycle `t` at `age_t`.
pub(crate) fn build_transition_matrix_for_cycle(
    model: &MarkovModel,
    strategy: &StrategySpec,
    cycle_index: usize,
    age_t: f64,
) -> Result<Matrix> {
    let s = model.state_names.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;
    let has_bg = !matches!(model.background_mortality, MortalityModel::None);

    match &strategy.transitions {
        TransitionSource::StaticMatrix(mat) => {
            validate_stochastic_matrix(mat, s, model.dead_state, "StaticMatrix")?;
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let q_bg = model.background_mortality.cycle_death_prob(age_t, dt)?;
                    return apply_background_mortality_to_matrix(mat, dead, q_bg);
                }
            }
            Ok(mat.clone())
        }
        TransitionSource::TimeVaryingMatrices(mats) => {
            if mats.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("TimeVaryingMatrices"),
                    expected: format!("{t_total} transition matrices"),
                    actual: format!("{}", mats.len()),
                });
            }
            let mat = &mats[cycle_index];
            validate_stochastic_matrix(mat, s, model.dead_state, "TimeVaryingMatrices")?;
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let q_bg = model.background_mortality.cycle_death_prob(age_t, dt)?;
                    return apply_background_mortality_to_matrix(mat, dead, q_bg);
                }
            }
            Ok(mat.clone())
        }
        TransitionSource::CompetingRiskHazards {
            hazards,
            state_smrs,
            mortality_combination,
        } => {
            if hazards.len() != 1 && hazards.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("CompetingRiskHazards::hazards"),
                    expected: format!("1 or {t_total} hazard matrices"),
                    actual: format!("{}", hazards.len()),
                });
            }
            let base_h = if hazards.len() == 1 {
                &hazards[0]
            } else {
                &hazards[cycle_index]
            };
            if base_h.nrows() != s || base_h.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("CompetingRiskHazards matrix"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", base_h.nrows(), base_h.ncols()),
                });
            }
            if let Some(dead) = model.dead_state {
                for j in 0..s {
                    if j != dead && base_h.get(dead, j)?.abs() > 1.0e-15 {
                        return Err(MarkovceaError::InvalidParameter {
                            context: format!("CompetingRiskHazards dead_state={dead}"),
                            detail: format!(
                                "absorbing dead state cannot have exit hazard H[{dead},{j}] = {}",
                                base_h.get(dead, j)?
                            ),
                        });
                    }
                }
            }
            let mut eff_h = base_h.clone();
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let mu_bg = model.background_mortality.cycle_average_hazard(age_t, dt)?;
                    match mortality_combination {
                        MortalityCombination::AdditiveHazard => {
                            for i in 0..s {
                                if i == dead {
                                    continue;
                                }
                                let h_dis = eff_h.get(i, dead)?;
                                eff_h.set(i, dead, h_dis + mu_bg)?;
                            }
                        }
                        MortalityCombination::StandardizedMortalityRatio => {
                            if let Some(smrs) = state_smrs {
                                if smrs.len() != s {
                                    return Err(MarkovceaError::InvalidDimension {
                                        context: String::from("CompetingRiskHazards::state_smrs"),
                                        expected: format!("{s}"),
                                        actual: format!("{}", smrs.len()),
                                    });
                                }
                                for (i, &smr) in smrs.iter().enumerate() {
                                    if !smr.is_finite() || smr < 0.0 {
                                        return Err(MarkovceaError::InvalidParameter {
                                            context: format!("state_smrs[{i}]"),
                                            detail: format!(
                                                "SMR must be finite and >= 0, got {smr}"
                                            ),
                                        });
                                    }
                                    if i == dead {
                                        continue;
                                    }
                                    eff_h.set(i, dead, smr * mu_bg)?;
                                }
                            } else {
                                for i in 0..s {
                                    if i == dead {
                                        continue;
                                    }
                                    eff_h.set(i, dead, mu_bg)?;
                                }
                            }
                        }
                    }
                }
            }
            competing_risks_to_probs(&eff_h, dt)
        }
        TransitionSource::ContinuousGenerator { generators } => {
            if generators.len() != 1 && generators.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("ContinuousGenerator::generators"),
                    expected: format!("1 or {t_total} generator matrices"),
                    actual: format!("{}", generators.len()),
                });
            }
            let base_q = if generators.len() == 1 {
                &generators[0]
            } else {
                &generators[cycle_index]
            };
            if base_q.nrows() != s || base_q.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("ContinuousGenerator matrix"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", base_q.nrows(), base_q.ncols()),
                });
            }
            if let Some(dead) = model.dead_state {
                for j in 0..s {
                    if j != dead && base_q.get(dead, j)?.abs() > 1.0e-15 {
                        return Err(MarkovceaError::InvalidParameter {
                            context: format!("ContinuousGenerator dead_state={dead}"),
                            detail: format!(
                                "absorbing dead state cannot have exit rate Q[{dead},{j}] = {}",
                                base_q.get(dead, j)?
                            ),
                        });
                    }
                }
            }
            let mut eff_q = base_q.clone();
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let mu_bg = model.background_mortality.cycle_average_hazard(age_t, dt)?;
                    for i in 0..s {
                        if i == dead {
                            continue;
                        }
                        let q_id = eff_q.get(i, dead)?;
                        let q_ii = eff_q.get(i, i)?;
                        eff_q.set(i, dead, q_id + mu_bg)?;
                        eff_q.set(i, i, q_ii - mu_bg)?;
                    }
                }
            }
            generator_to_probs(&eff_q, dt)
        }
    }
}

/// Zero-allocation flat-buffer version of [`build_transition_matrix_for_cycle`].
///
/// Writes the `S x S` row-stochastic transition matrix for `cycle_index` at `age_t`
/// directly into `out_flat` (length `S * S`), using `work_flat` (length `S * S`) as scratch.
pub(crate) fn build_transition_matrix_for_cycle_flat(
    model: &MarkovModel,
    strategy: &StrategySpec,
    cycle_index: usize,
    age_t: f64,
    work_flat: &mut [f64],
    out_flat: &mut [f64],
) -> Result<()> {
    let s = model.state_names.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;
    let has_bg = !matches!(model.background_mortality, MortalityModel::None);

    let check_stochastic_flat = |flat: &[f64], ctx: &str| -> Result<()> {
        for i in 0..s {
            let row_base = i * s;
            let mut row_sum = 0.0;
            for j in 0..s {
                let p = flat[row_base + j];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(MarkovceaError::InvalidProbability {
                        context: format!("{ctx}[{i},{j}]"),
                        value: p,
                    });
                }
                row_sum += p;
            }
            if (row_sum - 1.0).abs() > 1.0e-12 {
                return Err(MarkovceaError::NonStochasticRow {
                    row: i,
                    sum: row_sum,
                    tolerance: 1.0e-12,
                });
            }
        }
        if let Some(dead) = model.dead_state {
            let p_stay = flat[dead * s + dead];
            if (p_stay - 1.0).abs() > 1.0e-12 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("{ctx} absorbing dead_state={dead}"),
                    detail: format!(
                        "dead state must satisfy P[{dead},{dead}] == 1.0, got {p_stay}"
                    ),
                });
            }
        }
        Ok(())
    };

    match &strategy.transitions {
        TransitionSource::StaticMatrix(mat) => {
            if mat.nrows() != s || mat.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("StaticMatrix"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", mat.nrows(), mat.ncols()),
                });
            }
            let base = mat.as_slice();
            check_stochastic_flat(base, "StaticMatrix")?;
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let q_bg = model.background_mortality.cycle_death_prob(age_t, dt)?;
                    return apply_background_mortality_flat(base, s, dead, q_bg, out_flat);
                }
            }
            out_flat[..s * s].copy_from_slice(base);
            Ok(())
        }
        TransitionSource::TimeVaryingMatrices(mats) => {
            if mats.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("TimeVaryingMatrices"),
                    expected: format!("{t_total} transition matrices"),
                    actual: format!("{}", mats.len()),
                });
            }
            let mat = &mats[cycle_index];
            if mat.nrows() != s || mat.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("TimeVaryingMatrices"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", mat.nrows(), mat.ncols()),
                });
            }
            let base = mat.as_slice();
            check_stochastic_flat(base, "TimeVaryingMatrices")?;
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let q_bg = model.background_mortality.cycle_death_prob(age_t, dt)?;
                    return apply_background_mortality_flat(base, s, dead, q_bg, out_flat);
                }
            }
            out_flat[..s * s].copy_from_slice(base);
            Ok(())
        }
        TransitionSource::CompetingRiskHazards {
            hazards,
            state_smrs,
            mortality_combination,
        } => {
            if hazards.len() != 1 && hazards.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("CompetingRiskHazards::hazards"),
                    expected: format!("1 or {t_total} hazard matrices"),
                    actual: format!("{}", hazards.len()),
                });
            }
            let base_h = if hazards.len() == 1 {
                &hazards[0]
            } else {
                &hazards[cycle_index]
            };
            if base_h.nrows() != s || base_h.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("CompetingRiskHazards matrix"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", base_h.nrows(), base_h.ncols()),
                });
            }
            let base_slice = base_h.as_slice();
            if let Some(dead) = model.dead_state {
                for j in 0..s {
                    if j != dead && base_slice[dead * s + j].abs() > 1.0e-15 {
                        return Err(MarkovceaError::InvalidParameter {
                            context: format!("CompetingRiskHazards dead_state={dead}"),
                            detail: format!(
                                "absorbing dead state cannot have exit hazard H[{dead},{j}] = {}",
                                base_slice[dead * s + j]
                            ),
                        });
                    }
                }
            }
            work_flat[..s * s].copy_from_slice(base_slice);
            if has_bg {
                if let Some(dead) = model.dead_state {
                    let mu_bg = model.background_mortality.cycle_average_hazard(age_t, dt)?;
                    match mortality_combination {
                        MortalityCombination::AdditiveHazard => {
                            for i in 0..s {
                                if i != dead {
                                    work_flat[i * s + dead] += mu_bg;
                                }
                            }
                        }
                        MortalityCombination::StandardizedMortalityRatio => {
                            if let Some(smrs) = state_smrs {
                                if smrs.len() != s {
                                    return Err(MarkovceaError::InvalidDimension {
                                        context: String::from("CompetingRiskHazards::state_smrs"),
                                        expected: format!("{s}"),
                                        actual: format!("{}", smrs.len()),
                                    });
                                }
                                for (i, &smr) in smrs.iter().enumerate() {
                                    if !smr.is_finite() || smr < 0.0 {
                                        return Err(MarkovceaError::InvalidParameter {
                                            context: format!("state_smrs[{i}]"),
                                            detail: format!(
                                                "SMR must be finite and >= 0, got {smr}"
                                            ),
                                        });
                                    }
                                    if i != dead {
                                        work_flat[i * s + dead] = smr * mu_bg;
                                    }
                                }
                            } else {
                                for i in 0..s {
                                    if i != dead {
                                        work_flat[i * s + dead] = mu_bg;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            competing_risks_to_probs_flat(&work_flat[..s * s], s, dt, &mut out_flat[..s * s])
        }
        TransitionSource::ContinuousGenerator { .. } => {
            let mat = build_transition_matrix_for_cycle(model, strategy, cycle_index, age_t)?;
            out_flat[..s * s].copy_from_slice(mat.as_slice());
            Ok(())
        }
    }
}

/// Builds all `T` cycle transition matrices for a strategy under cohort baseline age.
pub(crate) fn build_cycle_matrices(
    model: &MarkovModel,
    strategy: &StrategySpec,
) -> Result<Vec<Matrix>> {
    let mut mats = Vec::with_capacity(model.n_cycles);
    for t in 0..model.n_cycles {
        let age_t = model.start_age + (t as f64) * model.cycle_length;
        mats.push(build_transition_matrix_for_cycle(
            model, strategy, t, age_t,
        )?);
    }
    Ok(mats)
}

/// Resolves and validates a payoff schedule (length `1`, `T`, or `T + 1`) to length `T + 1`.
pub(crate) fn resolve_payoff_schedule<'a>(
    schedule: &'a [Vec<f64>],
    n_cycles: usize,
    n_states: usize,
    context: &str,
) -> Result<Vec<&'a [f64]>> {
    if schedule.len() != 1 && schedule.len() != n_cycles && schedule.len() != n_cycles + 1 {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from(context),
            expected: format!("1, {n_cycles}, or {} rows", n_cycles + 1),
            actual: format!("{} rows", schedule.len()),
        });
    }
    for (r, row) in schedule.iter().enumerate() {
        if row.len() != n_states {
            return Err(MarkovceaError::InvalidDimension {
                context: format!("{context}[{r}]"),
                expected: format!("{n_states} states"),
                actual: format!("{} states", row.len()),
            });
        }
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("{context}[{r}][{c}]"),
                    value: v,
                });
            }
        }
    }

    let mut out = Vec::with_capacity(n_cycles + 1);
    for k in 0..=n_cycles {
        let idx = if schedule.len() == 1 {
            0
        } else if k < schedule.len() {
            k
        } else {
            schedule.len() - 1
        };
        out.push(schedule[idx].as_slice());
    }
    Ok(out)
}

/// Validates optional `S`-length initial cost vector and optional `S x S` toll matrices.
pub(crate) fn validate_payoff_extras(payoffs: &StatePayoffs, s: usize) -> Result<()> {
    if let Some(init) = &payoffs.initial_costs {
        if init.len() != s {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("StatePayoffs::initial_costs"),
                expected: format!("{s}"),
                actual: format!("{}", init.len()),
            });
        }
        for (i, &v) in init.iter().enumerate() {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("StatePayoffs::initial_costs[{i}]"),
                    value: v,
                });
            }
        }
    }
    if let Some(tc) = &payoffs.transition_costs {
        if tc.nrows() != s || tc.ncols() != s {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("StatePayoffs::transition_costs"),
                expected: format!("{s}x{s}"),
                actual: format!("{}x{}", tc.nrows(), tc.ncols()),
            });
        }
    }
    if let Some(tu) = &payoffs.transition_utilities {
        if tu.nrows() != s || tu.ncols() != s {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("StatePayoffs::transition_utilities"),
                expected: format!("{s}x{s}"),
                actual: format!("{}x{}", tu.nrows(), tu.ncols()),
            });
        }
    }
    Ok(())
}

/// Computes discrete discount factor at cycle `k` under `method`.
pub(crate) fn discrete_discount_factor(
    rate: f64,
    dt: f64,
    cycle: usize,
    method: DiscountMethod,
) -> f64 {
    if rate == 0.0 {
        return 1.0;
    }
    let shift = match method {
        DiscountMethod::DiscreteStart | DiscountMethod::Continuous => 0.0,
        DiscountMethod::DiscreteMid => 0.5,
        DiscountMethod::DiscreteEnd => 1.0,
    };
    let exponent = -((cycle as f64) + shift) * dt;
    (1.0 + rate).powf(exponent)
}

/// Computes the exact continuous-discounting integrated weight over `[cycle*dt, (cycle+1)*dt]`.
pub(crate) fn continuous_cycle_weight(rate: f64, dt: f64, cycle: usize) -> f64 {
    if rate == 0.0 {
        return dt;
    }
    let delta = rate.ln_1p();
    (-delta * (cycle as f64) * dt).exp() * dt * expm1_div(delta * dt)
}

/// Computes discount factor applied to a one-time transition toll during cycle `t`.
pub(crate) fn transition_toll_discount(
    rate: f64,
    dt: f64,
    cycle: usize,
    method: DiscountMethod,
) -> f64 {
    if rate == 0.0 {
        return 1.0;
    }
    let shift = match method {
        DiscountMethod::DiscreteStart => 0.0,
        DiscountMethod::DiscreteMid | DiscountMethod::Continuous => 0.5,
        DiscountMethod::DiscreteEnd => 1.0,
    };
    (1.0 + rate).powf(-((cycle as f64) + shift) * dt)
}

/// Fills nodal quadrature weights `omega_k * dt` for `k = 0..=T` into `w` (`len == n_cycles + 1`).
pub(crate) fn fill_nodal_quadrature_weights(
    n_cycles: usize,
    dt: f64,
    correction: CycleCorrection,
    w: &mut [f64],
) {
    w[..=n_cycles].fill(0.0);
    match correction {
        CycleCorrection::None => {
            for item in w.iter_mut().take(n_cycles) {
                *item = dt;
            }
        }
        CycleCorrection::HalfCycle | CycleCorrection::LifeTable => {
            w[0] = 0.5 * dt;
            for item in w.iter_mut().take(n_cycles).skip(1) {
                *item = dt;
            }
            w[n_cycles] = 0.5 * dt;
        }
        CycleCorrection::Simpson => {
            if n_cycles == 1 {
                w[0] = 0.5 * dt;
                w[1] = 0.5 * dt;
            } else if n_cycles.is_multiple_of(2) {
                w[0] = dt / 3.0;
                w[n_cycles] = dt / 3.0;
                for (k, slot) in w.iter_mut().enumerate().take(n_cycles).skip(1) {
                    *slot = if k % 2 == 1 {
                        4.0 * dt / 3.0
                    } else {
                        2.0 * dt / 3.0
                    };
                }
            } else {
                let split = n_cycles - 3;
                if split >= 2 {
                    w[0] += dt / 3.0;
                    w[split] += dt / 3.0;
                    for (k, slot) in w.iter_mut().enumerate().take(split).skip(1) {
                        *slot += if k % 2 == 1 {
                            4.0 * dt / 3.0
                        } else {
                            2.0 * dt / 3.0
                        };
                    }
                }
                w[split] += 3.0 * dt / 8.0;
                w[split + 1] += 9.0 * dt / 8.0;
                w[split + 2] += 9.0 * dt / 8.0;
                w[n_cycles] += 3.0 * dt / 8.0;
            }
        }
    }
}

/// Computes nodal quadrature weights `omega_k * dt` for `k = 0..=T` for nodal rules
/// (`None`, `HalfCycle`, `Simpson`).
pub(crate) fn nodal_quadrature_weights(
    n_cycles: usize,
    dt: f64,
    correction: CycleCorrection,
) -> Vec<f64> {
    let mut w = vec![0.0; n_cycles + 1];
    fill_nodal_quadrature_weights(n_cycles, dt, correction, &mut w);
    w
}

struct QuadratureParams {
    n_cycles: usize,
    dt: f64,
    rate: f64,
    correction: CycleCorrection,
    method: DiscountMethod,
}

/// Evaluates discounted state-occupancy reward series for a single reward channel (`C`, `E`, or `LY`).
fn integrate_state_rewards(
    occupancy: &Matrix,
    schedule: &[&[f64]],
    flows: &[f64],
    qp: &QuadratureParams,
) -> Result<(Vec<f64>, f64)> {
    let s = occupancy.ncols();
    match qp.correction {
        CycleCorrection::None => {
            let mut series = Vec::with_capacity(qp.n_cycles);
            for (k, &flow_k) in flows.iter().enumerate().take(qp.n_cycles) {
                let w = match qp.method {
                    DiscountMethod::Continuous => continuous_cycle_weight(qp.rate, qp.dt, k),
                    _ => qp.dt * discrete_discount_factor(qp.rate, qp.dt, k, qp.method),
                };
                series.push(w * flow_k);
            }
            let total = kahan_sum(&series);
            Ok((series, total))
        }
        CycleCorrection::LifeTable => {
            let mut series = Vec::with_capacity(qp.n_cycles);
            for (k, &payoffs_k) in schedule.iter().enumerate().take(qp.n_cycles) {
                let row_k = occupancy.row(k)?;
                let row_next = occupancy.row(k + 1)?;
                let mut mid_flow = 0.0;
                for j in 0..s {
                    mid_flow += 0.5 * (row_k[j] + row_next[j]) * payoffs_k[j];
                }
                let w = match qp.method {
                    DiscountMethod::Continuous => continuous_cycle_weight(qp.rate, qp.dt, k),
                    _ => qp.dt * discrete_discount_factor(qp.rate, qp.dt, k, qp.method),
                };
                series.push(w * mid_flow);
            }
            let total = kahan_sum(&series);
            Ok((series, total))
        }
        CycleCorrection::HalfCycle | CycleCorrection::Simpson => {
            let weights = nodal_quadrature_weights(qp.n_cycles, qp.dt, qp.correction);
            let mut series = Vec::with_capacity(qp.n_cycles + 1);
            for k in 0..=qp.n_cycles {
                let disc = discrete_discount_factor(qp.rate, qp.dt, k, qp.method);
                series.push(weights[k] * disc * flows[k]);
            }
            let total = kahan_sum(&series);
            Ok((series, total))
        }
    }
}

/// Evaluates a single strategy `strategy_index` in `model` deterministically.
pub fn run_cohort(model: &MarkovModel, strategy_index: usize) -> Result<CohortResult> {
    model.validate()?;
    if strategy_index >= model.strategies.len() {
        return Err(MarkovceaError::IndexOutOfBounds {
            context: String::from("run_cohort::strategy_index"),
            index: strategy_index,
            len: model.strategies.len(),
        });
    }

    let strategy = &model.strategies[strategy_index];
    let s = model.state_names.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;

    let cost_sched = resolve_payoff_schedule(
        &strategy.payoffs.state_costs,
        t_total,
        s,
        "StatePayoffs::state_costs",
    )?;
    let util_sched = resolve_payoff_schedule(
        &strategy.payoffs.state_utilities,
        t_total,
        s,
        "StatePayoffs::state_utilities",
    )?;
    validate_payoff_extras(&strategy.payoffs, s)?;

    let matrices = build_cycle_matrices(model, strategy)?;

    let mut occupancy = Matrix::zeros(t_total + 1, s);
    occupancy.as_mut_slice()[..s].copy_from_slice(&model.initial_state);
    for (t, mat) in matrices.iter().enumerate() {
        let occ_slice = occupancy.as_mut_slice();
        let (prev_part, next_part) = occ_slice.split_at_mut((t + 1) * s);
        let prev_row = &prev_part[t * s..(t + 1) * s];
        let next_row = &mut next_part[..s];
        mat.vec_matmul_into(prev_row, next_row)?;
    }

    let mut undiscounted_cost_flow = Vec::with_capacity(t_total + 1);
    let mut undiscounted_qaly_flow = Vec::with_capacity(t_total + 1);
    let mut ly_flow = Vec::with_capacity(t_total + 1);
    let ly_indicator: Vec<f64> = (0..s)
        .map(|j| {
            if model.dead_state == Some(j) {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let ly_sched: Vec<&[f64]> = vec![ly_indicator.as_slice(); t_total + 1];

    for k in 0..=t_total {
        let occ = occupancy.row(k)?;
        let fc = dot_unrolled4(occ, cost_sched[k]);
        let fe = dot_unrolled4(occ, util_sched[k]);
        let fly = dot_unrolled4(occ, &ly_indicator);
        undiscounted_cost_flow.push(fc);
        undiscounted_qaly_flow.push(fe);
        ly_flow.push(fly);
    }

    let (discounted_cost_series, disc_state_cost) = integrate_state_rewards(
        &occupancy,
        &cost_sched,
        &undiscounted_cost_flow,
        &QuadratureParams {
            n_cycles: t_total,
            dt,
            rate: model.discount_rate_cost,
            correction: model.cycle_correction,
            method: model.discount_method,
        },
    )?;
    let (discounted_qaly_series, disc_state_qaly) = integrate_state_rewards(
        &occupancy,
        &util_sched,
        &undiscounted_qaly_flow,
        &QuadratureParams {
            n_cycles: t_total,
            dt,
            rate: model.discount_rate_qaly,
            correction: model.cycle_correction,
            method: model.discount_method,
        },
    )?;
    let (_, undisc_state_cost) = integrate_state_rewards(
        &occupancy,
        &cost_sched,
        &undiscounted_cost_flow,
        &QuadratureParams {
            n_cycles: t_total,
            dt,
            rate: 0.0,
            correction: model.cycle_correction,
            method: model.discount_method,
        },
    )?;
    let (_, undisc_state_qaly) = integrate_state_rewards(
        &occupancy,
        &util_sched,
        &undiscounted_qaly_flow,
        &QuadratureParams {
            n_cycles: t_total,
            dt,
            rate: 0.0,
            correction: model.cycle_correction,
            method: model.discount_method,
        },
    )?;
    let (_, life_years) = integrate_state_rewards(
        &occupancy,
        &ly_sched,
        &ly_flow,
        &QuadratureParams {
            n_cycles: t_total,
            dt,
            rate: 0.0,
            correction: model.cycle_correction,
            method: model.discount_method,
        },
    )?;

    let init_cost = if let Some(c0) = &strategy.payoffs.initial_costs {
        let mut sum = 0.0;
        for (&p0, &c_init) in model.initial_state.iter().zip(c0.iter()) {
            sum += p0 * c_init;
        }
        sum
    } else {
        0.0
    };

    let mut disc_trans_cost_terms = Vec::with_capacity(t_total);
    let mut undisc_trans_cost_terms = Vec::with_capacity(t_total);
    let mut disc_trans_qaly_terms = Vec::with_capacity(t_total);
    let mut undisc_trans_qaly_terms = Vec::with_capacity(t_total);

    if strategy.payoffs.transition_costs.is_some()
        || strategy.payoffs.transition_utilities.is_some()
    {
        for (t, mat) in matrices.iter().enumerate() {
            let occ_t = occupancy.row(t)?;
            if let Some(tc) = &strategy.payoffs.transition_costs {
                let mut toll = 0.0;
                for (i, &si) in occ_t.iter().enumerate().take(s) {
                    if si == 0.0 {
                        continue;
                    }
                    let p_row = mat.row(i)?;
                    let tc_row = tc.row(i)?;
                    for j in 0..s {
                        toll += si * p_row[j] * tc_row[j];
                    }
                }
                let disc = transition_toll_discount(
                    model.discount_rate_cost,
                    dt,
                    t,
                    model.discount_method,
                );
                disc_trans_cost_terms.push(disc * toll);
                undisc_trans_cost_terms.push(toll);
            }
            if let Some(tu) = &strategy.payoffs.transition_utilities {
                let mut toll = 0.0;
                for (i, &si) in occ_t.iter().enumerate().take(s) {
                    if si == 0.0 {
                        continue;
                    }
                    let p_row = mat.row(i)?;
                    let tu_row = tu.row(i)?;
                    for j in 0..s {
                        toll += si * p_row[j] * tu_row[j];
                    }
                }
                let disc = transition_toll_discount(
                    model.discount_rate_qaly,
                    dt,
                    t,
                    model.discount_method,
                );
                disc_trans_qaly_terms.push(disc * toll);
                undisc_trans_qaly_terms.push(toll);
            }
        }
    }

    let total_cost = init_cost + disc_state_cost + kahan_sum(&disc_trans_cost_terms);
    let undiscounted_cost = init_cost + undisc_state_cost + kahan_sum(&undisc_trans_cost_terms);
    let total_qaly = disc_state_qaly + kahan_sum(&disc_trans_qaly_terms);
    let undiscounted_qaly = undisc_state_qaly + kahan_sum(&undisc_trans_qaly_terms);

    Ok(CohortResult {
        strategy_index,
        strategy_name: strategy.name.clone(),
        total_cost,
        total_qaly,
        undiscounted_cost,
        undiscounted_qaly,
        life_years,
        trace: CohortTrace {
            strategy_name: strategy.name.clone(),
            occupancy,
            undiscounted_cost_flow,
            undiscounted_qaly_flow,
            discounted_cost_series,
            discounted_qaly_series,
        },
    })
}

/// Evaluates all competing strategies in `model` deterministically.
pub fn run_all_strategies(model: &MarkovModel) -> Result<Vec<CohortResult>> {
    model.validate()?;
    let mut results = Vec::with_capacity(model.strategies.len());
    for d in 0..model.strategies.len() {
        results.push(run_cohort(model, d)?);
    }
    Ok(results)
}

/// Reusable contiguous flat-buffer workspace for zero-allocation Markov cohort evaluations
/// inside high-throughput PSA loops (`100,000+` draws).
///
/// Caches precomputed discount/quadrature weights and cycle-by-cycle background mortality
/// schedules so repeated evaluations across strategies and PSA draws perform zero heap
/// allocations and zero redundant `powf`/`exp` calculations.
#[derive(Debug, Clone, Default)]
pub struct CohortWorkspace {
    cur_occ: Vec<f64>,
    next_occ: Vec<f64>,
    p_flat: Vec<f64>,
    work_flat: Vec<f64>,
    static_row_htot: Vec<f64>,
    quad_w: Vec<f64>,
    cost_weights: Vec<f64>,
    qaly_weights: Vec<f64>,
    cost_toll_disc: Vec<f64>,
    qaly_toll_disc: Vec<f64>,
    bg_prob: Vec<f64>,
    bg_hazard: Vec<f64>,
    cached_quad_key: Option<(usize, u64, u64, u64, CycleCorrection, DiscountMethod)>,
    cached_gm_key: Option<(usize, u64, u64, u64, u64, u64)>,
}

impl CohortWorkspace {
    /// Creates an empty reusable cohort workspace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resizes internal flat buffers if needed to accommodate `s` states and `t_total` cycles.
    pub fn ensure_capacity(&mut self, s: usize, t_total: usize) {
        if self.cur_occ.len() < s {
            self.cur_occ.resize(s, 0.0);
            self.next_occ.resize(s, 0.0);
            self.static_row_htot.resize(s, 0.0);
        }
        let ss = s * s;
        if self.p_flat.len() < ss {
            self.p_flat.resize(ss, 0.0);
            self.work_flat.resize(ss, 0.0);
        }
        let tp1 = t_total + 1;
        if self.quad_w.len() < tp1 {
            self.quad_w.resize(tp1, 0.0);
            self.cost_weights.resize(tp1, 0.0);
            self.qaly_weights.resize(tp1, 0.0);
        }
        if self.cost_toll_disc.len() < t_total {
            self.cost_toll_disc.resize(t_total, 0.0);
            self.qaly_toll_disc.resize(t_total, 0.0);
            self.bg_prob.resize(t_total, 0.0);
            self.bg_hazard.resize(t_total, 0.0);
        }
    }

    fn prepare_for_model(&mut self, model: &MarkovModel) -> Result<()> {
        let s = model.state_names.len();
        let t_total = model.n_cycles;
        let dt = model.cycle_length;
        self.ensure_capacity(s, t_total);

        let quad_key = (
            t_total,
            dt.to_bits(),
            model.discount_rate_cost.to_bits(),
            model.discount_rate_qaly.to_bits(),
            model.cycle_correction,
            model.discount_method,
        );
        if self.cached_quad_key != Some(quad_key) {
            fill_nodal_quadrature_weights(t_total, dt, model.cycle_correction, &mut self.quad_w);
            match model.cycle_correction {
                CycleCorrection::None | CycleCorrection::LifeTable => {
                    for t in 0..t_total {
                        self.cost_weights[t] = match model.discount_method {
                            DiscountMethod::Continuous => {
                                continuous_cycle_weight(model.discount_rate_cost, dt, t)
                            }
                            _ => {
                                dt * discrete_discount_factor(
                                    model.discount_rate_cost,
                                    dt,
                                    t,
                                    model.discount_method,
                                )
                            }
                        };
                        self.qaly_weights[t] = match model.discount_method {
                            DiscountMethod::Continuous => {
                                continuous_cycle_weight(model.discount_rate_qaly, dt, t)
                            }
                            _ => {
                                dt * discrete_discount_factor(
                                    model.discount_rate_qaly,
                                    dt,
                                    t,
                                    model.discount_method,
                                )
                            }
                        };
                    }
                    self.cost_weights[t_total] = 0.0;
                    self.qaly_weights[t_total] = 0.0;
                }
                CycleCorrection::HalfCycle | CycleCorrection::Simpson => {
                    for k in 0..=t_total {
                        self.cost_weights[k] = self.quad_w[k]
                            * discrete_discount_factor(
                                model.discount_rate_cost,
                                dt,
                                k,
                                model.discount_method,
                            );
                        self.qaly_weights[k] = self.quad_w[k]
                            * discrete_discount_factor(
                                model.discount_rate_qaly,
                                dt,
                                k,
                                model.discount_method,
                            );
                    }
                }
            }
            for t in 0..t_total {
                self.cost_toll_disc[t] = transition_toll_discount(
                    model.discount_rate_cost,
                    dt,
                    t,
                    model.discount_method,
                );
                self.qaly_toll_disc[t] = transition_toll_discount(
                    model.discount_rate_qaly,
                    dt,
                    t,
                    model.discount_method,
                );
            }
            self.cached_quad_key = Some(quad_key);
        }

        match &model.background_mortality {
            MortalityModel::None => {
                self.cached_gm_key = None;
            }
            MortalityModel::GompertzMakeham(gm) => {
                let gm_key = (
                    t_total,
                    model.start_age.to_bits(),
                    dt.to_bits(),
                    gm.alpha.to_bits(),
                    gm.beta.to_bits(),
                    gm.gamma.to_bits(),
                );
                if self.cached_gm_key != Some(gm_key) {
                    for t in 0..t_total {
                        let age_t = model.start_age + (t as f64) * dt;
                        let cum_haz = gm.cumulative_hazard(age_t, age_t + dt)?;
                        self.bg_hazard[t] = if !cum_haz.is_finite() || cum_haz > 700.0 {
                            700.0 / dt
                        } else {
                            cum_haz / dt
                        };
                        self.bg_prob[t] = (-(-cum_haz).exp_m1()).clamp(0.0, 1.0);
                    }
                    self.cached_gm_key = Some(gm_key);
                }
            }
            MortalityModel::Table(_) => {
                self.cached_gm_key = None;
                for t in 0..t_total {
                    let age_t = model.start_age + (t as f64) * dt;
                    let q = model.background_mortality.cycle_death_prob(age_t, dt)?;
                    self.bg_prob[t] = q;
                    self.bg_hazard[t] = if q >= 1.0 {
                        700.0 / dt
                    } else {
                        -(-q).ln_1p() / dt
                    };
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn validate_schedule_no_alloc(
    schedule: &[Vec<f64>],
    n_cycles: usize,
    n_states: usize,
    context: &str,
) -> Result<()> {
    if schedule.len() != 1 && schedule.len() != n_cycles && schedule.len() != n_cycles + 1 {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from(context),
            expected: format!("1, {n_cycles}, or {} rows", n_cycles + 1),
            actual: format!("{} rows", schedule.len()),
        });
    }
    for (r, row) in schedule.iter().enumerate() {
        if row.len() != n_states {
            return Err(MarkovceaError::InvalidDimension {
                context: format!("{context}[{r}]"),
                expected: format!("{n_states} states"),
                actual: format!("{} states", row.len()),
            });
        }
        for (c, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("{context}[{r}][{c}]"),
                    value: v,
                });
            }
        }
    }
    Ok(())
}

#[inline]
fn schedule_row_at(schedule: &[Vec<f64>], k: usize) -> &[f64] {
    if schedule.len() == 1 {
        &schedule[0]
    } else if k < schedule.len() {
        &schedule[k]
    } else {
        &schedule[schedule.len() - 1]
    }
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    if s.abs() >= x.abs() {
        *comp += (s - t) + x;
    } else {
        *comp += (x - t) + s;
    }
    *sum = t;
}

fn check_stochastic_flat(
    flat: &[f64],
    s: usize,
    dead_state: Option<usize>,
    ctx: &str,
) -> Result<()> {
    for i in 0..s {
        let row_base = i * s;
        let mut row_sum = 0.0;
        for j in 0..s {
            let p = flat[row_base + j];
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(MarkovceaError::InvalidProbability {
                    context: format!("{ctx}[{i},{j}]"),
                    value: p,
                });
            }
            row_sum += p;
        }
        if (row_sum - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::NonStochasticRow {
                row: i,
                sum: row_sum,
                tolerance: 1.0e-12,
            });
        }
    }
    if let Some(dead) = dead_state {
        let p_stay = flat[dead * s + dead];
        if (p_stay - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("{ctx} absorbing dead_state={dead}"),
                detail: format!("dead state must satisfy P[{dead},{dead}] == 1.0, got {p_stay}"),
            });
        }
    }
    Ok(())
}

/// Applies pre-validated background mortality probability `q_bg` to a pre-validated stochastic matrix.
#[inline]
fn apply_bg_mortality_unchecked_flat(
    base_flat: &[f64],
    s: usize,
    dead_state: usize,
    q_bg: f64,
    out_flat: &mut [f64],
) {
    let surv = 1.0 - q_bg;
    for i in 0..s {
        let row_base = i * s;
        let p_dead = base_flat[row_base + dead_state];
        for j in 0..s {
            out_flat[row_base + j] = base_flat[row_base + j] * surv;
        }
        out_flat[row_base + dead_state] = p_dead + (1.0 - p_dead) * q_bg;
    }
}

#[allow(clippy::too_many_arguments)]
fn build_transition_matrix_cached_bg_flat(
    model: &MarkovModel,
    strategy: &StrategySpec,
    cycle_index: usize,
    age_t: f64,
    q_bg_t: f64,
    mu_bg_t: f64,
    static_row_htot: &mut [f64],
    work_flat: &mut [f64],
    out_flat: &mut [f64],
) -> Result<()> {
    let s = model.state_names.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;
    let has_bg = !matches!(model.background_mortality, MortalityModel::None);

    match &strategy.transitions {
        TransitionSource::StaticMatrix(mat) => {
            let base = mat.as_slice();
            if cycle_index == 0 {
                if mat.nrows() != s || mat.ncols() != s {
                    return Err(MarkovceaError::InvalidDimension {
                        context: String::from("StaticMatrix"),
                        expected: format!("{s}x{s}"),
                        actual: format!("{}x{}", mat.nrows(), mat.ncols()),
                    });
                }
                check_stochastic_flat(base, s, model.dead_state, "StaticMatrix")?;
                if !has_bg || model.dead_state.is_none() {
                    out_flat[..s * s].copy_from_slice(base);
                    return Ok(());
                }
            }
            if has_bg {
                if let Some(dead) = model.dead_state {
                    apply_bg_mortality_unchecked_flat(base, s, dead, q_bg_t, out_flat);
                    return Ok(());
                }
            }
            Ok(())
        }
        TransitionSource::TimeVaryingMatrices(mats) => {
            if cycle_index == 0 && mats.len() != t_total {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("TimeVaryingMatrices"),
                    expected: format!("{t_total} transition matrices"),
                    actual: format!("{}", mats.len()),
                });
            }
            let mat = &mats[cycle_index];
            if mat.nrows() != s || mat.ncols() != s {
                return Err(MarkovceaError::InvalidDimension {
                    context: String::from("TimeVaryingMatrices"),
                    expected: format!("{s}x{s}"),
                    actual: format!("{}x{}", mat.nrows(), mat.ncols()),
                });
            }
            let base = mat.as_slice();
            check_stochastic_flat(base, s, model.dead_state, "TimeVaryingMatrices")?;
            if has_bg {
                if let Some(dead) = model.dead_state {
                    apply_bg_mortality_unchecked_flat(base, s, dead, q_bg_t, out_flat);
                    return Ok(());
                }
            }
            out_flat[..s * s].copy_from_slice(base);
            Ok(())
        }
        TransitionSource::CompetingRiskHazards {
            hazards,
            state_smrs,
            mortality_combination,
        } => {
            let is_static_h = hazards.len() == 1;
            if cycle_index == 0 {
                if !is_static_h && hazards.len() != t_total {
                    return Err(MarkovceaError::InvalidDimension {
                        context: String::from("CompetingRiskHazards::hazards"),
                        expected: format!("1 or {t_total} hazard matrices"),
                        actual: format!("{}", hazards.len()),
                    });
                }
                if has_bg
                    && model.dead_state.is_some()
                    && matches!(
                        mortality_combination,
                        MortalityCombination::StandardizedMortalityRatio
                    )
                {
                    if let Some(smrs) = state_smrs {
                        if smrs.len() != s {
                            return Err(MarkovceaError::InvalidDimension {
                                context: String::from("CompetingRiskHazards::state_smrs"),
                                expected: format!("{s}"),
                                actual: format!("{}", smrs.len()),
                            });
                        }
                        for (i, &smr) in smrs.iter().enumerate() {
                            if !smr.is_finite() || smr < 0.0 {
                                return Err(MarkovceaError::InvalidParameter {
                                    context: format!("state_smrs[{i}]"),
                                    detail: format!("SMR must be finite and >= 0, got {smr}"),
                                });
                            }
                        }
                    }
                }
            } else if is_static_h && (!has_bg || model.dead_state.is_none()) {
                return Ok(());
            }

            let base_h = if is_static_h {
                &hazards[0]
            } else {
                &hazards[cycle_index]
            };
            let base_slice = base_h.as_slice();
            if !is_static_h || cycle_index == 0 {
                if base_h.nrows() != s || base_h.ncols() != s {
                    return Err(MarkovceaError::InvalidDimension {
                        context: String::from("CompetingRiskHazards matrix"),
                        expected: format!("{s}x{s}"),
                        actual: format!("{}x{}", base_h.nrows(), base_h.ncols()),
                    });
                }
                if let Some(dead) = model.dead_state {
                    for j in 0..s {
                        if j != dead && base_slice[dead * s + j].abs() > 1.0e-15 {
                            return Err(MarkovceaError::InvalidParameter {
                                context: format!("CompetingRiskHazards dead_state={dead}"),
                                detail: format!(
                                    "absorbing dead state cannot have exit hazard H[{dead},{j}] = {}",
                                    base_slice[dead * s + j]
                                ),
                            });
                        }
                    }
                }
                if is_static_h
                    && matches!(mortality_combination, MortalityCombination::AdditiveHazard)
                {
                    for (i, htot_slot) in static_row_htot.iter_mut().enumerate().take(s) {
                        let row_base = i * s;
                        let mut h_tot = 0.0;
                        for j in 0..s {
                            if i == j {
                                continue;
                            }
                            let hij = base_slice[row_base + j];
                            if !hij.is_finite() || hij < 0.0 {
                                return Err(MarkovceaError::InvalidParameter {
                                    context: format!("competing_risks_to_probs H[{i},{j}]"),
                                    detail: format!(
                                        "off-diagonal hazard must be finite and >= 0, got {hij}"
                                    ),
                                });
                            }
                            h_tot += hij;
                        }
                        *htot_slot = h_tot;
                    }
                }
            }
            if is_static_h && matches!(mortality_combination, MortalityCombination::AdditiveHazard)
            {
                let dead_opt = if has_bg { model.dead_state } else { None };
                for i in 0..s {
                    let row_base = i * s;
                    let is_dead = dead_opt == Some(i);
                    let add_bg = if dead_opt.is_some() && !is_dead {
                        mu_bg_t
                    } else {
                        0.0
                    };
                    let h_tot = static_row_htot[i] + add_bg;
                    let x = h_tot * dt;
                    if x == 0.0 {
                        out_flat[row_base..row_base + s].fill(0.0);
                        out_flat[row_base + i] = 1.0;
                        continue;
                    }
                    let (stay, scale) = competing_risk_stay_and_scale(x);
                    for j in 0..s {
                        out_flat[row_base + j] = (base_slice[row_base + j] * dt) * scale;
                    }
                    if let Some(dead) = dead_opt {
                        if !is_dead {
                            out_flat[row_base + dead] =
                                ((base_slice[row_base + dead] + mu_bg_t) * dt) * scale;
                        }
                    }
                    out_flat[row_base + i] = stay;
                }
                return Ok(());
            }
            work_flat[..s * s].copy_from_slice(base_slice);
            if has_bg {
                if let Some(dead) = model.dead_state {
                    match mortality_combination {
                        MortalityCombination::AdditiveHazard => {
                            for i in 0..s {
                                if i != dead {
                                    work_flat[i * s + dead] += mu_bg_t;
                                }
                            }
                        }
                        MortalityCombination::StandardizedMortalityRatio => {
                            if let Some(smrs) = state_smrs {
                                for (i, &smr) in smrs.iter().enumerate() {
                                    if i != dead {
                                        work_flat[i * s + dead] = smr * mu_bg_t;
                                    }
                                }
                            } else {
                                for i in 0..s {
                                    if i != dead {
                                        work_flat[i * s + dead] = mu_bg_t;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            competing_risks_to_probs_flat(&work_flat[..s * s], s, dt, &mut out_flat[..s * s])
        }
        TransitionSource::ContinuousGenerator { .. } => {
            let mat = build_transition_matrix_for_cycle(model, strategy, cycle_index, age_t)?;
            out_flat[..s * s].copy_from_slice(mat.as_slice());
            Ok(())
        }
    }
}

fn evaluate_prepared_strategy_totals(
    model: &MarkovModel,
    strategy_index: usize,
    ws: &mut CohortWorkspace,
) -> Result<(f64, f64)> {
    let strategy = &model.strategies[strategy_index];
    let s = model.state_names.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;

    validate_schedule_no_alloc(
        &strategy.payoffs.state_costs,
        t_total,
        s,
        "StatePayoffs::state_costs",
    )?;
    validate_schedule_no_alloc(
        &strategy.payoffs.state_utilities,
        t_total,
        s,
        "StatePayoffs::state_utilities",
    )?;
    validate_payoff_extras(&strategy.payoffs, s)?;

    ws.cur_occ[..s].copy_from_slice(&model.initial_state);

    let mut state_c_sum = 0.0;
    let mut state_c_comp = 0.0;
    let mut state_e_sum = 0.0;
    let mut state_e_comp = 0.0;
    let mut trans_c_sum = 0.0;
    let mut trans_c_comp = 0.0;
    let mut trans_e_sum = 0.0;
    let mut trans_e_comp = 0.0;

    let is_life_table = model.cycle_correction == CycleCorrection::LifeTable;

    for t in 0..t_total {
        let age_t = model.start_age + (t as f64) * dt;
        let q_bg_t = ws.bg_prob[t];
        let mu_bg_t = ws.bg_hazard[t];

        build_transition_matrix_cached_bg_flat(
            model,
            strategy,
            t,
            age_t,
            q_bg_t,
            mu_bg_t,
            &mut ws.static_row_htot[..s],
            &mut ws.work_flat[..s * s],
            &mut ws.p_flat[..s * s],
        )?;

        ws.next_occ[..s].fill(0.0);
        for i in 0..s {
            let si = ws.cur_occ[i];
            if si != 0.0 {
                let p_row = &ws.p_flat[i * s..(i + 1) * s];
                axpy_unrolled4(&mut ws.next_occ[..s], si, p_row);
            }
        }

        let cost_k = schedule_row_at(&strategy.payoffs.state_costs, t);
        let util_k = schedule_row_at(&strategy.payoffs.state_utilities, t);

        if is_life_table {
            let mut mid_c = 0.0;
            let mut mid_e = 0.0;
            for j in 0..s {
                let mid_occ = 0.5 * (ws.cur_occ[j] + ws.next_occ[j]);
                mid_c += mid_occ * cost_k[j];
                mid_e += mid_occ * util_k[j];
            }
            neumaier_add(
                &mut state_c_sum,
                &mut state_c_comp,
                ws.cost_weights[t] * mid_c,
            );
            neumaier_add(
                &mut state_e_sum,
                &mut state_e_comp,
                ws.qaly_weights[t] * mid_e,
            );
        } else {
            let fc = dot_unrolled4(&ws.cur_occ[..s], cost_k);
            let fe = dot_unrolled4(&ws.cur_occ[..s], util_k);
            neumaier_add(&mut state_c_sum, &mut state_c_comp, ws.cost_weights[t] * fc);
            neumaier_add(&mut state_e_sum, &mut state_e_comp, ws.qaly_weights[t] * fe);
        }

        if let Some(tc) = &strategy.payoffs.transition_costs {
            let tc_slice = tc.as_slice();
            let mut toll = 0.0;
            for i in 0..s {
                let si = ws.cur_occ[i];
                if si == 0.0 {
                    continue;
                }
                let p_row = &ws.p_flat[i * s..(i + 1) * s];
                let tc_row = &tc_slice[i * s..(i + 1) * s];
                toll += si * dot_unrolled4(p_row, tc_row);
            }
            neumaier_add(
                &mut trans_c_sum,
                &mut trans_c_comp,
                ws.cost_toll_disc[t] * toll,
            );
        }

        if let Some(tu) = &strategy.payoffs.transition_utilities {
            let tu_slice = tu.as_slice();
            let mut toll = 0.0;
            for i in 0..s {
                let si = ws.cur_occ[i];
                if si == 0.0 {
                    continue;
                }
                let p_row = &ws.p_flat[i * s..(i + 1) * s];
                let tu_row = &tu_slice[i * s..(i + 1) * s];
                toll += si * dot_unrolled4(p_row, tu_row);
            }
            neumaier_add(
                &mut trans_e_sum,
                &mut trans_e_comp,
                ws.qaly_toll_disc[t] * toll,
            );
        }

        std::mem::swap(&mut ws.cur_occ, &mut ws.next_occ);
    }

    if matches!(
        model.cycle_correction,
        CycleCorrection::HalfCycle | CycleCorrection::Simpson
    ) {
        let cost_end = schedule_row_at(&strategy.payoffs.state_costs, t_total);
        let util_end = schedule_row_at(&strategy.payoffs.state_utilities, t_total);
        let fc = dot_unrolled4(&ws.cur_occ[..s], cost_end);
        let fe = dot_unrolled4(&ws.cur_occ[..s], util_end);
        neumaier_add(
            &mut state_c_sum,
            &mut state_c_comp,
            ws.cost_weights[t_total] * fc,
        );
        neumaier_add(
            &mut state_e_sum,
            &mut state_e_comp,
            ws.qaly_weights[t_total] * fe,
        );
    }

    let init_cost = match &strategy.payoffs.initial_costs {
        Some(c0) => dot_unrolled4(&model.initial_state, c0),
        None => 0.0,
    };

    let total_cost = init_cost + (state_c_sum + state_c_comp) + (trans_c_sum + trans_c_comp);
    let total_qaly = (state_e_sum + state_e_comp) + (trans_e_sum + trans_e_comp);
    Ok((total_cost, total_qaly))
}

/// Evaluates discounted `(total_cost, total_qaly)` for a single strategy using pre-allocated
/// contiguous flat buffers in [`CohortWorkspace`] (zero heap allocations in the cycle loop).
pub fn evaluate_strategy_totals_with_workspace(
    model: &MarkovModel,
    strategy_index: usize,
    ws: &mut CohortWorkspace,
) -> Result<(f64, f64)> {
    model.validate()?;
    if strategy_index >= model.strategies.len() {
        return Err(MarkovceaError::IndexOutOfBounds {
            context: String::from("evaluate_strategy_totals_with_workspace"),
            index: strategy_index,
            len: model.strategies.len(),
        });
    }
    ws.prepare_for_model(model)?;
    evaluate_prepared_strategy_totals(model, strategy_index, ws)
}

/// Evaluates discounted total costs and QALYs across all strategies in `model` into
/// pre-allocated slices `costs_out` and `qalys_out` using [`CohortWorkspace`] (zero allocations).
pub fn evaluate_all_strategies_totals_with_workspace(
    model: &MarkovModel,
    ws: &mut CohortWorkspace,
    costs_out: &mut [f64],
    qalys_out: &mut [f64],
) -> Result<()> {
    model.validate()?;
    let d_count = model.strategies.len();
    if costs_out.len() != d_count || qalys_out.len() != d_count {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("evaluate_all_strategies_totals_with_workspace"),
            expected: format!("{d_count} strategy slots"),
            actual: format!("costs={}, qalys={}", costs_out.len(), qalys_out.len()),
        });
    }
    ws.prepare_for_model(model)?;
    for d in 0..d_count {
        let (c, e) = evaluate_prepared_strategy_totals(model, d, ws)?;
        costs_out[d] = c;
        qalys_out[d] = e;
    }
    Ok(())
}

/// Integrates a continuous-time inhomogeneous Markov cohort system exactly via adaptive
/// Dormand–Prince RK45 (`ds^T/dt = s^T Q(t)`, accumulating exact continuous discounted costs
/// and QALYs simultaneously to `< 1e-12` tolerance).
///
/// Useful as an exact continuous-time benchmark oracle against discrete-cycle `HalfCycle`
/// and `Simpson` approximations under age-varying Gompertz–Makeham mortality.
pub fn integrate_continuous_cohort_rk45<G>(
    initial_state: &[f64],
    horizon_years: f64,
    state_costs: &[f64],
    state_utilities: &[f64],
    discount_rate_cost: f64,
    discount_rate_qaly: f64,
    mut generator_at_time: G,
) -> Result<(Vec<f64>, f64, f64)>
where
    G: FnMut(f64, &mut Matrix) -> Result<()>,
{
    let s = initial_state.len();
    if s < 2 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("integrate_continuous_cohort_rk45"),
            detail: format!("require >= 2 states, got {s}"),
        });
    }
    if state_costs.len() != s || state_utilities.len() != s {
        return Err(MarkovceaError::InvalidDimension {
            context: String::from("integrate_continuous_cohort_rk45::payoffs"),
            expected: format!("{s}"),
            actual: format!(
                "costs={}, utils={}",
                state_costs.len(),
                state_utilities.len()
            ),
        });
    }
    if !horizon_years.is_finite() || horizon_years <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("integrate_continuous_cohort_rk45::horizon_years"),
            detail: format!("horizon_years must be finite and > 0, got {horizon_years}"),
        });
    }
    if !discount_rate_cost.is_finite()
        || discount_rate_cost < 0.0
        || !discount_rate_qaly.is_finite()
        || discount_rate_qaly < 0.0
    {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("integrate_continuous_cohort_rk45::discount_rates"),
            detail: String::from("discount rates must be finite and >= 0"),
        });
    }

    let delta_c = discount_rate_cost.ln_1p();
    let delta_e = discount_rate_qaly.ln_1p();
    let mut y0 = Vec::with_capacity(s + 2);
    y0.extend_from_slice(initial_state);
    y0.push(0.0); // cumulative discounted cost
    y0.push(0.0); // cumulative discounted QALYs

    let mut q_buf = Matrix::zeros(s, s);
    let rk = dormand_prince_rk45(0.0, horizon_years, &y0, 1.0e-12, 1.0e-13, |t, y, dydt| {
        generator_at_time(t, &mut q_buf)?;
        let s_vec = &y[..s];
        for dst in dydt.iter_mut().take(s) {
            *dst = 0.0;
        }
        for (i, &si) in s_vec.iter().enumerate() {
            let row = q_buf.row(i)?;
            for j in 0..s {
                dydt[j] += si * row[j];
            }
        }
        let mut fc = 0.0;
        let mut fe = 0.0;
        for j in 0..s {
            fc += s_vec[j] * state_costs[j];
            fe += s_vec[j] * state_utilities[j];
        }
        dydt[s] = (-delta_c * t).exp() * fc;
        dydt[s + 1] = (-delta_e * t).exp() * fe;
        Ok(())
    })?;

    let final_state = rk.y_end[..s].to_vec();
    let total_cost = rk.y_end[s];
    let total_qaly = rk.y_end[s + 1];
    Ok((final_state, total_cost, total_qaly))
}
