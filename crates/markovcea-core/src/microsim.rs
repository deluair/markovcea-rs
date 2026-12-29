//! First-order patient-level Markov microsimulation with optional tunnel/dwell-time effects,
//! patient heterogeneity, Common Random Numbers (CRN), and deterministic multi-core execution.

use crate::cohort::{
    build_cycle_matrices, build_transition_matrix_for_cycle_flat, continuous_cycle_weight,
    discrete_discount_factor, nodal_quadrature_weights, resolve_payoff_schedule,
    transition_toll_discount, validate_payoff_extras, CycleCorrection, DiscountMethod, MarkovModel,
};
use crate::error::{MarkovceaError, Result};
use crate::linalg::{CovarianceAccumulator, WelfordAccumulator};
use crate::mortality::MortalityModel;
use crate::rng::{seed_for_index, Xoshiro256PlusPlus};

/// Individual patient baseline covariates for microsimulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatientBaseline {
    /// Patient initial age at `t = 0` (years).
    pub initial_age: f64,
    /// Multiplicative individual hazard/risk modifier (`> 0`, default `1.0`).
    pub risk_multiplier: f64,
    /// Optional fixed starting state (`None` samples from `MarkovModel::initial_state`).
    pub initial_state: Option<usize>,
}

/// Optional dwell-time (tunnel-state) hazard scaling rule for non-Markovian memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TunnelAdjustment {
    /// Source health state index to which dwell-time dependence applies.
    pub state_index: usize,
    /// Multiplicative hazard scaling applied per completed cycle spent consecutively in `state_index`.
    pub hazard_multiplier_per_cycle: f64,
    /// Maximum dwell cycles over which the multiplier compounds.
    pub max_tunnel_cycles: usize,
}

/// Configuration for running patient-level first-order microsimulation.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrosimConfig {
    /// Number of simulated patients `M >= 2` (benchmark scale: `50_000`).
    pub n_patients: usize,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// If `true`, shares per-patient uniform transition streams across strategies (CRN).
    pub use_crn: bool,
    /// Number of OS worker threads (`0` auto-detects `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// Whether to retain full per-patient cost/QALY arrays (disable to stream `O(W * D)` memory).
    pub retain_patient_outcomes: bool,
    /// Optional explicit baseline covariate table of length `n_patients`.
    pub patient_baselines: Option<Vec<PatientBaseline>>,
    /// Optional dwell-time (tunnel-state) hazard modifiers.
    pub tunnel_adjustments: Vec<TunnelAdjustment>,
}

impl MicrosimConfig {
    /// Creates a standard configuration with CRN enabled and automatic parallelism.
    pub fn new(n_patients: usize, seed: u64) -> Result<Self> {
        if n_patients < 2 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("MicrosimConfig::n_patients"),
                detail: format!(
                    "n_patients must be >= 2 for variance/MCSE estimation, got {n_patients}"
                ),
            });
        }
        Ok(Self {
            n_patients,
            seed,
            use_crn: true,
            n_threads: 0,
            retain_patient_outcomes: false,
            patient_baselines: None,
            tunnel_adjustments: Vec::new(),
        })
    }
}

/// Per-strategy microsimulation summary moments and Monte Carlo standard errors.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrosimStrategyResult {
    /// Zero-based strategy index.
    pub strategy_index: usize,
    /// Strategy name.
    pub strategy_name: String,
    /// Mean discounted total cost across `M` patients.
    pub mean_cost: f64,
    /// Sample standard deviation of patient total cost (`M - 1` DOF).
    pub sd_cost: f64,
    /// Monte Carlo standard error of `mean_cost` (`sd_cost / sqrt(M)`).
    pub mcse_cost: f64,
    /// Mean discounted total QALYs across `M` patients.
    pub mean_qaly: f64,
    /// Sample standard deviation of patient QALYs (`M - 1` DOF).
    pub sd_qaly: f64,
    /// Monte Carlo standard error of `mean_qaly` (`sd_qaly / sqrt(M)`).
    pub mcse_qaly: f64,
    /// Mean undiscounted life-years across `M` patients.
    pub mean_life_years: f64,
    /// Optional retained per-patient discounted costs (length `M`).
    pub patient_costs: Option<Vec<f64>>,
    /// Optional retained per-patient discounted QALYs (length `M`).
    pub patient_qalys: Option<Vec<f64>>,
}

/// Paired incremental moments vs. reference strategy `0` (capturing CRN variance reduction).
#[derive(Debug, Clone, PartialEq)]
pub struct IncrementalMcse {
    /// Strategy index being contrasted against reference strategy `0`.
    pub strategy_index: usize,
    /// Mean incremental cost `mean(C_d - C_0)`.
    pub mean_delta_cost: f64,
    /// Paired MCSE of incremental cost.
    pub mcse_delta_cost: f64,
    /// Mean incremental QALY `mean(E_d - E_0)`.
    pub mean_delta_qaly: f64,
    /// Paired MCSE of incremental QALY.
    pub mcse_delta_qaly: f64,
    /// Sample covariance between `Delta C` and `Delta E` across patients.
    pub cov_delta_cost_qaly: f64,
}

/// Complete multi-strategy patient-level microsimulation result.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrosimResult {
    /// Number of simulated patients `M`.
    pub n_patients: usize,
    /// Whether Common Random Numbers were active.
    pub used_crn: bool,
    /// Per-strategy moment summaries.
    pub strategies: Vec<MicrosimStrategyResult>,
    /// Paired incremental contrasts against strategy `0`.
    pub incremental_vs_reference: Vec<IncrementalMcse>,
}

#[inline]
fn sample_categorical(probs: &[f64], u: f64) -> usize {
    let mut cum = 0.0;
    let last = probs.len() - 1;
    for (idx, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            return idx;
        }
    }
    last
}

#[inline]
fn sample_categorical_cdf(cdf: &[f64], u: f64) -> usize {
    let last = cdf.len() - 1;
    for (idx, &c) in cdf.iter().enumerate().take(last) {
        if u < c {
            return idx;
        }
    }
    last
}

/// Pre-allocated per-worker scratch buffers for zero-allocation patient microsimulation loops.
struct MicrosimWorkerScratch {
    u_steps: Vec<f64>,
    row_buf: Vec<f64>,
    custom_p_flat: Vec<f64>,
    custom_work_flat: Vec<f64>,
    pat_costs: Vec<f64>,
    pat_qalys: Vec<f64>,
}

impl MicrosimWorkerScratch {
    fn new(t_total: usize, s: usize, d_count: usize) -> Self {
        let ss = s * s;
        Self {
            u_steps: vec![0.0; t_total],
            row_buf: vec![0.0; s],
            custom_p_flat: vec![0.0; ss],
            custom_work_flat: vec![0.0; ss],
            pat_costs: vec![0.0; d_count],
            pat_qalys: vec![0.0; d_count],
        }
    }
}

/// Scales off-diagonal exit hazards of row `cur_state` by `multiplier > 0` while preserving
/// conditional destination ratios and row stochasticity.
fn scale_transition_row(base_row: &[f64], cur_state: usize, multiplier: f64, out: &mut [f64]) {
    out.copy_from_slice(base_row);
    if (multiplier - 1.0).abs() <= 1.0e-15 {
        return;
    }
    let p_stay = base_row[cur_state];
    let q_exit = 1.0 - p_stay;
    if q_exit <= 0.0 || p_stay <= 0.0 {
        return;
    }
    let new_exit = -((multiplier * (-q_exit).ln_1p()).exp_m1());
    let new_stay = (1.0 - new_exit).clamp(0.0, 1.0);
    let scale = (new_exit / q_exit).clamp(0.0, 1.0 / q_exit);
    for (j, slot) in out.iter_mut().enumerate() {
        if j == cur_state {
            *slot = new_stay;
        } else {
            *slot = base_row[j] * scale;
        }
    }
}

struct ChunkStats {
    cost_acc: Vec<WelfordAccumulator>,
    qaly_acc: Vec<WelfordAccumulator>,
    ly_acc: Vec<WelfordAccumulator>,
    dc_acc: Vec<WelfordAccumulator>,
    de_acc: Vec<WelfordAccumulator>,
    cov_acc: Vec<CovarianceAccumulator>,
    chunk_len: usize,
    retained_costs_flat: Option<Vec<f64>>,
    retained_qalys_flat: Option<Vec<f64>>,
}

impl ChunkStats {
    fn new(n_strat: usize, chunk_len: usize, retain: bool) -> Self {
        let retained_costs_flat = if retain {
            Some(vec![0.0; n_strat * chunk_len])
        } else {
            None
        };
        let retained_qalys_flat = if retain {
            Some(vec![0.0; n_strat * chunk_len])
        } else {
            None
        };
        Self {
            cost_acc: vec![WelfordAccumulator::new(); n_strat],
            qaly_acc: vec![WelfordAccumulator::new(); n_strat],
            ly_acc: vec![WelfordAccumulator::new(); n_strat],
            dc_acc: vec![WelfordAccumulator::new(); n_strat.saturating_sub(1)],
            de_acc: vec![WelfordAccumulator::new(); n_strat.saturating_sub(1)],
            cov_acc: vec![CovarianceAccumulator::new(); n_strat.saturating_sub(1)],
            chunk_len,
            retained_costs_flat,
            retained_qalys_flat,
        }
    }
}

/// Executes parallel first-order patient-level microsimulation across all strategies in `model`.
pub fn run_microsim(model: &MarkovModel, config: &MicrosimConfig) -> Result<MicrosimResult> {
    model.validate()?;
    if config.n_patients < 2 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("run_microsim::n_patients"),
            detail: format!("n_patients must be >= 2, got {}", config.n_patients),
        });
    }

    let s = model.state_names.len();
    let d_count = model.strategies.len();
    let t_total = model.n_cycles;
    let dt = model.cycle_length;

    if let Some(baselines) = &config.patient_baselines {
        if baselines.len() != config.n_patients {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("MicrosimConfig::patient_baselines"),
                expected: format!("{}", config.n_patients),
                actual: format!("{}", baselines.len()),
            });
        }
        for (idx, pb) in baselines.iter().enumerate() {
            if !pb.initial_age.is_finite() || pb.initial_age < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("patient_baselines[{idx}].initial_age"),
                    detail: format!("must be finite and >= 0, got {}", pb.initial_age),
                });
            }
            if !pb.risk_multiplier.is_finite() || pb.risk_multiplier <= 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("patient_baselines[{idx}].risk_multiplier"),
                    detail: format!("must be finite and > 0, got {}", pb.risk_multiplier),
                });
            }
            if let Some(st) = pb.initial_state {
                if st >= s {
                    return Err(MarkovceaError::IndexOutOfBounds {
                        context: format!("patient_baselines[{idx}].initial_state"),
                        index: st,
                        len: s,
                    });
                }
            }
        }
    }

    for (idx, adj) in config.tunnel_adjustments.iter().enumerate() {
        if adj.state_index >= s {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: format!("tunnel_adjustments[{idx}].state_index"),
                index: adj.state_index,
                len: s,
            });
        }
        if !adj.hazard_multiplier_per_cycle.is_finite() || adj.hazard_multiplier_per_cycle <= 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("tunnel_adjustments[{idx}].hazard_multiplier_per_cycle"),
                detail: format!(
                    "must be finite and > 0, got {}",
                    adj.hazard_multiplier_per_cycle
                ),
            });
        }
    }

    // Pack baseline transition matrices, payoff schedules, initial costs, and transition tolls
    // into contiguous flat `Vec<f64>` buffers (eliminating all nested `Vec<Vec<...>>` dereferences in inner loops)
    let tp1 = t_total + 1;
    let ss = s * s;
    let mut flat_base_probs = vec![0.0; d_count * t_total * ss];
    let mut flat_base_cdfs = vec![0.0; d_count * t_total * ss];
    let mut flat_costs = vec![0.0; d_count * tp1 * s];
    let mut flat_utils = vec![0.0; d_count * tp1 * s];
    let mut flat_init_costs = vec![0.0; d_count * s];
    let mut flat_trans_costs = vec![0.0; d_count * ss];
    let mut flat_trans_utils = vec![0.0; d_count * ss];
    let mut has_trans_costs = vec![false; d_count];
    let mut has_trans_utils = vec![false; d_count];

    for (d, strat) in model.strategies.iter().enumerate() {
        let cs = resolve_payoff_schedule(
            &strat.payoffs.state_costs,
            t_total,
            s,
            "StatePayoffs::state_costs",
        )?;
        let us = resolve_payoff_schedule(
            &strat.payoffs.state_utilities,
            t_total,
            s,
            "StatePayoffs::state_utilities",
        )?;
        validate_payoff_extras(&strat.payoffs, s)?;

        for (k, row) in cs.into_iter().enumerate() {
            let base = (d * tp1 + k) * s;
            flat_costs[base..base + s].copy_from_slice(row);
        }
        for (k, row) in us.into_iter().enumerate() {
            let base = (d * tp1 + k) * s;
            flat_utils[base..base + s].copy_from_slice(row);
        }
        if let Some(ic) = &strat.payoffs.initial_costs {
            flat_init_costs[d * s..(d + 1) * s].copy_from_slice(ic);
        }
        if let Some(tc) = &strat.payoffs.transition_costs {
            flat_trans_costs[d * ss..(d + 1) * ss].copy_from_slice(tc.as_slice());
            has_trans_costs[d] = true;
        }
        if let Some(tu) = &strat.payoffs.transition_utilities {
            flat_trans_utils[d * ss..(d + 1) * ss].copy_from_slice(tu.as_slice());
            has_trans_utils[d] = true;
        }
        let mats = build_cycle_matrices(model, strat)?;
        for (t, mat) in mats.into_iter().enumerate() {
            let base = (d * t_total + t) * ss;
            let mat_slice = mat.as_slice();
            flat_base_probs[base..base + ss].copy_from_slice(mat_slice);
            for r in 0..s {
                let r_off = base + r * s;
                let mut cum = 0.0;
                for c in 0..s {
                    cum += mat_slice[r * s + c];
                    flat_base_cdfs[r_off + c] = cum;
                }
            }
        }
    }

    // Precompute quadrature / discount weights matching cohort.rs identically
    let quad_w = nodal_quadrature_weights(t_total, dt, model.cycle_correction);
    let mut cost_node_w = vec![0.0; t_total + 1];
    let mut qaly_node_w = vec![0.0; t_total + 1];
    let mut ly_node_w = vec![0.0; t_total + 1];
    let mut cost_cycle_w = vec![0.0; t_total];
    let mut qaly_cycle_w = vec![0.0; t_total];
    let mut ly_cycle_w = vec![0.0; t_total];
    let mut cost_toll_disc = vec![0.0; t_total];
    let mut qaly_toll_disc = vec![0.0; t_total];

    for t in 0..t_total {
        cost_cycle_w[t] = match model.discount_method {
            DiscountMethod::Continuous => continuous_cycle_weight(model.discount_rate_cost, dt, t),
            _ => {
                dt * discrete_discount_factor(
                    model.discount_rate_cost,
                    dt,
                    t,
                    model.discount_method,
                )
            }
        };
        qaly_cycle_w[t] = match model.discount_method {
            DiscountMethod::Continuous => continuous_cycle_weight(model.discount_rate_qaly, dt, t),
            _ => {
                dt * discrete_discount_factor(
                    model.discount_rate_qaly,
                    dt,
                    t,
                    model.discount_method,
                )
            }
        };
        ly_cycle_w[t] = dt;
        cost_toll_disc[t] =
            transition_toll_discount(model.discount_rate_cost, dt, t, model.discount_method);
        qaly_toll_disc[t] =
            transition_toll_discount(model.discount_rate_qaly, dt, t, model.discount_method);
    }

    match model.cycle_correction {
        CycleCorrection::None => {
            for k in 0..t_total {
                cost_node_w[k] = cost_cycle_w[k];
                qaly_node_w[k] = qaly_cycle_w[k];
                ly_node_w[k] = dt;
            }
        }
        CycleCorrection::HalfCycle | CycleCorrection::Simpson => {
            for k in 0..=t_total {
                cost_node_w[k] = quad_w[k]
                    * discrete_discount_factor(
                        model.discount_rate_cost,
                        dt,
                        k,
                        model.discount_method,
                    );
                qaly_node_w[k] = quad_w[k]
                    * discrete_discount_factor(
                        model.discount_rate_qaly,
                        dt,
                        k,
                        model.discount_method,
                    );
                ly_node_w[k] = quad_w[k];
            }
        }
        CycleCorrection::LifeTable => {}
    }

    let is_life_table = model.cycle_correction == CycleCorrection::LifeTable;
    let has_bg_mortality =
        !matches!(model.background_mortality, MortalityModel::None) && model.dead_state.is_some();

    let n_threads = if config.n_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        config.n_threads
    }
    .clamp(1, config.n_patients);

    let chunk_size = config.n_patients.div_ceil(n_threads);
    let ranges: Vec<(usize, usize)> = (0..n_threads)
        .filter_map(|tid| {
            let start = tid * chunk_size;
            if start >= config.n_patients {
                None
            } else {
                let end = (start + chunk_size).min(config.n_patients);
                Some((start, end))
            }
        })
        .collect();

    let has_tunnels = !config.tunnel_adjustments.is_empty();
    let chunk_results: Vec<Result<ChunkStats>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .map(|&(start, end)| {
                let flat_base_probs = &flat_base_probs;
                let flat_base_cdfs = &flat_base_cdfs;
                let flat_costs = &flat_costs;
                let flat_utils = &flat_utils;
                let flat_init_costs = &flat_init_costs;
                let flat_trans_costs = &flat_trans_costs;
                let flat_trans_utils = &flat_trans_utils;
                let has_trans_costs = &has_trans_costs;
                let has_trans_utils = &has_trans_utils;
                let cost_node_w = &cost_node_w;
                let qaly_node_w = &qaly_node_w;
                let ly_node_w = &ly_node_w;
                let cost_cycle_w = &cost_cycle_w;
                let qaly_cycle_w = &qaly_cycle_w;
                let ly_cycle_w = &ly_cycle_w;
                let cost_toll_disc = &cost_toll_disc;
                let qaly_toll_disc = &qaly_toll_disc;

                scope.spawn(move || -> Result<ChunkStats> {
                    let chunk_len = end - start;
                    let mut stats =
                        ChunkStats::new(d_count, chunk_len, config.retain_patient_outcomes);
                    let mut scratch = MicrosimWorkerScratch::new(t_total, s, d_count);

                    for m in start..end {
                        let local_idx = m - start;
                        let baseline = config.patient_baselines.as_ref().map(|b| b[m]).unwrap_or(
                            PatientBaseline {
                                initial_age: model.start_age,
                                risk_multiplier: 1.0,
                                initial_state: None,
                            },
                        );
                        let custom_age = has_bg_mortality
                            && (baseline.initial_age - model.start_age).abs() > 1.0e-12;
                        let unit_risk = (baseline.risk_multiplier - 1.0).abs() <= 1.0e-15;

                        let crn_u_init = if config.use_crn {
                            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(
                                config.seed,
                                m as u64,
                            ));
                            let u0 = rng.next_open_unit_f64();
                            for slot in &mut scratch.u_steps {
                                *slot = rng.next_open_unit_f64();
                            }
                            Some(u0)
                        } else {
                            None
                        };

                        for d in 0..d_count {
                            let strat = &model.strategies[d];
                            let u_init = if let Some(u0) = crn_u_init {
                                u0
                            } else {
                                let strat_seed = config.seed
                                    ^ ((d as u64)
                                        .wrapping_add(1)
                                        .wrapping_mul(0xD1B5_4A32_D192_ED03));
                                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(
                                    strat_seed, m as u64,
                                ));
                                let u0 = rng.next_open_unit_f64();
                                for slot in &mut scratch.u_steps {
                                    *slot = rng.next_open_unit_f64();
                                }
                                u0
                            };

                            let mut state = match baseline.initial_state {
                                Some(st) => st,
                                None => sample_categorical(&model.initial_state, u_init),
                            };
                            let mut dwell: usize = 0;

                            let d_sched_base = d * tp1 * s;
                            let d_prob_base = d * t_total * ss;
                            let d_toll_base = d * ss;
                            let has_tc = has_trans_costs[d];
                            let has_tu = has_trans_utils[d];

                            let mut total_c = flat_init_costs[d * s + state];
                            let mut total_e = 0.0;
                            let mut total_ly = 0.0;

                            if !is_life_table {
                                total_c += cost_node_w[0] * flat_costs[d_sched_base + state];
                                total_e += qaly_node_w[0] * flat_utils[d_sched_base + state];
                                if model.dead_state != Some(state) {
                                    total_ly += ly_node_w[0];
                                }
                            }

                            for t in 0..t_total {
                                let next_state = if !custom_age && !has_tunnels && unit_risk {
                                    let row_start = d_prob_base + t * ss + state * s;
                                    sample_categorical_cdf(
                                        &flat_base_cdfs[row_start..row_start + s],
                                        scratch.u_steps[t],
                                    )
                                } else {
                                    let mut mult = baseline.risk_multiplier;
                                    if has_tunnels {
                                        for adj in &config.tunnel_adjustments {
                                            if adj.state_index == state && dwell > 0 {
                                                let eff_dwell = dwell.min(adj.max_tunnel_cycles);
                                                mult *= adj
                                                    .hazard_multiplier_per_cycle
                                                    .powi(eff_dwell as i32);
                                            }
                                        }
                                    }

                                    if custom_age {
                                        let age_t = baseline.initial_age + (t as f64) * dt;
                                        build_transition_matrix_for_cycle_flat(
                                            model,
                                            strat,
                                            t,
                                            age_t,
                                            &mut scratch.custom_work_flat,
                                            &mut scratch.custom_p_flat,
                                        )?;
                                        let base_row =
                                            &scratch.custom_p_flat[state * s..(state + 1) * s];
                                        if (mult - 1.0).abs() <= 1.0e-15 {
                                            sample_categorical(base_row, scratch.u_steps[t])
                                        } else {
                                            scale_transition_row(
                                                base_row,
                                                state,
                                                mult,
                                                &mut scratch.row_buf,
                                            );
                                            sample_categorical(&scratch.row_buf, scratch.u_steps[t])
                                        }
                                    } else {
                                        let row_start = d_prob_base + t * ss + state * s;
                                        if (mult - 1.0).abs() <= 1.0e-15 {
                                            sample_categorical_cdf(
                                                &flat_base_cdfs[row_start..row_start + s],
                                                scratch.u_steps[t],
                                            )
                                        } else {
                                            let base_row =
                                                &flat_base_probs[row_start..row_start + s];
                                            scale_transition_row(
                                                base_row,
                                                state,
                                                mult,
                                                &mut scratch.row_buf,
                                            );
                                            sample_categorical(&scratch.row_buf, scratch.u_steps[t])
                                        }
                                    }
                                };

                                // One-time transition tolls from contiguous flat buffers
                                if has_tc {
                                    let toll =
                                        flat_trans_costs[d_toll_base + state * s + next_state];
                                    if toll != 0.0 {
                                        total_c += cost_toll_disc[t] * toll;
                                    }
                                }
                                if has_tu {
                                    let toll =
                                        flat_trans_utils[d_toll_base + state * s + next_state];
                                    if toll != 0.0 {
                                        total_e += qaly_toll_disc[t] * toll;
                                    }
                                }

                                if is_life_table {
                                    let row_t = d_sched_base + t * s;
                                    let c_mid = 0.5
                                        * (flat_costs[row_t + state]
                                            + flat_costs[row_t + next_state]);
                                    let e_mid = 0.5
                                        * (flat_utils[row_t + state]
                                            + flat_utils[row_t + next_state]);
                                    let ly_cur = if model.dead_state == Some(state) {
                                        0.0
                                    } else {
                                        1.0
                                    };
                                    let ly_nxt = if model.dead_state == Some(next_state) {
                                        0.0
                                    } else {
                                        1.0
                                    };
                                    total_c += cost_cycle_w[t] * c_mid;
                                    total_e += qaly_cycle_w[t] * e_mid;
                                    total_ly += ly_cycle_w[t] * 0.5 * (ly_cur + ly_nxt);
                                } else {
                                    let k = t + 1;
                                    let row_k = d_sched_base + k * s;
                                    total_c += cost_node_w[k] * flat_costs[row_k + next_state];
                                    total_e += qaly_node_w[k] * flat_utils[row_k + next_state];
                                    if model.dead_state != Some(next_state) {
                                        total_ly += ly_node_w[k];
                                    }
                                }

                                if next_state == state {
                                    dwell += 1;
                                } else {
                                    dwell = 0;
                                    state = next_state;
                                }
                            }

                            stats.cost_acc[d].push(total_c)?;
                            stats.qaly_acc[d].push(total_e)?;
                            stats.ly_acc[d].push(total_ly)?;
                            scratch.pat_costs[d] = total_c;
                            scratch.pat_qalys[d] = total_e;

                            if let Some(rc) = &mut stats.retained_costs_flat {
                                rc[d * chunk_len + local_idx] = total_c;
                            }
                            if let Some(rq) = &mut stats.retained_qalys_flat {
                                rq[d * chunk_len + local_idx] = total_e;
                            }
                        }

                        // Paired incremental contrasts vs strategy 0
                        for d in 1..d_count {
                            let dc = scratch.pat_costs[d] - scratch.pat_costs[0];
                            let de = scratch.pat_qalys[d] - scratch.pat_qalys[0];
                            stats.dc_acc[d - 1].push(dc)?;
                            stats.de_acc[d - 1].push(de)?;
                            stats.cov_acc[d - 1].push(dc, de)?;
                        }
                    }
                    Ok(stats)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MarkovceaError::InvalidParameter {
                    context: String::from("run_microsim worker"),
                    detail: String::from("worker thread panicked"),
                }),
            })
            .collect()
    });

    // Deterministically merge chunk accumulators in chunk order
    let mut merged_cost = vec![WelfordAccumulator::new(); d_count];
    let mut merged_qaly = vec![WelfordAccumulator::new(); d_count];
    let mut merged_ly = vec![WelfordAccumulator::new(); d_count];
    let mut merged_dc = vec![WelfordAccumulator::new(); d_count.saturating_sub(1)];
    let mut merged_de = vec![WelfordAccumulator::new(); d_count.saturating_sub(1)];
    let mut merged_cov = vec![CovarianceAccumulator::new(); d_count.saturating_sub(1)];

    let mut all_costs = if config.retain_patient_outcomes {
        Some(vec![Vec::with_capacity(config.n_patients); d_count])
    } else {
        None
    };
    let mut all_qalys = if config.retain_patient_outcomes {
        Some(vec![Vec::with_capacity(config.n_patients); d_count])
    } else {
        None
    };

    for chunk_res in chunk_results {
        let chunk = chunk_res?;
        let clen = chunk.chunk_len;
        for d in 0..d_count {
            merged_cost[d].merge(&chunk.cost_acc[d]);
            merged_qaly[d].merge(&chunk.qaly_acc[d]);
            merged_ly[d].merge(&chunk.ly_acc[d]);
        }
        for d in 1..d_count {
            merged_dc[d - 1].merge(&chunk.dc_acc[d - 1]);
            merged_de[d - 1].merge(&chunk.de_acc[d - 1]);
            merged_cov[d - 1].merge(&chunk.cov_acc[d - 1]);
        }
        if let (Some(dst_c), Some(src_c)) = (&mut all_costs, chunk.retained_costs_flat) {
            for (d, dst_vec) in dst_c.iter_mut().enumerate() {
                dst_vec.extend_from_slice(&src_c[d * clen..(d + 1) * clen]);
            }
        }
        if let (Some(dst_q), Some(src_q)) = (&mut all_qalys, chunk.retained_qalys_flat) {
            for (d, dst_vec) in dst_q.iter_mut().enumerate() {
                dst_vec.extend_from_slice(&src_q[d * clen..(d + 1) * clen]);
            }
        }
    }

    let mut strategies = Vec::with_capacity(d_count);
    let mut costs_iter = all_costs.map(Vec::into_iter);
    let mut qalys_iter = all_qalys.map(Vec::into_iter);

    for d in 0..d_count {
        strategies.push(MicrosimStrategyResult {
            strategy_index: d,
            strategy_name: model.strategies[d].name.clone(),
            mean_cost: merged_cost[d].mean().unwrap_or(0.0),
            sd_cost: merged_cost[d].std_dev().unwrap_or(0.0),
            mcse_cost: merged_cost[d].standard_error().unwrap_or(0.0),
            mean_qaly: merged_qaly[d].mean().unwrap_or(0.0),
            sd_qaly: merged_qaly[d].std_dev().unwrap_or(0.0),
            mcse_qaly: merged_qaly[d].standard_error().unwrap_or(0.0),
            mean_life_years: merged_ly[d].mean().unwrap_or(0.0),
            patient_costs: costs_iter.as_mut().and_then(Iterator::next),
            patient_qalys: qalys_iter.as_mut().and_then(Iterator::next),
        });
    }

    let mut incremental_vs_reference = Vec::with_capacity(d_count.saturating_sub(1));
    for d in 1..d_count {
        incremental_vs_reference.push(IncrementalMcse {
            strategy_index: d,
            mean_delta_cost: merged_dc[d - 1].mean().unwrap_or(0.0),
            mcse_delta_cost: merged_dc[d - 1].standard_error().unwrap_or(0.0),
            mean_delta_qaly: merged_de[d - 1].mean().unwrap_or(0.0),
            mcse_delta_qaly: merged_de[d - 1].standard_error().unwrap_or(0.0),
            cov_delta_cost_qaly: merged_cov[d - 1].covariance().unwrap_or(0.0),
        });
    }

    Ok(MicrosimResult {
        n_patients: config.n_patients,
        used_crn: config.use_crn,
        strategies,
        incremental_vs_reference,
    })
}
