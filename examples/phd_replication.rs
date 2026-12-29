//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run from the repository root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Structure:
//! - Part I (Monte Carlo Finite-Sample Evaluation):
//!   - Study 1A: Exact Gaussian-DGP Value of Information (EVPI & Strong–Oakley–Brennan 2014
//!     EVPPI via degree-3 Polynomial QR and auto-GCV natural cubic spline GAM, plus null noise
//!     covariate optimism diagnostic) across PSA sample sizes `N in {250, 1000, 4000}`.
//!   - Study 1B: First-order patient-level microsimulation finite-sample size (`alpha = 0.05`)
//!     and power study for `H0: E[INMB(lambda)] = 0` vs `H1: E[INMB(lambda)] != 0`, comparing
//!     Common Random Numbers (CRN) against independent patient streams across
//!     `M in {200, 500, 2000}`.
//! - Part II (Empirical Policy & HTA Replication Exercise):
//!   - 5-state, 4-strategy, 40-cycle U.S. oncology Markov CEA calibrated to real federal health
//!     moments documented in `docs/DATA_PROVENANCE.md` (CDC NCHS USALEEP 2010–2015,
//!     CMS Medicaid SDUD 2026 Q1–Q2, CMS Medicare SNF/HRRP FY 2024).
//!   - Quadrature sensitivity audit (`None`, `HalfCycle`, `LifeTable`, `Simpson`).
//!   - 10-parameter Cholesky-correlated PSA (Spearman Gaussian copula + Dirichlet simplex).
//!   - Frontier/ICER, CEAC/CEAF, 10-year Population EVPI, grouped SOB (2014) EVPPI research
//!     prioritization (auto-GCV GAM and inducing-point SoR GP), and a 35% CMS price-negotiation
//!     policy counterfactual on Combination Regimen.
//! - Outputs publication-ready LaTeX tables (`booktabs` + `threeparttable`) to `stdout`.

#![forbid(unsafe_code)]

use std::time::Instant;

use markovcea_core::rng::{normal_cdf, normal_pdf, seed_for_index};
use markovcea_core::{
    calibrate_gompertz_to_life_expectancy, compute_ceac_ceaf_with_threads,
    compute_evpi_with_threads, compute_evppi_with_threads, compute_frontier, compute_nmb,
    run_all_strategies, run_microsim, run_psa_in_place, CorrelationMatrix, CorrelationType,
    CycleCorrection, DirichletBlock, DiscountMethod, Distribution, DominanceStatus, EvppiConfig,
    EvppiMethod, MarkovModel, MarkovceaError, Matrix, MicrosimConfig, MortalityCombination,
    MortalityModel, ParameterSpec, PopulationVoiConfig, PsaConfig, PsaDraws, Result, StatePayoffs,
    StrategySpec, StrategySummary, TransitionSource, UsaleepCalibrationConfig, WelfordAccumulator,
    Xoshiro256PlusPlus,
};

const Z_975: f64 = 1.959_963_984_540_054;
const WTP_REF: f64 = 100_000.0;

// Real federal health dataset moments (see docs/DATA_PROVENANCE.md & benchmarks/data/calibration.json)
const USALEEP_E0: f64 = 78.775_585;
const SDUD_SOC_ANNUAL: f64 = 3_098.554_641_075_950_7;
const SDUD_MONO_ANNUAL: f64 = 6_042.181_550_098_104;
const SDUD_TARGETED_ANNUAL: f64 = 10_535.085_779_658_231;
const SDUD_COMBO_ANNUAL: f64 = 17_351.905_990_025_323;
const SDUD_DRUG_CV: f64 = 0.35;
const HRRP_ACUTE_TOLL: f64 = 18_043.086_886_285_477;
const HRRP_PROGRESSED_ANNUAL: f64 = 20_749.549_919_228_295;

#[derive(Debug, Clone)]
struct McMetric {
    bias: f64,
    rmse: f64,
    coverage_95: f64,
    mean_se: f64,
    mean_cv: Option<f64>,
    mean_r2: Option<f64>,
    mean_edf: Option<f64>,
}

#[derive(Debug, Clone)]
struct Study1ARow {
    n_draws: usize,
    evpi: McMetric,
    evppi_poly: McMetric,
    evppi_gam: McMetric,
    null_poly_mean: f64,
    null_gam_mean: f64,
}

#[derive(Debug, Clone)]
struct Study1ASummary {
    replications: usize,
    true_evpi: f64,
    true_evppi_theta0: f64,
    rows: Vec<Study1ARow>,
}

#[derive(Debug, Clone, Copy)]
struct PowerArmStats {
    bias: f64,
    rmse: f64,
    coverage_95: f64,
    reject_rate_05: f64,
    mean_mcse: f64,
}

#[derive(Debug, Clone)]
struct Study1BRow {
    m_patients: usize,
    delta_inmb: f64,
    c_drug_new: f64,
    crn: PowerArmStats,
    indep: PowerArmStats,
    vrf_crn: f64,
}

#[derive(Debug, Clone)]
struct Study1BSummary {
    replications: usize,
    rows: Vec<Study1BRow>,
}

#[derive(Debug, Clone)]
struct GroupEvppiSummary {
    label: String,
    method_label: String,
    evppi: f64,
    se: Option<f64>,
    cv_evppi: Option<f64>,
    ratio_to_evpi: f64,
    pop_evppi: f64,
    mean_r2: f64,
    mean_edf: f64,
}

fn exact_normal_voi(mu: f64, sigma: f64) -> Result<f64> {
    if sigma <= 0.0 || !sigma.is_finite() || !mu.is_finite() {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("exact_normal_voi"),
            detail: format!("require finite mu and sigma > 0, got ({mu}, {sigma})"),
        });
    }
    let z = mu.abs() / sigma;
    Ok(sigma * normal_pdf(z) - mu.abs() * normal_cdf(-z)?)
}

fn parallel_map<T, F>(count: usize, n_threads: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let workers = n_threads.clamp(1, count.max(1));
    if workers == 1 || count <= 1 {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(f(i)?);
        }
        return Ok(out);
    }
    let chunk_size = count.div_ceil(workers);
    let f_ref = &f;
    let chunk_results: Vec<Result<Vec<T>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut start = 0usize;
        while start < count {
            let end = (start + chunk_size).min(count);
            handles.push(scope.spawn(move || -> Result<Vec<T>> {
                let mut local = Vec::with_capacity(end - start);
                for idx in start..end {
                    local.push(f_ref(idx)?);
                }
                Ok(local)
            }));
            start = end;
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(MarkovceaError::InvalidParameter {
                        context: String::from("parallel_map worker"),
                        detail: String::from("worker thread panicked"),
                    })
                })
            })
            .collect()
    });
    let mut out = Vec::with_capacity(count);
    for chunk in chunk_results {
        out.extend(chunk?);
    }
    Ok(out)
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn status_short(status: DominanceStatus) -> &'static str {
    match status {
        DominanceStatus::Undominated => "Undominated",
        DominanceStatus::StrictlyDominated => "Strictly dom.",
        DominanceStatus::ExtendedlyDominated => "Ext. dom.",
    }
}

fn fmt_usd(v: f64) -> String {
    let neg = v < 0.0;
    let s = format!("{:.0}", v.abs());
    let mut out = String::with_capacity(s.len() + s.len() / 3 + 2);
    if neg {
        out.push('-');
    }
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn fmt_usd_2(v: f64) -> String {
    let neg = v < 0.0;
    let formatted = format!("{:.2}", v.abs());
    let (int_part, frac_part) = match formatted.split_once('.') {
        Some((a, b)) => (a, b),
        None => (formatted.as_str(), "00"),
    };
    let mut out = String::with_capacity(formatted.len() + int_part.len() / 3 + 2);
    if neg {
        out.push('-');
    }
    let bytes = int_part.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out.push('.');
    out.push_str(frac_part);
    out
}

fn tex(line: &str) {
    println!("{line}");
}

fn fmt_usd_millions(v: f64) -> String {
    fmt_usd_2(v / 1.0e6)
}

fn summarize_metric(
    estimates: &[f64],
    ses: &[f64],
    cvs: Option<&[f64]>,
    r2s: Option<&[f64]>,
    edfs: Option<&[f64]>,
    truth: f64,
) -> Result<McMetric> {
    let r = estimates.len() as f64;
    let mut err_acc = WelfordAccumulator::new();
    let mut sq_err_acc = WelfordAccumulator::new();
    let mut se_acc = WelfordAccumulator::new();
    let mut covered = 0usize;
    for (&est, &se) in estimates.iter().zip(ses.iter()) {
        let e = est - truth;
        err_acc.push(e)?;
        sq_err_acc.push(e * e)?;
        se_acc.push(se)?;
        if e.abs() <= Z_975 * se {
            covered += 1;
        }
    }
    let mean_cv = match cvs {
        Some(slice) => {
            let mut acc = WelfordAccumulator::new();
            for &v in slice {
                acc.push(v)?;
            }
            acc.mean()
        }
        None => None,
    };
    let mean_r2 = match r2s {
        Some(slice) => {
            let mut acc = WelfordAccumulator::new();
            for &v in slice {
                acc.push(v)?;
            }
            acc.mean()
        }
        None => None,
    };
    let mean_edf = match edfs {
        Some(slice) => {
            let mut acc = WelfordAccumulator::new();
            for &v in slice {
                acc.push(v)?;
            }
            acc.mean()
        }
        None => None,
    };
    Ok(McMetric {
        bias: err_acc.mean().unwrap_or(0.0),
        rmse: sq_err_acc.mean().unwrap_or(0.0).sqrt(),
        coverage_95: (covered as f64) / r,
        mean_se: se_acc.mean().unwrap_or(0.0),
        mean_cv,
        mean_r2,
        mean_edf,
    })
}

/// Study 1A: Exact Gaussian-DGP EVPI and SOB (2014) EVPPI finite-sample Monte Carlo study.
fn run_study_1a(n_threads: usize) -> Result<Study1ASummary> {
    let mu: f64 = 1_500.0;
    let a: f64 = 4_000.0;
    let b: f64 = 3_000.0;
    let sigma_tot = (a * a + b * b).sqrt(); // 5,000.0
    let true_evpi = exact_normal_voi(mu, sigma_tot)?;
    let true_evppi_0 = exact_normal_voi(mu, a)?;

    let sample_sizes = [250_usize, 1_000, 4_000];
    let replications = 200_usize;
    let base_seed = 20_261_229_u64;
    let mut rows = Vec::with_capacity(sample_sizes.len());

    #[derive(Clone, Copy)]
    struct Rep1A {
        evpi: f64,
        evpi_mcse: f64,
        poly_evppi: f64,
        poly_se: f64,
        poly_cv: f64,
        poly_r2: f64,
        poly_edf: f64,
        gam_evppi: f64,
        gam_se: f64,
        gam_cv: f64,
        gam_r2: f64,
        gam_edf: f64,
        null_poly: f64,
        null_gam: f64,
    }

    for &n_draws in &sample_sizes {
        let reps = parallel_map(replications, n_threads, |rep| {
            let seed = seed_for_index(base_seed ^ (n_draws as u64), rep as u64);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let costs = vec![0.0; n_draws * 2];
            let mut qalys = vec![0.0; n_draws * 2];
            let mut params = vec![0.0; n_draws * 3];
            for i in 0..n_draws {
                let t0 = rng.next_standard_normal();
                let t1 = rng.next_standard_normal();
                let t2 = rng.next_standard_normal();
                let inmb = mu + a * t0 + b * t1;
                qalys[i * 2 + 1] = inmb / WTP_REF;
                params[i * 3] = t0;
                params[i * 3 + 1] = t1;
                params[i * 3 + 2] = t2;
            }
            let draws = PsaDraws::from_matched_draws(
                vec![String::from("Ref"), String::from("Trt")],
                vec![
                    String::from("theta_0"),
                    String::from("theta_1"),
                    String::from("theta_2_noise"),
                ],
                Matrix::from_vec(n_draws, 2, costs)?,
                Matrix::from_vec(n_draws, 2, qalys)?,
                Matrix::from_vec(n_draws, 3, params)?,
            )?;

            let evpi_res = compute_evpi_with_threads(&draws, &[WTP_REF], None, 1)?;
            let evpi_pt = &evpi_res.points[0];

            let poly_cfg = EvppiConfig {
                parameter_indices: vec![0],
                method: EvppiMethod::Polynomial { degree: 3 },
                use_incremental_nmb: true,
                bootstrap_replicates: 60,
                cv_folds: 5,
                seed: seed_for_index(seed, 11),
                population: None,
            };
            let poly_res = compute_evppi_with_threads(&draws, &[WTP_REF], &poly_cfg, 1)?;
            let poly_pt = &poly_res.points[0];

            let gam_cfg = EvppiConfig {
                parameter_indices: vec![0],
                method: EvppiMethod::GamSpline {
                    n_knots: 8,
                    penalty: 1.0,
                    auto_gcv: true,
                    include_interactions: false,
                },
                use_incremental_nmb: true,
                bootstrap_replicates: 60,
                cv_folds: 5,
                seed: seed_for_index(seed, 23),
                population: None,
            };
            let gam_res = compute_evppi_with_threads(&draws, &[WTP_REF], &gam_cfg, 1)?;
            let gam_pt = &gam_res.points[0];

            let null_poly_cfg = EvppiConfig {
                parameter_indices: vec![2],
                method: EvppiMethod::Polynomial { degree: 3 },
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 0,
                seed,
                population: None,
            };
            let null_poly =
                compute_evppi_with_threads(&draws, &[WTP_REF], &null_poly_cfg, 1)?.points[0].evppi;

            let null_gam_cfg = EvppiConfig {
                parameter_indices: vec![2],
                method: EvppiMethod::GamSpline {
                    n_knots: 8,
                    penalty: 1.0,
                    auto_gcv: true,
                    include_interactions: false,
                },
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 0,
                seed,
                population: None,
            };
            let null_gam =
                compute_evppi_with_threads(&draws, &[WTP_REF], &null_gam_cfg, 1)?.points[0].evppi;

            Ok(Rep1A {
                evpi: evpi_pt.evpi,
                evpi_mcse: evpi_pt.mcse,
                poly_evppi: poly_pt.evppi,
                poly_se: poly_pt.standard_error.unwrap_or(0.0),
                poly_cv: poly_pt.cv_evppi.unwrap_or(poly_pt.evppi),
                poly_r2: poly_pt.diagnostics[0].r_squared,
                poly_edf: poly_pt.diagnostics[0].edf,
                gam_evppi: gam_pt.evppi,
                gam_se: gam_pt.standard_error.unwrap_or(0.0),
                gam_cv: gam_pt.cv_evppi.unwrap_or(gam_pt.evppi),
                gam_r2: gam_pt.diagnostics[0].r_squared,
                gam_edf: gam_pt.diagnostics[0].edf,
                null_poly,
                null_gam,
            })
        })?;

        let evpi_vals: Vec<f64> = reps.iter().map(|r| r.evpi).collect();
        let evpi_ses: Vec<f64> = reps.iter().map(|r| r.evpi_mcse).collect();
        let poly_vals: Vec<f64> = reps.iter().map(|r| r.poly_evppi).collect();
        let poly_ses: Vec<f64> = reps.iter().map(|r| r.poly_se).collect();
        let poly_cvs: Vec<f64> = reps.iter().map(|r| r.poly_cv).collect();
        let poly_r2s: Vec<f64> = reps.iter().map(|r| r.poly_r2).collect();
        let poly_edfs: Vec<f64> = reps.iter().map(|r| r.poly_edf).collect();
        let gam_vals: Vec<f64> = reps.iter().map(|r| r.gam_evppi).collect();
        let gam_ses: Vec<f64> = reps.iter().map(|r| r.gam_se).collect();
        let gam_cvs: Vec<f64> = reps.iter().map(|r| r.gam_cv).collect();
        let gam_r2s: Vec<f64> = reps.iter().map(|r| r.gam_r2).collect();
        let gam_edfs: Vec<f64> = reps.iter().map(|r| r.gam_edf).collect();

        let mut null_poly_acc = WelfordAccumulator::new();
        let mut null_gam_acc = WelfordAccumulator::new();
        for r in &reps {
            null_poly_acc.push(r.null_poly)?;
            null_gam_acc.push(r.null_gam)?;
        }

        rows.push(Study1ARow {
            n_draws,
            evpi: summarize_metric(&evpi_vals, &evpi_ses, None, None, None, true_evpi)?,
            evppi_poly: summarize_metric(
                &poly_vals,
                &poly_ses,
                Some(&poly_cvs),
                Some(&poly_r2s),
                Some(&poly_edfs),
                true_evppi_0,
            )?,
            evppi_gam: summarize_metric(
                &gam_vals,
                &gam_ses,
                Some(&gam_cvs),
                Some(&gam_r2s),
                Some(&gam_edfs),
                true_evppi_0,
            )?,
            null_poly_mean: null_poly_acc.mean().unwrap_or(0.0),
            null_gam_mean: null_gam_acc.mean().unwrap_or(0.0),
        });
    }

    Ok(Study1ASummary {
        replications,
        true_evpi,
        true_evppi_theta0: true_evppi_0,
        rows,
    })
}

fn build_3state_power_model(c_drug_new: f64) -> Result<MarkovModel> {
    let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: USALEEP_E0,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1.0e-13,
    })?;
    let h_soc = Matrix::from_vec(3, 3, vec![0.0, 0.14, 0.01, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0])?;
    let h_new = Matrix::from_vec(
        3,
        3,
        vec![0.0, 0.14 * 0.65, 0.01, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0],
    )?;
    Ok(MarkovModel {
        state_names: vec![
            String::from("Stable"),
            String::from("Progressed"),
            String::from("Dead"),
        ],
        dead_state: Some(2),
        initial_state: vec![1.0, 0.0, 0.0],
        n_cycles: 20,
        cycle_length: 1.0,
        start_age: 60.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::Continuous,
        background_mortality: MortalityModel::GompertzMakeham(gm),
        strategies: vec![
            StrategySpec {
                name: String::from("SoC"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![h_soc],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![4_000.0, 18_000.0, 0.0]],
                    state_utilities: vec![vec![0.82, 0.56, 0.0]],
                    initial_costs: None,
                    transition_costs: None,
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("New Therapy"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![h_new],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![c_drug_new, 18_000.0, 0.0]],
                    state_utilities: vec![vec![0.82, 0.56, 0.0]],
                    initial_costs: None,
                    transition_costs: None,
                    transition_utilities: None,
                },
            },
        ],
    })
}

fn calibrate_drug_cost_for_inmb(target_delta_inmb: f64) -> Result<f64> {
    let eval_inmb = |c_drug: f64| -> Result<f64> {
        let model = build_3state_power_model(c_drug)?;
        let cohorts = run_all_strategies(&model)?;
        let dc = cohorts[1].total_cost - cohorts[0].total_cost;
        let de = cohorts[1].total_qaly - cohorts[0].total_qaly;
        Ok(WTP_REF * de - dc)
    };
    let f0 = eval_inmb(0.0)?;
    let f1 = eval_inmb(1_000.0)?;
    let slope = (f1 - f0) / 1_000.0;
    let c_sol = (target_delta_inmb - f0) / slope;
    if !c_sol.is_finite() || c_sol <= 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("calibrate_drug_cost_for_inmb"),
            detail: format!("non-positive solved drug cost {c_sol} for delta={target_delta_inmb}"),
        });
    }
    let check = eval_inmb(c_sol)?;
    if (check - target_delta_inmb).abs() > 1.0e-8 {
        return Err(MarkovceaError::ConvergenceFailed {
            algorithm: String::from("calibrate_drug_cost_for_inmb"),
            iterations: 1,
            residual: (check - target_delta_inmb).abs(),
        });
    }
    Ok(c_sol)
}

fn eval_microsim_inmb(
    model: &MarkovModel,
    m_patients: usize,
    seed: u64,
    use_crn: bool,
) -> Result<(f64, f64)> {
    let mut cfg = MicrosimConfig::new(m_patients, seed)?;
    cfg.use_crn = use_crn;
    cfg.n_threads = 1;
    let sim = run_microsim(model, &cfg)?;
    let inc = &sim.incremental_vs_reference[0];
    let inmb = WTP_REF * inc.mean_delta_qaly - inc.mean_delta_cost;
    let m_f = m_patients as f64;
    let var_inmb_mean = WTP_REF * WTP_REF * inc.mcse_delta_qaly * inc.mcse_delta_qaly
        + inc.mcse_delta_cost * inc.mcse_delta_cost
        - 2.0 * WTP_REF * inc.cov_delta_cost_qaly / m_f;
    let mcse_inmb = var_inmb_mean.max(0.0).sqrt();
    Ok((inmb, mcse_inmb))
}

fn summarize_power_arm(pairs: &[(f64, f64)], delta_true: f64) -> Result<PowerArmStats> {
    let r = pairs.len() as f64;
    let mut err_acc = WelfordAccumulator::new();
    let mut sq_err_acc = WelfordAccumulator::new();
    let mut mcse_acc = WelfordAccumulator::new();
    let mut covered = 0usize;
    let mut rejected = 0usize;
    for &(est, se) in pairs {
        let e = est - delta_true;
        err_acc.push(e)?;
        sq_err_acc.push(e * e)?;
        mcse_acc.push(se)?;
        if e.abs() <= Z_975 * se {
            covered += 1;
        }
        if se > 0.0 && (est / se).abs() > Z_975 {
            rejected += 1;
        }
    }
    Ok(PowerArmStats {
        bias: err_acc.mean().unwrap_or(0.0),
        rmse: sq_err_acc.mean().unwrap_or(0.0).sqrt(),
        coverage_95: (covered as f64) / r,
        reject_rate_05: (rejected as f64) / r,
        mean_mcse: mcse_acc.mean().unwrap_or(0.0),
    })
}

/// Study 1B: First-order microsimulation finite-sample size & power (CRN vs Independent).
fn run_study_1b(n_threads: usize) -> Result<Study1BSummary> {
    let patient_sizes = [200_usize, 500, 2_000];
    let deltas = [0.0_f64, 2_500.0, 5_000.0, 10_000.0];
    let replications = 200_usize;
    let base_seed = 90_261_229_u64;

    let mut rows = Vec::with_capacity(patient_sizes.len() * deltas.len());
    for &delta in &deltas {
        let c_drug = calibrate_drug_cost_for_inmb(delta)?;
        let model = build_3state_power_model(c_drug)?;
        for &m_patients in &patient_sizes {
            let model_ref = &model;
            let pairs = parallel_map(replications, n_threads, |rep| {
                let s = seed_for_index(
                    base_seed ^ ((m_patients as u64) << 16) ^ (delta.to_bits() >> 32),
                    rep as u64,
                );
                let crn = eval_microsim_inmb(model_ref, m_patients, s, true)?;
                let indep =
                    eval_microsim_inmb(model_ref, m_patients, s.wrapping_add(1_000_003), false)?;
                Ok((crn, indep))
            })?;
            let crn_pairs: Vec<(f64, f64)> = pairs.iter().map(|p| p.0).collect();
            let indep_pairs: Vec<(f64, f64)> = pairs.iter().map(|p| p.1).collect();
            let crn_stats = summarize_power_arm(&crn_pairs, delta)?;
            let indep_stats = summarize_power_arm(&indep_pairs, delta)?;
            let vrf_crn = if crn_stats.rmse > 0.0 {
                (indep_stats.rmse * indep_stats.rmse) / (crn_stats.rmse * crn_stats.rmse)
            } else {
                1.0
            };
            rows.push(Study1BRow {
                m_patients,
                delta_inmb: delta,
                c_drug_new: c_drug,
                crn: crn_stats,
                indep: indep_stats,
                vrf_crn,
            });
        }
    }

    Ok(Study1BSummary { replications, rows })
}

fn build_oncology_model(
    cycle_correction: CycleCorrection,
    discount_method: DiscountMethod,
    combo_cost_multiplier: f64,
) -> Result<MarkovModel> {
    let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: USALEEP_E0,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1.0e-13,
    })?;
    let base_h = Matrix::from_vec(
        5,
        5,
        vec![
            0.0, 0.13, 0.04, 0.05, 0.02, // Stable
            0.0, 0.0, 0.09, 0.01, 0.15, // Progressed
            0.14, 0.44, 0.0, 0.04, 0.26, // Acute Event
            0.06, 0.02, 0.01, 0.0, 0.01, // Remission
            0.0, 0.0, 0.0, 0.0, 0.0, // Dead
        ],
    )?;
    let mut mono_h = base_h.clone();
    mono_h.set(0, 1, 0.13 * 0.86)?;
    mono_h.set(1, 4, 0.15 * 0.90)?;

    let mut targ_h = base_h.clone();
    targ_h.set(0, 1, 0.13 * 0.72)?;
    targ_h.set(0, 3, 0.05 * 1.25)?;
    targ_h.set(1, 4, 0.15 * 0.78)?;

    let mut combo_h = base_h.clone();
    combo_h.set(0, 1, 0.13 * 0.58)?;
    combo_h.set(0, 3, 0.05 * 1.50)?;
    combo_h.set(1, 4, 0.15 * 0.66)?;

    let mut tolls = Matrix::zeros(5, 5);
    tolls.set(0, 2, HRRP_ACUTE_TOLL)?;
    tolls.set(1, 2, HRRP_ACUTE_TOLL * 1.15)?;
    tolls.set(1, 4, HRRP_ACUTE_TOLL * 0.55)?;

    let prog_c = HRRP_PROGRESSED_ANNUAL;
    let acute_c = HRRP_ACUTE_TOLL * 1.90;
    let rem_c = SDUD_SOC_ANNUAL * 0.45;
    let combo_c = SDUD_COMBO_ANNUAL * combo_cost_multiplier;

    Ok(MarkovModel {
        state_names: vec![
            String::from("Stable"),
            String::from("Progressed"),
            String::from("Acute Event"),
            String::from("Remission"),
            String::from("Dead"),
        ],
        dead_state: Some(4),
        initial_state: vec![1.0, 0.0, 0.0, 0.0, 0.0],
        n_cycles: 40,
        cycle_length: 1.0,
        start_age: 62.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction,
        discount_method,
        background_mortality: MortalityModel::GompertzMakeham(gm),
        strategies: vec![
            StrategySpec {
                name: String::from("Standard of Care"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![base_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![SDUD_SOC_ANNUAL, prog_c, acute_c, rem_c, 0.0]],
                    state_utilities: vec![vec![0.80, 0.58, 0.44, 0.90, 0.0]],
                    initial_costs: Some(vec![800.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Monotherapy (Gen-1)"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![mono_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        SDUD_MONO_ANNUAL,
                        prog_c + 0.35 * (SDUD_MONO_ANNUAL - SDUD_SOC_ANNUAL),
                        acute_c,
                        rem_c,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.81, 0.59, 0.44, 0.90, 0.0]],
                    initial_costs: Some(vec![1_100.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Targeted Therapy"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![targ_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        SDUD_TARGETED_ANNUAL,
                        prog_c + 0.45 * (SDUD_TARGETED_ANNUAL - SDUD_SOC_ANNUAL),
                        acute_c,
                        rem_c * 1.15,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.83, 0.61, 0.45, 0.92, 0.0]],
                    initial_costs: Some(vec![1_600.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Combination Regimen"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![combo_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        combo_c,
                        prog_c + 0.55 * (combo_c - SDUD_SOC_ANNUAL),
                        acute_c,
                        rem_c * 1.30,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.85, 0.63, 0.45, 0.93, 0.0]],
                    initial_costs: Some(vec![2_400.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls),
                    transition_utilities: None,
                },
            },
        ],
    })
}

fn run_oncology_psa(
    n_draws: usize,
    seed: u64,
    n_threads: usize,
    combo_cost_multiplier: f64,
) -> Result<PsaDraws> {
    let mut corr = Matrix::identity(10);
    corr.set(0, 1, 0.65)?;
    corr.set(1, 0, 0.65)?;
    corr.set(2, 3, 0.55)?;
    corr.set(3, 2, 0.55)?;
    corr.set(5, 6, 0.50)?;
    corr.set(6, 5, 0.50)?;

    let combo_mean = SDUD_COMBO_ANNUAL * combo_cost_multiplier;
    let psa_cfg = PsaConfig {
        n_draws,
        seed,
        n_threads,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr_targeted"),
                distribution: Distribution::lognormal_from_mean_se(0.72, 0.075)?,
            },
            ParameterSpec {
                name: String::from("hr_combo"),
                distribution: Distribution::lognormal_from_mean_se(0.58, 0.070)?,
            },
            ParameterSpec {
                name: String::from("cost_targeted"),
                distribution: Distribution::gamma_from_mean_se(
                    SDUD_TARGETED_ANNUAL,
                    SDUD_TARGETED_ANNUAL * SDUD_DRUG_CV,
                )?,
            },
            ParameterSpec {
                name: String::from("cost_combo"),
                distribution: Distribution::gamma_from_mean_se(
                    combo_mean,
                    combo_mean * SDUD_DRUG_CV,
                )?,
            },
            ParameterSpec {
                name: String::from("cost_acute_toll"),
                distribution: Distribution::gamma_from_mean_se(
                    HRRP_ACUTE_TOLL,
                    HRRP_ACUTE_TOLL * 0.18,
                )?,
            },
            ParameterSpec {
                name: String::from("u_stable"),
                distribution: Distribution::beta_from_mean_se(0.80, 0.035)?,
            },
            ParameterSpec {
                name: String::from("u_progressed"),
                distribution: Distribution::beta_from_mean_se(0.58, 0.045)?,
            },
            ParameterSpec {
                name: String::from("dir_prog_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("dir_acute_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("dir_rem_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
        ],
        dirichlet_blocks: vec![DirichletBlock {
            alphas: vec![65.0, 20.0, 25.0],
            param_indices: vec![7, 8, 9],
        }],
        correlation: Some(CorrelationMatrix {
            matrix: corr,
            correlation_type: CorrelationType::Spearman,
        }),
    };

    run_psa_in_place(
        &psa_cfg,
        || {
            build_oncology_model(
                CycleCorrection::HalfCycle,
                DiscountMethod::DiscreteStart,
                combo_cost_multiplier,
            )
        },
        move |theta, model| {
            let hr_targ = theta[0];
            let hr_combo = theta[1];
            let c_targ = theta[2];
            let c_combo = theta[3];
            let c_acute = theta[4];
            let u_stab = theta[5];
            let u_prog = theta[6];
            let h_prog_base = 0.22 * theta[7];
            let h_acute_base = 0.22 * theta[8];
            let h_rem_base = 0.22 * theta[9];

            for (d, strat) in model.strategies.iter_mut().enumerate() {
                if let TransitionSource::CompetingRiskHazards {
                    ref mut hazards, ..
                } = strat.transitions
                {
                    let h = &mut hazards[0];
                    match d {
                        0 => {
                            h.set(0, 1, h_prog_base)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base)?;
                        }
                        1 => {
                            h.set(0, 1, h_prog_base * 0.86)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base)?;
                        }
                        2 => {
                            h.set(0, 1, h_prog_base * hr_targ)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base * 1.25)?;
                            h.set(1, 4, 0.15 * (0.5 + 0.4 * hr_targ))?;
                        }
                        3 => {
                            h.set(0, 1, h_prog_base * hr_combo)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base * 1.50)?;
                            h.set(1, 4, 0.15 * (0.4 + 0.45 * hr_combo))?;
                        }
                        _ => {}
                    }
                }
                match d {
                    0 => {
                        let sc = &mut strat.payoffs.state_costs[0];
                        sc[2] = c_acute * 1.90;
                        let su = &mut strat.payoffs.state_utilities[0];
                        su[0] = u_stab;
                        su[1] = u_prog;
                    }
                    1 => {
                        let sc = &mut strat.payoffs.state_costs[0];
                        sc[2] = c_acute * 1.90;
                        let su = &mut strat.payoffs.state_utilities[0];
                        su[0] = (u_stab + 0.01).min(0.99);
                        su[1] = (u_prog + 0.01).min(0.99);
                    }
                    2 => {
                        let sc = &mut strat.payoffs.state_costs[0];
                        sc[0] = c_targ;
                        sc[1] = HRRP_PROGRESSED_ANNUAL + 0.45 * (c_targ - SDUD_SOC_ANNUAL).max(0.0);
                        sc[2] = c_acute * 1.90;
                        let su = &mut strat.payoffs.state_utilities[0];
                        su[0] = (u_stab + 0.03).min(0.99);
                        su[1] = (u_prog + 0.03).min(0.99);
                    }
                    3 => {
                        let sc = &mut strat.payoffs.state_costs[0];
                        sc[0] = c_combo;
                        sc[1] =
                            HRRP_PROGRESSED_ANNUAL + 0.55 * (c_combo - SDUD_SOC_ANNUAL).max(0.0);
                        sc[2] = c_acute * 1.90;
                        let su = &mut strat.payoffs.state_utilities[0];
                        su[0] = (u_stab + 0.05).min(0.99);
                        su[1] = (u_prog + 0.05).min(0.99);
                    }
                    _ => {}
                }
                if let Some(ref mut tolls) = strat.payoffs.transition_costs {
                    tolls.set(0, 2, c_acute)?;
                    tolls.set(1, 2, c_acute * 1.15)?;
                    tolls.set(1, 4, c_acute * 0.55)?;
                }
            }
            Ok(())
        },
    )
}

fn summarize_psa_frontier(draws: &PsaDraws) -> Result<Vec<StrategySummary>> {
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    let mut out = Vec::with_capacity(d_count);
    for d in 0..d_count {
        let mut c_acc = WelfordAccumulator::new();
        let mut q_acc = WelfordAccumulator::new();
        for i in 0..n {
            c_acc.push(draws.costs.get(i, d)?)?;
            q_acc.push(draws.qalys.get(i, d)?)?;
        }
        out.push(StrategySummary {
            strategy_index: d,
            strategy_name: draws.strategy_names[d].clone(),
            expected_cost: c_acc.mean().unwrap_or(0.0),
            expected_qaly: q_acc.mean().unwrap_or(0.0),
        });
    }
    Ok(out)
}

fn mean_diag(diags: &[markovcea_core::EvppiRegressionDiagnostics]) -> (f64, f64) {
    if diags.is_empty() {
        return (0.0, 0.0);
    }
    let k = diags.len() as f64;
    let r2 = diags.iter().map(|d| d.r_squared).sum::<f64>() / k;
    let edf = diags.iter().map(|d| d.edf).sum::<f64>() / k;
    (r2, edf)
}

fn main() -> Result<()> {
    let t_total = Instant::now();
    let n_threads = default_threads();

    println!("================================================================================");
    println!("  markovcea-rs Deepening Pass 3: Worked PhD Replication & Monte Carlo Study");
    println!(
        "  Threads detected: {n_threads} | Reference WTP: ${}/QALY",
        fmt_usd(WTP_REF)
    );
    println!("================================================================================\n");

    // -----------------------------------------------------------------------
    // Part I — Study 1A: Exact Gaussian-DGP EVPI & SOB (2014) EVPPI
    // -----------------------------------------------------------------------
    let t_1a = Instant::now();
    let s1a = run_study_1a(n_threads)?;
    let dt_1a = t_1a.elapsed().as_secs_f64();

    println!(
        "[Part I / Study 1A] Exact Gaussian-DGP VoI Monte Carlo (R={} reps/N, elapsed {:.2}s)",
        s1a.replications, dt_1a
    );
    println!(
        "  Analytical ground truths: EVPI* = ${:.2}, EVPPI*(theta_0) = ${:.2}, EVPPI*(theta_2=noise) = $0.00",
        s1a.true_evpi, s1a.true_evppi_theta0
    );
    for row in &s1a.rows {
        println!(
            "  N={:>5} | EVPI: bias={:+7.2} rmse={:6.2} cov95={:.3} | Poly3: bias={:+7.2} rmse={:6.2} cov95={:.3} cv={:6.2} | GAM: bias={:+7.2} rmse={:6.2} cov95={:.3} cv={:6.2} r2={:.3} edf={:.2} | Null(poly/gam)={:.2}/{:.2}",
            row.n_draws,
            row.evpi.bias,
            row.evpi.rmse,
            row.evpi.coverage_95,
            row.evppi_poly.bias,
            row.evppi_poly.rmse,
            row.evppi_poly.coverage_95,
            row.evppi_poly.mean_cv.unwrap_or(0.0),
            row.evppi_gam.bias,
            row.evppi_gam.rmse,
            row.evppi_gam.coverage_95,
            row.evppi_gam.mean_cv.unwrap_or(0.0),
            row.evppi_gam.mean_r2.unwrap_or(0.0),
            row.evppi_gam.mean_edf.unwrap_or(0.0),
            row.null_poly_mean,
            row.null_gam_mean,
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part I — Study 1B: Microsimulation Size & Power (CRN vs Independent)
    // -----------------------------------------------------------------------
    let t_1b = Instant::now();
    let s1b = run_study_1b(n_threads)?;
    let dt_1b = t_1b.elapsed().as_secs_f64();

    println!(
        "[Part I / Study 1B] Microsimulation INMB Size & Power (R={} reps/cell, elapsed {:.2}s)",
        s1b.replications, dt_1b
    );
    for row in &s1b.rows {
        println!(
            "  delta=${:>6} M={:>4} c_trt=${:>8.2} | CRN: bias={:+7.1} rmse={:6.1} mcse={:6.1} cov95={:.3} rej={:.3} | Indep: rmse={:6.1} mcse={:6.1} cov95={:.3} rej={:.3} | VRF={:.2}x",
            fmt_usd(row.delta_inmb),
            row.m_patients,
            row.c_drug_new,
            row.crn.bias,
            row.crn.rmse,
            row.crn.mean_mcse,
            row.crn.coverage_95,
            row.crn.reject_rate_05,
            row.indep.rmse,
            row.indep.mean_mcse,
            row.indep.coverage_95,
            row.indep.reject_rate_05,
            row.vrf_crn,
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // Part II — Empirical U.S. Oncology Policy & HTA Replication
    // -----------------------------------------------------------------------
    let t_2 = Instant::now();
    println!("[Part II] Empirical 5-State, 4-Strategy, 40-Cycle Oncology Markov CEA");
    println!(
        "  Calibrated to USALEEP e0={USALEEP_E0:.4} yr, SDUD SoC=${:.2}/yr (CV={SDUD_DRUG_CV:.2}), HRRP acute=${:.2}",
        SDUD_SOC_ANNUAL, HRRP_ACUTE_TOLL
    );

    // 2.1 Quadrature sensitivity audit
    let rules = [
        ("None (Left-Riemann)", CycleCorrection::None),
        ("HalfCycle (Trapezoid)", CycleCorrection::HalfCycle),
        ("LifeTable (Midpoint)", CycleCorrection::LifeTable),
        ("Simpson (1/3 + 3/8)", CycleCorrection::Simpson),
    ];
    println!("  Quadrature Sensitivity Audit (Deterministic Combo vs Targeted ICER):");
    let mut quad_combo_icers = Vec::new();
    for (label, rule) in rules {
        let m = build_oncology_model(rule, DiscountMethod::DiscreteStart, 1.0)?;
        let cohorts = run_all_strategies(&m)?;
        let summaries: Vec<StrategySummary> = cohorts
            .iter()
            .map(|c| StrategySummary {
                strategy_index: c.strategy_index,
                strategy_name: c.strategy_name.clone(),
                expected_cost: c.total_cost,
                expected_qaly: c.total_qaly,
            })
            .collect();
        let fr = compute_frontier(&summaries)?;
        let combo_row = fr
            .rows
            .iter()
            .find(|r| r.strategy_index == 3)
            .ok_or_else(|| MarkovceaError::EmptyInput {
                context: String::from("combo_row missing"),
            })?;
        let icer_val = combo_row.icer.unwrap_or(0.0);
        quad_combo_icers.push(icer_val);
        println!(
            "    {:<22} | Combo E[C]=${:>10} E[Q]={:.4} ICER=${:>9} | Frontier={:?}",
            label,
            fmt_usd_2(combo_row.expected_cost),
            combo_row.expected_qaly,
            fmt_usd_2(icer_val),
            fr.frontier_indices
        );
    }

    // 2.2 Baseline & Counterfactual 20,000-draw Cholesky-correlated PSA
    let n_psa = 20_000_usize;
    let wtp_grid = [0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0];
    let pop_cfg = PopulationVoiConfig {
        annual_incidence: vec![25_000.0],
        horizon_years: 10,
        discount_rate: 0.03,
    };
    let eff_pop = pop_cfg.effective_population()?;

    let base_draws = run_oncology_psa(n_psa, 20_261_228, n_threads, 1.0)?;
    let base_summaries = summarize_psa_frontier(&base_draws)?;
    let base_frontier = compute_frontier(&base_summaries)?;
    let base_nmb = compute_nmb(&base_draws, WTP_REF, 0)?;
    let base_ceac = compute_ceac_ceaf_with_threads(&base_draws, &wtp_grid, n_threads)?;
    let base_evpi = compute_evpi_with_threads(&base_draws, &wtp_grid, Some(&pop_cfg), n_threads)?;

    // Counterfactual: 35% CMS price negotiation discount on Combination Regimen (multiplier = 0.65)
    let cf_draws = run_oncology_psa(n_psa, 20_261_228, n_threads, 0.65)?;
    let cf_summaries = summarize_psa_frontier(&cf_draws)?;
    let cf_frontier = compute_frontier(&cf_summaries)?;
    let cf_nmb = compute_nmb(&cf_draws, WTP_REF, 0)?;
    let cf_ceac = compute_ceac_ceaf_with_threads(&cf_draws, &wtp_grid, n_threads)?;
    let cf_evpi = compute_evpi_with_threads(&cf_draws, &wtp_grid, Some(&pop_cfg), n_threads)?;

    // Invariant checks
    if base_frontier.frontier_indices.is_empty() || cf_frontier.frontier_indices.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("frontier invariant check"),
        });
    }
    for pt in base_ceac.points.iter().chain(cf_ceac.points.iter()) {
        let sum_p: f64 = pt.ceac_probs.iter().sum();
        if (sum_p - 1.0).abs() > 1.0e-12 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("CEAC sum invariant"),
                detail: format!("CEAC probabilities summed to {sum_p}"),
            });
        }
    }

    // 2.3 Grouped SOB (2014) EVPPI Research Prioritization at WTP = $100,000/QALY
    let evpi_100k = base_evpi.points[2].evpi;
    let evpi_100k_mcse = base_evpi.points[2].mcse;
    let pop_evpi_100k = base_evpi.points[2].population_evpi.unwrap_or(0.0);

    let groups: Vec<(&str, &str, Vec<usize>, EvppiMethod)> = vec![
        (
            "Clinical Efficacy (HRs)",
            "GAM auto-GCV (int.)",
            vec![0, 1],
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: true,
            },
        ),
        (
            "Drug Pricing (Targ. & Combo)",
            "GAM auto-GCV (int.)",
            vec![2, 3],
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: true,
            },
        ),
        (
            "Health Utilities (Stable/Prog.)",
            "GAM auto-GCV (int.)",
            vec![5, 6],
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: true,
            },
        ),
        (
            "Baseline Transition Simplex",
            "GP SoR (M=80)",
            vec![7, 8, 9],
            EvppiMethod::GaussianProcess {
                n_inducing: 80,
                length_scale: None,
                nugget: None,
            },
        ),
        (
            "Acute Event Toll Cost",
            "GAM auto-GCV",
            vec![4],
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: false,
            },
        ),
    ];

    let mut group_summaries = Vec::with_capacity(groups.len());
    for (g_idx, (label, method_label, params_idx, method)) in groups.into_iter().enumerate() {
        let cfg = EvppiConfig {
            parameter_indices: params_idx,
            method,
            use_incremental_nmb: true,
            bootstrap_replicates: 80,
            cv_folds: 5,
            seed: seed_for_index(777_000, g_idx as u64),
            population: Some(pop_cfg.clone()),
        };
        let res = compute_evppi_with_threads(&base_draws, &[WTP_REF], &cfg, n_threads)?;
        let pt = &res.points[0];
        if pt.evppi < -1.0e-9 || pt.evppi > pt.evpi + 1.0e-6 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("EVPPI bound invariant ({label})"),
                detail: format!("evppi={} outside [0, evpi={}]", pt.evppi, pt.evpi),
            });
        }
        let (mean_r2, mean_edf) = mean_diag(&pt.diagnostics);
        group_summaries.push(GroupEvppiSummary {
            label: String::from(label),
            method_label: String::from(method_label),
            evppi: pt.evppi,
            se: pt.standard_error,
            cv_evppi: pt.cv_evppi,
            ratio_to_evpi: pt.evppi_to_evpi_ratio,
            pop_evppi: pt.population_evppi.unwrap_or(0.0),
            mean_r2,
            mean_edf,
        });
    }
    group_summaries.sort_by(|a, b| b.evppi.total_cmp(&a.evppi));

    let dt_2 = t_2.elapsed().as_secs_f64();
    println!(
        "\n  PSA completed (N={n_psa} draws x 2 scenarios + 5 grouped EVPPIs, elapsed {dt_2:.2}s)"
    );
    println!(
        "  Effective 10-yr discounted population (I=25,000/yr, r=3%): {:.2} patients",
        eff_pop
    );
    println!(
        "  Baseline @ $100k/QALY: opt={} ({}), CEAF={:.4}, EVPI=${:.2} (MCSE ${:.2}), Pop EVPI=${}M",
        base_ceac.points[2].optimal_strategy,
        base_draws.strategy_names[base_ceac.points[2].optimal_strategy],
        base_ceac.points[2].ceaf_prob,
        evpi_100k,
        evpi_100k_mcse,
        fmt_usd_millions(pop_evpi_100k)
    );
    println!(
        "  35% Combo Discount @ $100k/QALY: opt={} ({}), CEAF={:.4}, EVPI=${:.2} (MCSE ${:.2}), Pop EVPI=${}M",
        cf_ceac.points[2].optimal_strategy,
        cf_draws.strategy_names[cf_ceac.points[2].optimal_strategy],
        cf_ceac.points[2].ceaf_prob,
        cf_evpi.points[2].evpi,
        cf_evpi.points[2].mcse,
        fmt_usd_millions(cf_evpi.points[2].population_evpi.unwrap_or(0.0))
    );
    println!(
        "  Baseline INMB vs SoC @ $100k: Mono=${}, Targeted=${}, Combo=${}",
        fmt_usd_2(base_nmb[1].mean_inmb),
        fmt_usd_2(base_nmb[2].mean_inmb),
        fmt_usd_2(base_nmb[3].mean_inmb),
    );
    println!(
        "  35% Disc INMB vs SoC @ $100k: Mono=${}, Targeted=${}, Combo=${}",
        fmt_usd_2(cf_nmb[1].mean_inmb),
        fmt_usd_2(cf_nmb[2].mean_inmb),
        fmt_usd_2(cf_nmb[3].mean_inmb),
    );
    println!();

    // -----------------------------------------------------------------------
    // Publication-Ready LaTeX Tables (booktabs + threeparttable)
    // -----------------------------------------------------------------------
    println!("================================================================================");
    println!("  PUBLICATION-READY LATEX TABLES (requires booktabs, threeparttable)");
    println!("================================================================================\n");

    // Table 1 — Monte Carlo Finite-Sample VoI Performance
    tex("% --- TABLE 1: Monte Carlo Finite-Sample VoI Performance ---");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance of EVPI and SOB (2014) EVPPI Estimators ($\lambda = \$100{{,}}000$/QALY, $R = {}$ Replications)}}",
        s1a.replications
    );
    tex(r"\label{tab:mc-voi}");
    tex(r"\small");
    tex(r"\begin{tabular}{rlrrrrrr}");
    tex(r"\toprule");
    tex(
        r"$N$ & Estimator & Bias (\$) & RMSE (\$) & 95\% Cov. & Mean SE (\$) & CV EVPPI (\$) & Null Mean (\$) \\",
    );
    tex(r"\midrule");
    for (i, row) in s1a.rows.iter().enumerate() {
        println!(
            r"{} & Exact EVPI & {:+.2} & {:.2} & {:.3} & {:.2} & --- & --- \\",
            row.n_draws, row.evpi.bias, row.evpi.rmse, row.evpi.coverage_95, row.evpi.mean_se
        );
        println!(
            r"{} & EVPPI Poly (deg 3, $\theta_0$) & {:+.2} & {:.2} & {:.3} & {:.2} & {:.2} & {:.2} \\",
            row.n_draws,
            row.evppi_poly.bias,
            row.evppi_poly.rmse,
            row.evppi_poly.coverage_95,
            row.evppi_poly.mean_se,
            row.evppi_poly.mean_cv.unwrap_or(0.0),
            row.null_poly_mean
        );
        println!(
            r"{} & EVPPI GAM auto-GCV ($\theta_0$) & {:+.2} & {:.2} & {:.3} & {:.2} & {:.2} & {:.2} \\",
            row.n_draws,
            row.evppi_gam.bias,
            row.evppi_gam.rmse,
            row.evppi_gam.coverage_95,
            row.evppi_gam.mean_se,
            row.evppi_gam.mean_cv.unwrap_or(0.0),
            row.null_gam_mean
        );
        if i + 1 < s1a.rows.len() {
            tex(r"\addlinespace");
        }
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}");
    tex(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Exact Gaussian DGP with $\text{{INMB}} = 1{{,}}500 + 4{{,}}000\theta_0 + 3{{,}}000\theta_1 + 0\cdot\theta_2$, $\theta_j \stackrel{{\text{{i.i.d.}}}}{{\sim}} \mathcal{{N}}(0,1)$. Closed-form targets: $\text{{EVPI}}^* = \${}$, $\text{{EVPPI}}^*(\theta_0) = \${}$, $\text{{EVPPI}}^*(\theta_2) = \$0.00$. SEs use opportunity-loss MCSE for EVPI and 60-replicate parametric coefficient bootstrap for EVPPI; CV EVPPI uses 5-fold cross-validation. Null Mean reports the estimated EVPPI on pure noise covariate $\theta_2$.",
        fmt_usd_2(s1a.true_evpi),
        fmt_usd_2(s1a.true_evppi_theta0)
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    // Table 2 — Microsimulation Size & Power Study
    tex("% --- TABLE 2: Microsimulation Finite-Sample Size & Power ---");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Finite-Sample Size ($\alpha = 0.05$) and Power of First-Order Microsimulation INMB Tests: CRN vs.\ Independent Streams ($R = {}$ Replications)}}",
        s1b.replications
    );
    tex(r"\label{tab:mc-power}");
    tex(r"\small");
    tex(r"\begin{tabular}{rrlrrrrrr}");
    tex(r"\toprule");
    tex(
        r"True $\delta$ (\$) & $M$ & $c_{\text{drug}}$ (\$) & CRN Bias & CRN RMSE & CRN Cov. & CRN Rej. & Indep.\ Rej. & VRF \\",
    );
    tex(r"\midrule");
    for (idx, row) in s1b.rows.iter().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            tex(r"\addlinespace");
        }
        println!(
            r"{} & {} & {} & {:+.1} & {:.1} & {:.3} & {:.3} & {:.3} & {:.2}$\times$ \\",
            fmt_usd(row.delta_inmb),
            row.m_patients,
            fmt_usd_2(row.c_drug_new),
            row.crn.bias,
            row.crn.rmse,
            row.crn.coverage_95,
            row.crn.reject_rate_05,
            row.indep.reject_rate_05,
            row.vrf_crn
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}");
    tex(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} 3-state, 20-cycle oncology Markov model with CDC USALEEP-calibrated Gompertz--Makeham mortality ($e_0 = {:.4}$ yr), half-cycle correction, and continuous discounting ($r = 3\%$). Drug cost $c_{{\text{{drug}}}}$ is solved analytically so exact cohort $\text{{INMB}}^*(\$100\text{{k}}) = \delta$. Rej.\ is the two-sided Wald rejection rate $|t| > 1.96$ (empirical size when $\delta = 0$; empirical power when $\delta > 0$). $\text{{VRF}} = \text{{RMSE}}_{{\text{{Indep}}}}^2 / \text{{RMSE}}_{{\text{{CRN}}}}^2$ measures Common Random Numbers variance reduction.",
        USALEEP_E0
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    // Table 3 — Empirical Policy & Counterfactual Frontier Table
    tex("% --- TABLE 3: Empirical Oncology CEA Frontier & Policy Counterfactual ---");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{U.S.\ Oncology Markov CEA Efficiency Frontier ($N = {}$ Correlated PSA Draws) and 35\% Price-Negotiation Counterfactual}}",
        fmt_usd(n_psa as f64)
    );
    tex(r"\label{tab:empirical-cea}");
    tex(r"\small");
    tex(r"\begin{tabular}{llrrrrr}");
    tex(r"\toprule");
    tex(r"Scenario & Strategy & $E[C]$ (\$) & $E[Q]$ & Status & ICER (\$/QALY) & CEAC@100k \\");
    tex(r"\midrule");
    for (sc_label, frontier, ceac) in [
        ("Baseline (SDUD)", &base_frontier, &base_ceac),
        ("35\\% Combo Disc.", &cf_frontier, &cf_ceac),
    ] {
        for r in &frontier.rows {
            let icer_str = match r.icer {
                Some(v) => fmt_usd_2(v),
                None => String::from("---"),
            };
            let ceac_p = ceac.points[2].ceac_probs[r.strategy_index];
            println!(
                r"{} & {} & {} & {:.4} & {} & {} & {:.3} \\",
                sc_label,
                r.strategy_name,
                fmt_usd_2(r.expected_cost),
                r.expected_qaly,
                status_short(r.status),
                icer_str,
                ceac_p
            );
        }
        if sc_label == "Baseline (SDUD)" {
            tex(r"\addlinespace");
        }
    }
    tex(r"\midrule");
    println!(
        r"\multicolumn{{7}}{{l}}{{\textit{{Decision Uncertainty at $\lambda = \$100{{,}}000$/QALY (10-yr Pop.\ = {} patients, $r = 3\%$):}}}} \\",
        fmt_usd(eff_pop)
    );
    println!(
        r"\multicolumn{{7}}{{l}}{{Baseline: Optimal = {} (CEAF = {:.3}), EVPI = \${} (MCSE \${}), Pop.\ EVPI = \${}M}} \\",
        base_draws.strategy_names[base_ceac.points[2].optimal_strategy],
        base_ceac.points[2].ceaf_prob,
        fmt_usd_2(evpi_100k),
        fmt_usd_2(evpi_100k_mcse),
        fmt_usd_millions(pop_evpi_100k)
    );
    println!(
        r"\multicolumn{{7}}{{l}}{{35\% Disc.: Optimal = {} (CEAF = {:.3}), EVPI = \${} (MCSE \${}), Pop.\ EVPI = \${}M}} \\",
        cf_draws.strategy_names[cf_ceac.points[2].optimal_strategy],
        cf_ceac.points[2].ceaf_prob,
        fmt_usd_2(cf_evpi.points[2].evpi),
        fmt_usd_2(cf_evpi.points[2].mcse),
        fmt_usd_millions(cf_evpi.points[2].population_evpi.unwrap_or(0.0))
    );
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}");
    tex(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} 5-state, 40-cycle Markov cohort model calibrated to CDC NCHS USALEEP ($e_0 = {:.4}$ yr), CMS Medicaid SDUD 2026 Q1--Q2 (annualized SoC = \${}, drug CV = {:.2}), and CMS Medicare SNF/HRRP FY 2024 (acute toll = \${}). Half-cycle correction, discrete start discounting ($r = 3\%$). Counterfactual applies a 35\% price reduction to Combination Regimen drug cost preserving CV = {:.2}.",
        USALEEP_E0,
        fmt_usd_2(SDUD_SOC_ANNUAL),
        SDUD_DRUG_CV,
        fmt_usd_2(HRRP_ACUTE_TOLL),
        SDUD_DRUG_CV
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    // Table 4 — Research Prioritization (Grouped SOB 2014 EVPPI)
    tex("% --- TABLE 4: Research Prioritization (Grouped SOB 2014 EVPPI) ---");
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Research Prioritization via Grouped SOB (2014) EVPPI at $\lambda = \$100{{,}}000$/QALY (Baseline Scenario, $N = {}$)}}",
        fmt_usd(n_psa as f64)
    );
    tex(r"\label{tab:evppi-groups}");
    tex(r"\small");
    tex(r"\begin{tabular}{llrrrrrr}");
    tex(r"\toprule");
    tex(
        r"Parameter Group ($\boldsymbol{\theta}_I$) & Metamodel & EVPPI (\$) & SE (\$) & CV (\$) & Share (\%) & Pop.\ (\$M) & $R^2$ / EDF \\",
    );
    tex(r"\midrule");
    for g in &group_summaries {
        let label = g.label.replace('&', r"\&");
        println!(
            r"{} & {} & {} & {} & {} & {:.1} & {} & {:.3} / {:.1} \\",
            label,
            g.method_label,
            fmt_usd_2(g.evppi),
            fmt_usd_2(g.se.unwrap_or(0.0)),
            fmt_usd_2(g.cv_evppi.unwrap_or(0.0)),
            100.0 * g.ratio_to_evpi,
            fmt_usd_millions(g.pop_evppi),
            g.mean_r2,
            g.mean_edf
        );
    }
    tex(r"\midrule");
    println!(
        r"Total Uncertainty (EVPI) & Exact Opp.\ Loss & {} & {} & --- & 100.0 & {} & --- \\",
        fmt_usd_2(evpi_100k),
        fmt_usd_2(evpi_100k_mcse),
        fmt_usd_millions(pop_evpi_100k)
    );
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}");
    tex(r"\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Incremental NMB formulation with 80-replicate parametric coefficient bootstrap SE and 5-fold cross-validated EVPPI. Share (\%) equals $100 \times \text{{EVPPI}} / \text{{EVPI}}$. Pop.\ (\$M) scales per-patient VoI by the 10-year discounted incident cohort ({} patients at $I = 25{{,}}000$/yr, $r = 3\%$). $R^2$ and EDF are averaged across the 3 incremental NMB regressions.",
        fmt_usd(eff_pop)
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    println!(
        "ALL PH.D. REPLICATION STUDIES & INVARIANT CHECKS PASSED in {:.2}s (Study 1A: {:.2}s, Study 1B: {:.2}s, Part II: {:.2}s).",
        t_total.elapsed().as_secs_f64(),
        dt_1a,
        dt_1b,
        dt_2
    );
    Ok(())
}
