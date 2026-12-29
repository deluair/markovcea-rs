//! Comprehensive Stage 6 integration & mathematical property tests for `markovcea-core`.
//!
//! Covers (34 integration & property tests):
//! 1. Exact closed-form analytical solutions (checked to <= 1e-10).
//! 2. Finite-difference verification of analytical derivatives, gradients, Jacobians, Hessians,
//!    and Value-of-Information envelope derivatives.
//! 3. Monte Carlo unbiasedness and 95% confidence-interval coverage on synthetic DGPs.
//! 4. Numerical invariance (currency scaling, row/strategy permutation, single- vs multi-thread).
//! 5. Edge-case & robustness tests (collinearity, rank deficiency, NaN/Inf rejection, tiny N,
//!    extreme parameters, boundary constraints — zero panics).

use std::f64::consts::PI;

use markovcea_core::cea::{
    classify_quadrant, compute_ceac_ceaf, compute_ceac_ceaf_with_threads, compute_frontier,
    compute_nmb,
};
use markovcea_core::cohort::{
    evaluate_all_strategies_totals_with_workspace, integrate_continuous_cohort_rk45,
    run_all_strategies, run_cohort, CohortWorkspace, CycleCorrection, DiscountMethod, MarkovModel,
    StatePayoffs, StrategySpec, TransitionSource, TreatmentEffect,
};
use markovcea_core::io::{CsvReader, CsvTable, JsonValue};
use markovcea_core::linalg::{
    axpy_unrolled4, bfgs_minimize, cholesky_lower, cholesky_solve, dormand_prince_rk45, dot_kahan,
    dot_unrolled4, expm1_div, kahan_sum, log_sum_exp, lu_solve, matrix_exp, newton_raphson_1d,
    ols_cluster_inference, ols_inference, qr_least_squares, ridge_solve, solve_tridiagonal,
    sum_sq_unrolled4, symmetric_eigen_jacobi, CovarianceAccumulator, CsrMatrix, Matrix,
    SandwichType, WelfordAccumulator,
};
use markovcea_core::microsim::{run_microsim, MicrosimConfig, PatientBaseline, TunnelAdjustment};
use markovcea_core::mortality::{
    apply_background_mortality_to_matrix, calibrate_gompertz_to_life_expectancy,
    competing_risks_to_probs, generator_to_probs, GompertzMakeham, MortalityCombination,
    MortalityModel, MortalityTable, UsaleepCalibrationConfig,
};
use markovcea_core::psa::{
    generate_correlated_parameters, run_psa, run_psa_in_place, CorrelationMatrix, CorrelationType,
    ParameterSpec, PsaConfig, PsaDraws,
};
use markovcea_core::rng::{
    beta_cdf, beta_inv_cdf, bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, erfc_approx, f_cdf,
    f_inv_cdf, gamma_cdf, gamma_inv_cdf, ln_beta, ln_gamma, normal_cdf, normal_inv_cdf, normal_pdf,
    regularized_beta_i, regularized_gamma_p, seed_for_index, student_t_cdf, student_t_inv_cdf,
    DirichletBlock, Distribution, SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar,
};
use markovcea_core::voi::{
    compute_evpi, compute_evpi_with_threads, compute_evppi, compute_evppi_with_threads,
    EvppiConfig, EvppiMethod, PopulationVoiConfig,
};
use markovcea_core::{DominanceStatus, MarkovceaError, PlaneQuadrant, StrategySummary};

fn dist_theoretical_variance(dist: &Distribution) -> f64 {
    match *dist {
        Distribution::Fixed { .. } => 0.0,
        Distribution::Beta { alpha, beta } => {
            let s = alpha + beta;
            (alpha * beta) / (s * s * (s + 1.0))
        }
        Distribution::Gamma { shape, scale } => shape * scale * scale,
        Distribution::LogNormal { mean_log, sd_log } => {
            let s2 = sd_log * sd_log;
            s2.exp_m1() * (2.0 * mean_log + s2).exp()
        }
        Distribution::Normal { sd, .. } => sd * sd,
        Distribution::Uniform { low, high } => (high - low).powi(2) / 12.0,
        Distribution::Triangular { low, mode, high } => {
            (low * low + mode * mode + high * high - low * mode - low * high - mode * high) / 18.0
        }
    }
}

struct GeomModelParams {
    p_stay: f64,
    n_cycles: usize,
    dt: f64,
    rate_cost: f64,
    rate_qaly: f64,
    cost_alive: f64,
    cost_dead: f64,
    util_alive: f64,
    correction: CycleCorrection,
    discount: DiscountMethod,
}

fn build_2state_geom_model(params: &GeomModelParams) -> MarkovModel {
    let p = Matrix::from_vec(2, 2, vec![params.p_stay, 1.0 - params.p_stay, 0.0, 1.0])
        .expect("valid 2x2 matrix");
    MarkovModel {
        state_names: vec![String::from("Alive"), String::from("Dead")],
        dead_state: Some(1),
        initial_state: vec![1.0, 0.0],
        n_cycles: params.n_cycles,
        cycle_length: params.dt,
        start_age: 50.0,
        discount_rate_cost: params.rate_cost,
        discount_rate_qaly: params.rate_qaly,
        cycle_correction: params.correction,
        discount_method: params.discount,
        background_mortality: MortalityModel::None,
        strategies: vec![StrategySpec {
            name: String::from("Baseline"),
            transitions: TransitionSource::StaticMatrix(p),
            payoffs: StatePayoffs {
                state_costs: vec![vec![params.cost_alive, params.cost_dead]],
                state_utilities: vec![vec![params.util_alive, 0.0]],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    }
}

fn build_3state_oncology_model(hr: f64, drug_cost: f64) -> MarkovModel {
    let base_h = Matrix::from_vec(
        3,
        3,
        vec![
            0.0, 0.14, 0.02, // Healthy -> Sick / Dead
            0.03, 0.0, 0.18, // Sick -> Healthy / Dead
            0.0, 0.0, 0.0, // Dead
        ],
    )
    .expect("3x3 hazard matrix");
    let mut trt_h = base_h.clone();
    trt_h.set(0, 1, 0.14 * hr).expect("set hr");
    trt_h.set(1, 2, 0.18 * hr).expect("set hr");

    let mut tolls = Matrix::zeros(3, 3);
    tolls.set(0, 1, 4_000.0).expect("toll");
    tolls.set(1, 2, 9_000.0).expect("toll");

    MarkovModel {
        state_names: vec![
            String::from("Healthy"),
            String::from("Sick"),
            String::from("Dead"),
        ],
        dead_state: Some(2),
        initial_state: vec![1.0, 0.0, 0.0],
        n_cycles: 30,
        cycle_length: 1.0,
        start_age: 60.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::DiscreteStart,
        background_mortality: MortalityModel::None,
        strategies: vec![
            StrategySpec {
                name: String::from("SoC"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![base_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![2_000.0, 14_000.0, 0.0]],
                    state_utilities: vec![vec![0.85, 0.55, 0.0]],
                    initial_costs: Some(vec![500.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Novel"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![trt_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![2_000.0 + drug_cost, 14_000.0 + 0.4 * drug_cost, 0.0]],
                    state_utilities: vec![vec![0.87, 0.58, 0.0]],
                    initial_costs: Some(vec![800.0, 0.0, 0.0]),
                    transition_costs: Some(tolls),
                    transition_utilities: None,
                },
            },
        ],
    }
}

// ============================================================================
// 1. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (CHECKED TO <= 1e-10)
// ============================================================================

#[test]
fn analytic_geometric_markov_cohort_undiscounted_and_discounted() {
    let p_stay = 0.85_f64;
    let n_cycles = 25usize;
    let r = 0.04_f64;
    let c0 = 1_200.0;
    let c1 = 300.0;
    let u0 = 0.88;

    let m0 = build_2state_geom_model(&GeomModelParams {
        p_stay,
        n_cycles,
        dt: 1.0,
        rate_cost: 0.0,
        rate_qaly: 0.0,
        cost_alive: c0,
        cost_dead: c1,
        util_alive: u0,
        correction: CycleCorrection::None,
        discount: DiscountMethod::DiscreteStart,
    });
    let res0 = run_cohort(&m0, 0).expect("cohort");
    let exact_ly = (1.0 - p_stay.powi(n_cycles as i32)) / (1.0 - p_stay);
    let exact_qaly = u0 * exact_ly;
    let exact_cost = c0 * exact_ly + c1 * ((n_cycles as f64) - exact_ly);

    assert!((res0.total_qaly - exact_qaly).abs() < 1e-12);
    assert!((res0.total_cost - exact_cost).abs() < 1e-10);
    assert!((res0.undiscounted_qaly - exact_qaly).abs() < 1e-12);

    let beta = 1.0 / (1.0 + r);
    let pb = p_stay * beta;
    let sum_pb = (1.0 - pb.powi(n_cycles as i32)) / (1.0 - pb);

    for &(disc_method, mult) in &[
        (DiscountMethod::DiscreteStart, 1.0),
        (DiscountMethod::DiscreteMid, beta.sqrt()),
        (DiscountMethod::DiscreteEnd, beta),
    ] {
        let m_disc = build_2state_geom_model(&GeomModelParams {
            p_stay,
            n_cycles,
            dt: 1.0,
            rate_cost: r,
            rate_qaly: r,
            cost_alive: c0,
            cost_dead: 0.0,
            util_alive: u0,
            correction: CycleCorrection::None,
            discount: disc_method,
        });
        let res = run_cohort(&m_disc, 0).expect("discounted cohort");
        assert!((res.total_qaly - u0 * mult * sum_pb).abs() < 1e-12);
        assert!((res.total_cost - c0 * mult * sum_pb).abs() < 1e-10);
    }
}

#[test]
fn analytic_quadrature_exactness_half_cycle_linear_and_simpson_cubic() {
    let p_id = Matrix::identity(2);
    for &(n_cycles, dt) in &[(10usize, 0.5_f64), (11usize, 0.5_f64)] {
        let horizon = (n_cycles as f64) * dt;
        let mut costs = Vec::with_capacity(n_cycles + 1);
        let mut utils = Vec::with_capacity(n_cycles + 1);
        for k in 0..=n_cycles {
            let t = (k as f64) * dt;
            let c_t = 100.0 + 25.0 * t - 3.0 * t * t + 0.4 * t * t * t;
            let u_t = 0.9 - 0.05 * t;
            costs.push(vec![c_t, 0.0]);
            utils.push(vec![u_t, 0.0]);
        }

        let exact_c_int =
            100.0 * horizon + 12.5 * horizon.powi(2) - horizon.powi(3) + 0.1 * horizon.powi(4);
        let exact_u_int = 0.9 * horizon - 0.025 * horizon.powi(2);

        let make_model = |corr| MarkovModel {
            state_names: vec![String::from("Alive"), String::from("Dead")],
            dead_state: Some(1),
            initial_state: vec![1.0, 0.0],
            n_cycles,
            cycle_length: dt,
            start_age: 40.0,
            discount_rate_cost: 0.0,
            discount_rate_qaly: 0.0,
            cycle_correction: corr,
            discount_method: DiscountMethod::Continuous,
            background_mortality: MortalityModel::None,
            strategies: vec![StrategySpec {
                name: String::from("Poly"),
                transitions: TransitionSource::StaticMatrix(p_id.clone()),
                payoffs: StatePayoffs {
                    state_costs: costs.clone(),
                    state_utilities: utils.clone(),
                    initial_costs: None,
                    transition_costs: None,
                    transition_utilities: None,
                },
            }],
        };

        let res_hcc = run_cohort(&make_model(CycleCorrection::HalfCycle), 0).expect("hcc");
        assert!((res_hcc.total_qaly - exact_u_int).abs() < 1e-12);

        let res_simp = run_cohort(&make_model(CycleCorrection::Simpson), 0).expect("simpson");
        assert!((res_simp.total_qaly - exact_u_int).abs() < 1e-12);
        assert!((res_simp.total_cost - exact_c_int).abs() < 1e-10);
    }
}

#[test]
fn analytic_three_state_bateman_generator_and_continuous_cohort_resolvent() {
    let l01 = 0.20_f64;
    let l02 = 0.05_f64;
    let l12 = 0.12_f64;
    let l0 = l01 + l02;
    let t = 2.5_f64;

    let q = Matrix::from_vec(3, 3, vec![-l0, l01, l02, 0.0, -l12, l12, 0.0, 0.0, 0.0])
        .expect("generator");
    let p_num = generator_to_probs(&q, t).expect("expm(Q*t)");

    let exact_p00 = (-l0 * t).exp();
    let exact_p11 = (-l12 * t).exp();
    let exact_p01 = l01 * ((-l12 * t).exp() - (-l0 * t).exp()) / (l0 - l12);
    let exact_p02 = 1.0 - exact_p00 - exact_p01;
    let exact_p12 = 1.0 - exact_p11;

    assert!((p_num.get(0, 0).expect("00") - exact_p00).abs() < 1e-13);
    assert!((p_num.get(0, 1).expect("01") - exact_p01).abs() < 1e-13);
    assert!((p_num.get(0, 2).expect("02") - exact_p02).abs() < 1e-13);
    assert!((p_num.get(1, 1).expect("11") - exact_p11).abs() < 1e-13);
    assert!((p_num.get(1, 2).expect("12") - exact_p12).abs() < 1e-13);
    assert!((p_num.get(2, 2).expect("22") - 1.0).abs() < 1e-15);

    let horizon = 20.0_f64;
    let r = 0.03_f64;
    let delta = r.ln_1p();
    let u0 = 0.90_f64;
    let u1 = 0.60_f64;
    let c0 = 3_000.0_f64;
    let c1 = 12_000.0_f64;

    let int_exp = |rate: f64| -> f64 { (1.0 - (-rate * horizon).exp()) / rate };
    let int_p00 = int_exp(l0 + delta);
    let int_p01 = (l01 / (l0 - l12)) * (int_exp(l12 + delta) - int_exp(l0 + delta));
    let exact_rk_qaly = u0 * int_p00 + u1 * int_p01;
    let exact_rk_cost = c0 * int_p00 + c1 * int_p01;

    let (_s_end, rk_cost, rk_qaly) = integrate_continuous_cohort_rk45(
        &[1.0, 0.0, 0.0],
        horizon,
        &[c0, c1, 0.0],
        &[u0, u1, 0.0],
        r,
        r,
        |_t, q_out| {
            q_out.as_mut_slice().copy_from_slice(q.as_slice());
            Ok(())
        },
    )
    .expect("rk45 continuous cohort");

    assert!((rk_qaly - exact_rk_qaly).abs() < 1e-10);
    assert!((rk_cost - exact_rk_cost).abs() < 1e-7);
}

#[test]
fn analytic_gompertz_makeham_survival_and_exact_exponential_special_case() {
    let gm = GompertzMakeham::new(0.002, 5.0e-5, 0.085).expect("valid GM");
    let s_10_40 = gm.survival_prob(10.0, 40.0).expect("survival");
    let manual = (-0.002_f64 * 30.0
        - (5.0e-5 / 0.085) * ((0.085_f64 * 40.0).exp() - (0.085_f64 * 10.0).exp()))
    .exp();
    assert!((s_10_40 - manual).abs() < 1e-15);

    let s_10_25 = gm.survival_prob(10.0, 25.0).expect("s10_25");
    let s_25_40 = gm.survival_prob(25.0, 40.0).expect("s25_40");
    assert!((s_10_25 * s_25_40 - s_10_40).abs() < 1e-15);

    let gm_exp = GompertzMakeham::new(0.04, 1.0e-18, 0.05).expect("exp GM");
    let e0_num = gm_exp.life_expectancy_at_birth(120.0).expect("e0");
    let e0_exact = (1.0 - (-0.04 * 120.0_f64).exp()) / 0.04;
    assert!((e0_num - e0_exact).abs() < 1e-11);
}

#[test]
fn analytic_special_functions_and_closed_form_distributions() {
    let scale = 4.5_f64;
    for &x in &[0.1, 1.0, 4.5, 12.0] {
        let p = gamma_cdf(1.0, scale, x).expect("gamma(1)");
        let reg = regularized_gamma_p(1.0, x / scale).expect("reg_gamma");
        let exact = 1.0 - (-x / scale).exp();
        assert!((p - exact).abs() < 1e-14);
        assert!((reg - exact).abs() < 1e-14);
    }
    for &u in &[0.01, 0.25, 0.5, 0.9, 0.999] {
        let q = gamma_inv_cdf(1.0, scale, u).expect("gamma_inv(1)");
        let exact = -scale * (1.0 - u).ln();
        assert!((q - exact).abs() < 1e-13);
    }

    for &x in &[0.2, 2.0, 5.991_464_547_107_979] {
        assert!((chi2_cdf(x, 2.0).expect("chi2") - (1.0 - (-0.5 * x).exp())).abs() < 1e-14);
    }
    assert!((chi2_inv_cdf(0.95, 2.0).expect("chi2_inv") - (-2.0 * 0.05_f64.ln())).abs() < 1e-12);

    let b = 3.5_f64;
    for &u in &[0.02, 0.3, 0.5, 0.8, 0.98] {
        let q = beta_inv_cdf(1.0, b, u).expect("beta_inv(1, b)");
        let exact_q = 1.0 - (1.0 - u).powf(1.0 / b);
        assert!((q - exact_q).abs() < 1e-13);
        let p = beta_cdf(1.0, b, exact_q).expect("beta_cdf(1, b)");
        assert!((p - u).abs() < 1e-14);
    }

    assert!(
        (regularized_beta_i(2.3, 5.7, 0.31).expect("ib1")
            + regularized_beta_i(5.7, 2.3, 0.69).expect("ib2")
            - 1.0)
            .abs()
            < 1e-15
    );
    assert!(
        (ln_gamma(4.7).expect("g1") - (ln_gamma(3.7).expect("g0") + 3.7_f64.ln())).abs() < 1e-14
    );
    assert!(
        (ln_beta(2.4, 6.1).expect("lb")
            - (ln_gamma(2.4).expect("ga") + ln_gamma(6.1).expect("gb")
                - ln_gamma(8.5).expect("gab")))
        .abs()
            < 1e-14
    );

    assert!(
        (bivariate_normal_cdf(0.5, 1.2, 1.0).expect("rho=1") - normal_cdf(0.5).expect("nc")).abs()
            < 1e-14
    );
    assert!(
        bivariate_normal_cdf(-0.5, -0.5, -1.0)
            .expect("rho=-1")
            .abs()
            < 1e-14
    );
    assert!(
        (bivariate_normal_cdf(0.8, 0.4, -1.0).expect("rho=-1")
            - (normal_cdf(0.8).expect("nc1") + normal_cdf(0.4).expect("nc2") - 1.0))
            .abs()
            < 1e-14
    );

    let d_beta = Distribution::beta_from_mean_se(0.75, 0.05).expect("beta");
    assert!((d_beta.mean().expect("mean") - 0.75).abs() < 1e-14);
    assert!((dist_theoretical_variance(&d_beta) - 0.0025).abs() < 1e-14);

    let d_gamma = Distribution::gamma_from_mean_se(8_000.0, 1_200.0).expect("gamma");
    assert!((d_gamma.mean().expect("mean") - 8_000.0).abs() < 1e-11);
    assert!((dist_theoretical_variance(&d_gamma) - 1_440_000.0).abs() < 1e-6);

    let d_ln = Distribution::lognormal_from_mean_se(0.70, 0.09).expect("ln");
    assert!((d_ln.mean().expect("mean") - 0.70).abs() < 1e-14);
    assert!((dist_theoretical_variance(&d_ln) - 0.0081).abs() < 1e-14);
}

#[test]
fn analytic_evpi_and_nmb_summary_exact_two_point() {
    let draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("state")],
        Matrix::from_vec(2, 2, vec![0.0, 20_000.0, 0.0, 5_000.0]).expect("C"),
        Matrix::from_vec(2, 2, vec![0.0, 0.1, 0.0, 0.35]).expect("E"),
        Matrix::from_vec(2, 1, vec![0.0, 1.0]).expect("Theta"),
    )
    .expect("draws");
    let evpi = compute_evpi(&draws, &[100_000.0], None).expect("evpi");
    assert!((evpi.points[0].evpi - 5_000.0).abs() < 1e-10);
    assert_eq!(evpi.points[0].optimal_strategy, 1);

    let ceac = compute_ceac_ceaf(&draws, &[100_000.0]).expect("ceac");
    assert!((ceac.points[0].ceac_probs[0] - 0.5).abs() < 1e-14);
    assert!((ceac.points[0].ceac_probs[1] - 0.5).abs() < 1e-14);
    assert!((ceac.points[0].ceaf_prob - 0.5).abs() < 1e-14);

    let nmb = compute_nmb(&draws, 100_000.0, 0).expect("nmb");
    assert!((nmb[1].mean_nmb - 10_000.0).abs() < 1e-10);
    assert!((nmb[1].mean_inmb - 10_000.0).abs() < 1e-10);
    assert!((nmb[1].prob_inmb_positive - 0.5).abs() < 1e-14);
    // NHB = E[E - C/lambda] = 0.5*(0.1 - 0.2) + 0.5*(0.35 - 0.05) = 0.10
    assert!((nmb[1].mean_nhb.expect("nhb") - 0.10).abs() < 1e-14);
}

#[test]
fn analytic_nmb_frontier_duality_theorem() {
    let summaries = vec![
        StrategySummary {
            strategy_index: 0,
            strategy_name: String::from("SoC"),
            expected_cost: 10_000.0,
            expected_qaly: 5.0,
        },
        StrategySummary {
            strategy_index: 1,
            strategy_name: String::from("Dominated"),
            expected_cost: 30_000.0,
            expected_qaly: 5.1,
        },
        StrategySummary {
            strategy_index: 2,
            strategy_name: String::from("DrugA"),
            expected_cost: 22_000.0,
            expected_qaly: 5.4,
        },
        StrategySummary {
            strategy_index: 3,
            strategy_name: String::from("DrugB"),
            expected_cost: 70_000.0,
            expected_qaly: 6.0,
        },
    ];
    let frontier = compute_frontier(&summaries).expect("frontier");
    assert_eq!(frontier.frontier_indices, vec![0, 2, 3]);
    let icer_2 = frontier
        .rows
        .iter()
        .find(|r| r.strategy_index == 2)
        .expect("row 2")
        .icer
        .expect("icer 2");
    let icer_3 = frontier
        .rows
        .iter()
        .find(|r| r.strategy_index == 3)
        .expect("row 3")
        .icer
        .expect("icer 3");
    assert!((icer_2 - 30_000.0).abs() < 1e-10);
    assert!((icer_3 - 80_000.0).abs() < 1e-10);

    let c_mat = Matrix::from_vec(
        2,
        4,
        vec![
            10_000.0, 30_000.0, 22_000.0, 70_000.0, 10_000.0, 30_000.0, 22_000.0, 70_000.0,
        ],
    )
    .expect("c_mat");
    let e_mat =
        Matrix::from_vec(2, 4, vec![5.0, 5.1, 5.4, 6.0, 5.0, 5.1, 5.4, 6.0]).expect("e_mat");
    let p_mat = Matrix::from_vec(2, 1, vec![0.0, 1.0]).expect("p_mat");
    let d_det = PsaDraws::from_matched_draws(
        vec![
            String::from("SoC"),
            String::from("Dom"),
            String::from("DrugA"),
            String::from("DrugB"),
        ],
        vec![String::from("z")],
        c_mat,
        e_mat,
        p_mat,
    )
    .expect("d_det");
    let ceac_dual = compute_ceac_ceaf(&d_det, &[15_000.0, 50_000.0, 120_000.0]).expect("ceac");
    assert_eq!(ceac_dual.points[0].optimal_strategy, 0);
    assert_eq!(ceac_dual.points[1].optimal_strategy, 2);
    assert_eq!(ceac_dual.points[2].optimal_strategy, 3);
}

#[test]
fn analytic_orthogonal_ols_ridge_and_rk45_harmonic_oscillator() {
    let x = Matrix::from_vec(
        8,
        2,
        vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
        ],
    )
    .expect("x");
    let y = vec![6.0, 4.0, 6.0, 4.0, 2.0, 0.0, 2.0, 0.0];
    let ols = ols_inference(&x, &y, SandwichType::Classical).expect("ols");
    assert!((ols.coefficients[0] - 3.0).abs() < 1e-13);
    assert!((ols.coefficients[1] - 2.0).abs() < 1e-13);
    let expected_se = ((4.0 / 3.0) / 8.0_f64).sqrt();
    assert!((ols.standard_errors[0] - expected_se).abs() < 1e-13);
    assert!((ols.standard_errors[1] - expected_se).abs() < 1e-13);

    let lam = 2.0_f64;
    let pen = Matrix::from_vec(2, 2, vec![lam, 0.0, 0.0, lam]).expect("pen");
    let rsol = ridge_solve(&x, &pen, &y).expect("ridge");
    let shrink = 8.0 / (8.0 + lam);
    assert!((rsol.coefficients[0] - 3.0 * shrink).abs() < 1e-13);
    assert!((rsol.coefficients[1] - 2.0 * shrink).abs() < 1e-13);
    assert!((rsol.edf - 2.0 * shrink).abs() < 1e-13);

    let rk = dormand_prince_rk45(0.0, 2.0 * PI, &[1.0, 0.0], 1e-13, 1e-13, |_t, y_s, dy| {
        dy[0] = y_s[1];
        dy[1] = -y_s[0];
        Ok(())
    })
    .expect("rk45");
    assert!((rk.y_end[0] - 1.0).abs() < 1e-11);
    assert!(rk.y_end[1].abs() < 1e-11);
}

#[test]
fn analytic_lse_expm1_div_and_unrolled_simd_kernels() {
    assert!((expm1_div(0.0) - 1.0).abs() < 1e-15);
    assert!((expm1_div(1.0e-12) - (1.0 - 0.5e-12)).abs() < 1e-15);
    assert!((expm1_div(-1.0e-12) - (1.0 + 0.5e-12)).abs() < 1e-15);
    let x = 0.75_f64;
    assert!((expm1_div(x) - (1.0 - (-x).exp()) / x).abs() < 1e-15);

    let lse = log_sum_exp(&[-1_000.0, -1_000.0, -1_000.0]).expect("lse");
    assert!((lse - (-1_000.0 + 3.0_f64.ln())).abs() < 1e-13);

    let a: Vec<f64> = (1..=13).map(|k| (k as f64) * 0.31 - 1.5).collect();
    let b: Vec<f64> = (1..=13).map(|k| (k as f64) * -0.19 + 2.2).collect();
    let dk = dot_kahan(&a, &b);
    let du = dot_unrolled4(&a, &b);
    assert!((dk - du).abs() < 1e-13);
    let ss_ref: f64 = a.iter().map(|v| v * v).sum();
    assert!((sum_sq_unrolled4(&a) - ss_ref).abs() < 1e-13);

    let mut dst = a.clone();
    axpy_unrolled4(&mut dst, 2.5, &b);
    for i in 0..a.len() {
        assert!((dst[i] - (a[i] + 2.5 * b[i])).abs() < 1e-14);
    }

    for &xv in &[0.0, 0.25, 1.5, 4.2, 8.0] {
        assert!((erfc_approx(xv) + erfc_approx(-xv) - 2.0).abs() < 1e-14);
    }
}

#[test]
fn analytic_treatment_effect_and_population_voi_discounting() {
    // HazardRatio: p_trt = 1 - (1 - p0)^HR
    let p0 = 0.20_f64;
    let hr = 0.65_f64;
    let p_hr = TreatmentEffect::HazardRatio(hr)
        .apply_to_prob(p0)
        .expect("hr");
    assert!((p_hr - (1.0 - (1.0 - p0).powf(hr))).abs() < 1e-15);

    // OddsRatio round-trip: OR * OR^{-1} restores p0
    let p_or = TreatmentEffect::OddsRatio(2.4)
        .apply_to_prob(p0)
        .expect("or");
    let p_back = TreatmentEffect::OddsRatio(1.0 / 2.4)
        .apply_to_prob(p_or)
        .expect("inv or");
    assert!((p_back - p0).abs() < 1e-15);

    // Population VoI geometric sum: 1000 * sum_{h=0}^3 (1 + r)^{-h}
    let pop = PopulationVoiConfig {
        annual_incidence: vec![1_000.0],
        horizon_years: 4,
        discount_rate: 0.05,
    };
    let eff_pop = pop.effective_population().expect("pop");
    let expected = 1_000.0 * (1.0 - 1.05_f64.powi(-4)) / (1.0 - 1.0 / 1.05);
    assert!((eff_pop - expected).abs() < 1e-10);
}

// ============================================================================
// 2. FINITE-DIFFERENCE VERIFICATION OF GRADIENTS / JACOBIANS / HESSIANS
// ============================================================================

#[test]
fn finite_diff_cdf_derivatives_match_analytical_pdfs() {
    let h = 1.0e-4_f64;
    let fd5 = |f: &dyn Fn(f64) -> f64, x: f64| -> f64 {
        (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
    };

    for &x in &[-2.5, -0.7, 0.0, 0.85, 2.2] {
        let fd = fd5(&|v| normal_cdf(v).expect("nc"), x);
        let exact = normal_pdf(x);
        assert!((fd - exact).abs() < 1e-10);
    }

    for &(k, s, x) in &[(0.7, 2.0, 0.8), (3.2, 1.5, 4.1), (8.0, 0.5, 3.5)] {
        let fd = fd5(&|v| gamma_cdf(k, s, v).expect("gc"), x);
        let ln_pdf = (k - 1.0) * x.ln() - x / s - ln_gamma(k).expect("lg") - k * s.ln();
        assert!((fd - ln_pdf.exp()).abs() < 1e-10);
    }

    for &(a, b, x) in &[(0.8, 2.5, 0.25), (3.0, 5.0, 0.4), (12.0, 4.0, 0.72)] {
        let fd = fd5(&|v| beta_cdf(a, b, v).expect("bc"), x);
        let ln_pdf = (a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - ln_beta(a, b).expect("lb");
        assert!((fd - ln_pdf.exp()).abs() < 1e-10);
    }

    let df = 7.0_f64;
    for &t in &[-1.8, 0.0, 1.3] {
        let fd = fd5(&|v| student_t_cdf(v, df).expect("tc"), t);
        let ln_pdf = ln_gamma(0.5 * (df + 1.0)).expect("lg1")
            - ln_gamma(0.5 * df).expect("lg2")
            - 0.5 * (df * PI).ln()
            - 0.5 * (df + 1.0) * (1.0 + t * t / df).ln();
        assert!((fd - ln_pdf.exp()).abs() < 1e-10);
    }

    let (d1, d2, fx) = (5.0_f64, 12.0_f64, 1.6_f64);
    let fd_f = fd5(&|v| f_cdf(v, d1, d2).expect("fc"), fx);
    let exact_f = (0.5 * d1 * d1.ln() + 0.5 * d2 * d2.ln() + (0.5 * d1 - 1.0) * fx.ln()
        - ln_beta(0.5 * d1, 0.5 * d2).expect("lb")
        - 0.5 * (d1 + d2) * (d1 * fx + d2).ln())
    .exp();
    assert!((fd_f - exact_f).abs() < 1e-10);
}

#[test]
fn finite_diff_gompertz_survival_hazard_and_calibration_jacobian() {
    let gm = GompertzMakeham::new(0.0005, 5.15e-5, 0.085).expect("gm");
    let h = 1.0e-5_f64;

    for &age in &[20.0, 50.0, 75.0, 90.0] {
        let s_plus = gm.survival_prob(0.0, age + h).expect("s+");
        let s_minus = gm.survival_prob(0.0, age - h).expect("s-");
        let s_mid = gm.survival_prob(0.0, age).expect("sm");
        let mu_fd = -((s_plus - s_minus) / (2.0 * h)) / s_mid;
        let mu_exact = gm.hazard_at_age(age).expect("mu");
        assert!((mu_fd - mu_exact).abs() < 1e-10);
    }

    let target_e0 = 78.7_f64;
    let eps_e0 = 1.0e-4_f64;
    let cfg_m = UsaleepCalibrationConfig {
        target_life_expectancy: target_e0 - eps_e0,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1e-13,
    };
    let cfg_p = UsaleepCalibrationConfig {
        target_life_expectancy: target_e0 + eps_e0,
        ..cfg_m
    };
    let gm_m = calibrate_gompertz_to_life_expectancy(&cfg_m).expect("gm_m");
    let gm_p = calibrate_gompertz_to_life_expectancy(&cfg_p).expect("gm_p");
    let gm_0 = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: target_e0,
        ..cfg_m
    })
    .expect("gm_0");

    let d_beta_d_e0_fd = (gm_p.beta - gm_m.beta) / (2.0 * eps_e0);
    let steps = 4_800usize;
    let dx = 120.0 / (steps as f64);
    let mut d_e0_d_beta = 0.0_f64;
    for k in 0..=steps {
        let x = (k as f64) * dx;
        let w = if k == 0 || k == steps {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let sx = gm_0.survival_prob(0.0, x).expect("sx");
        let integrand = -((0.085_f64 * x).exp_m1() / 0.085) * sx;
        d_e0_d_beta += w * integrand;
    }
    d_e0_d_beta *= dx / 3.0;
    let d_beta_d_e0_exact = 1.0 / d_e0_d_beta;
    let rel_err = (d_beta_d_e0_fd - d_beta_d_e0_exact).abs() / d_beta_d_e0_exact.abs();
    assert!(rel_err < 1e-6);
}

#[test]
fn finite_diff_matrix_exp_frechet_and_mle_gradient_hessian_bfgs() {
    let q = Matrix::from_vec(
        3,
        3,
        vec![-0.25, 0.18, 0.07, 0.04, -0.34, 0.30, 0.00, 0.00, 0.00],
    )
    .expect("Q");
    let t = 1.4_f64;
    let h = 1.0e-6_f64;
    let p_plus = matrix_exp(&q.scale(t + h).expect("s+")).expect("e+");
    let p_minus = matrix_exp(&q.scale(t - h).expect("s-")).expect("e-");
    let p_mid = matrix_exp(&q.scale(t).expect("sm")).expect("em");
    let qp = q.matmul(&p_mid).expect("qp");
    let pq = p_mid.matmul(&q).expect("pq");

    for i in 0..3 {
        for j in 0..3 {
            let fd_ij =
                (p_plus.get(i, j).expect("p+") - p_minus.get(i, j).expect("p-")) / (2.0 * h);
            assert!((fd_ij - qp.get(i, j).expect("qp")).abs() < 1e-9);
            assert!((qp.get(i, j).expect("qp") - pq.get(i, j).expect("pq")).abs() < 1e-13);
        }
    }

    let xs = [-2.0_f64, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 2.5];
    let ys = [0.0_f64, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    let l2_reg = 0.05_f64;

    let nll_only = |beta: &[f64]| -> f64 {
        let mut nll = 0.5 * l2_reg * (beta[0] * beta[0] + beta[1] * beta[1]);
        for (&xi, &yi) in xs.iter().zip(ys.iter()) {
            let eta = beta[0] + beta[1] * xi;
            let softplus = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            nll += softplus - yi * eta;
        }
        nll
    };
    let nll_grad = |beta: &[f64]| -> (f64, Vec<f64>) {
        let mut g0 = l2_reg * beta[0];
        let mut g1 = l2_reg * beta[1];
        for (&xi, &yi) in xs.iter().zip(ys.iter()) {
            let eta = beta[0] + beta[1] * xi;
            let p = 1.0 / (1.0 + (-eta).exp());
            let r = p - yi;
            g0 += r;
            g1 += r * xi;
        }
        (nll_only(beta), vec![g0, g1])
    };
    let nll_hess = |beta: &[f64]| -> Matrix {
        let mut h00 = l2_reg;
        let mut h01 = 0.0;
        let mut h11 = l2_reg;
        for &xi in &xs {
            let eta = beta[0] + beta[1] * xi;
            let p = 1.0 / (1.0 + (-eta).exp());
            let w = p * (1.0 - p);
            h00 += w;
            h01 += w * xi;
            h11 += w * xi * xi;
        }
        Matrix::from_vec(2, 2, vec![h00, h01, h01, h11]).expect("hess")
    };

    let pt = [0.3_f64, 1.1_f64];
    let (_, g_ana) = nll_grad(&pt);
    let h_ana = nll_hess(&pt);
    let eps = 1.0e-6_f64;
    for j in 0..2 {
        let mut p_p = pt;
        let mut p_m = pt;
        p_p[j] += eps;
        p_m[j] -= eps;
        let fd_g = (nll_only(&p_p) - nll_only(&p_m)) / (2.0 * eps);
        assert!((fd_g - g_ana[j]).abs() < 1e-9);

        let (_, gp) = nll_grad(&p_p);
        let (_, gm) = nll_grad(&p_m);
        for i in 0..2 {
            let fd_hij = (gp[i] - gm[i]) / (2.0 * eps);
            assert!((fd_hij - h_ana.get(i, j).expect("h")).abs() < 1e-8);
        }
    }

    let bfgs = bfgs_minimize(&[0.0, 0.0], 1e-12, 200, |b| Ok(nll_grad(b))).expect("bfgs mle");
    assert!(bfgs.grad_norm < 1e-11);
    let h_at_opt = nll_hess(&bfgs.minimizer);
    assert!(cholesky_lower(&h_at_opt).is_ok());
}

#[test]
fn finite_diff_evpi_envelope_theorem_derivative_wrt_wtp() {
    let n = 400usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(54321);
    let mut costs = Vec::with_capacity(n * 2);
    let mut qalys = Vec::with_capacity(n * 2);
    let mut params = Vec::with_capacity(n);
    for _ in 0..n {
        let z = rng.next_standard_normal();
        params.push(z);
        costs.push(10_000.0 + 1_000.0 * z);
        qalys.push(5.0 + 0.1 * z);
        costs.push(28_000.0 - 2_000.0 * z);
        qalys.push(5.25 + 0.25 * z);
    }
    let draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("z")],
        Matrix::from_vec(n, 2, costs).expect("c"),
        Matrix::from_vec(n, 2, qalys).expect("e"),
        Matrix::from_vec(n, 1, params).expect("p"),
    )
    .expect("draws");

    let wtp = 72_500.0_f64;
    let h = 1.0e-3_f64;
    let evpi_p = compute_evpi(&draws, &[wtp + h], None)
        .expect("evpi+")
        .points[0]
        .evpi;
    let evpi_m = compute_evpi(&draws, &[wtp - h], None)
        .expect("evpi-")
        .points[0]
        .evpi;
    let fd_deriv = (evpi_p - evpi_m) / (2.0 * h);

    let res_mid = &compute_evpi(&draws, &[wtp], None).expect("evpi0").points[0];
    let d_star = res_mid.optimal_strategy;
    let mut sum_e_draw_opt = 0.0;
    let mut sum_e_dstar = 0.0;
    for i in 0..n {
        let nmb0 = wtp * draws.qalys.get(i, 0).expect("e0") - draws.costs.get(i, 0).expect("c0");
        let nmb1 = wtp * draws.qalys.get(i, 1).expect("e1") - draws.costs.get(i, 1).expect("c1");
        let best = usize::from(nmb1 > nmb0);
        sum_e_draw_opt += draws.qalys.get(i, best).expect("eb");
        sum_e_dstar += draws.qalys.get(i, d_star).expect("ed");
    }
    let exact_deriv = (sum_e_draw_opt - sum_e_dstar) / (n as f64);
    assert!((fd_deriv - exact_deriv).abs() < 1e-8);
}

#[test]
fn finite_diff_cohort_rk45_time_derivative_matches_instantaneous_flow() {
    let q = Matrix::from_vec(
        3,
        3,
        vec![-0.18, 0.12, 0.06, 0.02, -0.22, 0.20, 0.0, 0.0, 0.0],
    )
    .expect("q");
    let state_costs = [4_000.0, 12_000.0, 0.0];
    let state_utils = [0.85, 0.60, 0.0];
    let r = 0.04_f64;
    let delta = r.ln_1p();
    let t = 5.0_f64;
    let h = 1.0e-5_f64;

    let eval_at = |horizon: f64| {
        integrate_continuous_cohort_rk45(
            &[1.0, 0.0, 0.0],
            horizon,
            &state_costs,
            &state_utils,
            r,
            r,
            |_tau, q_out| {
                q_out.as_mut_slice().copy_from_slice(q.as_slice());
                Ok(())
            },
        )
        .expect("rk45")
    };

    let (s_mid, _, _) = eval_at(t);
    let (_, c_plus, e_plus) = eval_at(t + h);
    let (_, c_minus, e_minus) = eval_at(t - h);

    let dc_dt_fd = (c_plus - c_minus) / (2.0 * h);
    let de_dt_fd = (e_plus - e_minus) / (2.0 * h);

    let disc = (-delta * t).exp();
    let dc_dt_exact = disc * dot_kahan(&s_mid, &state_costs);
    let de_dt_exact = disc * dot_kahan(&s_mid, &state_utils);

    assert!((dc_dt_fd - dc_dt_exact).abs() < 1e-4);
    assert!((de_dt_fd - de_dt_exact).abs() < 1e-7);
}

// ============================================================================
// 3. MONTE CARLO UNBIASEDNESS & 95% CI COVERAGE ON SYNTHETIC DGPs
// ============================================================================

#[test]
fn mc_microsim_unbiasedness_and_95pct_ci_coverage() {
    let model = build_3state_oncology_model(0.75, 6_000.0);
    let cohort = run_all_strategies(&model).expect("cohort ground truth");
    let true_c1 = cohort[1].total_cost;
    let true_e1 = cohort[1].total_qaly;
    let true_dc = cohort[1].total_cost - cohort[0].total_cost;
    let true_de = cohort[1].total_qaly - cohort[0].total_qaly;

    let n_trials = 80usize;
    let m_patients = 800usize;
    let z95 = 1.959_963_984_540_054_f64;

    let mut mean_c1_acc = WelfordAccumulator::new();
    let mut mean_e1_acc = WelfordAccumulator::new();
    let mut cover_c1 = 0usize;
    let mut cover_e1 = 0usize;
    let mut cover_dc = 0usize;
    let mut cover_de = 0usize;

    for trial in 0..n_trials {
        let mut cfg = MicrosimConfig::new(m_patients, 10_000 + trial as u64).expect("cfg");
        cfg.n_threads = 2;
        let sim = run_microsim(&model, &cfg).expect("sim");
        let s1 = &sim.strategies[1];
        let inc = &sim.incremental_vs_reference[0];

        assert!((s1.mcse_cost - s1.sd_cost / (m_patients as f64).sqrt()).abs() < 1e-12);
        assert!((s1.mcse_qaly - s1.sd_qaly / (m_patients as f64).sqrt()).abs() < 1e-14);

        mean_c1_acc.push(s1.mean_cost).expect("push c");
        mean_e1_acc.push(s1.mean_qaly).expect("push e");

        if (s1.mean_cost - true_c1).abs() <= z95 * s1.mcse_cost {
            cover_c1 += 1;
        }
        if (s1.mean_qaly - true_e1).abs() <= z95 * s1.mcse_qaly {
            cover_e1 += 1;
        }
        if (inc.mean_delta_cost - true_dc).abs() <= z95 * inc.mcse_delta_cost {
            cover_dc += 1;
        }
        if (inc.mean_delta_qaly - true_de).abs() <= z95 * inc.mcse_delta_qaly {
            cover_de += 1;
        }
    }

    let grand_c1 = mean_c1_acc.mean().expect("mean c");
    let se_grand_c1 = mean_c1_acc.std_dev().expect("sd c") / (n_trials as f64).sqrt();
    assert!((grand_c1 - true_c1).abs() < 3.5 * se_grand_c1);

    let grand_e1 = mean_e1_acc.mean().expect("mean e");
    let se_grand_e1 = mean_e1_acc.std_dev().expect("sd e") / (n_trials as f64).sqrt();
    assert!((grand_e1 - true_e1).abs() < 3.5 * se_grand_e1);

    for cov in [cover_c1, cover_e1, cover_dc, cover_de] {
        let rate = (cov as f64) / (n_trials as f64);
        assert!((0.84..=1.0).contains(&rate), "coverage={rate:.3}");
    }
}

#[test]
fn mc_microsim_tunnel_states_and_retained_patient_outcomes() {
    let model = build_3state_oncology_model(0.80, 4_000.0);
    let mut cfg = MicrosimConfig::new(1_500, 4242).expect("cfg");
    cfg.n_threads = 2;
    cfg.retain_patient_outcomes = true;
    cfg.tunnel_adjustments.push(TunnelAdjustment {
        state_index: 0,
        hazard_multiplier_per_cycle: 1.12,
        max_tunnel_cycles: 5,
    });
    cfg.patient_baselines = Some(
        (0..1_500)
            .map(|i| PatientBaseline {
                initial_age: 60.0 + (i % 5) as f64,
                risk_multiplier: 1.1,
                initial_state: Some(0),
            })
            .collect(),
    );

    let sim = run_microsim(&model, &cfg).expect("tunnel microsim");
    let s0 = &sim.strategies[0];
    let pc = s0.patient_costs.as_ref().expect("retained costs");
    let pq = s0.patient_qalys.as_ref().expect("retained qalys");
    assert_eq!(pc.len(), 1_500);
    assert_eq!(pq.len(), 1_500);
    assert!((kahan_sum(pc) / 1_500.0 - s0.mean_cost).abs() < 1e-9);
    assert!((kahan_sum(pq) / 1_500.0 - s0.mean_qaly).abs() < 1e-12);
}

#[test]
fn mc_ols_hc3_and_cluster_robust_ci_coverage_on_heteroskedastic_dgp() {
    let n_reps = 120usize;
    let n_clusters = 20usize;
    let cluster_size = 5usize;
    let n = n_clusters * cluster_size;
    let beta_true = [1.5_f64, 2.25_f64];
    let t_crit_ols = student_t_inv_cdf(0.975, (n - 2) as f64).expect("t ols");
    let t_crit_clu = student_t_inv_cdf(0.975, (n_clusters - 1) as f64).expect("t clu");

    let mut b1_acc = WelfordAccumulator::new();
    let mut hc3_cov = 0usize;
    let mut clu_cov = 0usize;

    for rep in 0..n_reps {
        let mut rng = Xoshiro256StarStar::seed_from_u64(80_000 + rep as u64);
        let mut x_data = Vec::with_capacity(n * 2);
        let mut y_data = Vec::with_capacity(n);
        let mut clusters = Vec::with_capacity(n);

        for c in 0..n_clusters {
            let u_c = rng.next_standard_normal() * 0.6;
            for k in 0..cluster_size {
                let xi = -1.5 + 0.3 * (k as f64) + 0.1 * ((c % 5) as f64);
                let eps = (0.4 + 0.5 * xi.abs()) * rng.next_standard_normal();
                x_data.push(1.0);
                x_data.push(xi);
                y_data.push(beta_true[0] + beta_true[1] * xi + u_c + eps);
                clusters.push(c);
            }
        }
        let x_mat = Matrix::from_vec(n, 2, x_data).expect("x_mat");
        let inf_hc3 = ols_inference(&x_mat, &y_data, SandwichType::Hc3).expect("hc3");
        let inf_clu = ols_cluster_inference(&x_mat, &y_data, &clusters).expect("clu");
        b1_acc.push(inf_clu.coefficients[1]).expect("push");

        if (inf_hc3.coefficients[1] - beta_true[1]).abs() <= t_crit_ols * inf_hc3.standard_errors[1]
        {
            hc3_cov += 1;
        }
        if (inf_clu.coefficients[1] - beta_true[1]).abs() <= t_crit_clu * inf_clu.standard_errors[1]
        {
            clu_cov += 1;
        }
    }

    let b1_mean = b1_acc.mean().expect("mean");
    let b1_se = b1_acc.std_dev().expect("sd") / (n_reps as f64).sqrt();
    assert!((b1_mean - beta_true[1]).abs() < 3.5 * b1_se);
    let clu_rate = (clu_cov as f64) / (n_reps as f64);
    assert!((0.85..=1.0).contains(&clu_rate));
    assert!(hc3_cov > n_reps / 2);
}

#[test]
fn mc_correlated_psa_marginals_unbiasedness_across_all_distributions() {
    let mut corr = Matrix::identity(6);
    corr.set(0, 1, 0.55).expect("c01");
    corr.set(1, 0, 0.55).expect("c10");
    corr.set(2, 3, -0.45).expect("c23");
    corr.set(3, 2, -0.45).expect("c32");

    let specs = vec![
        ParameterSpec {
            name: String::from("beta_p"),
            distribution: Distribution::beta_from_mean_se(0.70, 0.06).expect("beta"),
        },
        ParameterSpec {
            name: String::from("gamma_c"),
            distribution: Distribution::gamma_from_mean_se(5_000.0, 1_000.0).expect("gamma"),
        },
        ParameterSpec {
            name: String::from("ln_hr"),
            distribution: Distribution::lognormal_from_mean_se(0.75, 0.09).expect("ln"),
        },
        ParameterSpec {
            name: String::from("norm_x"),
            distribution: Distribution::Normal {
                mean: 12.0,
                sd: 2.5,
            },
        },
        ParameterSpec {
            name: String::from("unif_u"),
            distribution: Distribution::Uniform {
                low: 2.0,
                high: 10.0,
            },
        },
        ParameterSpec {
            name: String::from("tri_t"),
            distribution: Distribution::Triangular {
                low: 1.0,
                mode: 3.0,
                high: 8.0,
            },
        },
    ];

    let cfg = PsaConfig {
        n_draws: 20_000,
        seed: 20261229,
        n_threads: 4,
        parameters: specs.clone(),
        dirichlet_blocks: Vec::new(),
        correlation: Some(CorrelationMatrix {
            matrix: corr,
            correlation_type: CorrelationType::Pearson,
        }),
    };
    let draws = generate_correlated_parameters(&cfg).expect("draws");
    let n = draws.nrows();

    for (j, spec) in specs.iter().enumerate() {
        let mut acc = WelfordAccumulator::new();
        for i in 0..n {
            acc.push(draws.get(i, j).expect("get")).expect("push");
        }
        let emp_mean = acc.mean().expect("mean");
        let emp_var = acc.variance().expect("var");
        let true_mean = spec.distribution.mean().expect("tmean");
        let true_var = dist_theoretical_variance(&spec.distribution);
        let mcse = (true_var / (n as f64)).sqrt();
        assert!((emp_mean - true_mean).abs() < 4.0 * mcse);
        assert!((emp_var - true_var).abs() / true_var < 0.05);
    }

    let mut cov = CovarianceAccumulator::new();
    for i in 0..n {
        cov.push(draws.get(i, 2).expect("g2"), draws.get(i, 3).expect("g3"))
            .expect("push");
    }
    let r23 = cov.correlation().expect("corr");
    assert!((r23 - (-0.45)).abs() < 0.03);
}

#[test]
fn mc_dirichlet_simplex_moments_and_covariance_recovery() {
    let alphas = vec![12.0_f64, 5.0, 3.0];
    let alpha0: f64 = alphas.iter().sum();
    let cfg = PsaConfig {
        n_draws: 15_000,
        seed: 9090,
        n_threads: 2,
        parameters: vec![
            ParameterSpec {
                name: String::from("d0"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("d1"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("d2"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
        ],
        dirichlet_blocks: vec![DirichletBlock {
            alphas: alphas.clone(),
            param_indices: vec![0, 1, 2],
        }],
        correlation: None,
    };
    let draws = generate_correlated_parameters(&cfg).expect("dirichlet");
    let mut accs = [
        WelfordAccumulator::new(),
        WelfordAccumulator::new(),
        WelfordAccumulator::new(),
    ];
    let mut cov01 = CovarianceAccumulator::new();
    for i in 0..draws.nrows() {
        let r = draws.row(i).expect("row");
        assert!((r[0] + r[1] + r[2] - 1.0).abs() < 1e-14);
        for k in 0..3 {
            accs[k].push(r[k]).expect("push");
        }
        cov01.push(r[0], r[1]).expect("cov");
    }
    for k in 0..3 {
        let exp_mean = alphas[k] / alpha0;
        let exp_var = (alphas[k] * (alpha0 - alphas[k])) / (alpha0 * alpha0 * (alpha0 + 1.0));
        assert!((accs[k].mean().expect("m") - exp_mean).abs() < 0.005);
        assert!((accs[k].variance().expect("v") - exp_var).abs() / exp_var < 0.06);
    }
    let exp_cov01 = -(alphas[0] * alphas[1]) / (alpha0 * alpha0 * (alpha0 + 1.0));
    assert!((cov01.covariance().expect("c01") - exp_cov01).abs() < 0.001);
}

#[test]
fn mc_sob2014_evppi_nonlinear_dgp_consistency() {
    let n = 6_000usize;
    let wtp = 100_000.0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(424242);
    let costs = vec![0.0; n * 2];
    let mut qalys = vec![0.0; n * 2];
    let mut params = vec![0.0; n * 2];
    let mut true_g_t0 = Vec::with_capacity(n);

    for i in 0..n {
        let t0 = rng.next_standard_normal();
        let t1 = rng.next_standard_normal();
        let g0 = 1_000.0 + 4_500.0 * t0.sin() + 1_200.0 * (t0 * t0 - 1.0);
        let inmb = g0 + 2_500.0 * t1;
        qalys[i * 2 + 1] = inmb / wtp;
        params[i * 2] = t0;
        params[i * 2 + 1] = t1;
        true_g_t0.push(g0);
    }

    let mean_g0 = kahan_sum(&true_g_t0) / (n as f64);
    let oracle_evppi = kahan_sum(&true_g_t0.iter().map(|&g| g.max(0.0)).collect::<Vec<_>>())
        / (n as f64)
        - mean_g0.max(0.0);

    let draws = PsaDraws::from_matched_draws(
        vec![String::from("Ref"), String::from("Trt")],
        vec![String::from("theta_0"), String::from("theta_1")],
        Matrix::from_vec(n, 2, costs).expect("c"),
        Matrix::from_vec(n, 2, qalys).expect("e"),
        Matrix::from_vec(n, 2, params).expect("p"),
    )
    .expect("draws");

    for method in [
        EvppiMethod::Polynomial { degree: 4 },
        EvppiMethod::GamSpline {
            n_knots: 12,
            penalty: 1.0,
            auto_gcv: true,
            include_interactions: false,
        },
        EvppiMethod::GaussianProcess {
            n_inducing: 80,
            length_scale: None,
            nugget: None,
        },
    ] {
        let res = compute_evppi(
            &draws,
            &[wtp],
            &EvppiConfig {
                parameter_indices: vec![0],
                method,
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 5,
                seed: 7,
                population: None,
            },
        )
        .expect("evppi");
        let pt = &res.points[0];
        assert!(pt.evppi <= pt.evpi + 1e-6);
        assert!((pt.evppi - oracle_evppi).abs() < 150.0);
    }
}

// ============================================================================
// 4. NUMERICAL INVARIANCE TESTS (SCALING, PERMUTATION, MULTI-THREAD DETERMINISM)
// ============================================================================

#[test]
fn invariance_currency_scaling_cohort_ceac_evpi_evppi() {
    let scale = 125.0_f64;
    let m1 = build_3state_oncology_model(0.72, 6_000.0);
    let mut m_scaled = m1.clone();
    for strat in &mut m_scaled.strategies {
        for row in &mut strat.payoffs.state_costs {
            for c in row.iter_mut() {
                *c *= scale;
            }
        }
        if let Some(ref mut ic) = strat.payoffs.initial_costs {
            for c in ic.iter_mut() {
                *c *= scale;
            }
        }
        if let Some(ref mut tc) = strat.payoffs.transition_costs {
            for c in tc.as_mut_slice().iter_mut() {
                *c *= scale;
            }
        }
    }

    let c1 = run_all_strategies(&m1).expect("c1");
    let c2 = run_all_strategies(&m_scaled).expect("c2");
    for d in 0..2 {
        assert!((c2[d].total_cost - scale * c1[d].total_cost).abs() < 1e-8);
        assert!((c2[d].total_qaly - c1[d].total_qaly).abs() < 1e-13);
        assert!((c2[d].life_years - c1[d].life_years).abs() < 1e-13);
    }

    let psa_cfg = PsaConfig {
        n_draws: 300,
        seed: 55,
        n_threads: 2,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr"),
                distribution: Distribution::lognormal_from_mean_se(0.72, 0.08).expect("hr"),
            },
            ParameterSpec {
                name: String::from("drug_cost"),
                distribution: Distribution::gamma_from_mean_se(6_000.0, 1_000.0).expect("dc"),
            },
        ],
        dirichlet_blocks: Vec::new(),
        correlation: None,
    };
    let psa1 = run_psa(&psa_cfg, |th| Ok(build_3state_oncology_model(th[0], th[1]))).expect("psa1");
    let psa2 = PsaDraws::from_matched_draws(
        psa1.strategy_names.clone(),
        psa1.parameter_names.clone(),
        psa1.costs.scale(scale).expect("scale"),
        psa1.qalys.clone(),
        psa1.parameters.clone(),
    )
    .expect("psa2");

    let wtps1 = [0.0, 50_000.0, 100_000.0];
    let wtps2 = [0.0, 50_000.0 * scale, 100_000.0 * scale];

    let ceac1 = compute_ceac_ceaf(&psa1, &wtps1).expect("ceac1");
    let ceac2 = compute_ceac_ceaf(&psa2, &wtps2).expect("ceac2");
    for k in 0..3 {
        assert_eq!(
            ceac1.points[k].optimal_strategy,
            ceac2.points[k].optimal_strategy
        );
        assert!((ceac1.points[k].ceaf_prob - ceac2.points[k].ceaf_prob).abs() < 1e-14);
        for d in 0..2 {
            assert!((ceac1.points[k].ceac_probs[d] - ceac2.points[k].ceac_probs[d]).abs() < 1e-14);
        }
    }

    let evpi1 = compute_evpi(&psa1, &wtps1, None).expect("evpi1");
    let evpi2 = compute_evpi(&psa2, &wtps2, None).expect("evpi2");
    for k in 0..3 {
        assert!((evpi2.points[k].evpi - scale * evpi1.points[k].evpi).abs() < 1e-8);
    }

    let cfg_poly = EvppiConfig {
        parameter_indices: vec![0, 1],
        method: EvppiMethod::Polynomial { degree: 3 },
        use_incremental_nmb: true,
        bootstrap_replicates: 0,
        cv_folds: 0,
        seed: 1,
        population: None,
    };
    let evppi1 = compute_evppi(&psa1, &wtps1, &cfg_poly).expect("evppi1");
    let evppi2 = compute_evppi(&psa2, &wtps2, &cfg_poly).expect("evppi2");
    for k in 0..3 {
        assert!((evppi2.points[k].evppi - scale * evppi1.points[k].evppi).abs() < 1e-7);
        assert!(
            (evppi2.points[k].evppi_to_evpi_ratio - evppi1.points[k].evppi_to_evpi_ratio).abs()
                < 1e-12
        );
    }
}

#[test]
fn invariance_row_permutation_ceac_evpi_evppi() {
    let n = 250usize;
    let d_count = 3usize;
    let p_count = 2usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1919);

    let mut c = vec![0.0; n * d_count];
    let mut e = vec![0.0; n * d_count];
    let mut th = vec![0.0; n * p_count];
    for i in 0..n {
        let t0 = rng.next_standard_normal();
        let t1 = rng.next_standard_normal();
        th[i * p_count] = t0;
        th[i * p_count + 1] = t1;
        c[i * d_count] = 5_000.0 + 400.0 * t0;
        e[i * d_count] = 4.0 + 0.05 * t1;
        c[i * d_count + 1] = 18_000.0 + 1_200.0 * t0;
        e[i * d_count + 1] = 4.25 + 0.08 * t0 + 0.05 * t1;
        c[i * d_count + 2] = 45_000.0 - 1_500.0 * t0;
        e[i * d_count + 2] = 4.55 + 0.10 * t0 + 0.07 * t1;
    }

    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut c_perm = vec![0.0; n * d_count];
    let mut e_perm = vec![0.0; n * d_count];
    let mut th_perm = vec![0.0; n * p_count];
    for (new_i, &old_i) in perm.iter().enumerate() {
        c_perm[new_i * d_count..(new_i + 1) * d_count]
            .copy_from_slice(&c[old_i * d_count..(old_i + 1) * d_count]);
        e_perm[new_i * d_count..(new_i + 1) * d_count]
            .copy_from_slice(&e[old_i * d_count..(old_i + 1) * d_count]);
        th_perm[new_i * p_count..(new_i + 1) * p_count]
            .copy_from_slice(&th[old_i * p_count..(old_i + 1) * p_count]);
    }

    let d1 = PsaDraws::from_matched_draws(
        vec![String::from("A"), String::from("B"), String::from("C")],
        vec![String::from("p0"), String::from("p1")],
        Matrix::from_vec(n, d_count, c).expect("c"),
        Matrix::from_vec(n, d_count, e).expect("e"),
        Matrix::from_vec(n, p_count, th).expect("th"),
    )
    .expect("d1");
    let d2 = PsaDraws::from_matched_draws(
        d1.strategy_names.clone(),
        d1.parameter_names.clone(),
        Matrix::from_vec(n, d_count, c_perm).expect("cp"),
        Matrix::from_vec(n, d_count, e_perm).expect("ep"),
        Matrix::from_vec(n, p_count, th_perm).expect("tp"),
    )
    .expect("d2");

    let wtps = [0.0, 50_000.0, 100_000.0];
    let ceac1 = compute_ceac_ceaf(&d1, &wtps).expect("ceac1");
    let ceac2 = compute_ceac_ceaf(&d2, &wtps).expect("ceac2");
    let evpi1 = compute_evpi(&d1, &wtps, None).expect("evpi1");
    let evpi2 = compute_evpi(&d2, &wtps, None).expect("evpi2");
    for k in 0..3 {
        assert_eq!(
            ceac1.points[k].optimal_strategy,
            ceac2.points[k].optimal_strategy
        );
        assert!((ceac1.points[k].ceaf_prob - ceac2.points[k].ceaf_prob).abs() < 1e-14);
        assert!((evpi1.points[k].evpi - evpi2.points[k].evpi).abs() < 1e-10);
    }

    for (method, tol) in [
        (EvppiMethod::Polynomial { degree: 3 }, 1e-8),
        (
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: false,
                include_interactions: false,
            },
            1e-8,
        ),
        (
            EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: false,
            },
            1e-5,
        ),
        (
            EvppiMethod::GaussianProcess {
                n_inducing: 60,
                length_scale: Some(1.5),
                nugget: Some(0.05),
            },
            1e-8,
        ),
    ] {
        let cfg = EvppiConfig {
            parameter_indices: vec![0, 1],
            method,
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        };
        let ep1 = compute_evppi(&d1, &wtps, &cfg).expect("ep1");
        let ep2 = compute_evppi(&d2, &wtps, &cfg).expect("ep2");
        for k in 0..3 {
            let diff = (ep1.points[k].evppi - ep2.points[k].evppi).abs();
            assert!(
                diff < tol,
                "k={k}, method={:?}: ep1={}, ep2={}, diff={diff:.3e}",
                cfg.method,
                ep1.points[k].evppi,
                ep2.points[k].evppi
            );
        }
    }
}

#[test]
fn invariance_strategy_permutation_frontier_and_state_relabeling_cohort() {
    let s_orig = vec![
        StrategySummary {
            strategy_index: 0,
            strategy_name: String::from("S0"),
            expected_cost: 10_000.0,
            expected_qaly: 5.0,
        },
        StrategySummary {
            strategy_index: 1,
            strategy_name: String::from("S1"),
            expected_cost: 25_000.0,
            expected_qaly: 5.5,
        },
        StrategySummary {
            strategy_index: 2,
            strategy_name: String::from("S2"),
            expected_cost: 60_000.0,
            expected_qaly: 6.0,
        },
    ];
    let s_rev = vec![s_orig[2].clone(), s_orig[0].clone(), s_orig[1].clone()];
    let f_orig = compute_frontier(&s_orig).expect("f_orig");
    let f_rev = compute_frontier(&s_rev).expect("f_rev");
    assert_eq!(f_orig.frontier_indices, f_rev.frontier_indices);
    assert_eq!(f_orig.rows, f_rev.rows);

    // State relabeling invariance: reversing state order (0 <-> 1) in 2-state cohort
    let m_fwd = build_2state_geom_model(&GeomModelParams {
        p_stay: 0.88,
        n_cycles: 15,
        dt: 1.0,
        rate_cost: 0.03,
        rate_qaly: 0.03,
        cost_alive: 2_000.0,
        cost_dead: 500.0,
        util_alive: 0.82,
        correction: CycleCorrection::HalfCycle,
        discount: DiscountMethod::DiscreteStart,
    });
    let p_rev = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.12, 0.88]).expect("p_rev");
    let m_bwd = MarkovModel {
        state_names: vec![String::from("Dead"), String::from("Alive")],
        dead_state: Some(0),
        initial_state: vec![0.0, 1.0],
        n_cycles: 15,
        cycle_length: 1.0,
        start_age: 50.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::DiscreteStart,
        background_mortality: MortalityModel::None,
        strategies: vec![StrategySpec {
            name: String::from("Rev"),
            transitions: TransitionSource::StaticMatrix(p_rev),
            payoffs: StatePayoffs {
                state_costs: vec![vec![500.0, 2_000.0]],
                state_utilities: vec![vec![0.0, 0.82]],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    };
    let r_fwd = run_cohort(&m_fwd, 0).expect("fwd");
    let r_bwd = run_cohort(&m_bwd, 0).expect("bwd");
    assert!((r_fwd.total_cost - r_bwd.total_cost).abs() < 1e-11);
    assert!((r_fwd.total_qaly - r_bwd.total_qaly).abs() < 1e-14);
    assert!((r_fwd.life_years - r_bwd.life_years).abs() < 1e-14);
}

#[test]
fn invariance_multithread_vs_single_thread_determinism() {
    let psa_cfg_1 = PsaConfig {
        n_draws: 400,
        seed: 202699,
        n_threads: 1,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr"),
                distribution: Distribution::lognormal_from_mean_se(0.75, 0.08).expect("hr"),
            },
            ParameterSpec {
                name: String::from("drug_cost"),
                distribution: Distribution::gamma_from_mean_se(5_500.0, 900.0).expect("dc"),
            },
        ],
        dirichlet_blocks: Vec::new(),
        correlation: None,
    };
    let mut psa_cfg_4 = psa_cfg_1.clone();
    psa_cfg_4.n_threads = 4;

    let p1 = generate_correlated_parameters(&psa_cfg_1).expect("p1");
    let p4 = generate_correlated_parameters(&psa_cfg_4).expect("p4");
    assert_eq!(p1.as_slice(), p4.as_slice());

    let psa1 = run_psa(&psa_cfg_1, |th| {
        Ok(build_3state_oncology_model(th[0], th[1]))
    })
    .expect("psa1");
    let psa4 = run_psa(&psa_cfg_4, |th| {
        Ok(build_3state_oncology_model(th[0], th[1]))
    })
    .expect("psa4");
    assert_eq!(psa1.costs.as_slice(), psa4.costs.as_slice());
    assert_eq!(psa1.qalys.as_slice(), psa4.qalys.as_slice());

    let psa_ip = run_psa_in_place(
        &psa_cfg_4,
        || Ok(build_3state_oncology_model(0.75, 5_500.0)),
        |th, m| {
            if let TransitionSource::CompetingRiskHazards {
                ref mut hazards, ..
            } = m.strategies[1].transitions
            {
                hazards[0].set(0, 1, 0.14 * th[0])?;
                hazards[0].set(1, 2, 0.18 * th[0])?;
            }
            m.strategies[1].payoffs.state_costs[0][0] = 2_000.0 + th[1];
            m.strategies[1].payoffs.state_costs[0][1] = 14_000.0 + 0.4 * th[1];
            Ok(())
        },
    )
    .expect("in_place");
    for (&a, &b) in psa1
        .costs
        .as_slice()
        .iter()
        .zip(psa_ip.costs.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-10);
    }

    let wtps = [0.0, 50_000.0, 100_000.0];
    assert_eq!(
        compute_ceac_ceaf_with_threads(&psa1, &wtps, 1).expect("c1"),
        compute_ceac_ceaf_with_threads(&psa1, &wtps, 4).expect("c4")
    );
    let e1 = compute_evpi_with_threads(&psa1, &wtps, None, 1).expect("e1");
    let e4 = compute_evpi_with_threads(&psa1, &wtps, None, 4).expect("e4");
    for k in 0..3 {
        assert!((e1.points[k].evpi - e4.points[k].evpi).abs() < 1e-12);
    }

    let cfg_ev = EvppiConfig {
        parameter_indices: vec![0, 1],
        method: EvppiMethod::Polynomial { degree: 3 },
        use_incremental_nmb: true,
        bootstrap_replicates: 40,
        cv_folds: 4,
        seed: 123,
        population: None,
    };
    let v1 = compute_evppi_with_threads(&psa1, &wtps, &cfg_ev, 1).expect("v1");
    let v4 = compute_evppi_with_threads(&psa1, &wtps, &cfg_ev, 4).expect("v4");
    for k in 0..3 {
        assert!((v1.points[k].evppi - v4.points[k].evppi).abs() < 1e-10);
        assert!(
            (v1.points[k].cv_evppi.expect("cv1") - v4.points[k].cv_evppi.expect("cv4")).abs()
                < 1e-10
        );
    }

    let mut ws = CohortWorkspace::new();
    let m = build_3state_oncology_model(0.75, 5_500.0);
    let ref_c = run_all_strategies(&m).expect("ref");
    let mut c_out = [0.0; 2];
    let mut q_out = [0.0; 2];
    evaluate_all_strategies_totals_with_workspace(&m, &mut ws, &mut c_out, &mut q_out).expect("ws");
    for d in 0..2 {
        assert!((c_out[d] - ref_c[d].total_cost).abs() < 1e-12);
        assert!((q_out[d] - ref_c[d].total_qaly).abs() < 1e-14);
    }
}

// ============================================================================
// 5. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS, CLEAN Err(...))
// ============================================================================

#[test]
fn edge_nan_inf_rejection_linalg_and_rng() {
    assert!(Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
    assert!(Matrix::from_vec(2, 2, vec![1.0, f64::INFINITY, 0.0, 1.0]).is_err());
    let mut w = WelfordAccumulator::new();
    assert!(matches!(
        w.push(f64::NAN),
        Err(MarkovceaError::NonFiniteValue { .. })
    ));
    let mut cov = CovarianceAccumulator::new();
    assert!(matches!(
        cov.push(1.0, f64::NEG_INFINITY),
        Err(MarkovceaError::NonFiniteValue { .. })
    ));
    assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
    assert!(bfgs_minimize(&[f64::NAN], 1e-6, 10, |_| Ok((0.0, vec![0.0]))).is_err());
    assert!(newton_raphson_1d(f64::NAN, 1.0, 1e-8, 10, |x| (x, 1.0)).is_err());

    assert!(normal_cdf(f64::NAN).is_err());
    assert!(normal_inv_cdf(f64::NAN).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, f64::NAN).is_err());
    assert!(gamma_inv_cdf(f64::NAN, 1.0, 0.5).is_err());
    assert!(beta_inv_cdf(1.0, f64::INFINITY, 0.5).is_err());
}

#[test]
fn edge_nan_inf_rejection_models_mortality_and_voi() {
    assert!(Distribution::Normal {
        mean: f64::NAN,
        sd: 1.0
    }
    .validate()
    .is_err());
    assert!(MortalityTable::new(vec![0.0, 10.0], vec![0.01, f64::NAN]).is_err());
    assert!(GompertzMakeham::new(0.0, f64::INFINITY, 0.08).is_err());

    let mut m = build_2state_geom_model(&GeomModelParams {
        p_stay: 0.9,
        n_cycles: 5,
        dt: 1.0,
        rate_cost: 0.03,
        rate_qaly: 0.03,
        cost_alive: 1000.0,
        cost_dead: 0.0,
        util_alive: 0.8,
        correction: CycleCorrection::HalfCycle,
        discount: DiscountMethod::DiscreteStart,
    });
    m.discount_rate_cost = f64::NAN;
    assert!(run_cohort(&m, 0).is_err());

    assert!(compute_frontier(&[StrategySummary {
        strategy_index: 0,
        strategy_name: String::from("bad"),
        expected_cost: f64::INFINITY,
        expected_qaly: 1.0,
    }])
    .is_err());

    let valid_draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("p0")],
        Matrix::from_vec(2, 2, vec![10.0, 20.0, 15.0, 25.0]).expect("c"),
        Matrix::from_vec(2, 2, vec![1.0, 1.2, 1.1, 1.3]).expect("e"),
        Matrix::from_vec(2, 1, vec![0.1, 0.2]).expect("p"),
    )
    .expect("draws");
    assert!(compute_ceac_ceaf(&valid_draws, &[f64::NAN]).is_err());
    assert!(compute_evpi(&valid_draws, &[-10.0], None).is_err());
    assert!(compute_evppi(
        &valid_draws,
        &[f64::INFINITY],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::Polynomial { degree: 2 },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        }
    )
    .is_err());
}

#[test]
fn edge_collinear_ols_non_psd_correlation_and_rank_deficient_qr() {
    let x_col =
        Matrix::from_vec(4, 2, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]).expect("x_col");
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let ols_col = ols_inference(&x_col, &y, SandwichType::Hc0).expect("pivoted QR OLS rank=1");
    assert_eq!(ols_col.rank, 1);

    let x_zero = Matrix::zeros(4, 2);
    assert!(ols_inference(&x_zero, &y, SandwichType::Classical).is_err());
    let x_sq = Matrix::from_vec(2, 2, vec![1.0, 0.0, 1.0, 1.0]).expect("x_sq");
    assert!(ols_inference(&x_sq, &[1.0, 2.0], SandwichType::Classical).is_err());
    assert!(ols_cluster_inference(&x_sq, &[1.0, 2.0], &[0, 1]).is_err());

    let x_ok = Matrix::from_vec(4, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]).expect("x_ok");
    assert!(ols_cluster_inference(&x_ok, &y, &[0, 0, 0, 0]).is_err());

    let sol = qr_least_squares(&x_col, &y).expect("pivoted QR handles collinearity");
    assert_eq!(sol.rank, 1);

    let bad_corr =
        Matrix::from_vec(3, 3, vec![1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0]).expect("bc");
    let bad_cfg = PsaConfig {
        n_draws: 10,
        seed: 1,
        n_threads: 1,
        parameters: vec![
            ParameterSpec {
                name: String::from("a"),
                distribution: Distribution::Normal { mean: 0.0, sd: 1.0 },
            },
            ParameterSpec {
                name: String::from("b"),
                distribution: Distribution::Normal { mean: 0.0, sd: 1.0 },
            },
            ParameterSpec {
                name: String::from("c"),
                distribution: Distribution::Normal { mean: 0.0, sd: 1.0 },
            },
        ],
        dirichlet_blocks: Vec::new(),
        correlation: Some(CorrelationMatrix {
            matrix: bad_corr,
            correlation_type: CorrelationType::Pearson,
        }),
    };
    assert!(matches!(
        generate_correlated_parameters(&bad_cfg),
        Err(MarkovceaError::NotPositiveDefinite { .. })
    ));
}

#[test]
fn edge_evppi_collinear_and_constant_covariates_no_panic() {
    let n = 40usize;
    let mut c = Vec::with_capacity(n * 2);
    let mut e = Vec::with_capacity(n * 2);
    let mut p = Vec::with_capacity(n * 3);
    for i in 0..n {
        let z = (i as f64) * 0.1 - 2.0;
        p.push(z);
        p.push(2.0 * z);
        p.push(7.0);
        c.push(1000.0);
        e.push(5.0);
        c.push(2000.0 + 300.0 * z);
        e.push(5.2 + 0.05 * z);
    }
    let col_draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("z"), String::from("2z"), String::from("const")],
        Matrix::from_vec(n, 2, c).expect("c"),
        Matrix::from_vec(n, 2, e).expect("e"),
        Matrix::from_vec(n, 3, p).expect("p"),
    )
    .expect("draws");

    for method in [
        EvppiMethod::Polynomial { degree: 3 },
        EvppiMethod::GamSpline {
            n_knots: 6,
            penalty: 1.0,
            auto_gcv: true,
            include_interactions: false,
        },
        EvppiMethod::GaussianProcess {
            n_inducing: 20,
            length_scale: None,
            nugget: None,
        },
    ] {
        let res = compute_evppi(
            &col_draws,
            &[50_000.0],
            &EvppiConfig {
                parameter_indices: vec![0, 1, 2],
                method,
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 0,
                seed: 1,
                population: None,
            },
        )
        .expect("collinear EVPPI must succeed without panic");
        assert!(res.points[0].evppi.is_finite());
        assert!(res.points[0].evppi >= 0.0);
    }
}

#[test]
fn edge_tiny_n_identical_strategies_and_zero_evpi() {
    let identical = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("x")],
        Matrix::from_vec(2, 2, vec![10_000.0, 10_000.0, 12_000.0, 12_000.0]).expect("c"),
        Matrix::from_vec(2, 2, vec![4.0, 4.0, 4.5, 4.5]).expect("e"),
        Matrix::from_vec(2, 1, vec![1.0, 2.0]).expect("p"),
    )
    .expect("id");
    let ceac = compute_ceac_ceaf(&identical, &[0.0, 100_000.0]).expect("ceac");
    assert_eq!(ceac.points[0].optimal_strategy, 0);
    assert!((ceac.points[0].ceac_probs[0] - 1.0).abs() < 1e-15);
    assert!((ceac.points[1].ceac_probs[0] - 1.0).abs() < 1e-15);

    let evpi = compute_evpi(&identical, &[0.0, 100_000.0], None).expect("evpi");
    assert_eq!(evpi.points[0].evpi, 0.0);
    assert_eq!(evpi.points[1].evpi, 0.0);

    let single_fr = compute_frontier(&[StrategySummary {
        strategy_index: 0,
        strategy_name: String::from("Only"),
        expected_cost: 5_000.0,
        expected_qaly: 3.0,
    }])
    .expect("single");
    assert_eq!(single_fr.frontier_indices, vec![0]);
    assert_eq!(single_fr.rows[0].status, DominanceStatus::Undominated);
    assert_eq!(single_fr.rows[0].icer, None);
}

#[test]
fn edge_non_stochastic_and_boundary_cohort_transitions() {
    let m_abs = MarkovModel {
        state_names: vec![String::from("Alive"), String::from("Dead")],
        dead_state: Some(1),
        initial_state: vec![0.0, 1.0],
        n_cycles: 1,
        cycle_length: 1.0,
        start_age: 70.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::Simpson,
        discount_method: DiscountMethod::Continuous,
        background_mortality: MortalityModel::None,
        strategies: vec![StrategySpec {
            name: String::from("DeadStart"),
            transitions: TransitionSource::StaticMatrix(Matrix::identity(2)),
            payoffs: StatePayoffs {
                state_costs: vec![vec![1_000.0, 0.0]],
                state_utilities: vec![vec![0.8, 0.0]],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    };
    let r_abs = run_cohort(&m_abs, 0).expect("dead start");
    assert_eq!(r_abs.total_cost, 0.0);
    assert_eq!(r_abs.total_qaly, 0.0);
    assert_eq!(r_abs.life_years, 0.0);

    let bad_p = Matrix::from_vec(2, 2, vec![0.9, 0.05, 0.0, 1.0]).expect("bad_p");
    let mut m_bad_p = m_abs.clone();
    m_bad_p.strategies[0].transitions = TransitionSource::StaticMatrix(bad_p);
    assert!(matches!(
        run_cohort(&m_bad_p, 0),
        Err(MarkovceaError::NonStochasticRow { .. })
    ));

    let non_abs_dead = Matrix::from_vec(2, 2, vec![0.9, 0.1, 0.2, 0.8]).expect("non_abs");
    let mut m_bad_dead = m_abs;
    m_bad_dead.strategies[0].transitions = TransitionSource::StaticMatrix(non_abs_dead);
    assert!(run_cohort(&m_bad_dead, 0).is_err());
}

#[test]
fn edge_distribution_domain_bounds_and_extreme_quantiles() {
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());
    assert!(beta_inv_cdf(0.5, 0.5, -0.01).is_err());
    assert!(gamma_inv_cdf(0.0, 1.0, 0.5).is_err());
    assert!(student_t_inv_cdf(0.5, 0.0).is_err());
    assert!(f_inv_cdf(0.5, 0.0, 2.0).is_err());
    assert!(bivariate_normal_cdf(0.0, 0.0, 1.01).is_err());

    let z_hi = normal_inv_cdf(1.0 - 1e-12).expect("z_hi");
    assert!(z_hi > 6.5 && z_hi.is_finite());
    let z_hi_sym = normal_inv_cdf(1.0 - 1e-6).expect("z_hi_sym");
    let z_lo_sym = normal_inv_cdf(1e-6).expect("z_lo_sym");
    assert!((z_hi_sym + z_lo_sym).abs() < 1e-10);

    assert!(Distribution::beta_from_mean_se(0.5, 0.5).is_err());
    assert!(Distribution::gamma_from_mean_se(-1.0, 1.0).is_err());
    assert!(Distribution::Uniform {
        low: 5.0,
        high: 5.0
    }
    .validate()
    .is_err());
    assert!(Distribution::Triangular {
        low: 1.0,
        mode: 6.0,
        high: 5.0
    }
    .validate()
    .is_err());
}

#[test]
fn edge_microsim_mortality_and_population_voi_validation() {
    assert!(MicrosimConfig::new(1, 42).is_err());
    assert!(PopulationVoiConfig {
        annual_incidence: vec![100.0, 100.0],
        horizon_years: 3,
        discount_rate: 0.03,
    }
    .effective_population()
    .is_err());
    assert!(PopulationVoiConfig {
        annual_incidence: vec![-1.0],
        horizon_years: 3,
        discount_rate: 0.03,
    }
    .effective_population()
    .is_err());
    assert!(apply_background_mortality_to_matrix(&Matrix::identity(2), 1, 1.2).is_err());
    assert!(competing_risks_to_probs(&Matrix::identity(2), -1.0).is_err());
    assert!(MortalityTable::new(vec![50.0, 40.0], vec![0.01, 0.02]).is_err());
    assert!(
        calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
            target_life_expectancy: 200.0,
            alpha: 0.02,
            gamma: 0.085,
            max_age: 120.0,
            tol: 1e-12,
        })
        .is_err()
    );
}

#[test]
fn edge_io_malformed_csv_and_json_serialization_invariants() {
    assert!(matches!(
        CsvTable::parse_csv(""),
        Err(MarkovceaError::EmptyInput { .. })
    ));
    assert!(matches!(
        CsvTable::parse_csv("a,b\n1,2,3\n"),
        Err(MarkovceaError::ParseError { .. })
    ));
    assert!(matches!(
        CsvTable::parse_csv("a,b\n\"unterminated,2\n"),
        Err(MarkovceaError::ParseError { .. })
    ));
    let tbl = CsvTable::parse_csv("a,b\n1,not_a_float\n").expect("tbl");
    assert!(tbl.column_f64("b").is_err());
    assert!(tbl.column_f64("missing_col").is_err());

    assert!(matches!(
        CsvReader::from_file(std::path::Path::new("/nonexistent_markovcea_test_path.csv")),
        Err(MarkovceaError::IoError { .. })
    ));

    let j = JsonValue::Object(vec![
        (String::from("nan"), JsonValue::Number(f64::NAN)),
        (String::from("inf"), JsonValue::Number(f64::INFINITY)),
        (String::from("neg_zero"), JsonValue::Number(-0.0)),
        (
            String::from("escaped"),
            JsonValue::String(String::from("a\"b\\c\n")),
        ),
    ]);
    let s = j.to_json_string();
    assert!(s.contains("\"nan\":null"));
    assert!(s.contains("\"inf\":null"));
    assert!(s.contains("\"neg_zero\":0"));
    assert!(s.contains("\"escaped\":\"a\\\"b\\\\c\\n\""));
}

#[test]
fn edge_prng_stream_independence_and_treatment_effect_bounds() {
    let s0 = seed_for_index(12345, 0);
    let s1 = seed_for_index(12345, 1);
    assert_ne!(s0, s1);

    let mut sm = SplitMix64::new(42);
    let a = sm.next_u64();
    let b = sm.next_u64();
    assert_ne!(a, b);

    let mut xpp = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut xss = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..50 {
        let u1 = xpp.next_open_unit_f64();
        let u2 = xss.next_open_unit_f64();
        assert!(u1 > 0.0 && u1 < 1.0);
        assert!(u2 > 0.0 && u2 < 1.0);
    }

    assert_eq!(
        TreatmentEffect::HazardRatio(0.5)
            .apply_to_prob(0.0)
            .expect("hr0"),
        0.0
    );
    assert_eq!(
        TreatmentEffect::HazardRatio(0.5)
            .apply_to_prob(1.0)
            .expect("hr1"),
        1.0
    );
    assert_eq!(
        TreatmentEffect::OddsRatio(2.0)
            .apply_to_prob(0.0)
            .expect("or0"),
        0.0
    );
    assert_eq!(
        TreatmentEffect::OddsRatio(2.0)
            .apply_to_prob(1.0)
            .expect("or1"),
        1.0
    );
    assert!(TreatmentEffect::HazardRatio(-0.1)
        .apply_to_prob(0.2)
        .is_err());
    assert!(TreatmentEffect::OddsRatio(0.0).apply_to_prob(0.2).is_err());
    assert!(TreatmentEffect::RelativeRisk(2.5)
        .apply_to_prob(0.5)
        .is_err());
    assert!(TreatmentEffect::HazardRatio(1.5)
        .apply_to_hazard(-0.01)
        .is_err());

    assert_eq!(classify_quadrant(0.0, 0.0), PlaneQuadrant::Origin);
    assert_eq!(classify_quadrant(-10.0, 0.0), PlaneQuadrant::SouthEast);
    assert_eq!(classify_quadrant(10.0, 0.0), PlaneQuadrant::NorthWest);
}

#[test]
fn edge_csr_sparse_matrix_and_linear_solver_errors() {
    assert!(CsrMatrix::from_triplets(2, 2, &[(2, 0, 1.0)]).is_err());
    assert!(CsrMatrix::from_triplets(2, 2, &[(0, 0, f64::NAN)]).is_err());
    let csr = CsrMatrix::from_triplets(2, 3, &[(0, 1, 2.0), (1, 2, -3.0)]).expect("csr");
    assert!(csr.matvec(&[1.0, 2.0]).is_err());
    assert!(csr.vec_matmul(&[1.0, 2.0, 3.0]).is_err());
    assert!(solve_tridiagonal(&[1.0], &[0.0, 1.0], &[1.0], &[1.0, 1.0]).is_err());
    assert!(lu_solve(
        &Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).expect("sing"),
        &[1.0, 2.0]
    )
    .is_err());
    assert!(cholesky_solve(&Matrix::identity(2), &[1.0]).is_err());
    assert!(symmetric_eigen_jacobi(&Matrix::from_vec(2, 3, vec![1.0; 6]).expect("rect")).is_err());
}

// ============================================================================
// 6. STAGE 7 ADVERSARIAL AUDIT REGRESSION TESTS
// ============================================================================

#[test]
fn audit_welford_and_covariance_nonnegative_variance_on_large_constants() {
    let mut w = WelfordAccumulator::new();
    let mut cov = CovarianceAccumulator::new();
    for _ in 0..5_000 {
        w.push(1.0e12).expect("push");
        cov.push(1.0e12, -2.5e12).expect("cov push");
    }
    let var = w.variance().expect("var");
    let sd = w.std_dev().expect("sd");
    let se = w.standard_error().expect("se");
    assert!(var >= 0.0 && var.is_finite());
    assert!(sd >= 0.0 && sd.is_finite());
    assert!(se >= 0.0 && se.is_finite());
    assert!(cov.variance_x().expect("vx") >= 0.0);
    assert!(cov.variance_y().expect("vy") >= 0.0);
    assert!(cov.correlation().is_none() || cov.correlation().expect("corr").is_finite());
}

#[test]
fn audit_bfgs_rejects_step_underflow_with_large_gradient() {
    // Discontinuous jump at x = 1.0 causes line search to shrink step to 0 while grad != 0
    let res = bfgs_minimize(&[0.0], 1.0e-8, 30, |x| {
        let v = x[0];
        if v == 0.0 {
            Ok((1.0, vec![-10.0]))
        } else {
            Ok((100.0, vec![-10.0]))
        }
    });
    assert!(matches!(res, Err(MarkovceaError::ConvergenceFailed { .. })));
}

#[test]
fn audit_cohort_workspace_extreme_age_gompertz_matches_run_cohort() {
    // At age 9500 * 0.085 = 807.5 > 709.78, exp(gamma * age) overflows f64;
    // both run_cohort and CohortWorkspace must cap cumulative hazard identically.
    let gm = GompertzMakeham::new(0.0005, 5.0e-5, 0.085).expect("gm");
    let h = Matrix::from_vec(2, 2, vec![0.0, 0.05, 0.0, 0.0]).expect("h");
    let model = MarkovModel {
        state_names: vec![String::from("Alive"), String::from("Dead")],
        dead_state: Some(1),
        initial_state: vec![1.0, 0.0],
        n_cycles: 10,
        cycle_length: 1.0,
        start_age: 9_500.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::DiscreteStart,
        background_mortality: MortalityModel::GompertzMakeham(gm),
        strategies: vec![StrategySpec {
            name: String::from("ExtremeAge"),
            transitions: TransitionSource::CompetingRiskHazards {
                hazards: vec![h],
                state_smrs: None,
                mortality_combination: MortalityCombination::AdditiveHazard,
            },
            payoffs: StatePayoffs {
                state_costs: vec![vec![1_000.0, 0.0]],
                state_utilities: vec![vec![0.8, 0.0]],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    };
    let det = run_cohort(&model, 0).expect("run_cohort extreme age");
    let mut ws = CohortWorkspace::new();
    let mut c_out = [0.0];
    let mut e_out = [0.0];
    evaluate_all_strategies_totals_with_workspace(&model, &mut ws, &mut c_out, &mut e_out)
        .expect("workspace extreme age");
    assert!((det.total_cost - c_out[0]).abs() < 1.0e-12);
    assert!((det.total_qaly - e_out[0]).abs() < 1.0e-12);
}

#[test]
fn audit_beta_inv_cdf_symmetry_and_high_precision() {
    for &(a, b) in &[
        (1.0, 1.0),
        (2.0, 20.0),
        (10.0, 10.0),
        (45.0, 5.0),
        (200.0, 50.0),
    ] {
        for &u in &[1.0e-9, 1.0e-4, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0 - 1.0e-9] {
            let x = beta_inv_cdf(a, b, u).expect("beta_inv");
            let p_back = beta_cdf(a, b, x).expect("beta_cdf");
            assert!(
                (p_back - u).abs() < 1.0e-13,
                "round-trip mismatch Beta({a},{b}) u={u}: p={p_back}"
            );
            // Use exact representable complement pair (u_comp, 1 - u_comp) to avoid IEEE-754
            // input cancellation when u = 1e-9 (where 1 - (1 - 1e-9) != 1e-9).
            let u_comp = 1.0 - u;
            let u_exact = 1.0 - u_comp;
            let x_exact = beta_inv_cdf(a, b, u_exact).expect("beta_inv exact");
            let x_sym = 1.0 - beta_inv_cdf(b, a, u_comp).expect("beta_inv sym");
            assert!(
                (x_exact - x_sym).abs() < 1.0e-13,
                "symmetry mismatch Beta({a},{b}) u={u_exact}: {x_exact} vs {x_sym}"
            );
        }
    }
}

#[test]
fn audit_gp_sor_exact_two_stage_edf_and_linear_mean_bootstrap_se() {
    // Verify two-stage GP smoother H_tot = H_lin + H_gp (I - H_lin):
    // 1. When nugget -> huge (tau = 1e8), GP residual fit -> 0 so total_edf -> lin_edf = 2.0
    //    (NOT 2.0 + tr(H_gp) double-counting, and bootstrap SE stays strictly positive via H_lin!).
    // 2. When nugget is moderate (tau = 1.0), exact trace tr(H_tot) strictly satisfies
    //    lin_edf <= total_edf < lin_edf + tr(H_gp) because tr(H_gp H_lin) > 0.
    let n = 120usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
    let mut costs = Vec::with_capacity(n * 2);
    let mut qalys = Vec::with_capacity(n * 2);
    let mut params = Vec::with_capacity(n);
    for _ in 0..n {
        let th = rng.next_standard_normal();
        let noise = 0.5 * rng.next_standard_normal();
        let inmb = 1.2 * th + 0.4 * (th * th - 1.0) + noise;
        costs.push(0.0);
        costs.push(-inmb);
        qalys.push(0.0);
        qalys.push(0.0);
        params.push(th);
    }
    let draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1")],
        vec![String::from("theta0")],
        Matrix::from_vec(n, 2, costs).expect("c"),
        Matrix::from_vec(n, 2, qalys).expect("e"),
        Matrix::from_vec(n, 1, params).expect("p"),
    )
    .expect("draws");

    // Case 1: huge nugget -> GP collapses to linear mean; edf must equal 2.0 and SE must be > 0
    let res_lin = compute_evppi(
        &draws,
        &[0.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::GaussianProcess {
                n_inducing: 20,
                length_scale: Some(1.0),
                nugget: Some(1.0e8),
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 80,
            cv_folds: 0,
            seed: 42,
            population: None,
        },
    )
    .expect("gp huge nugget");
    let pt_lin = &res_lin.points[0];
    let edf_lin = pt_lin.diagnostics[0].edf;
    let se_lin = pt_lin.standard_error.expect("bootstrap se");
    assert!(
        (edf_lin - 2.0).abs() < 1.0e-4,
        "huge nugget GP edf should approach lin_edf=2.0, got {edf_lin}"
    );
    assert!(
        se_lin > 1.0e-3 && se_lin.is_finite(),
        "GP bootstrap SE must capture linear-mean uncertainty, got {se_lin}"
    );

    // Case 2: moderate nugget -> edf strictly between 2.0 and 20.0, and CV EVPPI finite & >= 0
    let res_mod = compute_evppi(
        &draws,
        &[0.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::GaussianProcess {
                n_inducing: 20,
                length_scale: Some(1.0),
                nugget: Some(1.0),
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 50,
            cv_folds: 5,
            seed: 42,
            population: None,
        },
    )
    .expect("gp moderate nugget");
    let pt_mod = &res_mod.points[0];
    let edf_mod = pt_mod.diagnostics[0].edf;
    assert!(
        edf_mod > 2.0 && edf_mod < 20.0,
        "moderate nugget GP edf out of range: {edf_mod}"
    );
    let cv_val = pt_mod.cv_evppi.expect("cv_evppi");
    assert!(cv_val.is_finite() && cv_val >= 0.0);
}
