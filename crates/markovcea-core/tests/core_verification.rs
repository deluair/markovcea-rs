use std::f64::consts::PI;
use std::path::Path;

use markovcea_core::cea::{classify_quadrant, compute_ceac_ceaf, compute_frontier, compute_nmb};
use markovcea_core::cohort::{
    integrate_continuous_cohort_rk45, run_all_strategies, run_cohort, CycleCorrection,
    DiscountMethod, MarkovModel, StatePayoffs, StrategySpec, TransitionSource, TreatmentEffect,
};
use markovcea_core::io::{CsvReader, CsvTable, JsonValue};
use markovcea_core::linalg::{
    bfgs_minimize, cholesky_lower, cholesky_solve, dormand_prince_rk45, expm1_div, kahan_sum,
    log_sum_exp, lu_solve, matrix_exp, newton_raphson_1d, ols_cluster_inference, ols_inference,
    qr_least_squares, ridge_solve, solve_tridiagonal, symmetric_eigen_jacobi,
    CovarianceAccumulator, CsrMatrix, Matrix, SandwichType, WelfordAccumulator,
};
use markovcea_core::microsim::{run_microsim, MicrosimConfig, PatientBaseline, TunnelAdjustment};
use markovcea_core::mortality::{
    apply_background_mortality_to_matrix, calibrate_gompertz_to_life_expectancy,
    competing_risks_to_probs, generator_to_probs, MortalityCombination, MortalityModel,
    MortalityTable, UsaleepCalibrationConfig,
};
use markovcea_core::psa::{
    generate_correlated_parameters, run_psa, CorrelationMatrix, CorrelationType, ParameterSpec,
    PsaConfig, PsaDraws,
};
use markovcea_core::rng::{
    beta_inv_cdf, bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, f_cdf, f_inv_cdf, gamma_inv_cdf,
    ln_gamma, normal_cdf, normal_inv_cdf, normal_pdf, regularized_beta_i, regularized_gamma_p,
    student_t_cdf, student_t_inv_cdf, DirichletBlock, Distribution, Xoshiro256PlusPlus,
    Xoshiro256StarStar,
};
use markovcea_core::voi::{
    compute_evpi, compute_evppi, EvppiConfig, EvppiMethod, PopulationVoiConfig,
};
use markovcea_core::{DominanceStatus, MarkovceaError, PlaneQuadrant, StrategySummary};

#[test]
fn linalg_cholesky_lu_qr_ridge_eigen_and_expm() {
    // 1. Cholesky factorization and solve
    let a = Matrix::from_vec(3, 3, vec![4.0, 2.0, -2.0, 2.0, 10.0, 4.0, -2.0, 4.0, 9.0])
        .expect("valid matrix");
    let l = cholesky_lower(&a).expect("SPD matrix");
    let llt = l.matmul(&l.transpose()).expect("matmul");
    for i in 0..3 {
        for j in 0..3 {
            assert!((llt.get(i, j).unwrap() - a.get(i, j).unwrap()).abs() < 1e-13);
        }
    }
    let b = vec![6.0, 34.0, 25.0];
    let x_chol = cholesky_solve(&l, &b).expect("cholesky solve");
    let x_lu = lu_solve(&a, &b).expect("lu solve");
    let ax = a.matvec(&x_chol).expect("matvec");
    for i in 0..3 {
        assert!((ax[i] - b[i]).abs() < 1e-13);
        assert!((x_chol[i] - x_lu[i]).abs() < 1e-13);
    }

    // Non-positive-definite rejection
    let non_pd = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky_lower(&non_pd),
        Err(MarkovceaError::NotPositiveDefinite { .. })
    ));

    // 2. Column-pivoted QR least squares (full-rank and rank-deficient)
    let x_full = Matrix::from_vec(
        5,
        3,
        vec![
            1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 3.0, 9.0, 1.0, 4.0, 16.0,
        ],
    )
    .unwrap();
    // Exact quadratic y = 2.5 - 1.5 x + 0.75 x^2
    let y: Vec<f64> = (0..5)
        .map(|i| {
            let t = i as f64;
            2.5 - 1.5 * t + 0.75 * t * t
        })
        .collect();
    let sol = qr_least_squares(&x_full, &y).expect("qr solve");
    assert_eq!(sol.rank, 3);
    assert!((sol.coefficients[0] - 2.5).abs() < 1e-12);
    assert!((sol.coefficients[1] + 1.5).abs() < 1e-12);
    assert!((sol.coefficients[2] - 0.75).abs() < 1e-12);
    assert!(sol.rss < 1e-24);

    // Collinear matrix: col 2 == 2 * col 1
    let x_col = Matrix::from_vec(
        4,
        3,
        vec![1.0, 1.0, 2.0, 1.0, 2.0, 4.0, 1.0, 3.0, 6.0, 1.0, 4.0, 8.0],
    )
    .unwrap();
    let y_col = vec![3.0, 5.0, 7.0, 9.0];
    let sol_col = qr_least_squares(&x_col, &y_col).expect("rank-deficient qr");
    assert_eq!(sol_col.rank, 2);
    assert!(sol_col.rss < 1e-24);

    // 3. Ridge solve exactness
    let pen = Matrix::from_vec(3, 3, vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5]).unwrap();
    let rsol = ridge_solve(&x_full, &pen, &y).expect("ridge solve");
    let g_plus_p = x_full.gram().add(&pen).unwrap();
    let lhs = g_plus_p.matvec(&rsol.coefficients).unwrap();
    let rhs = x_full.t_matvec(&y).unwrap();
    for i in 0..3 {
        assert!((lhs[i] - rhs[i]).abs() < 1e-12);
    }
    assert!(rsol.edf > 1.0 && rsol.edf < 3.0);

    // 4. Tridiagonal solver and Jacobi eigensolver
    let tri_x = solve_tridiagonal(&[1.0, 1.0], &[4.0, 4.0, 4.0], &[1.0, 1.0], &[5.0, 6.0, 5.0])
        .expect("tridiagonal");
    for v in tri_x {
        assert!((v - 1.0).abs() < 1e-14);
    }

    let (eigvals, eigvecs) = symmetric_eigen_jacobi(&a).expect("jacobi");
    assert!(eigvals[0] >= eigvals[1] && eigvals[1] >= eigvals[2]);
    let mut d_mat = Matrix::zeros(3, 3);
    for (i, &ev) in eigvals.iter().enumerate() {
        d_mat.set(i, i, ev).unwrap();
    }
    let recon = eigvecs
        .matmul(&d_mat)
        .unwrap()
        .matmul(&eigvecs.transpose())
        .unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).unwrap() - a.get(i, j).unwrap()).abs() < 1e-12);
        }
    }

    // 5. Matrix exponential semigroup property exp(2Q) == exp(Q)^2 on 4-state Markov generator
    let q = Matrix::from_vec(
        4,
        4,
        vec![
            -0.30, 0.20, 0.08, 0.02, 0.05, -0.35, 0.20, 0.10, 0.00, 0.00, -0.40, 0.40, 0.00, 0.00,
            0.00, 0.00,
        ],
    )
    .unwrap();
    let p1 = matrix_exp(&q).expect("expm(Q)");
    let p2 = matrix_exp(&q.scale(2.0).unwrap()).expect("expm(2Q)");
    let p1_sq = p1.matmul(&p1).unwrap();
    for i in 0..4 {
        let row_sum: f64 = p1.row(i).unwrap().iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-14);
        for j in 0..4 {
            assert!((p2.get(i, j).unwrap() - p1_sq.get(i, j).unwrap()).abs() < 1e-14);
        }
    }

    // 6. Kahan, expm1_div, log_sum_exp, Welford + Covariance parallel merge
    assert!((expm1_div(0.0) - 1.0).abs() < 1e-15);
    assert!((expm1_div(1e-12) - (1.0 - 0.5e-12)).abs() < 1e-15);
    assert!((expm1_div(1.0) - (1.0 - (-1.0_f64).exp())).abs() < 1e-15);
    assert!((log_sum_exp(&[1000.0, 1000.0]).unwrap() - (1000.0 + 2.0_f64.ln())).abs() < 1e-13);

    let vals: Vec<f64> = (1..=100).map(|i| i as f64 * 0.37).collect();
    let mut w_all = WelfordAccumulator::new();
    let mut w1 = WelfordAccumulator::new();
    let mut w2 = WelfordAccumulator::new();
    let mut c_all = CovarianceAccumulator::new();
    let mut c1 = CovarianceAccumulator::new();
    let mut c2 = CovarianceAccumulator::new();
    for (idx, &v) in vals.iter().enumerate() {
        let yv = 2.0 * v + (idx as f64).sin();
        w_all.push(v).unwrap();
        c_all.push(v, yv).unwrap();
        if idx < 43 {
            w1.push(v).unwrap();
            c1.push(v, yv).unwrap();
        } else {
            w2.push(v).unwrap();
            c2.push(v, yv).unwrap();
        }
    }
    w1.merge(&w2);
    c1.merge(&c2);
    assert!((w1.mean().unwrap() - w_all.mean().unwrap()).abs() < 1e-13);
    assert!((w1.variance().unwrap() - w_all.variance().unwrap()).abs() < 1e-12);
    assert!((c1.covariance().unwrap() - c_all.covariance().unwrap()).abs() < 1e-12);
    assert!((kahan_sum(&vals) - vals.iter().sum::<f64>()).abs() < 1e-12);
}

#[test]
fn special_functions_and_distribution_inv_cdfs() {
    // Normal CDF & Inv-CDF precision
    assert!((normal_cdf(0.0).unwrap() - 0.5).abs() < 1e-15);
    assert!((normal_cdf(1.959_963_984_540_054).unwrap() - 0.975).abs() < 1e-14);
    for &u in &[1e-10, 1e-5, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-8] {
        let z = normal_inv_cdf(u).unwrap();
        let u_back = normal_cdf(z).unwrap();
        assert!((u_back - u).abs() < 1e-14, "u={u}, z={z}, back={u_back}");
    }

    // ln_gamma exact identities
    assert!((ln_gamma(1.0).unwrap()).abs() < 1e-15);
    assert!((ln_gamma(0.5).unwrap() - 0.5 * PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(6.0).unwrap() - 120.0_f64.ln()).abs() < 1e-14);

    // Gamma CDF / inv-CDF round-trip across small and large shapes
    for &(shape, scale) in &[
        (0.25, 2.0),
        (0.7, 1.5),
        (1.0, 3.0),
        (3.5, 100.0),
        (50.0, 20.0),
    ] {
        for &u in &[1e-5, 0.05, 0.25, 0.5, 0.85, 0.999] {
            let x = gamma_inv_cdf(shape, scale, u).unwrap();
            let p = regularized_gamma_p(shape, x / scale).unwrap();
            assert!(
                (p - u).abs() < 1e-12,
                "Gamma({shape},{scale}) u={u} -> x={x} -> p={p}"
            );
        }
    }

    // Beta CDF / inv-CDF round-trip across U-shaped, skewed, and concentrated shapes
    for &(a, b) in &[
        (0.3, 0.4),
        (0.8, 3.5),
        (2.0, 5.0),
        (12.0, 4.0),
        (80.0, 20.0),
    ] {
        for &u in &[1e-5, 0.05, 0.25, 0.5, 0.85, 0.999] {
            let x = beta_inv_cdf(a, b, u).unwrap();
            let p = regularized_beta_i(a, b, x).unwrap();
            assert!(
                (p - u).abs() < 1e-12,
                "Beta({a},{b}) u={u} -> x={x} -> p={p}"
            );
        }
    }

    // Chi2, Student-t, F distributions
    let q95 = chi2_inv_cdf(0.95, 1.0).unwrap();
    assert!((q95 - 3.841_458_820_694_124).abs() < 1e-11);
    assert!((chi2_cdf(q95, 1.0).unwrap() - 0.95).abs() < 1e-13);

    let t975 = student_t_inv_cdf(0.975, 10.0).unwrap();
    assert!((t975 - 2.228_138_851_986_291_7).abs() < 1e-13);
    assert!((student_t_cdf(t975, 10.0).unwrap() - 0.975).abs() < 1e-13);
    assert!((f_cdf(1.0, 10.0, 10.0).unwrap() - 0.5).abs() < 1e-13);

    // Dirichlet simplex & PRNG determinism
    let dir = DirichletBlock {
        alphas: vec![15.0, 4.0, 1.0],
        param_indices: vec![0, 1, 2],
    };
    let s = dir.from_uniforms(&[0.3, 0.7, 0.5]).unwrap();
    assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-15);

    let mut r1 = Xoshiro256StarStar::seed_from_u64(42);
    let mut r2 = Xoshiro256StarStar::seed_from_u64(42);
    for _ in 0..10 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
}

#[test]
fn mortality_usaleep_calibration_and_rate_conversions() {
    // Calibrate Gompertz-Makeham to US national mean life expectancy e0 = 78.7 years
    let cfg = UsaleepCalibrationConfig {
        target_life_expectancy: 78.7,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1e-13,
    };
    let gm = calibrate_gompertz_to_life_expectancy(&cfg).expect("USALEEP calibration");
    let e0 = gm.life_expectancy_at_birth(120.0).expect("e0");
    assert!((e0 - 78.7).abs() < 1e-11, "calibrated e0={e0}");

    // Survival probability consistency
    let q_60 = MortalityModel::GompertzMakeham(gm)
        .cycle_death_prob(60.0, 1.0)
        .unwrap();
    let s_60 = gm.survival_prob(60.0, 61.0).unwrap();
    assert!((q_60 - (1.0 - s_60)).abs() < 1e-15);

    // Actuarial table log-linear interpolation
    let tbl = MortalityTable::new(vec![50.0, 60.0, 70.0], vec![0.004, 0.010, 0.025]).unwrap();
    let h50 = tbl.hazard_at_age(50.0).unwrap();
    let h60 = tbl.hazard_at_age(60.0).unwrap();
    let h55 = tbl.hazard_at_age(55.0).unwrap();
    assert!((h55 - (h50 * h60).sqrt()).abs() < 1e-14);

    // Competing-risk vs generator exactness on 2-state model (no multi-jump possible)
    let h = Matrix::from_vec(2, 2, vec![0.0, 0.12, 0.0, 0.0]).unwrap();
    let p_cr = competing_risks_to_probs(&h, 1.0).unwrap();
    let q_gen = Matrix::from_vec(2, 2, vec![-0.12, 0.12, 0.0, 0.0]).unwrap();
    let p_expm = generator_to_probs(&q_gen, 1.0).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((p_cr.get(i, j).unwrap() - p_expm.get(i, j).unwrap()).abs() < 1e-14);
        }
    }

    // Apply background mortality preserves stochasticity and absorbing dead state
    let base =
        Matrix::from_vec(3, 3, vec![0.80, 0.15, 0.05, 0.0, 0.85, 0.15, 0.0, 0.0, 1.0]).unwrap();
    let adj = apply_background_mortality_to_matrix(&base, 2, 0.02).unwrap();
    assert!((adj.get(0, 0).unwrap() - 0.80 * 0.98).abs() < 1e-15);
    assert!((adj.get(0, 2).unwrap() - (1.0 - 0.95 * 0.98)).abs() < 1e-15);
    assert!((adj.get(2, 2).unwrap() - 1.0).abs() < 1e-15);
}

/// Builds an exact analytical 2-state survival model (Alive -> Dead with constant hazard `mu`)
/// where exact continuous-time discounted QALYs = (1 - exp(-(mu + delta) * T)) / (mu + delta).
fn build_two_state_analytic_model(
    mu: f64,
    n_cycles: usize,
    dt: f64,
    rate: f64,
    correction: CycleCorrection,
    method: DiscountMethod,
) -> MarkovModel {
    let stay = (-mu * dt).exp();
    let p = Matrix::from_vec(2, 2, vec![stay, 1.0 - stay, 0.0, 1.0]).unwrap();
    MarkovModel {
        state_names: vec![String::from("Alive"), String::from("Dead")],
        dead_state: Some(1),
        initial_state: vec![1.0, 0.0],
        n_cycles,
        cycle_length: dt,
        start_age: 60.0,
        discount_rate_cost: rate,
        discount_rate_qaly: rate,
        cycle_correction: correction,
        discount_method: method,
        background_mortality: MortalityModel::None,
        strategies: vec![StrategySpec {
            name: String::from("Baseline"),
            transitions: TransitionSource::StaticMatrix(p),
            payoffs: StatePayoffs {
                state_costs: vec![vec![1000.0, 0.0]],
                state_utilities: vec![vec![1.0, 0.0]],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    }
}

#[test]
fn cohort_quadrature_order_simpson_even_odd_and_lifetable_identity() {
    let mu: f64 = 0.08;
    let rate: f64 = 0.03;
    let delta = rate.ln_1p();

    // Even horizon T = 40, dt = 1.0
    let exact_40 = (1.0 - (-(mu + delta) * 40.0).exp()) / (mu + delta);
    let hcc_40 = run_cohort(
        &build_two_state_analytic_model(
            mu,
            40,
            1.0,
            rate,
            CycleCorrection::HalfCycle,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    let simp_40 = run_cohort(
        &build_two_state_analytic_model(
            mu,
            40,
            1.0,
            rate,
            CycleCorrection::Simpson,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    let err_hcc_40 = (hcc_40.total_qaly - exact_40).abs();
    let err_simp_40 = (simp_40.total_qaly - exact_40).abs();
    assert!(
        err_simp_40 < 1e-5 && err_simp_40 < err_hcc_40 * 1e-2,
        "Even T=40: err_simp={err_simp_40:.3e}, err_hcc={err_hcc_40:.3e}"
    );

    // Odd horizon T = 41 (tests composite 1/3 + 3/8 rule)
    let exact_41 = (1.0 - (-(mu + delta) * 41.0).exp()) / (mu + delta);
    let simp_41 = run_cohort(
        &build_two_state_analytic_model(
            mu,
            41,
            1.0,
            rate,
            CycleCorrection::Simpson,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    assert!(
        (simp_41.total_qaly - exact_41).abs() < 1e-5,
        "Odd T=41 Simpson err={:.3e}",
        (simp_41.total_qaly - exact_41).abs()
    );

    // Zero discount rate: LifeTable == HalfCycle identically for static payoffs
    let lt_0 = run_cohort(
        &build_two_state_analytic_model(
            mu,
            30,
            1.0,
            0.0,
            CycleCorrection::LifeTable,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    let hcc_0 = run_cohort(
        &build_two_state_analytic_model(
            mu,
            30,
            1.0,
            0.0,
            CycleCorrection::HalfCycle,
            DiscountMethod::DiscreteStart,
        ),
        0,
    )
    .unwrap();
    assert!((lt_0.total_qaly - hcc_0.total_qaly).abs() < 1e-13);
    assert!((lt_0.total_cost - hcc_0.total_cost).abs() < 1e-10);

    // Treatment effect transforms
    assert!(
        (TreatmentEffect::HazardRatio(0.5)
            .apply_to_prob(1.0 - (-0.2_f64).exp())
            .unwrap()
            - (1.0 - (-0.1_f64).exp()))
        .abs()
            < 1e-14
    );
    assert!(
        (TreatmentEffect::OddsRatio(2.0).apply_to_prob(0.5).unwrap() - 2.0 / 3.0).abs() < 1e-14
    );
    assert!(TreatmentEffect::RelativeRisk(3.0)
        .apply_to_prob(0.5)
        .is_err());
}

fn build_five_state_oncology_model(hr_new: f64, drug_cost_new: f64) -> MarkovModel {
    // 5 states: 0=Stable, 1=Progressed, 2=Acute, 3=Remission, 4=Dead
    let base_h = Matrix::from_vec(
        5,
        5,
        vec![
            0.0, 0.12, 0.04, 0.06, 0.02, // Stable
            0.0, 0.0, 0.08, 0.01, 0.14, // Progressed
            0.15, 0.45, 0.0, 0.05, 0.25, // Acute
            0.05, 0.02, 0.01, 0.0, 0.01, // Remission
            0.0, 0.0, 0.0, 0.0, 0.0, // Dead
        ],
    )
    .unwrap();

    let mut trt_h = base_h.clone();
    trt_h.set(0, 1, 0.12 * hr_new).unwrap();
    trt_h.set(1, 4, 0.14 * hr_new).unwrap();

    let mut tolls = Matrix::zeros(5, 5);
    tolls.set(0, 2, 15_000.0).unwrap();
    tolls.set(1, 2, 18_000.0).unwrap();
    tolls.set(1, 4, 8_000.0).unwrap();

    let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: 78.7,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1e-13,
    })
    .unwrap();

    MarkovModel {
        state_names: vec![
            String::from("Stable"),
            String::from("Progressed"),
            String::from("Acute"),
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
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::DiscreteStart,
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
                    state_costs: vec![vec![6_000.0, 18_000.0, 32_000.0, 2_500.0, 0.0]],
                    state_utilities: vec![vec![0.80, 0.58, 0.45, 0.90, 0.0]],
                    initial_costs: Some(vec![1_000.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Targeted Therapy"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![trt_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        6_000.0 + drug_cost_new,
                        18_000.0 + 0.5 * drug_cost_new,
                        32_000.0,
                        2_500.0,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.82, 0.60, 0.45, 0.91, 0.0]],
                    initial_costs: Some(vec![1_500.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls),
                    transition_utilities: None,
                },
            },
        ],
    }
}

#[test]
fn microsim_cohort_equivalence_crn_variance_reduction_and_determinism() {
    let model = build_five_state_oncology_model(0.72, 9_500.0);
    let cohort = run_all_strategies(&model).expect("cohort");

    let mut cfg_crn = MicrosimConfig::new(20_000, 12345).unwrap();
    cfg_crn.n_threads = 4;
    let sim_crn = run_microsim(&model, &cfg_crn).expect("microsim CRN");

    // 1. Cohort Equivalence Identity within 3.5 * MCSE
    for (d, coh) in cohort.iter().enumerate() {
        let diff_c = (sim_crn.strategies[d].mean_cost - coh.total_cost).abs();
        let diff_e = (sim_crn.strategies[d].mean_qaly - coh.total_qaly).abs();
        assert!(
            diff_c < 3.5 * sim_crn.strategies[d].mcse_cost,
            "strat {d}: |sim_c - coh_c| = {diff_c}, mcse = {}",
            sim_crn.strategies[d].mcse_cost
        );
        assert!(
            diff_e < 3.5 * sim_crn.strategies[d].mcse_qaly,
            "strat {d}: |sim_e - coh_e| = {diff_e}, mcse = {}",
            sim_crn.strategies[d].mcse_qaly
        );
    }

    // 2. Thread-count determinism (1 thread vs 4 threads)
    let mut cfg_1t = cfg_crn.clone();
    cfg_1t.n_threads = 1;
    let sim_1t = run_microsim(&model, &cfg_1t).expect("microsim 1t");
    for d in 0..2 {
        assert!((sim_1t.strategies[d].mean_cost - sim_crn.strategies[d].mean_cost).abs() < 1e-10);
        assert!((sim_1t.strategies[d].mean_qaly - sim_crn.strategies[d].mean_qaly).abs() < 1e-12);
    }

    // 3. CRN variance reduction vs independent draws
    let mut cfg_indep = cfg_crn.clone();
    cfg_indep.use_crn = false;
    let sim_indep = run_microsim(&model, &cfg_indep).expect("microsim indep");
    assert!(
        sim_crn.incremental_vs_reference[0].mcse_delta_qaly
            < sim_indep.incremental_vs_reference[0].mcse_delta_qaly
    );

    // 4. Tunnel adjustment & patient risk heterogeneity
    let mut cfg_tunnel = MicrosimConfig::new(4_000, 99).unwrap();
    cfg_tunnel.tunnel_adjustments.push(TunnelAdjustment {
        state_index: 0,
        hazard_multiplier_per_cycle: 1.15,
        max_tunnel_cycles: 5,
    });
    cfg_tunnel.patient_baselines = Some(
        (0..4_000)
            .map(|i| PatientBaseline {
                initial_age: 60.0 + (i % 10) as f64,
                risk_multiplier: 1.25,
                initial_state: Some(0),
            })
            .collect(),
    );
    let sim_tunnel = run_microsim(&model, &cfg_tunnel).expect("microsim tunnel");
    // Higher risk & older baseline lowers life-years vs baseline cohort
    assert!(sim_tunnel.strategies[0].mean_life_years < cohort[0].life_years);
}

#[test]
fn correlated_psa_spearman_recovery_and_thread_determinism() {
    let mut corr_mat = Matrix::identity(5);
    corr_mat.set(0, 1, 0.70).unwrap();
    corr_mat.set(1, 0, 0.70).unwrap();

    let cfg = PsaConfig {
        n_draws: 15_000,
        seed: 20261228,
        n_threads: 4,
        parameters: vec![
            ParameterSpec {
                name: String::from("drug_cost"),
                distribution: Distribution::gamma_from_mean_se(10_000.0, 2_000.0).unwrap(),
            },
            ParameterSpec {
                name: String::from("hr_prog"),
                distribution: Distribution::lognormal_from_mean_se(0.75, 0.10).unwrap(),
            },
            ParameterSpec {
                name: String::from("p_stay"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("p_prog"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("p_dead"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
        ],
        dirichlet_blocks: vec![DirichletBlock {
            alphas: vec![70.0, 20.0, 10.0],
            param_indices: vec![2, 3, 4],
        }],
        correlation: Some(CorrelationMatrix {
            matrix: corr_mat,
            correlation_type: CorrelationType::Spearman,
        }),
    };

    let draws_4t = generate_correlated_parameters(&cfg).expect("4t params");
    let mut cfg_1t = cfg.clone();
    cfg_1t.n_threads = 1;
    let draws_1t = generate_correlated_parameters(&cfg_1t).expect("1t params");
    // Exact bit-for-bit determinism across thread counts
    assert_eq!(draws_4t.as_slice(), draws_1t.as_slice());

    // Check marginal means, Dirichlet simplex, and empirical rank correlation
    let n = draws_4t.nrows();
    let mut cost_acc = WelfordAccumulator::new();
    let mut hr_acc = WelfordAccumulator::new();
    let mut dir0_acc = WelfordAccumulator::new();
    let mut x_vec = Vec::with_capacity(n);
    let mut y_vec = Vec::with_capacity(n);
    for i in 0..n {
        let r = draws_4t.row(i).unwrap();
        cost_acc.push(r[0]).unwrap();
        hr_acc.push(r[1]).unwrap();
        dir0_acc.push(r[2]).unwrap();
        assert!((r[2] + r[3] + r[4] - 1.0).abs() < 1e-14);
        x_vec.push(r[0]);
        y_vec.push(r[1]);
    }
    assert!((cost_acc.mean().unwrap() - 10_000.0).abs() < 100.0);
    assert!((hr_acc.mean().unwrap() - 0.75).abs() < 0.01);
    assert!((dir0_acc.mean().unwrap() - 0.70).abs() < 0.005);

    // Compute empirical Spearman correlation between col 0 and col 1
    let ranks = |v: &[f64]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        for (rank, &pos) in idx.iter().enumerate() {
            r[pos] = rank as f64;
        }
        r
    };
    let rx = ranks(&x_vec);
    let ry = ranks(&y_vec);
    let mut cov = CovarianceAccumulator::new();
    for i in 0..n {
        cov.push(rx[i], ry[i]).unwrap();
    }
    let emp_rho = cov.correlation().unwrap();
    assert!(
        (emp_rho - 0.70).abs() < 0.02,
        "empirical Spearman rho={emp_rho}, expected 0.70"
    );
}

#[test]
fn cea_frontier_dominance_ceac_ceaf_and_quadrants() {
    assert_eq!(classify_quadrant(100.0, 1.0), PlaneQuadrant::NorthEast);
    assert_eq!(classify_quadrant(-50.0, 1.0), PlaneQuadrant::SouthEast);
    assert_eq!(classify_quadrant(50.0, -1.0), PlaneQuadrant::NorthWest);
    assert_eq!(classify_quadrant(-50.0, -1.0), PlaneQuadrant::SouthWest);
    assert_eq!(classify_quadrant(0.0, 0.0), PlaneQuadrant::Origin);

    // Classic 5-strategy frontier with strict dominance (S1) and extended dominance (S2)
    let summaries = vec![
        StrategySummary {
            strategy_index: 0,
            strategy_name: String::from("SoC"),
            expected_cost: 10_000.0,
            expected_qaly: 5.0,
        },
        StrategySummary {
            strategy_index: 1,
            strategy_name: String::from("StrictDom"),
            expected_cost: 20_000.0,
            expected_qaly: 4.8,
        },
        StrategySummary {
            strategy_index: 2,
            strategy_name: String::from("ExtDom"),
            expected_cost: 28_000.0,
            expected_qaly: 5.2, // slope from SoC = 90k/QALY, worse than S3's 50k/QALY!
        },
        StrategySummary {
            strategy_index: 3,
            strategy_name: String::from("DrugA"),
            expected_cost: 35_000.0,
            expected_qaly: 5.5, // slope from SoC = 25k / 0.5 = 50k/QALY
        },
        StrategySummary {
            strategy_index: 4,
            strategy_name: String::from("DrugB"),
            expected_cost: 85_000.0,
            expected_qaly: 6.0, // slope from DrugA = 50k / 0.5 = 100k/QALY
        },
    ];

    let frontier = compute_frontier(&summaries).expect("frontier");
    assert_eq!(frontier.frontier_indices, vec![0, 3, 4]);

    let find_row = |idx: usize| {
        frontier
            .rows
            .iter()
            .find(|r| r.strategy_index == idx)
            .unwrap()
    };
    assert_eq!(find_row(0).status, DominanceStatus::Undominated);
    assert_eq!(find_row(0).icer, None);
    assert_eq!(find_row(1).status, DominanceStatus::StrictlyDominated);
    assert_eq!(find_row(2).status, DominanceStatus::ExtendedlyDominated);
    assert_eq!(find_row(3).status, DominanceStatus::Undominated);
    assert!((find_row(3).icer.unwrap() - 50_000.0).abs() < 1e-10);
    assert_eq!(find_row(3).comparator_index, Some(0));
    assert_eq!(find_row(4).status, DominanceStatus::Undominated);
    assert!((find_row(4).icer.unwrap() - 100_000.0).abs() < 1e-10);
    assert_eq!(find_row(4).comparator_index, Some(3));
}

#[test]
fn exact_gaussian_evpi_and_sob2014_evppi_across_all_metamodels() {
    // Analytical benchmark:
    // 2 strategies: Strategy 0 has NMB_0 = 0 (C_0 = 0, E_0 = 0).
    // Strategy 1 has INMB(lambda=100k) = mu + a * theta_0 + b * theta_1 + c * theta_2
    // where theta_0, theta_1, theta_2 ~ iid N(0, 1).
    // Exact EVPI(lambda=100k)  = sigma_tot * phi(mu/sigma_tot) - |mu| * Phi(-|mu|/sigma_tot)
    // Exact EVPPI(theta_0)     = |a| * phi(mu/|a|) - |mu| * Phi(-|mu|/|a|)
    // Exact EVPPI(theta_2=noise, c=0) = 0!
    let n = 8_000;
    let wtp = 100_000.0;
    let mu: f64 = 1_500.0;
    let a: f64 = 4_000.0;
    let b: f64 = 3_000.0;
    let sigma_tot = (a * a + b * b).sqrt(); // 5_000.0

    let exact_normal_voi = |m: f64, s: f64| -> f64 {
        let z = m.abs() / s;
        s * normal_pdf(z) - m.abs() * normal_cdf(-z).unwrap()
    };
    let true_evpi = exact_normal_voi(mu, sigma_tot);
    let true_evppi_0 = exact_normal_voi(mu, a);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
    let mut costs = vec![0.0; n * 2];
    let mut qalys = vec![0.0; n * 2];
    let mut params = vec![0.0; n * 3];

    for i in 0..n {
        let t0 = rng.next_standard_normal();
        let t1 = rng.next_standard_normal();
        let t2 = rng.next_standard_normal(); // pure noise parameter
        let inmb = mu + a * t0 + b * t1;
        // Realize INMB at wtp=100k via E_1 = inmb / wtp, C_1 = 0
        qalys[i * 2 + 1] = inmb / wtp;
        costs[i * 2 + 1] = 0.0;
        params[i * 3] = t0;
        params[i * 3 + 1] = t1;
        params[i * 3 + 2] = t2;
    }

    let draws = PsaDraws::from_matched_draws(
        vec![String::from("Ref"), String::from("Trt")],
        vec![
            String::from("theta_0"),
            String::from("theta_1"),
            String::from("noise"),
        ],
        Matrix::from_vec(n, 2, costs).unwrap(),
        Matrix::from_vec(n, 2, qalys).unwrap(),
        Matrix::from_vec(n, 3, params).unwrap(),
    )
    .unwrap();

    // Verify NMB & CEAC/CEAF invariants
    let nmb_summary = compute_nmb(&draws, wtp, 0).unwrap();
    assert!((nmb_summary[1].mean_inmb - mu).abs() < 200.0);
    assert!(compute_nmb(&draws, 0.0, 0).unwrap()[0].mean_nhb.is_none());

    let ceac = compute_ceac_ceaf(&draws, &[0.0, wtp]).unwrap();
    for pt in &ceac.points {
        assert!((pt.ceac_probs.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!((pt.ceaf_prob - pt.ceac_probs[pt.optimal_strategy]).abs() < 1e-15);
    }

    // 1. Exact EVPI + population EVPI
    let pop = PopulationVoiConfig {
        annual_incidence: vec![10_000.0],
        horizon_years: 5,
        discount_rate: 0.03,
    };
    let evpi_res = compute_evpi(&draws, &[wtp], Some(&pop)).unwrap();
    let est_evpi = evpi_res.points[0].evpi;
    assert!(
        (est_evpi - true_evpi).abs() < 4.0 * evpi_res.points[0].mcse,
        "EVPI={est_evpi:.2}, true={true_evpi:.2}, mcse={:.2}",
        evpi_res.points[0].mcse
    );
    assert!(
        (evpi_res.points[0].population_evpi.unwrap()
            - est_evpi * pop.effective_population().unwrap())
        .abs()
            < 1e-6
    );

    // 2. EVPPI - Polynomial QR (with bootstrap SE and 5-fold CV)
    let evppi_poly = compute_evppi(
        &draws,
        &[wtp],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::Polynomial { degree: 3 },
            use_incremental_nmb: true,
            bootstrap_replicates: 100,
            cv_folds: 5,
            seed: 42,
            population: Some(pop.clone()),
        },
    )
    .unwrap();
    let pt_poly = &evppi_poly.points[0];
    assert!(
        (pt_poly.evppi - true_evppi_0).abs() < 150.0,
        "Poly EVPPI={:.2}, true={true_evppi_0:.2}",
        pt_poly.evppi
    );
    assert!(pt_poly.evppi <= pt_poly.evpi + 1e-6);
    assert!(pt_poly.standard_error.unwrap() > 0.0);
    assert!((pt_poly.cv_evppi.unwrap() - true_evppi_0).abs() < 150.0);

    // 3. EVPPI - GAM Natural Cubic Spline with auto GCV
    let evppi_gam = compute_evppi(
        &draws,
        &[wtp],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::GamSpline {
                n_knots: 10,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: false,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 50,
            cv_folds: 5,
            seed: 42,
            population: None,
        },
    )
    .unwrap();
    let pt_gam = &evppi_gam.points[0];
    assert!(
        (pt_gam.evppi - true_evppi_0).abs() < 150.0,
        "GAM EVPPI={:.2}, true={true_evppi_0:.2}",
        pt_gam.evppi
    );
    assert!(pt_gam.diagnostics[0].r_squared > 0.55);

    // 4. EVPPI - Gaussian Process inducing-point SoR (2 parameters with full signal -> ~= EVPI)
    let evppi_gp = compute_evppi(
        &draws,
        &[wtp],
        &EvppiConfig {
            parameter_indices: vec![0, 1],
            method: EvppiMethod::GaussianProcess {
                n_inducing: 60,
                length_scale: None,
                nugget: None,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 30,
            cv_folds: 0,
            seed: 42,
            population: None,
        },
    )
    .unwrap();
    let pt_gp = &evppi_gp.points[0];
    assert!(
        (pt_gp.evppi - est_evpi).abs() < 20.0,
        "GP full-signal EVPPI={:.2}, EVPI={est_evpi:.2}",
        pt_gp.evppi
    );

    // 5. Noise parameter EVPPI near 0
    let evppi_noise = compute_evppi(
        &draws,
        &[wtp],
        &EvppiConfig {
            parameter_indices: vec![2],
            method: EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: false,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 5,
            seed: 42,
            population: None,
        },
    )
    .unwrap();
    assert!(
        evppi_noise.points[0].evppi < 30.0,
        "Noise EVPPI should be near zero, got {:.2}",
        evppi_noise.points[0].evppi
    );
}

#[test]
fn end_to_end_psa_pipeline_and_io_with_real_cms_cdc_if_present() {
    // End-to-end run_psa -> compute_ceac_ceaf -> compute_evpi -> compute_evppi
    let psa_cfg = PsaConfig {
        n_draws: 500,
        seed: 2026,
        n_threads: 4,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr_trt"),
                distribution: Distribution::lognormal_from_mean_se(0.74, 0.08).unwrap(),
            },
            ParameterSpec {
                name: String::from("drug_cost"),
                distribution: Distribution::gamma_from_mean_se(9_500.0, 1_500.0).unwrap(),
            },
        ],
        dirichlet_blocks: Vec::new(),
        correlation: None,
    };

    let psa = run_psa(&psa_cfg, |theta| {
        Ok(build_five_state_oncology_model(theta[0], theta[1]))
    })
    .expect("run_psa");
    assert_eq!(psa.n_draws(), 500);
    assert_eq!(psa.n_strategies(), 2);

    let wtps = [0.0, 50_000.0, 100_000.0, 150_000.0];
    let ceac = compute_ceac_ceaf(&psa, &wtps).unwrap();
    let evpi = compute_evpi(&psa, &wtps, None).unwrap();
    let evppi = compute_evppi(
        &psa,
        &wtps,
        &EvppiConfig {
            parameter_indices: vec![0, 1],
            method: EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 1.0,
                auto_gcv: false,
                include_interactions: true,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 99,
            population: None,
        },
    )
    .unwrap();
    assert_eq!(ceac.points.len(), 4);
    assert_eq!(evpi.points.len(), 4);
    assert_eq!(evppi.points.len(), 4);

    // CSV streaming + typed column access + JSON round-trip
    let csv_str = "\u{feff}id,label,cost,note\n1,\"Drug, A\",1234.5,\n2,Drug B,5678.25,NA\n";
    let tbl = CsvTable::parse_csv(csv_str).unwrap();
    assert_eq!(tbl.column_i64("id").unwrap(), vec![1, 2]);
    assert_eq!(tbl.column_str("label").unwrap(), vec!["Drug, A", "Drug B"]);
    assert_eq!(tbl.column_f64("cost").unwrap(), vec![1234.5, 5678.25]);
    assert_eq!(tbl.column_f64_opt("note").unwrap(), vec![None, None]);

    let mut reader = CsvReader::from_reader(csv_str.as_bytes()).unwrap();
    assert_eq!(reader.headers(), &["id", "label", "cost", "note"]);
    assert_eq!(
        reader.next_row().unwrap().unwrap(),
        vec!["1", "Drug, A", "1234.5", ""]
    );
    assert!(reader.next_row().unwrap().is_some());
    assert!(reader.next_row().unwrap().is_none());

    let json = JsonValue::Object(vec![
        (
            String::from("evpi_100k"),
            JsonValue::Number(evpi.points[2].evpi),
        ),
        (String::from("wtps"), JsonValue::from_f64_slice(&wtps)),
    ]);
    assert!(json.to_json_string().contains("\"evpi_100k\":"));

    // If real CDC USALEEP CSV is present in REAL_DATA_DIR, verify streaming parse & calibration
    if let Ok(dir) = std::env::var("REAL_DATA_DIR") {
        let usaleep_path = Path::new(&dir).join("cdc_usaleep_real.csv");
        if usaleep_path.exists() {
            let mut r = CsvReader::from_file(&usaleep_path).expect("open cdc_usaleep_real.csv");
            let le_idx = r.column_index("le_birth_yr").expect("le_birth_yr col");
            let mut acc = WelfordAccumulator::new();
            while let Some(row) = r.next_row().expect("read row") {
                if let Ok(v) = row[le_idx].trim().parse::<f64>() {
                    if v.is_finite() {
                        acc.push(v).unwrap();
                    }
                }
            }
            assert!(acc.count() > 10_000);
            let mean_e0 = acc.mean().unwrap();
            assert!((60.0..=90.0).contains(&mean_e0));
            let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
                target_life_expectancy: mean_e0,
                alpha: 0.0005,
                gamma: 0.085,
                max_age: 120.0,
                tol: 1e-13,
            })
            .unwrap();
            assert!((gm.life_expectancy_at_birth(120.0).unwrap() - mean_e0).abs() < 1e-10);
        }

        // Also verify real CMS Medicaid SDUD and CMS HRRP streaming parse when present
        let sdud_path = Path::new(&dir).join("cms_medicaid_sdud_real.csv");
        if sdud_path.exists() {
            let mut r = CsvReader::from_file(&sdud_path).expect("open cms_medicaid_sdud_real.csv");
            let rx_idx = r.column_index("prescriptions").expect("prescriptions col");
            let amt_idx = r
                .column_index("total_amount_reimbursed")
                .expect("total_amount_reimbursed col");
            let mut cost_per_rx = WelfordAccumulator::new();
            while let Some(row) = r.next_row().expect("read sdud row") {
                if let (Ok(rx), Ok(amt)) = (
                    row[rx_idx].trim().parse::<f64>(),
                    row[amt_idx].trim().parse::<f64>(),
                ) {
                    if rx > 0.0 && amt > 0.0 && rx.is_finite() && amt.is_finite() {
                        cost_per_rx.push(amt / rx).unwrap();
                    }
                }
            }
            assert!(cost_per_rx.count() > 1_000);
            assert!(cost_per_rx.mean().unwrap() > 1.0);
        }

        let hrrp_path = Path::new(&dir).join("cms_hrrp_real.csv");
        if hrrp_path.exists() {
            let mut r = CsvReader::from_file(&hrrp_path).expect("open cms_hrrp_real.csv");
            let stays_idx = r
                .column_index("tot_epsd_stay_cnt")
                .expect("tot_epsd_stay_cnt col");
            let alowd_idx = r.column_index("tot_alowd_amt").expect("tot_alowd_amt col");
            let mut per_stay = WelfordAccumulator::new();
            while let Some(row) = r.next_row().expect("read hrrp row") {
                if let (Ok(stays), Ok(alowd)) = (
                    row[stays_idx].trim().parse::<f64>(),
                    row[alowd_idx].trim().parse::<f64>(),
                ) {
                    if stays > 0.0 && alowd > 0.0 && stays.is_finite() && alowd.is_finite() {
                        per_stay.push(alowd / stays).unwrap();
                    }
                }
            }
            assert!(per_stay.count() > 1_000);
            assert!(per_stay.mean().unwrap() > 100.0);
        }
    }
}

#[test]
fn sparse_csr_ols_sandwich_cluster_bfgs_rk45_and_bvn_precision() {
    // 1. CSR sparse matrix matches dense Matrix on matvec & vec_matmul
    let dense = Matrix::from_vec(
        4,
        4,
        vec![
            0.70, 0.20, 0.00, 0.10, 0.00, 0.65, 0.25, 0.10, 0.10, 0.00, 0.60, 0.30, 0.00, 0.00,
            0.00, 1.00,
        ],
    )
    .unwrap();
    let csr_dense = CsrMatrix::from_dense(&dense, 0.0);
    let csr_trip = CsrMatrix::from_triplets(
        4,
        4,
        &[
            (0, 0, 0.50),
            (0, 0, 0.20), // duplicate coordinate summed
            (0, 1, 0.20),
            (0, 3, 0.10),
            (1, 1, 0.65),
            (1, 2, 0.25),
            (1, 3, 0.10),
            (2, 0, 0.10),
            (2, 2, 0.60),
            (2, 3, 0.30),
            (3, 3, 1.00),
        ],
    )
    .unwrap();
    assert_eq!(csr_dense.nnz(), 10);
    assert_eq!(csr_trip.nnz(), 10);
    let v = vec![0.4, 0.3, 0.2, 0.1];
    let mv_dense = dense.matvec(&v).unwrap();
    let mv_csr = csr_trip.matvec(&v).unwrap();
    let vm_dense = dense.vec_matmul(&v).unwrap();
    let vm_csr = csr_dense.vec_matmul(&v).unwrap();
    for i in 0..4 {
        assert!((mv_dense[i] - mv_csr[i]).abs() < 1e-14);
        assert!((vm_dense[i] - vm_csr[i]).abs() < 1e-14);
    }

    // 2. OLS analytic, HC0/HC1/HC2/HC3 sandwich, and cluster-robust inference
    let n = 40usize;
    let mut x_data = Vec::with_capacity(n * 2);
    let mut y_data = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(314159);
    for i in 0..n {
        let xi = (i as f64) * 0.25;
        let eps = (0.5 + 0.2 * xi) * rng.next_standard_normal();
        x_data.push(1.0);
        x_data.push(xi);
        y_data.push(2.0 + 1.5 * xi + eps);
        clusters.push(i / 4); // 10 clusters of size 4
    }
    let x_mat = Matrix::from_vec(n, 2, x_data).unwrap();
    let inf_cl = ols_inference(&x_mat, &y_data, SandwichType::Classical).unwrap();
    let inf_hc0 = ols_inference(&x_mat, &y_data, SandwichType::Hc0).unwrap();
    let inf_hc1 = ols_inference(&x_mat, &y_data, SandwichType::Hc1).unwrap();
    let inf_hc2 = ols_inference(&x_mat, &y_data, SandwichType::Hc2).unwrap();
    let inf_hc3 = ols_inference(&x_mat, &y_data, SandwichType::Hc3).unwrap();
    let inf_clu = ols_cluster_inference(&x_mat, &y_data, &clusters).unwrap();

    // HC1 SE == sqrt(n / (n - r)) * HC0 SE identically
    let hc1_ratio = ((n as f64) / ((n - 2) as f64)).sqrt();
    for j in 0..2 {
        assert!(
            (inf_hc1.standard_errors[j] - hc1_ratio * inf_hc0.standard_errors[j]).abs() < 1e-13
        );
        // HC3 >= HC2 >= HC0 for positive leverages
        assert!(inf_hc3.standard_errors[j] >= inf_hc2.standard_errors[j] - 1e-14);
        assert!(inf_hc2.standard_errors[j] >= inf_hc0.standard_errors[j] - 1e-14);
        assert!(inf_cl.p_values[j] >= 0.0 && inf_cl.p_values[j] <= 1.0);
        assert!(inf_clu.p_values[j] >= 0.0 && inf_clu.p_values[j] <= 1.0);
    }
    assert_eq!(inf_clu.inference_df, 9.0);
    assert!(inf_cl.f_statistic.unwrap() > 10.0);
    assert!(inf_cl.f_p_value.unwrap() < 0.01);

    // 3. Newton-Raphson 1D & BFGS Rosenbrock minimization
    let root = newton_raphson_1d(0.0, 2.0, 1e-14, 50, |x| (x * x - 2.0, 2.0 * x)).unwrap();
    assert!((root - 2.0_f64.sqrt()).abs() < 1e-14);

    let bfgs = bfgs_minimize(&[-1.2, 1.0], 1e-10, 500, |x| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        let f = a * a + 100.0 * b * b;
        let gx0 = -2.0 * a - 400.0 * x[0] * b;
        let gx1 = 200.0 * b;
        Ok((f, vec![gx0, gx1]))
    })
    .unwrap();
    assert!((bfgs.minimizer[0] - 1.0).abs() < 1e-8);
    assert!((bfgs.minimizer[1] - 1.0).abs() < 1e-8);
    assert!(bfgs.objective < 1e-16);

    // 4. Dormand-Prince RK45 & continuous-time inhomogeneous Gompertz-Makeham cohort vs Simpson
    let rk_exp = dormand_prince_rk45(0.0, 2.0, &[1.0], 1e-13, 1e-14, |_t, y, dy| {
        dy[0] = -0.35 * y[0];
        Ok(())
    })
    .unwrap();
    assert!((rk_exp.y_end[0] - (-0.7_f64).exp()).abs() < 1e-12);

    let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: 78.7,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1e-13,
    })
    .unwrap();
    let start_age = 60.0;
    let horizon = 20.0;
    let state_costs = [5_000.0, 15_000.0, 0.0];
    let state_utils = [0.85, 0.60, 0.0];
    let (_s_end, rk_cost, rk_qaly) = integrate_continuous_cohort_rk45(
        &[1.0, 0.0, 0.0],
        horizon,
        &state_costs,
        &state_utils,
        0.03,
        0.03,
        |t, q| {
            let mu = gm.hazard_at_age(start_age + t)?;
            let h01 = 0.08;
            let h02 = 0.01 + mu;
            let h12 = 0.12 + mu;
            q.set(0, 0, -(h01 + h02))?;
            q.set(0, 1, h01)?;
            q.set(0, 2, h02)?;
            q.set(1, 0, 0.0)?;
            q.set(1, 1, -h12)?;
            q.set(1, 2, h12)?;
            q.set(2, 0, 0.0)?;
            q.set(2, 1, 0.0)?;
            q.set(2, 2, 0.0)?;
            Ok(())
        },
    )
    .unwrap();

    // Compare discrete ContinuousGenerator + Simpson at dt = 0.5 yr against RK45 oracle
    let n_cycles = 40;
    let dt = 0.5;
    let mut gens = Vec::with_capacity(n_cycles);
    for _ in 0..n_cycles {
        let mut q = Matrix::zeros(3, 3);
        q.set(0, 0, -(0.08 + 0.01)).unwrap();
        q.set(0, 1, 0.08).unwrap();
        q.set(0, 2, 0.01).unwrap();
        q.set(1, 1, -0.12).unwrap();
        q.set(1, 2, 0.12).unwrap();
        gens.push(q);
    }
    let simpson_model = MarkovModel {
        state_names: vec![
            String::from("Stable"),
            String::from("Progressed"),
            String::from("Dead"),
        ],
        dead_state: Some(2),
        initial_state: vec![1.0, 0.0, 0.0],
        n_cycles,
        cycle_length: dt,
        start_age,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::Simpson,
        discount_method: DiscountMethod::Continuous,
        background_mortality: MortalityModel::GompertzMakeham(gm),
        strategies: vec![StrategySpec {
            name: String::from("Continuous"),
            transitions: TransitionSource::ContinuousGenerator { generators: gens },
            payoffs: StatePayoffs {
                state_costs: vec![state_costs.to_vec()],
                state_utilities: vec![state_utils.to_vec()],
                initial_costs: None,
                transition_costs: None,
                transition_utilities: None,
            },
        }],
    };
    let simp_res = run_cohort(&simpson_model, 0).unwrap();
    assert!(
        (simp_res.total_qaly - rk_qaly).abs() < 5e-4,
        "Simpson QALY={} vs RK45 QALY={rk_qaly}",
        simp_res.total_qaly
    );
    assert!(
        (simp_res.total_cost - rk_cost).abs() < 10.0,
        "Simpson Cost={} vs RK45 Cost={rk_cost}",
        simp_res.total_cost
    );

    // 5. Bivariate normal CDF verified against exact analytic & high-resolution quadrature
    assert!((bivariate_normal_cdf(0.0, 0.0, 0.0).unwrap() - 0.25).abs() < 1e-15);
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, 0.5).unwrap() - (0.25 + 0.5_f64.asin() / (2.0 * PI))).abs()
            < 1e-14
    );
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, -0.5).unwrap() - (0.25 + (-0.5_f64).asin() / (2.0 * PI)))
            .abs()
            < 1e-14
    );
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, 0.96).unwrap() - (0.25 + 0.96_f64.asin() / (2.0 * PI)))
            .abs()
            < 1e-13
    );
    assert!(
        (bivariate_normal_cdf(0.0, 0.0, -0.96).unwrap() - (0.25 + (-0.96_f64).asin() / (2.0 * PI)))
            .abs()
            < 1e-13
    );

    // Verify off-origin bivariate normal CDF (including |rho| >= 0.925) via high-resolution
    // composite Simpson 1D integral:
    // Phi_2(x, y; rho) = integral_{-14}^{x} phi(z) * Phi((y - rho*z) / sqrt(1 - rho^2)) dz
    let bvn_ref = |x: f64, y: f64, rho: f64| -> f64 {
        let a = -14.0_f64;
        let b = x;
        if b <= a {
            return 0.0;
        }
        let steps = 20_000usize;
        let h = (b - a) / (steps as f64);
        let denom = (1.0 - rho * rho).sqrt();
        let f = |z: f64| normal_pdf(z) * normal_cdf((y - rho * z) / denom).unwrap();
        let mut s = f(a) + f(b);
        for k in 1..steps {
            let z = a + (k as f64) * h;
            s += if k % 2 == 1 { 4.0 * f(z) } else { 2.0 * f(z) };
        }
        s * h / 3.0
    };
    for &(x, y, rho) in &[
        (0.7, -0.4, 0.6),
        (-1.2, 0.8, -0.75),
        (1.0, 0.5, 0.96),
        (1.0, 0.5, -0.96),
        (-1.0, 0.5, -0.96),
        (0.3, 0.35, 0.99),
        (-0.8, -0.6, 0.95),
    ] {
        let got = bivariate_normal_cdf(x, y, rho).unwrap();
        let exp = bvn_ref(x, y, rho);
        assert!(
            (got - exp).abs() < 1e-12,
            "bvn({x}, {y}, {rho}): got={got:.15}, ref={exp:.15}, diff={:.3e}",
            (got - exp).abs()
        );
    }

    // 6. F inv-CDF, Uniform, and Triangular CDF / inv-CDF round-trips
    for &(d1, d2) in &[(1.0, 5.0), (5.0, 12.0), (20.0, 40.0)] {
        for &u in &[0.05, 0.5, 0.95] {
            let q = f_inv_cdf(u, d1, d2).unwrap();
            let p = f_cdf(q, d1, d2).unwrap();
            assert!((p - u).abs() < 1e-12);
        }
    }
    let unif = Distribution::Uniform {
        low: 2.0,
        high: 6.0,
    };
    assert!((unif.mean().unwrap() - 4.0).abs() < 1e-15);
    assert!((unif.cdf(unif.inv_cdf(0.37).unwrap()).unwrap() - 0.37).abs() < 1e-15);

    let tri = Distribution::Triangular {
        low: 1.0,
        mode: 3.0,
        high: 9.0,
    };
    assert!((tri.mean().unwrap() - 13.0 / 3.0).abs() < 1e-15);
    for &u in &[0.05, 0.25, 0.6, 0.95] {
        let q = tri.inv_cdf(u).unwrap();
        assert!((tri.cdf(q).unwrap() - u).abs() < 1e-14);
    }

    // 7. EVPPI INMB vs direct NMB exact equivalence for Polynomial QR and fixed-penalty GAM,
    //    plus constant-covariate and Simpson T=1 / T=3 edge cases.
    let mut r_ev = Xoshiro256PlusPlus::seed_from_u64(9001);
    let n_ev = 500;
    let mut c_ev = vec![0.0; n_ev * 3];
    let mut e_ev = vec![0.0; n_ev * 3];
    let mut p_ev = vec![0.0; n_ev * 2];
    for i in 0..n_ev {
        let t0 = r_ev.next_standard_normal();
        p_ev[i * 2] = t0;
        p_ev[i * 2 + 1] = 42.0; // constant column
        let base_c = 10_000.0 + 500.0 * t0 + 200.0 * r_ev.next_standard_normal();
        let base_e = 5.0 + 0.1 * t0;
        c_ev[i * 3] = base_c;
        e_ev[i * 3] = base_e;
        c_ev[i * 3 + 1] = base_c + 4_000.0 + 1_200.0 * t0;
        e_ev[i * 3 + 1] = base_e + 0.08 + 0.03 * t0;
        c_ev[i * 3 + 2] = base_c + 9_000.0 - 800.0 * t0;
        e_ev[i * 3 + 2] = base_e + 0.12 + 0.04 * t0;
    }
    let ev_draws = PsaDraws::from_matched_draws(
        vec![String::from("S0"), String::from("S1"), String::from("S2")],
        vec![String::from("theta_0"), String::from("const_param")],
        Matrix::from_vec(n_ev, 3, c_ev).unwrap(),
        Matrix::from_vec(n_ev, 3, e_ev).unwrap(),
        Matrix::from_vec(n_ev, 2, p_ev).unwrap(),
    )
    .unwrap();

    let poly_inmb = compute_evppi(
        &ev_draws,
        &[50_000.0, 100_000.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::Polynomial { degree: 3 },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        },
    )
    .unwrap();
    let poly_direct = compute_evppi(
        &ev_draws,
        &[50_000.0, 100_000.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::Polynomial { degree: 3 },
            use_incremental_nmb: false,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        },
    )
    .unwrap();
    for k in 0..2 {
        assert!((poly_inmb.points[k].evppi - poly_direct.points[k].evppi).abs() < 1e-10);
    }

    let gam_inmb = compute_evppi(
        &ev_draws,
        &[50_000.0, 100_000.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 2.0,
                auto_gcv: false,
                include_interactions: false,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        },
    )
    .unwrap();
    let gam_direct = compute_evppi(
        &ev_draws,
        &[50_000.0, 100_000.0],
        &EvppiConfig {
            parameter_indices: vec![0],
            method: EvppiMethod::GamSpline {
                n_knots: 8,
                penalty: 2.0,
                auto_gcv: false,
                include_interactions: false,
            },
            use_incremental_nmb: false,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: 1,
            population: None,
        },
    )
    .unwrap();
    for k in 0..2 {
        assert!((gam_inmb.points[k].evppi - gam_direct.points[k].evppi).abs() < 1e-10);
    }

    // Constant-only covariate subset returns exact 0 EVPPI
    let const_evppi = compute_evppi(
        &ev_draws,
        &[100_000.0],
        &EvppiConfig {
            parameter_indices: vec![1],
            method: EvppiMethod::Polynomial { degree: 2 },
            use_incremental_nmb: true,
            bootstrap_replicates: 10,
            cv_folds: 3,
            seed: 1,
            population: None,
        },
    )
    .unwrap();
    assert_eq!(const_evppi.points[0].evppi, 0.0);

    // Simpson T=1 and T=3 edge cases
    let s1 = run_cohort(
        &build_two_state_analytic_model(
            0.05,
            1,
            1.0,
            0.03,
            CycleCorrection::Simpson,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    let h1 = run_cohort(
        &build_two_state_analytic_model(
            0.05,
            1,
            1.0,
            0.03,
            CycleCorrection::HalfCycle,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    assert!((s1.total_qaly - h1.total_qaly).abs() < 1e-15);

    let s3 = run_cohort(
        &build_two_state_analytic_model(
            0.05,
            3,
            1.0,
            0.03,
            CycleCorrection::Simpson,
            DiscountMethod::Continuous,
        ),
        0,
    )
    .unwrap();
    let lam = 0.05 + 0.03_f64.ln_1p();
    let exact_3 = (1.0 - (-lam * 3.0).exp()) / lam;
    let simp38_exact =
        (3.0 / 8.0) * (1.0 + 3.0 * (-lam).exp() + 3.0 * (-2.0 * lam).exp() + (-3.0 * lam).exp());
    assert!((s3.total_qaly - simp38_exact).abs() < 1e-15);
    // Theoretical Simpson 3/8 truncation error on [0, 3] is ~(3/80) * lam^4 ~= 1.35e-6
    assert!((s3.total_qaly - exact_3).abs() < 2e-6);
}

#[test]
fn workspace_equivalence_in_place_psa_and_multithread_voi_determinism() {
    use markovcea_core::{
        compute_ceac_ceaf_with_threads, compute_evpi_with_threads, compute_evppi_with_threads,
        evaluate_all_strategies_totals_with_workspace, run_psa_in_place, CohortWorkspace,
    };

    // 1. CohortWorkspace matches run_all_strategies to < 1e-12 across all quadrature x discount modes
    let base_model = build_five_state_oncology_model(0.72, 9_500.0);
    let mut ws = CohortWorkspace::new();
    let mut costs_out = [0.0; 2];
    let mut qalys_out = [0.0; 2];

    for &corr in &[
        CycleCorrection::None,
        CycleCorrection::HalfCycle,
        CycleCorrection::LifeTable,
        CycleCorrection::Simpson,
    ] {
        for &disc in &[
            DiscountMethod::DiscreteStart,
            DiscountMethod::DiscreteMid,
            DiscountMethod::DiscreteEnd,
            DiscountMethod::Continuous,
        ] {
            let mut m = base_model.clone();
            m.cycle_correction = corr;
            m.discount_method = disc;
            let ref_res = run_all_strategies(&m).unwrap();
            evaluate_all_strategies_totals_with_workspace(
                &m,
                &mut ws,
                &mut costs_out,
                &mut qalys_out,
            )
            .unwrap();
            for d in 0..2 {
                assert!(
                    (costs_out[d] - ref_res[d].total_cost).abs() < 1e-10,
                    "corr={corr:?}, disc={disc:?}, d={d}: ws={} vs ref={}",
                    costs_out[d],
                    ref_res[d].total_cost
                );
                assert!(
                    (qalys_out[d] - ref_res[d].total_qaly).abs() < 1e-13,
                    "corr={corr:?}, disc={disc:?}, d={d}: ws={} vs ref={}",
                    qalys_out[d],
                    ref_res[d].total_qaly
                );
            }
        }
    }

    // 2. run_psa_in_place matches run_psa identically across 1 and 4 threads
    let psa_cfg = PsaConfig {
        n_draws: 1_000,
        seed: 202603,
        n_threads: 4,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr_trt"),
                distribution: Distribution::lognormal_from_mean_se(0.74, 0.08).unwrap(),
            },
            ParameterSpec {
                name: String::from("drug_cost"),
                distribution: Distribution::gamma_from_mean_se(9_500.0, 1_500.0).unwrap(),
            },
        ],
        dirichlet_blocks: Vec::new(),
        correlation: None,
    };

    let psa_ref = run_psa(&psa_cfg, |theta| {
        Ok(build_five_state_oncology_model(theta[0], theta[1]))
    })
    .unwrap();
    let psa_inplace = run_psa_in_place(
        &psa_cfg,
        || Ok(build_five_state_oncology_model(0.74, 9_500.0)),
        |theta, model| {
            let hr = theta[0];
            let drug_cost = theta[1];
            if let TransitionSource::CompetingRiskHazards {
                ref mut hazards, ..
            } = model.strategies[1].transitions
            {
                hazards[0].set(0, 1, 0.12 * hr)?;
                hazards[0].set(1, 4, 0.14 * hr)?;
            }
            model.strategies[1].payoffs.state_costs[0][0] = 6_000.0 + drug_cost;
            model.strategies[1].payoffs.state_costs[0][1] = 18_000.0 + 0.5 * drug_cost;
            Ok(())
        },
    )
    .unwrap();

    for (&a, &b) in psa_ref
        .costs
        .as_slice()
        .iter()
        .zip(psa_inplace.costs.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-10);
    }
    for (&a, &b) in psa_ref
        .qalys
        .as_slice()
        .iter()
        .zip(psa_inplace.qalys.as_slice().iter())
    {
        assert!((a - b).abs() < 1e-13);
    }

    // 3. Multi-threaded determinism for CEAC/CEAF, EVPI, and EVPPI (Poly, GAM, GP + bootstrap SE)
    let wtps = [0.0, 50_000.0, 100_000.0, 150_000.0];
    let ceac_1 = compute_ceac_ceaf_with_threads(&psa_inplace, &wtps, 1).unwrap();
    let ceac_4 = compute_ceac_ceaf_with_threads(&psa_inplace, &wtps, 4).unwrap();
    assert_eq!(ceac_1, ceac_4);

    let evpi_1 = compute_evpi_with_threads(&psa_inplace, &wtps, None, 1).unwrap();
    let evpi_4 = compute_evpi_with_threads(&psa_inplace, &wtps, None, 4).unwrap();
    for (p1, p4) in evpi_1.points.iter().zip(evpi_4.points.iter()) {
        assert!((p1.evpi - p4.evpi).abs() < 1e-12);
        assert!((p1.mcse - p4.mcse).abs() < 1e-12);
    }

    for method in [
        EvppiMethod::Polynomial { degree: 3 },
        EvppiMethod::GamSpline {
            n_knots: 8,
            penalty: 1.0,
            auto_gcv: true,
            include_interactions: false,
        },
        EvppiMethod::GaussianProcess {
            n_inducing: 40,
            length_scale: None,
            nugget: None,
        },
    ] {
        let cfg = EvppiConfig {
            parameter_indices: vec![0, 1],
            method,
            use_incremental_nmb: true,
            bootstrap_replicates: 32,
            cv_folds: 0,
            seed: 42,
            population: None,
        };
        let r1 = compute_evppi_with_threads(&psa_inplace, &[50_000.0, 100_000.0], &cfg, 1).unwrap();
        let r4 = compute_evppi_with_threads(&psa_inplace, &[50_000.0, 100_000.0], &cfg, 4).unwrap();
        for (p1, p4) in r1.points.iter().zip(r4.points.iter()) {
            assert!((p1.evppi - p4.evppi).abs() < 1e-10);
            assert!((p1.standard_error.unwrap() - p4.standard_error.unwrap()).abs() < 1e-10);
        }
    }
}
