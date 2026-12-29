//! `markovcea-core`: Pure base Rust health-economic evaluation engine.
//!
//! Zero external crate dependencies. Implements:
//! - Time-varying Markov cohort state-transition models with half-cycle, life-table, and
//!   Simpson cycle corrections, discrete/continuous discounting, and age-varying background
//!   mortality (`cohort`, `mortality`).
//! - First-order patient-level microsimulation with Common Random Numbers and tunnel states
//!   (`microsim`).
//! - Parallel Cholesky-correlated Probabilistic Sensitivity Analysis (PSA) with Beta, Gamma,
//!   Dirichlet, LogNormal, Normal, Uniform, and Triangular marginals via `std::thread::scope`
//!   (`psa`, `rng`).
//! - Efficiency frontier dominance elimination, ICER, NMB/NHB, CEAC, and CEAF (`cea`).
//! - Exact EVPI and Strong, Oakley & Brennan (2014, MDM) regression-based EVPPI via
//!   polynomial QR, penalized natural cubic spline GAM (with GCV), and Gaussian Process
//!   metamodels (`voi`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cea;
pub mod cohort;
pub mod error;
pub mod io;
pub mod linalg;
pub mod microsim;
pub mod mortality;
pub mod psa;
pub mod rng;
pub mod voi;

pub use cea::{
    classify_quadrant, compute_ceac_ceaf, compute_ceac_ceaf_with_threads, compute_frontier,
    compute_nmb, CeacCeafPoint, CeacCeafResult, DominanceStatus, FrontierResult, IcerRow,
    NmbSummary, PlaneQuadrant, StrategySummary,
};
pub use cohort::{
    evaluate_all_strategies_totals_with_workspace, evaluate_strategy_totals_with_workspace,
    integrate_continuous_cohort_rk45, run_all_strategies, run_cohort, CohortResult, CohortTrace,
    CohortWorkspace, CycleCorrection, DiscountMethod, MarkovModel, StatePayoffs, StrategySpec,
    TransitionSource, TreatmentEffect,
};
pub use error::{MarkovceaError, Result};
pub use io::{CsvReader, CsvTable, JsonValue};
pub use linalg::{
    bfgs_minimize, dormand_prince_rk45, newton_raphson_1d, ols_cluster_inference, ols_inference,
    BfgsResult, CovarianceAccumulator, CsrMatrix, GramRidgeEval, Matrix, OlsInference,
    QrFactorization, QrSolution, RidgeSolution, Rk45Result, SandwichType, WelfordAccumulator,
};
pub use microsim::{
    run_microsim, IncrementalMcse, MicrosimConfig, MicrosimResult, MicrosimStrategyResult,
    PatientBaseline, TunnelAdjustment,
};
pub use mortality::{
    apply_background_mortality_to_matrix, calibrate_gompertz_to_life_expectancy,
    competing_risks_to_probs, generator_to_probs, GompertzMakeham, MortalityCombination,
    MortalityModel, MortalityTable, UsaleepCalibrationConfig,
};
pub use psa::{
    generate_correlated_parameters, run_psa, run_psa_in_place, CorrelationMatrix, CorrelationType,
    ParameterSpec, PsaConfig, PsaDraws,
};
pub use rng::{DirichletBlock, Distribution, SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use voi::{
    compute_evpi, compute_evpi_with_threads, compute_evppi, compute_evppi_with_threads, EvpiPoint,
    EvpiResult, EvppiConfig, EvppiMethod, EvppiPoint, EvppiRegressionDiagnostics, EvppiResult,
    PopulationVoiConfig,
};
