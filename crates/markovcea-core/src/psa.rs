//! Parallel Cholesky-correlated Probabilistic Sensitivity Analysis (PSA) engine
//! supporting Beta, Gamma, Dirichlet, LogNormal, Normal, Uniform, and Triangular inputs.

use std::f64::consts::PI;

use crate::cohort::{
    evaluate_all_strategies_totals_with_workspace, run_all_strategies, CohortWorkspace, MarkovModel,
};
use crate::error::{MarkovceaError, Result};
use crate::linalg::{cholesky_lower, dot_unrolled4, Matrix};
use crate::rng::{
    normal_cdf, seed_for_index, CompiledDistribution, DirichletBlock, Distribution,
    Xoshiro256PlusPlus,
};

/// Specification of a single uncertain scalar input parameter in PSA.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterSpec {
    /// Unique parameter identifier (used in CSV exports and EVPPI parameter-subset selection).
    pub name: String,
    /// Marginal probability distribution.
    pub distribution: Distribution,
}

/// Interpretation of off-diagonal entries in [`CorrelationMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrelationType {
    /// Direct Gaussian-copula latent Pearson correlation matrix `R`.
    Pearson,
    /// Target Spearman rank correlation `R_S`, converted via `R = 2 * sin(pi/6 * R_S)`.
    Spearman,
}

/// Validated symmetric positive-definite correlation matrix for Gaussian-copula sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelationMatrix {
    /// Dense `P x P` correlation matrix with unit diagonal.
    pub matrix: Matrix,
    /// Whether `matrix` represents latent Pearson or target Spearman correlations.
    pub correlation_type: CorrelationType,
}

impl CorrelationMatrix {
    /// Creates an uncorrelated `dim x dim` identity correlation matrix.
    pub fn identity(dim: usize) -> Self {
        Self {
            matrix: Matrix::identity(dim),
            correlation_type: CorrelationType::Pearson,
        }
    }

    /// Validates square shape, symmetry, unit diagonal, and off-diagonal bounds `[-1, 1]`.
    pub fn validate(&self, expected_dim: usize) -> Result<()> {
        if self.matrix.nrows() != expected_dim || self.matrix.ncols() != expected_dim {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("CorrelationMatrix::validate"),
                expected: format!("{expected_dim}x{expected_dim}"),
                actual: format!("{}x{}", self.matrix.nrows(), self.matrix.ncols()),
            });
        }
        for i in 0..expected_dim {
            let diag = self.matrix.get(i, i)?;
            if (diag - 1.0).abs() > 1.0e-12 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("CorrelationMatrix[{i},{i}]"),
                    detail: format!("diagonal must equal 1.0, got {diag}"),
                });
            }
            for j in (i + 1)..expected_dim {
                let rij = self.matrix.get(i, j)?;
                let rji = self.matrix.get(j, i)?;
                if (rij - rji).abs() > 1.0e-12 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: format!("CorrelationMatrix[{i},{j}]"),
                        detail: format!("matrix must be symmetric ({rij} != {rji})"),
                    });
                }
                if !(-1.0..=1.0).contains(&rij) {
                    return Err(MarkovceaError::InvalidParameter {
                        context: format!("CorrelationMatrix[{i},{j}]"),
                        detail: format!("correlation must lie in [-1, 1], got {rij}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Converts this correlation matrix into the Gaussian-copula latent Pearson matrix
    /// (applying Cario & Nelson's `2 * sin(pi/6 * r_s)` transform when [`CorrelationType::Spearman`]).
    pub fn to_gaussian_pearson(&self) -> Result<Matrix> {
        let p = self.matrix.nrows();
        self.validate(p)?;
        match self.correlation_type {
            CorrelationType::Pearson => Ok(self.matrix.clone()),
            CorrelationType::Spearman => {
                let mut out = Matrix::identity(p);
                for i in 0..p {
                    for j in (i + 1)..p {
                        let rs = self.matrix.get(i, j)?;
                        let rg = 2.0 * (PI / 6.0 * rs).sin();
                        out.set(i, j, rg)?;
                        out.set(j, i, rg)?;
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Configuration for second-order Probabilistic Sensitivity Analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PsaConfig {
    /// Number of PSA parameter draws `N >= 2` (benchmark scale: `100_000`).
    pub n_draws: usize,
    /// Base deterministic PRNG seed (guarantees identical draws across thread counts).
    pub seed: u64,
    /// Number of worker threads (`0` uses `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// Scalar parameter specifications of length `P`.
    pub parameters: Vec<ParameterSpec>,
    /// Optional Dirichlet simplex normalization blocks over subsets of `0..P`.
    pub dirichlet_blocks: Vec<DirichletBlock>,
    /// Optional correlation matrix across the `P` parameters (`None` implies independence).
    pub correlation: Option<CorrelationMatrix>,
}

/// Joint PSA output container storing costs `C (N x D)`, QALYs `E (N x D)`,
/// and sampled input parameters `Theta (N x P)`.
///
/// Can be produced either by [`run_psa`] or constructed directly from pre-generated
/// external draws via [`PsaDraws::from_matched_draws`] for exact cross-language parity tests.
#[derive(Debug, Clone, PartialEq)]
pub struct PsaDraws {
    /// Strategy names (length `D`).
    pub strategy_names: Vec<String>,
    /// Parameter names (length `P`).
    pub parameter_names: Vec<String>,
    /// Discounted total cost matrix of shape `N x D`.
    pub costs: Matrix,
    /// Discounted total effectiveness (QALY) matrix of shape `N x D`.
    pub qalys: Matrix,
    /// Sampled input parameter matrix of shape `N x P`.
    pub parameters: Matrix,
}

impl PsaDraws {
    /// Constructs a validated [`PsaDraws`] instance from pre-generated matched-draw matrices.
    pub fn from_matched_draws(
        strategy_names: Vec<String>,
        parameter_names: Vec<String>,
        costs: Matrix,
        qalys: Matrix,
        parameters: Matrix,
    ) -> Result<Self> {
        let n = costs.nrows();
        let d = costs.ncols();
        if n == 0 || d == 0 {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("PsaDraws::from_matched_draws"),
            });
        }
        if strategy_names.len() != d {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("PsaDraws::strategy_names"),
                expected: format!("{d}"),
                actual: format!("{}", strategy_names.len()),
            });
        }
        if qalys.nrows() != n || qalys.ncols() != d {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("PsaDraws::qalys"),
                expected: format!("{n}x{d}"),
                actual: format!("{}x{}", qalys.nrows(), qalys.ncols()),
            });
        }
        if parameters.nrows() != n || parameters.ncols() != parameter_names.len() {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("PsaDraws::parameters"),
                expected: format!("{n}x{}", parameter_names.len()),
                actual: format!("{}x{}", parameters.nrows(), parameters.ncols()),
            });
        }
        Ok(Self {
            strategy_names,
            parameter_names,
            costs,
            qalys,
            parameters,
        })
    }

    /// Number of PSA draws `N`.
    pub fn n_draws(&self) -> usize {
        self.costs.nrows()
    }

    /// Number of competing strategies `D`.
    pub fn n_strategies(&self) -> usize {
        self.costs.ncols()
    }

    /// Number of tracked input parameters `P`.
    pub fn n_parameters(&self) -> usize {
        self.parameters.ncols()
    }
}

fn resolve_thread_count(requested: usize, max_work: usize) -> usize {
    let base = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    };
    base.clamp(1, max_work.max(1))
}

/// Pre-allocated per-worker scratch buffers for zero-allocation correlated PSA sampling.
struct PsaSamplerScratch {
    z: Vec<f64>,
    y: Vec<f64>,
    u: Vec<f64>,
    u_block: Vec<f64>,
    z_block: Vec<f64>,
    simplex_buf: Vec<f64>,
}

impl PsaSamplerScratch {
    fn new(p: usize, max_dir_len: usize) -> Self {
        Self {
            z: vec![0.0; p],
            y: vec![0.0; p],
            u: vec![0.0; p],
            u_block: vec![0.0; max_dir_len],
            z_block: vec![0.0; max_dir_len],
            simplex_buf: vec![0.0; max_dir_len],
        }
    }
}

/// Generates an `N x P` matrix of Cholesky-correlated PSA parameter draws in parallel
/// using `std::thread::scope`.
pub fn generate_correlated_parameters(config: &PsaConfig) -> Result<Matrix> {
    if config.n_draws < 2 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("generate_correlated_parameters::n_draws"),
            detail: format!("n_draws must be >= 2, got {}", config.n_draws),
        });
    }
    let p = config.parameters.len();
    if p == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("generate_correlated_parameters::parameters"),
        });
    }
    let mut compiled_params = Vec::with_capacity(p);
    for param in &config.parameters {
        compiled_params.push(CompiledDistribution::from_distribution(
            &param.distribution,
        )?);
    }

    let mut in_dirichlet = vec![false; p];
    let mut compiled_dirichlet = Vec::with_capacity(config.dirichlet_blocks.len());
    for block in &config.dirichlet_blocks {
        let cb = block.compile(p)?;
        for &idx in &cb.param_indices {
            if in_dirichlet[idx] {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("PsaConfig::dirichlet_blocks"),
                    detail: format!(
                        "parameter index {idx} appears in more than one Dirichlet block"
                    ),
                });
            }
            in_dirichlet[idx] = true;
        }
        compiled_dirichlet.push(cb);
    }

    let chol: Option<Matrix> = if let Some(corr) = &config.correlation {
        corr.validate(p)?;
        let r_gauss = corr.to_gaussian_pearson()?;
        Some(cholesky_lower(&r_gauss)?)
    } else {
        None
    };

    let n = config.n_draws;
    let n_threads = resolve_thread_count(config.n_threads, n);
    let rows_per_chunk = n.div_ceil(n_threads);
    let mut data = vec![0.0; n * p];

    let max_dir_len = config
        .dirichlet_blocks
        .iter()
        .map(|b| b.alphas.len())
        .max()
        .unwrap_or(0);

    let errors: Vec<Option<MarkovceaError>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_idx, chunk_slice) in data.chunks_mut(rows_per_chunk * p).enumerate() {
            let start_draw = chunk_idx * rows_per_chunk;
            let chol_ref = &chol;
            let in_dirichlet_ref = &in_dirichlet;
            let params_ref = &compiled_params;
            let dirichlet_ref = &compiled_dirichlet;
            let seed = config.seed;

            handles.push(scope.spawn(move || -> Option<MarkovceaError> {
                let mut scratch = PsaSamplerScratch::new(p, max_dir_len);

                for (local_row, row_out) in chunk_slice.chunks_exact_mut(p).enumerate() {
                    let draw_id = (start_draw + local_row) as u64;
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(seed, draw_id));

                    if let Some(l_mat) = chol_ref {
                        for zi in &mut scratch.z {
                            *zi = rng.next_standard_normal();
                        }
                        let l_slice = l_mat.as_slice();
                        for i in 0..p {
                            let row_base = i * p;
                            let sum = dot_unrolled4(
                                &l_slice[row_base..row_base + i + 1],
                                &scratch.z[..i + 1],
                            );
                            scratch.y[i] = sum;
                            match normal_cdf(sum) {
                                Ok(cdf) => scratch.u[i] = cdf.clamp(1.0e-15, 1.0 - 1.0e-15),
                                Err(e) => return Some(e),
                            }
                        }

                        for j in 0..p {
                            if in_dirichlet_ref[j] {
                                continue;
                            }
                            let val = match params_ref[j] {
                                CompiledDistribution::Fixed { value } => Ok(value),
                                CompiledDistribution::Normal { mean, sd } => {
                                    Ok(mean + sd * scratch.y[j])
                                }
                                CompiledDistribution::LogNormal { mean_log, sd_log } => {
                                    Ok((mean_log + sd_log * scratch.y[j]).exp())
                                }
                                ref dist => {
                                    let z_hint = if scratch.y[j].abs() < 7.8 {
                                        Some(scratch.y[j])
                                    } else {
                                        None
                                    };
                                    dist.inv_cdf_fast_with_z(scratch.u[j], z_hint)
                                }
                            };
                            match val {
                                Ok(v) => row_out[j] = v,
                                Err(e) => return Some(e),
                            }
                        }

                        for block in dirichlet_ref {
                            let k_len = block.param_indices.len();
                            for (pos, &idx) in block.param_indices.iter().enumerate() {
                                scratch.u_block[pos] = scratch.u[idx];
                                scratch.z_block[pos] = scratch.y[idx];
                            }
                            match block.transform_uniforms_with_z_into(
                                &scratch.u_block[..k_len],
                                &scratch.z_block[..k_len],
                                &mut scratch.simplex_buf[..k_len],
                            ) {
                                Ok(()) => {
                                    for (&idx, &val) in block
                                        .param_indices
                                        .iter()
                                        .zip(scratch.simplex_buf[..k_len].iter())
                                    {
                                        row_out[idx] = val;
                                    }
                                }
                                Err(e) => return Some(e),
                            }
                        }
                    } else {
                        for j in 0..p {
                            if in_dirichlet_ref[j] {
                                continue;
                            }
                            match params_ref[j].sample_fast(&mut rng) {
                                Ok(v) => row_out[j] = v,
                                Err(e) => return Some(e),
                            }
                        }
                        for block in dirichlet_ref {
                            let k_len = block.alphas.len();
                            match rng.next_dirichlet_into(
                                &block.alphas,
                                &mut scratch.simplex_buf[..k_len],
                            ) {
                                Ok(()) => {
                                    for (&idx, &val) in block
                                        .param_indices
                                        .iter()
                                        .zip(scratch.simplex_buf[..k_len].iter())
                                    {
                                        row_out[idx] = val;
                                    }
                                }
                                Err(e) => return Some(e),
                            }
                        }
                    }
                }
                None
            }));
        }

        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(err) => err,
                Err(_) => Some(MarkovceaError::InvalidParameter {
                    context: String::from("generate_correlated_parameters worker"),
                    detail: String::from("worker thread panicked"),
                }),
            })
            .collect()
    });

    if let Some(err) = errors.into_iter().flatten().next() {
        return Err(err);
    }

    Matrix::from_vec(n, p, data)
}

/// Executes parallel Probabilistic Sensitivity Analysis by mapping each correlated parameter
/// draw `theta^{(n)}` onto a [`MarkovModel`] instance via user-provided `builder` and
/// evaluating all strategies.
pub fn run_psa<F>(config: &PsaConfig, builder: F) -> Result<PsaDraws>
where
    F: Fn(&[f64]) -> Result<MarkovModel> + Sync,
{
    let params = generate_correlated_parameters(config)?;
    let n = params.nrows();
    let p = params.ncols();

    let row0 = params.row(0)?;
    let model0 = builder(row0)?;
    let res0 = run_all_strategies(&model0)?;
    let d_count = res0.len();
    if d_count == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("run_psa strategies"),
        });
    }
    let strategy_names: Vec<String> = res0.iter().map(|r| r.strategy_name.clone()).collect();
    let parameter_names: Vec<String> = config.parameters.iter().map(|ps| ps.name.clone()).collect();

    let mut costs_data = vec![0.0; n * d_count];
    let mut qalys_data = vec![0.0; n * d_count];
    for (d, r) in res0.iter().enumerate() {
        costs_data[d] = r.total_cost;
        qalys_data[d] = r.total_qaly;
    }

    if n > 1 {
        let remaining = n - 1;
        let n_threads = resolve_thread_count(config.n_threads, remaining);
        let rows_per_chunk = remaining.div_ceil(n_threads);
        let params_slice = params.as_slice();
        let builder_ref = &builder;

        let errors: Vec<Option<MarkovceaError>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let cost_chunks = costs_data[d_count..].chunks_mut(rows_per_chunk * d_count);
            let qaly_chunks = qalys_data[d_count..].chunks_mut(rows_per_chunk * d_count);

            for (chunk_idx, (c_chunk, q_chunk)) in cost_chunks.zip(qaly_chunks).enumerate() {
                let start_draw = 1 + chunk_idx * rows_per_chunk;
                handles.push(scope.spawn(move || -> Option<MarkovceaError> {
                    let mut ws = CohortWorkspace::new();
                    let c_rows = c_chunk.chunks_exact_mut(d_count);
                    let q_rows = q_chunk.chunks_exact_mut(d_count);
                    for (local_i, (c_row, q_row)) in c_rows.zip(q_rows).enumerate() {
                        let draw_idx = start_draw + local_i;
                        let theta = &params_slice[draw_idx * p..(draw_idx + 1) * p];
                        let model = match builder_ref(theta) {
                            Ok(m) => m,
                            Err(e) => return Some(e),
                        };
                        if model.strategies.len() != d_count {
                            return Some(MarkovceaError::InvalidDimension {
                                context: format!("run_psa draw {draw_idx}"),
                                expected: format!("{d_count} strategies"),
                                actual: format!("{} strategies", model.strategies.len()),
                            });
                        }
                        if let Err(e) = evaluate_all_strategies_totals_with_workspace(
                            &model, &mut ws, c_row, q_row,
                        ) {
                            return Some(e);
                        }
                    }
                    None
                }));
            }

            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(err) => err,
                    Err(_) => Some(MarkovceaError::InvalidParameter {
                        context: String::from("run_psa worker"),
                        detail: String::from("worker thread panicked"),
                    }),
                })
                .collect()
        });

        if let Some(err) = errors.into_iter().flatten().next() {
            return Err(err);
        }
    }

    let costs = Matrix::from_vec(n, d_count, costs_data)?;
    let qalys = Matrix::from_vec(n, d_count, qalys_data)?;

    PsaDraws::from_matched_draws(strategy_names, parameter_names, costs, qalys, params)
}

/// Zero-allocation in-place parallel PSA runner.
///
/// Each worker thread initializes one [`MarkovModel`] template via `init_model` and one
/// [`CohortWorkspace`], then mutates the model in-place via `mutate_model(theta, &mut model)`
/// across its assigned parameter draws without allocating inside the 100,000-draw inner loop.
pub fn run_psa_in_place<Init, Mutate>(
    config: &PsaConfig,
    init_model: Init,
    mutate_model: Mutate,
) -> Result<PsaDraws>
where
    Init: Fn() -> Result<MarkovModel> + Sync,
    Mutate: Fn(&[f64], &mut MarkovModel) -> Result<()> + Sync,
{
    let params = generate_correlated_parameters(config)?;
    let n = params.nrows();
    let p = params.ncols();

    let mut model0 = init_model()?;
    mutate_model(params.row(0)?, &mut model0)?;
    model0.validate()?;
    let d_count = model0.strategies.len();
    if d_count == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("run_psa_in_place strategies"),
        });
    }
    let strategy_names: Vec<String> = model0.strategies.iter().map(|s| s.name.clone()).collect();
    let parameter_names: Vec<String> = config.parameters.iter().map(|ps| ps.name.clone()).collect();

    let mut costs_data = vec![0.0; n * d_count];
    let mut qalys_data = vec![0.0; n * d_count];
    let mut ws0 = CohortWorkspace::new();
    evaluate_all_strategies_totals_with_workspace(
        &model0,
        &mut ws0,
        &mut costs_data[..d_count],
        &mut qalys_data[..d_count],
    )?;

    if n > 1 {
        let remaining = n - 1;
        let n_threads = resolve_thread_count(config.n_threads, remaining);
        let rows_per_chunk = remaining.div_ceil(n_threads);
        let params_slice = params.as_slice();
        let init_ref = &init_model;
        let mutate_ref = &mutate_model;

        let errors: Vec<Option<MarkovceaError>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let cost_chunks = costs_data[d_count..].chunks_mut(rows_per_chunk * d_count);
            let qaly_chunks = qalys_data[d_count..].chunks_mut(rows_per_chunk * d_count);

            for (chunk_idx, (c_chunk, q_chunk)) in cost_chunks.zip(qaly_chunks).enumerate() {
                let start_draw = 1 + chunk_idx * rows_per_chunk;
                handles.push(scope.spawn(move || -> Option<MarkovceaError> {
                    let mut local_model = match init_ref() {
                        Ok(m) => m,
                        Err(e) => return Some(e),
                    };
                    let mut ws = CohortWorkspace::new();
                    let c_rows = c_chunk.chunks_exact_mut(d_count);
                    let q_rows = q_chunk.chunks_exact_mut(d_count);

                    for (local_i, (c_row, q_row)) in c_rows.zip(q_rows).enumerate() {
                        let draw_idx = start_draw + local_i;
                        let theta = &params_slice[draw_idx * p..(draw_idx + 1) * p];
                        if let Err(e) = mutate_ref(theta, &mut local_model) {
                            return Some(e);
                        }
                        if local_model.strategies.len() != d_count {
                            return Some(MarkovceaError::InvalidDimension {
                                context: format!("run_psa_in_place draw {draw_idx}"),
                                expected: format!("{d_count} strategies"),
                                actual: format!("{} strategies", local_model.strategies.len()),
                            });
                        }
                        if let Err(e) = evaluate_all_strategies_totals_with_workspace(
                            &local_model,
                            &mut ws,
                            c_row,
                            q_row,
                        ) {
                            return Some(e);
                        }
                    }
                    None
                }));
            }

            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(err) => err,
                    Err(_) => Some(MarkovceaError::InvalidParameter {
                        context: String::from("run_psa_in_place worker"),
                        detail: String::from("worker thread panicked"),
                    }),
                })
                .collect()
        });

        if let Some(err) = errors.into_iter().flatten().next() {
            return Err(err);
        }
    }

    let costs = Matrix::from_vec(n, d_count, costs_data)?;
    let qalys = Matrix::from_vec(n, d_count, qalys_data)?;

    PsaDraws::from_matched_draws(strategy_names, parameter_names, costs, qalys, params)
}
