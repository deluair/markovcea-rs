//! Value of Information (VoI) analysis: exact Expected Value of Perfect Information (EVPI)
//! and Strong, Oakley & Brennan (2014, MDM) regression-based Expected Value of Partial
//! Perfect Information (EVPPI).

use crate::cea::column_means_row_major_parallel;
use crate::error::{MarkovceaError, Result};
use crate::linalg::{
    axpy_unrolled4, dot_kahan, dot_unrolled4, kahan_sum, solve_tridiagonal, symmetric_eigen_jacobi,
    Matrix, QrFactorization, QrPenaltyRoot, QrRidgeMetrics, QrRidgeWorkspace, TallSkinnyQr,
    WelfordAccumulator,
};
use crate::psa::PsaDraws;
use crate::rng::{seed_for_index, Prng, Xoshiro256PlusPlus};

fn resolve_voi_threads(requested: usize, max_work: usize) -> usize {
    let base = if requested == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        requested
    };
    base.clamp(1, max_work.max(1))
}

#[inline]
fn neumaier_push(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    if s.abs() >= x.abs() {
        *comp += (s - t) + x;
    } else {
        *comp += (x - t) + s;
    }
    *sum = t;
}

#[inline]
fn sq_dist_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let len = a.len().min(b.len());
    let (ac, a_rem) = a[..len].as_chunks::<4>();
    let (bc, b_rem) = b[..len].as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for (ca, cb) in ac.iter().zip(bc.iter()) {
        let d0 = ca[0] - cb[0];
        let d1 = ca[1] - cb[1];
        let d2 = ca[2] - cb[2];
        let d3 = ca[3] - cb[3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut rem = 0.0;
    for (&xa, &xb) in a_rem.iter().zip(b_rem.iter()) {
        let d = xa - xb;
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[inline]
fn add_slices_unrolled4(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let len = dst.len().min(a.len()).min(b.len());
    let (dc, d_rem) = dst[..len].as_chunks_mut::<4>();
    let (ac, a_rem) = a[..len].as_chunks::<4>();
    let (bc, b_rem) = b[..len].as_chunks::<4>();
    for ((cd, ca), cb) in dc.iter_mut().zip(ac.iter()).zip(bc.iter()) {
        cd[0] = ca[0] + cb[0];
        cd[1] = ca[1] + cb[1];
        cd[2] = ca[2] + cb[2];
        cd[3] = ca[3] + cb[3];
    }
    for ((d, &xa), &xb) in d_rem.iter_mut().zip(a_rem.iter()).zip(b_rem.iter()) {
        *d = xa + xb;
    }
}

#[inline]
fn linear_comb_wtp_unrolled4(dst: &mut [f64], wtp: f64, e: &[f64], c: &[f64]) {
    let len = dst.len().min(e.len()).min(c.len());
    let (dc, d_rem) = dst[..len].as_chunks_mut::<4>();
    let (ec, e_rem) = e[..len].as_chunks::<4>();
    let (cc, c_rem) = c[..len].as_chunks::<4>();
    for ((cd, ce), cc_item) in dc.iter_mut().zip(ec.iter()).zip(cc.iter()) {
        cd[0] = wtp * ce[0] - cc_item[0];
        cd[1] = wtp * ce[1] - cc_item[1];
        cd[2] = wtp * ce[2] - cc_item[2];
        cd[3] = wtp * ce[3] - cc_item[3];
    }
    for ((d, &ev), &cv) in d_rem.iter_mut().zip(e_rem.iter()).zip(c_rem.iter()) {
        *d = wtp * ev - cv;
    }
}

#[inline]
fn neumaier_push_nonneg(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    if s >= x {
        *comp += (s - t) + x;
    } else {
        *comp += (x - t) + s;
    }
    *sum = t;
}

/// Population scaling specification for converting per-patient EVPI/EVPPI to population VoI.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationVoiConfig {
    /// Annual eligible incident patient population `I_h` for each year `h = 0..H`
    /// (or a single constant annual incidence repeated for `horizon_years`).
    pub annual_incidence: Vec<f64>,
    /// Technology decision time horizon `H` (years).
    pub horizon_years: usize,
    /// Annual discount rate applied to future incident cohorts (`>= 0`).
    pub discount_rate: f64,
}

impl PopulationVoiConfig {
    /// Computes the discounted cumulative effective population multiplier `sum_{h=0}^{H-1} I_h / (1+r)^h`.
    pub fn effective_population(&self) -> Result<f64> {
        if self.horizon_years == 0 || self.annual_incidence.is_empty() {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("PopulationVoiConfig::effective_population"),
                detail: String::from("horizon_years must be >= 1 and annual_incidence non-empty"),
            });
        }
        if !self.discount_rate.is_finite() || self.discount_rate < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("PopulationVoiConfig::discount_rate"),
                detail: format!(
                    "discount_rate must be finite and >= 0, got {}",
                    self.discount_rate
                ),
            });
        }
        if self.annual_incidence.len() != 1 && self.annual_incidence.len() != self.horizon_years {
            return Err(MarkovceaError::InvalidDimension {
                context: String::from("PopulationVoiConfig::annual_incidence"),
                expected: format!("1 or {} entries", self.horizon_years),
                actual: format!("{}", self.annual_incidence.len()),
            });
        }
        let mut terms = Vec::with_capacity(self.horizon_years);
        for h in 0..self.horizon_years {
            let inc = if self.annual_incidence.len() == 1 {
                self.annual_incidence[0]
            } else {
                self.annual_incidence[h]
            };
            if !inc.is_finite() || inc < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: format!("PopulationVoiConfig::annual_incidence[{h}]"),
                    detail: format!("incidence must be finite and >= 0, got {inc}"),
                });
            }
            terms.push(inc / (1.0 + self.discount_rate).powi(h as i32));
        }
        Ok(kahan_sum(&terms))
    }
}

/// EVPI evaluation at a single willingness-to-pay threshold `lambda`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvpiPoint {
    /// Willingness-to-pay threshold `lambda >= 0`.
    pub wtp: f64,
    /// Per-patient EVPI computed via opportunity-loss formulation (`>= 0`).
    pub evpi: f64,
    /// Monte Carlo standard error of per-patient EVPI (`s_L / sqrt(N)`).
    pub mcse: f64,
    /// Expected-NMB-optimal strategy index `d*(lambda)`.
    pub optimal_strategy: usize,
    /// Optional population-level EVPI if [`PopulationVoiConfig`] was supplied.
    pub population_evpi: Option<f64>,
}

/// Exact EVPI curve across a WTP grid.
#[derive(Debug, Clone, PartialEq)]
pub struct EvpiResult {
    /// Number of PSA draws `N`.
    pub n_draws: usize,
    /// Per-threshold EVPI results.
    pub points: Vec<EvpiPoint>,
}

/// Nonparametric regression metamodel family for Strong, Oakley & Brennan (2014) EVPPI.
#[derive(Debug, Clone, PartialEq)]
pub enum EvppiMethod {
    /// Multivariate polynomial basis up to total degree `degree` solved via column-pivoted QR.
    Polynomial {
        /// Maximum total polynomial degree (typically `2`, `3`, or `4`).
        degree: usize,
    },
    /// Penalized Generalized Additive Model (GAM) with natural cubic regression splines
    /// and optional pairwise tensor-product interactions (Strong et al. 2014 primary method).
    GamSpline {
        /// Number of quantile knots per covariate (`>= 4`, e.g. `10`).
        n_knots: usize,
        /// Fixed roughness penalty `eta >= 0` (used directly when `auto_gcv == false`).
        penalty: f64,
        /// If `true`, selects optimal smoothing parameter(s) automatically by minimizing GCV.
        auto_gcv: bool,
        /// If `true` and `2 <= p <= 3`, includes pairwise tensor-product spline interactions.
        include_interactions: bool,
    },
    /// Squared-exponential Gaussian Process (exact for small `N`, inducing-point SoR for large `N`).
    GaussianProcess {
        /// Number of inducing points `M_ind` (used when `N > n_inducing`; default `250`).
        n_inducing: usize,
        /// Optional fixed isotropic length-scale (`None` estimates via median heuristic / GCV).
        length_scale: Option<f64>,
        /// Optional ridge nugget / noise-to-signal ratio (`None` tuned via GCV).
        nugget: Option<f64>,
    },
}

/// Configuration for Strong, Oakley & Brennan (2014) regression-based EVPPI.
#[derive(Debug, Clone, PartialEq)]
pub struct EvppiConfig {
    /// Indices of parameters of interest `I subseteq 0..P` forming `theta_I`.
    pub parameter_indices: Vec<usize>,
    /// Regression metamodel family and hyperparameters.
    pub method: EvppiMethod,
    /// If `true`, fits `D - 1` regressions on incremental NMB relative to strategy `0`.
    pub use_incremental_nmb: bool,
    /// Number of parametric coefficient bootstrap draws for SE (`0` disables SE estimation).
    pub bootstrap_replicates: usize,
    /// Optional K-fold cross-validation folds for overfitting bias diagnostics (`0` disables).
    pub cv_folds: usize,
    /// Deterministic PRNG seed for bootstrap SE and CV fold assignment.
    pub seed: u64,
    /// Optional population scaling configuration.
    pub population: Option<PopulationVoiConfig>,
}

/// Regression goodness-of-fit and degrees-of-freedom diagnostics for one strategy at a WTP point.
#[derive(Debug, Clone, PartialEq)]
pub struct EvppiRegressionDiagnostics {
    /// Strategy index.
    pub strategy_index: usize,
    /// Coefficient of determination `R^2 = 1 - RSS / TSS`.
    pub r_squared: f64,
    /// Adjusted `R^2` accounting for effective degrees of freedom.
    pub adj_r_squared: f64,
    /// Effective degrees of freedom `edf = tr(H)`.
    pub edf: f64,
    /// Residual degrees of freedom `N - edf`.
    pub residual_df: f64,
    /// Generalized Cross-Validation score `N * RSS / (N - edf)^2`.
    pub gcv_score: f64,
    /// Selected smoothing penalty parameter(s) (empty for unpenalized polynomial OLS).
    pub selected_penalties: Vec<f64>,
}

/// EVPPI estimate and diagnostics at a single WTP threshold `lambda`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvppiPoint {
    /// Willingness-to-pay threshold `lambda >= 0`.
    pub wtp: f64,
    /// Per-patient regression-based EVPPI (`>= 0`).
    pub evppi: f64,
    /// Exact per-patient EVPI at the same threshold (for ratio/bound verification).
    pub evpi: f64,
    /// Fraction of total uncertainty explained: `evppi / evpi` (`0.0` if `evpi == 0`).
    pub evppi_to_evpi_ratio: f64,
    /// Optional parametric simulation standard error (Strong et al. 2014, Sec. 2.4).
    pub standard_error: Option<f64>,
    /// Optional K-fold out-of-sample cross-validated EVPPI (finite-sample bias diagnostic).
    pub cv_evppi: Option<f64>,
    /// Optional population-level EVPPI.
    pub population_evppi: Option<f64>,
    /// Per-strategy regression diagnostics (length `D` or `D - 1` under INMB mode).
    pub diagnostics: Vec<EvppiRegressionDiagnostics>,
}

/// Complete EVPPI curve and metamodel diagnostics across a WTP grid.
#[derive(Debug, Clone, PartialEq)]
pub struct EvppiResult {
    /// Names of parameters in the focal subset `theta_I`.
    pub parameter_names: Vec<String>,
    /// Number of PSA draws `N`.
    pub n_draws: usize,
    /// Per-threshold EVPPI estimates and diagnostics.
    pub points: Vec<EvppiPoint>,
}

/// Computes exact EVPI across `wtp_grid` using the numerically stable opportunity-loss formulation.
pub fn compute_evpi(
    draws: &PsaDraws,
    wtp_grid: &[f64],
    population: Option<&PopulationVoiConfig>,
) -> Result<EvpiResult> {
    compute_evpi_with_threads(draws, wtp_grid, population, 0)
}

/// Multi-core exact EVPI across `wtp_grid` via `std::thread::scope` (`0` uses available CPU cores).
pub fn compute_evpi_with_threads(
    draws: &PsaDraws,
    wtp_grid: &[f64],
    population: Option<&PopulationVoiConfig>,
    n_threads: usize,
) -> Result<EvpiResult> {
    if wtp_grid.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_evpi::wtp_grid"),
        });
    }
    for (idx, &w) in wtp_grid.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("compute_evpi::wtp_grid[{idx}]"),
                detail: format!("WTP must be finite and >= 0, got {w}"),
            });
        }
    }
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    if n == 0 || d_count == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_evpi::draws"),
        });
    }

    let pop_mult = match population {
        Some(cfg) => Some(cfg.effective_population()?),
        None => None,
    };

    let c_slice = draws.costs.as_slice();
    let e_slice = draws.qalys.as_slice();

    let mean_c = column_means_row_major_parallel(c_slice, n, d_count, n_threads);
    let mean_e = column_means_row_major_parallel(e_slice, n, d_count, n_threads);

    let k_wtp = wtp_grid.len();
    let mut opt_strategies = Vec::with_capacity(k_wtp);
    for &wtp in wtp_grid {
        let mut opt_d = 0usize;
        let mut best_enmb = f64::NEG_INFINITY;
        for d in 0..d_count {
            let enmb = wtp * mean_e[d] - mean_c[d];
            if enmb > best_enmb {
                best_enmb = enmb;
                opt_d = d;
            }
        }
        opt_strategies.push(opt_d);
    }

    let threads = resolve_voi_threads(n_threads, (n / 1024).max(1));
    let eval_chunk = |c_chunk: &[f64], e_chunk: &[f64]| -> Result<Vec<WelfordAccumulator>> {
        let mut accs = vec![WelfordAccumulator::new(); k_wtp];
        let mut zero_counts = vec![0u64; k_wtp];
        for (c_row, e_row) in c_chunk
            .chunks_exact(d_count)
            .zip(e_chunk.chunks_exact(d_count))
        {
            for (((&wtp, &opt_d), acc), z_cnt) in wtp_grid
                .iter()
                .zip(opt_strategies.iter())
                .zip(accs.iter_mut())
                .zip(zero_counts.iter_mut())
            {
                let opt_nmb = wtp * e_row[opt_d] - c_row[opt_d];
                let mut max_nmb = opt_nmb;
                for d in 0..d_count {
                    let val = wtp * e_row[d] - c_row[d];
                    if val > max_nmb {
                        max_nmb = val;
                    }
                }
                let loss = max_nmb - opt_nmb;
                if loss > 0.0 {
                    acc.push(loss)?;
                } else {
                    *z_cnt += 1;
                }
            }
        }
        for (acc, z_cnt) in accs.iter_mut().zip(zero_counts) {
            acc.merge_zeros(z_cnt);
        }
        Ok(accs)
    };

    let merged_accs = if threads <= 1 || n * k_wtp < 16_384 {
        eval_chunk(c_slice, e_slice)?
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        let chunk_results: Vec<Result<Vec<WelfordAccumulator>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = c_slice
                .chunks(rows_per_chunk * d_count)
                .zip(e_slice.chunks(rows_per_chunk * d_count))
                .map(|(c_chunk, e_chunk)| scope.spawn(move || eval_chunk(c_chunk, e_chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err(MarkovceaError::InvalidParameter {
                        context: String::from("compute_evpi_with_threads worker"),
                        detail: String::from("worker thread panicked"),
                    }),
                })
                .collect()
        });
        let mut combined = vec![WelfordAccumulator::new(); k_wtp];
        for part_res in chunk_results {
            let part = part_res?;
            for (dst, src) in combined.iter_mut().zip(part.iter()) {
                dst.merge(src);
            }
        }
        combined
    };

    let mut points = Vec::with_capacity(k_wtp);
    for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
        let evpi = merged_accs[w_idx].mean().unwrap_or(0.0).max(0.0);
        let mcse = merged_accs[w_idx].standard_error().unwrap_or(0.0);
        let population_evpi = pop_mult.map(|m| evpi * m);
        points.push(EvpiPoint {
            wtp,
            evpi,
            mcse,
            optimal_strategy: opt_strategies[w_idx],
            population_evpi,
        });
    }

    Ok(EvpiResult { n_draws: n, points })
}

/// Computes opportunity-loss EVPPI from a contiguous column-major buffer `g_flat`
/// (`d_count` contiguous blocks of length `n`: `g_flat[d * n..(d + 1) * n]`) with zero heap allocations.
fn evppi_from_fitted_flat(g_flat: &[f64], d_count: usize, n: usize) -> f64 {
    if d_count <= 1 || n == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (n as f64);
    let mut opt_d = 0usize;
    let mut best_mean = f64::NEG_INFINITY;
    for d in 0..d_count {
        let col = &g_flat[d * n..(d + 1) * n];
        let m = kahan_sum(col) * inv_n;
        if m > best_mean {
            best_mean = m;
            opt_d = d;
        }
    }
    let opt_col = &g_flat[opt_d * n..(opt_d + 1) * n];
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (i, &opt_val) in opt_col.iter().enumerate() {
        let mut max_val = opt_val;
        for d in 0..d_count {
            let v = g_flat[d * n + i];
            if v > max_val {
                max_val = v;
            }
        }
        let loss = (max_val - opt_val).max(0.0);
        neumaier_push(&mut sum, &mut comp, loss);
    }
    ((sum + comp) * inv_n).max(0.0)
}

fn build_diagnostics(
    y: &[f64],
    fitted: &[f64],
    edf: f64,
    strategy_index: usize,
    selected_penalties: Vec<f64>,
) -> EvppiRegressionDiagnostics {
    let n = y.len();
    let n_f = n as f64;
    let y_mean = kahan_sum(y) / n_f;
    let mut tss_sum = 0.0;
    let mut tss_comp = 0.0;
    let mut rss_sum = 0.0;
    let mut rss_comp = 0.0;
    for (&yi, &gi) in y.iter().zip(fitted.iter()) {
        let dy = yi - y_mean;
        let dr = yi - gi;
        neumaier_push(&mut tss_sum, &mut tss_comp, dy * dy);
        neumaier_push(&mut rss_sum, &mut rss_comp, dr * dr);
    }
    let tss = tss_sum + tss_comp;
    let rss = rss_sum + rss_comp;
    let r_squared = if tss > 0.0 {
        (1.0 - rss / tss).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let residual_df = (n_f - edf).max(0.0);
    let adj_r_squared = if tss > 0.0 && residual_df > 0.0 && n > 1 {
        1.0 - (rss / residual_df) / (tss / (n_f - 1.0))
    } else {
        r_squared
    };
    let gcv_score = if residual_df > 1.0e-12 {
        n_f * rss / (residual_df * residual_df)
    } else {
        f64::INFINITY
    };
    EvppiRegressionDiagnostics {
        strategy_index,
        r_squared,
        adj_r_squared,
        edf,
        residual_df,
        gcv_score,
        selected_penalties,
    }
}

/// Extracts and standardizes the active (non-constant) columns of `Theta_I` into a contiguous
/// column-major flat buffer `std_cols_flat` of length `n_active * n`.
fn extract_standardized_covariates_flat(
    draws: &PsaDraws,
    indices: &[usize],
) -> Result<(Vec<f64>, usize, Vec<String>)> {
    let n = draws.n_draws();
    let p_total = draws.n_parameters();
    let p_slice = draws.parameters.as_slice();
    let mut std_cols_flat = Vec::with_capacity(indices.len() * n);
    let mut n_active = 0usize;
    let mut names = Vec::with_capacity(indices.len());
    let mut col_buf = vec![0.0; n];

    for &idx in indices {
        if idx >= p_total {
            return Err(MarkovceaError::IndexOutOfBounds {
                context: String::from("EvppiConfig::parameter_indices"),
                index: idx,
                len: p_total,
            });
        }
        names.push(draws.parameter_names[idx].clone());
        let mut acc = WelfordAccumulator::new();
        for (i, slot) in col_buf.iter_mut().enumerate() {
            let v = p_slice[i * p_total + idx];
            acc.push(v)?;
            *slot = v;
        }
        let mean = acc.mean().unwrap_or(0.0);
        let sd = acc.std_dev().unwrap_or(0.0);
        if sd > 1.0e-15 {
            let inv_sd = 1.0 / sd;
            for &v in &col_buf {
                std_cols_flat.push((v - mean) * inv_sd);
            }
            n_active += 1;
        }
    }
    Ok((std_cols_flat, n_active, names))
}

/// Generates all multi-indices `alpha` in `Z_{\ge 0}^p` with `sum alpha <= degree`.
fn polynomial_exponents(p: usize, degree: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = vec![0usize; p];
    fn rec_exact(
        dim: usize,
        rem: usize,
        p: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if dim + 1 == p {
            cur[dim] = rem;
            out.push(cur.clone());
            cur[dim] = 0;
            return;
        }
        for e in (0..=rem).rev() {
            cur[dim] = e;
            rec_exact(dim + 1, rem - e, p, cur, out);
        }
        cur[dim] = 0;
    }
    for total_deg in 0..=degree {
        if p == 0 {
            out.push(Vec::new());
        } else {
            rec_exact(0, total_deg, p, &mut cur, &mut out);
        }
    }
    out
}

fn build_polynomial_design(
    std_cols_flat: &[f64],
    n: usize,
    p: usize,
    degree: usize,
    n_threads: usize,
) -> Result<Matrix> {
    let exps = polynomial_exponents(p, degree);
    let q = exps.len();
    let mut data = vec![1.0; n * q];
    let threads = resolve_voi_threads(n_threads, (n / 2048).max(1));

    if threads <= 1 || n < 4096 {
        for (col_idx, exp) in exps.iter().enumerate() {
            for i in 0..n {
                let mut val = 1.0;
                for (j, &e) in exp.iter().enumerate() {
                    if e > 0 {
                        val *= std_cols_flat[j * n + i].powi(e as i32);
                    }
                }
                data[i * q + col_idx] = val;
            }
        }
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk_slice) in data.chunks_mut(rows_per_chunk * q).enumerate() {
                let start_row = chunk_idx * rows_per_chunk;
                let exps_ref = &exps;
                scope.spawn(move || {
                    for (local_i, row_out) in chunk_slice.chunks_exact_mut(q).enumerate() {
                        let i = start_row + local_i;
                        for (col_idx, exp) in exps_ref.iter().enumerate() {
                            let mut val = 1.0;
                            for (j, &e) in exp.iter().enumerate() {
                                if e > 0 {
                                    val *= std_cols_flat[j * n + i].powi(e as i32);
                                }
                            }
                            row_out[col_idx] = val;
                        }
                    }
                });
            }
        });
    }
    Matrix::from_vec(n, q, data)
}

/// Computes empirical quantile knots on `x_col` in expected `O(N)` time via shrinking-suffix
/// quickselect (`select_nth_unstable_by`), deduplicating close ties.
fn quantile_knots(x_col: &[f64], n_knots: usize) -> Vec<f64> {
    let mut sorted = x_col.to_vec();
    let n = sorted.len();
    let mut knots = Vec::with_capacity(n_knots);
    let mut start = 0usize;
    for k in 0..n_knots {
        let prob = (k as f64) / ((n_knots - 1) as f64);
        let pos = prob * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        let rel_lo = lo - start;
        let (_, &mut v_lo, right) = sorted[start..].select_nth_unstable_by(rel_lo, f64::total_cmp);
        let val = if hi == lo {
            v_lo
        } else {
            let v_hi = right.iter().copied().fold(f64::INFINITY, f64::min);
            v_lo * (1.0 - frac) + v_hi * frac
        };
        start = lo;
        if knots
            .last()
            .is_none_or(|&prev: &f64| (val - prev).abs() > 1.0e-12)
        {
            knots.push(val);
        }
    }
    knots
}

/// Builds a Householder null-space basis `Z (k x (k - 1))` orthogonal to vector `c (len k)`.
fn sum_to_zero_basis(c: &[f64]) -> Result<Matrix> {
    let k = c.len();
    let norm_c = dot_kahan(c, c).sqrt();
    if norm_c <= 1.0e-15 {
        let mut z = Matrix::zeros(k, k - 1);
        for i in 0..(k - 1) {
            z.set(i, i, 1.0)?;
        }
        return Ok(z);
    }
    let alpha = if c[0] >= 0.0 { -norm_c } else { norm_c };
    let mut v = c.to_vec();
    v[0] -= alpha;
    let v_norm2 = dot_kahan(&v, &v);
    let tau = if v_norm2 > 0.0 { 2.0 / v_norm2 } else { 0.0 };

    // Columns 1..k of H = I - tau * v * v^T satisfy c^T * Z = 0 and Z^T * Z = I
    let mut z = Matrix::zeros(k, k - 1);
    for col in 1..k {
        for row in 0..k {
            let delta = if row == col { 1.0 } else { 0.0 };
            z.set(row, col - 1, delta - tau * v[row] * v[col])?;
        }
    }
    Ok(z)
}

struct NaturalSplineTerm {
    /// Identifiable sum-to-zero basis `B_tilde (N x (K - 1))`.
    basis: Matrix,
    /// Identifiable symmetric PSD penalty `S_tilde ((K - 1) x (K - 1))`.
    penalty: Matrix,
}

/// Constructs a Wood (2017, Ch. 5.3) cardinal natural cubic regression spline basis and exact
/// integrated squared second-derivative penalty `S = D^T B_tri^{-1} D`, with sum-to-zero constraint.
fn build_natural_cubic_spline(
    x_col: &[f64],
    n_knots: usize,
    n_threads: usize,
) -> Result<NaturalSplineTerm> {
    let n = x_col.len();
    let knots = quantile_knots(x_col, n_knots);
    let k = knots.len();
    if k < 4 {
        let mean = kahan_sum(x_col) / (n as f64);
        let data: Vec<f64> = x_col.iter().map(|&x| x - mean).collect();
        return Ok(NaturalSplineTerm {
            basis: Matrix::from_vec(n, 1, data)?,
            penalty: Matrix::zeros(1, 1),
        });
    }

    let mut h = Vec::with_capacity(k - 1);
    for l in 0..(k - 1) {
        h.push(knots[l + 1] - knots[l]);
    }
    let m = k - 2;
    let mut diag = vec![0.0; m];
    let mut sub = vec![0.0; m.saturating_sub(1)];
    let mut sup = vec![0.0; m.saturating_sub(1)];
    for l in 0..m {
        diag[l] = (h[l] + h[l + 1]) / 3.0;
        if l + 1 < m {
            sub[l] = h[l + 1] / 6.0;
            sup[l] = h[l + 1] / 6.0;
        }
    }

    let mut d_mat = Matrix::zeros(m, k);
    for l in 0..m {
        d_mat.set(l, l, 1.0 / h[l])?;
        d_mat.set(l, l + 1, -(1.0 / h[l] + 1.0 / h[l + 1]))?;
        d_mat.set(l, l + 2, 1.0 / h[l + 1])?;
    }

    // Solve B_tri * F = D column-by-column
    let mut f_mat = Matrix::zeros(m, k);
    let mut col_rhs = vec![0.0; m];
    for j in 0..k {
        for (l, slot) in col_rhs.iter_mut().enumerate() {
            *slot = d_mat.get(l, j)?;
        }
        let sol = solve_tridiagonal(&sub, &diag, &sup, &col_rhs)?;
        for (l, &val) in sol.iter().enumerate() {
            f_mat.set(l, j, val)?;
        }
    }

    // Exact penalty S = D^T * F (symmetrized)
    let s_raw = d_mat.transpose().matmul(&f_mat)?;
    let mut s_mat = Matrix::zeros(k, k);
    for i in 0..k {
        for j in 0..k {
            let avg = 0.5 * (s_raw.get(i, j)? + s_raw.get(j, i)?);
            s_mat.set(i, j, avg)?;
        }
    }

    // Evaluate cardinal natural cubic spline basis B (N x K) into flat row-major buffer
    let f_slice = f_mat.as_slice();
    let mut b_data = vec![0.0; n * k];
    let threads = resolve_voi_threads(n_threads, (n / 2048).max(1));

    let fill_chunk = |x_chunk: &[f64], b_chunk: &mut [f64]| -> Vec<f64> {
        let mut sums = vec![0.0; k];
        let mut comps = vec![0.0; k];
        for (&x_raw, b_row) in x_chunk.iter().zip(b_chunk.chunks_exact_mut(k)) {
            let x = x_raw.clamp(knots[0], knots[k - 1]);
            let pos = knots.partition_point(|&kn| kn <= x);
            let l = pos.saturating_sub(1).min(k - 2);
            let hl = h[l];
            let a = (knots[l + 1] - x) / hl;
            let b = (x - knots[l]) / hl;
            let ca = (a * a * a - a) * (hl * hl) / 6.0;
            let cb = (b * b * b - b) * (hl * hl) / 6.0;

            let f_prev = if l > 0 {
                Some(&f_slice[(l - 1) * k..l * k])
            } else {
                None
            };
            let f_next = if l + 1 < k - 1 {
                Some(&f_slice[l * k..(l + 1) * k])
            } else {
                None
            };

            for j in 0..k {
                let mut val = 0.0;
                if j == l {
                    val += a;
                }
                if j == l + 1 {
                    val += b;
                }
                if let Some(fp) = f_prev {
                    val += ca * fp[j];
                }
                if let Some(fnx) = f_next {
                    val += cb * fnx[j];
                }
                b_row[j] = val;
                neumaier_push(&mut sums[j], &mut comps[j], val);
            }
        }
        for (s, c) in sums.iter_mut().zip(comps.iter()) {
            *s += *c;
        }
        sums
    };

    let col_sums = if threads <= 1 || n < 4096 {
        fill_chunk(x_col, &mut b_data)
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        let partials: Vec<Result<Vec<f64>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = x_col
                .chunks(rows_per_chunk)
                .zip(b_data.chunks_mut(rows_per_chunk * k))
                .map(|(xc, bc)| scope.spawn(move || fill_chunk(xc, bc)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| MarkovceaError::InvalidParameter {
                        context: String::from("build_natural_cubic_spline worker"),
                        detail: String::from("worker thread panicked"),
                    })
                })
                .collect()
        });
        let mut merged = vec![0.0; k];
        let mut comp = vec![0.0; k];
        for p_res in partials {
            let part = p_res?;
            for j in 0..k {
                neumaier_push(&mut merged[j], &mut comp[j], part[j]);
            }
        }
        for j in 0..k {
            merged[j] += comp[j];
        }
        merged
    };

    // Apply sum-to-zero identifiability constraint: B_tilde = B * Z (N x (K - 1))
    let z = sum_to_zero_basis(&col_sums)?;
    let km1 = k - 1;
    let z_slice = z.as_slice();
    let mut b_tilde_data = vec![0.0; n * km1];

    if threads <= 1 || n < 4096 {
        for (b_row, out_row) in b_data
            .chunks_exact(k)
            .zip(b_tilde_data.chunks_exact_mut(km1))
        {
            for (c_idx, &bv) in b_row.iter().enumerate() {
                if bv != 0.0 {
                    axpy_unrolled4(out_row, bv, &z_slice[c_idx * km1..(c_idx + 1) * km1]);
                }
            }
        }
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        std::thread::scope(|scope| {
            for (bc, oc) in b_data
                .chunks(rows_per_chunk * k)
                .zip(b_tilde_data.chunks_mut(rows_per_chunk * km1))
            {
                scope.spawn(move || {
                    for (b_row, out_row) in bc.chunks_exact(k).zip(oc.chunks_exact_mut(km1)) {
                        for (c_idx, &bv) in b_row.iter().enumerate() {
                            if bv != 0.0 {
                                axpy_unrolled4(
                                    out_row,
                                    bv,
                                    &z_slice[c_idx * km1..(c_idx + 1) * km1],
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    let b_tilde = Matrix::from_vec(n, km1, b_tilde_data)?;
    let s_tilde = z.transpose().matmul(&s_mat)?.matmul(&z)?;

    Ok(NaturalSplineTerm {
        basis: b_tilde,
        penalty: s_tilde,
    })
}

struct SplinePrep {
    knots: Vec<f64>,
    h: Vec<f64>,
    f_mat: Matrix,
    z: Matrix,
    penalty: Matrix,
    linear_mean: f64,
}

#[inline]
fn eval_spline_basis_row_into(
    x_raw: f64,
    knots: &[f64],
    h: &[f64],
    f_slice: &[f64],
    b_row: &mut [f64],
) {
    let k = knots.len();
    let x = x_raw.clamp(knots[0], knots[k - 1]);
    let pos = knots.partition_point(|&kn| kn <= x);
    let l = pos.saturating_sub(1).min(k - 2);
    let hl = h[l];
    let a = (knots[l + 1] - x) / hl;
    let b = (x - knots[l]) / hl;
    let ca = (a * a * a - a) * (hl * hl) / 6.0;
    let cb = (b * b * b - b) * (hl * hl) / 6.0;

    let f_prev = if l > 0 {
        Some(&f_slice[(l - 1) * k..l * k])
    } else {
        None
    };
    let f_next = if l + 1 < k - 1 {
        Some(&f_slice[l * k..(l + 1) * k])
    } else {
        None
    };

    for (j, dst) in b_row.iter_mut().enumerate().take(k) {
        let mut val = 0.0;
        if j == l {
            val += a;
        }
        if j == l + 1 {
            val += b;
        }
        if let Some(fp) = f_prev {
            val += ca * fp[j];
        }
        if let Some(fnx) = f_next {
            val += cb * fnx[j];
        }
        *dst = val;
    }
}

/// Prepares natural cubic spline knot geometry, sum-to-zero transform `Z`, and exact penalty
/// without allocating the full `N x K` basis matrix `B`.
fn prepare_natural_cubic_spline(
    x_col: &[f64],
    n_knots: usize,
    n_threads: usize,
) -> Result<SplinePrep> {
    let n = x_col.len();
    let knots = quantile_knots(x_col, n_knots);
    let k = knots.len();
    if k < 4 {
        let mean = kahan_sum(x_col) / (n as f64);
        return Ok(SplinePrep {
            knots,
            h: Vec::new(),
            f_mat: Matrix::zeros(0, 0),
            z: Matrix::zeros(0, 1),
            penalty: Matrix::zeros(1, 1),
            linear_mean: mean,
        });
    }

    let mut h = Vec::with_capacity(k - 1);
    for l in 0..(k - 1) {
        h.push(knots[l + 1] - knots[l]);
    }
    let m = k - 2;
    let mut diag = vec![0.0; m];
    let mut sub = vec![0.0; m.saturating_sub(1)];
    let mut sup = vec![0.0; m.saturating_sub(1)];
    for l in 0..m {
        diag[l] = (h[l] + h[l + 1]) / 3.0;
        if l + 1 < m {
            sub[l] = h[l + 1] / 6.0;
            sup[l] = h[l + 1] / 6.0;
        }
    }

    let mut d_mat = Matrix::zeros(m, k);
    for l in 0..m {
        d_mat.set(l, l, 1.0 / h[l])?;
        d_mat.set(l, l + 1, -(1.0 / h[l] + 1.0 / h[l + 1]))?;
        d_mat.set(l, l + 2, 1.0 / h[l + 1])?;
    }

    let mut f_mat = Matrix::zeros(m, k);
    let mut col_rhs = vec![0.0; m];
    for j in 0..k {
        for (l, slot) in col_rhs.iter_mut().enumerate() {
            *slot = d_mat.get(l, j)?;
        }
        let sol = solve_tridiagonal(&sub, &diag, &sup, &col_rhs)?;
        for (l, &val) in sol.iter().enumerate() {
            f_mat.set(l, j, val)?;
        }
    }

    let s_raw = d_mat.transpose().matmul(&f_mat)?;
    let mut s_mat = Matrix::zeros(k, k);
    for i in 0..k {
        for j in 0..k {
            let avg = 0.5 * (s_raw.get(i, j)? + s_raw.get(j, i)?);
            s_mat.set(i, j, avg)?;
        }
    }

    let f_slice = f_mat.as_slice();
    let threads = resolve_voi_threads(n_threads, (n / 2048).max(1));
    let sum_chunk = |x_chunk: &[f64]| -> Vec<f64> {
        let mut sums = vec![0.0; k];
        let mut comps = vec![0.0; k];
        let mut b_row = vec![0.0; k];
        for &x_raw in x_chunk {
            eval_spline_basis_row_into(x_raw, &knots, &h, f_slice, &mut b_row);
            for j in 0..k {
                neumaier_push(&mut sums[j], &mut comps[j], b_row[j]);
            }
        }
        for (s, c) in sums.iter_mut().zip(comps.iter()) {
            *s += *c;
        }
        sums
    };

    let col_sums = if threads <= 1 || n < 4096 {
        sum_chunk(x_col)
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        let partials: Vec<Result<Vec<f64>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = x_col
                .chunks(rows_per_chunk)
                .map(|xc| scope.spawn(move || sum_chunk(xc)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| MarkovceaError::InvalidParameter {
                        context: String::from("prepare_natural_cubic_spline worker"),
                        detail: String::from("worker thread panicked"),
                    })
                })
                .collect()
        });
        let mut merged = vec![0.0; k];
        let mut comp = vec![0.0; k];
        for p_res in partials {
            let part = p_res?;
            for j in 0..k {
                neumaier_push(&mut merged[j], &mut comp[j], part[j]);
            }
        }
        for j in 0..k {
            merged[j] += comp[j];
        }
        merged
    };

    let z = sum_to_zero_basis(&col_sums)?;
    let s_tilde = z.transpose().matmul(&s_mat)?.matmul(&z)?;
    Ok(SplinePrep {
        knots,
        h,
        f_mat,
        z,
        penalty: s_tilde,
        linear_mean: 0.0,
    })
}

/// Builds GAM spline design matrix `Phi (N x q)` and compressed PSD penalty square-root
/// blocks `S_m = B_m^T B_m` for Wood (2017, §6.2.1) augmented-QR penalized least squares.
fn build_gam_design_and_penalty_roots(
    std_cols_flat: &[f64],
    n: usize,
    p: usize,
    n_knots: usize,
    include_interactions: bool,
    n_threads: usize,
) -> Result<(Matrix, Vec<QrPenaltyRoot>)> {
    // Fast zero-intermediate-buffer path for additive GAMs (no N x K or N x (K-1) temporaries)
    if !(include_interactions && (2..=3).contains(&p)) {
        let preps: Vec<SplinePrep> = if p >= 2 && n >= 4096 && resolve_voi_threads(n_threads, p) > 1
        {
            let inner_t = (resolve_voi_threads(n_threads, n) / p).max(1);
            let res: Vec<Result<SplinePrep>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..p)
                    .map(|j| {
                        let col = &std_cols_flat[j * n..(j + 1) * n];
                        scope.spawn(move || prepare_natural_cubic_spline(col, n_knots, inner_t))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| match h.join() {
                        Ok(r) => r,
                        Err(_) => Err(MarkovceaError::InvalidParameter {
                            context: String::from("build_gam_design prep worker"),
                            detail: String::from("worker thread panicked"),
                        }),
                    })
                    .collect()
            });
            let mut out = Vec::with_capacity(p);
            for r in res {
                out.push(r?);
            }
            out
        } else {
            let mut out = Vec::with_capacity(p);
            for j in 0..p {
                let col = &std_cols_flat[j * n..(j + 1) * n];
                out.push(prepare_natural_cubic_spline(col, n_knots, n_threads)?);
            }
            out
        };

        let mut offsets = Vec::with_capacity(p);
        let mut pen_roots = Vec::with_capacity(p);
        let mut q = 1usize;
        for prep in &preps {
            offsets.push(q);
            pen_roots.push(QrPenaltyRoot::from_local_penalty(&prep.penalty, q)?);
            q += prep.z.ncols();
        }

        let mut phi_data = vec![0.0; n * q];
        let max_k = preps.iter().map(|pr| pr.knots.len()).max().unwrap_or(0);
        let threads = resolve_voi_threads(n_threads, (n / 2048).max(1));
        let fill_phi_chunk = |start: usize, phi_chunk: &mut [f64]| {
            let mut b_row = vec![0.0; max_k];
            for (local_i, out_row) in phi_chunk.chunks_exact_mut(q).enumerate() {
                let i = start + local_i;
                out_row[0] = 1.0;
                for j in 0..p {
                    let prep = &preps[j];
                    let off = offsets[j];
                    let x_raw = std_cols_flat[j * n + i];
                    let k = prep.knots.len();
                    if k < 4 {
                        out_row[off] = x_raw - prep.linear_mean;
                        continue;
                    }
                    let km1 = k - 1;
                    eval_spline_basis_row_into(
                        x_raw,
                        &prep.knots,
                        &prep.h,
                        prep.f_mat.as_slice(),
                        &mut b_row[..k],
                    );
                    let z_slice = prep.z.as_slice();
                    let dst = &mut out_row[off..off + km1];
                    for (c_idx, &bv) in b_row[..k].iter().enumerate() {
                        if bv != 0.0 {
                            axpy_unrolled4(dst, bv, &z_slice[c_idx * km1..(c_idx + 1) * km1]);
                        }
                    }
                }
            }
        };

        if threads <= 1 || n < 4096 {
            fill_phi_chunk(0, &mut phi_data);
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            std::thread::scope(|scope| {
                for (chunk_idx, phi_chunk) in phi_data.chunks_mut(rows_per_chunk * q).enumerate() {
                    let start = chunk_idx * rows_per_chunk;
                    let preps_ref = &preps;
                    let offsets_ref = &offsets;
                    scope.spawn(move || {
                        let mut b_row = vec![0.0; max_k];
                        for (local_i, out_row) in phi_chunk.chunks_exact_mut(q).enumerate() {
                            let i = start + local_i;
                            out_row[0] = 1.0;
                            for j in 0..p {
                                let prep = &preps_ref[j];
                                let off = offsets_ref[j];
                                let x_raw = std_cols_flat[j * n + i];
                                let k = prep.knots.len();
                                if k < 4 {
                                    out_row[off] = x_raw - prep.linear_mean;
                                    continue;
                                }
                                let km1 = k - 1;
                                eval_spline_basis_row_into(
                                    x_raw,
                                    &prep.knots,
                                    &prep.h,
                                    prep.f_mat.as_slice(),
                                    &mut b_row[..k],
                                );
                                let z_slice = prep.z.as_slice();
                                let dst = &mut out_row[off..off + km1];
                                for (c_idx, &bv) in b_row[..k].iter().enumerate() {
                                    if bv != 0.0 {
                                        axpy_unrolled4(
                                            dst,
                                            bv,
                                            &z_slice[c_idx * km1..(c_idx + 1) * km1],
                                        );
                                    }
                                }
                            }
                        }
                    });
                }
            });
        }

        return Ok((Matrix::from_vec(n, q, phi_data)?, pen_roots));
    }

    let mut block_bases: Vec<Matrix> = Vec::with_capacity(p);
    let mut block_penalties: Vec<Matrix> = Vec::with_capacity(p);
    for j in 0..p {
        let col = &std_cols_flat[j * n..(j + 1) * n];
        let term = build_natural_cubic_spline(col, n_knots, n_threads)?;
        block_bases.push(term.basis);
        block_penalties.push(term.penalty);
    }

    // Optional pairwise tensor-product interactions for 2 <= p <= 3
    if include_interactions && (2..=3).contains(&p) {
        let inter_knots = if p == 2 {
            n_knots.clamp(4, 6)
        } else {
            n_knots.clamp(4, 5)
        };
        let mut inter_marginals = Vec::with_capacity(p);
        for j in 0..p {
            let col = &std_cols_flat[j * n..(j + 1) * n];
            inter_marginals.push(build_natural_cubic_spline(col, inter_knots, n_threads)?);
        }

        for j in 0..p {
            for k in (j + 1)..p {
                let bj = &inter_marginals[j].basis;
                let bk = &inter_marginals[k].basis;
                let sj = &inter_marginals[j].penalty;
                let sk = &inter_marginals[k].penalty;
                let dj = bj.ncols();
                let dk = bk.ncols();
                let dim = dj * dk;
                let bj_s = bj.as_slice();
                let bk_s = bk.as_slice();
                let mut prod_data = vec![0.0; n * dim];
                let mut col_sums = vec![0.0; dim];
                let mut col_comps = vec![0.0; dim];

                for i in 0..n {
                    let rj = &bj_s[i * dj..(i + 1) * dj];
                    let rk = &bk_s[i * dk..(i + 1) * dk];
                    let out_row = &mut prod_data[i * dim..(i + 1) * dim];
                    for (a, &rja) in rj.iter().enumerate() {
                        let base = a * dk;
                        for (b, &rkb) in rk.iter().enumerate() {
                            let val = rja * rkb;
                            let c_idx = base + b;
                            out_row[c_idx] = val;
                            neumaier_push(&mut col_sums[c_idx], &mut col_comps[c_idx], val);
                        }
                    }
                }
                let inv_n = 1.0 / (n as f64);
                let mut col_means = vec![0.0; dim];
                for c_idx in 0..dim {
                    col_means[c_idx] = (col_sums[c_idx] + col_comps[c_idx]) * inv_n;
                }
                for out_row in prod_data.chunks_exact_mut(dim) {
                    for (dst, &mc) in out_row.iter_mut().zip(col_means.iter()) {
                        *dst -= mc;
                    }
                }
                let prod = Matrix::from_vec(n, dim, prod_data)?;

                // Marginal interaction penalty S_j (x) I_dk + I_dj (x) S_k
                let mut s_inter = Matrix::zeros(dim, dim);
                for a1 in 0..dj {
                    for b1 in 0..dk {
                        let r = a1 * dk + b1;
                        for a2 in 0..dj {
                            let c = a2 * dk + b1;
                            let cur = s_inter.get(r, c)?;
                            s_inter.set(r, c, cur + sj.get(a1, a2)?)?;
                        }
                        for b2 in 0..dk {
                            let c = a1 * dk + b2;
                            let cur = s_inter.get(r, c)?;
                            s_inter.set(r, c, cur + sk.get(b1, b2)?)?;
                        }
                    }
                }
                block_bases.push(prod);
                block_penalties.push(s_inter);
            }
        }
    }

    // Assemble Phi (N x q) via direct contiguous slice copies
    let q: usize = 1 + block_bases.iter().map(Matrix::ncols).sum::<usize>();
    let mut phi_data = vec![0.0; n * q];
    for row in phi_data.chunks_exact_mut(q) {
        row[0] = 1.0;
    }

    let mut pen_roots = Vec::with_capacity(block_penalties.len());
    let mut offset = 1usize;
    for (b_mat, s_mat) in block_bases.iter().zip(block_penalties.iter()) {
        let d = b_mat.ncols();
        let b_slice = b_mat.as_slice();
        for (dst_row, src_row) in phi_data.chunks_exact_mut(q).zip(b_slice.chunks_exact(d)) {
            dst_row[offset..offset + d].copy_from_slice(src_row);
        }
        pen_roots.push(QrPenaltyRoot::from_local_penalty(s_mat, offset)?);
        offset += d;
    }

    Ok((Matrix::from_vec(n, q, phi_data)?, pen_roots))
}

/// Stabilizing ridge jitter standard deviation `sqrt(1e-12) = 1e-6` for augmented QR.
const QR_RIDGE_JITTER_SQRT: f64 = 1.0e-6;

/// Pre-allocated scratch buffers for zero-allocation GCV coordinate golden-section search.
struct GcvScratch {
    etas_buf: Vec<f64>,
    trial: Vec<f64>,
    log_etas: Vec<f64>,
    beta_buf: Vec<f64>,
}

impl GcvScratch {
    fn new(m: usize, q: usize) -> Self {
        Self {
            etas_buf: vec![0.0; m],
            trial: vec![0.0; m],
            log_etas: vec![0.0; m],
            beta_buf: vec![0.0; q],
        }
    }
}

/// Result of a single `(wtp, target)` penalized QR-GCV fit.
struct PenalizedFitOut {
    etas: Vec<f64>,
    beta: Vec<f64>,
    edf: f64,
    cov_map: Option<Matrix>,
}

/// Minimizes GCV over log-smoothing parameters via coarse global grid + coordinate golden-section
/// using Wood (2017, §6.2.1) augmented QR (`M = [R; sqrt(eta_m) B_m; sqrt(jitter) I]`),
/// preserving `cond(Phi)` instead of squaring to `cond(Phi)^2` and computing exact
/// cancellation-free `RSS = rss_perp + ||z - U_top U_top^T z||^2` with zero inner allocations.
#[allow(clippy::too_many_arguments)]
fn optimize_gcv_qr_with_scratch(
    tsqr: &TallSkinnyQr,
    pen_roots: &[QrPenaltyRoot],
    ws: &mut QrRidgeWorkspace,
    scratch: &mut GcvScratch,
    z_lam: &[f64],
    rss_perp: f64,
    n_obs: usize,
    extra_rank: f64,
    c_q: &[f64],
    n_extra: usize,
) -> Result<(Vec<f64>, QrRidgeMetrics)> {
    let m = pen_roots.len();
    if m == 0 {
        ws.factor_augmented(tsqr, pen_roots, &[], QR_RIDGE_JITTER_SQRT);
        let metrics = ws.evaluate_current(n_obs, z_lam, rss_perp, extra_rank, c_q, n_extra);
        ws.current_beta_into(&mut scratch.beta_buf)?;
        return Ok((Vec::new(), metrics));
    }

    let eval_at =
        |ws_ref: &mut QrRidgeWorkspace, etas_buf: &mut [f64], log_etas: &[f64]| -> QrRidgeMetrics {
            for (dst, &le) in etas_buf.iter_mut().zip(log_etas.iter()) {
                *dst = le.exp();
            }
            ws_ref.factor_augmented(tsqr, pen_roots, etas_buf, QR_RIDGE_JITTER_SQRT);
            ws_ref.evaluate_current(n_obs, z_lam, rss_perp, extra_rank, c_q, n_extra)
        };

    // Coarse global search with shared log_eta in [-12, 16]
    let mut best_shared = 0.0_f64;
    let mut best_gcv = f64::INFINITY;

    for step in 0..=14 {
        let le = -12.0 + 2.0 * (step as f64);
        scratch.trial.fill(le);
        let ev = eval_at(ws, &mut scratch.etas_buf, &scratch.trial);
        if ev.gcv < best_gcv {
            best_gcv = ev.gcv;
            best_shared = le;
        }
    }

    scratch.log_etas.fill(best_shared);
    let golden = 0.5 * (3.0 - 5.0_f64.sqrt());
    let n_passes = if m == 1 { 1 } else { 2 };

    for _pass in 0..n_passes {
        for j in 0..m {
            let mut a = (scratch.log_etas[j] - 4.0).max(-12.0);
            let mut b = (scratch.log_etas[j] + 4.0).min(16.0);
            let mut x1 = a + golden * (b - a);
            let mut x2 = b - golden * (b - a);

            scratch.trial.copy_from_slice(&scratch.log_etas);
            scratch.trial[j] = x1;
            let mut f1 = eval_at(ws, &mut scratch.etas_buf, &scratch.trial).gcv;
            scratch.trial[j] = x2;
            let mut f2 = eval_at(ws, &mut scratch.etas_buf, &scratch.trial).gcv;

            for _ in 0..16 {
                if f1 < f2 {
                    b = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = a + golden * (b - a);
                    scratch.trial[j] = x1;
                    f1 = eval_at(ws, &mut scratch.etas_buf, &scratch.trial).gcv;
                } else {
                    a = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = b - golden * (b - a);
                    scratch.trial[j] = x2;
                    f2 = eval_at(ws, &mut scratch.etas_buf, &scratch.trial).gcv;
                }
            }
            let cand_le = if f1 < f2 { x1 } else { x2 };
            scratch.trial[j] = cand_le;
            let ev = eval_at(ws, &mut scratch.etas_buf, &scratch.trial);
            if ev.gcv <= best_gcv {
                best_gcv = ev.gcv;
                scratch.log_etas[j] = cand_le;
            }
        }
    }

    // Factor once at the final optimal log_etas so workspace holds exact T, U for beta & cov map
    let final_metrics = eval_at(ws, &mut scratch.etas_buf, &scratch.log_etas);
    ws.current_beta_into(&mut scratch.beta_buf)?;
    let etas = scratch.etas_buf.clone();
    Ok((etas, final_metrics))
}

/// Computes symmetric PSD square-root `S_perp (k_eff x k_eff)` satisfying
/// `S_perp * S_perp^T = I_{k_eff} - C_Q * C_Q^T` for exact GP two-stage bootstrap SE.
fn orthogonal_complement_cov_sqrt(c_q: &[f64], k_eff: usize, n_extra: usize) -> Result<Matrix> {
    let mut m = Matrix::identity(k_eff);
    for c in 0..n_extra {
        let col = &c_q[c * k_eff..(c + 1) * k_eff];
        for (i, &ci) in col.iter().enumerate().take(k_eff) {
            for (j, &cj) in col.iter().enumerate().take(k_eff).skip(i) {
                let v = m.get(i, j)? - ci * cj;
                m.set(i, j, v)?;
                if i != j {
                    m.set(j, i, v)?;
                }
            }
        }
    }
    let (eigvals, eigvecs) = symmetric_eigen_jacobi(&m)?;
    let mut factor = Matrix::zeros(k_eff, k_eff);
    for (col, &ev) in eigvals.iter().enumerate() {
        let s = ev.max(0.0).sqrt();
        for row in 0..k_eff {
            factor.set(row, col, eigvecs.get(row, col)? * s)?;
        }
    }
    Ok(factor)
}

/// Deterministic K-fold partition of `0..n` using unbiased Lemire rejection sampling.
fn make_cv_folds(n: usize, k_folds: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x517C_C1B7_2722_0A95);
    for i in (1..n).rev() {
        let j = rng.next_usize_below(i + 1);
        perm.swap(i, j);
    }
    let mut folds = vec![Vec::new(); k_folds];
    for (idx, item) in perm.into_iter().enumerate() {
        folds[idx % k_folds].push(item);
    }
    folds
}

fn subset_matrix_rows(m: &Matrix, indices: &[usize]) -> Result<Matrix> {
    let q = m.ncols();
    let mut data = Vec::with_capacity(indices.len() * q);
    for &r in indices {
        data.extend_from_slice(m.row(r)?);
    }
    Matrix::from_vec(indices.len(), q, data)
}

/// Selects `m` well-spread inducing points using deterministic farthest-first traversal
/// on a contiguous row-major `n x p` standardized covariate buffer, returning flat `m x p`.
fn select_inducing_points_flat(
    std_rows_flat: &[f64],
    n: usize,
    p: usize,
    m: usize,
) -> (Vec<f64>, usize) {
    let m = m.min(n).max(1);
    if m == n {
        return (std_rows_flat.to_vec(), m);
    }

    // Start from the observation closest to the origin
    let mut first = 0usize;
    let mut best_d0 = f64::INFINITY;
    for (i, row) in std_rows_flat.chunks_exact(p).enumerate() {
        let d2 = dot_unrolled4(row, row);
        if d2 < best_d0 {
            best_d0 = d2;
            first = i;
        }
    }

    let mut chosen = Vec::with_capacity(m);
    chosen.push(first);
    let mut min_dist2 = vec![f64::INFINITY; n];

    for _step in 1..m {
        let last = *chosen.last().unwrap_or(&0);
        let last_row = &std_rows_flat[last * p..(last + 1) * p];
        let mut next_idx = 0usize;
        let mut max_d2 = -1.0_f64;
        for (i, (row, min_d)) in std_rows_flat
            .chunks_exact(p)
            .zip(min_dist2.iter_mut())
            .enumerate()
        {
            let d2 = sq_dist_unrolled4(row, last_row);
            if d2 < *min_d {
                *min_d = d2;
            }
            if *min_d > max_d2 {
                max_d2 = *min_d;
                next_idx = i;
            }
        }
        chosen.push(next_idx);
    }

    let mut inducing_flat = Vec::with_capacity(m * p);
    for idx in chosen {
        inducing_flat.extend_from_slice(&std_rows_flat[idx * p..(idx + 1) * p]);
    }
    (inducing_flat, m)
}

/// Median pairwise Euclidean distance heuristic on a deterministic subsample of up to 250 rows.
fn estimate_gp_length_scale_flat(std_rows_flat: &[f64], n: usize, p: usize) -> f64 {
    let sample_n = n.min(250);
    let stride = (n / sample_n).max(1);
    let idxs: Vec<usize> = (0..n).step_by(stride).take(sample_n).collect();
    let mut dists = Vec::with_capacity(idxs.len() * (idxs.len().saturating_sub(1)) / 2);
    for a in 0..idxs.len() {
        let ra = &std_rows_flat[idxs[a] * p..(idxs[a] + 1) * p];
        for &ib in idxs.iter().skip(a + 1) {
            let rb = &std_rows_flat[ib * p..(ib + 1) * p];
            let d2 = sq_dist_unrolled4(ra, rb);
            if d2 > 0.0 {
                dists.push(d2.sqrt());
            }
        }
    }
    if dists.is_empty() {
        (p as f64).sqrt().max(1.0)
    } else {
        dists.sort_by(f64::total_cmp);
        dists[dists.len() / 2].max(1.0e-3)
    }
}

/// Pre-allocated per-worker scratch buffers for polynomial QR bootstrap SE.
struct BootstrapPolyScratch {
    g_boot_flat: Vec<f64>,
    z: Vec<f64>,
}

impl BootstrapPolyScratch {
    fn new(d_count: usize, n: usize, r: usize) -> Self {
        Self {
            g_boot_flat: vec![0.0; d_count * n],
            z: vec![0.0; r],
        }
    }
}

/// Parallel deterministic bootstrap SE for unpenalized polynomial QR EVPPI.
///
/// Uses pre-allocated flat per-thread workspaces and `axpy_unrolled4` (zero allocations inside
/// the bootstrap replicate loop). Deterministic across arbitrary thread counts.
#[allow(clippy::too_many_arguments)]
fn bootstrap_se_poly(
    q_thin_flat: &[f64],
    r: usize,
    n: usize,
    d_count: usize,
    inmb_mode: bool,
    target_strategies: &[usize],
    g_full_flat: &[f64],
    sigmas: &[f64],
    replicates: usize,
    boot_seed: u64,
    n_threads: usize,
) -> Result<f64> {
    if replicates < 2 || r == 0 {
        return Ok(0.0);
    }
    let threads = resolve_voi_threads(n_threads, replicates);
    let run_range = |start: usize, end: usize| -> Result<WelfordAccumulator> {
        let mut acc = WelfordAccumulator::new();
        let mut scratch = BootstrapPolyScratch::new(d_count, n, r);
        for b in start..end {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(boot_seed, b as u64));
            if inmb_mode {
                scratch.g_boot_flat[..n].fill(0.0);
            }
            for (t_idx, &d) in target_strategies.iter().enumerate() {
                let sig = sigmas[t_idx];
                for zj in &mut scratch.z {
                    *zj = sig * rng.next_standard_normal();
                }
                let dst = &mut scratch.g_boot_flat[d * n..(d + 1) * n];
                dst.copy_from_slice(&g_full_flat[d * n..(d + 1) * n]);
                for (j, &zj) in scratch.z.iter().enumerate() {
                    let q_col = &q_thin_flat[j * n..(j + 1) * n];
                    axpy_unrolled4(dst, zj, q_col);
                }
            }
            acc.push(evppi_from_fitted_flat(&scratch.g_boot_flat, d_count, n))?;
        }
        Ok(acc)
    };

    let merged = if threads <= 1 || replicates < 4 {
        run_range(0, replicates)?
    } else {
        let chunk = replicates.div_ceil(threads);
        let parts: Vec<Result<WelfordAccumulator>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .filter_map(|tid| {
                    let s = tid * chunk;
                    if s >= replicates {
                        None
                    } else {
                        let e = (s + chunk).min(replicates);
                        Some(scope.spawn(move || run_range(s, e)))
                    }
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err(MarkovceaError::InvalidParameter {
                        context: String::from("bootstrap_se_poly worker"),
                        detail: String::from("worker thread panicked"),
                    }),
                })
                .collect()
        });
        let mut combined = WelfordAccumulator::new();
        for p_res in parts {
            combined.merge(&p_res?);
        }
        combined
    };

    Ok(merged.std_dev().unwrap_or(0.0))
}

/// Pre-allocated per-worker scratch buffers for linear-basis (GAM / SoR GP) bootstrap SE.
struct BootstrapLinearScratch {
    g_boot_flat: Vec<f64>,
    z: Vec<f64>,
    z_lin: Vec<f64>,
    delta_coef: Vec<f64>,
    delta_g: Vec<f64>,
}

impl BootstrapLinearScratch {
    fn new(d_count: usize, n: usize, z_dim: usize, lin_r: usize, q: usize) -> Self {
        Self {
            g_boot_flat: vec![0.0; d_count * n],
            z: vec![0.0; z_dim],
            z_lin: vec![0.0; lin_r],
            delta_coef: vec![0.0; q],
            delta_g: vec![0.0; n],
        }
    }
}

/// Parallel deterministic bootstrap SE for penalized linear-basis (GAM or SoR GP) EVPPI.
///
/// Supports optional orthonormal linear-mean columns `q_lin_flat` (`lin_r` columns of length `n`)
/// for exact two-stage GP smoother uncertainty `Cov(Delta g) = sigma^2 H_tot H_tot^T`.
#[allow(clippy::too_many_arguments)]
fn bootstrap_se_linear_basis(
    basis: &Matrix,
    cov_factors: &[Matrix],
    q_lin_flat: Option<(&[f64], usize)>,
    n: usize,
    d_count: usize,
    inmb_mode: bool,
    target_strategies: &[usize],
    g_full_flat: &[f64],
    sigmas: &[f64],
    replicates: usize,
    boot_seed: u64,
    n_threads: usize,
) -> Result<f64> {
    if replicates < 2 || cov_factors.is_empty() {
        return Ok(0.0);
    }
    let q = basis.ncols();
    let z_dim = cov_factors[0].ncols();
    let lin_r = q_lin_flat.map_or(0, |(_, r)| r);
    let threads = resolve_voi_threads(n_threads, replicates);

    let run_range = |start: usize, end: usize| -> Result<WelfordAccumulator> {
        let mut acc = WelfordAccumulator::new();
        let mut scratch = BootstrapLinearScratch::new(d_count, n, z_dim, lin_r, q);

        for b in start..end {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(boot_seed, b as u64));
            if inmb_mode {
                scratch.g_boot_flat[..n].fill(0.0);
            }
            for (t_idx, &d) in target_strategies.iter().enumerate() {
                let sig = sigmas[t_idx];
                for zj in &mut scratch.z {
                    *zj = sig * rng.next_standard_normal();
                }
                cov_factors[t_idx].matvec_fast_into(&scratch.z, &mut scratch.delta_coef)?;
                basis.matvec_fast_into(&scratch.delta_coef, &mut scratch.delta_g)?;
                if let Some((ql_flat, r_lin)) = q_lin_flat {
                    for zl in scratch.z_lin.iter_mut().take(r_lin) {
                        *zl = sig * rng.next_standard_normal();
                    }
                    for (j, &zl) in scratch.z_lin.iter().enumerate().take(r_lin) {
                        axpy_unrolled4(&mut scratch.delta_g, zl, &ql_flat[j * n..(j + 1) * n]);
                    }
                }
                let base_col = &g_full_flat[d * n..(d + 1) * n];
                let dst = &mut scratch.g_boot_flat[d * n..(d + 1) * n];
                add_slices_unrolled4(dst, base_col, &scratch.delta_g);
            }
            acc.push(evppi_from_fitted_flat(&scratch.g_boot_flat, d_count, n))?;
        }
        Ok(acc)
    };

    let merged = if threads <= 1 || replicates < 4 {
        run_range(0, replicates)?
    } else {
        let chunk = replicates.div_ceil(threads);
        let parts: Vec<Result<WelfordAccumulator>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .filter_map(|tid| {
                    let s = tid * chunk;
                    if s >= replicates {
                        None
                    } else {
                        let e = (s + chunk).min(replicates);
                        Some(scope.spawn(move || run_range(s, e)))
                    }
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(res) => res,
                    Err(_) => Err(MarkovceaError::InvalidParameter {
                        context: String::from("bootstrap_se_linear_basis worker"),
                        detail: String::from("worker thread panicked"),
                    }),
                })
                .collect()
        });
        let mut combined = WelfordAccumulator::new();
        for p_res in parts {
            combined.merge(&p_res?);
        }
        combined
    };

    Ok(merged.std_dev().unwrap_or(0.0))
}

/// Coefficient layout for fused single-pass prediction + diagnostics + EVPPI evaluation.
enum FusedLinearCoeffs<'a> {
    /// Linear-in-WTP models (polynomial OLS, fixed-penalty GAM): `n_targets` contiguous rows of length `q`.
    SharedEC {
        beta_e: &'a [f64],
        beta_c: &'a [f64],
    },
    /// Per-WTP models (auto-GCV GAM): row-major `q x (k_wtp * n_targets)`.
    PerWtp { betas_t: &'a [f64] },
}

/// Fuses fitted-value evaluation, centered TSS/RSS diagnostics, and opportunity-loss EVPPI
/// across all WTP thresholds and targets into ONE cache-sequential parallel pass over `phi`,
/// avoiding materialization of `g_e`, `g_c`, `g_full`, and `y_lam` buffers (`O(k_wtp * n_targets)`
/// per-thread memory).
#[allow(clippy::too_many_arguments)]
fn eval_linear_models_fused(
    phi: &Matrix,
    target_e_flat: &[f64],
    target_c_flat: &[f64],
    mean_te: &[f64],
    mean_tc: &[f64],
    target_strategies: &[usize],
    d_count: usize,
    inmb_mode: bool,
    wtp_grid: &[f64],
    coeffs: FusedLinearCoeffs<'_>,
    edfs: &[f64],
    mut penalties: Vec<Vec<f64>>,
    evpi_res: &EvpiResult,
    pop_mult: Option<f64>,
    n_threads: usize,
) -> Vec<EvppiPoint> {
    let n = phi.nrows();
    let q = phi.ncols();
    let k_wtp = wtp_grid.len();
    let n_targets = target_strategies.len();
    let n_jobs = k_wtp * n_targets;
    let phi_slice = phi.as_slice();
    let phi_means = column_means_row_major_parallel(phi_slice, n, q, n_threads);

    struct FusedChunkStats {
        loss_sum: Vec<f64>,
        loss_comp: Vec<f64>,
        tss_sum: Vec<f64>,
        tss_comp: Vec<f64>,
        rss_sum: Vec<f64>,
        rss_comp: Vec<f64>,
    }

    let mut y_means = vec![0.0; n_jobs];
    let mut g_means = vec![0.0; n_jobs];
    for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
        let base = w_idx * n_targets;
        for t_idx in 0..n_targets {
            y_means[base + t_idx] = wtp * mean_te[t_idx] - mean_tc[t_idx];
        }
    }
    match coeffs {
        FusedLinearCoeffs::SharedEC { beta_e, beta_c } => {
            let mut mean_ge = vec![0.0; n_targets];
            let mut mean_gc = vec![0.0; n_targets];
            for t_idx in 0..n_targets {
                mean_ge[t_idx] = dot_unrolled4(&phi_means, &beta_e[t_idx * q..(t_idx + 1) * q]);
                mean_gc[t_idx] = dot_unrolled4(&phi_means, &beta_c[t_idx * q..(t_idx + 1) * q]);
            }
            for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
                let base = w_idx * n_targets;
                for t_idx in 0..n_targets {
                    g_means[base + t_idx] = wtp * mean_ge[t_idx] - mean_gc[t_idx];
                }
            }
        }
        FusedLinearCoeffs::PerWtp { betas_t } => {
            for (c, &pm) in phi_means.iter().enumerate() {
                if pm != 0.0 {
                    axpy_unrolled4(&mut g_means, pm, &betas_t[c * n_jobs..(c + 1) * n_jobs]);
                }
            }
        }
    }

    let mut opt_ds = vec![0usize; k_wtp];
    for (w_idx, opt_slot) in opt_ds.iter_mut().enumerate() {
        let base = w_idx * n_targets;
        let mut opt_d = if inmb_mode { 0 } else { target_strategies[0] };
        let mut best_mean = if inmb_mode { 0.0 } else { f64::NEG_INFINITY };
        for (t_idx, &d) in target_strategies.iter().enumerate() {
            let m = g_means[base + t_idx];
            if m > best_mean {
                best_mean = m;
                opt_d = d;
            }
        }
        *opt_slot = opt_d;
    }

    let run_chunk = |start: usize, end: usize| -> FusedChunkStats {
        let mut loss_sum = vec![0.0; k_wtp];
        let mut loss_comp = vec![0.0; k_wtp];
        let mut tss_sum = vec![0.0; n_jobs];
        let mut tss_comp = vec![0.0; n_jobs];
        let mut rss_sum = vec![0.0; n_jobs];
        let mut rss_comp = vec![0.0; n_jobs];
        let mut ge_row = vec![0.0; n_targets];
        let mut gc_row = vec![0.0; n_targets];
        let mut te_row = vec![0.0; n_targets];
        let mut tc_row = vec![0.0; n_targets];
        let mut g_row = vec![0.0; n_jobs];

        for i in start..end {
            let phi_row = &phi_slice[i * q..(i + 1) * q];
            for t_idx in 0..n_targets {
                te_row[t_idx] = target_e_flat[t_idx * n + i];
                tc_row[t_idx] = target_c_flat[t_idx * n + i];
            }
            match coeffs {
                FusedLinearCoeffs::SharedEC { beta_e, beta_c } => {
                    for t_idx in 0..n_targets {
                        let be = &beta_e[t_idx * q..(t_idx + 1) * q];
                        let bc = &beta_c[t_idx * q..(t_idx + 1) * q];
                        ge_row[t_idx] = dot_unrolled4(phi_row, be);
                        gc_row[t_idx] = dot_unrolled4(phi_row, bc);
                    }
                    for w_idx in 0..k_wtp {
                        let wtp = wtp_grid[w_idx];
                        let opt_d = opt_ds[w_idx];
                        let base = w_idx * n_targets;
                        let mut max_g = if inmb_mode { 0.0 } else { f64::NEG_INFINITY };
                        let mut opt_g = 0.0;
                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let j = base + t_idx;
                            let gi = wtp * ge_row[t_idx] - gc_row[t_idx];
                            if gi > max_g {
                                max_g = gi;
                            }
                            if d == opt_d {
                                opt_g = gi;
                            }
                            let yi = wtp * te_row[t_idx] - tc_row[t_idx];
                            let dy = yi - y_means[j];
                            let dr = yi - gi;
                            neumaier_push_nonneg(&mut tss_sum[j], &mut tss_comp[j], dy * dy);
                            neumaier_push_nonneg(&mut rss_sum[j], &mut rss_comp[j], dr * dr);
                        }
                        let loss = (max_g - opt_g).max(0.0);
                        neumaier_push_nonneg(&mut loss_sum[w_idx], &mut loss_comp[w_idx], loss);
                    }
                }
                FusedLinearCoeffs::PerWtp { betas_t } => {
                    g_row.fill(0.0);
                    for (c, &pv) in phi_row.iter().enumerate() {
                        if pv != 0.0 {
                            axpy_unrolled4(&mut g_row, pv, &betas_t[c * n_jobs..(c + 1) * n_jobs]);
                        }
                    }
                    for w_idx in 0..k_wtp {
                        let wtp = wtp_grid[w_idx];
                        let opt_d = opt_ds[w_idx];
                        let base = w_idx * n_targets;
                        let mut max_g = if inmb_mode { 0.0 } else { f64::NEG_INFINITY };
                        let mut opt_g = 0.0;
                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let j = base + t_idx;
                            let gi = g_row[j];
                            if gi > max_g {
                                max_g = gi;
                            }
                            if d == opt_d {
                                opt_g = gi;
                            }
                            let yi = wtp * te_row[t_idx] - tc_row[t_idx];
                            let dy = yi - y_means[j];
                            let dr = yi - gi;
                            neumaier_push_nonneg(&mut tss_sum[j], &mut tss_comp[j], dy * dy);
                            neumaier_push_nonneg(&mut rss_sum[j], &mut rss_comp[j], dr * dr);
                        }
                        let loss = (max_g - opt_g).max(0.0);
                        neumaier_push_nonneg(&mut loss_sum[w_idx], &mut loss_comp[w_idx], loss);
                    }
                }
            }
        }
        FusedChunkStats {
            loss_sum,
            loss_comp,
            tss_sum,
            tss_comp,
            rss_sum,
            rss_comp,
        }
    };

    let threads = resolve_voi_threads(n_threads, (n / 2048).max(1));
    let merged = if threads <= 1 || n < 4096 {
        run_chunk(0, n)
    } else {
        let rows_per = n.div_ceil(threads);
        let parts: Vec<FusedChunkStats> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .filter_map(|tid| {
                    let s = tid * rows_per;
                    if s >= n {
                        None
                    } else {
                        let e = (s + rows_per).min(n);
                        Some(scope.spawn(move || run_chunk(s, e)))
                    }
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        let mut ls = vec![0.0; k_wtp];
        let mut lc = vec![0.0; k_wtp];
        let mut ts = vec![0.0; n_jobs];
        let mut tc = vec![0.0; n_jobs];
        let mut rs = vec![0.0; n_jobs];
        let mut rc = vec![0.0; n_jobs];
        for part in parts {
            for w in 0..k_wtp {
                neumaier_push_nonneg(&mut ls[w], &mut lc[w], part.loss_sum[w] + part.loss_comp[w]);
            }
            for j in 0..n_jobs {
                neumaier_push_nonneg(&mut ts[j], &mut tc[j], part.tss_sum[j] + part.tss_comp[j]);
                neumaier_push_nonneg(&mut rs[j], &mut rc[j], part.rss_sum[j] + part.rss_comp[j]);
            }
        }
        FusedChunkStats {
            loss_sum: ls,
            loss_comp: lc,
            tss_sum: ts,
            tss_comp: tc,
            rss_sum: rs,
            rss_comp: rc,
        }
    };

    let _ = d_count;
    let n_f = n as f64;
    let inv_n = 1.0 / n_f;
    let mut points = Vec::with_capacity(k_wtp);
    let mut pen_iter = penalties.drain(..);
    for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
        let base = w_idx * n_targets;
        let mut diags = Vec::with_capacity(n_targets);
        for (t_idx, &d) in target_strategies.iter().enumerate() {
            let j = base + t_idx;
            let tss = merged.tss_sum[j] + merged.tss_comp[j];
            let rss = merged.rss_sum[j] + merged.rss_comp[j];
            let edf = edfs[j];
            let r_squared = if tss > 0.0 {
                (1.0 - rss / tss).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let residual_df = (n_f - edf).max(0.0);
            let adj_r_squared = if tss > 0.0 && residual_df > 0.0 && n > 1 {
                1.0 - (rss / residual_df) / (tss / (n_f - 1.0))
            } else {
                r_squared
            };
            let gcv_score = if residual_df > 1.0e-12 {
                n_f * rss / (residual_df * residual_df)
            } else {
                f64::INFINITY
            };
            let sel_pen = pen_iter.next().unwrap_or_default();
            diags.push(EvppiRegressionDiagnostics {
                strategy_index: d,
                r_squared,
                adj_r_squared,
                edf,
                residual_df,
                gcv_score,
                selected_penalties: sel_pen,
            });
        }
        let evppi = ((merged.loss_sum[w_idx] + merged.loss_comp[w_idx]) * inv_n).max(0.0);
        let evpi = evpi_res.points[w_idx].evpi;
        let ratio = if evpi > 0.0 { evppi / evpi } else { 0.0 };
        points.push(EvppiPoint {
            wtp,
            evppi,
            evpi,
            evppi_to_evpi_ratio: ratio,
            standard_error: None,
            cv_evppi: None,
            population_evppi: pop_mult.map(|m| evppi * m),
            diagnostics: diags,
        });
    }
    points
}

/// Computes Strong, Oakley & Brennan (2014) regression-based EVPPI across `wtp_grid`.
pub fn compute_evppi(
    draws: &PsaDraws,
    wtp_grid: &[f64],
    config: &EvppiConfig,
) -> Result<EvppiResult> {
    compute_evppi_with_threads(draws, wtp_grid, config, 0)
}

/// Multi-core Strong, Oakley & Brennan (2014) regression-based EVPPI across `wtp_grid`
/// via `std::thread::scope` (`0` auto-detects available CPU cores).
pub fn compute_evppi_with_threads(
    draws: &PsaDraws,
    wtp_grid: &[f64],
    config: &EvppiConfig,
    n_threads: usize,
) -> Result<EvppiResult> {
    if wtp_grid.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_evppi::wtp_grid"),
        });
    }
    if config.parameter_indices.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_evppi::parameter_indices"),
        });
    }
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    if n < 2 || d_count == 0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("compute_evppi::draws"),
            detail: format!("require n >= 2 and D >= 1, got n={n}, D={d_count}"),
        });
    }
    if config.cv_folds == 1 || config.cv_folds > n {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("EvppiConfig::cv_folds"),
            detail: format!("cv_folds must be 0 or in [2, {n}], got {}", config.cv_folds),
        });
    }

    let pop_mult = match &config.population {
        Some(cfg) => Some(cfg.effective_population()?),
        None => None,
    };

    // Exact EVPI for ratio and upper-bound verification (multi-core)
    let evpi_res = compute_evpi_with_threads(draws, wtp_grid, None, n_threads)?;
    let (std_cols_flat, p_active, parameter_names) =
        extract_standardized_covariates_flat(draws, &config.parameter_indices)?;

    // All selected parameters are constant -> exact EVPPI = 0
    if p_active == 0 || d_count == 1 {
        let points = evpi_res
            .points
            .iter()
            .map(|ep| EvppiPoint {
                wtp: ep.wtp,
                evppi: 0.0,
                evpi: ep.evpi,
                evppi_to_evpi_ratio: 0.0,
                standard_error: if config.bootstrap_replicates > 0 {
                    Some(0.0)
                } else {
                    None
                },
                cv_evppi: if config.cv_folds >= 2 {
                    Some(0.0)
                } else {
                    None
                },
                population_evppi: pop_mult.map(|_| 0.0),
                diagnostics: Vec::new(),
            })
            .collect();
        return Ok(EvppiResult {
            parameter_names,
            n_draws: n,
            points,
        });
    }

    // Extract target E and C columns into contiguous flat buffers (n_targets * n)
    let inmb_mode = config.use_incremental_nmb && d_count > 1;
    let target_strategies: Vec<usize> = if inmb_mode {
        (1..d_count).collect()
    } else {
        (0..d_count).collect()
    };
    let n_targets = target_strategies.len();
    let c_slice = draws.costs.as_slice();
    let e_slice = draws.qalys.as_slice();

    let mut target_e_flat = vec![0.0; n_targets * n];
    let mut target_c_flat = vec![0.0; n_targets * n];
    for (t_idx, &d) in target_strategies.iter().enumerate() {
        let te = &mut target_e_flat[t_idx * n..(t_idx + 1) * n];
        let tc = &mut target_c_flat[t_idx * n..(t_idx + 1) * n];
        if inmb_mode {
            for i in 0..n {
                let base = i * d_count;
                te[i] = e_slice[base + d] - e_slice[base];
                tc[i] = c_slice[base + d] - c_slice[base];
            }
        } else {
            for i in 0..n {
                let base = i * d_count;
                te[i] = e_slice[base + d];
                tc[i] = c_slice[base + d];
            }
        }
    }

    match &config.method {
        EvppiMethod::Polynomial { degree } => {
            if *degree == 0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("EvppiMethod::Polynomial::degree"),
                    detail: String::from("polynomial degree must be >= 1"),
                });
            }
            let phi = build_polynomial_design(&std_cols_flat, n, p_active, *degree, n_threads)?;
            let k_wtp = wtp_grid.len();
            if n >= 4096
                && config.bootstrap_replicates == 0
                && config.cv_folds == 0
                && k_wtp * n_targets <= 256
            {
                let tsqr = TallSkinnyQr::reduce_parallel(
                    &phi,
                    &target_e_flat,
                    &target_c_flat,
                    n_targets,
                    &[],
                    0,
                    n_threads,
                )?;
                let r_mat = tsqr.r_as_matrix();
                let qr_r = QrFactorization::factor(&r_mat)?;
                let rank = qr_r.rank();
                let k_eff = tsqr.k_eff;
                let q = phi.ncols();
                let mut beta_e = vec![0.0; n_targets * q];
                let mut beta_c = vec![0.0; n_targets * q];
                for t in 0..n_targets {
                    let sol_e = qr_r.solve(&tsqr.z_e[t * k_eff..(t + 1) * k_eff])?;
                    let sol_c = qr_r.solve(&tsqr.z_c[t * k_eff..(t + 1) * k_eff])?;
                    beta_e[t * q..(t + 1) * q].copy_from_slice(&sol_e.coefficients);
                    beta_c[t * q..(t + 1) * q].copy_from_slice(&sol_c.coefficients);
                }
                let mean_e_all = column_means_row_major_parallel(e_slice, n, d_count, n_threads);
                let mean_c_all = column_means_row_major_parallel(c_slice, n, d_count, n_threads);
                let mut mean_te = Vec::with_capacity(n_targets);
                let mut mean_tc = Vec::with_capacity(n_targets);
                for &d in &target_strategies {
                    if inmb_mode {
                        mean_te.push(mean_e_all[d] - mean_e_all[0]);
                        mean_tc.push(mean_c_all[d] - mean_c_all[0]);
                    } else {
                        mean_te.push(mean_e_all[d]);
                        mean_tc.push(mean_c_all[d]);
                    }
                }
                let edfs = vec![rank as f64; k_wtp * n_targets];
                let points = eval_linear_models_fused(
                    &phi,
                    &target_e_flat,
                    &target_c_flat,
                    &mean_te,
                    &mean_tc,
                    &target_strategies,
                    d_count,
                    inmb_mode,
                    wtp_grid,
                    FusedLinearCoeffs::SharedEC {
                        beta_e: &beta_e,
                        beta_c: &beta_c,
                    },
                    &edfs,
                    Vec::new(),
                    &evpi_res,
                    pop_mult,
                    n_threads,
                );
                return Ok(EvppiResult {
                    parameter_names,
                    n_draws: n,
                    points,
                });
            }

            let mut g_e_flat = vec![0.0; n_targets * n];
            let mut g_c_flat = vec![0.0; n_targets * n];

            let (r, q_thin_flat): (usize, Option<Vec<f64>>) =
                if n >= 4096 && config.bootstrap_replicates == 0 {
                    // Multi-core TSQR reduction: Phi = Q_1 R_1, followed by rank-revealing pivoted QR on tiny R_1
                    let tsqr = TallSkinnyQr::reduce_parallel(
                        &phi,
                        &target_e_flat,
                        &target_c_flat,
                        n_targets,
                        &[],
                        0,
                        n_threads,
                    )?;
                    let r_mat = tsqr.r_as_matrix();
                    let qr_r = QrFactorization::factor(&r_mat)?;
                    let rank = qr_r.rank();
                    let k_eff = tsqr.k_eff;
                    for t in 0..n_targets {
                        let sol_e = qr_r.solve(&tsqr.z_e[t * k_eff..(t + 1) * k_eff])?;
                        let sol_c = qr_r.solve(&tsqr.z_c[t * k_eff..(t + 1) * k_eff])?;
                        phi.matvec_fast_parallel_into(
                            &sol_e.coefficients,
                            &mut g_e_flat[t * n..(t + 1) * n],
                            n_threads,
                        )?;
                        phi.matvec_fast_parallel_into(
                            &sol_c.coefficients,
                            &mut g_c_flat[t * n..(t + 1) * n],
                            n_threads,
                        )?;
                    }
                    (rank, None)
                } else {
                    let qr = QrFactorization::factor(&phi)?;
                    let rank = qr.rank();
                    let mut work_qty = vec![0.0; n];
                    for t in 0..n_targets {
                        qr.project_into(
                            &target_e_flat[t * n..(t + 1) * n],
                            &mut work_qty,
                            &mut g_e_flat[t * n..(t + 1) * n],
                        )?;
                        qr.project_into(
                            &target_c_flat[t * n..(t + 1) * n],
                            &mut work_qty,
                            &mut g_c_flat[t * n..(t + 1) * n],
                        )?;
                    }
                    let q_flat = if config.bootstrap_replicates > 0 && rank > 0 {
                        let mut flat = vec![0.0; rank * n];
                        let mut e_vec = vec![0.0; rank];
                        for j in 0..rank {
                            e_vec[j] = 1.0;
                            qr.apply_q_thin_into(&e_vec, &mut flat[j * n..(j + 1) * n])?;
                            e_vec[j] = 0.0;
                        }
                        Some(flat)
                    } else {
                        None
                    };
                    (rank, q_flat)
                };

            // Optional K-fold out-of-sample CV predictions (factored once across all WTPs)
            type OosFlatPredictions = (Vec<f64>, Vec<f64>);
            let cv_oos: Option<OosFlatPredictions> = if config.cv_folds >= 2 {
                let folds = make_cv_folds(n, config.cv_folds, config.seed);
                let mut oos_e = vec![0.0; n_targets * n];
                let mut oos_c = vec![0.0; n_targets * n];

                for k in 0..config.cv_folds {
                    let mut train_idx = Vec::with_capacity(n - folds[k].len());
                    for (f_idx, fold) in folds.iter().enumerate() {
                        if f_idx != k {
                            train_idx.extend_from_slice(fold);
                        }
                    }
                    let val_idx = &folds[k];
                    let phi_tr = subset_matrix_rows(&phi, &train_idx)?;
                    let phi_va = subset_matrix_rows(&phi, val_idx)?;
                    let qr_tr = QrFactorization::factor(&phi_tr)?;

                    let mut y_tr_e = vec![0.0; train_idx.len()];
                    let mut y_tr_c = vec![0.0; train_idx.len()];
                    let mut pred_e = vec![0.0; val_idx.len()];
                    let mut pred_c = vec![0.0; val_idx.len()];
                    for t in 0..n_targets {
                        let te = &target_e_flat[t * n..(t + 1) * n];
                        let tc = &target_c_flat[t * n..(t + 1) * n];
                        for (pos, &row) in train_idx.iter().enumerate() {
                            y_tr_e[pos] = te[row];
                            y_tr_c[pos] = tc[row];
                        }
                        let sol_e = qr_tr.solve(&y_tr_e)?;
                        let sol_c = qr_tr.solve(&y_tr_c)?;
                        phi_va.matvec_fast_into(&sol_e.coefficients, &mut pred_e)?;
                        phi_va.matvec_fast_into(&sol_c.coefficients, &mut pred_c)?;
                        let oe = &mut oos_e[t * n..(t + 1) * n];
                        let oc = &mut oos_c[t * n..(t + 1) * n];
                        for (pos, &row) in val_idx.iter().enumerate() {
                            oe[row] = pred_e[pos];
                            oc[row] = pred_c[pos];
                        }
                    }
                }
                Some((oos_e, oos_c))
            } else {
                None
            };

            let eval_poly_wtp_chunk =
                |w_start: usize, w_end: usize, inner_threads: usize| -> Result<Vec<EvppiPoint>> {
                    let mut g_full_flat = vec![0.0; d_count * n];
                    let mut y_lam = vec![0.0; n];
                    let mut g_oos_flat = if cv_oos.is_some() {
                        vec![0.0; d_count * n]
                    } else {
                        Vec::new()
                    };
                    let mut sigmas = vec![0.0; n_targets];
                    let mut out = Vec::with_capacity(w_end - w_start);

                    for (local_off, &wtp) in wtp_grid[w_start..w_end].iter().enumerate() {
                        let w_idx = w_start + local_off;
                        if inmb_mode {
                            g_full_flat[..n].fill(0.0);
                        }
                        let mut diags = Vec::with_capacity(n_targets);

                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                            let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                            let ge = &g_e_flat[t_idx * n..(t_idx + 1) * n];
                            let gc = &g_c_flat[t_idx * n..(t_idx + 1) * n];
                            let gd = &mut g_full_flat[d * n..(d + 1) * n];

                            linear_comb_wtp_unrolled4(&mut y_lam, wtp, te, tc);
                            linear_comb_wtp_unrolled4(gd, wtp, ge, gc);

                            let diag = build_diagnostics(&y_lam, gd, r as f64, d, Vec::new());
                            let rss = if diag.residual_df > 0.0 && diag.gcv_score.is_finite() {
                                diag.gcv_score * diag.residual_df * diag.residual_df / (n as f64)
                            } else {
                                0.0
                            };
                            sigmas[t_idx] = if diag.residual_df > 0.0 {
                                (rss / diag.residual_df).sqrt()
                            } else {
                                0.0
                            };
                            diags.push(diag);
                        }

                        let evppi = evppi_from_fitted_flat(&g_full_flat, d_count, n);
                        let evpi = evpi_res.points[w_idx].evpi;
                        let ratio = if evpi > 0.0 { evppi / evpi } else { 0.0 };

                        let standard_error = if let Some(ref q_flat) = q_thin_flat {
                            let w_seed = seed_for_index(config.seed, w_idx as u64);
                            Some(bootstrap_se_poly(
                                q_flat,
                                r,
                                n,
                                d_count,
                                inmb_mode,
                                &target_strategies,
                                &g_full_flat,
                                &sigmas,
                                config.bootstrap_replicates,
                                w_seed,
                                inner_threads,
                            )?)
                        } else {
                            None
                        };

                        let cv_evppi = if let Some((ref oos_e, ref oos_c)) = cv_oos {
                            if inmb_mode {
                                g_oos_flat[..n].fill(0.0);
                            }
                            for (t_idx, &d) in target_strategies.iter().enumerate() {
                                linear_comb_wtp_unrolled4(
                                    &mut g_oos_flat[d * n..(d + 1) * n],
                                    wtp,
                                    &oos_e[t_idx * n..(t_idx + 1) * n],
                                    &oos_c[t_idx * n..(t_idx + 1) * n],
                                );
                            }
                            Some(evppi_from_fitted_flat(&g_oos_flat, d_count, n))
                        } else {
                            None
                        };

                        out.push(EvppiPoint {
                            wtp,
                            evppi,
                            evpi,
                            evppi_to_evpi_ratio: ratio,
                            standard_error,
                            cv_evppi,
                            population_evppi: pop_mult.map(|m| evppi * m),
                            diagnostics: diags,
                        });
                    }
                    Ok(out)
                };

            let k_wtp = wtp_grid.len();
            let wtp_threads = resolve_voi_threads(n_threads, k_wtp);
            let points = if wtp_threads <= 1 || k_wtp < 2 || n * k_wtp < 16_384 {
                eval_poly_wtp_chunk(0, k_wtp, n_threads)?
            } else {
                let total_threads = resolve_voi_threads(n_threads, k_wtp.max(1));
                let inner_threads = (total_threads / wtp_threads).max(1);
                let chunk = k_wtp.div_ceil(wtp_threads);
                let parts: Vec<Result<Vec<EvppiPoint>>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..wtp_threads)
                        .filter_map(|tid| {
                            let s = tid * chunk;
                            if s >= k_wtp {
                                None
                            } else {
                                let e = (s + chunk).min(k_wtp);
                                Some(scope.spawn(move || eval_poly_wtp_chunk(s, e, inner_threads)))
                            }
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(res) => res,
                            Err(_) => Err(MarkovceaError::InvalidParameter {
                                context: String::from("compute_evppi poly WTP worker"),
                                detail: String::from("worker thread panicked"),
                            }),
                        })
                        .collect()
                });
                let mut all = Vec::with_capacity(k_wtp);
                for p_res in parts {
                    all.extend(p_res?);
                }
                all
            };

            Ok(EvppiResult {
                parameter_names,
                n_draws: n,
                points,
            })
        }

        EvppiMethod::GamSpline {
            n_knots,
            penalty,
            auto_gcv,
            include_interactions,
        } => {
            if *n_knots < 4 {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("EvppiMethod::GamSpline::n_knots"),
                    detail: format!("n_knots must be >= 4, got {n_knots}"),
                });
            }
            if !penalty.is_finite() || *penalty < 0.0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("EvppiMethod::GamSpline::penalty"),
                    detail: format!("penalty must be finite and >= 0, got {penalty}"),
                });
            }

            let (phi, pen_roots) = build_gam_design_and_penalty_roots(
                &std_cols_flat,
                n,
                p_active,
                *n_knots,
                *include_interactions,
                n_threads,
            )?;
            let tsqr = TallSkinnyQr::reduce_parallel(
                &phi,
                &target_e_flat,
                &target_c_flat,
                n_targets,
                &[],
                0,
                n_threads,
            )?;
            let k_eff = tsqr.k_eff;
            let q = phi.ncols();
            let k_wtp = wtp_grid.len();
            let use_fused = config.bootstrap_replicates == 0
                && config.cv_folds == 0
                && k_wtp * n_targets <= 256;

            // Fixed-penalty fast path: factor once and precompute fitted E and C into flat buffers
            // (skipped when the fused single-pass evaluator handles prediction directly)
            let fixed_precomp = if !auto_gcv && !use_fused {
                let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);
                let etas = vec![*penalty; pen_roots.len()];
                qr_ws.factor_augmented(&tsqr, &pen_roots, &etas, QR_RIDGE_JITTER_SQRT);
                let mut g_e_flat = vec![0.0; n_targets * n];
                let mut g_c_flat = vec![0.0; n_targets * n];
                let mut beta_buf = vec![0.0; q];
                let mut fixed_edf = 0.0;
                for t in 0..n_targets {
                    let ze = &tsqr.z_e[t * k_eff..(t + 1) * k_eff];
                    let zc = &tsqr.z_c[t * k_eff..(t + 1) * k_eff];
                    let ev_e = qr_ws.evaluate_current(n, ze, 0.0, 0.0, &[], 0);
                    fixed_edf = ev_e.edf;
                    qr_ws.current_beta_into(&mut beta_buf)?;
                    phi.matvec_fast_parallel_into(
                        &beta_buf,
                        &mut g_e_flat[t * n..(t + 1) * n],
                        n_threads,
                    )?;
                    let _ = qr_ws.evaluate_current(n, zc, 0.0, 0.0, &[], 0);
                    qr_ws.current_beta_into(&mut beta_buf)?;
                    phi.matvec_fast_parallel_into(
                        &beta_buf,
                        &mut g_c_flat[t * n..(t + 1) * n],
                        n_threads,
                    )?;
                }
                let cov_map = if config.bootstrap_replicates > 0 {
                    Some(qr_ws.extract_beta_from_qt_map()?)
                } else {
                    None
                };
                Some((g_e_flat, g_c_flat, fixed_edf, etas, cov_map))
            } else {
                None
            };

            // Auto-GCV: solve all (k_wtp * n_targets) independent GCV optimizations in parallel
            // with one pre-allocated QrRidgeWorkspace + GcvScratch per worker thread (zero inner allocs)
            let auto_fits: Option<Vec<PenalizedFitOut>> = if *auto_gcv {
                let total_jobs = k_wtp * n_targets;
                let fit_threads = resolve_voi_threads(n_threads, total_jobs);
                let run_fit_chunk =
                    |j_start: usize, j_end: usize| -> Result<Vec<PenalizedFitOut>> {
                        let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);
                        let mut gcv_scratch = GcvScratch::new(pen_roots.len(), q);
                        let mut z_lam = vec![0.0; k_eff];
                        let mut out = Vec::with_capacity(j_end - j_start);
                        for job in j_start..j_end {
                            let w_idx = job / n_targets;
                            let t_idx = job % n_targets;
                            let wtp = wtp_grid[w_idx];
                            tsqr.fill_z_for_wtp(t_idx, wtp, &mut z_lam);
                            let rss_perp = tsqr.rss_perp_for_wtp(t_idx, wtp);
                            let (etas, metrics) = optimize_gcv_qr_with_scratch(
                                &tsqr,
                                &pen_roots,
                                &mut qr_ws,
                                &mut gcv_scratch,
                                &z_lam,
                                rss_perp,
                                n,
                                0.0,
                                &[],
                                0,
                            )?;
                            let cov_map = if config.bootstrap_replicates > 0 {
                                Some(qr_ws.extract_beta_from_qt_map()?)
                            } else {
                                None
                            };
                            out.push(PenalizedFitOut {
                                etas,
                                beta: gcv_scratch.beta_buf.clone(),
                                edf: metrics.edf,
                                cov_map,
                            });
                        }
                        Ok(out)
                    };

                let fits = if fit_threads <= 1 || total_jobs < 2 {
                    run_fit_chunk(0, total_jobs)?
                } else {
                    let chunk = total_jobs.div_ceil(fit_threads);
                    let parts: Vec<Result<Vec<PenalizedFitOut>>> = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..fit_threads)
                            .filter_map(|tid| {
                                let s = tid * chunk;
                                if s >= total_jobs {
                                    None
                                } else {
                                    let e = (s + chunk).min(total_jobs);
                                    Some(scope.spawn(move || run_fit_chunk(s, e)))
                                }
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| match h.join() {
                                Ok(res) => res,
                                Err(_) => Err(MarkovceaError::InvalidParameter {
                                    context: String::from("compute_evppi GAM GCV worker"),
                                    detail: String::from("worker thread panicked"),
                                }),
                            })
                            .collect()
                    });
                    let mut merged = Vec::with_capacity(total_jobs);
                    for p_res in parts {
                        merged.extend(p_res?);
                    }
                    merged
                };
                Some(fits)
            } else {
                None
            };

            // Precompute per-fold TSQR reductions once across all WTPs when K-fold CV is requested
            if use_fused {
                let mean_e_all = column_means_row_major_parallel(e_slice, n, d_count, n_threads);
                let mean_c_all = column_means_row_major_parallel(c_slice, n, d_count, n_threads);
                let mut mean_te = Vec::with_capacity(n_targets);
                let mut mean_tc = Vec::with_capacity(n_targets);
                for &d in &target_strategies {
                    if inmb_mode {
                        mean_te.push(mean_e_all[d] - mean_e_all[0]);
                        mean_tc.push(mean_c_all[d] - mean_c_all[0]);
                    } else {
                        mean_te.push(mean_e_all[d]);
                        mean_tc.push(mean_c_all[d]);
                    }
                }
                let n_jobs = k_wtp * n_targets;
                let points = if let Some(ref fits) = auto_fits {
                    let mut betas_t = vec![0.0; q * n_jobs];
                    let mut edfs = Vec::with_capacity(n_jobs);
                    let mut pens = Vec::with_capacity(n_jobs);
                    for (job, fit) in fits.iter().enumerate() {
                        for (c, &bv) in fit.beta.iter().enumerate() {
                            betas_t[c * n_jobs + job] = bv;
                        }
                        edfs.push(fit.edf);
                        pens.push(fit.etas.clone());
                    }
                    eval_linear_models_fused(
                        &phi,
                        &target_e_flat,
                        &target_c_flat,
                        &mean_te,
                        &mean_tc,
                        &target_strategies,
                        d_count,
                        inmb_mode,
                        wtp_grid,
                        FusedLinearCoeffs::PerWtp { betas_t: &betas_t },
                        &edfs,
                        pens,
                        &evpi_res,
                        pop_mult,
                        n_threads,
                    )
                } else {
                    let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);
                    let etas = vec![*penalty; pen_roots.len()];
                    qr_ws.factor_augmented(&tsqr, &pen_roots, &etas, QR_RIDGE_JITTER_SQRT);
                    let mut beta_e = vec![0.0; n_targets * q];
                    let mut beta_c = vec![0.0; n_targets * q];
                    let mut fixed_edf = 0.0;
                    for t in 0..n_targets {
                        let ze = &tsqr.z_e[t * k_eff..(t + 1) * k_eff];
                        let zc = &tsqr.z_c[t * k_eff..(t + 1) * k_eff];
                        fixed_edf = qr_ws.evaluate_current(n, ze, 0.0, 0.0, &[], 0).edf;
                        qr_ws.current_beta_into(&mut beta_e[t * q..(t + 1) * q])?;
                        let _ = qr_ws.evaluate_current(n, zc, 0.0, 0.0, &[], 0);
                        qr_ws.current_beta_into(&mut beta_c[t * q..(t + 1) * q])?;
                    }
                    let edfs = vec![fixed_edf; n_jobs];
                    let pens = vec![etas; n_jobs];
                    eval_linear_models_fused(
                        &phi,
                        &target_e_flat,
                        &target_c_flat,
                        &mean_te,
                        &mean_tc,
                        &target_strategies,
                        d_count,
                        inmb_mode,
                        wtp_grid,
                        FusedLinearCoeffs::SharedEC {
                            beta_e: &beta_e,
                            beta_c: &beta_c,
                        },
                        &edfs,
                        pens,
                        &evpi_res,
                        pop_mult,
                        n_threads,
                    )
                };
                return Ok(EvppiResult {
                    parameter_names,
                    n_draws: n,
                    points,
                });
            }

            let mut cv_folds_precomp = if config.cv_folds >= 2 {
                let folds = make_cv_folds(n, config.cv_folds, config.seed);
                let mut fold_data = Vec::with_capacity(config.cv_folds);
                for k in 0..config.cv_folds {
                    let mut train_idx = Vec::with_capacity(n - folds[k].len());
                    for (f_idx, fold) in folds.iter().enumerate() {
                        if f_idx != k {
                            train_idx.extend_from_slice(fold);
                        }
                    }
                    let val_idx = folds[k].clone();
                    let n_tr = train_idx.len();
                    let phi_tr = subset_matrix_rows(&phi, &train_idx)?;
                    let phi_va = subset_matrix_rows(&phi, &val_idx)?;
                    let mut tr_e = vec![0.0; n_targets * n_tr];
                    let mut tr_c = vec![0.0; n_targets * n_tr];
                    for t in 0..n_targets {
                        let te = &target_e_flat[t * n..(t + 1) * n];
                        let tc = &target_c_flat[t * n..(t + 1) * n];
                        let dst_e = &mut tr_e[t * n_tr..(t + 1) * n_tr];
                        let dst_c = &mut tr_c[t * n_tr..(t + 1) * n_tr];
                        for (pos, &row) in train_idx.iter().enumerate() {
                            dst_e[pos] = te[row];
                            dst_c[pos] = tc[row];
                        }
                    }
                    let tsqr_tr = TallSkinnyQr::reduce_parallel(
                        &phi_tr,
                        &tr_e,
                        &tr_c,
                        n_targets,
                        &[],
                        0,
                        n_threads,
                    )?;
                    let ws_tr = QrRidgeWorkspace::new(&tsqr_tr, &pen_roots);
                    fold_data.push((val_idx, n_tr, phi_va, tsqr_tr, ws_tr));
                }
                Some(fold_data)
            } else {
                None
            };

            let points = if cv_folds_precomp.is_none() {
                // Parallel WTP assembly with zero inner-loop heap allocations
                let eval_gam_wtp_chunk = |w_start: usize,
                                          w_end: usize,
                                          inner_threads: usize|
                 -> Result<Vec<EvppiPoint>> {
                    let mut g_full_flat = vec![0.0; d_count * n];
                    let mut y_lam = vec![0.0; n];
                    let mut sigmas = vec![0.0; n_targets];
                    let mut out = Vec::with_capacity(w_end - w_start);

                    for (local_off, &wtp) in wtp_grid[w_start..w_end].iter().enumerate() {
                        let w_idx = w_start + local_off;
                        if inmb_mode {
                            g_full_flat[..n].fill(0.0);
                        }
                        let mut diags = Vec::with_capacity(n_targets);
                        let mut cov_factors: Vec<Matrix> = Vec::with_capacity(n_targets);

                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                            let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                            linear_comb_wtp_unrolled4(&mut y_lam, wtp, te, tc);

                            let gd = &mut g_full_flat[d * n..(d + 1) * n];
                            let (edf_d, etas_d) = if let Some((
                                ref g_e_flat,
                                ref g_c_flat,
                                fixed_edf,
                                ref etas,
                                ref shared_cov,
                            )) = fixed_precomp
                            {
                                linear_comb_wtp_unrolled4(
                                    gd,
                                    wtp,
                                    &g_e_flat[t_idx * n..(t_idx + 1) * n],
                                    &g_c_flat[t_idx * n..(t_idx + 1) * n],
                                );
                                if let Some(ref cov_m) = shared_cov {
                                    cov_factors.push(cov_m.clone());
                                }
                                (fixed_edf, etas.clone())
                            } else {
                                let fit = &auto_fits.as_ref().unwrap()[w_idx * n_targets + t_idx];
                                phi.matvec_fast_parallel_into(&fit.beta, gd, inner_threads)?;
                                if let Some(ref cov_m) = fit.cov_map {
                                    cov_factors.push(cov_m.clone());
                                }
                                (fit.edf, fit.etas.clone())
                            };

                            let diag = build_diagnostics(&y_lam, gd, edf_d, d, etas_d);
                            let rss = if diag.residual_df > 0.0 && diag.gcv_score.is_finite() {
                                diag.gcv_score * diag.residual_df * diag.residual_df / (n as f64)
                            } else {
                                0.0
                            };
                            sigmas[t_idx] = if diag.residual_df > 0.0 {
                                (rss / diag.residual_df).sqrt()
                            } else {
                                0.0
                            };
                            diags.push(diag);
                        }

                        let evppi = evppi_from_fitted_flat(&g_full_flat, d_count, n);
                        let evpi = evpi_res.points[w_idx].evpi;
                        let ratio = if evpi > 0.0 { evppi / evpi } else { 0.0 };

                        let standard_error = if config.bootstrap_replicates > 0 {
                            let w_seed = seed_for_index(config.seed, w_idx as u64);
                            Some(bootstrap_se_linear_basis(
                                &phi,
                                &cov_factors,
                                None,
                                n,
                                d_count,
                                inmb_mode,
                                &target_strategies,
                                &g_full_flat,
                                &sigmas,
                                config.bootstrap_replicates,
                                w_seed,
                                inner_threads,
                            )?)
                        } else {
                            None
                        };

                        out.push(EvppiPoint {
                            wtp,
                            evppi,
                            evpi,
                            evppi_to_evpi_ratio: ratio,
                            standard_error,
                            cv_evppi: None,
                            population_evppi: pop_mult.map(|m| evppi * m),
                            diagnostics: diags,
                        });
                    }
                    Ok(out)
                };

                let wtp_threads = resolve_voi_threads(n_threads, k_wtp);
                if wtp_threads <= 1 || k_wtp < 2 {
                    eval_gam_wtp_chunk(0, k_wtp, n_threads)?
                } else {
                    let total_threads = resolve_voi_threads(n_threads, k_wtp.max(1));
                    let inner_threads = (total_threads / wtp_threads).max(1);
                    let chunk = k_wtp.div_ceil(wtp_threads);
                    let parts: Vec<Result<Vec<EvppiPoint>>> = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..wtp_threads)
                            .filter_map(|tid| {
                                let s = tid * chunk;
                                if s >= k_wtp {
                                    None
                                } else {
                                    let e = (s + chunk).min(k_wtp);
                                    Some(
                                        scope
                                            .spawn(move || eval_gam_wtp_chunk(s, e, inner_threads)),
                                    )
                                }
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| match h.join() {
                                Ok(res) => res,
                                Err(_) => Err(MarkovceaError::InvalidParameter {
                                    context: String::from("compute_evppi GAM WTP worker"),
                                    detail: String::from("worker thread panicked"),
                                }),
                            })
                            .collect()
                    });
                    let mut all = Vec::with_capacity(k_wtp);
                    for p_res in parts {
                        all.extend(p_res?);
                    }
                    all
                }
            } else {
                let mut g_full_flat = vec![0.0; d_count * n];
                let mut y_lam = vec![0.0; n];
                let mut g_oos_flat = vec![0.0; d_count * n];
                let mut points = Vec::with_capacity(k_wtp);
                let mut sigmas = vec![0.0; n_targets];
                let mut z_tr = Vec::new();
                let mut scaled_etas = Vec::new();
                let mut beta_tr = vec![0.0; q];
                let mut pred_buf = Vec::new();

                for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
                    if inmb_mode {
                        g_full_flat[..n].fill(0.0);
                    }
                    let mut diags = Vec::with_capacity(n_targets);
                    let mut selected_etas: Vec<Vec<f64>> = Vec::with_capacity(n_targets);
                    let mut cov_factors: Vec<Matrix> = Vec::with_capacity(n_targets);

                    for (t_idx, &d) in target_strategies.iter().enumerate() {
                        let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                        let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                        linear_comb_wtp_unrolled4(&mut y_lam, wtp, te, tc);

                        let gd = &mut g_full_flat[d * n..(d + 1) * n];
                        let (edf_d, etas_d) = if let Some((
                            ref g_e_flat,
                            ref g_c_flat,
                            fixed_edf,
                            ref etas,
                            ref shared_cov,
                        )) = fixed_precomp
                        {
                            linear_comb_wtp_unrolled4(
                                gd,
                                wtp,
                                &g_e_flat[t_idx * n..(t_idx + 1) * n],
                                &g_c_flat[t_idx * n..(t_idx + 1) * n],
                            );
                            if let Some(ref cov_m) = shared_cov {
                                cov_factors.push(cov_m.clone());
                            }
                            (fixed_edf, etas.clone())
                        } else {
                            let fit = &auto_fits.as_ref().unwrap()[w_idx * n_targets + t_idx];
                            phi.matvec_fast_parallel_into(&fit.beta, gd, n_threads)?;
                            if let Some(ref cov_m) = fit.cov_map {
                                cov_factors.push(cov_m.clone());
                            }
                            (fit.edf, fit.etas.clone())
                        };

                        let diag = build_diagnostics(&y_lam, gd, edf_d, d, etas_d.clone());
                        let rss = if diag.residual_df > 0.0 && diag.gcv_score.is_finite() {
                            diag.gcv_score * diag.residual_df * diag.residual_df / (n as f64)
                        } else {
                            0.0
                        };
                        sigmas[t_idx] = if diag.residual_df > 0.0 {
                            (rss / diag.residual_df).sqrt()
                        } else {
                            0.0
                        };
                        diags.push(diag);
                        selected_etas.push(etas_d);
                    }

                    let evppi = evppi_from_fitted_flat(&g_full_flat, d_count, n);
                    let evpi = evpi_res.points[w_idx].evpi;
                    let ratio = if evpi > 0.0 { evppi / evpi } else { 0.0 };

                    let standard_error = if config.bootstrap_replicates > 0 {
                        let w_seed = seed_for_index(config.seed, w_idx as u64);
                        Some(bootstrap_se_linear_basis(
                            &phi,
                            &cov_factors,
                            None,
                            n,
                            d_count,
                            inmb_mode,
                            &target_strategies,
                            &g_full_flat,
                            &sigmas,
                            config.bootstrap_replicates,
                            w_seed,
                            n_threads,
                        )?)
                    } else {
                        None
                    };

                    let cv_evppi = if let Some(ref mut fold_data) = cv_folds_precomp {
                        if inmb_mode {
                            g_oos_flat[..n].fill(0.0);
                        }
                        for (val_idx, n_tr, phi_va, tsqr_tr, ws_tr) in fold_data.iter_mut() {
                            let scale_tr = (*n_tr as f64) / (n as f64);
                            z_tr.resize(tsqr_tr.k_eff, 0.0);
                            pred_buf.resize(val_idx.len(), 0.0);
                            for (t_idx, &d) in target_strategies.iter().enumerate() {
                                tsqr_tr.fill_z_for_wtp(t_idx, wtp, &mut z_tr);
                                scaled_etas.clear();
                                for &eta in &selected_etas[t_idx] {
                                    scaled_etas.push(eta * scale_tr);
                                }
                                ws_tr.factor_augmented(
                                    tsqr_tr,
                                    &pen_roots,
                                    &scaled_etas,
                                    QR_RIDGE_JITTER_SQRT * scale_tr.sqrt(),
                                );
                                let _ = ws_tr.evaluate_current(*n_tr, &z_tr, 0.0, 0.0, &[], 0);
                                ws_tr.current_beta_into(&mut beta_tr)?;
                                phi_va.matvec_fast_into(&beta_tr, &mut pred_buf)?;
                                let oos_d = &mut g_oos_flat[d * n..(d + 1) * n];
                                for (pos, &row) in val_idx.iter().enumerate() {
                                    oos_d[row] = pred_buf[pos];
                                }
                            }
                        }
                        Some(evppi_from_fitted_flat(&g_oos_flat, d_count, n))
                    } else {
                        None
                    };

                    points.push(EvppiPoint {
                        wtp,
                        evppi,
                        evpi,
                        evppi_to_evpi_ratio: ratio,
                        standard_error,
                        cv_evppi,
                        population_evppi: pop_mult.map(|m| evppi * m),
                        diagnostics: diags,
                    });
                }
                points
            };

            Ok(EvppiResult {
                parameter_names,
                n_draws: n,
                points,
            })
        }

        EvppiMethod::GaussianProcess {
            n_inducing,
            length_scale,
            nugget,
        } => {
            if let Some(l) = length_scale {
                if !l.is_finite() || *l <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("EvppiMethod::GaussianProcess::length_scale"),
                        detail: format!("length_scale must be finite and > 0, got {l}"),
                    });
                }
            }
            if let Some(nu) = nugget {
                if !nu.is_finite() || *nu <= 0.0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("EvppiMethod::GaussianProcess::nugget"),
                        detail: format!("nugget must be finite and > 0, got {nu}"),
                    });
                }
            }

            // Linear mean function X = [1, Theta_I_std]
            let x_lin = build_polynomial_design(&std_cols_flat, n, p_active, 1, n_threads)?;
            let qr_lin = QrFactorization::factor(&x_lin)?;
            let lin_r = qr_lin.rank();
            let lin_edf = lin_r as f64;

            // Explicit orthonormal basis Q_lin (lin_r columns of length n) for exact two-stage
            // overlap trace tr(H_gp H_lin) = ||U_top^T Q_1^T Q_lin||_F^2 and exact bootstrap SE
            let mut q_lin_flat = vec![0.0; lin_r * n];
            let mut e_lin = vec![0.0; lin_r];
            for j in 0..lin_r {
                e_lin[j] = 1.0;
                qr_lin.apply_q_thin_into(&e_lin, &mut q_lin_flat[j * n..(j + 1) * n])?;
                e_lin[j] = 0.0;
            }

            let mut lin_e_flat = vec![0.0; n_targets * n];
            let mut lin_c_flat = vec![0.0; n_targets * n];
            let mut res_e_flat = vec![0.0; n_targets * n];
            let mut res_c_flat = vec![0.0; n_targets * n];
            let mut work_qty = vec![0.0; n];

            for t in 0..n_targets {
                let te = &target_e_flat[t * n..(t + 1) * n];
                let tc = &target_c_flat[t * n..(t + 1) * n];
                let le = &mut lin_e_flat[t * n..(t + 1) * n];
                let lc = &mut lin_c_flat[t * n..(t + 1) * n];
                qr_lin.project_into(te, &mut work_qty, le)?;
                qr_lin.project_into(tc, &mut work_qty, lc)?;
                let re = &mut res_e_flat[t * n..(t + 1) * n];
                let rc = &mut res_c_flat[t * n..(t + 1) * n];
                for i in 0..n {
                    re[i] = te[i] - le[i];
                    rc[i] = tc[i] - lc[i];
                }
            }

            // Transpose standardized covariates to contiguous row-major `n x p_active` for cache-friendly RBF distances
            let mut std_rows_flat = vec![0.0; n * p_active];
            for j in 0..p_active {
                let col = &std_cols_flat[j * n..(j + 1) * n];
                for (i, &val) in col.iter().enumerate() {
                    std_rows_flat[i * p_active + j] = val;
                }
            }

            let ell = length_scale
                .unwrap_or_else(|| estimate_gp_length_scale_flat(&std_rows_flat, n, p_active));
            let inv_2ell2 = 0.5 / (ell * ell);
            let m_ind = if *n_inducing == 0 {
                n.min(250)
            } else {
                n.min((*n_inducing).max(4))
            };
            let (inducing_flat, m) =
                select_inducing_points_flat(&std_rows_flat, n, p_active, m_ind);

            // Build K_MM (m x m)
            let mut k_mm = Matrix::zeros(m, m);
            for a in 0..m {
                k_mm.set(a, a, 1.0 + 1.0e-8)?;
                let za = &inducing_flat[a * p_active..(a + 1) * p_active];
                for b in (a + 1)..m {
                    let zb = &inducing_flat[b * p_active..(b + 1) * p_active];
                    let val = (-sq_dist_unrolled4(za, zb) * inv_2ell2).exp();
                    k_mm.set(a, b, val)?;
                    k_mm.set(b, a, val)?;
                }
            }

            // Build K_NM (n x m) in parallel via std::thread::scope
            let mut k_nm_data = vec![0.0; n * m];
            let threads = resolve_voi_threads(n_threads, (n / 1024).max(1));
            if threads <= 1 || n * m < 32_768 {
                for (row_x, row_k) in std_rows_flat
                    .chunks_exact(p_active)
                    .zip(k_nm_data.chunks_exact_mut(m))
                {
                    for (a, dst) in row_k.iter_mut().enumerate() {
                        let za = &inducing_flat[a * p_active..(a + 1) * p_active];
                        *dst = (-sq_dist_unrolled4(row_x, za) * inv_2ell2).exp();
                    }
                }
            } else {
                let rows_per_chunk = n.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (x_chunk, k_chunk) in std_rows_flat
                        .chunks(rows_per_chunk * p_active)
                        .zip(k_nm_data.chunks_mut(rows_per_chunk * m))
                    {
                        let ind_ref = &inducing_flat;
                        scope.spawn(move || {
                            for (row_x, row_k) in x_chunk
                                .chunks_exact(p_active)
                                .zip(k_chunk.chunks_exact_mut(m))
                            {
                                for (a, dst) in row_k.iter_mut().enumerate() {
                                    let za = &ind_ref[a * p_active..(a + 1) * p_active];
                                    *dst = (-sq_dist_unrolled4(row_x, za) * inv_2ell2).exp();
                                }
                            }
                        });
                    }
                });
            }
            let k_nm = Matrix::from_vec(n, m, k_nm_data)?;

            // Parallel TSQR reduction of K_NM alongside residuals (res_e, res_c) and Q_lin
            let pen_roots = vec![QrPenaltyRoot::from_local_penalty(&k_mm, 0)?];
            let tsqr = TallSkinnyQr::reduce_parallel(
                &k_nm,
                &res_e_flat,
                &res_c_flat,
                n_targets,
                &q_lin_flat,
                lin_r,
                n_threads,
            )?;
            let k_eff = tsqr.k_eff;
            let k_wtp = wtp_grid.len();

            let perp_sqrt = if config.bootstrap_replicates > 0 {
                Some(orthogonal_complement_cov_sqrt(&tsqr.z_extra, k_eff, lin_r)?)
            } else {
                None
            };

            // Solve all (k_wtp * n_targets) GP GCV/fixed-nugget systems in parallel with
            // one pre-allocated QrRidgeWorkspace + GcvScratch per worker thread
            let total_jobs = k_wtp * n_targets;
            let fit_threads = resolve_voi_threads(n_threads, total_jobs);
            let run_gp_fit_chunk = |j_start: usize, j_end: usize| -> Result<Vec<PenalizedFitOut>> {
                let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);
                let mut gcv_scratch = GcvScratch::new(pen_roots.len(), m);
                let mut z_lam = vec![0.0; k_eff];
                let mut out = Vec::with_capacity(j_end - j_start);
                for job in j_start..j_end {
                    let w_idx = job / n_targets;
                    let t_idx = job % n_targets;
                    let wtp = wtp_grid[w_idx];
                    tsqr.fill_z_for_wtp(t_idx, wtp, &mut z_lam);
                    let rss_perp = tsqr.rss_perp_for_wtp(t_idx, wtp);

                    let (tau, metrics) = if let Some(fixed_tau) = nugget {
                        qr_ws.factor_augmented(
                            &tsqr,
                            &pen_roots,
                            &[*fixed_tau],
                            QR_RIDGE_JITTER_SQRT,
                        );
                        let ev = qr_ws.evaluate_current(
                            n,
                            &z_lam,
                            rss_perp,
                            lin_edf,
                            &tsqr.z_extra,
                            lin_r,
                        );
                        qr_ws.current_beta_into(&mut gcv_scratch.beta_buf)?;
                        (*fixed_tau, ev)
                    } else {
                        let (etas, ev) = optimize_gcv_qr_with_scratch(
                            &tsqr,
                            &pen_roots,
                            &mut qr_ws,
                            &mut gcv_scratch,
                            &z_lam,
                            rss_perp,
                            n,
                            lin_edf,
                            &tsqr.z_extra,
                            lin_r,
                        )?;
                        (etas[0], ev)
                    };

                    let cov_map = if let Some(ref psq) = perp_sqrt {
                        let l_q = qr_ws.extract_beta_from_qt_map()?;
                        Some(l_q.matmul(psq)?)
                    } else {
                        None
                    };

                    out.push(PenalizedFitOut {
                        etas: vec![tau],
                        beta: gcv_scratch.beta_buf.clone(),
                        edf: metrics.edf,
                        cov_map,
                    });
                }
                Ok(out)
            };

            let gp_fits = if fit_threads <= 1 || total_jobs < 2 {
                run_gp_fit_chunk(0, total_jobs)?
            } else {
                let chunk = total_jobs.div_ceil(fit_threads);
                let parts: Vec<Result<Vec<PenalizedFitOut>>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..fit_threads)
                        .filter_map(|tid| {
                            let s = tid * chunk;
                            if s >= total_jobs {
                                None
                            } else {
                                let e = (s + chunk).min(total_jobs);
                                Some(scope.spawn(move || run_gp_fit_chunk(s, e)))
                            }
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(res) => res,
                            Err(_) => Err(MarkovceaError::InvalidParameter {
                                context: String::from("compute_evppi GP GCV worker"),
                                detail: String::from("worker thread panicked"),
                            }),
                        })
                        .collect()
                });
                let mut merged = Vec::with_capacity(total_jobs);
                for p_res in parts {
                    merged.extend(p_res?);
                }
                merged
            };

            let folds_opt = if config.cv_folds >= 2 {
                Some(make_cv_folds(n, config.cv_folds, config.seed))
            } else {
                None
            };

            let eval_gp_wtp_chunk =
                |w_start: usize, w_end: usize, inner_threads: usize| -> Result<Vec<EvppiPoint>> {
                    let mut g_full_flat = vec![0.0; d_count * n];
                    let mut y_lam = vec![0.0; n];
                    let mut gp_fit = vec![0.0; n];
                    let mut g_oos_flat = if folds_opt.is_some() {
                        vec![0.0; d_count * n]
                    } else {
                        Vec::new()
                    };
                    let mut sigmas = vec![0.0; n_targets];
                    let mut taus = vec![0.0; n_targets];
                    let mut gp_beta_buf = vec![0.0; m];
                    let mut out = Vec::with_capacity(w_end - w_start);

                    for (local_off, &wtp) in wtp_grid[w_start..w_end].iter().enumerate() {
                        let w_idx = w_start + local_off;
                        if inmb_mode {
                            g_full_flat[..n].fill(0.0);
                        }
                        let mut diags = Vec::with_capacity(n_targets);
                        let mut cov_factors: Vec<Matrix> = Vec::with_capacity(n_targets);

                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                            let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                            linear_comb_wtp_unrolled4(&mut y_lam, wtp, te, tc);

                            let fit = &gp_fits[w_idx * n_targets + t_idx];
                            if let Some(ref cov_m) = fit.cov_map {
                                cov_factors.push(cov_m.clone());
                            }
                            k_nm.matvec_fast_parallel_into(&fit.beta, &mut gp_fit, inner_threads)?;

                            let le = &lin_e_flat[t_idx * n..(t_idx + 1) * n];
                            let lc = &lin_c_flat[t_idx * n..(t_idx + 1) * n];
                            let gd = &mut g_full_flat[d * n..(d + 1) * n];
                            for i in 0..n {
                                gd[i] = (wtp * le[i] - lc[i]) + gp_fit[i];
                            }

                            let tau = fit.etas[0];
                            let diag = build_diagnostics(&y_lam, gd, fit.edf, d, vec![tau]);
                            let rss = if diag.residual_df > 0.0 && diag.gcv_score.is_finite() {
                                diag.gcv_score * diag.residual_df * diag.residual_df / (n as f64)
                            } else {
                                0.0
                            };
                            sigmas[t_idx] = if diag.residual_df > 0.0 {
                                (rss / diag.residual_df).sqrt()
                            } else {
                                0.0
                            };
                            taus[t_idx] = tau;
                            diags.push(diag);
                        }

                        let evppi = evppi_from_fitted_flat(&g_full_flat, d_count, n);
                        let evpi = evpi_res.points[w_idx].evpi;
                        let ratio = if evpi > 0.0 { evppi / evpi } else { 0.0 };

                        let standard_error = if config.bootstrap_replicates > 0 {
                            let w_seed = seed_for_index(config.seed, w_idx as u64);
                            Some(bootstrap_se_linear_basis(
                                &k_nm,
                                &cov_factors,
                                Some((&q_lin_flat, lin_r)),
                                n,
                                d_count,
                                inmb_mode,
                                &target_strategies,
                                &g_full_flat,
                                &sigmas,
                                config.bootstrap_replicates,
                                w_seed,
                                inner_threads,
                            )?)
                        } else {
                            None
                        };

                        let cv_evppi = if let Some(folds) = &folds_opt {
                            if inmb_mode {
                                g_oos_flat[..n].fill(0.0);
                            }
                            for k in 0..config.cv_folds {
                                let mut train_idx = Vec::with_capacity(n - folds[k].len());
                                for (f_idx, fold) in folds.iter().enumerate() {
                                    if f_idx != k {
                                        train_idx.extend_from_slice(fold);
                                    }
                                }
                                let val_idx = &folds[k];
                                let n_tr = train_idx.len();
                                let x_tr = subset_matrix_rows(&x_lin, &train_idx)?;
                                let x_va = subset_matrix_rows(&x_lin, val_idx)?;
                                let qr_tr = QrFactorization::factor(&x_tr)?;
                                let k_tr = subset_matrix_rows(&k_nm, &train_idx)?;
                                let k_va = subset_matrix_rows(&k_nm, val_idx)?;
                                let scale_tr = (n_tr as f64) / (n as f64);

                                let mut y_tr = vec![0.0; n_tr];
                                let mut res_tr_all = vec![0.0; n_targets * n_tr];
                                let mut lin_preds_va = Vec::with_capacity(n_targets);
                                for t_idx in 0..n_targets {
                                    let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                                    let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                                    for (pos, &row) in train_idx.iter().enumerate() {
                                        y_tr[pos] = wtp * te[row] - tc[row];
                                    }
                                    let lin_sol = qr_tr.solve(&y_tr)?;
                                    let mut lp = vec![0.0; val_idx.len()];
                                    x_va.matvec_fast_into(&lin_sol.coefficients, &mut lp)?;
                                    lin_preds_va.push(lp);
                                    res_tr_all[t_idx * n_tr..(t_idx + 1) * n_tr]
                                        .copy_from_slice(&lin_sol.residuals);
                                }
                                let zero_c = vec![0.0; n_targets * n_tr];
                                let tsqr_tr = TallSkinnyQr::reduce_parallel(
                                    &k_tr,
                                    &res_tr_all,
                                    &zero_c,
                                    n_targets,
                                    &[],
                                    0,
                                    inner_threads,
                                )?;
                                let mut ws_tr = QrRidgeWorkspace::new(&tsqr_tr, &pen_roots);
                                let k_tr_eff = tsqr_tr.k_eff;
                                let mut gp_pred_va = vec![0.0; val_idx.len()];
                                for (t_idx, &d) in target_strategies.iter().enumerate() {
                                    let z_r =
                                        &tsqr_tr.z_e[t_idx * k_tr_eff..(t_idx + 1) * k_tr_eff];
                                    ws_tr.factor_augmented(
                                        &tsqr_tr,
                                        &pen_roots,
                                        &[taus[t_idx] * scale_tr],
                                        QR_RIDGE_JITTER_SQRT * scale_tr.sqrt(),
                                    );
                                    let _ = ws_tr.evaluate_current(n_tr, z_r, 0.0, 0.0, &[], 0);
                                    ws_tr.current_beta_into(&mut gp_beta_buf)?;
                                    k_va.matvec_fast_into(&gp_beta_buf, &mut gp_pred_va)?;
                                    let oos_d = &mut g_oos_flat[d * n..(d + 1) * n];
                                    for (pos, &row) in val_idx.iter().enumerate() {
                                        oos_d[row] = lin_preds_va[t_idx][pos] + gp_pred_va[pos];
                                    }
                                }
                            }
                            Some(evppi_from_fitted_flat(&g_oos_flat, d_count, n))
                        } else {
                            None
                        };

                        out.push(EvppiPoint {
                            wtp,
                            evppi,
                            evpi,
                            evppi_to_evpi_ratio: ratio,
                            standard_error,
                            cv_evppi,
                            population_evppi: pop_mult.map(|m| evppi * m),
                            diagnostics: diags,
                        });
                    }
                    Ok(out)
                };

            let wtp_threads = resolve_voi_threads(n_threads, k_wtp);
            let points = if wtp_threads <= 1 || k_wtp < 2 {
                eval_gp_wtp_chunk(0, k_wtp, n_threads)?
            } else {
                let total_threads = resolve_voi_threads(n_threads, k_wtp.max(1));
                let inner_threads = (total_threads / wtp_threads).max(1);
                let chunk = k_wtp.div_ceil(wtp_threads);
                let parts: Vec<Result<Vec<EvppiPoint>>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..wtp_threads)
                        .filter_map(|tid| {
                            let s = tid * chunk;
                            if s >= k_wtp {
                                None
                            } else {
                                let e = (s + chunk).min(k_wtp);
                                Some(scope.spawn(move || eval_gp_wtp_chunk(s, e, inner_threads)))
                            }
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| match h.join() {
                            Ok(res) => res,
                            Err(_) => Err(MarkovceaError::InvalidParameter {
                                context: String::from("compute_evppi GP WTP worker"),
                                detail: String::from("worker thread panicked"),
                            }),
                        })
                        .collect()
                });
                let mut all = Vec::with_capacity(k_wtp);
                for p_res in parts {
                    all.extend(p_res?);
                }
                all
            };

            Ok(EvppiResult {
                parameter_names,
                n_draws: n,
                points,
            })
        }
    }
}
