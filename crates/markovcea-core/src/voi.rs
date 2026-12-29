//! Value of Information (VoI) analysis: exact Expected Value of Perfect Information (EVPI)
//! and Strong, Oakley & Brennan (2014, MDM) regression-based Expected Value of Partial
//! Perfect Information (EVPPI).

use crate::cea::column_means_row_major;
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

    let mean_c = column_means_row_major(c_slice, n, d_count);
    let mean_e = column_means_row_major(e_slice, n, d_count);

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
        for (c_row, e_row) in c_chunk
            .chunks_exact(d_count)
            .zip(e_chunk.chunks_exact(d_count))
        {
            for ((&wtp, &opt_d), acc) in wtp_grid
                .iter()
                .zip(opt_strategies.iter())
                .zip(accs.iter_mut())
            {
                let opt_nmb = wtp * e_row[opt_d] - c_row[opt_d];
                let mut max_nmb = opt_nmb;
                for d in 0..d_count {
                    let val = wtp * e_row[d] - c_row[d];
                    if val > max_nmb {
                        max_nmb = val;
                    }
                }
                acc.push((max_nmb - opt_nmb).max(0.0))?;
            }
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

/// Computes empirical quantile knots on `x_col`, deduplicating close ties.
fn quantile_knots(x_col: &[f64], n_knots: usize) -> Vec<f64> {
    let mut sorted = x_col.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mut knots = Vec::with_capacity(n_knots);
    for k in 0..n_knots {
        let prob = (k as f64) / ((n_knots - 1) as f64);
        let pos = prob * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        let val = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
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

/// Minimizes GCV over log-smoothing parameters via coarse global grid + coordinate golden-section
/// using Wood (2017, §6.2.1) augmented QR (`M = [R; sqrt(eta_m) B_m; sqrt(jitter) I]`),
/// preserving `cond(Phi)` instead of squaring to `cond(Phi)^2` and computing exact
/// cancellation-free `RSS = rss_perp + ||z - U_top U_top^T z||^2`.
#[allow(clippy::too_many_arguments)]
fn optimize_gcv_qr(
    tsqr: &TallSkinnyQr,
    pen_roots: &[QrPenaltyRoot],
    ws: &mut QrRidgeWorkspace,
    z_lam: &[f64],
    rss_perp: f64,
    n_obs: usize,
    extra_rank: f64,
    c_q: &[f64],
    n_extra: usize,
) -> Result<(Vec<f64>, Vec<f64>, QrRidgeMetrics)> {
    let m = pen_roots.len();
    if m == 0 {
        ws.factor_augmented(tsqr, pen_roots, &[], QR_RIDGE_JITTER_SQRT);
        let metrics = ws.evaluate_current(n_obs, z_lam, rss_perp, extra_rank, c_q, n_extra);
        let beta = ws.current_beta()?;
        return Ok((Vec::new(), beta, metrics));
    }

    let mut etas_buf = vec![0.0; m];
    let mut eval_at = |ws_ref: &mut QrRidgeWorkspace, log_etas: &[f64]| -> QrRidgeMetrics {
        for (dst, &le) in etas_buf.iter_mut().zip(log_etas.iter()) {
            *dst = le.exp();
        }
        ws_ref.factor_augmented(tsqr, pen_roots, &etas_buf, QR_RIDGE_JITTER_SQRT);
        ws_ref.evaluate_current(n_obs, z_lam, rss_perp, extra_rank, c_q, n_extra)
    };

    // Coarse global search with shared log_eta in [-12, 16]
    let mut best_shared = 0.0_f64;
    let mut best_gcv = f64::INFINITY;
    let mut trial = vec![0.0; m];

    for step in 0..=14 {
        let le = -12.0 + 2.0 * (step as f64);
        trial.fill(le);
        let ev = eval_at(ws, &trial);
        if ev.gcv < best_gcv {
            best_gcv = ev.gcv;
            best_shared = le;
        }
    }

    let mut log_etas = vec![best_shared; m];
    let golden = 0.5 * (3.0 - 5.0_f64.sqrt());
    let n_passes = if m == 1 { 1 } else { 2 };

    for _pass in 0..n_passes {
        for j in 0..m {
            let mut a = (log_etas[j] - 4.0).max(-12.0);
            let mut b = (log_etas[j] + 4.0).min(16.0);
            let mut x1 = a + golden * (b - a);
            let mut x2 = b - golden * (b - a);

            trial.copy_from_slice(&log_etas);
            trial[j] = x1;
            let mut f1 = eval_at(ws, &trial).gcv;
            trial[j] = x2;
            let mut f2 = eval_at(ws, &trial).gcv;

            for _ in 0..16 {
                if f1 < f2 {
                    b = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = a + golden * (b - a);
                    trial[j] = x1;
                    f1 = eval_at(ws, &trial).gcv;
                } else {
                    a = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = b - golden * (b - a);
                    trial[j] = x2;
                    f2 = eval_at(ws, &trial).gcv;
                }
            }
            let cand_le = if f1 < f2 { x1 } else { x2 };
            trial[j] = cand_le;
            let ev = eval_at(ws, &trial);
            if ev.gcv <= best_gcv {
                best_gcv = ev.gcv;
                log_etas[j] = cand_le;
            }
        }
    }

    // Factor once at the final optimal log_etas so workspace holds exact T, U for beta & cov map
    let final_metrics = eval_at(ws, &log_etas);
    let beta = ws.current_beta()?;
    let etas: Vec<f64> = log_etas.iter().map(|&le| le.exp()).collect();
    Ok((etas, beta, final_metrics))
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
        let mut g_boot_flat = vec![0.0; d_count * n];
        let mut z = vec![0.0; r];
        for b in start..end {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(boot_seed, b as u64));
            if inmb_mode {
                g_boot_flat[..n].fill(0.0);
            }
            for (t_idx, &d) in target_strategies.iter().enumerate() {
                let sig = sigmas[t_idx];
                for zj in &mut z {
                    *zj = sig * rng.next_standard_normal();
                }
                let dst = &mut g_boot_flat[d * n..(d + 1) * n];
                dst.copy_from_slice(&g_full_flat[d * n..(d + 1) * n]);
                for (j, &zj) in z.iter().enumerate() {
                    let q_col = &q_thin_flat[j * n..(j + 1) * n];
                    axpy_unrolled4(dst, zj, q_col);
                }
            }
            acc.push(evppi_from_fitted_flat(&g_boot_flat, d_count, n))?;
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
        let mut g_boot_flat = vec![0.0; d_count * n];
        let mut z = vec![0.0; z_dim];
        let mut z_lin = vec![0.0; lin_r];
        let mut delta_coef = vec![0.0; q];
        let mut delta_g = vec![0.0; n];

        for b in start..end {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for_index(boot_seed, b as u64));
            if inmb_mode {
                g_boot_flat[..n].fill(0.0);
            }
            for (t_idx, &d) in target_strategies.iter().enumerate() {
                let sig = sigmas[t_idx];
                for zj in &mut z {
                    *zj = sig * rng.next_standard_normal();
                }
                cov_factors[t_idx].matvec_fast_into(&z, &mut delta_coef)?;
                basis.matvec_fast_into(&delta_coef, &mut delta_g)?;
                if let Some((ql_flat, r_lin)) = q_lin_flat {
                    for zl in z_lin.iter_mut().take(r_lin) {
                        *zl = sig * rng.next_standard_normal();
                    }
                    for (j, &zl) in z_lin.iter().enumerate().take(r_lin) {
                        axpy_unrolled4(&mut delta_g, zl, &ql_flat[j * n..(j + 1) * n]);
                    }
                }
                let base_col = &g_full_flat[d * n..(d + 1) * n];
                let dst = &mut g_boot_flat[d * n..(d + 1) * n];
                add_slices_unrolled4(dst, base_col, &delta_g);
            }
            acc.push(evppi_from_fitted_flat(&g_boot_flat, d_count, n))?;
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

    // Reusable flat workspaces across WTP iterations
    let mut g_full_flat = vec![0.0; d_count * n];
    let mut y_lam = vec![0.0; n];

    match &config.method {
        EvppiMethod::Polynomial { degree } => {
            if *degree == 0 {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("EvppiMethod::Polynomial::degree"),
                    detail: String::from("polynomial degree must be >= 1"),
                });
            }
            let phi = build_polynomial_design(&std_cols_flat, n, p_active, *degree, n_threads)?;
            let qr = QrFactorization::factor(&phi)?;
            let r = qr.rank();

            // Project target E and C columns ONCE into flat buffers (exact linear-in-lambda acceleration)
            let mut g_e_flat = vec![0.0; n_targets * n];
            let mut g_c_flat = vec![0.0; n_targets * n];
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

            // Optional explicit thin Q stored column-major in a single flat buffer (r * n)
            let q_thin_flat: Option<Vec<f64>> = if config.bootstrap_replicates > 0 && r > 0 {
                let mut flat = vec![0.0; r * n];
                let mut e_vec = vec![0.0; r];
                for j in 0..r {
                    e_vec[j] = 1.0;
                    qr.apply_q_thin_into(&e_vec, &mut flat[j * n..(j + 1) * n])?;
                    e_vec[j] = 0.0;
                }
                Some(flat)
            } else {
                None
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
                    for t in 0..n_targets {
                        let te = &target_e_flat[t * n..(t + 1) * n];
                        let tc = &target_c_flat[t * n..(t + 1) * n];
                        for (pos, &row) in train_idx.iter().enumerate() {
                            y_tr_e[pos] = te[row];
                            y_tr_c[pos] = tc[row];
                        }
                        let sol_e = qr_tr.solve(&y_tr_e)?;
                        let sol_c = qr_tr.solve(&y_tr_c)?;
                        let pred_e = phi_va.matvec(&sol_e.coefficients)?;
                        let pred_c = phi_va.matvec(&sol_c.coefficients)?;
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

            let mut g_oos_flat = if cv_oos.is_some() {
                vec![0.0; d_count * n]
            } else {
                Vec::new()
            };
            let mut points = Vec::with_capacity(wtp_grid.len());
            let mut sigmas = vec![0.0; n_targets];

            for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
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
                        n_threads,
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
            let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);

            // Fixed-penalty fast path: factor once and precompute fitted E and C into flat buffers
            let fixed_precomp = if !auto_gcv {
                let etas = vec![*penalty; pen_roots.len()];
                qr_ws.factor_augmented(&tsqr, &pen_roots, &etas, QR_RIDGE_JITTER_SQRT);
                let mut g_e_flat = vec![0.0; n_targets * n];
                let mut g_c_flat = vec![0.0; n_targets * n];
                let mut fixed_edf = 0.0;
                for t in 0..n_targets {
                    let ze = &tsqr.z_e[t * k_eff..(t + 1) * k_eff];
                    let zc = &tsqr.z_c[t * k_eff..(t + 1) * k_eff];
                    let ev_e = qr_ws.evaluate_current(n, ze, 0.0, 0.0, &[], 0);
                    fixed_edf = ev_e.edf;
                    let be = qr_ws.current_beta()?;
                    let _ = qr_ws.evaluate_current(n, zc, 0.0, 0.0, &[], 0);
                    let bc = qr_ws.current_beta()?;
                    let ge = phi.matvec_parallel(&be, n_threads)?;
                    let gc = phi.matvec_parallel(&bc, n_threads)?;
                    g_e_flat[t * n..(t + 1) * n].copy_from_slice(&ge);
                    g_c_flat[t * n..(t + 1) * n].copy_from_slice(&gc);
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

            // Precompute per-fold TSQR reductions once across all WTPs when K-fold CV is requested
            let cv_folds_precomp = if config.cv_folds >= 2 {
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
            let mut g_oos_flat = if cv_folds_precomp.is_some() {
                vec![0.0; d_count * n]
            } else {
                Vec::new()
            };

            let mut points = Vec::with_capacity(wtp_grid.len());
            let mut sigmas = vec![0.0; n_targets];
            let mut z_lam = vec![0.0; k_eff];
            let mut cv_folds_precomp = cv_folds_precomp;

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
                        tsqr.fill_z_for_wtp(t_idx, wtp, &mut z_lam);
                        let rss_perp = tsqr.rss_perp_for_wtp(t_idx, wtp);
                        let (etas, beta, metrics) = optimize_gcv_qr(
                            &tsqr,
                            &pen_roots,
                            &mut qr_ws,
                            &z_lam,
                            rss_perp,
                            n,
                            0.0,
                            &[],
                            0,
                        )?;
                        let f = phi.matvec_parallel(&beta, n_threads)?;
                        gd.copy_from_slice(&f);
                        if config.bootstrap_replicates > 0 {
                            cov_factors.push(qr_ws.extract_beta_from_qt_map()?);
                        }
                        (metrics.edf, etas)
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
                    let mut z_tr = Vec::new();
                    let mut scaled_etas = Vec::new();
                    for (val_idx, n_tr, phi_va, tsqr_tr, ws_tr) in fold_data.iter_mut() {
                        let scale_tr = (*n_tr as f64) / (n as f64);
                        z_tr.resize(tsqr_tr.k_eff, 0.0);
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
                            let beta_tr = ws_tr.current_beta()?;
                            let pred = phi_va.matvec(&beta_tr)?;
                            let oos_d = &mut g_oos_flat[d * n..(d + 1) * n];
                            for (pos, &row) in val_idx.iter().enumerate() {
                                oos_d[row] = pred[pos];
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
            let mut qr_ws = QrRidgeWorkspace::new(&tsqr, &pen_roots);

            let perp_sqrt = if config.bootstrap_replicates > 0 {
                Some(orthogonal_complement_cov_sqrt(&tsqr.z_extra, k_eff, lin_r)?)
            } else {
                None
            };

            let folds_opt = if config.cv_folds >= 2 {
                Some(make_cv_folds(n, config.cv_folds, config.seed))
            } else {
                None
            };
            let mut g_oos_flat = if folds_opt.is_some() {
                vec![0.0; d_count * n]
            } else {
                Vec::new()
            };

            let mut points = Vec::with_capacity(wtp_grid.len());
            let mut sigmas = vec![0.0; n_targets];
            let mut taus = vec![0.0; n_targets];
            let mut z_lam = vec![0.0; k_eff];

            for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
                if inmb_mode {
                    g_full_flat[..n].fill(0.0);
                }
                let mut diags = Vec::with_capacity(n_targets);
                let mut cov_factors: Vec<Matrix> = Vec::with_capacity(n_targets);

                for (t_idx, &d) in target_strategies.iter().enumerate() {
                    let te = &target_e_flat[t_idx * n..(t_idx + 1) * n];
                    let tc = &target_c_flat[t_idx * n..(t_idx + 1) * n];
                    linear_comb_wtp_unrolled4(&mut y_lam, wtp, te, tc);

                    tsqr.fill_z_for_wtp(t_idx, wtp, &mut z_lam);
                    let rss_perp = tsqr.rss_perp_for_wtp(t_idx, wtp);

                    let (tau, beta, metrics) = if let Some(fixed_tau) = nugget {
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
                        let b = qr_ws.current_beta()?;
                        (*fixed_tau, b, ev)
                    } else {
                        let (etas, b, ev) = optimize_gcv_qr(
                            &tsqr,
                            &pen_roots,
                            &mut qr_ws,
                            &z_lam,
                            rss_perp,
                            n,
                            lin_edf,
                            &tsqr.z_extra,
                            lin_r,
                        )?;
                        (etas[0], b, ev)
                    };

                    if let Some(ref psq) = perp_sqrt {
                        let l_q = qr_ws.extract_beta_from_qt_map()?;
                        cov_factors.push(l_q.matmul(psq)?);
                    }

                    let gp_fit = k_nm.matvec_parallel(&beta, n_threads)?;
                    let le = &lin_e_flat[t_idx * n..(t_idx + 1) * n];
                    let lc = &lin_c_flat[t_idx * n..(t_idx + 1) * n];
                    let gd = &mut g_full_flat[d * n..(d + 1) * n];
                    for i in 0..n {
                        gd[i] = (wtp * le[i] - lc[i]) + gp_fit[i];
                    }

                    let diag = build_diagnostics(&y_lam, gd, metrics.edf, d, vec![tau]);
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
                        n_threads,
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
                            lin_preds_va.push(x_va.matvec(&lin_sol.coefficients)?);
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
                            n_threads,
                        )?;
                        let mut ws_tr = QrRidgeWorkspace::new(&tsqr_tr, &pen_roots);
                        let k_tr_eff = tsqr_tr.k_eff;
                        for (t_idx, &d) in target_strategies.iter().enumerate() {
                            let z_r = &tsqr_tr.z_e[t_idx * k_tr_eff..(t_idx + 1) * k_tr_eff];
                            ws_tr.factor_augmented(
                                &tsqr_tr,
                                &pen_roots,
                                &[taus[t_idx] * scale_tr],
                                QR_RIDGE_JITTER_SQRT * scale_tr.sqrt(),
                            );
                            let _ = ws_tr.evaluate_current(n_tr, z_r, 0.0, 0.0, &[], 0);
                            let gp_beta = ws_tr.current_beta()?;
                            let gp_pred_va = k_va.matvec(&gp_beta)?;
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

            Ok(EvppiResult {
                parameter_names,
                n_draws: n,
                points,
            })
        }
    }
}
