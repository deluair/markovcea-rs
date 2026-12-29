//! Cost-effectiveness decision analysis: efficiency frontier, strict/extended dominance,
//! Incremental Cost-Effectiveness Ratios (ICER), Net Monetary Benefit (NMB),
//! Cost-Effectiveness Acceptability Curves (CEAC), and Frontier (CEAF).

use crate::error::{MarkovceaError, Result};
use crate::linalg::WelfordAccumulator;
use crate::psa::PsaDraws;

/// Computes exact Neumaier-compensated column means in a single cache-sequential row-major pass
/// without allocating per-column scratch buffers.
pub(crate) fn column_means_row_major(slice: &[f64], n: usize, d_count: usize) -> Vec<f64> {
    let mut sums = vec![0.0; d_count];
    let mut comps = vec![0.0; d_count];
    for row in slice.chunks_exact(d_count).take(n) {
        for ((s, c), &x) in sums.iter_mut().zip(comps.iter_mut()).zip(row.iter()) {
            let cur = *s;
            let t = cur + x;
            if cur.abs() >= x.abs() {
                *c += (cur - t) + x;
            } else {
                *c += (x - t) + cur;
            }
            *s = t;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for (s, &c) in sums.iter_mut().zip(comps.iter()) {
        *s = (*s + c) * inv_n;
    }
    sums
}

/// Multi-core Neumaier-compensated column means for row-major `n x d_count` buffers.
pub(crate) fn column_means_row_major_parallel(
    slice: &[f64],
    n: usize,
    d_count: usize,
    n_threads: usize,
) -> Vec<f64> {
    if n == 0 || d_count == 0 {
        return vec![0.0; d_count];
    }
    let base = if n_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        n_threads
    };
    let threads = base.clamp(1, (n / 4096).max(1));
    if threads <= 1 || n * d_count < 65_536 {
        return column_means_row_major(slice, n, d_count);
    }
    let rows_per_chunk = n.div_ceil(threads);
    let partials: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = slice[..n * d_count]
            .chunks(rows_per_chunk * d_count)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut sums = vec![0.0; d_count];
                    let mut comps = vec![0.0; d_count];
                    for row in chunk.chunks_exact(d_count) {
                        for ((s, c), &x) in sums.iter_mut().zip(comps.iter_mut()).zip(row.iter()) {
                            let cur = *s;
                            let t = cur + x;
                            if cur.abs() >= x.abs() {
                                *c += (cur - t) + x;
                            } else {
                                *c += (x - t) + cur;
                            }
                            *s = t;
                        }
                    }
                    (sums, comps)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let mut sums = vec![0.0; d_count];
    let mut comps = vec![0.0; d_count];
    for (p_sums, p_comps) in partials {
        for j in 0..d_count {
            let x = p_sums[j] + p_comps[j];
            let cur = sums[j];
            let t = cur + x;
            if cur.abs() >= x.abs() {
                comps[j] += (cur - t) + x;
            } else {
                comps[j] += (x - t) + cur;
            }
            sums[j] = t;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for (s, &c) in sums.iter_mut().zip(comps.iter()) {
        *s = (*s + c) * inv_n;
    }
    sums
}

/// Dominance classification of a strategy on the expected `(Effectiveness, Cost)` plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DominanceStatus {
    /// Lies on the lower convex cost-effectiveness efficiency frontier.
    Undominated,
    /// Strictly dominated (higher or equal cost and lower or equal effectiveness).
    StrictlyDominated,
    /// Extendedly (weakly) dominated by a convex combination of two frontier strategies.
    ExtendedlyDominated,
}

/// Quadrant of the incremental cost-effectiveness plane relative to a comparator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneQuadrant {
    /// More effective and more costly (`Delta E > 0, Delta C > 0`).
    NorthEast,
    /// More effective and less costly (`Delta E > 0, Delta C <= 0`); dominant.
    SouthEast,
    /// Less effective and more costly (`Delta E <= 0, Delta C > 0`); dominated.
    NorthWest,
    /// Less effective and less costly (`Delta E < 0, Delta C < 0`).
    SouthWest,
    /// Identical cost and effectiveness (`Delta E == 0, Delta C == 0`).
    Origin,
}

/// Classifies an incremental contrast `(delta_cost, delta_qaly)` onto the four quadrants
/// of the cost-effectiveness plane.
pub fn classify_quadrant(delta_cost: f64, delta_qaly: f64) -> PlaneQuadrant {
    if delta_cost == 0.0 && delta_qaly == 0.0 {
        PlaneQuadrant::Origin
    } else if delta_qaly > 0.0 && delta_cost > 0.0 {
        PlaneQuadrant::NorthEast
    } else if (delta_qaly > 0.0 && delta_cost <= 0.0) || (delta_qaly == 0.0 && delta_cost < 0.0) {
        PlaneQuadrant::SouthEast
    } else if delta_qaly < 0.0 && delta_cost < 0.0 {
        PlaneQuadrant::SouthWest
    } else {
        PlaneQuadrant::NorthWest
    }
}

/// Expected cost and effectiveness input for a single competing strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategySummary {
    /// Zero-based original strategy index.
    pub strategy_index: usize,
    /// Human-readable strategy name.
    pub strategy_name: String,
    /// Expected discounted cost.
    pub expected_cost: f64,
    /// Expected discounted effectiveness (QALYs).
    pub expected_qaly: f64,
}

/// Frontier / ICER table row for one strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct IcerRow {
    /// Zero-based original strategy index.
    pub strategy_index: usize,
    /// Strategy name.
    pub strategy_name: String,
    /// Expected discounted cost.
    pub expected_cost: f64,
    /// Expected discounted effectiveness (QALYs).
    pub expected_qaly: f64,
    /// Dominance status on the efficiency frontier.
    pub status: DominanceStatus,
    /// Incremental cost vs. preceding frontier comparator (`None` for baseline or dominated).
    pub incremental_cost: Option<f64>,
    /// Incremental QALYs vs. preceding frontier comparator (`None` for baseline or dominated).
    pub incremental_qaly: Option<f64>,
    /// Incremental cost-effectiveness ratio `Delta C / Delta E` (`None` for baseline or dominated).
    pub icer: Option<f64>,
    /// Index of the preceding frontier comparator (`None` for baseline or dominated).
    pub comparator_index: Option<usize>,
}

/// Complete efficiency frontier and ICER analysis output.
#[derive(Debug, Clone, PartialEq)]
pub struct FrontierResult {
    /// All strategies sorted by ascending effectiveness (and cost on ties), with dominance status.
    pub rows: Vec<IcerRow>,
    /// Ordered sequence of original strategy indices on the lower convex frontier.
    pub frontier_indices: Vec<usize>,
}

/// Net Monetary Benefit and Net Health Benefit summary for one strategy at a given WTP `lambda`.
#[derive(Debug, Clone, PartialEq)]
pub struct NmbSummary {
    /// Original strategy index.
    pub strategy_index: usize,
    /// Strategy name.
    pub strategy_name: String,
    /// Willingness-to-pay threshold `lambda`.
    pub wtp: f64,
    /// Expected NMB `lambda * E[E] - E[C]`.
    pub mean_nmb: f64,
    /// Sample standard deviation of NMB across PSA draws (`N - 1` DOF).
    pub sd_nmb: f64,
    /// Expected Incremental NMB vs. reference strategy.
    pub mean_inmb: f64,
    /// Expected Net Health Benefit `E[E] - E[C] / lambda` (`None` if `lambda == 0`).
    pub mean_nhb: Option<f64>,
    /// Probability that `INMB > 0` vs. reference strategy.
    pub prob_inmb_positive: f64,
}

/// Single WTP grid point on the Cost-Effectiveness Acceptability Curve and Frontier.
#[derive(Debug, Clone, PartialEq)]
pub struct CeacCeafPoint {
    /// Willingness-to-pay threshold `lambda >= 0`.
    pub wtp: f64,
    /// Probability each strategy `d in 0..D` maximizes NMB across PSA draws (sums to `1.0`).
    pub ceac_probs: Vec<f64>,
    /// Strategy index `d*(lambda) = argmax_d E[NMB_d(lambda)]` optimal under current information.
    pub optimal_strategy: usize,
    /// Frontier probability `CEAF(lambda) = CEAC_{d*(lambda)}(lambda)`.
    pub ceaf_prob: f64,
    /// Expected NMB per strategy at this WTP threshold.
    pub expected_nmb: Vec<f64>,
}

/// Full CEAC and CEAF output across a grid of WTP thresholds.
#[derive(Debug, Clone, PartialEq)]
pub struct CeacCeafResult {
    /// Strategy names (length `D`).
    pub strategy_names: Vec<String>,
    /// Number of PSA draws `N`.
    pub n_draws: usize,
    /// Per-threshold CEAC/CEAF evaluations.
    pub points: Vec<CeacCeafPoint>,
}

/// Computes the efficiency frontier, strict/extended dominance status, and frontier ICERs
/// (Karlsson & Johannesson 1996; Briggs et al. 2006).
pub fn compute_frontier(strategies: &[StrategySummary]) -> Result<FrontierResult> {
    if strategies.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_frontier"),
        });
    }
    for (idx, st) in strategies.iter().enumerate() {
        if !st.expected_cost.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("compute_frontier strategies[{idx}].expected_cost"),
                value: st.expected_cost,
            });
        }
        if !st.expected_qaly.is_finite() {
            return Err(MarkovceaError::NonFiniteValue {
                context: format!("compute_frontier strategies[{idx}].expected_qaly"),
                value: st.expected_qaly,
            });
        }
    }

    let n = strategies.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = &strategies[a];
        let sb = &strategies[b];
        sa.expected_qaly
            .total_cmp(&sb.expected_qaly)
            .then_with(|| sa.expected_cost.total_cmp(&sb.expected_cost))
            .then_with(|| sa.strategy_index.cmp(&sb.strategy_index))
    });

    // Pass 1: Strict (strong) dominance
    let mut statuses = vec![DominanceStatus::Undominated; n];
    for &j in &order {
        let ej = strategies[j].expected_qaly;
        let cj = strategies[j].expected_cost;
        for &i in &order {
            if i == j {
                continue;
            }
            let ei = strategies[i].expected_qaly;
            let ci = strategies[i].expected_cost;
            if ei >= ej && ci <= cj && (ei > ej || ci < cj) {
                statuses[j] = DominanceStatus::StrictlyDominated;
                break;
            }
        }
    }

    // Pass 2: Extended (weak) dominance via Andrew's lower convex hull on (E, C)
    // Skip exact (E, C) duplicates from the hull slope test so division by zero never occurs.
    let mut hull: Vec<usize> = Vec::new();
    let mut exact_ties_of_hull: Vec<(usize, usize)> = Vec::new();

    for &u in &order {
        if statuses[u] != DominanceStatus::Undominated {
            continue;
        }
        if let Some(&top) = hull.last() {
            let de = (strategies[u].expected_qaly - strategies[top].expected_qaly).abs();
            let dc = (strategies[u].expected_cost - strategies[top].expected_cost).abs();
            if de <= 1.0e-15 && dc <= 1.0e-15 {
                exact_ties_of_hull.push((u, top));
                continue;
            }
        }

        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let lhs = (strategies[b].expected_cost - strategies[a].expected_cost)
                * (strategies[u].expected_qaly - strategies[b].expected_qaly);
            let rhs = (strategies[u].expected_cost - strategies[b].expected_cost)
                * (strategies[b].expected_qaly - strategies[a].expected_qaly);
            if lhs >= rhs {
                let popped = hull.pop();
                if let Some(p_idx) = popped {
                    statuses[p_idx] = DominanceStatus::ExtendedlyDominated;
                    // Any strategy exactly tied with a popped extendedly-dominated strategy
                    // is also extendedly dominated.
                    for &(tie_idx, anchor) in &exact_ties_of_hull {
                        if anchor == p_idx {
                            statuses[tie_idx] = DominanceStatus::ExtendedlyDominated;
                        }
                    }
                }
            } else {
                break;
            }
        }
        hull.push(u);
    }

    // Build lookup from slice index -> frontier position
    let mut frontier_pos: Vec<Option<usize>> = vec![None; n];
    for (pos, &idx) in hull.iter().enumerate() {
        frontier_pos[idx] = Some(pos);
    }

    let mut rows = Vec::with_capacity(n);
    for &idx in &order {
        let st = &strategies[idx];
        let status = statuses[idx];
        let (inc_c, inc_e, icer, comp) = if status == DominanceStatus::Undominated {
            if let Some(pos) = frontier_pos[idx] {
                if pos == 0 {
                    (None, None, None, None)
                } else {
                    let prev = hull[pos - 1];
                    let dc = st.expected_cost - strategies[prev].expected_cost;
                    let de = st.expected_qaly - strategies[prev].expected_qaly;
                    let ratio = if de > 0.0 { Some(dc / de) } else { None };
                    (
                        Some(dc),
                        Some(de),
                        ratio,
                        Some(strategies[prev].strategy_index),
                    )
                }
            } else {
                // Exact tie with an undominated frontier point
                (Some(0.0), Some(0.0), None, None)
            }
        } else {
            (None, None, None, None)
        };

        rows.push(IcerRow {
            strategy_index: st.strategy_index,
            strategy_name: st.strategy_name.clone(),
            expected_cost: st.expected_cost,
            expected_qaly: st.expected_qaly,
            status,
            incremental_cost: inc_c,
            incremental_qaly: inc_e,
            icer,
            comparator_index: comp,
        });
    }

    let frontier_indices: Vec<usize> = hull
        .iter()
        .map(|&idx| strategies[idx].strategy_index)
        .collect();

    Ok(FrontierResult {
        rows,
        frontier_indices,
    })
}

/// Computes NMB, INMB, and NHB summaries at a specified WTP threshold and reference strategy.
pub fn compute_nmb(
    draws: &PsaDraws,
    wtp: f64,
    reference_strategy: usize,
) -> Result<Vec<NmbSummary>> {
    if !wtp.is_finite() || wtp < 0.0 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("compute_nmb::wtp"),
            detail: format!("wtp must be finite and >= 0, got {wtp}"),
        });
    }
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    if n == 0 || d_count == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_nmb"),
        });
    }
    if reference_strategy >= d_count {
        return Err(MarkovceaError::IndexOutOfBounds {
            context: String::from("compute_nmb::reference_strategy"),
            index: reference_strategy,
            len: d_count,
        });
    }

    let c_slice = draws.costs.as_slice();
    let e_slice = draws.qalys.as_slice();

    let mean_c = column_means_row_major(c_slice, n, d_count);
    let mean_e = column_means_row_major(e_slice, n, d_count);

    let ref_mean_nmb = wtp * mean_e[reference_strategy] - mean_c[reference_strategy];

    let mut welfords = vec![WelfordAccumulator::new(); d_count];
    let mut pos_counts = vec![0usize; d_count];

    for i in 0..n {
        let row_base = i * d_count;
        let nmb_ref =
            wtp * e_slice[row_base + reference_strategy] - c_slice[row_base + reference_strategy];
        for d in 0..d_count {
            let nmb_d = wtp * e_slice[row_base + d] - c_slice[row_base + d];
            welfords[d].push(nmb_d)?;
            if nmb_d > nmb_ref {
                pos_counts[d] += 1;
            }
        }
    }

    let mut out = Vec::with_capacity(d_count);
    for d in 0..d_count {
        let mean_nmb = wtp * mean_e[d] - mean_c[d];
        let mean_inmb = mean_nmb - ref_mean_nmb;
        let mean_nhb = if wtp > 0.0 {
            Some(mean_e[d] - mean_c[d] / wtp)
        } else {
            None
        };
        out.push(NmbSummary {
            strategy_index: d,
            strategy_name: draws.strategy_names[d].clone(),
            wtp,
            mean_nmb,
            sd_nmb: welfords[d].std_dev().unwrap_or(0.0),
            mean_inmb,
            mean_nhb,
            prob_inmb_positive: (pos_counts[d] as f64) / (n as f64),
        });
    }
    Ok(out)
}

/// Computes exact CEAC probabilities and CEAF frontier across `wtp_grid` from PSA draws
/// (Fenwick et al. 2001; Barton et al. 2008).
pub fn compute_ceac_ceaf(draws: &PsaDraws, wtp_grid: &[f64]) -> Result<CeacCeafResult> {
    compute_ceac_ceaf_with_threads(draws, wtp_grid, 0)
}

/// Multi-core exact CEAC/CEAF computation via `std::thread::scope`.
///
/// Produces bit-for-bit identical probabilities across arbitrary thread counts (`0` uses
/// `std::thread::available_parallelism`).
pub fn compute_ceac_ceaf_with_threads(
    draws: &PsaDraws,
    wtp_grid: &[f64],
    n_threads: usize,
) -> Result<CeacCeafResult> {
    if wtp_grid.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_ceac_ceaf::wtp_grid"),
        });
    }
    for (idx, &w) in wtp_grid.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: format!("compute_ceac_ceaf::wtp_grid[{idx}]"),
                detail: format!("WTP must be finite and >= 0, got {w}"),
            });
        }
    }
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    if n == 0 || d_count == 0 {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("compute_ceac_ceaf::draws"),
        });
    }

    let c_slice = draws.costs.as_slice();
    let e_slice = draws.qalys.as_slice();

    let mean_c = column_means_row_major_parallel(c_slice, n, d_count, n_threads);
    let mean_e = column_means_row_major_parallel(e_slice, n, d_count, n_threads);

    let k_wtp = wtp_grid.len();
    let threads = if n_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        n_threads
    }
    .clamp(1, (n / 1024).max(1));

    let count_chunk = |c_chunk: &[f64], e_chunk: &[f64]| -> Vec<usize> {
        let mut wins = vec![0usize; k_wtp * d_count];
        for (c_row, e_row) in c_chunk
            .chunks_exact(d_count)
            .zip(e_chunk.chunks_exact(d_count))
        {
            for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
                let mut best_d = 0usize;
                let mut best_val = wtp * e_row[0] - c_row[0];
                for d in 1..d_count {
                    let val = wtp * e_row[d] - c_row[d];
                    if val > best_val {
                        best_val = val;
                        best_d = d;
                    }
                }
                wins[w_idx * d_count + best_d] += 1;
            }
        }
        wins
    };

    let total_wins = if threads <= 1 || n * k_wtp < 16_384 {
        count_chunk(c_slice, e_slice)
    } else {
        let rows_per_chunk = n.div_ceil(threads);
        let partials: Vec<Result<Vec<usize>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = c_slice
                .chunks(rows_per_chunk * d_count)
                .zip(e_slice.chunks(rows_per_chunk * d_count))
                .map(|(c_chunk, e_chunk)| scope.spawn(move || count_chunk(c_chunk, e_chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| MarkovceaError::InvalidParameter {
                        context: String::from("compute_ceac_ceaf_with_threads worker"),
                        detail: String::from("worker thread panicked"),
                    })
                })
                .collect()
        });
        let mut merged = vec![0usize; k_wtp * d_count];
        for part_res in partials {
            let part = part_res?;
            for (dst, &src) in merged.iter_mut().zip(part.iter()) {
                *dst += src;
            }
        }
        merged
    };

    let inv_n = 1.0 / (n as f64);
    let mut points = Vec::with_capacity(k_wtp);
    for (w_idx, &wtp) in wtp_grid.iter().enumerate() {
        let mut expected_nmb = Vec::with_capacity(d_count);
        let mut opt_d = 0usize;
        let mut best_enmb = f64::NEG_INFINITY;
        for d in 0..d_count {
            let enmb = wtp * mean_e[d] - mean_c[d];
            expected_nmb.push(enmb);
            if enmb > best_enmb {
                best_enmb = enmb;
                opt_d = d;
            }
        }
        let win_row = &total_wins[w_idx * d_count..(w_idx + 1) * d_count];
        let ceac_probs: Vec<f64> = win_row.iter().map(|&w| (w as f64) * inv_n).collect();
        let ceaf_prob = ceac_probs[opt_d];

        points.push(CeacCeafPoint {
            wtp,
            ceac_probs,
            optimal_strategy: opt_d,
            ceaf_prob,
            expected_nmb,
        });
    }

    Ok(CeacCeafResult {
        strategy_names: draws.strategy_names.clone(),
        n_draws: n,
        points,
    })
}
