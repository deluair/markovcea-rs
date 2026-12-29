#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle & benchmark for markovcea-rs.

Implements from first principles (no shared code with Rust):
  1. Gompertz-Makeham calibration to life expectancy e0 (scipy.integrate.quad + brentq).
  2. Time-varying 5-state, 4-strategy, 40-cycle Markov cohort model across all 4 cycle
     correction & discounting conventions (None/DiscreteStart, HalfCycle/DiscreteStart,
     LifeTable/Continuous, Simpson/Continuous).
  3. Efficiency frontier (strict + extended dominance lower convex hull) and ICERs.
  4. NMB / INMB / NHB summaries, vectorized CEAC/CEAF, and opportunity-loss exact EVPI.
  5. Strong, Oakley & Brennan (2014, MDM) regression-based EVPPI:
       - Multivariate polynomial OLS via column-pivoted QR (degree 3)
       - Penalized natural cubic regression spline GAM (Wood 2017) with sum-to-zero
         identifiability, optional tensor-product interaction, and GCV smoothing selection
       - Inducing-point Subset-of-Regressors Gaussian Process with linear mean & GCV nugget
  6. Full end-to-end scale benchmark (cohort + 100,000 correlated PSA + 50,000 CRN
     microsimulation + 21-WTP CEAC/CEAF + EVPI + EVPPI poly + GAM).

Writes JSON results to benchmarks/python_results.json (including wall-clock ms and peak RSS MB).
"""

from __future__ import annotations

import argparse
import functools
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, linalg, optimize

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARITY = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
DEFAULT_SCALE = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
DEFAULT_CAL = REPO_ROOT / "benchmarks" / "data" / "calibration.json"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "python_results.json"

PARITY_WTPS = np.array([0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0], dtype=np.float64)
BENCH_WTPS = np.arange(21, dtype=np.float64) * 10_000.0

CANONICAL_CAL: dict[str, float] = {
    "life_expectancy_e0": 78.7,
    "life_expectancy_se": 1.5,
    "annual_drug_cost_soc": 4_200.0,
    "annual_drug_cost_mono": 8_800.0,
    "annual_drug_cost_targeted": 15_600.0,
    "annual_drug_cost_combo": 26_500.0,
    "drug_cost_cv": 0.16,
    "acute_toll_cost": 16_500.0,
    "progressed_annual_cost": 19_200.0,
}

STRATEGY_NAMES = [
    "Standard of Care",
    "Monotherapy (Gen-1)",
    "Targeted Therapy",
    "Combination Regimen",
]


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (handles macOS bytes vs Linux KiB)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def load_matched_psa_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Load matched-draw PSA CSV matching markovcea-cli column conventions."""
    df = pd.read_csv(path)
    cost_cols = sorted(
        [(int(c.split("_")[-1]), c) for c in df.columns if c.lower().startswith("cost_") and c.split("_")[-1].isdigit()],
        key=lambda x: x[0],
    )
    qaly_cols = sorted(
        [(int(c.split("_")[-1]), c) for c in df.columns if c.lower().startswith("qaly_") and c.split("_")[-1].isdigit()],
        key=lambda x: x[0],
    )
    if len(cost_cols) < 2 or [k for k, _ in cost_cols] != [k for k, _ in qaly_cols]:
        raise ValueError(f"Invalid matched PSA CSV schema in {path}")

    used = {c for _, c in cost_cols} | {c for _, c in qaly_cols}
    skip = {"draw", "draw_id", "iter", "iteration", "sim", "sim_id", "id", "row"}
    param_cols = [c for c in df.columns if c not in used and c.lower() not in skip]

    strategy_names = [f"Strategy_{k}" for k, _ in cost_cols]
    costs = df[[c for _, c in cost_cols]].to_numpy(dtype=np.float64, copy=True)
    qalys = df[[c for _, c in qaly_cols]].to_numpy(dtype=np.float64, copy=True)
    params = df[param_cols].to_numpy(dtype=np.float64, copy=True) if param_cols else np.empty((len(df), 0), dtype=np.float64)
    return costs, qalys, params, strategy_names, param_cols


def calibrate_gompertz_makeham(target_e0: float, alpha: float = 0.0005, gamma: float = 0.085, max_age: float = 120.0) -> float:
    """Calibrate Gompertz scale beta so life expectancy at birth equals target_e0."""

    def resid(u: float) -> float:
        beta = np.exp(u)

        def surv(x: float) -> float:
            gx = gamma * x
            if gx > 700.0:
                return 0.0
            h = alpha * x + (beta / gamma) * np.expm1(gx)
            return 0.0 if h > 745.0 else float(np.exp(-h))

        e0, _ = integrate.quad(surv, 0.0, max_age, epsabs=1e-13, epsrel=1e-13, limit=250)
        return e0 - target_e0

    u0 = float(np.clip(np.log(gamma * np.exp(-gamma * target_e0)), -40.0, 10.0))
    lo, hi = u0, u0
    while resid(lo) <= 0.0:
        lo -= 2.0
    while resid(hi) >= 0.0:
        hi += 2.0
    return float(np.exp(optimize.brentq(resid, lo, hi, xtol=1e-13, rtol=1e-13)))


def competing_risk_probs(hazards: np.ndarray, dt: float) -> np.ndarray:
    """Convert SxS off-diagonal cause-specific hazard matrix to stochastic probabilities."""
    s = hazards.shape[0]
    probs = np.zeros((s, s), dtype=np.float64)
    for i in range(s):
        h_tot = float(np.sum(hazards[i, :]) - hazards[i, i])
        x = h_tot * dt
        if x > 1e-8:
            scale = -np.expm1(-x) / x
        else:
            scale = 1.0 - 0.5 * x + (x * x) / 6.0 - (x**3) / 24.0 + (x**4) / 120.0
        probs[i, :] = hazards[i, :] * (dt * scale)
        probs[i, i] = np.exp(-x)
    return probs


def build_base_model_specs(cal: dict[str, float]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float], np.ndarray]:
    """Return hazard matrices, state costs, state utilities, initial costs, and toll matrix."""
    base_h = np.array(
        [
            [0.0, 0.13, 0.04, 0.05, 0.02],
            [0.0, 0.0, 0.09, 0.01, 0.15],
            [0.14, 0.44, 0.0, 0.04, 0.26],
            [0.06, 0.02, 0.01, 0.0, 0.01],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    mono_h = base_h.copy()
    mono_h[0, 1] = 0.13 * 0.86
    mono_h[1, 4] = 0.15 * 0.90

    targ_h = base_h.copy()
    targ_h[0, 1] = 0.13 * 0.72
    targ_h[0, 3] = 0.05 * 1.25
    targ_h[1, 4] = 0.15 * 0.78

    combo_h = base_h.copy()
    combo_h[0, 1] = 0.13 * 0.58
    combo_h[0, 3] = 0.05 * 1.50
    combo_h[1, 4] = 0.15 * 0.66

    soc_c = cal["annual_drug_cost_soc"]
    mono_c = cal["annual_drug_cost_mono"]
    targ_c = cal["annual_drug_cost_targeted"]
    combo_c = cal["annual_drug_cost_combo"]
    acute_toll = cal["acute_toll_cost"]
    prog_c = cal["progressed_annual_cost"]
    acute_c = acute_toll * 1.90
    rem_c = soc_c * 0.45

    tolls = np.zeros((5, 5), dtype=np.float64)
    tolls[0, 2] = acute_toll
    tolls[1, 2] = acute_toll * 1.15
    tolls[1, 4] = acute_toll * 0.55

    state_costs = [
        np.array([soc_c, prog_c, acute_c, rem_c, 0.0], dtype=np.float64),
        np.array([mono_c, prog_c + 0.35 * (mono_c - soc_c), acute_c, rem_c, 0.0], dtype=np.float64),
        np.array([targ_c, prog_c + 0.45 * (targ_c - soc_c), acute_c, rem_c * 1.15, 0.0], dtype=np.float64),
        np.array([combo_c, prog_c + 0.55 * (combo_c - soc_c), acute_c, rem_c * 1.30, 0.0], dtype=np.float64),
    ]
    state_utils = [
        np.array([0.80, 0.58, 0.44, 0.90, 0.0], dtype=np.float64),
        np.array([0.81, 0.59, 0.44, 0.90, 0.0], dtype=np.float64),
        np.array([0.83, 0.61, 0.45, 0.92, 0.0], dtype=np.float64),
        np.array([0.85, 0.63, 0.45, 0.93, 0.0], dtype=np.float64),
    ]
    init_costs = [800.0, 1_100.0, 1_600.0, 2_400.0]
    return [base_h, mono_h, targ_h, combo_h], state_costs, state_utils, init_costs, tolls


def _nodal_weights(n_cycles: int, dt: float, rule: str) -> np.ndarray:
    w = np.zeros(n_cycles + 1, dtype=np.float64)
    if rule == "none":
        w[:n_cycles] = dt
    elif rule in ("half_cycle", "life_table"):
        w[0] = 0.5 * dt
        w[1:n_cycles] = dt
        w[n_cycles] = 0.5 * dt
    elif rule == "simpson":
        if n_cycles == 1:
            w[:] = 0.5 * dt
        elif n_cycles % 2 == 0:
            w[0] = w[n_cycles] = dt / 3.0
            w[1:n_cycles:2] = 4.0 * dt / 3.0
            w[2:n_cycles:2] = 2.0 * dt / 3.0
        else:
            split = n_cycles - 3
            if split >= 2:
                w[0] += dt / 3.0
                w[split] += dt / 3.0
                w[1:split:2] += 4.0 * dt / 3.0
                w[2:split:2] += 2.0 * dt / 3.0
            w[split] += 3.0 * dt / 8.0
            w[split + 1] += 9.0 * dt / 8.0
            w[split + 2] += 9.0 * dt / 8.0
            w[n_cycles] += 3.0 * dt / 8.0
    else:
        raise ValueError(f"Unknown cycle correction rule: {rule}")
    return w


def _continuous_cycle_weight(rate: float, dt: float, k: np.ndarray) -> np.ndarray:
    if rate == 0.0:
        return np.full_like(k, dt, dtype=np.float64)
    delta = np.log1p(rate)
    x = delta * dt
    expm1_div = -np.expm1(-x) / x if x > 1e-8 else (1.0 - 0.5 * x + x * x / 6.0 - x**3 / 24.0)
    return np.exp(-delta * k * dt) * dt * expm1_div


def run_cohort_rule(
    cal: dict[str, float],
    rule: str,
    disc_method: str,
    n_cycles: int = 40,
    dt: float = 1.0,
    start_age: float = 62.0,
    rate_c: float = 0.03,
    rate_e: float = 0.03,
    alpha: float = 0.0005,
    gamma: float = 0.085,
) -> dict[str, Any]:
    """Run deterministic 5-state 4-strategy Markov cohort under a given rule/discounting pair."""
    beta = calibrate_gompertz_makeham(cal["life_expectancy_e0"], alpha=alpha, gamma=gamma, max_age=120.0)
    hazards, state_costs, state_utils, init_costs, tolls = build_base_model_specs(cal)
    ly_ind = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)

    k_nodes = np.arange(n_cycles + 1, dtype=np.float64)
    t_idx = np.arange(n_cycles, dtype=np.float64)
    shift = {"discrete_start": 0.0, "discrete_mid": 0.5, "discrete_end": 1.0, "continuous": 0.0}[disc_method]
    toll_shift = {"discrete_start": 0.0, "discrete_mid": 0.5, "discrete_end": 1.0, "continuous": 0.5}[disc_method]
    nodal_w = _nodal_weights(n_cycles, dt, rule)

    def _state_integral(occ: np.ndarray, payoff: np.ndarray, rate: float) -> float:
        flows = occ @ payoff
        if rule == "none":
            if disc_method == "continuous":
                w = _continuous_cycle_weight(rate, dt, t_idx)
            else:
                w = dt * (1.0 + rate) ** (-(t_idx + shift) * dt)
            return float(np.sum(w * flows[:n_cycles]))
        if rule == "life_table":
            mid = 0.5 * (flows[:n_cycles] + flows[1:])
            if disc_method == "continuous":
                w = _continuous_cycle_weight(rate, dt, t_idx)
            else:
                w = dt * (1.0 + rate) ** (-(t_idx + shift) * dt)
            return float(np.sum(w * mid))
        disc = (1.0 + rate) ** (-(k_nodes + shift) * dt) if rate > 0.0 else np.ones(n_cycles + 1)
        return float(np.sum(nodal_w * disc * flows))

    strategies_out = []
    summaries = []
    for d in range(4):
        occ = np.zeros((n_cycles + 1, 5), dtype=np.float64)
        occ[0, 0] = 1.0
        disc_toll_c = 0.0
        undisc_toll_c = 0.0
        for t in range(n_cycles):
            age_t = start_age + t * dt
            mu_bg = alpha + (beta / gamma) * np.exp(gamma * age_t) * np.expm1(gamma * dt) / dt
            h_t = hazards[d].copy()
            h_t[:4, 4] += mu_bg
            p_t = competing_risk_probs(h_t, dt)
            toll_t = float(np.sum((occ[t, :, None] * p_t) * tolls))
            d_toll = (1.0 + rate_c) ** (-(t + toll_shift) * dt) if rate_c > 0.0 else 1.0
            disc_toll_c += d_toll * toll_t
            undisc_toll_c += toll_t
            occ[t + 1] = occ[t] @ p_t

        total_cost = init_costs[d] + _state_integral(occ, state_costs[d], rate_c) + disc_toll_c
        undisc_cost = init_costs[d] + _state_integral(occ, state_costs[d], 0.0) + undisc_toll_c
        total_qaly = _state_integral(occ, state_utils[d], rate_e)
        undisc_qaly = _state_integral(occ, state_utils[d], 0.0)
        life_years = _state_integral(occ, ly_ind, 0.0)

        strategies_out.append(
            {
                "strategy_index": d,
                "strategy_name": STRATEGY_NAMES[d],
                "total_cost": total_cost,
                "total_qaly": total_qaly,
                "undiscounted_cost": undisc_cost,
                "undiscounted_qaly": undisc_qaly,
                "life_years": life_years,
            }
        )
        summaries.append((d, STRATEGY_NAMES[d], total_cost, total_qaly))

    return {
        "strategies": strategies_out,
        "frontier": compute_frontier(summaries),
    }


def compute_frontier(summaries: list[tuple[int, str, float, float]]) -> dict[str, Any]:
    """Efficiency frontier via strict dominance pass + Andrew's lower convex hull."""
    items = list(summaries)
    n = len(items)

    def cmp_fn(a: int, b: int) -> int:
        ea, ca, ia = items[a][3], items[a][2], items[a][0]
        eb, cb, ib = items[b][3], items[b][2], items[b][0]
        if abs(ea - eb) <= 1e-15:
            if abs(ca - cb) <= 1e-15:
                return -1 if ia < ib else (1 if ia > ib else 0)
            return -1 if ca < cb else 1
        return -1 if ea < eb else 1

    order = sorted(range(n), key=functools.cmp_to_key(cmp_fn))

    statuses = ["undominated"] * n
    for j in order:
        ej, cj = items[j][3], items[j][2]
        for i in order:
            if i == j:
                continue
            ei, ci = items[i][3], items[i][2]
            if ei >= ej and ci <= cj and (ei > ej or ci < cj):
                statuses[j] = "strictly_dominated"
                break

    hull: list[int] = []
    ties: list[tuple[int, int]] = []
    for u in order:
        if statuses[u] != "undominated":
            continue
        if hull and abs(items[u][3] - items[hull[-1]][3]) <= 1e-15 and abs(items[u][2] - items[hull[-1]][2]) <= 1e-15:
            ties.append((u, hull[-1]))
            continue
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            lhs = (items[b][2] - items[a][2]) * (items[u][3] - items[b][3])
            rhs = (items[u][2] - items[b][2]) * (items[b][3] - items[a][3])
            if lhs >= rhs:
                popped = hull.pop()
                statuses[popped] = "extendedly_dominated"
                for t_idx, anchor in ties:
                    if anchor == popped:
                        statuses[t_idx] = "extendedly_dominated"
            else:
                break
        hull.append(u)

    frontier_pos = {idx: pos for pos, idx in enumerate(hull)}
    rows = []
    for idx in order:
        s_idx, s_name, ec, ee = items[idx]
        st = statuses[idx]
        inc_c = inc_e = icer = comp = None
        if st == "undominated":
            if idx in frontier_pos:
                pos = frontier_pos[idx]
                if pos > 0:
                    prev = hull[pos - 1]
                    inc_c = ec - items[prev][2]
                    inc_e = ee - items[prev][3]
                    icer = inc_c / inc_e if inc_e > 0.0 else None
                    comp = items[prev][0]
            else:
                inc_c = 0.0
                inc_e = 0.0
        rows.append(
            {
                "strategy_index": s_idx,
                "strategy_name": s_name,
                "expected_cost": ec,
                "expected_qaly": ee,
                "status": st,
                "incremental_cost": inc_c,
                "incremental_qaly": inc_e,
                "icer": icer,
                "comparator_index": comp,
            }
        )
    return {
        "frontier_indices": [items[i][0] for i in hull],
        "rows": rows,
    }


def compute_nmb(costs: np.ndarray, qalys: np.ndarray, strategy_names: list[str], wtp: float, ref: int = 0) -> list[dict[str, Any]]:
    """Compute NMB, INMB, NHB, sample SD (ddof=1), and P(INMB > 0)."""
    mean_c = costs.mean(axis=0)
    mean_e = qalys.mean(axis=0)
    nmb = wtp * qalys - costs
    nmb_ref = nmb[:, ref : ref + 1]
    ref_mean = float(wtp * mean_e[ref] - mean_c[ref])

    out = []
    for d, name in enumerate(strategy_names):
        m_nmb = float(wtp * mean_e[d] - mean_c[d])
        out.append(
            {
                "strategy_index": d,
                "strategy_name": name,
                "wtp": float(wtp),
                "mean_nmb": m_nmb,
                "sd_nmb": float(nmb[:, d].std(ddof=1)),
                "mean_inmb": m_nmb - ref_mean,
                "mean_nhb": float(mean_e[d] - mean_c[d] / wtp) if wtp > 0.0 else None,
                "prob_inmb_positive": float(np.mean(nmb[:, d] > nmb_ref[:, 0])),
            }
        )
    return out


def compute_ceac_ceaf_and_evpi(
    costs: np.ndarray,
    qalys: np.ndarray,
    strategy_names: list[str],
    wtps: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Vectorized CEAC, CEAF, and exact opportunity-loss EVPI across WTP grid."""
    n, d_count = costs.shape
    mean_c = costs.mean(axis=0)
    mean_e = qalys.mean(axis=0)

    ceac_points = []
    evpi_points = []
    for wtp in wtps:
        w = float(wtp)
        enmb = w * mean_e - mean_c
        opt_d = int(np.argmax(enmb))

        nmb = w * qalys - costs
        winners = np.argmax(nmb, axis=1)
        counts = np.bincount(winners, minlength=d_count)
        probs = counts.astype(np.float64) / float(n)

        max_nmb = nmb.max(axis=1)
        opp_loss = np.maximum(0.0, max_nmb - nmb[:, opt_d])
        evpi = float(np.mean(opp_loss))
        mcse = float(opp_loss.std(ddof=1) / np.sqrt(n))

        ceac_points.append(
            {
                "wtp": w,
                "optimal_strategy": opt_d,
                "ceaf_prob": float(probs[opt_d]),
                "ceac_probs": [float(x) for x in probs],
                "expected_nmb": [float(x) for x in enmb],
            }
        )
        evpi_points.append(
            {
                "wtp": w,
                "evpi": evpi,
                "mcse": mcse,
                "optimal_strategy": opt_d,
                "population_evpi": None,
            }
        )

    return (
        {"n_draws": n, "strategy_names": list(strategy_names), "points": ceac_points},
        {"n_draws": n, "points": evpi_points},
    )


def _standardize_active(params: np.ndarray, indices: list[int]) -> np.ndarray:
    sub = params[:, indices]
    mu = sub.mean(axis=0)
    sd = sub.std(axis=0, ddof=1)
    active = sd > 1e-15
    if not np.any(active):
        return np.empty((params.shape[0], 0), dtype=np.float64)
    return (sub[:, active] - mu[active]) / sd[active]


def _poly_exponents(p: int, degree: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []

    def rec(dim: int, rem: int, cur: list[int]) -> None:
        if dim + 1 == p:
            cur[dim] = rem
            out.append(tuple(cur))
            cur[dim] = 0
            return
        for e in range(rem, -1, -1):
            cur[dim] = e
            rec(dim + 1, rem - e, cur)
        cur[dim] = 0

    for total_deg in range(degree + 1):
        rec(0, total_deg, [0] * p)
    return out


def _evppi_from_fitted(g_full: np.ndarray) -> float:
    """Opportunity-loss EVPPI from (N, D) fitted NMB/INMB matrix."""
    n, d_count = g_full.shape
    if d_count <= 1 or n == 0:
        return 0.0
    opt_d = int(np.argmax(g_full.mean(axis=0)))
    loss = np.maximum(0.0, g_full.max(axis=1) - g_full[:, opt_d])
    return max(0.0, float(loss.mean()))


def _diagnostics(y: np.ndarray, fitted: np.ndarray, edf: float, strategy_index: int, penalties: list[float]) -> dict[str, Any]:
    n = y.shape[0]
    y_mean = float(y.mean())
    tss = float(np.sum((y - y_mean) ** 2))
    rss = float(np.sum((y - fitted) ** 2))
    r2 = float(np.clip(1.0 - rss / tss, -1.0, 1.0)) if tss > 0.0 else 0.0
    res_df = max(0.0, float(n) - edf)
    adj_r2 = 1.0 - (rss / res_df) / (tss / (n - 1.0)) if (tss > 0.0 and res_df > 0.0 and n > 1) else r2
    gcv = (float(n) * rss / (res_df * res_df)) if res_df > 1e-12 else float("inf")
    return {
        "strategy_index": strategy_index,
        "r_squared": r2,
        "adj_r_squared": float(adj_r2),
        "edf": float(edf),
        "residual_df": float(res_df),
        "gcv_score": float(gcv),
        "selected_penalties": [float(x) for x in penalties],
    }


def _extract_targets_inmb(costs: np.ndarray, qalys: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    target_d = list(range(1, costs.shape[1]))
    te = qalys[:, 1:] - qalys[:, :1]
    tc = costs[:, 1:] - costs[:, :1]
    return te, tc, target_d


def compute_evppi_poly(
    costs: np.ndarray,
    qalys: np.ndarray,
    params: np.ndarray,
    param_names: list[str],
    wtps: np.ndarray,
    evpi_vals: list[float],
    indices: list[int],
    degree: int = 3,
) -> dict[str, Any]:
    """Polynomial OLS EVPPI via column-pivoted Householder QR with exact linear-in-WTP projection."""
    n, d_count = costs.shape
    x_std = _standardize_active(params, indices)
    p = x_std.shape[1]
    exps = _poly_exponents(p, degree)
    q_cols = len(exps)
    phi = np.ones((n, q_cols), dtype=np.float64)
    for col_idx, exp in enumerate(exps):
        val = np.ones(n, dtype=np.float64)
        for j, e in enumerate(exp):
            if e > 0:
                val = val * (x_std[:, j] ** e)
        phi[:, col_idx] = val

    q_mat, r_mat, _ = linalg.qr(phi, mode="economic", pivoting=True)
    r_diag = np.abs(np.diag(r_mat))
    rank = int(np.sum(r_diag > (1e-12 * max(n, q_cols) * r_diag[0]))) if r_diag.size and r_diag[0] > 0 else 0
    q_thin = q_mat[:, :rank]

    te, tc, target_d = _extract_targets_inmb(costs, qalys)
    g_e = q_thin @ (q_thin.T @ te)
    g_c = q_thin @ (q_thin.T @ tc)

    points = []
    for w_idx, wtp in enumerate(wtps):
        w = float(wtp)
        g_full = np.zeros((n, d_count), dtype=np.float64)
        diags = []
        for t_idx, d in enumerate(target_d):
            y_lam = w * te[:, t_idx] - tc[:, t_idx]
            gd = w * g_e[:, t_idx] - g_c[:, t_idx]
            g_full[:, d] = gd
            diags.append(_diagnostics(y_lam, gd, float(rank), d, []))
        evppi = _evppi_from_fitted(g_full)
        evpi = evpi_vals[w_idx]
        points.append(
            {
                "wtp": w,
                "evppi": evppi,
                "evpi": evpi,
                "evppi_to_evpi_ratio": evppi / evpi if evpi > 0.0 else 0.0,
                "standard_error": None,
                "cv_evppi": None,
                "diagnostics": diags,
            }
        )
    return {
        "parameter_names": [param_names[i] for i in indices],
        "n_draws": n,
        "points": points,
    }


def _quantile_knots(x: np.ndarray, n_knots: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, n_knots)
    raw = np.quantile(x, qs)
    knots = [float(raw[0])]
    for v in raw[1:]:
        if abs(float(v) - knots[-1]) > 1e-12:
            knots.append(float(v))
    return np.array(knots, dtype=np.float64)


def _sum_to_zero_basis(c: np.ndarray) -> np.ndarray:
    k = c.shape[0]
    norm_c = float(np.linalg.norm(c))
    if norm_c <= 1e-15:
        z = np.zeros((k, k - 1), dtype=np.float64)
        np.fill_diagonal(z, 1.0)
        return z
    alpha = -norm_c if c[0] >= 0.0 else norm_c
    v = c.copy()
    v[0] -= alpha
    tau = 2.0 / float(np.dot(v, v))
    h_mat = np.eye(k, dtype=np.float64) - tau * np.outer(v, v)
    return h_mat[:, 1:]


def _natural_cubic_spline(x: np.ndarray, n_knots: int) -> tuple[np.ndarray, np.ndarray]:
    """Wood (2017, Ch. 5.3) cardinal natural cubic regression spline + exact penalty."""
    n = x.shape[0]
    knots = _quantile_knots(x, n_knots)
    k = knots.shape[0]
    if k < 4:
        xc = (x - x.mean())[:, None]
        return xc, np.zeros((1, 1), dtype=np.float64)

    h = np.diff(knots)
    m = k - 2
    b_tri = np.zeros((m, m), dtype=np.float64)
    for l in range(m):
        b_tri[l, l] = (h[l] + h[l + 1]) / 3.0
        if l + 1 < m:
            b_tri[l, l + 1] = b_tri[l + 1, l] = h[l + 1] / 6.0

    d_mat = np.zeros((m, k), dtype=np.float64)
    for l in range(m):
        d_mat[l, l] = 1.0 / h[l]
        d_mat[l, l + 1] = -(1.0 / h[l] + 1.0 / h[l + 1])
        d_mat[l, l + 2] = 1.0 / h[l + 1]

    f_mat = np.linalg.solve(b_tri, d_mat)
    s_raw = d_mat.T @ f_mat
    s_mat = 0.5 * (s_raw + s_raw.T)

    # Vectorized cardinal basis evaluation
    xc = np.clip(x, knots[0], knots[-1])
    l_idx = np.clip(np.searchsorted(knots, xc, side="right") - 1, 0, k - 2)
    hl = h[l_idx]
    a = (knots[l_idx + 1] - xc) / hl
    b = (xc - knots[l_idx]) / hl
    ca = (a * a * a - a) * (hl * hl) / 6.0
    cb = (b * b * b - b) * (hl * hl) / 6.0

    basis = np.zeros((n, k), dtype=np.float64)
    row_idx = np.arange(n)
    basis[row_idx, l_idx] += a
    basis[row_idx, l_idx + 1] += b

    mask_prev = l_idx > 0
    if np.any(mask_prev):
        basis[mask_prev] += ca[mask_prev, None] * f_mat[l_idx[mask_prev] - 1]
    mask_next = l_idx + 1 < k - 1
    if np.any(mask_next):
        basis[mask_next] += cb[mask_next, None] * f_mat[l_idx[mask_next]]

    z = _sum_to_zero_basis(basis.sum(axis=0))
    return basis @ z, z.T @ s_mat @ z


QR_RIDGE_JITTER_SQRT = 1e-6


def _penalty_root(s_mat: np.ndarray) -> np.ndarray:
    """Return compressed PSD square-root B (r x d) such that B^T B = s_mat."""
    eigvals, eigvecs = linalg.eigh(0.5 * (s_mat + s_mat.T))
    max_ev = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_ev <= 0.0:
        return np.empty((0, s_mat.shape[0]), dtype=np.float64)
    keep = eigvals > (1e-14 * max_ev)
    if not np.any(keep):
        return np.empty((0, s_mat.shape[0]), dtype=np.float64)
    return (np.sqrt(eigvals[keep])[:, None] * eigvecs[:, keep].T).copy()


def _qr_ridge_eval(
    r_mat: np.ndarray,
    pen_roots: list[tuple[int, np.ndarray]],
    z_lam: np.ndarray,
    rss_perp: float,
    n_obs: int,
    etas: np.ndarray,
    *,
    extra_rank: float = 0.0,
    c_q: np.ndarray | None = None,
    solve_beta: bool = False,
) -> tuple[np.ndarray | None, float, float, float]:
    """Wood (2017, §6.2.1) augmented-QR penalized least-squares evaluator."""
    k_eff, q = r_mat.shape
    pen_rows = sum(blk.shape[0] for _, blk in pen_roots)
    m_rows = k_eff + pen_rows + q
    m_aug = np.zeros((m_rows, q), dtype=np.float64)
    m_aug[:k_eff, :] = r_mat
    row_off = k_eff
    for (col_off, blk), eta in zip(pen_roots, etas):
        nr = blk.shape[0]
        if nr > 0 and eta > 0.0:
            m_aug[row_off : row_off + nr, col_off : col_off + blk.shape[1]] = np.sqrt(float(eta)) * blk
        row_off += nr
    idx = np.arange(q)
    m_aug[row_off + idx, idx] = QR_RIDGE_JITTER_SQRT

    u_mat, t_mat = linalg.qr(m_aug, mode="economic", check_finite=False)
    u_top = u_mat[:k_eff, :]
    u_top_t_z = u_top.T @ z_lam
    diff = z_lam - (u_top @ u_top_t_z)
    rss = max(0.0, rss_perp + float(np.dot(diff, diff)))

    edf_smooth = float(np.sum(u_top * u_top))
    if extra_rank > 0.0 and c_q is not None and c_q.size > 0:
        overlap = float(np.sum((u_top.T @ c_q) ** 2))
        edf = float(np.clip(extra_rank + edf_smooth - overlap, extra_rank, max(0.0, float(n_obs - 1))))
    else:
        edf = float(np.clip(edf_smooth, 0.0, min(n_obs, q)))

    denom = float(n_obs) - edf
    gcv = (float(n_obs) * rss / (denom * denom)) if denom > 1e-12 else float("inf")
    beta = linalg.solve_triangular(t_mat, u_top_t_z, lower=False, check_finite=False) if solve_beta else None
    return beta, rss, edf, gcv


def _optimize_gcv_qr(
    r_mat: np.ndarray,
    pen_roots: list[tuple[int, np.ndarray]],
    z_lam: np.ndarray,
    rss_perp: float,
    n_obs: int,
    *,
    extra_rank: float = 0.0,
    c_q: np.ndarray | None = None,
) -> tuple[list[float], np.ndarray, float, float]:
    """Coordinate golden-section GCV minimization via Wood (2017, §6.2.1) augmented QR."""
    m = len(pen_roots)

    def eval_at(log_etas: np.ndarray, *, solve_beta: bool = False) -> tuple[np.ndarray | None, float, float, float]:
        return _qr_ridge_eval(
            r_mat,
            pen_roots,
            z_lam,
            rss_perp,
            n_obs,
            np.exp(log_etas),
            extra_rank=extra_rank,
            c_q=c_q,
            solve_beta=solve_beta,
        )

    best_shared = 0.0
    best_gcv = float("inf")
    for le in np.linspace(-12.0, 16.0, 15):
        trial = np.full(m, le, dtype=np.float64)
        gcv = eval_at(trial)[3]
        if gcv < best_gcv:
            best_gcv = gcv
            best_shared = float(le)

    log_etas = np.full(m, best_shared, dtype=np.float64)
    golden = 0.5 * (3.0 - np.sqrt(5.0))
    n_passes = 1 if m == 1 else 2

    for _ in range(n_passes):
        for j in range(m):
            a = max(log_etas[j] - 4.0, -12.0)
            b = min(log_etas[j] + 4.0, 16.0)
            x1 = a + golden * (b - a)
            x2 = b - golden * (b - a)
            trial = log_etas.copy()
            trial[j] = x1
            f1 = eval_at(trial)[3]
            trial[j] = x2
            f2 = eval_at(trial)[3]
            for _ in range(16):
                if f1 < f2:
                    b, x2, f2 = x2, x1, f1
                    x1 = a + golden * (b - a)
                    trial[j] = x1
                    f1 = eval_at(trial)[3]
                else:
                    a, x1, f1 = x1, x2, f2
                    x2 = b - golden * (b - a)
                    trial[j] = x2
                    f2 = eval_at(trial)[3]
            cand = x1 if f1 < f2 else x2
            trial[j] = cand
            cand_gcv = eval_at(trial)[3]
            if cand_gcv <= best_gcv:
                best_gcv = cand_gcv
                log_etas[j] = cand

    beta, _, edf, gcv = eval_at(log_etas, solve_beta=True)
    assert beta is not None
    return [float(np.exp(le)) for le in log_etas], beta, edf, gcv


def compute_evppi_gam(
    costs: np.ndarray,
    qalys: np.ndarray,
    params: np.ndarray,
    param_names: list[str],
    wtps: np.ndarray,
    evpi_vals: list[float],
    indices: list[int],
    n_knots: int = 10,
    penalty: float = 1.0,
    auto_gcv: bool = True,
    include_interactions: bool = False,
) -> dict[str, Any]:
    """Strong-Oakley-Brennan (2014) penalized natural cubic spline GAM EVPPI via QR-reduced GCV."""
    n, d_count = costs.shape
    x_std = _standardize_active(params, indices)
    p = x_std.shape[1]

    blocks_b = []
    blocks_s = []
    for j in range(p):
        bj, sj = _natural_cubic_spline(x_std[:, j], n_knots)
        blocks_b.append(bj)
        blocks_s.append(sj)

    if include_interactions and 2 <= p <= 3:
        ik = max(4, min(n_knots, 6 if p == 2 else 5))
        inter_m = [_natural_cubic_spline(x_std[:, j], ik) for j in range(p)]
        for j in range(p):
            for k in range(j + 1, p):
                bj, sj = inter_m[j]
                bk, sk = inter_m[k]
                dj, dk = bj.shape[1], bk.shape[1]
                prod = (bj[:, :, None] * bk[:, None, :]).reshape(n, dj * dk)
                prod -= prod.mean(axis=0, keepdims=True)
                s_inter = np.kron(sj, np.eye(dk)) + np.kron(np.eye(dj), sk)
                blocks_b.append(prod)
                blocks_s.append(s_inter)

    q_total = 1 + sum(b.shape[1] for b in blocks_b)
    phi = np.zeros((n, q_total), dtype=np.float64)
    phi[:, 0] = 1.0
    pen_roots: list[tuple[int, np.ndarray]] = []
    off = 1
    for b, s in zip(blocks_b, blocks_s):
        d = b.shape[1]
        phi[:, off : off + d] = b
        pen_roots.append((off, _penalty_root(s)))
        off += d

    q_phi, r_phi = linalg.qr(phi, mode="economic", check_finite=False)
    te, tc, target_d = _extract_targets_inmb(costs, qalys)
    z_e = q_phi.T @ te
    z_c = q_phi.T @ tc
    u_e = te - q_phi @ z_e
    u_c = tc - q_phi @ z_c

    if not auto_gcv:
        etas_fixed = [float(penalty)] * len(pen_roots)
        etas_arr = np.array(etas_fixed, dtype=np.float64)
        g_e = np.empty((n, len(target_d)), dtype=np.float64)
        g_c = np.empty((n, len(target_d)), dtype=np.float64)
        fixed_edf = 0.0
        for t_idx in range(len(target_d)):
            be, _, fixed_edf, _ = _qr_ridge_eval(r_phi, pen_roots, z_e[:, t_idx], 0.0, n, etas_arr, solve_beta=True)
            bc, _, _, _ = _qr_ridge_eval(r_phi, pen_roots, z_c[:, t_idx], 0.0, n, etas_arr, solve_beta=True)
            assert be is not None and bc is not None
            g_e[:, t_idx] = phi @ be
            g_c[:, t_idx] = phi @ bc

    points = []
    for w_idx, wtp in enumerate(wtps):
        w = float(wtp)
        g_full = np.zeros((n, d_count), dtype=np.float64)
        diags = []
        for t_idx, d in enumerate(target_d):
            y_lam = w * te[:, t_idx] - tc[:, t_idx]
            if not auto_gcv:
                gd = w * g_e[:, t_idx] - g_c[:, t_idx]
                edf_d, etas_d = fixed_edf, etas_fixed
            else:
                z_lam = w * z_e[:, t_idx] - z_c[:, t_idx]
                u_lam = w * u_e[:, t_idx] - u_c[:, t_idx]
                rss_perp = float(np.dot(u_lam, u_lam))
                etas_d, beta, edf_d, _ = _optimize_gcv_qr(r_phi, pen_roots, z_lam, rss_perp, n)
                gd = phi @ beta
            g_full[:, d] = gd
            diags.append(_diagnostics(y_lam, gd, edf_d, d, etas_d))
        evppi = _evppi_from_fitted(g_full)
        evpi = evpi_vals[w_idx]
        points.append(
            {
                "wtp": w,
                "evppi": evppi,
                "evpi": evpi,
                "evppi_to_evpi_ratio": evppi / evpi if evpi > 0.0 else 0.0,
                "standard_error": None,
                "cv_evppi": None,
                "diagnostics": diags,
            }
        )
    return {
        "parameter_names": [param_names[i] for i in indices],
        "n_draws": n,
        "points": points,
    }


def _select_inducing_points(x: np.ndarray, m: int) -> np.ndarray:
    n = x.shape[0]
    m = max(1, min(m, n))
    if m == n:
        return x.copy()
    first = int(np.argmin(np.sum(x * x, axis=1)))
    chosen = [first]
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    for _ in range(1, m):
        last = x[chosen[-1]]
        diff = x - last
        d2 = np.sum(diff * diff, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        chosen.append(int(np.argmax(min_d2)))
    return x[chosen].copy()


def _median_length_scale(x: np.ndarray) -> float:
    n, p = x.shape
    sample_n = min(n, 250)
    stride = max(1, n // sample_n)
    sub = x[::stride][:sample_n]
    d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
    iu = np.triu_indices(sub.shape[0], k=1)
    dists = np.sqrt(d2[iu])
    dists = dists[dists > 0.0]
    if dists.size == 0:
        return max(1.0, float(np.sqrt(p)))
    dists.sort()
    return max(1e-3, float(dists[dists.size // 2]))


def compute_evppi_gp_sor(
    costs: np.ndarray,
    qalys: np.ndarray,
    params: np.ndarray,
    param_names: list[str],
    wtps: np.ndarray,
    evpi_vals: list[float],
    indices: list[int],
    n_inducing: int = 80,
) -> dict[str, Any]:
    """Inducing-point Subset-of-Regressors RBF Gaussian Process EVPPI with linear mean."""
    n, d_count = costs.shape
    x_std = _standardize_active(params, indices)
    x_lin = np.column_stack([np.ones(n, dtype=np.float64), x_std])
    q_lin, r_lin, _ = linalg.qr(x_lin, mode="economic", pivoting=True)
    r_diag = np.abs(np.diag(r_lin))
    lin_rank = int(np.sum(r_diag > (1e-12 * max(n, x_lin.shape[1]) * r_diag[0]))) if r_diag.size and r_diag[0] > 0 else 0
    ql = q_lin[:, :lin_rank]

    te, tc, target_d = _extract_targets_inmb(costs, qalys)
    lin_e = ql @ (ql.T @ te)
    lin_c = ql @ (ql.T @ tc)
    res_e = te - lin_e
    res_c = tc - lin_c

    ell = _median_length_scale(x_std)
    inv_2ell2 = 0.5 / (ell * ell)
    m_ind = min(n, max(4, n_inducing))
    z_ind = _select_inducing_points(x_std, m_ind)

    d2_mm = np.sum((z_ind[:, None, :] - z_ind[None, :, :]) ** 2, axis=-1)
    k_mm = np.exp(-d2_mm * inv_2ell2)
    k_mm[np.diag_indices(m_ind)] += 1e-8

    d2_nm = np.sum((x_std[:, None, :] - z_ind[None, :, :]) ** 2, axis=-1)
    k_nm = np.exp(-d2_nm * inv_2ell2)

    pen_roots = [(0, _penalty_root(k_mm))]
    q_k, r_k = linalg.qr(k_nm, mode="economic", check_finite=False)
    c_q = q_k.T @ ql
    z_e = q_k.T @ res_e
    z_c = q_k.T @ res_c
    u_e = res_e - q_k @ z_e
    u_c = res_c - q_k @ z_c

    points = []
    for w_idx, wtp in enumerate(wtps):
        w = float(wtp)
        g_full = np.zeros((n, d_count), dtype=np.float64)
        diags = []
        for t_idx, d in enumerate(target_d):
            y_lam = w * te[:, t_idx] - tc[:, t_idx]
            z_lam = w * z_e[:, t_idx] - z_c[:, t_idx]
            u_lam = w * u_e[:, t_idx] - u_c[:, t_idx]
            rss_perp = float(np.dot(u_lam, u_lam))
            etas, beta, total_edf, _ = _optimize_gcv_qr(
                r_k,
                pen_roots,
                z_lam,
                rss_perp,
                n,
                extra_rank=float(lin_rank),
                c_q=c_q,
            )
            gd = (w * lin_e[:, t_idx] - lin_c[:, t_idx]) + (k_nm @ beta)
            g_full[:, d] = gd
            diags.append(_diagnostics(y_lam, gd, total_edf, d, etas))
        evppi = _evppi_from_fitted(g_full)
        evpi = evpi_vals[w_idx]
        points.append(
            {
                "wtp": w,
                "evppi": evppi,
                "evpi": evpi,
                "evppi_to_evpi_ratio": evppi / evpi if evpi > 0.0 else 0.0,
                "standard_error": None,
                "cv_evppi": None,
                "diagnostics": diags,
            }
        )
    return {
        "parameter_names": [param_names[i] for i in indices],
        "n_draws": n,
        "points": points,
    }


def run_microsim_crn(cal: dict[str, float], n_patients: int, seed: int = 20_261_228, n_cycles: int = 40, dt: float = 1.0, start_age: float = 62.0) -> dict[str, Any]:
    """Vectorized 50k-patient CRN first-order Markov microsimulation."""
    beta = calibrate_gompertz_makeham(cal["life_expectancy_e0"])
    hazards, state_costs, state_utils, init_costs, tolls = build_base_model_specs(cal)

    k_nodes = np.arange(n_cycles + 1, dtype=np.float64)
    w_node = np.full(n_cycles + 1, dt, dtype=np.float64)
    w_node[0] = 0.5 * dt
    w_node[n_cycles] = 0.5 * dt
    wc = w_node * (1.03 ** (-k_nodes * dt))
    we = w_node * (1.03 ** (-k_nodes * dt))
    toll_dc = 1.03 ** (-np.arange(n_cycles, dtype=np.float64) * dt)

    rng = np.random.default_rng(seed)
    u_all = rng.random((n_cycles, n_patients), dtype=np.float64)
    ly_ind = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)

    mean_costs = []
    sd_costs = []
    mcse_costs = []
    mean_qalys = []
    sd_qalys = []
    mcse_qalys = []
    mean_lys = []
    all_pat_c = np.empty((4, n_patients), dtype=np.float64)
    all_pat_e = np.empty((4, n_patients), dtype=np.float64)
    inv_sqrt_m = 1.0 / np.sqrt(float(n_patients))

    for d in range(4):
        state = np.zeros(n_patients, dtype=np.int64)
        tot_c = np.full(n_patients, init_costs[d], dtype=np.float64)
        tot_e = np.zeros(n_patients, dtype=np.float64)
        tot_ly = np.zeros(n_patients, dtype=np.float64)
        sc = state_costs[d]
        su = state_utils[d]

        for t in range(n_cycles):
            age_t = start_age + t * dt
            mu_bg = 0.0005 + (beta / 0.085) * np.exp(0.085 * age_t) * np.expm1(0.085 * dt) / dt
            h_t = hazards[d].copy()
            h_t[:4, 4] += mu_bg
            p_t = competing_risk_probs(h_t, dt)
            cdf = np.cumsum(p_t, axis=1)
            cdf[:, -1] = 1.0

            tot_c += wc[t] * sc[state]
            tot_e += we[t] * su[state]
            tot_ly += w_node[t] * ly_ind[state]

            u_t = u_all[t]
            row_cdfs = cdf[state]
            next_state = (u_t[:, None] >= row_cdfs).sum(axis=1)
            next_state = np.minimum(next_state, 4)

            tot_c += toll_dc[t] * tolls[state, next_state]
            state = next_state

        tot_c += wc[n_cycles] * sc[state]
        tot_e += we[n_cycles] * su[state]
        tot_ly += w_node[n_cycles] * ly_ind[state]

        all_pat_c[d] = tot_c
        all_pat_e[d] = tot_e
        mean_costs.append(float(tot_c.mean()))
        sd_c = float(tot_c.std(ddof=1))
        sd_costs.append(sd_c)
        mcse_costs.append(sd_c * inv_sqrt_m)
        mean_qalys.append(float(tot_e.mean()))
        sd_e = float(tot_e.std(ddof=1))
        sd_qalys.append(sd_e)
        mcse_qalys.append(sd_e * inv_sqrt_m)
        mean_lys.append(float(tot_ly.mean()))

    # Paired incremental CRN contrasts vs strategy 0 (matching Rust run_microsim work)
    inc_vs_ref = []
    for d in range(1, 4):
        dc = all_pat_c[d] - all_pat_c[0]
        de = all_pat_e[d] - all_pat_e[0]
        inc_vs_ref.append(
            {
                "strategy_index": d,
                "mean_delta_cost": float(dc.mean()),
                "mcse_delta_cost": float(dc.std(ddof=1) * inv_sqrt_m),
                "mean_delta_qaly": float(de.mean()),
                "mcse_delta_qaly": float(de.std(ddof=1) * inv_sqrt_m),
                "cov_delta_cost_qaly": float(np.cov(dc, de, ddof=1)[0, 1]),
            }
        )

    return {
        "n_patients": n_patients,
        "mean_cost_0": mean_costs[0],
        "mean_qaly_0": mean_qalys[0],
        "mean_costs": mean_costs,
        "sd_costs": sd_costs,
        "mcse_costs": mcse_costs,
        "mean_qalys": mean_qalys,
        "sd_qalys": sd_qalys,
        "mcse_qalys": mcse_qalys,
        "mean_life_years": mean_lys,
        "incremental_vs_reference": inc_vs_ref,
    }


def run_parity_suite(parity_path: Path) -> dict[str, Any]:
    """Run exact deterministic cohort & matched-draw PSA/VoI parity suite."""
    t0 = time.perf_counter()
    cohort_by_rule = {
        "none_discrete_start": run_cohort_rule(CANONICAL_CAL, "none", "discrete_start"),
        "half_cycle_discrete_start": run_cohort_rule(CANONICAL_CAL, "half_cycle", "discrete_start"),
        "life_table_continuous": run_cohort_rule(CANONICAL_CAL, "life_table", "continuous"),
        "simpson_continuous": run_cohort_rule(CANONICAL_CAL, "simpson", "continuous"),
    }

    costs, qalys, params, strategy_names, param_names = load_matched_psa_csv(parity_path)
    summaries = [(d, strategy_names[d], float(costs[:, d].mean()), float(qalys[:, d].mean())) for d in range(costs.shape[1])]
    frontier = compute_frontier(summaries)
    nmb_100k = compute_nmb(costs, qalys, strategy_names, 100_000.0, ref=0)
    ceac, evpi = compute_ceac_ceaf_and_evpi(costs, qalys, strategy_names, PARITY_WTPS)
    evpi_vals = [pt["evpi"] for pt in evpi["points"]]

    evppi: dict[str, Any] = {}
    if params.shape[1] >= 1:
        evppi["poly_deg3_param0"] = compute_evppi_poly(costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0], degree=3)
        evppi["gam_fixed_eta1_param0"] = compute_evppi_gam(
            costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0], n_knots=10, penalty=1.0, auto_gcv=False, include_interactions=False
        )
        evppi["gam_auto_gcv_param0"] = compute_evppi_gam(
            costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0], n_knots=10, penalty=1.0, auto_gcv=True, include_interactions=False
        )
    if params.shape[1] >= 2:
        evppi["poly_deg3_joint01"] = compute_evppi_poly(costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0, 1], degree=3)
        evppi["gam_auto_gcv_joint01"] = compute_evppi_gam(
            costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0, 1], n_knots=8, penalty=1.0, auto_gcv=True, include_interactions=True
        )
        evppi["gp_sor_joint01"] = compute_evppi_gp_sor(costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, [0, 1], n_inducing=80)

    evpi_100k = [evpi_vals[2]]
    sweep = []
    for p_idx in range(min(params.shape[1], 10)):
        res = compute_evppi_poly(costs, qalys, params, param_names, np.array([100_000.0]), evpi_100k, [p_idx], degree=3)
        pt = res["points"][0]
        sweep.append(
            {
                "param_index": p_idx,
                "param_name": param_names[p_idx],
                "evppi_100k": pt["evppi"],
                "evppi_to_evpi_ratio": pt["evppi_to_evpi_ratio"],
            }
        )
    evppi["single_param_sweep_100k"] = sweep

    elapsed_ms = (time.perf_counter() - t0) * 1_000.0
    return {
        "n_draws": int(costs.shape[0]),
        "n_strategies": int(costs.shape[1]),
        "n_parameters": int(params.shape[1]),
        "elapsed_ms": elapsed_ms,
        "deterministic_cohort_parity": cohort_by_rule,
        "psa_frontier": frontier,
        "nmb_100k": nmb_100k,
        "ceac_ceaf": ceac,
        "evpi": evpi,
        "evppi": evppi,
    }


def _bench_matched_once(costs: np.ndarray, qalys: np.ndarray, params: np.ndarray, strategy_names: list[str], param_names: list[str]) -> dict[str, Any]:
    t_total = time.perf_counter()

    t_voi = time.perf_counter()
    summaries = [(d, strategy_names[d], float(costs[:, d].mean()), float(qalys[:, d].mean())) for d in range(costs.shape[1])]
    frontier = compute_frontier(summaries)
    ceac, evpi = compute_ceac_ceaf_and_evpi(costs, qalys, strategy_names, BENCH_WTPS)
    ceac_evpi_ms = (time.perf_counter() - t_voi) * 1_000.0

    evpi_vals = [pt["evpi"] for pt in evpi["points"]]
    focal = list(range(min(params.shape[1], 2)))

    t_ep = time.perf_counter()
    ep = compute_evppi_poly(costs, qalys, params, param_names, BENCH_WTPS, evpi_vals, focal, degree=3)
    evppi_poly_ms = (time.perf_counter() - t_ep) * 1_000.0

    t_eg = time.perf_counter()
    eg = compute_evppi_gam(
        costs, qalys, params, param_names, BENCH_WTPS, evpi_vals, focal, n_knots=10, penalty=1.0, auto_gcv=True, include_interactions=False
    )
    evppi_gam_ms = (time.perf_counter() - t_eg) * 1_000.0

    total_ms = (time.perf_counter() - t_total) * 1_000.0
    w100 = 10
    return {
        "total_ms": total_ms,
        "ceac_evpi_ms": ceac_evpi_ms,
        "evppi_poly_ms": evppi_poly_ms,
        "evppi_gam_ms": evppi_gam_ms,
        "optimal_strategy_100k": ceac["points"][w100]["optimal_strategy"],
        "ceaf_100k": ceac["points"][w100]["ceaf_prob"],
        "evpi_100k": evpi["points"][w100]["evpi"],
        "evppi_poly_100k": ep["points"][w100]["evppi"],
        "evppi_gam_100k": eg["points"][w100]["evppi"],
        "frontier": frontier,
    }


def run_scale_suite(scale_path: Path, runs: int = 3) -> dict[str, Any]:
    """Benchmark 100k matched-draw frontier + CEAC/CEAF + EVPI + EVPPI (median of warm runs)."""
    t_load = time.perf_counter()
    costs, qalys, params, strategy_names, param_names = load_matched_psa_csv(scale_path)
    csv_load_ms = (time.perf_counter() - t_load) * 1_000.0

    cold = _bench_matched_once(costs, qalys, params, strategy_names, param_names)
    warms = [_bench_matched_once(costs, qalys, params, strategy_names, param_names) for _ in range(runs)]
    totals = [w["total_ms"] for w in warms]
    last = warms[-1]

    return {
        "input_mode": "matched_psa_draws",
        "n_draws": int(costs.shape[0]),
        "n_strategies": int(costs.shape[1]),
        "n_parameters": int(params.shape[1]),
        "n_wtp_points": len(BENCH_WTPS),
        "warm_runs": runs,
        "csv_load_ms": csv_load_ms,
        "cold_ms": cold["total_ms"],
        "warm_runs_ms": totals,
        "median_ms": float(np.median(totals)),
        "min_ms": float(np.min(totals)),
        "max_ms": float(np.max(totals)),
        "stage_medians_ms": {
            "ceac_evpi": float(np.median([w["ceac_evpi_ms"] for w in warms])),
            "evppi_poly": float(np.median([w["evppi_poly_ms"] for w in warms])),
            "evppi_gam": float(np.median([w["evppi_gam_ms"] for w in warms])),
        },
        "key_estimates": {
            "optimal_strategy_100k": last["optimal_strategy_100k"],
            "ceaf_100k": last["ceaf_100k"],
            "evpi_100k": last["evpi_100k"],
            "evppi_poly_100k": last["evppi_poly_100k"],
            "evppi_gam_100k": last["evppi_gam_100k"],
            "frontier": last["frontier"],
        },
    }


def run_end_to_end_scale_once(cal: dict[str, float], n_draws: int = 100_000, n_microsim: int = 50_000) -> dict[str, Any]:
    """Full real-data-calibrated 5-state Markov cohort + 100k correlated PSA + 50k CRN microsim + VoI."""
    # Import draw/simulate helpers lazily from generate_data only for this separate end-to-end timing block
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
    import generate_data as gd

    t_total = time.perf_counter()

    t_c = time.perf_counter()
    _ = run_cohort_rule(cal, "half_cycle", "discrete_start")
    cohort_ms = (time.perf_counter() - t_c) * 1_000.0

    t_p = time.perf_counter()
    beta = calibrate_gompertz_makeham(cal["life_expectancy_e0"])
    theta = gd.draw_correlated_parameters(n_draws, cal, seed=20_261_228)
    costs, qalys = gd.simulate_markov_psa_batch(theta, cal, beta=beta, batch_size=10_000)
    psa_ms = (time.perf_counter() - t_p) * 1_000.0

    t_m = time.perf_counter()
    ms = run_microsim_crn(cal, n_patients=n_microsim, seed=20_261_228)
    microsim_ms = (time.perf_counter() - t_m) * 1_000.0

    t_voi = time.perf_counter()
    summaries = [(d, STRATEGY_NAMES[d], float(costs[:, d].mean()), float(qalys[:, d].mean())) for d in range(4)]
    _ = compute_frontier(summaries)
    ceac, evpi = compute_ceac_ceaf_and_evpi(costs, qalys, STRATEGY_NAMES, BENCH_WTPS)
    ceac_evpi_ms = (time.perf_counter() - t_voi) * 1_000.0

    evpi_vals = [pt["evpi"] for pt in evpi["points"]]
    t_ep = time.perf_counter()
    ep = compute_evppi_poly(costs, qalys, theta, gd.PARAM_NAMES, BENCH_WTPS, evpi_vals, [0, 1], degree=3)
    evppi_poly_ms = (time.perf_counter() - t_ep) * 1_000.0

    t_eg = time.perf_counter()
    eg = compute_evppi_gam(
        costs, qalys, theta, gd.PARAM_NAMES, BENCH_WTPS, evpi_vals, [0, 1], n_knots=10, penalty=1.0, auto_gcv=True, include_interactions=False
    )
    evppi_gam_ms = (time.perf_counter() - t_eg) * 1_000.0

    total_ms = (time.perf_counter() - t_total) * 1_000.0
    w100 = 10
    return {
        "total_ms": total_ms,
        "cohort_ms": cohort_ms,
        "psa_ms": psa_ms,
        "microsim_ms": microsim_ms,
        "ceac_evpi_ms": ceac_evpi_ms,
        "evppi_poly_ms": evppi_poly_ms,
        "evppi_gam_ms": evppi_gam_ms,
        "optimal_strategy_100k": ceac["points"][w100]["optimal_strategy"],
        "ceaf_100k": ceac["points"][w100]["ceaf_prob"],
        "evpi_100k": evpi["points"][w100]["evpi"],
        "evppi_poly_100k": ep["points"][w100]["evppi"],
        "evppi_gam_100k": eg["points"][w100]["evppi"],
        "microsim_mean_cost_0": ms["mean_cost_0"],
        "microsim_mean_qaly_0": ms["mean_qaly_0"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python oracle & benchmark for markovcea-rs")
    parser.add_argument("--parity-input", type=Path, default=DEFAULT_PARITY)
    parser.add_argument("--scale-input", type=Path, default=DEFAULT_SCALE)
    parser.add_argument("--cal-json", type=Path, default=DEFAULT_CAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    parity = run_parity_suite(args.parity_input)
    scale = run_scale_suite(args.scale_input, runs=args.runs)

    e2e = None
    if not args.skip_e2e:
        # Match `markovcea bench --draws 100000 --microsim 50000 --runs 3` (1 cold + 3 warm runs)
        e2e_cal = CANONICAL_CAL
        e2e_cold = run_end_to_end_scale_once(e2e_cal)
        e2e_runs = [run_end_to_end_scale_once(e2e_cal) for _ in range(args.runs)]
        e2e_totals = [r["total_ms"] for r in e2e_runs]
        e2e = {
            "n_draws": 100_000,
            "n_microsim": 50_000,
            "warm_runs": args.runs,
            "cold_ms": e2e_cold["total_ms"],
            "runs_ms": e2e_totals,
            "median_ms": float(np.median(e2e_totals)),
            "min_ms": float(np.min(e2e_totals)),
            "max_ms": float(np.max(e2e_totals)),
            "stage_medians_ms": {
                "cohort": float(np.median([r["cohort_ms"] for r in e2e_runs])),
                "psa": float(np.median([r["psa_ms"] for r in e2e_runs])),
                "microsim": float(np.median([r["microsim_ms"] for r in e2e_runs])),
                "ceac_evpi": float(np.median([r["ceac_evpi_ms"] for r in e2e_runs])),
                "evppi_poly": float(np.median([r["evppi_poly_ms"] for r in e2e_runs])),
                "evppi_gam": float(np.median([r["evppi_gam_ms"] for r in e2e_runs])),
            },
            "key_estimates": {
                "optimal_strategy_100k": e2e_runs[-1]["optimal_strategy_100k"],
                "ceaf_100k": e2e_runs[-1]["ceaf_100k"],
                "evpi_100k": e2e_runs[-1]["evpi_100k"],
                "evppi_poly_100k": e2e_runs[-1]["evppi_poly_100k"],
                "evppi_gam_100k": e2e_runs[-1]["evppi_gam_100k"],
                "microsim_mean_cost_0": e2e_runs[-1]["microsim_mean_cost_0"],
                "microsim_mean_qaly_0": e2e_runs[-1]["microsim_mean_qaly_0"],
            },
        }

    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": sys.modules["scipy"].__version__,
        "pandas_version": pd.__version__,
        "peak_rss_mb": peak_rss_mb(),
        "scale_ms_median": float(scale["median_ms"]),
        "parity": parity,
        "scale": scale,
        "scale_end_to_end": e2e,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "parity_ms": round(parity["elapsed_ms"], 2),
                "scale_median_ms": round(scale["median_ms"], 2),
                "scale_e2e_median_ms": round(e2e["median_ms"], 2) if e2e else None,
                "peak_rss_mb": round(payload["peak_rss_mb"], 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
