#!/usr/bin/env python3
"""Deterministic dataset generator for markovcea-rs Stage 4 benchmarks and parity.

Reads real public CMS & CDC datasets from $REAL_DATA_DIR (with fallback error if absent):
  - cdc_usaleep_real.csv        (CDC NCHS USALEEP 2010-2015 census-tract life expectancy)
  - cms_medicaid_sdud_real.csv  (CMS Medicaid SDUD 2026 Q1-Q2 drug utilization & spend)
  - cms_hrrp_real.csv           (CMS Medicare Post-Acute Care / SNF FY 2024 episode costs)

Generates two matched-draw PSA CSV datasets (seed = 42) into benchmarks/data/:
  - parity.csv  (N =   5,000 draws, 4 strategies, 10 parameters, full f64 precision)
  - scale.csv   (N = 100,000 draws, 4 strategies, 10 parameters, full f64 precision)

Also writes benchmarks/data/calibration.json recording the exact empirical calibration
moments extracted from $REAL_DATA_DIR so bench_python.py and compare_parity.py can run
exact real-data-parameterized end-to-end benchmarks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

SEED = 42
N_SCALE = 100_000
N_PARITY = 5_000

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"

STRATEGY_COUNT = 4
STATE_COUNT = 5
N_CYCLES = 40
CYCLE_LENGTH = 1.0
START_AGE = 62.0
DISC_COST = 0.03
DISC_QALY = 0.03
GM_ALPHA = 0.0005
GM_GAMMA = 0.085
GM_MAX_AGE = 120.0

PARAM_NAMES = [
    "hr_targeted",
    "hr_combo",
    "cost_targeted",
    "cost_combo",
    "cost_acute_toll",
    "u_stable",
    "u_progressed",
    "dir_prog_share",
    "dir_acute_share",
    "dir_rem_share",
]


def load_real_calibration(real_data_dir: Path) -> dict[str, float | int | str]:
    """Extract empirical calibration moments matching markovcea-cli's schema rules."""
    usaleep_path = real_data_dir / "cdc_usaleep_real.csv"
    sdud_path = real_data_dir / "cms_medicaid_sdud_real.csv"
    hrrp_path = real_data_dir / "cms_hrrp_real.csv"

    for p in (usaleep_path, sdud_path, hrrp_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required real dataset missing: {p}")

    # 1. CDC NCHS USALEEP census-tract life expectancy at birth (e0)
    usaleep = pd.read_csv(usaleep_path, usecols=["le_birth_yr", "se_le_birth_yr", "usaleep_period"])
    le_vals = pd.to_numeric(usaleep["le_birth_yr"], errors="coerce")
    le_valid = le_vals[np.isfinite(le_vals) & (le_vals >= 40.0) & (le_vals <= 105.0)]
    se_vals = pd.to_numeric(usaleep["se_le_birth_yr"], errors="coerce")
    se_valid = se_vals[np.isfinite(se_vals) & (se_vals >= 0.01) & (se_vals <= 20.0)]
    e0_mean = float(le_valid.mean())
    e0_sd = float(le_valid.std(ddof=1))
    e0_se_mean = float(np.clip(se_valid.mean(), 0.25, 6.0))

    # 2. CMS Medicaid SDUD per-prescription reimbursement -> annualized chronic drug cost
    sdud = pd.read_csv(
        sdud_path,
        usecols=["prescriptions", "total_amount_reimbursed", "record_year", "quarter"],
    )
    rx = pd.to_numeric(sdud["prescriptions"], errors="coerce")
    amt = pd.to_numeric(sdud["total_amount_reimbursed"], errors="coerce")
    mask_sdud = np.isfinite(rx) & np.isfinite(amt) & (rx > 0.0) & (amt > 0.0)
    per_rx = amt[mask_sdud] / rx[mask_sdud]
    per_rx = per_rx[(per_rx > 1.0) & (per_rx < 250_000.0)]
    mean_rx = float(per_rx.mean())
    sd_rx = float(per_rx.std(ddof=1))
    annual_soc = float(np.clip(12.0 * mean_rx, 1_500.0, 60_000.0))
    drug_cost_cv = float(np.clip(sd_rx / mean_rx, 0.08, 0.35))

    # 3. CMS Medicare SNF post-acute episode allowed amount -> acute toll & progressed cost
    hrrp = pd.read_csv(
        hrrp_path,
        usecols=["tot_epsd_stay_cnt", "tot_alowd_amt", "data_year", "srvc_ctgry"],
    )
    stays = pd.to_numeric(hrrp["tot_epsd_stay_cnt"], errors="coerce")
    alowd = pd.to_numeric(hrrp["tot_alowd_amt"], errors="coerce")
    mask_hrrp = np.isfinite(stays) & np.isfinite(alowd) & (stays > 0.0) & (alowd > 0.0)
    per_stay = alowd[mask_hrrp] / stays[mask_hrrp]
    per_stay = per_stay[(per_stay > 100.0) & (per_stay < 500_000.0)]
    mean_stay = float(per_stay.mean())
    acute_toll = float(np.clip(mean_stay, 4_000.0, 80_000.0))
    progressed_annual = float(np.clip(1.15 * mean_stay, 6_000.0, 120_000.0))

    return {
        "source_kind": "cdc_usaleep+cms_medicaid_sdud+cms_hrrp",
        "usaleep_rows_total": len(usaleep),
        "usaleep_rows_valid": len(le_valid),
        "sdud_rows_total": len(sdud),
        "sdud_rows_valid": len(per_rx),
        "hrrp_rows_total": len(hrrp),
        "hrrp_rows_valid": len(per_stay),
        "life_expectancy_e0": e0_mean,
        "life_expectancy_sd_tracts": e0_sd,
        "life_expectancy_se": e0_se_mean,
        "sdud_mean_per_rx": mean_rx,
        "sdud_sd_per_rx": sd_rx,
        "annual_drug_cost_soc": annual_soc,
        "annual_drug_cost_mono": annual_soc * 1.95,
        "annual_drug_cost_targeted": annual_soc * 3.40,
        "annual_drug_cost_combo": annual_soc * 5.60,
        "drug_cost_cv": drug_cost_cv,
        "hrrp_mean_per_stay": mean_stay,
        "acute_toll_cost": acute_toll,
        "progressed_annual_cost": progressed_annual,
    }


def calibrate_gompertz_beta(target_e0: float, alpha: float = GM_ALPHA, gamma: float = GM_GAMMA, max_age: float = GM_MAX_AGE) -> float:
    """Solve for Gompertz scale beta > 0 matching target life expectancy at birth e0."""

    def e0_residual(log_beta: float) -> float:
        beta = np.exp(log_beta)

        def surv(x: float) -> float:
            gx = gamma * x
            if gx > 700.0:
                return 0.0
            ch = alpha * x + (beta / gamma) * np.expm1(gx)
            return 0.0 if ch > 745.0 else float(np.exp(-ch))

        val, _ = integrate.quad(surv, 0.0, max_age, epsabs=1e-13, epsrel=1e-13, limit=200)
        return val - target_e0

    log_beta0 = float(np.clip(np.log(gamma * np.exp(-gamma * target_e0)), -40.0, 10.0))
    lo, hi = log_beta0, log_beta0
    while e0_residual(lo) <= 0.0:
        lo -= 2.0
    while e0_residual(hi) >= 0.0:
        hi += 2.0
    return float(np.exp(optimize.brentq(e0_residual, lo, hi, xtol=1e-13, rtol=1e-13)))


def _lognorm_ppf_mean_se(u: np.ndarray, mean: float, se: float) -> np.ndarray:
    s2 = np.log1p((se / mean) ** 2)
    sigma = np.sqrt(s2)
    mu = np.log(mean) - 0.5 * s2
    return stats.lognorm.ppf(u, s=sigma, scale=np.exp(mu))


def _gamma_ppf_mean_se(u: np.ndarray, mean: float, se: float) -> np.ndarray:
    var = se * se
    shape = (mean * mean) / var
    scale = var / mean
    return stats.gamma.ppf(u, a=shape, scale=scale)


def _beta_ppf_mean_se(u: np.ndarray, mean: float, se: float) -> np.ndarray:
    var = se * se
    nu = mean * (1.0 - mean) / var - 1.0
    alpha = mean * nu
    beta = (1.0 - mean) * nu
    return stats.beta.ppf(u, a=alpha, b=beta)


def draw_correlated_parameters(n_draws: int, cal: dict[str, float | int | str], seed: int) -> np.ndarray:
    """Generate (n_draws, 10) Gaussian-copula correlated PSA draws matching model priors."""
    rng = np.random.default_rng(seed)
    corr_s = np.eye(10, dtype=np.float64)
    corr_s[0, 1] = corr_s[1, 0] = 0.65
    corr_s[2, 3] = corr_s[3, 2] = 0.55
    corr_s[5, 6] = corr_s[6, 5] = 0.50

    corr_g = np.eye(10, dtype=np.float64)
    off = ~np.eye(10, dtype=bool)
    corr_g[off] = 2.0 * np.sin((np.pi / 6.0) * corr_s[off])

    chol = np.linalg.cholesky(corr_g)
    z = rng.standard_normal((n_draws, 10))
    u = np.clip(stats.norm.cdf(z @ chol.T), 1e-15, 1.0 - 1e-15)

    cv = float(cal["drug_cost_cv"])
    c_targ_mean = float(cal["annual_drug_cost_targeted"])
    c_combo_mean = float(cal["annual_drug_cost_combo"])
    c_acute_mean = float(cal["acute_toll_cost"])

    theta = np.empty((n_draws, 10), dtype=np.float64)
    theta[:, 0] = _lognorm_ppf_mean_se(u[:, 0], 0.72, 0.075)
    theta[:, 1] = _lognorm_ppf_mean_se(u[:, 1], 0.58, 0.070)
    theta[:, 2] = _gamma_ppf_mean_se(u[:, 2], c_targ_mean, c_targ_mean * cv)
    theta[:, 3] = _gamma_ppf_mean_se(u[:, 3], c_combo_mean, c_combo_mean * cv)
    theta[:, 4] = _gamma_ppf_mean_se(u[:, 4], c_acute_mean, c_acute_mean * 0.18)
    theta[:, 5] = _beta_ppf_mean_se(u[:, 5], 0.80, 0.035)
    theta[:, 6] = _beta_ppf_mean_se(u[:, 6], 0.58, 0.045)

    # 3-component Dirichlet simplex (65, 20, 25) via unit-scale Gamma inverse CDFs
    g0 = stats.gamma.ppf(u[:, 7], a=65.0, scale=1.0)
    g1 = stats.gamma.ppf(u[:, 8], a=20.0, scale=1.0)
    g2 = stats.gamma.ppf(u[:, 9], a=25.0, scale=1.0)
    g_sum = g0 + g1 + g2
    theta[:, 7] = g0 / g_sum
    theta[:, 8] = g1 / g_sum
    theta[:, 9] = g2 / g_sum
    return theta


def _competing_risk_probs_batch(hazards: np.ndarray, dt: float) -> np.ndarray:
    """Exact single-jump competing-risk transition probabilities for batch shape (B, S, S)."""
    h_tot = hazards.sum(axis=-1)  # (B, S)
    x = h_tot * dt
    scale = np.where(x > 1e-8, -np.expm1(-x) / np.where(x > 1e-8, x, 1.0), 1.0 - 0.5 * x + x * x / 6.0 - x**3 / 24.0 + x**4 / 120.0)
    probs = hazards * (dt * scale[..., None])
    idx = np.arange(STATE_COUNT)
    probs[:, idx, idx] = np.exp(-x)
    return probs


def simulate_markov_psa_batch(theta: np.ndarray, cal: dict[str, float | int | str], beta: float, batch_size: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 5-state, 4-strategy, 40-cycle Markov cohort evaluation over PSA draws."""
    n = theta.shape[0]
    costs = np.empty((n, STRATEGY_COUNT), dtype=np.float64)
    qalys = np.empty((n, STRATEGY_COUNT), dtype=np.float64)

    t_idx = np.arange(N_CYCLES, dtype=np.float64)
    ages = START_AGE + t_idx * CYCLE_LENGTH
    mu_bg = GM_ALPHA + (beta / GM_GAMMA) * np.exp(GM_GAMMA * ages) * np.expm1(GM_GAMMA * CYCLE_LENGTH) / CYCLE_LENGTH

    # Half-cycle correction weights with discrete start-of-cycle discounting
    k_nodes = np.arange(N_CYCLES + 1, dtype=np.float64)
    quad_w = np.full(N_CYCLES + 1, CYCLE_LENGTH, dtype=np.float64)
    quad_w[0] = 0.5 * CYCLE_LENGTH
    quad_w[N_CYCLES] = 0.5 * CYCLE_LENGTH
    w_cost = quad_w * (1.0 + DISC_COST) ** (-k_nodes * CYCLE_LENGTH)
    w_qaly = quad_w * (1.0 + DISC_QALY) ** (-k_nodes * CYCLE_LENGTH)
    toll_disc_c = (1.0 + DISC_COST) ** (-t_idx * CYCLE_LENGTH)

    soc_c = float(cal["annual_drug_cost_soc"])
    mono_c = float(cal["annual_drug_cost_mono"])
    prog_c = float(cal["progressed_annual_cost"])
    rem_c = soc_c * 0.45
    init_costs = np.array([800.0, 1_100.0, 1_600.0, 2_400.0], dtype=np.float64)
    u_boost = np.array([0.0, 0.01, 0.03, 0.05], dtype=np.float64)
    u_acute = np.array([0.44, 0.44, 0.45, 0.45], dtype=np.float64)
    u_rem = np.array([0.90, 0.90, 0.92, 0.93], dtype=np.float64)
    rem_costs = np.array([rem_c, rem_c, rem_c * 1.15, rem_c * 1.30], dtype=np.float64)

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

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        th = theta[start:end]
        hr_targ = th[:, 0]
        hr_combo = th[:, 1]
        c_targ = th[:, 2]
        c_combo = th[:, 3]
        c_acute = th[:, 4]
        u_stab = th[:, 5]
        u_prog = th[:, 6]
        h_prog_b = 0.22 * th[:, 7]
        h_acute_b = 0.22 * th[:, 8]
        h_rem_b = 0.22 * th[:, 9]

        for d in range(STRATEGY_COUNT):
            haz = np.broadcast_to(base_h, (b, STATE_COUNT, STATE_COUNT)).copy()
            if d == 0:
                haz[:, 0, 1] = h_prog_b
                haz[:, 0, 2] = h_acute_b
                haz[:, 0, 3] = h_rem_b
            elif d == 1:
                haz[:, 0, 1] = h_prog_b * 0.86
                haz[:, 0, 2] = h_acute_b
                haz[:, 0, 3] = h_rem_b
                haz[:, 1, 4] = 0.15 * 0.90
            elif d == 2:
                haz[:, 0, 1] = h_prog_b * hr_targ
                haz[:, 0, 2] = h_acute_b
                haz[:, 0, 3] = h_rem_b * 1.25
                haz[:, 1, 4] = 0.15 * (0.5 + 0.4 * hr_targ)
            else:
                haz[:, 0, 1] = h_prog_b * hr_combo
                haz[:, 0, 2] = h_acute_b
                haz[:, 0, 3] = h_rem_b * 1.50
                haz[:, 1, 4] = 0.15 * (0.4 + 0.45 * hr_combo)

            sc = np.zeros((b, STATE_COUNT), dtype=np.float64)
            if d == 0:
                sc[:, 0] = soc_c
                sc[:, 1] = prog_c
            elif d == 1:
                sc[:, 0] = mono_c
                sc[:, 1] = prog_c + 0.35 * (mono_c - soc_c)
            elif d == 2:
                sc[:, 0] = c_targ
                sc[:, 1] = prog_c + 0.45 * np.maximum(c_targ - soc_c, 0.0)
            else:
                sc[:, 0] = c_combo
                sc[:, 1] = prog_c + 0.55 * np.maximum(c_combo - soc_c, 0.0)
            sc[:, 2] = c_acute * 1.90
            sc[:, 3] = rem_costs[d]

            su = np.zeros((b, STATE_COUNT), dtype=np.float64)
            su[:, 0] = np.clip(u_stab + u_boost[d], 0.05, 0.99)
            su[:, 1] = np.clip(u_prog + u_boost[d], 0.05, 0.98)
            su[:, 2] = u_acute[d]
            su[:, 3] = u_rem[d]

            occ = np.zeros((b, STATE_COUNT), dtype=np.float64)
            occ[:, 0] = 1.0
            tot_c = np.full(b, init_costs[d], dtype=np.float64)
            tot_e = np.zeros(b, dtype=np.float64)

            for t in range(N_CYCLES):
                haz_t = haz.copy()
                haz_t[:, :4, 4] += mu_bg[t]
                p_t = _competing_risk_probs_batch(haz_t, CYCLE_LENGTH)

                tot_c += w_cost[t] * np.sum(occ * sc, axis=1)
                tot_e += w_qaly[t] * np.sum(occ * su, axis=1)

                toll_t = c_acute * (
                    occ[:, 0] * p_t[:, 0, 2]
                    + 1.15 * occ[:, 1] * p_t[:, 1, 2]
                    + 0.55 * occ[:, 1] * p_t[:, 1, 4]
                )
                tot_c += toll_disc_c[t] * toll_t

                occ = np.einsum("bi,bij->bj", occ, p_t)

            tot_c += w_cost[N_CYCLES] * np.sum(occ * sc, axis=1)
            tot_e += w_qaly[N_CYCLES] * np.sum(occ * su, axis=1)
            costs[start:end, d] = tot_c
            qalys[start:end, d] = tot_e

    return costs, qalys


def write_matched_csv(path: Path, costs: np.ndarray, qalys: np.ndarray, theta: np.ndarray) -> None:
    """Write matched-draw PSA matrix in exact markovcea-cli CSV format."""
    n = costs.shape[0]
    cols: dict[str, np.ndarray] = {"draw": np.arange(n, dtype=np.int64)}
    for d in range(costs.shape[1]):
        cols[f"cost_{d}"] = costs[:, d]
    for d in range(qalys.shape[1]):
        cols[f"qaly_{d}"] = qalys[:, d]
    for p_idx, name in enumerate(PARAM_NAMES):
        cols[name] = theta[:, p_idx]

    df = pd.DataFrame(cols)
    df.to_csv(path, index=False, float_format="%.17g")


def main() -> None:
    real_data_dir_str = os.environ.get("REAL_DATA_DIR")
    if not real_data_dir_str:
        raise OSError("REAL_DATA_DIR environment variable is not set")
    real_data_dir = Path(real_data_dir_str)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cal = load_real_calibration(real_data_dir)
    beta = calibrate_gompertz_beta(float(cal["life_expectancy_e0"]))
    cal["gompertz_beta"] = beta

    theta = draw_correlated_parameters(N_SCALE, cal, seed=SEED)
    costs, qalys = simulate_markov_psa_batch(theta, cal, beta=beta, batch_size=10_000)

    parity_path = DATA_DIR / "parity.csv"
    scale_path = DATA_DIR / "scale.csv"
    cal_path = DATA_DIR / "calibration.json"

    write_matched_csv(parity_path, costs[:N_PARITY], qalys[:N_PARITY], theta[:N_PARITY])
    write_matched_csv(scale_path, costs, qalys, theta)
    cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")

    summary = {
        "seed": SEED,
        "source_kind": cal["source_kind"],
        "life_expectancy_e0": round(float(cal["life_expectancy_e0"]), 6),
        "annual_drug_cost_soc": round(float(cal["annual_drug_cost_soc"]), 2),
        "acute_toll_cost": round(float(cal["acute_toll_cost"]), 2),
        "drug_cost_cv": round(float(cal["drug_cost_cv"]), 6),
        "gompertz_beta": beta,
        "parity_csv": str(parity_path),
        "parity_rows": N_PARITY,
        "parity_bytes": parity_path.stat().st_size,
        "scale_csv": str(scale_path),
        "scale_rows": N_SCALE,
        "scale_bytes": scale_path.stat().st_size,
        "expected_cost_scale": [round(float(x), 4) for x in costs.mean(axis=0)],
        "expected_qaly_scale": [round(float(x), 6) for x in qalys.mean(axis=0)],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
