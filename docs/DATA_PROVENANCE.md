# Data Provenance: `markovcea-rs`

## Real Public Empirical Inputs (`$REAL_DATA_DIR`)

`benchmarks/generate_data.py` reads three real public federal health datasets from `$REAL_DATA_DIR` to extract empirical mortality and healthcare-cost calibration moments for the 5-state, 4-strategy, 40-cycle chronic/oncology Markov model.

| File in `$REAL_DATA_DIR` | Agency / Program | Period | Total Rows | Valid Rows Used | Columns Used | Extracted Empirical Moment(s) |
|---|---|---|---:|---:|---|---|
| `cdc_usaleep_real.csv` | CDC NCHS U.S. Small-area Life Expectancy Estimates Project (USALEEP) | 2010-2015 | 20,000 | 20,000 | `le_birth_yr`, `se_le_birth_yr` | Mean `e0` = `78.775585` yr (tract SD = `3.969596` yr, mean SE = `1.924959` yr); calibrated Gompertz-Makeham `beta = 5.151301821243958e-05` (`alpha = 0.0005`, `gamma = 0.085`, `max_age = 120`) |
| `cms_medicaid_sdud_real.csv` | CMS Medicaid State Drug Utilization Data (SDUD) | 2026 Q1-Q2 | 20,000 | 8,189 | `prescriptions`, `total_amount_reimbursed` | Mean per-Rx reimbursement = `$258.21` (SD = `$1,827.65`); annualized SoC baseline `12 * mean_rx` = `$3,098.55`; tier costs: Mono `$6,042.18` (1.95x), Targeted `$10,535.09` (3.40x), Combo `$17,351.91` (5.60x); drug cost CV clamped to `0.35` (raw `7.08` reflects heterogeneous Medicaid drug classes) |
| `cms_hrrp_real.csv` | CMS Medicare Post-Acute Care / Skilled Nursing Facility (SNF) Provider Summary | FY 2024 | 13,837 | 13,837 | `tot_epsd_stay_cnt`, `tot_alowd_amt` | Mean allowed amount per episode stay = `$18,043.09`; acute-event toll = `$18,043.09`; progressed annual cost `1.15 * mean_stay` = `$20,749.55` |

### Source Integrity Note

`cms_drug_spend_real.csv` (15,000 rows in `$REAL_DATA_DIR`) contains CMS Provider of Services hospital facility snapshots (`prvdr_num`, `fac_name`, `bed_cnt`, `ownership_group`), not Medicare Part D drug spend. Accordingly, `benchmarks/generate_data.py` uses `cms_medicaid_sdud_real.csv` (real CMS drug reimbursement per prescription), `cms_hrrp_real.csv` (real CMS SNF post-acute episode allowed costs), and `cdc_usaleep_real.csv` (real CDC NCHS tract-level life expectancy), matching the empirical column schema consumed by `crates/markovcea-cli`.

## Generated Benchmark & Parity Datasets (`benchmarks/data/`, gitignored)

All generated datasets use fixed deterministic seed `42` and are written at full IEEE-754 precision (`%.17g`):

- `benchmarks/data/parity.csv`: 5,000 matched PSA draws (4 strategies, 10 correlated parameters, ~1.76 MB; gitignored via `benchmarks/data/*.csv`).
- `benchmarks/data/scale.csv`: 100,000 matched PSA draws (4 strategies, 10 correlated parameters, ~35.29 MB; gitignored via `benchmarks/data/*.csv`).
- `benchmarks/data/calibration.json`: exact empirical moments and row counts extracted from `$REAL_DATA_DIR`.

## End-to-End Microsimulation / PSA Timing Baseline

For apples-to-apples speed comparison of the full end-to-end simulation pipeline (`cohort + 100,000 correlated PSA + 50,000 CRN microsimulation + 21-WTP CEAC/CEAF/EVPI/EVPPI`), both `markovcea bench --draws 100000 --microsim 50000` and `benchmarks/bench_python.py` use the canonical defaults built into `crates/markovcea-cli` (`e0 = 78.7` yr, SoC `$4,200`, Mono `$8,800`, Targeted `$15,600`, Combo `$26,500`, CV `0.16`, acute toll `$16,500`, progressed annual `$19,200`).
