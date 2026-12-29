# Empirical Results: Real Public-Data Health-Economic Evaluation (`markovcea-rs`)

*Generated automatically by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) executing the compiled pure-Rust binary `markovcea` (v0.1.0, `0` external crate dependencies) on real U.S. federal datasets in `$REAL_DATA_DIR`. Captured on `2026-12-29 17:23:26 UTC` (`arm64` / `Darwin`, `18` worker threads, deterministic seed `20261228`).*

---

## 1. Real Federal Dataset Provenance & Source Audit

All mortality, pharmacotherapy, and acute/post-acute episode cost moments in this replication are extracted directly from unmodified public U.S. federal agency datasets in `$REAL_DATA_DIR`. No synthetic, mocked, or hand-typed estimates are used.

| Dataset File (`$REAL_DATA_DIR`) | Federal Agency & Program | Vintage / Period | Total Rows | Valid Rows Used | Key Columns | Observed Real Empirical Moments |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `cdc_usaleep_real.csv` | **CDC / NCHS** — U.S. Small-area Life Expectancy Estimates Project (USALEEP) | 2010–2015 (2010 Census Tracts) | 20,000 | 20,000 | `le_birth_yr`, `se_le_birth_yr`, `state_fips` | Mean $e_0 = 78.7756$ yr (SD `3.9696`, median `79.0`, IQR `76.2`–`81.5`, P5–P95 `72.0`–`85.0`); mean tract SE `1.9250` yr across 14 states/DC |
| `cms_medicaid_sdud_real.csv` | **CMS** — Medicaid State Drug Utilization Data (SDUD, FFSU) | 2026 Q1–Q2 (Alaska) | 20,000 | 8,189 | `prescriptions`, `total_amount_reimbursed`, `product_name` | Unweighted mean `$258.21`/Rx (SD `$1,827.65`, median `$21.99`, P75 `$36.16`, P90 `$143.13`, P99 `$6,149.58`); volume-weighted mean `$173.95`/Rx; `11,794` CMS privacy-suppressed rows excluded |
| `cms_hrrp_real.csv` | **CMS** — Medicare Post-Acute Care & Hospice Utilization and Payment (SNF Summary) | FY 2024 | 13,837 | 13,784 (`PROVIDER`) / 13,837 (all) | `tot_epsd_stay_cnt`, `tot_alowd_amt`, `smry_ctgry`, `state` | Deduplicated provider mean `$18,046.24`/stay (SD `$6,651.22`, median `$16,690.22`, IQR `$13,710.42`–`$20,624.64`); raw file mean `$18,043.09`/stay; national aggregate (`NATION` row): `1,171,990` beneficiaries, `1,586,658` stays, `$30,713,408,719.00` allowed (`$19,357.30`/stay), avg age `80.0`, avg HCC risk `2.72` |

### Source Integrity Verification Note (`cms_drug_spend_real.csv`)

Direct inspection of `$REAL_DATA_DIR/cms_drug_spend_real.csv` (`15,000` rows) confirms that it contains **CMS Provider of Services (POS) hospital facility snapshots** (headers include `snapshot_year, snapshot_date, prvdr_num, fac_name, city_name, state_cd`, `bed_cnt`, `ownership_group`), not Medicare Part D drug spending. Consistent with [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md), all empirical pharmacotherapy reimbursement moments are sourced strictly from **CMS Medicaid SDUD (`cms_medicaid_sdud_real.csv`, 2026 Q1–Q2)**.

### Top 10 Real Drugs by Total Reimbursement in `cms_medicaid_sdud_real.csv` (2026 Q1–Q2, Alaska FFSU)

| Rank | Product Name | Prescriptions | Total Amount Reimbursed ($) | Implied Cost per Rx ($) |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `OZEMPIC` | 7,351 | $7,104,808.18 | $966.51 |
| 2 | `HUMIRA(CF)` | 710 | $5,402,095.51 | $7,608.59 |
| 3 | `SUBLOCADE` | 1,745 | $3,756,969.83 | $2,152.99 |
| 4 | `MAVYRET` | 300 | $3,651,241.29 | $12,170.80 |
| 5 | `VRAYLAR` | 1,696 | $2,334,411.58 | $1,376.42 |
| 6 | `KEYTRUDA` | 178 | $2,312,313.67 | $12,990.53 |
| 7 | `ZEPBOUND` | 2,146 | $2,286,479.16 | $1,065.46 |
| 8 | `BIKTARVY` | 539 | $2,050,138.54 | $3,803.60 |
| 9 | `CRENESSITY` | 51 | $2,033,769.33 | $39,877.83 |
| 10 | `DUPIXENT P` | 500 | $1,967,505.48 | $3,935.01 |

---

## 2. Combined 3-Agency National Empirical Baseline (`markovcea estimate`)

We pass a combined 3-agency real empirical slice (`20,000` CDC USALEEP census tracts + `8,189` valid CMS Medicaid SDUD drug records + `13,784` deduplicated FY 2024 CMS Medicare SNF providers) directly to the compiled Rust CLI:

```text
markovcea estimate --input <3-agency-real-slice.csv> --draws 25000 --microsim 25000 --seed 20261228 --wtp 0,50000,75000,100000,150000,200000
```

- **CLI Input Mode Detected:** `cdc_usaleep+cms_drug_spend+cms_hrrp` (`20,000` rows)
- **Calibrated Moments Emitted by Rust CLI:** $e_0 = 78.775585$ yr (rel err vs Python `1.80e-16`), annualized Standard-of-Care drug cost `$3,098.55` (rel err `0.00e+00`), acute-event SNF episode toll `$18,046.24` (rel err `0.00e+00`)
- **End-to-End Rust Wall-Clock Runtime** (40-cycle Markov cohort + `25,000` Cholesky-correlated 10-parameter PSA draws + `25,000` CRN patient microsimulations + 6-WTP CEAC/CEAF, EVPI, GAM auto-GCV EVPPI, and Degree-3 Polynomial EVPPI): **`51.07 ms`**

### Table 2A — Deterministic Markov Cohort & Efficiency Frontier (Half-Cycle Correction, 3% Annual Discounting)

| Strategy | Discounted Cost ($) | Discounted QALYs | Life Years (Undisc.) | Frontier Status | Incremental Cost ($) | Incremental QALYs | ICER ($/QALY) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Standard of Care | $104,306.28 | 6.5121 | 11.3239 | `undominated` | -- | -- | -- |
| Monotherapy (Gen-1) | $121,247.50 | 6.8878 | 11.9015 | `extendedly_dominated` | -- | -- | -- |
| Targeted Therapy | $148,567.02 | 7.5580 | 12.7478 | `undominated` | $44,260.74 | 1.0460 | $42,316.27 |
| Combination Regimen | $193,214.46 | 8.2296 | 13.6109 | `undominated` | $44,647.44 | 0.6716 | $66,479.68 |

### Table 2B — Correlated PSA Frontier & Net Monetary Benefit at WTP = $100,000/QALY ($N = 25,000$ Draws)

| Strategy | E[Cost] ($) | E[QALYs] | Frontier Status | Inc. Cost ($) | Inc. QALYs | ICER ($/QALY) | Mean NMB @ $100k ($) | Mean INMB vs SoC ($) | P(INMB > 0) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard of Care | $104,283.75 | 6.5102 | `undominated` | -- | -- | -- | $546,740.51 | $0.00 | 0.00% |
| Monotherapy (Gen-1) | $121,231.43 | 6.8855 | `extendedly_dominated` | -- | -- | -- | $567,314.84 | $20,574.33 | 100.00% |
| Targeted Therapy | $148,010.76 | 7.5468 | `undominated` | $43,727.01 | 1.0365 | $42,185.95 | $606,666.52 | $59,926.01 | 98.19% |
| Combination Regimen | $193,055.47 | 8.2238 | `undominated` | $45,044.71 | 0.6771 | $66,530.75 | $629,326.91 | $82,586.40 | 96.55% |

### Table 2C — First-Order CRN Patient Microsimulation Validation ($M = 25,000$ Patients)

First-order patient-level microsimulation uses Common Random Numbers (CRN) across all four strategies and validates directly against the deterministic Markov cohort solution:

| Strategy | Cohort Cost ($) | Microsim Mean Cost ($) | Cost MCSE ($) | Cost $z$-Score | Cohort QALYs | Microsim Mean QALYs | QALY MCSE | QALY $z$-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard of Care | $104,306.28 | $105,111.32 | $548.95 | `+1.47` | 6.5121 | 6.5661 | 0.0268 | `+2.01` |
| Monotherapy (Gen-1) | $121,247.50 | $122,263.91 | $583.84 | `+1.74` | 6.8878 | 6.9367 | 0.0276 | `+1.77` |
| Targeted Therapy | $148,567.02 | $149,551.72 | $652.02 | `+1.51` | 7.5580 | 7.5887 | 0.0295 | `+1.04` |
| Combination Regimen | $193,214.46 | $194,623.40 | $795.88 | `+1.77` | 8.2296 | 8.2862 | 0.0312 | `+1.82` |

*Diagnostic check:* Maximum $|z|$ across all 4 strategies is `1.77` for cost and `2.01` for QALYs (well within expected first-order Monte Carlo sampling bounds).

### Table 2D — CEAC / CEAF, Exact EVPI & Strong–Oakley–Brennan (2014) Joint Hazard-Ratio EVPPI

EVPPI evaluates the joint value of resolving uncertainty in the two comparative-efficacy hazard ratio parameters (`hr_targeted`, `hr_combo`) via penalized natural cubic spline GAM with automatic GCV (`include_interactions = true`) and degree-3 multivariate polynomial QR:

| WTP ($/QALY) | Optimal Strategy | CEAF (%) | P(SoC) | P(Mono) | P(Targeted) | P(Combo) | Exact EVPI ($) | EVPI MCSE ($) | GAM EVPPI ($) | Poly EVPPI ($) | GAM EVPPI / EVPI | GAM Mean $R^2$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $0.00 | Standard of Care | 99.81% | 99.81% | 0.00% | 0.18% | 0.01% | $4.13 | $0.75 | $0.00 | $0.00 | 0.00% | 0.0002 |
| $50,000.00 | Targeted Therapy | 40.21% | 1.06% | 26.28% | 40.21% | 32.46% | $11,648.43 | $94.65 | $998.71 | $1,000.79 | 8.57% | 0.0532 |
| $75,000.00 | Combination Regimen | 57.79% | 0.00% | 8.64% | 33.57% | 57.79% | $11,471.30 | $128.13 | $1,681.82 | $1,672.27 | 14.66% | 0.1076 |
| $100,000.00 | Combination Regimen | 76.00% | 0.00% | 2.31% | 21.69% | 76.00% | $5,681.23 | $91.46 | $233.52 | $206.64 | 4.11% | 0.1663 |
| $150,000.00 | Combination Regimen | 93.21% | 0.00% | 0.15% | 6.64% | 93.21% | $1,389.50 | $44.53 | $17.22 | $12.59 | 1.24% | 0.2725 |
| $200,000.00 | Combination Regimen | 98.12% | 0.00% | 0.02% | 1.87% | 98.12% | $336.60 | $20.98 | $5.43 | $4.69 | 1.61% | 0.3535 |

*At the canonical U.S. threshold of $100,000/QALY:* **Combination Regimen** maximizes expected NMB with `CEAF = 76.00%`. Total per-patient decision uncertainty is **`EVPI = $5,681.23`** (`MCSE = $91.46`), of which comparative-efficacy hazard ratios (`hr_targeted`, `hr_combo`) account for **`$233.52`** (`4.11%` of EVPI via auto-GCV GAM; `$206.64` via degree-3 polynomial QR). The remaining EVPI is driven by the empirical Medicaid drug-cost dispersion (`CV = 0.35`) and post-acute episode cost uncertainty.

---

## 3. Direct Single-Agency Native CLI Runs (Unmodified Files in `$REAL_DATA_DIR`)

Each raw public federal CSV in `$REAL_DATA_DIR` is also ingested directly by `markovcea estimate --input <raw.csv>` without preprocessing, isolating each federal dataset's individual calibration impact relative to the CLI's canonical defaults ($e_0 = 78.7$ yr, SoC drug `$4,200`/yr, acute toll `$16,500`):

| Raw File (`$REAL_DATA_DIR`) | Detected `input_mode` | Rows Read | Calibrated $e_0$ (yr) | Calibrated SoC Drug ($/yr) | Calibrated Acute Toll ($) | Optimal Strategy @ $100k | CEAF @ $100k | EVPI @ $100k ($) | Runtime (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `cdc_usaleep_real.csv` | `cdc_usaleep` | 20,000 | 78.7756 | $4,200.00 | $16,500.00 | Targeted Therapy | 51.00% | $8,354.91 | 53.63 |
| `cms_medicaid_sdud_real.csv` | `cms_drug_spend` | 20,000 | 78.7000 | $3,098.55 | $16,500.00 | Combination Regimen | 75.85% | $5,721.87 | 53.06 |
| `cms_hrrp_real.csv` | `cms_hrrp` | 13,837 | 78.7000 | $4,200.00 | $18,043.09 | Targeted Therapy | 50.80% | $8,410.89 | 57.15 |

---

## 4. Real U.S. Geographic & Formulary-Tier Heterogeneity Analysis

Because U.S. baseline longevity (CDC USALEEP) and Medicare SNF post-acute episode costs (CMS FY 2024) vary substantially across states—and specialty biologics/oncology drugs cost orders of magnitude more than the all-formulary Medicaid mean—we execute the compiled `markovcea` binary across six real empirical sub-slices (`N = 25,000` PSA draws each):

| Empirical Slice | Real Source Sample Sizes | $e_0$ (yr) | Annual SoC Drug ($) | SNF Acute Toll ($) | Targeted ICER ($/QALY) | Combo ICER ($/QALY) | Optimal @ $100k | CEAF @ $100k | EVPI @ $100k ($) | GAM EVPPI @ $100k ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **Alabama (AL)** | 1,101 tracts; 225 SNFs; SDUD base | 74.81 | $3,098.55 | $12,639.99 | $44,868.45 | $71,305.08 | Combination Regimen | 72.03% | $6,461.15 | $301.60 |
| **Alaska (AK, 3-Agency)** | 148 tracts; 8,189 AK Rx; 11 SNFs | 78.92 | $3,098.55 | $20,083.53 | $41,916.42 | $66,055.77 | Combination Regimen | 76.32% | $5,618.67 | $233.90 |
| **California (CA)** | 7,516 tracts; 1,058 SNFs; SDUD base | 80.23 | $3,098.55 | $29,750.05 | $40,597.43 | $63,551.23 | Combination Regimen | 77.80% | $5,277.97 | $229.88 |
| **Hawaii (HI)** | 282 tracts; 32 SNFs; SDUD base | 81.31 | $3,098.55 | $21,881.53 | $40,969.58 | $64,152.66 | Combination Regimen | 77.89% | $5,288.48 | $204.22 |
| **Specialty Drug (>=P75)** | 20,000 tracts; 2,048 Rx >= $36.16; 13,784 SNFs | 78.78 | $11,709.53 | $18,046.24 | $162,646.74 | $257,285.82 | Standard of Care | 74.68% | $9,097.80 | $0.00 |
| **Biologics/Onc (>=P90)** | 20,000 tracts; 819 Rx >= $143.13; 13,784 SNFs | 78.78 | $28,122.22 | $18,046.24 | $392,247.36 | $620,868.73 | Standard of Care | 97.08% | $1,151.28 | $0.00 |

### Economic Findings from Real U.S. Heterogeneity

1. **Geographic post-acute cost offsets compress ICERs in high-cost states.** Moving from **Alabama** ($e_0 = 74.81$ yr, SNF `$12,639.99`/stay) to **California** ($e_0 = 80.23$ yr, SNF `$29,750.05`/stay) raises baseline longevity by `+5.42` years and raises post-acute episode costs by `2.35x`. Because more effective therapies delay progression and reduce acute SNF episodes, higher SNF costs generate larger downstream cost offsets—lowering both Targeted and Combination ICERs in California relative to Alabama.
2. **Alaska (`AK`) provides an exact single-state 3-agency empirical overlap.** Combining Alaska's 148 USALEEP tracts ($e_0 = 78.92$ yr), 8,189 valid 2026 Q1–Q2 Alaska Medicaid SDUD records (`$258.21`/Rx), and 11 FY 2024 Alaska Medicare SNF providers (`$20,083.53`/stay) closely tracks the national baseline while illustrating slightly lower ICERs due to Alaska's above-average post-acute care costs.
3. **Specialty drug pricing flips the optimal policy decision at $100,000/QALY.** Restricting the real CMS Medicaid SDUD sample from the full formulary (median `$21.99`/Rx, mean `$258.21`/Rx) to the top quartile (`>= P75`, `$975.79`/Rx $\to$ `$11,709.53`/yr SoC) or top decile (`>= P90`, `$2,343.52`/Rx $\to$ `$28,122.22`/yr SoC—where real products include `HUMIRA(CF)`, `KEYTRUDA`, `MAVYRET`, `BIKTARVY`, and `OZEMPIC`) pushes Targeted and Combination ICERs well above `$100,000/QALY`, flipping the optimal strategy to Standard of Care and materially shifting decision uncertainty (EVPI).

---

## 5. Reproducibility & Limitations

### Reproducing These Exact Results

```bash
cargo build --release --bin markovcea
python3 examples/real_data_analysis.py
bash scripts/verify.sh
```

### Honest Methodological Scope Notes

- **Formulary scope of `cms_medicaid_sdud_real.csv`:** The 20,000-row slice in `$REAL_DATA_DIR` covers Alaska Medicaid Fee-for-Service (`FFSU`) utilization in 2026 Q1–Q2 (all drug classes combined, with 11,794 low-volume NDC rows privacy-suppressed by CMS). The state-level geographic sensitivity table therefore holds the drug reimbursement anchor constant across AL/CA/HI while varying state-specific CDC USALEEP longevity and CMS FY 2024 SNF costs; Alaska (`AK`) is the exact single-state 3-agency overlap.
- **USALEEP state coverage:** The 20,000-tract `cdc_usaleep_real.csv` slice covers 14 U.S. states/jurisdictions (`AL`, `AK`, `AZ`, `AR`, `CA`, `CO`, `CT`, `DE`, `DC`, `FL`, `GA`, `HI`, `ID`, `IL`) spanning 2010–2015 census-tract abridged life tables.
- **Model structure:** Comparative-efficacy hazard ratios, state health utilities, and the 3-component Dirichlet Stable-exit simplex follow the canonical 5-state chronic/oncology Markov architecture built into `crates/markovcea-cli`, while baseline background mortality ($e_0$), pharmacotherapy cost scale/dispersion, and acute/progressed episode costs are calibrated directly from the real federal datasets above.
