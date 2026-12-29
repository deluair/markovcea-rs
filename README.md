# `markovcea-rs`

**Health Economic Evaluation: Time-Varying Markov CEA, 100k-Draw Correlated PSA, CEAC/CEAF & EVPI/EVPPI in Pure Base Rust**

`markovcea-rs` is a zero-dependency health-economic evaluation library (`markovcea-core`) and CLI (`markovcea-cli`, binary `markovcea`) written entirely in pure Rust `std`.

```text
markovcea-core   0 external dependencies   #![forbid(unsafe_code)]   0 unwrap()/expect()
markovcea-cli    depends only on markovcea-core   no clap / serde / rand / rayon / BLAS crates
CI               100% local via scripts/verify.sh   0 .github/workflows/ files   57 workspace tests
```

---

## 1. Overview & Why Zero-Dependency Base Rust Matters

Health-technology assessment (HTA) and cost-effectiveness analysis (CEA) pipelines couple four numerically sensitive stages:

1. **Time-varying state-transition modeling**: discrete-time Markov cohorts with half-cycle, life-table, or Simpson quadrature, continuous-time generator matrix exponentials, age-varying background mortality, and first-order patient-level microsimulation with Common Random Numbers (CRN).
2. **Second-order Probabilistic Sensitivity Analysis (PSA)**: 100,000+ Cholesky-correlated Gaussian-copula draws across Beta, Gamma, Dirichlet, LogNormal, Normal, Uniform, and Triangular marginals.
3. **Decision-plane analysis**: strict and extended dominance elimination via lower convex hull, incremental cost-effectiveness ratios (ICERs), Net Monetary/Health Benefit (NMB/NHB), Cost-Effectiveness Acceptability Curves (CEAC), and the Cost-Effectiveness Acceptability Frontier (CEAF).
4. **Value of Information (VoI)**: exact opportunity-loss EVPI and Strong–Oakley–Brennan (2014) regression-based EVPPI via multivariate polynomial QR, penalized natural cubic spline Generalized Additive Models (GAMs) with Generalized Cross-Validation (GCV), and inducing-point Gaussian Processes (GPs).

Executing this stack across interpreted ecosystems introduces three recurring failure modes for researchers and regulatory reviewers:

- **Numerical drift across packages.** Inconsistent within-cycle corrections, naive `1 - exp(-x)` rate conversions, catastrophic cancellation in $\mathbb{E}[\max_d \text{NMB}_d] - \max_d \mathbb{E}[\text{NMB}_d]$, unpivoted normal equations, and divergent tie-breaking rules produce discrepancies across R, Python, and Stata implementations.
- **Interpreter and single-thread bottlenecks.** Even when BLAS/LAPACK accelerates isolated matrix multiplications, 100,000-draw Monte Carlo loops, 50,000-patient microsimulations, 21-threshold CEAC/EVPI reductions, and multi-target GCV optimization pay heavy interpreter, DataFrame, and GIL overhead.
- **Brittle native supply chains.** Re-running an HTA dossier or peer-reviewed replication package years later frequently fails across C/Fortran compiler changes, BLAS ABI updates, and shifting package trees.

`markovcea-rs` resolves all three in pure Rust `std`: dense linear algebra (Cholesky, partial-pivoted LU, column-pivoted Householder QR, Jacobi eigendecomposition, Padé `[13/13]` matrix exponential), Neumaier/Welford compensated arithmetic, pure-`std` inverse CDFs, deterministic `SplitMix64`/`Xoshiro256++` per-index PRNG streams, RFC-4180 CSV/JSON I/O, and lock-free `std::thread::scope` parallelism—with `#![forbid(unsafe_code)]` and typed `Result<T, MarkovceaError>` error handling throughout.

---

## 2. Live Measured Benchmarks

All timings, thread-scaling ratios, key estimates, and parity metrics below come exclusively from [`benchmarks/results.json`](benchmarks/results.json), captured at `2026-12-29T17:13:58Z` on `benchmarks/data/scale.csv` (`100,000` matched PSA draws, `4` strategies, `10` correlated parameters, `21` WTP thresholds, 1 cold run + 3 warm runs). Speedups are computed **strictly within the same host**.

### Table 1 — Cross-Engine Scale Benchmark (`scale.csv`, $N = 100{,}000$, 21 WTP Thresholds, Median of 3 Warm Runs)

| Host | Engine | Threads | Cold (ms) | Median (ms) | Min / Max (ms) | CSV Load (ms) | Peak RSS (MB) | Speedup vs Same-Host Rust | Scale Max Abs / Rel Diff vs Rust |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `ms5` (Apple M5 Max, 18 cores) | **Rust `markovcea` 0.1.0** | 18 | 25.02 | **21.64** | 20.92 / 22.63 | 183.79 | — | 1.00x | reference |
| `ms5` (Apple M5 Max, 18 cores) | Python 3.12.14 / NumPy 2.6.0 / SciPy 1.18.1 / pandas 3.1.2 | — | 238.08 | 235.51 | 233.84 / 236.98 | 14.45 | 348.73 | **10.88x** | `5.80e-11` / `2.66e-13` |
| `m5` (Apple M5, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 34.74 | **33.25** | 32.52 / 34.10 | 183.04 | — | 1.00x | reference |
| `m5` (Apple M5, 10 cores) | R 4.6.2 (2026-10-29) | — | 607.00 | 587.00 | 557.00 / 591.00 | 16.00 | — | **17.65x** | `1.49e-08` / `2.23e-13` |
| `m4` (Apple M4, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 38.73 | **38.76** | 38.08 / 39.47 | 211.02 | — | 1.00x | reference |
| `m4` (Apple M4, 10 cores) | Python 3.12.13 / NumPy 2.6.0 / SciPy 1.18.1 / pandas 3.1.2 | — | 272.94 | 270.47 | 267.34 / 270.67 | 20.41 | 302.84 | **6.98x** | `7.50e-11` / `3.44e-13` |
| `mm4` (Apple M4 Mac mini, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 48.24 | **46.08** | 44.46 / 49.20 | 241.91 | — | 1.00x | reference |
| `mm4` (Apple M4 Mac mini, 10 cores) | StataNow 19.5 SE | — | 1,187.00 | 1,182.00 | 1,181.00 / 1,186.00 | 577.00 | — | **25.65x** | `3.85e-11` / `1.77e-13` |
| `b1` (Linux x86_64) | Rust (`rust_b1`) | — | — | *skipped (`null`)* | — | — | — | — | — |

*Notes:*
- `—` marks metrics not emitted by that engine's benchmark harness in [`benchmarks/results.json`](benchmarks/results.json).
- `rust_b1` is `null` in [`benchmarks/results.json`](benchmarks/results.json) (skipped in this capture).
- Worst-case scale key-estimate discrepancies occurred on `evppi_gam_100k` for Python (`ms5`, `m4`) and StataNow (`mm4`), and on `frontier.rows[3].icer` for R (`m5`).

### Table 2 — Per-Stage Compute Breakdown on `scale.csv` (Median ms, Same-Host Speedups)

| Stage | `ms5` Rust (18T) | `ms5` Python | Speedup | `m5` Rust (10T) | `m5` R 4.6.2 | Speedup | `m4` Rust (10T) | `m4` Python | Speedup | `mm4` Rust (10T) | `mm4` StataNow 19.5 | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ceac_evpi` (21 WTPs) | 2.25 | 23.17 | **10.32x** | 3.16 | 39.00 | **12.34x** | 3.42 | 26.60 | **7.78x** | 3.91 | 135.00 | **34.53x** |
| `evppi_poly` (deg-3 QR) | 6.90 | 50.35 | **7.30x** | 8.82 | 129.00 | **14.62x** | 10.05 | 53.66 | **5.34x** | 12.77 | 334.00 | **26.16x** |
| `evppi_gam` (auto-GCV) | 12.49 | 161.80 | **12.95x** | 21.27 | 412.00 | **19.37x** | 25.28 | 190.17 | **7.52x** | 29.40 | 713.00 | **24.25x** |
| **Total Compute Median** | **21.64** | **235.51** | **10.88x** | **33.25** | **587.00** | **17.65x** | **38.76** | **270.47** | **6.98x** | **46.08** | **1,182.00** | **25.65x** |

*Compute timings measure core numerical execution after CSV ingestion.*

### Table 3 — Multi-Core Thread Scaling & Cross-Host Rust Determinism (`scale.csv`)

| Host | 1-Thread (ms) | Multi-Thread (ms) | Threads | Parallel Speedup | Max Diff vs `rust_ms5` (18T) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `ms5` | 121.82 | **21.64** | 18 | **5.63x** | reference |
| `m5` | 133.63 | **33.25** | 10 | **4.02x** | `1.70e-11` abs / `7.78e-14` rel (`evppi_gam_100k`) |
| `m4` | 148.11 | **38.76** | 10 | **3.82x** | `1.70e-11` abs / `7.78e-14` rel (`evppi_gam_100k`) |
| `mm4` | 137.60 | **46.08** | 10 | **2.99x** | `1.70e-11` abs / `7.78e-14` rel (`evppi_gam_100k`) |

Among the three 10-thread hosts (`rust_m5`, `rust_m4`, `rust_mm4`), all 18 key estimates match to **`0.00e+00`** (bit-identical).

### Empirical Calibration & Verified `scale.csv` Outputs

The 5-state (`Stable`, `Progressed`, `Acute Event`, `Remission`, `Dead`), 4-strategy, 40-cycle chronic/oncology Markov model is parameterized from real U.S. public federal health datasets (full extraction details in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)):

- **CDC NCHS USALEEP** (`cdc_usaleep_real.csv`, `20,000` census tracts, `2010–2015`): mean life expectancy $e_0 = 78.775585$ yr (tract SD `3.969596` yr, mean SE `1.924959` yr), calibrated Gompertz–Makeham $\beta = 5.151301821243958 \times 10^{-5}$ ($\alpha = 0.0005$, $\gamma = 0.085$, $a_{\max} = 120$).
- **CMS Medicaid SDUD** (`cms_medicaid_sdud_real.csv`, `20,000` rows, `8,189` valid, `2026 Q1–Q2`): mean per-Rx reimbursement `$258.21` (SD `$1,827.65`); annualized SoC drug baseline `$3,098.55`.
- **CMS Medicare Post-Acute Care / SNF** (`cms_hrrp_real.csv`, `13,837` rows, `FY 2024`): mean allowed amount per episode stay `$18,043.09` (acute-event toll); progressed annual cost `$20,749.55`.

*(Source integrity note: `cms_drug_spend_real.csv` in `$REAL_DATA_DIR` contains CMS Provider of Services hospital facility snapshots rather than Part D drug spend, so pharmacotherapy costs derive from `cms_medicaid_sdud_real.csv`; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).)*

Verified `scale.csv` frontier and VoI outputs from `rust_ms5` in [`benchmarks/results.json`](benchmarks/results.json) (100,000 matched draws):

| Strategy | Expected Cost ($) | Expected QALYs | Status | Incremental Cost ($) | Incremental QALYs | ICER ($/QALY) | Comparator |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :---: |
| `Strategy_0` | 104,230.67 | 6.5134 | `undominated` | — | — | — | — |
| `Strategy_1` | 121,175.53 | 6.8886 | `extendedly_dominated` | — | — | — | — |
| `Strategy_2` | 148,075.01 | 7.5520 | `undominated` | 43,844.34 | 1.0385 | 42,217.34 | `Strategy_0` |
| `Strategy_3` | 193,193.09 | 8.2291 | `undominated` | 45,118.08 | 0.6771 | 66,631.95 | `Strategy_2` |

At WTP = `$100,000/QALY`: optimal strategy = `3`, `CEAF = 0.75885`, `EVPI = $5,736.2723`, `EVPPI (poly deg 3) = $220.0728`, `EVPPI (GAM auto-GCV) = $218.0019`.

### Parity Suite & End-to-End Simulation Note

- **Parity suite (`parity.csv`, $5{,}000$ draws, 4 cohort rules + 6 EVPPI models + 10-parameter sweep):** `rust_parity` **`69.14 ms`** (`ms5`, 18T — includes 100-replicate bootstrap SE and 5-fold CV EVPPI on `poly_deg3_param0` plus 80-inducing-point SoR GP), vs Python `315.26 ms` (`ms5`) / `383.73 ms` (`m4`), R 4.6.2 `1,575.00 ms` (`m5`), and StataNow 19.5 SE `1,229.00 ms` (`976.00 ms` compute, `mm4`).
- **End-to-end simulation (`100,000` correlated PSA draws + `50,000` CRN microsim patients):** [`benchmarks/results.json`](benchmarks/results.json) records `scale_end_to_end` timings for Python (`2,896.28 ms` median on `ms5`: `cohort 1.36 ms`, `psa 2,503.62 ms`, `microsim 149.13 ms`, `ceac_evpi 34.32 ms`, `evppi_poly 50.60 ms`, `evppi_gam 159.60 ms`; `3,339.31 ms` median on `m4`), while the Rust runs in [`benchmarks/results.json`](benchmarks/results.json) benchmarked matched-draw `scale.csv` (`n_microsim = 0`). Run the live end-to-end Rust vs Python benchmark directly via:
  ```bash
  ./target/release/markovcea bench --draws 100000 --microsim 50000 --runs 3
  python3 benchmarks/compare_parity.py
  ```

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, stability proofs, and complexity bounds are in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) and [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md).

### 3.1 Time-Varying Markov Cohort Model

Following Sonnenberg & Beck (1993) and Briggs, Claxton & Sculpher (2006), the state-occupancy distribution $\mathbf{s}_t^{(d)} \in \Delta^{S-1}$ evolves over cycles $t = 0, \dots, T-1$ via:

$$\mathbf{s}_{t+1}^{(d)\top} = \mathbf{s}_t^{(d)\top} \mathbf{P}_d(t).$$

- **Exact competing-risk hazard embedding** with total exit hazard $H_i(t) = \sum_{j \neq i} h_{ij}(t)$ (evaluated via $-\operatorname{expm1}(-H_i\Delta t)/(H_i\Delta t)$ with Horner Taylor fallback for $|H_i\Delta t| \le 10^{-8}$):

$$P_{ii}(t) = \exp\!\big(-H_i(t)\Delta t\big), \qquad P_{ij}(t) = h_{ij}(t)\Delta t \cdot \frac{1 - \exp\!\big(-H_i(t)\Delta t\big)}{H_i(t)\Delta t} \quad (j \neq i).$$

- **Continuous-time generator matrix exponential** $\mathbf{P}(t) = \exp\!\big(\mathbf{Q}(t)\Delta t\big)$ via Higham (2005) scaling-and-squaring with diagonal Padé `[13/13]` and partial-pivoted LU.
- **Treatment effects**: Hazard Ratio ($h_{\text{trt}} = \text{HR}\cdot h_0$), Odds Ratio ($\operatorname{logit}(p_{\text{trt}}) = \operatorname{logit}(p_0) + \ln\text{OR}$), and Relative Risk ($p_{\text{trt}} = \text{RR}\cdot p_0 \in [0, 1]$).
- **Age-varying background mortality**: actuarial life tables (log-linear hazard interpolation) or Gompertz–Makeham hazard $\mu_{\text{bg}}(a) = \alpha + \beta e^{\gamma a}$ calibrated to CDC USALEEP life expectancy $e_0^*$ via safeguarded Newton–Raphson over 16-point composite Gauss–Legendre quadrature on $[0, 120]$.
- **Within-cycle quadrature & discounting** on nodal discounted reward flow $g_k = v_x(k\Delta t)\,\mathbf{s}_k^{(d)\top}\mathbf{r}_{d,k}^x$:
  - `None`: left-Riemann sum, $\mathcal{O}(\Delta t)$.
  - `HalfCycle` (Sonnenberg & Beck 1993): trapezoidal rule $V_{d,\text{HCC}}^x = \Delta t\big(\tfrac{1}{2}g_0 + \sum_{k=1}^{T-1} g_k + \tfrac{1}{2}g_T\big)$, $\mathcal{O}(\Delta t^2)$.
  - `LifeTable`: midpoint occupancy $\frac{1}{2}(\mathbf{s}_k + \mathbf{s}_{k+1})$, $\mathcal{O}(\Delta t^2)$.
  - `Simpson` (Elbasha & Chhatwal 2016): composite Simpson's 1/3 for even $T \ge 2$, and 1/3 on $[0, T-3]$ + 3/8 on $[T-3, T]$ for odd $T \ge 3$, $\mathcal{O}(\Delta t^4)$.
  - Discounting supports `DiscreteStart`, `DiscreteMid`, `DiscreteEnd`, and exact `Continuous` ($\delta = \ln(1+r)$). One-time transition tolls $\mathbf{R}_{d,t}^x$ are discrete impulses and are never half-cycle-corrected.

### 3.2 First-Order Patient-Level Microsimulation

Simulates $M$ individual patient trajectories over $T$ cycles with optional dwell-time (tunnel-state) adjustments and individual heterogeneity multipliers. Patient $m \in \{0, \dots, M-1\}$ is seeded deterministically via $\text{SplitMix64}(\text{base\_seed} \oplus (m \cdot \texttt{0x9E3779B97F4A7C15}))$, providing CRN variance reduction across strategies, thread-count invariance, and paired incremental MCSEs via parallel Welford/Chan accumulation.

### 3.3 Parallel Cholesky-Correlated PSA

Given target correlation matrix $\mathbf{R}$ (with Cario & Nelson 1997 Spearman-to-Pearson transform $R_{ij}^{\text{Gauss}} = 2\sin(\tfrac{\pi}{6}R_{S,ij})$ when rank correlations are specified), compute lower Cholesky factor $\mathbf{L}\mathbf{L}^\top = \mathbf{R}^{\text{Gauss}}$. Each draw $n$ maps $\mathbf{y}^{(n)} = \mathbf{L}\mathbf{z}^{(n)} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}^{\text{Gauss}})$ to correlated uniforms $u_j^{(n)} = \Phi(y_j^{(n)})$ and evaluates pure-`std` inverse CDFs (Cody `erfc` + Acklam/Halley $\Phi^{-1}$, Lanczos + safeguarded Halley Gamma/Beta quantiles, normalized Gamma draws for Dirichlet simplices). Work executes across disjoint mutable output slices via `std::thread::scope`.

### 3.4 Decision Analysis: Frontier, ICER, NMB, CEAC & CEAF

- **Efficiency frontier & ICERs**: Sort by ascending expected effectiveness $\bar{E}_d$, eliminate strictly dominated strategies, then eliminate extendedly dominated strategies via Andrew's lower convex hull (Karlsson & Johannesson 1996). Adjacent frontier strategies yield strictly increasing $\text{ICER}_{f_\ell} = (\bar{C}_{f_\ell} - \bar{C}_{f_{\ell-1}})/(\bar{E}_{f_\ell} - \bar{E}_{f_{\ell-1}}) > 0$.
- **Net Monetary Benefit & acceptability** (Stinnett & Mullahy 1998; Fenwick et al. 2001; Barton et al. 2008):

$$\text{NMB}_{n,d}(\lambda) = \lambda E_{n,d} - C_{n,d}, \qquad \text{CEAC}_d(\lambda) = \frac{1}{N}\sum_{n=1}^N \mathbb{I}\!\left[d = \arg\max_j \text{NMB}_{n,j}(\lambda)\right], \qquad \text{CEAF}(\lambda) = \text{CEAC}_{d^*(\lambda)}(\lambda),$$

where $d^*(\lambda) = \arg\max_d \overline{\text{NMB}}_d(\lambda)$ uses deterministic lowest-index tie-breaking matching NumPy `argmax` and R `which.max`.

### 3.5 Value of Information: Exact EVPI & Strong–Oakley–Brennan (2014) EVPPI

- **Exact EVPI** (Claxton 1999) via non-negative opportunity loss $L_{n,d}(\lambda) = \max_j \text{NMB}_{n,j}(\lambda) - \text{NMB}_{n,d}(\lambda) \ge 0$, avoiding catastrophic cancellation:

$$\widehat{\text{EVPI}}(\lambda) = \frac{1}{N}\sum_{n=1}^N L_{n, d^*(\lambda)}(\lambda), \qquad \text{MCSE} = \frac{s_L}{\sqrt{N}}.$$

- **Regression-based EVPPI** (Strong, Oakley & Brennan 2014) estimates inner conditional expectations $\hat{g}_{n,d}(\lambda) \approx \mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_{I,n}]$ from the single-loop PSA sample:

$$\widehat{\text{EVPPI}}(\boldsymbol{\theta}_I; \lambda) = \frac{1}{N}\sum_{n=1}^N \max_{d \in \mathcal{D}} \hat{g}_{n,d}(\lambda) - \max_{d \in \mathcal{D}}\!\left(\frac{1}{N}\sum_{n=1}^N \hat{g}_{n,d}(\lambda)\right).$$

Three metamodels run on standardized covariates $\tilde{\boldsymbol{\theta}}_I$ (with optional incremental-NMB centering):
1. **Multivariate Polynomial OLS (`EvppiMethod::Polynomial`)**: degree-$m$ monomials via column-pivoted Householder QR with linear-in-$\lambda$ projection across the entire WTP grid.
2. **Penalized Natural Cubic Regression Spline GAM (`EvppiMethod::GamSpline`)**: quantile-knot cardinal cubic splines with exact integrated squared second-derivative penalties $\mathbf{S}_j = \mathbf{D}^\top\mathbf{B}_{\text{tri}}^{-1}\mathbf{D}$, sum-to-zero identifiability constraints, optional tensor-product interactions, and automatic Wood (2017, §6.2.1) QR-reduced GCV smoothing selection.
3. **Inducing-Point RBF Gaussian Process (`EvppiMethod::GaussianProcess`)**: exact GP for small $N$ and Subset-of-Regressors (SoR) RBF kernel with explicit linear mean and GCV tuning for large $N$.

### 3.6 Key Academic References

1. **Briggs, A., Claxton, K., & Sculpher, M. (2006).** *Decision Modelling for Health Economic Evaluation.* Oxford University Press.
2. **Sonnenberg, F. A., & Beck, J. R. (1993).** Markov models in medical decision making: A practical guide. *Medical Decision Making*, 13(4), 322–338.
3. **Strong, M., Oakley, J. E., & Brennan, A. (2014).** Estimating multiparameter partial expected value of perfect information from a probabilistic sensitivity analysis sample: A nonparametric regression approach. *Medical Decision Making*, 34(3), 311–326.
4. **Elbasha, E. H., & Chhatwal, J. (2016).** Theoretical foundations and practical applications of within-cycle correction methods. *Medical Decision Making*, 36(1), 115–131.
5. **Fenwick, E., Claxton, K., & Sculpher, M. (2001).** Representing uncertainty: The role of cost-effectiveness acceptability curves. *Health Economics*, 10(8), 779–787.
6. **Barton, G. R., Briggs, A. H., & Fenwick, E. A. L. (2008).** Optimal cost-effectiveness decisions: The role of the CEAC, CEAF, and EVPI. *Value in Health*, 11(5), 886–897.
7. **Claxton, K. (1999).** The irrelevance of inference: A decision-making approach to the stochastic evaluation of health care technologies. *Journal of Health Economics*, 18(3), 341–364.
8. **Stinnett, A. A., & Mullahy, J. (1998).** Net health benefits: A new framework for the analysis of uncertainty in cost-effectiveness analysis. *Medical Decision Making*, 18(2 Suppl), S68–S80.
9. **Karlsson, G., & Johannesson, M. (1996).** The decision rules of cost-effectiveness analysis. *PharmacoEconomics*, 9(2), 113–120.
10. **Wood, S. N. (2017).** *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman & Hall/CRC.
11. **Higham, N. J. (2005).** The scaling and squaring method for the matrix exponential revisited. *SIAM Journal on Matrix Analysis and Applications*, 26(4), 1179–1193.
12. **Cario, M. C., & Nelson, B. L. (1997).** Modeling and generating random vectors with arbitrary marginal distributions and correlation matrix. Technical Report, Northwestern University.
13. **Arias, E., Escobedo, L. A., Kennedy, J., Fu, C., & Cisewski, J. (2018).** U.S. Small-area Life Expectancy Estimates Project: Methodology and Results Summary. *Vital and Health Statistics*, Series 2, No. 181. NCHS/CDC.

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

Both [`crates/markovcea-core`](crates/markovcea-core) (`[dependencies]` empty) and [`crates/markovcea-cli`](crates/markovcea-cli) (depends only on `markovcea-core`) compile offline with standard `rustc` and `cargo`.

### CLI Commands

```bash
# Self-contained 5-state, 4-strategy oncology Markov CEA demonstration
./target/release/markovcea demo

# Full Markov CEA / PSA / CEAC / EVPI / EVPPI estimation on input CSV
./target/release/markovcea estimate --input benchmarks/data/parity.csv --output out_estimate.json

# Exact deterministic cohort & matched-draw parity suite (5,000 draws)
./target/release/markovcea parity --input benchmarks/data/parity.csv --output out_parity.json

# Matched-draw scale benchmark (100,000 draws, 21 WTPs, 1 cold + 3 warm runs)
./target/release/markovcea bench --input benchmarks/data/scale.csv --runs 3 --output out_bench.json

# Full end-to-end model benchmark (100,000 correlated PSA + 50,000 CRN microsim)
./target/release/markovcea bench --draws 100000 --microsim 50000 --runs 3 --output out_e2e.json

# Print JSON capability metadata
./target/release/markovcea info
```

### Rust Library API Example

```rust
use markovcea_core::{
    compute_ceac_ceaf, compute_evpi, compute_evppi, compute_frontier, run_all_strategies,
    CycleCorrection, DiscountMethod, EvppiConfig, EvppiMethod, MarkovModel, Matrix,
    MortalityModel, PsaDraws, Result, StatePayoffs, StrategySpec, StrategySummary,
    TransitionSource,
};

fn main() -> Result<()> {
    // 1. Deterministic 2-state, 2-strategy Markov cohort model
    let p_soc = Matrix::from_vec(2, 2, vec![0.85, 0.15, 0.0, 1.0])?;
    let p_trt = Matrix::from_vec(2, 2, vec![0.92, 0.08, 0.0, 1.0])?;

    let model = MarkovModel {
        state_names: vec!["Alive".into(), "Dead".into()],
        dead_state: Some(1),
        initial_state: vec![1.0, 0.0],
        n_cycles: 40,
        cycle_length: 1.0,
        start_age: 60.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction: CycleCorrection::HalfCycle,
        discount_method: DiscountMethod::Continuous,
        background_mortality: MortalityModel::None,
        strategies: vec![
            StrategySpec {
                name: "Standard of Care".into(),
                transitions: TransitionSource::StaticMatrix(p_soc),
                payoffs: StatePayoffs {
                    state_costs: vec![vec![5_000.0, 0.0]],
                    state_utilities: vec![vec![0.80, 0.0]],
                    initial_costs: None,
                    transition_costs: None,
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: "Treatment".into(),
                transitions: TransitionSource::StaticMatrix(p_trt),
                payoffs: StatePayoffs {
                    state_costs: vec![vec![12_000.0, 0.0]],
                    state_utilities: vec![vec![0.85, 0.0]],
                    initial_costs: None,
                    transition_costs: None,
                    transition_utilities: None,
                },
            },
        ],
    };

    let cohorts = run_all_strategies(&model)?;
    let summaries: Vec<StrategySummary> = cohorts
        .iter()
        .map(|c| StrategySummary {
            strategy_index: c.strategy_index,
            strategy_name: c.strategy_name.clone(),
            expected_cost: c.total_cost,
            expected_qaly: c.total_qaly,
        })
        .collect();
    let frontier = compute_frontier(&summaries)?;
    println!("Frontier indices: {:?}", frontier.frontier_indices);

    // 2. Matched-draw CEAC/CEAF, exact EVPI, and SOB (2014) Polynomial EVPPI
    let costs = Matrix::from_vec(3, 2, vec![100.0, 140.0, 110.0, 130.0, 105.0, 160.0])?;
    let qalys = Matrix::from_vec(3, 2, vec![5.0, 5.8, 5.1, 6.0, 4.9, 5.3])?;
    let params = Matrix::from_vec(3, 1, vec![0.6, 0.5, 0.8])?;
    let draws = PsaDraws::from_matched_draws(
        vec!["SoC".into(), "Treatment".into()],
        vec!["hr_trt".into()],
        costs,
        qalys,
        params,
    )?;

    let wtp = [0.0, 50_000.0, 100_000.0];
    let ceac = compute_ceac_ceaf(&draws, &wtp)?;
    let evpi = compute_evpi(&draws, &wtp, None)?;
    let evppi_cfg = EvppiConfig {
        parameter_indices: vec![0],
        method: EvppiMethod::Polynomial { degree: 1 },
        use_incremental_nmb: true,
        bootstrap_replicates: 0,
        cv_folds: 0,
        seed: 42,
        population: None,
    };
    let evppi = compute_evppi(&draws, &wtp, &evppi_cfg)?;
    println!(
        "CEAF@100k={:.4}, EVPI@100k={:.4}, EVPPI@100k={:.4}",
        ceac.points[2].ceaf_prob, evpi.points[2].evpi, evppi.points[2].evppi
    );
    Ok(())
}
```

### Language Wrappers & PhD Replication Study

- **Python / R / Stata wrappers**: [`wrappers/python/markovcea_py.py`](wrappers/python/markovcea_py.py) (stdlib + NumPy), [`wrappers/r/markovcea.R`](wrappers/r/markovcea.R) (base R + `data.table`), and [`wrappers/stata/markovcea.ado`](wrappers/stata/markovcea.ado) (base Stata 15+ & Mata) invoke the compiled `markovcea` binary without extra FFI toolchains.
- **Worked PhD Monte Carlo & Policy Replication**: [`examples/phd_replication.rs`](examples/phd_replication.rs) and [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) implement finite-sample EVPI/EVPPI coverage studies, CRN microsimulation size/power tables, and a 40-cycle U.S. oncology policy counterfactual (`cargo run --release --example phd_replication`).
- **Real Public-Data Empirical Replication**: [`examples/real_data_analysis.py`](examples/real_data_analysis.py) and [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) execute the compiled pure-Rust `markovcea` binary directly on real CDC NCHS USALEEP (2010–2015), CMS Medicaid SDUD (2026 Q1–Q2), and CMS Medicare SNF (FY 2024) federal datasets, including single-agency native CLI runs and U.S. geographic / specialty-drug heterogeneity tables (`python3 examples/real_data_analysis.py`).

---

## 5. Numerical Parity & Verification

### Cross-Language Parity Summary (from [`benchmarks/results.json`](benchmarks/results.json))

| Comparison Category | Checked Values | Target Tolerance | Rust vs Python 3.12 (`ms5`) | Rust vs R 4.6.2 (`m5`) | Rust vs StataNow 19.5 SE (`mm4`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Deterministic cohort (4 rules × 4 strategies, incl. ICERs) | 136 | `1e-10` rel | `6.11e-10` abs / **`5.70e-15` rel** | `5.68e-10` abs / **`5.31e-15` rel** | `7.86e-10` abs / **`7.33e-15` rel** |
| Matched-draw PSA frontier, NMB & expected NMB (5,000 draws) | 54 | `1e-9` rel | `2.33e-10` abs / **`5.66e-15` rel** | `2.33e-09` abs / **`3.06e-14` rel** | `2.33e-10` abs / **`2.89e-15` rel** |
| Matched-draw CEAC / CEAF probabilities (5,000 draws) | 25 | `1e-9` abs | **`1.11e-16` abs** | **`0.00e+00` abs** | **`1.11e-16` abs** |
| Matched-draw exact EVPI & MCSE (5,000 draws) | 10 | `1e-9` rel | `2.84e-14` abs / **`2.83e-16` rel** | `2.91e-11` abs / **`4.53e-14` rel** | `8.67e-12` abs / **`4.53e-14` rel** |
| SOB (2014) EVPPI, 6 models + 10-param sweep (5,000 draws) | 80 | `1e-9` rel | `1.23e-10` abs / **`8.65e-13` rel** | `5.53e-11` abs / **`2.23e-13` rel** | `9.46e-11` abs / **`2.82e-12` rel** |
| EVPPI diagnostics ($R^2$, adj. $R^2$, EDF, GCV score) | 360 | `1e-9` rel | `9.54e-07` abs / **`9.30e-14` rel** | `5.72e-06` abs / **`8.59e-14` rel** | `5.48e-06` abs / **`9.98e-14` rel** |
| Scale key estimates (100,000 matched draws) | 18 | `1e-9` rel | `5.80e-11` abs / **`2.66e-13` rel** | `1.49e-08` abs / **`2.23e-13` rel** | `3.85e-11` abs / **`1.77e-13` rel** |

*Notes:*
- All 6 EVPPI models match identically across Rust, Python, R, and StataNow: `poly_deg3_param0`, `gam_fixed_eta1_param0`, `gam_auto_gcv_param0`, `poly_deg3_joint01`, `gam_auto_gcv_joint01` (tensor-product spline), and `gp_sor_joint01` (80-inducing-point RBF SoR GP).
- EVPPI GCV scores are on the scale of $\sim 1.4 \times 10^9$ (squared dollars), so `~5e-6` absolute difference corresponds to $< 10^{-14}$ relative error (IEEE-754 machine precision).
- Independent StataNow built-in command cross-checks (`summarize` and `regress` on `parity.csv`) match `rust_parity` closely: `mean_cost_0` diff `0.00e+00`, `sd_nmb2_100k` diff `3.64e-11` (`8.43e-16` rel), `regress` $R^2$ diff `2.22e-15`, adj. $R^2$ diff `2.33e-15`.

### Running Local Verification

CI is 100% local (zero `.github/workflows/` files). Run all four verification gates via [`scripts/verify.sh`](scripts/verify.sh):

```bash
bash scripts/verify.sh
```

Gates enforced:
1. Zero files under `.github/workflows/`
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (`57` workspace tests: `5` CLI integration tests, `11` core verification tests, `41` analytic, finite-difference, invariance, Monte Carlo, and adversarial edge-case tests)

To re-run the Rust vs Python parity harness directly:

```bash
python3 benchmarks/compare_parity.py
```

---

## 6. Honest Limitations & Engineering Notes

- **Where Rust wins most.** Tight inner loops and reductions across large PSA matrices (`ceac_evpi`: **10.32x** vs Python on `ms5`, **12.34x** vs R on `m5`, **34.53x** vs StataNow on `mm4`; `evppi_gam`: **12.95x** vs Python, **19.37x** vs R, **24.25x** vs StataNow), lock-free multi-core simulation sweeps, and single-binary distribution with zero runtime dependencies.
- **Single-core vs. multi-core scaling.** On `scale.csv`, multi-threading speeds total compute by **5.63x** on `ms5` (`121.82 ms` 1T $\to$ `21.64 ms` 18T), **4.02x** on `m5` (`133.63 ms` $\to$ `33.25 ms`, 10T), **3.82x** on `m4` (`148.11 ms` $\to$ `38.76 ms`, 10T), and **2.99x** on `mm4` (`137.60 ms` $\to$ `46.08 ms`, 10T). Scaling is sub-linear in core count because `ceac_evpi` (`2.25 ms`) is memory-bandwidth-bound and adaptive GCV smoothing runs small sequential $\mathcal{O}(q^3)$ solves on reduced factors.
- **CSV parsing trade-off.** Pure-`std` RFC-4180 CSV ingestion takes `183.79 ms` on `35.29 MB` `scale.csv` (`241.91 ms` on `mm4`), slower than pandas' C parser (`14.45 ms`) and R `data.table::fread` (`16.00 ms`), while still 2.4x–3.1x faster than StataNow (`577.00 ms`). Table 1 and Table 2 separate CSV load from compute time.
- **Known edge cases & approximations.**
  - For $N > M_{\text{ind}}$, the inducing-point SoR GP approximates the full $\mathcal{O}(N^3)$ GP posterior mean.
  - Adaptive GCV smoothing optimization can exhibit $\sim 10^{-13}$–$10^{-12}$ relative sensitivity across differing floating-point reduction orders between BLAS libraries and pure Rust (`1.70e-11` abs / `7.78e-14` rel between 18T `ms5` and 10T hosts).
  - Constant covariates or rank-deficient polynomial/spline columns are automatically dropped by column-pivoted QR without panicking (`evppi = 0.0` when all selected columns are constant).
- **Skipped / unrecorded entries in `benchmarks/results.json`.** `rust_b1` (Linux x86_64) was skipped (`null`), and `scale_end_to_end` (`100,000` PSA + `50,000` microsim) in [`benchmarks/results.json`](benchmarks/results.json) records Python only (`2,896.28 ms` on `ms5`, `3,339.31 ms` on `m4`); re-run `markovcea bench --draws 100000 --microsim 50000` locally to measure Rust end-to-end timings.
