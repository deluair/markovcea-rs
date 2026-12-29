# `markovcea-rs`

**Health Economic Evaluation: Time-Varying Markov CEA, 100k-Draw Correlated PSA, CEAC/CEAF & EVPI/EVPPI in Pure Base Rust**

`markovcea-rs` is a zero-dependency health-economic evaluation library (`markovcea-core`) and command-line tool (`markovcea-cli`, binary `markovcea`) written entirely in pure Rust `std`.

```text
markovcea-core   0 external dependencies   #![forbid(unsafe_code)]   0 unwrap()/expect()
markovcea-cli    depends only on markovcea-core   no clap / serde / rand / rayon / BLAS crates
CI               100% local via scripts/verify.sh   0 .github/workflows/ files   57 workspace tests
```

---

## 1. Overview & Motivation

Health-technology assessment (HTA) and cost-effectiveness analysis (CEA) pipelines couple four numerically sensitive stages:

1. **Time-varying state-transition modeling** (discrete-time Markov cohorts with half-cycle/Simpson quadrature, continuous-time generator matrix exponentials, age-varying background mortality, and first-order patient-level microsimulation with Common Random Numbers),
2. **Second-order Probabilistic Sensitivity Analysis (PSA)** (100,000+ Cholesky-correlated Gaussian-copula draws across Beta, Gamma, Dirichlet, LogNormal, Normal, Uniform, and Triangular marginals),
3. **Decision-plane analysis** (strict and extended dominance via lower convex hull, ICERs, Net Monetary/Health Benefit, CEAC, and CEAF), and
4. **Value of Information (VoI)** (exact opportunity-loss EVPI and Strong–Oakley–Brennan 2014 regression-based EVPPI via multivariate polynomials, penalized natural cubic spline GAMs with GCV, and inducing-point Gaussian Processes).

Stitching these stages across R, Python, and Stata introduces three recurring failure modes:

- **Numerical drift across ecosystems.** Inconsistent within-cycle corrections, naive `1 - exp(-x)` hazard conversions, catastrophic cancellation in `E[max NMB] - max E[NMB]`, unpivoted normal equations, and divergent tie-breaking produce discrepancies across reference packages.
- **Interpreter and single-threaded bottlenecks.** While BLAS accelerates isolated matrix products, 100,000-draw PSA sweeps, 50,000-patient microsimulation trajectories, and 21-threshold CEAC/EVPI reductions spend most of their wall-clock time in interpreter overhead and GIL-bound loops.
- **Fragile native supply chains.** Reproducing exact HTA submissions years later breaks across C/Fortran compiler versions, BLAS/LAPACK ABI updates, and evolving package ecosystems.

`markovcea-rs` eliminates all three by implementing the entire stack—dense linear algebra (Cholesky, partial-pivoted LU, column-pivoted Householder QR, Jacobi eigendecomposition, Padé `[13/13]` matrix exponential), Neumaier/Welford compensated arithmetic, pure-`std` high-precision inverse CDFs, deterministic `SplitMix64`/`Xoshiro256++` per-draw seeding, RFC-4180 CSV/JSON I/O, and lock-free `std::thread::scope` parallelism—in pure Rust `std` with strict `Result<T, MarkovceaError>` error propagation.

---

## 2. Live Measured Benchmarks

All timings, speedups, estimates, and parity metrics below come directly from [`benchmarks/results.json`](benchmarks/results.json), captured at `2026-12-29T09:46:05Z` on `benchmarks/data/scale.csv` (`100,000` matched PSA draws, `4` strategies, `10` correlated parameters, `21` WTP thresholds, 1 cold run + 3 warm runs). Speedups are computed **strictly within the same host**.

### Table 1 — Cross-Engine Scale Benchmark (`scale.csv`, $N = 100{,}000$, 21 WTP Thresholds, Median of 3 Warm Runs)

| Host | Engine | Threads | Cold (ms) | Median (ms) | Min / Max (ms) | CSV Load (ms) | Peak RSS (MB) | Speedup vs Same-Host Rust | Scale Max Abs / Rel Diff vs Rust |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `ms5` (Apple M5 Max, 18 cores) | **Rust `markovcea` 0.1.0** | 18 | 202.81 | **161.96** | 161.82 / 163.20 | 187.09 | — | 1.00x | reference |
| `ms5` (Apple M5 Max, 18 cores) | Python 3.12.14 / NumPy 2.6.0 / SciPy 1.18.1 / pandas 3.1.2 | — | 231.90 | 227.55 | 226.76 / 249.51 | 14.54 | 349.11 | **1.40x** | `1.04e-10` / `4.77e-13` |
| `m5` (Apple M5, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 174.57 | **173.27** | 172.38 / 174.30 | 185.77 | — | 1.00x | reference |
| `m5` (Apple M5, 10 cores) | R 4.6.2 (2026-10-29) | — | 597.00 | 584.00 | 579.00 / 597.00 | 16.00 | — | **3.37x** | `1.49e-08` / `2.23e-13` |
| `m4` (Apple M4, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 176.59 | **182.24** | 177.26 / 194.47 | 197.86 | — | 1.00x | reference |
| `m4` (Apple M4, 10 cores) | Python 3.12.13 / NumPy 2.6.0 / SciPy 1.18.1 / pandas 3.1.2 | — | 268.23 | 259.32 | 258.21 / 261.37 | 19.26 | 305.25 | **1.42x** | `1.03e-10` / `4.74e-13` |
| `mm4` (Apple M4 Mac mini, 10 cores) | **Rust `markovcea` 0.1.0** | 10 | 203.35 | **202.73** | 202.56 / 203.12 | 253.55 | — | 1.00x | reference |
| `mm4` (Apple M4 Mac mini, 10 cores) | StataNow 19.5 SE | — | 1,231.00 | 1,193.00 | 1,191.00 / 1,207.00 | 618.00 | — | **5.88x** | `6.69e-11` / `3.07e-13` |
| `b1` (Linux x86_64) | Rust (`rust_b1`) | — | — | *skipped (`null`)* | — | — | — | — | — |

*Notes:*
- `—` denotes fields not recorded by that engine harness in [`benchmarks/results.json`](benchmarks/results.json).
- `rust_b1` is `null` in [`benchmarks/results.json`](benchmarks/results.json) (skipped during this benchmark capture).
- Worst-case scale key-estimate diffs occurred on `evppi_gam_100k` for Python (`ms5`, `m4`) and StataNow (`mm4`), and on `frontier.rows[3].icer` for R (`m5`).
- Cross-host Rust determinism: `7.11e-13` max abs (`3.26e-15` max rel on `evppi_gam_100k`) between `rust_ms5` (18T) and the three 10-thread Apple Silicon hosts (`rust_m5`, `rust_mm4`, `rust_m4`), and `0.00e+00` across all 28 key estimates among `rust_m5`, `rust_mm4`, and `rust_m4`.

### Table 2 — Per-Stage Compute Breakdown on `scale.csv` (Median ms, Same-Host Speedups)

| Stage | `ms5` Rust (18T) | `ms5` Python | Speedup | `m5` Rust (10T) | `m5` R 4.6.2 | Speedup | `m4` Rust (10T) | `m4` Python | Speedup | `mm4` Rust (10T) | `mm4` StataNow 19.5 | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ceac_evpi` (21 WTPs) | 3.12 | 22.23 | **7.13x** | 3.61 | 39.00 | **10.81x** | 4.18 | 24.96 | **5.98x** | 5.61 | 136.00 | **24.25x** |
| `evppi_poly` (deg-3 QR) | 39.19 | 48.05 | 1.23x | 41.60 | 129.00 | **3.10x** | 42.54 | 52.70 | 1.24x | 44.24 | 338.00 | **7.64x** |
| `evppi_gam` (auto-GCV) | 119.66 | 157.31 | 1.31x | 128.17 | 415.00 | **3.24x** | 135.52 | 182.34 | 1.35x | 152.99 | 718.00 | **4.69x** |
| **Total Compute Median** | **161.96** | **227.55** | **1.40x** | **173.27** | **584.00** | **3.37x** | **182.24** | **259.32** | **1.42x** | **202.73** | **1,193.00** | **5.88x** |

*Compute timings measure core computation after CSV loading. On `evppi_poly` and `evppi_gam`, NumPy/SciPy dispatches tall-skinny `100,000 × q` dense linear algebra to Apple Accelerate AMX BLAS/LAPACK, while `markovcea-core` runs pure zero-dependency Rust `std`.*

### Empirical Calibration & Verified `scale.csv` Estimates

The 5-state (`Stable`, `Progressed`, `Acute Event`, `Remission`, `Dead`), 4-strategy, 40-cycle chronic/oncology Markov benchmark is calibrated from real U.S. public federal health datasets (full schema and filtering details in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)):

- **CDC NCHS USALEEP** (`cdc_usaleep_real.csv`, `20,000` census tracts, `2010–2015`): mean life expectancy $e_0 = 78.775585$ yr (tract SD `3.969596` yr, mean SE `1.924959` yr), calibrated Gompertz–Makeham $\beta = 5.151301821243958 \times 10^{-5}$ ($\alpha = 0.0005$, $\gamma = 0.085$, $a_{\max} = 120$).
- **CMS Medicaid SDUD** (`cms_medicaid_sdud_real.csv`, `20,000` rows, `8,189` valid, `2026 Q1–Q2`): mean per-Rx reimbursement `$258.21` (SD `$1,827.65`); annualized SoC baseline `$3,098.55`.
- **CMS Medicare Post-Acute Care / SNF** (`cms_hrrp_real.csv`, `13,837` rows, `FY 2024`): mean allowed amount per episode stay `$18,043.09` (acute-event toll); progressed annual cost `$20,749.55`.

*(Source integrity note: `cms_drug_spend_real.csv` in `$REAL_DATA_DIR` contains hospital facility snapshots rather than Medicare Part D drug spend, so drug cost moments derive from `cms_medicaid_sdud_real.csv`; see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).)*

Verified `scale.csv` efficiency frontier and VoI outputs from `rust_ms5` in [`benchmarks/results.json`](benchmarks/results.json) (100,000 matched draws):

| Strategy | Expected Cost ($) | Expected QALYs | Status | Incremental Cost ($) | Incremental QALYs | ICER ($/QALY) | Comparator |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :---: |
| `Strategy_0` | 104,230.67 | 6.5134 | `undominated` | — | — | — | — |
| `Strategy_1` | 121,175.53 | 6.8886 | `extendedly_dominated` | — | — | — | — |
| `Strategy_2` | 148,075.01 | 7.5520 | `undominated` | 43,844.34 | 1.0385 | 42,217.34 | `Strategy_0` |
| `Strategy_3` | 193,193.09 | 8.2291 | `undominated` | 45,118.08 | 0.6771 | 66,631.95 | `Strategy_2` |

At WTP = `$100,000/QALY`: optimal strategy = `3`, `CEAF = 0.75885`, `EVPI = $5,736.2723`, `EVPPI (poly deg 3) = $220.0728`, `EVPPI (GAM auto-GCV) = $218.0019`.

### Parity Suite & End-to-End PSA + Microsimulation Notes

- **Parity suite wall-clock (`parity.csv`, $5{,}000$ draws, from [`benchmarks/results.json`](benchmarks/results.json)):** `rust_parity` `637.88 ms` (`ms5`, 18T — includes 100-replicate parametric bootstrap SE and 5-fold CV EVPPI on `poly_deg3_param0` plus pure-`std` 80-inducing-point SoR GP), Python `313.77 ms` (`ms5`) / `348.99 ms` (`m4`), R 4.6.2 `1,578.00 ms` (`m5`), StataNow 19.5 SE `1,206.00 ms` (`991.00 ms` compute, `mm4`).
- **End-to-end PSA + Microsimulation (`100,000` PSA draws + `50,000` CRN patients):** [`benchmarks/results.json`](benchmarks/results.json) records `scale_end_to_end` timings for Python (`2,931.17 ms` median on `ms5`: `cohort 1.37 ms`, `psa 2,524.21 ms`, `microsim 147.10 ms`, `ceac_evpi 34.83 ms`, `evppi_poly 51.15 ms`, `evppi_gam 168.15 ms`; `3,310.44 ms` median on `m4`), while the Rust capture in [`benchmarks/results.json`](benchmarks/results.json) ran the matched-draw `scale.csv` mode (`n_microsim = 0`). Measure live end-to-end Rust vs Python directly with:
  ```bash
  ./target/release/markovcea bench --draws 100000 --microsim 50000 --runs 3
  python3 benchmarks/compare_parity.py
  ```

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, numerical invariants, and complexity bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Time-Varying Markov Cohort Model

Following Sonnenberg & Beck (1993) and Briggs, Claxton & Sculpher (2006), the state-occupancy distribution $\mathbf{s}_t^{(d)} \in \Delta^{S-1}$ evolves over $t = 0, \dots, T-1$ as:

$$\mathbf{s}_{t+1}^{(d)\top} = \mathbf{s}_t^{(d)\top} \mathbf{P}_d(t).$$

- **Competing-risk hazard embedding** with total exit hazard $H_i(t) = \sum_{j \neq i} h_{ij}(t)$ (evaluated cancellation-free via $-\operatorname{expm1}(-H_i\Delta t)/(H_i\Delta t)$, with Horner Taylor fallback for $H_i\Delta t \le 10^{-8}$):

$$P_{ii}(t) = \exp\!\big(-H_i(t)\Delta t\big), \qquad P_{ij}(t) = h_{ij}(t)\Delta t \cdot \frac{1 - \exp\!\big(-H_i(t)\Delta t\big)}{H_i(t)\Delta t} \quad (j \neq i).$$

- **Continuous-time generator matrix exponential** $\mathbf{P}(t) = \exp\!\big(\mathbf{Q}(t)\Delta t\big)$ via Higham (2005) scaling-and-squaring with diagonal Padé approximant $[13/13]$ and partial-pivoted LU solve.
- **Treatment effects** relative to baseline: Hazard Ratio (`h_trt = HR * h_base`), Odds Ratio (`logit(p_trt) = logit(p_base) + ln(OR)`), and Relative Risk (`p_trt = RR * p_base`, validated in $[0, 1]$).
- **Age-varying background mortality** via actuarial life table (log-linear hazard interpolation) or Gompertz–Makeham hazard $\mu_{\text{bg}}(a) = \alpha + \beta e^{\gamma a}$ calibrated to target life expectancy $e_0^*$ using safeguarded Newton–Raphson over composite 16-point Gauss–Legendre quadrature on $[0, 120]$.
- **Within-cycle quadrature & discounting** for discounted nodal reward flow $g_k = v_x(k\Delta t)\,\mathbf{s}_k^{(d)\top}\mathbf{r}_{d,k}^x$:
  - `None` (left-Riemann, $\mathcal{O}(\Delta t)$),
  - `HalfCycle` (Sonnenberg & Beck 1993 trapezoidal, $\mathcal{O}(\Delta t^2)$): $V_{d,\text{HCC}}^x = \Delta t\big(\frac{1}{2}g_0 + \sum_{k=1}^{T-1} g_k + \frac{1}{2}g_T\big)$,
  - `LifeTable` (midpoint occupancy average $\frac{1}{2}(\mathbf{s}_k + \mathbf{s}_{k+1})$),
  - `Simpson` (Elbasha & Chhatwal 2016, $\mathcal{O}(\Delta t^4)$): composite Simpson's 1/3 for even $T \ge 2$, and 1/3 on $[0, T-3]$ + 3/8 on $[T-3, T]$ for odd $T \ge 3$.
  - Discounting supports `DiscreteStart`, `DiscreteMid`, `DiscreteEnd`, and exact `Continuous` discounting with force of interest $\delta = \ln(1 + r)$. Impulse transition tolls $\mathbf{R}_{d,t}^x$ are excluded from half-cycle correction.

### 3.2 First-Order Patient-Level Microsimulation

Simulates $M$ individual trajectories across $T$ cycles with optional dwell-time (tunnel-state) adjustments and patient-level heterogeneity multipliers. Each patient $m$ is seeded deterministically via $\text{SplitMix64}(\text{base\_seed} \oplus (m \cdot \texttt{0x9E3779B97F4A7C15}))$, enabling Common Random Numbers (CRN) across strategies, exact thread-count invariance, and paired incremental MCSEs computed with parallel Welford/Chan accumulation.

### 3.3 Parallel Correlated PSA

Given target correlation matrix $\mathbf{R}$ (with Cario & Nelson 1997 Spearman-to-Pearson conversion $R_{ij}^{\text{Gauss}} = 2\sin(\frac{\pi}{6}R_{S,ij})$ when rank correlations are supplied), compute lower Cholesky factor $\mathbf{L}\mathbf{L}^\top = \mathbf{R}^{\text{Gauss}}$. Each draw $n$ maps $\mathbf{y}^{(n)} = \mathbf{L}\mathbf{z}^{(n)} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}^{\text{Gauss}})$ to correlated uniforms $u_j^{(n)} = \Phi(y_j^{(n)})$ and applies pure-`std` inverse CDFs (Cody `erfc` + Acklam/Halley $\Phi^{-1}$, Lanczos + safeguarded Halley Gamma/Beta quantiles, and normalized Gamma draws for Dirichlet simplices). Work partitions across disjoint mutable output slices via `std::thread::scope`.

### 3.4 Decision Analysis: Frontier, ICER, NMB, CEAC & CEAF

- **Efficiency frontier & ICERs:** Sort by ascending expected effectiveness $\bar{E}_d$, eliminate strictly dominated strategies, then eliminate extendedly dominated strategies via Andrew's lower convex hull (Karlsson & Johannesson 1996). Adjacent frontier strategies yield strictly increasing $\text{ICER}_{f_l} = (\bar{C}_{f_l} - \bar{C}_{f_{l-1}})/(\bar{E}_{f_l} - \bar{E}_{f_{l-1}}) > 0$.
- **Net Monetary Benefit & acceptability** (Stinnett & Mullahy 1998; Fenwick et al. 2001; Barton et al. 2008):

$$\text{NMB}_{n,d}(\lambda) = \lambda E_{n,d} - C_{n,d}, \qquad \text{CEAC}_d(\lambda) = \frac{1}{N}\sum_{n=1}^N \mathbb{I}\!\left[d = \arg\max_j \text{NMB}_{n,j}(\lambda)\right], \qquad \text{CEAF}(\lambda) = \text{CEAC}_{d^*(\lambda)}(\lambda),$$

where $d^*(\lambda) = \arg\max_d \overline{\text{NMB}}_d(\lambda)$ uses deterministic lowest-index tie-breaking matching NumPy `argmax` and R `which.max`.

### 3.5 Value of Information: Exact EVPI & Strong–Oakley–Brennan (2014) EVPPI

- **Exact EVPI** (Claxton 1999) via the non-negative opportunity-loss formulation $L_{n,d}(\lambda) = \max_j \text{NMB}_{n,j}(\lambda) - \text{NMB}_{n,d}(\lambda) \ge 0$:

$$\widehat{\text{EVPI}}(\lambda) = \frac{1}{N}\sum_{n=1}^N L_{n,d^*(\lambda)}(\lambda), \qquad \text{MCSE} = \frac{s_L}{\sqrt{N}}.$$

- **Regression-based EVPPI** (Strong, Oakley & Brennan 2014) approximates inner expectations $\hat{g}_{n,d}(\lambda) \approx \mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_{I,n}]$ from the single-loop PSA sample:

$$\widehat{\text{EVPPI}}(\boldsymbol{\theta}_I; \lambda) = \frac{1}{N}\sum_{n=1}^N \max_{d \in \mathcal{D}} \hat{g}_{n,d}(\lambda) - \max_{d \in \mathcal{D}}\!\left(\frac{1}{N}\sum_{n=1}^N \hat{g}_{n,d}(\lambda)\right).$$

Three metamodels are implemented on standardized covariates $\tilde{\boldsymbol{\theta}}_I$ (with optional incremental-NMB formulation):
1. **Multivariate Polynomial OLS (`EvppiMethod::Polynomial`)**: total degree $m$ monomials solved via column-pivoted Householder QR with exact linear-in-$\lambda$ projection across the entire WTP grid.
2. **Penalized Natural Cubic Regression Spline GAM (`EvppiMethod::GamSpline`)**: quantile-knot cardinal cubic splines with exact integrated squared second-derivative penalties $\mathbf{S}_j = \mathbf{D}^\top\mathbf{B}_{\text{tri}}^{-1}\mathbf{D}$, sum-to-zero identifiability constraints, optional pairwise tensor-product interactions, and automatic Wood (2017, §6.2.1) QR-reduced GCV smoothing selection.
3. **Inducing-Point RBF Gaussian Process (`EvppiMethod::GaussianProcess`)**: exact GP for small $N$ and Subset-of-Regressors (SoR) inducing-point RBF kernel with explicit linear mean and GCV tuning for large $N$.

Optional parametric coefficient bootstrap SE and $K$-fold cross-validated EVPPI diagnose overfitting bias.

### 3.6 Academic References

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

Both [`crates/markovcea-core`](crates/markovcea-core) (empty `[dependencies]`) and [`crates/markovcea-cli`](crates/markovcea-cli) (depends only on `markovcea-core`) build offline with standard `rustc` and `cargo`.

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

---

## 5. Python, R & Stata Wrappers (Zero Extra Crates)

PhD researchers and health economists can call the compiled `markovcea` binary (`markovcea-cli`) directly from Python, R, or Stata with zero FFI crates or build toolchains beyond `cargo build --release`. All three wrappers resolve the binary automatically from an explicit path argument, `MARKOVCEA_BIN`, `$CARGO_TARGET_DIR/release/markovcea`, repo-local `target/release/markovcea`, or `PATH`, and exchange data at full IEEE-754 double precision via temporary RFC-4180 CSV and JSON files.

| Language | Wrapper | Runtime Dependencies | Return Type |
| :--- | :--- | :--- | :--- |
| **Python** | [`wrappers/python/markovcea_py.py`](wrappers/python/markovcea_py.py) | stdlib + NumPy | `MarkovCeaResult` dataclass with NumPy arrays (`icer`, `ceac_probs`, `evpi`, `evppi_gam`, `evppi_poly`, ...) |
| **R** | [`wrappers/r/markovcea.R`](wrappers/r/markovcea.R) | base R + `data.table` (`jsonlite` optional; embedded base-R JSON parser fallback) | S3 `markovcea_result` list of tidy `data.frame`s (`frontier`, `nmb`, `ceac`, `ceac_long`, `evpi`, `evppi`) |
| **Stata** | [`wrappers/stata/markovcea.ado`](wrappers/stata/markovcea.ado) | base Stata 15+ & Mata (zero SSC packages) | `e()` and `r()` scalars (`evpi_ref`, `ceaf_ref`, `evppi_gam_ref`, `evppi_poly_ref`, ...) & matrices (`frontier`, `nmb`, `ceac`, `evpi`, `evppi`) |

### Python

```python
import numpy as np
from wrappers.python.markovcea_py import estimate_psa, estimate_model

# Matched-draw PSA arrays: costs (N, D), qalys (N, D), optional params (N, P)
res = estimate_psa(
    costs,
    qalys,
    params,
    wtp=[0.0, 50_000.0, 100_000.0, 150_000.0],
    strategy_names=["Standard of Care", "Targeted", "Combo"],
    param_names=["hr_trt", "cost_drug"],
)
print(res.summary())
print(res.icer, res.ceaf_prob, res.evpi, res.evppi_gam)

# Or run the built-in 5-state oncology Markov model directly:
model_res = estimate_model(draws=10_000, microsim=0, wtp=[0.0, 50_000.0, 100_000.0])
```

Run the embedded doctests and example directly:

```bash
python3 wrappers/python/markovcea_py.py --doctest
python3 wrappers/python/markovcea_py.py
```

### R

```r
source("wrappers/r/markovcea.R")

# Marshals matrices/data.frames via data.table::fwrite() -> markovcea -> tidy data.frames
res <- markovcea_estimate(
  costs = costs,
  qalys = qalys,
  params = params,
  wtp = c(0, 50000, 100000, 150000)
)
print(res)
res$frontier   # data.frame of expected cost/QALY, dominance status, ICERs
res$ceac_long  # long data.frame ready for ggplot2
res$evpi       # exact opportunity-loss EVPI and MCSE by WTP
res$evppi      # SOB (2014) GAM auto-GCV & degree-3 polynomial EVPPI
```

### Stata

```stata
adopath ++ "wrappers/stata"

* Matched-draw PSA variables in memory (supports standard [if] [in] qualifiers)
markovcea, costs(c_soc c_targ c_combo) qalys(q_soc q_targ q_combo) ///
    params(hr_trt cost_drug) wtp(0 50000 100000 150000)

* Read scalars and matrices from either e() or r()
display e(evpi_ref) " / " e(ceaf_ref) " / " e(evppi_gam_ref)
display r(evpi_100k) " / " r(evppi_poly_100k)
matlist e(frontier)
matlist e(evpi)

* Or run the built-in 5-state oncology Markov model (no dataset required)
markovcea, model draws(10000) wtp(0 50000 100000)
```

---

## 6. Numerical Parity & Verification

### Cross-Language Parity Summary (from [`benchmarks/results.json`](benchmarks/results.json))

| Comparison Category | Count | Target Tolerance | Rust vs Python 3.12 (`ms5`) | Rust vs R 4.6.2 (`m5`) | Rust vs StataNow 19.5 SE (`mm4`) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Deterministic cohort (4 rules × 4 strategies, incl. ICERs) | 136 | `1e-10` rel | `6.11e-10` abs / **`5.70e-15` rel** | `5.68e-10` abs / **`5.31e-15` rel** | `7.86e-10` abs / **`7.33e-15` rel** |
| Matched-draw PSA frontier & NMB (5,000 draws) | 34 | `1e-9` rel | `1.75e-10` abs / **`5.66e-15` rel** | `2.10e-09` abs / **`3.06e-14` rel** | `1.16e-10` abs / **`2.89e-15` rel** |
| Matched-draw CEAC / CEAF probabilities (5,000 draws) | 25 | `1e-9` abs | **`1.11e-16` abs** | **`0.00e+00` abs** | **`1.11e-16` abs** |
| Matched-draw exact EVPI & MCSE (5,000 draws) | 10 | `1e-9` rel | `5.68e-14` abs / **`4.63e-16` rel** | `2.91e-11` abs / **`4.55e-14` rel** | `8.64e-12` abs / **`4.55e-14` rel** |
| SOB (2014) EVPPI, all 6 models + 10-param sweep (5,000 draws) | 70 | `1e-9` rel | `5.43e-11` abs / **`2.36e-13` rel** | `5.40e-11` abs / **`6.06e-13` rel** | `1.65e-10` abs / **`3.65e-12` rel** |
| EVPPI diagnostics ($R^2$, adj. $R^2$, EDF, GCV score) | 360 | `1e-9` rel | `4.77e-07` abs / **`3.95e-14` rel** | `5.72e-06` abs / **`1.56e-14` rel** | `5.48e-06` abs / **`1.51e-14` rel** |
| Scale key estimates (100,000 matched draws) | 28 | `1e-9` rel | `1.04e-10` abs / **`4.77e-13` rel** | `1.49e-08` abs / **`2.23e-13` rel** | `6.69e-11` abs / **`3.10e-13` rel** |

*Notes:*
- All 6 EVPPI models checked identically across Rust, Python, R, and StataNow: `poly_deg3_param0`, `gam_fixed_eta1_param0`, `gam_auto_gcv_param0`, `poly_deg3_joint01`, `gam_auto_gcv_joint01` (tensor-product spline), and `gp_sor_joint01` (80-inducing-point RBF SoR GP).
- EVPPI GCV scores are on the scale of $\sim 1.4 \times 10^9$ (squared dollars), so `~5e-6` absolute difference corresponds to $\sim 3.6 \times 10^{-15}$ relative error (IEEE-754 machine precision).
- Independent StataNow built-in command cross-checks (`summarize` and `regress` on `parity.csv`) match `rust_parity` closely: `mean_cost_0` diff `0.00e+00`, `sd_nmb2_100k` diff `3.64e-11` (relative `8.43e-16`), `regress` $R^2$ diff `2.22e-15`, adj. $R^2$ diff `2.33e-15`.

### Running Local Verification

CI is 100% local (zero `.github/workflows/` files). Run all four verification gates via [`scripts/verify.sh`](scripts/verify.sh):

```bash
bash scripts/verify.sh
```

Gates enforced:
1. Zero files under `.github/workflows/`
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (`57` unit and integration tests covering analytic exactness, finite-difference Jacobians/envelope derivatives, invariance laws, Monte Carlo unbiasedness/CI coverage, and adversarial edge cases)

To re-run the Python vs Rust parity harness from scratch:

```bash
python3 benchmarks/compare_parity.py
```

---

## 7. Honest Limitations & Engineering Notes

- **Where Rust wins most.** Tight inner reductions and decision-table evaluations (`ceac_evpi`: **7.13x** vs Python, **10.81x** vs R, **24.25x** vs StataNow on same-host benchmarks), lock-free multi-core Monte Carlo simulation loops, and single-binary deployment with zero external runtime dependencies.
- **Where BLAS-backed engines stay close.** Tall-skinny `100,000 × q` dense linear algebra inside `evppi_poly` (`1.23x` vs NumPy on `ms5`) and `evppi_gam` (`1.31x` vs NumPy on `ms5`) narrows the gap because NumPy/SciPy delegates to Apple Accelerate AMX BLAS/LAPACK whereas `markovcea-core` executes all Householder QR and Gram reductions in pure zero-dependency Rust `std`.
- **CSV parsing trade-off.** Pure-`std` RFC-4180 CSV ingestion takes `187.09 ms` on the `35.29 MB` `scale.csv` (`253.55 ms` on `mm4`), compared with `14.54 ms` in pandas' C parser and `16.00 ms` in R `data.table::fread`, while still outperforming StataNow's `618.00 ms`. Benchmark compute timings exclude CSV load.
- **Single-core vs. multi-core scaling.** On matched-draw `scale.csv`, going from 10 threads (`rust_m5`, `173.27 ms`) to 18 threads (`rust_ms5`, `161.96 ms`) scales sub-linearly because `ceac_evpi` is already `3.12 ms` (memory-bandwidth-bound) and adaptive GCV smoothing executes sequential $\mathcal{O}(q^3)$ solves on small reduced factors. Embarrassingly parallel cohort-PSA sweeps and patient-level microsimulation scale across all cores.
- **Approximation & floating-point notes.** For $N > M_{\text{ind}}$, the inducing-point SoR GP approximates the full $\mathcal{O}(N^3)$ GP posterior mean. Adaptive GCV smoothing selection can show $\sim 10^{-12}$–$10^{-13}$ relative sensitivity across differing floating-point reduction orders between BLAS libraries and pure Rust.
- **Missing benchmark entries.** `rust_b1` (Linux x86_64) was skipped (`null`) in [`benchmarks/results.json`](benchmarks/results.json), and `scale_end_to_end` timings (`100,000` PSA + `50,000` microsim) in [`benchmarks/results.json`](benchmarks/results.json) currently record Python only; re-run `markovcea bench --draws 100000 --microsim 50000` to capture Rust end-to-end timings locally.
