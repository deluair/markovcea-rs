# PhD Guide to Health-Economic Modeling, Econometrics & Replication with `markovcea-rs`

This guide accompanies [`examples/phd_replication.rs`](../examples/phd_replication.rs), [`docs/MATH_SPEC.md`](MATH_SPEC.md), and [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md). It provides the exact equations, identification assumptions, finite-sample Monte Carlo diagnostics, common empirical pitfalls, and concrete Stata/R/Python migration recipes for doctoral researchers and referees working with `markovcea-rs` (`markovcea-core` + `markovcea-cli`).

All reported numerical results below are copied verbatim from a live execution of:

```bash
cargo run --release --example phd_replication
```

(Wall-clock: **0.64 s** total on 18 Apple Silicon threads: Study 1A `0.09 s`, Study 1B `0.15 s`, Part II `0.40 s`.)

---

## 1. Overview & Decision-Theoretic Scope

Health-technology assessment (HTA) and medical decision modeling evaluate a finite menu of mutually exclusive policies $\mathcal{D} = \{0, 1, \dots, D-1\}$ under parameter uncertainty $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^P$. Rather than testing a sharp point null hypothesis of zero treatment effect, a Bayesian decision-theoretic evaluation (Claxton 1999; Briggs, Claxton & Sculpher 2006) answers three distinct questions:

1. **Optimal adoption decision given current evidence:** Maximize expected Net Monetary Benefit (NMB) at willingness-to-pay (WTP) threshold $\lambda \ge 0$,
   $$d^*(\lambda) = \arg\max_{d \in \mathcal{D}} \mathbb{E}_{\boldsymbol{\theta}}\!\big[\lambda E_d(\boldsymbol{\theta}) - C_d(\boldsymbol{\theta})\big].$$
2. **Value of eliminating all parameter uncertainty:** Expected Value of Perfect Information (EVPI), which upper-bounds the payoff to *any* additional empirical study or randomized trial.
3. **Research prioritization across parameter subsets $\boldsymbol{\theta}_I$:** Expected Value of Partial Perfect Information (EVPPI) via Strong, Oakley & Brennan (2014, *Medical Decision Making*) nonparametric regression, identifying which specific parameters (e.g., drug prices vs. hazard ratios vs. health-state utilities) drive decision regret.

`markovcea-rs` implements the full pipeline—time-varying Markov cohort evaluation, continuous-time generator matrix exponentials, CDC USALEEP Gompertz–Makeham mortality calibration, Common Random Numbers (CRN) patient-level microsimulation, Cholesky-correlated Gaussian-copula PSA, frontier/ICER dominance elimination, CEAC/CEAF, exact opportunity-loss EVPI, and regression-based EVPPI (Polynomial QR, penalized natural cubic spline GAM with Wood GCV, and inducing-point SoR Gaussian Process)—in zero-dependency pure Rust `std` (`#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`).

---

## 2. Exact Equations & Estimands

Notation matches [`docs/MATH_SPEC.md`](MATH_SPEC.md). For strategy $d$, cycle index $t \in \{0, \dots, T-1\}$, cycle length $\Delta t > 0$ (years), and $S$ health states:

### 2.1 Markov Cohort Recursion & Rate-to-Probability Embedding

The row-vector state occupancy distribution $\mathbf{s}_t^{(d)} \in \Delta^{S-1}$ evolves as:

$$\mathbf{s}_{t+1}^{(d)\top} = \mathbf{s}_t^{(d)\top}\mathbf{P}_d(t).$$

- **Exact competing-risk single-jump embedding** (`TransitionSource::CompetingRiskHazards`), with off-diagonal cause-specific hazards $h_{ij}(t) \ge 0$ and total exit hazard $H_i(t) = \sum_{j \neq i} h_{ij}(t)$:

$$P_{ii}(t) = \exp\!\big(-H_i(t)\Delta t\big), \qquad P_{ij}(t) = h_{ij}(t)\Delta t \cdot \frac{1 - \exp\!\big(-H_i(t)\Delta t\big)}{H_i(t)\Delta t} \quad (j \neq i).$$

  The factor $-\operatorname{expm1}(-x)/x$ is evaluated via `expm1_div` with a Horner Taylor expansion for $|x| \le 10^{-8}$, eliminating catastrophic cancellation and guaranteeing $\sum_j P_{ij}(t) = 1$ identically.

- **Exact multi-jump continuous-time generator** (`TransitionSource::ContinuousGenerator`):

$$\mathbf{P}(t) = \exp\!\big(\mathbf{Q}(t)\Delta t\big), \qquad Q_{ii}(t) = -\sum_{j \neq i} h_{ij}(t), \quad Q_{ij}(t) = h_{ij}(t),$$

  computed via Higham (2005) scaling-and-squaring with diagonal Padé $[13/13]$ and partial-pivoted LU.

- **Relative treatment effects** (`TreatmentEffect`): Hazard Ratio $h_d = \text{HR}\cdot h_0$ (or $p_d = 1 - (1-p_0)^{\text{HR}}$), Odds Ratio $\operatorname{logit}(p_d) = \operatorname{logit}(p_0) + \ln(\text{OR})$, and Relative Risk $p_d = \text{RR}\cdot p_0 \in [0, 1]$.

### 2.2 Age-Varying Background Mortality (Gompertz–Makeham Calibration)

$$\mu_{\text{bg}}(a) = \alpha + \beta e^{\gamma a}, \qquad S(a_1, a_2) = \exp\!\left(-\alpha(a_2 - a_1) - \frac{\beta}{\gamma}\big(e^{\gamma a_2} - e^{\gamma a_1}\big)\right).$$

Given fixed Makeham hazard $\alpha \ge 0$, Gompertz slope $\gamma > 0$, and empirical life expectancy at birth $e_0^*$ (e.g., CDC NCHS USALEEP $e_0^* = 78.775585$ yr), `calibrate_gompertz_to_life_expectancy` solves the strictly monotone scalar root

$$f(\beta) = \int_0^{a_{\max}} S(0, x; \alpha, \beta, \gamma)\,dx - e_0^* = 0, \qquad a_{\max} = 120,$$

to $|\Delta \beta|/\beta < 10^{-13}$ using safeguarded Newton–Raphson over composite 16-point Gauss–Legendre quadrature. Background hazard combines with disease mortality either additively ($\mu_{\text{tot}, i} = \mu_{\text{bg}} + \mu_{\text{dis}, i}$) or via standardized mortality ratio ($\mu_{\text{tot}, i} = \text{SMR}_i\,\mu_{\text{bg}}$).

### 2.3 Within-Cycle Quadrature & Discounting

Let $f_d^x(k) = \mathbf{s}_k^{(d)\top}\mathbf{r}_{d,k}^x$ for $x \in \{C, E\}$, and let $v_x(\tau) = (1 + r_x)^{-\tau} = e^{-\delta_x \tau}$ with force of interest $\delta_x = \ln(1 + r_x)$. Writing nodal values $g_k = v_x(k\Delta t)\,f_d^x(k)$:

| Rule (`CycleCorrection`) | Formula | Global Error Order |
| :--- | :--- | :---: |
| `None` | $\Delta t \sum_{k=0}^{T-1} d_x(k)\,f_d^x(k)$ (discrete) or $\sum_{k=0}^{T-1} w_x^{\text{cont}}(k)\,f_d^x(k)$ (continuous) | $\mathcal{O}(\Delta t)$ |
| `HalfCycle` | $\Delta t\big(\tfrac{1}{2}g_0 + \sum_{k=1}^{T-1} g_k + \tfrac{1}{2}g_T\big)$ (Sonnenberg & Beck 1993) | $\mathcal{O}(\Delta t^2)$ |
| `LifeTable` | $\sum_{k=0}^{T-1} w_x(k)\,\big(\tfrac{\mathbf{s}_k^{(d)} + \mathbf{s}_{k+1}^{(d)}}{2}\big)^\top \mathbf{r}_{d,k}^x$ | $\mathcal{O}(\Delta t^2)$ |
| `Simpson` | Composite 1/3 for even $T \ge 2$; 1/3 on $[0, T-3]$ + 3/8 on $[T-3, T]$ for odd $T \ge 3$ (Elbasha & Chhatwal 2016) | $\mathcal{O}(\Delta t^4)$ |

Discounting (`DiscountMethod`) supports `DiscreteStart` ($(1+r)^{-k\Delta t}$), `DiscreteMid` ($(1+r)^{-(k+0.5)\Delta t}$), `DiscreteEnd` ($(1+r)^{-(k+1)\Delta t}$), and exact `Continuous` ($w_x^{\text{cont}}(k) = e^{-\delta_x k\Delta t}\Delta t\cdot\frac{-\operatorname{expm1}(-\delta_x\Delta t)}{\delta_x\Delta t}$). One-time transition tolls $\mathbf{R}_{d,t}^x$ are discrete impulses and are **never** half-cycle-corrected.

### 2.4 Microsimulation & Common Random Numbers (CRN)

Across $M$ simulated patients $m = 0, \dots, M-1$, each patient receives a deterministic independent stream via $\text{SplitMix64}(\text{seed} \oplus (m \cdot \texttt{0x9E3779B97F4A7C15}))$, guaranteeing thread-count invariance. Under CRN (`use_crn: true`), strategies share the same per-patient uniform stream, inducing positive covariance between $C_{m,d}$ and $C_{m,0}$ (and between $E_{m,d}$ and $E_{m,0}$). The paired incremental NMB estimator and its exact Monte Carlo standard error are:

$$\widehat{\text{INMB}}_d(\lambda) = \lambda \overline{\Delta E}_d - \overline{\Delta C}_d,$$

$$\widehat{\text{MCSE}}\big(\widehat{\text{INMB}}_d(\lambda)\big) = \sqrt{\max\!\left(\lambda^2\,\text{mcse}_{\Delta E,d}^2 + \text{mcse}_{\Delta C,d}^2 - 2\lambda\,\frac{\widehat{\operatorname{Cov}}(\Delta C_d, \Delta E_d)}{M},\; 0\right)}.$$

Notice the negative cross-covariance term $-2\lambda\operatorname{Cov}(\Delta C, \Delta E)/M$: when a more effective trajectory also incurs higher ongoing survival/treatment cost ($\operatorname{Cov}(\Delta C, \Delta E) > 0$), ignoring this covariance inflates the apparent SE of INMB.

### 2.5 Correlated PSA via Cholesky Gaussian Copula (NORTA)

Given marginal distributions $F_1, \dots, F_P$ and correlation matrix $\mathbf{R}$ (with Cario & Nelson 1997 Spearman-to-Pearson conversion $R_{ij}^{\text{Gauss}} = 2\sin(\tfrac{\pi}{6}R_{S,ij})$ when `CorrelationType::Spearman` is selected), let $\mathbf{L}\mathbf{L}^\top = \mathbf{R}^{\text{Gauss}}$ be the lower Cholesky factor. For each draw $n$:

$$\mathbf{z}^{(n)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_P), \qquad \mathbf{y}^{(n)} = \mathbf{L}\mathbf{z}^{(n)}, \qquad u_j^{(n)} = \Phi(y_j^{(n)}), \qquad \theta_j^{(n)} = F_j^{-1}(u_j^{(n)}).$$

Dirichlet simplex blocks (`DirichletBlock`) normalize independent/copula-mapped Gamma($\alpha_k, 1$) draws so components sum to 1 exactly.

### 2.6 Efficiency Frontier, NMB/NHB Duality, CEAC & CEAF

Sorting strategies by expected effectiveness $\bar{E}_d$, pass 1 removes strictly dominated strategies ($\bar{E}_i \ge \bar{E}_j, \bar{C}_i \le \bar{C}_j$ with at least one strict inequality), and pass 2 removes extendedly dominated strategies lying above Andrew's lower convex hull on $(\bar{E}, \bar{C})$. Remaining frontier strategies $\{f_0, f_1, \dots, f_L\}$ yield strictly increasing ICERs:

$$\text{ICER}_{f_\ell} = \frac{\bar{C}_{f_\ell} - \bar{C}_{f_{\ell-1}}}{\bar{E}_{f_\ell} - \bar{E}_{f_{\ell-1}}} > 0.$$

**NMB–Frontier Duality Theorem:** Strategy $f_\ell$ maximizes $\overline{\text{NMB}}_d(\lambda) = \lambda \bar{E}_d - \bar{C}_d$ if and only if $\lambda \in [\text{ICER}_{f_\ell}, \text{ICER}_{f_{\ell+1}}]$ (with $\text{ICER}_{f_0} = 0$, $\text{ICER}_{f_{L+1}} = \infty$). Neither strictly nor extendedly dominated strategies can ever maximize expected NMB at any $\lambda \ge 0$.

Acceptability probabilities and the acceptability frontier are:

$$\text{NMB}_{n,d}(\lambda) = \lambda E_{n,d} - C_{n,d}, \qquad \text{CEAC}_d(\lambda) = \frac{1}{N}\sum_{n=1}^N \mathbb{I}\!\left[d = \arg\max_j \text{NMB}_{n,j}(\lambda)\right], \qquad \text{CEAF}(\lambda) = \text{CEAC}_{d^*(\lambda)}(\lambda).$$

### 2.7 Exact Opportunity-Loss EVPI & Population VoI

Using the non-negative opportunity loss $L_{n,d}(\lambda) = \max_j \text{NMB}_{n,j}(\lambda) - \text{NMB}_{n,d}(\lambda) \ge 0$ avoids catastrophic cancellation from subtracting $\mathbb{E}[\max_j \text{NMB}_j] - \max_j \mathbb{E}[\text{NMB}_j]$:

$$\widehat{\text{EVPI}}(\lambda) = \frac{1}{N}\sum_{n=1}^N L_{n, d^*(\lambda)}(\lambda), \qquad \widehat{\text{MCSE}}(\lambda) = \frac{s_L}{\sqrt{N}}.$$

Population VoI scales per-patient VoI by the discounted effective incident cohort (`PopulationVoiConfig`):

$$P_{\text{eff}} = \sum_{h=0}^{H-1} \frac{I_h}{(1 + r)^h}, \qquad \text{EVPI}_{\text{pop}}(\lambda) = P_{\text{eff}} \cdot \text{EVPI}(\lambda).$$

### 2.8 Strong–Oakley–Brennan (2014) Regression-Based EVPPI

For a focal parameter subset $\boldsymbol{\theta}_I \subseteq \boldsymbol{\theta}$, exact EVPPI is $\mathbb{E}_{\boldsymbol{\theta}_I}[\max_d \mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_I]] - \max_d \mathbb{E}[\text{NMB}_d]$. To avoid nested double-loop Monte Carlo, Strong, Oakley & Brennan (2014) approximate $g_d(\boldsymbol{\theta}_I; \lambda) = \mathbb{E}[\text{NMB}_d(\lambda) \mid \boldsymbol{\theta}_I]$ from a single-loop PSA sample using nonparametric regression (typically on the $D-1$ incremental NMBs $\text{INMB}_{n,d} = \text{NMB}_{n,d} - \text{NMB}_{n,0}$, with $\hat{g}_{n,0} \equiv 0$):

$$\widehat{\text{EVPPI}}(\boldsymbol{\theta}_I; \lambda) = \frac{1}{N}\sum_{n=1}^N \Big(\max_j \hat{g}_{n,j}(\lambda) - \hat{g}_{n, \hat{d}^*(\lambda)}(\lambda)\Big), \qquad \hat{d}^*(\lambda) = \arg\max_j \overline{\hat{g}}_j(\lambda).$$

Three metamodels are implemented on standardized covariates $\tilde{\boldsymbol{\theta}}_I$:
1. **Multivariate Polynomial OLS (`EvppiMethod::Polynomial`)**: total-degree $m$ monomials solved via column-pivoted Householder QR (`edf = rank`).
2. **Penalized Natural Cubic Spline GAM (`EvppiMethod::GamSpline`)**: quantile-knot cardinal cubic splines with exact integrated squared second-derivative penalty $\mathbf{S}_j = \mathbf{D}^\top \mathbf{B}_{\text{tri}}^{-1}\mathbf{D}$, sum-to-zero identifiability constraint, optional pairwise tensor-product interactions, and automatic Wood (2017, §6.2.1) GCV minimization:
   $$\text{GCV}(\eta) = \frac{N \cdot \text{RSS}(\eta)}{\big(N - \operatorname{tr}(\mathbf{H}(\eta))\big)^2}.$$
3. **Inducing-Point RBF Gaussian Process (`EvppiMethod::GaussianProcess`)**: exact GP for small $N$ and Subset-of-Regressors (SoR) GP with explicit linear mean and $M_{\text{ind}}$ inducing points for large $N$.

### 2.9 Closed-Form Gaussian VoI Benchmark (Study 1A)

When $\text{INMB} = \mu + \mathbf{a}^\top \boldsymbol{\theta}$ with $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_P)$, letting $\sigma_{\text{tot}} = \|\mathbf{a}\|_2$ and $\sigma_I = \|\mathbf{a}_I\|_2$, the exact unit-normal linear loss integral yields:

$$\text{EVPI}^* = \sigma_{\text{tot}}\,\phi\!\left(\frac{|\mu|}{\sigma_{\text{tot}}}\right) - |\mu|\,\Phi\!\left(-\frac{|\mu|}{\sigma_{\text{tot}}}\right), \qquad \text{EVPPI}^*(\boldsymbol{\theta}_I) = \sigma_I\,\phi\!\left(\frac{|\mu|}{\sigma_I}\right) - |\mu|\,\Phi\!\left(-\frac{|\mu|}{\sigma_I}\right).$$

For any pure noise covariate ($a_j = 0$), $\text{EVPPI}^*(\theta_j) = 0$ identically.

---

## 3. Identification Assumptions & Structural Validity

1. **Markov property & state sufficiency.** Future transitions depend only on the current state $i$, cycle time $t$, and cohort age $a_t$—not on prior history or dwell duration. When duration dependence matters (e.g., post-event mortality decaying over time or treatment-waning), use explicit tunnel states or `TunnelAdjustment` in `run_microsim`.
2. **Independent competing risks.** Both `CompetingRiskHazards` and the probability-scale adjustment $P_{i,\text{dead}}^{\text{adj}} = 1 - (1 - P_{i,\text{dead}})(1 - q_{\text{bg}})$ assume disease-specific and background mortality act independently conditional on state and age. Informative censoring or shared unobserved frailty invalidates the additive-hazard decomposition.
3. **Risk neutrality & linear social welfare.** NMB, CEAC, EVPI, and EVPPI assume a risk-neutral payer maximizing expected incremental health minus opportunity cost at constant shadow price $\lambda$ (constant marginal value of health across budget shares). Large-budget technologies that displace marginal healthcare above $\lambda$ require an explicit budget-impact or shadow-price adjustment.
4. **Joint prior validity (copula specification).** Marginal distributions alone do *not* identify EVPI or EVPPI when parameters are correlated (e.g., correlated drug prices or linked hazard ratios). Under a Gaussian copula, tail dependence equals zero; if extreme simultaneous adverse events drive decision regret, check sensitivity to higher correlation or alternative joint parameterizations.
5. **SOB (2014) regression identification & correlation attribution.**
   - *Conditional expectation span:* $\hat{g}_d(\boldsymbol{\theta}_I)$ must approximate the true conditional expectation $\mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_I]$ without severe misspecification or overfitting.
   - *Non-additivity under correlated inputs:* Because $\mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_I]$ conditions on $\boldsymbol{\theta}_I$ while integrating out $\boldsymbol{\theta}_{-I}$ **conditional on $\boldsymbol{\theta}_I$**, correlated parameters share overlapping information. Consequently, individual/grouped EVPPIs do **not** sum to total EVPI (and can even exceed the sum of marginals when parameters interact or offset).
   - *No causal claim:* EVPPI measures the *informational value* of learning $\boldsymbol{\theta}_I$ under the specified joint prior—not a causal treatment effect.

---

## 4. Common Pitfalls & How `markovcea-rs` Prevents Them

| # | Common Pitfall in Applied HTA / PhD Code | Consequence | How `markovcea-rs` Prevents It |
| :--- | :--- | :--- | :--- |
| 1 | **Naive rate-to-probability conversion** $p_{ij} = 1 - e^{-h_{ij}\Delta t}$ independently per destination | Row sums exceed 1 under competing risks; survival probability is biased downward. | `CompetingRiskHazards` uses exact single-jump embedding via `expm1_div`, guaranteeing exact row sums of `1.0`. |
| 2 | **Applying half-cycle correction to impulse transition tolls** | Halves acute event costs occurring at $t=0$ or final-cycle deaths, biasing ICERs. | `cohort.rs` excludes `transition_costs`, `transition_utilities`, and `initial_costs` from half-cycle/Simpson quadrature weights. |
| 3 | **Catastrophic cancellation in EVPI** ($\frac{1}{N}\sum \max_d \text{NMB}_d - \max_d \overline{\text{NMB}}_d$) | Produces negative EVPIs or digit loss when costs are `$200,000+` and EVPI is `~$100`. | `compute_evpi` averages the non-negative opportunity loss $L_{n,d^*} = \max_j \text{NMB}_{n,j} - \text{NMB}_{n,d^*} \ge 0$ using parallel Welford accumulators. |
| 4 | **Confusing CEAC with CEAF** (picking the strategy with highest win probability instead of highest $\mathbb{E}[\text{NMB}]$) | With skewed payoffs and $\ge 3$ strategies, the highest-CEAC option can be suboptimal in expectation (Barton et al. 2008). | `CeacCeafPoint` returns `optimal_strategy` ($\arg\max_d \mathbb{E}[\text{NMB}_d]$) separately from `ceac_probs` and sets `ceaf_prob = ceac_probs[optimal_strategy]`. |
| 5 | **EVPPI overfitting / optimism bias** on small $N$ or pure noise parameters | Unpenalized high-degree polynomials or unregularized splines yield spurious positive EVPPI when true $\text{EVPPI}^* = 0$. | `EvppiMethod::GamSpline` uses Wood (2017) automatic GCV penalization, and `EvppiConfig::cv_folds` computes out-of-sample $K$-fold CV EVPPI to flag optimism immediately. |
| 6 | **Omitting extended dominance checks** | Reports misleading ICERs against a strategy dominated by a convex combination of two neighbors (e.g., `Monotherapy` in our baseline Table 3). | `compute_frontier` runs both strict-dominance and Andrew's lower convex hull checks, labeling every row with `DominanceStatus`. |
| 7 | **Omitting CRN in first-order microsimulation** | Inflates incremental variance by 4x–8x, slashing statistical power and wasting compute. | `MicrosimConfig::new` enables `use_crn: true` by default with deterministic per-patient `SplitMix64` substreams. |
| 8 | **Reporting raw ICER confidence intervals when $\Delta E$ crosses zero** | Ratio estimator loses finite moments; CIs flip sign across NE/NW/SW/SE quadrants (Fieller pathology). | Use `compute_nmb` (INMB linear in $\Delta E, \Delta C$), `classify_quadrant`, and `compute_ceac_ceaf` instead of symmetric ICER Wald CIs. |

---

## 5. Diagnostic Interpretation Guide

### 5.1 Field-by-Field Reference

| Output Field | Formula / Range | How to Read It |
| :--- | :--- | :--- |
| `IcerRow.status` | `Undominated`, `StrictlyDominated`, `ExtendedlyDominated` | Only `Undominated` strategies belong on the efficiency frontier; `icer` is `Some(...)` exclusively for non-baseline frontier strategies. |
| `CeacCeafPoint.ceaf_prob` | $\text{CEAC}_{d^*(\lambda)}(\lambda) \in [0, 1]$ | Probability that the *expected-NMB-optimal* strategy $d^*(\lambda)$ is indeed optimal. Always $\sum_d \text{CEAC}_d(\lambda) = 1$. Low CEAF ($< 0.80$) signals meaningful decision uncertainty. |
| `EvpiPoint.evpi`, `mcse` | $\ge 0$, `s_L / sqrt(N)` | Upper bound on per-patient value of new evidence. Check that `mcse / evpi` is small (typically `< 5%`); if not, increase PSA draws $N$. |
| `EvppiPoint.evppi_to_evpi_ratio` | $\text{EVPPI} / \text{EVPI} \in [0, 1]$ | Fraction of total decision uncertainty attributable to $\boldsymbol{\theta}_I$. Values near `1.0` identify a single dominant research bottleneck. |
| `EvppiPoint.standard_error` | SOB (2014, §2.4) conditional parametric bootstrap SE | Measures **metamodel estimation variance given the observed PSA sample $\boldsymbol{\theta}_I$** (`Var[EVPPI_hat | Theta_I]`). See the caveat in §5.3 below! |
| `EvppiPoint.cv_evppi` | Out-of-sample $K$-fold CV EVPPI | Compare against in-sample `evppi`. If `evppi >> cv_evppi`, the metamodel is overfitting; increase GCV penalty or $N$, or lower polynomial degree. |
| `EvppiRegressionDiagnostics.r_squared` / `adj_r_squared` | $1 - \text{RSS}/\text{TSS}$ | Share of incremental NMB variance explained by $\boldsymbol{\theta}_I$. Low $R^2$ does *not* imply a bad fit if $\boldsymbol{\theta}_I$ truly accounts for little NMB variance (check `evppi ≈ 0` and `cv_evppi ≈ 0`). |
| `EvppiRegressionDiagnostics.edf`, `residual_df` | $\operatorname{tr}(\mathbf{H})$, $N - \text{edf}$ | Effective degrees of freedom consumed by the smoother. Healthy fits satisfy `edf << N` (e.g., `2.4–10.7` when $N = 20{,}000$). |
| `EvppiRegressionDiagnostics.gcv_score`, `selected_penalties` | $N \cdot \text{RSS} / (N - \text{edf})^2$ | Lower GCV indicates better out-of-sample MSE trade-off. Very large selected penalties shrink smooths toward linear/constant (`edf -> 1–2`), preventing spurious EVPPI on null inputs. |
| `IncrementalMcse.mcse_delta_cost`, `cov_delta_cost_qaly` | Paired CRN SE & covariance | Feed both plus `mcse_delta_qaly` into the exact INMB variance formula in §2.4. |

### 5.2 Choosing the Right EVPPI Metamodel

| Focal Dimension $p = \|\boldsymbol{\theta}_I\|$ | Recommended `EvppiMethod` | Typical PSA Size $N$ | Rationale |
| :---: | :--- | :---: | :--- |
| $p = 1$ | `GamSpline { n_knots: 8..10, auto_gcv: true, include_interactions: false }` (or `Polynomial { degree: 3 }`) | $N \ge 1{,}000$ | Fast, exact Wood GCV penalty shrinks noise covariates toward zero (`$0.03` vs `$0.13` at $N=4{,}000$). |
| $p \in \{2, 3\}$ | `GamSpline { n_knots: 8..10, auto_gcv: true, include_interactions: true }` | $N \ge 5{,}000$ | Captures nonlinear main effects plus pairwise tensor-product interactions without curse of dimensionality. |
| $p \ge 3$ (non-additive / simplex) | `GaussianProcess { n_inducing: 80..250, length_scale: None, nugget: None }` | $N \ge 5{,}000$ | Handles arbitrary higher-order interactions via inducing-point SoR RBF kernel. |

### 5.3 Verified Empirical & Monte Carlo Results (`examples/phd_replication.rs`)

#### Study 1A — Exact Gaussian-DGP VoI Monte Carlo ($\lambda = \$100{,}000$/QALY, $R = 200$ reps/$N$)

Ground truths: $\text{EVPI}^* = \$1{,}333.81$, $\text{EVPPI}^*(\theta_0) = \$956.68$, $\text{EVPPI}^*(\theta_2 = \text{noise}) = \$0.00$.

| $N$ | Estimator | Bias (\$) | RMSE (\$) | 95% Cov. | Mean SE (\$) | 5-Fold CV (\$) | Null Mean $\theta_2$ (\$) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | Exact EVPI | -9.67 | 144.42 | 0.950 | 150.37 | — | — |
| 250 | EVPPI Poly (deg 3) | -6.96 | 145.81 | 0.840 | 100.61 | 950.11 | 8.97 |
| 250 | EVPPI GAM auto-GCV | -4.51 | 145.86 | 0.825 | 97.17 | 952.81 | 3.65 |
| 1,000 | Exact EVPI | -5.67 | 79.83 | 0.925 | 75.70 | — | — |
| 1,000 | EVPPI Poly (deg 3) | -3.93 | 79.78 | 0.825 | 51.13 | 952.88 | 1.14 |
| 1,000 | EVPPI GAM auto-GCV | -3.16 | 78.14 | 0.785 | 49.34 | 953.88 | 0.41 |
| 4,000 | Exact EVPI | +2.06 | 37.14 | 0.965 | 38.01 | — | — |
| 4,000 | EVPPI Poly (deg 3) | +1.45 | 37.51 | 0.795 | 25.15 | 958.20 | 0.13 |
| 4,000 | EVPPI GAM auto-GCV | +1.18 | 37.12 | 0.820 | 24.71 | 957.88 | 0.03 |

> **Critical PhD Econometrics Takeaway (Why Conditional Bootstrap SE Coverage Is `0.785–0.840`):**
> Exact EVPI's MCSE tracks unconditional RMSE closely (`150.37` vs `144.42`, `75.70` vs `79.83`, `38.01` vs `37.14`), delivering nominal `0.925–0.965` 95% CI coverage. By contrast, Strong, Oakley & Brennan's (2014, §2.4) parametric coefficient bootstrap (`bootstrap_se_poly` in `crates/markovcea-core/src/voi.rs`) conditions on the observed PSA sample $\boldsymbol{\theta}_I$ and resamples only the regression coefficients $\boldsymbol{\beta}^{(b)} \sim \mathcal{N}(\hat{\boldsymbol{\beta}}, \widehat{\operatorname{Var}}(\hat{\boldsymbol{\beta}} \mid \boldsymbol{\theta}_I))$. By the law of total variance,
> $$\operatorname{Var}(\widehat{\text{EVPPI}}) = \underbrace{\mathbb{E}\big[\operatorname{Var}(\widehat{\text{EVPPI}} \mid \boldsymbol{\theta}_I)\big]}_{\text{captured by SOB bootstrap SE}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[\widehat{\text{EVPPI}} \mid \boldsymbol{\theta}_I]\big)}_{\text{outer design-point sampling variance}},$$
> so the conditional bootstrap SE is ~`0.65–0.70x` of the unconditional RMSE (`$25.15` vs `$37.51` at $N=4{,}000$), explaining the `0.785–0.840` unconditional coverage even while point estimation is unbiased (`+$1.18` bias at $N=4{,}000$). Treat the SOB bootstrap SE as a *lower bound* on total Monte Carlo uncertainty for EVPPI, and pair it with a large $N$ or outer-loop resampling when publishing tight CIs.
>
> **Null Optimism Shrinkage:** Auto-GCV penalization cuts finite-sample upward bias on pure noise $\theta_2$ by **59%–77%** relative to unpenalized degree-3 polynomial QR (`3.65` vs `8.97` at $N=250$; `0.03` vs `0.13` at $N=4{,}000$).

#### Study 1B — Microsimulation Finite-Sample Size ($\alpha = 0.05$) & Power (CRN vs. Independent, $R = 200$ reps/cell)

- **Null calibration ($\delta = \$0$):** CRN empirical size is `0.035` ($M=200$), `0.030` ($M=500$), and `0.060` ($M=2{,}000$), with 95% CI coverage `0.965 / 0.970 / 0.940` and `mean_mcse` closely matching `RMSE` (`11,947.5` vs `11,308.2` at $M=200$; `3,740.5` vs `3,963.3` at $M=2{,}000$).
- **Variance reduction from CRN:** Across all 12 cells ($\delta \in \{0, 2{,}500, 5{,}000, 10{,}000\}$, $M \in \{200, 500, 2{,}000\}$), CRN achieves a **4.36x–8.12x Variance Reduction Factor** ($\text{RMSE}_{\text{Indep}}^2 / \text{RMSE}_{\text{CRN}}^2$).
- **Power gain ($\delta = \$10{,}000$, $M = 2{,}000$):** CRN reaches **0.760 power** vs. only **0.220** using independent patient streams (a **3.45x** jump in power at identical CPU budget).

#### Part II — Empirical U.S. Oncology Markov CEA & 35% CMS Price-Negotiation Counterfactual

Calibrated to CDC NCHS USALEEP ($e_0 = 78.7756$ yr), CMS Medicaid SDUD 2026 Q1–Q2 (annualized SoC = `$3,098.55`, drug CV = `0.35`), and CMS Medicare SNF/HRRP FY 2024 (acute toll = `$18,043.09`, progressed annual = `$20,749.55`).

- **Quadrature sensitivity audit (deterministic Combo vs. Targeted ICER):**
  - `None` (Left-Riemann): `$70,516.79/QALY` (`+$4,268.45` upward bias vs. Simpson)
  - `HalfCycle`: `$66,480.33/QALY`
  - `LifeTable`: `$66,412.82/QALY`
  - `Simpson` (1/3 + 3/8): `$66,248.34/QALY`
  All three higher-order corrections agree within `< 0.35%`.
- **Policy counterfactual (35% discount on Combination Regimen, $N = 20{,}000$ correlated PSA draws, 10-yr discounted pop = `219,653` patients):**
  - Baseline: Frontier `[SoC, Targeted, Combo]`, `Monotherapy (Gen-1)` is **extendedly dominated**. Combo ICER vs. Targeted = **`$66,552.08/QALY`**. At $\lambda = \$100\text{k}$: `CEAF = 0.759`, `EVPI = $5,680.14` (`MCSE $101.79`), 10-yr Pop EVPI = **`$1,247.66M`**.
  - 35% Combo discount: `Targeted Therapy` also becomes **extendedly dominated**! Combo ICER vs. SoC falls to **`$30,217.79/QALY`**. `CEAF` surges from `0.759` to **`0.986`**, `EVPI` collapses by **97.4%** (`$5,680.14 -> $145.49`), and 10-yr Pop EVPI falls from `$1,247.66M` to **`$31.96M`**.
- **Research prioritization (Grouped SOB 2014 EVPPI at $\lambda = \$100\text{k}$):**
  - **Drug Pricing (`[2, 3]`, GAM auto-GCV int.):** `$4,825.91` (`SE $65.69`, 5-fold CV `$4,825.59`, **85.0%** of EVPI, 10-yr Pop **`$1,060.02M`**, $R^2 = 0.483$, $\text{EDF} = 5.1$).
  - **Clinical Efficacy (`[0, 1]`, GAM auto-GCV int.):** `$246.14` (`SE $35.69`, 5-fold CV `$248.69`, **4.3%** of EVPI, 10-yr Pop **`$54.06M`**, $R^2 = 0.168$, $\text{EDF} = 6.3$).
  - **Health Utilities (`[5, 6]`), Baseline Transition Simplex (`[7, 8, 9]`, GP SoR $M=80$), Acute Event Toll (`[4]`):** all **`$0.00`** (`0.0%` share). Resolving drug-price uncertainty dominates the entire research agenda.

---

## 6. Migrating Existing Stata, R, and Python Replication Code

All three wrappers require **zero Rust FFI crates** and invoke the compiled `markovcea` binary (`cargo build --release`) via temporary RFC-4180 CSV/JSON files at full IEEE-754 double precision.

### 6.1 Migrating from R (`dampack` / `heemod` / `voi` / `mgcv`)

**Before (pure R):**
```r
library(dampack)
icers <- calculate_icers(cost = colMeans(C), effect = colMeans(E), strategies = names_d)
ceac  <- ceac(wtp = wtp_grid, psa = psa_obj)
evpi  <- calc_evpi(wtp = wtp_grid, psa = psa_obj)
# Plus separate mgcv::gam() + voi::evppi() loop per WTP threshold
```

**After ([`wrappers/r/markovcea.R`](../wrappers/r/markovcea.R) — `data.table` required, `jsonlite` optional):**
```r
source("wrappers/r/markovcea.R")

res <- markovcea_estimate(
  costs  = C,               # N x D numeric matrix or data.frame
  qalys  = E,               # N x D numeric matrix or data.frame
  params = Theta,           # N x P numeric matrix or data.frame
  wtp    = c(0, 50000, 100000, 150000, 200000)
)
res$frontier    # data.frame: expected_cost, expected_qaly, status, icer, comparator
res$ceac_long   # tidy data.frame ready for ggplot2
res$evpi        # exact opportunity-loss EVPI and MCSE by WTP
res$evppi       # SOB (2014) GAM auto-GCV & degree-3 polynomial EVPPI + diagnostics
```

Measured parity (`benchmarks/results.json`, `m5`, 5,000 matched draws): deterministic cohort max rel diff `5.31e-15`, CEAC max abs diff `0.00e+00`, EVPI max rel diff `4.55e-14`, EVPPI max rel diff `6.06e-13`; scale speedup **3.37x** vs. R 4.6.2 (**10.81x** on `ceac_evpi`).

### 6.2 Migrating from Python (NumPy / SciPy / pandas PSA Scripts)

**Before (pure Python):**
```python
nmb = wtp[:, None, None] * qalys[None, :, :] - costs[None, :, :]
opt = np.argmax(nmb.mean(axis=1), axis=1)
evpi = np.mean(nmb.max(axis=2) - nmb[np.arange(len(wtp)), :, opt], axis=1)
# Plus custom polynomial/spline regression loops for EVPPI
```

**After ([`wrappers/python/markovcea_py.py`](../wrappers/python/markovcea_py.py) — stdlib + NumPy only):**
```python
from wrappers.python.markovcea_py import estimate_psa

res = estimate_psa(
    costs,
    qalys,
    params,
    wtp=[0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0],
    strategy_names=["SoC", "Mono", "Targeted", "Combo"],
    param_names=["hr_targeted", "hr_combo", "cost_targeted", "cost_combo"],
)
print(res.icer, res.ceaf_prob, res.evpi, res.evppi_gam)
```

Measured parity (`ms5`, 5,000 matched draws): deterministic cohort max rel diff `5.70e-15`, CEAC max abs diff `1.11e-16`, EVPI max rel diff `4.63e-16`, EVPPI max rel diff `2.36e-13`; scale speedup **1.40x** overall (**7.13x** on `ceac_evpi`).

### 6.3 Migrating from Stata (`.do` / Mata PSA Workflows)

**Before (manual Stata loop):**
```stata
foreach w of numlist 0 50000 100000 150000 200000 {
    forvalues d = 0/3 {
        gen double nmb_`d' = `w' * q_`d' - c_`d'
    }
    * manual rowmax / collapse / regress loop for CEAC, EVPI, EVPPI
}
```

**After ([`wrappers/stata/markovcea.ado`](../wrappers/stata/markovcea.ado) — base Stata 15+ & Mata, zero SSC packages):**
```stata
adopath ++ "wrappers/stata"

markovcea, costs(c_0 c_1 c_2 c_3) qalys(q_0 q_1 q_2 q_3) ///
    params(hr_targ hr_combo c_targ c_combo) ///
    wtp(0 50000 100000 150000 200000)

display "EVPI@100k=" %9.2f e(evpi_ref) "  CEAF@100k=" %5.3f e(ceaf_ref) ///
        "  EVPPI_GAM=" %9.2f e(evppi_gam_ref)
matlist e(frontier)
matlist e(evpi)
```

Measured parity (`mm4`, 5,000 matched draws): deterministic cohort max rel diff `7.33e-15`, CEAC max abs diff `1.11e-16`, EVPI max rel diff `4.55e-14`, EVPPI max rel diff `3.65e-12`; scale speedup **5.88x** overall vs. StataNow 19.5 SE (**24.25x** on `ceac_evpi`).

### 6.4 Direct Rust API Migration (`markovcea-core`)

For maximum performance (full end-to-end PSA + CRN microsimulation with zero CSV serialization overhead), port your model directly into `MarkovModel`, `PsaConfig`, and `run_psa_in_place`—see `run_oncology_psa` in [`examples/phd_replication.rs`](../examples/phd_replication.rs) for a complete, zero-allocation template.

### 6.5 Matched-Draw Migration Parity Checklist

Before retiring legacy Stata/R/Python code, export one fixed PSA matrix `(C, E, Theta)` at full IEEE-754 precision (`%.17g`) and verify:

1. **Cohort expected costs & QALYs:** $|\Delta| / \max(1, |\text{ref}|) < 10^{-10}$ (confirm identical `CycleCorrection` and `DiscountMethod`, and verify transition tolls are *not* half-cycle-corrected).
2. **Frontier dominance labels & ICERs:** Identical `Undominated` / `StrictlyDominated` / `ExtendedlyDominated` sets and ICERs within `1e-9` rel.
3. **CEAC / CEAF probabilities:** Exact match within `1e-9` abs (same lowest-index tie-breaking as NumPy `argmax` / R `which.max`).
4. **Exact EVPI & MCSE:** Match within `1e-9` rel.
5. **EVPPI & diagnostics ($R^2$, adj. $R^2$, EDF, GCV):** Match within `1e-9` rel (note small `~1e-12` sensitivity in adaptive GCV smoothing from differing floating-point reduction orders).

Run `python3 benchmarks/compare_parity.py` to execute this full parity suite automatically.

---

## 7. Reproducing the Study & Academic References

```bash
# Run the complete PhD Monte Carlo + empirical replication study and print 4 LaTeX tables
cargo run --release --example phd_replication

# Run all local CI verification gates (zero workflows, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```

### References

1. **Barton, G. R., Briggs, A. H., & Fenwick, E. A. L. (2008).** Optimal cost-effectiveness decisions: The role of the CEAC, CEAF, and EVPI. *Value in Health*, 11(5), 886–897.
2. **Briggs, A., Claxton, K., & Sculpher, M. (2006).** *Decision Modelling for Health Economic Evaluation.* Oxford University Press.
3. **Cario, M. C., & Nelson, B. L. (1997).** Modeling and generating random vectors with arbitrary marginal distributions and correlation matrix. Technical Report, Northwestern University.
4. **Claxton, K. (1999).** The irrelevance of inference: A decision-making approach to the stochastic evaluation of health care technologies. *Journal of Health Economics*, 18(3), 341–364.
5. **Elbasha, E. H., & Chhatwal, J. (2016).** Theoretical foundations and practical applications of within-cycle correction methods. *Medical Decision Making*, 36(1), 115–131.
6. **Fenwick, E., Claxton, K., & Sculpher, M. (2001).** Representing uncertainty: The role of cost-effectiveness acceptability curves. *Health Economics*, 10(8), 779–787.
7. **Higham, N. J. (2005).** The scaling and squaring method for the matrix exponential revisited. *SIAM Journal on Matrix Analysis and Applications*, 26(4), 1179–1193.
8. **Karlsson, G., & Johannesson, M. (1996).** The decision rules of cost-effectiveness analysis. *PharmacoEconomics*, 9(2), 113–120.
9. **Sonnenberg, F. A., & Beck, J. R. (1993).** Markov models in medical decision making: A practical guide. *Medical Decision Making*, 13(4), 322–338.
10. **Stinnett, A. A., & Mullahy, J. (1998).** Net health benefits: A new framework for the analysis of uncertainty in cost-effectiveness analysis. *Medical Decision Making*, 18(2 Suppl), S68–S80.
11. **Strong, M., Oakley, J. E., & Brennan, A. (2014).** Estimating multiparameter partial expected value of perfect information from a probabilistic sensitivity analysis sample: A nonparametric regression approach. *Medical Decision Making*, 34(3), 311–326.
12. **Wood, S. N. (2017).** *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman & Hall/CRC.
13. **Arias, E., Escobedo, L. A., Kennedy, J., Fu, C., & Cisewski, J. (2018).** U.S. Small-area Life Expectancy Estimates Project: Methodology and Results Summary. *Vital and Health Statistics*, Series 2, No. 181. NCHS/CDC.
