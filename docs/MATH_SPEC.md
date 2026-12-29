# Mathematical Specification: `markovcea-rs`

**Health Economic Evaluation: Time-Varying Markov Cohort & Patient-Level Microsimulation CEA, 100k-Draw Correlated PSA, CEAC/CEAF, and EVPI/EVPPI in Pure Base Rust**

---

## 1. Notation, Conventions, and Numerical Standards

### 1.1 Fundamental Objects and Dimensions

| Symbol | Dimension / Domain | Definition |
|---|---|---|
| $\mathcal{S} = \{0, 1, \dots, S-1\}$ | $S \ge 2$ | Discrete mutually exclusive health states (with absorbing death state index $s_{\text{dead}} \in \mathcal{S}$, optional) |
| $\mathcal{D} = \{0, 1, \dots, D-1\}$ | $D \ge 1$ | Competing healthcare decision strategies / interventions |
| $T$ | $T \in \mathbb{Z}_{\ge 1}$ | Time horizon in discrete cycles |
| $\Delta t$ | $\Delta t \in \mathbb{R}_{>0}$ | Cycle length in years (e.g., $\Delta t = 1.0$ annual, $\Delta t = 1/12$ monthly) |
| $a_0$ | $a_0 \in \mathbb{R}_{\ge 0}$ | Baseline cohort age in years; age at start of cycle $t$ is $a_t = a_0 + t \Delta t$ |
| $\mathbf{s}_t^{(d)}$ | $\mathbb{R}^{S}$ ($\Delta^{S-1}$) | State-occupancy probability vector at time $t \Delta t$ under strategy $d$; $\mathbf{s}_t^{(d)} \ge \mathbf{0}$, $\mathbf{1}^\top \mathbf{s}_t^{(d)} = 1$ |
| $\mathbf{P}_d(t)$ | $[0,1]^{S \times S}$ | Row-stochastic transition probability matrix over cycle $[t\Delta t, (t+1)\Delta t)$ under strategy $d$; $\mathbf{P}_d(t)\mathbf{1} = \mathbf{1}$ |
| $\mathbf{Q}_d(t)$ | $\mathbb{R}^{S \times S}$ | Continuous-time transition intensity (generator) matrix; $Q_{ij} \ge 0$ for $i \neq j$, $Q_{ii} = -\sum_{j \neq i} Q_{ij}$ |
| $\mathbf{c}_{d,t}, \mathbf{u}_{d,t}$ | $\mathbb{R}^{S}$ | Annualized state cost rate (currency/yr) and health utility rate (QALYs/yr) in cycle $t$ under strategy $d$ |
| $\mathbf{R}_{d,t}^{C}, \mathbf{R}_{d,t}^{E}$ | $\mathbb{R}^{S \times S}$ | One-time transition toll cost and transition disutility/payoff incurred upon moving $i \to j$ during cycle $t$ |
| $r_c, r_e$ | $\mathbb{R}_{\ge 0}$ | Annual effective discount rates for costs and health outcomes (e.g., $0.03$ per ICER / Second Panel on CEA) |
| $\delta_c, \delta_e$ | $\mathbb{R}_{\ge 0}$ | Continuous instantaneous discount rates, $\delta_x = \ln(1 + r_x)$ for $x \in \{c, e\}$ |
| $M$ | $M \in \mathbb{Z}_{\ge 1}$ | Number of simulated patients in first-order microsimulation (benchmark: $M = 50{,}000$) |
| $N$ | $N \in \mathbb{Z}_{\ge 1}$ | Number of second-order Probabilistic Sensitivity Analysis (PSA) parameter draws (benchmark: $N = 100{,}000$) |
| $\boldsymbol{\theta}^{(n)}$ | $\mathbb{R}^{P}$ | $n$-th PSA parameter draw ($n = 1, \dots, N$); stacked as $\mathbf{\Theta} \in \mathbb{R}^{N \times P}$ |
| $\mathbf{C}, \mathbf{E}$ | $\mathbb{R}^{N \times D}$ | PSA expected discounted total cost and effectiveness (QALY) matrices across draws and strategies |
| $\Lambda = \{\lambda_1, \dots, \lambda_K\}$ | $\mathbb{R}_{\ge 0}^K$ | Grid of willingness-to-pay (WTP) thresholds (currency per QALY gained) |

Throughout this specification, vectors are column vectors unless transposed ($\mathbf{x}^\top$). Row-stochastic Markov updates follow the health-economics convention $\mathbf{s}_{t+1}^\top = \mathbf{s}_t^\top \mathbf{P}(t)$, equivalently $\mathbf{s}_{t+1} = \mathbf{P}(t)^\top \mathbf{s}_t$.

### 1.2 IEEE-754 `f64` Numerical Stability Standards

All arithmetic uses strict IEEE-754 double precision (`f64`, machine epsilon $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$):

1. **Compensated Summation (Neumaier 1974):** For $N = 100{,}000$ PSA averages, $M = 50{,}000$ microsimulation totals, and long-horizon cycle integrals, naive summation accumulates $\mathcal{O}(\sqrt{N}\varepsilon_{\text{mach}})$ rounding drift. We use Neumaier's improved Kahan–Babuška summation:
   $$t = s + x_i, \qquad c \leftarrow c + \begin{cases} (s - t) + x_i & \text{if } |s| \ge |x_i|, \\ (x_i - t) + s & \text{otherwise}, \end{cases} \qquad s \leftarrow t,$$
   returning $s + c$.
2. **Online Moments (Welford 1962 / Chan–Golub–LeVeque 1979):** Microsimulation and PSA means, variances, and pairwise covariances use Welford's one-pass recurrence (and parallel Chan merge across thread chunks) to avoid catastrophic cancellation in $\sum x_i^2 - N\bar{x}^2$:
   $$\bar{x}_n = \bar{x}_{n-1} + \frac{x_n - \bar{x}_{n-1}}{n}, \qquad M_{2,n} = M_{2,n-1} + (x_n - \bar{x}_{n-1})(x_n - \bar{x}_n),$$
   with unbiased sample variance $s^2 = M_{2,n} / (n - 1)$ (exact Bessel $n - 1$ DOF). Parallel merge of chunks $A$ and $B$ with counts $n_A, n_B$ and $\Delta = \bar{x}_B - \bar{x}_A$:
   $$n_{AB} = n_A + n_B, \quad \bar{x}_{AB} = \bar{x}_A + \Delta\frac{n_B}{n_{AB}}, \quad M_{2,AB} = M_{2,A} + M_{2,B} + \Delta^2 \frac{n_A n_B}{n_{AB}}.$$
3. **Removable Singularities:** Expressions of the form $(1 - e^{-x})/x$ (continuous discounting as $\delta \to 0$, competing-risk probability scaling as $H_i \to 0$) are evaluated via $-\text{expm1}(-x)/x$ for $|x| > 10^{-8}$ and via the Horner Taylor polynomial $1 - \frac{x}{2} + \frac{x^2}{6} - \frac{x^3}{24} + \frac{x^4}{120}$ for $|x| \le 10^{-8}$, guaranteeing $< 1\text{ ULP}$ error across $x \ge 0$.
4. **Log-Sum-Exp:** For stable log-scale normalization of weights $\mathbf{w}$:
   $$\text{lse}(\mathbf{w}) = w_{\max} + \ln\!\left(\sum_i \exp(w_i - w_{\max})\right), \qquad w_{\max} = \max_i w_i.$$
5. **Linear Solvers:** Dense non-symmetric systems use Gaussian elimination with scaled partial pivoting; symmetric positive-definite systems use Cholesky factorization $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ with explicit pivot positivity verification; regression systems for EVPPI use Householder QR (or column-pivoted QR for rank-deficient design matrices) rather than unregularized normal equations, preserving condition number $\kappa(\mathbf{\Phi})$ instead of $\kappa(\mathbf{\Phi})^2$.

---

## 2. Time-Varying Discrete-Time Markov Cohort State-Transition Model

### 2.1 State Recursion and Matrix Specification

Following Sonnenberg & Beck (1993) and Briggs, Claxton & Sculpher (2006, Ch. 2–3), a discrete-time time-inhomogeneous Markov cohort model tracks the state distribution vector $\mathbf{s}_t^{(d)} \in \Delta^{S-1}$ at discrete cycle boundaries $t = 0, 1, \dots, T$:

$$\mathbf{s}_{t+1}^{(d)\top} = \mathbf{s}_t^{(d)\top} \mathbf{P}_d(t), \qquad t = 0, 1, \dots, T-1,$$

giving the full Markov trace matrix $\mathbf{S}^{(d)} \in [0,1]^{(T+1) \times S}$ whose $(t, j)$ entry is $s_{t,j}^{(d)}$.

**Stochasticity invariants:** Every matrix $\mathbf{P}_d(t)$ must satisfy:
1. $P_{d,ij}(t) \in [0, 1]$ and finite for all $i, j \in \mathcal{S}$.
2. $\left|\sum_{j=0}^{S-1} P_{d,ij}(t) - 1\right| \le \tau_{\text{row}}$ (default tolerance $\tau_{\text{row}} = 10^{-12}$).
3. Absorbing states $k \in \mathcal{S}_{\text{abs}}$ satisfy $P_{d,kk}(t) = 1$ and $P_{d,kj}(t) = 0$ for $j \neq k$.

### 2.2 Continuous-Time Hazards, Competing Risks, and Treatment Effects

In clinical and health-economic models, transitions are frequently parameterized on the instantaneous hazard (rate) scale $h_{ij}(t) \ge 0$ (events per year) for $i \neq j$.

#### 2.2.1 Constant-Hazard Competing-Risk Embedding (Exact Single-Jump Formula)

Let $H_i(t) = \sum_{j \neq i} h_{ij}(t) \ge 0$ be the total exit hazard from state $i$ during cycle $t$ of length $\Delta t$. Assuming piecewise-constant cause-specific hazards over $[t\Delta t, (t+1)\Delta t)$ and at most one jump observed at cycle end (Briggs et al. 2006, Ch. 2; Miller & Homan 1994; Welton & Ades 2005):

$$P_{ij}(t) = \begin{cases} \exp\!\big(-H_i(t)\Delta t\big) & \text{if } j = i, \\[6pt] h_{ij}(t)\Delta t \cdot \dfrac{1 - \exp\!\big(-H_i(t)\Delta t\big)}{H_i(t)\Delta t} & \text{if } j \neq i. \end{cases}$$

When $H_i(t) = 0$, the removable singularity evaluates to $P_{ii}(t) = 1$ and $P_{ij}(t) = 0$ ($j \neq i$). By construction, $\sum_{j=0}^{S-1} P_{ij}(t) = 1$ identically for every row $i$.

#### 2.2.2 Multi-Step Continuous-Time Generator Matrix Exponential

When patients may experience multiple state transitions within a single cycle $\Delta t$ (e.g., progression followed by death within a 1-year cycle), the exact transition probability matrix is given by Kolmogorov's forward differential equation $\frac{d\mathbf{P}}{d\tau} = \mathbf{P}\mathbf{Q}(t)$, whose exact solution over constant-generator cycle $[t\Delta t, (t+1)\Delta t)$ is:

$$\mathbf{P}(t) = \exp\!\big(\mathbf{Q}(t)\Delta t\big), \qquad Q_{ij}(t) = h_{ij}(t)\ (i \neq j), \quad Q_{ii}(t) = -\sum_{j \neq i} h_{ij}(t).$$

We compute $\exp(\mathbf{A})$ via scaling-and-squaring with diagonal Padé approximant $[13/13]$ (Higham 2005):
1. Choose integer $m = \max\!\big(0, \lceil \log_2(\|\mathbf{A}\|_1 / \theta_{13}) \rceil\big)$ with $\theta_{13} = 5.371920351148152$.
2. Scale $\mathbf{B} = 2^{-m}\mathbf{A}$, compute $\mathbf{B}_2 = \mathbf{B}^2, \mathbf{B}_4 = \mathbf{B}_2^2, \mathbf{B}_6 = \mathbf{B}_2 \mathbf{B}_4$.
3. Form odd/even Padé polynomials $\mathbf{U} = \mathbf{B}\!\left[\mathbf{B}_6(b_{13}\mathbf{B}_6 + b_{11}\mathbf{B}_4 + b_9\mathbf{B}_2) + b_7\mathbf{B}_6 + b_5\mathbf{B}_4 + b_3\mathbf{B}_2 + b_1\mathbf{I}\right]$ and $\mathbf{V} = \mathbf{B}_6(b_{12}\mathbf{B}_6 + b_{10}\mathbf{B}_4 + b_8\mathbf{B}_2) + b_6\mathbf{B}_6 + b_4\mathbf{B}_4 + b_2\mathbf{B}_2 + b_0\mathbf{I}$.
4. Solve $(\mathbf{V} - \mathbf{U})\mathbf{R}_{13} = \mathbf{V} + \mathbf{U}$ via partial-pivoted LU.
5. Repeatedly square $\mathbf{P} = \mathbf{R}_{13}^{2^m}$.

If tiny negative entries ($>-10^{-14}$) appear from floating-point round-off, they are clamped to $0$ and rows renormalized only when the violation is within numerical tolerance; larger violations signal an invalid generator.

#### 2.2.3 Treatment Effect Modifiers

Relative treatment effects for strategy $d$ relative to baseline strategy $0$ are supported in three canonical parameterizations:
- **Hazard Ratio ($\text{HR} > 0$):** $h_{d,ij}(t) = \text{HR}_{d,ij} \cdot h_{0,ij}(t)$; equivalently on single-cause probability $p_0 \in (0, 1)$, $p_d = 1 - (1 - p_0)^{\text{HR}}$.
- **Odds Ratio ($\text{OR} > 0$):** $\text{logit}(p_d) = \text{logit}(p_0) + \ln(\text{OR})$, i.e., $p_d = \dfrac{\text{OR} \cdot p_0}{1 - p_0 + \text{OR} \cdot p_0}$.
- **Relative Risk ($\text{RR} > 0$):** $p_d = \text{RR} \cdot p_0$, validated strictly against $p_d \in [0, 1]$ (returning `MarkovceaError::InvalidProbability` if violated).

### 2.3 Age-Varying Background Mortality and CDC USALEEP Calibration

Cohort age progresses deterministically as $a_t = a_0 + t\Delta t$ (evaluated at cycle midpoint $a_t + \frac{1}{2}\Delta t$ or start $a_t$, configurable). Background all-cause mortality hazard $\mu_{\text{bg}}(a)$ is represented by either:

1. **Actuarial Life Table Lookup:** Given discrete age-specific annual death probabilities $\{(x_k, q_{x_k})\}_{k=0}^{L-1}$ with $q_{x_k} \in [0, 1)$, convert to instantaneous hazards $\mu_k = -\ln(1 - q_{x_k})$ (with upper-age cap $q_{\max} < 1$ or flat extrapolation above $x_{L-1}$), and log-linearly interpolate $\ln \mu_{\text{bg}}(a)$ for fractional ages $a \in [x_k, x_{k+1}]$.
2. **Gompertz–Makeham Law of Mortality:**
   $$\mu_{\text{bg}}(a) = \alpha + \beta e^{\gamma a}, \qquad \alpha \ge 0,\ \beta > 0,\ \gamma > 0.$$
   The exact survival probability from age $a_1$ to $a_2$ is:
   $$S(a_1, a_2) = \exp\!\left(-\int_{a_1}^{a_2} \mu_{\text{bg}}(u)\,du\right) = \exp\!\left(-\alpha(a_2 - a_1) - \frac{\beta}{\gamma}\left(e^{\gamma a_2} - e^{\gamma a_1}\right)\right).$$
   **CDC USALEEP Empirical Calibration:** The CDC NCHS U.S. Small-area Life Expectancy Estimates Project (`cdc_usaleep_real.csv`, 20,000 census tracts) provides empirical life expectancy at birth $e_0$ and its standard error $\text{SE}(e_0)$. Given Makeham baseline $\alpha$ and Gompertz aging slope $\gamma$ (typically $\gamma \approx 0.085\text{ yr}^{-1}$ for U.S. adult mortality), the scale parameter $\beta > 0$ matching target life expectancy $e_0^*$ solves the monotone decreasing scalar equation:
   $$f(\beta) = \int_0^{a_{\max}} \exp\!\left(-\alpha x - \frac{\beta}{\gamma}(e^{\gamma x} - 1)\right) dx - e_0^* = 0, \qquad a_{\max} = 120.$$
   Because $f'(\beta) = -\frac{1}{\gamma}\int_0^{a_{\max}} (e^{\gamma x} - 1) S(0, x; \beta)\,dx < 0$ everywhere, $f(\beta) = 0$ has a unique positive root on $(0, \infty)$, solved to $|\Delta \beta| / \beta < 10^{-13}$ using safeguarded Newton–Raphson (evaluated via composite Gauss–Legendre / Simpson quadrature on $[0, 120]$). Regional heterogeneity across USALEEP tracts directly informs PSA uncertainty on background mortality via $\ln \beta \sim \mathcal{N}(\mu_{\ln\beta}, \sigma_{\ln\beta}^2)$ or directly sampling $e_0 \sim \mathcal{N}(\hat{e}_0, \text{SE}(e_0)^2)$.

#### Combining Background and Disease-Specific Mortality

For each living state $i \neq s_{\text{dead}}$, total death hazard is combined on the hazard scale:
- **Additive excess hazard (default):** $\mu_{\text{tot}, i}(t) = \mu_{\text{bg}}(a_t) + \mu_{\text{dis}, i}(t)$.
- **Multiplicative standardized mortality ratio (SMR):** $\mu_{\text{tot}, i}(t) = \text{SMR}_i \cdot \mu_{\text{bg}}(a_t)$.

If a transition matrix $\mathbf{P}^{\text{base}}(t)$ is provided in probability form rather than hazard form, background mortality probability $q_{\text{bg}}(t) = 1 - \exp(-\mu_{\text{bg}}(a_t)\Delta t)$ is folded into absorbing state $s_{\text{dead}}$ using the independent competing-risk adjustment:
$$P_{i, s_{\text{dead}}}^{\text{adj}}(t) = 1 - \big(1 - P_{i, s_{\text{dead}}}^{\text{base}}(t)\big)\big(1 - q_{\text{bg}}(t)\big),$$
and all non-death transitions $j \neq s_{\text{dead}}$ are scaled proportionally by $\big(1 - q_{\text{bg}}(t)\big)$:
$$P_{ij}^{\text{adj}}(t) = P_{ij}^{\text{base}}(t)\big(1 - q_{\text{bg}}(t)\big), \qquad j \neq s_{\text{dead}},$$
guaranteeing $\sum_{j=0}^{S-1} P_{ij}^{\text{adj}}(t) = 1$ exactly and preserving conditional non-death transition ratios.

### 2.4 Payoff Accumulation, Cycle Integration Corrections, and Discounting

#### 2.4.1 Instantaneous State Reward Flow and Nodal Values

At cycle node $k \in \{0, 1, \dots, T\}$, let the undiscounted reward rate (per year) of the cohort be:
$$f_d^C(k) = \mathbf{s}_k^{(d)\top} \mathbf{c}_{d,k}, \qquad f_d^E(k) = \mathbf{s}_k^{(d)\top} \mathbf{u}_{d,k},$$
where for terminal node $k = T$ we use $\mathbf{c}_{d,T} = \mathbf{c}_{d,T-1}$ and $\mathbf{u}_{d,T} = \mathbf{u}_{d,T-1}$ if $T$-length payoff schedules are supplied (or explicit $(T+1)$-length schedules if provided).

#### 2.4.2 Discount Factors (Discrete vs. Continuous)

For any annual effective discount rate $r \ge 0$, define the continuous instantaneous discount rate $\delta = \ln(1 + r)$ (so $e^{-\delta \tau} = (1 + r)^{-\tau}$ identically at all real times $\tau \ge 0$). Let $v_x(\tau)$ denote the discount factor at time $\tau$:
- **Continuous discounting** (nodal evaluation at $\tau = k\Delta t$):
  $$v_x^{\text{cont}}(\tau) = e^{-\delta_x \tau} = (1 + r_x)^{-\tau}.$$
  For piecewise-constant within-cycle flow over $[k\Delta t, (k+1)\Delta t]$, the exact integrated continuous discount weight is:
  $$w_x^{\text{cont}}(k) = \int_{k\Delta t}^{(k+1)\Delta t} e^{-\delta_x \tau}\,d\tau = e^{-\delta_x k \Delta t}\,\Delta t \cdot \frac{-\text{expm1}(-\delta_x \Delta t)}{\delta_x \Delta t},$$
  reducing cleanly to $w_x^{\text{cont}}(k) = \Delta t$ when $\delta_x = 0$.
- **Discrete discounting** over cycle $k \in \{0, \dots, T-1\}$:
  - Start-of-cycle: $d_x^{\text{start}}(k) = (1 + r_x)^{-k\Delta t}$.
  - Mid-cycle: $d_x^{\text{mid}}(k) = (1 + r_x)^{-(k + 0.5)\Delta t}$.
  - End-of-cycle: $d_x^{\text{end}}(k) = (1 + r_x)^{-(k + 1)\Delta t}$.

#### 2.4.3 Cycle Integration Rules (None, Half-Cycle, Life-Table, Simpson's Rule)

We seek to approximate the continuous-time discounted reward integral:
$$V_d^x = \int_0^{T\Delta t} v_x(\tau)\,f_d^x(\tau)\,d\tau, \qquad x \in \{C, E\}.$$

Define the discounted nodal integrand values $g_k = v_x(k\Delta t)\,f_d^x(k)$ for $k = 0, 1, \dots, T$. Four integration rules are supported:

1. **No Cycle Correction (`None` / Left-Riemann):**
   - Discrete: $V_d^x = \Delta t \sum_{k=0}^{T-1} d_x(k)\,f_d^x(k)$ (error $\mathcal{O}(\Delta t)$).
   - Continuous piecewise-constant: $V_d^x = \sum_{k=0}^{T-1} w_x^{\text{cont}}(k)\,f_d^x(k)$.

2. **Half-Cycle Correction (`HalfCycle` / Trapezoidal Rule — Sonnenberg & Beck 1993):**
   Applying composite trapezoidal quadrature to $g_k$ on $t_k = k\Delta t$ ($k = 0, \dots, T$):
   $$V_{d,\text{HCC}}^x = \Delta t \left(\frac{1}{2} g_0 + \sum_{k=1}^{T-1} g_k + \frac{1}{2} g_T\right) = \Delta t \sum_{k=0}^{T} \omega_k^{\text{HCC}}\,g_k,$$
   with weights $\omega_0^{\text{HCC}} = \omega_T^{\text{HCC}} = \frac{1}{2}$ and $\omega_k^{\text{HCC}} = 1$ for $1 \le k \le T-1$. Error is $\mathcal{O}(\Delta t^2)$:
   $$\left|V_{d,\text{HCC}}^x - V_d^x\right| \le \frac{T \Delta t^3}{12} \max_{\tau \in [0, T\Delta t]} \left|g''(\tau)\right|.$$
   Note: When discrete start-of-cycle discounting is paired with standard Sonnenberg–Beck half-cycle correction, $g_k = (1 + r_x)^{-k\Delta t} f_d^x(k)$, which matches R `heemod`/`dampack` and Briggs et al. (2006) Ch. 2 exactly.

3. **Life-Table / Midpoint Cycle Correction (`LifeTable`):**
   Averages state occupancy over each cycle interval $[k, k+1]$ before applying the cycle payoff and cycle discount weight:
   $$V_{d,\text{LT}}^x = \sum_{k=0}^{T-1} w_x(k) \left(\frac{\mathbf{s}_k^{(d)} + \mathbf{s}_{k+1}^{(d)}}{2}\right)^\top \mathbf{r}_{d,k}^x,$$
   where $w_x(k) = \Delta t \cdot d_x(k)$ under discrete discounting or $w_x(k) = w_x^{\text{cont}}(k)$ under continuous discounting. When $\mathbf{r}_{d,k}^x$ is time-invariant and $r_x = 0$, Life-Table equals Half-Cycle identically.

4. **Simpson's Rule Cycle Correction (`Simpson` — Elbasha & Chhatwal 2016, MDM):**
   Composite Simpson's rule achieves fourth-order accuracy $\mathcal{O}(\Delta t^4)$ on smooth trajectories $g(\tau) = v_x(\tau) f_d^x(\tau)$:
   - **Case $T$ even ($T \ge 2$) — Composite Simpson's 1/3 Rule:**
     $$V_{d,\text{Simp}}^x = \frac{\Delta t}{3}\left(g_0 + 4\sum_{\substack{k=1 \\ k\text{ odd}}}^{T-1} g_k + 2\sum_{\substack{k=2 \\ k\text{ even}}}^{T-2} g_k + g_T\right),$$
     with error bound $\frac{T\Delta t^5}{180}\max_{\tau}|g^{(4)}(\tau)|$.
   - **Case $T$ odd ($T \ge 3$) — Composite Simpson's 1/3 on $[0, T-3]$ + Simpson's 3/8 on $[T-3, T]$:**
     $$V_{d,\text{Simp}}^x = \frac{\Delta t}{3}\left(g_0 + 4\sum_{\substack{k=1 \\ k\text{ odd}}}^{T-4} g_k + 2\sum_{\substack{k=2 \\ k\text{ even}}}^{T-5} g_k + g_{T-3}\right) + \frac{3\Delta t}{8}\left(g_{T-3} + 3 g_{T-2} + 3 g_{T-1} + g_T\right),$$
     (when $T = 3$, the first term is empty and only Simpson's 3/8 applies). This preserves global $\mathcal{O}(\Delta t^4)$ accuracy for every $T \ge 2$!
   - **Case $T = 1$:** falls back to trapezoidal rule $\frac{\Delta t}{2}(g_0 + g_1)$.

#### 2.4.4 One-Time Transition Tolls

Transition tolls $\mathbf{R}_{d,t}^{x} \in \mathbb{R}^{S \times S}$ (e.g., acute hospitalization cost upon moving from Chronic to Acute Event, or end-of-life cost upon entering Death) are discrete impulse events during cycle $t$, NOT time-integrated state flows, and therefore are NOT half-cycle-corrected:
$$V_{d,\text{trans}}^x = \sum_{t=0}^{T-1} d_x^{\text{trans}}(t) \sum_{i=0}^{S-1} \sum_{j=0}^{S-1} s_{t,i}^{(d)}\, P_{d,ij}(t)\, R_{d,t,ij}^x,$$
where $d_x^{\text{trans}}(t) = (1 + r_x)^{-(t + 0.5)\Delta t}$ (midpoint occurrence within cycle $t$, or start/end per `DiscountMethod`). Total cohort cost and effectiveness are:
$$C_d = V_d^C + V_{d,\text{trans}}^C + C_{d,\text{init}}, \qquad E_d = V_d^E + V_{d,\text{trans}}^E,$$
where $C_{d,\text{init}} = \mathbf{s}_0^{(d)\top} \mathbf{c}_{d,\text{init}}$ accounts for optional lump-sum entry costs at $t = 0$.

---

## 3. First-Order Patient-Level Microsimulation

### 3.1 Individual Trajectory Dynamics

To capture first-order (stochastic) uncertainty, patient heterogeneity, and optional history dependence (time-in-state / tunnel states), simulate $M$ independent individuals $m = 1, \dots, M$ across cycles $t = 0, \dots, T-1$:

1. **Initialization ($t = 0$):** Each patient $m$ has baseline covariates $(a_{m,0}, \eta_m)$ (initial age and individual risk multiplier $\eta_m > 0$, default $\eta_m = 1$), initial state $X_{m,0} \sim \text{Categorical}(\mathbf{s}_0)$, dwell-time counter $\tau_{m,0} = 0$, and event counter $e_{m,0} = 0$.
2. **State Transition ($t \to t+1$):** Given current state $i = X_{m,t}$, age $a_{m,t} = a_{m,0} + t\Delta t$, and dwell time $\tau_{m,t}$:
   - Obtain patient-specific transition row $\mathbf{p}_{m,t} = \mathbf{P}_{d,i,\cdot}(t, a_{m,t}, \tau_{m,t}, \eta_m) \in \Delta^{S-1}$.
   - Draw $U_{m,t} \sim \text{Uniform}(0, 1)$ and select next state via inverse-CDF:
     $$X_{m,t+1} = \min\left\{j \in \{0, \dots, S-1\} : \sum_{l=0}^j p_{m,t,l} > U_{m,t}\right\}$$
     (clamping the final index to $S-1$ to guard against floating-point sum $1 - \varepsilon_{\text{mach}}$).
   - Update dwell time: $\tau_{m,t+1} = \tau_{m,t} + 1$ if $X_{m,t+1} = X_{m,t}$ else $0$.
3. **Individual Payoffs:** Using the same cycle correction weights $\omega_k$ and discount factors $v_x(k\Delta t)$ as Section 2.4 (or exact discrete transition rewards upon jump $X_{m,t} \to X_{m,t+1}$):
   $$C_{m,d} = C_{d,\text{init}}(X_{m,0}) + \sum_{k=0}^{T} \omega_k^{\text{rule}} \Delta t \, v_c(k\Delta t)\, c_{d,k, X_{m,k}} + \sum_{t=0}^{T-1} d_c^{\text{trans}}(t)\, R_{d,t, X_{m,t}, X_{m,t+1}}^C,$$
   and analogously for $E_{m,d}$.

### 3.2 Common Random Numbers (CRN) and Parallel Determinism

To guarantee reproducibility across any thread count $W$ and minimize Monte Carlo variance of incremental contrasts $(\Delta C_m, \Delta E_m) = (C_{m,d} - C_{m,0}, E_{m,d} - E_{m,0})$:
- Each patient $m \in \{0, \dots, M-1\}$ is seeded deterministically via $\text{seed}_m = \text{SplitMix64}(\text{base\_seed} \oplus (m \cdot \texttt{0x9E3779B97F4A7C15}))$.
- Under **CRN enabled** (`use_crn = true`), strategy $d$ uses the exact same uniform sequence $\{U_{m,0}, \dots, U_{m,T-1}\}$ for patient $m$, inducing $\text{Cov}(C_{m,d}, C_{m,0}) > 0$ and sharply reducing $\text{Var}(\Delta C_m) = \text{Var}(C_{m,d}) + \text{Var}(C_{m,0}) - 2\text{Cov}(C_{m,d}, C_{m,0})$.

### 3.3 Exact Microsimulation Moments and Monte Carlo Standard Errors

Across $M \ge 2$ patients, using parallel Welford/Chan accumulation:

$$\bar{C}_d = \frac{1}{M}\sum_{m=1}^M C_{m,d}, \qquad s_{C,d}^2 = \frac{1}{M-1}\sum_{m=1}^M (C_{m,d} - \bar{C}_d)^2, \qquad \text{MCSE}(\bar{C}_d) = \frac{s_{C,d}}{\sqrt{M}},$$

and identically for $\bar{E}_d, s_{E,d}^2, \text{MCSE}(\bar{E}_d)$. For paired incremental differences $\Delta C_{m,d} = C_{m,d} - C_{m,0}$ and $\Delta E_{m,d} = E_{m,d} - E_{m,0}$ under CRN:

$$\text{MCSE}(\overline{\Delta C}_d) = \sqrt{\frac{1}{M(M-1)}\sum_{m=1}^M \big(\Delta C_{m,d} - \overline{\Delta C}_d\big)^2}.$$

**Cohort Equivalence Identity:** When all patients share identical baseline state distribution $\mathbf{s}_0$, identical age $a_0$, $\eta_m \equiv 1$, and memoryless transition matrices $\mathbf{P}_d(t)$, then $\mathbb{E}[C_{m,d}] = C_d^{\text{cohort}}$ and $\mathbb{E}[E_{m,d}] = E_d^{\text{cohort}}$ identically, so $|\bar{C}_d - C_d^{\text{cohort}}| = \mathcal{O}_p(M^{-1/2})$.

---

## 4. Parallel Correlated Probabilistic Sensitivity Analysis (PSA)

### 4.1 Marginal Parameter Distributions

Following Briggs, Claxton & Sculpher (2006, Ch. 4), each uncertain parameter $\theta_j$ ($j = 1, \dots, P$) is assigned a domain-appropriate parametric distribution:

| Distribution | Support | Parameters | Method-of-Moments from $(\mu, \sigma)$ | Domain Constraints |
|---|---|---|---|---|
| **Fixed** | $\{\mu\}$ | $\mu$ | — | $\mu$ finite |
| **Beta** | $(0, 1)$ | $\alpha > 0, \beta > 0$ | $\nu = \frac{\mu(1-\mu)}{\sigma^2} - 1,\ \alpha = \mu\nu,\ \beta = (1-\mu)\nu$ | $\mu \in (0,1),\ \sigma^2 < \mu(1-\mu)$ |
| **Gamma** | $(0, \infty)$ | shape $k > 0$, scale $s > 0$ | $k = \mu^2 / \sigma^2,\ s = \sigma^2 / \mu$ | $\mu > 0,\ \sigma > 0$ |
| **LogNormal** | $(0, \infty)$ | $\mu_{\log} \in \mathbb{R},\ \sigma_{\log} > 0$ | $\sigma_{\log}^2 = \ln(1 + \sigma^2/\mu^2),\ \mu_{\log} = \ln\mu - \frac{1}{2}\sigma_{\log}^2$ | $\mu > 0,\ \sigma > 0$ |
| **Normal** | $(-\infty, \infty)$ | $\mu \in \mathbb{R},\ \sigma > 0$ | Direct $(\mu, \sigma)$ | $\sigma > 0$ |
| **Uniform** | $[a, b]$ | $a < b$ | $a = \mu - \sqrt{3}\sigma,\ b = \mu + \sqrt{3}\sigma$ | $a < b$ |
| **Triangular** | $[a, b]$ | $a \le c \le b,\ a < b$ | Mode $c \in [a, b]$ | $a \le c \le b,\ a < b$ |
| **Dirichlet** (block of size $K \ge 2$) | $\Delta^{K-1}$ | $\boldsymbol{\alpha} = (\alpha_1, \dots, \alpha_K),\ \alpha_k > 0$ | From transition counts $n_k$: $\alpha_k = n_k + \alpha_0$ | $\alpha_k > 0\ \forall k$ |

### 4.2 High-Precision Inverse CDFs (Pure `std`, Zero External Crates)

Correlated Gaussian-copula sampling requires $F_j^{-1}(u)$ for every marginal distribution to near machine precision:

1. **Standard Normal CDF $\Phi(y)$ & Inverse CDF $\Phi^{-1}(u)$:**
   - $\Phi(y) = \frac{1}{2}\text{erfc}(-y / \sqrt{2})$, where $\text{erfc}(z)$ is implemented via Cody's (1969) Chebyshev rational approximation accurate to $\le 2 \times 10^{-16}$ across the entire `f64` range.
   - $\Phi^{-1}(u)$ uses Acklam's rational approximation (relative error $< 1.15 \times 10^{-9}$) followed by one Halley refinement step:
     $$e = \Phi(x) - u, \quad w = \frac{e}{\phi(x)}, \quad x \leftarrow x - \frac{w}{1 - \frac{1}{2} x w},$$
     achieving full IEEE-754 `f64` precision ($\approx 10^{-16}$) for $u \in [10^{-300}, 1 - 10^{-16}]$.
2. **Gamma Inverse CDF $F_{\text{Gamma}(k, s)}^{-1}(u)$:**
   - Regularized lower incomplete gamma $P(k, x) = \frac{1}{\Gamma(k)}\int_0^x t^{k-1}e^{-t}dt$ is computed via series expansion for $x < k + 1$ and modified Lentz continued fraction for $x \ge k + 1$ (with Lanczos $\ln\Gamma(k)$, $g = 7$, 9 coefficients, accuracy $< 10^{-15}$).
   - Initial guess via Wilson–Hilferty cube-root approximation $x_0 = k\left(1 - \frac{1}{9k} + \Phi^{-1}(u)\sqrt{\frac{1}{9k}}\right)^3$ (for $k > 1$) or small-$k$ power expansion $x_0 = (u \cdot \Gamma(k+1))^{1/k}$, followed by safeguarded Halley iterations on $P(k, x) - u = 0$ until $|\Delta x| \le 10^{-14} \max(1, x)$, then multiplied by scale $s$.
   - Independent Gamma draws (when uncorrelated) use Marsaglia & Tsang (2000) for $k \ge 1$ and the boost identity $G(k) = G(k+1) \cdot U^{1/k}$ for $0 < k < 1$.
3. **Beta Inverse CDF $F_{\text{Beta}(\alpha, \beta)}^{-1}(u)$:**
   - Regularized incomplete beta $I_x(\alpha, \beta)$ uses symmetry $I_x(\alpha, \beta) = 1 - I_{1-x}(\beta, \alpha)$ when $x > \frac{\alpha + 1}{\alpha + \beta + 2}$ combined with modified Lentz continued fraction (converges in $< 30$ iterations to $10^{-15}$).
   - Initial guess via Asymptotic Normal / Majumder–Bhattacharjee approximation (Press et al. 2007, Ch. 6.4), refined by safeguarded Halley/Newton steps on $I_x(\alpha, \beta) - u = 0$ with bracket maintenance $[x_{\text{lo}}, x_{\text{hi}}]$ until $|\Delta x| \le 10^{-14}$.
4. **Dirichlet Simplex Normalization:**
   - For a Dirichlet block of $K$ parameters $(\alpha_1, \dots, \alpha_K)$ occupying copula coordinates $(u_{j_1}, \dots, u_{j_K})$, compute $Y_k = F_{\text{Gamma}(\alpha_k, 1)}^{-1}(u_{j_k})$ and set $p_k = Y_k / \sum_{l=1}^K Y_l$.
   - When the within-block copula submatrix is $\mathbf{I}_K$, $(p_1, \dots, p_K) \sim \text{Dirichlet}(\alpha_1, \dots, \alpha_K)$ *exactly*, while off-block entries in $\mathbf{R}$ induce valid cross-block correlation with costs, utilities, or other transition rows without ever violating $\sum_k p_k = 1$ or $p_k \in (0, 1)$.

### 4.3 Cholesky-Correlated Gaussian Copula (NORTA)

Given symmetric positive-definite correlation matrix $\mathbf{R} \in \mathbb{R}^{P \times P}$ ($R_{ii} = 1$, $|R_{ij}| < 1$ for $i \neq j$):
- If the user specifies target **Spearman rank correlations** $\mathbf{R}_S$, convert to the exact Gaussian-copula latent Pearson correlation matrix (Cario & Nelson 1997):
  $$R_{ij}^{\text{Gauss}} = 2 \sin\!\left(\frac{\pi}{6} R_{S,ij}\right), \qquad i \neq j, \qquad R_{ii}^{\text{Gauss}} = 1.$$
- Compute lower-triangular Cholesky factor $\mathbf{L} \in \mathbb{R}^{P \times P}$ such that $\mathbf{L}\mathbf{L}^\top = \mathbf{R}^{\text{Gauss}}$:
  $$L_{ii} = \sqrt{R_{ii} - \sum_{k=0}^{i-1} L_{ik}^2}, \qquad L_{ji} = \frac{1}{L_{ii}}\left(R_{ji} - \sum_{k=0}^{i-1} L_{jk} L_{ik}\right) \quad (j > i).$$
  If $R_{ii} - \sum_{k=0}^{i-1} L_{ik}^2 \le 0$ at any pivot $i$, fail immediately with `MarkovceaError::NotPositiveDefinite`.
- For each PSA draw $n \in \{0, \dots, N-1\}$:
  1. Seed draw-local RNG from $(\text{base\_seed}, n)$ via SplitMix64 (ensuring thread-count invariance).
  2. Sample $\mathbf{z}^{(n)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_P)$ via Box–Muller / inverse-normal.
  3. Form correlated latent normals $\mathbf{y}^{(n)} = \mathbf{L}\mathbf{z}^{(n)} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}^{\text{Gauss}})$.
  4. Map to uniforms $u_j^{(n)} = \text{clamp}(\Phi(y_j^{(n)}), 10^{-15}, 1 - 10^{-15})$.
  5. Apply marginal inverse CDFs $\theta_j^{(n)} = F_j^{-1}(u_j^{(n)})$ and normalize any Dirichlet blocks.
  6. Evaluate the deterministic Markov cohort model across all $D$ strategies at $\boldsymbol{\theta}^{(n)}$, recording $C_{n,d} = C_d(\boldsymbol{\theta}^{(n)})$ and $E_{n,d} = E_d(\boldsymbol{\theta}^{(n)})$.

### 4.4 Multi-Core Execution via `std::thread::scope`

Draws $\{0, \dots, N-1\}$ are partitioned into contiguous slices of size $\lceil N / W \rceil$ across $W$ OS threads using Rust's `std::thread::scope` (zero external parallelism crates). Each worker writes exclusively to its disjoint mutable slice of $\mathbf{C}, \mathbf{E}, \mathbf{\Theta}$, requiring zero locks or atomics during the 100,000-draw loop.

---

## 5. Cost-Effectiveness Decision Analysis: ICER, Dominance, NMB, CEAC & CEAF

### 5.1 Expected Cost-Effectiveness Frontier, Dominance, and ICER

Given expected costs $\bar{C}_d$ and expected effectiveness $\bar{E}_d$ for strategies $d \in \{0, \dots, D-1\}$ (either from deterministic cohort evaluation or PSA expectations $\bar{C}_d = \frac{1}{N}\sum_{n=1}^N C_{n,d}$, $\bar{E}_d = \frac{1}{N}\sum_{n=1}^N E_{n,d}$):

1. **Ordering:** Sort strategies by ascending $\bar{E}_d$, breaking exact ties ($|\bar{E}_a - \bar{E}_b| \le 10^{-15}$) by ascending $\bar{C}_d$, and remaining ties by ascending strategy index. Let the sorted sequence be $\pi(0), \dots, \pi(D-1)$.
2. **Strict (Strong) Dominance Pass:** Strategy $j$ is **strictly dominated** if there exists another strategy $i$ with:
   $$\bar{E}_i \ge \bar{E}_j \quad \text{and} \quad \bar{C}_i \le \bar{C}_j, \qquad \text{with at least one strict inequality.}$$
   Equivalently, scan $\pi$ from right to left (or left to right tracking minimum cost at higher effectiveness): any strategy with $\bar{C}_{\pi(k)} \ge \min_{m > k} \bar{C}_{\pi(m)}$ (or equal $\bar{E}$ and higher $\bar{C}$) is strictly dominated. Keep only strictly undominated candidates $\{u_0, \dots, u_{r-1}\}$, which automatically satisfy $\bar{E}_{u_0} < \bar{E}_{u_1} < \dots < \bar{E}_{u_{r-1}}$ and $\bar{C}_{u_0} < \bar{C}_{u_1} < \dots < \bar{C}_{u_{r-1}}$!
3. **Extended (Weak) Dominance Pass (Lower Convex Hull — Karlsson & Johannesson 1996):**
   Maintain a stack $\mathcal{F}$ of frontier strategies (Andrew's monotone chain on $(\bar{E}, \bar{C})$). For each candidate $u \in \{u_0, \dots, u_{r-1}\}$:
   - While $|\mathcal{F}| \ge 2$, let $a = \mathcal{F}_{|\mathcal{F}|-2}$ and $b = \mathcal{F}_{|\mathcal{F}|-1}$. Strategy $b$ is **extendedly dominated** by a convex combination of $a$ and $u$ iff:
     $$\frac{\bar{C}_b - \bar{C}_a}{\bar{E}_b - \bar{E}_a} \ge \frac{\bar{C}_u - \bar{C}_b}{\bar{E}_u - \bar{E}_b} \iff (\bar{C}_b - \bar{C}_a)(\bar{E}_u - \bar{E}_b) \ge (\bar{C}_u - \bar{C}_b)(\bar{E}_b - \bar{E}_a).$$
     If so, pop $b$ and mark it `ExtendedlyDominated`.
   - Push $u$ onto $\mathcal{F}$.
4. **Incremental Cost-Effectiveness Ratios (ICERs):**
   For frontier strategies $\mathcal{F} = (f_0, f_1, \dots, f_{L-1})$:
   - $f_0$ is the baseline (lowest-cost, lowest-effectiveness) frontier strategy ($\text{ICER}_{f_0} = \text{None}$).
   - For $l = 1, \dots, L-1$:
     $$\Delta C_{f_l} = \bar{C}_{f_l} - \bar{C}_{f_{l-1}} > 0, \qquad \Delta E_{f_l} = \bar{E}_{f_l} - \bar{E}_{f_{l-1}} > 0, \qquad \text{ICER}_{f_l} = \frac{\Delta C_{f_l}}{\Delta E_{f_l}}.$$
   - By construction of the lower convex hull, $0 < \text{ICER}_{f_1} < \text{ICER}_{f_2} < \dots < \text{ICER}_{f_{L-1}}$ strictly!
   - Pairwise ICER against a fixed reference comparator $d_{\text{ref}}$ is also reported with explicit quadrant classification (NE, SE dominant, NW dominated, SW trade-off, or Degenerate when $\Delta E = 0$).

### 5.2 Net Monetary Benefit (NMB) and Net Health Benefit (NHB)

For each draw $n \in \{1, \dots, N\}$, strategy $d \in \{0, \dots, D-1\}$, and WTP threshold $\lambda \ge 0$ (Stinnett & Mullahy 1998):

$$\text{NMB}_{n,d}(\lambda) = \lambda E_{n,d} - C_{n,d}, \qquad \text{INMB}_{n,d}(\lambda) = \text{NMB}_{n,d}(\lambda) - \text{NMB}_{n,d_{\text{ref}}}(\lambda),$$

$$\text{NHB}_{n,d}(\lambda) = E_{n,d} - \frac{C_{n,d}}{\lambda} \quad (\lambda > 0).$$

Expected NMB is $\overline{\text{NMB}}_d(\lambda) = \lambda \bar{E}_d - \bar{C}_d$ (evaluated via compensated summation). Notice the exact duality with the efficiency frontier: strategy $f_l \in \mathcal{F}$ uniquely maximizes $\overline{\text{NMB}}_d(\lambda)$ on the open interval $\lambda \in (\text{ICER}_{f_l}, \text{ICER}_{f_{l+1}})$ (with $\text{ICER}_{f_0} \equiv 0$ and $\text{ICER}_{f_L} \equiv +\infty$).

### 5.3 Cost-Effectiveness Acceptability Curve (CEAC) and Frontier (CEAF)

Following Fenwick, Claxton & Sculpher (2001) and Barton, Briggs & Fenwick (2008):

1. **CEAC:** For every strategy $d \in \{0, \dots, D-1\}$ and WTP $\lambda \in \Lambda$:
   $$\text{CEAC}_d(\lambda) = \frac{1}{N} \sum_{n=1}^N \mathbb{I}\!\left[d = \arg\max_{j \in \{0,\dots,D-1\}} \text{NMB}_{n,j}(\lambda)\right].$$
   **Deterministic tie-breaking:** Exact floating-point ties in $\arg\max$ select the lowest strategy index $j$, matching NumPy `np.argmax` and R `which.max` for exact matched-draw parity. Exact invariant: $\sum_{d=0}^{D-1} \text{CEAC}_d(\lambda) = 1$ for all $\lambda \ge 0$.
2. **CEAF:** Let the decision-optimal strategy maximizing expected NMB under current information be:
   $$d^*(\lambda) = \arg\max_{d \in \{0,\dots,D-1\}} \overline{\text{NMB}}_d(\lambda)$$
   (with the same lowest-index tie-breaker). Then the frontier probability is:
   $$\text{CEAF}(\lambda) = \text{CEAC}_{d^*(\lambda)}(\lambda).$$
   Notice that $\text{CEAF}(\lambda)$ is the probability that the *expected-NMB-optimal* strategy is cost-effective, which may be strictly below $\max_d \text{CEAC}_d(\lambda)$ under skewed NMB distributions (Barton et al. 2008).

---

## 6. Value of Information: Exact EVPI and Strong–Oakley–Brennan (2014) EVPPI

### 6.1 Exact Expected Value of Perfect Information (EVPI)

Following Claxton (1999) and Briggs et al. (2006, Ch. 7), per-patient EVPI at WTP $\lambda \ge 0$ is the expected gain from resolving all parameter uncertainty $\boldsymbol{\theta}$ before choosing a strategy:

$$\text{EVPI}(\lambda) = \mathbb{E}_{\boldsymbol{\theta}}\!\left[\max_{d \in \mathcal{D}} \text{NMB}_d(\lambda; \boldsymbol{\theta})\right] - \max_{d \in \mathcal{D}} \mathbb{E}_{\boldsymbol{\theta}}\!\left[\text{NMB}_d(\lambda; \boldsymbol{\theta})\right].$$

#### Numerically Stable Opportunity-Loss Formulation

Define the opportunity loss of strategy $d$ in draw $n$ as:
$$L_{n,d}(\lambda) = \left(\max_{j \in \mathcal{D}} \text{NMB}_{n,j}(\lambda)\right) - \text{NMB}_{n,d}(\lambda) \ge 0.$$

Let $d^*(\lambda) = \arg\max_d \overline{\text{NMB}}_d(\lambda)$. Then algebraically:
$$\widehat{\text{EVPI}}(\lambda) = \frac{1}{N} \sum_{n=1}^N \max_j \text{NMB}_{n,j}(\lambda) - \overline{\text{NMB}}_{d^*(\lambda)}(\lambda) = \frac{1}{N} \sum_{n=1}^N L_{n, d^*(\lambda)}(\lambda) = \min_{d \in \mathcal{D}} \bar{L}_d(\lambda) \ge 0.$$

Computing $\widehat{\text{EVPI}}(\lambda)$ via compensated summation of the non-negative losses $L_{n, d^*(\lambda)}(\lambda)$ eliminates catastrophic cancellation between two large, nearly equal means (e.g., $\overline{\text{NMB}} \approx 10^6$ while $\text{EVPI} \approx 10^2$) and mathematically guarantees $\widehat{\text{EVPI}}(\lambda) \ge 0$ up to machine precision!

**Monte Carlo Standard Error of $\widehat{\text{EVPI}}$:** Treating $d^*(\lambda)$ as fixed, the sample variance of $L_{n, d^*(\lambda)}(\lambda)$ gives $\text{MCSE}(\widehat{\text{EVPI}}) = s_L / \sqrt{N}$ (with $N-1$ DOF).

**Population EVPI:** Over technology lifetime $H$ years with effective annual population incidence $I_h$ and discount rate $r$:
$$\text{pEVPI}(\lambda) = \text{EVPI}(\lambda) \cdot \sum_{h=0}^{H-1} \frac{I_h}{(1 + r)^h}.$$

### 6.2 Regression-Based EVPPI (Strong, Oakley & Brennan 2014, MDM)

Let $\boldsymbol{\theta} = (\boldsymbol{\theta}_I, \boldsymbol{\theta}_{-I})$, where $\boldsymbol{\theta}_I \in \mathbb{R}^p$ ($1 \le p \le P$) is the subset of parameters of interest. The true per-patient Expected Value of Partial Perfect Information is:

$$\text{EVPPI}(\boldsymbol{\theta}_I; \lambda) = \mathbb{E}_{\boldsymbol{\theta}_I}\!\left[\max_{d \in \mathcal{D}} \mathbb{E}_{\boldsymbol{\theta}_{-I} \mid \boldsymbol{\theta}_I}\!\left[\text{NMB}_d(\lambda; \boldsymbol{\theta}_I, \boldsymbol{\theta}_{-I})\right]\right] - \max_{d \in \mathcal{D}} \mathbb{E}_{\boldsymbol{\theta}}\!\left[\text{NMB}_d(\lambda; \boldsymbol{\theta})\right].$$

Naive nested Monte Carlo requires $N_{\text{outer}} \times N_{\text{inner}}$ model evaluations (e.g., $10^7$–$10^8$). Strong, Oakley & Brennan (2014) replace the inner expectation with a nonparametric regression metamodel fitted directly to the existing single-loop PSA sample $\{(\boldsymbol{\theta}_{I,n}, \text{NMB}_{n,d}(\lambda))\}_{n=1}^N$.

#### 6.2.1 Incremental NMB Equivalence and Covariate Standardization

Choose reference strategy $d_0 = 0$ and define $\text{INMB}_{n,d}(\lambda) = \text{NMB}_{n,d}(\lambda) - \text{NMB}_{n,0}(\lambda)$ for $d = 1, \dots, D-1$ (with $\text{INMB}_{n,0}(\lambda) \equiv 0$). Because adding any function of $\boldsymbol{\theta}_I$ to all strategies leaves $\max_d g_d - \max_d \bar{g}_d$ invariant:
$$\mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_I] - \mathbb{E}[\text{NMB}_0 \mid \boldsymbol{\theta}_I] = \mathbb{E}[\text{INMB}_d \mid \boldsymbol{\theta}_I],$$
fitting $D - 1$ regressions on $\text{INMB}_{n,d}(\lambda)$ (with $\hat{g}_{n,0}(\lambda) \equiv 0$) yields identical EVPPI to fitting all $D$ regressions on $\text{NMB}_{n,d}(\lambda)$ whenever the smoother is linear ($\mathbf{H}\mathbf{y}$) with shared smoother matrix $\mathbf{H}$ across strategies, while avoiding redundant regression of the shared baseline trend! (For adaptive GCV where $\boldsymbol{\eta}_d$ may differ across strategies, we support both direct NMB and incremental INMB formulations cleanly and document which is active.)

**Covariate Standardization:** To prevent ill-conditioning from wildly different parameter scales (e.g., probabilities $\sim 0.01$ vs. drug costs $\sim 50{,}000$), each column $j \in \{1, \dots, p\}$ of $\mathbf{\Theta}_I \in \mathbb{R}^{N \times p}$ is centered and scaled using Welford mean and sample SD:
$$\tilde{\theta}_{n,j} = \frac{\theta_{I,n,j} - \bar{\theta}_{I,j}}{s_{I,j}}, \qquad s_{I,j} = \sqrt{\frac{1}{N-1}\sum_{n=1}^N (\theta_{I,n,j} - \bar{\theta}_{I,j})^2}.$$
Constant columns ($s_{I,j} \le 10^{-15}$) are automatically dropped from the active basis (returning $\widehat{\text{EVPPI}} = 0$ if all selected columns are constant).

#### 6.2.2 Regression Metamodel Bases

We implement three regression metamodels covering low-, moderate-, and higher-dimensional subsets $\boldsymbol{\theta}_I$:

##### A. Multivariate Polynomial Basis (OLS via Column-Pivoted Householder QR)

For total degree $m \in \{1, 2, 3, 4\}$ (default $m = 3$ for exact cross-language parity), construct the design matrix $\mathbf{\Phi} \in \mathbb{R}^{N \times q}$ consisting of all multivariate monomials:
$$\phi_{\boldsymbol{\alpha}}(\tilde{\boldsymbol{\theta}}_I) = \prod_{j=1}^p \tilde{\theta}_{I,j}^{\alpha_j}, \qquad \boldsymbol{\alpha} \in \mathbb{Z}_{\ge 0}^p, \quad \sum_{j=1}^p \alpha_j \le m, \qquad q = \binom{p + m}{m}.$$

Compute the thin Householder QR factorization with column pivoting $\mathbf{\Phi}\mathbf{\Pi} = \mathbf{Q}\mathbf{R}$ ($\mathbf{Q} \in \mathbb{R}^{N \times r}$, $\mathbf{R} \in \mathbb{R}^{r \times q}$, numerical rank $r \le q$ determined by $|R_{kk}| > \tau_{\text{rank}} |R_{00}|$, $\tau_{\text{rank}} = 10^{-12} \max(N, q)$). Then:
$$\hat{\boldsymbol{\beta}}_d = \mathbf{\Pi} \mathbf{R}_{1:r, 1:r}^{-1} \mathbf{Q}_{:, 1:r}^\top \mathbf{y}_d, \qquad \hat{\mathbf{g}}_d = \mathbf{Q}_{:, 1:r}\!\left(\mathbf{Q}_{:, 1:r}^\top \mathbf{y}_d\right), \qquad \text{edf} = r.$$

**Exact Linear-in-$\lambda$ Acceleration:** Since $\mathbf{y}_d(\lambda) = \lambda \mathbf{E}_{\cdot,d} - \mathbf{C}_{\cdot,d}$ and $\mathbf{Q}$ does not depend on $\lambda$, we compute $\mathbf{Q}$ ONCE in $\mathcal{O}(N q^2)$ and project $\hat{\mathbf{g}}_d^{(E)} = \mathbf{Q}(\mathbf{Q}^\top \mathbf{E}_{\cdot,d})$ and $\hat{\mathbf{g}}_d^{(C)} = \mathbf{Q}(\mathbf{Q}^\top \mathbf{C}_{\cdot,d})$, obtaining exact fitted values for ALL $K$ WTP thresholds via $\hat{\mathbf{g}}_d(\lambda) = \lambda \hat{\mathbf{g}}_d^{(E)} - \hat{\mathbf{g}}_d^{(C)}$ in $\mathcal{O}(K N D)$!

##### B. Penalized Generalized Additive Model (GAM) via Natural Cubic Regression Splines (Strong et al. 2014 Primary Method)

For $p \in \{1, \dots, 4\}$, construct an unpenalized intercept plus $p$ marginal **natural cubic regression spline** bases (Wood 2017, Ch. 5.3; identical in construction to R `mgcv::smooth.construct.cr.smooth.spec`):
1. For each covariate $j$, place $K_j$ knots $x_{j,1} < x_{j,2} < \dots < x_{j,K_j}$ at empirical quantiles $\{0, \frac{1}{K_j-1}, \dots, 1\}$ of $\tilde{\theta}_{I,\cdot,j}$ (deduplicating tied quantiles; requiring $K_j \ge 4$).
2. Define the cardinal natural cubic spline basis $\mathbf{B}_j \in \mathbb{R}^{N \times K_j}$ satisfying $B_{j,m}(x_{j,l}) = \delta_{ml}$ and natural boundary conditions $B_{j,m}''(x_{j,1}) = B_{j,m}''(x_{j,K_j}) = 0$. Let $h_l = x_{j,l+1} - x_{j,l}$ ($l = 1, \dots, K_j - 1$). The tridiagonal $(K_j - 2) \times (K_j - 2)$ system $\mathbf{B}_{\text{tri}}\mathbf{M} = \mathbf{D}$ maps knot values $\mathbf{f}$ to interior second derivatives $\mathbf{M} = \mathbf{F}\mathbf{f}$ where:
   $$(\mathbf{B}_{\text{tri}})_{l,l} = \frac{h_l + h_{l+1}}{3}, \quad (\mathbf{B}_{\text{tri}})_{l,l+1} = (\mathbf{B}_{\text{tri}})_{l+1,l} = \frac{h_{l+1}}{6},$$
   $$(\mathbf{D})_{l,l} = \frac{1}{h_l}, \quad (\mathbf{D})_{l,l+1} = -\left(\frac{1}{h_l} + \frac{1}{h_{l+1}}\right), \quad (\mathbf{D})_{l,l+2} = \frac{1}{h_{l+1}}.$$
3. Exact integrated squared second-derivative penalty matrix $\mathbf{S}_j \in \mathbb{R}^{K_j \times K_j}$ (Wood 2017, Eq. 5.10):
   $$\int_{x_{j,1}}^{x_{j,K_j}} \big(f''(x)\big)^2 dx = \mathbf{f}^\top \mathbf{S}_j \mathbf{f}, \qquad \mathbf{S}_j = \mathbf{D}^\top \mathbf{B}_{\text{tri}}^{-1} \mathbf{D} \succeq \mathbf{0}.$$
4. **Identifiability Sum-to-Zero Constraint:** Project each marginal basis $\mathbf{B}_j$ onto the subspace orthogonal to $\mathbf{1}_N$ via Householder reflection $\mathbf{Z}_j \in \mathbb{R}^{K_j \times (K_j - 1)}$ satisfying $\mathbf{1}_N^\top \mathbf{B}_j \mathbf{Z}_j = \mathbf{0}^\top$, replacing $\tilde{\mathbf{B}}_j = \mathbf{B}_j \mathbf{Z}_j$ and $\tilde{\mathbf{S}}_j = \mathbf{Z}_j^\top \mathbf{S}_j \mathbf{Z}_j$.
5. **Optional Tensor-Product Interactions** (for $p \in \{2, 3\}$): For pairs $(j, k)$, construct row-wise Kronecker product $\tilde{\mathbf{B}}_{j} \odot_{\text{row}} \tilde{\mathbf{B}}_{k}$ with marginal penalties $\tilde{\mathbf{S}}_j \otimes \mathbf{I} + \mathbf{I} \otimes \tilde{\mathbf{S}}_k$.
6. **Penalized Least Squares & Automatic GCV Smoothing Selection:**
   Assemble $\mathbf{\Phi} = [\mathbf{1}_N, \tilde{\mathbf{B}}_1, \dots, \tilde{\mathbf{B}}_p, \dots] \in \mathbb{R}^{N \times q}$ and block-diagonal penalty $\mathbf{P}(\boldsymbol{\eta}) = \text{diag}(0, \eta_1 \tilde{\mathbf{S}}_1, \dots, \eta_p \tilde{\mathbf{S}}_p)$ (intercept unpenalized).
   Precompute $\mathbf{G} = \mathbf{\Phi}^\top \mathbf{\Phi} \in \mathbb{R}^{q \times q}$ and $\mathbf{v}_d = \mathbf{\Phi}^\top \mathbf{y}_d \in \mathbb{R}^q$ ONCE in $\mathcal{O}(N q^2)$. For any trial smoothing vector $\boldsymbol{\eta} \ge \mathbf{0}$, solve in $\mathcal{O}(q^3)$:
   $$\hat{\boldsymbol{\beta}}_d(\boldsymbol{\eta}) = (\mathbf{G} + \mathbf{P}(\boldsymbol{\eta}))^{-1} \mathbf{v}_d, \qquad \text{edf}(\boldsymbol{\eta}) = \text{tr}\!\left((\mathbf{G} + \mathbf{P}(\boldsymbol{\eta}))^{-1}\mathbf{G}\right),$$
   $$\text{RSS}_d(\boldsymbol{\eta}) = \|\mathbf{y}_d\|_2^2 - 2\mathbf{v}_d^\top \hat{\boldsymbol{\beta}}_d + \hat{\boldsymbol{\beta}}_d^\top \mathbf{G} \hat{\boldsymbol{\beta}}_d, \qquad \text{GCV}(\boldsymbol{\eta}) = \frac{N \cdot \text{RSS}_d(\boldsymbol{\eta})}{\big(N - \text{edf}(\boldsymbol{\eta})\big)^2}.$$
   Notice that evaluating $\text{GCV}(\boldsymbol{\eta})$ costs only $\mathcal{O}(q^3)$ (independent of $N = 100{,}000$!), enabling fast coordinate-search / Nelder–Mead optimization over $\ln \eta_j \in [-12, 16]$ with exact residual degrees of freedom $\text{df}_{\text{res}} = N - \text{edf}(\boldsymbol{\eta})$.

##### C. Gaussian Process (GP) / Inducing-Point RBF Regression (Higher-Dimensional $\boldsymbol{\theta}_I$)

For higher-dimensional subsets ($p \ge 4$), where tensor-product splines suffer from the curse of dimensionality, Strong et al. (2014, Sec. 2.2) recommend Gaussian Process regression with squared-exponential kernel:
$$k(\tilde{\mathbf{x}}, \tilde{\mathbf{x}}') = \sigma_f^2 \exp\!\left(-\frac{1}{2}\sum_{j=1}^p \frac{(\tilde{x}_j - \tilde{x}'_j)^2}{\ell_j^2}\right).$$
- For $N \le 2{,}000$, exact GP posterior mean is computed directly via Cholesky factorization of $\mathbf{K}_{NN} + \sigma_n^2 \mathbf{I}_N$ ($\mathcal{O}(N^3)$).
- For large $N$ (up to $N = 100{,}000$), we use Subset-of-Regressors (SoR / Nyström) inducing-point GP with $M_{\text{ind}}$ k-means / stratified-quantile inducing points $\mathbf{Z} \in \mathbb{R}^{M_{\text{ind}} \times p}$ (default $M_{\text{ind}} = \min(N, 250)$), plus an explicit linear mean function $m(\tilde{\mathbf{x}}) = \beta_0 + \boldsymbol{\beta}^\top \tilde{\mathbf{x}}$:
  $$\hat{\mathbf{g}}_d = \mathbf{K}_{NM}\!\left(\mathbf{K}_{MM} + \frac{1}{\sigma_n^2}\mathbf{K}_{MN}\mathbf{K}_{NM}\right)^{-1}\frac{1}{\sigma_n^2}\mathbf{K}_{MN}\mathbf{r}_d + \mathbf{X}\hat{\boldsymbol{\beta}}_{\text{lin}},$$
  with $\mathcal{O}(N M_{\text{ind}}^2 + M_{\text{ind}}^3)$ complexity and GCV/marginal-likelihood tuning of $(\ell, \sigma_n^2 / \sigma_f^2)$.

#### 6.2.3 EVPPI Computation, DOF Adjustments, Bias Control, and Uncertainty

Given fitted conditional expectations $\hat{g}_{n,d}(\lambda)$ ($n = 1, \dots, N$, $d = 0, \dots, D-1$):

$$\widehat{\text{EVPPI}}(\boldsymbol{\theta}_I; \lambda) = \frac{1}{N}\sum_{n=1}^N \max_{d \in \mathcal{D}} \hat{g}_{n,d}(\lambda) - \max_{d \in \mathcal{D}}\left(\frac{1}{N}\sum_{n=1}^N \hat{g}_{n,d}(\lambda)\right).$$

Equivalently, letting $\hat{d}^*(\lambda) = \arg\max_d \bar{\hat{g}}_d(\lambda)$ and $\hat{L}_{n,d}(\lambda) = \max_j \hat{g}_{n,j}(\lambda) - \hat{g}_{n,d}(\lambda) \ge 0$:
$$\widehat{\text{EVPPI}}(\boldsymbol{\theta}_I; \lambda) = \frac{1}{N}\sum_{n=1}^N \hat{L}_{n, \hat{d}^*(\lambda)}(\lambda) \ge 0.$$

**Diagnostics & Uncertainty Quantification:**
1. **Goodness-of-fit & DOF:** For each strategy $d$, report residual variance $\hat{\sigma}_d^2 = \text{RSS}_d / (N - \text{edf})$, $R_d^2 = 1 - \text{RSS}_d / \text{TSS}_d$, adjusted $R_{\text{adj},d}^2 = 1 - \frac{\text{RSS}_d / (N - \text{edf})}{\text{TSS}_d / (N - 1)}$, effective degrees of freedom $\text{edf}$, and GCV score.
2. **Parametric Simulation Standard Error (Strong et al. 2014, Sec. 2.4):** The covariance of $\hat{\boldsymbol{\beta}}_d$ is $\hat{\mathbf{\Sigma}}_{\beta,d} = \hat{\sigma}_d^2 (\mathbf{G} + \mathbf{P})^{-1}\mathbf{G}(\mathbf{G} + \mathbf{P})^{-1}$ (reducing to $\hat{\sigma}_d^2 (\mathbf{\Phi}^\top\mathbf{\Phi})^{-1}$ for unpenalized OLS). Drawing $B$ replicates $\tilde{\boldsymbol{\beta}}_d^{(b)} \sim \mathcal{N}(\hat{\boldsymbol{\beta}}_d, \hat{\mathbf{\Sigma}}_{\beta,d})$ yields $\widehat{\text{EVPPI}}^{(b)}$ and standard error $\text{SE}(\widehat{\text{EVPPI}})$ in $\mathcal{O}(B N q)$ without refitting!
3. **Out-of-Sample Cross-Validated EVPPI (Overfitting Bias Check):** Because finite-sample noise in $\hat{\mathbf{g}}_d$ induces upward Jensen bias $\mathbb{E}[\max_d \hat{g}_{n,d}] \ge \max_d \mathbb{E}[\hat{g}_{n,d}]$ when $q / N$ is non-negligible, optional $K_{\text{cv}}$-fold cross-validation fits $\hat{\boldsymbol{\beta}}_d^{(-k)}$ on the training folds and predicts $\hat{g}_{n,d}^{\text{oos}}$ on held-out fold $k$, producing $\widehat{\text{EVPPI}}_{\text{CV}}$ as a bias diagnostic.
4. **Theoretical Bound:** For exact conditional expectations $g_d(\boldsymbol{\theta}_I) = \mathbb{E}[\text{NMB}_d \mid \boldsymbol{\theta}_I]$, Jensen's inequality guarantees:
   $$0 \le \text{EVPPI}(\boldsymbol{\theta}_I; \lambda) \le \text{EVPI}(\lambda), \qquad \text{EVPPI}(\boldsymbol{\theta}; \lambda) = \text{EVPI}(\lambda), \qquad \text{EVPPI}(\emptyset; \lambda) = 0.$$
   In finite samples, an unpenalized regression with excessive basis dimension $q$ can slightly exceed sample $\widehat{\text{EVPI}}$ if residuals correlate across strategies; the diagnostic output explicitly reports $\widehat{\text{EVPPI}} / \widehat{\text{EVPI}}$ and warns via diagnostics if $\text{edf} / N > 0.05$.

---

## 7. Algorithmic Complexity and Memory Budget

| Component | Time Complexity | Memory Complexity | Benchmark Scale ($S=5, T=40, D=4$) |
|---|---|---|---|
| Deterministic Cohort (`run_cohort`) | $\mathcal{O}(T S^2 D)$ | $\mathcal{O}(T S D)$ | $40 \times 25 \times 4 = 4{,}000$ FLOPs ($\sim 2\,\mu\text{s}$) |
| Matrix Exponential $\exp(\mathbf{Q}\Delta t)$ | $\mathcal{O}(S^3 \log_2 \|\mathbf{Q}\Delta t\|_1)$ | $\mathcal{O}(S^2)$ | $S=5$: $\sim 10^3$ FLOPs per cycle |
| Patient Microsim ($M$ patients, $W$ threads) | $\mathcal{O}(M T S D / W)$ | $\mathcal{O}(M D)$ (or $\mathcal{O}(W D)$ streaming) | $M = 50{,}000$: $\sim 4 \times 10^7$ ops |
| Correlated PSA ($N$ draws, $P$ params, $W$ threads) | $\mathcal{O}\big(P^3 + N(P^2 + T S^2 D)/W\big)$ | $\mathcal{O}(N(2D + P))$ | $N = 100{,}000, P \approx 25$: $\sim 26\text{ MB}$ |
| Frontier & ICER | $\mathcal{O}(D \log D)$ | $\mathcal{O}(D)$ | Negligible |
| CEAC / CEAF / EVPI ($K$ WTP points) | $\mathcal{O}(K N D)$ | $\mathcal{O}(K D)$ | $K = 101, N = 100{,}000, D = 4$: $\sim 4 \times 10^7$ ops |
| EVPPI — Polynomial / Fixed-Penalty GAM | $\mathcal{O}(N q^2 + q^3 + K N D)$ | $\mathcal{O}(N q + q^2)$ | $N = 100{,}000, q \le 35$: $\sim 1.2 \times 10^8$ FLOPs |
| EVPPI — Adaptive GCV GAM | $\mathcal{O}(N q^2 + I_{\text{gcv}} K D q^3)$ | $\mathcal{O}(N q + q^2)$ | $q \le 35, I_{\text{gcv}} \approx 40$: fast $\mathcal{O}(q^3)$ inner loop |

---

## 8. Edge Cases, Invariants, and Parity Targets

### 8.1 Edge Cases

1. **Zero Discount Rate ($r_c = 0$ or $r_e = 0$):** Continuous discount weight $w^{\text{cont}}(k)$ evaluates analytically to $\Delta t$ without $0/0$ NaN.
2. **Zero Exit Hazard ($H_i(t) = 0$):** Absorbing states and zero-rate living states yield $P_{ii} = 1, P_{ij} = 0$ without $0/0$ NaN.
3. **Odd vs. Even Horizon $T$ in Simpson's Rule:** Even $T \ge 2$ uses pure composite Simpson's 1/3; odd $T \ge 3$ uses composite Simpson's 1/3 on $[0, T-3]$ + Simpson's 3/8 on $[T-3, T]$; $T = 1$ uses trapezoidal rule.
4. **Invalid Probability or Non-Stochastic Transition Matrix:** Negative entries, entries $> 1$, NaN/Inf, or row sums deviating by $> 10^{-12}$ from $1$ immediately return typed `MarkovceaError`.
5. **Non-Positive-Definite Correlation Matrix:** Cholesky detects non-positive pivots $\le 0$ and returns `MarkovceaError::NotPositiveDefinite`.
6. **All Strategies Identical or Zero Variance Parameter Subset:** $\text{ICER}$ marks ties cleanly; $\text{EVPI} = 0$; $\text{EVPPI} = 0$; $\text{CEAC}_0(\lambda) = 1$ under lowest-index tie-break.
7. **Rank-Deficient / Collinear EVPPI Design Matrix:** Column-pivoted Householder QR drops numerically dependent columns cleanly rather than dividing by zero.
8. **Zero WTP ($\lambda = 0$):** $\text{NMB}_{n,d}(0) = -C_{n,d}$ (pure cost-minimization decision rule); $\text{NHB}$ returns `None` when $\lambda = 0$.
9. **Zero `unwrap()` / `expect()`:** Every fallible path in `markovcea-core` propagates `Result<T, MarkovceaError>`.

### 8.2 Cross-Language Numerical Parity Targets

- **Deterministic Cohort Costs, QALYs, and Frontier ICERs:** absolute/relative discrepancy $\le 10^{-10}$ against independent Python (`numpy`/`scipy`) and R (`heemod`/`dampack`) reference implementations across all cycle correction methods (`None`, `HalfCycle`, `LifeTable`, `Simpson`) and discounting schemes (`DiscreteStart`, `DiscreteMid`, `DiscreteEnd`, `Continuous`).
- **Matched-Draw CEAC, CEAF, EVPI, and Polynomial/Fixed-Penalty GAM EVPPI:** discrepancy $\le 10^{-9}$ when fed identical pre-generated PSA matrices $(\mathbf{C}, \mathbf{E}, \mathbf{\Theta})$ ($N = 5{,}000$ parity suite and $N = 100{,}000$ scale suite).

---

## 9. Empirical Parameterization Provenance Note

The empirical 5-state chronic/oncology Markov CEA benchmark (`Stable`, `Progressed`, `Acute Event`, `Remission`, `Dead`; $T = 40$ annual cycles, $D = 4$ strategies, $N = 100{,}000$ PSA draws, $M = 50{,}000$ microsimulation patients) is parameterized directly from real federal U.S. public health datasets available in `$REAL_DATA_DIR`:
- **CDC NCHS USALEEP (`cdc_usaleep_real.csv`, 20,000 census tracts, 2010–2015):** Observed tract-level life expectancy at birth $e_0$ and standard error $\text{SE}(e_0)$ calibrate the Gompertz–Makeham age-varying background mortality curve and its PSA parameter uncertainty.
- **CMS Medicaid State Drug Utilization Data (`cms_medicaid_sdud_real.csv`, 20,000 records, 2026 Q2):** Real per-prescription drug reimbursement amounts (`total_amount_reimbursed / prescriptions`) parameterize annual pharmacotherapy state cost distributions (Gamma shape/scale via method of moments).
- **CMS Medicare Post-Acute Care / SNF Utilization & Payment Data (`cms_hrrp_real.csv`, 13,837 records, FY 2024):** Real Medicare per-episode allowed/payment amounts (`tot_alowd_amt / tot_epsd_stay_cnt`) and beneficiary risk scores parameterize acute-event transition tolls and progression-state inpatient/post-acute costs.

Full provenance tables, exact filtering steps, and summary moments are documented in `docs/DATA_PROVENANCE.md` during benchmark assembly.

---

## 10. Academic References

1. **Briggs, A., Claxton, K., & Sculpher, M. (2006).** *Decision Modelling for Health Economic Evaluation.* Handbooks in Health Economic Evaluation. Oxford: Oxford University Press.
2. **Sonnenberg, F. A., & Beck, J. R. (1993).** Markov models in medical decision making: A practical guide. *Medical Decision Making*, 13(4), 322–338.
3. **Strong, M., Oakley, J. E., & Brennan, A. (2014).** Estimating multiparameter partial expected value of perfect information from a probabilistic sensitivity analysis sample: A nonparametric regression approach. *Medical Decision Making*, 34(3), 311–326.
4. **Elbasha, E. H., & Chhatwal, J. (2016).** Myths and misconceptions of within-cycle correction: A guide for modelers and decision makers. *PharmacoEconomics*, 34(1), 13–22; and Theoretical foundations and practical applications of within-cycle correction methods. *Medical Decision Making*, 36(1), 115–131.
5. **Fenwick, E., Claxton, K., & Sculpher, M. (2001).** Representing uncertainty: The role of cost-effectiveness acceptability curves. *Health Economics*, 10(8), 779–787.
6. **Barton, G. R., Briggs, A. H., & Fenwick, E. A. L. (2008).** Optimal cost-effectiveness decisions: The role of the cost-effectiveness acceptability curve (CEAC), the cost-effectiveness acceptability frontier (CEAF), and the expected value of perfection information (EVPI). *Value in Health*, 11(5), 886–897.
7. **Claxton, K. (1999).** The irrelevance of inference: A decision-making approach to the stochastic evaluation of health care technologies. *Journal of Health Economics*, 18(3), 341–364.
8. **Stinnett, A. A., & Mullahy, J. (1998).** Net health benefits: A new framework for the analysis of uncertainty in cost-effectiveness analysis. *Medical Decision Making*, 18(2 Suppl), S68–S80.
9. **Karlsson, G., & Johannesson, M. (1996).** The decision rules of cost-effectiveness analysis. *PharmacoEconomics*, 9(2), 113–120.
10. **Miller, D. K., & Homan, S. M. (1994).** Determining transition probabilities: Confusion and suggestions. *Medical Decision Making*, 14(1), 52–58.
11. **Welton, N. J., & Ades, A. E. (2005).** Estimation of Markov chain transition probabilities and rates from fully and partially observed data: Uncertainty propagation, evidence synthesis, and model calibration. *Medical Decision Making*, 25(6), 633–645.
12. **Wood, S. N. (2017).** *Generalized Additive Models: An Introduction with R* (2nd ed.). Boca Raton, FL: Chapman & Hall/CRC.
13. **Heath, A., Manolopoulou, I., & Baio, G. (2017).** A review of methods for analysis of the expected value of information. *Medical Decision Making*, 37(7), 747–758.
14. **Higham, N. J. (2005).** The scaling and squaring method for the matrix exponential revisited. *SIAM Journal on Matrix Analysis and Applications*, 26(4), 1179–1193.
15. **Marsaglia, G., & Tsang, W. W. (2000).** A simple method for generating gamma variables. *ACM Transactions on Mathematical Software*, 26(3), 363–372.
16. **Cario, M. C., & Nelson, B. L. (1997).** Modeling and generating random vectors with arbitrary marginal distributions and correlation matrix. Technical Report, Department of Industrial Engineering and Management Sciences, Northwestern University.
17. **Arias, E., Escobedo, L. A., Kennedy, J., Fu, C., & Cisewski, J. (2018).** U.S. Small-area Life Expectancy Estimates Project: Methodology and Results Summary. *Vital and Health Statistics*, Series 2, No. 181. National Center for Health Statistics (CDC).
