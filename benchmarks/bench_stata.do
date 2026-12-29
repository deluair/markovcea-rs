* Independent StataNow 19.5 SE reference oracle & benchmark for markovcea-rs (Stage 5b).
*
* Uses ONLY standard built-in Stata commands + compiled Mata (zero SSC packages).
* Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   1. Gompertz-Makeham calibration to life expectancy e0 = 78.7 via 12x16-pt
*      composite Gauss-Legendre quadrature (Golub-Welsch) and safeguarded Newton-Raphson.
*   2. Deterministic 5-state, 4-strategy, 40-cycle time-varying Markov cohort model
*      across all 4 cycle-correction / discounting rules (none_discrete_start,
*      half_cycle_discrete_start, life_table_continuous, simpson_continuous).
*   3. Efficiency frontier (strict dominance + Andrew's lower convex hull) and ICERs.
*   4. NMB / INMB / NHB summaries, vectorized CEAC / CEAF, and opportunity-loss EVPI.
*   5. Strong, Oakley & Brennan (2014, MDM) regression-based EVPPI:
*        - Multivariate polynomial OLS via column-pivoted Householder QR (_hqrdp)
*        - Penalized natural cubic regression spline GAM (Wood 2017) with sum-to-zero
*          identifiability, optional tensor-product interaction, and GCV optimization
*        - Inducing-point Subset-of-Regressors RBF Gaussian Process with linear mean
*        - Single-parameter degree-3 polynomial sweep at WTP = $100,000
*   6. Built-in Stata `summarize` and `regress` cross-checks on parity.csv.
*   7. Full 100,000-draw scale.csv benchmark (1 cold + 3 warm runs across 21 WTPs).
*
* Writes clean valid JSON to benchmarks/stata_results.json using Stata `file open` / `file write`.

clear all
set more off
set type double
set seed 42
timer clear

* Ensure working directory is repo root whether invoked from repo root or benchmarks/
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        cd ".."
    }
}

mata:
mata set matastrict on

// =========================================================================
// Helper structs
// =========================================================================

struct FrontierResult {
    real rowvector frontier_indices
    real matrix rows_num
    string colvector rows_status
}

struct CohortRuleResult {
    real matrix strat_stats
    struct FrontierResult scalar frontier
}

struct CeacEvpiResult {
    real scalar n_draws
    real colvector wtps
    real colvector opt_strat
    real colvector ceaf_prob
    real matrix ceac_probs
    real matrix expected_nmb
    real colvector evpi
    real colvector mcse
}

struct EvppiDiagBlock {
    real matrix diag_mat
    real matrix penalties
}

struct EvppiResult {
    string rowvector param_names
    real scalar n_draws
    real colvector wtps
    real colvector evppi
    real colvector evpi
    real colvector ratio
    struct EvppiDiagBlock colvector per_wtp
}

struct SplineBlock {
    real matrix basis
    real matrix penalty
}

struct RidgeResult {
    real colvector beta
    real scalar rss
    real scalar edf
    real scalar gcv
}

struct GcvOptResult {
    real rowvector penalties
    real colvector beta
    real scalar edf
    real scalar gcv
}

struct ScaleIterResult {
    real scalar total_ms
    real scalar ceac_evpi_ms
    real scalar evppi_poly_ms
    real scalar evppi_gam_ms
    real scalar opt_100k
    real scalar ceaf_100k
    real scalar evpi_100k
    real scalar evppi_poly_100k
    real scalar evppi_gam_100k
    struct FrontierResult scalar frontier
}

// =========================================================================
// Low-level numerical & JSON formatting helpers
// =========================================================================

string scalar jnum(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0.0")
    }
    return(strtrim(strofreal(x, "%25.16e")))
}

string scalar jint(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar jstr(string scalar s)
{
    string scalar q, esc
    q = char(34)
    esc = subinstr(s, "\", "\\", .)
    esc = subinstr(esc, q, "\" + q, .)
    return(q + esc + q)
}

real scalar expm1_div(real scalar x)
{
    if (abs(x) > 1e-8) {
        return(-expm1(-x) / x)
    }
    return(1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0 + (x * x * x * x) / 120.0)
}

real scalar argmax_first(real colvector v)
{
    real scalar i, n, best_i, best_v
    n = rows(v)
    best_i = 1
    best_v = v[1]
    for (i = 2; i <= n; i++) {
        if (v[i] > best_v) {
            best_v = v[i]
            best_i = i
        }
    }
    return(best_i)
}

real scalar argmin_first(real colvector v)
{
    real scalar i, n, best_i, best_v
    n = rows(v)
    best_i = 1
    best_v = v[1]
    for (i = 2; i <= n; i++) {
        if (v[i] < best_v) {
            best_v = v[i]
            best_i = i
        }
    }
    return(best_i)
}

real scalar median_vec(real colvector v)
{
    real colvector s
    real scalar n, mid
    n = rows(v)
    if (n == 0) {
        return(.)
    }
    s = sort(v, 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    mid = n / 2
    return(0.5 * (s[mid] + s[mid + 1]))
}

// =========================================================================
// Gompertz-Makeham calibration via composite Gauss-Legendre + Newton
// =========================================================================

void build_composite_gl(real scalar n_sub, real scalar n_pts, real scalar max_age,
                        real colvector nodes, real colvector weights)
{
    real matrix Jmat, V
    real rowvector lam
    real colvector gl_x, gl_w
    real scalar i, s, a, b, h, bval

    Jmat = J(n_pts, n_pts, 0)
    for (i = 1; i <= n_pts - 1; i++) {
        bval = i / sqrt(4.0 * i * i - 1.0)
        Jmat[i, i + 1] = bval
        Jmat[i + 1, i] = bval
    }
    V = .
    lam = .
    symeigensystem(Jmat, V, lam)
    gl_x = lam'
    gl_w = 2.0 :* ((V[1, .]:^2)')

    h = max_age / n_sub
    nodes = J(n_sub * n_pts, 1, 0)
    weights = J(n_sub * n_pts, 1, 0)
    for (s = 1; s <= n_sub; s++) {
        a = (s - 1) * h
        b = s * h
        i = (s - 1) * n_pts + 1
        nodes[i::(s * n_pts)] = 0.5 * (a + b) :+ 0.5 * (b - a) :* gl_x
        weights[i::(s * n_pts)] = 0.5 * (b - a) :* gl_w
    }
}

real scalar calibrate_gompertz_makeham(real scalar target_e0, real scalar alpha,
                                       real scalar gamma, real scalar max_age)
{
    real colvector x, w, gx, e_gx_m1, ch, surv
    real scalar u, lo, hi, fval, dfdu, step, iter, beta, f_lo, f_hi

    x = .
    w = .
    build_composite_gl(24, 16, max_age, x, w)
    gx = gamma :* x
    e_gx_m1 = expm1(gx)

    u = ln(gamma * exp(-gamma * target_e0))
    if (u < -40.0) u = -40.0
    if (u > 10.0) u = 10.0

    lo = u
    hi = u
    for (iter = 1; iter <= 60; iter++) {
        beta = exp(lo)
        ch = alpha :* x :+ (beta / gamma) :* e_gx_m1
        surv = exp(-rowmin((ch, J(rows(ch), 1, 745.0)))) :* (ch :<= 745.0)
        f_lo = sum(w :* surv) - target_e0
        if (f_lo > 0) break
        lo = lo - 2.0
    }
    for (iter = 1; iter <= 60; iter++) {
        beta = exp(hi)
        ch = alpha :* x :+ (beta / gamma) :* e_gx_m1
        surv = exp(-rowmin((ch, J(rows(ch), 1, 745.0)))) :* (ch :<= 745.0)
        f_hi = sum(w :* surv) - target_e0
        if (f_hi < 0) break
        hi = hi + 2.0
    }

    u = 0.5 * (lo + hi)
    for (iter = 1; iter <= 80; iter++) {
        beta = exp(u)
        ch = alpha :* x :+ (beta / gamma) :* e_gx_m1
        surv = exp(-rowmin((ch, J(rows(ch), 1, 745.0)))) :* (ch :<= 745.0)
        fval = sum(w :* surv) - target_e0
        if (abs(fval) <= 1e-14) break
        if (fval > 0) {
            lo = u
        } else {
            hi = u
        }
        dfdu = -sum(w :* ((beta / gamma) :* e_gx_m1) :* surv)
        if (dfdu < -1e-30) {
            step = u - fval / dfdu
            if (step > lo && step < hi) {
                u = step
            } else {
                u = 0.5 * (lo + hi)
            }
        } else {
            u = 0.5 * (lo + hi)
        }
        if (abs(hi - lo) <= 1e-14) break
    }
    return(exp(u))
}

// =========================================================================
// Deterministic 5-state 4-strategy 40-cycle Markov cohort & Frontier
// =========================================================================

real matrix competing_risk_probs(real matrix hazards, real scalar dt)
{
    real scalar s, i, h_tot, x, sc
    real matrix probs
    s = rows(hazards)
    probs = J(s, s, 0)
    for (i = 1; i <= s; i++) {
        h_tot = sum(hazards[i, .]) - hazards[i, i]
        x = h_tot * dt
        sc = expm1_div(x)
        probs[i, .] = hazards[i, .] :* (dt * sc)
        probs[i, i] = exp(-x)
    }
    return(probs)
}

real colvector nodal_weights(real scalar n_cycles, real scalar dt, string scalar rule)
{
    real colvector w
    real scalar k, sp
    w = J(n_cycles + 1, 1, 0)
    if (rule == "none") {
        w[1::n_cycles] = J(n_cycles, 1, dt)
        return(w)
    }
    if (rule == "half_cycle" || rule == "life_table") {
        w[1] = 0.5 * dt
        if (n_cycles >= 2) {
            w[2::n_cycles] = J(n_cycles - 1, 1, dt)
        }
        w[n_cycles + 1] = 0.5 * dt
        return(w)
    }
    if (rule == "simpson") {
        if (n_cycles == 1) {
            w = J(2, 1, 0.5 * dt)
            return(w)
        }
        if (mod(n_cycles, 2) == 0) {
            w[1] = dt / 3.0
            w[n_cycles + 1] = dt / 3.0
            for (k = 2; k <= n_cycles; k++) {
                if (mod(k - 1, 2) == 1) {
                    w[k] = 4.0 * dt / 3.0
                } else {
                    w[k] = 2.0 * dt / 3.0
                }
            }
        } else {
            sp = n_cycles - 3
            if (sp >= 2) {
                w[1] = w[1] + dt / 3.0
                w[sp + 1] = w[sp + 1] + dt / 3.0
                for (k = 2; k <= sp; k++) {
                    if (mod(k - 1, 2) == 1) {
                        w[k] = w[k] + 4.0 * dt / 3.0
                    } else {
                        w[k] = w[k] + 2.0 * dt / 3.0
                    }
                }
            }
            w[sp + 1] = w[sp + 1] + 3.0 * dt / 8.0
            w[sp + 2] = w[sp + 2] + 9.0 * dt / 8.0
            w[sp + 3] = w[sp + 3] + 9.0 * dt / 8.0
            w[n_cycles + 1] = w[n_cycles + 1] + 3.0 * dt / 8.0
        }
        return(w)
    }
    exit(error(3498))
}

real colvector continuous_cycle_weight(real scalar rate, real scalar dt, real colvector k)
{
    real scalar delta, x, ex_div
    if (rate == 0) {
        return(J(rows(k), 1, dt))
    }
    delta = ln1p(rate)
    x = delta * dt
    ex_div = expm1_div(x)
    return(exp(-delta :* k :* dt) :* (dt * ex_div))
}

real scalar state_integral(real matrix occ, real colvector payoff, real scalar rate,
                           string scalar rule, string scalar disc_method,
                           real scalar n_cycles, real scalar dt,
                           real colvector nod_w, real scalar shift)
{
    real colvector flows, t_idx, k_nodes, w, mid, disc
    flows = occ * payoff
    t_idx = (0::(n_cycles - 1))
    k_nodes = (0::n_cycles)

    if (rule == "none") {
        if (disc_method == "continuous") {
            w = continuous_cycle_weight(rate, dt, t_idx)
        } else if (rate == 0) {
            w = J(n_cycles, 1, dt)
        } else {
            w = dt :* ((1.0 + rate) :^ (-(t_idx :+ shift) :* dt))
        }
        return(sum(w :* flows[1::n_cycles]))
    }
    if (rule == "life_table") {
        mid = 0.5 :* (flows[1::n_cycles] :+ flows[2::(n_cycles + 1)])
        if (disc_method == "continuous") {
            w = continuous_cycle_weight(rate, dt, t_idx)
        } else if (rate == 0) {
            w = J(n_cycles, 1, dt)
        } else {
            w = dt :* ((1.0 + rate) :^ (-(t_idx :+ shift) :* dt))
        }
        return(sum(w :* mid))
    }
    if (rate > 0) {
        disc = (1.0 + rate) :^ (-(k_nodes :+ shift) :* dt)
    } else {
        disc = J(n_cycles + 1, 1, 1.0)
    }
    return(sum(nod_w :* disc :* flows))
}

struct FrontierResult scalar compute_frontier(real colvector exp_costs, real colvector exp_qalys)
{
    struct FrontierResult scalar res
    real scalar n, i, j, a, b, tmp, u, prev, ei, ci, ej, cj, ea, ca, eb, cb, eu, cu
    real scalar lhs, rhs, hlen, inc_c, inc_e, k_t
    real rowvector order, hull, ties_idx, ties_anchor, frontier_pos
    string colvector statuses

    n = rows(exp_costs)
    order = 1..n
    // Deterministic sort matching bench_python.py cmp_fn
    for (i = 1; i <= n; i++) {
        for (j = i + 1; j <= n; j++) {
            a = order[i]
            b = order[j]
            ea = exp_qalys[a]; ca = exp_costs[a]
            eb = exp_qalys[b]; cb = exp_costs[b]
            if (abs(ea - eb) <= 1e-15) {
                if (abs(ca - cb) <= 1e-15) {
                    if (b < a) {
                        order[i] = b; order[j] = a
                    }
                } else if (cb < ca) {
                    order[i] = b; order[j] = a
                }
            } else if (eb < ea) {
                order[i] = b; order[j] = a
            }
        }
    }

    statuses = J(n, 1, "undominated")
    for (i = 1; i <= n; i++) {
        u = order[i]
        ej = exp_qalys[u]; cj = exp_costs[u]
        for (j = 1; j <= n; j++) {
            a = order[j]
            if (a == u) continue
            ei = exp_qalys[a]; ci = exp_costs[a]
            if (ei >= ej && ci <= cj && (ei > ej || ci < cj)) {
                statuses[u] = "strictly_dominated"
                break
            }
        }
    }

    hull = J(1, 0, .)
    ties_idx = J(1, 0, .)
    ties_anchor = J(1, 0, .)

    for (i = 1; i <= n; i++) {
        u = order[i]
        if (statuses[u] != "undominated") continue
        hlen = cols(hull)
        if (hlen >= 1) {
            b = hull[hlen]
            if (abs(exp_qalys[u] - exp_qalys[b]) <= 1e-15 && abs(exp_costs[u] - exp_costs[b]) <= 1e-15) {
                ties_idx = (ties_idx, u)
                ties_anchor = (ties_anchor, b)
                continue
            }
        }
        while (cols(hull) >= 2) {
            hlen = cols(hull)
            a = hull[hlen - 1]
            b = hull[hlen]
            lhs = (exp_costs[b] - exp_costs[a]) * (exp_qalys[u] - exp_qalys[b])
            rhs = (exp_costs[u] - exp_costs[b]) * (exp_qalys[b] - exp_qalys[a])
            if (lhs >= rhs) {
                if (hlen == 2) {
                    hull = hull[1]
                } else {
                    hull = hull[1::(hlen - 1)]
                }
                statuses[b] = "extendedly_dominated"
                for (k_t = 1; k_t <= cols(ties_idx); k_t++) {
                    if (ties_anchor[k_t] == b) {
                        statuses[ties_idx[k_t]] = "extendedly_dominated"
                    }
                }
            } else {
                break
            }
        }
        hull = (hull, u)
    }

    frontier_pos = J(1, n, 0)
    for (i = 1; i <= cols(hull); i++) {
        frontier_pos[hull[i]] = i
    }

    res.frontier_indices = hull :- 1
    res.rows_num = J(n, 7, .)
    res.rows_status = J(n, 1, "")
    for (i = 1; i <= n; i++) {
        u = order[i]
        res.rows_status[i] = statuses[u]
        res.rows_num[i, 1] = u - 1
        res.rows_num[i, 2] = exp_costs[u]
        res.rows_num[i, 3] = exp_qalys[u]
        if (statuses[u] == "undominated") {
            if (frontier_pos[u] > 0) {
                tmp = frontier_pos[u]
                if (tmp > 1) {
                    prev = hull[tmp - 1]
                    inc_c = exp_costs[u] - exp_costs[prev]
                    inc_e = exp_qalys[u] - exp_qalys[prev]
                    res.rows_num[i, 4] = inc_c
                    res.rows_num[i, 5] = inc_e
                    if (inc_e > 0) {
                        res.rows_num[i, 6] = inc_c / inc_e
                    }
                    res.rows_num[i, 7] = prev - 1
                }
            } else {
                res.rows_num[i, 4] = 0.0
                res.rows_num[i, 5] = 0.0
            }
        }
    }
    return(res)
}

struct CohortRuleResult scalar run_cohort_rule(string scalar rule, string scalar disc_method)
{
    struct CohortRuleResult scalar out
    real scalar n_cycles, dt, start_age, rate_c, rate_e, alpha, gamma, beta
    real scalar soc_c, mono_c, targ_c, combo_c, acute_toll, prog_c, acute_c, rem_c
    real scalar shift, toll_shift, d, t, age_t, mu_bg, toll_t, d_toll
    real scalar disc_toll_c, undisc_toll_c, total_cost, undisc_cost, total_qaly, undisc_qaly, ly
    real matrix base_h, h_d, h_t, p_t, tolls, sc_all, su_all, occ
    real colvector nod_w, init_costs, ly_ind, exp_c, exp_e

    n_cycles = 40
    dt = 1.0
    start_age = 62.0
    rate_c = 0.03
    rate_e = 0.03
    alpha = 0.0005
    gamma = 0.085

    beta = calibrate_gompertz_makeham(78.7, alpha, gamma, 120.0)

    base_h = (
        0.00, 0.13, 0.04, 0.05, 0.02 \
        0.00, 0.00, 0.09, 0.01, 0.15 \
        0.14, 0.44, 0.00, 0.04, 0.26 \
        0.06, 0.02, 0.01, 0.00, 0.01 \
        0.00, 0.00, 0.00, 0.00, 0.00
    )

    soc_c = 4200.0
    mono_c = 8800.0
    targ_c = 15600.0
    combo_c = 26500.0
    acute_toll = 16500.0
    prog_c = 19200.0
    acute_c = acute_toll * 1.90
    rem_c = soc_c * 0.45

    tolls = J(5, 5, 0)
    tolls[1, 3] = acute_toll
    tolls[2, 3] = acute_toll * 1.15
    tolls[2, 5] = acute_toll * 0.55

    sc_all = (
        soc_c,   prog_c,                          acute_c, rem_c,        0.0 \
        mono_c,  prog_c + 0.35 * (mono_c - soc_c), acute_c, rem_c,        0.0 \
        targ_c,  prog_c + 0.45 * (targ_c - soc_c), acute_c, rem_c * 1.15, 0.0 \
        combo_c, prog_c + 0.55 * (combo_c - soc_c), acute_c, rem_c * 1.30, 0.0
    )
    su_all = (
        0.80, 0.58, 0.44, 0.90, 0.0 \
        0.81, 0.59, 0.44, 0.90, 0.0 \
        0.83, 0.61, 0.45, 0.92, 0.0 \
        0.85, 0.63, 0.45, 0.93, 0.0
    )
    init_costs = (800.0 \ 1100.0 \ 1600.0 \ 2400.0)
    ly_ind = (1.0 \ 1.0 \ 1.0 \ 1.0 \ 0.0)

    if (disc_method == "discrete_mid") {
        shift = 0.5
        toll_shift = 0.5
    } else if (disc_method == "discrete_end") {
        shift = 1.0
        toll_shift = 1.0
    } else if (disc_method == "continuous") {
        shift = 0.0
        toll_shift = 0.5
    } else {
        shift = 0.0
        toll_shift = 0.0
    }
    nod_w = nodal_weights(n_cycles, dt, rule)

    out.strat_stats = J(4, 5, 0)
    for (d = 1; d <= 4; d++) {
        h_d = base_h
        if (d == 2) {
            h_d[1, 2] = 0.13 * 0.86
            h_d[2, 5] = 0.15 * 0.90
        } else if (d == 3) {
            h_d[1, 2] = 0.13 * 0.72
            h_d[1, 4] = 0.05 * 1.25
            h_d[2, 5] = 0.15 * 0.78
        } else if (d == 4) {
            h_d[1, 2] = 0.13 * 0.58
            h_d[1, 4] = 0.05 * 1.50
            h_d[2, 5] = 0.15 * 0.66
        }

        occ = J(n_cycles + 1, 5, 0)
        occ[1, 1] = 1.0
        disc_toll_c = 0.0
        undisc_toll_c = 0.0
        for (t = 0; t <= n_cycles - 1; t++) {
            age_t = start_age + t * dt
            mu_bg = alpha + (beta / gamma) * exp(gamma * age_t) * expm1(gamma * dt) / dt
            h_t = h_d
            h_t[1::4, 5] = h_t[1::4, 5] :+ mu_bg
            p_t = competing_risk_probs(h_t, dt)
            toll_t = sum((occ[t + 1, .]' :* p_t) :* tolls)
            d_toll = (rate_c > 0 ? (1.0 + rate_c)^(-(t + toll_shift) * dt) : 1.0)
            disc_toll_c = disc_toll_c + d_toll * toll_t
            undisc_toll_c = undisc_toll_c + toll_t
            occ[t + 2, .] = occ[t + 1, .] * p_t
        }

        total_cost = init_costs[d] + state_integral(occ, sc_all[d, .]', rate_c, rule, disc_method, n_cycles, dt, nod_w, shift) + disc_toll_c
        undisc_cost = init_costs[d] + state_integral(occ, sc_all[d, .]', 0.0, rule, disc_method, n_cycles, dt, nod_w, shift) + undisc_toll_c
        total_qaly = state_integral(occ, su_all[d, .]', rate_e, rule, disc_method, n_cycles, dt, nod_w, shift)
        undisc_qaly = state_integral(occ, su_all[d, .]', 0.0, rule, disc_method, n_cycles, dt, nod_w, shift)
        ly = state_integral(occ, ly_ind, 0.0, rule, disc_method, n_cycles, dt, nod_w, shift)

        out.strat_stats[d, .] = (total_cost, total_qaly, undisc_cost, undisc_qaly, ly)
    }

    exp_c = out.strat_stats[., 1]
    exp_e = out.strat_stats[., 2]
    out.frontier = compute_frontier(exp_c, exp_e)
    return(out)
}

// =========================================================================
// NMB, CEAC/CEAF, and Opportunity-Loss EVPI
// =========================================================================

real matrix compute_nmb_table(real matrix costs, real matrix qalys, real scalar wtp, real scalar ref_idx)
{
    real scalar d, d_count, ref_mean, m_nmb, sd_nmb, nhb, p_pos
    real rowvector mean_c, mean_e
    real matrix nmb, out
    real colvector nmb_ref

    d_count = cols(costs)
    mean_c = mean(costs)
    mean_e = mean(qalys)
    nmb = wtp :* qalys :- costs
    nmb_ref = nmb[., ref_idx]
    ref_mean = wtp * mean_e[ref_idx] - mean_c[ref_idx]

    out = J(d_count, 5, .)
    for (d = 1; d <= d_count; d++) {
        m_nmb = wtp * mean_e[d] - mean_c[d]
        sd_nmb = sqrt(variance(nmb[., d]))
        nhb = (wtp > 0 ? mean_e[d] - mean_c[d] / wtp : .)
        p_pos = mean(nmb[., d] :> nmb_ref)
        out[d, 1] = m_nmb
        out[d, 2] = sd_nmb
        out[d, 3] = m_nmb - ref_mean
        out[d, 4] = nhb
        out[d, 5] = p_pos
    }
    return(out)
}

struct CeacEvpiResult scalar compute_ceac_ceaf_and_evpi(real matrix costs, real matrix qalys, real colvector wtps)
{
    struct CeacEvpiResult scalar res
    real scalar n, d_count, k, w_idx, w, opt_d, d
    real rowvector mean_c, mean_e, enmb, probs
    real matrix nmb
    real colvector max_val, winners, better, idx, opp_loss

    n = rows(costs)
    d_count = cols(costs)
    k = rows(wtps)
    mean_c = mean(costs)
    mean_e = mean(qalys)

    res.n_draws = n
    res.wtps = wtps
    res.opt_strat = J(k, 1, 0)
    res.ceaf_prob = J(k, 1, 0)
    res.ceac_probs = J(k, d_count, 0)
    res.expected_nmb = J(k, d_count, 0)
    res.evpi = J(k, 1, 0)
    res.mcse = J(k, 1, 0)

    for (w_idx = 1; w_idx <= k; w_idx++) {
        w = wtps[w_idx]
        enmb = w :* mean_e :- mean_c
        opt_d = argmax_first(enmb')
        res.expected_nmb[w_idx, .] = enmb
        res.opt_strat[w_idx] = opt_d - 1

        nmb = w :* qalys :- costs
        max_val = nmb[., 1]
        winners = J(n, 1, 1)
        for (d = 2; d <= d_count; d++) {
            better = (nmb[., d] :> max_val)
            if (any(better)) {
                idx = selectindex(better)
                max_val[idx] = nmb[idx, d]
                winners[idx] = J(rows(idx), 1, d)
            }
        }

        probs = J(1, d_count, 0)
        for (d = 1; d <= d_count; d++) {
            probs[d] = sum(winners :== d) / n
        }
        res.ceac_probs[w_idx, .] = probs
        res.ceaf_prob[w_idx] = probs[opt_d]

        opp_loss = max_val - nmb[., opt_d]
        opp_loss = opp_loss :* (opp_loss :> 0)
        res.evpi[w_idx] = mean(opp_loss)
        res.mcse[w_idx] = sqrt(variance(opp_loss) / n)
    }
    return(res)
}

// =========================================================================
// Strong-Oakley-Brennan (2014) EVPPI Helpers
// =========================================================================

real matrix standardize_active(real matrix params, real rowvector indices)
{
    real matrix sub, out
    real rowvector mu, sd, active_cols
    real scalar j, m
    sub = params[., indices]
    m = cols(sub)
    mu = mean(sub)
    sd = sqrt(diagonal(variance(sub)))'
    active_cols = selectindex(sd :> 1e-15)
    if (cols(active_cols) == 0) {
        return(J(rows(params), 0, 0))
    }
    out = J(rows(params), cols(active_cols), 0)
    for (j = 1; j <= cols(active_cols); j++) {
        out[., j] = (sub[., active_cols[j]] :- mu[active_cols[j]]) :/ sd[active_cols[j]]
    }
    return(out)
}

real matrix build_poly_design(real matrix x_std, real scalar degree)
{
    real scalar n, p, d, j1, j2, j3, col_idx, q_cols
    real matrix phi

    n = rows(x_std)
    p = cols(x_std)
    if (p == 0 || degree == 0) {
        return(J(n, 1, 1))
    }
    // Count monomials of total degree <= degree via stars-and-bars
    q_cols = round(comb(p + degree, degree))
    phi = J(n, q_cols, 1)
    col_idx = 2
    if (degree >= 1) {
        for (j1 = 1; j1 <= p; j1++) {
            phi[., col_idx] = x_std[., j1]
            col_idx++
        }
    }
    if (degree >= 2) {
        for (j1 = 1; j1 <= p; j1++) {
            for (j2 = j1; j2 <= p; j2++) {
                phi[., col_idx] = x_std[., j1] :* x_std[., j2]
                col_idx++
            }
        }
    }
    if (degree >= 3) {
        for (j1 = 1; j1 <= p; j1++) {
            for (j2 = j1; j2 <= p; j2++) {
                for (j3 = j2; j3 <= p; j3++) {
                    phi[., col_idx] = x_std[., j1] :* x_std[., j2] :* x_std[., j3]
                    col_idx++
                }
            }
        }
    }
    return(phi)
}

real scalar evppi_from_fitted(real matrix g_full)
{
    real scalar n, d_count, opt_d, d
    real rowvector g_means
    real colvector max_g, loss

    n = rows(g_full)
    d_count = cols(g_full)
    if (d_count <= 1 || n == 0) {
        return(0.0)
    }
    g_means = mean(g_full)
    opt_d = argmax_first(g_means')
    max_g = g_full[., 1]
    for (d = 2; d <= d_count; d++) {
        max_g = rowmax((max_g, g_full[., d]))
    }
    loss = max_g - g_full[., opt_d]
    loss = loss :* (loss :> 0)
    return(max((0.0, mean(loss))))
}

real rowvector compute_diag_row(real colvector y, real colvector fitted, real scalar edf, real scalar strategy_idx_0)
{
    real scalar n, y_mean, tss, rss, r2, res_df, adj_r2, gcv
    n = rows(y)
    y_mean = mean(y)
    tss = sum((y :- y_mean):^2)
    rss = sum((y :- fitted):^2)
    if (tss > 0) {
        r2 = min((1.0, max((-1.0, 1.0 - rss / tss))))
    } else {
        r2 = 0.0
    }
    res_df = max((0.0, n - edf))
    if (tss > 0 && res_df > 0 && n > 1) {
        adj_r2 = 1.0 - (rss / res_df) / (tss / (n - 1.0))
    } else {
        adj_r2 = r2
    }
    if (res_df > 1e-12) {
        gcv = n * rss / (res_df * res_df)
    } else {
        gcv = .
    }
    return((strategy_idx_0, r2, adj_r2, edf, res_df, gcv))
}

struct EvppiResult scalar compute_evppi_poly(real matrix costs, real matrix qalys,
                                             real matrix params, string rowvector param_names,
                                             real colvector wtps, real colvector evpi_vals,
                                             real rowvector indices, real scalar degree)
{
    struct EvppiResult scalar res
    real scalar n, d_count, k, q_cols, rank, w_idx, w, t_idx, d
    real matrix x_std, phi, H, R1, Q1, Q_thin, te, tc, g_e, g_c, g_full
    real rowvector tau, perm
    real colvector r_diag, y_lam, gd
    real scalar evppi_val, evpi_val

    n = rows(costs)
    d_count = cols(costs)
    k = rows(wtps)
    x_std = standardize_active(params, indices)
    phi = build_poly_design(x_std, degree)
    q_cols = cols(phi)

    H = phi
    tau = .
    R1 = .
    perm = .
    _hqrdp(H, tau, R1, perm)
    r_diag = abs(diagonal(R1))
    if (rows(r_diag) > 0 && r_diag[1] > 0) {
        rank = sum(r_diag :> (1e-12 * max((n, q_cols)) * r_diag[1]))
    } else {
        rank = 0
    }

    te = qalys[., 2::d_count] :- qalys[., 1]
    tc = costs[., 2::d_count] :- costs[., 1]
    if (rank > 0) {
        Q1 = hqrdq1(H, tau)
        Q_thin = Q1[., 1::rank]
        g_e = Q_thin * cross(Q_thin, te)
        g_c = Q_thin * cross(Q_thin, tc)
    } else {
        g_e = J(n, d_count - 1, 0)
        g_c = J(n, d_count - 1, 0)
    }

    res.param_names = param_names[indices]
    res.n_draws = n
    res.wtps = wtps
    res.evppi = J(k, 1, 0)
    res.evpi = evpi_vals
    res.ratio = J(k, 1, 0)
    res.per_wtp = EvppiDiagBlock(k, 1)

    for (w_idx = 1; w_idx <= k; w_idx++) {
        w = wtps[w_idx]
        g_full = J(n, d_count, 0)
        res.per_wtp[w_idx].diag_mat = J(d_count - 1, 6, 0)
        res.per_wtp[w_idx].penalties = J(d_count - 1, 0, 0)
        for (t_idx = 1; t_idx <= d_count - 1; t_idx++) {
            d = t_idx
            y_lam = w :* te[., t_idx] :- tc[., t_idx]
            gd = w :* g_e[., t_idx] :- g_c[., t_idx]
            g_full[., t_idx + 1] = gd
            res.per_wtp[w_idx].diag_mat[t_idx, .] = compute_diag_row(y_lam, gd, rank, d)
        }
        evppi_val = evppi_from_fitted(g_full)
        evpi_val = evpi_vals[w_idx]
        res.evppi[w_idx] = evppi_val
        res.ratio[w_idx] = (evpi_val > 0 ? evppi_val / evpi_val : 0.0)
    }
    return(res)
}

// =========================================================================
// Natural Cubic Regression Spline GAM & GCV Optimization
// =========================================================================

real colvector quantile_knots(real colvector x, real scalar n_knots)
{
    real colvector xs, raw, knots
    real scalar n, i, q, idx, lo, hi, frac, val

    n = rows(x)
    xs = sort(x, 1)
    raw = J(n_knots, 1, 0)
    for (i = 1; i <= n_knots; i++) {
        q = (i - 1) / (n_knots - 1)
        idx = q * (n - 1)
        lo = floor(idx)
        hi = ceil(idx)
        frac = idx - lo
        val = xs[lo + 1] + frac * (xs[hi + 1] - xs[lo + 1])
        raw[i] = val
    }
    knots = raw[1]
    for (i = 2; i <= n_knots; i++) {
        if (abs(raw[i] - knots[rows(knots)]) > 1e-12) {
            knots = knots \ raw[i]
        }
    }
    return(knots)
}

real matrix sum_to_zero_basis(real colvector c)
{
    real scalar k, norm_c, alpha, tau
    real colvector v
    real matrix h_mat, z

    k = rows(c)
    norm_c = norm(c)
    if (norm_c <= 1e-15) {
        z = J(k, k - 1, 0)
        for (alpha = 1; alpha <= k - 1; alpha++) {
            z[alpha, alpha] = 1.0
        }
        return(z)
    }
    alpha = (c[1] >= 0 ? -norm_c : norm_c)
    v = c
    v[1] = v[1] - alpha
    tau = 2.0 / (v' * v)
    h_mat = I(k) - tau * (v * v')
    return(h_mat[., 2::k])
}

struct SplineBlock scalar natural_cubic_spline(real colvector x, real scalar n_knots)
{
    struct SplineBlock scalar out
    real colvector knots, h, xc, idx, x_sub, a, b, ca, cb, cs
    real scalar n, k, m, l, hl
    real matrix b_tri, d_mat, f_mat, s_raw, s_mat, basis, z

    n = rows(x)
    knots = quantile_knots(x, n_knots)
    k = rows(knots)
    if (k < 4) {
        out.basis = x :- mean(x)
        out.penalty = J(1, 1, 0)
        return(out)
    }

    h = knots[2::k] :- knots[1::(k - 1)]
    m = k - 2
    b_tri = J(m, m, 0)
    d_mat = J(m, k, 0)
    for (l = 1; l <= m; l++) {
        b_tri[l, l] = (h[l] + h[l + 1]) / 3.0
        if (l + 1 <= m) {
            b_tri[l, l + 1] = h[l + 1] / 6.0
            b_tri[l + 1, l] = h[l + 1] / 6.0
        }
        d_mat[l, l] = 1.0 / h[l]
        d_mat[l, l + 1] = -(1.0 / h[l] + 1.0 / h[l + 1])
        d_mat[l, l + 2] = 1.0 / h[l + 1]
    }

    f_mat = lusolve(b_tri, d_mat)
    s_raw = d_mat' * f_mat
    s_mat = 0.5 :* (s_raw :+ s_raw')

    xc = rowmax((rowmin((x, J(n, 1, knots[k]))), J(n, 1, knots[1])))
    basis = J(n, k, 0)
    for (l = 1; l <= k - 1; l++) {
        if (l == 1) {
            idx = selectindex(xc :< knots[2])
        } else if (l == k - 1) {
            idx = selectindex(xc :>= knots[k - 1])
        } else {
            idx = selectindex((xc :>= knots[l]) :& (xc :< knots[l + 1]))
        }
        if (rows(idx) == 0) continue
        x_sub = xc[idx]
        hl = h[l]
        a = (knots[l + 1] :- x_sub) :/ hl
        b = (x_sub :- knots[l]) :/ hl
        ca = (a:^3 :- a) :* (hl * hl / 6.0)
        cb = (b:^3 :- b) :* (hl * hl / 6.0)

        basis[idx, l] = basis[idx, l] :+ a
        basis[idx, l + 1] = basis[idx, l + 1] :+ b
        if (l > 1) {
            basis[idx, .] = basis[idx, .] :+ (ca * f_mat[l - 1, .])
        }
        if (l + 1 < k) {
            basis[idx, .] = basis[idx, .] :+ (cb * f_mat[l, .])
        }
    }

    cs = colsum(basis)'
    z = sum_to_zero_basis(cs)
    out.basis = basis * z
    out.penalty = z' * s_mat * z
    return(out)
}

struct PenRootBlock {
    real scalar col_offset
    real matrix root_mat
}

struct PenRootBlock scalar build_penalty_root(real matrix s_mat, real scalar col_offset)
{
    struct PenRootBlock scalar out
    real matrix sym, V
    real rowvector lam, keep
    real scalar max_ev, i

    out.col_offset = col_offset
    sym = 0.5 :* (s_mat :+ s_mat')
    V = .
    lam = .
    symeigensystem(sym, V, lam)
    max_ev = (cols(lam) > 0 ? max(lam) : 0.0)
    if (max_ev <= 0.0) {
        out.root_mat = J(0, cols(s_mat), 0)
        return(out)
    }
    keep = selectindex(lam :> (1e-14 * max_ev))
    if (cols(keep) == 0) {
        out.root_mat = J(0, cols(s_mat), 0)
        return(out)
    }
    out.root_mat = J(cols(keep), cols(s_mat), 0)
    for (i = 1; i <= cols(keep); i++) {
        out.root_mat[i, .] = sqrt(lam[keep[i]]) :* (V[., keep[i]]')
    }
    return(out)
}

struct RidgeResult scalar qr_ridge_eval(real matrix r_mat,
                                        struct PenRootBlock colvector pen_roots,
                                        real colvector z_lam, real scalar rss_perp,
                                        real scalar n_obs, real rowvector etas,
                                        real scalar extra_rank, real matrix c_q,
                                        real scalar solve_beta)
{
    struct RidgeResult scalar res
    real scalar k_eff, q, m, pen_rows, m_rows, j, nr, nc, c0, row_off
    real scalar edf_smooth, overlap, denom
    real matrix m_aug, H_m, R_m, U_m, U_top, ut_cq
    real rowvector tau_m
    real colvector ut_z, diff_v

    k_eff = rows(r_mat)
    q = cols(r_mat)
    m = rows(pen_roots)
    pen_rows = 0
    for (j = 1; j <= m; j++) {
        pen_rows = pen_rows + rows(pen_roots[j].root_mat)
    }
    m_rows = k_eff + pen_rows + q
    m_aug = J(m_rows, q, 0)
    m_aug[1::k_eff, .] = r_mat

    row_off = k_eff + 1
    for (j = 1; j <= m; j++) {
        nr = rows(pen_roots[j].root_mat)
        nc = cols(pen_roots[j].root_mat)
        if (nr > 0 && etas[j] > 0) {
            c0 = pen_roots[j].col_offset
            m_aug[row_off::(row_off + nr - 1), c0::(c0 + nc - 1)] = sqrt(etas[j]) :* pen_roots[j].root_mat
        }
        row_off = row_off + nr
    }
    for (j = 1; j <= q; j++) {
        m_aug[row_off + j - 1, j] = 1e-6
    }

    H_m = m_aug
    tau_m = .
    R_m = .
    _hqrd(H_m, tau_m, R_m)
    U_m = hqrdq1(H_m, tau_m)
    U_top = U_m[1::k_eff, .]
    ut_z = U_top' * z_lam
    diff_v = z_lam - U_top * ut_z
    res.rss = max((0.0, rss_perp + sum(diff_v :* diff_v)))

    edf_smooth = sum(U_top :* U_top)
    if (extra_rank > 0 && cols(c_q) > 0) {
        ut_cq = U_top' * c_q
        overlap = sum(ut_cq :* ut_cq)
        res.edf = min((max((0.0, n_obs - 1.0)), max((extra_rank, extra_rank + edf_smooth - overlap))))
    } else {
        res.edf = min((min((n_obs, q)), max((0.0, edf_smooth))))
    }

    denom = n_obs - res.edf
    if (denom > 1e-12) {
        res.gcv = n_obs * res.rss / (denom * denom)
    } else {
        res.gcv = .
    }
    if (solve_beta) {
        res.beta = solveupper(R_m, ut_z)
    } else {
        res.beta = J(0, 1, 0)
    }
    return(res)
}

struct GcvOptResult scalar optimize_gcv_qr(real matrix r_mat,
                                           struct PenRootBlock colvector pen_roots,
                                           real colvector z_lam, real scalar rss_perp,
                                           real scalar n_obs,
                                           real scalar extra_rank, real matrix c_q)
{
    struct GcvOptResult scalar out
    struct RidgeResult scalar r1, r2, rc
    real scalar m, i, le, best_shared, best_gcv, golden, n_passes, pass, j
    real scalar a, b, x1, x2, f1, f2, cand
    real rowvector log_etas, trial

    m = rows(pen_roots)
    best_shared = 0.0
    best_gcv = maxdouble()
    for (i = 0; i <= 14; i++) {
        le = -12.0 + 2.0 * i
        trial = J(1, m, le)
        rc = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
        if (!missing(rc.gcv) && rc.gcv < best_gcv) {
            best_gcv = rc.gcv
            best_shared = le
        }
    }

    log_etas = J(1, m, best_shared)
    golden = 0.5 * (3.0 - sqrt(5.0))
    n_passes = (m == 1 ? 1 : 2)

    for (pass = 1; pass <= n_passes; pass++) {
        for (j = 1; j <= m; j++) {
            a = max((log_etas[j] - 4.0, -12.0))
            b = min((log_etas[j] + 4.0, 16.0))
            x1 = a + golden * (b - a)
            x2 = b - golden * (b - a)

            trial = log_etas; trial[j] = x1
            r1 = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
            f1 = (missing(r1.gcv) ? maxdouble() : r1.gcv)

            trial = log_etas; trial[j] = x2
            r2 = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
            f2 = (missing(r2.gcv) ? maxdouble() : r2.gcv)

            for (i = 1; i <= 16; i++) {
                if (f1 < f2) {
                    b = x2; x2 = x1; f2 = f1
                    x1 = a + golden * (b - a)
                    trial = log_etas; trial[j] = x1
                    r1 = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
                    f1 = (missing(r1.gcv) ? maxdouble() : r1.gcv)
                } else {
                    a = x1; x1 = x2; f1 = f2
                    x2 = b - golden * (b - a)
                    trial = log_etas; trial[j] = x2
                    r2 = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
                    f2 = (missing(r2.gcv) ? maxdouble() : r2.gcv)
                }
            }
            cand = (f1 < f2 ? x1 : x2)
            trial = log_etas; trial[j] = cand
            rc = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(trial), extra_rank, c_q, 0)
            if (!missing(rc.gcv) && rc.gcv <= best_gcv) {
                best_gcv = rc.gcv
                log_etas[j] = cand
            }
        }
    }

    rc = qr_ridge_eval(r_mat, pen_roots, z_lam, rss_perp, n_obs, exp(log_etas), extra_rank, c_q, 1)
    out.penalties = exp(log_etas)
    out.beta = rc.beta
    out.edf = rc.edf
    out.gcv = rc.gcv
    return(out)
}

struct EvppiResult scalar compute_evppi_gam(real matrix costs, real matrix qalys,
                                            real matrix params, string rowvector param_names,
                                            real colvector wtps, real colvector evpi_vals,
                                            real rowvector indices, real scalar n_knots,
                                            real scalar penalty, real scalar auto_gcv,
                                            real scalar include_interactions)
{
    struct EvppiResult scalar res
    struct SplineBlock colvector blocks, inter_m
    struct PenRootBlock colvector pen_roots
    struct RidgeResult scalar re, rc
    struct GcvOptResult scalar go
    real scalar n, d_count, k_wtps, p, m_blocks, ik, j, kk, dj, dk, a_i, b_i
    real scalar q_total, off, sz, w_idx, w, t_idx, d, fixed_edf, rss_perp
    real scalar evppi_val, evpi_val
    real matrix x_std, phi, prod, s_inter, H_phi, R_phi, Q_phi, te, tc, z_e, z_c, u_e, u_c
    real matrix g_e, g_c, g_full, empty_cq
    real rowvector tau_phi, etas_fixed
    real colvector z_lam, u_lam, y_lam, gd

    n = rows(costs)
    d_count = cols(costs)
    k_wtps = rows(wtps)
    x_std = standardize_active(params, indices)
    p = cols(x_std)

    m_blocks = p
    if (include_interactions && p >= 2 && p <= 3) {
        m_blocks = p + round(comb(p, 2))
    }
    blocks = SplineBlock(m_blocks, 1)
    for (j = 1; j <= p; j++) {
        blocks[j] = natural_cubic_spline(x_std[., j], n_knots)
    }

    if (include_interactions && p >= 2 && p <= 3) {
        ik = max((4, min((n_knots, (p == 2 ? 6 : 5)))))
        inter_m = SplineBlock(p, 1)
        for (j = 1; j <= p; j++) {
            inter_m[j] = natural_cubic_spline(x_std[., j], ik)
        }
        off = p + 1
        for (j = 1; j <= p; j++) {
            for (kk = j + 1; kk <= p; kk++) {
                dj = cols(inter_m[j].basis)
                dk = cols(inter_m[kk].basis)
                prod = J(n, dj * dk, 0)
                for (a_i = 1; a_i <= dj; a_i++) {
                    for (b_i = 1; b_i <= dk; b_i++) {
                        prod[., (a_i - 1) * dk + b_i] = inter_m[j].basis[., a_i] :* inter_m[kk].basis[., b_i]
                    }
                }
                prod = prod :- mean(prod)
                s_inter = (inter_m[j].penalty # I(dk)) + (I(dj) # inter_m[kk].penalty)
                blocks[off].basis = prod
                blocks[off].penalty = s_inter
                off++
            }
        }
    }

    q_total = 1
    for (j = 1; j <= m_blocks; j++) {
        q_total = q_total + cols(blocks[j].basis)
    }

    phi = J(n, q_total, 1)
    pen_roots = PenRootBlock(m_blocks, 1)
    off = 2
    for (j = 1; j <= m_blocks; j++) {
        sz = cols(blocks[j].basis)
        phi[., off::(off + sz - 1)] = blocks[j].basis
        pen_roots[j] = build_penalty_root(blocks[j].penalty, off)
        off = off + sz
    }

    H_phi = phi
    tau_phi = .
    R_phi = .
    _hqrd(H_phi, tau_phi, R_phi)
    Q_phi = hqrdq1(H_phi, tau_phi)

    te = qalys[., 2::d_count] :- qalys[., 1]
    tc = costs[., 2::d_count] :- costs[., 1]
    z_e = cross(Q_phi, te)
    z_c = cross(Q_phi, tc)
    u_e = te - Q_phi * z_e
    u_c = tc - Q_phi * z_c

    empty_cq = J(0, 0, 0)
    fixed_edf = 0.0
    etas_fixed = J(1, m_blocks, penalty)

    if (!auto_gcv) {
        g_e = J(n, d_count - 1, 0)
        g_c = J(n, d_count - 1, 0)
        for (t_idx = 1; t_idx <= d_count - 1; t_idx++) {
            re = qr_ridge_eval(R_phi, pen_roots, z_e[., t_idx], 0.0, n, etas_fixed, 0.0, empty_cq, 1)
            rc = qr_ridge_eval(R_phi, pen_roots, z_c[., t_idx], 0.0, n, etas_fixed, 0.0, empty_cq, 1)
            fixed_edf = re.edf
            g_e[., t_idx] = phi * re.beta
            g_c[., t_idx] = phi * rc.beta
        }
    }

    res.param_names = param_names[indices]
    res.n_draws = n
    res.wtps = wtps
    res.evppi = J(k_wtps, 1, 0)
    res.evpi = evpi_vals
    res.ratio = J(k_wtps, 1, 0)
    res.per_wtp = EvppiDiagBlock(k_wtps, 1)

    for (w_idx = 1; w_idx <= k_wtps; w_idx++) {
        w = wtps[w_idx]
        g_full = J(n, d_count, 0)
        res.per_wtp[w_idx].diag_mat = J(d_count - 1, 6, 0)
        res.per_wtp[w_idx].penalties = J(d_count - 1, m_blocks, 0)
        for (t_idx = 1; t_idx <= d_count - 1; t_idx++) {
            d = t_idx
            y_lam = w :* te[., t_idx] :- tc[., t_idx]
            if (!auto_gcv) {
                gd = w :* g_e[., t_idx] :- g_c[., t_idx]
                res.per_wtp[w_idx].diag_mat[t_idx, .] = compute_diag_row(y_lam, gd, fixed_edf, d)
                res.per_wtp[w_idx].penalties[t_idx, .] = etas_fixed
            } else {
                z_lam = w :* z_e[., t_idx] :- z_c[., t_idx]
                u_lam = w :* u_e[., t_idx] :- u_c[., t_idx]
                rss_perp = sum(u_lam :* u_lam)
                go = optimize_gcv_qr(R_phi, pen_roots, z_lam, rss_perp, n, 0.0, empty_cq)
                gd = phi * go.beta
                res.per_wtp[w_idx].diag_mat[t_idx, .] = compute_diag_row(y_lam, gd, go.edf, d)
                res.per_wtp[w_idx].penalties[t_idx, .] = go.penalties
            }
            g_full[., t_idx + 1] = gd
        }
        evppi_val = evppi_from_fitted(g_full)
        evpi_val = evpi_vals[w_idx]
        res.evppi[w_idx] = evppi_val
        res.ratio[w_idx] = (evpi_val > 0 ? evppi_val / evpi_val : 0.0)
    }
    return(res)
}

// =========================================================================
// Inducing-Point Subset-of-Regressors RBF Gaussian Process EVPPI
// =========================================================================

real matrix select_inducing_points(real matrix x, real scalar m_req)
{
    real scalar n, m, step, i
    real colvector chosen, min_d2, d2, upd, norms

    n = rows(x)
    m = max((1, min((m_req, n))))
    if (m == n) {
        return(x)
    }
    norms = rowsum(x :* x)
    chosen = J(m, 1, 0)
    chosen[1] = argmin_first(norms)
    min_d2 = J(n, 1, maxdouble())
    for (step = 2; step <= m; step++) {
        d2 = rowsum((x :- x[chosen[step - 1], .]):^2)
        upd = selectindex(d2 :< min_d2)
        if (rows(upd) > 0) {
            min_d2[upd] = d2[upd]
        }
        chosen[step] = argmax_first(min_d2)
    }
    return(x[chosen, .])
}

real scalar median_length_scale(real matrix x)
{
    real scalar n, p, sample_n, stride, ms, i, j, cnt, n_pos
    real colvector idx, dists, d_pos
    real matrix sub, diff

    n = rows(x)
    p = cols(x)
    sample_n = min((n, 250))
    stride = max((1, floor(n / sample_n)))
    ms = floor((n - 1) / stride) + 1
    if (ms > sample_n) {
        ms = sample_n
    }
    idx = 1 :+ (0::(ms - 1)) :* stride
    sub = x[idx, .]
    ms = rows(sub)
    dists = J(ms * (ms - 1) / 2, 1, 0)
    cnt = 1
    for (i = 1; i <= ms - 1; i++) {
        diff = sub[(i + 1)::ms, .] :- sub[i, .]
        d_pos = sqrt(rowsum(diff :* diff))
        dists[cnt::(cnt + rows(d_pos) - 1)] = d_pos
        cnt = cnt + rows(d_pos)
    }
    d_pos = select(dists, dists :> 0)
    n_pos = rows(d_pos)
    if (n_pos == 0) {
        return(max((1.0, sqrt(p))))
    }
    d_pos = sort(d_pos, 1)
    return(max((1e-3, d_pos[floor(n_pos / 2) + 1])))
}

struct EvppiResult scalar compute_evppi_gp_sor(real matrix costs, real matrix qalys,
                                               real matrix params, string rowvector param_names,
                                               real colvector wtps, real colvector evpi_vals,
                                               real rowvector indices, real scalar n_inducing)
{
    struct EvppiResult scalar res
    struct GcvOptResult scalar go
    struct PenRootBlock colvector pen_roots
    real scalar n, d_count, k_wtps, lin_rank, ell, inv_2ell2, m_ind, i
    real scalar w_idx, w, t_idx, d, rss_perp, evppi_val, evpi_val
    real matrix x_std, x_lin, H, R1, Q1, ql, te, tc, lin_e, lin_c, res_e, res_c
    real matrix z_ind, k_mm, k_nm, H_k, R_k, Q_k, c_q, z_e, z_c, u_e, u_c, g_full
    real rowvector tau, tau_k, perm, r_diag
    real colvector y_lam, z_lam, u_lam, gd

    n = rows(costs)
    d_count = cols(costs)
    k_wtps = rows(wtps)
    x_std = standardize_active(params, indices)
    x_lin = J(n, 1, 1), x_std

    H = x_lin
    tau = .
    R1 = .
    perm = .
    _hqrdp(H, tau, R1, perm)
    r_diag = abs(diagonal(R1))
    if (rows(r_diag) > 0 && r_diag[1] > 0) {
        lin_rank = sum(r_diag :> (1e-12 * max((n, cols(x_lin))) * r_diag[1]))
    } else {
        lin_rank = 0
    }

    te = qalys[., 2::d_count] :- qalys[., 1]
    tc = costs[., 2::d_count] :- costs[., 1]
    if (lin_rank > 0) {
        Q1 = hqrdq1(H, tau)
        ql = Q1[., 1::lin_rank]
        lin_e = ql * cross(ql, te)
        lin_c = ql * cross(ql, tc)
    } else {
        ql = J(n, 0, 0)
        lin_e = J(n, d_count - 1, 0)
        lin_c = J(n, d_count - 1, 0)
    }
    res_e = te - lin_e
    res_c = tc - lin_c

    ell = median_length_scale(x_std)
    inv_2ell2 = 0.5 / (ell * ell)
    m_ind = min((n, max((4, n_inducing))))
    z_ind = select_inducing_points(x_std, m_ind)

    k_mm = J(m_ind, m_ind, 0)
    k_nm = J(n, m_ind, 0)
    for (i = 1; i <= m_ind; i++) {
        k_mm[., i] = exp(-rowsum((z_ind :- z_ind[i, .]):^2) :* inv_2ell2)
        k_mm[i, i] = k_mm[i, i] + 1e-8
        k_nm[., i] = exp(-rowsum((x_std :- z_ind[i, .]):^2) :* inv_2ell2)
    }

    pen_roots = PenRootBlock(1, 1)
    pen_roots[1] = build_penalty_root(k_mm, 1)
    H_k = k_nm
    tau_k = .
    R_k = .
    _hqrd(H_k, tau_k, R_k)
    Q_k = hqrdq1(H_k, tau_k)
    c_q = (lin_rank > 0 ? cross(Q_k, ql) : J(cols(Q_k), 0, 0))
    z_e = cross(Q_k, res_e)
    z_c = cross(Q_k, res_c)
    u_e = res_e - Q_k * z_e
    u_c = res_c - Q_k * z_c

    res.param_names = param_names[indices]
    res.n_draws = n
    res.wtps = wtps
    res.evppi = J(k_wtps, 1, 0)
    res.evpi = evpi_vals
    res.ratio = J(k_wtps, 1, 0)
    res.per_wtp = EvppiDiagBlock(k_wtps, 1)

    for (w_idx = 1; w_idx <= k_wtps; w_idx++) {
        w = wtps[w_idx]
        g_full = J(n, d_count, 0)
        res.per_wtp[w_idx].diag_mat = J(d_count - 1, 6, 0)
        res.per_wtp[w_idx].penalties = J(d_count - 1, 1, 0)
        for (t_idx = 1; t_idx <= d_count - 1; t_idx++) {
            d = t_idx
            y_lam = w :* te[., t_idx] :- tc[., t_idx]
            z_lam = w :* z_e[., t_idx] :- z_c[., t_idx]
            u_lam = w :* u_e[., t_idx] :- u_c[., t_idx]
            rss_perp = sum(u_lam :* u_lam)
            go = optimize_gcv_qr(R_k, pen_roots, z_lam, rss_perp, n, lin_rank, c_q)
            gd = (w :* lin_e[., t_idx] :- lin_c[., t_idx]) :+ (k_nm * go.beta)
            g_full[., t_idx + 1] = gd
            res.per_wtp[w_idx].diag_mat[t_idx, .] = compute_diag_row(y_lam, gd, go.edf, d)
            res.per_wtp[w_idx].penalties[t_idx, .] = go.penalties
        }
        evppi_val = evppi_from_fitted(g_full)
        evpi_val = evpi_vals[w_idx]
        res.evppi[w_idx] = evppi_val
        res.ratio[w_idx] = (evpi_val > 0 ? evppi_val / evpi_val : 0.0)
    }
    return(res)
}

// =========================================================================
// Scale Benchmark Single Iteration Runner
// =========================================================================

struct ScaleIterResult scalar bench_scale_once(real matrix costs, real matrix qalys,
                                               real matrix params, string rowvector param_names,
                                               real colvector wtps)
{
    struct ScaleIterResult scalar out
    struct CeacEvpiResult scalar ce
    struct EvppiResult scalar ep, eg
    real colvector exp_c, exp_e, evpi_vals
    real scalar t_tot, t_voi, t_ep, t_eg, w100

    timer_clear(4)
    timer_clear(5)
    timer_clear(6)
    timer_clear(7)

    timer_on(4)
    timer_on(5)
    exp_c = mean(costs)'
    exp_e = mean(qalys)'
    out.frontier = compute_frontier(exp_c, exp_e)
    ce = compute_ceac_ceaf_and_evpi(costs, qalys, wtps)
    timer_off(5)

    evpi_vals = ce.evpi
    timer_on(6)
    ep = compute_evppi_poly(costs, qalys, params, param_names, wtps, evpi_vals, (1, 2), 3)
    timer_off(6)

    timer_on(7)
    eg = compute_evppi_gam(costs, qalys, params, param_names, wtps, evpi_vals, (1, 2), 10, 1.0, 1, 0)
    timer_off(7)
    timer_off(4)

    out.total_ms = timer_value(4)[1] * 1000.0
    out.ceac_evpi_ms = timer_value(5)[1] * 1000.0
    out.evppi_poly_ms = timer_value(6)[1] * 1000.0
    out.evppi_gam_ms = timer_value(7)[1] * 1000.0

    w100 = 11
    out.opt_100k = ce.opt_strat[w100]
    out.ceaf_100k = ce.ceaf_prob[w100]
    out.evpi_100k = ce.evpi[w100]
    out.evppi_poly_100k = ep.evppi[w100]
    out.evppi_gam_100k = eg.evppi[w100]
    return(out)
}

real matrix compute_evppi_sweep(real matrix costs, real matrix qalys,
                                real matrix params, string rowvector param_names,
                                real scalar evpi_100k)
{
    real matrix out
    real scalar p_idx, m_p
    struct EvppiResult scalar sw
    m_p = min((cols(params), 10))
    out = J(m_p, 2, 0)
    for (p_idx = 1; p_idx <= m_p; p_idx++) {
        sw = compute_evppi_poly(costs, qalys, params, param_names, (100000.0), (evpi_100k), (p_idx), 3)
        out[p_idx, 1] = sw.evppi[1]
        out[p_idx, 2] = sw.ratio[1]
    }
    return(out)
}

real rowvector scale_iter_metrics(struct ScaleIterResult scalar sr)
{
    return((sr.total_ms, sr.ceac_evpi_ms, sr.evppi_poly_ms, sr.evppi_gam_ms,
            sr.opt_100k, sr.ceaf_100k, sr.evpi_100k, sr.evppi_poly_100k, sr.evppi_gam_100k))
}

struct FrontierResult scalar scale_iter_frontier(struct ScaleIterResult scalar sr)
{
    return(sr.frontier)
}

void run_scale_warm_step(real scalar r_idx, real matrix s_costs, real matrix s_qalys,
                         real matrix s_params, string rowvector p_param_names,
                         real colvector bench_wtps,
                         real colvector w_tot, real colvector w_ceac,
                         real colvector w_poly, real colvector w_gam,
                         real rowvector last_scale_vec,
                         struct FrontierResult scalar last_scale_fr)
{
    struct ScaleIterResult scalar warm_r
    warm_r = bench_scale_once(s_costs, s_qalys, s_params, p_param_names, bench_wtps)
    last_scale_vec = scale_iter_metrics(warm_r)
    last_scale_fr = scale_iter_frontier(warm_r)
    w_tot[r_idx] = last_scale_vec[1]
    w_ceac[r_idx] = last_scale_vec[2]
    w_poly[r_idx] = last_scale_vec[3]
    w_gam[r_idx] = last_scale_vec[4]
}

real colvector ceac_evpi_values(struct CeacEvpiResult scalar ce)
{
    return(ce.evpi)
}

// =========================================================================
// JSON Serialization Builders (returned as string colvector for Stata file write)
// =========================================================================

string colvector frontier_to_json_lines(struct FrontierResult scalar fr, string rowvector s_names, string scalar pad)
{
    string colvector L
    real scalar i, n
    string scalar fi_str, comma

    fi_str = "["
    for (i = 1; i <= cols(fr.frontier_indices); i++) {
        if (i > 1) fi_str = fi_str + ", "
        fi_str = fi_str + jint(fr.frontier_indices[i])
    }
    fi_str = fi_str + "]"

    L = (pad + "{")
    L = L \ (pad + "  " + jstr("frontier_indices") + ": " + fi_str + ",")
    L = L \ (pad + "  " + jstr("rows") + ": [")
    n = rows(fr.rows_num)
    for (i = 1; i <= n; i++) {
        comma = (i < n ? "," : "")
        L = L \ (pad + "    {")
        L = L \ (pad + "      " + jstr("strategy_index") + ": " + jint(fr.rows_num[i, 1]) + ",")
        L = L \ (pad + "      " + jstr("strategy_name") + ": " + jstr(s_names[fr.rows_num[i, 1] + 1]) + ",")
        L = L \ (pad + "      " + jstr("expected_cost") + ": " + jnum(fr.rows_num[i, 2]) + ",")
        L = L \ (pad + "      " + jstr("expected_qaly") + ": " + jnum(fr.rows_num[i, 3]) + ",")
        L = L \ (pad + "      " + jstr("status") + ": " + jstr(fr.rows_status[i]) + ",")
        L = L \ (pad + "      " + jstr("incremental_cost") + ": " + jnum(fr.rows_num[i, 4]) + ",")
        L = L \ (pad + "      " + jstr("incremental_qaly") + ": " + jnum(fr.rows_num[i, 5]) + ",")
        L = L \ (pad + "      " + jstr("icer") + ": " + jnum(fr.rows_num[i, 6]) + ",")
        L = L \ (pad + "      " + jstr("comparator_index") + ": " + jint(fr.rows_num[i, 7]))
        L = L \ (pad + "    }" + comma)
    }
    L = L \ (pad + "  ]")
    L = L \ (pad + "}")
    return(L)
}

string colvector cohort_block_to_json_lines(struct CohortRuleResult scalar cr, string rowvector s_names, string scalar pad)
{
    string colvector L, fr_l
    real scalar d
    string scalar comma

    L = (pad + "{")
    L = L \ (pad + "  " + jstr("strategies") + ": [")
    for (d = 1; d <= 4; d++) {
        comma = (d < 4 ? "," : "")
        L = L \ (pad + "    {")
        L = L \ (pad + "      " + jstr("strategy_index") + ": " + jint(d - 1) + ",")
        L = L \ (pad + "      " + jstr("strategy_name") + ": " + jstr(s_names[d]) + ",")
        L = L \ (pad + "      " + jstr("total_cost") + ": " + jnum(cr.strat_stats[d, 1]) + ",")
        L = L \ (pad + "      " + jstr("total_qaly") + ": " + jnum(cr.strat_stats[d, 2]) + ",")
        L = L \ (pad + "      " + jstr("undiscounted_cost") + ": " + jnum(cr.strat_stats[d, 3]) + ",")
        L = L \ (pad + "      " + jstr("undiscounted_qaly") + ": " + jnum(cr.strat_stats[d, 4]) + ",")
        L = L \ (pad + "      " + jstr("life_years") + ": " + jnum(cr.strat_stats[d, 5]))
        L = L \ (pad + "    }" + comma)
    }
    L = L \ (pad + "  ],")
    fr_l = frontier_to_json_lines(cr.frontier, s_names, pad + "  ")
    L = L \ (pad + "  " + jstr("frontier") + ": {")
    L = L \ fr_l[2::rows(fr_l)]
    L = L \ (pad + "}")
    return(L)
}

string colvector evppi_to_json_lines(struct EvppiResult scalar ev, string scalar pad)
{
    string colvector L
    real scalar i, w_idx, d_idx, p_idx, m_diag, m_pen
    string scalar p_str, pen_str, c_pt, c_dg

    p_str = "["
    for (i = 1; i <= cols(ev.param_names); i++) {
        if (i > 1) p_str = p_str + ", "
        p_str = p_str + jstr(ev.param_names[i])
    }
    p_str = p_str + "]"

    L = (pad + "{")
    L = L \ (pad + "  " + jstr("parameter_names") + ": " + p_str + ",")
    L = L \ (pad + "  " + jstr("n_draws") + ": " + jint(ev.n_draws) + ",")
    L = L \ (pad + "  " + jstr("points") + ": [")
    for (w_idx = 1; w_idx <= rows(ev.wtps); w_idx++) {
        c_pt = (w_idx < rows(ev.wtps) ? "," : "")
        L = L \ (pad + "    {")
        L = L \ (pad + "      " + jstr("wtp") + ": " + jnum(ev.wtps[w_idx]) + ",")
        L = L \ (pad + "      " + jstr("evppi") + ": " + jnum(ev.evppi[w_idx]) + ",")
        L = L \ (pad + "      " + jstr("evpi") + ": " + jnum(ev.evpi[w_idx]) + ",")
        L = L \ (pad + "      " + jstr("evppi_to_evpi_ratio") + ": " + jnum(ev.ratio[w_idx]) + ",")
        L = L \ (pad + "      " + jstr("standard_error") + ": null,")
        L = L \ (pad + "      " + jstr("cv_evppi") + ": null,")
        L = L \ (pad + "      " + jstr("diagnostics") + ": [")
        m_diag = rows(ev.per_wtp[w_idx].diag_mat)
        m_pen = cols(ev.per_wtp[w_idx].penalties)
        for (d_idx = 1; d_idx <= m_diag; d_idx++) {
            c_dg = (d_idx < m_diag ? "," : "")
            pen_str = "["
            for (p_idx = 1; p_idx <= m_pen; p_idx++) {
                if (p_idx > 1) pen_str = pen_str + ", "
                pen_str = pen_str + jnum(ev.per_wtp[w_idx].penalties[d_idx, p_idx])
            }
            pen_str = pen_str + "]"
            L = L \ (pad + "        {")
            L = L \ (pad + "          " + jstr("strategy_index") + ": " + jint(ev.per_wtp[w_idx].diag_mat[d_idx, 1]) + ",")
            L = L \ (pad + "          " + jstr("r_squared") + ": " + jnum(ev.per_wtp[w_idx].diag_mat[d_idx, 2]) + ",")
            L = L \ (pad + "          " + jstr("adj_r_squared") + ": " + jnum(ev.per_wtp[w_idx].diag_mat[d_idx, 3]) + ",")
            L = L \ (pad + "          " + jstr("edf") + ": " + jnum(ev.per_wtp[w_idx].diag_mat[d_idx, 4]) + ",")
            L = L \ (pad + "          " + jstr("residual_df") + ": " + jnum(ev.per_wtp[w_idx].diag_mat[d_idx, 5]) + ",")
            L = L \ (pad + "          " + jstr("gcv_score") + ": " + jnum(ev.per_wtp[w_idx].diag_mat[d_idx, 6]) + ",")
            L = L \ (pad + "          " + jstr("selected_penalties") + ": " + pen_str)
            L = L \ (pad + "        }" + c_dg)
        }
        L = L \ (pad + "      ]")
        L = L \ (pad + "    }" + c_pt)
    }
    L = L \ (pad + "  ]")
    L = L \ (pad + "}")
    return(L)
}

string colvector build_all_json(
    string scalar stata_ver,
    real scalar parity_ms_val,
    real scalar parity_compute_ms,
    real colvector w_tot,
    real colvector w_ceac,
    real colvector w_poly,
    real colvector w_gam,
    real colvector timer_runs,
    real scalar cold_ms,
    real scalar scale_load_val,
    real scalar scale_n,
    real scalar scale_p,
    real rowvector last_scale_vec,
    struct FrontierResult scalar last_scale_fr,
    real scalar st_mean_cost0,
    real scalar st_sd_nmb2_100k,
    real scalar st_reg_r2,
    real scalar st_reg_adj_r2,
    real scalar p_n_draws,
    real scalar p_n_strat,
    real scalar p_n_param,
    string rowvector p_s_names,
    string rowvector cohort_s_names,
    string rowvector p_param_names,
    struct CohortRuleResult scalar c_none,
    struct CohortRuleResult scalar c_hcc,
    struct CohortRuleResult scalar c_lt,
    struct CohortRuleResult scalar c_simp,
    struct FrontierResult scalar psa_fr,
    real matrix nmb_100k,
    struct CeacEvpiResult scalar ceac_evpi,
    struct EvppiResult scalar ev_poly_p0,
    struct EvppiResult scalar ev_gam_fix,
    struct EvppiResult scalar ev_gam_gcv,
    struct EvppiResult scalar ev_poly_j01,
    struct EvppiResult scalar ev_gam_j01,
    struct EvppiResult scalar ev_gp_j01,
    real matrix ev_sweep)
{
    string colvector J, sfr, blk, pfr
    real scalar scale_ms_med, scale_timer_med, d, i
    string scalar cma

    scale_ms_med = median_vec(w_tot)
    scale_timer_med = median_vec(timer_runs)

    J = ("{")
    J = J \ ("  " + jstr("engine") + ": " + jstr("StataNow 19.5 SE") + ",")
    J = J \ ("  " + jstr("stata_version") + ": " + jstr(stata_ver) + ",")
    J = J \ ("  " + jstr("parity_ms") + ": " + jnum(parity_ms_val) + ",")
    J = J \ ("  " + jstr("parity_compute_ms") + ": " + jnum(parity_compute_ms) + ",")
    J = J \ ("  " + jstr("scale_ms_median") + ": " + jnum(scale_ms_med) + ",")
    J = J \ ("  " + jstr("scale_timer_ms_median") + ": " + jnum(scale_timer_med) + ",")
    J = J \ ("  " + jstr("scale_runs_ms") + ": [" + jnum(w_tot[1]) + ", " + jnum(w_tot[2]) + ", " + jnum(w_tot[3]) + "],")
    J = J \ ("  " + jstr("scale_cold_ms") + ": " + jnum(cold_ms) + ",")
    J = J \ ("  " + jstr("scale_csv_load_ms") + ": " + jnum(scale_load_val) + ",")
    J = J \ ("  " + jstr("scale_n") + ": " + jint(scale_n) + ",")
    J = J \ ("  " + jstr("scale_p") + ": " + jint(scale_p) + ",")
    J = J \ ("  " + jstr("scale_stage_medians_ms") + ": {")
    J = J \ ("    " + jstr("ceac_evpi") + ": " + jnum(median_vec(w_ceac)) + ",")
    J = J \ ("    " + jstr("evppi_poly") + ": " + jnum(median_vec(w_poly)) + ",")
    J = J \ ("    " + jstr("evppi_gam") + ": " + jnum(median_vec(w_gam)))
    J = J \ ("  },")
    J = J \ ("  " + jstr("scale_key_estimates") + ": {")
    J = J \ ("    " + jstr("optimal_strategy_100k") + ": " + jint(last_scale_vec[5]) + ",")
    J = J \ ("    " + jstr("ceaf_100k") + ": " + jnum(last_scale_vec[6]) + ",")
    J = J \ ("    " + jstr("evpi_100k") + ": " + jnum(last_scale_vec[7]) + ",")
    J = J \ ("    " + jstr("evppi_poly_100k") + ": " + jnum(last_scale_vec[8]) + ",")
    J = J \ ("    " + jstr("evppi_gam_100k") + ": " + jnum(last_scale_vec[9]) + ",")
    sfr = frontier_to_json_lines(last_scale_fr, p_s_names, "    ")
    J = J \ ("    " + jstr("frontier") + ": {")
    J = J \ sfr[2::rows(sfr)]
    J = J \ ("  },")
    J = J \ ("  " + jstr("stata_builtin_checks") + ": {")
    J = J \ ("    " + jstr("summarize_mean_cost_0") + ": " + jnum(st_mean_cost0) + ",")
    J = J \ ("    " + jstr("summarize_sd_nmb2_100k") + ": " + jnum(st_sd_nmb2_100k) + ",")
    J = J \ ("    " + jstr("regress_inmb2_poly3_r2") + ": " + jnum(st_reg_r2) + ",")
    J = J \ ("    " + jstr("regress_inmb2_poly3_adj_r2") + ": " + jnum(st_reg_adj_r2))
    J = J \ ("  },")

    J = J \ ("  " + jstr("parity_metrics") + ": {")
    J = J \ ("    " + jstr("n_draws") + ": " + jint(p_n_draws) + ",")
    J = J \ ("    " + jstr("n_strategies") + ": " + jint(p_n_strat) + ",")
    J = J \ ("    " + jstr("n_parameters") + ": " + jint(p_n_param) + ",")
    J = J \ ("    " + jstr("elapsed_ms") + ": " + jnum(parity_ms_val) + ",")

    J = J \ ("    " + jstr("deterministic_cohort_parity") + ": {")
    blk = cohort_block_to_json_lines(c_none, cohort_s_names, "      ")
    J = J \ ("      " + jstr("none_discrete_start") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = cohort_block_to_json_lines(c_hcc, cohort_s_names, "      ")
    J = J \ ("      " + jstr("half_cycle_discrete_start") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = cohort_block_to_json_lines(c_lt, cohort_s_names, "      ")
    J = J \ ("      " + jstr("life_table_continuous") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = cohort_block_to_json_lines(c_simp, cohort_s_names, "      ")
    J = J \ ("      " + jstr("simpson_continuous") + ": {")
    J = J \ blk[2::rows(blk)]
    J = J \ ("    },")

    pfr = frontier_to_json_lines(psa_fr, p_s_names, "    ")
    J = J \ ("    " + jstr("psa_frontier") + ": {")
    J = J \ pfr[2::rows(pfr)]
    J[rows(J)] = J[rows(J)] + ","

    J = J \ ("    " + jstr("nmb_100k") + ": [")
    for (d = 1; d <= 4; d++) {
        cma = (d < 4 ? "," : "")
        J = J \ ("      {")
        J = J \ ("        " + jstr("strategy_index") + ": " + jint(d - 1) + ",")
        J = J \ ("        " + jstr("strategy_name") + ": " + jstr(p_s_names[d]) + ",")
        J = J \ ("        " + jstr("wtp") + ": " + jnum(100000.0) + ",")
        J = J \ ("        " + jstr("mean_nmb") + ": " + jnum(nmb_100k[d, 1]) + ",")
        J = J \ ("        " + jstr("sd_nmb") + ": " + jnum(nmb_100k[d, 2]) + ",")
        J = J \ ("        " + jstr("mean_inmb") + ": " + jnum(nmb_100k[d, 3]) + ",")
        J = J \ ("        " + jstr("mean_nhb") + ": " + jnum(nmb_100k[d, 4]) + ",")
        J = J \ ("        " + jstr("prob_inmb_positive") + ": " + jnum(nmb_100k[d, 5]))
        J = J \ ("      }" + cma)
    }
    J = J \ ("    ],")

    J = J \ ("    " + jstr("ceac_ceaf") + ": {")
    J = J \ ("      " + jstr("n_draws") + ": " + jint(ceac_evpi.n_draws) + ",")
    J = J \ ("      " + jstr("strategy_names") + ": [" + jstr("Strategy_0") + ", " + jstr("Strategy_1") + ", " + jstr("Strategy_2") + ", " + jstr("Strategy_3") + "],")
    J = J \ ("      " + jstr("points") + ": [")
    for (i = 1; i <= rows(ceac_evpi.wtps); i++) {
        cma = (i < rows(ceac_evpi.wtps) ? "," : "")
        J = J \ ("        {")
        J = J \ ("          " + jstr("wtp") + ": " + jnum(ceac_evpi.wtps[i]) + ",")
        J = J \ ("          " + jstr("optimal_strategy") + ": " + jint(ceac_evpi.opt_strat[i]) + ",")
        J = J \ ("          " + jstr("ceaf_prob") + ": " + jnum(ceac_evpi.ceaf_prob[i]) + ",")
        J = J \ ("          " + jstr("ceac_probs") + ": [" + jnum(ceac_evpi.ceac_probs[i, 1]) + ", " + jnum(ceac_evpi.ceac_probs[i, 2]) + ", " + jnum(ceac_evpi.ceac_probs[i, 3]) + ", " + jnum(ceac_evpi.ceac_probs[i, 4]) + "],")
        J = J \ ("          " + jstr("expected_nmb") + ": [" + jnum(ceac_evpi.expected_nmb[i, 1]) + ", " + jnum(ceac_evpi.expected_nmb[i, 2]) + ", " + jnum(ceac_evpi.expected_nmb[i, 3]) + ", " + jnum(ceac_evpi.expected_nmb[i, 4]) + "]")
        J = J \ ("        }" + cma)
    }
    J = J \ ("      ]")
    J = J \ ("    },")

    J = J \ ("    " + jstr("evpi") + ": {")
    J = J \ ("      " + jstr("n_draws") + ": " + jint(ceac_evpi.n_draws) + ",")
    J = J \ ("      " + jstr("points") + ": [")
    for (i = 1; i <= rows(ceac_evpi.wtps); i++) {
        cma = (i < rows(ceac_evpi.wtps) ? "," : "")
        J = J \ ("        {")
        J = J \ ("          " + jstr("wtp") + ": " + jnum(ceac_evpi.wtps[i]) + ",")
        J = J \ ("          " + jstr("evpi") + ": " + jnum(ceac_evpi.evpi[i]) + ",")
        J = J \ ("          " + jstr("mcse") + ": " + jnum(ceac_evpi.mcse[i]) + ",")
        J = J \ ("          " + jstr("optimal_strategy") + ": " + jint(ceac_evpi.opt_strat[i]) + ",")
        J = J \ ("          " + jstr("population_evpi") + ": null")
        J = J \ ("        }" + cma)
    }
    J = J \ ("      ]")
    J = J \ ("    },")

    J = J \ ("    " + jstr("evppi") + ": {")

    blk = evppi_to_json_lines(ev_poly_p0, "      ")
    J = J \ ("      " + jstr("poly_deg3_param0") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = evppi_to_json_lines(ev_gam_fix, "      ")
    J = J \ ("      " + jstr("gam_fixed_eta1_param0") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = evppi_to_json_lines(ev_gam_gcv, "      ")
    J = J \ ("      " + jstr("gam_auto_gcv_param0") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = evppi_to_json_lines(ev_poly_j01, "      ")
    J = J \ ("      " + jstr("poly_deg3_joint01") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = evppi_to_json_lines(ev_gam_j01, "      ")
    J = J \ ("      " + jstr("gam_auto_gcv_joint01") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    blk = evppi_to_json_lines(ev_gp_j01, "      ")
    J = J \ ("      " + jstr("gp_sor_joint01") + ": {")
    J = J \ blk[2::rows(blk)]
    J[rows(J)] = J[rows(J)] + ","

    J = J \ ("      " + jstr("single_param_sweep_100k") + ": [")
    for (i = 1; i <= rows(ev_sweep); i++) {
        cma = (i < rows(ev_sweep) ? "," : "")
        J = J \ ("        {")
        J = J \ ("          " + jstr("param_index") + ": " + jint(i - 1) + ",")
        J = J \ ("          " + jstr("param_name") + ": " + jstr(p_param_names[i]) + ",")
        J = J \ ("          " + jstr("evppi_100k") + ": " + jnum(ev_sweep[i, 1]) + ",")
        J = J \ ("          " + jstr("evppi_to_evpi_ratio") + ": " + jnum(ev_sweep[i, 2]))
        J = J \ ("        }" + cma)
    }
    J = J \ ("      ]")
    J = J \ ("    }")
    J = J \ ("  }")
    J = J \ ("}")
    return(J)
}

end

// =========================================================================
// PART 1: Load and time parity.csv + Built-in Stata checks
// =========================================================================

timer on 1
import delimited using "benchmarks/data/parity.csv", clear

mata:
parity_data = st_data(., ("cost_0", "cost_1", "cost_2", "cost_3", ///
    "qaly_0", "qaly_1", "qaly_2", "qaly_3", ///
    "hr_targeted", "hr_combo", "cost_targeted", "cost_combo", "cost_acute_toll", ///
    "u_stable", "u_progressed", "dir_prog_share", "dir_acute_share", "dir_rem_share"))
p_costs = parity_data[., 1::4]
p_qalys = parity_data[., 5::8]
p_params = parity_data[., 9::18]
p_s_names = ("Strategy_0", "Strategy_1", "Strategy_2", "Strategy_3")
cohort_s_names = ("Standard of Care", "Monotherapy (Gen-1)", "Targeted Therapy", "Combination Regimen")
p_param_names = ("hr_targeted", "hr_combo", "cost_targeted", "cost_combo", "cost_acute_toll", ///
                 "u_stable", "u_progressed", "dir_prog_share", "dir_acute_share", "dir_rem_share")
parity_wtps = (0.0 \ 50000.0 \ 100000.0 \ 150000.0 \ 200000.0)

timer_clear(3)
timer_on(3)

c_none = run_cohort_rule("none", "discrete_start")
c_hcc  = run_cohort_rule("half_cycle", "discrete_start")
c_lt   = run_cohort_rule("life_table", "continuous")
c_simp = run_cohort_rule("simpson", "continuous")

psa_fr = compute_frontier(mean(p_costs)', mean(p_qalys)')
nmb_100k = compute_nmb_table(p_costs, p_qalys, 100000.0, 1)
ceac_evpi = compute_ceac_ceaf_and_evpi(p_costs, p_qalys, parity_wtps)
evpi_vals = ceac_evpi_values(ceac_evpi)

ev_poly_p0   = compute_evppi_poly(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1), 3)
ev_gam_fix   = compute_evppi_gam(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1), 10, 1.0, 0, 0)
ev_gam_gcv   = compute_evppi_gam(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1), 10, 1.0, 1, 0)
ev_poly_j01  = compute_evppi_poly(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1, 2), 3)
ev_gam_j01   = compute_evppi_gam(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1, 2), 8, 1.0, 1, 1)
ev_gp_j01    = compute_evppi_gp_sor(p_costs, p_qalys, p_params, p_param_names, parity_wtps, evpi_vals, (1, 2), 80)
ev_sweep     = compute_evppi_sweep(p_costs, p_qalys, p_params, p_param_names, evpi_vals[3])

timer_off(3)
parity_compute_ms = timer_value(3)[1] * 1000.0
end
timer off 1

// Built-in Stata cross-checks on parity.csv (summarize + regress)
quietly summarize cost_0
scalar st_mean_cost0 = r(mean)
quietly gen double nmb2_100k = 100000.0 * qaly_2 - cost_2
quietly gen double nmb0_100k = 100000.0 * qaly_0 - cost_0
quietly gen double inmb2_100k = nmb2_100k - nmb0_100k
quietly summarize nmb2_100k
scalar st_sd_nmb2_100k = r(sd)
quietly summarize hr_targeted
quietly gen double z_hr = (hr_targeted - r(mean)) / r(sd)
quietly regress inmb2_100k c.z_hr##c.z_hr##c.z_hr
scalar st_reg_inmb2_r2 = e(r2)
scalar st_reg_inmb2_adj_r2 = e(r2_a)

// =========================================================================
// PART 2: Load and time scale.csv (100,000 draws, 1 cold + 3 warm runs)
// =========================================================================

timer clear 3
timer on 3
import delimited using "benchmarks/data/scale.csv", clear
timer off 3

mata:
scale_data = st_data(., ("cost_0", "cost_1", "cost_2", "cost_3", ///
    "qaly_0", "qaly_1", "qaly_2", "qaly_3", ///
    "hr_targeted", "hr_combo", "cost_targeted", "cost_combo", "cost_acute_toll", ///
    "u_stable", "u_progressed", "dir_prog_share", "dir_acute_share", "dir_rem_share"))
s_costs = scale_data[., 1::4]
s_qalys = scale_data[., 5::8]
s_params = scale_data[., 9::18]
bench_wtps = (0::20) :* 10000.0

cold_vec = scale_iter_metrics(bench_scale_once(s_costs, s_qalys, s_params, p_param_names, bench_wtps))
w_tot = J(3, 1, 0)
w_ceac = J(3, 1, 0)
w_poly = J(3, 1, 0)
w_gam = J(3, 1, 0)
last_scale_vec = J(1, 9, 0)
last_scale_fr = compute_frontier(mean(s_costs)', mean(s_qalys)')
end

// Time 3 warm runs via timer 2
timer clear 2
scalar sc_w1 = 0
scalar sc_w2 = 0
scalar sc_w3 = 0

forvalues r = 1/3 {
    timer clear 2
    timer on 2
    mata: run_scale_warm_step(`r', s_costs, s_qalys, s_params, p_param_names, bench_wtps, w_tot, w_ceac, w_poly, w_gam, last_scale_vec, last_scale_fr)
    timer off 2
    quietly timer list 2
    scalar sc_w`r' = r(t2) * 1000.0
}

// =========================================================================
// PART 3: Assemble JSON lines in Mata and write via Stata file write
// =========================================================================

quietly timer list 1
scalar parity_total_ms = r(t1) * 1000.0
quietly timer list 3
scalar scale_csv_load_ms = r(t3) * 1000.0

mata:
stata_ver = strofreal(c("stata_version"))
parity_ms_val = st_numscalar("parity_total_ms")
scale_load_val = st_numscalar("scale_csv_load_ms")
timer_runs = (st_numscalar("sc_w1") \ st_numscalar("sc_w2") \ st_numscalar("sc_w3"))

J = build_all_json(
    stata_ver, parity_ms_val, parity_compute_ms,
    w_tot, w_ceac, w_poly, w_gam, timer_runs,
    cold_vec[1], scale_load_val, rows(s_costs), cols(s_params),
    last_scale_vec, last_scale_fr,
    st_numscalar("st_mean_cost0"), st_numscalar("st_sd_nmb2_100k"),
    st_numscalar("st_reg_inmb2_r2"), st_numscalar("st_reg_inmb2_adj_r2"),
    rows(p_costs), cols(p_costs), cols(p_params),
    p_s_names, cohort_s_names, p_param_names,
    c_none, c_hcc, c_lt, c_simp,
    psa_fr, nmb_100k, ceac_evpi,
    ev_poly_p0, ev_gam_fix, ev_gam_gcv,
    ev_poly_j01, ev_gam_j01, ev_gp_j01, ev_sweep
)

st_numscalar("json_nlines", rows(J))
end

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
local n_json = scalar(json_nlines)
quietly forvalues i = 1/`n_json' {
    mata: st_local("jline", J[`i'])
    file write fh `"`macval(jline)'"' _n
}
file close fh

display as text "StataNow 19.5 SE benchmark complete: parity_ms=" %10.2f scalar(parity_total_ms)
exit, clear
