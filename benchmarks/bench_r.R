#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for markovcea-rs.
#
# Implements from first principles (matching docs/MATH_SPEC.md & bench_python.py):
#   1. Gompertz-Makeham calibration to life expectancy e0 (stats::integrate + stats::uniroot).
#   2. Time-varying 5-state, 4-strategy, 40-cycle Markov cohort model across all 4 cycle
#      correction & discounting conventions:
#        - none_discrete_start
#        - half_cycle_discrete_start
#        - life_table_continuous
#        - simpson_continuous
#   3. Efficiency frontier (strict dominance + Andrew's lower convex hull) and ICERs.
#   4. NMB / INMB / NHB summaries, vectorized CEAC/CEAF, and opportunity-loss exact EVPI.
#   5. Strong, Oakley & Brennan (2014, MDM) regression-based EVPPI:
#        - Multivariate polynomial OLS via column-pivoted Householder QR (degree 3)
#        - Penalized natural cubic regression spline GAM (Wood 2017) with sum-to-zero
#          identifiability, optional tensor-product interaction, and GCV smoothing selection
#        - Inducing-point Subset-of-Regressors RBF Gaussian Process with linear mean & GCV
#   6. Scale benchmark on scale.csv (100,000 matched draws, 21 WTP thresholds, frontier +
#      CEAC/CEAF + EVPI + EVPPI poly deg 3 + EVPPI GAM auto-GCV).
#
# Uses ONLY preinstalled R packages: base, stats, utils, data.table (no install.packages(),
# no jsonlite). Writes valid JSON with full IEEE-754 precision to benchmarks/r_results.json.

suppressPackageStartupMessages({
  library(stats)
  library(utils)
  library(data.table)
})

# ---------------------------------------------------------------------------
# Path & CLI argument handling
# ---------------------------------------------------------------------------

get_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_flag[1L]), mustWork = FALSE)
    return(normalizePath(file.path(dirname(script_path), ".."), mustWork = FALSE))
  }
  cwd <- normalizePath(getwd(), mustWork = FALSE)
  if (!file.exists(file.path(cwd, "benchmarks", "data", "parity.csv")) &&
      file.exists(file.path(cwd, "data", "parity.csv"))) {
    return(normalizePath(file.path(cwd, ".."), mustWork = FALSE))
  }
  cwd
}

parse_cli_args <- function(repo_root) {
  cfg <- list(
    parity_input = file.path(repo_root, "benchmarks", "data", "parity.csv"),
    scale_input  = file.path(repo_root, "benchmarks", "data", "scale.csv"),
    output       = file.path(repo_root, "benchmarks", "r_results.json"),
    runs         = 3L
  )
  args <- commandArgs(trailingOnly = TRUE)
  i <- 1L
  while (i <= length(args)) {
    key <- args[i]
    if (key %in% c("--parity-input", "--scale-input", "--output", "--runs") && i < length(args)) {
      val <- args[i + 1L]
      if (key == "--parity-input") cfg$parity_input <- val
      if (key == "--scale-input")  cfg$scale_input  <- val
      if (key == "--output")       cfg$output       <- val
      if (key == "--runs")         cfg$runs         <- as.integer(val)
      i <- i + 2L
    } else {
      i <- i + 1L
    }
  }
  if (is.na(cfg$runs) || cfg$runs < 1L) cfg$runs <- 3L
  cfg
}

# ---------------------------------------------------------------------------
# Minimal dependency-free JSON serializer (base R only, full f64 precision)
# ---------------------------------------------------------------------------

as_json_array <- function(x) {
  structure(x, class = "json_array")
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x) || length(x) == 0L) return("null")
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (is.na(x) || !is.finite(x)) return("null")
    # Preserve exact IEEE-754 double round-trip precision
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  stop(sprintf("Unsupported scalar JSON type: %s", typeof(x)))
}

to_json <- function(x, indent = 0L) {
  pad <- strrep("  ", indent)
  pad_in <- strrep("  ", indent + 1L)

  if (is.null(x)) return("null")

  if (inherits(x, "json_array")) {
    un <- unclass(x)
    n <- length(un)
    if (n == 0L) return("[]")
    if (is.list(un)) {
      items <- vapply(un, function(el) to_json(el, indent + 1L), character(1L))
      if (all(nchar(items) < 60L) && !any(grepl("\n", items, fixed = TRUE))) {
        return(paste0("[", paste(items, collapse = ", "), "]"))
      }
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad, "]"))
    }
    items <- vapply(seq_len(n), function(k) json_format_scalar(un[k]), character(1L))
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }

  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      n <- length(x)
      if (n == 0L) return("[]")
      items <- vapply(x, function(el) to_json(el, indent + 1L), character(1L))
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad, "]"))
    }
    if (length(x) == 0L) return("{}")
    pairs <- character(length(x))
    for (k in seq_along(x)) {
      pairs[k] <- paste0(pad_in, json_escape_string(nms[k]), ": ", to_json(x[[k]], indent + 1L))
    }
    return(paste0("{\n", paste(pairs, collapse = ",\n"), "\n", pad, "}"))
  }

  if (length(x) == 1L) {
    return(json_format_scalar(x))
  }
  if (length(x) == 0L) {
    return("[]")
  }
  items <- vapply(seq_along(x), function(k) json_format_scalar(x[k]), character(1L))
  paste0("[", paste(items, collapse = ", "), "]")
}

# ---------------------------------------------------------------------------
# Constants matching benchmarks/bench_python.py exactly
# ---------------------------------------------------------------------------

PARITY_WTPS <- c(0.0, 50000.0, 100000.0, 150000.0, 200000.0)
BENCH_WTPS  <- seq(0.0, 200000.0, by = 10000.0)

CANONICAL_CAL <- list(
  life_expectancy_e0        = 78.7,
  life_expectancy_se        = 1.5,
  annual_drug_cost_soc      = 4200.0,
  annual_drug_cost_mono     = 8800.0,
  annual_drug_cost_targeted = 15600.0,
  annual_drug_cost_combo    = 26500.0,
  drug_cost_cv              = 0.16,
  acute_toll_cost           = 16500.0,
  progressed_annual_cost    = 19200.0
)

STRATEGY_NAMES <- c(
  "Standard of Care",
  "Monotherapy (Gen-1)",
  "Targeted Therapy",
  "Combination Regimen"
)

# ---------------------------------------------------------------------------
# CSV loading via data.table::fread()
# ---------------------------------------------------------------------------

load_matched_psa_csv <- function(path) {
  if (!file.exists(path)) {
    stop(sprintf("Input CSV not found: %s", path))
  }
  dt <- data.table::fread(path, data.table = TRUE, showProgress = FALSE)
  cols <- names(dt)
  cols_lower <- tolower(cols)

  extract_indexed <- function(prefix) {
    pat <- paste0("^", prefix, "_([0-9]+)$")
    matched <- grep(pat, cols_lower)
    if (length(matched) == 0L) return(list(idx = integer(0L), names = character(0L)))
    nums <- as.integer(sub(pat, "\\1", cols_lower[matched]))
    ord <- order(nums)
    list(idx = nums[ord], names = cols[matched[ord]])
  }

  cost_info <- extract_indexed("cost")
  qaly_info <- extract_indexed("qaly")
  if (length(cost_info$idx) < 2L || !identical(cost_info$idx, qaly_info$idx)) {
    stop(sprintf("Invalid matched PSA CSV schema in %s", path))
  }

  used <- c(cost_info$names, qaly_info$names)
  skip_lower <- c("draw", "draw_id", "iter", "iteration", "sim", "sim_id", "id", "row")
  param_names <- cols[!(cols %in% used) & !(cols_lower %in% skip_lower)]
  strategy_names <- sprintf("Strategy_%d", cost_info$idx)

  costs <- as.matrix(dt[, cost_info$names, with = FALSE])
  qalys <- as.matrix(dt[, qaly_info$names, with = FALSE])
  storage.mode(costs) <- "double"
  storage.mode(qalys) <- "double"

  if (length(param_names) > 0L) {
    params <- as.matrix(dt[, param_names, with = FALSE])
    storage.mode(params) <- "double"
  } else {
    params <- matrix(0.0, nrow = nrow(costs), ncol = 0L)
  }

  list(
    costs          = costs,
    qalys          = qalys,
    params         = params,
    strategy_names = strategy_names,
    param_names    = param_names
  )
}

# ---------------------------------------------------------------------------
# Gompertz-Makeham calibration & Markov cohort model
# ---------------------------------------------------------------------------

calibrate_gompertz_makeham <- function(target_e0, alpha = 0.0005, gamma = 0.085, max_age = 120.0) {
  resid <- function(u) {
    beta <- exp(u)
    surv <- function(x) {
      gx <- gamma * x
      out <- numeric(length(x))
      ok_gx <- gx <= 700.0
      if (any(ok_gx)) {
        xx <- x[ok_gx]
        h <- alpha * xx + (beta / gamma) * expm1(gx[ok_gx])
        ok_h <- h <= 745.0
        tmp <- numeric(length(xx))
        if (any(ok_h)) {
          tmp[ok_h] <- exp(-h[ok_h])
        }
        out[ok_gx] <- tmp
      }
      out
    }
    e0 <- stats::integrate(
      surv,
      lower = 0.0,
      upper = max_age,
      rel.tol = 1e-13,
      abs.tol = 1e-13,
      subdivisions = 500L
    )$value
    e0 - target_e0
  }

  u0 <- min(10.0, max(-40.0, log(gamma * exp(-gamma * target_e0))))
  lo <- u0
  hi <- u0
  while (resid(lo) <= 0.0) lo <- lo - 2.0
  while (resid(hi) >= 0.0) hi <- hi + 2.0

  root <- stats::uniroot(resid, lower = lo, upper = hi, tol = 1e-13, maxiter = 200L)$root
  exp(root)
}

competing_risk_probs <- function(hazards, dt) {
  s <- nrow(hazards)
  probs <- matrix(0.0, nrow = s, ncol = s)
  for (i in seq_len(s)) {
    h_tot <- sum(hazards[i, ]) - hazards[i, i]
    x <- h_tot * dt
    if (x > 1e-8) {
      scale <- -expm1(-x) / x
    } else {
      scale <- 1.0 - 0.5 * x + (x * x) / 6.0 - (x^3) / 24.0 + (x^4) / 120.0
    }
    probs[i, ] <- hazards[i, ] * (dt * scale)
    probs[i, i] <- exp(-x)
  }
  probs
}

build_base_model_specs <- function(cal) {
  base_h <- rbind(
    c(0.00, 0.13, 0.04, 0.05, 0.02),
    c(0.00, 0.00, 0.09, 0.01, 0.15),
    c(0.14, 0.44, 0.00, 0.04, 0.26),
    c(0.06, 0.02, 0.01, 0.00, 0.01),
    c(0.00, 0.00, 0.00, 0.00, 0.00)
  )

  mono_h <- base_h
  mono_h[1L, 2L] <- 0.13 * 0.86
  mono_h[2L, 5L] <- 0.15 * 0.90

  targ_h <- base_h
  targ_h[1L, 2L] <- 0.13 * 0.72
  targ_h[1L, 4L] <- 0.05 * 1.25
  targ_h[2L, 5L] <- 0.15 * 0.78

  combo_h <- base_h
  combo_h[1L, 2L] <- 0.13 * 0.58
  combo_h[1L, 4L] <- 0.05 * 1.50
  combo_h[2L, 5L] <- 0.15 * 0.66

  soc_c      <- cal$annual_drug_cost_soc
  mono_c     <- cal$annual_drug_cost_mono
  targ_c     <- cal$annual_drug_cost_targeted
  combo_c    <- cal$annual_drug_cost_combo
  acute_toll <- cal$acute_toll_cost
  prog_c     <- cal$progressed_annual_cost
  acute_c    <- acute_toll * 1.90
  rem_c      <- soc_c * 0.45

  tolls <- matrix(0.0, nrow = 5L, ncol = 5L)
  tolls[1L, 3L] <- acute_toll
  tolls[2L, 3L] <- acute_toll * 1.15
  tolls[2L, 5L] <- acute_toll * 0.55

  state_costs <- list(
    c(soc_c,   prog_c,                          acute_c, rem_c,        0.0),
    c(mono_c,  prog_c + 0.35 * (mono_c - soc_c),  acute_c, rem_c,        0.0),
    c(targ_c,  prog_c + 0.45 * (targ_c - soc_c),  acute_c, rem_c * 1.15, 0.0),
    c(combo_c, prog_c + 0.55 * (combo_c - soc_c), acute_c, rem_c * 1.30, 0.0)
  )
  state_utils <- list(
    c(0.80, 0.58, 0.44, 0.90, 0.0),
    c(0.81, 0.59, 0.44, 0.90, 0.0),
    c(0.83, 0.61, 0.45, 0.92, 0.0),
    c(0.85, 0.63, 0.45, 0.93, 0.0)
  )
  init_costs <- c(800.0, 1100.0, 1600.0, 2400.0)

  list(
    hazards     = list(base_h, mono_h, targ_h, combo_h),
    state_costs = state_costs,
    state_utils = state_utils,
    init_costs  = init_costs,
    tolls       = tolls
  )
}

nodal_weights <- function(n_cycles, dt, rule) {
  w <- numeric(n_cycles + 1L)
  if (rule == "none") {
    w[seq_len(n_cycles)] <- dt
  } else if (rule %in% c("half_cycle", "life_table")) {
    w[1L] <- 0.5 * dt
    if (n_cycles >= 2L) w[2L:n_cycles] <- dt
    w[n_cycles + 1L] <- 0.5 * dt
  } else if (rule == "simpson") {
    if (n_cycles == 1L) {
      w[] <- 0.5 * dt
    } else if (n_cycles %% 2L == 0L) {
      w[1L] <- dt / 3.0
      w[n_cycles + 1L] <- dt / 3.0
      w[seq(2L, n_cycles, by = 2L)] <- 4.0 * dt / 3.0
      if (n_cycles >= 4L) {
        w[seq(3L, n_cycles - 1L, by = 2L)] <- 2.0 * dt / 3.0
      }
    } else {
      split <- n_cycles - 3L
      split_r <- split + 1L
      if (split >= 2L) {
        w[1L] <- w[1L] + dt / 3.0
        w[split_r] <- w[split_r] + dt / 3.0
        w[seq(2L, split_r - 1L, by = 2L)] <- w[seq(2L, split_r - 1L, by = 2L)] + 4.0 * dt / 3.0
        if (split >= 4L) {
          w[seq(3L, split_r - 2L, by = 2L)] <- w[seq(3L, split_r - 2L, by = 2L)] + 2.0 * dt / 3.0
        }
      }
      w[split_r]      <- w[split_r]      + 3.0 * dt / 8.0
      w[split_r + 1L] <- w[split_r + 1L] + 9.0 * dt / 8.0
      w[split_r + 2L] <- w[split_r + 2L] + 9.0 * dt / 8.0
      w[n_cycles + 1L] <- w[n_cycles + 1L] + 3.0 * dt / 8.0
    }
  } else {
    stop(sprintf("Unknown cycle correction rule: %s", rule))
  }
  w
}

continuous_cycle_weight <- function(rate, dt, k) {
  if (rate == 0.0) return(rep(dt, length(k)))
  delta <- log1p(rate)
  x <- delta * dt
  expm1_div <- if (x > 1e-8) {
    -expm1(-x) / x
  } else {
    1.0 - 0.5 * x + (x * x) / 6.0 - (x^3) / 24.0
  }
  exp(-delta * k * dt) * dt * expm1_div
}

# ---------------------------------------------------------------------------
# Efficiency frontier (strict dominance + Andrew's lower convex hull)
# ---------------------------------------------------------------------------

compute_frontier <- function(s_idx_vec, s_name_vec, cost_vec, qaly_vec) {
  n <- length(s_idx_vec)

  # Exact comparator ordering matching bench_python.py (ties <= 1e-15)
  order_idx <- seq_len(n)
  if (n > 1L) {
    # Insertion sort preserves exact custom comparator semantics for small D
    for (i in 2L:n) {
      key <- order_idx[i]
      j <- i - 1L
      while (j >= 1L) {
        cur <- order_idx[j]
        ea <- qaly_vec[cur]; ca <- cost_vec[cur]; ia <- s_idx_vec[cur]
        eb <- qaly_vec[key]; cb <- cost_vec[key]; ib <- s_idx_vec[key]
        gt <- if (abs(ea - eb) <= 1e-15) {
          if (abs(ca - cb) <= 1e-15) ia > ib else ca > cb
        } else {
          ea > eb
        }
        if (gt) {
          order_idx[j + 1L] <- cur
          j <- j - 1L
        } else {
          break
        }
      }
      order_idx[j + 1L] <- key
    }
  }

  statuses <- rep("undominated", n)
  for (j in order_idx) {
    ej <- qaly_vec[j]; cj <- cost_vec[j]
    for (i in order_idx) {
      if (i == j) next
      ei <- qaly_vec[i]; ci <- cost_vec[i]
      if (ei >= ej && ci <= cj && (ei > ej || ci < cj)) {
        statuses[j] <- "strictly_dominated"
        break
      }
    }
  }

  hull <- integer(0L)
  ties_t <- integer(0L)
  ties_anchor <- integer(0L)

  for (u in order_idx) {
    if (statuses[u] != "undominated") next
    if (length(hull) >= 1L) {
      last <- hull[length(hull)]
      if (abs(qaly_vec[u] - qaly_vec[last]) <= 1e-15 && abs(cost_vec[u] - cost_vec[last]) <= 1e-15) {
        ties_t <- c(ties_t, u)
        ties_anchor <- c(ties_anchor, last)
        next
      }
    }
    while (length(hull) >= 2L) {
      a <- hull[length(hull) - 1L]
      b <- hull[length(hull)]
      lhs <- (cost_vec[b] - cost_vec[a]) * (qaly_vec[u] - qaly_vec[b])
      rhs <- (cost_vec[u] - cost_vec[b]) * (qaly_vec[b] - qaly_vec[a])
      if (lhs >= rhs) {
        popped <- hull[length(hull)]
        hull <- hull[-length(hull)]
        statuses[popped] <- "extendedly_dominated"
        if (length(ties_t) > 0L) {
          for (ti in seq_along(ties_t)) {
            if (ties_anchor[ti] == popped) {
              statuses[ties_t[ti]] <- "extendedly_dominated"
            }
          }
        }
      } else {
        break
      }
    }
    hull <- c(hull, u)
  }

  rows <- vector("list", n)
  for (r_i in seq_len(n)) {
    idx <- order_idx[r_i]
    st <- statuses[idx]
    inc_c <- NULL
    inc_e <- NULL
    icer <- NULL
    comp <- NULL
    if (st == "undominated") {
      pos <- match(idx, hull)
      if (!is.na(pos)) {
        if (pos > 1L) {
          prev <- hull[pos - 1L]
          inc_c <- cost_vec[idx] - cost_vec[prev]
          inc_e <- qaly_vec[idx] - qaly_vec[prev]
          icer <- if (inc_e > 0.0) inc_c / inc_e else NULL
          comp <- as.integer(s_idx_vec[prev])
        }
      } else {
        inc_c <- 0.0
        inc_e <- 0.0
      }
    }
    rows[[r_i]] <- list(
      strategy_index   = as.integer(s_idx_vec[idx]),
      strategy_name    = s_name_vec[idx],
      expected_cost    = cost_vec[idx],
      expected_qaly    = qaly_vec[idx],
      status           = st,
      incremental_cost = inc_c,
      incremental_qaly = inc_e,
      icer             = icer,
      comparator_index = comp
    )
  }

  list(
    frontier_indices = as_json_array(as.integer(s_idx_vec[hull])),
    rows             = as_json_array(rows)
  )
}

run_cohort_rule <- function(
    cal,
    rule,
    disc_method,
    n_cycles = 40L,
    dt = 1.0,
    start_age = 62.0,
    rate_c = 0.03,
    rate_e = 0.03,
    alpha = 0.0005,
    gamma = 0.085) {
  beta <- calibrate_gompertz_makeham(cal$life_expectancy_e0, alpha = alpha, gamma = gamma, max_age = 120.0)
  specs <- build_base_model_specs(cal)
  ly_ind <- c(1.0, 1.0, 1.0, 1.0, 0.0)

  k_nodes <- seq(0, n_cycles, by = 1)
  t_idx   <- seq(0, n_cycles - 1L, by = 1)
  shift_map <- c(discrete_start = 0.0, discrete_mid = 0.5, discrete_end = 1.0, continuous = 0.0)
  toll_map  <- c(discrete_start = 0.0, discrete_mid = 0.5, discrete_end = 1.0, continuous = 0.5)
  shift      <- unname(shift_map[disc_method])
  toll_shift <- unname(toll_map[disc_method])
  nodal_w    <- nodal_weights(n_cycles, dt, rule)

  state_integral <- function(occ, payoff, rate) {
    flows <- as.numeric(occ %*% payoff)
    if (rule == "none") {
      w <- if (disc_method == "continuous") {
        continuous_cycle_weight(rate, dt, t_idx)
      } else {
        dt * (1.0 + rate)^(-(t_idx + shift) * dt)
      }
      return(sum(w * flows[seq_len(n_cycles)]))
    }
    if (rule == "life_table") {
      mid <- 0.5 * (flows[seq_len(n_cycles)] + flows[seq_len(n_cycles) + 1L])
      w <- if (disc_method == "continuous") {
        continuous_cycle_weight(rate, dt, t_idx)
      } else {
        dt * (1.0 + rate)^(-(t_idx + shift) * dt)
      }
      return(sum(w * mid))
    }
    disc <- if (rate > 0.0) (1.0 + rate)^(-(k_nodes + shift) * dt) else rep(1.0, n_cycles + 1L)
    sum(nodal_w * disc * flows)
  }

  strategies_out <- vector("list", 4L)
  ec_vec <- numeric(4L)
  ee_vec <- numeric(4L)

  for (d in seq_len(4L)) {
    occ <- matrix(0.0, nrow = n_cycles + 1L, ncol = 5L)
    occ[1L, 1L] <- 1.0
    disc_toll_c <- 0.0
    undisc_toll_c <- 0.0
    base_hd <- specs$hazards[[d]]

    for (t in seq_len(n_cycles)) {
      t0 <- t - 1L
      age_t <- start_age + t0 * dt
      mu_bg <- alpha + (beta / gamma) * exp(gamma * age_t) * expm1(gamma * dt) / dt
      h_t <- base_hd
      h_t[1L:4L, 5L] <- h_t[1L:4L, 5L] + mu_bg
      p_t <- competing_risk_probs(h_t, dt)
      # Vector * matrix multiplies column-major: element (i, j) = occ[t, i] * p_t[i, j]
      toll_t <- sum((occ[t, ] * p_t) * specs$tolls)
      d_toll <- if (rate_c > 0.0) (1.0 + rate_c)^(-(t0 + toll_shift) * dt) else 1.0
      disc_toll_c <- disc_toll_c + d_toll * toll_t
      undisc_toll_c <- undisc_toll_c + toll_t
      occ[t + 1L, ] <- as.numeric(occ[t, , drop = FALSE] %*% p_t)
    }

    total_cost  <- specs$init_costs[d] + state_integral(occ, specs$state_costs[[d]], rate_c) + disc_toll_c
    undisc_cost <- specs$init_costs[d] + state_integral(occ, specs$state_costs[[d]], 0.0) + undisc_toll_c
    total_qaly  <- state_integral(occ, specs$state_utils[[d]], rate_e)
    undisc_qaly <- state_integral(occ, specs$state_utils[[d]], 0.0)
    life_years  <- state_integral(occ, ly_ind, 0.0)

    ec_vec[d] <- total_cost
    ee_vec[d] <- total_qaly
    strategies_out[[d]] <- list(
      strategy_index    = as.integer(d - 1L),
      strategy_name     = STRATEGY_NAMES[d],
      total_cost        = total_cost,
      total_qaly        = total_qaly,
      undiscounted_cost = undisc_cost,
      undiscounted_qaly = undisc_qaly,
      life_years        = life_years
    )
  }

  list(
    strategies = as_json_array(strategies_out),
    frontier   = compute_frontier(0L:3L, STRATEGY_NAMES, ec_vec, ee_vec)
  )
}

# ---------------------------------------------------------------------------
# NMB, CEAC/CEAF, and exact opportunity-loss EVPI
# ---------------------------------------------------------------------------

compute_nmb <- function(costs, qalys, strategy_names, wtp, ref = 1L) {
  d_count <- ncol(costs)
  mean_c <- colMeans(costs)
  mean_e <- colMeans(qalys)
  nmb <- wtp * qalys - costs
  nmb_ref <- nmb[, ref]
  ref_mean <- wtp * mean_e[ref] - mean_c[ref]

  out <- vector("list", d_count)
  for (d in seq_len(d_count)) {
    m_nmb <- wtp * mean_e[d] - mean_c[d]
    out[[d]] <- list(
      strategy_index     = as.integer(d - 1L),
      strategy_name      = strategy_names[d],
      wtp                = as.numeric(wtp),
      mean_nmb           = m_nmb,
      sd_nmb             = stats::sd(nmb[, d]),
      mean_inmb          = m_nmb - ref_mean,
      mean_nhb           = if (wtp > 0.0) mean_e[d] - mean_c[d] / wtp else NULL,
      prob_inmb_positive = mean(nmb[, d] > nmb_ref)
    )
  }
  as_json_array(out)
}

compute_ceac_ceaf_and_evpi <- function(costs, qalys, strategy_names, wtps) {
  n <- nrow(costs)
  d_count <- ncol(costs)
  mean_c <- colMeans(costs)
  mean_e <- colMeans(qalys)
  row_seq <- seq_len(n)
  inv_n <- 1.0 / as.numeric(n)
  inv_sqrt_n <- 1.0 / sqrt(as.numeric(n))

  n_w <- length(wtps)
  ceac_points <- vector("list", n_w)
  evpi_points <- vector("list", n_w)

  for (wi in seq_len(n_w)) {
    w <- as.numeric(wtps[wi])
    enmb <- w * mean_e - mean_c
    opt_d <- which.max(enmb) # lowest index on ties

    nmb <- w * qalys - costs
    # max.col(..., ties.method = "first") matches np.argmax lowest-index tie-breaking
    winners <- max.col(nmb, ties.method = "first")
    counts <- tabulate(winners, nbins = d_count)
    probs <- as.numeric(counts) * inv_n

    max_nmb <- nmb[cbind(row_seq, winners)]
    opp_loss <- pmax(0.0, max_nmb - nmb[, opt_d])
    evpi_val <- mean(opp_loss)
    mcse_val <- stats::sd(opp_loss) * inv_sqrt_n

    ceac_points[[wi]] <- list(
      wtp              = w,
      optimal_strategy = as.integer(opt_d - 1L),
      ceaf_prob        = probs[opt_d],
      ceac_probs       = as_json_array(probs),
      expected_nmb     = as_json_array(enmb)
    )
    evpi_points[[wi]] <- list(
      wtp              = w,
      evpi             = evpi_val,
      mcse             = mcse_val,
      optimal_strategy = as.integer(opt_d - 1L),
      population_evpi  = NULL
    )
  }

  list(
    ceac = list(
      n_draws        = as.integer(n),
      strategy_names = as_json_array(strategy_names),
      points         = as_json_array(ceac_points)
    ),
    evpi = list(
      n_draws = as.integer(n),
      points  = as_json_array(evpi_points)
    )
  )
}

# ---------------------------------------------------------------------------
# Strong, Oakley & Brennan (2014) regression-based EVPPI
# ---------------------------------------------------------------------------

standardize_active <- function(params, indices) {
  sub <- params[, indices, drop = FALSE]
  mu <- colMeans(sub)
  sd_v <- apply(sub, 2L, stats::sd)
  active <- is.finite(sd_v) & (sd_v > 1e-15)
  if (!any(active)) {
    return(matrix(0.0, nrow = nrow(params), ncol = 0L))
  }
  sub_a <- sub[, active, drop = FALSE]
  mu_a <- mu[active]
  sd_a <- sd_v[active]
  out <- sweep(sub_a, 2L, mu_a, "-")
  sweep(out, 2L, sd_a, "/")
}

poly_exponents <- function(p, degree) {
  out <- list()
  cur <- integer(p)

  rec <- function(dim_i, rem) {
    if (dim_i == p) {
      cur[dim_i] <<- rem
      out[[length(out) + 1L]] <<- cur
      cur[dim_i] <<- 0L
      return(invisible(NULL))
    }
    for (e in seq.int(rem, 0L, by = -1L)) {
      cur[dim_i] <<- e
      rec(dim_i + 1L, rem - e)
    }
    cur[dim_i] <<- 0L
  }

  for (total_deg in 0L:degree) {
    rec(1L, total_deg)
  }
  out
}

evppi_from_fitted <- function(g_full) {
  n <- nrow(g_full)
  d_count <- ncol(g_full)
  if (d_count <= 1L || n == 0L) return(0.0)
  opt_d <- which.max(colMeans(g_full))
  winners <- max.col(g_full, ties.method = "first")
  row_max <- g_full[cbind(seq_len(n), winners)]
  loss <- pmax(0.0, row_max - g_full[, opt_d])
  max(0.0, mean(loss))
}

fit_diagnostics <- function(y, fitted, edf, strategy_index_0, penalties) {
  n <- length(y)
  y_mean <- mean(y)
  tss <- sum((y - y_mean)^2)
  rss <- sum((y - fitted)^2)
  r2 <- if (tss > 0.0) min(1.0, max(-1.0, 1.0 - rss / tss)) else 0.0
  res_df <- max(0.0, as.numeric(n) - edf)
  adj_r2 <- if (tss > 0.0 && res_df > 0.0 && n > 1L) {
    1.0 - (rss / res_df) / (tss / as.numeric(n - 1L))
  } else {
    r2
  }
  gcv <- if (res_df > 1e-12) as.numeric(n) * rss / (res_df * res_df) else Inf
  list(
    strategy_index     = as.integer(strategy_index_0),
    r_squared          = r2,
    adj_r_squared      = adj_r2,
    edf                = as.numeric(edf),
    residual_df        = as.numeric(res_df),
    gcv_score          = gcv,
    selected_penalties = as_json_array(as.numeric(penalties))
  )
}

extract_targets_inmb <- function(costs, qalys) {
  d_count <- ncol(costs)
  target_d <- 2L:d_count
  te <- qalys[, target_d, drop = FALSE] - qalys[, 1L]
  tc <- costs[, target_d, drop = FALSE] - costs[, 1L]
  list(te = te, tc = tc, target_d = target_d)
}

compute_evppi_poly <- function(costs, qalys, params, param_names, wtps, evpi_vals, indices, degree = 3L) {
  n <- nrow(costs)
  d_count <- ncol(costs)
  x_std <- standardize_active(params, indices)
  p <- ncol(x_std)
  exps <- poly_exponents(p, degree)
  q_cols <- length(exps)

  phi <- matrix(1.0, nrow = n, ncol = q_cols)
  for (ci in seq_len(q_cols)) {
    exp_v <- exps[[ci]]
    val <- rep(1.0, n)
    for (j in seq_len(p)) {
      e <- exp_v[j]
      if (e > 0L) {
        val <- val * (x_std[, j]^e)
      }
    }
    phi[, ci] <- val
  }

  qr_obj <- qr(phi, LAPACK = TRUE)
  r_mat <- qr.R(qr_obj)
  r_diag <- abs(diag(r_mat))
  rank <- if (length(r_diag) > 0L && r_diag[1L] > 0.0) {
    sum(r_diag > (1e-12 * max(n, q_cols) * r_diag[1L]))
  } else {
    0L
  }
  q_thin <- qr.Q(qr_obj)[, seq_len(rank), drop = FALSE]

  tgt <- extract_targets_inmb(costs, qalys)
  te <- tgt$te; tc <- tgt$tc; target_d <- tgt$target_d
  g_e <- q_thin %*% crossprod(q_thin, te)
  g_c <- q_thin %*% crossprod(q_thin, tc)

  n_w <- length(wtps)
  n_t <- length(target_d)
  points <- vector("list", n_w)
  for (wi in seq_len(n_w)) {
    w <- as.numeric(wtps[wi])
    g_full <- matrix(0.0, nrow = n, ncol = d_count)
    diags <- vector("list", n_t)
    for (ti in seq_len(n_t)) {
      d <- target_d[ti]
      y_lam <- w * te[, ti] - tc[, ti]
      gd <- w * g_e[, ti] - g_c[, ti]
      g_full[, d] <- gd
      diags[[ti]] <- fit_diagnostics(y_lam, gd, as.numeric(rank), d - 1L, numeric(0L))
    }
    evppi_v <- evppi_from_fitted(g_full)
    evpi_v <- evpi_vals[wi]
    points[[wi]] <- list(
      wtp                 = w,
      evppi               = evppi_v,
      evpi                = evpi_v,
      evppi_to_evpi_ratio = if (evpi_v > 0.0) evppi_v / evpi_v else 0.0,
      standard_error      = NULL,
      cv_evppi            = NULL,
      diagnostics         = as_json_array(diags)
    )
  }

  list(
    parameter_names = as_json_array(param_names[indices]),
    n_draws         = as.integer(n),
    points          = as_json_array(points)
  )
}

quantile_knots <- function(x, n_knots) {
  qs <- seq(0.0, 1.0, length.out = n_knots)
  raw <- as.numeric(stats::quantile(x, probs = qs, names = FALSE, type = 7L))
  knots <- raw[1L]
  for (k in 2L:length(raw)) {
    if (abs(raw[k] - knots[length(knots)]) > 1e-12) {
      knots <- c(knots, raw[k])
    }
  }
  knots
}

sum_to_zero_basis <- function(c_vec) {
  k <- length(c_vec)
  norm_c <- sqrt(sum(c_vec * c_vec))
  if (norm_c <= 1e-15) {
    z <- matrix(0.0, nrow = k, ncol = k - 1L)
    diag(z) <- 1.0
    return(z)
  }
  alpha <- if (c_vec[1L] >= 0.0) -norm_c else norm_c
  v <- c_vec
  v[1L] <- v[1L] - alpha
  tau <- 2.0 / sum(v * v)
  h_mat <- diag(k) - tau * tcrossprod(v)
  h_mat[, -1L, drop = FALSE]
}

natural_cubic_spline <- function(x, n_knots) {
  # Wood (2017, Ch. 5.3) cardinal natural cubic regression spline + exact penalty
  n <- length(x)
  knots <- quantile_knots(x, n_knots)
  k <- length(knots)
  if (k < 4L) {
    xc <- matrix(x - mean(x), ncol = 1L)
    return(list(basis = xc, penalty = matrix(0.0, nrow = 1L, ncol = 1L)))
  }

  h <- diff(knots)
  m <- k - 2L
  b_tri <- matrix(0.0, nrow = m, ncol = m)
  for (l in seq_len(m)) {
    b_tri[l, l] <- (h[l] + h[l + 1L]) / 3.0
    if (l < m) {
      b_tri[l, l + 1L] <- h[l + 1L] / 6.0
      b_tri[l + 1L, l] <- h[l + 1L] / 6.0
    }
  }

  d_mat <- matrix(0.0, nrow = m, ncol = k)
  for (l in seq_len(m)) {
    d_mat[l, l]      <- 1.0 / h[l]
    d_mat[l, l + 1L] <- -(1.0 / h[l] + 1.0 / h[l + 1L])
    d_mat[l, l + 2L] <- 1.0 / h[l + 1L]
  }

  f_mat <- solve(b_tri, d_mat)
  s_raw <- crossprod(d_mat, f_mat)
  s_mat <- 0.5 * (s_raw + t(s_raw))

  xc <- pmin(pmax(x, knots[1L]), knots[k])
  l_idx <- findInterval(xc, knots, rightmost.closed = TRUE, all.inside = TRUE)
  hl <- h[l_idx]
  a <- (knots[l_idx + 1L] - xc) / hl
  b <- (xc - knots[l_idx]) / hl
  ca <- (a * a * a - a) * (hl * hl) / 6.0
  cb <- (b * b * b - b) * (hl * hl) / 6.0

  basis <- matrix(0.0, nrow = n, ncol = k)
  row_idx <- seq_len(n)
  pos_l <- cbind(row_idx, l_idx)
  pos_r <- cbind(row_idx, l_idx + 1L)
  basis[pos_l] <- basis[pos_l] + a
  basis[pos_r] <- basis[pos_r] + b

  mask_prev <- l_idx > 1L
  if (any(mask_prev)) {
    basis[mask_prev, ] <- basis[mask_prev, , drop = FALSE] +
      ca[mask_prev] * f_mat[l_idx[mask_prev] - 1L, , drop = FALSE]
  }
  mask_next <- (l_idx + 1L) < k
  if (any(mask_next)) {
    basis[mask_next, ] <- basis[mask_next, , drop = FALSE] +
      cb[mask_next] * f_mat[l_idx[mask_next], , drop = FALSE]
  }

  z <- sum_to_zero_basis(colSums(basis))
  list(basis = basis %*% z, penalty = crossprod(z, s_mat %*% z))
}

QR_RIDGE_JITTER_SQRT <- 1e-6

# Reduced QR decomposition returning orthonormal Q and column-order-preserving R
# such that Q %*% R == mat (even when mat is rank-deficient or ill-conditioned).
qr_unpivoted_thin <- function(mat) {
  qr_obj <- qr(mat, LAPACK = TRUE)
  q_mat <- qr.Q(qr_obj)
  r_piv <- qr.R(qr_obj)
  inv_piv <- order(qr_obj$pivot)
  list(Q = q_mat, R = r_piv[, inv_piv, drop = FALSE])
}

penalty_root <- function(s_mat) {
  sym <- 0.5 * (s_mat + t(s_mat))
  eg <- eigen(sym, symmetric = TRUE)
  max_ev <- if (length(eg$values) > 0L) max(eg$values) else 0.0
  if (max_ev <= 0.0) {
    return(matrix(0.0, nrow = 0L, ncol = nrow(s_mat)))
  }
  keep <- which(eg$values > (1e-14 * max_ev))
  if (length(keep) == 0L) {
    return(matrix(0.0, nrow = 0L, ncol = nrow(s_mat)))
  }
  sqrt(eg$values[keep]) * t(eg$vectors[, keep, drop = FALSE])
}

qr_ridge_eval <- function(
    r_mat,
    pen_roots,
    col_offsets,
    z_lam,
    rss_perp,
    n_obs,
    etas,
    extra_rank = 0.0,
    c_q = NULL,
    solve_beta = FALSE) {
  k_eff <- nrow(r_mat)
  q <- ncol(r_mat)
  pen_rows <- sum(vapply(pen_roots, nrow, integer(1L)))
  m_rows <- k_eff + pen_rows + q
  m_aug <- matrix(0.0, nrow = m_rows, ncol = q)
  m_aug[seq_len(k_eff), ] <- r_mat

  row_off <- k_eff + 1L
  for (j in seq_along(pen_roots)) {
    blk <- pen_roots[[j]]
    nr <- nrow(blk)
    if (nr > 0L && etas[j] > 0.0) {
      c0 <- col_offsets[j]
      m_aug[row_off:(row_off + nr - 1L), c0:(c0 + ncol(blk) - 1L)] <- sqrt(etas[j]) * blk
    }
    row_off <- row_off + nr
  }
  for (j in seq_len(q)) {
    m_aug[row_off + j - 1L, j] <- QR_RIDGE_JITTER_SQRT
  }

  qr_m <- qr(m_aug, LAPACK = TRUE)
  u_mat <- qr.Q(qr_m)
  t_mat <- qr.R(qr_m)
  u_top <- u_mat[seq_len(k_eff), , drop = FALSE]
  u_top_t_z <- as.numeric(crossprod(u_top, z_lam))
  diff_v <- z_lam - as.numeric(u_top %*% u_top_t_z)
  rss <- max(0.0, rss_perp + sum(diff_v * diff_v))

  edf_smooth <- sum(u_top * u_top)
  if (extra_rank > 0.0 && !is.null(c_q) && length(c_q) > 0L) {
    overlap <- sum(crossprod(u_top, c_q)^2)
    edf <- min(max(0.0, as.numeric(n_obs - 1L)), max(extra_rank, extra_rank + edf_smooth - overlap))
  } else {
    edf <- min(min(as.numeric(n_obs), as.numeric(q)), max(0.0, edf_smooth))
  }

  denom <- as.numeric(n_obs) - edf
  gcv <- if (denom > 1e-12) (as.numeric(n_obs) * rss) / (denom * denom) else Inf
  beta <- if (solve_beta) {
    b_piv <- as.numeric(backsolve(t_mat, u_top_t_z))
    b_out <- numeric(q)
    b_out[qr_m$pivot] <- b_piv
    b_out
  } else {
    NULL
  }
  list(beta = beta, rss = rss, edf = edf, gcv = gcv)
}

optimize_gcv_qr <- function(
    r_mat,
    pen_roots,
    col_offsets,
    z_lam,
    rss_perp,
    n_obs,
    extra_rank = 0.0,
    c_q = NULL) {
  m <- length(pen_roots)

  eval_at <- function(log_etas, solve_beta = FALSE) {
    qr_ridge_eval(
      r_mat,
      pen_roots,
      col_offsets,
      z_lam,
      rss_perp,
      n_obs,
      exp(log_etas),
      extra_rank = extra_rank,
      c_q = c_q,
      solve_beta = solve_beta
    )
  }

  grid <- seq(-12.0, 16.0, length.out = 15L)
  best_shared <- 0.0
  best_gcv <- Inf
  for (le in grid) {
    gcv_v <- eval_at(rep(le, m))$gcv
    if (gcv_v < best_gcv) {
      best_gcv <- gcv_v
      best_shared <- le
    }
  }

  log_etas <- rep(best_shared, m)
  golden <- 0.5 * (3.0 - sqrt(5.0))
  n_passes <- if (m == 1L) 1L else 2L

  for (pass in seq_len(n_passes)) {
    for (j in seq_len(m)) {
      a <- max(log_etas[j] - 4.0, -12.0)
      b <- min(log_etas[j] + 4.0, 16.0)
      x1 <- a + golden * (b - a)
      x2 <- b - golden * (b - a)
      trial <- log_etas
      trial[j] <- x1
      f1 <- eval_at(trial)$gcv
      trial[j] <- x2
      f2 <- eval_at(trial)$gcv
      for (iter in seq_len(16L)) {
        if (f1 < f2) {
          b <- x2; x2 <- x1; f2 <- f1
          x1 <- a + golden * (b - a)
          trial[j] <- x1
          f1 <- eval_at(trial)$gcv
        } else {
          a <- x1; x1 <- x2; f1 <- f2
          x2 <- b - golden * (b - a)
          trial[j] <- x2
          f2 <- eval_at(trial)$gcv
        }
      }
      cand <- if (f1 < f2) x1 else x2
      trial[j] <- cand
      cand_gcv <- eval_at(trial)$gcv
      if (cand_gcv <= best_gcv) {
        best_gcv <- cand_gcv
        log_etas[j] <- cand
      }
    }
  }

  final_res <- eval_at(log_etas, solve_beta = TRUE)
  list(etas = exp(log_etas), beta = final_res$beta, edf = final_res$edf, gcv = final_res$gcv)
}

compute_evppi_gam <- function(
    costs,
    qalys,
    params,
    param_names,
    wtps,
    evpi_vals,
    indices,
    n_knots = 10L,
    penalty = 1.0,
    auto_gcv = TRUE,
    include_interactions = FALSE) {
  n <- nrow(costs)
  d_count <- ncol(costs)
  x_std <- standardize_active(params, indices)
  p <- ncol(x_std)

  blocks_b <- list()
  blocks_s <- list()
  for (j in seq_len(p)) {
    sp <- natural_cubic_spline(x_std[, j], n_knots)
    blocks_b[[j]] <- sp$basis
    blocks_s[[j]] <- sp$penalty
  }

  if (include_interactions && p >= 2L && p <= 3L) {
    ik <- max(4L, min(n_knots, if (p == 2L) 6L else 5L))
    inter_m <- lapply(seq_len(p), function(j) natural_cubic_spline(x_std[, j], ik))
    for (j in seq_len(p - 1L)) {
      for (k in (j + 1L):p) {
        bj <- inter_m[[j]]$basis; sj <- inter_m[[j]]$penalty
        bk <- inter_m[[k]]$basis; sk <- inter_m[[k]]$penalty
        dj <- ncol(bj); dk <- ncol(bk)
        prod_mat <- matrix(0.0, nrow = n, ncol = dj * dk)
        for (a in seq_len(dj)) {
          cols_a <- ((a - 1L) * dk + 1L):(a * dk)
          prod_mat[, cols_a] <- bj[, a] * bk
        }
        prod_mat <- sweep(prod_mat, 2L, colMeans(prod_mat), "-")
        s_inter <- kronecker(sj, diag(dk)) + kronecker(diag(dj), sk)
        blocks_b[[length(blocks_b) + 1L]] <- prod_mat
        blocks_s[[length(blocks_s) + 1L]] <- s_inter
      }
    }
  }

  m_blk <- length(blocks_b)
  q_total <- 1L + sum(vapply(blocks_b, ncol, integer(1L)))
  phi <- matrix(0.0, nrow = n, ncol = q_total)
  phi[, 1L] <- 1.0
  pen_roots <- vector("list", m_blk)
  col_offsets <- integer(m_blk)
  off <- 2L
  for (bi in seq_len(m_blk)) {
    b <- blocks_b[[bi]]
    s <- blocks_s[[bi]]
    d_b <- ncol(b)
    rng <- off:(off + d_b - 1L)
    phi[, rng] <- b
    pen_roots[[bi]] <- penalty_root(s)
    col_offsets[bi] <- off
    off <- off + d_b
  }

  qr_phi <- qr_unpivoted_thin(phi)
  q_phi <- qr_phi$Q
  r_phi <- qr_phi$R

  tgt <- extract_targets_inmb(costs, qalys)
  te <- tgt$te; tc <- tgt$tc; target_d <- tgt$target_d
  n_t <- length(target_d)
  z_e <- crossprod(q_phi, te)
  z_c <- crossprod(q_phi, tc)
  u_e <- te - q_phi %*% z_e
  u_c <- tc - q_phi %*% z_c

  if (!auto_gcv) {
    etas_fixed <- rep(as.numeric(penalty), m_blk)
    g_e <- matrix(0.0, nrow = n, ncol = n_t)
    g_c <- matrix(0.0, nrow = n, ncol = n_t)
    fixed_edf <- 0.0
    for (ti in seq_len(n_t)) {
      re <- qr_ridge_eval(r_phi, pen_roots, col_offsets, z_e[, ti], 0.0, n, etas_fixed, solve_beta = TRUE)
      rc <- qr_ridge_eval(r_phi, pen_roots, col_offsets, z_c[, ti], 0.0, n, etas_fixed, solve_beta = TRUE)
      fixed_edf <- re$edf
      g_e[, ti] <- as.numeric(phi %*% re$beta)
      g_c[, ti] <- as.numeric(phi %*% rc$beta)
    }
  }

  n_w <- length(wtps)
  points <- vector("list", n_w)
  for (wi in seq_len(n_w)) {
    w <- as.numeric(wtps[wi])
    g_full <- matrix(0.0, nrow = n, ncol = d_count)
    diags <- vector("list", n_t)
    for (ti in seq_len(n_t)) {
      d <- target_d[ti]
      y_lam <- w * te[, ti] - tc[, ti]
      if (!auto_gcv) {
        gd <- w * g_e[, ti] - g_c[, ti]
        edf_d <- fixed_edf
        etas_d <- etas_fixed
      } else {
        z_lam <- w * z_e[, ti] - z_c[, ti]
        u_lam <- w * u_e[, ti] - u_c[, ti]
        rss_perp <- sum(u_lam * u_lam)
        opt <- optimize_gcv_qr(r_phi, pen_roots, col_offsets, z_lam, rss_perp, n)
        gd <- as.numeric(phi %*% opt$beta)
        edf_d <- opt$edf
        etas_d <- opt$etas
      }
      g_full[, d] <- gd
      diags[[ti]] <- fit_diagnostics(y_lam, gd, edf_d, d - 1L, etas_d)
    }
    evppi_v <- evppi_from_fitted(g_full)
    evpi_v <- evpi_vals[wi]
    points[[wi]] <- list(
      wtp                 = w,
      evppi               = evppi_v,
      evpi                = evpi_v,
      evppi_to_evpi_ratio = if (evpi_v > 0.0) evppi_v / evpi_v else 0.0,
      standard_error      = NULL,
      cv_evppi            = NULL,
      diagnostics         = as_json_array(diags)
    )
  }

  list(
    parameter_names = as_json_array(param_names[indices]),
    n_draws         = as.integer(n),
    points          = as_json_array(points)
  )
}

select_inducing_points <- function(x, m) {
  n <- nrow(x)
  m <- max(1L, min(as.integer(m), n))
  if (m == n) return(x)
  first <- which.min(rowSums(x * x))
  chosen <- integer(m)
  chosen[1L] <- first
  min_d2 <- rep(Inf, n)
  for (idx in 2L:m) {
    last <- x[chosen[idx - 1L], ]
    diff_mat <- sweep(x, 2L, last, "-")
    d2 <- rowSums(diff_mat * diff_mat)
    min_d2 <- pmin(min_d2, d2)
    chosen[idx] <- which.max(min_d2)
  }
  x[chosen, , drop = FALSE]
}

median_length_scale <- function(x) {
  n <- nrow(x)
  p <- ncol(x)
  sample_n <- min(n, 250L)
  stride <- max(1L, n %/% sample_n)
  idx <- seq(1L, n, by = stride)
  if (length(idx) > sample_n) idx <- idx[seq_len(sample_n)]
  sub <- x[idx, , drop = FALSE]
  dists <- as.numeric(stats::dist(sub, method = "euclidean"))
  dists <- dists[dists > 0.0]
  if (length(dists) == 0L) return(max(1.0, sqrt(as.numeric(p))))
  dists <- sort(dists)
  max(1e-3, dists[length(dists) %/% 2L + 1L])
}

sq_dist_matrix <- function(a, b) {
  d2 <- matrix(0.0, nrow = nrow(a), ncol = nrow(b))
  for (j in seq_len(ncol(a))) {
    diff_j <- outer(a[, j], b[, j], "-")
    d2 <- d2 + diff_j * diff_j
  }
  d2
}

compute_evppi_gp_sor <- function(costs, qalys, params, param_names, wtps, evpi_vals, indices, n_inducing = 80L) {
  n <- nrow(costs)
  d_count <- ncol(costs)
  x_std <- standardize_active(params, indices)
  x_lin <- cbind(1.0, x_std)

  qr_lin <- qr(x_lin, LAPACK = TRUE)
  r_lin <- qr.R(qr_lin)
  r_diag <- abs(diag(r_lin))
  lin_rank <- if (length(r_diag) > 0L && r_diag[1L] > 0.0) {
    sum(r_diag > (1e-12 * max(n, ncol(x_lin)) * r_diag[1L]))
  } else {
    0L
  }
  ql <- qr.Q(qr_lin)[, seq_len(lin_rank), drop = FALSE]

  tgt <- extract_targets_inmb(costs, qalys)
  te <- tgt$te; tc <- tgt$tc; target_d <- tgt$target_d
  n_t <- length(target_d)
  lin_e <- ql %*% crossprod(ql, te)
  lin_c <- ql %*% crossprod(ql, tc)
  res_e <- te - lin_e
  res_c <- tc - lin_c

  ell <- median_length_scale(x_std)
  inv_2ell2 <- 0.5 / (ell * ell)
  m_ind <- min(n, max(4L, as.integer(n_inducing)))
  z_ind <- select_inducing_points(x_std, m_ind)

  d2_mm <- sq_dist_matrix(z_ind, z_ind)
  k_mm <- exp(-d2_mm * inv_2ell2)
  diag(k_mm) <- diag(k_mm) + 1e-8

  d2_nm <- sq_dist_matrix(x_std, z_ind)
  k_nm <- exp(-d2_nm * inv_2ell2)

  pen_roots <- list(penalty_root(k_mm))
  col_offsets <- c(1L)
  qr_k <- qr_unpivoted_thin(k_nm)
  q_k <- qr_k$Q
  r_k <- qr_k$R
  c_q <- crossprod(q_k, ql)
  z_e <- crossprod(q_k, res_e)
  z_c <- crossprod(q_k, res_c)
  u_e <- res_e - q_k %*% z_e
  u_c <- res_c - q_k %*% z_c

  n_w <- length(wtps)
  points <- vector("list", n_w)
  for (wi in seq_len(n_w)) {
    w <- as.numeric(wtps[wi])
    g_full <- matrix(0.0, nrow = n, ncol = d_count)
    diags <- vector("list", n_t)
    for (ti in seq_len(n_t)) {
      d <- target_d[ti]
      y_lam <- w * te[, ti] - tc[, ti]
      z_lam <- w * z_e[, ti] - z_c[, ti]
      u_lam <- w * u_e[, ti] - u_c[, ti]
      rss_perp <- sum(u_lam * u_lam)
      opt <- optimize_gcv_qr(
        r_k,
        pen_roots,
        col_offsets,
        z_lam,
        rss_perp,
        n,
        extra_rank = as.numeric(lin_rank),
        c_q = c_q
      )
      gd <- (w * lin_e[, ti] - lin_c[, ti]) + as.numeric(k_nm %*% opt$beta)
      g_full[, d] <- gd
      diags[[ti]] <- fit_diagnostics(y_lam, gd, opt$edf, d - 1L, opt$etas)
    }
    evppi_v <- evppi_from_fitted(g_full)
    evpi_v <- evpi_vals[wi]
    points[[wi]] <- list(
      wtp                 = w,
      evppi               = evppi_v,
      evpi                = evpi_v,
      evppi_to_evpi_ratio = if (evpi_v > 0.0) evppi_v / evpi_v else 0.0,
      standard_error      = NULL,
      cv_evppi            = NULL,
      diagnostics         = as_json_array(diags)
    )
  }

  list(
    parameter_names = as_json_array(param_names[indices]),
    n_draws         = as.integer(n),
    points          = as_json_array(points)
  )
}

# ---------------------------------------------------------------------------
# Parity & scale runners
# ---------------------------------------------------------------------------

run_parity_suite <- function(parity_path) {
  t0 <- proc.time()[["elapsed"]]

  cohort_by_rule <- list(
    none_discrete_start       = run_cohort_rule(CANONICAL_CAL, "none",       "discrete_start"),
    half_cycle_discrete_start = run_cohort_rule(CANONICAL_CAL, "half_cycle", "discrete_start"),
    life_table_continuous     = run_cohort_rule(CANONICAL_CAL, "life_table", "continuous"),
    simpson_continuous        = run_cohort_rule(CANONICAL_CAL, "simpson",    "continuous")
  )

  dat <- load_matched_psa_csv(parity_path)
  costs <- dat$costs
  qalys <- dat$qalys
  params <- dat$params
  strategy_names <- dat$strategy_names
  param_names <- dat$param_names
  d_count <- ncol(costs)
  n_params <- ncol(params)

  frontier <- compute_frontier(seq(0L, d_count - 1L), strategy_names, colMeans(costs), colMeans(qalys))
  nmb_100k <- compute_nmb(costs, qalys, strategy_names, 100000.0, ref = 1L)
  voi <- compute_ceac_ceaf_and_evpi(costs, qalys, strategy_names, PARITY_WTPS)
  evpi_vals <- vapply(unclass(voi$evpi$points), function(pt) pt$evpi, numeric(1L))

  evppi <- list()
  if (n_params >= 1L) {
    evppi$poly_deg3_param0 <- compute_evppi_poly(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L), degree = 3L
    )
    evppi$gam_fixed_eta1_param0 <- compute_evppi_gam(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L),
      n_knots = 10L, penalty = 1.0, auto_gcv = FALSE, include_interactions = FALSE
    )
    evppi$gam_auto_gcv_param0 <- compute_evppi_gam(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L),
      n_knots = 10L, penalty = 1.0, auto_gcv = TRUE, include_interactions = FALSE
    )
  }
  if (n_params >= 2L) {
    evppi$poly_deg3_joint01 <- compute_evppi_poly(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L, 2L), degree = 3L
    )
    evppi$gam_auto_gcv_joint01 <- compute_evppi_gam(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L, 2L),
      n_knots = 8L, penalty = 1.0, auto_gcv = TRUE, include_interactions = TRUE
    )
    evppi$gp_sor_joint01 <- compute_evppi_gp_sor(
      costs, qalys, params, param_names, PARITY_WTPS, evpi_vals, c(1L, 2L), n_inducing = 80L
    )
  }

  n_sweep <- min(n_params, 10L)
  sweep <- vector("list", n_sweep)
  evpi_100k <- evpi_vals[3L]
  for (p_idx in seq_len(n_sweep)) {
    res <- compute_evppi_poly(
      costs, qalys, params, param_names, c(100000.0), c(evpi_100k), c(p_idx), degree = 3L
    )
    pt <- unclass(res$points)[[1L]]
    sweep[[p_idx]] <- list(
      param_index         = as.integer(p_idx - 1L),
      param_name          = param_names[p_idx],
      evppi_100k          = pt$evppi,
      evppi_to_evpi_ratio = pt$evppi_to_evpi_ratio
    )
  }
  evppi$single_param_sweep_100k <- as_json_array(sweep)

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  list(
    n_draws                     = as.integer(nrow(costs)),
    n_strategies                = as.integer(d_count),
    n_parameters                = as.integer(n_params),
    elapsed_ms                  = elapsed_ms,
    deterministic_cohort_parity = cohort_by_rule,
    psa_frontier                = frontier,
    nmb_100k                    = nmb_100k,
    ceac_ceaf                   = voi$ceac,
    evpi                        = voi$evpi,
    evppi                       = evppi
  )
}

bench_matched_once <- function(costs, qalys, params, strategy_names, param_names) {
  d_count <- ncol(costs)
  focal <- seq_len(min(ncol(params), 2L))

  t_total <- proc.time()[["elapsed"]]

  t_voi <- proc.time()[["elapsed"]]
  frontier <- compute_frontier(seq(0L, d_count - 1L), strategy_names, colMeans(costs), colMeans(qalys))
  voi <- compute_ceac_ceaf_and_evpi(costs, qalys, strategy_names, BENCH_WTPS)
  ceac_evpi_ms <- (proc.time()[["elapsed"]] - t_voi) * 1000.0

  evpi_vals <- vapply(unclass(voi$evpi$points), function(pt) pt$evpi, numeric(1L))

  t_ep <- proc.time()[["elapsed"]]
  ep <- compute_evppi_poly(costs, qalys, params, param_names, BENCH_WTPS, evpi_vals, focal, degree = 3L)
  evppi_poly_ms <- (proc.time()[["elapsed"]] - t_ep) * 1000.0

  t_eg <- proc.time()[["elapsed"]]
  eg <- compute_evppi_gam(
    costs, qalys, params, param_names, BENCH_WTPS, evpi_vals, focal,
    n_knots = 10L, penalty = 1.0, auto_gcv = TRUE, include_interactions = FALSE
  )
  evppi_gam_ms <- (proc.time()[["elapsed"]] - t_eg) * 1000.0

  total_ms <- (proc.time()[["elapsed"]] - t_total) * 1000.0
  w100 <- 11L # 100,000 WTP in 1-based seq(0, 200000, by = 10000)
  ceac_pt <- unclass(voi$ceac$points)[[w100]]
  evpi_pt <- unclass(voi$evpi$points)[[w100]]
  ep_pt   <- unclass(ep$points)[[w100]]
  eg_pt   <- unclass(eg$points)[[w100]]

  list(
    total_ms              = total_ms,
    ceac_evpi_ms          = ceac_evpi_ms,
    evppi_poly_ms         = evppi_poly_ms,
    evppi_gam_ms          = evppi_gam_ms,
    optimal_strategy_100k = ceac_pt$optimal_strategy,
    ceaf_100k             = ceac_pt$ceaf_prob,
    evpi_100k             = evpi_pt$evpi,
    evppi_poly_100k       = ep_pt$evppi,
    evppi_gam_100k        = eg_pt$evppi,
    frontier              = frontier
  )
}

run_scale_suite <- function(scale_path, runs = 3L) {
  t_load <- proc.time()[["elapsed"]]
  dat <- load_matched_psa_csv(scale_path)
  csv_load_ms <- (proc.time()[["elapsed"]] - t_load) * 1000.0

  # 1 cold warmup run matching Rust, Python, and Stata protocols
  cold <- bench_matched_once(dat$costs, dat$qalys, dat$params, dat$strategy_names, dat$param_names)
  scale_results <- list()
  run_ms <- numeric(0L)
  cum_ms <- cold$total_ms

  if (cold$total_ms > 15000.0) {
    scale_results[[1L]] <- cold
    run_ms <- c(cold$total_ms)
  } else {
    for (r in seq_len(runs)) {
      res <- bench_matched_once(dat$costs, dat$qalys, dat$params, dat$strategy_names, dat$param_names)
      scale_results[[r]] <- res
      run_ms <- c(run_ms, res$total_ms)
      cum_ms <- cum_ms + res$total_ms
      if (cum_ms > 45000.0) {
        break
      }
    }
  }

  last <- scale_results[[length(scale_results)]]
  list(
    scale_n           = as.integer(nrow(dat$costs)),
    scale_csv_load_ms = csv_load_ms,
    scale_cold_ms     = cold$total_ms,
    scale_runs_ms     = run_ms,
    scale_ms_median   = stats::median(run_ms),
    scale_stage_medians_ms = list(
      ceac_evpi  = stats::median(vapply(scale_results, function(x) x$ceac_evpi_ms, numeric(1L))),
      evppi_poly = stats::median(vapply(scale_results, function(x) x$evppi_poly_ms, numeric(1L))),
      evppi_gam  = stats::median(vapply(scale_results, function(x) x$evppi_gam_ms, numeric(1L)))
    ),
    scale_key_estimates = list(
      optimal_strategy_100k = last$optimal_strategy_100k,
      ceaf_100k             = last$ceaf_100k,
      evpi_100k             = last$evpi_100k,
      evppi_poly_100k       = last$evppi_poly_100k,
      evppi_gam_100k        = last$evppi_gam_100k,
      frontier              = last$frontier
    )
  )
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

main <- function() {
  repo_root <- get_repo_root()
  cfg <- parse_cli_args(repo_root)

  parity <- run_parity_suite(cfg$parity_input)
  scale  <- run_scale_suite(cfg$scale_input, runs = cfg$runs)

  payload <- list(
    engine                 = "R",
    r_version              = R.version.string,
    parity_metrics         = parity,
    parity_ms              = parity$elapsed_ms,
    scale_ms_median        = scale$scale_ms_median,
    scale_cold_ms          = scale$scale_cold_ms,
    scale_runs_ms          = as_json_array(scale$scale_runs_ms),
    scale_n                = scale$scale_n,
    scale_csv_load_ms      = scale$scale_csv_load_ms,
    scale_stage_medians_ms = scale$scale_stage_medians_ms,
    scale_key_estimates    = scale$scale_key_estimates
  )

  json_text <- paste0(to_json(payload), "\n")
  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  writeLines(json_text, con = cfg$output, useBytes = TRUE)

  cat(sprintf(
    "{\"output\": %s, \"parity_ms\": %.2f, \"scale_ms_median\": %.2f, \"scale_n\": %d, \"scale_runs\": %d}\n",
    json_escape_string(cfg$output),
    parity$elapsed_ms,
    scale$scale_ms_median,
    scale$scale_n,
    length(scale$scale_runs_ms)
  ))
}

main()
