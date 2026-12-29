# Zero-extra-crate R wrapper for the compiled `markovcea` Rust CLI (`markovcea-cli`).
#
# Marshals R matrices/data.frames to RFC-4180 CSV via `data.table::fwrite()` and invokes
# the pure-Rust `markovcea` binary, returning a tidy S3 list of data.frames (`frontier`,
# `nmb`, `ceac`, `ceac_long`, `evpi`, `evppi`, and optional `deterministic_cohort` /
# `microsim`).
#
# Dependencies: base R + `data.table` (`jsonlite` is used if installed; otherwise an
# embedded pure-base-R RFC 8259 JSON parser runs automatically with zero extra packages).
#
# Usage:
#   source("wrappers/r/markovcea.R")
#   res <- markovcea_estimate(costs, qalys, params, wtp = c(0, 50000, 100000))
#   print(res)
#   res$frontier
#   res$evpi

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.markovcea_script_dir <- local({
  cached <- NULL
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    cached <- dirname(normalizePath(sub("^--file=", "", file_flag[1L]), mustWork = FALSE))
  } else {
    for (i in rev(seq_len(sys.nframe()))) {
      ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
      if (!is.null(ofile) && nzchar(ofile)) {
        cached <- dirname(normalizePath(ofile, mustWork = FALSE))
        break
      }
    }
  }
  cached
})

.markovcea_is_executable <- function(path) {
  if (is.null(path) || !nzchar(path) || !file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  file.access(path, mode = 1L) == 0L
}

markovcea_find_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  exe_names <- if (is_win) c("markovcea.exe", "markovcea") else "markovcea"

  if (!is.null(binary)) {
    cand <- path.expand(as.character(binary)[1L])
    if (.markovcea_is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("Explicit markovcea binary not found or not executable: %s", cand), call. = FALSE)
  }

  env_bin <- Sys.getenv("MARKOVCEA_BIN", unset = "")
  if (nzchar(env_bin)) {
    cand <- path.expand(env_bin)
    if (.markovcea_is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
    stop(sprintf("MARKOVCEA_BIN is set but not executable: %s", cand), call. = FALSE)
  }

  repo_root <- if (!is.null(.markovcea_script_dir)) {
    normalizePath(file.path(.markovcea_script_dir, "..", ".."), mustWork = FALSE)
  } else {
    NULL
  }
  cwd <- normalizePath(getwd(), mustWork = FALSE)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")

  release_dirs <- character(0L)
  debug_dirs <- character(0L)
  if (nzchar(cargo_target)) {
    ct <- path.expand(cargo_target)
    release_dirs <- c(release_dirs, file.path(ct, "release"))
    debug_dirs <- c(debug_dirs, file.path(ct, "debug"))
  }
  if (!is.null(repo_root)) {
    release_dirs <- c(release_dirs, file.path(repo_root, "target", "release"))
    debug_dirs <- c(debug_dirs, file.path(repo_root, "target", "debug"))
  }
  release_dirs <- c(release_dirs, file.path(cwd, "target", "release"))
  debug_dirs <- c(debug_dirs, file.path(cwd, "target", "debug"))

  for (d in unique(release_dirs)) {
    for (nm in exe_names) {
      cand <- file.path(d, nm)
      if (.markovcea_is_executable(cand)) {
        return(normalizePath(cand, mustWork = TRUE))
      }
    }
  }

  for (nm in c("markovcea", "markovcea-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .markovcea_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  for (d in unique(debug_dirs)) {
    for (nm in exe_names) {
      cand <- file.path(d, nm)
      if (.markovcea_is_executable(cand)) {
        return(normalizePath(cand, mustWork = TRUE))
      }
    }
  }

  stop(
    "Could not locate compiled `markovcea` binary. Build with `cargo build --release` or set MARKOVCEA_BIN.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure-base-R RFC 8259 JSON parser (used automatically when jsonlite is absent)
# ---------------------------------------------------------------------------

.markovcea_unescape_json_string <- function(token) {
  inner <- substr(token, 2L, nchar(token) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && i + 5L <= n) {
        hex <- paste(chars[(i + 2L):(i + 5L)], collapse = "")
        out[k] <- intToUtf8(strtoi(hex, base = 16L))
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste(out[seq_len(k)], collapse = "")
}

.markovcea_parse_json_base <- function(text) {
  pattern <- paste0(
    "\"(?:[^\"\\\\]|\\\\.)*\"|",
    "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|",
    "true|false|null|[\\{\\}\\[\\]:,]"
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("Failed to parse empty JSON output from markovcea", call. = FALSE)
  }

  pos <- 1L

  parse_value <- function() {
    if (pos > n_tok) {
      stop("Unexpected end of JSON input", call. = FALSE)
    }
    tok <- tokens[pos]
    if (tok == "{") {
      pos <<- pos + 1L
      keys <- character(0L)
      vals <- list()
      if (pos <= n_tok && tokens[pos] == "}") {
        pos <<- pos + 1L
        names(vals) <- character(0L)
        return(vals)
      }
      idx <- 0L
      repeat {
        if (pos > n_tok || substr(tokens[pos], 1L, 1L) != "\"") {
          stop(sprintf("Expected JSON object key near token %d", pos), call. = FALSE)
        }
        key <- .markovcea_unescape_json_string(tokens[pos])
        pos <<- pos + 1L
        if (pos > n_tok || tokens[pos] != ":") {
          stop(sprintf("Expected ':' after key '%s'", key), call. = FALSE)
        }
        pos <<- pos + 1L
        idx <- idx + 1L
        keys[idx] <- key
        vals[idx] <- list(parse_value())
        if (pos <= n_tok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= n_tok && tokens[pos] == "}") {
          pos <<- pos + 1L
          break
        } else {
          stop(sprintf("Expected ',' or '}' in JSON object near token %d", pos), call. = FALSE)
        }
      }
      names(vals) <- keys
      return(vals)
    }

    if (tok == "[") {
      pos <<- pos + 1L
      vals <- list()
      if (pos <= n_tok && tokens[pos] == "]") {
        pos <<- pos + 1L
        return(vals)
      }
      idx <- 0L
      repeat {
        idx <- idx + 1L
        vals[idx] <- list(parse_value())
        if (pos <= n_tok && tokens[pos] == ",") {
          pos <<- pos + 1L
        } else if (pos <= n_tok && tokens[pos] == "]") {
          pos <<- pos + 1L
          break
        } else {
          stop(sprintf("Expected ',' or ']' in JSON array near token %d", pos), call. = FALSE)
        }
      }
      return(vals)
    }

    pos <<- pos + 1L
    if (substr(tok, 1L, 1L) == "\"") {
      return(.markovcea_unescape_json_string(tok))
    }
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON token: '%s'", tok), call. = FALSE)
    }
    val
  }

  result <- parse_value()
  if (pos <= n_tok) {
    stop(sprintf("Trailing unexpected JSON token '%s' at position %d", tokens[pos], pos), call. = FALSE)
  }
  result
}

.markovcea_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = FALSE))
  }
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .markovcea_parse_json_base(txt)
}

# ---------------------------------------------------------------------------
# Internal helpers: validation, CLI execution, and tidy data.frame builders
# ---------------------------------------------------------------------------

.markovcea_num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.markovcea_int_or_na <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)
}

.markovcea_sanitize_param_names <- function(nms) {
  reserved_re <- "^(cost_|cost_s|c_|c|qaly_|qaly_s|eff_|e_|q_|e)[0-9]+$"
  ignored_ids <- c("draw", "draw_id", "iter", "iteration", "sim", "sim_id", "id", "row")
  out <- character(length(nms))
  seen <- character(0L)
  for (i in seq_along(nms)) {
    clean <- gsub("[^A-Za-z0-9_]", "_", trimws(as.character(nms[i])))
    if (!nzchar(clean)) clean <- sprintf("theta_%d", i - 1L)
    low <- tolower(clean)
    if (grepl(reserved_re, low) || low %in% ignored_ids) {
      clean <- paste0("theta_", clean)
    }
    base <- clean
    k <- 1L
    while (tolower(clean) %in% seen) {
      clean <- sprintf("%s_%d", base, k)
      k <- k + 1L
    }
    seen <- c(seen, tolower(clean))
    out[i] <- clean
  }
  out
}

.markovcea_format_wtp <- function(wtp) {
  w <- as.numeric(wtp)
  if (length(w) == 0L || any(!is.finite(w)) || any(w < 0.0)) {
    stop("`wtp` must contain at least one finite non-negative threshold.", call. = FALSE)
  }
  paste(sprintf("%.17g", w), collapse = ",")
}

.markovcea_run_cli_json <- function(args, binary = NULL, use_output_file = TRUE) {
  bin_path <- markovcea_find_binary(binary)
  err_file <- tempfile(pattern = "markovcea_err_", fileext = ".log")
  on.exit(unlink(err_file, force = TRUE), add = TRUE)

  if (use_output_file) {
    out_json <- tempfile(pattern = "markovcea_out_", fileext = ".json")
    on.exit(unlink(out_json, force = TRUE), add = TRUE)
    full_args <- c(args, "--output", out_json)
    status <- suppressWarnings(
      system2(bin_path, args = full_args, stdout = FALSE, stderr = err_file)
    )
    if (!identical(as.integer(status), 0L)) {
      err_msg <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
      stop(sprintf("markovcea exited with status %s: %s", status, trimws(err_msg)), call. = FALSE)
    }
    return(.markovcea_read_json(out_json))
  }

  out_file <- tempfile(pattern = "markovcea_stdout_", fileext = ".json")
  on.exit(unlink(out_file, force = TRUE), add = TRUE)
  status <- suppressWarnings(
    system2(bin_path, args = args, stdout = out_file, stderr = err_file)
  )
  if (!identical(as.integer(status), 0L)) {
    err_msg <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
    stop(sprintf("markovcea exited with status %s: %s", status, trimws(err_msg)), call. = FALSE)
  }
  .markovcea_read_json(out_file)
}

.markovcea_build_result <- function(payload, override_strategy_names = NULL, override_param_names = NULL) {
  ceac_obj <- payload$ceac_ceaf
  raw_snames <- vapply(ceac_obj$strategy_names, as.character, character(1L))
  snames <- if (!is.null(override_strategy_names)) as.character(override_strategy_names) else raw_snames
  d_count <- length(snames)

  map_sname <- function(idx0, fallback) {
    pos <- as.integer(idx0) + 1L
    if (!is.na(pos) && pos >= 1L && pos <= length(snames)) snames[pos] else as.character(fallback)
  }

  # 1. Efficiency frontier data.frame
  fr_obj <- if (!is.null(payload$frontier)) payload$frontier else payload$psa_frontier
  fr_rows <- fr_obj$rows
  frontier_indices <- vapply(fr_obj$frontier_indices, as.integer, integer(1L))
  frontier_df <- data.frame(
    strategy_index   = vapply(fr_rows, function(r) as.integer(r$strategy_index), integer(1L)),
    strategy_name    = vapply(fr_rows, function(r) map_sname(r$strategy_index, r$strategy_name), character(1L)),
    expected_cost    = vapply(fr_rows, function(r) as.numeric(r$expected_cost), numeric(1L)),
    expected_qaly    = vapply(fr_rows, function(r) as.numeric(r$expected_qaly), numeric(1L)),
    status           = vapply(fr_rows, function(r) as.character(r$status), character(1L)),
    incremental_cost = vapply(fr_rows, function(r) .markovcea_num_or_na(r$incremental_cost), numeric(1L)),
    incremental_qaly = vapply(fr_rows, function(r) .markovcea_num_or_na(r$incremental_qaly), numeric(1L)),
    icer             = vapply(fr_rows, function(r) .markovcea_num_or_na(r$icer), numeric(1L)),
    comparator_index = vapply(fr_rows, function(r) .markovcea_int_or_na(r$comparator_index), integer(1L)),
    stringsAsFactors = FALSE
  )

  # 2. Reference NMB data.frame
  nmb_rows <- payload$nmb_reference
  nmb_df <- data.frame(
    strategy_index     = vapply(nmb_rows, function(r) as.integer(r$strategy_index), integer(1L)),
    strategy_name      = vapply(nmb_rows, function(r) map_sname(r$strategy_index, r$strategy_name), character(1L)),
    wtp                = vapply(nmb_rows, function(r) as.numeric(r$wtp), numeric(1L)),
    mean_nmb           = vapply(nmb_rows, function(r) as.numeric(r$mean_nmb), numeric(1L)),
    sd_nmb             = vapply(nmb_rows, function(r) as.numeric(r$sd_nmb), numeric(1L)),
    mean_inmb          = vapply(nmb_rows, function(r) as.numeric(r$mean_inmb), numeric(1L)),
    mean_nhb           = vapply(nmb_rows, function(r) .markovcea_num_or_na(r$mean_nhb), numeric(1L)),
    prob_inmb_positive = vapply(nmb_rows, function(r) as.numeric(r$prob_inmb_positive), numeric(1L)),
    stringsAsFactors   = FALSE
  )

  # 3. CEAC / CEAF data.frames (wide + ggplot2-friendly long)
  ceac_pts <- ceac_obj$points
  n_wtp <- length(ceac_pts)
  wtp_vec <- vapply(ceac_pts, function(p) as.numeric(p$wtp), numeric(1L))
  opt_vec <- vapply(ceac_pts, function(p) as.integer(p$optimal_strategy), integer(1L))
  ceaf_vec <- vapply(ceac_pts, function(p) as.numeric(p$ceaf_prob), numeric(1L))
  opt_names <- vapply(opt_vec, function(idx0) map_sname(idx0, paste0("Strategy_", idx0)), character(1L))

  ceac_mat <- matrix(0.0, nrow = n_wtp, ncol = d_count)
  enmb_mat <- matrix(0.0, nrow = n_wtp, ncol = d_count)
  for (k in seq_len(n_wtp)) {
    ceac_mat[k, ] <- vapply(ceac_pts[[k]]$ceac_probs, as.numeric, numeric(1L))
    enmb_mat[k, ] <- vapply(ceac_pts[[k]]$expected_nmb, as.numeric, numeric(1L))
  }
  ceac_df <- data.frame(
    wtp                   = wtp_vec,
    optimal_strategy      = opt_vec,
    optimal_strategy_name = opt_names,
    ceaf_prob             = ceaf_vec,
    stringsAsFactors      = FALSE
  )
  for (d in seq_len(d_count)) {
    ceac_df[[sprintf("ceac_%d", d - 1L)]] <- ceac_mat[, d]
  }
  for (d in seq_len(d_count)) {
    ceac_df[[sprintf("enmb_%d", d - 1L)]] <- enmb_mat[, d]
  }

  ceac_long <- data.frame(
    wtp            = rep(wtp_vec, each = d_count),
    strategy_index = rep(seq.int(0L, d_count - 1L), times = n_wtp),
    strategy_name  = rep(snames, times = n_wtp),
    ceac_prob      = as.numeric(t(ceac_mat)),
    expected_nmb   = as.numeric(t(enmb_mat)),
    is_optimal     = rep(seq.int(0L, d_count - 1L), times = n_wtp) == rep(opt_vec, each = d_count),
    stringsAsFactors = FALSE
  )

  # 4. Exact EVPI data.frame
  evpi_pts <- payload$evpi$points
  evpi_df <- data.frame(
    wtp              = vapply(evpi_pts, function(p) as.numeric(p$wtp), numeric(1L)),
    optimal_strategy = vapply(evpi_pts, function(p) as.integer(p$optimal_strategy), integer(1L)),
    evpi             = vapply(evpi_pts, function(p) as.numeric(p$evpi), numeric(1L)),
    mcse             = vapply(evpi_pts, function(p) as.numeric(p$mcse), numeric(1L)),
    population_evpi  = vapply(evpi_pts, function(p) .markovcea_num_or_na(p$population_evpi), numeric(1L)),
    stringsAsFactors = FALSE
  )

  # 5. SOB (2014) EVPPI tidy data.frame across metamodels
  evppi_obj <- payload$evppi
  evppi_chunks <- list()
  parsed_pnames <- character(0L)
  if (is.list(evppi_obj) && length(evppi_obj) > 0L) {
    for (m_name in names(evppi_obj)) {
      blk <- evppi_obj[[m_name]]
      pts <- blk$points
      pnames <- vapply(blk$parameter_names, as.character, character(1L))
      if (length(parsed_pnames) == 0L && length(pnames) > 0L) parsed_pnames <- pnames
      p_label <- if (!is.null(override_param_names)) {
        paste(override_param_names[seq_len(min(length(override_param_names), length(pnames)))], collapse = "+")
      } else {
        paste(pnames, collapse = "+")
      }
      evppi_chunks[[m_name]] <- data.frame(
        method              = rep(m_name, length(pts)),
        wtp                 = vapply(pts, function(p) as.numeric(p$wtp), numeric(1L)),
        evppi               = vapply(pts, function(p) as.numeric(p$evppi), numeric(1L)),
        evpi                = vapply(pts, function(p) as.numeric(p$evpi), numeric(1L)),
        evppi_to_evpi_ratio = vapply(pts, function(p) as.numeric(p$evppi_to_evpi_ratio), numeric(1L)),
        parameters          = rep(p_label, length(pts)),
        stringsAsFactors    = FALSE
      )
    }
    evppi_df <- do.call(rbind, evppi_chunks)
    rownames(evppi_df) <- NULL
  } else {
    evppi_df <- data.frame(
      method              = character(0L),
      wtp                 = numeric(0L),
      evppi               = numeric(0L),
      evpi                = numeric(0L),
      evppi_to_evpi_ratio = numeric(0L),
      parameters          = character(0L),
      stringsAsFactors    = FALSE
    )
  }

  # 6. Optional deterministic cohort & microsimulation tables (model/empirical modes)
  det_df <- NULL
  if (!is.null(payload$deterministic_cohort) && length(payload$deterministic_cohort) > 0L) {
    dc <- payload$deterministic_cohort
    det_df <- data.frame(
      strategy_index    = vapply(dc, function(r) as.integer(r$strategy_index), integer(1L)),
      strategy_name     = vapply(dc, function(r) as.character(r$strategy_name), character(1L)),
      total_cost        = vapply(dc, function(r) as.numeric(r$total_cost), numeric(1L)),
      total_qaly        = vapply(dc, function(r) as.numeric(r$total_qaly), numeric(1L)),
      undiscounted_cost = vapply(dc, function(r) as.numeric(r$undiscounted_cost), numeric(1L)),
      undiscounted_qaly = vapply(dc, function(r) as.numeric(r$undiscounted_qaly), numeric(1L)),
      life_years        = vapply(dc, function(r) as.numeric(r$life_years), numeric(1L)),
      stringsAsFactors  = FALSE
    )
  }

  ms_df <- NULL
  if (is.list(payload$microsim) && !is.null(payload$microsim$strategies)) {
    ms_s <- payload$microsim$strategies
    ms_df <- data.frame(
      strategy_index  = vapply(ms_s, function(r) as.integer(r$strategy_index), integer(1L)),
      strategy_name   = vapply(ms_s, function(r) as.character(r$strategy_name), character(1L)),
      mean_cost       = vapply(ms_s, function(r) as.numeric(r$mean_cost), numeric(1L)),
      sd_cost         = vapply(ms_s, function(r) as.numeric(r$sd_cost), numeric(1L)),
      mcse_cost       = vapply(ms_s, function(r) as.numeric(r$mcse_cost), numeric(1L)),
      mean_qaly       = vapply(ms_s, function(r) as.numeric(r$mean_qaly), numeric(1L)),
      sd_qaly         = vapply(ms_s, function(r) as.numeric(r$sd_qaly), numeric(1L)),
      mcse_qaly       = vapply(ms_s, function(r) as.numeric(r$mcse_qaly), numeric(1L)),
      mean_life_years = vapply(ms_s, function(r) as.numeric(r$mean_life_years), numeric(1L)),
      stringsAsFactors = FALSE
    )
  }

  meta <- list(
    command        = as.character(payload$command),
    input_mode     = as.character(payload$input_mode),
    n_draws        = as.integer(payload$n_draws),
    n_strategies   = as.integer(if (!is.null(payload$n_strategies)) payload$n_strategies else d_count),
    n_parameters   = as.integer(if (!is.null(payload$n_parameters)) payload$n_parameters else length(parsed_pnames)),
    n_microsim     = as.integer(if (!is.null(payload$n_microsim)) payload$n_microsim else 0L),
    threads        = as.integer(payload$threads),
    elapsed_ms     = as.numeric(payload$elapsed_ms),
    strategy_names = snames,
    param_names    = if (!is.null(override_param_names)) as.character(override_param_names) else parsed_pnames
  )

  structure(
    list(
      meta                 = meta,
      frontier_indices     = frontier_indices,
      frontier             = frontier_df,
      nmb                  = nmb_df,
      ceac                 = ceac_df,
      ceac_long            = ceac_long,
      evpi                 = evpi_df,
      evppi                = evppi_df,
      deterministic_cohort = det_df,
      microsim             = ms_df,
      raw                  = payload
    ),
    class = "markovcea_result"
  )
}

# ---------------------------------------------------------------------------
# Public R API
# ---------------------------------------------------------------------------

markovcea_estimate <- function(
    costs = NULL,
    qalys = NULL,
    params = NULL,
    input_csv = NULL,
    wtp = c(0, 50000, 100000, 150000, 200000),
    strategy_names = NULL,
    param_names = NULL,
    draws = NULL,
    microsim = NULL,
    threads = 0L,
    seed = 20261228,
    binary = NULL) {
  wtp_arg <- .markovcea_format_wtp(wtp)
  base_args <- c(
    "estimate",
    "--wtp", wtp_arg,
    "--threads", as.character(as.integer(threads)),
    "--seed", sprintf("%.0f", as.numeric(seed))
  )

  if (!is.null(input_csv)) {
    csv_path <- normalizePath(path.expand(as.character(input_csv)[1L]), mustWork = TRUE)
    args <- c(base_args, "--input", csv_path)
    if (!is.null(draws)) args <- c(args, "--draws", as.character(as.integer(draws)))
    if (!is.null(microsim)) args <- c(args, "--microsim", as.character(as.integer(microsim)))
    payload <- .markovcea_run_cli_json(args, binary = binary, use_output_file = TRUE)
    return(.markovcea_build_result(payload))
  }

  if (is.null(costs) && is.null(qalys)) {
    args <- base_args
    if (!is.null(draws)) args <- c(args, "--draws", as.character(as.integer(draws)))
    if (!is.null(microsim)) args <- c(args, "--microsim", as.character(as.integer(microsim)))
    payload <- .markovcea_run_cli_json(args, binary = binary, use_output_file = TRUE)
    return(.markovcea_build_result(payload))
  }

  if (is.null(costs) || is.null(qalys)) {
    stop("Provide both `costs` and `qalys` (or neither for the canonical Markov model).", call. = FALSE)
  }

  if (is.null(strategy_names) && !is.null(colnames(costs))) {
    strategy_names <- colnames(costs)
  }
  c_mat <- as.matrix(costs)
  q_mat <- as.matrix(qalys)
  storage.mode(c_mat) <- "double"
  storage.mode(q_mat) <- "double"

  if (!identical(dim(c_mat), dim(q_mat))) {
    stop(sprintf(
      "`costs` (%dx%d) and `qalys` (%dx%d) must have identical dimensions.",
      nrow(c_mat), ncol(c_mat), nrow(q_mat), ncol(q_mat)
    ), call. = FALSE)
  }
  n_draws <- nrow(c_mat)
  n_strat <- ncol(c_mat)
  if (n_draws < 2L) stop(sprintf("Require at least 2 PSA draws, got %d.", n_draws), call. = FALSE)
  if (n_strat < 2L) stop(sprintf("Require at least 2 strategies, got %d.", n_strat), call. = FALSE)
  if (any(!is.finite(c_mat)) || any(!is.finite(q_mat))) {
    stop("`costs` and `qalys` must contain only finite numeric values.", call. = FALSE)
  }
  if (!is.null(strategy_names) && length(strategy_names) != n_strat) {
    stop("`strategy_names` length must match ncol(costs).", call. = FALSE)
  }

  cols_list <- vector("list", 2L * n_strat)
  col_names <- c(
    sprintf("cost_%d", seq.int(0L, n_strat - 1L)),
    sprintf("qaly_%d", seq.int(0L, n_strat - 1L))
  )
  for (d in seq_len(n_strat)) {
    cols_list[[d]] <- c_mat[, d]
    cols_list[[n_strat + d]] <- q_mat[, d]
  }

  user_pnames <- NULL
  if (!is.null(params)) {
    if (is.null(param_names) && !is.null(colnames(params))) {
      param_names <- colnames(params)
    }
    p_mat <- if (is.null(dim(params))) matrix(as.numeric(params), ncol = 1L) else as.matrix(params)
    storage.mode(p_mat) <- "double"
    if (nrow(p_mat) != n_draws) {
      stop(sprintf("`params` rows (%d) must match `costs` rows (%d).", nrow(p_mat), n_draws), call. = FALSE)
    }
    if (any(!is.finite(p_mat))) {
      stop("`params` must contain only finite numeric values.", call. = FALSE)
    }
    n_p <- ncol(p_mat)
    if (n_p > 0L) {
      user_pnames <- if (!is.null(param_names)) {
        if (length(param_names) != n_p) stop("`param_names` length must match ncol(params).", call. = FALSE)
        as.character(param_names)
      } else {
        sprintf("theta_%d", seq.int(0L, n_p - 1L))
      }
      safe_pnames <- .markovcea_sanitize_param_names(user_pnames)
      for (j in seq_len(n_p)) {
        cols_list[[length(cols_list) + 1L]] <- p_mat[, j]
      }
      col_names <- c(col_names, safe_pnames)
    }
  }

  names(cols_list) <- col_names
  tmp_csv <- tempfile(pattern = "markovcea_in_", fileext = ".csv")
  on.exit(unlink(tmp_csv, force = TRUE), add = TRUE)

  if (requireNamespace("data.table", quietly = TRUE)) {
    dt <- data.table::as.data.table(cols_list)
    data.table::fwrite(dt, file = tmp_csv)
  } else {
    df <- as.data.frame(cols_list, check.names = FALSE)
    utils::write.csv(df, file = tmp_csv, row.names = FALSE, quote = FALSE)
  }

  args <- c(base_args, "--input", tmp_csv)
  payload <- .markovcea_run_cli_json(args, binary = binary, use_output_file = TRUE)
  .markovcea_build_result(
    payload,
    override_strategy_names = strategy_names,
    override_param_names = user_pnames
  )
}

markovcea_info <- function(binary = NULL) {
  .markovcea_run_cli_json("info", binary = binary, use_output_file = FALSE)
}

markovcea_bench <- function(
    input_csv = NULL,
    runs = 3L,
    draws = NULL,
    microsim = NULL,
    wtp = NULL,
    threads = 0L,
    seed = 20261228,
    binary = NULL) {
  args <- c(
    "bench",
    "--runs", as.character(as.integer(runs)),
    "--threads", as.character(as.integer(threads)),
    "--seed", sprintf("%.0f", as.numeric(seed))
  )
  if (!is.null(input_csv)) {
    args <- c(args, "--input", normalizePath(path.expand(as.character(input_csv)[1L]), mustWork = TRUE))
  }
  if (!is.null(draws)) args <- c(args, "--draws", as.character(as.integer(draws)))
  if (!is.null(microsim)) args <- c(args, "--microsim", as.character(as.integer(microsim)))
  if (!is.null(wtp)) args <- c(args, "--wtp", .markovcea_format_wtp(wtp))
  .markovcea_run_cli_json(args, binary = binary, use_output_file = TRUE)
}

print.markovcea_result <- function(x, ...) {
  m <- x$meta
  cat(sprintf(
    "markovcea (%s) | draws=%d, strategies=%d, params=%d, threads=%d, elapsed=%.2f ms\n\n",
    m$input_mode, m$n_draws, m$n_strategies, m$n_parameters, m$threads, m$elapsed_ms
  ))
  cat("Efficiency Frontier:\n")
  print(x$frontier[, c("strategy_name", "expected_cost", "expected_qaly", "icer", "status")], row.names = FALSE)
  cat("\nCEAF & Exact EVPI:\n")
  voi_tbl <- data.frame(
    wtp      = x$ceac$wtp,
    optimal  = x$ceac$optimal_strategy_name,
    ceaf     = round(x$ceac$ceaf_prob, 4L),
    evpi     = round(x$evpi$evpi, 2L),
    evpi_se  = round(x$evpi$mcse, 2L),
    stringsAsFactors = FALSE
  )
  if (nrow(x$evppi) > 0L) {
    gam_rows <- x$evppi[x$evppi$method == "gam_spline", , drop = FALSE]
    poly_rows <- x$evppi[x$evppi$method == "polynomial_deg3", , drop = FALSE]
    if (nrow(gam_rows) == nrow(voi_tbl)) voi_tbl$evppi_gam <- round(gam_rows$evppi, 2L)
    if (nrow(poly_rows) == nrow(voi_tbl)) voi_tbl$evppi_poly <- round(poly_rows$evppi, 2L)
  }
  print(voi_tbl, row.names = FALSE)
  invisible(x)
}

# ---------------------------------------------------------------------------
# Self-contained runnable example when executed via `Rscript wrappers/r/markovcea.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(2026L)
  n <- 500L
  hr_trt <- rlnorm(n, meanlog = log(0.74), sdlog = 0.16)
  cost_drug <- rgamma(n, shape = 25.0, scale = 650.0)

  costs <- cbind(
    SoC      = 10000.0 + rnorm(n, 0.0, 500.0),
    Targeted = 11500.0 + cost_drug,
    Combo    = 23000.0 + 1.45 * cost_drug
  )
  qalys <- cbind(
    SoC      = 5.00 + rnorm(n, 0.0, 0.08),
    Targeted = 5.00 + 0.34 / hr_trt,
    Combo    = 5.00 + 0.56 / hr_trt
  )
  params <- cbind(hr_trt = hr_trt, cost_drug = cost_drug)

  res <- markovcea_estimate(
    costs = costs,
    qalys = qalys,
    params = params,
    wtp = c(0, 50000, 100000, 150000)
  )
  print(res)
}
