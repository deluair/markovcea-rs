//! Zero-dependency production CLI for `markovcea`.
//!
//! Uses exclusively Rust `std` and `markovcea-core`.
//! Supports:
//! - `estimate --input <csv> --output <json> [--threads N] [--draws N] [--microsim N] [--seed N]`
//! - `parity   --input <csv> --output <json> [--threads N]`
//! - `bench    --input <csv> --runs <R> --threads <N> --output <json> [--draws N] [--microsim N]`
//! - `demo     [--threads N]`
//! - `info`, `--help`, `--version`

#![forbid(unsafe_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use markovcea_core::{
    calibrate_gompertz_to_life_expectancy, compute_ceac_ceaf_with_threads,
    compute_evpi_with_threads, compute_evppi_with_threads, compute_frontier, compute_nmb,
    run_all_strategies, run_microsim, run_psa_in_place, CeacCeafResult, CohortResult,
    CorrelationMatrix, CorrelationType, CsvTable, CycleCorrection, DirichletBlock, DiscountMethod,
    Distribution, DominanceStatus, EvpiResult, EvppiConfig, EvppiMethod, EvppiResult,
    FrontierResult, JsonValue, MarkovModel, MarkovceaError, Matrix, MicrosimConfig, MicrosimResult,
    MortalityCombination, MortalityModel, NmbSummary, ParameterSpec, PsaConfig, PsaDraws, Result,
    StatePayoffs, StrategySpec, StrategySummary, TransitionSource, UsaleepCalibrationConfig,
    WelfordAccumulator,
};

const DEFAULT_WTPS: [f64; 5] = [0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0];
const DEFAULT_SEED: u64 = 20_261_228;

fn print_usage() {
    println!(
        "markovcea {}\n\
         Health Economic Evaluation: Time-Varying Markov CEA, Correlated PSA, CEAC/CEAF & EVPI/EVPPI\n\n\
         USAGE:\n\
           markovcea <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
           estimate    Run full Markov CEA / PSA / CEAC / EVPI / EVPPI estimation on input CSV\n\
           parity      Run exact deterministic & matched-draw parity suite on parity CSV\n\
           bench       Run cold + warm end-to-end performance benchmark (median ms + estimates)\n\
           demo        Run self-contained 5-state 4-strategy oncology Markov CEA demonstration\n\
           info        Print JSON capability metadata\n\
           --help      Show this help message\n\
           --version   Show version information\n\n\
         OPTIONS:\n\
           --input <path>      Input CSV file (matched-draw PSA or real CMS/CDC empirical CSV)\n\
           --output <path>     Output JSON file path\n\
           --threads <N>       Worker thread count (0 = auto-detect CPU cores)\n\
           --runs <R>          Warm benchmark repetitions for `bench` (default: 3)\n\
           --draws <N>         PSA draw count for model-based runs (default: 10000 estimate, 100000 bench)\n\
           --microsim <M>      Microsimulation patient count (default: 0 estimate, 50000 bench)\n\
           --seed <S>          Deterministic PRNG seed (default: 20261228)\n\
           --wtp <list>        Comma-separated WTP thresholds (default: 0,50000,100000,150000,200000)",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, Clone)]
struct CliOptions {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: usize,
    runs: usize,
    draws: Option<usize>,
    microsim: Option<usize>,
    seed: u64,
    wtp_grid: Vec<f64>,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            threads: 0,
            runs: 3,
            draws: None,
            microsim: None,
            seed: DEFAULT_SEED,
            wtp_grid: DEFAULT_WTPS.to_vec(),
        }
    }
}

fn parse_usize_arg(flag: &str, val: &str) -> Result<usize> {
    val.parse::<usize>()
        .map_err(|_| MarkovceaError::ParseError {
            context: format!("CLI {flag}"),
            detail: format!("expected non-negative integer, got '{val}'"),
        })
}

fn parse_u64_arg(flag: &str, val: &str) -> Result<u64> {
    val.parse::<u64>().map_err(|_| MarkovceaError::ParseError {
        context: format!("CLI {flag}"),
        detail: format!("expected unsigned 64-bit integer, got '{val}'"),
    })
}

fn parse_wtp_list(val: &str) -> Result<Vec<f64>> {
    let mut wtps = Vec::new();
    for part in val.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let w = trimmed
            .parse::<f64>()
            .map_err(|_| MarkovceaError::ParseError {
                context: String::from("CLI --wtp"),
                detail: format!("invalid f64 threshold '{trimmed}'"),
            })?;
        if !w.is_finite() || w < 0.0 {
            return Err(MarkovceaError::InvalidParameter {
                context: String::from("CLI --wtp"),
                detail: format!("WTP threshold must be finite and >= 0, got {w}"),
            });
        }
        wtps.push(w);
    }
    if wtps.is_empty() {
        return Err(MarkovceaError::EmptyInput {
            context: String::from("CLI --wtp"),
        });
    }
    Ok(wtps)
}

fn parse_options(args: &[String]) -> Result<CliOptions> {
    let mut opts = CliOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: usize, name: &str| -> Result<&str> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| MarkovceaError::InvalidParameter {
                    context: format!("CLI {name}"),
                    detail: format!("missing value after {name}"),
                })
        };

        match flag {
            "--input" | "-i" => {
                opts.input = Some(PathBuf::from(next_val(i, flag)?));
                i += 2;
            }
            "--output" | "-o" => {
                opts.output = Some(PathBuf::from(next_val(i, flag)?));
                i += 2;
            }
            "--threads" | "-t" => {
                opts.threads = parse_usize_arg(flag, next_val(i, flag)?)?;
                i += 2;
            }
            "--runs" | "-r" => {
                let r = parse_usize_arg(flag, next_val(i, flag)?)?;
                if r == 0 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("CLI --runs"),
                        detail: String::from("--runs must be >= 1"),
                    });
                }
                opts.runs = r;
                i += 2;
            }
            "--draws" | "-n" => {
                let n = parse_usize_arg(flag, next_val(i, flag)?)?;
                if n < 2 {
                    return Err(MarkovceaError::InvalidParameter {
                        context: String::from("CLI --draws"),
                        detail: String::from("--draws must be >= 2"),
                    });
                }
                opts.draws = Some(n);
                i += 2;
            }
            "--microsim" | "-m" => {
                opts.microsim = Some(parse_usize_arg(flag, next_val(i, flag)?)?);
                i += 2;
            }
            "--seed" => {
                opts.seed = parse_u64_arg(flag, next_val(i, flag)?)?;
                i += 2;
            }
            "--wtp" => {
                opts.wtp_grid = parse_wtp_list(next_val(i, flag)?)?;
                i += 2;
            }
            other => {
                return Err(MarkovceaError::InvalidParameter {
                    context: String::from("CLI options"),
                    detail: format!("unknown option '{other}'; run `markovcea --help`"),
                });
            }
        }
    }
    Ok(opts)
}

fn effective_threads(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        requested
    }
}

/// Empirical parameterization extracted from real CMS/CDC CSV data (or canonical defaults).
#[derive(Debug, Clone)]
struct EmpiricalCalibration {
    source_kind: String,
    row_count: usize,
    life_expectancy_e0: f64,
    life_expectancy_se: f64,
    annual_drug_cost_soc: f64,
    annual_drug_cost_mono: f64,
    annual_drug_cost_targeted: f64,
    annual_drug_cost_combo: f64,
    drug_cost_cv: f64,
    acute_toll_cost: f64,
    progressed_annual_cost: f64,
}

impl Default for EmpiricalCalibration {
    fn default() -> Self {
        Self {
            source_kind: String::from("canonical_oncology_5state"),
            row_count: 0,
            life_expectancy_e0: 78.7,
            life_expectancy_se: 1.5,
            annual_drug_cost_soc: 4_200.0,
            annual_drug_cost_mono: 8_800.0,
            annual_drug_cost_targeted: 15_600.0,
            annual_drug_cost_combo: 26_500.0,
            drug_cost_cv: 0.16,
            acute_toll_cost: 16_500.0,
            progressed_annual_cost: 19_200.0,
        }
    }
}

/// Parsed CSV input variant automatically detected from CSV headers.
enum ParsedInput {
    /// Pre-generated matched-draw PSA matrix `(C, E, Theta)`.
    MatchedPsaDraws { draws: PsaDraws, row_count: usize },
    /// Empirical health/mortality/cost dataset used to calibrate the 5-state 4-strategy Markov model.
    EmpiricalModel(EmpiricalCalibration),
}

fn find_indexed_columns(headers: &[String], prefixes: &[&str]) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    for (col_idx, h) in headers.iter().enumerate() {
        let lower = h.trim().to_ascii_lowercase();
        for prefix in prefixes {
            if let Some(rest) = lower.strip_prefix(prefix) {
                if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(k) = rest.parse::<usize>() {
                        found.push((k, col_idx));
                        break;
                    }
                }
            }
        }
    }
    found.sort_by_key(|&(k, _)| k);
    found
}

fn try_parse_matched_psa(table: &CsvTable) -> Result<Option<PsaDraws>> {
    let cost_cols = find_indexed_columns(&table.headers, &["cost_", "cost_s", "c_", "c"]);
    let qaly_cols = find_indexed_columns(
        &table.headers,
        &["qaly_", "qaly_s", "eff_", "e_", "q_", "e"],
    );

    if cost_cols.len() < 2 || cost_cols.len() != qaly_cols.len() {
        return Ok(None);
    }

    // Verify matching strategy indices
    let d_count = cost_cols.len();
    for i in 0..d_count {
        if cost_cols[i].0 != qaly_cols[i].0 {
            return Ok(None);
        }
    }

    let n = table.rows.len();
    if n < 2 {
        return Err(MarkovceaError::InvalidParameter {
            context: String::from("matched PSA CSV"),
            detail: format!("require >= 2 PSA draws, found {n}"),
        });
    }

    let mut used = vec![false; table.headers.len()];
    let mut strategy_names = Vec::with_capacity(d_count);
    for (idx, &(strat_id, c_col)) in cost_cols.iter().enumerate() {
        used[c_col] = true;
        used[qaly_cols[idx].1] = true;
        strategy_names.push(format!("Strategy_{strat_id}"));
    }

    // Collect parameter columns: prefer theta_* / param_* or all remaining finite numeric columns (excluding draw/id)
    let mut param_cols: Vec<usize> = Vec::new();
    for (col_idx, h) in table.headers.iter().enumerate() {
        if used[col_idx] {
            continue;
        }
        let lower = h.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "draw" | "draw_id" | "iter" | "iteration" | "sim" | "sim_id" | "id" | "row"
        ) {
            continue;
        }
        // Check if first row parses as finite f64
        if let Ok(v) = table.rows[0][col_idx].trim().parse::<f64>() {
            if v.is_finite() {
                param_cols.push(col_idx);
            }
        }
    }

    let p_count = param_cols.len();
    let parameter_names: Vec<String> = param_cols
        .iter()
        .map(|&idx| table.headers[idx].clone())
        .collect();

    let mut costs_data = vec![0.0; n * d_count];
    let mut qalys_data = vec![0.0; n * d_count];
    let mut params_data = vec![0.0; n * p_count];

    for (row_idx, row) in table.rows.iter().enumerate() {
        for d in 0..d_count {
            let c_raw = row[cost_cols[d].1].trim();
            let e_raw = row[qaly_cols[d].1].trim();
            let c_val: f64 = c_raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CSV row {row_idx} cost col {}", cost_cols[d].1),
                detail: format!("cannot parse '{c_raw}' as f64"),
            })?;
            let e_val: f64 = e_raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CSV row {row_idx} qaly col {}", qaly_cols[d].1),
                detail: format!("cannot parse '{e_raw}' as f64"),
            })?;
            costs_data[row_idx * d_count + d] = c_val;
            qalys_data[row_idx * d_count + d] = e_val;
        }
        for (p_idx, &col_idx) in param_cols.iter().enumerate() {
            let p_raw = row[col_idx].trim();
            let p_val: f64 = p_raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CSV row {row_idx} param '{}'", table.headers[col_idx]),
                detail: format!("cannot parse '{p_raw}' as f64"),
            })?;
            params_data[row_idx * p_count + p_idx] = p_val;
        }
    }

    let draws = PsaDraws::from_matched_draws(
        strategy_names,
        parameter_names,
        Matrix::from_vec(n, d_count, costs_data)?,
        Matrix::from_vec(n, d_count, qalys_data)?,
        Matrix::from_vec(n, p_count, params_data)?,
    )?;
    Ok(Some(draws))
}

fn find_header_ci(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for cand in candidates {
        if let Some(pos) = headers
            .iter()
            .position(|h| h.trim().eq_ignore_ascii_case(cand))
        {
            return Some(pos);
        }
    }
    None
}

fn column_welford_valid(
    table: &CsvTable,
    col_idx: usize,
    min_val: f64,
    max_val: f64,
) -> WelfordAccumulator {
    let mut acc = WelfordAccumulator::new();
    for row in &table.rows {
        if let Ok(v) = row[col_idx].trim().parse::<f64>() {
            if v.is_finite() && v >= min_val && v <= max_val {
                let _ = acc.push(v);
            }
        }
    }
    acc
}

fn calibrate_from_empirical_csv(table: &CsvTable) -> EmpiricalCalibration {
    let mut cal = EmpiricalCalibration {
        row_count: table.rows.len(),
        ..EmpiricalCalibration::default()
    };
    let mut tags: Vec<&str> = Vec::new();

    // 1. CDC USALEEP life expectancy at birth (e0)
    if let Some(le_col) = find_header_ci(
        &table.headers,
        &["le_birth_yr", "life_expectancy", "e0", "le_birth"],
    ) {
        let acc = column_welford_valid(table, le_col, 40.0, 105.0);
        if let Some(mean_e0) = acc.mean() {
            cal.life_expectancy_e0 = mean_e0;
            if let Some(sd_e0) = acc.std_dev() {
                if sd_e0 > 0.05 {
                    cal.life_expectancy_se = sd_e0.clamp(0.25, 6.0);
                }
            }
            tags.push("cdc_usaleep");
        }
    }
    if let Some(se_col) = find_header_ci(&table.headers, &["se_le_birth_yr", "se_e0"]) {
        let acc = column_welford_valid(table, se_col, 0.01, 20.0);
        if let Some(mean_se) = acc.mean() {
            cal.life_expectancy_se = mean_se.clamp(0.25, 6.0);
        }
    }

    // 2. CMS Medicaid SDUD per-prescription drug spend -> annualized chronic drug cost
    if let (Some(rx_col), Some(amt_col)) = (
        find_header_ci(&table.headers, &["prescriptions", "tot_clms", "claims"]),
        find_header_ci(
            &table.headers,
            &["total_amount_reimbursed", "tot_drug_cst", "total_drug_cost"],
        ),
    ) {
        let mut per_rx = WelfordAccumulator::new();
        for row in &table.rows {
            if let (Ok(rx), Ok(amt)) = (
                row[rx_col].trim().parse::<f64>(),
                row[amt_col].trim().parse::<f64>(),
            ) {
                if rx > 0.0 && amt > 0.0 && rx.is_finite() && amt.is_finite() {
                    let ratio = amt / rx;
                    if ratio > 1.0 && ratio < 250_000.0 {
                        let _ = per_rx.push(ratio);
                    }
                }
            }
        }
        if let Some(mean_rx) = per_rx.mean() {
            // 12 monthly fills/yr anchors Standard of Care baseline; specialty tiers scale smoothly
            let annual_base = (12.0 * mean_rx).clamp(1_500.0, 60_000.0);
            cal.annual_drug_cost_soc = annual_base;
            cal.annual_drug_cost_mono = annual_base * 1.95;
            cal.annual_drug_cost_targeted = annual_base * 3.40;
            cal.annual_drug_cost_combo = annual_base * 5.60;
            if let Some(sd_rx) = per_rx.std_dev() {
                cal.drug_cost_cv = (sd_rx / mean_rx).clamp(0.08, 0.35);
            }
            tags.push("cms_drug_spend");
        }
    } else if let Some(dc_col) = find_header_ci(
        &table.headers,
        &["annual_drug_cost", "drug_cost", "cost_per_rx", "rx_cost"],
    ) {
        let acc = column_welford_valid(table, dc_col, 1.0, 500_000.0);
        if let Some(mean_c) = acc.mean() {
            let annual_base = if mean_c < 1_000.0 {
                (12.0 * mean_c).clamp(1_500.0, 60_000.0)
            } else {
                mean_c.clamp(1_500.0, 120_000.0)
            };
            cal.annual_drug_cost_soc = annual_base;
            cal.annual_drug_cost_mono = annual_base * 1.95;
            cal.annual_drug_cost_targeted = annual_base * 3.40;
            cal.annual_drug_cost_combo = annual_base * 5.60;
            if let Some(sd_c) = acc.std_dev() {
                if mean_c > 0.0 {
                    cal.drug_cost_cv = (sd_c / mean_c).clamp(0.08, 0.35);
                }
            }
            tags.push("cms_drug_cost");
        }
    }

    // 3. CMS Medicare HRRP / SNF post-acute episode cost -> acute-event toll & progression cost
    if let (Some(stay_col), Some(alowd_col)) = (
        find_header_ci(&table.headers, &["tot_epsd_stay_cnt", "stays", "episodes"]),
        find_header_ci(
            &table.headers,
            &["tot_alowd_amt", "tot_mdcr_pymt_amt", "allowed_amt"],
        ),
    ) {
        let mut per_stay = WelfordAccumulator::new();
        for row in &table.rows {
            if let (Ok(stays), Ok(alowd)) = (
                row[stay_col].trim().parse::<f64>(),
                row[alowd_col].trim().parse::<f64>(),
            ) {
                if stays > 0.0 && alowd > 0.0 && stays.is_finite() && alowd.is_finite() {
                    let ratio = alowd / stays;
                    if ratio > 100.0 && ratio < 500_000.0 {
                        let _ = per_stay.push(ratio);
                    }
                }
            }
        }
        if let Some(mean_stay) = per_stay.mean() {
            cal.acute_toll_cost = mean_stay.clamp(4_000.0, 80_000.0);
            cal.progressed_annual_cost = (1.15 * mean_stay).clamp(6_000.0, 120_000.0);
            tags.push("cms_hrrp");
        }
    } else if let Some(ac_col) = find_header_ci(&table.headers, &["acute_cost", "episode_cost"]) {
        let acc = column_welford_valid(table, ac_col, 100.0, 500_000.0);
        if let Some(mean_ac) = acc.mean() {
            cal.acute_toll_cost = mean_ac.clamp(4_000.0, 80_000.0);
            cal.progressed_annual_cost = (1.15 * mean_ac).clamp(6_000.0, 120_000.0);
            tags.push("empirical_acute_cost");
        }
    }

    if tags.is_empty() {
        cal.source_kind = String::from("empirical_csv_generic");
    } else {
        cal.source_kind = tags.join("+");
    }
    cal
}

fn load_input_csv(path: &Path) -> Result<ParsedInput> {
    let table = CsvTable::from_file(path)?;
    let row_count = table.rows.len();
    if let Some(draws) = try_parse_matched_psa(&table)? {
        return Ok(ParsedInput::MatchedPsaDraws { draws, row_count });
    }
    Ok(ParsedInput::EmpiricalModel(calibrate_from_empirical_csv(
        &table,
    )))
}

/// Builds the canonical 5-state, 4-strategy, 40-cycle chronic/oncology Markov CEA model
/// parameterized from `cal` (real CMS/CDC empirical moments or canonical defaults).
///
/// States: `0=Stable, 1=Progressed, 2=Acute Event, 3=Remission, 4=Dead`.
/// Strategies:
///   0: Standard of Care
///   1: Monotherapy (Gen-1)
///   2: Targeted Therapy
///   3: Combination Regimen
fn build_benchmark_markov_model(
    cal: &EmpiricalCalibration,
    cycle_correction: CycleCorrection,
    discount_method: DiscountMethod,
) -> Result<MarkovModel> {
    let gm = calibrate_gompertz_to_life_expectancy(&UsaleepCalibrationConfig {
        target_life_expectancy: cal.life_expectancy_e0,
        alpha: 0.0005,
        gamma: 0.085,
        max_age: 120.0,
        tol: 1.0e-13,
    })?;

    // Baseline cause-specific annual hazards (5x5, off-diagonal)
    let base_h = Matrix::from_vec(
        5,
        5,
        vec![
            0.0, 0.13, 0.04, 0.05, 0.02, // Stable
            0.0, 0.0, 0.09, 0.01, 0.15, // Progressed
            0.14, 0.44, 0.0, 0.04, 0.26, // Acute Event
            0.06, 0.02, 0.01, 0.0, 0.01, // Remission
            0.0, 0.0, 0.0, 0.0, 0.0, // Dead
        ],
    )?;

    let mut mono_h = base_h.clone();
    mono_h.set(0, 1, 0.13 * 0.86)?;
    mono_h.set(1, 4, 0.15 * 0.90)?;

    let mut targ_h = base_h.clone();
    targ_h.set(0, 1, 0.13 * 0.72)?;
    targ_h.set(0, 3, 0.05 * 1.25)?;
    targ_h.set(1, 4, 0.15 * 0.78)?;

    let mut combo_h = base_h.clone();
    combo_h.set(0, 1, 0.13 * 0.58)?;
    combo_h.set(0, 3, 0.05 * 1.50)?;
    combo_h.set(1, 4, 0.15 * 0.66)?;

    let mut tolls = Matrix::zeros(5, 5);
    tolls.set(0, 2, cal.acute_toll_cost)?;
    tolls.set(1, 2, cal.acute_toll_cost * 1.15)?;
    tolls.set(1, 4, cal.acute_toll_cost * 0.55)?;

    let prog_c = cal.progressed_annual_cost;
    let acute_c = cal.acute_toll_cost * 1.90;
    let rem_c = cal.annual_drug_cost_soc * 0.45;

    Ok(MarkovModel {
        state_names: vec![
            String::from("Stable"),
            String::from("Progressed"),
            String::from("Acute Event"),
            String::from("Remission"),
            String::from("Dead"),
        ],
        dead_state: Some(4),
        initial_state: vec![1.0, 0.0, 0.0, 0.0, 0.0],
        n_cycles: 40,
        cycle_length: 1.0,
        start_age: 62.0,
        discount_rate_cost: 0.03,
        discount_rate_qaly: 0.03,
        cycle_correction,
        discount_method,
        background_mortality: MortalityModel::GompertzMakeham(gm),
        strategies: vec![
            StrategySpec {
                name: String::from("Standard of Care"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![base_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![cal.annual_drug_cost_soc, prog_c, acute_c, rem_c, 0.0]],
                    state_utilities: vec![vec![0.80, 0.58, 0.44, 0.90, 0.0]],
                    initial_costs: Some(vec![800.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Monotherapy (Gen-1)"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![mono_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        cal.annual_drug_cost_mono,
                        prog_c + 0.35 * (cal.annual_drug_cost_mono - cal.annual_drug_cost_soc),
                        acute_c,
                        rem_c,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.81, 0.59, 0.44, 0.90, 0.0]],
                    initial_costs: Some(vec![1_100.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Targeted Therapy"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![targ_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        cal.annual_drug_cost_targeted,
                        prog_c + 0.45 * (cal.annual_drug_cost_targeted - cal.annual_drug_cost_soc),
                        acute_c,
                        rem_c * 1.15,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.83, 0.61, 0.45, 0.92, 0.0]],
                    initial_costs: Some(vec![1_600.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls.clone()),
                    transition_utilities: None,
                },
            },
            StrategySpec {
                name: String::from("Combination Regimen"),
                transitions: TransitionSource::CompetingRiskHazards {
                    hazards: vec![combo_h],
                    state_smrs: None,
                    mortality_combination: MortalityCombination::AdditiveHazard,
                },
                payoffs: StatePayoffs {
                    state_costs: vec![vec![
                        cal.annual_drug_cost_combo,
                        prog_c + 0.55 * (cal.annual_drug_cost_combo - cal.annual_drug_cost_soc),
                        acute_c,
                        rem_c * 1.30,
                        0.0,
                    ]],
                    state_utilities: vec![vec![0.85, 0.63, 0.45, 0.93, 0.0]],
                    initial_costs: Some(vec![2_400.0, 0.0, 0.0, 0.0, 0.0]),
                    transition_costs: Some(tolls),
                    transition_utilities: None,
                },
            },
        ],
    })
}

/// Builds the 10-parameter Cholesky-correlated PSA specification (LogNormal HRs, Gamma costs,
/// Beta utilities, and a 3-component Dirichlet transition-weight block).
fn build_benchmark_psa_config(
    cal: &EmpiricalCalibration,
    n_draws: usize,
    seed: u64,
    n_threads: usize,
) -> Result<PsaConfig> {
    let mut corr = Matrix::identity(10);
    // Positive Spearman correlation between Targeted & Combination HRs (+0.65)
    corr.set(0, 1, 0.65)?;
    corr.set(1, 0, 0.65)?;
    // Positive correlation between Targeted & Combination drug costs (+0.55)
    corr.set(2, 3, 0.55)?;
    corr.set(3, 2, 0.55)?;
    // Positive correlation between Stable & Progressed utilities (+0.50)
    corr.set(5, 6, 0.50)?;
    corr.set(6, 5, 0.50)?;

    let cv = cal.drug_cost_cv;
    Ok(PsaConfig {
        n_draws,
        seed,
        n_threads,
        parameters: vec![
            ParameterSpec {
                name: String::from("hr_targeted"),
                distribution: Distribution::lognormal_from_mean_se(0.72, 0.075)?,
            },
            ParameterSpec {
                name: String::from("hr_combo"),
                distribution: Distribution::lognormal_from_mean_se(0.58, 0.070)?,
            },
            ParameterSpec {
                name: String::from("cost_targeted"),
                distribution: Distribution::gamma_from_mean_se(
                    cal.annual_drug_cost_targeted,
                    cal.annual_drug_cost_targeted * cv,
                )?,
            },
            ParameterSpec {
                name: String::from("cost_combo"),
                distribution: Distribution::gamma_from_mean_se(
                    cal.annual_drug_cost_combo,
                    cal.annual_drug_cost_combo * cv,
                )?,
            },
            ParameterSpec {
                name: String::from("cost_acute_toll"),
                distribution: Distribution::gamma_from_mean_se(
                    cal.acute_toll_cost,
                    cal.acute_toll_cost * 0.18,
                )?,
            },
            ParameterSpec {
                name: String::from("u_stable"),
                distribution: Distribution::beta_from_mean_se(0.80, 0.035)?,
            },
            ParameterSpec {
                name: String::from("u_progressed"),
                distribution: Distribution::beta_from_mean_se(0.58, 0.045)?,
            },
            // 3-component Dirichlet simplex governing baseline Stable exit allocation
            ParameterSpec {
                name: String::from("dir_prog_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("dir_acute_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
            ParameterSpec {
                name: String::from("dir_rem_share"),
                distribution: Distribution::Fixed { value: 0.0 },
            },
        ],
        dirichlet_blocks: vec![DirichletBlock {
            alphas: vec![65.0, 20.0, 25.0],
            param_indices: vec![7, 8, 9],
        }],
        correlation: Some(CorrelationMatrix {
            matrix: corr,
            correlation_type: CorrelationType::Spearman,
        }),
    })
}

/// Zero-allocation in-place PSA runner for the 5-state 4-strategy oncology model.
fn run_benchmark_psa(
    cal: &EmpiricalCalibration,
    n_draws: usize,
    seed: u64,
    n_threads: usize,
) -> Result<PsaDraws> {
    let psa_cfg = build_benchmark_psa_config(cal, n_draws, seed, n_threads)?;
    let soc_cost = cal.annual_drug_cost_soc;
    let prog_c = cal.progressed_annual_cost;

    run_psa_in_place(
        &psa_cfg,
        || {
            build_benchmark_markov_model(
                cal,
                CycleCorrection::HalfCycle,
                DiscountMethod::DiscreteStart,
            )
        },
        move |theta, model| {
            let hr_targ = theta[0];
            let hr_combo = theta[1];
            let c_targ = theta[2];
            let c_combo = theta[3];
            let c_acute = theta[4];
            let u_stab = theta[5];
            let u_prog = theta[6];
            // Total non-death exit hazard from Stable = 0.22; allocate via Dirichlet draw
            let h_prog_base = 0.22 * theta[7];
            let h_acute_base = 0.22 * theta[8];
            let h_rem_base = 0.22 * theta[9];

            for (d, strat) in model.strategies.iter_mut().enumerate() {
                if let TransitionSource::CompetingRiskHazards {
                    ref mut hazards, ..
                } = strat.transitions
                {
                    let h = &mut hazards[0];
                    match d {
                        0 => {
                            h.set(0, 1, h_prog_base)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base)?;
                        }
                        1 => {
                            h.set(0, 1, h_prog_base * 0.86)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base)?;
                        }
                        2 => {
                            h.set(0, 1, h_prog_base * hr_targ)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base * 1.25)?;
                            h.set(1, 4, 0.15 * (0.5 + 0.4 * hr_targ))?;
                        }
                        3 => {
                            h.set(0, 1, h_prog_base * hr_combo)?;
                            h.set(0, 2, h_acute_base)?;
                            h.set(0, 3, h_rem_base * 1.50)?;
                            h.set(1, 4, 0.15 * (0.4 + 0.45 * hr_combo))?;
                        }
                        _ => {}
                    }
                }

                // Update state payoffs & acute tolls in-place (zero allocations)
                match d {
                    2 => {
                        strat.payoffs.state_costs[0][0] = c_targ;
                        strat.payoffs.state_costs[0][1] =
                            prog_c + 0.45 * (c_targ - soc_cost).max(0.0);
                    }
                    3 => {
                        strat.payoffs.state_costs[0][0] = c_combo;
                        strat.payoffs.state_costs[0][1] =
                            prog_c + 0.55 * (c_combo - soc_cost).max(0.0);
                    }
                    _ => {}
                }
                strat.payoffs.state_costs[0][2] = c_acute * 1.90;
                if let Some(ref mut tolls) = strat.payoffs.transition_costs {
                    tolls.set(0, 2, c_acute)?;
                    tolls.set(1, 2, c_acute * 1.15)?;
                    tolls.set(1, 4, c_acute * 0.55)?;
                }
                let u_boost = match d {
                    0 => 0.0,
                    1 => 0.01,
                    2 => 0.03,
                    _ => 0.05,
                };
                strat.payoffs.state_utilities[0][0] = (u_stab + u_boost).clamp(0.05, 0.99);
                strat.payoffs.state_utilities[0][1] = (u_prog + u_boost).clamp(0.05, 0.98);
            }
            Ok(())
        },
    )
}

fn dominance_label(status: DominanceStatus) -> &'static str {
    match status {
        DominanceStatus::Undominated => "undominated",
        DominanceStatus::StrictlyDominated => "strictly_dominated",
        DominanceStatus::ExtendedlyDominated => "extendedly_dominated",
    }
}

fn cohort_results_to_json(results: &[CohortResult]) -> JsonValue {
    JsonValue::Array(
        results
            .iter()
            .map(|r| {
                JsonValue::Object(vec![
                    (
                        String::from("strategy_index"),
                        JsonValue::Number(r.strategy_index as f64),
                    ),
                    (
                        String::from("strategy_name"),
                        JsonValue::String(r.strategy_name.clone()),
                    ),
                    (String::from("total_cost"), JsonValue::Number(r.total_cost)),
                    (String::from("total_qaly"), JsonValue::Number(r.total_qaly)),
                    (
                        String::from("undiscounted_cost"),
                        JsonValue::Number(r.undiscounted_cost),
                    ),
                    (
                        String::from("undiscounted_qaly"),
                        JsonValue::Number(r.undiscounted_qaly),
                    ),
                    (String::from("life_years"), JsonValue::Number(r.life_years)),
                ])
            })
            .collect(),
    )
}

fn frontier_to_json(frontier: &FrontierResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("frontier_indices"),
            JsonValue::Array(
                frontier
                    .frontier_indices
                    .iter()
                    .map(|&idx| JsonValue::Number(idx as f64))
                    .collect(),
            ),
        ),
        (
            String::from("rows"),
            JsonValue::Array(
                frontier
                    .rows
                    .iter()
                    .map(|row| {
                        JsonValue::Object(vec![
                            (
                                String::from("strategy_index"),
                                JsonValue::Number(row.strategy_index as f64),
                            ),
                            (
                                String::from("strategy_name"),
                                JsonValue::String(row.strategy_name.clone()),
                            ),
                            (
                                String::from("expected_cost"),
                                JsonValue::Number(row.expected_cost),
                            ),
                            (
                                String::from("expected_qaly"),
                                JsonValue::Number(row.expected_qaly),
                            ),
                            (
                                String::from("status"),
                                JsonValue::String(String::from(dominance_label(row.status))),
                            ),
                            (
                                String::from("incremental_cost"),
                                row.incremental_cost
                                    .map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                String::from("incremental_qaly"),
                                row.incremental_qaly
                                    .map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                String::from("icer"),
                                row.icer.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                String::from("comparator_index"),
                                row.comparator_index
                                    .map_or(JsonValue::Null, |c| JsonValue::Number(c as f64)),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn nmb_to_json(nmb: &[NmbSummary]) -> JsonValue {
    JsonValue::Array(
        nmb.iter()
            .map(|s| {
                JsonValue::Object(vec![
                    (
                        String::from("strategy_index"),
                        JsonValue::Number(s.strategy_index as f64),
                    ),
                    (
                        String::from("strategy_name"),
                        JsonValue::String(s.strategy_name.clone()),
                    ),
                    (String::from("wtp"), JsonValue::Number(s.wtp)),
                    (String::from("mean_nmb"), JsonValue::Number(s.mean_nmb)),
                    (String::from("sd_nmb"), JsonValue::Number(s.sd_nmb)),
                    (String::from("mean_inmb"), JsonValue::Number(s.mean_inmb)),
                    (
                        String::from("mean_nhb"),
                        s.mean_nhb.map_or(JsonValue::Null, JsonValue::Number),
                    ),
                    (
                        String::from("prob_inmb_positive"),
                        JsonValue::Number(s.prob_inmb_positive),
                    ),
                ])
            })
            .collect(),
    )
}

fn ceac_to_json(ceac: &CeacCeafResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("n_draws"),
            JsonValue::Number(ceac.n_draws as f64),
        ),
        (
            String::from("strategy_names"),
            JsonValue::Array(
                ceac.strategy_names
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        ),
        (
            String::from("points"),
            JsonValue::Array(
                ceac.points
                    .iter()
                    .map(|p| {
                        JsonValue::Object(vec![
                            (String::from("wtp"), JsonValue::Number(p.wtp)),
                            (
                                String::from("optimal_strategy"),
                                JsonValue::Number(p.optimal_strategy as f64),
                            ),
                            (String::from("ceaf_prob"), JsonValue::Number(p.ceaf_prob)),
                            (
                                String::from("ceac_probs"),
                                JsonValue::from_f64_slice(&p.ceac_probs),
                            ),
                            (
                                String::from("expected_nmb"),
                                JsonValue::from_f64_slice(&p.expected_nmb),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn evpi_to_json(evpi: &EvpiResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("n_draws"),
            JsonValue::Number(evpi.n_draws as f64),
        ),
        (
            String::from("points"),
            JsonValue::Array(
                evpi.points
                    .iter()
                    .map(|p| {
                        JsonValue::Object(vec![
                            (String::from("wtp"), JsonValue::Number(p.wtp)),
                            (String::from("evpi"), JsonValue::Number(p.evpi)),
                            (String::from("mcse"), JsonValue::Number(p.mcse)),
                            (
                                String::from("optimal_strategy"),
                                JsonValue::Number(p.optimal_strategy as f64),
                            ),
                            (
                                String::from("population_evpi"),
                                p.population_evpi.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn evppi_to_json(evppi: &EvppiResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("parameter_names"),
            JsonValue::Array(
                evppi
                    .parameter_names
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        ),
        (
            String::from("n_draws"),
            JsonValue::Number(evppi.n_draws as f64),
        ),
        (
            String::from("points"),
            JsonValue::Array(
                evppi
                    .points
                    .iter()
                    .map(|p| {
                        JsonValue::Object(vec![
                            (String::from("wtp"), JsonValue::Number(p.wtp)),
                            (String::from("evppi"), JsonValue::Number(p.evppi)),
                            (String::from("evpi"), JsonValue::Number(p.evpi)),
                            (
                                String::from("evppi_to_evpi_ratio"),
                                JsonValue::Number(p.evppi_to_evpi_ratio),
                            ),
                            (
                                String::from("standard_error"),
                                p.standard_error.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                String::from("cv_evppi"),
                                p.cv_evppi.map_or(JsonValue::Null, JsonValue::Number),
                            ),
                            (
                                String::from("diagnostics"),
                                JsonValue::Array(
                                    p.diagnostics
                                        .iter()
                                        .map(|d| {
                                            JsonValue::Object(vec![
                                                (
                                                    String::from("strategy_index"),
                                                    JsonValue::Number(d.strategy_index as f64),
                                                ),
                                                (
                                                    String::from("r_squared"),
                                                    JsonValue::Number(d.r_squared),
                                                ),
                                                (
                                                    String::from("adj_r_squared"),
                                                    JsonValue::Number(d.adj_r_squared),
                                                ),
                                                (String::from("edf"), JsonValue::Number(d.edf)),
                                                (
                                                    String::from("residual_df"),
                                                    JsonValue::Number(d.residual_df),
                                                ),
                                                (
                                                    String::from("gcv_score"),
                                                    JsonValue::Number(d.gcv_score),
                                                ),
                                                (
                                                    String::from("selected_penalties"),
                                                    JsonValue::from_f64_slice(
                                                        &d.selected_penalties,
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn microsim_to_json(ms: &MicrosimResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            String::from("n_patients"),
            JsonValue::Number(ms.n_patients as f64),
        ),
        (String::from("used_crn"), JsonValue::Bool(ms.used_crn)),
        (
            String::from("strategies"),
            JsonValue::Array(
                ms.strategies
                    .iter()
                    .map(|s| {
                        JsonValue::Object(vec![
                            (
                                String::from("strategy_index"),
                                JsonValue::Number(s.strategy_index as f64),
                            ),
                            (
                                String::from("strategy_name"),
                                JsonValue::String(s.strategy_name.clone()),
                            ),
                            (String::from("mean_cost"), JsonValue::Number(s.mean_cost)),
                            (String::from("sd_cost"), JsonValue::Number(s.sd_cost)),
                            (String::from("mcse_cost"), JsonValue::Number(s.mcse_cost)),
                            (String::from("mean_qaly"), JsonValue::Number(s.mean_qaly)),
                            (String::from("sd_qaly"), JsonValue::Number(s.sd_qaly)),
                            (String::from("mcse_qaly"), JsonValue::Number(s.mcse_qaly)),
                            (
                                String::from("mean_life_years"),
                                JsonValue::Number(s.mean_life_years),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            String::from("incremental_vs_reference"),
            JsonValue::Array(
                ms.incremental_vs_reference
                    .iter()
                    .map(|inc| {
                        JsonValue::Object(vec![
                            (
                                String::from("strategy_index"),
                                JsonValue::Number(inc.strategy_index as f64),
                            ),
                            (
                                String::from("mean_delta_cost"),
                                JsonValue::Number(inc.mean_delta_cost),
                            ),
                            (
                                String::from("mcse_delta_cost"),
                                JsonValue::Number(inc.mcse_delta_cost),
                            ),
                            (
                                String::from("mean_delta_qaly"),
                                JsonValue::Number(inc.mean_delta_qaly),
                            ),
                            (
                                String::from("mcse_delta_qaly"),
                                JsonValue::Number(inc.mcse_delta_qaly),
                            ),
                            (
                                String::from("cov_delta_cost_qaly"),
                                JsonValue::Number(inc.cov_delta_cost_qaly),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn psa_summaries(draws: &PsaDraws) -> Vec<StrategySummary> {
    let n = draws.n_draws();
    let d_count = draws.n_strategies();
    let c_slice = draws.costs.as_slice();
    let e_slice = draws.qalys.as_slice();
    let mut out = Vec::with_capacity(d_count);
    for d in 0..d_count {
        let mut c_acc = WelfordAccumulator::new();
        let mut e_acc = WelfordAccumulator::new();
        for i in 0..n {
            let _ = c_acc.push(c_slice[i * d_count + d]);
            let _ = e_acc.push(e_slice[i * d_count + d]);
        }
        out.push(StrategySummary {
            strategy_index: d,
            strategy_name: draws.strategy_names[d].clone(),
            expected_cost: c_acc.mean().unwrap_or(0.0),
            expected_qaly: e_acc.mean().unwrap_or(0.0),
        });
    }
    out
}

fn emit_json(payload: &JsonValue, output_path: Option<&Path>) -> Result<()> {
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| MarkovceaError::IoError {
                    context: parent.display().to_string(),
                    detail: e.to_string(),
                })?;
            }
        }
        payload.write_file(path)?;
    }
    print!("{}", payload.to_json_pretty());
    Ok(())
}

fn cmd_estimate(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let n_threads = effective_threads(opts.threads);
    let t0 = Instant::now();

    let parsed = match &opts.input {
        Some(path) => load_input_csv(path)?,
        None => ParsedInput::EmpiricalModel(EmpiricalCalibration::default()),
    };

    let payload = match parsed {
        ParsedInput::MatchedPsaDraws { draws, row_count } => {
            let summaries = psa_summaries(&draws);
            let frontier = compute_frontier(&summaries)?;
            let wtp_ref = opts
                .wtp_grid
                .iter()
                .copied()
                .find(|&w| (w - 100_000.0).abs() < 1.0)
                .unwrap_or(opts.wtp_grid[opts.wtp_grid.len() / 2]);
            let nmb = compute_nmb(&draws, wtp_ref, 0)?;
            let ceac = compute_ceac_ceaf_with_threads(&draws, &opts.wtp_grid, n_threads)?;
            let evpi = compute_evpi_with_threads(&draws, &opts.wtp_grid, None, n_threads)?;

            let mut evppi_entries = Vec::new();
            if draws.n_parameters() >= 1 {
                let focal: Vec<usize> = (0..draws.n_parameters().min(2)).collect();
                let evppi_gam = compute_evppi_with_threads(
                    &draws,
                    &opts.wtp_grid,
                    &EvppiConfig {
                        parameter_indices: focal.clone(),
                        method: EvppiMethod::GamSpline {
                            n_knots: 10,
                            penalty: 1.0,
                            auto_gcv: true,
                            include_interactions: focal.len() == 2,
                        },
                        use_incremental_nmb: true,
                        bootstrap_replicates: 0,
                        cv_folds: 0,
                        seed: opts.seed,
                        population: None,
                    },
                    n_threads,
                )?;
                let evppi_poly = compute_evppi_with_threads(
                    &draws,
                    &opts.wtp_grid,
                    &EvppiConfig {
                        parameter_indices: focal,
                        method: EvppiMethod::Polynomial { degree: 3 },
                        use_incremental_nmb: true,
                        bootstrap_replicates: 0,
                        cv_folds: 0,
                        seed: opts.seed,
                        population: None,
                    },
                    n_threads,
                )?;
                evppi_entries.push((String::from("gam_spline"), evppi_to_json(&evppi_gam)));
                evppi_entries.push((String::from("polynomial_deg3"), evppi_to_json(&evppi_poly)));
            }

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            JsonValue::Object(vec![
                (
                    String::from("command"),
                    JsonValue::String(String::from("estimate")),
                ),
                (
                    String::from("input_mode"),
                    JsonValue::String(String::from("matched_psa_draws")),
                ),
                (
                    String::from("input_rows"),
                    JsonValue::Number(row_count as f64),
                ),
                (String::from("threads"), JsonValue::Number(n_threads as f64)),
                (
                    String::from("n_draws"),
                    JsonValue::Number(draws.n_draws() as f64),
                ),
                (
                    String::from("n_strategies"),
                    JsonValue::Number(draws.n_strategies() as f64),
                ),
                (
                    String::from("n_parameters"),
                    JsonValue::Number(draws.n_parameters() as f64),
                ),
                (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
                (String::from("frontier"), frontier_to_json(&frontier)),
                (String::from("nmb_reference"), nmb_to_json(&nmb)),
                (String::from("ceac_ceaf"), ceac_to_json(&ceac)),
                (String::from("evpi"), evpi_to_json(&evpi)),
                (String::from("evppi"), JsonValue::Object(evppi_entries)),
            ])
        }
        ParsedInput::EmpiricalModel(cal) => {
            let n_draws = opts.draws.unwrap_or(10_000);
            let n_microsim = opts.microsim.unwrap_or(0);
            let model = build_benchmark_markov_model(
                &cal,
                CycleCorrection::HalfCycle,
                DiscountMethod::DiscreteStart,
            )?;
            let cohort = run_all_strategies(&model)?;
            let det_summaries: Vec<StrategySummary> = cohort
                .iter()
                .map(|r| StrategySummary {
                    strategy_index: r.strategy_index,
                    strategy_name: r.strategy_name.clone(),
                    expected_cost: r.total_cost,
                    expected_qaly: r.total_qaly,
                })
                .collect();
            let det_frontier = compute_frontier(&det_summaries)?;

            let psa = run_benchmark_psa(&cal, n_draws, opts.seed, n_threads)?;
            let psa_sum = psa_summaries(&psa);
            let psa_frontier = compute_frontier(&psa_sum)?;
            let wtp_ref = opts
                .wtp_grid
                .iter()
                .copied()
                .find(|&w| (w - 100_000.0).abs() < 1.0)
                .unwrap_or(opts.wtp_grid[opts.wtp_grid.len() / 2]);
            let nmb = compute_nmb(&psa, wtp_ref, 0)?;
            let ceac = compute_ceac_ceaf_with_threads(&psa, &opts.wtp_grid, n_threads)?;
            let evpi = compute_evpi_with_threads(&psa, &opts.wtp_grid, None, n_threads)?;
            let evppi_gam = compute_evppi_with_threads(
                &psa,
                &opts.wtp_grid,
                &EvppiConfig {
                    parameter_indices: vec![0, 1],
                    method: EvppiMethod::GamSpline {
                        n_knots: 10,
                        penalty: 1.0,
                        auto_gcv: true,
                        include_interactions: true,
                    },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;
            let evppi_poly = compute_evppi_with_threads(
                &psa,
                &opts.wtp_grid,
                &EvppiConfig {
                    parameter_indices: vec![0, 1],
                    method: EvppiMethod::Polynomial { degree: 3 },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;

            let microsim_json = if n_microsim >= 2 {
                let mut ms_cfg = MicrosimConfig::new(n_microsim, opts.seed)?;
                ms_cfg.n_threads = n_threads;
                let ms = run_microsim(&model, &ms_cfg)?;
                microsim_to_json(&ms)
            } else {
                JsonValue::Null
            };

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            JsonValue::Object(vec![
                (
                    String::from("command"),
                    JsonValue::String(String::from("estimate")),
                ),
                (
                    String::from("input_mode"),
                    JsonValue::String(cal.source_kind.clone()),
                ),
                (
                    String::from("input_rows"),
                    JsonValue::Number(cal.row_count as f64),
                ),
                (String::from("threads"), JsonValue::Number(n_threads as f64)),
                (String::from("n_draws"), JsonValue::Number(n_draws as f64)),
                (
                    String::from("n_microsim"),
                    JsonValue::Number(n_microsim as f64),
                ),
                (
                    String::from("calibrated_life_expectancy_e0"),
                    JsonValue::Number(cal.life_expectancy_e0),
                ),
                (
                    String::from("calibrated_soc_drug_cost"),
                    JsonValue::Number(cal.annual_drug_cost_soc),
                ),
                (
                    String::from("calibrated_acute_toll_cost"),
                    JsonValue::Number(cal.acute_toll_cost),
                ),
                (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
                (
                    String::from("deterministic_cohort"),
                    cohort_results_to_json(&cohort),
                ),
                (
                    String::from("deterministic_frontier"),
                    frontier_to_json(&det_frontier),
                ),
                (
                    String::from("psa_frontier"),
                    frontier_to_json(&psa_frontier),
                ),
                (String::from("nmb_reference"), nmb_to_json(&nmb)),
                (String::from("ceac_ceaf"), ceac_to_json(&ceac)),
                (String::from("evpi"), evpi_to_json(&evpi)),
                (
                    String::from("evppi"),
                    JsonValue::Object(vec![
                        (String::from("gam_spline"), evppi_to_json(&evppi_gam)),
                        (String::from("polynomial_deg3"), evppi_to_json(&evppi_poly)),
                    ]),
                ),
                (String::from("microsim"), microsim_json),
            ])
        }
    };

    emit_json(&payload, opts.output.as_deref())
}

fn cmd_parity(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let n_threads = effective_threads(opts.threads);
    let t0 = Instant::now();

    let parsed = match &opts.input {
        Some(path) => load_input_csv(path)?,
        None => ParsedInput::EmpiricalModel(EmpiricalCalibration::default()),
    };

    // Always include deterministic 5-state 4-strategy 40-cycle cohort parity across all 4 cycle corrections
    let cal_for_cohort = match &parsed {
        ParsedInput::EmpiricalModel(c) => c.clone(),
        ParsedInput::MatchedPsaDraws { .. } => EmpiricalCalibration::default(),
    };
    let mut cohort_by_rule = Vec::new();
    for &(label, corr, disc) in &[
        (
            "none_discrete_start",
            CycleCorrection::None,
            DiscountMethod::DiscreteStart,
        ),
        (
            "half_cycle_discrete_start",
            CycleCorrection::HalfCycle,
            DiscountMethod::DiscreteStart,
        ),
        (
            "life_table_continuous",
            CycleCorrection::LifeTable,
            DiscountMethod::Continuous,
        ),
        (
            "simpson_continuous",
            CycleCorrection::Simpson,
            DiscountMethod::Continuous,
        ),
    ] {
        let m = build_benchmark_markov_model(&cal_for_cohort, corr, disc)?;
        let res = run_all_strategies(&m)?;
        let sums: Vec<StrategySummary> = res
            .iter()
            .map(|r| StrategySummary {
                strategy_index: r.strategy_index,
                strategy_name: r.strategy_name.clone(),
                expected_cost: r.total_cost,
                expected_qaly: r.total_qaly,
            })
            .collect();
        let fr = compute_frontier(&sums)?;
        cohort_by_rule.push((
            String::from(label),
            JsonValue::Object(vec![
                (String::from("strategies"), cohort_results_to_json(&res)),
                (String::from("frontier"), frontier_to_json(&fr)),
            ]),
        ));
    }

    let (draws, input_mode, input_rows) = match parsed {
        ParsedInput::MatchedPsaDraws { draws, row_count } => {
            (draws, String::from("matched_psa_draws"), row_count)
        }
        ParsedInput::EmpiricalModel(cal) => {
            let n_draws = opts.draws.unwrap_or(5_000);
            let psa = run_benchmark_psa(&cal, n_draws, opts.seed, n_threads)?;
            (psa, cal.source_kind, cal.row_count)
        }
    };

    let psa_sum = psa_summaries(&draws);
    let psa_frontier = compute_frontier(&psa_sum)?;
    let nmb_100k = compute_nmb(&draws, 100_000.0, 0)?;
    let ceac = compute_ceac_ceaf_with_threads(&draws, &opts.wtp_grid, n_threads)?;
    let evpi = compute_evpi_with_threads(&draws, &opts.wtp_grid, None, n_threads)?;

    // Exact Strong-Oakley-Brennan (2014) EVPPI parity across Polynomial QR, Fixed-Penalty GAM, Auto-GCV GAM, and GP
    let mut evppi_entries = Vec::new();
    let p_count = draws.n_parameters();
    if p_count >= 1 {
        let focal_single = vec![0usize];
        let focal_joint: Vec<usize> = (0..p_count.min(2)).collect();

        let poly_single = compute_evppi_with_threads(
            &draws,
            &opts.wtp_grid,
            &EvppiConfig {
                parameter_indices: focal_single.clone(),
                method: EvppiMethod::Polynomial { degree: 3 },
                use_incremental_nmb: true,
                bootstrap_replicates: 100,
                cv_folds: 5,
                seed: opts.seed,
                population: None,
            },
            n_threads,
        )?;
        let gam_fixed_single = compute_evppi_with_threads(
            &draws,
            &opts.wtp_grid,
            &EvppiConfig {
                parameter_indices: focal_single.clone(),
                method: EvppiMethod::GamSpline {
                    n_knots: 10,
                    penalty: 1.0,
                    auto_gcv: false,
                    include_interactions: false,
                },
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 0,
                seed: opts.seed,
                population: None,
            },
            n_threads,
        )?;
        let gam_gcv_single = compute_evppi_with_threads(
            &draws,
            &opts.wtp_grid,
            &EvppiConfig {
                parameter_indices: focal_single,
                method: EvppiMethod::GamSpline {
                    n_knots: 10,
                    penalty: 1.0,
                    auto_gcv: true,
                    include_interactions: false,
                },
                use_incremental_nmb: true,
                bootstrap_replicates: 0,
                cv_folds: 0,
                seed: opts.seed,
                population: None,
            },
            n_threads,
        )?;

        evppi_entries.push((
            String::from("poly_deg3_param0"),
            evppi_to_json(&poly_single),
        ));
        evppi_entries.push((
            String::from("gam_fixed_eta1_param0"),
            evppi_to_json(&gam_fixed_single),
        ));
        evppi_entries.push((
            String::from("gam_auto_gcv_param0"),
            evppi_to_json(&gam_gcv_single),
        ));

        if focal_joint.len() >= 2 {
            let poly_joint = compute_evppi_with_threads(
                &draws,
                &opts.wtp_grid,
                &EvppiConfig {
                    parameter_indices: focal_joint.clone(),
                    method: EvppiMethod::Polynomial { degree: 3 },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;
            let gam_joint = compute_evppi_with_threads(
                &draws,
                &opts.wtp_grid,
                &EvppiConfig {
                    parameter_indices: focal_joint.clone(),
                    method: EvppiMethod::GamSpline {
                        n_knots: 8,
                        penalty: 1.0,
                        auto_gcv: true,
                        include_interactions: true,
                    },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;
            let gp_joint = compute_evppi_with_threads(
                &draws,
                &opts.wtp_grid,
                &EvppiConfig {
                    parameter_indices: focal_joint,
                    method: EvppiMethod::GaussianProcess {
                        n_inducing: 80,
                        length_scale: None,
                        nugget: None,
                    },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;
            evppi_entries.push((
                String::from("poly_deg3_joint01"),
                evppi_to_json(&poly_joint),
            ));
            evppi_entries.push((
                String::from("gam_auto_gcv_joint01"),
                evppi_to_json(&gam_joint),
            ));
            evppi_entries.push((String::from("gp_sor_joint01"), evppi_to_json(&gp_joint)));
        }

        // Single-parameter EVPPI sweep across all parameters (up to first 10) for full VoI ranking
        let mut single_param_sweep = Vec::new();
        for p_idx in 0..p_count.min(10) {
            let res = compute_evppi_with_threads(
                &draws,
                &[100_000.0],
                &EvppiConfig {
                    parameter_indices: vec![p_idx],
                    method: EvppiMethod::Polynomial { degree: 3 },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed: opts.seed,
                    population: None,
                },
                n_threads,
            )?;
            let pt = &res.points[0];
            single_param_sweep.push(JsonValue::Object(vec![
                (String::from("param_index"), JsonValue::Number(p_idx as f64)),
                (
                    String::from("param_name"),
                    JsonValue::String(draws.parameter_names[p_idx].clone()),
                ),
                (String::from("evppi_100k"), JsonValue::Number(pt.evppi)),
                (
                    String::from("evppi_to_evpi_ratio"),
                    JsonValue::Number(pt.evppi_to_evpi_ratio),
                ),
            ]));
        }
        evppi_entries.push((
            String::from("single_param_sweep_100k"),
            JsonValue::Array(single_param_sweep),
        ));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let payload = JsonValue::Object(vec![
        (
            String::from("command"),
            JsonValue::String(String::from("parity")),
        ),
        (String::from("input_mode"), JsonValue::String(input_mode)),
        (
            String::from("input_rows"),
            JsonValue::Number(input_rows as f64),
        ),
        (
            String::from("n_draws"),
            JsonValue::Number(draws.n_draws() as f64),
        ),
        (
            String::from("n_strategies"),
            JsonValue::Number(draws.n_strategies() as f64),
        ),
        (
            String::from("n_parameters"),
            JsonValue::Number(draws.n_parameters() as f64),
        ),
        (String::from("threads"), JsonValue::Number(n_threads as f64)),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
        (
            String::from("deterministic_cohort_parity"),
            JsonValue::Object(cohort_by_rule),
        ),
        (
            String::from("psa_frontier"),
            frontier_to_json(&psa_frontier),
        ),
        (String::from("nmb_100k"), nmb_to_json(&nmb_100k)),
        (String::from("ceac_ceaf"), ceac_to_json(&ceac)),
        (String::from("evpi"), evpi_to_json(&evpi)),
        (String::from("evppi"), JsonValue::Object(evppi_entries)),
    ]);

    emit_json(&payload, opts.output.as_deref())
}

struct BenchIterationOutcome {
    total_ms: f64,
    cohort_ms: f64,
    psa_ms: f64,
    microsim_ms: f64,
    ceac_evpi_ms: f64,
    evppi_poly_ms: f64,
    evppi_gam_ms: f64,
    frontier: FrontierResult,
    evpi_100k: f64,
    evppi_poly_100k: f64,
    evppi_gam_100k: f64,
    ceaf_100k: f64,
    optimal_strategy_100k: usize,
    microsim_mean_cost_0: Option<f64>,
    microsim_mean_qaly_0: Option<f64>,
}

fn run_bench_iteration_empirical(
    cal: &EmpiricalCalibration,
    n_draws: usize,
    n_microsim: usize,
    seed: u64,
    n_threads: usize,
    wtp_grid: &[f64],
) -> Result<BenchIterationOutcome> {
    let t_total = Instant::now();

    let t_c = Instant::now();
    let model = build_benchmark_markov_model(
        cal,
        CycleCorrection::HalfCycle,
        DiscountMethod::DiscreteStart,
    )?;
    let _cohort = run_all_strategies(&model)?;
    let cohort_ms = t_c.elapsed().as_secs_f64() * 1_000.0;

    let t_psa = Instant::now();
    let psa = run_benchmark_psa(cal, n_draws, seed, n_threads)?;
    let psa_ms = t_psa.elapsed().as_secs_f64() * 1_000.0;

    let (microsim_ms, ms_c0, ms_e0) = if n_microsim >= 2 {
        let t_ms = Instant::now();
        let mut ms_cfg = MicrosimConfig::new(n_microsim, seed)?;
        ms_cfg.n_threads = n_threads;
        let ms = run_microsim(&model, &ms_cfg)?;
        let dt = t_ms.elapsed().as_secs_f64() * 1_000.0;
        (
            dt,
            Some(ms.strategies[0].mean_cost),
            Some(ms.strategies[0].mean_qaly),
        )
    } else {
        (0.0, None, None)
    };

    let t_voi = Instant::now();
    let sums = psa_summaries(&psa);
    let frontier = compute_frontier(&sums)?;
    let ceac = compute_ceac_ceaf_with_threads(&psa, wtp_grid, n_threads)?;
    let evpi = compute_evpi_with_threads(&psa, wtp_grid, None, n_threads)?;
    let ceac_evpi_ms = t_voi.elapsed().as_secs_f64() * 1_000.0;

    let t_ep = Instant::now();
    let evppi_poly = compute_evppi_with_threads(
        &psa,
        wtp_grid,
        &EvppiConfig {
            parameter_indices: vec![0, 1],
            method: EvppiMethod::Polynomial { degree: 3 },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed,
            population: None,
        },
        n_threads,
    )?;
    let evppi_poly_ms = t_ep.elapsed().as_secs_f64() * 1_000.0;

    let t_eg = Instant::now();
    let evppi_gam = compute_evppi_with_threads(
        &psa,
        wtp_grid,
        &EvppiConfig {
            parameter_indices: vec![0, 1],
            method: EvppiMethod::GamSpline {
                n_knots: 10,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: false,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed,
            population: None,
        },
        n_threads,
    )?;
    let evppi_gam_ms = t_eg.elapsed().as_secs_f64() * 1_000.0;

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    let w100_idx = wtp_grid
        .iter()
        .position(|&w| (w - 100_000.0).abs() < 1.0)
        .unwrap_or(wtp_grid.len() / 2);

    Ok(BenchIterationOutcome {
        total_ms,
        cohort_ms,
        psa_ms,
        microsim_ms,
        ceac_evpi_ms,
        evppi_poly_ms,
        evppi_gam_ms,
        frontier,
        evpi_100k: evpi.points[w100_idx].evpi,
        evppi_poly_100k: evppi_poly.points[w100_idx].evppi,
        evppi_gam_100k: evppi_gam.points[w100_idx].evppi,
        ceaf_100k: ceac.points[w100_idx].ceaf_prob,
        optimal_strategy_100k: ceac.points[w100_idx].optimal_strategy,
        microsim_mean_cost_0: ms_c0,
        microsim_mean_qaly_0: ms_e0,
    })
}

fn run_bench_iteration_matched(
    draws: &PsaDraws,
    seed: u64,
    n_threads: usize,
    wtp_grid: &[f64],
) -> Result<BenchIterationOutcome> {
    let t_total = Instant::now();
    let t_voi = Instant::now();
    let sums = psa_summaries(draws);
    let frontier = compute_frontier(&sums)?;
    let ceac = compute_ceac_ceaf_with_threads(draws, wtp_grid, n_threads)?;
    let evpi = compute_evpi_with_threads(draws, wtp_grid, None, n_threads)?;
    let ceac_evpi_ms = t_voi.elapsed().as_secs_f64() * 1_000.0;

    let w100_idx = wtp_grid
        .iter()
        .position(|&w| (w - 100_000.0).abs() < 1.0)
        .unwrap_or(wtp_grid.len() / 2);

    let (evppi_poly_ms, evppi_poly_100k, evppi_gam_ms, evppi_gam_100k) =
        if draws.n_parameters() >= 1 {
            let focal: Vec<usize> = (0..draws.n_parameters().min(2)).collect();
            let t_ep = Instant::now();
            let ep = compute_evppi_with_threads(
                draws,
                wtp_grid,
                &EvppiConfig {
                    parameter_indices: focal.clone(),
                    method: EvppiMethod::Polynomial { degree: 3 },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed,
                    population: None,
                },
                n_threads,
            )?;
            let dt_p = t_ep.elapsed().as_secs_f64() * 1_000.0;

            let t_eg = Instant::now();
            let eg = compute_evppi_with_threads(
                draws,
                wtp_grid,
                &EvppiConfig {
                    parameter_indices: focal,
                    method: EvppiMethod::GamSpline {
                        n_knots: 10,
                        penalty: 1.0,
                        auto_gcv: true,
                        include_interactions: false,
                    },
                    use_incremental_nmb: true,
                    bootstrap_replicates: 0,
                    cv_folds: 0,
                    seed,
                    population: None,
                },
                n_threads,
            )?;
            let dt_g = t_eg.elapsed().as_secs_f64() * 1_000.0;
            (
                dt_p,
                ep.points[w100_idx].evppi,
                dt_g,
                eg.points[w100_idx].evppi,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;
    Ok(BenchIterationOutcome {
        total_ms,
        cohort_ms: 0.0,
        psa_ms: 0.0,
        microsim_ms: 0.0,
        ceac_evpi_ms,
        evppi_poly_ms,
        evppi_gam_ms,
        frontier,
        evpi_100k: evpi.points[w100_idx].evpi,
        evppi_poly_100k,
        evppi_gam_100k,
        ceaf_100k: ceac.points[w100_idx].ceaf_prob,
        optimal_strategy_100k: ceac.points[w100_idx].optimal_strategy,
        microsim_mean_cost_0: None,
        microsim_mean_qaly_0: None,
    })
}

fn median_f64(values: &[f64]) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn cmd_bench(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let n_threads = effective_threads(opts.threads);

    // Default benchmark WTP grid: 21 thresholds from $0 to $200,000 in $10,000 steps
    let wtp_grid: Vec<f64> = if opts.wtp_grid == DEFAULT_WTPS {
        (0..=20).map(|k| (k as f64) * 10_000.0).collect()
    } else {
        opts.wtp_grid.clone()
    };

    let t_load = Instant::now();
    let parsed = match &opts.input {
        Some(path) => load_input_csv(path)?,
        None => ParsedInput::EmpiricalModel(EmpiricalCalibration::default()),
    };
    let csv_load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let (mode, n_draws, n_microsim, cold, warms, single_thread_ms) = match parsed {
        ParsedInput::MatchedPsaDraws { draws, .. } => {
            let cold = run_bench_iteration_matched(&draws, opts.seed, n_threads, &wtp_grid)?;
            let mut warms = Vec::with_capacity(opts.runs);
            for _ in 0..opts.runs {
                warms.push(run_bench_iteration_matched(
                    &draws, opts.seed, n_threads, &wtp_grid,
                )?);
            }
            let st_ms = if n_threads > 1 {
                let mut st_runs = Vec::with_capacity(opts.runs.min(3));
                for _ in 0..opts.runs.min(3) {
                    st_runs.push(
                        run_bench_iteration_matched(&draws, opts.seed, 1, &wtp_grid)?.total_ms,
                    );
                }
                median_f64(&st_runs)
            } else {
                median_f64(&warms.iter().map(|w| w.total_ms).collect::<Vec<_>>())
            };
            (
                String::from("matched_psa_draws"),
                draws.n_draws(),
                0usize,
                cold,
                warms,
                st_ms,
            )
        }
        ParsedInput::EmpiricalModel(cal) => {
            let n_draws = opts.draws.unwrap_or(100_000);
            let n_microsim = opts.microsim.unwrap_or(50_000);
            let cold = run_bench_iteration_empirical(
                &cal, n_draws, n_microsim, opts.seed, n_threads, &wtp_grid,
            )?;
            let mut warms = Vec::with_capacity(opts.runs);
            for _ in 0..opts.runs {
                warms.push(run_bench_iteration_empirical(
                    &cal, n_draws, n_microsim, opts.seed, n_threads, &wtp_grid,
                )?);
            }
            let st_ms = if n_threads > 1 {
                run_bench_iteration_empirical(&cal, n_draws, n_microsim, opts.seed, 1, &wtp_grid)?
                    .total_ms
            } else {
                median_f64(&warms.iter().map(|w| w.total_ms).collect::<Vec<_>>())
            };
            (cal.source_kind, n_draws, n_microsim, cold, warms, st_ms)
        }
    };

    let warm_totals: Vec<f64> = warms.iter().map(|w| w.total_ms).collect();
    let median_ms = median_f64(&warm_totals);
    let scaling_speedup = if median_ms > 0.0 {
        single_thread_ms / median_ms
    } else {
        1.0
    };
    let min_ms = warm_totals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_totals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let med_cohort = median_f64(&warms.iter().map(|w| w.cohort_ms).collect::<Vec<_>>());
    let med_psa = median_f64(&warms.iter().map(|w| w.psa_ms).collect::<Vec<_>>());
    let med_microsim = median_f64(&warms.iter().map(|w| w.microsim_ms).collect::<Vec<_>>());
    let med_ceac_evpi = median_f64(&warms.iter().map(|w| w.ceac_evpi_ms).collect::<Vec<_>>());
    let med_evppi_poly = median_f64(&warms.iter().map(|w| w.evppi_poly_ms).collect::<Vec<_>>());
    let med_evppi_gam = median_f64(&warms.iter().map(|w| w.evppi_gam_ms).collect::<Vec<_>>());

    let last = warms.last().unwrap_or(&cold);
    let payload = JsonValue::Object(vec![
        (
            String::from("command"),
            JsonValue::String(String::from("bench")),
        ),
        (String::from("input_mode"), JsonValue::String(mode)),
        (String::from("threads"), JsonValue::Number(n_threads as f64)),
        (
            String::from("warm_runs"),
            JsonValue::Number(opts.runs as f64),
        ),
        (String::from("n_draws"), JsonValue::Number(n_draws as f64)),
        (
            String::from("n_microsim"),
            JsonValue::Number(n_microsim as f64),
        ),
        (
            String::from("n_wtp_points"),
            JsonValue::Number(wtp_grid.len() as f64),
        ),
        (String::from("csv_load_ms"), JsonValue::Number(csv_load_ms)),
        (String::from("cold_ms"), JsonValue::Number(cold.total_ms)),
        (
            String::from("warm_runs_ms"),
            JsonValue::from_f64_slice(&warm_totals),
        ),
        (String::from("median_ms"), JsonValue::Number(median_ms)),
        (
            String::from("scale_ms_median"),
            JsonValue::Number(median_ms),
        ),
        (String::from("min_ms"), JsonValue::Number(min_ms)),
        (String::from("max_ms"), JsonValue::Number(max_ms)),
        (
            String::from("threads_scaling"),
            JsonValue::Object(vec![
                (
                    String::from("single_thread_ms"),
                    JsonValue::Number(single_thread_ms),
                ),
                (
                    String::from("multi_thread_ms"),
                    JsonValue::Number(median_ms),
                ),
                (String::from("threads"), JsonValue::Number(n_threads as f64)),
                (String::from("speedup"), JsonValue::Number(scaling_speedup)),
            ]),
        ),
        (
            String::from("stage_medians_ms"),
            JsonValue::Object(vec![
                (String::from("cohort"), JsonValue::Number(med_cohort)),
                (String::from("psa"), JsonValue::Number(med_psa)),
                (String::from("microsim"), JsonValue::Number(med_microsim)),
                (String::from("ceac_evpi"), JsonValue::Number(med_ceac_evpi)),
                (
                    String::from("evppi_poly"),
                    JsonValue::Number(med_evppi_poly),
                ),
                (String::from("evppi_gam"), JsonValue::Number(med_evppi_gam)),
            ]),
        ),
        (
            String::from("key_estimates"),
            JsonValue::Object(vec![
                (
                    String::from("optimal_strategy_100k"),
                    JsonValue::Number(last.optimal_strategy_100k as f64),
                ),
                (String::from("ceaf_100k"), JsonValue::Number(last.ceaf_100k)),
                (String::from("evpi_100k"), JsonValue::Number(last.evpi_100k)),
                (
                    String::from("evppi_poly_100k"),
                    JsonValue::Number(last.evppi_poly_100k),
                ),
                (
                    String::from("evppi_gam_100k"),
                    JsonValue::Number(last.evppi_gam_100k),
                ),
                (
                    String::from("microsim_mean_cost_0"),
                    last.microsim_mean_cost_0
                        .map_or(JsonValue::Null, JsonValue::Number),
                ),
                (
                    String::from("microsim_mean_qaly_0"),
                    last.microsim_mean_qaly_0
                        .map_or(JsonValue::Null, JsonValue::Number),
                ),
                (String::from("frontier"), frontier_to_json(&last.frontier)),
            ]),
        ),
    ]);

    emit_json(&payload, opts.output.as_deref())
}

fn cmd_demo(args: &[String]) -> Result<()> {
    let opts = parse_options(args)?;
    let n_threads = effective_threads(opts.threads);
    let n_draws = opts.draws.unwrap_or(10_000);
    let n_microsim = opts.microsim.unwrap_or(10_000);
    let cal = EmpiricalCalibration::default();

    let t_total = Instant::now();
    let model_hcc = build_benchmark_markov_model(
        &cal,
        CycleCorrection::HalfCycle,
        DiscountMethod::DiscreteStart,
    )?;
    let model_simp =
        build_benchmark_markov_model(&cal, CycleCorrection::Simpson, DiscountMethod::Continuous)?;

    let cohort_hcc = run_all_strategies(&model_hcc)?;
    let cohort_simp = run_all_strategies(&model_simp)?;
    let det_sums: Vec<StrategySummary> = cohort_hcc
        .iter()
        .map(|r| StrategySummary {
            strategy_index: r.strategy_index,
            strategy_name: r.strategy_name.clone(),
            expected_cost: r.total_cost,
            expected_qaly: r.total_qaly,
        })
        .collect();
    let frontier = compute_frontier(&det_sums)?;

    let t_psa = Instant::now();
    let psa = run_benchmark_psa(&cal, n_draws, opts.seed, n_threads)?;
    let psa_ms = t_psa.elapsed().as_secs_f64() * 1_000.0;

    let t_ms = Instant::now();
    let mut ms_cfg = MicrosimConfig::new(n_microsim, opts.seed)?;
    ms_cfg.n_threads = n_threads;
    let ms = run_microsim(&model_hcc, &ms_cfg)?;
    let ms_ms = t_ms.elapsed().as_secs_f64() * 1_000.0;

    let wtps = [50_000.0, 100_000.0, 150_000.0];
    let ceac = compute_ceac_ceaf_with_threads(&psa, &wtps, n_threads)?;
    let evpi = compute_evpi_with_threads(&psa, &wtps, None, n_threads)?;
    let evppi_gam = compute_evppi_with_threads(
        &psa,
        &wtps,
        &EvppiConfig {
            parameter_indices: vec![0, 1],
            method: EvppiMethod::GamSpline {
                n_knots: 10,
                penalty: 1.0,
                auto_gcv: true,
                include_interactions: true,
            },
            use_incremental_nmb: true,
            bootstrap_replicates: 0,
            cv_folds: 0,
            seed: opts.seed,
            population: None,
        },
        n_threads,
    )?;
    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    println!("==========================================================================");
    println!(
        " markovcea {} — 5-State Chronic/Oncology Health Economic Evaluation Demo",
        env!("CARGO_PKG_VERSION")
    );
    println!("==========================================================================");
    println!(
        " Horizon: 40 annual cycles | Baseline Age: 62 | Discount: 3%/yr | e0: {:.1} yr | Threads: {}",
        cal.life_expectancy_e0, n_threads
    );
    println!();
    println!("1. Deterministic Markov Cohort Frontier (Half-Cycle Correction, 3% Discrete):");
    println!(
        "   {:<22} {:>12} {:>9} {:>9} {:>14} {:<20}",
        "Strategy", "Cost ($)", "QALYs", "LYs", "ICER ($/QALY)", "Status"
    );
    for row in &frontier.rows {
        let ly = cohort_hcc[row.strategy_index].life_years;
        let icer_str = match row.icer {
            Some(v) => format!("{v:>14.2}"),
            None => format!("{:>14}", "--"),
        };
        println!(
            "   {:<22} {:>12.2} {:>9.4} {:>9.4} {} {:<20}",
            row.strategy_name,
            row.expected_cost,
            row.expected_qaly,
            ly,
            icer_str,
            dominance_label(row.status)
        );
    }
    println!(
        "   Simpson (Continuous 3%) SoC QALYs: {:.4} vs Half-Cycle (Discrete 3%): {:.4}",
        cohort_simp[0].total_qaly, cohort_hcc[0].total_qaly
    );
    println!();
    println!(
        "2. First-Order CRN Patient Microsimulation (M = {}, {:.2} ms):",
        n_microsim, ms_ms
    );
    for s in &ms.strategies {
        println!(
            "   {:<22} Cost: ${:>10.2} (MCSE ${:>6.2}) | QALYs: {:.4} (MCSE {:.4})",
            s.strategy_name, s.mean_cost, s.mcse_cost, s.mean_qaly, s.mcse_qaly
        );
    }
    println!();
    println!(
        "3. Correlated PSA (N = {}, 10 params, {:.2} ms) — CEAC/CEAF, EVPI & SOB (2014) GAM EVPPI:",
        n_draws, psa_ms
    );
    println!(
        "   {:>10} {:<22} {:>8} {:>11} {:>14} {:>10}",
        "WTP ($)", "Optimal Strategy", "CEAF", "EVPI ($)", "EVPPI[HR] ($)", "EVPPI/EVPI"
    );
    for (idx, &wtp) in wtps.iter().enumerate() {
        let c_pt = &ceac.points[idx];
        let e_pt = &evpi.points[idx];
        let p_pt = &evppi_gam.points[idx];
        println!(
            "   {:>10.0} {:<22} {:>7.2}% {:>11.2} {:>14.2} {:>9.1}%",
            wtp,
            ceac.strategy_names[c_pt.optimal_strategy],
            c_pt.ceaf_prob * 100.0,
            e_pt.evpi,
            p_pt.evppi,
            p_pt.evppi_to_evpi_ratio * 100.0
        );
    }
    println!();
    println!("Total wall-clock elapsed: {:.2} ms", total_ms);
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };
    let rest = &args[1..];

    match cmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("markovcea {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "info" => {
            let payload = JsonValue::Object(vec![
                (
                    String::from("crate"),
                    JsonValue::String(String::from("markovcea-cli")),
                ),
                (
                    String::from("version"),
                    JsonValue::String(String::from(env!("CARGO_PKG_VERSION"))),
                ),
                (
                    String::from("dependencies"),
                    JsonValue::Array(vec![JsonValue::String(String::from("markovcea-core"))]),
                ),
                (
                    String::from("commands"),
                    JsonValue::Array(vec![
                        JsonValue::String(String::from("estimate")),
                        JsonValue::String(String::from("parity")),
                        JsonValue::String(String::from("bench")),
                        JsonValue::String(String::from("demo")),
                        JsonValue::String(String::from("info")),
                    ]),
                ),
                (
                    String::from("methods"),
                    JsonValue::Array(vec![
                        JsonValue::String(String::from("markov_cohort")),
                        JsonValue::String(String::from("patient_microsim")),
                        JsonValue::String(String::from("correlated_psa")),
                        JsonValue::String(String::from("icer_frontier")),
                        JsonValue::String(String::from("ceac_ceaf")),
                        JsonValue::String(String::from("evpi")),
                        JsonValue::String(String::from("evppi_sob2014")),
                    ]),
                ),
            ]);
            print!("{}", payload.to_json_pretty());
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        other => Err(MarkovceaError::InvalidParameter {
            context: String::from("cli command"),
            detail: format!("unknown subcommand '{other}'; run `markovcea --help`"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
