//! End-to-end CLI integration tests for `markovcea`.
//!
//! Tests `demo`, `estimate`, `parity`, `bench`, `info`, `--help`, `--version`,
//! empirical & matched-draw CSV ingestion, and invalid-argument error exit codes.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "markovcea_cli_test_{prefix}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_cli(args: &[&str]) -> Output {
    let bin = env!("CARGO_BIN_EXE_markovcea");
    Command::new(bin)
        .args(args)
        .output()
        .expect("execute markovcea binary")
}

fn write_matched_psa_csv(path: &std::path::Path, n_draws: usize) {
    let mut csv = String::from("draw,cost_0,cost_1,cost_2,qaly_0,qaly_1,qaly_2,theta_hr,theta_c\n");
    for i in 0..n_draws {
        let z = ((i as f64) - 0.5 * (n_draws as f64)) / (n_draws as f64);
        let c0 = 10_000.0 + 400.0 * z;
        let q0 = 5.0 + 0.05 * z;
        let c1 = 22_000.0 + 1_200.0 * z;
        let q1 = 5.3 + 0.10 * z;
        let c2 = 42_000.0 - 900.0 * z;
        let q2 = 5.55 + 0.14 * z;
        let hr = 0.72 + 0.08 * z;
        let tc = 15_000.0 + 1_500.0 * z;
        csv.push_str(&format!(
            "{i},{c0:.6},{c1:.6},{c2:.6},{q0:.6},{q1:.6},{q2:.6},{hr:.6},{tc:.6}\n"
        ));
    }
    fs::write(path, csv).expect("write matched psa csv");
}

fn write_empirical_cms_cdc_csv(path: &std::path::Path) {
    let csv = "\
le_birth_yr,se_le_birth_yr,prescriptions,total_amount_reimbursed,tot_epsd_stay_cnt,tot_alowd_amt
78.4,1.8,10,3200.0,4,68000.0
79.1,2.0,20,6800.0,2,36000.0
77.8,1.9,15,4800.0,5,85000.0
79.5,1.7,25,8500.0,3,54000.0
";
    fs::write(path, csv).expect("write empirical csv");
}

#[test]
fn cli_help_version_and_info_succeed() {
    let out_help = run_cli(&["--help"]);
    assert!(out_help.status.success());
    let help_stdout = String::from_utf8_lossy(&out_help.stdout);
    assert!(help_stdout.contains("USAGE:"));
    assert!(help_stdout.contains("estimate"));
    assert!(help_stdout.contains("parity"));
    assert!(help_stdout.contains("bench"));
    assert!(help_stdout.contains("demo"));

    let out_ver = run_cli(&["--version"]);
    assert!(out_ver.status.success());
    let ver_stdout = String::from_utf8_lossy(&out_ver.stdout);
    assert!(ver_stdout.contains("markovcea"));

    let out_info = run_cli(&["info"]);
    assert!(out_info.status.success());
    let info_stdout = String::from_utf8_lossy(&out_info.stdout);
    assert!(info_stdout.contains("\"crate\": \"markovcea-cli\""));
    assert!(info_stdout.contains("\"evppi_sob2014\""));
}

#[test]
fn cli_demo_runs_end_to_end() {
    let out = run_cli(&[
        "demo",
        "--draws",
        "120",
        "--microsim",
        "120",
        "--threads",
        "2",
    ]);
    assert!(
        out.status.success(),
        "demo stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Deterministic Markov Cohort Frontier"));
    assert!(stdout.contains("First-Order CRN Patient Microsimulation"));
    assert!(stdout.contains("Correlated PSA"));
    assert!(stdout.contains("EVPI ($)"));
    assert!(stdout.contains("EVPPI[HR] ($)"));
}

#[test]
fn cli_estimate_default_matched_and_empirical_csv() {
    let tmp = TempDirGuard::new("estimate");

    // 1. Default canonical oncology model with microsimulation
    let out_default_json = tmp.path.join("est_default.json");
    let out_def = run_cli(&[
        "estimate",
        "--draws",
        "120",
        "--microsim",
        "120",
        "--threads",
        "2",
        "--seed",
        "77",
        "--wtp",
        "0,50000,100000",
        "--output",
        out_default_json.to_str().unwrap(),
    ]);
    assert!(
        out_def.status.success(),
        "estimate default stderr: {}",
        String::from_utf8_lossy(&out_def.stderr)
    );
    let def_text = fs::read_to_string(&out_default_json).expect("read est_default.json");
    assert!(def_text.contains("\"command\": \"estimate\""));
    assert!(def_text.contains("\"deterministic_cohort\""));
    assert!(def_text.contains("\"ceac_ceaf\""));
    assert!(def_text.contains("\"evpi\""));
    assert!(def_text.contains("\"evppi\""));
    assert!(def_text.contains("\"microsim\""));

    // 2. Matched-draw PSA CSV input
    let matched_csv = tmp.path.join("matched.csv");
    let out_matched_json = tmp.path.join("est_matched.json");
    write_matched_psa_csv(&matched_csv, 80);
    let out_m = run_cli(&[
        "estimate",
        "--input",
        matched_csv.to_str().unwrap(),
        "--output",
        out_matched_json.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        out_m.status.success(),
        "estimate matched stderr: {}",
        String::from_utf8_lossy(&out_m.stderr)
    );
    let m_text = fs::read_to_string(&out_matched_json).expect("read est_matched.json");
    assert!(m_text.contains("\"input_mode\": \"matched_psa_draws\""));
    assert!(m_text.contains("\"n_draws\": 80"));
    assert!(m_text.contains("\"n_strategies\": 3"));

    // 3. Empirical CMS/CDC CSV calibration input
    let emp_csv = tmp.path.join("empirical.csv");
    let out_emp_json = tmp.path.join("est_emp.json");
    write_empirical_cms_cdc_csv(&emp_csv);
    let out_e = run_cli(&[
        "estimate",
        "--input",
        emp_csv.to_str().unwrap(),
        "--draws",
        "100",
        "--threads",
        "2",
        "--output",
        out_emp_json.to_str().unwrap(),
    ]);
    assert!(
        out_e.status.success(),
        "estimate empirical stderr: {}",
        String::from_utf8_lossy(&out_e.stderr)
    );
    let e_text = fs::read_to_string(&out_emp_json).expect("read est_emp.json");
    assert!(e_text.contains("cdc_usaleep+cms_drug_spend+cms_hrrp"));
    assert!(e_text.contains("\"input_rows\": 4"));
}

#[test]
fn cli_parity_and_bench_succeed() {
    let tmp = TempDirGuard::new("parity_bench");
    let matched_csv = tmp.path.join("parity_in.csv");
    write_matched_psa_csv(&matched_csv, 90);

    // 1. parity
    let out_parity_json = tmp.path.join("parity_out.json");
    let out_p = run_cli(&[
        "parity",
        "--input",
        matched_csv.to_str().unwrap(),
        "--output",
        out_parity_json.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        out_p.status.success(),
        "parity stderr: {}",
        String::from_utf8_lossy(&out_p.stderr)
    );
    let p_text = fs::read_to_string(&out_parity_json).expect("read parity_out.json");
    assert!(p_text.contains("\"command\": \"parity\""));
    assert!(p_text.contains("\"deterministic_cohort_parity\""));
    assert!(p_text.contains("\"half_cycle_discrete_start\""));
    assert!(p_text.contains("\"simpson_continuous\""));
    assert!(p_text.contains("\"poly_deg3_param0\""));
    assert!(p_text.contains("\"gam_auto_gcv_joint01\""));
    assert!(p_text.contains("\"gp_sor_joint01\""));

    // 2. bench on matched-draw CSV
    let out_bench_csv_json = tmp.path.join("bench_csv.json");
    let out_bc = run_cli(&[
        "bench",
        "--input",
        matched_csv.to_str().unwrap(),
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        out_bench_csv_json.to_str().unwrap(),
    ]);
    assert!(
        out_bc.status.success(),
        "bench csv stderr: {}",
        String::from_utf8_lossy(&out_bc.stderr)
    );
    let bc_text = fs::read_to_string(&out_bench_csv_json).expect("read bench_csv.json");
    assert!(bc_text.contains("\"command\": \"bench\""));
    assert!(bc_text.contains("\"cold_ms\""));
    assert!(bc_text.contains("\"median_ms\""));
    assert!(bc_text.contains("\"scale_ms_median\""));
    assert!(bc_text.contains("\"threads_scaling\""));
    assert!(bc_text.contains("\"single_thread_ms\""));
    assert!(bc_text.contains("\"warm_runs\": 2"));

    // 3. bench on canonical model (small draws + microsim)
    let out_bench_model_json = tmp.path.join("bench_model.json");
    let out_bm = run_cli(&[
        "bench",
        "--draws",
        "120",
        "--microsim",
        "120",
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        out_bench_model_json.to_str().unwrap(),
    ]);
    assert!(
        out_bm.status.success(),
        "bench model stderr: {}",
        String::from_utf8_lossy(&out_bm.stderr)
    );
    let bm_text = fs::read_to_string(&out_bench_model_json).expect("read bench_model.json");
    assert!(bm_text.contains("\"n_draws\": 120"));
    assert!(bm_text.contains("\"n_microsim\": 120"));
    assert!(bm_text.contains("\"microsim_mean_cost_0\""));
}

#[test]
fn cli_invalid_arguments_and_missing_inputs_return_nonzero_exit() {
    let tmp = TempDirGuard::new("errors");

    let cases: Vec<Vec<&str>> = vec![
        vec!["unknown_cmd"],
        vec!["estimate", "--bogus-flag", "1"],
        vec!["estimate", "--input"],
        vec!["estimate", "--threads", "not_a_number"],
        vec!["bench", "--runs", "0"],
        vec!["estimate", "--draws", "1"],
        vec!["estimate", "--wtp", "-100"],
        vec!["estimate", "--wtp", "abc"],
        vec!["estimate", "--wtp", ","],
        vec!["estimate", "--input", "/nonexistent/markovcea/missing.csv"],
    ];

    for args in cases {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected failure for args {:?}, got success",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected 'error:' on stderr for args {:?}, got: {}",
            args,
            stderr
        );
    }

    // Matched PSA CSV with only 1 draw must exit non-zero cleanly
    let one_row_csv = tmp.path.join("one_row.csv");
    write_matched_psa_csv(&one_row_csv, 1);
    let out_one = run_cli(&["estimate", "--input", one_row_csv.to_str().unwrap()]);
    assert!(!out_one.status.success());
    assert!(String::from_utf8_lossy(&out_one.stderr).contains("error:"));
}
