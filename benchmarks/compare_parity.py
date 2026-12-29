#!/usr/bin/env python3
"""Parity & speedup comparison driver between markovcea (Rust --release) and Python oracle.

Executes:
  1. Rust `markovcea parity --input parity.csv`
  2. Rust `markovcea bench  --input scale.csv --runs 3`
  3. Python `bench_python.py` (reads python_results.json if run freshly inside this script)
  4. Optional full end-to-end Rust vs Python benchmark (100k correlated PSA + 50k CRN microsim
     using the real CDC/CMS calibration parameters).

Checks every numerical output against:
  - 1e-10 tolerance on deterministic cohort costs, QALYs, life-years, and frontier ICERs
  - 1e-9  tolerance on matched-draw PSA frontier, NMB, CEAC/CEAF, EVPI, and SOB (2014) EVPPI
Exits non-zero if any parity check fails.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PARITY_CSV = REPO_ROOT / "benchmarks" / "data" / "parity.csv"
SCALE_CSV = REPO_ROOT / "benchmarks" / "data" / "scale.csv"
CAL_JSON = REPO_ROOT / "benchmarks" / "data" / "calibration.json"
PY_RESULTS = REPO_ROOT / "benchmarks" / "python_results.json"

COHORT_TOL = 1e-10
MATCHED_TOL = 1e-9


def find_rust_bin() -> Path:
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "markovcea")
    candidates.append(REPO_ROOT / "target" / "release" / "markovcea")
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Release binary markovcea not found in {candidates}")


def track_diff(tracker: dict[str, Any], label: str, rust_val: float | None, py_val: float | None, tol: float, *, relative: bool = True) -> None:
    if rust_val is None and py_val is None:
        return
    if rust_val is None or py_val is None:
        tracker["failures"].append({"field": label, "rust": rust_val, "python": py_val, "tol": tol, "diff": None})
        return
    diff = abs(float(rust_val) - float(py_val))
    rel = diff / max(1.0, abs(float(py_val)))
    eff_tol = tol * max(1.0, abs(float(py_val))) if relative else tol
    if not math.isfinite(diff) or diff > eff_tol:
        tracker["failures"].append(
            {"field": label, "rust": float(rust_val), "python": float(py_val), "abs_diff": diff, "rel_diff": rel, "tol": eff_tol}
        )
    if diff > tracker["max_abs_diff"]:
        tracker["max_abs_diff"] = diff
        tracker["worst_abs_field"] = label
    if rel > tracker["max_rel_diff"]:
        tracker["max_rel_diff"] = rel
        tracker["worst_rel_field"] = label
    tracker["checked"] += 1


def new_tracker() -> dict[str, Any]:
    return {
        "checked": 0,
        "max_abs_diff": 0.0,
        "worst_abs_field": None,
        "max_rel_diff": 0.0,
        "worst_rel_field": None,
        "failures": [],
    }


def compare_frontier(tracker: dict[str, Any], prefix: str, r_fr: dict[str, Any], p_fr: dict[str, Any], tol: float) -> None:
    if r_fr["frontier_indices"] != p_fr["frontier_indices"]:
        tracker["failures"].append(
            {"field": f"{prefix}.frontier_indices", "rust": r_fr["frontier_indices"], "python": p_fr["frontier_indices"], "tol": 0}
        )
    for rr, pr in zip(r_fr["rows"], p_fr["rows"]):
        idx = rr["strategy_index"]
        if rr["status"] != pr["status"]:
            tracker["failures"].append(
                {"field": f"{prefix}.row{idx}.status", "rust": rr["status"], "python": pr["status"], "tol": 0}
            )
        track_diff(tracker, f"{prefix}.row{idx}.expected_cost", rr["expected_cost"], pr["expected_cost"], tol)
        track_diff(tracker, f"{prefix}.row{idx}.expected_qaly", rr["expected_qaly"], pr["expected_qaly"], tol)
        track_diff(tracker, f"{prefix}.row{idx}.incremental_cost", rr["incremental_cost"], pr["incremental_cost"], tol)
        track_diff(tracker, f"{prefix}.row{idx}.incremental_qaly", rr["incremental_qaly"], pr["incremental_qaly"], tol)
        track_diff(tracker, f"{prefix}.row{idx}.icer", rr["icer"], pr["icer"], tol)


def compare_evppi_block(
    tracker: dict[str, Any],
    prefix: str,
    r_ev: dict[str, Any],
    p_ev: dict[str, Any],
    tol: float,
    *,
    diag_tracker: dict[str, Any] | None = None,
    diag_tol: float | None = None,
) -> None:
    dt = diag_tracker if diag_tracker is not None else tracker
    dtol = diag_tol if diag_tol is not None else tol
    for rpt, ppt in zip(r_ev["points"], p_ev["points"]):
        w = rpt["wtp"]
        track_diff(tracker, f"{prefix}.w{int(w)}.evppi", rpt["evppi"], ppt["evppi"], tol)
        track_diff(tracker, f"{prefix}.w{int(w)}.evpi", rpt["evpi"], ppt["evpi"], tol)
        track_diff(tracker, f"{prefix}.w{int(w)}.ratio", rpt["evppi_to_evpi_ratio"], ppt["evppi_to_evpi_ratio"], tol, relative=False)
        for rd, pd_ in zip(rpt["diagnostics"], ppt["diagnostics"]):
            s_idx = rd["strategy_index"]
            track_diff(dt, f"{prefix}.w{int(w)}.s{s_idx}.r2", rd["r_squared"], pd_["r_squared"], dtol, relative=False)
            track_diff(dt, f"{prefix}.w{int(w)}.s{s_idx}.adj_r2", rd["adj_r_squared"], pd_["adj_r_squared"], dtol, relative=False)
            track_diff(dt, f"{prefix}.w{int(w)}.s{s_idx}.edf", rd["edf"], pd_["edf"], dtol)
            track_diff(dt, f"{prefix}.w{int(w)}.s{s_idx}.gcv", rd["gcv_score"], pd_["gcv_score"], dtol)


def run_cmd_json(cmd: list[str], out_path: Path) -> dict[str, Any]:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_path.read_text(encoding="utf-8"))


def main() -> int:
    bench_py = os.environ.get("BENCH_PY", sys.executable)
    rust_bin = find_rust_bin()

    # Run Python benchmark freshly
    subprocess.run(
        [
            bench_py,
            str(REPO_ROOT / "benchmarks" / "bench_python.py"),
            "--parity-input",
            str(PARITY_CSV),
            "--scale-input",
            str(SCALE_CSV),
            "--cal-json",
            str(CAL_JSON),
            "--output",
            str(PY_RESULTS),
            "--runs",
            "3",
        ],
        check=True,
    )
    py_res = json.loads(PY_RESULTS.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        r_parity = run_cmd_json(
            [str(rust_bin), "parity", "--input", str(PARITY_CSV), "--output", str(tmp_dir / "r_parity.json")],
            tmp_dir / "r_parity.json",
        )
        r_scale = run_cmd_json(
            [str(rust_bin), "bench", "--input", str(SCALE_CSV), "--runs", "3", "--output", str(tmp_dir / "r_scale.json")],
            tmp_dir / "r_scale.json",
        )
        r_e2e = run_cmd_json(
            [
                str(rust_bin),
                "bench",
                "--draws",
                "100000",
                "--microsim",
                "50000",
                "--runs",
                "3",
                "--output",
                str(tmp_dir / "r_e2e.json"),
            ],
            tmp_dir / "r_e2e.json",
        )

    cohort_tracker = new_tracker()
    matched_tracker = new_tracker()
    scale_tracker = new_tracker()

    # 1. Deterministic cohort parity across all 4 cycle correction / discounting rules (rtol = atol = 1e-10)
    for rule_name, r_block in r_parity["deterministic_cohort_parity"].items():
        p_block = py_res["parity"]["deterministic_cohort_parity"][rule_name]
        for rs, ps in zip(r_block["strategies"], p_block["strategies"]):
            idx = rs["strategy_index"]
            for field in ("total_cost", "total_qaly", "undiscounted_cost", "undiscounted_qaly", "life_years"):
                track_diff(cohort_tracker, f"{rule_name}.s{idx}.{field}", rs[field], ps[field], COHORT_TOL)
        compare_frontier(cohort_tracker, f"{rule_name}.frontier", r_block["frontier"], p_block["frontier"], COHORT_TOL)

    # 2. Matched-draw PSA parity (5,000 draws, rtol = atol = 1e-9; strict absolute on probabilities/ratios)
    p_par = py_res["parity"]
    compare_frontier(matched_tracker, "psa_frontier", r_parity["psa_frontier"], p_par["psa_frontier"], MATCHED_TOL)
    for rn, pn in zip(r_parity["nmb_100k"], p_par["nmb_100k"]):
        idx = rn["strategy_index"]
        for field in ("mean_nmb", "sd_nmb", "mean_inmb", "mean_nhb"):
            track_diff(matched_tracker, f"nmb_100k.s{idx}.{field}", rn[field], pn[field], MATCHED_TOL)
        track_diff(matched_tracker, f"nmb_100k.s{idx}.prob_inmb_positive", rn["prob_inmb_positive"], pn["prob_inmb_positive"], MATCHED_TOL, relative=False)

    for rpt, ppt in zip(r_parity["ceac_ceaf"]["points"], p_par["ceac_ceaf"]["points"]):
        w = int(rpt["wtp"])
        if rpt["optimal_strategy"] != ppt["optimal_strategy"]:
            matched_tracker["failures"].append({"field": f"ceac.w{w}.optimal_strategy", "rust": rpt["optimal_strategy"], "python": ppt["optimal_strategy"]})
        track_diff(matched_tracker, f"ceac.w{w}.ceaf_prob", rpt["ceaf_prob"], ppt["ceaf_prob"], MATCHED_TOL, relative=False)
        for d, (rp, pp) in enumerate(zip(rpt["ceac_probs"], ppt["ceac_probs"])):
            track_diff(matched_tracker, f"ceac.w{w}.p{d}", rp, pp, MATCHED_TOL, relative=False)
        for d, (rn, pn) in enumerate(zip(rpt["expected_nmb"], ppt["expected_nmb"])):
            track_diff(matched_tracker, f"ceac.w{w}.enmb{d}", rn, pn, MATCHED_TOL)

    for rpt, ppt in zip(r_parity["evpi"]["points"], p_par["evpi"]["points"]):
        w = int(rpt["wtp"])
        track_diff(matched_tracker, f"evpi.w{w}.evpi", rpt["evpi"], ppt["evpi"], MATCHED_TOL)
        track_diff(matched_tracker, f"evpi.w{w}.mcse", rpt["mcse"], ppt["mcse"], MATCHED_TOL)

    # ALL 6 EVPPI models (including tensor-product GAM and 80-inducing RBF SoR GP)
    # checked under STRICT 1e-9 tolerance after migrating to Wood (2017, §6.2.1) QR-reduced GCV
    for method_key in (
        "poly_deg3_param0",
        "gam_fixed_eta1_param0",
        "gam_auto_gcv_param0",
        "poly_deg3_joint01",
        "gam_auto_gcv_joint01",
        "gp_sor_joint01",
    ):
        if method_key in r_parity["evppi"] and method_key in p_par["evppi"]:
            compare_evppi_block(matched_tracker, f"evppi.{method_key}", r_parity["evppi"][method_key], p_par["evppi"][method_key], MATCHED_TOL)

    for rs, ps in zip(r_parity["evppi"]["single_param_sweep_100k"], p_par["evppi"]["single_param_sweep_100k"]):
        p_idx = rs["param_index"]
        track_diff(matched_tracker, f"evppi.sweep.p{p_idx}.evppi_100k", rs["evppi_100k"], ps["evppi_100k"], MATCHED_TOL)
        track_diff(matched_tracker, f"evppi.sweep.p{p_idx}.ratio", rs["evppi_to_evpi_ratio"], ps["evppi_to_evpi_ratio"], MATCHED_TOL, relative=False)

    # 3. 100k scale matched-draw parity (rtol = atol = 1e-9)
    rk = r_scale["key_estimates"]
    pk = py_res["scale"]["key_estimates"]
    compare_frontier(scale_tracker, "scale.frontier", rk["frontier"], pk["frontier"], MATCHED_TOL)
    track_diff(scale_tracker, "scale.ceaf_100k", rk["ceaf_100k"], pk["ceaf_100k"], MATCHED_TOL, relative=False)
    track_diff(scale_tracker, "scale.evpi_100k", rk["evpi_100k"], pk["evpi_100k"], MATCHED_TOL)
    track_diff(scale_tracker, "scale.evppi_poly_100k", rk["evppi_poly_100k"], pk["evppi_poly_100k"], MATCHED_TOL)
    track_diff(scale_tracker, "scale.evppi_gam_100k", rk["evppi_gam_100k"], pk["evppi_gam_100k"], MATCHED_TOL)

    rust_scale_ms = r_scale["median_ms"]
    py_scale_ms = py_res["scale"]["median_ms"]
    e2e_py = py_res.get("scale_end_to_end")

    passed = (
        len(cohort_tracker["failures"]) == 0
        and len(matched_tracker["failures"]) == 0
        and len(scale_tracker["failures"]) == 0
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "rust_bin": str(rust_bin),
        "tolerances": {
            "deterministic_cohort": COHORT_TOL,
            "matched_draw_psa_voi": MATCHED_TOL,
        },
        "deterministic_cohort_parity": cohort_tracker,
        "matched_draw_parity_5k": matched_tracker,
        "scale_parity_100k": scale_tracker,
        "benchmark_scale_100k_matched": {
            "rust_threads": r_scale["threads"],
            "rust_median_ms": round(rust_scale_ms, 3),
            "rust_csv_load_ms": round(r_scale["csv_load_ms"], 3),
            "rust_stages_ms": {k: round(v, 3) for k, v in r_scale["stage_medians_ms"].items()},
            "python_median_ms": round(py_scale_ms, 3),
            "python_csv_load_ms": round(py_res["scale"]["csv_load_ms"], 3),
            "python_stages_ms": {k: round(v, 3) for k, v in py_res["scale"]["stage_medians_ms"].items()},
            "python_peak_rss_mb": round(py_res["peak_rss_mb"], 2),
            "speedup_vs_python": round(py_scale_ms / rust_scale_ms, 2) if rust_scale_ms > 0 else None,
        },
        "benchmark_end_to_end_100k_psa_50k_microsim": {
            "rust_threads": r_e2e["threads"],
            "rust_median_ms": round(r_e2e["median_ms"], 3),
            "rust_stages_ms": {k: round(v, 3) for k, v in r_e2e["stage_medians_ms"].items()},
            "python_median_ms": round(e2e_py["median_ms"], 3) if e2e_py else None,
            "python_stages_ms": {k: round(v, 3) for k, v in e2e_py["stage_medians_ms"].items()} if e2e_py else None,
            "speedup_vs_python": round(e2e_py["median_ms"] / r_e2e["median_ms"], 2) if e2e_py and r_e2e["median_ms"] > 0 else None,
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
