"""Zero-extra-crate Python wrapper for the compiled ``markovcea`` Rust CLI.

Marshals NumPy arrays (or pandas DataFrames / CSV files) to and from the pure-Rust
``markovcea`` binary (built from ``crates/markovcea-cli``) via temporary RFC-4180 CSV
and JSON files, returning structured NumPy arrays for efficiency frontiers, ICERs,
NMB/NHB, CEAC/CEAF, exact EVPI, and Strong-Oakley-Brennan (2014) EVPPI.

Dependencies: Python standard library + NumPy only (zero Rust FFI crates, no pandas).

Quick doctest example
---------------------
>>> import numpy as np
>>> rng = np.random.default_rng(2026)
>>> n = 200
>>> hr = rng.lognormal(mean=np.log(0.75), sigma=0.18, size=n)
>>> c_trt = rng.gamma(shape=25.0, scale=600.0, size=n)
>>> costs = np.column_stack([
...     np.full(n, 10_000.0) + rng.normal(0.0, 400.0, size=n),
...     12_000.0 + c_trt,
...     24_000.0 + 1.4 * c_trt,
... ])
>>> qalys = np.column_stack([
...     5.0 + rng.normal(0.0, 0.08, size=n),
...     5.0 + 0.35 / hr,
...     5.0 + 0.55 / hr,
... ])
>>> params = np.column_stack([hr, c_trt])
>>> res = estimate_psa(
...     costs,
...     qalys,
...     params,
...     wtp=[0.0, 50_000.0, 100_000.0],
...     strategy_names=["SoC", "Targeted", "Combo"],
...     param_names=["hr", "c_trt"],
...     threads=2,
... )
>>> res.n_draws, res.n_strategies, res.n_parameters
(200, 3, 2)
>>> res.ceac_probs.shape
(3, 3)
>>> bool(np.allclose(res.ceac_probs.sum(axis=1), 1.0))
True
>>> bool(isinstance(res.evpi, np.ndarray) and np.all(res.evpi >= 0.0))
True
>>> bool(res.evppi_gam is not None and np.all(res.evppi_gam >= 0.0))
True
>>> res.strategy_names
['SoC', 'Targeted', 'Combo']
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WTP: tuple[float, ...] = (0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0)
DEFAULT_SEED: int = 20_261_228

_RESERVED_COL_RE = re.compile(
    r"^(?:cost_|cost_s|c_|c|qaly_|qaly_s|eff_|e_|q_|e)[0-9]+$",
    re.IGNORECASE,
)
_IGNORED_ID_NAMES = frozenset(
    {"draw", "draw_id", "iter", "iteration", "sim", "sim_id", "id", "row"}
)


class MarkovCeaError(RuntimeError):
    """Raised when the ``markovcea`` binary exits with a non-zero status or invalid output."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        cmd: Sequence[str] | None = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd) if cmd is not None else []
        self.stderr = stderr


@dataclass(frozen=True)
class MarkovCeaResult:
    """Structured health-economic evaluation result with NumPy array fields."""

    command: str
    input_mode: str
    n_draws: int
    n_strategies: int
    n_parameters: int
    n_microsim: int
    threads: int
    elapsed_ms: float
    strategy_names: list[str]
    parameter_names: list[str]
    wtp: np.ndarray
    frontier_indices: np.ndarray
    frontier_strategy_indices: np.ndarray
    frontier_strategy_names: list[str]
    frontier_status: list[str]
    expected_cost: np.ndarray
    expected_qaly: np.ndarray
    incremental_cost: np.ndarray
    incremental_qaly: np.ndarray
    icer: np.ndarray
    comparator_index: np.ndarray
    nmb_reference_wtp: float
    mean_nmb: np.ndarray
    sd_nmb: np.ndarray
    mean_inmb: np.ndarray
    mean_nhb: np.ndarray
    prob_inmb_positive: np.ndarray
    optimal_strategy: np.ndarray
    ceaf_prob: np.ndarray
    ceac_probs: np.ndarray
    expected_nmb: np.ndarray
    evpi: np.ndarray
    evpi_mcse: np.ndarray
    evppi_gam: np.ndarray | None
    evppi_gam_ratio: np.ndarray | None
    evppi_poly: np.ndarray | None
    evppi_poly_ratio: np.ndarray | None
    evppi: dict[str, dict[str, np.ndarray]]
    deterministic_cost: np.ndarray | None
    deterministic_qaly: np.ndarray | None
    deterministic_life_years: np.ndarray | None
    microsim_mean_cost: np.ndarray | None
    microsim_mean_qaly: np.ndarray | None
    raw: dict[str, Any]

    def summary(self) -> str:
        """Return a concise text table of the efficiency frontier and VoI curves."""
        lines = [
            (
                f"markovcea ({self.input_mode}) | draws={self.n_draws}, "
                f"strategies={self.n_strategies}, params={self.n_parameters}, "
                f"threads={self.threads}, elapsed={self.elapsed_ms:.2f} ms"
            ),
            "",
            "Efficiency Frontier:",
            f"  {'Strategy':<22} {'Cost ($)':>12} {'QALYs':>9} {'ICER ($/QALY)':>14}  Status",
        ]
        for i in range(len(self.frontier_strategy_names)):
            icer_val = self.icer[i]
            icer_str = f"{icer_val:>14.2f}" if np.isfinite(icer_val) else f"{'--':>14}"
            lines.append(
                f"  {self.frontier_strategy_names[i]:<22} "
                f"{self.expected_cost[i]:>12.2f} "
                f"{self.expected_qaly[i]:>9.4f} "
                f"{icer_str}  {self.frontier_status[i]}"
            )
        lines.extend(
            [
                "",
                "CEAF, Exact EVPI & SOB (2014) EVPPI:",
                (
                    f"  {'WTP ($)':>10} {'Optimal':<22} {'CEAF':>8} {'EVPI ($)':>12} "
                    f"{'EVPPI_GAM ($)':>14} {'EVPPI_Poly ($)':>15}"
                ),
            ]
        )
        for k, w in enumerate(self.wtp):
            opt_idx = int(self.optimal_strategy[k])
            opt_name = (
                self.strategy_names[opt_idx]
                if 0 <= opt_idx < len(self.strategy_names)
                else f"Strategy_{opt_idx}"
            )
            gam_str = (
                f"{self.evppi_gam[k]:>14.2f}"
                if self.evppi_gam is not None
                else f"{'--':>14}"
            )
            poly_str = (
                f"{self.evppi_poly[k]:>15.2f}"
                if self.evppi_poly is not None
                else f"{'--':>15}"
            )
            lines.append(
                f"  {w:>10.0f} {opt_name:<22} {self.ceaf_prob[k] * 100.0:>7.2f}% "
                f"{self.evpi[k]:>12.2f} {gam_str} {poly_str}"
            )
        return "\n".join(lines)


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``markovcea`` binary (from ``markovcea-cli``).

    Search order:
      1. Explicit ``binary`` argument.
      2. ``MARKOVCEA_BIN`` environment variable.
      3. ``$CARGO_TARGET_DIR/release/markovcea`` (when set).
      4. Repo-relative ``target/release/markovcea`` and ``./target/release/markovcea``.
      5. System ``PATH`` (``markovcea``, then ``markovcea-cli``).
      6. Debug fallbacks under ``CARGO_TARGET_DIR`` / repo ``target/debug``.
    """
    exe_names = ("markovcea.exe", "markovcea") if os.name == "nt" else ("markovcea",)
    path_names = ("markovcea", "markovcea-cli")

    if binary is not None:
        candidate = Path(binary).expanduser()
        if _is_executable_file(candidate):
            return candidate.resolve()
        raise FileNotFoundError(
            f"Explicit markovcea binary not found or not executable: {candidate}"
        )

    env_bin = os.environ.get("MARKOVCEA_BIN")
    if env_bin:
        candidate = Path(env_bin).expanduser()
        if _is_executable_file(candidate):
            return candidate.resolve()
        raise FileNotFoundError(
            f"MARKOVCEA_BIN is set but not executable: {candidate}"
        )

    repo_root = Path(__file__).resolve().parents[2]
    cwd = Path.cwd()
    cargo_target = os.environ.get("CARGO_TARGET_DIR")

    release_dirs: list[Path] = []
    debug_dirs: list[Path] = []
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        release_dirs.append(ct / "release")
        debug_dirs.append(ct / "debug")
    for base in (repo_root, cwd):
        release_dirs.append(base / "target" / "release")
        debug_dirs.append(base / "target" / "debug")

    for directory in release_dirs:
        for name in exe_names:
            candidate = directory / name
            if _is_executable_file(candidate):
                return candidate.resolve()

    for name in path_names:
        resolved = shutil.which(name)
        if resolved is not None:
            return Path(resolved).resolve()

    for directory in debug_dirs:
        for name in exe_names:
            candidate = directory / name
            if _is_executable_file(candidate):
                return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate compiled `markovcea` binary. Build it with "
        "`cargo build --release` or set MARKOVCEA_BIN=/path/to/markovcea."
    )


def _format_wtp_arg(wtp: Sequence[float]) -> str:
    arr = np.asarray(wtp, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("wtp must contain at least one finite non-negative threshold")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("wtp thresholds must be finite and >= 0")
    return ",".join(f"{float(w):.17g}" for w in arr)


def _opt_float(val: Any) -> float:
    return float("nan") if val is None else float(val)


def _opt_int(val: Any) -> int:
    return -1 if val is None else int(val)


def _sanitize_param_headers(names: Sequence[str]) -> list[str]:
    headers: list[str] = []
    seen: set[str] = set()
    for idx, raw in enumerate(names):
        clean = re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip())
        if not clean:
            clean = f"theta_{idx}"
        lower = clean.lower()
        if _RESERVED_COL_RE.match(lower) or lower in _IGNORED_ID_NAMES:
            clean = f"theta_{clean}"
        base = clean
        suffix = 1
        while clean.lower() in seen:
            clean = f"{base}_{suffix}"
            suffix += 1
        seen.add(clean.lower())
        headers.append(clean)
    return headers


def _run_cli_json(
    args: Sequence[str],
    *,
    binary: str | os.PathLike[str] | None = None,
    use_output_file: bool = True,
) -> dict[str, Any]:
    bin_path = find_binary(binary)
    if use_output_file:
        with tempfile.TemporaryDirectory(prefix="markovcea_py_") as tmpdir:
            out_json = Path(tmpdir) / "out.json"
            cmd = [str(bin_path), *args, "--output", str(out_json)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise MarkovCeaError(
                    f"markovcea failed (exit {proc.returncode}): {proc.stderr.strip()}",
                    returncode=proc.returncode,
                    cmd=cmd,
                    stderr=proc.stderr,
                )
            return json.loads(out_json.read_text(encoding="utf-8"))

    cmd = [str(bin_path), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MarkovCeaError(
            f"markovcea failed (exit {proc.returncode}): {proc.stderr.strip()}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
        )
    return json.loads(proc.stdout)


def _parse_estimate_result(
    payload: dict[str, Any],
    *,
    override_strategy_names: Sequence[str] | None = None,
    override_param_names: Sequence[str] | None = None,
) -> MarkovCeaResult:
    ceac_obj = payload["ceac_ceaf"]
    ceac_points = ceac_obj["points"]
    evpi_points = payload["evpi"]["points"]
    nmb_rows = payload["nmb_reference"]
    frontier_obj = payload.get("frontier") or payload["psa_frontier"]
    frontier_rows = frontier_obj["rows"]

    raw_strategy_names = [str(s) for s in ceac_obj["strategy_names"]]
    if override_strategy_names is not None:
        strategy_names = [str(s) for s in override_strategy_names]
        name_map = {idx: name for idx, name in enumerate(strategy_names)}
    else:
        strategy_names = raw_strategy_names
        name_map = {idx: name for idx, name in enumerate(strategy_names)}

    frontier_strategy_indices = np.array(
        [int(r["strategy_index"]) for r in frontier_rows], dtype=np.int64
    )
    frontier_strategy_names = [
        name_map.get(int(r["strategy_index"]), str(r["strategy_name"]))
        for r in frontier_rows
    ]

    wtp = np.array([float(p["wtp"]) for p in ceac_points], dtype=np.float64)
    optimal_strategy = np.array(
        [int(p["optimal_strategy"]) for p in ceac_points], dtype=np.int64
    )
    ceaf_prob = np.array([float(p["ceaf_prob"]) for p in ceac_points], dtype=np.float64)
    ceac_probs = np.array(
        [p["ceac_probs"] for p in ceac_points], dtype=np.float64
    )
    expected_nmb = np.array(
        [p["expected_nmb"] for p in ceac_points], dtype=np.float64
    )

    evpi_arr = np.array([float(p["evpi"]) for p in evpi_points], dtype=np.float64)
    evpi_mcse = np.array([float(p["mcse"]) for p in evpi_points], dtype=np.float64)

    evppi_raw = payload.get("evppi") or {}
    evppi_parsed: dict[str, dict[str, np.ndarray]] = {}
    parsed_param_names: list[str] = []
    for method_name, block in evppi_raw.items():
        pts = block.get("points", [])
        if not parsed_param_names and block.get("parameter_names"):
            parsed_param_names = [str(p) for p in block["parameter_names"]]
        evppi_parsed[method_name] = {
            "wtp": np.array([float(p["wtp"]) for p in pts], dtype=np.float64),
            "evppi": np.array([float(p["evppi"]) for p in pts], dtype=np.float64),
            "evpi": np.array([float(p["evpi"]) for p in pts], dtype=np.float64),
            "ratio": np.array(
                [float(p["evppi_to_evpi_ratio"]) for p in pts], dtype=np.float64
            ),
        }

    parameter_names = (
        [str(p) for p in override_param_names]
        if override_param_names is not None
        else parsed_param_names
    )

    gam_block = evppi_parsed.get("gam_spline")
    poly_block = evppi_parsed.get("polynomial_deg3")

    det_cohort = payload.get("deterministic_cohort")
    if det_cohort:
        det_cost = np.array([float(r["total_cost"]) for r in det_cohort], dtype=np.float64)
        det_qaly = np.array([float(r["total_qaly"]) for r in det_cohort], dtype=np.float64)
        det_ly = np.array([float(r["life_years"]) for r in det_cohort], dtype=np.float64)
    else:
        det_cost = det_qaly = det_ly = None

    ms_obj = payload.get("microsim")
    if isinstance(ms_obj, dict) and ms_obj.get("strategies"):
        ms_cost = np.array(
            [float(r["mean_cost"]) for r in ms_obj["strategies"]], dtype=np.float64
        )
        ms_qaly = np.array(
            [float(r["mean_qaly"]) for r in ms_obj["strategies"]], dtype=np.float64
        )
    else:
        ms_cost = ms_qaly = None

    n_strategies = int(payload.get("n_strategies", len(strategy_names)))
    n_parameters = int(payload.get("n_parameters", len(parameter_names)))
    n_microsim = int(payload.get("n_microsim", 0))

    return MarkovCeaResult(
        command=str(payload["command"]),
        input_mode=str(payload["input_mode"]),
        n_draws=int(payload["n_draws"]),
        n_strategies=n_strategies,
        n_parameters=n_parameters,
        n_microsim=n_microsim,
        threads=int(payload["threads"]),
        elapsed_ms=float(payload["elapsed_ms"]),
        strategy_names=strategy_names,
        parameter_names=parameter_names,
        wtp=wtp,
        frontier_indices=np.array(frontier_obj["frontier_indices"], dtype=np.int64),
        frontier_strategy_indices=frontier_strategy_indices,
        frontier_strategy_names=frontier_strategy_names,
        frontier_status=[str(r["status"]) for r in frontier_rows],
        expected_cost=np.array(
            [float(r["expected_cost"]) for r in frontier_rows], dtype=np.float64
        ),
        expected_qaly=np.array(
            [float(r["expected_qaly"]) for r in frontier_rows], dtype=np.float64
        ),
        incremental_cost=np.array(
            [_opt_float(r["incremental_cost"]) for r in frontier_rows], dtype=np.float64
        ),
        incremental_qaly=np.array(
            [_opt_float(r["incremental_qaly"]) for r in frontier_rows], dtype=np.float64
        ),
        icer=np.array([_opt_float(r["icer"]) for r in frontier_rows], dtype=np.float64),
        comparator_index=np.array(
            [_opt_int(r["comparator_index"]) for r in frontier_rows], dtype=np.int64
        ),
        nmb_reference_wtp=float(nmb_rows[0]["wtp"]) if nmb_rows else float("nan"),
        mean_nmb=np.array([float(r["mean_nmb"]) for r in nmb_rows], dtype=np.float64),
        sd_nmb=np.array([float(r["sd_nmb"]) for r in nmb_rows], dtype=np.float64),
        mean_inmb=np.array([float(r["mean_inmb"]) for r in nmb_rows], dtype=np.float64),
        mean_nhb=np.array([_opt_float(r["mean_nhb"]) for r in nmb_rows], dtype=np.float64),
        prob_inmb_positive=np.array(
            [float(r["prob_inmb_positive"]) for r in nmb_rows], dtype=np.float64
        ),
        optimal_strategy=optimal_strategy,
        ceaf_prob=ceaf_prob,
        ceac_probs=ceac_probs,
        expected_nmb=expected_nmb,
        evpi=evpi_arr,
        evpi_mcse=evpi_mcse,
        evppi_gam=gam_block["evppi"] if gam_block is not None else None,
        evppi_gam_ratio=gam_block["ratio"] if gam_block is not None else None,
        evppi_poly=poly_block["evppi"] if poly_block is not None else None,
        evppi_poly_ratio=poly_block["ratio"] if poly_block is not None else None,
        evppi=evppi_parsed,
        deterministic_cost=det_cost,
        deterministic_qaly=det_qaly,
        deterministic_life_years=det_ly,
        microsim_mean_cost=ms_cost,
        microsim_mean_qaly=ms_qaly,
        raw=payload,
    )


def estimate_psa(
    costs: Any,
    qalys: Any,
    params: Any | None = None,
    *,
    wtp: Sequence[float] = DEFAULT_WTP,
    strategy_names: Sequence[str] | None = None,
    param_names: Sequence[str] | None = None,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    binary: str | os.PathLike[str] | None = None,
) -> MarkovCeaResult:
    """Run full CEA frontier, NMB, CEAC/CEAF, EVPI, and SOB (2014) EVPPI on PSA draws.

    Parameters
    ----------
    costs : array_like of shape (N, D)
        Simulated total costs per PSA draw across ``D >= 2`` strategies.
    qalys : array_like of shape (N, D)
        Simulated effectiveness (QALYs) per PSA draw across the same ``D`` strategies.
    params : array_like of shape (N,) or (N, P), optional
        Simulated model input parameters for Strong-Oakley-Brennan (2014) EVPPI
        (GAM spline with GCV + degree-3 polynomial QR on the first 1-2 parameters).
    wtp : sequence of float
        Non-negative willingness-to-pay thresholds ($/QALY).
    strategy_names : sequence of str, optional
        Optional display names of length ``D`` (auto-read from DataFrame columns if present).
    param_names : sequence of str, optional
        Optional parameter names of length ``P`` (auto-read from DataFrame columns if present).
    threads : int
        Worker thread count passed to ``markovcea`` (``0`` = auto-detect CPU cores).
    seed : int
        Deterministic PRNG seed forwarded to ``markovcea``.
    binary : path-like, optional
        Explicit path to the compiled ``markovcea`` executable.
    """
    if strategy_names is None and hasattr(costs, "columns"):
        strategy_names = [str(c) for c in costs.columns]
    if param_names is None and params is not None and hasattr(params, "columns"):
        param_names = [str(c) for c in params.columns]

    c_arr = np.asarray(costs, dtype=np.float64)
    q_arr = np.asarray(qalys, dtype=np.float64)
    if c_arr.ndim != 2 or q_arr.ndim != 2:
        raise ValueError("costs and qalys must be 2-D arrays of shape (n_draws, n_strategies)")
    if c_arr.shape != q_arr.shape:
        raise ValueError(f"costs shape {c_arr.shape} does not match qalys shape {q_arr.shape}")
    n_draws, n_strategies = c_arr.shape
    if n_draws < 2:
        raise ValueError(f"require at least 2 PSA draws, got {n_draws}")
    if n_strategies < 2:
        raise ValueError(f"require at least 2 strategies, got {n_strategies}")
    if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("costs and qalys must contain only finite floating-point numbers")

    if strategy_names is not None and len(strategy_names) != n_strategies:
        raise ValueError(
            f"strategy_names length ({len(strategy_names)}) must match n_strategies ({n_strategies})"
        )

    blocks = [c_arr, q_arr]
    headers = [f"cost_{d}" for d in range(n_strategies)] + [
        f"qaly_{d}" for d in range(n_strategies)
    ]

    user_param_names: list[str] | None = None
    if params is not None:
        p_arr = np.asarray(params, dtype=np.float64)
        if p_arr.ndim == 1:
            p_arr = p_arr[:, np.newaxis]
        elif p_arr.ndim != 2:
            raise ValueError("params must be 1-D (n_draws,) or 2-D (n_draws, n_params)")
        if p_arr.shape[0] != n_draws:
            raise ValueError(
                f"params rows ({p_arr.shape[0]}) must match costs rows ({n_draws})"
            )
        if not np.all(np.isfinite(p_arr)):
            raise ValueError("params must contain only finite floating-point numbers")
        n_params = p_arr.shape[1]
        if n_params > 0:
            if param_names is not None:
                if len(param_names) != n_params:
                    raise ValueError(
                        f"param_names length ({len(param_names)}) must match n_params ({n_params})"
                    )
                user_param_names = [str(p) for p in param_names]
            else:
                user_param_names = [f"theta_{j}" for j in range(n_params)]
            headers.extend(_sanitize_param_headers(user_param_names))
            blocks.append(p_arr)

    table = np.hstack(blocks)
    wtp_arg = _format_wtp_arg(wtp)

    with tempfile.TemporaryDirectory(prefix="markovcea_psa_") as tmpdir:
        in_csv = Path(tmpdir) / "psa_draws.csv"
        np.savetxt(
            in_csv,
            table,
            delimiter=",",
            header=",".join(headers),
            comments="",
            fmt="%.17g",
        )
        args = [
            "estimate",
            "--input",
            str(in_csv),
            "--wtp",
            wtp_arg,
            "--threads",
            str(int(threads)),
            "--seed",
            str(int(seed)),
        ]
        payload = _run_cli_json(args, binary=binary, use_output_file=True)

    return _parse_estimate_result(
        payload,
        override_strategy_names=strategy_names,
        override_param_names=user_param_names,
    )


def estimate_csv(
    input_csv: str | os.PathLike[str],
    *,
    wtp: Sequence[float] = DEFAULT_WTP,
    draws: int | None = None,
    microsim: int | None = None,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    binary: str | os.PathLike[str] | None = None,
) -> MarkovCeaResult:
    """Run ``markovcea estimate`` directly on an existing matched-PSA or CMS/CDC CSV file."""
    csv_path = Path(input_csv).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    args = [
        "estimate",
        "--input",
        str(csv_path),
        "--wtp",
        _format_wtp_arg(wtp),
        "--threads",
        str(int(threads)),
        "--seed",
        str(int(seed)),
    ]
    if draws is not None:
        args.extend(["--draws", str(int(draws))])
    if microsim is not None:
        args.extend(["--microsim", str(int(microsim))])
    payload = _run_cli_json(args, binary=binary, use_output_file=True)
    return _parse_estimate_result(payload)


def estimate_model(
    *,
    draws: int = 10_000,
    microsim: int = 0,
    wtp: Sequence[float] = DEFAULT_WTP,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    binary: str | os.PathLike[str] | None = None,
) -> MarkovCeaResult:
    """Run the built-in 5-state, 4-strategy oncology Markov cohort + PSA (+ microsim) model."""
    args = [
        "estimate",
        "--draws",
        str(int(draws)),
        "--microsim",
        str(int(microsim)),
        "--wtp",
        _format_wtp_arg(wtp),
        "--threads",
        str(int(threads)),
        "--seed",
        str(int(seed)),
    ]
    payload = _run_cli_json(args, binary=binary, use_output_file=True)
    return _parse_estimate_result(payload)


def info(*, binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return JSON capability metadata from ``markovcea info``."""
    return _run_cli_json(["info"], binary=binary, use_output_file=False)


def bench(
    input_csv: str | os.PathLike[str] | None = None,
    *,
    runs: int = 3,
    draws: int | None = None,
    microsim: int | None = None,
    wtp: Sequence[float] | None = None,
    threads: int = 0,
    seed: int = DEFAULT_SEED,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``markovcea bench`` and return cold/warm timings and key estimates."""
    args = [
        "bench",
        "--runs",
        str(int(runs)),
        "--threads",
        str(int(threads)),
        "--seed",
        str(int(seed)),
    ]
    if input_csv is not None:
        args.extend(["--input", str(Path(input_csv).expanduser())])
    if draws is not None:
        args.extend(["--draws", str(int(draws))])
    if microsim is not None:
        args.extend(["--microsim", str(int(microsim))])
    if wtp is not None:
        args.extend(["--wtp", _format_wtp_arg(wtp)])
    return _run_cli_json(args, binary=binary, use_output_file=True)


def _run_example() -> None:
    rng = np.random.default_rng(2026)
    n = 1_000
    hr_trt = rng.lognormal(mean=np.log(0.74), sigma=0.16, size=n)
    cost_drug = rng.gamma(shape=25.0, scale=650.0, size=n)

    costs = np.column_stack(
        [
            10_000.0 + rng.normal(0.0, 500.0, size=n),
            11_500.0 + cost_drug,
            23_000.0 + 1.45 * cost_drug,
        ]
    )
    qalys = np.column_stack(
        [
            5.00 + rng.normal(0.0, 0.08, size=n),
            5.00 + 0.34 / hr_trt,
            5.00 + 0.56 / hr_trt,
        ]
    )
    params = np.column_stack([hr_trt, cost_drug])

    res = estimate_psa(
        costs,
        qalys,
        params,
        wtp=[0.0, 50_000.0, 100_000.0, 150_000.0],
        strategy_names=["Standard of Care", "Targeted Therapy", "Combination"],
        param_names=["hr_trt", "cost_drug"],
    )
    print(res.summary())


if __name__ == "__main__":
    if "--doctest" in sys.argv:
        import doctest

        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
