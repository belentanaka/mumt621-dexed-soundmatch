"""Analysis for the main experiment: raw MRSTFT distance only.

No normalization, AUC, or pass thresholds. Reports per-target and per-test raw
MRSTFT statistics, paired GA - RS raw differences (lower is better, so negative
difference favors GA), target-cluster bootstrap 95% confidence intervals, and
raw best-so-far MRSTFT curves.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from lib.evaluator import MRSTFTLossSpec, validate_trace_arrays
from lib.experiment import (
    DEFAULT_CURVE_BUDGETS,
    N_TESTS,
    REP_INDICES,
    TARGETS_PER_TEST,
    build_main_jobs,
    file_sha256,
    load_main_target_suite,
    load_verified_run,
    now_utc,
    verify_target_suite_record,
    write_json_atomic,
    write_npz_atomic,
)
from lib.ga_search import GAConfig


# ---------------------------------------------------------------------------
# Basic statistics and value assembly
# ---------------------------------------------------------------------------


def _stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("cannot summarize an empty array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contain non-finite entries")
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def assemble_value_arrays(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Assemble final raw best MRSTFT values as ``(test, target, rep)`` arrays."""
    shape = (N_TESTS, TARGETS_PER_TEST, len(REP_INDICES))
    values = {
        "ga": np.full(shape, np.nan, dtype=np.float64),
        "random": np.full(shape, np.nan, dtype=np.float64),
    }
    seen: set[tuple[str, int, int, int]] = set()
    for summary in summaries:
        kind = str(summary["kind"])
        if kind not in values:
            raise ValueError(f"unknown run kind in summaries: {kind!r}")
        test_idx = int(summary["test_idx"])
        target_idx = int(summary["target_idx"])
        rep_idx = int(summary["rep_idx"])
        if not 0 <= test_idx < N_TESTS:
            raise ValueError(f"test_idx out of range: {test_idx}")
        if not 0 <= target_idx < TARGETS_PER_TEST:
            raise ValueError(f"target_idx out of range: {target_idx}")
        if rep_idx not in REP_INDICES:
            raise ValueError(f"rep_idx out of range: {rep_idx}")
        key = (kind, test_idx, target_idx, rep_idx)
        if key in seen:
            raise ValueError(f"duplicate summary for {key}")
        seen.add(key)
        value = float(summary["best_fitness"])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"invalid best_fitness for {summary.get('run_id')!r}: {value!r}"
            )
        values[kind][test_idx, target_idx, REP_INDICES.index(rep_idx)] = value

    expected = {
        (kind, t, j, r)
        for kind in values
        for t in range(N_TESTS)
        for j in range(TARGETS_PER_TEST)
        for r in REP_INDICES
    }
    missing = expected - seen
    if missing:
        raise ValueError(
            f"missing {len(missing)} run summaries, e.g. {sorted(missing)[:3]}"
        )
    return values


def crn_pair_check(
    summaries: Sequence[Mapping[str, Any]],
    traces: Mapping[str, tuple[np.ndarray, np.ndarray]],
    mu: int,
    *,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify GA and random search share identical first-``mu`` fitness traces."""
    if isinstance(mu, bool) or not isinstance(mu, (int, np.integer)) or int(mu) <= 0:
        raise ValueError("mu must be a positive integer")
    mu_int = int(mu)
    by_cell: dict[tuple[int, int, int], dict[str, Mapping[str, Any]]] = {}
    for summary in summaries:
        key = (
            int(summary["test_idx"]),
            int(summary["target_idx"]),
            int(summary["rep_idx"]),
        )
        cell = by_cell.setdefault(key, {})
        kind = str(summary["kind"])
        if kind in cell:
            raise ValueError(f"duplicate {kind} run for cell {key}")
        cell[kind] = summary

    if len(by_cell) != N_TESTS * TARGETS_PER_TEST * len(REP_INDICES):
        raise ValueError(
            f"expected {N_TESTS * TARGETS_PER_TEST * len(REP_INDICES)} cells, "
            f"got {len(by_cell)}"
        )
    max_diff = 0.0
    for cell_key, cell in sorted(by_cell.items()):
        if set(cell) != {"ga", "random"}:
            raise ValueError(
                f"cell {cell_key} must contain one ga and one random run, "
                f"got {sorted(cell)}"
            )
        ga = cell["ga"]
        rs = cell["random"]
        if [int(v) for v in ga["seed_entropy"]] != [
            int(v) for v in rs["seed_entropy"]
        ]:
            raise ValueError(
                f"cell {cell_key}: GA and random seed_entropy differ "
                f"(expected common random numbers)"
            )
        ga_fit, ga_best = traces[str(ga["run_id"])]
        rs_fit, rs_best = traces[str(rs["run_id"])]
        if ga_fit.size < mu_int or rs_fit.size < mu_int:
            raise ValueError(
                f"cell {cell_key}: trace shorter than mu={mu_int}"
            )
        fit_diff = float(
            np.max(np.abs(ga_fit[:mu_int] - rs_fit[:mu_int]))
        )
        best_diff = float(
            np.max(np.abs(ga_best[:mu_int] - rs_best[:mu_int]))
        )
        diff = max(fit_diff, best_diff)
        if diff > atol:
            raise RuntimeError(
                f"cell {cell_key}: GA and random first-{mu_int} traces differ "
                f"by {diff!r} > tolerance {atol!r}; CRN pairing broken"
            )
        max_diff = max(max_diff, diff)

    return {
        "mu": mu_int,
        "n_cells": int(len(by_cell)),
        "max_abs_diff": float(max_diff),
        "tolerance": float(atol),
        "all_passed": True,
    }


# ---------------------------------------------------------------------------
# Target-cluster bootstrap on raw MRSTFT values
# ---------------------------------------------------------------------------


def _interval(estimate: float, samples: np.ndarray) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    low, high = np.percentile(arr, [2.5, 97.5])
    return {
        "estimate": float(estimate),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def target_cluster_bootstrap(
    ga_values: np.ndarray,
    rs_values: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired target-cluster bootstrap for raw MRSTFT GA vs random search.

    ``ga_values`` and ``rs_values`` have shape ``(n_tests, n_targets, n_reps)``.
    Seeds are averaged per target first; bootstrap resamples targets with
    replacement within each test, using the same resampled target indices for
    GA and random search in that test, and independent target indices across
    tests. Cross-test trends are slopes across equally spaced test numbers in
    raw MRSTFT units per additional active operator.
    """
    ga = np.asarray(ga_values, dtype=np.float64)
    rs = np.asarray(rs_values, dtype=np.float64)
    if ga.ndim != 3 or rs.ndim != 3 or ga.shape != rs.shape:
        raise ValueError(
            "ga_values and rs_values must be 3-D arrays of equal shape "
            f"(n_tests, n_targets, n_reps); got {ga.shape} and {rs.shape}"
        )
    n_tests, n_targets, n_reps = ga.shape
    if n_tests <= 0 or n_targets <= 0 or n_reps <= 0:
        raise ValueError("value arrays must have positive dimensions")
    if not np.all(np.isfinite(ga)) or not np.all(np.isfinite(rs)):
        raise ValueError("value arrays contain non-finite entries")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or int(n_bootstrap) <= 0
    ):
        raise ValueError("n_bootstrap must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    n_boot = int(n_bootstrap)
    seed_int = int(seed)

    ga_target_means = ga.mean(axis=2)  # (T, J)
    rs_target_means = rs.mean(axis=2)
    ga_means = ga_target_means.mean(axis=1)  # (T,)
    rs_means = rs_target_means.mean(axis=1)
    diff_means = ga_means - rs_means

    rng = np.random.default_rng(seed_int)
    resample_indices = [
        rng.integers(0, n_targets, size=(n_boot, n_targets))
        for _ in range(n_tests)
    ]
    boot_ga = np.empty((n_tests, n_boot), dtype=np.float64)
    boot_rs = np.empty((n_tests, n_boot), dtype=np.float64)
    boot_diff = np.empty((n_tests, n_boot), dtype=np.float64)
    for test_idx in range(n_tests):
        idx = resample_indices[test_idx]
        boot_ga[test_idx] = ga_target_means[test_idx][idx].mean(axis=1)
        boot_rs[test_idx] = rs_target_means[test_idx][idx].mean(axis=1)
        boot_diff[test_idx] = boot_ga[test_idx] - boot_rs[test_idx]

    per_test: dict[str, dict[str, Any]] = {}
    for test_idx in range(n_tests):
        per_test[str(test_idx + 1)] = {
            "ga_mean": _interval(ga_means[test_idx], boot_ga[test_idx]),
            "rs_mean": _interval(rs_means[test_idx], boot_rs[test_idx]),
            "difference": _interval(
                diff_means[test_idx], boot_diff[test_idx]
            ),
        }

    trends: dict[str, Any] = {}
    if n_tests >= 2:
        x = np.arange(n_tests, dtype=np.float64)
        centered = x - x.mean()
        weights = centered / np.sum(centered**2)
        boot_ga_slope = np.tensordot(weights, boot_ga, axes=(0, 0))
        boot_rs_slope = np.tensordot(weights, boot_rs, axes=(0, 0))
        boot_diff_slope = np.tensordot(weights, boot_diff, axes=(0, 0))
        ga_slope = float(np.dot(weights, ga_means))
        rs_slope = float(np.dot(weights, rs_means))
        diff_slope = float(np.dot(weights, diff_means))
        trends = {
            "slope_weights": [float(w) for w in weights],
            "units": "raw MRSTFT change per additional active operator",
            "ga_slope_per_operator": _interval(ga_slope, boot_ga_slope),
            "rs_slope_per_operator": _interval(rs_slope, boot_rs_slope),
            "difference_slope_per_operator": _interval(
                diff_slope, boot_diff_slope
            ),
        }

    return {
        "n_bootstrap": n_boot,
        "seed": seed_int,
        "n_tests": int(n_tests),
        "n_targets_per_test": int(n_targets),
        "n_reps_per_target": int(n_reps),
        "resampling": (
            "targets resampled with replacement within each test after "
            "averaging replicate seeds per target; GA and RS share target "
            "indices within a test; target indices independent across tests"
        ),
        "per_test": per_test,
        "trends": trends,
    }


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def build_per_target_rows(
    values: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    ga = np.asarray(values["ga"], dtype=np.float64)
    rs = np.asarray(values["random"], dtype=np.float64)
    if ga.shape != rs.shape or ga.ndim != 3:
        raise ValueError("value arrays must have equal 3-D shape")
    n_tests, n_targets, _ = ga.shape
    rows: list[dict[str, Any]] = []
    for test_idx in range(n_tests):
        for target_idx in range(n_targets):
            ga_stats = _stats(ga[test_idx, target_idx])
            rs_stats = _stats(rs[test_idx, target_idx])
            rows.append(
                {
                    "test_idx": test_idx,
                    "test_number": test_idx + 1,
                    "target_idx": target_idx,
                    "ga_mean": ga_stats["mean"],
                    "ga_median": ga_stats["median"],
                    "ga_std": ga_stats["std"],
                    "ga_min": ga_stats["min"],
                    "ga_max": ga_stats["max"],
                    "rs_mean": rs_stats["mean"],
                    "rs_median": rs_stats["median"],
                    "rs_std": rs_stats["std"],
                    "rs_min": rs_stats["min"],
                    "rs_max": rs_stats["max"],
                    "difference_ga_minus_rs": (
                        ga_stats["mean"] - rs_stats["mean"]
                    ),
                }
            )
    return rows


def build_per_test_rows(
    values: Mapping[str, np.ndarray],
    bootstrap_per_test: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    ga = np.asarray(values["ga"], dtype=np.float64)
    rs = np.asarray(values["random"], dtype=np.float64)
    if ga.shape != rs.shape or ga.ndim != 3:
        raise ValueError("value arrays must have equal 3-D shape")
    n_tests, n_targets, n_reps = ga.shape
    rows: list[dict[str, Any]] = []
    for test_idx in range(n_tests):
        ga_stats = _stats(ga[test_idx])
        rs_stats = _stats(rs[test_idx])
        ga_target_means = ga[test_idx].mean(axis=1)
        rs_target_means = rs[test_idx].mean(axis=1)
        boot = bootstrap_per_test[str(test_idx + 1)]
        difference = boot["difference"]
        rows.append(
            {
                "test_idx": test_idx,
                "test_number": test_idx + 1,
                "n_targets": int(n_targets),
                "n_reps": int(n_reps),
                "n_runs_per_method": int(n_targets * n_reps),
                "ga": ga_stats,
                "rs": rs_stats,
                "ga_mean_ci_low": float(boot["ga_mean"]["ci_low"]),
                "ga_mean_ci_high": float(boot["ga_mean"]["ci_high"]),
                "rs_mean_ci_low": float(boot["rs_mean"]["ci_low"]),
                "rs_mean_ci_high": float(boot["rs_mean"]["ci_high"]),
                "difference_ga_minus_rs": {
                    "estimate": float(difference["estimate"]),
                    "ci_low": float(difference["ci_low"]),
                    "ci_high": float(difference["ci_high"]),
                    "bootstrap_std": float(difference["bootstrap_std"]),
                    "mean_of_per_target_differences": float(
                        np.mean(ga_target_means - rs_target_means)
                    ),
                },
                "targets_ga_lower": int(
                    np.sum(ga_target_means < rs_target_means)
                ),
                "targets_rs_lower": int(
                    np.sum(rs_target_means < ga_target_means)
                ),
                "targets_tied": int(
                    np.sum(ga_target_means == rs_target_means)
                ),
                "paired_run_wins_ga": int(np.sum(ga[test_idx] < rs[test_idx])),
                "paired_run_wins_rs": int(np.sum(rs[test_idx] < ga[test_idx])),
                "paired_run_ties": int(
                    np.sum(ga[test_idx] == rs[test_idx])
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def build_curves(
    summaries: Sequence[Mapping[str, Any]],
    traces: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    budgets: Sequence[int] = DEFAULT_CURVE_BUDGETS,
) -> dict[str, Any]:
    """Compute mean/median raw best-so-far MRSTFT curves per test and method."""
    budget_list = [int(b) for b in budgets]
    if (
        not budget_list
        or any(b <= 0 for b in budget_list)
        or sorted(set(budget_list)) != budget_list
    ):
        raise ValueError("budgets must be strictly increasing positive integers")

    grouped: dict[tuple[int, str], list[np.ndarray]] = {}
    trace_length: int | None = None
    for summary in summaries:
        key = (int(summary["test_idx"]), str(summary["kind"]))
        _, best_so_far = traces[str(summary["run_id"])]
        arr = np.asarray(best_so_far, dtype=np.float64)
        if trace_length is None:
            trace_length = int(arr.size)
        elif arr.size != trace_length:
            raise ValueError("all traces must have equal length")
        grouped.setdefault(key, []).append(arr)

    if trace_length is None:
        raise ValueError("no summaries provided")
    if budget_list[-1] > trace_length:
        raise ValueError(
            f"budget {budget_list[-1]} exceeds trace length {trace_length}"
        )
    expected_groups = {
        (t, kind)
        for t in range(N_TESTS)
        for kind in ("ga", "random")
    }
    missing_groups = expected_groups - set(grouped)
    if missing_groups:
        raise ValueError(
            f"missing curve groups: {sorted(missing_groups)}"
        )

    arrays: dict[str, np.ndarray] = {
        "evaluations": np.arange(1, trace_length + 1, dtype=np.int64),
        "budgets": np.asarray(budget_list, dtype=np.int64),
    }
    checkpoints: list[dict[str, Any]] = []
    for test_idx in range(N_TESTS):
        for kind in ("ga", "random"):
            stack = np.stack(grouped[(test_idx, kind)], axis=0)
            mean_curve = stack.mean(axis=0)
            median_curve = np.median(stack, axis=0)
            prefix = f"test{test_idx + 1:02d}_{kind}"
            arrays[f"{prefix}_mean"] = mean_curve
            arrays[f"{prefix}_median"] = median_curve
            for budget in budget_list:
                idx = budget - 1
                checkpoint_values = stack[:, idx]
                checkpoints.append(
                    {
                        "test_idx": test_idx,
                        "test_number": test_idx + 1,
                        "kind": kind,
                        "budget": int(budget),
                        "mean_best_mrstft": float(
                            np.mean(checkpoint_values)
                        ),
                        "median_best_mrstft": float(
                            np.median(checkpoint_values)
                        ),
                        "n_runs": int(stack.shape[0]),
                    }
                )

    return {
        "budgets": budget_list,
        "trace_length": int(trace_length),
        "checkpoints": checkpoints,
        "arrays": arrays,
    }


# ---------------------------------------------------------------------------
# Campaign loading and report building
# ---------------------------------------------------------------------------


def load_full_campaign(
    expected_jobs: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load and verify every expected run; raise if any is missing/invalid."""
    summaries: list[dict[str, Any]] = []
    traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for job in expected_jobs:
        summary = load_verified_run(job)
        if summary is None:
            raise RuntimeError(
                f"missing completed run {job['run_id']}; finish `run` first"
            )
        trace_path = (
            Path(job["runs_dir"]) / f"{job['run_id']}_trace.npz"
        )
        with np.load(trace_path, allow_pickle=False) as data:
            fitness = np.asarray(data["fitness"], dtype=np.float64)
            best_so_far = np.asarray(data["best_so_far"], dtype=np.float64)
        validate_trace_arrays(fitness, best_so_far)
        traces[str(summary["run_id"])] = (fitness, best_so_far)
        summaries.append(summary)
    return summaries, traces


def reconstruct_jobs_from_manifest(
    out_dir: str | os.PathLike[str],
) -> tuple[dict[str, Any], Any, list[dict[str, Any]]]:
    """Rebuild the expected 320 jobs from the campaign manifest."""
    root = Path(out_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"campaign manifest not found: {manifest_path}; run smoke/run first"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    record = manifest.get("target_suite")
    if not isinstance(record, dict):
        raise ValueError("campaign manifest is missing target_suite record")
    suite_info = load_main_target_suite(Path(record["path"]), require_main_seed=True)
    verify_target_suite_record(suite_info, record)

    loss_spec = MRSTFTLossSpec.from_dict(manifest["loss_spec"])
    ga_config = GAConfig(**manifest["ga_config"])
    jobs = build_main_jobs(
        suite_info,
        run_master_seed=int(manifest["run_master_seed"]),
        device=str(manifest["device"]),
        loss_spec=loss_spec,
        ga_config=ga_config,
        runs_dir=root / "runs",
    )
    jobs_path = root / "jobs.json"
    if not jobs_path.is_file():
        raise FileNotFoundError(
            f"campaign jobs file not found: {jobs_path}; run `run` first"
        )
    with jobs_path.open("r", encoding="utf-8") as handle:
        stored = json.load(handle)
    if not isinstance(stored, dict) or stored.get("jobs") != jobs:
        raise ValueError(
            "jobs.json does not match jobs reconstructed from manifest and "
            "target suite; refusing to analyze a mismatched campaign"
        )
    return manifest, suite_info, jobs


def build_analysis_report(
    summaries: Sequence[Mapping[str, Any]],
    traces: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
    curve_budgets: Sequence[int] = DEFAULT_CURVE_BUDGETS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build the JSON-serializable raw-MRSTFT report and curve arrays."""
    values = assemble_value_arrays(summaries)

    ga_summaries = [s for s in summaries if s["kind"] == "ga"]
    random_summaries = [s for s in summaries if s["kind"] == "random"]
    if not ga_summaries or not random_summaries:
        raise ValueError("summaries must contain both GA and random runs")
    ga_configs = {json.dumps(s["ga_config"], sort_keys=True) for s in ga_summaries}
    rs_configs = {
        json.dumps(s["rs_config"], sort_keys=True) for s in random_summaries
    }
    if len(ga_configs) != 1 or len(rs_configs) != 1:
        raise ValueError("summaries contain mixed GA or RS configurations")
    ga_config = ga_summaries[0]["ga_config"]
    mu = int(ga_config["mu"])

    for summary in summaries:
        run_id = str(summary["run_id"])
        if run_id not in traces:
            raise ValueError(f"missing trace for {run_id}")
        fitness, best_so_far = traces[run_id]
        validate_trace_arrays(fitness, best_so_far)
        if fitness.size != int(summary["n_evaluations"]):
            raise ValueError(f"trace length mismatch for {run_id}")
        if float(best_so_far[-1]) != float(summary["best_fitness"]):
            raise ValueError(f"trace final best mismatch for {run_id}")

    crn = crn_pair_check(summaries, traces, mu)
    bootstrap = target_cluster_bootstrap(
        values["ga"],
        values["random"],
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )
    per_target = build_per_target_rows(values)
    per_test = build_per_test_rows(values, bootstrap["per_test"])
    curves = build_curves(summaries, traces, budgets=curve_budgets)

    report: dict[str, Any] = {
        "created_at_utc": now_utc(),
        "metric": (
            "raw MRSTFT distance (auraloss MultiResolutionSTFTLoss); lower is better"
        ),
        "candidate_argument_order": "candidate first, target second",
        "n_runs": int(len(summaries)),
        "total_evaluations": int(
            sum(int(s["n_evaluations"]) for s in summaries)
        ),
        "run_master_seed": int(ga_summaries[0]["seed_entropy"][0]),
        "ga_config": ga_config,
        "rs_config": random_summaries[0]["rs_config"],
        "device": str(ga_summaries[0]["device"]),
        "loss_spec": dict(ga_summaries[0]["loss_spec"]),
        "render_spec": dict(ga_summaries[0]["render_spec"]),
        "dispersion_note": (
            "std values use sample standard deviation (ddof=1) across runs or "
            "replicate seeds as indicated"
        ),
        "bootstrap": {
            "n_bootstrap": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "resampling": bootstrap["resampling"],
            "ci": "95% percentile interval (2.5, 97.5)",
        },
        "crn_pair_check": crn,
        "per_test": per_test,
        "trends": bootstrap["trends"],
        "per_target": per_target,
        "curves": {
            "budgets": curves["budgets"],
            "trace_length": curves["trace_length"],
            "checkpoints": curves["checkpoints"],
        },
        "analysis_code_sha256": file_sha256(Path(__file__)),
    }
    return report, curves["arrays"]


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_csv_atomic(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(fieldnames), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {name: _csv_value(row.get(name)) for name in fieldnames}
            )
    os.replace(tmp, path)


def write_analysis_artifacts(
    out_dir: str | os.PathLike[str],
    report: Mapping[str, Any],
    curves_arrays: Mapping[str, np.ndarray],
    *,
    summaries: Sequence[Mapping[str, Any]],
) -> None:
    """Write main_report.json, CSVs, and curves.npz atomically."""
    root = Path(out_dir)
    write_json_atomic(root / "main_report.json", dict(report))

    run_fields = (
        "run_id",
        "kind",
        "test_number",
        "test_idx",
        "target_idx",
        "rep_idx",
        "active_ops",
        "n_genes",
        "n_evaluations",
        "best_fitness",
        "first_best_evaluation",
        "verification_abs_diff",
        "wall_time_seconds",
        "seed_entropy",
        "job_spec_sha256",
        "trace_sha256",
    )
    _write_csv_atomic(root / "runs.csv", summaries, run_fields)

    target_fields = (
        "test_number",
        "test_idx",
        "target_idx",
        "ga_mean",
        "ga_median",
        "ga_std",
        "ga_min",
        "ga_max",
        "rs_mean",
        "rs_median",
        "rs_std",
        "rs_min",
        "rs_max",
        "difference_ga_minus_rs",
    )
    _write_csv_atomic(root / "per_target.csv", report["per_target"], target_fields)

    test_rows: list[dict[str, Any]] = []
    for row in report["per_test"]:
        diff = row["difference_ga_minus_rs"]
        test_rows.append(
            {
                "test_number": row["test_number"],
                "test_idx": row["test_idx"],
                "n_targets": row["n_targets"],
                "n_reps": row["n_reps"],
                "n_runs_per_method": row["n_runs_per_method"],
                "ga_mean": row["ga"]["mean"],
                "ga_median": row["ga"]["median"],
                "ga_std": row["ga"]["std"],
                "ga_mean_ci_low": row["ga_mean_ci_low"],
                "ga_mean_ci_high": row["ga_mean_ci_high"],
                "rs_mean": row["rs"]["mean"],
                "rs_median": row["rs"]["median"],
                "rs_std": row["rs"]["std"],
                "rs_mean_ci_low": row["rs_mean_ci_low"],
                "rs_mean_ci_high": row["rs_mean_ci_high"],
                "difference_ga_minus_rs": diff["estimate"],
                "difference_ci_low": diff["ci_low"],
                "difference_ci_high": diff["ci_high"],
                "paired_run_wins_ga": row["paired_run_wins_ga"],
                "paired_run_wins_rs": row["paired_run_wins_rs"],
                "paired_run_ties": row["paired_run_ties"],
                "targets_ga_lower": row["targets_ga_lower"],
                "targets_rs_lower": row["targets_rs_lower"],
                "targets_tied": row["targets_tied"],
            }
        )
    test_fields = (
        "test_number",
        "test_idx",
        "n_targets",
        "n_reps",
        "n_runs_per_method",
        "ga_mean",
        "ga_median",
        "ga_std",
        "ga_mean_ci_low",
        "ga_mean_ci_high",
        "rs_mean",
        "rs_median",
        "rs_std",
        "rs_mean_ci_low",
        "rs_mean_ci_high",
        "difference_ga_minus_rs",
        "difference_ci_low",
        "difference_ci_high",
        "paired_run_wins_ga",
        "paired_run_wins_rs",
        "paired_run_ties",
        "targets_ga_lower",
        "targets_rs_lower",
        "targets_tied",
    )
    _write_csv_atomic(root / "per_test.csv", test_rows, test_fields)

    checkpoint_fields = (
        "test_number",
        "test_idx",
        "kind",
        "budget",
        "mean_best_mrstft",
        "median_best_mrstft",
        "n_runs",
    )
    _write_csv_atomic(
        root / "curves_checkpoints.csv",
        report["curves"]["checkpoints"],
        checkpoint_fields,
    )
    write_npz_atomic(root / "curves.npz", **dict(curves_arrays))


def analyze_campaign(
    out_dir: str | os.PathLike[str],
    *,
    expected_jobs: Sequence[Mapping[str, Any]],
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
    curve_budgets: Sequence[int] = DEFAULT_CURVE_BUDGETS,
) -> dict[str, Any]:
    """Verify all runs, build the report, and write analysis artifacts."""
    summaries, traces = load_full_campaign(expected_jobs)
    report, curves_arrays = build_analysis_report(
        summaries,
        traces,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        curve_budgets=curve_budgets,
    )
    write_analysis_artifacts(
        out_dir, report, curves_arrays, summaries=summaries
    )
    return report
