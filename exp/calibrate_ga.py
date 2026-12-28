"""CLI for Lean GA calibration on the reserved pilot target suites.

Commands must share one fresh ``--out-dir`` root. The first command writes
``manifest.json`` recording the calibration design, loss spec, target suite
hashes, device, and library/git provenance; later commands refuse to run if
any of those settings differ. Existing output directories and completed run
files are never overwritten unless ``--resume`` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch

# Allow running as `.venv/bin/python exp/calibrate_ga.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import auraloss

from lib.base_preset import make_base_preset
from lib.evaluator import MRSTFTLossSpec, build_mrstft_loss
from lib.ga_calibration import (
    BUDGET_CHECK_CHECKPOINTS,
    BUDGET_CHECK_MAX_BUDGET,
    BUDGET_CHECK_REP_INDEX,
    BUDGET_CHECK_TARGET_INDICES,
    CURVE_BUDGETS,
    LEAN_GRIDS,
    N_TESTS,
    REFERENCE_BUDGET,
    RESERVED_NON_MAIN_TARGET_SEEDS,
    RS_BUDGET,
    RS_HOLDOUT_REP_INDICES,
    RS_HOLDOUT_TARGET_INDICES,
    RS_TUNE_REP_INDICES,
    RS_TUNE_TARGET_INDICES,
    SHORT_CONFIRM_REP_INDICES,
    SHORT_CONFIRM_TARGET_INDICES,
    SHORT_CONFIRM_TOP_N,
    SHORT_SCREEN_BUDGET,
    SHORT_SCREEN_REP_INDICES,
    SHORT_SCREEN_TARGET_INDICES,
    SHORT_SBX_ETAS,
    SHORT_SBX_GENE_PROBABILITIES,
    SHORT_MUTATION_ETAS,
    STAGE1_BUDGET,
    STAGE1_LHS_SAMPLES,
    STAGE1_REP_INDICES,
    STAGE1_TARGET_INDICES,
    STAGE1_TOTAL_CONFIGS,
    STAGE2_BUDGET,
    STAGE2_REP_INDICES,
    STAGE2_SURVIVOR_COUNT,
    STAGE2_TARGET_INDICES,
    STAGE3_FINALIST_COUNT,
    STAGE3_REP_INDICES,
    STAGE3_TARGET_INDICES,
    EvalCell,
    aggregate_ga_scores,
    anchor_search_params,
    build_cells,
    cluster_bootstrap_scores,
    config_hash,
    file_sha256,
    load_trace_from_summary,
    make_config_entries,
    make_ga_jobs,
    make_random_jobs,
    make_short_calibration_config_entries,
    make_stage1_config_entries,
    make_stage3_config_entries,
    make_stage_ga_config,
    normalize_search_params,
    normalized_curves,
    package_versions,
    plan_constants,
    recommended_ga_config,
    rs_primary_for_cells,
    rs_scores_for_cells,
    run_stage,
    score_matrices_by_budget,
    score_matrix_from_summaries,
    seed_entropy_for_cell,
    select_short_calibration_winner,
    select_stage3_winner,
    spearman_rank_correlation,
    target_audio_filename,
    write_json_atomic,
)
from lib.param_space import ParamSpace
from lib.synth import Synth
from lib.target_gen import load_target_manifest


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_commit() -> str:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return output.decode("utf-8").strip() or "unknown"


def _generator_config_hash(manifest: dict[str, Any]) -> str:
    payload = json.dumps(
        manifest["generator_config"], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def active_ops_by_test(manifest: dict[str, Any]) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    tests = manifest.get("tests")
    if not isinstance(tests, list) or len(tests) != N_TESTS:
        raise ValueError(
            f"target suite manifest must have exactly {N_TESTS} tests"
        )
    for index, test in enumerate(tests):
        if int(test.get("test_number", -1)) != index + 1:
            raise ValueError("target suite test numbers are not 1..4 in order")
        ops = [int(op) for op in test["active_ops_zero_based"]]
        n_params = int(test["n_params"])
        if n_params != 12 * len(ops):
            raise ValueError(
                f"test {index + 1}: n_params {n_params} != 12 * {len(ops)}"
            )
        result[index] = ops
    return result


def _load_and_validate_suites(
    args: argparse.Namespace,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    tune_dir = Path(args.tune_suite).resolve()
    holdout_dir = Path(args.holdout_suite).resolve()
    if not tune_dir.is_dir():
        raise FileNotFoundError(f"tune target suite directory not found: {tune_dir}")
    if not holdout_dir.is_dir():
        raise FileNotFoundError(
            f"holdout target suite directory not found: {holdout_dir}"
        )
    tune_manifest = load_target_manifest(tune_dir, check_compatibility=True)
    holdout_manifest = load_target_manifest(holdout_dir, check_compatibility=True)
    active_ops_by_test(tune_manifest)
    active_ops_by_test(holdout_manifest)

    if tune_manifest["generator_config"] != holdout_manifest["generator_config"]:
        raise ValueError(
            "tune and holdout target suites were generated with different "
            "generator_config values"
        )
    required_tune_targets = max(
        max(STAGE1_TARGET_INDICES),
        max(STAGE2_TARGET_INDICES),
        max(RS_TUNE_TARGET_INDICES),
    )
    required_holdout_targets = max(
        max(STAGE3_TARGET_INDICES), max(RS_HOLDOUT_TARGET_INDICES)
    )
    for label, suite_manifest, required in (
        ("tune", tune_manifest, required_tune_targets),
        ("holdout", holdout_manifest, required_holdout_targets),
    ):
        for test in suite_manifest["tests"]:
            n_targets = len(test["targets"])
            if n_targets <= required:
                raise ValueError(
                    f"{label} suite {test['label']} has {n_targets} targets; "
                    f"calibration requires at least {required + 1}"
                )

    tune_keys = {
        tuple(int(value) for value in target["native_key"])
        for test in tune_manifest["tests"]
        for target in test["targets"]
    }
    holdout_keys = {
        tuple(int(value) for value in target["native_key"])
        for test in holdout_manifest["tests"]
        for target in test["targets"]
    }
    overlap = tune_keys & holdout_keys
    if overlap:
        raise ValueError(
            f"tune and holdout target suites share {len(overlap)} native target(s)"
        )
    return tune_dir, holdout_dir, tune_manifest, holdout_manifest


def _validate_args(args: argparse.Namespace) -> None:
    if args.master_seed < 0:
        raise ValueError("--master-seed must be non-negative")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps requested but MPS is not available")
    if getattr(args, "progress_every", 0) < 0:
        raise ValueError("--progress-every must be non-negative")
    if hasattr(args, "n_bootstrap") and args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive")
    if (
        hasattr(args, "bootstrap_seed")
        and args.bootstrap_seed is not None
        and args.bootstrap_seed < 0
    ):
        raise ValueError("--bootstrap-seed must be non-negative")


def _suite_record(suite_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    manifest_path = suite_dir / "manifest.json"
    return {
        "path": str(suite_dir),
        "manifest_sha256": file_sha256(manifest_path),
        "generator_config_sha256": _generator_config_hash(manifest),
    }


def _code_fingerprints() -> dict[str, str]:
    relative_paths = (
        "lib/evaluator.py",
        "lib/ga_calibration.py",
        "lib/ga_search.py",
        "lib/param_space.py",
        "lib/base_preset.py",
        "lib/synth.py",
        "lib/loss.py",
        "exp/calibrate_ga.py",
    )
    fingerprints: dict[str, str] = {}
    for relative in relative_paths:
        path = REPO_ROOT / relative
        fingerprints[relative] = (
            file_sha256(path) if path.is_file() else "missing"
        )
    return fingerprints


def ensure_manifest(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    holdout_dir: Path,
    tune_manifest: dict[str, Any],
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> dict[str, Any]:
    expected_identity: dict[str, Any] = {
        "schema_version": 1,
        "master_seed": int(args.master_seed),
        "device": args.device,
        "torch_threads_per_worker": 1,
        "loss_spec": loss_spec.to_dict(),
        "plan": plan_constants(),
        "reserved_non_main_target_seeds": list(RESERVED_NON_MAIN_TARGET_SEEDS),
        "suites": {
            "tune": _suite_record(tune_dir, tune_manifest),
            "holdout": _suite_record(holdout_dir, holdout_manifest),
        },
        "library_versions": package_versions(),
        "git_commit": _git_commit(),
        "code_sha256": _code_fingerprints(),
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        # ``git_commit`` is recorded for provenance but not enforced when the
        # calibration code fingerprints still match (committing unchanged code
        # between stages must not invalidate the campaign).
        strict_keys = [
            key for key in expected_identity if key != "git_commit"
        ]
        for key in strict_keys:
            actual = existing.get(key)
            expected = expected_identity[key]
            if actual != expected:
                raise ValueError(
                    f"calibration manifest mismatch for {key!r}: "
                    f"existing={actual!r}, current={expected!r}; use a fresh "
                    "--out-dir or restore the recorded settings"
                )
        return existing

    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"output path is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"output directory already exists and is not empty: {out_dir}"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "created_at_utc": _now_utc(),
        "updated_at_utc": _now_utc(),
        **expected_identity,
        "stages": {},
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def _update_manifest(out_dir: Path, stage_name: str, record: dict[str, Any]) -> None:
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    manifest.setdefault("stages", {})[stage_name] = record
    manifest["updated_at_utc"] = _now_utc()
    write_json_atomic(manifest_path, manifest)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_optional_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    summaries: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        summaries.append(_load_json(path))
    return summaries


def _extract_config_entries_from_json(path: Path) -> list[dict[str, Any]]:
    data = _load_json(path)
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = None
        for key in ("configs", "promoted_configs"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        if items is None:
            raise ValueError(
                f"config JSON {path} must be a list or contain a 'configs' "
                "or 'promoted_configs' list"
            )
    else:
        raise ValueError(f"config JSON {path} must be a list or object")

    params_list: list[dict[str, Any]] = []
    origins: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(
                f"config entry {index} in {path} must be an object"
            )
        if "search_params" in item:
            raw = item["search_params"]
            origin = str(item.get("origin", "explicit"))
        else:
            raw = {
                key: value
                for key, value in item.items()
                if key not in ("origin", "config_hash", "config_label")
            }
            origin = str(item.get("origin", "explicit"))
        if not isinstance(raw, dict):
            raise ValueError(
                f"config entry {index} in {path} has invalid search_params"
            )
        params_list.append(normalize_search_params(raw))
        origins.append(origin)
    if not params_list:
        raise ValueError(f"config JSON {path} contains no configurations")
    return make_config_entries(params_list, origins)


def _prepare_stage_dir(
    stage_dir: Path,
    artifacts: dict[str, Any],
    resume: bool,
) -> None:
    if stage_dir.exists():
        if not resume:
            raise FileExistsError(
                f"stage directory already exists: {stage_dir}; pass --resume "
                "to continue or use a fresh --out-dir"
            )
        for filename, payload in artifacts.items():
            path = stage_dir / filename
            if not path.is_file():
                raise ValueError(
                    f"cannot resume: missing stage artifact {path}"
                )
            existing = _load_json(path)
            if existing != payload:
                raise ValueError(
                    f"cannot resume: existing {filename} does not match "
                    "the current calibration configuration"
                )
        return
    stage_dir.mkdir(parents=True, exist_ok=False)
    for filename, payload in artifacts.items():
        write_json_atomic(stage_dir / filename, payload)


def _bootstrap_seed(args: argparse.Namespace) -> int:
    if getattr(args, "bootstrap_seed", None) is not None:
        return int(args.bootstrap_seed)
    return int(args.master_seed) + 9001


def _build_stage_summary(
    *,
    stage_name: str,
    entries: list[dict[str, Any]],
    cells: list[EvalCell],
    summaries: list[dict[str, Any]],
    budget: int,
    rs_summaries: list[dict[str, Any]],
    rs_suite_dir: Path,
    rs_target_indices: tuple[int, ...],
    rs_rep_indices: tuple[int, ...],
    args: argparse.Namespace,
    loss_spec: MRSTFTLossSpec,
) -> dict[str, Any]:
    aggregate = aggregate_ga_scores(summaries)
    entry_by_hash = {entry["config_hash"]: entry for entry in entries}
    if set(aggregate) != set(entry_by_hash):
        raise RuntimeError("stage summaries do not match config entries")
    hashes, matrix = score_matrix_from_summaries(summaries)
    leader_hash = min(
        aggregate, key=lambda digest: (aggregate[digest]["primary"], digest)
    )
    bootstrap = cluster_bootstrap_scores(
        matrix,
        hashes,
        n_bootstrap=args.n_bootstrap,
        seed=_bootstrap_seed(args),
        reference_key=leader_hash,
    )

    rs_comparison: dict[str, Any]
    rs_scores = rs_scores_for_cells(
        rs_summaries,
        budget=budget,
        suite_dir=rs_suite_dir,
        target_indices_per_test=rs_target_indices,
        rep_indices=rs_rep_indices,
    )
    if rs_scores is None:
        rs_comparison = {"available": False}
    else:
        rs_primary = rs_primary_for_cells(
            rs_scores,
            target_indices_per_test=rs_target_indices,
            rep_indices=rs_rep_indices,
        )
        rs_comparison = {
            "available": True,
            "budget": int(budget),
            "n_cells": len(rs_scores),
            "rs_primary": float(rs_primary),
            "rs_ratio_by_config": {
                digest: float(aggregate[digest]["primary"] / rs_primary)
                for digest in aggregate
            },
        }

    ranked: list[dict[str, Any]] = []
    for digest in hashes:
        metrics = dict(aggregate[digest])
        entry = entry_by_hash[digest]
        metrics["origin"] = entry["origin"]
        metrics["bootstrap"] = bootstrap["configs"][digest]
        metrics["paired_diff_vs_leader"] = bootstrap[
            "paired_differences_vs_reference"
        ][digest]
        ranked.append(metrics)
    ranked.sort(key=lambda item: (item["primary"], item["config_hash"]))

    return {
        "stage": stage_name,
        "created_at_utc": _now_utc(),
        "budget_target": int(budget),
        "device": args.device,
        "loss_spec": loss_spec.to_dict(),
        "n_configs": len(entries),
        "n_cells": len(cells),
        "n_runs": len(summaries),
        "total_evaluations": int(
            sum(int(summary["n_evaluations"]) for summary in summaries)
        ),
        "cells": [cell.to_dict() for cell in cells],
        "bootstrap": bootstrap,
        "rs_comparison": rs_comparison,
        "leader_hash": leader_hash,
        "configs": ranked,
    }


def _print_stage_table(summary: dict[str, Any]) -> None:
    rs_ratios = summary.get("rs_comparison", {}).get("rs_ratio_by_config", {})
    print(
        f"\nStage {summary['stage']} | budget {summary['budget_target']} | "
        f"configs {summary['n_configs']} | cells {summary['n_cells']} | "
        f"runs {summary['n_runs']} | evals {summary['total_evaluations']:,} "
        f"| device {summary['device']}"
    )
    print(
        f"{'rank':>4}  {'label':<48} {'primary':>9} {'ci_low':>9} "
        f"{'ci_high':>9} {'median':>9} {'worst_t':>9} {'rs_ratio':>8}  hash"
    )
    for rank, entry in enumerate(summary["configs"], start=1):
        boot = entry["bootstrap"]
        ratio = rs_ratios.get(entry["config_hash"])
        ratio_text = f"{ratio:8.3f}" if ratio is not None else f"{'n/a':>8}"
        print(
            f"{rank:>4}  {entry['config_label']:<48} "
            f"{entry['primary']:9.5f} {boot['ci_low']:9.5f} "
            f"{boot['ci_high']:9.5f} {entry['median_cells']:9.5f} "
            f"{entry['worst_test_mean']:9.5f} {ratio_text}  "
            f"{entry['config_hash']}"
        )


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _handle_smoke(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    holdout_dir: Path,
    tune_manifest: dict[str, Any],
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    checks: dict[str, Any] = {}

    # 1) Explicit loss spec matches the auraloss default constructor exactly.
    cpu_explicit = build_mrstft_loss(loss_spec, device="cpu")
    cpu_default = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=44100)
    test_audio_path = (
        tune_dir / "audio" / target_audio_filename(0, 0)
    )
    sample_audio = np.load(test_audio_path, allow_pickle=False)
    sample_tensor = (
        torch.from_numpy(np.ascontiguousarray(sample_audio, dtype=np.float32))
        .view(1, 1, -1)
    )
    scaled_tensor = sample_tensor * 0.7 + 0.001
    with torch.no_grad():
        explicit_value = float(
            cpu_explicit(sample_tensor, scaled_tensor).item()
        )
        default_value = float(
            cpu_default(sample_tensor, scaled_tensor).item()
        )
    checks["explicit_loss_equals_default_cpu"] = {
        "explicit": explicit_value,
        "default": default_value,
        "abs_diff": abs(explicit_value - default_value),
        "passed": explicit_value == default_value,
    }

    # 2) On-device L_sil matches target manifest diagnostics; self-loss is 0.
    device = args.device
    device_loss = build_mrstft_loss(loss_spec, device=device)
    device_ops = active_ops_by_test(tune_manifest)
    l_sil_records: list[dict[str, Any]] = []
    for test_idx in range(N_TESTS):
        target_idx = 0
        test_record = tune_manifest["tests"][test_idx]
        if "mr_stft_silence_to_target" not in test_record["targets"][target_idx]:
            raise ValueError("tune suite manifest missing MRSTFT diagnostics")
        audio = np.load(
            tune_dir / "audio" / target_audio_filename(test_idx, target_idx),
            allow_pickle=False,
        )
        tensor = (
            torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            .view(1, 1, -1)
            .to(device)
        )
        silence = torch.zeros_like(tensor)
        with torch.no_grad():
            silence_loss = float(device_loss(silence, tensor).item())
            self_loss = float(device_loss(tensor, tensor).item())
        expected = float(
            test_record["targets"][target_idx]["mr_stft_silence_to_target"]
        )
        l_sil_records.append(
            {
                "test_idx": test_idx,
                "target_idx": target_idx,
                "device_silence_loss": silence_loss,
                "manifest_silence_loss": expected,
                "abs_diff": abs(silence_loss - expected),
                "self_loss": self_loss,
            }
        )
    checks["silence_loss_matches_manifest"] = {
        "max_abs_diff": max(r["abs_diff"] for r in l_sil_records),
        "threshold": 1e-3,
        "passed": all(
            r["abs_diff"] <= 1e-3 and r["self_loss"] <= 1e-5
            for r in l_sil_records
        ),
        "records": l_sil_records,
    }

    # 3) CPU vs calibration-device parity on rendered candidate audio.
    parity_diffs: list[float] = []
    renderer = Synth()
    for test_idx in range(N_TESTS):
        ops = device_ops[test_idx]
        space = ParamSpace.for_operators(make_base_preset(), ops)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(args.master_seed), 555, test_idx])
        )
        for _ in range(3):
            preset = space.decode(rng.random(space.n_params))
            renderer.load_preset(preset)
            audio = np.ascontiguousarray(
                renderer.render(), dtype=np.float32
            )
            tensor = torch.from_numpy(audio).view(1, 1, -1)
            target_audio = np.load(
                tune_dir
                / "audio"
                / target_audio_filename(test_idx, test_idx % 2),
                allow_pickle=False,
            )
            target_tensor = torch.from_numpy(
                np.ascontiguousarray(target_audio, dtype=np.float32)
            ).view(1, 1, -1)
            with torch.no_grad():
                value_cpu = float(
                    cpu_explicit(tensor, target_tensor).item()
                )
                value_device = float(
                    device_loss(tensor.to(device), target_tensor.to(device)).item()
                )
            parity_diffs.append(abs(value_cpu - value_device))
    checks["cpu_device_loss_parity"] = {
        "device": device,
        "n_samples": len(parity_diffs),
        "max_abs_diff": max(parity_diffs),
        "threshold": 1e-3,
        "passed": max(parity_diffs) <= 1e-3,
    }

    # 4) Tiny end-to-end GA run through the worker runner.
    tiny_params = normalize_search_params(
        {**anchor_search_params(), "mu": 4, "lam": 4}
    )
    tiny_budget = 12
    tiny_config, tiny_expected = make_stage_ga_config(tiny_params, tiny_budget)
    if tiny_config.n_evaluations != tiny_expected:
        raise RuntimeError("tiny smoke config evaluation count mismatch")
    tiny_cells = [
        EvalCell(
            suite_name="smoke",
            suite_dir=str(tune_dir),
            test_idx=test_idx,
            target_idx=0,
            rep_idx=0,
            seed_entropy=seed_entropy_for_cell(
                int(args.master_seed), test_idx, 0, 0
            ),
        )
        for test_idx in range(N_TESTS)
    ]
    smoke_runs_dir = out_dir / "smoke" / "runs"
    smoke_jobs = make_ga_jobs(
        tiny_cells,
        [tiny_params],
        tiny_budget,
        device_ops,
        smoke_runs_dir,
        origins=["smoke"],
    )
    smoke_summaries = run_stage(
        smoke_jobs,
        workers=args.workers,
        device=device,
        loss_spec=loss_spec,
        resume=True,
        progress_every=0,
        progress_label="smoke",
    )
    tiny_records = []
    for summary in smoke_summaries:
        fitness, best_so_far = load_trace_from_summary(summary)
        tiny_records.append(
            {
                "run_id": summary["run_id"],
                "n_evaluations": summary["n_evaluations"],
                "trace_length": int(len(fitness)),
                "best_fitness": summary["best_fitness"],
                "normalized_best": summary["normalized_best_at_budget"],
            }
        )
    checks["tiny_ga_end_to_end"] = {
        "expected_evaluations": tiny_expected,
        "records": tiny_records,
        "passed": all(
            record["n_evaluations"] == tiny_expected
            and record["trace_length"] == tiny_expected
            and np.isfinite(record["normalized_best"])
            for record in tiny_records
        ),
    }

    passed = all(check["passed"] for check in checks.values())
    report = {
        "created_at_utc": _now_utc(),
        "device": device,
        "loss_spec": loss_spec.to_dict(),
        "passed": passed,
        "checks": checks,
    }
    write_json_atomic(out_dir / "smoke_report.json", report)
    if not passed:
        failed = [name for name, check in checks.items() if not check["passed"]]
        raise RuntimeError(f"smoke checks failed: {failed}")
    print(f"Smoke checks passed; report written to {out_dir / 'smoke_report.json'}")


def _handle_rs_baseline(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    holdout_dir: Path,
    tune_manifest: dict[str, Any],
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "rs_reference"
    runs_dir = stage_dir / "runs"
    tune_active = active_ops_by_test(tune_manifest)
    holdout_active = active_ops_by_test(holdout_manifest)
    tune_cells = build_cells(
        args.master_seed,
        tune_dir,
        RS_TUNE_TARGET_INDICES,
        RS_TUNE_REP_INDICES,
        suite_name="tune",
    )
    holdout_cells = build_cells(
        args.master_seed,
        holdout_dir,
        RS_HOLDOUT_TARGET_INDICES,
        RS_HOLDOUT_REP_INDICES,
        suite_name="holdout",
    )
    jobs = make_random_jobs(
        tune_cells, RS_BUDGET, tune_active, runs_dir
    ) + make_random_jobs(
        holdout_cells, RS_BUDGET, holdout_active, runs_dir
    )
    artifacts = {
        "cells.json": {
            "tune": [cell.to_dict() for cell in tune_cells],
            "holdout": [cell.to_dict() for cell in holdout_cells],
        },
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="rs_reference",
    )

    def primary_by_budget(
        suite_dir: Path,
        target_indices: tuple[int, ...],
        rep_indices: tuple[int, ...],
        budgets: tuple[int, ...],
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        for budget in budgets:
            scores = rs_scores_for_cells(
                summaries,
                budget=budget,
                suite_dir=suite_dir,
                target_indices_per_test=target_indices,
                rep_indices=rep_indices,
            )
            if scores is None:
                raise RuntimeError(
                    f"random baseline incomplete for budget {budget}"
                )
            values[str(budget)] = float(
                rs_primary_for_cells(
                    scores,
                    target_indices_per_test=target_indices,
                    rep_indices=rep_indices,
                )
            )
        return values

    summary = {
        "stage": "rs_baseline",
        "created_at_utc": _now_utc(),
        "budget_target": int(RS_BUDGET),
        "device": args.device,
        "loss_spec": loss_spec.to_dict(),
        "n_runs": len(summaries),
        "total_evaluations": int(
            sum(int(item["n_evaluations"]) for item in summaries)
        ),
        "tune": {
            "n_cells": len(tune_cells),
            "target_indices": list(RS_TUNE_TARGET_INDICES),
            "rep_indices": list(RS_TUNE_REP_INDICES),
            "primary_by_budget": primary_by_budget(
                tune_dir,
                RS_TUNE_TARGET_INDICES,
                RS_TUNE_REP_INDICES,
                (STAGE1_BUDGET, STAGE2_BUDGET, REFERENCE_BUDGET),
            ),
        },
        "holdout": {
            "n_cells": len(holdout_cells),
            "target_indices": list(RS_HOLDOUT_TARGET_INDICES),
            "rep_indices": list(RS_HOLDOUT_REP_INDICES),
            "primary_by_budget": primary_by_budget(
                holdout_dir,
                RS_HOLDOUT_TARGET_INDICES,
                RS_HOLDOUT_REP_INDICES,
                (REFERENCE_BUDGET,),
            ),
        },
    }
    write_json_atomic(stage_dir / "summary.json", summary)
    _update_manifest(
        out_dir,
        "rs_baseline",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
        },
    )
    print(
        f"RS baseline complete: {len(summaries)} runs, "
        f"{summary['total_evaluations']:,} evaluations"
    )
    print("  tune primary by budget:", summary["tune"]["primary_by_budget"])
    print("  holdout primary by budget:", summary["holdout"]["primary_by_budget"])


def _handle_stage1(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    tune_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "stage_1"
    runs_dir = stage_dir / "runs"
    entries = make_stage1_config_entries(int(args.master_seed))
    cells = build_cells(
        args.master_seed,
        tune_dir,
        STAGE1_TARGET_INDICES,
        STAGE1_REP_INDICES,
        suite_name="tune",
    )
    active = active_ops_by_test(tune_manifest)
    jobs = make_ga_jobs(
        cells,
        [entry["search_params"] for entry in entries],
        STAGE1_BUDGET,
        active,
        runs_dir,
        origins=[entry["origin"] for entry in entries],
    )
    artifacts = {
        "configs.json": {
            "stage": "stage_1",
            "budget_target": STAGE1_BUDGET,
            "grids": {name: list(values) for name, values in LEAN_GRIDS.items()},
            "lhs_samples": STAGE1_LHS_SAMPLES,
            "total_configs": STAGE1_TOTAL_CONFIGS,
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="stage_1",
    )
    rs_summaries = _load_optional_runs(out_dir / "rs_reference" / "runs")
    summary = _build_stage_summary(
        stage_name="stage_1",
        entries=entries,
        cells=cells,
        summaries=summaries,
        budget=STAGE1_BUDGET,
        rs_summaries=rs_summaries,
        rs_suite_dir=tune_dir,
        rs_target_indices=STAGE1_TARGET_INDICES,
        rs_rep_indices=STAGE1_REP_INDICES,
        args=args,
        loss_spec=loss_spec,
    )
    promoted = summary["configs"][:STAGE2_SURVIVOR_COUNT]
    summary["promoted_configs"] = [
        {
            "config_hash": entry["config_hash"],
            "search_params": entry["search_params"],
            "config_label": entry["config_label"],
            "origin": entry["origin"],
            "primary": entry["primary"],
        }
        for entry in promoted
    ]
    summary["promoted_hashes"] = [
        entry["config_hash"] for entry in promoted
    ]
    write_json_atomic(stage_dir / "summary.json", summary)
    _update_manifest(
        out_dir,
        "stage_1",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "budget_target": STAGE1_BUDGET,
            "n_configs": len(entries),
            "n_cells": len(cells),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "leader_hash": summary["leader_hash"],
            "promoted_hashes": summary["promoted_hashes"],
        },
    )
    _print_stage_table(summary)
    print(f"Promoted {len(promoted)} configs from Stage 1.")


def _handle_stage2(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    tune_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "stage_2"
    runs_dir = stage_dir / "runs"
    if args.configs_json is not None:
        entries = _extract_config_entries_from_json(Path(args.configs_json))
    else:
        stage1_summary_path = out_dir / "stage_1" / "summary.json"
        if not stage1_summary_path.is_file():
            raise FileNotFoundError(
                f"Stage 1 summary not found: {stage1_summary_path}; run stage1 "
                "first or pass --configs-json"
            )
        stage1_summary = _load_json(stage1_summary_path)
        promoted = stage1_summary.get("promoted_configs")
        if not isinstance(promoted, list) or not promoted:
            raise ValueError("Stage 1 summary has no promoted_configs")
        params = [item["search_params"] for item in promoted]
        entries = make_config_entries(
            params, ["stage1_promoted"] * len(params)
        )
    cells = build_cells(
        args.master_seed,
        tune_dir,
        STAGE2_TARGET_INDICES,
        STAGE2_REP_INDICES,
        suite_name="tune",
    )
    active = active_ops_by_test(tune_manifest)
    jobs = make_ga_jobs(
        cells,
        [entry["search_params"] for entry in entries],
        STAGE2_BUDGET,
        active,
        runs_dir,
        origins=[entry["origin"] for entry in entries],
    )
    artifacts = {
        "configs.json": {
            "stage": "stage_2",
            "budget_target": STAGE2_BUDGET,
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="stage_2",
    )
    rs_summaries = _load_optional_runs(out_dir / "rs_reference" / "runs")
    summary = _build_stage_summary(
        stage_name="stage_2",
        entries=entries,
        cells=cells,
        summaries=summaries,
        budget=STAGE2_BUDGET,
        rs_summaries=rs_summaries,
        rs_suite_dir=tune_dir,
        rs_target_indices=STAGE2_TARGET_INDICES,
        rs_rep_indices=STAGE2_REP_INDICES,
        args=args,
        loss_spec=loss_spec,
    )

    spearman_info: dict[str, Any] | None = None
    stage1_summary_path = out_dir / "stage_1" / "summary.json"
    if stage1_summary_path.is_file():
        stage1_summary = _load_json(stage1_summary_path)
        stage1_by_hash = {
            item["config_hash"]: float(item["primary"])
            for item in stage1_summary.get("configs", [])
        }
        shared = sorted(
            digest
            for digest in stage1_by_hash
            if any(
                entry["config_hash"] == digest for entry in summary["configs"]
            )
        )
        if len(shared) >= 2:
            stage2_by_hash = {
                item["config_hash"]: float(item["primary"])
                for item in summary["configs"]
            }
            value = spearman_rank_correlation(
                [stage1_by_hash[d] for d in shared],
                [stage2_by_hash[d] for d in shared],
            )
            spearman_info = {
                "n_shared": len(shared),
                "shared_hashes": shared,
                "spearman": (
                    None if np.isnan(value) else float(value)
                ),
            }
    summary["spearman_vs_stage1"] = spearman_info

    promoted = summary["configs"][:STAGE3_FINALIST_COUNT]
    summary["promoted_configs"] = [
        {
            "config_hash": entry["config_hash"],
            "search_params": entry["search_params"],
            "config_label": entry["config_label"],
            "origin": entry["origin"],
            "primary": entry["primary"],
        }
        for entry in promoted
    ]
    summary["promoted_hashes"] = [
        entry["config_hash"] for entry in promoted
    ]
    write_json_atomic(stage_dir / "summary.json", summary)
    _update_manifest(
        out_dir,
        "stage_2",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "budget_target": STAGE2_BUDGET,
            "n_configs": len(entries),
            "n_cells": len(cells),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "leader_hash": summary["leader_hash"],
            "promoted_hashes": summary["promoted_hashes"],
            "spearman_vs_stage1": spearman_info,
        },
    )
    _print_stage_table(summary)
    if spearman_info is not None:
        print(f"Stage 1 vs Stage 2 Spearman: {spearman_info['spearman']}")
    print(f"Promoted {len(promoted)} configs from Stage 2.")


def _handle_stage3(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    holdout_dir: Path,
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "stage_3"
    runs_dir = stage_dir / "runs"
    anchor_hash = config_hash(anchor_search_params())
    if args.configs_json is not None:
        entries = _extract_config_entries_from_json(Path(args.configs_json))
    else:
        stage2_summary_path = out_dir / "stage_2" / "summary.json"
        if not stage2_summary_path.is_file():
            raise FileNotFoundError(
                f"Stage 2 summary not found: {stage2_summary_path}; run stage2 "
                "first or pass --configs-json"
            )
        stage2_summary = _load_json(stage2_summary_path)
        promoted = stage2_summary.get("promoted_configs")
        if not isinstance(promoted, list) or not promoted:
            raise ValueError("Stage 2 summary has no promoted_configs")
        finalist_params = [
            item["search_params"]
            for item in promoted[:STAGE3_FINALIST_COUNT]
        ]
        entries, anchor_hash = make_stage3_config_entries(
            finalist_params, include_anchor=True
        )
    cells = build_cells(
        args.master_seed,
        holdout_dir,
        STAGE3_TARGET_INDICES,
        STAGE3_REP_INDICES,
        suite_name="holdout",
    )
    active = active_ops_by_test(holdout_manifest)
    jobs = make_ga_jobs(
        cells,
        [entry["search_params"] for entry in entries],
        REFERENCE_BUDGET,
        active,
        runs_dir,
        origins=[entry["origin"] for entry in entries],
    )
    artifacts = {
        "configs.json": {
            "stage": "stage_3",
            "budget_target": REFERENCE_BUDGET,
            "anchor_hash": anchor_hash,
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="stage_3",
    )
    rs_summaries = _load_optional_runs(out_dir / "rs_reference" / "runs")
    summary = _build_stage_summary(
        stage_name="stage_3",
        entries=entries,
        cells=cells,
        summaries=summaries,
        budget=REFERENCE_BUDGET,
        rs_summaries=rs_summaries,
        rs_suite_dir=holdout_dir,
        rs_target_indices=STAGE3_TARGET_INDICES,
        rs_rep_indices=STAGE3_REP_INDICES,
        args=args,
        loss_spec=loss_spec,
    )

    stage2_primary_by_hash: dict[str, float] = {}
    spearman_vs_stage2: dict[str, Any] | None = None
    stage2_summary_path = out_dir / "stage_2" / "summary.json"
    if stage2_summary_path.is_file():
        stage2_summary = _load_json(stage2_summary_path)
        stage2_primary_by_hash = {
            item["config_hash"]: float(item["primary"])
            for item in stage2_summary.get("configs", [])
        }
        shared = sorted(
            digest
            for digest in stage2_primary_by_hash
            if any(
                entry["config_hash"] == digest for entry in summary["configs"]
            )
        )
        if len(shared) >= 2:
            stage3_by_hash = {
                item["config_hash"]: float(item["primary"])
                for item in summary["configs"]
            }
            value = spearman_rank_correlation(
                [stage2_primary_by_hash[d] for d in shared],
                [stage3_by_hash[d] for d in shared],
            )
            spearman_vs_stage2 = {
                "n_shared": len(shared),
                "shared_hashes": shared,
                "spearman": None if np.isnan(value) else float(value),
            }

    winner = select_stage3_winner(
        summary["configs"],
        summary["bootstrap"],
        stage2_primary_by_hash,
        anchor_hash=anchor_hash,
    )
    selected_hash = winner["selected_config_hash"]
    selected_entry = next(
        entry
        for entry in summary["configs"]
        if entry["config_hash"] == selected_hash
    )
    recommendation = recommended_ga_config(
        selected_entry["search_params"],
        reference_budget=REFERENCE_BUDGET,
    )

    curves_by_hash = normalized_curves(summaries, CURVE_BUDGETS)
    holdout_rs_summaries = [
        item
        for item in rs_summaries
        if item.get("kind") == "random"
        and str(Path(str(item["suite_dir"])).resolve())
        == str(holdout_dir.resolve())
        and int(item["test_idx"]) in range(N_TESTS)
        and int(item["target_idx"]) in STAGE3_TARGET_INDICES
        and int(item["rep_idx"]) in STAGE3_REP_INDICES
    ]
    rs_curves: dict[str, list[float]] | None = None
    if len(holdout_rs_summaries) == len(cells):
        rs_curves = normalized_curves(
            holdout_rs_summaries,
            CURVE_BUDGETS,
            key_fn=lambda item: "random",
        )

    report = dict(summary)
    report.update(
        {
            "winner_rule": winner,
            "stage2_primary_by_hash": stage2_primary_by_hash,
            "spearman_vs_stage2": spearman_vs_stage2,
            "curves": {
                "budgets": list(CURVE_BUDGETS),
                "ga": curves_by_hash,
                "rs_holdout": rs_curves,
            },
            "recommended_ga_config": {
                "config_hash": selected_hash,
                "config_label": selected_entry["config_label"],
                "search_params": recommendation["search_params"],
                "n_gen": recommendation["n_gen"],
                "ga_config": recommendation["ga_config"],
                "n_evaluations": recommendation["n_evaluations"],
            },
        }
    )
    write_json_atomic(stage_dir / "summary.json", summary)
    write_json_atomic(out_dir / "calibration_report.json", report)
    _update_manifest(
        out_dir,
        "stage_3",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "report_path": str(out_dir / "calibration_report.json"),
            "budget_target": REFERENCE_BUDGET,
            "n_configs": len(entries),
            "n_cells": len(cells),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "winner_rule": winner,
            "recommended_ga_config": report["recommended_ga_config"],
        },
    )
    _print_stage_table(summary)
    print("\nWinner rule:", json.dumps(winner, indent=2))
    if winner["default_anchor_outperforms_finalists"]:
        print(
            "WARNING: the default anchor outperforms all tuned finalists on "
            "holdout at the reference budget."
        )
    print(
        "\nRecommended GAConfig:\n"
        + json.dumps(report["recommended_ga_config"], indent=2)
    )
    print(
        f"\nFull calibration report written to "
        f"{out_dir / 'calibration_report.json'}"
    )


def _handle_budget_check(
    args: argparse.Namespace,
    out_dir: Path,
    holdout_dir: Path,
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    source_report_path = Path(args.source_report).resolve()
    if not source_report_path.is_file():
        raise FileNotFoundError(
            f"source calibration report not found: {source_report_path}"
        )
    report = _load_json(source_report_path)
    winner_params = normalize_search_params(
        report["recommended_ga_config"]["search_params"]
    )
    winner_hash = config_hash(winner_params)
    if winner_hash != report["winner_rule"]["selected_config_hash"]:
        raise ValueError(
            "source report winner hash does not match its search params"
        )
    anchor_params = anchor_search_params()
    anchor_hash = config_hash(anchor_params)
    if anchor_hash != report["winner_rule"]["anchor_hash"]:
        raise ValueError(
            "current default anchor does not match source report anchor hash"
        )
    params_list = [winner_params]
    origins = ["winner"]
    if anchor_hash != winner_hash:
        params_list.append(anchor_params)
        origins.append("anchor")
    entries = make_config_entries(params_list, origins)

    max_budget = int(args.max_budget)
    if max_budget <= 0:
        raise ValueError("--max-budget must be positive")
    checkpoints = tuple(int(value) for value in args.checkpoints)
    if not checkpoints or any(value <= 0 for value in checkpoints):
        raise ValueError("--checkpoints must be positive integers")
    if tuple(sorted(set(checkpoints))) != checkpoints:
        raise ValueError("--checkpoints must be strictly increasing")
    if max(checkpoints) > max_budget:
        raise ValueError("--checkpoints cannot exceed --max-budget")
    target_indices = tuple(int(value) for value in args.target_indices)
    rep_index = int(args.rep_index)
    if rep_index < 0:
        raise ValueError("--rep-index must be non-negative")

    cells = build_cells(
        int(args.master_seed),
        holdout_dir,
        target_indices,
        (rep_index,),
        suite_name="budget_check_holdout",
    )
    active = active_ops_by_test(holdout_manifest)
    stage_dir = out_dir / "budget_check"
    runs_dir = stage_dir / "runs"
    ga_jobs = make_ga_jobs(
        cells,
        params_list,
        max_budget,
        active,
        runs_dir,
        origins=origins,
    )
    random_jobs = make_random_jobs(
        cells, max_budget, active, runs_dir
    )
    jobs = ga_jobs + random_jobs
    artifacts = {
        "configs.json": {
            "stage": "budget_check",
            "max_budget": max_budget,
            "checkpoints": list(checkpoints),
            "target_indices": list(target_indices),
            "rep_indices": [rep_index],
            "source_report": {
                "path": str(source_report_path),
                "sha256": file_sha256(source_report_path),
            },
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="budget_check",
    )

    ga_summaries = [
        summary for summary in summaries if summary["kind"] == "ga"
    ]
    rs_summaries = [
        summary for summary in summaries if summary["kind"] == "random"
    ]
    config_info: dict[str, Any] = {}
    for entry in entries:
        digest = entry["config_hash"]
        runs = [
            summary
            for summary in ga_summaries
            if summary["config_hash"] == digest
        ]
        if len(runs) != len(cells):
            raise RuntimeError(
                f"expected {len(cells)} runs for config {digest}, got {len(runs)}"
            )
        config_info[digest] = {
            **entry,
            "ga_config": runs[0]["ga_config"],
            "n_evaluations": int(runs[0]["n_evaluations"]),
            "n_runs": len(runs),
        }

    ga_curves = normalized_curves(ga_summaries, checkpoints)
    rs_curves = normalized_curves(
        rs_summaries, checkpoints, key_fn=lambda item: "random"
    )["random"]
    per_test: dict[str, Any] = {}
    for test_idx in range(N_TESTS):
        test_ga = [
            summary for summary in ga_summaries
            if int(summary["test_idx"]) == test_idx
        ]
        test_rs = [
            summary for summary in rs_summaries
            if int(summary["test_idx"]) == test_idx
        ]
        per_test[str(test_idx + 1)] = {
            "configs": normalized_curves(test_ga, checkpoints),
            "random": normalized_curves(
                test_rs, checkpoints, key_fn=lambda item: "random"
            )["random"],
        }

    score_by_budget = score_matrices_by_budget(summaries, checkpoints)
    bootstrap_seed = _bootstrap_seed(args)
    by_budget: dict[str, Any] = {}
    for budget in checkpoints:
        arm_keys, matrix = score_by_budget[budget]
        boot_vs_random = cluster_bootstrap_scores(
            matrix,
            arm_keys,
            n_bootstrap=args.n_bootstrap,
            seed=bootstrap_seed,
            reference_key="random",
        )
        boot_vs_winner = cluster_bootstrap_scores(
            matrix,
            arm_keys,
            n_bootstrap=args.n_bootstrap,
            seed=bootstrap_seed,
            reference_key=winner_hash,
        )
        rs_observed = boot_vs_random["configs"]["random"]["observed"]
        arms = {}
        for arm in arm_keys:
            stats = boot_vs_random["configs"][arm]
            arms[arm] = {
                "primary": stats["observed"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
                "ratio_vs_random": (
                    1.0 if arm == "random"
                    else stats["observed"] / rs_observed
                ),
            }
        by_budget[str(budget)] = {
            "arms": arms,
            "paired_diffs_vs_random": {
                arm: diff
                for arm, diff in boot_vs_random[
                    "paired_differences_vs_reference"
                ].items()
                if arm != "random"
            },
            "paired_diffs_vs_winner": {
                arm: diff
                for arm, diff in boot_vs_winner[
                    "paired_differences_vs_reference"
                ].items()
                if arm != winner_hash
            },
        }

    summary = {
        "stage": "budget_check",
        "created_at_utc": _now_utc(),
        "device": args.device,
        "loss_spec": loss_spec.to_dict(),
        "source_report": {
            "path": str(source_report_path),
            "sha256": file_sha256(source_report_path),
        },
        "holdout_suite": {
            "path": str(holdout_dir),
            "manifest_sha256": file_sha256(holdout_dir / "manifest.json"),
        },
        "max_budget": max_budget,
        "checkpoints": list(checkpoints),
        "target_indices": list(target_indices),
        "rep_indices": [rep_index],
        "n_tests": N_TESTS,
        "n_cells": len(cells),
        "n_runs": len(summaries),
        "total_evaluations": int(
            sum(int(item["n_evaluations"]) for item in summaries)
        ),
        "bootstrap_seed": bootstrap_seed,
        "configs": config_info,
        "curves": {
            "budgets": list(checkpoints),
            "configs": ga_curves,
            "random": rs_curves,
            "per_test": per_test,
        },
        "by_budget": by_budget,
    }
    write_json_atomic(stage_dir / "summary.json", summary)
    _update_manifest(
        out_dir,
        "budget_check",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "max_budget": max_budget,
            "checkpoints": list(checkpoints),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "source_report": summary["source_report"],
        },
    )

    print(
        f"\nBudget check | max budget {max_budget} | cells {len(cells)} | "
        f"runs {len(summaries)} | evals {summary['total_evaluations']:,} | "
        f"device {args.device}"
    )
    print(
        f"{'budget':>8}  {'winner':>9} {'win_lo':>8} {'win_hi':>8} "
        f"{'rs':>9} {'win/RS':>7} {'anchor':>9} {'anc/RS':>7} "
        f"{'anc-win':>9} {'diff_lo':>8} {'diff_hi':>8}"
    )
    for budget in checkpoints:
        entry = by_budget[str(budget)]
        arms = entry["arms"]
        winner = arms[winner_hash]
        anchor = arms.get(anchor_hash)
        rs = arms["random"]
        anchor_diff = entry["paired_diffs_vs_winner"].get(anchor_hash)
        anchor_primary = (
            f"{anchor['primary']:9.5f}" if anchor else f"{'n/a':>9}"
        )
        anchor_ratio = (
            f"{anchor['ratio_vs_random']:7.3f}" if anchor else f"{'n/a':>7}"
        )
        diff_value = (
            f"{anchor_diff['difference_observed']:9.5f}"
            if anchor_diff else f"{'n/a':>9}"
        )
        diff_lo = (
            f"{anchor_diff['ci_low']:8.5f}" if anchor_diff else f"{'n/a':>8}"
        )
        diff_hi = (
            f"{anchor_diff['ci_high']:8.5f}"
            if anchor_diff else f"{'n/a':>8}"
        )
        print(
            f"{budget:>8}  {winner['primary']:9.5f} "
            f"{winner['ci_low']:8.5f} {winner['ci_high']:8.5f} "
            f"{rs['primary']:9.5f} {winner['ratio_vs_random']:7.3f} "
            f"{anchor_primary} {anchor_ratio} {diff_value} {diff_lo} "
            f"{diff_hi}"
        )
    print(
        "\nNote: anc-win is anchor minus winner (negative means anchor "
        "has lower normalized loss than the winner)."
    )
    print(f"Summary written to {stage_dir / 'summary.json'}")


def _handle_short_screen(
    args: argparse.Namespace,
    out_dir: Path,
    tune_dir: Path,
    tune_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "short_screen"
    runs_dir = stage_dir / "runs"
    entries = make_short_calibration_config_entries()
    cells = build_cells(
        int(args.master_seed),
        tune_dir,
        SHORT_SCREEN_TARGET_INDICES,
        SHORT_SCREEN_REP_INDICES,
        suite_name="short_tune",
    )
    active = active_ops_by_test(tune_manifest)
    jobs = make_ga_jobs(
        cells,
        [entry["search_params"] for entry in entries],
        SHORT_SCREEN_BUDGET,
        active,
        runs_dir,
        origins=[entry["origin"] for entry in entries],
    )
    artifacts = {
        "configs.json": {
            "stage": "short_screen",
            "budget_target": SHORT_SCREEN_BUDGET,
            "sbx_gene_probabilities": list(SHORT_SBX_GENE_PROBABILITIES),
            "sbx_etas": list(SHORT_SBX_ETAS),
            "mutation_etas": list(SHORT_MUTATION_ETAS),
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="short_screen",
    )
    summary = _build_stage_summary(
        stage_name="short_screen",
        entries=entries,
        cells=cells,
        summaries=summaries,
        budget=SHORT_SCREEN_BUDGET,
        rs_summaries=[],
        rs_suite_dir=tune_dir,
        rs_target_indices=SHORT_SCREEN_TARGET_INDICES,
        rs_rep_indices=SHORT_SCREEN_REP_INDICES,
        args=args,
        loss_spec=loss_spec,
    )
    promoted = summary["configs"][:SHORT_CONFIRM_TOP_N]
    summary["promoted_configs"] = [
        {
            "config_hash": entry["config_hash"],
            "search_params": entry["search_params"],
            "config_label": entry["config_label"],
            "origin": entry["origin"],
            "primary": entry["primary"],
        }
        for entry in promoted
    ]
    summary["promoted_hashes"] = [
        entry["config_hash"] for entry in promoted
    ]
    write_json_atomic(stage_dir / "summary.json", summary)
    _update_manifest(
        out_dir,
        "short_screen",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "budget_target": SHORT_SCREEN_BUDGET,
            "n_configs": len(entries),
            "n_cells": len(cells),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "leader_hash": summary["leader_hash"],
            "promoted_hashes": summary["promoted_hashes"],
        },
    )
    _print_stage_table(summary)
    print(f"Promoted {len(promoted)} configs to short confirmation.")


def _handle_short_confirm(
    args: argparse.Namespace,
    out_dir: Path,
    holdout_dir: Path,
    holdout_manifest: dict[str, Any],
    loss_spec: MRSTFTLossSpec,
) -> None:
    stage_dir = out_dir / "short_confirm"
    runs_dir = stage_dir / "runs"
    screen_summary_path = out_dir / "short_screen" / "summary.json"
    if not screen_summary_path.is_file():
        raise FileNotFoundError(
            f"short screening summary not found: {screen_summary_path}; "
            "run short-screen first"
        )
    screen_summary = _load_json(screen_summary_path)
    promoted = screen_summary.get("promoted_configs")
    if not isinstance(promoted, list) or not promoted:
        raise ValueError("short screening summary has no promoted_configs")
    anchor_params = anchor_search_params()
    anchor_hash = config_hash(anchor_params)
    params_list: list[dict[str, Any]] = []
    origins: list[str] = []
    seen: set[str] = set()
    for item in promoted[:SHORT_CONFIRM_TOP_N]:
        params = normalize_search_params(item["search_params"])
        digest = config_hash(params)
        if digest in seen:
            continue
        seen.add(digest)
        params_list.append(params)
        origins.append("short_screen_top")
    if anchor_hash not in seen:
        params_list.append(anchor_params)
        origins.append("anchor")
    entries = make_config_entries(params_list, origins)

    cells = build_cells(
        int(args.master_seed),
        holdout_dir,
        SHORT_CONFIRM_TARGET_INDICES,
        SHORT_CONFIRM_REP_INDICES,
        suite_name="short_holdout",
    )
    active = active_ops_by_test(holdout_manifest)
    jobs = make_ga_jobs(
        cells,
        [entry["search_params"] for entry in entries],
        REFERENCE_BUDGET,
        active,
        runs_dir,
        origins=[entry["origin"] for entry in entries],
    )
    artifacts = {
        "configs.json": {
            "stage": "short_confirm",
            "budget_target": REFERENCE_BUDGET,
            "anchor_hash": anchor_hash,
            "screening_summary": {
                "path": str(screen_summary_path),
                "sha256": file_sha256(screen_summary_path),
            },
            "configs": entries,
        },
        "cells.json": {"cells": [cell.to_dict() for cell in cells]},
        "jobs.json": {"jobs": jobs},
    }
    _prepare_stage_dir(stage_dir, artifacts, args.resume)
    summaries = run_stage(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="short_confirm",
    )
    summary = _build_stage_summary(
        stage_name="short_confirm",
        entries=entries,
        cells=cells,
        summaries=summaries,
        budget=REFERENCE_BUDGET,
        rs_summaries=[],
        rs_suite_dir=holdout_dir,
        rs_target_indices=SHORT_CONFIRM_TARGET_INDICES,
        rs_rep_indices=SHORT_CONFIRM_REP_INDICES,
        args=args,
        loss_spec=loss_spec,
    )
    hashes, matrix = score_matrix_from_summaries(summaries)
    bootstrap_vs_anchor = cluster_bootstrap_scores(
        matrix,
        hashes,
        n_bootstrap=args.n_bootstrap,
        seed=_bootstrap_seed(args),
        reference_key=anchor_hash,
    )
    winner = select_short_calibration_winner(
        summary["configs"],
        bootstrap_vs_anchor,
        anchor_hash=anchor_hash,
    )
    selected_hash = winner["selected_config_hash"]
    selected_entry = next(
        entry
        for entry in summary["configs"]
        if entry["config_hash"] == selected_hash
    )
    recommendation = recommended_ga_config(
        selected_entry["search_params"],
        reference_budget=REFERENCE_BUDGET,
    )
    report = dict(summary)
    report.update(
        {
            "calibration_plan": "short_calibration_v1",
            "screening_summary": {
                "path": str(screen_summary_path),
                "sha256": file_sha256(screen_summary_path),
                "leader_hash": screen_summary.get("leader_hash"),
                "promoted_hashes": screen_summary.get("promoted_hashes"),
            },
            "winner_rule": winner,
            "holdout_bootstrap_vs_anchor": bootstrap_vs_anchor,
            "recommended_ga_config": {
                "config_hash": selected_hash,
                "config_label": selected_entry["config_label"],
                "search_params": recommendation["search_params"],
                "n_gen": recommendation["n_gen"],
                "ga_config": recommendation["ga_config"],
                "n_evaluations": recommendation["n_evaluations"],
            },
        }
    )
    write_json_atomic(stage_dir / "summary.json", summary)
    write_json_atomic(out_dir / "calibration_report.json", report)
    _update_manifest(
        out_dir,
        "short_confirm",
        {
            "completed_at_utc": _now_utc(),
            "summary_path": str(stage_dir / "summary.json"),
            "report_path": str(out_dir / "calibration_report.json"),
            "budget_target": REFERENCE_BUDGET,
            "n_configs": len(entries),
            "n_cells": len(cells),
            "n_runs": len(summaries),
            "total_evaluations": summary["total_evaluations"],
            "winner_rule": winner,
            "recommended_ga_config": report["recommended_ga_config"],
        },
    )
    _print_stage_table(summary)
    print("\nShort-calibration winner rule:")
    print(json.dumps(winner, indent=2))
    print(
        "\nRecommended GAConfig:\n"
        + json.dumps(report["recommended_ga_config"], indent=2)
    )
    print(
        f"\nShort calibration report written to "
        f"{out_dir / 'calibration_report.json'}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_int_tuple(text: str) -> tuple[int, ...]:
    try:
        values = tuple(
            int(part.strip()) for part in text.split(",") if part.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated integers"
        ) from exc
    if not values:
        raise argparse.ArgumentTypeError(
            "expected a non-empty comma-separated list of integers"
        )
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Lean GASearch calibration plan on the reserved pilot "
            "target suites (tune seed 300, holdout seed 666)."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Fresh calibration campaign directory (shared by all commands).",
    )
    common.add_argument(
        "--tune-suite",
        type=Path,
        default=Path("results/targets_pilot_seed300"),
        help="Tuning target suite directory (default: results/targets_pilot_seed300).",
    )
    common.add_argument(
        "--holdout-suite",
        type=Path,
        default=Path("results/targets_pilot_seed666"),
        help="Holdout target suite directory (default: results/targets_pilot_seed666).",
    )
    common.add_argument(
        "--master-seed",
        type=int,
        default=20261226,
        help="Master calibration seed (default: 20261226).",
    )
    common.add_argument(
        "--device",
        choices=("mps", "cpu"),
        default="mps",
        help="Evaluation device shared by all runs in the campaign (default: mps).",
    )
    common.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Worker processes for run execution (default: 8).",
    )

    stage_common = argparse.ArgumentParser(add_help=False)
    stage_common.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified completed runs and matching stage artifacts.",
    )
    stage_common.add_argument(
        "--progress-every",
        type=int,
        default=16,
        help="Print progress every N completed runs (0 disables progress).",
    )

    subparsers.add_parser(
        "smoke",
        parents=[common],
        help="Run loss/parity checks and a tiny end-to-end GA smoke test.",
    )

    subparsers.add_parser(
        "rs-baseline",
        parents=[common, stage_common],
        help="Run the uniform random-search baseline on reference cells.",
    )

    stage1 = subparsers.add_parser(
        "stage1",
        parents=[common, stage_common],
        help="Stage 1: joint LHS screen (16 configs, 16 cells, budget 4000).",
    )
    stage1.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    stage1.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )

    stage2 = subparsers.add_parser(
        "stage2",
        parents=[common, stage_common],
        help="Stage 2: survivor screen (top 8, 20 cells, budget 8000).",
    )
    stage2.add_argument(
        "--configs-json",
        type=Path,
        default=None,
        help="Optional explicit config list JSON overriding Stage 1 survivors.",
    )
    stage2.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    stage2.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )

    stage3 = subparsers.add_parser(
        "stage3",
        parents=[common, stage_common],
        help="Stage 3: holdout confirmation (top 2 + default anchor, budget 20100).",
    )
    stage3.add_argument(
        "--configs-json",
        type=Path,
        default=None,
        help="Optional explicit config list JSON overriding Stage 2 finalists.",
    )
    stage3.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    stage3.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )

    short_screen = subparsers.add_parser(
        "short-screen",
        parents=[common, stage_common],
        help=(
            "Run the focused short-calibration screening stage "
            f"(18 configs, {len(SHORT_SCREEN_TARGET_INDICES) * N_TESTS} cells, "
            f"budget {SHORT_SCREEN_BUDGET})."
        ),
    )
    short_screen.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    short_screen.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )
    short_confirm = subparsers.add_parser(
        "short-confirm",
        parents=[common, stage_common],
        help=(
            "Run the focused short-calibration holdout confirmation "
            f"(top {SHORT_CONFIRM_TOP_N} + anchor, budget {REFERENCE_BUDGET})."
        ),
    )
    short_confirm.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    short_confirm.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )
    budget_check = subparsers.add_parser(
        "budget-check",
        parents=[common, stage_common],
        help=(
            "Run winner + default anchor + uniform RS to a larger max budget "
            "and report curves at exact checkpoints."
        ),
    )
    budget_check.add_argument(
        "--source-report",
        type=Path,
        required=True,
        help="Calibration report JSON providing the winner and anchor hashes.",
    )
    budget_check.add_argument(
        "--max-budget",
        type=int,
        default=BUDGET_CHECK_MAX_BUDGET,
        help=f"Maximum evaluations per run (default: {BUDGET_CHECK_MAX_BUDGET}).",
    )
    budget_check.add_argument(
        "--checkpoints",
        type=_parse_int_tuple,
        default=BUDGET_CHECK_CHECKPOINTS,
        help=(
            "Comma-separated strictly increasing budgets to score "
            f"(default: {','.join(str(v) for v in BUDGET_CHECK_CHECKPOINTS)})."
        ),
    )
    budget_check.add_argument(
        "--target-indices",
        type=_parse_int_tuple,
        default=BUDGET_CHECK_TARGET_INDICES,
        help=(
            "Comma-separated target indices per test "
            f"(default: {','.join(str(v) for v in BUDGET_CHECK_TARGET_INDICES)})."
        ),
    )
    budget_check.add_argument(
        "--rep-index",
        type=int,
        default=BUDGET_CHECK_REP_INDEX,
        help=f"Replicate seed index (default: {BUDGET_CHECK_REP_INDEX}).",
    )
    budget_check.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    budget_check.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: master_seed + 9001).",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _validate_args(args)
        out_dir = Path(args.out_dir).resolve()
        loss_spec = MRSTFTLossSpec()
        (
            tune_dir,
            holdout_dir,
            tune_manifest,
            holdout_manifest,
        ) = _load_and_validate_suites(args)
        ensure_manifest(
            args,
            out_dir,
            tune_dir,
            holdout_dir,
            tune_manifest,
            holdout_manifest,
            loss_spec,
        )
        if args.command == "smoke":
            _handle_smoke(
                args,
                out_dir,
                tune_dir,
                holdout_dir,
                tune_manifest,
                holdout_manifest,
                loss_spec,
            )
        elif args.command == "rs-baseline":
            _handle_rs_baseline(
                args,
                out_dir,
                tune_dir,
                holdout_dir,
                tune_manifest,
                holdout_manifest,
                loss_spec,
            )
        elif args.command == "stage1":
            _handle_stage1(
                args,
                out_dir,
                tune_dir,
                tune_manifest,
                loss_spec,
            )
        elif args.command == "stage2":
            _handle_stage2(
                args,
                out_dir,
                tune_dir,
                tune_manifest,
                loss_spec,
            )
        elif args.command == "stage3":
            _handle_stage3(
                args,
                out_dir,
                tune_dir,
                holdout_dir,
                holdout_manifest,
                loss_spec,
            )
        elif args.command == "short-screen":
            _handle_short_screen(
                args,
                out_dir,
                tune_dir,
                tune_manifest,
                loss_spec,
            )
        elif args.command == "short-confirm":
            _handle_short_confirm(
                args,
                out_dir,
                holdout_dir,
                holdout_manifest,
                loss_spec,
            )
        elif args.command == "budget-check":
            _handle_budget_check(
                args,
                out_dir,
                holdout_dir,
                holdout_manifest,
                loss_spec,
            )
        else:
            raise ValueError(f"unknown command: {args.command}")
    except (
        ValueError,
        FileExistsError,
        FileNotFoundError,
        KeyError,
        json.JSONDecodeError,
        RuntimeError,
        TypeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
