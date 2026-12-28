"""GA calibration utilities for the Lean calibration plan.

This module provides pure configuration, stage-design, aggregation, and
bootstrap-statistics helpers plus a process-pooled stage runner matching the
worker-context pattern in ``lib.target_gen``. Search hyperparameters are
stored without ``n_gen`` (``search_params``); ``n_gen`` is derived per stage
from a fixed target evaluation budget so configs are compared at identical
evaluation counts, and all scoring reads the per-evaluation trace logged by
``lib.evaluator.BestSoFarLogger``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from lib.evaluator import (
    BestSoFarLogger,
    MRSTFTLossSpec,
    TargetEvaluator,
    build_mrstft_loss,
    validate_trace_arrays,
)
from lib.ga_search import GAConfig, GASearch
from lib.synth import Synth

# ---------------------------------------------------------------------------
# Lean calibration plan constants
# ---------------------------------------------------------------------------

N_TESTS = 4
FIXED_SBX_GENE_PROBABILITY = 0.5

SEARCH_PARAM_NAMES = (
    "mu",
    "lam",
    "tournament_size",
    "sbx_gene_probability",
    "sbx_eta",
    "mutation_eta",
)
LHS_PARAM_NAMES = (
    "mu",
    "lam",
    "tournament_size",
    "sbx_eta",
    "mutation_eta",
)

LEAN_GRIDS: dict[str, tuple[Any, ...]] = {
    "mu": (50, 100, 200),
    "lam": (50, 100, 200, 400),
    "tournament_size": (2, 3, 4, 6),
    "sbx_eta": (1.0, 2.0, 5.0, 10.0),
    "mutation_eta": (5.0, 10.0, 20.0, 50.0),
}

STAGE1_BUDGET = 4_000
STAGE2_BUDGET = 8_000
REFERENCE_BUDGET = 20_100

STAGE1_LHS_SAMPLES = 15
STAGE1_TOTAL_CONFIGS = 16
STAGE2_SURVIVOR_COUNT = 8
STAGE3_FINALIST_COUNT = 2

STAGE1_TARGET_INDICES = (0, 1, 2, 3)
STAGE2_TARGET_INDICES = (0, 1, 2, 3, 4)
STAGE3_TARGET_INDICES = (0, 1, 2, 3)

STAGE1_REP_INDICES = (0,)
STAGE2_REP_INDICES = (0,)
STAGE3_REP_INDICES = (2,)

# Short calibration plan: focused 3-D grid around the inherited anchor.
SHORT_FIXED_MU = 100
SHORT_FIXED_LAM = 50
SHORT_FIXED_TOURNAMENT_SIZE = 4
SHORT_SBX_GENE_PROBABILITIES = (0.5, 1.0)
SHORT_SBX_ETAS = (1.0, 2.0, 5.0)
SHORT_MUTATION_ETAS = (5.0, 10.0, 20.0)
SHORT_SCREEN_BUDGET = 4_000
SHORT_SCREEN_TARGET_INDICES = (0, 1)
SHORT_SCREEN_REP_INDICES = (0,)
SHORT_CONFIRM_TOP_N = 2
SHORT_CONFIRM_TARGET_INDICES = (0, 1, 2, 3)
SHORT_CONFIRM_REP_INDICES = (0,)

RS_BUDGET = REFERENCE_BUDGET
RS_TUNE_TARGET_INDICES = (0, 1, 2, 3, 4)
RS_TUNE_REP_INDICES = (0,)
RS_HOLDOUT_TARGET_INDICES = (0, 1, 2, 3)
RS_HOLDOUT_REP_INDICES = (2,)

CURVE_BUDGETS = (2_000, 5_000, 10_000, 15_000, 20_100)
RESERVED_NON_MAIN_TARGET_SEEDS = (300, 666, 700, 999)

BUDGET_CHECK_MAX_BUDGET = 40_000
BUDGET_CHECK_CHECKPOINTS = (2_500, 5_000, 10_000, 20_000, 30_000, 40_000)
BUDGET_CHECK_TARGET_INDICES = (0, 1, 2, 3)
BUDGET_CHECK_REP_INDEX = 3

_LHS_STREAM_TAG = 1_000_003
_LHS_MAX_ATTEMPTS = 1000
_AUDIO_STEM = "test_{test_number:02d}_target_{target_index:02d}"


def plan_constants() -> dict[str, Any]:
    """Return JSON-serializable constants defining the Lean calibration plan."""
    return {
        "n_tests": N_TESTS,
        "fixed_sbx_gene_probability": FIXED_SBX_GENE_PROBABILITY,
        "grids": {
            name: list(values) for name, values in LEAN_GRIDS.items()
        },
        "short_calibration": {
            "fixed_mu": SHORT_FIXED_MU,
            "fixed_lam": SHORT_FIXED_LAM,
            "fixed_tournament_size": SHORT_FIXED_TOURNAMENT_SIZE,
            "sbx_gene_probabilities": list(SHORT_SBX_GENE_PROBABILITIES),
            "sbx_etas": list(SHORT_SBX_ETAS),
            "mutation_etas": list(SHORT_MUTATION_ETAS),
            "screen_budget": SHORT_SCREEN_BUDGET,
            "screen_target_indices": list(SHORT_SCREEN_TARGET_INDICES),
            "screen_rep_indices": list(SHORT_SCREEN_REP_INDICES),
            "confirm_top_n": SHORT_CONFIRM_TOP_N,
            "confirm_budget": REFERENCE_BUDGET,
            "confirm_target_indices": list(SHORT_CONFIRM_TARGET_INDICES),
            "confirm_rep_indices": list(SHORT_CONFIRM_REP_INDICES),
        },
        "stage1_budget": STAGE1_BUDGET,
        "stage2_budget": STAGE2_BUDGET,
        "reference_budget": REFERENCE_BUDGET,
        "stage1_lhs_samples": STAGE1_LHS_SAMPLES,
        "stage1_total_configs": STAGE1_TOTAL_CONFIGS,
        "stage2_survivor_count": STAGE2_SURVIVOR_COUNT,
        "stage3_finalist_count": STAGE3_FINALIST_COUNT,
        "stage1_target_indices": list(STAGE1_TARGET_INDICES),
        "stage2_target_indices": list(STAGE2_TARGET_INDICES),
        "stage3_target_indices": list(STAGE3_TARGET_INDICES),
        "stage1_rep_indices": list(STAGE1_REP_INDICES),
        "stage2_rep_indices": list(STAGE2_REP_INDICES),
        "stage3_rep_indices": list(STAGE3_REP_INDICES),
        "rs_budget": RS_BUDGET,
        "rs_tune_target_indices": list(RS_TUNE_TARGET_INDICES),
        "rs_tune_rep_indices": list(RS_TUNE_REP_INDICES),
        "rs_holdout_target_indices": list(RS_HOLDOUT_TARGET_INDICES),
        "rs_holdout_rep_indices": list(RS_HOLDOUT_REP_INDICES),
        "curve_budgets": list(CURVE_BUDGETS),
        "reserved_non_main_target_seeds": list(RESERVED_NON_MAIN_TARGET_SEEDS),
    }


# ---------------------------------------------------------------------------
# Search-parameter identity and budget handling
# ---------------------------------------------------------------------------


def normalize_search_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize non-``n_gen`` GAConfig fields."""
    if not isinstance(params, Mapping):
        raise TypeError("search params must be a mapping")
    unknown = set(params) - set(SEARCH_PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown search parameter(s): {sorted(unknown)}; "
            "n_gen is derived per stage from the evaluation budget"
        )
    missing = set(LHS_PARAM_NAMES) - set(params)
    if missing:
        raise ValueError(f"missing search parameter(s): {sorted(missing)}")
    normalized = {
        "mu": int(params["mu"]),
        "lam": int(params["lam"]),
        "tournament_size": int(params["tournament_size"]),
        "sbx_gene_probability": float(
            params.get(
                "sbx_gene_probability",
                FIXED_SBX_GENE_PROBABILITY,
            )
        ),
        "sbx_eta": float(params["sbx_eta"]),
        "mutation_eta": float(params["mutation_eta"]),
    }
    # Validate all GAConfig constraints that do not depend on the test's genes.
    GAConfig(
        mu=normalized["mu"],
        lam=normalized["lam"],
        n_gen=1,
        tournament_size=normalized["tournament_size"],
        sbx_gene_probability=normalized["sbx_gene_probability"],
        sbx_eta=normalized["sbx_eta"],
        mutation_eta=normalized["mutation_eta"],
    ).validate(1)
    return normalized


def search_params_from_config(config: GAConfig) -> dict[str, Any]:
    return {
        name: getattr(config, name)
        for name in SEARCH_PARAM_NAMES
    }


def anchor_search_params() -> dict[str, Any]:
    """Return the non-``n_gen`` fields of the current default GAConfig."""
    return normalize_search_params(
        search_params_from_config(GAConfig())
    )


def hyper_key(params: Mapping[str, Any]) -> tuple[Any, ...]:
    normalized = normalize_search_params(params)
    return tuple(normalized[name] for name in SEARCH_PARAM_NAMES)


def config_hash(params: Mapping[str, Any]) -> str:
    normalized = normalize_search_params(params)
    payload = json.dumps(
        normalized, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def format_search_params(params: Mapping[str, Any]) -> str:
    p = normalize_search_params(params)
    return (
        f"mu{p['mu']}_lam{p['lam']}_ts{p['tournament_size']}"
        f"_g{p['sbx_gene_probability']:g}"
        f"_sbx{p['sbx_eta']:g}_mut{p['mutation_eta']:g}"
    )


def stage_n_gen(mu: int, lam: int, budget_target: int) -> int:
    """Smallest positive generation count reaching ``budget_target`` evals."""
    if (
        isinstance(budget_target, bool)
        or not isinstance(budget_target, (int, np.integer))
        or int(budget_target) <= 0
    ):
        raise ValueError("budget_target must be a positive integer")
    if int(mu) <= 0 or int(lam) <= 0:
        raise ValueError("mu and lam must be positive")
    return max(1, int(math.ceil((int(budget_target) - int(mu)) / int(lam))))


def make_stage_ga_config(
    params: Mapping[str, Any],
    budget_target: int,
) -> tuple[GAConfig, int]:
    """Build a stage GAConfig whose evaluation count is >= ``budget_target``."""
    p = normalize_search_params(params)
    n_gen = stage_n_gen(p["mu"], p["lam"], budget_target)
    config = GAConfig(
        mu=p["mu"],
        lam=p["lam"],
        n_gen=n_gen,
        tournament_size=p["tournament_size"],
        sbx_gene_probability=p["sbx_gene_probability"],
        sbx_eta=p["sbx_eta"],
        mutation_eta=p["mutation_eta"],
    )
    config.validate(1)
    n_evaluations = config.n_evaluations
    if n_evaluations < int(budget_target):
        raise RuntimeError(
            f"stage config has {n_evaluations} evaluations, below target "
            f"{budget_target}"
        )
    return config, int(n_evaluations)


def best_at_budget(best_so_far: np.ndarray, budget: int) -> float:
    """Return best-so-far fitness after exactly ``budget`` evaluations."""
    arr = np.asarray(best_so_far, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("best_so_far must be a non-empty 1-D array")
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, np.integer))
        or int(budget) <= 0
    ):
        raise ValueError("budget must be a positive integer")
    b = int(budget)
    if b > arr.size:
        raise ValueError(
            f"trace has {arr.size} evaluations, cannot read budget {b}"
        )
    return float(arr[b - 1])


# ---------------------------------------------------------------------------
# Deterministic cells and LHS configuration sampling
# ---------------------------------------------------------------------------


def seed_entropy_for_cell(
    master_seed: int,
    test_idx: int,
    target_idx: int,
    rep_idx: int,
) -> tuple[int, int, int, int]:
    values = (master_seed, test_idx, target_idx, rep_idx)
    out: list[int] = []
    for name, value in zip(
        ("master_seed", "test_idx", "target_idx", "rep_idx"), values
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or int(value) < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer")
        out.append(int(value))
    return tuple(out)  # type: ignore[return-value]


def rng_for_entropy(entropy: Sequence[int]) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([int(value) for value in entropy])
    )


def target_audio_filename(test_idx: int, target_idx: int) -> str:
    if not 0 <= int(test_idx) < N_TESTS:
        raise ValueError(f"test_idx must be in [0, {N_TESTS - 1}]")
    if int(target_idx) < 0:
        raise ValueError("target_idx must be non-negative")
    return (
        _AUDIO_STEM.format(
            test_number=int(test_idx) + 1,
            target_index=int(target_idx),
        )
        + ".npy"
    )


@dataclass(frozen=True)
class EvalCell:
    """One paired (target, replicate) evaluation cell."""

    suite_name: str
    suite_dir: str
    test_idx: int
    target_idx: int
    rep_idx: int
    seed_entropy: tuple[int, int, int, int]

    @property
    def run_suffix(self) -> str:
        return (
            f"test{self.test_idx + 1:02d}__target{self.target_idx:02d}"
            f"__rep{self.rep_idx}"
        )

    def audio_path(self) -> Path:
        return (
            Path(self.suite_dir)
            / "audio"
            / target_audio_filename(self.test_idx, self.target_idx)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "suite_dir": self.suite_dir,
            "test_idx": self.test_idx,
            "target_idx": self.target_idx,
            "rep_idx": self.rep_idx,
            "seed_entropy": list(self.seed_entropy),
        }


def build_cells(
    master_seed: int,
    suite_dir: str | os.PathLike[str],
    target_indices_per_test: Sequence[int],
    rep_indices: Sequence[int],
    *,
    suite_name: str = "",
) -> list[EvalCell]:
    """Build deterministic cells ordered by rep, test, then target index."""
    indices = [int(value) for value in target_indices_per_test]
    if not indices:
        raise ValueError("target_indices_per_test must not be empty")
    if len(set(indices)) != len(indices):
        raise ValueError("target_indices_per_test must not contain duplicates")
    reps = [int(value) for value in rep_indices]
    if not reps:
        raise ValueError("rep_indices must not be empty")
    if len(set(reps)) != len(reps):
        raise ValueError("rep_indices must not contain duplicates")
    cells: list[EvalCell] = []
    for rep_idx in reps:
        for test_idx in range(N_TESTS):
            for target_idx in indices:
                entropy = seed_entropy_for_cell(
                    master_seed, test_idx, target_idx, rep_idx
                )
                cells.append(
                    EvalCell(
                        suite_name=str(suite_name),
                        suite_dir=str(suite_dir),
                        test_idx=test_idx,
                        target_idx=target_idx,
                        rep_idx=rep_idx,
                        seed_entropy=entropy,
                    )
                )
    return cells


def lhs_search_params(
    master_seed: int,
    grids: Mapping[str, Sequence[Any]] | None = None,
    n_samples: int = STAGE1_LHS_SAMPLES,
    anchor: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic stratified Latin-hypercube search parameters.

    Each parameter's grid levels are sampled through ``n_samples`` equal-width
    strata, so marginal coverage of every level is balanced. Attempts are
    incremented deterministically until all sampled parameter vectors are
    distinct and none equals the anchor.
    """
    if grids is None:
        grids = LEAN_GRIDS
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, (int, np.integer))
        or int(n_samples) <= 0
    ):
        raise ValueError("n_samples must be a positive integer")
    n_samples = int(n_samples)
    missing = set(LHS_PARAM_NAMES) - set(grids)
    if missing:
        raise ValueError(f"grids missing parameter(s): {sorted(missing)}")
    levels: dict[str, tuple[Any, ...]] = {}
    for name in LHS_PARAM_NAMES:
        values = tuple(grids[name])
        if not values:
            raise ValueError(f"grid for {name} must not be empty")
        levels[name] = values
    anchor_params = (
        anchor_search_params()
        if anchor is None
        else normalize_search_params(anchor)
    )
    anchor_key = hyper_key(anchor_params)

    for attempt in range(_LHS_MAX_ATTEMPTS):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(master_seed), _LHS_STREAM_TAG, int(attempt)]
            )
        )
        columns: dict[str, list[Any]] = {}
        for name in LHS_PARAM_NAMES:
            values = levels[name]
            n_levels = len(values)
            strata = rng.permutation(n_samples)
            jitter = rng.random(n_samples)
            scaled = (strata + jitter) / float(n_samples) * n_levels
            level_indices = np.minimum(
                np.floor(scaled).astype(int), n_levels - 1
            )
            columns[name] = [values[int(index)] for index in level_indices]

        configs: list[dict[str, Any]] = []
        keys: set[tuple[Any, ...]] = set()
        valid = True
        for sample_index in range(n_samples):
            raw = {
                name: columns[name][sample_index]
                for name in LHS_PARAM_NAMES
            }
            try:
                config = normalize_search_params(raw)
            except (ValueError, TypeError):
                valid = False
                break
            key = hyper_key(config)
            if key == anchor_key or key in keys:
                valid = False
                break
            keys.add(key)
            configs.append(config)
        if valid:
            return configs

    raise RuntimeError(
        f"could not sample {n_samples} distinct LHS configs after "
        f"{_LHS_MAX_ATTEMPTS} attempts"
    )


def make_config_entries(
    configs: Sequence[Mapping[str, Any]],
    origins: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build config descriptors with hashes, labels, and origins."""
    if origins is not None and len(origins) != len(configs):
        raise ValueError("origins must have the same length as configs")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(configs):
        params = normalize_search_params(raw)
        digest = config_hash(params)
        if digest in seen:
            raise ValueError(
                f"duplicate search configuration in list: {format_search_params(params)}"
            )
        seen.add(digest)
        entries.append(
            {
                "config_hash": digest,
                "search_params": params,
                "config_label": format_search_params(params),
                "origin": (
                    origins[index] if origins is not None else "explicit"
                ),
            }
        )
    return entries


def make_stage1_config_entries(master_seed: int) -> list[dict[str, Any]]:
    """Build the Stage 1 config set: Lean LHS samples plus default anchor."""
    lhs_configs = lhs_search_params(
        master_seed,
        LEAN_GRIDS,
        STAGE1_LHS_SAMPLES,
        anchor_search_params(),
    )
    anchor = anchor_search_params()
    if any(
        hyper_key(config) == hyper_key(anchor) for config in lhs_configs
    ):
        raise RuntimeError("anchor collides with LHS configs")
    configs = [*lhs_configs, anchor]
    origins = ["lhs"] * len(lhs_configs) + ["anchor"]
    entries = make_config_entries(configs, origins)
    if len(entries) != STAGE1_TOTAL_CONFIGS:
        raise RuntimeError("unexpected Stage 1 config count")
    return entries


def make_short_calibration_config_entries() -> list[dict[str, Any]]:
    """Build the focused short-calibration grid, with the anchor first."""
    anchor = anchor_search_params()
    configs: list[dict[str, Any]] = [anchor]
    origins = ["anchor"]
    anchor_key = hyper_key(anchor)
    for probability in SHORT_SBX_GENE_PROBABILITIES:
        for sbx_eta in SHORT_SBX_ETAS:
            for mutation_eta in SHORT_MUTATION_ETAS:
                params = normalize_search_params(
                    {
                        **anchor,
                        "mu": SHORT_FIXED_MU,
                        "lam": SHORT_FIXED_LAM,
                        "tournament_size": SHORT_FIXED_TOURNAMENT_SIZE,
                        "sbx_gene_probability": probability,
                        "sbx_eta": sbx_eta,
                        "mutation_eta": mutation_eta,
                    }
                )
                if hyper_key(params) == anchor_key:
                    continue
                configs.append(params)
                origins.append("short_grid")
    expected = (
        len(SHORT_SBX_GENE_PROBABILITIES)
        * len(SHORT_SBX_ETAS)
        * len(SHORT_MUTATION_ETAS)
    )
    if len(configs) != expected:
        raise RuntimeError("unexpected short calibration config count")
    return make_config_entries(configs, origins)


def make_stage3_config_entries(
    finalist_params: Sequence[Mapping[str, Any]],
    *,
    include_anchor: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Build Stage 3 config entries from Stage 2 finalists plus anchor."""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in finalist_params:
        params = normalize_search_params(raw)
        digest = config_hash(params)
        if digest in seen:
            continue
        seen.add(digest)
        entries.append(
            {
                "config_hash": digest,
                "search_params": params,
                "config_label": format_search_params(params),
                "origin": "stage2_promoted",
            }
        )
    anchor = anchor_search_params()
    anchor_digest = config_hash(anchor)
    if include_anchor and anchor_digest not in seen:
        entries.append(
            {
                "config_hash": anchor_digest,
                "search_params": anchor,
                "config_label": format_search_params(anchor),
                "origin": "anchor",
            }
        )
    return entries, anchor_digest


# ---------------------------------------------------------------------------
# Job construction and evaluation
# ---------------------------------------------------------------------------


def _audio_path_for(suite_dir: str | os.PathLike[str], test_idx: int, target_idx: int) -> str:
    return str(
        Path(suite_dir) / "audio" / target_audio_filename(test_idx, target_idx)
    )


def _validate_active_ops_by_test(
    active_ops_by_test: Mapping[int, Sequence[int]],
) -> dict[int, list[int]]:
    validated: dict[int, list[int]] = {}
    for test_idx in range(N_TESTS):
        if test_idx not in active_ops_by_test:
            raise ValueError(f"missing active ops for test index {test_idx}")
        ops = [int(op) for op in active_ops_by_test[test_idx]]
        if not ops:
            raise ValueError(f"active ops for test {test_idx} must not be empty")
        validated[test_idx] = ops
    return validated


def make_ga_jobs(
    cells: Sequence[EvalCell],
    configs: Sequence[Mapping[str, Any]],
    budget_target: int,
    active_ops_by_test: Mapping[int, Sequence[int]],
    runs_dir: str | os.PathLike[str],
    *,
    origins: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic GA job dictionaries for a stage."""
    active_by_test = _validate_active_ops_by_test(active_ops_by_test)
    entries = make_config_entries(configs, origins)
    runs_dir_str = str(runs_dir)
    jobs: list[dict[str, Any]] = []
    for entry in entries:
        params = entry["search_params"]
        # Validate stage config can actually be constructed for this budget.
        make_stage_ga_config(params, budget_target)
        for cell in cells:
            job = {
                "run_id": f"ga__{entry['config_hash']}__{cell.run_suffix}",
                "kind": "ga",
                "suite_name": cell.suite_name,
                "suite_dir": cell.suite_dir,
                "audio_path": _audio_path_for(
                    cell.suite_dir, cell.test_idx, cell.target_idx
                ),
                "active_ops": active_by_test[cell.test_idx],
                "n_genes": 12 * len(active_by_test[cell.test_idx]),
                "test_idx": cell.test_idx,
                "target_idx": cell.target_idx,
                "rep_idx": cell.rep_idx,
                "seed_entropy": list(cell.seed_entropy),
                "budget_target": int(budget_target),
                "search_params": params,
                "config_hash": entry["config_hash"],
                "config_label": entry["config_label"],
                "origin": entry["origin"],
                "runs_dir": runs_dir_str,
            }
            jobs.append(job)
    return jobs


def make_random_jobs(
    cells: Sequence[EvalCell],
    n_evaluations: int,
    active_ops_by_test: Mapping[int, Sequence[int]],
    runs_dir: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Build uniform random-search baseline jobs on the given cells."""
    if (
        isinstance(n_evaluations, bool)
        or not isinstance(n_evaluations, (int, np.integer))
        or int(n_evaluations) <= 0
    ):
        raise ValueError("n_evaluations must be a positive integer")
    active_by_test = _validate_active_ops_by_test(active_ops_by_test)
    runs_dir_str = str(runs_dir)
    jobs: list[dict[str, Any]] = []
    for cell in cells:
        suite_tag = cell.suite_name or Path(cell.suite_dir).name
        jobs.append(
            {
                "run_id": f"random__{suite_tag}__{cell.run_suffix}",
                "kind": "random",
                "suite_name": cell.suite_name,
                "suite_dir": cell.suite_dir,
                "audio_path": _audio_path_for(
                    cell.suite_dir, cell.test_idx, cell.target_idx
                ),
                "active_ops": active_by_test[cell.test_idx],
                "n_genes": 12 * len(active_by_test[cell.test_idx]),
                "test_idx": cell.test_idx,
                "target_idx": cell.target_idx,
                "rep_idx": cell.rep_idx,
                "seed_entropy": list(cell.seed_entropy),
                "budget_target": int(n_evaluations),
                "search_params": None,
                "config_hash": None,
                "config_label": "uniform_random",
                "origin": "random_baseline",
                "runs_dir": runs_dir_str,
            }
        )
    return jobs


# ---------------------------------------------------------------------------
# Atomic artifact helpers
# ---------------------------------------------------------------------------


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path | str, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / (target.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, target)


def write_npz_atomic(path: Path | str, **arrays: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / (target.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, target)


def load_trace_from_summary(
    summary: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    runs_dir = Path(summary["runs_dir"])
    run_id = str(summary["run_id"])
    path = runs_dir / f"{run_id}_trace.npz"
    with np.load(path, allow_pickle=False) as data:
        fitness = np.asarray(data["fitness"], dtype=np.float64)
        best_so_far = np.asarray(data["best_so_far"], dtype=np.float64)
    validate_trace_arrays(fitness, best_so_far)
    return fitness, best_so_far


# ---------------------------------------------------------------------------
# Worker context and stage runner
# ---------------------------------------------------------------------------


_WORKER_CONTEXT: dict[str, Any] = {}


def _init_worker(
    device: str,
    loss_spec_dict: Mapping[str, Any],
    num_threads: int,
) -> None:
    torch.set_num_threads(int(num_threads))
    spec = MRSTFTLossSpec.from_dict(dict(loss_spec_dict))
    loss_fn = build_mrstft_loss(spec, device=device)
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "device": device,
            "loss_spec": spec,
            "loss_fn": loss_fn,
            "synth": Synth(),
            "evaluators": {},
        }
    )


def _get_worker_evaluator(
    audio_path: str,
    active_ops: Sequence[int],
) -> TargetEvaluator:
    if not _WORKER_CONTEXT:
        raise RuntimeError("worker context is not initialized")
    ops = tuple(int(op) for op in active_ops)
    key = (str(audio_path), ops)
    evaluators: dict[tuple[str, tuple[int, ...]], TargetEvaluator] = (
        _WORKER_CONTEXT["evaluators"]
    )
    evaluator = evaluators.get(key)
    if evaluator is None:
        audio = np.load(audio_path, allow_pickle=False)
        evaluator = TargetEvaluator(
            ops,
            audio,
            loss_spec=_WORKER_CONTEXT["loss_spec"],
            device=_WORKER_CONTEXT["device"],
            synth=_WORKER_CONTEXT["synth"],
            loss_fn=_WORKER_CONTEXT["loss_fn"],
        )
        evaluators[key] = evaluator
    return evaluator


def _run_job_task(job: Mapping[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    evaluator = _get_worker_evaluator(
        str(job["audio_path"]), job["active_ops"]
    )
    n_genes = evaluator.n_params
    if n_genes != int(job["n_genes"]):
        raise RuntimeError(
            f"job {job['run_id']}: expected {job['n_genes']} genes from "
            f"active_ops, got {n_genes}"
        )
    budget_target = int(job["budget_target"])
    rng = rng_for_entropy(job["seed_entropy"])
    kind = str(job["kind"])

    ga_config_dict: dict[str, Any] | None = None
    history: list[dict[str, Any]] | None = None

    if kind == "ga":
        params = normalize_search_params(job["search_params"])
        config, expected_n = make_stage_ga_config(params, budget_target)
        config.validate(n_genes)
        logger = BestSoFarLogger(evaluator.evaluate, expected_n)
        result = GASearch(logger, n_genes, config, rng).run()
        fitness, best_so_far = logger.finalize(config.n_evaluations)
        if result.n_evaluations != config.n_evaluations:
            raise RuntimeError(
                f"job {job['run_id']}: evaluation count mismatch "
                f"({result.n_evaluations} != {config.n_evaluations})"
            )
        if float(best_so_far[-1]) != float(result.best_fitness):
            raise RuntimeError(
                f"job {job['run_id']}: logged best {best_so_far[-1]!r} does "
                f"not match GASearch best {result.best_fitness!r}"
            )
        ga_config_dict = asdict(config)
        history = [
            {
                "generation": int(record.generation),
                "population_best": float(record.population_best),
                "population_mean": float(record.population_mean),
                "archive_best": float(record.archive_best),
            }
            for record in result.history
        ]
        search_params: dict[str, Any] | None = params
    elif kind == "random":
        expected_n = budget_target
        logger = BestSoFarLogger(evaluator.evaluate, expected_n)
        for _ in range(expected_n):
            logger(rng.random(n_genes))
        fitness, best_so_far = logger.finalize(expected_n)
        search_params = None
    else:
        raise ValueError(f"unknown job kind: {kind!r}")

    silence_loss = evaluator.silence_loss
    best_budget = best_at_budget(best_so_far, budget_target)
    runs_dir = Path(job["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(job["run_id"])
    summary: dict[str, Any] = {
        "run_id": run_id,
        "kind": kind,
        "suite_name": job.get("suite_name", ""),
        "suite_dir": str(job["suite_dir"]),
        "audio_path": str(job["audio_path"]),
        "runs_dir": str(runs_dir),
        "active_ops": [int(op) for op in job["active_ops"]],
        "n_genes": int(n_genes),
        "test_idx": int(job["test_idx"]),
        "target_idx": int(job["target_idx"]),
        "rep_idx": int(job["rep_idx"]),
        "seed_entropy": [int(value) for value in job["seed_entropy"]],
        "budget_target": budget_target,
        "n_evaluations": int(len(fitness)),
        "best_at_budget": float(best_budget),
        "best_fitness": float(best_so_far[-1]),
        "silence_loss": float(silence_loss),
        "normalized_best_at_budget": float(best_budget / silence_loss),
        "normalized_best_final": float(float(best_so_far[-1]) / silence_loss),
        "search_params": search_params,
        "config_hash": job.get("config_hash"),
        "config_label": job.get("config_label"),
        "origin": job.get("origin"),
        "ga_config": ga_config_dict,
        "history": history,
        "device": str(_WORKER_CONTEXT["device"]),
        "loss_spec": _WORKER_CONTEXT["loss_spec"].to_dict(),
        "wall_time_seconds": float(time.perf_counter() - started),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_npz_atomic(
        runs_dir / f"{run_id}_trace.npz",
        fitness=fitness,
        best_so_far=best_so_far,
    )
    write_json_atomic(runs_dir / f"{run_id}.json", summary)
    return summary


def _load_resumable_summary(job: Mapping[str, Any]) -> dict[str, Any] | None:
    runs_dir = Path(job["runs_dir"])
    run_id = str(job["run_id"])
    summary_path = runs_dir / f"{run_id}.json"
    trace_path = runs_dir / f"{run_id}_trace.npz"
    if not summary_path.is_file() or not trace_path.is_file():
        return None
    try:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(summary, dict):
        return None
    if summary.get("run_id") != run_id:
        return None
    if int(summary.get("budget_target", -1)) != int(job["budget_target"]):
        return None
    if summary.get("kind") != job["kind"]:
        return None
    try:
        fitness, best_so_far = load_trace_from_summary(summary)
    except (OSError, ValueError, KeyError):
        return None
    if len(fitness) != int(summary.get("n_evaluations", -1)):
        return None
    return summary


def run_stage(
    jobs: Sequence[Mapping[str, Any]],
    *,
    workers: int,
    device: str = "cpu",
    loss_spec: MRSTFTLossSpec | None = None,
    num_threads: int = 1,
    resume: bool = False,
    progress_every: int = 0,
    progress_label: str = "",
) -> list[dict[str, Any]]:
    """Run all job dictionaries in a process pool and return summaries."""
    if (
        isinstance(workers, bool)
        or not isinstance(workers, (int, np.integer))
        or int(workers) <= 0
    ):
        raise ValueError("workers must be a positive integer")
    if loss_spec is None:
        loss_spec = MRSTFTLossSpec()
    loss_spec.validate()
    jobs_list = list(jobs)
    if not jobs_list:
        return []
    runs_dirs = {str(job["runs_dir"]) for job in jobs_list}
    if len(runs_dirs) != 1:
        raise ValueError("all jobs in a stage must share one runs_dir")
    runs_dir = Path(next(iter(runs_dirs)))
    if runs_dir.exists():
        has_entries = any(runs_dir.iterdir())
        if has_entries and not resume:
            raise FileExistsError(
                f"runs directory already exists with results: {runs_dir}; "
                "pass --resume to reuse completed runs or use a fresh output dir"
            )
    runs_dir.mkdir(parents=True, exist_ok=True)

    results_by_id: dict[str, dict[str, Any]] = {}
    pending: list[Mapping[str, Any]] = []
    for job in jobs_list:
        loaded = _load_resumable_summary(job) if resume else None
        if loaded is not None:
            results_by_id[str(job["run_id"])] = loaded
        else:
            pending.append(job)

    completed_count = 0
    total_pending = len(pending)
    if pending:
        if int(workers) == 1 or total_pending == 1:
            _init_worker(device, loss_spec.to_dict(), num_threads)
            for job in pending:
                summary = _run_job_task(job)
                results_by_id[summary["run_id"]] = summary
                completed_count += 1
                if progress_every > 0 and (
                    completed_count % progress_every == 0
                    or completed_count == total_pending
                ):
                    print(
                        f"[{progress_label or 'stage'}] {completed_count}/"
                        f"{total_pending} runs complete "
                        f"(last {summary['run_id']})",
                        flush=True,
                    )
        else:
            max_workers = min(int(workers), total_pending)
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(device, loss_spec.to_dict(), num_threads),
            ) as executor:
                future_to_job = {
                    executor.submit(_run_job_task, job): job
                    for job in pending
                }
                try:
                    for future in as_completed(future_to_job):
                        summary = future.result()
                        results_by_id[summary["run_id"]] = summary
                        completed_count += 1
                        if progress_every > 0 and (
                            completed_count % progress_every == 0
                            or completed_count == total_pending
                        ):
                            print(
                                f"[{progress_label or 'stage'}] "
                                f"{completed_count}/{total_pending} runs complete "
                                f"(last {summary['run_id']})",
                                flush=True,
                            )
                except BaseException:
                    for future in future_to_job:
                        future.cancel()
                    raise

    missing = [
        str(job["run_id"])
        for job in jobs_list
        if str(job["run_id"]) not in results_by_id
    ]
    if missing:
        raise RuntimeError(f"stage produced no result for runs: {missing[:5]}")
    return [results_by_id[str(job["run_id"])] for job in jobs_list]


# ---------------------------------------------------------------------------
# Aggregation and bootstrap statistics
# ---------------------------------------------------------------------------


def _ga_summary_cell_map(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, dict[tuple[int, int], list[Mapping[str, Any]]]]:
    if not summaries:
        raise ValueError("no summaries provided")
    grouped: dict[str, dict[tuple[int, int], list[Mapping[str, Any]]]] = {}
    for summary in summaries:
        if summary.get("kind") != "ga":
            raise ValueError("aggregate_ga_scores expects only GA summaries")
        digest = summary.get("config_hash")
        if not digest:
            raise ValueError("GA summary is missing config_hash")
        test_idx = int(summary["test_idx"])
        target_idx = int(summary["target_idx"])
        grouped.setdefault(str(digest), {}).setdefault(
            (test_idx, target_idx), []
        ).append(summary)
    return grouped


def _validate_paired_cells(
    grouped: Mapping[str, Mapping[tuple[int, int], Sequence[Mapping[str, Any]]]],
) -> list[tuple[int, int]]:
    cell_sets = [set(cells) for cells in grouped.values()]
    reference = cell_sets[0]
    if any(cells != reference for cells in cell_sets[1:]):
        raise ValueError(
            "configs do not share identical (test_idx, target_idx) cell sets"
        )
    test_indices = sorted({test_idx for test_idx, _ in reference})
    if test_indices != list(range(N_TESTS)):
        raise ValueError(
            f"expected cells for tests 0..{N_TESTS - 1}, got {test_indices}"
        )
    counts = {
        test_idx: sum(1 for t, _ in reference if t == test_idx)
        for test_idx in test_indices
    }
    n_targets = {counts[test_idx] for test_idx in test_indices}
    if len(n_targets) != 1 or next(iter(n_targets)) <= 0:
        raise ValueError(
            f"all tests must have the same positive target count: {counts}"
        )
    return sorted(reference)


def score_matrix_from_summaries(
    summaries: Sequence[Mapping[str, Any]],
) -> tuple[list[str], np.ndarray]:
    """Return sorted config hashes and per-target mean normalized scores.

    Array shape is ``(n_configs, N_TESTS, n_targets_per_test)``. Each config
    and ``(test_idx, target_idx)`` entry is the mean normalized best-at-budget
    over replicate seeds of that target.
    """
    grouped = _ga_summary_cell_map(summaries)
    costs = {
        int(summary["budget_target"])
        for summary in summaries
    }
    if len(costs) != 1:
        raise ValueError(f"summaries have mixed budget_target values: {costs}")
    cells = _validate_paired_cells(grouped)
    target_indices_by_test = [
        sorted(
            target_idx
            for test_idx, target_idx in cells
            if test_idx == wanted_test
        )
        for wanted_test in range(N_TESTS)
    ]
    n_targets = len(target_indices_by_test[0])
    if any(
        len(indices) != n_targets for indices in target_indices_by_test
    ):
        raise ValueError("all tests must have the same number of targets")
    config_hashes = sorted(grouped)
    matrix = np.empty(
        (len(config_hashes), N_TESTS, n_targets), dtype=np.float64
    )
    for config_pos, digest in enumerate(config_hashes):
        for test_idx in range(N_TESTS):
            for position, target_idx in enumerate(
                target_indices_by_test[test_idx]
            ):
                records = grouped[digest].get((test_idx, target_idx))
                if records is None:
                    raise ValueError(
                        f"config {digest} missing cell ({test_idx}, {target_idx})"
                    )
                values = [
                    float(record["normalized_best_at_budget"])
                    for record in records
                ]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("non-finite normalized score in summary")
                matrix[config_pos, test_idx, position] = float(np.mean(values))
    return config_hashes, matrix


def aggregate_ga_scores(
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-config normalized scores on a balanced paired cell set."""
    grouped = _ga_summary_cell_map(summaries)
    costs = {int(summary["budget_target"]) for summary in summaries}
    if len(costs) != 1:
        raise ValueError(f"summaries have mixed budget_target values: {costs}")
    cells = _validate_paired_cells(grouped)
    results: dict[str, dict[str, Any]] = {}
    for digest in sorted(grouped):
        cell_records = grouped[digest]
        params = cell_records[cells[0]][0].get("search_params")
        if params is None:
            raise ValueError(f"config {digest} is missing search_params")
        per_target: list[dict[str, Any]] = []
        per_test: dict[str, dict[str, Any]] = {}
        all_values: list[float] = []
        target_means_by_test: dict[int, list[float]] = {
            test_idx: [] for test_idx in range(N_TESTS)
        }
        n_runs = 0
        for test_idx, target_idx in cells:
            records = cell_records[(test_idx, target_idx)]
            values = [
                float(record["normalized_best_at_budget"])
                for record in records
            ]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("non-finite normalized score in summary")
            mean_value = float(np.mean(values))
            target_means_by_test[test_idx].append(mean_value)
            all_values.extend(values)
            n_runs += len(records)
            per_target.append(
                {
                    "test_idx": test_idx,
                    "test_number": test_idx + 1,
                    "target_idx": target_idx,
                    "mean_normalized": mean_value,
                    "n_reps": len(records),
                }
            )
        for test_idx in range(N_TESTS):
            values = target_means_by_test[test_idx]
            per_test[str(test_idx + 1)] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "n_targets": len(values),
            }
        test_means = [per_test[str(t + 1)]["mean"] for t in range(N_TESTS)]
        results[digest] = {
            "config_hash": digest,
            "search_params": normalize_search_params(params),
            "config_label": format_search_params(params),
            "n_runs": int(n_runs),
            "n_targets": len(cells),
            "per_test": per_test,
            "per_target": per_target,
            "primary": float(np.mean(test_means)),
            "mean_cells": float(np.mean(all_values)),
            "median_cells": float(np.median(all_values)),
            "std_cells": float(np.std(all_values, ddof=0)),
            "worst_test_mean": float(np.max(test_means)),
        }
    return results


def cluster_bootstrap_scores(
    score_matrix: np.ndarray,
    config_hashes: Sequence[str],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 0,
    reference_key: str | None = None,
) -> dict[str, Any]:
    """Stratified target-cluster bootstrap for paired config comparisons."""
    matrix = np.asarray(score_matrix, dtype=np.float64)
    hashes = list(config_hashes)
    if matrix.ndim != 3:
        raise ValueError("score_matrix must have shape (n_configs, n_tests, n_targets)")
    if matrix.shape[0] != len(hashes):
        raise ValueError("config_hashes length does not match score_matrix")
    if matrix.shape[1] != N_TESTS or matrix.shape[2] <= 0:
        raise ValueError("score_matrix has invalid test or target dimension")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("score_matrix contains non-finite values")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or int(n_bootstrap) <= 0
    ):
        raise ValueError("n_bootstrap must be a positive integer")
    n_bootstrap = int(n_bootstrap)
    if reference_key is not None and reference_key not in hashes:
        raise ValueError("reference_key is not in config_hashes")

    rng = np.random.default_rng(int(seed))
    n_configs = matrix.shape[0]
    n_targets = matrix.shape[2]
    resample_indices = [
        rng.integers(0, n_targets, size=(n_bootstrap, n_targets))
        for _ in range(N_TESTS)
    ]
    boot_primary = np.empty((n_configs, n_bootstrap), dtype=np.float64)
    for config_pos in range(n_configs):
        total = np.zeros(n_bootstrap, dtype=np.float64)
        for test_idx in range(N_TESTS):
            indices = resample_indices[test_idx]
            total += matrix[config_pos, test_idx, indices].mean(axis=1)
        boot_primary[config_pos] = total / float(N_TESTS)

    observed = matrix.mean(axis=(1, 2))
    config_results: dict[str, dict[str, float]] = {}
    for config_pos, digest in enumerate(hashes):
        low, high = np.percentile(boot_primary[config_pos], [2.5, 97.5])
        config_results[digest] = {
            "observed": float(observed[config_pos]),
            "ci_low": float(low),
            "ci_high": float(high),
            "bootstrap_std": float(
                np.std(boot_primary[config_pos], ddof=1)
            ),
        }
    paired: dict[str, dict[str, float]] = {}
    if reference_key is not None:
        ref_pos = hashes.index(reference_key)
        for config_pos, digest in enumerate(hashes):
            differences = boot_primary[config_pos] - boot_primary[ref_pos]
            low, high = np.percentile(differences, [2.5, 97.5])
            paired[digest] = {
                "difference_observed": float(
                    observed[config_pos] - observed[ref_pos]
                ),
                "ci_low": float(low),
                "ci_high": float(high),
            }
    return {
        "n_bootstrap": n_bootstrap,
        "seed": int(seed),
        "reference_key": reference_key,
        "configs": config_results,
        "paired_differences_vs_reference": paired,
    }


def average_ranks(values: Sequence[float]) -> np.ndarray:
    """Return 1-based average ranks, handling ties."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contain non-finite entries")
    order = np.argsort(arr, kind="mergesort")
    sorted_values = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start
        while (
            end + 1 < arr.size
            and sorted_values[end + 1] == sorted_values[start]
        ):
            end += 1
        average_rank = 0.5 * (start + end) + 1.0
        ranks[order[start : end + 1]] = average_rank
        start = end + 1
    return ranks


def spearman_rank_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> float:
    """Pure-NumPy Spearman correlation with tie averaging; nan if constant."""
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    if arr_x.ndim != 1 or arr_y.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if arr_x.size != arr_y.size:
        raise ValueError("x and y must have equal length")
    if arr_x.size < 2:
        raise ValueError("need at least two observations")
    ranks_x = average_ranks(arr_x)
    ranks_y = average_ranks(arr_y)
    centered_x = ranks_x - ranks_x.mean()
    centered_y = ranks_y - ranks_y.mean()
    denom = math.sqrt(
        float(np.dot(centered_x, centered_x))
        * float(np.dot(centered_y, centered_y))
    )
    if denom == 0.0:
        return float("nan")
    return float(np.dot(centered_x, centered_y) / denom)


def rs_scores_for_cells(
    rs_summaries: Sequence[Mapping[str, Any]],
    *,
    budget: int,
    suite_dir: str | os.PathLike[str],
    target_indices_per_test: Sequence[int],
    rep_indices: Sequence[int],
) -> dict[tuple[int, int, int], float] | None:
    """Return uniform-RS normalized best-at-budget for matching cells."""
    suite_resolved = str(Path(suite_dir).resolve())
    lookup: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    for summary in rs_summaries:
        if summary.get("kind") != "random":
            continue
        if str(Path(str(summary["suite_dir"])).resolve()) != suite_resolved:
            continue
        key = (
            int(summary["test_idx"]),
            int(summary["target_idx"]),
            int(summary["rep_idx"]),
        )
        lookup[key] = summary
    scores: dict[tuple[int, int, int], float] = {}
    for rep_idx in rep_indices:
        for test_idx in range(N_TESTS):
            for target_idx in target_indices_per_test:
                key = (test_idx, target_idx, rep_idx)
                summary = lookup.get(key)
                if summary is None:
                    return None
                if int(summary["n_evaluations"]) < int(budget):
                    return None
                _, best_so_far = load_trace_from_summary(summary)
                normalized = best_at_budget(best_so_far, budget) / float(
                    summary["silence_loss"]
                )
                scores[key] = float(normalized)
    return scores


def rs_primary_for_cells(
    scores: Mapping[tuple[int, int, int], float],
    *,
    target_indices_per_test: Sequence[int],
    rep_indices: Sequence[int],
) -> float:
    per_test_means: list[float] = []
    for test_idx in range(N_TESTS):
        target_means = []
        for target_idx in target_indices_per_test:
            values = [
                scores[(test_idx, target_idx, rep_idx)]
                for rep_idx in rep_indices
            ]
            target_means.append(float(np.mean(values)))
        per_test_means.append(float(np.mean(target_means)))
    return float(np.mean(per_test_means))


def score_matrices_by_budget(
    summaries: Sequence[Mapping[str, Any]],
    budgets: Sequence[int],
    *,
    arm_key_fn: Callable[[Mapping[str, Any]], str] | None = None,
) -> dict[int, tuple[list[str], np.ndarray]]:
    """Per-arm, per-target mean normalized scores at each budget.

    ``arm_key_fn`` defaults to the GA ``config_hash`` or ``"random"`` for
    uniform random-search summaries. Returns ``{budget: (arm_keys, matrix)}``
    where ``matrix`` has shape ``(n_arms, N_TESTS, n_targets_per_test)``.
    """
    budget_list = [int(budget) for budget in budgets]
    if not budget_list or any(budget <= 0 for budget in budget_list):
        raise ValueError("budgets must be positive integers")
    if len(set(budget_list)) != len(budget_list):
        raise ValueError("budgets must not contain duplicates")
    if arm_key_fn is None:

        def default_arm_key(summary: Mapping[str, Any]) -> str:
            digest = summary.get("config_hash")
            if digest:
                return str(digest)
            if summary.get("kind") == "random":
                return "random"
            raise ValueError("summary has no config_hash and is not random")

        arm_key_fn = default_arm_key

    grouped: dict[str, dict[tuple[int, int], list[Mapping[str, Any]]]] = {}
    for summary in summaries:
        arm = str(arm_key_fn(summary))
        key = (int(summary["test_idx"]), int(summary["target_idx"]))
        grouped.setdefault(arm, {}).setdefault(key, []).append(summary)
    if not grouped:
        raise ValueError("no summaries provided")
    cell_sets = [set(cells) for cells in grouped.values()]
    reference = cell_sets[0]
    if any(cells != reference for cells in cell_sets[1:]):
        raise ValueError(
            "arms do not share identical (test_idx, target_idx) cell sets"
        )
    test_indices = sorted({test_idx for test_idx, _ in reference})
    if test_indices != list(range(N_TESTS)):
        raise ValueError(
            f"expected cells for tests 0..{N_TESTS - 1}, got {test_indices}"
        )
    targets_by_test = [
        sorted(
            target_idx
            for test_idx, target_idx in reference
            if test_idx == wanted
        )
        for wanted in range(N_TESTS)
    ]
    n_targets = len(targets_by_test[0])
    if n_targets <= 0 or any(
        len(indices) != n_targets for indices in targets_by_test
    ):
        raise ValueError(
            "all tests must have the same positive target count"
        )

    arms = sorted(grouped)
    traces: dict[tuple[str, int, int, str], tuple[np.ndarray, float]] = {}
    for arm in arms:
        for (test_idx, target_idx), records in grouped[arm].items():
            for summary in records:
                run_id = str(summary["run_id"])
                _, best_so_far = load_trace_from_summary(summary)
                traces[(arm, test_idx, target_idx, run_id)] = (
                    best_so_far,
                    float(summary["silence_loss"]),
                )

    result: dict[int, tuple[list[str], np.ndarray]] = {}
    for budget in budget_list:
        matrix = np.empty(
            (len(arms), N_TESTS, n_targets), dtype=np.float64
        )
        for arm_pos, arm in enumerate(arms):
            for test_idx in range(N_TESTS):
                for target_pos, target_idx in enumerate(
                    targets_by_test[test_idx]
                ):
                    values: list[float] = []
                    for summary in grouped[arm][(test_idx, target_idx)]:
                        run_id = str(summary["run_id"])
                        best_so_far, silence_loss = traces[
                            (arm, test_idx, target_idx, run_id)
                        ]
                        if best_so_far.size < budget:
                            raise ValueError(
                                f"run {run_id} has {best_so_far.size} "
                                f"evaluations, cannot read budget {budget}"
                            )
                        values.append(
                            best_at_budget(best_so_far, budget)
                            / silence_loss
                        )
                    matrix[arm_pos, test_idx, target_pos] = float(
                        np.mean(values)
                    )
        result[budget] = (arms, matrix)
    return result


def normalized_curves(
    summaries: Sequence[Mapping[str, Any]],
    budgets: Sequence[int],
    *,
    key_fn: Callable[[Mapping[str, Any]], str] | None = None,
) -> dict[str, list[float]]:
    """Mean normalized best-so-far at each budget checkpoint per config."""
    budget_list = [int(value) for value in budgets]
    if not budget_list or any(value <= 0 for value in budget_list):
        raise ValueError("budgets must be positive integers")
    if key_fn is None:

        def default_key(summary: Mapping[str, Any]) -> str:
            digest = summary.get("config_hash")
            return str(digest) if digest else "random"

        key_fn = default_key

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for summary in summaries:
        grouped.setdefault(key_fn(summary), []).append(summary)
    curves: dict[str, list[float]] = {}
    for key in sorted(grouped):
        per_budget: list[list[float]] = [[] for _ in budget_list]
        for summary in grouped[key]:
            _, best_so_far = load_trace_from_summary(summary)
            silence_loss = float(summary["silence_loss"])
            for index, budget in enumerate(budget_list):
                if len(best_so_far) < budget:
                    raise ValueError(
                        f"run {summary['run_id']} has {len(best_so_far)} evals, "
                        f"cannot read budget {budget}"
                    )
                per_budget[index].append(
                    best_at_budget(best_so_far, budget) / silence_loss
                )
        curves[key] = [float(np.mean(values)) for values in per_budget]
    return curves


# ---------------------------------------------------------------------------
# Stage 3 winner selection and final configuration recommendation
# ---------------------------------------------------------------------------


def select_stage3_winner(
    ranked_entries: Sequence[Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
    stage2_primary_by_hash: Mapping[str, float],
    *,
    anchor_hash: str,
) -> dict[str, Any]:
    """Apply the pre-specified holdout winner rule."""
    if not ranked_entries:
        raise ValueError("ranked_entries must not be empty")
    leader = ranked_entries[0]
    leader_hash = str(leader["config_hash"])
    runner_up = ranked_entries[1] if len(ranked_entries) > 1 else None
    selected_hash = leader_hash
    tie_break_applied = False
    reason = "holdout leader"

    if runner_up is not None:
        runner_hash = str(runner_up["config_hash"])
        paired = bootstrap.get("paired_differences_vs_reference", {}).get(
            runner_hash
        )
        if paired is not None and float(paired["ci_low"]) <= 0.0 <= float(
            paired["ci_high"]
        ):
            if (
                leader_hash in stage2_primary_by_hash
                and runner_hash in stage2_primary_by_hash
                and stage2_primary_by_hash[runner_hash]
                < stage2_primary_by_hash[leader_hash]
            ):
                selected_hash = runner_hash
                tie_break_applied = True
                reason = (
                    "holdout top-two paired 95% CI contains 0; selected better "
                    "Stage 2 primary score"
                )
            else:
                reason = (
                    "holdout top-two paired 95% CI contains 0; kept holdout "
                    "leader (no Stage 2 tie-break evidence favoring runner-up)"
                )

    tuned_entries = [
        entry
        for entry in ranked_entries
        if str(entry["config_hash"]) != anchor_hash
    ]
    anchor_entry = next(
        (
            entry
            for entry in ranked_entries
            if str(entry["config_hash"]) == anchor_hash
        ),
        None,
    )
    default_anchor_outperforms_finalists = False
    if anchor_entry is not None and tuned_entries:
        best_tuned = min(float(entry["primary"]) for entry in tuned_entries)
        default_anchor_outperforms_finalists = bool(
            float(anchor_entry["primary"]) < best_tuned
        )

    return {
        "selected_config_hash": selected_hash,
        "holdout_leader_hash": leader_hash,
        "runner_up_hash": (
            str(runner_up["config_hash"]) if runner_up is not None else None
        ),
        "tie_break_applied": tie_break_applied,
        "reason": reason,
        "anchor_hash": anchor_hash,
        "default_anchor_outperforms_finalists": default_anchor_outperforms_finalists,
    }


def select_short_calibration_winner(
    ranked_entries: Sequence[Mapping[str, Any]],
    bootstrap_vs_anchor: Mapping[str, Any],
    *,
    anchor_hash: str,
) -> dict[str, Any]:
    """Select a short-calibration challenger only if it clearly beats anchor."""
    if not ranked_entries:
        raise ValueError("ranked_entries must not be empty")
    leader = ranked_entries[0]
    leader_hash = str(leader["config_hash"])
    anchor_entry = next(
        (
            entry
            for entry in ranked_entries
            if str(entry["config_hash"]) == anchor_hash
        ),
        None,
    )
    if anchor_entry is None:
        raise ValueError("anchor configuration is missing from holdout entries")

    paired = bootstrap_vs_anchor.get("paired_differences_vs_reference", {}).get(
        leader_hash
    )
    if leader_hash == anchor_hash:
        selected_hash = anchor_hash
        reason = "anchor is the holdout leader"
        clearly_better = False
    elif paired is not None and float(paired["ci_high"]) < 0.0:
        selected_hash = leader_hash
        reason = (
            "holdout leader beats anchor with paired 95% CI entirely below 0"
        )
        clearly_better = True
    else:
        selected_hash = anchor_hash
        reason = (
            "holdout leader did not clearly beat anchor; retained anchor"
        )
        clearly_better = False

    return {
        "selected_config_hash": selected_hash,
        "holdout_leader_hash": leader_hash,
        "anchor_hash": anchor_hash,
        "challenger_clearly_better": clearly_better,
        "leader_vs_anchor": paired,
        "reason": reason,
    }


def recommended_ga_config(
    selected_search_params: Mapping[str, Any],
    *,
    reference_budget: int = REFERENCE_BUDGET,
) -> dict[str, Any]:
    """Build the final integer GAConfig and exact evaluation budget."""
    params = normalize_search_params(selected_search_params)
    n_gen = max(
        1, int(round((int(reference_budget) - params["mu"]) / params["lam"]))
    )
    config = GAConfig(
        mu=params["mu"],
        lam=params["lam"],
        n_gen=n_gen,
        tournament_size=params["tournament_size"],
        sbx_gene_probability=params["sbx_gene_probability"],
        sbx_eta=params["sbx_eta"],
        mutation_eta=params["mutation_eta"],
    )
    config.validate(1)
    return {
        "search_params": params,
        "n_gen": int(n_gen),
        "ga_config": asdict(config),
        "n_evaluations": int(config.n_evaluations),
    }


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("numpy", "torch", "auraloss", "dexed"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions
