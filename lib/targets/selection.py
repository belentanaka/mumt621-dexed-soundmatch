"""Stratified diversity selection and pool summaries for target generation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import math
from typing import Any

import numpy as np

from lib.targets.config import TargetGenConfig
from lib.targets.evaluation import CandidateOutcome
from lib.targets.quality import (
    AudioFeatures,
    MODULATORS,
    validate_active_set,
)

N_STRATA = 3
FEATURE_QUANTILES = (10.0, 50.0, 90.0)


class TargetGenerationError(RuntimeError):
    """Raised when a pool cannot supply the requested diverse valid targets."""


def brightness_stratum(
    features: AudioFeatures,
    active_ops: Iterable[int],
    config: TargetGenConfig,
) -> int:
    active = tuple(active_ops)
    if any(op in MODULATORS for op in active):
        low, high = config.brightness_strata_hz
    else:
        low, high = config.register_strata_hz
    value = float(features.spectral_centroid_hz)
    if value < low:
        return 0
    if value < high:
        return 1
    return 2


def _pick_diverse(
    candidates: list[int],
    standardized: np.ndarray,
    selected: list[int],
) -> int:
    candidates_sorted = sorted(candidates, key=lambda idx: idx)
    if not selected:
        best_index = candidates_sorted[0]
        best_score = float(np.linalg.norm(standardized[best_index]))
        for index in candidates_sorted[1:]:
            score = float(np.linalg.norm(standardized[index]))
            if score > best_score + 1e-12:
                best_score = score
                best_index = index
        return best_index

    best_index = candidates_sorted[0]
    best_score = -math.inf
    selected_array = standardized[np.asarray(selected, dtype=int)]
    for index in candidates_sorted:
        distances = np.linalg.norm(
            selected_array - standardized[index][None, :], axis=1
        )
        score = float(np.min(distances))
        if score > best_score + 1e-12:
            best_score = score
            best_index = index
    return best_index


def select_targets(
    outcomes: list[CandidateOutcome],
    active_ops: Iterable[int],
    config: TargetGenConfig,
) -> tuple[list[CandidateOutcome], int]:
    """Deduplicate passers and select v1-style stratified diverse targets."""
    active = validate_active_set(active_ops)
    passed = sorted(
        (item for item in outcomes if item.passed),
        key=lambda item: item.candidate_index,
    )
    unique: list[CandidateOutcome] = []
    seen_keys: set[tuple[int, ...]] = set()
    for item in passed:
        if (
            item.genome is None
            or item.descriptor is None
            or item.native_key is None
            or item.assessment is None
            or item.assessment.features is None
        ):
            raise TargetGenerationError(
                f"passing candidate {item.candidate_index} is missing selection data"
            )
        if item.native_key in seen_keys:
            continue
        seen_keys.add(item.native_key)
        unique.append(item)

    n_unique = len(unique)
    if n_unique < config.n_per_test:
        raise TargetGenerationError(
            f"only {n_unique} unique passing candidates for active set {active}; "
            f"need {config.n_per_test}"
        )

    descriptor_matrix = np.stack(
        [np.asarray(item.descriptor, dtype=np.float64) for item in unique],
        axis=0,
    )
    mean = np.mean(descriptor_matrix, axis=0)
    std = np.std(descriptor_matrix, axis=0)
    safe_std = np.where(std > 1e-8, std, 1.0)
    standardized = (descriptor_matrix - mean) / safe_std

    strata = [
        brightness_stratum(item.assessment.features, active, config)
        for item in unique
    ]
    base, remainder = divmod(config.n_per_test, N_STRATA)
    quotas = [
        base + (1 if stratum < remainder else 0) for stratum in range(N_STRATA)
    ]
    remaining_quota = list(quotas)

    selected: list[int] = []
    selected_set: set[int] = set()
    while len(selected) < config.n_per_test:
        progressed = False
        for stratum in range(N_STRATA):
            if len(selected) >= config.n_per_test:
                break
            if remaining_quota[stratum] <= 0:
                continue
            available = [
                idx
                for idx in range(n_unique)
                if idx not in selected_set and strata[idx] == stratum
            ]
            if not available:
                remaining_quota[stratum] = 0
                continue
            choice = _pick_diverse(available, standardized, selected)
            selected.append(choice)
            selected_set.add(choice)
            remaining_quota[stratum] -= 1
            progressed = True
        if not progressed:
            break

    while len(selected) < config.n_per_test:
        available = [idx for idx in range(n_unique) if idx not in selected_set]
        if not available:
            break
        choice = _pick_diverse(available, standardized, selected)
        selected.append(choice)
        selected_set.add(choice)

    selected_outcomes = sorted(
        (unique[idx] for idx in selected),
        key=lambda item: item.candidate_index,
    )
    return selected_outcomes, n_unique


def _quantiles(values: Iterable[Any]) -> dict[str, float]:
    vals: list[float] = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            vals.append(number)
    if not vals:
        return {}
    array = np.asarray(vals, dtype=np.float64)
    return {
        f"p{int(q):02d}": float(np.percentile(array, q))
        for q in FEATURE_QUANTILES
    }


def summarize_pool(
    outcomes: list[CandidateOutcome],
    selected: list[CandidateOutcome],
    config: TargetGenConfig,
    n_unique: int,
) -> dict[str, Any]:
    failure_counts = Counter(
        failure for item in outcomes for failure in item.failures
    )
    combo_counts = Counter(
        tuple(sorted(item.failures))
        for item in outcomes
        if not item.passed
    )
    feature_names = tuple(AudioFeatures.__dataclass_fields__)

    def feature_quantiles(items: list[CandidateOutcome]) -> dict[str, Any]:
        rows = [
            item.assessment.features.to_dict()
            for item in items
            if item.assessment is not None
            and item.assessment.features is not None
        ]
        return {
            name: _quantiles(row.get(name) for row in rows)
            for name in feature_names
        }

    return {
        "gate_set": [
            "structural",
            "peak",
            "note_rms_min",
            "dc_offset",
            "carrier_relative_balance",
            "modulator_isolated_tvd",
        ],
        "pool_size": len(outcomes),
        "n_passed": sum(1 for item in outcomes if item.passed),
        "n_unique_passed": int(n_unique),
        "failure_counts": dict(sorted(failure_counts.items())),
        "failure_combinations": {
            " | ".join(combo): int(count)
            for combo, count in sorted(
                combo_counts.items(), key=lambda pair: (-pair[1], pair[0])
            )
        },
        "all_candidate_feature_quantiles": feature_quantiles(outcomes),
        "passing_candidate_feature_quantiles": feature_quantiles(
            [item for item in outcomes if item.passed]
        ),
        "selected_target_feature_quantiles": feature_quantiles(selected),
        "pool_size_config": int(config.pool_size),
    }

