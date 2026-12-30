"""Uniform-range target-generation configuration and seed guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from lib.seeds import (
    EXPLORATORY_PILOT_TARGET_SEEDS,
    LEGACY_RESERVED_TARGET_SEEDS,
    RETIRED_SEED_ASSIGNMENTS,
    assignments as seed_assignments,
)

CANDIDATE_OPERATORS = (0, 1, 2, 3)
CARRIERS = (0, 2)
MODULATORS = (1, 3)

RESERVED_CALIBRATION_AND_V1_MAIN_SEEDS = LEGACY_RESERVED_TARGET_SEEDS
RESERVED_RETIRED_PILOT_SEEDS = tuple(
    item.number
    for item in RETIRED_SEED_ASSIGNMENTS
    if item.kind == "target"
)
RESERVED_PILOT_SEEDS = EXPLORATORY_PILOT_TARGET_SEEDS + tuple(
    item.number
    for item in seed_assignments("target")
    if item.role.startswith("uniform_pilot_")
)
ASSIGNED_MAIN_TARGET_SEEDS = tuple(
    item.number
    for item in seed_assignments("target")
    if item.role == "main_uniform"
)

Range = tuple[int, int]


def validate_active_set(active_ops: Iterable[int]) -> tuple[int, ...]:
    """Validate and canonically sort a test's active zero-based operators.

    An active modulator is audible only when its carrier is also active:
    index 1 requires index 0, and index 3 requires index 2.
    """
    ops = tuple(active_ops)
    if not ops:
        raise ValueError("active operator set must not be empty")

    checked: list[int] = []
    for op in ops:
        if isinstance(op, (bool, np.bool_)) or not isinstance(op, (int, np.integer)):
            raise ValueError(f"invalid operator index: {op!r}")
        value = int(op)
        if value not in CANDIDATE_OPERATORS:
            raise ValueError(
                f"operator index {value} is not a candidate operator "
                f"(allowed zero-based indices: {CANDIDATE_OPERATORS})"
            )
        if value in checked:
            raise ValueError(f"duplicate operator index: {value}")
        checked.append(value)

    active = tuple(sorted(checked))
    if 1 in active and 0 not in active:
        raise ValueError(
            "invalid active set: zero-based operator 1 (proposal op 2) is a "
            "modulator that is audible only when carrier index 0 (proposal op 1) "
            "is active"
        )
    if 3 in active and 2 not in active:
        raise ValueError(
            "invalid active set: zero-based operator 3 (proposal op 4) is a "
            "modulator that is audible only when carrier index 2 (proposal op 3) "
            "is active"
        )
    return active


def _validate_range(
    name: str,
    value: Any,
    *,
    low: int,
    high: int,
) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be an inclusive (low, high) pair")
    lo, hi = value
    for bound in (lo, hi):
        if isinstance(bound, (bool, np.bool_)) or not isinstance(
            bound, (int, np.integer)
        ):
            raise ValueError(f"{name} bounds must be integers, got {value!r}")
    lo_int, hi_int = int(lo), int(hi)
    if not low <= lo_int <= hi_int <= high:
        raise ValueError(
            f"{name} must satisfy {low} <= low <= high <= {high}, got {value!r}"
        )
    return lo_int, hi_int


@dataclass(frozen=True)
class RangeTable:
    """Inclusive native DX7 ranges applied uniformly to every active operator."""

    r1: Range = (85, 99)
    r2: Range = (35, 75)
    r3: Range = (35, 75)
    r4: Range = (55, 90)
    l1: Range = (90, 99)
    l2: Range = (70, 99)
    l3: Range = (55, 95)
    l4: Range = (0, 3)
    output_level: Range = (70, 99)
    coarse: Range = (1, 3)
    fine: Range = (0, 15)
    detune: Range = (4, 10)

    def __post_init__(self) -> None:
        limits = {
            "r1": 99,
            "r2": 99,
            "r3": 99,
            "r4": 99,
            "l1": 99,
            "l2": 99,
            "l3": 99,
            "l4": 99,
            "output_level": 99,
            "coarse": 31,
            "fine": 99,
            "detune": 14,
        }
        for name, high in limits.items():
            validated = _validate_range(name, getattr(self, name), low=0, high=high)
            object.__setattr__(self, name, validated)

    def to_dict(self) -> dict[str, list[int]]:
        return {
            name: [int(value[0]), int(value[1])]
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RangeTable":
        if not isinstance(data, Mapping):
            raise ValueError("ranges must be a JSON object/mapping")
        expected = set(cls.__dataclass_fields__)
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"unknown range keys: {sorted(unknown)}")
        missing = expected - set(data)
        if missing:
            raise ValueError(f"missing range keys: {sorted(missing)}")
        return cls(**{key: tuple(data[key]) for key in expected})


@dataclass(frozen=True)
class GateConfig:
    """Viability gate applied to rendered target candidates."""

    peak_min: float = 0.12
    peak_max: float = 0.95
    note_rms_min: float = 0.02

    def __post_init__(self) -> None:
        for name in ("peak_min", "peak_max", "note_rms_min"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.floating))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if not (
            0.0 < float(self.peak_min)
            <= float(self.peak_max)
            <= 1.0
        ):
            raise ValueError("peak bounds must satisfy 0 < peak_min <= peak_max <= 1")
        if float(self.note_rms_min) <= 0.0:
            raise ValueError("note_rms_min must be positive")

    def to_dict(self) -> dict[str, float]:
        return {
            "peak_min": float(self.peak_min),
            "peak_max": float(self.peak_max),
            "note_rms_min": float(self.note_rms_min),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateConfig":
        if not isinstance(data, Mapping):
            raise ValueError("gate config must be a mapping")
        expected = set(cls.__dataclass_fields__)
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"unknown gate keys: {sorted(unknown)}")
        missing = expected - set(data)
        if missing:
            raise ValueError(f"missing gate keys: {sorted(missing)}")
        return cls(**dict(data))


@dataclass(frozen=True)
class TargetGenConfig:
    """Configuration for uniform-range target generation."""

    config_version: str = "pilot-uniform"
    active_sets: tuple[tuple[int, ...], ...] = ((0, 1), (0, 1, 2, 3))
    n_per_test: int = 8
    max_candidates: int = 5000
    ranges: RangeTable = field(default_factory=RangeTable)
    gate: GateConfig = field(default_factory=GateConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.config_version, str) or not self.config_version:
            raise ValueError("config_version must be a non-empty string")
        if not (
            self.config_version.startswith("pilot-")
            or self.config_version.startswith("main-")
        ):
            raise ValueError(
                "config_version must start with 'pilot-' or 'main-', got "
                f"{self.config_version!r}"
            )

        if not isinstance(self.active_sets, (tuple, list)) or not self.active_sets:
            raise ValueError("active_sets must be a non-empty sequence")
        validated_sets: list[tuple[int, ...]] = []
        for raw_active in self.active_sets:
            active = validate_active_set(raw_active)
            if active in validated_sets:
                raise ValueError(f"duplicate active set: {active}")
            validated_sets.append(active)
        if len({len(active) for active in validated_sets}) != len(validated_sets):
            raise ValueError("active sets must have distinct operator counts")
        object.__setattr__(self, "active_sets", tuple(validated_sets))

        for name in ("n_per_test", "max_candidates"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or int(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.max_candidates < self.n_per_test:
            raise ValueError("max_candidates must be at least n_per_test")

        if not isinstance(self.ranges, RangeTable):
            raise ValueError("ranges must be a RangeTable instance")
        if not isinstance(self.gate, GateConfig):
            raise ValueError("gate must be a GateConfig instance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "active_sets": [list(active) for active in self.active_sets],
            "n_per_test": int(self.n_per_test),
            "max_candidates": int(self.max_candidates),
            "ranges": self.ranges.to_dict(),
            "gate": self.gate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetGenConfig":
        if not isinstance(data, Mapping):
            raise ValueError("config must be a JSON object/mapping")
        values = dict(data)
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if "ranges" in values and isinstance(values["ranges"], Mapping):
            values["ranges"] = RangeTable.from_dict(values["ranges"])
        if "gate" in values and isinstance(values["gate"], Mapping):
            values["gate"] = GateConfig.from_dict(values["gate"])
        if "active_sets" in values and isinstance(values["active_sets"], list):
            values["active_sets"] = tuple(
                tuple(int(op) for op in active) for active in values["active_sets"]
            )
        return cls(**values)


def validate_seed_for_config(master_seed: int, config_version: str) -> int:
    if (
        isinstance(master_seed, (bool, np.bool_))
        or not isinstance(master_seed, (int, np.integer))
        or int(master_seed) < 0
    ):
        raise ValueError("master_seed must be a non-negative integer")
    seed = int(master_seed)
    if not isinstance(config_version, str) or not config_version:
        raise ValueError("config_version must be a non-empty string")
    calibration_and_v1 = set(RESERVED_CALIBRATION_AND_V1_MAIN_SEEDS)
    pilot = set(RESERVED_PILOT_SEEDS)
    retired = set(RESERVED_RETIRED_PILOT_SEEDS)
    assigned_main = set(ASSIGNED_MAIN_TARGET_SEEDS)
    if config_version.startswith("pilot-"):
        if seed in calibration_and_v1 or seed in retired or seed in assigned_main:
            raise ValueError(
                f"seed {seed} is reserved for calibration/main-v1 or retired; "
                "choose a fresh non-main pilot seed"
            )
    elif config_version.startswith("main-"):
        forbidden = calibration_and_v1 | pilot | retired
        if seed in forbidden:
            raise ValueError(
                f"seed {seed} is reserved (calibration/main-v1/pilot); "
                "choose a fresh main target seed"
            )
    else:
        raise ValueError("config_version must start with 'pilot-' or 'main-'")
    return seed
