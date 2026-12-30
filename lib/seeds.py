"""Central registry of committed target, run, and bootstrap seeds.

Numbers are allocated explicitly in this file. Nothing allocates a seed by
scanning output directories or by modifying this registry at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SeedAssignment:
    kind: str
    role: str
    number: int


SEED_ASSIGNMENTS: tuple[SeedAssignment, ...] = (
    SeedAssignment("target", "uniform_pilot_screen", 101),
    SeedAssignment("target", "uniform_pilot_confirm", 102),
    SeedAssignment("target", "uniform_pilot_scratch", 103),
    SeedAssignment("target", "main_uniform", 104),
    SeedAssignment("run", "calibration_screen", 201),
    SeedAssignment("run", "calibration_confirm", 202),
    SeedAssignment("bootstrap", "calibration", 203),
    SeedAssignment("run", "main_campaign", 204),
    SeedAssignment("bootstrap", "main_analysis", 205),
)

# Existing archived seeds remain unavailable. They are not assignments for the
# new study and must never be reused as target or search seeds.
LEGACY_RESERVED_TARGET_SEEDS: tuple[int, ...] = (
    300,
    666,
    700,
    999,
    20270101,
    20270401,
)
EXPLORATORY_PILOT_TARGET_SEEDS: tuple[int, ...] = tuple(
    range(20270311, 20270317)
)
RETIRED_SEED_ASSIGNMENTS: tuple[SeedAssignment, ...] = (
    SeedAssignment("target", "retired_v1_uniform_pilot_screen", 20270601),
    SeedAssignment("target", "retired_v1_uniform_pilot_confirm", 20270602),
    SeedAssignment("target", "retired_v1_uniform_pilot_scratch", 20270701),
)

_ALL_KINDS = ("target", "run", "bootstrap")
_START_BY_KIND = {"target": 100, "run": 200, "bootstrap": 200}


def assignments(kind: str) -> tuple[SeedAssignment, ...]:
    if kind not in _ALL_KINDS:
        raise ValueError(f"unknown seed kind: {kind!r}")
    return tuple(item for item in SEED_ASSIGNMENTS if item.kind == kind)


def require_seed(kind: str, role: str) -> int:
    matches = [
        item.number
        for item in assignments(kind)
        if item.role == role
    ]
    if len(matches) != 1:
        raise KeyError(f"seed role is not registered: {kind}/{role}")
    return int(matches[0])


def all_registered_numbers() -> set[int]:
    values = {item.number for item in SEED_ASSIGNMENTS}
    values.update(item.number for item in RETIRED_SEED_ASSIGNMENTS)
    values.update(LEGACY_RESERVED_TARGET_SEEDS)
    values.update(EXPLORATORY_PILOT_TARGET_SEEDS)
    return values


def next_available(kind: str) -> int:
    """Return the next unused number in the kind's reserved block.

    This is informational only. The caller must add the assignment explicitly
    before any experiment uses it.
    """
    if kind not in _START_BY_KIND:
        raise ValueError(f"unknown seed kind: {kind!r}")
    used = all_registered_numbers()
    start = _START_BY_KIND[kind]
    assigned_in_block = [
        item.number
        for item in SEED_ASSIGNMENTS
        if start <= item.number < start + 100
    ]
    number = max([start, *assigned_in_block]) + 1
    while number in used:
        number += 1
    return number


def validate_registry() -> None:
    active_numbers = [item.number for item in SEED_ASSIGNMENTS]
    if len(active_numbers) != len(set(active_numbers)):
        raise ValueError("duplicate active seed assignments")
    retired_numbers = [item.number for item in RETIRED_SEED_ASSIGNMENTS]
    if len(retired_numbers) != len(set(retired_numbers)):
        raise ValueError("duplicate retired seed assignments")
    if set(active_numbers) & set(retired_numbers):
        raise ValueError("a retired seed number is assigned again")
    if set(active_numbers) & set(LEGACY_RESERVED_TARGET_SEEDS):
        raise ValueError("a legacy reserved seed number is assigned again")
    if set(active_numbers) & set(EXPLORATORY_PILOT_TARGET_SEEDS):
        raise ValueError("an exploratory pilot seed number is assigned again")
    roles = [(item.kind, item.role) for item in SEED_ASSIGNMENTS]
    if len(roles) != len(set(roles)):
        raise ValueError("duplicate seed role")


validate_registry()


__all__ = [
    "EXPLORATORY_PILOT_TARGET_SEEDS",
    "LEGACY_RESERVED_TARGET_SEEDS",
    "RETIRED_SEED_ASSIGNMENTS",
    "SEED_ASSIGNMENTS",
    "SeedAssignment",
    "all_registered_numbers",
    "assignments",
    "next_available",
    "require_seed",
    "validate_registry",
]
