"""Deterministic uniform-range sampling of native DX7 presets."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from dexed import Preset

from lib.core.base_preset import make_base_preset
from lib.targets.config import Range, RangeTable, validate_active_set


def draw_range(rng: np.random.Generator, bounds: Range) -> int:
    """Draw one inclusive integer uniformly from ``bounds``."""
    low, high = bounds
    return int(rng.integers(int(low), int(high) + 1))


def sample_native_preset(
    active_ops: Iterable[int],
    rng: np.random.Generator,
    ranges: RangeTable | None = None,
) -> Preset:
    """Sample one active-operator preset uniformly within the range table."""
    if ranges is None:
        ranges = RangeTable()
    active = validate_active_set(active_ops)

    patch = make_base_preset().to_patch()
    for op in active:
        operator = patch.op[op]
        operator.envelope.rates = [
            draw_range(rng, ranges.r1),
            draw_range(rng, ranges.r2),
            draw_range(rng, ranges.r3),
            draw_range(rng, ranges.r4),
        ]
        operator.envelope.levels = [
            draw_range(rng, ranges.l1),
            draw_range(rng, ranges.l2),
            draw_range(rng, ranges.l3),
            draw_range(rng, ranges.l4),
        ]
        operator.output_level = draw_range(rng, ranges.output_level)
        operator.frequency_coarse = draw_range(rng, ranges.coarse)
        operator.frequency_fine = draw_range(rng, ranges.fine)
        operator.detune = draw_range(rng, ranges.detune)

    return patch.to_preset()


def candidate_rng(
    master_seed: int,
    active_ops: tuple[int, ...],
    candidate_index: int,
) -> np.random.Generator:
    """Return the deterministic RNG stream for one candidate index."""
    active_mask = sum(1 << op for op in active_ops)
    return np.random.default_rng(
        np.random.SeedSequence(
            [int(master_seed), int(active_mask), int(candidate_index)]
        )
    )


def native_key(preset: Preset, active_ops: Iterable[int]) -> tuple[int, ...]:
    """Return the exact native integer parameter tuple for active operators."""
    patch = preset.to_patch()
    key: list[int] = []
    for op in validate_active_set(active_ops):
        operator = patch.op[op]
        key.extend(int(value) for value in operator.envelope.rates)
        key.extend(int(value) for value in operator.envelope.levels)
        key.append(int(operator.output_level))
        key.append(int(operator.frequency_coarse))
        key.append(int(operator.frequency_fine))
        key.append(int(operator.detune))
    return tuple(key)
