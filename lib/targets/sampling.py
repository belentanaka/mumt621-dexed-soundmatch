"""Deterministic native-preset sampling and candidate descriptors."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from dexed import Preset

from lib.base_preset import make_base_preset
from lib.targets.config import TargetPriorConfig
from lib.targets.quality import (
    RenderSpec,
    magnitude_frames,
    validate_active_set,
)

DESCRIPTOR_BANDS = 16
DESCRIPTOR_BAND_LOW_HZ = 50.0
DESCRIPTOR_BAND_HIGH_HZ = 16000.0
DESCRIPTOR_TIME_WINDOWS = 10


def _pick_weighted_index(rng: np.random.Generator, weights: Iterable[float]) -> int:
    probs = np.asarray(tuple(weights), dtype=np.float64)
    probs = probs / np.sum(probs)
    return int(rng.choice(len(probs), p=probs))


def _draw_range(rng: np.random.Generator, inclusive_range: tuple[int, int]) -> int:
    low, high = inclusive_range
    return int(rng.integers(int(low), int(high) + 1))


def sample_native_preset(
    active_ops: Iterable[int],
    rng: np.random.Generator,
    config: TargetPriorConfig | None = None,
) -> Preset:
    """Sample one candidate Preset from the frozen v1 role-based prior."""
    if config is None:
        config = TargetPriorConfig()
    active = validate_active_set(active_ops)

    patch = make_base_preset().to_patch()
    for op in active:
        operator = patch.op[op]
        operator.detune = _draw_range(rng, config.detune_range)
        role = "carrier" if op in (0, 2) else "modulator"

        if role == "carrier":
            envelope_index = _pick_weighted_index(
                rng, (weight for weight, _ in config.carrier_envelopes)
            )
            env = config.carrier_envelopes[envelope_index][1]
            ratio_index = _pick_weighted_index(
                rng, (weight for _, _, weight in config.carrier_pitch_ratios)
            )
            coarse, fine, _ = config.carrier_pitch_ratios[ratio_index]
            attack = _draw_range(rng, config.carrier_attack_rate)
            release = _draw_range(rng, config.carrier_release_rate)
            output_level = _draw_range(rng, config.carrier_output_level)
        else:
            mode_index = _pick_weighted_index(
                rng, (mode.weight for mode in config.modulator_modes)
            )
            mode = config.modulator_modes[mode_index]
            env = mode.envelope
            if (
                mode.color_ratios
                and float(rng.random()) < mode.color_probability
            ):
                ratios = mode.color_ratios
            else:
                ratios = mode.simple_ratios
            ratio_index = int(rng.integers(0, len(ratios)))
            coarse, fine = ratios[ratio_index]
            attack = _draw_range(rng, config.modulator_attack_rate)
            release = _draw_range(rng, config.modulator_release_rate)
            output_level = _draw_range(rng, mode.output_level)

        operator.envelope.rates = [
            int(attack),
            _draw_range(rng, env.r2),
            _draw_range(rng, env.r3),
            int(release),
        ]
        operator.envelope.levels = [
            _draw_range(rng, env.l1),
            _draw_range(rng, env.l2),
            _draw_range(rng, env.l3),
            0,
        ]
        operator.output_level = int(output_level)
        operator.frequency_coarse = int(coarse)
        operator.frequency_fine = int(fine)

    return patch.to_preset()


# ---------------------------------------------------------------------------
# Diversity descriptor and diagnostics
# ---------------------------------------------------------------------------


def diversity_descriptor(
    audio: np.ndarray,
    spec: RenderSpec,
    quality_config: Any | None = None,
) -> np.ndarray:
    """Compact log-band spectral + coarse temporal-envelope descriptor."""
    x = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")

    mags = magnitude_frames(x, spec, quality_config)
    power = mags**2
    mean_power = np.mean(power, axis=0)
    freqs = np.fft.rfftfreq(2048, 1.0 / spec.sample_rate)

    band_edges = np.geomspace(
        DESCRIPTOR_BAND_LOW_HZ,
        min(DESCRIPTOR_BAND_HIGH_HZ, spec.sample_rate / 2.0),
        DESCRIPTOR_BANDS + 1,
    )
    band_energy = np.empty(DESCRIPTOR_BANDS, dtype=np.float64)
    for band in range(DESCRIPTOR_BANDS):
        if band == DESCRIPTOR_BANDS - 1:
            mask = (freqs >= band_edges[band]) & (freqs <= band_edges[band + 1])
        else:
            mask = (freqs >= band_edges[band]) & (freqs < band_edges[band + 1])
        band_energy[band] = float(np.sum(mean_power[mask]))
    spectral_part = np.log10(band_energy + 1e-12)

    note = x[: spec.note_samples]
    windows = np.array_split(note, DESCRIPTOR_TIME_WINDOWS)
    temporal_rms = np.asarray(
        [np.sqrt(np.mean(window**2)) for window in windows], dtype=np.float64
    )
    temporal_part = np.log10(temporal_rms + 1e-6)
    return np.concatenate((spectral_part, temporal_part))




def _candidate_rng(
    master_seed: int,
    active_ops: tuple[int, ...],
    candidate_index: int,
) -> np.random.Generator:
    active_mask = sum(1 << op for op in active_ops)
    return np.random.default_rng(
        np.random.SeedSequence(
            [int(master_seed), int(active_mask), int(candidate_index)]
        )
    )


def _native_key(preset: Preset, active_ops: tuple[int, ...]) -> tuple[int, ...]:
    patch = preset.to_patch()
    key: list[int] = []
    for op in active_ops:
        operator = patch.op[op]
        key.extend(int(value) for value in operator.envelope.rates)
        key.extend(int(value) for value in operator.envelope.levels)
        key.append(int(operator.output_level))
        key.append(int(operator.frequency_coarse))
        key.append(int(operator.frequency_fine))
        key.append(int(operator.detune))
    return tuple(key)
