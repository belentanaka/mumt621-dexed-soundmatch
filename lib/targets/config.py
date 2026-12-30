"""Frozen target-generation priors, configuration, and seed guards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from lib.targets.quality import QualityConfig

RESERVED_CALIBRATION_AND_V1_MAIN_SEEDS = (300, 666, 700, 999, 20270101)
RESERVED_PILOT_SEEDS = (
    20270311,
    20270312,
    20270313,
    20270314,
    20270315,
    20270316,
)


@dataclass(frozen=True)
class EnvelopeRange:
    """Inclusive native DX7 level/rate ranges for envelope segments."""

    l1: tuple[int, int]
    l2: tuple[int, int]
    l3: tuple[int, int]
    r2: tuple[int, int]
    r3: tuple[int, int]


@dataclass(frozen=True)
class ModulatorMode:
    """Proposal mixture component for a modulator operator."""

    name: str
    weight: float
    simple_ratios: tuple[tuple[int, int], ...]
    color_ratios: tuple[tuple[int, int], ...]
    color_probability: float
    output_level: tuple[int, int]
    envelope: EnvelopeRange


def _default_carrier_envelopes() -> tuple[tuple[float, EnvelopeRange], ...]:
    return (
        (
            0.50,
            EnvelopeRange(
                l1=(92, 99),
                l2=(86, 98),
                l3=(80, 96),
                r2=(55, 84),
                r3=(50, 79),
            ),
        ),
        (
            0.35,
            EnvelopeRange(
                l1=(94, 99),
                l2=(78, 93),
                l3=(70, 89),
                r2=(45, 74),
                r3=(40, 69),
            ),
        ),
        (
            0.15,
            EnvelopeRange(
                l1=(99, 99),
                l2=(65, 87),
                l3=(25, 57),
                r2=(50, 79),
                r3=(45, 74),
            ),
        ),
    )


def _default_modulator_modes() -> tuple[ModulatorMode, ...]:
    return (
        ModulatorMode(
            name="warm",
            weight=0.45,
            simple_ratios=((0, 0), (1, 0), (1, 0), (1, 50), (2, 0)),
            color_ratios=(),
            color_probability=0.0,
            output_level=(58, 82),
            envelope=EnvelopeRange(
                l1=(92, 99),
                l2=(84, 97),
                l3=(74, 93),
                r2=(50, 80),
                r3=(45, 75),
            ),
        ),
        ModulatorMode(
            name="mid",
            weight=0.35,
            simple_ratios=((0, 0), (1, 0), (1, 0), (1, 50), (2, 0), (2, 0), (3, 0)),
            color_ratios=((1, 14), (1, 25), (1, 33), (2, 25)),
            color_probability=0.15,
            output_level=(72, 92),
            envelope=EnvelopeRange(
                l1=(94, 99),
                l2=(86, 99),
                l3=(80, 97),
                r2=(50, 85),
                r3=(45, 80),
            ),
        ),
        ModulatorMode(
            name="bright",
            weight=0.20,
            simple_ratios=((1, 50), (2, 0), (2, 0), (3, 0), (2, 50)),
            color_ratios=((1, 14), (2, 25), (3, 15)),
            color_probability=0.20,
            output_level=(84, 99),
            envelope=EnvelopeRange(
                l1=(96, 99),
                l2=(90, 99),
                l3=(88, 99),
                r2=(55, 85),
                r3=(50, 80),
            ),
        ),
    )


def _validate_range(
    name: str,
    value: tuple[int, int],
    *,
    low: int = 0,
    high: int = 99,
) -> None:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be an inclusive (low, high) pair")
    lo, hi = value
    for bound in (lo, hi):
        if isinstance(bound, (bool, np.bool_)) or not isinstance(
            bound, (int, np.integer)
        ):
            raise ValueError(f"{name} bounds must be integers, got {value!r}")
    if not low <= int(lo) <= int(hi) <= high:
        raise ValueError(
            f"{name} must satisfy {low} <= low <= high <= {high}, got {value!r}"
        )


def _validate_ratio_pair(name: str, pair: tuple[int, int]) -> None:
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError(f"{name} entries must be (coarse, fine) pairs")
    coarse, fine = pair
    if isinstance(coarse, (bool, np.bool_)) or isinstance(fine, (bool, np.bool_)):
        raise ValueError(f"{name} entries must contain integers")
    if not 0 <= int(coarse) <= 31 or not 0 <= int(fine) <= 99:
        raise ValueError(f"{name} entry out of range: {pair!r}")


def _validate_envelope_range(name: str, env: EnvelopeRange) -> None:
    for field_name in ("l1", "l2", "l3"):
        _validate_range(f"{name}.{field_name}", getattr(env, field_name))
    for field_name in ("r2", "r3"):
        _validate_range(f"{name}.{field_name}", getattr(env, field_name))


@dataclass(frozen=True)
class TargetPriorConfig:
    """Frozen v1 role-based native-parameter prior."""

    carrier_pitch_ratios: tuple[tuple[int, int, float], ...] = (
        (0, 0, 1.0),
        (1, 0, 3.0),
        (1, 25, 1.0),
        (1, 50, 1.0),
        (2, 0, 3.0),
        (3, 0, 1.0),
    )
    carrier_envelopes: tuple[tuple[float, EnvelopeRange], ...] = field(
        default_factory=_default_carrier_envelopes
    )
    carrier_output_level: tuple[int, int] = (78, 99)
    carrier_attack_rate: tuple[int, int] = (68, 95)
    carrier_release_rate: tuple[int, int] = (62, 96)
    modulator_modes: tuple[ModulatorMode, ...] = field(
        default_factory=_default_modulator_modes
    )
    modulator_attack_rate: tuple[int, int] = (70, 95)
    modulator_release_rate: tuple[int, int] = (65, 96)
    detune_range: tuple[int, int] = (0, 14)

    def __post_init__(self) -> None:
        if not self.carrier_pitch_ratios:
            raise ValueError("carrier_pitch_ratios must not be empty")
        for pair in self.carrier_pitch_ratios:
            if len(pair) != 3:
                raise ValueError(
                    "carrier pitch entries must be (coarse, fine, weight)"
                )
            _validate_ratio_pair("carrier_pitch_ratios", (pair[0], pair[1]))
            if (
                not np.isfinite(pair[2])
                or isinstance(pair[2], (bool, np.bool_))
                or pair[2] <= 0
            ):
                raise ValueError(
                    "carrier pitch weights must be finite and positive"
                )
        if not self.carrier_envelopes:
            raise ValueError("carrier_envelopes must not be empty")
        for weight, env in self.carrier_envelopes:
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError(
                    "carrier envelope weights must be finite and positive"
                )
            _validate_envelope_range("carrier_envelopes", env)
        _validate_range("carrier_output_level", self.carrier_output_level)
        _validate_range("carrier_attack_rate", self.carrier_attack_rate)
        _validate_range("carrier_release_rate", self.carrier_release_rate)
        _validate_range("modulator_attack_rate", self.modulator_attack_rate)
        _validate_range("modulator_release_rate", self.modulator_release_rate)
        _validate_range("detune_range", self.detune_range, high=14)
        if not self.modulator_modes:
            raise ValueError("modulator_modes must not be empty")
        for mode in self.modulator_modes:
            if not mode.name or not np.isfinite(mode.weight) or mode.weight <= 0:
                raise ValueError("modulator modes need a name and positive weight")
            if not mode.simple_ratios:
                raise ValueError(
                    f"modulator mode {mode.name!r} needs simple_ratios"
                )
            for pair in mode.simple_ratios:
                _validate_ratio_pair(f"{mode.name}.simple_ratios", pair)
            for pair in mode.color_ratios:
                _validate_ratio_pair(f"{mode.name}.color_ratios", pair)
            if not 0.0 <= mode.color_probability <= 1.0:
                raise ValueError(
                    f"modulator mode {mode.name!r}: invalid color_probability"
                )
            if mode.color_probability > 0.0 and not mode.color_ratios:
                raise ValueError(
                    f"modulator mode {mode.name!r}: color_ratios required "
                    "when color_probability > 0"
                )
            _validate_range(f"{mode.name}.output_level", mode.output_level)
            _validate_envelope_range(f"{mode.name}.envelope", mode.envelope)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetPriorConfig":
        if not isinstance(data, Mapping):
            raise ValueError("prior config must be a JSON object/mapping")
        values = dict(data)

        def build_envelope(obj: Any) -> EnvelopeRange:
            if isinstance(obj, EnvelopeRange):
                return obj
            if not isinstance(obj, Mapping):
                raise ValueError(f"invalid envelope range: {obj!r}")
            return EnvelopeRange(
                **{key: tuple(value) for key, value in obj.items()}
            )

        if "carrier_envelopes" in values:
            envelopes = []
            for item in values["carrier_envelopes"]:
                if isinstance(item, EnvelopeRange):
                    raise ValueError(
                        "carrier_envelopes entries must be (weight, range)"
                    )
                weight, env = item
                envelopes.append((float(weight), build_envelope(env)))
            values["carrier_envelopes"] = tuple(envelopes)

        if "carrier_pitch_ratios" in values:
            values["carrier_pitch_ratios"] = tuple(
                (int(c), int(f), float(w))
                for c, f, w in values["carrier_pitch_ratios"]
            )

        if "modulator_modes" in values:
            modes = []
            for item in values["modulator_modes"]:
                if isinstance(item, ModulatorMode):
                    modes.append(item)
                    continue
                if not isinstance(item, Mapping):
                    raise ValueError(f"invalid modulator mode: {item!r}")
                mode_values = dict(item)
                mode_values["simple_ratios"] = tuple(
                    (int(c), int(f))
                    for c, f in mode_values["simple_ratios"]
                )
                mode_values["color_ratios"] = tuple(
                    (int(c), int(f))
                    for c, f in mode_values["color_ratios"]
                )
                mode_values["output_level"] = tuple(
                    mode_values["output_level"]
                )
                mode_values["envelope"] = build_envelope(
                    mode_values["envelope"]
                )
                modes.append(ModulatorMode(**mode_values))
            values["modulator_modes"] = tuple(modes)

        for field_name in (
            "carrier_output_level",
            "carrier_attack_rate",
            "carrier_release_rate",
            "modulator_attack_rate",
            "modulator_release_rate",
            "detune_range",
        ):
            if field_name in values:
                values[field_name] = tuple(values[field_name])
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown prior config keys: {sorted(unknown)}")
        return cls(**values)


# ---------------------------------------------------------------------------
# Canonical generator configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetGenConfig:
    """Frozen v1min generator configuration."""

    config_version: str = "pilot-v1min"
    unlocking_order_zero_based: tuple[int, ...] = (0, 1, 2, 3)
    pool_size: int = 1000
    n_per_test: int = 8
    prior: TargetPriorConfig = field(default_factory=TargetPriorConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    brightness_strata_hz: tuple[float, float] = (650.0, 1400.0)
    register_strata_hz: tuple[float, float] = (320.0, 520.0)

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
        order = tuple(int(v) for v in self.unlocking_order_zero_based)
        if order != (0, 1, 2, 3):
            raise ValueError(
                "unlocking_order_zero_based must be (0, 1, 2, 3), got "
                f"{self.unlocking_order_zero_based!r}"
            )
        object.__setattr__(self, "unlocking_order_zero_based", order)

        for name in ("pool_size", "n_per_test"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or int(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.n_per_test > self.pool_size:
            raise ValueError("n_per_test must not exceed pool_size")

        if not isinstance(self.prior, TargetPriorConfig):
            raise ValueError("prior must be a TargetPriorConfig instance")
        if not isinstance(self.quality, QualityConfig):
            raise ValueError("quality must be a QualityConfig instance")

        for name in ("brightness_strata_hz", "register_strata_hz"):
            thresholds = tuple(getattr(self, name))
            if (
                len(thresholds) != 2
                or not all(
                    not isinstance(t, (bool, np.bool_))
                    and isinstance(t, (int, float, np.floating))
                    and math.isfinite(float(t))
                    and float(t) > 0.0
                    for t in thresholds
                )
                or not (float(thresholds[0]) < float(thresholds[1]))
            ):
                raise ValueError(
                    f"{name} must contain two positive finite increasing thresholds"
                )
            object.__setattr__(
                self, name, (float(thresholds[0]), float(thresholds[1]))
            )

    @property
    def active_sets(self) -> tuple[tuple[int, ...], ...]:
        order = tuple(self.unlocking_order_zero_based)
        return tuple(order[:i] for i in range(1, len(order) + 1))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetGenConfig":
        if not isinstance(data, Mapping):
            raise ValueError("config must be a JSON object/mapping")
        values = dict(data)
        if "prior" in values and isinstance(values["prior"], Mapping):
            values["prior"] = TargetPriorConfig.from_dict(values["prior"])
        if "quality" in values and isinstance(values["quality"], Mapping):
            values["quality"] = QualityConfig.from_dict(values["quality"])
        for name in (
            "unlocking_order_zero_based",
            "brightness_strata_hz",
            "register_strata_hz",
        ):
            if name in values and isinstance(values[name], list):
                values[name] = tuple(values[name])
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
    if config_version.startswith("pilot-"):
        if seed in calibration_and_v1:
            raise ValueError(
                f"seed {seed} is reserved for GA calibration/main-v1; "
                "choose a fresh non-main pilot seed"
            )
    elif config_version.startswith("main-"):
        forbidden = calibration_and_v1 | pilot
        if seed in forbidden:
            raise ValueError(
                f"seed {seed} is reserved (calibration/main-v1/pilot); "
                "choose a fresh main target seed"
            )
    else:
        raise ValueError("config_version must start with 'pilot-' or 'main-'")
    return seed
