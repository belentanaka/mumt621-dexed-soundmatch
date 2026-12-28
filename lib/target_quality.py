"""Pure NumPy feature extraction and minimal core-only target gates.

The active v1min gate stack checks:

* structural operator output-level legality,
* peak amplitude bounds,
* held-note RMS absolute non-silence floor (no upper bound),
* DC-offset ceiling,
* relative active-carrier balance (solo RMS vs the loudest carrier stack),
* isolated-stack modulator spectral effect (TVD >= threshold).

No activity-fraction, centroid/HF/flatness, release-tail, end-point, RMS-upper,
full-mix modulator, or solo/full carrier gates are applied. Acoustic features
for activity/tail/spectral summaries are still extracted as diagnostics.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any, Protocol

import numpy as np
from dexed import Preset

from lib.synth import Synth

CARRIERS = (0, 2)
MODULATORS = (1, 3)
CANDIDATE_OPERATORS = (0, 1, 2, 3)
ALL_OPERATORS = (0, 1, 2, 3, 4, 5)

POWER_FLOOR = 1e-20
VALID_FRAME_FLOOR = 1e-6
STFT_FFT_SIZE = 2048
STFT_HOP_SIZE = 1024


@dataclass(frozen=True)
class RenderSpec:
    """Fixed render settings, normally copied from ``Synth`` constants."""

    sample_rate: int
    midi_note: int
    velocity: int
    note_duration: float
    render_duration: float

    def __post_init__(self) -> None:
        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0 <= self.midi_note <= 127:
            raise ValueError("midi_note must be in [0, 127]")
        if not 0 <= self.velocity <= 127:
            raise ValueError("velocity must be in [0, 127]")
        if not np.isfinite(self.note_duration) or self.note_duration <= 0:
            raise ValueError("note_duration must be finite and positive")
        if (
            not np.isfinite(self.render_duration)
            or self.render_duration <= self.note_duration
        ):
            raise ValueError("render_duration must be finite and exceed note_duration")

    @classmethod
    def from_synth(cls) -> "RenderSpec":
        return cls(
            sample_rate=Synth.SAMPLE_RATE,
            midi_note=Synth.MIDI_NOTE,
            velocity=Synth.VELOCITY,
            note_duration=Synth.NOTE_DURATION,
            render_duration=Synth.RENDER_DURATION,
        )

    @property
    def note_samples(self) -> int:
        return int(self.sample_rate * self.note_duration)

    @property
    def release_samples(self) -> int:
        return self.sample_count - self.note_samples

    @property
    def sample_count(self) -> int:
        return int(self.sample_rate * self.render_duration)


@dataclass(frozen=True)
class QualityConfig:
    """Core-only target gate thresholds."""

    peak_min: float = 0.12
    peak_max: float = 0.95
    note_rms_min: float = 0.02
    dc_offset_max: float = 0.005
    carrier_relative_balance_min: float = 0.30
    modulator_isolated_tvd_min: float = 0.08

    def __post_init__(self) -> None:
        for name in (
            "peak_min",
            "peak_max",
            "note_rms_min",
            "dc_offset_max",
            "carrier_relative_balance_min",
            "modulator_isolated_tvd_min",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.floating))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if not (0.0 < float(self.peak_min) <= float(self.peak_max) <= 1.0):
            raise ValueError("peak bounds must satisfy 0 < peak_min <= peak_max <= 1")
        if not (0.0 < float(self.carrier_relative_balance_min) <= 1.0):
            raise ValueError("carrier_relative_balance_min must be in (0, 1]")
        if not (0.0 < float(self.modulator_isolated_tvd_min) <= 1.0):
            raise ValueError("modulator_isolated_tvd_min must be in (0, 1]")
        if float(self.dc_offset_max) <= 0.0:
            raise ValueError("dc_offset_max must be positive")
        if float(self.note_rms_min) <= 0.0:
            raise ValueError("note_rms_min must be positive")

    def to_dict(self) -> dict[str, float]:
        return {
            "peak_min": float(self.peak_min),
            "peak_max": float(self.peak_max),
            "note_rms_min": float(self.note_rms_min),
            "dc_offset_max": float(self.dc_offset_max),
            "carrier_relative_balance_min": float(
                self.carrier_relative_balance_min
            ),
            "modulator_isolated_tvd_min": float(self.modulator_isolated_tvd_min),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QualityConfig":
        if not isinstance(data, Mapping):
            raise ValueError("quality config must be a mapping")
        expected = set(cls.__dataclass_fields__)
        unknown = set(data) - expected
        if unknown:
            raise ValueError(f"unknown quality keys: {sorted(unknown)}")
        return cls(**dict(data))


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


def operator_role(op_index: int) -> str:
    if op_index in CARRIERS:
        return "carrier"
    if op_index in MODULATORS:
        return "modulator"
    raise ValueError(f"operator index {op_index} is not a candidate operator")


def preset_structure_failures(
    preset: Preset,
    active_ops: Iterable[int],
) -> tuple[str, ...]:
    """Check output levels of active and silenced operators in a preset."""
    active = validate_active_set(active_ops)
    patch = preset.to_patch()
    failures: list[str] = []
    for op in ALL_OPERATORS:
        level = int(patch.op[op].output_level)
        if op in active:
            if level <= 0:
                failures.append(f"active_output_level:{op}")
        elif level != 0:
            failures.append(f"inactive_output_level:{op}")
    return tuple(failures)


@dataclass(frozen=True)
class AudioFeatures:
    peak: float
    note_rms: float
    dc_offset: float
    active_frame_fraction: float
    tail_rms_ratio: float
    end_abs_peak_ratio: float
    spectral_centroid_hz: float
    hf_power_share: float
    spectral_flatness: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class OperatorContribution:
    op_index: int
    role: str
    carrier_solo_rms: float | None = None
    carrier_relative_balance: float | None = None
    modulator_isolated_tvd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateAssessment:
    features: AudioFeatures | None
    operators: tuple[OperatorContribution, ...]
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.features is not None and not self.failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "features": (
                self.features.to_dict() if self.features is not None else None
            ),
            "operators": [item.to_dict() for item in self.operators],
        }


class PresetRenderer(Protocol):
    spec: RenderSpec

    def render(self, preset: Preset) -> np.ndarray: ...


class SynthRenderer:
    """Thin renderer around ``Synth`` with the shared fixed render spec."""

    def __init__(self) -> None:
        self._synth = Synth()
        self.spec = RenderSpec.from_synth()

    def render(self, preset: Preset) -> np.ndarray:
        self._synth.load_preset(preset)
        return np.asarray(self._synth.render())


def magnitude_frames(
    audio: np.ndarray,
    spec: RenderSpec,
    config: Any | None = None,
) -> np.ndarray:
    """Return STFT magnitude frames over the held note region."""
    x = np.asarray(audio)
    if x.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {x.shape}")
    if len(x) != spec.sample_count:
        raise ValueError(
            f"expected {spec.sample_count} samples, got {len(x)}"
        )

    fft_size = int(getattr(config, "stft_fft_size", STFT_FFT_SIZE))
    hop_size = int(getattr(config, "stft_hop_size", STFT_HOP_SIZE))
    if fft_size <= 0 or hop_size <= 0:
        raise ValueError("STFT sizes must be positive")
    note_samples = spec.note_samples
    if note_samples < fft_size:
        raise ValueError(
            f"held note ({note_samples} samples) is shorter than FFT size {fft_size}"
        )

    x64 = np.asarray(x, dtype=np.float64)
    note = x64[:note_samples]
    frame_view = np.lib.stride_tricks.sliding_window_view(note, fft_size)[::hop_size]
    window = np.hanning(fft_size)
    return np.abs(np.fft.rfft(frame_view * window, axis=1))


def extract_audio_features(
    audio: np.ndarray,
    spec: RenderSpec,
    config: Any | None = None,
) -> AudioFeatures:
    """Compute time-domain and spectral diagnostic features for one render."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"audio must be one-dimensional, got shape {x.shape}")
    if len(x) != spec.sample_count:
        raise ValueError(
            f"expected {spec.sample_count} samples, got {len(x)}"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")

    note = x[: spec.note_samples]
    peak = float(np.max(np.abs(x)))
    note_rms = float(np.sqrt(np.mean(note**2)))
    dc_offset = float(abs(np.mean(x)))

    frame_length = int(round(0.05 * spec.sample_rate))
    if frame_length <= 0:
        raise ValueError("active frame window must cover at least one sample")
    frame_count = len(note) // frame_length
    if frame_count <= 0:
        raise ValueError("held note is shorter than one active-frame window")
    frame_rms = np.sqrt(
        np.mean(note[: frame_count * frame_length].reshape(-1, frame_length) ** 2, axis=1)
    )
    max_frame_rms = float(np.max(frame_rms))
    if max_frame_rms > 0.0:
        threshold = 0.1 * max_frame_rms  # -20 dB
        active_frame_fraction = float(np.mean(frame_rms >= threshold))
    else:
        active_frame_fraction = 0.0

    tail_length = max(1, int(round(0.20 * spec.release_samples)))
    tail = x[-tail_length:]
    tail_rms = float(np.sqrt(np.mean(tail**2)))
    tail_rms_ratio = tail_rms / (note_rms + POWER_FLOOR)
    end_abs_peak_ratio = float(abs(x[-1])) / (peak + POWER_FLOOR)

    mags = magnitude_frames(x, spec, config)
    power = mags**2
    freqs = np.fft.rfftfreq(STFT_FFT_SIZE, 1.0 / spec.sample_rate)
    frame_power = np.sum(power, axis=1)
    total_power = float(np.sum(power))

    safe_frame_power = np.where(frame_power > 0.0, frame_power, 1.0)
    frame_centroids = (power @ freqs) / safe_frame_power
    frame_centroids = np.where(frame_power > 0.0, frame_centroids, 0.0)
    spectral_centroid_hz = float(np.mean(frame_centroids))

    if total_power > 0.0:
        hf_power_share = float(
            np.sum(power[:, freqs >= 6000.0]) / total_power
        )
    else:
        hf_power_share = 0.0

    log_mean = np.mean(np.log(power + POWER_FLOOR), axis=1)
    arithmetic_mean = np.mean(power, axis=1) + POWER_FLOOR
    spectral_flatness = float(np.mean(np.exp(log_mean) / arithmetic_mean))

    return AudioFeatures(
        peak=peak,
        note_rms=note_rms,
        dc_offset=dc_offset,
        active_frame_fraction=active_frame_fraction,
        tail_rms_ratio=tail_rms_ratio,
        end_abs_peak_ratio=end_abs_peak_ratio,
        spectral_centroid_hz=spectral_centroid_hz,
        hf_power_share=hf_power_share,
        spectral_flatness=spectral_flatness,
    )


def spectral_tvd(
    audio: np.ndarray,
    reference_audio: np.ndarray,
    spec: RenderSpec,
    config: Any | None = None,
) -> float:
    """Mean per-frame total-variation distance between normalized spectra."""
    mags = magnitude_frames(audio, spec, config)
    ref_mags = magnitude_frames(reference_audio, spec, config)
    sums = np.sum(mags, axis=1)
    ref_sums = np.sum(ref_mags, axis=1)
    valid = (sums > VALID_FRAME_FLOOR) & (ref_sums > VALID_FRAME_FLOOR)
    if not np.any(valid):
        return 0.0

    normalized = mags[valid] / sums[valid, None]
    ref_normalized = ref_mags[valid] / ref_sums[valid, None]
    per_frame = 0.5 * np.sum(np.abs(normalized - ref_normalized), axis=1)
    return float(np.mean(per_frame))


def mute_operators(preset: Preset, op_indices: Iterable[int]) -> Preset:
    """Return a copy with the listed operators' output levels set to zero."""
    patch = preset.to_patch()
    for raw_op in op_indices:
        op = int(raw_op)
        if not 0 <= op < 6:
            raise ValueError(f"invalid operator index: {op}")
        patch.op[op].output_level = 0
    return patch.to_preset()


def _rms(x: np.ndarray) -> float:
    array = np.asarray(x, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(array**2)))


def assess_preset(
    renderer: Any,
    preset: Preset,
    active_ops: Iterable[int],
    spec: RenderSpec,
    config: QualityConfig | None = None,
) -> CandidateAssessment:
    """Run structural, basic-audio, and core causal gates on one candidate."""
    if config is None:
        config = QualityConfig()
    active = validate_active_set(active_ops)
    renderer_spec = getattr(renderer, "spec", spec)
    if renderer_spec != spec:
        raise ValueError(
            f"renderer spec {renderer_spec} does not match analysis spec {spec}"
        )

    structural = preset_structure_failures(preset, active)
    if structural:
        return CandidateAssessment(
            features=None, operators=(), failures=structural
        )

    full = np.asarray(renderer.render(preset), dtype=np.float64)
    if not np.all(np.isfinite(full)):
        return CandidateAssessment(
            features=None, operators=(), failures=("finite",)
        )

    features = extract_audio_features(full, spec)
    failures: list[str] = []
    if not (config.peak_min <= features.peak <= config.peak_max):
        failures.append("peak")
    if features.note_rms < config.note_rms_min:
        failures.append("note_rms_min")
    if features.dc_offset > config.dc_offset_max:
        failures.append("dc_offset")
    if failures:
        return CandidateAssessment(
            features=features, operators=(), failures=tuple(failures)
        )

    operators: list[OperatorContribution] = []
    carrier_ops = [op for op in active if op in CARRIERS]
    carrier_solos: dict[int, float] = {}
    for op in carrier_ops:
        ablated = np.asarray(
            renderer.render(mute_operators(preset, [op])), dtype=np.float64
        )
        solo = full - ablated
        carrier_solos[op] = _rms(solo)

    loudest_solo = max(carrier_solos.values()) if carrier_solos else 0.0
    for op in carrier_ops:
        solo_rms = carrier_solos[op]
        relative = solo_rms / (loudest_solo + 1e-20)
        operators.append(
            OperatorContribution(
                op_index=op,
                role="carrier",
                carrier_solo_rms=float(solo_rms),
                carrier_relative_balance=float(relative),
            )
        )
        if relative < config.carrier_relative_balance_min:
            failures.append(f"carrier_balance:{op}")

    for car, mod in ((0, 1), (2, 3)):
        if car not in active or mod not in active:
            continue
        other_carrier = 2 if car == 0 else 0
        stack_full = np.asarray(
            renderer.render(mute_operators(preset, [other_carrier])),
            dtype=np.float64,
        )
        stack_muted = np.asarray(
            renderer.render(mute_operators(preset, [other_carrier, mod])),
            dtype=np.float64,
        )
        distance = float(spectral_tvd(stack_full, stack_muted, spec))
        operators.append(
            OperatorContribution(
                op_index=mod,
                role="modulator",
                modulator_isolated_tvd=distance,
            )
        )
        if distance < config.modulator_isolated_tvd_min:
            failures.append(f"modulator_utilization:{mod}")

    return CandidateAssessment(
        features=features,
        operators=tuple(operators),
        failures=tuple(failures),
    )
