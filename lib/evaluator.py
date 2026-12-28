"""Cached audio-fitness evaluators and per-evaluation trace logging.

The evaluator owns the fixed render path (``Synth``), the frozen MRSTFT loss
configuration, and a normalized-genome ``ParamSpace`` for one target and one
operator-unlocking test. It never caches candidate losses: every call renders,
scores, and returns a Python float so it can be passed directly as the
objective callable of ``GASearch``.

``BestSoFarLogger`` wraps any scalar objective callable and records raw
fitness and best-so-far fitness at every evaluation without modifying
``GASearch``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import auraloss
import numpy as np
import torch

from lib.base_preset import make_base_preset
from lib.param_space import ParamSpace
from lib.synth import Synth


@dataclass(frozen=True)
class MRSTFTLossSpec:
    """Explicit MultiResolutionSTFTLoss configuration.

    Defaults match ``auraloss`` 0.4.0's ``MultiResolutionSTFTLoss`` defaults
    and ``lib.loss.mrstft_loss``. Keeping the resolved settings explicit lets
    manifests record exactly which loss produced each run.
    """

    sample_rate: int = 44100
    fft_sizes: tuple[int, ...] = (1024, 2048, 512)
    hop_sizes: tuple[int, ...] = (120, 240, 50)
    win_lengths: tuple[int, ...] = (600, 1200, 240)
    w_sc: float = 1.0
    w_log_mag: float = 1.0
    w_lin_mag: float = 0.0
    scale: str | None = None

    def validate(self) -> None:
        for name in ("sample_rate",):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or int(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        sizes = (
            self.fft_sizes,
            self.hop_sizes,
            self.win_lengths,
        )
        if not all(isinstance(item, tuple) for item in sizes):
            raise ValueError("fft_sizes, hop_sizes, and win_lengths must be tuples")
        if not sizes[0]:
            raise ValueError("fft_sizes must not be empty")
        if len(sizes[0]) != len(sizes[1]) or len(sizes[0]) != len(sizes[2]):
            raise ValueError(
                "fft_sizes, hop_sizes, and win_lengths must have equal length"
            )
        for field_name in ("fft_sizes", "hop_sizes", "win_lengths"):
            for value in getattr(self, field_name):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, np.integer))
                    or int(value) <= 0
                ):
                    raise ValueError(f"{field_name} must contain positive integers")
        for field_name in ("w_sc", "w_log_mag", "w_lin_mag"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.floating))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{field_name} must be finite and non-negative")
        if self.scale is not None and not isinstance(self.scale, str):
            raise ValueError("scale must be None or a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": int(self.sample_rate),
            "fft_sizes": [int(value) for value in self.fft_sizes],
            "hop_sizes": [int(value) for value in self.hop_sizes],
            "win_lengths": [int(value) for value in self.win_lengths],
            "w_sc": float(self.w_sc),
            "w_log_mag": float(self.w_log_mag),
            "w_lin_mag": float(self.w_lin_mag),
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MRSTFTLossSpec":
        expected = {
            "sample_rate",
            "fft_sizes",
            "hop_sizes",
            "win_lengths",
            "w_sc",
            "w_log_mag",
            "w_lin_mag",
            "scale",
        }
        if set(data) != expected:
            raise ValueError(
                f"unexpected MRSTFTLossSpec keys: {sorted(set(data) ^ expected)}"
            )
        spec = cls(
            sample_rate=int(data["sample_rate"]),
            fft_sizes=tuple(int(v) for v in data["fft_sizes"]),
            hop_sizes=tuple(int(v) for v in data["hop_sizes"]),
            win_lengths=tuple(int(v) for v in data["win_lengths"]),
            w_sc=float(data["w_sc"]),
            w_log_mag=float(data["w_log_mag"]),
            w_lin_mag=float(data["w_lin_mag"]),
            scale=data["scale"],
        )
        spec.validate()
        return spec


def build_mrstft_loss(
    spec: MRSTFTLossSpec,
    device: str = "cpu",
) -> auraloss.freq.MultiResolutionSTFTLoss:
    """Build the loss described by ``spec`` and verify its resolved fields."""
    spec.validate()
    loss_fn = auraloss.freq.MultiResolutionSTFTLoss(
        fft_sizes=list(spec.fft_sizes),
        hop_sizes=list(spec.hop_sizes),
        win_lengths=list(spec.win_lengths),
        w_sc=float(spec.w_sc),
        w_log_mag=float(spec.w_log_mag),
        w_lin_mag=float(spec.w_lin_mag),
        scale=spec.scale,
        sample_rate=float(spec.sample_rate),
    )
    if list(loss_fn.fft_sizes) != list(spec.fft_sizes):
        raise RuntimeError("constructed loss fft_sizes do not match spec")
    if list(loss_fn.hop_sizes) != list(spec.hop_sizes):
        raise RuntimeError("constructed loss hop_sizes do not match spec")
    if list(loss_fn.win_lengths) != list(spec.win_lengths):
        raise RuntimeError("constructed loss win_lengths do not match spec")
    if len(loss_fn.stft_losses) != len(spec.fft_sizes):
        raise RuntimeError("constructed loss resolution count does not match spec")
    for sub_loss, fft_size, hop_size, win_length in zip(
        loss_fn.stft_losses,
        spec.fft_sizes,
        spec.hop_sizes,
        spec.win_lengths,
    ):
        if int(sub_loss.fft_size) != int(fft_size):
            raise RuntimeError("constructed sub-loss fft_size does not match spec")
        if int(sub_loss.hop_size) != int(hop_size):
            raise RuntimeError("constructed sub-loss hop_size does not match spec")
        if int(sub_loss.win_length) != int(win_length):
            raise RuntimeError("constructed sub-loss win_length does not match spec")
        if float(sub_loss.w_sc) != float(spec.w_sc):
            raise RuntimeError("constructed sub-loss w_sc does not match spec")
        if float(sub_loss.w_log_mag) != float(spec.w_log_mag):
            raise RuntimeError("constructed sub-loss w_log_mag does not match spec")
        if float(sub_loss.w_lin_mag) != float(spec.w_lin_mag):
            raise RuntimeError("constructed sub-loss w_lin_mag does not match spec")
        if sub_loss.scale != spec.scale:
            raise RuntimeError("constructed sub-loss scale does not match spec")
        if float(sub_loss.sample_rate) != float(spec.sample_rate):
            raise RuntimeError("constructed sub-loss sample_rate does not match spec")
    if device != "cpu":
        loss_fn = loss_fn.to(device)
    return loss_fn


class TargetEvaluator:
    """Evaluate normalized genomes against one fixed target audio signal.

    Candidate audio is always passed first to MRSTFT and the target second,
    matching the frozen loss convention. No candidate fitness caching is
    performed.
    """

    def __init__(
        self,
        active_ops: list[int] | tuple[int, ...],
        target_audio: np.ndarray,
        loss_spec: MRSTFTLossSpec | None = None,
        device: str = "cpu",
        *,
        synth: Synth | None = None,
        loss_fn: auraloss.freq.MultiResolutionSTFTLoss | None = None,
    ) -> None:
        if loss_spec is None:
            loss_spec = MRSTFTLossSpec()
        loss_spec.validate()
        self._active_ops = tuple(int(op) for op in active_ops)
        self._space = ParamSpace.for_operators(
            make_base_preset(), self._active_ops
        )
        self._loss_spec = loss_spec
        self._device = torch.device(device)
        self._synth = Synth() if synth is None else synth
        if loss_fn is None:
            self._loss_fn = build_mrstft_loss(loss_spec, str(self._device))
        else:
            self._loss_fn = loss_fn

        audio = np.asarray(target_audio)
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError(
                f"target_audio must be non-empty and one-dimensional, got shape {audio.shape}"
            )
        audio32 = np.ascontiguousarray(audio, dtype=np.float32)
        if not np.all(np.isfinite(audio32)):
            raise ValueError("target_audio contains non-finite samples")
        self._target_tensor = torch.from_numpy(audio32).view(1, 1, -1)
        self._target_tensor = self._target_tensor.to(self._device)
        self._silence_tensor = torch.zeros_like(self._target_tensor)
        with torch.no_grad():
            silence_loss = float(
                self._loss_fn(self._silence_tensor, self._target_tensor).item()
            )
        if not math.isfinite(silence_loss) or silence_loss <= 0.0:
            raise ValueError(
                "silence-to-target loss must be finite and positive, "
                f"got {silence_loss!r}"
            )
        self._silence_loss = silence_loss

    @property
    def active_ops(self) -> tuple[int, ...]:
        return self._active_ops

    @property
    def n_params(self) -> int:
        return self._space.n_params

    @property
    def loss_spec(self) -> MRSTFTLossSpec:
        return self._loss_spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def silence_loss(self) -> float:
        """MRSTFT(silence, target), used to normalize fitness across targets."""
        return self._silence_loss

    def evaluate(self, genome: np.ndarray) -> float:
        preset = self._space.decode(genome)
        self._synth.load_preset(preset)
        audio = np.ascontiguousarray(self._synth.render(), dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError(
                f"rendered audio must be non-empty and one-dimensional, got {audio.shape}"
            )
        if not np.all(np.isfinite(audio)):
            raise ValueError("rendered audio contains non-finite samples")
        candidate = torch.from_numpy(audio).view(1, 1, -1)
        if self._device.type != "cpu":
            candidate = candidate.to(self._device)
        with torch.no_grad():
            value = float(
                self._loss_fn(candidate, self._target_tensor).item()
            )
        if not math.isfinite(value):
            raise ValueError(f"loss returned non-finite fitness: {value!r}")
        return value

    def __call__(self, genome: np.ndarray) -> float:
        return self.evaluate(genome)


def validate_trace_arrays(
    fitness: np.ndarray,
    best_so_far: np.ndarray,
) -> None:
    """Validate a per-evaluation fitness trace and its running minimum."""
    fitness = np.asarray(fitness, dtype=np.float64)
    best_so_far = np.asarray(best_so_far, dtype=np.float64)
    if fitness.ndim != 1 or best_so_far.ndim != 1:
        raise ValueError("fitness and best_so_far must be one-dimensional")
    if fitness.size == 0:
        raise ValueError("trace must contain at least one evaluation")
    if fitness.shape != best_so_far.shape:
        raise ValueError("fitness and best_so_far must have equal length")
    if not np.all(np.isfinite(fitness)) or not np.all(np.isfinite(best_so_far)):
        raise ValueError("trace contains non-finite values")
    expected = np.minimum.accumulate(fitness)
    if not np.array_equal(best_so_far, expected):
        raise ValueError("best_so_far is not the running minimum of fitness")


class BestSoFarLogger:
    """Wrap a scalar objective and log raw and best-so-far fitness.

    Fitness values are stored as ``float64`` sequences in call order; every
    call is counted, including initial-population members and duplicates.
    """

    def __init__(
        self,
        evaluate: Callable[[np.ndarray], float],
        max_evaluations: int,
    ) -> None:
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        if (
            isinstance(max_evaluations, bool)
            or not isinstance(max_evaluations, (int, np.integer))
            or int(max_evaluations) <= 0
        ):
            raise ValueError("max_evaluations must be a positive integer")
        self._evaluate = evaluate
        self._max_evaluations = int(max_evaluations)
        self._fitness = np.empty(self._max_evaluations, dtype=np.float64)
        self._best_so_far = np.empty(self._max_evaluations, dtype=np.float64)
        self._count = 0
        self._best = math.inf

    @property
    def count(self) -> int:
        return self._count

    @property
    def max_evaluations(self) -> int:
        return self._max_evaluations

    @property
    def is_complete(self) -> bool:
        return self._count == self._max_evaluations

    def __call__(self, genome: np.ndarray) -> float:
        if self._count >= self._max_evaluations:
            raise RuntimeError(
                f"logger already recorded {self._max_evaluations} evaluations"
            )
        value = float(self._evaluate(genome))
        if not math.isfinite(value):
            raise ValueError(f"objective returned non-finite fitness: {value!r}")
        self._fitness[self._count] = value
        if value < self._best:
            self._best = value
        self._best_so_far[self._count] = self._best
        self._count += 1
        return value

    def finalize(
        self,
        expected_evaluations: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if expected_evaluations is not None:
            expected = int(expected_evaluations)
            if self._count != expected:
                raise RuntimeError(
                    f"expected {expected} evaluations, recorded {self._count}"
                )
        fitness = self._fitness[: self._count].copy()
        best_so_far = self._best_so_far[: self._count].copy()
        validate_trace_arrays(fitness, best_so_far)
        return fitness, best_so_far
