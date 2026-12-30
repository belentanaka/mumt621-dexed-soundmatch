"""Pool evaluation of sampled target candidates."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np

from lib.base_preset import make_base_preset
from lib.param_space import ParamSpace
from lib.targets.config import TargetGenConfig
from lib.targets.quality import (
    CandidateAssessment,
    RenderSpec,
    SynthRenderer,
    assess_preset,
    validate_active_set,
)
from lib.targets.sampling import (
    _candidate_rng,
    _native_key,
    diversity_descriptor,
    sample_native_preset,
)

@dataclass
class CandidateOutcome:
    candidate_index: int
    passed: bool
    failures: tuple[str, ...]
    assessment: CandidateAssessment | None
    genome: np.ndarray | None = None
    descriptor: np.ndarray | None = None
    native_key: tuple[int, ...] | None = None
    audio_sha256: str | None = None

    def audit_dict(self, *, selected: bool = False) -> dict[str, Any]:
        if self.assessment is not None:
            data = self.assessment.to_dict()
        else:
            data = {
                "passed": self.passed,
                "failures": list(self.failures),
                "features": None,
                "operators": [],
            }
        data["candidate_index"] = int(self.candidate_index)
        data["selected"] = bool(selected)
        if self.native_key is not None:
            data["native_key"] = [int(v) for v in self.native_key]
        if self.genome is not None:
            data["genome"] = [
                float(v) for v in np.asarray(self.genome, dtype=np.float32)
            ]
        if self.audio_sha256 is not None:
            data["audio_sha256"] = self.audio_sha256
        return data


_WORKER_CONTEXT: dict[str, Any] = {}


def _init_worker(
    active_ops: tuple[int, ...],
    config: TargetGenConfig,
) -> None:
    active = validate_active_set(active_ops)
    base = make_base_preset()
    space = ParamSpace.for_operators(base, active)
    _WORKER_CONTEXT.clear()
    _WORKER_CONTEXT.update(
        {
            "active_ops": tuple(active),
            "config": config,
            "space": space,
            "renderer": SynthRenderer(),
            "spec": RenderSpec.from_synth(),
        }
    )


def _evaluate_candidate_task(task: tuple[int, int]) -> CandidateOutcome:
    master_seed, candidate_index = task
    context = _WORKER_CONTEXT
    active_ops: tuple[int, ...] = context["active_ops"]
    config: TargetGenConfig = context["config"]
    space: ParamSpace = context["space"]
    renderer: SynthRenderer = context["renderer"]
    spec: RenderSpec = context["spec"]

    rng = _candidate_rng(master_seed, active_ops, candidate_index)
    sampled = sample_native_preset(active_ops, rng, config.prior)
    genome = space.encode(sampled).astype(np.float32, copy=False)
    preset = space.decode(genome)
    native_key = _native_key(preset, active_ops)

    assessment = assess_preset(renderer, preset, active_ops, spec, config.quality)
    if not assessment.passed:
        return CandidateOutcome(
            candidate_index=candidate_index,
            passed=False,
            failures=assessment.failures,
            assessment=assessment,
            genome=None,
            descriptor=None,
            native_key=native_key,
            audio_sha256=None,
        )

    audio = np.asarray(renderer.render(preset), dtype=np.float32)
    descriptor = diversity_descriptor(np.asarray(audio, dtype=np.float64), spec)
    audio_sha256 = hashlib.sha256(
        np.ascontiguousarray(audio, dtype=np.float32).tobytes(order="C")
    ).hexdigest()
    return CandidateOutcome(
        candidate_index=candidate_index,
        passed=True,
        failures=(),
        assessment=assessment,
        genome=genome,
        descriptor=descriptor,
        native_key=native_key,
        audio_sha256=audio_sha256,
    )


def evaluate_pool(
    master_seed: int,
    active_ops: Iterable[int],
    config: TargetGenConfig,
    workers: int,
) -> list[CandidateOutcome]:
    tasks = [(int(master_seed), index) for index in range(config.pool_size)]
    active = tuple(validate_active_set(active_ops))
    if int(workers) <= 1:
        _init_worker(active, config)
        outcomes = [_evaluate_candidate_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=min(int(workers), config.pool_size),
            initializer=_init_worker,
            initargs=(active, config),
        ) as executor:
            outcomes = list(
                executor.map(_evaluate_candidate_task, tasks, chunksize=8)
            )
    outcomes.sort(key=lambda item: item.candidate_index)
    return outcomes
