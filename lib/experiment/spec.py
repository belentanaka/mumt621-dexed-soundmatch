"""Immutable specifications for experiment runs and campaigns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from lib.evaluation.evaluator import validate_trace_arrays
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig

SearchConfig = GAConfig | CMAConfig | RandomSearchConfig

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _validate_identifier(name: str, value: object) -> str:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{name} must contain only letters, digits, '.', '_', and '-'"
        )
    return value


def _validate_int_index(name: str, value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def search_config_to_dict(config: SearchConfig) -> dict[str, Any]:
    if isinstance(config, GAConfig):
        data = asdict(config)
        return {"method": "ga", **data}
    if isinstance(config, CMAConfig):
        data = asdict(config)
        return {"method": "cma", **data}
    if isinstance(config, RandomSearchConfig):
        data = asdict(config)
        return {"method": "random", **data}
    raise TypeError(f"unsupported search config type: {type(config).__name__}")


def search_config_from_dict(data: Mapping[str, Any]) -> SearchConfig:
    if not isinstance(data, Mapping):
        raise ValueError("search config must be a mapping")
    values = dict(data)
    method = values.pop("method", None)
    if method == "ga":
        config: SearchConfig = GAConfig(**values)
    elif method == "cma":
        config = CMAConfig(**values)
    elif method == "random":
        config = RandomSearchConfig(**values)
    else:
        raise ValueError(f"unknown search method: {method!r}")
    if not isinstance(config.n_evaluations, int) or config.n_evaluations <= 0:
        raise ValueError("n_evaluations must be a positive integer")
    return config


def _search_method(config: SearchConfig) -> str:
    if isinstance(config, GAConfig):
        return "ga"
    if isinstance(config, CMAConfig):
        return "cma"
    if isinstance(config, RandomSearchConfig):
        return "random"
    raise TypeError(f"unsupported search config type: {type(config).__name__}")


@dataclass(frozen=True)
class TargetRef:
    """One target within a target suite."""

    test_idx: int
    target_idx: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "test_idx", _validate_int_index("test_idx", self.test_idx))
        object.__setattr__(
            self, "target_idx", _validate_int_index("target_idx", self.target_idx)
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "test_idx": self.test_idx,
            "target_idx": self.target_idx,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetRef":
        return cls(
            test_idx=int(data["test_idx"]),
            target_idx=int(data["target_idx"]),
        )


@dataclass(frozen=True)
class RunSpec:
    """A single search run against one target with explicit seed entropy."""

    run_id: str
    config_id: str
    search_config: SearchConfig
    target: TargetRef
    seed_entropy: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_identifier("run_id", self.run_id)
        _validate_identifier("config_id", self.config_id)
        _search_method(self.search_config)
        if not isinstance(self.target, TargetRef):
            raise TypeError("target must be a TargetRef")
        entropy = tuple(self.seed_entropy)
        if not entropy:
            raise ValueError("seed_entropy must not be empty")
        for value in entropy:
            _validate_int_index("seed_entropy value", value)
        object.__setattr__(self, "seed_entropy", entropy)

    @property
    def method(self) -> str:
        return _search_method(self.search_config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config_id": self.config_id,
            "search_config": search_config_to_dict(self.search_config),
            "target": self.target.to_dict(),
            "seed_entropy": list(self.seed_entropy),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunSpec":
        return cls(
            run_id=str(data["run_id"]),
            config_id=str(data["config_id"]),
            search_config=search_config_from_dict(data["search_config"]),
            target=TargetRef.from_dict(data["target"]),
            seed_entropy=tuple(int(v) for v in data["seed_entropy"]),
        )


@dataclass(frozen=True)
class CampaignSpec:
    """A reproducible collection of runs over one fixed target suite."""

    campaign_id: str
    runs: tuple[RunSpec, ...]
    target_suite_dir: Path
    target_manifest_digest: str
    device: str
    provenance: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _validate_identifier("campaign_id", self.campaign_id)
        object.__setattr__(self, "runs", tuple(self.runs))
        if not self.runs:
            raise ValueError("campaign must contain at least one run")
        if not all(isinstance(run, RunSpec) for run in self.runs):
            raise TypeError("runs must contain RunSpec instances")
        run_ids = [run.run_id for run in self.runs]
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("campaign contains duplicate run IDs")
        object.__setattr__(self, "target_suite_dir", Path(self.target_suite_dir))
        if not self.target_manifest_digest:
            raise ValueError("target_manifest_digest must not be empty")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a non-empty string")
        provenance = tuple((str(k), str(v)) for k, v in self.provenance)
        if len({key for key, _ in provenance}) != len(provenance):
            raise ValueError("provenance keys must be unique")
        object.__setattr__(self, "provenance", provenance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "campaign_id": self.campaign_id,
            "runs": [run.to_dict() for run in self.runs],
            "target_suite_dir": str(self.target_suite_dir),
            "target_manifest_digest": self.target_manifest_digest,
            "device": self.device,
            "provenance": [
                [key, value] for key, value in self.provenance
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CampaignSpec":
        if data.get("schema_version") != 1:
            raise ValueError("unsupported campaign spec schema version")
        return cls(
            campaign_id=str(data["campaign_id"]),
            runs=tuple(RunSpec.from_dict(item) for item in data["runs"]),
            target_suite_dir=Path(data["target_suite_dir"]),
            target_manifest_digest=str(data["target_manifest_digest"]),
            device=str(data["device"]),
            provenance=tuple(
                (str(item[0]), str(item[1]))
                for item in data.get("provenance", [])
            ),
        )

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True)
class RawRunResult:
    """Raw measurements from one completed search run."""

    spec: RunSpec
    silence_loss: float
    best_fitness: float
    best_genome: np.ndarray
    fitness: np.ndarray
    best_so_far: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.spec, RunSpec):
            raise TypeError("spec must be a RunSpec")
        if not np.isfinite(self.silence_loss) or self.silence_loss <= 0.0:
            raise ValueError("silence_loss must be finite and positive")
        if not np.isfinite(self.best_fitness):
            raise ValueError("best_fitness must be finite")
        genome = np.asarray(self.best_genome, dtype=np.float64)
        fitness = np.asarray(self.fitness, dtype=np.float64)
        best = np.asarray(self.best_so_far, dtype=np.float64)
        if genome.ndim != 1 or genome.size == 0:
            raise ValueError("best_genome must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(genome)):
            raise ValueError("best_genome contains non-finite values")
        validate_trace_arrays(fitness, best)
        expected_len = self.spec.search_config.n_evaluations
        if fitness.size != expected_len:
            raise ValueError(
                f"trace length {fitness.size} does not match budget {expected_len}"
            )
        if float(best[-1]) != float(self.best_fitness):
            raise ValueError("best_fitness does not match the final trace minimum")
        object.__setattr__(self, "best_genome", genome.copy())
        object.__setattr__(self, "fitness", fitness.copy())
        object.__setattr__(self, "best_so_far", best.copy())
