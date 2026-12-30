"""Frozen main-study protocol and its construction from calibration results."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from lib import seeds as seed_registry
from lib.calibration.analysis import load_confirmation_report
from lib.calibration.plan import candidate_by_id, search_config
from lib.experiment.spec import (
    SearchConfig,
    search_config_from_dict,
    search_config_to_dict,
    sha256_json,
)
from lib.experiment.store import load_campaign_spec
from lib.experiment.targets import TargetSuite
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig

PROTOCOL_SCHEMA_VERSION = 1
MAIN_BUDGET = 40_000
MAIN_TARGET_SUITE_DIGEST = "ee6aaecf6b5854883d22bf5592eebefc00ebeb1939f93b5d8a7b974fd59bdf9e"
MAIN_TEST_NUMBERS = (2, 4)
MAIN_TARGET_INDICES = tuple(range(8))
MAIN_REP_INDICES = tuple(range(5))
N_GENES_BY_TEST = {2: 24, 4: 48}
MAIN_CURVE_CHECKPOINTS = (1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 40_000)
MAIN_METHODS = ("ga", "random", "cma")
MAIN_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "main_study_uniform.json"
)


def _validate_nonempty_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class CalibrationProvenance:
    screening_report_digest: str
    confirmation_report_digest: str
    confirmation_campaign_spec_digest: str
    selected_ga_id: str
    selected_cma_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "screening_report_digest": self.screening_report_digest,
            "confirmation_report_digest": self.confirmation_report_digest,
            "confirmation_campaign_spec_digest": (
                self.confirmation_campaign_spec_digest
            ),
            "selected_ga_id": self.selected_ga_id,
            "selected_cma_id": self.selected_cma_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationProvenance":
        return cls(
            screening_report_digest=str(data["screening_report_digest"]),
            confirmation_report_digest=str(data["confirmation_report_digest"]),
            confirmation_campaign_spec_digest=str(
                data["confirmation_campaign_spec_digest"]
            ),
            selected_ga_id=str(data["selected_ga_id"]),
            selected_cma_id=str(data["selected_cma_id"]),
        )


@dataclass(frozen=True)
class MainProtocol:
    """Complete frozen design of the 240-run main campaign."""

    target_suite_dir: Path
    target_suite_digest: str
    target_seed: int
    run_seed: int
    bootstrap_seed: int
    device: str
    output_dir: Path
    ga_config: GAConfig
    random_config: RandomSearchConfig
    cma_config: CMAConfig
    calibration: CalibrationProvenance

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_suite_dir", Path(self.target_suite_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        _validate_nonempty_string("target_suite_digest", self.target_suite_digest)
        if self.target_suite_digest != MAIN_TARGET_SUITE_DIGEST:
            raise ValueError("target suite digest is not the frozen main suite")
        _validate_nonempty_string("device", self.device)
        for name in ("target_seed", "run_seed", "bootstrap_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if len({self.target_seed, self.run_seed, self.bootstrap_seed}) != 3:
            raise ValueError("main target, run, and bootstrap seeds must be distinct")
        if self.target_seed != seed_registry.require_seed("target", "main_uniform"):
            raise ValueError("target seed does not match the main target assignment")
        if self.run_seed != seed_registry.require_seed("run", "main_campaign"):
            raise ValueError("run seed does not match the main run assignment")
        if self.bootstrap_seed != seed_registry.require_seed(
            "bootstrap", "main_analysis"
        ):
            raise ValueError("bootstrap seed does not match the main analysis assignment")

        if not isinstance(self.ga_config, GAConfig):
            raise TypeError("ga_config must be a GAConfig")
        if not isinstance(self.random_config, RandomSearchConfig):
            raise TypeError("random_config must be a RandomSearchConfig")
        if not isinstance(self.cma_config, CMAConfig):
            raise TypeError("cma_config must be a CMAConfig")
        for config in (self.ga_config, self.random_config, self.cma_config):
            if config.n_evaluations != MAIN_BUDGET:
                raise ValueError(f"main configurations must use {MAIN_BUDGET} evaluations")
            config.validate(N_GENES_BY_TEST[2])
            config.validate(N_GENES_BY_TEST[4])
        if not isinstance(self.calibration, CalibrationProvenance):
            raise TypeError("calibration must be CalibrationProvenance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "protocol_type": "main_study_uniform",
            "target_suite_dir": str(self.target_suite_dir),
            "target_suite_digest": self.target_suite_digest,
            "target_seed": self.target_seed,
            "run_seed": self.run_seed,
            "bootstrap_seed": self.bootstrap_seed,
            "device": self.device,
            "output_dir": str(self.output_dir),
            "budget": MAIN_BUDGET,
            "test_numbers": list(MAIN_TEST_NUMBERS),
            "target_indices": list(MAIN_TARGET_INDICES),
            "rep_indices": list(MAIN_REP_INDICES),
            "curve_checkpoints": list(MAIN_CURVE_CHECKPOINTS),
            "configs": {
                "ga": search_config_to_dict(self.ga_config),
                "random": search_config_to_dict(self.random_config),
                "cma": search_config_to_dict(self.cma_config),
            },
            "calibration": self.calibration.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MainProtocol":
        if data.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
            raise ValueError("unsupported main protocol schema")
        if data.get("protocol_type") != "main_study_uniform":
            raise ValueError("not a main-study protocol")
        if int(data["budget"]) != MAIN_BUDGET:
            raise ValueError("main protocol budget does not match the frozen design")
        if tuple(int(v) for v in data["test_numbers"]) != MAIN_TEST_NUMBERS:
            raise ValueError("main protocol tests do not match the frozen design")
        if tuple(int(v) for v in data["target_indices"]) != MAIN_TARGET_INDICES:
            raise ValueError("main protocol target indices do not match the frozen design")
        if tuple(int(v) for v in data["rep_indices"]) != MAIN_REP_INDICES:
            raise ValueError("main protocol replicate indices do not match the frozen design")
        if (
            tuple(int(v) for v in data["curve_checkpoints"])
            != MAIN_CURVE_CHECKPOINTS
        ):
            raise ValueError("main protocol curve checkpoints do not match")
        configs = data["configs"]
        ga = search_config_from_dict(configs["ga"])
        random = search_config_from_dict(configs["random"])
        cma = search_config_from_dict(configs["cma"])
        if not isinstance(ga, GAConfig):
            raise ValueError("ga config must be a GAConfig")
        if not isinstance(random, RandomSearchConfig):
            raise ValueError("random config must be a RandomSearchConfig")
        if not isinstance(cma, CMAConfig):
            raise ValueError("cma config must be a CMAConfig")
        return cls(
            target_suite_dir=Path(data["target_suite_dir"]),
            target_suite_digest=str(data["target_suite_digest"]),
            target_seed=int(data["target_seed"]),
            run_seed=int(data["run_seed"]),
            bootstrap_seed=int(data["bootstrap_seed"]),
            device=str(data["device"]),
            output_dir=Path(data["output_dir"]),
            ga_config=ga,
            random_config=random,
            cma_config=cma,
            calibration=CalibrationProvenance.from_dict(data["calibration"]),
        )

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())


def build_main_protocol(
    confirmation_dir: str | Path,
    target_suite_dir: str | Path,
    output_dir: str | Path,
    *,
    device: str,
) -> MainProtocol:
    """Construct a main protocol from a completed calibration confirmation."""
    target_seed = seed_registry.require_seed("target", "main_uniform")
    run_seed = seed_registry.require_seed("run", "main_campaign")
    bootstrap_seed = seed_registry.require_seed("bootstrap", "main_analysis")

    suite = TargetSuite.load(target_suite_dir)
    if suite.digest != MAIN_TARGET_SUITE_DIGEST:
        raise ValueError("main target suite digest does not match the frozen suite")
    if suite.test_numbers != MAIN_TEST_NUMBERS:
        raise ValueError("main target suite does not contain tests 2 and 4")
    if int(suite.manifest.get("master_seed", -1)) != target_seed:
        raise ValueError("main target suite seed does not match its registry role")
    generator = suite.manifest.get("generator_config", {})
    if generator.get("config_version") != "main-uniform":
        raise ValueError("main target suite must use the main-uniform config")
    for test_idx in MAIN_TEST_NUMBERS:
        if suite.target_count(test_idx) < len(MAIN_TARGET_INDICES):
            raise ValueError("main target suite does not contain eight targets per test")

    confirmation_dir = Path(confirmation_dir)
    report = load_confirmation_report(confirmation_dir / "confirmation_report.json")
    confirm_spec = load_campaign_spec(confirmation_dir)
    if report.campaign_spec_digest != confirm_spec.digest:
        raise ValueError("confirmation report does not match its campaign specification")
    if dict(confirm_spec.provenance).get("screening_report_digest") != (
        report.screening_report_digest
    ):
        raise ValueError("confirmation campaign provenance does not match report")
    if set(report.selected) != {"ga", "cma"}:
        raise ValueError("confirmation report does not select both GA and CMA-ES")

    selected: dict[str, SearchConfig] = {}
    for method in ("ga", "cma"):
        config_id = report.selected[method]
        candidate = candidate_by_id(config_id)
        if candidate.method != method:
            raise ValueError(f"selected {method} configuration has wrong method")
        selected[method] = search_config(candidate, MAIN_BUDGET)

    ga_config = selected["ga"]
    cma_config = selected["cma"]
    if not isinstance(ga_config, GAConfig) or not isinstance(cma_config, CMAConfig):
        raise TypeError("selected calibration configurations have wrong types")

    provenance = CalibrationProvenance(
        screening_report_digest=report.screening_report_digest,
        confirmation_report_digest=report.digest,
        confirmation_campaign_spec_digest=confirm_spec.digest,
        selected_ga_id=report.selected["ga"],
        selected_cma_id=report.selected["cma"],
    )
    return MainProtocol(
        target_suite_dir=Path(target_suite_dir),
        target_suite_digest=suite.digest,
        target_seed=target_seed,
        run_seed=run_seed,
        bootstrap_seed=bootstrap_seed,
        device=device,
        output_dir=Path(output_dir),
        ga_config=ga_config,
        random_config=RandomSearchConfig(n_evaluations=MAIN_BUDGET),
        cma_config=cma_config,
        calibration=provenance,
    )


def write_protocol(path: str | Path, protocol: MainProtocol) -> None:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite frozen protocol: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(protocol.to_dict(), indent=2, sort_keys=True)
    target.write_text(payload + "\n", encoding="utf-8")


def load_protocol(path: str | Path) -> MainProtocol:
    with Path(path).open("r", encoding="utf-8") as handle:
        return MainProtocol.from_dict(json.load(handle))
