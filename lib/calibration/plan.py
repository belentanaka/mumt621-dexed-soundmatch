"""Frozen design of the search-calibration pilot study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, TYPE_CHECKING

from lib.experiment.spec import CampaignSpec, RunSpec, TargetRef
from lib.experiment.targets import TargetSuite
from lib.seeds import require_seed
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig

if TYPE_CHECKING:
    from lib.calibration.analysis import ScreeningReport

TARGET_SEEDS = {
    "screen": require_seed("target", "uniform_pilot_screen"),
    "confirm": require_seed("target", "uniform_pilot_confirm"),
    "scratch": require_seed("target", "uniform_pilot_scratch"),
}
RUN_SEEDS = {
    "screen": require_seed("run", "calibration_screen"),
    "confirm": require_seed("run", "calibration_confirm"),
}
BOOTSTRAP_SEED = require_seed("bootstrap", "calibration")
METHOD_CODES = {"ga": 1, "cma": 2}

SCREEN_BUDGET = 4_000
CONFIRM_BUDGET = 40_000
SCREEN_TARGET_INDICES = (0, 1)
CONFIRM_TARGET_INDICES = (0, 1, 2, 3)
REP_INDICES = (0, 1, 2)
TEST_NUMBERS = (2, 4)
N_GENES_BY_TEST = {2: 24, 4: 48}
EXPECTED_TARGET_SUITE_DIGESTS = {
    "screen": "60b231a83177ef8eb63ca8e95f1d71b20c315c0d1ecec67934df0844e76513d0",
    "confirm": "ac7b1dd7ac4959be33dbd196b8e1ef0abdef3d1e5cfd9535f92c3c8510d9db94",
}

GA_ANCHOR_PARAMETERS: dict[str, Any] = {
    "pop_size": 200,
    "n_offsprings": 200,
    "tournament_pressure": 2,
    "crossover_prob_var": 0.5,
    "sbx_eta": 15.0,
    "mutation_prob": 1.0,
    "mutation_prob_var": None,
    "mutation_eta": 20.0,
}
CMA_ANCHOR_PARAMETERS: dict[str, Any] = {
    "population_size": None,
    "sigma0": 0.1,
    "restart_policy": "none",
}


@dataclass(frozen=True)
class Candidate:
    config_id: str
    method: str
    role: str
    hyperparameters: Mapping[str, Any]
    anchor: bool = False

    def __post_init__(self) -> None:
        if self.method not in METHOD_CODES:
            raise ValueError(f"unknown method: {self.method!r}")
        if not self.config_id or not self.role:
            raise ValueError("config_id and role must not be empty")
        object.__setattr__(
            self,
            "hyperparameters",
            MappingProxyType(dict(self.hyperparameters)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "method": self.method,
            "role": self.role,
            "anchor": bool(self.anchor),
            "hyperparameters": dict(self.hyperparameters),
        }


def _candidate(
    config_id: str,
    method: str,
    role: str,
    base: Mapping[str, Any],
    *,
    anchor: bool = False,
    **overrides: Any,
) -> Candidate:
    parameters = dict(base)
    parameters.update(overrides)
    return Candidate(
        config_id=config_id,
        method=method,
        role=role,
        hyperparameters=parameters,
        anchor=anchor,
    )


def screening_candidates() -> tuple[Candidate, ...]:
    """Return the anchor and every screening challenger, without IPOP."""
    ga: list[Candidate] = [
        _candidate(
            "ga_anchor",
            "ga",
            "anchor",
            GA_ANCHOR_PARAMETERS,
            anchor=True,
        ),
        _candidate(
            "ga_rate_tournament3",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            tournament_pressure=3,
        ),
        _candidate(
            "ga_rate_crossover09",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            crossover_prob_var=0.9,
        ),
        _candidate(
            "ga_rate_sbx5",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            sbx_eta=5.0,
        ),
        _candidate(
            "ga_rate_sbx30",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            sbx_eta=30.0,
        ),
        _candidate(
            "ga_rate_mutation5",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            mutation_eta=5.0,
        ),
        _candidate(
            "ga_rate_mutation50",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            mutation_eta=50.0,
        ),
        _candidate(
            "ga_rate_mutation_only",
            "ga",
            "rate",
            GA_ANCHOR_PARAMETERS,
            crossover_prob_var=0.0,
        ),
        _candidate(
            "ga_structure_100_100",
            "ga",
            "structure",
            GA_ANCHOR_PARAMETERS,
            pop_size=100,
            n_offsprings=100,
        ),
        _candidate(
            "ga_structure_100_300",
            "ga",
            "structure",
            GA_ANCHOR_PARAMETERS,
            pop_size=100,
            n_offsprings=300,
        ),
        _candidate(
            "ga_structure_400_400",
            "ga",
            "structure",
            GA_ANCHOR_PARAMETERS,
            pop_size=400,
            n_offsprings=400,
        ),
    ]

    cma: list[Candidate] = [
        _candidate(
            "cma_anchor",
            "cma",
            "anchor",
            CMA_ANCHOR_PARAMETERS,
            anchor=True,
        )
    ]
    for population_size in (None, 32):
        for sigma0 in (0.05, 0.1, 0.2, 0.3):
            if population_size is None and sigma0 == 0.1:
                continue
            population_label = "auto" if population_size is None else "32"
            sigma_label = f"{sigma0:.2f}".replace(".", "")
            cma.append(
                _candidate(
                    f"cma_local_p{population_label}_s{sigma_label}",
                    "cma",
                    "local",
                    CMA_ANCHOR_PARAMETERS,
                    population_size=population_size,
                    sigma0=sigma0,
                )
            )
    return tuple(ga + cma)


def with_cma_ipop(candidate: Candidate) -> Candidate:
    if candidate.method != "cma" or candidate.role != "local":
        raise ValueError("IPOP candidates can only be derived from CMA local candidates")
    parameters = dict(candidate.hyperparameters)
    if parameters.get("restart_policy") != "none":
        raise ValueError("base CMA candidate already has restarts enabled")
    parameters["restart_policy"] = "ipop"
    return Candidate(
        config_id=f"{candidate.config_id}_ipop",
        method="cma",
        role="restart",
        hyperparameters=parameters,
    )


def candidate_universe() -> tuple[Candidate, ...]:
    screening = screening_candidates()
    restarts = tuple(
        with_cma_ipop(candidate)
        for candidate in screening
        if candidate.method == "cma" and candidate.role == "local"
    )
    return screening + restarts


def candidate_by_id(config_id: str) -> Candidate:
    matches = [c for c in candidate_universe() if c.config_id == config_id]
    if len(matches) != 1:
        raise KeyError(f"unknown or duplicate candidate: {config_id}")
    return matches[0]


def search_config(candidate: Candidate, budget: int) -> GAConfig | CMAConfig:
    parameters = dict(candidate.hyperparameters)
    if candidate.method == "ga":
        config: GAConfig | CMAConfig = GAConfig(
            n_evaluations=int(budget),
            **parameters,
        )
        config.validate(N_GENES_BY_TEST[2])
        config.validate(N_GENES_BY_TEST[4])
    else:
        config = CMAConfig(n_evaluations=int(budget), **parameters)
        config.validate(N_GENES_BY_TEST[2])
        config.validate(N_GENES_BY_TEST[4])
    return config


def validate_candidates(candidates: tuple[Candidate, ...]) -> None:
    ids = [candidate.config_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate config IDs")
    for candidate in candidates:
        search_config(candidate, SCREEN_BUDGET)
        search_config(candidate, CONFIRM_BUDGET)


def seed_entropy(
    stage: str,
    method: str,
    test_idx: int,
    target_idx: int,
    rep_idx: int,
) -> tuple[int, ...]:
    return (
        RUN_SEEDS[stage],
        METHOD_CODES[method],
        int(test_idx),
        int(target_idx),
        int(rep_idx),
    )


def _validate_suite_for_stage(suite: TargetSuite, stage: str) -> None:
    if suite.test_numbers != TEST_NUMBERS:
        raise ValueError(
            f"calibration requires tests {TEST_NUMBERS}, found {suite.test_numbers}"
        )
    if int(suite.manifest.get("master_seed", -1)) != TARGET_SEEDS[stage]:
        raise ValueError(
            f"{stage} suite must use target seed {TARGET_SEEDS[stage]}"
        )
    generator = suite.manifest.get("generator_config", {})
    if generator.get("config_version") != "pilot-uniform":
        raise ValueError("calibration requires the frozen pilot-uniform target config")
    if suite.digest != EXPECTED_TARGET_SUITE_DIGESTS[stage]:
        raise ValueError(f"{stage} target suite digest does not match the frozen suite")


def _build_campaign(
    campaign_id: str,
    stage: str,
    candidates: tuple[Candidate, ...],
    target_indices: tuple[int, ...],
    budget: int,
    suite_dir: str | Path,
    device: str,
    provenance: tuple[tuple[str, str], ...],
) -> CampaignSpec:
    suite = TargetSuite.load(suite_dir)
    _validate_suite_for_stage(suite, stage)
    validate_candidates(candidates)
    runs: list[RunSpec] = []
    for candidate in candidates:
        config = search_config(candidate, budget)
        for test_idx in TEST_NUMBERS:
            for target_idx in target_indices:
                for rep_idx in REP_INDICES:
                    run_id = (
                        f"{stage}__{candidate.config_id}__test{test_idx:02d}"
                        f"__target{target_idx:02d}__rep{rep_idx}"
                    )
                    runs.append(
                        RunSpec(
                            run_id=run_id,
                            config_id=candidate.config_id,
                            search_config=config,
                            target=TargetRef(test_idx, target_idx),
                            seed_entropy=seed_entropy(
                                stage,
                                candidate.method,
                                test_idx,
                                target_idx,
                                rep_idx,
                            ),
                        )
                    )
    return CampaignSpec(
        campaign_id=campaign_id,
        runs=tuple(runs),
        target_suite_dir=Path(suite_dir),
        target_manifest_digest=suite.digest,
        device=device,
        provenance=provenance,
    )


def build_screen_campaign(
    suite_dir: str | Path,
    *,
    device: str,
) -> CampaignSpec:
    return _build_campaign(
        campaign_id="search_calibration_screen",
        stage="screen",
        candidates=screening_candidates(),
        target_indices=SCREEN_TARGET_INDICES,
        budget=SCREEN_BUDGET,
        suite_dir=suite_dir,
        device=device,
        provenance=(
            ("stage", "screen"),
            ("target_seed", str(TARGET_SEEDS["screen"])),
            ("run_seed", str(RUN_SEEDS["screen"])),
            ("protocol", "search-calibration-v1"),
        ),
    )


def confirmation_candidates(report: "ScreeningReport") -> tuple[Candidate, ...]:
    nominations = report.nominations
    if set(nominations) != {"ga", "cma"}:
        raise ValueError("screening report must nominate GA and CMA challengers")
    by_id = {candidate.config_id: candidate for candidate in candidate_universe()}
    challengers: list[Candidate] = []
    for method in ("ga", "cma"):
        ids = tuple(nominations[method])
        if len(ids) != 2 or len(set(ids)) != 2:
            raise ValueError(
                f"screening report must nominate two distinct {method} challengers"
            )
        for config_id in ids:
            if config_id not in by_id:
                raise ValueError(f"screening nominated unknown candidate: {config_id}")
            candidate = by_id[config_id]
            if candidate.method != method or candidate.anchor:
                raise ValueError(
                    f"invalid {method} challenger nomination: {config_id}"
                )
            challengers.append(candidate)
    if {c.role for c in challengers if c.method == "ga"} != {
        "rate",
        "structure",
    }:
        raise ValueError("GA must nominate one rate and one structure challenger")
    cma = [c for c in challengers if c.method == "cma"]
    if not any(c.role == "local" for c in cma) or not any(
        c.role == "restart" for c in cma
    ):
        raise ValueError("CMA must nominate one local and one restart challenger")
    anchors = tuple(
        candidate for candidate in screening_candidates() if candidate.anchor
    )
    return anchors + tuple(challengers)


def build_confirmation_campaign(
    report: "ScreeningReport",
    suite_dir: str | Path,
    *,
    device: str,
) -> CampaignSpec:
    return _build_campaign(
        campaign_id="search_calibration_confirm",
        stage="confirm",
        candidates=confirmation_candidates(report),
        target_indices=CONFIRM_TARGET_INDICES,
        budget=CONFIRM_BUDGET,
        suite_dir=suite_dir,
        device=device,
        provenance=(
            ("stage", "confirm"),
            ("target_seed", str(TARGET_SEEDS["confirm"])),
            ("run_seed", str(RUN_SEEDS["confirm"])),
            ("protocol", "search-calibration-v1"),
            ("screening_report_digest", report.digest),
        ),
    )
