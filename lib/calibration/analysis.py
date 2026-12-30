"""Calibration-only scoring, selection rules, and report artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from lib.calibration.plan import (
    BOOTSTRAP_SEED,
    SCREEN_BUDGET,
    CONFIRM_BUDGET,
    REP_INDICES,
    Candidate,
    candidate_by_id,
    screening_candidates,
    with_cma_ipop,
)
from lib.experiment.campaign import CampaignResult
from lib.experiment.spec import RawRunResult, sha256_json
from lib.experiment.store import verify_run

REPORT_SCHEMA_VERSION = 1
N_BOOTSTRAP_RESAMPLES = 10_000


@dataclass(frozen=True)
class ConfigRanking:
    config_id: str
    method: str
    role: str
    mean_score: float
    mean_difference_vs_anchor: float
    n_targets: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "method": self.method,
            "role": self.role,
            "mean_score": float(self.mean_score),
            "mean_difference_vs_anchor": float(
                self.mean_difference_vs_anchor
            ),
            "n_targets": int(self.n_targets),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConfigRanking":
        return cls(
            config_id=str(data["config_id"]),
            method=str(data["method"]),
            role=str(data["role"]),
            mean_score=float(data["mean_score"]),
            mean_difference_vs_anchor=float(
                data["mean_difference_vs_anchor"]
            ),
            n_targets=int(data["n_targets"]),
        )


@dataclass(frozen=True)
class ScreeningReport:
    campaign_spec_digest: str
    rankings: tuple[ConfigRanking, ...]
    nominations: Mapping[str, tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "search_calibration_screening",
            "campaign_spec_digest": self.campaign_spec_digest,
            "rankings": [ranking.to_dict() for ranking in self.rankings],
            "nominations": {
                method: list(ids)
                for method, ids in sorted(self.nominations.items())
            },
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScreeningReport":
        if data.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported screening report schema")
        if data.get("report_type") != "search_calibration_screening":
            raise ValueError("not a screening report")
        nominations = {
            str(method): tuple(str(v) for v in ids)
            for method, ids in data["nominations"].items()
        }
        return cls(
            campaign_spec_digest=str(data["campaign_spec_digest"]),
            rankings=tuple(
                ConfigRanking.from_dict(item) for item in data["rankings"]
            ),
            nominations=MappingProxyType(nominations),
        )


@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    def to_dict(self) -> dict[str, float]:
        return {"low": float(self.low), "high": float(self.high)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Interval":
        return cls(low=float(data["low"]), high=float(data["high"]))


@dataclass(frozen=True)
class ChallengerComparison:
    config_id: str
    method: str
    role: str
    anchor_id: str
    mean_score: float
    mean_difference_vs_anchor: float
    interval: Interval
    beats_anchor: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "method": self.method,
            "role": self.role,
            "anchor_id": self.anchor_id,
            "mean_score": float(self.mean_score),
            "mean_difference_vs_anchor": float(
                self.mean_difference_vs_anchor
            ),
            "interval": self.interval.to_dict(),
            "beats_anchor": bool(self.beats_anchor),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any]
    ) -> "ChallengerComparison":
        return cls(
            config_id=str(data["config_id"]),
            method=str(data["method"]),
            role=str(data["role"]),
            anchor_id=str(data["anchor_id"]),
            mean_score=float(data["mean_score"]),
            mean_difference_vs_anchor=float(
                data["mean_difference_vs_anchor"]
            ),
            interval=Interval.from_dict(data["interval"]),
            beats_anchor=bool(data["beats_anchor"]),
        )


@dataclass(frozen=True)
class ConfirmationReport:
    campaign_spec_digest: str
    screening_report_digest: str
    comparisons: tuple[ChallengerComparison, ...]
    selected: Mapping[str, str]
    n_bootstrap_resamples: int
    bootstrap_seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "search_calibration_confirmation",
            "campaign_spec_digest": self.campaign_spec_digest,
            "screening_report_digest": self.screening_report_digest,
            "comparisons": [
                comparison.to_dict() for comparison in self.comparisons
            ],
            "selected": dict(sorted(self.selected.items())),
            "n_bootstrap_resamples": int(self.n_bootstrap_resamples),
            "bootstrap_seed": int(self.bootstrap_seed),
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConfirmationReport":
        if data.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported confirmation report schema")
        if data.get("report_type") != "search_calibration_confirmation":
            raise ValueError("not a confirmation report")
        return cls(
            campaign_spec_digest=str(data["campaign_spec_digest"]),
            screening_report_digest=str(data["screening_report_digest"]),
            comparisons=tuple(
                ChallengerComparison.from_dict(item)
                for item in data["comparisons"]
            ),
            selected=MappingProxyType(
                {str(k): str(v) for k, v in data["selected"].items()}
            ),
            n_bootstrap_resamples=int(data["n_bootstrap_resamples"]),
            bootstrap_seed=int(data["bootstrap_seed"]),
        )


def _load_runs(campaign: CampaignResult) -> tuple[RawRunResult, ...]:
    results: list[RawRunResult] = []
    for spec, path in zip(campaign.spec.runs, campaign.run_directories):
        result, _ = verify_run(path, spec)
        results.append(result)
    if len(results) != len(campaign.spec.runs):
        raise ValueError("campaign result is missing runs")
    return tuple(results)


def normalized_score(run: RawRunResult) -> float:
    return float(run.best_fitness) / float(run.silence_loss)


def _target_scores(
    runs: Sequence[RawRunResult],
) -> dict[str, dict[int, dict[int, float]]]:
    grouped: dict[tuple[str, int, int], list[float]] = {}
    for run in runs:
        key = (run.spec.config_id, run.spec.target.test_idx, run.spec.target.target_idx)
        grouped.setdefault(key, []).append(normalized_score(run))
    scores: dict[str, dict[int, dict[int, float]]] = {}
    for (config_id, test_idx, target_idx), values in grouped.items():
        if len(values) != len(REP_INDICES):
            raise ValueError(
                f"expected {len(REP_INDICES)} replicates for {config_id}, "
                f"test {test_idx}, target {target_idx}; got {len(values)}"
            )
        scores.setdefault(config_id, {}).setdefault(test_idx, {})[
            target_idx
        ] = float(np.mean(values))
    return scores


def _equal_test_mean(
    scores: Mapping[int, Mapping[int, float]],
) -> float:
    test_means = [
        float(np.mean(list(targets.values()))) for targets in scores.values()
    ]
    return float(np.mean(test_means))


def _paired_differences(
    scores: Mapping[int, Mapping[int, float]],
    anchor: Mapping[int, Mapping[int, float]],
) -> dict[int, np.ndarray]:
    differences: dict[int, np.ndarray] = {}
    for test_idx in sorted(scores):
        if test_idx not in anchor or set(scores[test_idx]) != set(anchor[test_idx]):
            raise ValueError("paired comparison targets do not align")
        differences[test_idx] = np.asarray(
            [
                scores[test_idx][target_idx] - anchor[test_idx][target_idx]
                for target_idx in sorted(scores[test_idx])
            ],
            dtype=np.float64,
        )
    return differences


def _mean_difference(differences: Mapping[int, np.ndarray]) -> float:
    return float(
        np.mean([float(np.mean(values)) for values in differences.values()])
    )


def _expected_screening_ids() -> tuple[str, ...]:
    return tuple(candidate.config_id for candidate in screening_candidates())


def rank_screening(campaign: CampaignResult) -> ScreeningReport:
    if any(run.search_config.n_evaluations != SCREEN_BUDGET for run in campaign.spec.runs):
        raise ValueError("screening campaign must use the screening budget")
    runs = _load_runs(campaign)
    expected_ids = set(_expected_screening_ids())
    actual_ids = {run.spec.config_id for run in runs}
    if actual_ids != expected_ids:
        raise ValueError("screening campaign does not contain the frozen grid")
    scores = _target_scores(runs)
    anchor_ids = {
        candidate.method: candidate.config_id
        for candidate in screening_candidates()
        if candidate.anchor
    }
    anchors = {
        method: scores[config_id] for method, config_id in anchor_ids.items()
    }
    candidates = {c.config_id: c for c in screening_candidates()}
    rankings: list[ConfigRanking] = []
    for config_id, candidate in candidates.items():
        config_scores = scores[config_id]
        differences = _paired_differences(
            config_scores, anchors[candidate.method]
        )
        rankings.append(
            ConfigRanking(
                config_id=config_id,
                method=candidate.method,
                role=candidate.role,
                mean_score=_equal_test_mean(config_scores),
                mean_difference_vs_anchor=_mean_difference(differences),
                n_targets=sum(len(targets) for targets in config_scores.values()),
            )
        )
    rankings.sort(key=lambda item: (item.mean_difference_vs_anchor, item.config_id))

    ga_ranked = [item for item in rankings if item.method == "ga"]
    ga_rate = next(item for item in ga_ranked if item.role == "rate")
    ga_structure = next(item for item in ga_ranked if item.role == "structure")
    cma_ranked = [item for item in rankings if item.method == "cma"]
    cma_local = next(item for item in cma_ranked if item.role == "local")
    cma_restart = with_cma_ipop(candidate_by_id(cma_local.config_id))
    nominations = MappingProxyType(
        {
            "ga": (ga_rate.config_id, ga_structure.config_id),
            "cma": (cma_local.config_id, cma_restart.config_id),
        }
    )
    return ScreeningReport(
        campaign_spec_digest=campaign.spec.digest,
        rankings=tuple(rankings),
        nominations=nominations,
    )


def paired_target_bootstrap(
    differences: Mapping[int, Sequence[float] | np.ndarray],
    *,
    n_resamples: int = N_BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Interval:
    """Paired percentile interval, resampling targets within each test."""
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for test_idx in sorted(differences):
        values = np.asarray(differences[test_idx], dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("each test must have at least one paired difference")
        indices = rng.integers(
            0,
            values.size,
            size=(n_resamples, values.size),
        )
        draws.append(np.mean(values[indices], axis=1))
    distribution = np.mean(np.stack(draws, axis=0), axis=0)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return Interval(low=float(low), high=float(high))


def _confirmation_expected_ids(report: ScreeningReport) -> tuple[str, ...]:
    anchors = tuple(
        candidate.config_id
        for candidate in screening_candidates()
        if candidate.anchor
    )
    challengers = tuple(report.nominations["ga"]) + tuple(report.nominations["cma"])
    return anchors + challengers


def evaluate_confirmation(
    campaign: CampaignResult,
    screening_report: ScreeningReport,
) -> ConfirmationReport:
    if any(
        run.search_config.n_evaluations != CONFIRM_BUDGET
        for run in campaign.spec.runs
    ):
        raise ValueError("confirmation campaign must use the confirmation budget")
    if campaign.spec.provenance and dict(campaign.spec.provenance).get(
        "screening_report_digest"
    ) != screening_report.digest:
        raise ValueError("confirmation campaign was not built from this screening report")

    runs = _load_runs(campaign)
    expected_ids = set(_confirmation_expected_ids(screening_report))
    actual_ids = {run.spec.config_id for run in runs}
    if actual_ids != expected_ids:
        raise ValueError("confirmation campaign does not contain the nominated runs")

    scores = _target_scores(runs)
    anchors = {
        candidate.method: candidate.config_id
        for candidate in screening_candidates()
        if candidate.anchor
    }
    anchor_scores = {
        method: scores[config_id] for method, config_id in anchors.items()
    }

    comparison_inputs: list[tuple[Candidate, str, float, dict[int, np.ndarray], float]] = []
    for method in ("ga", "cma"):
        for config_id in screening_report.nominations[method]:
            candidate = candidate_by_id(config_id)
            differences = _paired_differences(
                scores[config_id], anchor_scores[method]
            )
            comparison_inputs.append(
                (
                    candidate,
                    anchors[method],
                    _equal_test_mean(scores[config_id]),
                    differences,
                    _mean_difference(differences),
                )
            )

    # Reuse the same target resamples for every challenger.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resample_indices: dict[int, np.ndarray] = {}
    for test_idx in sorted(next(iter(anchor_scores.values()))):
        target_count = len(next(iter(anchor_scores.values()))[test_idx])
        resample_indices[test_idx] = rng.integers(
            0,
            target_count,
            size=(N_BOOTSTRAP_RESAMPLES, target_count),
        )

    comparisons: list[ChallengerComparison] = []
    for candidate, anchor_id, mean_score, differences, mean_diff in comparison_inputs:
        boot_draws = []
        for test_idx in sorted(differences):
            values = differences[test_idx]
            boot_draws.append(
                np.mean(values[resample_indices[test_idx]], axis=1)
            )
        distribution = np.mean(np.stack(boot_draws), axis=0)
        low, high = np.quantile(distribution, [0.025, 0.975])
        interval = Interval(low=float(low), high=float(high))
        comparisons.append(
            ChallengerComparison(
                config_id=candidate.config_id,
                method=candidate.method,
                role=candidate.role,
                anchor_id=anchor_id,
                mean_score=float(mean_score),
                mean_difference_vs_anchor=float(mean_diff),
                interval=interval,
                beats_anchor=bool(interval.high < 0.0),
            )
        )

    selected: dict[str, str] = {}
    for method in ("ga", "cma"):
        passing = [
            comparison
            for comparison in comparisons
            if comparison.method == method and comparison.beats_anchor
        ]
        if passing:
            best = min(
                passing,
                key=lambda item: (
                    item.mean_difference_vs_anchor,
                    item.config_id,
                ),
            )
            selected[method] = best.config_id
        else:
            selected[method] = anchors[method]

    return ConfirmationReport(
        campaign_spec_digest=campaign.spec.digest,
        screening_report_digest=screening_report.digest,
        comparisons=tuple(comparisons),
        selected=MappingProxyType(selected),
        n_bootstrap_resamples=N_BOOTSTRAP_RESAMPLES,
        bootstrap_seed=BOOTSTRAP_SEED,
    )


def write_screening_report(path: str | Path, report: ScreeningReport) -> None:
    Path(path).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_screening_report(path: str | Path) -> ScreeningReport:
    with Path(path).open("r", encoding="utf-8") as handle:
        return ScreeningReport.from_dict(json.load(handle))


def write_confirmation_report(
    path: str | Path, report: ConfirmationReport
) -> None:
    Path(path).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_confirmation_report(path: str | Path) -> ConfirmationReport:
    with Path(path).open("r", encoding="utf-8") as handle:
        return ConfirmationReport.from_dict(json.load(handle))
