"""Raw-MRFTST-only summaries and paired bootstrap intervals for the main study."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from lib.experiment.campaign import CampaignResult
from lib.experiment.spec import RawRunResult, sha256_json
from lib.experiment.store import verify_run
from lib.main_study.campaign import build_main_campaign
from lib.main_study.protocol import (
    MAIN_METHODS,
    MAIN_REP_INDICES,
    MAIN_TARGET_INDICES,
    MAIN_TEST_NUMBERS,
    MAIN_CURVE_CHECKPOINTS,
    MainProtocol,
)

REPORT_SCHEMA_VERSION = 1
N_BOOTSTRAP_RESAMPLES = 10_000
CONTRASTS = (
    ("ga_minus_cma", "ga", "cma"),
    ("ga_minus_random", "ga", "random"),
    ("cma_minus_random", "cma", "random"),
)


@dataclass(frozen=True)
class MethodSummary:
    method: str
    test_idx: int | None
    n_targets: int
    mean: float
    median: float
    sd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "test_idx": self.test_idx,
            "n_targets": self.n_targets,
            "mean": float(self.mean),
            "median": float(self.median),
            "sd": float(self.sd),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MethodSummary":
        return cls(
            method=str(data["method"]),
            test_idx=(
                None if data["test_idx"] is None else int(data["test_idx"])
            ),
            n_targets=int(data["n_targets"]),
            mean=float(data["mean"]),
            median=float(data["median"]),
            sd=float(data["sd"]),
        )


@dataclass(frozen=True)
class ContrastSummary:
    name: str
    test_idx: int | None
    n_targets: int
    mean_difference: float
    interval_low: float
    interval_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "test_idx": self.test_idx,
            "n_targets": self.n_targets,
            "mean_difference": float(self.mean_difference),
            "interval_low": float(self.interval_low),
            "interval_high": float(self.interval_high),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContrastSummary":
        return cls(
            name=str(data["name"]),
            test_idx=(
                None if data["test_idx"] is None else int(data["test_idx"])
            ),
            n_targets=int(data["n_targets"]),
            mean_difference=float(data["mean_difference"]),
            interval_low=float(data["interval_low"]),
            interval_high=float(data["interval_high"]),
        )


@dataclass(frozen=True)
class CurvePoint:
    method: str
    test_idx: int | None
    checkpoint: int
    n_targets: int
    mean_best_so_far: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "test_idx": self.test_idx,
            "checkpoint": int(self.checkpoint),
            "n_targets": int(self.n_targets),
            "mean_best_so_far": float(self.mean_best_so_far),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CurvePoint":
        return cls(
            method=str(data["method"]),
            test_idx=(
                None if data["test_idx"] is None else int(data["test_idx"])
            ),
            checkpoint=int(data["checkpoint"]),
            n_targets=int(data["n_targets"]),
            mean_best_so_far=float(data["mean_best_so_far"]),
        )


@dataclass(frozen=True)
class MainReport:
    protocol_digest: str
    campaign_spec_digest: str
    bootstrap_seed: int
    n_bootstrap_resamples: int
    method_summaries: tuple[MethodSummary, ...]
    contrasts: tuple[ContrastSummary, ...]
    curves: tuple[CurvePoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": "main_study_uniform",
            "protocol_digest": self.protocol_digest,
            "campaign_spec_digest": self.campaign_spec_digest,
            "bootstrap_seed": int(self.bootstrap_seed),
            "n_bootstrap_resamples": int(self.n_bootstrap_resamples),
            "metric": "raw_final_best_so_far_mrstft",
            "method_summaries": [
                summary.to_dict() for summary in self.method_summaries
            ],
            "contrasts": [contrast.to_dict() for contrast in self.contrasts],
            "curves": [point.to_dict() for point in self.curves],
        }

    @property
    def digest(self) -> str:
        return sha256_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MainReport":
        if data.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ValueError("unsupported main report schema")
        if data.get("report_type") != "main_study_uniform":
            raise ValueError("not a main-study report")
        return cls(
            protocol_digest=str(data["protocol_digest"]),
            campaign_spec_digest=str(data["campaign_spec_digest"]),
            bootstrap_seed=int(data["bootstrap_seed"]),
            n_bootstrap_resamples=int(data["n_bootstrap_resamples"]),
            method_summaries=tuple(
                MethodSummary.from_dict(item)
                for item in data["method_summaries"]
            ),
            contrasts=tuple(
                ContrastSummary.from_dict(item) for item in data["contrasts"]
            ),
            curves=tuple(CurvePoint.from_dict(item) for item in data["curves"]),
        )


def _load_runs(campaign: CampaignResult) -> tuple[RawRunResult, ...]:
    results: list[RawRunResult] = []
    for spec, path in zip(campaign.spec.runs, campaign.run_directories):
        result, _ = verify_run(path, spec)
        results.append(result)
    if len(results) != len(campaign.spec.runs):
        raise ValueError("campaign result is missing runs")
    return tuple(results)


def _target_means(
    runs: tuple[RawRunResult, ...],
) -> dict[str, dict[int, dict[int, float]]]:
    grouped: dict[tuple[str, int, int], list[float]] = {}
    for run in runs:
        key = (
            run.spec.config_id,
            run.spec.target.test_idx,
            run.spec.target.target_idx,
        )
        grouped.setdefault(key, []).append(float(run.best_fitness))
    scores: dict[str, dict[int, dict[int, float]]] = {}
    for (method, test_idx, target_idx), values in grouped.items():
        if len(values) != len(MAIN_REP_INDICES):
            raise ValueError(
                f"expected {len(MAIN_REP_INDICES)} replicates for "
                f"{method}, test {test_idx}, target {target_idx}"
            )
        scores.setdefault(method, {}).setdefault(test_idx, {})[
            target_idx
        ] = float(np.mean(values))
    return scores


def _summary_values(
    scores: dict[str, dict[int, dict[int, float]]],
    method: str,
    test_idx: int | None,
) -> np.ndarray:
    if test_idx is None:
        values = [
            value
            for test in scores[method].values()
            for value in test.values()
        ]
    else:
        values = list(scores[method][test_idx].values())
    return np.asarray(values, dtype=np.float64)


def _method_summaries(
    scores: dict[str, dict[int, dict[int, float]]],
) -> tuple[MethodSummary, ...]:
    summaries: list[MethodSummary] = []
    for method in MAIN_METHODS:
        for test_idx in (*MAIN_TEST_NUMBERS, None):
            values = _summary_values(scores, method, test_idx)
            summaries.append(
                MethodSummary(
                    method=method,
                    test_idx=test_idx,
                    n_targets=int(values.size),
                    mean=float(np.mean(values)),
                    median=float(np.median(values)),
                    sd=float(np.std(values, ddof=1)),
                )
            )
    return tuple(summaries)


def _difference_arrays(
    scores: dict[str, dict[int, dict[int, float]]],
    first: str,
    second: str,
) -> dict[int, np.ndarray]:
    differences: dict[int, np.ndarray] = {}
    for test_idx in MAIN_TEST_NUMBERS:
        first_values = scores[first][test_idx]
        second_values = scores[second][test_idx]
        if set(first_values) != set(second_values):
            raise ValueError("paired comparison targets do not align")
        differences[test_idx] = np.asarray(
            [
                first_values[target_idx] - second_values[target_idx]
                for target_idx in sorted(first_values)
            ],
            dtype=np.float64,
        )
    return differences


def _interval_from_resamples(
    differences: Mapping[int, np.ndarray],
    resample_indices: Mapping[int, np.ndarray],
) -> tuple[float, float]:
    draws = [
        np.mean(
            differences[test_idx][resample_indices[test_idx]],
            axis=1,
        )
        for test_idx in sorted(differences)
    ]
    distribution = np.mean(np.stack(draws, axis=0), axis=0)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return float(low), float(high)


def _contrasts(
    scores: dict[str, dict[int, dict[int, float]]],
    bootstrap_seed: int,
) -> tuple[ContrastSummary, ...]:
    rng = np.random.default_rng(bootstrap_seed)
    resample_indices = {
        test_idx: rng.integers(
            0,
            len(MAIN_TARGET_INDICES),
            size=(N_BOOTSTRAP_RESAMPLES, len(MAIN_TARGET_INDICES)),
        )
        for test_idx in MAIN_TEST_NUMBERS
    }
    summaries: list[ContrastSummary] = []
    for name, first, second in CONTRASTS:
        differences = _difference_arrays(scores, first, second)
        for test_idx in MAIN_TEST_NUMBERS:
            values = differences[test_idx]
            low, high = _interval_from_resamples(
                {test_idx: values},
                {test_idx: resample_indices[test_idx]},
            )
            summaries.append(
                ContrastSummary(
                    name=name,
                    test_idx=test_idx,
                    n_targets=int(values.size),
                    mean_difference=float(np.mean(values)),
                    interval_low=low,
                    interval_high=high,
                )
            )
        pooled_mean = float(
            np.mean([float(np.mean(differences[t])) for t in MAIN_TEST_NUMBERS])
        )
        low, high = _interval_from_resamples(
            differences, resample_indices
        )
        summaries.append(
            ContrastSummary(
                name=name,
                test_idx=None,
                n_targets=int(sum(values.size for values in differences.values())),
                mean_difference=pooled_mean,
                interval_low=low,
                interval_high=high,
            )
        )
    return tuple(summaries)


def _curves(
    runs: tuple[RawRunResult, ...],
) -> tuple[CurvePoint, ...]:
    grouped: dict[tuple[str, int, int], list[np.ndarray]] = {}
    for run in runs:
        key = (
            run.spec.config_id,
            run.spec.target.test_idx,
            run.spec.target.target_idx,
        )
        grouped.setdefault(key, []).append(run.best_so_far)
    points: list[CurvePoint] = []
    for method in MAIN_METHODS:
        for test_idx in (*MAIN_TEST_NUMBERS, None):
            tests = MAIN_TEST_NUMBERS if test_idx is None else (test_idx,)
            for checkpoint in MAIN_CURVE_CHECKPOINTS:
                test_means: list[float] = []
                for tested in tests:
                    target_values: list[float] = []
                    for target_idx in MAIN_TARGET_INDICES:
                        traces = grouped[(method, tested, target_idx)]
                        if len(traces) != len(MAIN_REP_INDICES):
                            raise ValueError("main curve does not have five replicates")
                        target_values.append(
                            float(np.mean([float(trace[checkpoint - 1]) for trace in traces]))
                        )
                    test_means.append(float(np.mean(target_values)))
                points.append(
                    CurvePoint(
                        method=method,
                        test_idx=test_idx,
                        checkpoint=checkpoint,
                        n_targets=8 * len(tests),
                        mean_best_so_far=float(np.mean(test_means)),
                    )
                )
    return tuple(points)


def _validated_data(
    campaign: CampaignResult,
    protocol: MainProtocol,
) -> tuple[
    dict[str, dict[int, dict[int, float]]],
    tuple[RawRunResult, ...],
]:
    if build_main_campaign(protocol).digest != campaign.spec.digest:
        raise ValueError("campaign specification does not match the main protocol")
    runs = _load_runs(campaign)
    actual_methods = {run.spec.config_id for run in runs}
    if actual_methods != set(MAIN_METHODS):
        raise ValueError("main campaign does not contain the three methods")
    if any(
        run.spec.search_config.n_evaluations != protocol.ga_config.n_evaluations
        for run in runs
    ):
        raise ValueError("main campaign contains a run with the wrong budget")
    scores = _target_means(runs)
    for method in MAIN_METHODS:
        if set(scores[method]) != set(MAIN_TEST_NUMBERS):
            raise ValueError(f"{method} does not contain both tests")
        for test_idx in MAIN_TEST_NUMBERS:
            if set(scores[method][test_idx]) != set(MAIN_TARGET_INDICES):
                raise ValueError(f"{method} test {test_idx} does not contain eight targets")
    return scores, runs


def summarize_main(
    campaign: CampaignResult,
    protocol: MainProtocol,
) -> MainReport:
    scores, runs = _validated_data(campaign, protocol)
    return MainReport(
        protocol_digest=protocol.digest,
        campaign_spec_digest=campaign.spec.digest,
        bootstrap_seed=protocol.bootstrap_seed,
        n_bootstrap_resamples=N_BOOTSTRAP_RESAMPLES,
        method_summaries=_method_summaries(scores),
        contrasts=_contrasts(scores, protocol.bootstrap_seed),
        curves=_curves(runs),
    )


def write_per_target_summary(
    path: str | Path,
    campaign: CampaignResult,
    protocol: MainProtocol,
) -> None:
    """Write report-ready target means and the primary paired difference."""
    scores, _runs = _validated_data(campaign, protocol)
    with Path(path).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "test_number",
                "target_idx",
                "ga_mean",
                "random_mean",
                "cma_mean",
                "difference_ga_minus_cma",
            ]
        )
        for test_idx in MAIN_TEST_NUMBERS:
            for target_idx in MAIN_TARGET_INDICES:
                ga_mean = float(scores["ga"][test_idx][target_idx])
                random_mean = float(scores["random"][test_idx][target_idx])
                cma_mean = float(scores["cma"][test_idx][target_idx])
                writer.writerow(
                    [
                        test_idx,
                        target_idx,
                        f"{ga_mean:.12f}",
                        f"{random_mean:.12f}",
                        f"{cma_mean:.12f}",
                        f"{ga_mean - cma_mean:.12f}",
                    ]
                )


def write_main_report(path: str | Path, report: MainReport) -> None:
    Path(path).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_main_report(path: str | Path) -> MainReport:
    with Path(path).open("r", encoding="utf-8") as handle:
        return MainReport.from_dict(json.load(handle))
