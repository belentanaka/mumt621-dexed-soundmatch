"""Tests for raw main-study summaries and paired intervals."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from lib.experiment.campaign import CampaignResult
from lib.main_study.analysis import summarize_main
from lib.main_study.campaign import build_main_campaign
from lib.main_study.protocol import (
    MAIN_TARGET_SUITE_DIGEST,
    CalibrationProvenance,
    MainProtocol,
)
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig


class FakeSuite:
    digest = MAIN_TARGET_SUITE_DIGEST
    test_numbers = (2, 4)

    def target_count(self, test_idx):
        return 8


def main_seed(kind, role):
    return {
        ("target", "main_uniform"): 104,
        ("run", "main_campaign"): 204,
        ("bootstrap", "main_analysis"): 205,
    }[(kind, role)]


def make_protocol():
    return MainProtocol(
        target_suite_dir="targets",
        target_suite_digest=MAIN_TARGET_SUITE_DIGEST,
        target_seed=104,
        run_seed=204,
        bootstrap_seed=205,
        device="cpu",
        output_dir="output",
        ga_config=GAConfig(),
        random_config=RandomSearchConfig(),
        cma_config=CMAConfig(),
        calibration=CalibrationProvenance("s", "c", "cc", "ga", "cma"),
    )


class MainAnalysisTests(unittest.TestCase):
    def test_raw_summaries_contrasts_and_curves(self):
        with patch(
            "lib.main_study.protocol.seed_registry.require_seed",
            side_effect=main_seed,
        ):
            protocol = make_protocol()
        with patch(
            "lib.main_study.campaign.TargetSuite.load", return_value=FakeSuite()
        ):
            spec = build_main_campaign(protocol)
        effects = {"ga": 1.0, "random": 1.2, "cma": 1.1}
        traces = {
            method: np.full(40_000, effect, dtype=np.float64)
            for method, effect in effects.items()
        }
        runs = []
        for run in spec.runs:
            base = 0.01 * run.target.test_idx + 0.001 * run.target.target_idx
            runs.append(
                SimpleNamespace(
                    spec=run,
                    best_fitness=effects[run.config_id] + base,
                    best_so_far=traces[run.config_id],
                )
            )
        campaign = CampaignResult(
            spec=spec,
            output_dir=spec.target_suite_dir,
            run_directories=tuple(
                spec.target_suite_dir / run.run_id for run in spec.runs
            ),
        )
        with patch(
            "lib.main_study.analysis._load_runs", return_value=tuple(runs)
        ), patch(
            "lib.main_study.campaign.TargetSuite.load", return_value=FakeSuite()
        ):
            report = summarize_main(campaign, protocol)
        self.assertEqual(len(report.method_summaries), 9)
        self.assertEqual(len(report.contrasts), 9)
        self.assertEqual(len(report.curves), 63)
        ga_summary = next(
            item
            for item in report.method_summaries
            if item.method == "ga" and item.test_idx is None
        )
        self.assertEqual(ga_summary.n_targets, 16)
        contrast = next(
            item
            for item in report.contrasts
            if item.name == "ga_minus_cma" and item.test_idx is None
        )
        self.assertAlmostEqual(contrast.mean_difference, -0.1)
        self.assertLess(contrast.interval_high, 0.0)
        self.assertTrue(
            any(point.checkpoint == 40_000 for point in report.curves)
        )


if __name__ == "__main__":
    unittest.main()
