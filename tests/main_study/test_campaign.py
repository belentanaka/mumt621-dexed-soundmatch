"""Tests for the fixed 240-cell main campaign."""

import unittest
from unittest.mock import patch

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


class MainCampaignTests(unittest.TestCase):
    def test_campaign_shape_and_pairing(self):
        with patch(
            "lib.main_study.protocol.seed_registry.require_seed",
            side_effect=main_seed,
        ):
            protocol = make_protocol()
        with patch(
            "lib.main_study.campaign.TargetSuite.load", return_value=FakeSuite()
        ):
            spec = build_main_campaign(protocol)
        self.assertEqual(len(spec.runs), 240)
        methods = {run.config_id for run in spec.runs}
        self.assertEqual(methods, {"ga", "random", "cma"})
        self.assertTrue(
            all(run.search_config.n_evaluations == 40_000 for run in spec.runs)
        )
        same_target = [
            run
            for run in spec.runs
            if run.target.test_idx == 2
            and run.target.target_idx == 0
            and run.seed_entropy[-1] == 0
        ]
        by_method = {run.config_id: run for run in same_target}
        self.assertEqual(
            by_method["ga"].seed_entropy,
            by_method["random"].seed_entropy,
        )
        self.assertNotEqual(
            by_method["cma"].seed_entropy,
            by_method["ga"].seed_entropy,
        )
        self.assertEqual(by_method["cma"].seed_entropy[:2], (204, 2))


if __name__ == "__main__":
    unittest.main()
