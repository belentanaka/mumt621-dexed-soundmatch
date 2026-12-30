"""Tests for the frozen calibration design and campaign expansion."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lib.calibration.plan import (
    CONFIRM_BUDGET,
    EXPECTED_TARGET_SUITE_DIGESTS,
    SCREEN_BUDGET,
    build_confirmation_campaign,
    build_screen_campaign,
    candidate_universe,
    confirmation_candidates,
    screening_candidates,
    seed_entropy,
    validate_candidates,
)
from lib.search.cma import CMAConfig


class FakeSuite:
    def __init__(self, seed):
        self.digest = EXPECTED_TARGET_SUITE_DIGESTS[
            "screen" if seed == 101 else "confirm"
        ]
        self.test_numbers = (2, 4)
        self.manifest = {
            "master_seed": seed,
            "generator_config": {"config_version": "pilot-uniform"},
        }


class PlanTests(unittest.TestCase):
    def test_grid_is_unique_and_valid_at_both_budgets(self):
        candidates = screening_candidates()
        self.assertEqual(len(candidates), 19)
        self.assertEqual(len({c.config_id for c in candidates}), 19)
        validate_candidates(candidate_universe())
        ga_structures = [c for c in candidates if c.role == "structure"]
        self.assertEqual(len(ga_structures), 3)

    def test_seed_entropy_uses_simple_registered_numbers(self):
        self.assertEqual(
            seed_entropy("screen", "ga", 2, 0, 0),
            (201, 1, 2, 0, 0),
        )
        self.assertEqual(
            seed_entropy("confirm", "cma", 4, 3, 2),
            (202, 2, 4, 3, 2),
        )

    def test_screen_and_confirmation_campaign_shapes(self):
        def load(path):
            return FakeSuite(101 if "screen" in str(path) else 102)

        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load):
            screen = build_screen_campaign("screen-suite", device="cpu")
        self.assertEqual(len(screen.runs), 228)
        self.assertTrue(
            all(
                run.search_config.n_evaluations == SCREEN_BUDGET
                for run in screen.runs
            )
        )
        # GA and CMA runs with the same target and replicate start from
        # different method-tagged streams.
        ga = next(run for run in screen.runs if run.method == "ga")
        cma = next(run for run in screen.runs if run.method == "cma")
        self.assertNotEqual(ga.seed_entropy, cma.seed_entropy)

        report = SimpleNamespace(
            digest="screen-report",
            nominations={
                "ga": ("ga_rate_sbx5", "ga_structure_100_100"),
                "cma": ("cma_local_p32_s020", "cma_local_p32_s020_ipop"),
            },
        )
        chosen = confirmation_candidates(report)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(
            sum(candidate.anchor for candidate in chosen),
            2,
        )
        restart = next(c for c in chosen if c.role == "restart")
        self.assertIsInstance(
            CMAConfig(n_evaluations=8, **dict(restart.hyperparameters)),
            CMAConfig,
        )
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load):
            confirm = build_confirmation_campaign(
                report, "confirm-suite", device="cpu"
            )
        self.assertEqual(len(confirm.runs), 144)
        self.assertTrue(
            all(
                run.search_config.n_evaluations == CONFIRM_BUDGET
                for run in confirm.runs
            )
        )
        self.assertIn(
            ("screening_report_digest", "screen-report"),
            confirm.provenance,
        )


if __name__ == "__main__":
    unittest.main()
