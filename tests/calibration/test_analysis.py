"""Tests for calibration ranking, nomination, bootstrap, and selection."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lib.calibration.analysis import (
    ScreeningReport,
    evaluate_confirmation,
    paired_target_bootstrap,
    rank_screening,
)
from lib.calibration.plan import (
    EXPECTED_TARGET_SUITE_DIGESTS,
    build_confirmation_campaign,
    build_screen_campaign,
)
from lib.experiment.campaign import CampaignResult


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


def campaign_from_spec(spec):
    return CampaignResult(
        spec=spec,
        output_dir=spec.target_suite_dir,
        run_directories=tuple(
            spec.target_suite_dir / run.run_id for run in spec.runs
        ),
    )


def synthetic_runs(spec, effects):
    runs = []
    for run in spec.runs:
        base = 0.001 * run.target.test_idx + 0.01 * run.target.target_idx
        score = float(effects[run.config_id]) + base
        runs.append(
            SimpleNamespace(
                spec=run,
                best_fitness=score * 2.0,
                silence_loss=2.0,
            )
        )
    return runs


def load_suite(path):
    return FakeSuite(101 if "screen" in str(path) else 102)


class CalibrationAnalysisTests(unittest.TestCase):
    def test_screening_nominates_stratified_challengers(self):
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load_suite):
            spec = build_screen_campaign("screen-suite", device="cpu")
        effects = {run.config_id: 0.5 for run in spec.runs}
        effects["ga_rate_tournament3"] = 0.4
        effects["ga_rate_sbx5"] = 0.42
        effects["ga_structure_100_100"] = 0.45
        effects["ga_structure_100_300"] = 0.46
        effects["cma_local_p32_s020"] = 0.35
        with patch(
            "lib.calibration.analysis._load_runs",
            return_value=synthetic_runs(spec, effects),
        ):
            report = rank_screening(campaign_from_spec(spec))
        self.assertEqual(
            report.nominations["ga"],
            ("ga_rate_tournament3", "ga_structure_100_100"),
        )
        self.assertEqual(
            report.nominations["cma"],
            ("cma_local_p32_s020", "cma_local_p32_s020_ipop"),
        )
        self.assertEqual(ScreeningReport.from_dict(report.to_dict()), report)

    def test_confirmation_replaces_anchor_only_for_negative_interval(self):
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load_suite):
            screen_spec = build_screen_campaign("screen-suite", device="cpu")
        effects = {run.config_id: 0.5 for run in screen_spec.runs}
        effects["ga_rate_tournament3"] = 0.4
        effects["ga_structure_100_100"] = 0.45
        effects["cma_local_p32_s020"] = 0.35
        with patch(
            "lib.calibration.analysis._load_runs",
            return_value=synthetic_runs(screen_spec, effects),
        ):
            screen = rank_screening(campaign_from_spec(screen_spec))
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load_suite):
            confirm_spec = build_confirmation_campaign(
                screen, "confirm-suite", device="cpu"
            )
        confirm_effects = {
            "ga_anchor": 0.5,
            "ga_rate_tournament3": 0.4,
            "ga_structure_100_100": 0.45,
            "cma_anchor": 0.5,
            "cma_local_p32_s020": 0.45,
            "cma_local_p32_s020_ipop": 0.55,
        }
        with patch(
            "lib.calibration.analysis._load_runs",
            return_value=synthetic_runs(confirm_spec, confirm_effects),
        ):
            report = evaluate_confirmation(
                campaign_from_spec(confirm_spec), screen
            )
        self.assertEqual(
            dict(report.selected),
            {
                "ga": "ga_rate_tournament3",
                "cma": "cma_local_p32_s020",
            },
        )
        by_id = {c.config_id: c for c in report.comparisons}
        self.assertTrue(by_id["ga_rate_tournament3"].beats_anchor)
        self.assertFalse(by_id["cma_local_p32_s020_ipop"].beats_anchor)

    def test_confirmation_retains_anchor_without_clear_improvement(self):
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load_suite):
            screen_spec = build_screen_campaign("screen-suite", device="cpu")
        effects = {run.config_id: 0.5 for run in screen_spec.runs}
        effects["ga_rate_tournament3"] = 0.4
        effects["ga_structure_100_100"] = 0.45
        effects["cma_local_p32_s020"] = 0.35
        with patch(
            "lib.calibration.analysis._load_runs",
            return_value=synthetic_runs(screen_spec, effects),
        ):
            screen = rank_screening(campaign_from_spec(screen_spec))
        with patch("lib.calibration.plan.TargetSuite.load", side_effect=load_suite):
            spec = build_confirmation_campaign(
                screen, "confirm-suite", device="cpu"
            )
        confirm_effects = {run.config_id: 0.5 for run in spec.runs}
        with patch(
            "lib.calibration.analysis._load_runs",
            return_value=synthetic_runs(spec, confirm_effects),
        ):
            report = evaluate_confirmation(campaign_from_spec(spec), screen)
        self.assertEqual(
            dict(report.selected), {"ga": "ga_anchor", "cma": "cma_anchor"}
        )

    def test_bootstrap_is_deterministic_and_uses_test_strata(self):
        first = paired_target_bootstrap(
            {2: [-0.2, -0.1, -0.3, -0.2], 4: [-0.2, -0.1, -0.3, -0.2]},
            n_resamples=500,
            seed=203,
        )
        second = paired_target_bootstrap(
            {2: [-0.2, -0.1, -0.3, -0.2], 4: [-0.2, -0.1, -0.3, -0.2]},
            n_resamples=500,
            seed=203,
        )
        self.assertEqual(first, second)
        self.assertLess(first.high, 0.0)


if __name__ == "__main__":
    unittest.main()
