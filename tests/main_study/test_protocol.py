"""Tests for the frozen main-study protocol."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lib.calibration.analysis import ConfirmationReport, write_confirmation_report
from lib.calibration.plan import (
    EXPECTED_TARGET_SUITE_DIGESTS,
    build_confirmation_campaign,
)
from lib.experiment.store import write_campaign_spec
from lib.main_study.protocol import (
    MAIN_TARGET_SUITE_DIGEST,
    CalibrationProvenance,
    MainProtocol,
    build_main_protocol,
    load_protocol,
    write_protocol,
)
from lib.search.cma import CMAConfig
from lib.search.ga import GAConfig
from lib.search.random import RandomSearchConfig


def main_seed(kind, role):
    values = {
        ("target", "main_uniform"): 104,
        ("run", "main_campaign"): 204,
        ("bootstrap", "main_analysis"): 205,
    }
    return values[(kind, role)]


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
        calibration=CalibrationProvenance(
            screening_report_digest="screen",
            confirmation_report_digest="confirm",
            confirmation_campaign_spec_digest="campaign",
            selected_ga_id="ga_anchor",
            selected_cma_id="cma_anchor",
        ),
    )


class FakeCalibrationSuite:
    def __init__(self, seed):
        self.digest = EXPECTED_TARGET_SUITE_DIGESTS[
            "screen" if seed == 101 else "confirm"
        ]
        self.test_numbers = (2, 4)
        self.manifest = {
            "master_seed": seed,
            "generator_config": {"config_version": "pilot-uniform"},
        }


class FakeMainSuite:
    digest = MAIN_TARGET_SUITE_DIGEST
    test_numbers = (2, 4)
    manifest = {
        "master_seed": 104,
        "generator_config": {"config_version": "main-uniform"},
    }

    def target_count(self, test_idx):
        return 8


class MainProtocolTests(unittest.TestCase):
    def test_roundtrip_and_digest(self):
        with patch(
            "lib.main_study.protocol.seed_registry.require_seed",
            side_effect=main_seed,
        ):
            protocol = make_protocol()
            loaded = MainProtocol.from_dict(protocol.to_dict())
        self.assertEqual(loaded, protocol)
        self.assertEqual(loaded.digest, protocol.digest)

    def test_wrong_budget_and_seed_are_rejected(self):
        with patch(
            "lib.main_study.protocol.seed_registry.require_seed",
            side_effect=main_seed,
        ):
            with self.assertRaises(ValueError):
                MainProtocol(
                    **{
                        **make_protocol().__dict__,
                        "ga_config": GAConfig(n_evaluations=4_000),
                    }
                )
            with self.assertRaises(ValueError):
                MainProtocol(
                    **{
                        **make_protocol().__dict__,
                        "target_seed": 101,
                    }
                )


    def test_builds_protocol_from_confirmation_selection(self):
        report_stub = SimpleNamespace(
            digest="screen-digest",
            nominations={
                "ga": ("ga_rate_tournament3", "ga_structure_100_100"),
                "cma": ("cma_local_p32_s020", "cma_local_p32_s020_ipop"),
            },
        )
        with patch(
            "lib.calibration.plan.TargetSuite.load",
            side_effect=lambda path: FakeCalibrationSuite(
                102 if "confirm" in str(path) else 101
            ),
        ):
            confirm_spec = build_confirmation_campaign(
                report_stub, "confirm", device="cpu"
            )
        report = ConfirmationReport(
            campaign_spec_digest=confirm_spec.digest,
            screening_report_digest="screen-digest",
            comparisons=(),
            selected={"ga": "ga_rate_tournament3", "cma": "cma_local_p32_s020"},
            n_bootstrap_resamples=10_000,
            bootstrap_seed=203,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            confirm_dir = root / "confirm"
            write_campaign_spec(confirm_dir, confirm_spec)
            write_confirmation_report(
                confirm_dir / "confirmation_report.json", report
            )
            with patch(
                "lib.main_study.protocol.seed_registry.require_seed",
                side_effect=main_seed,
            ), patch(
                "lib.main_study.protocol.TargetSuite.load",
                return_value=FakeMainSuite(),
            ):
                protocol = build_main_protocol(
                    confirm_dir,
                    root / "targets",
                    root / "output",
                    device="cpu",
                )
        self.assertEqual(protocol.ga_config.tournament_pressure, 3)
        self.assertEqual(protocol.cma_config.population_size, 32)
        self.assertEqual(protocol.cma_config.sigma0, 0.2)
        self.assertEqual(protocol.calibration.selected_ga_id, "ga_rate_tournament3")
        self.assertEqual(protocol.target_seed, 104)

    def test_write_refuses_to_overwrite_protocol(self):
        with patch(
            "lib.main_study.protocol.seed_registry.require_seed",
            side_effect=main_seed,
        ):
            protocol = make_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            write_protocol(path, protocol)
            with self.assertRaises(FileExistsError):
                write_protocol(path, protocol)
            with patch(
                "lib.main_study.protocol.seed_registry.require_seed",
                side_effect=main_seed,
            ):
                self.assertEqual(load_protocol(path), protocol)


if __name__ == "__main__":
    unittest.main()
