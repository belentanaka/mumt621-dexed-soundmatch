"""Tests for target-generation configuration and seed guards."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from lib.targets.config import TargetGenConfig, validate_seed_for_config
from lib.targets.quality import QualityConfig

class ConfigAndGuardTests(unittest.TestCase):
    def test_config_file_matches_default_and_prior_is_v1(self):
        path = Path("configs/target_gen_pilot_v1min.json")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        config = TargetGenConfig.from_dict(data)
        self.assertEqual(config, TargetGenConfig())
        self.assertEqual(config.config_version, "pilot-v1min")
        self.assertEqual(config.quality, QualityConfig())
        self.assertEqual(config.pool_size, 1000)
        self.assertEqual(config.n_per_test, 8)
        archived = json.loads(
            Path("configs/archive/target_gen_main_v1.json").read_text(
                encoding="utf-8"
            )
        )
        prior_dict = json.loads(json.dumps(config.prior.to_dict()))
        for key, value in prior_dict.items():
            self.assertEqual(value, archived[key], key)
        self.assertEqual(
            list(config.brightness_strata_hz), archived["brightness_strata_hz"]
        )
        self.assertEqual(
            list(config.register_strata_hz), archived["register_strata_hz"]
        )
        self.assertNotIn(
            "active_frame_fraction_min", config.quality.to_dict()
        )
        self.assertEqual(
            set(config.quality.to_dict()),
            {
                "peak_min",
                "peak_max",
                "note_rms_min",
                "dc_offset_max",
                "carrier_relative_balance_min",
                "modulator_isolated_tvd_min",
            },
        )

    def test_main_config_file_is_frozen_v1min_with_main_version(self):
        path = Path("configs/target_gen_main_v1min.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        main_config = TargetGenConfig.from_dict(data)
        self.assertEqual(main_config.config_version, "main-v1min")
        self.assertEqual(
            main_config,
            replace(TargetGenConfig(), config_version="main-v1min"),
        )

    def test_config_validation_and_roundtrip(self):
        config = TargetGenConfig()
        serialized = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(TargetGenConfig.from_dict(serialized), config)
        with self.assertRaises(ValueError):
            replace(config, config_version="v1min")
        with self.assertRaises(ValueError):
            replace(
                config, unlocking_order_zero_based=(1, 0, 2, 3)
            )
        with self.assertRaises(ValueError):
            replace(config, pool_size=4, n_per_test=8)
        with self.assertRaises(ValueError):
            replace(config, brightness_strata_hz=(1400.0, 650.0))
        with self.assertRaises(ValueError):
            replace(config, quality={"peak_min": 0.12})

    def test_seed_guards(self):
        for seed in (300, 666, 700, 999, 20270101):
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "pilot-v1min")
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "main-v1min")
        for seed in (
            20270311,
            20270312,
            20270313,
            20270314,
            20270315,
            20270316,
            20270399,
        ):
            self.assertEqual(
                validate_seed_for_config(seed, "pilot-v1min"), seed
            )
        for seed in (
            20270311,
            20270312,
            20270313,
            20270314,
            20270315,
            20270316,
        ):
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "main-v1min")
        self.assertEqual(
            validate_seed_for_config(20270401, "main-v1min"), 20270401
        )
        self.assertEqual(
            validate_seed_for_config(20270399, "main-v1min"), 20270399
        )
        with self.assertRaises(ValueError):
            validate_seed_for_config(123, "other-version")
        with self.assertRaises(ValueError):
            validate_seed_for_config(-1, "pilot-v1min")
        with self.assertRaises(ValueError):
            validate_seed_for_config(True, "pilot-v1min")


if __name__ == "__main__":
    unittest.main()
