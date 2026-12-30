"""Tests for uniform-range target-generation config and seed guards."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from lib.targets.config import (
    RESERVED_PILOT_SEEDS,
    RESERVED_RETIRED_PILOT_SEEDS,
    GateConfig,
    RangeTable,
    TargetGenConfig,
    validate_active_set,
    validate_seed_for_config,
)


class ConfigAndGuardTests(unittest.TestCase):
    def test_pilot_config_file_matches_default(self):
        path = Path("configs/target_gen_pilot_uniform.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        config = TargetGenConfig.from_dict(data)
        self.assertEqual(config, TargetGenConfig())
        self.assertEqual(config.config_version, "pilot-uniform")
        self.assertEqual(config.active_sets, ((0, 1), (0, 1, 2, 3)))
        self.assertEqual(config.n_per_test, 8)
        self.assertEqual(config.max_candidates, 5000)
        self.assertEqual(config.ranges, RangeTable())
        self.assertEqual(config.gate, GateConfig())
        self.assertEqual(
            set(config.ranges.to_dict()),
            {
                "r1",
                "r2",
                "r3",
                "r4",
                "l1",
                "l2",
                "l3",
                "l4",
                "output_level",
                "coarse",
                "fine",
                "detune",
            },
        )
        self.assertEqual(
            set(config.gate.to_dict()),
            {"peak_min", "peak_max", "note_rms_min"},
        )

    def test_main_config_file_uses_main_version(self):
        path = Path("configs/target_gen_main_uniform.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        main_config = TargetGenConfig.from_dict(data)
        self.assertEqual(main_config.config_version, "main-uniform")
        self.assertEqual(
            main_config,
            replace(TargetGenConfig(), config_version="main-uniform"),
        )

    def test_config_validation_and_roundtrip(self):
        config = TargetGenConfig()
        serialized = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(TargetGenConfig.from_dict(serialized), config)

        with self.assertRaises(ValueError):
            replace(config, config_version="uniform")
        with self.assertRaises(ValueError):
            replace(config, active_sets=((1,),))
        with self.assertRaises(ValueError):
            replace(config, active_sets=((0, 1), (0, 1)))
        with self.assertRaises(ValueError):
            replace(config, active_sets=((0, 1), (2, 3)))
        with self.assertRaises(ValueError):
            replace(config, n_per_test=0)
        with self.assertRaises(ValueError):
            replace(config, max_candidates=4, n_per_test=8)
        with self.assertRaises(ValueError):
            replace(config, ranges={"r1": (85, 99)})
        with self.assertRaises(ValueError):
            replace(config, gate={"peak_min": 0.12})
        with self.assertRaises(ValueError):
            TargetGenConfig.from_dict({"unknown": 1})
        with self.assertRaises(ValueError):
            TargetGenConfig.from_dict({"ranges": "bad"})  # type: ignore[arg-type]

    def test_range_table_validation(self):
        with self.assertRaises(ValueError):
            replace(RangeTable(), r1=(99, 85))
        with self.assertRaises(ValueError):
            replace(RangeTable(), coarse=(1, 32))
        with self.assertRaises(ValueError):
            replace(RangeTable(), detune=(0, 15))
        with self.assertRaises(ValueError):
            replace(RangeTable(), r1=(85.0, 99))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replace(RangeTable(), l1=True)  # type: ignore[arg-type]

        data = RangeTable().to_dict()
        self.assertEqual(RangeTable.from_dict(data), RangeTable())
        data["unknown"] = [0, 1]
        with self.assertRaises(ValueError):
            RangeTable.from_dict(data)
        data = RangeTable().to_dict()
        del data["r1"]
        with self.assertRaises(ValueError):
            RangeTable.from_dict(data)

    def test_gate_validation(self):
        gate = GateConfig()
        self.assertEqual(GateConfig.from_dict(gate.to_dict()), gate)
        with self.assertRaises(ValueError):
            replace(gate, peak_min=0.96, peak_max=0.5)
        with self.assertRaises(ValueError):
            replace(gate, peak_max=1.2)
        with self.assertRaises(ValueError):
            replace(gate, note_rms_min=-0.1)
        with self.assertRaises(ValueError):
            replace(gate, peak_min=True)
        with self.assertRaises(ValueError):
            GateConfig.from_dict({"peak_min": 0.12})
        with self.assertRaises(ValueError):
            GateConfig.from_dict({**gate.to_dict(), "extra": 1.0})

    def test_active_set_validation(self):
        self.assertEqual(validate_active_set([1, 0]), (0, 1))
        self.assertEqual(validate_active_set((3, 2, 1, 0)), (0, 1, 2, 3))
        for invalid in ((), (1,), (3,), (0, 0), (4,), (-1,)):
            with self.assertRaises(ValueError):
                validate_active_set(invalid)
        with self.assertRaises(ValueError):
            validate_active_set((True, 0))

    def test_seed_guards(self):
        for seed in (300, 666, 700, 999, 20270101, 20270401):
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "pilot-uniform")
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "main-uniform")
        for seed in RESERVED_PILOT_SEEDS:
            self.assertEqual(validate_seed_for_config(seed, "pilot-uniform"), seed)
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "main-uniform")
        self.assertEqual(RESERVED_PILOT_SEEDS[-3:], (101, 102, 103))
        with self.assertRaises(ValueError):
            validate_seed_for_config(104, "pilot-uniform")
        self.assertEqual(validate_seed_for_config(104, "main-uniform"), 104)
        self.assertIn(101, RESERVED_PILOT_SEEDS)
        self.assertIn(102, RESERVED_PILOT_SEEDS)
        for seed in RESERVED_RETIRED_PILOT_SEEDS:
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "pilot-uniform")
            with self.assertRaises(ValueError):
                validate_seed_for_config(seed, "main-uniform")
        self.assertEqual(
            validate_seed_for_config(20270999, "main-uniform"), 20270999
        )
        self.assertEqual(
            validate_seed_for_config(20270999, "pilot-uniform"), 20270999
        )
        with self.assertRaises(ValueError):
            validate_seed_for_config(123, "other-version")
        with self.assertRaises(ValueError):
            validate_seed_for_config(-1, "pilot-uniform")
        with self.assertRaises(ValueError):
            validate_seed_for_config(True, "pilot-uniform")


if __name__ == "__main__":
    unittest.main()
