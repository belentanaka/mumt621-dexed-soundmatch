"""Tests for deterministic uniform-range native-preset sampling."""

from __future__ import annotations

import unittest

import numpy as np

from lib.core.base_preset import make_base_preset
from lib.targets.config import RangeTable
from lib.targets.sampling import (
    candidate_rng,
    native_key,
    sample_native_preset,
)


class SamplingTests(unittest.TestCase):
    def test_sampling_is_deterministic_for_equal_rng_state(self):
        first = sample_native_preset(
            (0, 1), np.random.default_rng(20270999), RangeTable()
        )
        second = sample_native_preset(
            (0, 1), np.random.default_rng(20270999), RangeTable()
        )
        np.testing.assert_array_equal(first.to_array(), second.to_array())

    def test_sampled_values_stay_within_ranges_and_fixed_fields_unchanged(self):
        ranges = RangeTable()
        base = make_base_preset().to_patch()
        bounds = {
            "rates": [
                ranges.r1,
                ranges.r2,
                ranges.r3,
                ranges.r4,
            ],
            "levels": [
                ranges.l1,
                ranges.l2,
                ranges.l3,
                ranges.l4,
            ],
        }
        rng = np.random.default_rng(20270998)
        for _ in range(40):
            preset = sample_native_preset((0, 1, 2, 3), rng, ranges)
            patch = preset.to_patch()
            self.assertEqual(patch.algorithm, base.algorithm)
            self.assertEqual(patch.feedback, base.feedback)
            self.assertEqual(patch.transpose, base.transpose)
            self.assertEqual(patch.lfo.speed, base.lfo.speed)
            for op_index in range(6):
                operator = patch.op[op_index]
                if op_index not in (0, 1, 2, 3):
                    self.assertEqual(
                        int(operator.output_level),
                        int(base.op[op_index].output_level),
                    )
                    continue
                for r, (lo, hi) in zip(operator.envelope.rates, bounds["rates"]):
                    self.assertGreaterEqual(int(r), lo)
                    self.assertLessEqual(int(r), hi)
                for level, (lo, hi) in zip(
                    operator.envelope.levels, bounds["levels"]
                ):
                    self.assertGreaterEqual(int(level), lo)
                    self.assertLessEqual(int(level), hi)
                self.assertGreaterEqual(
                    int(operator.output_level), ranges.output_level[0]
                )
                self.assertLessEqual(
                    int(operator.output_level), ranges.output_level[1]
                )
                self.assertGreaterEqual(
                    int(operator.frequency_coarse), ranges.coarse[0]
                )
                self.assertLessEqual(
                    int(operator.frequency_coarse), ranges.coarse[1]
                )
                self.assertGreaterEqual(
                    int(operator.frequency_fine), ranges.fine[0]
                )
                self.assertLessEqual(
                    int(operator.frequency_fine), ranges.fine[1]
                )
                self.assertGreaterEqual(int(operator.detune), ranges.detune[0])
                self.assertLessEqual(int(operator.detune), ranges.detune[1])

    def test_candidate_rng_is_deterministic_and_indexed(self):
        first = candidate_rng(20270999, (0, 1), 3).random(8)
        second = candidate_rng(20270999, (0, 1), 3).random(8)
        other_index = candidate_rng(20270999, (0, 1), 4).random(8)
        other_test = candidate_rng(20270999, (0, 1, 2, 3), 3).random(8)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other_index))
        self.assertFalse(np.array_equal(first, other_test))

    def test_native_key_has_12_values_per_active_operator(self):
        preset = sample_native_preset(
            (0, 1, 2, 3),
            np.random.default_rng(20270997),
            RangeTable(),
        )
        self.assertEqual(len(native_key(preset, (0, 1))), 24)
        self.assertEqual(len(native_key(preset, (0, 1, 2, 3))), 48)
        self.assertEqual(
            native_key(preset, (0, 1, 2, 3)),
            native_key(preset, (0, 1, 2, 3)),
        )


if __name__ == "__main__":
    unittest.main()
