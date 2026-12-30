"""Tests for deterministic candidate-pool evaluation."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from lib.targets.config import TargetGenConfig
from lib.targets.evaluation import evaluate_pool


class EvaluationPoolTests(unittest.TestCase):
    def test_pool_is_deterministic_and_ordered(self):
        config = replace(
            TargetGenConfig(), pool_size=2, n_per_test=1
        )
        first = evaluate_pool(20270399, (0,), config, workers=1)
        second = evaluate_pool(20270399, (0,), config, workers=1)
        self.assertEqual(
            [item.candidate_index for item in first], [0, 1]
        )
        for left, right in zip(first, second):
            self.assertEqual(left.passed, right.passed)
            self.assertEqual(left.failures, right.failures)
            self.assertEqual(left.native_key, right.native_key)
            self.assertEqual(left.audio_sha256, right.audio_sha256)
            if left.genome is not None:
                np.testing.assert_array_equal(left.genome, right.genome)
            if left.descriptor is not None:
                np.testing.assert_array_equal(
                    left.descriptor, right.descriptor
                )


if __name__ == "__main__":
    unittest.main()
