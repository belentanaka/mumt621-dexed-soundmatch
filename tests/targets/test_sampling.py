"""Tests for deterministic target sampling and diversity descriptors."""

from __future__ import annotations

import unittest

import numpy as np

from lib.targets.quality import RenderSpec
from lib.targets.sampling import diversity_descriptor, sample_native_preset


class SamplingTests(unittest.TestCase):
    def test_sampling_is_deterministic_for_equal_rng_state(self):
        first = sample_native_preset(
            (0, 1), np.random.default_rng(20270399)
        )
        second = sample_native_preset(
            (0, 1), np.random.default_rng(20270399)
        )
        np.testing.assert_array_equal(first.to_array(), second.to_array())

    def test_diversity_descriptor_shape_and_finite_validation(self):
        spec = RenderSpec.from_synth()
        t = np.arange(spec.sample_count, dtype=np.float64) / spec.sample_rate
        audio = 0.2 * np.sin(2.0 * np.pi * 261.625565 * t)
        descriptor = diversity_descriptor(audio, spec)
        self.assertEqual(descriptor.shape, (26,))
        self.assertTrue(np.all(np.isfinite(descriptor)))
        with self.assertRaises(ValueError):
            diversity_descriptor(np.asarray([np.nan]), spec)


if __name__ == "__main__":
    unittest.main()
