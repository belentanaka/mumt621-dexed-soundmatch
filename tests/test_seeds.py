"""Tests for the central seed registry."""

import unittest

from lib import seeds


class SeedRegistryTests(unittest.TestCase):
    def test_registry_is_unique_and_retired_numbers_are_blocked(self):
        seeds.validate_registry()
        self.assertEqual(seeds.require_seed("target", "uniform_pilot_screen"), 101)
        self.assertEqual(seeds.require_seed("run", "calibration_screen"), 201)
        self.assertEqual(seeds.require_seed("bootstrap", "calibration"), 203)
        active = {item.number for item in seeds.SEED_ASSIGNMENTS}
        for item in seeds.RETIRED_SEED_ASSIGNMENTS:
            self.assertNotIn(item.number, active)

    def test_next_available_does_not_allocate(self):
        before = set(seeds.SEED_ASSIGNMENTS)
        self.assertEqual(seeds.next_available("target"), 105)
        self.assertEqual(seeds.next_available("run"), 206)
        self.assertEqual(seeds.next_available("bootstrap"), 206)
        self.assertEqual(set(seeds.SEED_ASSIGNMENTS), before)
        self.assertEqual(seeds.require_seed("target", "main_uniform"), 104)
        self.assertEqual(seeds.require_seed("run", "main_campaign"), 204)
        self.assertEqual(seeds.require_seed("bootstrap", "main_analysis"), 205)
        with self.assertRaises(KeyError):
            seeds.require_seed("target", "not_registered")
        with self.assertRaises(ValueError):
            seeds.next_available("unknown")


if __name__ == "__main__":
    unittest.main()
