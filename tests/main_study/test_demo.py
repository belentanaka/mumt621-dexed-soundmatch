"""Tests for the main-study demo site builder."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lib.main_study.demo import (
    compute_spectrogram_db,
    select_best_and_median,
    write_spectrogram_png,
)


class DemoSelectionTests(unittest.TestCase):
    def test_selects_best_and_median_with_tie_break(self):
        candidates = [
            (0, 1.0),
            (1, 0.5),
            (2, 0.5),
            (3, 2.0),
            (4, 0.8),
        ]
        selected = select_best_and_median(candidates)
        self.assertEqual(selected, {"best": 1, "median": 4})

    def test_selection_rejects_missing_or_duplicate_reps(self):
        with self.assertRaises(ValueError):
            select_best_and_median([])
        with self.assertRaises(ValueError):
            select_best_and_median([(0, 1.0), (0, 2.0)])
        with self.assertRaises(ValueError):
            select_best_and_median([(0, float("nan"))])


class DemoSpectrogramTests(unittest.TestCase):
    def test_spectrogram_shape_and_range(self):
        t = np.arange(88200, dtype=np.float64) / 44100.0
        audio = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        freqs, times, db = compute_spectrogram_db(audio)
        self.assertEqual(db.shape, (freqs.size, times.size))
        self.assertTrue(np.all(np.isfinite(db)))
        self.assertGreaterEqual(float(np.min(db)), -80.0)
        self.assertLessEqual(float(np.max(db)), 0.0)
        self.assertTrue(np.all(np.diff(times) > 0.0))

    def test_writes_png(self):
        audio = np.zeros(88200, dtype=np.float32)
        audio[1000:5000] = 0.2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "spec.png"
            write_spectrogram_png(path, audio)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
