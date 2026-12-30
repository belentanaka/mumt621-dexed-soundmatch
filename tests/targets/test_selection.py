"""Tests for stratified diversity selection and pool summaries."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from lib.targets.config import TargetGenConfig
from lib.targets.evaluation import CandidateOutcome
from lib.targets.quality import AudioFeatures, CandidateAssessment
from lib.targets.selection import TargetGenerationError, select_targets

def _features(centroid: float) -> AudioFeatures:
    return AudioFeatures(
        peak=0.4,
        note_rms=0.1,
        dc_offset=0.0,
        active_frame_fraction=1.0,
        tail_rms_ratio=0.0,
        end_abs_peak_ratio=0.0,
        spectral_centroid_hz=float(centroid),
        hf_power_share=0.0,
        spectral_flatness=0.0,
    )


def _outcome(
    index: int,
    native_key: tuple[int, ...],
    centroid: float,
    descriptor: np.ndarray,
) -> CandidateOutcome:
    assessment = CandidateAssessment(
        features=_features(centroid),
        operators=(),
        failures=(),
    )
    return CandidateOutcome(
        candidate_index=index,
        passed=True,
        failures=(),
        assessment=assessment,
        genome=np.zeros(24, dtype=np.float32),
        descriptor=np.asarray(descriptor, dtype=np.float64),
        native_key=native_key,
        audio_sha256=f"{index:064d}",
    )


class SelectionTests(unittest.TestCase):
    def test_dedup_strata_quotas_and_diversity(self):
        config = replace(
            TargetGenConfig(),
            n_per_test=8,
            brightness_strata_hz=(650.0, 1400.0),
        )
        outcomes = []
        index = 0
        for centroid, count in ((300.0, 5), (900.0, 5), (2000.0, 4)):
            for _ in range(count):
                key = (index,) if index != 4 else (3,)
                outcomes.append(
                    _outcome(
                        index,
                        key,
                        centroid,
                        [centroid / 100.0, index / 10.0],
                    )
                )
                index += 1
        rejected = CandidateOutcome(
            candidate_index=index,
            passed=False,
            failures=("peak",),
            assessment=CandidateAssessment(
                features=None, operators=(), failures=("peak",)
            ),
        )
        outcomes.append(rejected)
        selected, n_unique = select_targets(outcomes, (0, 1), config)
        self.assertEqual(n_unique, 13)
        self.assertEqual(len(selected), 8)
        self.assertEqual(
            [item.candidate_index for item in selected],
            sorted(item.candidate_index for item in selected),
        )
        self.assertTrue(all(item.passed for item in selected))
        strata_counts = {0: 0, 1: 0, 2: 0}
        for item in selected:
            centroid = item.assessment.features.spectral_centroid_hz
            if centroid < 650.0:
                strata_counts[0] += 1
            elif centroid < 1400.0:
                strata_counts[1] += 1
            else:
                strata_counts[2] += 1
        self.assertEqual(strata_counts, {0: 3, 1: 3, 2: 2})
        selected_again, _ = select_targets(outcomes, (0, 1), config)
        self.assertEqual(
            [x.candidate_index for x in selected],
            [x.candidate_index for x in selected_again],
        )

    def test_farthest_point_avoids_near_duplicate_excluded(self):
        config = replace(
            TargetGenConfig(),
            n_per_test=3,
            brightness_strata_hz=(650.0, 1400.0),
        )
        outcomes = [
            _outcome(0, (0,), 300.0, [0.0, 0.0]),
            _outcome(1, (1,), 300.0, [10.0, 0.0]),
            _outcome(2, (2,), 300.0, [0.0, 10.0]),
            _outcome(3, (3,), 300.0, [0.1, 0.0]),
        ]
        selected, n_unique = select_targets(outcomes, (0, 1), config)
        self.assertEqual(n_unique, 4)
        chosen = {item.candidate_index for item in selected}
        self.assertEqual(len(chosen), 3)
        self.assertIn(1, chosen)
        self.assertIn(2, chosen)
        self.assertNotIn(3, chosen)

    def test_rejects_too_few_unique_passers(self):
        config = replace(TargetGenConfig(), n_per_test=4)
        outcomes = [
            _outcome(i, (0,), 300.0, [0.0, 0.0]) for i in range(5)
        ]
        with self.assertRaises(TargetGenerationError):
            select_targets(outcomes, (0,), config)


if __name__ == "__main__":
    unittest.main()
