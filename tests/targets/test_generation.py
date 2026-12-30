"""Tests for uniform-range target generation, gating, and artifacts."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lib.core.base_preset import make_base_preset
from lib.core.param_space import ParamSpace
from lib.targets.config import GateConfig, TargetGenConfig
from lib.targets.generation import (
    RenderSpec,
    TargetGenerationError,
    assess_audio,
    generate_target_suite,
    load_target_manifest,
)


class AudioGateTests(unittest.TestCase):
    def setUp(self):
        self.spec = RenderSpec.from_synth()
        self.gate = GateConfig()

    def test_valid_audio_passes(self):
        t = np.arange(self.spec.sample_count, dtype=np.float64) / self.spec.sample_rate
        audio = 0.3 * np.sin(2.0 * np.pi * 261.625565 * t)
        failures, metrics = assess_audio(audio, self.spec, self.gate)
        self.assertEqual(failures, ())
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertGreaterEqual(metrics["peak"], self.gate.peak_min)
        self.assertLessEqual(metrics["peak"], self.gate.peak_max)
        self.assertGreaterEqual(metrics["note_rms"], self.gate.note_rms_min)

    def test_silent_audio_fails_peak_and_rms(self):
        audio = np.zeros(self.spec.sample_count, dtype=np.float64)
        failures, metrics = assess_audio(audio, self.spec, self.gate)
        self.assertEqual(set(failures), {"peak_low", "note_rms_low"})
        self.assertEqual(metrics, {"peak": 0.0, "note_rms": 0.0})

    def test_high_peak_fails(self):
        audio = np.zeros(self.spec.sample_count, dtype=np.float64)
        audio[1000:2000] = 1.0
        failures, _ = assess_audio(audio, self.spec, self.gate)
        self.assertIn("peak_high", failures)

    def test_low_held_note_rms_fails_after_held_note(self):
        audio = np.zeros(self.spec.sample_count, dtype=np.float64)
        audio[0] = 0.5
        failures, _ = assess_audio(audio, self.spec, self.gate)
        self.assertEqual(failures, ("note_rms_low",))
        audio[: self.spec.note_samples] = 0.0
        audio[self.spec.sample_count - 1000 :] = 0.5
        failures, _ = assess_audio(audio, self.spec, self.gate)
        self.assertEqual(failures, ("note_rms_low",))

    def test_nonfinite_and_wrong_shape_fail(self):
        audio = np.zeros(self.spec.sample_count, dtype=np.float64)
        audio[0] = np.nan
        failures, metrics = assess_audio(audio, self.spec, self.gate)
        self.assertEqual(failures, ("nonfinite",))
        self.assertIsNone(metrics)
        with self.assertRaises(ValueError):
            assess_audio(np.zeros(10), self.spec, self.gate)


class SuiteGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.seed = 20270702
        cls.config = replace(
            TargetGenConfig(),
            n_per_test=2,
            max_candidates=100,
        )
        cls.suite_dir = Path(cls._tmp.name) / "targets_pilot_uniform"
        cls.manifest = generate_target_suite(
            master_seed=cls.seed,
            config=cls.config,
            out_dir=cls.suite_dir,
            include_mrstft_diagnostics=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_manifest_schema_and_loader(self):
        manifest = load_target_manifest(self.suite_dir, check_compatibility=True)
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(
            manifest["generator_config"]["config_version"], "pilot-uniform"
        )
        self.assertEqual(manifest["master_seed"], self.seed)
        self.assertEqual(manifest["gate_set"], self.config.gate.to_dict())
        self.assertEqual(
            manifest["generator_config"]["ranges"],
            self.config.ranges.to_dict(),
        )
        self.assertEqual(
            [test["label"] for test in manifest["tests"]],
            ["test_02", "test_04"],
        )
        self.assertEqual(
            [test["active_ops_zero_based"] for test in manifest["tests"]],
            [[0, 1], [0, 1, 2, 3]],
        )
        self.assertEqual(
            [test["active_ops_proposal"] for test in manifest["tests"]],
            [[1, 2], [1, 2, 3, 4]],
        )
        self.assertEqual([test["n_params"] for test in manifest["tests"]], [24, 48])
        for test in manifest["tests"]:
            self.assertEqual(test["n_selected"], 2)
            self.assertEqual(len(test["targets"]), 2)
            self.assertEqual(
                [target["target_index"] for target in test["targets"]], [0, 1]
            )
            self.assertEqual(len(test["mr_stft_symmetric_pairwise"]), 2)
            self.assertGreater(test["n_candidates_evaluated"], 0)
            self.assertEqual(
                test["targets"][-1]["source_candidate_index"],
                test["n_candidates_evaluated"] - 1,
            )
            for target in test["targets"]:
                self.assertIn("mr_stft_silence_to_target", target)

    def test_artifacts_hashes_and_arrays(self):
        with (self.suite_dir / "targets.npz").open("rb") as handle:
            data = np.load(handle)
            for active in self.config.active_sets:
                label = f"test_{len(active):02d}"
                self.assertEqual(
                    data[f"{label}_genomes"].shape, (2, 12 * len(active))
                )
                self.assertEqual(
                    data[f"{label}_preset_arrays"].shape, (2, 145)
                )

        for test in self.manifest["tests"]:
            label = test["label"]
            for target in test["targets"]:
                stem = f"{label}_target_{target['target_index']:02d}"
                npy_path = self.suite_dir / "audio" / f"{stem}.npy"
                wav_path = self.suite_dir / "audio" / f"{stem}.wav"
                self.assertTrue(npy_path.is_file())
                self.assertTrue(wav_path.is_file())
                audio = np.load(npy_path)
                self.assertEqual(audio.dtype, np.float32)
                self.assertEqual(audio.shape, (RenderSpec.from_synth().sample_count,))
                digest = hashlib.sha256(
                    np.ascontiguousarray(audio, dtype=np.float32).tobytes(
                        order="C"
                    )
                ).hexdigest()
                self.assertEqual(digest, target["audio_sha256"])

    def test_selected_targets_satisfy_gate_and_fixed_preset(self):
        gate = self.config.gate
        base = make_base_preset().to_patch()
        for test in self.manifest["tests"]:
            active = tuple(test["active_ops_zero_based"])
            space = ParamSpace.for_operators(make_base_preset(), active)
            for target in test["targets"]:
                genome = np.asarray(target["genome"], dtype=np.float32)
                preset = space.decode(genome)
                np.testing.assert_array_equal(space.encode(preset), genome)
                patch = preset.to_patch()
                self.assertEqual(patch.algorithm, base.algorithm)
                self.assertEqual(patch.feedback, base.feedback)
                self.assertEqual(patch.transpose, base.transpose)
                for op_index in range(6):
                    if op_index in active:
                        self.assertGreater(int(patch.op[op_index].output_level), 0)
                    else:
                        self.assertEqual(
                            int(patch.op[op_index].output_level),
                            int(base.op[op_index].output_level),
                        )
                np.testing.assert_allclose(
                    np.asarray(target["preset_array"], dtype=np.float32),
                    np.asarray(preset.to_array(), dtype=np.float32),
                )
                self.assertEqual(len(target["native_key"]), test["n_params"])

                metrics = target["metrics"]
                self.assertTrue(metrics["passed"])
                self.assertEqual(metrics["failures"], [])
                self.assertGreaterEqual(metrics["peak"], gate.peak_min)
                self.assertLessEqual(metrics["peak"], gate.peak_max)
                self.assertGreaterEqual(metrics["note_rms"], gate.note_rms_min)

    def test_generation_is_deterministic(self):
        config = replace(TargetGenConfig(), n_per_test=1, max_candidates=20)
        seed = 20270703
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first_dir = root / "first"
            second_dir = root / "second"
            first = generate_target_suite(
                master_seed=seed,
                config=config,
                out_dir=first_dir,
                include_mrstft_diagnostics=False,
            )
            second = generate_target_suite(
                master_seed=seed,
                config=config,
                out_dir=second_dir,
                include_mrstft_diagnostics=False,
            )
            self.assertEqual(first["tests"], second["tests"])
            for label in ("test_02", "test_04"):
                audio_one = np.load(
                    first_dir / "audio" / f"{label}_target_00.npy"
                )
                audio_two = np.load(
                    second_dir / "audio" / f"{label}_target_00.npy"
                )
                np.testing.assert_array_equal(audio_one, audio_two)

    def test_refuses_existing_directory_reserved_seed_and_impossible_gate(self):
        with self.assertRaises(FileExistsError):
            generate_target_suite(
                master_seed=self.seed,
                config=self.config,
                out_dir=self.suite_dir,
                include_mrstft_diagnostics=False,
            )

        fresh = Path(self._tmp.name) / "should_not_exist"
        with self.assertRaises(ValueError):
            generate_target_suite(
                master_seed=20270601,
                config=replace(TargetGenConfig(), config_version="main-uniform"),
                out_dir=fresh,
                include_mrstft_diagnostics=False,
            )
        self.assertFalse(fresh.exists())

        impossible_dir = Path(self._tmp.name) / "impossible"
        impossible_config = replace(
            TargetGenConfig(),
            n_per_test=1,
            max_candidates=2,
            gate=GateConfig(
                peak_min=0.9999, peak_max=1.0, note_rms_min=0.02
            ),
        )
        with self.assertRaises(TargetGenerationError):
            generate_target_suite(
                master_seed=self.seed,
                config=impossible_config,
                out_dir=impossible_dir,
                include_mrstft_diagnostics=False,
            )
        self.assertFalse(impossible_dir.exists())


if __name__ == "__main__":
    unittest.main()
