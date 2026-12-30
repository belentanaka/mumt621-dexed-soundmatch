"""Integration tests for target-suite generation and artifacts."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lib.base_preset import make_base_preset
from lib.evaluator import TargetEvaluator
from lib.param_space import ParamSpace
from lib.targets.config import TargetGenConfig
from lib.targets.generation import generate_target_suite, load_target_manifest
from lib.targets.quality import QualityConfig

class SuiteArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.seed = 20270399
        cls.config = replace(
            TargetGenConfig(),
            pool_size=100,
            config_version="main-v1min",
        )
        cls.suite_dir = Path(cls._tmp.name) / "targets_main_v1min"
        cls.manifest = generate_target_suite(
            master_seed=cls.seed,
            config=cls.config,
            out_dir=cls.suite_dir,
            workers=1,
            include_mrstft_diagnostics=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_manifest_schema_and_loader_compatibility(self):
        manifest = load_target_manifest(
            self.suite_dir, check_compatibility=True
        )
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(
            manifest["generator_config"]["config_version"], "main-v1min"
        )
        self.assertEqual(manifest["master_seed"], self.seed)
        self.assertEqual(len(manifest["tests"]), 4)
        self.assertEqual(
            [test["active_ops_zero_based"] for test in manifest["tests"]],
            [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]],
        )
        self.assertEqual(
            [test["n_params"] for test in manifest["tests"]],
            [12, 24, 36, 48],
        )
        for test in manifest["tests"]:
            self.assertEqual(len(test["targets"]), 8)
            self.assertEqual(len(test["mr_stft_symmetric_pairwise"]), 8)
            self.assertEqual(
                [target["target_index"] for target in test["targets"]],
                list(range(8)),
            )

    def test_artifacts_hashes_and_pool_audit_files(self):
        self.assertTrue((self.suite_dir / "targets.npz").is_file())
        with (self.suite_dir / "targets.npz").open("rb") as handle:
            data = np.load(handle)
            for test_index, active in enumerate(
                self.config.active_sets, start=1
            ):
                label = f"test_{test_index:02d}"
                self.assertEqual(
                    data[f"{label}_genomes"].shape, (8, 12 * len(active))
                )
                self.assertEqual(
                    data[f"{label}_preset_arrays"].shape, (8, 145)
                )
        summary = json.loads(
            (self.suite_dir / "pool_summary.json").read_text(
                encoding="utf-8"
            )
        )
        candidates = json.loads(
            (self.suite_dir / "pool_candidates.json").read_text(
                encoding="utf-8"
            )
        )
        allowed_failures = {
            "peak",
            "note_rms_min",
            "dc_offset",
            "finite",
        }
        for test_index, test in enumerate(self.manifest["tests"], start=1):
            label = f"test_{test_index:02d}"
            self.assertEqual(
                summary[label]["gate_set"],
                [
                    "structural",
                    "peak",
                    "note_rms_min",
                    "dc_offset",
                    "carrier_relative_balance",
                    "modulator_isolated_tvd",
                ],
            )
            for failure in summary[label]["failure_counts"]:
                self.assertTrue(
                    failure in allowed_failures
                    or failure.startswith("carrier_balance:")
                    or failure.startswith("modulator_utilization:"),
                    failure,
                )
            self.assertEqual(len(candidates[label]), 100)
            self.assertEqual(
                sum(1 for item in candidates[label] if item["selected"]), 8
            )
            for item in candidates[label]:
                self.assertEqual(len(item["native_key"]), test["n_params"])
                if item["passed"]:
                    self.assertIn("genome", item)
                    self.assertIn("audio_sha256", item)
            for target in test["targets"]:
                stem = f"{label}_target_{target['target_index']:02d}"
                npy_path = self.suite_dir / "audio" / f"{stem}.npy"
                wav_path = self.suite_dir / "audio" / f"{stem}.wav"
                self.assertTrue(npy_path.is_file())
                self.assertTrue(wav_path.is_file())
                audio = np.load(npy_path)
                self.assertEqual(audio.dtype, np.float32)
                digest = hashlib.sha256(
                    np.ascontiguousarray(audio, dtype=np.float32).tobytes(
                        order="C"
                    )
                ).hexdigest()
                self.assertEqual(digest, target["audio_sha256"])

    def test_selected_targets_satisfy_minimal_gates_only(self):
        quality = QualityConfig()
        for test in self.manifest["tests"]:
            active = tuple(test["active_ops_zero_based"])
            space = ParamSpace.for_operators(make_base_preset(), active)
            for target in test["targets"]:
                genome = np.asarray(target["genome"], dtype=np.float32)
                preset = space.decode(genome)
                np.testing.assert_array_equal(space.encode(preset), genome)
                metrics = target["metrics"]
                self.assertTrue(metrics["passed"])
                self.assertEqual(metrics["failures"], [])
                features = metrics["features"]
                self.assertGreaterEqual(features["peak"], quality.peak_min)
                self.assertLessEqual(features["peak"], quality.peak_max)
                self.assertGreaterEqual(
                    features["note_rms"], quality.note_rms_min
                )
                self.assertLessEqual(
                    features["dc_offset"], quality.dc_offset_max
                )
                for op in active:
                    contribution = next(
                        item
                        for item in metrics["operators"]
                        if item["op_index"] == op
                    )
                    if op in (0, 2):
                        self.assertGreaterEqual(
                            contribution["carrier_relative_balance"],
                            quality.carrier_relative_balance_min,
                        )
                    else:
                        self.assertGreaterEqual(
                            contribution["modulator_isolated_tvd"],
                            quality.modulator_isolated_tvd_min,
                        )

    def test_self_loss_is_zero_and_silence_loss_matches_manifest(self):
        for test_index, test in enumerate(self.manifest["tests"]):
            target = test["targets"][0]
            audio = np.load(
                self.suite_dir
                / "audio"
                / f"test_{test_index + 1:02d}_target_00.npy"
            )
            evaluator = TargetEvaluator(
                list(test["active_ops_zero_based"]),
                audio,
                device="cpu",
            )
            genome = np.asarray(target["genome"], dtype=np.float32)
            self.assertLessEqual(evaluator.evaluate(genome), 1e-7)
            self.assertAlmostEqual(
                evaluator.silence_loss,
                float(target["mr_stft_silence_to_target"]),
                places=4,
            )

    def test_generation_refuses_existing_directory_and_reserved_seeds(self):
        with self.assertRaises(FileExistsError):
            generate_target_suite(
                master_seed=self.seed,
                config=replace(
                    TargetGenConfig(), pool_size=10, n_per_test=8
                ),
                out_dir=self.suite_dir,
                include_mrstft_diagnostics=False,
            )
        fresh = Path(self._tmp.name) / "should_not_exist"
        with self.assertRaises(ValueError):
            generate_target_suite(
                master_seed=300,
                config=replace(TargetGenConfig(), pool_size=10),
                out_dir=fresh,
                include_mrstft_diagnostics=False,
            )
        self.assertFalse(fresh.exists())


class WorkersDeterminismTests(unittest.TestCase):
    def test_workers_one_and_two_are_identical(self):
        config = replace(
            TargetGenConfig(), pool_size=40, n_per_test=8
        )
        seed = 20270398
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_one = root / "suite_w1"
            dir_two = root / "suite_w2"
            manifest_one = generate_target_suite(
                master_seed=seed,
                config=config,
                out_dir=dir_one,
                workers=1,
                include_mrstft_diagnostics=False,
            )
            manifest_two = generate_target_suite(
                master_seed=seed,
                config=config,
                out_dir=dir_two,
                workers=2,
                include_mrstft_diagnostics=False,
            )
            self.assertEqual(manifest_one["tests"], manifest_two["tests"])
            self.assertEqual(
                json.loads(
                    (dir_one / "pool_summary.json").read_text(
                        encoding="utf-8"
                    )
                ),
                json.loads(
                    (dir_two / "pool_summary.json").read_text(
                        encoding="utf-8"
                    )
                ),
            )
            self.assertEqual(
                json.loads(
                    (dir_one / "pool_candidates.json").read_text(
                        encoding="utf-8"
                    )
                ),
                json.loads(
                    (dir_two / "pool_candidates.json").read_text(
                        encoding="utf-8"
                    )
                ),
            )
            for test_index in range(1, 5):
                for target_index in range(8):
                    stem = f"test_{test_index:02d}_target_{target_index:02d}"
                    a = np.load(dir_one / "audio" / f"{stem}.npy")
                    b = np.load(dir_two / "audio" / f"{stem}.npy")
                    np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
