"""Unit and integration tests for v1min target generation."""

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
from lib.target_gen import (
    CandidateOutcome,
    TargetGenConfig,
    TargetGenerationError,
    generate_target_suite,
    select_targets,
    validate_seed_for_config,
)
from lib.target_quality import (
    AudioFeatures,
    CandidateAssessment,
    QualityConfig,
    RenderSpec,
)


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

    def test_manifest_schema_and_experiment_loader_compatibility(self):
        from lib.experiment import load_main_target_suite
        from lib.target_gen import load_target_manifest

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
        suite_info = load_main_target_suite(
            self.suite_dir, require_main_seed=True
        )
        self.assertEqual(suite_info.target_master_seed, self.seed)
        self.assertEqual(suite_info.generator_config_version, "main-v1min")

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
