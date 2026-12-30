"""Tests for main-study listening audio rendering."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import wave

import numpy as np
import torch

from lib.evaluation.evaluator import MRSTFTLossSpec, build_mrstft_loss
from lib.experiment.spec import CampaignSpec, RawRunResult, RunSpec, TargetRef
from lib.experiment.store import write_run
from lib.experiment.targets import TargetSuite
from lib.main_study.audio import (
    _render_campaign_audio,
    peak_normalize,
    render_best_genome,
    write_wav_pcm16,
)
from lib.search.random import RandomSearchConfig


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32767.0


class AudioHelperTests(unittest.TestCase):
    def test_peak_normalize_scales_and_preserves_shape(self):
        audio = np.array([0.0, -0.25, 0.5], dtype=np.float32)
        normalized = peak_normalize(audio, 0.8)
        self.assertEqual(normalized.shape, audio.shape)
        self.assertAlmostEqual(float(np.max(np.abs(normalized))), 0.8, places=6)
        np.testing.assert_allclose(
            normalized, audio * np.float32(0.8 / 0.5), rtol=0, atol=1e-7
        )
        silent = peak_normalize(np.zeros(4, dtype=np.float32), 0.8)
        np.testing.assert_array_equal(silent, np.zeros(4, dtype=np.float32))

    def test_pcm16_roundtrip_is_close(self):
        audio = np.linspace(-0.5, 0.5, 32, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "test.wav"
            write_wav_pcm16(path, audio, 44100)
            decoded = _read_wav(path)
        self.assertEqual(decoded.size, audio.size)
        np.testing.assert_allclose(decoded, audio, atol=2.0 / 32767.0)

    def test_render_best_genome_matches_evaluator_render_length(self):
        genome = np.full(24, 0.5, dtype=np.float64)
        audio = render_best_genome(genome, (0, 1))
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (88200,))
        self.assertTrue(np.all(np.isfinite(audio)))


class CampaignAudioRenderTests(unittest.TestCase):
    def test_renders_run_target_and_audition_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_root = root / "suite"
            audio_dir = suite_root / "audio"
            audio_dir.mkdir(parents=True)

            target_audio = render_best_genome(
                np.full(24, 0.25, dtype=np.float64), (0, 1)
            )
            np.save(audio_dir / "test_02_target_00.npy", target_audio)
            target_sha = hashlib.sha256(
                np.ascontiguousarray(target_audio, dtype=np.float32).tobytes(
                    order="C"
                )
            ).hexdigest()
            suite = TargetSuite(
                root=suite_root,
                manifest={},
                digest="a" * 64,
                _tests={
                    2: {
                        "label": "test_02",
                        "active_ops_zero_based": [0, 1],
                        "targets": [{"audio_sha256": target_sha}],
                    }
                },
            )
            ref = TargetRef(2, 0)
            run_spec = RunSpec(
                run_id="main__random__test02__target00__rep0",
                config_id="random",
                search_config=RandomSearchConfig(n_evaluations=1),
                target=ref,
                seed_entropy=(204, 2, 0, 0),
            )
            spec = CampaignSpec(
                campaign_id="synthetic",
                runs=(run_spec,),
                target_suite_dir=suite_root,
                target_manifest_digest="b" * 64,
                device="cpu",
            )

            best_genome = np.full(24, 0.5, dtype=np.float64)
            best_audio = render_best_genome(best_genome, (0, 1))
            loss_fn = build_mrstft_loss(MRSTFTLossSpec(), "cpu")
            with torch.no_grad():
                best_loss = float(
                    loss_fn(
                        torch.from_numpy(best_audio).view(1, 1, -1),
                        torch.from_numpy(target_audio).view(1, 1, -1),
                    ).item()
                )
            results_dir = root / "results"
            write_run(
                results_dir / "runs",
                RawRunResult(
                    spec=run_spec,
                    silence_loss=1.0,
                    best_fitness=best_loss,
                    best_genome=best_genome,
                    fitness=np.array([best_loss]),
                    best_so_far=np.array([best_loss]),
                ),
            )

            output_dir = root / "rendered"
            manifest = _render_campaign_audio(
                spec,
                suite,
                results_dir,
                output_dir,
                protocol_digest="c" * 64,
            )

            self.assertEqual(manifest["n_runs"], 1)
            self.assertEqual(manifest["n_targets"], 1)
            self.assertLessEqual(manifest["loss_check"]["max_abs_diff"], 1e-6)
            for relative in (
                "audio/main__random__test02__target00__rep0.wav",
                "audio/main__random__test02__target00__rep0.npy",
                "audition/main__random__test02__target00__rep0.wav",
                "audition/main__random__test02__target00__rep0.npy",
                "audition/test_02_target_00.wav",
                "targets/test_02_target_00.wav",
                "targets/test_02_target_00.npy",
                "metadata.csv",
                "manifest.json",
                "README.txt",
            ):
                self.assertTrue((output_dir / relative).is_file(), relative)

            with (output_dir / "metadata.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["run_id"], run_spec.run_id)
            self.assertEqual(int(float(rows[0]["rep_idx"])), 0)
            self.assertEqual(rows[0]["wav"], "audio/main__random__test02__target00__rep0.wav")

            stored_manifest = json.loads(
                (output_dir / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(stored_manifest["n_runs"], 1)
            self.assertEqual(stored_manifest["protocol_digest"], "c" * 64)

            with self.assertRaises(FileExistsError):
                _render_campaign_audio(
                    spec, suite, results_dir, output_dir
                )


if __name__ == "__main__":
    unittest.main()
