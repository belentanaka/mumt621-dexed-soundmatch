"""Unit tests for the cached fitness evaluator and per-evaluation logging."""

from __future__ import annotations

import math
import unittest

import auraloss
import numpy as np
import torch

from lib.core.base_preset import make_base_preset
from lib.evaluation.evaluator import (
    BestSoFarLogger,
    MRSTFTLossSpec,
    TargetEvaluator,
    build_mrstft_loss,
    validate_trace_arrays,
)
from lib.search.ga import GAConfig, GASearch
from lib.core.param_space import ParamSpace
from lib.core.synth import Synth


def auraloss_default_mrstft_loss(audio1, audio2, sample_rate=44100):
    tensor1 = torch.from_numpy(audio1).view(1, 1, len(audio1))
    tensor2 = torch.from_numpy(audio2).view(1, 1, len(audio2))
    mrstft = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=sample_rate)
    return mrstft(tensor1, tensor2)


def make_target_genome() -> np.ndarray:
    """A deterministic 12-gene genome for an audible single-carrier preset."""
    return np.array(
        [
            0.90, 0.80, 0.70, 0.60,  # envelope rates
            0.99, 0.95, 0.90, 0.00,  # envelope levels
            0.80,                    # output level
            1.0 / 31.0,              # coarse frequency -> 1
            0.00,                    # fine frequency
            0.50,                    # detune
        ],
        dtype=np.float64,
    )


def render_genome(genome: np.ndarray, active_ops: tuple[int, ...]) -> np.ndarray:
    space = ParamSpace.for_operators(make_base_preset(), active_ops)
    preset = space.decode(genome)
    synth = Synth()
    synth.load_preset(preset)
    return np.ascontiguousarray(synth.render(), dtype=np.float32)


class MRSTFTLossSpecTests(unittest.TestCase):
    def test_default_spec_matches_auraloss_default_loss(self):
        spec = MRSTFTLossSpec()
        spec.validate()
        self.assertEqual(
            spec.to_dict(),
            {
                "sample_rate": 44100,
                "fft_sizes": [1024, 2048, 512],
                "hop_sizes": [120, 240, 50],
                "win_lengths": [600, 1200, 240],
                "w_sc": 1.0,
                "w_log_mag": 1.0,
                "w_lin_mag": 0.0,
                "scale": None,
            },
        )
        self.assertEqual(
            MRSTFTLossSpec.from_dict(spec.to_dict()),
            spec,
        )
        explicit = build_mrstft_loss(spec, device="cpu")
        default = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=44100)
        generator = torch.Generator().manual_seed(1234)
        x = torch.randn(1, 1, 4096, generator=generator)
        y = torch.randn(1, 1, 4096, generator=generator)
        with torch.no_grad():
            explicit_value = float(explicit(x, y).item())
            default_value = float(default(x, y).item())
        self.assertEqual(explicit_value, default_value)

    def test_from_dict_rejects_unknown_keys(self):
        data = MRSTFTLossSpec().to_dict()
        data["unexpected"] = 1
        with self.assertRaises(ValueError):
            MRSTFTLossSpec.from_dict(data)

    def test_invalid_specs_are_rejected(self):
        invalid_specs = [
            MRSTFTLossSpec(sample_rate=0),
            MRSTFTLossSpec(sample_rate=True),
            MRSTFTLossSpec(fft_sizes=()),
            MRSTFTLossSpec(fft_sizes=(1024, 2048), hop_sizes=(120,)),
            MRSTFTLossSpec(hop_sizes=(120, 0, 50)),
            MRSTFTLossSpec(win_lengths=(600, 1200, -1)),
            MRSTFTLossSpec(w_sc=-1.0),
            MRSTFTLossSpec(w_log_mag=float("nan")),
            MRSTFTLossSpec(scale=123),
        ]
        for spec in invalid_specs:
            with self.assertRaises(ValueError):
                spec.validate()


class TargetEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.active_ops = (0,)
        cls.target_genome = make_target_genome()
        cls.target_audio = render_genome(cls.target_genome, cls.active_ops)
        if float(np.max(np.abs(cls.target_audio))) < 1e-3:
            raise RuntimeError("test target audio is silent")

    def make_evaluator(self, device: str = "cpu") -> TargetEvaluator:
        return TargetEvaluator(
            self.active_ops,
            self.target_audio,
            MRSTFTLossSpec(),
            device=device,
        )

    def test_properties_and_n_params(self):
        evaluator = self.make_evaluator()
        self.assertEqual(evaluator.active_ops, (0,))
        self.assertEqual(evaluator.n_params, 12)
        self.assertEqual(evaluator.device.type, "cpu")
        self.assertEqual(evaluator.loss_spec, MRSTFTLossSpec())
        evaluator_two = TargetEvaluator(
            (0, 1), render_genome(
                np.concatenate([self.target_genome, self.target_genome]),
                (0, 1),
            )
        )
        self.assertEqual(evaluator_two.n_params, 24)

    def test_silence_loss_and_self_loss_match_reference_loss(self):
        evaluator = self.make_evaluator()
        expected_silence = float(
            auraloss_default_mrstft_loss(
                np.zeros_like(self.target_audio),
                self.target_audio,
                sample_rate=44100,
            ).item()
        )
        self.assertAlmostEqual(
            evaluator.silence_loss, expected_silence, places=6
        )
        self.assertGreater(evaluator.silence_loss, 0.5)
        self_loss = evaluator(self.target_genome)
        self.assertAlmostEqual(self_loss, 0.0, places=7)

    def test_evaluate_matches_auraloss_default_pipeline(self):
        evaluator = self.make_evaluator()
        genome = np.linspace(0.1, 0.9, 12)
        candidate_audio = render_genome(genome, self.active_ops)
        reference = float(
            auraloss_default_mrstft_loss(
                candidate_audio, self.target_audio
            ).item()
        )
        value = evaluator(genome)
        self.assertAlmostEqual(value, reference, places=6)

    def test_interleaved_evaluations_do_not_leak_state(self):
        evaluator = self.make_evaluator()
        genome_a = np.linspace(0.1, 0.9, 12)
        genome_b = np.linspace(0.95, 0.05, 12)
        first_a = evaluator(genome_a)
        _ = evaluator(genome_b)
        second_a = evaluator(genome_a)
        self.assertEqual(first_a, second_a)

    def test_shared_synth_and_loss_are_used(self):
        synth = Synth()
        loss_fn = build_mrstft_loss(MRSTFTLossSpec(), device="cpu")
        evaluator = TargetEvaluator(
            self.active_ops,
            self.target_audio,
            MRSTFTLossSpec(),
            "cpu",
            synth=synth,
            loss_fn=loss_fn,
        )
        standalone = self.make_evaluator()
        genome = np.linspace(0.2, 0.8, 12)
        self.assertEqual(evaluator(genome), standalone(genome))

    def test_invalid_target_audio_is_rejected(self):
        for bad in (
            np.zeros((2, 10), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.array([0.0, np.nan, 0.0], dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                TargetEvaluator((0,), bad)

    def test_invalid_genome_is_rejected(self):
        evaluator = self.make_evaluator()
        bad = self.target_genome.copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            evaluator(bad)
        out_of_range = self.target_genome.copy()
        out_of_range[0] = 1.2
        with self.assertRaises(ValueError):
            evaluator(out_of_range)

    @unittest.skipUnless(
        torch.backends.mps.is_available(), "MPS device is not available"
    )
    def test_mps_matches_cpu_within_tolerance(self):
        cpu_evaluator = self.make_evaluator("cpu")
        mps_evaluator = self.make_evaluator("mps")
        self.assertAlmostEqual(
            mps_evaluator.silence_loss,
            cpu_evaluator.silence_loss,
            delta=1e-3,
        )
        genome = np.linspace(0.15, 0.85, 12)
        self.assertAlmostEqual(
            mps_evaluator(genome), cpu_evaluator(genome), delta=1e-3
        )


class BestSoFarLoggerTests(unittest.TestCase):
    def test_logger_records_raw_and_best_so_far(self):
        values = iter([3.0, 1.5, 2.0, 1.5, 0.5])
        logger = BestSoFarLogger(lambda genome: next(values), 5)
        returned = []
        for _ in range(5):
            returned.append(logger(np.zeros(24)))
        self.assertEqual(returned, [3.0, 1.5, 2.0, 1.5, 0.5])
        self.assertEqual(logger.count, 5)
        self.assertTrue(logger.is_complete)
        fitness, best = logger.finalize(5)
        np.testing.assert_array_equal(fitness, [3.0, 1.5, 2.0, 1.5, 0.5])
        np.testing.assert_array_equal(best, [3.0, 1.5, 1.5, 1.5, 0.5])
        self.assertEqual(fitness.dtype, np.float64)
        self.assertEqual(best.dtype, np.float64)

    def test_logger_rejects_extra_calls_bad_counts_and_nan(self):
        logger = BestSoFarLogger(lambda genome: 1.0, 2)
        logger(np.zeros(12))
        logger(np.zeros(12))
        with self.assertRaises(RuntimeError):
            logger(np.zeros(12))
        with self.assertRaises(RuntimeError):
            logger.finalize(1)

        nan_logger = BestSoFarLogger(lambda genome: float("nan"), 1)
        with self.assertRaises(ValueError):
            nan_logger(np.zeros(12))

        for bad_max in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                BestSoFarLogger(lambda genome: 1.0, bad_max)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BestSoFarLogger("not callable", 1)  # type: ignore[arg-type]

    def test_validate_trace_arrays_rejects_bad_traces(self):
        good_fitness = np.array([2.0, 1.0, 3.0])
        good_best = np.array([2.0, 1.0, 1.0])
        validate_trace_arrays(good_fitness, good_best)
        with self.assertRaises(ValueError):
            validate_trace_arrays(good_fitness, np.array([2.0, 1.0, 2.0]))
        with self.assertRaises(ValueError):
            validate_trace_arrays(good_fitness, np.array([2.0, 1.0]))
        with self.assertRaises(ValueError):
            validate_trace_arrays(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            validate_trace_arrays(
                np.array([1.0, np.nan]), np.array([1.0, 1.0])
            )

    def test_logger_integrates_with_ga_search(self):
        def objective(genome: np.ndarray) -> float:
            return float(np.sum((genome - 0.3) ** 2))

        n_genes = 24
        config = GAConfig(
            n_evaluations=200,
            pop_size=10,
            n_offsprings=10,
        )
        config.validate(n_genes)
        logger = BestSoFarLogger(objective, config.n_evaluations)
        result = GASearch(
            logger,
            n_genes,
            config,
            np.random.default_rng(42),
        ).run()
        self.assertEqual(logger.count, config.n_evaluations)
        self.assertEqual(result.n_evaluations, config.n_evaluations)
        fitness, best = logger.finalize(config.n_evaluations)
        self.assertEqual(len(fitness), config.n_evaluations)
        self.assertEqual(float(best[-1]), result.best_fitness)
        self.assertEqual(result.history[-1].archive_best, result.best_fitness)
        self.assertTrue(np.all(np.diff(best) <= 0.0))
        self.assertTrue(math.isfinite(float(best[-1])))


if __name__ == "__main__":
    unittest.main()
