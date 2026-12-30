"""Unit tests for the minimal core-only target gates."""

from __future__ import annotations

import unittest

import numpy as np

from lib.base_preset import make_base_preset
from lib.targets.quality import (
    QualityConfig,
    RenderSpec,
    SynthRenderer,
    assess_preset,
    mute_operators,
)


class _MuteAwareStubRenderer:
    """Stub renderer: returns supplied audio unless carrier 0 is muted."""

    def __init__(self, audio: np.ndarray) -> None:
        self.spec = RenderSpec.from_synth()
        self._audio = np.asarray(audio, dtype=np.float64)

    def render(self, preset):
        patch = preset.to_patch()
        if patch.op[0].output_level == 0:
            return np.zeros_like(self._audio)
        return self._audio.copy()


def _held_audio(frequency=261.625565, amplitude=0.3, decay=None):
    spec = RenderSpec.from_synth()
    sr = spec.sample_rate
    t_note = np.arange(spec.note_samples, dtype=np.float64) / sr
    note = amplitude * np.sin(2.0 * np.pi * frequency * t_note)
    if decay is not None:
        note = note * np.exp(-t_note / decay)
    return np.concatenate(
        (note, np.zeros(spec.release_samples, dtype=np.float64))
    )


def _simple_preset(active_ops, output_levels=None, rates=None, levels=None):
    patch = make_base_preset().to_patch()
    for op in active_ops:
        operator = patch.op[op]
        operator.output_level = (
            output_levels.get(op, 85) if output_levels else 85
        )
        operator.envelope.rates = list(rates or [99, 99, 99, 99])
        operator.envelope.levels = list(levels or [99, 99, 99, 0])
        operator.frequency_coarse = 1
        operator.frequency_fine = 0
        operator.detune = 7
    return patch.to_preset()


class QualityConfigTests(unittest.TestCase):
    def test_defaults_roundtrip_and_validation(self):
        config = QualityConfig()
        self.assertEqual(
            config.to_dict(),
            {
                "peak_min": 0.12,
                "peak_max": 0.95,
                "note_rms_min": 0.02,
                "dc_offset_max": 0.005,
                "carrier_relative_balance_min": 0.3,
                "modulator_isolated_tvd_min": 0.08,
            },
        )
        self.assertEqual(QualityConfig.from_dict(config.to_dict()), config)
        with self.assertRaises(ValueError):
            QualityConfig(peak_min=0.96, peak_max=0.5)
        with self.assertRaises(ValueError):
            QualityConfig(carrier_relative_balance_min=0.0)
        with self.assertRaises(ValueError):
            QualityConfig(modulator_isolated_tvd_min=1.5)
        with self.assertRaises(ValueError):
            QualityConfig(note_rms_min=-0.1)
        with self.assertRaises(ValueError):
            QualityConfig.from_dict(
                {"peak_min": 0.12, "tail_rms_ratio_max": 0.15}
            )


class MinimalGateTests(unittest.TestCase):
    def test_structural_gate(self):
        spec = RenderSpec.from_synth()
        renderer = _MuteAwareStubRenderer(_held_audio())

        inactive_audible = make_base_preset().to_patch()
        inactive_audible.op[0].output_level = 85
        inactive_audible.op[1].output_level = 50
        result = assess_preset(
            renderer, inactive_audible.to_preset(), (0,), spec
        )
        self.assertFalse(result.passed)
        self.assertIn("inactive_output_level:1", result.failures)

        active_silent = _simple_preset((0,), output_levels={0: 0})
        result = assess_preset(renderer, active_silent, (0,), spec)
        self.assertFalse(result.passed)
        self.assertIn("active_output_level:0", result.failures)

    def test_basic_peak_rms_dc_and_finite_gates(self):
        spec = RenderSpec.from_synth()
        preset = _simple_preset((0,))

        peak_high = assess_preset(
            _MuteAwareStubRenderer(_held_audio(amplitude=0.97)),
            preset,
            (0,),
            spec,
        )
        self.assertIn("peak", peak_high.failures)
        peak_low = assess_preset(
            _MuteAwareStubRenderer(_held_audio(amplitude=0.05)),
            preset,
            (0,),
            spec,
        )
        self.assertIn("peak", peak_low.failures)

        dc_audio = _held_audio() + 0.01
        dc_result = assess_preset(
            _MuteAwareStubRenderer(dc_audio), preset, (0,), spec
        )
        self.assertIn("dc_offset", dc_result.failures)

        # A short loud click has adequate peak but fails the RMS floor.
        click = np.zeros(spec.sample_count, dtype=np.float64)
        click[100:103] = 0.3
        rms_result = assess_preset(
            _MuteAwareStubRenderer(click), preset, (0,), spec
        )
        self.assertIn("note_rms_min", rms_result.failures)
        self.assertNotIn("peak", rms_result.failures)

        nonfinite = _held_audio()
        nonfinite[0] = np.nan
        finite_result = assess_preset(
            _MuteAwareStubRenderer(nonfinite), preset, (0,), spec
        )
        self.assertEqual(finite_result.failures, ("finite",))

    def test_optional_old_gates_are_not_applied(self):
        spec = RenderSpec.from_synth()
        preset = _simple_preset((0,))

        # Loud sustained tone with RMS > old upper bound 0.30.
        loud = _held_audio(amplitude=0.85)
        new_loud = assess_preset(
            _MuteAwareStubRenderer(loud), preset, (0,), spec
        )
        self.assertTrue(new_loud.passed, new_loud.failures)
        self.assertGreater(new_loud.features.note_rms, 0.30)

        # Bright 5 kHz tone exceeds old centroid cap (3500 Hz).
        bright = _held_audio(frequency=5000.0, amplitude=0.3)
        new_bright = assess_preset(
            _MuteAwareStubRenderer(bright), preset, (0,), spec
        )
        self.assertTrue(new_bright.passed, new_bright.failures)
        self.assertGreater(new_bright.features.spectral_centroid_hz, 3500.0)

        # Decaying envelope fails the old activity gate but passes v1min.
        decay_audio = _held_audio(amplitude=0.4, decay=0.05)
        new_decay = assess_preset(
            _MuteAwareStubRenderer(decay_audio), preset, (0,), spec
        )
        self.assertTrue(new_decay.passed, new_decay.failures)
        self.assertLess(new_decay.features.active_frame_fraction, 0.5)

    def test_mute_operators_multiple(self):
        preset = _simple_preset(
            (0, 1, 2, 3), output_levels={op: 80 for op in range(4)}
        )
        muted = mute_operators(preset, [0, 3]).to_patch()
        original = preset.to_patch()
        self.assertEqual(muted.op[0].output_level, 0)
        self.assertEqual(muted.op[3].output_level, 0)
        self.assertEqual(muted.op[1].output_level, 80)
        self.assertEqual(original.op[0].output_level, 80)
        with self.assertRaises(ValueError):
            mute_operators(preset, [6])


class CausalGateTests(unittest.TestCase):
    def test_carrier_relative_balance(self):
        spec = RenderSpec.from_synth()
        renderer = SynthRenderer()
        patch = make_base_preset().to_patch()
        for op, level, coarse in ((0, 80, 1), (1, 90, 2), (2, 35, 1)):
            operator = patch.op[op]
            operator.output_level = level
            operator.envelope.rates = [99, 99, 99, 99]
            operator.envelope.levels = [99, 99, 99, 0]
            operator.frequency_coarse = coarse
            operator.frequency_fine = 0
            operator.detune = 7
        result = assess_preset(
            renderer, patch.to_preset(), (0, 1, 2), spec
        )
        self.assertFalse(result.passed)
        self.assertIn("carrier_balance:2", result.failures)
        carrier_ops = {
            item.op_index: item
            for item in result.operators
            if item.role == "carrier"
        }
        self.assertLess(
            carrier_ops[2].carrier_relative_balance,
            QualityConfig().carrier_relative_balance_min,
        )

        single = _simple_preset((0,), output_levels={0: 80})
        single_result = assess_preset(renderer, single, (0,), spec)
        self.assertTrue(single_result.passed, single_result.failures)
        self.assertEqual(
            single_result.operators[0].carrier_relative_balance, 1.0
        )

    def test_modulator_isolated_tvd_strong_weak_and_invariance(self):
        spec = RenderSpec.from_synth()
        renderer = SynthRenderer()

        def make_patch(mod3_level=92, carrier2_level=85, mod1_level=92):
            patch = make_base_preset().to_patch()
            for op, level, coarse in (
                (0, 85, 1),
                (1, mod1_level, 2),
                (2, carrier2_level, 1),
                (3, mod3_level, 2),
            ):
                operator = patch.op[op]
                operator.output_level = level
                operator.envelope.rates = [99, 99, 99, 99]
                operator.envelope.levels = [99, 99, 99, 0]
                operator.frequency_coarse = coarse
                operator.frequency_fine = 0
                operator.detune = 7
            return patch.to_preset()

        strong = assess_preset(
            renderer, make_patch(), (0, 1, 2, 3), spec
        )
        self.assertTrue(strong.passed, strong.failures)
        tvd_by_op = {
            item.op_index: item.modulator_isolated_tvd
            for item in strong.operators
            if item.role == "modulator"
        }
        self.assertGreater(tvd_by_op[1], 0.2)
        self.assertGreater(tvd_by_op[3], 0.2)

        scaled = assess_preset(
            renderer, make_patch(carrier2_level=40), (0, 1, 2, 3), spec
        )
        scaled_tvd = {
            item.op_index: item.modulator_isolated_tvd
            for item in scaled.operators
            if item.role == "modulator"
        }
        self.assertAlmostEqual(tvd_by_op[1], scaled_tvd[1], places=12)
        self.assertIn("carrier_balance:2", scaled.failures)

        weak = assess_preset(
            renderer, make_patch(mod1_level=25), (0, 1, 2, 3), spec
        )
        self.assertIn("modulator_utilization:1", weak.failures)


if __name__ == "__main__":
    unittest.main()
