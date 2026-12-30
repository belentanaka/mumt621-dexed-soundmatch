"""Unit tests for the normalized-genome Preset parameter space."""

import unittest

import numpy as np
from dexed import Preset

from lib.core.base_preset import make_base_preset
from lib.core.param_space import ParamSpace

GENE_FIELDS = (
    "op_env_rates",
    "op_env_levels",
    "op_output_level",
    "op_frequency_coarse",
    "op_frequency_fine",
    "op_detune",
)


def preset_layout():
    """Return field shapes, offsets, and sizes using the public Preset API."""
    default = Preset()
    layout = {}
    offset = 0
    for field in Preset.DATA_FIELDS:
        shape = tuple(int(dim) for dim in np.asarray(getattr(default, field)).shape)
        size = int(np.prod(shape)) if shape else 1
        layout[field] = (shape, offset, size)
        offset += size
    return layout


PRESET_LAYOUT = preset_layout()


def flat_index(key):
    if isinstance(key, str):
        field = key
        index = ()
    else:
        field = key[0]
        index = tuple(key[1:])
    shape, offset, _ = PRESET_LAYOUT[field]
    if not index:
        return offset
    return offset + int(np.ravel_multi_index(index, shape))


def expected_operator_keys(operators):
    keys = []
    for op in sorted(set(operators)):
        for field in GENE_FIELDS:
            shape = PRESET_LAYOUT[field][0]
            for rest in np.ndindex(shape[1:]):
                keys.append((field, op, *(int(i) for i in rest)))
    return tuple(keys)


def free_flat_indices(space):
    return {flat_index(key) for key in space.free_keys}


def make_sentinel_preset():
    """Return a valid Preset whose fields differ from the canonical base."""
    values = make_base_preset().to_array().copy()
    for field in Preset.DATA_FIELDS:
        shape, offset, size = PRESET_LAYOUT[field]
        if field in Preset.SCALES:
            values[offset : offset + size] = np.linspace(0.11, 0.89, size)
        else:
            values[offset : offset + size] = 1
    return Preset.from_array(values)


def genome_with_native_values(space, native_by_key):
    genome = np.zeros(space.n_params, dtype=np.float64)
    for i, key in enumerate(space.free_keys):
        field = key if isinstance(key, str) else key[0]
        scale = Preset.SCALES[field]
        genome[i] = native_by_key[key] / scale
    return genome


class ParamSpaceConstructionTests(unittest.TestCase):
    def test_empty_space_has_empty_genome(self):
        base = make_base_preset()
        space = ParamSpace(base)

        self.assertEqual(space.n_params, 0)
        self.assertEqual(space.free_keys, ())
        decoded = space.decode(np.array([], dtype=float))
        np.testing.assert_array_equal(decoded.to_array(), base.to_array())

    def test_research_operator_sets_have_expected_layout(self):
        base = make_base_preset()
        for operators in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
            with self.subTest(operators=operators):
                space = ParamSpace.for_operators(base, operators)
                self.assertEqual(space.n_params, 12 * len(operators))
                self.assertEqual(
                    space.free_keys, expected_operator_keys(operators)
                )

    def test_operator_order_and_duplicates_do_not_change_layout(self):
        base = make_base_preset()
        canonical = ParamSpace.for_operators(base, [0, 1, 2, 3])
        reordered = ParamSpace.for_operators(base, [3, 1, 3, 0, 2, 0])

        self.assertEqual(reordered.n_params, canonical.n_params)
        self.assertEqual(reordered.free_keys, canonical.free_keys)

    def test_operator_indices_accept_numpy_integers(self):
        space = ParamSpace.for_operators(make_base_preset(), [np.int64(2)])
        self.assertEqual(space.free_keys, expected_operator_keys([2]))

    def test_for_operators_rejects_invalid_operator_indices(self):
        base = make_base_preset()
        for operators in (
            [True],
            [-1],
            [6],
            [1.5],
            ["1"],
            [np.float64(1.0)],
            [10**6],
        ):
            with self.subTest(operators=operators):
                with self.assertRaises(ValueError):
                    ParamSpace.for_operators(base, operators)

    def test_for_operators_preserves_every_value_outside_the_selected_fields(self):
        base = make_sentinel_preset()
        for operators in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
            with self.subTest(operators=operators):
                space = ParamSpace.for_operators(base, operators)
                genome = np.linspace(0.0, 1.0, space.n_params)
                decoded = space.decode(genome).to_array()

                base_values = base.to_array()
                free_mask = np.zeros(base_values.shape, dtype=bool)
                free_mask[list(free_flat_indices(space))] = True
                np.testing.assert_array_equal(
                    decoded[~free_mask], base_values[~free_mask]
                )

    def test_selecting_operators_does_not_impose_silence_on_locked_operators(self):
        base = make_sentinel_preset()
        space = ParamSpace.for_operators(base, [0, 1])
        decoded = space.decode(np.full(space.n_params, 0.5))

        base_values = base.to_array()
        decoded_values = decoded.to_array()
        for operator in (2, 3, 4, 5):
            index = flat_index(("op_output_level", operator))
            self.assertEqual(decoded_values[index], base_values[index])
            self.assertNotEqual(decoded_values[index], 0.0)


class ParamSpaceFreezeStateTests(unittest.TestCase):
    def test_bare_string_is_a_single_key_and_selects_all_its_slots(self):
        base = make_base_preset()

        scalar_space = ParamSpace(base, "lfo_delay")
        self.assertEqual(scalar_space.n_params, 1)
        self.assertEqual(scalar_space.free_keys, ("lfo_delay",))

        array_space = ParamSpace(base, "op_env_rates")
        self.assertEqual(array_space.n_params, 24)
        self.assertEqual(len(array_space.free_keys), 24)
        self.assertTrue(
            all(key[0] == "op_env_rates" for key in array_space.free_keys)
        )

    def test_partial_and_full_indices_select_nested_slices(self):
        space = ParamSpace(make_base_preset())
        space.unfreeze(("op_env_rates", 2))

        self.assertEqual(space.n_params, 4)
        self.assertEqual(
            space.free_keys,
            (
                ("op_env_rates", 2, 0),
                ("op_env_rates", 2, 1),
                ("op_env_rates", 2, 2),
                ("op_env_rates", 2, 3),
            ),
        )
        self.assertFalse(space.is_free("op_env_rates"))
        self.assertTrue(space.is_free(("op_env_rates", 2)))
        self.assertTrue(space.is_free(("op_env_rates", 2, 1)))

        space.unfreeze(("op_env_rates", 2, 1))
        self.assertEqual(space.n_params, 4)

        space.freeze(("op_env_rates", 2, 1))
        self.assertEqual(space.n_params, 3)
        self.assertFalse(space.is_free(("op_env_rates", 2)))
        self.assertFalse(space.is_free(("op_env_rates", 2, 1)))
        self.assertTrue(space.is_free(("op_env_rates", 2, 0)))

        space.freeze(("op_env_rates", 2))
        self.assertEqual(space.n_params, 0)
        self.assertFalse(space.is_free(("op_env_rates", 2, 0)))

    def test_is_free_requires_every_slot_selected_by_a_prefix(self):
        space = ParamSpace(make_base_preset())
        space.unfreeze(("op_env_rates", 0, 0), ("op_env_rates", 0, 2))

        self.assertEqual(space.n_params, 2)
        self.assertTrue(space.is_free(("op_env_rates", 0, 0)))
        self.assertFalse(space.is_free(("op_env_rates", 0)))
        self.assertFalse(space.is_free("op_env_rates"))

        space.unfreeze(("op_env_rates", 0, 1), ("op_env_rates", 0, 3))
        self.assertTrue(space.is_free(("op_env_rates", 0)))
        self.assertFalse(space.is_free("op_env_rates"))

    def test_multiple_keys_and_repeated_mutations_are_supported(self):
        space = ParamSpace(make_base_preset())
        space.unfreeze("lfo_delay", ("op_detune", 3), ("op_env_rates", 1))
        self.assertEqual(space.n_params, 6)
        self.assertTrue(space.is_free("lfo_delay"))
        self.assertTrue(space.is_free(("op_detune", 3)))
        self.assertTrue(space.is_free(("op_env_rates", 1)))

        space.freeze("lfo_delay", ("op_env_rates", 1))
        self.assertEqual(space.free_keys, (("op_detune", 3),))

        space.freeze(("op_detune", 3))
        space.freeze(("op_detune", 3))
        self.assertEqual(space.n_params, 0)

    def test_global_array_fields_support_partial_indices(self):
        space = ParamSpace(make_base_preset(), [("pitch_env_rates", 2)])
        self.assertEqual(space.n_params, 1)
        self.assertEqual(space.free_keys, (("pitch_env_rates", 2),))

        space.unfreeze("pitch_env_rates")
        self.assertEqual(space.n_params, 4)
        space.freeze(("pitch_env_rates", 1))
        self.assertEqual(space.n_params, 3)
        self.assertFalse(space.is_free("pitch_env_rates"))
        self.assertFalse(space.is_free(("pitch_env_rates", 1)))

    def test_free_keys_are_always_in_canonical_order(self):
        space = ParamSpace(make_base_preset())
        space.unfreeze(
            ("op_detune", 4),
            "lfo_delay",
            ("op_frequency_coarse", 1),
            ("op_env_rates", 0, 2),
        )

        self.assertEqual(
            space.free_keys,
            (
                "lfo_delay",
                ("op_env_rates", 0, 2),
                ("op_frequency_coarse", 1),
                ("op_detune", 4),
            ),
        )

    def test_invalid_keys_are_rejected_by_all_key_operations(self):
        base = make_base_preset()
        cases = (
            ("missing_field", "not_a_field", KeyError),
            (("missing_field", 0), ("not_a_field", 0), KeyError),
            ("categorical_field", "algorithm", ValueError),
            (("categorical_tuple",), ("algorithm",), ValueError),
            ("operator_categorical", "op_frequency_mode", ValueError),
            ("lfo_wave", "lfo_wave", ValueError),
            ("bare_integer", 123, TypeError),
            ("empty_tuple", (), TypeError),
            ("tuple_without_field", (1, 0), TypeError),
            ("list_key", ["lfo_delay"], TypeError),
            ("string_index", ("op_detune", "1"), TypeError),
            ("bool_index", ("op_detune", True), TypeError),
            ("numpy_bool_index", ("op_detune", np.bool_(True)), TypeError),
            ("too_many_indices", ("op_detune", 0, 0), ValueError),
            ("scalar_extra_index", ("lfo_delay", 0), ValueError),
            ("negative_index", ("op_detune", -1), IndexError),
            ("upper_index", ("op_detune", 6), IndexError),
            ("operator_index", ("op_env_rates", 6, 0), IndexError),
            ("envelope_index", ("op_env_rates", 0, 4), IndexError),
            ("negative_operator", ("op_env_rates", -1, 0), IndexError),
        )

        for label, key, error in cases:
            for operation in ("freeze", "unfreeze", "is_free"):
                with self.subTest(case=label, operation=operation):
                    space = ParamSpace(base)
                    with self.assertRaises(error):
                        getattr(space, operation)(key)
                    self.assertEqual(space.n_params, 0)


class ParamSpaceDecodeTests(unittest.TestCase):
    def assert_decoded_native_values(self, space, genome, native_by_key):
        decoded = space.decode(genome)
        values = decoded.to_array()
        for key, expected_native in native_by_key.items():
            field = key if isinstance(key, str) else key[0]
            scale = Preset.SCALES[field]
            value = float(values[flat_index(key)])
            self.assertAlmostEqual(value, expected_native / scale, places=6)
            self.assertEqual(round(value * scale), expected_native)
        return decoded

    def test_decode_maps_genome_to_quantized_native_values(self):
        base = make_sentinel_preset()
        space = ParamSpace.for_operators(base, [0, 2])
        native = {}
        for i, key in enumerate(space.free_keys):
            field = key[0]
            scale = Preset.SCALES[field]
            native[key] = (7 * i + scale // 3) % (scale + 1)
        genome = genome_with_native_values(space, native)

        decoded = self.assert_decoded_native_values(space, genome, native)

        values = decoded.to_array()
        base_values = base.to_array()
        free_mask = np.zeros(values.shape, dtype=bool)
        free_mask[list(free_flat_indices(space))] = True
        np.testing.assert_array_equal(values[~free_mask], base_values[~free_mask])

    def test_decode_reaches_both_endpoints_for_every_free_field(self):
        base = make_base_preset()
        space = ParamSpace.for_operators(base, [0, 3])
        for endpoint in (0, 1):
            native = {}
            for key in space.free_keys:
                field = key[0]
                native[key] = endpoint * Preset.SCALES[field]
            genome = genome_with_native_values(space, native)
            with self.subTest(endpoint=endpoint):
                self.assert_decoded_native_values(space, genome, native)

    def test_decode_rounds_and_clamps_at_field_specific_scales(self):
        base = make_base_preset()
        cases = (
            ("op_frequency_coarse", 1, 0.0, 0),
            ("op_frequency_coarse", 1, 0.5, 16),
            ("op_frequency_coarse", 1, 1.0, 31),
            ("op_detune", 2, 0.0, 0),
            ("op_detune", 2, 0.25, 4),
            ("op_detune", 2, 1.0, 14),
            ("op_output_level", 3, 0.0, 0),
            ("op_output_level", 3, 0.5, 50),
            ("op_output_level", 3, 1.0, 99),
        )
        for field, operator, gene, expected_native in cases:
            with self.subTest(field=field, gene=gene):
                space = ParamSpace(base, [(field, operator)])
                decoded = space.decode(np.array([gene], dtype=float))
                scale = Preset.SCALES[field]
                value = float(decoded.to_array()[flat_index((field, operator))])
                self.assertEqual(round(value * scale), expected_native)
                self.assertAlmostEqual(value, expected_native / scale, places=6)

    def test_decode_rejects_invalid_genomes_without_changing_the_space(self):
        base = make_base_preset()
        space = ParamSpace.for_operators(base, [0])
        base_before = base.to_array()
        keys_before = space.free_keys

        invalid = [
            np.zeros(space.n_params - 1),
            np.zeros(space.n_params + 1),
            np.zeros((space.n_params, 1)),
            np.array(0.0),
        ]
        for value in (np.nan, np.inf, -np.inf, -1e-9, 1.0 + 1e-9):
            genome = np.full(space.n_params, 0.5)
            genome[3] = value
            invalid.append(genome)

        for genome in invalid:
            with self.subTest(shape=genome.shape, values=genome.ravel()[:4]):
                with self.assertRaises(ValueError):
                    space.decode(genome)
                self.assertEqual(space.n_params, 12)
                self.assertEqual(space.free_keys, keys_before)
                np.testing.assert_array_equal(space.base_preset.to_array(), base_before)

    def test_base_preset_and_returned_presets_are_isolated_copies(self):
        base = make_base_preset()
        before = base.to_array().copy()
        space = ParamSpace(base)

        base.algorithm = 5
        base.lfo_delay = 0.9
        base.op_output_level[:] = 0.75
        np.testing.assert_array_equal(space.base_preset.to_array(), before)

        returned = space.base_preset
        returned.algorithm = 6
        returned.op_output_level[:] = 0.2
        np.testing.assert_array_equal(space.base_preset.to_array(), before)

        genome = np.zeros(space.n_params, dtype=float)
        first = space.decode(genome)
        first.op_output_level[:] = 0.8
        first.algorithm = 4
        second = space.decode(genome)
        np.testing.assert_array_equal(second.to_array(), before)


class ParamSpaceEncodeTests(unittest.TestCase):
    def test_encode_uses_canonical_order_and_matches_decode_quantization(self):
        base = make_base_preset()
        space = ParamSpace.for_operators(base, [3, 1])
        native = {}
        for i, key in enumerate(space.free_keys):
            scale = Preset.SCALES[key[0]]
            native[key] = (11 * i + 5) % (scale + 1)
        genome = genome_with_native_values(space, native)
        decoded = space.decode(genome)

        encoded = space.encode(decoded)
        self.assertEqual(encoded.shape, (space.n_params,))
        for i, key in enumerate(space.free_keys):
            scale = Preset.SCALES[key[0]]
            self.assertAlmostEqual(float(encoded[i]), native[key] / scale, places=6)

        redecoded = space.decode(encoded)
        np.testing.assert_array_equal(redecoded.to_array(), decoded.to_array())

    def test_encode_ignores_nonfree_values_in_the_input_preset(self):
        base = make_sentinel_preset()
        space = ParamSpace(base, [("lfo_delay",), ("op_detune", 2)])
        input_values = base.to_array().copy()

        input_values[flat_index(("lfo_delay",))] = 0.25
        input_values[flat_index(("op_detune", 2))] = 0.5
        input_values[flat_index(("op_detune", 1))] = 0.75
        input_values[flat_index(("op_output_level", 2))] = 0.4
        input_values[flat_index("feedback")] = 0.1
        input_values[flat_index("algorithm")] = 7
        preset = Preset.from_array(input_values)

        encoded = space.encode(preset)
        self.assertAlmostEqual(float(encoded[0]), 25 / 99, places=6)
        self.assertAlmostEqual(float(encoded[1]), 7 / 14, places=6)

    def test_encode_clamps_finite_values_to_the_normalized_range(self):
        base = make_base_preset()
        space = ParamSpace(base, [("op_detune", 3), ("lfo_delay",)])
        values = base.to_array().copy()
        values[flat_index(("op_detune", 3))] = 1.4
        values[flat_index(("lfo_delay",))] = -0.3
        preset = Preset.from_array(values)

        encoded = space.encode(preset)
        by_key = dict(zip(space.free_keys, encoded))
        self.assertEqual(float(by_key[("op_detune", 3)]), 1.0)
        self.assertEqual(float(by_key["lfo_delay"]), 0.0)

    def test_decode_encode_projection_leaves_frozen_fields_at_base_values(self):
        base = make_sentinel_preset()
        space = ParamSpace.for_operators(base, [0, 1])
        values = base.to_array().copy()
        for i, key in enumerate(space.free_keys):
            values[flat_index(key)] = (i % 10) / 10
        supplied = Preset.from_array(values)

        projected = space.decode(space.encode(supplied))
        projected_values = projected.to_array()
        base_values = base.to_array()
        free_mask = np.zeros(base_values.shape, dtype=bool)
        free_mask[list(free_flat_indices(space))] = True
        np.testing.assert_array_equal(
            projected_values[~free_mask], base_values[~free_mask]
        )


if __name__ == "__main__":
    unittest.main()
