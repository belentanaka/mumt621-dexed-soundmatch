"""Unit tests for the finite-budget (mu + lambda) GA."""

import unittest

import numpy as np

from lib.ga_search import GAConfig, GASearch


def make_config(**overrides):
    values = dict(
        mu=8,
        lam=6,
        n_gen=4,
        tournament_size=2,
        sbx_gene_probability=0.5,
        sbx_eta=2.0,
        mutation_eta=20.0,
    )
    values.update(overrides)
    return GAConfig(**values)


class SequenceRng:
    """Minimal random-number source that yields a fixed sequence of draws."""

    def __init__(self, draws):
        self.draws = list(draws)
        self.index = 0

    def random(self):
        if self.index >= len(self.draws):
            raise RuntimeError("deterministic RNG sequence exhausted")
        value = self.draws[self.index]
        self.index += 1
        return value


def deap_sbx_reference(x, y, *, eta, gate, draws):
    """Independent scalar rendering of DEAP's cxSimulatedBinaryBounded."""
    exponent = 1.0 / (eta + 1.0)
    child_a = np.empty_like(x, dtype=float)
    child_b = np.empty_like(y, dtype=float)
    index = 0

    def draw():
        nonlocal index
        value = draws[index]
        index += 1
        return value

    for i in range(len(x)):
        parent_a = float(x[i])
        parent_b = float(y[i])
        child_a[i] = parent_a
        child_b[i] = parent_b
        if draw() <= gate and abs(parent_a - parent_b) > 1e-14:
            lower = min(parent_a, parent_b)
            upper = max(parent_a, parent_b)
            difference = upper - lower
            rand = draw()

            beta = 1.0 + 2.0 * (lower - 0.0) / difference
            alpha = 2.0 - beta ** -(eta + 1.0)
            if rand <= 1.0 / alpha:
                beta_q = (rand * alpha) ** exponent
            else:
                beta_q = (1.0 / (2.0 - rand * alpha)) ** exponent
            value_a = 0.5 * (lower + upper - beta_q * difference)

            beta = 1.0 + 2.0 * (1.0 - upper) / difference
            alpha = 2.0 - beta ** -(eta + 1.0)
            if rand <= 1.0 / alpha:
                beta_q = (rand * alpha) ** exponent
            else:
                beta_q = (1.0 / (2.0 - rand * alpha)) ** exponent
            value_b = 0.5 * (lower + upper + beta_q * difference)

            value_a = float(np.clip(value_a, 0.0, 1.0))
            value_b = float(np.clip(value_b, 0.0, 1.0))
            if draw() <= 0.5:
                child_a[i] = value_b
                child_b[i] = value_a
            else:
                child_a[i] = value_a
                child_b[i] = value_b
    return child_a, child_b, index


class GASearchTests(unittest.TestCase):
    def make_search(self, evaluate, n_genes=24, seed=7, **overrides):
        return GASearch(
            evaluate=evaluate,
            n_genes=n_genes,
            config=make_config(**overrides),
            rng=np.random.default_rng(seed),
        )

    def test_default_config_has_provisional_values(self):
        config = GAConfig()
        self.assertEqual(config.mu, 100)
        self.assertEqual(config.lam, 50)
        self.assertEqual(config.n_gen, 400)
        self.assertEqual(config.tournament_size, 4)
        self.assertEqual(config.sbx_gene_probability, 0.5)
        self.assertEqual(config.sbx_eta, 2.0)
        self.assertEqual(config.mutation_eta, 5.0)
        self.assertEqual(config.n_evaluations, 20_100)
        self.assertFalse(hasattr(config, "operator_block_size"))
        self.assertFalse(hasattr(config, "block_inheritance_probability"))
        for n_genes in (1, 7, 12, 24, 36, 48):
            config.validate(n_genes)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            GAConfig(lam=5).validate(24)
        with self.assertRaises(ValueError):
            GAConfig(mu=0).validate(24)
        with self.assertRaises(ValueError):
            GAConfig().validate(0)
        with self.assertRaises(ValueError):
            GAConfig().validate(-3)
        for probability in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                GAConfig(sbx_gene_probability=probability).validate(24)
        with self.assertRaises(ValueError):
            GAConfig(sbx_eta=float("nan")).validate(24)

    def test_run_uses_exact_number_of_evaluations(self):
        evaluated = []

        def objective(genome):
            evaluated.append(genome.copy())
            return float(np.sum((genome - 0.3) ** 2))

        config = make_config()
        result = self.make_search(objective, **{
            key: getattr(config, key)
            for key in (
                "mu", "lam", "n_gen", "tournament_size",
                "sbx_gene_probability", "sbx_eta", "mutation_eta",
            )
        }).run()

        self.assertEqual(len(evaluated), config.n_evaluations)
        self.assertEqual(result.n_evaluations, config.n_evaluations)
        self.assertEqual(len(result.history), config.n_gen + 1)

        fitnesses = [float(np.sum((genome - 0.3) ** 2)) for genome in evaluated]
        best_index = int(np.argmin(fitnesses))
        self.assertEqual(result.best_fitness, fitnesses[best_index])
        np.testing.assert_array_equal(result.best_genome, evaluated[best_index])

        for genome in evaluated:
            self.assertTrue(np.all(np.isfinite(genome)))
            self.assertTrue(np.all((genome >= 0.0) & (genome <= 1.0)))

        archive = [record.archive_best for record in result.history]
        self.assertEqual(archive, sorted(archive, reverse=True))
        self.assertEqual(
            [record.generation for record in result.history],
            list(range(config.n_gen + 1)),
        )

    def test_same_seed_reproduces_run(self):
        def objective(genome):
            return float(np.sum(np.abs(genome - 0.4)))

        first = self.make_search(objective, seed=123).run()
        second = self.make_search(objective, seed=123).run()
        other = self.make_search(objective, seed=124).run()

        np.testing.assert_array_equal(first.best_genome, second.best_genome)
        self.assertEqual(first.best_fitness, second.best_fitness)
        self.assertEqual(first.history, second.history)
        self.assertFalse(np.array_equal(first.best_genome, other.best_genome))

    def test_sbx_zero_probability_copies_parents(self):
        search = self.make_search(
            lambda genome: 0.0,
            n_genes=7,
            sbx_gene_probability=0.0,
        )
        parent_a = np.linspace(0.05, 0.95, 7)
        parent_b = np.linspace(0.90, 0.10, 7)
        rng = SequenceRng([0.0] * 7)
        search._rng = rng
        child_a, child_b = search._sbx_pair(parent_a, parent_b)
        np.testing.assert_array_equal(child_a, parent_a)
        np.testing.assert_array_equal(child_b, parent_b)
        self.assertEqual(rng.index, 7)

    def test_sbx_matches_deap_reference_consumption_and_values(self):
        parents_a = np.array([0.10, 0.50, 0.90, 0.25, 0.60, 0.02, 0.77])
        parents_b = np.array([0.80, 0.50, 0.20, 0.25, 0.10, 0.98, 0.33])
        for eta in (1.0, 2.0, 5.0):
            for gate in (0.25, 0.5, 1.0):
                sequence = [
                    (0.137 * index + 0.011) % 0.97 + 0.001
                    for index in range(80)
                ]
                reference_a, reference_b, consumed = deap_sbx_reference(
                    parents_a,
                    parents_b,
                    eta=eta,
                    gate=gate,
                    draws=sequence,
                )
                search = self.make_search(
                    lambda genome: 0.0,
                    n_genes=len(parents_a),
                    sbx_eta=eta,
                    sbx_gene_probability=gate,
                )
                rng = SequenceRng(sequence)
                search._rng = rng
                child_a, child_b = search._sbx_pair(parents_a, parents_b)
                np.testing.assert_array_equal(child_a, reference_a)
                np.testing.assert_array_equal(child_b, reference_b)
                self.assertEqual(rng.index, consumed)

    def test_sbx_preserves_bounds_and_equal_parents(self):
        search = self.make_search(
            lambda genome: 0.0,
            n_genes=12,
            sbx_gene_probability=0.5,
        )
        equal = np.full(12, 0.375)
        child_a, child_b = search._sbx_pair(equal, equal)
        np.testing.assert_array_equal(child_a, equal)
        np.testing.assert_array_equal(child_b, equal)

        rng = np.random.default_rng(99)
        for _ in range(300):
            parent_a = rng.random(12)
            parent_b = rng.random(12)
            child_a, child_b = search._sbx_pair(parent_a, parent_b)
            self.assertTrue(np.all(np.isfinite(child_a)))
            self.assertTrue(np.all(np.isfinite(child_b)))
            self.assertTrue(np.all((child_a >= 0.0) & (child_a <= 1.0)))
            self.assertTrue(np.all((child_b >= 0.0) & (child_b <= 1.0)))

    def test_sbx_gates_each_gene_independently(self):
        search = self.make_search(
            lambda genome: 0.0,
            n_genes=12,
            sbx_gene_probability=0.5,
        )
        rng = np.random.default_rng(5)
        untouched = 0
        total_genes = 0
        for _ in range(500):
            parent_a = rng.random(12)
            parent_b = rng.random(12)
            child_a, child_b = search._sbx_pair(parent_a, parent_b)
            copied = (
                (child_a == parent_a)
                & (child_b == parent_b)
            )
            untouched += int(np.sum(copied))
            total_genes += 12
        fraction = untouched / total_genes
        self.assertAlmostEqual(fraction, 0.5, delta=0.04)

    def test_polynomial_mutation_stays_bounded(self):
        search = self.make_search(lambda genome: 0.0, n_genes=12)
        for value in (0.0, 1e-6, 0.2, 0.5, 0.8, 1.0 - 1e-6, 1.0):
            for _ in range(100):
                mutated = search._polynomial_mutation(value)
                self.assertTrue(np.isfinite(mutated))
                self.assertGreaterEqual(mutated, 0.0)
                self.assertLessEqual(mutated, 1.0)

    def test_mutation_probability_is_one_over_n(self):
        for n_genes in (12, 48):
            search = self.make_search(lambda genome: 0.0, n_genes=n_genes)
            child = np.full(n_genes, 0.5)
            changed = []
            for _ in range(4000):
                mutated = search._mutate(child)
                changed.append(int(np.sum(mutated != child)))
            mean_changed = float(np.mean(changed))
            self.assertAlmostEqual(mean_changed, 1.0, delta=0.08)

    def test_plus_survival_keeps_best_and_discards_worst(self):
        search = self.make_search(lambda genome: 0.0, mu=3, lam=4)
        parents = np.arange(4 * 24, dtype=float).reshape(4, 24)
        parent_fitness = np.array([4.0, 1.0, 8.0, 2.0])
        offspring = np.arange(100, 100 + 4 * 24, dtype=float).reshape(4, 24)
        offspring_fitness = np.array([0.0, 9.0, 3.0, 7.0])

        survivors, fitness = search._select_survivors(
            parents, parent_fitness, offspring, offspring_fitness
        )

        np.testing.assert_array_equal(fitness, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(survivors[0], offspring[0])
        np.testing.assert_array_equal(survivors[1], parents[1])
        np.testing.assert_array_equal(survivors[2], parents[3])

    def test_nonfinite_fitness_is_rejected(self):
        search = self.make_search(lambda genome: float("nan"))
        with self.assertRaises(ValueError):
            search.run()


if __name__ == "__main__":
    unittest.main()
