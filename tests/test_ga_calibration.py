"""Unit tests for GA calibration helpers, statistics, and stage execution."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from contextlib import redirect_stderr

import numpy as np
import torch

from lib.base_preset import make_base_preset
from lib.evaluator import MRSTFTLossSpec
from lib.ga_calibration import (
    BUDGET_CHECK_CHECKPOINTS,
    BUDGET_CHECK_MAX_BUDGET,
    BUDGET_CHECK_REP_INDEX,
    BUDGET_CHECK_TARGET_INDICES,
    EvalCell,
    LEAN_GRIDS,
    N_TESTS,
    REFERENCE_BUDGET,
    STAGE1_BUDGET,
    STAGE1_LHS_SAMPLES,
    STAGE1_TARGET_INDICES,
    STAGE1_REP_INDICES,
    STAGE2_BUDGET,
    STAGE2_TARGET_INDICES,
    STAGE2_REP_INDICES,
    STAGE3_TARGET_INDICES,
    STAGE3_REP_INDICES,
    aggregate_ga_scores,
    anchor_search_params,
    average_ranks,
    best_at_budget,
    build_cells,
    cluster_bootstrap_scores,
    config_hash,
    format_search_params,
    lhs_search_params,
    load_trace_from_summary,
    make_config_entries,
    make_ga_jobs,
    make_random_jobs,
    make_short_calibration_config_entries,
    make_stage1_config_entries,
    make_stage3_config_entries,
    make_stage_ga_config,
    normalize_search_params,
    normalized_curves,
    recommended_ga_config,
    rs_primary_for_cells,
    rs_scores_for_cells,
    run_stage,
    score_matrices_by_budget,
    score_matrix_from_summaries,
    seed_entropy_for_cell,
    select_short_calibration_winner,
    select_stage3_winner,
    spearman_rank_correlation,
    target_audio_filename,
    write_json_atomic,
    write_npz_atomic,
)
from lib.ga_search import GAConfig, GASearch
from lib.param_space import ParamSpace
from lib.synth import Synth


def make_audible_target_audio(active_ops: tuple[int, ...]) -> np.ndarray:
    space = ParamSpace.for_operators(make_base_preset(), active_ops)
    genome = np.zeros(12 * len(active_ops), dtype=np.float64)
    block = np.array(
        [
            0.90, 0.80, 0.70, 0.60,
            0.99, 0.95, 0.90, 0.00,
            0.80,
            1.0 / 31.0,
            0.00,
            0.50,
        ]
    )
    for index in range(len(active_ops)):
        genome[12 * index : 12 * (index + 1)] = block
    preset = space.decode(genome)
    synth = Synth()
    synth.load_preset(preset)
    audio = np.ascontiguousarray(synth.render(), dtype=np.float32)
    if float(np.max(np.abs(audio))) < 1e-3:
        raise RuntimeError("test target audio is silent")
    return audio


def make_tiny_suite_dir(root: Path) -> Path:
    suite_dir = root / "tiny_suite"
    audio_dir = suite_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for test_idx, active_ops in enumerate(((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3))):
        audio = make_audible_target_audio(active_ops)
        np.save(
            audio_dir / target_audio_filename(test_idx, 0),
            audio,
        )
    return suite_dir


def make_tiny_params(**overrides) -> dict:
    values = {**anchor_search_params(), "mu": 6, "lam": 4}
    values.update(overrides)
    return normalize_search_params(values)


def make_synthetic_ga_summary(
    digest: str | None,
    test_idx: int,
    target_idx: int,
    normalized: float,
    *,
    rep_idx: int = 0,
    budget: int = 4000,
    n_evaluations: int | None = None,
    params: dict | None = None,
) -> dict:
    return {
        "run_id": f"ga__{digest}__test{test_idx + 1:02d}__target{target_idx:02d}__rep{rep_idx}",
        "kind": "ga",
        "suite_name": "tune",
        "suite_dir": "tmp",
        "runs_dir": "tmp",
        "audio_path": "tmp/audio.npy",
        "active_ops": [0],
        "n_genes": 12,
        "test_idx": test_idx,
        "target_idx": target_idx,
        "rep_idx": rep_idx,
        "seed_entropy": [1, test_idx, target_idx, rep_idx],
        "budget_target": budget,
        "n_evaluations": int(n_evaluations or budget),
        "best_at_budget": float(normalized * 3.0),
        "best_fitness": float(normalized * 3.0),
        "silence_loss": 3.0,
        "normalized_best_at_budget": float(normalized),
        "normalized_best_final": float(normalized),
        "search_params": params or anchor_search_params(),
        "config_hash": digest,
        "config_label": format_search_params(params or anchor_search_params()),
        "origin": "explicit",
        "ga_config": None,
        "history": None,
        "device": "cpu",
        "loss_spec": MRSTFTLossSpec().to_dict(),
        "wall_time_seconds": 0.1,
        "completed_at_utc": "2026-01-01T00:00:00+00:00",
    }


class SearchParamIdentityTests(unittest.TestCase):
    def test_normalize_rejects_n_gen_and_invalid_values(self):
        with self.assertRaises(ValueError):
            normalize_search_params({**anchor_search_params(), "n_gen": 5})
        with self.assertRaises(ValueError):
            normalize_search_params({**anchor_search_params(), "lam": 51})
        with self.assertRaises(ValueError):
            normalize_search_params(
                {**anchor_search_params(), "sbx_gene_probability": 1.5}
            )
        with self.assertRaises(ValueError):
            normalize_search_params(
                {**anchor_search_params(), "block_inheritance_probability": 0.5}
            )
        with self.assertRaises(ValueError):
            normalize_search_params({"mu": 100})
        normalized = normalize_search_params(
            {"mu": "100", "lam": 100, "tournament_size": 2,
             "sbx_eta": 2, "mutation_eta": 20}
        )
        self.assertEqual(normalized["sbx_gene_probability"], 0.5)
        self.assertIsInstance(normalized["mu"], int)
        self.assertIsInstance(normalized["sbx_eta"], float)

    def test_anchor_matches_current_default_config(self):
        default = GAConfig()
        anchor = anchor_search_params()
        self.assertEqual(anchor, {
            "mu": default.mu,
            "lam": default.lam,
            "tournament_size": default.tournament_size,
            "sbx_gene_probability": default.sbx_gene_probability,
            "sbx_eta": default.sbx_eta,
            "mutation_eta": default.mutation_eta,
        })

    def test_hash_and_key_are_independent_of_mapping_order(self):
        params = anchor_search_params()
        reordered = dict(reversed(list(params.items())))
        self.assertEqual(config_hash(params), config_hash(reordered))
        self.assertEqual(
            format_search_params(params), "mu100_lam50_ts4_g0.5_sbx2_mut5"
        )


class ShortCalibrationTests(unittest.TestCase):
    def test_short_grid_contains_anchor_and_fixed_settings(self):
        entries = make_short_calibration_config_entries()
        self.assertEqual(len(entries), 18)
        self.assertEqual(entries[0]["origin"], "anchor")
        anchor = anchor_search_params()
        self.assertEqual(entries[0]["config_hash"], config_hash(anchor))
        self.assertEqual(
            sum(entry["origin"] == "anchor" for entry in entries), 1
        )
        seen = set()
        for entry in entries:
            params = entry["search_params"]
            self.assertEqual(params["mu"], 100)
            self.assertEqual(params["lam"], 50)
            self.assertEqual(params["tournament_size"], 4)
            triple = (
                params["sbx_gene_probability"],
                params["sbx_eta"],
                params["mutation_eta"],
            )
            seen.add(triple)
        self.assertEqual(len(seen), 18)
        self.assertEqual(
            seen,
            {
                (probability, sbx_eta, mutation_eta)
                for probability in (0.5, 1.0)
                for sbx_eta in (1.0, 2.0, 5.0)
                for mutation_eta in (5.0, 10.0, 20.0)
            },
        )

    def test_short_winner_retains_anchor_without_clear_challenger(self):
        anchor_hash = "anchor-hash"
        challenger_hash = "challenger-hash"
        entries = [
            {"config_hash": anchor_hash, "primary": 0.2},
            {"config_hash": challenger_hash, "primary": 0.3},
        ]
        result = select_short_calibration_winner(
            entries, {"paired_differences_vs_reference": {}}, anchor_hash=anchor_hash
        )
        self.assertEqual(result["selected_config_hash"], anchor_hash)
        self.assertFalse(result["challenger_clearly_better"])

        challenger_leader = [
            {"config_hash": challenger_hash, "primary": 0.1},
            {"config_hash": anchor_hash, "primary": 0.2},
        ]
        overlapping = {
            "paired_differences_vs_reference": {
                challenger_hash: {"ci_low": -0.05, "ci_high": 0.01}
            }
        }
        result = select_short_calibration_winner(
            challenger_leader, overlapping, anchor_hash=anchor_hash
        )
        self.assertEqual(result["selected_config_hash"], anchor_hash)
        self.assertFalse(result["challenger_clearly_better"])

        clearly_better = {
            "paired_differences_vs_reference": {
                challenger_hash: {"ci_low": -0.08, "ci_high": -0.01}
            }
        }
        result = select_short_calibration_winner(
            challenger_leader, clearly_better, anchor_hash=anchor_hash
        )
        self.assertEqual(result["selected_config_hash"], challenger_hash)
        self.assertTrue(result["challenger_clearly_better"])

        with self.assertRaises(ValueError):
            select_short_calibration_winner(
                [{"config_hash": challenger_hash, "primary": 0.1}],
                clearly_better,
                anchor_hash=anchor_hash,
            )


class BudgetTests(unittest.TestCase):
    def test_stage_config_reaches_exact_budget(self):
        for budget in (4000, 8000, 20100):
            for params in (
                anchor_search_params(),
                {**anchor_search_params(), "mu": 50, "lam": 200},
                {**anchor_search_params(), "mu": 200, "lam": 400},
                {**anchor_search_params(), "mu": 50, "lam": 50},
            ):
                config, n_evaluations = make_stage_ga_config(params, budget)
                self.assertEqual(
                    n_evaluations, config.mu + config.n_gen * config.lam
                )
                self.assertGreaterEqual(n_evaluations, budget)
                self.assertLess(n_evaluations - budget, config.lam)
                for n_genes in (12, 24, 36, 48):
                    config.validate(n_genes)

    def test_anchor_at_reference_budget_equals_default_ga_config(self):
        config, n_evaluations = make_stage_ga_config(
            anchor_search_params(), REFERENCE_BUDGET
        )
        self.assertEqual(config, GAConfig())
        self.assertEqual(n_evaluations, 20_100)

    def test_best_at_budget_is_one_indexed_evaluation_count(self):
        trace = np.array([5.0, 3.0, 3.0, 2.0])
        self.assertEqual(best_at_budget(trace, 1), 5.0)
        self.assertEqual(best_at_budget(trace, 2), 3.0)
        self.assertEqual(best_at_budget(trace, 3), 3.0)
        self.assertEqual(best_at_budget(trace, 4), 2.0)
        for bad_budget in (0, -1, 5, True, 1.5):
            with self.assertRaises(ValueError):
                best_at_budget(trace, bad_budget)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            best_at_budget(np.array([]), 1)
        with self.assertRaises(ValueError):
            best_at_budget(np.zeros((2, 2)), 1)


class ConfigurationSamplingTests(unittest.TestCase):
    def test_lhs_is_deterministic_valid_unique_and_balanced(self):
        first = lhs_search_params(1234, LEAN_GRIDS, 15)
        second = lhs_search_params(1234, LEAN_GRIDS, 15)
        other = lhs_search_params(1235, LEAN_GRIDS, 15)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        keys = {tuple(sorted(item.items())) for item in first}
        self.assertEqual(len(keys), 15)
        anchor_key = tuple(sorted(anchor_search_params().items()))
        self.assertNotIn(anchor_key, keys)
        for item in first:
            for n_genes in (12, 24, 36, 48):
                make_stage_ga_config(item, 4000)
            self.assertEqual(item["sbx_gene_probability"], 0.5)
        for name in (
            "lam",
            "tournament_size",
            "sbx_eta",
            "mutation_eta",
        ):
            levels = LEAN_GRIDS[name]
            counts = {level: 0 for level in levels}
            for item in first:
                counts[item[name]] += 1
            self.assertEqual(sum(counts.values()), 15)
            self.assertTrue(
                all(count >= 3 for count in counts.values()),
                f"unbalanced LHS coverage for {name}: {counts}",
            )
        mu_counts = {level: 0 for level in LEAN_GRIDS["mu"]}
        for item in first:
            mu_counts[item["mu"]] += 1
        self.assertEqual(mu_counts, {50: 5, 100: 5, 200: 5})

    def test_lhs_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            lhs_search_params(0, LEAN_GRIDS, 0)
        with self.assertRaises(ValueError):
            lhs_search_params(0, {**LEAN_GRIDS, "mu": ()}, 5)
        with self.assertRaises(ValueError):
            lhs_search_params(0, {k: v for k, v in LEAN_GRIDS.items() if k != "lam"}, 5)

    def test_stage1_config_entries(self):
        entries = make_stage1_config_entries(99)
        self.assertEqual(len(entries), 16)
        self.assertEqual(
            [entry["origin"] for entry in entries],
            ["lhs"] * STAGE1_LHS_SAMPLES + ["anchor"],
        )
        self.assertEqual(len({e["config_hash"] for e in entries}), 16)
        self.assertEqual(
            entries[-1]["search_params"], anchor_search_params()
        )

    def test_stage3_config_entries_deduplicates_anchor(self):
        anchor = anchor_search_params()
        other = normalize_search_params(
            {**anchor, "mutation_eta": 20.0}
        )
        entries, anchor_hash = make_stage3_config_entries([anchor, other])
        self.assertEqual(anchor_hash, config_hash(anchor))
        self.assertEqual(len(entries), 2)
        self.assertEqual(
            [entry["origin"] for entry in entries],
            ["stage2_promoted", "stage2_promoted"],
        )
        entries2, _ = make_stage3_config_entries([other])
        self.assertEqual(
            [entry["origin"] for entry in entries2],
            ["stage2_promoted", "anchor"],
        )
        self.assertEqual(entries2[-1]["search_params"], anchor)

    def test_make_config_entries_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            make_config_entries([anchor_search_params(), anchor_search_params()])
        with self.assertRaises(ValueError):
            make_config_entries([anchor_search_params()], ["a", "b"])


class CellTests(unittest.TestCase):
    def test_cell_construction_counts_and_paths(self):
        tune_stage1 = build_cells(
            7, "results/tune", STAGE1_TARGET_INDICES, STAGE1_REP_INDICES,
            suite_name="tune",
        )
        self.assertEqual(len(tune_stage1), 4 * len(STAGE1_TARGET_INDICES))
        tune_stage2 = build_cells(
            7, "results/tune", STAGE2_TARGET_INDICES, STAGE2_REP_INDICES,
            suite_name="tune",
        )
        self.assertEqual(len(tune_stage2), 4 * len(STAGE2_TARGET_INDICES))
        holdout_stage3 = build_cells(
            7, "results/holdout", STAGE3_TARGET_INDICES, STAGE3_REP_INDICES,
            suite_name="holdout",
        )
        self.assertEqual(len(holdout_stage3), 4 * len(STAGE3_TARGET_INDICES))
        first = tune_stage1[0]
        self.assertEqual(first.test_idx, 0)
        self.assertEqual(first.target_idx, STAGE1_TARGET_INDICES[0])
        self.assertEqual(first.rep_idx, STAGE1_REP_INDICES[0])
        self.assertEqual(first.seed_entropy, (7, 0, STAGE1_TARGET_INDICES[0], STAGE1_REP_INDICES[0]))
        self.assertEqual(
            first.audio_path(), Path("results/tune/audio/test_01_target_00.npy")
        )
        self.assertEqual(
            holdout_stage3[0].seed_entropy[3], STAGE3_REP_INDICES[0]
        )
        self.assertEqual(holdout_stage3[0].seed_entropy[3], 2)

    def test_cells_reject_bad_indices(self):
        with self.assertRaises(ValueError):
            build_cells(0, "tmp", (), (0,))
        with self.assertRaises(ValueError):
            build_cells(0, "tmp", (0, 0), (0,))
        with self.assertRaises(ValueError):
            build_cells(0, "tmp", (0,), (0, 0))
        with self.assertRaises(ValueError):
            seed_entropy_for_cell(-1, 0, 0, 0)
        with self.assertRaises(ValueError):
            target_audio_filename(4, 0)
        with self.assertRaises(ValueError):
            target_audio_filename(0, -1)


class TracePrefixInvarianceTests(unittest.TestCase):
    def test_gasearch_trace_prefix_is_invariant_to_n_gen(self):
        def objective(genome: np.ndarray) -> float:
            return float(np.sum((genome - 0.25) ** 2))

        def run_with_n_gen(n_gen: int):
            config = GAConfig(mu=6, lam=4, n_gen=n_gen)
            traces = []

            def wrapped(genome: np.ndarray) -> float:
                value = objective(genome)
                traces.append(value)
                return value

            result = GASearch(
                wrapped, 24, config, np.random.default_rng(314)
            ).run()
            fitness = np.asarray(traces, dtype=np.float64)
            best = np.minimum.accumulate(fitness)
            return result, fitness, best

        short_result, _, short_best = run_with_n_gen(3)
        long_result, _, long_best = run_with_n_gen(8)
        self.assertEqual(len(short_best), short_result.n_evaluations)
        self.assertGreater(len(long_best), len(short_best))
        np.testing.assert_array_equal(long_best[: len(short_best)], short_best)
        self.assertEqual(
            best_at_budget(long_best, short_result.n_evaluations),
            short_result.best_fitness,
        )
        self.assertEqual(
            best_at_budget(long_best, 6),
            short_result.history[0].archive_best,
        )


class AggregationAndBootstrapTests(unittest.TestCase):
    def build_two_config_summaries(self):
        summaries = []
        # Config A: per test values 0.10,0.20,0.30,0.40 (two targets each)
        a_values = [0.10, 0.20, 0.30, 0.40]
        b_values = [0.20, 0.40, 0.60, 0.80]
        params_a = anchor_search_params()
        params_b = normalize_search_params({**params_a, "mutation_eta": 20.0})
        hash_a = config_hash(params_a)
        hash_b = config_hash(params_b)
        for test_idx in range(N_TESTS):
            for target_idx in (0, 1):
                summaries.append(
                    make_synthetic_ga_summary(
                        hash_a, test_idx, target_idx, a_values[test_idx],
                        params=params_a,
                    )
                )
                summaries.append(
                    make_synthetic_ga_summary(
                        hash_b, test_idx, target_idx, b_values[test_idx],
                        params=params_b,
                    )
                )
        return summaries, hash_a, hash_b

    def test_aggregate_equal_weights_tests_and_targets(self):
        summaries, hash_a, hash_b = self.build_two_config_summaries()
        scores = aggregate_ga_scores(summaries)
        self.assertEqual(set(scores), {hash_a, hash_b})
        self.assertAlmostEqual(scores[hash_a]["primary"], 0.25)
        self.assertAlmostEqual(scores[hash_b]["primary"], 0.50)
        self.assertAlmostEqual(scores[hash_a]["median_cells"], 0.25)
        self.assertAlmostEqual(scores[hash_a]["worst_test_mean"], 0.40)
        self.assertEqual(scores[hash_a]["n_runs"], 8)
        self.assertEqual(scores[hash_a]["n_targets"], 8)
        self.assertEqual(scores[hash_a]["per_test"]["1"]["mean"], 0.10)
        self.assertEqual(scores[hash_a]["per_test"]["4"]["mean"], 0.40)
        # Equal-weight test mean differs from global mean when targets differ;
        # here all tests have equal target counts so they coincide.
        all_values = [0.10] * 2 + [0.20] * 2 + [0.30] * 2 + [0.40] * 2
        self.assertAlmostEqual(
            scores[hash_a]["mean_cells"], float(np.mean(all_values))
        )

    def test_aggregate_rejects_unpaired_or_mixed_inputs(self):
        summaries, hash_a, hash_b = self.build_two_config_summaries()
        with self.assertRaises(ValueError):
            aggregate_ga_scores(summaries[:-1])
        mixed = [dict(item) for item in summaries]
        mixed[0]["budget_target"] = 8000
        with self.assertRaises(ValueError):
            aggregate_ga_scores(mixed)
        bad = [dict(item) for item in summaries]
        bad[0]["kind"] = "random"
        with self.assertRaises(ValueError):
            aggregate_ga_scores(bad)

    def test_score_matrix_shape_and_bootstrap(self):
        summaries, hash_a, hash_b = self.build_two_config_summaries()
        hashes, matrix = score_matrix_from_summaries(summaries)
        self.assertEqual(hashes, sorted([hash_a, hash_b]))
        self.assertEqual(matrix.shape, (2, N_TESTS, 2))
        row_a = matrix[hashes.index(hash_a)]
        np.testing.assert_allclose(row_a[:, 0], [0.10, 0.20, 0.30, 0.40])

        first = cluster_bootstrap_scores(
            matrix, hashes, n_bootstrap=500, seed=7, reference_key=hash_a
        )
        second = cluster_bootstrap_scores(
            matrix, hashes, n_bootstrap=500, seed=7, reference_key=hash_a
        )
        self.assertEqual(first, second)
        for digest in hashes:
            entry = first["configs"][digest]
            self.assertLessEqual(entry["ci_low"], entry["observed"])
            self.assertGreaterEqual(entry["ci_high"], entry["observed"])
        diff = first["paired_differences_vs_reference"][hash_b]
        self.assertAlmostEqual(diff["difference_observed"], 0.25)
        self.assertLessEqual(diff["ci_low"], diff["ci_high"])
        self.assertEqual(
            first["paired_differences_vs_reference"][hash_a]["difference_observed"],
            0.0,
        )

        constant = np.ones((2, N_TESTS, 3))
        degenerate = cluster_bootstrap_scores(
            constant, ["a", "b"], n_bootstrap=100, seed=1
        )
        for digest in ("a", "b"):
            self.assertEqual(degenerate["configs"][digest]["ci_low"], 1.0)
            self.assertEqual(degenerate["configs"][digest]["ci_high"], 1.0)

        with self.assertRaises(ValueError):
            cluster_bootstrap_scores(matrix, hashes, n_bootstrap=10, seed=1, reference_key="missing")
        with self.assertRaises(ValueError):
            cluster_bootstrap_scores(matrix[:1], hashes, n_bootstrap=10, seed=1)
        with self.assertRaises(ValueError):
            cluster_bootstrap_scores(matrix, hashes, n_bootstrap=0, seed=1)

    def test_rank_statistics(self):
        np.testing.assert_array_equal(
            average_ranks([10.0, 20.0, 20.0, 30.0]),
            [1.0, 2.5, 2.5, 4.0],
        )
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]), 1.0
        )
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]), -1.0
        )
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4], [1, 2, 2, 4]),
            0.9486832980505138,
        )
        self.assertTrue(
            math.isnan(spearman_rank_correlation([1, 1, 1], [1, 2, 3]))
        )
        with self.assertRaises(ValueError):
            spearman_rank_correlation([1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            spearman_rank_correlation([1], [1])


class CurveAndRsTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = Path(tempfile.mkdtemp(prefix="ga-calib-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tempdir, ignore_errors=True))

    def write_run(self, runs_dir: Path, run_id: str, fitness, silence_loss=2.0):
        runs_dir.mkdir(parents=True, exist_ok=True)
        fitness_arr = np.asarray(fitness, dtype=np.float64)
        best = np.minimum.accumulate(fitness_arr)
        write_npz_atomic(
            runs_dir / f"{run_id}_trace.npz",
            fitness=fitness_arr,
            best_so_far=best,
        )
        return {
            "run_id": run_id,
            "kind": "random",
            "suite_name": "tune",
            "suite_dir": str(self.tempdir / "suite"),
            "runs_dir": str(runs_dir),
            "audio_path": "unused.npy",
            "test_idx": 0,
            "target_idx": 0,
            "rep_idx": 0,
            "seed_entropy": [1, 0, 0, 0],
            "budget_target": len(fitness_arr),
            "n_evaluations": len(fitness_arr),
            "best_at_budget": float(best[-1]),
            "best_fitness": float(best[-1]),
            "silence_loss": float(silence_loss),
            "normalized_best_at_budget": float(best[-1] / silence_loss),
            "normalized_best_final": float(best[-1] / silence_loss),
            "config_hash": None,
            "config_label": "uniform_random",
            "search_params": None,
            "origin": "random_baseline",
        }

    def test_normalized_curves_reads_exact_budgets(self):
        runs_dir = self.tempdir / "runs"
        summary_a = self.write_run(runs_dir, "ga__a__t", [8.0, 6.0, 4.0, 2.0], silence_loss=2.0)
        summary_a.update({"kind": "ga", "config_hash": "a"})
        summary_b = self.write_run(runs_dir, "ga__b__t", [10.0, 5.0, 1.0, 1.0], silence_loss=2.0)
        summary_b.update({"kind": "ga", "config_hash": "b"})
        curves = normalized_curves([summary_a, summary_b], [1, 2, 4])
        self.assertEqual(curves["a"], [4.0, 3.0, 1.0])
        self.assertEqual(curves["b"], [5.0, 2.5, 0.5])
        combined = normalized_curves(
            [summary_a, summary_b], [1, 2, 4], key_fn=lambda item: "all"
        )
        self.assertEqual(combined["all"], [4.5, 2.75, 0.75])
        with self.assertRaises(ValueError):
            normalized_curves([summary_a], [5])

    def test_score_matrices_by_budget_for_ga_and_random_arms(self):
        runs_dir = self.tempdir / "multi_runs"
        summaries = []
        for test_idx in range(N_TESTS):
            for target_idx in (0, 1):
                gain = 0.1 * test_idx + 0.05 * target_idx
                # GA arm: fitness 6 -> 4 -> 2 over 4 evals; silence_loss 2.
                ga_fitness = np.array([6.0, 4.0, 2.0, 2.0]) - gain
                ga_id = f"ga__a__t{test_idx}_g{target_idx}"
                write_npz_atomic(
                    runs_dir / f"{ga_id}_trace.npz",
                    fitness=ga_fitness,
                    best_so_far=np.minimum.accumulate(ga_fitness),
                )
                summaries.append({
                    **make_synthetic_ga_summary(
                        "a", test_idx, target_idx, float(ga_fitness[-1] / 2.0)
                    ),
                    "run_id": ga_id,
                    "runs_dir": str(runs_dir),
                    "best_at_budget": float(ga_fitness[-1]),
                    "best_fitness": float(ga_fitness[-1]),
                    "n_evaluations": 4,
                    "budget_target": 4,
                    "silence_loss": 2.0,
                    "normalized_best_at_budget": float(ga_fitness[-1] / 2.0),
                })
                rs_fitness = np.array([10.0, 8.0, 7.0, 7.0]) - gain
                rs_id = f"random__t{test_idx}_g{target_idx}"
                write_npz_atomic(
                    runs_dir / f"{rs_id}_trace.npz",
                    fitness=rs_fitness,
                    best_so_far=np.minimum.accumulate(rs_fitness),
                )
                summaries.append({
                    **make_synthetic_ga_summary(
                        None, test_idx, target_idx, float(rs_fitness[-1] / 2.0)
                    ),
                    "kind": "random",
                    "config_hash": None,
                    "search_params": None,
                    "run_id": rs_id,
                    "runs_dir": str(runs_dir),
                    "best_at_budget": float(rs_fitness[-1]),
                    "best_fitness": float(rs_fitness[-1]),
                    "n_evaluations": 4,
                    "budget_target": 4,
                    "silence_loss": 2.0,
                    "normalized_best_at_budget": float(rs_fitness[-1] / 2.0),
                })
        result = score_matrices_by_budget(summaries, [2, 4])
        self.assertEqual(set(result), {2, 4})
        for budget in (2, 4):
            arms, matrix = result[budget]
            self.assertEqual(arms, ["a", "random"])
            self.assertEqual(matrix.shape, (2, N_TESTS, 2))
        # Budget 2: GA best is 4-gain, normalized by 2; target (0,0): 4/2=2.
        arms2, matrix2 = result[2]
        self.assertAlmostEqual(matrix2[arms2.index("a"), 0, 0], 2.0)
        # Budget 4: GA best is 2-gain -> target (0,0): 2/2 = 1.0.
        arms4, matrix4 = result[4]
        self.assertAlmostEqual(matrix4[arms4.index("a"), 0, 0], 1.0)
        # Random target (3,1), gain=0.35: fitness 7-0.35=6.65 / 2 = 3.325.
        self.assertAlmostEqual(
            matrix4[arms4.index("random"), 3, 1], (7.0 - 0.35) / 2.0
        )
        with self.assertRaises(ValueError):
            score_matrices_by_budget(summaries, [5])
        with self.assertRaises(ValueError):
            score_matrices_by_budget(summaries, [2, 2])
        with self.assertRaises(ValueError):
            score_matrices_by_budget(summaries[:-1], [2])

    def test_rs_scores_for_matching_cells_and_budget(self):
        runs_dir = self.tempdir / "rs"
        rs_summaries = []
        for test_idx in range(N_TESTS):
            for target_idx in (0, 1):
                run_id = f"random__test{test_idx + 1:02d}__target{target_idx:02d}__rep0"
                fitness = [10.0, 6.0, 2.0, 1.0]
                summary = self.write_run(runs_dir, run_id, fitness, silence_loss=2.0)
                summary.update({
                    "suite_dir": str(self.tempdir / "suite"),
                    "test_idx": test_idx,
                    "target_idx": target_idx,
                    "rep_idx": 0,
                })
                rs_summaries.append(summary)
        scores = rs_scores_for_cells(
            rs_summaries,
            budget=2,
            suite_dir=self.tempdir / "suite",
            target_indices_per_test=(0, 1),
            rep_indices=(0,),
        )
        self.assertIsNotNone(scores)
        self.assertEqual(len(scores), 8)
        for value in scores.values():
            self.assertAlmostEqual(value, 6.0 / 2.0)
        primary = rs_primary_for_cells(
            scores, target_indices_per_test=(0, 1), rep_indices=(0,)
        )
        self.assertAlmostEqual(primary, 3.0)
        missing = rs_scores_for_cells(
            rs_summaries,
            budget=2,
            suite_dir=self.tempdir / "suite",
            target_indices_per_test=(0, 1, 2),
            rep_indices=(0,),
        )
        self.assertIsNone(missing)
        too_large_budget = rs_scores_for_cells(
            rs_summaries,
            budget=5,
            suite_dir=self.tempdir / "suite",
            target_indices_per_test=(0, 1),
            rep_indices=(0,),
        )
        self.assertIsNone(too_large_budget)


class WinnerSelectionTests(unittest.TestCase):
    def entry(self, digest: str, primary: float, params: dict | None = None):
        return {
            "config_hash": digest,
            "primary": primary,
            "search_params": params or anchor_search_params(),
            "config_label": digest,
        }

    def test_clear_leader_is_selected(self):
        ranked = [self.entry("a", 0.2), self.entry("b", 0.3)]
        bootstrap = {
            "paired_differences_vs_reference": {
                "a": {"difference_observed": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "b": {"difference_observed": 0.1, "ci_low": 0.05, "ci_high": 0.15},
            }
        }
        result = select_stage3_winner(
            ranked, bootstrap, {"a": 0.4, "b": 0.3}, anchor_hash="anchor"
        )
        self.assertEqual(result["selected_config_hash"], "a")
        self.assertFalse(result["tie_break_applied"])
        self.assertFalse(result["default_anchor_outperforms_finalists"])

    def test_overlapping_ci_uses_stage2_primary_tie_break(self):
        ranked = [self.entry("a", 0.2), self.entry("b", 0.21)]
        bootstrap = {
            "paired_differences_vs_reference": {
                "a": {"difference_observed": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "b": {"difference_observed": 0.01, "ci_low": -0.02, "ci_high": 0.04},
            }
        }
        result = select_stage3_winner(
            ranked, bootstrap, {"a": 0.5, "b": 0.4}, anchor_hash="anchor"
        )
        self.assertEqual(result["selected_config_hash"], "b")
        self.assertTrue(result["tie_break_applied"])

    def test_overlapping_ci_without_better_stage2_keeps_leader(self):
        ranked = [self.entry("a", 0.2), self.entry("b", 0.21)]
        bootstrap = {
            "paired_differences_vs_reference": {
                "a": {"difference_observed": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "b": {"difference_observed": 0.01, "ci_low": -0.02, "ci_high": 0.04},
            }
        }
        result = select_stage3_winner(
            ranked, bootstrap, {"a": 0.3, "b": 0.4}, anchor_hash="anchor"
        )
        self.assertEqual(result["selected_config_hash"], "a")
        self.assertFalse(result["tie_break_applied"])
        empty_stage2 = select_stage3_winner(
            ranked, bootstrap, {}, anchor_hash="anchor"
        )
        self.assertEqual(empty_stage2["selected_config_hash"], "a")

    def test_flags_anchor_when_anchor_beats_all_tuned(self):
        anchor_params = anchor_search_params()
        ranked = [
            self.entry("a", 0.30),
            self.entry("anchor", 0.25, anchor_params),
        ]
        bootstrap = {
            "paired_differences_vs_reference": {
                "a": {"difference_observed": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "anchor": {"difference_observed": -0.05, "ci_low": -0.08, "ci_high": -0.01},
            }
        }
        result = select_stage3_winner(
            ranked, bootstrap, {"a": 0.3}, anchor_hash="anchor"
        )
        self.assertTrue(result["default_anchor_outperforms_finalists"])
        self.assertEqual(result["selected_config_hash"], "a")

    def test_recommended_ga_config_and_budget(self):
        anchor = recommended_ga_config(anchor_search_params())
        self.assertEqual(anchor["ga_config"], asdict(GAConfig()))
        self.assertEqual(anchor["n_evaluations"], 20_100)
        custom = recommended_ga_config(
            {**anchor_search_params(), "mu": 50, "lam": 200}
        )
        self.assertEqual(custom["n_gen"], 100)
        self.assertEqual(custom["n_evaluations"], 50 + 100 * 200)
        finalized = GAConfig(**custom["ga_config"])
        for n_genes in (12, 24, 36, 48):
            finalized.validate(n_genes)
        with self.assertRaises(ValueError):
            recommended_ga_config({**anchor_search_params(), "lam": 25})


class StageExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = Path(tempfile.mkdtemp(prefix="ga-stage-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tempdir, ignore_errors=True))
        self.suite_dir = make_tiny_suite_dir(self.tempdir)
        self.active_ops_by_test = {
            0: [0],
            1: [0, 1],
            2: [0, 1, 2],
            3: [0, 1, 2, 3],
        }

    def tiny_cells(self, reps=(0,), target_idx=0) -> list[EvalCell]:
        cells = []
        for rep in reps:
            cells.append(
                EvalCell(
                    suite_name="tiny",
                    suite_dir=str(self.suite_dir),
                    test_idx=0,
                    target_idx=target_idx,
                    rep_idx=rep,
                    seed_entropy=seed_entropy_for_cell(42, 0, target_idx, rep),
                )
            )
        return cells

    def test_job_count_and_budget_overshoot(self):
        cells = self.tiny_cells()
        params = make_tiny_params()  # mu=6, lam=4
        jobs = make_ga_jobs(
            cells, [params], 17, self.active_ops_by_test,
            self.tempdir / "runs_check",
        )
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        self.assertEqual(job["budget_target"], 17)
        config, expected = make_stage_ga_config(params, 17)
        self.assertEqual(expected, 18)
        self.assertTrue(job["run_id"].startswith(f"ga__{job['config_hash']}__"))
        self.assertEqual(job["audio_path"], str(self.suite_dir / "audio" / "test_01_target_00.npy"))

    def test_workers_one_and_two_produce_identical_traces(self):
        params = make_tiny_params()  # mu=6, lam=4, budget 18 -> n_gen=3 exact
        cells = self.tiny_cells(reps=(0, 1))
        jobs_seq = make_ga_jobs(
            cells, [params], 18, self.active_ops_by_test,
            self.tempdir / "runs_seq", origins=["anchor"],
        )
        jobs_par = make_ga_jobs(
            cells, [params], 18, self.active_ops_by_test,
            self.tempdir / "runs_par", origins=["anchor"],
        )
        loss_spec = MRSTFTLossSpec()
        seq_summaries = run_stage(
            jobs_seq, workers=1, device="cpu", loss_spec=loss_spec
        )
        par_summaries = run_stage(
            jobs_par, workers=2, device="cpu", loss_spec=loss_spec
        )
        self.assertEqual(len(seq_summaries), 2)
        self.assertEqual(len(par_summaries), 2)
        for seq, par in zip(seq_summaries, par_summaries):
            self.assertEqual(seq["run_id"], par["run_id"])
            self.assertEqual(seq["n_evaluations"], 18)
            self.assertEqual(par["n_evaluations"], 18)
            self.assertEqual(seq["best_fitness"], par["best_fitness"])
            self.assertEqual(
                seq["normalized_best_at_budget"],
                par["normalized_best_at_budget"],
            )
            self.assertEqual(seq["seed_entropy"], par["seed_entropy"])
            seq_fit, seq_best = load_trace_from_summary(seq)
            par_fit, par_best = load_trace_from_summary(par)
            np.testing.assert_array_equal(seq_fit, par_fit)
            np.testing.assert_array_equal(seq_best, par_best)

    def test_resume_reuses_valid_runs_and_reruns_corrupt(self):
        params = make_tiny_params(mu=4, lam=4)  # budget 12 -> n_gen=2
        cells = self.tiny_cells(reps=(0, 1))
        runs_dir = self.tempdir / "runs_resume"
        jobs = make_ga_jobs(
            cells, [params], 12, self.active_ops_by_test, runs_dir
        )
        loss_spec = MRSTFTLossSpec()
        first = run_stage(jobs, workers=1, device="cpu", loss_spec=loss_spec)
        self.assertEqual(len(first), 2)
        first_json = runs_dir / f"{first[0]['run_id']}.json"
        second_json = runs_dir / f"{first[1]['run_id']}.json"
        mtime_first = first_json.stat().st_mtime_ns
        mtime_second = second_json.stat().st_mtime_ns
        time.sleep(0.01)

        with self.assertRaises(FileExistsError):
            run_stage(jobs, workers=1, device="cpu", loss_spec=loss_spec)

        resumed = run_stage(
            jobs, workers=1, device="cpu", loss_spec=loss_spec, resume=True
        )
        self.assertEqual(resumed, first)
        self.assertEqual(first_json.stat().st_mtime_ns, mtime_first)
        self.assertEqual(second_json.stat().st_mtime_ns, mtime_second)

        # Corrupt the second summary: resume should re-run only that job.
        second_json.write_text("{not valid json", encoding="utf-8")
        resumed_after_corrupt = run_stage(
            jobs, workers=1, device="cpu", loss_spec=loss_spec, resume=True
        )
        self.assertEqual(
            [item["best_fitness"] for item in resumed_after_corrupt],
            [item["best_fitness"] for item in first],
        )
        self.assertEqual(first_json.stat().st_mtime_ns, mtime_first)
        self.assertGreater(second_json.stat().st_mtime_ns, mtime_second)

    def test_random_baseline_jobs_are_deterministic_and_logged(self):
        cells = self.tiny_cells(reps=(0,))
        runs_dir = self.tempdir / "runs_random"
        jobs = make_random_jobs(
            cells, 6, self.active_ops_by_test, runs_dir
        )
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["kind"], "random")
        self.assertTrue(jobs[0]["run_id"].startswith("random__tiny__"))
        summaries = run_stage(
            jobs, workers=1, device="cpu", loss_spec=MRSTFTLossSpec()
        )
        summary = summaries[0]
        self.assertEqual(summary["n_evaluations"], 6)
        self.assertIsNone(summary["config_hash"])
        fitness, best = load_trace_from_summary(summary)
        self.assertEqual(len(fitness), 6)
        self.assertEqual(float(best[-1]), summary["best_fitness"])
        # Verify uniform genomes against the recorded cell seed stream.
        rng = np.random.default_rng(np.random.SeedSequence(jobs[0]["seed_entropy"]))
        expected_first = rng.random(12)
        self.assertEqual(expected_first.shape, (12,))
        # Logged first fitness must equal direct evaluator score of first draw.
        from lib.evaluator import TargetEvaluator

        audio = np.load(jobs[0]["audio_path"], allow_pickle=False)
        evaluator = TargetEvaluator((0,), audio)
        self.assertAlmostEqual(fitness[0], evaluator(expected_first), places=6)


class CliParsingTests(unittest.TestCase):
    def test_cli_parser_defaults_and_subcommands(self):
        from exp.calibrate_ga import parse_args

        args = parse_args(["stage1", "--out-dir", "tmp_out"])
        self.assertEqual(args.command, "stage1")
        self.assertEqual(args.device, "mps")
        self.assertEqual(args.workers, 8)
        self.assertEqual(args.master_seed, 20261226)
        self.assertEqual(args.n_bootstrap, 10_000)
        self.assertFalse(args.resume)

        args2 = parse_args([
            "stage3", "--out-dir", "tmp_out", "--device", "cpu",
            "--workers", "2", "--resume", "--configs-json", "c.json",
            "--n-bootstrap", "50", "--bootstrap-seed", "3",
        ])
        self.assertEqual(args2.device, "cpu")
        self.assertEqual(args2.workers, 2)
        self.assertTrue(args2.resume)
        self.assertEqual(args2.configs_json, Path("c.json"))
        self.assertEqual(args2.n_bootstrap, 50)
        self.assertEqual(args2.bootstrap_seed, 3)

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["unknown-command", "--out-dir", "x"])

    def test_budget_check_parser_defaults_and_overrides(self):
        from exp.calibrate_ga import parse_args

        args = parse_args([
            "budget-check", "--out-dir", "tmp", "--source-report", "report.json",
        ])
        self.assertEqual(args.max_budget, BUDGET_CHECK_MAX_BUDGET)
        self.assertEqual(args.checkpoints, BUDGET_CHECK_CHECKPOINTS)
        self.assertEqual(args.target_indices, BUDGET_CHECK_TARGET_INDICES)
        self.assertEqual(args.rep_index, BUDGET_CHECK_REP_INDEX)
        self.assertEqual(args.n_bootstrap, 10_000)

        custom = parse_args([
            "budget-check", "--out-dir", "tmp", "--source-report", "report.json",
            "--max-budget", "500", "--checkpoints", "100,250,500",
            "--target-indices", "0,1", "--rep-index", "4",
            "--n-bootstrap", "25", "--bootstrap-seed", "9", "--resume",
        ])
        self.assertEqual(custom.max_budget, 500)
        self.assertEqual(custom.checkpoints, (100, 250, 500))
        self.assertEqual(custom.target_indices, (0, 1))
        self.assertEqual(custom.rep_index, 4)
        self.assertEqual(custom.n_bootstrap, 25)
        self.assertEqual(custom.bootstrap_seed, 9)
        self.assertTrue(custom.resume)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args([
                    "budget-check", "--out-dir", "tmp",
                    "--source-report", "report.json",
                    "--checkpoints", "100,abc",
                ])


class CliHelperTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = Path(tempfile.mkdtemp(prefix="ga-cli-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tempdir, ignore_errors=True))

    def make_args(self, out_dir: Path, **overrides):
        from exp.calibrate_ga import parse_args

        argv = ["stage1", "--out-dir", str(out_dir), "--device", "cpu"]
        for key, value in overrides.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    argv.append(flag)
            else:
                argv.extend([flag, str(value)])
        return parse_args(argv)

    def make_fake_suite(self, name: str):
        suite_dir = self.tempdir / name
        suite_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"generator_config": {"config_version": "test"}}
        write_json_atomic(suite_dir / "manifest.json", manifest)
        return suite_dir, manifest

    def test_ensure_manifest_creates_and_detects_mismatches(self):
        from exp.calibrate_ga import ensure_manifest

        out_dir = self.tempdir / "campaign"
        tune_dir, tune_manifest = self.make_fake_suite("tune")
        holdout_dir, holdout_manifest = self.make_fake_suite("holdout")
        args = self.make_args(out_dir, master_seed=123)
        loss_spec = MRSTFTLossSpec()
        manifest = ensure_manifest(
            args, out_dir, tune_dir, holdout_dir,
            tune_manifest, holdout_manifest, loss_spec,
        )
        self.assertEqual(manifest["master_seed"], 123)
        self.assertEqual(manifest["device"], "cpu")
        self.assertEqual(
            manifest["reserved_non_main_target_seeds"], [300, 666, 700, 999]
        )
        again = ensure_manifest(
            args, out_dir, tune_dir, holdout_dir,
            tune_manifest, holdout_manifest, loss_spec,
        )
        self.assertEqual(again["created_at_utc"], manifest["created_at_utc"])

        other_args = self.make_args(out_dir, master_seed=124)
        with self.assertRaises(ValueError):
            ensure_manifest(
                other_args, out_dir, tune_dir, holdout_dir,
                tune_manifest, holdout_manifest, loss_spec,
            )
        other_device_args = self.make_args(out_dir, device="mps")
        with self.assertRaises(ValueError):
            ensure_manifest(
                other_device_args, out_dir, tune_dir, holdout_dir,
                tune_manifest, holdout_manifest, loss_spec,
            )
        different_loss = MRSTFTLossSpec(w_sc=0.5)
        with self.assertRaises(ValueError):
            ensure_manifest(
                args, out_dir, tune_dir, holdout_dir,
                tune_manifest, holdout_manifest, different_loss,
            )

        nonempty = self.tempdir / "nonempty"
        nonempty.mkdir()
        (nonempty / "file.txt").write_text("data", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            ensure_manifest(
                self.make_args(nonempty), nonempty, tune_dir, holdout_dir,
                tune_manifest, holdout_manifest, loss_spec,
            )

    def test_stage_dir_resume_checks_artifacts(self):
        from exp.calibrate_ga import _prepare_stage_dir

        stage_dir = self.tempdir / "stage"
        artifacts = {"configs.json": {"configs": [1]}, "cells.json": {"cells": []}}
        _prepare_stage_dir(stage_dir, artifacts, resume=False)
        self.assertTrue((stage_dir / "configs.json").is_file())
        with self.assertRaises(FileExistsError):
            _prepare_stage_dir(stage_dir, artifacts, resume=False)
        _prepare_stage_dir(stage_dir, artifacts, resume=True)
        with self.assertRaises(ValueError):
            _prepare_stage_dir(
                stage_dir,
                {"configs.json": {"configs": [2]}, "cells.json": {"cells": []}},
                resume=True,
            )
        (stage_dir / "configs.json").unlink()
        with self.assertRaises(ValueError):
            _prepare_stage_dir(stage_dir, artifacts, resume=True)

    def test_configs_json_parses_supported_shapes(self):
        from exp.calibrate_ga import _extract_config_entries_from_json

        anchor = anchor_search_params()
        other = {**anchor, "mutation_eta": 20.0}
        list_path = self.tempdir / "list.json"
        write_json_atomic(list_path, [anchor, other])
        entries = _extract_config_entries_from_json(list_path)
        self.assertEqual(len(entries), 2)
        self.assertEqual(
            {entry["search_params"]["mutation_eta"] for entry in entries},
            {20.0, 5.0},
        )
        self.assertEqual(entries[0]["origin"], "explicit")

        promoted_path = self.tempdir / "promoted.json"
        write_json_atomic(
            promoted_path,
            {
                "promoted_configs": [
                    {
                        "config_hash": "x",
                        "search_params": other,
                        "origin": "stage1_promoted",
                    }
                ]
            },
        )
        entries2 = _extract_config_entries_from_json(promoted_path)
        self.assertEqual(len(entries2), 1)
        self.assertEqual(entries2[0]["origin"], "stage1_promoted")
        self.assertEqual(
            entries2[0]["search_params"]["mutation_eta"],
            other["mutation_eta"],
        )

        empty_path = self.tempdir / "empty.json"
        write_json_atomic(empty_path, {"configs": []})
        with self.assertRaises(ValueError):
            _extract_config_entries_from_json(empty_path)
        bad_path = self.tempdir / "bad.json"
        write_json_atomic(bad_path, {"unrelated": [1]})
        with self.assertRaises(ValueError):
            _extract_config_entries_from_json(bad_path)

    def test_build_stage_summary_includes_rs_comparison_and_bootstrap(self):
        from exp.calibrate_ga import _build_stage_summary, parse_args

        args = parse_args([
            "stage1", "--out-dir", "tmp", "--device", "cpu",
            "--n-bootstrap", "50", "--bootstrap-seed", "3",
        ])
        anchor = anchor_search_params()
        other = normalize_search_params({**anchor, "mutation_eta": 20.0})
        entries = make_config_entries([anchor, other], ["anchor", "explicit"])
        cells = [
            EvalCell(
                suite_name="tune", suite_dir=str(self.tempdir / "tune"),
                test_idx=test_idx, target_idx=0, rep_idx=0,
                seed_entropy=(1, test_idx, 0, 0),
            )
            for test_idx in range(N_TESTS)
        ]
        runs_dir = self.tempdir / "runs"
        runs_dir.mkdir()
        ga_summaries = []
        rs_summaries = []
        for entry_index, entry in enumerate(entries):
            for cell in cells:
                value = (0.2 if entry_index == 0 else 0.4) + 0.01 * cell.test_idx
                fitness = np.array([value * 3.0] * 4, dtype=np.float64)
                run_id = f"ga_{entry['config_hash']}_{cell.test_idx}"
                write_npz_atomic(
                    runs_dir / f"{run_id}_trace.npz",
                    fitness=fitness,
                    best_so_far=np.minimum.accumulate(fitness),
                )
                ga_summaries.append(
                    {
                        **make_synthetic_ga_summary(
                            entry["config_hash"], cell.test_idx, 0, value,
                            params=entry["search_params"],
                        ),
                        "runs_dir": str(runs_dir),
                        "run_id": run_id,
                        "best_fitness": float(np.min(fitness)),
                        "n_evaluations": 4,
                        "budget_target": 4,
                        "silence_loss": 3.0,
                    }
                )
        for cell in cells:
            value = 0.5 + 0.01 * cell.test_idx
            fitness = np.array([value * 3.0] * 4, dtype=np.float64)
            run_id = f"rs_{cell.test_idx}"
            write_npz_atomic(
                runs_dir / f"{run_id}_trace.npz",
                fitness=fitness,
                best_so_far=np.minimum.accumulate(fitness),
            )
            rs_summaries.append(
                {
                    **make_synthetic_ga_summary(
                        None, cell.test_idx, 0, value, budget=4
                    ),
                    "kind": "random",
                    "config_hash": None,
                    "search_params": None,
                    "config_label": "uniform_random",
                    "suite_dir": str(self.tempdir / "tune"),
                    "runs_dir": str(runs_dir),
                    "run_id": run_id,
                    "n_evaluations": 4,
                    "budget_target": 4,
                    "silence_loss": 3.0,
                }
            )
        summary = _build_stage_summary(
            stage_name="stage_1",
            entries=entries,
            cells=cells,
            summaries=ga_summaries,
            budget=4,
            rs_summaries=rs_summaries,
            rs_suite_dir=self.tempdir / "tune",
            rs_target_indices=(0,),
            rs_rep_indices=(0,),
            args=args,
            loss_spec=MRSTFTLossSpec(),
        )
        self.assertEqual(summary["n_configs"], 2)
        self.assertEqual(summary["n_cells"], 4)
        self.assertEqual(summary["n_runs"], 8)
        self.assertEqual(summary["leader_hash"], entries[0]["config_hash"])
        self.assertEqual(
            summary["configs"][0]["config_hash"], entries[0]["config_hash"]
        )
        self.assertTrue(summary["rs_comparison"]["available"])
        self.assertEqual(summary["rs_comparison"]["n_cells"], 4)
        self.assertAlmostEqual(summary["rs_comparison"]["rs_primary"], 0.515)
        self.assertIn(
            entries[0]["config_hash"],
            summary["rs_comparison"]["rs_ratio_by_config"],
        )
        self.assertEqual(summary["bootstrap"]["n_bootstrap"], 50)
        self.assertEqual(summary["bootstrap"]["seed"], 3)
        self.assertIn("paired_diff_vs_leader", summary["configs"][0])
        self.assertEqual(summary["loss_spec"], MRSTFTLossSpec().to_dict())


if __name__ == "__main__":
    unittest.main()
