"""Unit tests for raw-MRSTFT experiment analysis and reporting."""

from __future__ import annotations

from dataclasses import asdict
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr

import numpy as np

from lib.evaluator import MRSTFTLossSpec, validate_trace_arrays
from lib.experiment import (
    CANONICAL_ACTIVE_OPS,
    DEFAULT_CURVE_BUDGETS,
    N_RUNS_EXPECTED,
    REP_INDICES,
    METHODS,
    build_campaign_identity,
    build_main_jobs,
    ensure_manifest,
    load_main_target_suite,
    write_json_atomic,
    write_npz_atomic,
    write_wav_atomic,
    file_sha256,
)
from lib.experiment_analysis import (
    analyze_campaign,
    assemble_value_arrays,
    build_analysis_report,
    build_curves,
    build_per_target_rows,
    build_per_test_rows,
    crn_pair_check,
    reconstruct_jobs_from_manifest,
    target_cluster_bootstrap,
    write_analysis_artifacts,
)
from lib.ga_calibration import load_trace_from_summary
from lib.ga_search import GAConfig
from lib.random_search import RandomSearchConfig
from lib.target_quality import RenderSpec

from tests.experiment_fixtures import make_target_suite


def make_synthetic_summaries_and_traces(
    ga_values: np.ndarray,
    rs_values: np.ndarray,
    *,
    run_master_seed: int = 777,
    trace_length: int | None = None,
):
    """Build 320 summaries/traces with matching CRN first-mu segments."""
    ga = np.asarray(ga_values, dtype=np.float64)
    rs = np.asarray(rs_values, dtype=np.float64)
    assert ga.shape == rs.shape and ga.ndim == 3
    n_tests, n_targets, n_reps = ga.shape
    mu = 2
    budget = int(trace_length if trace_length is not None else 4)
    if budget <= mu:
        raise ValueError("trace_length must exceed mu")
    ga_config = asdict(GAConfig(mu=mu, lam=2, n_gen=1))
    rs_config = asdict(RandomSearchConfig(n_evaluations=mu + 2))
    summaries = []
    traces = {}
    for kind, values in (("ga", ga), ("random", rs)):
        for t in range(n_tests):
            for j in range(n_targets):
                for r_idx, rep_idx in enumerate(REP_INDICES[:n_reps]):
                    final = float(values[t, j, r_idx])
                    run_id = (
                        f"{kind}__test{t + 1:02d}__target{j:02d}__rep{rep_idx}"
                    )
                    init = 50.0 + 0.1 * t + 0.01 * j + 0.001 * rep_idx
                    fitness = np.full(budget, final, dtype=np.float64)
                    fitness[:mu] = init
                    best_so_far = np.minimum.accumulate(fitness)
                    traces[run_id] = (fitness, best_so_far)
                    summaries.append(
                        {
                            "run_id": run_id,
                            "kind": kind,
                            "test_idx": t,
                            "test_number": t + 1,
                            "target_idx": j,
                            "rep_idx": rep_idx,
                            "active_ops": list(CANONICAL_ACTIVE_OPS[t]),
                            "n_genes": 12 * len(CANONICAL_ACTIVE_OPS[t]),
                            "seed_entropy": [run_master_seed, t, j, rep_idx],
                            "n_evaluations": budget,
                            "budget": budget,
                            "best_fitness": final,
                            "first_best_evaluation": mu + 1,
                            "verification_abs_diff": 0.0,
                            "wall_time_seconds": 0.1,
                            "ga_config": ga_config if kind == "ga" else None,
                            "rs_config": rs_config if kind == "random" else None,
                            "device": "cpu",
                            "loss_spec": MRSTFTLossSpec().to_dict(),
                            "render_spec": asdict(RenderSpec.from_synth()),
                            "base_preset_sha256": "x" * 64,
                            "audio_sha256": "y" * 64,
                            "job_spec_sha256": f"job-{kind}-{t}-{j}-{rep_idx}",
                            "trace_sha256": "z" * 64,
                        }
                    )
    return summaries, traces


def synthetic_values(offset: float = 0.0):
    t = np.arange(4, dtype=np.float64)[:, None, None]
    j = np.arange(8, dtype=np.float64)[None, :, None]
    r = np.arange(5, dtype=np.float64)[None, None, :]
    ga = 2.0 + 0.5 * t + 0.1 * j + 0.01 * r
    rs = ga + offset
    return ga, rs


class BootstrapAndAssemblyTests(unittest.TestCase):
    def test_assemble_value_arrays_and_errors(self):
        ga, rs = synthetic_values(offset=0.5)
        summaries, _ = make_synthetic_summaries_and_traces(ga, rs)
        values = assemble_value_arrays(summaries)
        self.assertEqual(set(values), {"ga", "random"})
        self.assertEqual(values["ga"].shape, (4, 8, 5))
        np.testing.assert_allclose(values["ga"], ga)
        np.testing.assert_allclose(values["random"], rs)

        with self.assertRaises(ValueError):
            assemble_value_arrays(summaries[:-1])
        with self.assertRaises(ValueError):
            assemble_value_arrays([*summaries, summaries[0]])
        bad = [dict(summaries[0], best_fitness=float("nan")), *summaries[1:]]
        with self.assertRaises(ValueError):
            assemble_value_arrays(bad)

    def test_bootstrap_null_effect_and_slope(self):
        base = np.arange(8, dtype=np.float64)[None, :, None]
        seed_noise = np.arange(5, dtype=np.float64)[None, None, :] * 0.1
        test_shift = np.arange(4, dtype=np.float64)[:, None, None] * 0.2
        ga = 3.0 + base + seed_noise + test_shift
        # Identical methods: paired difference is exactly zero.
        null = target_cluster_bootstrap(
            ga, ga.copy(), n_bootstrap=300, seed=5
        )
        self.assertEqual(null["n_bootstrap"], 300)
        self.assertEqual(null["seed"], 5)
        for t in range(1, 5):
            diff = null["per_test"][str(t)]["difference"]
            self.assertEqual(diff["estimate"], 0.0)
            self.assertEqual(diff["ci_low"], 0.0)
            self.assertEqual(diff["ci_high"], 0.0)
        self.assertAlmostEqual(
            null["trends"]["ga_slope_per_operator"]["estimate"], 0.2, places=10
        )
        self.assertAlmostEqual(
            null["trends"]["difference_slope_per_operator"]["estimate"],
            0.0,
            places=10,
        )

        # Constant raw MRSTFT shift.
        rs = ga + 0.5
        result = target_cluster_bootstrap(
            ga, rs, n_bootstrap=300, seed=5
        )
        for t in range(1, 5):
            diff = result["per_test"][str(t)]["difference"]
            self.assertAlmostEqual(diff["estimate"], -0.5, places=10)
            self.assertAlmostEqual(diff["ci_low"], -0.5, places=10)
            self.assertAlmostEqual(diff["ci_high"], -0.5, places=10)
        self.assertAlmostEqual(
            result["trends"]["difference_slope_per_operator"]["estimate"],
            0.0,
            places=10,
        )
        # Deterministic given seed.
        again = target_cluster_bootstrap(ga, rs, n_bootstrap=300, seed=5)
        self.assertEqual(result, again)

        # Gap that grows with test number (constant GA across tests).
        ga_flat_tests = np.broadcast_to(base + seed_noise, (4, 8, 5)).copy()
        penalty = np.array([0.1, 0.2, 0.3, 0.4])[:, None, None]
        rs_sloped = ga_flat_tests + penalty
        sloped = target_cluster_bootstrap(
            ga_flat_tests, rs_sloped, n_bootstrap=250, seed=9
        )
        self.assertAlmostEqual(
            sloped["trends"]["ga_slope_per_operator"]["estimate"], 0.0
        )
        self.assertAlmostEqual(
            sloped["trends"]["difference_slope_per_operator"]["estimate"],
            -0.1,
            places=10,
        )
        self.assertAlmostEqual(
            sloped["trends"]["difference_slope_per_operator"]["ci_low"],
            -0.1,
            places=10,
        )

    def test_bootstrap_rep_averaging_and_pairing_remove_seed_noise(self):
        # Large target-level differences and large seed noise, but a constant
        # paired GA-RS advantage on every cell.
        target_levels = np.arange(1, 41, dtype=np.float64).reshape(4, 10)[:, :8]
        target_levels = target_levels[:, :, None]
        seed_noise = np.array([10.0, -10.0, 10.0, -10.0, 0.0])[None, None, :]
        ga = target_levels + seed_noise
        rs = ga + 0.5
        result = target_cluster_bootstrap(ga, rs, n_bootstrap=300, seed=1)
        for t in range(1, 5):
            diff = result["per_test"][str(t)]["difference"]
            # Seed averaging per target makes each target's mean GA-RS = -0.5,
            # so the paired target-cluster CI collapses to [-0.5, -0.5].
            self.assertAlmostEqual(diff["estimate"], -0.5, places=10)
            self.assertAlmostEqual(diff["ci_low"], -0.5, places=10)
            self.assertAlmostEqual(diff["ci_high"], -0.5, places=10)
            # Absolute GA mean CI is wide because target levels differ.
            ga_ci = result["per_test"][str(t)]["ga_mean"]
            self.assertGreater(ga_ci["ci_high"] - ga_ci["ci_low"], 0.0)

    def test_bootstrap_validation(self):
        ga = np.ones((4, 8, 5))
        with self.assertRaises(ValueError):
            target_cluster_bootstrap(ga, ga[:, :, :4], n_bootstrap=10)
        with self.assertRaises(ValueError):
            target_cluster_bootstrap(ga, ga, n_bootstrap=0)
        with self.assertRaises(ValueError):
            target_cluster_bootstrap(ga, ga, n_bootstrap=10, seed=True)
        bad = ga.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            target_cluster_bootstrap(bad, ga, n_bootstrap=10)
        one_test = target_cluster_bootstrap(
            ga[:1], ga[:1], n_bootstrap=10, seed=0
        )
        self.assertEqual(one_test["trends"], {})

    def test_crn_pair_check_and_failures(self):
        ga, rs = synthetic_values(offset=0.5)
        summaries, traces = make_synthetic_summaries_and_traces(
            ga, rs, trace_length=6
        )
        result = crn_pair_check(summaries, traces, mu=2)
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["n_cells"], 160)
        self.assertEqual(result["max_abs_diff"], 0.0)

        # Perturb one shared-initial fitness value on one random run.
        broken = {k: (v[0].copy(), v[1].copy()) for k, v in traces.items()}
        rs_id = next(s["run_id"] for s in summaries if s["kind"] == "random")
        broken[rs_id][0][1] += 1e-3
        with self.assertRaises(RuntimeError):
            crn_pair_check(summaries, broken, mu=2)

        with self.assertRaises(ValueError):
            crn_pair_check(summaries[:-1], traces, mu=2)
        mismatched = [dict(s) for s in summaries]
        for summary in mismatched:
            if summary["run_id"] == rs_id:
                summary["seed_entropy"] = [1, 2, 3, 4]
        with self.assertRaises(ValueError):
            crn_pair_check(mismatched, traces, mu=2)


class TableAndCurveTests(unittest.TestCase):
    def test_per_target_and_per_test_rows(self):
        ga = np.full((4, 8, 5), 2.0)
        rs = np.full((4, 8, 5), 2.5)
        # Test 1: GA lower on all targets; test 2: half targets GA lower.
        rs[1, :4] = 1.5
        values = {"ga": ga, "random": rs}
        target_rows = build_per_target_rows(values)
        self.assertEqual(len(target_rows), 32)
        first = target_rows[0]
        self.assertEqual(first["test_number"], 1)
        self.assertEqual(first["target_idx"], 0)
        self.assertEqual(first["ga_mean"], 2.0)
        self.assertEqual(first["rs_mean"], 2.5)
        self.assertEqual(first["difference_ga_minus_rs"], -0.5)
        self.assertEqual(first["ga_std"], 0.0)

        bootstrap = target_cluster_bootstrap(
            ga, rs, n_bootstrap=50, seed=3
        )
        test_rows = build_per_test_rows(values, bootstrap["per_test"])
        self.assertEqual(len(test_rows), 4)
        row1 = test_rows[0]
        self.assertEqual(row1["test_number"], 1)
        self.assertEqual(row1["ga"]["mean"], 2.0)
        self.assertEqual(row1["rs"]["mean"], 2.5)
        self.assertEqual(row1["difference_ga_minus_rs"]["estimate"], -0.5)
        self.assertEqual(row1["targets_ga_lower"], 8)
        self.assertEqual(row1["paired_run_wins_ga"], 40)
        self.assertEqual(
            row1["difference_ga_minus_rs"]["mean_of_per_target_differences"],
            -0.5,
        )
        row2 = test_rows[1]
        self.assertEqual(row2["targets_ga_lower"], 4)
        self.assertEqual(row2["targets_rs_lower"], 4)
        self.assertEqual(row2["paired_run_wins_ga"], 20)
        self.assertEqual(row2["paired_run_wins_rs"], 20)

    def test_build_curves(self):
        ga, rs = synthetic_values(offset=0.5)
        summaries, traces = make_synthetic_summaries_and_traces(
            ga, rs, trace_length=6
        )
        # Replace best_so_far with exact linear ramps to verify means/medians.
        for summary in summaries:
            t = summary["test_idx"]
            kind = summary["kind"]
            fid = summary["run_id"]
            fitness = traces[fid][0]
            ramp = np.linspace(10.0 + t + (0.0 if kind == "ga" else 1.0), 1.0, 6)
            # Keep first two entries equal across methods only if needed; this
            # test does not call crn_pair_check.
            traces_on = (fitness, ramp)
            traces[fid] = traces_on
        curves = build_curves(summaries, traces, budgets=(1, 3, 6))
        self.assertEqual(curves["trace_length"], 6)
        self.assertEqual(len(curves["checkpoints"]), 4 * 2 * 3)
        arrays = curves["arrays"]
        self.assertEqual(arrays["test01_ga_mean"].shape, (6,))
        self.assertEqual(arrays["test04_random_median"].shape, (6,))
        np.testing.assert_allclose(
            arrays["test01_ga_mean"], np.linspace(10.0, 1.0, 6)
        )
        checkpoint = next(
            c
            for c in curves["checkpoints"]
            if c["test_number"] == 1 and c["kind"] == "ga" and c["budget"] == 3
        )
        self.assertAlmostEqual(checkpoint["mean_best_mrstft"], np.linspace(10, 1, 6)[2])
        self.assertEqual(checkpoint["n_runs"], 40)
        with self.assertRaises(ValueError):
            build_curves(summaries, traces, budgets=(1, 1))
        with self.assertRaises(ValueError):
            build_curves(summaries, traces, budgets=(1, 7))
        filtered = [s for s in summaries if not (s["test_idx"] == 3 and s["kind"] == "random")]
        with self.assertRaises(ValueError):
            build_curves(filtered, traces, budgets=(1, 6))


class ReportAndCampaignTests(unittest.TestCase):
    def test_build_report_write_artifacts_and_no_extra_metrics(self):
        ga, rs = synthetic_values(offset=0.5)
        summaries, traces = make_synthetic_summaries_and_traces(
            ga, rs, trace_length=6
        )
        report, curves_arrays = build_analysis_report(
            summaries,
            traces,
            n_bootstrap=100,
            bootstrap_seed=5,
            curve_budgets=(1, 2, 6),
        )
        self.assertEqual(report["n_runs"], 320)
        self.assertEqual(report["total_evaluations"], 320 * 6)
        self.assertEqual(report["metric"].split(";")[0], "raw MRSTFT distance (auraloss MultiResolutionSTFTLoss)")
        self.assertEqual(report["bootstrap"]["n_bootstrap"], 100)
        self.assertEqual(report["bootstrap"]["seed"], 5)
        self.assertTrue(report["crn_pair_check"]["all_passed"])
        self.assertEqual(len(report["per_test"]), 4)
        self.assertEqual(len(report["per_target"]), 32)
        self.assertIn("difference_slope_per_operator", report["trends"])
        for row in report["per_test"]:
            self.assertEqual(row["difference_ga_minus_rs"]["estimate"], -0.5)
            self.assertEqual(row["targets_ga_lower"], 8)
        # Raw-MRSTFT-only guard: no normalized/AUC/pass-rate fields.
        serialized = json.dumps(report, sort_keys=True)
        for forbidden in ("normalized", "auc", "pass_rate", "threshold"):
            self.assertNotIn(forbidden, serialized.lower())

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_analysis_artifacts(
                out_dir, report, curves_arrays, summaries=summaries
            )
            self.assertTrue((out_dir / "main_report.json").is_file())
            with (out_dir / "main_report.json").open("r", encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), report)
            with (out_dir / "runs.csv").open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 320)
            self.assertIn("best_fitness", rows[0])
            with (out_dir / "per_target.csv").open("r", encoding="utf-8") as handle:
                target_rows = list(csv.DictReader(handle))
            self.assertEqual(len(target_rows), 32)
            with (out_dir / "per_test.csv").open("r", encoding="utf-8") as handle:
                test_rows = list(csv.DictReader(handle))
            self.assertEqual(len(test_rows), 4)
            self.assertAlmostEqual(
                float(test_rows[0]["difference_ga_minus_rs"]), -0.5
            )
            with (out_dir / "curves_checkpoints.csv").open(
                "r", encoding="utf-8"
            ) as handle:
                checkpoints = list(csv.DictReader(handle))
            self.assertEqual(len(checkpoints), 4 * 2 * 3)
            with np.load(out_dir / "curves.npz", allow_pickle=False) as data:
                self.assertIn("test01_ga_mean", data.files)
                self.assertEqual(data["evaluations"].shape, (6,))

    def test_fabricated_campaign_reconstruct_and_analyze(self):
        tempdir = Path(tempfile.mkdtemp(prefix="analysis-campaign-test-"))
        self.addCleanup(lambda: shutil.rmtree(tempdir, ignore_errors=True))
        suite_dir = make_target_suite(tempdir, name="analysis_suite", variant=0)
        suite_info = load_main_target_suite(suite_dir)
        out_dir = (tempdir / "campaign").resolve()
        loss_spec = MRSTFTLossSpec()
        identity = build_campaign_identity(
            suite_info,
            run_master_seed=4321,
            device="cpu",
            loss_spec=loss_spec,
            ga_config=GAConfig(),
        )
        ensure_manifest(out_dir, identity)
        jobs = build_main_jobs(
            suite_info,
            run_master_seed=4321,
            device="cpu",
            loss_spec=loss_spec,
            ga_config=GAConfig(),
            runs_dir=out_dir / "runs",
        )
        write_json_atomic(out_dir / "jobs.json", {"jobs": jobs})
        runs_dir = out_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        ga_config = asdict(GAConfig())
        rs_config = asdict(RandomSearchConfig(n_evaluations=20_100))
        mu = 100
        for job in jobs:
            run_id = job["run_id"]
            t = job["test_idx"]
            j = job["target_idx"]
            rep = job["rep_idx"]
            init = 50.0 + 0.1 * t + 0.01 * j + 0.001 * rep
            if job["kind"] == "ga":
                final = 1.0 + 0.1 * t + 0.02 * j + 0.001 * rep
            else:
                final = 1.5 + 0.15 * t + 0.03 * j + 0.002 * rep
            fitness = np.full(20_100, final, dtype=np.float64)
            fitness[:mu] = init
            best = np.minimum.accumulate(fitness)
            trace_path = runs_dir / f"{run_id}_trace.npz"
            best_path = runs_dir / f"{run_id}_best.npz"
            wav_path = runs_dir / f"{run_id}_best.wav"
            write_npz_atomic(trace_path, fitness=fitness, best_so_far=best)
            write_npz_atomic(
                best_path,
                best_genome=np.zeros(job["n_genes"], dtype=np.float64),
                best_genome_quantized=np.zeros(job["n_genes"], dtype=np.float32),
                best_preset_array=np.zeros(145, dtype=np.float32),
                best_audio=np.zeros(10, dtype=np.float32),
            )
            write_wav_atomic(wav_path, np.zeros(10, dtype=np.float32), 44100)
            summary = {
                "run_id": run_id,
                "kind": job["kind"],
                "suite_name": "main",
                "suite_dir": str(suite_info.suite_dir),
                "audio_path": str(job["audio_path"]),
                "runs_dir": str(runs_dir),
                "test_idx": t,
                "test_number": t + 1,
                "target_idx": j,
                "rep_idx": rep,
                "seed_entropy": job["seed_entropy"],
                "active_ops": job["active_ops"],
                "n_genes": job["n_genes"],
                "budget": 20_100,
                "budget_target": 20_100,
                "n_evaluations": 20_100,
                "best_fitness": float(final),
                "best_at_budget": float(final),
                "first_best_evaluation": mu + 1,
                "verification_abs_diff": 0.0,
                "wall_time_seconds": 0.0,
                "ga_config": ga_config if job["kind"] == "ga" else None,
                "rs_config": rs_config if job["kind"] == "random" else None,
                "device": job["device"],
                "loss_spec": job["loss_spec"],
                "render_spec": job["render_spec"],
                "base_preset_sha256": job["base_preset_sha256"],
                "audio_sha256": job["audio_sha256"],
                "job_spec_sha256": job["job_spec_sha256"],
                "trace_sha256": file_sha256(trace_path),
                "best_npz_sha256": file_sha256(best_path),
                "best_wav_sha256": file_sha256(wav_path),
            }
            write_json_atomic(runs_dir / f"{run_id}.json", summary)

        manifest, rebuilt_info, rebuilt_jobs = reconstruct_jobs_from_manifest(
            out_dir
        )
        self.assertEqual(rebuilt_jobs, jobs)
        self.assertEqual(rebuilt_info.suite_dir, suite_info.suite_dir)

        report = analyze_campaign(
            out_dir,
            expected_jobs=jobs,
            n_bootstrap=100,
            bootstrap_seed=7,
        )
        self.assertEqual(report["n_runs"], N_RUNS_EXPECTED)
        self.assertEqual(report["bootstrap"]["seed"], 7)
        self.assertTrue(report["crn_pair_check"]["all_passed"])
        self.assertEqual(report["crn_pair_check"]["mu"], 100)
        self.assertEqual(report["crn_pair_check"]["max_abs_diff"], 0.0)
        for row in report["per_test"]:
            self.assertLess(row["difference_ga_minus_rs"]["estimate"], 0.0)
        self.assertTrue((out_dir / "main_report.json").is_file())
        self.assertTrue((out_dir / "runs.csv").is_file())

        # CLI analyze reruns cleanly with explicit bootstrap settings.
        from exp.run_experiment import main

        self.assertEqual(
            main(
                [
                    "analyze",
                    "--out-dir",
                    str(out_dir),
                    "--n-bootstrap",
                    "50",
                    "--bootstrap-seed",
                    "11",
                ]
            ),
            0,
        )
        with (out_dir / "main_report.json").open("r", encoding="utf-8") as handle:
            cli_report = json.load(handle)
        self.assertEqual(cli_report["bootstrap"]["n_bootstrap"], 50)
        self.assertEqual(cli_report["bootstrap"]["seed"], 11)
        with (out_dir / "manifest.json").open("r", encoding="utf-8") as handle:
            manifest_after = json.load(handle)
        self.assertEqual(manifest_after["analysis"]["bootstrap_seed"], 11)

        # Missing run makes analysis fail.
        missing_id = jobs[0]["run_id"]
        missing_summary = runs_dir / f"{missing_id}.json"
        missing_summary.unlink()
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["analyze", "--out-dir", str(out_dir)])
        self.assertEqual(code, 1)
        self.assertIn("missing completed run", err.getvalue())


if __name__ == "__main__":
    unittest.main()
