"""Unit tests for the main experiment runner, jobs, resume, and CLI."""

from __future__ import annotations

from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock
import wave

import numpy as np

from lib.base_preset import base_preset_hash, make_base_preset
from lib.evaluator import MRSTFTLossSpec, validate_trace_arrays
from lib.experiment import (
    CANONICAL_ACTIVE_OPS,
    DEFAULT_CURVE_BUDGETS,
    METHODS,
    N_RUNS_EXPECTED,
    REP_INDICES,
    SMOKE_GA_CONFIG,
    build_campaign_identity,
    build_main_jobs,
    build_smoke_jobs,
    candidate_structure_failures,
    check_cpu_device_loss_parity,
    check_loss_spec_matches_default,
    check_target_suite_disjointness,
    compute_job_spec_sha256,
    ensure_manifest,
    load_main_target_suite,
    load_verified_run,
    make_job,
    run_jobs,
    run_smoke_checks,
    target_suite_record,
    update_campaign_manifest,
    validate_job,
    verify_frozen_ga_config,
    verify_target_suite_record,
)
from lib.ga_search import GAConfig
from lib.random_search import RandomSearchConfig
from lib.target_gen import TargetGenConfig
from lib.target_quality import RenderSpec

from tests.experiment_fixtures import make_target_suite


def make_tiny_pair_jobs(suite_info, runs_dir, *, seed=7, mu=2, lam=2, n_gen=1):
    """One GA + one random job for test 0 target 0 rep 0 with a tiny budget."""
    config = GAConfig(mu=mu, lam=lam, n_gen=n_gen)
    budget = config.n_evaluations
    rs_config = RandomSearchConfig(n_evaluations=budget)
    loss_dict = MRSTFTLossSpec().to_dict()
    render_dict = asdict(RenderSpec.from_synth())
    base_sha = base_preset_hash(make_base_preset())
    ops = suite_info.active_ops_by_test[0]
    jobs = []
    for kind in METHODS:
        jobs.append(
            make_job(
                kind=kind,
                test_idx=0,
                target_idx=0,
                rep_idx=0,
                active_ops=ops,
                seed_entropy=(seed, 0, 0, 0),
                budget=budget,
                ga_config=asdict(config) if kind == "ga" else None,
                rs_config=asdict(rs_config) if kind == "random" else None,
                device="cpu",
                loss_spec=loss_dict,
                render_spec=render_dict,
                base_preset_sha256=base_sha,
                suite_name="test_tiny",
                suite_dir=suite_info.suite_dir,
                audio_path=suite_info.audio_paths[(0, 0)],
                audio_sha256=suite_info.audio_sha256[(0, 0)],
                target_genome=suite_info.target_genome(0, 0),
                target_native_key=suite_info.target_native_key(0, 0),
                target_silence_loss=suite_info.target_silence_loss(0, 0),
                runs_dir=runs_dir,
            )
        )
    return jobs


class DesignAndConfigTests(unittest.TestCase):
    def test_frozen_ga_config_and_design_constants(self):
        config = GAConfig()
        self.assertEqual(config.mu, 100)
        self.assertEqual(config.lam, 50)
        self.assertEqual(config.n_gen, 400)
        self.assertEqual(config.n_evaluations, 20_100)
        self.assertEqual(N_RUNS_EXPECTED, 320)
        self.assertEqual(N_RUNS_EXPECTED * config.n_evaluations, 6_432_000)
        with tempfile.TemporaryDirectory() as tmp:
            report = {
                "recommended_ga_config": {
                    "ga_config": asdict(config),
                    "n_evaluations": config.n_evaluations,
                }
            }
            report_path = Path(tmp) / "calibration_report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            check = verify_frozen_ga_config(report_path, config)
            self.assertTrue(check["passed"])
            self.assertEqual(check["n_evaluations"], 20_100)

            report["recommended_ga_config"]["ga_config"]["mu"] = 50
            bad_path = Path(tmp) / "bad_report.json"
            bad_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_frozen_ga_config(bad_path, config)

    def test_pilot_target_config_file_matches_code_defaults(self):
        config_path = (
            Path(__file__).resolve().parents[1]
            / "configs/target_gen_pilot_v1min.json"
        )
        loaded = TargetGenConfig.from_dict(
            json.loads(config_path.read_text(encoding="utf-8"))
        )
        self.assertEqual(loaded.config_version, "pilot-v1min")
        self.assertEqual(loaded, TargetGenConfig())
        self.assertEqual(loaded.active_sets, CANONICAL_ACTIVE_OPS)

    def test_cli_parsing_and_no_design_overrides(self):
        from exp.run_experiment import parse_args

        smoke = parse_args(["smoke", "--out-dir", "tmp_out"])
        self.assertEqual(smoke.command, "smoke")
        self.assertEqual(str(smoke.target_suite), "results/targets_main_seed20270401")
        self.assertEqual(smoke.run_master_seed, 20270402)
        self.assertEqual(smoke.device, "mps")
        self.assertEqual(smoke.workers, 8)
        self.assertFalse(hasattr(smoke, "resume"))

        run = parse_args([
            "run", "--out-dir", "tmp_out", "--device", "cpu",
            "--workers", "2", "--resume", "--progress-every", "4",
            "--reference-suite", "ref",
        ])
        self.assertEqual(run.command, "run")
        self.assertEqual(run.device, "cpu")
        self.assertEqual(run.workers, 2)
        self.assertTrue(run.resume)
        self.assertEqual(run.progress_every, 4)
        self.assertEqual(run.reference_suite, [Path("ref")])

        analyze = parse_args([
            "analyze", "--out-dir", "tmp_out",
            "--n-bootstrap", "500", "--bootstrap-seed", "9",
        ])
        self.assertEqual(analyze.command, "analyze")
        self.assertEqual(analyze.n_bootstrap, 500)
        self.assertEqual(analyze.bootstrap_seed, 9)

        for forbidden in (
            ["--budget", "100"],
            ["--n-gen", "1"],
            ["--target-indices", "0"],
            ["--rep-indices", "0"],
        ):
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["run", "--out-dir", "tmp_out", *forbidden])


class SuiteAndJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = Path(tempfile.mkdtemp(prefix="experiment-tests-"))
        cls.suite_dir = make_target_suite(cls.tempdir, name="main_suite", variant=0)
        cls.ref_dir = make_target_suite(cls.tempdir, name="ref_suite", seed=99, variant=1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tempdir, ignore_errors=True)

    def test_candidate_structure_checks(self):
        from lib.param_space import ParamSpace

        ops = (0, 1)
        space = ParamSpace.for_operators(make_base_preset(), ops)
        genome = np.full(space.n_params, 0.8, dtype=np.float64)
        preset = space.decode(genome)
        self.assertEqual(candidate_structure_failures(preset, space, ops), ())

        # Active operator may legally have output level zero in search.
        zero_genome = genome.copy()
        # op_output_level is the 9th of 12 fields for each operator.
        zero_genome[8] = 0.0
        zero_preset = space.decode(zero_genome)
        self.assertEqual(
            candidate_structure_failures(zero_preset, space, ops), ()
        )

        # Frozen categorical field change and inactive-operator output leak
        # must both be caught.
        bad_algorithm = preset.to_patch()
        bad_algorithm.algorithm = 1
        self.assertTrue(
            candidate_structure_failures(bad_algorithm.to_preset(), space, ops)
        )
        bad_inactive = preset.to_patch()
        bad_inactive.op[2].output_level = 40
        self.assertTrue(
            candidate_structure_failures(bad_inactive.to_preset(), space, ops)
        )

    def test_load_and_record_validation(self):
        info = load_main_target_suite(self.suite_dir, require_main_seed=True)
        self.assertEqual(info.target_master_seed, 42)
        self.assertEqual(
            info.active_ops_by_test,
            {0: (0,), 1: (0, 1), 2: (0, 1, 2), 3: (0, 1, 2, 3)},
        )
        self.assertEqual(info.n_params_by_test, {0: 12, 1: 24, 2: 36, 3: 48})
        self.assertEqual(len(info.audio_sha256), 32)
        self.assertEqual(info.generator_config_version, "main-v1")
        record = target_suite_record(info)
        verify_target_suite_record(info, record)
        bad = dict(record)
        bad["master_seed"] = 43
        with self.assertRaises(ValueError):
            verify_target_suite_record(info, bad)
        bad_audio = dict(record)
        bad_audio["audio_sha256"] = dict(record["audio_sha256"])
        bad_audio["audio_sha256"]["test01_target00"] = "0" * 64
        with self.assertRaises(ValueError):
            verify_target_suite_record(info, bad_audio)

    def test_reserved_target_seed_rejected(self):
        copy_dir = self.tempdir / "reserved_suite"
        if copy_dir.exists():
            shutil.rmtree(copy_dir)
        shutil.copytree(self.suite_dir, copy_dir)
        manifest_path = copy_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["master_seed"] = 300
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_main_target_suite(copy_dir, require_main_seed=True)
        info = load_main_target_suite(copy_dir, require_main_seed=False)
        self.assertEqual(info.target_master_seed, 300)
        shutil.rmtree(copy_dir)

    def test_pilot_generator_config_rejected_as_main_suite(self):
        copy_dir = self.tempdir / "pilot_config_suite"
        if copy_dir.exists():
            shutil.rmtree(copy_dir)
        shutil.copytree(self.suite_dir, copy_dir)
        manifest_path = copy_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["generator_config"]["config_version"] = "pilot-v1min"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_main_target_suite(copy_dir, require_main_seed=True)
        shutil.rmtree(copy_dir)

    def test_target_suite_disjointness(self):
        main_info = load_main_target_suite(self.suite_dir)
        result = check_target_suite_disjointness(main_info, [self.ref_dir])
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checked_reference_suites"]), 1)
        with self.assertRaises(ValueError):
            check_target_suite_disjointness(main_info, [self.suite_dir])

        # Overlap via native_key, then via audio file.
        overlap_dir = self.tempdir / "overlap_suite"
        if overlap_dir.exists():
            shutil.rmtree(overlap_dir)
        shutil.copytree(self.ref_dir, overlap_dir)
        ref_manifest_path = overlap_dir / "manifest.json"
        ref_manifest = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
        main_manifest = json.loads(
            (self.suite_dir / "manifest.json").read_text(encoding="utf-8")
        )
        main_key = main_manifest["tests"][0]["targets"][0]["native_key"]
        original_ref = json.loads(ref_manifest_path.read_text(encoding="utf-8"))
        ref_manifest["tests"][0]["targets"][0]["native_key"] = main_key
        ref_manifest_path.write_text(json.dumps(ref_manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            check_target_suite_disjointness(main_info, [overlap_dir])

        ref_manifest_path.write_text(json.dumps(original_ref), encoding="utf-8")
        shutil.copyfile(
            self.suite_dir / "audio/test_01_target_00.npy",
            overlap_dir / "audio/test_01_target_00.npy",
        )
        with self.assertRaises(ValueError):
            check_target_suite_disjointness(main_info, [overlap_dir])
        shutil.rmtree(overlap_dir)

    def test_build_main_jobs_exact_grid_and_crn(self):
        info = load_main_target_suite(self.suite_dir)
        runs_dir = self.tempdir / "jobs_check_runs"
        jobs = build_main_jobs(
            info,
            run_master_seed=20270201,
            device="cpu",
            runs_dir=runs_dir,
            loss_spec=MRSTFTLossSpec(),
            ga_config=GAConfig(),
        )
        self.assertEqual(len(jobs), 320)
        self.assertEqual(len({job["run_id"] for job in jobs}), 320)
        counts: dict[tuple[str, int], int] = {}
        by_cell: dict[tuple[int, int, int], dict[str, dict]] = {}
        for job in jobs:
            validate_job(job)
            self.assertEqual(job["budget"], 20_100)
            self.assertEqual(
                job["n_genes"], 12 * len(job["active_ops"])
            )
            self.assertEqual(
                job["seed_entropy"],
                [20270201, job["test_idx"], job["target_idx"], job["rep_idx"]],
            )
            key = (job["kind"], job["test_idx"])
            counts[key] = counts.get(key, 0) + 1
            by_cell.setdefault(
                (job["test_idx"], job["target_idx"], job["rep_idx"]), {}
            )[job["kind"]] = job
            if job["kind"] == "ga":
                self.assertEqual(job["ga_config"], asdict(GAConfig()))
                self.assertIsNone(job["rs_config"])
            else:
                self.assertEqual(
                    job["rs_config"],
                    asdict(RandomSearchConfig(n_evaluations=20_100)),
                )
                self.assertIsNone(job["ga_config"])
        for test_idx in range(4):
            for kind in METHODS:
                self.assertEqual(counts[(kind, test_idx)], 40)
        self.assertEqual(len(by_cell), 160)
        entropies = set()
        for (test_idx, target_idx, rep_idx), cell in by_cell.items():
            ga = cell["ga"]
            rs = cell["random"]
            self.assertEqual(ga["seed_entropy"], rs["seed_entropy"])
            self.assertEqual(ga["active_ops"], list(CANONICAL_ACTIVE_OPS[test_idx]))
            entropy = tuple(ga["seed_entropy"])
            self.assertNotIn(entropy, entropies)
            entropies.add(entropy)
        self.assertEqual(len(entropies), 160)
        # JSON round-trip keeps job specs valid.
        loaded = json.loads(json.dumps({"jobs": jobs}))["jobs"]
        self.assertEqual(loaded, jobs)
        for job in loaded[:4]:
            validate_job(job)
            self.assertEqual(
                job["job_spec_sha256"], compute_job_spec_sha256(job)
            )
        tampered = dict(jobs[0])
        tampered["audio_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            validate_job(tampered)

    def test_build_smoke_jobs(self):
        info = load_main_target_suite(self.suite_dir)
        jobs = build_smoke_jobs(
            info,
            run_master_seed=20270201,
            device="cpu",
            runs_dir=self.tempdir / "smoke_jobs_runs",
            loss_spec=MRSTFTLossSpec(),
        )
        self.assertEqual(len(jobs), 8)
        self.assertEqual(SMOKE_GA_CONFIG.n_evaluations, 12)
        for job in jobs:
            validate_job(job)
            self.assertEqual(job["budget"], 12)
            self.assertEqual(job["target_idx"], 0)
            self.assertEqual(job["rep_idx"], 0)
        by_test = {}
        for job in jobs:
            by_test.setdefault(job["test_idx"], {})[job["kind"]] = job
        for cell in by_test.values():
            self.assertEqual(
                cell["ga"]["seed_entropy"], cell["random"]["seed_entropy"]
            )


class RunJobsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = Path(tempfile.mkdtemp(prefix="experiment-run-tests-"))
        cls.suite_dir = make_target_suite(cls.tempdir, name="run_suite", variant=0)
        cls.suite_info = load_main_target_suite(cls.suite_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tempdir, ignore_errors=True)

    def test_run_jobs_tiny_pair_artifacts_and_crn(self):
        runs_dir = self.tempdir / "tiny_pair_runs"
        jobs = make_tiny_pair_jobs(self.suite_info, runs_dir, seed=7)
        summaries = run_jobs(
            jobs,
            workers=1,
            device="cpu",
            loss_spec=MRSTFTLossSpec(),
            resume=False,
        )
        self.assertEqual(len(summaries), 2)
        by_kind = {s["kind"]: s for s in summaries}
        self.assertEqual(set(by_kind), {"ga", "random"})
        traces = {}
        for summary in summaries:
            self.assertEqual(summary["n_evaluations"], 4)
            self.assertEqual(summary["budget"], 4)
            self.assertLessEqual(summary["verification_abs_diff"], 1e-6)
            self.assertEqual(summary["seed_entropy"], [7, 0, 0, 0])
            self.assertEqual(summary["audio_sha256"], jobs[0]["audio_sha256"])
            trace_path = runs_dir / f"{summary['run_id']}_trace.npz"
            best_path = runs_dir / f"{summary['run_id']}_best.npz"
            wav_path = runs_dir / f"{summary['run_id']}_best.wav"
            self.assertTrue(trace_path.is_file())
            self.assertTrue(best_path.is_file())
            self.assertTrue(wav_path.is_file())
            with np.load(trace_path, allow_pickle=False) as data:
                fitness = np.asarray(data["fitness"], dtype=np.float64)
                best = np.asarray(data["best_so_far"], dtype=np.float64)
            validate_trace_arrays(fitness, best)
            self.assertEqual(len(fitness), 4)
            self.assertEqual(float(best[-1]), summary["best_fitness"])
            traces[summary["kind"]] = (fitness, best)
            with np.load(best_path, allow_pickle=False) as data:
                self.assertEqual(data["best_genome"].shape, (12,))
                self.assertEqual(data["best_genome_quantized"].shape, (12,))
                self.assertEqual(data["best_preset_array"].shape, (145,))
                self.assertEqual(data["best_audio"].shape, (88200,))
                self.assertTrue(np.all(np.isfinite(data["best_audio"])))
            with wave.open(str(wav_path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getframerate(), 44100)
                self.assertEqual(handle.getnframes(), 88200)
            self.assertEqual(len(summary["best_native_key"]), 12)
            self.assertIsInstance(summary["active_output_level_zero_ops"], list)
        # First mu=2 fitness traces must be bit-identical under CRN.
        np.testing.assert_array_equal(
            traces["ga"][0][:2], traces["random"][0][:2]
        )
        np.testing.assert_array_equal(
            traces["ga"][1][:2], traces["random"][1][:2]
        )
        self.assertEqual(len(by_kind["ga"]["history"]), 2)
        self.assertIsNone(by_kind["random"]["history"])
        self.assertEqual(
            by_kind["ga"]["ga_config"], asdict(GAConfig(mu=2, lam=2, n_gen=1))
        )
        self.assertEqual(
            by_kind["random"]["rs_config"],
            asdict(RandomSearchConfig(n_evaluations=4)),
        )

    def test_resume_skips_verified_and_rejects_corruption(self):
        runs_dir = self.tempdir / "resume_runs"
        jobs = make_tiny_pair_jobs(self.suite_info, runs_dir, seed=11)
        summaries = run_jobs(
            jobs, workers=1, device="cpu", loss_spec=MRSTFTLossSpec()
        )
        summary_paths = [runs_dir / f"{s['run_id']}.json" for s in summaries]
        mtimes = [path.stat().st_mtime_ns for path in summary_paths]

        with self.assertRaises(FileExistsError):
            run_jobs(jobs, workers=1, device="cpu", loss_spec=MRSTFTLossSpec())
        resumed = run_jobs(
            jobs,
            workers=1,
            device="cpu",
            loss_spec=MRSTFTLossSpec(),
            resume=True,
        )
        self.assertEqual(resumed, summaries)
        self.assertEqual(
            [path.stat().st_mtime_ns for path in summary_paths], mtimes
        )
        # Worker count is scheduling metadata and may change on resume.
        resumed_two = run_jobs(
            jobs,
            workers=2,
            device="cpu",
            loss_spec=MRSTFTLossSpec(),
            resume=True,
        )
        self.assertEqual(resumed_two, summaries)
        self.assertEqual(
            [path.stat().st_mtime_ns for path in summary_paths], mtimes
        )

        # Completed but corrupt summary must raise, not be overwritten silently.
        summary_paths[0].write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(ValueError):
            run_jobs(
                jobs,
                workers=1,
                device="cpu",
                loss_spec=MRSTFTLossSpec(),
                resume=True,
            )
        self.assertEqual(
            summary_paths[0].read_text(encoding="utf-8"), "{not valid json"
        )

        # Deleting only the completion marker leaves a pending run that is re-run.
        summary_paths[0].unlink()
        rerun = run_jobs(
            jobs,
            workers=1,
            device="cpu",
            loss_spec=MRSTFTLossSpec(),
            resume=True,
        )
        self.assertEqual(len(rerun), 2)
        self.assertEqual(
            summary_paths[1].stat().st_mtime_ns, mtimes[1]
        )

    def test_trace_corruption_and_job_mismatch_caught(self):
        runs_dir = self.tempdir / "corrupt_trace_runs"
        jobs = make_tiny_pair_jobs(self.suite_info, runs_dir, seed=13)
        summary = run_jobs(
            jobs, workers=1, device="cpu", loss_spec=MRSTFTLossSpec()
        )[0]
        trace_path = runs_dir / f"{summary['run_id']}_trace.npz"
        with np.load(trace_path, allow_pickle=False) as data:
            fitness = np.asarray(data["fitness"])
            best = np.asarray(data["best_so_far"])
        fitness[0] += 1.0
        np.savez_compressed(trace_path, fitness=fitness, best_so_far=best)
        with self.assertRaises(ValueError):
            load_verified_run(jobs[0])

        # A job with same run_id/budget but changed seed entropy is rejected.
        runs_dir2 = self.tempdir / "mismatch_runs"
        jobs2 = make_tiny_pair_jobs(self.suite_info, runs_dir2, seed=15)
        run_jobs(jobs2, workers=1, device="cpu", loss_spec=MRSTFTLossSpec())
        changed = dict(jobs2[0])
        changed["seed_entropy"] = [999, 0, 0, 0]
        changed["job_spec_sha256"] = compute_job_spec_sha256(changed)
        with self.assertRaises(ValueError):
            load_verified_run(changed)

    def test_workers_one_and_two_produce_identical_traces(self):
        loss_spec = MRSTFTLossSpec()
        dir_seq = self.tempdir / "workers_seq"
        dir_par = self.tempdir / "workers_par"
        jobs_seq = make_tiny_pair_jobs(self.suite_info, dir_seq, seed=17)
        jobs_par = make_tiny_pair_jobs(self.suite_info, dir_par, seed=17)
        seq = run_jobs(jobs_seq, workers=1, device="cpu", loss_spec=loss_spec)
        par = run_jobs(jobs_par, workers=2, device="cpu", loss_spec=loss_spec)
        for first, second in zip(seq, par):
            self.assertEqual(first["run_id"], second["run_id"])
            self.assertEqual(first["best_fitness"], second["best_fitness"])
            self.assertEqual(first["best_native_key"], second["best_native_key"])
            with np.load(
                dir_seq / f"{first['run_id']}_trace.npz", allow_pickle=False
            ) as data:
                fit_a = np.asarray(data["fitness"])
                best_a = np.asarray(data["best_so_far"])
            with np.load(
                dir_par / f"{second['run_id']}_trace.npz", allow_pickle=False
            ) as data:
                fit_b = np.asarray(data["fitness"])
                best_b = np.asarray(data["best_so_far"])
            np.testing.assert_array_equal(fit_a, fit_b)
            np.testing.assert_array_equal(best_a, best_b)


class SmokeChecksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = Path(tempfile.mkdtemp(prefix="experiment-smoke-tests-"))
        cls.suite_dir = make_target_suite(cls.tempdir, name="smoke_suite", variant=0)
        cls.suite_info = load_main_target_suite(cls.suite_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tempdir, ignore_errors=True)

    def test_loss_spec_and_cpu_parity_checks(self):
        audio = np.load(self.suite_info.audio_paths[(0, 0)], allow_pickle=False)
        loss_check = check_loss_spec_matches_default(MRSTFTLossSpec(), audio)
        self.assertTrue(loss_check["passed"])
        self.assertEqual(loss_check["abs_diff"], 0.0)
        parity = check_cpu_device_loss_parity(
            self.suite_info,
            loss_spec=MRSTFTLossSpec(),
            device="cpu",
            seed=123,
        )
        self.assertTrue(parity["passed"])
        self.assertEqual(parity["n_samples"], 12)

    def test_run_smoke_checks_and_resume(self):
        out_dir = self.tempdir / "smoke_out"
        report = run_smoke_checks(
            self.suite_info,
            out_dir,
            run_master_seed=20270201,
            device="cpu",
            workers=1,
            loss_spec=MRSTFTLossSpec(),
        )
        self.assertTrue(report["passed"])
        checks = report["checks"]
        self.assertTrue(checks["explicit_loss_equals_default_cpu"]["passed"])
        pixel = checks["target_suite_pixel_parity"]
        self.assertTrue(pixel["passed"])
        self.assertEqual(pixel["n_targets"], 32)
        self.assertTrue(pixel["all_render_bit_identical"])
        self.assertEqual(pixel["max_self_loss"], 0.0)
        tiny = checks["tiny_ga_and_random_end_to_end"]
        self.assertTrue(tiny["passed"])
        self.assertEqual(tiny["expected_budget"], 12)
        self.assertEqual(tiny["mu"], 4)
        self.assertEqual(len(tiny["records"]), 8)
        self.assertTrue(all(r["passed"] for r in tiny["records"]))
        self.assertTrue(
            all(r["matched"] for r in tiny["crn_first_mu_records"])
        )
        self.assertLessEqual(
            max(
                r["fitness_max_abs_diff"]
                for r in tiny["crn_first_mu_records"]
            ),
            1e-6,
        )
        # Re-running the same smoke checks reuses verified smoke runs.
        report2 = run_smoke_checks(
            self.suite_info,
            out_dir,
            run_master_seed=20270201,
            device="cpu",
            workers=1,
            loss_spec=MRSTFTLossSpec(),
        )
        self.assertTrue(report2["passed"])
        self.assertEqual(
            report2["checks"]["tiny_ga_and_random_end_to_end"]["records"],
            tiny["records"],
        )


class ManifestAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = Path(tempfile.mkdtemp(prefix="experiment-cli-tests-"))
        cls.suite_dir = make_target_suite(cls.tempdir, name="cli_suite", variant=0)
        cls.ref_dir = make_target_suite(
            cls.tempdir, name="cli_ref_suite", seed=99, variant=1
        )
        cls.suite_info = load_main_target_suite(cls.suite_dir)
        config = GAConfig()
        cls.calibration_report_path = (
            cls.tempdir / "synthetic_calibration_report.json"
        )
        cls.calibration_report_path.write_text(
            json.dumps(
                {
                    "recommended_ga_config": {
                        "ga_config": asdict(config),
                        "n_evaluations": config.n_evaluations,
                    }
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tempdir, ignore_errors=True)

    def make_identity(self, **overrides):
        values = {
            "suite_info": self.suite_info,
            "run_master_seed": 20270201,
            "device": "cpu",
            "loss_spec": MRSTFTLossSpec(),
            "ga_config": GAConfig(),
        }
        values.update(overrides)
        return build_campaign_identity(**values)

    def test_manifest_create_compare_and_records(self):
        out_dir = self.tempdir / "manifest_campaign"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        identity = self.make_identity()
        manifest = ensure_manifest(out_dir, identity)
        self.assertEqual(manifest["run_master_seed"], 20270201)
        self.assertEqual(manifest["device"], "cpu")
        self.assertEqual(manifest["n_runs_expected"], 320)
        self.assertEqual(manifest["budget"], 20_100)
        self.assertEqual(manifest["target_suite"]["master_seed"], 42)
        self.assertEqual(len(manifest["target_suite"]["audio_sha256"]), 32)
        created = manifest["created_at_utc"]
        again = ensure_manifest(out_dir, identity)
        self.assertEqual(again["created_at_utc"], created)
        update_campaign_manifest(out_dir, "smoke", {"passed": True})
        third = ensure_manifest(out_dir, identity)
        self.assertEqual(third["created_at_utc"], created)
        self.assertTrue(third["smoke"]["passed"])

        with self.assertRaises(ValueError):
            ensure_manifest(
                out_dir, self.make_identity(run_master_seed=99)
            )
        with self.assertRaises(ValueError):
            ensure_manifest(out_dir, self.make_identity(device="mps"))
        with self.assertRaises(ValueError):
            ensure_manifest(
                out_dir,
                self.make_identity(loss_spec=MRSTFTLossSpec(w_sc=0.5)),
            )

        nonempty = self.tempdir / "nonempty_dir"
        nonempty.mkdir(exist_ok=True)
        (nonempty / "file.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            ensure_manifest(nonempty, identity)

    def test_cli_smoke_runs_on_tiny_suite(self):
        from exp.run_experiment import main

        out_dir = self.tempdir / "cli_smoke_campaign"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        argv = [
            "smoke",
            "--out-dir",
            str(out_dir),
            "--target-suite",
            str(self.suite_dir),
            "--device",
            "cpu",
            "--workers",
            "1",
            "--reference-suite",
            str(self.ref_dir),
        ]
        with mock.patch(
            "exp.run_experiment.CALIBRATION_REPORT_RELPATH",
            self.calibration_report_path,
        ):
            self.assertEqual(main(argv), 0)
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "smoke_report.json").is_file())
            report = json.loads(
                (out_dir / "smoke_report.json").read_text(encoding="utf-8")
            )
            self.assertTrue(report["passed"])
            self.assertIn(
                "frozen_ga_config_matches_calibration_report", report["checks"]
            )
            self.assertIn("main_target_suite_isolation", report["checks"])
            manifest = json.loads(
                (out_dir / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["smoke"]["passed"])
            # Repeat smoke reuses verified smoke runs and matching manifest.
            self.assertEqual(main(argv), 0)
            # Changing seed against existing manifest is rejected.
            err = io.StringIO()
            with redirect_stderr(err):
                code = main(
                    [
                        *argv[:1],
                        "--out-dir",
                        str(out_dir),
                        "--target-suite",
                        str(self.suite_dir),
                        "--device",
                        "cpu",
                        "--workers",
                        "1",
                        "--reference-suite",
                        str(self.ref_dir),
                        "--run-master-seed",
                        "12345",
                    ]
                )
        self.assertEqual(code, 1)
        self.assertIn("manifest mismatch", err.getvalue())

    def test_cli_run_plumbing_with_mocked_runner(self):
        from exp.run_experiment import main

        out_dir = self.tempdir / "cli_run_campaign"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        captured: dict[str, object] = {}

        def fake_run_jobs(jobs, **kwargs):
            captured["jobs"] = jobs
            captured["kwargs"] = kwargs
            return [
                {"run_id": job["run_id"], "n_evaluations": job["budget"]}
                for job in jobs
            ]

        fake_report = {
            "n_runs": 320,
            "total_evaluations": 6_432_000,
            "device": "cpu",
            "crn_pair_check": {
                "mu": 100,
                "n_cells": 160,
                "max_abs_diff": 0.0,
            },
            "per_test": [],
            "trends": {},
            "bootstrap": {"n_bootstrap": 10_000, "seed": 20270402 + 9001},
        }
        with mock.patch(
            "exp.run_experiment.run_jobs", side_effect=fake_run_jobs
        ) as run_mock, mock.patch(
            "exp.run_experiment.analyze_campaign", return_value=fake_report
        ) as analyze_mock, mock.patch(
            "exp.run_experiment.CALIBRATION_REPORT_RELPATH",
            self.calibration_report_path,
        ):
            code = main(
                [
                    "run",
                    "--out-dir",
                    str(out_dir),
                    "--target-suite",
                    str(self.suite_dir),
                    "--device",
                    "cpu",
                    "--workers",
                    "2",
                    "--reference-suite",
                    str(self.ref_dir),
                ]
            )
        self.assertEqual(code, 0)
        run_mock.assert_called_once()
        analyze_mock.assert_called_once()
        jobs = captured["jobs"]
        self.assertEqual(len(jobs), 320)
        self.assertTrue(all(job["budget"] == 20_100 for job in jobs))
        self.assertEqual(captured["kwargs"]["workers"], 2)
        self.assertEqual(captured["kwargs"]["device"], "cpu")
        self.assertFalse(captured["kwargs"]["resume"])
        self.assertEqual(
            analyze_mock.call_args.kwargs["bootstrap_seed"], 20270402 + 9001
        )
        self.assertEqual(
            analyze_mock.call_args.kwargs["n_bootstrap"], 10_000
        )
        stored_jobs = json.loads(
            (out_dir / "jobs.json").read_text(encoding="utf-8")
        )["jobs"]
        self.assertEqual(stored_jobs, jobs)
        manifest = json.loads(
            (out_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["run"]["n_runs"], 320)
        self.assertEqual(manifest["run"]["total_evaluations"], 6_432_000)
        self.assertEqual(manifest["analysis"]["n_bootstrap"], 10_000)

    def test_cli_analyze_missing_campaign_errors(self):
        from exp.run_experiment import main

        err = io.StringIO()
        with redirect_stderr(err):
            code = main(
                ["analyze", "--out-dir", str(self.tempdir / "does_not_exist")]
            )
        self.assertEqual(code, 1)
        self.assertIn("manifest not found", err.getvalue())


if __name__ == "__main__":
    unittest.main()
