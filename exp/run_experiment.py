"""CLI for the main GA vs random-search experiment across operator tests 1-4.

Commands:
  smoke    Preflight checks + tiny GA/RS runs under <out-dir>/smoke
  run      Execute all 320 campaign runs (or verified-missing runs with --resume)
  analyze  Recompute raw-MRSTFT report/CSVs/curves from completed runs

Fitness and reported outcomes are raw MRSTFT distance only. Main `run` accepts
no budget, GA-config, target-subset, or replicate-count overrides.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

# Allow running as `.venv/bin/python exp/run_experiment.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.evaluator import MRSTFTLossSpec
from lib.ga_calibration import file_sha256
from lib.experiment import (
    CALIBRATION_REPORT_RELPATH,
    DEFAULT_TARGET_SUITE,
    MAIN_TARGET_SEED,
    N_RUNS_EXPECTED,
    RESERVED_NON_MAIN_TARGET_SEEDS,
    RUN_MASTER_SEED,
    build_campaign_identity,
    build_main_jobs,
    check_target_suite_disjointness,
    ensure_manifest,
    load_main_target_suite,
    now_utc,
    run_jobs,
    run_smoke_checks,
    update_campaign_manifest,
    verify_frozen_ga_config,
    write_json_atomic,
)
from lib.experiment_analysis import (
    analyze_campaign,
    reconstruct_jobs_from_manifest,
)
from lib.ga_search import GAConfig


def _validate_args(args: argparse.Namespace) -> None:
    if hasattr(args, "run_master_seed") and args.run_master_seed < 0:
        raise ValueError("--run-master-seed must be non-negative")
    if hasattr(args, "workers") and args.workers <= 0:
        raise ValueError("--workers must be positive")
    if hasattr(args, "progress_every") and args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    if hasattr(args, "n_bootstrap") and args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive")
    if (
        hasattr(args, "bootstrap_seed")
        and args.bootstrap_seed is not None
        and args.bootstrap_seed < 0
    ):
        raise ValueError("--bootstrap-seed must be non-negative")
    if (
        getattr(args, "device", "cpu") == "mps"
        and not torch.backends.mps.is_available()
    ):
        raise ValueError("--device mps requested but MPS is not available")


def _reference_suite_paths(args: argparse.Namespace) -> list[Path]:
    explicit = getattr(args, "reference_suite", None)
    if explicit:
        return [Path(path).resolve() for path in explicit]
    defaults = [
        REPO_ROOT / "results" / f"targets_pilot_seed{seed}"
        for seed in RESERVED_NON_MAIN_TARGET_SEEDS
    ]
    missing = [str(path) for path in defaults if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "default reserved target suites not found: "
            + ", ".join(missing)
            + "; restore them or pass --reference-suite explicitly"
        )
    return defaults


def _prepare_campaign(
    args: argparse.Namespace,
    loss_spec: MRSTFTLossSpec,
) -> tuple[Path, dict]:
    out_dir = Path(args.out_dir).resolve()
    suite_dir = Path(args.target_suite).resolve()
    frozen_check = verify_frozen_ga_config(
        REPO_ROOT / CALIBRATION_REPORT_RELPATH, GAConfig()
    )
    suite_info = load_main_target_suite(suite_dir, require_main_seed=True)
    isolation_check = check_target_suite_disjointness(
        suite_info, _reference_suite_paths(args)
    )
    identity = build_campaign_identity(
        suite_info,
        run_master_seed=args.run_master_seed,
        device=args.device,
        loss_spec=loss_spec,
        ga_config=GAConfig(),
        repo_root=REPO_ROOT,
    )
    manifest = ensure_manifest(out_dir, identity)
    return out_dir, {
        "suite_info": suite_info,
        "manifest": manifest,
        "frozen_check": frozen_check,
        "isolation_check": isolation_check,
    }


def _handle_smoke(args: argparse.Namespace, loss_spec: MRSTFTLossSpec) -> None:
    out_dir, context = _prepare_campaign(args, loss_spec)
    suite_info = context["suite_info"]
    report = run_smoke_checks(
        suite_info,
        out_dir,
        run_master_seed=args.run_master_seed,
        device=args.device,
        workers=args.workers,
        loss_spec=loss_spec,
    )
    report["checks"]["frozen_ga_config_matches_calibration_report"] = context[
        "frozen_check"
    ]
    report["checks"]["main_target_suite_isolation"] = context[
        "isolation_check"
    ]
    report["passed"] = all(
        bool(check["passed"]) for check in report["checks"].values()
    )
    report_path = out_dir / "smoke_report.json"
    write_json_atomic(report_path, report)
    update_campaign_manifest(
        out_dir,
        "smoke",
        {
            "completed_at_utc": now_utc(),
            "report_path": str(report_path),
            "report_sha256": file_sha256(report_path),
            "passed": bool(report["passed"]),
            "device": args.device,
        },
    )
    if not report["passed"]:
        failed = [
            name
            for name, check in report["checks"].items()
            if not check["passed"]
        ]
        raise RuntimeError(f"smoke checks failed: {failed}")
    print(f"Smoke checks passed; report written to {report_path}")
    crn = report["checks"]["tiny_ga_and_random_end_to_end"]
    print(
        f"Tiny end-to-end checks: budget {crn['expected_budget']}, "
        f"mu={crn['mu']}, "
        f"max CRN first-mu trace diff="
        f"{max(r['fitness_max_abs_diff'] for r in crn['crn_first_mu_records']):.3g}"
    )


def _handle_run(args: argparse.Namespace, loss_spec: MRSTFTLossSpec) -> None:
    out_dir, context = _prepare_campaign(args, loss_spec)
    suite_info = context["suite_info"]
    jobs = build_main_jobs(
        suite_info,
        run_master_seed=args.run_master_seed,
        device=args.device,
        loss_spec=loss_spec,
        ga_config=GAConfig(),
        runs_dir=out_dir / "runs",
    )
    if len(jobs) != N_RUNS_EXPECTED:
        raise RuntimeError(f"expected {N_RUNS_EXPECTED} jobs, built {len(jobs)}")

    jobs_payload = {"jobs": jobs}
    jobs_path = out_dir / "jobs.json"
    if jobs_path.is_file():
        with jobs_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != jobs_payload:
            raise ValueError(
                "existing jobs.json does not match the current campaign design; "
                "use a fresh --out-dir"
            )
    else:
        write_json_atomic(jobs_path, jobs_payload)

    started = time.perf_counter()
    summaries = run_jobs(
        jobs,
        workers=args.workers,
        device=args.device,
        loss_spec=loss_spec,
        num_threads=1,
        resume=args.resume,
        progress_every=args.progress_every,
        progress_label="main",
    )
    elapsed = time.perf_counter() - started
    update_campaign_manifest(
        out_dir,
        "run",
        {
            "completed_at_utc": now_utc(),
            "n_runs": len(summaries),
            "total_evaluations": int(
                sum(int(item["n_evaluations"]) for item in summaries)
            ),
            "elapsed_seconds_last_invocation": float(elapsed),
            "workers_last_invocation": int(args.workers),
            "device": args.device,
        },
    )

    bootstrap_seed = int(args.run_master_seed) + 9001
    report = analyze_campaign(
        out_dir,
        expected_jobs=jobs,
        n_bootstrap=10_000,
        bootstrap_seed=bootstrap_seed,
    )
    report_path = out_dir / "main_report.json"
    update_campaign_manifest(
        out_dir,
        "analysis",
        {
            "completed_at_utc": now_utc(),
            "report_path": str(report_path),
            "n_bootstrap": int(report["bootstrap"]["n_bootstrap"]),
            "bootstrap_seed": int(report["bootstrap"]["seed"]),
        },
    )
    print_report_summary(report)
    print(f"\nRun complete: {len(summaries)} runs, {out_dir}")
    print(f"Report: {report_path}")


def _handle_analyze(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    manifest, _suite_info, jobs = reconstruct_jobs_from_manifest(out_dir)
    bootstrap_seed = (
        int(args.bootstrap_seed)
        if args.bootstrap_seed is not None
        else int(manifest["run_master_seed"]) + 9001
    )
    report = analyze_campaign(
        out_dir,
        expected_jobs=jobs,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )
    report_path = out_dir / "main_report.json"
    update_campaign_manifest(
        out_dir,
        "analysis",
        {
            "completed_at_utc": now_utc(),
            "report_path": str(report_path),
            "n_bootstrap": int(report["bootstrap"]["n_bootstrap"]),
            "bootstrap_seed": int(report["bootstrap"]["seed"]),
        },
    )
    print_report_summary(report)
    print(f"\nAnalysis written to {out_dir}")


def print_report_summary(report: dict) -> None:
    crn = report["crn_pair_check"]
    print(
        f"\nMain study | raw MRSTFT distance (lower is better) | "
        f"runs {report['n_runs']} | evals {report['total_evaluations']:,} | "
        f"device {report['device']}"
    )
    print(
        f"CRN check: {crn['n_cells']} paired cells, first {crn['mu']} evals "
        f"identical (max abs diff {crn['max_abs_diff']:.3g})"
    )
    print(
        f"\n{'test':>4}  {'GA mean':>9} {'GA med':>8} {'RS mean':>9} "
        f"{'RS med':>8} {'GA-RS':>9} {'CI low':>9} {'CI high':>9}  "
        f"{'targets GA<RS':>13}  {'runs GA<RS':>10}"
    )
    for row in report["per_test"]:
        diff = row["difference_ga_minus_rs"]
        print(
            f"{row['test_number']:>4}  {row['ga']['mean']:9.4f} "
            f"{row['ga']['median']:8.4f} {row['rs']['mean']:9.4f} "
            f"{row['rs']['median']:8.4f} {diff['estimate']:9.4f} "
            f"{diff['ci_low']:9.4f} {diff['ci_high']:9.4f}  "
            f"{row['targets_ga_lower']:>6}/{row['n_targets']:<6}  "
            f"{row['paired_run_wins_ga']:>4}/{row['n_runs_per_method']:<5}"
        )
    trends = report.get("trends", {})
    if trends:
        ga_s = trends["ga_slope_per_operator"]
        rs_s = trends["rs_slope_per_operator"]
        diff_s = trends["difference_slope_per_operator"]
        print(
            "\nSlope per additional active operator (raw MRSTFT): "
            f"GA {ga_s['estimate']:+.4f} "
            f"[{ga_s['ci_low']:+.4f}, {ga_s['ci_high']:+.4f}]; "
            f"RS {rs_s['estimate']:+.4f} "
            f"[{rs_s['ci_low']:+.4f}, {rs_s['ci_high']:+.4f}]; "
            f"GA-RS {diff_s['estimate']:+.4f} "
            f"[{diff_s['ci_low']:+.4f}, {diff_s['ci_high']:+.4f}]"
        )
    boot = report["bootstrap"]
    print(
        f"\nBootstrap: {boot['n_bootstrap']} target-cluster replicates, "
        f"seed {boot['seed']}; GA/RS share resampled targets within a test"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the main GA vs uniform random-search experiment on all four "
            "operator-unlocking tests using raw MRSTFT distance."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Fresh campaign output directory (shared by all commands).",
    )
    common.add_argument(
        "--target-suite",
        type=Path,
        default=Path(DEFAULT_TARGET_SUITE),
        help=(
            "Main target suite directory "
            f"(default: {DEFAULT_TARGET_SUITE}; target seed {MAIN_TARGET_SEED})."
        ),
    )
    common.add_argument(
        "--run-master-seed",
        type=int,
        default=RUN_MASTER_SEED,
        help=f"Run seed root for cell SeedSequence (default: {RUN_MASTER_SEED}).",
    )
    common.add_argument(
        "--device",
        choices=("mps", "cpu"),
        default="mps",
        help="Evaluation device shared by GA and random search (default: mps).",
    )
    common.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Worker processes for run execution (default: 8).",
    )
    common.add_argument(
        "--reference-suite",
        type=Path,
        action="append",
        default=None,
        help=(
            "Reference target suite to check disjointness against; repeatable. "
            "Default: reserved pilot suites 300, 666, 700, 999."
        ),
    )

    subparsers.add_parser(
        "smoke",
        parents=[common],
        help="Run preflight checks and tiny GA/RS smoke runs under <out-dir>/smoke.",
    )

    run_parser = subparsers.add_parser(
        "run",
        parents=[common],
        help="Run the full 320-run campaign (or resume missing runs).",
    )
    run_parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified completed runs and continue missing ones.",
    )
    run_parser.add_argument(
        "--progress-every",
        type=int,
        default=8,
        help="Print progress every N completed pending runs (0 disables).",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Recompute raw-MRSTFT report/CSVs/curves from completed runs.",
    )
    analyze_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Campaign output directory containing manifest.json and runs/.",
    )
    analyze_parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=10_000,
        help="Target-cluster bootstrap replicates (default: 10000).",
    )
    analyze_parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Bootstrap RNG seed (default: run_master_seed + 9001).",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _validate_args(args)
        if args.command == "analyze":
            _handle_analyze(args)
        else:
            loss_spec = MRSTFTLossSpec()
            if args.command == "smoke":
                _handle_smoke(args, loss_spec)
            elif args.command == "run":
                _handle_run(args, loss_spec)
            else:
                raise ValueError(f"unknown command: {args.command}")
    except (
        ValueError,
        FileExistsError,
        FileNotFoundError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
