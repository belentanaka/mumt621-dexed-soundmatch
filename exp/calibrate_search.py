"""Run the frozen search-calibration screening and confirmation stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.calibration.analysis import (
    evaluate_confirmation,
    load_confirmation_report,
    load_screening_report,
    rank_screening,
    write_confirmation_report,
    write_screening_report,
)
from lib.calibration.plan import (
    BOOTSTRAP_SEED,
    CONFIRM_BUDGET,
    RUN_SEEDS,
    SCREEN_BUDGET,
    TARGET_SEEDS,
    build_confirmation_campaign,
    build_screen_campaign,
)
from lib.experiment.campaign import execute_campaign
from lib.experiment.store import load_campaign_spec


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _add_execution_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh campaign directory, or an existing one with --resume.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Worker processes for this invocation (default: 8).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Verify and reuse completed runs; never overwrite corrupt runs.",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen GA/CMA-ES calibration on pilot targets."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    screen = subparsers.add_parser("screen", help="Run the 4k screening grid.")
    screen.add_argument("--targets", type=Path, required=True)
    screen.add_argument("--device", default="mps")
    _add_execution_args(screen)

    confirm = subparsers.add_parser(
        "confirm", help="Run nominated configurations at 40k on fresh targets."
    )
    confirm.add_argument("--screen", type=Path, required=True)
    confirm.add_argument("--targets", type=Path, required=True)
    _add_execution_args(confirm)

    report = subparsers.add_parser(
        "report", help="Combine saved screening and confirmation reports."
    )
    report.add_argument("--screen", type=Path, required=True)
    report.add_argument("--confirm", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def run_screen(args: argparse.Namespace) -> int:
    spec = build_screen_campaign(args.targets, device=args.device)
    campaign = execute_campaign(
        spec,
        args.output,
        workers=args.workers,
        resume=args.resume,
    )
    report = rank_screening(campaign)
    write_screening_report(args.output / "screening_report.json", report)
    print(f"Wrote screening report to {args.output / 'screening_report.json'}")
    for method, ids in sorted(report.nominations.items()):
        print(f"  {method} nominees: {', '.join(ids)}")
    return 0


def run_confirm(args: argparse.Namespace) -> int:
    screening_report = load_screening_report(args.screen / "screening_report.json")
    screen_spec = load_campaign_spec(args.screen)
    spec = build_confirmation_campaign(
        screening_report,
        args.targets,
        device=screen_spec.device,
    )
    campaign = execute_campaign(
        spec,
        args.output,
        workers=args.workers,
        resume=args.resume,
    )
    report = evaluate_confirmation(campaign, screening_report)
    write_confirmation_report(args.output / "confirmation_report.json", report)
    print(
        f"Wrote confirmation report to {args.output / 'confirmation_report.json'}"
    )
    for method, config_id in sorted(report.selected.items()):
        print(f"  {method} selected: {config_id}")
    return 0


def run_report(args: argparse.Namespace) -> int:
    screening = load_screening_report(args.screen / "screening_report.json")
    confirmation = load_confirmation_report(
        args.confirm / "confirmation_report.json"
    )
    if confirmation.screening_report_digest != screening.digest:
        raise ValueError("confirmation report was not built from this screening report")
    screen_spec = load_campaign_spec(args.screen)
    confirm_spec = load_campaign_spec(args.confirm)
    if confirmation.campaign_spec_digest != confirm_spec.digest:
        raise ValueError("confirmation report does not match its campaign spec")
    if screening.campaign_spec_digest != screen_spec.digest:
        raise ValueError("screening report does not match its campaign spec")
    output = {
        "schema_version": 1,
        "report_type": "search_calibration",
        "protocol": "search-calibration-v1",
        "seed_registry": {
            "target_seeds": TARGET_SEEDS,
            "run_seeds": RUN_SEEDS,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "budgets": {"screen": SCREEN_BUDGET, "confirm": CONFIRM_BUDGET},
        "screening_digest": screening.digest,
        "screening": screening.to_dict(),
        "confirmation_digest": confirmation.digest,
        "confirmation": confirmation.to_dict(),
        "selected": dict(confirmation.selected),
    }
    _write_json(args.output, output)
    print(f"Wrote calibration report to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "screen":
            return run_screen(args)
        if args.command == "confirm":
            return run_confirm(args)
        return run_report(args)
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
