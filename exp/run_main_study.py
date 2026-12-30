"""Run or analyze the frozen main study without design overrides."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.experiment.campaign import execute_campaign, load_campaign_result
from lib.main_study.analysis import (
    summarize_main,
    write_main_report,
    write_per_target_summary,
)
from lib.main_study.campaign import build_main_campaign
from lib.main_study.protocol import MAIN_PROTOCOL_PATH, load_protocol


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen main campaign and build its raw report."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Execute or resume main runs.")
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--resume", action="store_true")
    subparsers.add_parser("report", help="Rebuild the report from saved runs.")
    return parser.parse_args(argv)


def _write_report(protocol, campaign):
    report = summarize_main(campaign, protocol)
    output_dir = Path(protocol.output_dir)
    path = output_dir / "main_report.json"
    write_main_report(path, report)
    write_per_target_summary(output_dir / "per_target.csv", campaign, protocol)
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        protocol = load_protocol(MAIN_PROTOCOL_PATH)
        if args.command == "run":
            spec = build_main_campaign(protocol)
            campaign = execute_campaign(
                spec,
                protocol.output_dir,
                workers=args.workers,
                resume=args.resume,
            )
        else:
            campaign = load_campaign_result(protocol.output_dir)
        path = _write_report(protocol, campaign)
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        KeyError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote main report to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
