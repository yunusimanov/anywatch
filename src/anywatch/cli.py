r"""Command line interface.

Usage::

    anywatch report data.csv --metric sensitivity --target 0.9 --group-col site \
        --system-name "Triage model" --system-version 2.1 --provider "Example Ltd" \
        --format markdown --output report.md

The CSV file needs columns with the reference label and the prediction
(``y_true`` and ``y_pred`` by default, values 0 or 1) in arrival order.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

from anywatch._version import __version__
from anywatch.exceptions import AnywatchError
from anywatch.reporting import (
    AuditTrail,
    ModificationProtocol,
    PostMarketMonitoringPlan,
    SystemInfo,
    build_art72_report,
    build_pccp_report,
)
from anywatch.subgroups import METRICS, SubgroupMonitor

__all__ = ["main"]

_SUFFIX = {"markdown": ".md", "html": ".html", "json": ".json"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anywatch",
        description="Anytime-valid post-market monitoring of deployed AI models.",
    )
    parser.add_argument("--version", action="version", version=f"anywatch {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="Monitor a CSV file and write a report.")
    rep.add_argument("csv", type=Path, help="CSV file with one case per row in arrival order.")
    rep.add_argument("--metric", default="sensitivity", choices=sorted(METRICS))
    rep.add_argument("--target", type=float, required=True, help="Acceptable metric value.")
    rep.add_argument("--alpha", type=float, default=0.05)
    rep.add_argument("--y-true-col", default="y_true")
    rep.add_argument("--y-pred-col", default="y_pred")
    rep.add_argument("--group-col", default=None, help="Optional subgroup column.")
    rep.add_argument("--framework", choices=("art72", "pccp"), default="art72")
    rep.add_argument("--format", choices=sorted(_SUFFIX), default="markdown")
    rep.add_argument("--output", type=Path, default=None, help="Output file. Prints if omitted.")
    rep.add_argument("--system-name", default="AI system")
    rep.add_argument("--system-version", default="unspecified")
    rep.add_argument("--provider", default="unspecified")
    rep.add_argument("--intended-purpose", default="unspecified")
    rep.add_argument("--period-start", default=None)
    rep.add_argument("--period-end", default=None)
    return parser


def _read_csv(path: Path, columns: Sequence[str]) -> dict[str, list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            raise AnywatchError(f"Columns {missing} not found in {path}.")
        data: dict[str, list[str]] = {c: [] for c in columns}
        for row in reader:
            for c in columns:
                data[c].append(row[c])
    return data


def _run_report(args: argparse.Namespace) -> str:
    columns = [args.y_true_col, args.y_pred_col] + ([args.group_col] if args.group_col else [])
    data = _read_csv(args.csv, columns)
    y_true = [int(float(v)) for v in data[args.y_true_col]]
    y_pred = [int(float(v)) for v in data[args.y_pred_col]]
    groups = data[args.group_col] if args.group_col else ["all"] * len(y_true)

    audit = AuditTrail()
    labels = list(dict.fromkeys(groups))
    monitor = SubgroupMonitor(args.metric, args.target, labels, alpha=args.alpha)
    audit.record(
        "monitor_created",
        metric=args.metric,
        target=args.target,
        alpha=args.alpha,
        groups=labels,
        source=str(args.csv.name),
    )
    alarms = monitor.update(y_true, y_pred, groups)
    audit.record("data_processed", n=len(y_true), alarms=len(alarms))

    system = SystemInfo(
        name=args.system_name,
        version=args.system_version,
        provider=args.provider,
        intended_purpose=args.intended_purpose,
    )
    if args.framework == "art72":
        report = build_art72_report(
            system,
            [monitor],
            PostMarketMonitoringPlan(
                data_sources=[f"Labelled cases from {args.csv.name}"],
                collection_frequency="as supplied in the input file",
                responsible_person="unspecified",
            ),
            audit=audit,
            period_start=args.period_start,
            period_end=args.period_end,
        )
    else:
        report = build_pccp_report(
            system,
            [monitor],
            ModificationProtocol(
                description_of_modifications="Not supplied.",
                data_management="Not supplied.",
                retraining="Not supplied.",
                performance_evaluation=(
                    f"{args.metric} is monitored against {args.target} with an "
                    f"anytime-valid test at level {args.alpha}."
                ),
                update_procedures="Not supplied.",
                impact_assessment="Not supplied.",
                acceptance_criteria=[f"{args.metric} >= {args.target} in every subgroup"],
            ),
            audit=audit,
            period_start=args.period_start,
            period_end=args.period_end,
        )
    if args.format == "markdown":
        return report.to_markdown()
    if args.format == "html":
        return report.to_html()
    return report.to_json()


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``anywatch`` command. Returns the exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            text = _run_report(args)
            if args.output is None:
                sys.stdout.write(text)
            else:
                args.output.write_text(text, encoding="utf-8")
                print(f"Report written to {args.output}")
    except (AnywatchError, OSError, ValueError) as exc:
        print(f"anywatch: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
