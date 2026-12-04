"""Post-market monitoring report structured along Article 72 of the EU AI Act.

Article 72 of Regulation (EU) 2024/1689 requires providers of high-risk AI
systems to establish and document a post-market monitoring system that
actively and systematically collects, documents and analyses data on the
performance of the system throughout its lifetime, so that continuous
compliance with the requirements of Chapter III, Section 2 can be evaluated.
The monitoring plan is part of the technical documentation (Annex IV).

The report produced here organises the statistical evidence from anywatch
monitors along those obligations. Corrective actions follow Article 20 and
serious incidents are reported under Article 73.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from anywatch._utils.typing import SupportsSummary
from anywatch.reporting.audit import (
    AuditTrail,
    RegulatoryReport,
    ReportSection,
    SystemInfo,
    collect_summaries,
)

__all__ = ["PostMarketMonitoringPlan", "build_art72_report"]

FRAMEWORK = "EU AI Act, Regulation (EU) 2024/1689, Article 72"


@dataclass(frozen=True)
class PostMarketMonitoringPlan:
    """Elements of the post-market monitoring plan referred to in Article 72(3).

    Attributes
    ----------
    data_sources:
        Where performance data come from, for example deployer feedback or
        linked outcome registries.
    collection_frequency:
        How often data are collected and analysed.
    responsible_person:
        Function responsible for post-market monitoring.
    review_interval:
        How often the plan and its thresholds are reviewed.
    corrective_action_procedure:
        What happens after an alarm (Article 20).
    serious_incident_procedure:
        How serious incidents are reported (Article 73).
    other_systems:
        Interaction with other AI systems, where relevant (Article 72(2)).
    """

    data_sources: list[str]
    collection_frequency: str
    responsible_person: str
    review_interval: str = "At least annually and after every alarm."
    corrective_action_procedure: str = (
        "An alarm triggers a documented root cause review. Where the system is found "
        "not to be in conformity, corrective actions under Article 20 are taken and "
        "deployers and distributors are informed."
    )
    serious_incident_procedure: str = (
        "Serious incidents are reported to the market surveillance authorities of the "
        "Member States concerned in accordance with Article 73."
    )
    other_systems: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the plan as a dictionary."""
        return asdict(self)


def _data_source_rows(plan: PostMarketMonitoringPlan) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"data_source": s} for s in plan.data_sources]
    if plan.other_systems:
        rows.append({"data_source": f"Other AI systems: {plan.other_systems}"})
    return rows


def _monitor_rows(monitors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "monitor": m["name"],
            "kind": m["kind"],
            "hypothesis": m.get("hypothesis", ""),
            "method": m["method"],
            "guarantee": m["guarantee"],
            "observations": m["n"],
            "alarm": m["alarm"],
        }
        for m in monitors
    ]


def build_art72_report(
    system: SystemInfo,
    monitors: Iterable[SupportsSummary],
    plan: PostMarketMonitoringPlan,
    audit: AuditTrail | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
    notes: Iterable[str] | None = None,
) -> RegulatoryReport:
    """Assemble an Article 72 post-market monitoring report.

    Parameters
    ----------
    system:
        Identification of the AI system.
    monitors:
        Monitors whose ``summary()`` provides the statistical evidence.
    plan:
        The post-market monitoring plan.
    audit:
        Optional audit trail. Its integrity is verified and reported.
    period_start, period_end:
        Monitoring period covered by the report, as ISO 8601 dates.
    notes:
        Additional free text remarks appended to the conclusion.

    Returns
    -------
    RegulatoryReport
        Render with ``to_markdown()``, ``to_html()`` or ``to_json()``.
    """
    summaries = collect_summaries(monitors)
    any_alarm = any(m["alarm"] for m in summaries)
    total = sum(int(m["n"]) for m in summaries)

    if any_alarm:
        conclusion = (
            "At least one monitor detected a statistically significant departure from "
            "the declared performance or data assumptions. Continued compliance cannot be "
            "confirmed until the corrective action review described in the plan is "
            "completed."
        )
    else:
        conclusion = (
            "No monitor detected a statistically significant departure from the declared "
            "performance or data assumptions during the reporting period, at the error "
            "levels stated for each monitor. This is evidence of absence of detected "
            "deterioration, not proof of conformity."
        )
    conclusion_items = [{"note": text} for text in (notes or [])]

    sections = [
        ReportSection(
            title="Post-market monitoring system",
            reference="Article 72(1)",
            body=(
                f"The provider {system.provider} operates a post-market monitoring system "
                f"for {system.name} version {system.version}, proportionate to the nature "
                "of the AI technology and the risks of the system. Monitoring uses "
                "anytime-valid statistical methods, so results may be inspected at any time "
                "without inflating the false alarm rate."
            ),
        ),
        ReportSection(
            title="Data collection and analysis",
            reference="Article 72(2)",
            body=(
                f"Data are collected {plan.collection_frequency.rstrip('.').lower()}. "
                f"{total} observations were analysed across {len(summaries)} monitors."
            ),
            items=_data_source_rows(plan),
        ),
        ReportSection(
            title="Statistical methods and guarantees",
            reference="Article 72(2)",
            body="Each monitor states its null hypothesis, method and error guarantee.",
            items=_monitor_rows(summaries),
        ),
        ReportSection(
            title="Alarms and corrective actions",
            reference="Article 20",
            body=plan.corrective_action_procedure,
            items=[
                {
                    "source": a["source"],
                    "time": a["time"],
                    "severity": a["severity"],
                    "message": a["message"],
                }
                for m in summaries
                for a in m["alarms"]
            ],
        ),
        ReportSection(
            title="Serious incidents",
            reference="Article 73",
            body=plan.serious_incident_procedure,
        ),
        ReportSection(
            title="Evaluation of continuous compliance",
            reference="Article 72(2), Chapter III Section 2",
            body=conclusion,
            items=conclusion_items,
        ),
        ReportSection(
            title="Post-market monitoring plan",
            reference="Article 72(3), Annex IV",
            body=(
                f"Responsible: {plan.responsible_person}. Review interval: {plan.review_interval}"
            ),
        ),
    ]
    return RegulatoryReport(
        framework=FRAMEWORK,
        template="art72_report",
        title=f"Post-market monitoring report: {system.name} {system.version}",
        system=system,
        monitors=summaries,
        sections=sections,
        period_start=period_start,
        period_end=period_end,
        audit=None if audit is None else audit.to_dict(),
    )
