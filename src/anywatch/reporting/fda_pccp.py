"""Performance report for a Predetermined Change Control Plan (PCCP).

The FDA guidance *Marketing Submission Recommendations for a Predetermined
Change Control Plan for Artificial Intelligence-Enabled Device Software
Functions* (final guidance, December 2024) describes three components of a
PCCP: a Description of Modifications, a Modification Protocol and an Impact
Assessment. The Modification Protocol covers data management practices,
re-training practices, performance evaluation protocols and update
procedures, including real-world performance monitoring.

The report produced here documents the performance evaluation part with the
statistical evidence from anywatch monitors, next to the textual
descriptions supplied by the manufacturer.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from anywatch._utils.typing import SupportsSummary
from anywatch.reporting.audit import (
    AuditTrail,
    RegulatoryReport,
    ReportSection,
    SystemInfo,
    collect_summaries,
)

__all__ = ["ModificationProtocol", "build_pccp_report"]

FRAMEWORK = "FDA Predetermined Change Control Plan for AI-enabled device software functions"


@dataclass(frozen=True)
class ModificationProtocol:
    """Textual PCCP components supplied by the manufacturer.

    Attributes
    ----------
    description_of_modifications:
        The planned modifications covered by the PCCP.
    data_management:
        Data management practices for training and test data.
    retraining:
        Re-training practices.
    performance_evaluation:
        Performance evaluation protocol, including the statistical plan.
    update_procedures:
        How updates are rolled out and communicated to users.
    impact_assessment:
        Assessment of benefits and risks of the planned modifications.
    acceptance_criteria:
        Explicit, testable acceptance criteria.
    """

    description_of_modifications: str
    data_management: str
    retraining: str
    performance_evaluation: str
    update_procedures: str
    impact_assessment: str
    acceptance_criteria: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the protocol as a dictionary."""
        return asdict(self)


def build_pccp_report(
    system: SystemInfo,
    monitors: Iterable[SupportsSummary],
    protocol: ModificationProtocol,
    audit: AuditTrail | None = None,
    period_start: str | None = None,
    period_end: str | None = None,
) -> RegulatoryReport:
    """Assemble a PCCP performance evaluation report.

    Parameters
    ----------
    system:
        Identification of the device software function.
    monitors:
        Monitors whose ``summary()`` provides the statistical evidence.
    protocol:
        Textual PCCP components.
    audit:
        Optional audit trail. Its integrity is verified and reported.
    period_start, period_end:
        Period covered by the report, as ISO 8601 dates.

    Returns
    -------
    RegulatoryReport
    """
    summaries = collect_summaries(monitors)
    any_alarm = any(m["alarm"] for m in summaries)
    verdict = (
        "One or more acceptance criteria were not met: at least one monitor rejected its "
        "null hypothesis of acceptable performance. Under the update procedures the "
        "modification must not be implemented, or must be rolled back, until the cause is "
        "resolved."
        if any_alarm
        else "No monitor rejected its null hypothesis of acceptable performance at the "
        "stated error levels. Acceptance criteria based on these monitors are met for the "
        "reporting period."
    )
    sections = [
        ReportSection(
            title="Description of modifications",
            reference="PCCP component 1",
            body=protocol.description_of_modifications,
        ),
        ReportSection(
            title="Modification protocol: data management practices",
            reference="PCCP component 2",
            body=protocol.data_management,
        ),
        ReportSection(
            title="Modification protocol: re-training practices",
            reference="PCCP component 2",
            body=protocol.retraining,
        ),
        ReportSection(
            title="Modification protocol: performance evaluation",
            reference="PCCP component 2",
            body=protocol.performance_evaluation,
            items=[{"acceptance_criterion": c} for c in protocol.acceptance_criteria],
        ),
        ReportSection(
            title="Real-world performance evidence",
            reference="PCCP component 2",
            body=(
                "Results of anytime-valid monitors. Each guarantee holds uniformly over "
                "time, so the evaluation may be repeated as data accrue."
            ),
            items=[
                {
                    "monitor": m["name"],
                    "hypothesis": m.get("hypothesis", ""),
                    "guarantee": m["guarantee"],
                    "observations": m["n"],
                    "alarm": m["alarm"],
                }
                for m in summaries
            ],
        ),
        ReportSection(
            title="Evaluation against acceptance criteria",
            reference="PCCP component 2",
            body=verdict,
            items=[
                {"source": a["source"], "time": a["time"], "message": a["message"]}
                for m in summaries
                for a in m["alarms"]
            ],
        ),
        ReportSection(
            title="Modification protocol: update procedures",
            reference="PCCP component 2",
            body=protocol.update_procedures,
        ),
        ReportSection(
            title="Impact assessment",
            reference="PCCP component 3",
            body=protocol.impact_assessment,
        ),
    ]
    return RegulatoryReport(
        framework=FRAMEWORK,
        template="pccp_report",
        title=f"PCCP performance evaluation report: {system.name} {system.version}",
        system=system,
        monitors=summaries,
        sections=sections,
        period_start=period_start,
        period_end=period_end,
        audit=None if audit is None else audit.to_dict(),
    )
