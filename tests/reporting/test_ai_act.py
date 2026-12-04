from __future__ import annotations

import json
from pathlib import Path

import pytest

from anywatch.exceptions import ValidationError
from anywatch.reporting import AuditTrail, PostMarketMonitoringPlan, SystemInfo, build_art72_report

PLAN = PostMarketMonitoringPlan(
    data_sources=["Radiologist confirmed reads"],
    collection_frequency="Daily",
    responsible_person="Head of Clinical Safety",
    other_systems="PACS worklist prioritisation",
)


def test_report_structure(system: SystemInfo, monitors: list[object], audit: AuditTrail) -> None:
    report = build_art72_report(
        system,
        monitors,
        PLAN,
        audit=audit,
        period_start="2026-01-01",
        period_end="2026-03-31",
        notes=["Reviewed by the safety board."],
    )
    data = report.to_dict()
    assert data["overall_status"] == "alarm"
    assert "Article 72" in data["framework"]
    references = [s["reference"] for s in data["sections"]]
    assert "Article 72(1)" in references
    assert "Article 73" in references
    assert "Article 20" in references
    assert data["period"] == {"start": "2026-01-01", "end": "2026-03-31"}
    assert data["audit"]["verified"] is True
    assert len(data["alarms"]) >= 1
    assert data["sections"][1]["items"][-1]["data_source"].startswith("Other AI systems")


def test_quiet_report_conclusion(system: SystemInfo, quiet_monitors: list[object]) -> None:
    report = build_art72_report(system, quiet_monitors, PLAN)
    assert report.overall_status == "no_alarm"
    conclusion = report.sections[5].body
    assert "not proof of conformity" in conclusion


def test_markdown(system: SystemInfo, monitors: list[object], audit: AuditTrail) -> None:
    text = build_art72_report(system, monitors, PLAN, audit=audit).to_markdown()
    assert text.startswith("# Post-market monitoring report")
    assert "**ALARM**" in text
    assert "## Audit trail" in text
    assert "Prioritise suspected pneumothorax \\| urgent review" in text
    for line in text.splitlines():
        if line.startswith("|"):
            assert line.endswith("|")


def test_html_escapes(system: SystemInfo, monitors: list[object]) -> None:
    hostile = SystemInfo(**{**system.to_dict(), "name": "<script>x</script>"})
    html = build_art72_report(hostile, monitors, PLAN).to_html()
    assert html.startswith("<!DOCTYPE html>")
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html


def test_json_is_valid(system: SystemInfo, monitors: list[object]) -> None:
    data = json.loads(build_art72_report(system, monitors, PLAN).to_json())
    assert data["system"]["name"] == system.name


@pytest.mark.parametrize("suffix", [".md", ".html", ".json"])
def test_save(system: SystemInfo, monitors: list[object], tmp_path: Path, suffix: str) -> None:
    path = build_art72_report(system, monitors, PLAN).save(tmp_path / f"report{suffix}")
    assert path.read_text(encoding="utf-8")


def test_save_unknown_suffix(system: SystemInfo, monitors: list[object], tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        build_art72_report(system, monitors, PLAN).save(tmp_path / "report.pdf")


def test_plan_to_dict() -> None:
    assert PLAN.to_dict()["collection_frequency"] == "Daily"
