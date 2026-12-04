from __future__ import annotations

from anywatch.reporting import ModificationProtocol, SystemInfo, build_pccp_report

PROTOCOL = ModificationProtocol(
    description_of_modifications="Periodic re-training on new site data.",
    data_management="Sequestered test sets per site.",
    retraining="Same architecture, updated weights.",
    performance_evaluation="Anytime-valid monitoring of sensitivity per site.",
    update_procedures="Staged roll-out with user notification.",
    impact_assessment="Benefits outweigh risks if acceptance criteria hold.",
    acceptance_criteria=["Sensitivity >= 0.90 at every site"],
)


def test_pccp_components(system: SystemInfo, monitors: list[object]) -> None:
    report = build_pccp_report(system, monitors, PROTOCOL, period_end="2026-06-30")
    data = report.to_dict()
    titles = [s["title"] for s in data["sections"]]
    assert titles[0] == "Description of modifications"
    assert titles[-1] == "Impact assessment"
    assert any("re-training" in t for t in titles)
    references = {s["reference"] for s in data["sections"]}
    assert references == {"PCCP component 1", "PCCP component 2", "PCCP component 3"}
    assert "not met" in report.sections[5].body


def test_pccp_quiet(system: SystemInfo, quiet_monitors: list[object]) -> None:
    report = build_pccp_report(system, quiet_monitors, PROTOCOL)
    assert "are met" in report.sections[5].body


def test_pccp_renderings(system: SystemInfo, monitors: list[object]) -> None:
    report = build_pccp_report(system, monitors, PROTOCOL)
    assert "Predetermined Change Control Plan" in report.to_markdown()
    assert "<h2>1. Description of modifications</h2>" in report.to_html()
    assert report.to_json().startswith("{")
    assert PROTOCOL.to_dict()["acceptance_criteria"] == ["Sensitivity >= 0.90 at every site"]
