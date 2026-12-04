from __future__ import annotations

import copy

import pytest

from anywatch.exceptions import ReportValidationError
from anywatch.reporting import (
    PostMarketMonitoringPlan,
    SystemInfo,
    build_art72_report,
    load_schema,
    validate_report,
)


@pytest.fixture
def report_dict(system: SystemInfo, monitors: list[object]) -> dict[str, object]:
    plan = PostMarketMonitoringPlan(["feedback"], "Weekly", "QA lead")
    return build_art72_report(system, monitors, plan).to_dict()


def test_schema_loads() -> None:
    schema = load_schema()
    assert schema["type"] == "object"
    assert "monitors" in schema["required"]


def test_valid_report_passes(report_dict: dict[str, object]) -> None:
    validate_report(report_dict)


def test_missing_field(report_dict: dict[str, object]) -> None:
    broken = copy.deepcopy(report_dict)
    del broken["system"]
    with pytest.raises(ReportValidationError, match="system"):
        validate_report(broken)


def test_wrong_type(report_dict: dict[str, object]) -> None:
    broken = copy.deepcopy(report_dict)
    broken["monitors"][0]["n"] = "many"  # type: ignore[index]
    with pytest.raises(ReportValidationError, match="expected type"):
        validate_report(broken)


def test_bool_is_not_integer(report_dict: dict[str, object]) -> None:
    broken = copy.deepcopy(report_dict)
    broken["monitors"][0]["n"] = True  # type: ignore[index]
    with pytest.raises(ReportValidationError):
        validate_report(broken)


def test_enum(report_dict: dict[str, object]) -> None:
    broken = copy.deepcopy(report_dict)
    broken["overall_status"] = "fine"
    with pytest.raises(ReportValidationError, match="not one of"):
        validate_report(broken)
