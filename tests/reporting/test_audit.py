from __future__ import annotations

import json
import math

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.reporting import AuditTrail, ReportSection, collect_summaries
from anywatch.reporting.audit import to_jsonable


def test_hash_chain_verifies(audit: AuditTrail) -> None:
    assert len(audit) == 2
    assert audit.verify()
    assert audit.entries[1]["previous_hash"] == audit.entries[0]["hash"]
    assert audit.head == audit.entries[-1]["hash"]


def test_tampering_is_detected(audit: AuditTrail) -> None:
    entries = audit.entries
    entries[0]["details"]["metric"] = "specificity"
    assert not AuditTrail.from_entries(entries).verify()


def test_reordering_is_detected(audit: AuditTrail) -> None:
    entries = list(reversed(audit.entries))
    assert not AuditTrail.from_entries(entries).verify()


def test_roundtrip_json(audit: AuditTrail) -> None:
    data = json.loads(audit.to_json())
    assert data["verified"] is True
    assert AuditTrail.from_entries(data["entries"]).verify()


def test_empty_trail() -> None:
    trail = AuditTrail()
    assert trail.verify()
    assert trail.head == AuditTrail.GENESIS
    with pytest.raises(ValidationError):
        trail.record("")


def test_to_jsonable() -> None:
    value = {"a": np.float64(1.5), "b": [math.nan, math.inf, -math.inf], "c": (np.int64(2),)}
    assert to_jsonable(value) == {"a": 1.5, "b": [None, "inf", "-inf"], "c": [2]}


def test_section_to_dict() -> None:
    section = ReportSection("Title", items=[{"x": math.nan}])
    assert section.to_dict()["items"] == [{"x": None}]


def test_collect_summaries_requires_summary() -> None:
    with pytest.raises(ValidationError):
        collect_summaries([object()])  # type: ignore[list-item]
