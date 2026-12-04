from __future__ import annotations

import numpy as np
import pytest

from anywatch.datasets import make_classification_stream
from anywatch.drift import PerformanceDegradationDetector, QuantileDriftDetector
from anywatch.reporting import AuditTrail, SystemInfo
from anywatch.subgroups import SubgroupMonitor


@pytest.fixture
def system() -> SystemInfo:
    return SystemInfo(
        name="Chest X-ray triage",
        version="2.1.0",
        provider="Example Health Ltd",
        intended_purpose="Prioritise suspected pneumothorax | urgent review",
        deployment_context="Two hospital sites",
        contact="safety@example.org",
        identifier="EX-0001",
    )


@pytest.fixture
def monitors() -> list[object]:
    stream = make_classification_stream(
        4000,
        groups=["a", "b"],
        prevalence=0.3,
        sensitivity={"a": 0.95, "b": 0.8},
        seed=2,
    )
    subgroup = SubgroupMonitor("sensitivity", 0.9, ["a", "b"])
    subgroup.update(stream.y_true, stream.y_pred, stream.group)
    rng = np.random.default_rng(0)
    drift = QuantileDriftDetector(rng.normal(size=3000), name="age")
    drift.update(rng.normal(size=300))
    perf = PerformanceDegradationDetector(0.9, tolerance=0.02, name="accuracy")
    perf.update((stream.y_true == stream.y_pred).astype(float))
    return [subgroup, drift, perf]


@pytest.fixture
def quiet_monitors() -> list[object]:
    perf = PerformanceDegradationDetector(0.9, name="accuracy")
    perf.update(np.ones(50))
    return [perf]


@pytest.fixture
def audit() -> AuditTrail:
    trail = AuditTrail()
    trail.record("monitor_created", metric="sensitivity")
    trail.record("data_processed", n=4000)
    return trail
