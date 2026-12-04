from __future__ import annotations

import numpy as np
import pytest

from anywatch.datasets import make_classification_stream
from anywatch.exceptions import UnknownGroupError, ValidationError
from anywatch.subgroups import SubgroupMonitor


def _stream(seed: int = 0):  # type: ignore[no-untyped-def]
    return make_classification_stream(
        8000,
        groups=["a", "b", "c"],
        prevalence=0.3,
        sensitivity={"a": 0.96, "b": 0.95, "c": 0.80},
        seed=seed,
    )


def test_flags_only_the_weak_group() -> None:
    stream = _stream()
    monitor = SubgroupMonitor("sensitivity", target=0.9, groups=["a", "b", "c"])
    alarms = monitor.update(stream.y_true, stream.y_pred, stream.group)
    assert [a.source for a in alarms] == ["sensitivity[c]"]
    assert monitor.any_alarm
    status = {s.group: s for s in monitor.status()}
    assert status["c"].alarm
    assert not status["a"].alarm
    assert status["c"].ci_upper < 0.9
    assert status["a"].ci_lower <= 0.96 <= status["a"].ci_upper
    assert monitor.ebh_discoveries() == ["c"]


def test_streaming_equals_batch() -> None:
    stream = _stream(1)
    batch = SubgroupMonitor("sensitivity", 0.9, ["a", "b", "c"])
    batch.update(stream.y_true, stream.y_pred, stream.group)
    online = SubgroupMonitor("sensitivity", 0.9, ["a", "b", "c"])
    for start in range(0, len(stream), 250):
        sl = slice(start, start + 250)
        online.update(stream.y_true[sl], stream.y_pred[sl], stream.group[sl])
    assert [s.to_dict()["evalue"] for s in batch.status()] == pytest.approx(
        [s.to_dict()["evalue"] for s in online.status()]
    )
    assert len(online.alarms) == len(batch.alarms) == 1


def test_alarm_only_once_per_group() -> None:
    monitor = SubgroupMonitor("sensitivity", 0.9, ["x"])
    y = np.ones(500, dtype=int)
    first = monitor.update(y, np.zeros(500, dtype=int))
    second = monitor.update(y, np.zeros(500, dtype=int))
    assert len(first) == 1
    assert second == []


def test_error_rate_direction(rng: np.random.Generator) -> None:
    monitor = SubgroupMonitor("error_rate", target=0.1, groups=["all"])
    assert monitor.alternative == "greater"
    y_true = rng.binomial(1, 0.5, 2000)
    flip = rng.binomial(1, 0.25, 2000)
    monitor.update(y_true, np.abs(y_true - flip))
    assert monitor.any_alarm
    assert "above" in monitor.alarms[0].message


def test_bonferroni_level() -> None:
    monitor = SubgroupMonitor("accuracy", 0.8, ["a", "b", "c", "d"], alpha=0.1)
    assert monitor.group_alpha == pytest.approx(0.025)
    loose = SubgroupMonitor("accuracy", 0.8, ["a", "b"], alpha=0.1, correction="none")
    assert loose.group_alpha == pytest.approx(0.1)


def test_counts_and_reset() -> None:
    monitor = SubgroupMonitor("specificity", 0.9, ["a"])
    monitor.update([0, 0, 1], [0, 1, 1])
    assert monitor.counts("a").n == 3
    assert monitor.n == 3
    monitor.reset()
    assert monitor.n == 0
    with pytest.raises(UnknownGroupError):
        monitor.counts("zzz")


def test_group_without_eligible_cases() -> None:
    monitor = SubgroupMonitor("sensitivity", 0.9, ["a", "b"])
    monitor.update([0, 0], [0, 0], ["a", "b"])
    status = monitor.status()
    assert status[0].n_cases == 1
    assert status[0].n_eligible == 0
    assert status[0].to_dict()["estimate"] is None


def test_summary_structure() -> None:
    monitor = SubgroupMonitor("sensitivity", 0.9, ["a"], name="triage")
    monitor.update([1, 1, 0], [1, 0, 0])
    summary = monitor.summary()
    assert summary["name"] == "triage"
    assert summary["kind"] == "subgroup_performance"
    assert summary["details"][0]["group"] == "a"
    assert summary["parameters"]["groups"] == ["a"]


def test_validation_errors() -> None:
    with pytest.raises(ValidationError):
        SubgroupMonitor("sensitivity", 0.9, [])
    with pytest.raises(ValidationError):
        SubgroupMonitor("sensitivity", 0.9, ["a"], correction="holm")  # type: ignore[arg-type]
    monitor = SubgroupMonitor("sensitivity", 0.9, ["a", "b"])
    with pytest.raises(ValidationError, match="group is required"):
        monitor.update([1], [1])
    with pytest.raises(UnknownGroupError):
        monitor.update([1], [1], ["c"])
