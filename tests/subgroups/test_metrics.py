from __future__ import annotations

import math

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.subgroups import (
    METRICS,
    ConfusionCounts,
    confusion_counts,
    get_metric,
    metric_observations,
    subgroup_metrics,
)

Y_TRUE = [1, 1, 1, 0, 0, 0, 1, 0]
Y_PRED = [1, 1, 0, 0, 1, 0, 1, 0]


def test_confusion_counts() -> None:
    counts = confusion_counts(Y_TRUE, Y_PRED)
    assert counts == ConfusionCounts(tp=3, fp=1, tn=3, fn=1)
    assert counts.n == 8
    assert counts.sensitivity == pytest.approx(0.75)
    assert counts.specificity == pytest.approx(0.75)
    assert counts.ppv == pytest.approx(0.75)
    assert counts.npv == pytest.approx(0.75)
    assert counts.accuracy == pytest.approx(0.75)
    assert counts.error_rate == pytest.approx(0.25)
    assert counts.false_negative_rate == pytest.approx(0.25)
    assert counts.false_positive_rate == pytest.approx(0.25)


def test_undefined_metric_is_nan() -> None:
    counts = confusion_counts([0, 0], [0, 0])
    assert math.isnan(counts.sensitivity)
    assert counts.to_dict()["sensitivity"] is None


def test_counts_add() -> None:
    a = ConfusionCounts(1, 2, 3, 4)
    assert (a + a).tp == 2


@pytest.mark.parametrize("name", sorted(METRICS))
def test_observations_match_counts(name: str) -> None:
    mask, outcome = metric_observations(name, Y_TRUE, Y_PRED)
    assert float(outcome[mask].mean()) == pytest.approx(
        confusion_counts(Y_TRUE, Y_PRED).metric(name)
    )


def test_bool_inputs_accepted() -> None:
    mask, _ = metric_observations("sensitivity", np.array([True, False]), np.array([True, True]))
    assert mask.tolist() == [True, False]


def test_subgroup_metrics() -> None:
    out = subgroup_metrics(Y_TRUE, Y_PRED, ["a"] * 4 + ["b"] * 4)
    assert list(out) == ["a", "b"]
    assert out["a"] + out["b"] == confusion_counts(Y_TRUE, Y_PRED)


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [([0, 2], [0, 1]), ([0, 1], [0]), (["x", "y"], [0, 1])],
)
def test_invalid_labels(y_true: list[object], y_pred: list[object]) -> None:
    with pytest.raises(ValidationError):
        confusion_counts(y_true, y_pred)  # type: ignore[arg-type]


def test_unknown_metric() -> None:
    with pytest.raises(ValidationError, match="Unknown metric"):
        get_metric("auc")
