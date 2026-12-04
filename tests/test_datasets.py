from __future__ import annotations

import numpy as np
import pytest

from anywatch.datasets import make_classification_stream, make_feature_stream
from anywatch.exceptions import ValidationError
from anywatch.subgroups import subgroup_metrics


def test_operating_characteristics_are_respected() -> None:
    stream = make_classification_stream(
        40000,
        groups=["a", "b"],
        prevalence=0.4,
        sensitivity={"a": 0.95, "b": 0.7},
        specificity=0.9,
        seed=0,
    )
    counts = subgroup_metrics(stream.y_true, stream.y_pred, stream.group)
    assert counts["a"].sensitivity == pytest.approx(0.95, abs=0.015)
    assert counts["b"].sensitivity == pytest.approx(0.7, abs=0.02)
    assert counts["a"].specificity == pytest.approx(0.9, abs=0.015)
    assert stream.y_true.mean() == pytest.approx(0.4, abs=0.015)


def test_change_point() -> None:
    stream = make_classification_stream(
        20000,
        sensitivity=0.95,
        change_point=10000,
        post_change_sensitivity=0.6,
        post_change_specificity=0.5,
        seed=1,
    )
    before = stream.y_pred[:10000][stream.y_true[:10000] == 1].mean()
    after = stream.y_pred[10000:][stream.y_true[10000:] == 1].mean()
    assert before > 0.9 > 0.7 > after
    assert stream.change_point == 10000


def test_group_probs() -> None:
    stream = make_classification_stream(10000, groups=["a", "b"], group_probs=[0.9, 0.1], seed=2)
    assert np.mean(stream.group == "a") == pytest.approx(0.9, abs=0.02)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 0},
        {"n": 10, "prevalence": 1.0},
        {"n": 10, "groups": []},
        {"n": 10, "groups": ["a"], "group_probs": [0.5, 0.5]},
        {"n": 10, "groups": ["a", "b"], "sensitivity": {"a": 0.9}},
        {"n": 10, "sensitivity": 1.5},
        {"n": 10, "change_point": 20},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_classification_stream(**kwargs)  # type: ignore[arg-type]


def test_feature_stream() -> None:
    x = make_feature_stream(1000, change_point=500, shift=3.0, seed=0)
    assert x[500:].mean() - x[:500].mean() == pytest.approx(3.0, abs=0.3)
    with pytest.raises(ValidationError):
        make_feature_stream(0)
    with pytest.raises(ValidationError):
        make_feature_stream(10, change_point=11)
