"""Classification metrics and their representation as bounded observations.

Every supported metric is the mean of a binary outcome over an eligible
subset of cases. Sensitivity, for example, is the mean of ``y_pred == 1``
over the cases with ``y_true == 1``. Writing metrics this way lets the
sequential tests in :mod:`anywatch.sequential` monitor them directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch._utils.validation import as_binary_array, as_label_array
from anywatch.exceptions import ValidationError

__all__ = [
    "METRICS",
    "ConfusionCounts",
    "MetricSpec",
    "confusion_counts",
    "get_metric",
    "metric_observations",
    "subgroup_metrics",
]

_BoolArray = npt.NDArray[np.bool_]
_Selector = Callable[[npt.NDArray[np.int8], npt.NDArray[np.int8]], _BoolArray]


@dataclass(frozen=True)
class MetricSpec:
    """Definition of a metric as the mean of a binary outcome.

    Attributes
    ----------
    name:
        Metric name.
    eligible:
        Function of ``(y_true, y_pred)`` returning the mask of cases that
        enter the metric.
    outcome:
        Function of ``(y_true, y_pred)`` returning the binary outcome.
    alternative:
        Direction that indicates a problem. ``"less"`` means that low values
        are bad, ``"greater"`` means that high values are bad.
    description:
        One line description used in reports.
    """

    name: str
    eligible: _Selector
    outcome: _Selector
    alternative: Alternative
    description: str


def _all(y_true: npt.NDArray[np.int8], y_pred: npt.NDArray[np.int8]) -> _BoolArray:
    return np.ones(y_true.shape, dtype=bool)


METRICS: dict[str, MetricSpec] = {
    spec.name: spec
    for spec in (
        MetricSpec(
            "sensitivity",
            lambda t, p: t == 1,
            lambda t, p: p == 1,
            "less",
            "Proportion of positive cases flagged by the model (recall).",
        ),
        MetricSpec(
            "specificity",
            lambda t, p: t == 0,
            lambda t, p: p == 0,
            "less",
            "Proportion of negative cases cleared by the model.",
        ),
        MetricSpec(
            "ppv",
            lambda t, p: p == 1,
            lambda t, p: t == 1,
            "less",
            "Proportion of positive predictions that are correct (precision).",
        ),
        MetricSpec(
            "npv",
            lambda t, p: p == 0,
            lambda t, p: t == 0,
            "less",
            "Proportion of negative predictions that are correct.",
        ),
        MetricSpec(
            "accuracy",
            _all,
            lambda t, p: t == p,
            "less",
            "Proportion of all cases classified correctly.",
        ),
        MetricSpec(
            "error_rate",
            _all,
            lambda t, p: t != p,
            "greater",
            "Proportion of all cases classified incorrectly.",
        ),
        MetricSpec(
            "false_negative_rate",
            lambda t, p: t == 1,
            lambda t, p: p == 0,
            "greater",
            "Proportion of positive cases missed by the model.",
        ),
        MetricSpec(
            "false_positive_rate",
            lambda t, p: t == 0,
            lambda t, p: p == 1,
            "greater",
            "Proportion of negative cases flagged by the model.",
        ),
    )
}


def get_metric(name: str) -> MetricSpec:
    """Return the :class:`MetricSpec` called ``name``."""
    try:
        return METRICS[name]
    except KeyError:
        raise ValidationError(
            f"Unknown metric {name!r}. Available metrics: {sorted(METRICS)}."
        ) from None


def _check_pair(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int8]]:
    t = as_binary_array(y_true, "y_true")
    p = as_binary_array(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValidationError(
            f"y_true and y_pred must have the same length, got {t.size} and {p.size}."
        )
    return t, p


def metric_observations(
    metric: str, y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[_BoolArray, npt.NDArray[np.float64]]:
    """Translate labels and predictions into observations for ``metric``.

    Returns
    -------
    mask:
        Boolean mask of the cases that enter the metric.
    outcomes:
        Binary outcome for every case, as floats. Only entries where ``mask``
        is true are meaningful.

    Examples
    --------
    >>> mask, outcome = metric_observations("sensitivity", [1, 0, 1], [1, 1, 0])
    >>> mask.tolist(), outcome[mask].tolist()
    ([True, False, True], [1.0, 0.0])
    """
    spec = get_metric(metric)
    t, p = _check_pair(y_true, y_pred)
    return spec.eligible(t, p), spec.outcome(t, p).astype(np.float64)


@dataclass(frozen=True)
class ConfusionCounts:
    """Counts of a binary confusion matrix with derived metrics.

    Metrics whose denominator is zero are reported as NaN.
    """

    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @staticmethod
    def _ratio(num: int, den: int) -> float:
        return num / den if den else math.nan

    @property
    def n(self) -> int:
        """Total number of cases."""
        return self.tp + self.fp + self.tn + self.fn

    @property
    def sensitivity(self) -> float:
        """TP / (TP + FN)."""
        return self._ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float:
        """TN / (TN + FP)."""
        return self._ratio(self.tn, self.tn + self.fp)

    @property
    def ppv(self) -> float:
        """TP / (TP + FP)."""
        return self._ratio(self.tp, self.tp + self.fp)

    @property
    def npv(self) -> float:
        """TN / (TN + FN)."""
        return self._ratio(self.tn, self.tn + self.fn)

    @property
    def accuracy(self) -> float:
        """(TP + TN) / n."""
        return self._ratio(self.tp + self.tn, self.n)

    @property
    def error_rate(self) -> float:
        """(FP + FN) / n."""
        return self._ratio(self.fp + self.fn, self.n)

    @property
    def false_negative_rate(self) -> float:
        """FN / (TP + FN)."""
        return self._ratio(self.fn, self.tp + self.fn)

    @property
    def false_positive_rate(self) -> float:
        """FP / (TN + FP)."""
        return self._ratio(self.fp, self.tn + self.fp)

    def metric(self, name: str) -> float:
        """Return the metric called ``name``."""
        get_metric(name)
        return float(getattr(self, name))

    def __add__(self, other: ConfusionCounts) -> ConfusionCounts:
        return ConfusionCounts(
            self.tp + other.tp, self.fp + other.fp, self.tn + other.tn, self.fn + other.fn
        )

    def to_dict(self) -> dict[str, Any]:
        """Return counts and all metrics as a dictionary."""
        out: dict[str, Any] = asdict(self)
        out["n"] = self.n
        for name in METRICS:
            value = self.metric(name)
            out[name] = None if math.isnan(value) else value
        return out


def confusion_counts(y_true: ArrayLike, y_pred: ArrayLike) -> ConfusionCounts:
    """Count true and false positives and negatives.

    Examples
    --------
    >>> confusion_counts([1, 1, 0, 0], [1, 0, 0, 1])
    ConfusionCounts(tp=1, fp=1, tn=1, fn=1)
    """
    t, p = _check_pair(y_true, y_pred)
    return ConfusionCounts(
        tp=int(np.sum((t == 1) & (p == 1))),
        fp=int(np.sum((t == 0) & (p == 1))),
        tn=int(np.sum((t == 0) & (p == 0))),
        fn=int(np.sum((t == 1) & (p == 0))),
    )


def subgroup_metrics(
    y_true: ArrayLike, y_pred: ArrayLike, groups: ArrayLike
) -> dict[str, ConfusionCounts]:
    """Compute :class:`ConfusionCounts` separately for every subgroup.

    Examples
    --------
    >>> out = subgroup_metrics([1, 1, 0, 1], [1, 0, 0, 1], ["a", "a", "b", "b"])
    >>> out["a"].sensitivity, out["b"].sensitivity
    (0.5, 1.0)
    """
    t, p = _check_pair(y_true, y_pred)
    labels = as_label_array(groups, t.size, "groups")
    return {
        str(g): confusion_counts(t[labels == g], p[labels == g])
        for g in dict.fromkeys(labels.tolist())
    }
