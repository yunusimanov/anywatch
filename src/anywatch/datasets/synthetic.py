"""Synthetic data streams for examples, tests and power simulations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from anywatch.exceptions import ValidationError

__all__ = ["ClassificationStream", "make_classification_stream", "make_feature_stream"]


@dataclass(frozen=True)
class ClassificationStream:
    """A labelled stream of binary predictions.

    Attributes
    ----------
    y_true:
        Reference labels.
    y_pred:
        Model predictions.
    group:
        Subgroup label of every case.
    change_point:
        Index of the first case generated after the change, or ``None``.
    """

    y_true: npt.NDArray[np.int8]
    y_pred: npt.NDArray[np.int8]
    group: npt.NDArray[np.str_]
    change_point: int | None

    def __len__(self) -> int:
        return int(self.y_true.size)


def _per_group(
    value: float | Mapping[str, float], groups: Sequence[str], name: str
) -> dict[str, float]:
    if isinstance(value, Mapping):
        missing = set(groups) - set(value)
        if missing:
            raise ValidationError(f"{name} is missing groups {sorted(missing)}.")
        out = {g: float(value[g]) for g in groups}
    else:
        out = {g: float(value) for g in groups}
    if any(not 0.0 <= v <= 1.0 for v in out.values()):
        raise ValidationError(f"{name} values must lie in [0, 1].")
    return out


def make_classification_stream(
    n: int,
    groups: Sequence[str] = ("all",),
    prevalence: float = 0.2,
    sensitivity: float | Mapping[str, float] = 0.92,
    specificity: float | Mapping[str, float] = 0.90,
    group_probs: Sequence[float] | None = None,
    change_point: int | None = None,
    post_change_sensitivity: float | Mapping[str, float] | None = None,
    post_change_specificity: float | Mapping[str, float] | None = None,
    seed: int | np.random.Generator | None = None,
) -> ClassificationStream:
    """Simulate a stream of cases from a binary classifier.

    Parameters
    ----------
    n:
        Number of cases.
    groups:
        Subgroup labels.
    prevalence:
        Probability that a case is positive.
    sensitivity, specificity:
        Operating characteristics before the change, either one value or one
        value per group.
    group_probs:
        Probability of each group. Uniform by default.
    change_point:
        Index from which the post-change characteristics apply.
    post_change_sensitivity, post_change_specificity:
        Operating characteristics after the change. Unchanged by default.
    seed:
        Seed or generator for reproducibility.

    Examples
    --------
    >>> stream = make_classification_stream(1000, groups=["a", "b"], seed=0)
    >>> len(stream)
    1000
    """
    if n < 1:
        raise ValidationError("n must be positive.")
    if not 0.0 < prevalence < 1.0:
        raise ValidationError("prevalence must lie strictly between 0 and 1.")
    labels = [str(g) for g in groups]
    if not labels:
        raise ValidationError("groups must not be empty.")
    rng = np.random.default_rng(seed)
    probs = None if group_probs is None else np.asarray(group_probs, dtype=float)
    if probs is not None and (probs.size != len(labels) or not np.isclose(probs.sum(), 1.0)):
        raise ValidationError("group_probs must have one entry per group and sum to one.")
    group = rng.choice(np.asarray(labels), size=n, p=probs)
    y_true = rng.binomial(1, prevalence, size=n).astype(np.int8)

    sens = _per_group(sensitivity, labels, "sensitivity")
    spec = _per_group(specificity, labels, "specificity")
    sens_after = (
        sens
        if post_change_sensitivity is None
        else _per_group(post_change_sensitivity, labels, "post_change_sensitivity")
    )
    spec_after = (
        spec
        if post_change_specificity is None
        else _per_group(post_change_specificity, labels, "post_change_specificity")
    )
    if change_point is not None and not 0 <= change_point <= n:
        raise ValidationError("change_point must lie in [0, n].")
    after = np.zeros(n, dtype=bool) if change_point is None else np.arange(n) >= change_point

    p_flag = np.empty(n)
    for g in labels:
        in_g = group == g
        pos = y_true == 1
        p_flag[in_g & pos & ~after] = sens[g]
        p_flag[in_g & pos & after] = sens_after[g]
        p_flag[in_g & ~pos & ~after] = 1.0 - spec[g]
        p_flag[in_g & ~pos & after] = 1.0 - spec_after[g]
    y_pred = rng.binomial(1, p_flag).astype(np.int8)
    return ClassificationStream(y_true, y_pred, group.astype(str), change_point)


def make_feature_stream(
    n: int,
    change_point: int | None = None,
    shift: float = 0.5,
    scale: float = 1.0,
    seed: int | np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """Simulate a normally distributed feature whose mean shifts at ``change_point``.

    Examples
    --------
    >>> x = make_feature_stream(100, change_point=50, shift=2.0, seed=0)
    >>> bool(x[50:].mean() > x[:50].mean())
    True
    """
    if n < 1:
        raise ValidationError("n must be positive.")
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, scale, size=n)
    if change_point is not None:
        if not 0 <= change_point <= n:
            raise ValidationError("change_point must lie in [0, n].")
        x[change_point:] += shift
    return x
