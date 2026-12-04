"""Input validation helpers."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch.exceptions import ValidationError

__all__ = [
    "as_binary_array",
    "as_float_array",
    "as_label_array",
    "check_alpha",
    "check_alternative",
    "check_open_unit",
    "check_positive_int",
    "check_unit_interval_array",
]

_ALTERNATIVES = ("less", "greater", "two-sided")


def check_alpha(alpha: float, name: str = "alpha") -> float:
    """Return ``alpha`` as a float after checking that it lies in (0, 1)."""
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValidationError(f"{name} must lie strictly between 0 and 1, got {alpha!r}.")
    return value


def check_open_unit(value: float, name: str) -> float:
    """Return ``value`` as a float after checking that it lies in (0, 1)."""
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result < 1.0:
        raise ValidationError(f"{name} must lie strictly between 0 and 1, got {value!r}.")
    return result


def check_positive_int(value: int, name: str) -> int:
    """Return ``value`` as an int after checking that it is at least one."""
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValidationError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def check_alternative(alternative: str) -> Alternative:
    """Check that ``alternative`` is one of ``less``, ``greater`` or ``two-sided``."""
    if alternative not in _ALTERNATIVES:
        raise ValidationError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}.")
    return cast(Alternative, alternative)


def as_float_array(x: ArrayLike, name: str = "x") -> npt.NDArray[np.float64]:
    """Convert ``x`` to a one dimensional array of finite floats."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric.") from exc
    arr = np.atleast_1d(arr)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one dimensional, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} contains NaN or infinite values.")
    return arr


def check_unit_interval_array(x: ArrayLike, name: str = "x") -> npt.NDArray[np.float64]:
    """Convert ``x`` to floats and check that every value lies in [0, 1]."""
    arr = as_float_array(x, name)
    if arr.size and (arr.min() < 0.0 or arr.max() > 1.0):
        raise ValidationError(f"{name} must lie in [0, 1]. Rescale bounded data before monitoring.")
    return arr


def as_binary_array(x: ArrayLike, name: str) -> npt.NDArray[np.int8]:
    """Convert ``x`` to a one dimensional array of zeros and ones."""
    arr = np.atleast_1d(np.asarray(x))
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one dimensional, got shape {arr.shape}.")
    if arr.dtype == bool:
        return arr.astype(np.int8)
    try:
        values = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must contain only 0 and 1.") from exc
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValidationError(f"{name} must contain only 0 and 1.")
    return values.astype(np.int8)


def as_label_array(x: ArrayLike, n: int, name: str = "group") -> npt.NDArray[np.str_]:
    """Convert ``x`` to an array of ``n`` string labels."""
    arr = np.atleast_1d(np.asarray(x))
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one dimensional, got shape {arr.shape}.")
    if arr.shape[0] != n:
        raise ValidationError(f"{name} has length {arr.shape[0]}, expected {n}.")
    return arr.astype(str)
