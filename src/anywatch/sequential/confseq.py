r"""Confidence sequences for the mean of bounded observations.

A :math:`(1 - \alpha)` confidence sequence is a sequence of intervals
:math:`C_1, C_2, \dots` such that

.. math::

    P(\forall t \ge 1: \mu \in C_t) \ge 1 - \alpha.

Unlike a fixed sample confidence interval, the coverage guarantee holds
uniformly over time, so the intervals may be inspected after every
observation and at data dependent stopping times.

Two constructions are provided:

* :class:`EmpiricalBernsteinCS` has a closed form and costs O(1) per
  observation (predictable plug-in empirical Bernstein, Theorem 2 of
  Waudby-Smith and Ramdas, 2024).
* :class:`BettingCS` inverts a grid of hedged betting e-processes. It is
  usually tighter, at a cost of O(grid size) per observation.

References
----------
Waudby-Smith, I. and Ramdas, A. (2024). Estimating means of bounded random
variables by betting. *Journal of the Royal Statistical Society Series B*,
86(1), 1-27.

Howard, S. R., Ramdas, A., McAuliffe, J. and Sekhon, J. (2021). Time-uniform,
nonparametric, nonasymptotic confidence sequences. *The Annals of
Statistics*, 49(2), 1055-1080.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import ArrayLike
from anywatch._utils.validation import (
    check_alpha,
    check_open_unit,
    check_positive_int,
    check_unit_interval_array,
)
from anywatch.exceptions import ValidationError
from anywatch.sequential.evalues import RunningMoments

__all__ = ["BettingCS", "ConfidenceSequence", "EmpiricalBernsteinCS"]


class ConfidenceSequence:
    """Common interface of the confidence sequences in this module."""

    def __init__(
        self,
        alpha: float = 0.05,
        max_bet_fraction: float = 0.5,
        running_intersection: bool = True,
        keep_history: bool = True,
    ) -> None:
        self.alpha = check_alpha(alpha)
        self.max_bet_fraction = check_open_unit(max_bet_fraction, "max_bet_fraction")
        self.running_intersection = bool(running_intersection)
        self.keep_history = bool(keep_history)
        self.reset()

    def reset(self) -> None:
        """Forget all observations."""
        self._moments = RunningMoments()
        self._lower = 0.0
        self._upper = 1.0
        self._lower_history: list[float] = []
        self._upper_history: list[float] = []

    def _plug_in_bet(self) -> float:
        """Predictable plug-in bet size of Waudby-Smith and Ramdas (2024)."""
        t = self._moments.n + 1
        log_term = math.log(2.0 / self.alpha)
        return math.sqrt(2.0 * log_term / (self._moments.variance * t * math.log1p(t)))

    def _interval(self, x: float) -> tuple[float, float]:  # pragma: no cover
        raise NotImplementedError

    def _store(self, lower: float, upper: float) -> None:
        if self.running_intersection:
            lower = max(lower, self._lower)
            upper = min(upper, self._upper)
            if lower > upper:
                # Possible only on the event of probability at most alpha on
                # which coverage fails. Collapse to a point instead of an
                # empty set so that downstream code keeps working.
                lower = upper = 0.5 * (lower + upper)
        self._lower, self._upper = lower, upper
        if self.keep_history:
            self._lower_history.append(lower)
            self._upper_history.append(upper)

    def update(self, x: ArrayLike) -> ConfidenceSequence:
        """Process one observation or an ordered batch with values in [0, 1]."""
        for value in check_unit_interval_array(x, "x"):
            v = float(value)
            lower, upper = self._interval(v)
            self._moments.update(v)
            self._store(lower, upper)
        return self

    @property
    def n(self) -> int:
        """Number of observations processed."""
        return self._moments.n

    @property
    def interval(self) -> tuple[float, float]:
        """Current interval ``(lower, upper)``."""
        return (self._lower, self._upper)

    @property
    def lower(self) -> float:
        """Current lower bound."""
        return self._lower

    @property
    def upper(self) -> float:
        """Current upper bound."""
        return self._upper

    @property
    def width(self) -> float:
        """Current interval width."""
        return self._upper - self._lower

    @property
    def estimate(self) -> float:
        """Sample mean, or NaN before the first observation."""
        if self.n == 0:
            return math.nan
        return self._moments._sum / self.n

    @property
    def history(self) -> npt.NDArray[np.float64]:
        """Array of shape ``(n, 2)`` with the interval after each observation."""
        if not self.keep_history:
            raise ValidationError("History is not stored. Use keep_history=True.")
        return np.column_stack(
            [
                np.asarray(self._lower_history, dtype=np.float64),
                np.asarray(self._upper_history, dtype=np.float64),
            ]
        ).reshape(-1, 2)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the current state."""
        return {
            "method": type(self).__name__,
            "alpha": self.alpha,
            "n": self.n,
            "estimate": None if self.n == 0 else self.estimate,
            "lower": self._lower,
            "upper": self._upper,
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(alpha={self.alpha}, n={self.n}, "
            f"interval=({self._lower:.4f}, {self._upper:.4f}))"
        )


class EmpiricalBernsteinCS(ConfidenceSequence):
    r"""Predictable plug-in empirical Bernstein confidence sequence.

    Parameters
    ----------
    alpha:
        One minus the time-uniform coverage probability.
    max_bet_fraction:
        Upper truncation ``c`` of the bet sizes. Must lie in (0, 1).
    running_intersection:
        Intersect each interval with all previous ones. This keeps validity
        and makes the bounds monotone.
    keep_history:
        Store the interval after every observation.

    Notes
    -----
    With :math:`\psi_E(\lambda) = (-\log(1 - \lambda) - \lambda) / 4` and
    :math:`v_i = 4 (X_i - \hat\mu_{i-1})^2` the interval at time :math:`t` is

    .. math::

        \frac{\sum_i \lambda_i X_i}{\sum_i \lambda_i} \pm
        \frac{\log(2/\alpha) + \sum_i v_i \psi_E(\lambda_i)}{\sum_i \lambda_i}.

    Examples
    --------
    >>> cs = EmpiricalBernsteinCS(alpha=0.05)
    >>> _ = cs.update([1, 1, 0, 1] * 100)
    >>> lower, upper = cs.interval
    >>> lower < 0.75 < upper
    True
    """

    def reset(self) -> None:
        """Forget all observations."""
        super().reset()
        self._sum_lambda = 0.0
        self._sum_lambda_x = 0.0
        self._sum_penalty = 0.0

    def _interval(self, x: float) -> tuple[float, float]:
        lam = min(self._plug_in_bet(), self.max_bet_fraction)
        v = 4.0 * (x - self._moments.mean) ** 2
        psi = (-math.log1p(-lam) - lam) / 4.0
        self._sum_lambda += lam
        self._sum_lambda_x += lam * x
        self._sum_penalty += v * psi
        center = self._sum_lambda_x / self._sum_lambda
        radius = (math.log(2.0 / self.alpha) + self._sum_penalty) / self._sum_lambda
        return max(0.0, center - radius), min(1.0, center + radius)


class BettingCS(ConfidenceSequence):
    r"""Hedged betting confidence sequence computed on a grid.

    Parameters
    ----------
    alpha:
        One minus the time-uniform coverage probability.
    grid_size:
        Number of candidate means in (0, 1). The reported interval is widened
        by one grid step on each side so that it always contains the
        continuous confidence set.
    max_bet_fraction:
        Upper truncation ``c`` of the bet sizes. Must lie in (0, 1).
    theta:
        Weight of the upward bet in the hedged wealth. The default 1/2 gives a
        symmetric interval.
    running_intersection:
        Intersect each confidence set with all previous ones.
    keep_history:
        Store the interval after every observation.

    Notes
    -----
    For each candidate mean :math:`m` the hedged wealth is

    .. math::

        K_t(m) = \theta \prod_{i \le t} (1 + \lambda_i^+(m)(X_i - m))
        + (1 - \theta) \prod_{i \le t} (1 - \lambda_i^-(m)(X_i - m)),

    and the confidence set is :math:`\{m : K_t(m) < 1/\alpha\}`.

    Examples
    --------
    >>> cs = BettingCS(alpha=0.05, grid_size=200)
    >>> _ = cs.update([1, 0, 1, 1] * 100)
    >>> lower, upper = cs.interval
    >>> lower < 0.75 < upper
    True
    """

    def __init__(
        self,
        alpha: float = 0.05,
        grid_size: int = 1000,
        max_bet_fraction: float = 0.5,
        theta: float = 0.5,
        running_intersection: bool = True,
        keep_history: bool = True,
    ) -> None:
        self.grid_size = check_positive_int(grid_size, "grid_size")
        if self.grid_size < 10:
            raise ValidationError("grid_size must be at least 10.")
        self.theta = check_open_unit(theta, "theta")
        self._grid = (np.arange(self.grid_size, dtype=np.float64) + 0.5) / self.grid_size
        super().__init__(alpha, max_bet_fraction, running_intersection, keep_history)

    def reset(self) -> None:
        """Forget all observations."""
        super().reset()
        self._log_k_plus = np.zeros(self.grid_size)
        self._log_k_minus = np.zeros(self.grid_size)
        self._accepted = np.ones(self.grid_size, dtype=bool)

    def _interval(self, x: float) -> tuple[float, float]:
        grid = self._grid
        lam = self._plug_in_bet()
        lam_plus = np.minimum(lam, self.max_bet_fraction / grid)
        lam_minus = np.minimum(lam, self.max_bet_fraction / (1.0 - grid))
        self._log_k_plus += np.log1p(lam_plus * (x - grid))
        self._log_k_minus += np.log1p(-lam_minus * (x - grid))
        log_k = np.logaddexp(
            math.log(self.theta) + self._log_k_plus,
            math.log(1.0 - self.theta) + self._log_k_minus,
        )
        accepted = log_k < math.log(1.0 / self.alpha)
        if self.running_intersection:
            self._accepted &= accepted
            accepted = self._accepted
        if not accepted.any():
            point = float(np.clip((self._moments._sum + x) / (self._moments.n + 1), 0, 1))
            return point, point
        step = 1.0 / self.grid_size
        lower = max(0.0, float(grid[accepted].min()) - step)
        upper = min(1.0, float(grid[accepted].max()) + step)
        return lower, upper
