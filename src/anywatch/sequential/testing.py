"""Convenience functions and two-sample variants built on betting e-processes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch._utils.validation import check_unit_interval_array
from anywatch.exceptions import ValidationError
from anywatch.sequential.evalues import BettingEProcess

__all__ = ["PairedDifferenceEProcess", "SequentialTestResult", "sequential_mean_test"]


@dataclass(frozen=True)
class SequentialTestResult:
    """Outcome of an anytime-valid test run over a complete data set.

    Attributes
    ----------
    rejected:
        Whether the null hypothesis was rejected at some time.
    rejection_time:
        Number of observations at the first rejection, or ``None``.
    n:
        Total number of observations.
    estimate:
        Sample mean of all observations.
    final_evalue:
        E-process value after the last observation.
    max_evalue:
        Largest e-process value over the whole stream.
    anytime_pvalue:
        ``min(1, 1 / max_evalue)``.
    alpha, null_mean, alternative:
        Settings of the test.
    """

    rejected: bool
    rejection_time: int | None
    n: int
    estimate: float
    final_evalue: float
    max_evalue: float
    anytime_pvalue: float
    alpha: float
    null_mean: float
    alternative: Alternative

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary."""
        return asdict(self)


def sequential_mean_test(
    x: ArrayLike,
    null_mean: float,
    alternative: Alternative = "less",
    alpha: float = 0.05,
    max_bet_fraction: float = 0.5,
) -> SequentialTestResult:
    """Run a betting e-process over an ordered sample.

    The observations are processed in the given order, as if they had arrived
    one at a time. The result is valid whatever stopping rule produced the
    sample.

    Parameters
    ----------
    x:
        Ordered observations with values in [0, 1].
    null_mean:
        Boundary of the null hypothesis, strictly inside (0, 1).
    alternative:
        ``"less"``, ``"greater"`` or ``"two-sided"``. See
        :class:`~anywatch.sequential.BettingEProcess`.
    alpha:
        Type I error level.
    max_bet_fraction:
        Truncation constant of the bet sizes.

    Returns
    -------
    SequentialTestResult

    Examples
    --------
    >>> result = sequential_mean_test([1] * 80 + [0] * 20, null_mean=0.95)
    >>> result.rejected
    True
    """
    data = check_unit_interval_array(x, "x")
    if data.size == 0:
        raise ValidationError("x must contain at least one observation.")
    test = BettingEProcess(
        null_mean, alternative, alpha, max_bet_fraction, keep_history=False
    ).update(data)
    return SequentialTestResult(
        rejected=test.rejected,
        rejection_time=test.rejection_time,
        n=test.n,
        estimate=float(np.mean(data)),
        final_evalue=test.evalue,
        max_evalue=test.max_evalue,
        anytime_pvalue=test.anytime_pvalue,
        alpha=test.alpha,
        null_mean=test.null_mean,
        alternative=test.alternative,
    )


class PairedDifferenceEProcess:
    r"""Anytime-valid test for the mean difference of paired bounded outcomes.

    Each observation is a pair :math:`(A_i, B_i) \in [0, 1]^2`, for example
    whether the deployed model and a reference model were correct on the
    same case. The test concerns :math:`\delta = E[A - B]` and reduces to
    :class:`~anywatch.sequential.BettingEProcess` applied to
    :math:`Z_i = (A_i - B_i + 1) / 2`.

    Parameters
    ----------
    margin:
        Boundary :math:`\delta_0` of the null hypothesis, strictly inside
        (-1, 1). With ``alternative="less"`` the null is
        :math:`\delta \ge \delta_0`, so a negative margin encodes a
        non-inferiority tolerance.
    alternative:
        ``"less"``, ``"greater"`` or ``"two-sided"``.
    alpha:
        Type I error level.
    max_bet_fraction:
        Truncation constant of the bet sizes.

    Examples
    --------
    >>> test = PairedDifferenceEProcess(margin=-0.02, alternative="less")
    >>> _ = test.update([0] * 300, [1] * 300)
    >>> test.rejected
    True
    """

    def __init__(
        self,
        margin: float = 0.0,
        alternative: Alternative = "less",
        alpha: float = 0.05,
        max_bet_fraction: float = 0.5,
    ) -> None:
        if not -1.0 < float(margin) < 1.0:
            raise ValidationError(f"margin must lie strictly between -1 and 1, got {margin!r}.")
        self.margin = float(margin)
        self._test = BettingEProcess(
            (self.margin + 1.0) / 2.0, alternative, alpha, max_bet_fraction
        )
        self._sum_diff = 0.0

    def update(self, a: ArrayLike, b: ArrayLike) -> PairedDifferenceEProcess:
        """Process paired observations in order."""
        first = check_unit_interval_array(a, "a")
        second = check_unit_interval_array(b, "b")
        if first.shape != second.shape:
            raise ValidationError("a and b must have the same length.")
        self._sum_diff += float(np.sum(first - second))
        self._test.update((first - second + 1.0) / 2.0)
        return self

    @property
    def n(self) -> int:
        """Number of pairs processed."""
        return self._test.n

    @property
    def estimate(self) -> float:
        """Mean difference of the pairs seen so far."""
        return self._sum_diff / self.n if self.n else float("nan")

    @property
    def evalue(self) -> float:
        """Current e-process value."""
        return self._test.evalue

    @property
    def rejected(self) -> bool:
        """Whether the null hypothesis has been rejected."""
        return self._test.rejected

    @property
    def rejection_time(self) -> int | None:
        """Number of pairs at the first rejection, or ``None``."""
        return self._test.rejection_time

    @property
    def anytime_pvalue(self) -> float:
        """Anytime-valid p-value."""
        return self._test.anytime_pvalue

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the current state."""
        state = self._test.summary()
        state["margin"] = self.margin
        state["estimate"] = None if self.n == 0 else self.estimate
        del state["null_mean"]
        return state
