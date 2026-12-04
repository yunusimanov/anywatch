"""Detection of performance degradation over the lifetime of a model.

Two complementary tools are provided.

* :class:`PerformanceDegradationDetector` tests whether performance is
  below an acceptable level, with a bound on the probability of a false
  alarm over the entire monitoring horizon.
* :class:`ChangeDetector` is an e-detector for a change that may happen
  after a long period of good performance. It controls the average time
  between false alarms (the average run length) instead, which makes it
  suitable for open ended monitoring with restarts.

References
----------
Shin, J., Ramdas, A. and Rinaldo, A. (2024). E-detectors: a nonparametric
framework for sequential change detection. *The New England Journal of
Statistics in Data Science*, 2(2), 229-260.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch._utils.validation import (
    check_alpha,
    check_open_unit,
    check_positive_int,
    check_unit_interval_array,
)
from anywatch.alarms import Alarm
from anywatch.exceptions import ValidationError
from anywatch.sequential.evalues import BettingEProcess, safe_exp

__all__ = ["ChangeDetector", "PerformanceDegradationDetector"]


class PerformanceDegradationDetector:
    """Alarm when a performance score falls below ``baseline - tolerance``.

    Parameters
    ----------
    baseline:
        Performance established before deployment, for example validation
        accuracy, in (0, 1).
    tolerance:
        Acceptable loss relative to the baseline. The null hypothesis is that
        the mean score is at least ``baseline - tolerance``.
    alpha:
        Probability of a false alarm at any time while the null holds.
    higher_is_better:
        Set to ``False`` for scores such as an error indicator. The null then
        becomes that the mean is at most ``baseline + tolerance``.
    name:
        Name used in alarms and reports.

    Examples
    --------
    >>> detector = PerformanceDegradationDetector(baseline=0.92, tolerance=0.02)
    >>> _ = detector.update([1] * 800 + [0] * 200)
    >>> detector.degraded
    True
    """

    def __init__(
        self,
        baseline: float,
        tolerance: float = 0.0,
        alpha: float = 0.05,
        higher_is_better: bool = True,
        name: str = "performance",
    ) -> None:
        self.baseline = check_open_unit(baseline, "baseline")
        if tolerance < 0:
            raise ValidationError("tolerance must be nonnegative.")
        self.tolerance = float(tolerance)
        self.higher_is_better = bool(higher_is_better)
        sign = -1.0 if higher_is_better else 1.0
        boundary = self.baseline + sign * self.tolerance
        self.boundary = check_open_unit(boundary, "baseline - tolerance")
        self.alpha = check_alpha(alpha)
        self.name = name
        alternative: Alternative = "less" if higher_is_better else "greater"
        self._test = BettingEProcess(self.boundary, alternative, self.alpha, keep_history=True)
        self._alarms: list[Alarm] = []

    def update(self, scores: ArrayLike) -> list[Alarm]:
        """Process per-case scores in [0, 1] and return any new alarm."""
        was = self._test.rejected
        self._test.update(scores)
        if self._test.rejected and not was:
            word = "below" if self.higher_is_better else "above"
            alarm = Alarm(
                source=self.name,
                time=int(self._test.rejection_time or self._test.n),
                statistic=self._test.rejection_evalue,
                threshold=self._test.threshold,
                message=(
                    f"{self.name} is {word} the acceptable level {self.boundary:.3f} "
                    f"(estimate {self._test.rejection_estimate:.3f} from "
                    f"{self._test.rejection_time} cases)."
                ),
                severity="critical",
            )
            self._alarms.append(alarm)
            return [alarm]
        return []

    @property
    def n(self) -> int:
        """Number of cases processed."""
        return self._test.n

    @property
    def estimate(self) -> float:
        """Mean score so far."""
        return self._test.estimate

    @property
    def evalue(self) -> float:
        """Current e-process value."""
        return self._test.evalue

    @property
    def degraded(self) -> bool:
        """Whether degradation has been detected."""
        return self._test.rejected

    @property
    def history(self) -> npt.NDArray[np.float64]:
        """E-process values after each case."""
        return self._test.history

    @property
    def alarms(self) -> list[Alarm]:
        """Alarms raised so far."""
        return list(self._alarms)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary used by the reporting module."""
        relation = "at least" if self.higher_is_better else "at most"
        return {
            "name": self.name,
            "kind": "performance",
            "method": "One-sided betting e-process",
            "guarantee": f"False alarm probability at any time is at most {self.alpha:g}",
            "hypothesis": f"Mean {self.name} is {relation} {self.boundary:g}",
            "alpha": self.alpha,
            "n": self.n,
            "alarm": self.degraded,
            "alarms": [a.to_dict() for a in self._alarms],
            "parameters": {
                "baseline": self.baseline,
                "tolerance": self.tolerance,
                "higher_is_better": self.higher_is_better,
            },
            "details": [
                {
                    "statistic": self.name,
                    "acceptable_level": self.boundary,
                    "current": None if self.n == 0 else self.estimate,
                    "evalue": self.evalue,
                    "alarm": self.degraded,
                }
            ],
        }


class ChangeDetector:
    r"""Nonparametric e-detector for a change in the mean of bounded scores.

    Before the change the scores :math:`X_t \in [0, 1]` have conditional mean
    at least ``pre_change_mean`` (for ``direction="decrease"``). The detector
    runs, for each bet :math:`\lambda` in a fixed grid, the Shiryaev-Roberts
    recursion

    .. math::

        R_t(\lambda) = (R_{t-1}(\lambda) + 1)\,(1 + \lambda(m - X_t)),
        \qquad R_0(\lambda) = 0,

    and alarms when the average over the grid reaches ``arl``. The average is
    an e-detector, so the expected time to a false alarm is at least ``arl``
    (Shin, Ramdas and Rinaldo, 2024). With ``statistic="cusum"`` the
    recursion uses :math:`\max(R_{t-1}, 1)` instead of :math:`R_{t-1} + 1`.

    Parameters
    ----------
    pre_change_mean:
        Boundary of acceptable performance, strictly inside (0, 1).
    direction:
        ``"decrease"`` detects a drop of the mean below ``pre_change_mean``,
        ``"increase"`` detects a rise above it.
    arl:
        Target average run length to a false alarm. Must exceed one.
    n_bets:
        Number of bet sizes in the mixture.
    statistic:
        ``"sr"`` (Shiryaev-Roberts) or ``"cusum"``.
    restart:
        Restart the detector after each alarm.
    name:
        Name used in alarms and reports.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(3)
    >>> x = np.r_[rng.binomial(1, 0.95, 2000), rng.binomial(1, 0.80, 500)]
    >>> detector = ChangeDetector(pre_change_mean=0.93, arl=1000)
    >>> alarms = detector.update(x)
    >>> alarms[0].time > 2000
    True
    """

    def __init__(
        self,
        pre_change_mean: float,
        direction: Literal["decrease", "increase"] = "decrease",
        arl: float = 1000.0,
        n_bets: int = 12,
        statistic: Literal["sr", "cusum"] = "sr",
        restart: bool = True,
        name: str = "change",
    ) -> None:
        self.pre_change_mean = check_open_unit(pre_change_mean, "pre_change_mean")
        if direction not in ("decrease", "increase"):
            raise ValidationError("direction must be 'decrease' or 'increase'.")
        if statistic not in ("sr", "cusum"):
            raise ValidationError("statistic must be 'sr' or 'cusum'.")
        if not arl > 1:
            raise ValidationError("arl must be larger than one.")
        self.direction = direction
        self.statistic = statistic
        self.arl = float(arl)
        self.restart = bool(restart)
        self.name = name
        n = check_positive_int(n_bets, "n_bets")
        m = self.pre_change_mean
        max_bet = 0.9 / (1.0 - m) if direction == "decrease" else 0.9 / m
        self.bets: npt.NDArray[np.float64] = max_bet * np.geomspace(1.0 / 64.0, 1.0, n)
        self._log_threshold = math.log(self.arl)
        self.reset()

    def reset(self) -> None:
        """Clear all state, including the alarm list."""
        self._t = 0
        self._log_r = np.full(self.bets.size, -np.inf)
        self._alarms: list[Alarm] = []
        self._last_restart = 0

    def _log_factor(self, x: float) -> npt.NDArray[np.float64]:
        m = self.pre_change_mean
        sign = (m - x) if self.direction == "decrease" else (x - m)
        return np.log1p(self.bets * sign)

    @property
    def log_statistic(self) -> float:
        """Logarithm of the current mixture statistic."""
        return float(np.logaddexp.reduce(self._log_r) - math.log(self.bets.size))

    def update(self, x: ArrayLike) -> list[Alarm]:
        """Process scores in [0, 1] in order and return any new alarms."""
        new: list[Alarm] = []
        for value in check_unit_interval_array(x, "x"):
            self._t += 1
            if self.statistic == "sr":
                base = np.logaddexp(self._log_r, 0.0)
            else:
                base = np.maximum(self._log_r, 0.0)
            self._log_r = base + self._log_factor(float(value))
            if self.log_statistic >= self._log_threshold:
                alarm = Alarm(
                    source=self.name,
                    time=self._t,
                    statistic=safe_exp(self.log_statistic),
                    threshold=self.arl,
                    message=(
                        f"Change detected in {self.name} after {self._t - self._last_restart} "
                        f"observations since the last restart."
                    ),
                    severity="critical",
                )
                new.append(alarm)
                if self.restart:
                    self._log_r = np.full(self.bets.size, -np.inf)
                    self._last_restart = self._t
        self._alarms.extend(new)
        return new

    @property
    def n(self) -> int:
        """Number of observations processed."""
        return self._t

    @property
    def value(self) -> float:
        """Current value of the mixture statistic."""
        return safe_exp(self.log_statistic)

    @property
    def alarms(self) -> list[Alarm]:
        """Alarms raised so far."""
        return list(self._alarms)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary used by the reporting module."""
        relation = "at least" if self.direction == "decrease" else "at most"
        return {
            "name": self.name,
            "kind": "change_detection",
            "method": f"Mixture {self.statistic.upper()} e-detector",
            "guarantee": f"Average run length to a false alarm is at least {self.arl:g}",
            "hypothesis": f"Mean of {self.name} stays {relation} {self.pre_change_mean:g}",
            "alpha": None,
            "n": self.n,
            "alarm": bool(self._alarms),
            "alarms": [a.to_dict() for a in self._alarms],
            "parameters": {
                "pre_change_mean": self.pre_change_mean,
                "direction": self.direction,
                "arl": self.arl,
                "statistic": self.statistic,
                "restart": self.restart,
            },
            "details": [
                {
                    "statistic": self.name,
                    "current_value": self.value,
                    "threshold": self.arl,
                    "n_alarms": len(self._alarms),
                }
            ],
        }
