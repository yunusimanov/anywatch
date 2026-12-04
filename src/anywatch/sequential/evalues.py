r"""Betting e-processes for the mean of bounded observations.

The tests in this module are *anytime valid*: the analyst may look at the
e-process after every observation and stop whenever they like, and the
probability of ever rejecting a true null hypothesis is still at most
``alpha``. This follows from Ville's inequality for nonnegative
supermartingales.

For observations :math:`X_1, X_2, \dots \in [0, 1]` and a null mean
:math:`m`, the wealth of a gambler who bets against the null is

.. math::

    K_t = \prod_{i=1}^{t} \bigl(1 + \lambda_i (X_i - m)\bigr),

where :math:`\lambda_i` is chosen from the first :math:`i - 1` observations
only. Under :math:`H_0: E[X_i \mid \mathcal F_{i-1}] \le m` the wealth is a
nonnegative supermartingale with initial value one, so
:math:`P(\sup_t K_t \ge 1/\alpha) \le \alpha`.

References
----------
Waudby-Smith, I. and Ramdas, A. (2024). Estimating means of bounded random
variables by betting. *Journal of the Royal Statistical Society Series B*,
86(1), 1-27.

Ramdas, A., Grünwald, P., Vovk, V. and Shafer, G. (2023). Game-theoretic
statistics and safe anytime-valid inference. *Statistical Science*, 38(4),
576-601.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch._utils.validation import (
    check_alpha,
    check_alternative,
    check_open_unit,
    check_unit_interval_array,
)
from anywatch.exceptions import ValidationError

__all__ = ["BettingEProcess", "RunningMoments", "safe_exp"]

_LOG_MAX = 700.0


def safe_exp(log_value: float) -> float:
    """Return ``exp(log_value)`` without raising on overflow."""
    if log_value >= _LOG_MAX:
        return math.inf
    return math.exp(log_value)


class RunningMoments:
    r"""Predictable mean and variance estimates for observations in [0, 1].

    The estimates are shrunk towards a mean of 1/2 and a variance of 1/4, which
    are the least favourable values for the unit interval, as in
    Waudby-Smith and Ramdas (2024):

    .. math::

        \hat\mu_t = \frac{1/2 + \sum_{i \le t} X_i}{t + 1}, \qquad
        \hat\sigma^2_t = \frac{1/4 + \sum_{i \le t} (X_i - \hat\mu_i)^2}{t + 1}.
    """

    __slots__ = ("_sum", "_sum_sq", "mean", "n", "variance")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.5
        self.variance = 0.25
        self._sum = 0.0
        self._sum_sq = 0.0

    def update(self, x: float) -> None:
        """Add one observation."""
        self.n += 1
        self._sum += x
        self.mean = (0.5 + self._sum) / (self.n + 1)
        self._sum_sq += (x - self.mean) ** 2
        self.variance = (0.25 + self._sum_sq) / (self.n + 1)


class BettingEProcess:
    r"""Anytime-valid sequential test for the mean of observations in [0, 1].

    Parameters
    ----------
    null_mean:
        Boundary value :math:`m` of the null hypothesis, strictly inside (0, 1).
    alternative:
        ``"less"`` tests :math:`H_0: \mu \ge m` against :math:`\mu < m`.
        ``"greater"`` tests :math:`H_0: \mu \le m` against :math:`\mu > m`.
        ``"two-sided"`` tests :math:`H_0: \mu = m` with a hedged e-process
        that averages the two one-sided wealth processes.
    alpha:
        Type I error level. The null is rejected the first time the e-process
        reaches ``1 / alpha``.
    max_bet_fraction:
        Fraction ``c`` in (0, 1) of the largest admissible bet. Smaller values
        are more conservative and more robust. The default 0.5 follows
        Waudby-Smith and Ramdas (2024).
    keep_history:
        Store the e-process after every observation.

    Notes
    -----
    The bet size uses the approximate GRAPA rule, a predictable plug-in that
    approximately maximises the expected log wealth:

    .. math::

        \lambda_t = \frac{\hat\mu_{t-1} - m}
        {\hat\sigma^2_{t-1} + (\hat\mu_{t-1} - m)^2},

    truncated to the admissible range. Because the bet depends only on past
    data the guarantee holds for every data generating process with bounded
    support, including dependent streams, as long as the conditional mean
    satisfies the null at every step.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> test = BettingEProcess(null_mean=0.9, alternative="less", alpha=0.05)
    >>> _ = test.update(rng.binomial(1, 0.8, size=500))
    >>> test.rejected
    True
    """

    def __init__(
        self,
        null_mean: float,
        alternative: Alternative = "less",
        alpha: float = 0.05,
        max_bet_fraction: float = 0.5,
        keep_history: bool = True,
    ) -> None:
        self.null_mean = check_open_unit(null_mean, "null_mean")
        self.alternative = check_alternative(alternative)
        self.alpha = check_alpha(alpha)
        self.max_bet_fraction = check_open_unit(max_bet_fraction, "max_bet_fraction")
        self.keep_history = bool(keep_history)
        self.threshold = 1.0 / self.alpha
        self._log_threshold = math.log(self.threshold)
        self.reset()

    def reset(self) -> None:
        """Forget all observations and return to the initial state."""
        self._moments = RunningMoments()
        self._log_k_greater = 0.0
        self._log_k_less = 0.0
        self._log_e = 0.0
        self._max_log_e = 0.0
        self._rejection_time: int | None = None
        self._rejection_evalue = math.nan
        self._rejection_estimate = math.nan
        self._history: list[float] = []

    def _bet_greater(self) -> float:
        m = self.null_mean
        diff = self._moments.mean - m
        raw = diff / (self._moments.variance + diff * diff)
        return min(max(raw, 0.0), self.max_bet_fraction / m)

    def _bet_less(self) -> float:
        m = self.null_mean
        diff = m - self._moments.mean
        raw = diff / (self._moments.variance + diff * diff)
        return min(max(raw, 0.0), self.max_bet_fraction / (1.0 - m))

    def _step(self, x: float) -> None:
        m = self.null_mean
        if self.alternative != "less":
            self._log_k_greater += math.log1p(self._bet_greater() * (x - m))
        if self.alternative != "greater":
            self._log_k_less += math.log1p(self._bet_less() * (m - x))
        if self.alternative == "greater":
            self._log_e = self._log_k_greater
        elif self.alternative == "less":
            self._log_e = self._log_k_less
        else:
            self._log_e = float(np.logaddexp(self._log_k_greater, self._log_k_less)) - math.log(2.0)
        self._moments.update(x)
        if self._log_e > self._max_log_e:
            self._max_log_e = self._log_e
        if self._rejection_time is None and self._log_e >= self._log_threshold:
            self._rejection_time = self._moments.n
            self._rejection_evalue = safe_exp(self._log_e)
            self._rejection_estimate = self._moments._sum / self._moments.n
        if self.keep_history:
            self._history.append(safe_exp(self._log_e))

    def update(self, x: ArrayLike) -> BettingEProcess:
        """Process one observation or an ordered batch of observations.

        Parameters
        ----------
        x:
            A scalar or a one dimensional array with values in [0, 1].

        Returns
        -------
        BettingEProcess
            The instance itself, so calls can be chained.
        """
        for value in check_unit_interval_array(x, "x"):
            self._step(float(value))
        return self

    @property
    def n(self) -> int:
        """Number of observations processed."""
        return self._moments.n

    @property
    def evalue(self) -> float:
        """Current value of the e-process."""
        return safe_exp(self._log_e)

    @property
    def log_evalue(self) -> float:
        """Natural logarithm of the current e-process value."""
        return self._log_e

    @property
    def max_evalue(self) -> float:
        """Largest value the e-process has reached so far."""
        return safe_exp(self._max_log_e)

    @property
    def rejected(self) -> bool:
        """Whether the e-process has ever reached ``1 / alpha``."""
        return self._rejection_time is not None

    @property
    def rejection_time(self) -> int | None:
        """Number of observations at the first crossing, or ``None``."""
        return self._rejection_time

    @property
    def rejection_evalue(self) -> float:
        """E-process value at the first crossing, or NaN."""
        return self._rejection_evalue

    @property
    def rejection_estimate(self) -> float:
        """Sample mean at the first crossing, or NaN."""
        return self._rejection_estimate

    @property
    def anytime_pvalue(self) -> float:
        """Anytime-valid p-value ``min(1, 1 / max_t E_t)``."""
        return min(1.0, safe_exp(-self._max_log_e))

    @property
    def estimate(self) -> float:
        """Sample mean of the observations, or NaN before the first one."""
        if self.n == 0:
            return math.nan
        return self._moments._sum / self.n

    @property
    def history(self) -> npt.NDArray[np.float64]:
        """E-process values after each observation."""
        if not self.keep_history:
            raise ValidationError("History is not stored. Use keep_history=True.")
        return np.asarray(self._history, dtype=np.float64)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the current state."""
        return {
            "null_mean": self.null_mean,
            "alternative": self.alternative,
            "alpha": self.alpha,
            "n": self.n,
            "estimate": None if self.n == 0 else self.estimate,
            "evalue": self.evalue,
            "max_evalue": self.max_evalue,
            "anytime_pvalue": self.anytime_pvalue,
            "rejected": self.rejected,
            "rejection_time": self.rejection_time,
        }

    def __repr__(self) -> str:
        return (
            f"BettingEProcess(null_mean={self.null_mean}, alternative={self.alternative!r}, "
            f"alpha={self.alpha}, n={self.n}, evalue={self.evalue:.4g}, "
            f"rejected={self.rejected})"
        )
