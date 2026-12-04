"""Detection of shifts in the distribution of model inputs or scores.

The detectors compare a live stream with a fixed reference sample, for
example the validation data used before deployment. The reference summary
(a mean or a set of quantiles) is treated as known, so the guarantees refer
to the null hypothesis that the live stream matches that summary. With a
large reference sample the difference is negligible.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import ArrayLike
from anywatch._utils.validation import as_float_array, check_alpha
from anywatch.alarms import Alarm
from anywatch.exceptions import ValidationError
from anywatch.sequential.evalues import BettingEProcess

__all__ = ["MeanShiftDetector", "QuantileDriftDetector", "population_stability_index"]


def population_stability_index(
    reference: ArrayLike, current: ArrayLike, bins: int = 10, eps: float = 1e-4
) -> float:
    r"""Compute the population stability index between a reference and a current sample.

    The bins are quantiles of the reference sample. The index is

    .. math::

        \mathrm{PSI} = \sum_b (c_b - r_b) \log(c_b / r_b),

    where :math:`r_b` and :math:`c_b` are the bin proportions. It is a
    descriptive measure and carries no error guarantee. Common rules of thumb
    read values below 0.1 as stable and above 0.25 as a major shift.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> ref = rng.normal(size=5000)
    >>> population_stability_index(ref, rng.normal(size=5000)) < 0.1
    True
    """
    ref = as_float_array(reference, "reference")
    cur = as_float_array(current, "current")
    if ref.size < bins or cur.size == 0:
        raise ValidationError("reference needs at least `bins` values and current at least one.")
    if bins < 2:
        raise ValidationError("bins must be at least 2.")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=edges.size + 1)
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=edges.size + 1)
    r_prop = np.clip(r / r.sum(), eps, None)
    c_prop = np.clip(c / c.sum(), eps, None)
    return float(np.sum((c_prop - r_prop) * np.log(c_prop / r_prop)))


class MeanShiftDetector:
    """Anytime-valid two-sided test for a shift in the mean of a bounded feature.

    Parameters
    ----------
    reference_mean:
        Mean of the feature under normal operation.
    lower, upper:
        Known bounds of the feature. Values are rescaled to [0, 1]. Values
        outside the bounds raise an error, because the guarantee needs them.
    alpha:
        Probability of a false alarm at any time while the mean is unchanged.
    name:
        Name used in alarms and reports.

    Examples
    --------
    >>> detector = MeanShiftDetector(reference_mean=0.3, lower=0.0, upper=1.0)
    >>> _ = detector.update([0.6] * 200)
    >>> detector.drift_detected
    True
    """

    def __init__(
        self,
        reference_mean: float,
        lower: float,
        upper: float,
        alpha: float = 0.05,
        name: str = "mean_shift",
    ) -> None:
        if not upper > lower:
            raise ValidationError("upper must be larger than lower.")
        self.lower = float(lower)
        self.upper = float(upper)
        scaled = (float(reference_mean) - self.lower) / (self.upper - self.lower)
        if not 0.0 < scaled < 1.0:
            raise ValidationError("reference_mean must lie strictly between lower and upper.")
        self.reference_mean = float(reference_mean)
        self.alpha = check_alpha(alpha)
        self.name = name
        self._test = BettingEProcess(scaled, "two-sided", self.alpha, keep_history=False)
        self._alarms: list[Alarm] = []

    @classmethod
    def from_reference(
        cls,
        reference: ArrayLike,
        lower: float,
        upper: float,
        alpha: float = 0.05,
        name: str = "mean_shift",
    ) -> MeanShiftDetector:
        """Create a detector whose reference mean is the mean of ``reference``."""
        ref = as_float_array(reference, "reference")
        return cls(float(ref.mean()), lower, upper, alpha, name)

    def update(self, x: ArrayLike) -> list[Alarm]:
        """Process new observations and return any new alarm."""
        values = as_float_array(x, "x")
        if values.size and (values.min() < self.lower or values.max() > self.upper):
            raise ValidationError(f"x must lie in [{self.lower}, {self.upper}].")
        was = self._test.rejected
        self._test.update((values - self.lower) / (self.upper - self.lower))
        if self._test.rejected and not was:
            alarm = Alarm(
                source=self.name,
                time=int(self._test.rejection_time or self._test.n),
                statistic=self._test.rejection_evalue,
                threshold=self._test.threshold,
                message=(
                    f"Mean of {self.name} shifted from {self.reference_mean:.4g} "
                    f"(estimate {self._to_original(self._test.rejection_estimate):.4g} "
                    f"after {self._test.rejection_time} observations)."
                ),
            )
            self._alarms.append(alarm)
            return [alarm]
        return []

    @property
    def n(self) -> int:
        """Number of observations processed."""
        return self._test.n

    def _to_original(self, value: float) -> float:
        return self.lower + value * (self.upper - self.lower)

    @property
    def estimate(self) -> float:
        """Mean of the live stream on the original scale."""
        return self._to_original(self._test.estimate)

    @property
    def evalue(self) -> float:
        """Current e-process value."""
        return self._test.evalue

    @property
    def drift_detected(self) -> bool:
        """Whether the detector has alarmed."""
        return self._test.rejected

    @property
    def alarms(self) -> list[Alarm]:
        """Alarms raised so far."""
        return list(self._alarms)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary used by the reporting module."""
        return {
            "name": self.name,
            "kind": "data_drift",
            "method": "Two-sided hedged betting e-process on the rescaled mean",
            "guarantee": f"False alarm probability at any time is at most {self.alpha:g}",
            "hypothesis": f"Mean of {self.name} equals {self.reference_mean:g}",
            "alpha": self.alpha,
            "n": self.n,
            "alarm": self.drift_detected,
            "alarms": [a.to_dict() for a in self._alarms],
            "parameters": {
                "reference_mean": self.reference_mean,
                "lower": self.lower,
                "upper": self.upper,
            },
            "details": [
                {
                    "statistic": "mean",
                    "reference": self.reference_mean,
                    "current": None if self.n == 0 else self.estimate,
                    "evalue": self.evalue,
                    "alarm": self.drift_detected,
                }
            ],
        }


class QuantileDriftDetector:
    r"""Distribution-free drift detector based on reference quantiles.

    For every probability level :math:`q` the detector computes the reference
    quantile :math:`r_q` and monitors the indicator :math:`1\{X_t \le r_q\}`,
    whose mean should equal the reference proportion :math:`p_q \approx q`.
    One two-sided betting e-process runs per level, each at level
    ``alpha / len(quantiles)``, so the probability of any false alarm at any
    time is at most ``alpha``. No bounds on the feature are needed.

    Parameters
    ----------
    reference:
        Reference sample of the feature.
    quantiles:
        Probability levels in (0, 1).
    alpha:
        Overall false alarm probability.
    name:
        Name used in alarms and reports.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> detector = QuantileDriftDetector(rng.normal(size=5000))
    >>> _ = detector.update(rng.normal(loc=1.0, size=500))
    >>> detector.drift_detected
    True
    """

    def __init__(
        self,
        reference: ArrayLike,
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
        alpha: float = 0.05,
        name: str = "quantile_drift",
    ) -> None:
        ref = as_float_array(reference, "reference")
        if ref.size < 20:
            raise ValidationError("reference must contain at least 20 values.")
        levels = [float(q) for q in quantiles]
        if not levels or any(not 0.0 < q < 1.0 for q in levels):
            raise ValidationError("quantiles must be a non-empty sequence of values in (0, 1).")
        self.alpha = check_alpha(alpha)
        self.name = name
        self.quantiles = tuple(levels)
        self.thresholds: npt.NDArray[np.float64] = np.quantile(ref, levels)
        props = np.array([np.mean(ref <= t) for t in self.thresholds])
        floor = 1.0 / (ref.size + 1)
        self.reference_proportions = np.clip(props, floor, 1.0 - floor)
        level = self.alpha / len(levels)
        self._tests = [
            BettingEProcess(float(p), "two-sided", level, keep_history=False)
            for p in self.reference_proportions
        ]
        self._sums = np.zeros(len(levels))
        self._alarms: list[Alarm] = []

    def update(self, x: ArrayLike) -> list[Alarm]:
        """Process new observations and return any new alarms."""
        values = as_float_array(x, "x")
        new: list[Alarm] = []
        for j, (test, threshold) in enumerate(zip(self._tests, self.thresholds, strict=True)):
            indicator = (values <= threshold).astype(np.float64)
            self._sums[j] += indicator.sum()
            was = test.rejected
            test.update(indicator)
            if test.rejected and not was:
                q = self.quantiles[j]
                new.append(
                    Alarm(
                        source=f"{self.name}[q={q:g}]",
                        time=int(test.rejection_time or test.n),
                        statistic=test.rejection_evalue,
                        threshold=test.threshold,
                        message=(
                            f"Share of {self.name} below the reference {q:g}-quantile "
                            f"moved from {self.reference_proportions[j]:.3f} to "
                            f"{test.rejection_estimate:.3f} after {test.rejection_time} "
                            "observations."
                        ),
                    )
                )
        self._alarms.extend(new)
        return new

    @property
    def n(self) -> int:
        """Number of observations processed."""
        return self._tests[0].n

    @property
    def drift_detected(self) -> bool:
        """Whether any quantile test has alarmed."""
        return any(t.rejected for t in self._tests)

    @property
    def evalues(self) -> npt.NDArray[np.float64]:
        """Current e-values, one per quantile."""
        return np.array([t.evalue for t in self._tests])

    @property
    def alarms(self) -> list[Alarm]:
        """Alarms raised so far."""
        return list(self._alarms)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary used by the reporting module."""
        details = []
        for q, p, test in zip(self.quantiles, self.reference_proportions, self._tests, strict=True):
            details.append(
                {
                    "quantile": q,
                    "reference_share": float(p),
                    "current_share": None if test.n == 0 else test.estimate,
                    "evalue": test.evalue,
                    "alarm": test.rejected,
                }
            )
        return {
            "name": self.name,
            "kind": "data_drift",
            "method": "Two-sided betting e-processes on reference quantile indicators",
            "guarantee": f"False alarm probability at any time is at most {self.alpha:g}",
            "hypothesis": f"Distribution of {self.name} matches the reference at the "
            "monitored quantiles",
            "alpha": self.alpha,
            "n": self.n,
            "alarm": self.drift_detected,
            "alarms": [a.to_dict() for a in self._alarms],
            "parameters": {"quantiles": list(self.quantiles)},
            "details": details,
        }
