"""Anytime-valid monitoring of a classification metric in several subgroups."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from anywatch._utils.typing import Alternative, ArrayLike
from anywatch._utils.validation import (
    as_label_array,
    check_alpha,
    check_alternative,
    check_open_unit,
)
from anywatch.alarms import Alarm
from anywatch.exceptions import UnknownGroupError, ValidationError
from anywatch.sequential.confseq import EmpiricalBernsteinCS
from anywatch.sequential.evalues import BettingEProcess
from anywatch.subgroups.metrics import (
    ConfusionCounts,
    confusion_counts,
    get_metric,
    metric_observations,
)
from anywatch.subgroups.multiplicity import ebh

__all__ = ["SubgroupMonitor", "SubgroupStatus"]

Correction = Literal["bonferroni", "none"]


@dataclass(frozen=True)
class SubgroupStatus:
    """State of one subgroup at the current time.

    Attributes
    ----------
    group:
        Subgroup label.
    n_cases:
        All cases seen in the subgroup.
    n_eligible:
        Cases that enter the metric, for example positives for sensitivity.
    estimate:
        Point estimate of the metric, NaN if there are no eligible cases.
    ci_lower, ci_upper:
        Bounds of the time-uniform confidence sequence at the per-group level.
    evalue:
        Current e-process value.
    max_evalue:
        Running maximum of the e-process.
    anytime_pvalue:
        Anytime-valid p-value at the per-group level.
    alarm:
        Whether the subgroup has crossed its threshold.
    alarm_time:
        Number of eligible cases in the subgroup at the crossing.
    """

    group: str
    n_cases: int
    n_eligible: int
    estimate: float
    ci_lower: float
    ci_upper: float
    evalue: float
    max_evalue: float
    anytime_pvalue: float
    alarm: bool
    alarm_time: int | None

    def to_dict(self) -> dict[str, Any]:
        """Return the status as a JSON friendly dictionary."""
        out = asdict(self)
        if math.isnan(self.estimate):
            out["estimate"] = None
        return out


class SubgroupMonitor:
    r"""Monitor a classification metric against a target in every subgroup.

    For each subgroup :math:`g` the monitor runs a betting e-process for

    .. math::

        H_{0,g}: \text{metric}_g \ge \text{target}

    (or :math:`\le` for metrics where high values are bad, such as the error
    rate) together with an empirical Bernstein confidence sequence for the
    metric.

    Parameters
    ----------
    metric:
        Name of a metric in :data:`anywatch.subgroups.METRICS`, for example
        ``"sensitivity"`` or ``"error_rate"``.
    target:
        Acceptable boundary value of the metric, strictly inside (0, 1).
    groups:
        All subgroup labels that will be monitored. Declaring them in advance
        is what makes the multiplicity correction valid.
    alpha:
        Overall error level.
    correction:
        ``"bonferroni"`` runs every subgroup at level ``alpha / K``. Combined
        with Ville's inequality this bounds the probability of any false alarm
        in any subgroup at any time by ``alpha``. ``"none"`` runs each
        subgroup at level ``alpha``.
    alternative:
        Override the direction implied by the metric.
    max_bet_fraction:
        Truncation constant passed to the e-processes.
    name:
        Name used in alarms and reports.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> monitor = SubgroupMonitor("sensitivity", target=0.9, groups=["a", "b"])
    >>> y_true = np.ones(2000, dtype=int)
    >>> group = np.repeat(["a", "b"], 1000)
    >>> y_pred = np.r_[rng.binomial(1, 0.97, 1000), rng.binomial(1, 0.80, 1000)]
    >>> alarms = monitor.update(y_true, y_pred, group)
    >>> [alarm.source for alarm in alarms]
    ['sensitivity[b]']
    """

    def __init__(
        self,
        metric: str,
        target: float,
        groups: Iterable[Any],
        alpha: float = 0.05,
        correction: Correction = "bonferroni",
        alternative: Alternative | None = None,
        max_bet_fraction: float = 0.5,
        name: str | None = None,
    ) -> None:
        self.spec = get_metric(metric)
        self.metric = self.spec.name
        self.target = check_open_unit(target, "target")
        self.alpha = check_alpha(alpha)
        labels = [str(g) for g in groups]
        self.groups: list[str] = list(dict.fromkeys(labels))
        if not self.groups:
            raise ValidationError("groups must contain at least one label.")
        if correction not in ("bonferroni", "none"):
            raise ValidationError(f"correction must be 'bonferroni' or 'none', got {correction!r}.")
        self.correction: Correction = correction
        self.alternative = check_alternative(alternative or self.spec.alternative)
        self.max_bet_fraction = max_bet_fraction
        self.name = name or self.metric
        k = len(self.groups)
        self.group_alpha = self.alpha / k if correction == "bonferroni" else self.alpha
        self.reset()

    def reset(self) -> None:
        """Forget all observations."""
        self._tests = {
            g: BettingEProcess(
                self.target,
                self.alternative,
                self.group_alpha,
                self.max_bet_fraction,
                keep_history=False,
            )
            for g in self.groups
        }
        self._intervals = {
            g: EmpiricalBernsteinCS(alpha=self.group_alpha, keep_history=False) for g in self.groups
        }
        self._counts = {g: ConfusionCounts() for g in self.groups}
        self._alarms: list[Alarm] = []
        self._n_seen = 0

    def update(
        self, y_true: ArrayLike, y_pred: ArrayLike, group: ArrayLike | None = None
    ) -> list[Alarm]:
        """Process a batch of labelled cases in arrival order.

        Parameters
        ----------
        y_true:
            Reference labels, 0 or 1.
        y_pred:
            Model predictions, 0 or 1.
        group:
            Subgroup label of every case. May be omitted when the monitor has
            a single group.

        Returns
        -------
        list of Alarm
            Alarms raised by this batch. Each subgroup alarms at most once.
        """
        mask, outcome = metric_observations(self.metric, y_true, y_pred)
        n = mask.size
        if group is None:
            if len(self.groups) != 1:
                raise ValidationError("group is required when more than one group is monitored.")
            labels = np.full(n, self.groups[0])
        else:
            labels = as_label_array(group, n, "group")
        unknown = set(np.unique(labels).tolist()) - set(self.groups)
        if unknown:
            raise UnknownGroupError(
                f"Unknown group labels {sorted(unknown)}. Declare all groups when "
                "creating the monitor."
            )
        y_t = np.asarray(y_true).astype(np.int8).ravel()
        y_p = np.asarray(y_pred).astype(np.int8).ravel()
        new_alarms: list[Alarm] = []
        for g in self.groups:
            in_group = labels == g
            if not in_group.any():
                continue
            self._counts[g] = self._counts[g] + confusion_counts(y_t[in_group], y_p[in_group])
            test = self._tests[g]
            was_rejected = test.rejected
            values = outcome[in_group & mask]
            if values.size == 0:
                continue
            test.update(values)
            self._intervals[g].update(values)
            if test.rejected and not was_rejected:
                new_alarms.append(self._make_alarm(g))
        self._n_seen += n
        self._alarms.extend(new_alarms)
        return new_alarms

    def _make_alarm(self, group: str) -> Alarm:
        test = self._tests[group]
        relation = "below" if self.alternative == "less" else "above"
        if self.alternative == "two-sided":
            relation = "different from"
        return Alarm(
            source=f"{self.name}[{group}]",
            time=int(test.rejection_time or test.n),
            statistic=test.rejection_evalue,
            threshold=test.threshold,
            message=(
                f"{self.metric} in subgroup '{group}' is {relation} the target "
                f"{self.target:.3f} (estimate {test.rejection_estimate:.3f} from "
                f"{test.rejection_time} eligible cases, e-value {test.rejection_evalue:.3g} "
                f">= {test.threshold:.3g})."
            ),
            severity="critical",
        )

    @property
    def n(self) -> int:
        """Number of cases processed across all groups."""
        return self._n_seen

    @property
    def alarms(self) -> list[Alarm]:
        """All alarms raised so far."""
        return list(self._alarms)

    @property
    def any_alarm(self) -> bool:
        """Whether any subgroup has alarmed."""
        return bool(self._alarms)

    def counts(self, group: str) -> ConfusionCounts:
        """Confusion counts of ``group`` so far."""
        if group not in self._counts:
            raise UnknownGroupError(f"Unknown group {group!r}.")
        return self._counts[group]

    def status(self) -> list[SubgroupStatus]:
        """Return the current :class:`SubgroupStatus` of every group."""
        rows = []
        for g in self.groups:
            test = self._tests[g]
            cs = self._intervals[g]
            rows.append(
                SubgroupStatus(
                    group=g,
                    n_cases=self._counts[g].n,
                    n_eligible=test.n,
                    estimate=test.estimate,
                    ci_lower=cs.lower,
                    ci_upper=cs.upper,
                    evalue=test.evalue,
                    max_evalue=test.max_evalue,
                    anytime_pvalue=test.anytime_pvalue,
                    alarm=test.rejected,
                    alarm_time=test.rejection_time,
                )
            )
        return rows

    def ebh_discoveries(self, alpha: float | None = None) -> list[str]:
        """Subgroups flagged by e-BH applied to the current e-values.

        The e-value of a betting e-process at a stopping time is a valid
        e-value, so this controls the false discovery rate at ``alpha`` at the
        time it is called, under any dependence between groups. It is less
        conservative than the Bonferroni alarms when many groups are
        monitored.
        """
        level = self.alpha if alpha is None else check_alpha(alpha)
        evalues = [self._tests[g].evalue for g in self.groups]
        flags = ebh(evalues, level)
        return [g for g, flag in zip(self.groups, flags, strict=True) if flag]

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary used by the reporting module."""
        direction = "at least" if self.alternative == "less" else "at most"
        if self.alternative == "two-sided":
            direction = "equal to"
        return {
            "name": self.name,
            "kind": "subgroup_performance",
            "method": "Betting e-process per subgroup with empirical Bernstein "
            "confidence sequences",
            "guarantee": (
                f"Probability of any false alarm in any subgroup at any time is at most "
                f"{self.alpha:g}"
                if self.correction == "bonferroni"
                else f"Per-subgroup false alarm probability at any time is at most {self.alpha:g}"
            ),
            "hypothesis": f"{self.metric} is {direction} {self.target:g} in every subgroup",
            "alpha": self.alpha,
            "n": self.n,
            "alarm": self.any_alarm,
            "alarms": [a.to_dict() for a in self._alarms],
            "parameters": {
                "metric": self.metric,
                "target": self.target,
                "groups": list(self.groups),
                "correction": self.correction,
                "group_alpha": self.group_alpha,
                "alternative": self.alternative,
            },
            "details": [row.to_dict() for row in self.status()],
        }
