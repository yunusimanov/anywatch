"""Alarm records and a small log that collects them from several monitors."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

__all__ = ["Alarm", "AlarmLog", "Severity"]

Severity = Literal["info", "warning", "critical"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Alarm:
    """A single alarm raised by a monitor.

    Parameters
    ----------
    source:
        Name of the monitor or subgroup that raised the alarm.
    time:
        Number of observations processed by the source when the alarm fired.
    statistic:
        Value of the monitoring statistic (an e-value or e-detector) at that time.
    threshold:
        Threshold the statistic crossed.
    message:
        Human readable description.
    severity:
        ``"info"``, ``"warning"`` or ``"critical"``.
    timestamp:
        UTC wall clock time in ISO 8601 format.
    """

    source: str
    time: int
    statistic: float
    threshold: float
    message: str
    severity: Severity = "warning"
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        """Return the alarm as a plain dictionary."""
        return asdict(self)


class AlarmLog:
    """Collect alarms and forward them to optional callbacks.

    Examples
    --------
    >>> log = AlarmLog()
    >>> log.subscribe(lambda alarm: None)
    >>> log.extend([])
    >>> len(log)
    0
    """

    def __init__(self) -> None:
        self._alarms: list[Alarm] = []
        self._callbacks: list[Callable[[Alarm], None]] = []

    def subscribe(self, callback: Callable[[Alarm], None]) -> None:
        """Call ``callback`` for every alarm added from now on."""
        self._callbacks.append(callback)

    def add(self, alarm: Alarm) -> None:
        """Store ``alarm`` and notify subscribers."""
        self._alarms.append(alarm)
        for callback in self._callbacks:
            callback(alarm)

    def extend(self, alarms: Iterable[Alarm]) -> None:
        """Add several alarms in order."""
        for alarm in alarms:
            self.add(alarm)

    @property
    def alarms(self) -> list[Alarm]:
        """All alarms in the order they were added."""
        return list(self._alarms)

    def to_list(self) -> list[dict[str, Any]]:
        """Return all alarms as dictionaries."""
        return [alarm.to_dict() for alarm in self._alarms]

    def __len__(self) -> int:
        return len(self._alarms)

    def __iter__(self) -> Iterator[Alarm]:
        return iter(list(self._alarms))
