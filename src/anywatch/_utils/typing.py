"""Shared type aliases and protocols."""

from __future__ import annotations

from typing import Any, Literal, Protocol

import numpy.typing as npt

__all__ = ["Alternative", "ArrayLike", "SupportsSummary"]

ArrayLike = npt.ArrayLike
"""Anything that :func:`numpy.asarray` accepts."""

Alternative = Literal["less", "greater", "two-sided"]
"""Direction of the alternative hypothesis for a test on a mean."""


class SupportsSummary(Protocol):
    """Protocol implemented by every monitor that can feed a report."""

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the monitor state."""
        ...
