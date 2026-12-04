"""Exception classes raised by anywatch."""

from __future__ import annotations

__all__ = [
    "AnywatchError",
    "ReportValidationError",
    "UnknownGroupError",
    "ValidationError",
]


class AnywatchError(Exception):
    """Base class for all errors raised by anywatch."""


class ValidationError(AnywatchError, ValueError):
    """Raised when an argument or an input array is invalid."""


class UnknownGroupError(ValidationError):
    """Raised when a monitor receives a subgroup label it was not configured with."""


class ReportValidationError(AnywatchError):
    """Raised when a report does not conform to the report schema."""
