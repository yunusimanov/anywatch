"""Template rendering for reports."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

__all__ = ["render"]


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    if value == "inf":
        return "infinity"
    return str(value)


def _cell(value: Any) -> str:
    """Format a value for a Markdown table cell."""
    return _fmt(value).replace("|", "\\|").replace("\n", " ")


def _label(key: str) -> str:
    """Turn a dictionary key into a column heading."""
    return key.replace("_", " ").capitalize()


@lru_cache(maxsize=1)
def _environment() -> Environment:
    env = Environment(
        loader=PackageLoader("anywatch.reporting", "templates"),
        autoescape=select_autoescape(enabled_extensions=("html.j2",), default_for_string=False),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters["fmt"] = _fmt
    env.filters["cell"] = _cell
    env.filters["label"] = _label
    return env


def render(template: str, fmt: str, report: dict[str, Any]) -> str:
    """Render ``report`` with ``<template>.<fmt>.j2``."""
    return _environment().get_template(f"{template}.{fmt}.j2").render(report=report)
