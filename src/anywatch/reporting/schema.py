"""Validation of report dictionaries against the bundled JSON schema.

Only the subset of JSON Schema used by ``schemas/report.schema.json`` is
implemented (``type``, ``required``, ``properties``, ``items`` and
``enum``), so no extra dependency is needed.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

from anywatch.exceptions import ReportValidationError

__all__ = ["load_schema", "validate_report"]

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "null": (type(None),),
}


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    """Return the report JSON schema as a dictionary."""
    text = (
        resources.files("anywatch.reporting")
        .joinpath("schemas/report.schema.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(text)  # type: ignore[no-any-return]


def _type_ok(value: Any, expected: str | list[str]) -> bool:
    names = [expected] if isinstance(expected, str) else expected
    for name in names:
        types = _TYPES[name]
        if name in ("number", "integer") and isinstance(value, bool):
            continue
        if isinstance(value, types):
            return True
    return False


def _validate(value: Any, schema: dict[str, Any], path: str) -> None:
    if "type" in schema and not _type_ok(value, schema["type"]):
        raise ReportValidationError(
            f"{path}: expected type {schema['type']}, got {type(value).__name__}."
        )
    if "enum" in schema and value not in schema["enum"]:
        raise ReportValidationError(f"{path}: {value!r} is not one of {schema['enum']}.")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ReportValidationError(f"{path}: missing required field {key!r}.")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                _validate(value[key], sub, f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{i}]")


def validate_report(report: dict[str, Any]) -> None:
    """Raise :class:`~anywatch.exceptions.ReportValidationError` if invalid."""
    _validate(report, load_schema(), "report")
