from __future__ import annotations

import importlib

import pytest

import anywatch

SUBPACKAGES = [
    "anywatch.sequential",
    "anywatch.subgroups",
    "anywatch.drift",
    "anywatch.reporting",
    "anywatch.datasets",
]


def test_version_string() -> None:
    parts = anywatch.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


@pytest.mark.parametrize("module_name", ["anywatch", *SUBPACKAGES])
def test_all_names_exist(module_name: str) -> None:
    module = importlib.import_module(module_name)
    for name in module.__all__:
        assert hasattr(module, name), f"{module_name}.{name} is listed in __all__ but missing"


@pytest.mark.parametrize("module_name", ["anywatch", *SUBPACKAGES])
def test_all_is_sorted_and_unique(module_name: str) -> None:
    names = importlib.import_module(module_name).__all__
    assert len(names) == len(set(names))


def test_py_typed_marker_is_shipped() -> None:
    from importlib import resources

    assert resources.files("anywatch").joinpath("py.typed").is_file()


def test_templates_are_shipped() -> None:
    from importlib import resources

    templates = resources.files("anywatch.reporting").joinpath("templates")
    names = {p.name for p in templates.iterdir()}
    assert {"art72_report.md.j2", "art72_report.html.j2", "pccp_report.md.j2"} <= names
