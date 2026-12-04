from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from anywatch import __version__
from anywatch.cli import main
from anywatch.datasets import make_classification_stream


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    stream = make_classification_stream(
        3000, groups=["a", "b"], prevalence=0.3, sensitivity={"a": 0.95, "b": 0.8}, seed=4
    )
    path = tmp_path / "cases.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y_true", "y_pred", "site"])
        writer.writerows(zip(stream.y_true, stream.y_pred, stream.group, strict=True))
    return path


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_markdown_to_stdout(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(csv_path), "--target", "0.9", "--group-col", "site"])
    assert code == 0
    out = capsys.readouterr().out
    assert "# Post-market monitoring report" in out
    assert "sensitivity[b]" in out


def test_json_pccp_to_file(csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    code = main(
        [
            "report",
            str(csv_path),
            "--target",
            "0.9",
            "--group-col",
            "site",
            "--framework",
            "pccp",
            "--format",
            "json",
            "--output",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["overall_status"] == "alarm"
    assert data["audit"]["verified"] is True


def test_html_without_groups(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(csv_path), "--target", "0.5", "--format", "html"])
    assert code == 0
    assert "NO ALARM" in capsys.readouterr().out


def test_missing_column(csv_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(csv_path), "--target", "0.9", "--group-col", "hospital"])
    assert code == 1
    assert "not found" in capsys.readouterr().err


def test_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["report", str(tmp_path / "nope.csv"), "--target", "0.9"])
    assert code == 1
    assert "error" in capsys.readouterr().err
