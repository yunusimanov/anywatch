from __future__ import annotations

import numpy as np
import pytest

from anywatch.drift import ChangeDetector, PerformanceDegradationDetector
from anywatch.exceptions import ValidationError


def test_degradation_detected(rng: np.random.Generator) -> None:
    detector = PerformanceDegradationDetector(baseline=0.92, tolerance=0.02)
    alarms = detector.update(rng.binomial(1, 0.8, 1500))
    assert detector.degraded
    assert alarms[0].severity == "critical"
    assert detector.history.size == 1500
    assert detector.summary()["details"][0]["acceptable_level"] == pytest.approx(0.9)


def test_degradation_quiet(rng: np.random.Generator) -> None:
    detector = PerformanceDegradationDetector(baseline=0.92, tolerance=0.02)
    assert detector.update(rng.binomial(1, 0.93, 1500)) == []
    assert detector.estimate > 0.9
    assert detector.n == 1500
    assert detector.alarms == []
    assert detector.evalue < 20


def test_lower_is_better(rng: np.random.Generator) -> None:
    detector = PerformanceDegradationDetector(0.05, tolerance=0.01, higher_is_better=False)
    detector.update(rng.binomial(1, 0.15, 1000))
    assert detector.degraded
    assert "above" in detector.alarms[0].message


def test_degradation_validation() -> None:
    with pytest.raises(ValidationError):
        PerformanceDegradationDetector(0.9, tolerance=-0.1)
    with pytest.raises(ValidationError):
        PerformanceDegradationDetector(0.05, tolerance=0.1)


def test_change_detector_finds_late_change(rng: np.random.Generator) -> None:
    x = np.r_[rng.binomial(1, 0.96, 3000), rng.binomial(1, 0.80, 1000)]
    detector = ChangeDetector(pre_change_mean=0.93, arl=1000, restart=False)
    alarms = detector.update(x)
    assert alarms
    assert 3000 < alarms[0].time < 3400


@pytest.mark.parametrize("statistic", ["sr", "cusum"])
def test_change_detector_average_run_length(statistic: str) -> None:
    """Under no change the mean time to the first false alarm is at least arl."""
    rng = np.random.default_rng(5)
    arl = 50
    run_lengths = []
    for _ in range(60):
        detector = ChangeDetector(0.9, arl=arl, statistic=statistic, restart=False)  # type: ignore[arg-type]
        x = rng.binomial(1, 0.9, 3000)
        alarms = detector.update(x)
        run_lengths.append(alarms[0].time if alarms else 3000)
    assert np.mean(run_lengths) >= arl


def test_change_detector_increase_and_restart(rng: np.random.Generator) -> None:
    detector = ChangeDetector(0.1, direction="increase", arl=100, restart=True)
    detector.update(rng.binomial(1, 0.4, 600))
    assert len(detector.alarms) >= 2
    assert detector.summary()["details"][0]["n_alarms"] == len(detector.alarms)
    detector.reset()
    assert detector.n == 0
    assert detector.value == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"direction": "down"},
        {"statistic": "glr"},
        {"arl": 1.0},
        {"n_bets": 0},
    ],
)
def test_change_detector_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChangeDetector(0.5, **kwargs)  # type: ignore[arg-type]
