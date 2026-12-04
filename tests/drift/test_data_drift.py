from __future__ import annotations

import numpy as np
import pytest

from anywatch.drift import MeanShiftDetector, QuantileDriftDetector, population_stability_index
from anywatch.exceptions import ValidationError


def test_psi_small_without_shift(rng: np.random.Generator) -> None:
    ref = rng.normal(size=5000)
    assert population_stability_index(ref, rng.normal(size=5000)) < 0.05


def test_psi_large_with_shift(rng: np.random.Generator) -> None:
    ref = rng.normal(size=5000)
    assert population_stability_index(ref, rng.normal(loc=1.0, size=5000)) > 0.25


def test_psi_validation(rng: np.random.Generator) -> None:
    with pytest.raises(ValidationError):
        population_stability_index([1.0, 2.0], [1.0])
    with pytest.raises(ValidationError):
        population_stability_index(rng.normal(size=100), [0.0], bins=1)


def test_mean_shift_detects(rng: np.random.Generator) -> None:
    detector = MeanShiftDetector.from_reference(rng.uniform(0, 10, 2000), lower=0, upper=10)
    alarms = detector.update(rng.uniform(2, 10, 400))
    assert detector.drift_detected
    assert len(alarms) == 1
    assert detector.estimate > 5.5
    assert detector.summary()["alarm"] is True


def test_mean_shift_quiet_without_change(rng: np.random.Generator) -> None:
    detector = MeanShiftDetector(reference_mean=5.0, lower=0, upper=10)
    assert detector.update(rng.uniform(0, 10, 2000)) == []
    assert detector.n == 2000
    assert detector.alarms == []
    assert detector.evalue < 20


def test_mean_shift_validation() -> None:
    with pytest.raises(ValidationError):
        MeanShiftDetector(0.5, lower=1, upper=0)
    with pytest.raises(ValidationError):
        MeanShiftDetector(2.0, lower=0, upper=1)
    detector = MeanShiftDetector(0.5, lower=0, upper=1)
    with pytest.raises(ValidationError):
        detector.update([1.5])


def test_quantile_drift_detects_scale_change(rng: np.random.Generator) -> None:
    detector = QuantileDriftDetector(rng.normal(size=5000))
    detector.update(rng.normal(scale=2.0, size=1500))
    assert detector.drift_detected
    assert detector.evalues.shape == (5,)
    sources = {a.source for a in detector.alarms}
    assert any("q=0.1" in s or "q=0.9" in s for s in sources)


def test_quantile_drift_quiet(rng: np.random.Generator) -> None:
    detector = QuantileDriftDetector(rng.normal(size=20000))
    detector.update(rng.normal(size=1500))
    assert not detector.drift_detected
    summary = detector.summary()
    assert summary["n"] == 1500
    assert len(summary["details"]) == 5


def test_quantile_drift_validation() -> None:
    with pytest.raises(ValidationError):
        QuantileDriftDetector([1.0] * 5)
    with pytest.raises(ValidationError):
        QuantileDriftDetector(np.arange(100.0), quantiles=(0.0, 0.5))
