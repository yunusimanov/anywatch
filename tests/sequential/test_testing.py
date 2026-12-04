from __future__ import annotations

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.sequential import PairedDifferenceEProcess, sequential_mean_test


def test_sequential_mean_test_rejects(rng: np.random.Generator) -> None:
    result = sequential_mean_test(rng.binomial(1, 0.7, 500), null_mean=0.9)
    assert result.rejected
    assert result.n == 500
    assert result.estimate == pytest.approx(0.7, abs=0.06)
    assert result.to_dict()["alternative"] == "less"


def test_sequential_mean_test_accepts(rng: np.random.Generator) -> None:
    result = sequential_mean_test(rng.binomial(1, 0.95, 500), null_mean=0.9)
    assert not result.rejected
    assert result.rejection_time is None
    assert result.anytime_pvalue > 0.05


def test_sequential_mean_test_empty() -> None:
    with pytest.raises(ValidationError):
        sequential_mean_test([], null_mean=0.5)


def test_paired_difference_detects_inferiority(rng: np.random.Generator) -> None:
    reference = rng.binomial(1, 0.9, 800)
    current = rng.binomial(1, 0.8, 800)
    test = PairedDifferenceEProcess(margin=-0.02, alternative="less")
    test.update(current, reference)
    assert test.rejected
    assert test.estimate < 0
    assert test.summary()["margin"] == -0.02


def test_paired_difference_no_alarm_when_equal(rng: np.random.Generator) -> None:
    a = rng.binomial(1, 0.9, 800)
    test = PairedDifferenceEProcess(margin=-0.05).update(a, a)
    assert not test.rejected
    assert test.estimate == 0.0
    assert test.n == 800
    assert test.anytime_pvalue == 1.0
    assert test.rejection_time is None
    assert test.evalue <= 1.0


def test_paired_difference_validation() -> None:
    with pytest.raises(ValidationError):
        PairedDifferenceEProcess(margin=1.0)
    with pytest.raises(ValidationError):
        PairedDifferenceEProcess().update([1, 0], [1])
