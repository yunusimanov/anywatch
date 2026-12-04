from __future__ import annotations

import math

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.sequential import BettingEProcess
from anywatch.sequential.evalues import RunningMoments, safe_exp


def test_initial_state() -> None:
    test = BettingEProcess(0.9)
    assert test.n == 0
    assert test.evalue == 1.0
    assert test.max_evalue == 1.0
    assert test.anytime_pvalue == 1.0
    assert not test.rejected
    assert test.rejection_time is None
    assert math.isnan(test.estimate)


@pytest.mark.parametrize("alternative", ["less", "greater", "two-sided"])
def test_evalue_stays_positive_at_extremes(alternative: str) -> None:
    test = BettingEProcess(0.5, alternative=alternative)  # type: ignore[arg-type]
    test.update([0.0, 1.0] * 50 + [0.0] * 20 + [1.0] * 20)
    assert test.evalue > 0
    assert np.all(test.history > 0)


def test_detects_low_mean(rng: np.random.Generator) -> None:
    test = BettingEProcess(0.9, alternative="less", alpha=0.05)
    test.update(rng.binomial(1, 0.75, size=600))
    assert test.rejected
    assert test.rejection_time is not None
    assert test.rejection_time <= 600
    assert test.anytime_pvalue <= 0.05
    assert test.rejection_evalue >= 20
    assert test.rejection_estimate < 0.9


def test_detects_high_mean(rng: np.random.Generator) -> None:
    test = BettingEProcess(0.1, alternative="greater")
    test.update(rng.binomial(1, 0.3, size=500))
    assert test.rejected


def test_two_sided_detects_both_directions(rng: np.random.Generator) -> None:
    low = BettingEProcess(0.5, alternative="two-sided").update(rng.binomial(1, 0.3, 500))
    high = BettingEProcess(0.5, alternative="two-sided").update(rng.binomial(1, 0.7, 500))
    assert low.rejected
    assert high.rejected


def test_does_not_bet_in_wrong_direction() -> None:
    test = BettingEProcess(0.5, alternative="less")
    test.update(np.ones(200))
    assert test.evalue <= 1.0 + 1e-12


def test_rejection_is_sticky_and_monotone_max(rng: np.random.Generator) -> None:
    test = BettingEProcess(0.9, alternative="less")
    test.update(rng.binomial(1, 0.6, 300))
    first = test.rejection_time
    test.update(np.ones(2000))
    assert test.rejected
    assert test.rejection_time == first
    assert test.max_evalue >= test.evalue


def test_batch_equals_streaming(rng: np.random.Generator) -> None:
    x = rng.uniform(size=300)
    a = BettingEProcess(0.4, "two-sided").update(x)
    b = BettingEProcess(0.4, "two-sided")
    for value in x:
        b.update(value)
    np.testing.assert_allclose(a.history, b.history)


def test_reset(rng: np.random.Generator) -> None:
    test = BettingEProcess(0.9).update(rng.binomial(1, 0.5, 100))
    test.reset()
    assert test.n == 0
    assert test.evalue == 1.0
    assert not test.rejected


def test_summary_and_repr(rng: np.random.Generator) -> None:
    test = BettingEProcess(0.8).update(rng.binomial(1, 0.8, 50))
    summary = test.summary()
    assert summary["n"] == 50
    assert set(summary) >= {"evalue", "max_evalue", "anytime_pvalue", "rejected"}
    assert "BettingEProcess" in repr(test)


def test_history_disabled() -> None:
    test = BettingEProcess(0.5, keep_history=False).update([1, 0])
    with pytest.raises(ValidationError):
        _ = test.history


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"null_mean": 0.0}, "null_mean"),
        ({"null_mean": 1.0}, "null_mean"),
        ({"null_mean": 0.5, "alpha": 1.5}, "alpha"),
        ({"null_mean": 0.5, "alternative": "both"}, "alternative"),
        ({"null_mean": 0.5, "max_bet_fraction": 1.0}, "max_bet_fraction"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        BettingEProcess(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [[1.2], [-0.1], [float("nan")], [[0.1, 0.2]]])
def test_invalid_observations(bad: list[object]) -> None:
    with pytest.raises(ValidationError):
        BettingEProcess(0.5).update(bad)  # type: ignore[arg-type]


def test_running_moments_prior() -> None:
    moments = RunningMoments()
    assert moments.mean == 0.5
    assert moments.variance == 0.25
    moments.update(1.0)
    assert moments.mean == pytest.approx(0.75)


def test_safe_exp() -> None:
    assert safe_exp(0.0) == 1.0
    assert safe_exp(1e6) == math.inf
