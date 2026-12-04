from __future__ import annotations

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.sequential import BettingCS, EmpiricalBernsteinCS


@pytest.mark.parametrize("cls", [EmpiricalBernsteinCS, BettingCS])
def test_contains_true_mean(cls: type, rng: np.random.Generator) -> None:
    cs = cls(alpha=0.05)
    cs.update(rng.binomial(1, 0.3, size=1000))
    lower, upper = cs.interval
    assert lower <= 0.3 <= upper
    assert 0.0 <= lower <= upper <= 1.0


@pytest.mark.parametrize("cls", [EmpiricalBernsteinCS, BettingCS])
def test_width_shrinks(cls: type, rng: np.random.Generator) -> None:
    cs = cls(alpha=0.05)
    cs.update(rng.uniform(size=100))
    early = cs.width
    cs.update(rng.uniform(size=2000))
    assert cs.width < early


@pytest.mark.parametrize("cls", [EmpiricalBernsteinCS, BettingCS])
def test_running_intersection_is_monotone(cls: type, rng: np.random.Generator) -> None:
    cs = cls(alpha=0.1)
    cs.update(rng.beta(2, 5, size=500))
    hist = cs.history
    assert hist.shape == (500, 2)
    assert np.all(np.diff(hist[:, 0]) >= -1e-12)
    assert np.all(np.diff(hist[:, 1]) <= 1e-12)


def test_betting_is_not_wider_than_eb_for_low_variance(rng: np.random.Generator) -> None:
    x = rng.binomial(1, 0.95, size=1500)
    eb = EmpiricalBernsteinCS().update(x)
    bet = BettingCS(grid_size=1000).update(x)
    assert bet.width <= eb.width + 0.01


def test_estimate_and_summary() -> None:
    cs = EmpiricalBernsteinCS().update([1, 0, 1, 0])
    assert cs.estimate == pytest.approx(0.5)
    summary = cs.summary()
    assert summary["method"] == "EmpiricalBernsteinCS"
    assert summary["n"] == 4
    assert "EmpiricalBernsteinCS" in repr(cs)


def test_invalid_grid_size() -> None:
    with pytest.raises(ValidationError):
        BettingCS(grid_size=5)


def test_history_disabled() -> None:
    cs = EmpiricalBernsteinCS(keep_history=False).update([0.5])
    with pytest.raises(ValidationError):
        _ = cs.history
