"""Simulation checks of the anytime-valid guarantees.

Each test runs many independent streams under the null hypothesis and
checks that the frequency of ever rejecting, or of the confidence sequence
ever missing the true mean, stays below alpha with a binomial tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from anywatch.sequential import BettingEProcess, EmpiricalBernsteinCS

ALPHA = 0.1
N_REPS = 300
N_OBS = 400


def _upper_tolerance(alpha: float, reps: int) -> float:
    return alpha + 3.0 * np.sqrt(alpha * (1 - alpha) / reps)


@pytest.mark.parametrize(
    ("alternative", "null_mean"),
    [("less", 0.9), ("greater", 0.2), ("two-sided", 0.5)],
)
def test_type_one_error_at_boundary(alternative: str, null_mean: float) -> None:
    rng = np.random.default_rng(7)
    rejections = 0
    for _ in range(N_REPS):
        test = BettingEProcess(null_mean, alternative, ALPHA, keep_history=False)  # type: ignore[arg-type]
        test.update(rng.binomial(1, null_mean, size=N_OBS))
        rejections += test.rejected
    assert rejections / N_REPS <= _upper_tolerance(ALPHA, N_REPS)


def test_type_one_error_composite_null() -> None:
    """A mean strictly inside the null region is rejected even less often."""
    rng = np.random.default_rng(11)
    rejections = 0
    for _ in range(N_REPS):
        test = BettingEProcess(0.85, "less", ALPHA, keep_history=False)
        test.update(rng.binomial(1, 0.9, size=N_OBS))
        rejections += test.rejected
    assert rejections / N_REPS <= ALPHA / 2


def test_confidence_sequence_time_uniform_coverage() -> None:
    rng = np.random.default_rng(13)
    misses = 0
    for _ in range(N_REPS):
        cs = EmpiricalBernsteinCS(alpha=ALPHA, running_intersection=False)
        cs.update(rng.beta(2, 3, size=N_OBS))
        hist = cs.history
        missed = np.any((hist[:, 0] > 0.4) | (hist[:, 1] < 0.4))
        misses += bool(missed)
    assert misses / N_REPS <= _upper_tolerance(ALPHA, N_REPS)


@pytest.mark.slow
def test_power_increases_with_effect_size() -> None:
    rng = np.random.default_rng(17)
    rates = []
    for true_mean in (0.88, 0.85, 0.8):
        hits = 0
        for _ in range(100):
            test = BettingEProcess(0.9, "less", 0.05, keep_history=False)
            test.update(rng.binomial(1, true_mean, size=1000))
            hits += test.rejected
        rates.append(hits / 100)
    assert rates[0] <= rates[1] <= rates[2]
    assert rates[2] > 0.9
