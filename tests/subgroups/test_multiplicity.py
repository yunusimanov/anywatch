from __future__ import annotations

import numpy as np
import pytest

from anywatch.exceptions import ValidationError
from anywatch.subgroups import bonferroni_evalues, ebh, merge_evalues


def test_ebh_basic() -> None:
    assert ebh([100.0, 50.0, 1.0, 0.2], alpha=0.1).tolist() == [True, True, False, False]


def test_ebh_order_invariant() -> None:
    e = np.array([0.5, 80.0, 3.0, 45.0])
    perm = np.array([2, 0, 3, 1])
    np.testing.assert_array_equal(ebh(e)[perm], ebh(e[perm]))


def test_ebh_nothing_and_empty() -> None:
    assert not ebh([1.0, 1.0, 1.0]).any()
    assert ebh([]).size == 0


def test_ebh_dominates_bonferroni() -> None:
    e = [40.0, 39.0, 38.0, 37.0]
    assert ebh(e, 0.1).sum() >= bonferroni_evalues(e, 0.1).sum()


def test_ebh_fdr_under_null() -> None:
    rng = np.random.default_rng(3)
    k, reps, alpha = 20, 2000, 0.2
    false_discovery_props = []
    for _ in range(reps):
        # Likelihood-ratio e-values for N(0,1) null against N(1,1).
        z = rng.normal(size=k)
        e = np.exp(z - 0.5)
        false_discovery_props.append(float(ebh(e, alpha).any()))
    assert np.mean(false_discovery_props) <= alpha


def test_bonferroni() -> None:
    assert bonferroni_evalues([100.0, 50.0, 1.0], 0.05).tolist() == [True, False, False]


def test_merge() -> None:
    assert merge_evalues([4.0, 0.0]) == 2.0
    assert merge_evalues([2.0, 3.0], method="product") == 6.0
    assert merge_evalues([4.0, 0.0], weights=[3, 1]) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: merge_evalues([]),
        lambda: merge_evalues([1.0], method="max"),  # type: ignore[arg-type]
        lambda: merge_evalues([1.0, 2.0], weights=[1.0]),
        lambda: ebh([-1.0]),
        lambda: ebh([[1.0]]),
    ],
)
def test_validation(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        call()
