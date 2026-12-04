"""Multiple testing with e-values.

E-values combine more easily than p-values. The procedures here are valid
under arbitrary dependence between the e-values, which is the typical
situation when several subgroups are monitored on the same stream.

References
----------
Wang, R. and Ramdas, A. (2022). False discovery rate control with e-values.
*Journal of the Royal Statistical Society Series B*, 84(3), 822-852.

Vovk, V. and Wang, R. (2021). E-values: calibration, combination and
applications. *The Annals of Statistics*, 49(3), 1736-1754.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from anywatch._utils.typing import ArrayLike
from anywatch._utils.validation import as_float_array, check_alpha
from anywatch.exceptions import ValidationError

__all__ = ["bonferroni_evalues", "ebh", "merge_evalues"]


def _check_evalues(evalues: ArrayLike) -> npt.NDArray[np.float64]:
    arr = np.atleast_1d(np.asarray(evalues, dtype=np.float64))
    if arr.ndim != 1:
        raise ValidationError("evalues must be one dimensional.")
    if np.any(np.isnan(arr)) or np.any(arr < 0):
        raise ValidationError("evalues must be nonnegative numbers.")
    return arr


def ebh(evalues: ArrayLike, alpha: float = 0.05) -> npt.NDArray[np.bool_]:
    r"""E-Benjamini-Hochberg procedure.

    Rejects the hypotheses with the :math:`k^*` largest e-values, where

    .. math::

        k^* = \max\{k : e_{(k)} \ge K / (\alpha k)\}

    and :math:`e_{(1)} \ge \dots \ge e_{(K)}`. The false discovery rate is
    at most ``alpha`` under any dependence structure.

    Parameters
    ----------
    evalues:
        One e-value per hypothesis.
    alpha:
        Target false discovery rate.

    Returns
    -------
    numpy.ndarray
        Boolean rejection indicator in the input order.

    Examples
    --------
    >>> ebh([100.0, 50.0, 1.0, 0.2], alpha=0.1).tolist()
    [True, True, False, False]
    """
    e = _check_evalues(evalues)
    level = check_alpha(alpha)
    k_total = e.size
    rejected = np.zeros(k_total, dtype=bool)
    if k_total == 0:
        return rejected
    order = np.argsort(-e, kind="stable")
    ranks = np.arange(1, k_total + 1)
    passes = e[order] >= k_total / (level * ranks)
    if passes.any():
        k_star = int(ranks[passes].max())
        rejected[order[:k_star]] = True
    return rejected


def bonferroni_evalues(evalues: ArrayLike, alpha: float = 0.05) -> npt.NDArray[np.bool_]:
    """Reject every hypothesis whose e-value is at least ``K / alpha``.

    Controls the family-wise error rate at ``alpha``. When applied to the
    running maxima of e-processes the control holds uniformly over time.

    Examples
    --------
    >>> bonferroni_evalues([100.0, 50.0, 1.0], alpha=0.05).tolist()
    [True, False, False]
    """
    e = _check_evalues(evalues)
    level = check_alpha(alpha)
    return e >= e.size / level


def merge_evalues(
    evalues: ArrayLike,
    method: Literal["mean", "product"] = "mean",
    weights: ArrayLike | None = None,
) -> float:
    """Combine several e-values into one.

    Parameters
    ----------
    evalues:
        E-values to combine.
    method:
        ``"mean"`` returns a weighted average, which is an e-value under any
        dependence. ``"product"`` returns the product, which is an e-value
        only when the e-values are independent or sequentially valid.
    weights:
        Nonnegative weights for ``"mean"``. They are normalised to sum to one.

    Examples
    --------
    >>> merge_evalues([4.0, 0.0])
    2.0
    """
    e = _check_evalues(evalues)
    if e.size == 0:
        raise ValidationError("evalues must not be empty.")
    if method == "mean":
        if weights is None:
            return float(np.mean(e))
        w = as_float_array(weights, "weights")
        if w.shape != e.shape or np.any(w < 0) or w.sum() <= 0:
            raise ValidationError("weights must be nonnegative, match evalues and not all be zero.")
        return float(np.dot(w / w.sum(), e))
    if method == "product":
        return float(np.prod(e))
    raise ValidationError(f"method must be 'mean' or 'product', got {method!r}.")
