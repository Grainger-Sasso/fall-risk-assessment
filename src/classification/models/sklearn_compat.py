"""Shims for scikit-learn API changes that affect the classifier families.

``LogisticRegression`` changed twice in quick succession:

* 1.8 deprecated ``penalty``; the penalty is implied by ``l1_ratio``.
* 1.10 removed ``penalty`` and deprecated ``C`` in favour of ``alpha``
  (``alpha = 1 / C``).

Releases before 1.8 still need ``penalty="elasticnet"``. The helpers below build
the same elastic-net model, and the same regularization grid, on every side of
those changes.
"""

from __future__ import annotations

import inspect
from typing import Dict, List, Sequence

import sklearn
from sklearn.linear_model import LogisticRegression

_LOGISTIC_PARAMS = inspect.signature(LogisticRegression.__init__).parameters

#: True on scikit-learn >= 1.10, where regularization strength is ``alpha``.
LOGISTIC_USES_ALPHA: bool = "alpha" in _LOGISTIC_PARAMS

_SKLEARN_VERSION = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
#: True before scikit-learn 1.8, where elastic net must be requested by name.
_LOGISTIC_NEEDS_PENALTY: bool = _SKLEARN_VERSION < (1, 8)


def elastic_net_logistic_regression(
    C: float = 1.0, l1_ratio: float = 0.5, **kwargs
) -> LogisticRegression:
    """Elastic-net logistic regression (saga) with inverse strength ``C``."""
    if LOGISTIC_USES_ALPHA:
        return LogisticRegression(
            alpha=1.0 / C, l1_ratio=l1_ratio, solver="saga", **kwargs
        )
    if _LOGISTIC_NEEDS_PENALTY:
        kwargs["penalty"] = "elasticnet"
    return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", **kwargs)


def logistic_regularization_grid(
    c_values: Sequence[float], step: str = "clf"
) -> Dict[str, List[float]]:
    """Grid entry for the inverse strengths ``c_values`` on pipeline step ``step``."""
    if LOGISTIC_USES_ALPHA:
        return {f"{step}__alpha": [1.0 / float(c) for c in c_values]}
    return {f"{step}__C": [float(c) for c in c_values]}
