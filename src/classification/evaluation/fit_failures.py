"""Make model-fit failures inside cross-validation visible.

The evaluators used to swallow any exception raised while fitting a fold and
substitute NaN scores, which surfaced later as an unrelated "Input contains NaN"
error (or, worse, a silently skipped family). A dependency upgrade that breaks
one model family should name that family and the real cause.
"""

from __future__ import annotations

import warnings


class ModelFitError(RuntimeError):
    """A model family could not be fit or scored on an evaluation fold."""


class ModelFitWarning(RuntimeWarning):
    """A model family failed on a fold the evaluation can continue without."""


def _describe(model_name: str, context: str, exc: BaseException) -> str:
    return (
        f"Model family '{model_name}' failed during {context}: "
        f"{type(exc).__name__}: {exc}"
    )


def warn_fit_failure(model_name: str, context: str, exc: BaseException) -> None:
    """Warn that ``model_name`` failed on a fold that will be scored as missing."""
    warnings.warn(_describe(model_name, context, exc), ModelFitWarning, stacklevel=2)


def fit_error(model_name: str, context: str, exc: BaseException) -> ModelFitError:
    """Build the error to raise (``from exc``) when a fold cannot be skipped."""
    return ModelFitError(_describe(model_name, context, exc))
