"""The elastic-net family must build and fit on the installed scikit-learn."""

import warnings

import numpy as np
import pytest

from src.classification.evaluation.fit_failures import (
    ModelFitError,
    ModelFitWarning,
    fit_error,
    warn_fit_failure,
)
from src.classification.models.model_factory import create_model
from src.classification.models.sklearn_compat import (
    LOGISTIC_USES_ALPHA,
    elastic_net_logistic_regression,
    logistic_regularization_grid,
)


def _toy_data(n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_elastic_net_logistic_regression_fits_without_deprecation_warnings():
    X, y = _toy_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        model = elastic_net_logistic_regression(
            C=0.1, l1_ratio=0.9, max_iter=5000
        ).fit(X, y)
    # A strong, mostly-L1 penalty has to zero out some of the noise features.
    assert np.sum(model.coef_ == 0.0) >= 1
    assert model.coef_[0, 0] > 0


def test_regularization_grid_matches_installed_parameter_name():
    grid = logistic_regularization_grid([0.1, 10.0])
    if LOGISTIC_USES_ALPHA:
        assert grid == {"clf__alpha": [10.0, 0.1]}
    else:
        assert grid == {"clf__C": [0.1, 10.0]}


@pytest.mark.parametrize("fast_mode", [True, False])
def test_elastic_net_family_grid_is_valid_for_its_pipeline(fast_mode):
    model = create_model(
        "logistic_regression_elastic_net", fast_mode=fast_mode, enable_tuning=True
    )
    pipeline = model.build_pipeline()
    valid = set(pipeline.get_params())
    assert set(model.param_grid()) <= valid


def test_elastic_net_family_fits_and_predicts_with_tuning():
    X, y = _toy_data()
    model = create_model(
        "logistic_regression_elastic_net", fast_mode=True, enable_tuning=True
    )
    model.fit(X, y, groups=None)
    probs = model.predict_proba(X)
    assert probs.shape == (len(y),)
    assert np.all(np.isfinite(probs))


def test_fit_failures_name_the_family_and_the_cause():
    cause = TypeError("unexpected keyword argument 'penalty'")
    error = fit_error("some_family", "outer evaluation fold", cause)
    assert isinstance(error, ModelFitError)
    assert "some_family" in str(error) and "penalty" in str(error)
    with pytest.warns(ModelFitWarning, match="some_family.*penalty"):
        warn_fit_failure("some_family", "inner fold", cause)
