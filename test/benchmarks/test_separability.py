import numpy as np
import pandas as pd
import pytest

from src.benchmarks.separability import (
    cohens_d,
    hanley_mcneil_se,
    minimum_detectable_auc,
    separability_report,
)


def test_minimum_detectable_auc_shrinks_with_cohort_size():
    small = minimum_detectable_auc(31, 39)
    large = minimum_detectable_auc(310, 390)
    assert 0.65 < small < 0.72
    assert 0.5 < large < small
    # At the detectable AUC the gap to chance is ~2.8 standard errors.
    assert (small - 0.5) / hanley_mcneil_se(small, 31, 39) > 2.5


def test_cohens_d_sign_is_fallers_minus_non_fallers():
    y = np.array([1] * 50 + [0] * 50)
    values = np.r_[np.full(50, 2.0), np.full(50, 1.0)] + np.random.default_rng(0).normal(size=100)
    assert cohens_d(values, y) == pytest.approx(1.0, abs=0.35)


def _cohort(shift, seed=0, n=70):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n - n // 2)]
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"F{i}" for i in range(5)] + ["GAIT_SPEED"])
    frame["GAIT_SPEED"] -= shift * y
    frame["faller"] = y
    frame["n_bouts"] = 1
    frame["n_samples"] = 80
    frame["CONSTANT"] = 1.0  # carries no information and must be dropped
    return frame


def test_report_finds_a_planted_effect_and_names_it():
    report = separability_report(_cohort(shift=1.5), n_permutations=200, n_model_permutations=20)
    assert report["n_features"] == 6
    assert report["univariate"]["top"][0]["feature"] == "GAIT_SPEED"
    assert report["univariate"]["n_familywise_p_below_0.05"] >= 1
    assert report["prespecified"]["GAIT_SPEED"]["auc"] > 0.75
    assert report["all_features_fixed_model"]["auc"] > 0.7


def test_report_stays_at_chance_on_noise():
    report = separability_report(_cohort(shift=0.0), n_permutations=200, n_model_permutations=20)
    assert report["univariate"]["n_familywise_p_below_0.05"] == 0
    assert 0.25 < report["all_features_fixed_model"]["auc"] < 0.75
