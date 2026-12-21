import numpy as np
import pandas as pd
import pytest

from src.benchmarks.reliability import (
    agreement_stats,
    daily_table,
    days_needed,
    icc_oneway,
    reliability_table,
    spearman_brown,
)


def _simulate(n_subjects, n_days, between_sd, within_sd, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(1.0, between_sd, size=n_subjects)
    return [t + rng.normal(0.0, within_sd, size=n_days) for t in truth]


def test_icc_recovers_known_variance_components():
    result = icc_oneway(_simulate(400, 5, between_sd=0.2, within_sd=0.1))
    assert result["icc"] == pytest.approx(0.8, abs=0.04)  # 0.04 / (0.04 + 0.01)
    assert result["sem"] == pytest.approx(0.1, abs=0.01)
    assert result["mdc95"] == pytest.approx(1.96 * np.sqrt(2) * 0.1, abs=0.03)


def test_icc_is_zero_when_people_do_not_differ_and_handles_unbalanced_days():
    rng = np.random.default_rng(1)
    groups = [rng.normal(size=rng.integers(2, 6)) for _ in range(300)]
    groups.append(np.array([1.0]))  # a single day carries no within-person information
    groups.append(np.array([np.nan, 2.0]))
    result = icc_oneway(groups)
    assert result["n_subjects"] == 300
    assert result["icc"] == pytest.approx(0.0, abs=0.08)


def test_spearman_brown_and_days_needed_are_inverse():
    assert spearman_brown(0.5, 3) == pytest.approx(0.75)
    assert spearman_brown(0.5, days_needed(0.5, 0.9)) == pytest.approx(0.9)
    assert days_needed(0.95, 0.9) == 1.0
    assert days_needed(0.0, 0.8) == float("inf")


def _bout(participant, start, duration, strides, speed):
    return dict(participant_id=participant, faller=0.0, basis="stride", bout_start=start,
                bout_end=start + duration, duration_s=duration, n_samples=strides,
                GAIT_SPEED=speed)


def test_daily_table_splits_days_and_drops_a_cut_off_last_day():
    day = 86400.0
    bouts = pd.DataFrame([
        _bout("A", 0.0, 120.0, 100, 1.0),
        _bout("A", 0.5 * day, 60.0, 60, 1.0),
        _bout("A", 1.2 * day, 300.0, 250, 1.2),
        _bout("A", 1.9 * day, 30.0, 20, 1.2),
        # Recording ends two hours into day 2: not a low-activity day.
        _bout("A", 2.05 * day, 60.0, 50, 0.8),
    ])
    daily = daily_table(bouts, min_day_samples=50)
    assert daily["day"].tolist() == [0, 1]
    assert daily["walking_minutes"].tolist() == [3.0, 5.5]
    assert daily["n_strides"].tolist() == [160, 270]
    assert daily["GAIT_SPEED"].tolist() == [1.0, 1.2]


def test_daily_table_withholds_gait_values_on_days_with_too_little_walking():
    bouts = pd.DataFrame([_bout("A", 0.0, 10.0, 8, 1.0), _bout("A", 80000.0, 10.0, 8, 1.0)])
    daily = daily_table(bouts, min_day_samples=50)
    assert daily["n_strides"].tolist() == [16]
    assert np.isnan(daily["GAIT_SPEED"].iloc[0])


def test_reliability_table_reports_units_and_averaging_gain():
    rows = []
    for subject, values in enumerate(_simulate(80, 3, between_sd=0.2, within_sd=0.1, seed=3)):
        rows += [dict(participant_id=f"P{subject}", day=d, GAIT_SPEED=v) for d, v in enumerate(values)]
    table = reliability_table(pd.DataFrame(rows), ["GAIT_SPEED", "ABSENT"], n_bootstrap=50)
    row = table.iloc[0]
    assert len(table) == 1 and row["n_participants"] == 80 and row["n_days"] == 240
    assert row["icc_ci_lower"] <= row["icc_1day"] <= row["icc_ci_upper"]
    assert row["icc_7day_mean"] > row["icc_3day_mean"] > row["icc_1day"]
    assert row["mdc95_7day_mean"] == pytest.approx(row["mdc95_1day"] / np.sqrt(7))


def test_agreement_stats_separates_bias_from_scatter():
    reference = np.linspace(0.6, 1.4, 50)
    stats = agreement_stats(reference, reference + 0.1)
    assert stats["bias"] == pytest.approx(0.1) and stats["sd_of_differences"] == pytest.approx(0.0, abs=1e-12)
    assert stats["pearson_r"] == pytest.approx(1.0)
    assert stats["mean_absolute_error"] == pytest.approx(0.1)
    assert agreement_stats([1.0, np.nan], [1.0, 2.0]) == {"n": 1}
