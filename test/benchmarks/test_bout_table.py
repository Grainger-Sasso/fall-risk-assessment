import numpy as np
import pandas as pd

from src.benchmarks.bout_table import (
    feature_columns,
    participant_table,
    plausible_bout_mask,
    weighted_median,
)


def _bouts(rows):
    frame = pd.DataFrame(rows)
    frame["bout_end"] = frame["bout_start"] + frame["duration_s"]
    return frame


def test_weighted_median_follows_the_weight_and_ignores_nan():
    assert weighted_median(np.array([1.0, 2.0, 10.0]), np.array([1.0, 1.0, 5.0])) == 10.0
    assert weighted_median(np.array([1.0, np.nan, 3.0]), np.array([1.0, 9.0, 1.0])) == 1.0
    assert np.isnan(weighted_median(np.array([np.nan]), np.array([1.0])))


def test_participant_table_weights_long_bouts_over_many_short_ones():
    rows = [
        dict(participant_id="A", faller=1.0, basis="stride", bout_start=float(i),
             duration_s=5.0, n_samples=4, GAIT_SPEED=0.6)
        for i in range(5)
    ]
    rows.append(dict(participant_id="A", faller=1.0, basis="stride", bout_start=99.0,
                     duration_s=300.0, n_samples=400, GAIT_SPEED=1.2))
    table = participant_table(_bouts(rows), "stride")
    assert table.loc["A", "GAIT_SPEED"] == 1.2
    assert table.loc["A", "n_bouts"] == 6 and table.loc["A", "n_samples"] == 420
    unweighted = participant_table(_bouts(rows), "stride", weight_by_samples=False)
    assert unweighted.loc["A", "GAIT_SPEED"] == 0.6


def test_feature_columns_excludes_bookkeeping():
    frame = _bouts([dict(participant_id="A", faller=0.0, basis="stride", bout_start=0.0,
                         duration_s=10.0, n_samples=8, CADENCE=100.0)])
    assert feature_columns(frame) == ["CADENCE"]


def test_plausibility_mask_drops_impossible_gait_but_keeps_slow_walking_and_gaps():
    frame = _bouts([
        dict(participant_id="A", faller=0.0, basis="stride", bout_start=0.0, duration_s=10.0,
             n_samples=8, CADENCE=100.0, STRIDE_TIME=1.2, GAIT_SPEED=1.0),
        # Rhythmic non-walking movement picked up as gait.
        dict(participant_id="A", faller=0.0, basis="stride", bout_start=20.0, duration_s=10.0,
             n_samples=40, CADENCE=300.0, STRIDE_TIME=0.5, GAIT_SPEED=2.2),
        # Slow post-surgical walking is unusual, not impossible.
        dict(participant_id="A", faller=0.0, basis="stride", bout_start=40.0, duration_s=10.0,
             n_samples=6, CADENCE=55.0, STRIDE_TIME=2.2, GAIT_SPEED=0.3),
        # Missing values are not range violations.
        dict(participant_id="A", faller=0.0, basis="epoch", bout_start=0.0, duration_s=10.0,
             n_samples=2, CADENCE=np.nan, STRIDE_TIME=np.nan, GAIT_SPEED=np.nan),
    ])
    assert plausible_bout_mask(frame).tolist() == [True, False, True, True]


def test_load_bout_table_flattens_records_and_reports_unreadable_ones():
    import pytest

    from src.benchmarks.bout_table import load_bout_table
    from test.classification.test_classification_dataset_builder import _FakeDB, _FakeId

    class _DbWithMissingPayload(_FakeDB):
        def list_feature_ids(self):
            return [*super().list_feature_ids(), _FakeId("feat_missing")]

    with pytest.warns(RuntimeWarning, match="feat_missing"):
        table = load_bout_table(_DbWithMissingPayload())

    assert set(table["participant_id"]) == {"u1", "u2", "u3", "u4"}
    stride = table[table["basis"] == "stride"].set_index("participant_id")
    assert stride.loc["u1", "GAIT_SPEED"] == 1.5 and stride.loc["u1", "CADENCE"] == 3.5
    assert stride.loc["u1", "n_samples"] == 2 and stride.loc["u1", "faller"] == 1.0
    assert stride.loc["u2", "faller"] == 0.0
    assert np.isnan(stride.loc["u3", "faller"])  # unknown status stays unlabelled
    assert stride.loc["u4", "n_samples"] == 0 and np.isnan(stride.loc["u4", "GAIT_SPEED"])
