"""Flatten ``RecordFeatures`` into one row per walking bout.

Every benchmark in this package starts from the same table: one row per
``(participant, basis, bout)`` holding the bout's start/end time, how many
samples (strides or epochs) it contains, and the median of each feature over
those samples. Medians keep one bad stride from moving a bout's value.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data_model.features.bout_features import BoutFeatures
from src.data_model.features.record_features import RecordFeatures

META_COLUMNS = [
    "participant_id",
    "faller",
    "basis",
    "bout_start",
    "bout_end",
    "duration_s",
    "n_samples",
]


def _feature_name(name) -> str:
    return str(getattr(name, "name", name))


def bout_rows(bouts: BoutFeatures) -> pd.DataFrame:
    """One row per bout: timing, usable sample count and per-feature medians."""
    features = np.asarray(bouts.features, dtype=float)
    names = [_feature_name(name) for name in bouts.feature_names]
    starts = np.asarray(bouts.bout_starts, dtype=float).reshape(-1)
    ends = np.asarray(bouts.bout_ends, dtype=float).reshape(-1)
    if features.size == 0 or features.shape[0] == 0:
        return pd.DataFrame(columns=["bout_start", "bout_end", "duration_s", "n_samples", *names])
    usable = np.isfinite(features).any(axis=1)  # (bout, sample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN feature in a bout
        medians = np.nanmedian(features, axis=2)  # (bout, feature)
    table = pd.DataFrame(medians, columns=names)
    table.insert(0, "n_samples", usable.sum(axis=1).astype(int))
    table.insert(0, "duration_s", ends - starts)
    table.insert(0, "bout_end", ends)
    table.insert(0, "bout_start", starts)
    return table


def record_bout_table(
    record: RecordFeatures, participant_id: str, faller: Optional[int]
) -> pd.DataFrame:
    """Bout rows for both bases of one record, tagged with participant and label."""
    frames = []
    for basis, bouts in (("stride", record.stride_features), ("epoch", record.epoch_features)):
        frame = bout_rows(bouts)
        frame.insert(0, "basis", basis)
        frame.insert(0, "faller", np.nan if faller is None else float(faller))
        frame.insert(0, "participant_id", participant_id)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False)


def _faller_label(user) -> Optional[int]:
    label = user.clinical_demographic_data.faller_status.to_bool()
    return None if label is None else int(label)


def load_bout_table(db_manager, verbose: bool = False) -> pd.DataFrame:
    """Bout table for every feature record in an indexed assessment database.

    Records whose payload cannot be loaded are skipped with a warning so one
    missing file does not hide the rest of a cohort.
    """
    frames: List[pd.DataFrame] = []
    skipped: Dict[str, str] = {}
    for feature_id in db_manager.list_feature_ids():
        try:
            record = db_manager.load_features(feature_id)
            user_id = record.feature_metadata.user_identifier
            user = db_manager.load_user(user_id)
        except Exception as exc:  # noqa: BLE001 - reported below
            skipped[str(getattr(feature_id, "value", feature_id))] = f"{type(exc).__name__}: {exc}"
            continue
        participant_id = str(getattr(user_id, "value", user_id))
        frames.append(record_bout_table(record, participant_id, _faller_label(user)))
        if verbose:
            print(f"[bout-table] {participant_id}: {len(frames[-1])} bout rows")
    if skipped:
        warnings.warn(
            f"{len(skipped)} feature record(s) could not be loaded and were skipped: "
            + "; ".join(f"{key} ({reason[:80]})" for key, reason in skipped.items()),
            RuntimeWarning,
            stacklevel=2,
        )
    if not frames:
        return pd.DataFrame(columns=META_COLUMNS)
    return pd.concat(frames, ignore_index=True, sort=False)


def feature_columns(table: pd.DataFrame) -> List[str]:
    return [column for column in table.columns if column not in META_COLUMNS]


def participant_table(
    bouts: pd.DataFrame,
    basis: str,
    min_bout_samples: int = 1,
    weight_by_samples: bool = True,
) -> pd.DataFrame:
    """One row per participant: a typical value of each feature over their bouts.

    With ``weight_by_samples`` each bout counts in proportion to its strides or
    epochs (a weighted median), so a participant's value reflects how they
    usually walk rather than how many short bouts they happened to have.
    """
    subset = bouts[(bouts["basis"] == basis) & (bouts["n_samples"] >= min_bout_samples)]
    names = [name for name in feature_columns(subset) if subset[name].notna().any()]
    rows = {}
    for participant_id, group in subset.groupby("participant_id", sort=True):
        weights = group["n_samples"].to_numpy(dtype=float)
        row = {
            "faller": group["faller"].iloc[0],
            "n_bouts": len(group),
            "n_samples": int(weights.sum()),
        }
        for name in names:
            values = group[name].to_numpy(dtype=float)
            if not np.isfinite(values).any():
                row[name] = np.nan
            elif weight_by_samples:
                row[name] = weighted_median(values, weights)
            else:
                row[name] = float(np.nanmedian(values))
        rows[participant_id] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` where each counts ``weights`` times; NaNs are ignored."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return float("nan")
    values, weights = values[mask], weights[mask]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    return float(values[np.searchsorted(cumulative, 0.5 * cumulative[-1])])


PLAUSIBILITY_GATES = ("CADENCE", "STRIDE_TIME", "STEP_TIME", "GAIT_SPEED")


def plausible_bout_mask(
    bouts: pd.DataFrame,
    gates: Sequence[str] = PLAUSIBILITY_GATES,
    catalog=None,
) -> pd.Series:
    """True for bouts whose typical gait values are physically possible walking.

    A bout fails when its median of any gate feature falls outside the
    *implausible* tier of the validation range catalog (for example cadence
    above 220 steps/min). Gait detection occasionally labels rhythmic
    non-walking movement as gait; those bouts would otherwise be averaged into
    a day's value. Epoch rows have no gate features and always pass; missing
    values pass (missingness is not a range violation).
    """
    if catalog is None:
        from src.feature_validation.range_catalog import default_range_catalog

        catalog = default_range_catalog()
    bounds = {
        feature_type.name: catalog.get(feature_type).implausible
        for feature_type in catalog.covered_feature_types()
    }
    mask = pd.Series(True, index=bouts.index)
    for gate in gates:
        limit = bounds.get(gate)
        if limit is None or gate not in bouts.columns:
            continue
        values = bouts[gate]
        if limit.minimum is not None:
            mask &= ~(values < limit.minimum)
        if limit.maximum is not None:
            mask &= ~(values > limit.maximum)
    return mask
