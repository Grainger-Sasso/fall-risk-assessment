"""Day-to-day reliability of daily gait and activity measures.

For remote monitoring the question is not "does this number separate two
groups" but "if a patient's number moves, is that the patient or the noise?".
That is answered by test-retest statistics over repeated days of the same
person:

* **ICC(1,1)** - share of the variance in a single day's value that is due to
  stable differences between people (one-way random effects, unbalanced days
  allowed).
* **SEM** - within-person standard deviation of a single day's value.
* **MDC95** - smallest change between two measurements that exceeds noise with
  95% confidence, ``1.96 * sqrt(2) * SEM``; for the mean of ``k`` days the SEM
  shrinks by ``sqrt(k)`` (days treated as independent).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.benchmarks.bout_table import feature_columns, weighted_median

DAY_SECONDS = 86400.0
VOLUME_METRICS = ["walking_minutes", "n_bouts", "n_strides", "longest_bout_s"]


def daily_table(
    bouts: pd.DataFrame,
    basis: str = "stride",
    min_bout_seconds: float = 0.0,
    min_day_samples: int = 50,
    min_last_day_hours: float = 18.0,
    day_seconds: float = DAY_SECONDS,
) -> pd.DataFrame:
    """One row per participant-day: typical gait values plus walking volume.

    Days are 24-hour blocks counted from each participant's first bout. A
    trailing block is kept only when bouts reach ``min_last_day_hours`` into it,
    so a recording that stops mid-day does not look like a day with little
    walking. Gait values need ``min_day_samples`` strides (or epochs) that day;
    volume metrics are reported for every kept day.
    """
    subset = bouts[bouts["basis"] == basis]
    names = [name for name in feature_columns(subset) if subset[name].notna().any()]
    rows: List[Dict[str, object]] = []
    for participant_id, group in subset.groupby("participant_id", sort=True):
        origin = float(group["bout_start"].min())
        span = float(group["bout_end"].max()) - origin
        day_index = np.floor((group["bout_start"].to_numpy() - origin) / day_seconds).astype(int)
        for day in range(int(np.floor(span / day_seconds)) + 1):
            covered = min(span - day * day_seconds, day_seconds)
            if covered < min_last_day_hours * 3600.0:
                continue
            day_bouts = group[day_index == day]
            row: Dict[str, object] = {
                "participant_id": participant_id,
                "faller": group["faller"].iloc[0],
                "day": day,
                "walking_minutes": float(day_bouts["duration_s"].sum() / 60.0),
                "n_bouts": int(len(day_bouts)),
                "n_strides": int(day_bouts["n_samples"].sum()),
                "longest_bout_s": float(day_bouts["duration_s"].max()) if len(day_bouts) else 0.0,
            }
            used = day_bouts[day_bouts["duration_s"] >= min_bout_seconds]
            weights = used["n_samples"].to_numpy(dtype=float)
            enough = weights.sum() >= min_day_samples
            row["n_samples_used"] = int(weights.sum())
            for name in names:
                row[name] = (
                    weighted_median(used[name].to_numpy(dtype=float), weights)
                    if enough
                    else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def icc_oneway(groups: Iterable[Sequence[float]]) -> Dict[str, float]:
    """ICC(1,1), SEM and MDC95 from repeated values per subject.

    Subjects with fewer than two finite values carry no within-person
    information and are dropped. Unequal numbers of repeats use the standard
    ``k0`` correction.
    """
    cleaned = []
    for values in groups:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 2:
            cleaned.append(arr)
    n = len(cleaned)
    result = {key: float("nan") for key in ("icc", "sem", "mdc95", "mean", "between_sd", "k0")}
    result.update(n_subjects=n, n_observations=int(sum(len(a) for a in cleaned)))
    if n < 3:
        return result
    sizes = np.array([len(a) for a in cleaned], dtype=float)
    total = sizes.sum()
    grand = np.concatenate(cleaned).mean()
    means = np.array([a.mean() for a in cleaned])
    ss_between = float(np.sum(sizes * (means - grand) ** 2))
    ss_within = float(sum(np.sum((a - a.mean()) ** 2) for a in cleaned))
    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (total - n)
    k0 = (total - np.sum(sizes**2) / total) / (n - 1)
    between_var = max((ms_between - ms_within) / k0, 0.0)
    denominator = between_var + ms_within
    sem = float(np.sqrt(ms_within))
    result.update(
        icc=float(between_var / denominator) if denominator > 0 else float("nan"),
        sem=sem,
        mdc95=float(1.96 * np.sqrt(2.0) * sem),
        mean=float(grand),
        between_sd=float(np.sqrt(between_var)),
        k0=float(k0),
    )
    return result


def spearman_brown(icc: float, k: float) -> float:
    """Reliability of the mean of ``k`` days given single-day reliability."""
    if not np.isfinite(icc):
        return float("nan")
    return float(k * icc / (1.0 + (k - 1.0) * icc))


def days_needed(icc: float, target: float) -> float:
    """Days to average for the mean to reach reliability ``target``."""
    if not np.isfinite(icc) or icc <= 0:
        return float("inf")
    if icc >= target:
        return 1.0
    return float(target * (1.0 - icc) / (icc * (1.0 - target)))


def reliability_table(
    daily: pd.DataFrame,
    metrics: Sequence[str],
    averaging_days: Sequence[int] = (3, 7),
    n_bootstrap: int = 1000,
    random_state: int = 42,
    log_metrics: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Reliability statistics per metric, with a participant-bootstrap ICC interval.

    Metrics in ``log_metrics`` (skewed counts and durations) get their ICC on
    ``log1p`` values; SEM and MDC stay in the metric's own units.
    """
    log_metrics = set(log_metrics or [])
    rng = np.random.default_rng(random_state)
    rows = []
    for metric in metrics:
        if metric not in daily.columns:
            continue
        per_subject = [
            group[metric].to_numpy(dtype=float)
            for _, group in daily.groupby("participant_id", sort=True)
        ]
        raw = icc_oneway(per_subject)
        transform = np.log1p if metric in log_metrics else (lambda values: values)
        scored = [transform(values) for values in per_subject]
        icc = icc_oneway(scored)["icc"] if metric in log_metrics else raw["icc"]
        usable = [values for values in scored if np.isfinite(values).sum() >= 2]
        boot = []
        for _ in range(n_bootstrap if len(usable) >= 3 else 0):
            picks = rng.integers(0, len(usable), size=len(usable))
            estimate = icc_oneway([usable[i] for i in picks])["icc"]
            if np.isfinite(estimate):
                boot.append(estimate)
        lower, upper = (np.nanpercentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))
        row = {
            "metric": metric,
            "n_participants": raw["n_subjects"],
            "n_days": raw["n_observations"],
            "mean": raw["mean"],
            "between_person_sd": raw["between_sd"],
            "icc_1day": icc,
            "icc_ci_lower": float(lower),
            "icc_ci_upper": float(upper),
            "sem_1day": raw["sem"],
            "mdc95_1day": raw["mdc95"],
            "mdc95_1day_pct_of_mean": 100.0 * raw["mdc95"] / raw["mean"] if raw["mean"] else np.nan,
            "days_for_icc_0.8": days_needed(icc, 0.8),
            "days_for_icc_0.9": days_needed(icc, 0.9),
        }
        for k in averaging_days:
            row[f"icc_{k}day_mean"] = spearman_brown(icc, k)
            row[f"mdc95_{k}day_mean"] = raw["mdc95"] / np.sqrt(k)
        rows.append(row)
    return pd.DataFrame(rows)


def agreement_stats(reference: Sequence[float], measured: Sequence[float]) -> Dict[str, float]:
    """Bland-Altman agreement of ``measured`` against ``reference`` (paired)."""
    ref = np.asarray(reference, dtype=float)
    mea = np.asarray(measured, dtype=float)
    mask = np.isfinite(ref) & np.isfinite(mea)
    ref, mea = ref[mask], mea[mask]
    n = int(mask.sum())
    if n < 3:
        return {"n": n}
    diff = mea - ref
    ranks_ref = pd.Series(ref).rank().to_numpy()
    ranks_mea = pd.Series(mea).rank().to_numpy()
    sd = float(diff.std(ddof=1))
    return {
        "n": n,
        "reference_mean": float(ref.mean()),
        "bias": float(diff.mean()),
        "sd_of_differences": sd,
        "loa_lower": float(diff.mean() - 1.96 * sd),
        "loa_upper": float(diff.mean() + 1.96 * sd),
        "mean_absolute_error": float(np.abs(diff).mean()),
        "mean_absolute_pct_error": float(100.0 * np.mean(np.abs(diff) / np.abs(ref))),
        "pearson_r": float(np.corrcoef(ref, mea)[0, 1]),
        "spearman_rho": float(np.corrcoef(ranks_ref, ranks_mea)[0, 1]),
    }


def participant_activity_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-participant mean of each day's walking volume (plus the label)."""
    grouped = daily.groupby("participant_id", sort=True)
    table = grouped[VOLUME_METRICS].mean().rename(columns=lambda name: f"daily_{name}")
    table.insert(0, "faller", grouped["faller"].first())
    return table
