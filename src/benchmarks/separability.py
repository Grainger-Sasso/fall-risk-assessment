"""Can faller status be predicted from the extracted features at all?

Three selection-free questions, each with a permutation p-value, so a negative
answer cannot be blamed on tuning and a positive one cannot be produced by it:

1. Does any single feature separate the groups after correcting for having
   looked at all of them (Westfall-Young max-statistic)?
2. Does the one pre-specified predictor (gait speed) separate them?
3. Does a fixed, untuned model on all features separate them out of sample?

``minimum_detectable_auc`` adds the context a null result needs: how large an
effect this cohort size could have detected in the first place.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.fall_risk_assessment.experiments.setup_diagnostics import (
    evaluate_fixed_model,
    max_stat_screen,
)

NON_FEATURE_COLUMNS = ("faller", "n_bouts", "n_samples")


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    """Standard error of an AUC (Hanley & McNeil 1982)."""
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc**2 / (1.0 + auc)
    variance = (
        auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)
    ) / (n_pos * n_neg)
    return float(np.sqrt(max(variance, 0.0)))


def minimum_detectable_auc(
    n_pos: int, n_neg: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest true AUC a two-sided test against 0.5 detects with ``power``."""
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_power = norm.ppf(power)
    se_null = hanley_mcneil_se(0.5, n_pos, n_neg)
    low, high = 0.5, 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        reached = mid - 0.5 >= z_alpha * se_null + z_power * hanley_mcneil_se(mid, n_pos, n_neg)
        low, high = (low, mid) if reached else (mid, high)
    return float(high)


def cohens_d(values: np.ndarray, y: np.ndarray) -> float:
    """Standardized mean difference, fallers minus non-fallers."""
    values = np.asarray(values, dtype=float)
    y = np.asarray(y, dtype=int)
    a, b = values[(y == 1) & np.isfinite(values)], values[(y == 0) & np.isfinite(values)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def separability_report(
    participants: pd.DataFrame,
    prespecified: Sequence[str] = ("GAIT_SPEED",),
    feature_names: Optional[Sequence[str]] = None,
    n_permutations: int = 1000,
    n_model_permutations: int = 200,
    random_state: int = 42,
    top_k: int = 5,
) -> Dict[str, object]:
    """Univariate screen, pre-specified predictor and fixed all-feature model.

    ``participants`` has one row per participant, a 0/1 ``faller`` column and
    one column per feature. Unlabelled participants are dropped.
    """
    labelled = participants[participants["faller"].isin([0, 1])]
    y = labelled["faller"].to_numpy(dtype=int)
    names: List[str] = [
        name
        for name in (feature_names or labelled.columns)
        if name not in NON_FEATURE_COLUMNS
        and labelled[name].notna().sum() >= 0.8 * len(labelled)
        and labelled[name].nunique(dropna=True) > 1
    ]
    X = labelled[names].to_numpy(dtype=float)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())

    screen = max_stat_screen(X, y, names, n_permutations=n_permutations, random_state=random_state)
    features = screen["features"]
    for entry in features:
        entry["cohens_d"] = cohens_d(labelled[entry["feature"]].to_numpy(dtype=float), y)

    report: Dict[str, object] = {
        "n_participants": int(len(y)),
        "n_fallers": n_pos,
        "n_non_fallers": n_neg,
        "n_features": len(names),
        "minimum_detectable_auc_80pct_power": minimum_detectable_auc(n_pos, n_neg),
        "univariate": {
            "n_uncorrected_p_below_0.05": int(sum(f["p_uncorrected"] < 0.05 for f in features)),
            "expected_by_chance": 0.05 * len(names),
            "n_familywise_p_below_0.05": int(sum(f["p_familywise"] < 0.05 for f in features)),
            "familywise_p_of_best": screen["familywise_p_of_max"],
            "top": features[:top_k],
        },
        "prespecified": {},
    }
    for name in prespecified:
        if name in names:
            report["prespecified"][name] = evaluate_fixed_model(
                labelled[[name]].to_numpy(dtype=float),
                y,
                random_state=random_state,
                n_permutations=n_model_permutations,
            )
    report["all_features_fixed_model"] = evaluate_fixed_model(
        X, y, random_state=random_state, n_permutations=n_model_permutations
    )
    return report
