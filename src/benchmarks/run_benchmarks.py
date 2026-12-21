"""Benchmark the pipeline as a monitoring tool and as a fall-risk classifier.

Example::

    python -m src.benchmarks.run_benchmarks \\
        --free-living-db C:/fafra_data/assessment_database/sql_db_indexes/ltmm_2026_11_16/index.db \\
        --lab-db C:/fafra_data/assessment_database/sql_db_indexes/lab_walks_2026_11_16/index.db \\
        --reference-csv C:/fafra_data/assessment_database/conversion_reports/upstate/feature_check.csv \\
        --output-dir benchmark_reports

Writes ``benchmark_report.json`` (every number) and ``benchmark_report.md`` (the
tables worth reading). Only cohort-level statistics are written; no
participant-level values leave the database.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from src.benchmarks.bout_table import (
    load_bout_table,
    participant_table,
    plausible_bout_mask,
)
from src.benchmarks.reliability import (
    VOLUME_METRICS,
    agreement_stats,
    daily_table,
    participant_activity_table,
    reliability_table,
)
from src.benchmarks.separability import separability_report

GAIT_METRICS = [
    "GAIT_SPEED",
    "CADENCE",
    "STRIDE_TIME",
    "STEP_LENGTH",
    "DOUBLE_SUPPORT",
    "STANCE_TIME",
    "HARMONIC_RATIO_V",
    "INTRA_STRIDE_COVARIANCE_V",
    "STRIDE_SPARC",
    "STEP_TIME_ASYMMETRY",
]
AGREEMENT_METRICS = ["GAIT_SPEED", "CADENCE", "STRIDE_TIME", "STEP_LENGTH", "DOUBLE_SUPPORT"]


def gate_summary(bouts: pd.DataFrame, mask: pd.Series) -> Dict[str, float]:
    stride = bouts["basis"] == "stride"
    failed = stride & ~mask
    return {
        "stride_bouts": int(stride.sum()),
        "implausible_bouts": int(failed.sum()),
        "implausible_bout_share": float(failed.sum() / max(stride.sum(), 1)),
        "implausible_stride_share": float(
            bouts.loc[failed, "n_samples"].sum() / max(bouts.loc[stride, "n_samples"].sum(), 1)
        ),
        "participants_affected": int(bouts.loc[failed, "participant_id"].nunique()),
    }


def monitoring_benchmark(bouts: pd.DataFrame, n_bootstrap: int = 1000) -> Dict[str, object]:
    """Reliability of daily values, with and without the plausibility gate."""
    mask = plausible_bout_mask(bouts)
    report: Dict[str, object] = {"plausibility_gate": gate_summary(bouts, mask)}
    for label, table in (("ungated", bouts), ("gated", bouts[mask])):
        daily = daily_table(table)
        reliability = reliability_table(
            daily, GAIT_METRICS + VOLUME_METRICS, log_metrics=VOLUME_METRICS, n_bootstrap=n_bootstrap
        )
        report[label] = {
            "n_participants": int(daily["participant_id"].nunique()),
            "n_participant_days": int(len(daily)),
            "days_per_participant": daily.groupby("participant_id").size().value_counts().sort_index().to_dict(),
            "median_walking_minutes_per_day": float(daily["walking_minutes"].median()),
            "share_of_days_under_5_walking_minutes": float((daily["walking_minutes"] < 5).mean()),
            "share_of_days_without_a_gait_value": float(daily["GAIT_SPEED"].isna().mean())
            if "GAIT_SPEED" in daily
            else float("nan"),
            "reliability": reliability.to_dict(orient="records"),
        }
    return report


def paired_agreement(
    reference: pd.DataFrame, measured: pd.DataFrame, metrics: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    """Agreement per metric for participants present in both tables."""
    shared = reference.index.intersection(measured.index)
    return {
        metric: agreement_stats(reference.loc[shared, metric], measured.loc[shared, metric])
        for metric in metrics
        if metric in reference.columns and metric in measured.columns
    }


def reference_agreement(
    csv_path: Path, measured: str, reference: str, group_columns: Sequence[str]
) -> List[Dict[str, object]]:
    """Agreement of a measured column against a reference column, overall and by group."""
    table = pd.read_csv(csv_path)
    present = [column for column in group_columns if column in table.columns]
    rows: List[Dict[str, object]] = [
        {"group": "all", **agreement_stats(table[reference], table[measured])}
    ]
    for depth in range(1, len(present) + 1):
        for keys, group in table.groupby(present[:depth], dropna=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            rows.append(
                {
                    "group": " / ".join(str(key) for key in keys),
                    **agreement_stats(group[reference], group[measured]),
                }
            )
    return rows


def _joined_participants(bouts: pd.DataFrame) -> pd.DataFrame:
    stride = participant_table(bouts, "stride")
    epoch = participant_table(bouts, "epoch").drop(columns=["faller", "n_bouts", "n_samples"])
    return stride.join(epoch)


def _load(db_path: Path, verbose: bool) -> pd.DataFrame:
    # Imported here so the pure helpers above stay importable without the DB stack.
    from src.database_manager.database_generator import DatabaseGenerator

    return load_bout_table(
        DatabaseGenerator().generate_database(db_path, validate=False), verbose=verbose
    )


def _fmt(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "-"
    if isinstance(value, float):
        return "inf" if value == float("inf") else f"{value:.{digits}f}"
    return str(value)


def _markdown_table(rows: Sequence[Dict[str, object]], columns: Sequence[str], digits: int = 2) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(column), digits) for column in columns) + " |")
    return "\n".join(lines)


def render_markdown(report: Dict[str, object]) -> str:
    out = [f"# Benchmark report\n\nGenerated {report['generated_at_utc']}.\n"]
    monitoring = report.get("monitoring")
    if monitoring:
        gate = monitoring["plausibility_gate"]
        out.append(
            "## Day-to-day reliability (free-living)\n\n"
            f"Plausibility gate: {gate['implausible_bouts']} of {gate['stride_bouts']} bouts "
            f"({100 * gate['implausible_stride_share']:.2f}% of strides, "
            f"{gate['participants_affected']} participants) are physically implausible.\n"
        )
        columns = ["metric", "n_participants", "mean", "icc_1day", "icc_ci_lower", "icc_ci_upper",
                   "mdc95_1day", "mdc95_3day_mean", "mdc95_7day_mean", "days_for_icc_0.8"]
        for label in ("ungated", "gated"):
            out.append(f"### {label}\n\n" + _markdown_table(monitoring[label]["reliability"], columns, 3) + "\n")
    agreement_columns = ["n", "reference_mean", "bias", "loa_lower", "loa_upper",
                         "mean_absolute_error", "mean_absolute_pct_error", "pearson_r", "spearman_rho"]
    if report.get("lab_vs_free_living"):
        rows = [{"metric": key, **value} for key, value in report["lab_vs_free_living"].items()]
        out.append("## Supervised walk vs daily life (same people)\n\n"
                   + _markdown_table(rows, ["metric", *agreement_columns], 3) + "\n")
    if report.get("reference_agreement"):
        out.append("## Agreement with the reference measurement\n\n"
                   + _markdown_table(report["reference_agreement"], ["group", *agreement_columns], 3) + "\n")
    separability = report.get("separability") or {}
    if separability:
        rows = []
        for name, result in separability.items():
            pre = next(iter(result["prespecified"].items()), (None, {}))
            fixed = result["all_features_fixed_model"]
            best = result["univariate"]["top"][0]
            rows.append({
                "feature set": name,
                "n": result["n_participants"],
                "features": result["n_features"],
                "survive correction": result["univariate"]["n_familywise_p_below_0.05"],
                "best feature": f"{best['feature']} ({best['auc']:.2f})",
                "pre-specified": f"{pre[0]} {pre[1].get('auc', float('nan')):.2f} (p={pre[1].get('permutation_p', float('nan')):.3f})",
                "all-feature model": f"{fixed['auc']:.2f} (p={fixed.get('permutation_p', float('nan')):.3f})",
                "detectable AUC": result["minimum_detectable_auc_80pct_power"],
            })
        out.append("## Faller separability\n\n" + _markdown_table(rows, list(rows[0]), 2) + "\n")
    return "\n".join(out)


def run(
    free_living_db: Optional[Path],
    lab_db: Optional[Path],
    reference_csv: Optional[Path],
    reference_columns: Sequence[str] = ("gait_speed", "clinic_gait_speed"),
    reference_groups: Sequence[str] = ("session", "limb"),
    n_permutations: int = 2000,
    n_model_permutations: int = 200,
    n_bootstrap: int = 1000,
    skip_separability: bool = False,
    verbose: bool = False,
) -> Dict[str, object]:
    report: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")
    }
    free_living = _load(free_living_db, verbose) if free_living_db else None
    lab = _load(lab_db, verbose) if lab_db else None
    separability: Dict[str, object] = {}
    kwargs = dict(n_permutations=n_permutations, n_model_permutations=n_model_permutations)

    if free_living is not None:
        report["monitoring"] = monitoring_benchmark(free_living, n_bootstrap=n_bootstrap)
        gated = free_living[plausible_bout_mask(free_living)]
        if not skip_separability:
            separability["free-living gait"] = separability_report(_joined_participants(gated), **kwargs)
            separability["free-living walking volume"] = separability_report(
                participant_activity_table(daily_table(gated)),
                prespecified=("daily_walking_minutes",),
                **kwargs,
            )
    if lab is not None and not skip_separability:
        separability["supervised walk"] = separability_report(_joined_participants(lab), **kwargs)
    if lab is not None and free_living is not None:
        report["lab_vs_free_living"] = paired_agreement(
            participant_table(lab, "stride"), participant_table(gated, "stride"), AGREEMENT_METRICS
        )
    if reference_csv:
        measured, reference = reference_columns
        report["reference_agreement"] = reference_agreement(
            reference_csv, measured, reference, reference_groups
        )
    if separability:
        report["separability"] = separability
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--free-living-db", type=Path, help="index.db with multi-day features")
    parser.add_argument("--lab-db", type=Path, help="index.db with supervised-walk features")
    parser.add_argument("--reference-csv", type=Path, help="table pairing a measured and a reference column")
    parser.add_argument("--reference-columns", default="gait_speed,clinic_gait_speed",
                        help="measured,reference column names in --reference-csv")
    parser.add_argument("--reference-groups", default="session,limb")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-permutations", type=int, default=2000)
    parser.add_argument("--n-model-permutations", type=int, default=200)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--skip-separability", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not (args.free_living_db or args.lab_db or args.reference_csv):
        parser.error("give at least one of --free-living-db, --lab-db, --reference-csv")

    report = run(
        args.free_living_db,
        args.lab_db,
        args.reference_csv,
        reference_columns=[c.strip() for c in args.reference_columns.split(",")],
        reference_groups=[c.strip() for c in args.reference_groups.split(",") if c.strip()],
        n_permutations=args.n_permutations,
        n_model_permutations=args.n_model_permutations,
        n_bootstrap=args.n_bootstrap,
        skip_separability=args.skip_separability,
        verbose=args.verbose,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, default=float), encoding="utf-8"
    )
    (args.output_dir / "benchmark_report.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"[benchmarks] wrote {args.output_dir / 'benchmark_report.md'}")


if __name__ == "__main__":
    main()
