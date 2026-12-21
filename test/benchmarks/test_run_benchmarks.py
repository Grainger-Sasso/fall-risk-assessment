import numpy as np
import pandas as pd

from src.benchmarks.run_benchmarks import (
    monitoring_benchmark,
    paired_agreement,
    reference_agreement,
    render_markdown,
)

DAY = 86400.0


def _cohort(n_participants=12, n_days=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_participants):
        speed = rng.normal(1.1, 0.15)
        for day in range(n_days):
            for bout in range(6):
                start = day * DAY + bout * 3.7 * 3600.0
                rows.append(dict(
                    participant_id=f"P{index:02d}", faller=float(index % 2), basis="stride",
                    bout_start=start, bout_end=start + 60.0, duration_s=60.0, n_samples=50,
                    GAIT_SPEED=speed + rng.normal(0, 0.03), CADENCE=105.0 + rng.normal(0, 2),
                    STRIDE_TIME=1.14,
                ))
        # One bout of rhythmic non-walking movement per person, on the last day.
        rows.append(dict(
            participant_id=f"P{index:02d}", faller=float(index % 2), basis="stride",
            bout_start=(n_days - 1) * DAY + 20 * 3600.0, bout_end=(n_days - 1) * DAY + 20 * 3600.0 + 900.0,
            duration_s=900.0, n_samples=2000, GAIT_SPEED=2.4, CADENCE=300.0, STRIDE_TIME=0.4,
        ))
    return pd.DataFrame(rows)


def test_monitoring_benchmark_shows_what_the_plausibility_gate_buys():
    report = monitoring_benchmark(_cohort(), n_bootstrap=20)
    gate = report["plausibility_gate"]
    assert gate["implausible_bouts"] == 12 and gate["participants_affected"] == 12
    by_metric = {
        label: {row["metric"]: row for row in report[label]["reliability"]}
        for label in ("ungated", "gated")
    }
    assert by_metric["gated"]["CADENCE"]["sem_1day"] < by_metric["ungated"]["CADENCE"]["sem_1day"] / 10
    assert by_metric["gated"]["GAIT_SPEED"]["icc_1day"] > by_metric["ungated"]["GAIT_SPEED"]["icc_1day"]
    assert report["gated"]["n_participant_days"] == 36

    markdown = render_markdown({"generated_at_utc": "now", "monitoring": report})
    assert "| GAIT_SPEED |" in markdown and "physically implausible" in markdown


def test_paired_agreement_uses_only_shared_participants():
    lab = pd.DataFrame({"GAIT_SPEED": [1.0, 1.2, 1.4, 0.9]}, index=["A", "B", "C", "D"])
    home = pd.DataFrame({"GAIT_SPEED": [0.9, 1.1, 1.3, 2.0]}, index=["A", "B", "C", "Z"])
    result = paired_agreement(lab, home, ["GAIT_SPEED", "CADENCE"])
    assert list(result) == ["GAIT_SPEED"]
    assert result["GAIT_SPEED"]["n"] == 3
    assert np.isclose(result["GAIT_SPEED"]["bias"], -0.1)


def test_reference_agreement_reports_overall_and_per_group(tmp_path):
    path = tmp_path / "check.csv"
    pd.DataFrame({
        "session": ["lab"] * 4 + ["free_living"] * 4,
        "gait_speed": [1.1, 1.2, 1.3, 1.4, 1.3, 1.4, 1.5, 1.6],
        "clinic_gait_speed": [1.0, 1.1, 1.2, 1.3, 1.0, 1.1, 1.2, 1.3],
    }).to_csv(path, index=False)
    rows = reference_agreement(path, "gait_speed", "clinic_gait_speed", ["session", "limb"])
    by_group = {row["group"]: row for row in rows}
    assert set(by_group) == {"all", "lab", "free_living"}
    assert np.isclose(by_group["lab"]["bias"], 0.1) and np.isclose(by_group["free_living"]["bias"], 0.3)
