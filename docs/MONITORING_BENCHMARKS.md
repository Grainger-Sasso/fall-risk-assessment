# Benchmarks: faller separability and monitoring-grade measurement

Run 2026-12-21 on branch `fall-risk-pipeline` with `python -m src.benchmarks.run_benchmarks`
(see [Reproducing](#reproducing)). Only cohort-level statistics appear here.

## Bottom line

1. **Fallers are not separable enough to build a predictor on this data.** A one-minute
   supervised walk carries a real but modest signal (gait speed AUC 0.68, about what a
   stopwatch gives). Three days of free-living data carry none that survives correction.
   With 70 people the smallest effect this cohort can detect is AUC 0.69, so no amount of
   modelling can demonstrate an improvement here.
2. **The same pipeline is a reasonable measurement tool.** Daily gait values are stable
   within a person: single-day ICC 0.70 to 0.84 for speed, cadence, stride time, stance
   time and double support. A 7-day window can detect a change of about 0.11 m/s in gait
   speed or 4 steps/min in cadence in one individual.
3. **That only holds after removing physically impossible bouts.** 0.36% of strides sit in
   bouts with impossible gait (for example 300 steps/min). Left in, they cut single-day
   cadence reliability from 0.83 to 0.23.
4. **Absolute gait speed is not accurate enough for clinical cut-offs.** Against clinic
   gait speed the error is 12% (lower back) to 22% (waist). Use it to track change within
   a person, not to compare a person with a threshold.
5. **Walking amount needs a week.** Single-day walking minutes have ICC 0.40; about six
   days are needed for a reliable individual value.

## Data

| Set | Source | Used |
|---|---|---|
| Free-living | LTMM, 3-day lower-back accelerometry, skdh `free_living` features extracted 2026-11-16 | 70 of 71 participants (31 fallers); 11,602 walking bouts; 177 participant-days |
| Supervised walk | LTMM one-minute lab walks, re-extracted for this run with the `treadmill` profile | 69 participants (31 fallers) |
| Reference | Upstate pilot per-session summary (`conversion_reports/upstate/feature_check.csv`) | 95 sessions with clinic gait speed |

One free-living feature file (578 MB) was not available to this run. Labels are
retrospective faller status, as in the rest of the repo.

## 1. Can fallers be separated?

Three selection-free checks per feature set, each with a permutation p-value: a
Westfall-Young screen over every feature, the one pre-specified predictor, and a fixed
untuned logistic model on all features (5-fold x 5 repeats, participant-level).

| Feature set | Features | Nominal p < 0.05 (expected by chance) | Survive family-wise correction | Pre-specified predictor, out-of-fold AUC (95% CI) | All-feature model AUC |
|---|---|---|---|---|---|
| Supervised walk | 76 | 32 (3.8) | 4 | gait speed 0.68 (0.55 to 0.80), p = 0.010 | 0.54, p = 0.34 |
| Free-living gait | 76 | 19 (3.8) | 0 | gait speed 0.61 (0.47 to 0.75), p = 0.070 | 0.38, p = 0.89 |
| Free-living walking volume | 4 | 0 (0.2) | 0 | walking minutes/day 0.56 (0.42 to 0.69), p = 0.17 | 0.51, p = 0.37 |

Supervised-walk features that survive correction: double support (AUC 0.77), stride time
(0.73), stance time (0.73) and acceleration-magnitude spectral entropy (0.72, at the
threshold). These are in-sample univariate values for the best of 76 features, so they
flatter the effect; the pre-specified gait-speed number is the honest one.

Reading:

- The supervised walk reproduces the repo's earlier result (`docs/SYSTEMATIC_REVIEW.md`):
  slower, longer-double-support walkers are more often fallers, at about AUC 0.68.
- The free-living features, as currently aggregated, do not. Walking volume, which had not
  been tested before, does not either. The plausibility gate (section 3) does not change
  any of these numbers.
- Throwing all 76 features at 69 people loses even the supervised-walk signal (0.54).
- **Power is the hard limit.** With 31 fallers and 39 non-fallers a test has 80% power only
  for a true AUC of 0.69 or more. `docs/SYSTEMATIC_REVIEW.md` puts the realistic ceiling
  for this kind of model at 0.65 to 0.75, i.e. at or below what this cohort can detect. A
  credible model would need several hundred participants with prospectively recorded
  falls.

## 2. Is the measurement good enough to monitor someone?

### Day-to-day reliability

Days are 24-hour blocks from each participant's first bout; a day needs 50 strides to
get a gait value. A participant's daily value is the stride-weighted median over that
day's bouts. ICC is ICC(1,1); MDC95 is the smallest individual change that exceeds
day-to-day noise with 95% confidence. 63 participants had two or more usable days.

| Metric | Cohort mean | Single-day ICC (95% CI) | MDC95, 1 day | MDC95, 3-day mean | MDC95, 7-day mean | ICC without the gate |
|---|---|---|---|---|---|---|
| Stance time (s) | 0.76 | 0.84 (0.70 to 0.91) | 0.077 | 0.044 | 0.029 | 0.55 |
| Stride time (s) | 1.14 | 0.84 (0.70 to 0.90) | 0.107 | 0.062 | 0.040 | 0.70 |
| Cadence (steps/min) | 105.5 | 0.83 (0.71 to 0.90) | 9.7 | 5.6 | 3.7 | 0.23 |
| Double support (s) | 0.37 | 0.82 (0.70 to 0.89) | 0.054 | 0.031 | 0.020 | 0.57 |
| Stride smoothness (SPARC) | -2.52 | 0.79 (0.68 to 0.86) | 0.098 | 0.056 | 0.037 | 0.57 |
| Step length (m) | 0.63 | 0.75 (0.61 to 0.84) | 0.116 | 0.067 | 0.044 | 0.75 |
| Harmonic ratio, vertical | 2.03 | 0.71 (0.61 to 0.80) | 0.54 | 0.31 | 0.21 | 0.60 |
| Gait speed (m/s) | 1.11 | 0.70 (0.56 to 0.80) | 0.28 | 0.16 | 0.11 | 0.58 |
| Stride regularity, vertical | 0.78 | 0.61 (0.37 to 0.76) | 0.24 | 0.14 | 0.09 | 0.53 |
| Step-time asymmetry | 0.00 | 0.10 (0.00 to 0.26) | - | - | - | 0.09 |
| Walking minutes/day | 24.2 | 0.40 (0.18 to 0.56) | 46 | 27 | 17 | 0.40 |
| Walking bouts/day | 59.6 | 0.41 (0.20 to 0.57) | 80 | 46 | 30 | 0.40 |
| Longest bout (s) | 164 | 0.36 (0.18 to 0.52) | 428 | 247 | 162 | 0.36 |

The 3- and 7-day columns assume independent days (no weekday pattern, no trend), which
three days of data cannot check. ICCs for the volume metrics are on a log scale.

Reading:

- Timing metrics (cadence, stride, stance, double support) are the most trustworthy
  outputs. One day is already reliable; a week resolves small changes.
- Gait speed over a 7-day window resolves about 0.11 m/s in an individual. For scale,
  0.10 m/s is the commonly cited "substantial" change in older adults (Perera et al.,
  J Am Geriatr Soc 2006).
- Step-time asymmetry is noise at the daily level in this cohort. Do not surface it.
- Walking amount swings widely from day to day. Report it as a weekly average; a single
  low day means nothing. 19% of participant-days had under 5 minutes of detected walking
  and 2% had too few strides for any gait value.

### Agreement with clinic gait speed (Upstate pilot)

Device gait speed is the session median; the reference is the clinic measurement, which
is not necessarily the same walk.

| Session, placement | n | Bias (m/s) | 95% limits of agreement | Mean absolute error | r |
|---|---|---|---|---|---|
| Supervised, lower back | 30 | +0.08 | -0.20 to +0.36 | 0.13 (12%) | 0.73 |
| Supervised, waist | 19 | +0.21 | -0.24 to +0.65 | 0.22 (22%) | 0.49 |
| Free-living, lower back | 28 | +0.03 | -0.44 to +0.49 | 0.18 (17%) | 0.48 |
| Free-living, waist | 18 | +0.14 | -0.48 to +0.77 | 0.23 (23%) | 0.25 |

The device reads high and the scatter is several times the within-person noise above.
Placement matters: lower back is clearly better than waist.

### Supervised walk vs daily life (LTMM, same 62 people)

Daily-life gait speed is on average 0.05 m/s slower than the supervised walk, with limits
of agreement of -0.41 to +0.31 m/s (r = 0.68). Step length agrees best (r = 0.74); stride
time and cadence agree worst (r = 0.34 and 0.47). A clinic walk is a weak stand-in for
how someone walks at home, which is the case for monitoring rather than against it.

### Throughput

Extracting stride and epoch features from 69 one-minute recordings took 21 seconds on a
4-core machine, start-up included. Whole 3-day recordings were not timed in this run.

## 3. Pipeline findings

1. **Impossible gait is averaged into results.** 53 of 11,602 bouts (0.36% of strides, in
   19 of 70 participants) have a median cadence, stride time, step time or gait speed
   outside the *implausible* tier of `feature_validation/ranges`. One participant-day had
   about a thousand detected "strides" at roughly 300 steps/min. The range catalog is
   currently used to report on features, not to exclude them. `plausible_bout_mask` in
   `src/benchmarks/bout_table.py` applies it; the gated column above shows the effect.
2. **Every LTMM participant has the same height.** `dat_to_h5_converter.py` writes 1.62 m
   and 71.98 kg for all 77 users, and height feeds the step-length model. LTMM step length
   and gait speed therefore ignore real height differences. Timing metrics are unaffected,
   and within-person change is unaffected to first order.
3. **scikit-learn 1.10 broke the elastic-net family silently.** Fixed in this branch; fit
   failures now name the model and the cause instead of surfacing as "Input contains NaN".

## Limits of these benchmarks

- LTMM participants are community-dwelling older adults, not post-surgical patients.
  Whether walking is detected at all in slow or assisted gait (walker, crutches, under
  about 0.5 m/s) is untested and is the largest open risk for post-acute monitoring.
- Three days per person is the minimum for a reliability estimate; the bootstrap
  intervals are wide and week-scale effects are invisible.
- Day boundaries are inferred from detected bouts, not from device wear time.
- The clinic reference has its own error, so the agreement table overstates device error
  somewhat.

## Suggested next steps

1. Apply the plausibility gate inside the pipeline, before any aggregation or report.
2. Make the per-day table a first-class output, with a rolling 7-day value and a
   change flag based on the MDC values above.
3. Run a small validation on post-surgical walking (a handful of patients, video or
   stopwatch reference) before anything else is built on walking detection.
4. Record real height per participant; treat absolute gait speed as uncalibrated until
   then.
5. Stop tuning the fall-risk classifier. Keep supervised-walk gait speed as a descriptive
   measure, not a score.

## Reproducing

```bash
python -m src.benchmarks.run_benchmarks \
    --free-living-db C:/fafra_data/assessment_database/sql_db_indexes/ltmm_2026_11_16/index.db \
    --lab-db C:/fafra_data/assessment_database/sql_db_indexes/lab_walks_2026_11_16/index.db \
    --reference-csv C:/fafra_data/assessment_database/conversion_reports/upstate/feature_check.csv \
    --output-dir benchmark_reports
```

Indexes must point at where the data lives now. The `ltmm_2026_11_16` and
`lab_walks_2026_11_16` indexes held old-drive paths when this was run; re-root them with
`python -m src.database_manager.relocate_index` if they still do (see the README). The run
takes about five minutes and writes `benchmark_report.json` and `benchmark_report.md`.
Add `--skip-separability` for the monitoring tables alone (under a minute).
