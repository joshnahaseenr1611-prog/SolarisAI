from pathlib import Path
import pandas as pd

project = Path(__file__).parent

prediction_file = project / "results" / "live_predictions.csv"
validation_file = project / "results" / "live_event_validation.csv"
report_file = project / "results" / "solaris_live_experiment_report.md"

predictions = pd.read_csv(prediction_file)
validation = pd.read_csv(validation_file)

predictions["observation_time_utc"] = pd.to_datetime(
    predictions["observation_time_utc"], utc=True
)

total = len(predictions)
minimum = predictions["flare_probability"].min() * 100
maximum = predictions["flare_probability"].max() * 100
latest = predictions["flare_probability"].iloc[-1] * 100

any_flare_windows = int(validation["actual_any_flare_next_30m"].sum())
mx_flare_windows = int(validation["actual_mx_flare_next_30m"].sum())

flare_times = (
    validation["any_flare_start_times_utc"]
    .dropna()
    .astype(str)
    .str.split(", ")
    .explode()
)

flare_times = sorted(set(x for x in flare_times if x.strip()))

report = f"""
# Solaris AI - Live Experiment Report

## 1. Experiment Overview

Solaris AI was tested using live GOES-18 XRS-B soft X-ray observations.
The baseline model was trained using historical GOES-16 data.

This is an experimental cross-satellite test, not an operational forecast.

## 2. Live Data Summary

- Observation count: {total}
- First observation: {predictions['observation_time_utc'].min()}
- Latest observation: {predictions['observation_time_utc'].max()}
- Minimum probability: {minimum:.2f}%
- Maximum probability: {maximum:.2f}%
- Latest probability: {latest:.2f}%
- Alert threshold: 97%
- Alerts issued: {int(predictions['prediction'].sum())}

## 3. Flare Validation

- Windows with any-class flare: {any_flare_windows}
- Windows with M/X flare: {mx_flare_windows}
- Unique matched flare start times: {len(flare_times)}

Matched flare times:
{chr(10).join('- ' + x for x in flare_times) if flare_times else '- None'}

The B4.4 flare beginning at 2026-11-27 10:48 UTC appeared
within three overlapping 30-minute windows. This is one flare,
not three separate flare events.

## 4. M/X Prediction Outcomes

- True Positives: {(validation['mx_outcome'] == 'TP').sum()}
- False Positives: {(validation['mx_outcome'] == 'FP').sum()}
- False Negatives: {(validation['mx_outcome'] == 'FN').sum()}
- True Negatives: {(validation['mx_outcome'] == 'TN').sum()}

No M/X flare was observed in this small sample.
Therefore, M/X forecasting accuracy cannot be established.

## 5. Limitations

1. Only {total} live observations were collected.
2. Prediction windows overlap.
3. Model trained on GOES-16 and tested on GOES-18.
4. The observed flare was B-class, not M/X.
5. The 97% threshold comes from historical validation.
6. This prototype is not for operational satellite safety decisions.

## 6. Conclusion

The live data pipeline successfully processed GOES-18 observations
and matched them against NOAA flare catalogue records.

A B4.4 flare was found within three overlapping prediction windows.
The model did not issue an alert because probabilities remained below
the 97% threshold.

This is an initial pipeline demonstration only. Longer live
monitoring and independent event-level evaluation are needed.

## 7. Supporting Files

- Live probability graph: results/live_probability_trend.png
- Live predictions: results/live_predictions.csv
- Event validation: results/live_event_validation.csv
"""

report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text(report.strip() + "\n", encoding="utf-8")

print("Report created:")
print(report_file)
