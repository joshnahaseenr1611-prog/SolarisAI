
import os
import glob
import numpy as np
import pandas as pd


# ---------------------------------
# 1. Paths and settings
# ---------------------------------

PREDICTIONS_FILE = "results/validation_predictions.csv"

CATALOGUE_FOLDER = "data/raw/flare_catalog/multi_year"

OUTPUT_FILE = "results/validation_threshold_comparison.csv"

WARNING_WINDOW_MINUTES = 30
EPISODE_GAP_MINUTES = 5

THRESHOLDS = [
    0.50, 0.70, 0.80, 0.85,
    0.90, 0.92, 0.94, 0.95,
    0.96, 0.97, 0.98, 0.99
]


# ---------------------------------
# 2. Load validation predictions
# ---------------------------------

print("Loading validation predictions...")

predictions = pd.read_csv(
    PREDICTIONS_FILE,
    parse_dates=["time"]
)

predictions = predictions.sort_values(
    "time"
).reset_index(drop=True)

validation_start = predictions["time"].min()
validation_end = predictions["time"].max()

validation_days = (
    (validation_end - validation_start).total_seconds()
    / 86400
)

print(
    "Validation period:",
    validation_start,
    "to",
    validation_end
)

print("Validation samples:", len(predictions))
print("Validation days:", round(validation_days, 2))


# ---------------------------------
# 3. Load M/X flare catalogue
# ---------------------------------

print("\nLoading flare catalogue...")

catalogue_files = glob.glob(
    os.path.join(CATALOGUE_FOLDER, "*.csv")
)

if not catalogue_files:
    raise FileNotFoundError(
        "No flare catalogue CSV found!"
    )

catalogue = pd.read_csv(
    catalogue_files[0],
    low_memory=False
)

catalogue["start_time"] = pd.to_datetime(
    catalogue["start_time"],
    errors="coerce"
)

catalogue["flare_class"] = (
    catalogue["flare_class"]
    .astype(str)
    .str.strip()
    .str.upper()
)

catalogue = catalogue[
    catalogue["flare_class"].str.startswith(
        ("M", "X")
    )
].copy()

catalogue = catalogue.dropna(
    subset=["start_time"]
)

events = catalogue[
    (catalogue["start_time"] >= validation_start)
    & (catalogue["start_time"] <= validation_end)
].copy()

events = events.sort_values(
    "start_time"
).reset_index(drop=True)

event_times = events["start_time"].to_numpy(
    dtype="datetime64[ns]"
)

print(
    "M/X events in validation period:",
    len(events)
)


# ---------------------------------
# 4. Evaluate one model threshold
# ---------------------------------

def evaluate_threshold(
    probability_column,
    threshold
):

    data = predictions[
        ["time", "label"]
    ].copy()

    data["prediction"] = (
        predictions[probability_column] >= threshold
    ).astype(int)

    alert_times = data.loc[
        data["prediction"] == 1,
        "time"
    ].to_numpy(
        dtype="datetime64[ns]"
    )

    # No alerts at this threshold
    if len(alert_times) == 0:

        return {
            "threshold": threshold,
            "alert_episodes": 0,
            "event_related_episodes": 0,
            "false_alert_episodes": 0,
            "false_alerts_per_day": 0,
            "detected_events": 0,
            "event_detection_rate": 0,
            "median_lead_time_minutes": np.nan,
            "mean_lead_time_minutes": np.nan
        }

    # ---------------------------------
    # 4A. Group alerts into episodes
    # ---------------------------------

    alert_times = pd.to_datetime(
        alert_times
    )

    time_gaps = alert_times.to_series().diff()

    new_episode = (
        time_gaps > pd.Timedelta(
            minutes=EPISODE_GAP_MINUTES
        )
    )

    episode_ids = new_episode.cumsum().to_numpy()

    alert_data = pd.DataFrame({
        "time": alert_times,
        "episode_id": episode_ids
    })

    total_episodes = (
        alert_data["episode_id"].nunique()
    )

    # ---------------------------------
    # 4B. Event-related alert episodes
    # ---------------------------------

    event_related_episode_ids = set()

    warning_window = np.timedelta64(
        WARNING_WINDOW_MINUTES,
        "m"
    )

    alert_array = alert_data[
        "time"
    ].to_numpy(
        dtype="datetime64[ns]"
    )

    for alert_time, episode_id in zip(
        alert_array,
        alert_data["episode_id"]
    ):

        future_events = event_times[
            (event_times > alert_time)
            & (
                event_times
                <= alert_time + warning_window
            )
        ]

        if len(future_events) > 0:

            event_related_episode_ids.add(
                episode_id
            )

    event_related_episodes = len(
        event_related_episode_ids
    )

    false_alert_episodes = (
        total_episodes - event_related_episodes
    )

    false_alerts_per_day = (
        false_alert_episodes / validation_days
    )

    # ---------------------------------
    # 4C. Event-wise detection
    # ---------------------------------

    detected_events = 0
    lead_times = []

    for event_time in event_times:

        previous_alerts = alert_array[
            (alert_array < event_time)
            & (
                alert_array
                >= event_time - warning_window
            )
        ]

        if len(previous_alerts) > 0:

            detected_events += 1

            # FIRST warning before the flare
            first_alert = previous_alerts.min()

            lead_time = (
                event_time - first_alert
            ) / np.timedelta64(1, "m")

            lead_times.append(
                float(lead_time)
            )

    event_detection_rate = (
        detected_events / len(event_times)
        if len(event_times) > 0
        else 0
    )

    # ---------------------------------
    # 4D. Return metrics
    # ---------------------------------

    return {
        "threshold": threshold,
        "alert_episodes": total_episodes,
        "event_related_episodes": event_related_episodes,
        "false_alert_episodes": false_alert_episodes,
        "false_alerts_per_day": false_alerts_per_day,
        "detected_events": detected_events,
        "event_detection_rate": event_detection_rate,
        "median_lead_time_minutes": (
            np.median(lead_times)
            if lead_times
            else np.nan
        ),
        "mean_lead_time_minutes": (
            np.mean(lead_times)
            if lead_times
            else np.nan
        )
    }


# ---------------------------------
# 5. Compare baseline thresholds
# ---------------------------------

print("\nEvaluating baseline model...")

results = []

for threshold in THRESHOLDS:

    metrics = evaluate_threshold(
        "baseline_probability",
        threshold
    )

    metrics["model"] = "Baseline"

    results.append(metrics)


# ---------------------------------
# 6. Compare recovery thresholds
# ---------------------------------

print("\nEvaluating recovery-aware model...")

for threshold in THRESHOLDS:

    metrics = evaluate_threshold(
        "recovery_probability",
        threshold
    )

    metrics["model"] = "Recovery"

    results.append(metrics)


# ---------------------------------
# 7. Save results
# ---------------------------------

results_df = pd.DataFrame(
    results
)

results_df = results_df[
    [
        "model",
        "threshold",
        "alert_episodes",
        "event_related_episodes",
        "false_alert_episodes",
        "false_alerts_per_day",
        "detected_events",
        "event_detection_rate",
        "median_lead_time_minutes",
        "mean_lead_time_minutes"
    ]
]

os.makedirs(
    "results",
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "\nValidation threshold comparison saved!"
)

print("File:", OUTPUT_FILE)


# ---------------------------------
# 8. Display baseline results
# ---------------------------------

print("\nBASELINE RESULTS")

print(
    results_df[
        results_df["model"] == "Baseline"
    ].round(3).to_string(index=False)
)


# ---------------------------------
# 9. Display recovery results
# ---------------------------------

print("\nRECOVERY-AWARE RESULTS")

print(
    results_df[
        results_df["model"] == "Recovery"
    ].round(3).to_string(index=False)
)


print("\nEvaluation completed!")
