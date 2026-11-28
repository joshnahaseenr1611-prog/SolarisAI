
import os
import glob
import numpy as np
import pandas as pd

PREDICTION_FILE = "results/test_predictions_selected_thresholds.csv"
CATALOG_FOLDER = "data/raw/flare_catalog/multi_year"

FORECAST_MINUTES = 30
SAMPLE_MINUTES = 5

print("Loading saved predictions...")

pred = pd.read_csv(
    PREDICTION_FILE,
    parse_dates=["time"]
).sort_values("time").reset_index(drop=True)

print("Loading flare catalogue...")

catalog_files = glob.glob(
    os.path.join(CATALOG_FOLDER, "*.csv")
)

if not catalog_files:
    raise FileNotFoundError("Flare catalogue CSV not found!")

catalog = pd.read_csv(
    catalog_files[0],
    low_memory=False
)

catalog["start_time"] = pd.to_datetime(
    catalog["start_time"],
    errors="coerce"
)

catalog["flare_class"] = (
    catalog["flare_class"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# Keep M-class and X-class flare events
events = catalog[
    catalog["flare_class"].str.startswith(("M", "X"))
].dropna(subset=["start_time"]).copy()

# Restrict to test period
test_start = pred["time"].min()
test_end = pred["time"].max()

events = events[
    (events["start_time"] >= test_start)
    & (events["start_time"] <= test_end)
].copy()

event_times = np.sort(
    events["start_time"].drop_duplicates().values
)

print("Test period:", test_start, "to", test_end)
print("M/X flare events in test period:", len(event_times))


def evaluate_model(prediction_column, model_name):
    print(f"\nEvaluating {model_name}...")

    alerts = pred[
        pred[prediction_column] == 1
    ].copy()

    if alerts.empty:
        print("No alert predictions.")
        return {}

    alert_times = alerts["time"].values

    # ------------------------------------------------
    # Group consecutive predictions into alert episodes
    # ------------------------------------------------

    time_diff = alerts["time"].diff().dt.total_seconds() / 60

    # A new episode starts when the gap is greater than 5 min
    new_episode = time_diff.isna() | (
        time_diff > SAMPLE_MINUTES
    )

    alerts["episode_id"] = new_episode.cumsum()

    episodes = []

    for episode_id, group in alerts.groupby("episode_id"):
        episode_start = group["time"].min()
        episode_end = group["time"].max()

        # An alert episode is event-related if any alert
        # timestamp forecasts an M/X event in the next 30 min
        related = False

        for alert_time in group["time"]:
            future_event_exists = np.any(
                (event_times > np.datetime64(alert_time))
                & (
                    event_times
                    <= np.datetime64(
                        alert_time
                        + pd.Timedelta(minutes=FORECAST_MINUTES)
                    )
                )
            )

            if future_event_exists:
                related = True
                break

        episodes.append({
            "episode_id": int(episode_id),
            "start": episode_start,
            "end": episode_end,
            "duration_minutes": (
                episode_end - episode_start
            ).total_seconds() / 60,
            "event_related": related
        })

    episode_df = pd.DataFrame(episodes)

    total_episodes = len(episode_df)
    false_episodes = int(
        (~episode_df["event_related"]).sum()
    )
    event_related_episodes = int(
        episode_df["event_related"].sum()
    )

    test_days = (
        (test_end - test_start).total_seconds()
        / 86400
    )

    false_alerts_per_day = (
        false_episodes / test_days
        if test_days > 0 else 0
    )

    # ------------------------------------------------
    # Event-wise detection and warning lead time
    # ------------------------------------------------

    detected_events = 0
    lead_times = []

    for event_time in event_times:
        event_time = pd.Timestamp(event_time)

        # Look for an alert in the 30 min before flare onset
        eligible_alerts = alerts[
            (alerts["time"] >= event_time - pd.Timedelta(
                minutes=FORECAST_MINUTES
            ))
            & (alerts["time"] < event_time)
        ]

        if not eligible_alerts.empty:
            detected_events += 1

            first_alert = eligible_alerts["time"].min()

            lead_minutes = (
                event_time - first_alert
            ).total_seconds() / 60

            lead_times.append(lead_minutes)

    detection_rate = (
        detected_events / len(event_times)
        if len(event_times) > 0 else 0
    )

    median_lead = (
        float(np.median(lead_times))
        if lead_times else np.nan
    )

    mean_lead = (
        float(np.mean(lead_times))
        if lead_times else np.nan
    )

    results = {
        "model": model_name,
        "total_alert_episodes": total_episodes,
        "event_related_episodes": event_related_episodes,
        "false_alert_episodes": false_episodes,
        "false_alert_episodes_per_day": false_alerts_per_day,
        "total_MX_events": len(event_times),
        "detected_events": detected_events,
        "event_detection_rate": detection_rate,
        "median_warning_lead_minutes": median_lead,
        "mean_warning_lead_minutes": mean_lead
    }

    print("\nAlert episode count:", total_episodes)
    print("Event-related episodes:", event_related_episodes)
    print("False alert episodes:", false_episodes)
    print(
        "False alert episodes/day:",
        round(false_alerts_per_day, 3)
    )

    print("\nM/X events:", len(event_times))
    print("Detected events:", detected_events)
    print(
        "Event detection rate:",
        round(detection_rate * 100, 2), "%"
    )

    print(
        "Median warning lead time:",
        round(median_lead, 2)
        if not np.isnan(median_lead) else "N/A",
        "minutes"
    )

    print(
        "Mean warning lead time:",
        round(mean_lead, 2)
        if not np.isnan(mean_lead) else "N/A",
        "minutes"
    )

    return results


baseline_results = evaluate_model(
    "baseline_prediction",
    "Baseline"
)

recovery_results = evaluate_model(
    "recovery_prediction",
    "Recovery-aware"
)

# Save summary
summary = pd.DataFrame([
    baseline_results,
    recovery_results
])

os.makedirs("results", exist_ok=True)

summary.to_csv(
    "results/event_wise_evaluation.csv",
    index=False
)

print("\nSaved event-wise results:")
print("results/event_wise_evaluation.csv")

print("\nEvaluation completed!")
