from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "data" / "processed" / "recovery_forecast_splits"
RESULT_DIR = ROOT / "results" / "recovery_forecast_experiment"

TRAIN_FILE = SPLIT_DIR / "goes18_train.csv"
VAL_FILE = SPLIT_DIR / "goes18_validation.csv"
TEST_FILE = SPLIT_DIR / "goes18_test.csv"
EVENT_FILE = ROOT / "data" / "processed" / "goes18_mx_events_oct_nov_2025.csv"
THRESHOLD_FILE = RESULT_DIR / "threshold_recall_tradeoff.csv"

BASE_FEATURES = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
]

RECOVERY_FEATURES = [
    "minutes_since_last_mx_end",
    "previous_mx_background",
    "residual_flux_background_ratio",
    "below_recovery_threshold",
    "recovery_confirmed_10_samples",
]

TARGETS = {
    "target_mx_30m": 30,
    "target_mx_60m": 60,
    "target_mx_120m": 120,
    "target_mx_180m": 180,
}

RECALL_GOALS = [0.9, 0.8, 0.7, 0.6]
EPISODE_GAP_MINUTES = 5


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )),
    ])


def build_alert_episodes(test_df, probabilities, threshold, model_name,
                         target_name, recall_goal):
    alert_mask = probabilities >= threshold
    alert_times = pd.to_datetime(
        test_df.loc[alert_mask, "observation_time_utc"], utc=True
    ).reset_index(drop=True)

    alert_probs = pd.Series(probabilities[alert_mask]).reset_index(drop=True)

    episodes = []
    if len(alert_times) == 0:
        return episodes

    start_idx = 0

    for i in range(1, len(alert_times) + 1):
        split_episode = (
            i == len(alert_times)
            or (alert_times.iloc[i] - alert_times.iloc[i - 1])
            > pd.Timedelta(minutes=EPISODE_GAP_MINUTES)
        )

        if split_episode:
            segment_times = alert_times.iloc[start_idx:i]
            segment_probs = alert_probs.iloc[start_idx:i]

            episodes.append({
                "model": model_name,
                "target": target_name,
                "validation_recall_goal": recall_goal,
                "threshold": threshold,
                "episode_start_utc": segment_times.iloc[0],
                "episode_end_utc": segment_times.iloc[-1],
                "alert_rows": len(segment_times),
                "episode_duration_minutes": (
                    segment_times.iloc[-1] - segment_times.iloc[0]
                ).total_seconds() / 60.0,
                "max_probability": float(segment_probs.max()),
                "matched_flare_id": None,
                "matched_flare_class": None,
                "matched_flare_start_utc": pd.NaT,
                "lead_time_minutes": np.nan,
                "is_matched": False,
            })

            start_idx = i

    return episodes




def match_episodes_to_flares(episodes, flares, horizon_minutes):
    """
    Strict onset-based matching:
    an alert episode must START within the forecast window before a flare.
    An episode that began earlier and merely remained active is not a
    new warning for that flare.
    """
    if not episodes or flares.empty:
        return

    episodes.sort(key=lambda x: x["episode_start_utc"])
    flares = flares.sort_values("start_time_utc")

    used_episode_indices = set()
    horizon = pd.Timedelta(minutes=horizon_minutes)

    for _, flare in flares.iterrows():
        flare_time = flare["start_time_utc"]
        window_start = flare_time - horizon
        candidates = []

        for idx, episode in enumerate(episodes):
            if idx in used_episode_indices:
                continue

            episode_start = pd.Timestamp(episode["episode_start_utc"])

            # Episode onset must be within [flare - horizon, flare).
            if window_start <= episode_start < flare_time:
                lead_minutes = (
                    flare_time - episode_start
                ).total_seconds() / 60.0

                candidates.append((idx, lead_minutes))

        if candidates:
            # Match the latest eligible alert onset before the flare.
            best_idx, lead = max(
                candidates,
                key=lambda item: episodes[item[0]]["episode_start_utc"]
            )

            used_episode_indices.add(best_idx)

            episodes[best_idx]["matched_flare_id"] = str(flare["flare_id"])
            episodes[best_idx]["matched_flare_class"] = flare["flare_class"]
            episodes[best_idx]["matched_flare_start_utc"] = flare_time
            episodes[best_idx]["lead_time_minutes"] = lead
            episodes[best_idx]["is_matched"] = True

def main():
    print("=" * 76)
    print("SOLARIS AI - EVENT-WISE ALERT EVALUATION")
    print("=" * 76)

    train = load_csv(TRAIN_FILE)
    validation = load_csv(VAL_FILE)
    test = load_csv(TEST_FILE)
    thresholds = load_csv(THRESHOLD_FILE)
    events = load_csv(EVENT_FILE)

    test["observation_time_utc"] = pd.to_datetime(
        test["observation_time_utc"], utc=True
    )

    events["start_time_utc"] = pd.to_datetime(
        events["start_time"], utc=True, errors="coerce"
    )

    events = events[
        events["flare_class"].astype(str).str.startswith(("M", "X"))
        & events["start_time_utc"].notna()
    ].copy()

    test_start = test["observation_time_utc"].min()
    test_end = test["observation_time_utc"].max()

    print(f"Test period: {test_start} to {test_end}")
    print(f"Test rows: {len(test):,}")
    print(f"M/X catalogue events: {len(events)}")
    print(f"Alert episode gap: {EPISODE_GAP_MINUTES} minutes")

    all_summaries = []
    all_episode_details = []

    model_specs = {
        "baseline": BASE_FEATURES,
        "recovery_aware": BASE_FEATURES + RECOVERY_FEATURES,
    }

    for target_name, horizon_minutes in TARGETS.items():
        print(f"\n--- {target_name} ({horizon_minutes} minutes) ---")

        y_train = train[target_name].astype(int)
        y_val = validation[target_name].astype(int)

        flare_window_end = test_end + pd.Timedelta(minutes=horizon_minutes)
        horizon_flares = events[
            (events["start_time_utc"] >= test_start)
            & (events["start_time_utc"] <= flare_window_end)
        ].copy()

        print(f"Eligible M/X flares in test forecast window: {len(horizon_flares)}")

        for model_name, features in model_specs.items():
            print(f"Training {model_name}...")

            model = make_model()
            model.fit(train[features], y_train)

            val_probabilities = model.predict_proba(validation[features])[:, 1]
            test_probabilities = model.predict_proba(test[features])[:, 1]

            for recall_goal in RECALL_GOALS:
                threshold_rows = thresholds[
                    (thresholds["target"] == target_name)
                    & (thresholds["model"] == model_name)
                    & np.isclose(
                        thresholds["validation_recall_goal"].astype(float),
                        recall_goal
                    )
                ]

                if threshold_rows.empty:
                    print(
                        f"WARNING: threshold missing for {model_name}, "
                        f"{target_name}, goal={recall_goal}"
                    )
                    continue

                threshold = float(
                    threshold_rows.iloc[0][
                        "threshold_selected_on_validation"
                    ]
                )

                episodes = build_alert_episodes(
                    test,
                    test_probabilities,
                    threshold,
                    model_name,
                    target_name,
                    recall_goal
                )

                match_episodes_to_flares(
                    episodes,
                    horizon_flares,
                    horizon_minutes
                )

                episode_df = pd.DataFrame(episodes)

                if len(episode_df):
                    matched = episode_df[episode_df["is_matched"]]
                    false_episodes = episode_df[~episode_df["is_matched"]]

                    matched_count = len(matched)
                    false_count = len(false_episodes)
                    median_lead = (
                        matched["lead_time_minutes"].median()
                        if matched_count else np.nan
                    )
                    median_false_duration = (
                        false_episodes["episode_duration_minutes"].median()
                        if false_count else np.nan
                    )
                else:
                    matched_count = 0
                    false_count = 0
                    median_lead = np.nan
                    median_false_duration = np.nan

                event_coverage = (
                    matched_count / len(horizon_flares)
                    if len(horizon_flares) else np.nan
                )

                test_labels = test[target_name].astype(int).to_numpy()
                row_alerts = test_probabilities >= threshold

                row_tp = int(np.sum(row_alerts & (test_labels == 1)))
                row_fp = int(np.sum(row_alerts & (test_labels == 0)))
                row_fn = int(np.sum(~row_alerts & (test_labels == 1)))

                test_recall = (
                    row_tp / (row_tp + row_fn)
                    if (row_tp + row_fn) else 0.0
                )

                days = (
                    test_end - test_start
                ).total_seconds() / 86400.0 + 1.0 / 1440.0

                summary = {
                    "target": target_name,
                    "horizon_minutes": horizon_minutes,
                    "model": model_name,
                    "validation_recall_goal": recall_goal,
                    "threshold": threshold,
                    "test_row_recall": test_recall,
                    "alert_rows": int(row_alerts.sum()),
                    "alert_episodes": len(episodes),
                    "matched_alert_episodes": matched_count,
                    "false_alert_episodes": false_count,
                    "eligible_mx_flares": len(horizon_flares),
                    "flare_event_coverage": event_coverage,
                    "median_lead_time_minutes": median_lead,
                    "median_false_episode_duration_minutes": median_false_duration,
                    "alert_episodes_per_day": len(episodes) / days,
                    "false_episodes_per_day": false_count / days,
                    "row_false_positives": row_fp,
                    "row_false_negatives": row_fn,
                }

                all_summaries.append(summary)
                all_episode_details.extend(episodes)

                print(
                    f"{model_name:14s} goal={recall_goal:.1f} "
                    f"episodes={len(episodes):4d} "
                    f"matched={matched_count:3d} "
                    f"false={false_count:4d} "
                    f"coverage={event_coverage:.3f} "
                    f"median_lead={median_lead:.1f}m"
                    if not np.isnan(median_lead)
                    else f"{model_name:14s} goal={recall_goal:.1f} "
                         f"episodes={len(episodes):4d} "
                         f"matched={matched_count:3d} "
                         f"false={false_count:4d} "
                         f"coverage={event_coverage:.3f} "
                         f"median_lead=N/A"
                )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = RESULT_DIR / "eventwise_episode_summary.csv"
    detail_path = RESULT_DIR / "eventwise_episode_details.csv"

    pd.DataFrame(all_summaries).to_csv(summary_path, index=False)
    pd.DataFrame(all_episode_details).to_csv(detail_path, index=False)

    print("\n" + "=" * 76)
    print("SAVED")
    print(summary_path)
    print(detail_path)
    print("=" * 76)
    print(
        "Reminder: alert episodes are grouped with a 5-minute gap rule. "
        "Thresholds were selected on validation, not test."
    )


if __name__ == "__main__":
    main()
