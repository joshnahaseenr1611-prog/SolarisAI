from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

project = Path(__file__).parent

data_file = project / "data" / "raw" / "goes_live_xrays.json"
model_file = project / "models" / "goes18_logistic_regression.joblib"

print("Loading latest GOES-18 XRS-B data...")

with open(data_file, "r") as f:
    raw = json.load(f)

data = pd.DataFrame(raw)

data = data[
    (data["satellite"] == 18) &
    (data["energy"] == "0.1-0.8nm") &
    data["flux"].notna()
].copy()

data["time"] = pd.to_datetime(data["time_tag"], utc=True)
data["xrsb_flux"] = pd.to_numeric(data["flux"], errors="coerce")

data = data[["time", "xrsb_flux"]].dropna()
data = data.sort_values("time")
data = data.drop_duplicates(subset="time", keep="last")
data = data.set_index("time")

if data.empty:
    raise ValueError("No valid GOES-18 XRS-B data found.")

latest_raw_time = data.index.max()
aligned_time = latest_raw_time.floor("5min")

if aligned_time not in data.index:
    available = data.index[data.index <= aligned_time]

    if len(available) == 0:
        raise ValueError("No 5-minute aligned observation available.")

    aligned_time = available.max()

current_time = pd.Timestamp.now(tz="UTC")

data_age_minutes = (
    current_time - latest_raw_time
).total_seconds() / 60

alignment_lag_minutes = (
    latest_raw_time - aligned_time
).total_seconds() / 60

if data_age_minutes < -2:
    raise ValueError(
        "GOES-18 data timestamp is unexpectedly in the future."
    )

if data_age_minutes > 15:
    raise ValueError(
        f"GOES-18 data is stale: "
        f"{data_age_minutes:.1f} minutes old. "
        "Run python update_goes_live_data.py first."
    )

# 90 minutes of data gives enough history for all features
start_time = aligned_time - pd.Timedelta(minutes=89)

recent = data.loc[start_time:aligned_time].copy()

minute_index = pd.date_range(
    start=start_time,
    end=aligned_time,
    freq="1min"
)

recent = recent.reindex(minute_index)

recent.loc[
    recent["xrsb_flux"] <= 0,
    "xrsb_flux"
] = np.nan

# Match training preprocessing:
# interpolate only short gaps up to 5 minutes
recent["xrsb_flux"] = recent["xrsb_flux"].interpolate(
    method="linear",
    limit=5,
    limit_area="inside"
)

log_flux = np.log10(recent["xrsb_flux"])

# Exact same feature definitions as training
recent["log_flux"] = log_flux

rolling_60 = log_flux.rolling(
    window=60,
    min_periods=60
)

recent["mean_60m"] = rolling_60.mean()
recent["max_60m"] = rolling_60.max()
recent["std_60m"] = rolling_60.std()

mean_10m = log_flux.rolling(
    window=10,
    min_periods=10
).mean()

recent["mean_10m"] = mean_10m

recent["trend_10m"] = (
    mean_10m - mean_10m.shift(10)
)

# Load newly trained GOES-18 model
artifact = joblib.load(model_file)

model = artifact["model"]
scaler = artifact["scaler"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]

if aligned_time not in recent.index:
    raise ValueError("Selected timestamp is missing from feature data.")

features = recent.loc[[aligned_time], feature_columns]

if features.isna().any().any():
    missing = features.columns[
        features.isna().any()
    ].tolist()

    raise ValueError(
        f"Cannot predict: missing features {missing}. "
        "Check recent GOES data quality."
    )

scaled_features = scaler.transform(features)

probability = model.predict_proba(
    scaled_features
)[0][1]

prediction = int(probability >= threshold)

print("\n===== SOLARIS AI GOES-18 LIVE CHECK =====")
print("Satellite: GOES-18")
print("Energy band: XRS-B 0.1-0.8 nm")
print("Observation time (UTC):", aligned_time)
print("Latest raw data time (UTC):", latest_raw_time)
print(
    f"Data age (current time vs latest raw): "
    f"{data_age_minutes:.1f} minutes"
)
print(f"Alignment lag: {alignment_lag_minutes:.1f} minutes")
print(f"Flare probability: {probability:.4f}")
print(f"Model threshold: {threshold:.2f}")
print("Model prediction:", "ALERT" if prediction else "NO ALERT")

print("\nWARNING:")
print("This is an experimental research prototype.")
print("The model was trained on October-November 2025 data.")
print("It is not a validated operational solar-flare warning.")

# Save GOES-18 model predictions separately from old baseline history
# Save GOES-18 model predictions separately from old baseline history
results_dir = project / "results"
results_dir.mkdir(exist_ok=True)

history_file = results_dir / "live_predictions_goes18.csv"

record = pd.DataFrame([{
    "observation_time_utc": aligned_time,
    "latest_raw_time_utc": latest_raw_time,
    "satellite": "GOES-18",
    "model": "GOES-18 Logistic Regression",
    "xrsb_flux": recent.loc[aligned_time, "xrsb_flux"],
    "flare_probability": probability,
    "threshold": threshold,
    "prediction": prediction
}])

# Normalize current observation timestamp to UTC
target_time = pd.to_datetime(
    aligned_time,
    utc=True
)

target_time_key = target_time.strftime(
    "%Y-%m-%dT%H:%M:%SZ"
)

if history_file.exists():

    history = pd.read_csv(history_file)

    # Parse all stored timestamps as UTC
    history_times = pd.to_datetime(
        history["observation_time_utc"],
        utc=True,
        errors="coerce"
    )

    # Remove rows with invalid timestamps
    valid_rows = history_times.notna()

    history = history.loc[valid_rows].copy()
    history_times = history_times.loc[valid_rows]

    # Create a consistent UTC timestamp key
    history["observation_time_utc"] = (
        history_times.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    # Remove duplicate observations, keeping the latest record
    history = history.drop_duplicates(
        subset=["observation_time_utc"],
        keep="last"
    )

    # Sort history chronologically
    history = history.sort_values(
        "observation_time_utc"
    )

    # Normalize new record timestamp
    record["observation_time_utc"] = target_time_key

    # Check whether this observation already exists
    if target_time_key in history["observation_time_utc"].values:

        print(
            "\nThis GOES-18 observation is already recorded."
        )

    else:

        # Append only a new observation
        history = pd.concat(
            [history, record],
            ignore_index=True
        )

        print(
            "\nNew GOES-18 observation added to history."
        )

    # Save cleaned and updated history
    history.to_csv(
        history_file,
        index=False
    )

    print(
        "\nGOES-18 prediction history updated:",
        history_file
    )

else:

    record["observation_time_utc"] = target_time_key

    record.to_csv(
        history_file,
        index=False
    )

    print(
        "\nGOES-18 prediction history created:",
        history_file
    )