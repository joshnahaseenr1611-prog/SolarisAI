
from pathlib import Path
import json
import urllib.request

import pandas as pd

# -----------------------------------
# Paths
# -----------------------------------

project = Path(__file__).parent

prediction_file = project / "results" / "live_predictions.csv"
output_file = project / "results" / "live_event_validation.csv"

flare_url = (
    "https://services.swpc.noaa.gov/"
    "json/goes/primary/xray-flares-7-day.json"
)

# -----------------------------------
# 1. Load predictions
# -----------------------------------

print("Loading Solaris AI predictions...")

predictions = pd.read_csv(prediction_file)

predictions["observation_time_utc"] = pd.to_datetime(
    predictions["observation_time_utc"],
    utc=True
)

# -----------------------------------
# 2. Download NOAA flare catalogue
# -----------------------------------

print("Downloading NOAA flare catalogue...")

request = urllib.request.Request(
    flare_url,
    headers={"User-Agent": "SolarisAI-research"}
)

with urllib.request.urlopen(request, timeout=30) as response:
    flare_data = json.loads(response.read().decode("utf-8"))

flares = pd.DataFrame(flare_data)

if flares.empty:
    print("NOAA returned no flare records.")
    raise SystemExit

print("NOAA flare records:", len(flares))

# -----------------------------------
# 3. Prepare flare data
# -----------------------------------

flares["begin_time"] = pd.to_datetime(
    flares["begin_time"],
    utc=True,
    errors="coerce"
)

flares["begin_class"] = (
    flares["begin_class"]
    .astype(str)
    .str.upper()
    .str.strip()
)

flares["max_class"] = (
    flares["max_class"]
    .astype(str)
    .str.upper()
    .str.strip()
)

flares = flares.dropna(subset=["begin_time"])

# M/X is determined by peak class.
mx_flares = flares[
    flares["max_class"].str.startswith(("M", "X"))
].copy()

print("All flare records:", len(flares))
print("M/X peak-class records:", len(mx_flares))

# -----------------------------------
# 4. Match prediction windows
# -----------------------------------

results = []

for _, row in predictions.iterrows():

    prediction_time = row["observation_time_utc"]
    forecast_end = prediction_time + pd.Timedelta(minutes=30)

    # Any-class flare starting in next 30 minutes
    any_matches = flares[
        (flares["begin_time"] > prediction_time)
        &
        (flares["begin_time"] <= forecast_end)
    ]

    # M/X flare starting in next 30 minutes
    mx_matches = mx_flares[
        (mx_flares["begin_time"] > prediction_time)
        &
        (mx_flares["begin_time"] <= forecast_end)
    ]

    actual_any = int(not any_matches.empty)
    actual_mx = int(not mx_matches.empty)

    prediction = int(row["prediction"])

    if prediction == 1 and actual_mx == 1:
        outcome = "TP"
    elif prediction == 1 and actual_mx == 0:
        outcome = "FP"
    elif prediction == 0 and actual_mx == 1:
        outcome = "FN"
    else:
        outcome = "TN"

    any_classes = ", ".join(
        any_matches["max_class"].astype(str)
    )

    any_times = ", ".join(
        any_matches["begin_time"].dt.strftime(
            "%Y-%m-%d %H:%M UTC"
        )
    )

    mx_classes = ", ".join(
        mx_matches["max_class"].astype(str)
    )

    mx_times = ", ".join(
        mx_matches["begin_time"].dt.strftime(
            "%Y-%m-%d %H:%M UTC"
        )
    )

    results.append({
        "prediction_time_utc": prediction_time,
        "flare_probability": row["flare_probability"],
        "prediction": prediction,

        "actual_any_flare_next_30m": actual_any,
        "any_flare_peak_classes": any_classes,
        "any_flare_start_times_utc": any_times,

        "actual_mx_flare_next_30m": actual_mx,
        "mx_peak_classes": mx_classes,
        "mx_flare_start_times_utc": mx_times,

        "mx_outcome": outcome
    })

# -----------------------------------
# 5. Save results
# -----------------------------------

validation = pd.DataFrame(results)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

validation.to_csv(output_file, index=False)

print("\n===== SOLARIS AI LIVE VALIDATION =====")

print(validation.to_string(index=False))

print("\n===== M/X SUMMARY =====")

print("Prediction windows:", len(validation))
print("True Positives:", (validation["mx_outcome"] == "TP").sum())
print("False Positives:", (validation["mx_outcome"] == "FP").sum())
print("False Negatives:", (validation["mx_outcome"] == "FN").sum())
print("True Negatives:", (validation["mx_outcome"] == "TN").sum())

print("\nSaved:")
print(output_file)

print(
    "\nNote: This is a small experimental sample. "
    "Overlapping prediction windows may count the same flare "
    "multiple times. Do not treat this as final model accuracy."
)
