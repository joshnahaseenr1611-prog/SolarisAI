import pandas as pd
import numpy as np
from pathlib import Path

PROJECT = Path(r"C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI")
DATA = PROJECT / "data" / "processed"

EVENT_FILE = DATA / "goes18_mx_events_oct_nov_2025.csv"
FLUX_FILES = [
    DATA / "goes18_xrsb_october2025_clean.csv",
    DATA / "goes18_xrsb_november2025_clean.csv",
]

MULTIPLIERS = [1.2, 1.5, 2.0]
SUSTAINED_MINUTES = 10
MAX_GAP_MINUTES = 5
SEARCH_HOURS = 6

# Load observed flux only; exclude interpolated measurements.
frames = []
for path in FLUX_FILES:
    d = pd.read_csv(path)
    d["observation_time_utc"] = pd.to_datetime(
        d["observation_time_utc"], utc=True, errors="coerce"
    )
    d["xrsb_flux"] = pd.to_numeric(d["xrsb_flux"], errors="coerce")
    d["was_interpolated"] = (
        d["was_interpolated"].astype(str).str.lower().eq("true")
    )
    d = d.dropna(subset=["observation_time_utc", "xrsb_flux"])
    frames.append(d)

flux = pd.concat(frames, ignore_index=True)
flux = flux.sort_values("observation_time_utc")
flux = flux.drop_duplicates("observation_time_utc", keep="first")
flux = flux.loc[~flux["was_interpolated"]].copy()
flux = flux.set_index("observation_time_utc").sort_index()

events = pd.read_csv(EVENT_FILE)
events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
events["background_irrad"] = pd.to_numeric(
    events["background_irrad"], errors="coerce"
)
events = events.sort_values("start_time").reset_index(drop=True)

all_results = []

for multiplier in MULTIPLIERS:
    for i, event in events.iterrows():
        start = event["start_time"]
        end = event["end_time"]
        background = event["background_irrad"]

        result = {
            "flare_id": event.get("flare_id", ""),
            "flare_class": event.get("flare_class", ""),
            "multiplier": multiplier,
            "recovery_minutes": np.nan,
            "status": "",
        }

        if pd.isna(end):
            result["status"] = "missing_end_time"
            all_results.append(result)
            continue

        if pd.isna(background) or background <= 0:
            result["status"] = "invalid_background"
            all_results.append(result)
            continue

        threshold = background * multiplier
        search_end = end + pd.Timedelta(hours=SEARCH_HOURS)

        later = events[
            (events["start_time"] > start) &
            (events["start_time"] <= search_end)
        ]
        next_start = later["start_time"].min() if not later.empty else pd.NaT
        effective_end = min(search_end, next_start) if pd.notna(next_start) else search_end

        segment = flux.loc[
            (flux.index >= end) & (flux.index <= effective_end)
        ].copy()

        if segment.empty:
            result["status"] = "no_post_end_measurements"
            all_results.append(result)
            continue

        gaps = segment.index.to_series().diff().dt.total_seconds() / 60
        segment["segment_id"] = (gaps.fillna(0) > MAX_GAP_MINUTES).cumsum()

        recovered = False

        for _, group in segment.groupby("segment_id"):
            values = group["xrsb_flux"].to_numpy()
            times = group.index

            for j in range(len(group) - SUSTAINED_MINUTES + 1):
                window_values = values[j:j + SUSTAINED_MINUTES]
                window_times = times[j:j + SUSTAINED_MINUTES]

                if len(window_values) != SUSTAINED_MINUTES:
                    continue

                differences = np.diff(window_times.asi8)
                one_minute_ns = pd.Timedelta(minutes=1).value

                consecutive = np.all(differences == one_minute_ns)
                below_threshold = np.all(window_values <= threshold)

                if consecutive and below_threshold:
                    recovery_time = window_times[0]
                    result["recovery_minutes"] = (
                        recovery_time - end
                    ).total_seconds() / 60
                    result["status"] = "recovery_candidate"
                    recovered = True
                    break

            if recovered:
                break

        if not recovered:
            if pd.notna(next_start) and next_start <= search_end:
                result["status"] = "censored_by_next_mx_event"
            else:
                result["status"] = "not_recovered_within_search_window"

        all_results.append(result)

results = pd.DataFrame(all_results)

out = DATA / "goes18_recovery_threshold_sensitivity.csv"
results.to_csv(out, index=False)

print("\n--- THRESHOLD SENSITIVITY SUMMARY ---")
for multiplier in MULTIPLIERS:
    subset = results[results["multiplier"] == multiplier]
    recovered = subset[subset["status"] == "recovery_candidate"]
    print(f"\nThreshold: {multiplier} x background")
    print("Recovery candidates:", len(recovered), "/", len(subset))
    print("Median recovery minutes:",
          round(recovered["recovery_minutes"].median(), 1))
    print("Mean recovery minutes:",
          round(recovered["recovery_minutes"].mean(), 1))
    print("Status counts:")
    print(subset["status"].value_counts().to_string())

print("\nSaved:", out)
