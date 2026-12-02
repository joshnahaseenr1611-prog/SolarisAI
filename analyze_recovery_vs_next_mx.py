import pandas as pd
import numpy as np
from pathlib import Path

PROJECT = Path(r"C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI")
DATA = PROJECT / "data" / "processed"

event_file = DATA / "goes18_mx_events_oct_nov_2025.csv"
flux_files = [
    DATA / "goes18_xrsb_october2025_clean.csv",
    DATA / "goes18_xrsb_november2025_clean.csv",
]

MULTIPLIER = 1.5
SUSTAINED_MINUTES = 10
MAX_GAP_MINUTES = 5
MAX_SEARCH_HOURS = 6

# Load observed XRS-B data; exclude interpolated points.
frames = []
for path in flux_files:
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

events = pd.read_csv(event_file)
events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
events["background_irrad"] = pd.to_numeric(
    events["background_irrad"], errors="coerce"
)
events = events.sort_values("start_time").reset_index(drop=True)

rows = []

for i, e in events.iterrows():
    start = e["start_time"]
    end = e["end_time"]
    background = e["background_irrad"]

    next_start = (
        events.loc[i + 1, "start_time"]
        if i + 1 < len(events)
        else pd.NaT
    )

    row = {
        "flare_id": e.get("flare_id", ""),
        "flare_class": e.get("flare_class", ""),
        "start_time_utc": start,
        "end_time_utc": end,
        "next_mx_start_utc": next_start,
        "minutes_to_next_mx": (
            (next_start - start).total_seconds() / 60
            if pd.notna(next_start) else np.nan
        ),
        "recovery_before_next_mx": "",
        "recovery_minutes_after_end": np.nan,
        "status": "",
    }

    if pd.isna(end):
        row["status"] = "missing_end_time"
        rows.append(row)
        continue

    if pd.isna(background) or background <= 0:
        row["status"] = "invalid_background"
        rows.append(row)
        continue

    threshold = background * MULTIPLIER
    search_end = end + pd.Timedelta(hours=MAX_SEARCH_HOURS)

    if pd.notna(next_start):
        effective_end = min(search_end, next_start)
    else:
        effective_end = search_end

    segment = flux.loc[
        (flux.index >= end) & (flux.index <= effective_end)
    ].copy()

    if segment.empty:
        row["status"] = "no_post_end_data"
        rows.append(row)
        continue

    gaps = segment.index.to_series().diff().dt.total_seconds() / 60
    segment["segment_id"] = (gaps.fillna(0) > MAX_GAP_MINUTES).cumsum()

    recovered = False

    for _, group in segment.groupby("segment_id"):
        vals = group["xrsb_flux"].to_numpy()
        times = group.index

        for j in range(len(group) - SUSTAINED_MINUTES + 1):
            wvals = vals[j:j + SUSTAINED_MINUTES]
            wtimes = times[j:j + SUSTAINED_MINUTES]

            if len(wvals) != SUSTAINED_MINUTES:
                continue

            consecutive = np.all(
                np.diff(wtimes.asi8) == pd.Timedelta(minutes=1).value
            )
            below = np.all(wvals <= threshold)

            if consecutive and below:
                recovery_time = wtimes[0]
                row["recovery_minutes_after_end"] = (
                    recovery_time - end
                ).total_seconds() / 60

                if pd.isna(next_start):
                    row["recovery_before_next_mx"] = "no_next_event"
                elif recovery_time < next_start:
                    row["recovery_before_next_mx"] = "yes"
                else:
                    row["recovery_before_next_mx"] = "no"

                row["status"] = "recovery_candidate"
                recovered = True
                break

        if recovered:
            break

    if not recovered:
        if pd.notna(next_start) and next_start <= search_end:
            row["recovery_before_next_mx"] = "no_confirmed_recovery_before_next_event"
            row["status"] = "next_mx_before_confirmed_recovery"
        else:
            row["status"] = "not_recovered_in_search_window"

    rows.append(row)

result = pd.DataFrame(rows)
out = DATA / "goes18_recovery_vs_next_mx.csv"
result.to_csv(out, index=False)

print("\n--- RECOVERY VS NEXT M/X ---")
print(result["status"].value_counts().to_string())

print("\nNext M/X before confirmed recovery:")
print(
    result["recovery_before_next_mx"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nClose-event details:")
print(
    result.loc[
        result["minutes_to_next_mx"] <= 120,
        [
            "flare_id", "flare_class", "minutes_to_next_mx",
            "recovery_minutes_after_end",
            "recovery_before_next_mx", "status"
        ]
    ].to_string(index=False)
)

print("\nSaved:", out)
