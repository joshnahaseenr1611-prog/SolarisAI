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

# Exploratory parameters only; not final validated recovery criteria.
RECOVERY_MULTIPLIER = 1.5
SUSTAINED_MINUTES = 10
MAX_GAP_MINUTES = 5
SEARCH_HOURS = 6

# Load GOES-18 XRS-B flux.
flux_frames = []
for path in FLUX_FILES:
    df = pd.read_csv(path)
    df["observation_time_utc"] = pd.to_datetime(
        df["observation_time_utc"], utc=True, errors="coerce"
    )
    df["xrsb_flux"] = pd.to_numeric(df["xrsb_flux"], errors="coerce")
    df["was_interpolated"] = (
        df["was_interpolated"].astype(str).str.lower().eq("true")
    )
    df = df.dropna(subset=["observation_time_utc", "xrsb_flux"])
    flux_frames.append(df)

flux = pd.concat(flux_frames, ignore_index=True)
flux = flux.sort_values("observation_time_utc")
flux = flux.drop_duplicates("observation_time_utc", keep="first")
flux = flux.set_index("observation_time_utc")

# Use only non-interpolated measurements for recovery confirmation.
observed = flux.loc[~flux["was_interpolated"]].copy()

# Load event catalogue.
events = pd.read_csv(EVENT_FILE)
events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
events["background_irrad"] = pd.to_numeric(
    events["background_irrad"], errors="coerce"
)

events = events.sort_values("start_time").reset_index(drop=True)

results = []

for i, event in events.iterrows():
    start = event["start_time"]
    end = event["end_time"]
    background = event["background_irrad"]

    row = {
        "flare_id": event.get("flare_id", ""),
        "flare_class": event.get("flare_class", ""),
        "start_time_utc": start,
        "end_time_utc": end,
        "background_irrad": background,
        "recovery_threshold": np.nan,
        "flux_at_end": np.nan,
        "recovery_time_minutes": np.nan,
        "recovery_time_utc": pd.NaT,
        "status": "",
    }

    if pd.isna(end):
        row["status"] = "missing_end_time"
        results.append(row)
        continue

    if pd.isna(background) or background <= 0:
        row["status"] = "invalid_background"
        results.append(row)
        continue

    threshold = background * RECOVERY_MULTIPLIER
    row["recovery_threshold"] = threshold

    # Record measured flux nearest to catalogue end time.
    if end in observed.index:
        row["flux_at_end"] = observed.loc[end, "xrsb_flux"]
    else:
        nearby = observed.loc[
            (observed.index >= end - pd.Timedelta(minutes=2)) &
            (observed.index <= end + pd.Timedelta(minutes=2))
        ]
        if not nearby.empty:
            row["flux_at_end"] = nearby.iloc[0]["xrsb_flux"]

    search_end = end + pd.Timedelta(hours=SEARCH_HOURS)

    # If another M/X flare starts before this search window ends,
    # recovery may be interrupted by the new event.
    later_events = events[
        (events["start_time"] > start) &
        (events["start_time"] <= search_end)
    ]
    next_start = later_events["start_time"].min() if not later_events.empty else pd.NaT

    effective_end = min(search_end, next_start) if pd.notna(next_start) else search_end

    segment = observed.loc[
        (observed.index >= end) &
        (observed.index <= effective_end)
    ].copy()

    if segment.empty:
        row["status"] = "no_post_end_measurements"
        results.append(row)
        continue

    # Split at large data gaps. Never confirm recovery across a gap.
    segment["time_gap_minutes"] = (
        segment.index.to_series().diff().dt.total_seconds() / 60
    )
    segment["segment_id"] = (
        segment["time_gap_minutes"].fillna(0) > MAX_GAP_MINUTES
    ).cumsum()

    found = False

    for _, group in segment.groupby("segment_id"):
        if len(group) < SUSTAINED_MINUTES:
            continue

        below = group["xrsb_flux"] <= threshold

        # Confirm below-threshold readings are consecutive minute samples.
        for j in range(0, len(group) - SUSTAINED_MINUTES + 1):
            window = group.iloc[j:j + SUSTAINED_MINUTES]
            if len(window) != SUSTAINED_MINUTES:
                continue

            time_diffs = window.index.to_series().diff().dropna()
            consecutive = (time_diffs == pd.Timedelta(minutes=1)).all()

            if consecutive and below.iloc[j:j + SUSTAINED_MINUTES].all():
                recovery_time = window.index[0]
                row["recovery_time_utc"] = recovery_time
                row["recovery_time_minutes"] = (
                    recovery_time - end
                ).total_seconds() / 60
                row["status"] = "recovery_candidate"
                found = True
                break

        if found:
            break

    if not found:
        if pd.notna(next_start) and next_start <= search_end:
            row["status"] = "censored_by_next_mx_event"
        else:
            row["status"] = "not_recovered_within_search_window"

    results.append(row)

result_df = pd.DataFrame(results)

out = DATA / "goes18_recovery_candidates_oct_nov_2025.csv"
result_df.to_csv(out, index=False)

print("\n--- RECOVERY ANALYSIS SUMMARY ---")
print("Events analyzed:", len(result_df))
print(result_df["status"].value_counts(dropna=False).to_string())
print("\nRecovery candidate minutes:")
print(
    result_df.loc[
        result_df["status"] == "recovery_candidate",
        "recovery_time_minutes"
    ].describe().to_string()
)

print("\nSaved:", out)
print("\nSample results:")
print(
    result_df[
        ["flare_id", "flare_class", "recovery_time_minutes", "status"]
    ].head(15).to_string(index=False)
)
