
from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------
# 1. File paths
# -----------------------------

project = Path(__file__).parent

goes_file = (
    project / "data" / "processed"
    / "goes18_xrsb_november2025.csv"
)

flare_file = (
    project / "data" / "raw"
    / "goes_flare_report_2025.csv"
)

output_file = (
    project / "data" / "processed"
    / "goes18_november2025_labeled.csv"
)

# -----------------------------
# 2. Load GOES data
# -----------------------------

print("Loading November GOES-18 data...")

goes = pd.read_csv(goes_file)

goes["observation_time_utc"] = pd.to_datetime(
    goes["observation_time_utc"],
    utc=True
)

goes = goes.sort_values(
    "observation_time_utc"
).reset_index(drop=True)

# -----------------------------
# 3. Load M/X flare catalogue
# -----------------------------

print("Loading flare catalogue...")

flares = pd.read_csv(flare_file)

flares["start_time"] = pd.to_datetime(
    flares["start_time"],
    utc=True
)

november_start = pd.Timestamp(
    "2025-11-01", tz="UTC"
)

december_start = pd.Timestamp(
    "2025-12-01", tz="UTC"
)

flares = flares[
    (flares["start_time"] >= november_start)
    & (flares["start_time"] < december_start)
    & (
        flares["flare_class"]
        .astype(str)
        .str.startswith(("M", "X"))
    )
].copy()

flare_times = np.sort(
    flares["start_time"].astype("int64").to_numpy()
)

print("November M/X flares:", len(flare_times))

# -----------------------------
# 4. Create 30-minute labels
# -----------------------------

print("Creating labels...")

times = goes["observation_time_utc"]

time_ns = times.astype("int64").to_numpy()

horizon_ns = pd.Timedelta(
    minutes=30
).value

# Find the first flare at or after each observation
positions = np.searchsorted(
    flare_times,
    time_ns,
    side="right"
)

labels = np.zeros(len(goes), dtype=np.int8)

valid = positions < len(flare_times)

next_flare = np.zeros(
    len(goes), dtype=np.int64
)

next_flare[valid] = flare_times[
    positions[valid]
]

labels[valid] = (
    (next_flare[valid] - time_ns[valid])
    <= horizon_ns
).astype(np.int8)

goes["label"] = labels

# -----------------------------
# 5. Remove incomplete horizon
# -----------------------------

# Last 30 minutes do not have a complete
# prediction horizon within November data.

last_valid_time = (
    times.max() - pd.Timedelta(minutes=30)
)

goes = goes[
    goes["observation_time_utc"]
    <= last_valid_time
].copy()

# -----------------------------
# 6. Save labelled dataset
# -----------------------------

goes.to_csv(output_file, index=False)

print("\n===== NOVEMBER LABEL SUMMARY =====")

print("Total labelled rows:", len(goes))
print("Positive rows:", int(goes["label"].sum()))
print("Negative rows:", int((goes["label"] == 0).sum()))

print(
    "Positive percentage:",
    round(goes["label"].mean() * 100, 4),
    "%"
)

print("\nSaved to:")
print(output_file)
