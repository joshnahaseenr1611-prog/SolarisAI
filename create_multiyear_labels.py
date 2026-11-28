
from pathlib import Path
import xarray as xr
import pandas as pd
import numpy as np

# -----------------------------------
# 1. Project paths
# -----------------------------------

project = Path(__file__).parent

goes_folder = (
    project / "data" / "raw" / "goes16_xrs" / "multi_year"
)

flare_folder = (
    project / "data" / "raw" / "flare_catalog" / "multi_year"
)

output_folder = project / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

goes_files = list(goes_folder.glob("*.nc"))
flare_files = list(flare_folder.glob("*.csv"))

if not goes_files or not flare_files:
    print("GOES or flare catalogue file missing!")
    raise SystemExit


# -----------------------------------
# 2. Load GOES-16 data
# -----------------------------------

print("Loading GOES-16 data...")

ds = xr.open_dataset(goes_files[0])

goes = pd.DataFrame({
    "time": pd.to_datetime(ds["time"].values),
    "xrsb_flux": ds["xrsb_flux"].values
})

ds.close()

goes = goes.sort_values("time").reset_index(drop=True)

goes_start = goes["time"].min()
goes_end = goes["time"].max()

print("\nGOES time range:")
print(goes_start)
print(goes_end)

print("GOES rows:", len(goes))


# -----------------------------------
# 3. Load NOAA flare catalogue
# -----------------------------------

print("\nLoading NOAA flare catalogue...")

flares = pd.read_csv(
    flare_files[0],
    low_memory=False
)

flares["flare_class"] = (
    flares["flare_class"]
    .astype(str)
    .str.strip()
    .str.upper()
)

flares["start_time"] = pd.to_datetime(
    flares["start_time"],
    errors="coerce"
)

# Keep M-class and X-class events
mx_flares = flares[
    flares["flare_class"].str.startswith(("M", "X"))
].copy()

mx_flares = mx_flares.dropna(subset=["start_time"])

print("M/X events in full catalogue:", len(mx_flares))


# -----------------------------------
# 4. Filter events to GOES time range
# -----------------------------------

# Only events that overlap the GOES observation period
overlap_flares = mx_flares[
    (mx_flares["start_time"] >= goes_start)
    & (mx_flares["start_time"] <= goes_end)
].copy()

print("\nGOES overlap period:")
print(goes_start)
print(goes_end)

print("\nM/X events within GOES period:")
print(len(overlap_flares))

print("\nM-class events in GOES period:")
print(
    overlap_flares["flare_class"]
    .str.startswith("M")
    .sum()
)

print("\nX-class events in GOES period:")
print(
    overlap_flares["flare_class"]
    .str.startswith("X")
    .sum()
)


# -----------------------------------
# 5. Create 30-minute forecast labels
# -----------------------------------

# Label 1 = M/X flare begins in next 30 minutes
# Label 0 = no M/X flare begins in next 30 minutes

event_times = np.sort(
    overlap_flares["start_time"]
    .values
    .astype("datetime64[ns]")
)

goes_times = (
    goes["time"]
    .values
    .astype("datetime64[ns]")
)

forecast_minutes = 30

future_limit = (
    goes_times
    + np.timedelta64(forecast_minutes, "m")
)

# Find the next event after each observation time
next_event_index = np.searchsorted(
    event_times,
    goes_times,
    side="right"
)

labels = np.zeros(len(goes_times), dtype=np.int8)

event_exists = next_event_index < len(event_times)

valid_rows = np.where(event_exists)[0]

labels[valid_rows] = (
    event_times[next_event_index[valid_rows]]
    <= future_limit[valid_rows]
).astype(np.int8)

goes["label"] = labels


# -----------------------------------
# 6. Save labelled dataset
# -----------------------------------

output_file = (
    output_folder / "goes16_multiyear_labels.csv"
)

goes.to_csv(output_file, index=False)

print("\nLabel generation completed!")

print("Output file:", output_file)
print("Total rows:", len(goes))

print("\nLabel counts:")
print(goes["label"].value_counts())

print("\nPositive labels:")
print(int(goes["label"].sum()))

print("\nMissing XRS-B flux:")
print(int(goes["xrsb_flux"].isna().sum()))

print("\nFirst 5 rows:")
print(goes.head())

print("\nFull mission label generation completed!")
