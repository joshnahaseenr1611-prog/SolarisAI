
from pathlib import Path
import xarray as xr
import pandas as pd
import numpy as np

# -----------------------------------
# 1. Project paths
# -----------------------------------

project = Path(__file__).parent

goes_folder = project / "data" / "raw" / "goes16_xrs"
flare_folder = project / "data" / "raw" / "flare_catalog"
output_folder = project / "data" / "processed"

output_folder.mkdir(parents=True, exist_ok=True)

goes_files = list(goes_folder.glob("*.nc"))
flare_files = list(flare_folder.glob("*.csv"))

if not goes_files or not flare_files:
    print("GOES or flare catalogue file missing!")
    raise SystemExit


# -----------------------------------
# 2. Load GOES data
# -----------------------------------

print("Loading GOES data...")

ds = xr.open_dataset(goes_files[0])

goes = pd.DataFrame({
    "time": pd.to_datetime(ds["time"].values),
    "xrsb_flux": ds["xrsb_flux"].values
})

ds.close()

print("GOES rows:", len(goes))


# -----------------------------------
# 3. Load NOAA flare catalogue
# -----------------------------------

print("Loading flare catalogue...")

flares = pd.read_csv(flare_files[0])

flares["start_time"] = pd.to_datetime(
    flares["start_time"],
    errors="coerce"
)

# Keep only M-class and X-class flares
mx_flares = flares[
    flares["flare_class"]
    .astype(str)
    .str.startswith(("M", "X"))
].copy()

# Remove records without valid start time
mx_flares = mx_flares.dropna(subset=["start_time"])

# Sort flare onset times
event_times = np.sort(
    mx_flares["start_time"].values.astype("datetime64[ns]")
)

print("M/X flare events:", len(event_times))


# -----------------------------------
# 4. Create future 30-minute labels
# -----------------------------------

# Label = 1 if an M/X flare starts
# within the next 30 minutes
# Label = 0 otherwise

goes_times = goes["time"].values.astype("datetime64[ns]")

forecast_minutes = 30

future_limit = (
    goes_times
    + np.timedelta64(forecast_minutes, "m")
)

# Find the next flare event after each GOES timestamp
next_event_index = np.searchsorted(
    event_times,
    goes_times,
    side="right"
)

# Check whether a future event exists
event_exists = next_event_index < len(event_times)

labels = np.zeros(len(goes_times), dtype=np.int8)

# Check if the next event occurs within 30 minutes
valid_rows = np.where(event_exists)[0]

labels[valid_rows] = (
    event_times[next_event_index[valid_rows]]
    <= future_limit[valid_rows]
).astype(np.int8)

goes["label"] = labels


# -----------------------------------
# 5. Save labelled dataset
# -----------------------------------

output_file = output_folder / "goes16_labels_2018.csv"

goes.to_csv(output_file, index=False)

print("\nLabel generation completed!")

print("Output file:", output_file)
print("Total rows:", len(goes))

print("\nLabel counts:")
print(goes["label"].value_counts())

print("\nPositive label count:")
print(int(goes["label"].sum()))

print("\nFirst 10 rows:")
print(goes.head(10))
