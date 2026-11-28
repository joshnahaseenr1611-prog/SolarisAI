import glob
import os
import pandas as pd
import numpy as np

print("Loading existing features...")
features = pd.read_csv(
    "data/processed/goes16_features.csv",
    parse_dates=["time"]
)

print("Loading flare catalogue...")
catalog_files = glob.glob(
    os.path.join(
        "data",
        "raw",
        "flare_catalog",
        "multi_year",
        "*.csv"
    )
)

if not catalog_files:
    raise FileNotFoundError(
        "No flare catalogue CSV found in multi_year folder!"
    )

print("Catalogue file:", catalog_files[0])

catalog = pd.read_csv(
    catalog_files[0],
    low_memory=False
)

# Parse catalogue timestamps
catalog["start_time"] = pd.to_datetime(
    catalog["start_time"], errors="coerce"
)
catalog["time"] = pd.to_datetime(
    catalog["time"], errors="coerce"
)
catalog["end_time"] = pd.to_datetime(
    catalog["end_time"], errors="coerce"
)

catalog["xrsb_irrad"] = pd.to_numeric(
    catalog["xrsb_irrad"], errors="coerce"
)

# Keep valid flare peak records
catalog = catalog.dropna(
    subset=["time", "start_time", "xrsb_irrad"]
).copy()

# Sort by flare peak time
catalog = catalog.sort_values("time").reset_index(drop=True)

sample_times = features["time"].values
peak_times = catalog["time"].values

print("Creating recovery features...")

# -------------------------------------------------
# 1. Time since latest flare peak
# -------------------------------------------------

peak_positions = np.searchsorted(
    peak_times,
    sample_times,
    side="right"
) - 1

has_previous_peak = peak_positions >= 0

minutes_since_peak = np.full(
    len(features), np.nan
)

previous_peak_flux = np.full(
    len(features), np.nan
)

peak_flux_values = catalog["xrsb_irrad"].values

minutes_since_peak[has_previous_peak] = (
    (
        sample_times[has_previous_peak]
        - peak_times[peak_positions[has_previous_peak]]
    ) / np.timedelta64(1, "m")
)

previous_peak_flux[has_previous_peak] = (
    peak_flux_values[peak_positions[has_previous_peak]]
)

# Log-transform previous peak flux
previous_peak_log_flux = np.full(
    len(features), np.nan
)

valid_flux = previous_peak_flux > 0

previous_peak_log_flux[valid_flux] = np.log10(
    previous_peak_flux[valid_flux]
)

# -------------------------------------------------
# 2. Time since latest completed flare
# -------------------------------------------------

completed = catalog.dropna(
    subset=["end_time", "start_time"]
).copy()

completed = completed[
    completed["end_time"] >= completed["start_time"]
]

completed = completed.sort_values(
    "end_time"
).reset_index(drop=True)

end_times = completed["end_time"].values

end_positions = np.searchsorted(
    end_times,
    sample_times,
    side="right"
) - 1

has_completed_flare = end_positions >= 0

minutes_since_end = np.full(
    len(features), np.nan
)

previous_duration = np.full(
    len(features), np.nan
)

completed_start = completed["start_time"].values
completed_end = completed["end_time"].values

minutes_since_end[has_completed_flare] = (
    (
        sample_times[has_completed_flare]
        - end_times[end_positions[has_completed_flare]]
    ) / np.timedelta64(1, "m")
)

previous_duration[has_completed_flare] = (
    (
        completed_end[end_positions[has_completed_flare]]
        - completed_start[end_positions[has_completed_flare]]
    ) / np.timedelta64(1, "m")
)

# -------------------------------------------------
# Add new features
# -------------------------------------------------

features["minutes_since_last_flare_peak"] = (
    minutes_since_peak
)

features["minutes_since_last_flare_end"] = (
    minutes_since_end
)

features["previous_flare_peak_log_flux"] = (
    previous_peak_log_flux
)

features["previous_flare_duration"] = (
    previous_duration
)

# Fill missing history with -1
# This indicates no previous flare was available
new_columns = [
    "minutes_since_last_flare_peak",
    "minutes_since_last_flare_end",
    "previous_flare_peak_log_flux",
    "previous_flare_duration"
]

features[new_columns] = features[new_columns].fillna(-1)

output_path = (
    "data/processed/goes16_recovery_features.csv"
)

features.to_csv(output_path, index=False)

print("\nRecovery feature dataset created!")
print("Output:", output_path)
print("Shape:", features.shape)
print("\nNew features:")
print(new_columns)
