
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

project = Path(__file__).parent

input_folder = project / "data" / "raw" / "goes18_historical"
output_file = project / "data" / "processed" / "goes18_xrsb_october2025.csv"

files = sorted(input_folder.glob("*.nc"))

if not files:
    raise FileNotFoundError(f"No NetCDF files found in {input_folder}")

all_days = []

for input_file in files:
    print(f"\nProcessing: {input_file.name}")

    with h5py.File(input_file, "r") as nc:
        time_seconds = nc["time"][:]
        channel_1 = nc["irradiance_xrsb1"][:]
        channel_2 = nc["irradiance_xrsb2"][:]
        primary_flag = nc["primary_xrsb"][:]
        quality_flags = nc["quality_flags"][:]

    # Select primary XRS-B channel
    xrsb_flux = np.where(
        primary_flag == 0,
        channel_1,
        channel_2
    )

    timestamps = pd.to_datetime(
        time_seconds,
        unit="s",
        origin="2000-01-01 12:00:00",
        utc=True
    )

    valid = (
        np.isfinite(time_seconds)
        & np.isfinite(xrsb_flux)
        & (xrsb_flux > 0)
        & np.isin(primary_flag, [0, 1])
        & (quality_flags == 0)
    )

    day_data = pd.DataFrame({
        "observation_time_utc": timestamps[valid],
        "xrsb_flux": xrsb_flux[valid]
    })

    day_data = (
        day_data.sort_values("observation_time_utc")
        .drop_duplicates("observation_time_utc")
        .set_index("observation_time_utc")
    )

    # Resample to 1-minute mean
    minute_data = day_data.resample("1min").mean().dropna()
    minute_data = minute_data.reset_index()

    minute_data["satellite"] = "GOES-18"
    minute_data["energy_band"] = "0.1-0.8 nm"

    print("Valid raw samples:", int(valid.sum()))
    print("Minute samples:", len(minute_data))

    all_days.append(minute_data)

combined = pd.concat(all_days, ignore_index=True)

combined = (
    combined.sort_values("observation_time_utc")
    .drop_duplicates("observation_time_utc")
    .reset_index(drop=True)
)

output_file.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(output_file, index=False)

print("\n===== GOES-18 7-DAY DATASET =====")
print("Files processed:", len(files))
print("Total minute samples:", len(combined))
print("Start:", combined["observation_time_utc"].min())
print("End:", combined["observation_time_utc"].max())
print("Saved:", output_file)
