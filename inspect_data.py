
from pathlib import Path
import xarray as xr
import pandas as pd

# -----------------------------------
# 1. Project folder and file locations
# -----------------------------------

project = Path(__file__).parent

goes_folder = project / "data" / "raw" / "goes16_xrs"
flare_folder = project / "data" / "raw" / "flare_catalog"

goes_files = list(goes_folder.glob("*.nc"))
flare_files = list(flare_folder.glob("*.csv"))

print("GOES files found:", len(goes_files))
print("Flare catalogue files found:", len(flare_files))

if not goes_files:
    print("GOES .nc file not found!")
    raise SystemExit

if not flare_files:
    print("Flare .csv file not found!")
    raise SystemExit


# -----------------------------------
# 2. Read GOES-16 data
# -----------------------------------

print("\nReading GOES-16 data...")

ds = xr.open_dataset(goes_files[0])

print("\nGOES Dataset:")
print(ds)

print("\nAvailable variables:")
print(list(ds.data_vars))


# -----------------------------------
# 3. Inspect GOES XRS-B flux
# -----------------------------------

print("\nGOES XRS-B flux sample:")
print(ds["xrsb_flux"].head(10).values)

print("\nGOES time range:")
print(ds["time"].values[0])
print(ds["time"].values[-1])

print("\nTotal GOES time points:")
print(ds.sizes["time"])


# -----------------------------------
# 4. Read NOAA flare catalogue
# -----------------------------------

print("\nReading NOAA flare catalogue...")

flares = pd.read_csv(flare_files[0])

print("\nFlare catalogue shape:")
print(flares.shape)

print("\nFlare catalogue columns:")
print(list(flares.columns))

print("\nFirst 5 flare records:")
print(flares.head())


# -----------------------------------
# 5. Inspect flare classes
# -----------------------------------

print("\nFlare class counts:")
print(flares["flare_class"].value_counts())


# -----------------------------------
# 6. Convert flare times to datetime
# -----------------------------------

flares["start_time"] = pd.to_datetime(
    flares["start_time"],
    errors="coerce"
)

flares["time"] = pd.to_datetime(
    flares["time"],
    errors="coerce"
)

flares["end_time"] = pd.to_datetime(
    flares["end_time"],
    errors="coerce"
)

print("\nFlare start time range:")
print(flares["start_time"].min())
print(flares["start_time"].max())


# -----------------------------------
# 7. Filter M-class and X-class flares
# -----------------------------------

# M-class and X-class flares are our initial target

m_x_flares = flares[
    flares["flare_class"].astype(str).str.startswith(("M", "X"))
]

print("\nM-class and X-class flare count:")
print(len(m_x_flares))

print("\nM-class and X-class flare records:")
print(
    m_x_flares[
        ["start_time", "time", "end_time", "flare_class"]
    ].head(10)
)


# -----------------------------------
# 8. Close GOES dataset
# -----------------------------------

ds.close()

print("\nData inspection completed successfully!")
