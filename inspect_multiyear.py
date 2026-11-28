
from pathlib import Path
import xarray as xr
import pandas as pd

# Project folder
project = Path(__file__).parent

# Multi-year data folders
goes_folder = (
    project / "data" / "raw" / "goes16_xrs" / "multi_year"
)

flare_folder = (
    project / "data" / "raw" / "flare_catalog" / "multi_year"
)

# Find downloaded files
goes_files = list(goes_folder.glob("*.nc"))
flare_files = list(flare_folder.glob("*.csv"))

print("GOES files found:", len(goes_files))
print("Flare catalogue files found:", len(flare_files))

if not goes_files:
    print("GOES file not found in multi_year folder!")
    raise SystemExit

if not flare_files:
    print("Flare catalogue not found in multi_year folder!")
    raise SystemExit


# -----------------------------------
# 1. Inspect GOES data
# -----------------------------------

print("\nLoading full mission GOES data...")

ds = xr.open_dataset(goes_files[0])

print("\nGOES dataset:")
print(ds)

print("\nGOES time range:")
print(ds["time"].values[0])
print(ds["time"].values[-1])

print("\nTotal GOES time points:")
print(ds.sizes["time"])

print("\nXRS-B missing values:")
print(int(ds["xrsb_flux"].isnull().sum().values))

ds.close()


# -----------------------------------
# 2. Inspect full flare catalogue
# -----------------------------------

print("\nLoading full flare catalogue...")

flares = pd.read_csv(flare_files[0])

print("\nCatalogue shape:")
print(flares.shape)

print("\nFlare time range:")
print(flares["start_time"].min())
print(flares["start_time"].max())


# -----------------------------------
# 3. Count M and X class flares
# -----------------------------------

flares["flare_class"] = (
    flares["flare_class"]
    .astype(str)
    .str.strip()
    .str.upper()
)

mx_flares = flares[
    flares["flare_class"].str.startswith(("M", "X"))
]

print("\nAll flare class counts:")
print(flares["flare_class"].value_counts().sort_index())

print("\nTotal M/X flare records:")
print(len(mx_flares))

print("\nM-class count:")
print(mx_flares["flare_class"].str.startswith("M").sum())

print("\nX-class count:")
print(mx_flares["flare_class"].str.startswith("X").sum())

print("\nFirst 10 M/X events:")
print(
    mx_flares[
        ["start_time", "time", "end_time", "flare_class"]
    ].head(10)
)

print("\nFull mission inspection completed!")
