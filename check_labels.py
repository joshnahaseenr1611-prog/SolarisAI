
from pathlib import Path
import pandas as pd

project = Path(__file__).parent

flare_file = (
    project / "data" / "raw" / "flare_catalog"
    / "sci_xrsf-l2-flrpt_geo_y2018_v1-0-1.csv"
)

label_file = (
    project / "data" / "processed"
    / "goes16_labels_2018.csv"
)

# Load flare catalogue
flares = pd.read_csv(flare_file)

print("\nAll flare class counts:")
print(flares["flare_class"].value_counts().sort_index())

# Show M and X class records
mx_flares = flares[
    flares["flare_class"]
    .astype(str)
    .str.strip()
    .str.upper()
    .str.startswith(("M", "X"))
]

print("\nM/X flare count:", len(mx_flares))

print("\nM/X flare details:")
print(
    mx_flares[
        ["start_time", "time", "end_time", "flare_class"]
    ].to_string(index=False)
)

# Load labelled dataset
data = pd.read_csv(label_file)

print("\nMissing XRS-B flux values:")
print(data["xrsb_flux"].isna().sum())

print("\nMissing flux percentage:")
print(
    round(data["xrsb_flux"].isna().mean() * 100, 2),
    "%"
)

print("\nLabel counts:")
print(data["label"].value_counts())

print("\nPositive label timestamps:")
print(data.loc[data["label"] == 1, "time"].head(5))
print("...")
print(data.loc[data["label"] == 1, "time"].tail(5))
