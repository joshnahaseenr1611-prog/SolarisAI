
from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------------
# 1. Paths
# -----------------------------------

project = Path(__file__).parent

input_file = (
    project / "data" / "processed"
    / "goes16_multiyear_labels.csv"
)

output_file = (
    project / "data" / "processed"
    / "goes16_features.csv"
)

print("Loading labelled dataset...")

data = pd.read_csv(input_file, parse_dates=["time"])

data = data.sort_values("time").reset_index(drop=True)

print("Total rows:", len(data))


# -----------------------------------
# 2. Handle invalid flux values
# -----------------------------------

# Flux must be positive to calculate log10
data.loc[data["xrsb_flux"] <= 0, "xrsb_flux"] = np.nan

# Fill only short gaps (maximum 5 minutes)
data["xrsb_flux"] = data["xrsb_flux"].interpolate(
    method="linear",
    limit=5,
    limit_area="inside"
)

# Convert flux to log scale
data["log_flux"] = np.log10(data["xrsb_flux"])


# -----------------------------------
# 3. Create past 60-minute features
# -----------------------------------

print("Creating rolling features...")

# Average flux over previous 60 minutes
data["mean_60m"] = (
    data["log_flux"]
    .rolling(window=60, min_periods=45)
    .mean()
)

# Maximum flux over previous 60 minutes
data["max_60m"] = (
    data["log_flux"]
    .rolling(window=60, min_periods=45)
    .max()
)

# Standard deviation over previous 60 minutes
data["std_60m"] = (
    data["log_flux"]
    .rolling(window=60, min_periods=45)
    .std()
)

# Average flux over previous 10 minutes
data["mean_10m"] = (
    data["log_flux"]
    .rolling(window=10, min_periods=8)
    .mean()
)

# Flux change over the previous 10 minutes
data["trend_10m"] = (
    data["log_flux"] - data["log_flux"].shift(10)
)


# -----------------------------------
# 4. Select model features
# -----------------------------------

feature_columns = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

# Keep time, features and target label
feature_data = data[
    ["time"] + feature_columns + ["label"]
].copy()


# -----------------------------------
# 5. Sample every 5 minutes
# -----------------------------------

# Reduces dataset size and training time
feature_data = feature_data.iloc[::5].copy()

print("Rows after 5-minute sampling:", len(feature_data))


# -----------------------------------
# 6. Remove rows with missing features
# -----------------------------------

before = len(feature_data)

feature_data = feature_data.dropna(
    subset=feature_columns
).reset_index(drop=True)

removed = before - len(feature_data)

print("Rows removed due to missing features:", removed)


# -----------------------------------
# 7. Save feature dataset
# -----------------------------------

feature_data.to_csv(output_file, index=False)

print("\nFeature generation completed!")

print("Saved file:", output_file)
print("Final dataset shape:", feature_data.shape)

print("\nFeature columns:")
print(feature_columns)

print("\nLabel distribution:")
print(feature_data["label"].value_counts())

print("\nFirst 5 rows:")
print(feature_data.head())

print("\nFeature dataset ready!")
