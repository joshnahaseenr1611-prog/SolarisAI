from pathlib import Path
import numpy as np
import pandas as pd

project = Path(__file__).parent

clean_file = project / "data" / "processed" / "goes18_xrsb_november2025_clean.csv"
label_file = project / "data" / "processed" / "goes18_november2025_labeled_month.csv"
output_file = project / "data" / "processed" / "goes18_november2025_features.csv"

print("Loading clean November GOES-18 data...")

data = pd.read_csv(
    clean_file,
    parse_dates=["observation_time_utc"]
)

data = data.sort_values("observation_time_utc")
data = data.drop_duplicates("observation_time_utc")
data = data.set_index("observation_time_utc")

full_index = pd.date_range(
    start="2025-11-01 00:00:00",
    end="2025-12-01 00:00:00",
    freq="1min",
    inclusive="left",
    tz="UTC"
)

data = data.reindex(full_index)
data.index.name = "observation_time_utc"

flux = pd.to_numeric(data["xrsb_flux"], errors="coerce")
flux = flux.where(flux > 0)

print("Timeline rows:", len(data))
print("Missing flux:", int(flux.isna().sum()))

print("Creating features...")

log_flux = np.log10(flux)

features = pd.DataFrame(index=data.index)
features["log_flux"] = log_flux

rolling_60 = log_flux.rolling(window=60, min_periods=60)

features["mean_60m"] = rolling_60.mean()
features["max_60m"] = rolling_60.max()
features["std_60m"] = rolling_60.std()

mean_10m = log_flux.rolling(window=10, min_periods=10).mean()

features["mean_10m"] = mean_10m
features["trend_10m"] = mean_10m - mean_10m.shift(10)

print("Loading November labels...")

labels = pd.read_csv(
    label_file,
    parse_dates=["observation_time_utc"]
)

labels = labels.set_index("observation_time_utc")
labels = labels[["label"]]

combined = features.join(labels, how="inner")

feature_columns = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

combined = combined.dropna(subset=feature_columns)
combined = combined.reset_index()

combined.to_csv(output_file, index=False)

print("\n===== NOVEMBER FEATURE SUMMARY =====")
print("Rows:", len(combined))
print("Positive:", int(combined["label"].sum()))
print("Negative:", int((combined["label"] == 0).sum()))
print("Feature columns:", feature_columns)
print("Missing values:", int(combined.isna().sum().sum()))
print("Saved:", output_file)
