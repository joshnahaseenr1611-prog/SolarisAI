
from pathlib import Path
import numpy as np
import pandas as pd

project = Path(__file__).parent

data_file = (
    project / "data" / "processed"
    / "goes18_xrsb_october2025_clean.csv"
)

flare_file = (
    project / "data" / "raw"
    / "goes_flare_report_2025.csv"
)

output_file = (
    project / "data" / "processed"
    / "goes18_october2025_labeled.csv"
)

print("Loading clean GOES-18 data...")

df = pd.read_csv(
    data_file,
    parse_dates=["observation_time_utc"]
)

df = df.sort_values("observation_time_utc")
df = df.set_index("observation_time_utc")

# Ensure flux is positive before taking logarithm
flux = pd.to_numeric(df["xrsb_flux"], errors="coerce")
flux = flux.where(flux > 0)

df["log_flux"] = np.log10(flux)

# -------------------------------
# Feature engineering
# -------------------------------

print("Creating 60-minute and 10-minute features...")

df["mean_60m"] = df["log_flux"].rolling(
    60, min_periods=60
).mean()

df["max_60m"] = df["log_flux"].rolling(
    60, min_periods=60
).max()

df["std_60m"] = df["log_flux"].rolling(
    60, min_periods=60
).std()

df["mean_10m"] = df["log_flux"].rolling(
    10, min_periods=10
).mean()

previous_10m = df["log_flux"].shift(10).rolling(
    10, min_periods=10
).mean()

df["trend_10m"] = df["mean_10m"] - previous_10m

# Require all 60 past minutes to have valid flux
valid_history = df["log_flux"].rolling(
    60, min_periods=60
).count() == 60

# -------------------------------
# Load M/X flare start times
# -------------------------------

print("Loading NOAA flare catalogue...")

flares = pd.read_csv(flare_file)

flares["start_time"] = pd.to_datetime(
    flares["start_time"], utc=True
)

flares["class_letter"] = (
    flares["flare_class"].astype(str).str[0]
)

flares = flares[
    (flares["start_time"] >= "2025-10-01")
    & (flares["start_time"] < "2025-11-01")
    & (flares["class_letter"].isin(["M", "X"]))
].sort_values("start_time")

flare_times = flares["start_time"].astype("int64").to_numpy()

print("M/X flare events:", len(flare_times))

# -------------------------------
# Label next 30 minutes
# -------------------------------

print("Creating next-30-minute labels...")

sample_times = df.index.astype("int64").to_numpy()
future_limit = sample_times + pd.Timedelta(minutes=30).value

# Find first flare strictly after each sample time
positions = np.searchsorted(
    flare_times,
    sample_times,
    side="right"
)

labels = np.zeros(len(df), dtype=np.int8)

has_future_flare = positions < len(flare_times)

valid_positions = np.where(has_future_flare)[0]

labels[valid_positions] = (
    flare_times[positions[valid_positions]]
    <= future_limit[valid_positions]
).astype(np.int8)

df["label"] = labels

# Only keep samples with valid 60-minute history
# and a complete 30-minute forecast horizon
forecast_end = pd.Timestamp("2025-10-31 00:00:00", tz="UTC")
complete_horizon = df.index + pd.Timedelta(minutes=30) < forecast_end

df = df[valid_history & complete_horizon].copy()

# Keep model features + target
feature_columns = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
]

result = df[feature_columns + ["label"]].dropna()

result = result.reset_index()

result.to_csv(output_file, index=False)

print("\n===== OCTOBER LABELED DATASET =====")
print("Rows:", len(result))
print("Positive samples:", int(result["label"].sum()))
print("Negative samples:", int((result["label"] == 0).sum()))
print("Actual M/X events:", len(flares))
print("Output:", output_file)
print("\nLabel counts:")
print(result["label"].value_counts().sort_index())
