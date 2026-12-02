from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent
INPUT = P / "data/processed/goes18_recovery_aware_forecast_dataset.csv"
OUT = P / "data/processed/recovery_forecast_splits"

HORIZON_MINUTES = 180

FEATURES = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
    "minutes_since_last_mx_end",
    "previous_mx_background",
    "residual_flux_background_ratio",
    "below_recovery_threshold",
    "recovery_confirmed_10_samples",
]

TARGETS = [
    "target_mx_30m",
    "target_mx_60m",
    "target_mx_120m",
    "target_mx_180m",
]

df = pd.read_csv(INPUT)
df["observation_time_utc"] = pd.to_datetime(
    df["observation_time_utc"], utc=True, errors="coerce"
)
df = df.dropna(subset=["observation_time_utc"]).sort_values(
    "observation_time_utc"
).reset_index(drop=True)

missing_columns = [
    c for c in FEATURES + TARGETS if c not in df.columns
]
if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")

# Remove rows whose 180-minute future window extends beyond
# the final timestamp in the dataset.
data_end = df["observation_time_utc"].max()
valid_label_end = data_end - pd.Timedelta(minutes=HORIZON_MINUTES)

df = df[df["observation_time_utc"] <= valid_label_end].copy()

train_start = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
val_start = pd.Timestamp("2025-11-01 00:00:00", tz="UTC")
test_start = pd.Timestamp("2025-11-16 00:00:00", tz="UTC")
data_period_end = pd.Timestamp("2025-12-01 00:00:00", tz="UTC")

purge = pd.Timedelta(minutes=HORIZON_MINUTES)

# Purge last 180 minutes of each earlier split so its target
# window does not cross into the next split.
train = df[
    (df["observation_time_utc"] >= train_start) &
    (df["observation_time_utc"] < val_start - purge)
].copy()

validation = df[
    (df["observation_time_utc"] >= val_start) &
    (df["observation_time_utc"] < test_start - purge)
].copy()

test = df[
    (df["observation_time_utc"] >= test_start) &
    (df["observation_time_utc"] < data_period_end)
].copy()

OUT.mkdir(parents=True, exist_ok=True)

splits = {
    "train": train,
    "validation": validation,
    "test": test,
}

summary_rows = []

for name, part in splits.items():
    path = OUT / f"goes18_{name}.csv"
    part.to_csv(path, index=False)

    print("\n" + "=" * 65)
    print(name.upper())
    print("Rows:", len(part))
    if len(part):
        print("Start:", part["observation_time_utc"].min())
        print("End  :", part["observation_time_utc"].max())

    for target in TARGETS:
        positives = int(part[target].sum())
        rate = positives / len(part) * 100 if len(part) else 0
        print(f"{target}: {positives} positives ({rate:.3f}%)")

    feature_missing = part[FEATURES].isna().sum()
    print("\nMissing feature values:")
    print(feature_missing[feature_missing > 0].to_string()
          if feature_missing.sum() else "None")

    summary_rows.append({
        "split": name,
        "rows": len(part),
        "start_utc": part["observation_time_utc"].min(),
        "end_utc": part["observation_time_utc"].max(),
        **{
            f"{target}_positives": int(part[target].sum())
            for target in TARGETS
        },
    })

summary = pd.DataFrame(summary_rows)
summary_path = P / "results/recovery_forecast_split_summary.csv"
summary_path.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("SPLIT FILES SAVED TO:", OUT)
print("SUMMARY SAVED TO:", summary_path)
print("Original dataset was not modified.")
