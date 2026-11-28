from pathlib import Path
import pandas as pd

project = Path(__file__).parent
processed = project / "data" / "processed"

oct_file = processed / "goes18_october2025_features.csv"
nov_file = processed / "goes18_november2025_features.csv"
out_file = processed / "goes18_oct_nov_2025_features.csv"

print("Loading October features...")
oct_data = pd.read_csv(oct_file, parse_dates=["observation_time_utc"])

print("Loading November features...")
nov_data = pd.read_csv(nov_file, parse_dates=["observation_time_utc"])

print("Combining datasets...")
data = pd.concat([oct_data, nov_data], ignore_index=True)

data = data.sort_values("observation_time_utc")
data = data.drop_duplicates("observation_time_utc")

data.to_csv(out_file, index=False)

print("\n===== COMBINED DATASET =====")
print("Total rows:", len(data))
print("Positive:", int(data["label"].sum()))
print("Negative:", int((data["label"] == 0).sum()))
print("Positive rate:", round(data["label"].mean() * 100, 3), "%")
print("Start:", data["observation_time_utc"].min())
print("End:", data["observation_time_utc"].max())
print("Missing values:", int(data.isna().sum().sum()))
print("Saved:", out_file)
