from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent
FILE = P / "data/processed/goes18_recovery_aware_forecast_dataset.csv"

df = pd.read_csv(FILE)

print("=" * 70)
print("DATASET AUDIT")
print("=" * 70)

print("\nRows:", len(df))
print("Columns:", len(df.columns))
print("\nColumn names:")
for col in df.columns:
    print(" -", col)

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values:")
missing = df.isna().sum()
print(missing[missing > 0].to_string() if missing.sum() else "No missing values")

print("\nDuplicate rows:", df.duplicated().sum())

time_col = "observation_time_utc"
if time_col in df.columns:
    times = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    print("\nTime range:")
    print("Start:", times.min())
    print("End  :", times.max())
    print("Invalid timestamps:", times.isna().sum())
    print("Duplicate timestamps:", times.duplicated().sum())

target_cols = [
    "target_mx_30m",
    "target_mx_60m",
    "target_mx_120m",
    "target_mx_180m",
]

print("\nTarget validation:")
for col in target_cols:
    if col not in df.columns:
        print(f"{col}: MISSING COLUMN")
        continue

    print(
        f"{col}: values={sorted(df[col].dropna().unique().tolist())}, "
        f"missing={df[col].isna().sum()}, "
        f"positives={int(df[col].sum())}"
    )

print("\nFirst 3 rows:")
print(df.head(3).to_string(index=False))

print("\nLast 3 rows:")
print(df.tail(3).to_string(index=False))

print("\nAudit complete.")
