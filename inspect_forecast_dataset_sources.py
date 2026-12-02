from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent

files = [
    "data/processed/goes18_oct_nov_2025_features.csv",
    "data/processed/goes18_mx_events_oct_nov_2025.csv",
    "data/processed/goes18_xrsb_october2025_clean.csv",
    "data/processed/goes18_xrsb_november2025_clean.csv",
]

for filename in files:
    path = P / filename
    print("\n" + "=" * 70)
    print("FILE:", filename)

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_csv(path)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("\nFirst 2 rows:")
    print(df.head(2).to_string(index=False))

    print("\nData types:")
    print(df.dtypes.to_string())
