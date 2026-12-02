import pandas as pd

path = "data/processed/goes18_oct_nov_2025_features.csv"
df = pd.read_csv(path, parse_dates=["observation_time_utc"])
df = df.sort_values("observation_time_utc").reset_index(drop=True)

print("TOTAL ROWS:", len(df))
print("POSITIVE LABELS:", int(df["label"].sum()))

# Find continuous positive-label groups
positive = df["label"].eq(1)
group_id = positive.ne(positive.shift()).cumsum()

events = (
    df[positive]
    .assign(group=group_id[positive])
    .groupby("group")
    .agg(
        start=("observation_time_utc", "min"),
        end=("observation_time_utc", "max"),
        samples=("label", "size"),
        peak_log_flux=("log_flux", "max")
    )
)

events["duration_minutes"] = (
    events["end"] - events["start"]
).dt.total_seconds() / 60

print("\nCONTINUOUS POSITIVE LABEL GROUPS:")
print(events.to_string(index=False))

print("\nRAW GOES-18 FILE COLUMNS:")
raw_path = "data/processed/goes18_xrsb_october2025_clean.csv"
raw = pd.read_csv(raw_path, nrows=5)
print(raw.columns.tolist())
print(raw.head().to_string(index=False))
