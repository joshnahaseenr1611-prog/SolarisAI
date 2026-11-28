
from pathlib import Path
import pandas as pd

project = Path(__file__).parent

input_file = (
    project / "data" / "processed"
    / "goes18_xrsb_october2025.csv"
)

output_file = (
    project / "data" / "processed"
    / "goes18_xrsb_october2025_clean.csv"
)

print("Loading October GOES-18 data...")

df = pd.read_csv(
    input_file,
    parse_dates=["observation_time_utc"]
)

df = df.sort_values("observation_time_utc")
df = df.drop_duplicates(
    subset="observation_time_utc",
    keep="last"
)

df = df.set_index("observation_time_utc")

# Keep exactly Oct 1-30, 2025
start = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
end = pd.Timestamp("2025-10-31 00:00:00", tz="UTC")

full_index = pd.date_range(
    start=start,
    end=end,
    freq="1min",
    inclusive="left"
)

df = df.reindex(full_index)
df.index.name = "observation_time_utc"

original_flux = df["xrsb_flux"].copy()

# Interpolate only short internal gaps:
# maximum 5 consecutive missing minutes
interpolated_flux = original_flux.interpolate(
    method="time",
    limit=5,
    limit_area="inside"
)

filled_mask = (
    original_flux.isna()
    & interpolated_flux.notna()
)

df["xrsb_flux"] = interpolated_flux
df["was_interpolated"] = filled_mask

print("\n===== CLEAN GOES-18 OCTOBER DATA =====")
print("Timeline rows:", len(df))
print("Expected rows:", 30 * 24 * 60)
print("Observed flux before interpolation:", original_flux.notna().sum())
print("Short-gap values interpolated:", filled_mask.sum())
print("Missing values remaining:", df["xrsb_flux"].isna().sum())
print("Start:", df.index.min())
print("End:", df.index.max())

df.reset_index().to_csv(output_file, index=False)

print("\nSaved:", output_file)
