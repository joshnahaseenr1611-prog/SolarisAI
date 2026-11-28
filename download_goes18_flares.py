
from pathlib import Path
import pandas as pd
import requests

project = Path(__file__).parent
raw_dir = project / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

url = (
    "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/"
    "goes/multi/l2/data/xrsf-l2-flrpt_science/csv/"
    "sci_xrsf-l2-flrpt_geo_y2025_v1-0-1.csv"
)

report_file = raw_dir / "goes_flare_report_2025.csv"
output_file = raw_dir / "goes18_flares_oct24_30_2025.csv"

print("Downloading NOAA 2025 GOES Flare Report...")

response = requests.get(url, timeout=60)
response.raise_for_status()

report_file.write_bytes(response.content)

print("Downloaded:", report_file)

df = pd.read_csv(report_file, low_memory=False)

print("Report rows:", len(df))
print("Available columns:", df.columns.tolist())

# Parse flare start time as UTC
df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True, errors="coerce"
)

# Our GOES-18 data period: Oct 24 to Oct 30, 2025
start = pd.Timestamp("2025-10-24T00:00:00Z")
end = pd.Timestamp("2025-10-31T00:00:00Z")

period = df[
    (df["start_time"] >= start)
    & (df["start_time"] < end)
].copy()

# Keep M-class and X-class events
period["flare_class"] = period["flare_class"].astype(str)

mx_flares = period[
    period["flare_class"].str.startswith(("M", "X"))
].copy()

period.to_csv(output_file, index=False)

print("\nEvents in Oct 24-30:", len(period))
print("M/X flares:", len(mx_flares))
print("\nM/X flare details:")

if len(mx_flares) > 0:
    print(
        mx_flares[
            ["start_time", "time", "flare_class", "xrsb_irrad_source"]
        ].to_string(index=False)
    )
else:
    print("No M/X flares found in this date range.")

print("\nSaved filtered events:", output_file)
