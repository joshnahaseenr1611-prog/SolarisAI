import pandas as pd
from pathlib import Path

project = Path(r"C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI")
files = [
    project / "data/processed/goes18_xrsb_october2025_clean.csv",
    project / "data/processed/goes18_xrsb_november2025_clean.csv"
]

frames = []
for f in files:
    d = pd.read_csv(f)
    d["observation_time_utc"] = pd.to_datetime(
        d["observation_time_utc"], utc=True, errors="coerce"
    )
    d["xrsb_flux"] = pd.to_numeric(d["xrsb_flux"], errors="coerce")
    print(f"\nFILE: {f.name}")
    print("Rows:", len(d))
    print("Time range:", d["observation_time_utc"].min(), "to",
          d["observation_time_utc"].max())
    print("Interpolated:", d["was_interpolated"].astype(str).str.lower().eq("true").sum())
    frames.append(d)

flux = pd.concat(frames, ignore_index=True)
flux = flux.dropna(subset=["observation_time_utc", "xrsb_flux"])
flux = flux.sort_values("observation_time_utc")

print("\n--- COMBINED FLUX CHECK ---")
print("Rows before duplicate removal:", len(flux))
print("Duplicate timestamps:", flux["observation_time_utc"].duplicated().sum())

flux = flux.drop_duplicates("observation_time_utc", keep="first")
delta = flux["observation_time_utc"].diff().dropna()
expected_minutes = int(
    (flux["observation_time_utc"].max() -
     flux["observation_time_utc"].min()).total_seconds() / 60
)

print("Rows after duplicate removal:", len(flux))
print("Start:", flux["observation_time_utc"].min())
print("End:", flux["observation_time_utc"].max())
print("Expected minute intervals:", expected_minutes)
print("Actual intervals:", len(delta))
print("Intervals longer than 1 minute:", int((delta > pd.Timedelta(minutes=1)).sum()))
print("Largest time gap:", delta.max())
print("Flux min:", flux["xrsb_flux"].min())
print("Flux max:", flux["xrsb_flux"].max())
print("Non-positive flux rows:", int((flux["xrsb_flux"] <= 0).sum()))

events_path = project / "data/processed/goes18_mx_events_oct_nov_2025.csv"
events = pd.read_csv(events_path)
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
missing = events[events["end_time"].isna()]

print("\n--- M/X EVENTS WITH MISSING END TIME ---")
print("Count:", len(missing))
cols = [c for c in ["flare_id", "start_time", "flare_class", "end_time"] if c in missing.columns]
print(missing[cols].to_string(index=False))
