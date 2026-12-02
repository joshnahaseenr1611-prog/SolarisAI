import pandas as pd
from pathlib import Path

PROJECT = Path(r"C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI")
DATA = PROJECT / "data" / "processed"

events = pd.read_csv(DATA / "goes18_mx_events_oct_nov_2025.csv")
events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
events = events.sort_values("start_time").reset_index(drop=True)

recovery = pd.read_csv(DATA / "goes18_recovery_candidates_oct_nov_2025.csv")
recovery["recovery_time_utc"] = pd.to_datetime(
    recovery["recovery_time_utc"], utc=True, errors="coerce"
)

events = events.merge(
    recovery[["flare_id", "recovery_time_utc", "recovery_time_minutes", "status"]],
    on="flare_id",
    how="left"
)

events["next_mx_start"] = events["start_time"].shift(-1)
events["minutes_to_next_mx"] = (
    events["next_mx_start"] - events["start_time"]
).dt.total_seconds() / 60

events["next_event_before_recovery"] = (
    events["next_mx_start"].notna() &
    events["recovery_time_utc"].notna() &
    (events["next_mx_start"] < events["recovery_time_utc"])
)

print("\n--- CLOSE / REPEATED M-X EVENTS ---")
cols = [
    "flare_id", "flare_class", "start_time", "end_time",
    "minutes_to_next_mx", "recovery_time_minutes",
    "next_event_before_recovery", "status"
]
print(events.loc[events["minutes_to_next_mx"] <= 180, cols].to_string(index=False))

print("\n--- SUMMARY ---")
print("Events with another M/X within 30 min:",
      int((events["minutes_to_next_mx"] <= 30).sum()))
print("Within 60 min:",
      int((events["minutes_to_next_mx"] <= 60).sum()))
print("Within 120 min:",
      int((events["minutes_to_next_mx"] <= 120).sum()))
print("Next event before recovery candidate:",
      int(events["next_event_before_recovery"].sum()))
