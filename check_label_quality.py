
from pathlib import Path
import pandas as pd

project = Path(__file__).parent

labeled_file = (
    project / "data" / "processed"
    / "goes18_october2025_labeled.csv"
)

flare_file = (
    project / "data" / "raw"
    / "goes_flare_report_2025.csv"
)

df = pd.read_csv(
    labeled_file,
    parse_dates=["observation_time_utc"]
)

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
]

positive_times = df.loc[
    df["label"] == 1,
    "observation_time_utc"
]

covered = 0
missed = []

for _, flare in flares.iterrows():
    start = flare["start_time"] - pd.Timedelta(minutes=30)
    end = flare["start_time"]

    matched = positive_times[
        (positive_times >= start)
        & (positive_times < end)
    ]

    if len(matched) > 0:
        covered += 1
    else:
        missed.append(
            f"{flare['start_time']} {flare['flare_class']}"
        )

print("===== LABEL QUALITY CHECK =====")
print("Total M/X flares:", len(flares))
print("Flares represented:", covered)
print("Flares missed:", len(missed))

if missed:
    print("\nMissed flare events:")
    for item in missed:
        print(item)
