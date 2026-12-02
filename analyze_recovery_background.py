import pandas as pd
import numpy as np
from pathlib import Path

PROJECT = Path(r"C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI")
DATA = PROJECT / "data" / "processed"

event_file = DATA / "goes18_mx_events_oct_nov_2025.csv"
flux_files = [
    DATA / "goes18_xrsb_october2025_clean.csv",
    DATA / "goes18_xrsb_november2025_clean.csv",
]

frames = []
for path in flux_files:
    d = pd.read_csv(path)
    d["observation_time_utc"] = pd.to_datetime(
        d["observation_time_utc"], utc=True, errors="coerce"
    )
    d["xrsb_flux"] = pd.to_numeric(d["xrsb_flux"], errors="coerce")
    d["was_interpolated"] = (
        d["was_interpolated"].astype(str).str.lower().eq("true")
    )
    d = d.dropna(subset=["observation_time_utc", "xrsb_flux"])
    frames.append(d)

flux = pd.concat(frames, ignore_index=True)
flux = flux.sort_values("observation_time_utc")
flux = flux.drop_duplicates("observation_time_utc", keep="first")
flux = flux.loc[~flux["was_interpolated"]]
flux = flux.set_index("observation_time_utc").sort_index()

events = pd.read_csv(event_file)
events["start_time"] = pd.to_datetime(events["start_time"], utc=True, errors="coerce")
events["end_time"] = pd.to_datetime(events["end_time"], utc=True, errors="coerce")
events["background_irrad"] = pd.to_numeric(
    events["background_irrad"], errors="coerce"
)
events["xrsb_irrad"] = pd.to_numeric(
    events["xrsb_irrad"], errors="coerce"
)

rows = []

for _, e in events.iterrows():
    start = e["start_time"]
    end = e["end_time"]

    pre = flux.loc[
        (flux.index >= start - pd.Timedelta(minutes=60)) &
        (flux.index < start),
        "xrsb_flux"
    ]

    pre_median = pre.median() if len(pre) else np.nan
    pre_p10 = pre.quantile(0.10) if len(pre) else np.nan

    def nearest_flux(t):
        if pd.isna(t):
            return np.nan
        near = flux.loc[
            (flux.index >= t - pd.Timedelta(minutes=2)) &
            (flux.index <= t + pd.Timedelta(minutes=2)),
            "xrsb_flux"
        ]
        return near.iloc[0] if len(near) else np.nan

    end_flux = nearest_flux(end)

    background = e["background_irrad"]

    rows.append({
        "flare_id": e.get("flare_id", ""),
        "flare_class": e.get("flare_class", ""),
        "start_time_utc": start,
        "end_time_utc": end,
        "catalogue_background": background,
        "preflare_60m_median": pre_median,
        "preflare_60m_p10": pre_p10,
        "background_to_preflare_median": (
            background / pre_median
            if pd.notna(background) and pd.notna(pre_median) and pre_median > 0
            else np.nan
        ),
        "catalogue_peak_flux": e["xrsb_irrad"],
        "measured_flux_near_end": end_flux,
        "end_flux_to_background": (
            end_flux / background
            if pd.notna(end_flux) and pd.notna(background) and background > 0
            else np.nan
        ),
    })

result = pd.DataFrame(rows)
out = DATA / "goes18_recovery_background_diagnostics.csv"
result.to_csv(out, index=False)

print("\n--- BACKGROUND DIAGNOSTICS ---")
print("Events:", len(result))
print("\nCatalogue background / pre-flare median:")
print(result["background_to_preflare_median"].describe().to_string())
print("\nEnd flux / catalogue background:")
print(result["end_flux_to_background"].describe().to_string())

print("\nSample events:")
print(result[
    ["flare_id", "flare_class", "catalogue_background",
     "preflare_60m_median", "background_to_preflare_median",
     "measured_flux_near_end", "end_flux_to_background"]
].head(15).to_string(index=False))

print("\nSaved:", out)
