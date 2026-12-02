from pathlib import Path
import pandas as pd
import numpy as np

P = Path(__file__).resolve().parent

recovery = pd.read_csv(P / "data/processed/goes18_recovery_vs_next_mx.csv")
recovery["flare_id"] = recovery["flare_id"].astype(str)
recovery["next_mx_start_utc"] = pd.to_datetime(
    recovery["next_mx_start_utc"], utc=True, errors="coerce"
)

parts = []
for filename in [
    "data/processed/goes18_xrsb_october2025_clean.csv",
    "data/processed/goes18_xrsb_november2025_clean.csv",
]:
    df = pd.read_csv(P / filename)
    df["time"] = pd.to_datetime(df["observation_time_utc"], utc=True)
    df["flux"] = pd.to_numeric(df["xrsb_flux"], errors="coerce")

    if "was_interpolated" in df.columns:
        df = df[~df["was_interpolated"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )]

    df = df.dropna(subset=["time", "flux"])
    df = df[df["flux"] > 0]
    parts.append(df[["time", "flux"]])

flux = pd.concat(parts).drop_duplicates("time").sort_values("time")

cases = ["202510152154", "202510180632"]
offsets = [-10, -5, -3, -1, 1, 3, 5, 10]

for case in cases:
    row = recovery[recovery["flare_id"] == case].iloc[0]
    t0 = row["next_mx_start_utc"]

    print("\n" + "=" * 60)
    print("CASE:", case, "| Next M/X:", t0)

    for minute in offsets:
        target = t0 + pd.Timedelta(minutes=minute)

        # Use closest valid observation within 1.5 minutes
        nearby = flux[
            (flux["time"] >= target - pd.Timedelta(minutes=1.5)) &
            (flux["time"] <= target + pd.Timedelta(minutes=1.5))
        ].copy()

        if nearby.empty:
            print(f"T{minute:+} min: no nearby valid observation")
            continue

        nearby["distance"] = abs(nearby["time"] - target)
        value = nearby.sort_values("distance").iloc[0]

        print(
            f"T{minute:+} min | "
            f"obs={value['time']} | "
            f"flux={value['flux']:.3e} W/m²"
        )
