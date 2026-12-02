from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent
RECOVERY_FILE = PROJECT / "data/processed/goes18_recovery_vs_next_mx.csv"
EVENT_FILE = PROJECT / "data/processed/goes18_mx_events_oct_nov_2025.csv"

FLUX_FILES = [
    PROJECT / "data/processed/goes18_xrsb_october2025_clean.csv",
    PROJECT / "data/processed/goes18_xrsb_november2025_clean.csv",
]

TARGET_IDS = ["202510152154", "202510180632"]
WINDOW_BEFORE_MIN = 60
WINDOW_AFTER_NEXT_MIN = 30
BACKGROUND_MULTIPLIER = 1.5

def read_csv_if_exists(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)

def find_column(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None

def parse_time(series):
    return pd.to_datetime(series, utc=True, errors="coerce")

recovery = read_csv_if_exists(RECOVERY_FILE)
events = read_csv_if_exists(EVENT_FILE)

# Event catalogue columns
event_id_col = find_column(events, ["flare_id", "event_id", "id"])
event_start_col = find_column(events, ["start_time_utc", "start_time", "event_start"])
event_end_col = find_column(events, ["end_time_utc", "end_time", "event_end"])
background_col = find_column(events, ["background_irrad", "background_flux", "background"])

if not event_id_col:
    raise ValueError(f"Could not identify event ID column. Columns: {list(events.columns)}")

events[event_id_col] = events[event_id_col].astype(str).str.strip()
events["_start"] = parse_time(events[event_start_col]) if event_start_col else pd.NaT
events["_end"] = parse_time(events[event_end_col]) if event_end_col else pd.NaT

# Load clean flux data
flux_parts = []
for path in FLUX_FILES:
    if not path.exists():
        print(f"WARNING: missing flux file: {path}")
        continue

    df = pd.read_csv(path)
    time_col = find_column(df, ["observation_time_utc", "time_utc", "timestamp", "time"])
    flux_col = find_column(df, ["xrsb_flux", "flux", "xrsa_flux"])

    if not time_col or not flux_col:
        raise ValueError(
            f"Could not identify time/flux columns in {path.name}. "
            f"Columns: {list(df.columns)}"
        )

    part = pd.DataFrame()
    part["time"] = parse_time(df[time_col])
    part["flux"] = pd.to_numeric(df[flux_col], errors="coerce")

    interp_col = find_column(df, ["was_interpolated", "interpolated"])
    if interp_col:
        part["interpolated"] = (
            df[interp_col].astype(str).str.lower().isin(["true", "1", "yes"])
        )
    else:
        part["interpolated"] = False

    part = part.dropna(subset=["time", "flux"])
    part = part[part["flux"] > 0]
    flux_parts.append(part)

if not flux_parts:
    raise RuntimeError("No clean GOES flux files were loaded.")

flux = pd.concat(flux_parts, ignore_index=True)
flux = flux.sort_values("time").drop_duplicates("time", keep="last")
flux = flux.reset_index(drop=True)

# Recovery table event times
rec_id_col = find_column(recovery, ["flare_id", "event_id", "id"])
rec_start_col = find_column(recovery, ["start_time_utc", "start_time"])
rec_end_col = find_column(recovery, ["end_time_utc", "end_time"])
rec_next_col = find_column(recovery, ["next_mx_start_utc", "next_event_start_utc"])

if not all([rec_id_col, rec_start_col, rec_end_col, rec_next_col]):
    raise ValueError(f"Recovery CSV columns not recognized: {list(recovery.columns)}")

recovery[rec_id_col] = recovery[rec_id_col].astype(str).str.strip()
recovery["_start"] = parse_time(recovery[rec_start_col])
recovery["_end"] = parse_time(recovery[rec_end_col])
recovery["_next"] = parse_time(recovery[rec_next_col])

event_lookup = events.set_index(event_id_col)

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)

for ax, target_id in zip(axes, TARGET_IDS):
    row = recovery[recovery[rec_id_col] == target_id]
    if row.empty:
        print(f"\nCould not find recovery row for {target_id}")
        continue

    row = row.iloc[0]
    start = row["_start"]
    end = row["_end"]
    next_start = row["_next"]

    if pd.isna(start) or pd.isna(end) or pd.isna(next_start):
        print(f"\nMissing start/end/next time for {target_id}")
        continue

    window_start = start - pd.Timedelta(minutes=WINDOW_BEFORE_MIN)
    window_end = next_start + pd.Timedelta(minutes=WINDOW_AFTER_NEXT_MIN)

    segment = flux[
        (flux["time"] >= window_start) &
        (flux["time"] <= window_end)
    ].copy()

    # Do not use interpolated values for this visual inspection
    segment = segment[~segment["interpolated"]]

    event_info = event_lookup.loc[target_id] if target_id in event_lookup.index else None
    background = np.nan
    if event_info is not None and background_col:
        background = pd.to_numeric(event_info[background_col], errors="coerce")

    threshold = (
        background * BACKGROUND_MULTIPLIER
        if pd.notna(background) and background > 0
        else np.nan
    )

    ax.plot(segment["time"], segment["flux"], marker=".", markersize=3,
            linewidth=1.2, label="GOES-18 XRS-B flux")

    if pd.notna(background):
        ax.axhline(background, linestyle="--", linewidth=1.2,
                   label=f"Catalogue background ({background:.2e})")
    if pd.notna(threshold):
        ax.axhline(threshold, linestyle=":", linewidth=1.5,
                   label=f"{BACKGROUND_MULTIPLIER} × background")

    ax.axvline(start, color="black", linestyle="--", linewidth=1.2,
               label="First flare start")
    ax.axvline(end, color="gray", linestyle="--", linewidth=1.2,
               label="First flare end")
    ax.axvline(next_start, color="red", linestyle="-", linewidth=1.6,
               label="Next M/X start")

    ax.axvspan(start, end, alpha=0.12)
    ax.set_yscale("log")
    ax.set_ylabel("XRS-B flux (W/m²)")
    ax.set_title(f"{target_id} | first flare → next M/X")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # Print numeric summary of the last 10 minutes before next flare
    pre_next = segment[
        (segment["time"] >= next_start - pd.Timedelta(minutes=10)) &
        (segment["time"] < next_start)
    ].copy()

    print("\n" + "=" * 65)
    print(f"CASE: {target_id}")
    print(f"First flare start : {start}")
    print(f"First flare end   : {end}")
    print(f"Next M/X start    : {next_start}")
    print(f"Catalogue bg      : {background}")
    print(f"1.5x bg threshold : {threshold}")
    print(f"Valid points in last 10 min before next flare: {len(pre_next)}")

    if len(pre_next):
        print(f"Last-10-min flux min : {pre_next['flux'].min():.3e}")
        print(f"Last-10-min flux max : {pre_next['flux'].max():.3e}")
        print(f"Last-10-min flux med : {pre_next['flux'].median():.3e}")

        first_value = pre_next.iloc[0]["flux"]
        last_value = pre_next.iloc[-1]["flux"]
        if first_value > 0:
            change_pct = (last_value / first_value - 1) * 100
            print(f"First-to-last change : {change_pct:+.1f}%")

        # Simple linear trend on log10 flux
        x = (pre_next["time"] - pre_next["time"].iloc[0]).dt.total_seconds() / 60
        y = np.log10(pre_next["flux"].to_numpy())
        if len(pre_next) >= 3 and np.ptp(x) > 0:
            slope = np.polyfit(x, y, 1)[0]
            print(f"Log10 flux slope     : {slope:+.5f} per minute")
            print("Positive slope = rising flux; negative = declining flux.")
    else:
        print("Not enough valid non-interpolated flux points in final 10 min.")

axes[-1].set_xlabel("UTC time")
fig.suptitle("Solaris AI — Recovery vs next M/X flare inspection", fontsize=15)
fig.tight_layout()

out = PROJECT / "results/recovery_next_mx_case_inspection.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=160, bbox_inches="tight")
print(f"\nChart saved to: {out}")
