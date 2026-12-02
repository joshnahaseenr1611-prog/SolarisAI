from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent

FEATURE_FILE = P / "data/processed/goes18_oct_nov_2025_features.csv"
EVENT_FILE = P / "data/processed/goes18_mx_events_oct_nov_2025.csv"

FLUX_FILES = [
    P / "data/processed/goes18_xrsb_october2025_clean.csv",
    P / "data/processed/goes18_xrsb_november2025_clean.csv",
]

OUTPUT_FILE = P / "data/processed/goes18_recovery_aware_forecast_dataset.csv"
REPORT_FILE = P / "results/goes18_forecast_horizon_summary.csv"

HORIZONS = {
    "target_mx_30m": 30,
    "target_mx_60m": 60,
    "target_mx_120m": 120,
    "target_mx_180m": 180,
}

RECOVERY_MULTIPLIER = 1.5
RECOVERY_SAMPLES = 10

def parse_utc(series):
    return pd.to_datetime(series, utc=True, errors="coerce")

print("Loading existing feature dataset...")
df = pd.read_csv(FEATURE_FILE)
df["observation_time_utc"] = parse_utc(df["observation_time_utc"])
df = df.dropna(subset=["observation_time_utc"])
df = df.sort_values("observation_time_utc").drop_duplicates(
    "observation_time_utc"
).reset_index(drop=True)

# Old label is intentionally excluded. New labels are generated below.
if "label" in df.columns:
    df = df.drop(columns=["label"])

print("Loading GOES-18 M/X event catalogue...")
events = pd.read_csv(EVENT_FILE)
events["start_time"] = parse_utc(events["start_time"])
events["end_time"] = parse_utc(events["end_time"])

events = events.dropna(subset=["start_time"]).copy()
events = events.sort_values("start_time").reset_index(drop=True)

# Future M/X labels: event start strictly after observation time,
# and at or before the selected forecast horizon.
event_start_ns = events["start_time"].astype("int64").to_numpy()
observation_ns = df["observation_time_utc"].astype("int64").to_numpy()

for target_name, horizon_minutes in HORIZONS.items():
    future_limit_ns = (
        observation_ns
        + pd.Timedelta(minutes=horizon_minutes).value
    )

    first_future_event = np.searchsorted(
        event_start_ns, observation_ns, side="right"
    )
    last_event_in_horizon = np.searchsorted(
        event_start_ns, future_limit_ns, side="right"
    )

    df[target_name] = (
        last_event_in_horizon > first_future_event
    ).astype("int8")

print("Loading clean XRS-B measurements...")
flux_parts = []

for path in FLUX_FILES:
    if not path.exists():
        raise FileNotFoundError(f"Missing flux file: {path}")

    part = pd.read_csv(path)
    part["observation_time_utc"] = parse_utc(
        part["observation_time_utc"]
    )
    part["xrsb_flux"] = pd.to_numeric(
        part["xrsb_flux"], errors="coerce"
    )

    part = part.dropna(
        subset=["observation_time_utc", "xrsb_flux"]
    )
    part = part[part["xrsb_flux"] > 0]

    flux_parts.append(
        part[
            [
                "observation_time_utc",
                "xrsb_flux",
                "was_interpolated",
            ]
        ]
    )

flux = pd.concat(flux_parts, ignore_index=True)
flux = flux.sort_values("observation_time_utc")
flux = flux.drop_duplicates("observation_time_utc", keep="last")

# Only actual, non-interpolated measurements are used for
# recovery confirmation.
actual_flux = flux[
    ~flux["was_interpolated"].astype(bool)
].copy()

actual_flux = actual_flux.set_index(
    "observation_time_utc"
)["xrsb_flux"].sort_index()

# Align actual flux measurements to existing feature timestamps.
df = df.set_index("observation_time_utc").sort_index()
df["actual_xrsb_flux"] = actual_flux.reindex(df.index)

# Past-only recovery context from the most recent flare whose
# catalogue end time is already at or before this observation.
completed = events.dropna(
    subset=["end_time", "background_irrad"]
).copy()

completed = completed[
    (completed["background_irrad"] > 0)
].sort_values("end_time")

end_ns = completed["end_time"].astype("int64").to_numpy()
background_values = completed["background_irrad"].to_numpy()

time_ns = df.index.astype("int64").to_numpy()
previous_event_idx = np.searchsorted(
    end_ns, time_ns, side="right"
) - 1

has_previous_event = previous_event_idx >= 0

df["minutes_since_last_mx_end"] = np.nan
df["previous_mx_background"] = np.nan
df["residual_flux_background_ratio"] = np.nan
df["below_recovery_threshold"] = np.nan
df["recovery_confirmed_10_samples"] = np.nan

if has_previous_event.any():
    selected_idx = previous_event_idx[has_previous_event]

    selected_end_ns = end_ns[selected_idx]
    selected_bg = background_values[selected_idx]

    df.loc[
        has_previous_event, "minutes_since_last_mx_end"
    ] = (
        time_ns[has_previous_event] - selected_end_ns
    ) / 60_000_000_000

    df.loc[
        has_previous_event, "previous_mx_background"
    ] = selected_bg

    ratio = (
        df["actual_xrsb_flux"].to_numpy()[has_previous_event]
        / selected_bg
    )

    df.loc[
        has_previous_event, "residual_flux_background_ratio"
    ] = ratio

    df.loc[
        has_previous_event, "below_recovery_threshold"
    ] = (
        ratio <= RECOVERY_MULTIPLIER
    ).astype("float64")

    # Build a past-only recovery confirmation feature.
    # For each completed event, inspect only timestamps from its
    # end time up to (but not including) the next event end.
    df["recovery_confirmed_10_samples"] = np.nan

    end_times = completed["end_time"].reset_index(drop=True)
    backgrounds = completed["background_irrad"].to_numpy()

    for i, event_end in enumerate(end_times):
        segment_start = event_end

        if i + 1 < len(end_times):
            segment_end = end_times.iloc[i + 1]
        else:
            segment_end = df.index.max() + pd.Timedelta(minutes=1)

        segment_mask = (
            (df.index >= segment_start)
            & (df.index < segment_end)
        )

        if not segment_mask.any():
            continue

        segment_flux = df.loc[
            segment_mask, "actual_xrsb_flux"
        ]

        threshold = backgrounds[i] * RECOVERY_MULTIPLIER
        below = (segment_flux <= threshold) & segment_flux.notna()

        # Require 10 consecutive valid actual samples below threshold.
        confirmed = (
            below.astype("int8")
            .rolling(RECOVERY_SAMPLES, min_periods=RECOVERY_SAMPLES)
            .sum()
            .eq(RECOVERY_SAMPLES)
        )

        df.loc[
            segment_mask, "recovery_confirmed_10_samples"
        ] = confirmed.astype("float64").to_numpy()

# Keep timestamp as a normal column in the exported dataset.
df = df.reset_index()

# Preserve source features, recovery context, and newly generated labels.
df.to_csv(OUTPUT_FILE, index=False)

print("\nDataset saved:")
print(OUTPUT_FILE)
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nForecast horizon summary:")
summary = []

for target_name, horizon in HORIZONS.items():
    positives = int(df[target_name].sum())
    total = len(df)
    rate = positives / total if total else 0

    summary.append({
        "target": target_name,
        "horizon_minutes": horizon,
        "rows": total,
        "positive_rows": positives,
        "negative_rows": total - positives,
        "positive_rate": rate,
    })

    print(
        f"{target_name}: positives={positives:,} / {total:,} "
        f"({rate:.3%})"
    )

summary_df = pd.DataFrame(summary)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
summary_df.to_csv(REPORT_FILE, index=False)

print("\nSummary saved:")
print(REPORT_FILE)

print("\nRecovery feature missing-value counts:")
for column in [
    "minutes_since_last_mx_end",
    "residual_flux_background_ratio",
    "below_recovery_threshold",
    "recovery_confirmed_10_samples",
]:
    print(f"{column}: {df[column].isna().sum():,}")
