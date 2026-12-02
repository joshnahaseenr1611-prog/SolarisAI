import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping


UNKNOWN_STAGE = "UNKNOWN / INSUFFICIENT DATA"
QUIET_STAGE = "QUIET / BACKGROUND"
PREFLARE_STAGE = "PRE-FLARE / POSSIBLE RISE"
RISING_STAGE = "RISING PHASE"
PEAK_STAGE = "PEAK PHASE"
DECAY_STAGE = "DECAY PHASE"
RECOVERY_STAGE = "RECOVERY PHASE"
RETURNED_STAGE = "RETURNED TO BACKGROUND"

_STAGE_ORDER = (
    QUIET_STAGE,
    PREFLARE_STAGE,
    RISING_STAGE,
    PEAK_STAGE,
    DECAY_STAGE,
    RECOVERY_STAGE,
    RETURNED_STAGE,
)


@dataclass(frozen=True)
class AnalysisConfig:
    max_data_age_minutes: float = 15.0
    background_window_minutes: int = 60
    minimum_background_samples: int = 45
    event_start_multiplier: float = 1.5
    preflare_multiplier: float = 1.2
    onset_consecutive_samples: int = 3
    recovery_multiplier: float = 1.5
    recovery_consecutive_samples: int = 10
    maximum_gap_minutes: float = 5.0
    minimum_preflare_rise_fraction: float = 0.03
    peak_phase_window_minutes: int = 3
    returned_stage_minutes: int = 60
    return_projection_samples: int = 10
    return_projection_min_r_squared: float = 0.7
    maximum_return_projection_minutes: float = 360.0

    def __post_init__(self):
        if self.max_data_age_minutes <= 0:
            raise ValueError("Maximum data age must be positive.")
        if self.background_window_minutes <= 0:
            raise ValueError("Background window must be positive.")
        if self.minimum_background_samples < 2:
            raise ValueError("At least two background samples are required.")
        if self.event_start_multiplier <= 1:
            raise ValueError("Event start multiplier must exceed 1.")
        if self.recovery_multiplier <= 1:
            raise ValueError("Recovery multiplier must exceed 1.")
        if self.onset_consecutive_samples < 1:
            raise ValueError("At least one onset sample is required.")
        if self.recovery_consecutive_samples < 2:
            raise ValueError("At least two recovery samples are required.")
        if self.maximum_gap_minutes <= 0:
            raise ValueError("Maximum observation gap must be positive.")


DEFAULT_CONFIG = AnalysisConfig()
PROJECT_DIR = Path(__file__).resolve().parent
GOES_LIVE_FILE = PROJECT_DIR / "data" / "raw" / "goes_live_xrays.json"


def _parse_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def read_goes_live_flux(path: Path = GOES_LIVE_FILE) -> tuple[list[dict], str | None]:
    if not path.is_file():
        return [], "Live GOES-18 XRS-B data is unavailable."

    try:
        records = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return [], "Live GOES-18 XRS-B data could not be read."

    if not isinstance(records, list):
        return [], "Live GOES-18 XRS-B data has an invalid format."

    valid_records = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        satellite = str(record.get("satellite", "")).strip().upper()
        energy = str(record.get("energy", "")).strip().lower().replace(" ", "")
        if satellite not in {"18", "GOES-18"} or energy != "0.1-0.8nm":
            continue

        time_value = record.get("time_tag")
        flux_value = record.get("flux")
        try:
            flux = float(flux_value)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(flux) or flux <= 0:
            continue
        valid_records.append({
            "time_utc": time_value,
            "xrsb_flux": flux,
        })

    if not valid_records:
        return [], "No valid GOES-18 XRS-B measurements are available."
    return valid_records, None


def _normalize_points(records: Iterable[Mapping[str, Any]]) -> list[dict]:
    deduplicated = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        timestamp = _parse_utc(
            record.get("time_utc")
            or record.get("time_tag")
            or record.get("observation_time_utc")
        )
        raw_flux = record.get("xrsb_flux")
        if raw_flux is None:
            raw_flux = record.get("flux")
        try:
            flux = float(raw_flux)
        except (TypeError, ValueError):
            continue
        if timestamp is None or not math.isfinite(flux) or flux <= 0:
            continue
        deduplicated[timestamp] = {"time": timestamp, "flux": flux}
    return [deduplicated[key] for key in sorted(deduplicated)]


def _has_one_minute_cadence(points: list[dict], start: int, end: int) -> bool:
    return all(
        points[index]["time"] - points[index - 1]["time"] == timedelta(minutes=1)
        for index in range(start + 1, end + 1)
    )


def _background_before(
    points: list[dict], index: int, config: AnalysisConfig
) -> float | None:
    if index <= 0:
        return None
    cutoff = points[index]["time"] - timedelta(
        minutes=config.background_window_minutes
    )
    window = [
        point
        for point in points[:index]
        if cutoff <= point["time"] < points[index]["time"]
    ]
    if len(window) < config.minimum_background_samples:
        return None
    if (window[-1]["time"] - window[0]["time"]).total_seconds() < (
        config.minimum_background_samples - 1
    ) * 60:
        return None
    if any(
        (window[position]["time"] - window[position - 1]["time"]).total_seconds()
        / 60
        > config.maximum_gap_minutes
        for position in range(1, len(window))
    ):
        return None
    return median(point["flux"] for point in window)


def _trend(points: list[dict], end_index: int, sample_count: int = 6) -> tuple[float, float] | None:
    start_index = end_index - sample_count + 1
    if start_index < 0 or not _has_one_minute_cadence(points, start_index, end_index):
        return None

    first = points[start_index]["flux"]
    last = points[end_index]["flux"]
    if first <= 0:
        return None
    change_fraction = (last - first) / first
    slope = (last - first) / (sample_count - 1)
    return slope, change_fraction


def _confirmed_onset(
    points: list[dict], start_index: int, threshold: float, config: AnalysisConfig
) -> bool:
    end_index = start_index + config.onset_consecutive_samples - 1
    return (
        end_index < len(points)
        and _has_one_minute_cadence(points, start_index, end_index)
        and all(points[index]["flux"] >= threshold for index in range(start_index, end_index + 1))
    )


def _find_recovery(
    points: list[dict],
    start_index: int,
    threshold: float,
    config: AnalysisConfig,
) -> tuple[int | None, int | None, int | None]:
    samples = config.recovery_consecutive_samples
    index = start_index
    while index < len(points):
        if points[index]["flux"] > threshold:
            index += 1
            continue

        run_start = index
        while (
            index + 1 < len(points)
            and points[index + 1]["flux"] <= threshold
            and points[index + 1]["time"] - points[index]["time"] == timedelta(minutes=1)
        ):
            index += 1

        run_length = index - run_start + 1
        if run_length >= samples:
            return run_start, run_start + samples - 1, run_start
        if index == len(points) - 1:
            return None, None, run_start
        index += 1

    return None, None, None


def _find_decline_start(
    points: list[dict], peak_index: int, end_index: int
) -> int | None:
    peak_flux = points[peak_index]["flux"]
    for index in range(peak_index + 1, end_index):
        if (
            points[index]["flux"] < peak_flux
            and points[index + 1]["flux"] < points[index]["flux"]
            and points[index + 1]["time"] - points[index]["time"] == timedelta(minutes=1)
        ):
            return index
    return None


def _linear_log_projection(
    points: list[dict],
    latest_index: int,
    threshold: float,
    config: AnalysisConfig,
) -> tuple[datetime | None, str]:
    count = config.return_projection_samples
    start_index = latest_index - count + 1
    if threshold <= 0 or start_index < 0:
        return None, "Insufficient recent observations for a return-time projection."
    if not _has_one_minute_cadence(points, start_index, latest_index):
        return None, "Recent observations are not consecutive one-minute samples."

    window = points[start_index:latest_index + 1]
    log_values = [math.log10(point["flux"]) for point in window]
    x_values = list(range(len(log_values)))
    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(log_values) / len(log_values)
    denominator = sum((x - x_mean) ** 2 for x in x_values)
    if denominator == 0:
        return None, "Recent flux trend cannot support a projection."

    slope = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(x_values, log_values)
    ) / denominator
    if slope >= 0:
        return None, "Recent log-flux trend is not declining."

    intercept = y_mean - slope * x_mean
    residual_sum = sum(
        (y - (intercept + slope * x)) ** 2
        for x, y in zip(x_values, log_values)
    )
    total_sum = sum((y - y_mean) ** 2 for y in log_values)
    if total_sum == 0:
        return None, "Recent flux trend is too flat to project."
    r_squared = 1 - residual_sum / total_sum
    if r_squared < config.return_projection_min_r_squared:
        return None, "Recent log-flux trend is not stable enough to project."

    current_flux = points[latest_index]["flux"]
    if current_flux <= threshold:
        return None, "Flux is already at or below the recovery threshold."
    minutes_remaining = (math.log10(threshold) - math.log10(current_flux)) / slope
    if not 0 < minutes_remaining <= config.maximum_return_projection_minutes:
        return None, "Projected return falls outside the configured estimate window."

    estimated_time = points[latest_index]["time"] + timedelta(minutes=minutes_remaining)
    return estimated_time, (
        "Experimental log-linear projection from the last "
        f"{count} one-minute measurements (R²={r_squared:.2f}); not validated."
    )


def _estimated_goes_class(peak_flux: float) -> str | None:
    class_thresholds = (
        (1e-4, "X"),
        (1e-5, "M"),
        (1e-6, "C"),
        (1e-7, "B"),
        (1e-8, "A"),
    )
    for threshold, class_name in class_thresholds:
        if peak_flux >= threshold:
            return f"{class_name}{peak_flux / threshold:.1f}"
    return None


def _detect_events(points: list[dict], config: AnalysisConfig) -> list[dict]:
    events = []
    index = config.minimum_background_samples

    while index + config.onset_consecutive_samples <= len(points):
        background = _background_before(points, index, config)
        if background is None:
            index += 1
            continue

        threshold = background * config.event_start_multiplier
        if not _confirmed_onset(points, index, threshold, config):
            index += 1
            continue

        search_from = index + config.onset_consecutive_samples
        recovery_index, confirmed_index, first_below_index = _find_recovery(
            points,
            search_from,
            background * config.recovery_multiplier,
            config,
        )
        event_end_index = recovery_index if recovery_index is not None else len(points) - 1
        peak_index = max(
            range(index, event_end_index + 1),
            key=lambda position: points[position]["flux"],
        )
        decline_index = _find_decline_start(points, peak_index, event_end_index)
        event = {
            "start_index": index,
            "peak_index": peak_index,
            "decline_index": decline_index,
            "recovery_index": recovery_index,
            "recovery_confirmed_index": confirmed_index,
            "first_below_index": first_below_index,
            "end_index": event_end_index,
            "background_flux": background,
            "recovery_threshold_flux": background * config.recovery_multiplier,
            "recovered": recovery_index is not None,
        }
        events.append(event)

        if confirmed_index is None:
            break
        index = confirmed_index + 1

    return events


def _event_payload(points: list[dict], event: dict, config: AnalysisConfig) -> dict:
    start_index = event["start_index"]
    peak_index = event["peak_index"]
    decline_index = event["decline_index"]
    recovery_index = event["recovery_index"]
    confirmed_index = event["recovery_confirmed_index"]
    peak_flux = points[peak_index]["flux"]

    if event["recovered"]:
        status = "RECOVERED"
        actual_duration = (
            (points[confirmed_index]["time"] - points[decline_index]["time"]).total_seconds() / 60
            if decline_index is not None
            else None
        )
        duration_so_far = None
    else:
        status = "RIGHT-CENSORED / INCOMPLETE"
        actual_duration = None
        duration_so_far = (
            (points[-1]["time"] - points[decline_index]["time"]).total_seconds() / 60
            if decline_index is not None
            else None
        )

    projection_time = None
    projection_reason = "Return time is not projected before a post-peak decline is observed."
    if not event["recovered"] and decline_index is not None:
        projection_time, projection_reason = _linear_log_projection(
            points,
            len(points) - 1,
            event["recovery_threshold_flux"],
            config,
        )

    start_time = points[start_index]["time"]
    peak_time = points[peak_index]["time"]
    return {
        "event_id": f"GOES18-{start_time.strftime('%Y%m%dT%H%M%SZ')}",
        "start_time_utc": _iso_utc(start_time),
        "peak_time_utc": _iso_utc(peak_time),
        "peak_flux": peak_flux,
        "estimated_goes_class": _estimated_goes_class(peak_flux),
        "background_flux": event["background_flux"],
        "recovery_threshold_flux": event["recovery_threshold_flux"],
        "recovery_start_time_utc": (
            _iso_utc(points[decline_index]["time"])
            if decline_index is not None
            else None
        ),
        "recovery_threshold_crossing_time_utc": (
            _iso_utc(points[recovery_index]["time"])
            if recovery_index is not None
            else None
        ),
        "recovery_confirmed_at_utc": (
            _iso_utc(points[confirmed_index]["time"])
            if confirmed_index is not None
            else None
        ),
        "recovery_status": status,
        "recovery_duration_so_far_minutes": duration_so_far,
        "observed_recovery_duration_minutes": actual_duration,
        "estimated_return_to_background_time_utc": _iso_utc(projection_time),
        "estimated_return_reason": projection_reason,
        "right_censored": not event["recovered"],
        "stage": RETURNED_STAGE if event["recovered"] else UNKNOWN_STAGE,
    }


def _make_stage_timeline(
    points: list[dict], events: list[dict], config: AnalysisConfig
) -> list[dict]:
    stages = [QUIET_STAGE] * len(points)
    for event in events:
        start = event["start_index"]
        peak = event["peak_index"]
        end = event["end_index"]
        decline = event["decline_index"]
        crossing = event["recovery_index"]
        confirmed = event["recovery_confirmed_index"]

        for index in range(start, peak):
            stages[index] = RISING_STAGE
        stages[peak] = PEAK_STAGE

        decay_start = decline if decline is not None else peak + 1
        decay_end = crossing if crossing is not None else end + 1
        for index in range(decay_start, min(decay_end, len(points))):
            if index > peak:
                stages[index] = DECAY_STAGE

        below_start = event["first_below_index"]
        if below_start is not None:
            below_end = confirmed if confirmed is not None else end + 1
            for index in range(below_start, min(below_end, len(points))):
                stages[index] = RECOVERY_STAGE

        if confirmed is not None:
            return_end_time = points[confirmed]["time"] + timedelta(
                minutes=config.returned_stage_minutes
            )
            for index in range(confirmed, len(points)):
                if points[index]["time"] > return_end_time:
                    break
                stages[index] = RETURNED_STAGE

    return [
        {"time_utc": _iso_utc(point["time"]), "stage": stage}
        for point, stage in zip(points, stages)
    ]


def _background_for_series(
    points: list[dict], events: list[dict], config: AnalysisConfig
) -> list[float | None]:
    backgrounds = [_background_before(points, index, config) for index in range(len(points))]
    for event in events:
        start = event["start_index"]
        end = event["recovery_confirmed_index"]
        if end is None:
            end = event["end_index"]
        for index in range(start, end + 1):
            backgrounds[index] = event["background_flux"]
    return backgrounds


def _advisory_for_stage(stage: str, data_status: str) -> tuple[str, str]:
    if data_status == "STALE":
        return "STALE_DATA", "GOES-18 measurements are stale; do not use a current phase estimate."
    if data_status in {"DATA_UNAVAILABLE", "INSUFFICIENT_DATA"}:
        return "DATA_UNAVAILABLE", "Current phase is unavailable because valid, sufficient GOES-18 data is not available."

    advisories = {
        QUIET_STAGE: (
            "NORMAL_MONITORING",
            "No flux excursion meeting the experimental event criterion is currently detected.",
        ),
        PREFLARE_STAGE: (
            "ENHANCED_MONITORING",
            "A rising XRS-B trend is near the experimental event threshold; review official space-weather sources.",
        ),
        RISING_STAGE: (
            "FLARE_RISING",
            "An experimental XRS-B flux excursion is rising; this is not an official flare-stage classification.",
        ),
        PEAK_STAGE: (
            "FLARE_PEAK",
            "A recent XRS-B flux maximum is being estimated from measurements; this is not an official classification.",
        ),
        DECAY_STAGE: (
            "FLARE_DECAY",
            "XRS-B flux is declining after a detected maximum; continue to treat this as experimental.",
        ),
        RECOVERY_STAGE: (
            "RECOVERY_IN_PROGRESS",
            "Flux is below the experimental recovery threshold but has not met the sustained confirmation criterion.",
        ),
        RETURNED_STAGE: (
            "RECOVERED",
            "The XRS-B flux met the experimental return-to-background criterion; no satellite action is taken.",
        ),
    }
    return advisories.get(
        stage,
        ("DATA_UNAVAILABLE", "A current experimental phase estimate is unavailable."),
    )


def _unknown_analysis(
    message: str,
    data_status: str = "DATA_UNAVAILABLE",
    data_age_minutes: float | None = None,
) -> dict:
    advisory_category, advisory_explanation = _advisory_for_stage(
        UNKNOWN_STAGE, data_status
    )
    return {
        "available": False,
        "data_status": data_status,
        "stale": data_status == "STALE",
        "error": message,
        "data_age_minutes": data_age_minutes,
        "current_time_utc": None,
        "current_flux": None,
        "background_flux": None,
        "recovery_threshold_flux": None,
        "current_stage": UNKNOWN_STAGE,
        "stage_reason": message,
        "advisory_category": advisory_category,
        "advisory_explanation": advisory_explanation,
        "recovery_status": "RECOVERY TIME UNAVAILABLE",
        "recovery_start_time_utc": None,
        "recovery_duration_so_far_minutes": None,
        "observed_recovery_duration_minutes": None,
        "estimated_return_to_background_time_utc": None,
        "estimated_return_reason": message,
        "current_event": None,
        "latest_event": None,
        "events": [],
        "series": [],
        "criteria": recovery_criteria(DEFAULT_CONFIG),
    }


def recovery_criteria(config: AnalysisConfig = DEFAULT_CONFIG) -> dict:
    return {
        "background_window_minutes": config.background_window_minutes,
        "minimum_background_samples": config.minimum_background_samples,
        "event_start_multiplier": config.event_start_multiplier,
        "onset_consecutive_samples": config.onset_consecutive_samples,
        "recovery_multiplier": config.recovery_multiplier,
        "recovery_consecutive_samples": config.recovery_consecutive_samples,
        "maximum_gap_minutes": config.maximum_gap_minutes,
        "definition": (
            f"Background is the median of the preceding "
            f"{config.background_window_minutes}-minute window with at least "
            f"{config.minimum_background_samples} measurements and no gap over "
            f"{config.maximum_gap_minutes:g} minutes. An experimental event "
            f"starts after {config.onset_consecutive_samples} consecutive "
            f"one-minute measurements at or above "
            f"{config.event_start_multiplier:g}x that background. Recovery is "
            f"confirmed by {config.recovery_consecutive_samples} consecutive "
            f"one-minute measurements at or below "
            f"{config.recovery_multiplier:g}x background; confirmations never "
            "span a data gap."
        ),
        "stage_heuristics": (
            f"Pre-flare requires flux at least {config.preflare_multiplier:g}x "
            f"background and a {config.minimum_preflare_rise_fraction:.0%} rise "
            "over the latest five one-minute intervals. Event onset requires "
            f"{config.onset_consecutive_samples} samples at or above "
            f"{config.event_start_multiplier:g}x background. Peak is estimated "
            f"within {config.peak_phase_window_minutes} minutes of the measured "
            "maximum or from a stable three-sample plateau within 3% of that "
            "maximum. Decay requires two consecutive lower samples. Recovery "
            "requires the sustained threshold criterion above; returned-to-"
            f"background is shown for {config.returned_stage_minutes} minutes "
            "after confirmation."
        ),
    }


def analyze_flux_records(
    records: Iterable[Mapping[str, Any]],
    now_utc: datetime | None = None,
    config: AnalysisConfig = DEFAULT_CONFIG,
) -> dict:
    points = _normalize_points(records)
    if not points:
        return _unknown_analysis("No valid GOES-18 XRS-B measurements are available.")

    now = _parse_utc(now_utc or datetime.now(timezone.utc))
    latest_time = points[-1]["time"]
    age_minutes = (now - latest_time).total_seconds() / 60
    if age_minutes < -2:
        return _unknown_analysis(
            "The latest GOES-18 timestamp is unexpectedly in the future.",
            data_age_minutes=round(age_minutes, 1),
        )
    age_minutes = max(0.0, age_minutes)

    if len(points) <= config.minimum_background_samples:
        return _unknown_analysis(
            "Insufficient observations to estimate a rolling background.",
            data_status="INSUFFICIENT_DATA",
            data_age_minutes=round(age_minutes, 1),
        )

    events_internal = _detect_events(points, config)
    event_payloads = [
        _event_payload(points, event, config)
        for event in events_internal
    ]
    timeline = _make_stage_timeline(points, events_internal, config)
    current_background = _background_before(points, len(points) - 1, config)

    active_event = (
        events_internal[-1]
        if events_internal and not events_internal[-1]["recovered"]
        else None
    )
    latest_event_internal = events_internal[-1] if events_internal else None
    latest_event = event_payloads[-1] if event_payloads else None

    if active_event is not None:
        background = active_event["background_flux"]
        threshold = active_event["recovery_threshold_flux"]
    else:
        background = current_background
        threshold = (
            current_background * config.recovery_multiplier
            if current_background is not None
            else None
        )

    data_status = (
        "STALE"
        if age_minutes > config.max_data_age_minutes
        else "FRESH"
    )
    current_stage = UNKNOWN_STAGE
    stage_reason = "Current phase is unavailable."
    current_event = event_payloads[-1] if active_event is not None else None
    recovery_status = "NO ACTIVE FLARE DETECTED"

    if data_status == "STALE":
        stage_reason = "GOES-18 measurements are stale; no current phase is assigned."
        if current_event is not None:
            recovery_status = "STALE DATA - LAST EVENT INCOMPLETE"
        elif latest_event is not None and latest_event["recovery_status"] == "RECOVERED":
            recovery_status = "STALE DATA - LAST OBSERVED EVENT RECOVERED"
        else:
            recovery_status = "STALE DATA - CURRENT RECOVERY UNKNOWN"
    elif current_background is None:
        data_status = "INSUFFICIENT_DATA"
        stage_reason = (
            f"At least {config.minimum_background_samples} valid measurements "
            f"across the preceding {config.background_window_minutes} minutes "
            "are required for a reliable background estimate."
        )
        recovery_status = "RECOVERY TIME UNAVAILABLE"
    elif active_event is not None:
        latest_index = len(points) - 1
        peak_index = active_event["peak_index"]
        peak_flux = points[peak_index]["flux"]
        current_flux = points[-1]["flux"]
        plateau_start = max(0, latest_index - 2)
        plateau_confirmed = (
            latest_index - plateau_start == 2
            and _has_one_minute_cadence(points, plateau_start, latest_index)
            and max(points[index]["flux"] for index in range(plateau_start, latest_index + 1))
            - min(points[index]["flux"] for index in range(plateau_start, latest_index + 1))
            <= peak_flux * 0.03
            and current_flux >= peak_flux * 0.95
        )
        if current_flux <= active_event["recovery_threshold_flux"]:
            current_stage = RECOVERY_STAGE
            stage_reason = (
                f"Flux is at or below {config.recovery_multiplier:g}x the "
                "estimated background, but "
                f"{config.recovery_consecutive_samples} consecutive one-minute "
                "samples are not yet confirmed."
            )
        elif (
            (
                latest_index - peak_index <= config.peak_phase_window_minutes
                and latest_index > peak_index
                and current_flux >= peak_flux * 0.95
            )
            or plateau_confirmed
        ):
            current_stage = PEAK_STAGE
            stage_reason = (
                "The measured maximum is recent or the last three one-minute "
                "samples form a stable plateau within 3% of that maximum."
            )
        elif active_event["decline_index"] is not None:
            current_stage = DECAY_STAGE
            stage_reason = (
                "Two consecutive lower one-minute measurements confirm a "
                "post-peak decline."
            )
        else:
            current_stage = RISING_STAGE
            stage_reason = (
                f"{config.onset_consecutive_samples} consecutive one-minute "
                f"measurements exceeded {config.event_start_multiplier:g}x the "
                "pre-event background; a return threshold has not been confirmed."
            )

        recovery_status = (
            "RECOVERY IN PROGRESS"
            if active_event["decline_index"] is not None
            else "NOT STARTED"
        )
    elif latest_event_internal is not None and latest_event_internal["recovered"]:
        confirmed_time = points[
            latest_event_internal["recovery_confirmed_index"]
        ]["time"]
        minutes_since_confirmation = (
            latest_time - confirmed_time
        ).total_seconds() / 60
        if minutes_since_confirmation <= config.returned_stage_minutes:
            current_stage = RETURNED_STAGE
            stage_reason = (
                "The latest event met the sustained return-to-background criterion "
                "within the configured recent-event window."
            )
            recovery_status = "RECOVERED"
        else:
            current_stage = QUIET_STAGE
            stage_reason = (
                "No current flux excursion is detected; the latest confirmed "
                "recovery is outside the recent-event display window."
            )
    else:
        ratio = points[-1]["flux"] / current_background
        trend = _trend(points, len(points) - 1)
        if (
            ratio >= config.preflare_multiplier
            and trend is not None
            and trend[1] >= config.minimum_preflare_rise_fraction
        ):
            current_stage = PREFLARE_STAGE
            stage_reason = (
                f"Flux is at least {config.preflare_multiplier:g}x the preceding "
                "background and has risen at least "
                f"{config.minimum_preflare_rise_fraction:.0%} over the latest "
                "five one-minute intervals."
            )
        else:
            current_stage = QUIET_STAGE
            stage_reason = (
                "No flux excursion meeting the confirmed experimental event "
                "criterion is currently detected."
            )

    advisory_category, advisory_explanation = _advisory_for_stage(
        current_stage, data_status
    )
    if data_status == "INSUFFICIENT_DATA":
        current_stage = UNKNOWN_STAGE
        advisory_category, advisory_explanation = _advisory_for_stage(
            current_stage, data_status
        )
    elif data_status == "STALE":
        current_stage = UNKNOWN_STAGE
        advisory_category, advisory_explanation = _advisory_for_stage(
            current_stage, data_status
        )

    current_flux = points[-1]["flux"]
    background_series = _background_for_series(points, events_internal, config)
    series = []
    for index, (point, item) in enumerate(zip(points, timeline)):
        series_background = background_series[index]
        series.append({
            "time_utc": item["time_utc"],
            "xrsb_flux": point["flux"],
            "stage": item["stage"],
            "background_flux": series_background,
            "recovery_threshold_flux": (
                series_background * config.recovery_multiplier
                if series_background is not None
                else None
            ),
        })
    latest_event_output = latest_event
    if latest_event_output is not None and active_event is not None:
        latest_event_output["stage"] = current_stage

    current_recovery_duration = (
        current_event["recovery_duration_so_far_minutes"]
        if current_event is not None
        else None
    )
    recovery_event = current_event or latest_event
    projection_time = (
        current_event["estimated_return_to_background_time_utc"]
        if current_event is not None
        else None
    )
    projection_reason = (
        current_event["estimated_return_reason"]
        if current_event is not None
        else "No active post-peak decay is available to project."
    )

    return {
        "available": True,
        "data_status": data_status,
        "stale": data_status == "STALE",
        "error": None,
        "data_age_minutes": round(age_minutes, 1),
        "current_time_utc": _iso_utc(latest_time),
        "current_flux": current_flux,
        "background_flux": background,
        "recovery_threshold_flux": threshold,
        "current_stage": current_stage,
        "stage_reason": stage_reason,
        "advisory_category": advisory_category,
        "advisory_explanation": advisory_explanation,
        "recovery_status": recovery_status,
        "recovery_start_time_utc": (
            recovery_event["recovery_start_time_utc"]
            if recovery_event is not None
            else None
        ),
        "recovery_duration_so_far_minutes": current_recovery_duration,
        "observed_recovery_duration_minutes": (
            latest_event["observed_recovery_duration_minutes"]
            if latest_event is not None and latest_event["recovery_status"] == "RECOVERED"
            else None
        ),
        "estimated_return_to_background_time_utc": projection_time,
        "estimated_return_reason": projection_reason,
        "current_event": current_event,
        "latest_event": latest_event_output,
        "events": list(reversed(event_payloads[-100:])),
        "series": series,
        "criteria": recovery_criteria(config),
    }


def analyze_goes_live_file(
    path: Path = GOES_LIVE_FILE,
    now_utc: datetime | None = None,
    config: AnalysisConfig = DEFAULT_CONFIG,
) -> dict:
    records, error = read_goes_live_flux(path)
    if error is not None:
        return _unknown_analysis(error)
    return analyze_flux_records(records, now_utc=now_utc, config=config)
