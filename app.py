from flask import Flask, jsonify, send_from_directory
from pathlib import Path
from datetime import datetime, timezone
import csv
import math
import subprocess
import sys

from flare_analysis import GOES_LIVE_FILE, analyze_goes_live_file

app = Flask(__name__, static_folder="frontend")

PROJECT_DIR = Path(__file__).parent
CSV_FILE = PROJECT_DIR / "results" / "live_predictions_goes18.csv"
RESEARCH_DIR = PROJECT_DIR / "results" / "recovery_forecast_experiment"
RESEARCH_FILES = {
    "false_predictions": "false_prediction_summary.csv",
    "false_alarm_comparison": "false_alarm_model_comparison.csv",
    "eventwise_comparison": "false_alarm_eventwise_comparison.csv",
    "satellite_simulation": "satellite_precaution_simulation.csv",
    "noaa_classification": "noaa_alert_classification.csv",
    "satellite_advisory": "satellite_precaution_advisory_v2.csv",
}

# Data older than 15 minutes is considered stale
MAX_DATA_AGE_MINUTES = 15


def parse_research_value(column, value):
    if value is None:
        return None

    text = value.strip()
    if not text:
        return None

    if column in {"product_id", "issue_datetime_utc"}:
        return text

    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False

    try:
        number = float(text)
    except ValueError:
        return text

    if not math.isfinite(number):
        return None
    if number.is_integer():
        return int(number)
    return number


def read_research_csv(filename):
    file_path = RESEARCH_DIR / filename
    if not file_path.is_file():
        return {
            "available": False,
            "rows": [],
            "row_count": 0,
            "error": "Research dataset file is missing.",
        }

    try:
        with file_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not any(
                field and field.strip() for field in reader.fieldnames
            ):
                return {
                    "available": False,
                    "rows": [],
                    "row_count": 0,
                    "error": "Research dataset is empty or has no header.",
                }

            rows = []
            for raw_row in reader:
                row = {}
                for column, value in raw_row.items():
                    if column is None:
                        continue
                    normalized_column = column.strip()
                    if normalized_column:
                        row[normalized_column] = parse_research_value(
                            normalized_column, value
                        )
                if any(value is not None for value in row.values()):
                    rows.append(row)

    except (OSError, UnicodeError, csv.Error):
        return {
            "available": False,
            "rows": [],
            "row_count": 0,
            "error": "Research dataset could not be read or parsed.",
        }

    if not rows:
        return {
            "available": False,
            "rows": [],
            "row_count": 0,
            "error": "Research dataset contains no records.",
        }

    return {"available": True, "rows": rows, "row_count": len(rows)}


def read_research_report():
    report_path = RESEARCH_DIR / "false_prediction_analysis_report.txt"
    if not report_path.is_file():
        return {"available": False, "error": "Research report file is missing."}

    try:
        report = report_path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return {
            "available": False,
            "error": "Research report could not be read.",
        }

    if not report:
        return {"available": False, "error": "Research report is empty."}
    return {"available": True, "text": report}


def read_predictions():
    if not CSV_FILE.exists():
        return []

    rows = []

    with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                observation_time = datetime.fromisoformat(
                    row["observation_time_utc"].replace("Z", "+00:00")
                )

                if observation_time.tzinfo is None:
                    observation_time = observation_time.replace(
                        tzinfo=timezone.utc
                    )

                rows.append({
                    "observation_time_utc": observation_time.isoformat(),
                    "latest_raw_time_utc": row["latest_raw_time_utc"],
                    "satellite": row["satellite"],
                    "model": row["model"],
                    "xrsb_flux": float(row["xrsb_flux"]),
                    "flare_probability": float(row["flare_probability"]),
                    "threshold": float(row["threshold"]),
                    "prediction": int(row["prediction"])
                })

            except (ValueError, KeyError, TypeError):
                continue

    # Sort by observation time
    rows.sort(key=lambda item: item["observation_time_utc"])

    # Remove duplicate observation timestamps
    unique_rows = {}

    for row in rows:
        unique_rows[row["observation_time_utc"]] = row

    return list(unique_rows.values())


@app.route("/")
def dashboard():
    return send_from_directory("frontend", "index.html")


@app.route("/api/research")
def research_data():
    datasets = {
        name: read_research_csv(filename)
        for name, filename in RESEARCH_FILES.items()
    }
    report = read_research_report()
    available_count = sum(
        1 for dataset in datasets.values() if dataset["available"]
    ) + int(report["available"])

    return jsonify({
        "available": available_count > 0,
        "status": {
            "available_files": available_count,
            "total_files": len(RESEARCH_FILES) + 1,
        },
        "datasets": datasets,
        "report": report,
    })


@app.route("/api/research/<dataset_name>")
def research_dataset(dataset_name):
    filename = RESEARCH_FILES.get(dataset_name)
    if filename is None:
        return jsonify({
            "available": False,
            "error": "Unknown research dataset.",
        }), 404

    dataset = read_research_csv(filename)
    return jsonify(dataset), (200 if dataset["available"] else 503)


@app.route("/api/flare-stage")
def flare_stage():
    analysis = analyze_goes_live_file(GOES_LIVE_FILE)
    response = {
        "available": analysis["available"],
        "data_status": analysis["data_status"],
        "stale": analysis["stale"],
        "error": analysis["error"],
        "data_age_minutes": analysis["data_age_minutes"],
        "current_time_utc": analysis["current_time_utc"],
        "current_flux": analysis["current_flux"],
        "background_flux": analysis["background_flux"],
        "recovery_threshold_flux": analysis["recovery_threshold_flux"],
        "current_stage": analysis["current_stage"],
        "stage_reason": analysis["stage_reason"],
        "advisory_category": analysis["advisory_category"],
        "advisory_explanation": analysis["advisory_explanation"],
        "current_event": analysis["current_event"],
    }
    return jsonify(response), (200 if analysis["available"] else 503)


@app.route("/api/flare-recovery")
def flare_recovery():
    analysis = analyze_goes_live_file(GOES_LIVE_FILE)
    response = {
        "available": analysis["available"],
        "data_status": analysis["data_status"],
        "stale": analysis["stale"],
        "error": analysis["error"],
        "current_time_utc": analysis["current_time_utc"],
        "current_flux": analysis["current_flux"],
        "background_flux": analysis["background_flux"],
        "recovery_threshold_flux": analysis["recovery_threshold_flux"],
        "recovery_status": analysis["recovery_status"],
        "recovery_start_time_utc": analysis["recovery_start_time_utc"],
        "recovery_duration_so_far_minutes": analysis["recovery_duration_so_far_minutes"],
        "observed_recovery_duration_minutes": analysis["observed_recovery_duration_minutes"],
        "estimated_return_to_background_time_utc": analysis["estimated_return_to_background_time_utc"],
        "estimated_return_reason": analysis["estimated_return_reason"],
        "current_event": analysis["current_event"],
        "latest_event": analysis["latest_event"],
        "events": analysis["events"],
        "series": analysis["series"],
        "criteria": analysis["criteria"],
    }
    return jsonify(response), (200 if analysis["available"] else 503)


@app.route("/<path:filename>")
def frontend_files(filename):
    return send_from_directory("frontend", filename)


@app.route("/api/live")
def live_prediction():
    rows = read_predictions()

    if not rows:
        return jsonify({
            "available": False,
            "message": "No prediction data found. Run live_predict.py first."
        }), 404

    latest = rows[-1]

    observation_time = datetime.fromisoformat(
        latest["observation_time_utc"]
    )

    now = datetime.now(timezone.utc)

    age_minutes = (
        now - observation_time.astimezone(timezone.utc)
    ).total_seconds() / 60

    is_stale = age_minutes > MAX_DATA_AGE_MINUTES

    return jsonify({
        "available": True,
        "stale": is_stale,
        "data_age_minutes": round(age_minutes, 1),
        "latest": latest,
        "history": rows[-30:]
    })

@app.route("/api/refresh", methods=["POST"])
def refresh_prediction():
    pipeline_path = PROJECT_DIR / "run_live_pipeline.py"

    try:
        result = subprocess.run(
            [sys.executable, str(pipeline_path)],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=180
        )

    except subprocess.TimeoutExpired:
        return jsonify({
            "success": False,
            "message": "Pipeline timed out."
        }), 504

    if result.returncode != 0:
        return jsonify({
            "success": False,
            "message": "Prediction pipeline failed.",
            "output": result.stdout + "\n" + result.stderr
        }), 500

    return jsonify({
        "success": True,
        "message": "Prediction updated successfully.",
        "output": result.stdout
    })
if __name__ == "__main__":
    print("===== SOLARIS AI WEB DASHBOARD =====")
    print("Open: http://127.0.0.1:5000")
    print("Experimental research dashboard")

    app.run(
    host="127.0.0.1",
    port=5000,
    debug=False,
    use_reloader=False
)