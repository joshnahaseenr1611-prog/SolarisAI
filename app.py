from flask import Flask, jsonify, send_from_directory
from pathlib import Path
from datetime import datetime, timezone
import csv
import subprocess
import sys
app = Flask(__name__, static_folder="frontend")

PROJECT_DIR = Path(__file__).parent
CSV_FILE = PROJECT_DIR / "results" / "live_predictions_goes18.csv"

# Data older than 15 minutes is considered stale
MAX_DATA_AGE_MINUTES = 15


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