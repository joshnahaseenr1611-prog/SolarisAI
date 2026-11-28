import joblib
import pandas as pd


def calculate_satellite_risk(
    flare_probability,
    satellite_vulnerability,
    forecast_confidence
):
    """
    Simulated satellite risk decision-support calculation.
    This is not an operational satellite safety system.
    """

    values = [
        flare_probability,
        satellite_vulnerability,
        forecast_confidence
    ]

    if any(
        not 0 <= value <= 1
        for value in values
    ):
        raise ValueError(
            "All input values must be between 0 and 1."
        )

    risk_score = (
        flare_probability
        * satellite_vulnerability
        * forecast_confidence
        * 100
    )

    if risk_score >= 60:
        risk_level = "HIGH"
        recommendation = (
            "Issue a precautionary alert. "
            "Review satellite operating conditions "
            "and approved protective procedures."
        )

    elif risk_score >= 30:
        risk_level = "MODERATE"
        recommendation = (
            "Monitor space-weather conditions closely "
            "and prepare precautionary measures."
        )

    else:
        risk_level = "LOW"
        recommendation = (
            "Continue routine monitoring."
        )

    return {
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "recommendation": recommendation
    }


if __name__ == "__main__":

    print("Loading Solaris AI model...")

    artifact = joblib.load(
        "models/solaris_baseline_model.joblib"
    )

    model = artifact["model"]
    scaler = artifact["scaler"]
    features = artifact["feature_columns"]
    threshold = artifact["threshold"]

    print("Model loaded successfully!")

    # Load one historical GOES feature sample
    data = pd.read_csv(
        "data/processed/splits/test.csv",
        parse_dates=["time"]
    )

    sample = data[features].iloc[[-1]]

    # Use saved scaler and model
    sample_scaled = scaler.transform(sample)

    flare_probability = model.predict_proba(
        sample_scaled
    )[0][1]

    flare_prediction = int(
        flare_probability >= threshold
    )

    # Demo satellite settings
    # These values are illustrative, not measured satellite data
    satellite_vulnerability = 0.80
    forecast_confidence = 0.90

    result = calculate_satellite_risk(
        flare_probability,
        satellite_vulnerability,
        forecast_confidence
    )
    # Make recommendation consistent with ML alert status
if flare_prediction == 0:
    result["recommendation"] = (
        "ML alert threshold was not reached. "
        "The risk score is elevated due to the simulated "
        "satellite vulnerability and confidence values. "
        "Continue monitoring; this is not an ML-triggered alert."
    )

    print("\n===== SOLARIS AI SATELLITE RISK =====")

    print("Historical GOES time:", data["time"].iloc[-1])
    print("Actual flare label:", int(data["label"].iloc[-1]))

    print(
        "ML flare probability:",
        round(flare_probability, 4)
    )

    print("ML threshold:", threshold)
    print("ML flare prediction:", flare_prediction)

    print(
        "Satellite vulnerability:",
        satellite_vulnerability
    )

    print(
        "Forecast confidence (demo):",
        forecast_confidence
    )

    print("\nRisk Score:", result["risk_score"])
    print("Risk Level:", result["risk_level"])
    print("Recommendation:", result["recommendation"])

    print(
        "\nNote: Historical sample and simulated satellite "
        "settings. Not an operational forecast or safety alert."
    )
