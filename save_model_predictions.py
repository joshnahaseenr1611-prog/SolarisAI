
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

BASE_FEATURES = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

DURATION_FEATURES = BASE_FEATURES + [
    "previous_flare_duration"
]

SELECTED_THRESHOLD = 0.97


def train_and_predict(
    train,
    validation,
    test,
    feature_columns,
    model_name,
    save_model=False
):
    print(f"\nTraining {model_name}...")

    X_train = train[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(-1)

    X_val = validation[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(-1)

    X_test = test[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(-1)

    y_train = train["label"]
    y_val = validation["label"]

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    # Validation PR-AUC
    val_prob = model.predict_proba(
        X_val_scaled
    )[:, 1]

    val_pr_auc = average_precision_score(
        y_val,
        val_prob
    )

    # Test prediction
    test_prob = model.predict_proba(
        X_test_scaled
    )[:, 1]

    test_pred = (
        test_prob >= SELECTED_THRESHOLD
    ).astype(int)

    print("Validation PR-AUC:", round(val_pr_auc, 6))
    print("Fixed threshold:", SELECTED_THRESHOLD)
    print("Test positive predictions:", int(test_pred.sum()))

    # Save baseline model and scaler
    if save_model:
        os.makedirs("models", exist_ok=True)

        model_artifact = {
            "model": model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "threshold": SELECTED_THRESHOLD
        }

        model_path = "models/solaris_baseline_model.joblib"

        joblib.dump(
            model_artifact,
            model_path
        )

        print("\nBaseline model saved!")
        print("Model file:", model_path)

    return test_prob, test_pred


print("Loading baseline splits...")

base_train = pd.read_csv(
    "data/processed/splits/train.csv",
    parse_dates=["time"]
)

base_val = pd.read_csv(
    "data/processed/splits/validation.csv",
    parse_dates=["time"]
)

base_test = pd.read_csv(
    "data/processed/splits/test.csv",
    parse_dates=["time"]
)

print("Loading duration model splits...")

dur_train = pd.read_csv(
    "data/processed/recovery_splits/train.csv",
    parse_dates=["time"]
)

dur_val = pd.read_csv(
    "data/processed/recovery_splits/validation.csv",
    parse_dates=["time"]
)

dur_test = pd.read_csv(
    "data/processed/recovery_splits/test.csv",
    parse_dates=["time"]
)

# Verify matching test data
if not base_test["time"].equals(dur_test["time"]):
    raise ValueError(
        "Baseline and duration test timestamps do not match!"
    )

if not base_test["label"].equals(dur_test["label"]):
    raise ValueError(
        "Baseline and duration test labels do not match!"
    )

# Train and save baseline model
base_prob, base_pred = train_and_predict(
    base_train,
    base_val,
    base_test,
    BASE_FEATURES,
    "Baseline Logistic Regression",
    save_model=True
)

# Train duration-only comparison model
dur_prob, dur_pred = train_and_predict(
    dur_train,
    dur_val,
    dur_test,
    DURATION_FEATURES,
    "Duration-only Logistic Regression",
    save_model=False
)

# Preserve existing output columns
output = pd.DataFrame({
    "time": base_test["time"],
    "label": base_test["label"],
    "baseline_probability": base_prob,
    "baseline_prediction": base_pred,
    "recovery_probability": dur_prob,
    "recovery_prediction": dur_pred
})

os.makedirs("results", exist_ok=True)

output_path = "results/test_predictions.csv"

output.to_csv(
    output_path,
    index=False
)

print("\nPredictions saved!")
print("File:", output_path)
print("Rows:", len(output))

print("\nBaseline positive predictions:", int(base_pred.sum()))
print("Duration model positive predictions:", int(dur_pred.sum()))

print("\nBoth models used fixed threshold:", SELECTED_THRESHOLD)
