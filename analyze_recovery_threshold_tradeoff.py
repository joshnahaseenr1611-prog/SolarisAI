from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

P = Path(__file__).resolve().parent
SPLIT_DIR = P / "data/processed/recovery_forecast_splits"
MODEL_DIR = P / "results/recovery_forecast_experiment"
OUT = MODEL_DIR / "threshold_recall_tradeoff.csv"

BASELINE_FEATURES = [
    "log_flux", "mean_60m", "max_60m",
    "std_60m", "mean_10m", "trend_10m",
]

RECOVERY_FEATURES = BASELINE_FEATURES + [
    "minutes_since_last_mx_end",
    "previous_mx_background",
    "residual_flux_background_ratio",
    "below_recovery_threshold",
    "recovery_confirmed_10_samples",
]

TARGETS = [
    "target_mx_30m",
    "target_mx_60m",
    "target_mx_120m",
    "target_mx_180m",
]

RECALL_GOALS = [0.90, 0.80, 0.70, 0.60]

validation = pd.read_csv(SPLIT_DIR / "goes18_validation.csv")
test = pd.read_csv(SPLIT_DIR / "goes18_test.csv")

rows = []

def threshold_for_recall(y, probabilities, desired_recall):
    precision, recall, thresholds = precision_recall_curve(
        y, probabilities
    )

    valid = np.where(recall[:-1] >= desired_recall)[0]

    if len(valid) == 0:
        return float(thresholds[0])

    # Highest threshold that still meets validation recall goal
    idx = valid[-1]
    return float(thresholds[idx])

for target in TARGETS:
    y_val = validation[target].astype(int).to_numpy()
    y_test = test[target].astype(int).to_numpy()

    for model_name, features in [
        ("baseline", BASELINE_FEATURES),
        ("recovery_aware", RECOVERY_FEATURES),
    ]:
        model_path = MODEL_DIR / f"{model_name}_{target}.joblib"
        model = joblib.load(model_path)

        val_prob = model.predict_proba(
            validation[features]
        )[:, 1]

        test_prob = model.predict_proba(
            test[features]
        )[:, 1]

        val_ap = average_precision_score(y_val, val_prob)
        test_ap = average_precision_score(y_test, test_prob)

        for recall_goal in RECALL_GOALS:
            threshold = threshold_for_recall(
                y_val, val_prob, recall_goal
            )

            pred = (test_prob >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_test, pred, labels=[0, 1]
            ).ravel()

            rows.append({
                "target": target,
                "model": model_name,
                "validation_recall_goal": recall_goal,
                "threshold_selected_on_validation": threshold,
                "validation_average_precision": val_ap,
                "test_average_precision": test_ap,
                "test_precision": precision_score(
                    y_test, pred, zero_division=0
                ),
                "test_recall": recall_score(
                    y_test, pred, zero_division=0
                ),
                "test_f1": f1_score(
                    y_test, pred, zero_division=0
                ),
                "test_true_positive": int(tp),
                "test_false_positive": int(fp),
                "test_false_negative": int(fn),
                "test_true_negative": int(tn),
                "test_alert_count": int(pred.sum()),
            })

result = pd.DataFrame(rows)
result.to_csv(OUT, index=False)

print("\nTHRESHOLD / RECALL TRADE-OFF")
print("=" * 100)

for target in TARGETS:
    print("\n", target)
    part = result[result["target"] == target]

    print(part[[
        "model",
        "validation_recall_goal",
        "threshold_selected_on_validation",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_false_positive",
        "test_false_negative",
        "test_alert_count",
    ]].to_string(index=False))

print("\nSaved:", OUT)
print("Thresholds selected from validation only.")
print("Test set was not used to choose thresholds.")
