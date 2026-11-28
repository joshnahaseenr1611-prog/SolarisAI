from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

project = Path(__file__).parent
data_file = project / "data" / "processed" / "goes18_oct_nov_2025_features.csv"

model_dir = project / "models"
results_dir = project / "results"

model_dir.mkdir(exist_ok=True)
results_dir.mkdir(exist_ok=True)

model_file = model_dir / "goes18_logistic_regression.joblib"
metrics_file = results_dir / "goes18_test_metrics.json"
predictions_file = results_dir / "goes18_test_predictions.csv"

feature_columns = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

print("Loading combined GOES-18 dataset...")

data = pd.read_csv(
    data_file,
    parse_dates=["observation_time_utc"]
)

data = data.sort_values("observation_time_utc")
data = data.drop_duplicates("observation_time_utc")

# Chronological split
train = data[
    data["observation_time_utc"] < pd.Timestamp("2025-11-01", tz="UTC")
].copy()

validation = data[
    (data["observation_time_utc"] >= pd.Timestamp("2025-11-01", tz="UTC")) &
    (data["observation_time_utc"] < pd.Timestamp("2025-11-15 23:30:00", tz="UTC"))
].copy()

test = data[
    data["observation_time_utc"] >= pd.Timestamp("2025-11-16", tz="UTC")
].copy()

print("\n===== CHRONOLOGICAL SPLIT =====")
print("Train rows:", len(train), "| Positive:", int(train.label.sum()))
print("Validation rows:", len(validation), "| Positive:", int(validation.label.sum()))
print("Test rows:", len(test), "| Positive:", int(test.label.sum()))

X_train = train[feature_columns]
y_train = train["label"]

X_val = validation[feature_columns]
y_val = validation["label"]

X_test = test[feature_columns]
y_test = test["label"]

print("\nScaling features...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("Training Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model training complete!")

# Choose threshold using validation data only
print("\nSelecting threshold using validation data...")

val_probabilities = model.predict_proba(X_val_scaled)[:, 1]

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.01, 1.00, 0.01):
    val_predictions = (val_probabilities >= threshold).astype(int)

    score = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)

print("Validation best F1:", round(best_f1, 4))
print("Selected threshold:", round(best_threshold, 2))

# Final test evaluation
print("\nEvaluating on unseen November 16-30 test data...")

test_probabilities = model.predict_proba(X_test_scaled)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

test_pr_auc = average_precision_score(y_test, test_probabilities)
test_roc_auc = roc_auc_score(y_test, test_probabilities)

test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)

test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)

test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

metrics = {
    "satellite": "GOES-18",
    "train_period": "October 2025",
    "validation_period": "November 1-15, 2025",
    "test_period": "November 16-30, 2025",
    "feature_columns": feature_columns,
    "selected_threshold": best_threshold,
    "validation_f1": float(best_f1),
    "test_rows": int(len(test)),
    "test_positive_samples": int(y_test.sum()),
    "test_pr_auc": float(test_pr_auc),
    "test_roc_auc": float(test_roc_auc),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "test_f1": float(test_f1),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp)
}

print("\n===== GOES-18 TEST RESULTS =====")
print("PR-AUC:", round(test_pr_auc, 4))
print("ROC-AUC:", round(test_roc_auc, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1-score:", round(test_f1, 4))
print("Threshold:", round(best_threshold, 2))
print("Confusion matrix:")
print("TN:", tn, "FP:", fp)
print("FN:", fn, "TP:", tp)

# Save model, scaler, and selected threshold
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "threshold": best_threshold,
        "feature_columns": feature_columns,
        "satellite": "GOES-18"
    },
    model_file
)

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

prediction_output = test[
    ["observation_time_utc", "label"]
].copy()

prediction_output["flare_probability"] = test_probabilities
prediction_output["predicted_label"] = test_predictions

prediction_output.to_csv(predictions_file, index=False)

print("\nSaved model:", model_file)
print("Saved metrics:", metrics_file)
print("Saved test predictions:", predictions_file)
