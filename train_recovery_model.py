
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -------------------------------------------------
# Feature columns
# -------------------------------------------------

features = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
    "minutes_since_last_flare_peak",
    "minutes_since_last_flare_end",
    "previous_flare_peak_log_flux",
    "previous_flare_duration"
]

target = "label"

# -------------------------------------------------
# Load datasets
# -------------------------------------------------

print("Loading recovery train, validation and test data...")

train = pd.read_csv(
    "data/processed/recovery_splits/train.csv"
)

validation = pd.read_csv(
    "data/processed/recovery_splits/validation.csv"
)

test = pd.read_csv(
    "data/processed/recovery_splits/test.csv"
)

print("Train shape:", train.shape)
print("Validation shape:", validation.shape)
print("Test shape:", test.shape)

X_train = train[features].replace(
    [np.inf, -np.inf], np.nan
).fillna(-1)

y_train = train[target]

X_val = validation[features].replace(
    [np.inf, -np.inf], np.nan
).fillna(-1)

y_val = validation[target]

X_test = test[features].replace(
    [np.inf, -np.inf], np.nan
).fillna(-1)

y_test = test[target]

# -------------------------------------------------
# Scale features
# -------------------------------------------------

print("\nScaling features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------
# Train model
# -------------------------------------------------

print("\nTraining recovery-aware Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model training completed!")

# -------------------------------------------------
# Validation evaluation and threshold selection
# -------------------------------------------------

print("\nEvaluating on validation data...")

val_probabilities = model.predict_proba(
    X_val_scaled
)[:, 1]

val_pr_auc = average_precision_score(
    y_val,
    val_probabilities
)

print("Validation PR-AUC:", round(val_pr_auc, 4))

best_threshold = 0.5
best_f1 = 0

for threshold in np.arange(0.05, 1.00, 0.05):
    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("Best validation threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))

# -------------------------------------------------
# Test evaluation
# -------------------------------------------------

print("\nEvaluating on TEST data...")

test_probabilities = model.predict_proba(
    X_test_scaled
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_pr_auc = average_precision_score(
    y_test,
    test_probabilities
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    test_predictions
)

print("\n----- RECOVERY MODEL TEST RESULTS -----")
print("Test PR-AUC:", round(test_pr_auc, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# -------------------------------------------------
# Save results
# -------------------------------------------------

os.makedirs("results", exist_ok=True)

with open(
    "results/recovery_model_results.txt",
    "w"
) as file:
    file.write("RECOVERY-AWARE LOGISTIC REGRESSION\n")
    file.write(f"Validation PR-AUC: {val_pr_auc:.4f}\n")
    file.write(f"Best threshold: {best_threshold:.2f}\n")
    file.write(f"Validation F1: {best_f1:.4f}\n\n")

    file.write(f"Test PR-AUC: {test_pr_auc:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1-score: {f1:.4f}\n\n")

    file.write("Confusion Matrix:\n")
    file.write(str(cm))
    file.write("\n\n")
    file.write(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0
        )
    )

print("\nResults saved to results/recovery_model_results.txt")
print("Recovery model evaluation completed!")
