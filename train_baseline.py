
from pathlib import Path
import pandas as pd
import numpy as np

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

# -----------------------------------
# 1. Paths
# -----------------------------------

project = Path(__file__).parent
split_folder = project / "data" / "processed" / "splits"

train_file = split_folder / "train.csv"
val_file = split_folder / "validation.csv"
test_file = split_folder / "test.csv"

# -----------------------------------
# 2. Load datasets
# -----------------------------------

print("Loading train, validation and test data...")

train = pd.read_csv(train_file)
val = pd.read_csv(val_file)
test = pd.read_csv(test_file)

features = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

X_train = train[features]
y_train = train["label"]

X_val = val[features]
y_val = val["label"]

X_test = test[features]
y_test = test["label"]

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)


# -----------------------------------
# 3. Scale features
# -----------------------------------

print("\nScaling features...")

scaler = StandardScaler()

# Fit scaler ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Use same scaler for validation and test
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# -----------------------------------
# 4. Train Logistic Regression
# -----------------------------------

print("\nTraining Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model training completed!")


# -----------------------------------
# 5. Validation evaluation
# -----------------------------------

print("\nEvaluating on validation data...")

val_probabilities = model.predict_proba(
    X_val_scaled
)[:, 1]

val_pr_auc = average_precision_score(
    y_val,
    val_probabilities
)

print("Validation PR-AUC:", round(val_pr_auc, 4))


# -----------------------------------
# 6. Select threshold using validation
# -----------------------------------

# Choose threshold with best validation F1
thresholds = np.arange(0.05, 0.96, 0.05)

best_threshold = 0.5
best_f1 = 0

for threshold in thresholds:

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

print("\nBest validation threshold:", best_threshold)
print("Best validation F1:", round(best_f1, 4))


# -----------------------------------
# 7. Final test evaluation
# -----------------------------------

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

print("\n----- TEST RESULTS -----")
print("Test PR-AUC:", round(test_pr_auc, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nBaseline evaluation completed!")
