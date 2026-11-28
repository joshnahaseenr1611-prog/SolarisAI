
import os
import pandas as pd


# ---------------------------------
# 1. Paths
# ---------------------------------

INPUT_FILE = "results/test_predictions.csv"

OUTPUT_FILE = (
    "results/test_predictions_selected_thresholds.csv"
)


# ---------------------------------
# 2. Selected validation thresholds
# ---------------------------------

BASELINE_THRESHOLD = 0.97
RECOVERY_THRESHOLD = 0.97


# ---------------------------------
# 3. Load test probabilities
# ---------------------------------

print("Loading test predictions...")

test_predictions = pd.read_csv(
    INPUT_FILE,
    parse_dates=["time"]
)

print("Test samples:", len(test_predictions))


# ---------------------------------
# 4. Apply selected thresholds
# ---------------------------------

test_predictions["baseline_prediction"] = (
    test_predictions["baseline_probability"]
    >= BASELINE_THRESHOLD
).astype(int)

test_predictions["recovery_prediction"] = (
    test_predictions["recovery_probability"]
    >= RECOVERY_THRESHOLD
).astype(int)


# ---------------------------------
# 5. Save selected predictions
# ---------------------------------

os.makedirs("results", exist_ok=True)

test_predictions.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSelected thresholds applied!")

print("Baseline threshold:", BASELINE_THRESHOLD)
print("Recovery threshold:", RECOVERY_THRESHOLD)

print(
    "Baseline predicted alerts:",
    test_predictions["baseline_prediction"].sum()
)

print(
    "Recovery predicted alerts:",
    test_predictions["recovery_prediction"].sum()
)

print("\nSaved file:")
print(OUTPUT_FILE)
