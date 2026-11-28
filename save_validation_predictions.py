
import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -------------------------------
# 1. File paths
# -------------------------------

BASELINE_TRAIN = "data/processed/splits/train.csv"
BASELINE_VAL = "data/processed/splits/validation.csv"

RECOVERY_TRAIN = "data/processed/recovery_splits/train.csv"
RECOVERY_VAL = "data/processed/recovery_splits/validation.csv"

OUTPUT_FILE = "results/validation_predictions.csv"


# -------------------------------
# 2. Feature columns
# -------------------------------

BASELINE_FEATURES = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m"
]

RECOVERY_FEATURES = BASELINE_FEATURES + [
    "minutes_since_last_flare_peak",
    "minutes_since_last_flare_end",
    "previous_flare_peak_log_flux",
    "previous_flare_duration"
]


# -------------------------------
# 3. Load datasets
# -------------------------------

print("Loading training and validation data...")

baseline_train = pd.read_csv(BASELINE_TRAIN)
baseline_val = pd.read_csv(BASELINE_VAL)

recovery_train = pd.read_csv(RECOVERY_TRAIN)
recovery_val = pd.read_csv(RECOVERY_VAL)


# -------------------------------
# 4. Check timestamps
# -------------------------------

if not baseline_val["time"].equals(recovery_val["time"]):
    raise ValueError(
        "Baseline and recovery validation timestamps do not match!"
    )

if not baseline_val["label"].equals(recovery_val["label"]):
    raise ValueError(
        "Baseline and recovery validation labels do not match!"
    )

print("Validation timestamps and labels match.")


# -------------------------------
# 5. Train baseline model
# -------------------------------

print("\nTraining baseline model...")

X_train_base = baseline_train[BASELINE_FEATURES]
y_train_base = baseline_train["label"]

X_val_base = baseline_val[BASELINE_FEATURES]

baseline_scaler = StandardScaler()

X_train_base_scaled = baseline_scaler.fit_transform(X_train_base)
X_val_base_scaled = baseline_scaler.transform(X_val_base)

baseline_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

baseline_model.fit(X_train_base_scaled, y_train_base)

baseline_probabilities = baseline_model.predict_proba(
    X_val_base_scaled
)[:, 1]

print("Baseline validation predictions completed.")


# -------------------------------
# 6. Train recovery-aware model
# -------------------------------

print("\nTraining recovery-aware model...")

X_train_recovery = recovery_train[RECOVERY_FEATURES]
y_train_recovery = recovery_train["label"]

X_val_recovery = recovery_val[RECOVERY_FEATURES]

recovery_scaler = StandardScaler()

X_train_recovery_scaled = recovery_scaler.fit_transform(
    X_train_recovery
)

X_val_recovery_scaled = recovery_scaler.transform(
    X_val_recovery
)

recovery_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

recovery_model.fit(
    X_train_recovery_scaled,
    y_train_recovery
)

recovery_probabilities = recovery_model.predict_proba(
    X_val_recovery_scaled
)[:, 1]

print("Recovery validation predictions completed.")


# -------------------------------
# 7. Save validation predictions
# -------------------------------

os.makedirs("results", exist_ok=True)

validation_predictions = pd.DataFrame({
    "time": baseline_val["time"],
    "label": baseline_val["label"],
    "baseline_probability": baseline_probabilities,
    "recovery_probability": recovery_probabilities
})

validation_predictions.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nValidation predictions saved!")
print("File:", OUTPUT_FILE)
print("Rows:", len(validation_predictions))

print("\nPositive labels:")
print(validation_predictions["label"].sum())

print("\nBaseline probability range:")
print(
    validation_predictions["baseline_probability"].min(),
    "to",
    validation_predictions["baseline_probability"].max()
)

print("\nRecovery probability range:")
print(
    validation_predictions["recovery_probability"].min(),
    "to",
    validation_predictions["recovery_probability"].max()
)
