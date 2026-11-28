
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

TRAIN_PATH = "data/processed/recovery_splits/train.csv"
VAL_PATH = "data/processed/recovery_splits/validation.csv"

train = pd.read_csv(TRAIN_PATH)
val = pd.read_csv(VAL_PATH)

# Original flux features
base_features = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
]

# Recovery-related features
recovery_features = [
    "minutes_since_last_flare_peak",
    "minutes_since_last_flare_end",
    "previous_flare_peak_log_flux",
    "previous_flare_duration",
]

y_train = train["label"]
y_val = val["label"]

experiments = {
    "Baseline - flux only": base_features,
    "All recovery features": base_features + recovery_features,
}

# Remove one recovery feature at a time
for feature in recovery_features:
    remaining = [
        f for f in recovery_features
        if f != feature
    ]

    experiments[f"Without {feature}"] = (
        base_features + remaining
    )

results = []

for name, features in experiments.items():
    print(f"\nRunning: {name}")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(train[features], y_train)

    probabilities = model.predict_proba(
        val[features]
    )[:, 1]

    pr_auc = average_precision_score(
        y_val,
        probabilities
    )

    results.append({
        "experiment": name,
        "validation_PR_AUC": pr_auc
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "validation_PR_AUC",
    ascending=False
)

print("\n===== RECOVERY FEATURE ABLATION RESULTS =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/recovery_feature_ablation.csv",
    index=False
)

print("\nSaved results/recovery_feature_ablation.csv")
