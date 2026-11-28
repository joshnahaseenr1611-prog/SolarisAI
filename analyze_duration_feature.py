
import pandas as pd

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

# Add only previous flare duration
duration_features = base_features + [
    "previous_flare_duration"
]

y_train = train["label"]
y_val = val["label"]

experiments = {
    "Baseline - flux only": base_features,
    "Baseline + previous flare duration": duration_features,
}

results = []

for name, features in experiments.items():
    print(f"\nTraining: {name}")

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

print("\n===== DURATION FEATURE COMPARISON =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/duration_feature_comparison.csv",
    index=False
)

print("\nSaved results/duration_feature_comparison.csv")
