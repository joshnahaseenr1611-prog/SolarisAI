from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")

P = Path(__file__).resolve().parent
SPLIT_DIR = P / "data/processed/recovery_forecast_splits"
RESULT_DIR = P / "results/recovery_forecast_experiment"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_FEATURES = [
    "log_flux",
    "mean_60m",
    "max_60m",
    "std_60m",
    "mean_10m",
    "trend_10m",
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

train = pd.read_csv(SPLIT_DIR / "goes18_train.csv")
validation = pd.read_csv(SPLIT_DIR / "goes18_validation.csv")
test = pd.read_csv(SPLIT_DIR / "goes18_test.csv")

def make_model():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=42
            )
        )
    ])

def choose_validation_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    f1_values = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index])

def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "threshold": threshold,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "predicted_positive": int(predictions.sum()),
        "actual_positive": int(y_true.sum()),
    }

results = []

for target in TARGETS:
    print("\n" + "=" * 75)
    print("FORECAST TARGET:", target)

    y_train = train[target].astype(int)
    y_val = validation[target].astype(int)
    y_test = test[target].astype(int)

    for model_name, feature_columns in [
        ("baseline", BASELINE_FEATURES),
        ("recovery_aware", RECOVERY_FEATURES),
    ]:
        print(f"\nTraining {model_name}...")

        model = make_model()

        model.fit(
            train[feature_columns],
            y_train
        )

        val_prob = model.predict_proba(
            validation[feature_columns]
        )[:, 1]

        selected_threshold = choose_validation_threshold(
            y_val, val_prob
        )

        val_metrics = evaluate(
            y_val,
            val_prob,
            selected_threshold
        )

        test_prob = model.predict_proba(
            test[feature_columns]
        )[:, 1]

        test_metrics = evaluate(
            y_test,
            test_prob,
            selected_threshold
        )

        row = {
            "model": model_name,
            "target": target,
            "feature_count": len(feature_columns),
            "validation_average_precision":
                val_metrics["average_precision"],
            "validation_roc_auc":
                val_metrics["roc_auc"],
            "validation_threshold":
                selected_threshold,
            "validation_precision":
                val_metrics["precision"],
            "validation_recall":
                val_metrics["recall"],
            "validation_f1":
                val_metrics["f1"],
            "test_average_precision":
                test_metrics["average_precision"],
            "test_roc_auc":
                test_metrics["roc_auc"],
            "test_precision":
                test_metrics["precision"],
            "test_recall":
                test_metrics["recall"],
            "test_f1":
                test_metrics["f1"],
            "test_predicted_positive":
                test_metrics["predicted_positive"],
            "test_actual_positive":
                test_metrics["actual_positive"],
        }

        results.append(row)

        print(
            f"Validation AP: {val_metrics['average_precision']:.4f} | "
            f"ROC-AUC: {val_metrics['roc_auc']:.4f} | "
            f"Threshold: {selected_threshold:.5f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )

        print(
            f"Test AP:       {test_metrics['average_precision']:.4f} | "
            f"ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"Precision: {test_metrics['precision']:.4f} | "
            f"Recall: {test_metrics['recall']:.4f} | "
            f"F1: {test_metrics['f1']:.4f}"
        )

        # Save experiment models separately.
        # These are NOT used by the live pipeline.
        import joblib
        model_path = RESULT_DIR / (
            f"{model_name}_{target}.joblib"
        )
        joblib.dump(model, model_path)

results_df = pd.DataFrame(results)

csv_path = RESULT_DIR / "baseline_vs_recovery_aware_metrics.csv"
results_df.to_csv(csv_path, index=False)

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETE")
print("Metrics saved:", csv_path)
print("\nTest comparison:")
print(
    results_df[
        [
            "target",
            "model",
            "test_average_precision",
            "test_roc_auc",
            "test_precision",
            "test_recall",
            "test_f1",
        ]
    ].to_string(index=False)
)

print("\nNote:")
print("Models saved only inside results/recovery_forecast_experiment.")
print("Existing live model and pipeline were not changed.")
