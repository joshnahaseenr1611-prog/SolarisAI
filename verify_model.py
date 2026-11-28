import joblib
import pandas as pd

artifact = joblib.load("models/solaris_baseline_model.joblib")

model = artifact["model"]
scaler = artifact["scaler"]
features = artifact["feature_columns"]
threshold = artifact["threshold"]

print("Solaris AI model loaded successfully!")

data = pd.read_csv(
    "data/processed/splits/test.csv",
    parse_dates=["time"]
)

sample = data[features].iloc[[0]]
sample_scaled = scaler.transform(sample)

probability = model.predict_proba(sample_scaled)[0][1]
prediction = int(probability >= threshold)

print("\nHistorical GOES sample:")
print("Time:", data["time"].iloc[0])
print("Actual label:", int(data["label"].iloc[0]))
print("Predicted probability:", round(probability, 4))
print("Threshold:", threshold)
print("Predicted class:", prediction)
