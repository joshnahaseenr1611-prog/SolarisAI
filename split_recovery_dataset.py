
import os
import pandas as pd

print("Loading recovery features...")
data = pd.read_csv(
    "data/processed/goes16_recovery_features.csv",
    parse_dates=["time"]
)

print("Loading original baseline splits...")

train_base = pd.read_csv(
    "data/processed/splits/train.csv",
    parse_dates=["time"]
)

val_base = pd.read_csv(
    "data/processed/splits/validation.csv",
    parse_dates=["time"]
)

test_base = pd.read_csv(
    "data/processed/splits/test.csv",
    parse_dates=["time"]
)

# Use exact timestamps from baseline splits
train_times = set(train_base["time"])
val_times = set(val_base["time"])
test_times = set(test_base["time"])

print("Assigning recovery rows to original splits...")

train = data[data["time"].isin(train_times)].copy()
validation = data[data["time"].isin(val_times)].copy()
test = data[data["time"].isin(test_times)].copy()

output_dir = "data/processed/recovery_splits"
os.makedirs(output_dir, exist_ok=True)

train.to_csv(
    os.path.join(output_dir, "train.csv"),
    index=False
)

validation.to_csv(
    os.path.join(output_dir, "validation.csv"),
    index=False
)

test.to_csv(
    os.path.join(output_dir, "test.csv"),
    index=False
)

print("\nRecovery splits created!")
print("Train:", train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)

print("\nPositive label counts:")
print("Train:", int(train["label"].sum()))
print("Validation:", int(validation["label"].sum()))
print("Test:", int(test["label"].sum()))

print("\nOutput folder:", output_dir)
