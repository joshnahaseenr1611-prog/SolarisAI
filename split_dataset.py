
from pathlib import Path
import pandas as pd

# -----------------------------------
# 1. Paths
# -----------------------------------

project = Path(__file__).parent

input_file = (
    project / "data" / "processed"
    / "goes16_features.csv"
)

output_folder = project / "data" / "processed" / "splits"
output_folder.mkdir(parents=True, exist_ok=True)

print("Loading feature dataset...")

data = pd.read_csv(
    input_file,
    parse_dates=["time"]
)

data = data.sort_values("time").reset_index(drop=True)

print("Total rows:", len(data))


# -----------------------------------
# 2. Define chronological boundaries
# -----------------------------------

train_end = pd.Timestamp("2023-01-01")
test_start = pd.Timestamp("2024-01-01")

# Labels look 30 minutes into the future.
# Remove samples near split boundaries.
gap = pd.Timedelta(minutes=30)


# -----------------------------------
# 3. Create train, validation, test
# -----------------------------------

train = data[
    data["time"] < (train_end - gap)
].copy()

validation = data[
    (data["time"] >= train_end)
    & (data["time"] < (test_start - gap))
].copy()

test = data[
    data["time"] >= test_start
].copy()


# -----------------------------------
# 4. Save split files
# -----------------------------------

train_file = output_folder / "train.csv"
validation_file = output_folder / "validation.csv"
test_file = output_folder / "test.csv"

train.to_csv(train_file, index=False)
validation.to_csv(validation_file, index=False)
test.to_csv(test_file, index=False)


# -----------------------------------
# 5. Print split information
# -----------------------------------

def show_split(name, dataset):
    print(f"\n{name} dataset")
    print("Rows:", len(dataset))

    if len(dataset) > 0:
        print("Start:", dataset["time"].min())
        print("End:", dataset["time"].max())

    print("Label counts:")
    print(dataset["label"].value_counts().sort_index())

    positives = int(dataset["label"].sum())
    print("Positive samples:", positives)


show_split("TRAIN", train)
show_split("VALIDATION", validation)
show_split("TEST", test)

print("\nDataset split completed!")
print("Saved in:", output_folder)
