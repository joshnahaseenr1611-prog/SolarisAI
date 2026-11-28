from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

project = Path(__file__).parent

input_file = project / "results" / "live_predictions.csv"
output_file = project / "results" / "live_probability_trend.png"

if not input_file.exists():
    raise FileNotFoundError("Live prediction history not found.")

data = pd.read_csv(input_file)

if data.empty:
    raise ValueError("No live predictions available.")

data["observation_time_utc"] = pd.to_datetime(
    data["observation_time_utc"],
    utc=True
)

data = data.sort_values("observation_time_utc")

data["probability_percent"] = (
    data["flare_probability"] * 100
)

data["threshold_percent"] = (
    data["threshold"] * 100
)

plt.figure(figsize=(12, 6))

plt.plot(
    data["observation_time_utc"],
    data["probability_percent"],
    marker="o",
    label="Flare Probability"
)

plt.axhline(
    y=data["threshold_percent"].iloc[0],
    linestyle="--",
    label="Alert Threshold"
)

plt.xlabel("Observation Time (UTC)")
plt.ylabel("Flare Probability (%)")
plt.title("Solaris AI - Experimental Live Flare Probability")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(output_file, dpi=150)
plt.show()

print("\nGraph saved:", output_file)
print("Total observations:", len(data))
print("Minimum probability:", round(data["probability_percent"].min(), 2), "%")
print("Maximum probability:", round(data["probability_percent"].max(), 2), "%")
print("Latest probability:", round(data["probability_percent"].iloc[-1], 2), "%")
