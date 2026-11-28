from pathlib import Path
from urllib.request import Request, urlopen
import json
import os

project = Path(__file__).parent
output_file = project / "data" / "raw" / "goes_live_xrays.json"

urls = [
    "https://services.swpc.noaa.gov/json/goes/primary/xrays-1-day.json",
    "https://services.swpc.noaa.gov/json/goes/secondary/xrays-1-day.json",
]

all_records = []

for url in urls:
    print("Downloading:", url)

    request = Request(
        url,
        headers={"User-Agent": "SolarisAI research project"}
    )

    with urlopen(request, timeout=30) as response:
        records = json.loads(response.read().decode("utf-8"))

    if isinstance(records, list):
        all_records.extend(records)

# Keep only GOES-18 XRS-B observations
goes18 = []

for row in all_records:
    satellite = str(row.get("satellite", "")).strip()
    energy = str(row.get("energy", "")).strip().lower()
    flux = row.get("flux")
    time_tag = row.get("time_tag")

    if satellite not in ("18", "GOES-18"):
        continue

    if energy != "0.1-0.8nm":
        continue

    if not time_tag or flux in (None, ""):
        continue

    try:
        flux = float(flux)
    except (TypeError, ValueError):
        continue

    if flux <= 0:
        continue

    goes18.append({
        "time_tag": time_tag,
        "satellite": 18,
        "energy": "0.1-0.8nm",
        "flux": flux
    })

# Remove duplicate timestamps; retain the last record
unique = {}

for row in goes18:
    unique[row["time_tag"]] = row

goes18 = sorted(
    unique.values(),
    key=lambda row: row["time_tag"]
)

if not goes18:
    raise RuntimeError(
        "No valid GOES-18 XRS-B records found. "
        "Existing data file was not replaced."
    )

output_file.parent.mkdir(parents=True, exist_ok=True)

temp_file = output_file.with_suffix(".tmp")

with open(temp_file, "w", encoding="utf-8") as f:
    json.dump(goes18, f)

os.replace(temp_file, output_file)

print("\n===== GOES-18 LIVE DATA UPDATE =====")
print("Records:", len(goes18))
print("First time:", goes18[0]["time_tag"])
print("Latest time:", goes18[-1]["time_tag"])
print("Saved:", output_file)
