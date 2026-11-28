
from pathlib import Path
from urllib.request import urlopen, urlretrieve
from html.parser import HTMLParser
import re

BASE_URL = (
    "https://data.ngdc.noaa.gov/platforms/"
    "solar-space-observing-satellites/goes/goes18/"
    "l1b/exis-l1b-sfxr_science/2025/11/"
)

OUTPUT_DIR = (
    Path(__file__).parent
    / "data" / "raw"
    / "goes18_historical_nov2025"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value:
                    self.links.append(value)


print("Reading NOAA November 2025 archive...")

with urlopen(BASE_URL, timeout=60) as response:
    html = response.read().decode("utf-8", errors="replace")

parser = LinkParser()
parser.feed(html)

files = sorted({
    link.split("/")[-1]
    for link in parser.links
    if re.fullmatch(
        r"sci_exis-l1b-sfxr_g18_d202511\d{2}_.*\.nc",
        link.split("/")[-1]
    )
})

print("Files found:", len(files))

if not files:
    raise RuntimeError(
        "No matching files found. Check NOAA archive URL."
    )

downloaded = 0
failed = []

for filename in files:
    destination = OUTPUT_DIR / filename

    if destination.exists() and destination.stat().st_size > 0:
        print("Already exists:", filename)
        continue

    url = BASE_URL + filename

    try:
        print("Downloading:", filename)
        urlretrieve(url, destination)
        downloaded += 1
    except Exception as error:
        failed.append(filename)
        print("FAILED:", filename, error)

print("\n===== DOWNLOAD SUMMARY =====")
print("Archive files found:", len(files))
print("Downloaded now:", downloaded)
print("Files in folder:", len(list(OUTPUT_DIR.glob("*.nc"))))
print("Failed:", len(failed))

if failed:
    print("\nFailed filenames:")
    for name in failed:
        print(name)

print("\nFolder:", OUTPUT_DIR)
