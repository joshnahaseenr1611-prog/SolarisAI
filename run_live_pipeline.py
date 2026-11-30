import subprocess
import sys
from pathlib import Path
import subprocess
import sys
PROJECT_DIR = Path(__file__).parent

SCRIPTS = [
    "update_goes_live_data.py",
    "live_predict.py",
]

print("\n===== SOLARIS AI LIVE PIPELINE =====")

for script in SCRIPTS:
    script_path = PROJECT_DIR / script

    print(f"\nRunning: {script}")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR
    )

    if result.returncode != 0:
        print(f"\nERROR: {script} failed.")
        sys.exit(result.returncode)

print("\n===== PIPELINE COMPLETED SUCCESSFULLY =====")