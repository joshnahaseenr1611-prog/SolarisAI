$Project = "C:\Users\JOSHNA HASEEN.R\OneDrive\Desktop\SolarisAI"

Set-Location $Project

& "$Project\.venv\Scripts\python.exe" "$Project\run_live_pipeline.py" >> "$Project\results\scheduled_pipeline.log" 2>&1
