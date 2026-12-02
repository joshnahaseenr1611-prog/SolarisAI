

\# Solaris AI ☀️

\### Experimental Solar Flare Forecasting and Satellite Risk Analysis



Solaris AI is an experimental machine learning project that analyzes GOES-18 solar X-ray data to estimate the probability of an M-class or X-class solar flare occurring within the next 30 minutes.



The project also includes a preliminary satellite risk scoring module.



\## Features



\- GOES-18 XRS-B solar X-ray data processing

\- Solar flare event labeling using a flare catalogue

\- Time-series feature engineering

\- Logistic Regression model training

\- Chronological train, validation, and test split

\- Live NOAA GOES-18 data retrieval

\- Live flare probability prediction

\- Stale-data protection

\- Prediction history saved as CSV

\- Preliminary satellite risk score



\## Technologies Used



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Joblib

\- NOAA GOES X-ray data



\## Model Input Features



The model uses the following six features:



1\. `log\_flux`

2\. `mean\_60m`

3\. `max\_60m`

4\. `std\_60m`

5\. `mean\_10m`

6\. `trend\_10m`



\## Model Evaluation



The model was trained using GOES-18 data from October and November 2025.



| Metric | Test Result |

|---|---:|

| ROC-AUC | 0.8609 |

| PR-AUC | 0.039 |

| Precision | 0.0455 |

| Recall | 0.875 |

| F1-score | 0.0865 |



The model achieved high recall but produced many false alerts. The low precision and PR-AUC indicate that the model requires further improvement.



\## Run the Project



\### 1. Activate the virtual environment



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 2. Update live GOES-18 data



```powershell

python update\_goes\_live\_data.py

```



\### 3. Run live prediction



```powershell

python live\_predict.py

```



The prediction is saved to:



`results/live\_predictions\_goes18.csv`



\## Important Limitations



\- This is an experimental research prototype.

\- The model was trained on October-November 2025 data.

\- The model has not been validated for operational forecasting.

\- Predictions may contain false alarms.

\- The satellite risk score is preliminary and should not be treated as a real operational risk assessment.



\## Future Improvements



\- Train with a larger multi-year GOES dataset

\- Improve precision and reduce false alarms

\- Evaluate performance on independent solar activity periods

\- Add a visualization dashboard

\- Improve satellite vulnerability and risk modeling



\## Disclaimer



Solaris AI is developed for educational and research purposes only. It is not an official solar flare warning system and must not be used for operational space-weather decisions.


\## Research Dashboard

The Flask dashboard includes a **Research & Satellite Advisory** page at
`http://127.0.0.1:5000/research.html`. It reads experiment CSVs and the analysis
report from `results/recovery_forecast_experiment` without changing the live
prediction model, `/api/live`, or `/api/refresh`.

The research API is read-only:

- `GET /api/research` returns available experiment datasets and the report.
- `GET /api/research/false_predictions`
- `GET /api/research/false_alarm_comparison`
- `GET /api/research/eventwise_comparison`
- `GET /api/research/satellite_simulation`
- `GET /api/research/noaa_classification`
- `GET /api/research/satellite_advisory`

Missing or invalid research files are reported as JSON availability errors.
NOAA validity and advisory interpretations shown by Solaris AI require review
against official sources; simulation values are not live satellite telemetry.

\## Experimental Flare Phase and Recovery

The Live Monitor and Research & Satellite Advisory pages also show heuristic
GOES-18 XRS-B phase estimates and detected event history. These are separate
from the Logistic Regression prediction and are not NOAA classifications or
operational satellite instructions.

The current analysis uses the median of the preceding 60-minute window as
background (at least 45 observations, with no gap over 5 minutes). A candidate
event requires 3 consecutive one-minute samples at or above 1.5 times
background. Recovery is confirmed only after 10 consecutive one-minute samples
at or below 1.5 times background; confirmation does not span data gaps. The
background window, threshold multipliers, freshness limit, and persistence
count are configurable in `flare_analysis.py`. Return-to-background time is
projected only when the recent log-flux trend meets the documented stability
criteria; otherwise no time is estimated. Events not observed through recovery
are marked incomplete/right-censored.

The endpoints are read-only:

- `GET /api/flare-stage` returns the current experimental stage, data freshness,
  and non-operational advisory context.
- `GET /api/flare-recovery` returns recovery criteria, event history, and the
  GOES-18 flux/stage chart series.

Run focused tests with:

```powershell
python -m unittest discover -s tests -v
```

To run the dashboard in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open `http://127.0.0.1:5000/live-monitor.html` or
`http://127.0.0.1:5000/research.html` after starting the application.


