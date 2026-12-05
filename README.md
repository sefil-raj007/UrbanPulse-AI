# 🚌 UrbanPulse AI

**AI-powered mobile urban intelligence using public transport fleet data**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B) ![ML](https://img.shields.io/badge/ML-Random%20Forest-16a34a) ![Status](https://img.shields.io/badge/Status-Simulation%20prototype-orange)

## Overview

UrbanPulse is a simulation-based smart-city dashboard inspired by the Smart India Hackathon 2026 problem statement SIH26124, **AI-Powered Mobile Urban Intelligence Platform Using Public Transport Fleet** (Bharat Electronics Limited). This repository is a reconstructed educational prototype, not the original submitted hackathon code or an official BEL product.

Public transport vehicles can act as mobile sources of urban telemetry. UrbanPulse demonstrates how fleet observations could support transport authorities and passengers through location monitoring, ETA estimates and actionable alerts.

## Features

- Interactive fleet map: 24 simulated buses across four illustrative corridors near Mangaluru, India.
- Configurable hour, minute, weather, weekend, route selection and random scenario seed.
- Random Forest regression for ETA to the route terminus and next-hour occupancy estimation.
- Route-level speed, traffic and occupancy analytics.
- Rule-based congestion, overcrowding and route-deviation alerts.
- Per-vehicle inspection, CSV report export and reproducible model evaluation.
- No API keys, camera, GPS device or database required for the demo. Internet access is needed for map tiles.

## Architecture

```mermaid
flowchart TD
    A[Synthetic fleet telemetry] --> B[GPS and route geometry]
    A --> C[Feature preparation]
    C --> D[Random Forest ETA model]
    C --> E[Random Forest occupancy model]
    B --> F[Rule-based anomaly checks]
    C --> F
    D --> G[Urban analytics dashboard]
    E --> G
    F --> G
    G --> H[CSV fleet report]
```

## Technology stack

Python, NumPy, Pandas, scikit-learn, Streamlit, GitHub Actions and Python unittest.

## Quick start

Recommended: Python 3.12. Open the repository folder in a terminal.

```sh
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```sh
source .venv/bin/activate
```

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. The application trains small models automatically once per session/process cache; no model download is needed.

## Demo walkthrough

1. Open the Fleet map tab, inspect a bus and read its route-end ETA.
2. Change the hour, minute, weather or seed to generate a new independent simulated snapshot. This is not a continuous GPS trajectory.
3. Explore Route intelligence for speed, traffic and estimated occupancy comparisons.
4. Open Alerts to review high congestion, high occupancy and deviation from the illustrative route geometry.
5. Open Model evaluation to see synthetic holdout metrics and baseline errors.
6. Download the filtered fleet report as CSV.

## Training and testing

```sh
python train.py
python -m unittest discover -s tests -v
```

Training uses 5,000 synthetic rows; evaluation uses 1,200 separately generated rows with a different seed. ETA targets are simulated from distance, speed and stop-delay assumptions, with noise. Next-hour occupancy targets are generated from the following hour, weekend, rain and traffic, with noise. Baselines are distance/speed and mean training occupancy respectively. MAE and RMSE are in minutes for ETA and percentage points for occupancy. `data/evaluation.json` contains the reproducible example evaluation; values can vary slightly across dependency versions.

**These metrics measure fit to the simulator, not real-world performance.** The model is not validated for operational decisions.

## Data and alert rules

`data/sample_fleet.csv` is a generated example report. Latitude/longitude represent illustrative points, not actual vehicle locations. Traffic index is synthetic (0–1); occupancy is a simulated percentage of capacity. ETA is to the route end, not an individual bus stop. Deviation is the approximate distance to the nearest route segment; it is not road-network map matching.

| Indicator | Rule |
|---|---|
| Moderate congestion | traffic index >= 0.45 and < 0.70 |
| High congestion | traffic index >= 0.70 |
| Route deviation | distance to planned route >= 0.5 km |
| High occupancy | occupancy >= 85% |

## Repository structure

```text
UrbanPulse-AI/
├── app.py                    # Streamlit dashboard
├── urbanpulse.py             # Simulation, ML and alerts
├── train.py                  # Evaluation and example report generation
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── sample_fleet.csv
│   └── evaluation.json
├── tests/test_urbanpulse.py
├── .streamlit/config.toml
└── .github/workflows/tests.yml
```

## Deployment

Push the repository to GitHub and create a Streamlit Community Cloud app with branch `main`, entry point `app.py` and Python 3.12. No secrets are needed. Add your deployed link and screenshots to this README after verifying the dashboard.

## Limitations and future scope

This is a software demonstration, not a live city monitoring service. The simulator does not represent actual roads, travel times, traffic counts, bus schedules or weather. The occupancy model is a demand proxy, not a count forecast. Alert thresholds are illustrative. No camera processing, road damage detection, external GPS integration, mobile app, production backend or automated traffic control is implemented.

Future work could integrate authorized GPS/GTFS feeds, privacy-preserving edge computer vision for traffic density, real-world model validation, stop-level ETA, historical congestion heatmaps, secure APIs, databases and a mobile application. Collect only authorized data and avoid identifying passengers.

## Credits and licensing

Inspired by SIH26124 and the original six-member student team concept. Add the original team members' names and roles with their permission. This reconstructed prototype is not an official hackathon submission. No open-source license is declared; agree on ownership and licensing before distributing or reusing shared team work.
