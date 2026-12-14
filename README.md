<div align="center">

# 🌦️ AgentWeather

**Serverless 24-hour weather & air-quality forecasting for Karachi, powered by a team of LangGraph agents.**

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://agentweather-arsalan6t6.streamlit.app/)
[![Hourly Pipeline](https://github.com/arsalanali6t6/agentweather/actions/workflows/hourly.yml/badge.svg)](https://github.com/arsalanali6t6/agentweather/actions/workflows/hourly.yml)
[![Training](https://github.com/arsalanali6t6/agentweather/actions/workflows/train.yml/badge.svg)](https://github.com/arsalanali6t6/agentweather/actions/workflows/train.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Hopsworks](https://img.shields.io/badge/Feature%20Store-Hopsworks-1EB182)
![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)

### 👉 [**Open the live dashboard**](https://agentweather-arsalan6t6.streamlit.app/)

![Dashboard overview](docs/images/01-forecast.png)

</div>

---

## Overview

AgentWeather forecasts **six metrics 24 hours ahead** for Karachi, fully automated and with no servers to manage:

| Metric | Output |
|---|---|
| Air Quality | US-EPA AQI |
| Temperature | °C |
| Precipitation | mm per hour **and** rain probability |
| Humidity | % |
| UV Index | index |
| Wind | speed (km/h) **and** direction |

Every hour a GitHub Actions job collects fresh data, stores it in a **Hopsworks Feature Store**, and runs a **LangGraph** graph of four agents that forecast, raise alerts, write a news-style weather report and watch for drift. Everything the agents do is logged and visible on the dashboard.

## Screenshots

| Forecast & report | Agent activity |
|---|---|
| ![Forecast](docs/images/01-forecast.png) | ![Agent activity](docs/images/02-agent-activity.png) |

| Exploratory data analysis | Explainability (SHAP / LIME) |
|---|---|
| ![EDA](docs/images/03-eda.png) | ![Explainability](docs/images/04-explainability.png) |

| Model leaderboard & drift monitoring | GitHub Actions automation |
|---|---|
| ![Monitoring](docs/images/05-monitoring.png) | ![Actions](docs/images/06-actions.png) |

## Key features

- **End-to-end ML pipeline**: hourly ingestion, fusion of three data sources, documented imputation, engineered time/rolling/rate-of-change features, historical backfill.
- **Four model families per metric**: naive baseline, SARIMAX, Ridge, Random Forest and an LSTM (PyTorch), compared with RMSE, MAE and R² on a time-based split.
- **Safe model promotion**: a newly trained model replaces the current one in the Model Registry only if it scores better.
- **Agentic layer** (LangGraph) with shared state restored from the Feature Store between runs:
  - **Forecast Agent**: 24-hour forecast for all targets, saved to a forecast ledger.
  - **Alert Agent**: fixed hazard rules plus LLM-written messages for the general public, sensitive groups and outdoor workers.
  - **Weather Report Agent**: news-style report after a new alert and once a day.
  - **Drift Agent**: data drift (PSI) and model drift (live error vs validation error); opens a GitHub issue and triggers retraining.
- **Resilient by design**: every LLM call has a model fallback and a deterministic template fallback; one failing agent never stops the pipeline.
- **Full observability**: forecast ledger, LLM call log (prompt, response, latency, status), failure log, drift log and an agent decision log, all in the Feature Store.
- **Explainable**: SHAP (global) and LIME (local) attributions per target.
- **Automated CI/CD**: hourly pipeline, daily training, drift-triggered training, unit tests on every push.

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    OW[OpenWeather]
    AQ[AQICN]
    OM[Open-Meteo]
  end
  subgraph GH[GitHub Actions]
    H[Hourly pipeline]
    T[Training: daily + on drift]
  end
  subgraph HW[Hopsworks]
    RAW[(raw_observations)]
    FEAT[(weather_features)]
    LOGS[(ledger / call log / failures / drift / alerts / reports)]
    REG[[Model Registry]]
  end
  OW --> H
  AQ --> H
  OM --> H
  H --> RAW --> FEAT
  FEAT --> T --> REG
  subgraph G[LangGraph - runs every hour]
    F[Forecast Agent] --> A[Alert Agent] --> R[Weather Report Agent] --> D[Drift Agent]
  end
  REG --> F
  FEAT --> F
  G --> LOGS
  D -->|drift detected| T
  D -->|GitHub issue| TEAM((Team))
  LOGS --> UI[Streamlit dashboard]
  FEAT --> UI
```

## Data sources

| Source | Used for |
|---|---|
| [OpenWeather](https://openweathermap.org/api) | temperature, humidity, pressure, wind, cloud cover, rain, pollutant concentrations |
| [AQICN](https://aqicn.org/api/) | station-measured AQI (Karachi US Consulate) |
| [Open-Meteo](https://open-meteo.com/) | UV index and weather history for the backfill |

Sources are fused into one record per hour (averaging, source priority, or kept as separate columns). Gaps are imputed with a documented strategy and flagged. Details in [`docs/DESIGN.md`](docs/DESIGN.md).

## Results

First training run (336 validation hours, time-based split):

| | |
|---|---|
| Model-level score (mean of champion RMSE ÷ naive RMSE) | **0.79**, i.e. about 21 % lower error than the "same as 24 h ago" baseline |
| Champions | SARIMAX (AQI, temperature, precipitation, rain probability, humidity, wind speed), Random Forest (UV), LSTM (wind direction sin), Ridge (wind direction cos) |

The score and per-metric comparison update after every training run on the dashboard's **Monitoring** tab.

## Repository structure

```
agentweather/
├── src/agentweather/
│   ├── sources.py            # OpenWeather / AQICN / Open-Meteo clients
│   ├── transform.py          # fusion, imputation, features, targets
│   ├── feature_pipeline.py   # hourly pipeline
│   ├── backfill.py           # historical backfill
│   ├── models.py, train.py   # SARIMAX / Ridge / RF / LSTM, evaluation, registry
│   ├── forecast.py           # inference
│   ├── agents.py             # the 4 LangGraph agents
│   ├── rules.py, llm.py, drift.py
│   └── hops.py               # Hopsworks helpers and log buffer
├── dashboard/app.py          # Streamlit app
├── .github/workflows/        # hourly-pipeline, train, tests
├── scripts/                  # check_keys.py, agent_stats.py
├── tests/                    # pytest suite
└── docs/                     # design, setup guide, report
```

## Quick start

```bash
git clone https://github.com/arsalanali6t6/agentweather.git
cd agentweather
python -m venv .venv            # Python 3.11
pip install "hopsworks[python]>=4.2" deltalake
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e .
pytest -q                       # 8 tests, no network needed
```

Then set your API keys and run, in order: `backfill` → `train` → `feature_pipeline` → `run_agents`.
The complete step-by-step guide (keys, Windows notes, GitHub secrets, dashboard deployment, troubleshooting) is in **[`docs/SETUP.md`](docs/SETUP.md)**.

## Documentation

- [`docs/DESIGN.md`](docs/DESIGN.md): architecture, schemas, imputation, modelling, alert rules, drift definition, risks
- [`docs/SETUP.md`](docs/SETUP.md): installation, configuration, deployment, troubleshooting
- [`docs/REPORT.md`](docs/REPORT.md): project report (data sources, imputation, models, issues and fixes, agent performance)

## Tech stack

Python 3.11 · pandas · scikit-learn · statsmodels · PyTorch · SHAP · LIME · LangGraph · Groq LLM API · Hopsworks (Feature Store and Model Registry) · GitHub Actions · Streamlit · Plotly

## Limitations

- AQICN has no history endpoint, so backfilled AQI is derived from OpenWeather PM2.5/PM10 while live AQI comes from the AQICN station; as live data accumulates, retraining relies more on measured values.
- Only a few months of history are available at launch, so seasonal drift is expected and monitored by the Drift Agent.
- GitHub may delay scheduled workflows by a few minutes; missed hours are imputed.

## Author

**Arsalan Ali** · [GitHub @arsalanali6t6](https://github.com/arsalanali6t6)
Built as the Data Sciences project for the 10Pearls Shine program.
