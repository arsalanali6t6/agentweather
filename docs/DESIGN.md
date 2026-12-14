# AgentWeather — System design

## 1. Goal and scope
24-hour-ahead forecast for Karachi (24.8607 N, 67.0011 E) of six metrics: AQI, temperature, precipitation (mm and rain probability), humidity, UV index, wind (speed and direction). Fully automated, serverless, explainable, monitored.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Sources
    OW[OpenWeather\nweather + air pollution]
    AQ[AQICN\nstation AQI]
    OM[Open-Meteo\nUV + weather history]
  end
  subgraph GH[GitHub Actions]
    H[hourly-pipeline]
    T[train daily + on drift]
  end
  subgraph HW[Hopsworks]
    RAW[(raw_observations)]
    FEAT[(weather_features)]
    LOGS[(ledger / calls / failures / drift / alerts / reports / decisions)]
    REG[[Model Registry]]
  end
  OW --> H
  AQ --> H
  OM --> H
  H -->|fuse, impute, features| RAW --> FEAT
  FEAT --> T --> REG
  T --> LOGS
  REG --> G
  FEAT --> G
  subgraph G[LangGraph - one run per hour]
    F[Forecast Agent] --> A[Alert Agent] --> R[Weather Report Agent] --> D[Drift Agent]
    A -.no new alert,\nreport not due.-> D
  end
  G --> LOGS
  D -->|drift over threshold| T
  D -->|GitHub issue / webhook| TEAM((Team))
  LOGS --> UI[Streamlit dashboard]
  FEAT --> UI
```

## 3. Data sources and fusion

| Source | Used for | Free-tier fit |
|---|---|---|
| OpenWeather `/weather` | temperature, humidity, pressure, wind speed/direction, clouds, rain 1h | yes |
| OpenWeather `/air_pollution` (+ `/history`) | PM2.5, PM10, O3, NO2, SO2, CO now and hourly history | yes (history from late 2020) |
| AQICN `/feed/geo:lat;lon` | station-measured US-EPA AQI | yes (no history endpoint) |
| Open-Meteo `/v1/forecast` (`past_days` ≤ 92) | UV index (not in OpenWeather free tier), weather history for backfill, second source for averaging | yes, no key |

Fusion rules (one record per hour): temperature/humidity/pressure/wind = mean of OpenWeather and Open-Meteo (wind direction: circular mean); precipitation = OpenWeather first, Open-Meteo fallback; UV = Open-Meteo; AQI = AQICN if available else PM-based AQI computed from OpenWeather pollutants; **both AQI variants are stored as separate columns** (`aqi_aqicn`, `aqi_owm`) and `aqi` is the fused target series. Source-availability flags (`src_*`) are stored per row.

Known limitation (state it in the report): AQICN has no history, so backfilled AQI is OpenWeather-derived and live AQI is AQICN. As hourly data accumulates, retraining sees more AQICN-sourced rows. `aqi_owm` stays a feature so the model can learn the offset.

## 4. Feature Store schema

| Feature group | Key | Content |
|---|---|---|
| `raw_observations` | city, ts_key | fused raw record + source flags |
| `weather_features` | city, ts_key | base metrics, time features (local hour, dow, month, sin/cos), rate-of-change (`_d1`, `_d3`), rolling means (`_ma3/6/24`), 24h max/sum, 24h lags, `imputed` flag, `target_*` (value 24h ahead; NaN for the newest 24 rows) |
| `forecast_ledger` | log_id | run, issue time, target time, metric, forecast, horizon, model, model version |
| `agent_call_log` | log_id | agent, model, prompt, response, latency, status, error |
| `failure_log` | log_id | failed LLM calls, rejected outputs, agent crashes |
| `drift_log` | log_id | type (data/model), metric, score, threshold, exceeded, action |
| `alerts_log`, `weather_reports`, `agent_decisions` | log_id | alerts per audience, reports, every agent decision with reason |
| `model_metrics`, `explainability` | log_id | per-model RMSE/MAE/R² vs naive; SHAP global + LIME local |

## 5. Imputation (documented strategy)
Hourly grid → time-interpolate gaps ≤ 6 h → median of the same local hour-of-day → column median; precipitation gaps = 0. Every row that needed any fill has `imputed = 1`; the share is reported in the EDA tab.

## 6. Modelling
Direct forecasting: row *t* predicts the observation at *t+24h*. The newest 24 rows have no target, so their predictions are the forecast for the next 24 hours (this is exactly "use the newest 24 hours for forecasting only").

Targets: `aqi, temp_c, precip_mm, rain_event, humidity, uvi, wind_speed, wind_sin, wind_cos` (rain probability = forecast of the 0/1 rain event; wind direction = atan2(sin, cos)).

Model families per target: naive baseline (value 24 h ago), **SARIMAX** (statistical), **Ridge** and **Random Forest** (classical ML), **LSTM** (PyTorch, 24 h input window, multi-task). Time-based split: last 14 days (or 20 %) validation. Metrics: RMSE, MAE, R². SARIMAX is validated with daily origins so it sees the same information limits as the direct models. Champion per target = lowest validation RMSE; model-level `score` = mean(champion RMSE / naive RMSE) (< 1 beats the baseline). A new bundle is registered **only if its score is lower than the registered best**.

## 7. Agents (one LangGraph graph; state restored from the Feature Store)
1. **Forecast Agent** — loads best bundle and latest features, writes 216 ledger rows (9 targets × 24 h), restores prior state (last alert signature, last report time, last drift action).
2. **Alert Agent** — fixed rules (table below) → alerts; the LLM writes three audience texts (public, sensitive groups, outdoor workers) as JSON; template fallback per alert if the LLM fails or returns invalid JSON. Alerts are stored only when the alert set changes (signature = metric:level pairs).
3. **Weather Report Agent** — runs when the alert set changed or the last report is ≥ 24 h old. LLM news report from computed facts; validated (length, city name); template fallback.
4. **Drift Agent** — every hour. *Data drift*: PSI of the last 7 days of key features vs training quantile bins (threshold 0.25). *Model drift*: MAE of matured 24h-ahead forecasts (last 72 h) vs validation MAE (ratio > 1.5, ≥ 24 pairs). On exceedance and no action in the last 24 h: open a GitHub issue (and webhook if set) and dispatch `train.yml`.

LLM layer: Groq primary model → Groq fallback model → deterministic template. Every attempt is logged; failures also go to `failure_log`. Agent nodes are guarded: a crashing agent is logged and the run continues.

### Alert rules (fixed)
| Metric | Advisory | Warning | Severe |
|---|---|---|---|
| AQI | ≥ 101 | ≥ 151 | ≥ 201 |
| Temperature | ≥ 35 °C (or ≤ 10) | ≥ 40 °C (or ≤ 5) | ≥ 45 °C |
| Precipitation | ≥ 2.5 mm/h or prob ≥ 70 % | ≥ 7.6 mm/h | ≥ 15 mm/h |
| Humidity | ≥ 85 % & ≥ 30 °C, or ≤ 20 % | ≥ 90 % & ≥ 34 °C | — |
| UV index | ≥ 6 | ≥ 8 | ≥ 11 |
| Wind | ≥ 10.8 m/s (39 km/h) | ≥ 17.2 m/s | ≥ 24.5 m/s |

## 8. CI/CD
`hourly-pipeline` (cron `7 * * * *`): feature pipeline then agents. `train` (daily 21:30 UTC, plus `workflow_dispatch` from the Drift Agent). `tests` on every push.

## 9. Dashboard
Five tabs: Forecast (report + six metric charts with observed history), Agent activity (alerts by audience, decisions, LLM stats), EDA (per-metric series, distribution, diurnal box plot, correlations, imputation share), Explainability (SHAP + LIME per target), Monitoring (leaderboard vs naive, drift curves and events, failed agent calls).

## 10. Risks and mitigations
| Risk | Mitigation |
|---|---|
| API downtime / gaps | per-source try/except, imputation, flags, next run rewrites last 72 h |
| LLM outage / bad output | model fallback → validated template; failures logged and shown |
| Cron skipped | idempotent upserts keyed on (city, hour); gaps imputed |
| Source mismatch in AQI history | separate columns, documented, retraining on accumulating live data |
| Seasonal drift (short history) | drift agent + daily retrain; registry only replaces on improvement |
| Secrets | GitHub/Streamlit secrets only; `.env` git-ignored |
