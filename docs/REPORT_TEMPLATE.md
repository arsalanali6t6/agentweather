# AgentWeather — Project Report
Arsalan Ali · 10Pearls Shine · Data Sciences · Repo: <url> · Dashboard: <url>

## 1. Summary
One paragraph: what was built, forecast quality vs baseline, how long it has been running live.

## 2. Data sources
Table of OpenWeather / AQICN / Open-Meteo endpoints, variables, frequency, limits (copy §3 of DESIGN.md). Fusion rules. AQI history limitation and how it was handled. Rows collected: raw __, features __, live days __.

## 3. Imputation
Strategy (DESIGN §5). Share of imputed rows: __ %. Longest gap: __ h. Example before/after plot from the EDA tab.

## 4. EDA findings
Per metric: range, diurnal pattern, seasonality, correlations (screenshot from the dashboard). 3–5 insights that drove feature choices.

## 5. Model choices and results
Features, split, models per family and why. Leaderboard table (from `model_metrics`): RMSE/MAE/R² per target and model, naive baseline, champion, beats-baseline. SHAP/LIME findings (top drivers per target).

## 6. Issues and fixes
Numbered list: problem → cause → fix. Seed candidates: AQICN lacks history; OpenWeather free tier lacks UV; Hopsworks read-after-write lag; GitHub cron delays; Windows dependency conflicts; LLM JSON failures; SARIMAX protocol on direct horizon; PSI false positives during seasonal change.

## 7. Agent performance  (numbers from `python scripts/agent_stats.py`)
- **Alert quality**: alerts issued by metric/level; hazard hits vs misses (TP/FP/FN/TN); LLM vs template text share; example alert for each audience.
- **Drift detection**: checks run, events, which features/targets, actions taken (issues opened, retrains), whether retraining improved the score.
- **LLM call failures**: calls, success rate, median/p95 latency, failures by error type, fallback usage, report author split (llm/template).
- **Forecast accuracy live**: matured 24 h-ahead MAE per metric vs validation MAE.

## 8. Limitations and future work
