# Setup guide

Everything needed to run AgentWeather from scratch (Windows instructions; macOS/Linux users replace the `.bat` file with `export` lines).

## 1. Prerequisites
- Python **3.11** (not 3.12+)
- Git and VS Code
- Free accounts: [OpenWeather](https://home.openweathermap.org/api_keys), [AQICN](https://aqicn.org/data-platform/token/), [Hopsworks](https://app.hopsworks.ai), [Groq](https://console.groq.com/keys), GitHub, [Streamlit Community Cloud](https://share.streamlit.io)

## 2. Environment
```
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install "hopsworks[python]>=4.2"
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e .
pytest -q
```
Install `hopsworks` first so it pins compatible protobuf/pandas versions. `pytest` should report 8 passed.

## 3. Credentials
Create `setenv.bat` in the project root (it is git-ignored, never commit it):
```
@echo off
set HOPSWORKS_API_KEY=...
set HOPSWORKS_PROJECT=...
set OPENWEATHER_API_KEY=...
set AQICN_TOKEN=...
set AQICN_STATION=@11790
set GROQ_API_KEY=...
set GROQ_MODEL=openai/gpt-oss-120b
set GROQ_FALLBACK_MODEL=openai/gpt-oss-20b
echo Keys loaded
```
Load it in every new terminal with `setenv.bat`, then verify everything:
```
python scripts/check_keys.py
```
`AQICN_STATION=@11790` pins the Karachi US Consulate station. New OpenWeather keys can take up to 2 hours to activate. Groq retires model names from time to time: list the current ones with `check_keys.py` and update `GROQ_MODEL` if needed.

## 4. Build data and models (run once, in order)
```
python -m agentweather.backfill --days 90
python -m agentweather.train
python -m agentweather.feature_pipeline
python -m agentweather.run_agents
```
Backfill and each Hopsworks write take a few minutes because writes go through a Hopsworks materialization job. Log tables fill a few minutes after `run_agents` finishes.

Run the dashboard locally:
```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

## 5. GitHub automation
1. Push the repository to GitHub (public repositories get unlimited Actions minutes).
2. **Settings → Secrets and variables → Actions → Secrets**: add `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY`.
3. **Variables** tab: add `AQICN_STATION` = `@11790`.
4. **Settings → Actions → General → Workflow permissions**: *Read and write permissions*.
5. **Actions** tab: run **train**, then **hourly-pipeline**, once manually. After that the hourly pipeline runs on its own and training runs daily.

## 6. Dashboard deployment
1. [share.streamlit.io](https://share.streamlit.io) → **Create app** → repo `arsalanali6t6/agentweather`, branch `main`, file `dashboard/app.py`.
2. Advanced settings: Python 3.11 and secrets:
   ```toml
   HOPSWORKS_API_KEY = "..."
   HOPSWORKS_PROJECT = "..."
   ```
3. Deploy, then **Share → Public**.

## 7. Troubleshooting
| Symptom | Fix |
|---|---|
| `delta library is not installed` | `pip install deltalake` |
| `HDFS ... RPC listener disconnected` | writes must go through the materialization job: `fg.stream = True` in `hops.get_fg` (already set) |
| `Subject not found` / schema errors on an old table | delete the feature group and rerun the backfill |
| `humidity ... has the wrong type` | numeric types differ between backfill and live rows; `normalize_raw` / `normalize_features` in `hops.insert` fix this |
| `Given endog does not have an index that extends...` | SARIMAX needs nanosecond timestamps (handled in `models.hourly_series`) |
| `401` from OpenWeather | key not active yet, wait up to 2 hours |
| AQI shows another city | set `AQICN_STATION` |
| Groq model not found | update `GROQ_MODEL` / `GROQ_FALLBACK_MODEL` |
| "No delta logs found" right after a run | the background write job is still running; retry in a few minutes |
| Scheduled workflow did not start | GitHub delays crons; use **Run workflow**, gaps are imputed |
