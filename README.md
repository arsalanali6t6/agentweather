# AgentWeather

Serverless 24-hour forecasting of **AQI, temperature, precipitation (mm + rain probability), humidity, UV index and wind (speed + direction)** for Karachi, with a four-agent LangGraph layer (Forecast, Alert, Weather Report, Drift), full logging in the Hopsworks Feature Store, GitHub Actions automation and a Streamlit dashboard.

Design details: [`docs/DESIGN.md`](docs/DESIGN.md) · Report skeleton: [`docs/REPORT_TEMPLATE.md`](docs/REPORT_TEMPLATE.md)

```
OpenWeather + AQICN + Open-Meteo ──► feature pipeline (hourly) ──► Hopsworks Feature Store
                                                                        │
                    training (daily / on drift) ◄───────────────────────┤
                         │  SARIMAX · Ridge · RF · LSTM vs naive        │
                         ▼                                              ▼
                  Model Registry ──► LangGraph: Forecast → Alert → Report → Drift ──► logs (ledger, calls, failures, drift)
                                                                        │
                                                         Streamlit dashboard (reads the store)
```

## 1. One-time setup (Windows, PowerShell, VS Code)

You need Python **3.11** (not 3.12+/3.14: PyTorch/Hopsworks wheels).

```powershell
cd agentweather
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass     # only for this window
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install "hopsworks[python]>=4.2"           # first, so it fixes protobuf/pandas versions
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pip install -e .
```

### API keys (all free)

| Service | Where | Notes |
|---|---|---|
| OpenWeather | https://home.openweathermap.org/api_keys | Free plan: current weather + air pollution (current/history/forecast). A new key can take up to ~2 h to activate. |
| AQICN | https://aqicn.org/data-platform/token/ | Instant by email. |
| Hopsworks | https://app.hopsworks.ai → Account settings → API keys | Free serverless project. Create a key with Project + Feature Store + Model Registry + Jobs scopes. |
| Groq | https://console.groq.com/keys | Free LLM API. |
| Open-Meteo | none | Supplies UV and weather history. |

```powershell
copy .env.example .env      # fill it in, then load it into this terminal:
Get-Content .env | ForEach-Object { if ($_ -match '^\s*([^#=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process') } }
python scripts/check_keys.py       # every line must say OK; it also lists Karachi AQICN stations
```

If `check_keys` lists stations, pick the best one (e.g. a US Consulate / city monitor) and put `AQICN_STATION=@<uid>` in `.env`.

## 2. Build the data and models (run once, in order)

```powershell
pytest -q                                   # sanity: 6 tests, no network needed
python -m agentweather.backfill --days 90   # 90 days of history -> raw_observations + weather_features
python -m agentweather.train                # trains 5 model types per target, registers the champion bundle
python -m agentweather.feature_pipeline     # one live hourly run
python -m agentweather.run_agents           # forecast -> alerts -> report -> drift, all logged
```

Check in the Hopsworks UI (Feature Store → Feature Groups) that these exist: `raw_observations`, `weather_features`, `forecast_ledger`, `agent_call_log`, `failure_log`, `alerts_log`, `weather_reports`, `drift_log`, `agent_decisions`, `model_metrics`, `explainability`; and under Model Registry: `agentweather_forecaster`.

Run the dashboard locally:

```powershell
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py          # needs HOPSWORKS_API_KEY in the environment
```

## 3. Automate (GitHub Actions)

1. Create a **public** GitHub repo (unlimited Actions minutes) and push this folder. `.env` is git-ignored.
2. Repo → Settings → Secrets and variables → Actions → add secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `GROQ_API_KEY` (optional `TEAM_WEBHOOK_URL`). Optional variable: `AQICN_STATION`.
3. Repo → Settings → Actions → General → Workflow permissions → *Read and write permissions*.
4. Actions tab → enable workflows. Run **hourly-pipeline** and **train** once manually (*Run workflow*) and confirm they are green.

Schedules: `hourly-pipeline` every hour (features + agents), `train` daily 02:30 Karachi time and whenever the Drift Agent dispatches it.

## 4. Deploy the dashboard (free)

https://share.streamlit.io → New app → your repo, branch `main`, main file `dashboard/app.py`, Advanced settings → Python 3.11 and Secrets:

```toml
HOPSWORKS_API_KEY = "..."
HOPSWORKS_PROJECT = "..."
```

Streamlit Cloud installs `dashboard/requirements.txt` (it lives next to `app.py`). Make the app public (Share → *Public*), then put the URL in the top of this README and in the submission form.

## 5. Before you submit

- [ ] Hourly workflow ran green for several days; `forecast_ledger` has days of rows
- [ ] Dashboard URL opens in a private window without login
- [ ] `python scripts/agent_stats.py` numbers pasted into the report (`docs/REPORT_TEMPLATE.md` → `docs/REPORT.md`)
- [ ] At least one failed LLM call and one drift event are visible (test by temporarily setting a bad `GROQ_API_KEY` in a manual run; restore it afterwards)
- [ ] No secrets in git history (`git log -p | findstr /i key`)

## Troubleshooting

| Symptom | Fix |
|---|---|
| `401` from OpenWeather | key not active yet (wait up to 2 h) |
| `hopsworks.login` hangs/fails | wrong key scopes or project name; set `HOPSWORKS_PROJECT` |
| `protobuf` / `pandas` conflict on install | install `hopsworks[python]` first, in a fresh venv |
| Features FG read returns empty right after insert | materialisation job still running; pipelines use `wait_for_job=True`, wait 1-2 min and retry |
| `raw_observations is empty` | run `agentweather.backfill` first |
| LLM model not found | models get retired; set `GROQ_MODEL` / `GROQ_FALLBACK_MODEL` (list: `check_keys.py`) |
| Scheduled workflow didn't run | GitHub delays/skips crons on busy hours; use *Run workflow* to catch up (gaps are imputed) |
