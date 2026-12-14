"""Hopsworks helpers: login, feature groups, buffered log writing."""
import logging
import os
import uuid
import pandas as pd
from . import config as C

log = logging.getLogger("agentweather.hops")
_project = None

# name -> (primary key, event time, description)
FG_DEFS = {
    "raw_observations": (["city", "ts_key"], "ts", "Fused raw hourly observations (weather + air quality)"),
    "weather_features": (["city", "ts_key"], "ts", "Engineered hourly features + 24h-ahead targets"),
    "forecast_ledger": (["log_id"], "ts", "Every model forecast ever issued"),
    "agent_call_log": (["log_id"], "ts", "Every LLM call: prompt, response, latency, status"),
    "failure_log": (["log_id"], "ts", "Failed LLM calls and agent errors"),
    "drift_log": (["log_id"], "ts", "Data/model drift checks and events"),
    "alerts_log": (["log_id"], "ts", "Alerts issued by the Alert Agent"),
    "agent_decisions": (["log_id"], "ts", "Every decision taken by each agent, with reason"),
    "weather_reports": (["log_id"], "ts", "News-style weather reports"),
    "model_metrics": (["log_id"], "ts", "Per-run, per-target, per-model validation metrics"),
    "explainability": (["log_id"], "ts", "SHAP / LIME feature attributions"),
}


def project():
    global _project
    if _project is None:
        import hopsworks
        kw = {"api_key_value": os.environ["HOPSWORKS_API_KEY"]}
        if os.getenv("HOPSWORKS_PROJECT"):
            kw["project"] = os.environ["HOPSWORKS_PROJECT"]
        _project = hopsworks.login(**kw)
    return _project


def fs():
    return project().get_feature_store()


def get_fg(name):
    pk, et, desc = FG_DEFS[name]
    fg = fs().get_or_create_feature_group(name=name, version=C.FEATURE_GROUP_VERSION, primary_key=pk,
                                          event_time=et, description=desc, online_enabled=False, stream=True)
    fg.stream = True   # write through Hopsworks' materialization job; direct writes fail from outside the cluster
    return fg


def insert(name, df, wait=False):
    if df is None or len(df) == 0:
        return
    if name == "raw_observations":
        from .transform import normalize_raw
        df = normalize_raw(df)
    elif name == "weather_features":
        from .transform import normalize_features
        df = normalize_features(df)
    get_fg(name).insert(df, write_options={"wait_for_job": wait})


def read(name):
    """Whole feature group as a DataFrame (empty frame if it has no data yet)."""
    try:
        df = get_fg(name).read()
    except Exception as e:  # first run: group exists but is empty / not materialised yet
        log.warning("read(%s) failed: %s", name, str(e)[:200])
        return pd.DataFrame()
    if len(df) and "ts" in df:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


class LogBuffer:
    """Collect log rows during a run, write each feature group once at the end."""

    def __init__(self):
        self.rows = {}

    def add(self, fg, **row):
        row.setdefault("log_id", uuid.uuid4().hex)
        row.setdefault("ts", pd.Timestamp.now(tz="UTC"))
        self.rows.setdefault(fg, []).append(row)

    def flush(self):
        for fg, rows in self.rows.items():
            try:
                insert(fg, pd.DataFrame(rows))
            except Exception as e:
                log.error("flush(%s) failed: %s", fg, e)
        self.rows.clear()
