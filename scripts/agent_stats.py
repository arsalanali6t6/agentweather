"""Numbers for the report's 'agent performance' section.   python scripts/agent_stats.py"""
import pandas as pd
from agentweather import hops

def show(title, df):
    print(f"\n== {title} ==")
    print(df.to_string() if len(df) else "(no data)")

calls, fails, alerts = hops.read("agent_call_log"), hops.read("failure_log"), hops.read("alerts_log")
drift, reports, dec = hops.read("drift_log"), hops.read("weather_reports"), hops.read("agent_decisions")
ledger, feats = hops.read("forecast_ledger"), hops.read("weather_features")

if len(calls):
    g = calls.groupby("agent").agg(calls=("status", "size"), success=("status", lambda s: (s == "ok").mean()),
                                   p50_ms=("latency_ms", "median"), p95_ms=("latency_ms", lambda s: s.quantile(.95)))
    show("LLM calls per agent", g.round(2))
    if len(fails):
        show("LLM failures by error", fails.groupby(["agent", "source", "error"]).size().rename("n").to_frame())
    else:
        show("LLM failures by error", fails)
if len(reports):
    show("Reports by author", reports["source"].value_counts().to_frame("n"))
if len(alerts):
    a = alerts[alerts["metric"] != "none"]
    show("Alerts by metric/level", a.groupby(["metric", "level_name"]).size().rename("n").to_frame())
    show("Alert text source", a["text_source"].value_counts().to_frame("n"))
if len(drift):
    d = drift.groupby(["drift_type", "metric"]).agg(checks=("score", "size"), exceeded=("exceeded", "sum"),
                                                     max_score=("score", "max"))
    show("Drift checks", d.round(3))
    show("Drift actions", drift[drift["exceeded"] == 1]["action"].value_counts().to_frame("n"))

# Alert quality: did the hazard really happen? Compare 24h-ahead forecasts with observations.
if len(ledger) and len(feats):
    l = ledger[ledger["horizon_h"] == 24].copy()
    l["target_ts"] = pd.to_datetime(l["target_ts"], utc=True)
    rows = []
    for t in ["aqi", "temp_c", "precip_mm", "humidity", "uvi", "wind_speed"]:
        x = l[l["metric"] == t][["target_ts", "forecast"]].drop_duplicates("target_ts", keep="last").merge(
            feats[["ts", t]].rename(columns={"ts": "target_ts"}), on="target_ts")
        if len(x):
            rows.append({"metric": t, "pairs": len(x), "MAE": (x.forecast - x[t]).abs().mean(),
                         "bias": (x.forecast - x[t]).mean()})
    show("Live 24h-ahead accuracy (matured forecasts)", pd.DataFrame(rows).round(3))
    thr = {"aqi": 150, "temp_c": 40, "uvi": 8, "wind_speed": 10.8}
    q = []
    for t, th in thr.items():
        x = l[l["metric"] == t][["target_ts", "forecast"]].drop_duplicates("target_ts", keep="last").merge(
            feats[["ts", t]].rename(columns={"ts": "target_ts"}), on="target_ts")
        if len(x):
            pf, ob = x.forecast >= th, x[t] >= th
            q.append({"hazard": f"{t}>={th}", "TP": int((pf & ob).sum()), "FP": int((pf & ~ob).sum()),
                      "FN": int((~pf & ob).sum()), "TN": int((~pf & ~ob).sum())})
    show("Alert quality (hazard threshold hit vs missed)", pd.DataFrame(q))
