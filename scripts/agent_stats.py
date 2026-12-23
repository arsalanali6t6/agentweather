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

# ---- live accuracy and alert quality: ALL forecast horizons (1-24 h), matured against observations
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uvi", "wind_speed"]
HAZARDS = {"aqi": 150, "temp_c": 40, "uvi": 8, "wind_speed": 10.8}
if len(ledger) and len(feats):
    led = ledger.copy()
    led["ts"] = pd.to_datetime(led["ts"], utc=True).dt.as_unit("ns")
    led["target_ts"] = pd.to_datetime(led["target_ts"], utc=True).dt.as_unit("ns")
    obs = feats.copy()
    obs["ts"] = pd.to_datetime(obs["ts"], utc=True).dt.as_unit("ns")
    obs = obs.drop_duplicates("ts", keep="last")

    def pairs(metric):
        x = led[led["metric"] == metric][["ts", "target_ts", "forecast", "horizon_h"]]
        x = x.drop_duplicates(["ts", "target_ts"], keep="last")          # same run written twice
        o = obs[["ts", metric]].rename(columns={"ts": "target_ts", metric: "actual"})
        return x.merge(o, on="target_ts", how="inner")

    acc, bucket, qual = [], [], []
    for t in METRICS:
        x = pairs(t)
        if not len(x):
            continue
        err = x["forecast"] - x["actual"]
        acc.append({"metric": t, "pairs": len(x), "MAE": err.abs().mean(),
                    "RMSE": (err ** 2).mean() ** 0.5, "bias": err.mean()})
        b = pd.cut(x["horizon_h"], [0, 6, 12, 18, 24], labels=["1-6h", "7-12h", "13-18h", "19-24h"])
        row = {"metric": t}
        row.update(err.abs().groupby(b, observed=False).mean().round(3).to_dict())
        bucket.append(row)
        if t in HAZARDS:
            pf, ob = x["forecast"] >= HAZARDS[t], x["actual"] >= HAZARDS[t]
            tp, fp, fn, tn = int((pf & ob).sum()), int((pf & ~ob).sum()), int((~pf & ob).sum()), int((~pf & ~ob).sum())
            qual.append({"hazard": f"{t}>={HAZARDS[t]}", "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "precision": round(tp / (tp + fp), 2) if tp + fp else None,
                         "recall": round(tp / (tp + fn), 2) if tp + fn else None})
    show("Live accuracy, all horizons (matured forecasts)", pd.DataFrame(acc).round(3))
    show("MAE by forecast horizon", pd.DataFrame(bucket))
    show("Alert quality (hazard threshold hit vs missed)", pd.DataFrame(qual))
