"""Four agents as nodes of ONE LangGraph graph.

  forecast -> alert -> (report, if new alert or daily report due) -> drift

Shared state between runs lives in the Feature Store (forecast_ledger, alerts_log, weather_reports,
drift_log): the Forecast Agent restores it at the start of every run.
Every LLM-backed agent has a deterministic fallback, so a Groq outage never stops the pipeline.
"""
import json
import logging
import uuid
from typing import Any, TypedDict
import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph
from . import config as C, forecast as F, hops, llm, rules
from .aqi import category
from . import drift as D
from .train import load_data

log = logging.getLogger("agentweather.agents")


class Ctx:
    def __init__(self):
        self.run_id = uuid.uuid4().hex[:12]
        self.log = hops.LogBuffer()

    def decide(self, agent, decision, detail=""):
        log.info("[%s] %s %s", agent, decision, detail)
        self.log.add("agent_decisions", run_id=self.run_id, agent=agent, decision=decision, detail=str(detail)[:500])


class State(TypedDict, total=False):
    now: Any
    feats: Any
    wide: Any
    bundle_meta: Any
    prior: dict
    alerts: list
    signature: str
    new_alert: bool
    report: str


# ------------------------------------------------------------------ 1. Forecast Agent
def forecast_agent(s, ctx):
    bundle = F.load_bundle()
    feats = load_data(hops.read("weather_features")).tail(240)
    now = feats["ts"].max()
    age_h = (pd.Timestamp.now(tz="UTC") - now) / pd.Timedelta(hours=1)
    if age_h > 3:
        ctx.decide("forecast", "stale_features", f"latest feature row is {age_h:.1f}h old")
    long = F.predict(bundle, feats)
    long["horizon_h"] = ((long["target_ts"] - now) / pd.Timedelta(hours=1)).round().astype(int)
    for r in long.itertuples():
        ctx.log.add("forecast_ledger", ts=now, run_id=ctx.run_id, target_ts=r.target_ts, metric=r.metric,
                    forecast=float(r.forecast), horizon_h=int(r.horizon_h), model=r.model,
                    model_version=bundle.version)
    ctx.decide("forecast", "issued", f"{len(long)} forecasts, model v{bundle.version}, champions={bundle.meta['champion']}")

    prior = {"alert_sig": None, "last_report": None, "last_drift_action": None}
    a = hops.read("alerts_log")
    if len(a):
        prior["alert_sig"] = a.sort_values("ts")["signature"].iloc[-1]
    r = hops.read("weather_reports")
    if len(r):
        prior["last_report"] = r["ts"].max()
    d = hops.read("drift_log")
    if len(d):
        acted = d[d["action"].str.contains("dispatch:204", na=False)]
        prior["last_drift_action"] = acted["ts"].max() if len(acted) else None
    return {"now": now, "feats": feats, "wide": F.to_wide(long), "bundle_meta": bundle.meta, "prior": prior}


# ------------------------------------------------------------------ 2. Alert Agent
_ALERT_SYS = ("You write weather and air-quality alerts for the public in Karachi, Pakistan. Use ONLY the facts "
              "given; never invent numbers. For each alert write three short messages (max 35 words each) in "
              "plain language: public, sensitive (children, elderly, people with heart/lung conditions, pregnant "
              "women), outdoor_workers. Reply with JSON: {\"alerts\":[{\"metric\":..., \"public\":..., "
              "\"sensitive\":..., \"outdoor_workers\":...}]}")


def _llm_alert_text(ctx, alerts):
    facts = [{k: a[k] for k in ("metric", "level_name", "title", "peak_value", "unit", "peak_local", "start_local",
                                "end_local")} | {"advice_hint": a["template"]} for a in alerts]
    data = llm.parse_json(llm.chat(ctx, "alert", _ALERT_SYS, json.dumps(facts), json_mode=True, max_tokens=900))
    out = {}
    for item in (data or {}).get("alerts", []) if isinstance(data, dict) else []:
        if all(isinstance(item.get(k), str) and len(item[k]) > 10 for k in ("public", "sensitive", "outdoor_workers")):
            out[item.get("metric")] = item
    return out


def alert_agent(s, ctx):
    if "wide" not in s:
        return {}
    alerts = rules.evaluate(s["wide"])
    sig = rules.signature(alerts)
    new = sig != s["prior"]["alert_sig"] and not (sig == "none" and s["prior"]["alert_sig"] is None)
    ctx.decide("alert", "new_alert_set" if new else "unchanged", f"signature={sig} (previous={s['prior']['alert_sig']})")
    if new:
        texts = _llm_alert_text(ctx, alerts) if alerts else {}
        if alerts:
            for a in alerts:
                t = texts.get(a["metric"])
                src = "llm" if t else "template"
                msg = t if t else a["template"]
                ctx.log.add("alerts_log", run_id=ctx.run_id, signature=sig, metric=a["metric"], level=int(a["level"]),
                            level_name=a["level_name"], title=a["title"], peak_value=float(a["peak_value"]),
                            unit=a["unit"], peak_local=a["peak_local"], start_local=a["start_local"],
                            end_local=a["end_local"], public=msg["public"], sensitive=msg["sensitive"],
                            outdoor_workers=msg["outdoor_workers"], text_source=src)
        else:
            ctx.log.add("alerts_log", run_id=ctx.run_id, signature="none", metric="none", level=0,
                        level_name="clear", title="No hazards expected in the next 24 hours", peak_value=0.0,
                        unit="", peak_local="", start_local="", end_local="", public="", sensitive="",
                        outdoor_workers="", text_source="rules")
    return {"alerts": alerts, "signature": sig, "new_alert": bool(new and alerts)}


# ------------------------------------------------------------------ 3. Weather Report Agent
def report_due(s):
    if "wide" not in s:
        return "drift"
    last = s["prior"]["last_report"]
    due = last is None or (s["now"] - last) >= pd.Timedelta(hours=24)
    return "report" if (s.get("new_alert") or due) else "drift"


def _facts(s):
    w, tz = s["wide"], C.TZ_LOCAL
    hi, lo = w["temp_c"].idxmax(), w["temp_c"].idxmin()
    return {"city": C.CITY, "valid_from_local": w.index[0].tz_convert(tz).strftime("%a %d %b %H:%M"),
            "valid_to_local": w.index[-1].tz_convert(tz).strftime("%a %d %b %H:%M"),
            "temp_max_c": round(w["temp_c"].max(), 1), "temp_max_at": hi.tz_convert(tz).strftime("%H:%M"),
            "temp_min_c": round(w["temp_c"].min(), 1), "temp_min_at": lo.tz_convert(tz).strftime("%H:%M"),
            "aqi_peak": round(w["aqi"].max()), "aqi_peak_category": category(w["aqi"].max()),
            "rain_total_mm": round(w["precip_mm"].sum(), 1), "rain_prob_max_pct": round(w["rain_prob"].max()),
            "humidity_range_pct": [round(w["humidity"].min()), round(w["humidity"].max())],
            "uv_peak": round(w["uvi"].max(), 1), "wind_max_kmh": round(w["wind_speed"].max() * 3.6),
            "wind_from": F.cardinal(float(w["wind_dir"].mean())),
            "alerts": [f"{a['level_name']}: {a['title']} (peak {a['peak_value']} {a['unit']} around {a['peak_local']})"
                       for a in s.get("alerts", [])]}


def _template_report(f):
    alerts = ("Active alerts: " + "; ".join(f["alerts"]) + ".") if f["alerts"] else "No weather or air-quality alerts are in force."
    return (f"{f['city']} weather outlook: {f['temp_min_c']}–{f['temp_max_c']}°C\n\n"
            f"Over the next 24 hours ({f['valid_from_local']} to {f['valid_to_local']}, local time) temperatures in "
            f"{f['city']} will range from {f['temp_min_c']}°C around {f['temp_min_at']} to {f['temp_max_c']}°C around "
            f"{f['temp_max_at']}. Air quality is expected to peak at AQI {f['aqi_peak']} ({f['aqi_peak_category']}). "
            f"Rain totals about {f['rain_total_mm']} mm with a maximum rain probability of {f['rain_prob_max_pct']}%. "
            f"Humidity stays between {f['humidity_range_pct'][0]}% and {f['humidity_range_pct'][1]}%, the UV index peaks at "
            f"{f['uv_peak']}, and winds from the {f['wind_from']} reach {f['wind_max_kmh']} km/h. {alerts}")


_REPORT_SYS = ("You are a weather news presenter for a Karachi newspaper. Write a news-style forecast report for the "
               "next 24 hours: one headline line, then 2 short paragraphs (110-170 words in total). Use ONLY the "
               "facts provided and keep every number exactly as given. Mention each active alert and practical advice.")


def report_agent(s, ctx):
    f = _facts(s)
    text = llm.chat(ctx, "report", _REPORT_SYS, json.dumps(f), max_tokens=500)
    ok = bool(text) and len(text) > 300 and C.CITY.lower() in text.lower()
    if not ok:
        if text:
            ctx.log.add("failure_log", run_id=ctx.run_id, agent="report", source="validation", model="",
                        error="report_rejected", detail=text[:300])
        text = _template_report(f)
    src = "llm" if ok else "template"
    ctx.decide("report", "generated", f"source={src}, trigger={'new_alert' if s.get('new_alert') else 'daily'}")
    ctx.log.add("weather_reports", run_id=ctx.run_id, report=text, source=src, alert_signature=s.get("signature", ""))
    return {"report": text}


# ------------------------------------------------------------------ 4. Drift Agent
def drift_agent(s, ctx):
    if "feats" not in s:
        return {}
    meta, feats = s["bundle_meta"], s["feats"]
    rows = []
    for f, v in D.data_drift(meta, feats):
        if not np.isnan(v):
            rows.append(("data", f, v, C.PSI_THRESHOLD))
    ledger = hops.read("forecast_ledger")
    if len(ledger):
        ledger["target_ts"] = pd.to_datetime(ledger["target_ts"], utc=True)
        ledger = ledger[ledger["ts"] >= s["now"] - pd.Timedelta(days=6)]
        for t, ratio, n in D.model_drift(meta, ledger, feats):
            rows.append(("model", t, ratio, C.MODEL_DRIFT_RATIO))
    hits = [r for r in rows if r[2] > r[3]]
    action = "none"
    if hits:
        last = s["prior"]["last_drift_action"]
        cool = last is not None and (s["now"] - last) < pd.Timedelta(hours=C.DRIFT_COOLDOWN_H)
        if cool:
            action = "cooldown_active"
        else:
            body = "\n".join(f"- {k} drift on `{m}`: score {sc:.3f} > threshold {th}" for k, m, sc, th in hits)
            ch = D.notify_team(f"[AgentWeather] drift detected ({len(hits)} signals)", body)
            tr = D.trigger_training("drift: " + ", ".join(sorted({m for _, m, _, _ in hits})[:5]))
            action = f"alert_team({','.join(ch)})+train({tr})"
    ctx.decide("drift", "checked", f"{len(rows)} scores, {len(hits)} over threshold, action={action}")
    for kind, m, sc, th in rows:
        ctx.log.add("drift_log", run_id=ctx.run_id, drift_type=kind, metric=m, score=float(sc), threshold=float(th),
                    exceeded=int(sc > th), action=action if sc > th else "none")
    return {}


# ------------------------------------------------------------------ graph
def _guard(name, fn, ctx):
    def inner(state):
        try:
            return fn(state, ctx)
        except Exception as e:
            log.exception("agent %s crashed", name)
            ctx.log.add("failure_log", run_id=ctx.run_id, agent=name, source="agent", model="",
                        error=type(e).__name__, detail=str(e)[:300])
            ctx.decide(name, "crashed", f"{type(e).__name__}: {e}")
            return {}
    return inner


def build_graph(ctx):
    g = StateGraph(State)
    for name, fn in [("forecast", forecast_agent), ("alert", alert_agent), ("report", report_agent),
                     ("drift", drift_agent)]:
        g.add_node(name, _guard(name, fn, ctx))
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", report_due, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()
