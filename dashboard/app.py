"""AgentWeather dashboard (Streamlit). Reads everything from the Hopsworks Feature Store."""
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AgentWeather · Karachi", page_icon="🌦️", layout="wide")
for k in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"):
    if k not in os.environ and k in st.secrets:
        os.environ[k] = st.secrets[k]
TZ, VER = "Asia/Karachi", 1


@st.cache_resource(show_spinner="Connecting to Hopsworks…")
def _fs():
    import hopsworks
    kw = {"api_key_value": os.environ["HOPSWORKS_API_KEY"]}
    if os.getenv("HOPSWORKS_PROJECT"):
        kw["project"] = os.environ["HOPSWORKS_PROJECT"]
    return hopsworks.login(**kw).get_feature_store()


@st.cache_data(ttl=600, show_spinner=False)
def load(name):
    try:
        df = _fs().get_feature_group(name, version=VER).read()
    except Exception:
        return pd.DataFrame()
    for c in ("ts", "target_ts"):
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df.sort_values("ts") if "ts" in df else df


def local(s):
    return s.dt.tz_convert(TZ)


feats, ledger = load("weather_features"), load("forecast_ledger")
alerts, reports = load("alerts_log"), load("weather_reports")
calls, fails, drift = load("agent_call_log"), load("failure_log"), load("drift_log")
mets, expl, decisions = load("model_metrics"), load("explainability"), load("agent_decisions")

st.title("🌦️ AgentWeather — Karachi 24-hour forecast")
if ledger.empty:
    st.warning("No forecasts yet. Run the backfill, training and the hourly pipeline first.")
    st.stop()

issued = ledger["ts"].max()
cur = ledger[ledger["ts"] == issued].drop_duplicates(["target_ts", "metric"], keep="last")
w = cur.pivot(index="target_ts", columns="metric", values="forecast").sort_index()
w["rain_prob"] = (w["rain_event"] * 100).clip(0, 100)
w["wind_dir"] = (np.degrees(np.arctan2(w["wind_sin"], w["wind_cos"])) + 360) % 360
w["wind_kmh"] = w["wind_speed"] * 3.6
hist = feats.dropna(subset=["aqi"]).tail(48) if not feats.empty else pd.DataFrame()
st.caption(f"Forecast issued {issued.tz_convert(TZ):%a %d %b %H:%M} PKT · model v{cur['model_version'].iloc[0]}")

tabs = st.tabs(["Forecast", "Agent activity", "EDA", "Explainability", "Monitoring"])

# ---------------------------------------------------------------- Forecast
with tabs[0]:
    if not reports.empty:
        r = reports.iloc[-1]
        with st.container(border=True):
            st.subheader("Weather report")
            st.write(r["report"])
            st.caption(f"{r['ts'].tz_convert(TZ):%a %H:%M} · written by {r['source']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak AQI", f"{w['aqi'].max():.0f}")
    c2.metric("Temp range °C", f"{w['temp_c'].min():.0f}–{w['temp_c'].max():.0f}")
    c3.metric("Rain total", f"{w['precip_mm'].sum():.1f} mm")
    c4.metric("Peak UV", f"{w['uvi'].max():.1f}")

    def line(col, title, y, color):
        fig = go.Figure()
        if not hist.empty and col in hist:
            fig.add_scatter(x=local(hist["ts"]), y=hist[col], name="observed", line=dict(color="#9aa0a6"))
        fig.add_scatter(x=w.index.tz_convert(TZ), y=w[y], name="forecast", line=dict(color=color, width=3))
        fig.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
        return fig

    a, b = st.columns(2)
    fig = line("aqi", "Air Quality Index (US EPA)", "aqi", "#d93025")
    for lo, hi, col in [(0, 50, "green"), (50, 100, "gold"), (100, 150, "orange"), (150, 200, "red"), (200, 300, "purple")]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=col, opacity=0.06, line_width=0)
    a.plotly_chart(fig, use_container_width=True)
    b.plotly_chart(line("temp_c", "Temperature (°C)", "temp_c", "#e8710a"), use_container_width=True)
    a, b = st.columns(2)
    fig = go.Figure()
    fig.add_bar(x=w.index.tz_convert(TZ), y=w["precip_mm"], name="precip (mm/h)", marker_color="#1a73e8")
    fig.add_scatter(x=w.index.tz_convert(TZ), y=w["rain_prob"], name="rain probability (%)", yaxis="y2",
                    line=dict(color="#174ea6"))
    fig.update_layout(title="Precipitation & rain probability", height=300, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis2=dict(overlaying="y", side="right", range=[0, 100]), legend=dict(orientation="h"))
    a.plotly_chart(fig, use_container_width=True)
    b.plotly_chart(line("humidity", "Relative humidity (%)", "humidity", "#12b5cb"), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(line("uvi", "UV index", "uvi", "#f9ab00"), use_container_width=True)
    fig = go.Figure(go.Scatter(x=w.index.tz_convert(TZ), y=w["wind_kmh"], mode="lines+markers",
                               marker=dict(size=10, symbol="arrow", angle=(w["wind_dir"] + 180) % 360,
                                           color="#188038"), line=dict(color="#188038"),
                               hovertext=[f"from {d:.0f}°" for d in w["wind_dir"]]))
    fig.update_layout(title="Wind speed (km/h) · arrows show direction of travel", height=300,
                      margin=dict(l=10, r=10, t=40, b=10))
    b.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- Agent activity
with tabs[1]:
    st.subheader("Current alerts")
    if alerts.empty:
        st.info("No alert history yet.")
    else:
        sig = alerts["signature"].iloc[-1]
        cur_a = alerts[alerts["signature"] == sig].drop_duplicates("metric", keep="last")
        if sig == "none":
            st.success("No hazards expected in the next 24 hours.")
        for _, a in cur_a.iterrows():
            icon = {"severe": "🟥", "warning": "🟧", "advisory": "🟨"}.get(a["level_name"], "⬜")
            with st.expander(f"{icon} {a['title']} — peak {a['peak_value']} {a['unit']} ({a['peak_local']})", expanded=True):
                st.markdown(f"**General public:** {a['public']}\n\n**Sensitive groups:** {a['sensitive']}\n\n"
                            f"**Outdoor workers:** {a['outdoor_workers']}")
                st.caption(f"text by {a['text_source']}")
    c1, c2, c3 = st.columns(3)
    if not calls.empty:
        ok = (calls["status"] == "ok").mean()
        c1.metric("LLM calls logged", len(calls))
        c2.metric("Success rate", f"{ok:.0%}")
        c3.metric("Median latency", f"{calls['latency_ms'].median():.0f} ms")
    st.subheader("Agent decisions")
    if not decisions.empty:
        d = decisions.tail(40).sort_values("ts", ascending=False).copy()
        d["ts"] = local(d["ts"]).dt.strftime("%a %H:%M")
        st.dataframe(d[["ts", "agent", "decision", "detail"]], hide_index=True, use_container_width=True)
    st.subheader("Alert history")
    if not alerts.empty:
        h = alerts.sort_values("ts", ascending=False).head(50).copy()
        h["ts"] = local(h["ts"]).dt.strftime("%d %b %H:%M")
        st.dataframe(h[["ts", "metric", "level_name", "title", "peak_value", "text_source"]], hide_index=True,
                     use_container_width=True)

# ---------------------------------------------------------------- EDA
with tabs[2]:
    if feats.empty:
        st.info("No features yet.")
    else:
        names = {"aqi": "AQI", "temp_c": "Temperature °C", "precip_mm": "Precipitation mm", "humidity": "Humidity %",
                 "uvi": "UV index", "wind_speed": "Wind speed m/s", "pressure": "Pressure hPa", "pm25": "PM2.5"}
        col = st.selectbox("Metric", list(names), format_func=names.get)
        f = feats.dropna(subset=[col]).copy()
        f["local"] = local(f["ts"])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(f, x="local", y=col, title=f"{names[col]} over time"), use_container_width=True)
        c2.plotly_chart(px.histogram(f, x=col, nbins=40, title="Distribution"), use_container_width=True)
        c1, c2 = st.columns(2)
        f["hour"] = f["local"].dt.hour
        c1.plotly_chart(px.box(f, x="hour", y=col, title="Diurnal pattern (local hour)"), use_container_width=True)
        num = f[["aqi", "pm25", "temp_c", "humidity", "pressure", "wind_speed", "precip_mm", "uvi", "clouds"]]
        c2.plotly_chart(px.imshow(num.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Correlation"), use_container_width=True)
        st.caption(f"{len(f)} hourly rows · {f['imputed'].mean():.1%} needed imputation · "
                   f"{f['ts'].min():%d %b} → {f['ts'].max():%d %b}")
        st.dataframe(num.describe().T, use_container_width=True)

# ---------------------------------------------------------------- Explainability
with tabs[3]:
    if expl.empty:
        st.info("Run the training pipeline to generate SHAP / LIME explanations.")
    else:
        run = expl["run_id"].iloc[-1]
        e = expl[expl["run_id"] == run]
        tgt = st.selectbox("Target", sorted(e["target"].unique()))
        c1, c2 = st.columns(2)
        s = e[(e["target"] == tgt) & (e["method"] == "shap_global")].sort_values("importance")
        c1.plotly_chart(px.bar(s, x="importance", y="feature", orientation="h", title="SHAP — mean |impact| (global)"),
                        use_container_width=True)
        l = e[(e["target"] == tgt) & (e["method"] == "lime_local")].sort_values("importance")
        c2.plotly_chart(px.bar(l, x="importance", y="feature", orientation="h", color="importance",
                               color_continuous_scale="RdBu_r", title="LIME — latest prediction (local)"),
                        use_container_width=True)
        st.caption("Explainers are fitted on the Random-Forest model of each target.")

# ---------------------------------------------------------------- Monitoring
with tabs[4]:
    st.subheader("Model leaderboard (latest training run)")
    if not mets.empty:
        m = mets[mets["run_id"] == mets["run_id"].iloc[-1]]
        piv = m.pivot(index="target", columns="model", values="rmse")
        st.dataframe(piv.style.format("{:.3f}"), use_container_width=True)
        champ = m[m["champion"] == 1][["target", "model", "rmse", "mae", "r2", "naive_rmse", "beats_naive"]]
        st.dataframe(champ, hide_index=True, use_container_width=True)
    st.subheader("Drift")
    if drift.empty:
        st.info("No drift checks logged yet.")
    else:
        d = drift.copy()
        d["local"] = local(d["ts"])
        for kind in ("data", "model"):
            x = d[d["drift_type"] == kind]
            if len(x):
                fig = px.line(x, x="local", y="score", color="metric", title=f"{kind.title()} drift score")
                fig.add_hline(y=x["threshold"].iloc[0], line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)
        ev = d[d["exceeded"] == 1].sort_values("ts", ascending=False)
        st.markdown(f"**Drift events:** {len(ev)}")
        if len(ev):
            st.dataframe(ev[["local", "drift_type", "metric", "score", "threshold", "action"]].head(50),
                         hide_index=True, use_container_width=True)
    st.subheader("Failed agent calls")
    if fails.empty:
        st.success("No failures logged.")
    else:
        f = fails.sort_values("ts", ascending=False).head(100).copy()
        f["ts"] = local(f["ts"]).dt.strftime("%d %b %H:%M")
        st.dataframe(f[["ts", "agent", "source", "model", "error", "detail"]], hide_index=True,
                     use_container_width=True)
