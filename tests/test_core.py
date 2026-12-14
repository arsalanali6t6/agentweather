import numpy as np
import pandas as pd
from synth import synth
from agentweather import config as C, rules, drift
from agentweather.aqi import pm_to_aqi, category
from agentweather.transform import FEATURE_COLS, build_feature_frame, fuse_live


def test_aqi_breakpoints():
    assert pm_to_aqi(12.0, 0) == 50
    assert 100 < pm_to_aqi(40, 10) < 151
    assert np.isnan(pm_to_aqi(None, None))
    assert category(160) == "Unhealthy"


def test_fuse_prefers_aqicn_and_survives_missing_sources():
    ts = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    r = fuse_live(ts, {"temp_c": 30, "humidity": 50, "wind_speed": 4, "wind_deg": 350, "precip_mm": 0.0},
                  {"pm2_5": 40, "pm10": 80}, {"aqi": 155}, {"temp_c": 32, "wind_deg": 10, "uvi": 7})
    assert r["aqi"] == 155 and r["temp_c"] == 31 and r["uvi"] == 7
    assert r["wind_deg"] < 5 or r["wind_deg"] > 355          # circular mean, not 180
    empty = fuse_live(ts, None, None, None, None)
    assert empty["src_owm"] == 0 and np.isnan(empty["aqi"])


def test_pipeline_imputes_gaps_and_labels_targets():
    raw = synth(20)
    raw = raw.drop(raw.index[50:53])
    f = build_feature_frame(raw)
    assert f[FEATURE_COLS].isna().sum().sum() == 0
    assert f["imputed"].sum() == 3
    assert f[C.TCOLS].iloc[-24:].isna().all().all()          # newest 24h: forecast-only
    assert f[C.TCOLS].iloc[:-24].notna().all().all()
    assert np.isclose(f["target_temp_c"].iloc[0], f["temp_c"].iloc[24])


def test_alert_rules():
    idx = pd.date_range("2026-12-01", periods=24, freq="h", tz="UTC")
    w = pd.DataFrame({"aqi": 80.0, "temp_c": 30.0, "precip_mm": 0.0, "rain_prob": 5.0, "humidity": 50.0,
                      "uvi": 1.0, "wind_speed": 3.0, "wind_dir": 200.0}, index=idx)
    assert rules.evaluate(w) == []
    w.loc[idx[10], "aqi"] = 210
    w.loc[idx[12], "temp_c"] = 41
    w.loc[idx[13], "wind_speed"] = 12          # m/s -> 43 km/h
    a = {x["metric"]: x for x in rules.evaluate(w)}
    assert a["aqi"]["level"] == 3 and a["temperature"]["level"] == 2 and a["wind"]["peak_value"] == 43.2
    assert rules.signature(rules.evaluate(w)).startswith("aqi:3")


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 2000)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
    props = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0] / len(x)
    assert drift.psi(edges, props, rng.normal(0, 1, 500)) < 0.1
    assert drift.psi(edges, props, rng.normal(2, 1, 500)) > C.PSI_THRESHOLD


def test_backfill_frame_matches_live_schema():
    from agentweather.transform import RAW_COLS, backfill_frame
    ts = pd.date_range("2026-11-01", periods=72, freq="h", tz="UTC")
    om = pd.DataFrame({"ts": ts, "temp_c": 28.0, "humidity": 60.0, "precip_mm": 0.0, "wind_speed": 3.0,
                       "wind_deg": 200.0, "pressure": 1010.0, "clouds": 20.0, "uvi": 3.0})
    owm = pd.DataFrame({"ts": ts[:70], "pm25": 40.0, "pm10": 90.0, "o3": 1.0, "no2": 1.0, "so2": 1.0, "co": 1.0})
    raw = backfill_frame(om, owm)
    assert list(raw.columns) == RAW_COLS
    assert raw["aqi"].iloc[:70].notna().all() and raw["aqi"].iloc[70:].isna().all()
    f = build_feature_frame(raw)                       # AQI gap at the end is imputed
    assert f[FEATURE_COLS].isna().sum().sum() == 0
