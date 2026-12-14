"""Fusion, imputation, feature engineering and target creation.

The SAME functions are used by the hourly pipeline, the backfill and inference,
so training and serving features can never diverge.
"""
import numpy as np
import pandas as pd
from . import config as C
from .aqi import pm_to_aqi

RAW_COLS = ["city", "ts_key", "ts", "aqi_aqicn", "aqi_owm", "aqi", "pm25", "pm10", "o3", "no2", "so2", "co",
            "temp_c", "humidity", "pressure", "wind_speed", "wind_deg", "precip_mm", "clouds", "uvi",
            "src_aqicn", "src_owm", "src_om"]

BASE_COLS = ["aqi", "aqi_owm", "pm25", "pm10", "temp_c", "humidity", "pressure", "wind_speed",
             "wind_sin", "wind_cos", "precip_mm", "rain_event", "clouds", "uvi"]
_D_COLS = ["aqi", "temp_c", "humidity", "pressure"]
_MA_COLS = ["aqi", "temp_c", "humidity", "wind_speed", "uvi", "pressure"]
TIME_COLS = ["hour", "dow", "month", "hour_sin", "hour_cos"]
FEATURE_COLS = (BASE_COLS + TIME_COLS
                + [f"{c}_d{k}" for c in _D_COLS for k in (1, 3)]
                + [f"{c}_ma{w}" for c in _MA_COLS for w in (3, 6, 24)]
                + ["aqi_max24", "precip_sum24", "aqi_lag24", "temp_lag24"])
FEATURE_FG_COLS = ["city", "ts_key", "ts"] + FEATURE_COLS + C.TCOLS + ["imputed"]


def _num(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return np.nan


def _avg(*vals):
    v = [_num(x) for x in vals]
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def _avg_dir(*degs):
    d = [_num(x) for x in degs]
    d = [x for x in d if not np.isnan(x)]
    if not d:
        return np.nan
    r = np.radians(d)
    return float((np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) + 360) % 360)


def fuse_live(ts, owm_w, owm_p, aqicn, om):
    """One fused record per timestamp.

    Rules (documented in the report):
      temp / humidity / pressure / wind  -> mean of OpenWeather and Open-Meteo when both exist
      precipitation                      -> OpenWeather (source priority), else Open-Meteo
      UV index                           -> Open-Meteo (OpenWeather free tier has none)
      AQI                                -> AQICN station value if present, else PM-based AQI from OpenWeather;
                                            both are also kept as separate columns.
    """
    owm_w, owm_p, aqicn, om = owm_w or {}, owm_p or {}, aqicn or {}, om or {}
    pm25, pm10 = _num(owm_p.get("pm2_5")), _num(owm_p.get("pm10"))
    aqi_owm = pm_to_aqi(pm25, pm10)
    aqi_aqicn = _num(aqicn.get("aqi"))
    aqi = aqi_aqicn if not np.isnan(aqi_aqicn) else aqi_owm
    return {
        "city": C.CITY, "ts_key": int(ts.timestamp() // 3600), "ts": ts,
        "aqi_aqicn": aqi_aqicn, "aqi_owm": aqi_owm, "aqi": aqi, "pm25": pm25, "pm10": pm10,
        "o3": _num(owm_p.get("o3")), "no2": _num(owm_p.get("no2")), "so2": _num(owm_p.get("so2")),
        "co": _num(owm_p.get("co")),
        "temp_c": _avg(owm_w.get("temp_c"), om.get("temp_c")),
        "humidity": _avg(owm_w.get("humidity"), om.get("humidity")),
        "pressure": _avg(owm_w.get("pressure"), om.get("pressure")),
        "wind_speed": _avg(owm_w.get("wind_speed"), om.get("wind_speed")),
        "wind_deg": _avg_dir(owm_w.get("wind_deg"), om.get("wind_deg")),
        "precip_mm": _num(owm_w["precip_mm"]) if owm_w else _num(om.get("precip_mm")),
        "clouds": _avg(owm_w.get("clouds"), om.get("clouds")),
        "uvi": _num(om.get("uvi")),
        "src_aqicn": int(not np.isnan(aqi_aqicn)), "src_owm": int(bool(owm_w) or bool(owm_p)),
        "src_om": int(bool(om)),
    }


def backfill_frame(om_df, owm_hist):
    """Historical raw frame: Open-Meteo weather + OpenWeather pollution (AQICN has no history API)."""
    df = om_df.copy()
    if len(owm_hist):
        owm_hist = owm_hist.drop_duplicates("ts")
        df = df.merge(owm_hist, on="ts", how="left")
    for c in ["pm25", "pm10", "o3", "no2", "so2", "co"]:
        if c not in df:
            df[c] = np.nan
    df["aqi_owm"] = [pm_to_aqi(a, b) for a, b in zip(df["pm25"], df["pm10"])]
    df["aqi_aqicn"] = np.nan
    df["aqi"] = df["aqi_owm"]
    df["city"] = C.CITY
    df["ts_key"] = (df["ts"].astype("int64") // 10**9 // 3600).astype("int64")
    df["src_aqicn"], df["src_owm"], df["src_om"] = 0, int(len(owm_hist) > 0), 1
    return df[RAW_COLS]


def prep(df):
    d = df.copy()
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    r = np.radians(d["wind_deg"].astype(float))
    d["wind_sin"], d["wind_cos"] = np.sin(r), np.cos(r)
    d["rain_event"] = np.where(d["precip_mm"].isna(), np.nan, (d["precip_mm"] > 0.1).astype(float))
    return d


def impute(df):
    """Documented strategy (in order):
    1. reindex to a strict hourly grid so gaps become explicit NaN rows
    2. time-interpolate gaps of <= 6 h (API downtime)
    3. remaining gaps -> median of the same local hour-of-day (keeps the diurnal cycle)
    4. anything left -> column median; precipitation gaps -> 0
    `imputed` flags every row that needed any fill so models/EDA can account for it.
    """
    d = df.sort_values("ts").drop_duplicates("ts", keep="last").set_index("ts")
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="h", tz="UTC"))
    d.index.name = "ts"
    for c in BASE_COLS:
        if c not in d:
            d[c] = np.nan
    d["imputed"] = d[BASE_COLS].isna().any(axis=1).astype(int)
    hour = d.index.tz_convert(C.TZ_LOCAL).hour
    for c in BASE_COLS:
        if c in ("precip_mm", "rain_event"):
            continue
        d[c] = d[c].interpolate(method="time", limit=6, limit_area="inside")
        d[c] = d[c].fillna(d.groupby(hour)[c].transform("median"))
        d[c] = d[c].fillna(d[c].median())
        d[c] = d[c].fillna(0.0)
    d["precip_mm"] = d["precip_mm"].fillna(0.0).clip(lower=0)
    d["rain_event"] = (d["precip_mm"] > 0.1).astype(float)
    d["uvi"] = d["uvi"].clip(lower=0)
    d["city"] = C.CITY
    d["ts_key"] = (d.index.astype("int64") // 10**9 // 3600).astype("int64")
    return d.reset_index()


def add_features(df):
    d = df.sort_values("ts").reset_index(drop=True).copy()
    local = d["ts"].dt.tz_convert(C.TZ_LOCAL)
    d["hour"], d["dow"], d["month"] = local.dt.hour, local.dt.dayofweek, local.dt.month
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    for c in _D_COLS:                                   # rate of change
        d[f"{c}_d1"] = d[c].diff(1).fillna(0.0)
        d[f"{c}_d3"] = d[c].diff(3).fillna(0.0)
    for c in _MA_COLS:                                  # rolling averages
        for w in (3, 6, 24):
            d[f"{c}_ma{w}"] = d[c].rolling(w, min_periods=1).mean()
    d["aqi_max24"] = d["aqi"].rolling(24, min_periods=1).max()
    d["precip_sum24"] = d["precip_mm"].rolling(24, min_periods=1).sum()
    d["aqi_lag24"] = d["aqi"].shift(24).fillna(d["aqi"])
    d["temp_lag24"] = d["temp_c"].shift(24).fillna(d["temp_c"])
    return d


def add_targets(df):
    d = df.copy()
    for t in C.TARGETS:                                 # observation 24 h ahead
        d[f"target_{t}"] = d[t].shift(-C.HORIZON)
    return d


def build_feature_frame(raw):
    """raw observations -> imputed, featured, target-labelled frame (newest 24 rows have no target)."""
    return add_targets(add_features(impute(prep(raw))))[FEATURE_FG_COLS]

_INT_RAW = ["ts_key", "src_aqicn", "src_owm", "src_om"]


def normalize_raw(df):
    """Force one dtype per column so backfill and live rows never clash with the Feature Group schema."""
    d = df[RAW_COLS].copy()
    for c in RAW_COLS:
        if c in ("city", "ts"):
            continue
        d[c] = d[c].astype("int64") if c in _INT_RAW else d[c].astype("float64")
    return d

_INT_FEAT = ["ts_key", "hour", "dow", "month", "imputed"]


def normalize_features(df):
    """Same idea as normalize_raw, for the weather_features group."""
    d = df[FEATURE_FG_COLS].copy()
    for c in FEATURE_FG_COLS:
        if c in ("city", "ts"):
            continue
        d[c] = d[c].astype("int64") if c in _INT_FEAT else d[c].astype("float64")
    return d