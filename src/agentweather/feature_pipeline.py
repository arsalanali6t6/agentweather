"""Hourly feature pipeline: collect -> fuse -> store raw -> impute -> features -> store features.

Run:  python -m agentweather.feature_pipeline
"""
import logging
import numpy as np
import pandas as pd
from . import config as C, hops, sources as S
from .transform import RAW_COLS, build_feature_frame, fuse_live

log = logging.getLogger("agentweather.feature_pipeline")
WINDOW_H = 120          # history needed for 24h rolling + lag features, plus margin
UPSERT_H = 72           # rows re-written each hour so targets of t-24 get filled in


def collect_live(now):
    errors = []

    def safe(name, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            errors.append(f"{name}: {e}")
            return None

    row = fuse_live(now, safe("owm_weather", S.owm_weather), safe("owm_pollution", S.owm_pollution),
                    safe("aqicn", S.aqicn), safe("openmeteo", S.openmeteo_now, now))
    return row, errors


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    row, errors = collect_live(now)
    for e in errors:
        log.warning("source failure -> %s", e)
    if row["src_owm"] + row["src_om"] + row["src_aqicn"] == 0:
        log.error("all sources failed for %s; hour will be imputed later", now)
    else:
        hops.insert("raw_observations", pd.DataFrame([row])[RAW_COLS], wait=True)

    raw = hops.read("raw_observations")
    if len(raw) == 0:
        raise SystemExit("raw_observations is empty - run backfill first")
    # include this hour's row even if Hopsworks has not materialised it yet
    raw = pd.concat([raw, pd.DataFrame([row])[RAW_COLS]], ignore_index=True)
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw = raw.drop_duplicates("ts", keep="last")
    raw = raw[raw["ts"] >= now - pd.Timedelta(hours=WINDOW_H)]
    feats = build_feature_frame(raw).tail(UPSERT_H)
    hops.insert("weather_features", feats, wait=True)
    lag_h = (now - feats["ts"].max()) / pd.Timedelta(hours=1)
    if lag_h > 3:
        raise SystemExit(f"STALE DATA: newest feature row is {lag_h:.0f}h old")
    log.info("features written: %d rows, latest %s, imputed rows in window: %d",
             len(feats), feats["ts"].max(), int(feats["imputed"].sum()))


if __name__ == "__main__":
    main()
