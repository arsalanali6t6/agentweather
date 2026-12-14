"""Historical backfill: same transform as the hourly pipeline, run over past dates.

Run once:  python -m agentweather.backfill --days 90
Targets are created by shifting observations 24 h ahead; the newest 24 rows keep NaN targets
(forecast-only rows).
"""
import argparse
import logging
import pandas as pd
from . import hops, sources as S
from .transform import backfill_frame, build_feature_frame, RAW_COLS

log = logging.getLogger("agentweather.backfill")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    days = ap.parse_args().days
    end = pd.Timestamp.now(tz="UTC").floor("h")
    om = S.openmeteo_history(days)
    try:
        owm = S.owm_pollution_history(om["ts"].min(), end)
    except Exception as e:
        log.warning("OpenWeather pollution history failed (%s); AQI will be imputed", e)
        owm = pd.DataFrame()
    raw = backfill_frame(om, owm)
    log.info("raw rows: %d (%s -> %s)", len(raw), raw["ts"].min(), raw["ts"].max())
    hops.insert("raw_observations", raw[RAW_COLS], wait=True)
    feats = build_feature_frame(raw)
    log.info("feature rows: %d, labelled: %d", len(feats), int(feats["target_aqi"].notna().sum()))
    hops.insert("weather_features", feats, wait=True)


if __name__ == "__main__":
    main()
