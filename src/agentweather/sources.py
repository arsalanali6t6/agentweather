"""Raw data collectors: OpenWeather, AQICN, Open-Meteo (no key; supplies UV + history)."""
import os
import time
import pandas as pd
import requests
from . import config as C

OWM = "https://api.openweathermap.org"
OM = "https://api.open-meteo.com/v1/forecast"
OM_HOURLY = ("temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
             "wind_direction_10m,pressure_msl,cloud_cover,uv_index")
OM_RENAME = {"temperature_2m": "temp_c", "relative_humidity_2m": "humidity", "precipitation": "precip_mm",
             "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_deg", "pressure_msl": "pressure",
             "cloud_cover": "clouds", "uv_index": "uvi"}


def _get(url, params=None, retries=3, timeout=25):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:160]}")
            if r.status_code in (400, 401, 403, 404):
                break
        except requests.RequestException as e:
            last = RuntimeError(type(e).__name__)
        time.sleep(2 ** i)
    raise last


def _owm_key():
    return os.environ["OPENWEATHER_API_KEY"]


def owm_weather():
    j = _get(f"{OWM}/data/2.5/weather", {"lat": C.LAT, "lon": C.LON, "appid": _owm_key(), "units": "metric"})
    return {"temp_c": j["main"]["temp"], "humidity": j["main"]["humidity"], "pressure": j["main"].get("pressure"),
            "wind_speed": j["wind"].get("speed"), "wind_deg": j["wind"].get("deg"),
            "clouds": j.get("clouds", {}).get("all"), "precip_mm": j.get("rain", {}).get("1h", 0.0)}


def owm_pollution():
    j = _get(f"{OWM}/data/2.5/air_pollution", {"lat": C.LAT, "lon": C.LON, "appid": _owm_key()})
    return j["list"][0]["components"]


def owm_pollution_history(start, end):
    """Hourly pollutant history (free tier, from late 2020). start/end: tz-aware Timestamps."""
    j = _get(f"{OWM}/data/2.5/air_pollution/history",
             {"lat": C.LAT, "lon": C.LON, "start": int(start.timestamp()), "end": int(end.timestamp()),
              "appid": _owm_key()}, timeout=60)
    rows = [{"ts": pd.to_datetime(x["dt"], unit="s", utc=True), "pm25": x["components"].get("pm2_5"),
             "pm10": x["components"].get("pm10"), "o3": x["components"].get("o3"),
             "no2": x["components"].get("no2"), "so2": x["components"].get("so2"),
             "co": x["components"].get("co")} for x in j.get("list", [])]
    return pd.DataFrame(rows)


def aqicn():
    token = os.environ["AQICN_TOKEN"]
    place = C.AQICN_STATION or f"geo:{C.LAT};{C.LON}"
    j = _get(f"https://api.waqi.info/feed/{place}/", {"token": token})
    if j.get("status") != "ok":
        raise RuntimeError(f"AQICN status={j.get('status')}")
    d = j["data"]
    return {"aqi": d["aqi"], "station": d.get("city", {}).get("name", "")}


def _om_frame(past_days, forecast_days=1):
    j = _get(OM, {"latitude": C.LAT, "longitude": C.LON, "hourly": OM_HOURLY, "wind_speed_unit": "ms",
                  "timezone": "UTC", "past_days": past_days, "forecast_days": forecast_days}, timeout=60)
    df = pd.DataFrame(j["hourly"])
    df["ts"] = pd.to_datetime(df.pop("time"), utc=True)
    return df.rename(columns=OM_RENAME)


def openmeteo_now(now):
    df = _om_frame(1, 1)
    row = df[df["ts"] == now]
    if row.empty:
        raise RuntimeError("Open-Meteo has no row for current hour")
    return row.iloc[0].drop("ts").to_dict()


def openmeteo_history(days=90):
    """Open-Meteo allows up to 92 past days on this endpoint (analysis values, includes UV)."""
    df = _om_frame(min(days, 92), 1)
    return df[df["ts"] <= pd.Timestamp.now(tz="UTC").floor("h")]
