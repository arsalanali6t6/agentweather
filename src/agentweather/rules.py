"""Fixed hazard rules for the Alert Agent (deterministic; the LLM only writes the wording).

Units: temp C, wind m/s, precip mm/h, AQI US-EPA scale. Levels: 1 advisory, 2 warning, 3 severe.
"""
import pandas as pd
from . import config as C

LEVELS = {1: "advisory", 2: "warning", 3: "severe"}

# (metric, level, title, condition(df) -> boolean Series, column used for the peak value, use_min)
RULES = [
    ("aqi", 1, "Unhealthy air for sensitive groups", lambda d: d.aqi >= 101, "aqi", False),
    ("aqi", 2, "Unhealthy air quality", lambda d: d.aqi >= 151, "aqi", False),
    ("aqi", 3, "Very unhealthy / hazardous air", lambda d: d.aqi >= 201, "aqi", False),
    ("temperature", 1, "Hot weather", lambda d: d.temp_c >= 35, "temp_c", False),
    ("temperature", 2, "Heatwave conditions", lambda d: d.temp_c >= 40, "temp_c", False),
    ("temperature", 3, "Extreme heat", lambda d: d.temp_c >= 45, "temp_c", False),
    ("temperature", 1, "Cold weather", lambda d: d.temp_c <= 10, "temp_c", True),
    ("temperature", 2, "Very cold weather", lambda d: d.temp_c <= 5, "temp_c", True),
    ("precipitation", 1, "Moderate rain expected", lambda d: (d.precip_mm >= 2.5) | (d.rain_prob >= 70), "precip_mm", False),
    ("precipitation", 2, "Heavy rain, urban flooding possible", lambda d: d.precip_mm >= 7.6, "precip_mm", False),
    ("precipitation", 3, "Very heavy rain, flash-flood risk", lambda d: d.precip_mm >= 15, "precip_mm", False),
    ("humidity", 1, "Hot and humid, heavy heat stress", lambda d: (d.humidity >= 85) & (d.temp_c >= 30), "humidity", False),
    ("humidity", 2, "Dangerous heat stress (hot and very humid)", lambda d: (d.humidity >= 90) & (d.temp_c >= 34), "humidity", False),
    ("humidity", 1, "Very dry air", lambda d: d.humidity <= 20, "humidity", True),
    ("uv", 1, "High UV index", lambda d: d.uvi >= 6, "uvi", False),
    ("uv", 2, "Very high UV index", lambda d: d.uvi >= 8, "uvi", False),
    ("uv", 3, "Extreme UV index", lambda d: d.uvi >= 11, "uvi", False),
    ("wind", 1, "Strong breeze", lambda d: d.wind_speed >= 10.8, "wind_speed", False),
    ("wind", 2, "Gale-force winds", lambda d: d.wind_speed >= 17.2, "wind_speed", False),
    ("wind", 3, "Storm-force winds", lambda d: d.wind_speed >= 24.5, "wind_speed", False),
]

UNITS = {"aqi": "AQI", "temp_c": "°C", "precip_mm": "mm/h", "humidity": "%", "uvi": "UV index", "wind_speed": "km/h"}

# Template advice per metric -> (general public, sensitive groups, outdoor workers). Also the LLM-failure fallback.
ADVICE = {
    "aqi": ("Limit long outdoor exercise; keep windows closed if air smells smoky.",
            "Children, older adults and people with asthma or heart disease should stay indoors and keep medication handy.",
            "Wear an N95 mask, take frequent breaks indoors and reduce heavy exertion."),
    "temperature": ("Drink water regularly and avoid direct sun between noon and 4 pm.",
                    "Older adults, children and people with chronic illness should stay in cool places and check on each other.",
                    "Work in shade, rest every hour, drink water before you feel thirsty and watch for dizziness."),
    "precipitation": ("Carry an umbrella and allow extra travel time; avoid flooded roads.",
                      "Avoid travel through waterlogged areas and keep emergency numbers ready.",
                      "Secure tools and materials, stay away from open drains and electrical poles."),
    "humidity": ("Take it easy outdoors; sweat evaporates slowly so heat feels worse.",
                 "Stay in cooled or ventilated rooms; watch for heat exhaustion symptoms.",
                 "Shorten shifts in the sun, rotate crews and keep drinking water available."),
    "uv": ("Use sunscreen, a hat and sunglasses outdoors around midday.",
           "Keep children and people with sensitive skin out of direct sun at midday.",
           "Cover arms and neck, use sunscreen and schedule heavy outdoor tasks early or late."),
    "wind": ("Secure loose items on balconies and rooftops; take care while driving.",
             "Avoid being outdoors in dust or debris; keep windows shut.",
             "Do not work at height or near cranes and scaffolding; protect your eyes from dust."),
}


def evaluate(wide, tz=None):
    """wide: forecast frame indexed by target time with aqi, temp_c, precip_mm, rain_prob, humidity, uvi,
    wind_speed (m/s), wind_dir. Returns one alert per hazard type (highest level that fires)."""
    tz = tz or C.TZ_LOCAL
    d = wide.copy()
    alerts = {}
    for metric, level, title, cond, col, use_min in RULES:
        mask = cond(d)
        if not mask.any():
            continue
        if metric in alerts and alerts[metric]["level"] >= level:
            continue
        hit = d[mask]
        peak = hit[col].min() if use_min else hit[col].max()
        peak_ts = hit[col].idxmin() if use_min else hit[col].idxmax()
        if col == "wind_speed":
            peak *= 3.6
        alerts[metric] = {
            "metric": metric, "level": level, "level_name": LEVELS[level], "title": title,
            "peak_value": round(float(peak), 1), "unit": UNITS[col],
            "peak_local": peak_ts.tz_convert(tz).strftime("%a %H:%M"),
            "start_local": hit.index[0].tz_convert(tz).strftime("%a %H:%M"),
            "end_local": hit.index[-1].tz_convert(tz).strftime("%a %H:%M"),
            "hours": int(mask.sum()),
        }
    out = sorted(alerts.values(), key=lambda a: (-a["level"], a["metric"]))
    for a in out:
        a["template"] = dict(zip(("public", "sensitive", "outdoor_workers"), ADVICE[a["metric"] if a["metric"] != "aqi" else "aqi"]))
    return out


def signature(alerts):
    return "|".join(f"{a['metric']}:{a['level']}" for a in alerts) or "none"
