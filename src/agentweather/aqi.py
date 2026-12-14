"""US-EPA style AQI from pollutant concentrations (PM2.5 / PM10 only, ug/m3).

AQICN reports US-EPA AQI, and PM dominates Karachi's air quality, so a PM-based
sub-index keeps the OpenWeather-derived series on the same scale as AQICN.
Breakpoints: EPA 2012 table (the one AQICN's public feed uses).
"""
import math

_PM25 = [(0.0, 12.0, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 150.4, 151, 200),
         (150.5, 250.4, 201, 300), (250.5, 350.4, 301, 400), (350.5, 500.4, 401, 500)]
_PM10 = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
         (355, 424, 201, 300), (425, 504, 301, 400), (505, 604, 401, 500)]


def _sub_index(c, table, decimals):
    if c is None or (isinstance(c, float) and math.isnan(c)) or c < 0:
        return float("nan")
    c = math.floor(c * 10 ** decimals) / 10 ** decimals
    for lo, hi, ilo, ihi in table:
        if lo <= c <= hi:
            return (ihi - ilo) / (hi - lo) * (c - lo) + ilo
    return 500.0 if c > table[-1][1] else float("nan")


def pm_to_aqi(pm25, pm10):
    vals = [v for v in (_sub_index(pm25, _PM25, 1), _sub_index(pm10, _PM10, 0)) if not math.isnan(v)]
    return round(max(vals), 1) if vals else float("nan")


def category(aqi):
    for limit, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for Sensitive Groups"),
                        (200, "Unhealthy"), (300, "Very Unhealthy")]:
        if aqi <= limit:
            return name
    return "Hazardous"
