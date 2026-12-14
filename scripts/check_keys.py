"""Verify every credential before you build anything.   python scripts/check_keys.py"""
import os
import requests

def ok(name, cond, extra=""):
    print(f"[{'OK' if cond else 'FAIL'}] {name} {extra}")

lat, lon = os.getenv("AW_LAT", "24.8607"), os.getenv("AW_LON", "67.0011")
k = os.getenv("OPENWEATHER_API_KEY", "")
r = requests.get("https://api.openweathermap.org/data/2.5/weather", params={"lat": lat, "lon": lon, "appid": k, "units": "metric"}, timeout=20)
ok("OpenWeather current weather", r.status_code == 200, "(new keys can take up to ~2 h to activate)" if r.status_code == 401 else "")
r = requests.get("https://api.openweathermap.org/data/2.5/air_pollution", params={"lat": lat, "lon": lon, "appid": k}, timeout=20)
ok("OpenWeather air pollution", r.status_code == 200)

t = os.getenv("AQICN_TOKEN", "")
r = requests.get(f"https://api.waqi.info/feed/geo:{lat};{lon}/", params={"token": t}, timeout=20).json()
ok("AQICN feed", r.get("status") == "ok", f"-> nearest station: {r.get('data', {}).get('city', {}).get('name') if r.get('status') == 'ok' else r}")
s = requests.get("https://api.waqi.info/search/", params={"keyword": "karachi", "token": t}, timeout=20).json()
if s.get("status") == "ok":
    print("   Karachi stations (set AQICN_STATION=@uid to pin one):")
    for x in s["data"][:8]:
        print(f"   @{x['uid']}  {x['station']['name']}")

r = requests.get("https://api.open-meteo.com/v1/forecast", params={"latitude": lat, "longitude": lon, "hourly": "uv_index", "forecast_days": 1}, timeout=20)
ok("Open-Meteo (no key)", r.status_code == 200)

g = os.getenv("GROQ_API_KEY", "")
r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {g}"}, timeout=20)
ok("Groq", r.status_code == 200)
if r.status_code == 200:
    ids = {m["id"] for m in r.json()["data"]}
    from agentweather.config import LLM_MODELS
    for m in LLM_MODELS:
        ok(f"  model {m} available", m in ids, "(change GROQ_MODEL if FAIL)")

try:
    from agentweather import hops
    p = hops.project()
    ok("Hopsworks login", True, f"-> project {p.name}")
except Exception as e:
    ok("Hopsworks login", False, str(e)[:120])
