"""Central configuration. Everything tunable lives here or in environment variables."""
import os

CITY = os.getenv("AW_CITY", "Karachi")
LAT = float(os.getenv("AW_LAT", "24.8607"))
LON = float(os.getenv("AW_LON", "67.0011"))
TZ_LOCAL = os.getenv("AW_TZ", "Asia/Karachi")
AQICN_STATION = os.getenv("AQICN_STATION", "").strip() # e.g. "@12345"; empty = nearest station to LAT/LON

HORIZON = 24
MODEL_NAME = "agentweather_forecaster"
FEATURE_GROUP_VERSION = int(os.getenv("AW_FG_VERSION", "1"))

# Model targets. rain_event = 1 if precipitation > 0.1 mm (its forecast is the rain probability);
# wind direction is modelled as sin/cos so the circular wrap-around (359 -> 1 deg) is not a jump.
TARGETS = ["aqi", "temp_c", "precip_mm", "rain_event", "humidity", "uvi",
           "wind_speed", "wind_sin", "wind_cos"]
TCOLS = [f"target_{t}" for t in TARGETS]

CLIP = {"aqi": (0, 500), "temp_c": (-10, 60), "precip_mm": (0, None), "rain_event": (0, 1),
        "humidity": (0, 100), "uvi": (0, 15), "wind_speed": (0, None),
        "wind_sin": (-1, 1), "wind_cos": (-1, 1)}

# Drift
DRIFT_FEATURES = ["aqi", "pm25", "pm10", "temp_c", "humidity", "pressure", "wind_speed", "uvi"]
PSI_THRESHOLD = 0.25          # > 0.25 is conventionally "major shift"
MODEL_DRIFT_RATIO = 1.5       # recent MAE / validation MAE
MODEL_DRIFT_MIN_PAIRS = 24
DRIFT_COOLDOWN_H = 240         # at most one team alert + retrain per day

# LLM (Groq, OpenAI-compatible endpoint)
LLM_MODELS = [os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
              os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")]
