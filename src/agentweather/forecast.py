"""Inference: load the champion bundle, produce the 24 h-ahead forecast for all targets."""
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import config as C, hops, models as M
from .transform import FEATURE_COLS


class Bundle:
    def __init__(self, path, version="local"):
        self.path, self.version = Path(path), str(version)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self._cache = {}
        if "lstm" in self.meta["champion"].values():
            self.lstm = M.lstm_load(self.path / "lstm.pt", self.path / "lstm_scalers.joblib")

    def sk(self, kind, t):
        key = (kind, t)
        if key not in self._cache:
            self._cache[key] = joblib.load(self.path / f"{kind}_{t}.joblib")
        return self._cache[key]


def load_bundle():
    """Best registered model; falls back to a local artifacts/bundle (dev/offline)."""
    local = Path(os.getenv("AW_ARTIFACTS", "artifacts")) / "bundle"
    try:
        mr = hops.project().get_model_registry()
        m = mr.get_best_model(C.MODEL_NAME, "score", "min")
        return Bundle(m.download(), m.version)
    except Exception:
        if (local / "meta.json").exists():
            return Bundle(local, "local")
        raise


def predict(bundle, feats):
    """feats: continuous hourly frame (ts ascending, >= 47 rows). Row t predicts t+24h, so the newest
    24 rows (which have no target yet) yield the forecast for the next 24 hours."""
    tail = feats.tail(C.HORIZON).reset_index(drop=True)
    lstm_out = M.lstm_predict_last24(*bundle.lstm, feats) if hasattr(bundle, "lstm") else None
    out = []
    for j, t in enumerate(C.TARGETS):
        ch = bundle.meta["champion"][t]
        if ch == "lstm":
            p = lstm_out[:, j]
        elif ch == "sarimax":
            fc = M.sarimax_forecast(feats, t, bundle.meta["sarimax_params"][t])
            p = fc  # already ordered target time +1h ... +24h, same order as tail rows
        else:
            p = bundle.sk(ch, t).predict(tail[FEATURE_COLS])
        p = M.clip(t, np.asarray(p, float))
        for i in range(C.HORIZON):
            tts = tail["ts"].iloc[i] + pd.Timedelta(hours=C.HORIZON)
            out.append({"target_ts": tts, "metric": t, "forecast": float(p[i]), "model": ch})
    return pd.DataFrame(out)


def to_wide(long):
    w = long.pivot(index="target_ts", columns="metric", values="forecast").sort_index()
    w["rain_prob"] = (w["rain_event"] * 100).clip(0, 100)
    w["wind_dir"] = (np.degrees(np.arctan2(w["wind_sin"], w["wind_cos"])) + 360) % 360
    return w[["aqi", "temp_c", "precip_mm", "rain_prob", "humidity", "uvi", "wind_speed", "wind_dir"]]


def cardinal(deg):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((deg % 360) + 22.5) // 45) % 8]
