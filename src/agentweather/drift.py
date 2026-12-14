"""Drift maths and team notification / retrain triggering."""
import os
import numpy as np
import pandas as pd
import requests
from . import config as C


def psi(edges, expected_props, live):
    live = np.asarray(live, float)
    live = live[~np.isnan(live)]
    if len(live) < 24:
        return float("nan")
    edges = np.asarray(edges, float)
    act = np.histogram(np.clip(live, edges[0], edges[-1]), bins=edges)[0] / len(live)
    e, a = np.clip(np.asarray(expected_props), 1e-4, None), np.clip(act, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def data_drift(meta, feats, hours=168):
    """Live features (last `hours`) vs training distribution. Returns [(feature, psi)]."""
    live = feats.tail(hours)
    return [(f, psi(b["edges"], b["props"], live[f])) for f, b in meta["drift_bins"].items() if f in live]


def model_drift(meta, ledger, actuals, hours=72):
    """Recent MAE of matured 24h-ahead forecasts vs validation MAE. Returns [(target, ratio, n_pairs)]."""
    if len(ledger) == 0:
        return []
    now = pd.Timestamp.now(tz="UTC")
    lg = ledger[(ledger["horizon_h"] == C.HORIZON) & (ledger["target_ts"] <= now)
                & (ledger["target_ts"] >= now - pd.Timedelta(hours=hours))]
    out = []
    for t in C.TARGETS:
        x = lg[lg["metric"] == t][["target_ts", "forecast"]].drop_duplicates("target_ts", keep="last")
        x = x.merge(actuals[["ts", t]].rename(columns={"ts": "target_ts"}), on="target_ts", how="inner")
        if len(x) < C.MODEL_DRIFT_MIN_PAIRS:
            continue
        mae = float(np.abs(x["forecast"] - x[t]).mean())
        out.append((t, mae / max(meta["val_mae"][t], 1e-3), len(x)))
    return out


def notify_team(title, body):
    """GitHub issue (uses the Actions-provided token) + optional Slack/Discord-style webhook."""
    done = []
    tok, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if tok and repo:
        r = requests.post(f"https://api.github.com/repos/{repo}/issues",
                          headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                          json={"title": title, "body": body, "labels": ["drift"]}, timeout=20)
        done.append(f"github_issue:{r.status_code}")
    hook = os.getenv("TEAM_WEBHOOK_URL")
    if hook:
        r = requests.post(hook, json={"text": f"*{title}*\n{body}"}, timeout=20)
        done.append(f"webhook:{r.status_code}")
    return done or ["no_channel_configured"]


def trigger_training(reason):
    tok, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not (tok and repo):
        return "skipped_no_github_token"
    ref = os.getenv("GITHUB_REF_NAME", "main")
    r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/train.yml/dispatches",
                      headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                      json={"ref": ref, "inputs": {"reason": reason}}, timeout=20)
    return f"dispatch:{r.status_code}"
