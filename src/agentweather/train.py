"""Training pipeline (daily + on drift request).

Run:  python -m agentweather.train
Steps: load features -> time split -> naive / SARIMAX / Ridge / RF / LSTM per target -> champions
-> refit -> SHAP + LIME -> bundle -> register ONLY if better than the current registry model.
"""
import json
import logging
import os
import shutil
import uuid
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from . import config as C, hops, models as M
from .transform import FEATURE_COLS

log = logging.getLogger("agentweather.train")
ART = Path(os.getenv("AW_ARTIFACTS", "artifacts")) / "bundle"
FAMILIES = ["sarimax", "ridge", "rf", "lstm"]


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)) if np.var(y) > 0 else 0.0}


def load_data(df=None):
    df = hops.read("weather_features") if df is None else df
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.as_unit("ns")
    df = df.sort_values("ts").drop_duplicates("ts", keep="last").set_index("ts").asfreq("h")
    df[FEATURE_COLS] = df[FEATURE_COLS].interpolate(limit=6).ffill().bfill()
    return df.reset_index()


def split(df):
    lab = df.dropna(subset=C.TCOLS)
    n_val = int(min(24 * 14, max(48, len(lab) * 0.2)))
    cut = lab["ts"].iloc[-n_val]
    return cut, lab[lab["ts"] < cut], lab[lab["ts"] >= cut]


def psi_bins(x, n=10):
    x = np.asarray(x, float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))
    if len(edges) < 3:
        return None
    props = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0] / len(x)
    return {"edges": edges.tolist(), "props": props.tolist()}


def run(df, use_lstm=True, explain=True, outdir=ART):
    run_id = uuid.uuid4().hex[:12]
    cut, tr, va = split(df)
    if len(tr) < 24 * 7 or len(va) < 48:
        raise SystemExit(f"not enough labelled data (train={len(tr)}, val={len(va)}); run backfill")
    log.info("train=%d val=%d cut=%s", len(tr), len(va), cut)
    Xtr, Xva = tr[FEATURE_COLS], va[FEATURE_COLS]
    board = []   # leaderboard rows

    preds = {t: {} for t in C.TARGETS}
    for t in C.TARGETS:
        ytr, yva = tr[f"target_{t}"].to_numpy(), va[f"target_{t}"].to_numpy()
        preds[t]["naive"] = va[t].to_numpy()                          # value 24 h ago for the target time
        try:
            p = M.sarimax_validate(df, t, va["ts"].reset_index(drop=True))
            preds[t]["sarimax"] = np.where(np.isnan(p), va[t].to_numpy(), p)
        except Exception as e:
            log.warning("SARIMAX failed for %s: %s", t, e)
        for kind in ("ridge", "rf"):
            m = M.make_sk(kind).fit(Xtr, ytr)
            preds[t][kind] = m.predict(Xva)
    if use_lstm:
        pos = {ts: i for i, ts in enumerate(df["ts"])}
        net, scal, va_pos, pv = M.lstm_train(df, [pos[x] for x in tr["ts"]], [pos[x] for x in va["ts"]])
        idx = {df["ts"].iloc[i]: k for k, i in enumerate(va_pos)}
        for j, t in enumerate(C.TARGETS):
            preds[t]["lstm"] = np.array([pv[idx[x], j] if x in idx else np.nan for x in va["ts"]])

    champion, val_mae, val_rmse, naive_rmse, ratios = {}, {}, {}, {}, []
    for t in C.TARGETS:
        y = va[f"target_{t}"].to_numpy()
        res = {}
        for name, p in preds[t].items():
            ok = ~np.isnan(p)
            res[name] = metrics(y[ok], M.clip(t, p[ok]))
        naive_rmse[t] = res["naive"]["rmse"]
        cands = {k: v for k, v in res.items() if k in FAMILIES}
        champion[t] = min(cands, key=lambda k: cands[k]["rmse"])
        val_mae[t], val_rmse[t] = res[champion[t]]["mae"], res[champion[t]]["rmse"]
        ratios.append(min(val_rmse[t] / naive_rmse[t], 3.0) if naive_rmse[t] > 1e-6 else 1.0)
        for name, r in res.items():
            board.append({"target": t, "model": name, **r, "naive_rmse": naive_rmse[t],
                          "beats_naive": int(r["rmse"] < naive_rmse[t]), "champion": int(name == champion[t])})
    score = float(np.mean(ratios))        # mean(champion RMSE / naive RMSE); < 1 means better than baseline
    log.info("champions=%s score=%.3f", champion, score)

    # ---- refit champions on train+val, save bundle
    outdir = Path(outdir)
    shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(parents=True, exist_ok=True)
    lab = pd.concat([tr, va])
    sar = {}
    for t in C.TARGETS:
        ch = champion[t]
        if ch in ("ridge", "rf"):
            m = M.make_sk(ch).fit(lab[FEATURE_COLS], lab[f"target_{t}"])
            joblib.dump(m, outdir / f"{ch}_{t}.joblib")
        elif ch == "sarimax":
            sar[t] = M.sarimax_fit_params(df, t)
    if "lstm" in champion.values():
        M.lstm_save(net, scal, outdir / "lstm.pt", outdir / "lstm_scalers.joblib")
    bins = {f: b for f in C.DRIFT_FEATURES if (b := psi_bins(lab[f])) is not None}
    meta = {"run_id": run_id, "trained_at": str(pd.Timestamp.now(tz="UTC")), "val_start": str(cut),
            "n_train": len(tr), "n_val": len(va), "champion": champion, "sarimax_params": sar,
            "val_mae": val_mae, "val_rmse": val_rmse, "naive_rmse": naive_rmse, "score": score,
            "drift_bins": bins, "feature_cols": FEATURE_COLS, "targets": C.TARGETS}
    (outdir / "meta.json").write_text(json.dumps(meta))

    expl = explain_models(tr, va) if explain else []
    return run_id, meta, board, expl


def explain_models(tr, va):
    """SHAP (global, mean |value|) and LIME (local, latest validation row) on Random Forests."""
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    rows = []
    lime_exp = LimeTabularExplainer(tr[FEATURE_COLS].to_numpy(), feature_names=FEATURE_COLS, mode="regression",
                                    random_state=1)
    sample = va[FEATURE_COLS].tail(300)
    for t in C.TARGETS:
        rf = M.make_sk("rf").fit(tr[FEATURE_COLS], tr[f"target_{t}"])
        sv = np.abs(shap.TreeExplainer(rf).shap_values(sample)).mean(0)
        for r, i in enumerate(np.argsort(-sv)[:15]):
            rows.append({"target": t, "method": "shap_global", "feature": FEATURE_COLS[i],
                         "importance": float(sv[i]), "rank": r + 1})
        ex = lime_exp.explain_instance(sample.iloc[-1].to_numpy(),
                                       lambda a: rf.predict(pd.DataFrame(a, columns=FEATURE_COLS)),
                                       num_features=10, num_samples=1000)
        for r, (name, w) in enumerate(ex.as_list()):
            rows.append({"target": t, "method": "lime_local", "feature": name, "importance": float(w), "rank": r + 1})
    return rows


def register(outdir, meta):
    """Register only if the candidate beats the current registry model (lower score)."""
    mr = hops.project().get_model_registry()
    cur = None
    try:
        cur = mr.get_best_model(C.MODEL_NAME, "score", "min")
    except Exception:
        pass
    cur_score = (cur.training_metrics or {}).get("score") if cur is not None else None
    if cur_score is not None and meta["score"] >= float(cur_score):
        log.info("candidate %.4f not better than current %.4f -> keeping current", meta["score"], float(cur_score))
        return False, cur_score
    m = mr.python.create_model(name=C.MODEL_NAME, metrics={"score": meta["score"]},
                               description=f"AgentWeather bundle run {meta['run_id']}, champions={meta['champion']}")
    m.save(str(outdir))
    log.info("registered new model version (score %.4f)", meta["score"])
    return True, cur_score


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = load_data()
    run_id, meta, board, expl = run(df)
    registered, prev = register(ART, meta)
    lb = hops.LogBuffer()
    for r in board:
        lb.add("model_metrics", run_id=run_id, registered=int(registered), **r)
    for r in expl:
        lb.add("explainability", run_id=run_id, **r)
    lb.flush()
    print(json.dumps({"run_id": run_id, "score": meta["score"], "registered": registered,
                      "champions": meta["champion"]}, indent=2))


if __name__ == "__main__":
    main()
