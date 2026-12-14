"""Model families: statistical (SARIMAX), classical ML (Ridge, Random Forest), deep learning (LSTM, PyTorch).

All models are *direct* 24 h-ahead forecasters: the row at time t predicts the target at t+24h.
SARIMAX is evaluated with a daily-origin protocol that gives it the same information limits.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C
from .transform import FEATURE_COLS

SEQ = 24
SARIMAX_ORDER, SARIMAX_SEASONAL = (1, 0, 0), (1, 0, 0, 24)
SARIMAX_WINDOW = 720


def clip(target, x):
    lo, hi = C.CLIP[target]
    return np.clip(x, lo, hi)


# ---------------------------------------------------------------- classical ML
def make_sk(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5,
                                 n_jobs=-1, random_state=42)


# ---------------------------------------------------------------- SARIMAX
def _sarimax(endog, params=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    mod = SARIMAX(endog, order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL, trend="c",
                  enforce_stationarity=False, enforce_invertibility=False)
    return mod.fit(disp=False, maxiter=60) if params is None else mod.smooth(np.asarray(params))


def hourly_series(df, col):
    s = df.set_index("ts")[col].astype(float)
    s.index = s.index.as_unit("ns")
    s = s.asfreq("h")
    return s.interpolate(limit=6).ffill().bfill()


def sarimax_fit_params(df, col, end=None):
    s = hourly_series(df, col)
    if end is not None:
        s = s[s.index < end]
    return [float(p) for p in np.asarray(_sarimax(s.tail(SARIMAX_WINDOW)).params)]


def sarimax_validate(df, col, val_ts):
    """Predictions aligned to val rows. Daily origins: fit on data before validation, then
    `extend` with observations up to each origin and forecast the next 24 h."""
    s = hourly_series(df, col)
    cut = val_ts.iloc[0]
    res = _sarimax(s[s.index < cut].tail(SARIMAX_WINDOW))
    pred = {}
    for k in range(0, len(val_ts), C.HORIZON):
        origin = cut + pd.Timedelta(hours=C.HORIZON - 1 + k)
        new = s[(s.index >= cut) & (s.index <= origin)]
        if len(new) == 0 or new.index[-1] != origin:
            continue
        fc = res.extend(new).forecast(C.HORIZON)
        for t, v in fc.items():                      # forecast time T belongs to row T-24h
            pred[t - pd.Timedelta(hours=C.HORIZON)] = v
    return val_ts.map(pred).to_numpy(dtype=float)


def sarimax_forecast(df, col, params):
    s = hourly_series(df, col).tail(SARIMAX_WINDOW)
    return np.asarray(_sarimax(s, params).forecast(C.HORIZON))


# ---------------------------------------------------------------- LSTM
def _windows(X, pos):
    return np.stack([X[i - SEQ + 1:i + 1] for i in pos]).astype(np.float32)


def lstm_train(df, tr_pos, va_pos, epochs=40, patience=6, seed=7):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    Y = df[C.TCOLS].to_numpy(dtype=np.float32)
    tr_pos = np.array([i for i in tr_pos if i >= SEQ - 1])
    va_pos = np.array([i for i in va_pos if i >= SEQ - 1])
    xmu, xsd = X[tr_pos].mean(0), X[tr_pos].std(0) + 1e-6
    ymu, ysd = Y[tr_pos].mean(0), Y[tr_pos].std(0) + 1e-6
    Xs, Ys = (X - xmu) / xsd, (Y - ymu) / ysd
    xtr, ytr = torch.tensor(_windows(Xs, tr_pos)), torch.tensor(Ys[tr_pos])
    xva, yva = torch.tensor(_windows(Xs, va_pos)), torch.tensor(Ys[va_pos])
    net = _make_net(len(FEATURE_COLS), len(C.TARGETS))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf, best, best_state, bad = nn.MSELoss(), 1e9, None, 0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            lossf(net(xtr[b]), ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(xva), yva).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pv = net(xva).numpy() * ysd + ymu
    scal = {"xmu": xmu, "xsd": xsd, "ymu": ymu, "ysd": ysd}
    return net, scal, va_pos, pv


def _make_net(n_in, n_out, hidden=64):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(hidden, n_out)

        def forward(self, x):
            y, _ = self.lstm(x)
            return self.out(self.drop(y[:, -1]))
    return Net()


def lstm_save(net, scal, path_pt, path_scal):
    import torch
    import joblib
    torch.save(net.state_dict(), path_pt)
    joblib.dump(scal, path_scal)


def lstm_load(path_pt, path_scal):
    import torch
    import joblib
    net = _make_net(len(FEATURE_COLS), len(C.TARGETS))
    net.load_state_dict(torch.load(path_pt, map_location="cpu"))
    net.eval()
    return net, joblib.load(path_scal)


def lstm_predict_last24(net, scal, feats):
    """feats: continuous hourly frame with >= 47 rows. Returns (24, n_targets) for the newest 24 rows."""
    import torch
    X = (feats[FEATURE_COLS].to_numpy(dtype=np.float32) - scal["xmu"]) / scal["xsd"]
    pos = list(range(len(X) - C.HORIZON, len(X)))
    with torch.no_grad():
        out = net(torch.tensor(_windows(X, pos))).numpy()
    return out * scal["ysd"] + scal["ymu"]
