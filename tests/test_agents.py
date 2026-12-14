"""End-to-end agent graph with an in-memory fake Feature Store and no LLM key (exercises all fallbacks)."""
import pandas as pd
import pytest
from synth import synth
from agentweather import hops, train, forecast, agents, config as C
from agentweather.transform import build_feature_frame


@pytest.fixture()
def store(monkeypatch, tmp_path):
    feats = build_feature_frame(synth(45))
    df = train.load_data(feats.copy())
    _, meta, _, _ = train.run(df, use_lstm=False, explain=False, outdir=tmp_path / "bundle")
    db = {"weather_features": feats}

    def fake_read(name):
        return db.get(name, pd.DataFrame()).copy()

    def fake_insert(name, df, wait=False):
        db[name] = pd.concat([db.get(name, pd.DataFrame()), df], ignore_index=True)

    monkeypatch.setattr(hops, "read", fake_read)
    monkeypatch.setattr(hops, "insert", fake_insert)
    monkeypatch.setattr(forecast, "load_bundle", lambda: forecast.Bundle(tmp_path / "bundle", "test"))
    monkeypatch.setattr(agents, "load_data", train.load_data)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return db


def run_once():
    ctx = agents.Ctx()
    out = agents.build_graph(ctx).invoke({})
    ctx.log.flush()
    return out


def test_graph_runs_with_llm_down_and_logs_everything(store):
    out = run_once()
    assert out["wide"].shape == (24, 8)
    assert len(store["forecast_ledger"]) == 24 * len(C.TARGETS)
    assert store["weather_reports"]["source"].iloc[0] == "template"       # fallback used
    assert len(store["failure_log"]) >= 1                                 # failed LLM calls recorded
    assert set(store["agent_decisions"]["agent"]) >= {"forecast", "alert", "report", "drift"}
    assert "drift_log" in store
    first_sig = store["alerts_log"]["signature"].iloc[0] if "alerts_log" in store else None
    n_reports = len(store["weather_reports"])
    run_once()                                                            # same state: no new report, no new alerts
    assert len(store["weather_reports"]) == n_reports
    if first_sig:
        assert store["alerts_log"]["signature"].nunique() == 1
