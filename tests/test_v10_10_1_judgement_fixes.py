"""test_v10_10_1_judgement_fixes.py — chop confidence, loss-maker P/E, stale scores."""
from __future__ import annotations

import duckdb

from quant.data.fundamentals import pe_from_info
from quant.engine import analysis
from quant.engine import score_model as M


def test_chop_is_never_high_confidence():
    px = [100.0 + 0.5 * i for i in range(257)] + [80.0, 300.0, 300.0]
    label, dev, conf = M.trend_regime(px)
    assert label == "chop" and abs(dev) >= M.REGIME_HIGH
    assert conf == "medium"


def test_bull_keeps_high_confidence():
    px = [100.0 + 0.5 * i for i in range(260)]
    assert M.trend_regime(px)[2] == "high"


def test_pe_trailing_first():
    assert pe_from_info({"trailingPE": 12.0, "forwardPE": 9.0}) == 12.0


def test_pe_forward_only_when_profitable():
    assert pe_from_info({"forwardPE": 9.0, "trailingEps": 2.5}) == 9.0
    assert pe_from_info({"forwardPE": 9.0, "trailingEps": -1.2}) is None
    assert pe_from_info({"forwardPE": 9.0, "trailingEps": 0}) is None
    assert pe_from_info({"forwardPE": 9.0}) is None
    assert pe_from_info({"forwardPE": 9.0, "trailingEps": "n/a"}) is None
    assert pe_from_info({}) is None


def test_scoring_stage_drops_stale_score(monkeypatch):
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE scores (symbol VARCHAR PRIMARY KEY, composite DOUBLE)")
    conn.execute("INSERT INTO scores VALUES ('OLD', 80), ('KEEP', 70)")
    monkeypatch.setattr(analysis, "components_for", lambda c, s: {})
    monkeypatch.setattr(analysis, "_instrument_class", lambda c, s: None)
    monkeypatch.setattr(analysis.score_model, "composite",
                        lambda comps, cls: {"composite": None})
    monkeypatch.setattr(analysis, "_record", lambda *a, **k: {})
    analysis._scoring_stage(conn, "run", ["OLD"])
    left = [r[0] for r in conn.execute("SELECT symbol FROM scores").fetchall()]
    assert left == ["KEEP"]


def test_drop_score_never_raises():
    analysis.drop_score(duckdb.connect(":memory:"), "X")   # no scores table
