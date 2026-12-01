"""v10.15.0: the core-fund shortlist inside the plan, and user-added funds."""
import pytest

from quant.engine import core_funds as CF
from quant.engine import plan as P

SL = [
    {"symbol": "ALLW", "name": "All World", "index_key": "ALL_WORLD", "ter_pct": 0.14,
     "isin": "", "distribution": "acc", "ter_checked": ""},
    {"symbol": "WRLD", "name": "World A", "index_key": "WORLD", "ter_pct": 0.30,
     "isin": "", "distribution": "acc", "ter_checked": ""},
    {"symbol": "WRLD2", "name": "World B", "index_key": "WORLD", "ter_pct": 0.12,
     "isin": "", "distribution": "acc", "ter_checked": ""},
]


def test_no_core_fund_gets_one_recommendation():
    lines = P.core_lines([{"symbol": "X", "tier": "ALPHA"}], SL)
    assert len(lines) == 1 and "All World (ALLW" in lines[0]


def test_core_checks_flag_sector_fund_and_cheaper_twin():
    h = [{"symbol": "WRLD", "name": "World A", "tier": "FORTRESS"},
         {"symbol": "DEF", "name": "Defence ETF", "tier": "FORTRESS"}]
    lines = P.core_lines(h, SL)
    assert any("Defence ETF is not a broad world fund" in x for x in lines)
    assert any("World B tracks the same market" in x and "do not sell" in x for x in lines)


def test_card_shows_core_notes_and_skips_without_shortlist():
    s = P.PlanSettings(income=600, spending=300, configured=True)
    h = [{"symbol": "DEF", "name": "Defence ETF", "tier": "FORTRESS", "value_eur": 100}]
    with_sl = P.card_lines(s, P.waterfall(s, 0, 0, h, SL))
    assert any(x.startswith("Core funds: Defence ETF") for x in with_sl)
    assert not any(x.startswith("Core funds") for x in P.card_lines(s, P.waterfall(s, 0, 0, h)))


def test_add_user_fund_validates_and_overrides(tmp_path):
    f = str(tmp_path / "user.csv")
    CF.add_user_fund("abc.de", "world", "0,10", "My World", user_path=f)
    CF.add_user_fund("ABC.DE", "WORLD", 0.09, "My World", user_path=f)
    rows = CF.load_shortlist(user_path=f)
    mine = [r for r in rows if r["symbol"] == "ABC.DE"]
    assert len(mine) == 1 and mine[0]["ter_pct"] == 0.09
    with pytest.raises(ValueError):
        CF.add_user_fund("X", "MOON", 0.1, user_path=f)
    with pytest.raises(ValueError):
        CF.add_user_fund("X", "WORLD", 5, user_path=f)


def test_plan_funds_reply_lists_and_explains():
    text = CF.shortlist_reply(SL)
    assert "One fund: All World (ALLW)" in text and "/plan fund add" in text
