"""v10.11.0: watch lines show how close each holding is to an action."""
import pytest

from quant.engine import action_taxonomy as T
from quant.engine.notify import build_digest
from quant.engine.telegram_bot import COMMANDS, HELP

HOLD = [
    {"symbol": "CORE", "name": "Core ETF", "tier": "FORTRESS", "pnl_pct": -0.3},
    {"symbol": "ACT", "name": "Active Co", "tier": "ALPHA", "pnl_pct": -0.11},
]
SCORES = {"CORE": {"composite": 63}, "ACT": {"composite": 84}}
IDEAS = [{"symbol": "IDEA", "score": 82.0}, {"symbol": "ACT", "score": 84.0}]


def test_active_line_shows_alert_distance_and_swap_bar():
    lines = T.watch_lines(HOLD, SCORES, IDEAS)
    act = next(x for x in lines if "ACT" in x)
    assert "score 84" in act
    assert "-11% vs paid (alert at -20%)" in act
    assert "best alternative IDEA 82 (swap above 89)" in act


def test_core_has_no_drawdown_or_swap():
    core = next(x for x in T.watch_lines(HOLD, SCORES, IDEAS) if "CORE" in x)
    assert "vs paid" not in core and "alternative" not in core


def test_unscored_active_never_gets_swap_bar():
    lines = T.watch_lines([{"symbol": "X", "tier": "ALPHA", "pnl_pct": 0.1}], {}, IDEAS)
    assert lines and "alternative" not in lines[0]


def test_digest_watching_replaces_holdings():
    text = build_digest({"today": __import__("datetime").date(2026, 12, 1),
                         "items": [], "holdings": ["A: 50%"], "watch": ["A: score 60"]})
    assert "Watching:" in text and "Holdings:" not in text


def test_watch_command_listed():
    assert "watch" in [c for c, _ in COMMANDS] and "/watch" in HELP


def test_swap_needs_trusted_score_and_fee_share():
    ideas = [{"symbol": "IDEA", "score": 95.0}]
    big = [{"symbol": "ACT", "tier": "ALPHA", "value_eur": 300.0}]
    small = [{"symbol": "ACT", "tier": "ALPHA", "value_eur": 150.0}]
    assert T.swap_items(big, ideas, {"ACT": {"composite": 50, "confidence": "high"}})
    assert not T.swap_items(big, ideas, {"ACT": {"composite": 50, "confidence": "low"}})
    assert not T.swap_items(small, ideas, {"ACT": {"composite": 50, "confidence": "high"}})


def test_class_command_sets_and_lists(tmp_path, monkeypatch):
    from quant.engine import telegram_bot as B
    from quant.portfolio import tier_manager as tm

    f = tmp_path / "tiers.csv"
    monkeypatch.setattr(tm.paths, "DATA_TIERS", str(f))
    assert "Saved: NEW is active, target 10%" in B._cmd_class(["new", "active", "10%"])
    assert "Saved: NEW is spec, no target" in B._cmd_class(["NEW", "spec"])
    listing = B._cmd_class([])
    assert "NEW: spec" in listing and listing.count("NEW") == 1
    B._cmd_class(["Y", "core", "60"])
    assert "Over 100%" in B._cmd_class(["X", "core", "50"])

    with pytest.raises(ValueError):
        B._cmd_class(["NEW", "bogus"])


def test_set_with_a_class_word_sets_the_pot(tmp_path, monkeypatch):
    from quant.engine import telegram_bot as B
    from quant.portfolio import tier_manager as tm

    monkeypatch.setattr(tm.paths, "DATA_TIERS", str(tmp_path / "tiers.csv"))
    s = B.Session()
    assert B.handle("/set NEW active 10", s).startswith("Saved: NEW is active")
    assert s.pending is None
