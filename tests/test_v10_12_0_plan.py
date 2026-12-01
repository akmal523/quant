"""v10.12.0: the monthly money plan (waterfall into pots), /plan and setup."""
from datetime import date

import pytest

from quant.engine import plan as P

H = [{"symbol": "W", "tier": "FORTRESS", "value_eur": 630.0},
     {"symbol": "A", "tier": "ALPHA", "value_eur": 370.0}]


def settings(**kw):
    base = dict(income=600, spending=300, cash_goal=10000, cash_share=1 / 3,
                invest_goal=3000, pots={"core": 60, "active": 40, "spec": 0},
                spec_cap=2, configured=True)
    return P.PlanSettings(**{**base, **kw})


def test_waterfall_fills_in_order():
    w = P.waterfall(settings(), 9500, 200, H)
    assert w["spare"] == 300 and w["to_cash"] == 100 and w["invest"] == 200
    assert w["free"] == 0 and w["shortfall"] == 0
    assert w["suggested_plan"] == 120          # 200 invest x 60% core
    assert w["cash_months"] == 5               # 500 open / 100 a month


def test_cash_goal_caps_the_cash_share():
    w = P.waterfall(settings(), 9950, 200, H)
    assert w["to_cash"] == 50 and w["invest"] == 250 and w["free"] == 50


def test_reached_cash_goal_sends_everything_to_investing():
    w = P.waterfall(settings(), 12000, 200, H)
    assert w["to_cash"] == 0 and w["invest"] == 300 and w["cash_months"] == 0


def test_free_money_goes_to_pot_furthest_below_target():
    w = P.waterfall(settings(), 20000, 200, H)   # core 63% vs 60, active 37% vs 40
    assert w["free"] == 100 and w["free_to"] == "active"


def test_small_free_money_is_carried_over():
    w = P.waterfall(settings(), 9990, 200, H)    # 10 to cash, 290 invest, 90 free
    assert w["free_to"] == "active"
    w = P.waterfall(settings(cash_goal=0), 0, 290, H)  # 10 free
    assert w["free_to"] is None and w["carry"] == 10


def test_full_spec_pot_never_receives_free_money():
    h = [*H, {"symbol": "S", "tier": "SPECULATIVE", "value_eur": 100.0}]
    s = settings(pots={"core": 50, "active": 30, "spec": 20}, spec_cap=5)
    w = P.waterfall(s, 20000, 0, h)
    assert w["free_to"] != "spec"


def test_plan_larger_than_spare_is_a_shortfall():
    w = P.waterfall(settings(income=400), 9500, 200, H)
    assert w["shortfall"] > 0
    lines = P.card_lines(settings(income=400), w, date(2026, 12, 1))
    assert any("runs partly from cash" in x for x in lines)


def test_card_lines_are_sentences_with_eta():
    s = settings()
    lines = P.card_lines(s, P.waterfall(s, 9500, 200, H), date(2026, 12, 1))
    assert lines[0].startswith("Income 600 EUR a month")
    assert any("until 10,000 EUR" in x and "May 2027" in x for x in lines)
    assert any("suggests 120 EUR" in x for x in lines)
    assert lines[-1].startswith("Pots now vs target: Core 63% (60%)")


def test_unconfigured_card_says_how_to_start():
    lines = P.card_lines(P.PlanSettings(), P.waterfall(P.PlanSettings(), 0, 0, []))
    assert "/plan income" in lines[0]


def test_edit_pot_rebalances_the_others_and_lifts_the_cap():
    s = P.apply_edit(settings(pots={"core": 80, "active": 18, "spec": 2}), "spec", 10)
    assert s.pots["spec"] == 10 and abs(sum(s.pots.values()) - 100) < 0.01
    assert s.pots["core"] > s.pots["active"] and s.spec_cap >= 10


def test_edit_share_accepts_percent_and_rejects_nonsense():
    assert P.apply_edit(settings(), "share", "40%").cash_share == pytest.approx(0.4)
    with pytest.raises(ValueError):
        P.apply_edit(settings(), "income", "abc")
    with pytest.raises(ValueError):
        P.apply_edit(settings(), "colour", 3)
    with pytest.raises(ValueError):
        P.apply_edit(settings(), "income", -5)


def test_save_and_load_round_trip(tmp_path):
    f = str(tmp_path / "plan.yaml")
    P.save_settings(settings(), f)
    got = P.load_settings(f)
    assert got.configured and got.income == 600 and got.pots["active"] == 40
    (tmp_path / "bad.yaml").write_text(":::")
    assert not P.load_settings(str(tmp_path / "bad.yaml")).configured


def test_defaults_from_income_alone():
    s = P.defaults_for(1000)
    assert s.spending == 500 and s.cash_goal == 1500 and s.pots == P.DEFAULT_POTS


def test_plan_command_listed_and_edits(tmp_path, monkeypatch):
    from quant.engine import telegram_bot as B

    monkeypatch.setattr(P, "_path", lambda: str(tmp_path / "plan.yaml"))
    assert "plan" in [c for c, _ in B.COMMANDS] and "/plan FIELD VALUE" in B.HELP
    assert "/plan income" in B._cmd_plan([])
    out = B._cmd_plan(["income", "800"])
    assert out.startswith("Saved.") and "800 EUR" in out
    with pytest.raises(ValueError):
        B._cmd_plan(["income"])
