"""v10.17.0: the plan's pot split is the one source of truth for targets."""
from __future__ import annotations

from datetime import date

from pytest import approx

from quant.engine import plan as P


def _row(sym, tier, target):
    return {"symbol": sym, "tier": tier, "target": target}


def test_holding_targets_are_weights_inside_the_pot():
    rows = [_row("A", "FORTRESS", 0.5), _row("B", "FORTRESS", 0.1),
            _row("C", "ALPHA", 0.2), _row("D", "ALPHA", 0.2)]
    out = P.pot_targets(rows, {"core": 80, "active": 20, "spec": 0})
    assert round(out["A"], 4) == round(0.8 * 5 / 6, 4)
    assert round(out["B"], 4) == round(0.8 * 1 / 6, 4)
    assert out["C"] == approx(0.1) and out["D"] == approx(0.1)
    assert abs(sum(out.values()) - 1.0) < 1e-9


def test_scale_of_holding_targets_does_not_matter():
    a = P.pot_targets([_row("A", "FORTRESS", 0.5), _row("B", "FORTRESS", 0.1)],
                      {"core": 60, "active": 40, "spec": 0})
    b = P.pot_targets([_row("A", "FORTRESS", 0.05), _row("B", "FORTRESS", 0.01)],
                      {"core": 60, "active": 40, "spec": 0})
    assert a == approx(b)


def test_pot_without_any_target_is_split_equally():
    out = P.pot_targets([_row("C", "ALPHA", None), _row("D", "ALPHA", None)],
                        {"core": 60, "active": 40, "spec": 0})
    assert out == approx({"C": 0.2, "D": 0.2})


def test_untargeted_holding_in_targeted_pot_keeps_no_target():
    out = P.pot_targets([_row("C", "ALPHA", 0.2), _row("D", "ALPHA", None)],
                        {"core": 60, "active": 40, "spec": 0})
    assert out == approx({"C": 0.4})


def test_card_names_an_empty_pot_and_drops_the_mismatch_warning():
    s = P.PlanSettings(income=600, spending=300, pots={"core": 60, "active": 30, "spec": 10},
                       spec_cap=10, configured=True)
    holdings = [{"symbol": "A", "tier": "FORTRESS", "value_eur": 600, "target_weight": 0.6},
                {"symbol": "C", "tier": "ALPHA", "value_eur": 400, "target_weight": 0.3}]
    w = P.waterfall(s, 0, 0, holdings)
    assert w["empty_pots"] == ["spec"]
    text = " ".join(P.card_lines(s, w, date(2026, 12, 1)))
    assert "speculative pot (10%) has no holding yet" in text
    assert "holding targets add up" not in text


def test_holdings_view_uses_plan_pots(monkeypatch):
    from quant.engine import holdings_view as HV

    monkeypatch.setattr(P, "load_settings", lambda *a, **k: P.PlanSettings(
        pots={"core": 70, "active": 30, "spec": 0}, configured=True))
    hs = [{"symbol": "A", "tier": "FORTRESS"}, {"symbol": "C", "tier": "ALPHA"}]
    assert HV._plan_targets(hs, {"A": 0.5, "C": 0.2}) == approx({"A": 0.7, "C": 0.3})


def test_holdings_view_keeps_saved_targets_without_plan(monkeypatch):
    from quant.engine import holdings_view as HV

    monkeypatch.setattr(P, "load_settings", lambda *a, **k: P.PlanSettings())
    hs = [{"symbol": "A", "tier": "FORTRESS"}]
    assert HV._plan_targets(hs, {"A": 0.5}) == {"A": 0.5}


def test_no_personal_holdings_hardcoded_in_user_data():
    from quant.data import user_data

    assert not hasattr(user_data, "LEGACY_TARGETS_PCT")
    assert not hasattr(user_data, "migrate_targets_into_tiers")


def test_default_core_fund_comes_from_the_shortlist():
    from quant.engine.core_funds import recommend
    from quant.engine.invest_plan import _core_fund

    assert _core_fund()[0] == recommend(1)[0]["symbol"]
