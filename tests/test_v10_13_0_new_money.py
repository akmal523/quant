"""v10.13.0: drift fixed with new money; sale proceeds go to the neediest pot."""
from datetime import date

from quant.engine import action_taxonomy as T
from quant.engine import plan as P

D = date(2026, 12, 1)


def tr(d, sym, action, amt):
    return {"date": date(2026, 11, d), "symbol": sym, "action": action, "amount_eur": amt}


def test_proceeds_are_spent_by_later_buys_not_by_plan_buys():
    trades = [tr(9, "X", "sell", 259.05), tr(9, "Y", "buy", 100.0),
              tr(10, "W", "buy", 200.0)]          # W 200 is the savings plan
    assert P.pending_proceeds(trades, {"W": 200.0}, D) == 159.05
    assert P.pending_proceeds(trades, {}, D) == 0.0


def test_buys_before_a_sale_do_not_count_and_old_sales_expire():
    trades = [tr(1, "Y", "buy", 500.0), tr(2, "X", "sell", 300.0)]
    assert P.pending_proceeds(trades, {}, D) == 300.0
    assert P.pending_proceeds(trades, {}, date(2027, 2, 1)) == 0.0


def test_proceeds_target_skips_full_spec_pot():
    w = {"gaps": {"core": -3.0, "active": 2.0, "spec": -1e9}}
    assert P.proceeds_target(w) == "active"


def hold(sym, tier, cur, tgt, value):
    return {"symbol": sym, "name": sym, "tier": tier, "current_weight": cur,
            "target_weight": tgt, "value_eur": value}


BOOK = [hold("W", "FORTRESS", 0.70, 0.60, 700.0), hold("A", "ALPHA", 0.10, 0.20, 100.0),
        hold("B", "ALPHA", 0.20, 0.20, 200.0)]


def test_reinvest_goes_to_the_holding_furthest_below_target_in_the_pot():
    items = T.reinvest_items(162.0, "active", BOOK)
    assert [(i["symbol"], i["amount_eur"], i["evidence"]) for i in items] == \
        [("A", 160.0, "Sale proceeds")]
    assert T.reinvest_items(20.0, "active", BOOK) == []
    assert T.reinvest_items(100.0, "spec", BOOK)[0]["symbol"] is None


def test_build_merges_free_money_and_proceeds_into_one_buy():
    items = T.build(BOOK, budget=100.0, proceeds=150.0, proceeds_pot="active")
    buys = [i for i in items if i["symbol"] == "A"]
    assert len(buys) == 1 and buys[0]["amount_eur"] == 250.0
