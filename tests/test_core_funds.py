"""Behaviour tests for the core fund shortlist."""
from __future__ import annotations

from quant.engine import core_funds as cf

HEADER = "symbol,isin,name,index_key,ter_pct,distribution,ter_checked\n"


def _sl():
    return cf.load_shortlist(user_path="/nonexistent/none.csv")


def test_bundled_list_has_required_indices():
    keys = {f["index_key"] for f in _sl()}
    assert {"ALL_WORLD", "ACWI", "ACWI_IMI", "WORLD", "EM", "SP500", "EUROPE"} <= keys
    assert all(isinstance(f["ter_pct"], float) and f["ter_pct"] > 0 for f in _sl())


def test_overlaps_containment_and_equivalence():
    assert cf.overlaps("WORLD", "WORLD")
    assert cf.overlaps("ACWI", "ALL_WORLD") and cf.overlaps("ALL_WORLD", "ACWI")
    assert cf.overlaps("WORLD", "SP500") and cf.overlaps("SP500", "WORLD")
    assert cf.overlaps("ACWI_IMI", "EM")
    assert not cf.overlaps("SP500", "EUROPE")
    assert not cf.overlaps("WORLD", "EM")


def test_recommend_one_is_cheapest_world_style():
    sl = [
        {"symbol": "A", "name": "A", "isin": "i", "index_key": "ALL_WORLD", "ter_pct": 0.20},
        {"symbol": "B", "name": "B", "isin": "i", "index_key": "ACWI_IMI", "ter_pct": 0.15},
        {"symbol": "C", "name": "C", "isin": "i", "index_key": "WORLD", "ter_pct": 0.05},
    ]
    r = cf.recommend(1, sl)
    assert [x["symbol"] for x in r] == ["B"] and r[0]["weight"] == 1.0


def test_recommend_two_world_plus_em():
    r = cf.recommend(2, _sl())
    assert [x["weight"] for x in r] == [0.90, 0.10]
    by = {f["symbol"]: f for f in _sl()}
    assert by[r[0]["symbol"]]["index_key"] == "WORLD"
    assert by[r[0]["symbol"]]["ter_pct"] == min(
        f["ter_pct"] for f in _sl() if f["index_key"] == "WORLD")
    assert by[r[1]["symbol"]]["index_key"] == "EM"
    assert set(r[0]) == {"symbol", "name", "isin", "ter_pct", "weight"}


def test_check_core_sector_symbol():
    notes = cf.check_core([{"symbol": "5J50.DE", "name": "Semis"}], _sl())
    assert notes == ["Semis is not a broad world fund on the shortlist; "
                     "a sector or theme fund fits the active pot better."]


def test_check_core_overlap():
    h = [{"symbol": "EUNL.DE", "name": "World"}, {"symbol": "SXR8.DE", "name": "S&P"}]
    notes = cf.check_core(h, _sl())
    assert "World and S&P overlap (one index contains the other); one of them is enough." in notes
    assert not cf.check_core([{"symbol": "EUNL.DE", "name": "W"},
                              {"symbol": "IS3N.DE", "name": "E"}], _sl())


def test_check_core_cheaper_twin():
    def fund(sym, key, ter):
        return {"symbol": sym, "name": f"Fund {sym}", "isin": "i", "index_key": key,
                "ter_pct": ter}
    sl = [fund("A", "WORLD", 0.30), fund("B", "WORLD", 0.20), fund("C", "ACWI", 0.25),
          fund("D", "ALL_WORLD", 0.15)]
    notes = cf.check_core([{"symbol": "A", "name": "Old"}], sl)
    assert notes == ["Fund B tracks the same market for 0.10% less per year; "
                     "switch the savings plan, do not sell."]
    # equivalent index counts: ACWI vs cheaper ALL_WORLD, gap exactly 0.10
    n = cf.check_core([{"symbol": "C", "name": "Acwi"}], sl)
    assert n and n[0].startswith("Fund D tracks")
    # gap below 0.10 points gives no note
    assert not cf.check_core([{"symbol": "B", "name": "B"}], sl)
    # real bundled list: 0.08 gap is under the threshold
    assert not cf.check_core([{"symbol": "EUNL.DE", "name": "World"}], _sl())


def test_user_file_overrides_bundled(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text(HEADER + "EUNL.DE,IE00B4L5Y983,Mine,WORLD,0.01,acc,2026-12\n"
                 "NEW.DE,IE0000000001,New,EM,0.30,acc,2026-12\n")
    sl = cf.load_shortlist(str(p))
    by = {f["symbol"]: f for f in sl}
    assert by["EUNL.DE"]["name"] == "Mine" and by["EUNL.DE"]["ter_pct"] == 0.01
    assert "NEW.DE" in by and len(sl) == len(_sl()) + 1
    assert cf.recommend(2, sl)[0]["symbol"] == "EUNL.DE"


def test_broken_user_file_returns_bundled(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text(HEADER + "X.DE,i,n,WORLD,not-a-number,acc,2026-12\n")
    assert cf.load_shortlist(str(p)) == _sl()


def test_plan_split_rounding_and_sum():
    f = [{"symbol": "W", "weight": 0.9}, {"symbol": "E", "weight": 0.1}]
    s = cf.plan_split(f, 100)
    assert s == {"W": 90.0, "E": 10.0}
    s = cf.plan_split(f, 133)  # 130 usable
    assert sum(s.values()) == 130 and s["E"] == 15.0 and s["W"] == 115.0
    assert cf.plan_split([{"symbol": "W", "weight": 1.0}], 47.0) == {"W": 45.0}
    assert cf.plan_split(f, 3) == {"W": 0.0, "E": 0.0}
