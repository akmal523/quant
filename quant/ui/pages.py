"""
pages.py — the five pages of the one workflow (v10.8.3; read-only since v10.8.10).

Portfolio (home), Update holdings, History, Full analysis, Settings. Each page
reads the ONE live source: the holdings view (positions + tiers + targets), the
value series, the timed decision list, the ledger and the tax engine. No cash.
"""
from __future__ import annotations

from datetime import date as _date

import pandas as pd
import streamlit as st

from quant import paths
from quant.engine.decisions import format_item_line, open_since_line
from quant.ui import columns as COLS
from quant.ui import copy as C
from quant.ui import render as R

# The instrument classes the user may pick, in plain words (no "cash").
_TYPE_OPTIONS = {"Stock": "EQUITY", "Fund (ETF)": "ETF", "Commodity": "COMMODITY"}
# v10.8.8 (R-P1): the read-only identity column never enters the diff/validation.
_DERIVED_COLS = ["Name"]


def _holdings() -> list[dict]:
    """The live holdings view (positions + tiers + targets). Never raises."""
    from quant.engine.holdings_view import holdings_view

    return holdings_view()


# Advice-log status in plain words (P2): done by the user vs no longer advised.
_STATUS_WORDS = {"open": "open", "done": "done by you", "closed": "no longer advised"}


def _now_target(h: dict) -> str:
    """'46% / 50%', or '46% / no target' when no target is set."""
    now = f"{float(h.get('current_weight') or 0) * 100:.0f}%"
    tgt = h.get("target_weight")
    return f"{now} / {'no target' if tgt is None else f'{float(tgt) * 100:.0f}%'}"


def _total_value(holdings: list[dict], portfolio) -> float:
    if holdings:
        return sum(float(h.get("value_eur") or 0) for h in holdings)
    if portfolio is not None and not portfolio.empty:
        return float(portfolio["Current_Value_EUR"].sum())
    return 0.0


def _total_value_store() -> float | None:
    """The Total value (invested only) from the valuation store (T3; v10.8.7 R-C1).

    None when no store row exists. Cash is not an entity, so there is no cash term.
    """
    from quant.engine import mtm

    lt = mtm.latest_total()
    if not lt:
        return None
    return float(lt.get("value_eur") or 0)


def _since_first_pct(series) -> float | None:
    """Return since the first stored value, in percent, net of deposits.

    v10.8.10: Modified Dietz over the ledger flows (:mod:`quant.engine.flows`);
    the old last/first ratio counted every later buy as a gain.
    """
    if series is None or len(series) < 2:
        return None
    from quant.data.database import read_only_connection
    from quant.engine.flows import load_flows, since_first_return

    try:
        with read_only_connection() as conn:
            flows = load_flows(conn)
    except Exception:  # noqa: BLE001
        flows = []
    points = list(zip(series["date"], series["value_eur"], strict=True))
    ret = since_first_return(points, flows)
    return None if ret is None else ret * 100.0


def _render_tasks() -> None:
    """Stateful task items in the action area (T4), not a floating banner."""
    from quant.data.database import read_only_connection, write_connection
    from quant.engine import reminders

    try:
        with read_only_connection() as conn:
            rem = reminders.savings_plan_reminder(conn)
    except Exception:  # noqa: BLE001
        rem = None
    if not rem:
        return
    st.markdown(f"**{C.SEC_TASKS}**")
    st.write(rem["message"])
    if st.button(C.BTN_REMINDER_DONE, key="sav_done"):
        try:
            with write_connection() as conn:
                reminders.dismiss(conn)
            st.rerun()
        except Exception:  # noqa: BLE001
            st.error("Could not save. Nothing was written.")


def _invest_session_items() -> list[dict]:
    """The items pushed by 'Add to today's list' (T8), This-month horizon."""
    return list(st.session_state.get("_invest_items", []))


def _idea_rows() -> list[dict]:
    """Idea candidates (T2): watched non-held symbols with composite >= IDEA_FLOOR."""
    from quant.engine.today_list import idea_rows

    return idea_rows(_holdings(), _scores_map())


def _scores_map() -> dict:
    """The scores store as ``{symbol: {composite, structural_grade}}`` (T4)."""
    from quant.engine.today_list import scores_map

    return scores_map()


def _render_what_to_do(holdings: list[dict]) -> None:
    """The ONE list: Today / This month, four verb classes, stateful and paired.

    v10.8.10 (R-C4): read-only. The writers persist the list
    (:func:`quant.engine.today_list.persist`); this only annotates each item with
    its logged ``open_since``. "Mark done" is a user action and may write.
    """
    st.subheader(C.SEC_WHAT_TO_DO)
    from quant.data.database import write_connection
    from quant.engine import advice_state
    from quant.engine.today_list import build_items, idea_rows

    scores = _scores_map()
    ideas = idea_rows(holdings, scores)
    items = build_items(holdings, regime=R.read_regime(), scores=scores, ideas=ideas)
    items = advice_state.annotate(items + _invest_session_items())
    if not items:
        st.write(C.WHAT_TO_DO_EMPTY)
        return
    for horizon in (C.HORIZON_TODAY, C.HORIZON_MONTH):
        group = [it for it in items if it["horizon"] == horizon]
        if not group:
            continue
        st.markdown(f"**{horizon}**")
        for it in group:
            line = _item_line(it, holdings, ideas)
            st.write(line)
            cls = C.CLASS_LABELS.get(it["class"], it["class"])
            caption = f"{cls} — {it['reason']}"
            since = open_since_line(it)
            if since:
                caption += f" ({since})"
            st.caption(caption)
            done_key = it.get("id") or "_".join(
                str(it.get(f) or "") for f in ("verb", "symbol", "horizon"))
            if st.button("Mark done", key=f"adv_done_{done_key}"):
                try:
                    with write_connection() as conn:
                        advice_state.mark_item_done(conn, it)
                    st.rerun()
                except Exception:  # noqa: BLE001
                    st.error("Could not save. Nothing was written.")


def _item_line(it: dict, holdings: list[dict], ideas: list[dict]) -> str:
    """The single line for one item (T3/T5/D8): swap pairs, sells pair, else verb."""
    verb = str(it.get("verb") or "")
    if verb == "swap":
        tgt = it.get("target_name") or it.get("target_symbol") or "an idea"
        amount = float(it.get("amount_eur") or 0)
        return f"Sell ~{amount:.0f} EUR of {it.get('label')} -> buy {tgt}"
    if verb == "sell_part" or it.get("direction") == C.DIRECTION_SELL:
        from quant.engine.pairing import paired_line

        return paired_line({**it, "label": it.get("label") or it.get("symbol")},
                           holdings=holdings, candidates=ideas)
    return format_item_line(it)


def page_home() -> None:
    """Portfolio home: value header, chart, tasks, what to do, holdings, invest."""
    st.title("Portfolio")
    holdings = _holdings()
    portfolio = R.load_portfolio()
    total = _total_value_store()
    if total is None:
        total = _total_value(holdings, portfolio)
    day_eur, day_pct, _day = _day_delta()
    series = R.read_value_series()
    first_pct = _since_first_pct(series)

    st.metric("Total value", C.fmt_eur_whole(total))
    # v10.8.8 (R-P3): the ONE delta badge owns the sign -> icon/color/text.
    R.render_delta_badge(day_eur, day_pct, label="vs previous close:")
    # v10.8.5 (D7): the "as of" date is the valuation store's latest date, so the
    # caption and the chart tail can never disagree.
    when = _as_of_date()
    st.caption(f"Prices {C.AS_OF_DATE.format(date=C.fmt_date(when))}.")
    if first_pct is not None:
        st.caption(f"since first purchase: {first_pct:+.1f}%")

    _render_plan()
    R._render_value_chart(holdings)

    _render_tasks()
    _render_what_to_do(holdings)

    st.subheader("Holdings")
    rows = []
    for h in holdings:
        rows.append({
            "Holding": R.label_for(h.get("name") or h["symbol"], h["symbol"]),
            "Class": C.CLASS_LABELS.get(str(h.get("tier", "")).upper(), h.get("tier", "")),
            "Value (EUR)": round(float(h.get("value_eur") or 0), 2),
            "Now / Target": _now_target(h),
        })
    # v10.8.7 (R-C1): no cash row. Uninvested cash is not an entity.
    # v10.8.9 (R-F1): the table is rendered from its declared spec.
    home_df = pd.DataFrame(rows, columns=COLS.table_column_order("home_holdings"))
    st.dataframe(home_df, width="stretch", hide_index=True,
                 column_config=COLS.table_column_config("home_holdings"))
    if not holdings:
        st.info("Add what you own on the Holdings page.")

    _render_invest_block(holdings)


def _plan_form(s, key: str) -> dict | None:
    """The plan questions with the current values (or defaults). Returns the
    answers when submitted, else None."""
    from quant.engine import plan as P

    with st.form(key):
        income = st.number_input("Income per month (EUR)", min_value=0.0, step=50.0,
                                 value=float(s.income))
        spending = st.number_input(
            "Spending budget per month (EUR): food, transport, gifts. "
            "Left empty (0) it is half of your income.",
            min_value=0.0, step=25.0, value=float(s.spending))
        cash_goal = st.number_input(
            "Cash goal (EUR): money you keep in the account, not invested. "
            "0 means three months of spending.",
            min_value=0.0, step=500.0, value=float(s.cash_goal))
        share = st.slider("Share of what is left that goes to cash until the goal",
                          0, 100, int(round(s.cash_share * 100)), step=5)
        invest_goal = st.number_input("Investment goal (EUR, optional)", min_value=0.0,
                                      step=500.0, value=float(s.invest_goal))
        st.caption("Pots: how your invested money is split. Core = broad funds by "
                   "savings plan, never sold. Active = single stocks and themes. "
                   "Speculative = small bets.")
        c1, c2, c3, c4 = st.columns(4)
        core = c1.number_input("Core %", 0.0, 100.0, float(s.pots["core"]), step=5.0)
        active = c2.number_input("Active %", 0.0, 100.0, float(s.pots["active"]), step=5.0)
        spec = c3.number_input("Speculative %", 0.0, 100.0, float(s.pots["spec"]), step=1.0)
        cap = c4.number_input("Speculative cap %", 0.0, 100.0, float(s.spec_cap), step=1.0)
        if not st.form_submit_button("Save plan", type="primary"):
            return None
    if income <= 0:
        st.error("Enter your monthly income first.")
        return None
    spending = spending or round(income * P.DEFAULT_SPENDING_SHARE)
    return {"income": income, "spending": spending,
            "cash_goal": cash_goal or spending * P.DEFAULT_CASH_GOAL_MONTHS,
            "cash_share": share / 100.0, "invest_goal": invest_goal,
            "pots": P.normalize_pots({"core": core, "active": active, "spec": spec}),
            "spec_cap": cap}


def _render_plan() -> None:
    """The "Your plan" card; the setup questions when there is no plan yet."""
    from dataclasses import replace

    from quant.engine import plan as P

    s, _w, lines = P.current()
    if not s.configured:
        st.subheader("Set up your plan")
        st.caption("Five questions. Every answer has a default and can be changed "
                   "later here or with /plan in Telegram.")
        answers = _plan_form(P.defaults_for(0.0), "plan_setup")
        if answers:
            P.save_settings(replace(s, configured=True, **answers))
            st.rerun()
        return
    st.subheader("Your plan")
    st.markdown("\n".join(f"- {x}" for x in lines))
    st.caption("Quant-AI applies the rules you set; it is not financial advice.")
    with st.expander("Change the plan"):
        answers = _plan_form(s, "plan_edit")
        if answers:
            before = set(lines)
            P.save_settings(replace(s, configured=True, **answers))
            _s, _w, after = P.current()
            changed = [x for x in after if x not in before]
            st.success("Saved. " + (" ".join(changed) if changed else "Nothing else changes."))


def _day_delta() -> tuple[float, float, object]:
    from quant.engine import mtm

    return mtm.day_delta()


def _as_of_date():
    """The valuation store's latest date, else the latest market bar (D7)."""
    from quant.engine import mtm

    return mtm.latest_price_date() or R.latest_bar_date()


def _render_invest_block(holdings: list[dict]) -> None:
    """The class-based invest block (T8): amount + presets, a class plan, add."""
    st.subheader(C.SEC_INVEST)
    # v10.14.0: no risk profiles; the pot split comes from your plan (Home ->
    # Your plan) or, when set, from the holding targets.
    strategy = "plan"

    st.caption(C.INVEST_PRESET_HINT)
    p1, p2, p3 = st.columns(3)
    for col, val in ((p1, 50.0), (p2, 100.0), (p3, 500.0)):
        if col.button(C.fmt_eur_whole(val), key=f"inv_preset_{int(val)}",
                      width="stretch"):
            st.session_state["invest_amount"] = val
            st.rerun()
    amount = st.number_input(C.INVEST_AMOUNT_LABEL, min_value=0.0, value=0.0,
                             step=10.0, key="invest_amount")
    if amount <= 0:
        return
    from quant.engine.invest_plan import propose_by_class

    plan = propose_by_class(amount, holdings, strategy,
                            candidates=_idea_rows(),
                            open_advice=_open_advice_items(holdings))
    # v10.8.9 (R-F1): keys are the spec names; headers come from the spec config.
    class_rows = [{
        "Class": C.CLASS_LABELS.get(r["tier"], r["tier"]),
        "Now": f"{r['now_pct']:.0f}%",
        "Target": f"{r['target_pct']:.0f}%",
        "Suggested": round(float(r["suggested_eur"] or 0), 2),
    } for r in plan["classes"]]
    st.dataframe(pd.DataFrame(class_rows,
                              columns=COLS.table_column_order("invest_class")),
                 width="stretch", hide_index=True,
                 column_config=COLS.table_column_config("invest_class"))
    # T3: the one-off sum is separate from the savings-plan EUR/m increase.
    st.caption(f"Suggested sums to {C.fmt_eur(plan['total'])} of {C.fmt_eur(amount)}.")
    if plan["savings_plan_eur_month"] > 0:
        st.caption(f"+{C.fmt_eur(plan['savings_plan_eur_month'])}/m savings plan.")
    for ex in plan["excluded"]:
        st.caption(f"{ex['name']}: {ex['reason']}")
    if not plan["orders"] and not plan["savings_plan"]:
        st.write(C.INVEST_NOTHING)
        return
    order_rows = [{
        "Holding": R.label_for(o["name"], o["symbol"]),
        "Amount": round(float(o["amount_eur"] or 0), 2),
        "How": o["how"],
    } for o in (plan["orders"] + plan["savings_plan"])]
    st.dataframe(pd.DataFrame(order_rows,
                              columns=COLS.table_column_order("invest_instrument")),
                 width="stretch", hide_index=True,
                 column_config=COLS.table_column_config("invest_instrument"))
    if plan["not_allocated"] > 0:
        st.caption(C.invest_remainder_line(plan["not_allocated"]))
    if st.button(C.BTN_ADD_TO_LIST, key="invest_add_list", width="stretch"):
        st.session_state["_invest_items"] = [{
            "verb": "buy", "symbol": o["symbol"],
            "label": R.label_for(o["name"], o["symbol"]),
            "amount_eur": o["amount_eur"], "reason": o["how"],
            "horizon": C.HORIZON_MONTH, "class": o["tier"]} for o in plan["orders"]]
        st.success("Added to Today's list under This month.")
        st.rerun()


def _open_advice_items(holdings: list[dict]) -> list[dict]:
    """The ONE list's verb + symbol pairs for the invest plan (T3).

    An instrument with an open sell / swap / threat gets no buy suggestion.
    """
    from quant.engine.today_list import build_items

    return [{"verb": i["verb"], "symbol": i["symbol"]}
            for i in build_items(holdings, regime=R.read_regime(), scores=_scores_map())]


def _eur_prices(symbols: list[str]) -> dict:
    """The latest EUR price per symbol (symbols without a price are left out)."""
    from quant.data.currency import price_in_eur

    prices = {sym: price_in_eur(sym) for sym in symbols if sym}
    return {sym: p for sym, p in prices.items() if p}


def page_update(title: bool = True) -> None:
    """Update holdings: broker table + live read-only columns (T2)."""
    if title:
        st.title("Update holdings")
    portfolio = R.load_portfolio()
    sync = R._last_sync_date()
    if sync:
        st.caption(f"Last saved {C.fmt_date(sync)}.")
        try:
            days = (_date.today() - _date.fromisoformat(str(sync)[:10])).days
            if days > 35:
                st.warning("These numbers may be out of date.")
        except Exception:  # noqa: BLE001
            pass
    else:
        st.caption("Add what you own. Name or ticker, then the three numbers from "
                   "Trade Republic.")

    live = {h["symbol"]: h for h in _holdings()}
    when = R.latest_bar_date()
    edited = R._render_broker_editor(portfolio, live=live)
    # v10.8.8 (R-P1): the read-only Entry-check table is the ONLY place live and
    # typed meet; the editor grid holds no live data.
    R._render_entry_check(edited, live=live, as_of=when)

    if st.button("Review changes", type="primary", width="stretch"):
        from quant.engine.diff import diff_tables

        old = portfolio.to_dict("records") if not portfolio.empty else []
        new = edited.drop(columns=_DERIVED_COLS, errors="ignore").to_dict("records")
        # v10.8.10: a sale's proceeds and realized gain need the EUR price; without
        # it every sale was recorded at 0 EUR (and the return math broke).
        result = diff_tables(old, new, prices=_eur_prices(
            [str(r.get("Symbol") or "") for r in old]))
        st.session_state["_diff"] = result

    result = st.session_state.get("_diff")
    if result is not None:
        summary = result["summary"]
        if not summary["changed"]:
            st.write("No changes.")
        else:
            st.write(f"Bought {summary['bought_eur']:.0f} EUR, "
                     f"sold {summary['sold_eur']:.0f} EUR, "
                     f"realized {summary['realized_eur']:+.2f} EUR.")
            for ch in result["changes"]:
                label = (C.DIFF_BOUGHT_SAVINGS if ch.get("savings_plan")
                         else f"Split {ch['ratio']:g}:1" if ch["kind"] == "Split"
                         else ch["kind"])
                st.caption(f"{label} {ch['symbol']}")
        c1, c2 = st.columns(2)
        if c1.button("Confirm and save", type="primary", width="stretch"):
            from quant.engine.confirm import confirm_save
            from quant.portfolio.editor import validate_positions

            cleaned, _w, errors = validate_positions(
                edited.drop(columns=_DERIVED_COLS, errors="ignore"))
            if errors:
                for e in errors:
                    st.error(e)
            else:
                res = confirm_save(cleaned, result)
                if res["ok"]:
                    st.session_state.pop("_diff", None)
                    # T2: invalidate the editor widget so it re-syncs from the DB.
                    st.session_state.pop("holdings", None)
                    st.success("Saved.")
                    st.switch_page("pages/portfolio.py")
                else:
                    st.error("Could not save. Nothing was written.")
        if c2.button("Cancel", width="stretch"):
            st.session_state.pop("_diff", None)
            st.rerun()

    _render_targets(portfolio)
    _render_change_type()


def _render_targets(portfolio) -> None:
    """Class and target per holding, saved to tiers.csv (v10.8.10).

    The targets drive the ONE list (drift, plan changes) and the invest block.
    An empty target means "no target": that holding gets no drift advice.
    """
    from quant.portfolio.tier_manager import load_tiers, save_tiers, target_map, tier_map

    if portfolio is None or portfolio.empty:
        return
    st.subheader("Class and target")
    tiers = load_tiers()
    tmap, targets = tier_map(tiers), target_map(tiers)
    words = {C.CLASS_LABELS[k]: k for k in ("FORTRESS", "ALPHA", "SPECULATIVE")}
    syms = [str(s) for s in portfolio["Symbol"]]
    df = pd.DataFrame({
        "Holding": [R.label_for(_display(s), s) for s in syms],
        "Class": [C.CLASS_LABELS.get(tmap.get(s, "ALPHA"), "Active") for s in syms],
        "Target %": [targets[s] * 100 if s in targets else None for s in syms],
    }, columns=COLS.table_column_order("targets"))
    cfg = COLS.table_column_config("targets") | {
        "Class": st.column_config.SelectboxColumn("Class", options=list(words),
                                                  required=True, width="small"),
        "Target %": st.column_config.NumberColumn("Target %", min_value=0,
                                                  max_value=100, step=1, format="%.0f")}
    edited = st.data_editor(df, hide_index=True, width="stretch", key="targets_editor",
                            column_config=cfg, disabled=["Holding"])
    total = pd.to_numeric(edited["Target %"], errors="coerce").sum()
    st.caption(f"Targets add up to {total:.0f}% of your invested money."
               + ("" if abs(total - 100) < 0.5 or total == 0
                  else " They should add up to 100%."))
    if st.button("Save classes and targets", key="targets_save", width="stretch"):
        rows = tiers.set_index("symbol") if not tiers.empty else None
        out = []
        for sym, (_i, r) in zip(syms, edited.iterrows(), strict=True):
            notes = (str(rows.loc[sym, "notes"]) if rows is not None and sym in rows.index
                     else "")
            tgt = pd.to_numeric(r["Target %"], errors="coerce")
            out.append({"symbol": sym, "tier": words.get(r["Class"], "ALPHA"),
                        "target_pct": None if pd.isna(tgt) else float(tgt),
                        "last_updated": _date.today().isoformat(), "notes": notes})
        keep = (tiers[~tiers["symbol"].isin(syms)] if not tiers.empty
                else pd.DataFrame(columns=tiers.columns))
        try:
            save_tiers(pd.concat([keep, pd.DataFrame(out)], ignore_index=True))
            st.success("Saved. The list uses the new targets from now on.")
        except Exception:  # noqa: BLE001
            st.error("Could not save the targets. Nothing was written. Try again.")


def _render_change_type() -> None:
    """Override the instrument type for one holding (T2: renamed expander)."""
    with st.expander("Instrument type (Stock / Fund / Commodity)"):
        st.caption("The type is assigned automatically; override it here.")
        holdings = _holdings()
        if not holdings:
            st.caption("Add a holding first.")
            return
        syms = [h["symbol"] for h in holdings]
        c1, c2 = st.columns(2)
        sym = c1.selectbox("Holding", syms, key="ct_sym")
        label = c2.selectbox("Type", list(_TYPE_OPTIONS.keys()), key="ct_cls")
        if st.button("Apply type", key="ct_apply"):
            from quant.data.registry_repair import set_instrument_class

            if set_instrument_class(sym, _TYPE_OPTIONS[label]):
                st.success(f"{sym} is now {label}.")
            else:
                st.error("Could not set the type.")


def _load_trades_rows() -> list[dict]:
    try:
        from quant.data.database import read_only_connection

        with read_only_connection() as conn:
            rows = conn.execute(
                "SELECT id, date, symbol, action, amount_eur, realized_pnl_eur "
                "FROM trades ORDER BY date DESC LIMIT 200").fetchall()
    except Exception:  # noqa: BLE001
        return []
    return [{"id": r[0], "date": r[1], "symbol": r[2], "action": r[3],
             "amount_eur": r[4], "realized_pnl_eur": r[5]} for r in rows]


def page_history(title: bool = True) -> None:
    """History: an editable changes log + the yearly tax numbers + CSV."""
    if title:
        st.title("History")
    st.caption("Dividends and interest are not tracked. Correct a row here if a "
               "derived number is off.")
    rows = _load_trades_rows()
    if rows:
        df = pd.DataFrame(rows)
        # v10.8.4 (R2): a blank realized figure is a blank cell, never a NaN.
        df["realized_pnl_eur"] = df["realized_pnl_eur"].apply(
            lambda v: "" if v is None or v != v else v)
        edited = st.data_editor(
            df, num_rows="dynamic", width="stretch", hide_index=True, key="hist_editor",
            column_config={
                "id": st.column_config.NumberColumn("id", disabled=True),
                "date": st.column_config.DateColumn("Date"),
                "symbol": st.column_config.TextColumn("Symbol"),
                "action": st.column_config.SelectboxColumn(
                    "Action", options=["buy", "sell", "dividend"]),
                "amount_eur": st.column_config.NumberColumn("Amount (EUR)", format="%.2f"),
                "realized_pnl_eur": st.column_config.NumberColumn(
                    "Realized (EUR)", format="%.2f"),
            })
        c1, c2 = st.columns(2)
        if c1.button("Save changes", type="primary", width="stretch"):
            from quant.engine.ledger import replace_trades

            records = []
            for r in edited.to_dict("records"):
                rid = r.get("id")
                if rid is None or (isinstance(rid, float) and rid != rid):
                    rid = None
                records.append({"id": rid, "date": r.get("date"),
                                "symbol": r.get("symbol"), "action": r.get("action"),
                                "amount_eur": r.get("amount_eur"),
                                "realized_pnl_eur": r.get("realized_pnl_eur")})
            replace_trades(records)
            st.success("Saved.")
            st.rerun()
        c2.download_button("Export (CSV)", df.to_csv(index=False),
                           file_name="history.csv", mime="text/csv")
    else:
        st.info("No changes recorded yet.")

    st.subheader("This year")
    filing = st.radio("Filing status", ["Single", "Married"], horizontal=True,
                      key="filing_status")
    try:
        from quant.portfolio.tax_accounting import calculate_yearly_tax_summary

        summary = calculate_yearly_tax_summary(
            _date.today().year,
            filing_status="married" if filing == "Married" else "single")
        st.write(f"Realized gain or loss (estimated): "
                 f"{C.fmt_eur(summary['realized_gains_eur'])}")
        st.write(f"Tax-free allowance remaining: "
                 f"{C.fmt_eur(summary['sparerpauschbetrag_remaining_eur'])}")
        st.write(f"Rough tax estimate: {C.fmt_eur(summary['estimated_tax_eur'])}")
    except Exception:  # noqa: BLE001
        st.caption("Tax figures unavailable.")

    # T5: the advice log (the stateful record of what was recommended).
    st.subheader(C.SEC_ADVICE_LOG)
    from quant.engine import holdings_analysis as HA

    try:
        from quant.engine import advice_state

        log = advice_state.history()
    except Exception:  # noqa: BLE001
        log = []
    if not log:
        st.caption(C.ADVICE_LOG_EMPTY)
    else:
        rows = [{
            "Date": C.fmt_date(r.get("open_since") or r.get("created_at")),
            "Action": HA.verb_word(r.get("verb")),
            "Instrument": R.label_for(_display(r.get("symbol") or ""),
                                      r.get("symbol") or ""),
            # The header carries the currency; an amount-less item stays blank.
            "Amount (EUR)": ("" if r.get("amount_eur") is None
                             else f"{float(r['amount_eur']):.2f}"),
            "Status": _STATUS_WORDS.get(str(r.get("status") or ""),
                                        str(r.get("status") or "")),
        } for r in log]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _safe_score(value) -> str:
    """A score string or an explicit em dash (never a literal None, R2)."""
    try:
        if value is None:
            return "-"
        return f"{float(value):.0f} / 100"
    except (TypeError, ValueError):
        return "-"


def _short_score(value) -> str:
    """A one-token score for the Components cell ('72' or '-')."""
    return _safe_score(value).split(" ")[0]


def _news_tone(score) -> str:
    """The plain tone word for a headline score (-1..1); "not scored" when absent."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "not scored"
    if s != s:
        return "not scored"
    if s > 0.15:
        return "positive"
    if s < -0.15:
        return "negative"
    return "neutral"


def _research_rows(holdings: list[dict]) -> list[dict]:
    """The merged Research funnel rows (v10.8.9, R-F1; T6/T1 v10.8.5; v10.8.7 T2).

    A computed score renders as a NUMBER plus a confidence chip, never a dash
    (R-C2). A watched non-held symbol with composite >= IDEA_FLOOR is an Idea.
    The table keeps the composite + confidence only; the component detail lives
    in the inspect drawer (kept in the row dict as ``Components``/``Reason`` but
    never rendered as columns).
    """
    from quant.config import IDEA_FLOOR
    from quant.engine import manifest as M
    from quant.reporting.artifacts import read_score_row

    held = {str(h.get("symbol")): h for h in holdings or []}
    reg = R.q("SELECT symbol, instrument_class, universe_status FROM asset_registry")

    def _row(sym, instrument_class, universe_status, tier_word=""):
        row = read_score_row(sym) or {}
        comp = row.get("composite")
        conf = str(row.get("confidence") or "low")
        fund = row.get("structural_grade")
        tech = row.get("tactical_grade")
        components = (f"F {_short_score(fund)} / T {_short_score(tech)} / "
                      f"conf {conf}")
        is_idea = (sym not in held and comp is not None and conf == "high"
                   and float(comp) >= IDEA_FLOOR)
        if sym in held:
            stage = "Held"
            h = held[sym]
            wt = _now_target(h)
            reason = f"held; {tier_word or 'class set'}."
        elif is_idea:
            stage = "Idea"
            wt = "-"
            reason = (f"composite {float(comp):.0f} at or above the "
                      f"{IDEA_FLOOR:.0f} floor.")
        elif str(universe_status).upper() == "WATCHLIST":
            stage = "Watchlist"
            wt = "-"
            reason = "on the watchlist."
        else:
            stage = "Rejected"
            wt = "-"
            reason = "in the universe; not shortlisted this run."
        news_rows = R.q("SELECT score FROM nlp_evidence WHERE symbol = ? "
                        "ORDER BY published_at DESC LIMIT 5", [sym])
        n = 0 if news_rows.empty else len(news_rows)
        tone = "no news" if n == 0 else _news_tone(news_rows["score"].iloc[0])
        news = f"{n} ({tone})"
        if comp is None:
            reason = M.empty_state_reason("scoring") or "not scored yet."
        return {"Symbol": R.label_for(_display(sym), sym),
                "Class": C.class_word(instrument_class or "EQUITY"),
                "Stage": stage, "Score": _safe_score(comp),
                "Confidence": conf, "News": news,
                "Now / Target": wt,
                # Non-rendered detail (drawer only; not a table column).
                "Components": components, "Reason": reason, "_sym": sym}

    out = []
    seen = set()
    for sym, h in held.items():
        out.append(_row(sym, "EQUITY", "ACTIVE",
                        C.CLASS_LABELS.get(str(h.get("tier", "")).upper(), "")))
        seen.add(sym)
    if not reg.empty:
        for _, r in reg.iterrows():
            sym = str(r["symbol"])
            if sym in seen:
                continue
            out.append(_row(sym, r.get("instrument_class"), r.get("universe_status")))
            seen.add(sym)
    return out


def _display(sym: str) -> str:
    try:
        from quant.data.names import display_name

        return display_name(sym)
    except Exception:  # noqa: BLE001
        return sym


def _pipeline_table() -> None:
    """The Pipeline health table (T6/T7): every stage with its status."""
    from quant.engine import manifest as M

    rows = M.read_manifest()
    if not rows:
        st.info(C.NOT_AVAILABLE.format(reason="no analysis run yet") + " "
                f"[{C.BTN_RUN_ANALYSIS}]")
        return
    table = []
    for r in rows:
        last = r.get("finished_at")
        table.append({
            "Stage": M.stage_word(r["stage"]),
            "Status": M.status_word(r["status"]),
            "Last run": C.fmt_ts(last) if last else "-",
            "Coverage": r.get("coverage") or "-",
            "Error": r.get("error") or "-",
        })
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)


def _render_holdings_analysis() -> None:
    """Per-holding drill-down (v10.8.5, T5; v10.8.8, T2/R-P2): derived cells.

    The Reason and Alerts cells are DERIVED from advice state, weights and the
    run manifest, never placeholders. The coverage line is the ONE helper.
    """
    from quant.engine import advice_state
    from quant.engine import holdings_analysis as HA
    from quant.engine import manifest as M

    holdings = _holdings()
    if not holdings:
        st.info("No holdings yet.")
        return
    open_advice = advice_state.open_items()
    scores = _scores_map()
    regime = R.read_regime()
    rows = []
    for h in holdings:
        sym = h["symbol"]
        # The same composite Research shows (R-C2), structural grade as fallback.
        s = scores.get(sym) or {}
        score = s.get("composite")
        if score is None:
            score = s.get("structural_grade")
        cur = float(h.get("current_weight") or 0)
        tgt = h.get("target_weight")
        rows.append({
            "Symbol": R.label_for(h.get("name") or sym, sym),
            "Class": C.CLASS_LABELS.get(str(h.get("tier", "")).upper(), h.get("tier", "")),
            "Now / Target": _now_target(h),
            "Drift (pp)": ("no target" if tgt is None
                           else f"{(cur - float(tgt)) * 100:+.1f}"),
            "Score": _safe_score(score),
            C.HOLDINGS_ALERTS_HEADER: str(HA.alert_count(sym, holdings, scores, regime)),
            C.HOLDINGS_REASON_HEADER: HA.reason_cell(
                sym, open_advice, None if tgt is None else cur - float(tgt), tgt),
            "_sym": sym,
        })
    # v10.8.9 (R-F1): render only the declared spec columns, in order.
    df = pd.DataFrame(rows, columns=COLS.table_column_order("holdings_analysis"))
    st.dataframe(df, width="stretch", hide_index=True,
                 column_config=COLS.table_column_config("holdings_analysis"))
    st.caption(M.coverage_line())
    by_sym = {r["_sym"]: {"Score": r["Score"], "Components": ""} for r in rows}
    _inspect_drawer([r["_sym"] for r in rows], by_sym, prefix="ha",
                    key="ha_inspect", label=C.INSPECT_HOLDING)


def page_analysis() -> None:
    """Full analysis: the Research funnel, Market, Pipeline health (T6)."""
    st.title("Full analysis")
    tabs = st.tabs(["Holdings analysis", C.TAB_RESEARCH, C.SEC_MARKET,
                    C.SEC_PIPELINE_HEALTH])
    # v10.8.6 (A2): an error boundary per tab. A failing tab renders its own
    # error card and the other three still render; one bug never kills the page.
    with tabs[0]:
        _guarded("Holdings analysis", _render_holdings_analysis)
    with tabs[1]:
        _guarded(C.TAB_RESEARCH, _render_research)
    with tabs[2]:
        _guarded(C.SEC_MARKET, _render_market)
    with tabs[3]:
        _guarded(C.SEC_PIPELINE_HEALTH, _render_pipeline)


def _guarded(label: str, render: object, *args: object) -> None:
    """Render a tab body, catching any failure into an in-tab error card (A2)."""
    try:
        render(*args)  # type: ignore[operator]
    except Exception:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).exception("%s tab failed", label)
        st.error(f"The {label} tab could not load. The other tabs still work; "
                 "try Run analysis, or see Pipeline health.")


def _render_pipeline() -> None:
    """Pipeline health tab body: the stage table + a Run analysis button."""
    _pipeline_table()
    st.caption(C.RUN_ANALYSIS_HINT)
    if st.button(C.BTN_RUN_ANALYSIS, key="run_analysis_health", width="stretch"):
        _run_analysis()


def _render_research() -> None:
    """The merged Research funnel (T6; v10.8.5, D1/D2): table + lazy drawers."""
    from quant.engine import manifest as M

    rows = _research_rows(_holdings())
    if not rows:
        reason = M.empty_state_reason("scoring") or "no instruments yet"
        st.info(C.NOT_AVAILABLE.format(reason=reason) + f" [{C.BTN_RUN_ANALYSIS}]")
        if st.button(C.BTN_RUN_ANALYSIS, key="run_analysis_research",
                     width="stretch"):
            _run_analysis()
        return
    # v10.8.9 (R-F1): render only the declared spec columns, in order; the
    # component detail stays in the drawer (it is in the row dict, not a column).
    df = pd.DataFrame(rows, columns=COLS.table_column_order("research"))
    if len(df) > 10:
        c1, c2 = st.columns(2)
        query = c1.text_input(C.RESEARCH_SEARCH_LABEL, key="research_search")
        stages = c2.multiselect(C.RESEARCH_STAGE_FILTER,
                                sorted(df["Stage"].unique()), key="research_stage")
        if query:
            df = df[df["Symbol"].str.contains(query, case=False, na=False)]
        if stages:
            df = df[df["Stage"].isin(stages)]
    st.dataframe(df, width="stretch", hide_index=True,
                 column_config=COLS.table_column_config("research"))
    st.caption(M.coverage_line())
    # v10.8.6 (A1): the funnel table above is the content; below it, ONE lazy
    # "Inspect symbol" select renders the drawer for the chosen symbol only.
    by_sym = {r["_sym"]: r for r in rows}
    _inspect_drawer([r["_sym"] for r in rows], by_sym, prefix="rs",
                    key="rs_inspect", label=C.INSPECT_SYMBOL)


def _inspect_drawer(symbols: list[str], rows_by_sym: dict, prefix: str,
                    key: str, label: str) -> None:
    """One lazy per-tab symbol drawer (v10.8.6, A1).

    Renders the detail for the selected symbol only; the select's keys and the
    drawer's widget keys are scoped by ``prefix`` ("ha"/"rs"), so the same
    symbol inspected in two tabs can never collide on a Streamlit key.
    """
    if not symbols:
        return
    choice = st.selectbox(label, symbols, index=None,
                          placeholder=C.INSPECT_PLACEHOLDER, key=key,
                          format_func=_display)
    if choice is None:
        return
    _render_instrument_detail(choice, rows_by_sym[choice], prefix=prefix)


def _render_instrument_detail(sym: str, row: dict, prefix: str = "rs") -> None:
    """Row drawer: four sections, fixed order, each with an explicit empty state.

    (1) price chart; (2) score + component bars; (3) latest <=5 news headlines
    with tone, or a reasoned empty state + CTA; (4) open advice list, or "no
    open advice". (The SEC section went with the SEC fetch, v10.8.10.) ``prefix``
    scopes every widget key to the tab context ("ha"/"rs"), so the same symbol
    inspected in two tabs can never collide on a page-global key (v10.8.6, A1).
    """
    _drawer_price(sym, prefix)
    _drawer_score(sym, row)
    _drawer_news(sym)
    _drawer_advice(sym)


def _drawer_price(sym: str, prefix: str) -> None:
    """Section 1: the price chart, or a reasoned empty state."""
    st.markdown(f"**{C.DRAWER_PRICE}**")
    hist = R.q("SELECT Date, Close FROM market_history WHERE Symbol = ? "
               "ORDER BY Date", [sym])
    if hist.empty:
        st.caption(C.DRAWER_NO_PRICE.format(reason="no market data yet"))
        return
    import plotly.graph_objects as go

    hist["d"] = pd.to_datetime(hist["Date"], errors="coerce")
    hist = hist.dropna(subset=["d"])
    if len(hist) < 2:
        st.caption(C.DRAWER_NO_PRICE.format(reason="not enough history yet"))
        return
    fig = go.Figure(go.Scatter(x=hist["d"], y=hist["Close"], mode="lines"))
    fig.update_layout(height=180, margin=dict(l=8, r=8, t=8, b=8), showlegend=False)
    st.plotly_chart(fig, width="stretch", key=f"{prefix}_chart_{sym}")


def _score_frac(value) -> float:
    """A 0..1 fraction for a 0..100 score bar (0.0 when unknown)."""
    f = pd.to_numeric(value, errors="coerce")
    if f is None or f != f:
        return 0.0
    return max(0.0, min(1.0, float(f) / 100.0))


def _drawer_score(sym: str, row: dict) -> None:
    """Section 2: the score plus one component bar per component."""
    st.markdown(f"**{C.DRAWER_SCORE}**")
    st.write(f"{row.get('Score', '-')} | {row.get('Components', '')}")
    comps = R.q("SELECT structural_grade, tactical_grade, active_score "
                "FROM asset_registry WHERE symbol = ?", [sym])
    if comps.empty:
        st.caption(C.NOT_AVAILABLE.format(reason="no score yet"))
        return
    c = comps.iloc[0]
    for label, val in (("Fundamental", c.get("structural_grade")),
                       ("Technical", c.get("tactical_grade")),
                       ("Overall", c.get("active_score"))):
        st.caption(f"{label}: {_short_score(val)}")
        st.progress(_score_frac(val))


def _drawer_news(sym: str) -> None:
    """Section 3: the latest <=5 headlines with tone, or a reasoned empty state."""
    from quant.engine import manifest as M

    st.markdown(f"**{C.DRAWER_NEWS}**")
    news = R.q("SELECT title, score FROM nlp_evidence WHERE symbol = ? "
               "ORDER BY published_at DESC LIMIT 5", [sym])
    if news.empty:
        reason = M.empty_state_reason("nlp") or "no news source yet"
        st.caption(C.DRAWER_NO_NEWS.format(reason=reason)
                   + f" [{C.BTN_RUN_ANALYSIS}]")
        return
    for _, n in news.iterrows():
        st.caption(f"{n.get('title') or '-'} ({_news_tone(n.get('score'))})")


def _drawer_advice(sym: str) -> None:
    """Section 4: the numbered threat triggers + open advice, or "no open advice"."""
    from quant.engine import advice_state
    from quant.engine import holdings_analysis as HA

    st.markdown(f"**{C.DRAWER_ADVICE}**")
    holdings = _holdings()
    triggers = HA.threat_alerts(sym, holdings, _scores_map(), R.read_regime())
    items = [it for it in advice_state.open_items()
             if str(it.get("symbol") or "") == str(sym)]
    if not triggers and not items:
        st.caption(C.DRAWER_NO_ADVICE)
        return
    n = 0
    for t in triggers:
        n += 1
        st.caption(C.DRAWER_ALERT_LINE.format(
            n=n, reason=t.get("reason") or "trigger"))
    for it in items:
        n += 1
        st.caption(C.DRAWER_ALERT_LINE.format(
            n=n, reason=it.get("reason") or it.get("verb") or "advice"))


def _render_market() -> None:
    """Market tab (T6): regime + confidence + what it changes, or reason + run."""
    from quant.engine import manifest as M
    from quant.portfolio.regime_constraints import regime_key

    regime = R.read_regime()
    key = regime_key(regime)
    conf = regime.get("confidence")
    if key and conf:
        st.write(f"Market trend: {C.regime_word(key)} ({conf} confidence).")
        st.caption("This changes only the Active part today; the Long-term part is "
                   "untouched.")
    else:
        reason = M.empty_state_reason("regime") or "not enough history yet"
        st.info(C.NOT_AVAILABLE.format(reason=reason) + f" [{C.BTN_RUN_ANALYSIS}]")
        if st.button(C.BTN_RUN_ANALYSIS, key="run_analysis_market",
                     width="stretch"):
            _run_analysis()
    from quant.data.news import model_available

    if not model_available():
        st.caption(C.MARKET_NEWS_OFF)


def _run_analysis() -> None:
    """The "Run analysis" button: fetch fresh data, then score (v10.8.10).

    ``quant run`` only reads the store, so on its own the button never fetched
    anything. Refresh first, then run: the same chain as the daily job.
    """
    if _run_cli("refresh"):
        _run_cli("run")


# P2/P6: the user sees what happens, not a command name.
_CLI_WORDS = {"refresh": "Fetching prices, fundamentals and news",
              "run": "Scoring", "upgrade": "Updating the software"}


def _run_cli(command: str) -> bool:
    """Run a CLI command in a subprocess and report the result (v10.8.3).

    v10.8.7 (T2/A3): the run is wrapped in ``st.status`` with the first-analysis
    hint, so the user sees progress while the chain fetches and computes.
    Returns True when the command exited 0.
    """
    import subprocess
    import sys

    words = _CLI_WORDS.get(command, command)
    with st.status(f"{words}…", expanded=True) as status:
        st.write(C.RUN_ANALYSIS_HINT)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "quant.cli", command],
                capture_output=True, text=True, timeout=900)
        except Exception:  # noqa: BLE001
            status.update(label=f"{words}: could not start", state="error")
            return False
        ok = proc.returncode == 0
        status.update(label=f"{words}: done" if ok else f"{words}: failed",
                      state="complete" if ok else "error")
        tail = ((proc.stdout or "") + (proc.stderr or ""))[-2000:]
        if tail:
            with st.expander("Details"):
                st.code(tail)
    return ok


def _settings_calendar() -> None:
    """v10.10.0: calendar link and birthday/gift list, no file editing."""
    from quant.engine import occasions as _occ

    st.subheader("Birthdays & calendar")
    status = _occ.calendar_status()
    if not status["connected"]:
        st.write("Calendar: not connected.")
    elif status["error"]:
        st.write(f"Calendar: connected, but {status['error'][0].lower()}{status['error'][1:]}")
    else:
        matched = ", ".join(status["matched"]) or "none yet"
        st.write(f"Calendar: connected, {status['events']} events. Matched: {matched}.")
    with st.expander("Calendar link"):
        st.caption("Google Calendar, Settings, your calendar, Integrate calendar, copy "
                   "\"Secret address in iCal format\". It is stored on this computer only.")
        link = st.text_input("iCal link", type="password", key="s_cal_link")
        k1, k2 = st.columns(2)
        if k1.button("Save link", width="stretch", disabled=not link):
            try:
                _occ.set_calendar_url(link)
                st.success("Saved.")
            except ValueError as e:
                st.error(str(e))
        if k2.button("Remove link", width="stretch", disabled=not status["connected"]):
            _occ.clear_calendar_url()
            st.success("Calendar disconnected.")
    cfg = _occ.load_config()
    rows = [{"name": o.get("name", ""),
             "date": "easter" if o.get("easter") else _fmt_dm(o.get("date")),
             "budget_eur": o.get("budget_eur"), "match": o.get("match", "")}
            for o in cfg.get("occasions", [])]
    edited = st.data_editor(rows, num_rows="dynamic", key="s_occ_table",
                            column_config={"date": "date (DD.MM or easter)"})
    pot = st.number_input("Gift pot per month (EUR)", min_value=0.0, step=5.0,
                          value=float(cfg.get("gift_pot_eur_month") or 0), key="s_pot")
    if st.button("Save birthdays"):
        try:
            _occ.replace_occasions([dict(r) for r in edited])
            _occ.set_gift_pot(pot)
            st.success("Saved.")
        except ValueError as e:
            st.error(str(e))


def _fmt_dm(raw) -> str:
    """Stored 'MM-DD' (or a date) as the DD.MM the table shows."""
    parts = str(raw).strip().split("-")
    if len(parts) < 2 or not (parts[-1].isdigit() and parts[-2].isdigit()):
        return ""
    return f"{int(parts[-1]):02d}.{int(parts[-2]):02d}"


def page_holdings() -> None:
    """Holdings (v10.14.0): update what you own, and its history, on one page."""
    st.title("Holdings")
    update, history = st.tabs(["Update", "History"])
    with update:
        page_update(title=False)
    with history:
        page_history(title=False)


def _render_advanced_switch() -> None:
    from quant.ui import prefs

    on = st.toggle("Advanced: show the Full analysis page (scores, research ideas, "
                   "market trend, pipeline health)", value=prefs.advanced())
    if on != prefs.advanced():
        prefs.set_advanced(on)
        st.rerun()


def page_settings() -> None:
    """Settings: the few controls that are not on the other pages."""
    st.title(C.PAGE_SETTINGS)
    st.caption(f"Your data folder: {paths.PROJECT_ROOT}")
    _render_advanced_switch()

    from quant.portfolio.account import load_account, write_account_fields

    account = load_account()
    st.number_input("My savings plans run on day", min_value=1, max_value=28,
                    value=int(account.savings_plan_day or 1), step=1, key="s_day",
                    on_change=lambda: write_account_fields(
                        {"savings_plan_day": int(st.session_state["s_day"])}))

    from quant.engine import notify as _notify

    st.write(f"Telegram: {_notify.status_line()}")
    with st.expander("Set up Telegram"):
        st.caption("Each trading morning you get one message: your value, what to "
                   "do today and this month, your holdings and notable news.")
        token = st.text_input("Bot token", type="password", key="s_tg_token")
        chat = st.text_input("Chat id", key="s_tg_chat")
        if st.button("Save and send a test", disabled=not (token and chat)):
            config = {"channel": "telegram", "telegram_bot_token": token.strip(),
                      "telegram_chat_id": chat.strip()}
            config["tested"] = bool(_notify.send_test(config))
            _notify.save_config(config)       # v10.8.10: setup used to be lost
            if config["tested"]:
                st.success("Saved. The test message was sent.")
            else:
                st.error("Saved, but the test message failed. Check the token and "
                         "chat id.")

    # v10.9.1: the command bot runs on this computer and saves here.
    from quant.engine import scheduler as _sched

    st.write(f"Telegram bot: {_sched.bot_status_line()}")
    with st.expander("Telegram bot"):
        st.caption("Update holdings and mark actions done from the chat. Send "
                   "/commands to your bot for the list. The bot runs on this "
                   "computer; while it is off, Telegram keeps your messages for "
                   "24 hours and the bot answers them when it starts again.")
        b1, b2 = st.columns(2)
        if b1.button("Run the bot in the background", width="stretch",
                     disabled=_notify.status_line() == "off"):
            st.write(_sched.install_bot())
        if b2.button("Stop the bot", width="stretch",
                     disabled=not _sched.is_bot_installed()):
            st.write(_sched.uninstall_bot())

    _settings_calendar()

    st.subheader("Actions")
    c1, c2, c3 = st.columns(3)
    if c1.button("Run analysis", width="stretch",
                 help="Fetch prices, fundamentals and news, then rescore everything."):
        _run_analysis()
    if c2.button("Update software", width="stretch"):
        _run_cli("upgrade")
    if c3.button("Back up now", width="stretch"):
        from quant.engine import backup as _backup

        res = _backup.create_backup()
        st.success("Backup written." if res.get("ok") else "Backup failed.")

    from quant import __version__

    st.write(f"Software: version {__version__}.")
    st.write(f"Prices: last date {C.fmt_date(R.latest_bar_date())}.")
    from quant.engine import backup as _backup2

    st.caption(f"{_backup2.backup_line()} Backups: {_backup2.backup_dir()}")
