# Changelog

All notable changes to **Quant-AI** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [10.17.0] - 2026-12-01

### Changed
- The plan's pot split is now the one source of truth for targets. A holding's
  target in `tiers.csv` is its weight inside its pot; the effective target is
  the pot's share times that weight (`plan.pot_targets`, used by
  `holdings_view`). A pot whose holdings have no target is split equally.
  Without a plan, saved targets are used as before.
- The plan card no longer warns that holding targets and pots disagree; it
  names a pot that has a target but no holding yet.
- `/set` and `/class` reply in pot terms when a plan is set ("PSX 20% of
  invested").
- The savings-plan suggestion for a first core fund comes from the core
  shortlist (cheapest all-world fund) instead of a fixed fund.

### Removed
- The one-off v10.8.10 migration that seeded targets from a hardcoded map of
  one user's holdings (`LEGACY_TARGETS_PCT`, `migrate_targets_into_tiers`).
- A personal balance in the README example.

## [10.16.0] - 2026-12-01

The program shows what it understood (release 6 of the plan redesign).

### Added

- **Plan setup in Telegram**: the first `/plan` asks five questions one at a
  time (income, spending, cash goal, cash share, pot split), each with a
  default; `ok` takes it, `/cancel` stops, and an unfinished setup survives a
  bot restart. The answer is the plan read back as sentences. `/plan setup`
  asks again.
- **Monthly statement**: the day after the savings plan runs, the digest adds
  "This month": the plan buy recorded or missing (with the /buy to send), other
  buys and sales, and next month's plan, cash and free money. `/plan month`
  shows it any time.
- "Quant-AI applies the rules you set; it is not financial advice." under the
  plan card and at the end of /help.

## [10.15.0] - 2026-12-01

Core funds from a shortlist, not from scores (release 5 of the plan redesign).

### Added

- **Core fund shortlist** (`quant/_data/core_funds.csv`, `quant/engine/core_funds.py`):
  ten broad accumulating UCITS ETFs with ISIN and yearly cost (TER, checked
  December 2026) across All-World, ACWI, ACWI IMI, World, Emerging Markets,
  S&P 500 and Europe.
- **Plan card core notes**: with no core fund, one all-world recommendation;
  with core funds, three checks: a sector or theme fund in core, two funds where
  one index contains the other, and a cheaper fund for the same market (at
  least 0.10% a year; switch the plan, never sell).
- **`/plan funds`** lists the shortlist with a one-fund and a two-fund
  (World 90% + EM 10%) suggestion; **`/plan fund add SYMBOL INDEX TER [NAME]`**
  adds your own fund to `core_funds_user.csv`.

### Changed

- Messages that pointed at "Refresh prices" now point at Settings -> Run analysis.

## [10.14.0] - 2026-12-01

Fewer things to learn (release 4 of the plan redesign).

### Changed

- **Three pages**: Portfolio, Holdings (Update and History as tabs), Settings.
  **Settings -> Advanced** adds Full analysis. Every old page address still
  works.
- **Settings -> Run analysis** (was Refresh prices) fetches and rescores, so
  the Full analysis page is not needed for it.
- **Telegram menu: 8 commands** (`/plan /todo /buy /sell /set /watch /dates
  /help`). A pending change shows **Confirm** and **Cancel** buttons.
  `/set SYMBOL core|active|spec [TARGET%]` sets a pot and target. The other
  commands are still answered but not listed.
- **Risk profiles removed** from the invest block: the pot split comes from your
  plan (or from the holding targets when set). The plan card says when the two
  disagree and how to fix it in one command.

## [10.13.0] - 2026-12-01

Drift is fixed with new money; sale proceeds have one rule (release 3 of the plan redesign).

### Changed

- **Sell part** now fires only more than 10 percentage points above target
  (was 5). Smaller drift is fixed by sending new money elsewhere, like
  robo-advisors do: no fees, no tax.
- **Buy** (5 points under target) is capped by this month's free money from the
  plan, and says so. Without a plan the old uncapped buy stays.

### Added

- **Sale proceeds**: money from sales not yet spent on a buy (last 45 days;
  savings-plan buys do not count) becomes one "Reinvest" item into the pot
  furthest below its target, merged with any buy for the same holding. A chosen
  swap spends its own proceeds. After a confirmed sale the bot says where the
  money goes.

## [10.12.0] - 2026-12-01

Your monthly plan: a waterfall into pots (releases 1 and 2 of the plan redesign).

### Added

- **Monthly plan** (`quant/engine/plan.py`, stored in `plan.yaml` in the data
  folder): income -> spending budget -> cash goal (a share of the rest until it
  is reached) -> savings plan -> free money to the pot furthest below target.
  Free money under 25 EUR is carried over. Pots (core / active / speculative)
  and the speculative cap are set by the user; no fixed risk profiles.
- **"Your plan" card** on Home and **`/plan`** in Telegram: the plan as plain
  sentences with dates (cash goal and investment goal ETAs), the real savings
  plan next to the amount the pot split suggests, and pots now vs target.
- **`/plan FIELD VALUE`** changes one line and replies with exactly what
  changed. **Change the plan** on Home does the same with a form.
- **Setup questions** on Home when there is no plan yet: five questions, each
  with a default (spending half of income, cash goal three months of spending,
  pots 80/18/2).

## [10.11.0] - 2026-12-01

The bot shows what it is watching, not only what you own.

### Added

- **`/watch`** (Telegram) and a **Watching** section in the morning digest
  (it replaces the Holdings section): per holding, the score, how far an Active
  holding is from the loss alert, and the best idea it could be swapped for
  with the score that idea needs to beat (current score plus the swap hurdle).
  Nothing fires until a limit is crossed; this shows how close each one is.
- **`/class`** (Telegram): list classes and targets, or set one with
  `/class SYMBOL core|active|spec [TARGET%]`. A new holding needs no code or
  file change: it is Active with no target until you set one.

### Changed

- **Swaps are stricter**: the held score must be medium or high confidence (the
  idea already needs high), and the sell + buy fees (2 x 1 EUR) must be under 1%
  of the position, so no swap is suggested for a holding under 200 EUR.

### Removed

- Dead code only reached by its own tests: `AccountState.risk_limits`,
  `AccountState.cash_is_set`, `occasions.set_remind_days`, the unused
  `max_workers` funnel parameters and `FUNNEL_MAX_WORKERS`.
- Six tests that did no real work: two with assertions that could never fail,
  one comparing constants with themselves, three exact duplicates. Line coverage
  is unchanged (73%); 763 tests remain.

### Documentation

- README rewritten: features, quick start, first-time setup, the full rule
  table with thresholds, Telegram commands, privacy and network access, command
  line, and the project structure. Repository description and topics updated.

## [10.10.1] - 2026-12-01

The three judgement calls from the 10.10.0 math audit.

### Fixed

- **Market trend confidence**: a mixed ("sideways") market is never reported
  with high confidence; it is capped at medium. Confidence measures how far the
  index is from its 200-day average, not how settled the trend is.
- **P/E for loss-makers**: the forward P/E is used only when the trailing EPS
  is known and positive. Yahoo omits the trailing P/E for loss-makers, and the
  old fallback gave them valuation points from an analyst forecast. Otherwise
  the part is left out, never guessed.
- **Stale scores**: when a symbol no longer has enough data for a score, its old
  row is removed, so an outdated score no longer drives threats and ideas.

## [10.10.0] - 2026-12-01

"Set it up from the chat." Anyone can connect their own calendar and keep a
birthday and gift list from Telegram, from Settings or from the terminal.
This release also includes the fixes from an audit of the scoring math.

### Added

- **`/calendar`** shows whether a calendar is connected, how many events
  were found, which ones are matched, and which birthdays are not in the
  list yet. **`/calendar LINK`** saves an iCal link (Google, Outlook, Apple,
  Nextcloud) and **deletes your message** so the secret does not stay in the
  chat. **`/calendar off`** removes it.
- **`/gift`** shows the year with budgets and the gift pot. Also new:
  `/gift add NAME DD.MM [BUDGET]` (quoted multi-word names work),
  `/gift remove NAME`, `/gift pot EUR`, and `/gift import [BUDGET]`, which
  adds every yearly calendar event. These apply at once, with no `/confirm`.
- **Settings → Birthdays & calendar**: a hidden link field with
  **Save link** and **Remove link**, a status line, an editable occasions
  table and the gift pot.
- **`quant calendar`** (status), `--set` (asks for the link without echoing
  it), `--off` and `--import`.
- **README**: a new section, "Savings plan, birthdays and your calendar".

### Fixed

- **Debt/equity scoring**: Yahoo reports it in percent. Values of 10 or less
  were read as ratios, so a nearly debt-free company (5% = 0.05x) got the
  same 0 points as heavy debt. It is now always divided by 100. Negative
  debt/equity (negative equity) now scores 0 instead of the best bucket.
- **News**: a headline that appears twice in one feed is stored once, so one
  story can no longer fill two of the three headlines sentiment needs.
  Headline times are converted to local time before the zone is dropped.
- **Digest news** is chosen by when it was published, not when it was
  fetched, so an old story fetched today no longer shows as news.

## [10.9.2] - 2026-12-01

"Tell me what happens anyway." The bot said "Nothing to do" on the day before
the savings plan bought, and its "since first purchase" figure was twice the
real loss.

### Added

- **Savings plan heads-up**: the digest and `/todo` say the day before (and on
  the day) that the plan buys automatically, e.g. "Tomorrow (2 Dec): savings
  plan buys 200 EUR EUNL.DE automatically - nothing to do". After the date,
  if no buy is recorded, they say which `/buy` to send. It is never a to-do.
- **Occasions**: birthdays and holidays with gift budgets from
  `occasions.yaml` in the data folder (see `examples/occasions.example.yaml`;
  Easter is computed). The digest shows "Coming up" within
  `remind_days_before` days; the new **`/dates`** command lists the next 60
  days and the monthly gift pot.
- **Google Calendar (optional)**: set `QUANT_CALENDAR_ICS_URL` (the calendar's
  secret iCal address) in `.env.local` next to the data folder. Events whose
  title contains an occasion's `match` text set its date. Fetched at most once
  a day, cached, never logged; any error falls back to the YAML dates.

### Fixed

- **"Since first purchase"** is now cost-based at today's prices: (open profit
  + realized profit) / money invested. The old chained daily-value figure
  counted the days around sells as losses (-6.2% shown, -3.2% real).

## [10.9.1] - 2026-10-27

"Run it, find it, trust it." The bot from 10.9.0 only answered while
`quant bot` ran in a terminal, which nothing told you; a restart also forgot a
change waiting for `/confirm`.

### Added

- **`/commands`** lists every command with examples, and the bot publishes the
  chat's "/" menu (`setMyCommands`) when it starts.
- **Settings → Telegram bot**: whether it runs, **Run the bot in the
  background** and **Stop the bot**.
- `quant bot --status` and `quant bot --restart`; `quant upgrade` restarts an
  installed bot so it runs the new code.

### Changed

- **Messages sent while the computer was off** are answered when the bot
  starts again (Telegram keeps them for 24 hours), and the answer says when the
  message was sent.
- **The pending change and the last `/todo` survive a restart**: they are kept
  in `outputs/telegram_bot_state.json` (written atomically).

## [10.9.0] - 2026-10-27

"Answer the digest from the phone." The Telegram bot no longer only sends: it
takes commands from your chat, so holdings can be updated and actions logged
without opening the app.

### Added

- **Telegram commands** (`quant bot`, [`telegram_bot.py`](quant/engine/telegram_bot.py)):
  `/portfolio`, `/set SYMBOL VALUE PROFIT [COST]`, `/buy SYMBOL EUR [PRICE]`,
  `/sell SYMBOL EUR|all [PRICE]`, `/confirm`, `/cancel`, `/todo`, `/done N`,
  `/history`, `/help`. A table change replies with the same review as Update
  holdings and is saved only on `/confirm`, through Confirm and save; `/done`
  is Mark done. Only the chat id saved in Settings is answered; the update
  offset is stored before a command runs, so a restart never repeats a
  `/confirm`.
- `quant bot --install` / `--off`: run the bot as a systemd user service
  (`quant-bot.service`, restarted on failure).

### Fixed

- **An order-dependent chart test.** Every AppTest render re-runs the
  dashboard's startup valuation catch-up; when an earlier test on the same
  worker had left newer prices, it rebuilt the store and wiped the two points
  the `seeded_chart` fixture had stored, so `test_v10_8_9_phase2.py` failed
  depending on how the tests were spread over the workers. The fixture now
  stubs the catch-up.

### Changed

- The fallback registry declares the bot's four error paths, each with a
  triggering test; the copy lint also scans the bot's replies.

## [10.8.11] - 2026-10-25

"Every mutant killed." The weekly mutation job had failed since October: it
crashed before testing anything, its report always read 0 percent, and the real
score was 50.5 percent. It now runs, and the math core is at **100 percent
(1461/1461 mutants killed)**; the gate is raised from 90 to 100 percent.

### Fixed

- **Tests started the real daily job.** Rendering the dashboard in AppTest
  launched `quant.cli daily` (network, database writes) in the background; under
  mutmut the stray process crashed its worker pool. A conftest fixture stubs that
  one command at the process boundary.
- **The mutation report always said 0 percent** (`mutmut results` hides killed
  mutants unless `--all true`), and printed nothing when mutmut itself failed.
- **CI:** the HMM library test (hmmlearn is not installed in CI) is gone; the
  archived ruling log no longer breaks the strict docs build.

### Changed

- New exact-value suites for the math core: `test_core_score_model.py`,
  `test_core_action_taxonomy.py`, `test_core_mtm.py`,
  `test_core_sizing_flows.py`. Every threshold is probed on both sides and every
  item, row and reason text is compared in full.
- Code that no test could distinguish from a changed version was simplified
  rather than excluded, without changing what the user sees:
  - `score_model`: no clamp (each score is bounded by its formula), no dead
    guards, one date parse.
  - `action_taxonomy`: labels come straight from `label_for`; Today/This month
    ordering is a plain stable sort; sells use the untouchable and size laws
    directly (Long-term holdings never reach that path).
  - `sizing`: no redundant guard in `sell_amount`.
  - `flows`: a flow without a type is a buy via one named constant.
  - `mtm`: SQL in module-level constants; `backfill` lets a database error reach
    its callers (all three already catch it) instead of skipping rows silently;
    the startup catch-up always rebuilds the whole store and closes its
    connection with `contextlib.closing`.
- The 13 remaining equivalent comparisons (SQL text in `flows`, `>` vs `>=` on
  continuous measures, whole-10-EUR buys against the 25 EUR minimum) carry
  `# pragma: no mutate` with the reason. Policy: `docs/stub_policy.md`.

### Removed

- Unused: `sizing.can_sell`, `mtm.refresh`, `mtm.held_symbols`,
  `mtm.read_series` (the chart reads `read_total_series`), and the unused
  `price_lookup` / `start` / `end` parameters of `mtm.backfill`.

## [10.8.10] - 2026-10-23

"Make the code do what the docs say." An audit of CONTEXT.md against the code
found rules that were documented but not true. This release makes them true (or
corrects the doc where the code was right), removes dead code, and replaces the
1,500-line ruling log with a current CONTEXT.md.

### Fixed

- **The render path wrote to the database (R-C4).** Every Portfolio render
  synced the advice log. The ONE list is now built by
  [`quant/engine/today_list.py`](quant/engine/today_list.py) and only annotated on
  render (`advice_state.annotate`); the daily job, Confirm and save, `refresh` and
  `run` persist it. The savings reminder reads through a read-only connection.
- **Plan change could never fire.** No caller passed the month count and the
  thresholds were hard-coded. It now uses `PLAN_CHANGE_MONTHS` / `PLAN_CHANGE_GAP`
  and per-symbol month-ends under target from the valuation store.
- **Bear-market logic never fired on real data.** Reviews store
  rising/falling/mixed while advice, alerts, the allocator and the taxonomy
  compared against "bear". One normaliser (`regime_constraints.regime_key` /
  `is_bear`) accepts both. The analysis regime stage used a 0–15 score as a
  probability (almost always "bull") and threw the result away; it now uses the
  probability, `regime_from_bull_prob`, and stores the estimate for `read_regime`.
- **False swaps in the invest plan.** Its open-advice set was built with
  `scores={}`, so every non-Long-term holding scored 0 and "trailed" any idea.
  Swaps now need a scored Active/Speculative holding, and a swapped symbol gets no
  standalone buy/sell.
- **Sells never routed to ideas.** The page did not pass the idea list to the
  pairing; the "hold proceeds" text no longer claims a hurdle that is not applied.
- **"since first purchase" counted deposits as gains.** It is now Modified Dietz
  over the ledger flows (`flows.since_first_return`).
- **Delta badge printed "-0 EUR" / "-0.0%"** (and ±0.50 EUR was neutral).
- **Automatic snapshots deleted full backups** and reset `last_backup_at`. They
  now live in `data/backups/auto/` with their own prefix and pruning.
- **Run analysis never fetched prices.** It now runs `refresh`, then `run`.
- **Prices were "stale" every weekend.** Price freshness counts trading days.
- **Scores disagreed between tabs.** Holdings analysis and the threat floor read
  the same composite as Research; class weights in advice and the allocator come
  from `weights.class_weights` (R-C3).
- **USD holdings valued at EUR/USD 1.0.** Both FX sources could fail in the
  daily job (Yahoo rate-limited after the universe download; the ECB fallback had
  moved and answered 403 to urllib's default User-Agent, so it never worked), and
  the backfill then rewrote the whole stored history at 1.0 (AMZN about 15% too
  high). The fallback works again, and the last live rate is persisted and used
  offline. The next successful daily run rewrites the history.
- **Flaky CI test.** The Research inspect-control test matched Pipeline health's
  "Stage" column; it now matches the Research column spec. The async fetch test no
  longer hits the network.

### Removed

Everything below was unreachable from every entry point (CLI, dashboard, pages,
daily timer) and is deleted with the tests that only exercised it; tests of
live code were kept (about 9,000 lines of code and tests removed).

- Modules: the monthly allocator and savings-plan block (superseded by
  `invest_plan`), the Buffett filter, alpha metrics (DSR / IC), data validation,
  signal routing, TCA, watchlist discovery, broker reconciliation (+ the hidden
  `reconcile` command), the fortress / speculative / alpha tier scorers, the
  signal cache, table recovery, the legacy `AlertSystem`, the cash-rate schedule
  (and its live web fetch), the disk cache (+ `cache-stats` / `clear-cache`), the
  pending-sync marker, `engine/steps.py`, `reporting/reporting.py`,
  `utils/retry.py`.
- `portfolio/optimizer.py` is now `portfolio/trade_size.py`: the unused
  mean-CVaR optimizer is gone; the two fee/liquidity gates the review audit uses
  stay.
- Functions inside live modules no caller reaches (batch/conviction/Kelly
  scoring, emergency-sell / Sharpe / VaR helpers, `mtm.write_valuation`, CSV sync
  reminders, `run_morning`, tier auto-assignment, dead UI helpers and palette
  tokens), 67 unused config constants, 369 unused copy strings.
- Scripts: `setup_cron.sh`, `reconcile_broker.py`, `benchmark.py` (broken),
  `final_verification.py`, `audit_docstrings.py`, `audit_type_hints.py`,
  `migrate_tiers.py`; the root `main.py` / `data_updater.py` shims.
- New databases no longer create `trade_log`, `portfolio_snapshot`,
  `monthly_plans`, `fundamentals_history`, `portfolio_value_history` (no reader);
  existing databases keep them.
- `data/watchlist.csv` (never read) and the unused weekly backup nag.
- Unused dependencies `cvxpy`, `arch`, `openpyxl`, `beautifulsoup4`, `markdown`; `requests` moves
  from the dashboard extra to the core. The no-op CPU-torch index is dropped from
  CI; the stale `uv.lock` (10.4.2) is removed.

### Changed

- [`CONTEXT.md`](CONTEXT.md) states the current vocabulary, architecture and
  rules; the old ruling log is archived in
  [`docs/history/CONTEXT-to-v10.8.9.md`](docs/history/CONTEXT-to-v10.8.9.md).
- README, `docs/backup.md`, `docs/performance.md`, `docs/api.md`, `mkdocs.yml`
  and the package metadata describe the actual product (version 10.8.10
  everywhere).
- Backup hints point to Settings → Back up now (the bare `quant` command is not on
  PATH after `./install.sh`). The doctor lists stale pre-10.8.1 copies of user
  data left in the code checkout.

### Second pass: a real daily tool (same release)

A review of every function against one question: does it help the investor
decide, does it work on real data, or should it go. Several items above were
superseded by this pass (the month-count plan change, the HMM regime, the
`trade_size` gates).

#### Added

- **Daily Telegram digest** ([`notify.py`](quant/engine/notify.py)): one message
  per trading morning with the total, the day change, the return since first
  purchase, the market trend, the ONE list, holdings vs target with their score,
  up to three notable headlines and any failed analysis stage. Sent once per
  price date from the 07:45 run; also written to `outputs/daily_<date>.md`.
  Settings → Telegram saves the bot and sends a test. Mail is not supported.
- **Editable targets**: Update holdings → Class and target writes `tiers.csv`
  (`target_pct`). The four hard-coded targets migrate there once. A holding
  without a target gets no drift advice (it used to count as a 0% target).
- **Stock splits**: refresh reads Yahoo's split events into `splits`; a split
  inside the incremental window refetches that symbol in full. The valuation
  store restates older saved tables by later splits, and Review changes shows a
  "Split" row instead of a fake buy/sell.
- **Crash threat**: a fall of 15% within 7 days.
- **Mark done** snoozes the same item for 7 days.

#### Changed

- **Scores** ([`score_model.py`](quant/engine/score_model.py)): technical =
  12-1 momentum + price vs the 200-day average; fundamental (stocks only) = P/E,
  PEG, ROE, debt/equity, interest cover; sentiment = FinBERT on recent headlines
  with a 7-day half-life. Weights 0.50 / 0.35 / 0.15 over the parts present; the
  12-point penalty for a missing part is gone, confidence carries it instead.
  Ideas need high confidence; the score floor needs medium or better.
- **Regime**: the index more than 2% above / below its 200-day average on three
  consecutive closes (bull / bear), else chop. Replaces the HMM fit.
- **News**: Yahoo RSS headlines per symbol, deduplicated, scored once by
  FinBERT during refresh and stored in `nlp_evidence` (60 days). The table had
  had no writer since v10.5, so sentiment was always missing.
- **One rule set**: [`action_taxonomy.py`](quant/engine/action_taxonomy.py) is
  the only decision code (rebalance, plan change, threat, swap). Plan change is
  a plain gap from target.
- **Positions** use the latest market value from the valuation store, and
  shares = invested / average cost (they were value / cost).
- **Valuation store** is rebuilt from the saved holdings tables
  (`position_snapshots`) instead of a reconstructed trade ledger, which had
  drifted to about half the real value.
- **Currencies**: the instrument currency comes from Yahoo via the registry;
  every currency (not only USD) has the Yahoo → ECB → last-known-rate chain.
- **Refresh** skips a symbol that fails a data check instead of aborting, keeps
  funnel survivors for 7 days, and fetches fundamentals only for stocks.
- `quant run` is the analysis chain. `health-check` is folded into `doctor`.

#### Removed

- The old review pipeline (`quant/main.py`, `analytics/`, process-pool scoring,
  the HMM, VaR penalty, filing-text NLP, the audit CSV and run artifacts): no
  page or rule read its output.
- The separate alerts engine and `advice.build_advice` (a second and third rule
  set; Active buys needed a field that never existed).
- SEC filings (`sec_edgar`, the drawer's SEC section), `async_fetcher`,
  `trade_size`, `risk`, `history`, the review notifier, `features/`, `infra/`,
  `utils/`.
- CLI: `reconcile`, `ack`, `news-doctor`, `health-check`, `validate-tiers`,
  `repair-tiers`, `cache-stats`, `clear-cache`; mail in `notify-setup`.
- Scripts `backtest.py`, `make_golden.py`, `repair_registry.py`, the golden
  workflow and its CI step.
- New databases no longer create `nlp_scores`, `portfolio_history`,
  `universe_events`, `rebalance_log`, `alerts`, `holdings_meta`.

## [10.8.9] - 2026-10-13

"Close the defect register." The P3 residuals shared one pattern: mechanisms were
introduced locally instead of product-wide, and copy fixes were applied per string
instead of as a lint suite. This final polish release generalizes the column
contract to every table, binds the chart overlay to its view, and consolidates the
copy guards into ONE lint module. After this release every historical defect id
(register items 1-41 plus F1-F5) is closed.

### Owner rulings (binding)

- **R-F1 — column-spec contract product-wide.** The contract in
  [`quant/ui/columns.py`](quant/ui/columns.py) governs EVERY table: non-empty
  headers, currency in the header for monetary columns, a declared column budget
  per table, and low-priority content moved to the drawer/tooltip instead of
  widening the table. No table may overflow the default container.
- **R-F2 — chart overlays are view-bound.** The benchmark toggle exists only in
  Growth view; the chart carries no caption that duplicates header metrics.
- **R-F3 — one copy-lint module.** ONE lint test module covers all known bad copy
  patterns; per-string fixes without a lint are not accepted.

### Fixed

- **Research table overflow (F1, T1)**: the column-spec contract now governs every
  table. The Research funnel renders `Symbol | Class | Stage | Score | Confidence |
  News | Now / Target` (component detail moved to the inspect drawer, where it
  already lived); a global AppTest table audit is the permanent overflow guard.
- **Benchmark toggle (F2, T2)**: the benchmark checkbox renders only in Growth view
  and its state is preserved across view switches.
- **Duplicated chart caption (F3, T2)**: no caption above/below the chart restates a
  header metric; the header keeps Total value, delta badge, "Prices as of" and
  "since first purchase" only.
- **Telegram copy (F4, T3)**: the Settings line is "Telegram: on, last test ok"
  (status word + last-test result only).
- **Scattered copy lints (F5, T3)**: consolidated into
  [`tests/test_copy_lints.py`](tests/test_copy_lints.py).

### Tests

- [`tests/test_v10_8_9_phase1.py`](tests/test_v10_8_9_phase1.py): the product-wide
  column-spec invariants + the global AppTest table audit (non-empty headers,
  currency notes, budget, no over-declared table) and the 15-row Research case.
- [`tests/test_v10_8_9_phase2.py`](tests/test_v10_8_9_phase2.py): the benchmark
  checkbox is absent in Value and present in Growth, its state survives a view
  switch, and no caption duplicates a header metric.
- [`tests/test_copy_lints.py`](tests/test_copy_lints.py): the consolidated copy
  lints with a parametrized self-test that fails on each injected bad pattern.

### Notes

- The register-closure table (items 1-41 reconstructed from the CONTEXT.md bug
  ledger plus the CHANGELOG D-ids, and F1-F5) is in
  [`plans/v10.8.9-report.md`](plans/v10.8.9-report.md); none remain open.

## [10.8.8] - 2026-10-13

"Introduce the three missing contracts." The remaining P2 defects were
UI-correctness defects with a common pattern: a missing contract. The broker
editor grew column-by-column until it overflowed; Holdings Analysis status
columns were placeholders; the day-delta badge formatted a number without a
sign -> icon/color mapping. This release introduces the three contracts and
enforces each with a test that would have caught the original defect. No new
pages, dependencies or visual density.

### Owner rulings (binding)

- **R-P1 — editor column contract.** The broker editor grid contains ONLY typed
  inputs (plus a hidden index). Derived and live data live OUTSIDE the grid, in a
  read-only check table. No table exceeds the default Streamlit container width;
  every column has a non-empty header and, where applicable, a currency in the
  header.
- **R-P2 — derived status columns.** Status columns are DERIVED, never
  placeholders: every cell is computed from advice state, weights, or the run
  manifest; unknown => reasoned empty state, never "held" / bare 0 / bare "-".
- **R-P3 — one delta badge.** ONE pure helper owns every delta badge in the
  product: sign -> icon/color/text with explicit rounding rules. No inline badge
  formatting anywhere else.

### Fixed

- **Editor column contract + Entry-check table (D1/D2/D3, T1)**: ONE column-spec
  contract ([`quant/ui/columns.py`](quant/ui/columns.py)) drives the broker
  editor. The grid is exactly `Name | Instrument | Avg cost / share (paid ccy) |
  Value (EUR) | Profit (EUR) | Plan (EUR/m)` (index hidden, no remove column);
  every header is non-empty and money columns carry their currency. Below the
  grid, a read-only **Entry check** table (`Instrument | Shares (derived) | Typed
  value (EUR) | Live value (EUR) | Delta %`) is the ONLY place live and typed
  meet, with an amber row when `|Delta| > 1%`. Addendum A1: the `Name` cell never
  embeds the ticker. Addendum A2: the Entry-check identity column is `Instrument`.
- **Derived Holdings Analysis + drawer contract (D4/D5, T2)**: the `Reason` cell
  is derived from advice state and weights ("<Verb> ~<amount> EUR, open since
  <date>" or "no open advice; drift <x.x> pp vs <target>% target"; never "held");
  the `Alerts` cell counts the open Threat-verb triggers (stop / drawdown / score
  floor / regime). The coverage line is the ONE helper
  ([`manifest.coverage_line`](quant/engine/manifest.py)) and never a bare "-". The
  drawer has a fixed five-section order (price chart; score + component bars;
  news; SEC; open advice), each with an explicit empty state.
- **Delta-badge contract (D6, T3)**: ONE pure helper
  ([`copy.delta_badge`](quant/ui/copy.py)) maps the sign of EUR to icon/color/text
  (up/green, down/red, dot/neutral when `|eur| < 0.5`); the text is
  `"<eur:+.0f> EUR (<pct:+.1f>%)"`, except when the rounded pct is 0.0 while
  `eur != 0`, then `"<eur:+.0f> EUR (<0.1% signed)"`. `"-0.0%"` is
  unrepresentable. The Portfolio header calls only this helper.

### Tests

- [`tests/test_v10_8_8_phase1.py`](tests/test_v10_8_8_phase1.py): the editor
  header set equals the contract; every header non-empty; the column budgets; the
  cost header carries its currency; the A1 clean-Name lint; the Entry-check amber
  case; the rendered headers equal the contract (AppTest).
- [`tests/test_v10_8_8_phase2.py`](tests/test_v10_8_8_phase2.py): the derived
  Reason/Alerts cells; the coverage line never a bare "-"; the drawer's five
  sections with and without news/SEC data; the coverage/held grep guards.
- [`tests/test_v10_8_8_phase3.py`](tests/test_v10_8_8_phase3.py): the delta-badge
  case table; `"-0.0%"` unrepresentable; the sign drives the icon/color; the
  inline-badge grep guard; the Portfolio header badge on a down day.

### Notes

- The environment's pandas 3.0.3 requires jinja2 >= 3.1.5 for the pandas Styler
  (the amber Entry-check row); jinja2 was upgraded from 3.1.2 to 3.1.6 in the
  project venv. No new dependency was added.

## [10.8.7] - 2026-10-13

"Repair the model, not the rendering." The P1 defects are closed at the model
level: cash is no longer an entity, scoring computes and degrades gracefully,
there is ONE weight math, the decision list carries more than rebalancing, and
startup writes happen once per process. No new pages, dependencies or visual
density.

### Owner rulings (binding)

- **R-C1 — cash is not an entity.** No cash row, target, line, weight or verb.
  Free money exists only as (a) the amount typed in the invest block and (b)
  whatever sits at the broker, untracked. The only permitted trace is a sell
  advice without a paired buy, reasoned "hold proceeds at the broker, untracked".
- **R-C2 — scoring degrades gracefully.** Any subset of components yields a
  numeric composite plus a confidence tier; a missing component is a documented
  neutral penalty, never an abort and never a dash.
- **R-C3 — ONE weight math.** `instrument_weights` + `class_weights`
  (invested-only) in one module; every consumer calls them.
- **R-C4 — single writer.** Writes happen only in the daily job, confirm, refresh
  and the once-per-process startup catch-up. The render path is read-only.

### Fixed

- **Cash removed from the model (E1/T1)**: `portfolio_total` is the sum of
  invested position values only; the flows->cash computation is deleted; the
  `portfolio_total.cash_eur` column is frozen audit data (written NULL, never
  read). The Cash row, cash target, cash chart line, cash hover key and the
  "Deploy cash" verb are gone. A sell with no eligible buy is reasoned "hold
  proceeds at the broker, untracked". The invest remainder renders ONE neutral
  line ("<X> EUR remain at the broker (not tracked).") with correct
  singular/plural. The v10.8.2 no-cash smoke test is reinstated, plus a grep-guard
  that fails on any read of `cash_eur` outside the schema.
- **Scoring computes and explains (E2/T2)**: a pure `composite_score` yields a
  numeric composite + confidence tier from whatever components exist (technical
  from prices is always present). The analysis chain (prices -> fundamentals ->
  nlp -> regime -> scoring -> optimization) runs in the daily job AND the
  on-demand "Run analysis" button, writing one `run_manifest` row per stage
  (`ok-fresh` / `ok-reused` / `failed` / `missing`, coverage n/N). Fetch stages
  reuse data fresher than their TTL (prices 1 day, fundamentals 7 days, nlp 1
  day); compute stages always recompute. A new `scores` store feeds Research,
  the taxonomy and the invest plan; a computed-but-low score renders as a NUMBER
  plus a confidence chip, never "-". Watched non-held symbols with composite >=
  `IDEA_FLOOR` become Ideas.
- **ONE weight math + consistent plan (E3/T3)**: `instrument_weights` and
  `class_weights` (invested-only) live in [`quant/engine/weights.py`](quant/engine/weights.py);
  the Holdings table, class table, decision drift and invest plan call only them
  (a lint test fails on any other weight computation in UI/engine code). The
  invest plan takes the open-advice set as input (no buy into an open trim/sell;
  the exclusion is noted in one line), separates one-off EUR from savings-plan
  EUR/m, and can suggest a non-held idea (How = "New position").
- **Decision taxonomy beyond rebalancing (E4/T4)**: Rebalance / Threat / Swap /
  Plan change, each ONE item with a verb, amount, one reason and an evidence
  pointer. A swappable position never gets a standalone sell, so a swap item and
  a rebalance item for the same symbol never coexist. All thresholds are named
  constants in [`quant/config.py`](quant/config.py).
- **Write hygiene (E5/T5)**: both startup backfills (display names, valuation
  catch-up) run once per process, before first render, with bounded retry +
  exponential backoff; on final failure ONE quiet log line and a `names` /
  `valuation` stage `stale` flag. Zero writes during reruns.

### Changed

- **Class words (A1)**: the canonical UI words are **Long-term / Active /
  Speculative** (descriptive form "Speculative (high risk)"), from the single
  [`quant/ui/terminology.py`](quant/ui/terminology.py) map. "Small bets" and
  "FORTRESS" are banned from UI strings by a lint test.

### Tests

- [`tests/test_v10_8_7_phase1.py`](tests/test_v10_8_7_phase1.py): cash-absence
  (Total = invested only; class Now sums to 100%; no advice mentions a cash
  percentage; the remainder line grammar) and write hygiene (once-per-process;
  locked DB => one quiet line + stale flag, no print, no traceback).
- [`tests/test_v10_8_7_phase2.py`](tests/test_v10_8_7_phase2.py): the pure
  composite + confidence tier; the pipeline + manifest on a prices-only fixture
  (numeric composites, scoring ok coverage N/N, fundamentals/nlp flagged
  missing, reasoned regime empty state, TTL reuse).
- [`tests/test_v10_8_7_phase3.py`](tests/test_v10_8_7_phase3.py): the ONE weight
  math; plan vs open advice; one-off vs EUR/m separation; the weight-computation
  and class-synonym lints.
- [`tests/test_v10_8_7_phase4.py`](tests/test_v10_8_7_phase4.py): a synthesized
  trigger per verb; Today before This month; swap + rebalance never coexist;
  thresholds are config constants.

### Notes

- The Tier W warn baseline grew 94 -> 98 for the new analysis module's
  non-blocking guards.

## [10.8.6] - 2026-10-13

"Fix the P0 defects permanently." The Research tab can no longer crash on a duplicate
Streamlit key, and the chart is correct by construction: the valuation store is the
single source, the day delta and the chart tail are computed by named pure helpers, and
six invariants enforce it. No new pages, dependencies or visual density.

### Fixed

- **Research crash (Defect A)**: the per-row drawers were rendered eagerly inside
  `st.expander` (whose body runs every rerun) with a symbol-only chart key, so the same
  symbol in Holdings Analysis and Research collided on a page-global key
  (`StreamlitDuplicateElementKey`). Each tab now has ONE lazy "Inspect symbol" select;
  the drawer renders only for the selected symbol, and every widget key is scoped by the
  tab context (`ha_*` / `rs_*`). Each of the four Full-analysis tabs is wrapped in an
  error boundary, so one failing tab renders an in-tab error card and the other three
  still render ([`quant/ui/pages.py`](quant/ui/pages.py)).
- **Chart correctness (Defect B)**: the chart and the header delta now read ONLY the
  valuation store through named pure helpers
  ([`quant/reporting/artifacts.py`](quant/reporting/artifacts.py)):
  `compute_day_delta` (the header number), `compute_growth_view` (portfolio + one line
  per held asset, normalized to 100), `compute_value_view_hover` (total + cash + each
  held asset), and `format_chart_ticks` / `chart_tick_dates` (unique, readable dates).
  `mtm.day_delta` routes through `compute_day_delta`, so the header and the invariant can
  never drift. The Value view carries one composed per-asset hover; the Growth view draws
  the portfolio plus one line per held asset; the tail equals the latest close.
- **Startup catch-up**: [`mtm.catch_up`](quant/engine/mtm.py) runs once per process start
  (before first render, never inside a rerun) and backfills the store to the latest price
  with bounded retry; on final failure it logs one line and marks the `valuation` stage
  `stale` in `run_manifest`.

### Added

- **Store accessors** ([`quant/engine/mtm.py`](quant/engine/mtm.py)):
  `read_series(symbol, start, end)`, `portfolio_total(date)`, `held_symbols(as_of)`,
  `latest_market_date()`.

### Tests

- [`tests/test_v10_8_6_invariants.py`](tests/test_v10_8_6_invariants.py): all four tabs
  render; cross-tab inspection of overlapping symbols raises no duplicate key/id; the
  error boundary isolates a forced failure; the six Defect-B invariants on a synthetic
  buy/sell/split ledger; catch-up tail-equal and lock-held retry; the header-delta smoke.

## [10.8.5] - 2026-10-12

"Close the gaps." The Research tab no longer crashes, the chart is continuous with
per-asset lines, the ONE list carries five verb classes, and the Update holdings table
fits the screen. No new pages, navigation, chart libraries or dependencies.

### Fixed

- **Research crash (D1/D2)**: `StreamlitDuplicateElementId` from eagerly rendering an
  identical `plotly_chart` for every expanded row
  ([`quant/ui/pages.py`](quant/ui/pages.py)). Every drawer chart now carries a
  symbol-unique key; the funnel table renders.
- **Flat chart / wrong delta / lagging tail (D3/D4/D5/D7)**: the valuation writer now
  **backfills every trading day** the portfolio was held
  ([`mtm.backfill`](quant/engine/mtm.py)); the daily job, confirm and refresh all call
  it. The series has one point per trading day, the day delta is exactly
  `total(D) − total(D−1)`, and the chart tail equals the latest close. The home "as of"
  reads the store date.
- **Duplicated caption (D6)**: the in-plot "+X% since <date>" annotation (which
  duplicated the header) was removed.
- **Duplicated ticker (D8)**: advice labels route through
  [`label_for`](quant/ui/search.py), so "Sell ~65 EUR of Nasdaq 100 (SXRV)" never
  doubles the ticker.
- **Telegram duplication (D14)**: the status line is now "Telegram: on, last test ok".
- **Cash row (D15)**: "Now 0% / target 10%", and the row name is distinct from its
  class (no "Cash  Cash").
- **Update holdings (D10/D11/D13)**: no unnamed index column (`hide_index=True`), a
  smaller column-priority set with widths, derived Shares and a live-vs-typed Check
  badge; the Plan column stays editable.

### Added

- **Wider decision taxonomy (D9)** ([`quant/engine/action_taxonomy.py`](quant/engine/action_taxonomy.py)):
  five verb classes — **Rebalance**, **Threat** (stop/take, drawdown, score floor,
  bear regime), **Swap** (a paired sell→buy after the fee/tax/confidence hurdle),
  **Plan change** (Long-term under target for K months), **Cash deploy** (cash over
  target into the top idea). Each is one item in the ONE list with a reason and an
  evidence link; Today items rank before This-month.
- **Holdings Analysis drill-down (D12)** ([`_render_holdings_analysis`](quant/ui/pages.py)):
  Symbol | Class | Now / Target | Drift (pp) | Score | Alerts | Reason, with the same
  per-row drawer used in Research.

### Changed

- **Benchmark overlay is Growth-view only (D17)**.
- **Update holdings** drops the always-visible Name column (shown in the Research and
  Holdings views) and the redundant live columns.

### Tests

- [`tests/test_v10_8_5.py`](tests/test_v10_8_5.py): Research crash/content/interaction,
  per-trading-day MTM + day delta, the five taxonomy classes, the Holdings drill-down,
  and a UI duplicate-ticker/duplicate-word lint.

### Notes

- The Tier W warn baseline grew 91 -> 94 for the new module's non-blocking guards.

## [10.8.4] - 2026-10-12

"Repair and unify the daily workflow." The product is anchored on one loop again:
update the table, the system recomputes everything and shows freshness, Home shows
ONE action list with sells paired to where the money goes, you act in the broker,
confirm, optionally invest, repeat. Computed outputs no longer render as None, the
chart tail tracks the latest stored price, and advice is a stateful object.

### Owner rulings (superseding doctrine)

- **Cash is reintroduced** as a first-class row on Portfolio (class "Cash", target
  from strategy), included in Total value, and a routing target for sell proceeds.
  The v10.8.2 "no cash" doctrine is superseded; the enforcing test became the UI
  smoke test (no literal None/NaN on any page).
- **New single-source stores**: `valuation`, `portfolio_total`, `splits`,
  `run_manifest`, `advice_log`.
- **Version bumped to 10.8.4.**

### Added

- **Daily mark-to-market store** ([`quant/engine/mtm.py`](quant/engine/mtm.py)):
  `valuation(date, symbol, shares, price_eur, fx, value_eur, source)` +
  `portfolio_total(date, value_eur, cash_eur)`. Written by the daily job, confirm &
  save, and the on-demand refresh; idempotent per (date, symbol). Shares are
  reconstructed from the ledger (buys/sells + corporate-action splits); cash is
  tracked from the flows. Every chart, delta, holdings value and class weight reads
  this store.
- **Analysis pipeline validity contract**
  ([`quant/engine/manifest.py`](quant/engine/manifest.py)): `run_manifest` records
  every stage (prices, fundamentals, nlp, regime, scoring, optimization, valuation)
  with status/coverage/error, so a UI empty state names the failed stage instead of
  guessing. Scoring penalises missing NLP but still scores (low confidence flag).
- **Stateful advice log** ([`quant/engine/advice_state.py`](quant/engine/advice_state.py)):
  advice carries id / created_at / open_since / status; a repeated item shows
  "open since <date>"; a finished item stops repeating and lands in the History
  advice log.
- **Sell pairing** ([`quant/engine/pairing.py`](quant/engine/pairing.py)): every
  sell proposes its proceeds routing in the same item — largest underweight holding,
  else the highest-score idea, else "hold as cash (cash target X%)".
- **Savings-plan reminder lifecycle**
  ([`quant/engine/reminders.py`](quant/engine/reminders.py)): a stateful task that
  triggers after the plan date when the flow is missing, auto-clears on confirm, and
  persists an explicit dismissal. Rendered as a task item in the action area.

### Changed

- **Update holdings** (T2): live Value/Profit/derived Shares as read-only columns
  from the valuation store, a >1% mismatch check against the typed value, currency
  labels, an "as of" timestamp, and a data-editor cache fix so a refresh re-syncs
  the widget. The expander is renamed "Instrument type (Stock / Fund / Commodity)".
- **Portfolio home** (T3): a labeled day change ("vs previous close: ±X EUR (±Y%)")
  and a "since first purchase" line, both from the store; the chart's Value view
  shows the total with cash and a per-asset hover, the Growth view shows one
  normalized-100 line per held asset plus the portfolio; at most ~6 unique x ticks;
  cash is a row in the Holdings table and part of Total value.
- **Invest block** (T8): presets 50/100/500, an inline strategy confirm, a class plan
  whose rows sum to the amount, and "Add to today's list" pushing This-month items.
- **Full analysis** (T6): Universe scan + Ideas merge into ONE "Research" funnel
  table (stage Held/Watchlist/Idea/Rejected, score, confidence, news, weight,
  reason) with row drawers (price chart, components, news, SEC mentions); a Market
  tab with a reason + Run analysis; a Pipeline health table; an on-demand,
  idempotent Run analysis button.
- **Copy** (T9): "Sell about 65 EUR of Nasdaq 100 (SXRV) (SXRV.DE)" became
  "Sell ~65 EUR of Nasdaq 100 (SXRV.DE)" (one verb, one ticker); the home bottom
  navigation buttons were removed (navigation already exists).

### Removed

- The home bottom "Update holdings" / "Full analysis" navigation buttons (T9).
- The floating savings-plan banner (replaced by a task item, T4).

### Tests

- [`tests/test_v10_8_4_phase1.py`](tests/test_v10_8_4_phase1.py) (14),
  [`tests/test_v10_8_4_phase2.py`](tests/test_v10_8_4_phase2.py) (12),
  [`tests/test_v10_8_4_phase3.py`](tests/test_v10_8_4_phase3.py) (6),
  [`tests/test_v10_8_4_phase4.py`](tests/test_v10_8_4_phase4.py) (4). The former
  no-cash test became the UI smoke test (no literal None/NaN on any page; cash row
  present on Portfolio).

### Notes

- The Tier W warn baseline grew 87 -> 91 for the new modules' non-blocking loader/UI
  guards ([`tests/warn_baseline.txt`](tests/warn_baseline.txt)).

## [10.8.3] - 2026-10-08

"Live pages, editable history, class-based investing." The five pages now read the
user's real holdings the moment the table is saved, the invest block balances the
three classes toward the chosen strategy, and the History ledger can be corrected.

### Fixed

- **Empty pages after an update** (#3): Portfolio, Full analysis and "What to do"
  read [`holdings_view()`](quant/engine/holdings_view.py) (live positions + tiers +
  targets) instead of a `quant run` review artifact the one-workflow never
  produced.
- **Tax figures always 0.00** (#4b): [`page_history`](quant/ui/pages.py) read the
  wrong dict keys; it now uses `realized_gains_eur`,
  `sparerpauschbetrag_remaining_eur`, `estimated_tax_eur` and wires the Filing
  status radio.
- **"Nothing to do … next market close"** (#4c): the empty state now says the
  classes are in balance and prices are up to date.
- **"Change type" did nothing** (#4a): it is now a real instrument-class override
  ([`set_instrument_class`](quant/data/registry_repair.py)), in plain words (Stock /
  Fund / Commodity).
- **Settings stubs** (#6, #7): "Refresh prices", "Update software" and "Back up
  now" now run and report instead of printing a console instruction.

### Changed

- **The invest block is class-based** (#4d): one amount input, a
  `Class | Now | Target | Suggested` table (FORTRESS / ALPHA / SPECULATIVE), then
  the instruments to buy. Long-term buys are the savings plan (free); active buys
  are one-off. The strategy (risk profile) selector moved here from Settings. The
  Every month / Once toggle and the "Plan now" column are removed.
  Engine: [`quant/engine/invest_plan.py`](quant/engine/invest_plan.py).
- **The ONE list is timed and directional** (#4d follow-up): "Today" (urgent sells,
  stop-loss, alerts) and "This month" (savings-plan buys, rebalancing), each Buy
  and Sell, tagged by class ([`decisions.timed_items`](quant/engine/decisions.py)).
- **"Entry price per share" → "Average cost per share"** (#2): the fee-inclusive
  cost basis, in English, with a one-line hint.
- **History is editable** (#1): an editable trades table (update, add, delete in
  one transaction) via [`ledger.replace_trades`](quant/engine/ledger.py).
- **Settings** (#5): the duplicate "Monthly amount to invest" is gone.

### Removed

- The `Every month / Once` toggle and the `Plan now` column from the invest block.

### Tests

- [`tests/test_v10_8_3.py`](tests/test_v10_8_3.py): live view, class invest plan,
  timed list, editable ledger, instrument override, tax keys.

## [10.8.2] - 2026-10-08

"One workflow." The product is reset around a single workflow: enter what you own,
review the changes, confirm and save, act in the broker, repeat. Everything that
does not serve that workflow is deleted.

### Added

- **Review diff** ([`quant/engine/diff.py`](quant/engine/diff.py)): Bought / Sold
  (with an estimated realized gain) / Market move per ticker, with a rounding
  tolerance; shares are derived from invested / Einstandskurs, never a price lookup.
- **Confirm and save** ([`quant/engine/confirm.py`](quant/engine/confirm.py)): one
  action that backs up, writes the table, appends a position snapshot and records
  the diff in the ledger.
- **Savings-plan allocation** ([`quant/engine/savings_plan.py`](quant/engine/savings_plan.py)):
  proposed monthly rates (Plan now / Suggested / Change) and one-off whole orders.
- **The invest block** on Portfolio: one amount, Every month / Once, a suggestion
  only; the app never controls the broker's plans and never stores the "Once" amount.
- **Optional `Plan_EUR_month` column** in the holdings table (the 6th editor column).
- **Plan-day reminder** on Portfolio after the plan day, and a "Bought (savings
  plan)" label in the Review diff when a buy matches the saved plan.
- **The five pages** ([`quant/ui/pages.py`](quant/ui/pages.py)): Portfolio home,
  Update holdings, History, Full analysis, Settings.
- **Root install/start/update scripts** (shell + Windows).

### Changed

- **Chart fixed** ([`quant/engine/value_series.py`](quant/engine/value_series.py)):
  the series runs to the latest price date, skips days with no price (never a zero
  point) and carries the last close forward.
- **One list** ([`quant/engine/decisions.py`](quant/engine/decisions.py)): every
  item is "Verb Name (TICKER) amount" plus one reason; a position that needs
  nothing is not an item.
- **Telegram only** ([`quant/engine/notify.py`](quant/engine/notify.py)): one
  `send`, at most two messages per local day, only when the list changed; email
  removed.
- **CLI**: six user commands (`dash`, `refresh`, `daily`, `upgrade`, `backup`,
  `doctor`); the rest are hidden internals.
- **`render.py` rewritten lean** (2470 -> 330 lines): only the helpers the five
  pages share remain; the old page renderers and their helpers are gone.
- **Cash removed from the decision engine**: the `to_cash` advice kind and the
  bear-regime cash line are gone; a suppressed buy is still recorded as a rejected
  note. The five pages render no "cash" string (guarded by a test).
- **News stack is optional**: `torch`/`transformers` moved to the `news` extra;
  without it the Market tab says so in one line and everything else works.
- **README** rewritten to 30 lines.

### Removed

- Development-only modules unreachable from the five pages: `scenario_simulator`,
  `mailer`, `health_score`, `attribution`, `feature_cache`, `incremental`,
  `validation_engine`, `portfolio_context`, `cash_manager`, `reporting_advanced`,
  `strategy_engine` + `strategies/`, `risk_monitor`, `tax_optimizer`,
  `reporting/web` + `quant publish`, `weekly_report`, `briefing`, `setup`,
  `retention`, `autobalance`, `behavioral_guardrails`, and the legacy
  advanced-briefing pipeline in `main.py`, with their tests.
- **Monthly-plan approval/actuals** (`plans.save_plan`/`load_plan`/`enter_actuals`
  and the Sparplan flow writers in `flows.py`) and the old page renderers, with
  their tests. `plans.py` keeps only the pending-sync marker.
- **Backtest moved** from `quant/strategy/backtest.py` to `scripts/backtest.py`
  (a dev tool, not shipped in the wheel).

## [10.8.1] - 2026-10-08

"Your data never resets." The owner reported that changes made in the web app
were lost after quitting or updating ("I update the amount I invested, reopen the
site, and it is back to the default"). The root cause was that user state lived
inside the repository folder and was untracked in 10.8.0, so a `git pull` that
removed it (or a `git clean -fdx`, or a re-clone) deleted it, and the app then
re-seeded empty templates. This release moves user state out of the repository
for every launch and brings the old state forward, once, without deleting it.

### Fixed

- **User state no longer lives in the repository.** The writable root is always
  the OS per-user data dir (`platformdirs.user_data_dir("quant-ai")`), also in a
  source checkout; `QUANT_DATA_DIR` stays as the test/CI override
  ([`quant/paths.py`](quant/paths.py)). A new `CODE_ROOT` is the code checkout
  used for git operations and the scheduler working directory. This removes the
  A1 root cause where `data/portfolio.csv`, `data/account.yaml`, `data/tiers.csv`,
  `data/backups/` and `quant_cache.duckdb` sat next to the source.
- **One-time migration, copy only.** On first start the app copies any legacy
  in-repo user state (and the shipped curated inputs) into the user data dir,
  never moving, never deleting, never overwriting; a marker makes it idempotent
  ([`quant/data/user_data.py`](quant/data/user_data.py)). Settings shows where the
  data lives and the last backup time.
- **Update safety.** `quant upgrade` backs up, brings legacy state forward, and
  then pulls, so an update can no longer delete or fork the data.
- **Settings autosave.** Risk profile, operational cash, and the savings-plan day
  persist the moment they change (an `on_change` callback), so leaving the page no
  longer loses a value; the "Save account" button is gone
  ([`quant/portfolio/account.py`](quant/portfolio/account.py)).
- **Visible, specific write failures.** A failed table save names the cause
  ("the daily check or another tab is writing") and never reports success; an
  unsaved table is marked "Not saved yet".
- **Automatic backups.** A lightweight archive of the user files is written before
  every confirmed table save and before every update, pruned to five
  ([`quant/engine/backup.py`](quant/engine/backup.py)).
- **Recovery.** When the table file is empty but the database still holds a
  snapshot, Update holdings offers "Restore last saved holdings" to rebuild the
  five columns from `holdings_meta` + the latest EUR price, then the normal
  Review and Confirm ([`quant/engine/recovery.py`](quant/engine/recovery.py)).

### Data recovered from git history

The last committed copies are `git show 0097715:data/portfolio.csv` (EUNL.DE,
SXRV.DE, AMZN, 5J50.DE) and `:data/account.yaml` (EUR, balanced); they match the
current working tree, so nothing was lost in this checkout.

### Tests

- New `tests/test_v10_8_1_user_data.py` (path contract, migration idempotence and
  never-overwrite, simulated update) and `tests/test_v10_8_1_persistence.py`
  (autosave, restart, recovery, backup pruning, specific failure messages).
- Full suite **845 passed**; ruff clean on changed files; the stub auditor passes.

## [10.8.0] - 2026-10-07

"Privacy, one source of truth, and honest install."

### Fixed

- Privacy: user state (`portfolio.csv`, `account.yaml`, `tiers.csv`,
  `backups/`) is untracked; neutral examples ship in `data/examples/`; a
  pre-commit/CI guard blocks re-adding it. The public briefing workflow and its
  README link are removed.
- Install: `selectolax` is bounded (`<1.0`), the real Streamlit minimum is
  declared (`>=1.49`), and the optional text-fetch step degrades visibly.
- One position source (`quant/engine/positions.py`) and one EUR price helper
  (`price_in_eur`) replace the three disagreeing value paths.
- One tier vocabulary: the drift threshold and minimum days are keyed by the
  current tiers; a cooldown starts from the last recorded trade, not a first-run
  baseline.
- One ledger: `quant/engine/ledger.py` writes `flows` and `trades` in one
  transaction and computes the FIFO realized gain for a sell.
- Honest rates and dates: one cash APY source, the cash figure carries its saved
  date, and the savings-plan countdown uses the next trading day.
- The tax page labels its figure a rough estimate, notes the missing partial
  exemption, and keeps one loss-harvesting card.
- A failed computation shows a plain failure state, never an empty success.
- The Overview reads the live positions, so it agrees with My holdings.
- My holdings takes the broker's own total and warns when the entered positions
  do not add up to it (the 1,075.94 vs 852.23 class of error).

### Changed

- Overview is trimmed: the "Where your money is" donut and the savings-plan
  block are deleted (the split lives once on My holdings; the plan lives once on
  the Monthly decision page). The Account block (cash, risk profile, savings
  day) moves to Settings. My holdings has one Save.
- One transaction form: the Tax page's record-trade form is deleted; it links to
  the single form on My holdings.
- One instrument label formatter: every "Human name (TICKER)" label goes through
  `label_for`; the manual duplicates in the candidate cards and the monthly legs
  are removed.

### Added

- One unified decision list (`quant/engine/decisions.py`): every decision is
  grouped into "Needs your input", "Recommended", and "Optional". The Overview
  renders this one list; the "Not this week" notes fold into Optional.
- The daily value chart is independent of reviews: `quant/engine/value_series.py`
  builds the invested-value series from append-only position snapshots
  (`position_snapshots`), recorded flows, and daily closes in EUR. Every sync
  appends a snapshot; a later re-sync is a neutral correction from its date
  forward and never rewrites past points. The chart works on a database with
  zero reviews.
- Light and night themes (`.streamlit/config.toml`) and one palette module
  (`quant/ui/palette.py`); a test fails on a hex literal outside it. Tables
  scroll instead of clipping at 1280px and the layout collapses at 390px.
- Settings installs the daily timer and sets up Telegram in the app (an inline
  token + chat-id form), not only on the command line.
- `install.sh` / `install.bat` and `start.sh` / `start.bat`; `quant refresh`
  (with a hidden `update` alias) and `quant upgrade`.
- The README is rewritten to 77 lines with no private paths.

## [10.7.6] - 2026-10-06

"Buffett Filter, Tax Accounting, and Remove the Noise." This version adds two
practical features and removes infrastructure that served no purpose for a
local-first personal tool. The Buffett filter scores a stock on the fundamental
quality Warren Buffett looks for; the tax ledger tracks realized gains and
dividends against the German Sparerpauschbetrag. The PyPI publishing and
git-cliff release workflows are deleted: the tool is installed with
`pip install -e .`, and its data never leaves the machine. All v10.7.0 hard
constraints remain: no emojis, broker is truth, plain English via
`quant/ui/copy.py`, argparse-and-print CLI, golden files unmoved, suite green
after each phase.

### Added - Buffett filter (Part 1)

- `quant/analytics/buffett.py`: `buffett_filter` scores a stock on five
  criteria (P/E below 25, ROE above 15 percent, ROIC above 10 percent,
  debt-to-equity below 1.0, stable three-year earnings) and estimates an
  economic moat (wide, narrow, or none). Pure; never raises on missing data.
- `quant/portfolio/alpha.py`: `score_alpha_asset` attaches the Buffett result
  as additive metadata. It never changes the structural or tactical grade, so
  the golden backtest is unmoved.
- Find investments: a "Buffett candidates" section between the long-term and
  active sections. My holdings: a Buffett score column and a per-holding
  quality line. The allocator appends a Buffett note to the long-term leg
  reason when the holding passes.
- `tests/test_buffett.py`: direction, thresholds, earnings stability, moat,
  the additive integration, and the allocator note.

### Added - Tax accounting (Part 2)

- `trades` table in `quant/data/database.py`: a tax ledger separate from
  `trade_log` (which is TCA). One row per buy, sell, or dividend, with the
  realized PnL for sells. `trade_log` is never renamed, so TCA and the weekly
  trade guardrail keep working.
- `quant/portfolio/tax_accounting.py`: `calculate_yearly_tax_summary` (realized
  gains, dividends, Sparerpauschbetrag usage, taxable income, estimated tax at
  26.375 percent), `suggest_tax_loss_harvesting`, `record_trade`, and the
  realized-gains/losses helpers.
- `quant/portfolio/tax_optimizer.py`: the realized-gains and realized-losses
  placeholders now read the trades ledger; there is one tax engine, not two.
- Tax summary page (`quant/pages/tax.py` plus `page_tax` in
  `quant/ui/render.py`): the yearly summary, the harvesting suggestions, a
  record-trade form, and a CSV export. Added to the navigation.
- The quick-events form on My holdings mirrors each event into the tax ledger.
- `tests/test_tax_accounting.py`: the allowance math, the married allowance,
  the harvesting gate, the ledger write/read, and the TaxOptimizer wiring.

### Removed - Unused infrastructure (Part 3)

- `.github/workflows/publish.yml` and `.github/workflows/release.yml` deleted.
  The project is a local-first personal tool; it is not published to PyPI.
- `cliff.toml` deleted (the git-cliff config was used only by the release
  workflow).
- `tests/test_publish.py` is kept: it tests the Published Briefing renderer,
  not PyPI.

### Fixed

- `quant/data/sec_edgar.py`: use the selectolax lexbor backend. selectolax 1.0
  removed the Modest backend (`selectolax.parser` now raises ImportError), which
  broke test collection in CI. The lexbor parser exists in both 0.4.x and 1.0+.
- `tests/test_async.py`: a regression test asserts sec_edgar imports the lexbor
  parser.

### Documentation

- `docs/conversation.md`: Buffett filter and tax accounting sections.
- `README.md`: a "What's new in 10.7.6" block and a tax accounting section.
- `docs/migration_v10.7.6.md`: the migration note.
- `CONTEXT.md`: v10.7.6 domain additions and rulings.

### Version

- Bumped to **10.7.6** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.7.5] - 2026-10-02

"Stub and Silent-Fallback Detection Grid." The suite is large and green, which
creates a new risk: an implementation could contain STUBS (functions that return
canned values), SILENT FALLBACKS (except-paths that swallow failures and return
defaults without marking them), MOCK LEAKAGE (tests that mock the logic they
claim to test), and VACUOUS CONSTRAINTS (config values that make rules
meaningless). None of these fail the current suite. This version builds a
detection grid that makes stubs impossible to ship. All v10.7.0 hard constraints
remain: no emojis, broker is truth, plain English via `quant/ui/copy.py`,
argparse-and-print CLI, golden files unmoved, suite green after each phase.

### Added - Static stub auditor (Part 1)

- `scripts/audit_stubs.py`: an AST auditor over `quant/` (excluding tests) with
  ten finding kinds (pass_body, not_implemented, todo_marker, bare_except,
  constant_return, trivial_complexity, test_branch, vacuous_constraint,
  canary_number, undeclared_fallback). It exits nonzero on any blocking finding.
- `scripts/audit_allowlist.toml`: the Tier S module list, the Tier C shape
  patterns, and per-line exceptions with a reason and owner.
- `tests/test_audit_stubs.py`: runs the auditor in-process and enforces the Tier
  W ratchet against `tests/warn_baseline.txt`. Wired into CI.

### Added - Sensitivity grid (Part 2)

- `tests/test_stub_grid.py`: for every pure math and scoring function, assert the
  output responds to its inputs in the documented direction, plus monotonicity
  where the domain defines it. A stub that returns constants fails.

### Added - Fallback registry (Part 3)

- `quant/engine/fallback_registry.py`: the declared fallback registry. Every Tier
  S except-path that returns a default is listed with its failure mode, default,
  marker, and test id.
- `tests/test_fallback_registry.py`: iterates the registry so a new entry without
  a triggering test fails CI; asserts each default; proves the optimizer fallback
  marker and the weekly-report line; and proves cache correctness (cold equals
  warm).
- The optimizer equal-weight fallback now sets a marker and the weekly report
  says "optimizer fallback: equal weight" when it happened.

### Added - Mutation core (Part 4)

- `mutmut` added as a dev dependency, configured to mutate only the math core.
- `scripts/mutation_report.py` prints the score and survivors; the CI threshold
  is 90 percent.
- `tests/mutation_survivors_allowlist.txt` and `tests/test_mutation_allowlist.py`
  enforce that the survivor allowlist may only shrink.

### Added - Mock-boundary audit (Part 5)

- `tests/test_mock_boundary.py`: scans test sources for patches of the decision
  core and fails on any; also runs the real advice pipeline, allocator, and flows
  math unmocked.

### Added - Variance and vacuity (Part 6)

- `tests/test_variance_grid.py`: the scoring pipeline differentiates 50 assets
  (span >= 30 points, no value over 20 percent); advice yields a spread of kinds;
  the optimizer binds a constraint; alerts fire and stay silent appropriately.

### Rulings

- R11 (fallback scope): a tiered registry with a ratchet. Tier S (blocking,
  register and test), Tier C (pattern allowlist, non-blocking), Tier W (warn plus
  ratchet). Recorded in `CONTEXT.md`.

### Documentation

- `docs/stub_policy.md`: the legitimate-fallback-vs-stub policy for contributors.

### Version

- Bumped to **10.7.5** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.7.4] - 2026-10-02

"Classification and Decision Test Grid." Versions 10.7.0 through 10.7.3
delivered the conversational redesign, the engine, the advice pipeline with
sizing laws, real-world hardening, and the UI truth pass. Live usage showed that
while individual modules behaved correctly in unit tests, there was no coherent
grid verifying the END-TO-END correctness of the core decision flow. This
version builds that grid: every invariant has at least one test, and the tests
assert BEHAVIOR, not implementation. All v10.7.0 hard constraints remain: no
emojis, broker is truth, plain English via `quant/ui/copy.py`, argparse-and-print
CLI, golden files unmoved, suite green after each phase.

### Added - Classification grid (Part 1)

- `tests/test_classification_grid.py`: the FORTRESS matrix (drift x regime x
  cooldown), the six ALPHA sizing laws, the SPECULATIVE advisories, and the tier
  transitions. Each row asserts the ADVICE SET, not a single action.
- R2: a FORTRESS holding far OVER target now gets a `change_savings_plan` note
  ("Consider lowering or pausing the savings-plan leg ..."), never a sell.
- R3: an ALPHA holding under target with MEDIUM conviction emits an explicit
  `keep` plus a rejected note; silence is forbidden for a considered action.
- R4: the untouchable law now applies to ACTIVE buys (no buy below 100 EUR);
  savings-plan legs (fee 0) remain exempt.
- R5: SPECULATIVE take-profit (+100 percent) and 2 percent cap-violation
  advisories are notes, never forced sells.
- R9: in a bear regime, HIGH-conviction ALPHA buys are suppressed; the pipeline
  emits one `to_cash` advice plus one rejected note per suppressed buy.

### Added - Advice grid (Part 2)

- `tests/test_advice_grid.py`: the fee hurdle (`expected_alpha_bps * amount >=
  fee`), conviction vs action, the allocator math (36 fixtures), and Modified
  Dietz correctness.
- R1: the sizing laws are the contract; the spec's illustrative numbers are
  corrected (500 EUR at +6.9 percent yields a 30 EUR sell; a 45 EUR buy rounds
  to 40).
- R10: the long base goes to the SINGLE largest-gap FORTRESS holding (ties break
  alphabetically); the split sums to the budget exactly; every leg's reason
  states the actual gap in percentage points; the bets pool is carved out of the
  active pool.

### Added - Freedom grid (Part 3)

- `tests/test_freedom_grid.py`: cooldown respect, emergency liquidity rights,
  monthly decision rights, the sync reminder, and alert dismissal.
- R6: at equal liquidity, losers (negative broker PnL) sort before winners in the
  emergency sell order.
- R7: the 35-day sync reminder appears at most once per 7 days, never on the same
  day as a successful sync, and lists pending positions by name.
- R8: a dismissed alert does not reopen unless the underlying condition re-arms
  (reads false at least once, then true again).
- A system-wide lockdown pauses non-emergency sells but never blocks emergency
  liquidity.

### Added - Consistency grid (Part 4)

- `tests/test_consistency_grid.py`: `TARGET_WEIGHTS_INVESTED` is the sole target
  map (advice and allocator fall back to it), `tiers.csv` is the sole tier
  source, and `revalue_holdings` is the sole estimated-value source.

### Added - Adversarial grid (Part 5)

- `tests/test_adversarial_grid.py`: empty and degenerate portfolios, adversarial
  data, race/timing, and notification correctness.
- `load_portfolio` raises `DataError` on a negative position value and
  deduplicates rows by symbol; `portfolio_issues` reports duplicates and
  negatives; `valuation.unpriceable_symbols` reports holdings with no price; the
  doctor renders all three.

### Added - Property-based tests (Part 6)

- `tests/test_properties.py` (Hypothesis, 200 examples per property): advice
  kinds are a subset of the allowed kinds per tier; the allocator conserves the
  budget; the sizing law is monotone across the 100 EUR threshold; Modified Dietz
  is bounded by the best/worst flow interpretations; a buy is independent of the
  symbol's cooldown.
- `hypothesis` added to the test-only dependencies.

### Added - Regression grid (Part 7)

- `tests/test_regression_grid.py`: ten `[regression]`-tagged tests, one per known
  bug from v10.7.0 through v10.7.3.

### Added - Fixtures (Part 8)

- `tests/fixtures/live_portfolio.py`: `live_shaped()`, `synthetic_portfolio(n)`,
  `degenerate_cases()`, `adversarial()`, and scenario builders. No grid test
  hardcodes magic numbers inline.

### Version

- Bumped to **10.7.4** (`quant/__init__.py`, `pyproject.toml`); the stale
  `bumpversion.current_version` is corrected.

---

## [10.7.3] - 2026-10-02

"UI Truth Pass: Every Number Named, Every Button With a Job." Live usage and a
screenshot review found surfaces that still violated the project's own rules:
old copy strings survived, raw internal keys leaked, company names were missing
in half the UI, two screens gave contradictory advice because they used
different target maps, values did not move when the user recorded a purchase,
and several buttons and cards did nothing. This version makes every visible
element truthful, named, and purposeful. All v10.7.0 hard constraints remain: no
emojis, broker is truth, plain English via `quant/ui/copy.py`, argparse-and-print
CLI, golden files unmoved, suite green after each phase.

### Fixed - Copy truth pass (Part 1)

- Overview header "Review prepared ..." becomes "Report as of ...".
- The market line becomes "Market is rising, high confidence. This affects only
  the Active part; the Long-term part is untouched." and lives only inside the
  Market expander.
- The broker-values caption now says estimates are shown between syncs.
- Settings "Broker registry" becomes "Broker reference".
- Monthly leg lines carry no raw keys: "140 EUR to Global Aero & Defense
  (5J50.DE), Long-term (never sell), via savings plan. Fee 0 EUR." and the cash
  leg "60 EUR to operational cash at 2.5 percent per year." with no fee suffix.
- One "My holdings" heading; the editable broker table moves into a "Broker
  statement (editable)" expander after the verdicts table.
- A scores caption under the verdicts table; position expanders use company
  names; the "Not this week" empty state no longer repeats the first phrase.
- Account buttons: "Save and run review" and "Save only", each with a helper.
- "If you need cash now" shows a hint at zero; big plaques show whole EUR.

### Added - Names everywhere (Part 2)

- `quant/data/names.py`: `display_name(symbol)` (registry -> cached yfinance
  probe -> symbol) and `probe_and_store`. Applied to every user-facing surface.
- Funnel survivors not in the registry get names probed and stored during the
  daily run, so candidate cards never render "MU (MU)".
- Candidate cards gain a "View analysis" expander; Find investments gains the
  funnel transparency line and a "Near misses" expander.

### Added - One value source (Part 3)

- The Overview Invested plaque, the holdings Value column, and the per-asset
  expanders read the revalued estimate (shares times latest close) when
  `holdings_meta` is newer than the CSV, labeled "estimated, as of <date>". The
  broker statement keeps the CSV numbers, labeled with the last sync date.
- Average entry price per share is estimated and live (invested / shares).
- `enter_actuals` ADDS to the existing estimated position, so a recorded buy
  moves the visible balance; a buy for an unheld symbol creates an estimated
  position with a pending-sync marker. The sync reminder mentions pending
  positions.

### Fixed - Advice truth and one target source (Parts 4, 5)

- The holdings Verdict column renders ONLY from `build_advice` kinds; the legacy
  status mapping is removed from the render path. A FORTRESS row can only show
  "Keep, do nothing" or the savings-plan top-up sentence.
- The Overview steps include `change_savings_plan` and `buy` advice, so the
  Overview names the same asset as `quant run` for the same reason.
- The Overview Savings plan block shows the standing budget and a "Set this
  month's budget" button; Block A gains the income line.
- `TARGET_WEIGHTS_INVESTED` in `quant/config.py` is the ONE per-symbol
  invested-pool target map (overridable by an optional `target_pct` column in
  `data/tiers.csv`). `build_advice`, the allocator, the split reason lines, and
  the drift computations all read it; the equal-split logic is removed. The
  allocator and the advice now name the same top-up symbol.

### Fixed - Monthly decision (Part 6)

- Pre-approval actuals are ad-hoc buys with the honest wording; the
  reconciliation deviation line never appears for them.
- After approval, the actuals form prefills the plan legs and offers an "Add
  another symbol" row with type-ahead autocomplete (registry + universe); the
  same autocomplete replaces the quick-events selectbox.
- "Change split" opens inline editable number inputs with a live weights line.
- "New ideas this month" candidate lines match the Find investments cards.
- After Approve, the impact line is shown and the status updates immediately.

### Changed - Overview chart and layout (Part 7)

- Default Value view; full width; fixed 320 px; portfolio line only, no fill;
  dotted baseline at period start; axis not from zero.
- The benchmark checkbox adds exactly one line; Growth is an explicit opt-in and
  per-asset growth lines are removed from the main chart.
- Legend entries use company names; the Market expander moves below the Savings
  plan block.

### Documentation (Part 8)

- `docs/first_week.md` and README: Trade Republic does not export a portfolio
  CSV; document the manual four-field entry with a worked example and the
  "about 5 minutes once per month" note.
- New "Where each number comes from" section, linked from an Overview caption.
- `docs/conversation.md`: the monthly allocator example with the single target
  map, documenting the EUNL-vs-5J50 contradiction as resolved.

### Tests (Part 9)

- New `tests/test_v10_7_3_copy.py`, `test_v10_7_3_names.py`,
  `test_v10_7_3_value.py`, `test_v10_7_3_advice.py`, `test_v10_7_3_monthly.py`:
  forbidden old strings, required new strings, names everywhere, the FORTRESS
  verdict law, the allocator-advice agreement, value movement, the autocomplete,
  the funnel line, and pre-approval actuals.

### Version

- Bumped to **10.7.3** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.7.2] - 2026-10-01

"Real-World Hardening: Locks, News Pillar, Backup, First Week." Four real-world
weaknesses found in the project's own logs, fixed without new features. All
v10.7.0 hard constraints remain: no emojis, broker is truth, local-first privacy,
plain English via `quant/ui/copy.py`, argparse-and-print CLI, golden files
unmoved, suite green after each phase.

### Added - Stale-lock recovery and busy-database grace (Part 1)

- **`quant/engine/lock.py`**: one shared runner lock with ownership and takeover.
  The lock file carries `pid`, `started_at` (ISO), and `command`. A dead pid is
  taken over immediately (exact doctor phrase "runner lock: taken over from stale
  process (pid N, age M min)"); a live pid below `STALE_LOCK_MINUTES` (90) is
  respected with a retry budget (5 attempts over about 60 seconds) then a
  graceful abort; a live pid above `HARD_LOCK_MINUTES` (240) is taken over with a
  warning. `PermissionError` from the liveness probe counts as alive.
- **`quant/data/database.py`**: `write_connection()`, a short-lived read-write
  connection that closes in `finally` and retries up to 5 attempts with backoff
  totaling about 60 seconds on DuckDB lock/IO errors.
- **Graceful failure**: a daily job that cannot acquire the database writes a
  `last_failed_run` marker with the plain reason, exits nonzero quietly, and lets
  the morning slot retry. The exact string lives in `copy.DB_BUSY_RETRY`.
- **Wiring**: `quant daily`, `quant run`, `quant update`, and the UI runner all
  respect the one lock; the UI's spawned subprocess inherits it via
  `QUANT_LOCK_HELD`. `quant doctor` shows the runner-lock line and the last
  failed run with reason and time.

### Added - News pillar: diagnose, then demote honestly (Part 2)

- **`quant/engine/news_pillar.py`**: a read-only diagnostic (per holding symbol:
  news count in 30 days, count of texts at least 50 characters, count scored by
  the model, count defaulted, the dominant default reason) that never loads
  torch. New `quant news-doctor` command (and a condensed line in `quant
  doctor`); `--enable` forces the pillar active.
- **`news_pillar` status** (`active` | `absent`), recomputed on the Friday run:
  absent when zero model-scored items in the last 30 days. When absent, the
  scorer path never imports torch/transformers (the performance win), tactical
  scoring is unchanged, and the Overview market expander and the briefing
  methodology show the exact line "News pillar: no data for your assets.
  Tactical score uses market regime and price momentum only."

### Added - Backup: one command, honest hygiene (Part 3)

- **`quant/engine/backup.py`** and `quant backup [--dir PATH]
  [--include-secrets]`: acquires the runner lock, archives with stdlib tar.gz
  (`data/portfolio.csv`, `data/tiers.csv`, the DuckDB file plus its `.wal`
  sibling, `data/account.yaml`; `data/notify.toml` only with `--include-secrets`
  plus a warning), writes `data/backups/quant-backup-YYYYMMDD-HHMM.tar.gz`, and
  prunes to the 5 most recent. Prints the path, size, member list, and the
  restore instruction.
- **`last_backup_at`** is persisted; `quant doctor` and the Settings Automation
  block show "Last backup: <date>", or the gentle line at most once a week.
- **`docs/backup.md`**: archive contents, restore procedure, and the monthly
  cloud-copy recommendation.

### Added - First-week experience (Part 4)

- **`quant/engine/setup.py`** and `quant setup` (interactive) / `quant setup
  --check` (non-interactive): six idempotent steps (market data, tiers, schedule,
  notifications, backup, first-week checklist), each showing its current status
  first and offering a skip.
- **`docs/first_week.md`**: the plain-English checklist, identical to the text
  the setup command prints. The README quick start is now "Run `quant setup`
  once, then live your life."

### Fixed - Critical bug fixes (Part 5)

- **FORTRESS sell violation.** `quant run` advised selling a FORTRESS holding
  because the audit's `Tier` column comes from the legacy `classify_asset`
  (CORE/SATELLITE/ACTIVE/SECTOR), not `tiers.csv`. `build_advice` now resolves
  the tier from the `tiers` source of truth first (the holding's tier is only a
  fallback), and `build_actions` loads the `tiers.csv` map and passes it. A
  FORTRESS sell can no longer be expressed by any consumer. Regression test
  `test_fortress_never_sells_real_scenario`.
- **Holdings meta not synced.** `quant run` read `data/portfolio.csv` but never
  populated `holdings_meta`, so the valuation pipeline had no shares. The run
  pipeline now seeds `holdings_meta` from the broker CSV (first-time only, so an
  existing row keeps its `sync_date` and the 35-day reminder still fires).
  `quant doctor` shows the last broker sync date. Regression test
  `test_holdings_meta_sync_on_run`.

### Documentation

- README gains an Environment section (the venv, when to create a fresh one, and
  running without an active environment), a Notifications section, and a Backup
  section. `mkdocs.yml` nav gains `first_week.md` and `backup.md`.

### Version

- Bumped to **10.7.2** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.7.1] - 2026-10-01

"Finish the Redesign: One Advice Pipeline, Two Complete Pages, Proof Under
Load." Completes the v10.7.0 redesign so the old advice path can no longer
contradict it.

### Added - One advice pipeline (Part 1)

- **`quant/engine/advice.py`**: `build_advice(holdings, tiers, scores, regime,
  cooldowns, open_alerts, plans, as_of)` returns `(advice, rejected)`. Every
  sell and buy routes through `quant/engine/sizing.py`, so a FORTRESS sell
  cannot be expressed. Generation order: open alerts first (alert sells ignore
  cooldowns), FORTRESS never sells, ALPHA drift sells only when every law
  passes, buys need HIGH conviction, SPECULATIVE is stop-loss only, and a
  bear-regime cash line. Considered-but-suppressed advice becomes a
  `RejectedNote`.
- **Consumers rewired**: `quant/reporting/actions.py` is a thin adapter over
  `build_advice`; the briefing Actions table is `Name | Action | Amount EUR |
  Reason` from Advice only; the Holdings table renders `copy.tier_word` and
  plain verdicts; the web briefing and the `quant run` printout use the
  dictionary words; the Overview "Not this week" block renders the pipeline's
  rejected notes. Legacy tier labels are gone from every surface.

### Added - My holdings, full redesign (Part 2)

- The page follows the exact Section 10.2 block order: add-holding input; the
  holdings table (`Name | Value | Profit | Structure | Tactics | Verdict`, no
  per-share columns, B7); one expander per holding with a normalized per-asset
  chart (1M/3M/1Y/Max, dotted baseline, non-zero axis, no fill) and the
  per-share/shares/tier/why lines; "How your money is split"; "If you need cash
  now"; "Losses you can use to lower tax"; the quick-events form; and the
  Account block with the savings-plan execution day.

### Added - Find investments + monthly wiring (Part 3)

- Three grouped candidate sections (long-term / active / small bets) with plain
  reasons and limit-usage lines, company names first. The same candidate list
  feeds the Monthly decision "New ideas this month" section.

### Added - Proof under load (Part 4)

- `tests/test_v10_7_1_phase_a.py` (6) and `tests/test_v10_7_1_phase_d.py` (7):
  the historical failures, a 100-asset daily run under 60 seconds, the monthly
  end-to-end ritual, catch-up honesty, the app-open fallback, the advice record,
  and the extended forbidden-token copy test.

### Version

- Bumped to **10.7.1** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.7.0] - 2026-10-01 (in progress)

"The System That Talks Sense" — a root redesign of how the system converses
with its user. This entry tracks the phased implementation; the suite stays
green and the golden backtest stays unmoved after each phase.

### Phase 1 — Money model, config, and naming dictionary

- **Three money pools** ([`quant/config.py`](quant/config.py)): Invested (the
  only pool that is scored, weighted, charted, and advised), Savings-plan
  budget (a flow, not a balance), and Operational cash (daily-life money, never
  an investment buffer). Documented in [`CONTEXT.md`](CONTEXT.md).
- **Cash floor removed**: the old `cash floor 10%` constraint is gone from
  config and all risk-profile displays. `RISK_PROFILES` is now a 3-tuple
  `(long_term_min, active_max, max_position)` of the INVESTED pool, with plain
  one-sentence descriptions (`RISK_PROFILE_DESCRIPTIONS`).
- **Invested-only bucket limits**: `LONG_TERM_MIN` (0.40), `ACTIVE_MAX` (0.50),
  `BETS_MAX` (0.02). The optimizer's cash (safety) constraint is removed; the
  remaining bucket constraints are renamed to the invested-only meaning.
- **New config constants**: `MONTHLY_LONG_TERM_SHARE` (0.70), alert thresholds,
  scheduler slots, and the Section 6 sizing laws.
- **Naming dictionary** ([`quant/ui/copy.py`](quant/ui/copy.py)): tier words
  ("Long-term (never sell)", "Active (may sell)", "Small bets (high risk)"),
  section titles, statuses as verbs ("OK, do nothing", "Sell part",
  "Cooldown until {date} (do nothing)"), column headers ("Value (EUR)",
  "Profit (EUR)", "Entry price per share"), and the `FORBIDDEN_TOKENS` list.
- **Invested-only donut**: the Overview distribution no longer includes cash;
  it is labeled "of invested".
- **Tests**: new [`tests/test_v10_7_0_phase1.py`](tests/test_v10_7_0_phase1.py)
  (9 tests). Full suite 408 passed; golden
  [`tests/golden/backtest_2024.json`](tests/golden/backtest_2024.json) unmoved.

### Phase 2 — Valuation, flows, performance math, retention, doctor

- **New tables** ([`quant/data/database.py`](quant/data/database.py)):
  `holdings_meta(symbol, shares, sync_date, invested_at_sync)`,
  `flows(id, date, type, amount_eur, symbol, note, created_at)`, and
  `portfolio_value_history(date, invested_eur)`.
- **New package** [`quant/engine/`](quant/engine/__init__.py):
  - [`valuation.py`](quant/engine/valuation.py): shares from the broker CSV
    sync, estimated revaluation (shares * latest close), the "estimated, as of
    <date>" label, and the 35-day sync reminder.
  - [`flows.py`](quant/engine/flows.py): buy/sell/dividend flows, Modified Dietz
    returns that exclude deposits, the Overview performance line, and Sparplan
    planned-to-actual reconciliation.
  - [`retention.py`](quant/engine/retention.py): 5-year daily-to-weekly
    downsampling (idempotent) and 90-day news-cache pruning.
  - [`daily.py`](quant/engine/daily.py): the last-daily-run marker and the
    monitoring-gap helper.
- **Doctor** ([`quant/cli/__init__.py`](quant/cli/__init__.py)): database size,
  last daily run, monitoring gap, last broker sync, scheduler status, and
  notifications status (graceful when the Phase 3 modules are absent).
- **Tests**: new [`tests/test_v10_7_0_phase2.py`](tests/test_v10_7_0_phase2.py)
  (13 tests). Full suite 421 passed; golden unmoved.

### Phase 3 — Engine, notifications, alerts, sizing laws

- **Sizing laws** ([`quant/engine/sizing.py`](quant/engine/sizing.py)): the six
  Section 6 rules. FORTRESS never sells; sell = min(drift, value - 1 EUR) rounded
  down to 5 EUR, suppressed below 25 EUR; positions below 100 EUR are untouchable;
  cooldown blocks sells only; buys round to 10 EUR; active buys need HIGH
  conviction. The 143.53 EUR historical failure produces no sell.
- **Alerts** ([`quant/engine/alerts.py`](quant/engine/alerts.py)): the five
  level-triggered conditions (structural break, tactical collapse, position
  crash, regime flip, speculative stop-loss), the `alerts` table, resolve, and
  the 30-day self-scoring honesty ledger.
- **Notifications** ([`quant/engine/notify.py`](quant/engine/notify.py)):
  Telegram via the standard library, email via the existing SMTP config, the
  exact alert phrasing template, and a status line. Failed sends never crash the
  job; the token is never logged.
- **Scheduler** ([`quant/engine/scheduler.py`](quant/engine/scheduler.py)):
  systemd user timer/service generation (slots 18:45 and 07:45, Persistent=true,
  loginctl enable-linger), install/uninstall/status.
- **Daily job** ([`quant/engine/daily.py`](quant/engine/daily.py)): weekend skip,
  catch-up gap line, revaluation, alert evaluation, retention, artifact, and
  notification dispatch; the 07:45 morning slot; the app-open staleness fallback
  in [`quant/dashboard.py`](quant/dashboard.py).
- **CLI**: `quant schedule` (`--off`, `--status`), `quant notify-setup`,
  `quant daily`, and `quant ack <id> --status done|declined --reason ...`.
- **UI**: a red open-actions banner on Overview; `quant run` prints an ALERTS
  section first; the briefing starts with an Alerts section.
- **Tests**: new [`tests/test_v10_7_0_phase3.py`](tests/test_v10_7_0_phase3.py)
  (23 tests). Full suite 444 passed; golden unmoved.

### Phase 4 — Monthly decision, allocator, actuals

- **Allocator** ([`quant/engine/allocator.py`](quant/engine/allocator.py)): the
  long base is 70 percent of the budget, distributed across FORTRESS holdings by
  target gap (largest first); the active pool goes to cash in a bear regime or
  without HIGH conviction; bets are gated by the 2 percent cap; all EUR rounded
  to 5. Cash is always shown when it receives anything.
- **Plan storage** ([`quant/engine/plans.py`](quant/engine/plans.py)): the
  `monthly_plans` table, save/load, the pending-sync marker, and
  `enter_actuals` (replaces auto-flows, updates holdings_meta shares, returns
  reconciliation rows).
- **Monthly decision page** ([`quant/pages/monthly.py`](quant/pages/monthly.py),
  [`quant/ui/render.py`](quant/ui/render.py)): the exact Section 8.1 copy, the
  budget input prefilled from last month, the split with reasons and fees, the
  Approve / Change split buttons, and the actuals form. Added to the nav order
  (Overview, Monthly decision, My holdings, Find investments, Settings).
- **Quarterly gate removed**: the weekly report's Fortress copy now says the
  monthly decision adjusts savings-plan amounts.
- **Tests**: new [`tests/test_v10_7_0_phase4.py`](tests/test_v10_7_0_phase4.py)
  (9 tests). Full suite 453 passed; golden unmoved.

### Phase 5 — UI redesign, steps generator, charts, briefing

- **Steps generator** ([`quant/engine/steps.py`](quant/engine/steps.py)): the
  five allowed sources (open alerts, unapproved decision after the 25th,
  approved plan not executed, actuals missing 7+ days, a FORTRESS gap over 10
  points) and the "Not this week" rejected-actions block.
- **Overview** ([`quant/ui/render.py`](quant/ui/render.py)): renamed to
  Overview; blocks A-C added (Your money plaques, Your steps this week with the
  Not this week block, Savings plan). The distribution donut is invested-only.
- **Page titles** ([`quant/ui/copy.py`](quant/ui/copy.py)): Overview, Monthly
  decision, My holdings, Find investments, Settings.
- **Charts** (B8): the value chart has no area fill and an axis that never
  starts at zero (padded visible range), with the dotted baseline at period
  start.
- **Settings**: report history deduped to one entry per trading day (B6) and a
  new Automation block (scheduler, notifications, database size, advice record,
  last broker sync).
- **Briefing** ([`quant/reporting/briefing.py`](quant/reporting/briefing.py)):
  order is Alerts, Your steps this week, Your money, then the existing sections.
- **Forbidden-token copy test**: renders all five pages and the briefing and
  fails on any old vocabulary or emoji.
- **Tests**: new [`tests/test_v10_7_0_phase5.py`](tests/test_v10_7_0_phase5.py)
  (13 tests). Full suite 466 passed; golden unmoved.

### Phase 6 — Docs, version, final verification

- **Docs**: new [`docs/conversation.md`](docs/conversation.md) (the four
  channels), [`docs/launch.md`](docs/launch.md) (systemd + cron fallback), and
  [`docs/migration_v10.7.0.md`](docs/migration_v10.7.0.md) (cash-floor removal,
  deduped history). [`docs/performance.md`](docs/performance.md) documents
  Modified Dietz. [`README.md`](README.md) quick start updated ("install once:
  quant schedule, quant notify-setup; live your life; once a month: Monthly
  decision"). [`CONTEXT.md`](CONTEXT.md) gains the alert kinds and sizing laws.
- **Version**: bumped to **10.7.0** ([`quant/__init__.py`](quant/__init__.py),
  [`pyproject.toml`](pyproject.toml)).
- **Verification**: full suite 466 passed; golden
  [`tests/golden/backtest_2024.json`](tests/golden/backtest_2024.json) unmoved;
  `mkdocs build --strict` clean; ruff findings unchanged from the pre-existing
  baseline (one conventional `copy as C` in the new test).

### Known follow-ups (tracked, not blocking)

- The My holdings and Find investments pages are renamed but their full
  redesigns (split lines with rules, the two expanders, the three grouped
  candidate sections) remain.
- Bug fixes B1-B4 and B7 (tier-routed advice, impossible sell sizes in the
  advice engine, cooldown-blocks-buys, stale tier labels, entry-price expander)
  remain.

---

## [10.6.5] - 2026-10-01

Final optimization and polish. No new features; behavior is preserved.

### Added - Performance

- **`quant/data/database.py`**: `batch_query_portfolio_data` (one query for many
  symbols) and `load_prices_lazy` (chunked streaming).
- **`quant/analytics/scoring.py`**: `batch_score_assets_optimized` (single query
  then parallel scoring) and `score_asset_with_fallbacks` (graceful degradation
  with a `data_quality` marker).
- **`quant/analytics/cache.py`**: `disk_cache` (JSON result cache with a max
  age), `clear_cache`, and `get_cache_stats`.

### Added - Reliability and code quality

- **`quant/errors.py`**: a standardized exception hierarchy (`QuantError` and
  subclasses). Existing functions keep their current contracts.
- **`quant/utils/retry.py`**: `retry_with_backoff` for transient external
  failures.
- **`quant/portfolio/autobalance.py`** and **`quant/portfolio/risk.py`**:
  `TypedDict` result types and richer docstrings.
- **CLI**: `quant clear-cache` and `quant cache-stats`.

### Documentation

- `docs/performance.md` performance tuning guide; `docs/api.md` extended with
  the auto-balance, errors, retry, cache, and health modules.

### Tests

- New `tests/test_integration.py` (3), `tests/test_stress.py` (4), and
  `tests/test_performance.py` (7, including memory-leak and resource-cleanup
  checks). Full suite green; golden `tests/golden/backtest_2024.json` unmoved.

### Final polish

- `scripts/benchmark.py` measures batch query, batch scoring, lazy loading, and
  cache statistics; `docs/performance.md` records the measured numbers.
- `scripts/audit_type_hints.py` and `scripts/audit_docstrings.py` measure
  coverage; `scripts/final_verification.py` runs the full verification set.
- Type hints and docstrings completed for the modules central to the three-tier
  work (autobalance, risk, alpha, speculative, signal_cache, scoring, database,
  portfolio, ui/render). The remaining pre-existing gaps across older modules
  are tracked as a follow-up (the audit scripts make them measurable).

### Fixed

- **CI coverage gate**: the workflow now installs the `dashboard` extra
  (streamlit) so the UI tests run. Without it, 16 tests skipped and coverage fell
  to 47 percent, below the 55 percent floor; with it, measured coverage is 59.62
  percent.
- **README**: a single "What's new" section (current release only), a clean
  project intro, and a concise "What it does" / "How to use it" section. Older
  releases link to this changelog.
- **`.coveragerc`**: corrected the stale `v10.6.22` comment to `v10.6.2`.

### Removed

- AI / code-generation tooling and non-essential docs are no longer tracked:
  `.rooignore`, `.roorules`, `rules_heavy.txt`, `rules_light.txt`, `.vscode/`,
  `plans/` (all files), `ANALYSIS_REPORT.md`, and `docs/launch.md`. They are now
  listed in `.gitignore`. Main docs (README, CHANGELOG, CONTEXT, LICENSE,
  CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, and the `docs/` site) are kept.

### Version

- Bumped to **10.6.5** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.6.4] - 2026-10-01

### Added - Auto-balance recommendation engine

- **`quant/portfolio/autobalance.py`**: `analyze_tier_allocations` (per-tier
  value, percent, limit, violation), `suggest_rebalance` (bounded, iterative
  reassignment suggestions), and `apply_rebalance_suggestions` (apply only
  approved symbols). Advisory only: it edits `data/tiers.csv`, never trades.
- **CLI**: `quant suggest-rebalance`, `quant apply-rebalance --symbols ...`
  (`--dry-run`), and `quant autobalance-wizard` (interactive review).
- **Portfolio page**: a tier-balance section with per-suggestion approval and
  an apply action.

### Added - Final polish

- **`quant/analytics/scoring.py`**: `batch_score_assets_parallel` (process pool
  for 50+ assets) and `_score_single_asset`.
- **`quant/portfolio/tier_manager.py`**: `load_tiers_safe` (never crashes on a
  missing/empty/corrupted file) and `_repair_corrupted_csv`.
- **`quant/cli/health.py`**: `run_health_check` (data freshness, tiers
  validation, tier allocations, database integrity, signal cache, data source)
  and the `quant health-check` command.

### Documentation

- `docs/migration_v10.6.2.md`: post-migration auto-balance section and the
  health-check command.

### Tests

- New `tests/test_autobalance.py` (8 tests) and `tests/test_v10_6_4.py`
  (4 tests: batch-scoring performance, safe load, corruption repair, health
  check). Full suite green; golden `tests/golden/backtest_2024.json` unmoved.

### Version

- Bumped to **10.6.4** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.6.3] - 2026-10-01

### Fixed

- **Version correction**: the three-tier release is **10.6.2**, not 10.6.22.
  Every reference in code and docs was renamed.
- **No-emoji guard**: `tests/test_no_emoji.py` now scans the whole project
  (quant, scripts, tests, docs, root markdown) and the full emoji ranges
  (pictographs, misc symbols, dingbats, variation selectors). No emoji anywhere.

### Added - Data integrity and migration

- `detect_unclassified_assets` and `auto_assign_tiers` in
  `quant/portfolio/tier_manager.py` (ETF/CASH to FORTRESS, EQUITY to ALPHA,
  else SPECULATIVE).
- `validate_tiers_csv` and `repair_tiers_csv` (dedupe, drop orphans, default
  invalid tiers to ALPHA, report allocation-cap violations).
- CLI `validate-tiers` and `repair-tiers`.
- Portfolio page: unclassified-asset alert with an auto-assign action.

### Added - Emergency liquidity

- `emergency_sell_plan` (tier-aware: ALPHA, then SPECULATIVE, then FORTRESS as
  a last resort with a capital gains tax warning; returns recommendations,
  total_available, fortress_warning, shortfall).
- `prioritize_sells_with_tax` (losers first, then winners within the 1000 EUR
  Freistellungsauftrag).
- The UI and weekly report now use the tier-aware plan.

### Added - Weekly report, cache, guardrails, UI

- Empty-portfolio weekly report with first-step guidance.
- `load_signal_cache(max_age_days=7)` invalidates a stale cache;
  `invalidate_signal_cache`.
- `check_alpha_weekly_limit` returns a dict
  `{allowed, trades_remaining, warning, override_required}`;
  `track_weekly_trades` counts this week's trades from the DuckDB `trade_log`.
- Portfolio page: trade-limit warning, per-tier empty states, and a three-step
  onboarding wizard.
- `batch_score_assets` and `cached_structural_grade` for 50+ asset portfolios.

### Added - Documentation

- `docs/migration_v10.6.2.md` migration guide.
- `examples/tiers_example.csv`.

### Tests

- New `tests/test_v10_6_3.py` (13 edge-case tests). Full suite green; golden
  `tests/golden/backtest_2024.json` unmoved.

### Version

- Bumped to **10.6.3** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.6.2] - 2026-10-01

### Added - Three-tier architecture (R-TIER-1)

- **Tier model**: the legacy 4-tier system (CORE / SATELLITE / ACTIVE / SECTOR)
  is replaced by FORTRESS / ALPHA / SPECULATIVE. Tier assignments live in a new
  user-editable `data/tiers.csv` (`symbol,tier,last_updated,notes`);
  `data/portfolio.csv` stays broker-synced and untouched. Legacy mapping:
  CORE to FORTRESS; SATELLITE / ACTIVE / SECTOR to ALPHA; default ALPHA.
- **`quant/portfolio/tier_manager.py`**: `load_tiers`, `save_tiers` (atomic),
  `get_asset_tier`, `tier_map`, `validate_tier_constraints`,
  `migrate_legacy_portfolio`.
- **`quant/portfolio/fortress.py`**: `score_fortress_asset` (structural grade
  only; tactical and NLP ignored), `fortress_signal`, `is_structural_collapse`,
  `fortress_rebalance_recommendation` (quarterly Sparplan only, never sells),
  `fortress_emergency_note`.
- **`quant/portfolio/alpha.py`**: `score_alpha_asset` (full pipeline),
  `sentiment_score_from_news`, `is_signal_day` (Friday), `alpha_trade_allowed`
  (max 2 trades per week).
- **`quant/portfolio/speculative.py`**: `score_speculative_asset` (momentum and
  volume only), `calculate_momentum`, `volume_surge`, `speculative_signal`,
  `speculative_stop_take` (stop-loss -50 percent, take-profit +100 percent),
  hard 2 percent cap.
- **`quant/analytics/scoring.py`**: `calculate_conviction` (0.3 structural +
  0.4 tactical + 0.3 NLP; HIGH > 75, MEDIUM > 60) and `deflated_sharpe_ratio`
  (Bailey and Lopez de Prado expected-max-Sharpe deflation).
- **`quant/portfolio/risk.py`**: `weekly_var_95` (5-day VaR),
  `estimate_spread_bps`, `calculate_liquidity_score`,
  `prioritize_sells` (liquidity first, losers first),
  `emergency_sell_recommendation` (tax-aware).
- **`quant/portfolio/portfolio.py`**: `classify_tier`, `load_portfolio_with_tiers`,
  `tier_audit` (routes each holding to its tier scorer). The legacy
  `classify_asset` and `enhanced_portfolio_audit` are retained unchanged.
- **`quant/reporting/actions.py`**: `build_tier_actions` (Fortress never sells;
  Alpha buys only on HIGH conviction; Speculative carries the 2 percent cap).
- **`scripts/migrate_tiers.py`**: one-shot migration from the legacy 4-tier to
  the 3-tier system.

### Added - Weekly cadence and reporting

- **`quant/portfolio/signal_cache.py`**: `is_signal_day` (Friday),
  `save_signal_cache` (atomic), `load_signal_cache`, `signals_for_today`
  (generate and cache on Friday; serve the cache Monday through Thursday).
- **`quant/reporting/weekly_report.py`**: `build_weekly_report` (Markdown +
  self-contained HTML) and `save_weekly_report` (writes under
  `outputs/reports/`). Covers the three tiers, the emergency sell order, and
  the week's signals.
- **`quant/reporting/templates/weekly_report.html`**: print CSS for
  browser print-to-PDF (R-PDF-1).
- **`quant/execution/reconciliation.py`**: `reconcile_weekly_trades` (Saturday
  step; matches Friday signals to executed trades, computes implementation
  shortfall, flags MISSED and UNPLANNED).
- **`quant/portfolio/behavioral_guardrails.py`**: `check_alpha_weekly_limit`
  and `register_alpha_trade` (max 2 Alpha trades per week).

### Added - UI and CLI

- **Three-tier dashboard** (`quant/ui/render.py`): `render_tier_dashboard`
  (Fortress / Alpha / Speculative tabs), `render_emergency_liquidity` (amount
  input -> tax-aware sell order), `render_tax_loss_alerts` (unrealized losses).
  Wired into the Portfolio page.
- **`quant weekly-report`** CLI command (`--as-of`, `--emergency`).
- **Copy** (`quant/ui/copy.py`): tier labels, help lines, emergency and
  tax-loss strings (no emoji, no decorative separators).

### Changed

- **`quant/config.py`**: added `VALID_TIERS`, `DEFAULT_TIER`,
  `LEGACY_TIER_MAPPING`, `TIER_CONSTRAINTS`, `MAX_ALPHA_TRADES_PER_WEEK`,
  conviction weights, `WEEKLY_VAR_HORIZON_DAYS`, `DSR_NUM_TRIALS`, and the
  liquidity-scoring constants.
- **`quant/paths.py`**: added `DATA_TIERS`.
- **`quant/data/bootstrap.py`**: seeds the `tiers.csv` header on first run.

### Rulings

- **R-DSR-1**: the v10.6.2 spec's deflated-Sharpe form
  (`Phi^-1(1 - p_adj/2) * se`) returns +inf for a highly significant result
  (p_adj underflows to 0). The standard expected-max-Sharpe deflation is used
  instead; it is finite and returns the raw Sharpe for a single trial.

### Tests

- New `tests/test_three_tier.py`: 21 tests across 7 categories (look-ahead bias,
  survivorship bias, mathematical soundness, data integrity, behavioral biases,
  economic realism, system robustness).
- Full suite **360 passed**; golden `tests/golden/backtest_2024.json` unmoved.
- Coverage ratchet raised 42 -> 55 (measured 57.64 percent).
- `tests/test_r8_calendar.py`: pinned "today" so the savings-plan countdown
  assertion is date-independent (it failed on the 1st of a month).

### Version

- Bumped to **10.6.2** (`quant/__init__.py`, `pyproject.toml`).

---

## [10.6.1] - 2026-09-15

### Fixed - Fresh-install (F-series)

- **F1/F3** `quant doctor` initializes the DB before counting, so registry counts
  read 0 (not -1) and `market_history` resolves instead of raising a
  CatalogException on a fresh install.
- **F2** Path resolver splits development vs production: a source checkout uses
  the repo root; an installed wheel uses `user_data_dir("quant-ai")` (never
  site-packages). `QUANT_DATA_DIR` overrides. The dashboard script path now
  resolves from the package dir.
- **F5** `themes.csv` ships as package data (`quant/_data/`) and a first-run
  bootstrap seeds the writable data dir (input templates + themes) without
  overwriting user files.
- **F4** Explore renders an honest empty state for an instrument with no registry
  row instead of showing the bare ticker.

### Tests

- New `test_f_series.py` (12 tests). Suite 327 -> 339.

---

## [10.6.0] - 2026-09-15

The R1-R9 program and the H2/H3 hotfix cycles. The product is repositioned and
hardened as a daily portfolio manager; every change below is guarded by a test.

### Added

- **Four-page workspace** (`quant/pages/{today,portfolio,explore,settings}.py`)
  over `st.Page`/`st.navigation`, with renderers in `quant/ui/render.py` and one
  central copy module `quant/ui/copy.py` (P14, banned-token test).
- **`quant doctor`** — read-only diagnosis: registry counts, names state,
  metadata probes, news cache age + sentiment distribution, search probes,
  explore-card probes, and an advice-engine oracle.
- **Working universe** (`quant/data/registry_repair.py`): `asset_registry` holds
  exactly W (survivors ∪ CORE ∪ ACTIVE ∪ portfolio ∪ broker registry ∪ curated ∪
  broad ETFs); two-way sync (insert missing, prune outside), idempotent; bulk
  `universe_master` inserts refused.
- **Explore search** (`quant/ui/search.py`): name + symbol + ISIN + themes
  (`data/themes.csv`, prose tags with theme-to-theme links); exact zero-match
  sentence; discovery loop (universe_master candidates + Portfolio add-input).
- **News** (`quant/data/news.py`): shared fetch + 24 h JSON cache (atomic
  writes), weekday dates, cap 5 + `Earlier items ({n} more)`, per-entry
  `scorer: model|default`, source-outage Health line.
- **Charts**: range selector, dotted baseline, mode-aware annotation
  (percent-only in Growth), Value|Growth rebase, benchmark toggle, hh:mm axis
  under three days.
- **Curated inputs**: `data/isin_curated.csv`, `data/names_curated.csv`,
  `data/themes.csv` (all un-ignored in `.gitignore`).
- **Calendar lines (R8)**: optional `savings_plan_day` (1-31) in
  `data/account.yaml`; Today shows the savings-plan countdown under the actions
  block (with a same-day variant), and a markets-closed freshness line in the
  header when today is non-trading and the latest bar is the previous session.

### Changed

- **Advice engine** (`quant/portfolio/portfolio.py`): advice is driven by drift
  vs the tier threshold; the rebalance time gate only sets a cooldown, surfaced
  as `Waiting until {date}` + footnote, never silence; drift is computed once and
  shared by the table, engine, statuses, and footnote.
- **Data reads** use `latest_review(ok_only=True)` (legacy artifacts without
  `review_status` count as ok); review dirs are timestamped dirs with
  `metrics.json`; `run_latest`/update-only dirs never shadow a review.
- **Registry cells** are NULL, never empty string; symbol-valued display names
  are treated as missing and repaired; CSV `instrument_class` wins over taxonomy.
- **CLI**: header first, terse default output (≤20 lines), TTY-gated progress,
  `publish` verifies the written path.

### Fixed

- Registry explosion (1090 → W) and its root cause in `discovery.py`.
- Failed-review shadowing of scores; stale Settings status line; phantom review
  rows; bogus `00:00` review times; illegible chart annotation.
- Zero actions on a drifting portfolio (time-gate silence); mixed-run Today
  header; Growth annotation carrying EUR; dead discovery sentence; Settings
  "No market data" mid-refresh; operation-specific own-session copy.
- News sentiment write path (H4): `load_news` now scores fresh headlines through
  FinBERT when the stack is available and stores `scorer: model`; an absent
  model, a failure, or the timeout keeps `scorer: default` with one log line.

### Tests

- Suite grew 145 → **327 passed**; golden `tests/golden/backtest_2024.json`
  unmoved. New guards: `test_registry_bounded`, `test_names_recorded_source`
  (D1), `test_themes`, `test_news_format`, `test_h3_5/6/7/8`, `test_doctor`,
  `test_feedback_contract`, `test_review_status`, `test_explore_news`,
  `test_h4`, `test_r8_calendar`.

---

## [10.5.2] - 2026-09-13

### Changed - Quant-AI Polish Punch List v3 (pre-launch)

Fixes only. No new features, pages, or config.

**A1 - Network exposure and deprecation noise**

1. `quant dash` binds `127.0.0.1` by default; `quant dash --lan` binds `0.0.0.0`
   ([`quant/cli/__init__.py`](quant/cli/__init__.py)). The README Advanced section
   states the reverse-proxy rule.
2. Every `use_container_width` call is replaced with `width="stretch"`
   ([`quant/dashboard.py`](quant/dashboard.py)); zero Streamlit deprecation
   warnings on a cold start.

**A2 - Empty states and impossible sentences**

3. Settings data status shows "No market data yet. Press Refresh market data to
   start." when facts are missing; the placeholder sentence is deleted.
4. The stale rule fires only when data exists and age >= threshold; no data never
   produces "Prices are 0 days old."
5. Reviews empty state: "No reviews yet. Save and review from Portfolio, or wait
   for the daily run." The value-chart sentence belongs to Today only.
6. P4: an empty state describes a missing-data condition only. A failed regime
   computation is a Health item (`regime_error`); Today shows "Market trend:
   unavailable (see Health)." Closes the masking hole (history exists, UI claimed
   it does not).

**A3 - Status words from the audit**

7. One status mapper, [`quant.ui.copy.status_for()`](quant/ui/copy.py): On track /
   Waiting until {date} / Add / Trim / Blocked. The holdings table and the action
   cards read the same audit object
   ([`quant/reporting/actions.py`](quant/reporting/actions.py)).

**A4 - Visual semantics**

8. [`.streamlit/config.toml`](.streamlit/config.toml) sets the primary accent
   (deep blue); red is reserved for blockers.
9. Donut uses a categorical blue/gray palette, percent labels only for slices
   >= 5 percent, a legend with name and percent, and a "Cash" slice.
10. "Share vs target" renders with units ("17.5% / 10.0%").
11. Risk-profile helpers drop the repeated prefix word; the cash APY helper
    renders the live schedule value and its effective date.

**A5 - Autocomplete affordance**

12. Portfolio input placeholder "Type a name, symbol or ISIN to add a holding";
    selecting a match appends an empty-value row and shows "Now fill value and
    profit or loss from your broker."

**A6 - ISIN blocker: true remedy plus auto-fix**

13. [`quant/data/identifiers.py`](quant/data/identifiers.py) *(new)*:
    `is_valid_isin` (ISO 6166 shape + mod-36 Luhn).
14. [`quant/data/registry_repair.py`](quant/data/registry_repair.py) *(new)* +
    idempotent [`scripts/repair_registry.py`](scripts/repair_registry.py): fill
    missing ISIN cells only, source hierarchy curated > existing > live Yahoo,
    provenance in `isin_source`, checksum gate, plain summary.
15. [`data/isin_curated.csv`](data/isin_curated.csv) *(new)*: user-verified ISINs;
    ships with a header and zero rows (F1).
16. The blocker card reads "ISIN missing for {symbol}." with a `Repair registry`
    button that runs the repair in-process under the orchestrator mutex
    ([`quant/ui/runner.py`](quant/ui/runner.py)); the old "Fix in Portfolio"
    remedy is deleted.

**Doctrine**

17. F1 (no synthesized identifiers) and the P4 empty-state rule are recorded in
    [`CONTEXT.md`](CONTEXT.md).

### Tests

- New contract tests: `test_regime_masking.py`, `test_status_equality.py`,
  `test_registry_repair.py`, `test_identifiers.py`; `test_cash_rate.py` and
  `test_ui_copy.py` updated.

---

## [10.5.1] - 2026-09-13

### Changed - Product Polish v2 (Daily Portfolio Manager)

Quant-AI is repositioned as a daily portfolio manager, not a trading terminal.
The local workspace, CLI messages, README, and visual system follow one doctrine:
one snapshot per day, plain-language advice, the user acts in the broker app.

**P1 - Concurrency fix (DuckDB lock)**

1. **Read-only UI connections** - [`quant/data/database.py`](quant/data/database.py):
   `read_only_connection()` opens a short-lived connection and closes it
   immediately; the UI never holds the write lock. The dashboard drops `init_db`.
2. **Writer retry** - `connect_with_retry()` retries the write lock up to 6 times
   over ~15 seconds; `--verbose` prints "waiting for database lock"; a final
   failure exits 2 with a plain remedy.
3. **Orchestrator mutex** - [`quant/ui/runner.py`](quant/ui/runner.py) *(new)*:
   one in-process lock serializes UI-triggered runs; a second tab gets
   "A review is already running in another tab."
4. **Subprocess hygiene** - UI runs use `sys.executable -m quant.cli`, inherit
   the environment, and stream to the run log; the UI shows a progress bar.

**P2 - Language layer**

5. **Central copy module** - [`quant/ui/copy.py`](quant/ui/copy.py) *(new)*: the
   internal-to-human dictionary, the exact copy catalog, and formatting helpers
   (EUR, percent, dates, scores). Every user-facing string imports from it.
6. **Banned-token test** - [`tests/test_ui_copy.py`](tests/test_ui_copy.py)
   *(new)* renders all four pages and asserts no internal identifiers leak.

**P3 - Honest data**

7. **Portfolio history** - [`quant/portfolio/history.py`](quant/portfolio/history.py)
   *(new)* + `portfolio_history` table: one row per review.
8. **Friendly names** - [`quant/data/universe_builder.py`](quant/data/universe_builder.py)
   captures name columns; `asset_registry.name` / `universe_master.name` fall
   back to the symbol.
9. **Search index** - [`quant/ui/search.py`](quant/ui/search.py) *(new)*: name,
   symbol, ISIN, and keyword matches ("amazon" -> AMZN, "world" -> EUNL.DE).

**P4-P8 - Workspace rebuild**

10. **Four pages** - [`quant/dashboard.py`](quant/dashboard.py): Today (decides),
    Portfolio (edits), Explore (explains), Settings (maintains). Single column,
    no Streamlit layout columns, tables capped at five columns.
11. **Value chart, donut, action cards** - Today reads `portfolio_history` and
    renders catalog action cards; blockers only in "Needs attention first".

**P9 - README and onboarding**

12. **Browser-first quick start** - [`README.md`](README.md): `pip install -e .`
    then `quant dash`; `--lan` documented; terminal moved to "Advanced: command
    line"; first-run three-step guide in the app.

**Cash rate**

13. **Trade Republic 2.5 percent** - [`quant/portfolio/cash_rate.py`](quant/portfolio/cash_rate.py)
    *(new)*: dated schedule (2.5 percent from 16 Sep 2026), `current_cash_apy()`,
    `update_cash_rate()`, and an optional live fetch with schedule fallback. Wired
    into routing, risk, cash manager, notifier, and the dashboard.

### Tests

- New: `test_lock_retry.py`, `test_ui_connections.py`, `test_ui_copy.py`,
  `test_portfolio_history.py`, `test_autocomplete.py`, `test_cash_rate.py`.
- `test_no_emoji.py` extended to the copy module and UI helpers.

---

## [10.5.0] - 2026-09-13

### Changed - UI and Text Reform (Doctrine, Terse CLI, Hosted Briefing)

Every visible element now passes the action test or the trust test. Silent
defaults, duplicated facts, and decoration are removed. No trading-logic
changes; the golden snapshot is stable.

**T1 - Terse CLI + run log**

1. **Global `--verbose`** - [`quant/cli/__init__.py`](quant/cli/__init__.py).
   Default output is terse; per-symbol and per-step detail goes to
   `outputs/run_<ts>/pipeline.log` and to stdout only under `--verbose`.
2. **Terse reporter** - [`quant/cli/output.py`](quant/cli/output.py) *(new)*.
   Aggregate lines to stdout; detail to the log; a single rewritten progress
   line (`fetched N/M`) instead of interleaved worker prints.
3. **Exit codes** - 0 success, 1 data-quality gate failure, 2 configuration
   error; one error line plus one remedy line on failure.
4. **Default output <= 20 lines** - `quant update` and `quant run` emit the
   exact target formats from the spec.

**T2 - account.yaml single-sourced cash**

5. **`data/account.yaml`** - [`quant/portfolio/account.py`](quant/portfolio/account.py) *(new)*,
   [`quant/paths.py`](quant/paths.py). Cash, risk profile, and base currency
   have one writer and one reader path. The `account_state` DuckDB table and the
   cash widget are removed.
6. **Risk profiles** - [`quant/config.py`](quant/config.py) `RISK_PROFILES`
   maps `conservative` / `balanced` / `aggressive` to bucket, position, and cash
   limits.

**T3 - Single-sourced actions + briefing**

7. **Canonical actions** - [`quant/reporting/actions.py`](quant/reporting/actions.py) *(new)*.
   Actions derive from the portfolio audit + broker registry; every line cites
   the threshold from `quant/config.py` that triggered it. The generic Sparplan
   list and placeholder `capital_eur=100.0` paths are deleted.
8. **Briefing document** - [`quant/reporting/briefing.py`](quant/reporting/briefing.py) *(new)*.
   Sections: Actions, Portfolio, Holdings, Risk, Evidence summary, Data health
   (blockers only), Methodology.

**T4-T6 - Local workspace redesign**

9. **Four pages** - [`quant/dashboard.py`](quant/dashboard.py): Briefing,
   Portfolio, Explorer, Data and Runs. Universe Manager is deleted; its registry
   table moves to Data and Runs.
10. **Explorer fixes** - scores read through the single
    [`quant.reporting.artifacts.latest_run()`](quant/reporting/artifacts.py)
    accessor; evidence list from `nlp_evidence`; empty fields hidden (R1).
11. **Portfolio editor** - [`quant/portfolio/editor.py`](quant/portfolio/editor.py) *(new)*:
    validation + atomic save (temp file + rename) for `data/portfolio.csv`.

**T7-T8 - Hosted Published Briefing**

12. **`quant publish`** - [`quant/reporting/web.py`](quant/reporting/web.py) *(new)*
    renders `outputs/run_<ts>/web/index.html` + `data.json` and links
    `outputs/run_latest`.
13. **Pages workflow** - [`.github/workflows/publish-briefing.yml`](.github/workflows/publish-briefing.yml) *(new)*
    builds and deploys on a weekday schedule. README gains the live-briefing
    link and the local `quant dash` line.

**T9-T10 - Tone, tests, docs, release**

14. **No-emoji lint extended** - [`tests/test_no_emoji.py`](tests/test_no_emoji.py)
    now scans the dashboard, report templates, web, and CLI strings.
15. **New tests** - [`tests/test_cli_output.py`](tests/test_cli_output.py),
    [`tests/test_dashboard_contract.py`](tests/test_dashboard_contract.py),
    [`tests/test_portfolio_editor.py`](tests/test_portfolio_editor.py),
    [`tests/test_publish.py`](tests/test_publish.py),
    [`tests/test_account_config.py`](tests/test_account_config.py).
16. **Docs** - [`CONTEXT.md`](CONTEXT.md) gains account.yaml, risk profiles,
    publish, evidence transparency, and the v10.5.0 source-of-truth contract.

---

## [10.4.2] - 2026-09-13

### Changed - Professional Transformation (Packaging, Testing, DX, Community)

Packaging, test isolation, documentation, developer experience, and release
automation brought up to professional open-source standards. No trading-logic
changes; backtest behaviour is unchanged (golden snapshot stable).

**Phase 1 - Foundation & Packaging**

1. **PEP 621 packaging** - [`pyproject.toml`](pyproject.toml) migrated to the
   `hatchling` backend with full metadata, dependencies, and extras `[dashboard]`,
   `[test]`, `[dev]`. [`requirements.txt`](requirements.txt) is now a deprecation
   pointer.
2. **Reproducible environment** - [`uv.lock`](uv.lock) pins the exact transitive
   dependency tree (185 packages).
3. **`quant` CLI** - new [`quant/cli/`](quant/cli/__init__.py) console command
   with `update` / `run` / `reconcile` / `all` subcommands. Root `main.py` and
   `data_updater.py` are now thin shims.
4. **Single source of version truth** - `__version__` in
   [`quant/__init__.py`](quant/__init__.py); bump-my-version config.
5. **Path hygiene** - all filesystem paths resolve via
   [`quant/paths.py`](quant/paths.py); zero hardcoded absolute paths (audited).

**Phase 2 - Testing Infrastructure & Isolation**

6. **Ephemeral test DB** - [`tests/conftest.py`](tests/conftest.py) redirects
   `quant.paths.DB_FILE` and `quant.data.database.DB_PATH` to a throwaway DuckDB
   for the whole session. Production `quant_cache.duckdb` is never touched.
7. **Deterministic tests** - [`tests/test_portfolio_fx.py`](tests/test_portfolio_fx.py)
   now uses a hermetic sample CSV instead of the live broker file;
   [`tests/test_scoring.py`](tests/test_scoring.py) risk-penalty test is seeded.
8. **Coverage gate** - [`.coveragerc`](.coveragerc) with a ratchet floor
   (baseline 42%, target 80%); CI fails below it.
9. **CI hardening** - [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
   installs `-e ".[test]"`, runs `pytest -n auto --cov`, and uploads coverage.
10. **Golden automation** - [`.github/workflows/golden.yml`](.github/workflows/golden.yml)
    regenerates on `main`, enforces the > 0.01% drift gate on PRs.

**Phase 3 - Documentation & Trust Signals**

11. **README restructure** - one-screen pitch, verified badges only, Mermaid
    architecture diagram, quick start, configuration, testing, contributing,
    disclaimer.
12. **CONTEXT.md** - added the Mean-CVaR-over-Sharpe ADR, v10.4.2 glossary, data
    contracts, module map, and the test-isolation contract.
13. **API docs** - `mkdocs` + `mkdocstrings` ([`mkdocs.yml`](mkdocs.yml),
    [`docs/`](docs/)) deployed to GitHub Pages.

**Phase 4 - Developer Experience**

14. **Pre-commit** - [`.pre-commit-config.yaml`](.pre-commit-config.yaml) (ruff,
    ruff-format, whitespace/EOF/yaml/large-file hygiene).
15. **Ruff + pyright** - line length 100, `E/F/I/N/W/UP`, `quant` first-party;
    [`pyrightconfig.json`](pyrightconfig.json) and [`.vscode/`](.vscode/settings.json).
16. **CONTRIBUTING.md** - setup, style, testing, conventional commits, PR process.

**Phase 5 - Release Management**

17. **Conventional commits + git-cliff** - [`cliff.toml`](cliff.toml) and
    [`.github/workflows/release.yml`](.github/workflows/release.yml) generate the
    changelog and GitHub release on tag.
18. **PyPI publishing** - [`.github/workflows/publish.yml`](.github/workflows/publish.yml)
    via Trusted Publishing on tag.

**Phase 6 - Community**

19. **Templates & governance** - bug/feature issue templates, Discussions link,
    [`SECURITY.md`](SECURITY.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md),
    [`.github/FUNDING.yml`](.github/FUNDING.yml), and
    [`docs/launch.md`](docs/launch.md).

### Tests

- Full suite green: 145 passed. Coverage floor 42% enforced in CI.

---

## [10.4.1] - 2026-09-13

### Fixed - Pipeline Abort: Schema Mismatch, Split Volume, Empty Universe

`data_updater.py` aborted at the final write and `main.py` crashed on an empty
scan universe. Three independent defects, all fixed.

1. **`market_history` INSERT column mismatch** - [`quant/data/data_updater.py`](quant/data/data_updater.py)
   - **Root cause:** v10.4.0 added an `ingested_at` column to `market_history`
     (10 columns), but the write used `INSERT INTO market_history SELECT * FROM
     final_df` where `final_df` has only 9 columns -> `BinderException: table
     market_history has 10 columns but 9 values were supplied`. In FULL mode the
     `DELETE FROM market_history` ran first, so the failed INSERT left the table
     **empty** (wiping all history).
   - **Fix:** explicit column list on both the incremental and full INSERT paths,
     and `final_df["ingested_at"]` is now populated (bitemporal arrival time).

2. **Split adjustment crashed on int64 Volume** - [`quant/data/corporate_actions.py`](quant/data/corporate_actions.py)
   - **Root cause:** `adjust_for_split` multiplied an `int64` Volume column by a
     fractional split ratio (e.g. x1.5) via `.loc` assignment, raising
     `Invalid value '[...]' for dtype 'int64'` (seen on DFEN). The symbol was
     dropped from the run.
   - **Fix:** cast Volume to `float` before applying the ratio.

3. **Funnel had no 1000+ universe to filter** - [`quant/data/data_updater.py`](quant/data/data_updater.py)
   - **Root cause:** `build_fetch_list()` only *loaded* `universe_master`; it was
     never built in the pipeline (`build_universe_master()` was only reachable via
     `__main__`). On a fresh DB `universe_master` was empty -> the funnel returned
     **0 survivors** and the scan universe collapsed to CORE + portfolio only
     (50 tickers). The funnel block was also wrapped in a silent `except: pass`.
   - **Fix:** build `universe_master` on demand when empty, log the funnel
     `input -> stage1 -> stage2` counts, and surface funnel errors instead of
     swallowing them.

4. **`main.py` crashed on empty scan universe** - [`quant/main.py`](quant/main.py)
   - **Root cause:** with `market_history` empty, `grouped_data` was empty and the
     regime HMM fit called `max()` on an empty dict ->
     `ValueError: max() iterable argument is empty`.
   - **Fix:** fail fast with a clear "run data_updater.py" message before the
     regime fit.

5. **Isolated Yahoo bad ticks aborted the run** - [`quant/data/data_quality.py`](quant/data/data_quality.py),
   [`quant/data/data_updater.py`](quant/data/data_updater.py)
   - **Root cause:** Yahoo returned a single corrupt row for DFEN
     (2024-06-03 Close=8.15 between ~23 neighbours, reverting the next day).
     `detect_split` misread the spike as a 1:3 reverse split, mangled the series,
     and the hard drop assertion then aborted the whole pipeline
     (`-64.4% one-day drop ... without a split flag`).
   - **Fix:** new `repair_isolated_glitches` replaces a single spike-and-revert
     row's OHLC with the mean of its neighbours. Runs BEFORE split detection, so
     a bad tick can no longer masquerade as a split. Sustained moves (real
     splits/crashes) are never touched.

---

## [10.4.0] - 2026-09-13

### Added - Institutional-Grade Elevation (Phases 1-5)

Shift from *generating signals* to *guaranteeing reliability, execution reality,
and risk survival*. Aligned with CFA Institute / Basel risk-framework practice.

**Phase 1 - Data Trust & Bitemporal Integrity**

1. **Corporate Actions Engine** - [`quant/data/corporate_actions.py`](quant/data/corporate_actions.py) *(new)*
   - `detect_split` finds splits from the price/volume discontinuity (discrete
     ratio set + volume confirmation); `apply_corporate_actions` restates
     pre-split prices and volume; `adjust_cost_basis` fixes the portfolio entry
     price. Wired into [`quant/data/data_updater.py`](quant/data/data_updater.py)
     before features/scoring. Unadjusted data in a backtest guarantees false returns.
2. **Hard Data Quality Assertions** - [`quant/data/assertions.py`](quant/data/assertions.py) *(new)*
   - `run_assertions` is a HARD gate (raises `DataAssertionError`): duplicate
     timestamps, >50% one-day drop without a split flag, and NaN/negative D/E for
     profitable companies. `data_updater.py` aborts the whole run on violation.
3. **Bitemporal PIT enforcement** - [`quant/data/fundamentals.py`](quant/data/fundamentals.py)
   - `get_fundamentals` now persists a PIT snapshot (`as_of_date`/`published_date`);
     new `get_fundamentals_pit` is the only accessor backtests should use (filters
     `published_date <= as_of_date`, fail-closed). `market_history` gains
     `ingested_at` for arrival-vs-valid-time audit.

**Phase 2 - Execution Reality & TCA**

4. **Implementation Shortfall** - [`quant/execution/tca.py`](quant/execution/tca.py) *(new)*
   - `implementation_shortfall` (signal vs fill, bps), `estimate_slippage_bps`
     (half-spread + square-root impact), `record_trade` -> new `trade_log` table,
     `slippage_summary`.
5. **Volatility-aware minimum trade size** - [`quant/portfolio/optimizer.py`](quant/portfolio/optimizer.py)
   - `minimum_trade_size_vol_aware` scales the fee floor by asset volatility; the
     1 EUR fee on a small trade is an instant loss. Wired into
     [`quant/execution/routing.py`](quant/execution/routing.py).
6. **Automated Broker Reconciliation** - [`quant/execution/reconciliation.py`](quant/execution/reconciliation.py) *(new)*,
   [`scripts/reconcile_broker.py`](scripts/reconcile_broker.py) *(new)*
   - Diffs the theoretical portfolio state against the TR CSV export; new
     `portfolio_snapshot` table; flags divergence > 1 EUR.

**Phase 3 - Institutional Risk & Capital Preservation**

7. **Mean-CVaR Optimization** - [`quant/portfolio/optimizer.py`](quant/portfolio/optimizer.py)
   - `optimize_portfolio_cvar` (Rockafellar-Uryasev LP) optimizes the average loss
     in the worst 5% tail; `cvar_of_weights` verifies it. Robust to fat tails.
8. **Hard Kill Switch** - [`quant/portfolio/risk_monitor.py`](quant/portfolio/risk_monitor.py)
   - `check_kill_switch` emits `LIQUIDATE TO CASH` on >3% daily drawdown or
     realized vol > 2x target; publishes `KILL_SWITCH` on the event bus.
9. **Regime-Conditional Constraints** - [`quant/portfolio/regime_constraints.py`](quant/portfolio/regime_constraints.py) *(new)*
   - Bear/Chop hard-caps single-stock weight at 2% and forbids leverage; applied
     inside both optimizers via the `regime` parameter.

**Phase 4 - Software Engineering & CI/CD Rigor**

10. **Golden-File Snapshot Testing** - [`tests/test_golden_snapshot.py`](tests/test_golden_snapshot.py) *(new)*,
    [`tests/golden_util.py`](tests/golden_util.py) *(new)*, [`scripts/make_golden.py`](scripts/make_golden.py) *(new)*
    - Deterministic seeded backtest output; CI fails on >0.01% drift.
11. **Event-Driven Architecture** - [`quant/infra/event_bus.py`](quant/infra/event_bus.py)
    - New canonical events `market_close_data_ready`, `scoring_complete`,
    `kill_switch`; `data_updater` publishes, scoring subscribes.
12. **Structured Telemetry** - [`quant/infra/observability.py`](quant/infra/observability.py)
    - `record_metric`/`increment` track fetch latency, DuckDB query time, and
    rate-limit hits; persisted to `outputs/run_<ts>/telemetry.json`.
13. **GitHub Actions CI** - [`.github/workflows/ci.yml`](.github/workflows/ci.yml) *(new)*
    - Runs the full suite + the golden snapshot gate on every push/PR.

**Phase 5 - Advanced Alpha Metrics & Reporting**

14. **Deflated Sharpe Ratio** - [`quant/analytics/metrics.py`](quant/analytics/metrics.py) *(new)*
    - Bailey & Lopez de Prado DSR penalizes the Sharpe for trials + skew/kurtosis.
15. **Alpha Decay (IC) Curves** - [`quant/analytics/metrics.py`](quant/analytics/metrics.py)
    - `information_coefficient` + `alpha_decay_curve` at T+1/T+5/T+21.
16. **Probabilistic Turnover** - [`quant/analytics/metrics.py`](quant/analytics/metrics.py)
    - `turnover_stats` returns mean AND variance of turnover.
17. **ALPHA QUALITY briefing section** - [`quant/reporting/reporting_advanced.py`](quant/reporting/reporting_advanced.py),
    [`quant/main.py`](quant/main.py) - DSR, IC decay, and turnover variance in the
    daily briefing.

### Tests

- [`tests/test_institutional.py`](tests/test_institutional.py) *(new)* - 11 tests
  covering corporate actions, assertions, Mean-CVaR, kill switch, regime
  constraints, TCA, vol-aware sizing, reconciliation, alpha metrics, events,
  telemetry. Full suite green (18 suites).

---

## [10.3.6] - 2026-09-13

### Fixed - Universe Cleanup & Single Funnel Run

`main.py` was re-running the full 1000+ symbol funnel that `data_updater.py`
already runs (a duplicated network fetch every cycle); the broad universe
contained tickers Yahoo does not carry; and legitimate volatile names were
silently dropped. All cleaned up.

1. **Non-existent tickers pruned** - [`universe_builder.py`](universe_builder.py)
   - `NONEXISTENT_SYMBOLS` (`LBRDK`, `WBS`) are skipped on build and deleted
     from `universe_master`; stale dotted class-share rows are purged on rebuild.
     `universe_master` is now 1082 clean Yahoo symbols (was 1084).

2. **Funnel runs once (2-step flow restored)** - [`database.py`](database.py),
   [`funnel.py`](funnel.py), [`data_updater.py`](data_updater.py), [`main.py`](main.py)
   - New `funnel_survivors` table caches the funnel result. `data_updater.py`
     writes it (`save_survivors`); `main.py` now READS it (`load_survivors`)
     instead of re-running the 1000+ symbol funnel. Removes a duplicated ~76s
     network fetch per daily cycle and honours the documented
     `data_updater.py` -> `main.py` flow.

3. **Legitimate volatility no longer blocked** - [`data_updater.py`](data_updater.py)
   - The `>25% daily move` check hard-skipped volatile names (BE, SMTC, DELL,
     ARM, FLEX, TEAM); a skipped symbol never acquires a `last_date`, so it was
     skipped forever. Extreme moves are now treated as legitimate market
     behaviour (structural checks still run: NaN/negative/duplicate/stale).
     Result: 79/79 tickers fetched, 0 skips.

4. **yfinance delisted noise silenced** - [`yf_utils.py`](yf_utils.py)
   - `download_batch()` wraps `yf.download()` in `_silence_yf_output()`,
     raising the yfinance logger and redirecting stderr, so batch probes of bad
     tickers no longer print `possibly delisted` or surface as `[ERROR]`.

---

## [10.3.5] - 2026-09-13

### Fixed - Pipeline Freeze: Bounded Network I/O & Single-Writer Database

`data_updater.py` froze during runs. The root cause was three compounding
unbounded-blocking issues; all waits are now time-bounded.

1. **yfinance calls had no timeout** - [`yf_utils.py`](yf_utils.py) *(new)*,
   [`data_updater.py`](data_updater.py), [`funnel.py`](funnel.py)
   - New `history_with_timeout()` runs each `Ticker.history()` call in a daemon
     thread with a hard per-attempt timeout (default 15s) plus retries/backoff,
     mirroring the pattern already used in [`fundamentals.py`](fundamentals.py).
     A throttled Yahoo response can no longer hang the run.
   - `fetch_single` (data_updater) and `fetch_snapshot` / `fetch_history`
     (funnel) now use the helper and treat a timeout (`None`) as "no data".
   - The `as_completed` loops now carry an overall timeout safety net so one
     stalled ticker cannot block the whole batch.

2. **Funnel phase was silent** - [`data_updater.py`](data_updater.py)
   - `main()` now prints `Building fetch list...` before `build_fetch_list()`
     and reports the resulting count, so the (potentially slow) funnel is
     visible instead of looking frozen.

3. **DuckDB multi-threaded write contention** - [`taxonomy.py`](taxonomy.py),
   [`database.py`](database.py)
   - Added a reentrant `_DB_WRITE_LOCK` that serializes all `asset_registry` /
     `universe_events` writes (`_upsert_registry`, `log_universe_event`,
     `set_core`, `sync_broker_registry`). Worker threads in the fetch pool no
     longer write to DuckDB concurrently.
   - `get_connection()` now connects through a bounded daemon thread
     (`CONNECT_TIMEOUT = 15s`) and raises a clear error instead of blocking
     forever when the DB file is locked. The old comment claimed a `timeout=15`
     that was never actually passed.

4. **Request throttling** - [`data_updater.py`](data_updater.py)
   - The defined-but-unused `REQUEST_DELAY` is now applied before each fetch
     (with jitter), and worker concurrency was lowered from 10 to 5 to avoid
     tripping Yahoo's rate limiter.

5. **Batched downloads** - [`yf_utils.py`](yf_utils.py), [`funnel.py`](funnel.py)
   - New `download_batch()` fetches many tickers per `yf.download()` request
     (50 per chunk) instead of one request per ticker. The 1084-symbol universe
     now costs ~20 requests, not 1084. Funnel Stage 1 and Stage 2 both use it.

6. **Rate-limit circuit breaker** - [`yf_utils.py`](yf_utils.py)
   - `YFRateLimitError` is detected by name; a global cooldown with exponential
     backoff pauses all workers together, and after 3 consecutive hits the run
     aborts fast (`[!] Yahoo rate limit persists - aborting further fetches`)
     instead of grinding through ~1000 retries.

7. **Funnel Stage 1 soft cap enforced** - [`funnel.py`](funnel.py)
   - `FUNNEL_STAGE1_TARGET` (300) was documented but ignored, so Stage 2
     downloaded 1y history for ~1066 tickers every run. Stage 1 now ranks
     survivors by dollar volume and keeps the top 300. The full funnel
     (1084 -> 300 -> 24) dropped from ~120s to ~76s.

8. **US share-class ticker normalization** - [`universe_builder.py`](universe_builder.py)
   - Wikipedia lists class shares with a dot (`BRK.B`, `BF.A`, `HEI.A`,
     `LEN.B`, `UHAL.B`) while Yahoo uses a dash (`BRK-B`, ...). These were
     reported "possibly delisted" and silently dropped. Dots are now converted
     to dashes for the US-only index tables; European suffixes (`.L`/`.DE`/
     `.AS`) come from the curated `BROAD_ETFS` list and are unaffected.

---

## [10.3.4] - 2026-09-12

### Fixed - Reconciliation, Data Quality Gate & Funnel Noise

1. **Reconciliation formula aligned with Plan 3** - [`portfolio.py`](portfolio.py)
   - `System_Estimated_Value` now uses the **native** `Avg_Entry_Price` (not
     FX-converted): `(Current_Value_EUR / Avg_Entry_Price) * Current_Market_Price_EUR`.
   - **Root cause:** converting `Avg_Entry_Price` to EUR inflated the deviation
     and fired a false `[!]` flag on every position (e.g. AMZN +24.71 instead of
     +0.49). Now only genuinely divergent positions are flagged.

2. **Data Quality Gate no longer drops volatile tickers on incremental** -
   [`data_quality.py`](data_quality.py) + [`data_updater.py`](data_updater.py)
   - Added `check_extreme_moves: bool = True` to `validate_batch()`. The
     `>25% daily move` check is a full-history corruption invariant, not an
     append-slice check. A single big move on a real trading day (earnings/news)
     is legitimate and must not block the update.
   - [`data_updater.py`](data_updater.py) passes `check_extreme_moves=not last_date`
     (mirrors the existing `check_min_history` pattern).
   - **Result:** BE, QRVO, SMTC, OKTA, SANM, DELL, GTLB are no longer skipped.

3. **Funnel silences yfinance delisted-symbol noise** - [`funnel.py`](funnel.py)
   - Added `_silence_yfinance()` context manager that redirects stderr to
     devnull during snapshot/history fetches. The broad universe contains some
     delisted/bad tickers (e.g. `BRK.B`, `BF.B` from Russell 1000); yfinance
     prints `$SYM: possibly delisted` for each. These are non-fatal (the funnel
     skips them) but flooded the console. Now silent.

---

## [10.3.3] - 2026-09-12

### Added - Architecture Restoration & Broker-Sync Overhaul (Plan 3)

1. **Smart 1000+ Universe** - [`universe_builder.py`](universe_builder.py) *(new)*
   - Deleted the hardcoded ~300 `SECTOR_UNIVERSE`. The broad pool now loads
     dynamically from index constituents (S&P 500 = 503, Nasdaq-100 = 102,
     Russell 1000 = 1021) + 49 broad ETFs → **1084 unique symbols** in a new
     `universe_master` table.
   - Uses a browser User-Agent to bypass Wikipedia's HTTP 403 block on
     `pandas.read_html`.

2. **Multi-Stage Funnel** - [`funnel.py`](funnel.py) *(new)*
   - Stage 1 (liquidity/viability): 1-day snapshot, `price > $5` and min daily
     dollar volume → ~300-500 survivors.
   - Stage 2 (trend/momentum): 1y history, SMA/RSI/6m-return composite score →
     top ~24 survivors for heavy FinBERT/GARCH analysis.

3. **Universe Refactor** - [`universe.py`](universe.py)
   - Removed `SECTOR_UNIVERSE`, `get_market_universe`, `symbol_to_sector`,
     `get_sector_symbols`, `universe_stats`. Kept `CURRENCY_SYMBOLS` + GEO
     tables. `is_etf()` now reads `broker_registry.csv` directly (no circular
     import with `taxonomy.classify_instrument`).

4. **Staged Data Pipeline** - [`data_updater.py`](data_updater.py) + [`main.py`](main.py)
   - `build_fetch_list()` fetches full 5y history only for funnel survivors +
     CORE ETFs + ACTIVE + portfolio. `main.py` scan universe = funnel output +
     portfolio + CORE + ACTIVE.

5. **Broker-Sync CSV** - [`portfolio.csv`](portfolio.csv) + [`portfolio.py`](portfolio.py)
   - New schema: `Symbol, Avg_Entry_Price, Current_Value_EUR, Broker_PnL_EUR`.
     `Invested_EUR = Current_Value_EUR - Broker_PnL_EUR`;
     `Real_PnL_EUR = Broker_PnL_EUR` (broker truth, never price-guessed);
     `Real_PnL_Pct = Broker_PnL_EUR / Invested_EUR * 100`. Fixes the phantom
     DCA profit bug.
   - `broker_data.csv` retired; `Broker_PnL_EUR` consolidated into
     `portfolio.csv`.

6. **FX Transparency** - [`portfolio.py`](portfolio.py)
   - Dual-price display: `Current_Price_Native` + `Current_Price_EUR`;
     `FX_Impact_EUR` retained.

7. **Reconciliation Engine** - [`portfolio.py`](portfolio.py)
   - `System_Estimated_Value = shares × current_price_eur`;
     `Recon_Deviation` + `Recon_Flag` `[!]` when deviation > €1.00 (stale CSV
     or high spread).

8. **Discovery Feed** - [`discovery.py`](discovery.py)
   - Graduation engine now scans `universe_master` (watchlist.csv is fallback).

9. **Tests** - [`test_funnel.py`](test_funnel.py) *(new)*, [`test_universe_builder.py`](test_universe_builder.py) *(new)*, [`test_portfolio_fx.py`](test_portfolio_fx.py) *(rewritten)*.

---

## [10.3.2] - 2026-09-11

### Added - Portfolio Audit & FX Reconciliation (Action Plan Items 1-4, 6)

1. **Real PnL in EUR** - [`portfolio.py`](portfolio.py)
   - `enhanced_portfolio_audit` now computes FX-aware EUR PnL:
     `Invested_EUR` = `Original_Amount` (real EUR cost basis),
     `Value_EUR` = `(Current_Price / FX) * Shares` (live, converted to EUR),
     `Real_PnL_EUR` = `Value_EUR - Invested_EUR`,
     `Real_PnL_Pct` = `Real_PnL_EUR / Invested_EUR * 100`.
   - Shares are backed out from the CSV's recorded current EUR value so cost
     basis and FX impact stay independent of today's rate.

2. **FX Impact Tracking** - [`portfolio.py`](portfolio.py)
   - New `FX_Impact_EUR` column = `Real_PnL_EUR - Asset_PnL_EUR`, where
     `Asset_PnL_EUR` is the pure price move converted at today's rate. Positive
     = currency helped; negative = currency hurt.

3. **Broker Reconciliation** - [`portfolio.py`](portfolio.py) + [`broker_data.csv`](broker_data.csv) *(new)*
   - `load_broker_data()` reads `broker_data.csv` (`Symbol,Broker_PnL_EUR`).
   - Audit emits `Broker_Deviation` = `System_PnL_EUR - Broker_PnL_EUR` and a
     `Broker_Flag` `[!]` when `|deviation| > €0.50`.

4. **Restructured Audit Table** - [`portfolio.py`](portfolio.py) + [`main.py`](main.py)
   - Columns: `Symbol | Tier | Avg_Buy_Price | Current_Price_FX | Invested_EUR |
     Value_EUR | Current_Weight | Target_Weight | Drift | Real_PnL_EUR |
     Real_PnL_Pct | FX_Impact_EUR | Broker_Deviation | Broker_Flag | Signal |
     Horizon | Recommendation`.
   - Backward-compat aliases (`PnL_pct`, `PnL_EUR`, `Current_Value`) retained
     for the tax optimizer and effectiveness report.

5. **DIP BUY Gating** - [`main.py`](main.py)
   - DIP BUY alerts only fire for positions underweight vs their target tier
     (or not in the audit), never for overweight positions.

6. **FX Helpers** - [`currency.py`](currency.py)
   - Added `deduce_currency()` and `get_fx_to_eur()` (EUR=1.0, USD=1/EURUSD
     live, GBX via USD proxy, others via `apply_fx_conversion`).

7. **Tests** - [`test_portfolio_fx.py`](test_portfolio_fx.py) *(new)* — 4 tests.

---

## [10.3.1] - 2026-09-11

### Fixed - Incremental Data Acquisition (Bugfix)

1. **Incremental append no longer rejected by 60-day minimum** -
   [`data_quality.py`](data_quality.py) + [`data_updater.py`](data_updater.py)
   - **Root cause:** incremental mode fetches only `INCREMENTAL_OVERLAP_DAYS = 5`
     days of history, but the data quality gate enforced `min_history_days = 60`
     on that 5-day slice. Every symbol failed the "Only 5 days history (< 60)"
     check, `auto_repair` could not fix it, so all appends were skipped →
     `Fatal: No data acquired.`
   - **Fix:** added `check_min_history: bool = True` param to
     `DataQualityValidator.validate_batch()`. The 60-day minimum is a
     *full-history* scoring invariant, not a data-integrity check for the append
     slice. [`data_updater.py`](data_updater.py) passes
     `check_min_history=not last_date`, so incremental slices skip the minimum
     while full 5y fetches still enforce it.
   - **Result:** `28/28` tickers fetched, `152` rows appended/updated on the
     incremental run. All other quality checks (NaN, negative, extreme moves,
     staleness) still run on the slice.

---

## [10.3.0] - 2026-09-09

### Added - Architectural Refinement (Part 3)

1. **Data Quality Gate** - [`data_quality.py`](data_quality.py) *(new)*
   - `DataQualityValidator` validates incoming market data (NaN, negative
     prices, extreme >25% moves, duplicates, staleness, price bounds) BEFORE it
     enters DuckDB.
   - `auto_repair()` removes duplicates/NaN and interpolates small gaps.
   - Wired into [`data_updater.py`](data_updater.py) — unfixable data is skipped.

2. **Feature Cache** - [`feature_cache.py`](feature_cache.py) *(new)*
   - `FeatureCache` caches computed indicators keyed by
     `hash(symbol + feature + data_hash)`.
   - Invalidates when the underlying Close data changes. Cuts incremental
     computation 60-80%.

3. **Observability** - [`observability.py`](observability.py) *(new)*
   - `ObservabilityCollector` times each pipeline step, records errors, and
     prints a summary + JSON export.
   - Wired into [`main.py`](main.py) — prints a pipeline timing summary.

4. **Incremental Processing** - [`incremental.py`](incremental.py) *(new)*
   - `IncrementalProcessor` detects changed symbols via data hash → O(changed)
     not O(all).

5. **YAML Config** - [`config_loader.py`](config_loader.py) + [`config.yaml`](config.yaml) *(new)*
   - Nested dot-path config access. Non-programmers tune thresholds without
     editing Python.

6. **Alert System** - [`alerts.py`](alerts.py) *(new)*
   - `AlertSystem` surfaces drawdowns, rebalancing triggers, and tax-loss
     opportunities as leveled alerts.

7. **Portfolio Health Score** - [`health_score.py`](health_score.py) *(new)*
   - `PortfolioHealthScore` collapses diversification, risk-adjusted return,
     drawdown, cost, and liquidity into a 0-100 score with grade + recs.

8. **What-If Scenarios** - [`scenario_simulator.py`](scenario_simulator.py) *(new)*
   - `ScenarioSimulator` answers "sell X buy Y" and "market crashes 20%".

9. **Tests** - [`test_part3.py`](test_part3.py) *(new)* — 14 tests.

---

## [10.2.2] - 2026-09-09

### Added - Advanced Strategic Enhancements (Part 2)

1. **Risk-Aware Portfolio Context** - [`portfolio_context.py`](portfolio_context.py) *(new)*
   - `PortfolioContext` computes marginal risk contribution (MRC), PCA factor
     exposure, and a concentration penalty that modulates asset scores.

2. **Multi-Strategy Ensemble** - [`strategies/`](strategies/) + [`strategy_engine.py`](strategy_engine.py) *(new)*
   - `Momentum`, `MeanReversion`, `Value`, `RiskParity` strategies.
   - `StrategyEngine` blends signals with regime-dependent weights.

3. **German Tax-Loss Harvesting** - [`tax_optimizer.py`](tax_optimizer.py) *(new)*
   - Applies Abgeltungsteuer (26.375%), EUR 1,000 allowance, loss-offset.

4. **Dynamic Cash Reserve** - [`cash_manager.py`](cash_manager.py) *(new)*
   - Target cash from regime + VIX + opportunity (5-30%); dip-buying scaled by
     drawdown depth.

5. **Drawdown Circuit Breakers** - [`risk_monitor.py`](risk_monitor.py) *(new)*
   - NORMAL / CAUTION / ALERT / LOCKDOWN based on drawdown and volatility.

6. **P&L Attribution** - [`attribution.py`](attribution.py) *(new)*
   - Brinson-Fachler allocation / selection / interaction effects.

7. **Event Bus** - [`event_bus.py`](event_bus.py) *(new)*
   - Pub/sub decoupling so modules react to regime/drawdown/tax/dip events.

8. **Behavioral Guardrails** - [`behavioral_guardrails.py`](behavioral_guardrails.py) *(new)*
   - Cooldowns, weekly trade limits, consecutive-loss size reduction.

9. **Regime-Aware Validation** - [`validation_engine.py`](validation_engine.py) *(new)*
   - Walk-forward backtest with regime detection + robustness metrics.

10. **Unified Briefing** - [`reporting_advanced.py`](reporting_advanced.py) *(new)*
    - Assembles all Part 2 modules into a single daily briefing, wired into
      [`main.py`](main.py) (non-fatal).

11. **Tests** - [`test_advanced.py`](test_advanced.py) *(new)* — 15 tests.

---

## [10.2.1] - 2026-09-09

### Added - Strategic Portfolio Rebalancing (Part 1)

1. **Asset Tier Classification** - [`config.py`](config.py)
   - `CORE_ASSETS` / `SATELLITE_ASSETS` / `ACTIVE_ASSETS` / `SECTOR_ASSETS`
     tier lists (take precedence over `CORE_ETFS`).
   - `TARGET_WEIGHTS` (50/20/20/10), `REBALANCE_DRIFT_TIERS`,
     `REBALANCE_FREQUENCY_DAYS`, `MIN_TRADE_SIZE_EUR`, `REBALANCE_FIRST_RUN`.

2. **Rebalance Log** - [`database.py`](database.py)
   - `rebalance_log(symbol, last_rebalance_date)` table for time-gated
     rebalancing.

3. **Tier-Aware Portfolio Audit** - [`portfolio.py`](portfolio.py)
   - `classify_asset()`, `should_rebalance_asset()`, `enhanced_portfolio_audit()`
     with corrected weight formula and first-run baseline ease-in.

4. **Tier Signal Generation** - [`scoring.py`](scoring.py)
   - `generate_signal_for_tier()` — CORE never SELL (only HOLD/BUY MORE).

5. **Fee & Liquidity Awareness** - [`optimizer.py`](optimizer.py)
   - `calculate_min_trade_size()`, `check_volume_liquidity()`.

6. **Pipeline Wiring** - [`main.py`](main.py)
   - Enhanced audit with drift + fee-aware recommendations.

7. **Tests** - [`test_rebalancing.py`](test_rebalancing.py) *(new)* — 13 tests.

---

## [10.2.0] - 2026-09-01

### Added - Dashboard Clarity, Universe State Machine, Broker Data

1. **Universe State Machine** - [`taxonomy.py`](taxonomy.py), [`discovery.py`](discovery.py)
   - Statuses now `CORE` / `ACTIVE` / `WATCHLIST` / `DELISTED`; new `structure`
     column (`PLAIN` / `INVERSE` / `LEVERAGED`).
   - `CORE_STATUSES` / `DEMOTABLE_STATUSES` sets; CORE is immutable (never
     graduated, never demoted).
   - `GRADUATION_GRACE_MONTHS` grace period: new graduates are not demoted in
     the same run (fixes the graduate-then-demote contradiction).
   - Demotion anchor is the most recent of `graduated_at` / `last_signal_date`.
   - `fetch_failures` tracking: after `MAX_FETCH_FAILURES` consecutive failures,
     a symbol is marked `DELISTED` and excluded from fetching (ZNWD.L).
   - `universe_events` audit table: every GRADUATE / DEMOTE / DELIST / PIN / ADD
     is logged for the dashboard event log.

2. **Registry Repair** - [`scripts/repair_registry.py`](scripts/repair_registry.py) *(new)*
   - Sets `CORE_ETFS` to CORE, marks SDS/SH as INVERSE, clears `graduated_at`
     for WATCHLIST symbols, marks ZNWD.L DELISTED, syncs broker ISINs.

3. **Broker Registry & Routing** - [`taxonomy.py`](taxonomy.py), [`routing.py`](routing.py)
   - `validate_isin()` checksum validator (ISO 6166).
   - `sync_broker_registry()` populates `asset_registry.isin` from the CSV.
   - INVERSE/LEVERAGED structure never routes to SPARPLAN (decay over time).
   - Missing ISIN emits an explicit "ISIN MISSING" instruction.
   - Dynamic fee hurdle: `alpha_bps_from_active_score()` maps active score to
     expected alpha, so `min_trade_size_eur` varies per symbol.

4. **Scoring Differentiation** - [`scoring.py`](scoring.py), [`main.py`](main.py)
   - `etf_quality_score()` cross-sectional ETF structural grade (trend / RS /
     low-vol / momentum) replaces the hardcoded 85.0.
   - `etf_tactical_grade()` continuous tactical grade (regime tilt + momentum z)
     replaces the binary 99.4 / 59.4.
   - `etf_factor_scores()` populates the dashboard Z-score section for ETFs.
   - Per-tier funnel logs: `Tier1 kept X, Tier2 kept Y`.

5. **Dashboard Rebuild** - [`dashboard.py`](dashboard.py), [`.streamlit/config.toml`](.streamlit/config.toml)
   - Zero emoji characters; plain-text headers.
   - `width="stretch"` replaces `use_container_width`.
   - `@st.cache_data(ttl=300)` on all reads.
   - Sidebar: version, last run, market regime, cash APY.
   - Daily Briefing: metric row, SPARPLAN/ACTIVE tables, bucket check, data
     health, backtest expander.
   - Asset Explorer: identity card, price chart with rendered volatility bands,
     factor profile, broker card.
   - Universe Manager: status counts, event log, filterable registry, actions.

6. **Notifier** - [`notifier.py`](notifier.py)
   - Zero emoji message text; run date, regime, action list, bucket violations,
     data-health warnings.
   - `missing_config()` logs the exact missing env variable names.

7. **Tests** - [`test_phase5.py`](test_phase5.py), [`test_no_emoji.py`](test_no_emoji.py) *(new)*
   - Grace period, CORE immunity, delist tracking, ISIN checksum, inverse
     routing, ETF score differentiation.
   - No-emoji lint over `dashboard.py` / `notifier.py` / `reporting.py` / `main.py`.

### Fixed

- [`discovery.py`](discovery.py) graduate-then-demote-in-same-run contradiction.
- [`discovery.py`](discovery.py) CORE ETFs were demoted to WATCHLIST.
- [`discovery.py`](discovery.py) ZNWD.L retried forever; now DELISTED after
  `MAX_FETCH_FAILURES`.
- [`taxonomy.py`](taxonomy.py) WATCHLIST symbols with `graduated_at` populated
  (status/history contradiction) - cleared by the repair script.
- [`routing.py`](routing.py) inverse ETFs (SDS, SH) routed to SPARPLAN.
- [`scoring.py`](scoring.py) degenerate ETF scoring (all 93.6 tie).
- [`dashboard.py`](dashboard.py) empty volatility bands, placeholder Z-scores,
  emoji headers, `use_container_width` deprecation.
- [`database.py`](database.py) legacy `asset_registry` missing `structure` /
  `fetch_failures` columns - added via migration.

### Changed

- [`config.py`](config.py) added `GRADUATION_GRACE_MONTHS`, `STALE_DATA_DAYS`,
  `MAX_FETCH_FAILURES`, `CORE_ETFS`.
- [`artifacts.py`](artifacts.py) added `latest_run_dir()`.
- [`data_updater.py`](data_updater.py) / [`main.py`](main.py) exclude DELISTED
  symbols from fetching and scanning.

---

## [10.1.0] - 2026-09-01

### Added - Phase 4: Broker-Aware Family Office Terminal

1. **Execution Reality (Trade Republic)** - [`optimizer.py`](optimizer.py), [`routing.py`](routing.py)
   - `minimum_trade_size()` / `passes_fee_hurdle()` — 2 EUR round-trip fee hurdle.
   - `route_signal()` — Sparplan (0 EUR buy) vs Active Trade (1 EUR) routing.
   - `broker_registry.csv` — yahoo_ticker → ISIN / tr_ticker / exchange mapping.

2. **Cash & Fee Mathematics** - [`config.py`](config.py), [`risk.py`](risk.py), [`optimizer.py`](optimizer.py)
   - `BROKER_CASH_APY = 0.0225` (TR cash yield as real risk-free rate).
   - `daily_risk_free_rate()` — `(1+APY)^(1/365)-1` used in Sortino/Sharpe.
   - Smart Balance buckets: Safety ≥ 10%, Core ≥ 40%, Alpha ≤ 50% (cvxpy constraints).

3. **Asset Taxonomy & Universe Management** - [`taxonomy.py`](taxonomy.py), [`discovery.py`](discovery.py)
   - `instrument_class` (EQUITY/ETF/COMMODITY/CASH) bifurcated scoring in `main.py`.
   - `asset_registry` table with `universe_status` (ACTIVE/WATCHLIST/CORE).
   - Weekly watchlist scan: 52-week-high / 3x-volume graduation, 6-month demotion.

4. **Local Interface & Automation** - [`dashboard.py`](dashboard.py), [`notifier.py`](notifier.py), [`setup_cron.sh`](setup_cron.sh)
   - 3-page Streamlit dashboard (Daily Briefing / Asset Explorer / Universe Manager).
   - Telegram/Discord daily push notification.
   - Cron installer (daily 18:00 CET + weekly discovery).

### Dependencies

- Added `streamlit`, `plotly`, `requests` to [`requirements.txt`](requirements.txt).

### Fixed

- [`database.py`](database.py) `market_history` had no PRIMARY KEY, so
  `INSERT OR REPLACE` raised `BinderException`. Added `PRIMARY KEY (Symbol, Date)`
  schema + a migration that rebuilds legacy tables with the PK and
  `Instrument_Class` column.
- [`data_updater.py`](data_updater.py) still fetched all 277 `SECTOR_UNIVERSE`
  stocks. New `build_fetch_list()` fetches only **CORE ETFs + ACTIVE universe +
  portfolio holdings** (Core & Satellite model).
- [`taxonomy.py`](taxonomy.py) new symbols defaulted to `ACTIVE`, defeating the
  graduation model. Now default to `WATCHLIST`; only `discovery.graduate()` or
  manual pin promotes to `ACTIVE`.

### Added - Phase 4: Broker-Aware Family Office Terminal

1. **Execution Reality (Trade Republic)** - [`optimizer.py`](optimizer.py), [`routing.py`](routing.py)
   - `minimum_trade_size()` / `passes_fee_hurdle()` — 2 EUR round-trip fee hurdle.
   - `route_signal()` — Sparplan (0 EUR buy) vs Active Trade (1 EUR) routing.
   - `broker_registry.csv` — yahoo_ticker → ISIN / tr_ticker / exchange mapping.

2. **Cash & Fee Mathematics** - [`config.py`](config.py), [`risk.py`](risk.py), [`optimizer.py`](optimizer.py)
   - `BROKER_CASH_APY = 0.0225` (TR cash yield as real risk-free rate).
   - `daily_risk_free_rate()` — `(1+APY)^(1/365)-1` used in Sortino/Sharpe.
   - Smart Balance buckets: Safety ≥ 10%, Core ≥ 40%, Alpha ≤ 50% (cvxpy constraints).

3. **Asset Taxonomy & Universe Management** - [`taxonomy.py`](taxonomy.py), [`discovery.py`](discovery.py)
   - `instrument_class` (EQUITY/ETF/COMMODITY/CASH) bifurcated scoring in `main.py`.
   - `asset_registry` table with `universe_status` (ACTIVE/WATCHLIST/CORE).
   - Weekly watchlist scan: 52-week-high / 3x-volume graduation, 6-month demotion.

4. **Local Interface & Automation** - [`dashboard.py`](dashboard.py), [`notifier.py`](notifier.py), [`setup_cron.sh`](setup_cron.sh)
   - 3-page Streamlit dashboard (Daily Briefing / Asset Explorer / Universe Manager).
   - Telegram/Discord daily push notification.
   - Cron installer (daily 18:00 CET + weekly discovery).

### Dependencies

- Added `streamlit`, `plotly`, `requests` to [`requirements.txt`](requirements.txt).

---

## [10.0.0] - 2026-09-01

### Added - Performance & Architecture

1. **Smart Funnel Architecture (Tiered Execution)** - [`main.py`](main.py)
   - Tier 1 (us): fast fundamental filter (PE, ROE).
   - Tier 2 (ms): fast technical uptrend filter (`Close > 200 SMA`, vectorized).
   - Tier 3 (s): heavy NLP/SEC scraping only on funnel survivors.
   - Cuts total execution time by 50-60%.

2. **EWMA Volatility (primary)** - [`indicators.py`](indicators.py)
   - New `fast_volatility()` - vectorized EWMA, ~1000x faster than GARCH MLE.
   - `add_all_indicators()` now uses EWMA as primary; GARCH retained as fallback.

3. **Market-Regime HMM (fit once)** - [`scoring.py`](scoring.py)
   - New `fit_market_regime()` fits a GaussianHMM once on a broad index (SPY or
     longest-history proxy) and applies the macro bull probability to all assets.
   - Eliminates ~90s of per-asset HMM fitting; statistically sounder.

4. **Batched FinBERT Inference** - [`sentiment.py`](sentiment.py)
   - New `FinBERTBatchScorer.score_texts()` pools chunks across all documents into
     single vectorized forward passes (AVX2).
   - New OOP `NLPScorer` with dependency injection (replaces global `_model`/`_tokenizer`).

5. **Polars Data Engine** - [`main.py`](main.py)
   - Reads DuckDB to Polars natively (`.pl()`); log-returns computed vectorized in Rust.
   - No pandas intermediate, no GIL.

6. **Selectolax SEC Parser** - [`sec_edgar.py`](sec_edgar.py)
   - Replaced BeautifulSoup with the C-based `selectolax` parser (~50x faster).

7. **Incremental Data Updates** - [`data_updater.py`](data_updater.py)
   - `get_last_dates()` reads `MAX(Date)` per symbol; fetches only new data (with
     5-day overlap) instead of re-downloading 5 years every run.

8. **Vectorized Feature Engine** - [`build_features.py`](build_features.py) *(new)*
   - Computes momentum (1d/1m/6m/12m), SMA20/200, vol20/60, ADV20, uptrend,
     trend_strength, max_drawdown_60d across the whole universe in one Polars pass.

9. **Cross-Sectional Factor Scoring** - [`scoring.py`](scoring.py)
   - `factor_scores()` z-scores Value/Quality/Momentum/Low-Risk/Sentiment across the
     universe and combines with weights (0.25/0.25/0.20/0.15/0.15).
   - `sector_neutral_rank()` neutralizes sector bias.

10. **Point-in-Time Fundamentals (No Lookahead)** - [`database.py`](database.py), [`fundamentals.py`](fundamentals.py)
    - New `fundamentals_history` table with `as_of_date`/`published_date`.
    - `save_fundamentals_history()` and `get_fundamentals_as_of()` filter
      `published_date <= as_of_date` to eliminate lookahead bias.

11. **Cost-Aware Backtest** - [`backtest.py`](backtest.py)
    - `run_cost_aware_backtest()` executes at T+1 open, applies 15bps round-trip
      cost, reports net/gross PnL and cost drag.

12. **Portfolio Optimizer** - [`optimizer.py`](optimizer.py) *(new)*
    - `optimize_portfolio()` (cvxpy) with Ledoit-Wolf shrunk covariance and
      max-weight/sector/turnover constraints.
    - `shrunk_covariance()` helper.

13. **Data Validation & Liquidity Filters** - [`validation.py`](validation.py) *(new)*
    - `validate_market_data()`, `sanitize_fundamentals()`, `liquidity_score()`,
      `is_liquid()`, `max_trade_size()`.

14. **Run Artifacts & Structured Logging** - [`artifacts.py`](artifacts.py) *(new)*
    - Timestamped `outputs/run_<ts>/` directories (factor scores, NLP scores, run
      config, metrics as parquet/JSON).
    - JSON `StructuredLogger`.

15. **Unit Tests** - [`test_factors.py`](test_factors.py) *(new)*
    - 9 tests: factor scoring, sector neutralization, no-lookahead fundamentals,
      cost-aware backtest, liquidity, data validation.

### Fixed

- [`scoring.py`](scoring.py) `kelly_position_size()` and `target_volatility_size()`
  referenced `KELLY_FRACTION`/`TARGET_VOLATILITY`/`MAX_POSITION_PCT` without importing
  them - added local imports (unblocked `test_scoring.py`).
- [`main.py`](main.py) DuckDB to Polars conversion: read natively via `.pl()` (no pyarrow
  requirement on pandas frames) and parse the string `Date` column with
  `str.to_datetime()`.
- [`main.py`](main.py) Polars `group_by("Symbol")` yields tuple keys - unpacked to
  scalar strings to avoid `VARCHAR[]` cast errors in `get_fundamentals()`.

### Dependencies

- Added `polars`, `pyarrow`, `selectolax`, `cvxpy` to [`requirements.txt`](requirements.txt).

---

## [9.0.0] - Previous

- Robust NaN data handling in `data_updater.py`.
- FinBERT runs once in the main process (~2.4GB RAM saved).
- Proper logging infrastructure.
- Comprehensive unit test suite (20 scoring + 6 backtest).
- GARCH scale stability with EWMA fallback.
- Parallel data updater (ThreadPoolExecutor, 10 workers).
- Graceful FX degradation.
- Clean configuration (removed 7 redundant constants).
- Fixed critical bugs (NaN close crash, portfolio symbols dropped, duplicate data
  loading, `init_db()` never called, `backtest.py` import error).

---

## Disclaimer

All output is for informational purposes. Probabilistic models and NLP sentiment
analysis involve inherent risk. **Past performance does not guarantee future results.**
The universe contains only currently-listed instruments - historical backtest figures
are systematically overstated due to survivorship bias.